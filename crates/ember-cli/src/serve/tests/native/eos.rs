//! Token holdback and the EOS policy across the sampling, template, pending, and dense commit seams.
use super::*;

/// The serial/prefill seam: an EOS ends the answer by default, is counted
/// and skipped under `ignore_eos`, and cannot end it until `min_tokens`
/// non-terminal tokens have been generated (`docs/186`).
#[test]
fn token_holdback_matches_the_official_longest_sequence_and_releases_a_near_match() {
    // A fully matched sequence takes the longest match and drops every
    // matched id; `finish` releases a suffix that never completed one. `[X]`
    // plus `[A, X]` must prefer the two-token sequence at `X`, not stop on
    // `[X]` alone.
    let mut stops = TokenHoldback::new(&[vec![7], vec![6, 7]]);
    assert_eq!(stops.push(6, None).0, Vec::new(), "6 can start [6, 7]");
    let (visible, matched) = stops.push(7, None);
    assert!(matched, "the longer sequence wins at its last id");
    assert!(
        visible.is_empty(),
        "the matched sequence is not content: {visible:?}"
    );
    assert!(stops.finish().is_empty(), "a match leaves no held suffix");

    let mut stops = TokenHoldback::new(&[vec![1, 2, 3]]);
    assert_eq!(stops.push(1, None).0, Vec::new());
    let (visible, matched) = stops.push(9, None);
    assert!(!matched);
    assert_eq!(visible, vec![(1, None), (9, None)], "near match released");
    assert!(stops.finish().is_empty());

    let mut stops = TokenHoldback::new(&[vec![1, 2, 3]]);
    assert_eq!(stops.push(1, None).0, Vec::new());
    assert_eq!(stops.push(2, None).0, Vec::new());
    assert_eq!(
        stops.finish(),
        vec![(1, None), (2, None)],
        "finalization releases an unmatched held prefix"
    );
}

/// Review 3056 notes: a client token stop and generation logprobs run
/// through the same hold-back. The held ids and their logprob rows release
/// together, so `out.len() == entries.len()` at every publication and at
/// finalization.
#[test]
fn token_holdback_keeps_logprob_rows_parallel_to_the_held_ids() {
    let entry = |token: u32| ember_core::logprobs::TokenLogprob {
        token,
        logprob: -0.5,
        top: Vec::new(),
    };
    let mut holdback = TokenHoldback::new(&[vec![2, 3]]);
    let mut out = Vec::new();
    let mut rows: Vec<ember_core::logprobs::TokenLogprob> = Vec::new();
    let mut matched = false;
    for token in [1u32, 2, 3, 4] {
        let (visible, hit) = holdback.push(token, Some(entry(token)));
        append_answer_tokens(&mut out, Some(&mut rows), visible);
        if hit {
            matched = true;
            break;
        }
    }
    assert!(matched, "the client sequence [2, 3] stops the answer");
    assert_eq!(out, vec![1], "only the token before the prefix is content");
    assert_eq!(rows.len(), out.len(), "one logprob row per visible id");
    assert_eq!(rows[0].token, 1);
    assert!(
        holdback.finish().is_empty(),
        "a matched sequence leaves no held suffix"
    );

    // An unmatched prefix is released at finalization with its rows.
    let mut holdback = TokenHoldback::new(&[vec![2, 3]]);
    let mut out = Vec::new();
    let mut rows: Vec<ember_core::logprobs::TokenLogprob> = Vec::new();
    for token in [1u32, 2] {
        let (visible, hit) = holdback.push(token, Some(entry(token)));
        assert!(!hit);
        append_answer_tokens(&mut out, Some(&mut rows), visible);
    }
    let released = holdback.finish();
    assert_eq!(
        released.iter().map(|(token, _)| *token).collect::<Vec<_>>(),
        vec![2]
    );
    append_answer_tokens(&mut out, Some(&mut rows), released);
    assert_eq!(out, vec![1, 2], "the near match is ordinary content");
    assert_eq!(
        rows.iter().map(|row| row.token).collect::<Vec<_>>(),
        out,
        "the released row is parallel to the released id"
    );
}

#[test]
fn the_sampling_seam_applies_the_eos_policy() {
    let eos = [99u32];
    let mut out = Vec::new();
    let (ended, sampled, suppressed) = extend_answer_with(
        &mut out,
        &[7, 99, 8],
        &eos,
        &mut TokenHoldback::default(),
        EosPolicy::default(),
        0,
    );
    assert!(
        ended,
        "the default path still ends on the package's stop id"
    );
    assert_eq!(out, vec![7], "the terminal id was never content");
    assert_eq!((sampled, suppressed), (2, 0));

    let mut out = Vec::new();
    let (ended, sampled, suppressed) = extend_answer_with(
        &mut out,
        &[7, 99, 8],
        &eos,
        &mut TokenHoldback::default(),
        EosPolicy::new(true, 0),
        0,
    );
    assert!(!ended, "ignore_eos continues past the stop id");
    assert_eq!(out, vec![7, 8], "the suppressed id is not content");
    assert_eq!((sampled, suppressed), (3, 1));

    let mut out = Vec::new();
    let (ended, _, suppressed) = extend_answer_with(
        &mut out,
        &[7, 99, 8],
        &eos,
        &mut TokenHoldback::default(),
        EosPolicy::new(false, 2),
        0,
    );
    assert!(!ended, "EOS at position 1 is inside the min_tokens window");
    assert_eq!((out, suppressed), (vec![7, 8], 1));

    let mut out = Vec::new();
    let (ended, _, suppressed) = extend_answer_with(
        &mut out,
        &[7, 99, 8],
        &eos,
        &mut TokenHoldback::default(),
        EosPolicy::new(false, 1),
        0,
    );
    assert!(
        ended,
        "one token precedes the terminal id: the window is spent"
    );
    assert_eq!((out, suppressed), (vec![7], 0));
}

/// Template replay classifies each new pending token through the same
/// policy: content, a suppressed terminal, or the end.
#[test]
fn the_template_replay_seam_applies_the_eos_policy() {
    let eos = [99u32];
    let mut generated = 0usize;
    assert!(matches!(
        template_sampled_token(7, &eos, EosPolicy::default(), &mut generated),
        TemplateSample::Content(7)
    ));
    assert_eq!(generated, 1);
    assert!(matches!(
        template_sampled_token(99, &eos, EosPolicy::default(), &mut generated),
        TemplateSample::Stop
    ));

    let mut generated = 0usize;
    assert!(matches!(
        template_sampled_token(99, &eos, EosPolicy::new(true, 0), &mut generated),
        TemplateSample::Suppressed
    ));
    assert_eq!(generated, 1, "the suppressed terminal is counted");

    let mut generated = 0usize;
    let minimum = EosPolicy::new(false, 2);
    assert!(matches!(
        template_sampled_token(99, &eos, minimum, &mut generated),
        TemplateSample::Suppressed
    ));
    assert!(matches!(
        template_sampled_token(99, &eos, minimum, &mut generated),
        TemplateSample::Suppressed
    ));
    assert!(matches!(
        template_sampled_token(99, &eos, minimum, &mut generated),
        TemplateSample::Stop
    ));
}

/// Review 3056 blocker 3: template replay used to de-duplicate a pending
/// token by value, so a model that sampled `A, A` never pushed the second
/// A into the stop hold-back. A launch-kind check distinguishes a
/// snapshot's republished token from a real second sample.
#[test]
fn template_replay_does_not_collapse_a_repeated_token_before_holdback() {
    let eos = [99u32];
    let mut holdback = TokenHoldback::new(&[vec![7, 7]]);
    let mut out = Vec::new();
    let mut generated = 0usize;
    assert_eq!(
        apply_template_pending(
            7,
            true,
            &eos,
            EosPolicy::default(),
            &mut holdback,
            &mut out,
            &mut generated,
        ),
        TemplatePending::Handled,
        "the first 7 can start the stop sequence"
    );
    assert!(out.is_empty(), "the held prefix is not content");
    assert_eq!(
        apply_template_pending(
            7,
            true,
            &eos,
            EosPolicy::default(),
            &mut holdback,
            &mut out,
            &mut generated,
        ),
        TemplatePending::Stop,
        "the second sampled 7 completes [7, 7]"
    );
    assert!(out.is_empty(), "a matched sequence is never content");
    assert_eq!(generated, 2, "both samples were counted");

    // A snapshot/restore launch republishes the pending slot without
    // sampling. Its value must not be consumed as a second sample.
    let mut holdback = TokenHoldback::new(&[vec![7, 7]]);
    let mut out = Vec::new();
    let mut generated = 0usize;
    assert_eq!(
        apply_template_pending(
            7,
            true,
            &eos,
            EosPolicy::default(),
            &mut holdback,
            &mut out,
            &mut generated,
        ),
        TemplatePending::Handled
    );
    assert_eq!(
        apply_template_pending(
            7,
            false,
            &eos,
            EosPolicy::default(),
            &mut holdback,
            &mut out,
            &mut generated,
        ),
        TemplatePending::Ignored,
        "a non-sampling launch republishes, it does not sample"
    );
    assert_eq!(generated, 1);
    assert!(out.is_empty(), "the one real sample is still held");

    // Without a client stop the same value twice is ordinary content.
    let mut holdback = TokenHoldback::default();
    let mut out = Vec::new();
    let mut generated = 0usize;
    for _ in 0..2 {
        assert_eq!(
            apply_template_pending(
                7,
                true,
                &eos,
                EosPolicy::default(),
                &mut holdback,
                &mut out,
                &mut generated,
            ),
            TemplatePending::Handled
        );
    }
    assert_eq!(out, vec![7, 7], "a repeated sample is two tokens");
}

/// The top-of-loop status is about the terminal already counted, so a
/// terminal at the last slot of the `min_tokens` window must keep the loop
/// alive; status 3 is a failure, not a suppressible stop.
#[test]
fn the_template_status_check_applies_the_policy_one_position_back() {
    let minimum = EosPolicy::new(false, 2);
    assert!(!template_status_ends(2, 1, minimum), "terminal at slot 0");
    assert!(!template_status_ends(2, 2, minimum), "terminal at slot 1");
    assert!(
        template_status_ends(2, 3, minimum),
        "the window is spent after two preceding tokens"
    );
    assert!(!template_status_ends(2, 1, EosPolicy::new(true, 0)));
    assert!(template_status_ends(3, 1, EosPolicy::new(true, 0)));
    assert!(template_status_ends(2, 0, EosPolicy::default()));
    assert!(!template_status_ends(1, 3, minimum));
}

/// The pending-slot seam used by the serial and batched prefill paths. A
/// suppressed terminal stays pending as the next input and is counted once;
/// the lane only ends once the policy allows it.
#[test]
fn the_pending_terminal_follows_the_eos_policy() {
    let eos = [99u32];
    let (conn, _client) = pair();
    let mut lane = test_live(conn);
    lane.generated = 0;
    lane.pending = 99;

    let ignore = EosPolicy::new(true, 0);
    lane.eos = ignore;
    apply_sampled_pending_stop_with(&mut lane, true, &eos, &[], false, ignore);
    assert!(
        !lane.stopped && !lane.done,
        "ignore_eos keeps the lane live"
    );
    assert_eq!(lane.generated, 1, "the suppressed terminal was counted");
    assert_eq!(lane.pending, 99, "and it stays the next input");

    let mut lane = test_live(pair().0);
    lane.generated = 0;
    lane.pending = 99;
    let minimum = EosPolicy::new(false, 2);
    lane.eos = minimum;
    apply_sampled_pending_stop_with(&mut lane, true, &eos, &[], false, minimum);
    assert!(!lane.stopped, "first terminal is inside the window");
    apply_sampled_pending_stop_with(&mut lane, true, &eos, &[], false, minimum);
    assert!(!lane.stopped, "second terminal is still inside the window");
    apply_sampled_pending_stop_with(&mut lane, true, &eos, &[], false, minimum);
    assert!(lane.stopped && lane.done, "two tokens preceded the third");

    // The default policy still ends on the first pending terminal.
    let mut lane = test_live(pair().0);
    lane.generated = 0;
    lane.pending = 99;
    apply_sampled_pending_stop_with(&mut lane, true, &eos, &[], false, EosPolicy::default());
    assert!(lane.stopped && lane.done, "default honours the pending EOS");
    assert_eq!(lane.generated, 1, "the terminal was counted once");
}

/// The dense commit shared by serial, per-lane and batched waves. This is
/// the path a status-2 terminal record takes; the policy decides whether it
/// finishes, and a suppressed id remains the next input.
#[test]
fn the_dense_commit_applies_the_eos_policy() {
    let (conn, _client) = pair();
    let mut serving = replay_serving(false, &[], false);
    serving.eos = vec![99];

    let mut lane = test_live(conn);
    lane.streaming = false;
    lane.budget = 4;
    lane.eos = EosPolicy::new(true, 0);
    let mut live = vec![lane];
    for step in 1..=2usize {
        let done = serving
            .commit_dense_publications(&mut live, &[99], &[true], None, &[true])
            .expect("a suppressed terminal commits");
        assert!(done.is_empty(), "step {step}: ignore_eos keeps decoding");
        assert_eq!(live[0].pending, 99);
        assert_eq!(live[0].generated, step);
        assert!(live[0].out.is_empty(), "the terminal id is not content");
    }
    let done = serving
        .commit_dense_publications(&mut live, &[7], &[false], None, &[true])
        .expect("content commits");
    assert!(done.is_empty());
    assert_eq!(live[0].out, vec![7]);

    // Default: a status-2 terminal still finishes on the first step.
    let mut lane = test_live(pair().0);
    lane.streaming = false;
    lane.budget = 4;
    let mut live = vec![lane];
    let done = serving
        .commit_dense_publications(&mut live, &[99], &[true], None, &[true])
        .expect("a default terminal commits");
    assert_eq!(done.len(), 1);
    assert!(done[0].stopped && done[0].done);

    // min_tokens = 2: the first two terminals are suppressed, the third
    // (with two tokens already generated) is allowed to finish.
    let mut lane = test_live(pair().0);
    lane.streaming = false;
    lane.budget = 8;
    lane.eos = EosPolicy::new(false, 2);
    let mut live = vec![lane];
    for step in 0..2usize {
        let done = serving
            .commit_dense_publications(&mut live, &[99], &[true], None, &[true])
            .expect("an in-window terminal commits");
        assert!(done.is_empty(), "step {step} is inside min_tokens");
    }
    let done = serving
        .commit_dense_publications(&mut live, &[99], &[true], None, &[true])
        .expect("the window's terminal commits");
    assert_eq!(done.len(), 1, "two generated tokens precede the terminal");
    assert!(done[0].stopped);
}

/// A status-2 completion row at the request's spent budget is the device's
/// `max_new_tokens` finish, not a model stop: the row's last id is content
/// and the lane ends at `length` (docs/25). The speculative lane already
/// reads that ending as `End::Length`; reading it as a stop here makes a
/// capped native tool call reach the finalizer as a stop inside an emitted
/// frame; a stopped frame is content now, so this pins the device ending.
#[test]
fn a_dense_status_two_at_the_budget_publishes_its_token_and_ends_at_length() {
    let (conn, _client) = pair();
    let mut serving = replay_serving(false, &[], false);
    serving.eos = vec![99];
    let mut lane = test_live(conn);
    lane.streaming = false;
    lane.budget = 2;
    lane.eos = EosPolicy::new(true, 0);
    let mut live = vec![lane];
    let done = serving
        .commit_dense_publications(&mut live, &[7], &[false], None, &[true])
        .expect("the first token commits");
    assert!(done.is_empty());
    // The device reaches max_new_tokens on the second token and reports
    // the cap as completion status 2 carrying that token.
    let done = serving
        .commit_dense_publications(&mut live, &[8], &[true], None, &[true])
        .expect("the cap's record commits");
    assert_eq!(done.len(), 1, "the spent budget ends the lane");
    let lane = &done[0];
    assert!(!lane.stopped, "a cap is not a model stop");
    assert!(lane.done);
    assert_eq!(lane.out, vec![7, 8], "the cap's last id is content");
    assert_eq!(lane.generated, 2, "the cap's id is counted once");
}

/// The publications (logprob) arm of the same commit: its status-2 row at
/// the spent budget published its id as content, so it ends at `length`
/// too. Reading the status word as a stop here would answer a capped
/// native tool lane with the same typed error.
#[test]
fn a_dense_logprob_status_two_at_the_budget_is_a_cap_not_a_stop() {
    let (conn, _client) = pair();
    let mut serving = replay_serving(false, &[], false);
    serving.eos = vec![99];
    let mut lane = test_live(conn);
    lane.streaming = false;
    lane.budget = 2;
    let mut live = vec![lane];
    let done = serving
        .commit_dense_publications(&mut live, &[7], &[false], None, &[true])
        .expect("the first token commits");
    assert!(done.is_empty());
    let publication = crate::logprobs_live::LanePublication {
        lane: 0,
        recorded: vec![8],
        tokens: vec![8],
        stopped: false,
        entries: vec![ember_core::logprobs::TokenLogprob {
            token: 8,
            logprob: -0.5,
            top: Vec::new(),
        }],
    };
    let done = serving
        .commit_dense_publications(&mut live, &[8], &[true], Some(&[publication]), &[true])
        .expect("the cap's publication commits");
    assert_eq!(done.len(), 1, "the spent budget ends the lane");
    let lane = &done[0];
    assert!(!lane.stopped, "a cap is not a model stop");
    assert!(lane.done);
    assert_eq!(lane.out, vec![7, 8], "the published id stays content");
    assert_eq!(lane.generated, 2, "the cap's id is counted once");
}

/// A client token stop on the dense decode path: the hold-back is carried
/// by `Live` across steps, a sequence split over two publications matches
/// without ever appending its ids, and a near match is released when the
/// lane reaches its budget.
#[test]
fn the_dense_commit_holds_a_cross_step_token_stop() {
    let (conn, _client) = pair();
    let mut serving = replay_serving(false, &[], false);
    let mut lane = test_live(conn);
    lane.streaming = false;
    lane.budget = 8;
    lane.token_stops = vec![vec![7, 8]];
    lane.holdback = TokenHoldback::new(&lane.token_stops);
    let mut live = vec![lane];
    let done = serving
        .commit_dense_publications(&mut live, &[7], &[false], None, &[true])
        .expect("the prefix of a token stop commits");
    assert!(done.is_empty());
    assert!(live[0].out.is_empty(), "7 was withheld, not published");
    let done = serving
        .commit_dense_publications(&mut live, &[8], &[false], None, &[true])
        .expect("the completing id commits");
    assert_eq!(done.len(), 1);
    assert!(done[0].stopped && done[0].done);
    assert!(
        done[0].out.is_empty(),
        "the matched stop sequence is not content"
    );

    // A near match is released at finalization.
    let mut lane = test_live(pair().0);
    lane.streaming = false;
    lane.budget = 2;
    lane.token_stops = vec![vec![7, 8]];
    lane.holdback = TokenHoldback::new(&lane.token_stops);
    let mut live = vec![lane];
    serving
        .commit_dense_publications(&mut live, &[7], &[false], None, &[true])
        .expect("prefix commits");
    let done = serving
        .commit_dense_publications(&mut live, &[9], &[false], None, &[true])
        .expect("a different id releases the prefix");
    assert_eq!(done.len(), 1, "the budget ends the lane");
    assert_eq!(done[0].out, vec![7, 9]);
    assert!(!done[0].stopped);
}

/// A status-2 row has an empty token vector; its terminal id is only in
/// the pending page. The drain must recover that id before the prefetch
/// overwrites the page, and a caller that still passes `-1` must not retire
/// a lane whose policy suppresses the terminal.
#[test]
fn the_dense_drain_recovers_a_pending_only_terminal() {
    let mut lane = test_live(pair().0);
    lane.streaming = false;
    lane.budget = 4;
    lane.eos = EosPolicy::new(true, 0);
    let mut live = vec![lane];
    let rows = vec![Some((Vec::<u32>::new(), 2))];
    let slots = [0i64];
    let pending = [99i64];
    let (sampled, terminal) = Serving::dense_sampled_rows(&rows, &slots, &pending, &live, &[99]);
    assert_eq!(sampled, vec![99], "the pending terminal id was recovered");
    assert_eq!(terminal, vec![true]);

    let mut serving = replay_serving(false, &[], false);
    serving.eos = vec![99];
    let committed = serving
        .commit_dense_publications(&mut live, &sampled, &terminal, None, &[true])
        .expect("the recovered terminal commits");
    assert!(committed.is_empty(), "ignore_eos keeps the lane live");
    assert_eq!(live[0].pending, 99, "the terminal stays the next input");
    assert_eq!(live[0].generated, 1);

    // The old default policy still stops, and does not recover the id.
    let mut lane = test_live(pair().0);
    lane.streaming = false;
    lane.budget = 4;
    let mut live = vec![lane];
    let (sampled, terminal) = Serving::dense_sampled_rows(&rows, &slots, &pending, &live, &[99]);
    assert_eq!(sampled, vec![-1], "default behaviour is unchanged");
    let done = serving
        .commit_dense_publications(&mut live, &sampled, &terminal, None, &[true])
        .expect("a default terminal commits");
    assert_eq!(done.len(), 1);
    assert!(done[0].stopped && done[0].done);

    // A gate policy whose caller could not recover the id still refuses to
    // retire the lane at the empty record.
    let mut lane = test_live(pair().0);
    lane.streaming = false;
    lane.budget = 4;
    lane.eos = EosPolicy::new(true, 0);
    let mut live = vec![lane];
    let done = serving
        .commit_dense_publications(&mut live, &[-1], &[true], None, &[true])
        .expect("an unrecovered gated terminal commits");
    assert!(done.is_empty(), "ignore_eos must not retire on -1");
    assert_eq!(live[0].generated, 1, "the terminal is still counted");

    // The logprob/publications arm has the same empty-vector status row.
    let publication = crate::logprobs_live::LanePublication {
        lane: 0,
        recorded: Vec::new(),
        tokens: Vec::new(),
        stopped: false,
        entries: Vec::new(),
    };
    let mut lane = test_live(pair().0);
    lane.streaming = false;
    lane.budget = 4;
    lane.eos = EosPolicy::new(true, 0);
    let mut live = vec![lane];
    let done = serving
        .commit_dense_publications(&mut live, &[-1], &[true], Some(&[publication]), &[true])
        .expect("an unrecovered gated publication commits");
    assert!(done.is_empty(), "the publication arm also keeps the lane");
    assert_eq!(live[0].generated, 1);
}

/// The planner's per-launch `sample` fact, not the graph name/kind, decides
/// whether the pending row is this launch's token. An intermediate prefill
/// chunk of a chunked graph is `sample: false`.
#[test]
fn an_intermediate_prefill_does_not_sample_a_pending_stop() {
    let reports = [
        crate::contract_stage::Report {
            graph: "init1".into(),
            bytes: 0,
            skipped: Vec::new(),
            sample: false,
            pending_input: false,
            prompt_start: 0,
            prompt_end: 0,
            frame: 0,
            sequence: 1,
            boundary: None,
        },
        crate::contract_stage::Report {
            graph: "prefill64".into(),
            bytes: 0,
            skipped: Vec::new(),
            sample: false,
            pending_input: false,
            prompt_start: 0,
            prompt_end: 0,
            frame: 0,
            sequence: 1,
            boundary: None,
        },
        crate::contract_stage::Report {
            graph: "prefill64".into(),
            bytes: 0,
            skipped: Vec::new(),
            sample: true,
            pending_input: false,
            prompt_start: 0,
            prompt_end: 0,
            frame: 0,
            sequence: 1,
            boundary: None,
        },
    ];
    assert!(!launch_samples(&reports, 0), "init never samples");
    assert!(
        !launch_samples(&reports, 1),
        "the first prefill chunk of a chunked graph does not sample, despite its name"
    );
    assert!(launch_samples(&reports, 2), "the final chunk samples");
    assert!(
        !launch_samples(&reports, 3),
        "a missing report never samples"
    );

    let eos = [99u32];
    let (conn, _client) = pair();
    let mut lane = test_live(conn);
    lane.pending = 99;
    lane.generated = 0;
    lane.stopped = false;
    lane.done = false;
    apply_sampled_pending_stop(&mut lane, launch_samples(&reports, 1), &eos, &[], false);
    assert!(
        !lane.stopped && !lane.done && lane.generated == 0,
        "an intermediate prefill must not consume the previous occupant's stop id"
    );
    apply_sampled_pending_stop(&mut lane, launch_samples(&reports, 2), &eos, &[], false);
    assert!(lane.stopped && lane.done, "the final sampling chunk stops");
    assert_eq!(lane.generated, 1, "the pending-only stop is one token");
}

/// A stop id the record/publication already counted is not counted again by
/// the pending row, and an ordinary token never stops a lane.
#[test]
fn a_record_published_stop_is_not_counted_twice() {
    let eos = [99u32];
    let mut out = Vec::new();
    let (hit_stop, sampled) = extend_answer(&mut out, &[99], &eos);
    assert!(hit_stop);
    assert_eq!(sampled, 1);
    let (conn, _client) = pair();
    let mut lane = test_live(conn);
    lane.pending = 99;
    lane.generated = sampled;
    apply_sampled_pending_stop(&mut lane, true, &eos, &[], hit_stop);
    assert!(lane.stopped && lane.done);
    assert_eq!(lane.generated, 1, "the pending row is the same stop token");

    let (conn, _client) = pair();
    let mut lane = test_live(conn);
    lane.pending = 7;
    lane.generated = 0;
    apply_sampled_pending_stop(&mut lane, true, &eos, &[], false);
    assert!(!lane.stopped && !lane.done);
    assert_eq!(lane.generated, 0, "an ordinary pending token is not a stop");
}
