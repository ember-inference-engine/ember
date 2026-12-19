//! Grammar constraining and prefill publication: a no-publication lane settles its own terminal.
use super::*;

/// The sampler's fail-closed sentinel under a grammar is completion, not an
/// error and never token 0. It is only decisive for a launch that sampled:
/// init/snapshot pages must not complete a request.
#[test]
fn a_grammar_sampling_launch_with_no_publication_completes_the_lane() {
    assert!(grammar_completed_without_token(true, -1, true));
    assert!(
        !grammar_completed_without_token(false, -1, true),
        "init/snapshot"
    );
    assert!(
        !grammar_completed_without_token(true, -1, false),
        "plain lane"
    );
    assert!(
        !grammar_completed_without_token(true, 7, true),
        "a real token"
    );
    // A zero page is not a sentinel: only the runtime-staged -1 is.
    assert!(!grammar_completed_without_token(true, 0, true));
}

/// The batched prefill's actual decision: a grammar lane whose sampling
/// prefill left the `-1` sentinel completes with stop and zero tokens, and
/// is finished before the decode wave can be built.
#[test]
fn a_batched_grammar_prefill_completes_before_any_decode() {
    let mut lane = grammar_prefill_lane();
    lane.pending = -1;
    lane.generated = 0;
    assert!(
        settle_sampled_prefill(&mut lane, true, true, "prefill64", false),
        "the grammar lane completes at the prefill seam"
    );
    assert!(lane.done && lane.stopped);
    assert!(lane.grammar.as_ref().expect("grammar lane").complete);
    assert_eq!(lane.generated, 0, "a completed grammar adds no token");
    assert!(lane.failure.is_none());
    let decode: Vec<Live> = vec![lane].into_iter().filter(|lane| !lane.done).collect();
    assert!(
        decode.is_empty(),
        "a grammar-completed prefill lane never reaches decode"
    );
}

/// The batched prefill's plain-lane decision: no publication fails this lane
/// by name and finishes it, rather than aborting the wave or feeding -1 to a
/// decode graph.
#[test]
fn a_batched_plain_prefill_without_publication_fails_its_own_lane() {
    let mut lane = test_live(pair().0);
    lane.pending = -1;
    assert!(!settle_sampled_prefill(
        &mut lane,
        true,
        true,
        "prefill64",
        false
    ));
    let failure = lane
        .failure
        .as_ref()
        .expect("a plain no-publication lane fails closed")
        .to_string();
    assert!(
        failure.contains("prefill launch prefill64 published no token"),
        "{failure}"
    );
    assert!(failure.contains("no grammar to complete"), "{failure}");
    assert!(lane.done && !lane.stopped);
    assert_eq!(lane.generated, 0, "a failed prefill adds no token");
    let decode: Vec<Live> = vec![lane].into_iter().filter(|lane| !lane.done).collect();
    assert!(decode.is_empty(), "the failed lane never reaches decode");
}

/// A prefill that published into the completion record is not a silent
/// sampler even though the pending page still holds `-1`. The real DSV41
/// prefill binds the record row, not `request_pending_token`; treating the
/// page as the only verdict failed its first token.
#[test]
fn a_prefill_that_published_into_the_record_continues_to_decode() {
    let mut lane = test_live(pair().0);
    lane.pending = -1;
    lane.out.push(7);
    assert!(
        !settle_sampled_prefill(&mut lane, true, true, "prefill128", true),
        "a record publication is not the fail-closed return"
    );
    assert!(!lane.done && lane.failure.is_none());
    assert_eq!(lane.pending, -1, "the page keeps the consumed input");
}

/// The empty-`200` shape from the GPU receipt: the lane's `200` SSE header
/// is already committed when the sampling prefill publishes nothing. The
/// lane must end with one terminal frame whose code names the cause
/// (`sampling_no_publication`), never an empty success stream and never the
/// generic `internal_error`.
#[test]
fn a_no_publication_prefill_writes_a_named_terminal_frame() {
    let (server, client) = pair();
    let mut lane = test_live(server);
    lane.streaming = true;
    lane.pending = -1;
    lane.sink.begin_sse().expect("commit the SSE header");
    assert!(!settle_sampled_prefill(
        &mut lane,
        true,
        true,
        "prefill128",
        false
    ));

    let mut serving = replay_serving(false, &[], false);
    let mut first_error = None;
    assert!(
        serving.finish_lane(lane, &mut first_error).is_none(),
        "no pending world fact"
    );
    assert!(
        first_error
            .as_ref()
            .is_some_and(|e| e.downcast_ref::<SamplingNoPublication>().is_some()),
        "the lane failure keeps its typed cause"
    );

    let reply = read_reply(client);
    assert!(
        reply.starts_with("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream"),
        "{reply:?}"
    );
    assert_eq!(
        reply.matches("HTTP/1.1").count(),
        1,
        "a committed stream never gets a second status line: {reply:?}"
    );
    assert!(!reply.contains("[DONE]"), "a failure has no success tail");
    let (_, body) = reply.split_once("\r\n\r\n").expect("headers and body");
    let frame = body
        .lines()
        .find_map(|line| line.strip_prefix("data: "))
        .expect("a terminal error frame");
    let payload: serde_json::Value = serde_json::from_str(frame).expect("JSON error frame");
    assert_eq!(
        payload["error"]["code"], "sampling_no_publication",
        "{payload}"
    );
    let message = payload["error"]["message"]
        .as_str()
        .expect("an error message");
    assert!(
        message.contains("prefill launch prefill128 published no token"),
        "{message}"
    );
    assert!(message.contains("slot 0"), "{message}");
}

/// A non-streaming lane that has not sent a header is answered with the
/// typed `500 sampling_no_publication` instead of the generic internal
/// error.
#[test]
fn a_no_publication_prefill_before_headers_is_a_typed_500() {
    let (server, client) = pair();
    let mut lane = test_live(server);
    lane.streaming = false;
    lane.pending = -1;
    assert!(!settle_sampled_prefill(
        &mut lane,
        true,
        true,
        "prefill64",
        false
    ));
    let mut serving = replay_serving(false, &[], false);
    let mut first_error = None;
    assert!(
        serving.finish_lane(lane, &mut first_error).is_none(),
        "no pending world fact"
    );
    let reply = read_reply(client);
    assert!(status_line(&reply).starts_with("HTTP/1.1 500"), "{reply:?}");
    assert_eq!(
        json_body(&reply)["error"]["code"],
        "sampling_no_publication"
    );
}

/// The decode side of the settlement: a lane still holding `-1` when the
/// next step is chosen is split out before the vote. A grammar lane
/// completes with `stop`; a plain lane carries the typed failure; the
/// ordinary lane with a real token stays in the live set. The pre-fix
/// staging path fed the sentinel to `decode_batch` and aborted the world.
#[test]
fn unpublished_decode_lanes_are_settled_without_their_siblings() {
    let mut serving = replay_serving(false, &[], false);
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
    let mut plain = test_live(pair().0);
    plain.slot = 1;
    plain.pending = -1;
    let mut grammar = grammar_prefill_lane();
    grammar.slot = 3;
    grammar.pending = -1;
    let mut ready = test_live(pair().0);
    ready.slot = 2;
    ready.pending = 7;
    let mut live = vec![plain, grammar, ready];

    let settled = serving.settle_unpublished_decode_lanes(&mut live);
    assert_eq!(live.len(), 1, "the published lane stays for the step");
    assert_eq!(live[0].slot, 2);
    assert_eq!(settled.len(), 2, "both unpublished lanes are settled");

    let plain = settled
        .iter()
        .find(|lane| lane.slot == 1)
        .expect("the plain lane");
    assert!(plain.done && !plain.stopped);
    let failure = plain
        .failure
        .as_ref()
        .expect("the plain lane has a typed failure");
    assert!(
        failure
            .to_string()
            .contains("decode step published no token"),
        "{failure:#}"
    );
    assert!(
        failure.downcast_ref::<SamplingNoPublication>().is_some(),
        "the decode failure is typed: {failure:#}"
    );

    let grammar = settled
        .iter()
        .find(|lane| lane.slot == 3)
        .expect("the grammar lane");
    assert!(grammar.done && grammar.stopped && grammar.failure.is_none());
    assert!(
        grammar.grammar.as_ref().is_some_and(|lane| lane.complete),
        "a grammar lane with no publication completes"
    );
}

/// The #370 boot-1 abort: a typed `sampling_no_publication` terminal frame is
/// part of the SSE body the world front compares byte for byte across ranks.
/// Each rank mints its own lane id for the same streamed lane, so a message
/// that embeds that id makes a request-local failure disagree everywhere and
/// aborts the world. Every variant must render identically on two ranks and
/// pass the real comparator; the decode settlement used to name
/// `lane.chunk.id`.
#[test]
fn every_no_publication_variant_renders_the_same_frame_on_two_ranks() {
    let mut serving = replay_serving(false, &[], false);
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
    // The same failed request on two ranks. `chunk.id` is the id each rank
    // minted for itself and is the only difference between the two lanes.
    let lane = |id: &str| {
        let mut lane = test_live(pair().0);
        lane.chunk.id = id.to_string();
        lane.slot = 4;
        lane.pending = -1;
        lane
    };
    let render = |failure: &anyhow::Error| {
        stream_failure_frame(WireProtocol::Chat, failure, false).expect("a typed terminal frame")
    };

    // DecodeStep: the real settlement seam.
    let mut decode = vec![lane("chatcmpl-ember-aaaa"), lane("chatcmpl-ember-bbbb")];
    let settled = serving.settle_unpublished_decode_lanes(&mut decode);
    assert_eq!(settled.len(), 2, "both lanes fail their own request");
    let decode0 = render(
        settled[0]
            .failure
            .as_ref()
            .expect("decode lane 0 has a typed failure"),
    );
    let decode1 = render(
        settled[1]
            .failure
            .as_ref()
            .expect("decode lane 1 has a typed failure"),
    );

    // PrefillLaunch: the real settlement seam. A plain lane returns `false`
    // (the bool is "the grammar completed") and carries the typed failure.
    let mut prefill0 = lane("chatcmpl-ember-aaaa");
    let mut prefill1 = lane("chatcmpl-ember-bbbb");
    settle_sampled_prefill(&mut prefill0, true, true, "prefill128", false);
    settle_sampled_prefill(&mut prefill1, true, true, "prefill128", false);
    let prefill0 = render(prefill0.failure.as_ref().expect("prefill failure"));
    let prefill1 = render(prefill1.failure.as_ref().expect("prefill failure"));

    // Ladder: the staging invariant has no lane identity to embed.
    let ladder0 = render(&anyhow::Error::new(SamplingNoPublication::ladder(4)));
    let ladder1 = render(&anyhow::Error::new(SamplingNoPublication::ladder(4)));

    for (stage, rank0, rank1) in [
        ("decode", decode0, decode1),
        ("prefill", prefill0, prefill1),
        ("ladder", ladder0, ladder1),
    ] {
        assert_eq!(
            rank0, rank1,
            "the {stage} frame must be identical on every rank"
        );
        assert!(
            crate::world_proxy::sse_responses_agree(rank0.as_bytes(), rank1.as_bytes()),
            "the real comparator must accept the {stage} frame: {rank0:?}"
        );
        assert!(
            !rank0.contains("-ember-"),
            "the {stage} frame carries no minted lane id: {rank0}"
        );
        assert!(
            rank0.contains("sampling_no_publication"),
            "the {stage} frame names the typed cause: {rank0}"
        );
    }
}

/// The prefill seam applied to a mixed batch: grammar completes, plain fails
/// by name, and only the ordinary sampled lane - here real token 0 - is left
/// for decode. No lane handed to the decode wave carries `-1`.
#[test]
fn a_mixed_batched_prefill_hands_only_published_tokens_to_decode() {
    let mut grammar = grammar_prefill_lane();
    grammar.pending = -1;
    let mut plain = test_live(pair().0);
    plain.pending = -1;
    let mut ordinary = test_live(pair().0);
    ordinary.pending = 0;
    let mut no_sentinel_page = test_live(pair().0);
    no_sentinel_page.pending = -1;

    assert!(settle_sampled_prefill(
        &mut grammar,
        true,
        true,
        "prefill64",
        false,
    ));
    assert!(!settle_sampled_prefill(
        &mut plain,
        true,
        true,
        "prefill64",
        false
    ));
    assert!(!settle_sampled_prefill(
        &mut ordinary,
        true,
        true,
        "prefill64",
        false,
    ));
    assert!(
        !settle_sampled_prefill(&mut no_sentinel_page, true, false, "prefill64", false),
        "without the page, -1 cannot mean no publication"
    );
    assert!(no_sentinel_page.failure.is_none() && !no_sentinel_page.done);

    assert!(grammar.done && grammar.stopped);
    assert!(plain.done && plain.failure.is_some());
    assert!(!ordinary.done && ordinary.failure.is_none());
    let decode: Vec<Live> = [grammar, plain, ordinary]
        .into_iter()
        .filter(|lane| !lane.done)
        .collect();
    assert_eq!(decode.len(), 1, "only the ordinary lane still has work");
    assert_eq!(decode[0].pending, 0, "ordinary token 0 is a publication");
    assert!(
        decode.iter().all(|lane| lane.pending >= 0),
        "no decode lane receives the no-publication sentinel"
    );
}

/// A client stop may not truncate a constrained answer: the response would
/// be invalid JSON with `finish_reason: stop`, indistinguishable from a
/// schema-complete answer. The combination is refused; a plain answer keeps
/// the client stop.
#[test]
fn a_client_stop_is_refused_only_for_constrained_answers() {
    let stop = vec!["}".to_string()];
    assert!(structured_stop_refusal(true, &stop).is_some());
    assert!(structured_stop_refusal(false, &stop).is_none());
    assert!(structured_stop_refusal(true, &[]).is_none());
    let reason = structured_stop_refusal(true, &stop).unwrap();
    assert!(reason.contains("schema-complete"), "{reason}");
}
