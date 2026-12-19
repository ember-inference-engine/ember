//! The `completion` group tests; split out of `completion.rs` unchanged.
use super::super::protocol::status_line;
use super::*;

/// The production wave driver with a deterministic engine: two waves of two
/// choices, different finish reasons, early finish, fresh generations per
/// wave, ascending buffered indices and aggregate usage.
#[test]
fn completion_group_driver_admits_waves_and_finishes_early_choices() {
    let tokenizer = wire_tokenizer();
    let (plan, group) = completion_test_group(
        &tokenizer,
        serde_json::json!({"prompt": ["hello", "world"], "n": 2, "max_tokens": 4}),
    );
    let inputs = completion_test_inputs(&plan);
    let (mut conn, client) = pair();
    let mut ops = FakeCompletionOps::new(tokenizer);
    if drive_completion_group(&mut ops, &mut conn, &plan, &inputs, &group, 2).is_err() {
        panic!("driver completes");
    }
    assert_eq!(
        ops.admitted,
        vec![(0, 0, 1), (1, 1, 1), (2, 0, 2), (3, 1, 2)],
        "two waves, slots reused only after the first wave finished"
    );
    assert_eq!(
        ops.generations,
        vec![1, 1, 2, 2],
        "fresh generation per wave"
    );
    assert_eq!(ops.prepared, 4);
    assert!(ops.decoded >= 2, "choice 2 needs a second decode step");
    assert_eq!(ops.finished, vec![0, 1, 3, 2], "early finish order");
    assert_eq!(ops.released, 0, "no lane needs an abort release");
    drop(conn);
    let body = json_body(&read_reply(client));
    assert_eq!(body["choices"].as_array().map(Vec::len), Some(4));
    let expected = [
        ("", "stop"),
        ("hello", "length"),
        ("hi there", "stop"),
        ("world", "length"),
    ];
    for (index, (text, finish)) in expected.iter().enumerate() {
        assert_eq!(body["choices"][index]["index"], index as u64);
        assert_eq!(body["choices"][index]["text"], *text);
        assert_eq!(body["choices"][index]["finish_reason"], *finish);
    }
    assert_eq!(body["usage"]["prompt_tokens"], 2);
    assert_eq!(body["usage"]["completion_tokens"], 5);
}

/// A cancelled wave releases the lanes it admitted and writes no body.
#[test]
fn completion_group_driver_cancelled_wave_releases_and_writes_nothing() {
    let tokenizer = wire_tokenizer();
    let (plan, group) = completion_test_group(
        &tokenizer,
        serde_json::json!({"prompt": ["hello", "world"], "n": 2, "max_tokens": 4}),
    );
    let inputs = completion_test_inputs(&plan);
    let (mut conn, client) = pair();
    let mut ops = FakeCompletionOps::new(tokenizer);
    ops.cancel_on_first_decode = true;
    if drive_completion_group(&mut ops, &mut conn, &plan, &inputs, &group, 2).is_err() {
        panic!("cancel is not an error");
    }
    assert_eq!(ops.released, 1, "only the one live lane is released");
    assert_eq!(ops.finished, vec![0], "only the choice finished in prepare");
    drop(conn);
    assert_eq!(read_reply(client), "", "a cancelled group writes no body");
}

/// A pre-header admission refusal stays typed; one after the header is an
/// engine failure and must not attempt a second status line.
#[test]
fn completion_group_driver_refusal_is_typed_only_before_the_header() {
    let tokenizer = wire_tokenizer();
    let (buffered, buffered_group) = completion_test_group(
        &tokenizer,
        serde_json::json!({"prompt": ["hello", "world"], "n": 2, "max_tokens": 4}),
    );
    let buffered_inputs = completion_test_inputs(&buffered);
    let (mut conn, _client) = pair();
    let mut ops = FakeCompletionOps::new(wire_tokenizer());
    ops.refuse_on_wave = Some(1);
    let refused = drive_completion_group(
        &mut ops,
        &mut conn,
        &buffered,
        &buffered_inputs,
        &buffered_group,
        2,
    );
    assert!(matches!(refused, Err(CompletionGroupFailure::Refusal(_))));
    assert!(
        !conn.started,
        "a pre-header refusal has not written a status"
    );

    let (streaming, streaming_group) = completion_test_group(
        &tokenizer,
        serde_json::json!({
            "prompt": ["hello", "world"], "n": 2, "max_tokens": 4, "stream": true
        }),
    );
    let streaming_inputs = completion_test_inputs(&streaming);
    let (mut conn, _client) = pair();
    let mut ops = FakeCompletionOps::new(tokenizer);
    ops.refuse_on_wave = Some(2);
    let refused = drive_completion_group(
        &mut ops,
        &mut conn,
        &streaming,
        &streaming_inputs,
        &streaming_group,
        2,
    );
    assert!(matches!(refused, Err(CompletionGroupFailure::Error(_))));
    assert!(conn.started, "the first wave already wrote the SSE header");
}

/// Since the fleet cutover the speculative refusal names the serving path,
/// not a retired flag; this pins the driver's wording at the source (the
/// grammar and forced-decode refusal sites carry their own pins; a logprob
/// request is routed dense instead). The speculative-only wording is pinned
/// in `no_dense.rs`.
#[test]
fn completion_group_boot_refusals_name_their_escapes() {
    let multi_rank = completion_group_boot_refusal(true, Speculation::On, true);
    let Some(CompletionGroupRefusal::Protocol(error)) = multi_rank else {
        panic!("multi-rank is a protocol refusal");
    };
    assert!(
        error.message.contains("one prompt per request"),
        "the multi-rank refusal names its escape: {}",
        error.message
    );
    let speculative = completion_group_boot_refusal(false, Speculation::On, true);
    let Some(CompletionGroupRefusal::Protocol(error)) = speculative else {
        panic!("the speculative boot is a protocol refusal");
    };
    assert!(
        error.message.contains("speculative serving path"),
        "the speculative refusal names the serving path: {}",
        error.message
    );
    let no_contract = completion_group_boot_refusal(false, Speculation::Off, false);
    let Some(CompletionGroupRefusal::Protocol(error)) = no_contract else {
        panic!("a contractless boot is a protocol refusal");
    };
    assert!(
        error.message.contains("--contract"),
        "the contract refusal names its escape: {}",
        error.message
    );
    assert!(
        completion_group_boot_refusal(false, Speculation::Off, true).is_none(),
        "a conformant boot serves the group"
    );
}

/// Review 1795 major 2: drive the production wave driver, admission and
/// finalization bodies over real prefix tickets, the real snapshot-ring
/// allocator, real lease admission and the real generation counter. Only
/// the CUDA stage/prepare/decode transitions are deterministic.
#[test]
fn completion_group_real_lanes_advance_generations_and_release_reservations() {
    let tokenizer = wire_tokenizer();
    let (plan, group) = completion_test_group(
        &tokenizer,
        serde_json::json!({"prompt": ["hello", "world"], "n": 2, "max_tokens": 4}),
    );
    let inputs = completion_test_inputs(&plan);
    let (mut conn, client) = pair();
    let mut ops = RealCompletionOps::new(tokenizer);
    assert!(
        drive_completion_group(&mut ops, &mut conn, &plan, &inputs, &group, 2).is_ok(),
        "real lane group completes"
    );
    assert_eq!(
        ops.admitted,
        vec![(0, 0, 1, 9), (1, 1, 2, 10), (2, 0, 3, 11), (3, 1, 4, 12)],
        "every admission advances the real generation; slot reuse gets a new row and generation"
    );
    assert_eq!(ops.prepared, 4);
    assert_eq!(ops.finished, vec![0, 1, 3, 2], "early finish order");
    assert_eq!(
        ops.released, 0,
        "a completed group releases no admitted lane"
    );
    assert_eq!(
        ops.store_attempts, 2,
        "one store decision per distinct prompt"
    );
    assert_eq!(ops.hook.open_tickets(), 0, "every admitted ticket closed");
    let prefix = ops.hook.metrics();
    assert_eq!(prefix.misses, 4, "four completed full prefills");
    assert_eq!(prefix.releases, 0, "no completed lane was abandoned");
    assert_eq!(
        prefix.hook_faults, 0,
        "every ticket closed with its own kind"
    );
    assert!(
        ops.reserved.is_empty(),
        "every completed lane returned its snapshot reservation"
    );
    assert_eq!(ops.active(), 0, "ember_active_requests returned to zero");
    drop(conn);
    let body = json_body(&read_reply(client));
    assert_eq!(body["choices"].as_array().map(Vec::len), Some(4));
    assert_eq!(body["usage"]["prompt_tokens"], 2);
    assert_eq!(body["usage"]["completion_tokens"], 5);
}

/// Duplicate prompt values are two prompt-usage rows, while only the first
/// position's first choice publishes a prefix. The real admission still
/// gives every choice its own ticket/row and the real finalization closes
/// all of them.
#[test]
fn completion_group_real_lanes_count_duplicate_prompts_per_position() {
    let tokenizer = wire_tokenizer();
    let (plan, group) = completion_test_group(
        &tokenizer,
        serde_json::json!({
            "prompt": ["hello", "hello"], "n": 2, "max_tokens": 4
        }),
    );
    let inputs = completion_test_inputs(&plan);
    let (mut conn, client) = pair();
    let mut ops = RealCompletionOps::new(tokenizer);
    assert!(
        drive_completion_group(&mut ops, &mut conn, &plan, &inputs, &group, 4).is_ok(),
        "duplicate prompts complete"
    );
    assert_eq!(ops.admitted.len(), 4);
    assert_eq!(ops.store_attempts, 1, "only the first position publishes");
    assert_eq!(ops.hook.open_tickets(), 0);
    assert_eq!(ops.hook.metrics().misses, 4);
    assert!(ops.reserved.is_empty());
    assert_eq!(ops.active(), 0);
    drop(conn);
    let body = json_body(&read_reply(client));
    assert_eq!(body["choices"].as_array().map(Vec::len), Some(4));
    assert_eq!(
        body["usage"]["prompt_tokens"], 2,
        "two submitted prompt positions, even when their values are equal"
    );
    assert_eq!(body["usage"]["completion_tokens"], 5);
}

/// A decode failure beside an already-finished sibling releases only the
/// live lane through the real ticket/snapshot lifecycle and writes no
/// second status line.
#[test]
fn completion_group_real_lane_decode_failure_releases_live_siblings() {
    let tokenizer = wire_tokenizer();
    let (plan, group) = completion_test_group(
        &tokenizer,
        serde_json::json!({"prompt": ["hello", "world"], "n": 2, "max_tokens": 4}),
    );
    let inputs = completion_test_inputs(&plan);
    let (mut conn, client) = pair();
    let mut ops = RealCompletionOps::new(tokenizer);
    ops.fail_decode_at = Some(1);
    let result = drive_completion_group(&mut ops, &mut conn, &plan, &inputs, &group, 2);
    assert!(result.is_err(), "the decode failure propagates");
    assert_eq!(ops.finished, vec![0], "the prepared sibling finished first");
    assert_eq!(ops.released, 1, "only the still-live sibling is released");
    assert_eq!(
        ops.hook.open_tickets(),
        0,
        "no ticket leaked past the failure"
    );
    let prefix = ops.hook.metrics();
    assert_eq!(prefix.misses, 1, "the finished sibling closed as a miss");
    assert_eq!(prefix.releases, 1, "the live sibling closed as a release");
    assert_eq!(prefix.hook_faults, 0);
    assert!(ops.reserved.is_empty(), "no snapshot row leaked");
    assert_eq!(ops.active(), 0, "the failed lane dropped its active guard");
    drop(conn);
    assert_eq!(
        read_reply(client),
        "",
        "a failed buffered group writes no body"
    );
}

/// Cancellation releases every still-live real lane and leaves no ticket or
/// snapshot reservation behind.
#[test]
fn completion_group_real_lane_cancellation_releases_everything() {
    let tokenizer = wire_tokenizer();
    let (plan, group) = completion_test_group(
        &tokenizer,
        serde_json::json!({"prompt": ["hello", "world"], "n": 2, "max_tokens": 4}),
    );
    let inputs = completion_test_inputs(&plan);
    let (mut conn, client) = pair();
    let mut ops = RealCompletionOps::new(tokenizer);
    ops.cancel_on_first_decode = true;
    assert!(
        drive_completion_group(&mut ops, &mut conn, &plan, &inputs, &group, 2).is_ok(),
        "cancel is a clean group exit"
    );
    assert_eq!(ops.finished, vec![0], "only the prepared choice finished");
    assert_eq!(ops.released, 1, "the live sibling is released");
    assert_eq!(ops.hook.open_tickets(), 0);
    let prefix = ops.hook.metrics();
    assert_eq!(prefix.releases, 1, "no checkpoint means a release");
    assert_eq!(
        prefix.misses, 1,
        "only the choice that finished before the cancel settles a miss"
    );
    assert_eq!(prefix.stores, 0, "a release stores nothing");
    assert!(
        ops.cached.is_empty(),
        "a cancelled lane without a completed checkpoint publishes no entry"
    );
    assert!(ops.reserved.is_empty());
    assert_eq!(ops.active(), 0);
    drop(conn);
    assert_eq!(read_reply(client), "", "a cancelled group writes no body");
}

/// A cancelled group keeps a sibling's completed prompt checkpoint through the
/// real completion prefix settlement: its ticket closes as a miss (the CPU
/// host has no signed cache identity, so no entry is inserted) and nothing is
/// abandoned. The cancelled answer is never published.
#[test]
fn completion_group_real_lane_cancellation_settles_a_completed_checkpoint() {
    let tokenizer = wire_tokenizer();
    let (plan, group) = completion_test_group(
        &tokenizer,
        serde_json::json!({"prompt": ["hello", "world"], "n": 2, "max_tokens": 4}),
    );
    let mut inputs = completion_test_inputs(&plan);
    for input in &mut inputs {
        input.ids = (0..64).collect();
        input.session_boundary = 16;
    }
    let (mut conn, client) = pair();
    let mut ops = RealCompletionOps::new(tokenizer);
    ops.cancel_on_first_decode = true;
    ops.cancel_keeps_checkpoint = true;
    assert!(
        drive_completion_group(&mut ops, &mut conn, &plan, &inputs, &group, 2).is_ok(),
        "cancel is a clean group exit"
    );
    assert_eq!(ops.finished, vec![0], "only the prepared choice finished");
    assert_eq!(
        ops.released, 0,
        "the live sibling settles its checkpoint instead of abandoning it"
    );
    assert_eq!(ops.hook.open_tickets(), 0, "both tickets closed");
    let prefix = ops.hook.metrics();
    assert_eq!(prefix.releases, 0, "no completed checkpoint is abandoned");
    assert_eq!(
        prefix.misses, 2,
        "the finished choice plus the cut sibling close as misses"
    );
    assert_eq!(prefix.stores, 0, "no signed cache identity");
    assert!(
        ops.cached.is_empty(),
        "a suppressed store inserts no entry and the reply is never an entry"
    );
    assert!(ops.reserved.is_empty(), "no snapshot row leaks");
    assert_eq!(ops.active(), 0);
    drop(conn);
    assert_eq!(read_reply(client), "", "a cancelled group writes no body");
}

/// Four real lane finalizations over one loopback socket: two prompts × two
/// choices, different lengths and finish reasons, early finish before the
/// siblings. The stream carries one terminal chunk per choice index, one
/// usage chunk and one `[DONE]`.
#[test]
fn completion_group_streams_indices_early_finish_and_aggregate_usage() {
    let tokenizer = wire_tokenizer();
    let (plan, group) = completion_test_group(
        &tokenizer,
        serde_json::json!({
            "prompt": ["hello", "world"], "n": 2, "max_tokens": 4,
            "stream": true, "stream_options": {"include_usage": true}
        }),
    );
    let (mut conn, client) = pair();
    conn.begin_sse().expect("SSE header");
    let mut lanes: Vec<Option<Live>> = vec![
        Some(completion_test_lane(
            NetConn::new(conn.stream.try_clone().expect("clone")),
            &group,
            &plan,
            0,
            0,
            "hello",
            vec![1, 2],
            true,
            3,
        )),
        Some(completion_test_lane(
            NetConn::new(conn.stream.try_clone().expect("clone")),
            &group,
            &plan,
            1,
            0,
            "hello",
            vec![4],
            false,
            1,
        )),
        Some(completion_test_lane(
            NetConn::new(conn.stream.try_clone().expect("clone")),
            &group,
            &plan,
            2,
            1,
            "world",
            Vec::new(),
            true,
            1,
        )),
        Some(completion_test_lane(
            NetConn::new(conn.stream.try_clone().expect("clone")),
            &group,
            &plan,
            3,
            1,
            "world",
            vec![5, 1],
            false,
            2,
        )),
    ];
    // Early finish order: choice 2 first, then 0, 3, 1.
    let finish_order = [2usize, 0, 3, 1];
    for index in finish_order {
        let lane = lanes[index].as_mut().expect("lane");
        stream_completion_delta(lane, &tokenizer, true).expect("delta");
    }
    for (position, index) in finish_order.into_iter().enumerate() {
        let mut lane = lanes[index].take().expect("lane");
        let (text, finish) = completion_choice_text(&tokenizer, &lane).expect("render");
        let summary = publish_completion_choice(&mut conn, &mut lane, &group, text, finish);
        assert_eq!(summary.is_some(), position == 3, "only the last finishes");
    }
    drop(lanes);
    drop(conn);
    let reply = read_reply(client);
    assert!(status_line(&reply).starts_with("HTTP/1.1 200"), "{reply}");
    let (_, body) = reply.split_once("\r\n\r\n").expect("headers and SSE body");
    let frames: Vec<serde_json::Value> = body
        .split("\n\n")
        .filter_map(|frame| frame.strip_prefix("data: "))
        .filter(|data| *data != "[DONE]")
        .map(|data| serde_json::from_str(data).expect("frame JSON"))
        .collect();
    let mut text_by_index = std::collections::BTreeMap::new();
    let mut finishes = Vec::new();
    let mut usage = None;
    for frame in &frames {
        if frame["choices"].as_array().is_some_and(Vec::is_empty) {
            usage = Some(frame["usage"].clone());
            continue;
        }
        let choice = &frame["choices"][0];
        let index = choice["index"].as_u64().expect("index") as usize;
        if choice["finish_reason"].is_null() {
            text_by_index
                .entry(index)
                .or_insert_with(String::new)
                .push_str(choice["text"].as_str().expect("text"));
        } else {
            finishes.push((index, choice["finish_reason"].as_str().unwrap().to_string()));
            assert_eq!(choice["text"], "");
        }
    }
    assert_eq!(
        text_by_index,
        std::collections::BTreeMap::from([
            (0, "hi there".to_string()),
            (1, "hello".to_string()),
            (3, "worldhi".to_string()),
        ]),
        "each choice streams only its own text"
    );
    assert_eq!(
        finishes,
        vec![
            (2, "stop".to_string()),
            (0, "stop".to_string()),
            (3, "length".to_string()),
            (1, "length".to_string())
        ]
    );
    let usage = usage.expect("usage chunk");
    assert_eq!(
        usage["prompt_tokens"], 2,
        "two submitted prompts, once each"
    );
    assert_eq!(usage["completion_tokens"], 7);
    assert_eq!(usage["total_tokens"], 9);
    assert_eq!(usage["prompt_tokens_details"]["cached_tokens"], 0);
    assert!(reply.ends_with("data: [DONE]\n\n"), "{reply}");
    assert!(!reply.contains("chat.completion"));
}

/// The buffered body comes after every choice finished, in ascending index
/// order even when the lanes finished out of order; echo prepends each
/// choice's own prompt and usage sums the generated tokens.
#[test]
fn completion_group_buffered_sorts_choices_and_sums_usage() {
    let tokenizer = wire_tokenizer();
    let (plan, group) = completion_test_group(
        &tokenizer,
        serde_json::json!({
            "prompt": ["hello", "world"], "n": 2, "max_tokens": 4, "echo": true
        }),
    );
    let (mut conn, client) = pair();
    let mut lanes: Vec<Option<Live>> = vec![
        Some(completion_test_lane(
            NetConn::new(conn.stream.try_clone().expect("clone")),
            &group,
            &plan,
            0,
            0,
            "hello",
            vec![1, 2],
            true,
            3,
        )),
        Some(completion_test_lane(
            NetConn::new(conn.stream.try_clone().expect("clone")),
            &group,
            &plan,
            1,
            0,
            "hello",
            vec![4],
            false,
            1,
        )),
        Some(completion_test_lane(
            NetConn::new(conn.stream.try_clone().expect("clone")),
            &group,
            &plan,
            2,
            1,
            "world",
            Vec::new(),
            true,
            1,
        )),
        Some(completion_test_lane(
            NetConn::new(conn.stream.try_clone().expect("clone")),
            &group,
            &plan,
            3,
            1,
            "world",
            vec![5, 1],
            false,
            2,
        )),
    ];
    for index in [1usize, 3, 0, 2] {
        let mut lane = lanes[index].take().expect("lane");
        let (text, finish) = completion_choice_text(&tokenizer, &lane).expect("render");
        publish_completion_choice(&mut conn, &mut lane, &group, text, finish);
    }
    drop(lanes);
    drop(conn);
    let reply = read_reply(client);
    assert!(status_line(&reply).starts_with("HTTP/1.1 200"), "{reply}");
    let body = json_body(&reply);
    assert_eq!(body["object"], "text_completion");
    assert_eq!(body["choices"].as_array().map(Vec::len), Some(4));
    let expected = [
        ("hellohi there", "stop"),
        ("hellohello", "length"),
        ("world", "stop"),
        ("worldworldhi", "length"),
    ];
    for (index, (text, finish)) in expected.iter().enumerate() {
        assert_eq!(body["choices"][index]["index"], index as u64);
        assert_eq!(body["choices"][index]["text"], *text);
        assert_eq!(body["choices"][index]["finish_reason"], *finish);
        assert!(body["choices"][index].get("message").is_none());
    }
    assert_eq!(body["usage"]["prompt_tokens"], 2);
    assert_eq!(body["usage"]["completion_tokens"], 7);
    assert_eq!(body["usage"]["total_tokens"], 9);
    assert_eq!(body["usage"]["prompt_tokens_details"]["cached_tokens"], 0);
    assert!(body.get("ember").is_none());
}

/// A group larger than one wave continues in a later wave: the second
/// wave's lanes start with empty output and its results do not overwrite
/// the first wave's committed choices. This is the group-level half of the
/// slot-reuse invariant; each wave's admission takes a fresh generation and
/// snapshot row in `admit_completion_lane`.
#[test]
fn completion_group_second_wave_keeps_earlier_choices() {
    let tokenizer = wire_tokenizer();
    let (plan, group) = completion_test_group(
        &tokenizer,
        serde_json::json!({"prompt": ["hello", "world"], "n": 2, "max_tokens": 4}),
    );
    let (mut conn, client) = pair();
    let wave_one = [0usize, 1];
    for index in wave_one {
        let prompt_index = index / 2;
        let mut lane = completion_test_lane(
            NetConn::new(conn.stream.try_clone().expect("clone")),
            &group,
            &plan,
            index,
            prompt_index,
            if prompt_index == 0 { "hello" } else { "world" },
            vec![1 + index as u32],
            false,
            1,
        );
        let (text, finish) = completion_choice_text(&tokenizer, &lane).expect("render");
        publish_completion_choice(&mut conn, &mut lane, &group, text, finish);
    }
    assert_eq!(group.borrow().finished, 2);
    assert_eq!(group.borrow().choices[0].as_ref().unwrap().text, "hi");
    assert!(group.borrow().choices[2].is_none());
    assert!(group.borrow().choices[3].is_none());

    let wave_two = [2usize, 3];
    for lane_index in wave_two {
        let prompt_index = lane_index / 2;
        let mut lane = completion_test_lane(
            NetConn::new(conn.stream.try_clone().expect("clone")),
            &group,
            &plan,
            lane_index,
            prompt_index,
            if prompt_index == 0 { "hello" } else { "world" },
            vec![4 + lane_index as u32 - 2],
            false,
            1,
        );
        let (text, finish) = completion_choice_text(&tokenizer, &lane).expect("render");
        publish_completion_choice(&mut conn, &mut lane, &group, text, finish);
    }
    drop(conn);
    let body = json_body(&read_reply(client));
    assert_eq!(body["choices"][0]["text"], "hi", "wave one kept");
    assert_eq!(body["choices"][1]["text"], " there", "wave one kept");
    assert_eq!(body["choices"][2]["text"], "hello", "wave two own output");
    assert_eq!(body["choices"][3]["text"], "world", "wave two own output");
}

/// Duplicate prompt values still produce independent choices: separate
/// text/finish rows, two submitted prompt positions in usage, no shared
/// output buffer. Equal prompt values may share engine tokenization and a
/// cache entry, but the reference counts two prompt-usage rows.
#[test]
fn completion_group_duplicate_prompts_stay_independent() {
    let tokenizer = wire_tokenizer();
    let (plan, group) = completion_test_group(
        &tokenizer,
        serde_json::json!({
            "prompt": ["hello", "hello"], "n": 2, "max_tokens": 4
        }),
    );
    assert_eq!(
        group.borrow().prompt_tokens,
        vec![1, 1],
        "each submitted prompt position is its own usage row"
    );
    assert_eq!(group.borrow().cached_tokens.len(), 2);
    let (mut conn, client) = pair();
    let mut lanes: Vec<Option<Live>> = vec![
        Some(completion_test_lane(
            NetConn::new(conn.stream.try_clone().expect("clone")),
            &group,
            &plan,
            0,
            0,
            "hello",
            vec![1],
            false,
            1,
        )),
        Some(completion_test_lane(
            NetConn::new(conn.stream.try_clone().expect("clone")),
            &group,
            &plan,
            1,
            0,
            "hello",
            vec![4],
            false,
            1,
        )),
        Some(completion_test_lane(
            NetConn::new(conn.stream.try_clone().expect("clone")),
            &group,
            &plan,
            2,
            1,
            "hello",
            vec![2],
            true,
            2,
        )),
        Some(completion_test_lane(
            NetConn::new(conn.stream.try_clone().expect("clone")),
            &group,
            &plan,
            3,
            1,
            "hello",
            vec![5],
            false,
            1,
        )),
    ];
    for lane in lanes.iter_mut() {
        let mut lane = lane.take().expect("lane");
        let (text, finish) = completion_choice_text(&tokenizer, &lane).expect("render");
        publish_completion_choice(&mut conn, &mut lane, &group, text, finish);
    }
    drop(lanes);
    drop(conn);
    let body = json_body(&read_reply(client));
    assert_eq!(body["choices"][0]["text"], "hi");
    assert_eq!(body["choices"][1]["text"], "hello");
    assert_eq!(body["choices"][2]["text"], " there");
    assert_eq!(body["choices"][2]["finish_reason"], "stop");
    assert_eq!(body["choices"][3]["text"], "world");
    assert_eq!(body["usage"]["prompt_tokens"], 2);
    assert_eq!(body["usage"]["completion_tokens"], 5);
}

/// A cancelled group records nothing and writes nothing, even for a lane
/// that had already finished decoding.
#[test]
fn completion_group_cancellation_writes_no_terminal_chunk() {
    let tokenizer = wire_tokenizer();
    let (plan, group) = completion_test_group(
        &tokenizer,
        serde_json::json!({"prompt": ["hello", "world"], "n": 2, "max_tokens": 4}),
    );
    let (mut conn, client) = pair();
    let mut lane = completion_test_lane(
        NetConn::new(conn.stream.try_clone().expect("clone")),
        &group,
        &plan,
        0,
        0,
        "hello",
        vec![4],
        false,
        1,
    );
    group.borrow_mut().cancelled = true;
    let (text, finish) = completion_choice_text(&tokenizer, &lane).expect("render");
    assert!(publish_completion_choice(&mut conn, &mut lane, &group, text, finish).is_none());
    assert_eq!(group.borrow().finished, 0, "no choice was committed");
    drop(lane);
    drop(conn);
    assert_eq!(read_reply(client), "", "a cancelled group writes nothing");
}

/// B1's measured shape: the literal prompt samples its stop id first, so no
/// text is published. The terminal reason is `stop`, and the generated stop
/// token is counted (`completion_tokens: 1`, not 0). The streamed terminal
/// chunk and usage chunk must carry the same values as the buffered body.
#[test]
fn completion_first_token_stop_is_stop_and_counts_the_terminal_token() {
    let tokenizer = wire_tokenizer();
    // The terminal reason is budget-independent: a first-token stop ends
    // `stop` with one generated token at max_tokens 1 and 4 alike.
    for max_tokens in [1, 4] {
        let plan = completion_plan(
            &tokenizer,
            &serde_json::json!({"prompt": "hello", "max_tokens": max_tokens}),
        )
        .expect("valid completion");
        let reply = completion_reply(&plan, "m", &tokenizer, &[4], &[], &wire_resume(0), true, 1)
            .expect("empty stop decodes");
        assert_eq!(reply["choices"][0]["text"], "", "max_tokens {max_tokens}");
        assert_eq!(
            reply["choices"][0]["finish_reason"], "stop",
            "max_tokens {max_tokens}"
        );
        assert_eq!(reply["usage"]["completion_tokens"], 1);
    }
    let plan = completion_plan(
        &tokenizer,
        &serde_json::json!({
            "prompt": "hello", "max_tokens": 4, "stream": true,
            "stream_options": {"include_usage": true}
        }),
    )
    .expect("valid completion");
    let reply = completion_reply(&plan, "m", &tokenizer, &[4], &[], &wire_resume(0), true, 1)
        .expect("empty stop decodes");
    assert_eq!(reply["object"], "text_completion");
    assert_eq!(reply["choices"][0]["text"], "");
    assert_eq!(reply["choices"][0]["finish_reason"], "stop");
    assert_eq!(reply["usage"]["completion_tokens"], 1);
    assert_eq!(reply["usage"]["total_tokens"], 2);

    let meta = ChunkMeta {
        id: plan.id.clone(),
        model: "m".to_string(),
        created: plan.created,
    };
    let (mut conn, client) = pair();
    conn.begin_sse().expect("SSE header");
    write_completions_tail(
        &mut conn.stream,
        &meta,
        &[0],
        "stop",
        &reply["usage"],
        true,
        false,
    );
    drop(conn);
    let wire = read_reply(client);
    let body = wire.split_once("\r\n\r\n").expect("headers").1;
    let frames: Vec<serde_json::Value> = body
        .split("\n\n")
        .filter_map(|frame| frame.strip_prefix("data: "))
        .filter(|data| *data != "[DONE]")
        .map(|data| serde_json::from_str(data).expect("SSE JSON"))
        .collect();
    assert_eq!(frames.len(), 2, "finish chunk and usage chunk: {body}");
    assert_eq!(frames[0]["choices"][0]["text"], "");
    assert_eq!(frames[0]["choices"][0]["finish_reason"], "stop");
    assert_eq!(frames[1]["choices"], serde_json::json!([]));
    assert_eq!(
        frames[1]["usage"], reply["usage"],
        "terminal usage agrees with the buffered response"
    );
    assert_eq!(frames[1]["usage"]["completion_tokens"], 1);
    assert!(wire.ends_with("data: [DONE]\n\n"), "{wire}");
}

/// A legacy-completions stop may straddle tokens. The stream must hold the
/// partial match, then cut where the buffered reply cuts; the terminal
/// usage still counts every token the request sampled.
#[test]
fn completion_stream_holds_a_cross_token_stop_and_reports_stop() {
    let text = "hi STOP tail";
    let (tokenizer, ids_by_char) = char_tokenizer(text);
    let ids: Vec<u32> = text.chars().map(|ch| ids_by_char[&ch]).collect();
    let (plan, group) = completion_test_group(
        &tokenizer,
        serde_json::json!({
            "prompt": "hi", "max_tokens": 8, "stream": true,
            "stream_options": {"include_usage": true},
            "stop": ["STOP"]
        }),
    );
    let (mut conn, client) = pair();
    conn.begin_sse().expect("SSE header");
    let mut lane = completion_test_lane(
        NetConn::new(conn.stream.try_clone().expect("clone")),
        &group,
        &plan,
        0,
        0,
        "hi",
        Vec::new(),
        false,
        0,
    );
    for end in 1..=ids.len() {
        lane.out = ids[..end].to_vec();
        lane.generated = end;
        stream_completion_delta(&mut lane, &tokenizer, end == ids.len()).expect("completion delta");
    }
    let (answer, finish) = completion_choice_text(&tokenizer, &lane).expect("render");
    assert_eq!(answer, "hi ", "the buffered answer cuts at the stop");
    assert_eq!(finish, "stop");
    let (prompt_tokens, completion_tokens, _) =
        publish_completion_choice(&mut conn, &mut lane, &group, answer, finish)
            .expect("the only choice ends the group");
    assert_eq!(prompt_tokens, 1, "the test prompt has one token");
    assert_eq!(
        completion_tokens,
        ids.len(),
        "usage counts every sampled token, including the stop match"
    );
    drop(lane);
    drop(conn);
    let reply = read_reply(client);
    assert!(status_line(&reply).starts_with("HTTP/1.1 200"), "{reply}");
    let frames = data_frames(&reply);
    let streamed: String = frames
        .iter()
        .filter_map(|frame| frame["choices"][0]["text"].as_str())
        .collect();
    assert_eq!(streamed, "hi ", "no partial stop bytes reached the wire");
    let finish_frame = frames
        .iter()
        .find(|frame| {
            frame["choices"]
                .as_array()
                .and_then(|choices| choices.first())
                .and_then(|choice| choice["finish_reason"].as_str())
                == Some("stop")
        })
        .expect("a terminal stop frame");
    assert_eq!(finish_frame["choices"][0]["finish_reason"], "stop");
    let usage = frames
        .iter()
        .find_map(|frame| frame["usage"].as_object().map(|_| &frame["usage"]))
        .expect("include_usage writes the usage chunk");
    assert_eq!(usage["completion_tokens"], ids.len() as u64);
}

/// The multi-choice `/v1/completions` group path keeps the typed code too,
/// for a real `n: 2` generation and the `max_tokens: 0` prompt-array group.
#[test]
fn a_multi_choice_completion_keeps_the_declared_temperature_code() {
    let refusal = "temperature = 2.5 is outside the supported range 0.01..=2.0 \
                   (0 resolves to the window minimum)";
    for body in [
        serde_json::json!({"prompt": "hi", "n": 2, "max_tokens": 4, "temperature": 2.5}),
        serde_json::json!({
            "prompt": ["hi", "there"], "max_tokens": 0, "echo": true,
            "temperature": 2.5,
        }),
    ] {
        let mut serving = replay_serving(false, &[1], false);
        serving.model_defaults.declared = Some(dsv41_package_sampling_with_temperature_range());
        let reply = run_handle_request(&mut serving, "/v1/completions", body.clone());
        assert!(
            status_line(&reply).starts_with("HTTP/1.1 400"),
            "{body}: {reply}"
        );
        let frame = json_body(&reply);
        assert_eq!(
            frame["error"]["type"], "invalid_request_error",
            "{body}: {reply}"
        );
        assert_eq!(frame["error"]["code"], "invalid_request", "{body}: {reply}");
        assert_eq!(frame["error"]["message"], refusal, "{body}: {reply}");
    }
}
