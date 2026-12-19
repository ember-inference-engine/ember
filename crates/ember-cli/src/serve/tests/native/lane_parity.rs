//! The batched publication lane against the single-request lane, on recorded
//! agent replies.
//!
//! A C1 request can take the single path (`Serving::handle_request` and the
//! sink in `handle.rs`); every rung at C≥2 is a continuous-admission lane
//! published by `stream_delta`/`finish_lane`. The fleet-wide fidelity audits
//! (`docs/1182`, #1965, #1978, #1988) drove the single lane. These tests pin
//! the lane the ladder actually uses to the same published bytes, the same
//! channels and the same terminal choice on the recorded reply pool, and check
//! that its assembled calls still match the recording.
use super::*;

/// Reply shapes the pool exercises, one slot each: tool-first with no
/// reasoning (`real-13:0`), prose then a call (`real-06-k:0`), two parallel
/// calls (`real-32:3`), long escaped arguments in two calls (`real-11:8`), a
/// 12 KiB reply (`real-63:1`) and multibyte text (`real-30:11`).
const RECORDED_REPLY_SLOTS: [(&str, usize); 6] = [
    ("real-13", 0),
    ("real-06-k", 0),
    ("real-32", 3),
    ("real-11", 8),
    ("real-63", 1),
    ("real-30", 11),
];

/// One turn's recorded assistant reply and the trace's shared request body.
/// `turn` indexes the prefix chain, as `publication_inputs.py` does.
fn recorded_reply(trace: &str, turn: usize) -> (serde_json::Value, serde_json::Value) {
    let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tools/agent-replay/traces")
        .join(format!("{trace}.json.gz"));
    let file = std::fs::File::open(&path)
        .unwrap_or_else(|error| panic!("open {}: {error}", path.display()));
    let trace: serde_json::Value = serde_json::from_reader(flate2::read::GzDecoder::new(file))
        .unwrap_or_else(|error| panic!("parse {}: {error}", path.display()));
    let chain = trace["turns"].as_array().expect("turns");
    let previous = chain.get(turn).expect("turn");
    let following = chain.get(turn + 1).expect("following turn");
    let position = previous["messages"].as_array().expect("messages").len();
    let following = following["messages"]
        .as_array()
        .expect("following messages");
    let message = following
        .get(position)
        .unwrap_or_else(|| panic!("{trace}:{turn}: no appended assistant message"))
        .clone();
    assert_eq!(message["role"], "assistant", "{trace}:{turn}");
    (message, trace["request"].clone())
}

/// The reply's own tokens, rendered by the reference encoder exactly as
/// `real_reply_cost` does: the generation starts after the prompt's open
/// thinking marker, so the assistant message alone is the model's bytes.
fn reply_ids(
    tokenizer: &ember_core::Tokenizer,
    encoder: &ember_core::dsml::DsmlEncoder,
    message: &serde_json::Value,
) -> Vec<u32> {
    let mut output = message.clone();
    output["wo_eos"] = true.into();
    let case = ember_core::dsml::Case::from_vector(
        &serde_json::json!({"context": [{"role":"user","content":""}],
            "messages": [output], "thinking_mode": "thinking", "drop_thinking": false}),
        " ",
    )
    .expect("recorded reply renders");
    let text = encoder.render_case_prompt(&case).expect("reference render");
    tokenizer
        .encode_prompt(&text.text, &text.special_ranges)
        .expect("reference encode")
}

/// Publish the same reply through the batched lane (`stream_delta`, the lane
/// sink's writer) and the single-request lane, returning both wire bodies.
fn publish_streams(
    request: &serde_json::Value,
    tokenizer: &ember_core::Tokenizer,
    ids: &[u32],
    width: usize,
    finalize: bool,
) -> (String, String) {
    let (conn, batch_client) = deferred_pair();
    let batch_reader = std::thread::spawn(move || read_reply(batch_client));
    let mut live = test_live(conn);
    live.req = request.clone().into();
    live.reasoning_expected = true;
    live.native = Some(recorded_native_stream(request));
    let (mut single_conn, single_client) = deferred_pair();
    single_conn.begin_sse().expect("single SSE header");
    let single_reader = std::thread::spawn(move || read_reply(single_client));
    let mut native = Some(recorded_native_stream(request));
    let (mut role, mut saw_tool) = (false, false);
    for start in (0..ids.len()).step_by(width) {
        let end = (start + width).min(ids.len());
        live.out.extend_from_slice(&ids[start..end]);
        stream_delta(&mut live, tokenizer, false).expect("batched publication");
        stream_single_request_native(
            &mut single_conn,
            request,
            &ids[..end],
            false,
            &mut native,
            true,
            &mut role,
            &live.chunk,
            tokenizer,
            false,
            false,
            &mut saw_tool,
            None,
        )
        .expect("single publication");
    }
    if finalize {
        stream_delta(&mut live, tokenizer, true).expect("batched finalization");
        stream_single_request_native(
            &mut single_conn,
            request,
            ids,
            false,
            &mut native,
            true,
            &mut role,
            &live.chunk,
            tokenizer,
            true,
            false,
            &mut saw_tool,
            None,
        )
        .expect("single finalization");
    }
    live.sink.release_deferred();
    single_conn.release_deferred();
    drop(live);
    drop(single_conn);
    (
        batch_reader.join().expect("batch reader"),
        single_reader.join().expect("single reader"),
    )
}

/// Finish the same reply on both paths and return each path's terminal
/// `choices[0]`: the batched lane's `finish_reply` and the single path's
/// `chat_reply_wire_streamed`, both over the state their own stream built.
fn finish_choices(
    serving: &mut Serving,
    request: &serde_json::Value,
    tokenizer: &ember_core::Tokenizer,
    ids: &[u32],
    width: usize,
) -> (serde_json::Value, serde_json::Value) {
    let (conn, _batch_client) = deferred_pair();
    let mut live = test_live(conn);
    live.req = request.clone().into();
    live.reasoning_expected = true;
    live.native = Some(recorded_native_stream(request));
    live.ids = Vec::new().into();
    live.budget = 4096;
    live.generated = ids.len();
    live.stopped = true;
    live.out.extend_from_slice(ids);
    stream_delta(&mut live, tokenizer, true).expect("batched finalizing publication");
    let (mut single_conn, _single_client) = deferred_pair();
    single_conn.begin_sse().expect("single SSE header");
    let mut native = Some(recorded_native_stream(request));
    let (mut role, mut saw_tool) = (false, false);
    for start in (0..ids.len()).step_by(width) {
        let end = (start + width).min(ids.len());
        stream_single_request_native(
            &mut single_conn,
            request,
            &ids[..end],
            false,
            &mut native,
            true,
            &mut role,
            &live.chunk,
            tokenizer,
            false,
            false,
            &mut saw_tool,
            None,
        )
        .expect("single publication");
    }
    stream_single_request_native(
        &mut single_conn,
        request,
        ids,
        false,
        &mut native,
        true,
        &mut role,
        &live.chunk,
        tokenizer,
        true,
        false,
        &mut saw_tool,
        None,
    )
    .expect("single finalization");
    let native_config = native.as_ref().map(|s| s.parser.shared_config());
    let cursors = native.as_mut().and_then(NativeStream::take_single_cursors);
    let streamed = cursors.as_deref().map(|c| StreamedFinish {
        publication: &c.publication,
        native: native.as_mut(),
        reasoning_expected: true,
        cached_stops: Some(c.stops.as_slice()),
    });
    let single = chat_reply_wire_streamed(
        &*serving,
        tokenizer,
        request,
        &live.chunk.id,
        &live.stamp,
        &[],
        ids,
        &live.resume,
        true,
        EosPolicy::default(),
        ids.len(),
        None,
        &[],
        0.0,
        &crate::modality::MediaSpans::default(),
        native_config,
        true,
        streamed,
        None,
    )
    .expect("single finish");
    let batched = serving
        .finish_reply(&mut live, 0.0)
        .expect("batched finish");
    (
        batched.body["choices"][0].clone(),
        single.body["choices"][0].clone(),
    )
}

/// The assembled call must be the recorded one, so a lane that lost every call
/// cannot pass by losing it identically on both paths.
fn assert_calls_match_recording(label: &str, arguments: &[String], message: &serde_json::Value) {
    let calls = message["tool_calls"].as_array().expect("recorded calls");
    assert_eq!(arguments.len(), calls.len(), "{label}: call count");
    for (index, (argument, call)) in arguments.iter().zip(calls).enumerate() {
        let batched: serde_json::Value = serde_json::from_str(argument).unwrap_or_else(|error| {
            panic!("{label}: call {index} arguments are not JSON: {error}: {argument}")
        });
        let recorded: serde_json::Value = serde_json::from_str(
            call["function"]["arguments"]
                .as_str()
                .expect("recorded arguments"),
        )
        .expect("recorded arguments are JSON");
        assert_eq!(batched, recorded, "{label}: call {index} arguments");
    }
}

#[test]
fn batched_lane_publishes_the_single_lane_stream_on_recorded_replies() {
    let tokenizer = crate::recipe_conformance::tokenizer();
    let encoder = ember_core::dsml::DsmlEncoder::from_builtin_asset();
    for (trace, turn) in RECORDED_REPLY_SLOTS {
        let (message, request) = recorded_reply(trace, turn);
        let ids = reply_ids(&tokenizer, &encoder, &message);
        for width in [1usize, 8] {
            for finalize in [false, true] {
                let label = format!("{trace}:{turn} width={width} finalize={finalize}");
                let (batched, single) =
                    publish_streams(&request, &tokenizer, &ids, width, finalize);
                assert_eq!(batched, single, "{label}: published bytes");
                let batched_channels = native_sse_channels(&batched);
                assert_eq!(
                    batched_channels,
                    native_sse_channels(&single),
                    "{label}: published channels"
                );
                assert_calls_match_recording(&label, &batched_channels.1, &message);
            }
        }
    }
}

#[test]
fn batched_lane_finishes_with_the_single_lane_choice_on_recorded_replies() {
    let tokenizer = crate::recipe_conformance::tokenizer();
    let encoder = ember_core::dsml::DsmlEncoder::from_builtin_asset();
    let mut serving = replay_dsv41_serving(&[], true);
    crate::serve::agent_conformance::install_recipe_frontend(&mut serving);
    for (trace, turn) in RECORDED_REPLY_SLOTS {
        let (message, request) = recorded_reply(trace, turn);
        let ids = reply_ids(&tokenizer, &encoder, &message);
        for width in [1usize, 8] {
            let label = format!("{trace}:{turn} width={width}");
            let (batched, single) = finish_choices(&mut serving, &request, &tokenizer, &ids, width);
            assert_eq!(batched, single, "{label}: terminal choice");
            assert_eq!(batched["finish_reason"], "tool_calls", "{label}");
            let arguments: Vec<String> = batched["message"]["tool_calls"]
                .as_array()
                .unwrap_or_else(|| panic!("{label}: no tool calls"))
                .iter()
                .map(|call| {
                    call["function"]["arguments"]
                        .as_str()
                        .expect("arguments")
                        .to_owned()
                })
                .collect();
            assert_calls_match_recording(&label, &arguments, &message);
        }
    }
}
