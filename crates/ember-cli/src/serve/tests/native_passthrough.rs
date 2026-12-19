//! The model-mistake passthrough tests: an undeclared native call, an
//! unparseable argument value and a cap inside a frame are answers with a
//! normal finish reason, not terminal errors (`#998`).
use super::*;
use crate::serve::tests::native::recorded_native_frontend;

/// A capped frame is the reference `finish_reason: length` case. The reply
/// carries the partial call and names the anomaly; it is not a failure.
#[test]
fn native_cap_inside_a_call_is_observed_as_an_anomaly() {
    let reply = native_tool_reply_observed(
        &native_qwen_frontend(),
        &native_tool_request(true, "auto"),
        "<tool_call>\n<function=lookup>\n<parameter=query>\nx",
        None,
        false,
        false,
        "r",
        ChoiceFrame::Open,
    )
    .unwrap()
    .unwrap();
    assert_eq!(reply.finish, "length");
    assert_eq!(
        reply.anomaly,
        Some(ember_core::tool_parser::NativeAnomaly::CappedIncompleteCall)
    );
    assert_eq!(reply.message["tool_calls"][0]["function"]["name"], "lookup");
}

/// A JSON-looking value that does not parse reaches the client as the raw
/// string the model wrote, so `arguments` stays a valid JSON object. This is
/// the DeepSeek `arguments` contract and the non-strict helios fallback.
#[test]
fn native_malformed_argument_value_is_passed_through() {
    let text = "<tool_call>\n<function=lookup>\n<parameter=query>\n{\"a\":\n</parameter>\n</function>\n</tool_call>";
    let reply = native_tool_reply_observed(
        &native_qwen_frontend(),
        &native_tool_request(true, "auto"),
        text,
        None,
        true,
        false,
        "r",
        ChoiceFrame::Open,
    )
    .unwrap()
    .unwrap();
    assert_eq!(reply.finish, "tool_calls");
    assert_eq!(
        reply.anomaly,
        Some(ember_core::tool_parser::NativeAnomaly::MalformedArguments)
    );
    assert_eq!(
        reply.message["tool_calls"][0]["function"]["arguments"],
        r#"{"query":"{\"a\":"}"#
    );
}

/// The fleet's fault at the serving seam: an example DSML frame in prose with
/// an undeclared placeholder name, then a real call to a declared tool. The
/// example is content verbatim; the real call is the turn's call.
#[test]
fn a_streamed_example_frame_is_text_and_the_real_call_answers() {
    const EXAMPLE: &str = "The format is:\n\n```\n\
        <｜DSML｜ calls>\n\
        <｜DSML｜ invoke name=\"NAME\">\n\
        <｜DSML｜ parameter name=\"query\" string=\"true\">x</｜DSML｜ parameter>\n\
        </｜DSML｜ invoke>\n\
        </｜DSML｜ calls>\n```\n\n";
    const REAL: &str = "<｜DSML｜ calls>\n\
        <｜DSML｜ invoke name=\"lookup\">\n\
        <｜DSML｜ parameter name=\"query\" string=\"true\">x</｜DSML｜ parameter>\n\
        </｜DSML｜ invoke>\n\
        </｜DSML｜ calls>";
    let full = format!("{EXAMPLE}{REAL}");
    let (tokenizer, char_ids) = char_tokenizer(&full);
    let ids: Vec<u32> = full.chars().map(|ch| char_ids[&ch]).collect();
    let (conn, client) = pair();
    let mut live = test_live(conn);
    live.sink.begin_sse().expect("SSE header");
    let mut request = native_tool_request(true, "auto");
    request["messages"] = serde_json::json!([{"role": "user", "content": "hi"}]);
    let plan = crate::grammar_serve::tool_plan(&request)
        .expect("tool plan parses")
        .expect("a constraining plan");
    let format = recorded_native_frontend()
        .native_format()
        .expect("deepseek native format");
    live.req = request.into();
    live.out = ids;
    live.native = Some(NativeStream::new(
        native_parser_config(&plan, format, ChoiceFrame::Open),
        "resp",
    ));
    stream_native_delta(&mut live, &tokenizer, true).expect("complete native stream");
    live.done = true;
    let dir = std::env::temp_dir().join(format!(
        "ember-native-example-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos())
    ));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let log_path = dir.join("requests.jsonl");
    let mut serving = replay_serving(false, &[], true);
    serving.tokenizer = std::sync::Arc::new(tokenizer);
    serving.chat = recorded_native_frontend();
    serving.metrics.request_log = Some(std::sync::Arc::new(
        crate::dogfood::RequestLog::for_test(
            &log_path,
            crate::dogfood::REQUEST_LOG_ROTATE_BYTES,
            "cpu-test",
        )
        .expect("open request log"),
    ));
    serving.capture = Some(
        crate::dogfood::RequestCapture::failures_only(&dir)
            .expect("failure capture")
            .into(),
    );
    let mut first_error = None;
    assert!(
        serving.finish_lane(live, &mut first_error).is_none(),
        "the lane is answered"
    );
    assert!(first_error.is_none(), "not a failure: {first_error:?}");
    let reply = read_reply(client);
    let frames = data_frames(&reply);
    let terminal = frames
        .last()
        .unwrap_or_else(|| panic!("no terminal frame; reply: {reply:?}"));
    assert!(terminal.get("error").is_none(), "no error frame: {reply}");
    assert_eq!(
        terminal["choices"][0]["finish_reason"], "tool_calls",
        "{reply}"
    );
    assert!(reply.ends_with("data: [DONE]\n\n"), "{reply}");
    let content: String = frames
        .iter()
        .filter_map(|frame| frame["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(content, EXAMPLE, "the example is content verbatim");
    let mut indices = std::collections::BTreeSet::new();
    let mut names = Vec::new();
    for frame in &frames {
        for call in frame["choices"][0]["delta"]["tool_calls"]
            .as_array()
            .into_iter()
            .flatten()
        {
            indices.insert(call["index"].as_u64());
            if let Some(name) = call["function"]["name"].as_str() {
                names.push(name.to_owned());
            }
        }
    }
    assert_eq!(indices.len(), 1, "only the real call: {reply}");
    assert_eq!(names, vec!["lookup".to_owned()], "{reply}");

    let text = std::fs::read_to_string(&log_path).expect("request log");
    let record: serde_json::Value =
        serde_json::from_str(text.lines().next().expect("one record")).expect("JSON record");
    assert_eq!(record["status"], 200);
    assert_eq!(record["finish_reason"], "tool_calls");
    assert_eq!(record["error_class"], "tool_frame_undeclared_as_text");
    assert_eq!(record["tool_calls"], 1);
    assert_eq!(record["tool_calls_parsed"], 1);
    // The client got the parsed call and the example text. The call makes the
    // outcome `calls`; the example's three opening markers are in the content
    // the client received, so the count is three, not zero.
    assert_eq!(record["frame_outcome"], "calls");
    assert_eq!(record["frame_markers"], 3);

    let bundle = std::fs::read_dir(&dir)
        .expect("capture dir")
        .map(|entry| entry.expect("entry").path())
        .find(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.starts_with("failure-"))
        })
        .expect("one failure bundle");
    let file = std::fs::File::open(&bundle).expect("bundle");
    let mut decoder = flate2::read::GzDecoder::new(file);
    let trace: serde_json::Value = serde_json::from_reader(&mut decoder).expect("trace");
    assert_eq!(
        trace["source"]["failure_class"],
        "tool_frame_undeclared_as_text"
    );
    assert!(
        trace["source"]["raw_completion"]
            .as_str()
            .is_some_and(|raw| raw.contains("name=\"NAME\"")),
        "{trace}"
    );
    // The two files join by request id, not by a timestamp guess.
    assert_eq!(trace["source"]["request_id"], record["request_id"]);
    assert_eq!(
        record["failure_bundle"].as_str(),
        bundle.file_name().and_then(|name| name.to_str())
    );
    assert!(trace["source"]["session"].is_null());
    std::fs::remove_dir_all(dir).ok();
}

/// The previous session's fatal shape at the serving seam: an example invoke
/// that never closes in the reply, then a real declared call. The example is
/// content; the real call is the turn's call.
#[test]
fn an_unclosed_example_invoke_leaves_the_real_call() {
    let text = "<｜DSML｜ calls>\n\
        <｜DSML｜ invoke name=\"NAME\">\n\
        <｜DSML｜ parameter name=\"query\" string=\"true\">x\n\
        <｜DSML｜ calls>\n\
        <｜DSML｜ invoke name=\"lookup\">\n\
        <｜DSML｜ parameter name=\"query\" string=\"true\">x</｜DSML｜ parameter>\n\
        </｜DSML｜ invoke>\n\
        </｜DSML｜ calls>";
    let reply = native_tool_reply_observed(
        &recorded_native_frontend(),
        &native_tool_request(true, "auto"),
        text,
        None,
        true,
        false,
        "r",
        ChoiceFrame::Open,
    )
    .expect("the frame is text, the real call is a call")
    .expect("native plan");
    assert_eq!(reply.finish, "tool_calls");
    let calls = reply.message["tool_calls"]
        .as_array()
        .expect("the real call");
    assert_eq!(calls.len(), 1, "{}", reply.message);
    assert_eq!(calls[0]["function"]["name"], "lookup");
    assert!(
        reply.message["content"]
            .as_str()
            .is_some_and(|content| content.contains("name=\"NAME\"")),
        "the example is content: {}",
        reply.message
    );
    assert_eq!(
        reply.anomaly,
        Some(ember_core::tool_parser::NativeAnomaly::UndeclaredFrameAsText)
    );
}

/// An undeclared frame with no real call after it is the whole answer: text,
/// `stop`, no call, and the counter names the case. The single-request
/// (`handle`) path is exercised because it owns its own sink.
#[test]
fn the_single_path_undeclared_frame_is_text_and_logged() {
    let full = "<tool_call>\n<function=reply>\n<parameter=text>\nhi\n</parameter>\n</function>\n</tool_call>";
    let (_tokenizer, char_ids) = replay_tokenizer();
    let tokens: Vec<u32> = full.chars().map(|ch| char_ids[&ch]).collect();
    let mut serving = replay_serving(false, &tokens, true);
    serving.chat = native_qwen_frontend();
    // The replay kernel has no KV; the native prompt is longer than the
    // two-token smoke prompt, so give it a wider page.
    serving.page_tokens = 64;
    let dir = std::env::temp_dir().join(format!(
        "ember-native-single-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos())
    ));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let log_path = dir.join("requests.jsonl");
    serving.metrics.request_log = Some(std::sync::Arc::new(
        crate::dogfood::RequestLog::for_test(
            &log_path,
            crate::dogfood::REQUEST_LOG_ROTATE_BYTES,
            "cpu-test",
        )
        .expect("open request log"),
    ));
    let mut body = native_tool_request(true, "auto");
    body["messages"] = serde_json::json!([{"role": "user", "content": "hi"}]);
    body["stream"] = serde_json::json!(true);
    body["max_tokens"] = serde_json::json!(64);
    let (server, client) = pair();
    serving
        .handle(
            server.stream,
            "POST".to_string(),
            "/v1/chat/completions".to_string(),
            serde_json::to_vec(&body).expect("chat body"),
            String::new(),
            Some(std::time::Instant::now()),
        )
        .expect("the single path serves");
    let reply = read_reply(client);
    let frames = data_frames(&reply);
    let Some(terminal) = frames.last() else {
        panic!("no terminal frame; reply: {reply}");
    };
    assert!(terminal.get("error").is_none(), "no error frame: {reply}");
    assert_eq!(terminal["choices"][0]["finish_reason"], "stop", "{reply}");
    assert!(reply.ends_with("data: [DONE]\n\n"), "{reply}");
    assert!(
        !reply.contains("tool_calls"),
        "an example publishes no call: {reply}"
    );
    let text = std::fs::read_to_string(&log_path).expect("request log");
    let record: serde_json::Value =
        serde_json::from_str(text.lines().next().expect("one record")).expect("JSON record");
    assert_eq!(record["status"], 200);
    assert_eq!(record["finish_reason"], "stop");
    assert_eq!(record["error_class"], "tool_frame_undeclared_as_text");
    assert_eq!(record["tool_calls"], 0);
    std::fs::remove_dir_all(dir).ok();
}

/// A malformed frame is a failed tool call, not an answer. Text plus `stop`
/// ends an agent loop; `500 native_tool_frame_malformed` is what the reference
/// engine returns and what omp retries.
#[test]
fn every_malformed_native_frame_is_a_retryable_error() {
    let cases = [
        (
            "two openers",
            "<tool_call>\n<tool_call>\n<function=lookup>\n<parameter=query>\nx\n</parameter>\n</function>\n</tool_call>",
        ),
        (
            "attribute without value",
            "<tool_call>\n<function=>\n<parameter=query>\nx\n</parameter>\n</function>\n</tool_call>",
        ),
        (
            "frame closed by the wrong tag",
            "<tool_call>\n<function=lookup>\n<parameter=query>\nx\n</parameter>\n</tool_call>",
        ),
        (
            "nested function frame",
            "<tool_call>\n<function=lookup>\n<function=other>\n<parameter=query>\nx\n</parameter>\n</function>\n</tool_call>",
        ),
    ];
    for (name, text) in cases {
        let error = native_tool_reply_observed(
            &native_qwen_frontend(),
            &native_tool_request(true, "auto"),
            text,
            None,
            true,
            false,
            "r",
            ChoiceFrame::Open,
        )
        .err()
        .unwrap_or_else(|| panic!("{name}: a malformed frame must fail the turn"));
        let refusal = error
            .downcast_ref::<NativeToolRefusal>()
            .unwrap_or_else(|| panic!("{name}: typed refusal: {error:#}"));
        assert_eq!(refusal.status, 500, "{name}");
        assert_eq!(
            refusal.code, "native_tool_frame_malformed",
            "{name}: {refusal:?}"
        );
        assert!(
            refusal
                .raw_completion
                .as_deref()
                .is_some_and(|raw| raw == text),
            "{name}: the raw frame is captured"
        );
    }
}

/// A frame truncated at EOS is the cap's shape: the stream already published
/// the call prefix, a started stream cannot be retried, and the partial call
/// is reported with `length`. The request log names the model's stop.
#[test]
fn a_truncated_native_frame_is_a_partial_call_with_length() {
    let text = "<tool_call>\n<function=lookup>\n<parameter=query>\nx";
    let reply = native_tool_reply_observed(
        &native_qwen_frontend(),
        &native_tool_request(true, "auto"),
        text,
        None,
        true,
        false,
        "r",
        ChoiceFrame::Open,
    )
    .expect("the truncated frame is a partial call")
    .expect("native plan");
    assert_eq!(reply.finish, "length");
    assert_eq!(
        reply.anomaly,
        Some(ember_core::tool_parser::NativeAnomaly::StoppedIncompleteCall)
    );
    assert_eq!(
        super::native_anomaly_class(ember_core::tool_parser::NativeAnomaly::StoppedIncompleteCall),
        "native_tool_stopped_incomplete",
        "the request log names the model's stop, not the cap"
    );
    let calls = reply.message["tool_calls"].as_array().expect("one call");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0]["function"]["name"], "lookup");
    assert_eq!(
        calls[0]["function"]["arguments"], r#"{"query":"#,
        "the published argument prefix, never a fabricated close"
    );
    assert_eq!(reply.message["content"], serde_json::Value::Null);
}

/// c85273: EOS at 533/8192 with a closed invoke and calls block, but three
/// parameter opens and only two closes. The payload and names are synthetic.
#[test]
fn c64_closed_dsml_frame_with_an_unclosed_first_parameter_returns_the_emitted_prefix() {
    const TAIL: &str =
        "<｜DSML｜ parameter name=\"second\" string=\"true\">b</｜DSML｜ parameter>\n\
        <｜DSML｜ parameter name=\"third\">c</｜DSML｜ parameter>\n\
        </｜DSML｜ invoke>\n</｜DSML｜ calls>";
    let request = native_tool_request(true, "auto");
    let quoted = serde_json::to_string(TAIL).unwrap();
    // Attribute values were redacted. Both settings leave the first value
    // open, but only string="true" publishes its bytes before the value closes.
    for string in [true, false] {
        let answer = format!(
            "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"lookup\">\n\
             <｜DSML｜ parameter name=\"query\" string=\"{string}\">{TAIL}"
        );
        // With one character per token, synthetic reasoning reproduces the
        // observed output count without copying the private completion.
        let reasoning = "x".repeat(533 - "</think>\n\n".len() - answer.chars().count());
        let full = format!("{reasoning}</think>\n\n{answer}");
        let (tokenizer, char_ids) = char_tokenizer(&full);
        let ids: Vec<_> = full.chars().map(|ch| char_ids[&ch]).collect();
        let (conn, client) = pair();
        let mut live = test_live(conn);
        live.sink.begin_sse().expect("SSE header");
        live.req = request.clone().into();
        live.budget = 8192;
        live.reasoning_expected = true;
        live.native = Some(super::native::recorded_native_stream(&request));
        let split = ids.len() - TAIL.chars().count();
        live.out.extend_from_slice(&ids[..split]);
        stream_native_delta(&mut live, &tokenizer, false).unwrap();
        live.out.extend_from_slice(&ids[split..]);
        live.generated = live.out.len();
        live.stopped = true;
        live.done = true;
        stream_native_delta(&mut live, &tokenizer, true).unwrap();

        let mut serving = replay_serving(false, &[], false);
        serving.chat = recorded_native_frontend();
        serving.tokenizer = std::sync::Arc::new(tokenizer);
        let mut error = None;
        assert!(serving.finish_lane(live, &mut error).is_none());
        assert!(error.is_none(), "{error:?}");
        let wire = read_reply(client);
        let frames = data_frames(&wire);
        assert!(frames.iter().all(|f| f.get("error").is_none()), "{wire}");
        let finishes: Vec<_> = frames
            .iter()
            .filter_map(|f| f["choices"][0]["finish_reason"].as_str())
            .collect();
        assert_eq!(finishes, ["length"]);
        assert!(wire.ends_with("data: [DONE]\n\n"));
        let (_, streamed, _) = super::native::native_sse_channels(&wire);

        let reply = native_tool_reply_observed(
            &recorded_native_frontend(),
            &request,
            &answer,
            Some(reasoning),
            true,
            false,
            "resp",
            ChoiceFrame::Open,
        )
        .expect("model EOS with a published argument is not a structural 500")
        .expect("DSML plan");
        assert_eq!(reply.finish, "length");
        assert_eq!(
            reply.anomaly,
            Some(ember_core::tool_parser::NativeAnomaly::StoppedIncompleteCall)
        );
        let calls = reply.message["tool_calls"].as_array().unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["function"]["name"], "lookup");
        let [prefix] = streamed.as_slice() else {
            panic!("expected one emitted argument prefix, got {streamed:?}");
        };
        assert_eq!(calls[0]["function"]["arguments"], prefix.as_str());
        let value = prefix.strip_prefix(r#"{"query": "#).unwrap();
        if string {
            // The parser emits whole string fragments; the last short one is
            // held. The nested tags are bytes of this value, not other keys.
            assert!(value.contains(r#"name=\"third\""#));
            assert!(quoted.strip_suffix('"').unwrap().starts_with(value));
        } else {
            assert!(value.is_empty(), "a typed value is held until close");
        }
    }
}

/// A structural frame refusal followed by prose is still the retryable failed
/// call: only a *truncated* frame becomes the partial-call answer.
#[test]
fn a_structural_frame_refusal_is_a_retryable_error() {
    let text = "<tool_call>\n<tool_call>\n<function=lookup>\n<parameter=query>\nx\n</parameter>\n</function>\n</tool_call>\ntrailing prose";
    let error = native_tool_reply_observed(
        &native_qwen_frontend(),
        &native_tool_request(true, "auto"),
        text,
        None,
        true,
        false,
        "r",
        ChoiceFrame::Open,
    )
    .err()
    .expect("a structural refusal must fail the turn");
    let refusal = error
        .downcast_ref::<NativeToolRefusal>()
        .expect("typed refusal");
    assert_eq!(refusal.status, 500);
    assert_eq!(refusal.code, "native_tool_frame_malformed");
}

/// The streaming shape: one terminal error frame with the retryable code, no
/// success finish, no `[DONE]`, and the raw completion in the bundle.
#[test]
fn a_streamed_malformed_frame_is_a_retryable_error() {
    let full = "<tool_call>\n<tool_call>\n<function=lookup>\n<parameter=query>\nxy";
    let (tokenizer, char_ids) = replay_tokenizer();
    let ids: Vec<u32> = full.chars().map(|ch| char_ids[&ch]).collect();
    let (conn, client) = pair();
    let mut live = test_live(conn);
    live.sink.begin_sse().expect("SSE header");
    let mut request = native_tool_request(true, "auto");
    request["messages"] = serde_json::json!([{"role": "user", "content": "hi"}]);
    request["stream"] = serde_json::json!(true);
    let plan = crate::grammar_serve::tool_plan(&request)
        .expect("tool plan parses")
        .expect("a constraining plan");
    let format = native_qwen_frontend()
        .native_format()
        .expect("qwen native format");
    live.req = request.into();
    live.out = ids;
    live.native = Some(NativeStream::new(
        native_parser_config(&plan, format, ChoiceFrame::Open),
        "resp",
    ));
    stream_native_delta(&mut live, &tokenizer, true).expect("truncated native stream");
    let failure = live
        .failure
        .as_ref()
        .expect("the lane failed its tool call");
    let refusal = failure
        .downcast_ref::<NativeToolRefusal>()
        .expect("typed native refusal");
    assert_eq!(refusal.status, 500);
    assert_eq!(refusal.code, "native_tool_frame_malformed");
    live.stopped = true;
    live.done = true;
    let dir = std::env::temp_dir().join(format!(
        "ember-native-frame-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos())
    ));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let log_path = dir.join("requests.jsonl");
    let mut serving = replay_serving(false, &[], false);
    serving.chat = native_qwen_frontend();
    serving.metrics.request_log = Some(std::sync::Arc::new(
        crate::dogfood::RequestLog::for_test(
            &log_path,
            crate::dogfood::REQUEST_LOG_ROTATE_BYTES,
            "cpu-test",
        )
        .expect("open request log"),
    ));
    serving.capture = Some(
        crate::dogfood::RequestCapture::failures_only(&dir)
            .expect("failure capture")
            .into(),
    );
    let mut first_error = None;
    assert!(
        serving.finish_lane(live, &mut first_error).is_none(),
        "the lane is answered"
    );
    let _ = first_error;
    let reply = read_reply(client);
    let frames = data_frames(&reply);
    let errors: Vec<_> = frames
        .iter()
        .filter(|frame| frame.get("error").is_some())
        .collect();
    assert_eq!(errors.len(), 1, "exactly one terminal error: {reply}");
    assert_eq!(
        errors[0]["error"]["type"], "server_error",
        "the retryable class is in the envelope: {reply}"
    );
    assert_eq!(
        errors[0]["error"]["code"], "native_tool_frame_malformed",
        "{reply}"
    );
    assert!(
        !reply.contains("data: [DONE]"),
        "a failed stream has no success terminator: {reply}"
    );
    assert!(
        !frames.iter().any(|frame| {
            frame["choices"][0]
                .get("finish_reason")
                .is_some_and(|finish| !finish.is_null())
        }),
        "a failed stream has no success finish: {reply}"
    );

    let text = std::fs::read_to_string(&log_path).expect("request log");
    let record: serde_json::Value =
        serde_json::from_str(text.lines().next().expect("one record")).expect("JSON record");
    assert_eq!(record["status"], 200, "SSE 200 was already committed");
    assert_eq!(record["finish_reason"], "error");
    assert_eq!(record["error_class"], "native_tool_parse");
    assert_eq!(record["tool_calls"], 0);
    // The client received the typed error frame and no body, so the frame
    // outcome is `error` and no frame marker reached it.
    assert_eq!(record["frame_outcome"], "error");
    assert_eq!(record["frame_markers"], 0);

    let bundle = std::fs::read_dir(&dir)
        .expect("capture dir")
        .map(|entry| entry.expect("entry").path())
        .find(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.starts_with("failure-"))
        })
        .expect("one failure bundle");
    let file = std::fs::File::open(&bundle).expect("bundle");
    let mut decoder = flate2::read::GzDecoder::new(file);
    let trace: serde_json::Value = serde_json::from_reader(&mut decoder).expect("trace");
    assert_eq!(trace["source"]["failure_class"], "native_tool_parse");
    assert_eq!(
        trace["source"]["generated_token_ids"],
        serde_json::json!(full.chars().map(|ch| char_ids[&ch]).collect::<Vec<_>>())
    );
    assert!(
        trace["source"]["raw_completion"]
            .as_str()
            .is_some_and(|raw| raw.contains("<function=lookup>")),
        "{trace}"
    );
    assert_eq!(trace["source"]["request_id"], record["request_id"]);
    assert_eq!(
        record["failure_bundle"].as_str(),
        bundle.file_name().and_then(|name| name.to_str())
    );
    std::fs::remove_dir_all(dir).ok();
}

/// A terminal forced-choice refusal carries its own visible completion, so a
/// seam with no token vector (a feed refusal inside the sink) still writes the
/// raw model output to the bundle.
#[test]
fn a_forced_choice_terminal_captures_the_refusals_raw_completion() {
    let dir = std::env::temp_dir().join(format!(
        "ember-native-terminal-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos())
    ));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let mut serving = replay_serving(false, &[], false);
    serving.capture = Some(
        crate::dogfood::RequestCapture::failures_only(&dir)
            .expect("failure capture")
            .into(),
    );
    let mut refusal = NativeToolRefusal::parse("undeclared tool missing__lookup under required");
    refusal.raw_completion = Some("<tool_call><function=missing__lookup></tool_call>".into());
    let error = anyhow::Error::new(refusal);
    let mut request = native_tool_request(true, "required");
    request["messages"] = serde_json::json!([{"role": "user", "content": "hi"}]);
    serving.capture_native_terminal(
        &request,
        &[],
        8,
        &error,
        "chatcmpl-terminal",
        Some("cell/s1"),
    );
    let bundle = std::fs::read_dir(&dir)
        .expect("capture dir")
        .map(|entry| entry.expect("entry").path())
        .find(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.starts_with("failure-"))
        })
        .expect("one failure bundle");
    let file = std::fs::File::open(&bundle).expect("bundle");
    let mut decoder = flate2::read::GzDecoder::new(file);
    let trace: serde_json::Value = serde_json::from_reader(&mut decoder).expect("trace");
    assert_eq!(trace["source"]["failure_class"], "native_tool_parse");
    assert_eq!(
        trace["source"]["raw_completion"],
        "<tool_call><function=missing__lookup></tool_call>"
    );
    assert_eq!(trace["source"]["request_id"], "chatcmpl-terminal");
    assert_eq!(trace["source"]["session"], "cell/s1");
    assert_eq!(trace["source"]["frame_outcome"], "error");
    std::fs::remove_dir_all(dir).ok();
}

/// The forced-choice frame refusal is raised inside the streaming sink, so it
/// reaches the single-request `run` error arm, not the reply builder. That seam
/// must write the replay bundle too: one typed `invalid_tool_call` frame, no
/// `[DONE]`, and the raw malformed completion under `native_tool_parse`. The
/// truncated frame is the same code: a forced choice that ended inside its
/// frame cannot be satisfied.
#[test]
fn the_single_path_forced_malformed_frame_writes_its_terminal_bundle() {
    let cases = [
        (
            "contradictory frame",
            "<tool_call>\n<tool_call>\n<function=lookup>\n<parameter=query>\nx",
        ),
        (
            "truncated frame",
            "<tool_call>\n<function=lookup>\n<parameter=query>\nx",
        ),
    ];
    for (name, text) in cases {
        let (tokenizer, char_ids) = replay_tokenizer();
        let mut tokens: Vec<u32> = text.chars().map(|ch| char_ids[&ch]).collect();
        // The replay tokenizer also spells '<' as a byte-fallback ID. The
        // bundle must distinguish this stream from re-encoding the same text.
        tokens[0] = 1000 + u32::from(b'<');
        assert_eq!(tokenizer.decode_visible(&tokens).unwrap(), text);
        // The stream ends on a package stop id: a cap inside the frame is the
        // separate `length` case, not this refusal.
        let mut serving = replay_serving(false, &tokens, true);
        serving.chat = native_qwen_frontend();
        serving.page_tokens = 64;
        let dir = std::env::temp_dir().join(format!(
            "ember-native-forced-terminal-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        std::fs::create_dir_all(&dir).expect("temp dir");
        serving.capture = Some(
            crate::dogfood::RequestCapture::failures_only(&dir)
                .expect("failure capture")
                .into(),
        );
        let mut body = native_tool_request(true, "required");
        body["messages"] = serde_json::json!([{"role": "user", "content": "hi"}]);
        body["stream"] = serde_json::json!(true);
        body["max_tokens"] = serde_json::json!(64);
        let (server, client) = pair();
        let _ = serving
            .handle(
                server.stream,
                "POST".to_string(),
                "/v1/chat/completions".to_string(),
                serde_json::to_vec(&body).expect("chat body"),
                String::new(),
                Some(std::time::Instant::now()),
            )
            .expect_err("a forced choice must refuse");
        let reply = read_reply(client);
        let frames = data_frames(&reply);
        let errors: Vec<_> = frames
            .iter()
            .filter(|frame| frame.get("error").is_some())
            .collect();
        assert_eq!(
            errors.len(),
            1,
            "{name}: exactly one terminal error: {reply}"
        );
        assert_eq!(
            errors[0]["error"]["code"], "invalid_tool_call",
            "{name}: {reply}"
        );
        assert!(
            !reply.contains("data: [DONE]"),
            "{name}: a failed stream has no success terminator: {reply}"
        );
        assert!(
            !frames.iter().any(|frame| {
                frame["choices"][0]
                    .get("finish_reason")
                    .is_some_and(|finish| !finish.is_null())
            }),
            "{name}: a failed stream has no success finish: {reply}"
        );

        let bundle = std::fs::read_dir(&dir)
            .expect("capture dir")
            .map(|entry| entry.expect("entry").path())
            .find(|path| {
                path.file_name()
                    .and_then(|name| name.to_str())
                    .is_some_and(|name| name.starts_with("failure-"))
            })
            .unwrap_or_else(|| panic!("{name}: the terminal seam writes a failure bundle"));
        let file = std::fs::File::open(&bundle).expect("bundle");
        let mut decoder = flate2::read::GzDecoder::new(file);
        let trace: serde_json::Value = serde_json::from_reader(&mut decoder).expect("trace");
        assert_eq!(
            trace["source"]["failure_class"], "native_tool_parse",
            "{name}: {trace}"
        );
        let raw = trace["source"]["raw_completion"]
            .as_str()
            .unwrap_or_else(|| panic!("{name}: the refusal carries its raw completion"));
        assert!(
            text.starts_with(raw) && raw.contains("<tool_call>"),
            "{name}: the raw malformed frame is captured: {raw:?}"
        );
        assert_eq!(
            trace["source"]["generated_token_ids"],
            serde_json::json!(&tokens[..raw.len()]),
            "{name}: capture the refused prefix, not the rest of the replay"
        );
        std::fs::remove_dir_all(dir).ok();
    }
}

/// The buffered HTTP shape: a declared malformed frame is `500` with the
/// retryable code, not a 200 whose content happens to contain the frame.
#[test]
fn the_buffered_path_malformed_frame_is_http_500() {
    // A structural refusal (two openers), not a truncated frame: a truncated
    // frame is the partial-call answer the streaming cap shares.
    let text = "<tool_call>\n<tool_call>\n<function=lookup>\n<parameter=query>\nx\n</parameter>\n</function>\n</tool_call>";
    let (_tokenizer, char_ids) = replay_tokenizer();
    let tokens: Vec<u32> = text.chars().map(|ch| char_ids[&ch]).collect();
    let mut serving = replay_serving(false, &tokens, true);
    serving.chat = native_qwen_frontend();
    serving.page_tokens = 64;
    let mut body = native_tool_request(true, "auto");
    body["messages"] = serde_json::json!([{"role": "user", "content": "hi"}]);
    body["max_tokens"] = serde_json::json!(64);
    let (server, client) = pair();
    let _ = serving.handle(
        server.stream,
        "POST".to_string(),
        "/v1/chat/completions".to_string(),
        serde_json::to_vec(&body).expect("chat body"),
        String::new(),
        Some(std::time::Instant::now()),
    );
    let reply = read_reply(client);
    assert!(
        reply.starts_with("HTTP/1.1 500"),
        "a failed tool call is a 500: {reply}"
    );
    assert!(
        reply.contains("\"code\":\"native_tool_frame_malformed\""),
        "{reply}"
    );
    assert!(
        !reply.contains("\"finish_reason\":\"stop\""),
        "never a final answer: {reply}"
    );
}

/// Drive a whole native completion through the batch SSE lane and return the
/// terminal reply plus the request-log record. The char tokenizer keeps every
/// DSML marker spelling intact without a container special-token check.
fn stream_native_text(text: &str, request: &serde_json::Value) -> (String, serde_json::Value) {
    let (tokenizer, char_ids) = char_tokenizer(text);
    let ids: Vec<u32> = text.chars().map(|ch| char_ids[&ch]).collect();
    let (conn, client) = pair();
    let mut live = test_live(conn);
    live.sink.begin_sse().expect("SSE header");
    let mut request = request.clone();
    request["messages"] = serde_json::json!([{"role": "user", "content": "hi"}]);
    let plan = crate::grammar_serve::tool_plan(&request)
        .expect("tool plan parses")
        .expect("a constraining plan");
    let format = recorded_native_frontend()
        .native_format()
        .expect("deepseek native format");
    live.req = request.into();
    live.out = ids;
    live.budget = u32::MAX;
    live.stopped = true;
    live.reasoning_expected = text.contains("<think>");
    live.native = Some(NativeStream::new(
        native_parser_config(&plan, format, ChoiceFrame::Open),
        "resp",
    ));
    stream_native_delta(&mut live, &tokenizer, true).expect("complete native stream");
    live.done = true;
    let dir = std::env::temp_dir().join(format!(
        "ember-native-round2-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos())
    ));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let log_path = dir.join("requests.jsonl");
    let mut serving = replay_serving(false, &[], false);
    serving.tokenizer = std::sync::Arc::new(tokenizer);
    serving.chat = recorded_native_frontend();
    serving.metrics.request_log = Some(std::sync::Arc::new(
        crate::dogfood::RequestLog::for_test(
            &log_path,
            crate::dogfood::REQUEST_LOG_ROTATE_BYTES,
            "cpu-test",
        )
        .expect("open request log"),
    ));
    let mut first_error = None;
    assert!(
        serving.finish_lane(live, &mut first_error).is_none(),
        "the lane is answered"
    );
    assert!(first_error.is_none(), "not a failure: {first_error:?}");
    let reply = read_reply(client);
    let text = std::fs::read_to_string(&log_path).expect("request log");
    let record: serde_json::Value =
        serde_json::from_str(text.lines().next().expect("one record")).expect("JSON record");
    std::fs::remove_dir_all(dir).ok();
    (reply, record)
}

/// Round 2 of #1147: an outer opener followed by prose is not a frame. The
/// whole element is text with `stop`, no call, and the new counter names the
/// structural case.
#[test]
fn a_prose_frame_is_text_and_logged() {
    let full = "<｜DSML｜ calls>\nThe example uses a parameter for the query.\n</｜DSML｜ calls>";
    let (reply, record) = stream_native_text(full, &native_tool_request(true, "auto"));
    let frames = data_frames(&reply);
    let terminal = frames.last().expect("a terminal frame");
    assert!(terminal.get("error").is_none(), "no error frame: {reply}");
    assert_eq!(terminal["choices"][0]["finish_reason"], "stop", "{reply}");
    assert!(reply.ends_with("data: [DONE]\n\n"), "{reply}");
    assert!(!reply.contains("tool_calls"), "no call: {reply}");
    let content: String = frames
        .iter()
        .filter_map(|frame| frame["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(content, full, "the prose frame is content verbatim");
    assert_eq!(record["status"], 200);
    assert_eq!(record["finish_reason"], "stop");
    assert_eq!(record["error_class"], "tool_frame_unstructured_as_text");
    assert_eq!(record["tool_calls"], 0);
}

/// Round 2 of #1147: a declared call whose string value holds the frame text
/// is one normal call. The inner parameter close is content because its open
/// is balanced; the value's real close is the one followed by the invoke close.
#[test]
fn a_value_that_holds_a_frame_is_one_call() {
    let value = "<｜DSML｜ calls>\n\
        <｜DSML｜ invoke name=\"lookup\">\n\
        <｜DSML｜ parameter name=\"query\" string=\"true\">café</｜DSML｜ parameter>\n\
        </｜DSML｜ invoke>\n\
        </｜DSML｜ calls>";
    let text = format!(
        "<｜DSML｜ calls>\n\
         <｜DSML｜ invoke name=\"lookup\">\n\
         <｜DSML｜ parameter name=\"query\" string=\"true\">{value}</｜DSML｜ parameter>\n\
         </｜DSML｜ invoke>\n\
         </｜DSML｜ calls>"
    );
    let reply = native_tool_reply_observed(
        &recorded_native_frontend(),
        &native_tool_request(true, "auto"),
        &text,
        None,
        true,
        false,
        "r",
        ChoiceFrame::Open,
    )
    .expect("the inner frame is a string value")
    .expect("native plan");
    assert_eq!(reply.finish, "tool_calls");
    assert_eq!(reply.anomaly, None);
    let calls = reply.message["tool_calls"].as_array().expect("one call");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0]["function"]["name"], "lookup");
    let arguments: serde_json::Value = serde_json::from_str(
        calls[0]["function"]["arguments"]
            .as_str()
            .expect("arguments"),
    )
    .expect("arguments JSON");
    assert_eq!(arguments["query"], value);
}

/// The review's stream/body disagreement: a declared call, then an undeclared
/// example invoke with no close and no outer close at EOS. The body answers
/// `tool_calls` with the example as content; the stream must do the same, not
/// `500 incomplete emitted tool call`.
#[test]
fn a_declared_call_then_an_unclosed_example_agrees_on_stream_and_body() {
    let tail = "<｜DSML｜ invoke name=\"NAME\">\n\
        <｜DSML｜ parameter name=\"query\" string=\"true\">y</｜DSML｜ parameter>";
    let text = format!(
        "<｜DSML｜ calls>\n\
         <｜DSML｜ invoke name=\"lookup\">\n\
         <｜DSML｜ parameter name=\"query\" string=\"true\">x</｜DSML｜ parameter>\n\
         </｜DSML｜ invoke>\n{tail}"
    );
    let content = format!("\n{tail}");
    let body = native_tool_reply_observed(
        &recorded_native_frontend(),
        &native_tool_request(true, "auto"),
        &text,
        None,
        true,
        false,
        "r",
        ChoiceFrame::Open,
    )
    .expect("the body answers")
    .expect("native plan");
    assert_eq!(body.finish, "tool_calls");
    assert_eq!(body.message["tool_calls"].as_array().map(Vec::len), Some(1));
    assert_eq!(
        body.message["content"],
        serde_json::Value::String(content.clone())
    );

    let (reply, record) = stream_native_text(&text, &native_tool_request(true, "auto"));
    let frames = data_frames(&reply);
    let terminal = frames.last().expect("a terminal frame");
    assert!(terminal.get("error").is_none(), "no error frame: {reply}");
    assert_eq!(
        terminal["choices"][0]["finish_reason"], "tool_calls",
        "{reply}"
    );
    assert!(reply.ends_with("data: [DONE]\n\n"), "{reply}");
    let streamed: String = frames
        .iter()
        .filter_map(|frame| frame["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(
        streamed, content,
        "the example tail is content, stream and body"
    );
    let names: Vec<String> = frames
        .iter()
        .flat_map(|frame| {
            frame["choices"][0]["delta"]["tool_calls"]
                .as_array()
                .into_iter()
                .flatten()
        })
        .filter_map(|call| call["function"]["name"].as_str().map(str::to_owned))
        .collect();
    assert_eq!(names, vec!["lookup".to_owned()]);
    assert_eq!(record["error_class"], "tool_frame_undeclared_as_text");
}

/// The fleet's dominant shape: the model writes the format as an example in
/// reasoning, closes `</think>`, then makes the real calls. The parser starts
/// after the reasoning close, so the example never becomes a call or swallows
/// the real ones (`native_view`).
#[test]
fn an_example_in_reasoning_does_not_start_the_parser() {
    let text = "<think>Here is the format: <｜DSML｜ calls> and an invoke.</think>\n\
        <｜DSML｜ calls>\n\
        <｜DSML｜ invoke name=\"lookup\">\n\
        <｜DSML｜ parameter name=\"query\" string=\"true\">x</｜DSML｜ parameter>\n\
        </｜DSML｜ invoke>\n\
        </｜DSML｜ calls>";
    let (reply, record) = stream_native_text(text, &native_tool_request(true, "auto"));
    let frames = data_frames(&reply);
    let terminal = frames.last().expect("a terminal frame");
    assert!(terminal.get("error").is_none(), "no error frame: {reply}");
    assert_eq!(
        terminal["choices"][0]["finish_reason"], "tool_calls",
        "{reply}"
    );
    let names: Vec<String> = frames
        .iter()
        .flat_map(|frame| {
            frame["choices"][0]["delta"]["tool_calls"]
                .as_array()
                .into_iter()
                .flatten()
        })
        .filter_map(|call| call["function"]["name"].as_str().map(str::to_owned))
        .collect();
    assert_eq!(names, vec!["lookup".to_owned()]);
    let reasoning: String = frames
        .iter()
        .filter_map(|frame| frame["choices"][0]["delta"]["reasoning_content"].as_str())
        .collect();
    assert!(reasoning.contains("Here is the format"), "{reasoning:?}");
    assert_eq!(record["finish_reason"], "tool_calls");
}

#[test]
fn native_sse_coalesces_prose_into_one_frame_and_preserves_whitespace_hold() {
    let fixture = "Hello world, this is a multi-word prose round!";
    let (tokenizer, char_ids) = char_tokenizer(fixture);
    let ids: Vec<u32> = fixture.chars().map(|ch| char_ids[&ch]).collect();
    let (conn, client) = pair();
    let mut live = test_live(conn);
    live.req = native_tool_request(true, "auto").into();
    live.out = ids;
    live.native = Some(NativeStream::new(
        ember_core::tool_parser::ParserConfig::new(
            ember_core::tool_parser::NativeToolFormat::Dsml {
                tag_separator: " ".into(),
            },
        ),
        "resp",
    ));
    stream_native_delta(&mut live, &tokenizer, true).expect("coalesced prose stream");
    drop(live);
    let reply = read_reply(client);
    let frames = data_frames(&reply);
    assert_eq!(
        frames.len(),
        1,
        "a multi-word prose round emits one coalesced SSE frame instead of one per char: {reply}"
    );
    assert_eq!(frames[0]["choices"][0]["delta"]["role"], "assistant");
    assert_eq!(frames[0]["choices"][0]["delta"]["content"], fixture);

    // Leading whitespace followed only by a tool call must still be suppressed.
    let ws_tool = "   <｜DSML｜ calls><｜DSML｜ invoke name=\"lookup\">\
        <｜DSML｜ parameter name=\"q\" string=\"true\">x</｜DSML｜ parameter>\
        </｜DSML｜ invoke></｜DSML｜ calls>";
    let (tok2, ids2_map) = char_tokenizer(ws_tool);
    let ids2: Vec<u32> = ws_tool.chars().map(|ch| ids2_map[&ch]).collect();
    let (conn2, client2) = pair();
    let mut live2 = test_live(conn2);
    live2.req = native_tool_request(true, "auto").into();
    live2.out = ids2;
    let mut cfg = ember_core::tool_parser::ParserConfig::new(
        ember_core::tool_parser::NativeToolFormat::Dsml {
            tag_separator: " ".into(),
        },
    );
    cfg.declared_tools = Some(vec!["lookup".into()]);
    live2.native = Some(NativeStream::new(cfg, "resp2"));
    stream_native_delta(&mut live2, &tok2, true).expect("ws-before-tool stream");
    drop(live2);
    let reply2 = read_reply(client2);
    let frames2 = data_frames(&reply2);
    let content2: String = frames2
        .iter()
        .filter_map(|f| f["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(
        content2, "",
        "whitespace-only preamble before a tool call stays suppressed: {reply2}"
    );
}
