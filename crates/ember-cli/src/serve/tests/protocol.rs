//! The `protocol` serve tests; moved out of `serve.rs` unchanged (wave 3).
use super::*;
#[rustfmt::skip]
mod formats;
#[rustfmt::skip]
mod native;
#[rustfmt::skip]
mod sampling_errors;
// ---- HTTP failure routing (CPU-only) -------------------------------------
//
// The request path is GPU-bound, but the seam that decides what a failed
// request looks like is not: these tests drive the same NetConn/note_failure
// code the server uses over a real loopback socket.

pub(crate) fn status_line(reply: &str) -> &str {
    reply.lines().next().expect("a status line")
}

pub(crate) fn json_body(reply: &str) -> serde_json::Value {
    let (_, body) = reply.split_once("\r\n\r\n").expect("headers and body");
    serde_json::from_str(body).expect("a JSON body")
}

pub(crate) fn test_discovery() -> OllamaDiscovery {
    OllamaDiscovery {
        model_id: "org/checkpoint".into(),
        context_length: 8192,
        vocab_size: 1024,
        vision: false,
        audio: false,
        tools: false,
        thinking: false,
        identity: b"identity".into(),
    }
}

// ---- Ollama generation (CPU / loopback) --------------------------------

pub(crate) const OLLAMA_CREATED_AT: &str = "2026-10-28T12:34:56.123456789Z";

pub(crate) fn fixture_json(path: &str) -> serde_json::Value {
    let text = match path {
        "responses/ollama.generate.json" => {
            include_str!("../../../../../fixtures/api-compat/responses/ollama.generate.json")
        }
        "responses/ollama.chat.json" => {
            include_str!("../../../../../fixtures/api-compat/responses/ollama.chat.json")
        }
        "streams/ollama.generate.ndjson" => {
            include_str!("../../../../../fixtures/api-compat/streams/ollama.generate.ndjson")
        }
        "streams/ollama.chat.ndjson" => {
            include_str!("../../../../../fixtures/api-compat/streams/ollama.chat.ndjson")
        }
        other => panic!("unknown fixture {other}"),
    };
    serde_json::from_str(text).expect("fixture JSON")
}

pub(crate) fn fixture_ndjson(path: &str) -> Vec<serde_json::Value> {
    let text = match path {
        "streams/ollama.generate.ndjson" => {
            include_str!("../../../../../fixtures/api-compat/streams/ollama.generate.ndjson")
        }
        "streams/ollama.chat.ndjson" => {
            include_str!("../../../../../fixtures/api-compat/streams/ollama.chat.ndjson")
        }
        other => panic!("unknown fixture {other}"),
    };
    text.lines()
        .map(|line| {
            assert!(!line.trim().is_empty(), "blank NDJSON line in {path}");
            serde_json::from_str(line).expect("NDJSON line")
        })
        .collect()
}

pub(crate) fn fixture_timing() -> protocols::OllamaTiming {
    protocols::OllamaTiming {
        total_duration_ns: 30_000_000,
        load_duration_ns: 0,
        prompt_eval_count: 7,
        prompt_eval_cached_count: 3,
        prompt_eval_duration_ns: 10_000_000,
        eval_count: 2,
        eval_duration_ns: 20_000_000,
    }
}

pub(crate) fn ollama_plan(
    route: protocols::OllamaGenerationRoute,
    body: &serde_json::Value,
) -> protocols::OllamaGeneration {
    protocols::OllamaGeneration::parse(body, route, std::time::UNIX_EPOCH)
        .expect("valid Ollama generation request")
}

#[test]
fn ollama_refusals_answer_the_ollama_envelope_over_http() {
    let error = protocols::OllamaGeneration::parse(
        &serde_json::json!({
            "model": "m",
            "prompt": "x",
            "options": {"num_ctx": 1}
        }),
        protocols::OllamaGenerationRoute::Generate,
        std::time::UNIX_EPOCH,
    )
    .expect_err("num_ctx is refused");
    assert_eq!(error.status, 400);
    let (mut conn, client) = pair();
    let mut metrics = Metrics::default();
    reply_protocol_error(
        &mut conn,
        &mut metrics,
        WireProtocol::Ollama,
        error.status,
        super::status_line(error.status),
        &error.message,
        None,
    );
    drop(conn);
    let reply = read_reply(client);
    assert!(status_line(&reply).starts_with("HTTP/1.1 400"), "{reply}");
    let body = json_body(&reply);
    assert!(body["error"]
        .as_str()
        .is_some_and(|message| message.contains("num_ctx is not supported")));
    assert_eq!(metrics.errors, 1);

    // Unknown model: the same 404 body `/api/show` produces.
    let (mut conn, client) = pair();
    reply_protocol_error(
        &mut conn,
        &mut metrics,
        WireProtocol::Ollama,
        404,
        super::status_line(404),
        "model 'nope' not found",
        None,
    );
    drop(conn);
    let reply = read_reply(client);
    assert!(status_line(&reply).starts_with("HTTP/1.1 404"), "{reply}");
    assert_eq!(
        json_body(&reply),
        protocols::ollama_error("model 'nope' not found")
    );

    // Malformed JSON is the same envelope and a 400, never an empty 200.
    let parse_error = serde_json::from_str::<serde_json::Value>("{").unwrap_err();
    let (mut conn, client) = pair();
    reply_protocol_error(
        &mut conn,
        &mut metrics,
        WireProtocol::Ollama,
        400,
        super::status_line(400),
        &format!("invalid JSON request: {parse_error}"),
        None,
    );
    drop(conn);
    let reply = read_reply(client);
    assert!(status_line(&reply).starts_with("HTTP/1.1 400"), "{reply}");
    assert!(json_body(&reply)["error"]
        .as_str()
        .is_some_and(|message| message.contains("invalid JSON request")));

    // Auth keeps the existing OpenAI-shaped 401 body for `/api/*`, and the
    // body is what the real auth seam writes.
    let auth = protocols::authorize(
        WireProtocol::Ollama,
        Some(&api_keys::ApiKeys::from_plain("key")),
        None,
        None,
    )
    .expect_err("missing auth");
    assert_eq!(auth["error"]["type"], "authentication_error");
    assert!(auth["error"]["message"].is_string());
    let (mut conn, client) = pair();
    conn.write_error("401 Unauthorized", &auth.to_string());
    drop(conn);
    let reply = read_reply(client);
    assert!(status_line(&reply).starts_with("HTTP/1.1 401"), "{reply}");
    assert_eq!(json_body(&reply)["error"]["type"], "authentication_error");
}

/// The mixed close-event tokenizer: both text close markers, Gemma's
/// channel pair, a marker split across two tokens, and the two byte pieces
/// of one character.
pub(crate) fn mixed_close_tokenizer() -> ember_core::Tokenizer {
    let tokenizer = ember_core::Tokenizer::from_json(
        r#"{
              "version":"1.0",
              "added_tokens":[
                {"id":91,"content":"<|channel>","special":true},
                {"id":92,"content":"<channel|>","special":true}
              ],
              "model":{"vocab":{
                "<｜end▁of▁thinking｜>":1,"B":2,"</think>":3,
                "h":4,"thought":5,"answer":6,"x":7,
                "\u00c3":8,"\u00a9":9,"</thi":10,"nk>":11
              },"merges":[],"byte_fallback":true}
            }"#
        .as_bytes(),
    )
    .unwrap();
    assert_eq!(tokenizer.special_id("<|channel>"), Some(91));
    assert_eq!(tokenizer.special_id("<channel|>"), Some(92));
    tokenizer
}

/// Drive one `/v1/responses` lane through the batch publication sink and
/// return the answer text its SSE deltas carried.
pub(crate) fn publish_batch_responses(
    tokenizer: &ember_core::Tokenizer,
    ids: &[u32],
    steps: &[usize],
    reasoning_expected: bool,
) -> String {
    let (conn, client) = pair();
    let mut live = test_live(conn);
    live.reply = LaneReply::Responses {
        plan: ResponsesPlan {
            id: "resp_batch".to_string(),
            created_at: 0,
            metadata: serde_json::json!({}),
            parallel_tool_calls: true,
            tool_choice: protocols::ResponsesToolChoice::Auto,
            tools: None,
        },
        stream: None,
    };
    live.req = serde_json::json!({"stream": true}).into();
    live.reasoning_expected = reasoning_expected;
    live.ids = ids.to_vec().into();
    let mut at = 0usize;
    for &end in steps {
        live.out.extend_from_slice(&ids[at..end]);
        at = end;
        stream_protocol_delta(&mut live, tokenizer, false).expect("batch protocol publication");
    }
    live.out.extend_from_slice(&ids[at..]);
    stream_protocol_delta(&mut live, tokenizer, true).expect("batch protocol finalization");
    drop(live);
    let reply = read_reply(client);
    data_frames(&reply)
        .iter()
        .filter_map(|frame| frame["delta"].as_str())
        .collect()
}

pub(crate) fn vision_image(num_patches: u32, image_tokens: u32) -> ember_core::VisionInputs {
    ember_core::VisionInputs {
        width: 0,
        height: 0,
        num_patches,
        positions: ember_core::ImagePositions::default(),
        image_tokens,
        published_features: image_tokens,
        cu_seqlens: [0, 0],
        pixel_values: Vec::new(),
        position_ids: Vec::new(),
        interpolation_indices: Vec::new(),
        interpolation_weights: Vec::new(),
        merge_indices: Vec::new(),
    }
}

/// A connected loopback pair whose server side buffers its response, the
/// shape a continuous admission holds until the world confirms the lane.
pub(crate) fn deferred_pair() -> (NetConn, TcpStream) {
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind loopback");
    let addr = listener.local_addr().expect("local addr");
    let client = TcpStream::connect(addr).expect("connect");
    let (server, _) = listener.accept().expect("accept");
    (NetConn::new_deferred(server), client)
}

pub(crate) fn test_live(conn: NetConn) -> Live {
    Live {
        sink: LaneSink::new(conn).at_slot(0),
        lane_uid: crate::dual_mode::live::next_live_lane_uid(),
        req: serde_json::json!({}).into(),
        reply: LaneReply::Chat,
        ids: vec![1].into(),
        budget: 1,
        eos: EosPolicy::default(),
        holdback: TokenHoldback::default(),
        token_stops: Vec::new(),
        sampling: ember_core::stage::Sampling::default(),
        out: Vec::new(),
        timing: LaneTiming::default(),
        logprobs: None,
        logprob_entries: Vec::new(),
        stream_logprobs: StreamLogprobs::default(),
        grammar: None,
        tool: false,
        native: None,
        packed_mask: None,
        reasoning_expected: false,
        cache_salt: None,
        logprob_answer_started: true,
        streaming: true,
        sent: 0,
        publication: PublicationState::default(),
        gone: false,
        cache_boundary: 0,
        session_boundary: 0,
        own_session_boundary: 0,
        replay_anchor: 0,
        structural_shared_boundary: 0,
        dual_checkpoint: None,
        probed_trailing_anchor: None,
        suppressed_trailing_anchor: None,
        exact_end_ok: false,
        cold_reply_head: false,
        cold_shared_head: false,
        shared_head_pioneer: None,
        resume: crate::contract_stage::Resume {
            prefix_len: 0,
            prefix_slot: 0,
            snapshot_slot: 2,
            generation: 1,
            page_base: 0,
        },
        prefix_ticket: None,
        hit_refused: false,
        prefix_view: None,
        pages: Vec::new(),
        pool_lease: None,
        prefix_tag: 0,
        published_prefix_pages: 0,
        early_prefix_attempted: false,
        early_prefix_slot: None,
        slot: 0,
        state_slot: 1,
        pending: -1,
        stopped: false,
        done: false,
        finish_detail: None,
        steps: 0,
        started: std::time::Instant::now(),
        stamp: RequestStamp::now(),
        chunk: ChunkMeta::new("test-model"),
        sent_role: false,
        reasoning_sent: 0,
        stream_keepalive: std::time::Duration::ZERO,
        include_usage: false,
        include_timings: false,
        continuous_usage_stats: false,
        stream_usage_sent: 0,
        mtp: None,
        mtp_launches: 0,
        mtp_prefill: None,
        state_arm: StateArm::Dense,
        checkpoint_arm: None,
        host_origin: None,
        prefill_cohort: 1,
        failure: None,
        completion: None,
        chat_group: None,
        generated: 0,
        prefill: None,
        per_request: RequestTiming::default(),
        active: None,
        lanes_at_admission: 0,
        session: None,
        images: Vec::new(),
        media: crate::modality::MediaSpans::default(),
        had_images: false,
        vision_feature_lease: None,
        sharded_kv_active: false,
        priority: RequestPriority::Normal,
        failure_bundle: None,
    }
}

/// A valid one-token MTP admission for tests that need a sidecar.
pub(crate) fn mtp_test_sidecar() -> crate::mtp_serve::ServingLane {
    let record = ember_core::mtp::Record {
        generation: 3,
        sequence: 1,
        consumed: 1,
        generated: 1,
        sampled: 7,
        status: 1,
        error: 0,
        emitted: 1,
        offered: 0,
        accepted: 0,
        copy_mask: 0,
        draft_cursor: 0,
        width: 1,
        tokens: ember_core::mtp::padded_tokens(ember_core::mtp::ABI4_RECORD_TOKENS, &[7]),
    };
    crate::mtp_serve::ServingLane::from_admission_record(
        &record,
        3,
        1,
        7,
        4,
        512,
        Vec::new(),
        EosPolicy::default(),
        100,
        false,
        false,
    )
    .expect("a valid MTP admission")
}

pub(crate) fn dsv41_package_sampling() -> ember_core::manifest::Sampling {
    // `ignition/recipes/deepseek41/recipe.py:55-56`, commit `18b16e17`.
    ember_core::manifest::Sampling {
        temperature: 1.0,
        top_p: 1.0,
        top_k: -1,
        min_p: 0.0,
        repeat_penalty: 1.0,
        presence_penalty: 0.0,
        frequency_penalty: 0.0,
        seed: 0,
        ranges: ember_core::manifest::SamplingRanges {
            top_p: Some(ember_core::manifest::SamplingRange {
                min: 0.95,
                max: 1.0,
            }),
            repetition_penalty: Some(ember_core::manifest::SamplingRange { min: 1.0, max: 1.1 }),
            ..ember_core::manifest::SamplingRanges::default()
        },
    }
}

/// The record the `temperature-range` recipe produces. The current DSV41
/// package (above) declares no temperature range; this one adds the
/// `[0.01, 2.0]` client contract without moving any other default.
pub(crate) fn dsv41_package_sampling_with_temperature_range() -> ember_core::manifest::Sampling {
    let mut sampling = dsv41_package_sampling();
    sampling.ranges.temperature = Some(ember_core::manifest::SamplingRange {
        min: 0.01,
        max: 2.0,
    });
    sampling
}

pub(crate) fn test_defaults() -> Defaults {
    Defaults {
        // No operator cap: a request that omits `max_tokens` gets the
        // remaining served window (the declared context lowered to the mapped
        // KV), which is what the routes must serve.
        max_new_tokens: None,
        temperature: 0.7,
        top_p: 0.95,
        top_k: 20,
        prefix_tokens: None,
    }
}

pub(crate) fn chat_input_of(sampling: ember_core::stage::Sampling, budget: i64) -> ChatInput {
    ChatInput {
        ids: vec![1].into(),
        budget,
        eos: EosPolicy::default(),
        token_stops: Vec::new(),
        sampling,
        logprobs: None,
        grammar: None,
        packed_grammar: None,
        tool: false,
        native: None,
        reasoning_expected: false,
        session_boundary: 0,
        own_session_boundary: 0,
        replay_anchor: 0,
        structural_shared_boundary: 0,
        exact_end_ok: false,
        shared_head: false,
        images: Vec::new(),
        audio: None,
        media: crate::modality::MediaSpans::default(),
        streaming: false,
        include_usage: false,
        include_timings: false,
        continuous_usage_stats: false,
        test: TestControls::default(),
        cache_salt: None,
        prefix_requirement: PrefixRequirement::default(),
        n: 1,
    }
}

pub(crate) fn wave_candidates(count: usize) -> Vec<WaveCandidate> {
    (0..count)
        .map(|lane| {
            let (conn, _client) = pair();
            WaveCandidate {
                stamp: RequestStamp::now(),
                session: None,
                conn,
                req: serde_json::json!({}).into(),
                reply: LaneReply::Chat,
                input: chat_input_of(ember_core::stage::Sampling::default(), 1),
                ownership: PrefixOwnership::Batch {
                    lane,
                    max_batch: count,
                    page_rebinding_measured: true,
                },
                page_base: lane as i64 * 64,
                enqueued_at: std::time::Instant::now(),
            }
        })
        .collect()
}

pub(crate) fn native_qwen_frontend() -> crate::chat_frontend::ChatFrontend {
    crate::chat_frontend::ChatFrontend::select(
        Some(include_str!(
            "../../../../ember-core/tests/chat_templates/qwen38.jinja"
        )),
        "<|im_start|>assistant\n",
        None,
    )
}

pub(crate) fn native_glm_frontend() -> crate::chat_frontend::ChatFrontend {
    crate::chat_frontend::ChatFrontend::select(
        Some(include_str!(
            "../../../../ember-core/tests/chat_templates/glm53.jinja"
        )),
        "<|assistant|>",
        None,
    )
}

pub(crate) fn native_tool_request(parallel: bool, choice: &str) -> serde_json::Value {
    serde_json::json!({
        "tools": [
            {"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}},
            {"type": "function", "function": {"name": "compute", "parameters": {"type": "object"}}},
        ],
        "tool_choice": choice,
        "parallel_tool_calls": parallel,
    })
}

pub(crate) fn qwen_one_call() -> &'static str {
    "<tool_call>\n<function=lookup>\n<parameter=query>\nx\n</parameter>\n</function>\n</tool_call>"
}

/// One character per token: enough to drive the incremental stream without a
/// package tokenizer, and it makes every prefix a real token prefix.
pub(crate) fn char_tokenizer(
    text: &str,
) -> (ember_core::Tokenizer, std::collections::HashMap<char, u32>) {
    let mut chars: Vec<char> = text.chars().collect();
    chars.sort_unstable();
    chars.dedup();
    let ids: std::collections::HashMap<char, u32> = chars
        .iter()
        .enumerate()
        .map(|(id, ch)| (*ch, id as u32))
        .collect();
    let vocab: serde_json::Map<String, serde_json::Value> = ids
        .iter()
        .map(|(ch, id)| (ch.to_string(), serde_json::json!(id)))
        .collect();
    let doc = serde_json::json!({
        "version": "1.0",
        "added_tokens": [],
        "model": {"vocab": vocab, "merges": []},
    });
    (
        ember_core::Tokenizer::from_json(doc.to_string().as_bytes()).expect("test tokenizer"),
        ids,
    )
}

/// The exact single-request native publication sequence `handle()` uses:
/// begin SSE, feed every token through `stream_single_request_native`, then
/// run the finalizing flush. Keeping the transport and parser real lets the
/// terminal-error regressions below force the production seams without a
/// CUDA `Serving`.
pub(crate) struct ForcedSingleNative {
    pub(crate) conn: NetConn,
    pub(crate) client: TcpStream,
    pub(crate) native: NativeStream,
    pub(crate) chunk: ChunkMeta,
    pub(crate) role_sent: bool,
}

pub(crate) fn force_single_request_native(
    request: &serde_json::Value,
    fixture: &str,
) -> ForcedSingleNative {
    let plan = crate::grammar_serve::tool_plan(request)
        .expect("tool plan")
        .expect("constraining plan");
    let config = native_parser_config(
        &plan,
        ember_core::tool_parser::NativeToolFormat::QwenCoder {
            wrapping_newlines: true,
            terminal_markers: vec!["<tool_call>".into()],
        },
        ChoiceFrame::Open,
    );
    let (tokenizer, char_ids) = char_tokenizer(fixture);
    let ids: Vec<u32> = fixture.chars().map(|ch| char_ids[&ch]).collect();
    let (conn, client) = pair();
    let mut conn = conn;
    conn.begin_sse().expect("SSE headers");
    let chunk = ChunkMeta {
        id: "resp".into(),
        model: "test-model".into(),
        created: 0,
    };
    let mut native = Some(NativeStream::new(config, chunk.id.as_str()));
    let mut role_sent = false;
    let mut saw_tool = false;
    let mut out = Vec::new();
    for id in &ids {
        out.push(*id);
        assert!(
            stream_single_request_native(
                &mut conn.stream,
                request,
                &out,
                false,
                &mut native,
                false,
                &mut role_sent,
                &chunk,
                &tokenizer,
                false,
                false,
                &mut saw_tool,
                None,
            )
            .expect("single-request native sink"),
            "a native lane must own every publication"
        );
    }
    assert!(
        stream_single_request_native(
            &mut conn.stream,
            request,
            &out,
            false,
            &mut native,
            false,
            &mut role_sent,
            &chunk,
            &tokenizer,
            true,
            false,
            &mut saw_tool,
            None,
        )
        .expect("single-request native finalization"),
        "the final flush still belongs to the native lane"
    );
    ForcedSingleNative {
        conn,
        client,
        native: native.expect("forced native lane"),
        chunk,
        role_sent,
    }
}
