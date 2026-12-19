//! The `completion` refusals tests; split out of `completion.rs` unchanged.
use super::*;

/// docs/70 spells request-control markers; the typed 400/422/503 rows it
/// names live in docs/35. Both are read. Control rows exercise the documented
/// normalizer; docs/70 says its one-line serve seam is not yet applied.
#[test]
fn documented_refusals_keep_their_exact_marker_status_and_type() {
    const DOCS: &str = concat!(
        include_str!("../../../../../../docs/history/70-request-refusal-messages.md"),
        include_str!("../../../../../../docs/35-http-error-contract.md")
    );
    #[rustfmt::skip]
        let cases = [
            ("`logprobs` and `top_logprobs` name every", "logprobs", 400), ("unreported `top_logprobs`-only case", "top_logprobs", 400),
            ("active key; `tools` and `tool_choice` do the same.", "tools", 400), ("active key; `tools` and `tool_choice` do the same.", "tool_choice", 400),
            ("Type errors preserve their `<key> must be <type>` form.", "temperature must be a number", 400),
            ("Numeric `n` and positive-budget messages are rebuilt", "n = 4", 400), ("Numeric `n` and positive-budget messages are rebuilt", "max_tokens must be a positive integer", 400),
            ("An unknown `stream_options` key is named only when it is a safe identifier.", "stream_options.bogus", 400),
            ("`invalid request control`; if no safe key exists", "invalid request control", 400), ("`invalid_request_error` / `invalid_request` mapping", "invalid_request", 400),
            ("| 400 | `context_limit` |", "context_limit", 400), ("with a message starting `no_speech:`", "no_speech", 400),
            ("| 422 | `unsupported_image` |", "unsupported_image", 422), ("| 503 | `page_lease_busy` |", "page_lease_busy", 503),
            ("| 503 | `kv_pool_exhausted` |", "kv_pool_exhausted", 503),
        ];
    for (doc_line, marker, status) in cases {
        assert!(DOCS.contains(doc_line), "docs no longer quote {marker}");
        let typed = matches!(
            marker,
            "context_limit"
                | "no_speech"
                | "unsupported_image"
                | "page_lease_busy"
                | "kv_pool_exhausted"
        );
        let (got, body) = if typed {
            typed_refusal(marker)
        } else {
            control_refusal(marker)
        };
        let json: serde_json::Value = serde_json::from_str(&body).expect("JSON error body");
        let expected_type = if status >= 500 {
            "server_error"
        } else {
            "invalid_request_error"
        };
        assert_eq!(
            (got, json["error"]["type"].as_str()),
            (status, Some(expected_type)),
            "{marker} status/type"
        );
        if typed && marker != "no_speech" {
            assert_eq!(json["error"]["code"], marker, "{marker} code");
        }
        assert!(body.contains(marker), "{marker} missing from {body}");
    }
}
pub(crate) fn control_refusal(marker: &str) -> (u16, String) {
    #[rustfmt::skip]
        let legacy = match marker {
            "logprobs" => "logprobs are not served by any package today",
            "top_logprobs" => "top_logprobs are not served by any package today",
            "tools" => "tools are not implemented yet:", "tool_choice" => "tool_choice is not implemented yet:",
            "stream_options.bogus" => "stream_options.bogus is not supported: x",
            "n = 4" => "n = 4: this server answers one completion per request",
            "max_tokens must be a positive integer" => "max_tokens must be a positive integer",
            "temperature must be a number" => "temperature must be a number",
            "invalid request control" => "invalid request control", _ => "internal/detail",
        };
    let messages = [legacy.to_string()];
    let (mut conn, client) = pair();
    reject_request(
        &mut conn,
        &mut Metrics::default(),
        "400 Bad Request",
        &messages.join("; "),
        "invalid_request",
    );
    drop(conn);
    reply_parts(client)
}
pub(crate) fn typed_refusal(marker: &str) -> (u16, String) {
    match marker {
        "context_limit" => {
            response_parts(&anyhow::Error::new(crate::contract_stage::ContextLimit {
                first_page: 0,
                pages: 9,
                backed: 4,
                page_tokens: 16,
            }))
        }
        "no_speech" => response_parts(&anyhow::Error::new(ember_core::Error::NoSpeech(
            ember_core::audio::NoSpeech {
                dc_offset: 0.0,
                ac_rms: 0.0,
                ac_peak: 0.0,
                floor: 1e-3,
            },
        ))),
        "unsupported_image" => {
            let (mut conn, client) = pair();
            let mut metrics = Metrics::default();
            reject_unservable_images(
                &mut conn,
                &mut metrics,
                &[vision_image(1024, 64)],
                VisionLimits::default(),
                |_| VisionCoverage::PastCapacity {
                    largest: "vision256".into(),
                },
            );
            drop(conn);
            reply_parts(client)
        }
        _ => {
            let (mut conn, client) = pair();
            let mut metrics = Metrics::default();
            if marker == "kv_pool_exhausted" {
                reject_kv_pool_exhausted(
                    &mut conn,
                    &mut metrics,
                    WireProtocol::Chat,
                    &KvPoolExhausted {
                        wanted: 3,
                        available: 1,
                    },
                );
            } else {
                reply_capacity_error(
                    &mut conn,
                    &mut metrics,
                    WireProtocol::Chat,
                    "the requested KV pages are still in use; retry after active requests finish",
                    marker,
                );
            }
            drop(conn);
            reply_parts(client)
        }
    }
}
pub(crate) fn response_parts(err: &anyhow::Error) -> (u16, String) {
    let (status, body) = error_response(err, false);
    (http_code(status), body)
}
pub(crate) fn reply_parts(client: TcpStream) -> (u16, String) {
    let reply = read_reply(client);
    (
        reply
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse::<u16>().ok())
            .expect("HTTP status"),
        reply
            .split_once("\r\n\r\n")
            .expect("headers and body")
            .1
            .to_string(),
    )
}

/// A raw prompt array is not a place to silently drop a malformed id: the
/// cast used to put a token outside the vocabulary into the prefill and
/// fault the CUDA context. Every rejected shape names the reason.
#[test]
fn raw_prompt_arrays_refuse_empty_malformed_and_out_of_vocabulary_ids() {
    use serde_json::json;
    let vocab = 10;
    for (body, expected) in [
        (json!({"prompt": []}), "nonempty"),
        (json!({"prompt": 3}), "nonempty"),
        (json!({"prompt": [[]]}), "cannot be empty"),
        (json!({"prompt": [[1], [2]]}), "batches are not supported"),
        (json!({"prompt": [1, "x"]}), "uint32"),
        (json!({"prompt": [-1]}), "uint32"),
        (json!({"prompt": [10]}), "valid vocabulary"),
        (json!({"prompt": [u64::MAX]}), "uint32"),
    ] {
        let err = raw_prompt_ids(&body, vocab).expect_err("must be refused");
        assert!(
            format!("{err:#}").contains(expected),
            "{body}: {err:#} does not name {expected}"
        );
    }
    assert_eq!(
        raw_prompt_ids(&json!({"prompt": [1, 9]}), vocab).unwrap(),
        Some(vec![1, 9])
    );
    assert_eq!(
        raw_prompt_ids(&json!({"prompt": [[3, 4]]}), vocab).unwrap(),
        Some(vec![3, 4]),
        "the batched shape names the same single completion"
    );
    assert_eq!(
        raw_prompt_ids(&json!({"prompt": "text"}), vocab).unwrap(),
        None,
        "prompt text is tokenized later"
    );
    assert_eq!(validate_prompt_ids(&[9, 1], vocab).unwrap(), 9);
    assert_eq!(validate_prompt_ids(&[], 0).unwrap(), 0);
    assert!(validate_prompt_ids(&[1, 10], vocab).is_err());
}

/// The text-only DeepSeek V4.1 contract names the image placeholder
/// (129264) in `rejected_tokens`; a prompt that still carries it is an
/// input the package excluded (`helios/src/model/prompt.rs:45-50`).
#[test]
fn a_prompt_carrying_a_rejected_token_is_refused() {
    assert!(refuse_rejected_prompt_tokens(&[1, 129_264, 9], &[]).is_ok());
    assert!(refuse_rejected_prompt_tokens(&[1, 9], &[129_264]).is_ok());
    let error = refuse_rejected_prompt_tokens(&[1, 129_264, 9], &[129_264])
        .expect_err("the placeholder is excluded")
        .to_string();
    assert!(
        error.contains("129264") && error.contains("rejected_tokens"),
        "{error}"
    );
}

#[test]
fn text_only_prompt_bounds_preserve_media_and_exclusion_refusals() {
    let mut serving = replay_serving(true, &[], false);
    let image = crate::contract_stage::image_token(&serving.contracts);
    let audio = serving.contracts.model.audio.as_ref().unwrap().audio_token;
    let high = image.max(audio) + 1;
    serving.contracts.model.vocabulary = u64::from(high + 1);
    serving.contracts.model.frontend.rejected_tokens = vec![3];
    let admit = |ids: &[u32]| {
        chat_input(
            &serving,
            &serving.tokenizer,
            &serde_json::json!({"prompt": ids, "max_tokens": 1}),
            "/v1/completions",
        )
    };
    for ids in [[1, 2], [high, 2]] {
        let input = admit(&ids).unwrap();
        assert!(input.media.is_empty());
        assert_eq!(input.media.text_tokens, ids.len());
    }
    for (ids, reason) in [
        ([image, 2], "more image runs"),
        ([audio, image], "input_audio upload"),
        ([audio, 3], "rejected_tokens"),
    ] {
        let error = admit(&ids).err().expect("must refuse").to_string();
        assert!(error.contains(reason), "{error}");
    }
}

/// Empty text is a packaged-BOS completion, not a zero-token prefill. A
/// package with no BOS token is refused, the same as the official runtime.
#[test]
fn an_empty_text_completion_uses_the_packaged_bos_token() {
    let with_bos = ember_core::Tokenizer::from_json(
        br#"{
              "version":"1.0",
              "added_tokens":[{"id":7,"content":"<bos>","special":true}],
              "model":{"vocab":{"a":1,"b":2,"<bos>":7},"merges":[]},
              "normalizer":{"pattern":{"String":" "},"content":"\u2581"}
            }"#,
    )
    .unwrap();
    assert_eq!(
        empty_completion_prompt(&with_bos, &ember_core::FrontendSettings::default()).unwrap(),
        vec![7]
    );
    let mistral = ember_core::Tokenizer::from_json(
        br#"{
              "version":"1.0",
              "added_tokens":[{"id":1,"content":"<s>","special":true}],
              "model":{"vocab":{"a":1,"b":2,"<s>":1},"merges":[]},
              "normalizer":{"pattern":{"String":" "},"content":"\u2581"}
            }"#,
    )
    .unwrap();
    assert_eq!(
        empty_completion_prompt(&mistral, &ember_core::FrontendSettings::default()).unwrap(),
        vec![1],
        "Mistral's packaged BOS is <s>"
    );
    let deepseek = ember_core::Tokenizer::from_json(
        br#"{
              "version":"1.0",
              "added_tokens":[
                {"id":0,"content":"<\uFF5Cbegin\u2581of\u2581sentence\uFF5C>","special":true}
              ],
              "model":{"vocab":{"a":1,"b":2},"merges":[]},
              "normalizer":{"pattern":{"String":" "},"content":"\u2581"}
            }"#,
    )
    .unwrap();
    assert_eq!(
        packaged_bos(&deepseek, &ember_core::FrontendSettings::default()),
        Some(0),
        "DeepSeek V4.1's packaged BOS spelling must resolve"
    );
    let no_bos = ember_core::Tokenizer::from_json(
        br#"{
              "version":"1.0",
              "model":{"vocab":{"a":1,"b":2},"merges":[]},
              "normalizer":{"pattern":{"String":" "},"content":"\u2581"}
            }"#,
    )
    .unwrap();
    let err = empty_completion_prompt(&no_bos, &ember_core::FrontendSettings::default())
        .expect_err("no packaged BOS");
    assert!(format!("{err:#}").contains("packaged BOS"));
}

/// An empty chat conversation is a 400, not a synthetic user turn.
#[test]
fn an_empty_conversation_is_refused_before_template_rendering() {
    use serde_json::json;
    let empty = json!({"messages": []});
    let err = reject_empty_conversation(&empty, "/v1/chat/completions", false)
        .expect_err("an empty conversation must be refused");
    assert!(format!("{err:#}").contains("empty conversation"));
    assert!(
        reject_empty_conversation(&empty, "/v1/completions", false).is_ok(),
        "the completion route has no conversation"
    );
    let err = reject_empty_conversation(&empty, "/api/chat", false)
        .expect_err("an Ollama chat request also requires messages");
    assert!(format!("{err:#}").contains("empty conversation"));
    assert!(
        reject_empty_conversation(
            &json!({"messages": [{"role": "user", "content": ""}]}),
            "/v1/chat/completions",
            false
        )
        .is_ok(),
        "an empty user turn is still a message"
    );
    assert!(
        reject_empty_conversation(
            &json!({"prompt": [1, 2], "messages": []}),
            "/v1/chat/completions",
            true
        )
        .is_ok(),
        "raw ids are the prompt; no conversation is needed"
    );
    for absent in [json!({}), json!({"messages": null}), json!({"prompt": "x"})] {
        let err = reject_empty_conversation(&absent, "/v1/chat/completions", false)
            .expect_err("the chat route requires a messages array");
        assert!(
            format!("{err:#}").contains("messages must be an array"),
            "{absent}: {err:#}"
        );
    }
}

/// The completion route has no messages or template; a missing/null prompt
/// must not silently become a BOS-only completion.
#[test]
fn a_completion_without_a_prompt_is_refused() {
    use serde_json::json;
    for body in [json!({}), json!({"prompt": null})] {
        let err = require_completion_prompt(&body, "/v1/completions")
            .expect_err("the completion route requires a prompt");
        assert!(
            format!("{err:#}").contains("nonempty prompt/token array"),
            "{body}: {err:#}"
        );
    }
    assert!(require_completion_prompt(&json!({"prompt": ""}), "/v1/completions").is_ok());
    assert!(require_completion_prompt(&json!({"prompt": [1]}), "/v1/completions").is_ok());
    assert!(
        require_completion_prompt(&json!({}), "/v1/chat/completions").is_ok(),
        "the chat route uses messages instead"
    );
    let err = require_completion_prompt(&json!({}), "/api/generate")
        .expect_err("the Ollama generate route requires a prompt");
    assert!(format!("{err:#}").contains("nonempty prompt/token array"));
}
// -----------------------------------------------------------------------
// PX5 serving-level tests: the real identity, policy, lifecycle and metric
// seams `handle_request`, `admit_one` and `finish_lane` call.
// -----------------------------------------------------------------------

pub(crate) fn serving_facts() -> RequestFacts {
    prefix_request_facts(
        64,
        false,
        0,
        false,
        false,
        16,
        4096,
        12,
        PrefixOwnership::Single,
        false,
    )
}

#[test]
fn every_supported_route_and_stream_is_eligible() {
    for route in [
        PrefixRoute::ChatCompletions,
        PrefixRoute::Completions,
        PrefixRoute::Responses,
        PrefixRoute::Messages,
        PrefixRoute::OllamaChat,
        PrefixRoute::OllamaGenerate,
    ] {
        assert_eq!(
            PrefixRoute::from_wire(route.wire().expect("named route")),
            route
        );
        for stream in [PolicyStream::Buffered, PolicyStream::Streaming] {
            let facts = prefix_request_facts(
                64,
                stream == PolicyStream::Streaming,
                0,
                false,
                false,
                16,
                4096,
                12,
                PrefixOwnership::Single,
                false,
            );
            assert!(
                prefix_decision(route, &facts, true).is_eligible(),
                "{route:?}/{stream:?} must be eligible"
            );
        }
    }
    let route = PrefixRoute::Unknown;
    let decision = prefix_decision(route, &serving_facts(), true);
    assert!(
        matches!(decision, PolicyDecision::Refused(_)),
        "{route:?} must never be eligible, got {decision:?}"
    );
    assert_eq!(
        prefix_decision(PrefixRoute::from_wire("/v1/models"), &serving_facts(), true).code(),
        "unknown_route"
    );
}

#[test]
fn same_tokens_under_any_changed_kv_fact_miss() {
    let ids: Vec<u32> = (0..64).collect();
    let boot = test_boot(0x11, 16);
    let entries = std::collections::VecDeque::from([cached(&ids[..48], 9, 0, 5)]);
    let hit = admitted_lookup(&boot, &entries, &ids, test_render(), 12, 16);
    assert_eq!(hit.index, Some(0), "the unchanged key must hit");

    let mut content = boot.clone();
    content.content_id = Some(ContentDigest::new([0x44; 32]));
    let mut weights = boot.clone();
    weights.weights = Some(ContentDigest::new([0x44; 32]));
    let mut tokenizer = boot.clone();
    tokenizer.tokenizer = Some(ContentDigest::new([0x44; 32]));
    let mut namespace = boot.clone();
    namespace.namespace = "other-namespace".to_string();
    let mut context = boot.clone();
    context.context = ContextGeometry {
        context_tokens: 2048,
        page_tokens: 16,
    };
    let mut adapter = boot.clone();
    adapter.adapter = AdapterIdentity::Adapters(vec![ContentDigest::new([0x44; 32])]);

    for (field, changed) in [
        ("package_content_id", content),
        ("weights", weights),
        ("tokenizer", tokenizer),
        ("namespace", namespace),
        ("context", context),
        ("adapter", adapter),
    ] {
        let lookup = admitted_lookup(&changed, &entries, &ids, test_render(), 12, 16);
        assert_eq!(lookup.index, None, "{field} reused the same tokens");
        assert_eq!(lookup.reason, field, "the metric names the changed field");
    }

    // Render and page width are the prefix identity's own fields.
    let render = admitted_lookup(
        &boot,
        &entries,
        &ids,
        RenderIdentity {
            style: 0,
            thinking: true,
        },
        12,
        16,
    );
    assert_eq!(render.index, None);
    assert_eq!(render.reason, "prefix");

    let mut narrow = boot.clone();
    narrow.context.page_tokens = 32;
    let width = admitted_lookup(&narrow, &entries, &ids, test_render(), 12, 16);
    assert_eq!(width.index, None);
}

/// A cross-mode refusal outranks a generic miss when both entries share the
/// same token prefix.
///
/// `mode` names a key-matched entry in the other continuation mode, the
/// same specificity as `identity`; the default bucket let an unrelated
/// generic entry win the report and hide why the continuation entry was not
/// a candidate (#567 review NOTE).
#[test]
fn the_cross_mode_and_cross_arm_refusals_rank_with_identity() {
    use crate::serve::cache::refusal_rank;
    assert_eq!(refusal_rank("mode"), refusal_rank("identity"));
    assert!(refusal_rank("mode") > refusal_rank("prefix"));
    assert_eq!(refusal_rank("arm"), refusal_rank("identity"));
    assert!(
        refusal_rank("arm") > refusal_rank("prefix"),
        "a cross-arm entry is key-matched, so it out-ranks a generic miss"
    );
}
