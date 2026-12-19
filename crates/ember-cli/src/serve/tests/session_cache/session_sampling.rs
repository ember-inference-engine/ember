//! Sampling and completion parity on the session-cache boot: the resume
//! graph, logprob refusals, the pending-page decode and the world keepalive.
use super::*;

/// A resume graph is a sampling launch in the writer proof, so it must be
/// one here too; otherwise a resumed request can publish a token with no
/// logprob flag staged and no row read.
#[test]
fn resume_kind_is_a_sampling_launch_like_the_writer_proof() {
    let graph = |name: &str, kind: u64| ember_core::GraphContract {
        pending_token: None,
        name: name.to_string(),
        kind,
        state_rows_per_request: 1,
        draft_cursor_lag: None,
        inputs: Vec::new(),
    };
    let pkg = crate::contract_stage::PackageContracts {
        path: std::path::PathBuf::from("/test/package"),
        model: ember_core::ModelContract {
            version: 0,
            vocabulary: 32,
            vision: Default::default(),
            cache: Default::default(),
            frontend: Default::default(),
            audio: None,
            graphs: vec![
                graph("init1", 1),
                graph("prefill128", 4),
                graph("decode1", 5),
                graph("resume1", 6),
                graph("speculative1x1", 8),
                graph("logprob64", 12),
                // A terminal pair: the encoder-only twin writes no generation.
                graph("prefill256", 4),
                graph("terminal_prefill256", 14),
            ],
        },
        frontend: Default::default(),
        max_sequence_tokens: 8192,
        serving_page_tokens: 0,
        serving_concurrency: 0,
        serving_model_id: String::new(),
        serving_snapshots: 0,
        prefill_chunk_size: 0,
    };
    for (name, expected) in [
        ("init1", false),
        ("prefill128", true),
        ("decode1", true),
        ("resume1", true),
        ("speculative1x1", true),
        ("logprob64", true),
        ("prefill256", false),
        ("terminal_prefill256", true),
    ] {
        assert_eq!(is_sampling_launch(&pkg, name), expected, "{name}");
    }
    assert_eq!(signed_vocabulary(&pkg).unwrap(), 32);
    let mut huge = pkg;
    huge.model.vocabulary = u64::MAX;
    assert!(
        signed_vocabulary(&huge).is_err(),
        "an unrepresentable signed vocabulary must fail closed"
    );
}

/// The official-package parity check's request (`gb202-reproduce-clients/1`,
/// #998 c46256): raw prompt ids, legacy `logprobs: 5`, ids as `token_id:<n>`,
/// a seed and one token, against the official package's table geometry. It
/// must be admitted as a top-5 generation-logprob plan, not refused.
#[test]
fn the_official_parity_request_is_a_top5_token_id_plan() {
    let tokenizer = wire_tokenizer();
    let geometry = LogprobGeometry {
        frames: 2,
        lanes: 32,
        positions: 8,
        fields: 258,
        top_k: 20,
        selection_ids: true,
    };
    let body = serde_json::json!({
        "model": "DeepSeek-V4.1-Flash",
        "prompt": [4, 2, 5, 6],
        "seed": 1234,
        "max_tokens": 1,
        "logprobs": 5,
        "return_tokens_as_token_ids": true
    });
    let plan = completion_plan_with(&tokenizer, &body, true, true, Some(&geometry), None)
        .expect("the parity request is served");
    let logprobs = plan.logprobs.expect("a generation-logprob plan");
    assert_eq!(logprobs.plan.top, 5);
    assert!(logprobs.tokens_as_token_ids);
    assert!(logprobs.logprob_token_ids.is_empty());
}
#[test]
fn completions_logprobs_validate_then_map_their_named_refusals() {
    let tokenizer = wire_tokenizer();
    let geometry = LogprobGeometry {
        frames: 2,
        lanes: 1,
        positions: 8,
        fields: 42,
        top_k: 20,
        selection_ids: false,
    };
    let body = serde_json::json!({
        "prompt": "hello", "max_tokens": 2, "logprobs": 3, "temperature": 0
    });
    let plan = completion_plan_with(&tokenizer, &body, true, true, Some(&geometry), None)
        .expect("a package with K=20 serves logprobs=3");
    assert_eq!(plan.logprobs.expect("validated plan").plan.top, 3);

    let error = completion_plan_with(&tokenizer, &body, true, true, None, None)
        .expect_err("no buffers is logprobs_unavailable");
    assert_eq!(error.code, Some("logprobs_unavailable"));

    let surface = crate::logprobs_claim::SurfaceError {
        code: "logprobs_writer_unproven",
        detail: "writer missing".into(),
    };
    let error = completion_plan_with(&tokenizer, &body, true, true, None, Some(&surface))
        .expect_err("an unproven table keeps its named code");
    assert_eq!(error.code, Some("logprobs_writer_unproven"));

    for (body, needle) in [
        (
            serde_json::json!({"prompt": ["a", "b"], "max_tokens": 2, "logprobs": 1}),
            "single-choice",
        ),
        (
            serde_json::json!({"prompt": "a", "max_tokens": 0, "logprobs": 1}),
            "max_tokens > 0",
        ),
        (
            serde_json::json!({"prompt": "a", "max_tokens": 2, "logprobs": 1, "echo": true}),
            "prompt logprobs",
        ),
    ] {
        let error = completion_plan_with(&tokenizer, &body, true, true, Some(&geometry), None)
            .expect_err("unsupported completion logprob combination");
        assert!(error.message.contains(needle), "{}", error.message);
    }

    // Review 2059: an explicit `prompt_logprobs:false` used to erase the
    // echo-derived control and let generation logprobs through. Both the
    // buffered and streaming shapes must refuse before any generation.
    for stream in [false, true] {
        for prompt_logprobs in [
            serde_json::json!(false),
            serde_json::json!(0),
            serde_json::json!(2),
        ] {
            let body = serde_json::json!({
                "prompt": "a",
                "max_tokens": 2,
                "logprobs": 1,
                "echo": true,
                "prompt_logprobs": prompt_logprobs,
                "stream": stream,
            });
            let error = completion_plan_with(&tokenizer, &body, true, true, Some(&geometry), None)
                .expect_err("echo + generation logprobs must be refused");
            assert_eq!(error.code, Some("prompt_logprobs_unavailable"));
            assert!(
                error.message.contains("prompt logprobs"),
                "{}",
                error.message
            );
        }
    }
    // Echo without a logprob control keeps its established shape.
    let echo = completion_plan_with(
        &tokenizer,
        &serde_json::json!({"prompt": "a", "max_tokens": 2, "echo": true}),
        true,
        true,
        Some(&geometry),
        None,
    )
    .expect("plain echo is unchanged");
    assert!(echo.request.echo);
    assert!(echo.logprobs.is_none());

    let error = completion_plan_with(&tokenizer, &body, true, false, Some(&geometry), None)
        .expect_err("template replay refuses");
    assert!(error.message.contains("--contract"), "{}", error.message);
    // The boot's speculative flag is not a plan input: an MTP boot routes a
    // logprob request to the dense arm (`Serving::mtp_request_eligible`), so
    // the plan validates the same package geometry it does on a dense boot.
}

/// The DSV41 decode shape, end to end over the real staging and the real
/// completion finalizer: a prefill publishes the first token, each decode
/// consumes the previous sample from `request_pending_token` and publishes
/// the next one, and the production `completion_choice_text` renders nine
/// tokens with `finish_reason: stop`.
#[test]
fn a_pending_page_decode_completes_nine_tokens_with_stop() {
    use crate::contract_stage::pending_page_cpu::{completions, FIRST_TOKEN};
    let completion = completions(10, &[FIRST_TOKEN + 9], 1)
        .pop()
        .expect("one completion");
    assert!(completion.stopped);
    assert_eq!(
        completion.tokens,
        (FIRST_TOKEN..FIRST_TOKEN + 9).collect::<Vec<_>>()
    );

    let (tokenizer, _) = replay_tokenizer();
    let body = serde_json::json!({"prompt": "a", "max_tokens": 10});
    let (plan, group) = completion_test_group(&tokenizer, body);
    let (conn, _client) = pair();
    let lane = completion_test_lane(
        conn,
        &group,
        &plan,
        0,
        0,
        "a",
        completion.tokens.clone(),
        completion.stopped,
        completion.tokens.len(),
    );
    let (text, finish) = completion_choice_text(&tokenizer, &lane).expect("the finalizer renders");
    assert_eq!(text, "abcdefghi", "nine sampled tokens become text");
    assert_eq!(finish, "stop", "the package stop id ends the answer");
}

/// The same path without a stop id spends its budget: nine sampled tokens
/// and `finish_reason: length`, not a silent short answer.
#[test]
fn a_pending_page_decode_reports_length_at_the_budget() {
    use crate::contract_stage::pending_page_cpu::completions;
    let completion = completions(9, &[], 1).pop().expect("one completion");
    assert!(!completion.stopped);
    assert_eq!(completion.tokens.len(), 9);

    let (tokenizer, _) = replay_tokenizer();
    let body = serde_json::json!({"prompt": "a", "max_tokens": 9});
    let (plan, group) = completion_test_group(&tokenizer, body);
    let (conn, _client) = pair();
    let lane = completion_test_lane(
        conn,
        &group,
        &plan,
        0,
        0,
        "a",
        completion.tokens.clone(),
        completion.stopped,
        completion.tokens.len(),
    );
    let (text, finish) = completion_choice_text(&tokenizer, &lane).expect("the finalizer renders");
    assert_eq!(text, "abcdefghi");
    assert_eq!(finish, "length", "no stop id means the budget ended it");
}

/// Four same-process ranks stage the same frame into independent pages. Each
/// rank's sampled token vector and its digest must be identical: this is the
/// property the world front checks before it publishes any text.
#[test]
fn a_four_rank_world_agrees_on_a_multi_token_completion() {
    use crate::contract_stage::pending_page_cpu::completions;
    use sha2::{Digest, Sha256};
    let ranks = completions(12, &[], 4);
    assert_eq!(ranks.len(), 4);
    assert!(ranks[0].tokens.len() >= 8);
    for (rank, completion) in ranks.iter().enumerate() {
        assert_eq!(
            completion, &ranks[0],
            "rank {rank} sampled a different token vector"
        );
    }
    let digest = |completion: &crate::contract_stage::pending_page_cpu::CpuCompletion| {
        let mut hasher = Sha256::new();
        for token in &completion.tokens {
            hasher.update(token.to_le_bytes());
        }
        hasher.finalize()
    };
    let first = digest(&ranks[0]);
    for (rank, completion) in ranks.iter().enumerate() {
        assert_eq!(digest(completion), first, "rank {rank} digest disagreed");
    }
}
/// Rank 0's body is the only one `world_proxy` publishes, so a follower's
/// pre-token keep-alives are rank-local bytes the comparator has to drop: a
/// follower writes none. A `--peer` rank is its own front (no same-process
/// world) and keeps the configured interval, as does a single-rank boot.
#[test]
fn a_follower_rank_writes_no_pre_token_keepalive() {
    let interval = |secs| std::time::Duration::from_secs(secs);
    assert_eq!(
        stream_keepalive_for_rank(Some(0), true, SSE_KEEPALIVE_DEFAULT_SECS),
        interval(SSE_KEEPALIVE_DEFAULT_SECS),
        "rank 0 publishes its body and must keep the front alive during prefill"
    );
    for follower in [Some(1), Some(2)] {
        assert_eq!(
            stream_keepalive_for_rank(follower, true, SSE_KEEPALIVE_DEFAULT_SECS),
            std::time::Duration::ZERO,
            "{} never reaches a client",
            follower.unwrap()
        );
    }
    assert_eq!(
        stream_keepalive_for_rank(Some(1), false, 7),
        interval(7),
        "a --peer rank is its own front"
    );
    assert_eq!(
        stream_keepalive_for_rank(None, false, 7),
        interval(7),
        "a single-rank boot is rank 0"
    );
    assert_eq!(
        stream_keepalive_for_rank(Some(0), true, 0),
        std::time::Duration::ZERO,
        "a disabled interval stays disabled"
    );
}
