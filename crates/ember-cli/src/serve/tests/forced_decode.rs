//! The diagnostic `forced_tokens` plan (`completion::forced_decode_plan`).
use super::*;
#[test]
fn forced_decode_plan_requires_the_gate_and_a_matching_budget_and_geometry() {
    let tokenizer = wire_tokenizer();
    let geometry = LogprobGeometry {
        frames: 2,
        lanes: 4,
        positions: 8,
        fields: 42,
        top_k: 20,
        selection_ids: true,
    };
    // An ordinary completions request must not evaluate the package
    // vocabulary at all: the earlier check note measured a 500 there for a
    // declaration above u32::MAX.
    let plain = completion_plan(
        &tokenizer,
        &serde_json::json!({"prompt": "hello", "max_tokens": 4}),
    )
    .expect("parses without forced_tokens");
    assert!(forced_decode_plan(
        &plain,
        true,
        Speculation::Off,
        Some(&geometry),
        None,
        || { panic!("the vocabulary must not be read without forced_tokens") }
    )
    .expect("an ordinary request")
    .is_none());
    let plan = completion_plan(
        &tokenizer,
        &serde_json::json!({
            "prompt": "hello", "max_tokens": 4, "forced_tokens": [1, 2, 3]
        }),
    )
    .expect("forced_tokens parses without a logprob control");
    // The gate refusal is the typed 400, before the vocabulary bound.
    let error = forced_decode_plan(
        &plan,
        false,
        Speculation::Off,
        Some(&geometry),
        None,
        || panic!("the gate refusal precedes the vocabulary check"),
    )
    .expect_err("the gate is off");
    assert!(error.message.contains("--diagnostic-forced-decode"));
    // Every later case passes the gate with the package's geometry.
    let validate = |plan: &CompletionPlan, speculation: Speculation| {
        forced_decode_plan(plan, true, speculation, Some(&geometry), None, || Ok(100))
    };
    let forced = validate(&plan, Speculation::Off)
        .expect("the reference request validates")
        .expect("a forced plan");
    assert_eq!(forced.tokens, vec![1, 2, 3]);
    assert_eq!(forced.logprobs.plan.top, 20);
    assert!(forced.logprobs.tokens_as_token_ids);

    let too_short = completion_plan(
        &tokenizer,
        &serde_json::json!({
            "prompt": "hello", "max_tokens": 4, "forced_tokens": [1, 2, 3, 4]
        }),
    )
    .expect("parses");
    let error =
        validate(&too_short, Speculation::Off).expect_err("four forced steps leave no launch");
    assert!(error.message.contains("allows 3"));

    let out_of_vocab = completion_plan(
        &tokenizer,
        &serde_json::json!({
            "prompt": "hello", "max_tokens": 2, "forced_tokens": [100]
        }),
    )
    .expect("parses");
    let error = validate(&out_of_vocab, Speculation::Off)
        .expect_err("id 100 is outside a 100-token vocabulary");
    assert!(error.message.contains("outside the package vocabulary"));

    let no_geometry = completion_plan(
        &tokenizer,
        &serde_json::json!({
            "prompt": "hello", "max_tokens": 2, "forced_tokens": [1]
        }),
    )
    .expect("parses");
    let error = forced_decode_plan(&no_geometry, true, Speculation::Off, None, None, || Ok(100))
        .expect_err("forced decode needs the logprob table");
    assert_eq!(error.code, Some("logprobs_unavailable"));

    let streamed = completion_plan(
        &tokenizer,
        &serde_json::json!({
            "prompt": "hello", "max_tokens": 2, "forced_tokens": [1], "stream": true
        }),
    )
    .expect("parses");
    let error = validate(&streamed, Speculation::Off).expect_err("streaming is refused");
    assert!(error.message.contains("stream=false"));

    let multi = completion_plan(
        &tokenizer,
        &serde_json::json!({
            "prompt": "hello", "max_tokens": 2, "forced_tokens": [1], "n": 2
        }),
    )
    .expect("parses");
    let error = validate(&multi, Speculation::Off).expect_err("n>1 is refused");
    assert!(error.message.contains("single-choice"));

    let mtp = completion_plan(
        &tokenizer,
        &serde_json::json!({
            "prompt": "hello", "max_tokens": 2, "forced_tokens": [1]
        }),
    )
    .expect("parses");
    let error = validate(&mtp, Speculation::On).expect_err("MTP is refused");
    assert!(error.message.contains("speculative serving path"));
    // A package with no dense graphs names the reason instead of a retired
    // flag.
    let error =
        validate(&mtp, Speculation::Only).expect_err("a speculative-only package refuses it");
    assert!(!error.message.contains("--no-mtp"), "{}", error.message);
    assert!(
        error.message.contains("no dense decode graphs"),
        "{}",
        error.message
    );
}
