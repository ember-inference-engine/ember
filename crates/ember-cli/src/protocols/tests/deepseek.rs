//! DeepSeek wire-compatibility tests: the usage cache split and the model
//! card's context-length field. This module is deliberately NOT under
//! `#[rustfmt::skip]`: new tests stay formatted while the legacy test files
//! keep their pre-format indentation.
use super::*;

/// DeepSeek's usage schema carries the context-cache split at the top level
/// and documents `prompt_tokens` as their sum; `cached_tokens` is the same hit
/// count under `prompt_tokens_details`.
#[test]
fn chat_usage_reports_the_deepseek_cache_hit_and_miss_counts() {
    let usage = chat_usage(10, 4, 7, 1);
    assert_eq!(usage["prompt_cache_hit_tokens"], 7);
    assert_eq!(usage["prompt_cache_miss_tokens"], 3);
    assert_eq!(
        usage["prompt_cache_hit_tokens"].as_u64().unwrap()
            + usage["prompt_cache_miss_tokens"].as_u64().unwrap(),
        usage["prompt_tokens"].as_u64().unwrap(),
        "prompt_tokens is the hit + miss split"
    );
    assert_eq!(usage["prompt_tokens_details"]["cached_tokens"], 7);
    let full_hit = chat_usage(5, 1, 5, 0);
    assert_eq!(full_hit["prompt_cache_hit_tokens"], 5);
    assert_eq!(full_hit["prompt_cache_miss_tokens"], 0);
    let no_hit = chat_usage(5, 1, 0, 0);
    assert_eq!(no_hit["prompt_cache_hit_tokens"], 0);
    assert_eq!(no_hit["prompt_cache_miss_tokens"], 5);
}

/// DeepSeek's model card names the context capacity `context_window` ("the
/// total token capacity of the context window, counting both input and output
/// tokens"); the served card publishes it alongside `max_model_len` with the
/// same value.
#[test]
fn model_card_publishes_deepseeks_context_window() {
    let card = model_card(
        "org/checkpoint",
        1_700_000_000,
        131_072,
        151_936,
        20,
        4,
        2_048,
        64,
        SamplingCard {
            defaults: json!({}),
            ranges: None,
            greedy: false,
        },
        &ImageLimits::default(),
        false,
        vec!["text"],
        false,
        false,
        "full",
        true,
    );
    assert_eq!(card["max_model_len"], 131_072);
    assert_eq!(card["context_window"], 131_072);
}
