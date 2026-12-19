//! The client sampling contract at the chat seam: a raw `temperature: 0` is a
//! per-request greedy lane, not a near-greedy `1e-8`.
use super::*;

/// A raw `temperature: 0` (or `-0.0`) on the DSV41 `temperature-range` export
/// overrides the client's own `top_k` and `top_p` with the greedy triple, while
/// the staged temperature stays the positive window minimum. A 0.5 lane in the
/// same serving keeps `top_k = -1`.
#[test]
fn a_zero_temperature_lane_on_the_dsv41_window_stages_the_greedy_triple() {
    let mut serving = replay_serving(false, &[1], false);
    serving.model_defaults.declared = Some(dsv41_package_sampling_with_temperature_range());
    let (tokenizer, _) = replay_tokenizer();
    let lane = |temperature: f64| {
        serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "seed": 9,
            "temperature": temperature,
            "top_k": 5,
            "top_p": 0.1,
        })
    };
    for temperature in [0.0, -0.0] {
        let input = chat_input(
            &serving,
            &tokenizer,
            &lane(temperature),
            "/v1/chat/completions",
        )
        .expect("the replay package renders");
        assert_eq!(
            input.sampling.temperature, 0.01,
            "the staged value is the window minimum"
        );
        assert_eq!(
            input.sampling.top_k, 1,
            "temperature {temperature} is greedy on the scoped package"
        );
        assert_eq!(input.sampling.top_p, 1.0);
        assert_eq!(input.sampling.min_p, 0.0);
    }

    let half = chat_input(&serving, &tokenizer, &lane(0.5), "/v1/chat/completions")
        .expect("the replay package renders");
    assert_eq!(half.sampling.top_k, -1, "0.5 is not a greedy lane");
}

/// A raw `temperature: 0` outside the DSV41 window keeps the package's
/// clamp/pin result and is not greedy (`docs/637` §Scope): Qwen 3.8 stages
/// 0.7, GLM 5.3 0.95, and the current range-less DSV41 package 1.0.
#[test]
fn a_zero_temperature_outside_the_dsv41_window_is_not_greedy() {
    let (tokenizer, _) = replay_tokenizer();
    let body = serde_json::json!({
        "messages": [{"role": "user", "content": "hi"}],
        "temperature": 0,
        "top_k": 5,
        "top_p": 0.1,
    });
    for (name, declared, temperature, top_p, top_k) in [
        ("qwen38", qwen38_package_sampling(), 0.7, 0.8, 20),
        ("glm53", glm53_package_sampling(), 0.95, 0.95, -1),
        ("dsv41 current", dsv41_package_sampling(), 1.0, 0.95, -1),
    ] {
        let mut serving = replay_serving(false, &[1], false);
        serving.model_defaults.declared = Some(declared);
        let input = chat_input(&serving, &tokenizer, &body, "/v1/chat/completions")
            .expect("the replay package renders");
        assert_eq!(
            input.sampling.temperature, temperature,
            "{name} must keep the clamp/pin result, not the greedy triple"
        );
        assert_eq!(input.sampling.top_p, top_p, "{name}");
        assert_eq!(input.sampling.top_k, top_k, "{name}");
    }
}

fn qwen38_package_sampling() -> ember_core::manifest::Sampling {
    ember_core::manifest::Sampling {
        temperature: 1.0,
        top_p: 0.95,
        top_k: 20,
        ranges: ember_core::manifest::SamplingRanges {
            temperature: Some(ember_core::manifest::SamplingRange { min: 0.7, max: 1.0 }),
            top_p: Some(ember_core::manifest::SamplingRange {
                min: 0.8,
                max: 0.95,
            }),
            presence_penalty: Some(ember_core::manifest::SamplingRange { min: 0.0, max: 2.0 }),
            ..ember_core::manifest::SamplingRanges::default()
        },
        ..ember_core::manifest::Sampling::default()
    }
}

fn glm53_package_sampling() -> ember_core::manifest::Sampling {
    ember_core::manifest::Sampling {
        temperature: 1.0,
        top_p: 0.95,
        top_k: -1,
        ranges: ember_core::manifest::SamplingRanges {
            temperature: Some(ember_core::manifest::SamplingRange {
                min: 0.95,
                max: 1.0,
            }),
            top_p: Some(ember_core::manifest::SamplingRange {
                min: 0.95,
                max: 1.0,
            }),
            ..ember_core::manifest::SamplingRanges::default()
        },
        ..ember_core::manifest::Sampling::default()
    }
}
