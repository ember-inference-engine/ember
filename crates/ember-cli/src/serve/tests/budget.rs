//! The output-budget contract: an omitted `max_tokens` is the remaining served
//! window (the declared context lowered to the mapped KV), `--max-new-tokens`
//! is an operator cap, and `/v1/models` advertises that served window.
use super::*;

#[test]
fn dp_ep_discovery_agrees_without_clamping_owner_admission() {
    let world = crate::rank_group::RankWorld::new(vec![0, 1, 2, 3]).unwrap();
    world
        .install_parallelism(
            ember_core::ParallelismContract::dp_ep(
                4,
                ember_core::EpCodec::Mxfp8,
                ember_core::EpCodec::Mxfp8,
                ember_core::EpExpertLayout::Interleaved,
                false,
            )
            .unwrap(),
        )
        .unwrap();
    let pages = [64, 48, 80, 32];
    std::thread::scope(|scope| {
        for (rank, count) in pages.into_iter().enumerate() {
            let world = &world;
            scope.spawn(move || {
                world
                    .report_capacity(rank, count * 4096, count, 4096)
                    .unwrap()
            });
        }
    });
    let mut serving = replay_serving(true, &[1], false);
    serving.max_batch = 32;
    let tp = ollama_discovery(&serving);
    assert!(tp.vision && tp.audio);
    serving.test_world = Some(world);
    for count in pages {
        serving.backed.as_mut().unwrap().pages = count;
        assert_eq!(serving.request_window_tokens(), count * 16);
        let card = model_card(&serving);
        assert_eq!(card["flare"]["default_max_tokens"], 512);
        assert_eq!(card["flare"]["max_concurrency"], 128);
        assert_eq!(
            card["flare"]["input_modalities"],
            serde_json::json!(["text", "image"])
        );
        assert!(
            card["flare"]["max_images_per_prompt"]
                .as_u64()
                .is_some_and(|n| n > 0),
            "DP-EP package with declared vision graphs must advertise image limits: {card}"
        );
        let ollama = ollama_discovery(&serving);
        assert!(ollama.vision && !ollama.audio);
    }
    // A text-only DP-EP package (no declared vision graphs) still suppresses vision.
    serving
        .contracts
        .model
        .graphs
        .retain(|g| g.kind != crate::contract_stage::kind::VISION);
    let text_card = model_card(&serving);
    assert_eq!(
        text_card["flare"]["input_modalities"],
        serde_json::json!(["text"])
    );
    assert_eq!(text_card["flare"]["max_images_per_prompt"], 0);
    let text_ollama = ollama_discovery(&serving);
    assert!(!text_ollama.vision && !text_ollama.audio);
}

/// An omitted `max_tokens` is the remaining served window, not a server
/// default: a 1k prompt on a 131k package gets 130k tokens of answer room. A
/// prompt that fills the window is an invalid output limit, not a context
/// refusal.
#[test]
fn omitted_max_tokens_is_the_remaining_window() {
    let declared = 131_072u64;
    assert_eq!(
        effective_budget(None, None, declared, declared, 131_048, true).expect("24 remain"),
        24
    );
    assert_eq!(
        effective_budget(None, None, declared, declared, 131_071, true).expect("1 remains"),
        1
    );
    assert_eq!(
        effective_budget(None, None, declared, declared, 1_000, true).expect("the whole remainder"),
        (declared - 1_000) as i64
    );
    let err = effective_budget(None, None, declared, declared, 131_072, true)
        .expect_err("no room for output");
    assert!(format!("{err:#}").contains("output limit"), "{err:#}");
    assert!(
        effective_budget(None, None, 0, 0, 131_072, true).is_err(),
        "contract mode cannot skip the cap through a zero window"
    );
    assert_eq!(
        effective_budget(None, None, declared, declared, 1_000, false).expect("template mode"),
        (declared - 1_000) as i64,
        "a template boot with a declared window uses the same remainder"
    );
    assert_eq!(
        effective_budget(None, None, 0, 0, 1_000, false).expect("template, no window"),
        i64::from(i32::MAX),
        "no declared window and no mapped KV: the wire limit is the only bound"
    );
    assert_eq!(
        effective_budget(Some(24), None, declared, declared, 131_048, true).expect("explicit wins"),
        24
    );
}

/// `--max-new-tokens` is an operator cap on both an omitted limit and an
/// explicit one; an explicit limit below the cap is unchanged.
#[test]
fn the_operator_cap_bounds_omitted_and_explicit_budgets() {
    let declared = 131_072u64;
    assert_eq!(
        effective_budget(None, Some(64), declared, declared, 1_000, true).expect("capped"),
        64
    );
    assert_eq!(
        effective_budget(None, Some(64), declared, declared, 131_048, true)
            .expect("window is tighter"),
        24
    );
    assert_eq!(
        effective_budget(Some(4_096), Some(64), declared, declared, 1_000, true)
            .expect("explicit capped"),
        64
    );
    assert_eq!(
        effective_budget(Some(32), Some(64), declared, declared, 1_000, true)
            .expect("below the cap"),
        32
    );
    assert_eq!(
        effective_budget(None, Some(64), 0, 0, 1_000, false).expect("template cap"),
        64
    );
}

/// The request seam applies the same rule as `effective_budget`, on contract
/// and template boots: an omitted `max_tokens` is the served window minus the
/// rendered prompt, where the window is the declared context lowered to the
/// mapped KV. An explicit small limit is unchanged and an explicit limit past
/// the window is left for the declared-context refusal instead of being
/// silently clamped; the operator cap lowers both.
#[test]
fn the_chat_input_budget_is_the_remaining_window() {
    let mut serving = replay_serving(false, &[1], false);
    let declared = serving.context_limit_tokens();
    let window = serving.request_window_tokens();
    assert!(
        declared > window,
        "the fixture's mapped pool is narrower than its declared context"
    );
    assert!(
        window > 64,
        "the fixture must be wider than the old default"
    );
    let body = serde_json::json!({
        "model": "replay-model",
        "messages": [{"role": "user", "content": "hi"}],
    });
    let omitted = chat_input(
        &serving,
        serving.tokenizer.as_ref(),
        &body,
        "/v1/chat/completions",
    )
    .expect("an omitted limit admits");
    let prompt = omitted.ids.len() as i64;
    assert_eq!(
        omitted.budget,
        window as i64 - prompt,
        "the static arm's budget is bounded by the pages it backs"
    );

    // A template boot with the same declared window serves the same budget:
    // the rule belongs to the request, not to the staging source.
    serving.contract = false;
    let template = chat_input(
        &serving,
        serving.tokenizer.as_ref(),
        &body,
        "/v1/chat/completions",
    )
    .expect("a template boot admits");
    assert_eq!(template.budget, window as i64 - prompt);
    serving.contract = true;

    let mut explicit = body.clone();
    explicit["max_tokens"] = serde_json::json!(4);
    assert_eq!(
        chat_input(
            &serving,
            serving.tokenizer.as_ref(),
            &explicit,
            "/v1/chat/completions"
        )
        .expect("a small explicit limit admits")
        .budget,
        4
    );
    let mut large = body.clone();
    large["max_tokens"] = serde_json::json!(1_000_000);
    let large = chat_input(
        &serving,
        serving.tokenizer.as_ref(),
        &large,
        "/v1/chat/completions",
    )
    .expect("the control gate keeps an in-range explicit value");
    assert_eq!(large.budget, 1_000_000);
    assert!(
        context_refusal(
            large.ids.len(),
            large.budget,
            declared,
            serving.page_tokens as u32,
            None,
            0
        )
        .is_some(),
        "the declared-context seam still refuses an explicit overrun"
    );

    // `--max-new-tokens` caps the omitted remainder and an explicit value.
    serving.defaults.max_new_tokens = Some(32);
    assert_eq!(
        chat_input(
            &serving,
            serving.tokenizer.as_ref(),
            &body,
            "/v1/chat/completions"
        )
        .expect("a capped omitted limit admits")
        .budget,
        32
    );
    assert_eq!(
        chat_input(
            &serving,
            serving.tokenizer.as_ref(),
            &explicit,
            "/v1/chat/completions"
        )
        .expect("a capped explicit limit admits")
        .budget,
        4,
        "an explicit limit below the cap keeps its value"
    );
    explicit["max_tokens"] = serde_json::json!(100);
    assert_eq!(
        chat_input(
            &serving,
            serving.tokenizer.as_ref(),
            &explicit,
            "/v1/chat/completions"
        )
        .expect("a capped explicit limit admits")
        .budget,
        32,
        "an explicit limit above the cap is lowered to it"
    );
}

/// `/v1/models` advertises the window an omitted limit actually gets: the
/// declared context lowered to the mapped KV, then the operator cap. The repo
/// fixture declares 4,096 and maps 64 pages of 16 tokens, so a card that
/// published the declared value would over-advertise by 4x.
#[test]
fn the_model_card_advertises_the_served_window_as_the_default_budget() {
    let mut serving = replay_serving(false, &[1], false);
    let declared = serving.context_limit_tokens();
    let window = serving.request_window_tokens();
    assert_eq!(
        (declared, window),
        (4_096, 1_024),
        "the fixture declares 4,096 tokens and maps 1,024"
    );
    assert_eq!(serving.defaults.max_new_tokens, None);
    let card = model_card(&serving);
    assert_eq!(card["max_model_len"], serde_json::json!(declared));
    assert_eq!(
        card["flare"]["default_max_tokens"],
        serde_json::json!(window)
    );
    // The operator cap lowers it; a cap above the window cannot raise it.
    serving.defaults.max_new_tokens = Some(64);
    assert_eq!(
        model_card(&serving)["flare"]["default_max_tokens"],
        serde_json::json!(64)
    );
    serving.defaults.max_new_tokens = Some(2_048);
    assert_eq!(
        model_card(&serving)["flare"]["default_max_tokens"],
        serde_json::json!(window)
    );
    // No declared window and no mapped KV: nothing is advertised.
    serving.max_tokens = 0;
    serving.page_table_reach = 0;
    serving.backed = None;
    serving.defaults.max_new_tokens = None;
    assert_eq!(serving.request_window_tokens(), 0);
    assert_eq!(
        model_card(&serving)["flare"]["default_max_tokens"],
        serde_json::json!(0)
    );
}

/// The output-limit refusal names the served window, and the declared context
/// when the two differ: on a clamped boot the number the boot maps must not be
/// presented as the package's declaration. Every other route reaches the same
/// seam through `chat_input`, so the call site is what this pins.
#[test]
fn the_output_limit_refusal_names_the_served_window_when_the_boot_is_clamped() {
    let serving = replay_serving(false, &[1], false);
    assert_eq!(serving.context_limit_tokens(), 4_096);
    assert_eq!(serving.request_window_tokens(), 1_024);
    let body = serde_json::json!({
        "model": "replay-model",
        // One token per printable character in the replay vocabulary; the
        // rendered frame adds its own tokens, so this fills the mapped window.
        "messages": [{"role": "user", "content": "a".repeat(1_024)}],
    });
    let err = match chat_input(
        &serving,
        serving.tokenizer.as_ref(),
        &body,
        "/v1/chat/completions",
    ) {
        Ok(_) => panic!("the prompt fills the mapped window"),
        Err(err) => err,
    };
    let err = format!("{err:#}");
    assert!(err.contains("served 1024-token window"), "{err}");
    assert!(err.contains("package declares 4096"), "{err}");
    assert!(!err.contains("declared 1024"), "{err}");

    // With no mapped narrowing the same seam keeps naming the declared
    // context.
    let err = effective_budget(None, None, 4_096, 4_096, 4_096, true)
        .expect_err("the prompt fills the declared window");
    assert!(
        format!("{err:#}").contains("package's declared 4096-token context"),
        "{err:#}"
    );
}

/// A batch lane's prefill plan stops before the decode launches: the batch
/// path stages each decode step from `decode_batch`, so an omitted limit of
/// the whole declared window must not build one name per token. The
/// single-request path still plans its runs.
#[test]
fn a_batch_prefill_plan_does_not_materialize_the_output_budget() {
    let serving = replay_serving(false, &[1], false);
    let resume = crate::contract_stage::Resume {
        prefix_len: 0,
        prefix_slot: 1,
        snapshot_slot: 2,
        generation: 1,
        page_base: 0,
    };
    let (batch, _) = serving
        .plan_ladder(
            4,
            1_048_576,
            &resume,
            &[],
            None,
            false,
            true,
            0,
            false,
            false,
            false,
            false,
        )
        .expect("the batch prefill plan");
    assert!(
        !batch.iter().any(|name| name.contains("decode")),
        "a batch prefill plan carries no decode launch: {batch:?}"
    );
    assert!(
        batch.len() < 32,
        "the plan must not build one name per budget token: {batch:?}"
    );

    let (single, _) = serving
        .plan_ladder(
            4,
            8,
            &resume,
            &[],
            None,
            false,
            true,
            0,
            false,
            false,
            false,
            true,
        )
        .expect("the single-request plan");
    assert!(
        single.iter().any(|name| name.contains("decode")),
        "the single-request path runs its planned decodes: {single:?}"
    );
}
