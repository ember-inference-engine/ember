//! The `lookahead` admission tests; split out of `lookahead.rs` unchanged.
use super::*;

/// C8 lane replacement through the production admission path: a candidate
/// window that conflicts with a replacement lane's alias must demote that
/// lane onto a row no survivor names. Reverting the assignment to the old
/// index fallback gives the replacement row 6, the survivor's row, and
/// fails this test.
#[test]
fn lease_admission_demotes_a_replacement_to_a_distinct_scratch_row() {
    let (survivor_conn, _) = pair();
    let (replacement_conn, _) = pair();
    let mut survivor = test_live(survivor_conn);
    survivor.slot = 1;
    survivor.resume.page_base = 0;
    survivor.pages = vec![0; 4];
    survivor.resume.snapshot_slot = scratch_snapshot_row(4, 1);
    let mut replacement = test_live(replacement_conn);
    replacement.slot = 0;
    replacement.resume.page_base = 0;
    replacement.pages = vec![0; 4];
    replacement.resume.snapshot_slot = scratch_snapshot_row(4, 0);
    let mut lives = [survivor, replacement];
    let mut cached = std::collections::VecDeque::new();
    let mut reserved: std::collections::BTreeSet<i64> =
        [scratch_snapshot_row(4, 0), scratch_snapshot_row(4, 1)]
            .into_iter()
            .collect();
    // Row 5 aliases the candidate's KV window, so admission must demote it.
    let aliases = std::iter::once(100u32..104).collect::<Vec<_>>();
    let mut resume = crate::contract_stage::Resume {
        prefix_len: 0,
        prefix_slot: 0,
        snapshot_slot: 7,
        generation: 1,
        page_base: 100,
    };
    let mut released = Vec::new();
    let state = LeaseState {
        page_tokens: 1,
        snapshot_row_lo: 5,
        snapshot_pages: &aliases,
        scratch_width: Some(4),
        cached: &mut cached,
        reserved_snapshots: &mut reserved,
        released: &mut released,
    };
    let ids = [0u32; 4];
    let invalidated =
        lease_admission_with(state, &mut lives, &ids, 0, &mut resume, None).expect("admit");
    assert_eq!(invalidated, 0);
    assert_eq!(resume.page_base, 100);
    assert_eq!(
        lives[1].resume.snapshot_slot,
        scratch_snapshot_row(4, 0),
        "the replacement keeps a row of its own"
    );
    assert_ne!(
        lives[1].resume.snapshot_slot, lives[0].resume.snapshot_slot,
        "the replacement must not publish into the survivor's row"
    );
    assert!(
        !reserved.contains(&scratch_snapshot_row(4, 0)),
        "the demoted lane's old reservation is dropped"
    );
    assert!(
        reserved.contains(&scratch_snapshot_row(4, 1)),
        "the survivor's reservation stays"
    );
}

/// C8 lane replacement: a survivor's dedicated scratch row is a physical
/// lane resource; a replacement in physical slot 0 at another vector index
/// must not resolve to the same row.
#[test]
fn replacement_scratch_rows_do_not_alias_a_survivor() {
    let (c0, _client0) = pair();
    let (c1, _client1) = pair();
    let mut survivor = test_live(c0);
    survivor.slot = 1;
    survivor.resume.snapshot_slot = scratch_snapshot_row(4, 1);
    let mut replacement = test_live(c1);
    replacement.slot = 0;
    replacement.resume.snapshot_slot = scratch_snapshot_row(4, 0);
    let lives = [survivor, replacement];
    assert_eq!(
        scratch_snapshot_row_for_lane(&lives, 0, 4),
        lives[0].resume.snapshot_slot,
        "a survivor keeps its scratch row"
    );
    assert_ne!(
        scratch_snapshot_row_for_lane(&lives, 1, 4),
        lives[0].resume.snapshot_slot,
        "the replacement must take a different scratch row"
    );
}

/// The integration tripwire: dropping C9's context validation, C13's
/// incremental decoder, or C8's alias/scratch split fails this test even
/// when the rest of the suite still compiles.
#[test]
fn the_c9_c13_c8_measured_mechanisms_are_all_live() {
    // C9: the constructor's first step is the package-context validation.
    let good = ember_core::manifest::CudaContext {
        flags: 24,
        cache: 0,
        limits: vec![ember_core::manifest::CudaLimit {
            id: 6,
            value: 25_165_824,
        }],
    };
    assert!(good.validate().is_ok());
    assert!(ember_core::manifest::CudaContext {
        cache: 4,
        ..Default::default()
    }
    .validate()
    .is_err());

    // C13: the incremental decoder retains a completed character once.
    let tokenizer = incremental_text_tokenizer();
    let mut incremental = IncrementalVisibleText::default();
    assert_eq!(
        incremental
            .update(&tokenizer, &[1, 2, 3, 4], false)
            .unwrap(),
        "héi"
    );

    // C8: an official-shaped row maps to KV pages while a scratch row does
    // not, so only aliased rows can retain a restore.
    let aliases = std::iter::once(100u32..104).collect::<Vec<_>>();
    assert_eq!(snapshot_alias_at(5, &aliases, 5), Some(100..104));
    assert_eq!(
        snapshot_alias_at(5, &aliases, scratch_snapshot_row(2, 0)),
        None
    );
}

/// A request whose prompt + answer exceeds the declared window is a 400 with
/// ember's typed context_limit code (docs/35), not a 500 and not an SSE stream.
#[test]
fn a_context_window_refusal_is_a_400_context_limit() {
    let err = anyhow::Error::new(crate::contract_stage::ContextWindow {
        prompt: 131_072,
        max_new: 24,
        declared: 131_072,
    });
    let (status, body) = error_response(&err, false);
    assert_eq!(status, "400 Bad Request");
    assert!(body.contains("\"code\":\"context_limit\""), "{body}");
    assert!(
        body.contains("exceeds this boot's 131072-token request window"),
        "{body}"
    );
    assert!(!body.contains("context_length_exceeded"), "{body}");
    assert!(!body.contains("  "), "no embedded space runs: {body}");
}

/// A zero or negative budget is refused instead of silently clamped to one
/// token; the declared check would otherwise reserve zero and admit a request
/// that decodes one position past the window.
#[test]
fn zero_or_negative_max_tokens_is_a_400_invalid_request() {
    for value in [0i64, -1, -4096] {
        let req = serde_json::json!({"max_tokens": value});
        let errors = budget_control_errors(&req);
        assert!(
            errors.iter().any(|e| e.contains("positive integer")),
            "{value}: {errors:?}"
        );
    }
    assert!(budget_control_errors(&serde_json::json!({"max_tokens": 1})).is_empty());
    let mixed =
        budget_control_errors(&serde_json::json!({"max_tokens": 0, "max_completion_tokens": 5}));
    assert!(
        mixed.iter().any(|e| e.contains("max_tokens must be")),
        "the range problem is named even when the two spellings disagree: {mixed:?}"
    );
}

/// The context seam decides per lane: one over-window lane is refused while
/// its siblings are admitted and keep going. `context_refusal` is the same
/// function both the single path and the batch lane check call.
#[test]
fn a_refused_batch_lane_leaves_its_siblings_admitted() {
    let admitted: Vec<bool> = [(131_072usize, 24i64), (131_048, 24), (10, 8)]
        .iter()
        .map(|(prompt, budget)| {
            context_refusal(*prompt, *budget, 131_072, 128, Some(2_000), 0).is_none()
        })
        .collect();
    assert_eq!(admitted, vec![false, true, true]);
}

/// The addressable sequence is the declared context bounded by the page
/// ids one `page_tables` row can name. The DSV41 package declares
/// 1,048,576 tokens and its row holds 8,192 pages of 128, so the two agree;
/// a 1,280-page row would bound the same declaration at 163,840.
#[test]
fn the_addressable_context_is_the_declared_window_bounded_by_the_page_row() {
    assert_eq!(effective_context(1_048_576, 8_192, 128), 1_048_576);
    assert_eq!(effective_context(1_048_576, 1_280, 128), 163_840);
    assert_eq!(effective_context(0, 1_280, 128), 163_840);
    assert_eq!(effective_context(131_072, 0, 128), 131_072);
    assert_eq!(effective_context(0, 0, 128), 0);
    // The fleet's 173,843-token warm request fits the package's true
    // 1,048,576-token window and the 94,045 mapped pages. The wedge the
    // ticket investigated is the LAUNCHGATE race, not any bound here.
    assert!(
        context_refusal(173_843, 256, 1_048_576, 128, Some(94_045), 0).is_none(),
        "the warm request fits every bound; its wedge is the launch gate, not a rank divergence"
    );
    // The same request against a 1,280-page reach is a typed request error,
    // not a launch-time 500.
    let err = context_refusal(
        173_843,
        256,
        effective_context(1_048_576, 1_280, 128),
        128,
        Some(94_045),
        0,
    )
    .expect("the row bound refuses");
    let (status, body) = error_response_for(WireProtocol::Chat, &err, false);
    assert_eq!(status, "400 Bad Request");
    assert!(body.contains("context_limit"), "{body}");
    assert!(body.contains("163840"), "{body}");
}

/// Review 394 B1: a contract boot whose plan has no `page_tables` buffer is
/// a supported static-slice boot, and it keeps the declared window.
/// `page_table_reach` answers 1 for the absent buffer (a real row width, not
/// a sentinel); assigning that 1 as a row bound refused every request longer
/// than one page. This is the reviewer's reproduction.
#[test]
fn a_boot_without_page_tables_keeps_the_declared_window() {
    let plan = replay_plan();
    assert!(
        !plan.buffers.iter().any(|b| b.name == "page_tables"),
        "the replay plan is the static-slice shape"
    );
    assert_eq!(
        crate::session::page_table_reach(&plan),
        1,
        "an absent buffer still reports one row width"
    );
    assert_eq!(
        page_table_row_bound(&plan),
        0,
        "the row bound applies only when the plan declares the buffer"
    );
    let mut serving = replay_serving(false, &[], false);
    serving.max_tokens = 4096;
    serving.page_table_reach = page_table_row_bound(&plan);
    assert!(
        serving.context_limit_tokens() > 128,
        "a static-slice boot must not refuse a multi-page request: {}",
        serving.context_limit_tokens()
    );
    assert_eq!(serving.context_limit_tokens(), 4096);
}

/// A prompt no declared prefill bucket can stage is a request error. It used
/// to unwind as a generic 500 after admission; the client can shorten it.
/// Review 394 N1: a streaming single request must decide this before its
/// SSE header, so the client gets the typed 400 rather than a 200 with one
/// terminal error frame.
#[test]
fn a_prompt_no_prefill_bucket_can_stage_is_a_typed_400() {
    let err = anyhow::Error::new(crate::contract_stage::ContextStage {
        prompt: 300,
        staged: 300,
        limit: 128,
    });
    let (status, body) = error_response_for(WireProtocol::Chat, &err, false);
    assert_eq!(status, "400 Bad Request");
    assert!(body.contains("context_limit"), "{body}");
    assert!(body.contains("300"), "{body}");

    // The production single path: a prompt that fits the request window
    // (4096 declared, 96 + 8 tokens here) but exceeds the plan's
    // `token_ids` buffer (32 tokens) with the only prefill bucket
    // (`prefill64`). `stage_contract_prefill` raises `ContextStage` while
    // the connection is still unstarted; no status line or SSE header has
    // been written when the refusal is decided.
    let mut serving = replay_serving(false, &[], false);
    serving.scripted = None;
    serving
        .plan_override
        .as_mut()
        .expect("replay plan")
        .buffers
        .push(ember_core::plan::BufferBinding {
            name: "token_ids".to_string(),
            capacity: 32 * 8,
            dtype: "int64".to_string(),
            shape: Vec::new(),
            device: None,
            offset: None,
            arena_selector: None,
        });
    let (mut conn, client) = pair();
    let request = serde_json::json!({
        "messages": [{"role": "user", "content": "a".repeat(96)}],
        "max_tokens": 8,
        "stream": true
    });
    let outcome = serving.handle_request(
        &mut conn,
        "POST".to_string(),
        "/v1/chat/completions".to_string(),
        serde_json::to_vec(&request).expect("request json"),
        String::new(),
        None,
    );
    assert!(
        outcome.is_err(),
        "the staging refusal must not be swallowed"
    );
    assert!(
        !conn.started,
        "no status line or SSE header may be written before the refusal"
    );
    let _ = dispatch_outcome_for(
        &mut conn,
        &mut serving.metrics,
        WireProtocol::Chat,
        serving.context_dead,
        outcome,
    );
    drop(conn);
    let reply = read_reply(client);
    assert!(
        reply.starts_with("HTTP/1.1 400 Bad Request"),
        "the refusal is a typed status: {reply}"
    );
    assert!(reply.contains("context_limit"), "{reply}");
    assert!(
        !reply.contains("text/event-stream"),
        "no SSE header before the refusal: {reply}"
    );
    assert!(
        !reply.contains("data: "),
        "no stream frame before the refusal: {reply}"
    );
}

/// The clamp boundary uses the runtime's effective budget (at least one
/// token), and the page cause still fires when the declared window is ample.
#[test]
fn the_clamp_boundary_uses_the_effective_budget() {
    assert!(
        context_refusal(131_072, 0, 131_072, 128, Some(2_000), 0).is_some(),
        "131072 + effective 1 is past the window"
    );
    assert!(
        context_refusal(131_071, 0, 131_072, 128, Some(2_000), 0).is_none(),
        "131071 + effective 1 fits exactly"
    );
    assert!(
        context_refusal(1_000, 8, 10_000, 128, Some(4), 0).is_some(),
        "the page bound still refuses when the declared window is ample"
    );
}

/// Contract mode refuses a zero declared window at boot; template replay may
/// still use the zero fallback.
#[test]
fn contract_mode_requires_a_declared_window() {
    assert!(require_declared_window(true, 131_072).is_ok());
    let err = require_declared_window(true, 0).expect_err("contract needs a window");
    assert!(
        format!("{err:#}").contains("max_sequence_tokens"),
        "{err:#}"
    );
    require_declared_window(false, 0).expect("template replay keeps page-only bounds");
}

/// A raw signed export has no capture template; without one, contract
/// staging is the only request-frame source and the boot selects it
/// automatically. An explicit `--contract` and a supplied template keep
/// their usual precedence.
#[test]
fn a_template_less_boot_selects_contract_staging() {
    let template = Path::new("fixtures/frame-protocol-nomtp.log");
    assert!(
        contract_staging_selected(false, None),
        "no template: the declarations are the only staging source"
    );
    assert!(contract_staging_selected(true, None));
    assert!(contract_staging_selected(true, Some(template)));
    assert!(
        !contract_staging_selected(false, Some(template)),
        "a supplied template keeps template replay"
    );
}

/// The two seams agree at the window boundary: an omitted budget that leaves
/// no room is an output-limit error before the declared check, and a fitted
/// omitted budget passes both; an explicit budget that overruns is refused by
/// the declared seam.
#[test]
fn omitted_budget_and_context_seam_agree_at_the_boundary() {
    let declared = 131_072u64;
    assert!(
        effective_budget(None, None, declared, declared, 131_072, true).is_err(),
        "prompt fills the window: no output room"
    );
    let budget =
        effective_budget(None, None, declared, declared, 131_048, true).expect("24 remain");
    assert_eq!(budget, 24);
    assert!(
        context_refusal(131_048, budget, declared, 128, Some(2_000), 0).is_none(),
        "the fitted omitted request passes both seams"
    );
    assert!(
        context_refusal(131_072, 24, declared, 128, Some(2_000), 0).is_some(),
        "an explicit overrun still fails the declared seam"
    );
}

/// A batch must run the decode graph built for its lane count: decode1 for
/// one lane, decode2 for two, decode4 for three or four. Running decode1
/// with live_rows > 1 leaves later lanes uncomputed (P0 corruption).
#[test]
fn the_decode_graph_follows_the_lane_count() {
    let model = |names: &[&str]| ember_core::ModelContract {
        version: 0,
        vocabulary: 0,
        vision: Default::default(),
        cache: Default::default(),
        frontend: Default::default(),
        audio: None,
        graphs: names
            .iter()
            .map(|name| ember_core::GraphContract {
                pending_token: None,
                name: name.to_string(),
                kind: 5,
                state_rows_per_request: 1,
                draft_cursor_lag: None,
                inputs: Vec::new(),
            })
            .collect(),
    };
    let m = model(&["init1", "prefill64", "decode1", "decode2", "decode4"]);
    assert_eq!(decode_graph_for(&m, 1).as_deref(), Some("decode1"));
    assert_eq!(decode_graph_for(&m, 2).as_deref(), Some("decode2"));
    assert_eq!(decode_graph_for(&m, 3).as_deref(), Some("decode4"));
    assert_eq!(decode_graph_for(&m, 4).as_deref(), Some("decode4"));
    assert!(
        decode_graph_for(&m, 5).is_none(),
        "a wave wider than the widest declared decodeN is refused, not narrowed"
    );
    assert!(decode_graph_for(&model(&["init1", "prefill64"]), 2).is_none());
    // Non-numeric decode names keep the old first-match fallback.
    assert_eq!(
        decode_graph_for(&model(&["init1", "decode_step", "decode_finish"]), 2).as_deref(),
        Some("decode_step")
    );
    // Numeric names win over the fallback.
    assert_eq!(
        decode_graph_for(&model(&["decode_step", "decode2"]), 2).as_deref(),
        Some("decode2")
    );
}

/// The lookahead's launch-count fact is the policy's count, not the
/// exact-width ladder's: a `cover` boot stages 31 live rows as one padded
/// `decode32` launch, so a prefetched successor stages the same graph and
/// the per-token launch count is unchanged. Continuous admission's steady
/// state is exactly such a lane count (31 of 32 rows while a join
/// prefills), and the old exact-ladder fact refused the prefetch there.
#[test]
fn a_cover_step_prefetches_a_lane_count_the_exact_ladder_splits() {
    let model = |names: &[&str]| ember_core::ModelContract {
        version: 0,
        vocabulary: 0,
        vision: Default::default(),
        cache: Default::default(),
        frontend: Default::default(),
        audio: None,
        graphs: names
            .iter()
            .map(|name| ember_core::GraphContract {
                pending_token: None,
                name: name.to_string(),
                kind: 5,
                state_rows_per_request: 1,
                draft_cursor_lag: None,
                inputs: Vec::new(),
            })
            .collect(),
    };
    let m = model(&[
        "init1",
        "prefill64",
        "decode1",
        "decode2",
        "decode4",
        "decode8",
        "decode16",
        "decode32",
    ]);
    let costs = crate::decode_cover::CoverCosts::new();
    let none = DecodeExclusions::default();
    // The exact ladder always split this count; the default cover does not.
    let ladder = dense_graph_groups_with(&m, 31, &none);
    assert_eq!(ladder.iter().sum::<usize>(), 31);
    assert!(ladder.len() > 1, "the exact ladder splits 31: {ladder:?}");
    assert_eq!(
        planned_decode_launches(DecodeWave::Cover, &m, 31, &none, &costs),
        1,
        "a cover boot stages one padded decode32 launch"
    );
    assert_eq!(
        cover_launches_with(&m, 31, &none, &costs),
        vec![crate::decode_cover::CoverLaunch {
            width: 32,
            live: 31
        }]
    );
    // A batched boot keeps the ladder and with it the refusal.
    assert_eq!(
        planned_decode_launches(DecodeWave::Batched, &m, 31, &none, &costs),
        ladder.len()
    );
    assert_eq!(
        planned_decode_launches(DecodeWave::Padded, &m, 31, &none, &costs),
        1
    );
    assert_eq!(
        planned_decode_launches(DecodeWave::PerLane, &m, 31, &none, &costs),
        31
    );
    assert_eq!(
        planned_decode_launches(DecodeWave::Cover, &m, 0, &none, &costs),
        0
    );
    // The seed table's near tie (16+1 = 24,030 us against decode32 =
    // 24,100 us) stays on one launch at 17 rows too.
    assert_eq!(
        planned_decode_launches(DecodeWave::Cover, &m, 17, &none, &costs),
        1
    );
    // The verdict now admits the 31-row lookahead under the default policy.
    let mut facts = prefetch_facts();
    facts.lanes = 31;
    facts.groups = planned_decode_launches(DecodeWave::Cover, &m, 31, &none, &costs);
    assert_eq!(dense_lookahead_verdict(&facts), None);
    facts.join_active = true;
    assert_eq!(
        dense_lookahead_verdict(&facts),
        Some("a continuous join is pending or prefilling"),
        "a join's prefill still vetoes the successor"
    );
}

/// The selected graph is never narrower than the wave: a batch with more
/// than one lane must not run a one-lane graph (the P0 corruption class).
#[test]
fn the_selected_decode_graph_covers_every_lane() {
    let model = ember_core::ModelContract {
        version: 0,
        vocabulary: 0,
        vision: Default::default(),
        cache: Default::default(),
        frontend: Default::default(),
        audio: None,
        graphs: ["decode1", "decode2", "decode4"]
            .iter()
            .map(|name| ember_core::GraphContract {
                pending_token: None,
                name: name.to_string(),
                kind: 5,
                state_rows_per_request: 1,
                draft_cursor_lag: None,
                inputs: Vec::new(),
            })
            .collect(),
    };
    for lanes in 1..=4 {
        let graph = decode_graph_for(&model, lanes).expect("a decode graph");
        let width: usize = graph.trim_start_matches("decode").parse().unwrap();
        assert!(
            width >= lanes,
            "lanes {lanes} selected {graph}, narrower than the wave"
        );
        if lanes > 1 {
            assert_ne!(graph, "decode1", "a wider wave must not run decode1");
        }
    }
    assert_eq!(decode_width(&model), Some(4));
    assert!(
        decode_graph_for(&model, 5).is_none(),
        "the boot cap is 4; a 5-lane wave has no graph and is refused"
    );
    assert_eq!(decode_width(&model2_without_numeric()), None);
}

/// A three-lane wave is the first width that is not a power of two: it must
/// take decode4, the narrowest graph that covers it, and never decode1.
#[test]
fn a_three_lane_wave_selects_decode4_and_never_decode1() {
    let model = ember_core::ModelContract {
        version: 0,
        vocabulary: 0,
        vision: Default::default(),
        cache: Default::default(),
        frontend: Default::default(),
        audio: None,
        graphs: ["decode1", "decode2", "decode4"]
            .iter()
            .map(|name| ember_core::GraphContract {
                pending_token: None,
                name: name.to_string(),
                kind: 5,
                state_rows_per_request: 1,
                draft_cursor_lag: None,
                inputs: Vec::new(),
            })
            .collect(),
    };
    assert_eq!(decode_graph_for(&model, 2).as_deref(), Some("decode2"));
    assert_eq!(
        decode_graph_for(&model, 3).as_deref(),
        Some("decode4"),
        "a non-power-of-two width takes the next graph that covers it"
    );
    assert_eq!(decode_graph_for(&model, 4).as_deref(), Some("decode4"));
    for lanes in 2..=4 {
        assert_ne!(
            decode_graph_for(&model, lanes).as_deref(),
            Some("decode1"),
            "a {lanes}-lane wave must never run the one-lane graph"
        );
    }
}

#[test]
fn a_missing_graph_and_a_too_wide_wave_are_named_differently() {
    let model = ember_core::ModelContract {
        version: 0,
        vocabulary: 0,
        vision: Default::default(),
        cache: Default::default(),
        frontend: Default::default(),
        audio: None,
        graphs: ["decode1", "decode2", "decode4"]
            .iter()
            .map(|name| ember_core::GraphContract {
                pending_token: None,
                name: name.to_string(),
                kind: 5,
                state_rows_per_request: 1,
                draft_cursor_lag: None,
                inputs: Vec::new(),
            })
            .collect(),
    };
    let too_wide = decode_refusal(&model, 5);
    assert!(
        too_wide.contains("widest declared decode graph (decode4)"),
        "{too_wide}"
    );
    let none = decode_refusal(&model2_without_numeric(), 2);
    assert!(none.contains("declares no decode graph"), "{none}");
}

#[test]
fn dense_groups_only_use_declared_decode_widths() {
    let model = ember_core::ModelContract {
        version: 0,
        vocabulary: 0,
        vision: Default::default(),
        cache: Default::default(),
        frontend: Default::default(),
        audio: None,
        graphs: [1usize, 2, 4, 8, 16, 32]
            .iter()
            .map(|width| ember_core::GraphContract {
                pending_token: None,
                name: format!("decode{width}"),
                kind: 5,
                state_rows_per_request: 1,
                draft_cursor_lag: None,
                inputs: Vec::new(),
            })
            .collect(),
    };
    assert_eq!(dense_graph_groups(&model, 32), vec![32], "one exact launch");
    assert_eq!(
        dense_graph_groups(&model, 31),
        vec![16, 8, 4, 2, 1],
        "a short wave keeps every launch at its captured width"
    );
    assert_eq!(dense_graph_groups(&model, 6), vec![4, 2]);
    assert_eq!(dense_graph_groups(&model, 3), vec![2, 1]);
    assert_eq!(dense_graph_groups(&model, 0), Vec::<usize>::new());
}

/// `--decode-exclude-widths`: an excluded width is never a launch group, so
/// its lane count is composed from the package's next smaller captured
/// widths. `padded` keeps its single covering launch.
#[test]
fn excluded_widths_are_never_a_launch_group() {
    let model = ember_core::ModelContract {
        version: 0,
        vocabulary: 0,
        vision: Default::default(),
        cache: Default::default(),
        frontend: Default::default(),
        audio: None,
        graphs: [1usize, 2, 4, 8, 16, 32]
            .iter()
            .map(|width| ember_core::GraphContract {
                pending_token: None,
                name: format!("decode{width}"),
                kind: 5,
                state_rows_per_request: 1,
                draft_cursor_lag: None,
                inputs: Vec::new(),
            })
            .collect(),
    };
    let eight = DecodeExclusions::parse("8").expect("a width list");
    assert_eq!(dense_graph_groups_with(&model, 8, &eight), vec![4, 4]);
    assert_eq!(dense_graph_groups_with(&model, 7, &eight), vec![4, 2, 1]);
    assert_eq!(
        dense_graph_groups_with(&model, 32, &eight),
        vec![32],
        "a full wave still takes its exact captured width"
    );
    assert_eq!(dense_graph_groups_with(&model, 16, &eight), vec![16]);
    assert_eq!(dense_graph_groups_with(&model, 6, &eight), vec![4, 2]);
    let both = DecodeExclusions::parse("8, 16").expect("a width list");
    assert_eq!(dense_graph_groups_with(&model, 32, &both), vec![32]);
    assert_eq!(dense_graph_groups_with(&model, 16, &both), vec![4, 4, 4, 4]);
    assert_eq!(
        dense_graph_groups_with(&model, 31, &both),
        vec![4, 4, 4, 4, 4, 4, 4, 2, 1]
    );
    // `none`, `-` and an empty list are the plain ladder.
    for list in ["none", "-", "", "  "] {
        assert!(DecodeExclusions::parse(list).expect("list").is_empty());
    }
    assert_eq!(
        dense_graph_groups_with(&model, 8, &DecodeExclusions::default()),
        vec![8]
    );
    // The switch is for the exact-width ladder: `padded` still launches the
    // smallest captured width covering the cohort.
    assert_eq!(
        decode_graph_groups_with(&model, 8, DecodeWave::Padded, &eight),
        vec![8]
    );
    assert!(DecodeExclusions::parse("0").is_err());
    assert!(DecodeExclusions::parse("eight").is_err());
}
