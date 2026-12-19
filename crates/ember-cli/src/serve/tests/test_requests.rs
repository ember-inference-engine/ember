//! The request-level test switches behind `--allow-test-requests`
//! (`serve/test_requests.rs`, docs/49).
use super::*;
use crate::mtp_serve::SpecSampler;

#[test]
fn packed_mask_default_admits_auto_native_tools_and_refuses_unmasked_dense_controls() {
    use crate::packed_mask_contract::Layout;

    let path = "/v1/chat/completions";
    let mut request = native_tool_request(true, "auto");
    request["prompt"] = serde_json::json!([1]);
    request["max_tokens"] = serde_json::json!(8);
    request["stream"] = serde_json::json!(true);
    let body = serde_json::to_vec(&request).unwrap();
    for supported in [false, true] {
        let mut serving = replay_serving(false, &[], false);
        serving.chat = super::native::recorded_native_frontend();
        serving.mtp = true;
        serving.mtp_catalog = Some(mtp_seam_catalog().with_sampler(SpecSampler::GatheredLogits));
        let layout = supported.then_some(Layout {
            batch: 1,
            depth: 7,
            width: 8,
            words: serving.tokenizer.id_bound().div_ceil(32),
            drafts_va: 1024,
            mask_va: 2048,
        });
        if supported {
            // Implicit loss of split execution must refuse an attested packed-mask ABI.
            assert!(packed_masks_for_boot(layout, false, &serving.tokenizer).is_err());
        }
        serving.packed_masks = packed_masks_for_boot(layout, true, &serving.tokenizer).unwrap();
        let (conn, _client) = pair();
        let admitted = serving
            .admit_one_attempt(
                conn.stream,
                "POST",
                path,
                &body,
                "",
                0,
                &mut [],
                RefusalReply::Deferred,
                true,
                false,
                None,
            )
            .unwrap();
        let AdmissionAttempt::Lane(lane) = admitted else {
            panic!("a native auto tool request must admit");
        };
        assert!(lane.native.is_some());
        assert_eq!(lane.needs_packed_mask(), supported);
        assert_eq!(
            serving.requires_spec_checkpoint(64, false, lane.needs_packed_mask()),
            supported
        );

        // An explicit dense-only control cannot silently remove the mask.
        serving.allow_test_requests = true;
        let mut dense = request.clone();
        dense["ember_test"] = serde_json::json!({"mtp": false});
        let input = chat_input(&serving, &serving.tokenizer, &dense, path);
        if supported {
            let error = input.err().expect("the requested sampler is incompatible");
            assert!(error.is::<SamplingRefusal>(), "{error:#}");
        } else {
            assert!(input.unwrap().native.is_some());
        }
    }
}

#[test]
fn packed_mask_reader_misses_a_dense_checkpoint_outside_the_speculation_cohort() {
    let mut serving = pooled_hit_serving(16, 8);
    serving.mtp = true;
    serving.mtp_costs.cohort_mask_limit = 4;
    declare_restore_graph(&mut serving);
    let _lease = store_pooled_entry(&mut serving, (0..64).collect(), 1, 64, 8, StateArm::Dense);
    let continuation: Vec<_> = (0..96).collect();
    let admission = serving
        .prefix_admit_with_cohort_arm(
            PrefixRoute::ChatCompletions,
            &[],
            0,
            &continuation,
            8,
            false,
            false,
            &[],
            false,
            PrefixOwnership::Single,
            0,
            true,
            serving.requires_spec_checkpoint(64, false, true),
        )
        .expect("a wrong-arm hit must become a normal full prefill");
    assert_eq!(admission.resume.prefix_len, 0);
    assert_ne!(admission.checkpoint_arm, Some(StateArm::Dense));
}

/// A replay serving that opted into the request-level test switches.
fn allowed_serving(tokens: &[u32]) -> Serving {
    let mut serving = replay_serving(false, tokens, false);
    serving.allow_test_requests = true;
    serving
}

fn chat_body() -> serde_json::Value {
    serde_json::json!({
        "messages": [{"role": "user", "content": "a".repeat(64)}],
        "temperature": 0.7,
        "top_k": 5,
        "max_tokens": 4,
    })
}

/// A replay boot whose measured one-lane arm is speculative, with both caches
/// on and a restore rung declared: the shape a request-level cache bypass must
/// turn into the both-caches-off ladder.
fn speculative_mtp_serving(tokens: &[u32]) -> Serving {
    let mut serving = allowed_serving(tokens);
    serving.mtp = true;
    // The boot-flag reference is a default boot: no legacy split outside the
    // cache boundary this test varies.
    serving.prefill_split = 0;
    let catalog = mtp_seam_catalog();
    serving.mtp_policy = mtp_seam_policy(&catalog);
    serving.mtp_catalog = Some(catalog);
    serving.mtp_costs.cohort_mask_limit = 1;
    serving.page_tokens = 16;
    serving.prefix_cache = true;
    serving.session_cache = true;
    serving.prefix_boot = Some(test_boot(0x11, 16));
    serving.slot_lo = 1;
    serving.slot_hi = 8;
    serving.next_slot = 1;
    serving.snapshot_row_lo = 1;
    serving.backed = Some(BackedPages {
        pages: 256,
        page_bytes: 1024,
    });
    declare_restore_graph(&mut serving);
    serving
        .contracts
        .model
        .graphs
        .push(ember_core::GraphContract {
            pending_token: None,
            name: "snapshot1".to_string(),
            kind: crate::contract_stage::kind::SNAPSHOT,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            inputs: Vec::new(),
        });
    serving
        .contracts
        .model
        .graphs
        .push(ember_core::GraphContract {
            pending_token: None,
            name: "speculative1x1".to_string(),
            kind: crate::contract_stage::kind::SPECULATIVE,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            inputs: Vec::new(),
        });
    serving
        .scripted
        .as_mut()
        .expect("scripted run")
        .stage_prefill = true;
    serving
}

#[test]
fn a_flagless_boot_refuses_the_whole_test_object() {
    let body = serde_json::json!({
        "messages": [{"role": "user", "content": "hi"}],
        "ember_test": {"greedy": false},
    });
    let refused = request_control_errors_for(&body, false, false, false);
    assert_eq!(refused.len(), 1, "{refused:?}");
    assert!(
        refused[0].contains("--allow-test-requests"),
        "the refusal names the boot gate: {refused:?}"
    );
    // The namespace is gated, not one value: a neutral field is not a way to
    // learn the boot mode.
    assert!(
        request_control_errors_for(&body, false, true, false).is_empty(),
        "the same object is accepted on an opted-in boot"
    );
}

#[test]
fn the_test_object_names_an_unknown_or_untyped_field() {
    let ok = TestControls::parse(
        &serde_json::json!({
            "ember_test": {"session_cache": false, "mtp": true, "greedy": true},
        }),
        true,
    )
    .expect("a valid object parses");
    assert!(ok.bypasses_cache());
    assert!(!ok.forces_dense(), "mtp: true is the boot's default");
    assert!(ok.forces_greedy());

    let untyped = TestControls::parse(
        &serde_json::json!({"ember_test": {"session_cache": "no"}}),
        true,
    )
    .expect_err("a string is not a boolean");
    assert_eq!(untyped, "ember_test.session_cache must be a boolean");

    let unknown = TestControls::parse(&serde_json::json!({"ember_test": {"contract": true}}), true)
        .expect_err("an unknown switch is refused");
    assert!(
        unknown.contains("session_cache, mtp and greedy"),
        "the refusal lists the switches: {unknown}"
    );

    let not_object = TestControls::parse(&serde_json::json!({"ember_test": false}), true)
        .expect_err("the field is an object");
    assert!(not_object.contains("must be an object"), "{not_object}");

    assert_eq!(
        TestControls::parse(&serde_json::json!({"ember_test": null}), true),
        Ok(TestControls::default()),
        "null is an absent control"
    );
}

#[test]
fn a_test_request_stages_the_greedy_triple() {
    let serving = allowed_serving(&[1]);
    let (tokenizer, _) = replay_tokenizer();
    let plain = chat_input(&serving, &tokenizer, &chat_body(), "/v1/chat/completions")
        .expect("the replay package renders");
    assert_ne!(
        plain.sampling.top_k, 1,
        "an ordinary request keeps the resolved sampler"
    );

    let mut greedy_body = chat_body();
    greedy_body["ember_test"] = serde_json::json!({"greedy": true});
    let greedy = chat_input(&serving, &tokenizer, &greedy_body, "/v1/chat/completions")
        .expect("the test object is accepted on an opted-in boot");
    assert_eq!(greedy.sampling.top_k, 1);
    assert_eq!(greedy.sampling.top_p, 1.0);
    assert_eq!(greedy.sampling.min_p, 0.0);

    // The boot switch and the request switch stage the same sampler.
    let mut boot_greedy = allowed_serving(&[1]);
    boot_greedy.greedy = true;
    let from_boot = chat_input(
        &boot_greedy,
        &tokenizer,
        &chat_body(),
        "/v1/chat/completions",
    )
    .expect("the boot renders");
    assert_eq!(from_boot.sampling, greedy.sampling);
}

/// The bypass is a miss in both directions: the resident entry is not read
/// (the request prefills its whole prompt) and the completed prefill is not
/// stored (the entry that was there is byte-for-byte the same afterwards).
#[test]
fn a_cache_bypass_neither_reads_nor_writes_the_session_cache() {
    let page = 16usize;
    let mut serving = allowed_serving(&[7, 8]);
    serving.page_tokens = page;
    serving.prefix_cache = true;
    serving.session_cache = true;
    serving.prefix_boot = Some(test_boot(0x11, page as u32));
    serving.slot_lo = 1;
    serving.slot_hi = 8;
    serving.next_slot = 1;
    serving.snapshot_row_lo = 1;
    serving.backed = Some(BackedPages {
        pages: 256,
        page_bytes: 1024,
    });
    serving
        .scripted
        .as_mut()
        .expect("scripted run")
        .cache_boundary = page;

    let reply = run_handle_request(&mut serving, "/v1/chat/completions", chat_body());
    assert!(reply.starts_with("HTTP/1.1 200"), "{reply:?}");
    assert_eq!(
        serving.cached.len(),
        1,
        "the first turn stores its boundary"
    );
    let (slot, span) = (serving.cached[0].slot, serving.cached[0].key.span());
    assert_eq!(
        serving.metrics.session_store_suppressed.get("test_bypass"),
        None
    );

    // The same prompt with the bypass: it must not restore the entry it just
    // stored, and its completed prefill must not replace or extend it.
    let mut bypass = chat_body();
    bypass["ember_test"] = serde_json::json!({"session_cache": false});
    let reply = run_handle_request(&mut serving, "/v1/chat/completions", bypass);
    assert!(reply.starts_with("HTTP/1.1 200"), "{reply:?}");
    let body = response_body(&reply);
    assert_eq!(
        body["usage"]["prompt_tokens_details"]["cached_tokens"], 0,
        "a bypass request reads no prefix: {body}"
    );
    assert_eq!(
        serving.metrics.request_cached_tokens.count, 2,
        "the second sample is a zero-cached request"
    );
    assert_eq!(
        serving.metrics.session_admission_hits, 0,
        "the bypass never reaches the hit path"
    );
    assert_eq!(serving.cached.len(), 1, "the bypass leaves no second entry");
    assert_eq!(
        (serving.cached[0].slot, serving.cached[0].key.span()),
        (slot, span),
        "the resident entry is unchanged"
    );
    assert_eq!(
        serving.metrics.session_store_suppressed.get("test_bypass"),
        Some(&1),
        "the suppressed store is named"
    );
    assert!(
        serving.reserved_snapshots.is_empty(),
        "the bypass request still returns its snapshot row"
    );

    // A plain request afterwards still restores the entry, so the bypass did
    // not poison it.
    let reply = run_handle_request(&mut serving, "/v1/chat/completions", chat_body());
    assert!(reply.starts_with("HTTP/1.1 200"), "{reply:?}");
    assert_eq!(
        serving.metrics.session_admission_hits, 1,
        "the entry is still restorable"
    );
}

/// The gate's E' arm asks one boot for the contract rows the boot-flag mode
/// produced on three boots. On the stub the rows are the staged ladder and the
/// sampler they are computed with, so this compares exactly those against a
/// `--no-mtp --greedy --session-cache off` boot.
#[test]
fn contract_rows_from_request_switches_match_the_boot_flag_mode() {
    // Boot-flag mode: the three flags are the boot's, the request carries
    // nothing.
    let mut boot_flags = replay_serving(false, &[4, 5], false);
    boot_flags.greedy = true;
    boot_flags.mtp = false;
    boot_flags.session_cache = false;
    boot_flags.prefix_cache = false;
    boot_flags
        .scripted
        .as_mut()
        .expect("scripted")
        .stage_prefill = true;

    // Request mode: one speculative, session-cache boot. The request alone
    // turns all three off.
    let mut request_mode = allowed_serving(&[4, 5]);
    request_mode.greedy = false;
    request_mode.mtp = true;
    let catalog = mtp_seam_catalog();
    request_mode.mtp_policy = mtp_seam_policy(&catalog);
    request_mode.mtp_catalog = Some(catalog);
    request_mode.mtp_costs.cohort_mask_limit = 1;
    request_mode.page_tokens = 16;
    request_mode.prefix_cache = true;
    request_mode.session_cache = true;
    request_mode.prefix_boot = Some(test_boot(0x11, 16));
    request_mode.slot_lo = 1;
    request_mode.slot_hi = 8;
    request_mode.next_slot = 1;
    request_mode.snapshot_row_lo = 1;
    request_mode.backed = Some(BackedPages {
        pages: 256,
        page_bytes: 1024,
    });
    request_mode
        .scripted
        .as_mut()
        .expect("scripted")
        .stage_prefill = true;

    // The control: without the request field this boot's measured arm is the
    // speculative one the request switches off.
    let (arm, _) = request_mode.arm_for(1).expect("the fixture has a catalog");
    assert_eq!(
        arm,
        crate::mtp_serve::SpecArm::Speculative,
        "the fixture's boot arm must be the one the request switches off"
    );

    let mut body = chat_body();
    body["ember_test"] = serde_json::json!({
        "session_cache": false,
        "mtp": false,
        "greedy": true,
    });
    let reply = run_handle_request(&mut request_mode, "/v1/chat/completions", body.clone());
    assert!(reply.starts_with("HTTP/1.1 200"), "{reply:?}");
    body.as_object_mut().expect("object").remove("ember_test");
    let control = run_handle_request(&mut boot_flags, "/v1/chat/completions", body);
    assert!(control.starts_with("HTTP/1.1 200"), "{control:?}");

    let request_graphs = request_mode
        .scripted
        .as_ref()
        .expect("scripted")
        .prefill_graphs
        .clone();
    let boot_graphs = boot_flags
        .scripted
        .as_ref()
        .expect("scripted")
        .prefill_graphs
        .clone();
    assert!(!request_graphs.is_empty(), "the request staged a ladder");
    assert_eq!(
        request_graphs, boot_graphs,
        "the request-level switches plan the boot-flag mode's ladder"
    );
    assert_eq!(
        response_body(&reply)["choices"][0]["message"]["content"],
        response_body(&control)["choices"][0]["message"]["content"],
        "both modes publish the same answer"
    );
    assert_eq!(
        request_mode.metrics.session_admission_hits, 0,
        "the cacheless ladder restores nothing"
    );
    assert!(
        request_mode.cached.is_empty(),
        "the cacheless request stores nothing"
    );
}

/// A `session_cache: false` request alone must stage the speculative MTP
/// prefill ladder an `--mtp` boot with both caches off plans: the same graph
/// names and the same token windows. Before the request owned the boundary,
/// the speculative prefill staged a store-boundary snapshot and a split rung
/// the boot-flag boot omits, and the finalizer then suppressed the store.
#[test]
fn a_cache_bypass_plans_the_cacheless_mtp_ladder() {
    let mut request = speculative_mtp_serving(&[4, 5]);
    // The boot-flag reference is the same package and measured arm with both
    // caches off. `--prefill-split` stays 0 (the serve default) on both.
    let mut boot_flags = speculative_mtp_serving(&[4, 5]);
    boot_flags.prefix_cache = false;
    boot_flags.session_cache = false;
    boot_flags.prefix_boot = None;

    let ids: Vec<u32> = (0..96).collect();
    let (tokenizer, _) = replay_tokenizer();
    let mut body = chat_body();
    body["ember_test"] = serde_json::json!({"session_cache": false});
    let bypass = chat_input(&request, &tokenizer, &body, "/v1/chat/completions")
        .expect("the request switch parses")
        .test;
    assert!(bypass.bypasses_cache());
    assert!(!bypass.forces_dense(), "the measured arm stays speculative");
    assert_eq!(
        request.arm_for(1).map(|(arm, _)| arm),
        Some(crate::mtp_serve::SpecArm::Speculative),
        "the fixture's measured arm is the speculative one"
    );
    assert_eq!(
        boot_flags.arm_for(1).map(|(arm, _)| arm),
        Some(crate::mtp_serve::SpecArm::Speculative),
        "the boot-flag boot takes the same arm"
    );

    let admit = |serving: &mut Serving, test| {
        serving
            .prefix_admit_single(
                PrefixRoute::ChatCompletions,
                &ids,
                8,
                false,
                false,
                &[],
                false,
                false,
                false,
                PrefixOwnership::Single,
                true,
                test,
                &ember_core::stage::Sampling::default(),
            )
            .expect("the fresh request admits")
            .resume
    };
    let request_resume = admit(&mut request, bypass);
    let boot_resume = admit(&mut boot_flags, TestControls::default());
    assert_eq!(
        (request_resume.prefix_len, boot_resume.prefix_len),
        (0, 0),
        "neither request restores a prefix"
    );

    let window = |resume: &crate::contract_stage::Resume| {
        crate::contract_stage::validated_page_window(
            16,
            ids.len(),
            8,
            resume.page_base,
            Some(256),
            &[],
        )
        .expect("the request's page window validates")
    };
    let request_window = window(&request_resume);
    let boot_window = window(&boot_resume);
    let stage = |serving: &mut Serving, resume, page_window: &[i32], store_boundary| {
        crate::contract_stage::with_prefill_chunk_cap(Some(128), || {
            serving.stage_mtp_lane(
                &ids,
                8,
                resume,
                page_window,
                0,
                1,
                1,
                &ember_core::stage::Sampling::default(),
                EosPolicy::default(),
                false,
                store_boundary,
                0,
            )
        })
        .expect("the MTP publisher ladder stages")
    };
    let plan = |state: &crate::serve::MtpPrefillState| {
        state
            .reports
            .iter()
            .map(|report| (report.graph.clone(), report.prompt_start, report.prompt_end))
            .collect::<Vec<_>>()
    };

    // The production expression `run_mtp` uses (`mtp.rs:1368`): the request
    // controls decide the boundary, not the boot's caches.
    let request_boundary = request.mtp_request_store_boundary(
        ids.len(),
        64,
        request_resume.prefix_len,
        bypass.bypasses_cache(),
        request.prefix_exact(false),
    );
    let boot_boundary = boot_flags.mtp_store_boundary(
        ids.len(),
        0,
        boot_resume.prefix_len,
        boot_flags.prefix_exact(false),
    );
    assert_eq!(
        boot_boundary, 0,
        "a boot with both caches off plans no checkpoint"
    );
    assert_eq!(
        request_boundary, boot_boundary,
        "the bypass plans no store boundary"
    );

    let requested = stage(
        &mut request,
        request_resume,
        &request_window,
        request_boundary,
    );
    let booted = stage(&mut boot_flags, boot_resume, &boot_window, boot_boundary);
    assert_eq!(
        plan(&requested),
        plan(&booted),
        "the bypass stages the boot-flag boot's launch list and windows"
    );
    assert!(
        plan(&requested)
            .iter()
            .all(|(name, _, _)| !name.starts_with("snapshot")),
        "the cacheless ladder leaves no checkpoint: {:?}",
        plan(&requested)
    );
    assert_eq!(requested.last_prefill, booted.last_prefill);

    // The 942 shape: the boot boundary would split at 64 and keep a snapshot.
    let old_boundary = request.mtp_store_boundary(ids.len(), 64, 0, request.prefix_exact(false));
    assert_eq!(
        old_boundary, 64,
        "the boot's session cache names a checkpoint"
    );
    let old = stage(&mut request, request_resume, &request_window, old_boundary);
    assert_ne!(
        plan(&requested),
        plan(&old),
        "the boot boundary is not the cacheless ladder"
    );
    assert!(
        old.reports
            .iter()
            .any(|report| report.graph.starts_with("snapshot")),
        "the old shape stages a checkpoint: {:?}",
        old.reports
            .iter()
            .map(|report| &report.graph)
            .collect::<Vec<_>>()
    );
}

/// `/v1/completions` answers through a canonical chat body. The object must
/// reach the one gate on that route too, not be dropped by the adapter.
#[test]
fn a_completions_request_carries_the_test_object_to_the_one_gate() {
    let mut serving = replay_serving(false, &[1], false);
    let body = serde_json::json!({
        "prompt": "hi",
        "max_tokens": 2,
        "ember_test": {"greedy": true},
    });
    let reply = run_handle_request(&mut serving, "/v1/completions", body.clone());
    assert!(reply.starts_with("HTTP/1.1 400"), "{reply:?}");
    assert!(
        reply.contains("--allow-test-requests"),
        "the canonical route refused by the boot gate: {reply}"
    );
    serving.allow_test_requests = true;
    let reply = run_handle_request(&mut serving, "/v1/completions", body);
    assert!(reply.starts_with("HTTP/1.1 200"), "{reply:?}");
}

/// A generate-nothing group (`max_tokens: 0` over a prompt array) owns the
/// same multi-request contract as the generating group: a cache or dense
/// switch must be refused by name, not accepted and dropped.
#[test]
fn a_zero_budget_completion_group_refuses_the_test_object() {
    let mut serving = allowed_serving(&[1]);
    let body = serde_json::json!({
        "prompt": ["a", "b"],
        "max_tokens": 0,
        "ember_test": {"session_cache": false},
    });
    let reply = run_handle_request(&mut serving, "/v1/completions", body);
    assert!(reply.starts_with("HTTP/1.1 400"), "{reply:?}");
    assert!(
        reply.contains("single-request path"),
        "the group names the single-request contract: {reply}"
    );
}

/// A request without `ember_test` keeps the cohort mask's pre-existing
/// `dense_reader` answer. On an `--mtp` boot whose mask is off (a fixed-width
/// controller, a non-packed catalog, or `--mtp-draft-tokens 0`) a single
/// request must still restore a dense checkpoint it stored; only a request
/// that asks for the dense arm clears the mask term.
#[test]
fn a_plain_single_request_keeps_the_mask_off_dense_reader() {
    let tokens: Vec<u32> = (0..64).collect();
    let continuation: Vec<u32> = (0..96).collect();
    let mut serving = pooled_hit_serving(16, 8);
    serving.mtp = true;
    serving.mtp_costs.cohort_mask_limit = 0;
    declare_restore_graph(&mut serving);
    let _lease = store_pooled_entry(&mut serving, tokens, 1, 64, 8, StateArm::Dense);
    let admission = serving
        .prefix_admit_single(
            PrefixRoute::ChatCompletions,
            &continuation,
            8,
            false,
            false,
            &[],
            false,
            false,
            false,
            PrefixOwnership::Single,
            true,
            TestControls::default(),
            &ember_core::stage::Sampling::default(),
        )
        .expect("the continuation admits");
    assert_eq!(
        admission.resume.prefix_len, 64,
        "a plain request still restores a dense checkpoint when the mask is off"
    );
}

/// A `/v1/messages` lane answers through a canonical chat body that owns only
/// that protocol's controls. The test object must ride it: without the carry a
/// lane would drop the object before the gate (and accept it on a flagless
/// boot) and never defer a cache/dense row to the single path.
#[test]
fn a_messages_lane_carries_the_test_object() {
    let headers = "x-ember-request-stamp: 1.abcdef\nanthropic-version: 2023-06-01\n";
    let body = serde_json::json!({
        "model": "replay-model",
        "max_tokens": 8,
        "messages": [{"role": "user", "content": "hi"}],
        "ember_test": {"session_cache": false},
    });
    let bytes = serde_json::to_vec(&body).expect("request json");

    // Flagless: the lane must refuse through the one gate, not accept it.
    let mut serving = replay_serving(false, &[1], false);
    let (mut conn, client) = pair();
    assert!(
        prepare_batch_lane(&mut serving, &mut conn, headers, &bytes, "/v1/messages").is_none(),
        "the flagless gate refuses the lane"
    );
    drop(conn);
    let refusal = read_reply(client);
    assert!(
        refusal.contains("--allow-test-requests"),
        "the refusal names the boot gate: {refusal}"
    );

    // Opted in: the lane carries the switches, so admission defers it.
    serving.allow_test_requests = true;
    let (mut conn, _client) = pair();
    let lane = prepare_batch_lane(&mut serving, &mut conn, headers, &bytes, "/v1/messages")
        .expect("the row parses as a lane");
    assert!(
        lane.input.test.needs_single_path(),
        "the lane carries the bypass to the deferral"
    );
}

/// `/v1/messages/count_tokens` answers through the same canonical body and
/// boot gate as generation. Without the carry a flagless boot accepted the
/// object and answered 200 instead of the typed refusal.
#[test]
fn a_count_tokens_request_carries_the_test_object() {
    let body = serde_json::json!({
        "model": "replay-model",
        "max_tokens": 8,
        "messages": [{"role": "user", "content": "hi"}],
        "ember_test": {"greedy": true},
    });
    let headers = "anthropic-version: 2023-06-01\r\n";
    let mut serving = replay_serving(false, &[1], false);
    let reply = run_handle_request_with_headers(
        &mut serving,
        "/v1/messages/count_tokens",
        body.clone(),
        headers,
    );
    assert!(reply.starts_with("HTTP/1.1 400"), "{reply:?}");
    assert!(
        reply.contains("--allow-test-requests"),
        "the count route refuses through the boot gate: {reply}"
    );
    serving.allow_test_requests = true;
    let reply =
        run_handle_request_with_headers(&mut serving, "/v1/messages/count_tokens", body, headers);
    assert!(reply.starts_with("HTTP/1.1 200"), "{reply:?}");
}

/// The Ollama routes answer through their own wire parser, whose field
/// allowlist must admit the serving contract's object: a flagless boot then
/// refuses through the one boot gate rather than calling `ember_test` an
/// unknown Ollama field, and an opted-in boot carries it onto the canonical
/// body.
#[test]
fn an_ollama_request_carries_the_test_object_to_the_one_gate() {
    let (_tokenizer, ids) = replay_tokenizer();
    let tokens: Vec<u32> = "hi".chars().map(|ch| ids[&ch]).collect();
    let requests = [
        (
            "/api/generate",
            serde_json::json!({
                "model": "replay-model",
                "prompt": "hi",
                "stream": false,
                "ember_test": {"greedy": true},
            }),
        ),
        (
            "/api/chat",
            serde_json::json!({
                "model": "replay-model",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": false,
                "ember_test": {"greedy": true},
            }),
        ),
    ];
    for (path, body) in requests {
        let mut flagless = replay_serving(false, &tokens, false);
        let reply = run_handle_request(&mut flagless, path, body.clone());
        assert!(reply.starts_with("HTTP/1.1 400"), "{path}: {reply}");
        assert!(
            reply.contains("--allow-test-requests"),
            "{path} must reach the boot gate, not the Ollama field allowlist: {reply}"
        );

        let mut allowed = allowed_serving(&tokens);
        let reply = run_handle_request(&mut allowed, path, body);
        assert!(reply.starts_with("HTTP/1.1 200"), "{path}: {reply}");
    }
}

/// The cache bypass and the dense arm are single-path contract features; a
/// template-replay boot must refuse them rather than silently ignore them.
#[test]
fn a_template_replay_boot_refuses_the_single_path_switches() {
    let mut serving = allowed_serving(&[1]);
    serving.contract = false;
    let (tokenizer, _) = replay_tokenizer();
    let mut body = chat_body();
    body["ember_test"] = serde_json::json!({"session_cache": false});
    let error = match chat_input(&serving, &tokenizer, &body, "/v1/chat/completions") {
        Ok(_) => panic!("the bypass needs contract staging"),
        Err(error) => error,
    };
    assert!(
        format!("{error:#}").contains("--contract"),
        "the refusal names the boot flag: {error:#}"
    );
    // Greedy is a sampler setting and stays available on that path.
    let mut greedy = chat_body();
    greedy["ember_test"] = serde_json::json!({"greedy": true});
    assert!(
        chat_input(&serving, &tokenizer, &greedy, "/v1/chat/completions").is_ok(),
        "the sampler switch does not depend on contract staging"
    );
}

#[test]
fn the_model_card_publishes_the_test_request_gate() {
    let mut serving = replay_serving(false, &[], false);
    assert_eq!(model_card(&serving)["flare"]["test_requests"], false);
    serving.allow_test_requests = true;
    let card = model_card(&serving);
    assert_eq!(card["flare"]["test_requests"], true);
    assert_eq!(
        card["flare"]["test_request_fields"],
        serde_json::json!(["session_cache", "mtp", "greedy"])
    );
}

/// A single request whose sampling the catalog's vocabulary-parallel verifier
/// rejects must take the real dense route before any speculative prefill is
/// staged. The script records exactly the ladders the production
/// `stage_contract_prefill` planned, so this is the dispatch the client sees,
/// not only the eligibility predicate.
#[test]
fn a_filtered_single_request_stages_the_dense_ladder() {
    let mut serving = speculative_mtp_serving(&[4, 5]);
    serving.contracts.model.vocabulary = 1024;
    let catalog = mtp_seam_catalog().with_sampler(SpecSampler::VocabularyUnfiltered);
    serving.mtp_policy = mtp_seam_policy(&catalog);
    serving.mtp_catalog = Some(catalog);
    let mut body = chat_body();
    body["temperature"] = serde_json::json!(0.7);
    body["top_k"] = serde_json::json!(1);
    body["top_p"] = serde_json::json!(1.0);
    body["min_p"] = serde_json::json!(0.0);
    let (tokenizer, _) = replay_tokenizer();
    let input = chat_input(&serving, &tokenizer, &body, "/v1/chat/completions")
        .expect("the filtered request renders");
    assert_eq!(input.sampling.top_k, 1, "the client's words are unchanged");
    assert!(
        !serving.mtp_request_eligible(
            input.images.len(),
            input.logprobs.is_some(),
            input.test,
            &input.sampling,
        ),
        "the request is routed dense before the arm decision"
    );

    let reply = run_handle_request(&mut serving, "/v1/chat/completions", body);
    assert!(reply.starts_with("HTTP/1.1 200"), "{reply:?}");
    let graphs = &serving
        .scripted
        .as_ref()
        .expect("scripted run")
        .prefill_graphs;
    assert!(
        graphs.iter().all(|graph| !graph.starts_with("speculative")),
        "a speculative prefill reached the launch list: {graphs:?}"
    );
    assert!(
        graphs.iter().any(|graph| graph.starts_with("prefill")),
        "the dense prefill sampled the admission token: {graphs:?}"
    );
}

/// A generation-logprob request on a speculative boot is accepted and served
/// by the dense arm: `run_mtp` reads no logprob row, while the dense ladder's
/// launches are the ones this boot's signed producer proof covers.
#[test]
fn a_logprob_single_request_on_an_mtp_boot_stages_the_dense_ladder() {
    let mut serving = speculative_mtp_serving(&[4, 5]);
    serving.logprob_geometry = Some(LogprobGeometry {
        frames: 2,
        lanes: 1,
        positions: 8,
        fields: 42,
        top_k: 20,
        selection_ids: false,
    });
    let mut body = chat_body();
    body["logprobs"] = serde_json::json!(true);
    let (tokenizer, _) = replay_tokenizer();
    let input = chat_input(&serving, &tokenizer, &body, "/v1/chat/completions")
        .expect("an MTP boot accepts the logprob request");
    assert!(
        input.logprobs.is_some(),
        "the request keeps its validated logprob plan"
    );
    assert!(
        serving.mtp_request_eligible(input.images.len(), false, input.test, &input.sampling),
        "without logprobs the same request may speculate"
    );
    assert!(
        !serving.mtp_request_eligible(
            input.images.len(),
            input.logprobs.is_some(),
            input.test,
            &input.sampling,
        ),
        "the logprob request is routed dense before the arm decision"
    );

    let reply = run_handle_request(&mut serving, "/v1/chat/completions", body);
    assert!(reply.starts_with("HTTP/1.1 200"), "{reply:?}");
    let frame = json_body(&reply);
    assert_eq!(
        frame["choices"][0]["logprobs"]["content"]
            .as_array()
            .map(Vec::len),
        Some(2),
        "the dense lane published the logprob rows: {frame}"
    );
    let graphs = &serving
        .scripted
        .as_ref()
        .expect("scripted run")
        .prefill_graphs;
    assert!(
        graphs.iter().all(|graph| !graph.starts_with("speculative")),
        "a speculative prefill reached the launch list: {graphs:?}"
    );
    assert!(
        graphs.iter().any(|graph| graph.starts_with("prefill")),
        "the dense prefill sampled the admission token: {graphs:?}"
    );
}

/// The legacy completions route follows the same rule: the boot's speculative
/// flag is not a logprob refusal, and the request is served on the dense
/// ladder whose launch writes the proven row.
#[test]
fn a_completions_logprob_request_on_an_mtp_boot_stages_the_dense_ladder() {
    let mut serving = speculative_mtp_serving(&[4, 5]);
    serving.logprob_geometry = Some(LogprobGeometry {
        frames: 2,
        lanes: 1,
        positions: 8,
        fields: 42,
        top_k: 20,
        selection_ids: false,
    });
    let reply = run_handle_request(
        &mut serving,
        "/v1/completions",
        serde_json::json!({"prompt": "hello", "max_tokens": 4, "logprobs": 1}),
    );
    assert!(reply.starts_with("HTTP/1.1 200"), "{reply:?}");
    let frame = json_body(&reply);
    assert_eq!(
        frame["choices"][0]["logprobs"]["tokens"]
            .as_array()
            .map(Vec::len),
        Some(2),
        "the dense lane published the logprob rows: {frame}"
    );
    let graphs = &serving
        .scripted
        .as_ref()
        .expect("scripted run")
        .prefill_graphs;
    assert!(
        graphs.iter().all(|graph| !graph.starts_with("speculative")),
        "a speculative prefill reached the launch list: {graphs:?}"
    );
    assert!(
        graphs.iter().any(|graph| graph.starts_with("prefill")),
        "the dense prefill sampled the admission token: {graphs:?}"
    );
}

/// Under the cohort mask a dense-staged checkpoint is a miss for a reader that
/// must prefill a sidecar. A sampling-filtered request is not that reader: it
/// is routed dense, so the dense checkpoint is its own arm and must stay
/// restorable. Before the routing gate passed this fact to admission the mask
/// term discarded the entry as an `arm` miss.
#[test]
fn a_filtered_single_request_restores_a_dense_checkpoint_under_the_mask() {
    let tokens: Vec<u32> = (0..64).collect();
    let continuation: Vec<u32> = (0..96).collect();
    let mut serving = pooled_hit_serving(16, 8);
    serving.mtp = true;
    serving.mtp_costs.cohort_mask_limit = 1;
    serving.contracts.model.vocabulary = 1024;
    let catalog = mtp_seam_catalog().with_sampler(SpecSampler::VocabularyUnfiltered);
    serving.mtp_policy = mtp_seam_policy(&catalog);
    serving.mtp_catalog = Some(catalog);
    declare_restore_graph(&mut serving);
    let _lease = store_pooled_entry(&mut serving, tokens, 1, 64, 8, StateArm::Dense);
    let filtered = ember_core::stage::Sampling {
        temperature: 0.7,
        top_k: 1,
        top_p: 1.0,
        min_p: 0.0,
        ..ember_core::stage::Sampling::default()
    };
    assert!(!serving.mtp_sampling_supported(&filtered));
    let admission = serving
        .prefix_admit_single(
            PrefixRoute::ChatCompletions,
            &continuation,
            8,
            false,
            false,
            &[],
            false,
            false,
            false,
            PrefixOwnership::Single,
            true,
            TestControls::default(),
            &filtered,
        )
        .expect("the continuation admits");
    assert_eq!(
        admission.resume.prefix_len, 64,
        "the dense checkpoint is the forced-dense request's own arm"
    );
    assert_eq!(
        admission.checkpoint_arm,
        Some(StateArm::Dense),
        "the admission names the arm the dense prefill will write"
    );
}

/// A generation-logprob request is routed to the dense ladder before its
/// prefill is staged (`mtp_request_eligible`), so under the cohort mask it is
/// not a sidecar reader: a dense checkpoint it stored itself is its own arm.
/// Before admission knew this routing fact, the mask's sidecar term refused
/// the entry as an `arm` miss and the resumed path was unreachable.
#[test]
fn a_logprob_single_request_restores_a_dense_checkpoint_under_the_mask() {
    let tokens: Vec<u32> = (0..64).collect();
    let continuation: Vec<u32> = (0..96).collect();
    let mut serving = pooled_hit_serving(16, 8);
    serving.mtp = true;
    serving.mtp_costs.cohort_mask_limit = 1;
    serving.contracts.model.vocabulary = 1024;
    let catalog = mtp_seam_catalog().with_sampler(SpecSampler::VocabularyUnfiltered);
    serving.mtp_policy = mtp_seam_policy(&catalog);
    serving.mtp_catalog = Some(catalog);
    declare_restore_graph(&mut serving);
    let _lease = store_pooled_entry(&mut serving, tokens, 1, 64, 8, StateArm::Dense);
    // The unfiltered distribution: the catalog's speculative sampler can run
    // it, so only the logprob fact keeps this request off the sidecar arm.
    let sampling = ember_core::stage::Sampling {
        top_k: -1,
        top_p: 1.0,
        min_p: 0.0,
        ..ember_core::stage::Sampling::default()
    };
    assert!(serving.mtp_sampling_supported(&sampling));
    // An MTP-eligible reader without logprobs keeps the mask's sidecar term,
    // so the dense checkpoint stays the `arm` miss it was before. It runs
    // first: a miss takes no pin on the entry the logprob request reads next.
    let plain = serving
        .prefix_admit_single(
            PrefixRoute::ChatCompletions,
            &continuation,
            8,
            false,
            false,
            &[],
            false,
            false,
            false,
            PrefixOwnership::Single,
            true,
            TestControls::default(),
            &sampling,
        )
        .expect("the plain continuation admits");
    assert_eq!(
        plain.resume.prefix_len, 0,
        "a sidecar reader still refuses the dense checkpoint"
    );

    let admission = serving
        .prefix_admit_single(
            PrefixRoute::ChatCompletions,
            &continuation,
            8,
            false,
            false,
            &[],
            false,
            true,
            false,
            PrefixOwnership::Single,
            true,
            TestControls::default(),
            &sampling,
        )
        .expect("the continuation admits");
    assert_eq!(
        admission.resume.prefix_len, 64,
        "the dense checkpoint is the logprob request's own arm"
    );
    assert_eq!(
        admission.checkpoint_arm,
        Some(StateArm::Dense),
        "the admission names the arm the dense prefill will write"
    );
}

/// `/v1/responses` names its budget `max_output_tokens`; the canonical chat
/// body turns it into `max_tokens`. Both single-path records (contract and
/// template) must read that body, not the original Responses document, which
/// the chat shape readers see as a request with no budget at all.
#[test]
fn a_responses_request_records_its_output_budget_shape() {
    let (_tokenizer, ids) = replay_tokenizer();
    let tokens: Vec<u32> = ["h", "i"]
        .iter()
        .map(|ch| ids[&ch.chars().next().unwrap()])
        .collect();
    for contract in [true, false] {
        for (case, (tool_choice, expected)) in [
            (None, serde_json::Value::Null),
            (Some(serde_json::json!("none")), serde_json::json!("none")),
            (
                Some(serde_json::json!({"type": "none"})),
                serde_json::json!("none"),
            ),
            (
                Some(serde_json::json!({"type": "auto"})),
                serde_json::json!("auto"),
            ),
            (Some(serde_json::Value::Null), serde_json::Value::Null),
        ]
        .into_iter()
        .enumerate()
        {
            let dir = std::env::temp_dir().join(format!(
                "ember-responses-shape-{}-{}-{contract}-{case}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map_or(0, |d| d.as_nanos())
            ));
            std::fs::create_dir_all(&dir).expect("temp dir");
            let path = dir.join("requests.jsonl");
            let mut serving = replay_serving(false, &tokens, false);
            serving.contract = contract;
            serving.metrics.request_log = Some(std::sync::Arc::new(
                crate::dogfood::RequestLog::for_test(
                    &path,
                    crate::dogfood::REQUEST_LOG_ROTATE_BYTES,
                    "cpu-responses",
                )
                .expect("open request log"),
            ));
            let mut body = serde_json::json!({
                "input": [{"role": "user", "content": "hi"}],
                "max_output_tokens": 8,
                "stream": false,
            });
            if let Some(choice) = tool_choice {
                body["tool_choice"] = choice;
            }
            let reply = run_handle_request(&mut serving, "/v1/responses", body);
            assert!(reply.starts_with("HTTP/1.1 200"), "{reply}");
            let text = std::fs::read_to_string(&path).expect("request log");
            let lines: Vec<&str> = text.lines().collect();
            assert_eq!(lines.len(), 1, "one line per finished turn: {text}");
            let value: serde_json::Value = serde_json::from_str(lines[0]).expect("JSON line");
            assert_eq!(value["api"], "openai-responses");
            assert_eq!(
                value["max_tokens"], 8,
                "contract={contract}: the record reads the canonical body's budget: {text}"
            );
            assert_eq!(
                value["tool_choice"], expected,
                "contract={contract}: the record reports the choice the client named: {text}"
            );
            assert_eq!(value["stream"], false);
            assert_eq!(
                serving.metrics.request_max_tokens.count, 1,
                "contract={contract}: the histogram observes the Responses output budget"
            );
            std::fs::remove_dir_all(dir).ok();
        }
    }
}
