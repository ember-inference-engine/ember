use super::*;
use crate::logprobs_claim::SurfaceError;
use crate::mtp_serve::{ArmReason, SpecArm};
use crate::serve::mtp::{CohortKind, CohortPlan, CohortStep};
use crate::serve::speculative_only::{boot_refusal, request_refusal, BootFacts};
fn dense_serving() -> Serving {
    let mut serving = replay_serving(false, &[], false);
    set_dense_test_widths(&mut serving);
    serving.max_tokens = 32_768;
    serving.page_tokens = 128;
    serving.prefill_chunk = 4096;
    // The reference boot leaves `--prefill-split` at its 0 default, so its
    // MTP ladder has one prompt-end checkpoint, not a mid-prompt one.
    serving.prefill_split = 0;
    serving.max_batch = 32;
    serving.decode_wave = DecodeWave::Batched;
    // The reference package exports no `attn_prefill_kernel`; the boot
    // line says so and the selector takes the paged kernel.
    serving.lane_attn_available = false;
    // The admission check reads the graph contracts, not the planner's
    // catalogue. Build both from the same speculative family.
    let model = &mut serving.contracts.model;
    model.version = 4;
    model.cache = ember_core::CacheContract {
        page_tokens: 128,
        regions: 2,
        page_tables: ["page_tables", "draft_page_tables"]
            .into_iter()
            .enumerate()
            .map(|(offset, buffer)| ember_core::PageTableView {
                buffer: buffer.into(),
                page_offset: offset as u64,
            })
            .collect(),
    };
    for named in mtp_seam_catalog().graphs() {
        model.graphs.push(ember_core::GraphContract {
            name: named.name.clone(),
            kind: crate::contract_stage::kind::SPECULATIVE,
            state_rows_per_request: named.state_rows_per_request,
            draft_cursor_lag: named.draft_cursor_lag,
            pending_token: None,
            inputs: crate::mtp_serve::REQUIRED_INPUTS
                .iter()
                .map(|input| ember_core::ContractInput {
                    name: input.buffer.into(),
                    source: input.source,
                    indexing: input.indexing,
                    value_offset: 0,
                    padding: input.padding,
                    tensor: None,
                })
                .collect(),
        });
    }
    let catalog = match crate::mtp_serve::SpeculativeCatalog::classify(model) {
        crate::mtp_serve::PackageEligibility::Eligible(catalog) => catalog,
        other => panic!("the synthetic speculative family must be eligible: {other:?}"),
    };
    serving.mtp = true;
    serving.mtp_policy = mtp_seam_policy(&catalog);
    serving.mtp_catalog = Some(catalog);
    serving
}

/// The reference serving with every dense decode graph removed, decided the
/// way the boot decides it: from the graph contracts.
fn no_dense_serving() -> Serving {
    let mut serving = dense_serving();
    assert!(
        crate::serve::decode_graph_for(&serving.contracts.model, 1).is_some(),
        "the reference fixture declares dense decode graphs"
    );
    serving.contracts.model.graphs.retain(|graph| {
        graph
            .name
            .strip_prefix("decode")
            .is_none_or(|width: &str| width.parse::<usize>().is_err())
    });
    serving.dense_decode = crate::serve::decode_graph_for(&serving.contracts.model, 1).is_some();
    assert!(
        !serving.dense_decode,
        "the stripped package has no dense decode graph"
    );
    assert!(serving.speculative_only());
    serving
}

fn sidecar_lanes(count: usize) -> Vec<Live> {
    (0..count)
        .map(|slot| {
            let (mut lane, _, _) = mtp_advanced_live(41, 7, 512, &[]);
            lane.slot = slot as i64;
            lane
        })
        .collect()
}

/// Every group of the cover is a width-one round, and together they hold the
/// sidecar lanes exactly once, in wave order.
fn assert_width_one_cover(plan: &CohortPlan, lanes: usize) {
    assert!(!plan.priced, "the cover is never a priced wide dispatch");
    assert_eq!(plan.lanes.len(), lanes);
    let mut covered = Vec::new();
    for group in &plan.groups {
        assert_eq!(group.kind, CohortKind::WidthOne, "no dense group: {plan:?}");
        let spec = group.spec.as_ref().expect("a width-one round");
        assert_eq!(spec.named.graph.width, 1, "{}", spec.named.name);
        assert!(spec.named.graph.batch >= group.lanes.len());
        assert_eq!(spec.lengths, vec![Some(1); group.lanes.len()]);
        covered.extend(group.lanes.iter().copied());
    }
    assert_eq!(covered, (0..lanes).collect::<Vec<_>>());
}

/// A lone lane is a dense step on a dense package; here it is one width-one
/// round.
#[test]
fn a_lone_lane_steps_at_width_one() {
    let serving = no_dense_serving();
    let live = sidecar_lanes(1);
    assert_eq!(serving.cohort_step(&live), CohortStep::Dense);
    let (plan, stranded) = serving.width_one_cover_plan(&live).expect("x1 cover");
    assert!(stranded.is_empty());
    assert_width_one_cover(&plan, 1);
}

/// More lanes than the cohort mask holds is dense on a dense package.
#[test]
fn more_lanes_than_the_mask_limit_step_at_width_one() {
    let mut serving = no_dense_serving();
    serving.mtp_policy.adaptive = true;
    serving.mtp_costs.cohort_mask_limit = 4;
    let live = sidecar_lanes(9);
    assert_eq!(serving.cohort_step(&live), CohortStep::Dense);
    let (plan, stranded) = serving.width_one_cover_plan(&live).expect("x1 cover");
    assert!(stranded.is_empty());
    assert_width_one_cover(&plan, 9);
}

/// A lane pinned to the width-one graph (a grammar, a suppressed retry) keeps
/// its sidecar and its one-token round, and the round names why. A tool-call
/// turn's host stop is not such a pin: it rides the wide round at one row
/// (`a_host_stop_lane_rides_the_wide_round_at_one_row`), so a stop-only wave
/// that reaches the cover names the boundary, not the lane.
#[test]
fn a_pinned_tool_call_lane_steps_at_width_one() {
    let mut serving = no_dense_serving();
    serving.mtp_costs.cohort_mask_limit = 32;
    let mut live = sidecar_lanes(3);
    live[1].mtp.as_mut().unwrap().host_stop = true;
    assert_eq!(serving.wave_cover_reason(&live), "below_floor");
    live[1].mtp.as_mut().unwrap().force_width_one = true;
    assert_eq!(serving.wave_cover_reason(&live), "graph_pin");
    let (plan, stranded) = serving.width_one_cover_plan(&live).expect("x1 cover");
    assert!(stranded.is_empty());
    assert_width_one_cover(&plan, 3);
}

#[test]
fn the_cover_names_why_the_wave_was_not_planned_wide() {
    use crate::serve::mtp::width_one_cover::cover_reason;
    let live = sidecar_lanes(8);
    assert_eq!(cover_reason(&live[..1], 32, 5), "lone");
    assert_eq!(cover_reason(&live[..4], 32, 5), "below_floor");
    assert_eq!(cover_reason(&live, 4, 5), "over_mask");
    assert_eq!(cover_reason(&live, 32, 5), "unplanned");
    let mut mixed = sidecar_lanes(8);
    mixed[3].mtp.as_mut().unwrap().force_width_one = true;
    assert_eq!(cover_reason(&mixed, 4, 5), "graph_pin");
    mixed[5].mtp = None;
    assert_eq!(cover_reason(&mixed, 4, 5), "no_sidecar");
}

#[test]
fn an_image_request_is_speculative_without_dense_graphs() {
    let sampling = ember_core::stage::Sampling::default();
    let test = Default::default();
    assert!(no_dense_serving().mtp_request_eligible(1, false, test, &sampling));
    assert!(!dense_serving().mtp_request_eligible(1, false, test, &sampling));
}

/// The production handler serves the smoke's image request on a speculative
/// boot: 200 with content, the image reached generation, and the prefill ran
/// the media ladder (`init`, the vision rungs, then prefill) with no snapshot
/// and no dense decode.
#[test]
fn the_image_smoke_request_is_served_speculatively() {
    use base64::Engine as _;
    let (_tokenizer, ids) = replay_tokenizer();
    let tokens = ["h", "i"]
        .iter()
        .map(|ch| ids[&ch.chars().next().unwrap()])
        .collect::<Vec<_>>();
    let mut serving = replay_dsv41_serving(&tokens, false);
    let catalog = mtp_seam_catalog();
    serving.mtp = true;
    serving.mtp_policy = mtp_seam_policy(&catalog);
    serving.mtp_catalog = Some(catalog);
    serving.contracts.model.graphs.retain(|graph| {
        graph
            .name
            .strip_prefix("decode")
            .is_none_or(|width: &str| width.parse::<usize>().is_err())
    });
    serving.dense_decode = false;
    assert!(serving.speculative_only());
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures/api/quad64.png");
    let image = base64::engine::general_purpose::STANDARD.encode(std::fs::read(path).unwrap());
    let reply = run_handle_request(
        &mut serving,
        "/v1/chat/completions",
        serde_json::json!({
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "What color is the disc?"},
                {"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{image}")}}
            ]}],
            "max_tokens": 8
        }),
    );
    assert!(reply.starts_with("HTTP/1.1 200"), "{reply}");
    let body = response_body(&reply);
    let script = serving.scripted.as_ref().expect("scripted run");
    assert_eq!(script.seen_images, 1, "the image reached generation");
    let graphs = &script.prefill_graphs;
    assert!(
        graphs.iter().any(|graph| graph.starts_with("vision")),
        "the media ladder runs the vision tower: {graphs:?}"
    );
    assert!(
        graphs
            .last()
            .is_some_and(|graph| crate::prefill_policy::prefill_rung_tail(graph).is_some()),
        "the ladder ends on the sampling prefill: {graphs:?}"
    );
    assert!(
        graphs
            .iter()
            .all(|graph| !graph.starts_with("decode") && !graph.starts_with("snapshot")),
        "no dense decode and no prefix snapshot: {graphs:?}"
    );
    assert_eq!(body["usage"]["prompt_tokens_details"]["image_tokens"], 4);
    assert!(body["choices"][0]["message"]["content"].is_string());
}

/// A request refusal raised after admission is the client's 400, not the
/// generic 500 the smoke's image request received.
#[test]
fn a_late_request_refusal_is_a_typed_400() {
    let error = anyhow::Error::new(crate::serve::SamplingRefusal::new(
        crate::serve::speculative_only::SINGLE_PATH_REFUSAL.to_string(),
    ));
    let (status, body) =
        crate::serve::error_response_for(crate::serve::WireProtocol::Chat, &error, false);
    assert_eq!(status, "400 Bad Request");
    let body: serde_json::Value = serde_json::from_str(&body).expect("JSON");
    assert_eq!(body["error"]["code"], "invalid_request", "{body}");
}

/// The first step after a join: the joiner's prefill was not the one the
/// carried plan priced, which on a dense package (or a world with no plan)
/// takes the dense arm. Here every arm decision is speculative, and the joined
/// wave's deterministic cover has no dense group.
#[test]
fn the_first_step_after_a_join_is_speculative() {
    let mut serving = no_dense_serving();
    for (world, cohort, slot) in [(false, 1, 0), (false, 3, 2), (true, 1, 0), (true, 4, 3)] {
        serving.world = world;
        assert_eq!(
            serving.mtp_speculation_arm(cohort, slot),
            (SpecArm::Speculative, ArmReason::SpeculativeOnly),
            "world={world} cohort={cohort}"
        );
    }
    serving.world = false;
    let mut live = sidecar_lanes(4);
    live[3].steps = 0;
    live[3].generated = 0;
    let plan = serving.deterministic_cohort_plan(&live);
    assert_width_one_cover(&plan, 4);
    let (plan, _) = serving.width_one_cover_plan(&live).expect("x1 cover");
    assert!(
        plan.matches(&live),
        "the cover names the joined wave's rows"
    );
}

/// A lane with no sidecar cannot be stepped: it finishes with a typed failure
/// before any launch, and the cover names only the lanes that can run.
#[test]
fn a_lane_without_a_sidecar_finishes_typed() {
    let mut serving = no_dense_serving();
    let mut live = sidecar_lanes(3);
    live[1].mtp = None;
    assert_eq!(serving.cohort_step(&live), CohortStep::Dense);
    let (plan, stranded) = serving.width_one_cover_plan(&live).expect("x1 cover");
    assert_eq!(stranded, vec![1]);
    assert_width_one_cover(&plan, 2);
    assert_eq!(
        plan.lanes.iter().map(|lane| lane.slot).collect::<Vec<_>>(),
        vec![0, 2]
    );

    // A wave of such lanes never reaches a device launch.
    let mut stranded_only = sidecar_lanes(2);
    for lane in &mut stranded_only {
        lane.mtp = None;
    }
    let done = serving
        .decode_dense_wave(&mut stranded_only, 0, false)
        .expect("stranded lanes finish, they do not abort the wave");
    assert!(stranded_only.is_empty());
    assert_eq!(done.len(), 2);
    for lane in &done {
        assert!(lane.done && lane.stopped);
        let failure = lane.failure.as_ref().expect("typed failure");
        assert!(
            failure.to_string().contains("no dense decode graphs"),
            "{failure:#}"
        );
    }
}

#[test]
fn a_failed_width_one_cover_keeps_every_client_and_lease_for_wave_abort() {
    let mut serving = no_dense_serving();
    let mut live = sidecar_lanes(4);
    let pool = PagePool::new(4);
    let mut clients = Vec::new();
    for lane in &mut live {
        let lease = pool.lease(1).unwrap();
        lane.pages = lease.pages().iter().map(|&page| page as i32).collect();
        lane.pool_lease = Some(lease);
        let (conn, client) = pair();
        lane.sink = LaneSink::new(conn).at_slot(lane.slot);
        lane.streaming = true;
        lane.sink.begin_sse().unwrap();
        clients.push(client);
    }
    serving.kv_pool = Some(pool);
    live[1].mtp = None;
    live[3].mtp = None;
    // The cover requests one row, but this peer is already at its context
    // limit. The real executor refuses the plan before any CUDA work.
    let peer = live[2].mtp.as_mut().unwrap();
    peer.limits.context_tokens = peer.lane.consumed;
    let error = serving
        .decode_dense_wave(&mut live, 0, false)
        .err()
        .expect("the peer has no room for the covered row");
    assert!(error.to_string().contains("no longer matches"), "{error:#}");
    let free_before_abort = serving.kv_pool.as_ref().unwrap().free_pages();
    serving.abandon_wave_and_clear(&mut live, [], Vec::new(), &error, false, true);
    drop(live);
    let terminals: Vec<_> = clients
        .into_iter()
        .map(|client| {
            let reply = read_reply(client);
            assert!(!reply.contains("[DONE]"), "{reply}");
            reply.matches("data: {\"error\"").count()
        })
        .collect();
    assert_eq!((free_before_abort, terminals), (0, vec![1; 4]));
    assert_eq!(serving.kv_pool.as_ref().unwrap().free_pages(), 4);
}

/// A package with dense graphs keeps its dense group for a lane with no
/// sidecar and its dense arm in an unplanned world.
#[test]
fn a_dense_package_keeps_its_dense_step() {
    let mut serving = dense_serving();
    assert!(serving.dense_decode && !serving.speculative_only());
    let mut live = sidecar_lanes(3);
    live[1].mtp = None;
    let plan = serving.deterministic_cohort_plan(&live);
    assert!(plan
        .groups
        .iter()
        .any(|group| group.kind == CohortKind::Dense));
    serving.world = true;
    assert_eq!(
        serving.mtp_speculation_arm(1, 0),
        (SpecArm::Dense, ArmReason::WorldUnplanned)
    );
}

/// The structured-output, `n > 1` and `forced_tokens` refusals read
/// [`Speculation`]: `Only` on this package names the package's missing dense
/// graphs; `On` on a dense package names the speculative serving path. Neither
/// advises a retired flag.
#[test]
fn speculative_boot_refusals_do_not_advise_a_retired_flag() {
    let serving = no_dense_serving();
    assert_eq!(serving.speculation(true), Speculation::Only);
    let dense = dense_serving();
    assert_eq!(dense.speculation(true), Speculation::On);
    assert_eq!(dense.speculation(false), Speculation::Off);

    let grammar = grammar_request_refusal(true, true, serving.speculation(serving.mtp))
        .expect("structured output is refused");
    let Some(CompletionGroupRefusal::Protocol(group)) =
        completion_group_boot_refusal(false, serving.speculation(true), true)
    else {
        panic!("n > 1 is a protocol refusal");
    };
    for message in [grammar.message(), group.message.as_str()] {
        for retired in ["--no-mtp", "--mtp-draft-tokens", "--mtp"] {
            assert!(!message.contains(retired), "{message}");
        }
        assert!(
            message.contains("no dense decode graphs") || message.contains("speculative serving"),
            "{message}"
        );
    }
    assert!(
        group.message.contains("one prompt per request"),
        "the n > 1 refusal names the shape this boot serves: {}",
        group.message
    );
}

/// Generation logprobs are refused by name: the boot installs the
/// speculative-only surface error instead of a proven table.
#[test]
fn logprobs_requests_are_refused_typed() {
    let surface = SurfaceError::speculative_only();
    assert_eq!(surface.code, "logprobs_writer_unproven");
    let req = serde_json::json!({
        "messages": [{"role": "user", "content": "hi"}],
        "logprobs": true,
        "top_logprobs": 2,
    });
    let error = chat_input_logprobs_with_claim(
        "/v1/chat/completions",
        &req,
        true,
        None,
        Some(&surface),
        &PromptLogprobSurface::Absent,
    )
    .expect_err("no proven logprob writer");
    let typed = error
        .downcast_ref::<crate::logprobs_serve::LogprobHttpError>()
        .expect("a typed logprob refusal");
    assert_eq!(typed.code(), "logprobs_writer_unproven");
    assert!(
        typed.to_string().contains("no dense decode graphs"),
        "{typed}"
    );
    let plain = serde_json::json!({"messages": [{"role": "user", "content": "hi"}]});
    assert!(chat_input_logprobs_with_claim(
        "/v1/chat/completions",
        &plain,
        true,
        None,
        Some(&surface),
        &PromptLogprobSurface::Absent,
    )
    .expect("a request without logprobs is served")
    .is_none());
}

#[test]
fn mixed_settings_are_admitted_without_dense_graphs() {
    let serving = no_dense_serving();
    assert!(!crate::contract_stage::decode_binds_shared_sampling(
        &serving.contracts
    ));
}

/// The requests only the dense ladder serves, refused before admission.
#[test]
fn dense_only_requests_are_refused_at_admission() {
    assert!(request_refusal(false, false, true).is_none());
    for (refusal, needle) in [
        (request_refusal(true, false, true), "audio"),
        (request_refusal(false, true, true), "ember_test.mtp=false"),
        (request_refusal(false, false, false), "sampling"),
    ] {
        let message = refusal.expect("refused");
        assert!(message.contains("no dense decode graphs"), "{message}");
        assert!(message.contains(needle), "{message}");
    }
}

/// The admission seam refuses those requests as a typed 400 before any
/// tokenization or launch, and still serves a plain chat turn.
#[test]
fn chat_admission_refuses_a_dense_only_request() {
    let mut serving = replay_serving(false, &[1], false);
    let catalog = mtp_seam_catalog();
    serving.mtp = true;
    serving.mtp_policy = mtp_seam_policy(&catalog);
    serving.mtp_catalog = Some(catalog);
    serving.dense_decode = false;
    serving.allow_test_requests = true;
    let (tokenizer, _) = replay_tokenizer();
    let plain = serde_json::json!({"messages": [{"role": "user", "content": "hi"}]});
    chat_input(&serving, &tokenizer, &plain, "/v1/chat/completions")
        .expect("a plain turn is served speculatively");
    let dense = serde_json::json!({
        "messages": [{"role": "user", "content": "hi"}],
        "ember_test": {"mtp": false},
    });
    let Err(error) = chat_input(&serving, &tokenizer, &dense, "/v1/chat/completions") else {
        panic!("the dense ladder does not exist");
    };
    let refusal = error
        .downcast_ref::<crate::serve::SamplingRefusal>()
        .expect("a typed 400");
    assert_eq!(refusal.code(), "invalid_request");
    assert!(
        refusal.message().contains("ember_test.mtp=false"),
        "{refusal}"
    );
}

/// The deterministic diagnostic cannot serve a package whose only graphs are
/// speculative; a dense package boots under any boot shape.
#[test]
fn the_boot_refuses_deterministic_on_a_speculative_only_package() {
    let facts = BootFacts {
        dense_decode: false,
        deterministic: false,
        speculative: true,
    };
    assert!(boot_refusal(facts).is_none());
    for (facts, needle) in [
        (
            BootFacts {
                deterministic: true,
                ..facts
            },
            "drop --deterministic",
        ),
        (
            BootFacts {
                speculative: false,
                ..facts
            },
            "nothing can decode it",
        ),
    ] {
        let message = boot_refusal(facts).expect("refused");
        assert!(
            message.starts_with("this package has no dense decode graphs"),
            "{message}"
        );
        assert!(message.contains(needle), "{message}");
    }
    assert!(boot_refusal(BootFacts {
        dense_decode: true,
        speculative: false,
        ..facts
    })
    .is_none());
}
