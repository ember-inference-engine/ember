use super::*;
use crate::dual_mode::live::NarrowGraphMenu;
use crate::dual_mode::runtime::DualModeWorldState;
use crate::dual_mode::{DualModePolicy, ExecutionMode};
use crate::serve::front;
use crate::serve::sim4::{self, sim::SimConfig, Hooks, LaunchRecord};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

fn quad64_data_url() -> String {
    use base64::Engine as _;
    let bytes = std::fs::read(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../fixtures/quad64.png"
    ))
    .expect("quad64.png fixture");
    format!(
        "data:image/png;base64,{}",
        base64::engine::general_purpose::STANDARD.encode(bytes)
    )
}

fn image_chat_body(prompt: &str, image_count: usize, max_tokens: u32) -> Vec<u8> {
    let url = quad64_data_url();
    let mut parts = vec![serde_json::json!({"type": "text", "text": prompt})];
    for _ in 0..image_count {
        parts.push(serde_json::json!({
            "type": "image_url",
            "image_url": {"url": url},
        }));
    }
    serde_json::to_vec(&serde_json::json!({
        "messages": [{"role": "user", "content": parts}],
        "max_tokens": max_tokens,
        "stream": false,
        "thinking": false,
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": 0,
        "min_p": 0.0,
    }))
    .expect("image chat json")
}

fn text_chat_body(prompt: &str, max_tokens: u32) -> Vec<u8> {
    serde_json::to_vec(&serde_json::json!({
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": false,
        "thinking": false,
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": 0,
        "min_p": 0.0,
    }))
    .expect("text chat json")
}

/// Install the Export 1 / Export 2 DSV4.1 vision profile (`vision576..vision9216`,
/// `feature_slots`, row-major layout-7 frontend, DeepSeek multimodal chat
/// frontend) onto a DP-EP [`Serving`] instance.
fn install_dsv41_dp_ep_vision(serving: &mut Serving, feature_slots: u64, speculative_only: bool) {
    let dsv41 = crate::serve::tests::replay_dsv41_serving(&[], false)
        .contracts
        .clone();
    serving.contracts.model.vocabulary = dsv41.model.vocabulary;
    serving.contracts.model.frontend = dsv41.model.frontend;
    serving.contracts.model.vision = ember_core::VisionCapacity {
        feature_slots,
        ..dsv41.model.vision
    };
    serving.contracts.frontend = dsv41.frontend;
    serving
        .contracts
        .model
        .graphs
        .retain(|g| g.kind != crate::contract_stage::kind::VISION && !g.name.starts_with("vision"));
    for capacity in [576u64, 1152, 2304, 4608, 9216] {
        serving
            .contracts
            .model
            .graphs
            .push(ember_core::GraphContract {
                pending_token: None,
                name: format!("vision{capacity}"),
                kind: crate::contract_stage::kind::VISION,
                state_rows_per_request: 1,
                draft_cursor_lag: None,
                inputs: Vec::new(),
            });
    }
    serving.image_bounds =
        crate::contract_stage::image_bounds(&serving.contracts).expect("vision bounds");
    serving.image_geometry =
        crate::contract_stage::image_geometry(&serving.contracts).expect("vision geometry");
    serving.feature_slots = crate::feature_slots::FeatureSlotPool::new(feature_slots.max(1));
    serving.chat = crate::chat_frontend::ChatFrontend::select(
        None,
        "<｜Assistant｜>",
        Some(include_bytes!(
            "../../../../../../fixtures/deepseek-encoder/deepseek_encoder.json"
        )),
    );
    assert!(serving.chat.supports_images());
    serving.render = ember_core::RenderOptions {
        enable_thinking: Some(false),
        style: serving.chat.style,
        ..ember_core::RenderOptions::default()
    };
    if speculative_only {
        let mut wide = sim4::SimWideSpec::rehearsal();
        wide.catalogue = wide
            .catalogue
            .with_sampler(crate::mtp_serve::SpecSampler::GatheredLogits);
        for named in wide.catalogue.boot_graphs(true) {
            if !serving
                .contracts
                .model
                .graphs
                .iter()
                .any(|g| g.name == named.name)
            {
                serving
                    .contracts
                    .model
                    .graphs
                    .push(ember_core::GraphContract {
                        pending_token: None,
                        name: named.name.clone(),
                        kind: crate::contract_stage::kind::SPECULATIVE,
                        state_rows_per_request: 1,
                        draft_cursor_lag: None,
                        inputs: Vec::new(),
                    });
            }
        }
        wide.install(serving);
        serving.mtp_costs.cohort_mask_limit = usize::MAX;
        serving.mtp_acceptance = crate::mtp_serve::AcceptanceEstimate::official_prior();
        serving
            .contracts
            .model
            .graphs
            .retain(|g| g.kind != crate::contract_stage::kind::DECODE);
        serving.dense_decode = false;
        assert!(serving.speculative_only());
    }
}

fn dp2_world() -> Arc<crate::rank_group::RankWorld> {
    let world =
        crate::rank_group::RankWorld::with_gate_timeout(vec![0, 1], Duration::from_secs(15))
            .expect("2-rank DP-EP test world");
    world
        .install_parallelism(
            ember_core::ParallelismContract::dp_ep(
                2,
                ember_core::EpCodec::Mxfp8,
                ember_core::EpCodec::Mxfp8,
                ember_core::EpExpertLayout::Interleaved,
                false,
            )
            .expect("valid DP2-EP2 contract"),
        )
        .expect("install DP2-EP2 parallelism");
    world
}

fn dp_ep_vision_serving_rank(
    world: &Arc<crate::rank_group::RankWorld>,
    rank: usize,
    feature_slots: u64,
    speculative_only: bool,
    terminal_prefill: bool,
) -> Serving {
    let cfg = SimConfig {
        max_batch: 8,
        page_tokens: 16,
        continuous: true,
        complete_graphs: true,
        prefill_ms: 0,
        decode_ms_min: 0,
        decode_ms_max: 0,
        speed: 1,
        terminal_prefill,
        ..SimConfig::default()
    };
    let mut serving = sim4::sim::sim_serving(&cfg, rank, world);
    install_dsv41_dp_ep_vision(&mut serving, feature_slots, speculative_only);
    serving
}

fn dp_ep_vision_serving(
    world: &Arc<crate::rank_group::RankWorld>,
    feature_slots: u64,
    speculative_only: bool,
    terminal_prefill: bool,
) -> Serving {
    dp_ep_vision_serving_rank(world, 0, feature_slots, speculative_only, terminal_prefill)
}

fn raw_join(body: Vec<u8>) -> (DeferredDpEpJoin, TcpStream) {
    let (conn, client) = crate::serve::tests::pair();
    let join = DeferredDpEpJoin {
        payload: DeferredDpEpPayload::Raw(BatchRow {
            stream: conn.stream,
            method: "POST".into(),
            path: "/v1/chat/completions".into(),
            body,
            headers: String::new(),
            enqueued_at: Instant::now(),
        }),
        _permit: None,
    };
    (join, client)
}

#[test]
fn dp_ep_graph_index_classifies_wide_vision_as_rank_local_and_narrow_fail_closed() {
    let world = dp4_world();
    let mut serving = dp_ep_vision_serving(&world, 4, true, true);
    serving
        .contracts
        .model
        .graphs
        .push(ember_core::GraphContract {
            pending_token: None,
            name: "narrow-vision576".to_string(),
            kind: crate::contract_stage::kind::VISION,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            inputs: Vec::new(),
        });

    let index = serving.dp_ep_graph_index();
    for cap in [576, 1152, 2304, 4608, 9216] {
        let name = format!("vision{cap}");
        assert!(index.is_vision(&name), "{name} must be tagged FLAG_VISION");
        assert!(
            !index.is_collective(&name),
            "{name} must be rank-local (not EP collective)"
        );
        assert!(
            !index.is_state_transfer(&name),
            "{name} must not enter local state-transfer bursts"
        );
        assert!(
            !index.is_sampling_launch(&name),
            "{name} is not a sampling launch"
        );
        assert!(!serving.is_dp_ep_collective_graph(&name));
        assert!(!is_ep_collective_graph(&name));
    }
    assert!(
        index.is_collective("narrow-vision576"),
        "narrow-prefixed vision graph must stay fail-closed collective"
    );
    assert!(
        !index.is_vision("narrow-vision576"),
        "narrow-prefixed vision graph must not set wide FLAG_VISION"
    );
    assert!(serving.is_dp_ep_collective_graph("terminal_prefill4096"));
    assert!(serving.is_dp_ep_collective_graph("prefill128"));
}

#[test]
fn dp_ep_vision_lane_excluded_from_packed_prefill_and_upcast() {
    let world = dp4_world();
    let mut serving = dp_ep_vision_serving(&world, 4, false, false);
    let (join, _client) = raw_join(image_chat_body("Describe this.", 1, 8));
    let mut joins = VecDeque::from([join]);
    let mut lives = Vec::new();
    assert_eq!(
        serving.admit_deferred_dp_ep_joins(&mut joins, &mut lives, &mut Vec::new()),
        1
    );
    let lane = &mut lives[0];
    let prefill_idx = lane
        .prefill
        .as_ref()
        .expect("dense prefill ladder")
        .reports
        .iter()
        .position(|r| r.graph.starts_with("prefill"))
        .expect("prefill rung");
    assert!(
        !packed_prefill::lane_report_packable_fields(
            lane,
            &lane.prefill.as_ref().unwrap().reports[prefill_idx],
        ),
        "image lanes must never be eligible for packed prefill or upcast"
    );
    // Even after pixel buffers + feature slot are released, `had_images` keeps
    // the lane excluded from packed/upcast prefill paths.
    lane.release_vision_resources();
    assert!(lane.had_images);
    assert!(lane.images.is_empty());
    assert!(
        !packed_prefill::lane_report_packable_fields(
            lane,
            &lane.prefill.as_ref().unwrap().reports[prefill_idx],
        ),
        "had_images must continue excluding image lanes from packed prefill/upcast"
    );
}

#[test]
fn dp_ep_spec_only_vision_stages_media_ladder_and_releases_slot_on_prefill_finish() {
    let world = dp4_world();
    let mut serving = dp_ep_vision_serving(&world, 4, true, true);
    let (join, _client) = raw_join(image_chat_body("What is in this image?", 1, 8));
    let mut joins = VecDeque::from([join]);
    let mut lives = Vec::new();

    assert_eq!(
        serving.admit_deferred_dp_ep_joins(&mut joins, &mut lives, &mut Vec::new()),
        1
    );
    assert_eq!(lives.len(), 1);
    assert_eq!(serving.feature_slots.available(), 3);
    {
        let lane = &lives[0];
        assert!(lane.had_images);
        assert_eq!(lane.images.len(), 1);
        assert_eq!(lane.vision_feature_slot(), 0);
        assert!(lane.prefill.is_none());
        let mtp = lane
            .mtp_prefill
            .as_ref()
            .expect("speculative-only image lane must stage mtp_prefill");
        assert!(mtp.media, "staged MTP ladder must carry media=true");
        let graphs: Vec<&str> = mtp.reports.iter().map(|r| r.graph.as_str()).collect();
        assert!(
            graphs.iter().any(|g| g.starts_with("init")),
            "expected init rung: {graphs:?}"
        );
        assert!(
            graphs.iter().any(|g| g.starts_with("vision")),
            "expected vision rung: {graphs:?}"
        );
        assert!(
            graphs
                .last()
                .is_some_and(|g| g.starts_with("terminal_prefill") || g.starts_with("prefill")),
            "expected collective prefill tail: {graphs:?}"
        );
        assert!(
            graphs.iter().all(|g| !g.starts_with("snapshot")),
            "image lanes must stage zero prefix snapshots: {graphs:?}"
        );
    }

    // Drain leading rank-local rungs (`init*`, `vision*`): they must run
    // strictly rank-locally (zero LaunchGate calls) and stop at the collective
    // prefill rung while holding the feature slot until prefill consumes it.
    serving.begin_wave(1);
    serving
        .advance_dp_ep_local_rungs(&mut lives)
        .expect("rank-local rungs");
    let local_graphs = world.dp_ep_step_telemetry().recent_local_graphs;
    assert!(
        local_graphs.iter().any(|g| g.starts_with("vision")),
        "vision rung must launch rank-locally: {local_graphs:?}"
    );
    assert_eq!(
        serving.feature_slots.available(),
        3,
        "feature slot stays leased until collective prefill completes"
    );
    let next_graph = next_prefill_report(&lives[0])
        .expect("collective prefill rung pending")
        .0
        .graph
        .clone();
    assert!(
        serving.is_dp_ep_collective_graph(&next_graph),
        "expected collective prefill next, got {next_graph}"
    );

    // Completing the collective prefill rung across a 2-rank DP2-EP2 lockstep
    // world installs the MTP sidecar and immediately releases both the feature
    // slot and host pixel buffers, while keeping `had_images == true` for
    // accounting and dual-mode Wide pinning.
    let world2 = dp2_world();
    let mut serving0 = dp_ep_vision_serving_rank(&world2, 0, 4, true, true);
    let (join0, client0) = raw_join(image_chat_body("What is in this image?", 1, 4));
    let mut joins0 = VecDeque::from([join0]);
    let mut lives0 = Vec::new();
    assert_eq!(
        serving0.admit_deferred_dp_ep_joins(&mut joins0, &mut lives0, &mut Vec::new()),
        1
    );
    let launches0 = Arc::new(Mutex::new(Vec::new()));
    let launches1 = Arc::new(Mutex::new(Vec::new()));
    let collective_graphs: Vec<String> = lives0[0]
        .mtp_prefill
        .as_ref()
        .unwrap()
        .reports
        .iter()
        .filter(|r| serving0.is_dp_ep_collective_graph(&r.graph))
        .map(|r| r.graph.clone())
        .collect();
    assert!(!collective_graphs.is_empty());

    std::thread::scope(|scope| {
        let w1 = Arc::clone(&world2);
        let l1 = Arc::clone(&launches1);
        let peer_graphs = collective_graphs.clone();
        let peer = scope.spawn(move || {
            let mut serving1 = dp_ep_vision_serving_rank(&w1, 1, 4, true, true);
            let hooks = Hooks {
                world: w1,
                rank: 1,
                ordinal: 0,
                launches: l1,
                prefill_delay: Duration::ZERO,
                decode_delay: Arc::new(|_| Duration::ZERO),
                refuse_next_state: std::cell::Cell::new(false),
                perturbation: None,
                perturb_calls: std::cell::Cell::new(0),
                perturb_fired: Arc::new(AtomicBool::new(false)),
            };
            serving1.begin_wave(1);
            sim4::with_hooks(hooks, || {
                for g in &peer_graphs {
                    serving1
                        .stage_dp_ep_zero_live(g)
                        .expect("peer zero-live prefill");
                }
            });
        });

        let hooks0 = Hooks {
            world: Arc::clone(&world2),
            rank: 0,
            ordinal: 0,
            launches: Arc::clone(&launches0),
            prefill_delay: Duration::ZERO,
            decode_delay: Arc::new(|_| Duration::ZERO),
            refuse_next_state: std::cell::Cell::new(false),
            perturbation: None,
            perturb_calls: std::cell::Cell::new(0),
            perturb_fired: Arc::new(AtomicBool::new(false)),
        };
        serving0.begin_wave(1);
        sim4::with_hooks(hooks0, || {
            serving0
                .advance_dp_ep_local_rungs(&mut lives0)
                .expect("local rungs");
            while lives0[0].mtp_prefill.is_some() {
                serving0.prefill_step(&mut lives0[0]).expect("prefill step");
            }
        });
        peer.join().expect("peer rank 1");
    });

    assert!(
        lives0[0].mtp.is_some(),
        "MTP sidecar installed after terminal_prefill"
    );
    assert_eq!(
        serving0.feature_slots.available(),
        4,
        "feature slot must be released immediately on prefill completion (before decode)"
    );
    assert!(
        lives0[0].images.is_empty(),
        "host pixel buffers must be freed once prefill completes"
    );
    assert!(
        lives0[0].had_images,
        "had_images must stay true through decode and publication"
    );
    let gated_graphs: Vec<String> = launches0
        .lock()
        .unwrap()
        .iter()
        .map(|r| r.2.clone())
        .collect();
    assert!(
        gated_graphs.iter().all(|g| !g.starts_with("vision")),
        "vision* must never enter LaunchGate: {gated_graphs:?}"
    );
    assert!(
        gated_graphs
            .iter()
            .any(|g| g.starts_with("terminal_prefill") || g.starts_with("prefill")),
        "collective prefill must enter LaunchGate: {gated_graphs:?}"
    );

    // Finish the lane and verify `ember_image_requests_total` and prefix cache.
    let mut lane = lives0.pop().unwrap();
    lane.done = true;
    lane.stopped = true;
    let cached_before = serving0.cached.len();
    let _ = serving0.finish_lane(lane, &mut None);
    assert_eq!(serving0.metrics.image_requests, 1);
    assert_eq!(
        serving0.cached.len(),
        cached_before,
        "image lanes must never store text prefix cache entries"
    );
    assert_eq!(serving0.feature_slots.available(), 4);
    let reply = crate::serve::tests::read_reply(client0);
    assert!(reply.starts_with("HTTP/1.1 200"), "{reply}");
}

#[test]
fn dp_ep_vision_multi_slot_pool_exhaustion_defers_and_does_not_block_text() {
    let world = dp2_world();
    let mut serving = dp_ep_vision_serving_rank(&world, 0, 4, true, true);

    let mut joins = VecDeque::new();
    let mut _clients = Vec::new();
    for i in 0..5 {
        let (j, c) = raw_join(image_chat_body(&format!("Image {i}"), 1, 8));
        joins.push_back(j);
        _clients.push(c);
    }
    let (text_join, text_client) = raw_join(text_chat_body("Plain text request", 8));
    joins.push_back(text_join);
    _clients.push(text_client);

    let mut lives = Vec::new();
    let admitted = serving.admit_deferred_dp_ep_joins(&mut joins, &mut lives, &mut Vec::new());
    // 4 images (filling slots 0..3) + 1 text join admitted past the deferred
    // 5th image join.
    assert_eq!(admitted, 5);
    assert_eq!(lives.len(), 5);
    assert_eq!(joins.len(), 1, "5th image must stay cleanly deferred");
    assert_eq!(serving.feature_slots.available(), 0);

    let img_slots: Vec<i64> = lives
        .iter()
        .filter(|l| l.had_images)
        .map(Live::vision_feature_slot)
        .collect();
    assert_eq!(img_slots, vec![0, 1, 2, 3]);
    assert!(
        lives.iter().any(|l| !l.had_images),
        "text request must admit past a feature-slot-blocked image join"
    );

    // Finish prefill ONLY on image lane 0 (while image lanes 0..3 remain live
    // in decode): slot 0 frees immediately and admits the deferred 5th image.
    let collective_graphs: Vec<String> = lives[0]
        .mtp_prefill
        .as_ref()
        .unwrap()
        .reports
        .iter()
        .filter(|r| serving.is_dp_ep_collective_graph(&r.graph))
        .map(|r| r.graph.clone())
        .collect();
    std::thread::scope(|scope| {
        let w1 = Arc::clone(&world);
        let peer_graphs = collective_graphs.clone();
        let peer = scope.spawn(move || {
            let mut peer_serving = dp_ep_vision_serving_rank(&w1, 1, 4, true, true);
            let hooks = Hooks {
                world: w1,
                rank: 1,
                ordinal: 0,
                launches: Arc::new(Mutex::new(Vec::new())),
                prefill_delay: Duration::ZERO,
                decode_delay: Arc::new(|_| Duration::ZERO),
                refuse_next_state: std::cell::Cell::new(false),
                perturbation: None,
                perturb_calls: std::cell::Cell::new(0),
                perturb_fired: Arc::new(AtomicBool::new(false)),
            };
            peer_serving.begin_wave(1);
            sim4::with_hooks(hooks, || {
                for g in &peer_graphs {
                    peer_serving
                        .stage_dp_ep_zero_live(g)
                        .expect("peer zero-live prefill");
                }
            });
        });

        let hooks = Hooks {
            world: Arc::clone(&world),
            rank: 0,
            ordinal: 0,
            launches: Arc::new(Mutex::new(Vec::new())),
            prefill_delay: Duration::ZERO,
            decode_delay: Arc::new(|_| Duration::ZERO),
            refuse_next_state: std::cell::Cell::new(false),
            perturbation: None,
            perturb_calls: std::cell::Cell::new(0),
            perturb_fired: Arc::new(AtomicBool::new(false)),
        };
        serving.begin_wave(1);
        sim4::with_hooks(hooks, || {
            while lives[0].mtp_prefill.is_some() {
                serving.prefill_step(&mut lives[0]).expect("lane 0 prefill");
            }
        });
        peer.join().expect("peer rank 1");
    });
    assert_eq!(serving.feature_slots.available(), 1);
    assert_eq!(
        serving.admit_deferred_dp_ep_joins(&mut joins, &mut lives, &mut Vec::new()),
        1,
        "5th image must admit onto freed slot 0 while lane 0 is still decoding"
    );
    assert!(joins.is_empty());
    assert_eq!(lives.last().unwrap().vision_feature_slot(), 0);
    assert_eq!(serving.feature_slots.available(), 0);

    // Dropping all live lanes (e.g. wave abort / disconnect) releases every
    // feature slot automatically via RAII `FeatureSlotLease`.
    lives.clear();
    assert_eq!(serving.feature_slots.available(), 4);
}

#[test]
fn dp_ep_vision_refusals_text_only_package_and_oversized_image() {
    let world = dp4_world();
    // 1. Text-only DP-EP package (no `vision*` graphs) refuses images with 422.
    let mut text_only = dp_ep_vision_serving(&world, 4, true, true);
    text_only
        .contracts
        .model
        .graphs
        .retain(|g| g.kind != crate::contract_stage::kind::VISION && !g.name.starts_with("vision"));
    let (join, client) = raw_join(image_chat_body("No vision graphs.", 1, 8));
    let mut joins = VecDeque::from([join]);
    let mut lives = Vec::new();
    assert_eq!(
        text_only.admit_deferred_dp_ep_joins(&mut joins, &mut lives, &mut Vec::new()),
        0
    );
    assert!(lives.is_empty());
    let reply = crate::serve::tests::read_reply(client);
    assert!(reply.starts_with("HTTP/1.1 422"), "{reply}");
    assert!(reply.contains("unsupported_image"), "{reply}");

    // 2. Too many images (`> max_images = 4`) refuses cleanly with 422.
    let mut cap_serving = dp_ep_vision_serving(&world, 4, true, true);
    let (join5, client5) = raw_join(image_chat_body("Five images.", 5, 8));
    let mut joins5 = VecDeque::from([join5]);
    assert_eq!(
        cap_serving.admit_deferred_dp_ep_joins(&mut joins5, &mut lives, &mut Vec::new()),
        0
    );
    assert!(lives.is_empty());
    let reply5 = crate::serve::tests::read_reply(client5);
    assert!(reply5.starts_with("HTTP/1.1 422"), "{reply5}");
    assert!(reply5.contains("unsupported_image"), "{reply5}");
    assert_eq!(cap_serving.feature_slots.available(), 4);
}

#[test]
fn dp_ep_vision_anti_convoy_yields_when_collective_ready_and_drains_when_idle() {
    let world = dp4_world();
    let mut serving = dp_ep_vision_serving(&world, 4, true, true);

    // Case A: 2-image lane alone on an idle rank (`any_collective_ready == false`).
    // Both `vision*` rungs MUST drain so the rank reaches its collective
    // `terminal_prefill*` rung and never reports zero work to `dp_ep_agree_step`.
    let (j_alone, _c_alone) = raw_join(image_chat_body("Two images alone.", 2, 8));
    let mut joins = VecDeque::from([j_alone]);
    let mut lives = Vec::new();
    assert_eq!(
        serving.admit_deferred_dp_ep_joins(&mut joins, &mut lives, &mut Vec::new()),
        1
    );
    let vision_count = lives[0]
        .mtp_prefill
        .as_ref()
        .unwrap()
        .reports
        .iter()
        .filter(|r| r.graph.starts_with("vision"))
        .count();
    assert_eq!(vision_count, 2, "2 images must stage 2 vision rungs");

    serving.begin_wave(1);
    serving
        .advance_dp_ep_local_rungs(&mut lives)
        .expect("idle multi-image drain");
    let next = next_prefill_report(&lives[0])
        .expect("collective prefill ready")
        .0
        .graph
        .clone();
    assert!(
        serving.is_dp_ep_collective_graph(&next),
        "idle 2-image lane must drain both vision rungs until collective prefill is ready; got {next}"
    );

    // Case B: sibling lane is already collective-ready (`any_collective_ready == true`).
    // Adding a new 2-image lane must run at most ONE `vision*` rung in this wave
    // boundary and yield the 2nd `vision*` rung to the next boundary.
    let (j_second, _c_second) = raw_join(image_chat_body("Two images alongside active.", 2, 8));
    joins.push_back(j_second);
    assert_eq!(
        serving.admit_deferred_dp_ep_joins(&mut joins, &mut lives, &mut Vec::new()),
        1
    );
    assert_eq!(lives.len(), 2);

    serving
        .advance_dp_ep_local_rungs(&mut lives)
        .expect("anti-convoy single vision step");
    let after_first = next_prefill_report(&lives[1])
        .expect("second vision rung still pending")
        .0
        .graph
        .clone();
    assert!(
        after_first.starts_with("vision"),
        "expected anti-convoy yield before 2nd vision rung when collective work is ready; got {after_first}"
    );

    // Next wave boundary runs the 2nd `vision*` rung and exposes collective prefill.
    serving
        .advance_dp_ep_local_rungs(&mut lives)
        .expect("second vision step");
    let after_second = next_prefill_report(&lives[1])
        .expect("collective prefill ready")
        .0
        .graph
        .clone();
    assert!(
        serving.is_dp_ep_collective_graph(&after_second),
        "2nd wave boundary must expose collective prefill; got {after_second}"
    );
}

#[test]
fn dp_ep_dual_mode_vision_widens_from_narrow_and_blocks_narrowing_until_done() {
    let world = dp4_world();
    let mut serving = dp_ep_vision_serving(&world, 4, true, true);
    let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
        4, 4,
    )));
    assert_eq!(dm.active_mode(), ExecutionMode::Narrow);
    let mut epoch =
        dual_mode_step::DualModeEpochState::new(Arc::clone(&dm), NarrowGraphMenu::default());

    let (join, _client) = raw_join(image_chat_body("Dual-mode image.", 1, 8));
    let mut joins = VecDeque::from([join]);
    let mut lives = Vec::new();
    assert_eq!(
        serving.admit_deferred_dp_ep_joins(&mut joins, &mut lives, &mut Vec::new()),
        1
    );

    // 1. In Narrow mode, `advance_dp_ep_local_rungs_for_mode` defers the
    // unenrolled image lane (no Wide `vision*` launch while still Narrow), and
    // `build_dual_mode_report` sets `mask_requires_wide = true` + omits it from
    // `new_joins` so the world coordinator immediately issues `WidenImmediate`.
    serving
        .advance_dp_ep_local_rungs_for_mode(&mut lives, Some(&epoch))
        .expect("narrow defer");
    assert!(
        world.dp_ep_step_telemetry().recent_local_graphs.is_empty(),
        "unenrolled image lane must not launch local Wide vision graphs while mode is Narrow"
    );
    let report = serving
        .build_dual_mode_report(&mut epoch, &mut lives, 0, true, false, Vec::new())
        .expect("narrow dual-mode report");
    assert!(
        report.mask_requires_wide,
        "image lane must force WidenImmediate from Narrow"
    );
    assert!(
        report.new_joins.is_empty(),
        "image lane must never announce a NarrowJoin"
    );

    // 2. Even after pixel buffers + feature slot are released (decoding in
    // Wide mode), `had_images` keeps `mask_requires_wide == true` so the lane
    // never migrates into Narrow (`peer_block_cache` digest safety).
    lives[0].release_vision_resources();
    assert!(lives[0].images.is_empty() && lives[0].had_images);
    let report_decoding = serving
        .build_dual_mode_report(&mut epoch, &mut lives, 0, true, false, Vec::new())
        .expect("wide decode dual-mode report");
    assert!(
        report_decoding.mask_requires_wide,
        "decoded image lane must remain pinned to Wide until completion"
    );

    // 3. Once the image lane completes, `mask_requires_wide` clears.
    lives[0].done = true;
    let report_idle = serving
        .build_dual_mode_report(&mut epoch, &mut lives, 0, true, false, Vec::new())
        .expect("idle dual-mode report");
    assert!(
        !report_idle.mask_requires_wide,
        "idle rank after image completion must allow Narrow mode again"
    );
}

fn http_exchange(port: u16, method: &str, path: &str, body: &[u8]) -> (u16, String) {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).expect("connect front");
    stream
        .set_read_timeout(Some(Duration::from_secs(20)))
        .expect("timeout");
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
        body.len()
    );
    stream.write_all(req.as_bytes()).expect("write header");
    stream.write_all(body).expect("write body");
    stream.flush().expect("flush");
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).expect("read reply");
    let text = String::from_utf8_lossy(&raw).into_owned();
    let status = text
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(0);
    let body_text = text
        .split_once("\r\n\r\n")
        .map(|(_, b)| b.to_string())
        .unwrap_or_default();
    (status, body_text)
}

fn run_vision_dp_ep_rank(
    rank: usize,
    serving: &mut Serving,
    listener: TcpListener,
    world: Arc<crate::rank_group::RankWorld>,
    stop: Arc<AtomicBool>,
    pending: &'static std::sync::atomic::AtomicUsize,
) {
    let (jobs, work) = std::sync::mpsc::sync_channel::<Job>(64);
    let wave_delivery = Arc::new(crate::serve::WaveDelivery::default());
    let metrics_snapshot = Arc::new(front::MetricsSnapshot::default());
    serving.metrics_snapshot = Some(Arc::clone(&metrics_snapshot));
    serving.publish_metrics_snapshot();
    let front_config = front::FrontConfig {
        world: Some(Arc::clone(&world)),
        lane_witness: serving.lane_witness.clone(),
        drain: &crate::serve::drain::GLOBAL,
        limit: Arc::new(crate::accept::Limit::bounded(128).expect("limit")),
        read_timeout: Duration::from_secs(5),
        pending_limit: 256,
        pending,
        malformed_reads: serving.metrics.malformed_reads.clone(),
        wave_delivery: Arc::clone(&wave_delivery),
        context_dead: Arc::new(AtomicBool::new(false)),
        graphs_ready: Arc::clone(&serving.graphs_ready),
        metrics_snapshot,
        cors_origins: serving.cors_origins.clone(),
        self_test: serving.self_test.clone(),
        dp_ep_pre_prep: None,
        discovery: Some(Arc::new(front::DiscoverySnapshot::from_serving(serving))),
    };
    let epoch = Instant::now();
    serving.wave_delivery = Some(Arc::clone(&wave_delivery));
    std::thread::spawn(move || {
        let _ = front::run_front(listener, jobs, front_config, epoch);
    });

    let mut queue = crate::admission::Queue::new();
    while !stop.load(Ordering::SeqCst) && world.abort_reason().is_none() {
        if let Err(err) = crate::serve::self_test::dispatch_step(serving) {
            world.abort(rank, format!("self_test dispatch failed: {err:#}"));
            break;
        }
        for job in work.try_iter() {
            crate::serve::ingest_job(&mut queue, &mut serving.metrics, job);
        }
        if let Some(wave) = crate::serve::take_queued_wave_for(&mut queue, None, true) {
            let tag = match &wave {
                crate::serve::QueuedWave::Complete { tag, .. }
                | crate::serve::QueuedWave::Short { tag, .. } => *tag,
            };
            let jobs = match wave {
                crate::serve::QueuedWave::Complete { jobs, .. } => {
                    wave_delivery.forget(tag.id);
                    jobs
                }
                crate::serve::QueuedWave::Short { .. } => {
                    match crate::serve::await_announced_wave(
                        &mut queue,
                        &work,
                        &mut serving.metrics,
                        &wave_delivery,
                        tag,
                        Duration::from_secs(10),
                    ) {
                        crate::serve::WaveWait::Ready => continue,
                        other => {
                            world.abort(rank, format!("short wave: {other:?}"));
                            break;
                        }
                    }
                }
            };
            let mut batch = Vec::with_capacity(jobs.len());
            for job in jobs {
                if let Some((method, path, body, headers)) = job.request {
                    batch.push(BatchRow {
                        stream: job.stream,
                        method,
                        path,
                        body,
                        headers,
                        enqueued_at: job.enqueued_at,
                    });
                }
            }
            if batch.is_empty() {
                continue;
            }
            serving.begin_wave(tag.id);
            if let Err(failure) = serving.handle_batch(batch, &work, &mut queue, None) {
                if crate::serve::wave_failure_aborts_world(&failure) {
                    world.abort(rank, format!("wave {} failed", tag.id));
                    break;
                }
            }
            serving.publish_metrics_snapshot();
            continue;
        }
        if let Some((_enq, job)) = queue.pop_front() {
            if let Some((method, path, body, headers)) = job.request {
                let mut conn = NetConn::new(job.stream);
                let _ = serving.handle_request(
                    &mut conn,
                    method,
                    path,
                    body,
                    headers,
                    Some(job.enqueued_at),
                );
                serving.publish_metrics_snapshot();
            }
            continue;
        }
        match work.recv_timeout(Duration::from_millis(5)) {
            Ok(job) => {
                let _ = crate::serve::ingest_job(&mut queue, &mut serving.metrics, job);
            }
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }
}

fn wait_for_health_200(port: u16, require_self_test_passed: bool) {
    let deadline = Instant::now() + Duration::from_secs(20);
    let mut last = String::new();
    while Instant::now() < deadline {
        if let Ok(mut s) = TcpStream::connect(("127.0.0.1", port)) {
            let _ = s.set_read_timeout(Some(Duration::from_secs(2)));
            let req = format!(
                "GET /health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n"
            );
            if s.write_all(req.as_bytes()).is_ok() {
                let mut raw = Vec::new();
                if s.read_to_end(&mut raw).is_ok() {
                    let text = String::from_utf8_lossy(&raw).into_owned();
                    if text.starts_with("HTTP/1.1 200")
                        && (!require_self_test_passed
                            || text.contains("\"self_test\":{\"state\":\"ok\""))
                    {
                        return;
                    }
                    last = text;
                }
            }
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    panic!("timed out waiting for /health 200 on port {port}; last response: {last}");
}

#[test]
fn dp_ep_sim4_end_to_end_vision_chat_and_self_test_lockstep() {
    for speculative_only in [true, false] {
        let world = crate::rank_group::RankWorld::with_gate_timeout(
            vec![0, 1, 2, 3],
            Duration::from_secs(15),
        )
        .expect("4-rank world");
        world
            .install_parallelism(
                ember_core::ParallelismContract::dp_ep(
                    4,
                    ember_core::EpCodec::Mxfp8,
                    ember_core::EpCodec::Mxfp8,
                    ember_core::EpExpertLayout::Interleaved,
                    false,
                )
                .expect("dp4-ep4"),
            )
            .expect("install parallelism");
        let self_test = crate::serve::self_test::SelfTest::new();
        world.install_self_test(Arc::clone(&self_test));

        let cfg = SimConfig {
            max_batch: 4,
            max_queue: 64,
            page_tokens: 16,
            continuous: true,
            complete_graphs: true,
            prefill_ms: 0,
            decode_ms_min: 0,
            decode_ms_max: 0,
            speed: 1,
            gather_ms: 5,
            gate_timeout_ms: 15_000,
            terminal_prefill: speculative_only,
            self_test: true,
            self_test_state: Some(Arc::clone(&self_test)),
            ..SimConfig::default()
        };

        let stop = Arc::new(AtomicBool::new(false));
        let mut rank_ports = Vec::with_capacity(4);
        let mut listeners = Vec::with_capacity(4);
        for _ in 0..4 {
            let l = TcpListener::bind("127.0.0.1:0").expect("bind rank");
            rank_ports.push(l.local_addr().unwrap().port());
            listeners.push(l);
        }
        let launches: Vec<Arc<Mutex<Vec<LaunchRecord>>>> =
            (0..4).map(|_| Arc::new(Mutex::new(Vec::new()))).collect();
        let pending: &'static std::sync::atomic::AtomicUsize =
            Box::leak(Box::new(std::sync::atomic::AtomicUsize::new(0)));
        let mut rank_threads = Vec::with_capacity(4);

        for (rank, listener) in listeners.into_iter().enumerate() {
            let cfg_r = cfg.clone();
            let world_r = Arc::clone(&world);
            let stop_r = Arc::clone(&stop);
            let launches_r = Arc::clone(&launches[rank]);
            rank_threads.push(std::thread::spawn(move || {
                let mut serving = sim4::sim::sim_serving(&cfg_r, rank, &world_r);
                install_dsv41_dp_ep_vision(&mut serving, 2, speculative_only);
                let discovery = crate::serve::ollama_discovery(&serving);
                assert!(
                    discovery.vision,
                    "DP-EP vision discovery must be enabled on vision package"
                );
                crate::serve::self_test::report_capabilities(
                    serving.self_test.as_deref(),
                    discovery.vision,
                    discovery.tools,
                );
                let hooks = Hooks {
                    world: Arc::clone(&world_r),
                    rank,
                    ordinal: 0,
                    launches: launches_r,
                    prefill_delay: Duration::ZERO,
                    decode_delay: Arc::new(|_| Duration::ZERO),
                    refuse_next_state: std::cell::Cell::new(false),
                    perturbation: None,
                    perturb_calls: std::cell::Cell::new(0),
                    perturb_fired: Arc::new(AtomicBool::new(false)),
                };
                sim4::with_hooks(hooks, || {
                    run_vision_dp_ep_rank(rank, &mut serving, listener, world_r, stop_r, pending);
                });
            }));
        }

        let front_listener = TcpListener::bind("127.0.0.1:0").expect("bind front");
        let front_port = front_listener.local_addr().unwrap().port();
        let front_world = Arc::clone(&world);
        let front_ports = rank_ports.clone();
        let front_thread = std::thread::spawn(move || {
            crate::world_proxy::run_listener(
                front_listener,
                &front_ports,
                front_world,
                4,
                64,
                crate::world_proxy::GatherPolicy {
                    settle: Duration::from_millis(5),
                    mode: crate::admission::SettleMode::Fixed,
                    quiet_gap: Duration::ZERO,
                    cap: Duration::ZERO,
                },
                crate::continuous::AdmissionMode::Continuous,
                64,
            )
        });

        // Wait until production boot self-test completes (`state == passed`),
        // which exercises `step_image` end-to-end across all 4 DP-EP ranks!
        wait_for_health_200(front_port, true);

        let (h_status, h_body) = http_exchange(front_port, "GET", "/health", &[]);
        assert_eq!(h_status, 200, "{h_body}");
        let health: serde_json::Value = serde_json::from_str(&h_body).expect("health json");
        let steps = health["self_test"]["steps"]
            .as_array()
            .expect("self_test steps");
        let img_step = steps
            .iter()
            .find(|s| s["step"] == "image")
            .expect("self_test image step present");
        assert!(
            img_step.get("skipped").is_none() || img_step["skipped"].is_null(),
            "DP-EP vision boot self-test must run image step, not skip it: {img_step}"
        );

        // Discovery endpoints advertise vision + image limits under `flare`.
        let (m_status, m_body) = http_exchange(front_port, "GET", "/v1/models", &[]);
        assert_eq!(m_status, 200, "{m_body}");
        let models: serde_json::Value = serde_json::from_str(&m_body).expect("models json");
        let flare = &models["data"][0]["flare"];
        assert_eq!(
            flare["input_modalities"],
            serde_json::json!(["text", "image"]),
            "{flare}"
        );
        assert_eq!(flare["max_images_per_prompt"], 4, "{flare}");
        assert_eq!(flare["max_image_tokens_per_prompt"], 4096, "{flare}");

        let (s_status, s_body) = http_exchange(
            front_port,
            "POST",
            "/api/show",
            br#"{"model":"replay-model"}"#,
        );
        assert_eq!(s_status, 200, "{s_body}");
        let show: serde_json::Value = serde_json::from_str(&s_body).expect("show json");
        let caps = show["capabilities"].as_array().expect("capabilities");
        assert!(
            caps.iter().any(|c| c == "vision"),
            "/api/show must advertise vision: {show}"
        );

        // Concurrent burst mixing single-image, 2-image, and text requests
        // across all 4 DP-EP ranks (6 image requests + 2 text requests, exceeding
        // per-rank `feature_slots = 2` so deferral + reuse are exercised live).
        let payloads: Vec<(bool, Vec<u8>)> = vec![
            (true, image_chat_body("Image A", 1, 6)),
            (true, image_chat_body("Two images B", 2, 6)),
            (false, text_chat_body("Text C", 6)),
            (true, image_chat_body("Image D", 1, 6)),
            (true, image_chat_body("Image E", 1, 6)),
            (false, text_chat_body("Text F", 6)),
            (true, image_chat_body("Image G", 1, 6)),
            (true, image_chat_body("Two images H", 2, 6)),
        ];
        let expected_images = payloads.iter().filter(|(is_img, _)| *is_img).count();
        let replies: Vec<(bool, u16, String)> = std::thread::scope(|scope| {
            let handles: Vec<_> = payloads
                .into_iter()
                .map(|(is_img, body)| {
                    scope.spawn(move || {
                        let (status, text) =
                            http_exchange(front_port, "POST", "/v1/chat/completions", &body);
                        (is_img, status, text)
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().expect("client thread"))
                .collect()
        });
        for (idx, (is_img, status, body)) in replies.iter().enumerate() {
            assert_eq!(
                *status, 200,
                "speculative_only={speculative_only} req {idx} (is_img={is_img}) failed: {body}"
            );
            let parsed: serde_json::Value = serde_json::from_str(body).expect("chat json");
            assert!(
                parsed["choices"][0]["message"]["content"].is_string(),
                "req {idx} missing content: {parsed}"
            );
            if *is_img {
                assert!(
                    parsed["usage"]["prompt_tokens_details"]["image_tokens"]
                        .as_u64()
                        .unwrap_or(0)
                        > 0,
                    "image request {idx} must report image_tokens > 0: {parsed}"
                );
            }
        }

        // Verify world-aggregated `/metrics` counts every image request
        // (excluding the self-test window whose counters were restored).
        let (met_status, met_body) = http_exchange(front_port, "GET", "/metrics", &[]);
        assert_eq!(met_status, 200, "{met_body}");
        let img_metric_line = met_body
            .lines()
            .find(|l| l.starts_with("ember_image_requests_total "))
            .expect("ember_image_requests_total in /metrics");
        let img_total: usize = img_metric_line
            .split_whitespace()
            .nth(1)
            .and_then(|v| v.parse().ok())
            .expect("parse ember_image_requests_total");
        assert_eq!(
            img_total, expected_images,
            "world /metrics must count every DP-EP image request: {img_metric_line}"
        );

        // Verify strict 4-rank LaunchGate lockstep AND zero `vision*` graphs
        // in any rank's LaunchGate stream (all `vision*` ran rank-locally).
        let rank_logs: Vec<Vec<String>> = launches
            .iter()
            .map(|l| l.lock().unwrap().iter().map(|r| r.2.clone()).collect())
            .collect();
        assert!(!rank_logs[0].is_empty(), "expected collective launches");
        for (r, log) in rank_logs.iter().enumerate() {
            assert_eq!(
                log, &rank_logs[0],
                "speculative_only={speculative_only} rank {r} LaunchGate sequence diverged from rank 0"
            );
            assert!(
                log.iter().all(|g| !g.starts_with("vision")),
                "vision* must never enter LaunchGate on rank {r}: {log:?}"
            );
        }
        let local_graphs = world.dp_ep_step_telemetry().recent_local_graphs;
        assert!(
            local_graphs.iter().any(|g| g.starts_with("vision")),
            "expected rank-local vision* launches in DP-EP telemetry: {local_graphs:?}"
        );

        stop.store(true, Ordering::SeqCst);
        world.abort(0, "dp_ep vision sim4 test complete");
        let _ = front_thread.join();
        for handle in rank_threads {
            let _ = handle.join();
        }
    }
}

#[test]
fn dp_ep_initial_wave_vision_overflow_returns_503_in_wave_mode_and_defers_in_continuous() {
    for continuous in [false, true] {
        let world = dp2_world();
        let mut serving0 = dp_ep_vision_serving_rank(&world, 0, 1, true, true);
        let mode = if continuous {
            crate::continuous::AdmissionMode::Continuous
        } else {
            crate::continuous::AdmissionMode::Wave
        };
        serving0.admission_mode = mode;

        let (conn1, client1) = crate::serve::tests::pair();
        let (conn2, client2) = crate::serve::tests::pair();
        let batch0 = vec![
            BatchRow {
                stream: conn1.stream,
                method: "POST".into(),
                path: "/v1/chat/completions".into(),
                body: image_chat_body("Initial image 1", 1, 4),
                headers: String::new(),
                enqueued_at: Instant::now(),
            },
            BatchRow {
                stream: conn2.stream,
                method: "POST".into(),
                path: "/v1/chat/completions".into(),
                body: image_chat_body("Initial image 2 overflow", 1, 4),
                headers: String::new(),
                enqueued_at: Instant::now(),
            },
        ];

        std::thread::scope(|scope| {
            let w1 = Arc::clone(&world);
            let peer = scope.spawn(move || {
                let mut serving1 = dp_ep_vision_serving_rank(&w1, 1, 1, true, true);
                serving1.admission_mode = mode;
                let (tx, rx) = std::sync::mpsc::sync_channel::<Job>(8);
                drop(tx);
                let mut q = crate::admission::Queue::new();
                let hooks = Hooks {
                    world: w1,
                    rank: 1,
                    ordinal: 0,
                    launches: Arc::new(Mutex::new(Vec::new())),
                    prefill_delay: Duration::ZERO,
                    decode_delay: Arc::new(|_| Duration::ZERO),
                    refuse_next_state: std::cell::Cell::new(false),
                    perturbation: None,
                    perturb_calls: std::cell::Cell::new(0),
                    perturb_fired: Arc::new(AtomicBool::new(false)),
                };
                serving1.begin_wave(1);
                sim4::with_hooks(hooks, || {
                    serving1
                        .handle_dp_ep_wave(Vec::new(), &rx, &mut q)
                        .expect("peer dp_ep wave completes");
                });
            });

            let (tx, rx) = std::sync::mpsc::sync_channel::<Job>(8);
            drop(tx);
            let mut q = crate::admission::Queue::new();
            let hooks = Hooks {
                world: Arc::clone(&world),
                rank: 0,
                ordinal: 0,
                launches: Arc::new(Mutex::new(Vec::new())),
                prefill_delay: Duration::ZERO,
                decode_delay: Arc::new(|_| Duration::ZERO),
                refuse_next_state: std::cell::Cell::new(false),
                perturbation: None,
                perturb_calls: std::cell::Cell::new(0),
                perturb_fired: Arc::new(AtomicBool::new(false)),
            };
            serving0.begin_wave(1);
            sim4::with_hooks(hooks, || {
                serving0
                    .handle_dp_ep_wave(batch0, &rx, &mut q)
                    .expect("dp_ep wave completes");
            });
            peer.join().expect("peer rank 1");
        });

        let r1 = crate::serve::tests::read_reply(client1);
        let r2 = crate::serve::tests::read_reply(client2);
        assert!(
            r1.starts_with("HTTP/1.1 200"),
            "first image must pass: {r1}"
        );
        if continuous {
            assert!(
                r2.starts_with("HTTP/1.1 200"),
                "continuous mode must defer and serve overflow initial-wave image: {r2}"
            );
            assert_eq!(serving0.metrics.image_requests, 2);
        } else {
            assert!(
                r2.starts_with("HTTP/1.1 503"),
                "non-continuous wave mode must answer overflow with 503: {r2}"
            );
            assert!(
                r2.contains("feature_slot_capacity"),
                "503 overflow must use typed feature_slot_capacity code: {r2}"
            );
            assert_eq!(serving0.metrics.image_requests, 1);
        }
        assert_eq!(
            serving0.feature_slots.available(),
            1,
            "feature slot pool must return to full capacity after wave"
        );
    }
}

#[test]
fn dp_ep_vision_stages_real_pixel_and_feature_slot_contract_inputs() {
    let mk_input = |name: &str, source: u64| ember_core::ContractInput {
        name: name.to_string(),
        source,
        indexing: ember_core::stage_contract::indexing::SCALAR,
        value_offset: 0,
        padding: 0,
        tensor: None,
    };
    let install_real_vision_bindings = |serving: &mut Serving| {
        const ARENA_NAME: &str = "device-vision-test";
        let plan = serving
            .plan_override
            .as_mut()
            .expect("CPU replay plan_override");
        plan.allocations.push(ember_core::plan::Allocation {
            name: ARENA_NAME.to_string(),
            va: 0x3000_0000,
            size: 64 << 20,
            declared: 64 << 20,
            storage: String::new(),
            extents: 0,
            stored: 0,
            arena: 0,
            memory: ember_core::Memory::Device,
        });
        let mut ensure_buf = |name: &str, dtype: &str, capacity: u64, offset: u64| {
            plan.buffers.retain(|b| b.name != name);
            let elem_bytes = match dtype {
                "float32" | "int32" => 4u64,
                "int64" => 8u64,
                _ => 1u64,
            };
            plan.buffers.push(ember_core::plan::BufferBinding {
                name: name.to_string(),
                capacity,
                dtype: dtype.to_string(),
                shape: vec![capacity / elem_bytes],
                device: Some(ARENA_NAME.to_string()),
                offset: Some(offset),
                arena_selector: None,
            });
        };
        ensure_buf("vision_pixel_values", "float32", 32 << 20, 0);
        ensure_buf("vision_num_patches", "int32", 4, 32 << 20);
        ensure_buf("vision_feature_offset", "int32", 4, (32 << 20) + 64);
        ensure_buf("vision_feature_slot", "int32", 4, (32 << 20) + 128);
        ensure_buf("vision_token_indices", "int32", 16_384, (32 << 20) + 256);

        for g in &mut serving.contracts.model.graphs {
            if g.kind == crate::contract_stage::kind::VISION {
                g.inputs = vec![
                    mk_input("vision_pixel_values", 37),
                    mk_input("vision_num_patches", 37),
                    mk_input("vision_feature_offset", 37),
                    mk_input("vision_feature_slot", 38),
                ];
            } else if matches!(
                g.kind,
                crate::contract_stage::kind::PREFILL
                    | crate::contract_stage::kind::TERMINAL_PREFILL
                    | crate::contract_stage::kind::SCORED_PREFILL
            ) {
                g.inputs.retain(|i| {
                    i.name != "vision_feature_slot" && i.name != "vision_token_indices"
                });
                g.inputs.push(mk_input("vision_feature_slot", 38));
                g.inputs.push(ember_core::ContractInput {
                    indexing: ember_core::stage_contract::indexing::PACKED_TOKEN,
                    padding: -1,
                    ..mk_input("vision_token_indices", 11)
                });
            }
        }
        // Compile the updated contracts and load plan into the stage cache.
        serving.ensure_contract_cache_ready();
    };

    let read_i32_writes = |frame: &ember_core::Frame, buffer: &str| -> Vec<i32> {
        frame
            .writes
            .iter()
            .filter(|w| w.buffer == buffer)
            .map(|w| {
                w.int32s()
                    .expect("int32 write")
                    .first()
                    .copied()
                    .expect("non-empty int32 write")
            })
            .collect()
    };

    let world = dp4_world();
    for speculative_only in [true, false] {
        let mut serving = dp_ep_vision_serving(&world, 4, speculative_only, speculative_only);
        install_real_vision_bindings(&mut serving);

        let (join0, _c0) = raw_join(image_chat_body("Compare both images.", 2, 8));
        let (join1, _c1) = raw_join(image_chat_body("Describe single image.", 1, 8));
        let mut joins = VecDeque::from([join0, join1]);
        let mut lives = Vec::new();
        assert_eq!(
            serving.admit_deferred_dp_ep_joins(&mut joins, &mut lives, &mut Vec::new()),
            2,
            "both image joins must admit (speculative_only={speculative_only})"
        );
        assert_eq!(serving.feature_slots.available(), 2);

        for (lane_idx, expected_images, expected_slot) in [(0usize, 2usize, 0i32), (1, 1, 1)] {
            let lane = &lives[lane_idx];
            assert_eq!(lane.images.len(), expected_images);
            assert_eq!(lane.vision_feature_slot(), i64::from(expected_slot));
            let (frame, reports) = if speculative_only {
                let mtp = lane
                    .mtp_prefill
                    .as_ref()
                    .expect("speculative-only lane stages mtp_prefill");
                (&mtp.frame, &mtp.reports)
            } else {
                let pf = lane.prefill.as_ref().expect("dense lane stages prefill");
                (&pf.frame, &pf.reports)
            };

            let vision_reports: Vec<_> = reports
                .iter()
                .filter(|r| r.graph.starts_with("vision"))
                .collect();
            let prefill_reports: Vec<_> = reports
                .iter()
                .filter(|r| {
                    r.graph.starts_with("prefill") || r.graph.starts_with("terminal_prefill")
                })
                .collect();
            assert_eq!(vision_reports.len(), expected_images);
            assert!(!prefill_reports.is_empty());
            for r in vision_reports.iter().chain(prefill_reports.iter()) {
                assert!(
                    r.skipped.is_empty(),
                    "graph {} must stage all declared vision inputs without skips: {:?}",
                    r.graph,
                    r.skipped
                );
            }

            // Pixel buffers must match the decoded `quad64.png` tensors byte-for-byte.
            let pixel_writes: Vec<&[u8]> = frame
                .writes
                .iter()
                .filter(|w| w.buffer == "vision_pixel_values")
                .map(|w| w.data.as_deref().expect("vision_pixel_values bytes"))
                .collect();
            assert_eq!(pixel_writes.len(), expected_images);
            for (img_idx, img) in lane.images.iter().enumerate() {
                let expected_bytes: Vec<u8> = img
                    .pixel_values
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect();
                assert!(
                    !expected_bytes.is_empty(),
                    "decoded quad64 pixel buffer must be non-empty"
                );
                assert_eq!(
                    pixel_writes[img_idx],
                    expected_bytes.as_slice(),
                    "vision_pixel_values write {img_idx} must match staged pixels verbatim"
                );
            }

            // Patch counts match every decoded image.
            let expected_patches: Vec<i32> = lane
                .images
                .iter()
                .map(|img| img.num_patches as i32)
                .collect();
            assert_eq!(
                read_i32_writes(frame, "vision_num_patches"),
                expected_patches
            );

            // Every `vision*` launch AND every collective prefill launch must bind
            // the lane's exact leased `FeatureSlotPool` slot.
            let expected_slot_writes = vec![expected_slot; expected_images + prefill_reports.len()];
            assert_eq!(
                read_i32_writes(frame, "vision_feature_slot"),
                expected_slot_writes,
                "lane {lane_idx} vision + prefill rungs must all bind leased feature_slot={expected_slot}"
            );

            // Multi-image feature offsets accumulate past earlier images' token spans.
            let mut expected_offsets = Vec::with_capacity(expected_images);
            let mut acc = 0i32;
            for img in &lane.images {
                expected_offsets.push(acc);
                acc += img.image_tokens as i32;
            }
            assert_eq!(
                read_i32_writes(frame, "vision_feature_offset"),
                expected_offsets
            );

            // Collective prefill must stage `vision_token_indices` covering the image tokens.
            let vti_writes: Vec<Vec<i32>> = frame
                .writes
                .iter()
                .filter(|w| w.buffer == "vision_token_indices")
                .map(|w| w.int32s().expect("vision_token_indices int32s").to_vec())
                .collect();
            assert_eq!(vti_writes.len(), prefill_reports.len());
            let non_neg_indices: Vec<i32> = vti_writes
                .iter()
                .flatten()
                .copied()
                .filter(|&v| v >= 0)
                .collect();
            let expected_indices: Vec<i32> = (0..acc).collect();
            assert_eq!(
                non_neg_indices, expected_indices,
                "vision_token_indices must map every staged image token in order"
            );
        }
    }
}

#[test]
fn dp_ep_wait_reason_distinguishes_page_lease_busy_from_feature_slot_capacity() {
    use crate::serve::admit::{AdmitWaitReason, PreparedBatchAdmission, PreparedJoinOutcome};

    let world = dp4_world();
    let mut serving = dp_ep_vision_serving(&world, 2, true, true);
    // Switch to static-slice KV with a tight backed page window so a single live
    // lane occupies all pages and triggers `PagePlacement::Wait`.
    serving.kv_pool = None;
    serving.backed = Some(crate::serve::BackedPages {
        pages: 4,
        page_bytes: 1_024,
    });

    // Admit one text lane to occupy pages 0..4.
    let (text_join, _text_client) = raw_join(text_chat_body("Occupy static KV window.", 8));
    let mut initial_joins = VecDeque::from([text_join]);
    let mut lives = Vec::new();
    assert_eq!(
        serving.admit_deferred_dp_ep_joins(&mut initial_joins, &mut lives, &mut Vec::new()),
        1
    );
    // Ensure the live lane spans the entire 4-page static backing so any
    // subsequent join fits within `backed` but waits on `PagePlacement::Wait`.
    lives[0].resume.page_base = 0;
    lives[0].budget = (serving.page_tokens * 4) as u32;

    // Hold 1 of 2 feature slots externally, leaving 1 slot free.
    let held_slot_0 = serving
        .feature_slots
        .acquire_lease()
        .expect("acquire slot 0");
    assert_eq!(serving.feature_slots.available(), 1);

    // 1. Image join acquires the last free feature slot, then hits
    //    `PagePlacement::Wait`: must report `PageLeaseBusy` (not
    //    `FeatureSlotCapacity`) and release its provisional feature slot lease.
    let (img_join_1, _img_client_1) = raw_join(image_chat_body("Blocked on KV pages.", 1, 8));
    let DeferredDpEpPayload::Raw(row_1) = img_join_1.payload else {
        unreachable!();
    };
    let PreparedJoinOutcome::Prepared(prep_1) = serving.prepare_dp_ep_join(row_1, false) else {
        panic!("expected prepared image join");
    };
    let outcome_1 = serving
        .admit_prepared_dp_ep_join(prep_1, 1, &mut lives, false, false)
        .expect("admit_prepared_dp_ep_join");
    match outcome_1 {
        PreparedBatchAdmission::Wait { reason, .. } => {
            assert_eq!(
                reason,
                AdmitWaitReason::PageLeaseBusy,
                "image join waiting on KV pages must carry PageLeaseBusy"
            );
        }
        other => panic!(
            "expected Wait(PageLeaseBusy), got {:?}",
            std::mem::discriminant(&other)
        ),
    }
    assert_eq!(
        serving.feature_slots.available(),
        1,
        "provisional feature slot lease must be released when KV placement waits"
    );

    // 1b. Driving the same `PagePlacement::Wait` (`PageLeaseBusy`) through
    //     `admit_deferred_dp_ep_joins` while `lives` is non-empty exercises
    //     `deferred_joins.rs:376-404`'s `Wait` arm: the join is re-queued as
    //     `DeferredDpEpPayload::Prepared` (no 503 emitted) and its provisional
    //     feature slot lease is released.
    let (img_join_1b, _img_client_1b) =
        raw_join(image_chat_body("Mid-wave deferred on KV pages.", 1, 8));
    let mut midwave_joins = VecDeque::from([img_join_1b]);
    assert_eq!(
        serving.admit_deferred_dp_ep_joins(&mut midwave_joins, &mut lives, &mut Vec::new()),
        0
    );
    assert_eq!(
        midwave_joins.len(),
        1,
        "PageLeaseBusy with active lanes must re-queue into deferred_joins"
    );
    assert!(
        matches!(
            midwave_joins[0].payload,
            DeferredDpEpPayload::Prepared { .. }
        ),
        "re-queued PageLeaseBusy join must preserve its Prepared payload"
    );
    assert_eq!(
        serving.feature_slots.available(),
        1,
        "provisional feature slot lease must remain released after mid-wave Wait"
    );

    // 2. Hold the remaining feature slot so `available() == 0`:
    //    - A text join waiting on the same occupied KV pages still carries `PageLeaseBusy`.
    //    - An image join blocked before KV placement carries `FeatureSlotCapacity`.
    let held_slot_1 = serving
        .feature_slots
        .acquire_lease()
        .expect("acquire slot 1");
    assert_eq!(serving.feature_slots.available(), 0);

    let (text_join_2, _text_client_2) = raw_join(text_chat_body("Text blocked on KV.", 8));
    let DeferredDpEpPayload::Raw(row_text) = text_join_2.payload else {
        unreachable!();
    };
    let PreparedJoinOutcome::Prepared(prep_text) = serving.prepare_dp_ep_join(row_text, false)
    else {
        panic!("expected prepared text join");
    };
    match serving
        .admit_prepared_dp_ep_join(prep_text, 1, &mut lives, false, false)
        .expect("admit text")
    {
        PreparedBatchAdmission::Wait { reason, .. } => {
            assert_eq!(reason, AdmitWaitReason::PageLeaseBusy);
        }
        _ => panic!("expected Wait(PageLeaseBusy) for text join"),
    }

    let (img_join_2, img_client_2) = raw_join(image_chat_body("Blocked on feature slot.", 1, 8));
    let DeferredDpEpPayload::Raw(row_2) = img_join_2.payload else {
        unreachable!();
    };
    let PreparedJoinOutcome::Prepared(prep_2) = serving.prepare_dp_ep_join(row_2, false) else {
        panic!("expected prepared image join");
    };
    let prep_2_back = match serving
        .admit_prepared_dp_ep_join(prep_2, 1, &mut lives, false, false)
        .expect("admit image")
    {
        PreparedBatchAdmission::Wait { prepared, reason } => {
            assert_eq!(
                reason,
                AdmitWaitReason::FeatureSlotCapacity,
                "exhausted feature slots must carry FeatureSlotCapacity"
            );
            prepared
        }
        _ => panic!("expected Wait(FeatureSlotCapacity)"),
    };

    // 3. When `lives` is empty and an image join waits on `FeatureSlotCapacity`,
    //    `admit_deferred_dp_ep_joins` emits HTTP 503 with `feature_slot_capacity`.
    let mut empty_lives = Vec::new();
    let mut joins = VecDeque::from([DeferredDpEpJoin {
        payload: DeferredDpEpPayload::Prepared {
            join: prep_2_back,
            head_key: None,
        },
        _permit: None,
    }]);
    assert_eq!(
        serving.admit_deferred_dp_ep_joins(&mut joins, &mut empty_lives, &mut Vec::new()),
        0
    );
    let reply = crate::serve::tests::read_reply(img_client_2);
    assert!(reply.starts_with("HTTP/1.1 503"), "{reply}");
    assert!(
        reply.contains("\"code\":\"feature_slot_capacity\""),
        "expected feature_slot_capacity 503 code: {reply}"
    );
    assert!(
        !reply.contains("page_lease_busy"),
        "feature_slot_capacity reply must not report page_lease_busy: {reply}"
    );

    // 4. Symmetric end-to-end `page_lease_busy` 503 with `lives.is_empty()`:
    //    release one feature slot (`available() == 1`), pin all 4 static KV
    //    pages via an in-use cached prefix carrying explicit page IDs `[0..4]`,
    //    and push an image join through `admit_deferred_dp_ep_joins`.
    //
    //    Note: when `lives.is_empty()`, `place_page_window` (`serve/pages.rs:3003`)
    //    intentionally returns `PagePlacement::Fit(0)` rather than `PagePlacement::Wait`
    //    so empty-lives requests never deadlock behind evictable cache entries;
    //    therefore `deferred_joins.rs:387-390` (`AdmitWaitReason::PageLeaseBusy`
    //    with `lives.is_empty()`) is a defensive exhaustive match arm, and the
    //    live empty-lives 503 `page_lease_busy` reply is emitted by
    //    `lease_admission` refusal (`admit.rs:791-807`), dropping the
    //    provisional feature slot lease cleanly without reporting
    //    `feature_slot_capacity`.
    drop(held_slot_1);
    assert_eq!(serving.feature_slots.available(), 1);
    let pinned_tokens = vec![101u32; serving.page_tokens * 4];
    let mut pinned = crate::serve::tests::cached_for(
        serving.prefix_boot.as_ref().expect("prefix boot"),
        &pinned_tokens,
        serving.snapshot_row_lo,
        0,
        4,
    );
    pinned.pages = (0..4_i32).collect();
    pinned.stored_pages = 4;
    pinned.in_use = true;
    serving.cached.push_back(pinned);

    let (img_join_3, img_client_3) =
        raw_join(image_chat_body("Blocked on pinned static KV pages.", 1, 8));
    let mut page_busy_joins = VecDeque::from([img_join_3]);
    assert_eq!(
        serving.admit_deferred_dp_ep_joins(&mut page_busy_joins, &mut empty_lives, &mut Vec::new()),
        0
    );
    let page_busy_reply = crate::serve::tests::read_reply(img_client_3);
    assert!(
        page_busy_reply.starts_with("HTTP/1.1 503"),
        "{page_busy_reply}"
    );
    assert!(
        page_busy_reply.contains("\"code\":\"page_lease_busy\""),
        "expected page_lease_busy 503 code: {page_busy_reply}"
    );
    assert!(
        !page_busy_reply.contains("feature_slot_capacity"),
        "page_lease_busy reply must not report feature_slot_capacity: {page_busy_reply}"
    );
    assert_eq!(
        serving.feature_slots.available(),
        1,
        "provisional feature slot lease must be released on empty-lives page_lease_busy 503"
    );

    drop(held_slot_0);
    assert_eq!(serving.feature_slots.available(), 2);
}

#[test]
fn dp_ep_dual_mode_asymmetric_rank0_image_widens_narrow_peers_without_interleaving() {
    use crate::dual_mode::live::DualModeStepDecision;
    use crate::dual_mode::TransitionReason;

    let world = dp4_world();
    let dm = Arc::new(DualModeWorldState::with_sync(
        DualModePolicy::for_narrow_lanes(4, 4),
        Duration::from_secs(15),
        None,
    ));
    assert_eq!(dm.active_mode(), ExecutionMode::Narrow);

    let mut servings: Vec<Serving> = (0..4)
        .map(|rank| dp_ep_vision_serving_rank(&world, rank, 4, true, true))
        .collect();
    let mut epochs: Vec<dual_mode_step::DualModeEpochState> = (0..4)
        .map(|_| {
            dual_mode_step::DualModeEpochState::new(Arc::clone(&dm), NarrowGraphMenu::default())
        })
        .collect();
    let mut all_lives: Vec<Vec<Live>> = (0..4).map(|_| Vec::new()).collect();
    let mut _clients = Vec::new();

    // Asymmetric arrival: Rank 0 receives an image request while Ranks 1..3
    // receive ordinary text requests while the fleet is still in Narrow mode.
    for rank in 0..4 {
        let body = if rank == 0 {
            image_chat_body("Rank 0 asymmetric image.", 1, 8)
        } else {
            text_chat_body(&format!("Peer rank {rank} narrow text request."), 8)
        };
        let (join, client) = raw_join(body);
        _clients.push(client);
        let mut joins = VecDeque::from([join]);
        assert_eq!(
            servings[rank].admit_deferred_dp_ep_joins(
                &mut joins,
                &mut all_lives[rank],
                &mut Vec::new()
            ),
            1
        );
        servings[rank].begin_wave(1);
    }

    // 1. Before agreement (still Narrow), Rank 0 must defer `vision*` so no
    //    Wide vision graph interleaves with peers' Narrow mode.
    for rank in 0..4 {
        servings[rank]
            .advance_dp_ep_local_rungs_for_mode(&mut all_lives[rank], Some(&epochs[rank]))
            .expect("narrow local rungs");
    }
    assert!(
        world
            .dp_ep_step_telemetry()
            .recent_local_graphs
            .iter()
            .all(|g| !g.starts_with("vision")),
        "Rank 0 must not launch vision* while world is still Narrow: {:?}",
        world.dp_ep_step_telemetry().recent_local_graphs
    );

    // 2. All 4 ranks build real dual-mode reports: Rank 0 sets
    //    `mask_requires_wide = true` with zero `new_joins`, while Ranks 1..3
    //    each offer a Narrow text `new_join` with `mask_requires_wide = false`.
    let mut reports = Vec::with_capacity(4);
    for rank in 0..4 {
        let report = servings[rank]
            .build_dual_mode_report(
                &mut epochs[rank],
                &mut all_lives[rank],
                1,
                true,
                false,
                Vec::new(),
            )
            .expect("build_dual_mode_report");
        if rank == 0 {
            assert!(
                report.mask_requires_wide,
                "Rank 0 image lane must assert mask_requires_wide"
            );
            assert!(
                report.new_joins.is_empty(),
                "Rank 0 image lane must never announce a NarrowJoin"
            );
        } else {
            assert!(
                !report.mask_requires_wide,
                "Peer text rank {rank} must not set mask_requires_wide"
            );
            assert_eq!(
                report.new_joins.len(),
                1,
                "Peer text rank {rank} must attempt to enroll its Narrow text lane"
            );
        }
        reports.push(report);
    }

    // 3. Feed all 4 asymmetric reports into the real 4-rank rendezvous board:
    //    `reports.iter().any(|r| r.mask_requires_wide)` must force
    //    `WidenImmediate` across all 4 ranks rather than mixing Narrow peers
    //    with Rank 0's Wide image lane.
    let decisions: Vec<_> = std::thread::scope(|scope| {
        let handles: Vec<_> = reports
            .into_iter()
            .enumerate()
            .map(|(rank, report)| {
                let dm = Arc::clone(&dm);
                let sync = world.dp_ep_epoch_sync();
                scope.spawn(move || dm.agree_step(rank, report, sync).expect("agree_step"))
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("rank thread"))
            .collect()
    });
    for (rank, dec) in decisions.iter().enumerate() {
        match dec.as_ref() {
            DualModeStepDecision::WidenImmediate { reason, .. } => {
                assert_eq!(
                    *reason,
                    TransitionReason::ToolMaskRequiresWide,
                    "rank {rank} must observe ToolMaskRequiresWide"
                );
            }
            other => panic!("rank {rank} expected WidenImmediate, got {other:?}"),
        }
    }
    assert_eq!(
        dm.active_mode(),
        ExecutionMode::Wide,
        "world must widen atomically on Rank 0's image lane"
    );

    // 4. Now that all 4 ranks are Wide, Rank 0 runs `vision*` rank-locally.
    servings[0]
        .advance_dp_ep_local_rungs_for_mode(&mut all_lives[0], Some(&epochs[0]))
        .expect("wide local rungs");
    assert!(
        world
            .dp_ep_step_telemetry()
            .recent_local_graphs
            .iter()
            .any(|g| g.starts_with("vision")),
        "Rank 0 must execute vision* once world widens to Wide: {:?}",
        world.dp_ep_step_telemetry().recent_local_graphs
    );

    // 5. After Rank 0 releases pixel buffers + feature slot (decoding in Wide)
    //    while peers remain text-only, Rank 0's `had_images` still holds the
    //    world in Wide (`KeepWide`), never narrowing prematurely.
    all_lives[0][0].release_vision_resources();
    let mut wide_reports = Vec::with_capacity(4);
    for rank in 0..4 {
        let report = servings[rank]
            .build_dual_mode_report(
                &mut epochs[rank],
                &mut all_lives[rank],
                1,
                true,
                false,
                Vec::new(),
            )
            .expect("wide report");
        assert_eq!(report.mask_requires_wide, rank == 0);
        wide_reports.push(report);
    }
    let wide_decisions: Vec<_> = std::thread::scope(|scope| {
        let handles: Vec<_> = wide_reports
            .into_iter()
            .enumerate()
            .map(|(rank, report)| {
                let dm = Arc::clone(&dm);
                let sync = world.dp_ep_epoch_sync();
                scope.spawn(move || dm.agree_step(rank, report, sync).expect("wide agree_step"))
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("rank thread"))
            .collect()
    });
    for (rank, dec) in wide_decisions.iter().enumerate() {
        assert!(
            matches!(dec.as_ref(), DualModeStepDecision::RunWideStep { .. }),
            "rank {rank} must stay RunWideStep while Rank 0's decoded image lane is active: {dec:?}"
        );
    }
    assert_eq!(dm.active_mode(), ExecutionMode::Wide);
}
