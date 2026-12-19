use super::*;

#[test]
fn dp_ep_continuous_join_admits_cacheless_internal_self_test_text() {
    for mtp in [false, true] {
        let world = dp4_world();
        world.install_self_test(crate::serve::self_test::SelfTest::test_running());
        let cfg = crate::serve::sim4::sim::SimConfig {
            mtp,
            ..Default::default()
        };
        let mut serving = crate::serve::sim4::sim::sim_serving(&cfg, 0, &world);
        let (conn, _client) = crate::serve::tests::pair();
        let mut joins = VecDeque::from([DeferredDpEpJoin {
            payload: DeferredDpEpPayload::Raw(BatchRow {
                stream: conn.stream,
                method: "POST".into(),
                path: "/v1/chat/completions".into(),
                // Ordinary internal text: no media and no client
                // `ember_test` controls. Explicit sampling keeps SIM4's
                // captured speculative sampler eligible on the MTP arm.
                body: serde_json::to_vec(&serde_json::json!({
                    "model": "self-test",
                    "messages": [{"role": "user", "content": "Reply with one word."}],
                    "max_tokens": 16,
                    "stream": false,
                    "thinking": false,
                    "temperature": 0.0,
                    "top_p": 1.0,
                    "top_k": 0,
                    "min_p": 0.0,
                }))
                .unwrap(),
                headers: String::new(),
                enqueued_at: std::time::Instant::now(),
            }),
            _permit: None,
        }]);
        let mut lives = Vec::new();
        assert_eq!(
            serving.admit_deferred_dp_ep_joins(&mut joins, &mut lives, &mut Vec::new()),
            1
        );
        assert!(joins.is_empty());
        assert_eq!(lives.len(), 1);
        let lane = &lives[0];
        assert_eq!(
            lane.prefix_view,
            Some(PrefixDecisionView {
                decision: "bypass",
                reason: "user_opt_out",
            }),
            "the internal lane must retain the self-test cache bypass"
        );
        if mtp {
            let prefill = lane
                .mtp_prefill
                .as_ref()
                .expect("self-test text must keep the speculative MTP prefill");
            assert_eq!(prefill.cache_boundary, 0);
            assert!(lane.prefill.is_none());
        } else {
            assert!(lane.prefill.is_some());
            assert!(lane.mtp_prefill.is_none());
        }
    }
}

#[test]
fn dp_ep_continuous_join_still_refuses_client_single_path_controls() {
    for controls in [
        serde_json::json!({"session_cache": false}),
        serde_json::json!({"mtp": false}),
    ] {
        let world = dp4_world();
        let cfg = crate::serve::sim4::sim::SimConfig {
            mtp: true,
            allow_test_requests: true,
            ..Default::default()
        };
        let mut serving = crate::serve::sim4::sim::sim_serving(&cfg, 0, &world);
        let (conn, client) = crate::serve::tests::pair();
        let mut joins = VecDeque::from([DeferredDpEpJoin {
            payload: DeferredDpEpPayload::Raw(BatchRow {
                stream: conn.stream,
                method: "POST".into(),
                path: "/v1/chat/completions".into(),
                body: serde_json::to_vec(&serde_json::json!({
                    "messages": [{"role": "user", "content": "ordinary client"}],
                    "max_tokens": 8,
                    "ember_test": controls,
                }))
                .unwrap(),
                headers: String::new(),
                enqueued_at: std::time::Instant::now(),
            }),
            _permit: None,
        }]);
        let mut lives = Vec::new();
        assert_eq!(
            serving.admit_deferred_dp_ep_joins(&mut joins, &mut lives, &mut Vec::new()),
            0
        );
        assert!(lives.is_empty());
        let reply = crate::serve::tests::read_reply(client);
        assert!(reply.starts_with("HTTP/1.1 400"), "{reply}");
        assert!(reply.contains("dp_ep_unsupported_tower"), "{reply}");
    }
}

#[test]
fn dp_ep_continuous_join_admits_internal_self_test_image_on_vision_package() {
    use base64::Engine as _;
    let world = dp4_world();
    world.install_self_test(crate::serve::self_test::SelfTest::test_running());
    let mut serving = crate::serve::tests::replay_dsv41_serving(&[], false);
    serving.world = true;
    serving.test_world = Some(Arc::clone(&world));
    serving.self_test = world.self_test().cloned();
    serving.feature_slots = crate::feature_slots::FeatureSlotPool::new(4);
    serving.contracts.model.vision.feature_slots = 4;
    let png = std::fs::read(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../fixtures/quad64.png"
    ))
    .expect("quad64.png fixture");
    let image = format!(
        "data:image/png;base64,{}",
        base64::engine::general_purpose::STANDARD.encode(png)
    );
    let (conn, _client) = crate::serve::tests::pair();
    let mut joins = VecDeque::from([DeferredDpEpJoin {
        payload: DeferredDpEpPayload::Raw(BatchRow {
            stream: conn.stream,
            method: "POST".into(),
            path: "/v1/chat/completions".into(),
            body: serde_json::to_vec(&serde_json::json!({
                "model": "self-test",
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Describe this image."},
                        {"type": "image_url", "image_url": {"url": image}},
                    ]
                }],
                "max_tokens": 8,
                "stream": false,
                "thinking": false,
            }))
            .unwrap(),
            headers: String::new(),
            enqueued_at: std::time::Instant::now(),
        }),
        _permit: None,
    }]);
    let mut lives = Vec::new();
    assert_eq!(
        serving.admit_deferred_dp_ep_joins(&mut joins, &mut lives, &mut Vec::new()),
        1
    );
    assert!(joins.is_empty());
    assert_eq!(lives.len(), 1);
    let lane = &lives[0];
    assert!(lane.had_images);
    assert_eq!(lane.images.len(), 1);
    assert_eq!(lane.vision_feature_slot(), 0);
    assert_eq!(serving.feature_slots.available(), 3);
    assert!(lane.prefill.is_some());
    assert!(lane
        .prefill
        .as_ref()
        .unwrap()
        .reports
        .iter()
        .any(|r| r.graph.starts_with("vision")));
}

#[test]
fn dp_ep_continuous_join_still_refuses_audio_tower() {
    use base64::Engine as _;
    let world = dp4_world();
    let mut serving = crate::serve::tests::replay_serving(true, &[], false);
    serving.world = true;
    serving.test_world = Some(Arc::clone(&world));
    // Valid 1-second 16 kHz mono PCM16 WAV (audible 440 Hz tone).
    let n_samples = 16_000usize;
    let data_bytes = (n_samples * 2) as u32;
    let mut wav = Vec::with_capacity(44 + data_bytes as usize);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&(16u32).to_le_bytes());
    wav.extend_from_slice(&(1u16).to_le_bytes());
    wav.extend_from_slice(&(1u16).to_le_bytes());
    wav.extend_from_slice(&(16_000u32).to_le_bytes());
    wav.extend_from_slice(&(32_000u32).to_le_bytes());
    wav.extend_from_slice(&(2u16).to_le_bytes());
    wav.extend_from_slice(&(16u16).to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_bytes.to_le_bytes());
    for i in 0..n_samples {
        let phase = (i as f32) * 2.0 * std::f32::consts::PI * 440.0 / 16_000.0;
        let sample = (phase.sin() * 12_000.0) as i16;
        wav.extend_from_slice(&sample.to_le_bytes());
    }
    let audio_b64 = base64::engine::general_purpose::STANDARD.encode(wav);
    let (conn, client) = crate::serve::tests::pair();
    let mut joins = VecDeque::from([DeferredDpEpJoin {
        payload: DeferredDpEpPayload::Raw(BatchRow {
            stream: conn.stream,
            method: "POST".into(),
            path: "/v1/chat/completions".into(),
            body: serde_json::to_vec(&serde_json::json!({
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Transcribe."},
                        {"type": "input_audio", "input_audio": {"data": audio_b64, "format": "wav"}}
                    ]
                }],
                "max_tokens": 8,
            }))
            .unwrap(),
            headers: String::new(),
            enqueued_at: std::time::Instant::now(),
        }),
        _permit: None,
    }]);
    let mut lives = Vec::new();
    assert_eq!(
        serving.admit_deferred_dp_ep_joins(&mut joins, &mut lives, &mut Vec::new()),
        0
    );
    assert!(lives.is_empty());
    let reply = crate::serve::tests::read_reply(client);
    assert!(reply.starts_with("HTTP/1.1 400"), "{reply}");
    assert!(reply.contains("dp_ep_unsupported_tower"), "{reply}");
}
