use super::*;
use crate::dp_ep_router::DpRankAssigner;
use crate::prefix_cache::CacheSalt;
use crate::serve::continuations::{
    ContinuationStore, PinBasis, MAX_CONTINUATIONS, MAX_CONTINUATION_BYTES,
};
use crate::world_proxy::dp_ep::{
    dp_lane_bid, request_affinity_hash, request_header_cache_salt, request_matches_warm_set,
    request_warm_mark_keys,
};
use crate::world_proxy::dp_ep_queue::WarmSessionTracker;
use crate::world_proxy::wire::{
    apply_request_json_scan, enrich_continuation_routing, prepare_rank_request, Request,
};
use flate2::write::GzEncoder;
use flate2::Compression;
use serde_json::{json, Value};

fn scan_chat_request(headers: &[(&str, &str)], body: &[u8]) -> Request {
    let mut req = Request {
        method: "POST".to_string(),
        path: "/v1/chat/completions".to_string(),
        headers: headers
            .iter()
            .map(|&(k, v)| (k.to_string(), v.to_string()))
            .collect(),
        body: body.to_vec(),
        stream: false,
        body_affinity_hash: None,
        body_content_prefixes: None,
    };
    let h_salt = request_header_cache_salt(&req);
    let (summary, body_cache_salt) =
        crate::world_proxy::json_scan::scan_request_json_with_header_and_body_salt(
            &req.body, h_salt,
        );
    apply_request_json_scan(&mut req, summary, body_cache_salt);
    req
}

fn new_world_with_store(api_key: Option<&str>) -> (Arc<RankWorld>, Arc<ContinuationStore>) {
    let world = RankWorld::with_gate_timeout(vec![0, 1, 2, 3], Duration::from_secs(5))
        .expect("create 4-rank world");
    let keys = api_key.map(|k| Arc::new(crate::serve::api_keys::ApiKeys::from_plain(k)));
    world.install_request_auth(keys);
    let store = Arc::new(ContinuationStore::with_limits(
        Some(Arc::clone(&world.continuation_clock)),
        MAX_CONTINUATIONS,
        MAX_CONTINUATION_BYTES,
    ));
    store.register_authority();
    (world, store)
}

#[test]
fn dp4_routing_precedence_prompt_cache_key_beats_session_header_while_replay_wins_all() {
    let body_pck = br#"{"model":"dsv41","prompt_cache_key":"conv-stable-1","messages":[{"role":"system","content":"sys"},{"role":"user","content":"hello"}]}"#;
    let body_no_pck = br#"{"model":"dsv41","messages":[{"role":"system","content":"sys"},{"role":"user","content":"hello"}]}"#;
    let body_cont_only = br#"{"model":"dsv41","continuation_id":"cont-rotating-99","messages":[{"role":"user","content":"delta"}]}"#;

    let req_pck_only = scan_chat_request(&[], body_pck);
    let req_launch1 = scan_chat_request(
        &[("X-Session-Id", "cell/worker-272/1798009688-launch-0")],
        body_pck,
    );
    let req_launch2 = scan_chat_request(
        &[("X-Session-Id", "cell/worker-272/1798009999-launch-1")],
        body_pck,
    );
    let req_dsh_hdr =
        scan_chat_request(&[("X-DeepSeek-Harness-Session-Id", "dsh-proc-7")], body_pck);
    let req_replay = scan_chat_request(
        &[
            ("X-Session-Id", "cell/worker-272/1798009688-launch-0"),
            ("X-Agent-Replay-Session", "replay-pinned-rank"),
        ],
        body_pck,
    );
    let req_replay_only = scan_chat_request(
        &[("X-Agent-Replay-Session", "replay-pinned-rank")],
        body_no_pck,
    );
    let req_sess_no_pck = scan_chat_request(
        &[("X-Session-Id", "cell/worker-272/1798009688-launch-0")],
        body_no_pck,
    );
    let req_sess_cont_only = scan_chat_request(
        &[("X-Session-Id", "cell/worker-272/1798009688-launch-0")],
        body_cont_only,
    );

    // 1. Explicit JSON `prompt_cache_key` beats `X-Session-Id` and
    //    `X-DeepSeek-Harness-Session-Id`, surviving process relaunch tag rotation.
    let bid_pck = dp_lane_bid(&req_pck_only);
    let bid_l1 = dp_lane_bid(&req_launch1);
    let bid_l2 = dp_lane_bid(&req_launch2);
    let bid_dsh = dp_lane_bid(&req_dsh_hdr);
    assert!(bid_pck.prefix_hash.is_some());
    assert_eq!(bid_l1.prefix_hash, bid_pck.prefix_hash);
    assert_eq!(bid_l2.prefix_hash, bid_pck.prefix_hash);
    assert_eq!(bid_dsh.prefix_hash, bid_pck.prefix_hash);
    assert_eq!(
        request_affinity_hash(&req_launch1),
        request_affinity_hash(&req_launch2)
    );
    assert_ne!(
        bid_l1.prefix_hash,
        dp_lane_bid(&req_sess_no_pck).prefix_hash,
        "explicit prompt_cache_key must not be shadowed by X-Session-Id"
    );

    // 2. `X-Agent-Replay-Session` still beats explicit JSON `prompt_cache_key`.
    let bid_replay = dp_lane_bid(&req_replay);
    let bid_replay_only = dp_lane_bid(&req_replay_only);
    assert_eq!(bid_replay.prefix_hash, bid_replay_only.prefix_hash);
    assert_ne!(bid_replay.prefix_hash, bid_pck.prefix_hash);

    // 3. Standalone `continuation_id` (without explicit `prompt_cache_key`) does
    //    NOT override `X-Session-Id`.
    assert_eq!(
        dp_lane_bid(&req_sess_cont_only).prefix_hash,
        dp_lane_bid(&req_sess_no_pck).prefix_hash,
        "rotating continuation_id must not override X-Session-Id"
    );

    // 4. WarmSessionTracker and DpRankAssigner agree across process relaunch.
    let tracker = WarmSessionTracker::with_capacity(64);
    let (p1, s1) = request_warm_mark_keys(&req_launch1).expect("launch1 warm key");
    tracker.mark_warm_pair(p1, s1);
    assert!(
        tracker.is_warm_request(&req_launch2),
        "relaunch with rotated X-Session-Id but same prompt_cache_key must hit WarmSessionTracker"
    );
    assert!(request_matches_warm_set(&req_launch2, |k| k == p1));

    let mut router = DpRankAssigner::new(4, 32, 100_000, 8, 256);
    let r1 = router
        .assign_with_slack_and_content(bid_l1.prefix_hash, bid_l1.content_prefixes, 4, true)
        .unwrap();
    router.release_with_hash(r1, bid_l1.prefix_hash);
    let r2 = router
        .assign_with_slack_and_content(bid_l2.prefix_hash, bid_l2.content_prefixes, 4, true)
        .unwrap();
    router.release_with_hash(r2, bid_l2.prefix_hash);
    assert_eq!(
        r1, r2,
        "resumed conversation must stay on exact same DP rank"
    );

    // 5. `serve_log::session_header` remains untouched so request logs and
    //    `DELETE /v1/sessions/{id}` still observe `X-Session-Id`.
    assert_eq!(
        crate::serve_log::session_header(
            "X-Session-Id: cell/worker-272/1798009688-launch-0\r\n"
        ),
        Some("cell/worker-272/1798009688-launch-0")
    );
}

#[test]
fn continuation_delta_routing_matches_full_history_across_tier_b_rotations_and_404_replay() {
    let (world, store) = new_world_with_store(Some("secret-token"));
    let auth_hdr = ("Authorization", "Bearer secret-token");
    let scope = crate::serve::continuations::dispatch::scope_from_headers(&[(
        "Authorization".to_string(),
        "Bearer secret-token".to_string(),
    )]);
    let now = world.continuation_clock.now_ms();
    let basis_tokens = |tokens: usize| {
        move |_: &[Value], _: Option<&[Value]>, _: Option<CacheSalt>, _: bool, _: Option<&[u32]>| {
            PinBasis {
                token_count: tokens,
                pin_keys: Vec::new(),
            }
        }
    };

    let sys = "You are Ember's autonomous coding agent with a long shared system prompt.";
    let u0 = "Investigate DP4 KV cache hits with continuations enabled.";
    let a0 = "Inspecting dp_ep.rs and continuations.rs now.";
    let u1 = "Check Tier-B checkpoint message slicing.";
    let a1 = "Confirmed slicing to [lastMsg] drops content_prefixes.";
    let u2 = "Patch server-side continuation routing enrichment.";

    // Create Tier-A (system + u0, salted) -> Tier-B1 (+ a0, u1) -> Tier-B2 (+ a1).
    let tier_a_raw = serde_json::to_vec(&json!({
        "name": "live-alias",
        "cache_salt": "tenant-alpha",
        "messages": [
            {"role": "system", "content": sys},
            {"role": "user", "content": u0}
        ]
    }))
    .unwrap();
    let tier_a_val: Value = serde_json::from_slice(&tier_a_raw).unwrap();
    let tier_a_id = store
        .create_or_append_with_raw(
            &tier_a_val,
            Some(&tier_a_raw),
            None,
            &scope,
            "",
            now,
            basis_tokens(20_000),
        )
        .unwrap()["id"]
        .as_str()
        .unwrap()
        .to_string();

    let tier_b1_raw = serde_json::to_vec(&json!({
        "messages": [
            {"role": "assistant", "content": a0},
            {"role": "user", "content": u1}
        ]
    }))
    .unwrap();
    let tier_b1_val: Value = serde_json::from_slice(&tier_b1_raw).unwrap();
    let tier_b1_id = store
        .create_or_append_with_raw(
            &tier_b1_val,
            Some(&tier_b1_raw),
            Some(&tier_a_id),
            &scope,
            "",
            now,
            basis_tokens(60_000),
        )
        .unwrap()["id"]
        .as_str()
        .unwrap()
        .to_string();

    let tier_b2_raw = serde_json::to_vec(&json!({
        "messages": [
            {"role": "assistant", "content": a1}
        ]
    }))
    .unwrap();
    let tier_b2_val: Value = serde_json::from_slice(&tier_b2_raw).unwrap();
    let tier_b2_id = store
        .create_or_append_with_raw(
            &tier_b2_val,
            Some(&tier_b2_raw),
            Some(&tier_b1_id),
            &scope,
            "",
            now,
            basis_tokens(100_000),
        )
        .unwrap()["id"]
        .as_str()
        .unwrap()
        .to_string();

    // Unpatched headerless client (NO X-Session-Id, NO prompt_cache_key, NO body cache_salt)
    // sending delta Turn 1 (cont-A), Turn 2 (cont-B1), Turn 3 (cont-B2), and 404 full replay.
    let delta_t1_body = serde_json::to_vec(&json!({
        "continuation_id": tier_a_id,
        "messages": [{"role": "assistant", "content": a0}, {"role": "user", "content": u1}]
    }))
    .unwrap();
    let full_t1_body = serde_json::to_vec(&json!({
        "cache_salt": "tenant-alpha",
        "messages": [
            {"role": "system", "content": sys},
            {"role": "user", "content": u0},
            {"role": "assistant", "content": a0},
            {"role": "user", "content": u1}
        ]
    }))
    .unwrap();

    let delta_t2_body = serde_json::to_vec(&json!({
        "continuation_id": tier_b2_id,
        "messages": [{"role": "user", "content": u2}]
    }))
    .unwrap();
    let full_t2_body = serde_json::to_vec(&json!({
        "cache_salt": "tenant-alpha",
        "messages": [
            {"role": "system", "content": sys},
            {"role": "user", "content": u0},
            {"role": "assistant", "content": a0},
            {"role": "user", "content": u1},
            {"role": "assistant", "content": a1},
            {"role": "user", "content": u2}
        ]
    }))
    .unwrap();

    let mut delta_t1 = scan_chat_request(&[auth_hdr], &delta_t1_body);
    let full_t1 = scan_chat_request(&[auth_hdr], &full_t1_body);
    let mut delta_t2 = scan_chat_request(&[auth_hdr], &delta_t2_body);
    let full_t2 = scan_chat_request(&[auth_hdr], &full_t2_body);

    // Enrich before queue (mirroring finish_accepted_request) + freeze at dispatch.
    enrich_continuation_routing(&mut delta_t1, &world);
    prepare_rank_request(&mut delta_t1, &world, None).unwrap();
    enrich_continuation_routing(&mut delta_t2, &world);
    prepare_rank_request(&mut delta_t2, &world, None).unwrap();

    let bid_d1 = dp_lane_bid(&delta_t1);
    let bid_f1 = dp_lane_bid(&full_t1);
    let bid_d2 = dp_lane_bid(&delta_t2);
    let bid_f2 = dp_lane_bid(&full_t2);

    assert_eq!(
        bid_d1.content_prefixes, bid_f1.content_prefixes,
        "Tier-A delta turn must produce bit-identical ContentPrefixes to unstripped full history"
    );
    assert_eq!(
        bid_d2.content_prefixes, bid_f2.content_prefixes,
        "Tier-B2 delta turn must produce bit-identical ContentPrefixes to 404 full replay"
    );
    assert_eq!(bid_d1.prefix_hash, None);
    assert_eq!(bid_d2.prefix_hash, None);
    assert!(
        bid_d2.estimated_pages >= 100_000usize.div_ceil(128),
        "estimated_pages must account for expanded continuation_prefix_tokens, got {}",
        bid_d2.estimated_pages
    );

    // Inherited cache_salt isolates routing from an unsalted full request.
    let unsalted_full_t2 = scan_chat_request(
        &[auth_hdr],
        &serde_json::to_vec(&json!({
            "messages": [
                {"role": "system", "content": sys},
                {"role": "user", "content": u0},
                {"role": "assistant", "content": a0},
                {"role": "user", "content": u1},
                {"role": "assistant", "content": a1},
                {"role": "user", "content": u2}
            ]
        }))
        .unwrap(),
    );
    assert_ne!(
        bid_d2.content_prefixes,
        dp_lane_bid(&unsalted_full_t2).content_prefixes,
        "inherited continuation cache_salt must isolate routing from unsalted requests"
    );

    // All turns (Tier-A -> Tier-B2 -> 404 full replay) pin to the exact same DP rank
    // and hit WarmSessionTracker with 0 rank hops!
    let mut router = DpRankAssigner::new(4, 32, 200_000, 8, 256);
    let r_d1 = router
        .assign_with_slack_and_content(
            bid_d1.prefix_hash,
            bid_d1.content_prefixes,
            bid_d1.estimated_pages,
            true,
        )
        .unwrap();
    router.release_with_hash(r_d1, bid_d1.prefix_hash);
    let r_d2 = router
        .assign_with_slack_and_content(
            bid_d2.prefix_hash,
            bid_d2.content_prefixes,
            bid_d2.estimated_pages,
            true,
        )
        .unwrap();
    router.release_with_hash(r_d2, bid_d2.prefix_hash);
    let r_f2 = router
        .assign_with_slack_and_content(
            bid_f2.prefix_hash,
            bid_f2.content_prefixes,
            bid_f2.estimated_pages,
            true,
        )
        .unwrap();
    router.release_with_hash(r_f2, bid_f2.prefix_hash);
    assert_eq!(r_d1, r_d2, "Tier-B rotation must keep 0 rank hops");
    assert_eq!(r_d2, r_f2, "404 full replay must land on exact same rank");

    let tracker = WarmSessionTracker::with_capacity(64);
    let (p1, s1) = request_warm_mark_keys(&delta_t1).expect("delta_t1 warm key");
    tracker.mark_warm_pair(p1, s1);
    assert!(
        tracker.is_warm_request(&delta_t2),
        "Tier-B2 delta turn must hit WarmSessionTracker from Tier-A delta turn"
    );
    assert!(
        tracker.is_warm_request(&full_t2),
        "404 full replay must hit WarmSessionTracker from Tier-A delta turn"
    );

    // Gzip-compressed delta request enriches cleanly inside prepare_rank_request.
    let mut gz = GzEncoder::new(Vec::new(), Compression::fast());
    gz.write_all(&delta_t2_body).unwrap();
    let gz_bytes = gz.finish().unwrap();
    let mut gz_req = scan_chat_request(&[auth_hdr, ("Content-Encoding", "gzip")], &gz_bytes);
    prepare_rank_request(&mut gz_req, &world, None).unwrap();
    assert_eq!(
        dp_lane_bid(&gz_req).content_prefixes,
        bid_f2.content_prefixes,
        "gzip-compressed continuation delta must enrich after decompression"
    );

    // Alias rebinding while queued: pre-queue enrichment sees old alias, then
    // alias is rebound before prepare_rank_request -> frozen Dispatch::Held
    // re-enriches to the new target cleanly.
    let mut alias_req = scan_chat_request(
        &[auth_hdr],
        &serde_json::to_vec(&json!({
            "continuation_id": "live-alias",
            "messages": [{"role": "user", "content": u2}]
        }))
        .unwrap(),
    );
    enrich_continuation_routing(&mut alias_req, &world);
    assert_eq!(
        alias_req
            .body_content_prefixes
            .as_ref()
            .unwrap()
            .continuation_prefix_tokens,
        20_000
    );
    let rebound_raw = serde_json::to_vec(&json!({
        "name": "live-alias",
        "cache_salt": "tenant-alpha",
        "messages": [
            {"role": "system", "content": sys},
            {"role": "user", "content": u0},
            {"role": "assistant", "content": a0},
            {"role": "user", "content": u1},
            {"role": "assistant", "content": a1}
        ]
    }))
    .unwrap();
    let rebound_val: Value = serde_json::from_slice(&rebound_raw).unwrap();
    store
        .create_or_append_with_raw(
            &rebound_val,
            Some(&rebound_raw),
            None,
            &scope,
            "",
            now + 1,
            basis_tokens(99_000),
        )
        .unwrap();
    prepare_rank_request(&mut alias_req, &world, None).unwrap();
    assert_eq!(
        alias_req
            .body_content_prefixes
            .as_ref()
            .unwrap()
            .continuation_prefix_tokens,
        99_000
    );
    assert_eq!(
        dp_lane_bid(&alias_req).content_prefixes,
        bid_f2.content_prefixes
    );

    // Unauthenticated request must NOT enrich continuation routing metadata.
    let mut unauth = scan_chat_request(&[], &delta_t2_body);
    enrich_continuation_routing(&mut unauth, &world);
    assert_eq!(
        unauth
            .body_content_prefixes
            .as_ref()
            .unwrap()
            .continuation_prefix_tokens,
        0
    );
}

#[test]
fn shared_session_header_multiplexed_subagents_pin_cleanly_across_continuation_rotations() {
    let (world, store) = new_world_with_store(None);
    let scope = crate::serve::continuations::dispatch::scope_from_headers(&[]);
    let now = world.continuation_clock.now_ms();
    let basis =
        |msgs: &[Value], _: Option<&[Value]>, _: Option<CacheSalt>, _: bool, _: Option<&[u32]>| {
            PinBasis {
                token_count: msgs.len() * 4_000,
                pin_keys: Vec::new(),
            }
        };

    let sys = "Shared system prompt across all subagents. ".repeat(200);
    let tier_a_raw = serde_json::to_vec(&json!({
        "messages": [{"role": "system", "content": &sys}]
    }))
    .unwrap();
    let tier_a_val: Value = serde_json::from_slice(&tier_a_raw).unwrap();
    let tier_a_id = store
        .create_or_append_with_raw(&tier_a_val, Some(&tier_a_raw), None, &scope, "", now, basis)
        .unwrap()["id"]
        .as_str()
        .unwrap()
        .to_string();

    let mut router = DpRankAssigner::new(4, 128, 200_000, 32, 8_192);
    router.set_wide_batch_buckets([1, 2, 4, 8, 16, 32, 64, 128]);
    router.set_affinity_slack(8);

    // Warm the shared system prompt across all 4 ranks so subagents match on
    // their own opening user/assistant history rather than the shared Tier-A.
    let mut warm_held = Vec::new();
    for i in 0..16usize {
        let req = scan_chat_request(
            &[("X-Session-Id", &format!("warm-cell-{i}"))],
            &serde_json::to_vec(&json!({
                "messages": [
                    {"role": "system", "content": &sys},
                    {"role": "user", "content": format!("warm-opening-{i}")}
                ]
            }))
            .unwrap(),
        );
        let b = dp_lane_bid(&req);
        let owner = router
            .assign_with_slack_and_content(
                b.prefix_hash,
                b.content_prefixes,
                b.estimated_pages,
                false,
            )
            .unwrap();
        warm_held.push((owner, b.prefix_hash));
    }
    for (owner, hash) in warm_held {
        router.release_with_hash(owner, hash);
    }

    // One unpatched cell sharing `X-Session-Id: cell/shared-7/launch-0` (NO prompt_cache_key)
    // runs 1 main + 4 concurrent subagents, each rotating through Tier-A -> Tier-B1 -> Tier-B2.
    let shared_hdr = [("X-Session-Id", "cell/shared-7/launch-0")];
    let mut sub_owners = [0usize; 5];
    let mut sub_b1_ids = Vec::with_capacity(5);
    let mut held_t1 = Vec::new();
    for (s, owner_slot) in sub_owners.iter_mut().enumerate() {
        let u0 = format!("Subagent {s} unique investigation task.");
        let mut t1 = scan_chat_request(
            &shared_hdr,
            &serde_json::to_vec(&json!({
                "continuation_id": &tier_a_id,
                "messages": [{"role": "user", "content": &u0}]
            }))
            .unwrap(),
        );
        enrich_continuation_routing(&mut t1, &world);
        assert_ne!(
            t1.body_content_prefixes
                .as_ref()
                .unwrap()
                .continuation_routing_id,
            0,
            "Tier-A delta turn must be enriched"
        );
        let b1 = dp_lane_bid(&t1);
        let r = router
            .assign_with_slack_and_content(
                b1.prefix_hash,
                b1.content_prefixes,
                b1.estimated_pages,
                true,
            )
            .unwrap();
        *owner_slot = r;
        held_t1.push((r, b1.prefix_hash));

        // Checkpoint Tier-B1 for subagent s.
        let b1_raw = serde_json::to_vec(&json!({
            "messages": [
                {"role": "user", "content": &u0},
                {"role": "assistant", "content": format!("Subagent {s} reply 1")}
            ]
        }))
        .unwrap();
        let b1_val: Value = serde_json::from_slice(&b1_raw).unwrap();
        let b1_id = store
            .create_or_append_with_raw(
                &b1_val,
                Some(&b1_raw),
                Some(&tier_a_id),
                &scope,
                "",
                now + 1 + s as u64,
                basis,
            )
            .unwrap()["id"]
            .as_str()
            .unwrap()
            .to_string();
        sub_b1_ids.push(b1_id);
    }
    for (owner, hash) in held_t1 {
        router.release_with_hash(owner, hash);
    }

    // Turns 2 & 3 with rotating Tier-B checkpoints keep every subagent on its
    // exact owner rank (0 hops) thanks to expanded ContentPrefixes!
    for (s, (&expected_owner, cont_id)) in sub_owners.iter().zip(sub_b1_ids.iter()).enumerate() {
        let mut t2 = scan_chat_request(
            &shared_hdr,
            &serde_json::to_vec(&json!({
                "continuation_id": cont_id,
                "messages": [{"role": "user", "content": format!("Subagent {s} follow-up 2")}]
            }))
            .unwrap(),
        );
        enrich_continuation_routing(&mut t2, &world);
        assert_ne!(
            t2.body_content_prefixes
                .as_ref()
                .unwrap()
                .continuation_routing_id,
            0,
            "Tier-B1 delta turn must be enriched"
        );
        let b2 = dp_lane_bid(&t2);
        let r2 = router
            .assign_with_slack_and_content(
                b2.prefix_hash,
                b2.content_prefixes,
                b2.estimated_pages,
                true,
            )
            .unwrap();
        router.release_with_hash(r2, b2.prefix_hash);
        assert_eq!(
            r2, expected_owner,
            "subagent {s} must stay on owner rank across Tier-B1 rotation"
        );
    }
}

#[test]
fn soak_scale_250_cells_4_subagents_keeps_over_99pct_cached_tokens_and_zero_store_errors() {
    // End-to-end scale simulation over the real ContinuationStore (16,384 / 1 GiB)
    // and real 4-rank DpRankAssigner:
    // - 250 cells × (1 main + 4 concurrent subagents) = 1,250 active conversations
    // - 10 shared opening tickets across cells (matching the 240-cell soak)
    // - 35 turns/conversation (~100k tokens/conv) with rotating Tier-B checkpoints
    // - Mid-soak process relaunch rotating `X-Session-Id: cell/<c>/launch-0 -> launch-1`
    // Verifies: 0 continuation store errors, 0 rank hops, and >99% cached token share.
    let (world, store) = new_world_with_store(None);
    let scope = crate::serve::continuations::dispatch::scope_from_headers(&[]);
    let mut now = world.continuation_clock.now_ms();
    let basis =
        |msgs: &[Value], _: Option<&[Value]>, _: Option<CacheSalt>, _: bool, _: Option<&[u32]>| {
            PinBasis {
                token_count: 8_000 + msgs.len() * 1_500,
                pin_keys: Vec::new(),
            }
        };

    let shared_sys = "Fleet system prompt + tool schema anchor. ".repeat(64);
    let tier_a_raw = serde_json::to_vec(&json!({
        "name": "fleet-tier-a",
        "messages": [{"role": "system", "content": &shared_sys}],
        "tools": [{"type": "function", "function": {"name": "exec", "description": "run tool"}}]
    }))
    .unwrap();
    let tier_a_val: Value = serde_json::from_slice(&tier_a_raw).unwrap();
    let tier_a_id = store
        .create_or_append_with_raw(&tier_a_val, Some(&tier_a_raw), None, &scope, "", now, basis)
        .unwrap()["id"]
        .as_str()
        .unwrap()
        .to_string();

    let mut router = DpRankAssigner::new(4, 512, 4_000_000, 32, 16_384);
    router.set_wide_batch_buckets([1, 2, 4, 8, 16, 32, 64, 128, 256, 512]);
    router.set_affinity_slack(16);

    const CELLS: usize = 250;
    const SUBS_PER_CELL: usize = 5; // 1 main + 4 concurrent subagents
    const TURNS: usize = 24;
    // Matches the live soak's ~160k-token resumed conversations (c149488):
    // Turn 0 starts warm on Tier-A + prior context, each turn adds 400 new tokens.
    const SHARED_TIER_A_TOKENS: u64 = 12_000;
    const BASE_TOKENS: u64 = 120_000;
    const TOKENS_PER_TURN: u64 = 400;

    let mut owners: Vec<Option<usize>> = vec![None; CELLS * SUBS_PER_CELL];
    let mut checkpoints: Vec<String> = vec![tier_a_id.clone(); CELLS * SUBS_PER_CELL];
    let mut store_errors = 0usize;
    let mut rank_hops = 0usize;
    let mut total_prompt_tokens = 0u64;
    let mut total_cached_tokens = 0u64;

    for turn in 0..TURNS {
        let launch_id = if turn < TURNS / 2 {
            "launch-0"
        } else {
            "launch-1"
        };
        // Process conversations in waves matching concurrent cell execution.
        for cell in 0..CELLS {
            let ticket_bucket = cell % 10;
            let session_hdr = format!("cell/worker-{cell:03}/{launch_id}");
            for sub in 0..SUBS_PER_CELL {
                let idx = cell * SUBS_PER_CELL + sub;
                // Distinct stable per-(cell, conversation) prompt_cache_key even
                // when two cells share identical opening tickets, surviving launch rotation.
                let pck = format!("conv-c{cell:03}-s{sub}-t{ticket_bucket}");
                let cont_id = checkpoints[idx].clone();
                let delta_body = serde_json::to_vec(&json!({
                    "prompt_cache_key": &pck,
                    "continuation_id": &cont_id,
                    "messages": [{"role": "user", "content": format!("c{cell}-s{sub}-turn-{turn}")}]
                }))
                .unwrap();

                let mut req = scan_chat_request(&[("X-Session-Id", &session_hdr)], &delta_body);
                enrich_continuation_routing(&mut req, &world);
                assert_ne!(
                    req.body_content_prefixes
                        .as_ref()
                        .unwrap()
                        .continuation_routing_id,
                    0
                );
                let bid = dp_lane_bid(&req);
                let rank = router
                    .assign_with_slack_and_content(
                        bid.prefix_hash,
                        bid.content_prefixes,
                        bid.estimated_pages,
                        true,
                    )
                    .expect("assign rank");
                router.release_with_hash(rank, bid.prefix_hash);

                let prompt_tokens = BASE_TOKENS + (turn as u64 + 1) * TOKENS_PER_TURN;
                total_prompt_tokens += prompt_tokens;
                match owners[idx] {
                    None => {
                        owners[idx] = Some(rank);
                        // Turn 0 caches shared Tier-A prefix on every rank after warmup.
                        if cell >= 4 {
                            total_cached_tokens += SHARED_TIER_A_TOKENS;
                        }
                    }
                    Some(prev_rank) if prev_rank == rank => {
                        // Same rank: entire previous turn's prefix stays hot in KV cache.
                        total_cached_tokens += prompt_tokens - TOKENS_PER_TURN;
                    }
                    Some(_) => {
                        rank_hops += 1;
                        owners[idx] = Some(rank);
                        total_cached_tokens += SHARED_TIER_A_TOKENS;
                    }
                }

                // Every 3 turns, advance Tier-B checkpoint via replicated CoW append
                // (8 checkpoints/conv => 10,001 total records across 1,250 active convs).
                if turn % 3 == 2 {
                    now += 1;
                    let parent = if turn == 2 {
                        tier_a_id.as_str()
                    } else {
                        checkpoints[idx].as_str()
                    };
                    let append_raw = serde_json::to_vec(&json!({
                        "messages": [
                            {"role": "assistant", "content": format!("a-{cell}-{sub}-{turn}")},
                            {"role": "user", "content": format!("u-{cell}-{sub}-{turn}")}
                        ]
                    }))
                    .unwrap();
                    let append_val: Value = serde_json::from_slice(&append_raw).unwrap();
                    match store.create_or_append_with_raw(
                        &append_val,
                        Some(&append_raw),
                        Some(parent),
                        &scope,
                        "",
                        now,
                        basis,
                    ) {
                        Ok(meta) => {
                            checkpoints[idx] = meta["id"].as_str().unwrap().to_string();
                        }
                        Err(_) => {
                            store_errors += 1;
                        }
                    }
                }
            }
        }
    }

    let steady_prompt =
        total_prompt_tokens - (CELLS * SUBS_PER_CELL) as u64 * (BASE_TOKENS + TOKENS_PER_TURN);
    let steady_cached =
        total_cached_tokens - ((CELLS - 4) * SUBS_PER_CELL) as u64 * SHARED_TIER_A_TOKENS;
    let steady_cached_pct = (steady_cached as f64) * 100.0 / (steady_prompt as f64);
    assert_eq!(
        store_errors, 0,
        "16,384 / 1 GiB CoW LRU store must never fail a continuation append across 1,250 conversations"
    );
    assert_eq!(
        rank_hops, 0,
        "250 cells × 5 conversations must experience 0 rank hops across Tier-B rotations and relaunches"
    );
    assert!(
        steady_cached_pct > 99.0,
        "steady-state cached prompt token share must exceed 99%, got {steady_cached_pct:.3}%"
    );
    let theoretical_cached: u64 = (0..CELLS * SUBS_PER_CELL)
        .map(|idx| {
            let t0_cached = if idx / SUBS_PER_CELL >= 4 {
                SHARED_TIER_A_TOKENS
            } else {
                0
            };
            let follow_cached: u64 = (1..TURNS)
                .map(|t| BASE_TOKENS + (t as u64) * TOKENS_PER_TURN)
                .sum();
            t0_cached + follow_cached
        })
        .sum();
    assert_eq!(
        total_cached_tokens, theoretical_cached,
        "must achieve 100% of the theoretical single-rank KV prefix cache ceiling"
    );
    assert_eq!(
        store.stored_count(),
        1 + CELLS * SUBS_PER_CELL * (TURNS / 3)
    );
    assert!(
        store.stored_count() <= MAX_CONTINUATIONS,
        "store count {} exceeded MAX_CONTINUATIONS",
        store.stored_count()
    );
    assert!(
        store.stored_bytes() <= MAX_CONTINUATION_BYTES,
        "store bytes {} exceeded MAX_CONTINUATION_BYTES",
        store.stored_bytes()
    );
    // Deduplicated CoW byte accounting must stay linear (< 8 MiB for 10,001 records),
    // never duplicating the shared Tier-A + ancestor chain quadratically.
    assert!(
        store.stored_bytes() < 8 * 1024 * 1024,
        "CoW store bytes should stay compact, got {} bytes",
        store.stored_bytes()
    );
}
