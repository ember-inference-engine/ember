//! Media publication: tower invalidation, template bypass, deferred media rows, and audio uploads.
use super::*;

#[test]
fn an_inline_tower_invalidates_only_the_queued_text_prefix_hits_it_overwrites() {
    let miss = crate::contract_stage::Resume {
        prefix_len: 0,
        prefix_slot: 0,
        snapshot_slot: 7,
        generation: 11,
        page_base: 0,
    };
    let hit = crate::contract_stage::Resume {
        prefix_len: 32,
        prefix_slot: 4,
        snapshot_slot: 8,
        generation: 12,
        page_base: 240,
    };
    let disjoint = crate::contract_stage::Resume {
        prefix_len: 32,
        prefix_slot: 5,
        snapshot_slot: 9,
        generation: 13,
        page_base: 320,
    };
    let mut resumes = [hit, miss, disjoint];
    let mut calls = 0;
    let mut released = Vec::new();
    // Only the lane whose source the tower window overwrote is repaired.
    let failed = clear_resume_hits_after_tower(&mut resumes, &[true, true, false], |stale| {
        calls += 1;
        released.push(stale.prefix_slot);
        Some(crate::contract_stage::Resume {
            prefix_len: 0,
            prefix_slot: 0,
            snapshot_slot: 40 + calls,
            generation: 20 + calls,
            page_base: 0,
        })
    });
    assert!(failed.is_empty());
    assert_eq!(calls, 1, "only the overwritten hit is reallocated");
    assert_eq!(released, [4], "the stale source lease is released");
    assert_eq!(resumes[0].prefix_len, 0);
    assert_eq!(
        resumes[0].page_base, 0,
        "a tower hit no longer owns its pages"
    );
    assert_eq!(resumes[0].snapshot_slot, 41);
    assert_eq!(resumes[1].snapshot_slot, miss.snapshot_slot);
    assert_eq!(resumes[1].generation, miss.generation);
    assert_eq!(
        (resumes[2].prefix_len, resumes[2].prefix_slot),
        (disjoint.prefix_len, disjoint.prefix_slot),
        "a hit whose stored bytes and state the tower window never touched keeps its resume"
    );
    assert_eq!(resumes[2].snapshot_slot, disjoint.snapshot_slot);
}

/// Review 178 blocking 2, first half: a paged boot must not run the
/// static-slice base-0 tower test over a composed id list. The entry holds
/// ids 0..2 through its own lease, the hit's suffix ids are leased by the
/// lane, and the tower's own lease is disjoint, so no lane is stale. The
/// same fixture is repaired on a static-slice boot, which is why the gate
/// has to be the allocator, not the page ids.
#[test]
fn a_pooled_tower_never_repairs_a_hit_against_a_composed_page_list() {
    let mut entry = cached(&[1u32; 32], 9, 0, 4);
    entry.pages = vec![0, 1];
    entry.stored_pages = 2;
    let entries = std::collections::VecDeque::from([entry]);

    let (hit_conn, _hit_client) = pair();
    let mut hit = test_live(hit_conn);
    hit.resume = crate::contract_stage::Resume {
        prefix_len: 32,
        prefix_slot: 9,
        snapshot_slot: 8,
        generation: 2,
        page_base: 0,
    };
    hit.pages = vec![0, 1, 4, 5];
    let (miss_conn, _miss_client) = pair();
    let mut miss = test_live(miss_conn);
    miss.pages = vec![6, 7];
    let lanes = [hit, miss];

    assert_eq!(
        tower_repair_plan(false, &entries, &lanes, 2),
        vec![(0, 9)],
        "the legacy base-0 hull test sees the stored ids and repairs the hit"
    );
    assert!(
        tower_repair_plan(true, &entries, &lanes, 2).is_empty(),
        "a pooled tower's lease cannot overlap an entry's or a hit's suffix"
    );
}

#[test]
fn a_tower_hit_without_a_free_row_is_refused() {
    let hit = crate::contract_stage::Resume {
        prefix_len: 32,
        prefix_slot: 4,
        snapshot_slot: 8,
        generation: 12,
        page_base: 240,
    };
    let mut resumes = [hit];
    let failed = clear_resume_hits_after_tower(&mut resumes, &[true], |_| None);
    assert_eq!(failed, [0], "an unallocatable replacement names its lane");
    assert_eq!(
        resumes[0].prefix_len, hit.prefix_len,
        "a failed reset keeps the hit visible to the caller's refusal path"
    );
    assert_eq!(resumes[0].prefix_slot, hit.prefix_slot);
    assert_eq!(resumes[0].snapshot_slot, hit.snapshot_slot);
}

#[test]
fn audio_bypasses_the_template_only_through_chat_messages() {
    assert!(audio_requires_template_chat(
        true,
        true,
        "/v1/chat/completions"
    ));
    assert!(audio_requires_template_chat(true, false, "/v1/completions"));
    assert!(!audio_requires_template_chat(
        true,
        false,
        "/v1/chat/completions"
    ));
    assert!(!audio_requires_template_chat(
        false,
        true,
        "/v1/completions"
    ));
}

#[test]
fn images_bypass_the_template_only_through_chat_messages() {
    assert!(images_require_template_chat(
        true,
        true,
        "/v1/chat/completions"
    ));
    assert!(images_require_template_chat(true, false, "/v1/completions"));
    assert!(!images_require_template_chat(
        true,
        false,
        "/v1/chat/completions"
    ));
    assert!(!images_require_template_chat(
        false,
        true,
        "/v1/completions"
    ));
}

#[test]
fn images_on_raw_routes_are_refused_before_any_read() {
    // Both raw routes are refused by `request_images` itself, before it
    // opens a path or decodes base64. The missing path proves the refusal
    // wins over the read error, and the loop drives the production seam
    // `chat_input` calls rather than hand-writing a refusal string.
    let missing = "/no/such/image.png";
    for (req, has_raw_ids, path) in [
        (
            serde_json::json!({"image": missing}),
            false,
            "/v1/completions",
        ),
        (
            serde_json::json!({"image": missing, "prompt": [1, 2, 3]}),
            true,
            "/v1/chat/completions",
        ),
    ] {
        let err = request_images(&req, true, 4, has_raw_ids, path)
            .expect_err("an image on a raw route is refused");
        assert!(
            err.downcast_ref::<ImageRouteRefusal>().is_some(),
            "the typed route refusal precedes the read: {err:#}"
        );
        let (mut conn, client) = pair();
        let mut metrics = Metrics::default();
        reject_chat_input(&mut conn, &mut metrics, &err);
        drop(conn);
        let reply = read_reply(client);
        assert!(status_line(&reply).starts_with("HTTP/1.1 400"), "{reply}");
        let body = json_body(&reply);
        assert_eq!(body["error"]["type"], "invalid_request_error");
        assert_eq!(body["error"]["code"], "invalid_request");
        assert_eq!(
            body["error"]["message"], IMAGE_ROUTE_REQUIRED_MESSAGE,
            "the documented sentence survives safe_request_message"
        );
        assert_eq!(metrics.errors, 1, "the refusal is counted once");
    }
}

#[test]
fn media_pages_invalidate_only_the_entries_they_overwrite() {
    assert_eq!(cache_ownership(false, false), CacheOwnership::TextPrefix);
    assert_eq!(cache_ownership(true, false), CacheOwnership::MediaPages);
    assert_eq!(cache_ownership(false, true), CacheOwnership::MediaPages);
    assert_eq!(cache_ownership(true, true), CacheOwnership::MediaPages);
    let mut entries = std::collections::VecDeque::from([
        cached(&[1, 2, 3], 4, 0, 1),
        cached(&[4, 5, 6], 5, 240, 1),
    ]);
    assert_eq!(
        invalidate_prefix_cache_for_media(&mut entries, 0, 2).unwrap(),
        1,
        "only the entry whose stored page 0 is overwritten is invalidated"
    );
    assert_eq!(entries.len(), 1);
    assert_eq!(
        entries[0].page_base, 240,
        "an entry outside the media window survives"
    );

    // A pinned entry is a live restore source: the media request must be
    // refused rather than write the pages under the reader.
    let mut pinned = std::collections::VecDeque::from([CachedPrefix {
        in_use: true,
        ..cached(&[4, 5, 6], 9, 0, 1)
    }]);
    assert!(invalidate_prefix_cache_for_media(&mut pinned, 0, 2).is_err());
    assert_eq!(pinned.len(), 1, "the pinned entry survives the refusal");
    assert!(pinned[0].in_use);
}

/// The initial-wave route/drain seam `handle_batch` uses (helper-level, not an
/// end-to-end server test): a media POST behind an admitted lane is parked, a GET
/// is not, and the parked row runs only after the lane's release unpins its source
/// entry, so its page-0 cache drop succeeds.
#[test]
fn deferred_wave_holds_a_media_post_until_its_lane_releases_the_prefix_pin() {
    let mut lane = test_live(pair().0);
    lane.resume = crate::contract_stage::Resume {
        prefix_len: 32,
        prefix_slot: 4,
        snapshot_slot: 6,
        generation: 3,
        page_base: 64,
    };
    let lives = [lane];
    let mut entries = std::collections::VecDeque::from([CachedPrefix {
        in_use: true,
        ..cached(&[7, 8], 4, 64, 1)
    }]);
    let mut reserved = std::collections::BTreeSet::from([6i64]);
    let mut wave = DeferredWave::default();
    let mut answered: Vec<String> = Vec::new();

    assert!(
        wave.route(&lives, wave_row("POST", "/v1/responses"))
            .is_none(),
        "a media POST behind an admitted lane must be parked"
    );
    assert_eq!(wave.rows.len(), 1);
    assert!(answered.is_empty(), "parking answers nothing yet");

    let empty_wave_post = wave.route(&[], wave_row("POST", "/v1/responses"));
    assert!(
        empty_wave_post.is_some(),
        "a POST with no admitted lane still answers inline"
    );
    let inline_get = wave
        .route(&lives, wave_row("GET", "/v1/models"))
        .expect("a read-only GET claims no pages and answers inline");
    answered.push(inline_get.1);
    assert_eq!(answered, ["GET"]);
    assert_eq!(
        wave.rows.len(),
        1,
        "the GET is not parked and the media POST still is"
    );

    assert!(
        invalidate_prefix_cache_for_media(&mut entries, 64, 2).is_err(),
        "the lane's admission pin still refuses the media drop"
    );

    release_lease_pairs(&lane_leases(&lives), &mut entries, &mut reserved);
    let error = wave.drain(|(_, method, _, _, _)| {
        assert_eq!(
            invalidate_prefix_cache_for_media(&mut entries, 64, 2)
                .expect("the parked media row ran while its lane still pinned the prefix"),
            1,
            "the released source is the one page range the media write overwrites"
        );
        answered.push(method);
        Ok(())
    });
    assert!(error.is_none(), "every row drained without an error");
    assert_eq!(answered, ["GET", "POST"]);
    assert!(wave.rows.is_empty());
    assert!(
        entries.is_empty(),
        "the drained media row invalidated the one entry it overwrote"
    );
    assert!(
        reserved.is_empty(),
        "the lane release dropped its snapshot reservation"
    );
}

/// A mixed initial wave runs its text rows as lanes and parks the POSTs
/// behind them; parked rows drain in arrival order. "Batchable" is the
/// admitted-lane count, not the path: with no lane admitted a POST answers
/// inline, behind a lane it is deferred until that lane releases its pin.
#[test]
fn a_mixed_wave_defers_media_rows_in_arrival_order_and_runs_text_rows_batchable() {
    // The chat row is the admitted text lane; the media row behind it cannot
    // rewrite page 0 while the lane reads its pinned prefix.
    let lives = [test_live(pair().0)];
    let mut wave = DeferredWave::default();
    assert!(
        wave.route(&lives, wave_row("POST", "/v1/responses"))
            .is_none(),
        "a media POST behind an admitted text lane is parked"
    );
    assert!(
        wave.route(&lives, wave_row("POST", "/v1/chat/completions"))
            .is_none(),
        "a later POST cannot join the running wave either"
    );
    assert_eq!(wave.rows.len(), 2);
    let inline = wave
        .route(&[], wave_row("POST", "/v1/chat/completions"))
        .expect("with no admitted lane a text POST is batchable and answers inline");
    assert_eq!(inline.2, "/v1/chat/completions");

    let mut order = Vec::new();
    let error = wave.drain(|(_, _, path, _, _)| {
        order.push(path);
        Ok(())
    });
    assert!(error.is_none());
    assert_eq!(
        order,
        ["/v1/responses", "/v1/chat/completions"],
        "parked rows drain oldest first"
    );
}

/// A failure is reported once, but it never skips the rows behind it: the
/// abort path's `take` and `run_deferred`'s drain both rely on that.
#[test]
fn deferred_wave_reports_the_first_failure_and_runs_later_rows() {
    let mut wave = DeferredWave::default();
    wave.push(wave_row("POST", "/v1/responses?first"));
    wave.push(wave_row("POST", "/v1/responses?second"));
    let mut ran: Vec<String> = Vec::new();
    let error = wave
        .drain(|(_, method, path, _, _)| {
            ran.push(format!("{method} {path}"));
            if path.ends_with("first") {
                Err(anyhow::anyhow!("first row failed"))
            } else {
                Ok(())
            }
        })
        .expect("the first row's failure is returned");
    assert_eq!(error.to_string(), "first row failed");
    assert_eq!(
        ran,
        ["POST /v1/responses?first", "POST /v1/responses?second"],
        "the failed row does not skip the one behind it"
    );
    assert!(wave.rows.is_empty());
}

#[test]
fn audio_placeholder_lands_in_its_own_user_message() {
    let req = serde_json::json!({
        "messages": [
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "answer"},
            {"role": "user", "content": [
                {"type": "text", "text": "second"},
                {"type": "input_audio", "input_audio": {"data": "x", "format": "wav"}}
            ]}
        ]
    });
    let messages = request_messages_with_audio(&req, "fallback", Some(2), false).expect("messages");
    assert_eq!(messages.len(), 3);
    assert_eq!(messages[0].content, "first");
    assert_eq!(
        messages[2].content,
        format!("second{}", ember_core::chat::AUDIO_PLACEHOLDER)
    );

    let audio_only = serde_json::json!({
        "messages": [{"role": "user", "content": [
            {"type": "input_audio", "input_audio": {"data": "x", "format": "wav"}}
        ]}]
    });
    let messages =
        request_messages_with_audio(&audio_only, "fallback", Some(0), false).expect("messages");
    assert_eq!(messages.len(), 1);
    assert_eq!(messages[0].content, ember_core::chat::AUDIO_PLACEHOLDER);
}

#[test]
fn audio_uploads_are_strictly_gated() {
    let cap = audio_capacity(1_600);
    let wav = audio_wav_pcm(&audible_pcm(1_600), 16_000, 1);
    let good = audio_request(vec![audio_part(&wav, "wav")]);
    assert_eq!(
        request_audio(&good, Some(&cap))
            .unwrap()
            .unwrap()
            .inputs
            .num_tokens,
        3
    );
    assert!(request_audio(&good, None)
        .unwrap_err()
        .to_string()
        .contains("no audio surface"));
    let mut data_url = good.clone();
    let raw = data_url["messages"][0]["content"][0]["input_audio"]["data"]
        .as_str()
        .unwrap();
    data_url["messages"][0]["content"][0]["input_audio"]["data"] =
        serde_json::json!(format!("data:audio/wav;base64,{raw}"));
    assert!(
        request_audio(&data_url, Some(&cap)).unwrap().is_some(),
        "data URL"
    );

    assert!(
        request_audio(&audio_request(vec![audio_part(&wav, "mp3")]), Some(&cap)).is_err(),
        "format"
    );
    let mut bad = good.clone();
    bad["messages"][0]["content"][0]["input_audio"]["data"] = serde_json::json!("!!!not base64!!!");
    assert!(
        request_audio(&bad, Some(&cap))
            .unwrap_err()
            .to_string()
            .contains("base64"),
        "base64"
    );
    assert!(
        request_audio(
            &audio_request(vec![audio_part(&wav, "wav"), audio_part(&wav, "wav")]),
            Some(&cap)
        )
        .is_err(),
        "segment count"
    );
    assert!(
        request_audio(
            &audio_request(vec![audio_part(&audio_wav(17_601, 16_000, 1), "wav")]),
            Some(&cap)
        )
        .is_err(),
        "over cap"
    );
    assert!(
        request_audio(
            &audio_request(vec![audio_part(&audio_wav(1_600, 8_000, 1), "wav")]),
            Some(&cap)
        )
        .is_err(),
        "unsupported rate"
    );
    let mut unknown = cap.clone();
    unknown.version = 2;
    assert!(request_audio(&good, Some(&unknown)).is_err(), "version");
    assert!(
        request_audio(
            &serde_json::json!({"messages": [{"role": "user", "content": "hi"}]}),
            Some(&cap)
        )
        .unwrap()
        .is_none(),
        "text is unchanged"
    );
    assert!(
        request_audio(
            &serde_json::json!({"audio": "not-a-content-part", "messages": []}),
            Some(&cap)
        )
        .is_err(),
        "top-level shape cannot be silently treated as text"
    );
    assert!(
        request_audio(
            &audio_request(vec![serde_json::json!({
                "type": "audio",
                "audio": "x"
            })]),
            Some(&cap)
        )
        .is_err(),
        "unsupported content type"
    );
    assert!(
        request_audio(
            &serde_json::json!({
                "messages": [{"role": "assistant", "content": [audio_part(&wav, "wav")]}]
            }),
            Some(&cap)
        )
        .is_err(),
        "assistant audio"
    );
    let mut extra = audio_part(&wav, "wav");
    extra["foo"] = serde_json::json!(1);
    assert!(
        request_audio(&audio_request(vec![extra]), Some(&cap)).is_err(),
        "unknown part field"
    );
    // The audio front end no longer owns the combination decision: a mixed
    // request parses its one audio segment, and `modality::admit_request`
    // decides whether both surfaces exist. The mixed admission itself is
    // pinned by `modality::tests`.
    let mixed = audio_request(vec![
        audio_part(&wav, "wav"),
        serde_json::json!({"type": "image_url", "image_url": {"url": "x"}}),
    ]);
    assert!(
        request_audio(&mixed, Some(&cap)).unwrap().is_some(),
        "one audio segment in a mixed request still stages"
    );
    assert!(
        crate::modality::admit_request(&mixed, true, true).is_ok(),
        "both surfaces admit the mixed request"
    );
}
