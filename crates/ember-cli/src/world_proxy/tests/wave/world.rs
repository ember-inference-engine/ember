//! The world-driver tests: rank-zero publication, the abort on a split, and
//! the order of records the driver collects.
use super::*;
#[test]
pub(super) fn identical_rank_bodies_and_record_digests_publish_rank_zero() {
    let ports = [
        fake_rank("{\"choices\":[{\"text\":\" OK\"}]}", "aa"),
        fake_rank("{\"choices\":[{\"text\":\" OK\"}]}", "aa"),
    ];
    let (response, world) = drive(&ports);
    let text = String::from_utf8_lossy(&response);
    assert!(text.starts_with("HTTP/1.1 200"), "{text}");
    assert!(
        text.ends_with("{\"choices\":[{\"text\":\" OK\"}]}"),
        "{text}"
    );
    assert!(world.abort_reason().is_none());
}

/// #464 review 3262, blocker 1: a two-rank world completes several waves with
/// the front's own untagged reads between them. Every successful wave makes
/// the front read `/internal/record` on each rank (`dispatch_wave`'s record
/// witness), and `GET /v1/models`, `GET /` and `GET /metrics` are the other
/// routes it writes untagged to the rank ports. A seam that refuses every
/// untagged row aborts the world on the first cohort and answers those routes
/// 400; the rank dispatch must refuse only the untagged *generation* cohort.
#[test]
pub(super) fn a_two_rank_world_serves_the_fronts_reads_between_waves() {
    let (port0, counts0) = seam_rank("aa");
    let (port1, counts1) = seam_rank("aa");
    let ports = [port0, port1];
    let world = RankWorld::new(world_gpus(2)).unwrap();
    for wave in 0..3 {
        let sink = TestSink::default();
        let item = Incoming {
            stream: ClientStream::Sink(sink.clone()),
            request: Request {
                method: "POST".into(),
                path: "/v1/completions".into(),
                headers: Vec::new(),
                body: b"{\"prompt\":\"hello\"}".to_vec(),
                stream: false,
                body_affinity_hash: None,
                body_content_prefixes: None,
            },
            head_at: Instant::now(),
            _lane: crate::serve::drain::Lane::untracked(),
            capture: None,
        };
        dispatch_wave(vec![item], &ports, &world).expect("wave dispatch");
        let text = String::from_utf8_lossy(&sink.bytes()).to_string();
        assert!(text.starts_with("HTTP/1.1 200"), "wave {wave}: {text}");
        assert!(!text.contains("untagged_cohort"), "wave {wave}: {text}");
        assert!(
            world.abort_reason().is_none(),
            "wave {wave}: {:?}",
            world.abort_reason()
        );
        // The reads the front writes to the rank ports between cohorts.
        for path in ["/v1/models", "/metrics", "/v1/ember/digest"] {
            let response = drive_on(&world, &ports, "GET", path, "");
            let text = String::from_utf8_lossy(&response).to_string();
            assert!(
                text.starts_with("HTTP/1.1 200"),
                "{path} after wave {wave}: {text}"
            );
            assert!(
                !text.contains("untagged_cohort"),
                "{path} after wave {wave}: {text}"
            );
            assert!(
                world.abort_reason().is_none(),
                "{path} after wave {wave}: {:?}",
                world.abort_reason()
            );
        }
        // Removed webui root `/` is answered 404 at the front door with zero rank traffic.
        let root_resp = drive_on(&world, &ports, "GET", "/", "");
        let root_text = String::from_utf8_lossy(&root_resp);
        assert!(
            root_text.starts_with("HTTP/1.1 404 Not Found"),
            "/ after wave {wave}: {root_text}"
        );
        assert!(
            world.abort_reason().is_none(),
            "/ after wave {wave}: {:?}",
            world.abort_reason()
        );
    }
    for (rank, counts) in [counts0, counts1].iter().enumerate() {
        assert_eq!(
            counts.generations.load(Ordering::SeqCst),
            3,
            "rank {rank}: one lane per wave"
        );
        assert_eq!(
            counts.records.load(Ordering::SeqCst),
            3,
            "rank {rank}: the record witness after every wave"
        );
        assert_eq!(
            counts.models.load(Ordering::SeqCst),
            3,
            "rank {rank}: GET /v1/models between every wave"
        );
        assert_eq!(
            counts.digests.load(Ordering::SeqCst),
            usize::from(rank == 0) * 3,
            "rank {rank}: only rank 0 serves the world digest"
        );
        assert_eq!(
            counts.refusals.load(Ordering::SeqCst),
            0,
            "rank {rank}: no untagged row was a cohort"
        );
    }
}

#[test]
pub(super) fn a_multi_token_pending_page_world_publishes_only_on_digest_agreement() {
    // Four same-process ranks run the real contract staging and sampler
    // simulation. Each publishes nine content tokens and a stop id; the
    // front may publish only because every body and record digest agrees.
    let eos = vec![crate::contract_stage::pending_page_cpu::FIRST_TOKEN + 9];
    let ports = [
        sampling_rank(10, eos.clone()),
        sampling_rank(10, eos.clone()),
        sampling_rank(10, eos.clone()),
        sampling_rank(10, eos),
    ];
    let (response, world) = drive(&ports);
    let text = String::from_utf8_lossy(&response);
    assert!(text.starts_with("HTTP/1.1 200"), "{text}");
    assert!(text.contains("\"text\":\"abcdefghi\""), "{text}");
    assert!(text.contains("\"finish_reason\":\"stop\""), "{text}");
    assert!(
        text.contains("\"token_ids\":[66, 67, 68, 69, 70, 71, 72, 73, 74]"),
        "{text}"
    );
    assert!(world.abort_reason().is_none(), "{:?}", world.abort_reason());
}

/// A rank that produced a different multi-token completion revokes the
/// whole world's publication: the front answers the retryable 503 and no
/// model text is published, exactly as it does for a disagreeing one-token
/// body.
#[test]
pub(super) fn a_disagreeing_multi_token_rank_publishes_no_text() {
    let eos = vec![crate::contract_stage::pending_page_cpu::FIRST_TOKEN + 9];
    let ports = [sampling_rank(10, eos.clone()), sampling_rank(10, vec![])];
    let (response, world) = drive(&ports);
    let text = String::from_utf8_lossy(&response);
    assert_retryable_abort(&text);
    assert!(text.contains("rank_world_disagrees"), "{text}");
    assert!(
        !text.contains("abcdefghi"),
        "no model text may be published: {text}"
    );
    assert!(world.abort_reason().is_some());
}

#[test]
pub(super) fn per_request_ids_and_timings_do_not_disagree() {
    let rank0 = "{\"id\":\"cmpl-ember-a1\",\"object\":\"text_completion\",\
                     \"created\":1700000000,\"choices\":[{\"text\":\" OK\"}],\
                     \"usage\":{\"prompt_tokens\":1,\"completion_tokens\":2,\"total_tokens\":3},\
                     \"ember\":{\"replay_seconds\":0.25,\"cached_tokens\":0,\"snapshot_slot\":1,\
                       \"ttft_ms\":12.5,\"itl_ms\":[30.0,31.0]}}";
    let rank1 = "{\"id\":\"cmpl-ember-b2\",\"object\":\"text_completion\",\
                     \"created\":1700000001,\"choices\":[{\"text\":\" OK\"}],\
                     \"usage\":{\"prompt_tokens\":1,\"completion_tokens\":2,\"total_tokens\":3},\
                     \"ember\":{\"replay_seconds\":0.5,\"cached_tokens\":0,\"snapshot_slot\":1,\
                       \"ttft_ms\":13.5,\"itl_ms\":[33.0,34.0]}}";
    let ports = [fake_rank(rank0, "aa"), fake_rank(rank1, "aa")];
    let (response, world) = drive(&ports);
    let text = String::from_utf8_lossy(&response);
    assert!(text.starts_with("HTTP/1.1 200"), "{text}");
    assert!(text.ends_with(rank0), "rank 0's body is published: {text}");
    assert!(world.abort_reason().is_none(), "{:?}", world.abort_reason());
    assert!(!bodies_agree(
        rank0.as_bytes(),
        rank1.replace("\" OK\"", "\" WRONG\"").as_bytes()
    ));
}

pub(super) fn leaked(body: String) -> &'static str {
    Box::leak(body.into_boxed_str())
}

/// The successful body's `ember` block carries the snapshot row and the
/// prefix decision a rank allocated for itself. The world plan owns the
/// answer, usage and cached span; it does not own those two diagnostics.
/// Four ranks whose answers agree must publish, not abort, even when those
/// local fields differ.
#[test]
pub(super) fn per_rank_admission_diagnostics_do_not_disagree() {
    let body = |snapshot: i64, reason: &str| {
        leaked(format!(
            "{{\"id\":\"cmpl-ember-a1\",\"object\":\"text_completion\",\
                 \"created\":1700000000,\"choices\":[{{\"text\":\" OK\"}}],\
                 \"usage\":{{\"prompt_tokens\":1,\"completion_tokens\":2,\"total_tokens\":3}},\
                 \"ember\":{{\"replay_seconds\":0.25,\"cached_tokens\":0,\
                 \"snapshot_slot\":{snapshot},\"ttft_ms\":12.5,\
                 \"prefix\":{{\"decision\":\"miss\",\"reason\":\"{reason}\"}}}}}}"
        ))
    };
    let ports = [
        fake_rank(body(1, "page_window"), "aa"),
        fake_rank(body(2, "identity"), "aa"),
        fake_rank(body(3, "snapshot_capacity"), "aa"),
        fake_rank(body(4, "page_window"), "aa"),
    ];
    let (response, world) = drive(&ports);
    let text = String::from_utf8_lossy(&response);
    assert!(text.starts_with("HTTP/1.1 200"), "{text}");
    assert!(
        text.contains("\"snapshot_slot\":1"),
        "rank 0's body is published: {text}"
    );
    assert!(world.abort_reason().is_none(), "{:?}", world.abort_reason());
}

/// Four ranks refuse the same request for want of KV pages. Each body names
/// its own free count; the refusal is the same world fact. The front must
/// publish rank 0's 503, not abort on the local numbers.
#[test]
pub(super) fn per_rank_pool_refusal_numbers_do_not_disagree() {
    let body = |free: usize| {
        leaked(format!(
            "{{\"error\":{{\"message\":\"kv pool exhausted: the request needs 32 KV page(s), \
                 {free} are free (short by {}); wait for in-flight requests to finish, lower \
                 max_tokens, or raise the pool capacity\",\"type\":\"server_error\",\
                 \"param\":null,\"code\":\"kv_pool_exhausted\"}}}}",
            32 - free
        ))
    };
    let ports = [
        refusal_rank("503 Service Unavailable", body(31), "aa"),
        refusal_rank("503 Service Unavailable", body(30), "aa"),
        refusal_rank("503 Service Unavailable", body(29), "aa"),
        refusal_rank("503 Service Unavailable", body(28), "aa"),
    ];
    let (response, world) = drive(&ports);
    let text = String::from_utf8_lossy(&response);
    assert!(text.starts_with("HTTP/1.1 503"), "{text}");
    assert!(
        text.contains("31 are free"),
        "rank 0's body is published: {text}"
    );
    assert!(world.abort_reason().is_none(), "{:?}", world.abort_reason());
}

/// The Anthropic envelope has no `error.code` and Ollama puts the message
/// under `error`; the typed text prefix is what makes both surfaces agree
/// across ranks.
#[test]
pub(super) fn non_openai_refusal_envelopes_ignore_rank_local_numbers() {
    let anthropic = |free: usize| {
        format!(
            "{{\"type\":\"error\",\"error\":{{\"type\":\"api_error\",\
                 \"message\":\"kv pool exhausted: the request needs 32 KV page(s), {free} are \
                 free (short by {}); retry after in-flight requests finish\"}}}}",
            32 - free
        )
    };
    let ollama = |page: u64| {
        format!(
            "{{\"error\":\"page tag mismatch at row 0 slot 0: page {page} expected tag 6, \
                 found 7; the row was re-leased\"}}"
        )
    };
    assert!(bodies_agree(
        anthropic(31).as_bytes(),
        anthropic(29).as_bytes()
    ));
    assert!(bodies_agree(ollama(40).as_bytes(), ollama(43).as_bytes()));
    let compose = |pinned: usize| {
        format!(
            "{{\"error\":{{\"message\":\"a hit pins {pinned} prefix page(s) but \
                 advertises 4; refusing to stage a short table\",\"type\":\"server_error\",\
                 \"param\":null,\"code\":\"restore_compose\"}}}}"
        )
    };
    assert!(bodies_agree(compose(3).as_bytes(), compose(2).as_bytes()));
    // `stream_options.include_usage` copies the whole `ember` block into
    // the final SSE frame; the same diagnostics must not split a started
    // stream (an abort, because those bytes cannot be retracted).
    let usage_frame = |snapshot: i64, reason: &str| {
        format!(
            "data: {{\"choices\":[],\"ember\":{{\"snapshot_slot\":{snapshot},\
                 \"prefix\":{{\"decision\":\"miss\",\"reason\":\"{reason}\"}}}}}}\n\n\
                 data: [DONE]\n\n"
        )
    };
    assert!(bodies_agree(
        usage_frame(1, "page_window").as_bytes(),
        usage_frame(2, "identity").as_bytes()
    ));
}

/// The page-tag failure names this rank's page id and pool tags. The typed
/// code and the launch row/slot are the world facts; four ranks that hit
/// the same ownership fault must publish one 500, not abort the world.
#[test]
pub(super) fn per_rank_page_tag_numbers_do_not_disagree() {
    let body = |page: u64, tag: u64| {
        leaked(format!(
            "{{\"error\":{{\"message\":\"page tag mismatch at row 0 slot 0: page {page} \
                 expected tag {}, found {}; the row was re-leased\",\"type\":\"server_error\",\
                 \"param\":null,\"code\":\"page_tag_mismatch\"}}}}",
            tag + 1,
            tag + 2
        ))
    };
    let ports = [
        refusal_rank("500 Internal Server Error", body(40, 5), "aa"),
        refusal_rank("500 Internal Server Error", body(41, 6), "aa"),
        refusal_rank("500 Internal Server Error", body(42, 7), "aa"),
        refusal_rank("500 Internal Server Error", body(43, 8), "aa"),
    ];
    let (response, world) = drive(&ports);
    let text = String::from_utf8_lossy(&response);
    assert!(text.starts_with("HTTP/1.1 500"), "{text}");
    assert!(
        text.contains("page 40 expected tag 6, found 7"),
        "rank 0's body is published: {text}"
    );
    assert!(world.abort_reason().is_none(), "{:?}", world.abort_reason());
}
