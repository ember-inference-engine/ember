//! A join in the world: the wave's request record, the held-lane
//! retirement, and the abort a panic or gate failure causes.
use super::*;

/// A turn the plan names but this rank does not hold is a typed step
/// failure, not a local skip: a skip would leave the peers waiting at the
/// launch gate for a shape this rank never ran.
#[test]
fn a_planned_turn_the_rank_does_not_hold_fails_the_step() {
    let mut serving = replay_serving(false, &[], false);
    let mut joiner = test_live(pair().0);
    joiner.slot = 5;
    joiner.streaming = false;
    joiner.prefill = Some(Box::new(pending_prefill_ladder(0, 64)));
    let mut joining = vec![joiner];
    let mut lives = vec![test_live(pair().0)];
    let plan = work_plan(vec![planned_turn(6, 0, 64)], Vec::new(), false);
    let error = serving
        .prefill_joiner_turns(&mut joining, &mut lives, &plan, &mut None)
        .expect_err("a turn for an unheld slot is refused");
    assert!(error.to_string().contains("does not stage it"), "{error:#}");
}

/// A dense successor prefetched before a boundary is still in flight when a
/// join announced inside the boundary's blocking world call arrives. The
/// successor must not be discarded: its drain launched it with
/// `extra_steps = 1` on a graph that consumes `request_pending_token`, so
/// its sampler has already advanced the device page while the host's
/// `Live::pending` is one step behind. The joiner's prefill is deferred for
/// one decode step instead; that step drains and commits the prefetch, and
/// the next boundary stages the prefill over an idle stream.
#[test]
fn a_joiner_prefill_waits_for_an_inflight_step_to_be_committed() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let mut serving = replay_serving(false, &[], false);
    let destroys = Arc::new(AtomicUsize::new(0));
    let waits = Arc::new(AtomicUsize::new(0));
    serving.dense_inflight = Some(tag_probe_inflight(
        vec![0],
        vec![1],
        vec![0],
        vec![1],
        Arc::clone(&destroys),
        Arc::clone(&waits),
    ));
    let mut joiner = test_live(pair().0);
    joiner.streaming = false;
    joiner.prefill = Some(Box::new(pending_prefill_ladder(0, 64)));
    let slot = joiner.slot;
    let mut joining = vec![joiner];
    let mut lives = vec![test_live(pair().0)];
    let plan = work_plan(vec![planned_turn(slot, 0, 64)], Vec::new(), false);
    let mut first_error = None;
    serving
        .prefill_joiner_turns(&mut joining, &mut lives, &plan, &mut first_error)
        .expect("a deferred joiner prefill is not an error");
    assert_eq!(
        waits.load(Ordering::SeqCst),
        0,
        "the completed prefetched step is left for the decode step to commit"
    );
    assert_eq!(
        destroys.load(Ordering::SeqCst),
        0,
        "its event still owns the commit the decode step owes it"
    );
    assert!(
        serving.dense_inflight.is_some(),
        "the prefetched step is committed by the next decode, never dropped"
    );
    assert!(
        serving.admission_join_active,
        "the decode step must not prefetch a successor while the join waits"
    );
    assert_eq!(joining.len(), 1, "the joiner waits one decode step");
    assert_eq!(lives.len(), 1, "the decoding lane is untouched");
}

/// Only a prefetch no live lane can read is fenced before a joiner's
/// synchronous prefill copies: every row it wrote belongs to a lane that
/// has already finished, so no later decode can consume it.
#[test]
fn a_joiner_prefill_fences_a_launch_no_live_lane_can_consume() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let mut serving = replay_serving(false, &[], false);
    let destroys = Arc::new(AtomicUsize::new(0));
    let waits = Arc::new(AtomicUsize::new(0));
    serving.dense_inflight = Some(tag_probe_inflight(
        vec![0],
        vec![1],
        vec![0],
        vec![1],
        Arc::clone(&destroys),
        Arc::clone(&waits),
    ));
    let mut joiner = test_live(pair().0);
    joiner.slot = 1;
    joiner.streaming = false;
    joiner.prefill = Some(Box::new(pending_prefill_ladder(0, 64)));
    let slot = joiner.slot;
    let mut joining = vec![joiner];
    let mut lives = Vec::new();
    let plan = work_plan(vec![planned_turn(slot, 0, 64)], Vec::new(), true);
    let mut first_error = None;
    serving
        .prefill_joiner_turns(&mut joining, &mut lives, &plan, &mut first_error)
        .expect("a drained joiner prefill");
    assert_eq!(
        waits.load(Ordering::SeqCst),
        1,
        "a launch with no live row is still waited on before staging over it"
    );
    assert_eq!(destroys.load(Ordering::SeqCst), 1, "its event is released");
    assert!(serving.dense_inflight.is_none());
    assert!(
        lives.is_empty(),
        "a ladder that completed here waits for the next boundary's plan"
    );
    assert_eq!(joining.len(), 1, "the joiner's rungs ran");
    assert!(
        joining[0].prefill.is_none(),
        "the joiner's ladder is exhausted"
    );
    // The next boundary's plan is the first one that can carry a refusal
    // the ladder read back; only after it may the joiner join the decode
    // set.
    let next = work_plan(Vec::new(), vec![slot], true);
    serving
        .prefill_joiner_turns(&mut joining, &mut lives, &next, &mut first_error)
        .expect("the next boundary adopts the completed joiner");
    assert!(joining.is_empty());
    assert_eq!(lives.len(), 1, "the completed joiner joins after the plan");
}

/// A settled rank-local `pending < 0` changes the cohort. On the prefetched
/// path `decode_step` would otherwise return into the drain before the only
/// fingerprint vote, and the drain's successor prefetch launches under
/// `launch_fingerprint`: one rank prefetches N-1 rows under the old N-lane
/// fingerprint while a peer that still holds the lane prefetches N rows
/// under the same one, and the gate cannot see the difference. The reduced
/// shape must be voted before the drain can launch anything.
#[test]
fn a_settled_lane_votes_the_reduced_cohort_before_the_prefetch() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let (first, _first_client) = pair();
    let (second, _second_client) = pair();
    let mut serving = replay_serving(false, &[], false);
    serving
        .plan_override
        .as_mut()
        .expect("replay plan")
        .buffers
        .push(ember_core::plan::BufferBinding {
            name: "request_pending_token".to_string(),
            capacity: 8,
            dtype: "int32".to_string(),
            shape: Vec::new(),
            device: None,
            offset: None,
            arena_selector: None,
        });
    let mut settled = test_live(first);
    settled.slot = 0;
    settled.pending = -1;
    let mut survivor = test_live(second);
    survivor.slot = 1;
    survivor.pending = 7;
    let mut live = vec![settled, survivor];
    serving.launch_fingerprint = Some(
        serving
            .wave_fingerprint(&live)
            .expect("the single path prices its own cover"),
    );
    let destroys = Arc::new(AtomicUsize::new(0));
    let waits = Arc::new(AtomicUsize::new(0));
    serving.dense_inflight = Some(tag_probe_inflight(
        vec![0],
        vec![1],
        vec![0],
        vec![0],
        Arc::clone(&destroys),
        Arc::clone(&waits),
    ));

    let done = serving
        .decode_step(&mut live, 0)
        .expect("one settled lane does not fail the step");
    assert_eq!(
        done.len(),
        1,
        "the settled lane is answered request-locally"
    );
    assert_eq!(live.len(), 1, "its sibling keeps decoding");
    assert_eq!(live[0].slot, 1);
    assert_eq!(
        serving.launch_fingerprint,
        Some(
            serving
                .wave_fingerprint(&live)
                .expect("the reduced cohort prices the same table")
        ),
        "the reduced cohort is voted before the drain's successor prefetch"
    );
    assert_eq!(
        waits.load(Ordering::SeqCst),
        1,
        "the in-flight step the drain owed is waited on"
    );
    assert_eq!(
        serving.metrics.decode_lanes.count, 1,
        "the drained prefetched step is one ember_decode_lanes sample"
    );
    assert_eq!(
        serving.metrics.decode_lanes.sum, 1.0,
        "the sample is the drained launch width"
    );
}

/// Review 526's open blocker, failing before the fix: `handle_batch_inner`
/// runs every decode step with `self.metrics` moved out, and the restored
/// instance merged only `offline_completions`. G0's `ember_decode_lanes` was
/// therefore observed into a temporary and dropped, so the histogram read 0
/// on the production wave/continuous path while `[ step ]` kept counting.
/// One admitted lane through the real wave loop: the step's sample must
/// survive the restore.
#[test]
fn a_wave_keeps_the_decode_lane_sample_its_step_observed() {
    use std::sync::mpsc;

    let (_tokenizer, ids) = replay_tokenizer();
    let tokens: Vec<u32> = ["h", "i"]
        .iter()
        .map(|ch| ids[&ch.chars().next().unwrap()])
        .collect();
    let body = serde_json::to_vec(&serde_json::json!({
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 2,
    }))
    .expect("a chat body");
    let (server, _client) = pair();
    let mut serving = replay_serving(false, &tokens, false);
    serving.scripted_decode = true;
    serving.begin_wave(1);
    let (_tx, work) = mpsc::channel::<Job>();
    let mut queue = crate::admission::Queue::new();
    serving
        .handle_batch(
            vec![crate::serve::BatchRow {
                stream: server.stream,
                method: "POST".to_string(),
                path: "/v1/chat/completions".to_string(),
                body,
                headers: String::new(),
                enqueued_at: std::time::Instant::now(),
            }],
            &work,
            &mut queue,
            None,
        )
        .expect("one lane serves through the wave loop");
    assert!(
        serving.metrics.decode_lanes.count > 0,
        "the wave's decode steps observed no ember_decode_lanes sample: the driver's \
             take/restore discarded them"
    );
    assert_eq!(
        serving.metrics.decode_lanes.sum, serving.metrics.decode_lanes.count as f64,
        "one live lane runs one-lane steps, so every sample is the width 1"
    );
}

/// Rank zero consumes the cache entry prepared on a follower with no local
/// collectors. Whether its messages survive must depend only on the boot.
#[test]
fn follower_batch_prep_retains_payload_for_rank_zero_collectors() {
    let path = "/v1/chat/completions";
    let headers = "x-ember-request-stamp: 1.abcdef\n";
    let body = br#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":2}"#;
    for keep_payload in [false, true] {
        let world = crate::rank_group::RankWorld::for_boot(
            vec![0, 1, 2, 3],
            std::time::Duration::from_secs(5),
            keep_payload,
        )
        .expect("four-rank world");
        let mut follower = replay_serving(false, &[], false);
        follower.world = true;
        follower.rank = 1;
        follower.test_world = Some(Arc::clone(&world));
        pre_prepare_batch_lane_for_cache(&follower, "POST", path, body, headers);

        let crate::rank_group::BatchPrepTicket::Hit(prepared) =
            world.batch_prep().acquire(("1.abcdef".into(), path.into()))
        else {
            panic!("the follower must have published the prepared request");
        };
        let mut leader = replay_serving(false, &[], false);
        leader.world = true;
        leader.test_world = Some(world);
        let (mut conn, _client) = pair();
        let lane = prepare_batch_lane(&mut leader, &mut conn, headers, body, path)
            .expect("rank zero admits the prepared lane");
        assert!(Arc::ptr_eq(&lane.req, &prepared.req));
        if keep_payload {
            assert_eq!(lane.req["messages"][0]["content"], "hi");
        } else {
            assert!(lane.req.get("messages").is_none());
        }
        assert_eq!(lane.req["max_tokens"], 2);
    }
}

/// The wave admission is the path every `--gpus` request takes, and it used to
/// construct its `Live` with `session: None`: the single path read
/// `X-Agent-Replay-Session`, the packed path dropped it, and every live
/// record logged `session: null` (field report). One row through
/// `handle_batch` with the header the agent sends must read the session back
/// from the JSONL record.
#[test]
fn a_wave_lane_records_the_agent_session_header() {
    use std::sync::mpsc;

    let (_tokenizer, ids) = replay_tokenizer();
    let tokens: Vec<u32> = ["h", "i"]
        .iter()
        .map(|ch| ids[&ch.chars().next().unwrap()])
        .collect();
    let body = serde_json::to_vec(&serde_json::json!({
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 2,
    }))
    .expect("a chat body");
    let dir = std::env::temp_dir().join(format!(
        "ember-wave-session-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos())
    ));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let path = dir.join("requests.jsonl");
    let (server, client) = pair();
    let mut serving = replay_serving(false, &tokens, false);
    serving.scripted_decode = true;
    serving.metrics.request_log = Some(std::sync::Arc::new(
        crate::dogfood::RequestLog::for_test(
            &path,
            crate::dogfood::REQUEST_LOG_ROTATE_BYTES,
            "cpu-wave",
        )
        .expect("open request log"),
    ));
    serving.begin_wave(1);
    let (_tx, work) = mpsc::channel::<Job>();
    let mut queue = crate::admission::Queue::new();
    serving
        .handle_batch(
            vec![crate::serve::BatchRow {
                stream: server.stream,
                method: "POST".to_string(),
                path: "/v1/chat/completions".to_string(),
                body,
                headers: "X-Agent-Replay-Session: operator/probe-8e6a\r\n".to_string(),
                enqueued_at: std::time::Instant::now(),
            }],
            &work,
            &mut queue,
            None,
        )
        .expect("one lane serves through the wave loop");
    let _ = read_reply(client);
    let text = std::fs::read_to_string(&path).expect("request log");
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), 1, "one line per finished wave turn: {text}");
    let value: serde_json::Value = serde_json::from_str(lines[0]).expect("JSON line");
    assert_eq!(value["schema"], "ember-request-log/2");
    assert_eq!(value["host"], "cpu-wave");
    assert_eq!(
        value["session"], "operator/probe-8e6a",
        "the wave path must carry the client's session header into the record: {text}"
    );
    // The wave lane records what the row asked for, like the single path.
    assert_eq!(value["api"], "openai-chat");
    assert_eq!(value["max_tokens"], 2);
    assert_eq!(value["stream"], false);
    assert_eq!(value["tools_declared"], 0);
    std::fs::remove_dir_all(dir).ok();
}

/// The wave driver's round seam emits exactly one line per decode step, with
/// the round's lane set and its own span. The scripted step stands in for the
/// device launch, so the per-lane rows stay at zero; this pins the wiring, not
/// a measurement.
#[test]
fn a_wave_step_emits_one_world_round_line() {
    use std::sync::mpsc;

    let (_tokenizer, ids) = replay_tokenizer();
    let tokens: Vec<u32> = ["h", "i"]
        .iter()
        .map(|ch| ids[&ch.chars().next().unwrap()])
        .collect();
    let body = serde_json::to_vec(&serde_json::json!({
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 3,
    }))
    .expect("a chat body");
    let (server, _client) = pair();
    let mut serving = replay_serving(false, &tokens, false);
    serving.scripted_decode = true;
    serving.round_trace = Some(crate::serve::WorldRoundTrace::default());
    serving.begin_wave(1);
    let (_tx, work) = mpsc::channel::<Job>();
    let mut queue = crate::admission::Queue::new();
    serving
        .handle_batch(
            vec![crate::serve::BatchRow {
                stream: server.stream,
                method: "POST".to_string(),
                path: "/v1/chat/completions".to_string(),
                body,
                headers: String::new(),
                enqueued_at: std::time::Instant::now(),
            }],
            &work,
            &mut queue,
            None,
        )
        .expect("one lane serves through the wave loop");
    let line = crate::serve::round_trace::take_last_round_line()
        .expect("the wave's last step emitted a round line");
    assert!(line.starts_with("[ round ] rank 0 wave 1 step "), "{line}");
    assert!(line.contains(" lanes 1 arm dense "), "{line}");
    assert!(line.contains(" lane 0 0/0/0"), "{line}");
    assert!(line.contains(" gap_cold="), "{line}");
}

/// A request the dispatch loop serves on the single path
/// (`jobs.len() == 1`, no world) publishes exactly one `[ request ]` line
/// and one set of per-request histograms, buffered or streamed.
///
/// The pre-fix path answered and counted the prompt but wrote neither the
/// line nor `ember_request_*`; a buffered request also never started the
/// lane clock, so `ember_time_to_first_token_seconds_count` stayed 0. The
/// assertions below fail on that body and fail again on a duplicate
/// publish, which is what makes this the regression for #620's live run.
#[test]
fn a_single_row_dispatch_publishes_one_request_line_and_counters() {
    fn fields(line: &str) -> std::collections::BTreeMap<&str, &str> {
        let rest = line.strip_prefix("[ request ] ").expect("the record tag");
        let tokens: Vec<&str> = rest.split_whitespace().collect();
        assert_eq!(tokens.len() % 2, 0, "key/value pairs: {line}");
        tokens.chunks(2).map(|pair| (pair[0], pair[1])).collect()
    }

    let (_tokenizer, ids) = replay_tokenizer();
    let tokens: Vec<u32> = ["h", "i"]
        .iter()
        .map(|ch| ids[&ch.chars().next().unwrap()])
        .collect();
    let mut serving = replay_serving(false, &tokens, false);
    // The front stamped this row a quarter second before the dispatch ran,
    // so the queue wait is separable from a zero/missing stamp.
    let started = std::time::Instant::now();
    let arrived = started - Duration::from_millis(250);
    let mut seen_ids = std::collections::BTreeSet::new();
    let mut ttft_seen = 0.0f64;
    for (index, streamed) in [false, true].into_iter().enumerate() {
        let mut body = serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 3,
        });
        if streamed {
            body["stream"] = serde_json::json!(true);
        }
        let requests = index as u64 + 1;
        let (server, client) = pair();
        let _clock = sample_clock::install(started, Duration::from_millis(20));
        serving
            .handle(
                server.stream,
                "POST".to_string(),
                "/v1/chat/completions".to_string(),
                serde_json::to_vec(&body).expect("a chat body"),
                String::new(),
                Some(arrived),
            )
            .expect("the single path serves");
        let reply = read_reply(client);
        assert!(
            streamed || reply.starts_with("HTTP/1.1 200"),
            "a buffered answer: {reply}"
        );
        let line = crate::serve_log::take_last_request_line()
            .expect("a finished single-path request emits one line");
        let field = fields(&line);
        assert_eq!(field["rank"], "0");
        assert!(
            seen_ids.insert(field["id"].to_string()),
            "one id per request"
        );
        assert_eq!(field["out"], "2", "the scripted answer: {line}");
        assert_eq!(field["widths"], "1-1", "one decoded lane: {line}");
        assert_eq!(field["queue_us"], "250000", "front to admission: {line}");
        assert_eq!(
            field["ttft_us"], "20000",
            "admission to first token: {line}"
        );
        // One line per request, and the counters name the same request: a
        // duplicate publish, a missing sample or a second clock shows up
        // here. The TTFT histogram observes the same microsecond value the
        // line prints.
        assert_eq!(serving.metrics.requests, requests);
        assert_eq!(serving.metrics.time_to_first_token_seconds.count, requests);
        assert_eq!(serving.metrics.request_cached_tokens.count, requests);
        assert_eq!(serving.metrics.request_queue_wait_seconds.count, requests);
        assert_eq!(serving.metrics.request_prefill_seconds.count, requests);
        ttft_seen += field["ttft_us"].parse::<u64>().expect("ttft_us") as f64 / 1e6;
        let sum = serving.metrics.time_to_first_token_seconds.sum;
        assert_eq!(
            sum, ttft_seen,
            "the TTFT histogram observes the logged spans"
        );
    }
}

/// The optional counts-only log and the private journal independently record
/// the same outcome and request ID from the single-path handler.
#[test]
fn the_request_log_records_a_finished_single_path_turn() {
    let (_tokenizer, ids) = replay_tokenizer();
    let tokens: Vec<u32> = ["h", "i"]
        .iter()
        .map(|ch| ids[&ch.chars().next().unwrap()])
        .collect();
    let mut serving = replay_serving(false, &tokens, false);
    let dir = std::env::temp_dir().join(format!(
        "ember-request-log-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos())
    ));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let path = dir.join("requests.jsonl");
    serving.metrics.journal = Some(std::sync::Arc::new(
        journal::Journal::open_in(&dir).unwrap(),
    ));
    serving.metrics.request_log = Some(std::sync::Arc::new(
        crate::dogfood::RequestLog::for_test(
            &path,
            crate::dogfood::REQUEST_LOG_ROTATE_BYTES,
            "cpu-test",
        )
        .expect("open request log"),
    ));
    let body = serde_json::json!({
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 3,
    });
    let (server, client) = pair();
    serving
        .handle(
            server.stream,
            "POST".to_string(),
            "/v1/chat/completions".to_string(),
            serde_json::to_vec(&body).expect("chat body"),
            "X-Agent-Replay-Session: sess-9\r\nAuthorization: Bearer journal-key\r\n".to_string(),
            Some(std::time::Instant::now()),
        )
        .expect("the single path serves");
    let wire = read_reply(client);
    let client_reply: serde_json::Value =
        serde_json::from_str(wire.split_once("\r\n\r\n").expect("HTTP reply body").1)
            .expect("client receives a Chat Completions object");
    let text = std::fs::read_to_string(&path).expect("request log");
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), 1, "one line per finished turn: {text}");
    let value: serde_json::Value = serde_json::from_str(lines[0]).expect("JSON line");
    assert_eq!(value["schema"], "ember-request-log/2");
    assert_eq!(value["host"], "cpu-test");
    assert_eq!(value["session"], "sess-9");
    assert_eq!(value["model"], "replay-model");
    assert_eq!(value["status"], 200);
    assert_eq!(value["finish_reason"], "length");
    assert_eq!(value["completion_tokens"], 2);
    assert!(value["prompt_tokens"].as_u64().expect("prompt") > 0);
    assert_eq!(
        value["prefilled_tokens"].as_u64().expect("prefilled"),
        value["prompt_tokens"].as_u64().expect("prompt")
            - value["cached_tokens"].as_u64().expect("cached")
    );
    assert_eq!(value["lanes_at_finish"], 1);
    assert!(value["ttft_ms"].as_f64().expect("ttft") >= 0.0);
    assert!(value.get("tool_calls").is_some(), "tool fields are present");
    // The requested shape is flattened into the record; the body asked for 3
    // tokens, buffered, with no tools, sampling, stops or thinking.
    assert_eq!(value["api"], "openai-chat");
    assert_eq!(value["max_tokens"], 3);
    assert_eq!(value["stream"], false);
    assert_eq!(value["ignore_eos"], false);
    assert!(value["temperature"].is_null());
    assert!(value["top_p"].is_null());
    assert_eq!(value["tools_declared"], 0);
    assert!(value["tool_choice"].is_null());
    assert_eq!(value["thinking"], false);
    assert_eq!(value["stop_sequences"], 0);
    drop(serving);
    let mut summaries = Vec::new();
    let mut captured = (0, 0);
    for entry in std::fs::read_dir(dir.join("ember-request-records")).unwrap() {
        let rows = std::fs::read_to_string(entry.unwrap().path()).unwrap();
        assert!(!rows.contains("journal-key"));
        for line in rows.lines() {
            let row: serde_json::Value = serde_json::from_str(line).unwrap();
            if row["kind"] == "body" {
                captured.0 += 1;
                assert_eq!(row["data"]["request_id"], value["request_id"]);
                assert_eq!(
                    serde_json::from_str::<serde_json::Value>(
                        row["data"]["body"].as_str().unwrap()
                    )
                    .unwrap(),
                    body
                );
            } else if row["kind"] == "reply" {
                captured.1 += 1;
                assert_eq!(row["data"]["request_id"], value["request_id"]);
                assert_eq!(row["data"]["wire"], wire);
            }
            if row["kind"] == "request" {
                summaries.push(row);
            }
        }
    }
    assert_eq!(captured, (1, 1));
    let [row] = summaries.as_slice() else {
        panic!("expected one request summary, found {}", summaries.len());
    };
    let summary = &row["data"];
    assert!(client_reply["id"].as_str().is_some_and(|id| !id.is_empty()));
    assert_eq!(summary["request_id"], client_reply["id"]);
    assert_eq!(summary["request_id"], value["request_id"]);
    assert_eq!(summary["finish_reason"], "length");
    assert_eq!(summary["completion_tokens"], 2);
    assert_eq!(summary["prefilled_tokens"], value["prefilled_tokens"]);
    assert_eq!(summary["session"], "sess-9");
    assert_eq!(summary["stream_cut"], false);
    std::fs::remove_dir_all(dir).ok();
}

/// Every `--gpus` boot is a world: the public front stamps every request with
/// `X-Ember-Wave-*` and the lanes are served by `handle_batch`, not the
/// untagged loop. The capture call used to sit in the untagged loop only, so
/// the builder's world boot wrote 1,498 request-log records and zero capture
/// files. The wave's own serving path must offer the body to the collector.
#[test]
fn a_world_wave_captures_the_replayable_chat_body() {
    use std::sync::mpsc;

    let (_tokenizer, ids) = replay_tokenizer();
    let tokens: Vec<u32> = ["h", "i"]
        .iter()
        .map(|ch| ids[&ch.chars().next().unwrap()])
        .collect();
    let body = serde_json::to_vec(&serde_json::json!({
        "messages": [
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": "hi"},
        ],
        "max_tokens": 2,
        "temperature": 0.7,
    }))
    .expect("a chat body");
    let dir = std::env::temp_dir().join(format!(
        "ember-wave-capture-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos())
    ));
    let mut serving = replay_serving(false, &tokens, false);
    serving.scripted_decode = true;
    serving.capture = Some(
        crate::dogfood::RequestCapture::open(&dir, crate::dogfood::CAPTURE_DEFAULT_BYTES)
            .expect("open capture")
            .into(),
    );
    serving.begin_wave(1);
    let (server, _client) = pair();
    let (_tx, work) = mpsc::channel::<Job>();
    let mut queue = crate::admission::Queue::new();
    serving
        .handle_batch(
            vec![crate::serve::BatchRow {
                stream: server.stream,
                method: "POST".to_string(),
                path: "/v1/chat/completions".to_string(),
                body,
                headers: "X-Ember-Wave-Id: 1\r\nX-Ember-Wave-Lane: 0\r\n\
                          X-Ember-Wave-Lanes: 1\r\nX-Agent-Replay-Session: cell-7\r\n"
                    .to_string(),
                enqueued_at: std::time::Instant::now(),
            }],
            &work,
            &mut queue,
            None,
        )
        .expect("the wave serves");
    // The installed world keeps its own strong reference across rank teardown.
    // The trace must be complete before process exit, not just on final Arc drop.
    let _world_capture = serving.capture.clone().expect("capture collector");
    drop(serving);

    let files: Vec<std::path::PathBuf> = std::fs::read_dir(&dir)
        .expect("capture dir")
        .map(|entry| entry.expect("entry").path())
        .collect();
    let name = files
        .first()
        .and_then(|path| path.file_name())
        .map(|name| name.to_str().unwrap().to_string());
    // Read the artefact, then drop the tree before any assertion: a failing
    // assertion must not leave `ember-wave-capture-*` under the temp dir.
    let trace: Option<serde_json::Value> = files.first().map(|path| {
        let file = std::fs::File::open(path).expect("trace file");
        let mut decoder = flate2::read::GzDecoder::new(file);
        serde_json::from_reader(&mut decoder).expect("gzip JSON trace")
    });
    std::fs::remove_dir_all(&dir).ok();
    assert_eq!(files.len(), 1, "one trace for one wave lane: {files:?}");
    assert_eq!(
        name.as_deref(),
        Some("capture-000001.json.gz"),
        "the name replay.py's directory glob loads"
    );
    let trace = trace.expect("one trace");
    assert_eq!(trace["schema"], "ember-agent-replay/1");
    assert_eq!(trace["source"]["harness"], "ember-capture");
    assert_eq!(trace["source"]["session"], "cell-7");
    assert_eq!(trace["source"]["model"], "replay-model");
    assert_eq!(trace["turns"][0]["max_tokens"], 2);
    assert_eq!(trace["turns"][0]["messages"].as_array().unwrap().len(), 2);
    assert_eq!(trace["turns"][0]["messages"][0]["role"], "system");
    assert!(
        trace["request"].as_object().unwrap().is_empty(),
        "sampling stays request-owned, not copied into the trace"
    );
}

/// A lane that arrives while a wave is decoding is admitted at a decode
/// boundary, not in the wave's initial cohort, so the cohort's capture call
/// never sees it. The `--gpus` digest counts those `lanes_at_admission > 1`
/// joins; before the join seams were covered a boot wrote the cohort's trace
/// and silently dropped every joiner.
#[test]
fn a_world_join_captures_its_own_body() {
    use std::sync::mpsc;

    const BUDGET: u32 = 2;

    let (_tokenizer, ids) = replay_tokenizer();
    let tokens: Vec<u32> = ["h", "i"]
        .iter()
        .map(|ch| ids[&ch.chars().next().unwrap()])
        .collect();
    let cohort_body = serde_json::to_vec(&serde_json::json!({
        "messages": [{"role": "user", "content": "cohort"}],
        "max_tokens": BUDGET,
    }))
    .expect("a cohort body");
    let join_body = serde_json::to_vec(&serde_json::json!({
        "messages": [{"role": "user", "content": "joiner"}],
        "max_tokens": BUDGET,
    }))
    .expect("a join body");
    let dir = std::env::temp_dir().join(format!(
        "ember-join-capture-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos())
    ));
    let admission =
        crate::continuous::WorldAdmission::with_timeout(1, std::time::Duration::from_secs(10));
    admission
        .announce_initial(1, 1, &[false])
        .expect("initial wave announced");
    admission.enter_wave(0, 1).expect("rank enters wave 1");
    admission.set_live(0, 1);
    let world =
        crate::rank_group::RankWorld::with_gate_timeout(vec![0], std::time::Duration::from_secs(5))
            .expect("a one-rank test world");

    // The join is in the rank's reader channel before the wave starts, so the
    // first decode boundary finds it in `held` and admits it there.
    let (join_server, join_client) = pair();
    let (work_tx, work) = mpsc::channel::<Job>();
    work_tx
        .send(Job {
            stream: join_server.stream,
            request: Some((
                "POST".to_string(),
                "/v1/chat/completions".to_string(),
                join_body,
                "X-Agent-Replay-Session: join-9\r\n".to_string(),
            )),
            enqueued_at: std::time::Instant::now(),
            wave: Some(WaveTag {
                id: 2,
                lane: 0,
                lanes: 1,
            }),
            wave_checked: true,
            permit: None,
        })
        .expect("the join queues");
    drop(work_tx);
    assert!(
        admission.announce_join(2, 1, &[false]),
        "one live lane, so the second cohort joins the running wave"
    );
    let (cohort_server, _cohort_client) = pair();
    let mut serving = replay_serving(false, &tokens, false);
    serving.scripted_decode = true;
    serving.max_batch = 2;
    serving.world = true;
    serving.rank = 0;
    serving.test_world = Some(world);
    serving.admission_mode = crate::continuous::AdmissionMode::Continuous;
    serving.capture = Some(
        crate::dogfood::RequestCapture::open(&dir, crate::dogfood::CAPTURE_DEFAULT_BYTES)
            .expect("open capture")
            .into(),
    );
    serving.begin_wave(1);
    let ctx = WaveAdmissionContext {
        admission: &admission,
        rank: 0,
        wave: 1,
    };
    let mut queue = crate::admission::Queue::new();
    serving
        .handle_batch(
            vec![crate::serve::BatchRow {
                stream: cohort_server.stream,
                method: "POST".to_string(),
                path: "/v1/chat/completions".to_string(),
                body: cohort_body,
                headers: "X-Ember-Wave-Id: 1\r\nX-Ember-Wave-Lane: 0\r\n\
                          X-Ember-Wave-Lanes: 1\r\nX-Agent-Replay-Session: cell-7\r\n"
                    .to_string(),
                enqueued_at: std::time::Instant::now(),
            }],
            &work,
            &mut queue,
            Some(&ctx),
        )
        .expect("the world wave serves");
    admission.leave_wave(0, 1).expect("rank leaves the wave");
    let join_reply = read_reply(join_client);
    assert!(join_reply.starts_with("HTTP/1.1 200"), "{join_reply}");
    serving.capture.as_ref().expect("capture collector").flush();

    let mut files: Vec<std::path::PathBuf> = std::fs::read_dir(&dir)
        .expect("capture dir")
        .map(|entry| entry.expect("entry").path())
        .collect();
    files.sort();
    let names: Vec<String> = files
        .iter()
        .map(|path| path.file_name().unwrap().to_str().unwrap().to_string())
        .collect();
    let traces: Vec<serde_json::Value> = files
        .iter()
        .map(|path| {
            let file = std::fs::File::open(path).expect("trace file");
            let mut decoder = flate2::read::GzDecoder::new(file);
            serde_json::from_reader(&mut decoder).expect("gzip JSON trace")
        })
        .collect();
    std::fs::remove_dir_all(&dir).ok();

    assert_eq!(
        names,
        ["capture-000001.json.gz", "capture-000002.json.gz"],
        "the cohort and the mid-wave join each write one trace"
    );
    let sessions: Vec<&str> = traces
        .iter()
        .map(|trace| trace["source"]["session"].as_str().unwrap_or(""))
        .collect();
    assert_eq!(sessions, ["cell-7", "join-9"], "one trace per served lane");
    for trace in &traces {
        assert_eq!(trace["schema"], "ember-agent-replay/1");
        assert_eq!(trace["source"]["harness"], "ember-capture");
        assert_eq!(trace["source"]["model"], "replay-model");
        assert_eq!(trace["turns"][0]["max_tokens"], BUDGET);
    }
    let join = traces
        .iter()
        .find(|trace| trace["source"]["session"] == "join-9")
        .expect("the join's own trace");
    assert_eq!(join["turns"][0]["messages"][0]["content"], "joiner");
}

/// The template single path (`--contract` off) publishes the same record
/// for a buffered answer: the TTFT and inter-token observations come from
/// the line's own clock, not from the streaming arm. Before the fix the
/// buffered arm printed `ttft_us > 0` while
/// `ember_time_to_first_token_seconds_count` stayed 0.
#[test]
fn a_template_boot_buffered_answer_publishes_the_request_timing() {
    let (_tokenizer, ids) = replay_tokenizer();
    let tokens: Vec<u32> = ["h", "i"]
        .iter()
        .map(|ch| ids[&ch.chars().next().unwrap()])
        .collect();
    let mut serving = replay_serving(false, &tokens, false);
    serving.contract = false;
    let (server, client) = pair();
    let _clock = sample_clock::install(std::time::Instant::now(), Duration::from_millis(20));
    serving
        .handle(
            server.stream,
            "POST".to_string(),
            "/v1/chat/completions".to_string(),
            serde_json::to_vec(&serde_json::json!({
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 3,
            }))
            .expect("a chat body"),
            String::new(),
            None,
        )
        .expect("the template single path serves");
    let reply = read_reply(client);
    assert!(
        reply.starts_with("HTTP/1.1 200"),
        "a buffered answer: {reply}"
    );
    let line = crate::serve_log::take_last_request_line()
        .expect("a finished template request emits one line");
    let ttft: u64 = line
        .split_whitespace()
        .skip_while(|field| *field != "ttft_us")
        .nth(1)
        .expect("the line names ttft_us")
        .parse()
        .expect("an integer ttft_us");
    assert_eq!(ttft, 20_000, "admission to first published token: {line}");
    assert_eq!(serving.metrics.requests, 1);
    assert_eq!(serving.metrics.time_to_first_token_seconds.count, 1);
    assert_eq!(serving.metrics.inter_token_seconds.count, 1);
    assert_eq!(serving.metrics.request_queue_wait_seconds.count, 1);
    assert_eq!(serving.metrics.request_prefill_seconds.count, 1);
}

/// The prompt-array form of `max_tokens: 0` answers one request carrying
/// several prompt rows and publishes one line and one histogram set, not
/// one per choice.
#[test]
fn a_zero_budget_prompt_array_publishes_one_request_line() {
    let (_tokenizer, ids) = replay_tokenizer();
    let tokens: Vec<u32> = ["h", "i"]
        .iter()
        .map(|ch| ids[&ch.chars().next().unwrap()])
        .collect();
    let mut serving = replay_serving(false, &tokens, false);
    let (server, client) = pair();
    serving
        .handle(
            server.stream,
            "POST".to_string(),
            "/v1/completions".to_string(),
            serde_json::to_vec(&serde_json::json!({
                "prompt": ["hi", "ho"],
                "max_tokens": 0,
            }))
            .expect("a completions body"),
            String::new(),
            None,
        )
        .expect("a zero-budget prompt array");
    let reply = read_reply(client);
    assert!(reply.starts_with("HTTP/1.1 200"), "{reply}");
    let line = crate::serve_log::take_last_request_line()
        .expect("a zero-budget prompt array emits one line");
    for field in [
        "out 0",
        "prefill_us 0",
        "ttft_us 0",
        "widths 0-0",
        "finish length",
    ] {
        assert!(line.contains(field), "the line names {field}: {line}");
    }
    assert_eq!(serving.metrics.requests, 1);
    assert_eq!(serving.metrics.request_cached_tokens.count, 1);
    assert_eq!(serving.metrics.request_prefill_seconds.count, 1);
    assert_eq!(serving.metrics.time_to_first_token_seconds.count, 0);
}

/// A `max_tokens: 0` answer is a device-free request that still counts:
/// one line, one histogram set, and a zero prefill/decode span.
#[test]
fn a_zero_budget_answer_publishes_one_request_line() {
    let (_tokenizer, ids) = replay_tokenizer();
    let tokens: Vec<u32> = ["h", "i"]
        .iter()
        .map(|ch| ids[&ch.chars().next().unwrap()])
        .collect();
    let mut serving = replay_serving(false, &tokens, false);
    let (server, client) = pair();
    serving
        .handle(
            server.stream,
            "POST".to_string(),
            "/v1/completions".to_string(),
            serde_json::to_vec(&serde_json::json!({
                "prompt": "hi",
                "max_tokens": 0,
            }))
            .expect("a completions body"),
            String::new(),
            None,
        )
        .expect("a zero-budget answer");
    let _ = read_reply(client);
    let line =
        crate::serve_log::take_last_request_line().expect("a zero-budget answer emits one line");
    for field in [
        "out 0",
        "prefill_us 0",
        "ttft_us 0",
        "widths 0-0",
        "finish length",
    ] {
        assert!(line.contains(field), "the line names {field}: {line}");
    }
    assert_eq!(serving.metrics.requests, 1);
    assert_eq!(serving.metrics.request_cached_tokens.count, 1);
    assert_eq!(serving.metrics.request_prefill_seconds.count, 1);
    assert_eq!(serving.metrics.time_to_first_token_seconds.count, 0);
}

/// #559 part 2-3: one `[ request ]` line and one set of per-request
/// histograms per finished request, built from one record, and four ranks of
/// the same wave agree on every count they report.
///
/// The ranks share the front-assigned request stamp, so the line's `id` is
/// the world's identity; only the clocks (and the rank that printed them)
/// differ. The assertions tie the line to the counters: `prompt`, `cached`,
/// `prefill` and `out` equal the counters `record_answer` moved, and the TTFT
/// histogram's sum is the line's `ttft_us`. A rank that dropped a sample, a
/// line that named a different number, or a count that diverged across ranks
/// fails here.
#[test]
fn four_ranks_report_the_same_per_request_line_and_counters() {
    use std::sync::mpsc;
    use std::sync::{Arc, Barrier};

    const RANKS: usize = 4;
    let (_tokenizer, ids) = replay_tokenizer();
    let tokens: Vec<u32> = ["h", "i"]
        .iter()
        .map(|ch| ids[&ch.chars().next().unwrap()])
        .collect();
    let body = serde_json::to_vec(&serde_json::json!({
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 3,
    }))
    .expect("a chat body");
    // The world front stamps every lane identically for every rank; that is
    // what makes the request id world-consistent.
    let headers = format!(
        "x-ember-request-stamp: {:x}.{:016x}\n",
        1_700_000_000u64, 0x5590_0000_0000_0001u64
    );
    let ready = Arc::new(Barrier::new(RANKS));
    // The front stamped every lane 6.6 s before this wave was admitted: the
    // C8 join-serialization shape (#456 c23189) is a multi-second queue wait
    // under a tens-of-milliseconds lane TTFT, so one fixture makes the two
    // series separable in one scrape.
    let started = std::time::Instant::now();
    let arrived = started - Duration::from_millis(6_600);

    let rows: Vec<(usize, String, Metrics)> = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for rank in 0..RANKS {
            let tokens = tokens.clone();
            let body = body.clone();
            let headers = headers.clone();
            let ready = Arc::clone(&ready);
            handles.push(scope.spawn(move || {
                let (server, _client) = pair();
                let mut serving = replay_serving(false, &tokens, false);
                serving.rank = rank;
                serving.begin_wave(1);
                // The scripted launch needs the real launch gate, which a CPU
                // replay reaches through the SIM4 hooks. Each rank gets its
                // own one-rank world: this test pins the per-request record,
                // not the world protocol. The gate keys on the world's own
                // rank ids, so every private world is rank 0 while
                // `serving.rank` stays the real one.
                let world =
                    crate::rank_group::RankWorld::new(vec![0]).expect("a one-rank test world");
                let hooks = crate::serve::sim4::Hooks {
                    world,
                    rank: 0,
                    ordinal: 0,
                    launches: Arc::new(std::sync::Mutex::new(Vec::new())),
                    prefill_delay: std::time::Duration::ZERO,
                    decode_delay: Arc::new(|_| std::time::Duration::ZERO),
                    refuse_next_state: std::cell::Cell::new(false),
                    perturbation: None,
                    perturb_calls: std::cell::Cell::new(0),
                    perturb_fired: Arc::new(std::sync::atomic::AtomicBool::new(false)),
                };
                let (_tx, work) = mpsc::channel::<Job>();
                let mut queue = crate::admission::Queue::new();
                ready.wait();
                let _clock = sample_clock::install(started, Duration::from_millis(20));
                crate::serve::sim4::with_hooks(hooks, || {
                    serving
                        .handle_batch(
                            vec![BatchRow {
                                stream: server.stream,
                                method: "POST".to_string(),
                                path: "/v1/chat/completions".to_string(),
                                body,
                                headers,
                                enqueued_at: arrived,
                            }],
                            &work,
                            &mut queue,
                            None,
                        )
                        .expect("the wave serves")
                });
                let line = crate::serve_log::take_last_request_line()
                    .expect("one finished request emits one line");
                (rank, line, serving.metrics.clone())
            }));
        }
        handles
            .into_iter()
            .map(|handle| handle.join().expect("a rank wave"))
            .collect()
    });

    // Parse the line once per rank, and hold the records' numbers next to
    // the counters they were derived with.
    let mut seen = Vec::new();
    for (rank, line, metrics) in &rows {
        let mut pairs = std::collections::BTreeMap::new();
        let mut fields = line.split_whitespace();
        assert_eq!(
            (fields.next(), fields.next(), fields.next()),
            (Some("["), Some("request"), Some("]")),
            "rank {rank} line lost its prefix: {line}"
        );
        while let (Some(key), Some(value)) = (fields.next(), fields.next()) {
            pairs.insert(key, value);
        }
        let number = |key: &str| -> u64 {
            pairs
                .get(key)
                .unwrap_or_else(|| panic!("rank {rank} line lost {key}: {line}"))
                .parse()
                .unwrap_or_else(|_| panic!("rank {rank} {key} is not a number: {line}"))
        };
        let id = *pairs.get("id").expect("a request id");
        let finish = *pairs.get("finish").expect("a finish reason");
        let widths = *pairs.get("widths").expect("a width span");
        assert_eq!(number("rank"), *rank as u64, "the line names its rank");
        // The line and the counters are the same record: these are the
        // counts `record_answer` moved for this request.
        assert_eq!(number("prompt"), metrics.prompt_tokens, "prompt count");
        assert_eq!(number("cached"), metrics.cached_tokens, "cached count");
        assert_eq!(number("out"), metrics.completion_tokens, "output count");
        assert_eq!(metrics.requests, 1, "one finished request");
        assert_eq!(
            number("prefill"),
            number("prompt") - number("cached"),
            "prefill is the prompt minus the restored prefix"
        );
        // Every per-request histogram took exactly one sample, and the TTFT
        // histogram's sum is the line's own ttft (microseconds, so the
        // seconds sum matches to float precision).
        assert_eq!(metrics.time_to_first_token_seconds.count, 1, "one TTFT");
        assert_eq!(
            metrics.request_queue_wait_seconds.count, 1,
            "one queue-wait sample"
        );
        assert_eq!(
            metrics.request_prefill_seconds.count, 1,
            "one prefill sample"
        );
        assert_eq!(
            metrics.request_cached_tokens.count, 1,
            "one cached-token sample"
        );
        assert_eq!(
            metrics.request_decode_tokens_per_second.count, 1,
            "one decode-rate sample"
        );
        let ttft_seconds = metrics.time_to_first_token_seconds.sum;
        assert!(
            (ttft_seconds * 1_000_000.0 - number("ttft_us") as f64).abs() <= 1.0,
            "rank {rank}: the TTFT histogram sum {ttft_seconds} is not the line's {}us",
            number("ttft_us")
        );
        // The C8 shape (#456 c23189): a 6.6 s queue wait under a sub-second
        // lane TTFT, resolved by the 2.5/10 s queue bounds rather than one
        // collapsed (5, 20] bucket. A scrape can therefore separate
        // admission serialization from slow prefill or decode.
        let queue_us = number("queue_us");
        assert_eq!(queue_us, 6_600_000, "rank {rank}: queue wait: {line}");
        assert_eq!(number("ttft_us"), 20_000, "rank {rank}: lane TTFT: {line}");
        let queue_seconds = queue_us as f64 / 1_000_000.0;
        assert!(
            (metrics.request_queue_wait_seconds.sum - queue_seconds).abs() <= 1e-9,
            "rank {rank}: queue histogram sum {} is not the line's {queue_seconds} s",
            metrics.request_queue_wait_seconds.sum
        );
        let body = metrics_body(metrics);
        assert!(
            body.contains("ember_request_queue_wait_seconds_bucket{le=\"2.5\"} 0"),
            "rank {rank}: a 6.6 s wait landed below 2.5 s:\n{body}"
        );
        assert!(
            body.contains("ember_request_queue_wait_seconds_bucket{le=\"10\"} 1"),
            "rank {rank}: the 6.6 s wait is not resolved by the 10 s bound:\n{body}"
        );
        assert!(
            number("out") > 1,
            "rank {rank}: no decoded interval: {line}"
        );
        assert_eq!(
            number("decode_us"),
            (number("out") - 1) * 20_000,
            "rank {rank}: one interval between consecutive token publications: {line}"
        );
        assert!(
            metrics.decode_lanes.count > 0,
            "rank {rank} lost the G0 lane samples"
        );
        seen.push((
            id,
            finish,
            widths,
            number("prompt"),
            number("cached"),
            number("out"),
        ));
    }
    assert_eq!(seen.len(), RANKS, "one line per rank");
    let first = seen[0];
    for (rank, row) in seen.iter().enumerate() {
        assert_eq!(
            *row, first,
            "rank {rank} reported {row:?}; the world ran one request, so every rank \
                 must agree on the id, finish, width span and token counts"
        );
    }
}

/// A lane a hold releases into the world's retirement is still an answered
/// lane: one `[ request ]` record, one sample per per-request histogram and
/// one `usage` chunk before its typed terminal frame, on every rank.
///
/// The lane carries a refused restore, so `finish_lane` returns it **held**
/// and the next step plan is the authority that releases it: the plan
/// retires the slot with `WorldRestoreRefused` on every rank, and
/// `retire_planned_lanes` releases the fact and hands the lane to the
/// finalizer. Before the failure exit published its answer, these four
/// clients got a 200 and a terminal frame with no line, no count in
/// `ember_requests_total`/`time_to_first_token`/`request_cached_tokens` and
/// no usage (the agent-loop receipt's missing rows: 14/8/10/16 of 25).
#[test]
fn four_ranks_record_a_held_lane_the_world_retires() {
    use crate::launch_plan::RetireReason;
    use std::sync::{Arc, Barrier};

    const RANKS: usize = 4;
    const LANE: i64 = 2;
    const GENERATION: u64 = 9;
    let (tokenizer, _) = replay_tokenizer();
    let ids = text_tokens(&tokenizer, "hi");
    let out = text_tokens(&tokenizer, "AB");
    // The front stamps every rank's lane once; that is what makes the
    // record's id world-consistent.
    let stamp = RequestStamp::from_headers(&format!(
        "x-ember-request-stamp: {:x}.{:016x}\n",
        1_700_000_000u64, 0x6030_0000_0000_0002u64
    ));
    let world =
        crate::rank_group::RankWorld::with_gate_timeout(vec![0, 1, 2, 3], Duration::from_secs(5))
            .expect("a four-rank test world");
    let ready = Arc::new(Barrier::new(RANKS));

    let rows: Vec<(usize, String, Metrics, String)> = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for rank in 0..RANKS {
            let world = Arc::clone(&world);
            let ready = Arc::clone(&ready);
            let stamp = stamp.clone();
            let ids = ids.clone();
            let out = out.clone();
            handles.push(scope.spawn(move || {
                let mut serving = replay_serving(false, &[], false);
                serving.world = true;
                serving.rank = rank;
                serving.test_world = Some(Arc::clone(&world));
                serving.generation = GENERATION;
                let (conn, client) = pair();
                let mut lane = test_live(conn);
                lane.slot = LANE;
                lane.ids = ids.into();
                lane.out = out;
                lane.timing.note(lane.out.len(), std::time::Instant::now());
                lane.include_usage = true;
                lane.chunk = ChunkMeta::stamped("replay-model", &stamp);
                lane.stamp = stamp;
                // The wave commits the 200 before the plan, so the refusal
                // is a typed terminal frame inside a committed stream.
                start_batch_streams(std::slice::from_mut(&mut lane), Duration::ZERO);
                lane.sink.hold(LaneFact::RestoreRefused);
                assert!(lane.holds_world_fact(), "the lane starts held");
                ready.wait();
                // The plan that carries the fact is the only authority that
                // may answer this lane; until it arrives the finalizer must
                // return it, not answer it.
                let lane = serving
                    .finish_lane(lane, &mut None)
                    .expect("a held lane is not finished");
                assert_eq!(serving.metrics.requests, 0, "a held lane is not counted");
                assert!(
                    crate::serve_log::take_last_request_line().is_none(),
                    "rank {rank}: a held lane published a record before its plan"
                );
                let report = serving.plan_report(
                    std::slice::from_ref(&lane),
                    &[],
                    1,
                    false,
                    &std::collections::BTreeSet::new(),
                );
                let plan = world
                    .plan_step(rank, 1, report)
                    .expect("one ordered plan round");
                assert_eq!(
                    plan.retire.get(&LANE),
                    Some(&RetireReason::RestoreRefused),
                    "rank {rank}: the world retires the refused lane"
                );
                let mut lives = vec![lane];
                let mut first_error = None;
                serving.retire_planned_lanes(&mut lives, &mut first_error, &plan);
                assert!(lives.is_empty(), "rank {rank}: the lane left the live set");
                assert!(
                    format!(
                        "{:#}",
                        first_error.expect("the retirement is a lane failure")
                    )
                    .contains("retired at step boundary"),
                    "rank {rank}: the world refusal is the answer"
                );
                let line = crate::serve_log::take_last_request_line()
                    .expect("the answered lane publishes one record");
                (rank, line, serving.metrics.clone(), read_reply(client))
            }));
        }
        handles
            .into_iter()
            .map(|handle| handle.join().expect("a rank wave"))
            .collect()
    });

    let mut seen = Vec::new();
    for (rank, line, metrics, reply) in &rows {
        let mut pairs = std::collections::BTreeMap::new();
        let mut fields = line.split_whitespace();
        assert_eq!(
            (fields.next(), fields.next(), fields.next()),
            (Some("["), Some("request"), Some("]")),
            "rank {rank} line lost its prefix: {line}"
        );
        while let (Some(key), Some(value)) = (fields.next(), fields.next()) {
            pairs.insert(key, value);
        }
        let number = |key: &str| -> u64 {
            pairs
                .get(key)
                .unwrap_or_else(|| panic!("rank {rank} line lost {key}: {line}"))
                .parse()
                .unwrap_or_else(|_| panic!("rank {rank} {key} is not a number: {line}"))
        };
        assert_eq!(number("rank"), *rank as u64, "the line names its rank");
        assert_eq!(*pairs.get("finish").expect("a finish word"), "error");
        assert_eq!(number("prompt"), 2, "the prompt count");
        assert_eq!(number("cached"), 0, "no prefix restored");
        assert_eq!(number("out"), 2, "the published token count");
        assert_eq!(
            *pairs.get("widths").expect("a width span"),
            "0-0",
            "a lane that decoded no dense step reports 0-0"
        );
        // The line and the counters are the same record: one answer, every
        // per-request histogram took exactly one sample.
        assert_eq!(metrics.requests, 1, "rank {rank}: one answer");
        assert_eq!(metrics.prompt_tokens, 2, "rank {rank}: prompt total");
        assert_eq!(metrics.completion_tokens, 2, "rank {rank}: output total");
        assert_eq!(metrics.cached_tokens, 0, "rank {rank}: cached total");
        assert_eq!(
            metrics.time_to_first_token_seconds.count, 1,
            "rank {rank}: one TTFT sample"
        );
        assert_eq!(
            metrics.request_queue_wait_seconds.count, 1,
            "rank {rank}: one queue-wait sample"
        );
        assert_eq!(
            metrics.request_prefill_seconds.count, 1,
            "rank {rank}: one prefill sample"
        );
        assert_eq!(
            metrics.request_cached_tokens.count, 1,
            "rank {rank}: one cached-token sample"
        );
        // The terminal frame is still the last event; the usage chunk is
        // published before it from the same counts.
        let frames = data_frames(reply);
        let usage = frames
            .iter()
            .find(|frame| frame["choices"].as_array().is_some_and(Vec::is_empty))
            .unwrap_or_else(|| panic!("rank {rank}: no usage chunk: {reply}"));
        assert_eq!(
            usage["usage"]["prompt_tokens"], 2,
            "rank {rank}: usage prompt"
        );
        assert_eq!(
            usage["usage"]["completion_tokens"], 2,
            "rank {rank}: usage completion"
        );
        assert_eq!(
            usage["usage"]["prompt_tokens_details"]["cached_tokens"], 0,
            "rank {rank}: usage cached"
        );
        let terminal = frames.last().expect("a terminal frame");
        assert_eq!(
            terminal["error"]["type"], "server_error",
            "rank {rank}: the last frame is the typed world refusal: {reply}"
        );
        seen.push((
            *pairs.get("id").expect("a request id"),
            *pairs.get("finish").expect("a finish word"),
            *pairs.get("widths").expect("a width span"),
            number("prompt"),
            number("cached"),
            number("out"),
        ));
    }
    let first = seen[0];
    for (rank, row) in seen.iter().enumerate() {
        assert_eq!(
            *row, first,
            "rank {rank} reported {row:?}; the world answered one lane, so every rank \
                 must agree on the record's deterministic fields"
        );
    }
}

#[test]
fn a_rank_panic_becomes_a_world_abort_not_a_process_unwind() {
    let world = crate::rank_group::RankWorld::new(vec![0, 1]).expect("world");
    let result = run_rank_body(1, &world, || panic!("rank thread failure"));
    assert!(result.is_err(), "the panic is returned as an error");
    let reason = world.abort_reason().expect("the world aborted");
    assert!(
        reason.contains("rank 1") && reason.contains("panicked"),
        "{reason}"
    );

    let world = crate::rank_group::RankWorld::new(vec![0, 1]).expect("world");
    let result = run_rank_body(1, &world, || Err(anyhow::anyhow!("device lost")));
    assert_eq!(result.unwrap_err().to_string(), "device lost");
    let reason = world.abort_reason().expect("an error still aborts");
    assert!(reason.contains("device lost"), "{reason}");
}

/// A plan round timeout is a wave failure, not a world abort. The board
/// dropped the undecided round and every rank answers the same typed
/// failure; the continuous front must stay alive for the next cohort. A
/// generic wave failure and a lane failure keep their old classes, so this
/// exception cannot hide a real rank divergence.
#[test]
fn a_plan_timeout_does_not_abort_the_world_but_other_waves_do() {
    let timeout = BatchFailure::Wave(anyhow::Error::new(crate::launch_plan::PlanTimeout {
        key: 32,
    }));
    assert!(!wave_failure_aborts_world(&timeout));
    assert!(matches!(&timeout, BatchFailure::Wave(error)
            if error.downcast_ref::<crate::launch_plan::PlanTimeout>().is_some()));
    assert!(wave_failure_aborts_world(&BatchFailure::Wave(
        anyhow::anyhow!("the ranks staged different shapes")
    )));
    assert!(!wave_failure_aborts_world(&BatchFailure::Lane(
        anyhow::anyhow!("one lane failed")
    )));
}

/// A launch-gate disagreement at one shared entry fails its wave, not the
/// world; the same disagreement one ordinal apart, a gate timeout and an
/// explicit gate abort are desyncs and still abort it.
#[test]
fn a_wave_scoped_gate_failure_does_not_abort_the_world_but_a_desync_does() {
    use ember_cuda::{LaunchGateError, LaunchIdentity};
    let gate = |error: LaunchGateError| {
        BatchFailure::Wave(anyhow::Error::new(error).context("wave 9 failed"))
    };
    let graph = |ordinal| LaunchGateError::IdentityMismatch {
        rank: 2,
        expected: LaunchIdentity::new(9, 5, "decode1"),
        actual: LaunchIdentity::new(9, ordinal, "snapshot1"),
    };
    assert!(!wave_failure_aborts_world(&gate(graph(5))));
    assert!(!wave_failure_aborts_world(&gate(
        LaunchGateError::ShapeMismatch {
            expected: ember_cuda::BatchFingerprint::new(2, &[2]),
            actual: ember_cuda::BatchFingerprint::new(3, &[2, 1]),
            generation: 4,
        }
    )));
    assert!(wave_failure_aborts_world(&gate(graph(6))));
    assert!(wave_failure_aborts_world(&gate(LaunchGateError::Aborted(
        "rank 1 failed".into()
    ))));
}
