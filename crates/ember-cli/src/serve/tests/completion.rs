//! The `completion` serve tests; moved out of `serve.rs` unchanged (wave 3).
use super::protocol::dsv41_package_sampling_with_temperature_range;
use super::*;
mod group;
mod mtp;
mod refusals;
mod routes;
mod session;
pub(crate) use mtp::mtp_chunked_ladder;
pub(crate) use mtp::mtp_report;
pub(crate) use mtp::mtp_staged_ladder;
pub(crate) use refusals::serving_facts;
pub(crate) use routes::data_frames;
pub(crate) use session::declare_restore_graph;
pub(crate) use session::session_store_serving;
pub(crate) use session::session_store_serving_with;
#[test]
fn completion_plan_refuses_controls_it_cannot_apply() {
    let tokenizer = wire_tokenizer();
    for (body, expected) in [
        (
            serde_json::json!({"prompt": "hello", "logprobs": 2}),
            "logprobs",
        ),
        (
            serde_json::json!({"prompt": "hello", "n": 129, "max_tokens": 0}),
            "at most 128",
        ),
        (
            serde_json::json!({"prompt": ["hello", "world"], "n": 65}),
            "independent choices",
        ),
        (
            serde_json::json!({"prompt": "hello", "images": ["x"]}),
            "image input",
        ),
        (
            serde_json::json!({"prompt": "hello", "response_format": {"type": "json_object"}}),
            "response_format",
        ),
        (
            serde_json::json!({"prompt": "hello", "ignore_eos": true}),
            "ignore_eos",
        ),
        (
            serde_json::json!({"prompt": "hello", "min_tokens": 2}),
            "min_tokens",
        ),
        (
            serde_json::json!({"prompt": "hello", "max_completion_tokens": 4}),
            "max_completion_tokens",
        ),
        (
            serde_json::json!({"prompt": "hello", "thinking": true}),
            "thinking",
        ),
    ] {
        let error = completion_plan(&tokenizer, &body).unwrap_err();
        assert!(
            error.message.contains(expected),
            "{body}: {}",
            error.message
        );
    }
    // A client seed is carried into every canonical prompt body; `top_k`
    // accepts the `-1` keep-all sentinel (the package range decides the
    // staged count later).
    let seeded = completion_plan(
        &tokenizer,
        &serde_json::json!({"prompt": "hello", "seed": 7, "top_k": -1}),
    )
    .expect("seed and -1 are accepted");
    assert_eq!(seeded.prompts[0].body["seed"], serde_json::json!(7));
    assert_eq!(seeded.prompts[0].body["top_k"], serde_json::json!(-1));

    // `n > 1` is legal for tokenize/echo-only requests.
    let plan = completion_plan(
        &tokenizer,
        &serde_json::json!({"prompt": "hello", "n": 2, "max_tokens": 0, "echo": true}),
    )
    .expect("zero-budget multi-choice is supported");
    assert!(plan.zero_budget());
    assert!(plan.body.get("max_tokens").is_none());
    let reply = completion_zero_reply(&plan, "m", 1);
    assert_eq!(reply["object"], "text_completion");
    assert_eq!(reply["choices"].as_array().map(Vec::len), Some(2));
    assert_eq!(reply["choices"][0]["index"], 0);
    assert_eq!(reply["choices"][1]["index"], 1);
    assert_eq!(reply["choices"][0]["text"], "hello");
    assert_eq!(reply["usage"]["completion_tokens"], 0);
    assert_eq!(reply["usage"]["prompt_tokens"], 1);

    // Zero-budget prompt arrays carry one choice per (prompt, n) row and
    // count every submitted prompt position once, including duplicates.
    let plan = completion_plan(
        &tokenizer,
        &serde_json::json!({
            "prompt": ["hello", "world", "hello"], "n": 2,
            "max_tokens": 0, "echo": true
        }),
    )
    .expect("zero-budget prompt array");
    assert_eq!(plan.choices(), 6);
    let reply = completion_zero_reply(&plan, "m", 3);
    assert_eq!(reply["choices"].as_array().map(Vec::len), Some(6));
    for (index, choice) in reply["choices"]
        .as_array()
        .expect("choices")
        .iter()
        .enumerate()
    {
        assert_eq!(choice["index"], index as u64);
    }
    assert_eq!(reply["choices"][0]["text"], "hello");
    assert_eq!(reply["choices"][2]["text"], "world");
    assert_eq!(reply["choices"][4]["text"], "hello");
    assert_eq!(reply["usage"]["prompt_tokens"], 3);
    assert_eq!(reply["usage"]["completion_tokens"], 0);
    let inputs = completion_test_inputs(&plan);
    assert_eq!(
        completion_zero_prompt_tokens(&plan, &inputs),
        3,
        "the production zero-budget path counts each prompt position once"
    );

    // Sampling controls are forwarded, including integer JSON numbers.
    let plan = completion_plan(
        &tokenizer,
        &serde_json::json!({
            "prompt": "hello", "max_tokens": 4,
            "temperature": 1, "top_p": 0.9, "top_k": 4,
            "frequency_penalty": 1, "presence_penalty": -1,
            "repetition_penalty": 2, "min_p": 0.05
        }),
    )
    .expect("sampling controls stage");
    assert_eq!(plan.body["temperature"], serde_json::json!(1.0));
    assert_eq!(plan.body["top_p"], serde_json::json!(0.9));
    assert_eq!(plan.body["top_k"], serde_json::json!(4));
    assert_eq!(plan.body["frequency_penalty"], serde_json::json!(1.0));
    assert_eq!(plan.body["presence_penalty"], serde_json::json!(-1.0));
    assert_eq!(plan.body["repetition_penalty"], serde_json::json!(2.0));
    assert_eq!(plan.body["min_p"], serde_json::json!(0.05));
    // The int32 admission field's widest value is still a supported count.
    let plan = completion_plan(
        &tokenizer,
        &serde_json::json!({"prompt": "hello", "top_k": i32::MAX}),
    )
    .expect("i32::MAX top_k stages");
    assert_eq!(plan.body["top_k"], serde_json::json!(i32::MAX));
    // A neutral ignore_eos is not forwarded (it is the default).
    let plan = completion_plan(
        &tokenizer,
        &serde_json::json!({"prompt": "hello", "ignore_eos": false}),
    )
    .expect("neutral ignore_eos");
    assert!(plan.body.get("ignore_eos").is_none());
}

/// The completions route uses the same benchmark gate as chat: default
/// deny, then both controls reach the canonical chat body the lane parses.
#[test]
fn completion_plan_gate_admits_eos_suppression_controls() {
    let tokenizer = wire_tokenizer();
    let body = serde_json::json!({
        "prompt": "hello",
        "ignore_eos": true,
        "min_tokens": 3,
        "max_tokens": 16,
    });
    let plan = completion_plan_with_eos_gate(&tokenizer, &body, false, true, None, None, true)
        .expect("the benchmark gate admits both controls");
    assert_eq!(plan.body["ignore_eos"], serde_json::json!(true));
    assert_eq!(plan.body["min_tokens"], serde_json::json!(3));
    assert_eq!(plan.body["max_tokens"], serde_json::json!(16));
}

#[test]
fn zero_budget_stream_emits_every_choice_and_one_done() {
    use super::protocol::status_line;
    let tokenizer = wire_tokenizer();
    let plan = completion_plan(
        &tokenizer,
        &serde_json::json!({
            "prompt": "hello", "n": 2, "max_tokens": 0, "echo": true,
            "stream": true, "stream_options": {"include_usage": true}
        }),
    )
    .expect("zero-budget multi-choice stream");
    let (mut conn, client) = pair();
    conn.begin_sse().expect("SSE header");
    write_zero_completion_stream(&mut conn.stream, &plan, "m", 1).expect("stream writes");
    drop(conn);
    let reply = read_reply(client);
    assert!(status_line(&reply).starts_with("HTTP/1.1 200"), "{reply}");
    let (_, body) = reply.split_once("\r\n\r\n").expect("headers and SSE body");
    let frames: Vec<serde_json::Value> = body
        .split("\n\n")
        .filter_map(|frame| frame.strip_prefix("data: "))
        .filter(|data| *data != "[DONE]")
        .map(|data| serde_json::from_str(data).expect("frame JSON"))
        .collect();
    let mut echoed = Vec::new();
    let mut finished = Vec::new();
    for frame in &frames {
        if frame["choices"].as_array().is_some_and(Vec::is_empty) {
            continue; // usage chunk
        }
        let choice = &frame["choices"][0];
        if choice["finish_reason"].is_null() {
            echoed.push(choice["index"].as_u64().expect("index"));
        } else {
            finished.push(choice["index"].as_u64().expect("index"));
        }
    }
    assert_eq!(echoed, vec![0, 1]);
    assert_eq!(finished, vec![0, 1]);
    assert!(reply.ends_with("data: [DONE]\n\n"), "{reply}");
    assert!(!reply.contains("chat.completion"));
}

/// Streaming echo is one chunk per choice, carrying that choice's index and
/// its own prompt text (not the first prompt repeated).
#[test]
fn completion_group_streams_one_echo_per_choice_index() {
    let tokenizer = wire_tokenizer();
    let (plan, group) = completion_test_group(
        &tokenizer,
        serde_json::json!({
            "prompt": ["hello", "world"], "n": 2, "max_tokens": 4,
            "echo": true, "stream": true,
            "stream_options": {"include_usage": true}
        }),
    );
    let (mut conn, client) = pair();
    conn.begin_sse().expect("SSE header");
    let mut lanes: Vec<Live> = (0..4)
        .map(|index| {
            let prompt_index = index / 2;
            completion_test_lane(
                NetConn::new(conn.stream.try_clone().expect("clone")),
                &group,
                &plan,
                index,
                prompt_index,
                if prompt_index == 0 { "hello" } else { "world" },
                Vec::new(),
                true,
                1,
            )
        })
        .collect();
    for lane in lanes.iter_mut() {
        assert!(write_completion_echo(lane));
    }
    for mut lane in lanes {
        let (text, finish) = completion_choice_text(&tokenizer, &lane).expect("render");
        publish_completion_choice(&mut conn, &mut lane, &group, text, finish);
    }
    drop(conn);
    let reply = read_reply(client);
    let (_, body) = reply.split_once("\r\n\r\n").expect("headers and SSE body");
    let mut echoed = Vec::new();
    for frame in body
        .split("\n\n")
        .filter_map(|frame| frame.strip_prefix("data: "))
        .filter(|data| *data != "[DONE]")
        .filter_map(|data| serde_json::from_str::<serde_json::Value>(data).ok())
    {
        if frame["choices"].as_array().is_some_and(Vec::is_empty) {
            continue;
        }
        let choice = &frame["choices"][0];
        if choice["finish_reason"].is_null() {
            echoed.push((
                choice["index"].as_u64().expect("index") as usize,
                choice["text"].as_str().expect("echo").to_string(),
            ));
        }
    }
    assert_eq!(
        echoed,
        vec![
            (0, "hello".to_string()),
            (1, "hello".to_string()),
            (2, "world".to_string()),
            (3, "world".to_string())
        ]
    );
}

/// A zero-budget prompt array streams an echo and a finish chunk for every
/// `(prompt, choice)` index, counting each submitted prompt position once.
#[test]
fn zero_budget_prompt_array_streams_every_choice_per_prompt() {
    let tokenizer = wire_tokenizer();
    let plan = completion_plan(
        &tokenizer,
        &serde_json::json!({
            "prompt": ["hello", "world"], "n": 2, "max_tokens": 0, "echo": true,
            "stream": true, "stream_options": {"include_usage": true}
        }),
    )
    .expect("zero-budget prompt array stream");
    let (mut conn, client) = pair();
    conn.begin_sse().expect("SSE header");
    write_zero_completion_stream(&mut conn.stream, &plan, "m", 2).expect("stream writes");
    drop(conn);
    let reply = read_reply(client);
    let (_, body) = reply.split_once("\r\n\r\n").expect("headers and SSE body");
    let frames: Vec<serde_json::Value> = body
        .split("\n\n")
        .filter_map(|frame| frame.strip_prefix("data: "))
        .filter(|data| *data != "[DONE]")
        .map(|data| serde_json::from_str(data).expect("frame JSON"))
        .collect();
    let mut echoed = Vec::new();
    let mut finished = Vec::new();
    let mut usage = None;
    for frame in &frames {
        if frame["choices"].as_array().is_some_and(Vec::is_empty) {
            usage = Some(frame["usage"].clone());
            continue;
        }
        let choice = &frame["choices"][0];
        let index = choice["index"].as_u64().expect("index") as usize;
        if choice["finish_reason"].is_null() {
            echoed.push((index, choice["text"].as_str().unwrap().to_string()));
        } else {
            finished.push(index);
        }
    }
    assert_eq!(
        echoed,
        vec![
            (0, "hello".to_string()),
            (1, "hello".to_string()),
            (2, "world".to_string()),
            (3, "world".to_string())
        ]
    );
    assert_eq!(finished, vec![0, 1, 2, 3]);
    let usage = usage.expect("usage chunk");
    assert_eq!(usage["prompt_tokens"], 2);
    assert_eq!(usage["completion_tokens"], 0);
    assert!(reply.ends_with("data: [DONE]\n\n"), "{reply}");
}

#[test]
fn completion_reply_is_a_true_text_completion() {
    let tokenizer = wire_tokenizer();
    let plan = completion_plan(
        &tokenizer,
        &serde_json::json!({"prompt": "hello", "max_tokens": 4, "echo": true}),
    )
    .expect("valid completion");
    let reply = completion_reply(
        &plan,
        "m",
        &tokenizer,
        &[4],
        &[1, 2],
        &wire_resume(0),
        false,
        2,
    )
    .expect("reply decodes");
    assert_eq!(reply["object"], "text_completion");
    assert!(reply["choices"][0].get("message").is_none());
    assert_eq!(
        reply["choices"][0]["text"],
        "hello".to_string() + "hi there"
    );
    assert_eq!(reply["choices"][0]["finish_reason"], "length");
    assert_eq!(reply["usage"]["prompt_tokens"], 1);
    assert_eq!(reply["usage"]["completion_tokens"], 2);
}

/// Invalid prompt/n shapes and the fan-out bound are refused by the plan,
/// before any group, header or lane exists.
#[test]
fn completion_plan_refuses_invalid_prompt_shapes_and_fanout() {
    let tokenizer = wire_tokenizer();
    for (body, expected) in [
        (serde_json::json!({"prompt": []}), "prompt must be"),
        (
            serde_json::json!({"prompt": ["one", 2]}),
            "prompt batch must contain",
        ),
        (
            serde_json::json!({"prompt": "x", "n": 0}),
            "n must be positive",
        ),
        (
            serde_json::json!({"prompt": "x", "n": "2"}),
            "n must be positive",
        ),
        (
            serde_json::json!({"prompt": ["x", "y"], "n": 65}),
            "independent choices",
        ),
        (serde_json::json!({"prompt": "x", "n": 129}), "at most 128"),
    ] {
        let error = completion_plan(&tokenizer, &body).expect_err("refused");
        assert!(
            error.message.contains(expected),
            "{body}: {}",
            error.message
        );
    }
}

/// Build a plan and its group. Prompt lengths come from the fixture
/// tokenizer, exactly as the serving preflight measures them.
pub(crate) fn completion_test_group(
    tokenizer: &ember_core::Tokenizer,
    body: serde_json::Value,
) -> (
    CompletionPlan,
    std::rc::Rc<std::cell::RefCell<CompletionGroupState>>,
) {
    let plan = completion_plan(tokenizer, &body).expect("valid completion group");
    // The fixture tokenizer's words ("hello"/"world") are single ids; the
    // test measures usage, not the encoder.
    let lengths: Vec<u64> = plan
        .prompts
        .iter()
        .enumerate()
        .map(|(index, _)| match &plan.request.prompts[index] {
            protocols::CompletionPrompt::Text(_) => 1,
            protocols::CompletionPrompt::Tokens(ids) => ids.len() as u64,
        })
        .collect();
    let group = std::rc::Rc::new(std::cell::RefCell::new(CompletionGroupState::new(
        &plan, "m", &lengths,
    )));
    (plan, group)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn completion_test_lane(
    conn: NetConn,
    group: &std::rc::Rc<std::cell::RefCell<CompletionGroupState>>,
    plan: &CompletionPlan,
    index: usize,
    prompt_index: usize,
    prompt_text: &str,
    out: Vec<u32>,
    stopped: bool,
    generated: usize,
) -> Live {
    let (id, model, created, streaming, include_usage) = {
        let state = group.borrow();
        (
            state.id.clone(),
            state.model.clone(),
            state.created,
            state.streaming,
            state.include_usage,
        )
    };
    Live {
        sink: LaneSink::new(conn).at_slot(0),
        lane_uid: crate::dual_mode::live::next_live_lane_uid(),
        req: plan.prompts[prompt_index].body.clone().into(),
        reply: LaneReply::Chat,
        ids: vec![1].into(),
        budget: 8,
        eos: EosPolicy::default(),
        holdback: TokenHoldback::default(),
        token_stops: Vec::new(),
        sampling: ember_core::stage::Sampling::default(),
        out,
        timing: LaneTiming::default(),
        logprobs: None,
        logprob_entries: Vec::new(),
        stream_logprobs: StreamLogprobs::default(),
        grammar: None,
        tool: false,
        native: None,
        packed_mask: None,
        reasoning_expected: false,
        cache_salt: None,

        logprob_answer_started: true,
        streaming,
        sent: 0,
        publication: PublicationState::default(),
        gone: false,
        cache_boundary: 0,
        session_boundary: 0,
        own_session_boundary: 0,
        replay_anchor: 0,
        structural_shared_boundary: 0,
        dual_checkpoint: None,
        probed_trailing_anchor: None,
        suppressed_trailing_anchor: None,
        exact_end_ok: false,
        cold_reply_head: false,
        cold_shared_head: false,
        shared_head_pioneer: None,
        resume: wire_resume(0),
        prefix_ticket: None,
        hit_refused: false,
        prefix_view: None,
        pages: Vec::new(),
        pool_lease: None,
        prefix_tag: 0,
        published_prefix_pages: 0,
        early_prefix_attempted: false,
        early_prefix_slot: None,
        slot: 0,
        state_slot: 1,
        pending: -1,
        stopped,
        done: true,
        finish_detail: None,
        steps: 0,
        started: std::time::Instant::now(),
        stamp: plan.stamp.clone(),
        chunk: ChunkMeta { id, model, created },
        sent_role: false,
        reasoning_sent: 0,
        stream_keepalive: std::time::Duration::ZERO,
        include_usage,
        include_timings: false,
        continuous_usage_stats: false,
        stream_usage_sent: 0,
        completion: Some(CompletionLane {
            group: std::rc::Rc::clone(group),
            index,
            prompt_index,
            first_choice: index.is_multiple_of(plan.request.n.max(1)),
            prompt_text: prompt_text.to_string(),
            store_prefix: false,
            echo_sent: false,
        }),
        chat_group: None,
        generated,
        prefill: None,
        per_request: RequestTiming::default(),
        mtp: None,
        mtp_launches: 0,
        mtp_prefill: None,
        state_arm: StateArm::Dense,
        checkpoint_arm: None,
        host_origin: None,
        prefill_cohort: 1,
        failure: None,
        failure_bundle: None,
        active: None,
        lanes_at_admission: 0,
        session: None,
        images: Vec::new(),
        media: crate::modality::MediaSpans::default(),
        had_images: false,
        vision_feature_lease: None,
        sharded_kv_active: false,
        priority: RequestPriority::Normal,
    }
}

/// Deterministic lane engine for the wave driver. It uses the real
/// `Live`/`NetConn` finalization and stream sinks but replaces CUDA
/// admission/staging/prefill/decode with lane transitions a CPU test can
/// replay: choice 0 stops on its first token, 1 is a one-token length
/// answer, 2 is a two-token stop answer and 3 is a one-token length answer.
pub(crate) struct FakeCompletionOps {
    pub(crate) tokenizer: ember_core::Tokenizer,
    pub(crate) wave: usize,
    pub(crate) admitted: Vec<(usize, usize, usize)>,
    pub(crate) generations: Vec<i64>,
    pub(crate) prepared: usize,
    pub(crate) decoded: usize,
    pub(crate) finished: Vec<usize>,
    pub(crate) released: usize,
    pub(crate) cancel_on_first_decode: bool,
    pub(crate) refuse_on_wave: Option<usize>,
    /// A real SIGINT raised inside this 1-based decode call. The driver
    /// must observe the flag before its next decode.
    pub(crate) sigint_at_decode: Option<usize>,
}

impl FakeCompletionOps {
    pub(crate) fn new(tokenizer: ember_core::Tokenizer) -> Self {
        Self {
            tokenizer,
            wave: 0,
            admitted: Vec::new(),
            generations: Vec::new(),
            prepared: 0,
            decoded: 0,
            finished: Vec::new(),
            released: 0,
            cancel_on_first_decode: false,
            refuse_on_wave: None,
            sigint_at_decode: None,
        }
    }
}

impl CompletionLaneOps for FakeCompletionOps {
    #[allow(clippy::too_many_arguments)]
    fn admit_completion(
        &mut self,
        conn: NetConn,
        _req: serde_json::Value,
        input: CompletionInput,
        slot: usize,
        _lives: &mut [Live],
        group: &std::rc::Rc<std::cell::RefCell<CompletionGroupState>>,
        plan: &CompletionPlan,
        index: usize,
        prompt_index: usize,
        _distinct_prompt: usize,
        prompt_text: String,
        _choice_index: usize,
    ) -> Result<Live, CompletionGroupRefusal> {
        if slot == 0 {
            self.wave += 1;
        }
        if self.refuse_on_wave == Some(self.wave) {
            return Err(CompletionGroupRefusal::Protocol(
                ProtocolError::bad_request("fake admission refusal"),
            ));
        }
        let mut lane = completion_test_lane(
            conn,
            group,
            plan,
            index,
            prompt_index,
            &prompt_text,
            Vec::new(),
            false,
            0,
        );
        lane.ids = input.ids.into();
        lane.budget = input.budget.max(1) as u32;
        lane.slot = slot as i64;
        lane.state_slot = 1 + slot as i64;
        lane.done = false;
        lane.resume.generation = self.wave as i64;
        self.admitted.push((index, slot, self.wave));
        self.generations.push(lane.resume.generation);
        Ok(lane)
    }

    fn stage_completion(&mut self, lanes: &mut [Live]) -> Result<()> {
        let mut slots: Vec<i64> = lanes.iter().map(|lane| lane.slot).collect();
        slots.sort_unstable();
        slots.dedup();
        assert_eq!(slots.len(), lanes.len(), "each wave slot is unique");
        Ok(())
    }

    fn prepare_completion(&mut self, lane: &mut Live) -> Result<()> {
        self.prepared += 1;
        if lane.completion.as_ref().map(|choice| choice.index) == Some(0) {
            // First-token EOS: no text, stop, one generated token.
            lane.out.clear();
            lane.generated = 1;
            lane.stopped = true;
            lane.done = true;
        }
        Ok(())
    }

    fn decode_completion(&mut self, lives: &mut Vec<Live>, _step: i64) -> Result<Vec<Live>> {
        self.decoded += 1;
        if self.sigint_at_decode == Some(self.decoded) {
            self.sigint_at_decode = None;
            // SAFETY: `raise(3)` sends SIGINT to this process and touches
            // no memory; the child installed the production handler.
            unsafe {
                libc::raise(libc::SIGINT);
            }
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
            while !shutdown::requested() {
                assert!(
                    std::time::Instant::now() < deadline,
                    "the SIGINT handler did not record the stop"
                );
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            return Ok(Vec::new());
        }
        if shutdown::requested() {
            // The pre-fix driver reached here after the stop, launched
            // another step over the abandoned one and published its token.
            for lane in lives.iter_mut() {
                // 4 is a real fixture token, so the pre-fix driver
                // publishes this as a normal choice ("hello") rather than
                // failing the detokenizer: the wrong result, not a fault.
                lane.out.push(4);
                lane.generated = lane.generated.saturating_add(1);
                lane.stopped = true;
                lane.done = true;
            }
        }
        if self.cancel_on_first_decode {
            self.cancel_on_first_decode = false;
            for lane in lives.iter() {
                lane.completion
                    .as_ref()
                    .unwrap()
                    .group
                    .borrow_mut()
                    .cancelled = true;
            }
            return Ok(Vec::new());
        }
        for lane in lives.iter_mut() {
            let index = lane.completion.as_ref().unwrap().index;
            match index {
                1 if lane.generated == 0 => {
                    lane.out.push(4);
                    lane.generated = 1;
                    lane.done = true;
                }
                2 if lane.generated == 0 => {
                    lane.out.push(1);
                    lane.generated = 1;
                }
                2 if lane.generated == 1 => {
                    lane.out.push(2);
                    lane.generated = 2;
                    lane.stopped = true;
                    lane.done = true;
                }
                3 if lane.generated == 0 => {
                    lane.out.push(5);
                    lane.generated = 1;
                    lane.done = true;
                }
                _ => {
                    lane.done = true;
                }
            }
        }
        let mut keep = Vec::with_capacity(lives.len());
        let mut done = Vec::new();
        for lane in std::mem::take(lives) {
            if lane.done {
                done.push(lane);
            } else {
                keep.push(lane);
            }
        }
        *lives = keep;
        Ok(done)
    }

    fn finish_completion(
        &mut self,
        conn: &mut NetConn,
        mut lane: Live,
        group: &std::rc::Rc<std::cell::RefCell<CompletionGroupState>>,
    ) -> Result<()> {
        let index = lane.completion.as_ref().unwrap().index;
        self.finished.push(index);
        let (text, finish) = completion_choice_text(&self.tokenizer, &lane)?;
        publish_completion_choice(conn, &mut lane, group, text, finish);
        Ok(())
    }

    fn release_completion(&mut self, lanes: &mut [Live]) {
        self.released += lanes.len();
    }

    fn note_completion_offline(&mut self, _id: &str, _tokens: usize) {}
}

/// A CPU lane host for the production admission/finalization bodies. It
/// owns real prefix tickets, the real snapshot ring allocator, the real
/// lease admission and the real generation counter; only the CUDA
/// stage/prepare/decode transitions are replaced by deterministic lane
/// state changes.
pub(crate) struct RealCompletionOps {
    pub(crate) tokenizer: ember_core::Tokenizer,
    pub(crate) metrics: Metrics,
    pub(crate) cached: std::collections::VecDeque<CachedPrefix>,
    pub(crate) reserved: std::collections::BTreeSet<i64>,
    pub(crate) hook: ServingPrefixHook,
    pub(crate) generation: i64,
    pub(crate) next_slot: i64,
    pub(crate) slot_lo: i64,
    pub(crate) slot_hi: i64,
    pub(crate) snapshot_row_lo: i64,
    pub(crate) snapshot_pages: Vec<std::ops::Range<u32>>,
    pub(crate) page_tokens: usize,
    pub(crate) max_tokens: u64,
    pub(crate) max_batch: usize,
    pub(crate) prepared: usize,
    pub(crate) decoded: usize,
    pub(crate) finished: Vec<usize>,
    pub(crate) released: usize,
    pub(crate) cancel_on_first_decode: bool,
    /// Model a completed prompt checkpoint before the cancel: the lane's
    /// prefill installed the accepted boundary (and no ladder remains), so the
    /// cut must settle it through the ordinary completion prefix finalizer.
    pub(crate) cancel_keeps_checkpoint: bool,
    pub(crate) fail_decode_at: Option<usize>,
    pub(crate) refused_index: Option<usize>,
    pub(crate) admitted: Vec<(usize, usize, i64, i64)>, // index, slot, generation, snapshot
    pub(crate) store_attempts: usize,
}

impl RealCompletionOps {
    pub(crate) fn new(tokenizer: ember_core::Tokenizer) -> Self {
        Self {
            tokenizer,
            metrics: Metrics::default(),
            cached: std::collections::VecDeque::new(),
            reserved: std::collections::BTreeSet::new(),
            hook: ServingPrefixHook::new(),
            generation: 0,
            next_slot: 9,
            slot_lo: 9,
            slot_hi: 12,
            snapshot_row_lo: 1,
            snapshot_pages: Vec::new(),
            page_tokens: 16,
            max_tokens: 4096,
            max_batch: 2,
            prepared: 0,
            decoded: 0,
            finished: Vec::new(),
            released: 0,
            cancel_on_first_decode: false,
            cancel_keeps_checkpoint: false,
            fail_decode_at: None,
            refused_index: None,
            admitted: Vec::new(),
            store_attempts: 0,
        }
    }

    pub(crate) fn active(&self) -> u64 {
        self.metrics
            .active_requests
            .load(std::sync::atomic::Ordering::Relaxed)
    }
}

impl CompletionLaneHost for RealCompletionOps {
    fn completion_model_id(&self) -> &str {
        "m"
    }

    fn completion_live_state_row(&self, slot: i64) -> i64 {
        1 + slot
    }

    fn completion_context_message(
        &self,
        ids_len: usize,
        budget: i64,
        slot: usize,
    ) -> Option<String> {
        context_refusal(
            ids_len,
            budget,
            self.max_tokens,
            self.page_tokens as u32,
            self.completion_lane_page_ceiling(slot),
            slot as i64 * self.completion_pages_per_request(),
        )
        .map(|error| error.to_string())
    }

    fn completion_pages_per_request(&self) -> i64 {
        20
    }

    fn completion_page_tokens(&self) -> usize {
        self.page_tokens
    }

    fn completion_prefix_admit(
        &mut self,
        lives: &[Live],
        slot: usize,
        ids: &[u32],
        budget: u32,
        _streaming: bool,
        _reasoning_expected: bool,
        page_base: i64,
        _cache_salt: Option<crate::prefix_cache::CacheSalt>,
    ) -> Result<PrefixAdmission, PrefixNoRow> {
        let (snapshot_slot, removed) = {
            let mut released = Vec::new();
            let mut park_victims = Vec::new();
            let mut ring = SnapshotRing {
                slot_lo: self.slot_lo,
                slot_hi: self.slot_hi,
                snapshot_row_lo: self.snapshot_row_lo,
                page_tokens: self.page_tokens,
                max_batch: self.max_batch,
                snapshot_pages: &self.snapshot_pages,
                next_slot: &mut self.next_slot,
                cached: &mut self.cached,
                reserved_snapshots: &mut self.reserved,
                released: &mut released,
                park_victims: &mut park_victims,
            };
            ring.fresh_slot(lives, slot, ids, budget, page_base, None)
        };
        if removed > 0 {
            self.hook.invalidated(removed as u64);
        }
        let snapshot_slot = snapshot_slot.ok_or(PrefixNoRow)?;
        let ticket = self.hook.grant_fresh();
        Ok(fresh_prefix_admission(
            advance_generation(&mut self.generation),
            Some(ticket),
            snapshot_slot,
            page_base,
            Some(PrefixDecisionView::miss()),
        ))
    }

    fn completion_pool(&self) -> Option<&PagePool> {
        None
    }

    fn completion_compose_pool_pages(
        &self,
        _resume: &crate::contract_stage::Resume,
        _admission: KvPoolAdmission,
    ) -> Result<(Vec<i32>, ember_core::PageLease)> {
        anyhow::bail!("the CPU lane host has no KV pool")
    }

    fn completion_lease_admission(
        &mut self,
        lives: &mut [Live],
        ids: &[u32],
        budget: u32,
        resume: &mut crate::contract_stage::Resume,
        ceiling: Option<u64>,
    ) -> Result<()> {
        let mut released = Vec::new();
        let invalidated = lease_admission_with(
            LeaseState {
                page_tokens: self.page_tokens,
                snapshot_row_lo: self.snapshot_row_lo,
                snapshot_pages: &self.snapshot_pages,
                scratch_width: Some(self.max_batch),
                cached: &mut self.cached,
                reserved_snapshots: &mut self.reserved,
                released: &mut released,
            },
            lives,
            ids,
            budget,
            resume,
            ceiling,
        )?;
        if invalidated > 0 {
            self.hook.invalidated(invalidated as u64);
        }
        Ok(())
    }

    fn completion_lane_page_ceiling(&self, _slot: usize) -> Option<u64> {
        Some(4096)
    }

    fn completion_active(&mut self) -> Option<ActiveRequests> {
        Some(ActiveRequests::enter(&self.metrics))
    }

    fn completion_tokenizer(&self) -> &ember_core::Tokenizer {
        &self.tokenizer
    }

    fn completion_finish_hit(
        &mut self,
        ticket: Option<Ticket>,
        prefix_len: usize,
        prefix_slot: i64,
        snapshot_slot: i64,
    ) {
        finish_prefix_hit(
            &mut self.hook,
            &mut self.cached,
            &mut self.reserved,
            ticket,
            prefix_len,
            prefix_slot,
            snapshot_slot,
            self.page_tokens as u32,
        );
    }

    fn completion_store(&mut self, _lane: &mut Live, _arm: StateArm, store_prefix: bool) -> bool {
        // Exercise the production decision (only a distinct prompt's first
        // choice asks to store), but this host has no signed cache identity
        // to publish; the store is suppressed exactly like a short prompt.
        if store_prefix {
            self.store_attempts += 1;
        }
        false
    }

    fn completion_finish_miss(&mut self, ticket: Option<Ticket>, stored: bool, snapshot_slot: i64) {
        finish_prefix_miss(
            &mut self.hook,
            &mut self.reserved,
            ticket,
            stored,
            snapshot_slot,
        );
    }

    fn completion_finish_refused(
        &mut self,
        ticket: Option<Ticket>,
        prefix_slot: i64,
        snapshot_slot: i64,
    ) {
        finish_prefix_refused(
            &mut self.hook,
            &mut self.cached,
            &mut self.reserved,
            ticket,
            prefix_slot,
            snapshot_slot,
        );
    }

    fn completion_abandon(&mut self, ticket: Option<Ticket>, prefix_slot: i64, snapshot_slot: i64) {
        abandon_prefix_admission(
            &mut self.hook,
            &mut self.cached,
            &mut self.reserved,
            ticket,
            prefix_slot,
            snapshot_slot,
        );
    }

    fn completion_record_answer(
        &mut self,
        prompt: usize,
        completion: usize,
        cached: usize,
        token: Option<&std::sync::Arc<str>>,
    ) {
        record_answer(&mut self.metrics, prompt, completion, cached, 0, token);
    }

    fn completion_fence_lane(&mut self, _lane: &Live) {
        // The CPU completion host has no CUDA launch to drain.
    }
}

impl CompletionLaneOps for RealCompletionOps {
    #[allow(clippy::too_many_arguments)]
    fn admit_completion(
        &mut self,
        conn: NetConn,
        req: serde_json::Value,
        input: CompletionInput,
        slot: usize,
        lives: &mut [Live],
        group: &std::rc::Rc<std::cell::RefCell<CompletionGroupState>>,
        plan: &CompletionPlan,
        index: usize,
        prompt_index: usize,
        distinct_prompt: usize,
        prompt_text: String,
        choice_index: usize,
    ) -> Result<Live, CompletionGroupRefusal> {
        if self.refused_index == Some(index) {
            return Err(CompletionGroupRefusal::Protocol(
                ProtocolError::bad_request("fake lane admission refusal"),
            ));
        }
        let lane = admit_completion_lane_with(
            self,
            conn,
            req,
            input,
            slot,
            lives,
            group,
            plan,
            index,
            prompt_index,
            distinct_prompt,
            prompt_text,
            choice_index,
        )?;
        self.admitted.push((
            index,
            slot,
            lane.resume.generation,
            lane.resume.snapshot_slot,
        ));
        Ok(lane)
    }

    fn stage_completion(&mut self, lanes: &mut [Live]) -> Result<()> {
        let mut slots: Vec<i64> = lanes.iter().map(|lane| lane.slot).collect();
        slots.sort_unstable();
        slots.dedup();
        assert_eq!(slots.len(), lanes.len(), "each wave slot is unique");
        let mut rows: Vec<i64> = lanes.iter().map(|lane| lane.resume.snapshot_slot).collect();
        rows.sort_unstable();
        rows.dedup();
        assert_eq!(
            rows.len(),
            lanes.len(),
            "each live lane owns a snapshot row"
        );
        Ok(())
    }

    fn prepare_completion(&mut self, lane: &mut Live) -> Result<()> {
        self.prepared += 1;
        if lane.completion.as_ref().map(|choice| choice.index) == Some(0) {
            // First-token EOS: no text, stop, one generated token.
            lane.out.clear();
            lane.generated = 1;
            lane.stopped = true;
            lane.done = true;
        }
        Ok(())
    }

    fn decode_completion(&mut self, lives: &mut Vec<Live>, step: i64) -> Result<Vec<Live>> {
        self.decoded += 1;
        if self.cancel_on_first_decode {
            self.cancel_on_first_decode = false;
            for lane in lives.iter_mut() {
                if self.cancel_keeps_checkpoint {
                    // The prefill completed and its accepted prompt snapshot
                    // is this lane's final checkpoint; no ladder is pending.
                    lane.cache_boundary = 16;
                    lane.session_boundary = 16;
                }
                lane.completion
                    .as_ref()
                    .unwrap()
                    .group
                    .borrow_mut()
                    .cancelled = true;
            }
            return Ok(Vec::new());
        }
        if self.fail_decode_at == Some(self.decoded) {
            return Err(anyhow::anyhow!("forced completion decode failure"));
        }
        for lane in lives.iter_mut() {
            let index = lane.completion.as_ref().unwrap().index;
            match index {
                1 if lane.generated == 0 => {
                    lane.out.push(4);
                    lane.generated = 1;
                    lane.done = true;
                }
                2 if lane.generated == 0 => {
                    lane.out.push(1);
                    lane.generated = 1;
                }
                2 if lane.generated == 1 => {
                    lane.out.push(2);
                    lane.generated = 2;
                    lane.stopped = true;
                    lane.done = true;
                }
                3 if lane.generated == 0 => {
                    lane.out.push(5);
                    lane.generated = 1;
                    lane.done = true;
                }
                _ => {
                    lane.done = true;
                }
            }
        }
        let mut keep = Vec::with_capacity(lives.len());
        let mut done = Vec::new();
        for lane in std::mem::take(lives) {
            if lane.done {
                done.push(lane);
            } else {
                keep.push(lane);
            }
        }
        *lives = keep;
        let _ = step;
        Ok(done)
    }

    fn finish_completion(
        &mut self,
        conn: &mut NetConn,
        lane: Live,
        group: &std::rc::Rc<std::cell::RefCell<CompletionGroupState>>,
    ) -> Result<()> {
        let index = lane.completion.as_ref().unwrap().index;
        self.finished.push(index);
        finish_completion_lane_with(self, conn, lane, group)
    }

    fn release_completion(&mut self, lanes: &mut [Live]) {
        self.released += lanes.len();
        release_lane_admissions(
            lanes,
            &mut self.cached,
            &mut self.reserved,
            &mut self.hook,
            &mut self.metrics,
        );
    }

    /// The cut arm over the production settlement helper: a lane whose prompt
    /// checkpoint completed keeps it (hit/miss/store); every other lane is
    /// released. This mirrors `Serving::release_completion_cut_lanes` through
    /// the same helper, so the CPU harness cannot drift from the finalizer.
    fn release_completion_cut(&mut self, lanes: &mut [Live]) {
        for lane in lanes.iter_mut() {
            if lane.cut_keeps_checkpoint() {
                crate::serve::completion::settle_completion_prefix(self, lane);
            } else {
                self.released += 1;
                self.completion_abandon(
                    lane.prefix_ticket.take(),
                    lane.resume.prefix_slot,
                    lane.resume.snapshot_slot,
                );
            }
        }
    }

    fn note_completion_offline(&mut self, _id: &str, _tokens: usize) {}
}

pub(crate) fn completion_test_inputs(plan: &CompletionPlan) -> Vec<CompletionInput> {
    plan.prompts
        .iter()
        .map(|_| CompletionInput {
            ids: vec![1],
            budget: 4,
            eos: EosPolicy::default(),
            token_stops: Vec::new(),
            sampling: ember_core::stage::Sampling::default(),
            reasoning_expected: false,
            session_boundary: 0,
            test: TestControls::default(),
            cache_salt: None,
            prefix_requirement: PrefixRequirement::default(),
        })
        .collect()
}

/// The first `/health` 200 a boot serves must name the warm it is running.
/// The production boot installs the plan at the row-source open, before the
/// front accepts, so the probe reads the installed counters instead of the
/// inactive default a start-after-front boot reported as `off`. The child
/// process isolates the process-wide install from every other test.
#[test]
fn the_first_health_200_on_a_warming_boot_says_warming() {
    if !run_isolated_test() {
        return;
    }
    use std::io::{Read as _, Write as _};

    let dir =
        std::env::temp_dir().join(format!("ember-engram-first-health-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("the plane directory");
    let plane_path = dir.join("weights.bin");
    let weights = 64 * 1024u64;
    let mut plane = std::fs::File::create(&plane_path).expect("the plane file");
    plane
        .write_all(&vec![0u8; weights as usize + 1])
        .expect("the plane bytes");
    drop(plane);
    let source = ember_core::engram::RowSource::mapped(
        1,
        1,
        weights,
        1,
        ember_core::engram::PlaneRef {
            offset: 0,
            bytes: weights,
        },
        ember_core::engram::PlaneRef {
            offset: weights,
            bytes: 1,
        },
        std::fs::File::open(&plane_path).expect("open the plane"),
    )
    .expect("map the plane");
    let warm = ember_core::engram::resident::EngramResidentWarm::new(
        vec![ember_core::engram::resident::WarmPlane {
            file: plane_path,
            offset: 0,
            bytes: weights,
            mapped: source.mapped_weights().expect("mapped weights"),
        }],
        ember_core::engram::resident::WarmPolicy {
            bytes_per_second: 0,
            chunk_bytes: weights,
            page_lock: ember_core::engram::resident::PageLock::Off,
        },
    );
    let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).expect("bind");
    let addr = listener.local_addr().expect("the front address");
    let (jobs, _work) = std::sync::mpsc::sync_channel::<Job>(1);
    static PENDING: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let config = front::FrontConfig {
        world: None,
        limit: std::sync::Arc::new(crate::accept::Limit::bounded(4).expect("limit")),
        read_timeout: std::time::Duration::from_secs(5),
        pending_limit: 4,
        pending: &PENDING,
        malformed_reads: std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0)),
        wave_delivery: std::sync::Arc::new(WaveDelivery::default()),
        context_dead: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
        graphs_ready: std::sync::Arc::new(GraphSeedStatus::complete()),
        metrics_snapshot: std::sync::Arc::new(front::MetricsSnapshot::default()),
        cors_origins: Vec::new(),
        self_test: None,
        lane_witness: Default::default(),
        drain: &crate::serve::drain::GLOBAL,
        dp_ep_pre_prep: None,
        discovery: None,
    };
    // The production boot installs the plan when it opens the row sources,
    // before the front exists; this child installs it at the same point in its
    // own sequence.
    let finish_warm = crate::engram_resident::hold_next_pass();
    crate::engram_resident::start(ember_core::engram::WarmPlan::Planned(warm));
    start_front(listener, jobs, config, std::time::Instant::now());
    let mut stream = std::net::TcpStream::connect(addr).expect("connect the front");
    stream
        .set_read_timeout(Some(std::time::Duration::from_secs(5)))
        .expect("the read timeout");
    stream
        .write_all(b"GET /health HTTP/1.1\r\nHost: test\r\nConnection: close\r\n\r\n")
        .expect("the health request");
    let mut reply = String::new();
    stream.read_to_string(&mut reply).expect("the health reply");
    assert!(reply.starts_with("HTTP/1.1 200 OK\r\n"), "{reply}");
    let body = reply.split_once("\r\n\r\n").expect("the reply body").1;
    let body: serde_json::Value = serde_json::from_str(body).expect("health JSON");
    assert_eq!(body["status"], "ok", "{reply}");
    assert_eq!(
        body["engram_warm"]["state"], "warming",
        "the first 200 on a boot that will warm must not say off: {reply}"
    );
    assert_eq!(body["engram_warm"]["total_bytes"], weights, "{reply}");
    finish_warm();
    std::fs::remove_dir_all(&dir).ok();
}
