//! The `completion` serve tests; moved out of `serve.rs` unchanged (wave 3).
use super::protocol::{dsv41_package_sampling_with_temperature_range, status_line};
use super::*;
#[test]
fn forced_decode_plan_requires_the_gate_and_a_matching_budget_and_geometry() {
    let tokenizer = wire_tokenizer();
    let geometry = LogprobGeometry {
        frames: 2,
        lanes: 4,
        positions: 8,
        fields: 42,
        top_k: 20,
        selection_ids: true,
    };
    // An ordinary completions request must not evaluate the package
    // vocabulary at all: the earlier check note measured a 500 there for a
    // declaration above u32::MAX.
    let plain = completion_plan(
        &tokenizer,
        &serde_json::json!({"prompt": "hello", "max_tokens": 4}),
    )
    .expect("parses without forced_tokens");
    assert!(
        forced_decode_plan(&plain, true, false, Some(&geometry), None, || {
            panic!("the vocabulary must not be read without forced_tokens")
        })
        .expect("an ordinary request")
        .is_none()
    );
    let plan = completion_plan(
        &tokenizer,
        &serde_json::json!({
            "prompt": "hello", "max_tokens": 4, "forced_tokens": [1, 2, 3]
        }),
    )
    .expect("forced_tokens parses without a logprob control");
    // The gate refusal is the typed 400, before the vocabulary bound.
    let error = forced_decode_plan(&plan, false, false, Some(&geometry), None, || {
        panic!("the gate refusal precedes the vocabulary check")
    })
    .expect_err("the gate is off");
    assert!(error.message.contains("--diagnostic-forced-decode"));
    let forced = forced_decode_plan(&plan, true, false, Some(&geometry), None, || Ok(100))
        .expect("the reference request validates")
        .expect("a forced plan");
    assert_eq!(forced.tokens, vec![1, 2, 3]);
    assert_eq!(forced.logprobs.plan.top, 20);
    assert!(forced.logprobs.tokens_as_token_ids);

    let too_short = completion_plan(
        &tokenizer,
        &serde_json::json!({
            "prompt": "hello", "max_tokens": 4, "forced_tokens": [1, 2, 3, 4]
        }),
    )
    .expect("parses");
    let error = forced_decode_plan(&too_short, true, false, Some(&geometry), None, || Ok(100))
        .expect_err("four forced steps leave no launch");
    assert!(error.message.contains("allows 3"));

    let out_of_vocab = completion_plan(
        &tokenizer,
        &serde_json::json!({
            "prompt": "hello", "max_tokens": 2, "forced_tokens": [100]
        }),
    )
    .expect("parses");
    let error = forced_decode_plan(&out_of_vocab, true, false, Some(&geometry), None, || {
        Ok(100)
    })
    .expect_err("id 100 is outside a 100-token vocabulary");
    assert!(error.message.contains("outside the package vocabulary"));

    let no_geometry = completion_plan(
        &tokenizer,
        &serde_json::json!({
            "prompt": "hello", "max_tokens": 2, "forced_tokens": [1]
        }),
    )
    .expect("parses");
    let error = forced_decode_plan(&no_geometry, true, false, None, None, || Ok(100))
        .expect_err("forced decode needs the logprob table");
    assert_eq!(error.code, Some("logprobs_unavailable"));

    let streamed = completion_plan(
        &tokenizer,
        &serde_json::json!({
            "prompt": "hello", "max_tokens": 2, "forced_tokens": [1], "stream": true
        }),
    )
    .expect("parses");
    let error = forced_decode_plan(&streamed, true, false, Some(&geometry), None, || Ok(100))
        .expect_err("streaming is refused");
    assert!(error.message.contains("stream=false"));

    let multi = completion_plan(
        &tokenizer,
        &serde_json::json!({
            "prompt": "hello", "max_tokens": 2, "forced_tokens": [1], "n": 2
        }),
    )
    .expect("parses");
    let error = forced_decode_plan(&multi, true, false, Some(&geometry), None, || Ok(100))
        .expect_err("n>1 is refused");
    assert!(error.message.contains("single-choice"));

    let mtp = completion_plan(
        &tokenizer,
        &serde_json::json!({
            "prompt": "hello", "max_tokens": 2, "forced_tokens": [1]
        }),
    )
    .expect("parses");
    let error = forced_decode_plan(&mtp, true, true, Some(&geometry), None, || Ok(100))
        .expect_err("MTP is refused");
    assert!(error.message.contains("--no-mtp"));
}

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
    let plan =
        completion_plan_with_eos_gate(&tokenizer, &body, false, true, false, None, None, true)
            .expect("the benchmark gate admits both controls");
    assert_eq!(plan.body["ignore_eos"], serde_json::json!(true));
    assert_eq!(plan.body["min_tokens"], serde_json::json!(3));
    assert_eq!(plan.body["max_tokens"], serde_json::json!(16));
}

#[test]
fn zero_budget_stream_emits_every_choice_and_one_done() {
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
        req: plan.prompts[prompt_index].body.clone(),
        reply: LaneReply::Chat,
        ids: vec![1],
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
        reasoning_expected: false,

        logprob_answer_started: true,
        streaming,
        sent: 0,
        publication: PublicationState::default(),
        gone: false,
        cache_boundary: 0,
        session_boundary: 0,
        resume: wire_resume(0),
        prefix_ticket: None,
        hit_refused: false,
        prefix_view: None,
        pages: Vec::new(),
        pool_lease: None,
        prefix_tag: 0,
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
        completion: Some(CompletionLane {
            group: std::rc::Rc::clone(group),
            index,
            prompt_index,
            first_choice: index.is_multiple_of(plan.request.n.max(1)),
            prompt_text: prompt_text.to_string(),
            store_prefix: false,
            echo_sent: false,
        }),
        generated,
        prefill: None,
        per_request: RequestTiming::default(),
        mtp: None,
        mtp_launches: 0,
        mtp_prefill: None,
        state_arm: StateArm::Dense,
        checkpoint_arm: None,
        prefill_cohort: 1,
        failure: None,
        active: None,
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
    /// The wait a pre-fix driver would enter on the decode *after* the stop,
    /// followed by a publication for every live lane: the wrong result.
    pub(crate) block_after_stop: Option<std::time::Duration>,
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
            block_after_stop: None,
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
        lane.ids = input.ids;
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
            // A real device would instead park in the wait this sleep
            // stands in for.
            if let Some(delay) = self.block_after_stop.take() {
                std::thread::sleep(delay);
            }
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
    ) -> Result<PrefixAdmission, PrefixNoRow> {
        let (snapshot_slot, removed) = {
            let mut released = Vec::new();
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
            };
            ring.fresh_slot(lives, slot, ids, budget, page_base)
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
                max_batch: self.max_batch,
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

    fn completion_store(
        &mut self,
        _ids: &[u32],
        _cache_boundary: usize,
        _session_boundary: usize,
        _reasoning_expected: bool,
        _snapshot_slot: i64,
        _page_base: i64,
        _pages: &[i32],
        _lease: Option<&mut ember_core::PageLease>,
        _page_count: usize,
        _arm: StateArm,
        store_prefix: bool,
    ) -> bool {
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

    fn completion_record_answer(&mut self, prompt: usize, completion: usize, cached: usize) {
        record_answer(&mut self.metrics, prompt, completion, cached, 0);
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
        })
        .collect()
}

/// The production wave driver with a deterministic engine: two waves of two
/// choices, different finish reasons, early finish, fresh generations per
/// wave, ascending buffered indices and aggregate usage.
#[test]
fn completion_group_driver_admits_waves_and_finishes_early_choices() {
    let tokenizer = wire_tokenizer();
    let (plan, group) = completion_test_group(
        &tokenizer,
        serde_json::json!({"prompt": ["hello", "world"], "n": 2, "max_tokens": 4}),
    );
    let inputs = completion_test_inputs(&plan);
    let (mut conn, client) = pair();
    let mut ops = FakeCompletionOps::new(tokenizer);
    if drive_completion_group(&mut ops, &mut conn, &plan, &inputs, &group, 2).is_err() {
        panic!("driver completes");
    }
    assert_eq!(
        ops.admitted,
        vec![(0, 0, 1), (1, 1, 1), (2, 0, 2), (3, 1, 2)],
        "two waves, slots reused only after the first wave finished"
    );
    assert_eq!(
        ops.generations,
        vec![1, 1, 2, 2],
        "fresh generation per wave"
    );
    assert_eq!(ops.prepared, 4);
    assert!(ops.decoded >= 2, "choice 2 needs a second decode step");
    assert_eq!(ops.finished, vec![0, 1, 3, 2], "early finish order");
    assert_eq!(ops.released, 0, "no lane needs an abort release");
    drop(conn);
    let body = json_body(&read_reply(client));
    assert_eq!(body["choices"].as_array().map(Vec::len), Some(4));
    let expected = [
        ("", "stop"),
        ("hello", "length"),
        ("hi there", "stop"),
        ("world", "length"),
    ];
    for (index, (text, finish)) in expected.iter().enumerate() {
        assert_eq!(body["choices"][index]["index"], index as u64);
        assert_eq!(body["choices"][index]["text"], *text);
        assert_eq!(body["choices"][index]["finish_reason"], *finish);
    }
    assert_eq!(body["usage"]["prompt_tokens"], 2);
    assert_eq!(body["usage"]["completion_tokens"], 5);
}

/// A cancelled wave releases the lanes it admitted and writes no body.
#[test]
fn completion_group_driver_cancelled_wave_releases_and_writes_nothing() {
    let tokenizer = wire_tokenizer();
    let (plan, group) = completion_test_group(
        &tokenizer,
        serde_json::json!({"prompt": ["hello", "world"], "n": 2, "max_tokens": 4}),
    );
    let inputs = completion_test_inputs(&plan);
    let (mut conn, client) = pair();
    let mut ops = FakeCompletionOps::new(tokenizer);
    ops.cancel_on_first_decode = true;
    if drive_completion_group(&mut ops, &mut conn, &plan, &inputs, &group, 2).is_err() {
        panic!("cancel is not an error");
    }
    assert_eq!(ops.released, 1, "only the one live lane is released");
    assert_eq!(ops.finished, vec![0], "only the choice finished in prepare");
    drop(conn);
    assert_eq!(read_reply(client), "", "a cancelled group writes no body");
}

/// A pre-header admission refusal stays typed; one after the header is an
/// engine failure and must not attempt a second status line.
#[test]
fn completion_group_driver_refusal_is_typed_only_before_the_header() {
    let tokenizer = wire_tokenizer();
    let (buffered, buffered_group) = completion_test_group(
        &tokenizer,
        serde_json::json!({"prompt": ["hello", "world"], "n": 2, "max_tokens": 4}),
    );
    let buffered_inputs = completion_test_inputs(&buffered);
    let (mut conn, _client) = pair();
    let mut ops = FakeCompletionOps::new(wire_tokenizer());
    ops.refuse_on_wave = Some(1);
    let refused = drive_completion_group(
        &mut ops,
        &mut conn,
        &buffered,
        &buffered_inputs,
        &buffered_group,
        2,
    );
    assert!(matches!(refused, Err(CompletionGroupFailure::Refusal(_))));
    assert!(
        !conn.started,
        "a pre-header refusal has not written a status"
    );

    let (streaming, streaming_group) = completion_test_group(
        &tokenizer,
        serde_json::json!({
            "prompt": ["hello", "world"], "n": 2, "max_tokens": 4, "stream": true
        }),
    );
    let streaming_inputs = completion_test_inputs(&streaming);
    let (mut conn, _client) = pair();
    let mut ops = FakeCompletionOps::new(tokenizer);
    ops.refuse_on_wave = Some(2);
    let refused = drive_completion_group(
        &mut ops,
        &mut conn,
        &streaming,
        &streaming_inputs,
        &streaming_group,
        2,
    );
    assert!(matches!(refused, Err(CompletionGroupFailure::Error(_))));
    assert!(conn.started, "the first wave already wrote the SSE header");
}

/// Since the speculative refusal names `--no-mtp`; this pins the
/// driver's wording at the source (the grammar/logprob/forced-decode
/// refusal sites carry their own pins).
#[test]
fn completion_group_boot_refusals_name_their_escapes() {
    let multi_rank = completion_group_boot_refusal(true, true, true);
    let Some(CompletionGroupRefusal::Protocol(error)) = multi_rank else {
        panic!("multi-rank is a protocol refusal");
    };
    assert!(
        error.message.contains("one prompt per request"),
        "the multi-rank refusal names its escape: {}",
        error.message
    );
    let speculative = completion_group_boot_refusal(false, true, true);
    let Some(CompletionGroupRefusal::Protocol(error)) = speculative else {
        panic!("the speculative boot is a protocol refusal");
    };
    assert!(
        error.message.contains("--no-mtp"),
        "the speculative refusal names its escape: {}",
        error.message
    );
    let no_contract = completion_group_boot_refusal(false, false, false);
    let Some(CompletionGroupRefusal::Protocol(error)) = no_contract else {
        panic!("a contractless boot is a protocol refusal");
    };
    assert!(
        error.message.contains("--contract"),
        "the contract refusal names its escape: {}",
        error.message
    );
    assert!(
        completion_group_boot_refusal(false, false, true).is_none(),
        "a conformant boot serves the group"
    );
}

/// Drive the production wave driver, admission and
/// finalization bodies over real prefix tickets, the real snapshot-ring
/// allocator, real lease admission and the real generation counter. Only
/// the CUDA stage/prepare/decode transitions are deterministic.
#[test]
fn completion_group_real_lanes_advance_generations_and_release_reservations() {
    let tokenizer = wire_tokenizer();
    let (plan, group) = completion_test_group(
        &tokenizer,
        serde_json::json!({"prompt": ["hello", "world"], "n": 2, "max_tokens": 4}),
    );
    let inputs = completion_test_inputs(&plan);
    let (mut conn, client) = pair();
    let mut ops = RealCompletionOps::new(tokenizer);
    assert!(
        drive_completion_group(&mut ops, &mut conn, &plan, &inputs, &group, 2).is_ok(),
        "real lane group completes"
    );
    assert_eq!(
        ops.admitted,
        vec![(0, 0, 1, 9), (1, 1, 2, 10), (2, 0, 3, 11), (3, 1, 4, 12)],
        "every admission advances the real generation; slot reuse gets a new row and generation"
    );
    assert_eq!(ops.prepared, 4);
    assert_eq!(ops.finished, vec![0, 1, 3, 2], "early finish order");
    assert_eq!(
        ops.released, 0,
        "a completed group releases no admitted lane"
    );
    assert_eq!(
        ops.store_attempts, 2,
        "one store decision per distinct prompt"
    );
    assert_eq!(ops.hook.open_tickets(), 0, "every admitted ticket closed");
    let prefix = ops.hook.metrics();
    assert_eq!(prefix.misses, 4, "four completed full prefills");
    assert_eq!(prefix.releases, 0, "no completed lane was abandoned");
    assert_eq!(
        prefix.hook_faults, 0,
        "every ticket closed with its own kind"
    );
    assert!(
        ops.reserved.is_empty(),
        "every completed lane returned its snapshot reservation"
    );
    assert_eq!(ops.active(), 0, "ember_active_requests returned to zero");
    drop(conn);
    let body = json_body(&read_reply(client));
    assert_eq!(body["choices"].as_array().map(Vec::len), Some(4));
    assert_eq!(body["usage"]["prompt_tokens"], 2);
    assert_eq!(body["usage"]["completion_tokens"], 5);
}

/// Duplicate prompt values are two prompt-usage rows, while only the first
/// position's first choice publishes a prefix. The real admission still
/// gives every choice its own ticket/row and the real finalization closes
/// all of them.
#[test]
fn completion_group_real_lanes_count_duplicate_prompts_per_position() {
    let tokenizer = wire_tokenizer();
    let (plan, group) = completion_test_group(
        &tokenizer,
        serde_json::json!({
            "prompt": ["hello", "hello"], "n": 2, "max_tokens": 4
        }),
    );
    let inputs = completion_test_inputs(&plan);
    let (mut conn, client) = pair();
    let mut ops = RealCompletionOps::new(tokenizer);
    assert!(
        drive_completion_group(&mut ops, &mut conn, &plan, &inputs, &group, 4).is_ok(),
        "duplicate prompts complete"
    );
    assert_eq!(ops.admitted.len(), 4);
    assert_eq!(ops.store_attempts, 1, "only the first position publishes");
    assert_eq!(ops.hook.open_tickets(), 0);
    assert_eq!(ops.hook.metrics().misses, 4);
    assert!(ops.reserved.is_empty());
    assert_eq!(ops.active(), 0);
    drop(conn);
    let body = json_body(&read_reply(client));
    assert_eq!(body["choices"].as_array().map(Vec::len), Some(4));
    assert_eq!(
        body["usage"]["prompt_tokens"], 2,
        "two submitted prompt positions, even when their values are equal"
    );
    assert_eq!(body["usage"]["completion_tokens"], 5);
}

/// A decode failure beside an already-finished sibling releases only the
/// live lane through the real ticket/snapshot lifecycle and writes no
/// second status line.
#[test]
fn completion_group_real_lane_decode_failure_releases_live_siblings() {
    let tokenizer = wire_tokenizer();
    let (plan, group) = completion_test_group(
        &tokenizer,
        serde_json::json!({"prompt": ["hello", "world"], "n": 2, "max_tokens": 4}),
    );
    let inputs = completion_test_inputs(&plan);
    let (mut conn, client) = pair();
    let mut ops = RealCompletionOps::new(tokenizer);
    ops.fail_decode_at = Some(1);
    let result = drive_completion_group(&mut ops, &mut conn, &plan, &inputs, &group, 2);
    assert!(result.is_err(), "the decode failure propagates");
    assert_eq!(ops.finished, vec![0], "the prepared sibling finished first");
    assert_eq!(ops.released, 1, "only the still-live sibling is released");
    assert_eq!(
        ops.hook.open_tickets(),
        0,
        "no ticket leaked past the failure"
    );
    let prefix = ops.hook.metrics();
    assert_eq!(prefix.misses, 1, "the finished sibling closed as a miss");
    assert_eq!(prefix.releases, 1, "the live sibling closed as a release");
    assert_eq!(prefix.hook_faults, 0);
    assert!(ops.reserved.is_empty(), "no snapshot row leaked");
    assert_eq!(ops.active(), 0, "the failed lane dropped its active guard");
    drop(conn);
    assert_eq!(
        read_reply(client),
        "",
        "a failed buffered group writes no body"
    );
}

/// Cancellation releases every still-live real lane and leaves no ticket or
/// snapshot reservation behind.
#[test]
fn completion_group_real_lane_cancellation_releases_everything() {
    let tokenizer = wire_tokenizer();
    let (plan, group) = completion_test_group(
        &tokenizer,
        serde_json::json!({"prompt": ["hello", "world"], "n": 2, "max_tokens": 4}),
    );
    let inputs = completion_test_inputs(&plan);
    let (mut conn, client) = pair();
    let mut ops = RealCompletionOps::new(tokenizer);
    ops.cancel_on_first_decode = true;
    assert!(
        drive_completion_group(&mut ops, &mut conn, &plan, &inputs, &group, 2).is_ok(),
        "cancel is a clean group exit"
    );
    assert_eq!(ops.finished, vec![0], "only the prepared choice finished");
    assert_eq!(ops.released, 1, "the live sibling is released");
    assert_eq!(ops.hook.open_tickets(), 0);
    assert_eq!(ops.hook.metrics().releases, 1);
    assert!(ops.reserved.is_empty());
    assert_eq!(ops.active(), 0);
    drop(conn);
    assert_eq!(read_reply(client), "", "a cancelled group writes no body");
}

/// Four real lane finalizations over one loopback socket: two prompts × two
/// choices, different lengths and finish reasons, early finish before the
/// siblings. The stream carries one terminal chunk per choice index, one
/// usage chunk and one `[DONE]`.
#[test]
fn completion_group_streams_indices_early_finish_and_aggregate_usage() {
    let tokenizer = wire_tokenizer();
    let (plan, group) = completion_test_group(
        &tokenizer,
        serde_json::json!({
            "prompt": ["hello", "world"], "n": 2, "max_tokens": 4,
            "stream": true, "stream_options": {"include_usage": true}
        }),
    );
    let (mut conn, client) = pair();
    conn.begin_sse().expect("SSE header");
    let mut lanes: Vec<Option<Live>> = vec![
        Some(completion_test_lane(
            NetConn::new(conn.stream.try_clone().expect("clone")),
            &group,
            &plan,
            0,
            0,
            "hello",
            vec![1, 2],
            true,
            3,
        )),
        Some(completion_test_lane(
            NetConn::new(conn.stream.try_clone().expect("clone")),
            &group,
            &plan,
            1,
            0,
            "hello",
            vec![4],
            false,
            1,
        )),
        Some(completion_test_lane(
            NetConn::new(conn.stream.try_clone().expect("clone")),
            &group,
            &plan,
            2,
            1,
            "world",
            Vec::new(),
            true,
            1,
        )),
        Some(completion_test_lane(
            NetConn::new(conn.stream.try_clone().expect("clone")),
            &group,
            &plan,
            3,
            1,
            "world",
            vec![5, 1],
            false,
            2,
        )),
    ];
    // Early finish order: choice 2 first, then 0, 3, 1.
    let finish_order = [2usize, 0, 3, 1];
    for index in finish_order {
        let lane = lanes[index].as_mut().expect("lane");
        stream_completion_delta(lane, &tokenizer, true).expect("delta");
    }
    for (position, index) in finish_order.into_iter().enumerate() {
        let mut lane = lanes[index].take().expect("lane");
        let (text, finish) = completion_choice_text(&tokenizer, &lane).expect("render");
        let summary = publish_completion_choice(&mut conn, &mut lane, &group, text, finish);
        assert_eq!(summary.is_some(), position == 3, "only the last finishes");
    }
    drop(lanes);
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
    let mut text_by_index = std::collections::BTreeMap::new();
    let mut finishes = Vec::new();
    let mut usage = None;
    for frame in &frames {
        if frame["choices"].as_array().is_some_and(Vec::is_empty) {
            usage = Some(frame["usage"].clone());
            continue;
        }
        let choice = &frame["choices"][0];
        let index = choice["index"].as_u64().expect("index") as usize;
        if choice["finish_reason"].is_null() {
            text_by_index
                .entry(index)
                .or_insert_with(String::new)
                .push_str(choice["text"].as_str().expect("text"));
        } else {
            finishes.push((index, choice["finish_reason"].as_str().unwrap().to_string()));
            assert_eq!(choice["text"], "");
        }
    }
    assert_eq!(
        text_by_index,
        std::collections::BTreeMap::from([
            (0, "hi there".to_string()),
            (1, "hello".to_string()),
            (3, "worldhi".to_string()),
        ]),
        "each choice streams only its own text"
    );
    assert_eq!(
        finishes,
        vec![
            (2, "stop".to_string()),
            (0, "stop".to_string()),
            (3, "length".to_string()),
            (1, "length".to_string())
        ]
    );
    let usage = usage.expect("usage chunk");
    assert_eq!(
        usage["prompt_tokens"], 2,
        "two submitted prompts, once each"
    );
    assert_eq!(usage["completion_tokens"], 7);
    assert_eq!(usage["total_tokens"], 9);
    assert_eq!(usage["prompt_tokens_details"]["cached_tokens"], 0);
    assert!(reply.ends_with("data: [DONE]\n\n"), "{reply}");
    assert!(!reply.contains("chat.completion"));
}

/// The buffered body comes after every choice finished, in ascending index
/// order even when the lanes finished out of order; echo prepends each
/// choice's own prompt and usage sums the generated tokens.
#[test]
fn completion_group_buffered_sorts_choices_and_sums_usage() {
    let tokenizer = wire_tokenizer();
    let (plan, group) = completion_test_group(
        &tokenizer,
        serde_json::json!({
            "prompt": ["hello", "world"], "n": 2, "max_tokens": 4, "echo": true
        }),
    );
    let (mut conn, client) = pair();
    let mut lanes: Vec<Option<Live>> = vec![
        Some(completion_test_lane(
            NetConn::new(conn.stream.try_clone().expect("clone")),
            &group,
            &plan,
            0,
            0,
            "hello",
            vec![1, 2],
            true,
            3,
        )),
        Some(completion_test_lane(
            NetConn::new(conn.stream.try_clone().expect("clone")),
            &group,
            &plan,
            1,
            0,
            "hello",
            vec![4],
            false,
            1,
        )),
        Some(completion_test_lane(
            NetConn::new(conn.stream.try_clone().expect("clone")),
            &group,
            &plan,
            2,
            1,
            "world",
            Vec::new(),
            true,
            1,
        )),
        Some(completion_test_lane(
            NetConn::new(conn.stream.try_clone().expect("clone")),
            &group,
            &plan,
            3,
            1,
            "world",
            vec![5, 1],
            false,
            2,
        )),
    ];
    for index in [1usize, 3, 0, 2] {
        let mut lane = lanes[index].take().expect("lane");
        let (text, finish) = completion_choice_text(&tokenizer, &lane).expect("render");
        publish_completion_choice(&mut conn, &mut lane, &group, text, finish);
    }
    drop(lanes);
    drop(conn);
    let reply = read_reply(client);
    assert!(status_line(&reply).starts_with("HTTP/1.1 200"), "{reply}");
    let body = json_body(&reply);
    assert_eq!(body["object"], "text_completion");
    assert_eq!(body["choices"].as_array().map(Vec::len), Some(4));
    let expected = [
        ("hellohi there", "stop"),
        ("hellohello", "length"),
        ("world", "stop"),
        ("worldworldhi", "length"),
    ];
    for (index, (text, finish)) in expected.iter().enumerate() {
        assert_eq!(body["choices"][index]["index"], index as u64);
        assert_eq!(body["choices"][index]["text"], *text);
        assert_eq!(body["choices"][index]["finish_reason"], *finish);
        assert!(body["choices"][index].get("message").is_none());
    }
    assert_eq!(body["usage"]["prompt_tokens"], 2);
    assert_eq!(body["usage"]["completion_tokens"], 7);
    assert_eq!(body["usage"]["total_tokens"], 9);
    assert_eq!(body["usage"]["prompt_tokens_details"]["cached_tokens"], 0);
    assert!(body.get("ember").is_none());
}

/// A group larger than one wave continues in a later wave: the second
/// wave's lanes start with empty output and its results do not overwrite
/// the first wave's committed choices. This is the group-level half of the
/// slot-reuse invariant; each wave's admission takes a fresh generation and
/// snapshot row in `admit_completion_lane`.
#[test]
fn completion_group_second_wave_keeps_earlier_choices() {
    let tokenizer = wire_tokenizer();
    let (plan, group) = completion_test_group(
        &tokenizer,
        serde_json::json!({"prompt": ["hello", "world"], "n": 2, "max_tokens": 4}),
    );
    let (mut conn, client) = pair();
    let wave_one = [0usize, 1];
    for index in wave_one {
        let prompt_index = index / 2;
        let mut lane = completion_test_lane(
            NetConn::new(conn.stream.try_clone().expect("clone")),
            &group,
            &plan,
            index,
            prompt_index,
            if prompt_index == 0 { "hello" } else { "world" },
            vec![1 + index as u32],
            false,
            1,
        );
        let (text, finish) = completion_choice_text(&tokenizer, &lane).expect("render");
        publish_completion_choice(&mut conn, &mut lane, &group, text, finish);
    }
    assert_eq!(group.borrow().finished, 2);
    assert_eq!(group.borrow().choices[0].as_ref().unwrap().text, "hi");
    assert!(group.borrow().choices[2].is_none());
    assert!(group.borrow().choices[3].is_none());

    let wave_two = [2usize, 3];
    for lane_index in wave_two {
        let prompt_index = lane_index / 2;
        let mut lane = completion_test_lane(
            NetConn::new(conn.stream.try_clone().expect("clone")),
            &group,
            &plan,
            lane_index,
            prompt_index,
            if prompt_index == 0 { "hello" } else { "world" },
            vec![4 + lane_index as u32 - 2],
            false,
            1,
        );
        let (text, finish) = completion_choice_text(&tokenizer, &lane).expect("render");
        publish_completion_choice(&mut conn, &mut lane, &group, text, finish);
    }
    drop(conn);
    let body = json_body(&read_reply(client));
    assert_eq!(body["choices"][0]["text"], "hi", "wave one kept");
    assert_eq!(body["choices"][1]["text"], " there", "wave one kept");
    assert_eq!(body["choices"][2]["text"], "hello", "wave two own output");
    assert_eq!(body["choices"][3]["text"], "world", "wave two own output");
}

/// Duplicate prompt values still produce independent choices: separate
/// text/finish rows, two submitted prompt positions in usage, no shared
/// output buffer. Equal prompt values may share engine tokenization and a
/// cache entry, but the reference counts two prompt-usage rows.
#[test]
fn completion_group_duplicate_prompts_stay_independent() {
    let tokenizer = wire_tokenizer();
    let (plan, group) = completion_test_group(
        &tokenizer,
        serde_json::json!({
            "prompt": ["hello", "hello"], "n": 2, "max_tokens": 4
        }),
    );
    assert_eq!(
        group.borrow().prompt_tokens,
        vec![1, 1],
        "each submitted prompt position is its own usage row"
    );
    assert_eq!(group.borrow().cached_tokens.len(), 2);
    let (mut conn, client) = pair();
    let mut lanes: Vec<Option<Live>> = vec![
        Some(completion_test_lane(
            NetConn::new(conn.stream.try_clone().expect("clone")),
            &group,
            &plan,
            0,
            0,
            "hello",
            vec![1],
            false,
            1,
        )),
        Some(completion_test_lane(
            NetConn::new(conn.stream.try_clone().expect("clone")),
            &group,
            &plan,
            1,
            0,
            "hello",
            vec![4],
            false,
            1,
        )),
        Some(completion_test_lane(
            NetConn::new(conn.stream.try_clone().expect("clone")),
            &group,
            &plan,
            2,
            1,
            "hello",
            vec![2],
            true,
            2,
        )),
        Some(completion_test_lane(
            NetConn::new(conn.stream.try_clone().expect("clone")),
            &group,
            &plan,
            3,
            1,
            "hello",
            vec![5],
            false,
            1,
        )),
    ];
    for lane in lanes.iter_mut() {
        let mut lane = lane.take().expect("lane");
        let (text, finish) = completion_choice_text(&tokenizer, &lane).expect("render");
        publish_completion_choice(&mut conn, &mut lane, &group, text, finish);
    }
    drop(lanes);
    drop(conn);
    let body = json_body(&read_reply(client));
    assert_eq!(body["choices"][0]["text"], "hi");
    assert_eq!(body["choices"][1]["text"], "hello");
    assert_eq!(body["choices"][2]["text"], " there");
    assert_eq!(body["choices"][2]["finish_reason"], "stop");
    assert_eq!(body["choices"][3]["text"], "world");
    assert_eq!(body["usage"]["prompt_tokens"], 2);
    assert_eq!(body["usage"]["completion_tokens"], 5);
}

/// A cancelled group records nothing and writes nothing, even for a lane
/// that had already finished decoding.
#[test]
fn completion_group_cancellation_writes_no_terminal_chunk() {
    let tokenizer = wire_tokenizer();
    let (plan, group) = completion_test_group(
        &tokenizer,
        serde_json::json!({"prompt": ["hello", "world"], "n": 2, "max_tokens": 4}),
    );
    let (mut conn, client) = pair();
    let mut lane = completion_test_lane(
        NetConn::new(conn.stream.try_clone().expect("clone")),
        &group,
        &plan,
        0,
        0,
        "hello",
        vec![4],
        false,
        1,
    );
    group.borrow_mut().cancelled = true;
    let (text, finish) = completion_choice_text(&tokenizer, &lane).expect("render");
    assert!(publish_completion_choice(&mut conn, &mut lane, &group, text, finish).is_none());
    assert_eq!(group.borrow().finished, 0, "no choice was committed");
    drop(lane);
    drop(conn);
    assert_eq!(read_reply(client), "", "a cancelled group writes nothing");
}

/// B1's measured shape: the literal prompt samples its stop id first, so no
/// text is published. The terminal reason is `stop`, and the generated stop
/// token is counted (`completion_tokens: 1`, not 0). The streamed terminal
/// chunk and usage chunk must carry the same values as the buffered body.
#[test]
fn completion_first_token_stop_is_stop_and_counts_the_terminal_token() {
    let tokenizer = wire_tokenizer();
    // The terminal reason is budget-independent: a first-token stop ends
    // `stop` with one generated token at max_tokens 1 and 4 alike.
    for max_tokens in [1, 4] {
        let plan = completion_plan(
            &tokenizer,
            &serde_json::json!({"prompt": "hello", "max_tokens": max_tokens}),
        )
        .expect("valid completion");
        let reply = completion_reply(&plan, "m", &tokenizer, &[4], &[], &wire_resume(0), true, 1)
            .expect("empty stop decodes");
        assert_eq!(reply["choices"][0]["text"], "", "max_tokens {max_tokens}");
        assert_eq!(
            reply["choices"][0]["finish_reason"], "stop",
            "max_tokens {max_tokens}"
        );
        assert_eq!(reply["usage"]["completion_tokens"], 1);
    }
    let plan = completion_plan(
        &tokenizer,
        &serde_json::json!({
            "prompt": "hello", "max_tokens": 4, "stream": true,
            "stream_options": {"include_usage": true}
        }),
    )
    .expect("valid completion");
    let reply = completion_reply(&plan, "m", &tokenizer, &[4], &[], &wire_resume(0), true, 1)
        .expect("empty stop decodes");
    assert_eq!(reply["object"], "text_completion");
    assert_eq!(reply["choices"][0]["text"], "");
    assert_eq!(reply["choices"][0]["finish_reason"], "stop");
    assert_eq!(reply["usage"]["completion_tokens"], 1);
    assert_eq!(reply["usage"]["total_tokens"], 2);

    let meta = ChunkMeta {
        id: plan.id.clone(),
        model: "m".to_string(),
        created: plan.created,
    };
    let (mut conn, client) = pair();
    conn.begin_sse().expect("SSE header");
    write_completions_tail(
        &mut conn.stream,
        &meta,
        &[0],
        "stop",
        &reply["usage"],
        true,
        false,
    );
    drop(conn);
    let wire = read_reply(client);
    let body = wire.split_once("\r\n\r\n").expect("headers").1;
    let frames: Vec<serde_json::Value> = body
        .split("\n\n")
        .filter_map(|frame| frame.strip_prefix("data: "))
        .filter(|data| *data != "[DONE]")
        .map(|data| serde_json::from_str(data).expect("SSE JSON"))
        .collect();
    assert_eq!(frames.len(), 2, "finish chunk and usage chunk: {body}");
    assert_eq!(frames[0]["choices"][0]["text"], "");
    assert_eq!(frames[0]["choices"][0]["finish_reason"], "stop");
    assert_eq!(frames[1]["choices"], serde_json::json!([]));
    assert_eq!(
        frames[1]["usage"], reply["usage"],
        "terminal usage agrees with the buffered response"
    );
    assert_eq!(frames[1]["usage"]["completion_tokens"], 1);
    assert!(wire.ends_with("data: [DONE]\n\n"), "{wire}");
}

/// A legacy-completions stop may straddle tokens. The stream must hold the
/// partial match, then cut where the buffered reply cuts; the terminal
/// usage still counts every token the request sampled.
#[test]
fn completion_stream_holds_a_cross_token_stop_and_reports_stop() {
    let text = "hi STOP tail";
    let (tokenizer, ids_by_char) = char_tokenizer(text);
    let ids: Vec<u32> = text.chars().map(|ch| ids_by_char[&ch]).collect();
    let (plan, group) = completion_test_group(
        &tokenizer,
        serde_json::json!({
            "prompt": "hi", "max_tokens": 8, "stream": true,
            "stream_options": {"include_usage": true},
            "stop": ["STOP"]
        }),
    );
    let (mut conn, client) = pair();
    conn.begin_sse().expect("SSE header");
    let mut lane = completion_test_lane(
        NetConn::new(conn.stream.try_clone().expect("clone")),
        &group,
        &plan,
        0,
        0,
        "hi",
        Vec::new(),
        false,
        0,
    );
    for end in 1..=ids.len() {
        lane.out = ids[..end].to_vec();
        lane.generated = end;
        stream_completion_delta(&mut lane, &tokenizer, end == ids.len()).expect("completion delta");
    }
    let (answer, finish) = completion_choice_text(&tokenizer, &lane).expect("render");
    assert_eq!(answer, "hi ", "the buffered answer cuts at the stop");
    assert_eq!(finish, "stop");
    let (prompt_tokens, completion_tokens, _) =
        publish_completion_choice(&mut conn, &mut lane, &group, answer, finish)
            .expect("the only choice ends the group");
    assert_eq!(prompt_tokens, 1, "the test prompt has one token");
    assert_eq!(
        completion_tokens,
        ids.len(),
        "usage counts every sampled token, including the stop match"
    );
    drop(lane);
    drop(conn);
    let reply = read_reply(client);
    assert!(status_line(&reply).starts_with("HTTP/1.1 200"), "{reply}");
    let frames = data_frames(&reply);
    let streamed: String = frames
        .iter()
        .filter_map(|frame| frame["choices"][0]["text"].as_str())
        .collect();
    assert_eq!(streamed, "hi ", "no partial stop bytes reached the wire");
    let finish_frame = frames
        .iter()
        .find(|frame| {
            frame["choices"]
                .as_array()
                .and_then(|choices| choices.first())
                .and_then(|choice| choice["finish_reason"].as_str())
                == Some("stop")
        })
        .expect("a terminal stop frame");
    assert_eq!(finish_frame["choices"][0]["finish_reason"], "stop");
    let usage = frames
        .iter()
        .find_map(|frame| frame["usage"].as_object().map(|_| &frame["usage"]))
        .expect("include_usage writes the usage chunk");
    assert_eq!(usage["completion_tokens"], ids.len() as u64);
}

#[test]
fn messages_plan_and_reply_are_anthropic_shaped() {
    let tokenizer = wire_tokenizer();
    let body = serde_json::json!({
        "model": "m", "max_tokens": 4,
        "system": "be brief",
        "messages": [{"role": "user", "content": "hello"}]
    });
    let plan = messages_plan(&body).expect("valid messages request");
    let reply =
        messages_reply(&plan, "m", &tokenizer, &[4], &[1, 2], 0, false).expect("reply decodes");
    assert_eq!(reply["type"], "message");
    assert_eq!(reply["role"], "assistant");
    assert_eq!(reply["content"][0]["type"], "text");
    assert_eq!(reply["content"][0]["text"], "hi there");
    assert_eq!(reply["stop_reason"], "max_tokens");
    assert_eq!(reply["stop_sequence"], serde_json::Value::Null);
    assert_eq!(
        reply["usage"],
        serde_json::json!({
            "input_tokens": 1,
            "output_tokens": 2,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
        })
    );
}

#[test]
fn structured_output_is_routed_on_chat_messages_and_ollama_only() {
    assert!(structured_output_route("/v1/chat/completions"));
    assert!(structured_output_route("/v1/messages"));
    assert!(structured_output_route("/api/chat"));
    assert!(structured_output_route("/api/generate"));
    for path in ["/v1/completions", "/v1/responses", "/api/show"] {
        assert!(!structured_output_route(path), "{path}");
    }
    let plan = messages_plan(&serde_json::json!({
        "model": "m", "max_tokens": 4,
        "messages": [{"role": "user", "content": "hello"}],
        "output_config": {"format": {"type": "json_object"}}
    }))
    .expect("a Messages request with output_config");
    let body = protocols::messages_chat_body(&plan.request);
    assert_eq!(
        body["response_format"],
        serde_json::json!({"type": "json_object"})
    );
    // The chat grammar parser accepts the mapped shape the messages body
    // carries, so the same lane sees exactly one control spelling.
    assert_eq!(
        crate::grammar_serve::response_format_schema(&body),
        Ok(Some(serde_json::json!({"type": "object"})))
    );
}

#[test]
fn messages_route_refusals_answer_the_anthropic_envelope_over_http() {
    for (body, expected) in [
        (
            serde_json::json!({
                "model": "m", "max_tokens": 4,
                "messages": [
                    {"role": "user", "content": "hello"},
                    {"role": "assistant", "content": "prefix"}
                ]
            }),
            "assistant-prefill",
        ),
        (
            serde_json::json!({
                "model": "m", "max_tokens": 4,
                "messages": [{"role": "user", "content": "hello"}],
                "output_config": {"format": {"type": "regex"}}
            }),
            "output_config.format type",
        ),
    ] {
        let error = match messages_plan(&body) {
            Ok(_) => panic!("refused before staging"),
            Err(error) => error,
        };
        assert_eq!(error.status, 400);
        let (mut conn, client) = pair();
        let mut metrics = Metrics::default();
        reply_protocol_error(
            &mut conn,
            &mut metrics,
            WireProtocol::Messages,
            error.status,
            super::status_line(error.status),
            &error.message,
            None,
        );
        drop(conn);
        let reply = read_reply(client);
        assert!(status_line(&reply).starts_with("HTTP/1.1 400"), "{reply}");
        let body = json_body(&reply);
        assert_eq!(body["type"], "error");
        assert_eq!(body["error"]["type"], "invalid_request_error");
        assert!(
            body["error"]["message"]
                .as_str()
                .is_some_and(|message| message.contains(expected)),
            "{body}"
        );
        assert_eq!(metrics.errors, 1);
    }
}

#[test]
fn completions_route_refusals_answer_the_openai_envelope_over_http() {
    let tokenizer = wire_tokenizer();
    let error = match completion_plan(
        &tokenizer,
        &serde_json::json!({"prompt": ["x", "y"], "n": 65, "max_tokens": 4}),
    ) {
        Ok(_) => panic!("the fan-out bound is enforced"),
        Err(error) => error,
    };
    assert_eq!(error.status, 400);
    let (mut conn, client) = pair();
    let mut metrics = Metrics::default();
    reply_protocol_error(
        &mut conn,
        &mut metrics,
        WireProtocol::Completions,
        error.status,
        super::status_line(error.status),
        &error.message,
        None,
    );
    drop(conn);
    let reply = read_reply(client);
    assert!(status_line(&reply).starts_with("HTTP/1.1 400"), "{reply}");
    let body = json_body(&reply);
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert_eq!(body["error"]["code"], "invalid_request_error");
    assert_eq!(body["error"]["param"], serde_json::Value::Null);
    assert!(body["error"]["message"]
        .as_str()
        .is_some_and(|message| message.contains("independent choices")));
    assert_eq!(metrics.errors, 1);
}

#[test]
fn messages_stop_sequence_is_named_in_the_reply() {
    let tokenizer = wire_tokenizer();
    let plan = messages_plan(&serde_json::json!({
        "model": "m", "max_tokens": 8,
        "messages": [{"role": "user", "content": "hello"}],
        "stop_sequences": ["STOP"]
    }))
    .expect("valid messages request");
    let reply =
        messages_reply(&plan, "m", &tokenizer, &[4], &[1, 3, 2], 0, false).expect("reply decodes");
    assert_eq!(reply["content"][0]["text"], "hi");
    assert_eq!(reply["stop_reason"], "stop_sequence");
    assert_eq!(reply["stop_sequence"], "STOP");
}

#[test]
fn metrics_negotiation_is_explicit_about_unknown_formats() {
    assert_eq!(metrics_wants_json("", ""), Ok(false));
    assert_eq!(metrics_wants_json("format=json", ""), Ok(true));
    assert_eq!(metrics_wants_json("x=1&format=prometheus", ""), Ok(false));
    assert_eq!(metrics_wants_json("", "Accept: application/json"), Ok(true));
    assert_eq!(
        metrics_wants_json("format=json", "Accept: text/plain"),
        Ok(true),
        "an explicit format wins over Accept"
    );
    assert_eq!(
        metrics_wants_json("", "Accept: text/plain, application/json;q=0.5"),
        Ok(false)
    );
    assert_eq!(
        metrics_wants_json("", "Accept: text/plain;q=0.2, application/json;q=0.9"),
        Ok(true)
    );
    assert_eq!(metrics_wants_json("", "Accept: */*"), Ok(false));
    let error = metrics_wants_json("format=yaml", "").unwrap_err();
    assert!(error.contains("unsupported metrics format"), "{error}");
}

#[test]
fn health_and_metrics_are_the_open_routes() {
    for path in ["/health", "/metrics"] {
        assert!(open_route(path), "{path} must stay open");
    }
    for path in [
        "/v1/models",
        "/v1/chat/completions",
        "/api/tags",
        "/v1/messages",
    ] {
        assert!(!open_route(path), "{path} must require the API key");
    }
}

#[test]
fn post_handler_failures_use_the_route_envelope() {
    let error = anyhow::anyhow!("frame failed");
    let (status, body) = error_response_for(WireProtocol::Messages, &error, false);
    assert_eq!(status, "500 Internal Server Error");
    let body: serde_json::Value = serde_json::from_str(&body).expect("JSON");
    assert_eq!(body["type"], "error");
    assert_eq!(body["error"]["type"], "api_error");
    let (status, body) = error_response_for(WireProtocol::Completions, &error, false);
    assert_eq!(status, "500 Internal Server Error");
    let body: serde_json::Value = serde_json::from_str(&body).expect("JSON");
    assert_eq!(body["error"]["type"], "server_error");
    assert_eq!(body["error"]["code"], "internal_error");
    let (status, body) = error_response_for(WireProtocol::Chat, &error, false);
    assert_eq!(status, "500 Internal Server Error");
    let chat: serde_json::Value = serde_json::from_str(&body).expect("JSON");
    assert_eq!(chat["error"]["code"], "internal_error");
}

#[test]
fn health_failure_uses_the_reference_error_object() {
    let body = health_unavailable_body();
    assert_eq!(
        body,
        serde_json::json!({
            "error": {
                "message": "prepared model runtime is unavailable",
                "type": "invalid_request_error",
            }
        })
    );
    assert!(body.get("status").is_none());
}

/// The 200 keeps the reference's `status` object and adds the live warm
/// view. The state moves from `warming` to `done` without changing the
/// status, which is what lets a client wait without turning health into a
/// readiness gate.
#[test]
fn health_ok_body_keeps_status_and_reports_the_warm() {
    let warming = EngramResidentCounters {
        active: true,
        state: "running",
        total_bytes: 8 << 30,
        warmed_bytes: 3 << 30,
        resident_bytes: 2 << 30,
        locked_bytes: 0,
    };
    let body: serde_json::Value =
        serde_json::from_str(&health_ok_body_with(warming, GraphsReady::complete()))
            .expect("the route writes JSON");
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../../fixtures/api-compat/responses/health.json"
    ))
    .expect("the API-compat health fixture is JSON");
    // The fixture is the reference's body; the `graphs_*` fields are ember's
    // own additive fields, so compare the reference subset exactly and pin
    // the additions separately.
    let mut reference = body.clone();
    let reference = reference
        .as_object_mut()
        .expect("the health body is an object");
    assert_eq!(
        reference.remove("graphs_ready"),
        Some(serde_json::json!(true))
    );
    assert_eq!(
        reference.remove("graphs_seeded"),
        Some(serde_json::json!(0))
    );
    assert_eq!(reference.remove("graphs_lazy"), Some(serde_json::json!(0)));
    assert_eq!(
        reference.remove("graphs_lazy_reason"),
        Some(serde_json::json!("none"))
    );
    assert_eq!(
        serde_json::Value::Object(std::mem::take(reference)),
        fixture,
        "the reference body and the fixture drifted"
    );
    assert_eq!(body["status"], "ok");
    assert!(body.get("error").is_none());
    assert_eq!(
        body["engram_warm"],
        serde_json::json!({
            "state": "warming",
            "resident_bytes": 2u64 << 30,
            "total_bytes": 8u64 << 30,
        })
    );

    let done: serde_json::Value = serde_json::from_str(&health_ok_body_with(
        EngramResidentCounters {
            state: "done",
            ..warming
        },
        GraphsReady::complete(),
    ))
    .expect("the route writes JSON");
    assert_eq!(done["status"], "ok");
    assert_eq!(
        done["engram_warm"]["state"], "done",
        "the warm finished; the 200 did not move"
    );
    assert_eq!(done["engram_warm"]["resident_bytes"], 2u64 << 30);
}

/// The first `/health` 200 a boot serves must name the warm it is running.
/// The production boot installs the plan at the row-source open, before the
/// front accepts, so the probe reads the installed counters instead of the
/// inactive default a start-after-front boot reported as `off`. The child
/// process isolates the process-wide install from every other test.
#[test]
fn the_first_health_200_on_a_warming_boot_says_warming() {
    const CHILD: &str = "EMBER_ENGRAM_FIRST_HEALTH_CHILD";
    const TEST: &str = "serve::tests::the_first_health_200_on_a_warming_boot_says_warming";
    if std::env::var_os(CHILD).is_some() {
        first_health_200_on_a_warming_boot_child();
        return;
    }
    let status = std::process::Command::new(std::env::current_exe().expect("the test binary path"))
        .args(["--exact", TEST, "--nocapture"])
        .env(CHILD, "1")
        .status()
        .expect("the first-health child");
    assert!(status.success(), "the first-health child failed: {status}");
}

pub(crate) fn first_health_200_on_a_warming_boot_child() {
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
    // One byte per second keeps the pass `running` while the first probe
    // is answered; the body must say `warming`, not `off`.
    let warm = ember_core::engram::resident::EngramResidentWarm::new(
        vec![ember_core::engram::resident::WarmPlane {
            file: plane_path,
            offset: 0,
            bytes: weights,
            mapped: source.mapped_weights().expect("mapped weights"),
        }],
        ember_core::engram::resident::WarmPolicy {
            bytes_per_second: 1,
            chunk_bytes: 1,
            page_lock: ember_core::engram::resident::PageLock::Off,
        },
    );
    let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).expect("bind");
    let addr = listener.local_addr().expect("the front address");
    let (jobs, _work) = std::sync::mpsc::sync_channel::<Job>(1);
    static PENDING: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let config = front::FrontConfig {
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
        lane_witness: Default::default(),
    };
    // The production boot installs the plan when it opens the row sources,
    // before the front exists; this child installs it at the same point in its
    // own sequence.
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
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn unknown_route_body_is_the_documented_404() {
    let (mut conn, client) = pair();
    let mut metrics = Metrics::default();
    reply_error(
        &mut conn,
        &mut metrics,
        "404 Not Found",
        "no such route",
        "invalid_request_error",
        "not_found",
    );
    drop(conn);
    let reply = read_reply(client);
    assert!(status_line(&reply).starts_with("HTTP/1.1 404"), "{reply}");
    assert_eq!(
        json_body(&reply),
        serde_json::json!({
            "error": {
                "message": "no such route",
                "type": "invalid_request_error",
                "param": null,
                "code": "not_found",
            }
        })
    );
    assert_eq!(metrics.errors, 1);
}

/// Every non-`[DONE]` data frame in an SSE body, parsed. The fixture tests
/// compare this against the builders; key order and dynamic exemplars are
/// not part of the wire contract.
pub(crate) fn data_frames(text: &str) -> Vec<serde_json::Value> {
    text.lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|data| *data != "[DONE]")
        .map(|data| serde_json::from_str(data).expect("an SSE data frame is JSON"))
        .collect()
}

#[test]
fn api_compat_chat_stream_matches_the_builder() {
    let (mut conn, client) = pair();
    conn.begin_sse().expect("SSE headers");
    let meta = ChunkMeta {
        id: "chatcmpl-ember-example".into(),
        model: "org/checkpoint".into(),
        created: 1_700_000_000,
    };
    write_sse_delta(&mut conn.stream, "Hel", &meta, true, None).expect("first delta");
    write_sse_delta(&mut conn.stream, "lo", &meta, false, None).expect("second delta");
    let resp = serde_json::json!({
        "choices": [{"finish_reason": "stop", "logprobs": null}],
        "usage": {
            "prompt_tokens": 3,
            "completion_tokens": 2,
            "total_tokens": 5,
            "prompt_tokens_details": {"cached_tokens": 0},
            "completion_tokens_details": {"reasoning_tokens": 0},
        },
        "ember": {
            "replay_seconds": 0.5,
            "stage": "contract",
            "cached_tokens": 0,
            "snapshot_slot": 0,
        },
    });
    write_sse_tail(&mut conn.stream, &resp, &meta, true, true, false);
    reply_done(&mut conn.stream);
    drop(conn);

    let reply = read_reply(client);
    let body = reply.split_once("\r\n\r\n").expect("HTTP headers").1;
    let expected = include_str!("../../../../../fixtures/api-compat/streams/chat.sse");
    assert_eq!(data_frames(body), data_frames(expected));
    assert_eq!(body.matches("data: [DONE]").count(), 1);
    assert_eq!(expected.matches("data: [DONE]").count(), 1);
}

#[test]
fn an_oversized_body_is_a_413_not_a_malformed_400() {
    let (mut server, client) = pair();
    let counter = std::sync::atomic::AtomicU64::new(0);
    reject_malformed(
        &mut server.stream,
        &anyhow::anyhow!("request body of 33554433 bytes is too large"),
        &counter,
    );
    drop(server);
    let reply = read_reply(client);
    assert!(status_line(&reply).starts_with("HTTP/1.1 413"), "{reply}");
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../../fixtures/api-compat/errors/request.too-large.json"
    ))
    .expect("413 fixture");
    assert_eq!(json_body(&reply), fixture["body"]);
    assert_eq!(counter.load(std::sync::atomic::Ordering::Relaxed), 1);
}

#[test]
fn an_oversized_ollama_body_keeps_the_ollama_envelope() {
    let (mut server, client) = pair();
    let counter = std::sync::atomic::AtomicU64::new(0);
    let error = anyhow::Error::new(MalformedRead {
        path: "/api/generate".to_string(),
        detail: "request body of 33554433 bytes is too large".to_string(),
        too_large: true,
        too_many_headers: false,
    });
    reject_malformed(&mut server.stream, &error, &counter);
    drop(server);
    let reply = read_reply(client);
    assert!(status_line(&reply).starts_with("HTTP/1.1 413"), "{reply}");
    let body = json_body(&reply);
    assert!(
        body["error"]
            .as_str()
            .is_some_and(|message| message.contains("too large")),
        "{body}"
    );
    assert_eq!(counter.load(std::sync::atomic::Ordering::Relaxed), 1);
}

#[test]
fn a_mid_stream_disconnect_is_a_client_gone_abort_not_an_answer() {
    let (conn, client) = pair();
    // A shutdown delivers FIN; a write after the peer is gone fails with
    // EPIPE (the first write may still land in the local buffer, so retry).
    client.shutdown(std::net::Shutdown::Both).expect("shutdown");
    drop(client);
    let mut live = test_live(conn);
    live.streaming = true;
    live.out = vec![1];
    let mut failure = None;
    for _ in 0..20 {
        live.sent = 0;
        live.sent_role = false;
        match stream_delta(&mut live, &wire_tokenizer(), false) {
            Ok(()) => std::thread::sleep(std::time::Duration::from_millis(10)),
            Err(e) => {
                failure = Some(e);
                break;
            }
        }
    }
    let err = match failure {
        Some(err) => {
            assert!(
                err.downcast_ref::<ClientGone>().is_some(),
                "a socket write failure is ClientGone: {err:#}"
            );
            err
        }
        // The stream commit peeks before writing: a peer already gone is a
        // cancellation found before any byte, not an error to report.
        None => {
            assert!(live.gone, "the peer is gone");
            client_gone()
        }
    };
    let mut metrics = Metrics::default();
    assert!(cancel_gone_lane(&mut live, &err, &mut metrics));
    assert!(live.gone && live.done && live.stopped);
    assert_eq!(metrics.offline_completions, 1);
}

#[test]
fn native_stream_disconnect_is_a_client_gone_cancellation() {
    let fixture = qwen_one_call();
    let (tokenizer, char_ids) = char_tokenizer(fixture);
    let ids: Vec<u32> = fixture.chars().map(|ch| char_ids[&ch]).collect();
    let (conn, client) = pair();
    // A shutdown delivers FIN; a write after the peer is gone fails with
    // EPIPE/ECONNRESET (the first write may still land in the local buffer,
    // so retry with a fresh parser each time).
    client.shutdown(std::net::Shutdown::Both).expect("shutdown");
    drop(client);
    let request = native_tool_request(true, "auto");
    let plan = crate::grammar_serve::tool_plan(&request)
        .expect("tool plan")
        .expect("constraining plan");
    let config = native_parser_config(
        &plan,
        ember_core::tool_parser::NativeToolFormat::QwenCoder {
            wrapping_newlines: true,
            terminal_markers: vec!["<tool_call>".into()],
        },
    );
    let mut live = test_live(conn);
    live.req = request;
    live.streaming = true;
    live.out = ids;
    let mut failure = None;
    for _ in 0..20 {
        live.sent = 0;
        live.sent_role = false;
        live.native = Some(NativeStream::new(config.clone(), "resp"));
        match stream_delta(&mut live, &tokenizer, true) {
            Ok(()) => std::thread::sleep(std::time::Duration::from_millis(10)),
            Err(e) => {
                failure = Some(e);
                break;
            }
        }
    }
    let err = match failure {
        Some(err) => {
            assert!(
                err.downcast_ref::<ClientGone>().is_some(),
                "a native sink write failure is ClientGone, not a raw socket error: {err:#}"
            );
            err
        }
        None => {
            assert!(live.gone, "the peer is gone");
            client_gone()
        }
    };
    let mut metrics = Metrics::default();
    assert!(cancel_gone_lane(&mut live, &err, &mut metrics));
    assert!(live.gone && live.done && live.stopped);
    assert_eq!(metrics.offline_completions, 1);
}

#[test]
fn only_a_client_disconnect_cancels_a_lane() {
    let (conn, _client) = pair();
    let mut live = test_live(conn);
    let mut metrics = Metrics::default();
    assert!(!cancel_gone_lane(
        &mut live,
        &anyhow::anyhow!("device fault"),
        &mut metrics
    ));
    assert!(!live.gone, "a device error must reach the caller");
    assert_eq!(metrics.offline_completions, 0);
}

#[test]
fn the_active_gauge_returns_to_zero_and_offline_completions_are_counted() {
    let mut metrics = Metrics::default();
    {
        let _a = ActiveRequests::enter(&metrics);
        let _b = ActiveRequests::enter(&metrics);
        assert_eq!(
            metrics
                .active_requests
                .load(std::sync::atomic::Ordering::Relaxed),
            2
        );
    }
    assert_eq!(
        metrics
            .active_requests
            .load(std::sync::atomic::Ordering::Relaxed),
        0
    );
    note_offline_completion(&mut metrics, "chatcmpl-test", 7);
    let body = metrics_body(&metrics);
    assert!(body.contains("\nember_active_requests 0\n"), "{body}");
    assert!(
        body.contains("\nember_offline_completions_total 1\n"),
        "{body}"
    );
    let json = metrics_json(&metrics, None);
    assert_eq!(json["ember_active_requests"], 0);
    assert_eq!(json["ember_offline_completions_total"], 1);
}

#[test]
fn a_stream_resume_header_is_refused_only_on_streaming_requests() {
    let headers = "POST /v1/chat/completions HTTP/1.1\r\nLast-Event-ID: 12\r\n";
    assert!(requests_stream_resume(
        headers,
        &serde_json::json!({"stream": true})
    ));
    assert!(!requests_stream_resume(
        headers,
        &serde_json::json!({"stream": false})
    ));
    assert!(!requests_stream_resume(
        "POST /v1/chat/completions HTTP/1.1\r\n",
        &serde_json::json!({"stream": true})
    ));
}

/// Both batch admission seams run `prepare_batch_request` before
/// `chat_input`; the refusal is therefore a real 400 answer, not only a
/// helper boolean. The second half pins the header alone as harmless when
/// the request is not streaming.
#[test]
fn a_batch_admission_with_last_event_id_is_refused_before_tokenization() {
    let headers = "POST /v1/chat/completions HTTP/1.1\r\nLast-Event-ID: 12\r\n";
    let streaming = br#"{"model":"m","messages":[{"role":"user","content":"hi"}],"stream":true}"#;
    let (mut conn, client) = pair();
    let mut metrics = Metrics::default();
    assert!(prepare_batch_request(
        &mut conn,
        &mut metrics,
        headers,
        streaming,
        None,
        false,
        WireProtocol::Chat,
    )
    .is_none());
    drop(conn);
    let reply = read_reply(client);
    assert!(status_line(&reply).starts_with("HTTP/1.1 400"), "{reply}");
    assert_eq!(
        json_body(&reply)["error"]["code"],
        "stream_resume_unsupported"
    );
    assert_eq!(metrics.errors, 1, "the refusal counts once");

    let not_streaming =
        br#"{"model":"m","messages":[{"role":"user","content":"hi"}],"stream":false}"#;
    let (mut conn, client) = pair();
    let mut metrics = Metrics::default();
    let req = prepare_batch_request(
        &mut conn,
        &mut metrics,
        headers,
        not_streaming,
        None,
        false,
        WireProtocol::Chat,
    )
    .expect("a non-streaming request with the header is admitted");
    assert_eq!(req["stream"], false);
    drop(conn);
    assert!(
        read_reply(client).is_empty(),
        "admission writes no status line"
    );
    assert_eq!(metrics.errors, 0);
}

#[test]
fn a_closed_peer_is_detected_without_reading_its_request() {
    let (_conn, client) = pair();
    // The client side is still open: not closed.
    assert!(!peer_closed(&_conn.stream));
    client.shutdown(std::net::Shutdown::Both).expect("shutdown");
    drop(client);
    let mut closed = false;
    for _ in 0..50 {
        if peer_closed(&_conn.stream) {
            closed = true;
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert!(closed, "FIN is observable through peek");
}

/// A raw prompt array is not a place to silently drop a malformed id: the
/// cast used to put a token outside the vocabulary into the prefill and
/// fault the CUDA context. Every rejected shape names the reason.
#[test]
fn raw_prompt_arrays_refuse_empty_malformed_and_out_of_vocabulary_ids() {
    use serde_json::json;
    let vocab = 10;
    for (body, expected) in [
        (json!({"prompt": []}), "nonempty"),
        (json!({"prompt": 3}), "nonempty"),
        (json!({"prompt": [[]]}), "cannot be empty"),
        (json!({"prompt": [[1], [2]]}), "batches are not supported"),
        (json!({"prompt": [1, "x"]}), "uint32"),
        (json!({"prompt": [-1]}), "uint32"),
        (json!({"prompt": [10]}), "valid vocabulary"),
        (json!({"prompt": [u64::MAX]}), "uint32"),
    ] {
        let err = raw_prompt_ids(&body, vocab).expect_err("must be refused");
        assert!(
            format!("{err:#}").contains(expected),
            "{body}: {err:#} does not name {expected}"
        );
    }
    assert_eq!(
        raw_prompt_ids(&json!({"prompt": [1, 9]}), vocab).unwrap(),
        Some(vec![1, 9])
    );
    assert_eq!(
        raw_prompt_ids(&json!({"prompt": [[3, 4]]}), vocab).unwrap(),
        Some(vec![3, 4]),
        "the batched shape names the same single completion"
    );
    assert_eq!(
        raw_prompt_ids(&json!({"prompt": "text"}), vocab).unwrap(),
        None,
        "prompt text is tokenized later"
    );
    assert!(validate_prompt_ids(&[1, 9], vocab).is_ok());
    assert!(validate_prompt_ids(&[1, 10], vocab).is_err());
}

/// The text-only DeepSeek V4.1 contract names the image placeholder
/// (129264) in `rejected_tokens`; a prompt that still carries it is an
/// input the package excluded (`helios/src/model/prompt.rs:45-50`).
#[test]
fn a_prompt_carrying_a_rejected_token_is_refused() {
    assert!(refuse_rejected_prompt_tokens(&[1, 129_264, 9], &[]).is_ok());
    assert!(refuse_rejected_prompt_tokens(&[1, 9], &[129_264]).is_ok());
    let error = refuse_rejected_prompt_tokens(&[1, 129_264, 9], &[129_264])
        .expect_err("the placeholder is excluded")
        .to_string();
    assert!(
        error.contains("129264") && error.contains("rejected_tokens"),
        "{error}"
    );
}

/// Empty text is a packaged-BOS completion, not a zero-token prefill. A
/// package with no BOS token is refused, the same as the official runtime.
#[test]
fn an_empty_text_completion_uses_the_packaged_bos_token() {
    let with_bos = ember_core::Tokenizer::from_json(
        br#"{
              "version":"1.0",
              "added_tokens":[{"id":7,"content":"<bos>","special":true}],
              "model":{"vocab":{"a":1,"b":2,"<bos>":7},"merges":[]},
              "normalizer":{"pattern":{"String":" "},"content":"\u2581"}
            }"#,
    )
    .unwrap();
    assert_eq!(
        empty_completion_prompt(&with_bos, &ember_core::FrontendSettings::default()).unwrap(),
        vec![7]
    );
    let mistral = ember_core::Tokenizer::from_json(
        br#"{
              "version":"1.0",
              "added_tokens":[{"id":1,"content":"<s>","special":true}],
              "model":{"vocab":{"a":1,"b":2,"<s>":1},"merges":[]},
              "normalizer":{"pattern":{"String":" "},"content":"\u2581"}
            }"#,
    )
    .unwrap();
    assert_eq!(
        empty_completion_prompt(&mistral, &ember_core::FrontendSettings::default()).unwrap(),
        vec![1],
        "Mistral's packaged BOS is <s>"
    );
    let deepseek = ember_core::Tokenizer::from_json(
        br#"{
              "version":"1.0",
              "added_tokens":[
                {"id":0,"content":"<\uFF5Cbegin\u2581of\u2581sentence\uFF5C>","special":true}
              ],
              "model":{"vocab":{"a":1,"b":2},"merges":[]},
              "normalizer":{"pattern":{"String":" "},"content":"\u2581"}
            }"#,
    )
    .unwrap();
    assert_eq!(
        packaged_bos(&deepseek, &ember_core::FrontendSettings::default()),
        Some(0),
        "DeepSeek V4.1's packaged BOS spelling must resolve"
    );
    let no_bos = ember_core::Tokenizer::from_json(
        br#"{
              "version":"1.0",
              "model":{"vocab":{"a":1,"b":2},"merges":[]},
              "normalizer":{"pattern":{"String":" "},"content":"\u2581"}
            }"#,
    )
    .unwrap();
    let err = empty_completion_prompt(&no_bos, &ember_core::FrontendSettings::default())
        .expect_err("no packaged BOS");
    assert!(format!("{err:#}").contains("packaged BOS"));
}

/// An empty chat conversation is a 400, not a synthetic user turn.
#[test]
fn an_empty_conversation_is_refused_before_template_rendering() {
    use serde_json::json;
    let empty = json!({"messages": []});
    let err = reject_empty_conversation(&empty, "/v1/chat/completions", false)
        .expect_err("an empty conversation must be refused");
    assert!(format!("{err:#}").contains("empty conversation"));
    assert!(
        reject_empty_conversation(&empty, "/v1/completions", false).is_ok(),
        "the completion route has no conversation"
    );
    let err = reject_empty_conversation(&empty, "/api/chat", false)
        .expect_err("an Ollama chat request also requires messages");
    assert!(format!("{err:#}").contains("empty conversation"));
    assert!(
        reject_empty_conversation(
            &json!({"messages": [{"role": "user", "content": ""}]}),
            "/v1/chat/completions",
            false
        )
        .is_ok(),
        "an empty user turn is still a message"
    );
    assert!(
        reject_empty_conversation(
            &json!({"prompt": [1, 2], "messages": []}),
            "/v1/chat/completions",
            true
        )
        .is_ok(),
        "raw ids are the prompt; no conversation is needed"
    );
    for absent in [json!({}), json!({"messages": null}), json!({"prompt": "x"})] {
        let err = reject_empty_conversation(&absent, "/v1/chat/completions", false)
            .expect_err("the chat route requires a messages array");
        assert!(
            format!("{err:#}").contains("messages must be an array"),
            "{absent}: {err:#}"
        );
    }
}

/// The completion route has no messages or template; a missing/null prompt
/// must not silently become a BOS-only completion.
#[test]
fn a_completion_without_a_prompt_is_refused() {
    use serde_json::json;
    for body in [json!({}), json!({"prompt": null})] {
        let err = require_completion_prompt(&body, "/v1/completions")
            .expect_err("the completion route requires a prompt");
        assert!(
            format!("{err:#}").contains("nonempty prompt/token array"),
            "{body}: {err:#}"
        );
    }
    assert!(require_completion_prompt(&json!({"prompt": ""}), "/v1/completions").is_ok());
    assert!(require_completion_prompt(&json!({"prompt": [1]}), "/v1/completions").is_ok());
    assert!(
        require_completion_prompt(&json!({}), "/v1/chat/completions").is_ok(),
        "the chat route uses messages instead"
    );
    let err = require_completion_prompt(&json!({}), "/api/generate")
        .expect_err("the Ollama generate route requires a prompt");
    assert!(format!("{err:#}").contains("nonempty prompt/token array"));
}
// -----------------------------------------------------------------------
// PX5 serving-level tests: the real identity, policy, lifecycle and metric
// seams `handle_request`, `admit_one` and `finish_lane` call.
// -----------------------------------------------------------------------

pub(crate) fn serving_facts() -> RequestFacts {
    prefix_request_facts(
        64,
        false,
        0,
        false,
        false,
        16,
        4096,
        12,
        PrefixOwnership::Single,
        false,
    )
}

#[test]
fn every_supported_route_and_stream_is_eligible() {
    for route in [
        PrefixRoute::ChatCompletions,
        PrefixRoute::Completions,
        PrefixRoute::Responses,
        PrefixRoute::Messages,
        PrefixRoute::OllamaChat,
        PrefixRoute::OllamaGenerate,
    ] {
        assert_eq!(
            PrefixRoute::from_wire(route.wire().expect("named route")),
            route
        );
        for stream in [PolicyStream::Buffered, PolicyStream::Streaming] {
            let facts = prefix_request_facts(
                64,
                stream == PolicyStream::Streaming,
                0,
                false,
                false,
                16,
                4096,
                12,
                PrefixOwnership::Single,
                false,
            );
            assert!(
                prefix_decision(route, &facts, true).is_eligible(),
                "{route:?}/{stream:?} must be eligible"
            );
        }
    }
    let route = PrefixRoute::Unknown;
    let decision = prefix_decision(route, &serving_facts(), true);
    assert!(
        matches!(decision, PolicyDecision::Refused(_)),
        "{route:?} must never be eligible, got {decision:?}"
    );
    assert_eq!(
        prefix_decision(PrefixRoute::from_wire("/v1/models"), &serving_facts(), true).code(),
        "unknown_route"
    );
}

#[test]
fn same_tokens_under_any_changed_kv_fact_miss() {
    let ids: Vec<u32> = (0..64).collect();
    let boot = test_boot(0x11, 16);
    let entries = std::collections::VecDeque::from([cached(&ids[..48], 9, 0, 5)]);
    let hit = admitted_lookup(&boot, &entries, &ids, test_render(), 12, 16);
    assert_eq!(hit.index, Some(0), "the unchanged key must hit");

    let mut content = boot.clone();
    content.content_id = Some(ContentDigest::new([0x44; 32]));
    let mut weights = boot.clone();
    weights.weights = Some(ContentDigest::new([0x44; 32]));
    let mut tokenizer = boot.clone();
    tokenizer.tokenizer = Some(ContentDigest::new([0x44; 32]));
    let mut namespace = boot.clone();
    namespace.namespace = "other-namespace".to_string();
    let mut context = boot.clone();
    context.context = ContextGeometry {
        context_tokens: 2048,
        page_tokens: 16,
    };
    let mut adapter = boot.clone();
    adapter.adapter = AdapterIdentity::Adapters(vec![ContentDigest::new([0x44; 32])]);

    for (field, changed) in [
        ("package_content_id", content),
        ("weights", weights),
        ("tokenizer", tokenizer),
        ("namespace", namespace),
        ("context", context),
        ("adapter", adapter),
    ] {
        let lookup = admitted_lookup(&changed, &entries, &ids, test_render(), 12, 16);
        assert_eq!(lookup.index, None, "{field} reused the same tokens");
        assert_eq!(lookup.reason, field, "the metric names the changed field");
    }

    // Render and page width are the prefix identity's own fields.
    let render = admitted_lookup(
        &boot,
        &entries,
        &ids,
        RenderIdentity {
            style: 0,
            thinking: true,
        },
        12,
        16,
    );
    assert_eq!(render.index, None);
    assert_eq!(render.reason, "prefix");

    let mut narrow = boot.clone();
    narrow.context.page_tokens = 32;
    let width = admitted_lookup(&narrow, &entries, &ids, test_render(), 12, 16);
    assert_eq!(width.index, None);
}

/// A cross-mode refusal outranks a generic miss when both entries share the
/// same token prefix.
///
/// `mode` names a key-matched entry in the other continuation mode, the
/// same specificity as `identity`; the default bucket let an unrelated
/// generic entry win the report and hide why the continuation entry was not
/// a candidate.
#[test]
fn the_cross_mode_and_cross_arm_refusals_rank_with_identity() {
    use crate::serve::cache::refusal_rank;
    assert_eq!(refusal_rank("mode"), refusal_rank("identity"));
    assert!(refusal_rank("mode") > refusal_rank("prefix"));
    assert_eq!(refusal_rank("arm"), refusal_rank("identity"));
    assert!(
        refusal_rank("arm") > refusal_rank("prefix"),
        "a cross-arm entry is key-matched, so it out-ranks a generic miss"
    );
}

#[test]
fn an_incomplete_identity_never_restores_or_stores() {
    let ids: Vec<u32> = (0..64).collect();
    let entries = std::collections::VecDeque::from([cached(&ids[..48], 9, 0, 5)]);

    let mut missing_content = test_boot(0x11, 16);
    missing_content.content_id = None;
    let lookup = admitted_lookup(&missing_content, &entries, &ids, test_render(), 12, 16);
    assert_eq!(lookup.index, None);
    assert_eq!(lookup.reason, "package_content_id");
    assert!(!missing_content.complete());

    let mut missing_weights = test_boot(0x11, 16);
    missing_weights.weights = None;
    assert_eq!(
        admitted_lookup(&missing_weights, &entries, &ids, test_render(), 12, 16).reason,
        "weights"
    );

    let mut missing_tokenizer = test_boot(0x11, 16);
    missing_tokenizer.tokenizer = None;
    assert_eq!(
        admitted_lookup(&missing_tokenizer, &entries, &ids, test_render(), 12, 16).reason,
        "tokenizer"
    );

    let mut unsupported_adapter = test_boot(0x11, 16);
    unsupported_adapter.adapter = AdapterIdentity::Unsupported;
    assert_eq!(
        admitted_lookup(&unsupported_adapter, &entries, &ids, test_render(), 12, 16).reason,
        "adapter"
    );
    assert!(!unsupported_adapter.complete());
}

#[test]
fn a_derived_identity_is_complete_and_a_lookup_can_hit() {
    let ids: Vec<u32> = (0..64).collect();
    assert_eq!(
        test_boot(0x11, 16).identity_description(),
        "declared",
        "a signed declaration keeps its own boot line"
    );
    let mut boot = test_boot(0x11, 16);
    boot.content_origin = Some(ContentOrigin::DerivedV2 {
        bytes_hashed: 1_234_567,
        elapsed_ms: 7,
    });
    assert!(boot.complete(), "a derived content id proves the field");
    assert_eq!(
        boot.identity_description(),
        "derived-v2 (1234567 B metadata hashed in 7 ms)",
        "the boot line names the kind and its exact cost"
    );
    let entries = std::collections::VecDeque::from([cached_for(&boot, &ids[..48], 9, 0, 5)]);
    let lookup = admitted_lookup(&boot, &entries, &ids, test_render(), 12, 16);
    assert_eq!(
        lookup.index,
        Some(0),
        "a derived identity is a real PX1 fact and can hit"
    );

    // Kind is part of the key even when the 32-byte digest is identical:
    // a declared entry must never be restored under a derived identity.
    let declared = test_boot(0x11, 16);
    let derived_key = identity_for(&boot, &ids[..8]);
    let declared_key = identity_for(&declared, &ids[..8]);
    assert_eq!(derived_key.content_id, declared_key.content_id);
    assert_eq!(
        derived_key.compare(&declared_key),
        KeyCheck::Miss(KeyField::PackageContentId)
    );
    assert_ne!(derived_key.domain_digest(), declared_key.domain_digest());
    let declared_entries = std::collections::VecDeque::from([cached(&ids[..48], 9, 0, 5)]);
    assert_eq!(
        admitted_lookup(&boot, &declared_entries, &ids, test_render(), 12, 16).reason,
        "package_content_id",
        "the cache key says which identity kind it holds"
    );

    let mut missing = boot.clone();
    missing.content_id = None;
    assert_eq!(
        missing.identity_description(),
        "incomplete (package_content_id)"
    );
    let mut no_origin = boot.clone();
    no_origin.content_origin = None;
    assert!(
        !no_origin.complete(),
        "an identity whose kind is unknown is not a cache fact"
    );
    assert_eq!(
        no_origin.identity_description(),
        "incomplete (content_origin)"
    );
}

#[test]
fn the_session_index_selects_the_longest_verified_entry() {
    let ids: Vec<u32> = (0..96).collect();
    let boot = test_boot(0x11, 16);
    let entries = std::collections::VecDeque::from([
        cached(&ids[..32], 4, 0, 4),
        cached(&ids[..64], 9, 0, 8),
    ]);
    let mut index = crate::session_cache::SessionIndex::new(16, None);
    for entry in &entries {
        index
            .insert_resident(
                entry.slot as u64,
                entry.chain.clone().expect("a stored entry has a chain"),
                entry.stored_pages as u32,
                entry.in_use,
                entry.last_used,
            )
            .expect("matching block width");
    }
    let lookup = admitted_lookup_with_session(
        &boot,
        &entries,
        &ids,
        test_render(),
        12,
        16,
        Some(&mut index),
    );
    assert_eq!(lookup.index, Some(1), "the four-block entry wins");
    assert_eq!(entries[1].key.span(), 64);
    assert_eq!(lookup.reason, "eligible");
}

#[test]
fn a_pinned_index_candidate_cannot_produce_a_hit() {
    let ids: Vec<u32> = (0..64).collect();
    let boot = test_boot(0x11, 16);
    let mut entries = std::collections::VecDeque::from([cached(&ids[..48], 9, 0, 5)]);
    entries[0].in_use = true;
    let mut index = crate::session_cache::SessionIndex::new(16, None);
    index
        .insert_resident(
            9,
            entries[0].chain.clone().unwrap(),
            entries[0].stored_pages as u32,
            true,
            0,
        )
        .unwrap();
    let lookup = admitted_lookup_with_session(
        &boot,
        &entries,
        &ids,
        test_render(),
        12,
        16,
        Some(&mut index),
    );
    assert_eq!(lookup.index, None);
    assert_eq!(lookup.reason, "in_use");
}

#[test]
fn the_session_index_cannot_match_a_changed_package_domain() {
    let ids: Vec<u32> = (0..64).collect();
    let entries = std::collections::VecDeque::from([cached(&ids[..48], 9, 0, 5)]);
    let mut index = crate::session_cache::SessionIndex::new(16, None);
    index
        .insert_resident(
            9,
            entries[0].chain.clone().unwrap(),
            entries[0].stored_pages as u32,
            false,
            0,
        )
        .unwrap();
    let mut changed = test_boot(0x11, 16);
    changed.weights = Some(ContentDigest::new([0x44; 32]));
    let lookup = admitted_lookup_with_session(
        &changed,
        &entries,
        &ids,
        test_render(),
        12,
        16,
        Some(&mut index),
    );
    assert_eq!(lookup.index, None);
    assert_eq!(lookup.reason, "weights");
}

#[test]
fn media_and_audio_are_typed_refusals_with_no_hits_or_stores() {
    let image_facts = prefix_request_facts(
        64,
        true,
        1,
        false,
        false,
        16,
        4096,
        12,
        PrefixOwnership::Single,
        false,
    );
    let decision = prefix_decision(PrefixRoute::ChatCompletions, &image_facts, true);
    assert_eq!(decision.code(), "image_identity");
    assert!(matches!(decision, PolicyDecision::Refused(_)));
    assert_eq!(
        prefix_decision(PrefixRoute::Responses, &image_facts, true).code(),
        "image_identity",
        "streaming never widens a refusal"
    );

    let audio_facts = prefix_request_facts(
        64,
        false,
        0,
        true,
        false,
        16,
        4096,
        12,
        PrefixOwnership::Single,
        false,
    );
    assert_eq!(
        prefix_decision(PrefixRoute::Messages, &audio_facts, true).code(),
        "audio_unsupported"
    );

    let mut hook = ServingPrefixHook::new();
    hook.note_refusal(decision.code());
    let metrics = hook.metrics();
    assert_eq!(metrics.hits, 0);
    assert_eq!(metrics.stores, 0);
    assert_eq!(metrics.refusals.get("image_identity"), Some(&1));
    assert_eq!(
        storable_span(true, true, false, 64, 16),
        None,
        "an image request may never store a text prefix"
    );
    assert_eq!(storable_span(true, false, true, 64, 16), None);
}

#[test]
fn fixed_pool_geometry_and_opt_out_map_to_typed_reasons() {
    let mut facts = serving_facts();
    facts.kv_pool = KvPool::Fixed;
    assert_eq!(
        prefix_decision(PrefixRoute::ChatCompletions, &facts, true).code(),
        "fixed_kv_pool"
    );

    let mut facts = serving_facts();
    facts.geometry.serving_page_tokens = 0;
    assert_eq!(
        prefix_decision(PrefixRoute::ChatCompletions, &facts, true).code(),
        "page_geometry_mismatch"
    );

    let mut facts = serving_facts();
    facts.geometry.context_limit = 10;
    assert_eq!(
        prefix_decision(PrefixRoute::ChatCompletions, &facts, true).code(),
        "context_limit"
    );

    let mut facts = serving_facts();
    facts.opt_out = true;
    assert_eq!(
        prefix_decision(PrefixRoute::ChatCompletions, &facts, true).code(),
        "user_opt_out"
    );

    let mut facts = serving_facts();
    facts.ownership = PrefixOwnership::Batch {
        lane: 0,
        max_batch: 2,
        page_rebinding_measured: false,
    };
    assert_eq!(
        prefix_decision(PrefixRoute::ChatCompletions, &facts, true).code(),
        "batch_restore"
    );
    facts.ownership = PrefixOwnership::Batch {
        lane: 0,
        max_batch: 2,
        page_rebinding_measured: true,
    };
    assert!(prefix_decision(PrefixRoute::ChatCompletions, &facts, true).is_eligible());
    facts.ownership = PrefixOwnership::Batch {
        lane: 2,
        max_batch: 2,
        page_rebinding_measured: true,
    };
    assert_eq!(
        prefix_decision(PrefixRoute::ChatCompletions, &facts, true).code(),
        "no_such_lane"
    );

    // Rollout off is a bypass and can never become eligible.
    let facts = serving_facts();
    let off = prefix_decision(PrefixRoute::ChatCompletions, &facts, false);
    assert_eq!(off.code(), "caching_disabled");
    assert!(!off.is_eligible());
    assert_eq!(
        prefix_decision(PrefixRoute::ChatCompletions, &facts, true).code(),
        "eligible"
    );
}

#[test]
fn a_failed_restore_is_never_a_hit_or_completed_work() {
    let mut hook = ServingPrefixHook::new();
    let ticket = hook.grant_hit();
    hook.release(ticket).expect("an open hit ticket releases");
    let metrics = hook.metrics();
    assert_eq!(metrics.hits, 0, "admission is not a hit");
    assert_eq!(metrics.misses, 0);
    assert_eq!(metrics.stores, 0);
    assert_eq!(metrics.releases, 1);
    assert_eq!(metrics.reused_tokens, 0);
    assert_eq!(metrics.reused_pages, 0);
    assert_eq!(metrics.open_tickets, 0);

    // The same ticket cannot be confirmed after release.
    assert!(hook.hit(ticket, 32, 16).is_err());
    assert_eq!(hook.metrics().hits, 0);
    assert_eq!(hook.metrics().hook_faults, 1);
}

#[test]
fn a_failed_fresh_request_is_never_a_miss_or_store() {
    let mut hook = ServingPrefixHook::new();
    let ticket = hook.grant_fresh();
    hook.release(ticket).expect("an open fresh ticket releases");
    let metrics = hook.metrics();
    assert_eq!(metrics.misses, 0);
    assert_eq!(metrics.stores, 0);
    assert_eq!(metrics.releases, 1);
    assert_eq!(metrics.open_tickets, 0);

    // A completed miss with a suppressed store is a miss, not a store.
    let ticket = hook.grant_fresh();
    hook.miss(ticket, false).expect("fresh ticket misses once");
    let metrics = hook.metrics();
    assert_eq!(metrics.misses, 1);
    assert_eq!(metrics.stores, 0);

    let ticket = hook.grant_fresh();
    hook.miss(ticket, true).expect("fresh ticket stores once");
    assert_eq!(hook.metrics().stores, 1);
}

#[test]
fn same_prefix_concurrent_admissions_do_not_alias_or_double_count() {
    let ids: Vec<u32> = (0..64).collect();
    let boot = test_boot(0x11, 16);
    let mut entries = std::collections::VecDeque::from([CachedPrefix {
        in_use: true,
        ..cached(&ids[..48], 9, 0, 5)
    }]);
    let mut hook = ServingPrefixHook::new();

    // The first admission pinned the source. A concurrent second request
    // must not restore the same mutable lease; it is a typed in-use refusal.
    let blocked = admitted_lookup(&boot, &entries, &ids, test_render(), 12, 16);
    assert_eq!(blocked.index, None);
    assert_eq!(blocked.reason, "in_use");
    assert_eq!(hook.metrics().hits, 0);

    // Confirming the restore closes one hit and returns the pin; the entry
    // is then selectable again.
    let ticket = hook.grant_hit();
    hook.hit(ticket, 48, 16).expect("one confirmed hit");
    entries[0].in_use = false;
    assert_eq!(hook.metrics().hits, 1);
    assert_eq!(hook.metrics().reused_tokens, 48);
    assert_eq!(hook.metrics().reused_pages, 3);
    assert_eq!(
        admitted_lookup(&boot, &entries, &ids, test_render(), 12, 16).index,
        Some(0)
    );
}

#[test]
fn capacity_eviction_is_counted_and_pinned_only_stores_are_suppressed() {
    let boot = test_boot(0x11, 16);
    let mut entries = std::collections::VecDeque::new();
    let mut hook = ServingPrefixHook::new();
    let mut seq = 0;
    for (slot, base) in [(9, 0), (10, 1), (11, 2)] {
        let key = identity_for(&boot, &[slot as u32; 16]);
        let outcome = insert_prefix_legacy(
            &mut entries,
            16,
            Some(2),
            key,
            slot,
            base,
            1,
            &mut seq,
            &mut hook,
        );
        assert_eq!(outcome, StoreOutcome::Stored);
    }
    assert_eq!(entries.len(), 2, "capacity is two whole pages");
    assert_eq!(hook.metrics().evictions, 1);
    assert!(
        entries.iter().all(|entry| entry.slot != 9),
        "LRU left first"
    );

    // A pinned-only candidate set refuses the store rather than evicting a
    // live restore source.
    let mut pinned = std::collections::VecDeque::from([
        CachedPrefix {
            in_use: true,
            ..cached(&[1; 16], 9, 0, 1)
        },
        CachedPrefix {
            in_use: true,
            ..cached(&[2; 16], 10, 1, 1)
        },
    ]);
    let outcome = insert_prefix_legacy(
        &mut pinned,
        16,
        Some(1),
        identity_for(&boot, &[3; 16]),
        11,
        2,
        1,
        &mut seq,
        &mut hook,
    );
    assert!(matches!(
        outcome,
        StoreOutcome::Rejected(crate::prefix_cache::CacheError::PinDuringEviction { .. })
    ));
    assert_eq!(pinned.len(), 2);

    // One entry larger than the whole cache is refused before any victim.
    let outcome = insert_prefix_legacy(
        &mut entries,
        16,
        Some(1),
        identity_for(&boot, &[4; 48]),
        12,
        3,
        3,
        &mut seq,
        &mut hook,
    );
    assert!(matches!(
        outcome,
        StoreOutcome::Rejected(crate::prefix_cache::CacheError::EntryTooLarge { .. })
    ));
}

/// C8 ownership: a store into a row that a live restore still names is
/// refused, not allowed to drop the pinned source. Allocation normally
/// prevents this; the defensive seam must fail closed too.
#[test]
fn a_pinned_entry_is_never_replaced_by_a_store_into_its_row() {
    let boot = test_boot(0x11, 16);
    let mut entries = std::collections::VecDeque::from([CachedPrefix {
        in_use: true,
        ..cached(&[1; 16], 9, 0, 1)
    }]);
    let mut hook = ServingPrefixHook::new();
    let mut seq = 0;
    let outcome = insert_prefix_legacy(
        &mut entries,
        16,
        None,
        identity_for(&boot, &[2; 16]),
        9,
        1,
        1,
        &mut seq,
        &mut hook,
    );
    assert!(matches!(
        outcome,
        StoreOutcome::Rejected(crate::prefix_cache::CacheError::PinDuringEviction { .. })
    ));
    assert_eq!(entries.len(), 1, "the pinned source is still owned");
    assert!(entries[0].in_use);
    assert_eq!(entries[0].slot, 9);
}

#[test]
fn idle_prefix_gauges_return_to_zero() {
    let boot = test_boot(0x11, 16);
    let mut hook = ServingPrefixHook::new();
    let idle = prefix_metrics_view_from(&std::collections::VecDeque::new(), 16, &boot, &hook);
    assert_eq!(idle.entries, 0);
    assert_eq!(idle.pages_live, 0);
    assert_eq!(idle.pinned_pages, 0);
    assert_eq!(idle.cache_bytes, 0);
    assert_eq!(idle.tickets_live, 0);
    assert_eq!(idle.tickets_tracked, 0);
    assert_eq!(idle.snapshot_rows_reserved, 0);
    assert_eq!(idle.pages_capacity, Some(64));

    let mut entries = std::collections::VecDeque::new();
    let mut seq = 0;
    insert_prefix_legacy(
        &mut entries,
        16,
        Some(64),
        identity_for(&boot, &[1; 48]),
        9,
        0,
        3,
        &mut seq,
        &mut hook,
    );
    entries[0].in_use = true;
    let ticket = hook.grant_hit();
    let mut reserved = std::collections::BTreeSet::from([9i64]);
    let open = prefix_metrics_view_from(&entries, 16, &boot, &hook);
    assert_eq!(open.tickets_live, 1);
    assert_eq!(open.tickets_tracked, 1);
    assert_eq!(open.pages_live, 3);
    abandon_prefix_admission(&mut hook, &mut entries, &mut reserved, Some(ticket), 9, 9);
    assert!(reserved.is_empty());
    assert!(!entries[0].in_use);
    let closed = prefix_metrics_view_from(&entries, 16, &boot, &hook);
    assert_eq!(closed.tickets_live, 0);
    assert_eq!(closed.pages_live, 3);
}

#[test]
fn prefix_metric_names_and_values_match_across_json_and_prometheus() {
    let boot = test_boot(0x11, 16);
    let mut entries = std::collections::VecDeque::new();
    let mut hook = ServingPrefixHook::new();
    let mut seq = 0;
    insert_prefix_legacy(
        &mut entries,
        16,
        Some(64),
        identity_for(&boot, &[1; 48]),
        9,
        0,
        3,
        &mut seq,
        &mut hook,
    );
    let ticket = hook.grant_hit();
    hook.hit(ticket, 32, 16).expect("confirmed hit");
    let ticket = hook.grant_fresh();
    hook.miss(ticket, false).expect("completed miss");
    hook.note_refusal("image_identity");

    let view = prefix_metrics_view_from(&entries, 16, &boot, &hook);
    let prometheus = metrics_body_full(&Metrics::default(), None, Some(&view));
    let json = metrics_json_full(&Metrics::default(), None, Some(&view));

    for name in [
        "ember_prefix_hits_total",
        "ember_prefix_misses_total",
        "ember_prefix_stores_total",
        "ember_prefix_evictions_total",
        "ember_prefix_invalidations_total",
        "ember_prefix_pages_live",
        "ember_prefix_pages_capacity",
        "ember_prefix_tickets_live",
        "ember_prefix_tickets_tracked",
        "ember_snapshot_rows_reserved",
        "ember_prefix_cache_bytes",
        "ember_prefix_cache_bytes_capacity",
        "ember_prefix_reused_tokens_total",
        "ember_prefix_refusals_total",
    ] {
        assert!(
            prometheus.contains(name),
            "Prometheus is missing {name}:\n{prometheus}"
        );
        assert!(
            json.get(name).is_some()
                || json
                    .as_object()
                    .expect("object")
                    .keys()
                    .any(|key| key.starts_with(&format!("{name}{{"))),
            "JSON is missing {name}"
        );
    }
    assert!(prometheus.contains("\nember_prefix_hits_total 1\n"));
    assert!(prometheus.contains("\nember_prefix_misses_total 1\n"));
    assert!(prometheus.contains("\nember_prefix_reused_tokens_total 32\n"));
    assert!(prometheus.contains("ember_prefix_refusals_total{reason=\"image_identity\"} 1"));
    assert_eq!(json["ember_prefix_hits_total"], 1);
    assert_eq!(json["ember_prefix_misses_total"], 1);
    assert_eq!(json["ember_prefix_reused_tokens_total"], 32);
    assert_eq!(json["ember_prefix_pages_live"], 3);
    assert_eq!(
        json["ember_prefix_refusals_total{reason=\"image_identity\"}"],
        1
    );
    assert_eq!(json["ember_prefix_tickets_live"], 0);
}

/// The new suppression counter is a labelled series: the stable reasons
/// render in sorted order in both documents, an event with no reason does
/// not invent a zero series, and a session boot always names the metric.
#[test]
fn session_store_suppression_metric_matches_across_json_and_prometheus() {
    let boot = test_boot(0x11, 16);
    let entries = std::collections::VecDeque::new();
    let hook = ServingPrefixHook::new();
    let mut view = prefix_metrics_view_from(&entries, 16, &boot, &hook);
    view.session_cache = true;
    let mut metrics = Metrics::default();
    *metrics
        .session_store_suppressed
        .entry("no_checkpoint")
        .or_insert(0) += 1;
    *metrics
        .session_store_suppressed
        .entry("equal_span")
        .or_insert(0) += 2;

    let prometheus = metrics_body_full(&metrics, None, Some(&view));
    let json = metrics_json_full(&metrics, None, Some(&view));
    assert!(prometheus.contains("# TYPE ember_session_store_suppressed_total counter\n"));
    assert!(prometheus.contains("ember_session_store_suppressed_total{reason=\"equal_span\"} 2\n"));
    assert!(
        prometheus.contains("ember_session_store_suppressed_total{reason=\"no_checkpoint\"} 1\n")
    );
    assert!(
        prometheus.find("reason=\"equal_span\"").unwrap()
            < prometheus.find("reason=\"no_checkpoint\"").unwrap(),
        "the labelled series are sorted by reason:\n{prometheus}"
    );
    assert_eq!(
        json["ember_session_store_suppressed_total{reason=\"equal_span\"}"],
        2
    );
    assert_eq!(
        json["ember_session_store_suppressed_total{reason=\"no_checkpoint\"}"],
        1
    );

    let empty = metrics_body_full(&Metrics::default(), None, Some(&view));
    assert!(
        empty.contains("\nember_session_store_suppressed_total 0\n"),
        "a session boot names the counter before its first suppression:\n{empty}"
    );
    let legacy = {
        let mut view = view.clone();
        view.session_cache = false;
        metrics_body_full(&metrics, None, Some(&view))
    };
    assert!(
        !legacy.contains("ember_session_store_suppressed_total"),
        "a legacy prefix-cache document must not gain the session series"
    );
}

/// One turn of a growing conversation: the first turn stores the last whole
/// page of the part every replay reproduces; the next turn restores it,
/// prefills the prompt tail, the replayed answer and the new user tokens,
/// and extends the same entry to its own prompt boundary. Resident tokens
/// are the latest span, not a sum.
#[test]
fn a_session_turn_stores_the_prompt_boundary_and_extends_it() {
    let page = 16usize;
    let pool = PagePool::new(128);
    let boot = test_boot(0x11, page as u32);
    let mut cached = std::collections::VecDeque::new();
    let mut hook = ServingPrefixHook::new();
    let mut seq = 0u64;
    let mut released = Vec::new();

    // Turn 1: 48 prompt tokens + a 20-token answer. A synthetic prompt has
    // no rendered header, so its whole length is replayable and the
    // boundary is the last page that leaves one token to decode from: the
    // entry covers 32 tokens (2 pages), not the prompt end.
    let ids: Vec<u32> = (0..48).collect();
    let answer: Vec<u32> = (100..120).collect();
    let boundary = session_prompt_span(ids.len(), page, ids.len());
    assert_eq!(boundary, 32);
    let tokens = session_store_tokens(&ids, boundary, boundary, page).expect("prompt page span");
    assert_eq!(tokens.len(), 32);
    let key = identity_for(&boot, &tokens);
    let mut lease = pool.lease(4).expect("four whole pages");
    let page_ids: Vec<i32> = lease.pages().iter().take(2).map(|id| *id as i32).collect();
    assert_eq!(
        insert_prefix_releasing(
            &mut cached,
            page,
            None,
            key,
            9,
            0,
            page_ids,
            Some(&mut lease),
            5,
            crate::prefix_cache::StateArm::Dense,
            &mut seq,
            &mut hook,
            &mut released,
        ),
        StoreOutcome::Stored
    );
    assert_eq!(cached.len(), 1);
    assert_eq!(cached[0].key.span(), 32);
    assert_eq!(cached[0].stored_pages, 2);
    assert!(released.is_empty());

    // Turn 2: the prompt is the whole previous turn plus a 5-token user
    // suffix. The restore stops at 32; the dropped prompt tail, the answer
    // and the new user tokens are prefilled.
    let mut prompt = ids.clone();
    prompt.extend_from_slice(&answer);
    prompt.extend(200..205);
    assert_eq!(prompt.len(), 73);
    let hit = admitted_lookup(&boot, &cached, &prompt, test_render(), 20, page);
    assert_eq!(hit.index, Some(0));
    let suffix = prompt.len() - cached[0].key.span();
    assert_eq!(suffix, 41, "the reserved tail, the answer and the new turn");

    // The request owns the entry's prefix pages plus a fresh suffix lease.
    // 73 prompt + 20 answer tokens = 6 pages, so the suffix needs 4.
    let mut suffix_lease = pool.lease(4).expect("four suffix pages");
    let lane_pages: Vec<i32> = cached[0]
        .pages
        .iter()
        .copied()
        .chain(suffix_lease.pages().iter().map(|id| *id as i32))
        .collect();
    assert_eq!(lane_pages.len(), 6);

    // 73 prompt tokens: the last whole page is 64.
    let boundary2 = session_prompt_span(prompt.len(), page, prompt.len());
    assert_eq!(boundary2, 64);
    let tokens2 =
        session_store_tokens(&prompt, boundary2, boundary2, page).expect("prompt page span");
    assert_eq!(tokens2.len(), 64);
    let key2 = identity_for(&boot, &tokens2);
    let outcome = extend_prefix_in_place(
        &mut cached,
        page,
        9,
        10,
        boundary2,
        key2,
        &lane_pages,
        Some(&mut suffix_lease),
        0..0,
        None,
        crate::prefix_cache::StateArm::Dense,
        &mut seq,
        &mut released,
    );
    assert!(outcome.extended, "{outcome:?}");
    assert_eq!(outcome.pages, 2, "two new whole pages are adopted");
    assert_eq!(outcome.tokens, 32);
    assert_eq!(cached.len(), 1, "one resident copy per lineage");
    assert_eq!(cached[0].key.span(), 64);
    assert_eq!(cached[0].stored_pages, 4);
    assert_eq!(cached[0].slot, 10, "the new state row is the entry's");
    assert_eq!(cached[0].pages.len(), 4);
    assert_eq!(
        suffix_lease.len(),
        2,
        "the answer tail past the boundary stays with the request"
    );
    let resident: usize = cached.iter().map(|entry| entry.key.span()).sum();
    assert_eq!(
        resident, 64,
        "resident tokens are the latest span, not a sum"
    );
    assert_eq!(released.len(), 0);
}

/// Ten turns of one conversation: one entry, growing to the latest
/// page-whole turn, and every turn after the first prefills only the
/// tokens past the previous span.
#[test]
fn a_ten_turn_session_keeps_one_entry_and_prefills_only_the_suffix() {
    let page = 16usize;
    let pool = PagePool::new(256);
    let boot = test_boot(0x11, page as u32);
    let mut cached = std::collections::VecDeque::new();
    let mut hook = ServingPrefixHook::new();
    let mut seq = 0u64;
    let mut released = Vec::new();
    let mut conversation: Vec<u32> = (0..48).collect();
    let mut last_span = 0usize;
    let mut next_token = 1000u32;
    let mut slot = 20i64;

    for turn in 0..10 {
        let mut prompt = conversation.clone();
        for _ in 0..5 {
            prompt.push(next_token);
            next_token += 1;
        }
        let hit = admitted_lookup(&boot, &cached, &prompt, test_render(), 24, page);
        let span = match hit.index {
            Some(index) => cached[index].key.span(),
            None => 0,
        };
        if turn == 0 {
            assert_eq!(hit.index, None, "the first turn is a cold prefill");
        } else {
            assert_eq!(hit.index, Some(0), "the same entry continues the lineage");
            assert_eq!(
                span, last_span,
                "the hit starts at the entry's previous span"
            );
        }
        let suffix = prompt.len() - span;
        assert!(suffix > 0);
        if turn > 0 {
            // The entry stops strictly inside the previous prompt, so the
            // reserved prompt tail, the previous answer and the new user
            // tokens are the suffix.
            assert!(
                suffix <= page + 20 + 5,
                "only the prompt tail, the previous answer and the new user turn \
                     are prefilled: {suffix}"
            );
        }

        let answer: Vec<u32> = (0..20)
            .map(|_| {
                next_token += 1;
                next_token - 1
            })
            .collect();
        let total_pages = (prompt.len() + answer.len()).div_ceil(page);
        let boundary = synthetic_span(prompt.len(), page);
        assert!(boundary.is_multiple_of(page));
        assert!(boundary < prompt.len(), "the prompt end is not advertised");

        if turn == 0 {
            let tokens = session_store_tokens(&prompt, boundary, boundary, page)
                .expect("the prompt page span");
            let key = identity_for(&boot, &tokens);
            let mut lease = pool.lease(total_pages).expect("the turn's pages");
            let mut page_ids: Vec<i32> = lease.pages().iter().map(|id| *id as i32).collect();
            page_ids.truncate(boundary / page);
            assert_eq!(
                insert_prefix_releasing(
                    &mut cached,
                    page,
                    None,
                    key,
                    slot,
                    0,
                    page_ids,
                    Some(&mut lease),
                    total_pages,
                    crate::prefix_cache::StateArm::Dense,
                    &mut seq,
                    &mut hook,
                    &mut released,
                ),
                StoreOutcome::Stored
            );
        } else {
            let old_pages = cached[0].stored_pages;
            let suffix_pages = total_pages - old_pages;
            let mut lease = pool.lease(suffix_pages).expect("the suffix pages");
            let lane_pages: Vec<i32> = cached[0]
                .pages
                .iter()
                .copied()
                .chain(lease.pages().iter().map(|id| *id as i32))
                .collect();
            let tokens = session_store_tokens(&prompt, boundary, boundary, page)
                .expect("the prompt page span");
            let key = identity_for(&boot, &tokens);
            slot += 1;
            let outcome = extend_prefix_in_place(
                &mut cached,
                page,
                slot - 1,
                slot,
                boundary,
                key,
                &lane_pages,
                Some(&mut lease),
                0..0,
                None,
                crate::prefix_cache::StateArm::Dense,
                &mut seq,
                &mut released,
            );
            assert!(outcome.extended, "turn {turn}: {outcome:?}");
        }
        conversation = prompt;
        conversation.extend_from_slice(&answer);
        last_span = boundary;
        assert_eq!(cached.len(), 1, "turn {turn}");
        assert_eq!(cached[0].key.span(), boundary, "turn {turn}");
        assert_eq!(
            cached[0].pages.len(),
            boundary / page,
            "turn {turn}: the entry owns exactly the boundary pages"
        );
        let resident: usize = cached.iter().map(|entry| entry.key.span()).sum();
        assert_eq!(
            resident, boundary,
            "turn {turn}: resident tokens are the latest span, not a sum"
        );
    }
    assert_eq!(cached.len(), 1, "ten turns, one resident copy");
    assert_eq!(
        cached[0].key.span(),
        last_span,
        "the entry grew to the last prompt's page boundary, not the final answer's"
    );
    assert_eq!(released.len(), 0);
}

#[test]
fn two_sessions_sharing_a_system_prompt_keep_their_own_lineage() {
    let page = 16usize;
    let pool = PagePool::new(128);
    let boot = test_boot(0x11, page as u32);
    let mut cached = std::collections::VecDeque::new();
    let mut hook = ServingPrefixHook::new();
    let mut seq = 0u64;
    let mut released = Vec::new();
    let system: Vec<u32> = (0..32).collect();

    let mut build = |suffix: &[u32], slot: i64, start: u32| {
        let mut prompt = system.clone();
        prompt.extend_from_slice(suffix);
        let answer: Vec<u32> = (start..start + 20).collect();
        let total = (prompt.len() + answer.len()).div_ceil(page);
        let boundary = synthetic_span(prompt.len(), page);
        let tokens = session_store_tokens(&prompt, boundary, boundary, page).unwrap();
        let key = identity_for(&boot, &tokens);
        let mut lease = pool.lease(total).unwrap();
        let mut page_ids: Vec<i32> = lease.pages().iter().map(|id| *id as i32).collect();
        page_ids.truncate(boundary / page);
        let _ = supersede_session_lineage(&mut cached, &key, &tokens).unwrap();
        insert_prefix_releasing(
            &mut cached,
            page,
            None,
            key,
            slot,
            0,
            page_ids,
            Some(&mut lease),
            total,
            crate::prefix_cache::StateArm::Dense,
            &mut seq,
            &mut hook,
            &mut released,
        );
        (prompt, answer, boundary)
    };
    let suffix_a: Vec<u32> = (200..220).collect();
    let suffix_b: Vec<u32> = (300..320).collect();
    let (prompt_a, answer_a, span_a) = build(&suffix_a, 30, 400);
    let (prompt_b, answer_b, span_b) = build(&suffix_b, 31, 500);
    assert_eq!(span_a, 48);
    assert_eq!(span_b, 48);
    assert_eq!(
        cached.len(),
        2,
        "a shared system prompt is not a shared lineage once the entry covers the \
             different user tokens"
    );

    let mut next_a = prompt_a.clone();
    next_a.extend_from_slice(&answer_a);
    next_a.push(999);
    let hit_a = admitted_lookup(&boot, &cached, &next_a, test_render(), 24, page);
    assert_eq!(cached[hit_a.index.unwrap()].slot, 30);
    let mut next_b = prompt_b.clone();
    next_b.extend_from_slice(&answer_b);
    next_b.push(999);
    let hit_b = admitted_lookup(&boot, &cached, &next_b, test_render(), 24, page);
    assert_eq!(cached[hit_b.index.unwrap()].slot, 31);
    assert!(
        hit_a.index != hit_b.index,
        "each session restores only its own entry"
    );
}

/// One copy per lineage includes the equal-span case: a repeated store of
/// the same token prefix supersedes the resident copy instead of leaving
/// two valid entries.
#[test]
fn an_equal_span_store_supersedes_the_lineage_copy() {
    let page = 16usize;
    let boot = test_boot(0x11, page as u32);
    let tokens: Vec<u32> = (0..32).collect();
    let key = identity_for(&boot, &tokens);
    let mut cached = std::collections::VecDeque::from([self::cached(&tokens, 9, 0, 2)]);
    let released =
        supersede_session_lineage(&mut cached, &key, &tokens).expect("unpinned predecessor");
    assert_eq!(released.len(), 1, "the equal-span copy was superseded");
    assert!(cached.is_empty(), "one copy per lineage");
}

/// A `Serving` with a complete prefix boot and a live snapshot ring but no
/// CUDA session: enough to drive `prefix_store`'s early product gates.
pub(crate) fn session_store_serving(page: usize) -> Serving {
    session_store_serving_with(page, true)
}

/// The same fixture with the session switch under the caller's control: a
/// legacy `--prefix-cache` boot has `session_cache == false` and still
/// stores the checkpoint its ladder staged.
pub(crate) fn session_store_serving_with(page: usize, session_cache: bool) -> Serving {
    let mut serving = replay_serving(false, &[], false);
    serving.page_tokens = page;
    serving.prefix_cache = true;
    serving.session_cache = session_cache;
    serving.prefix_boot = Some(test_boot(0x11, page as u32));
    serving
}

/// Give a replay boot a restore rung without changing any staged graph:
/// the cache store/admission seams only ask whether the declaration exists.
pub(crate) fn declare_restore_graph(serving: &mut Serving) {
    serving
        .contracts
        .model
        .graphs
        .push(ember_core::GraphContract {
            pending_token: None,
            name: "restore1".to_string(),
            kind: crate::contract_stage::kind::RESTORE,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            inputs: Vec::new(),
        });
}

/// A media miss never publishes a token-only session entry, even when its
/// prompt ends on a whole page. `PrefixBoot::key` carries no image/audio
/// identity; an entry here would let a later text prompt restore KV
/// conditioned on media it never supplied.
#[test]
fn a_media_miss_with_a_page_multiple_prompt_stores_nothing() {
    let page = 16usize;
    let ids: Vec<u32> = (0..64).collect();
    let images = [vision_image(1, 4)];
    for (name, audio) in [("image", false), ("audio", true)] {
        let mut serving = session_store_serving(page);
        let media: &[ember_core::VisionInputs] = if audio { &[] } else { &images };
        let stored = serving.prefix_store(
            &ids,
            synthetic_span(ids.len(), page),
            synthetic_span(ids.len(), page),
            false,
            1,
            0,
            &[],
            None,
            ids.len() / page,
            crate::prefix_cache::StateArm::Dense,
            media,
            audio,
        );
        assert!(!stored, "{name}: media miss stored an entry");
        assert!(
            serving.cached.is_empty(),
            "{name}: media miss left a resident entry"
        );
        assert_eq!(
            serving.metrics.session_store_suppressed.get("not_storable"),
            Some(&1),
            "{name}: the media product gate is not the boundary gate"
        );
    }
}

/// A package with no restore graph cannot serve a hit under `--mtp`, even
/// when a dense lane left an entry behind: both resume ladders would fail
/// at their first rung. The admission is a typed bypass, and a fresh
/// request still runs its ordinary ladder.
#[test]
fn an_mtp_boot_without_a_restore_graph_bypasses_a_hit() {
    let page = 16usize;
    let ids: Vec<u32> = (0..64).collect();
    let mut serving = session_store_serving(page);
    declare_restore_graph(&mut serving);
    assert!(serving.prefix_store(
        &ids,
        48,
        48,
        false,
        1,
        0,
        &[],
        None,
        ids.len() / page,
        crate::prefix_cache::StateArm::Dense,
        &[],
        false,
    ));
    serving.mtp = true;
    serving
        .contracts
        .model
        .graphs
        .retain(|graph| graph.kind != crate::contract_stage::kind::RESTORE);
    let admission = serving
        .prefix_admit(
            PrefixRoute::ChatCompletions,
            &[],
            0,
            &ids,
            12,
            false,
            false,
            &[],
            false,
            PrefixOwnership::Single,
            0,
            true,
        )
        .expect("a bypass still gets a fresh admission");
    assert_eq!(admission.resume.prefix_len, 0);
    assert_eq!(
        admission.view.map(|view| (view.decision, view.reason)),
        Some(("bypass", "no_restore_graph")),
        "the admission names the missing capability"
    );
}

/// The admission seam no longer bypasses an MTP request: a resident entry
/// whose span is a whole page and shorter than the prompt is admitted as a
/// hit, with the pin and the destination snapshot row the resume ladder
/// reads.
#[test]
fn an_mtp_lane_admits_a_resident_prefix() {
    let page = 16usize;
    let ids: Vec<u32> = (0..64).collect();
    let mut serving = session_store_serving(page);
    serving.mtp = true;
    declare_restore_graph(&mut serving);
    assert!(
        serving.prefix_store(
            &ids,
            48,
            48,
            false,
            1,
            0,
            &[],
            None,
            ids.len() / page,
            // An `--mtp` boot restores only a speculative-staged row, so
            // the resident control entry is the arm it will admit.
            StateArm::Speculative,
            &[],
            false,
        ),
        "the control entry stores"
    );
    let admission = serving
        .prefix_admit(
            PrefixRoute::ChatCompletions,
            &[],
            0,
            &ids,
            12,
            false,
            false,
            &[],
            false,
            PrefixOwnership::Single,
            0,
            true,
        )
        .expect("an MTP admission has a snapshot row");
    assert_eq!(
        admission.resume.prefix_len, 48,
        "the whole-page hit is admitted"
    );
    assert_eq!(
        admission.view.map(|view| view.decision),
        Some("hit"),
        "the decision view reports the hit the lane will run"
    );
    assert_eq!(
        serving.metrics.session_admission_hits, 1,
        "the session counter sees the hit"
    );
    assert!(
        serving
            .cached
            .iter()
            .any(|entry| entry.slot == admission.resume.prefix_slot && entry.in_use),
        "the source entry is pinned before the snapshot row is allocated"
    );
}

/// The store boundary the MTP prefill snapshots is the same one the
/// finalizer will advertise: the session boundary under `--session-cache`,
/// the whole-page prompt span under legacy `--prefix-cache`, and zero on a
/// hit or a package with no restore graph.
#[test]
fn an_mtp_store_boundary_follows_the_cache_mode() {
    let page = 16usize;
    let ids_len = 64usize;
    let mut serving = session_store_serving(page);
    serving.mtp = true;
    declare_restore_graph(&mut serving);
    assert_eq!(
        serving.mtp_store_boundary(ids_len, 48, 0),
        48,
        "the session ladder stores at the advertised session boundary"
    );
    assert_eq!(
        serving.mtp_store_boundary(ids_len, 32, 32),
        0,
        "a hit whose replay stops at the admitted prefix asks for no snapshot"
    );
    assert_eq!(
        serving.mtp_store_boundary(64, 64, 32),
        48,
        "a hit that leaves another whole page snapshots the grown boundary"
    );

    let mut legacy = session_store_serving_with(page, false);
    legacy.mtp = true;
    declare_restore_graph(&mut legacy);
    assert_eq!(
        legacy.mtp_store_boundary(ids_len, 48, 0),
        48,
        "legacy prefix-cache stores at the whole-page span"
    );
    assert_eq!(
        legacy.mtp_store_boundary(64, 64, 32),
        0,
        "the legacy arm has no extension, so a hit stores nothing"
    );
    legacy
        .contracts
        .model
        .graphs
        .retain(|graph| graph.kind != crate::contract_stage::kind::RESTORE);
    assert_eq!(
        legacy.mtp_store_boundary(ids_len, 48, 0),
        0,
        "a package with no restore graph stores nothing"
    );
}

/// The plan-owned restore sees an MTP ladder as already launched.
///
/// An MTP join has no `PrefillState`: its publisher ladder runs inside
/// `prepare_mtp_lane`, so `plan_report` must carry that launch count into
/// `PrefillReport.launched`. A world prefix disagreement then takes the
/// typed failure, never the slice-2 re-stage of a ladder whose suffix
/// prefill has already run.
#[test]
fn an_mtp_join_reports_its_launched_ladder_to_the_plan() {
    const SLOT: i64 = 1;
    const SPAN: usize = 3_072;
    let mut serving = join_restore_serving(64);
    serving.generation = 7;
    let mut decoding = test_live(pair().0);
    decoding.slot = 0;
    decoding.streaming = false;
    let mut joining = test_live(pair().0);
    joining.slot = SLOT;
    joining.streaming = false;
    joining.ids = vec![7; 4_096];
    joining.resume.prefix_len = SPAN;
    joining.mtp = Some(mtp_test_sidecar());
    joining.mtp_launches = 3;
    let report = serving.plan_report(
        &[decoding],
        &[joining],
        1,
        false,
        &std::collections::BTreeSet::new(),
    );
    let view = report
        .prefill
        .get(&SLOT)
        .expect("the joining lane's report");
    assert_eq!(view.prefix_len, SPAN);
    assert!(
        view.next.is_none(),
        "the publisher ladder has no staged rung"
    );
    assert_eq!(view.launched, 3, "the ladder's launches reach the plan");

    // One rank restored a different span. The world cannot demote a ladder
    // that already launched.
    let mut differing = report.clone();
    differing.prefill.get_mut(&SLOT).unwrap().prefix_len = 0;
    let plan =
        crate::launch_plan::plan_step(&[report, differing.clone(), differing.clone(), differing]);
    assert!(
        matches!(
            plan.failure,
            Some(crate::launch_plan::StepFailure::Prefill(
                crate::launch_plan::PrefillFailure::Prefix { slot: SLOT }
            ))
        ),
        "an MTP join's prefix disagreement fails the step: {:?}",
        plan.failure
    );
}

/// A staged MTP publisher ladder for the four-rank join tests.
///
/// The real `stage_mtp_lane` builds this frame from the package; the
/// planner and commit seams only need the reports, positions and state
/// block, so this fixture is the same shape without a device.
pub(crate) fn mtp_staged_ladder(
    prompt_len: usize,
    prefix_len: usize,
    slot: i64,
    state_slot: i64,
    start: usize,
    end: usize,
) -> MtpPrefillState {
    let report = |graph: &str, sample: bool, start: usize, end: usize, sequence: i64| {
        crate::contract_stage::Report {
            graph: graph.to_string(),
            bytes: 0,
            skipped: Vec::new(),
            sample,
            pending_input: false,
            prompt_start: start,
            prompt_end: end,
            frame: 0,
            sequence,
            boundary: None,
        }
    };
    MtpPrefillState {
        frame: ember_core::Frame {
            writes: Vec::new(),
            host: Vec::new(),
            launch_streams: vec![None, None, None],
            launches: 0,
            unresolved: Vec::new(),
        },
        reports: vec![
            report("prefill128", true, start, end, 1),
            report("snapshot1", false, start, end, 2),
        ],
        next: 0,
        last_prefill: 0,
        resume: crate::contract_stage::Resume {
            prefix_len,
            prefix_slot: 3,
            snapshot_slot: 4,
            generation: 9,
            page_base: 0,
        },
        slot,
        state_slot,
        execution_rows: 8,
        prompt_len,
        budget: 8,
        eos: EosPolicy::default(),
        host_stop: false,
        cache_boundary: prefix_len,
        admission: None,
        first_token: -1,
        engram_rows: vec![64, 0],
        prearmed: None,
        whole_ladder: true,
        cohort: 1,
        hit_refused: false,
        refusal: None,
    }
}

/// A staged MTP publisher ladder cut into `rungs` suffix prefills with no
/// closing snapshot. The real `stage_mtp_lane` emits one report per
/// `--admission-prefill-chunk`; this is the same report shape without a
/// package, so a test can drive one plan boundary per rung.
pub(crate) fn mtp_chunked_ladder(
    prompt_len: usize,
    prefix_len: usize,
    slot: i64,
    state_slot: i64,
    start: usize,
    end: usize,
    rungs: usize,
) -> MtpPrefillState {
    let report = |graph: &str, sample: bool, start: usize, end: usize, sequence: i64| {
        crate::contract_stage::Report {
            graph: graph.to_string(),
            bytes: 0,
            skipped: Vec::new(),
            sample,
            pending_input: false,
            prompt_start: start,
            prompt_end: end,
            frame: 0,
            sequence,
            boundary: None,
        }
    };
    let rungs = rungs.max(1);
    let chunk = (end - start).div_ceil(rungs).max(1);
    let mut reports = Vec::new();
    let mut at = start;
    for index in 0..rungs {
        let next = if index + 1 == rungs {
            end
        } else {
            (at + chunk).min(end)
        };
        if next <= at {
            break;
        }
        reports.push(report("prefill64", true, at, next, index as i64 + 1));
        at = next;
    }
    assert_eq!(at, end, "the chunk fixture covers the whole suffix");
    assert!(!reports.is_empty(), "the chunk fixture needs a rung");
    let rungs = reports.len();
    MtpPrefillState {
        frame: ember_core::Frame {
            writes: Vec::new(),
            host: Vec::new(),
            launch_streams: vec![None, None, None],
            launches: 0,
            unresolved: Vec::new(),
        },
        reports,
        next: 0,
        last_prefill: rungs - 1,
        resume: crate::contract_stage::Resume {
            prefix_len,
            prefix_slot: 3,
            snapshot_slot: 4,
            generation: 9,
            page_base: 0,
        },
        slot,
        state_slot,
        execution_rows: 8,
        prompt_len,
        budget: 8,
        eos: EosPolicy::default(),
        host_stop: false,
        cache_boundary: prefix_len,
        admission: None,
        first_token: -1,
        engram_rows: vec![0; rungs],
        prearmed: None,
        whole_ladder: true,
        cohort: 1,
        hit_refused: false,
        refusal: None,
    }
}

pub(crate) fn mtp_report(
    graph: &str,
    sequence: i64,
    boundary: Option<usize>,
) -> crate::contract_stage::Report {
    crate::contract_stage::Report {
        graph: graph.to_string(),
        bytes: 0,
        skipped: Vec::new(),
        sample: false,
        pending_input: false,
        prompt_start: 0,
        prompt_end: 0,
        frame: 0,
        sequence,
        boundary,
    }
}

/// The multi-choice `/v1/completions` group path keeps the typed code too,
/// for a real `n: 2` generation and the `max_tokens: 0` prompt-array group.
#[test]
fn a_multi_choice_completion_keeps_the_declared_temperature_code() {
    let refusal = "temperature = 2.5 is outside the supported range 0.01..=2.0 \
                   (0 resolves to the window minimum)";
    for body in [
        serde_json::json!({"prompt": "hi", "n": 2, "max_tokens": 4, "temperature": 2.5}),
        serde_json::json!({
            "prompt": ["hi", "there"], "max_tokens": 0, "echo": true,
            "temperature": 2.5,
        }),
    ] {
        let mut serving = replay_serving(false, &[1], false);
        serving.model_defaults.declared = Some(dsv41_package_sampling_with_temperature_range());
        let reply = run_handle_request(&mut serving, "/v1/completions", body.clone());
        assert!(
            status_line(&reply).starts_with("HTTP/1.1 400"),
            "{body}: {reply}"
        );
        let frame = json_body(&reply);
        assert_eq!(
            frame["error"]["type"], "invalid_request_error",
            "{body}: {reply}"
        );
        assert_eq!(frame["error"]["code"], "invalid_request", "{body}: {reply}");
        assert_eq!(frame["error"]["message"], refusal, "{body}: {reply}");
    }
}
