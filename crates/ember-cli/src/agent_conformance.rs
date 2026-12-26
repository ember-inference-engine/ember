//! Full request/response conformance for the shapes a coding agent sends to
//! `POST /v1/chat/completions`.
//!
//! These tests drive the production HTTP handler (`Serving::handle_request`),
//! the production contract ingress, the recipe renderer, `chat_reply` and the
//! SSE writers. Only the CUDA ladder is replaced by a deterministic token
//! script, exactly like the existing CPU replay lane in `serve::tests`. The
//! DSML cases use the frozen recipe tokenizer and encoder asset, so a prompt
//! that renders there is the prompt the production recipe renders.

use std::sync::Arc;

use serde_json::{json, Value};

use super::tests::{
    handle_buffered_and_stream, native_qwen_frontend, replay_serving, replay_tokenizer,
    response_body, run_handle_request, sse_finish, sse_frames,
};
use super::*;
#[path = "agent_conformance/chat.rs"]
mod chat;
#[path = "agent_conformance/recipe.rs"]
mod recipe;
#[path = "agent_conformance/repro.rs"]
mod repro;
#[path = "agent_conformance/trace.rs"]
mod trace;
use recipe::omp_cache_serving;
pub(crate) use repro::ReproRow;
pub(crate) use repro::{repro_c1_pass, repro_c4_pass};
pub(crate) use repro::{trace_serving_at_dsv41, trace_serving_mtp};

fn fixture_bytes(name: &str) -> Vec<u8> {
    let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/deepseek-recipe")
        .join(name);
    let bytes =
        std::fs::read(&path).unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
    if name.ends_with(".zst") {
        zstd::stream::decode_all(&bytes[..])
            .unwrap_or_else(|error| panic!("decompress {}: {error}", path.display()))
    } else {
        bytes
    }
}

fn recipe_tokenizer() -> ember_core::Tokenizer {
    ember_core::Tokenizer::from_json(&fixture_bytes("tokenizer.json.zst"))
        .expect("the frozen recipe tokenizer")
}

fn dsml_frontend() -> crate::chat_frontend::ChatFrontend {
    let encoder = include_str!("../../../fixtures/deepseek-encoder/deepseek_encoder.json");
    let front = crate::chat_frontend::ChatFrontend::select(
        None,
        "<｜Assistant｜>",
        Some(encoder.as_bytes()),
    );
    assert!(
        front.is_dsml(),
        "the DSML asset must select the recipe encoder"
    );
    assert!(front.refusal().is_none(), "DSML frontend refused");
    front
}

/// Install the real recipe frontend on a CPU serving fixture without changing
/// its device or scripted publisher. Recorded agent turns have two system rows.
pub(super) fn install_recipe_frontend(serving: &mut Serving) {
    let chat = dsml_frontend();
    serving.render.style = chat.style;
    serving.render.enable_thinking = Some(true);
    serving.chat = chat;
    // The replay contract carries Gemma 4's `<|image|>` marker id; the DSML
    // frontend has no image lane, and a recipe token can share that number.
    serving.contracts.model.frontend.image_token = None;
    serving.tokenizer = Arc::new(recipe_tokenizer());
}

/// A production `Serving` whose chat frontend and tokenizer are the DeepSeek
/// recipe's. The scripted token list is the model output the fake backend
/// publishes, one token per publication.
fn dsml_serving(output: &str, stopped: bool) -> Serving {
    let mut serving = replay_serving(false, &[], stopped);
    install_recipe_frontend(&mut serving);
    let tokenizer = &serving.tokenizer;
    let tokens = tokenizer.encode(output).expect("scripted output encodes");
    assert_eq!(
        tokenizer.decode(&tokens).expect("scripted output decodes"),
        output,
        "the scripted token stream round-trips"
    );
    serving.scripted = Some(ScriptedRun {
        tokens,
        stopped,
        seen_images: 0,
        seen_audio_tokens: 0,
        prefill_graphs: Vec::new(),
        stage_prefill: false,
        cache_boundary: 0,
        prefill_rows: Vec::new(),
        prefill_publications: Vec::new(),
        prefill_errors: Vec::new(),
        prefill_row_reads: Default::default(),
    });
    serving
}

/// The two leading system turns a real `omp` request carries: the base coding
/// prompt and the environment/project reminder.
fn system_turns() -> Value {
    json!([
        {"role": "system", "content": "You are a coding assistant. Use the tools."},
        {"role": "system", "content": "<project-context>workspace: /tmp/demo</project-context>"}
    ])
}

fn tool_declarations() -> Value {
    json!([
        {
            "type": "function",
            "function": {
                "name": "bash",
                "description": "Run a shell command.",
                "strict": true,
                "parameters": {
                    "type": "object",
                    "properties": {"command": {"type": "string"}},
                    "required": ["command"],
                    "additionalProperties": false
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "read",
                "description": "Read a file.",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                    "additionalProperties": false
                }
            }
        }
    ])
}

fn messages_with(rest: Value) -> Value {
    let mut messages = system_turns().as_array().expect("system array").clone();
    messages.extend(
        rest.as_array()
            .unwrap_or_else(|| panic!("messages_with expects an array: {rest}"))
            .clone(),
    );
    Value::Array(messages)
}

fn one_call(command: &str) -> String {
    format!(
        "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"bash\">\n\
         <｜DSML｜ parameter name=\"command\" string=\"true\">{command}</｜DSML｜ parameter>\n\
         </｜DSML｜ invoke>\n</｜DSML｜ calls>"
    )
}

fn two_calls() -> String {
    format!("{}\n{}", one_call("echo first"), one_call("echo second"))
}

fn tool_calls_of(body: &Value) -> &Vec<Value> {
    body["choices"][0]["message"]["tool_calls"]
        .as_array()
        .unwrap_or_else(|| panic!("tool_calls in {body}"))
}

/// Reconstruct the `tool_calls` array an SSE client builds from the deltas.
fn streamed_tool_calls(frames: &[Value]) -> Vec<Value> {
    let mut calls: Vec<Value> = Vec::new();
    for frame in frames {
        let Some(deltas) = frame["choices"][0]["delta"]["tool_calls"].as_array() else {
            continue;
        };
        for delta in deltas {
            let index = delta["index"].as_u64().expect("tool index") as usize;
            while calls.len() <= index {
                calls.push(json!({"function": {"arguments": ""}}));
            }
            let call = &mut calls[index];
            for key in ["id", "type"] {
                if let Some(value) = delta.get(key) {
                    call[key] = value.clone();
                }
            }
            if let Some(name) = delta["function"]["name"].as_str() {
                call["function"]["name"] = json!(name);
            }
            if let Some(piece) = delta["function"]["arguments"].as_str() {
                let previous = call["function"]["arguments"].as_str().unwrap_or("");
                call["function"]["arguments"] = json!(format!("{previous}{piece}"));
            }
        }
    }
    calls
}

fn assert_usage(body: &Value) {
    let usage = &body["usage"];
    let prompt = usage["prompt_tokens"].as_u64().expect("prompt_tokens");
    let completion = usage["completion_tokens"]
        .as_u64()
        .expect("completion_tokens");
    assert_eq!(
        usage["total_tokens"].as_u64(),
        Some(prompt + completion),
        "total is prompt + completion: {usage}"
    );
    assert!(prompt > 0, "the rendered prompt has tokens: {usage}");
    assert!(
        usage["prompt_tokens_details"]["cached_tokens"].is_u64(),
        "cached-token detail is present: {usage}"
    );
    assert!(
        usage["completion_tokens_details"]["reasoning_tokens"].is_u64(),
        "reasoning-token detail is present: {usage}"
    );
    assert!(
        usage["completion_tokens_details"]["reasoning_tokens"]
            .as_u64()
            .unwrap()
            <= completion,
        "reasoning is a subset of output: {usage}"
    );
}

fn assert_error_naming(reply: &str, needle: &str) {
    let (status, body) = reply
        .split_once("\r\n\r\n")
        .unwrap_or_else(|| panic!("no body: {reply}"));
    assert!(
        status.starts_with("HTTP/1.1 400"),
        "expected 400 for {needle}: {status} {body}"
    );
    let error: Value = serde_json::from_str(body).expect("a JSON error body");
    let message = error["error"]["message"].as_str().unwrap_or("");
    assert!(
        message.contains(needle),
        "the error must name {needle:?}: {message}"
    );
}

// ---------------------------------------------------------------------------
// The recorded agent traces on the checkpoint chain.
//
// Each trace is one real omp session; a later turn's message list is the earlier
// list plus the assistant message and the tool result, so the first prompts are
// a prefix chain and a conversation's first checkpoint is its immutable head.
// The warm pass below replays every turn in order (storing a checkpoint at each
// prompt's page boundary); the measured pass replays the same turns and must
// restore the checkpoint the warm pass left for that turn — including turn 1,
// which pre-change lost its entry to the latest turn's store.
// ---------------------------------------------------------------------------

/// The eight committed traces, in `index.json` order.
pub(crate) const TRACE_IDS: [&str; 8] = [
    "omp-01-long-tool",
    "omp-02-parallel-calls",
    "omp-03-short-calls",
    "omp-04-mid-context",
    "omp-05-session-head",
    "omp-06-session-head2",
    "omp-07-startup-tools",
    "omp-08-two-calls",
];

/// `max_tokens` passed to the admission: the recorded answers are bounded by
/// this, and the key's span is the prompt boundary, so a generous value does
/// not change a hit.
pub(crate) const TRACE_BUDGET: u32 = 4096;

/// One trace's per-turn request bodies, merged exactly as `replay.py` does.
pub(crate) fn trace_bodies(id: &str) -> Vec<serde_json::Value> {
    let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tools/agent-replay/traces")
        .join(format!("{id}.json.gz"));
    let file = std::fs::File::open(&path)
        .unwrap_or_else(|error| panic!("open {}: {error}", path.display()));
    let trace: serde_json::Value = serde_json::from_reader(flate2::read::GzDecoder::new(file))
        .unwrap_or_else(|error| panic!("parse {}: {error}", path.display()));
    let shared = trace["request"]
        .as_object()
        .unwrap_or_else(|| panic!("{id}: request"))
        .clone();
    trace["turns"]
        .as_array()
        .unwrap_or_else(|| panic!("{id}: turns"))
        .iter()
        .map(|turn| {
            let mut body = serde_json::Map::new();
            body.insert("model".to_string(), json!("deepseek-flash"));
            body.insert("messages".to_string(), turn["messages"].clone());
            body.insert("max_tokens".to_string(), turn["max_tokens"].clone());
            body.insert("stream".to_string(), json!(false));
            for (key, value) in &shared {
                body.insert(key.clone(), value.clone());
            }
            serde_json::Value::Object(body)
        })
        .collect()
}

/// The trace pool `build_traces.py --check` asks the request parser to admit.
///
/// The default is the committed pool; the check sets the environment variable
/// to a branch or worktree under test.  The test runs the production
/// `chat_input` gate with the DSV41 fixture frontend and no device: every body
/// `replay.py` would put on the wire is parsed here, so a trace whose request
/// the server would reject cannot be committed or merged into the pool.
fn trace_contract_dir() -> std::path::PathBuf {
    std::env::var_os("EMBER_TRACE_CONTRACT_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../tools/agent-replay/traces")
        })
}

/// One trace file's parsed JSON.
fn read_trace_value(path: &std::path::Path) -> Value {
    let file = std::fs::File::open(path)
        .unwrap_or_else(|error| panic!("open {}: {error}", path.display()));
    serde_json::from_reader(flate2::read::GzDecoder::new(file))
        .unwrap_or_else(|error| panic!("parse {}: {error}", path.display()))
}

#[test]
fn recorded_trace_request_bodies_pass_the_request_parser() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    let root = trace_contract_dir();
    let index_path = root.join("index.json");
    let index: Value = serde_json::from_str(
        &std::fs::read_to_string(&index_path)
            .unwrap_or_else(|error| panic!("read {}: {error}", index_path.display())),
    )
    .unwrap_or_else(|error| panic!("parse {}: {error}", index_path.display()));
    let entries = index["traces"]
        .as_array()
        .unwrap_or_else(|| panic!("{}: traces must be an array", index_path.display()));
    let jobs: Vec<(String, String)> = entries
        .iter()
        .map(|entry| {
            let id = entry["id"]
                .as_str()
                .unwrap_or_else(|| panic!("{}: an index entry has no id", index_path.display()))
                .to_owned();
            let file = entry["file"]
                .as_str()
                .unwrap_or_else(|| panic!("{id}: an index entry has no file"))
                .to_owned();
            (id, file)
        })
        .collect();

    let mut serving = omp_cache_serving(128);
    // The replay runner boots with `--allow-ignore-eos`; the body carries the
    // same benchmark control.
    serving.allow_ignore_eos = true;
    let tokenizer = Arc::clone(&serving.tokenizer);

    let eval_trace = |prep: &dp_ep_prep::BatchPrepEnv,
                      idx: usize,
                      id: &str,
                      file: &str|
     -> (usize, usize, Vec<String>) {
        let trace = read_trace_value(&root.join(file));
        let shared = trace["request"]
            .as_object()
            .unwrap_or_else(|| panic!("{id}: request must be an object"))
            .clone();
        let turns = trace["turns"]
            .as_array()
            .unwrap_or_else(|| panic!("{id}: turns must be an array"));
        let mut trace_rejects = Vec::new();
        for (turn_index, turn) in turns.iter().enumerate() {
            let mut body = serde_json::Map::new();
            body.insert("model".to_string(), json!("trace-contract"));
            body.insert("messages".to_string(), turn["messages"].clone());
            body.insert("stream".to_string(), json!(true));
            body.insert("stream_options".to_string(), json!({"include_usage": true}));
            body.insert("max_tokens".to_string(), turn["max_tokens"].clone());
            body.insert("ignore_eos".to_string(), json!(true));
            for (key, value) in &shared {
                body.insert(key.clone(), value.clone());
            }
            if let Err(error) = chat_input_with(
                prep,
                tokenizer.as_ref(),
                &Value::Object(body),
                "/v1/chat/completions",
            ) {
                trace_rejects.push(format!("{id} turn {turn_index}: {error:#}"));
            }
        }
        (idx, turns.len(), trace_rejects)
    };

    let workers = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1)
        .clamp(1, 8)
        .min(jobs.len().max(1));
    // Give each worker its own prefix/token caches (while sharing the frozen
    // `Arc<Tokenizer>`) so concurrent multi-turn traces never evict each
    // other's in-flight conversation prefix or contend on one mutex.
    let worker_preps: Vec<dp_ep_prep::BatchPrepEnv> = (0..workers)
        .map(|_| {
            serving.prompt_tokens = Arc::new(std::sync::Mutex::new(
                crate::prompt_token_cache::PromptTokenCache::new(),
            ));
            serving.raw_body_cache = Arc::new(raw_body_cache::RawChatPrefixCache::new());
            serving.batch_prep_env(Arc::new(AtomicBool::new(false)))
        })
        .collect();
    let mut results: Vec<(usize, usize, Vec<String>)> = if workers <= 1 {
        let prep = &worker_preps[0];
        jobs.iter()
            .enumerate()
            .map(|(idx, (id, file))| eval_trace(prep, idx, id, file))
            .collect()
    } else {
        let next = AtomicUsize::new(0);
        let jobs_ref = &jobs;
        let eval_ref = &eval_trace;
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(workers);
            for (worker, prep) in worker_preps.iter().enumerate() {
                let next_ref = &next;
                handles.push(
                    std::thread::Builder::new()
                        .name(format!("trace-contract-{worker}"))
                        .stack_size(16 * 1024 * 1024)
                        .spawn_scoped(scope, move || {
                            let mut local = Vec::new();
                            loop {
                                let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                                if idx >= jobs_ref.len() {
                                    break;
                                }
                                let (ref id, ref file) = jobs_ref[idx];
                                local.push(eval_ref(prep, idx, id, file));
                            }
                            local
                        })
                        .expect("spawn trace-contract worker thread"),
                );
            }
            let mut merged = Vec::with_capacity(jobs.len());
            for handle in handles {
                merged.extend(handle.join().expect("trace-contract worker panicked"));
            }
            merged
        })
    };
    results.sort_unstable_by_key(|(idx, _, _)| *idx);

    let trace_count = results.len();
    let mut turn_count = 0usize;
    let mut rejects = Vec::new();
    for (_, turns_len, trace_rejects) in results {
        turn_count += turns_len;
        rejects.extend(trace_rejects);
    }
    for reject in &rejects {
        println!("TRACE-REJECT {reject}");
    }
    println!(
        "TRACE-CONTRACT traces={trace_count} turns={turn_count} rejects={}",
        rejects.len()
    );
    assert!(
        rejects.is_empty(),
        "the request parser rejects {} recorded turn(s):\n{}",
        rejects.len(),
        rejects.join("\n")
    );
}

/// One turn's rendered prompt and the page boundary the session ladder stores.
#[derive(Clone)]
pub(crate) struct TracePrompt {
    pub(crate) ids: Vec<u32>,
    pub(crate) boundary: usize,
}

pub(crate) fn trace_prompts(serving: &Serving, id: &str) -> Vec<TracePrompt> {
    trace_bodies(id)
        .iter()
        .map(|body| {
            let input = chat_input(
                serving,
                serving.tokenizer.as_ref(),
                body,
                "/v1/chat/completions",
            )
            .unwrap_or_else(|error| panic!("{id}: the recorded turn admits: {error:#}"));
            TracePrompt {
                ids: Arc::unwrap_or_clone(input.ids),
                boundary: input.session_boundary,
            }
        })
        .collect()
}

/// The serving fixture the trace replay needs: the DSV41 recipe frontend and
/// tokenizer, a session-cache ring with pages for the 70k-token trace, and a
/// page pool whose leases stand in for the device.
fn trace_serving(page: usize) -> (Serving, PagePool) {
    let mut serving = omp_cache_serving(page);
    serving.max_tokens = 262_144;
    serving.max_batch = 1;
    serving.slot_lo = 1;
    serving.slot_hi = 64;
    serving.next_slot = 1;
    serving.snapshot_row_lo = 1;
    serving.snapshot_pages = Vec::new();
    serving.backed = Some(super::BackedPages {
        pages: 16_384,
        page_bytes: 65_536,
    });
    serving
        .prefix_boot
        .as_mut()
        .expect("trace boot")
        .capacity_pages = Some(16_384);
    let pool = PagePool::new(16_384);
    serving.kv_pool = Some(pool.clone());
    (serving, pool)
}

/// Replay one turn: admit, then either store a first checkpoint (a miss) or
/// close the hit's chain child. Returns the span the admission restored.
fn replay_trace_turn(serving: &mut Serving, pool: &PagePool, prompt: &TracePrompt) -> usize {
    let page = serving.page_tokens.max(1);
    let total = page_count_for(page, prompt.ids.len(), TRACE_BUDGET);
    let admission = serving
        .prefix_admit(
            PrefixRoute::ChatCompletions,
            &[],
            0,
            &prompt.ids,
            TRACE_BUDGET,
            false,
            true,
            &[],
            false,
            PrefixOwnership::Single,
            0,
            true,
        )
        .unwrap_or_else(|PrefixNoRow| panic!("the trace turn is admitted"));
    let restored = admission.resume.prefix_len;
    if restored == 0 {
        let mut lease = pool.lease(total).expect("the prompt window");
        let pages: Vec<i32> = lease.pages().iter().map(|id| *id as i32).collect();
        let stored = serving.prefix_store(
            &prompt.ids,
            prompt.boundary,
            prompt.boundary,
            true,
            admission.resume.snapshot_slot,
            admission.resume.page_base,
            &pages,
            Some(&mut lease),
            total,
            StateArm::Dense,
            &[],
            false,
        );
        serving.prefix_finish_miss(admission.ticket, stored, admission.resume.snapshot_slot);
        assert!(stored, "the first turn stores its head checkpoint");
        return prompt.boundary;
    } else {
        let restored_pages = restored / page;
        assert!(total >= restored_pages);
        let mut lease = pool
            .lease(total - restored_pages)
            .expect("the turn's suffix pages");
        let source = serving
            .cached
            .iter()
            .find(|entry| entry.slot == admission.resume.prefix_slot)
            .expect("the admitted hit's source is resident")
            .pages
            .clone();
        let mut lane_pages = source;
        lane_pages.extend(lease.pages().iter().map(|id| *id as i32));
        serving.prefix_finish_hit_session(
            admission.ticket,
            restored,
            admission.resume.prefix_slot,
            admission.resume.snapshot_slot,
            &prompt.ids,
            prompt.boundary,
            prompt.boundary,
            &lane_pages,
            Some(&mut lease),
            true,
            false,
            StateArm::Dense,
        );
        // The turn's checkpoint is the later of the restored span and the new
        // prompt boundary; a boundary that does not cross a page keeps the
        // previous hit.
        if prompt.boundary > restored {
            return prompt.boundary;
        }
    }
    restored
}
