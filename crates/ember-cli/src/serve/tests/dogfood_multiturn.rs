//! Multi-turn coding-agent dogfood regression suite and P2 output/accounting
//! verification (Refs #2334).
//!
//! Covers:
//! - Earliest native tool marker detection when DSML tool arguments embed
//!   literal `<tool_call>` text (`native_tool_marker` + `text_span_token_end`).
//! - Special-token tool opener bounding in `text_span_token_end`.
//! - Pre-thinking / rejected-`</think>` tool-call token attribution in
//!   `reasoning_tokens` (`#1043`) on the frozen DeepSeek V4.1 recipe tokenizer.
//! - Zero-budget (`max_tokens: 0`) completion requests reporting `prefill 0`
//!   in `[ request ]` records while preserving exact `usage.prompt_tokens`
//!   (`#1044`).
//! - Split multi-byte UTF-8 holdback in Responses streaming (`#1078`).
//! - Deterministic 4-session interleaved multi-turn coding-agent prefix-cache
//!   reuse, shared preamble sharing, monotonic turn-by-turn hit growth, and
//!   exact KV-page conservation.

use super::exact_resume::{admit, declare_resume_graph};
use super::*;
use serde_json::json;

fn checkpoint_tokenizer() -> ember_core::Tokenizer {
    let bytes = std::fs::read(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../fixtures/deepseek-recipe/tokenizer.json.zst"
    ))
    .expect("the frozen recipe tokenizer");
    let json = zstd::stream::decode_all(&bytes[..]).expect("decompress the recipe tokenizer");
    ember_core::Tokenizer::from_json(&json).expect("parse the recipe tokenizer")
}

/// When a DSML tool call embeds literal `"<tool_call>"` inside its arguments,
/// `native_tool_marker` must still return the earlier `<｜DSML｜` offset rather
/// than jumping past the DSML frame to the later `<tool_call>`.
#[test]
fn native_tool_marker_returns_earliest_marker_when_dsml_arguments_embed_tool_call() {
    let dsml_first = "Need edit.\n<｜DSML｜function_calls><｜DSML｜invoke name=\"patch\">\
                      <｜DSML｜parameter name=\"body\">example <tool_call> snippet</｜DSML｜parameter>\
                      </｜DSML｜invoke></｜DSML｜function_calls>";
    assert_eq!(
        crate::serve::native::native_tool_marker(dsml_first),
        dsml_first.find("<｜DSML｜"),
        "DSML opener precedes embedded <tool_call>"
    );

    let qwen_first = "Need edit.\n<tool_call><function=patch><parameter=body>\
                      ref <｜DSML｜ token</parameter></function></tool_call>";
    assert_eq!(
        crate::serve::native::native_tool_marker(qwen_first),
        qwen_first.find("<tool_call>"),
        "<tool_call> opener precedes embedded DSML text"
    );
}

/// `text_span_token_end` must stop at the earliest native tool marker — whether
/// emitted as visible text (e.g. `<｜DSML｜` before an embedded `<tool_call>`)
/// or as a special token — so repeated text inside tool arguments never gets
/// credited as `reasoning_tokens`.
#[test]
fn text_span_token_end_bounds_at_earliest_visible_or_special_tool_marker() {
    let tokenizer = checkpoint_tokenizer();
    let preamble = "inspect repo";
    let full = format!(
        "{preamble}\n<｜DSML｜function_calls><｜DSML｜invoke name=\"write_file\">\
         <｜DSML｜parameter name=\"text\">{preamble} and <tool_call> example</｜DSML｜parameter>\
         </｜DSML｜invoke></｜DSML｜function_calls>"
    );
    let ids = tokenizer.encode(&full).expect("encode DSML sample");
    let pre_only_ids = tokenizer.encode(preamble).expect("encode preamble");
    let end = crate::serve::answer::text_span_token_end(&tokenizer, &ids, preamble)
        .expect("locate pre-tool reasoning span");
    assert_eq!(
        end + 1,
        pre_only_ids.len(),
        "must stop at pre-<｜DSML｜ reasoning, not match repeated text inside DSML arguments"
    );

    // Tokenizer where `<tool_call>` is a special token (skipped by visible decode).
    let special_tok = ember_core::Tokenizer::from_json(
        br#"{
            "model": {
                "type": "WordLevel",
                "vocab": {"plan": 0, " ": 1, "arg": 2},
                "unk_token": "plan"
            },
            "added_tokens": [
                {"id": 3, "content": "<tool_call>", "special": true}
            ]
        }"#,
    )
    .expect("special-tool tokenizer");
    // Tokens: "plan", "<tool_call>" (special!), " ", "plan", " ", "arg"
    let special_ids = [0u32, 3, 1, 0, 1, 2];
    let special_end = crate::serve::answer::text_span_token_end(&special_tok, &special_ids, "plan")
        .expect("locate pre-special-tool span");
    assert_eq!(
        special_end, 0,
        "must bound at special <tool_call> token rather than matching repeated text after it"
    );
}

/// Regression for #1043: when a tool call's arguments embed a literal `</think>`
/// marker (and no real `</think>` preceded the tool frame), `split` rejects
/// `base_close`; `reasoning_tokens` must credit only the genuine pre-tool
/// reasoning tokens (or `0` when thinking is disabled), never the tool call's
/// tokens up to the embedded `</think>`.
#[test]
fn rejected_close_inside_tool_arguments_does_not_credit_tool_tokens_as_reasoning() {
    let tokenizer = checkpoint_tokenizer();
    let preamble = "Check parser file.";
    let dsml_call = "<｜DSML｜function_calls>\n\
                     <｜DSML｜invoke name=\"write_file\">\n\
                     <｜DSML｜parameter name=\"path\" string=\"true\">t.rs</｜DSML｜parameter>\n\
                     <｜DSML｜parameter name=\"content\" string=\"true\">fn f() { /* </think> */ }</｜DSML｜parameter>\n\
                     </｜DSML｜invoke>\n\
                     </｜DSML｜function_calls>";
    let raw = format!("{preamble}\n{dsml_call}");
    let tokens = tokenizer.encode(&raw).expect("encode DSML with </think>");
    let pre_tokens = tokenizer.encode(preamble).expect("encode preamble");

    let tools = json!([{
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write a file",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"}
                },
                "required": ["path", "content"]
            }
        }
    }]);

    // Thinking ON: pre-tool reasoning is credited, tool call tokens are NOT.
    let mut serving = replay_dsv41_serving(&tokens, true);
    serving.tokenizer = std::sync::Arc::new(checkpoint_tokenizer());
    serving.render.enable_thinking = Some(true);
    let (buffered, _, finish, frames) = handle_buffered_and_stream(
        &mut serving,
        "/v1/chat/completions",
        json!({
            "messages": [{"role": "user", "content": "write test file"}],
            "tools": tools,
            "chat_template_kwargs": {"enable_thinking": true, "reasoning_effort": 100},
            "max_tokens": tokens.len() + 8,
            "stream_options": {"include_usage": true}
        }),
    );
    assert_eq!(buffered["choices"][0]["finish_reason"], "tool_calls");
    assert_eq!(finish.as_deref(), Some("tool_calls"));
    let buffered_rt = buffered["usage"]["completion_tokens_details"]["reasoning_tokens"]
        .as_u64()
        .expect("buffered reasoning_tokens");
    assert!(
        buffered_rt <= pre_tokens.len() as u64 + 1,
        "reasoning_tokens ({buffered_rt}) must cover only the {}-token preamble, not the tool call ({} total tokens): {buffered}",
        pre_tokens.len(),
        tokens.len()
    );
    assert!(buffered_rt >= pre_tokens.len() as u64);
    let streamed_rt = frames
        .iter()
        .rev()
        .find_map(|f| f["usage"]["completion_tokens_details"]["reasoning_tokens"].as_u64())
        .expect("streamed reasoning_tokens");
    assert_eq!(streamed_rt, buffered_rt);

    // Thinking OFF: literal `</think>` inside tool arguments must report 0 reasoning_tokens.
    let raw_off = dsml_call.to_string();
    let tokens_off = tokenizer.encode(&raw_off).expect("encode DSML off");
    let mut off_serving = replay_dsv41_serving(&tokens_off, true);
    off_serving.tokenizer = std::sync::Arc::new(checkpoint_tokenizer());
    off_serving.render.enable_thinking = Some(false);
    let (off_buffered, _, off_finish, off_frames) = handle_buffered_and_stream(
        &mut off_serving,
        "/v1/chat/completions",
        json!({
            "messages": [{"role": "user", "content": "write test file"}],
            "tools": tools,
            "chat_template_kwargs": {"enable_thinking": false},
            "max_tokens": tokens_off.len() + 8,
            "stream_options": {"include_usage": true}
        }),
    );
    assert_eq!(off_buffered["choices"][0]["finish_reason"], "tool_calls");
    assert_eq!(off_finish.as_deref(), Some("tool_calls"));
    assert_eq!(
        off_buffered["usage"]["completion_tokens_details"]["reasoning_tokens"], 0,
        "thinking-off tool call with embedded </think> must credit 0 reasoning_tokens: {off_buffered}"
    );
    let off_streamed_rt = off_frames
        .iter()
        .rev()
        .find_map(|f| f["usage"]["completion_tokens_details"]["reasoning_tokens"].as_u64())
        .expect("off streamed reasoning_tokens");
    assert_eq!(off_streamed_rt, 0);
}

/// Regression for #1044: `max_tokens: 0` completion requests run zero GPU
/// prefill work and must record `prefill 0` in `[ request ]` logs on both
/// single-prompt and multi-prompt array paths while preserving `usage.prompt_tokens`.
#[test]
fn zero_budget_completions_report_zero_prefill_tokens_in_request_record() {
    let (_tokenizer, ids) = replay_tokenizer();
    let tokens: Vec<u32> = ["h", "i"]
        .iter()
        .map(|ch| ids[&ch.chars().next().unwrap()])
        .collect();

    // Single-prompt `max_tokens: 0`.
    let mut serving = replay_serving(false, &tokens, false);
    let (server, client) = pair();
    serving
        .handle(
            server.stream,
            "POST".to_string(),
            "/v1/completions".to_string(),
            serde_json::to_vec(&json!({
                "prompt": "hi",
                "max_tokens": 0,
            }))
            .expect("body"),
            String::new(),
            None,
        )
        .expect("single zero-budget completion");
    let reply = read_reply(client);
    let body = response_body(&reply);
    assert_eq!(body["usage"]["prompt_tokens"], 3);
    assert_eq!(body["usage"]["completion_tokens"], 0);
    let line = crate::serve_log::take_last_request_line().expect("single request log line");
    assert!(line.contains("prompt 3 "), "expected prompt 3: {line}");
    assert!(line.contains("prefill 0 "), "expected prefill 0: {line}");

    // Multi-prompt array `max_tokens: 0`.
    let mut serving_multi = replay_serving(false, &tokens, false);
    let (server2, client2) = pair();
    serving_multi
        .handle(
            server2.stream,
            "POST".to_string(),
            "/v1/completions".to_string(),
            serde_json::to_vec(&json!({
                "prompt": ["hi", "ho"],
                "max_tokens": 0,
            }))
            .expect("body"),
            String::new(),
            None,
        )
        .expect("multi zero-budget completion");
    let reply2 = read_reply(client2);
    let body2 = response_body(&reply2);
    assert_eq!(body2["usage"]["prompt_tokens"], 6);
    assert_eq!(body2["usage"]["completion_tokens"], 0);
    let line2 = crate::serve_log::take_last_request_line().expect("multi request log line");
    assert!(line2.contains("prompt 6 "), "expected prompt 6: {line2}");
    assert!(line2.contains("prefill 0 "), "expected prefill 0: {line2}");
}

/// Regression for split multi-byte UTF-8 across token boundaries in Responses
/// streaming: an incomplete leading UTF-8 prefix is withheld until the
/// continuation token arrives, then emitted intact with zero replacement chars.
#[test]
fn responses_stream_holds_back_split_multibyte_utf8_until_completed() {
    // 2-byte UTF-8 `é` = 0xC3 0xA9 (both in ByteLevel's Latin-1 identity range
    // 0xA1..=0xFF) split across two consecutive tokens.
    let tok = ember_core::Tokenizer::from_json(
        br#"{
            "decoder": {"type": "ByteLevel"},
            "model": {
                "type": "WordLevel",
                "vocab": {"ok": 0, "\u00c3": 1, "\u00a9": 2},
                "unk_token": "ok"
            },
            "added_tokens": []
        }"#,
    )
    .expect("byte-level tokenizer");
    let mut sent = 0usize;
    let partial = crate::serve::responses::responses_stream_delta(
        &tok,
        &[0, 1],
        &[],
        false,
        false,
        &mut sent,
    )
    .expect("partial delta");
    assert_eq!(
        partial, "ok",
        "incomplete UTF-8 lead byte must be withheld until continuation arrives"
    );
    let completed = crate::serve::responses::responses_stream_delta(
        &tok,
        &[0, 1, 2],
        &[],
        false,
        false,
        &mut sent,
    )
    .expect("completed delta");
    assert_eq!(
        completed, "é",
        "completed multi-byte character emits intact once continuation token arrives"
    );
    let final_delta = crate::serve::responses::responses_stream_delta(
        &tok,
        &[0, 1, 2],
        &[],
        false,
        true,
        &mut sent,
    )
    .expect("final delta");
    assert_eq!(final_delta, "");
}

/// Deterministic 4-session interleaved multi-turn coding-agent dogfood suite:
/// simulates 4 concurrent coding-agent conversations sharing a 1,280-token
/// system preamble and advancing 4 turns each (16 turns total) through the
/// production `--session-cache --exact-resume --exact-continue` cache & pool.
/// Verifies shared-preamble reuse across sessions, monotonic turn-by-turn
/// exact-continue hits within every session, and zero KV-page leaks.
#[test]
fn multiturn_coding_agent_four_sessions_interleaved_prefix_cache_accounting() {
    const PAGE: usize = 128;
    const BUDGET: u32 = 16;
    const SHARED_PREAMBLE: usize = PAGE * 10; // 1,280 tokens

    let mut serving = continuation_hit_serving(PAGE, 48);
    serving.mtp = false;
    declare_restore_graph(&mut serving);
    declare_resume_graph(&mut serving);
    serving
        .contracts
        .model
        .graphs
        .push(ember_core::GraphContract {
            pending_token: None,
            name: "snapshot1".to_string(),
            kind: crate::contract_stage::kind::SNAPSHOT,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            inputs: Vec::new(),
        });
    serving.max_tokens = 32_768;
    serving
        .prefix_boot
        .as_mut()
        .expect("prefix boot")
        .capacity_pages = Some(512);
    serving.exact_resume = true;
    serving.exact_continue = true;

    let baseline_free = serving.kv_pool.as_ref().expect("pool").free_pages();
    let shared: Vec<u32> = (1_000..1_000 + SHARED_PREAMBLE as u32).collect();

    // Build 4 distinct coding-agent sessions with 4 growing turns each.
    let mut sessions: Vec<Vec<Vec<u32>>> = Vec::new();
    for s in 0..4u32 {
        let mut history = shared.clone();
        // Distinct per-session repository/task context (~700..900 tokens, unaligned).
        let task_len = 713 + (s as usize) * 53;
        let base = 20_000 + s * 10_000;
        history.extend(base..base + task_len as u32);
        let mut turns = vec![history.clone()];
        for t in 1..4u32 {
            let delta_len = 211 + (t as usize) * 37;
            let t_base = base + t * 2_000;
            history.extend(t_base..t_base + delta_len as u32);
            turns.push(history.clone());
        }
        sessions.push(turns);
    }

    let mut total_prompt_tokens = 0usize;
    let mut total_cached_tokens = 0usize;

    // Interleave turns round-robin: all 4 sessions' Turn 0, then Turn 1, Turn 2, Turn 3.
    for turn_idx in 0..4 {
        for (sess_idx, turns) in sessions.iter().enumerate() {
            let ids = &turns[turn_idx];
            total_prompt_tokens += ids.len();
            let admission = admit(&mut serving, ids);
            let prefix_len = admission.resume.prefix_len;
            total_cached_tokens += prefix_len;

            if turn_idx == 0 {
                if sess_idx == 0 {
                    assert_eq!(prefix_len, 0, "cold pioneer session starts at 0");
                } else {
                    assert_eq!(
                        prefix_len, SHARED_PREAMBLE,
                        "session {sess_idx} Turn 0 must restore the shared {SHARED_PREAMBLE}-token preamble"
                    );
                }
            } else if sess_idx == 0 && turn_idx == 1 {
                // Session 0 Turn 0 published the shared preamble (#1032), so Turn 1 restores it.
                assert_eq!(prefix_len, SHARED_PREAMBLE);
            } else {
                // Every subsequent turn restores 100% of its own previous turn's prompt.
                assert_eq!(
                    prefix_len,
                    turns[turn_idx - 1].len(),
                    "session {sess_idx} Turn {turn_idx} must exact-restore previous turn"
                );
            }

            let is_shared_first = turn_idx == 0;
            let session_boundary = if is_shared_first {
                SHARED_PREAMBLE
            } else {
                synthetic_span(ids.len(), PAGE)
            };
            let cold_shared =
                serving.is_cold_shared_head(is_shared_first, session_boundary, prefix_len);
            let exact_end_ok =
                serving.keeps_exact_end(true, is_shared_first, session_boundary, prefix_len);
            let store = serving.mtp_store_boundary(
                ids.len(),
                session_boundary,
                prefix_len,
                serving.prefix_exact_for_budget(exact_end_ok, BUDGET, cold_shared),
            );
            let total_pages = crate::serve::kv_boot::page_count_for(PAGE, ids.len(), BUDGET);
            if prefix_len == 0 {
                let mut req_lease = serving
                    .kv_pool
                    .as_ref()
                    .expect("pool")
                    .lease(total_pages)
                    .expect("fresh lease");
                let page_ids: Vec<i32> = req_lease.pages().iter().map(|id| *id as i32).collect();
                let stored = serving.prefix_store(
                    ids,
                    store,
                    session_boundary,
                    false,
                    admission.resume.snapshot_slot,
                    0,
                    &page_ids,
                    Some(&mut req_lease),
                    total_pages,
                    StateArm::Dense,
                    &[],
                    false,
                );
                assert!(stored, "pioneer store at {store}");
                serving.prefix_finish_miss(admission.ticket, true, admission.resume.snapshot_slot);
                drop(req_lease);
            } else {
                let mut lane_pages = serving
                    .cached
                    .iter()
                    .find(|e| e.slot == admission.resume.prefix_slot)
                    .expect("restored entry")
                    .pages
                    .clone();
                let mut suffix = serving
                    .kv_pool
                    .as_ref()
                    .expect("pool")
                    .lease(total_pages - prefix_len / PAGE)
                    .expect("suffix lease");
                lane_pages.extend(suffix.pages().iter().map(|p| *p as i32));
                let extended = serving.prefix_finish_hit_session(
                    admission.ticket,
                    prefix_len,
                    admission.resume.prefix_slot,
                    admission.resume.snapshot_slot,
                    ids,
                    store,
                    session_boundary,
                    &lane_pages,
                    Some(&mut suffix),
                    false,
                    false,
                    StateArm::Dense,
                );
                assert!(
                    extended,
                    "session {sess_idx} Turn {turn_idx} extension at {store}"
                );
                drop(suffix);
            }
        }
    }

    // Aggregate multi-turn coding-agent hit rate must clear 70% across the 16-turn trace.
    let hit_ratio = total_cached_tokens as f64 / total_prompt_tokens as f64;
    assert!(
        hit_ratio > 0.70,
        "4-session coding-agent hit ratio too low: {hit_ratio:.3} ({total_cached_tokens}/{total_prompt_tokens})"
    );

    // Dropping the cache must return every single pooled KV page with zero leaks.
    serving.cached.clear();
    assert_eq!(
        serving.kv_pool.as_ref().expect("pool").free_pages(),
        baseline_free,
        "all leased KV pages must return cleanly"
    );
}
