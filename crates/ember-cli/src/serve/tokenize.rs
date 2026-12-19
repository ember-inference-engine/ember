//! Non-blocking `POST /tokenize` (alias `/v1/tokenize`) and `POST /detokenize`
//! (alias `/v1/detokenize`) handlers backed by an immutable boot-time snapshot.
//!
//! Tokenization depends strictly on immutable boot artifacts (`Tokenizer`,
//! `ChatFrontend`, `RenderOptions`, `FrontendSettings`, and declared
//! `max_model_len` / vocabulary bounds). Keeping the context immutable lets the
//! poll front offload tokenization onto a bounded background worker pool so
//! client token-budgeting calls never stall the `poll(2)` accept loop and never
//! queue behind an active DP-EP or TP generation epoch (`Refs #2334`).

use std::sync::Arc;

use ember_core::chat::RenderOptions;
use ember_core::{FrontendSettings, Tokenizer};

use crate::chat_frontend::ChatFrontend;

/// Immutable boot-time tokenization context shared between the poll front's
/// background tokenize workers and the dispatch fallback handler.
#[derive(Clone)]
pub(crate) struct TokenizeContext {
    pub(crate) tokenizer: Arc<Tokenizer>,
    pub(crate) chat: ChatFrontend,
    pub(crate) render: RenderOptions,
    pub(crate) frontend: FrontendSettings,
    pub(crate) max_model_len: u64,
    pub(crate) vocab_size: u64,
}

impl TokenizeContext {
    /// Snapshot the booted rank's immutable tokenizer, chat frontend, and
    /// declared context/vocabulary bounds before the listener accepts traffic.
    pub(crate) fn from_serving(serving: &super::Serving) -> Self {
        Self {
            tokenizer: Arc::clone(&serving.tokenizer),
            chat: serving.chat.clone(),
            render: serving.render.clone(),
            frontend: serving.contracts.frontend.clone(),
            max_model_len: serving.context_limit_tokens(),
            vocab_size: serving.contracts.model.vocabulary,
        }
    }
}

/// Format an OpenAI-envelope 400 error JSON string matching the rest of Ember's
/// `/v1/*` surface.
fn bad_request(message: &str) -> (u16, String) {
    (
        400,
        super::openai_error(message, "invalid_request_error", "invalid_request"),
    )
}

fn parse_optional_bool(
    obj: &serde_json::Map<String, serde_json::Value>,
    key: &str,
    default: bool,
) -> Result<bool, (u16, String)> {
    match obj.get(key) {
        None | Some(serde_json::Value::Null) => Ok(default),
        Some(serde_json::Value::Bool(value)) => Ok(*value),
        Some(_) => Err(bad_request(&format!("{key} must be a boolean"))),
    }
}

fn token_string(tokenizer: &Tokenizer, id: u32) -> String {
    if let Some(tok) = tokenizer.token(id) {
        return tok.to_owned();
    }
    if let Some(bytes) = tokenizer.token_bytes_slice(id) {
        return String::from_utf8_lossy(bytes).into_owned();
    }
    String::new()
}

/// Handle `POST /tokenize` (or `/v1/tokenize`) on an already-decompressed JSON
/// body. Pure CPU work; never touches device state or admission slots.
///
/// Supports both:
/// - **Prompt mode:** `{"prompt": "...", "add_special_tokens": true, "return_token_strs": false}`
/// - **Messages mode:** `{"messages": [...], "tools": [...], "add_generation_prompt": true,
///   "continue_final_message": false, "chat_template_kwargs": {...}, "return_token_strs": false}`
pub(crate) fn handle_tokenize_body(ctx: &TokenizeContext, raw_body: &[u8]) -> (u16, String) {
    let req: serde_json::Value = match serde_json::from_slice(raw_body) {
        Ok(value) => value,
        Err(error) => return bad_request(&format!("invalid JSON request: {error}")),
    };
    let Some(obj) = req.as_object() else {
        return bad_request("request body must be a JSON object");
    };
    if let Some(model) = obj.get("model") {
        if !model.is_null() && !model.is_string() {
            return bad_request("model must be a string");
        }
    }
    let add_special_tokens = match parse_optional_bool(obj, "add_special_tokens", true) {
        Ok(value) => value,
        Err(err) => return err,
    };
    let return_token_strs = match parse_optional_bool(obj, "return_token_strs", false) {
        Ok(value) => value,
        Err(err) => return err,
    };

    let prompt_val = obj.get("prompt").filter(|v| !v.is_null());
    let messages_val = obj.get("messages").filter(|v| !v.is_null());

    let tokens = match (prompt_val, messages_val) {
        (Some(_), Some(_)) => {
            return bad_request("cannot specify both 'prompt' and 'messages'");
        }
        (None, None) => {
            return bad_request("either 'prompt' or 'messages' is required");
        }
        (Some(prompt_v), None) => {
            let Some(prompt) = prompt_v.as_str() else {
                return bad_request("prompt must be a string");
            };
            match tokenize_prompt(ctx, prompt, add_special_tokens) {
                Ok(ids) => ids,
                Err(error) => return bad_request(&error.to_string()),
            }
        }
        (None, Some(messages_v)) => {
            let Some(arr) = messages_v.as_array() else {
                return bad_request("messages must be an array");
            };
            if arr.is_empty() {
                return bad_request("messages must be a non-empty array");
            }
            let explicit_add_gen = match obj.get("add_generation_prompt") {
                None | Some(serde_json::Value::Null) => None,
                Some(serde_json::Value::Bool(value)) => Some(*value),
                Some(_) => return bad_request("add_generation_prompt must be a boolean"),
            };
            let continue_final = match parse_optional_bool(obj, "continue_final_message", false) {
                Ok(value) => value,
                Err(err) => return err,
            };
            if continue_final && explicit_add_gen == Some(true) {
                return bad_request(
                    "cannot set both 'add_generation_prompt=true' and 'continue_final_message=true'",
                );
            }
            let add_generation_prompt = explicit_add_gen.unwrap_or(!continue_final);
            match tokenize_messages(ctx, &req, obj, add_generation_prompt, continue_final) {
                Ok(ids) => ids,
                Err(error) => return bad_request(&error.to_string()),
            }
        }
    };

    let count = tokens.len();
    let body = if return_token_strs {
        let token_strs: Vec<String> = tokens
            .iter()
            .map(|&id| token_string(&ctx.tokenizer, id))
            .collect();
        serde_json::json!({
            "count": count,
            "max_model_len": ctx.max_model_len,
            "tokens": tokens,
            "token_strs": token_strs,
        })
    } else {
        serde_json::json!({
            "count": count,
            "max_model_len": ctx.max_model_len,
            "tokens": tokens,
        })
    };
    (200, body.to_string())
}

fn tokenize_prompt(
    ctx: &TokenizeContext,
    prompt: &str,
    add_special_tokens: bool,
) -> anyhow::Result<Vec<u32>> {
    if !add_special_tokens {
        return Ok(ctx.tokenizer.encode_prompt(prompt, &[])?);
    }
    super::literal_completion_prompt(&ctx.tokenizer, &ctx.frontend, prompt)
}

fn tokenize_messages(
    ctx: &TokenizeContext,
    req: &serde_json::Value,
    obj: &serde_json::Map<String, serde_json::Value>,
    add_generation_prompt: bool,
    continue_final_message: bool,
) -> anyhow::Result<Vec<u32>> {
    if let Some(kwargs) = obj.get("chat_template_kwargs") {
        if !kwargs.is_null() && !kwargs.is_object() {
            anyhow::bail!("chat_template_kwargs must be an object");
        }
    }
    if let Some(rf) = obj.get("response_format") {
        if !rf.is_null() && !rf.is_object() {
            anyhow::bail!("response_format must be an object");
        }
    }

    let tool_plan = crate::grammar_serve::tool_plan(req).map_err(anyhow::Error::new)?;
    let constraining_plan = tool_plan.as_ref().filter(|plan| plan.constraining());
    let native_format = constraining_plan.and_then(|_| ctx.chat.native_format());
    let native_plan = constraining_plan.filter(|_| native_format.is_some());
    let legacy_tool = constraining_plan.filter(|_| native_format.is_none());

    let dsml = ctx.chat.is_dsml();
    let mut opts = ctx.render.clone();
    opts.add_generation_prompt = add_generation_prompt;
    if let Some(rf) = obj.get("response_format").filter(|v| v.is_object()) {
        opts.response_format = Some(rf.clone());
    }
    super::apply_reasoning_controls(&mut opts, req, dsml)?;

    let mut messages = if dsml {
        super::request_messages_for_dsml(req, "", None, true)?
    } else {
        super::request_messages_with_audio(req, "", None, continue_final_message)?
    };
    if !ctx.chat.is_native() {
        super::merge_legacy_system_turns(&mut messages);
    }
    if let Some(plan) = legacy_tool {
        let preamble = crate::grammar_serve::tool_preamble(plan);
        crate::grammar_serve::apply_tool_preamble(&mut messages, &preamble);
    }
    if let Some(plan) = native_plan {
        super::apply_native_parallel_policy(&mut messages, plan);
    }
    let rendered = super::render_native_prompt(&ctx.chat, &messages, native_plan, req, &mut opts)
        .map_err(|refusal| anyhow::anyhow!("{refusal}"))?;

    if rendered.special_ranges.is_empty() {
        Ok(ctx.tokenizer.encode(&rendered.text)?)
    } else {
        Ok(ctx.tokenizer.encode_prompt_with_declared(
            &rendered.text,
            &rendered.special_ranges,
            &[],
        )?)
    }
}

/// Handle `POST /detokenize` (or `/v1/detokenize`) on an already-decompressed
/// JSON body. Pure CPU work; never touches device state or admission slots.
pub(crate) fn handle_detokenize_body(ctx: &TokenizeContext, raw_body: &[u8]) -> (u16, String) {
    let req: serde_json::Value = match serde_json::from_slice(raw_body) {
        Ok(value) => value,
        Err(error) => return bad_request(&format!("invalid JSON request: {error}")),
    };
    let Some(obj) = req.as_object() else {
        return bad_request("request body must be a JSON object");
    };
    if let Some(model) = obj.get("model") {
        if !model.is_null() && !model.is_string() {
            return bad_request("model must be a string");
        }
    }
    let skip_special_tokens = match parse_optional_bool(obj, "skip_special_tokens", false) {
        Ok(value) => value,
        Err(err) => return err,
    };
    let Some(tokens_val) = obj.get("tokens").and_then(serde_json::Value::as_array) else {
        return bad_request("tokens must be an array of non-negative integers");
    };

    let mut ids = Vec::with_capacity(tokens_val.len());
    for value in tokens_val {
        let Some(raw) = value.as_u64() else {
            return bad_request("tokens must be an array of non-negative integers");
        };
        let Ok(id) = u32::try_from(raw) else {
            return bad_request(&format!("token id {raw} exceeds u32 range"));
        };
        if ctx.vocab_size > 0 && u64::from(id) >= ctx.vocab_size {
            return bad_request(&format!(
                "token id {id} is out of range for vocabulary size {}",
                ctx.vocab_size
            ));
        }
        ids.push(id);
    }

    let decoded = if skip_special_tokens {
        ctx.tokenizer.decode_visible(&ids)
    } else {
        ctx.tokenizer.decode(&ids)
    };
    match decoded {
        Ok(prompt) => (200, serde_json::json!({ "prompt": prompt }).to_string()),
        Err(error) => bad_request(&error.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serve::tests::replay_serving;

    #[test]
    fn tokenize_prompt_respects_add_special_tokens_and_return_token_strs() {
        let serving = replay_serving(false, &[], false);
        let ctx = TokenizeContext::from_serving(&serving);

        let body_default = br#"{"prompt":"Hello world","return_token_strs":true}"#;
        let (status, raw) = handle_tokenize_body(&ctx, body_default);
        assert_eq!(status, 200, "{raw}");
        let resp: serde_json::Value = serde_json::from_str(&raw).expect("valid json");
        let tokens = resp["tokens"].as_array().expect("tokens array");
        let token_strs = resp["token_strs"].as_array().expect("token_strs array");
        assert_eq!(resp["count"].as_u64(), Some(tokens.len() as u64));
        assert_eq!(resp["max_model_len"].as_u64(), Some(ctx.max_model_len));
        assert_eq!(token_strs.len(), tokens.len());
        assert!(!tokens.is_empty());

        // Without return_token_strs the field is omitted.
        let (status2, raw2) = handle_tokenize_body(&ctx, br#"{"prompt":"Hello world"}"#);
        assert_eq!(status2, 200, "{raw2}");
        let resp2: serde_json::Value = serde_json::from_str(&raw2).expect("valid json");
        assert!(resp2.get("token_strs").is_none());
        assert_eq!(resp2["tokens"], resp["tokens"]);

        // Detokenize round-trips back to the exact prompt text.
        let detok_req = serde_json::json!({
            "tokens": resp["tokens"],
            "skip_special_tokens": true,
        })
        .to_string();
        let (detok_status, detok_raw) = handle_detokenize_body(&ctx, detok_req.as_bytes());
        assert_eq!(detok_status, 200, "{detok_raw}");
        let detok_resp: serde_json::Value = serde_json::from_str(&detok_raw).expect("valid json");
        assert_eq!(detok_resp["prompt"].as_str(), Some("Hello world"));
    }

    #[test]
    fn tokenize_add_special_tokens_false_disables_added_token_matching_and_bos() {
        let serving = replay_serving(false, &[], false);
        let ctx = TokenizeContext::from_serving(&serving);
        let with_special =
            handle_tokenize_body(&ctx, br#"{"prompt":"hello","add_special_tokens":true}"#);
        let without_special =
            handle_tokenize_body(&ctx, br#"{"prompt":"hello","add_special_tokens":false}"#);
        assert_eq!(with_special.0, 200);
        assert_eq!(without_special.0, 200);
        let v_on: serde_json::Value = serde_json::from_str(&with_special.1).unwrap();
        let v_off: serde_json::Value = serde_json::from_str(&without_special.1).unwrap();
        let expected_plain = ctx.tokenizer.encode_prompt("hello", &[]).unwrap();
        let got_off: Vec<u32> = v_off["tokens"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap() as u32)
            .collect();
        assert_eq!(got_off, expected_plain);
        assert!(v_on["count"].as_u64().unwrap() >= v_off["count"].as_u64().unwrap());
    }

    #[test]
    fn tokenize_messages_matches_chat_input_tokens_exactly() {
        let serving = replay_serving(false, &[], false);
        let ctx = TokenizeContext::from_serving(&serving);
        let req = serde_json::json!({
            "model": "dsv41",
            "messages": [
                {"role": "system", "content": "You are a precise assistant."},
                {"role": "user", "content": "Compute 2 + 2."}
            ]
        });
        let chat_in =
            crate::serve::chat_input(&serving, &serving.tokenizer, &req, "/v1/chat/completions")
                .expect("chat_input");

        let raw = serde_json::to_vec(&req).unwrap();
        let (status, resp_str) = handle_tokenize_body(&ctx, &raw);
        assert_eq!(status, 200, "{resp_str}");
        let resp: serde_json::Value = serde_json::from_str(&resp_str).unwrap();
        let got: Vec<u32> = resp["tokens"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap() as u32)
            .collect();
        assert_eq!(got, *chat_in.ids);
        assert_eq!(resp["count"].as_u64(), Some(chat_in.ids.len() as u64));

        // Multiple system turns and tool declarations match chat_input parity.
        let multi_sys = serde_json::json!({
            "model": "dsv41",
            "messages": [
                {"role": "system", "content": "Rule 1."},
                {"role": "system", "content": "Rule 2."},
                {"role": "user", "content": "Compute 3 + 4."}
            ]
        });
        let multi_chat = crate::serve::chat_input(
            &serving,
            &serving.tokenizer,
            &multi_sys,
            "/v1/chat/completions",
        )
        .expect("multi-system chat_input");
        let (st_multi, raw_multi) =
            handle_tokenize_body(&ctx, serde_json::to_string(&multi_sys).unwrap().as_bytes());
        assert_eq!(st_multi, 200, "{raw_multi}");
        let v_multi: serde_json::Value = serde_json::from_str(&raw_multi).unwrap();
        let got_multi: Vec<u32> = v_multi["tokens"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap() as u32)
            .collect();
        assert_eq!(got_multi, *multi_chat.ids);

        // Empty prompt with add_special_tokens=true matches literal_completion_prompt.
        let (st_empty, raw_empty) =
            handle_tokenize_body(&ctx, br#"{"prompt":"","add_special_tokens":true}"#);
        match crate::serve::literal_completion_prompt(&ctx.tokenizer, &ctx.frontend, "") {
            Ok(want) => {
                assert_eq!(st_empty, 200, "{raw_empty}");
                let v: serde_json::Value = serde_json::from_str(&raw_empty).unwrap();
                let got: Vec<u32> = v["tokens"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|x| x.as_u64().unwrap() as u32)
                    .collect();
                assert_eq!(got, want);
            }
            Err(_) => {
                assert_eq!(st_empty, 400, "{raw_empty}");
            }
        }
    }

    #[test]
    fn tokenize_and_detokenize_validate_errors_cleanly() {
        let serving = replay_serving(false, &[], false);
        let ctx = TokenizeContext::from_serving(&serving);

        for bad in [
            b"{not json".as_slice(),
            b"[]",
            b"{}",
            br#"{"prompt":"hi","messages":[{"role":"user","content":"hi"}]}"#,
            br#"{"prompt":123}"#,
            br#"{"messages":[]}"#,
            br#"{"messages":"not-array"}"#,
            br#"{"prompt":"hi","add_special_tokens":"yes"}"#,
            br#"{"prompt":"hi","return_token_strs":1}"#,
            br#"{"messages":[{"role":"user","content":"hi"}],"add_generation_prompt":true,"continue_final_message":true}"#,
        ] {
            let (status, body) = handle_tokenize_body(&ctx, bad);
            assert_eq!(status, 400, "expected 400 for {:?}, got {body}", String::from_utf8_lossy(bad));
        }

        for bad in [
            b"{not json".as_slice(),
            b"{}",
            br#"{"tokens":"not-array"}"#,
            br#"{"tokens":[-1]}"#,
            br#"{"tokens":[1],"skip_special_tokens":"no"}"#,
        ] {
            let (status, body) = handle_detokenize_body(&ctx, bad);
            assert_eq!(
                status,
                400,
                "expected 400 for {:?}, got {body}",
                String::from_utf8_lossy(bad)
            );
        }

        if ctx.vocab_size > 0 {
            let oob = serde_json::json!({ "tokens": [ctx.vocab_size + 5] }).to_string();
            let (status, body) = handle_detokenize_body(&ctx, oob.as_bytes());
            assert_eq!(status, 400, "expected 400 for out-of-range id, got {body}");
        }
    }
}
