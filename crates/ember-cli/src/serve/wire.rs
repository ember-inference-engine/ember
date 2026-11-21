//! The SSE and completions response writers.
//!
//! Every byte a streamed reply puts on the socket after the headers is written
//! here: the chunk metadata, one `data:` frame per delta, the tool-call and
//! reasoning deltas, the zero-budget completion stream, and the terminal tail
//! and `[DONE]`. The writers are pure over `serde_json` and `std::io::Write`, so
//! the API-compatibility fixtures can pin their bytes without a device. The
//! response *headers* stay in `super` with the transport. Moved out of
//! `serve.rs` unchanged (SPLIT1, first moves).

use anyhow::Result;

use super::{CompletionPlan, RequestStamp};
use crate::protocols;

/// The fields every streamed chunk carries, per the client contract: `id`,
/// `created` and `model`, so a chunk is self-describing without the request that
/// produced it.
#[derive(Debug, Clone)]
pub(crate) struct ChunkMeta {
    pub(crate) id: String,
    pub(crate) model: String,
    pub(crate) created: u64,
}

impl ChunkMeta {
    /// A direct-client/test chunk: the historical arrival-time mint.
    #[cfg(test)]
    pub(crate) fn new(model: &str) -> Self {
        Self::stamped(model, &RequestStamp::now())
    }

    /// The production chunk: the id and `created` come from the front's
    /// per-request identity, so every rank's chunks are identical.
    pub(crate) fn stamped(model: &str, stamp: &RequestStamp) -> Self {
        ChunkMeta {
            id: stamp.id("chatcmpl"),
            model: model.to_string(),
            created: stamp.created(),
        }
    }
}

/// Write one named/data SSE frame produced by the pure protocol layer.
pub(crate) fn write_sse_frame(
    stream: &mut dyn std::io::Write,
    frame: &protocols::SseFrame,
) -> Result<()> {
    stream.write_all(frame.render().as_bytes())?;
    stream.flush()?;
    Ok(())
}

/// One chunk's `delta` object. Field order is the wire order (role, then
/// content); `serde`'s derived serializer preserves it exactly like the
/// insertion-ordered `json!` map it replaces.
#[derive(serde::Serialize)]
struct ChatDelta<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    role: Option<&'static str>,
    content: &'a str,
}

#[derive(serde::Serialize)]
struct ChatChoice<'a> {
    index: u32,
    delta: ChatDelta<'a>,
    #[serde(skip_serializing_if = "Option::is_none")]
    logprobs: Option<&'a serde_json::Value>,
}

#[derive(serde::Serialize)]
struct ChatChunk<'a> {
    id: &'a str,
    object: &'static str,
    created: u64,
    model: &'a str,
    choices: [ChatChoice<'a>; 1],
}

/// Append `data: {payload}\n\n` to a caller-owned buffer. The bytes are the
/// same JSON `Value` display the previous `format!` used.
fn write_data_frame_into(out: &mut Vec<u8>, payload: &impl serde::Serialize) {
    out.extend_from_slice(b"data: ");
    serde_json::to_writer(&mut *out, payload).expect("a wire payload serialises to a byte buffer");
    out.extend_from_slice(b"\n\n");
}

/// Write one whole frame in a single `write_all`. A streaming sink counts one
/// queue slot per write, so serialising field by field into the sink could
/// split a frame across slots (and truncate it on a full queue).
fn write_data_frame(
    stream: &mut dyn std::io::Write,
    payload: &impl serde::Serialize,
) -> Result<()> {
    let mut frame = Vec::with_capacity(64);
    write_data_frame_into(&mut frame, payload);
    stream.write_all(&frame)?;
    stream.flush()?;
    Ok(())
}

/// [`write_sse_delta`] into a caller-owned frame buffer. A streaming lane
/// builds its next frame here, then hands the whole buffer to the writer.
pub(crate) fn write_sse_delta_into(
    out: &mut Vec<u8>,
    piece: &str,
    meta: &ChunkMeta,
    first: bool,
    logprobs: Option<serde_json::Value>,
) -> Result<()> {
    if piece.is_empty() && !first && logprobs.is_none() {
        return Ok(());
    }
    let payload = ChatChunk {
        id: &meta.id,
        object: "chat.completion.chunk",
        created: meta.created,
        model: &meta.model,
        choices: [ChatChoice {
            index: 0,
            delta: ChatDelta {
                role: first.then_some("assistant"),
                content: piece,
            },
            logprobs: logprobs.as_ref(),
        }],
    };
    write_data_frame_into(out, &payload);
    Ok(())
}

/// One streamed delta, in the shape the OpenAI clients expect: the chunk fields
/// (`id`/`object`/`created`/`model`) on every chunk, and `role` in the first
/// delta, which is how a client tells who is speaking.
pub(crate) fn write_sse_delta(
    stream: &mut dyn std::io::Write,
    piece: &str,
    meta: &ChunkMeta,
    first: bool,
    logprobs: Option<serde_json::Value>,
) -> Result<()> {
    let mut frame = Vec::with_capacity(64);
    write_sse_delta_into(&mut frame, piece, meta, first, logprobs)?;
    if frame.is_empty() {
        return Ok(());
    }
    stream.write_all(&frame)?;
    stream.flush()?;
    Ok(())
}

fn write_sse_json(stream: &mut dyn std::io::Write, payload: &serde_json::Value) -> Result<()> {
    write_data_frame(stream, payload)
}

/// One `reasoning_content` delta. This is the OpenAI-compatible extension the
/// buffered message already carries; the native parser and the plain chat sink
/// publish the same bytes in the same order on the stream. `first` carries the
/// assistant role so a client that reads only the reasoning frames still sees
/// who is speaking.
pub(crate) fn write_sse_reasoning_delta(
    stream: &mut dyn std::io::Write,
    meta: &ChunkMeta,
    piece: &str,
    first: bool,
) -> Result<()> {
    let mut frame = Vec::with_capacity(64);
    write_sse_reasoning_delta_into(&mut frame, meta, piece, first);
    stream.write_all(&frame)?;
    stream.flush()?;
    Ok(())
}

fn write_sse_reasoning_delta_into(out: &mut Vec<u8>, meta: &ChunkMeta, piece: &str, first: bool) {
    #[derive(serde::Serialize)]
    struct ReasoningDelta<'a> {
        #[serde(skip_serializing_if = "Option::is_none")]
        role: Option<&'static str>,
        reasoning_content: &'a str,
    }
    #[derive(serde::Serialize)]
    struct ReasoningChoice<'a> {
        index: u32,
        delta: ReasoningDelta<'a>,
    }
    #[derive(serde::Serialize)]
    struct ReasoningChunk<'a> {
        id: &'a str,
        object: &'static str,
        created: u64,
        model: &'a str,
        choices: [ReasoningChoice<'a>; 1],
    }
    write_data_frame_into(
        out,
        &ReasoningChunk {
            id: &meta.id,
            object: "chat.completion.chunk",
            created: meta.created,
            model: &meta.model,
            choices: [ReasoningChoice {
                index: 0,
                delta: ReasoningDelta {
                    role: first.then_some("assistant"),
                    reasoning_content: piece,
                },
            }],
        },
    );
}

/// The first chunk of one native call: an id, `type`, name and an empty
/// arguments string. Subsequent `write_sse_tool_arguments` fragments are
/// append-only and concatenate to the buffered `arguments` string.
pub(crate) fn write_sse_tool_begin(
    stream: &mut dyn std::io::Write,
    meta: &ChunkMeta,
    index: usize,
    id: &str,
    name: &str,
) -> Result<()> {
    write_sse_json(
        stream,
        &serde_json::json!({
            "id": meta.id,
            "object": "chat.completion.chunk",
            "created": meta.created,
            "model": meta.model,
            "choices": [{
                "index": 0,
                "delta": {"tool_calls": [{
                    "index": index,
                    "id": id,
                    "type": "function",
                    "function": {"name": name, "arguments": ""},
                }]},
            }],
        }),
    )
}

pub(crate) fn write_sse_tool_arguments(
    stream: &mut dyn std::io::Write,
    meta: &ChunkMeta,
    index: usize,
    delta: &str,
) -> Result<()> {
    write_sse_json(
        stream,
        &serde_json::json!({
            "id": meta.id,
            "object": "chat.completion.chunk",
            "created": meta.created,
            "model": meta.model,
            "choices": [{
                "index": 0,
                "delta": {"tool_calls": [{
                    "index": index,
                    "function": {"arguments": delta},
                }]},
            }],
        }),
    )
}

/// The whole streamed response for a `max_tokens: 0` request: an echoed prompt
/// chunk for every choice when asked, then one finish chunk per choice, the
/// usage chunk under `include_usage`, and one `[DONE]`. No device work.
pub(crate) fn write_zero_completion_stream(
    stream: &mut std::net::TcpStream,
    plan: &CompletionPlan,
    model: &str,
    prompt_tokens: u64,
) -> Result<()> {
    let meta = ChunkMeta {
        id: plan.id.clone(),
        model: model.to_string(),
        created: plan.created,
    };
    let mut indices = Vec::with_capacity(plan.choices());
    for (prompt_index, prompt) in plan.prompts.iter().enumerate() {
        for choice in 0..plan.request.n {
            let index = prompt_index * plan.request.n + choice;
            indices.push(index);
            if plan.request.echo {
                write_completions_delta(
                    stream,
                    &meta,
                    index,
                    &prompt.prompt_text,
                    plan.request.include_usage,
                    (plan.request.include_usage && plan.request.continuous_usage_stats)
                        .then(|| protocols::completions_usage(prompt_tokens, 0, 0, 0))
                        .as_ref(),
                )?;
            }
        }
    }
    let usage = protocols::completions_usage(prompt_tokens, 0, 0, 0);
    write_completions_tail(
        stream,
        &meta,
        &indices,
        "length",
        &usage,
        plan.request.include_usage,
        plan.request.continuous_usage_stats,
    );
    Ok(())
}

/// One streamed `text_completion` delta. The completion surface has no `delta`
/// object: each chunk carries `choices[].text`, and the same `id`/`created`/
/// `model` as the buffered reply. `usage` is present only when the request asked
/// for `include_usage`; `continuous_usage_stats` fills it on every chunk.
pub(crate) fn write_completions_delta(
    stream: &mut dyn std::io::Write,
    meta: &ChunkMeta,
    index: usize,
    text: &str,
    include_usage: bool,
    usage: Option<&serde_json::Value>,
) -> Result<()> {
    write_completions_delta_with_logprobs(stream, meta, index, text, None, include_usage, usage)
}

/// One completions content chunk. A logprob object keeps the chunk alive even
/// when the token publishes no text (a stop-clipped token), so the concatenated
/// stream arrays equal the buffered reply's arrays.
pub(crate) fn write_completions_delta_with_logprobs(
    stream: &mut dyn std::io::Write,
    meta: &ChunkMeta,
    index: usize,
    text: &str,
    logprobs: Option<&serde_json::Value>,
    include_usage: bool,
    usage: Option<&serde_json::Value>,
) -> Result<()> {
    if text.is_empty() && logprobs.is_none() {
        return Ok(());
    }
    let mut payload = protocols::completions_chunk(
        &meta.id,
        meta.created,
        &meta.model,
        index,
        text,
        None,
        include_usage,
        usage,
    );
    if let Some(logprobs) = logprobs {
        payload["choices"][0]["logprobs"] = logprobs.clone();
    }
    stream.write_all(format!("data: {payload}\n\n").as_bytes())?;
    stream.flush()?;
    Ok(())
}

/// One choice's terminal chunk, without `[DONE]`: a multi-choice stream writes
/// this as each choice finishes, then the usage chunk and `[DONE]` once when
/// the last sibling finishes.
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_completions_finish(
    stream: &mut dyn std::io::Write,
    meta: &ChunkMeta,
    index: usize,
    finish: &str,
    usage: &serde_json::Value,
    include_usage: bool,
    continuous_usage_stats: bool,
) -> Result<()> {
    let payload = protocols::completions_chunk(
        &meta.id,
        meta.created,
        &meta.model,
        index,
        "",
        Some(finish),
        include_usage,
        (include_usage && continuous_usage_stats).then_some(usage),
    );
    stream.write_all(format!("data: {payload}\n\n").as_bytes())?;
    stream.flush()?;
    Ok(())
}

/// The completions stream terminator: a final choice chunk carrying
/// `finish_reason`, then the usage chunk only when asked for, then `[DONE]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_completions_tail(
    stream: &mut dyn std::io::Write,
    meta: &ChunkMeta,
    indices: &[usize],
    finish: &str,
    usage: &serde_json::Value,
    include_usage: bool,
    continuous_usage_stats: bool,
) {
    let mut out = String::new();
    for &index in indices {
        let final_chunk = protocols::completions_chunk(
            &meta.id,
            meta.created,
            &meta.model,
            index,
            "",
            Some(finish),
            include_usage,
            (include_usage && continuous_usage_stats).then_some(usage),
        );
        out.push_str(&format!("data: {final_chunk}\n\n"));
    }
    if include_usage {
        let usage_chunk =
            protocols::completions_usage_chunk(&meta.id, meta.created, &meta.model, usage);
        out.push_str(&format!("data: {usage_chunk}\n\n"));
    }
    out.push_str("data: [DONE]\n\n");
    if stream
        .write_all(out.as_bytes())
        .and_then(|()| stream.flush())
        .is_err()
    {
        serve_err!("[  warn  ] client hung up before the final completion chunks");
    }
}

/// How a stream ends: a role-only first chunk when no content delta ever carried
/// the role (an empty completion must still say who is speaking), a final choice
/// chunk carrying `finish_reason`, then - only when the request asked for
/// `stream_options: {include_usage: true}` - the usage chunk. `[DONE]` itself is
/// written by `write_sse_done`.
pub(crate) fn write_sse_tail(
    stream: &mut dyn std::io::Write,
    resp: &serde_json::Value,
    meta: &ChunkMeta,
    role_sent: bool,
    include_usage: bool,
    tool_streamed: bool,
) {
    let finish = &resp["choices"][0]["finish_reason"];
    let empty_logprobs =
        (!resp["choices"][0]["logprobs"].is_null()).then(|| serde_json::json!({"content": []}));
    let mut out = String::new();
    if !role_sent {
        // An empty completion never emitted a content delta, so the role chunk
        // never went out; a client reading the stream should not have to infer
        // the speaker from the absence of one. A tool-constrained answer that
        // was cut by `max_tokens` never parsed as a call, so its partial text
        // is answer content here: the buffered reply carries the same bytes and
        // the stream must not silently drop them.
        let tail_text = resp["choices"][0]["text"].as_str().unwrap_or("");
        let delta = if tail_text.is_empty() {
            serde_json::json!({"role": "assistant"})
        } else {
            serde_json::json!({"role": "assistant", "content": tail_text})
        };
        let mut choice = serde_json::json!({
            "index": 0,
            "delta": delta,
        });
        if let Some(logprobs) = empty_logprobs.clone() {
            choice["logprobs"] = logprobs;
        }
        let role_chunk = serde_json::json!({
            "id": meta.id,
            "object": "chat.completion.chunk",
            "created": meta.created,
            "model": meta.model,
            "choices": [choice]
        });
        out.push_str(&format!("data: {role_chunk}\n\n"));
    }
    // A tool reply buffers its one call in the message; the stream carries it
    // as a single terminal `tool_calls` delta before the finish chunk. This
    // tail is shared by the batch and both single paths.
    if let Some(calls) = resp["choices"][0]["message"]["tool_calls"]
        .as_array()
        .filter(|_| !tool_streamed)
    {
        let deltas: Vec<serde_json::Value> = calls
            .iter()
            .enumerate()
            .map(|(index, call)| {
                serde_json::json!({
                    "index": index,
                    "id": call["id"],
                    "type": "function",
                    "function": {
                        "name": call["function"]["name"],
                        "arguments": call["function"]["arguments"],
                    },
                })
            })
            .collect();
        let tool_chunk = serde_json::json!({
            "id": meta.id,
            "object": "chat.completion.chunk",
            "created": meta.created,
            "model": meta.model,
            "choices": [{
                "index": 0,
                "delta": {"tool_calls": deltas},
            }],
        });
        out.push_str(&format!("data: {tool_chunk}\n\n"));
    }
    let mut choice = serde_json::json!({
        "index": 0,
        "delta": {},
        "finish_reason": finish,
    });
    if let Some(logprobs) = empty_logprobs {
        choice["logprobs"] = logprobs;
    }
    let mut final_chunk = serde_json::json!({
        "id": meta.id,
        "object": "chat.completion.chunk",
        "created": meta.created,
        "model": meta.model,
        "choices": [choice]
    });
    // A pooled lane that ended early names the cause on the terminal chunk too:
    // a streaming client without `include_usage` still sees the typed reason.
    if let Some(detail) = resp["ember"]["finish_detail"].as_str() {
        final_chunk["ember"] = serde_json::json!({"finish_detail": detail});
    }
    out.push_str(&format!("data: {final_chunk}\n\n"));
    if include_usage {
        let usage_chunk = serde_json::json!({
            "id": meta.id,
            "object": "chat.completion.chunk",
            "created": meta.created,
            "model": meta.model,
            "choices": [],
            "usage": resp.get("usage").cloned().unwrap_or(serde_json::Value::Null),
            "ember": resp.get("ember").cloned().unwrap_or(serde_json::Value::Null),
        });
        out.push_str(&format!("data: {usage_chunk}\n\n"));
    }
    if stream
        .write_all(out.as_bytes())
        .and_then(|()| stream.flush())
        .is_err()
    {
        serve_err!("[  warn  ] client hung up before the final chunks");
    }
}

/// The terminator every streamed completion ends with.
pub(crate) fn write_sse_done(stream: &mut dyn std::io::Write) -> Result<()> {
    stream.write_all(b"data: [DONE]\n\n")?;
    stream.flush()?;
    Ok(())
}
