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

/// The cumulative Chat usage object a stream advertises on the chunk that
/// advances it when `stream_options.continuous_usage_stats` asked for it.
/// Only the three counts are known while the request is live; optional details
/// such as `prompt_tokens_details.cached_tokens` stay authoritative on the
/// terminal usage chunk, which the buffered reply builds after execution.
/// Serialising directly keeps a token frame from allocating a
/// `serde_json::Value`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ChatUsage {
    pub(crate) prompt_tokens: u64,
    pub(crate) completion_tokens: u64,
}

impl ChatUsage {
    pub(crate) fn new(prompt_tokens: u64, completion_tokens: u64) -> Self {
        Self {
            prompt_tokens,
            completion_tokens,
        }
    }
}

impl serde::Serialize for ChatUsage {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let mut usage = serializer.serialize_struct("usage", 3)?;
        usage.serialize_field("prompt_tokens", &self.prompt_tokens)?;
        usage.serialize_field("completion_tokens", &self.completion_tokens)?;
        usage.serialize_field(
            "total_tokens",
            &(self.prompt_tokens + self.completion_tokens),
        )?;
        usage.end()
    }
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
    let mut buf = Vec::with_capacity(256);
    frame.render_into(&mut buf);
    stream.write_all(&buf)?;
    stream.flush()?;
    Ok(())
}

/// Write one `/v1/responses` delta directly into a single stack-sized buffer
/// without building intermediate `serde_json::Value` / `Vec<SseFrame>` trees.
pub(crate) fn write_responses_delta(
    stream: &mut dyn std::io::Write,
    state: &mut protocols::ResponsesStream,
    delta: &str,
) -> Result<()> {
    let mut buf = Vec::with_capacity(256 + delta.len());
    state.write_delta_into(delta, &mut buf);
    if !buf.is_empty() {
        stream.write_all(&buf)?;
        stream.flush()?;
    }
    Ok(())
}

/// Write one `/v1/messages` delta directly into a single stack-sized buffer
/// without building intermediate `serde_json::Value` / `Vec<SseFrame>` trees.
pub(crate) fn write_messages_delta(
    stream: &mut dyn std::io::Write,
    state: &mut protocols::MessagesStream,
    delta: &str,
) -> Result<()> {
    let mut buf = Vec::with_capacity(256 + delta.len());
    state.write_delta_into(delta, &mut buf);
    if !buf.is_empty() {
        stream.write_all(&buf)?;
        stream.flush()?;
    }
    Ok(())
}

/// Write a decimal `u64` directly into `out` without `fmt::Write` overhead.
#[inline]
fn write_u64_ascii(out: &mut Vec<u8>, mut value: u64) {
    let mut digits = [0u8; 20];
    let mut pos = digits.len();
    loop {
        pos -= 1;
        digits[pos] = b'0' + (value % 10) as u8;
        value /= 10;
        if value == 0 {
            break;
        }
    }
    out.extend_from_slice(&digits[pos..]);
}

/// Write a JSON-escaped string directly into `out`, taking a zero-escape slice
/// copy whenever all bytes are unescaped JSON characters (`>= 0x20`, not `"`
/// or `\`) and delegating to `serde_json` otherwise for exact escape parity.
#[inline]
fn write_json_str(out: &mut Vec<u8>, s: &str) {
    let bytes = s.as_bytes();
    if bytes.iter().all(|&b| b >= 0x20 && b != b'"' && b != b'\\') {
        out.push(b'"');
        out.extend_from_slice(bytes);
        out.push(b'"');
    } else {
        serde_json::to_writer(&mut *out, s).expect("a wire string serialises to a byte buffer");
    }
}

const CHUNK_HEAD_CACHE_SLOTS: usize = 64;

#[derive(Default)]
struct ChunkHeadSlot {
    id: String,
    model: String,
    created: u64,
    head: Vec<u8>,
}

thread_local! {
    static CHUNK_HEAD_CACHE: std::cell::RefCell<Option<Box<[ChunkHeadSlot; CHUNK_HEAD_CACHE_SLOTS]>>> =
        const { std::cell::RefCell::new(None) };
}

#[inline]
fn chunk_head_slot_idx(meta: &ChunkMeta) -> usize {
    let bytes = meta.id.as_bytes();
    let mut h = meta.created ^ (bytes.len() as u64);
    let tail = &bytes[bytes.len().saturating_sub(8)..];
    for &b in tail {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    ((h ^ (h >> 32)) as usize) & (CHUNK_HEAD_CACHE_SLOTS - 1)
}

/// Write the constant `data: {"id":...,"object":"chat.completion.chunk","created":...,"model":...,"choices":`
/// header shared by every chat SSE chunk directly into `out`, reusing a
/// per-thread direct-mapped cache keyed on `(id, model, created)`.
#[inline]
fn write_chat_chunk_head(out: &mut Vec<u8>, meta: &ChunkMeta) {
    let idx = chunk_head_slot_idx(meta);
    CHUNK_HEAD_CACHE.with(|cell| {
        let mut cache_opt = cell.borrow_mut();
        let cache = cache_opt
            .get_or_insert_with(|| Box::new(std::array::from_fn(|_| ChunkHeadSlot::default())));
        let slot = &mut cache[idx];
        if slot.created != meta.created
            || slot.head.is_empty()
            || slot.id != meta.id
            || slot.model != meta.model
        {
            slot.head.clear();
            slot.head.reserve(96 + meta.id.len() + meta.model.len());
            slot.head.extend_from_slice(b"data: {\"id\":");
            write_json_str(&mut slot.head, &meta.id);
            slot.head
                .extend_from_slice(b",\"object\":\"chat.completion.chunk\",\"created\":");
            write_u64_ascii(&mut slot.head, meta.created);
            slot.head.extend_from_slice(b",\"model\":");
            write_json_str(&mut slot.head, &meta.model);
            slot.head.extend_from_slice(b",\"choices\":");
            slot.id.clone_from(&meta.id);
            slot.model.clone_from(&meta.model);
            slot.created = meta.created;
        }
        out.extend_from_slice(&slot.head);
    });
}

#[inline]
fn write_chat_usage_field(out: &mut Vec<u8>, usage: ChatUsage) {
    out.extend_from_slice(b",\"usage\":{\"prompt_tokens\":");
    write_u64_ascii(out, usage.prompt_tokens);
    out.extend_from_slice(b",\"completion_tokens\":");
    write_u64_ascii(out, usage.completion_tokens);
    out.extend_from_slice(b",\"total_tokens\":");
    write_u64_ascii(out, usage.prompt_tokens + usage.completion_tokens);
    out.push(b'}');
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
    let mut frame = Vec::with_capacity(256);
    write_data_frame_into(&mut frame, payload);
    stream.write_all(&frame)?;
    stream.flush()?;
    Ok(())
}

/// [`write_sse_delta_into`] generalized over any serializable logprobs payload
/// so streaming lanes can serialize [`ember_core::logprobs::ChatContentWire`]
/// directly without building intermediate `serde_json::Value` DOM trees.
pub(crate) fn write_sse_delta_with_logprobs_into<L: serde::Serialize>(
    out: &mut Vec<u8>,
    piece: &str,
    meta: &ChunkMeta,
    first: bool,
    logprobs: Option<&L>,
    usage: Option<ChatUsage>,
) -> Result<()> {
    if piece.is_empty() && !first && logprobs.is_none() {
        return Ok(());
    }
    out.reserve(160 + meta.id.len() + meta.model.len() + piece.len());
    write_chat_chunk_head(out, meta);
    if first {
        out.extend_from_slice(b"[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":");
    } else {
        out.extend_from_slice(b"[{\"index\":0,\"delta\":{\"content\":");
    }
    write_json_str(out, piece);
    out.push(b'}');
    if let Some(lp) = logprobs {
        out.extend_from_slice(b",\"logprobs\":");
        serde_json::to_writer(&mut *out, lp).expect("logprobs serialises to a byte buffer");
    }
    out.extend_from_slice(b"}]");
    if let Some(u) = usage {
        write_chat_usage_field(out, u);
    }
    out.extend_from_slice(b"}\n\n");
    Ok(())
}

/// [`write_sse_delta`] generalized over any serializable logprobs payload.
pub(crate) fn write_sse_delta_with_logprobs<L: serde::Serialize>(
    stream: &mut dyn std::io::Write,
    piece: &str,
    meta: &ChunkMeta,
    first: bool,
    logprobs: Option<&L>,
    usage: Option<ChatUsage>,
) -> Result<()> {
    let mut frame = Vec::with_capacity(256);
    write_sse_delta_with_logprobs_into(&mut frame, piece, meta, first, logprobs, usage)?;
    if frame.is_empty() {
        return Ok(());
    }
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
    usage: Option<ChatUsage>,
) -> Result<()> {
    write_sse_delta_with_logprobs_into(out, piece, meta, first, logprobs.as_ref(), usage)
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
    usage: Option<ChatUsage>,
) -> Result<()> {
    write_sse_delta_with_logprobs(stream, piece, meta, first, logprobs.as_ref(), usage)
}

/// A content-free chunk carrying only the cumulative usage snapshot. A step
/// that advanced the token count but published no visible text (UTF-8 or stop
/// hold-back) still has to make that advance countable before the client's
/// measurement window can close.
pub(crate) fn write_sse_usage(
    stream: &mut dyn std::io::Write,
    meta: &ChunkMeta,
    usage: ChatUsage,
) -> Result<()> {
    let mut frame = Vec::with_capacity(192 + meta.id.len() + meta.model.len());
    write_chat_chunk_head(&mut frame, meta);
    frame.extend_from_slice(b"[]");
    write_chat_usage_field(&mut frame, usage);
    frame.extend_from_slice(b"}\n\n");
    stream.write_all(&frame)?;
    stream.flush()?;
    Ok(())
}

/// One `reasoning_content` delta. This is the OpenAI-compatible extension the
/// buffered message already carries; the native parser and the plain chat sink
/// publish the same bytes in the same order on the stream. `first` carries the
/// assistant role so a client that reads only the reasoning frames still sees
/// who is speaking.
#[cfg(test)]
pub(crate) fn write_sse_reasoning_delta(
    stream: &mut dyn std::io::Write,
    meta: &ChunkMeta,
    piece: &str,
    first: bool,
    usage: Option<ChatUsage>,
) -> Result<()> {
    let mut frame = Vec::with_capacity(256);
    write_sse_reasoning_delta_into(&mut frame, meta, piece, first, usage);
    stream.write_all(&frame)?;
    stream.flush()?;
    Ok(())
}

pub(crate) fn write_sse_reasoning_delta_into(
    out: &mut Vec<u8>,
    meta: &ChunkMeta,
    piece: &str,
    first: bool,
    usage: Option<ChatUsage>,
) {
    out.reserve(176 + meta.id.len() + meta.model.len() + piece.len());
    write_chat_chunk_head(out, meta);
    if first {
        out.extend_from_slice(
            b"[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"reasoning_content\":",
        );
    } else {
        out.extend_from_slice(b"[{\"index\":0,\"delta\":{\"reasoning_content\":");
    }
    write_json_str(out, piece);
    out.extend_from_slice(b"}}]");
    if let Some(u) = usage {
        write_chat_usage_field(out, u);
    }
    out.extend_from_slice(b"}\n\n");
}

/// Append a tool-call begin SSE frame directly into `out` without constructing
/// an intermediate JSON DOM tree or going through `serde_json::to_writer`.
pub(crate) fn write_sse_tool_begin_into(
    out: &mut Vec<u8>,
    meta: &ChunkMeta,
    index: usize,
    id: &str,
    name: &str,
    usage: Option<ChatUsage>,
) {
    out.reserve(224 + meta.id.len() + meta.model.len() + id.len() + name.len());
    write_chat_chunk_head(out, meta);
    out.extend_from_slice(b"[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":");
    write_u64_ascii(out, index as u64);
    out.extend_from_slice(b",\"id\":");
    write_json_str(out, id);
    out.extend_from_slice(b",\"type\":\"function\",\"function\":{\"name\":");
    write_json_str(out, name);
    out.extend_from_slice(b",\"arguments\":\"\"}}]}}]");
    if let Some(u) = usage {
        write_chat_usage_field(out, u);
    }
    out.extend_from_slice(b"}\n\n");
}

/// Append a tool-call argument delta SSE frame directly into `out` without
/// constructing an intermediate JSON DOM tree.
pub(crate) fn write_sse_tool_arguments_into(
    out: &mut Vec<u8>,
    meta: &ChunkMeta,
    index: usize,
    delta: &str,
    usage: Option<ChatUsage>,
) {
    out.reserve(192 + meta.id.len() + meta.model.len() + delta.len());
    write_chat_chunk_head(out, meta);
    out.extend_from_slice(b"[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":");
    write_u64_ascii(out, index as u64);
    out.extend_from_slice(b",\"function\":{\"arguments\":");
    write_json_str(out, delta);
    out.extend_from_slice(b"}}]}}]");
    if let Some(u) = usage {
        write_chat_usage_field(out, u);
    }
    out.extend_from_slice(b"}\n\n");
}

/// The whole streamed response for a `max_tokens: 0` request: an echoed prompt
/// chunk for every choice when asked, then one finish chunk per choice, the
/// usage chunk under `include_usage`, and one `[DONE]`. No device work.
pub(crate) fn write_zero_completion_stream(
    stream: &mut dyn std::io::Write,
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

#[derive(serde::Serialize)]
struct CompletionsChoice<'a> {
    index: usize,
    text: &'a str,
    logprobs: Option<&'a serde_json::Value>,
    finish_reason: Option<&'a str>,
}

#[derive(serde::Serialize)]
struct CompletionsChunk<'a> {
    id: &'a str,
    object: &'static str,
    created: u64,
    model: &'a str,
    choices: [CompletionsChoice<'a>; 1],
    #[serde(skip_serializing_if = "Option::is_none")]
    usage: Option<Option<&'a serde_json::Value>>,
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
    write_data_frame(
        stream,
        &CompletionsChunk {
            id: &meta.id,
            object: "text_completion",
            created: meta.created,
            model: &meta.model,
            choices: [CompletionsChoice {
                index,
                text,
                logprobs,
                finish_reason: None,
            }],
            usage: include_usage.then_some(usage),
        },
    )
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
    write_data_frame(
        stream,
        &CompletionsChunk {
            id: &meta.id,
            object: "text_completion",
            created: meta.created,
            model: &meta.model,
            choices: [CompletionsChoice {
                index,
                text: "",
                logprobs: None,
                finish_reason: Some(finish),
            }],
            usage: include_usage.then_some(continuous_usage_stats.then_some(usage)),
        },
    )
}

#[derive(serde::Serialize)]
struct CompletionsUsageChunk<'a> {
    id: &'a str,
    object: &'static str,
    created: u64,
    model: &'a str,
    choices: [(); 0],
    usage: &'a serde_json::Value,
}

#[derive(serde::Serialize)]
struct EmptyLogprobs {
    content: [(); 0],
}

const EMPTY_LOGPROBS: EmptyLogprobs = EmptyLogprobs { content: [] };

#[derive(serde::Serialize)]
struct EmptyObject {}

#[derive(serde::Serialize)]
struct RoleTailDelta<'a> {
    role: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<&'a str>,
}

#[derive(serde::Serialize)]
struct TailToolCallFunction<'a> {
    name: &'a serde_json::Value,
    arguments: &'a serde_json::Value,
}

#[derive(serde::Serialize)]
struct TailToolCallDelta<'a> {
    index: usize,
    id: &'a serde_json::Value,
    #[serde(rename = "type")]
    kind: &'static str,
    function: TailToolCallFunction<'a>,
}

struct TailToolCallsSeq<'a>(&'a [serde_json::Value]);

impl serde::Serialize for TailToolCallsSeq<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeSeq;
        let mut seq = serializer.serialize_seq(Some(self.0.len()))?;
        for (index, call) in self.0.iter().enumerate() {
            let function = &call["function"];
            seq.serialize_element(&TailToolCallDelta {
                index,
                id: &call["id"],
                kind: "function",
                function: TailToolCallFunction {
                    name: &function["name"],
                    arguments: &function["arguments"],
                },
            })?;
        }
        seq.end()
    }
}

#[derive(serde::Serialize)]
struct TailToolCallsDelta<'a> {
    tool_calls: TailToolCallsSeq<'a>,
}

#[derive(serde::Serialize)]
struct TailChoice<'a, D: serde::Serialize> {
    index: u32,
    delta: D,
    #[serde(skip_serializing_if = "Option::is_none")]
    finish_reason: Option<&'a serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    logprobs: Option<&'static EmptyLogprobs>,
}

#[derive(serde::Serialize)]
struct TailEmberDetail<'a> {
    finish_detail: &'a str,
}

#[derive(serde::Serialize)]
struct TailChunk<'a, D: serde::Serialize> {
    id: &'a str,
    object: &'static str,
    created: u64,
    model: &'a str,
    choices: [TailChoice<'a, D>; 1],
    #[serde(skip_serializing_if = "Option::is_none")]
    ember: Option<TailEmberDetail<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    usage: Option<ChatUsage>,
}

#[derive(serde::Serialize)]
struct TailUsageChunk<'a> {
    id: &'a str,
    object: &'static str,
    created: u64,
    model: &'a str,
    choices: [(); 0],
    usage: &'a serde_json::Value,
    ember: &'a serde_json::Value,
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
    let mut out = Vec::with_capacity(256 * indices.len().max(1) + 256);
    let chunk_usage = include_usage.then_some(continuous_usage_stats.then_some(usage));
    for &index in indices {
        write_data_frame_into(
            &mut out,
            &CompletionsChunk {
                id: &meta.id,
                object: "text_completion",
                created: meta.created,
                model: &meta.model,
                choices: [CompletionsChoice {
                    index,
                    text: "",
                    logprobs: None,
                    finish_reason: Some(finish),
                }],
                usage: chunk_usage,
            },
        );
    }
    if include_usage {
        write_data_frame_into(
            &mut out,
            &CompletionsUsageChunk {
                id: &meta.id,
                object: "text_completion",
                created: meta.created,
                model: &meta.model,
                choices: [],
                usage,
            },
        );
    }
    out.extend_from_slice(b"data: [DONE]\n\n");
    if stream
        .write_all(&out)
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
    continuous_usage_stats: bool,
    tool_streamed: bool,
) {
    let stream_usage = continuous_usage_stats.then(|| {
        ChatUsage::new(
            resp["usage"]["prompt_tokens"].as_u64().unwrap_or(0),
            resp["usage"]["completion_tokens"].as_u64().unwrap_or(0),
        )
    });
    let choice0 = &resp["choices"][0];
    let finish = &choice0["finish_reason"];
    let empty_logprobs = (!choice0["logprobs"].is_null()).then_some(&EMPTY_LOGPROBS);
    let mut out = Vec::with_capacity(512);
    if !role_sent {
        // An empty completion never emitted a content delta, so the role chunk
        // never went out; a client reading the stream should not have to infer
        // the speaker from the absence of one. A tool-constrained answer that
        // was cut by `max_tokens` never parsed as a call, so its partial text
        // is answer content here: the buffered reply carries the same bytes and
        // the stream must not silently drop them.
        let tail_text = choice0["text"].as_str().unwrap_or("");
        write_data_frame_into(
            &mut out,
            &TailChunk {
                id: &meta.id,
                object: "chat.completion.chunk",
                created: meta.created,
                model: &meta.model,
                choices: [TailChoice {
                    index: 0,
                    delta: RoleTailDelta {
                        role: "assistant",
                        content: (!tail_text.is_empty()).then_some(tail_text),
                    },
                    finish_reason: None,
                    logprobs: empty_logprobs,
                }],
                ember: None,
                usage: stream_usage,
            },
        );
    }
    // A tool reply buffers its one call in the message; the stream carries it
    // as a single terminal `tool_calls` delta before the finish chunk. This
    // tail is shared by the batch and both single paths.
    if let Some(calls) = choice0["message"]["tool_calls"]
        .as_array()
        .filter(|_| !tool_streamed)
    {
        write_data_frame_into(
            &mut out,
            &TailChunk {
                id: &meta.id,
                object: "chat.completion.chunk",
                created: meta.created,
                model: &meta.model,
                choices: [TailChoice {
                    index: 0,
                    delta: TailToolCallsDelta {
                        tool_calls: TailToolCallsSeq(calls),
                    },
                    finish_reason: None,
                    logprobs: None,
                }],
                ember: None,
                usage: stream_usage,
            },
        );
    }
    // A pooled lane that ended early names the cause on the terminal chunk too:
    // a streaming client without `include_usage` still sees the typed reason.
    let ember_detail = resp["ember"]["finish_detail"]
        .as_str()
        .map(|finish_detail| TailEmberDetail { finish_detail });
    write_data_frame_into(
        &mut out,
        &TailChunk {
            id: &meta.id,
            object: "chat.completion.chunk",
            created: meta.created,
            model: &meta.model,
            choices: [TailChoice {
                index: 0,
                delta: EmptyObject {},
                finish_reason: Some(finish),
                logprobs: empty_logprobs,
            }],
            ember: ember_detail,
            usage: stream_usage,
        },
    );
    if include_usage {
        write_data_frame_into(
            &mut out,
            &TailUsageChunk {
                id: &meta.id,
                object: "chat.completion.chunk",
                created: meta.created,
                model: &meta.model,
                choices: [],
                usage: &resp["usage"],
                ember: &resp["ember"],
            },
        );
    }
    if stream
        .write_all(&out)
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

#[cfg(test)]
mod wire_parity_tests {
    use super::*;

    #[test]
    fn typed_tool_and_completions_frames_match_json_dom_byte_for_byte() {
        let meta = ChunkMeta {
            id: "chatcmpl-test-42".to_string(),
            model: "dsv41".to_string(),
            created: 1_700_000_000,
        };
        let chat_usage = ChatUsage::new(128, 17);
        for usage in [None, Some(chat_usage)] {
            let mut got_begin = Vec::new();
            write_sse_tool_begin_into(&mut got_begin, &meta, 2, "call_9", "search_docs", usage);
            let mut want_begin = serde_json::json!({
                "id": meta.id,
                "object": "chat.completion.chunk",
                "created": meta.created,
                "model": meta.model,
                "choices": [{
                    "index": 0,
                    "delta": {"tool_calls": [{
                        "index": 2,
                        "id": "call_9",
                        "type": "function",
                        "function": {"name": "search_docs", "arguments": ""},
                    }]},
                }],
            });
            if let Some(u) = usage {
                want_begin["usage"] = serde_json::to_value(u).unwrap();
            }
            assert_eq!(
                String::from_utf8(got_begin).unwrap(),
                format!("data: {want_begin}\n\n")
            );

            let mut got_args = Vec::new();
            write_sse_tool_arguments_into(
                &mut got_args,
                &meta,
                2,
                "{\"q\":\"hello\\nworld\"}",
                usage,
            );
            let mut want_args = serde_json::json!({
                "id": meta.id,
                "object": "chat.completion.chunk",
                "created": meta.created,
                "model": meta.model,
                "choices": [{
                    "index": 0,
                    "delta": {"tool_calls": [{
                        "index": 2,
                        "function": {"arguments": "{\"q\":\"hello\\nworld\"}"},
                    }]},
                }],
            });
            if let Some(u) = usage {
                want_args["usage"] = serde_json::to_value(u).unwrap();
            }
            assert_eq!(
                String::from_utf8(got_args).unwrap(),
                format!("data: {want_args}\n\n")
            );
        }

        let usage_val = protocols::completions_usage(128, 17, 0, 0);
        let lp_val = serde_json::json!({"tokens": ["hi"], "token_logprobs": [-0.1]});
        for include_usage in [false, true] {
            for usage in [None, Some(&usage_val)] {
                for logprobs in [None, Some(&lp_val)] {
                    let mut got = Vec::new();
                    write_completions_delta_with_logprobs(
                        &mut got,
                        &meta,
                        1,
                        "hello \"world\"",
                        logprobs,
                        include_usage,
                        usage,
                    )
                    .unwrap();
                    let mut want = protocols::completions_chunk(
                        &meta.id,
                        meta.created,
                        &meta.model,
                        1,
                        "hello \"world\"",
                        None,
                        include_usage,
                        usage,
                    );
                    if let Some(lp) = logprobs {
                        want["choices"][0]["logprobs"] = lp.clone();
                    }
                    assert_eq!(String::from_utf8(got).unwrap(), format!("data: {want}\n\n"));
                }
            }
            for continuous in [false, true] {
                let mut got = Vec::new();
                write_completions_finish(
                    &mut got,
                    &meta,
                    0,
                    "stop",
                    &usage_val,
                    include_usage,
                    continuous,
                )
                .unwrap();
                let want = protocols::completions_chunk(
                    &meta.id,
                    meta.created,
                    &meta.model,
                    0,
                    "",
                    Some("stop"),
                    include_usage,
                    (include_usage && continuous).then_some(&usage_val),
                );
                assert_eq!(String::from_utf8(got).unwrap(), format!("data: {want}\n\n"));
            }
        }
    }

    #[test]
    fn zero_dom_protocol_ollama_and_logprob_writers_match_dom_byte_for_byte() {
        let pieces = ["", "hello ", "\"quoted\"\n", "αβγ \\ slash"];
        // ResponsesStream
        let mut dom_rs = protocols::ResponsesStream::new(
            "resp_parity",
            1_700_000_000,
            "test-model",
            serde_json::json!({"k": "v"}),
            true,
            protocols::ResponsesToolChoice::Auto,
        );
        let mut wire_rs = dom_rs.clone();
        let mut dom_bytes = Vec::new();
        let mut wire_bytes = Vec::new();
        for piece in &pieces[1..] {
            for frame in dom_rs.delta(piece) {
                dom_bytes.extend_from_slice(frame.render().as_bytes());
            }
            wire_rs.write_delta_into(piece, &mut wire_bytes);
        }
        assert_eq!(wire_bytes, dom_bytes);
        let dom_end = dom_rs.finish(protocols::ResponsesStatus::Completed, None, None);
        let wire_end = wire_rs.finish(protocols::ResponsesStatus::Completed, None, None);
        assert_eq!(wire_end, dom_end);

        // MessagesStream
        let mut dom_ms = protocols::MessagesStream::new("msg_parity", "test-model", 32, 16);
        let mut wire_ms = dom_ms.clone();
        dom_bytes.clear();
        wire_bytes.clear();
        for piece in pieces {
            for frame in dom_ms.delta(piece) {
                dom_bytes.extend_from_slice(frame.render().as_bytes());
            }
            wire_ms.write_delta_into(piece, &mut wire_bytes);
        }
        assert_eq!(wire_bytes, dom_bytes);

        // Ollama generate + chat NDJSON
        for piece in pieces {
            let mut got_gen = Vec::new();
            protocols::write_ollama_generate_chunk_into(
                &mut got_gen,
                "model\"x",
                "2026-12-01T00:00:00Z",
                piece,
            );
            let want_gen = format!(
                "{}\n",
                protocols::ollama_generate_chunk("model\"x", "2026-12-01T00:00:00Z", piece)
            );
            assert_eq!(String::from_utf8(got_gen).unwrap(), want_gen);

            let mut got_chat = Vec::new();
            protocols::write_ollama_chat_chunk_into(
                &mut got_chat,
                "model\"x",
                "2026-12-01T00:00:00Z",
                piece,
            );
            let want_chat = format!(
                "{}\n",
                protocols::ollama_chat_chunk("model\"x", "2026-12-01T00:00:00Z", piece)
            );
            assert_eq!(String::from_utf8(got_chat).unwrap(), want_chat);
        }

        // Chat SSE delta with zero-alloc ChatContentWire vs Value DOM
        let meta = ChunkMeta {
            id: "chatcmpl-lp".to_string(),
            model: "test-model".to_string(),
            created: 1_700_000_000,
        };
        let vocab: std::collections::HashMap<u32, Vec<u8>> =
            [(7u32, b"hi".to_vec()), (8u32, vec![0x80, b'x'])]
                .into_iter()
                .collect();
        let entry = [ember_core::logprobs::TokenLogprob {
            token: 7,
            logprob: -0.25,
            top: vec![(7, -0.25), (8, -1.5)],
        }];
        let opts = ember_core::logprobs::ResponseOptions {
            top: 2,
            token_ids: false,
            selection: false,
        };
        let lp_dom =
            ember_core::logprobs::chat_content(&entry, opts, &|id| vocab.get(&id).cloned())
                .unwrap();
        let lp_wire = ember_core::logprobs::chat_content_wire(&entry, opts, |id| {
            vocab.get(&id).map(Vec::as_slice)
        })
        .unwrap();
        let mut got_lp = Vec::new();
        let mut want_lp = Vec::new();
        write_sse_delta_with_logprobs_into(
            &mut got_lp,
            "hi",
            &meta,
            true,
            Some(&lp_wire),
            Some(ChatUsage::new(10, 1)),
        )
        .unwrap();
        write_sse_delta_into(
            &mut want_lp,
            "hi",
            &meta,
            true,
            Some(lp_dom),
            Some(ChatUsage::new(10, 1)),
        )
        .unwrap();
        assert_eq!(got_lp, want_lp);
    }

    #[test]
    fn zero_dom_sse_and_completions_tail_match_json_dom_byte_for_byte() {
        let meta = ChunkMeta {
            id: "chatcmpl-tail-parity".to_string(),
            model: "dsv41".to_string(),
            created: 1_760_000_042,
        };
        let usage = protocols::completions_usage(512, 64, 256, 0);
        for indices in [&[0usize][..], &[0usize, 1, 2][..]] {
            for include_usage in [false, true] {
                for cont in [false, true] {
                    let mut got = Vec::new();
                    write_completions_tail(
                        &mut got,
                        &meta,
                        indices,
                        "stop",
                        &usage,
                        include_usage,
                        cont,
                    );
                    let mut want = String::new();
                    for &index in indices {
                        let c = protocols::completions_chunk(
                            &meta.id,
                            meta.created,
                            &meta.model,
                            index,
                            "",
                            Some("stop"),
                            include_usage,
                            (include_usage && cont).then_some(&usage),
                        );
                        want.push_str(&format!("data: {c}\n\n"));
                    }
                    if include_usage {
                        let u = protocols::completions_usage_chunk(
                            &meta.id,
                            meta.created,
                            &meta.model,
                            &usage,
                        );
                        want.push_str(&format!("data: {u}\n\n"));
                    }
                    want.push_str("data: [DONE]\n\n");
                    assert_eq!(String::from_utf8(got).unwrap(), want);
                }
            }
        }

        for tail_text in ["", "cut partial"] {
            for has_logprobs in [false, true] {
                for has_detail in [false, true] {
                    let mut resp = serde_json::json!({
                        "choices": [{
                            "index": 0,
                            "text": tail_text,
                            "message": {
                                "role": "assistant",
                                "tool_calls": [{
                                    "id": "call_0",
                                    "type": "function",
                                    "function": {"name": "read", "arguments": "{\"p\":\"a\"}"}
                                }]
                            },
                            "finish_reason": "tool_calls",
                            "logprobs": if has_logprobs { serde_json::json!({"content": []}) } else { serde_json::Value::Null }
                        }],
                        "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
                        "ember": if has_detail { serde_json::json!({"finish_detail": "pool_evicted"}) } else { serde_json::json!({"ttft_ms": 1.5}) }
                    });
                    if !has_detail && tail_text.is_empty() {
                        resp.as_object_mut().unwrap().remove("ember");
                    }
                    for role_sent in [false, true] {
                        for include_usage in [false, true] {
                            for cont in [false, true] {
                                for tool_streamed in [false, true] {
                                    let mut got = Vec::new();
                                    write_sse_tail(
                                        &mut got,
                                        &resp,
                                        &meta,
                                        role_sent,
                                        include_usage,
                                        cont,
                                        tool_streamed,
                                    );
                                    let stream_usage = cont.then(|| ChatUsage::new(100, 20));
                                    let finish = &resp["choices"][0]["finish_reason"];
                                    let empty_lp =
                                        has_logprobs.then(|| serde_json::json!({"content": []}));
                                    let mut want = String::new();
                                    if !role_sent {
                                        let delta = if tail_text.is_empty() {
                                            serde_json::json!({"role": "assistant"})
                                        } else {
                                            serde_json::json!({"role": "assistant", "content": tail_text})
                                        };
                                        let mut ch =
                                            serde_json::json!({"index": 0, "delta": delta});
                                        if let Some(lp) = empty_lp.clone() {
                                            ch["logprobs"] = lp;
                                        }
                                        let mut rc = serde_json::json!({
                                            "id": meta.id, "object": "chat.completion.chunk",
                                            "created": meta.created, "model": meta.model,
                                            "choices": [ch]
                                        });
                                        if let Some(u) = stream_usage {
                                            rc["usage"] = serde_json::to_value(u).unwrap();
                                        }
                                        want.push_str(&format!("data: {rc}\n\n"));
                                    }
                                    if !tool_streamed {
                                        let mut tc = serde_json::json!({
                                            "id": meta.id, "object": "chat.completion.chunk",
                                            "created": meta.created, "model": meta.model,
                                            "choices": [{
                                                "index": 0,
                                                "delta": {"tool_calls": [{
                                                    "index": 0, "id": "call_0", "type": "function",
                                                    "function": {"name": "read", "arguments": "{\"p\":\"a\"}"}
                                                }]}
                                            }]
                                        });
                                        if let Some(u) = stream_usage {
                                            tc["usage"] = serde_json::to_value(u).unwrap();
                                        }
                                        want.push_str(&format!("data: {tc}\n\n"));
                                    }
                                    let mut fc_choice = serde_json::json!({
                                        "index": 0, "delta": {}, "finish_reason": finish
                                    });
                                    if let Some(lp) = empty_lp {
                                        fc_choice["logprobs"] = lp;
                                    }
                                    let mut fc = serde_json::json!({
                                        "id": meta.id, "object": "chat.completion.chunk",
                                        "created": meta.created, "model": meta.model,
                                        "choices": [fc_choice]
                                    });
                                    if let Some(d) = resp["ember"]["finish_detail"].as_str() {
                                        fc["ember"] = serde_json::json!({"finish_detail": d});
                                    }
                                    if let Some(u) = stream_usage {
                                        fc["usage"] = serde_json::to_value(u).unwrap();
                                    }
                                    want.push_str(&format!("data: {fc}\n\n"));
                                    if include_usage {
                                        let uc = serde_json::json!({
                                            "id": meta.id, "object": "chat.completion.chunk",
                                            "created": meta.created, "model": meta.model,
                                            "choices": [],
                                            "usage": resp.get("usage").cloned().unwrap_or(serde_json::Value::Null),
                                            "ember": resp.get("ember").cloned().unwrap_or(serde_json::Value::Null),
                                        });
                                        want.push_str(&format!("data: {uc}\n\n"));
                                    }
                                    assert_eq!(String::from_utf8(got).unwrap(), want);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn direct_sse_writers_match_serde_json_verbatim() {
        let metas = [
            ChunkMeta {
                id: "chatcmpl-0123456789abcdef".to_string(),
                model: "deepseek-v4.1".to_string(),
                created: 1_765_000_000,
            },
            ChunkMeta {
                id: "id\"with\\slash\nctrl".to_string(),
                model: "m\x00\x1f\u{007f}\u{2028}é🚀".to_string(),
                created: 0,
            },
        ];
        let pieces = [
            "Hello world",
            "",
            "quote\"slash\\nl\n\r\t\x08\x0c\x01",
            "日本語 café 🚀 \u{007f}\u{2028}\u{2029}",
        ];
        let usages = [None, Some(ChatUsage::new(128, 42))];
        let logprobs = [None, Some(serde_json::json!({"content": [{"token": "a"}]}))];
        for meta in &metas {
            for &piece in &pieces {
                for first in [false, true] {
                    for &usage in &usages {
                        for lp in &logprobs {
                            let mut got = Vec::new();
                            write_sse_delta_with_logprobs_into(
                                &mut got,
                                piece,
                                meta,
                                first,
                                lp.as_ref(),
                                usage,
                            )
                            .unwrap();
                            let want = if piece.is_empty() && !first && lp.is_none() {
                                String::new()
                            } else {
                                let mut delta = serde_json::Map::new();
                                if first {
                                    delta.insert("role".into(), serde_json::json!("assistant"));
                                }
                                delta.insert("content".into(), serde_json::json!(piece));
                                let mut choice = serde_json::Map::new();
                                choice.insert("index".into(), serde_json::json!(0));
                                choice.insert("delta".into(), serde_json::Value::Object(delta));
                                if let Some(l) = lp {
                                    choice.insert("logprobs".into(), l.clone());
                                }
                                let mut chunk = serde_json::json!({
                                    "id": meta.id,
                                    "object": "chat.completion.chunk",
                                    "created": meta.created,
                                    "model": meta.model,
                                    "choices": [serde_json::Value::Object(choice)],
                                });
                                if let Some(u) = usage {
                                    chunk["usage"] = serde_json::to_value(u).unwrap();
                                }
                                format!("data: {chunk}\n\n")
                            };
                            assert_eq!(String::from_utf8(got).unwrap(), want);
                        }

                        let mut got_r = Vec::new();
                        write_sse_reasoning_delta_into(&mut got_r, meta, piece, first, usage);
                        let mut rdelta = serde_json::Map::new();
                        if first {
                            rdelta.insert("role".into(), serde_json::json!("assistant"));
                        }
                        rdelta.insert("reasoning_content".into(), serde_json::json!(piece));
                        let mut rchunk = serde_json::json!({
                            "id": meta.id,
                            "object": "chat.completion.chunk",
                            "created": meta.created,
                            "model": meta.model,
                            "choices": [{"index": 0, "delta": serde_json::Value::Object(rdelta)}],
                        });
                        if let Some(u) = usage {
                            rchunk["usage"] = serde_json::to_value(u).unwrap();
                        }
                        assert_eq!(
                            String::from_utf8(got_r).unwrap(),
                            format!("data: {rchunk}\n\n")
                        );
                    }
                }
                for &usage in &usages {
                    let mut got_t = Vec::new();
                    write_sse_tool_arguments_into(&mut got_t, meta, 2, piece, usage);
                    let mut tchunk = serde_json::json!({
                        "id": meta.id,
                        "object": "chat.completion.chunk",
                        "created": meta.created,
                        "model": meta.model,
                        "choices": [{
                            "index": 0,
                            "delta": {"tool_calls": [{"index": 2, "function": {"arguments": piece}}]}
                        }],
                    });
                    if let Some(u) = usage {
                        tchunk["usage"] = serde_json::to_value(u).unwrap();
                    }
                    assert_eq!(
                        String::from_utf8(got_t).unwrap(),
                        format!("data: {tchunk}\n\n")
                    );
                }
            }
            let u = ChatUsage::new(1024, 512);
            let mut got_u = Vec::new();
            write_sse_usage(&mut got_u, meta, u).unwrap();
            let uchunk = serde_json::json!({
                "id": meta.id,
                "object": "chat.completion.chunk",
                "created": meta.created,
                "model": meta.model,
                "choices": [],
                "usage": {"prompt_tokens": 1024, "completion_tokens": 512, "total_tokens": 1536},
            });
            assert_eq!(
                String::from_utf8(got_u).unwrap(),
                format!("data: {uchunk}\n\n")
            );
        }
    }

    #[test]
    fn chunk_head_cache_handles_empty_escaped_and_evicted_metas() {
        let cases = [
            ChunkMeta {
                id: String::new(),
                model: String::new(),
                created: 0,
            },
            ChunkMeta {
                id: "chatcmpl-\"quoted\"\n\\1".to_string(),
                model: "model/\"v1\"\\t".to_string(),
                created: 1_764_800_001,
            },
        ];
        // Populate more than CHUNK_HEAD_CACHE_SLOTS entries to exercise slot eviction.
        let mut all: Vec<ChunkMeta> = cases.into_iter().collect();
        for i in 0..(CHUNK_HEAD_CACHE_SLOTS * 2) {
            all.push(ChunkMeta {
                id: format!("chatcmpl-wave-{i:04x}"),
                model: format!("dsv41-rank-{}", i % 4),
                created: 1_764_800_000 + i as u64,
            });
        }
        for pass in 0..2 {
            for meta in &all {
                let mut got = Vec::new();
                write_sse_delta_into(&mut got, "hi", meta, pass == 0, None, None).unwrap();
                let mut delta = serde_json::Map::new();
                if pass == 0 {
                    delta.insert("role".into(), serde_json::json!("assistant"));
                }
                delta.insert("content".into(), serde_json::json!("hi"));
                let want = serde_json::json!({
                    "id": meta.id,
                    "object": "chat.completion.chunk",
                    "created": meta.created,
                    "model": meta.model,
                    "choices": [{"index": 0, "delta": delta}],
                });
                assert_eq!(String::from_utf8(got).unwrap(), format!("data: {want}\n\n"));
            }
        }
    }
}
