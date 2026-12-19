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
    protocols::with_wire_buf(|buf| {
        frame.render_into(buf);
        stream.write_all(buf)?;
        stream.flush()?;
        Ok(())
    })
}

/// Write pre-serialized SSE frame bytes and flush the stream.
pub(crate) fn write_sse_bytes(stream: &mut dyn std::io::Write, bytes: &[u8]) -> Result<()> {
    if !bytes.is_empty() {
        stream.write_all(bytes)?;
        stream.flush()?;
    }
    Ok(())
}

/// Write one `/v1/responses` delta directly through a reusable per-thread
/// buffer without building intermediate `serde_json::Value` / `Vec<SseFrame>`
/// trees.
pub(crate) fn write_responses_delta(
    stream: &mut dyn std::io::Write,
    state: &mut protocols::ResponsesStream,
    delta: &str,
) -> Result<()> {
    protocols::with_wire_buf(|buf| {
        state.write_delta_into(delta, buf);
        if !buf.is_empty() {
            stream.write_all(buf)?;
            stream.flush()?;
        }
        Ok(())
    })
}

/// Write one `/v1/messages` delta directly through a reusable per-thread
/// buffer without building intermediate `serde_json::Value` / `Vec<SseFrame>`
/// trees.
pub(crate) fn write_messages_delta(
    stream: &mut dyn std::io::Write,
    state: &mut protocols::MessagesStream,
    delta: &str,
) -> Result<()> {
    protocols::with_wire_buf(|buf| {
        state.write_delta_into(delta, buf);
        if !buf.is_empty() {
            stream.write_all(buf)?;
            stream.flush()?;
        }
        Ok(())
    })
}

/// Write a decimal `u64` directly into `out` without `serde_json` or
/// `fmt::Write` overhead.
#[inline]
pub(crate) fn write_u64_ascii(out: &mut Vec<u8>, value: u64) {
    protocols::write_u64_ascii(out, value);
}

/// Write a quoted, JSON-escaped string directly into `out` via the shared
/// SWAR scanner and direct escaper, matching `serde_json` byte-for-byte.
#[inline]
fn write_json_str(out: &mut Vec<u8>, s: &str) {
    protocols::write_json_str(out, s);
}

const CHUNK_HEAD_CACHE_SLOTS: usize = 64;
const CHUNK_HEAD_BUCKETS: usize = 1024;
const _: () = assert!(CHUNK_HEAD_CACHE_SLOTS <= u8::MAX as usize + 1);

const INLINE_CHUNK_HEAD_CAP: usize = 384;
const HEAD_KIND_EMPTY: u8 = 0;
const HEAD_KIND_CHAT: u8 = 1;
const HEAD_KIND_COMPLETIONS: u8 = 2;

struct HeapChunkHead {
    id: String,
    model: String,
    head: Vec<u8>,
}

/// Per-lane cached SSE chunk header (`data: {"id":...,"choices":`) avoiding
/// thread-local hash-table lookups, `xxh3_64`, and per-request heap allocations
/// on every published token of multi-lane waves (C8/C32/C64/C128).
pub(crate) struct CachedChunkHead {
    created: u64,
    head_len: u16,
    id_len: u16,
    model_len: u16,
    kind: u8,
    inline: [u8; INLINE_CHUNK_HEAD_CAP],
    overflow: Option<Box<HeapChunkHead>>,
}

impl Default for CachedChunkHead {
    #[inline]
    fn default() -> Self {
        Self {
            created: 0,
            head_len: 0,
            id_len: 0,
            model_len: 0,
            kind: HEAD_KIND_EMPTY,
            inline: [0u8; INLINE_CHUNK_HEAD_CAP],
            overflow: None,
        }
    }
}

impl CachedChunkHead {
    #[inline]
    fn write_with(
        &mut self,
        out: &mut Vec<u8>,
        meta: &ChunkMeta,
        kind: u8,
        append: fn(&mut Vec<u8>, &ChunkMeta),
    ) {
        if self.kind == kind && self.created == meta.created {
            if let Some(heap) = self.overflow.as_deref() {
                if heap.id == meta.id && heap.model == meta.model {
                    out.extend_from_slice(&heap.head);
                    return;
                }
            } else {
                let h = usize::from(self.head_len);
                let i = usize::from(self.id_len);
                let m = usize::from(self.model_len);
                if &self.inline[h..h + i] == meta.id.as_bytes()
                    && &self.inline[h + i..h + i + m] == meta.model.as_bytes()
                {
                    out.extend_from_slice(&self.inline[..h]);
                    return;
                }
            }
        }
        let start = out.len();
        append(out, meta);
        let head = &out[start..];
        let h = head.len();
        let i = meta.id.len();
        let m = meta.model.len();
        if h + i + m <= INLINE_CHUNK_HEAD_CAP {
            self.inline[..h].copy_from_slice(head);
            self.inline[h..h + i].copy_from_slice(meta.id.as_bytes());
            self.inline[h + i..h + i + m].copy_from_slice(meta.model.as_bytes());
            self.head_len = h as u16;
            self.id_len = i as u16;
            self.model_len = m as u16;
            self.overflow = None;
        } else {
            let heap = self.overflow.get_or_insert_with(|| {
                Box::new(HeapChunkHead {
                    id: String::new(),
                    model: String::new(),
                    head: Vec::new(),
                })
            });
            heap.head.clear();
            heap.head.extend_from_slice(head);
            heap.id.clone_from(&meta.id);
            heap.model.clone_from(&meta.model);
            self.head_len = 0;
            self.id_len = 0;
            self.model_len = 0;
        }
        self.created = meta.created;
        self.kind = kind;
    }

    #[inline]
    pub(crate) fn write_chat_head(&mut self, out: &mut Vec<u8>, meta: &ChunkMeta) {
        self.write_with(out, meta, HEAD_KIND_CHAT, append_chat_chunk_head);
    }

    #[inline]
    pub(crate) fn write_completions_head(&mut self, out: &mut Vec<u8>, meta: &ChunkMeta) {
        self.write_with(
            out,
            meta,
            HEAD_KIND_COMPLETIONS,
            append_completions_chunk_head,
        );
    }
}

#[derive(Default)]
struct ChunkHeadSlot {
    id: String,
    model: String,
    created: u64,
    head: Vec<u8>,
}

// A wider index reduces collisions between active streams without retaining
// more IDs, model names or serialized heads. Misses recycle slots in FIFO order.
struct ChunkHeadCache {
    slots: [ChunkHeadSlot; CHUNK_HEAD_CACHE_SLOTS],
    // Hints, not ownership: recycling a slot may leave a stale directory entry.
    directory: [u8; CHUNK_HEAD_BUCKETS],
    next: usize,
    // Most-recently-used slot index: avoids hashing on back-to-back deltas of
    // the same stream (single-lane streaming and MTP burst waves).
    last: u8,
}

thread_local! {
    static CHUNK_HEAD_CACHE: std::cell::RefCell<Option<Box<ChunkHeadCache>>> =
        const { std::cell::RefCell::new(None) };
    static COMPLETIONS_HEAD_CACHE: std::cell::RefCell<ChunkHeadSlot> =
        const { std::cell::RefCell::new(ChunkHeadSlot {
            id: String::new(),
            model: String::new(),
            created: 0,
            head: Vec::new(),
        }) };
}

#[inline]
fn chunk_head_bucket(meta: &ChunkMeta) -> usize {
    let bytes = meta.id.as_bytes();
    // World stamps end in a 16-hex-digit wave and an 8-digit lane. Joins
    // from different waves frequently have lane zero and the same second.
    // Include both counters; slot hits still compare the entire identity.
    let suffix = &bytes[bytes.len().saturating_sub(24)..];
    xxhash_rust::xxh3::xxh3_64(suffix) as usize & (CHUNK_HEAD_BUCKETS - 1)
}

fn append_chat_chunk_head(out: &mut Vec<u8>, meta: &ChunkMeta) {
    out.extend_from_slice(b"data: {\"id\":");
    write_json_str(out, &meta.id);
    out.extend_from_slice(b",\"object\":\"chat.completion.chunk\",\"created\":");
    write_u64_ascii(out, meta.created);
    out.extend_from_slice(b",\"model\":");
    write_json_str(out, &meta.model);
    out.extend_from_slice(b",\"choices\":");
}

fn append_completions_chunk_head(out: &mut Vec<u8>, meta: &ChunkMeta) {
    out.extend_from_slice(b"data: {\"id\":");
    write_json_str(out, &meta.id);
    out.extend_from_slice(b",\"object\":\"text_completion\",\"created\":");
    write_u64_ascii(out, meta.created);
    out.extend_from_slice(b",\"model\":");
    write_json_str(out, &meta.model);
    out.extend_from_slice(b",\"choices\":");
}

#[inline]
fn write_completions_chunk_head(out: &mut Vec<u8>, meta: &ChunkMeta) {
    COMPLETIONS_HEAD_CACHE.with(|cell| {
        let mut slot = cell.borrow_mut();
        if slot.created != meta.created
            || slot.head.is_empty()
            || slot.id != meta.id
            || slot.model != meta.model
        {
            slot.head.clear();
            slot.head.reserve(96 + meta.id.len() + meta.model.len());
            append_completions_chunk_head(&mut slot.head, meta);
            slot.id.clone_from(&meta.id);
            slot.model.clone_from(&meta.model);
            slot.created = meta.created;
        }
        out.extend_from_slice(&slot.head);
    });
}

/// Write the constant `data: {"id":...,"object":"chat.completion.chunk","created":...,"model":...,"choices":`
/// header shared by every chat SSE chunk directly into `out`, reusing a
/// bounded per-thread cache keyed on `(id, model, created)`.
#[inline]
fn write_chat_chunk_head(out: &mut Vec<u8>, meta: &ChunkMeta) {
    CHUNK_HEAD_CACHE.with(|cell| {
        let mut cache = cell.borrow_mut();
        let cache = cache.get_or_insert_with(|| {
            Box::new(ChunkHeadCache {
                slots: std::array::from_fn(|_| ChunkHeadSlot::default()),
                directory: [0; CHUNK_HEAD_BUCKETS],
                next: 0,
                last: 0,
            })
        });
        let last = usize::from(cache.last);
        let mru = &cache.slots[last];
        if mru.created == meta.created
            && !mru.head.is_empty()
            && mru.id == meta.id
            && mru.model == meta.model
        {
            out.extend_from_slice(&mru.head);
            return;
        }
        let bucket = chunk_head_bucket(meta);
        let hint = usize::from(cache.directory[bucket]);
        let slot = &cache.slots[hint];
        let index = if slot.created != meta.created
            || slot.head.is_empty()
            || slot.id != meta.id
            || slot.model != meta.model
        {
            let next = cache.next;
            cache.next = (next + 1) % CHUNK_HEAD_CACHE_SLOTS;
            cache.directory[bucket] = next as u8;
            let slot = &mut cache.slots[next];
            slot.head.clear();
            slot.head.reserve(96 + meta.id.len() + meta.model.len());
            append_chat_chunk_head(&mut slot.head, meta);
            slot.id.clone_from(&meta.id);
            slot.model.clone_from(&meta.model);
            slot.created = meta.created;
            next
        } else {
            hint
        };
        cache.last = index as u8;
        out.extend_from_slice(&cache.slots[index].head);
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

/// Direct JSON writer for streaming logprobs payloads so [`ember_core::logprobs::ChatContentWire`]
/// and [`crate::logprobs_serve::LegacyLogprobsWire`] serialize straight into the
/// SSE frame buffer without `serde` trait dispatch or intermediate DOM trees.
pub(crate) trait LogprobsJson {
    fn write_json_into(&self, out: &mut Vec<u8>);
}

impl<'a, F> LogprobsJson for ember_core::logprobs::ChatContentWire<'a, F>
where
    F: Fn(u32) -> Option<&'a [u8]>,
{
    #[inline]
    fn write_json_into(&self, out: &mut Vec<u8>) {
        ember_core::logprobs::ChatContentWire::write_json_into(self, out);
    }
}

impl<'a, F> LogprobsJson for crate::logprobs_serve::LegacyLogprobsWire<'a, F>
where
    F: Fn(u32) -> Option<&'a [u8]>,
{
    #[inline]
    fn write_json_into(&self, out: &mut Vec<u8>) {
        crate::logprobs_serve::LegacyLogprobsWire::write_json_into(self, out);
    }
}

impl LogprobsJson for serde_json::Value {
    #[inline]
    fn write_json_into(&self, out: &mut Vec<u8>) {
        protocols::write_json_value_into(out, self);
    }
}

/// [`write_sse_delta_with_logprobs_into`] using a caller-owned per-lane
/// [`CachedChunkHead`] instead of the thread-local hash table.
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_sse_delta_with_cached_head_into<L: LogprobsJson>(
    out: &mut Vec<u8>,
    cached: &mut CachedChunkHead,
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
    cached.write_chat_head(out, meta);
    if first {
        out.extend_from_slice(b"[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":");
    } else {
        out.extend_from_slice(b"[{\"index\":0,\"delta\":{\"content\":");
    }
    write_json_str(out, piece);
    out.push(b'}');
    if let Some(lp) = logprobs {
        out.extend_from_slice(b",\"logprobs\":");
        lp.write_json_into(out);
    }
    out.extend_from_slice(b"}]");
    if let Some(u) = usage {
        write_chat_usage_field(out, u);
    }
    out.extend_from_slice(b"}\n\n");
    Ok(())
}

/// [`write_sse_delta_into`] generalized over any direct logprobs JSON writer
/// so streaming lanes can serialize [`ember_core::logprobs::ChatContentWire`]
/// directly without building intermediate `serde_json::Value` DOM trees.
pub(crate) fn write_sse_delta_with_logprobs_into<L: LogprobsJson>(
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
        lp.write_json_into(out);
    }
    out.extend_from_slice(b"}]");
    if let Some(u) = usage {
        write_chat_usage_field(out, u);
    }
    out.extend_from_slice(b"}\n\n");
    Ok(())
}

/// [`write_sse_delta`] generalized over any direct logprobs JSON writer.
pub(crate) fn write_sse_delta_with_logprobs<L: LogprobsJson>(
    stream: &mut dyn std::io::Write,
    piece: &str,
    meta: &ChunkMeta,
    first: bool,
    logprobs: Option<&L>,
    usage: Option<ChatUsage>,
) -> Result<()> {
    protocols::with_wire_buf(|frame| {
        write_sse_delta_with_logprobs_into(frame, piece, meta, first, logprobs, usage)?;
        if frame.is_empty() {
            return Ok(());
        }
        stream.write_all(frame)?;
        stream.flush()?;
        Ok(())
    })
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
#[cfg(test)]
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
    protocols::with_wire_buf(|frame| {
        write_sse_usage_into(frame, meta, usage);
        stream.write_all(frame)?;
        stream.flush()?;
        Ok(())
    })
}

/// Append a usage-only chunk directly to the lane's reusable frame using a
/// caller-owned per-lane [`CachedChunkHead`].
pub(crate) fn write_sse_usage_with_cached_head_into(
    out: &mut Vec<u8>,
    cached: &mut CachedChunkHead,
    meta: &ChunkMeta,
    usage: ChatUsage,
) {
    out.reserve(192 + meta.id.len() + meta.model.len());
    cached.write_chat_head(out, meta);
    out.extend_from_slice(b"[]");
    write_chat_usage_field(out, usage);
    out.extend_from_slice(b"}\n\n");
}

/// Append a usage-only chunk directly to the lane's reusable frame.
pub(crate) fn write_sse_usage_into(out: &mut Vec<u8>, meta: &ChunkMeta, usage: ChatUsage) {
    out.reserve(192 + meta.id.len() + meta.model.len());
    write_chat_chunk_head(out, meta);
    out.extend_from_slice(b"[]");
    write_chat_usage_field(out, usage);
    out.extend_from_slice(b"}\n\n");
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
    protocols::with_wire_buf(|frame| {
        write_sse_reasoning_delta_into(frame, meta, piece, first, usage);
        stream.write_all(frame)?;
        stream.flush()?;
        Ok(())
    })
}

/// [`write_sse_reasoning_delta_into`] using a caller-owned per-lane
/// [`CachedChunkHead`] instead of the thread-local hash table.
pub(crate) fn write_sse_reasoning_delta_with_cached_head_into(
    out: &mut Vec<u8>,
    cached: &mut CachedChunkHead,
    meta: &ChunkMeta,
    piece: &str,
    first: bool,
    usage: Option<ChatUsage>,
) {
    out.reserve(176 + meta.id.len() + meta.model.len() + piece.len());
    cached.write_chat_head(out, meta);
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

/// Append a tool-call begin SSE frame directly into `out` using a caller-owned
/// per-lane [`CachedChunkHead`].
pub(crate) fn write_sse_tool_begin_with_cached_head_into(
    out: &mut Vec<u8>,
    cached: &mut CachedChunkHead,
    meta: &ChunkMeta,
    index: usize,
    id: &str,
    name: &str,
    usage: Option<ChatUsage>,
) {
    out.reserve(224 + meta.id.len() + meta.model.len() + id.len() + name.len());
    cached.write_chat_head(out, meta);
    write_sse_tool_begin_body_into(out, index, id, name, usage);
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
    write_sse_tool_begin_body_into(out, index, id, name, usage);
}

#[inline]
fn write_sse_tool_begin_body_into(
    out: &mut Vec<u8>,
    index: usize,
    id: &str,
    name: &str,
    usage: Option<ChatUsage>,
) {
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

/// Append a tool-call argument delta SSE frame directly into `out` using a
/// caller-owned per-lane [`CachedChunkHead`].
pub(crate) fn write_sse_tool_arguments_with_cached_head_into(
    out: &mut Vec<u8>,
    cached: &mut CachedChunkHead,
    meta: &ChunkMeta,
    index: usize,
    delta: &str,
    usage: Option<ChatUsage>,
) {
    out.reserve(192 + meta.id.len() + meta.model.len() + delta.len());
    cached.write_chat_head(out, meta);
    write_sse_tool_arguments_body_into(out, index, delta, usage);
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
    write_sse_tool_arguments_body_into(out, index, delta, usage);
}

#[inline]
fn write_sse_tool_arguments_body_into(
    out: &mut Vec<u8>,
    index: usize,
    delta: &str,
    usage: Option<ChatUsage>,
) {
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
#[cfg(test)]
pub(crate) fn write_zero_completion_stream(
    stream: &mut dyn std::io::Write,
    plan: &CompletionPlan,
    model: &str,
    prompt_tokens: u64,
) -> Result<()> {
    write_zero_completion_stream_with_timings(stream, plan, model, prompt_tokens, None)
}

/// The whole streamed response for a `max_tokens: 0` request, with optional
/// opt-in server-side `timings` attached to the terminal SSE chunk before
/// `[DONE]`. No device work.
pub(crate) fn write_zero_completion_stream_with_timings(
    stream: &mut dyn std::io::Write,
    plan: &CompletionPlan,
    model: &str,
    prompt_tokens: u64,
    timings: Option<&super::timings::RequestTimings>,
) -> Result<()> {
    let meta = ChunkMeta {
        id: plan.id.clone(),
        model: model.to_string(),
        created: plan.created,
    };
    let usage = protocols::completions_usage(prompt_tokens, 0, 0, 0);
    let echo_usage =
        (plan.request.include_usage && plan.request.continuous_usage_stats).then_some(&usage);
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
                    echo_usage,
                )?;
            }
        }
    }
    write_completions_tail_inner(
        stream,
        &meta,
        &indices,
        "length",
        &usage,
        plan.request.include_usage,
        plan.request.continuous_usage_stats,
        timings.map_or(TimingsArg::None, TimingsArg::Typed),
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
    write_completions_delta_with_logprobs(
        stream,
        meta,
        index,
        text,
        None::<&serde_json::Value>,
        include_usage,
        usage,
    )
}

/// Append one completions choice object and optional usage field after the
/// `choices:` prefix, terminating the SSE frame.
fn append_completions_choice_tail<L: LogprobsJson>(
    out: &mut Vec<u8>,
    index: usize,
    text: &str,
    logprobs: Option<&L>,
    finish_reason: Option<&str>,
    include_usage: bool,
    usage: Option<&serde_json::Value>,
) {
    out.extend_from_slice(b"[{\"index\":");
    write_u64_ascii(out, index as u64);
    out.extend_from_slice(b",\"text\":");
    write_json_str(out, text);
    out.extend_from_slice(b",\"logprobs\":");
    match logprobs {
        Some(lp) => lp.write_json_into(out),
        None => out.extend_from_slice(b"null"),
    }
    out.extend_from_slice(b",\"finish_reason\":");
    match finish_reason {
        Some(reason) => write_json_str(out, reason),
        None => out.extend_from_slice(b"null"),
    }
    out.extend_from_slice(b"}]");
    if include_usage {
        out.extend_from_slice(b",\"usage\":");
        match usage {
            Some(u) => protocols::write_json_value_into(out, u),
            None => out.extend_from_slice(b"null"),
        }
    }
    out.extend_from_slice(b"}\n\n");
}

/// Append a completions delta frame directly into a caller-owned buffer using
/// a per-lane [`CachedChunkHead`], avoiding thread-local buffer copies and
/// single-slot header cache thrashing across concurrent lanes.
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_completions_delta_with_cached_head_into(
    out: &mut Vec<u8>,
    cached: &mut CachedChunkHead,
    meta: &ChunkMeta,
    index: usize,
    text: &str,
    include_usage: bool,
    usage: Option<&serde_json::Value>,
) {
    if text.is_empty() {
        return;
    }
    out.reserve(192 + meta.id.len() + meta.model.len() + text.len());
    cached.write_completions_head(out, meta);
    append_completions_choice_tail(
        out,
        index,
        text,
        None::<&serde_json::Value>,
        None,
        include_usage,
        usage,
    );
}

/// One completions content chunk. A logprob object keeps the chunk alive even
/// when the token publishes no text (a stop-clipped token), so the concatenated
/// stream arrays equal the buffered reply's arrays.
pub(crate) fn write_completions_delta_with_logprobs<L: LogprobsJson>(
    stream: &mut dyn std::io::Write,
    meta: &ChunkMeta,
    index: usize,
    text: &str,
    logprobs: Option<&L>,
    include_usage: bool,
    usage: Option<&serde_json::Value>,
) -> Result<()> {
    if text.is_empty() && logprobs.is_none() {
        return Ok(());
    }
    protocols::with_wire_buf(|frame| {
        frame.reserve(192 + meta.id.len() + meta.model.len() + text.len());
        write_completions_chunk_head(frame, meta);
        append_completions_choice_tail(frame, index, text, logprobs, None, include_usage, usage);
        stream.write_all(frame)?;
        stream.flush()?;
        Ok(())
    })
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
    protocols::with_wire_buf(|frame| {
        frame.reserve(192 + meta.id.len() + meta.model.len() + finish.len());
        write_completions_chunk_head(frame, meta);
        append_completions_choice_tail(
            frame,
            index,
            "",
            None::<&serde_json::Value>,
            Some(finish),
            include_usage,
            continuous_usage_stats.then_some(usage),
        );
        stream.write_all(frame)?;
        stream.flush()?;
        Ok(())
    })
}

#[inline]
fn write_i64_ascii(out: &mut Vec<u8>, value: i64) {
    if value < 0 {
        out.push(b'-');
    }
    write_u64_ascii(out, value.unsigned_abs());
}

#[inline]
fn write_json_f64_into(out: &mut Vec<u8>, value: f64) {
    if value.to_bits() == 0 {
        out.extend_from_slice(b"0.0");
        return;
    }
    if !value.is_finite() {
        out.extend_from_slice(b"null");
        return;
    }
    serde_json::to_writer(&mut *out, &value).expect("finite f64 serializes to Vec");
}

#[inline]
fn write_opt_f64_field(out: &mut Vec<u8>, key_prefix: &[u8], value: Option<f64>) {
    if let Some(v) = value {
        out.extend_from_slice(key_prefix);
        write_json_f64_into(out, v);
    }
}

#[inline]
fn write_finish_reason_str(out: &mut Vec<u8>, finish: &str) {
    match finish {
        "stop" => out.extend_from_slice(b"\"stop\""),
        "length" => out.extend_from_slice(b"\"length\""),
        "tool_calls" => out.extend_from_slice(b"\"tool_calls\""),
        other => write_json_str(out, other),
    }
}

#[inline]
fn write_json_str_or_value(out: &mut Vec<u8>, value: &serde_json::Value) {
    if let serde_json::Value::String(s) = value {
        write_json_str(out, s);
    } else {
        protocols::write_json_value_into(out, value);
    }
}

fn write_buffered_tool_calls_array_into(out: &mut Vec<u8>, calls: &[serde_json::Value]) {
    for (index, call) in calls.iter().enumerate() {
        if index > 0 {
            out.push(b',');
        }
        let call_obj = call.as_object();
        let function = call_obj
            .and_then(|m| m.get("function"))
            .and_then(serde_json::Value::as_object);
        out.extend_from_slice(b"{\"index\":");
        write_u64_ascii(out, index as u64);
        out.extend_from_slice(b",\"id\":");
        write_json_str_or_value(
            out,
            call_obj
                .and_then(|m| m.get("id"))
                .unwrap_or(&serde_json::Value::Null),
        );
        out.extend_from_slice(b",\"type\":\"function\",\"function\":{\"name\":");
        write_json_str_or_value(
            out,
            function
                .and_then(|m| m.get("name"))
                .unwrap_or(&serde_json::Value::Null),
        );
        out.extend_from_slice(b",\"arguments\":");
        write_json_str_or_value(
            out,
            function
                .and_then(|m| m.get("arguments"))
                .unwrap_or(&serde_json::Value::Null),
        );
        out.extend_from_slice(b"}}");
    }
}

/// Serialize [`super::timings::RequestTimings`] directly to compact JSON bytes
/// without constructing an intermediate `serde_json::Value` DOM tree.
pub(crate) fn write_request_timings_into(
    out: &mut Vec<u8>,
    timings: &super::timings::RequestTimings,
) {
    out.extend_from_slice(b"{\"cache_n\":");
    write_u64_ascii(out, timings.cache_n);
    out.extend_from_slice(b",\"prompt_n\":");
    write_u64_ascii(out, timings.prompt_n);
    out.extend_from_slice(b",\"prompt_total_n\":");
    write_u64_ascii(out, timings.prompt_total_n);
    out.extend_from_slice(b",\"predicted_n\":");
    write_u64_ascii(out, timings.predicted_n);
    out.extend_from_slice(b",\"queue_ms\":");
    write_json_f64_into(out, timings.queue_ms);
    out.extend_from_slice(b",\"prompt_ms\":");
    write_json_f64_into(out, timings.prompt_ms);
    write_opt_f64_field(
        out,
        b",\"prompt_per_token_ms\":",
        timings.prompt_per_token_ms,
    );
    write_opt_f64_field(out, b",\"prompt_per_second\":", timings.prompt_per_second);
    out.extend_from_slice(b",\"predicted_ms\":");
    write_json_f64_into(out, timings.predicted_ms);
    write_opt_f64_field(
        out,
        b",\"predicted_per_token_ms\":",
        timings.predicted_per_token_ms,
    );
    write_opt_f64_field(
        out,
        b",\"predicted_per_second\":",
        timings.predicted_per_second,
    );
    write_opt_f64_field(out, b",\"ttft_ms\":", timings.ttft_ms);
    write_opt_f64_field(out, b",\"first_content_ms\":", timings.first_content_ms);
    out.extend_from_slice(b",\"total_ms\":");
    write_json_f64_into(out, timings.total_ms);
    write_opt_f64_field(out, b",\"itl_p50_ms\":", timings.itl_p50_ms);
    write_opt_f64_field(out, b",\"itl_p99_ms\":", timings.itl_p99_ms);
    out.push(b'}');
}

/// Typed zero-DOM counterpart to `protocols::chat_usage(...)` plus optional
/// per-modality prompt token detail counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct TypedChatUsage {
    pub(super) prompt_tokens: u64,
    pub(super) completion_tokens: u64,
    pub(super) cached_tokens: u64,
    pub(super) reasoning_tokens: u64,
    pub(super) image_tokens: usize,
    pub(super) audio_tokens: usize,
}

impl TypedChatUsage {
    #[inline]
    pub(super) fn write_json_into(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(b"{\"prompt_tokens\":");
        write_u64_ascii(out, self.prompt_tokens);
        out.extend_from_slice(b",\"completion_tokens\":");
        write_u64_ascii(out, self.completion_tokens);
        out.extend_from_slice(b",\"total_tokens\":");
        write_u64_ascii(out, self.prompt_tokens + self.completion_tokens);
        out.extend_from_slice(b",\"prompt_tokens_details\":{\"cached_tokens\":");
        write_u64_ascii(out, self.cached_tokens);
        if self.image_tokens > 0 {
            out.extend_from_slice(b",\"image_tokens\":");
            write_u64_ascii(out, self.image_tokens as u64);
        }
        if self.audio_tokens > 0 {
            out.extend_from_slice(b",\"audio_tokens\":");
            write_u64_ascii(out, self.audio_tokens as u64);
        }
        out.extend_from_slice(b"},\"prompt_cache_hit_tokens\":");
        write_u64_ascii(out, self.cached_tokens);
        out.extend_from_slice(b",\"prompt_cache_miss_tokens\":");
        write_u64_ascii(out, self.prompt_tokens.saturating_sub(self.cached_tokens));
        out.extend_from_slice(b",\"completion_tokens_details\":{\"reasoning_tokens\":");
        write_u64_ascii(out, self.reasoning_tokens);
        out.extend_from_slice(b"}}");
    }
}

/// Typed `ember.session_cache` metadata for direct JSON wire serialization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct TypedSessionCache {
    pub(super) effective: bool,
    pub(super) block_tokens: usize,
    pub(super) hit_tokens: usize,
    pub(super) matched_blocks: usize,
}

/// Typed `ember` response metadata shared as the single source of truth by
/// both the zero-DOM streaming tail serializer and the buffered DOM reply
/// builder.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct TypedEmberMeta {
    pub(super) replay_seconds: f64,
    pub(super) contract_stage: bool,
    pub(super) cached_tokens: usize,
    pub(super) snapshot_slot: i64,
    pub(super) session_cache: Option<TypedSessionCache>,
    pub(super) ttft_ms: Option<f64>,
    pub(super) prefix: Option<super::PrefixDecisionView>,
}

impl TypedEmberMeta {
    #[inline]
    pub(super) fn from_parts(
        serving: &super::Serving,
        resume: &crate::contract_stage::Resume,
        elapsed: f64,
    ) -> Self {
        let session_cache = (serving.session_cache && serving.contract).then(|| {
            let block = serving.page_tokens.max(1);
            let effective = serving
                .prefix_boot
                .as_ref()
                .is_some_and(super::PrefixBoot::complete);
            TypedSessionCache {
                effective,
                block_tokens: block,
                hit_tokens: resume.prefix_len,
                matched_blocks: resume.prefix_len / block,
            }
        });
        Self {
            replay_seconds: elapsed,
            contract_stage: serving.contract,
            cached_tokens: resume.prefix_len,
            snapshot_slot: resume.snapshot_slot,
            session_cache,
            ttft_ms: None,
            prefix: None,
        }
    }

    pub(super) fn write_json_with_itl_into(
        &self,
        out: &mut Vec<u8>,
        media: &crate::modality::MediaSpans,
        finish_detail: Option<&str>,
        itl_ms: &[f64],
    ) {
        out.extend_from_slice(b"{\"replay_seconds\":");
        write_json_f64_into(out, self.replay_seconds);
        if self.contract_stage {
            out.extend_from_slice(b",\"stage\":\"contract\",\"cached_tokens\":");
        } else {
            out.extend_from_slice(b",\"stage\":\"template\",\"cached_tokens\":");
        }
        write_u64_ascii(out, self.cached_tokens as u64);
        out.extend_from_slice(b",\"snapshot_slot\":");
        write_i64_ascii(out, self.snapshot_slot);
        if let Some(sc) = self.session_cache {
            out.extend_from_slice(if sc.effective {
                b",\"session_cache\":{\"enabled\":true,\"effective\":true,\"block_tokens\":"
            } else {
                b",\"session_cache\":{\"enabled\":true,\"effective\":false,\"block_tokens\":"
            });
            write_u64_ascii(out, sc.block_tokens as u64);
            out.extend_from_slice(b",\"hit_tokens\":");
            write_u64_ascii(out, sc.hit_tokens as u64);
            out.extend_from_slice(b",\"matched_blocks\":");
            write_u64_ascii(out, sc.matched_blocks as u64);
            out.push(b'}');
        }
        if !media.is_empty() {
            out.extend_from_slice(b",\"prompt_tokens_by_modality\":{\"text\":");
            write_u64_ascii(out, media.text_tokens as u64);
            out.extend_from_slice(b",\"image\":");
            write_u64_ascii(out, media.image_tokens as u64);
            out.extend_from_slice(b",\"audio\":");
            write_u64_ascii(out, media.audio_tokens as u64);
            out.extend_from_slice(b"},\"spans\":[");
            for (idx, span) in media.spans.iter().enumerate() {
                if idx > 0 {
                    out.push(b',');
                }
                out.extend_from_slice(b"{\"modality\":\"");
                out.extend_from_slice(span.modality.as_str().as_bytes());
                out.extend_from_slice(b"\",\"index\":");
                write_u64_ascii(out, span.index as u64);
                out.extend_from_slice(b",\"start\":");
                write_u64_ascii(out, span.start as u64);
                out.extend_from_slice(b",\"end\":");
                write_u64_ascii(out, span.end as u64);
                out.extend_from_slice(b",\"feature_offset\":");
                write_u64_ascii(out, span.feature_offset as u64);
                out.extend_from_slice(b",\"tokens\":");
                write_u64_ascii(out, span.tokens as u64);
                out.push(b'}');
            }
            out.push(b']');
        }
        if let Some(detail) = finish_detail {
            out.extend_from_slice(b",\"finish_detail\":");
            write_json_str(out, detail);
        }
        if let Some(ttft_ms) = self.ttft_ms {
            out.extend_from_slice(b",\"ttft_ms\":");
            write_json_f64_into(out, ttft_ms);
        }
        if !itl_ms.is_empty() {
            out.extend_from_slice(b",\"itl_ms\":[");
            for (idx, &v) in itl_ms.iter().enumerate() {
                if idx > 0 {
                    out.push(b',');
                }
                write_json_f64_into(out, v);
            }
            out.push(b']');
        }
        if let Some(view) = self.prefix {
            out.extend_from_slice(b",\"prefix\":{\"decision\":");
            write_json_str(out, view.decision);
            out.extend_from_slice(b",\"reason\":");
            write_json_str(out, view.reason);
            out.push(b'}');
        }
        out.push(b'}');
    }

    pub(super) fn to_json_value(self, media: &crate::modality::MediaSpans) -> serde_json::Value {
        use serde_json::{Map, Value};
        let cap = 4
            + usize::from(self.session_cache.is_some())
            + 2 * usize::from(!media.is_empty())
            + usize::from(self.ttft_ms.is_some())
            + usize::from(self.prefix.is_some());
        let mut ember_map = Map::with_capacity(cap);
        ember_map.insert("replay_seconds".into(), Value::from(self.replay_seconds));
        ember_map.insert(
            "stage".into(),
            Value::from(if self.contract_stage {
                "contract"
            } else {
                "template"
            }),
        );
        ember_map.insert("cached_tokens".into(), Value::from(self.cached_tokens));
        ember_map.insert("snapshot_slot".into(), Value::from(self.snapshot_slot));
        if let Some(sc) = self.session_cache {
            let mut sc_map = Map::with_capacity(5);
            sc_map.insert("enabled".into(), Value::from(true));
            sc_map.insert("effective".into(), Value::from(sc.effective));
            sc_map.insert("block_tokens".into(), Value::from(sc.block_tokens));
            sc_map.insert("hit_tokens".into(), Value::from(sc.hit_tokens));
            sc_map.insert("matched_blocks".into(), Value::from(sc.matched_blocks));
            ember_map.insert("session_cache".into(), Value::Object(sc_map));
        }
        if !media.is_empty() {
            let mut mod_map = Map::with_capacity(3);
            mod_map.insert("text".into(), Value::from(media.text_tokens));
            mod_map.insert("image".into(), Value::from(media.image_tokens));
            mod_map.insert("audio".into(), Value::from(media.audio_tokens));
            ember_map.insert("prompt_tokens_by_modality".into(), Value::Object(mod_map));
            ember_map.insert(
                "spans".into(),
                serde_json::to_value(&media.spans).unwrap_or(Value::Null),
            );
        }
        if let Some(ttft_ms) = self.ttft_ms {
            ember_map.insert("ttft_ms".into(), Value::from(ttft_ms));
        }
        if let Some(view) = self.prefix {
            let mut prefix_map = Map::with_capacity(2);
            prefix_map.insert("decision".into(), Value::from(view.decision));
            prefix_map.insert("reason".into(), Value::from(view.reason));
            ember_map.insert("prefix".into(), Value::Object(prefix_map));
        }
        Value::Object(ember_map)
    }
}

/// Zero-DOM streaming chat tail produced by [`chat_reply_stream_tail_typed`]
/// and written directly to SSE bytes by [`write_typed_sse_tail_into`].
pub(super) struct TypedStreamTail {
    pub(super) finish_reason: std::borrow::Cow<'static, str>,
    pub(super) has_logprobs: bool,
    pub(super) buffered_tool_calls: Option<Vec<serde_json::Value>>,
    pub(super) usage: TypedChatUsage,
    pub(super) ember: Option<TypedEmberMeta>,
    pub(super) finish_detail: Option<&'static str>,
    pub(super) anomaly: Option<ember_core::tool_parser::NativeAnomaly>,
    pub(super) stopped_by_string: bool,
    pub(super) tool_calls_count: u32,
    pub(super) frame_markers: u32,
}

/// Zero-DOM streaming variant of `chat_reply_wire_streamed` for streaming chat
/// replies whose deltas and role frame have already been published: skips all
/// `serde_json::Value` DOM construction for `choices`, `usage`, and `ember`
/// and returns a typed [`TypedStreamTail`] ready for direct SSE serialization
/// via [`write_typed_sse_tail_into`].
#[allow(clippy::too_many_arguments)]
pub(super) fn chat_reply_stream_tail_typed(
    serving: &super::Serving,
    tokenizer: &ember_core::Tokenizer,
    req: &serde_json::Value,
    id: &str,
    stamp: &RequestStamp,
    ids: &[u32],
    out: &[u32],
    resume: &crate::contract_stage::Resume,
    stopped_by_id: bool,
    eos: super::EosPolicy,
    generated: usize,
    logprob_request: Option<&crate::logprobs_serve::ChatLogprobRequest>,
    logprob_entries: &[ember_core::logprobs::TokenLogprob],
    elapsed: f64,
    media: &crate::modality::MediaSpans,
    native_config: Option<std::sync::Arc<ember_core::tool_parser::ParserConfig>>,
    reasoning_expected: bool,
    streamed: Option<super::chat::StreamedFinish<'_>>,
    tail: super::chat::StreamTailMode,
) -> Result<TypedStreamTail> {
    let owned_stops;
    let stops: &[String] = match streamed.as_ref().and_then(|s| s.cached_stops) {
        Some(cached) => cached,
        None => {
            owned_stops = super::stop_strings(req);
            &owned_stops
        }
    };
    let mut projection = super::chat::project_chat_choice_with_streamed(
        serving,
        tokenizer,
        req,
        id,
        stamp,
        out,
        stopped_by_id,
        logprob_request,
        logprob_entries,
        true,
        stops,
        native_config,
        reasoning_expected,
        streamed,
        Some(tail),
    )?;
    let has_logprobs = projection.has_logprobs();
    let completion_tokens = super::chat::chat_completion_tokens(eos, out.len(), generated);
    let buffered_tool_calls = if tail.tool_streamed {
        None
    } else {
        match projection
            .message
            .get_mut("tool_calls")
            .map(serde_json::Value::take)
        {
            Some(serde_json::Value::Array(calls)) => Some(calls),
            _ => None,
        }
    };
    Ok(TypedStreamTail {
        finish_reason: projection.finish,
        has_logprobs,
        buffered_tool_calls,
        usage: TypedChatUsage {
            prompt_tokens: ids.len() as u64,
            completion_tokens: completion_tokens as u64,
            cached_tokens: resume.prefix_len as u64,
            reasoning_tokens: projection.reasoning_tokens,
            image_tokens: media.image_tokens,
            audio_tokens: media.audio_tokens,
        },
        ember: tail
            .include_usage
            .then(|| TypedEmberMeta::from_parts(serving, resume, elapsed)),
        finish_detail: None,
        anomaly: projection.anomaly,
        stopped_by_string: projection.stopped_by_string,
        tool_calls_count: projection.tool_calls_count,
        frame_markers: projection.frame_markers,
    })
}

fn write_tail_suffix(
    out: &mut Vec<u8>,
    ember_finish_detail: Option<&str>,
    usage: Option<ChatUsage>,
) {
    if let Some(detail) = ember_finish_detail {
        out.extend_from_slice(b",\"ember\":{\"finish_detail\":");
        write_json_str(out, detail);
        out.push(b'}');
    }
    if let Some(usage) = usage {
        write_chat_usage_field(out, usage);
    }
    out.extend_from_slice(b"}\n\n");
}

enum TimingsArg<'a> {
    None,
    Value(&'a serde_json::Value),
    Typed(&'a super::timings::RequestTimings),
}

impl TimingsArg<'_> {
    #[inline]
    fn is_some(&self) -> bool {
        !matches!(self, Self::None)
    }

    #[inline]
    fn write_json_into(&self, out: &mut Vec<u8>) {
        match self {
            Self::None => {}
            Self::Value(v) => protocols::write_json_value_into(out, v),
            Self::Typed(t) => write_request_timings_into(out, t),
        }
    }
}

/// The completions stream terminator: a final choice chunk carrying
/// `finish_reason`, then the usage chunk only when asked for, then `[DONE]`.
#[cfg(test)]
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
    write_completions_tail_inner(
        stream,
        meta,
        indices,
        finish,
        usage,
        include_usage,
        continuous_usage_stats,
        TimingsArg::None,
    );
}

/// The completions stream terminator, attaching an opt-in `"timings"` object on
/// the terminal usage chunk (or a dedicated terminal timings chunk when
/// `include_usage` is false). Byte-identical to the default stream when
/// `timings` is `None`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_completions_tail_with_timings(
    stream: &mut dyn std::io::Write,
    meta: &ChunkMeta,
    indices: &[usize],
    finish: &str,
    usage: &serde_json::Value,
    include_usage: bool,
    continuous_usage_stats: bool,
    timings: Option<&serde_json::Value>,
) {
    let timings_arg = match timings.filter(|v| !v.is_null()) {
        Some(v) => TimingsArg::Value(v),
        None => TimingsArg::None,
    };
    write_completions_tail_inner(
        stream,
        meta,
        indices,
        finish,
        usage,
        include_usage,
        continuous_usage_stats,
        timings_arg,
    );
}

#[allow(clippy::too_many_arguments)]
fn write_completions_tail_inner(
    stream: &mut dyn std::io::Write,
    meta: &ChunkMeta,
    indices: &[usize],
    finish: &str,
    usage: &serde_json::Value,
    include_usage: bool,
    continuous_usage_stats: bool,
    timings: TimingsArg<'_>,
) {
    protocols::with_wire_buf(|out| {
        out.reserve(256 * indices.len().max(1) + 256);
        let chunk_usage = continuous_usage_stats.then_some(usage);
        let mut head: Option<std::ops::Range<usize>> = None;
        for &index in indices {
            if let Some(ref range) = head {
                out.extend_from_within(range.clone());
            } else {
                let start = out.len();
                write_completions_chunk_head(out, meta);
                head = Some(start..out.len());
            }
            append_completions_choice_tail(
                out,
                index,
                "",
                None::<&serde_json::Value>,
                Some(finish),
                include_usage,
                chunk_usage,
            );
        }
        if include_usage {
            if let Some(range) = head {
                out.extend_from_within(range);
            } else {
                write_completions_chunk_head(out, meta);
            }
            out.extend_from_slice(b"[],\"usage\":");
            protocols::write_json_value_into(out, usage);
            if timings.is_some() {
                out.extend_from_slice(b",\"timings\":");
                timings.write_json_into(out);
            }
            out.extend_from_slice(b"}\n\n");
        } else if timings.is_some() {
            if let Some(range) = head {
                out.extend_from_within(range);
            } else {
                write_completions_chunk_head(out, meta);
            }
            out.extend_from_slice(b"[],\"timings\":");
            timings.write_json_into(out);
            out.extend_from_slice(b"}\n\n");
        }
        out.extend_from_slice(b"data: [DONE]\n\n");
        if stream.write_all(out).and_then(|()| stream.flush()).is_err() {
            serve_err!("[  warn  ] client hung up before the final completion chunks");
        }
    });
}

/// Append a zero-DOM typed chat SSE tail directly into `out`, leaving `[DONE]`
/// to the caller. Byte-for-byte identical to [`write_sse_tail_into`] over the
/// equivalent `serde_json::Value` DOM.
#[allow(clippy::too_many_arguments)]
pub(super) fn write_typed_sse_tail_into(
    out: &mut Vec<u8>,
    tail: &TypedStreamTail,
    media: &crate::modality::MediaSpans,
    meta: &ChunkMeta,
    role_sent: bool,
    include_usage: bool,
    continuous_usage_stats: bool,
    tool_streamed: bool,
    timings: Option<&super::timings::RequestTimings>,
) {
    write_typed_sse_tail_with_itl_into(
        out,
        tail,
        media,
        meta,
        role_sent,
        include_usage,
        continuous_usage_stats,
        tool_streamed,
        timings,
        &[],
    );
}

/// Append a zero-DOM typed chat SSE tail (including optional per-token
/// `ember.itl_ms` samples without boxing floats into `serde_json::Value`)
/// directly into `out`, leaving `[DONE]` to the caller. Byte-for-byte identical
/// to [`write_sse_tail_into`] over the equivalent `serde_json::Value` DOM.
#[allow(clippy::too_many_arguments)]
pub(super) fn write_typed_sse_tail_with_itl_into(
    out: &mut Vec<u8>,
    tail: &TypedStreamTail,
    media: &crate::modality::MediaSpans,
    meta: &ChunkMeta,
    role_sent: bool,
    include_usage: bool,
    continuous_usage_stats: bool,
    tool_streamed: bool,
    timings: Option<&super::timings::RequestTimings>,
    itl_ms: &[f64],
) {
    let stream_usage = continuous_usage_stats
        .then(|| ChatUsage::new(tail.usage.prompt_tokens, tail.usage.completion_tokens));
    let est = 160
        + meta.id.len()
        + meta.model.len()
        + if include_usage || timings.is_some() {
            512 + if include_usage {
                itl_ms.len().saturating_mul(10)
            } else {
                0
            }
        } else {
            64
        };
    out.reserve(est);
    let start = out.len();
    write_chat_chunk_head(out, meta);
    let head = start..out.len();
    if !role_sent {
        out.extend_from_slice(b"[{\"index\":0,\"delta\":{\"role\":\"assistant\"");
        if tail.has_logprobs {
            out.extend_from_slice(b"},\"logprobs\":{\"content\":[]}}]");
        } else {
            out.extend_from_slice(b"}}]");
        }
        write_tail_suffix(out, None, stream_usage);
        out.extend_from_within(head.clone());
    }
    if let Some(calls) = tail
        .buffered_tool_calls
        .as_deref()
        .filter(|_| !tool_streamed)
    {
        out.extend_from_slice(b"[{\"index\":0,\"delta\":{\"tool_calls\":[");
        write_buffered_tool_calls_array_into(out, calls);
        out.extend_from_slice(b"]}}]");
        write_tail_suffix(out, None, stream_usage);
        out.extend_from_within(head.clone());
    }
    out.extend_from_slice(b"[{\"index\":0,\"delta\":{},\"finish_reason\":");
    write_finish_reason_str(out, &tail.finish_reason);
    if tail.has_logprobs {
        out.extend_from_slice(b",\"logprobs\":{\"content\":[]}}]");
    } else {
        out.extend_from_slice(b"}]");
    }
    write_tail_suffix(out, tail.finish_detail, stream_usage);
    if include_usage {
        out.extend_from_within(head);
        out.extend_from_slice(b"[],\"usage\":");
        tail.usage.write_json_into(out);
        out.extend_from_slice(b",\"ember\":");
        if let Some(ref ember) = tail.ember {
            ember.write_json_with_itl_into(out, media, tail.finish_detail, itl_ms);
        } else if let Some(detail) = tail.finish_detail {
            out.extend_from_slice(b"{\"finish_detail\":");
            write_json_str(out, detail);
            out.push(b'}');
        } else {
            out.extend_from_slice(b"{}");
        }
        if let Some(t) = timings {
            out.extend_from_slice(b",\"timings\":");
            write_request_timings_into(out, t);
        }
        out.extend_from_slice(b"}\n\n");
    } else if let Some(t) = timings {
        out.extend_from_within(head);
        out.extend_from_slice(b"[],\"timings\":");
        write_request_timings_into(out, t);
        out.extend_from_slice(b"}\n\n");
    }
}

/// Write a zero-DOM typed chat SSE tail and the `[DONE]` sentinel in a single
/// buffered write and flush.
#[allow(clippy::too_many_arguments)]
pub(super) fn write_typed_sse_tail_and_done(
    stream: &mut dyn std::io::Write,
    tail: &TypedStreamTail,
    media: &crate::modality::MediaSpans,
    meta: &ChunkMeta,
    role_sent: bool,
    include_usage: bool,
    continuous_usage_stats: bool,
    tool_streamed: bool,
    timings: Option<&super::timings::RequestTimings>,
) {
    protocols::with_wire_buf(|out| {
        write_typed_sse_tail_into(
            out,
            tail,
            media,
            meta,
            role_sent,
            include_usage,
            continuous_usage_stats,
            tool_streamed,
            timings,
        );
        out.extend_from_slice(b"data: [DONE]\n\n");
        if stream.write_all(out).and_then(|()| stream.flush()).is_err() {
            serve_err!("[  warn  ] client hung up before the final chunks");
        }
    });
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
    protocols::with_wire_buf(|out| {
        out.reserve(512);
        write_sse_tail_into(
            out,
            resp,
            meta,
            role_sent,
            include_usage,
            continuous_usage_stats,
            tool_streamed,
        );
        if stream.write_all(out).and_then(|()| stream.flush()).is_err() {
            serve_err!("[  warn  ] client hung up before the final chunks");
        }
    });
}

/// Append the chat tail to the batch lane's frame, leaving `[DONE]` to the caller.
pub(super) fn write_sse_tail_into(
    out: &mut Vec<u8>,
    resp: &serde_json::Value,
    meta: &ChunkMeta,
    role_sent: bool,
    include_usage: bool,
    continuous_usage_stats: bool,
    tool_streamed: bool,
) {
    let resp_obj = resp.as_object();
    let usage_val = resp_obj.and_then(|m| m.get("usage"));
    let ember_val = resp_obj.and_then(|m| m.get("ember"));
    let choice0_obj = resp_obj
        .and_then(|m| m.get("choices"))
        .and_then(serde_json::Value::as_array)
        .and_then(|a| a.first())
        .and_then(serde_json::Value::as_object);
    let stream_usage = continuous_usage_stats.then(|| {
        let u = usage_val.and_then(serde_json::Value::as_object);
        ChatUsage::new(
            u.and_then(|m| m.get("prompt_tokens"))
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(0),
            u.and_then(|m| m.get("completion_tokens"))
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(0),
        )
    });
    let finish = choice0_obj
        .and_then(|m| m.get("finish_reason"))
        .unwrap_or(&serde_json::Value::Null);
    let has_logprobs = choice0_obj
        .and_then(|m| m.get("logprobs"))
        .is_some_and(|v| !v.is_null());
    let timings = resp_obj
        .and_then(|m| m.get("timings"))
        .filter(|v| !v.is_null());
    out.reserve(
        160 + meta.id.len()
            + meta.model.len()
            + if include_usage || timings.is_some() {
                512
            } else {
                64
            },
    );
    // Every frame in this tail has the same escaped metadata, up to its choices.
    let start = out.len();
    write_chat_chunk_head(out, meta);
    let head = start..out.len();
    if !role_sent {
        // An empty completion never emitted a content delta, so the role chunk
        // never went out; a client reading the stream should not have to infer
        // the speaker from the absence of one. A tool-constrained answer that
        // was cut by `max_tokens` never parsed as a call, so its partial text
        // is answer content here: the buffered reply carries the same bytes and
        // the stream must not silently drop them.
        let tail_text = choice0_obj
            .and_then(|m| m.get("text"))
            .and_then(serde_json::Value::as_str)
            .unwrap_or("");
        out.extend_from_slice(b"[{\"index\":0,\"delta\":{\"role\":\"assistant\"");
        if !tail_text.is_empty() {
            out.extend_from_slice(b",\"content\":");
            write_json_str(out, tail_text);
        }
        if has_logprobs {
            out.extend_from_slice(b"},\"logprobs\":{\"content\":[]}}]");
        } else {
            out.extend_from_slice(b"}}]");
        }
        write_tail_suffix(out, None, stream_usage);
        out.extend_from_within(head.clone());
    }
    // A tool reply buffers its one call in the message; the stream carries it
    // as a single terminal `tool_calls` delta before the finish chunk. This
    // tail is shared by the batch and both single paths.
    if let Some(calls) = choice0_obj
        .and_then(|m| m.get("message"))
        .and_then(serde_json::Value::as_object)
        .and_then(|m| m.get("tool_calls"))
        .and_then(serde_json::Value::as_array)
        .filter(|_| !tool_streamed)
    {
        out.extend_from_slice(b"[{\"index\":0,\"delta\":{\"tool_calls\":[");
        write_buffered_tool_calls_array_into(out, calls);
        out.extend_from_slice(b"]}}]");
        write_tail_suffix(out, None, stream_usage);
        out.extend_from_within(head.clone());
    }
    // A pooled lane that ended early names the cause on the terminal chunk too:
    // a streaming client without `include_usage` still sees the typed reason.
    let ember_detail = ember_val
        .and_then(serde_json::Value::as_object)
        .and_then(|m| m.get("finish_detail"))
        .and_then(serde_json::Value::as_str);
    out.extend_from_slice(b"[{\"index\":0,\"delta\":{},\"finish_reason\":");
    match finish {
        serde_json::Value::String(s) => write_finish_reason_str(out, s),
        other => protocols::write_json_value_into(out, other),
    }
    if has_logprobs {
        out.extend_from_slice(b",\"logprobs\":{\"content\":[]}}]");
    } else {
        out.extend_from_slice(b"}]");
    }
    write_tail_suffix(out, ember_detail, stream_usage);
    if include_usage {
        out.extend_from_within(head);
        out.extend_from_slice(b"[],\"usage\":");
        protocols::write_json_value_into(out, usage_val.unwrap_or(&serde_json::Value::Null));
        out.extend_from_slice(b",\"ember\":");
        protocols::write_json_value_into(out, ember_val.unwrap_or(&serde_json::Value::Null));
        if let Some(timings) = timings {
            out.extend_from_slice(b",\"timings\":");
            protocols::write_json_value_into(out, timings);
        }
        out.extend_from_slice(b"}\n\n");
    } else if let Some(timings) = timings {
        out.extend_from_within(head);
        out.extend_from_slice(b"[],\"timings\":");
        protocols::write_json_value_into(out, timings);
        out.extend_from_slice(b"}\n\n");
    }
}

/// The terminator every streamed completion ends with.
pub(crate) fn write_sse_done(stream: &mut dyn std::io::Write) -> Result<()> {
    stream.write_all(b"data: [DONE]\n\n")?;
    stream.flush()?;
    Ok(())
}

/// Append one chat choice delta (`"content"` or `"reasoning_content"`) carrying
/// an explicit `choice_index` (`n > 1` multi-choice fan-out). The `n == 1` fast
/// path continues to call `write_sse_delta_with_cached_head_into` unchanged.
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_chat_choice_delta_with_cached_head_into(
    out: &mut Vec<u8>,
    cached: &mut CachedChunkHead,
    meta: &ChunkMeta,
    choice_index: usize,
    field: &str,
    piece: &str,
    first: bool,
    usage: Option<ChatUsage>,
) {
    if piece.is_empty() && !first {
        return;
    }
    out.reserve(192 + meta.id.len() + meta.model.len() + field.len() + piece.len());
    cached.write_chat_head(out, meta);
    out.extend_from_slice(b"[{\"index\":");
    write_u64_ascii(out, choice_index as u64);
    if first {
        out.extend_from_slice(b",\"delta\":{\"role\":\"assistant\",");
    } else {
        out.extend_from_slice(b",\"delta\":{");
    }
    write_json_str(out, field);
    out.push(b':');
    write_json_str(out, piece);
    out.extend_from_slice(b"}}]");
    if let Some(u) = usage {
        write_chat_usage_field(out, u);
    }
    out.extend_from_slice(b"}\n\n");
}

/// Append a native tool-call begin SSE frame for an explicit `choice_index`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_chat_choice_tool_begin_with_cached_head_into(
    out: &mut Vec<u8>,
    cached: &mut CachedChunkHead,
    meta: &ChunkMeta,
    choice_index: usize,
    tool_index: usize,
    id: &str,
    name: &str,
    usage: Option<ChatUsage>,
) {
    out.reserve(240 + meta.id.len() + meta.model.len() + id.len() + name.len());
    cached.write_chat_head(out, meta);
    out.extend_from_slice(b"[{\"index\":");
    write_u64_ascii(out, choice_index as u64);
    out.extend_from_slice(b",\"delta\":{\"tool_calls\":[{\"index\":");
    write_u64_ascii(out, tool_index as u64);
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

/// Append a native tool-call argument delta SSE frame for an explicit `choice_index`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_chat_choice_tool_arguments_with_cached_head_into(
    out: &mut Vec<u8>,
    cached: &mut CachedChunkHead,
    meta: &ChunkMeta,
    choice_index: usize,
    tool_index: usize,
    delta: &str,
    usage: Option<ChatUsage>,
) {
    out.reserve(208 + meta.id.len() + meta.model.len() + delta.len());
    cached.write_chat_head(out, meta);
    out.extend_from_slice(b"[{\"index\":");
    write_u64_ascii(out, choice_index as u64);
    out.extend_from_slice(b",\"delta\":{\"tool_calls\":[{\"index\":");
    write_u64_ascii(out, tool_index as u64);
    out.extend_from_slice(b",\"function\":{\"arguments\":");
    write_json_str(out, delta);
    out.extend_from_slice(b"}}]}}]");
    if let Some(u) = usage {
        write_chat_usage_field(out, u);
    }
    out.extend_from_slice(b"}\n\n");
}

/// Append one choice's terminal SSE frames (`role` when empty, optional
/// buffered `tool_calls`, and `finish_reason`) carrying `choice_index`.
/// Leaves the group-level usage chunk and `[DONE]` to
/// [`write_chat_group_stream_end_into`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_chat_choice_finish_into(
    out: &mut Vec<u8>,
    resp: &serde_json::Value,
    meta: &ChunkMeta,
    choice_index: usize,
    role_sent: bool,
    tool_streamed: bool,
    stream_usage: Option<ChatUsage>,
) {
    let resp_obj = resp.as_object();
    let choice0_obj = resp_obj
        .and_then(|m| m.get("choices"))
        .and_then(serde_json::Value::as_array)
        .and_then(|a| a.first())
        .and_then(serde_json::Value::as_object);
    let finish = choice0_obj
        .and_then(|m| m.get("finish_reason"))
        .unwrap_or(&serde_json::Value::Null);
    out.reserve(192 + meta.id.len() + meta.model.len());
    let start = out.len();
    write_chat_chunk_head(out, meta);
    let head = start..out.len();
    if !role_sent {
        let tail_text = choice0_obj
            .and_then(|m| m.get("text"))
            .and_then(serde_json::Value::as_str)
            .unwrap_or("");
        out.extend_from_slice(b"[{\"index\":");
        write_u64_ascii(out, choice_index as u64);
        out.extend_from_slice(b",\"delta\":{\"role\":\"assistant\"");
        if !tail_text.is_empty() {
            out.extend_from_slice(b",\"content\":");
            write_json_str(out, tail_text);
        }
        out.extend_from_slice(b"}}]");
        write_tail_suffix(out, None, stream_usage);
        out.extend_from_within(head.clone());
    }
    if let Some(calls) = choice0_obj
        .and_then(|m| m.get("message"))
        .and_then(serde_json::Value::as_object)
        .and_then(|m| m.get("tool_calls"))
        .and_then(serde_json::Value::as_array)
        .filter(|_| !tool_streamed)
    {
        out.extend_from_slice(b"[{\"index\":");
        write_u64_ascii(out, choice_index as u64);
        out.extend_from_slice(b",\"delta\":{\"tool_calls\":[");
        write_buffered_tool_calls_array_into(out, calls);
        out.extend_from_slice(b"]}}]");
        write_tail_suffix(out, None, stream_usage);
        out.extend_from_within(head.clone());
    }
    let ember_detail = resp_obj
        .and_then(|m| m.get("ember"))
        .and_then(serde_json::Value::as_object)
        .and_then(|m| m.get("finish_detail"))
        .and_then(serde_json::Value::as_str);
    out.extend_from_slice(b"[{\"index\":");
    write_u64_ascii(out, choice_index as u64);
    out.extend_from_slice(b",\"delta\":{},\"finish_reason\":");
    match finish {
        serde_json::Value::String(s) => write_finish_reason_str(out, s),
        other => protocols::write_json_value_into(out, other),
    }
    out.extend_from_slice(b"}]");
    write_tail_suffix(out, ember_detail, stream_usage);
}

/// Write the single terminal usage chunk (when `include_usage`) and `[DONE]`
/// sentinel once all choices of a multi-choice chat stream have finished.
pub(crate) fn write_chat_group_stream_end_into(
    out: &mut Vec<u8>,
    meta: &ChunkMeta,
    usage: &serde_json::Value,
    ember: &serde_json::Value,
    include_usage: bool,
    timings: Option<&super::timings::RequestTimings>,
) {
    if include_usage {
        out.reserve(512 + meta.id.len() + meta.model.len());
        write_chat_chunk_head(out, meta);
        out.extend_from_slice(b"[],\"usage\":");
        protocols::write_json_value_into(out, usage);
        out.extend_from_slice(b",\"ember\":");
        protocols::write_json_value_into(out, ember);
        if let Some(t) = timings {
            out.extend_from_slice(b",\"timings\":");
            write_request_timings_into(out, t);
        }
        out.extend_from_slice(b"}\n\n");
    } else if let Some(t) = timings {
        out.reserve(384 + meta.id.len() + meta.model.len());
        write_chat_chunk_head(out, meta);
        out.extend_from_slice(b"[],\"timings\":");
        write_request_timings_into(out, t);
        out.extend_from_slice(b"}\n\n");
    }
    out.extend_from_slice(b"data: [DONE]\n\n");
}

#[inline]
fn estimate_chat_reply_wire_cap(resp: &serde_json::Value) -> usize {
    let mut cap = 512usize;
    if let Some(choices) = resp.get("choices").and_then(serde_json::Value::as_array) {
        for choice in choices {
            if let Some(text) = choice.get("text").and_then(serde_json::Value::as_str) {
                cap = cap.saturating_add(text.len());
            }
            if let Some(msg) = choice.get("message").and_then(serde_json::Value::as_object) {
                if let Some(c) = msg.get("content").and_then(serde_json::Value::as_str) {
                    cap = cap.saturating_add(c.len());
                }
                if let Some(r) = msg
                    .get("reasoning_content")
                    .and_then(serde_json::Value::as_str)
                {
                    cap = cap.saturating_add(r.len());
                }
                if let Some(calls) = msg.get("tool_calls").and_then(serde_json::Value::as_array) {
                    cap = cap.saturating_add(calls.len().saturating_mul(160));
                }
            }
        }
    }
    cap
}

/// Serialize a buffered chat or completions reply body to compact JSON,
/// optionally streaming `prompt_token_ids` straight from `&[u32]` and/or
/// splicing pre-serialized `choices[0].logprobs` JSON bytes straight onto the
/// wire without materializing a `serde_json::Value` DOM for either field.
///
/// Key ordering is preserved verbatim at both the root object and inside
/// `choices[0]`: when a placeholder `"prompt_token_ids"` or `"logprobs"` key
/// already exists, its replacement stays in its exact `preserve_order` slot.
pub(crate) fn serialize_chat_reply_body_with_logprobs(
    resp: &serde_json::Value,
    prompt_token_ids: Option<&[u32]>,
    choices0_logprobs_json: Option<&[u8]>,
) -> String {
    let base_cap = estimate_chat_reply_wire_cap(resp);
    if prompt_token_ids.is_none() && choices0_logprobs_json.is_none() {
        let mut out = String::with_capacity(base_cap);
        protocols::push_json_value_str(&mut out, resp);
        return out;
    }
    let Some(map) = resp.as_object() else {
        let mut out = String::with_capacity(base_cap);
        protocols::push_json_value_str(&mut out, resp);
        return out;
    };
    const IDS_FIELD: &str = "prompt_token_ids";
    const CHOICES_FIELD: &str = "choices";
    const LOGPROBS_FIELD: &str = "logprobs";
    let cap = prompt_token_ids
        .map_or(0, |ids| ids.len().saturating_mul(7))
        .saturating_add(choices0_logprobs_json.map_or(0, <[u8]>::len))
        .saturating_add(base_cap.max(1024));
    let mut out = Vec::with_capacity(cap);
    out.push(b'{');
    let mut first = true;
    let mut emitted_ids = false;
    let emit_ids = |out: &mut Vec<u8>, first: &mut bool, ids: &[u32]| {
        if !*first {
            out.push(b',');
        }
        *first = false;
        out.extend_from_slice(br#""prompt_token_ids":["#);
        for (idx, &id) in ids.iter().enumerate() {
            if idx > 0 {
                out.push(b',');
            }
            write_u64_ascii(out, u64::from(id));
        }
        out.push(b']');
    };
    for (k, v) in map {
        if let Some(ids) = prompt_token_ids {
            if k == IDS_FIELD {
                if !emitted_ids {
                    emit_ids(&mut out, &mut first, ids);
                    emitted_ids = true;
                }
                continue;
            }
        }
        if let Some(raw_lp) = choices0_logprobs_json {
            if k == CHOICES_FIELD {
                if let Some(arr) = v.as_array() {
                    if let Some(choice0) = arr.first().and_then(serde_json::Value::as_object) {
                        if !first {
                            out.push(b',');
                        }
                        first = false;
                        out.extend_from_slice(br#""choices":[{"#);
                        let mut c_first = true;
                        let mut emitted_lp = false;
                        for (ck, cv) in choice0 {
                            if !c_first {
                                out.push(b',');
                            }
                            c_first = false;
                            if ck == LOGPROBS_FIELD && !emitted_lp {
                                out.extend_from_slice(br#""logprobs":"#);
                                out.extend_from_slice(raw_lp);
                                emitted_lp = true;
                            } else {
                                write_json_str(&mut out, ck);
                                out.push(b':');
                                protocols::write_json_value_into(&mut out, cv);
                            }
                        }
                        if !emitted_lp {
                            if !c_first {
                                out.push(b',');
                            }
                            out.extend_from_slice(br#""logprobs":"#);
                            out.extend_from_slice(raw_lp);
                        }
                        out.push(b'}');
                        for extra in &arr[1..] {
                            out.push(b',');
                            protocols::write_json_value_into(&mut out, extra);
                        }
                        out.push(b']');
                        continue;
                    }
                }
            }
        }
        if !first {
            out.push(b',');
        }
        first = false;
        write_json_str(&mut out, k);
        out.push(b':');
        protocols::write_json_value_into(&mut out, v);
    }
    if let Some(ids) = prompt_token_ids {
        if !emitted_ids {
            emit_ids(&mut out, &mut first, ids);
        }
    }
    out.push(b'}');
    String::from_utf8(out).expect("JSON serialization is valid UTF-8")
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

        // Completions SSE delta with zero-DOM LegacyLogprobsWire vs Value DOM
        let (leg_dom, leg_dom_used) =
            crate::logprobs_serve::legacy_logprobs_value(&entry, 5, opts, &|id| {
                vocab.get(&id).cloned()
            })
            .unwrap();
        let (leg_wire, leg_wire_used) =
            crate::logprobs_serve::legacy_logprobs_wire(&entry, 5, opts, |id| {
                vocab.get(&id).map(Vec::as_slice)
            })
            .unwrap();
        assert_eq!(leg_wire_used, leg_dom_used);
        let mut got_leg = Vec::new();
        let mut want_leg = Vec::new();
        write_completions_delta_with_logprobs(
            &mut got_leg,
            &meta,
            0,
            "hi",
            Some(&leg_wire),
            true,
            None,
        )
        .unwrap();
        write_completions_delta_with_logprobs(
            &mut want_leg,
            &meta,
            0,
            "hi",
            Some(&leg_dom),
            true,
            None,
        )
        .unwrap();
        assert_eq!(got_leg, want_leg);
    }

    #[test]
    fn zero_dom_sse_and_completions_tail_match_json_dom_byte_for_byte() {
        let meta = ChunkMeta {
            id: "chatcmpl-tail-\"parity\"".to_string(),
            model: "dsv41\\test\n模型".to_string(),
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

    #[test]
    fn direct_responses_messages_completions_and_ollama_match_dom_over_escaped_streams() {
        // 1. ResponsesStream text + function argument deltas across multi-digit
        // sequence numbers and special characters in both response id and delta.
        let mut dom_rs = protocols::ResponsesStream::new(
            "resp\"esc\\1",
            1_765_432_100,
            "deepseek-v4.1",
            serde_json::json!({}),
            true,
            protocols::ResponsesToolChoice::Auto,
        );
        let mut wire_rs = dom_rs.clone();
        let mut dom_bytes = Vec::new();
        let mut wire_bytes = Vec::new();
        let deltas = [
            "plain_token ",
            "{\"cmd\":\"rg -n \\\"foo\\\"\\n\",\"flags\":[\"-i\"]}",
            "line1\n\tline2\r\n\x00\x08\x0c\x1f",
            "日本語 café 🦀",
        ];
        for i in 0..120 {
            let piece = deltas[i % deltas.len()];
            for frame in dom_rs.delta(piece) {
                frame.render_into(&mut dom_bytes);
            }
            write_responses_delta(&mut wire_bytes, &mut wire_rs, piece).unwrap();
        }
        assert_eq!(wire_bytes, dom_bytes);

        dom_bytes.clear();
        wire_bytes.clear();
        for frame in dom_rs.begin_function("call_0", "edit_file") {
            frame.render_into(&mut dom_bytes);
        }
        for frame in wire_rs.begin_function("call_0", "edit_file") {
            frame.render_into(&mut wire_bytes);
        }
        for i in 0..40 {
            let piece = deltas[(i + 1) % deltas.len()];
            for frame in dom_rs.function_delta(0, piece) {
                frame.render_into(&mut dom_bytes);
            }
            wire_rs.write_function_delta_into(0, piece, &mut wire_bytes);
        }
        assert_eq!(wire_bytes, dom_bytes);

        // 2. MessagesStream via write_messages_delta across escaped deltas.
        let mut dom_ms = protocols::MessagesStream::new("msg_1", "deepseek-v4.1", 256, 128);
        let mut wire_ms = dom_ms.clone();
        dom_bytes.clear();
        wire_bytes.clear();
        for &piece in &deltas {
            for frame in dom_ms.delta(piece) {
                frame.render_into(&mut dom_bytes);
            }
            write_messages_delta(&mut wire_bytes, &mut wire_ms, piece).unwrap();
        }
        assert_eq!(wire_bytes, dom_bytes);

        // 3. Completions deltas across multiple ChunkMetas (exercises cache switch)
        // and escaped strings.
        let c_metas = [
            ChunkMeta {
                id: "cmpl-aaa".to_string(),
                model: "dsv41".to_string(),
                created: 1_765_000_001,
            },
            ChunkMeta {
                id: "cmpl-\"bbb\"\\n".to_string(),
                model: "dsv41\t\"v2\"".to_string(),
                created: 1_765_000_002,
            },
        ];
        for meta in &c_metas {
            for &piece in &deltas {
                let mut got = Vec::new();
                write_completions_delta_with_logprobs(
                    &mut got,
                    meta,
                    3,
                    piece,
                    None::<&serde_json::Value>,
                    true,
                    None,
                )
                .unwrap();
                let want = protocols::completions_chunk(
                    &meta.id,
                    meta.created,
                    &meta.model,
                    3,
                    piece,
                    None,
                    true,
                    None,
                );
                assert_eq!(String::from_utf8(got).unwrap(), format!("data: {want}\n\n"));
            }
        }
    }

    #[test]
    fn buffered_and_stream_tail_logprobs_wire_matches_dom_byte_for_byte() {
        use crate::logprobs_serve::{ChatLogprobRequest, LogprobHttpError};
        use crate::serve::chat::{
            chat_reply, chat_reply_wire, chat_reply_wire_streamed, StreamTailMode,
        };
        use crate::serve::completion::{
            completion_plan_with_eos_gate, completion_reply_wire_with_logprobs,
            completion_reply_with_logprobs,
        };
        use crate::serve::tests::{char_tokenizer, replay_serving};
        use ember_core::logprobs::{LogprobGeometry, LogprobPlan, TokenLogprob};

        let (tokenizer, ids_map) = char_tokenizer("ab\"hello world\nline2!hi");
        let serving = replay_serving(false, &[], false);
        let stamp =
            crate::serve::RequestStamp::from_headers("x-ember-request-stamp: 67000000.abcdef\r\n");
        let resume = crate::contract_stage::Resume {
            prefix_len: 4,
            prefix_slot: 0,
            snapshot_slot: 1,
            generation: 1,
            page_base: 0,
        };
        let media = crate::modality::MediaSpans::default();
        let prompt = vec![ids_map[&'h'], ids_map[&'i'], ids_map[&'!']];
        let out: Vec<u32> = "hello \"world\"\nline2!"
            .chars()
            .map(|c| ids_map[&c])
            .collect();
        let entries: Vec<TokenLogprob> = out
            .iter()
            .enumerate()
            .map(|(i, &tok)| TokenLogprob {
                token: tok,
                logprob: -0.05 * (i as f32 + 1.0),
                top: vec![
                    (tok, -0.05 * (i as f32 + 1.0)),
                    (ids_map[&'a'], -1.25),
                    (ids_map[&'b'], -2.5),
                    (ids_map[&'"'], -3.125),
                ],
            })
            .collect();

        for return_token_ids in [false, true] {
            for token_ids_mode in [false, true] {
                let req = serde_json::json!({
                    "messages": [{"role": "user", "content": "hi"}],
                    "logprobs": true,
                    "top_logprobs": 4,
                    "return_tokens_as_token_ids": token_ids_mode,
                    "return_token_ids": return_token_ids,
                    "stop": ["!"],
                });
                let lp_req = ChatLogprobRequest {
                    plan: LogprobPlan {
                        top: 4,
                        selection: false,
                    },
                    tokens_as_token_ids: token_ids_mode,
                    logprob_token_ids: Vec::new(),
                };
                let dom = chat_reply(
                    &serving,
                    &tokenizer,
                    &req,
                    "chatcmpl-lp-parity",
                    &stamp,
                    &prompt,
                    &out,
                    &resume,
                    false,
                    crate::serve::EosPolicy::default(),
                    out.len(),
                    Some(&lp_req),
                    &entries,
                    0.125,
                    &media,
                )
                .expect("DOM chat_reply");
                let wire = chat_reply_wire(
                    &serving,
                    &tokenizer,
                    &req,
                    "chatcmpl-lp-parity",
                    &stamp,
                    &prompt,
                    &out,
                    &resume,
                    false,
                    crate::serve::EosPolicy::default(),
                    out.len(),
                    Some(&lp_req),
                    &entries,
                    0.125,
                    &media,
                    None,
                    false,
                )
                .expect("wire chat_reply_wire");
                assert!(wire.deferred_logprobs_json.is_some());
                assert!(
                    !wire.body["choices"][0]["logprobs"].is_null(),
                    "non-null placeholder keeps write_sse_tail_into logprobs marker exact"
                );
                let serialized = serialize_chat_reply_body_with_logprobs(
                    &wire.body,
                    wire.deferred_prompt_token_ids.then_some(prompt.as_slice()),
                    wire.deferred_logprobs_json.as_deref(),
                );
                assert_eq!(
                    serialized,
                    dom.body.to_string(),
                    "buffered chat logprobs wire must match DOM byte-for-byte \
                     (return_token_ids={return_token_ids}, token_ids={token_ids_mode})"
                );

                // Streaming SSE tail with `StreamTailMode` + logprobs must emit
                // identical SSE bytes to `write_sse_tail_into` over the full DOM.
                for include_usage in [false, true] {
                    let tail = chat_reply_wire_streamed(
                        &serving,
                        &tokenizer,
                        &req,
                        "chatcmpl-lp-parity",
                        &stamp,
                        &prompt,
                        &out,
                        &resume,
                        false,
                        crate::serve::EosPolicy::default(),
                        out.len(),
                        Some(&lp_req),
                        &entries,
                        0.125,
                        &media,
                        None,
                        false,
                        None,
                        Some(StreamTailMode {
                            include_usage,
                            tool_streamed: false,
                        }),
                    )
                    .expect("stream tail with logprobs");
                    assert!(tail.deferred_logprobs_json.is_none());
                    let meta = ChunkMeta {
                        id: "chatcmpl-lp-parity".into(),
                        model: serving.model_id.clone(),
                        created: stamp.created(),
                    };
                    let mut dom_sse = Vec::new();
                    let mut tail_sse = Vec::new();
                    write_sse_tail_into(
                        &mut dom_sse,
                        &dom.body,
                        &meta,
                        true,
                        include_usage,
                        false,
                        false,
                    );
                    write_sse_tail_into(
                        &mut tail_sse,
                        &tail.body,
                        &meta,
                        true,
                        include_usage,
                        false,
                        false,
                    );
                    assert_eq!(
                        String::from_utf8(tail_sse).unwrap(),
                        String::from_utf8(dom_sse).unwrap(),
                        "stream tail SSE bytes with logprobs must match DOM byte-for-byte"
                    );
                }
            }
        }

        // Validation errors (NaN logprob, unknown token id) must match identically on
        // buffered wire and streaming StreamTailMode paths.
        let lp_req = ChatLogprobRequest {
            plan: LogprobPlan {
                top: 4,
                selection: false,
            },
            tokens_as_token_ids: false,
            logprob_token_ids: Vec::new(),
        };
        let req =
            serde_json::json!({"messages": [{"role": "user", "content": "hi"}], "logprobs": true});
        let mut nan_entries = entries.clone();
        nan_entries[2].logprob = f32::NAN;
        let dom_err = chat_reply(
            &serving,
            &tokenizer,
            &req,
            "id",
            &stamp,
            &prompt,
            &out,
            &resume,
            false,
            crate::serve::EosPolicy::default(),
            out.len(),
            Some(&lp_req),
            &nan_entries,
            0.0,
            &media,
        )
        .err()
        .expect("DOM must reject NaN")
        .to_string();
        let wire_err = chat_reply_wire(
            &serving,
            &tokenizer,
            &req,
            "id",
            &stamp,
            &prompt,
            &out,
            &resume,
            false,
            crate::serve::EosPolicy::default(),
            out.len(),
            Some(&lp_req),
            &nan_entries,
            0.0,
            &media,
            None,
            false,
        )
        .err()
        .expect("wire must reject NaN")
        .to_string();
        let tail_err = chat_reply_wire_streamed(
            &serving,
            &tokenizer,
            &req,
            "id",
            &stamp,
            &prompt,
            &out,
            &resume,
            false,
            crate::serve::EosPolicy::default(),
            out.len(),
            Some(&lp_req),
            &nan_entries,
            0.0,
            &media,
            None,
            false,
            None,
            Some(StreamTailMode {
                include_usage: false,
                tool_streamed: false,
            }),
        )
        .err()
        .expect("stream tail must reject NaN")
        .to_string();
        assert_eq!(wire_err, dom_err);
        assert_eq!(tail_err, dom_err);

        // Legacy `/v1/completions` buffered wire and streaming validation parity.
        let geom = LogprobGeometry {
            frames: 2,
            lanes: 4,
            positions: 8,
            fields: 3,
            top_k: 4,
            selection_ids: false,
        };
        for token_ids_mode in [false, true] {
            let body = serde_json::json!({
                "prompt": "hi",
                "max_tokens": 32,
                "logprobs": 4,
                "return_tokens_as_token_ids": token_ids_mode,
                "stop": ["!"],
            });
            let plan = completion_plan_with_eos_gate(
                &tokenizer,
                &body,
                true,
                true,
                Some(&geom),
                None,
                false,
            )
            .expect("completion plan");
            let dom_comp = completion_reply_with_logprobs(
                &plan,
                "m",
                &tokenizer,
                &prompt,
                &out,
                &resume,
                false,
                out.len(),
                &entries,
                &[],
            )
            .expect("DOM completion reply");
            let wire_comp = completion_reply_wire_with_logprobs(
                &plan,
                "m",
                &tokenizer,
                &prompt,
                &out,
                &resume,
                false,
                out.len(),
                &entries,
                &[],
                false,
            )
            .expect("wire completion reply");
            assert!(wire_comp.deferred_logprobs_json.is_some());
            let serialized = serialize_chat_reply_body_with_logprobs(
                &wire_comp.body,
                None,
                wire_comp.deferred_logprobs_json.as_deref(),
            );
            assert_eq!(
                serialized,
                dom_comp.to_string(),
                "buffered completion logprobs wire must match DOM byte-for-byte"
            );

            let stream_comp = completion_reply_wire_with_logprobs(
                &plan,
                "m",
                &tokenizer,
                &prompt,
                &out,
                &resume,
                false,
                out.len(),
                &entries,
                &[],
                true,
            )
            .expect("stream completion reply");
            assert!(stream_comp.deferred_logprobs_json.is_none());
            assert_eq!(
                stream_comp.body["choices"][0]["finish_reason"],
                dom_comp["choices"][0]["finish_reason"]
            );
            assert_eq!(stream_comp.body["usage"], dom_comp["usage"]);

            let err_stream = completion_reply_wire_with_logprobs(
                &plan,
                "m",
                &tokenizer,
                &prompt,
                &out,
                &resume,
                false,
                out.len(),
                &nan_entries,
                &[],
                true,
            )
            .err()
            .expect("stream completion must reject NaN");
            assert!(err_stream.downcast_ref::<LogprobHttpError>().is_some());
        }
    }

    #[test]
    fn cached_chunk_head_matches_uncached_writers_byte_for_byte() {
        let metas = [
            ChunkMeta {
                id: "chatcmpl-wave0001-lane0000".to_string(),
                model: "deepseek-v4.1".to_string(),
                created: 1_730_000_001,
            },
            ChunkMeta {
                id: "chatcmpl-wave0001-lane0000".to_string(),
                model: "deepseek-v4.1".to_string(),
                created: 1_730_000_001,
            },
            ChunkMeta {
                id: "chatcmpl-\"quoted\"\\lane".to_string(),
                model: "model/with\nnewline".to_string(),
                created: 1_730_000_002,
            },
            ChunkMeta {
                id: format!("chatcmpl-{}", "x".repeat(220)),
                model: format!("deepseek-v4.1-{}", "m".repeat(220)),
                created: 1_730_000_003,
            },
        ];
        let mut chat_head = CachedChunkHead::default();
        let mut comp_head = CachedChunkHead::default();
        let lp = serde_json::json!({"content": [{"token": "hi", "logprob": -0.25, "bytes": [104, 105], "top_logprobs": []}]});
        let pieces = ["", "hello", " \"world\"\n\t\u{0001}"];
        let usages = [None, Some(ChatUsage::new(12, 34))];

        for (mi, meta) in metas.iter().enumerate() {
            for &first in &[true, false] {
                for piece in pieces {
                    for &usage in &usages {
                        let lp_opt = if mi == 1 && !piece.is_empty() {
                            Some(&lp)
                        } else {
                            None
                        };
                        let mut got = Vec::new();
                        let mut want = Vec::new();
                        write_sse_delta_with_cached_head_into(
                            &mut got,
                            &mut chat_head,
                            piece,
                            meta,
                            first,
                            lp_opt,
                            usage,
                        )
                        .unwrap();
                        write_sse_delta_with_logprobs_into(
                            &mut want, piece, meta, first, lp_opt, usage,
                        )
                        .unwrap();
                        assert_eq!(got, want, "chat delta mismatch mi={mi} first={first}");

                        let mut got_r = Vec::new();
                        let mut want_r = Vec::new();
                        write_sse_reasoning_delta_with_cached_head_into(
                            &mut got_r,
                            &mut chat_head,
                            meta,
                            piece,
                            first,
                            usage,
                        );
                        write_sse_reasoning_delta_into(&mut want_r, meta, piece, first, usage);
                        assert_eq!(got_r, want_r, "reasoning delta mismatch mi={mi}");

                        let usage_json = usage.map(|u| {
                            serde_json::json!({
                                "prompt_tokens": u.prompt_tokens,
                                "completion_tokens": u.completion_tokens,
                                "total_tokens": u.prompt_tokens + u.completion_tokens,
                            })
                        });
                        let include_usage = usage_json.is_some();
                        let mut got_c = Vec::new();
                        let mut want_c = Vec::new();
                        write_completions_delta_with_cached_head_into(
                            &mut got_c,
                            &mut comp_head,
                            meta,
                            mi,
                            piece,
                            include_usage,
                            usage_json.as_ref(),
                        );
                        write_completions_delta_with_logprobs(
                            &mut want_c,
                            meta,
                            mi,
                            piece,
                            None::<&serde_json::Value>,
                            include_usage,
                            usage_json.as_ref(),
                        )
                        .unwrap();
                        assert_eq!(got_c, want_c, "completions delta mismatch mi={mi}");
                    }
                }
            }
            let usage = ChatUsage::new(50, 7 + mi as u64);
            let mut got_u = Vec::new();
            let mut want_u = Vec::new();
            write_sse_usage_with_cached_head_into(&mut got_u, &mut chat_head, meta, usage);
            write_sse_usage_into(&mut want_u, meta, usage);
            assert_eq!(got_u, want_u, "usage chunk mismatch mi={mi}");

            for &usage_opt in &usages {
                let mut got_tb = Vec::new();
                let mut want_tb = Vec::new();
                write_sse_tool_begin_with_cached_head_into(
                    &mut got_tb,
                    &mut chat_head,
                    meta,
                    mi,
                    "call_test_0",
                    "edit_file",
                    usage_opt,
                );
                write_sse_tool_begin_into(
                    &mut want_tb,
                    meta,
                    mi,
                    "call_test_0",
                    "edit_file",
                    usage_opt,
                );
                assert_eq!(got_tb, want_tb, "tool begin mismatch mi={mi}");

                let mut got_ta = Vec::new();
                let mut want_ta = Vec::new();
                write_sse_tool_arguments_with_cached_head_into(
                    &mut got_ta,
                    &mut chat_head,
                    meta,
                    mi,
                    "{\"path\":\"a\\nb\"}",
                    usage_opt,
                );
                write_sse_tool_arguments_into(
                    &mut want_ta,
                    meta,
                    mi,
                    "{\"path\":\"a\\nb\"}",
                    usage_opt,
                );
                assert_eq!(got_ta, want_ta, "tool arguments mismatch mi={mi}");
            }
        }
    }

    #[test]
    fn typed_stream_tail_and_timings_match_dom_byte_for_byte() {
        use crate::logprobs_serve::ChatLogprobRequest;
        use crate::modality::{MediaSpan, MediaSpans, Modality};
        use crate::serve::chat::{
            chat_reply_wire, chat_reply_wire_streamed, StreamTailMode, StreamedFinish,
        };
        use crate::serve::tests::{char_tokenizer, replay_serving};
        use crate::serve::timings::{attach_request_timings, RequestTimings};
        use crate::serve::{
            attach_prefix_decision, EosPolicy, PrefixDecisionView, PublicationState,
        };
        use ember_core::logprobs::{LogprobPlan, TokenLogprob};

        // 1) RequestTimings direct JSON writer matches serde_json::to_value byte-for-byte
        //    across minimal (all Options None), full (all Options Some), and edge floats.
        let minimal_timings = RequestTimings {
            cache_n: 0,
            prompt_n: 12,
            prompt_total_n: 12,
            predicted_n: 0,
            queue_ms: 0.0,
            prompt_ms: -0.0,
            prompt_per_token_ms: None,
            prompt_per_second: None,
            predicted_ms: 0.0,
            predicted_per_token_ms: None,
            predicted_per_second: None,
            ttft_ms: None,
            first_content_ms: None,
            total_ms: 1.5,
            itl_p50_ms: None,
            itl_p99_ms: None,
        };
        let full_timings = RequestTimings {
            cache_n: 1024,
            prompt_n: 256,
            prompt_total_n: 1280,
            predicted_n: 64,
            queue_ms: 0.125,
            prompt_ms: 14.75,
            prompt_per_token_ms: Some(14.75 / 256.0),
            prompt_per_second: Some(256_000.0 / 14.75),
            predicted_ms: 312.5,
            predicted_per_token_ms: Some(312.5 / 63.0),
            predicted_per_second: Some(63_000.0 / 312.5),
            ttft_ms: Some(15.25),
            first_content_ms: Some(28.5),
            total_ms: 327.75,
            itl_p50_ms: Some(4.8),
            itl_p99_ms: Some(7.125),
        };
        let nonfinite_timings = RequestTimings {
            queue_ms: f64::NAN,
            prompt_ms: f64::INFINITY,
            total_ms: f64::NEG_INFINITY,
            ttft_ms: Some(f64::NAN),
            ..minimal_timings.clone()
        };
        for (label, timings) in [
            ("minimal", &minimal_timings),
            ("full", &full_timings),
            ("nonfinite", &nonfinite_timings),
        ] {
            let mut got = Vec::new();
            write_request_timings_into(&mut got, timings);
            let want_val = serde_json::to_value(timings).expect("to_value timings");
            let mut want = Vec::new();
            protocols::write_json_value_into(&mut want, &want_val);
            assert_eq!(
                String::from_utf8(got).unwrap(),
                String::from_utf8(want).unwrap(),
                "RequestTimings parity ({label})"
            );
        }

        // 2) write_chat_group_stream_end_into parity + 0 heap allocs when buffer is pre-sized.
        let meta = ChunkMeta {
            id: "chatcmpl-typed-parity-1".into(),
            model: "deepseek-v4.1".into(),
            created: 1_730_000_042,
        };
        let usage_v = protocols::chat_usage(128, 32, 64, 12);
        let ember_v = serde_json::json!({"replay_seconds": 0.25, "stage": "contract", "cached_tokens": 64, "snapshot_slot": 3});
        for include_usage in [false, true] {
            for timings_opt in [None, Some(&minimal_timings), Some(&full_timings)] {
                let mut got = Vec::with_capacity(2048);
                write_chat_group_stream_end_into(
                    &mut got,
                    &meta,
                    &usage_v,
                    &ember_v,
                    include_usage,
                    timings_opt,
                );
                let mut want = Vec::new();
                let tv = timings_opt.and_then(|t| serde_json::to_value(t).ok());
                if include_usage {
                    append_chat_chunk_head(&mut want, &meta);
                    want.extend_from_slice(b"[],\"usage\":");
                    protocols::write_json_value_into(&mut want, &usage_v);
                    want.extend_from_slice(b",\"ember\":");
                    protocols::write_json_value_into(&mut want, &ember_v);
                    if let Some(ref tv) = tv {
                        want.extend_from_slice(b",\"timings\":");
                        protocols::write_json_value_into(&mut want, tv);
                    }
                    want.extend_from_slice(b"}\n\n");
                } else if let Some(ref tv) = tv {
                    append_chat_chunk_head(&mut want, &meta);
                    want.extend_from_slice(b"[],\"timings\":");
                    protocols::write_json_value_into(&mut want, tv);
                    want.extend_from_slice(b"}\n\n");
                }
                want.extend_from_slice(b"data: [DONE]\n\n");
                assert_eq!(
                    String::from_utf8(got.clone()).unwrap(),
                    String::from_utf8(want).unwrap(),
                    "group stream end parity include_usage={include_usage} timings={}",
                    timings_opt.is_some()
                );
                // Warm head cache: second call into pre-sized buffer must not reallocate.
                got.clear();
                let cap_before = got.capacity();
                write_chat_group_stream_end_into(
                    &mut got,
                    &meta,
                    &usage_v,
                    &ember_v,
                    include_usage,
                    timings_opt,
                );
                assert_eq!(
                    got.capacity(),
                    cap_before,
                    "write_chat_group_stream_end_into must not reallocate pre-sized buffer (include_usage={include_usage})"
                );
            }
        }

        // 3) Full cartesian parity of chat_reply_stream_tail_typed + write_typed_sse_tail_into
        //    vs full DOM chat_reply_wire + write_sse_tail_into.
        let (tokenizer, ids_map) =
            char_tokenizer("ab\"hello world\nline2!</think>final answer STOP tail");
        let encode = |s: &str| -> Vec<u32> { s.chars().map(|c| ids_map[&c]).collect() };
        let prompt = encode("hello world");
        let stamp =
            crate::serve::RequestStamp::from_headers("x-ember-request-stamp: 67000000.abcdef\r\n");
        let plain_req = serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "stop": ["STOP"],
        });
        let lp_req_json = serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "logprobs": true,
            "top_logprobs": 2,
            "stop": ["!"],
        });
        let lp_req = ChatLogprobRequest {
            plan: LogprobPlan {
                top: 2,
                selection: false,
            },
            tokens_as_token_ids: false,
            logprob_token_ids: Vec::new(),
        };
        let empty_media = MediaSpans::default();
        let rich_media = MediaSpans {
            text_tokens: 10,
            image_tokens: 48,
            audio_tokens: 16,
            spans: vec![
                MediaSpan {
                    modality: Modality::Image,
                    index: 0,
                    start: 2,
                    end: 50,
                    feature_offset: 0,
                    tokens: 48,
                },
                MediaSpan {
                    modality: Modality::Audio,
                    index: 1,
                    start: 52,
                    end: 68,
                    feature_offset: 0,
                    tokens: 16,
                },
            ],
        };

        let turns: &[(&str, &str, bool, bool)] = &[
            ("plain_eos", "hello world", true, false),
            ("plain_length", "hello world", false, false),
            ("plain_stop", "final answer STOP tail", false, false),
            ("logprobs", "hello world!", false, true),
        ];

        for &(turn_label, text, stopped_by_id, with_lp) in turns {
            let out = encode(text);
            let entries: Vec<TokenLogprob> = out
                .iter()
                .enumerate()
                .map(|(i, &tok)| TokenLogprob {
                    token: tok,
                    logprob: -0.125 * (i as f32 + 1.0),
                    top: vec![(tok, -0.125 * (i as f32 + 1.0)), (ids_map[&'a'], -1.5)],
                })
                .collect();
            let req = if with_lp { &lp_req_json } else { &plain_req };
            let lp_arg = with_lp.then_some(&lp_req);
            let mut pub_state = PublicationState::default();
            let stops = crate::serve::stop_strings(req);
            pub_state.cached_stops = Some(stops.clone());
            pub_state.visible.ingest(&tokenizer, &out, true).unwrap();
            let ans = pub_state
                .answer
                .update(&tokenizer, &out, pub_state.visible.text(), true)
                .unwrap();
            pub_state
                .stops
                .cut(pub_state.visible.text(), &stops, ans.start);

            for &(contract, session_cache, snap_slot, elapsed) in &[
                (false, false, -1i64, 0.0f64),
                (true, false, 0i64, -0.0f64),
                (true, true, 7i64, 0.125f64),
            ] {
                let mut serving = replay_serving(false, &[], false);
                serving.contract = contract;
                serving.session_cache = session_cache;
                serving.page_tokens = 16;
                let resume = crate::contract_stage::Resume {
                    prefix_len: 32,
                    prefix_slot: 0,
                    snapshot_slot: snap_slot,
                    generation: 1,
                    page_base: 0,
                };
                for (media_label, media) in [("text", &empty_media), ("media", &rich_media)] {
                    let mut dom = chat_reply_wire(
                        &serving,
                        &tokenizer,
                        req,
                        &meta.id,
                        &stamp,
                        &prompt,
                        &out,
                        &resume,
                        stopped_by_id,
                        EosPolicy::default(),
                        out.len(),
                        lp_arg,
                        if with_lp { &entries } else { &[] },
                        elapsed,
                        media,
                        None,
                        false,
                    )
                    .expect("DOM reply");
                    for include_usage in [false, true] {
                        for continuous_usage in [false, true] {
                            for (pfx_label, prefix_view) in [
                                ("none", None),
                                ("hit", Some(PrefixDecisionView::hit())),
                                ("miss", Some(PrefixDecisionView::miss())),
                            ] {
                                for (tim_label, timings_opt) in
                                    [("no_tim", None), ("tim", Some(&full_timings))]
                                {
                                    let mut dom_case = dom.body.clone();
                                    if include_usage {
                                        if let Some(view) = prefix_view {
                                            attach_prefix_decision(&mut dom_case, view);
                                        }
                                    }
                                    if let Some(t) = timings_opt {
                                        attach_request_timings(&mut dom_case, t);
                                    }
                                    let mut typed = chat_reply_stream_tail_typed(
                                        &serving,
                                        &tokenizer,
                                        req,
                                        &meta.id,
                                        &stamp,
                                        &prompt,
                                        &out,
                                        &resume,
                                        stopped_by_id,
                                        EosPolicy::default(),
                                        out.len(),
                                        lp_arg,
                                        if with_lp { &entries } else { &[] },
                                        elapsed,
                                        media,
                                        None,
                                        false,
                                        Some(StreamedFinish {
                                            publication: &pub_state,
                                            native: None,
                                            reasoning_expected: false,
                                            cached_stops: pub_state.cached_stops.as_deref(),
                                        }),
                                        StreamTailMode {
                                            include_usage,
                                            tool_streamed: false,
                                        },
                                    )
                                    .expect("typed stream tail");
                                    if let Some(view) = prefix_view {
                                        if let Some(ref mut ember) = typed.ember {
                                            ember.prefix = Some(view);
                                        }
                                    }
                                    assert_eq!(
                                        typed.usage.reasoning_tokens,
                                        crate::serve_log::reply_reasoning_tokens(&dom.body)
                                    );
                                    assert_eq!(typed.tool_calls_count, 0);
                                    assert_eq!(
                                        typed.finish_reason.as_ref(),
                                        dom.body["choices"][0]["finish_reason"].as_str().unwrap()
                                    );

                                    let mut want_sse = Vec::new();
                                    write_sse_tail_into(
                                        &mut want_sse,
                                        &dom_case,
                                        &meta,
                                        true,
                                        include_usage,
                                        continuous_usage,
                                        false,
                                    );
                                    let mut got_sse = Vec::new();
                                    write_typed_sse_tail_into(
                                        &mut got_sse,
                                        &typed,
                                        media,
                                        &meta,
                                        true,
                                        include_usage,
                                        continuous_usage,
                                        false,
                                        timings_opt,
                                    );
                                    assert_eq!(
                                        String::from_utf8(got_sse).unwrap(),
                                        String::from_utf8(want_sse.clone()).unwrap(),
                                        "typed SSE mismatch turn={turn_label} contract={contract} sc={session_cache} media={media_label} usage={include_usage} cont={continuous_usage} pfx={pfx_label} tim={tim_label}"
                                    );

                                    // Also check `write_typed_sse_tail_and_done` matches `write_sse_tail_into` + `[DONE]`.
                                    let mut got_done = Vec::new();
                                    write_typed_sse_tail_and_done(
                                        &mut got_done,
                                        &typed,
                                        media,
                                        &meta,
                                        true,
                                        include_usage,
                                        continuous_usage,
                                        false,
                                        timings_opt,
                                    );
                                    want_sse.extend_from_slice(b"data: [DONE]\n\n");
                                    assert_eq!(got_done, want_sse);
                                }
                            }
                        }
                    }

                    // Also check StreamTailMode { include_usage: false } DOM trimming parity
                    // (used by publication.rs batch lanes).
                    let light = chat_reply_wire_streamed(
                        &serving,
                        &tokenizer,
                        req,
                        &meta.id,
                        &stamp,
                        &prompt,
                        &out,
                        &resume,
                        stopped_by_id,
                        EosPolicy::default(),
                        out.len(),
                        lp_arg,
                        if with_lp { &entries } else { &[] },
                        elapsed,
                        media,
                        None,
                        false,
                        Some(StreamedFinish {
                            publication: &pub_state,
                            native: None,
                            reasoning_expected: false,
                            cached_stops: pub_state.cached_stops.as_deref(),
                        }),
                        Some(StreamTailMode {
                            include_usage: false,
                            tool_streamed: false,
                        }),
                    )
                    .expect("light stream tail");
                    assert!(
                        light.body["usage"].get("prompt_tokens_details").is_none(),
                        "StreamTailMode(include_usage=false) must omit unused prompt_tokens_details"
                    );
                    assert_eq!(
                        crate::serve_log::reply_reasoning_tokens(&light.body),
                        crate::serve_log::reply_reasoning_tokens(&dom.body)
                    );
                    for continuous_usage in [false, true] {
                        let mut light_sse = Vec::new();
                        let mut dom_sse = Vec::new();
                        write_sse_tail_into(
                            &mut light_sse,
                            &light.body,
                            &meta,
                            true,
                            false,
                            continuous_usage,
                            false,
                        );
                        write_sse_tail_into(
                            &mut dom_sse,
                            &dom.body,
                            &meta,
                            true,
                            false,
                            continuous_usage,
                            false,
                        );
                        assert_eq!(light_sse, dom_sse);
                    }
                    let _ = &mut dom;
                }
            }
        }

        // 4) Zero-DOM structural invariant on warm plain streaming turn (borrowed
        //    finish_reason, no buffered tool calls, no Vec reallocation).
        let mut serving = replay_serving(false, &[], false);
        serving.contract = true;
        serving.session_cache = true;
        serving.page_tokens = 16;
        let out = encode("hello world");
        let resume = crate::contract_stage::Resume {
            prefix_len: 32,
            prefix_slot: 0,
            snapshot_slot: 5,
            generation: 1,
            page_base: 0,
        };
        let mut pub_state = PublicationState::default();
        let stops = crate::serve::stop_strings(&plain_req);
        pub_state.cached_stops = Some(stops.clone());
        pub_state.visible.ingest(&tokenizer, &out, true).unwrap();
        let ans = pub_state
            .answer
            .update(&tokenizer, &out, pub_state.visible.text(), true)
            .unwrap();
        pub_state
            .stops
            .cut(pub_state.visible.text(), &stops, ans.start);
        let mut sse_buf = Vec::with_capacity(2048);
        write_chat_chunk_head(&mut sse_buf, &meta);
        sse_buf.clear();
        for include_usage in [false, true] {
            let mut typed = chat_reply_stream_tail_typed(
                &serving,
                &tokenizer,
                &plain_req,
                &meta.id,
                &stamp,
                &prompt,
                &out,
                &resume,
                true,
                EosPolicy::default(),
                out.len(),
                None,
                &[],
                0.125,
                &rich_media,
                None,
                false,
                Some(StreamedFinish {
                    publication: &pub_state,
                    native: None,
                    reasoning_expected: false,
                    cached_stops: pub_state.cached_stops.as_deref(),
                }),
                StreamTailMode {
                    include_usage,
                    tool_streamed: false,
                },
            )
            .unwrap();
            assert!(
                matches!(typed.finish_reason, std::borrow::Cow::Borrowed("stop")),
                "plain streaming finish_reason must stay Cow::Borrowed"
            );
            assert!(typed.buffered_tool_calls.is_none());
            if let Some(ref mut ember) = typed.ember {
                ember.prefix = Some(PrefixDecisionView::hit());
            }
            sse_buf.clear();
            let cap_before = sse_buf.capacity();
            write_typed_sse_tail_into(
                &mut sse_buf,
                &typed,
                &rich_media,
                &meta,
                true,
                include_usage,
                true,
                false,
                Some(&full_timings),
            );
            assert_eq!(sse_buf.capacity(), cap_before);
            assert!(!sse_buf.is_empty());
        }

        // 5) Buffered tool_calls + finish_detail parity on write_typed_sse_tail_into.
        let buffered_calls = vec![serde_json::json!({
            "id": "call_0_test",
            "type": "function",
            "function": {"name": "read_file", "arguments": "{\"path\":\"a\\nb\"}"}
        })];
        let mut dom_tool = serde_json::json!({
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": null, "tool_calls": buffered_calls},
                "text": "",
                "finish_reason": "tool_calls",
                "logprobs": null
            }],
            "usage": protocols::chat_usage(64, 18, 32, 4),
            "ember": TypedEmberMeta::from_parts(&serving, &resume, 0.25).to_json_value(&empty_media),
        });
        dom_tool["ember"]["finish_detail"] = serde_json::json!("pool_context_limit");
        attach_prefix_decision(&mut dom_tool, PrefixDecisionView::hit());
        attach_request_timings(&mut dom_tool, &full_timings);
        let mut ember_tool = TypedEmberMeta::from_parts(&serving, &resume, 0.25);
        ember_tool.prefix = Some(PrefixDecisionView::hit());
        let typed_tool = TypedStreamTail {
            finish_reason: std::borrow::Cow::Borrowed("tool_calls"),
            has_logprobs: false,
            buffered_tool_calls: Some(buffered_calls),
            usage: TypedChatUsage {
                prompt_tokens: 64,
                completion_tokens: 18,
                cached_tokens: 32,
                reasoning_tokens: 4,
                image_tokens: 0,
                audio_tokens: 0,
            },
            ember: Some(ember_tool),
            finish_detail: Some("pool_context_limit"),
            anomaly: None,
            stopped_by_string: false,
            tool_calls_count: 1,
            frame_markers: 0,
        };
        for tool_streamed in [false, true] {
            for include_usage in [false, true] {
                let mut want = Vec::new();
                let mut got = Vec::new();
                write_sse_tail_into(
                    &mut want,
                    &dom_tool,
                    &meta,
                    true,
                    include_usage,
                    true,
                    tool_streamed,
                );
                write_typed_sse_tail_into(
                    &mut got,
                    &typed_tool,
                    &empty_media,
                    &meta,
                    true,
                    include_usage,
                    true,
                    tool_streamed,
                    Some(&full_timings),
                );
                assert_eq!(
                    String::from_utf8(got).unwrap(),
                    String::from_utf8(want).unwrap(),
                    "buffered tool_calls + finish_detail mismatch streamed={tool_streamed} usage={include_usage}"
                );
            }
        }
    }

    #[test]
    #[ignore = "A/B release benchmark; run with --release --ignored --nocapture"]
    fn bench_stream_tail_and_wire_ab() {
        use crate::modality::{MediaSpan, MediaSpans, Modality};
        use crate::serve::chat::{chat_reply_wire_streamed, StreamTailMode, StreamedFinish};
        use crate::serve::tests::{char_tokenizer, replay_serving};
        use crate::serve::timings::{attach_request_timings, RequestTimings};
        use crate::serve::{
            attach_prefix_decision, EosPolicy, PrefixDecisionView, PublicationState,
        };
        use std::hint::black_box;
        use std::time::Instant;

        let (tokenizer, ids_map) = char_tokenizer("hello world from ember stream tail bench!");
        let encode = |s: &str| -> Vec<u32> { s.chars().map(|c| ids_map[&c]).collect() };
        let prompt = encode("hello world");
        let out = encode("hello world from ember stream tail bench!");
        let req = serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "stop": ["STOP"],
        });
        let stamp =
            crate::serve::RequestStamp::from_headers("x-ember-request-stamp: 67000000.abcdef\r\n");
        let meta = ChunkMeta {
            id: "chatcmpl-bench-wave0001-lane0000".into(),
            model: "deepseek-v4.1".into(),
            created: 1_730_000_042,
        };
        let mut serving = replay_serving(false, &[], false);
        serving.contract = true;
        serving.session_cache = true;
        serving.page_tokens = 128;
        let resume = crate::contract_stage::Resume {
            prefix_len: 1024,
            prefix_slot: 0,
            snapshot_slot: 7,
            generation: 1,
            page_base: 0,
        };
        let empty_media = MediaSpans::default();
        let rich_media = MediaSpans {
            text_tokens: 128,
            image_tokens: 576,
            audio_tokens: 64,
            spans: vec![
                MediaSpan {
                    modality: Modality::Image,
                    index: 0,
                    start: 4,
                    end: 580,
                    feature_offset: 0,
                    tokens: 576,
                },
                MediaSpan {
                    modality: Modality::Audio,
                    index: 1,
                    start: 584,
                    end: 648,
                    feature_offset: 0,
                    tokens: 64,
                },
            ],
        };
        let timings = RequestTimings {
            cache_n: 1024,
            prompt_n: 256,
            prompt_total_n: 1280,
            predicted_n: out.len() as u64,
            queue_ms: 0.125,
            prompt_ms: 14.75,
            prompt_per_token_ms: Some(14.75 / 256.0),
            prompt_per_second: Some(256_000.0 / 14.75),
            predicted_ms: 312.5,
            predicted_per_token_ms: Some(312.5 / 40.0),
            predicted_per_second: Some(40_000.0 / 312.5),
            ttft_ms: Some(15.25),
            first_content_ms: Some(28.5),
            total_ms: 327.75,
            itl_p50_ms: Some(4.8),
            itl_p99_ms: Some(7.125),
        };
        let mut pub_state = PublicationState::default();
        let stops = crate::serve::stop_strings(&req);
        pub_state.cached_stops = Some(stops.clone());
        pub_state.visible.ingest(&tokenizer, &out, true).unwrap();
        let ans = pub_state
            .answer
            .update(&tokenizer, &out, pub_state.visible.text(), true)
            .unwrap();
        pub_state
            .stops
            .cut(pub_state.visible.text(), &stops, ans.start);

        let iters = 20_000usize;
        let rounds = 5usize;
        let mut buf_a = Vec::with_capacity(2048);
        let mut buf_b = Vec::with_capacity(2048);
        // Warm chunk-head cache before measuring steady-state streaming completions.
        write_chat_chunk_head(&mut buf_a, &meta);
        buf_a.clear();

        let cases: &[(&str, bool, bool, bool, &MediaSpans)] = &[
            ("stream_tail_minimal", false, false, false, &empty_media),
            ("stream_tail_usage_sc_pfx", true, true, false, &empty_media),
            (
                "stream_tail_full_usage_timings_media",
                true,
                true,
                true,
                &rich_media,
            ),
        ];

        for &(name, include_usage, with_pfx, with_timings, media) in cases {
            let run_dom = |out_buf: &mut Vec<u8>| {
                let mut reply = chat_reply_wire_streamed(
                    &serving,
                    &tokenizer,
                    &req,
                    &meta.id,
                    &stamp,
                    &prompt,
                    &out,
                    &resume,
                    true,
                    EosPolicy::default(),
                    out.len(),
                    None,
                    &[],
                    0.125,
                    media,
                    None,
                    false,
                    Some(StreamedFinish {
                        publication: &pub_state,
                        native: None,
                        reasoning_expected: false,
                        cached_stops: pub_state.cached_stops.as_deref(),
                    }),
                    Some(StreamTailMode {
                        include_usage,
                        tool_streamed: false,
                    }),
                )
                .unwrap();
                if include_usage && with_pfx {
                    attach_prefix_decision(&mut reply.body, PrefixDecisionView::hit());
                }
                if with_timings {
                    attach_request_timings(&mut reply.body, &timings);
                }
                out_buf.clear();
                write_sse_tail_into(
                    out_buf,
                    &reply.body,
                    &meta,
                    true,
                    include_usage,
                    false,
                    false,
                );
            };
            let run_typed = |out_buf: &mut Vec<u8>| {
                let mut tail = chat_reply_stream_tail_typed(
                    &serving,
                    &tokenizer,
                    &req,
                    &meta.id,
                    &stamp,
                    &prompt,
                    &out,
                    &resume,
                    true,
                    EosPolicy::default(),
                    out.len(),
                    None,
                    &[],
                    0.125,
                    media,
                    None,
                    false,
                    Some(StreamedFinish {
                        publication: &pub_state,
                        native: None,
                        reasoning_expected: false,
                        cached_stops: pub_state.cached_stops.as_deref(),
                    }),
                    StreamTailMode {
                        include_usage,
                        tool_streamed: false,
                    },
                )
                .unwrap();
                if include_usage && with_pfx {
                    if let Some(ref mut ember) = tail.ember {
                        ember.prefix = Some(PrefixDecisionView::hit());
                    }
                }
                out_buf.clear();
                write_typed_sse_tail_into(
                    out_buf,
                    &tail,
                    media,
                    &meta,
                    true,
                    include_usage,
                    false,
                    false,
                    with_timings.then_some(&timings),
                );
            };

            run_dom(&mut buf_a);
            run_typed(&mut buf_b);
            assert_eq!(buf_a, buf_b, "byte parity failed for {name}");

            let mut dom_ns = Vec::with_capacity(rounds);
            let mut typed_ns = Vec::with_capacity(rounds);
            for r in 0..rounds {
                if r % 2 == 0 {
                    let t0 = Instant::now();
                    for _ in 0..iters {
                        run_dom(&mut buf_a);
                        black_box(buf_a.len());
                    }
                    dom_ns.push(t0.elapsed().as_nanos() as f64 / iters as f64);
                    let t1 = Instant::now();
                    for _ in 0..iters {
                        run_typed(&mut buf_b);
                        black_box(buf_b.len());
                    }
                    typed_ns.push(t1.elapsed().as_nanos() as f64 / iters as f64);
                } else {
                    let t1 = Instant::now();
                    for _ in 0..iters {
                        run_typed(&mut buf_b);
                        black_box(buf_b.len());
                    }
                    typed_ns.push(t1.elapsed().as_nanos() as f64 / iters as f64);
                    let t0 = Instant::now();
                    for _ in 0..iters {
                        run_dom(&mut buf_a);
                        black_box(buf_a.len());
                    }
                    dom_ns.push(t0.elapsed().as_nanos() as f64 / iters as f64);
                }
            }
            dom_ns.sort_by(f64::total_cmp);
            typed_ns.sort_by(f64::total_cmp);
            let d_med = dom_ns[rounds / 2];
            let t_med = typed_ns[rounds / 2];
            println!(
                "{name}: DOM={d_med:.1} ns -> Typed={t_med:.1} ns | speedup={:.2}x | bytes={}",
                d_med / t_med,
                buf_b.len(),
            );
        }

        // Also benchmark write_chat_group_stream_end_into (DOM to_value vs direct write_request_timings_into).
        let usage_v = protocols::chat_usage(1280, out.len() as u64, 1024, 0);
        let ember_v =
            TypedEmberMeta::from_parts(&serving, &resume, 0.125).to_json_value(&empty_media);
        let run_group_dom = |out_buf: &mut Vec<u8>| {
            out_buf.clear();
            let tv = serde_json::to_value(&timings).unwrap();
            append_chat_chunk_head(out_buf, &meta);
            out_buf.extend_from_slice(b"[],\"usage\":");
            protocols::write_json_value_into(out_buf, &usage_v);
            out_buf.extend_from_slice(b",\"ember\":");
            protocols::write_json_value_into(out_buf, &ember_v);
            out_buf.extend_from_slice(b",\"timings\":");
            protocols::write_json_value_into(out_buf, &tv);
            out_buf.extend_from_slice(b"}\n\ndata: [DONE]\n\n");
        };
        let run_group_direct = |out_buf: &mut Vec<u8>| {
            out_buf.clear();
            write_chat_group_stream_end_into(
                out_buf,
                &meta,
                &usage_v,
                &ember_v,
                true,
                Some(&timings),
            );
        };
        run_group_dom(&mut buf_a);
        run_group_direct(&mut buf_b);
        assert_eq!(buf_a, buf_b, "group stream end parity");
        let mut gd_ns = Vec::with_capacity(rounds);
        let mut gdir_ns = Vec::with_capacity(rounds);
        for r in 0..rounds {
            if r % 2 == 0 {
                let t0 = Instant::now();
                for _ in 0..iters {
                    run_group_dom(&mut buf_a);
                    black_box(buf_a.len());
                }
                gd_ns.push(t0.elapsed().as_nanos() as f64 / iters as f64);
                let t1 = Instant::now();
                for _ in 0..iters {
                    run_group_direct(&mut buf_b);
                    black_box(buf_b.len());
                }
                gdir_ns.push(t1.elapsed().as_nanos() as f64 / iters as f64);
            } else {
                let t1 = Instant::now();
                for _ in 0..iters {
                    run_group_direct(&mut buf_b);
                    black_box(buf_b.len());
                }
                gdir_ns.push(t1.elapsed().as_nanos() as f64 / iters as f64);
                let t0 = Instant::now();
                for _ in 0..iters {
                    run_group_dom(&mut buf_a);
                    black_box(buf_a.len());
                }
                gd_ns.push(t0.elapsed().as_nanos() as f64 / iters as f64);
            }
        }
        gd_ns.sort_by(f64::total_cmp);
        gdir_ns.sort_by(f64::total_cmp);
        println!(
            "group_stream_end_usage_timings: DOM={:.1} ns -> Direct={:.1} ns | speedup={:.2}x | bytes={}",
            gd_ns[rounds / 2],
            gdir_ns[rounds / 2],
            gd_ns[rounds / 2] / gdir_ns[rounds / 2],
            buf_b.len(),
        );
    }

    #[test]
    fn typed_sse_tail_with_ttft_and_itl_matches_dom_byte_for_byte() {
        use crate::serve::timings::{attach_request_timings, RequestTimings};
        use crate::serve::{attach_prefix_decision, PrefixDecisionView};

        let serving = crate::serve::tests::replay_dsv41_serving(&[], false);
        let resume = crate::contract_stage::Resume {
            prefix_slot: 0,
            snapshot_slot: 7,
            generation: 3,
            prefix_len: 1024,
            page_base: 16,
        };
        let empty_media = crate::modality::MediaSpans::default();
        let meta = ChunkMeta {
            id: "chatcmpl-wave-itl".to_string(),
            created: 1_700_000_042,
            model: "deepseek-v4.1-flash".to_string(),
        };
        let sample_timings = RequestTimings {
            cache_n: 1024,
            prompt_n: 256,
            prompt_total_n: 1280,
            predicted_n: 64,
            queue_ms: 0.4,
            prompt_ms: 14.5,
            prompt_per_token_ms: Some(0.056640625),
            prompt_per_second: Some(17_655.172413793105),
            predicted_ms: 120.25,
            predicted_per_token_ms: Some(1.87890625),
            predicted_per_second: Some(532.2245322245322),
            ttft_ms: Some(15.25),
            first_content_ms: Some(18.0),
            total_ms: 135.15,
            itl_p50_ms: Some(1.75),
            itl_p99_ms: Some(3.25),
        };
        let itl_cases: &[&[f64]] = &[&[], &[0.0], &[1.25, 0.0, 12.875, -0.0, 100.5, f64::NAN]];
        for include_usage in [false, true] {
            for continuous_usage in [false, true] {
                for finish_detail in [None, Some("pool_context_limit")] {
                    for ttft_ms in [None, Some(0.0), Some(14.375), Some(f64::NAN)] {
                        for &itl_ms in itl_cases {
                            for prefix in [None, Some(PrefixDecisionView::hit())] {
                                for timings in [None, Some(&sample_timings)] {
                                    let mut dom = serde_json::json!({
                                        "choices": [{
                                            "index": 0,
                                            "message": {"role": "assistant", "content": ""},
                                            "text": "",
                                            "finish_reason": "stop",
                                            "logprobs": null
                                        }],
                                        "usage": protocols::chat_usage(1280, 64, 1024, 12),
                                        "ember": if include_usage {
                                            TypedEmberMeta::from_parts(&serving, &resume, 0.375)
                                                .to_json_value(&empty_media)
                                        } else {
                                            serde_json::json!({})
                                        },
                                    });
                                    if let Some(detail) = finish_detail {
                                        dom["ember"]["finish_detail"] = serde_json::json!(detail);
                                    }
                                    if include_usage {
                                        if let Some(ttft) = ttft_ms {
                                            dom["ember"]["ttft_ms"] = serde_json::json!(ttft);
                                        }
                                        if !itl_ms.is_empty() {
                                            dom["ember"]["itl_ms"] = serde_json::json!(itl_ms);
                                        }
                                        if let Some(view) = prefix {
                                            attach_prefix_decision(&mut dom, view);
                                        }
                                    }
                                    if let Some(t) = timings {
                                        attach_request_timings(&mut dom, t);
                                    }

                                    let mut ember = include_usage.then(|| {
                                        TypedEmberMeta::from_parts(&serving, &resume, 0.375)
                                    });
                                    if let Some(ref mut e) = ember {
                                        e.ttft_ms = ttft_ms;
                                        e.prefix = prefix;
                                    }
                                    let typed = TypedStreamTail {
                                        finish_reason: std::borrow::Cow::Borrowed("stop"),
                                        has_logprobs: false,
                                        buffered_tool_calls: None,
                                        usage: TypedChatUsage {
                                            prompt_tokens: 1280,
                                            completion_tokens: 64,
                                            cached_tokens: 1024,
                                            reasoning_tokens: 12,
                                            image_tokens: 0,
                                            audio_tokens: 0,
                                        },
                                        ember,
                                        finish_detail,
                                        anomaly: None,
                                        stopped_by_string: false,
                                        tool_calls_count: 0,
                                        frame_markers: 0,
                                    };

                                    let mut want = Vec::new();
                                    let mut got = Vec::new();
                                    write_sse_tail_into(
                                        &mut want,
                                        &dom,
                                        &meta,
                                        true,
                                        include_usage,
                                        continuous_usage,
                                        false,
                                    );
                                    write_typed_sse_tail_with_itl_into(
                                        &mut got,
                                        &typed,
                                        &empty_media,
                                        &meta,
                                        true,
                                        include_usage,
                                        continuous_usage,
                                        false,
                                        timings,
                                        itl_ms,
                                    );
                                    assert_eq!(
                                        String::from_utf8(got).unwrap(),
                                        String::from_utf8(want).unwrap(),
                                        "mismatch for usage={include_usage} cont={continuous_usage} detail={finish_detail:?} ttft={ttft_ms:?} itl_len={} prefix={prefix:?} timings={}",
                                        itl_ms.len(),
                                        timings.is_some()
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    #[ignore]
    fn bench_wave_chat_typed_sse_tail_with_itl_ab() {
        use crate::serve::chat::{chat_reply_wire_streamed, StreamTailMode, StreamedFinish};
        use crate::serve::timings::{attach_request_timings, RequestTimings};
        use crate::serve::{
            attach_prefix_decision, EosPolicy, PrefixDecisionView, PublicationState,
        };
        use std::hint::black_box;
        use std::time::Instant;

        let serving = crate::serve::tests::replay_dsv41_serving(&[], false);
        let req = serde_json::json!({"model": "deepseek-v4.1-flash", "stream": true});
        let stamp = RequestStamp::now();
        let ids: Vec<u32> = (0..4096).map(|i| (i % 100 + 1) as u32).collect();
        let resume = crate::contract_stage::Resume {
            prefix_slot: 0,
            snapshot_slot: 3,
            generation: 1,
            prefix_len: 3072,
            page_base: 48,
        };
        let empty_media = crate::modality::MediaSpans::default();
        let meta = ChunkMeta {
            id: "chatcmpl-bench-wave".to_string(),
            created: 1_700_000_000,
            model: "deepseek-v4.1-flash".to_string(),
        };
        let timings = RequestTimings {
            cache_n: 3072,
            prompt_n: 1024,
            prompt_total_n: 4096,
            predicted_n: 512,
            queue_ms: 0.15,
            prompt_ms: 22.5,
            prompt_per_token_ms: Some(0.02197265625),
            prompt_per_second: Some(45_511.11111111111),
            predicted_ms: 480.0,
            predicted_per_token_ms: Some(0.9375),
            predicted_per_second: Some(1_066.6666666666667),
            ttft_ms: Some(22.65),
            first_content_ms: Some(25.0),
            total_ms: 502.65,
            itl_p50_ms: Some(1.375),
            itl_p99_ms: Some(2.875),
        };
        let tail_mode = StreamTailMode {
            include_usage: true,
            tool_streamed: false,
        };
        let cached_stops: [String; 0] = [];
        let rounds = 7usize;

        for &n_tokens in &[128usize, 512usize] {
            let out: Vec<u32> = vec![10; n_tokens];
            let itl_ms: Vec<f64> = (0..n_tokens.saturating_sub(1))
                .map(|i| 1.25 + (i % 17) as f64 * 0.125)
                .collect();
            let mut pub_state = PublicationState {
                cached_stops: Some(Vec::new()),
                ..Default::default()
            };
            pub_state
                .visible
                .ingest(&serving.tokenizer, &out, true)
                .unwrap();
            let ans = pub_state
                .answer
                .update(&serving.tokenizer, &out, pub_state.visible.text(), true)
                .unwrap();
            pub_state
                .stops
                .cut(pub_state.visible.text(), &cached_stops, ans.start);
            let iters = if n_tokens <= 128 {
                4_000usize
            } else {
                1_500usize
            };
            let mut buf_dom = Vec::with_capacity(8192);
            let mut buf_typed = Vec::with_capacity(8192);

            let run_dom = |buf: &mut Vec<u8>| {
                buf.clear();
                let streamed = Some(StreamedFinish {
                    publication: &pub_state,
                    native: None,
                    reasoning_expected: false,
                    cached_stops: Some(&cached_stops),
                });
                let mut reply = chat_reply_wire_streamed(
                    &serving,
                    &serving.tokenizer,
                    &req,
                    &meta.id,
                    &stamp,
                    &ids,
                    &out,
                    &resume,
                    true,
                    EosPolicy::default(),
                    out.len(),
                    None,
                    &[],
                    0.5,
                    &empty_media,
                    None,
                    false,
                    streamed,
                    Some(tail_mode),
                )
                .unwrap();
                reply.body["ember"]["ttft_ms"] = serde_json::json!(22.65f64);
                reply.body["ember"]["itl_ms"] = serde_json::json!(itl_ms);
                attach_prefix_decision(&mut reply.body, PrefixDecisionView::hit());
                attach_request_timings(&mut reply.body, &timings);
                write_sse_tail_into(buf, &reply.body, &meta, true, true, false, false);
                buf.extend_from_slice(b"data: [DONE]\n\n");
            };
            let run_typed = |buf: &mut Vec<u8>| {
                buf.clear();
                let streamed = Some(StreamedFinish {
                    publication: &pub_state,
                    native: None,
                    reasoning_expected: false,
                    cached_stops: Some(&cached_stops),
                });
                let mut tail = chat_reply_stream_tail_typed(
                    &serving,
                    &serving.tokenizer,
                    &req,
                    &meta.id,
                    &stamp,
                    &ids,
                    &out,
                    &resume,
                    true,
                    EosPolicy::default(),
                    out.len(),
                    None,
                    &[],
                    0.5,
                    &empty_media,
                    None,
                    false,
                    streamed,
                    tail_mode,
                )
                .unwrap();
                if let Some(ref mut e) = tail.ember {
                    e.ttft_ms = Some(22.65);
                    e.prefix = Some(PrefixDecisionView::hit());
                }
                write_typed_sse_tail_with_itl_into(
                    buf,
                    &tail,
                    &empty_media,
                    &meta,
                    true,
                    true,
                    false,
                    false,
                    Some(&timings),
                    &itl_ms,
                );
                buf.extend_from_slice(b"data: [DONE]\n\n");
            };
            run_dom(&mut buf_dom);
            run_typed(&mut buf_typed);
            assert_eq!(buf_dom, buf_typed, "bench parity failed for n={n_tokens}");

            let mut dom_ns = Vec::with_capacity(rounds);
            let mut typed_ns = Vec::with_capacity(rounds);
            for r in 0..rounds {
                if r % 2 == 0 {
                    let t0 = Instant::now();
                    for _ in 0..iters {
                        run_dom(&mut buf_dom);
                        black_box(buf_dom.len());
                    }
                    dom_ns.push(t0.elapsed().as_nanos() as f64 / iters as f64);
                    let t1 = Instant::now();
                    for _ in 0..iters {
                        run_typed(&mut buf_typed);
                        black_box(buf_typed.len());
                    }
                    typed_ns.push(t1.elapsed().as_nanos() as f64 / iters as f64);
                } else {
                    let t1 = Instant::now();
                    for _ in 0..iters {
                        run_typed(&mut buf_typed);
                        black_box(buf_typed.len());
                    }
                    typed_ns.push(t1.elapsed().as_nanos() as f64 / iters as f64);
                    let t0 = Instant::now();
                    for _ in 0..iters {
                        run_dom(&mut buf_dom);
                        black_box(buf_dom.len());
                    }
                    dom_ns.push(t0.elapsed().as_nanos() as f64 / iters as f64);
                }
            }
            dom_ns.sort_by(f64::total_cmp);
            typed_ns.sort_by(f64::total_cmp);
            println!(
                "wave_chat_sse_tail_itl (tokens={n_tokens}): DOM={:.1} ns -> Typed={:.1} ns | speedup={:.2}x | bytes={}",
                dom_ns[rounds / 2],
                typed_ns[rounds / 2],
                dom_ns[rounds / 2] / typed_ns[rounds / 2],
                buf_typed.len(),
            );
        }
    }
}
