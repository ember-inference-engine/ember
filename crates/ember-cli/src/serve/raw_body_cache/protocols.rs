//! Zero-DOM raw-byte prefix and tool-menu caches for `POST /v1/responses`
//! (Codex CLI) and `POST /v1/messages` / `POST /anthropic/v1/messages`
//! (Anthropic / DeepSeek Messages).
//!
//! Extends [`super::RawChatPrefixCache`] so multi-turn Responses and Messages
//! sessions avoid re-parsing 50–500 KiB of historical `input`/`messages`,
//! `instructions`/`system`, and flat `tools` JSON on every turn, as well as
//! avoiding per-turn `function_call.arguments` JSON re-parsing and flat-to-chat
//! tool cloning.
//!
//! Every malformed, duplicate-key, escaped-key, trailing-comma, media-bearing,
//! cross-boundary `function_call` coalescing, non-native, or capture-enabled
//! request fails closed (`Fallback`) to the exact full-DOM reference path so
//! prompt tokens, parser schemas, response plans, and error precedence remain
//! 100% identical.

use std::collections::HashSet;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use serde_json::Value;

use super::prefix_index::{
    dup_bucket_key, tail8_of, IndexedPrefixLru, PrefixSlotMeta, TopCandidates, SHORT_ANCHOR,
};
use super::{
    bump_shared_system_hit, evict_shared_system_victim, head_fp64, post_first_element_anchor,
    scan_array_tail_close, scan_unescaped_key, skip_json_string, skip_json_value, skip_json_ws,
    tail_fp64, trim_end_json_ws, ChatInputRawOutcome, ElidedBodyFields, PrematchedChatRaw,
    PrematchedMessages, RawBytePrefix, RawCacheState, RawChatPrefixCache, RawRecordHint,
    RawRenderHandle, MAX_CONTROLS_SHELL_KEY_BYTES, MAX_MESSAGES_ENTRIES, MAX_MESSAGES_ENTRY_BYTES,
    MAX_MESSAGES_TOTAL_BYTES, MAX_SHARED_SYSTEM_ENTRIES, MAX_TOOLS_ENTRIES, MAX_TOOLS_ENTRY_BYTES,
    MAX_TOOLS_TOTAL_BYTES, POP_MESSAGES_API, POP_RESPONSES, SIDE_TABLE_PROMOTE_MIN_POS,
};
use crate::grammar_serve::{collect_tool_call_ids, CachedToolsDraft, CachedToolsSpec};
use crate::protocols::{
    build_messages_chat_body, lookup_or_validate_responses_tools, parse_messages_fast_controls,
    translate_messages_turns_into, validate_cached_tool_choice, CachedResponsesTools,
    ProtocolError, ResponsesToolChoice,
};
use crate::serve::dp_ep_prep::ChatInputContext;
use crate::serve::responses::{
    build_responses_chat_and_plan, map_responses_chat_error, parse_responses_fast_controls,
    translate_responses_input_items,
};
use crate::serve::{
    chat_input_with_raw, parse_batch_json, requests_stream_resume, ChatInput, MessagesPlan,
    RequestStamp, ResponsesPlan, TestControls,
};
mod bytes;

fn empty_tool_call_ids() -> Arc<HashSet<Box<str>>> {
    static EMPTY: OnceLock<Arc<HashSet<Box<str>>>> = OnceLock::new();
    Arc::clone(EMPTY.get_or_init(|| Arc::new(HashSet::new())))
}

/// Outcome of [`admit_responses_raw_bytes`].
pub(crate) enum RawResponsesAdmit {
    Admitted {
        /// Canonical chat control shell; any fields named in `elided` were
        /// elided from the canonical body to skip full DOM parsing and tool
        /// cloning.
        req: Value,
        input: ChatInput,
        plan: ResponsesPlan,
        elided: ElidedBodyFields,
    },
    /// Deterministic admission validation failure mapped identically to
    /// [`crate::serve::responses_input_with`].
    Rejected(ProtocolError),
    /// Cache miss or fail-closed edge case: caller runs normal full JSON parse
    /// and [`crate::serve::responses_input_with_raw`].
    Fallback,
}

/// Outcome of [`admit_messages_raw_bytes`].
pub(crate) enum RawMessagesAdmit {
    Admitted {
        req: Value,
        input: ChatInput,
        plan: MessagesPlan,
        elided: ElidedBodyFields,
    },
    /// Deterministic admission validation failure from `chat_input_with_raw`
    /// identical to the full path.
    Rejected(anyhow::Error),
    /// Cache miss or fail-closed edge case: caller runs normal full JSON parse,
    /// file resolution, [`crate::serve::messages_plan_stamped`], and
    /// `chat_input_with_raw`.
    Fallback,
}

pub(super) const MAX_PROTOCOL_SHELL_ENTRIES: usize = 32;
const MAX_PROTOCOL_SHELL_TOTAL_BYTES: usize = 512 * 1024;

#[derive(Clone, Copy)]
struct ResponsesMeta {
    prompt_cache_id: u64,
    instructions_fp: u64,
    instructions_len: usize,
    len: usize,
    head_fp: u64,
    tail_fp: u64,
    tail8: u64,
}

impl PrefixSlotMeta for ResponsesMeta {
    #[inline]
    fn prompt_cache_id(&self) -> u64 {
        self.prompt_cache_id
    }

    #[inline]
    fn inner_len(&self) -> usize {
        self.len
    }

    #[inline]
    fn head_fp(&self) -> u64 {
        self.head_fp
    }

    #[inline]
    fn tail_fp(&self) -> u64 {
        self.tail_fp
    }

    #[inline]
    fn tail8(&self) -> u64 {
        self.tail8
    }
}

#[derive(Clone, Copy)]
struct MessagesApiMeta {
    prompt_cache_id: u64,
    deepseek_surface: bool,
    system_fp: u64,
    system_len: usize,
    len: usize,
    head_fp: u64,
    tail_fp: u64,
    tail8: u64,
}

impl PrefixSlotMeta for MessagesApiMeta {
    #[inline]
    fn prompt_cache_id(&self) -> u64 {
        self.prompt_cache_id
    }

    #[inline]
    fn inner_len(&self) -> usize {
        self.len
    }

    #[inline]
    fn head_fp(&self) -> u64 {
        self.head_fp
    }

    #[inline]
    fn tail_fp(&self) -> u64 {
        self.tail_fp
    }

    #[inline]
    fn tail8(&self) -> u64 {
        self.tail8
    }
}

pub(super) struct RawResponsesInputEntry {
    id: u64,
    /// Exact raw JSON string literal `"..."` of `"instructions"`, or `None`
    /// when absent, `null`, or `""`. Shared across turns and across sessions
    /// that reuse the same preamble.
    raw_instructions: Option<Arc<[u8]>>,
    instructions_fp: u64,
    /// Chunked trimmed inner bytes inside `"input": [ <raw_inner> ]` (non-empty).
    raw_inner: RawBytePrefix,
    head_fp: u64,
    anchor_off: usize,
    anchor_fp: u64,
    /// Number of canonical chat `messages` covered by `render`.
    canonical_msg_count: usize,
    /// True if a `function_call` item arriving while the translated suffix is
    /// still empty would coalesce with or attach to the prefix's last message.
    last_absorbs_fc: bool,
    seen_tool_call_ids: Arc<HashSet<Box<str>>>,
    render: RawRenderHandle,
}

impl RawResponsesInputEntry {
    #[inline]
    fn byte_charge(&self) -> usize {
        self.raw_inner.len() + self.raw_instructions.as_ref().map_or(0, |b| b.len())
    }
}

#[derive(Clone, Copy)]
struct ToolsMeta {
    id: u64,
    len: usize,
    head_fp: u64,
    tail_fp: u64,
}

pub(super) struct RawResponsesToolsEntry {
    id: u64,
    /// Exact trimmed raw JSON array bytes `[ ... ]` of a validated flat
    /// Responses `tools` array (`all_functions == true`).
    raw_tools: Arc<[u8]>,
    responses_tools: Arc<CachedResponsesTools>,
    chat_tools_spec: Arc<CachedToolsSpec>,
}

pub(super) struct RawMessagesApiEntry {
    id: u64,
    deepseek_surface: bool,
    /// Exact trimmed raw JSON value bytes of `"system"` (string `"..."` or
    /// block array `[...]`), or `None` when absent or exact `null`.
    /// Note: `""` is stored as `Some(b"\"\"")`, distinct from `None`, because
    /// `/v1/messages` emits a system turn for `""` but not for `null`.
    raw_system: Option<Arc<[u8]>>,
    system_fp: u64,
    /// Chunked trimmed inner bytes inside `"messages": [ <raw_inner> ]` (non-empty).
    raw_inner: RawBytePrefix,
    head_fp: u64,
    anchor_off: usize,
    anchor_fp: u64,
    canonical_msg_count: usize,
    render: RawRenderHandle,
}

impl RawMessagesApiEntry {
    #[inline]
    fn byte_charge(&self) -> usize {
        self.raw_inner.len() + self.raw_system.as_ref().map_or(0, |b| b.len())
    }
}

/// Cached leading `"instructions"` raw JSON literal paired with its live
/// 1-message DSML `SharedRenderedPrefix` so concurrent Turn-1 `/v1/responses`
/// sessions sharing a large preamble skip DOM parsing, unescaping, DSML
/// rendering, and BPE tokenization of `"instructions"`.
struct SharedResponsesInstructionsEntry {
    prompt_cache_id: u64,
    raw_instructions: Arc<[u8]>,
    head_fp: u64,
    tail_fp: u64,
    instructions_fp: u64,
    render: RawRenderHandle,
    hits: AtomicU64,
    last_hit: AtomicU64,
}

/// Cached leading `"system"` raw JSON value (`"..."` or `[...]`) paired with
/// its live 1-message DSML `SharedRenderedPrefix` so concurrent Turn-1
/// `/v1/messages` and `/anthropic/v1/messages` sessions sharing a large
/// preamble skip DOM parsing, block concatenation, DSML rendering, and BPE
/// tokenization of `"system"`.
struct SharedMessagesSystemEntry {
    prompt_cache_id: u64,
    deepseek_surface: bool,
    raw_system: Arc<[u8]>,
    head_fp: u64,
    tail_fp: u64,
    system_fp: u64,
    render: RawRenderHandle,
    hits: AtomicU64,
    last_hit: AtomicU64,
}

struct ProtocolShellEntry {
    shell_bytes: Box<[u8]>,
    shell_fp: u64,
    parsed: Arc<Value>,
    bytes: usize,
}

#[derive(Default)]
pub(super) struct ProtocolCacheState {
    last_responses_prompt_cache_id: u64,
    responses_inputs: IndexedPrefixLru<RawResponsesInputEntry, ResponsesMeta>,
    shared_responses_instructions: Vec<Arc<SharedResponsesInstructionsEntry>>,
    responses_tools: Vec<Arc<RawResponsesToolsEntry>>,
    responses_tools_meta: Vec<ToolsMeta>,
    responses_tools_bytes: usize,
    last_messages_prompt_cache_id: u64,
    messages_api: IndexedPrefixLru<RawMessagesApiEntry, MessagesApiMeta>,
    shared_messages_systems: Vec<Arc<SharedMessagesSystemEntry>>,
    protocol_shells: Vec<Arc<ProtocolShellEntry>>,
    protocol_shells_bytes: usize,
}

impl ProtocolCacheState {
    pub(super) fn total_bytes(&self) -> usize {
        bytes::total_bytes(self)
    }
    pub(super) fn limit_bytes(&self) -> usize {
        bytes::limit_bytes(self)
    }

    #[inline]
    fn find_responses_tool(&self, raw_tools: &[u8], head_fp: u64, tail_fp: u64) -> Option<usize> {
        self.responses_tools_meta
            .iter()
            .enumerate()
            .position(|(i, m)| {
                m.len == raw_tools.len()
                    && m.head_fp == head_fp
                    && m.tail_fp == tail_fp
                    && self.responses_tools[i].raw_tools.as_ref() == raw_tools
            })
    }

    #[inline]
    fn rotate_responses_tool_front(&mut self, pos: usize) {
        debug_assert_eq!(self.responses_tools.len(), self.responses_tools_meta.len());
        if pos != 0 {
            self.responses_tools[..=pos].rotate_right(1);
            self.responses_tools_meta[..=pos].rotate_right(1);
        }
    }

    #[inline]
    fn promote_responses_tool_if_cold(&mut self, id: u64) {
        let min_pos = (MAX_TOOLS_ENTRIES / 2).max(SIDE_TABLE_PROMOTE_MIN_POS);
        if let Some(pos) = self.responses_tools_meta.iter().position(|m| m.id == id) {
            if pos >= min_pos {
                self.rotate_responses_tool_front(pos);
            }
        }
    }
    fn sweep_dead_responses(&mut self, dropped: &mut Vec<Arc<RawResponsesInputEntry>>) {
        self.responses_inputs
            .sweep_dead(|entry| entry.render.is_live(), dropped);
        self.shared_responses_instructions
            .retain(|entry| entry.render.is_live());
    }

    fn sweep_dead_responses_at_capacity(&mut self, dropped: &mut Vec<Arc<RawResponsesInputEntry>>) {
        if self
            .responses_inputs
            .sweep_dead_at_capacity(|entry| entry.render.is_live(), dropped)
            > 0
        {
            self.shared_responses_instructions
                .retain(|entry| entry.render.is_live());
        }
    }

    fn sweep_dead_messages_api(&mut self, dropped: &mut Vec<Arc<RawMessagesApiEntry>>) {
        self.messages_api
            .sweep_dead(|entry| entry.render.is_live(), dropped);
        self.shared_messages_systems
            .retain(|entry| entry.render.is_live());
    }

    fn sweep_dead_messages_api_at_capacity(&mut self, dropped: &mut Vec<Arc<RawMessagesApiEntry>>) {
        if self
            .messages_api
            .sweep_dead_at_capacity(|entry| entry.render.is_live(), dropped)
            > 0
        {
            self.shared_messages_systems
                .retain(|entry| entry.render.is_live());
        }
    }

    #[cfg(test)]
    pub(super) fn stats(&self) -> (usize, usize, usize) {
        (
            self.responses_inputs.len(),
            self.responses_tools.len(),
            self.messages_api.len(),
        )
    }

    #[cfg(test)]
    pub(super) fn tier_stats(&self) -> ((usize, usize), (usize, usize)) {
        (
            (
                self.responses_inputs.protected_len(),
                self.responses_inputs.probationary_len(),
            ),
            (
                self.messages_api.protected_len(),
                self.messages_api.probationary_len(),
            ),
        )
    }
}

#[inline]
fn opt_slice_fp(slice: Option<&[u8]>) -> u64 {
    slice.map_or(0, |b| head_fp64(b) ^ tail_fp64(b).rotate_left(17))
}

#[inline]
fn is_exact_null(bytes: &[u8], val_start: usize) -> Option<usize> {
    if bytes.get(val_start..val_start + 4) != Some(b"null") {
        return None;
    }
    let after = val_start + 4;
    if after < bytes.len() {
        let next = bytes[after];
        if !super::is_json_ws(next) && !matches!(next, b',' | b'}' | b']') {
            return None;
        }
    }
    Some(after)
}

/// True when any Responses `input` item declares a `system` or `developer` role
/// that would be merged with `"instructions"` into `canonical_msgs[0]`.
fn responses_items_have_system_role(raw_items: &[Value]) -> bool {
    raw_items.iter().any(|item| {
        item.as_object()
            .and_then(|o| o.get("role"))
            .and_then(Value::as_str)
            .is_some_and(|r| matches!(r, "system" | "developer"))
    })
}

/// True when a `function_call` appended after `(raw_items, canonical_msgs)`
/// could coalesce into the final `function_call` run or attach `tool_calls` to
/// a trailing plain `assistant` message.
fn responses_last_absorbs_fc(raw_items: &[Value], canonical_msgs: &[Value]) -> bool {
    let last_chat_is_plain_assistant = canonical_msgs
        .last()
        .is_some_and(|m| m["role"] == "assistant" && m.get("tool_calls").is_none());
    let last_raw_is_fc = raw_items
        .last()
        .and_then(Value::as_object)
        .and_then(|o| o.get("type"))
        .and_then(Value::as_str)
        == Some("function_call");
    last_chat_is_plain_assistant || last_raw_is_fc
}

const INLINE_SHELL_CAP: usize = 512;

/// Compact buffer for spliced protocol control shells that avoids heap
/// allocation for the common `<= 512`-byte control shell.
enum ShellBuf {
    Inline {
        buf: [u8; INLINE_SHELL_CAP],
        len: usize,
    },
    Heap(Vec<u8>),
}

impl ShellBuf {
    #[inline]
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Inline { buf, len } => &buf[..*len],
            Self::Heap(v) => v.as_slice(),
        }
    }
}

/// Build a compact JSON shell by replacing 1..=3 disjoint byte spans in `body`
/// with their short replacement literals (`b"[]"`, `b"\"\""`, or `b"null"`),
/// regardless of top-level JSON key order.
fn splice_elided_spans(body: &[u8], replacements: &mut [(Range<usize>, &[u8])]) -> ShellBuf {
    replacements.sort_unstable_by_key(|(range, _)| range.start);
    let mut removed = 0usize;
    let mut added = 0usize;
    for (range, rep) in replacements.iter() {
        removed = removed.saturating_add(range.end.saturating_sub(range.start));
        added = added.saturating_add(rep.len());
    }
    let out_len = body.len().saturating_sub(removed).saturating_add(added);
    let emit = |push: &mut dyn FnMut(&[u8])| {
        let mut cursor = 0usize;
        for (range, rep) in replacements.iter() {
            debug_assert!(range.start >= cursor);
            push(&body[cursor..range.start]);
            push(rep);
            cursor = range.end;
        }
        push(&body[cursor..]);
    };
    if out_len <= INLINE_SHELL_CAP {
        let mut buf = [0u8; INLINE_SHELL_CAP];
        let mut dst = 0usize;
        emit(&mut |seg| {
            buf[dst..dst + seg.len()].copy_from_slice(seg);
            dst += seg.len();
        });
        ShellBuf::Inline { buf, len: dst }
    } else {
        let mut out = Vec::with_capacity(out_len);
        emit(&mut |seg| out.extend_from_slice(seg));
        ShellBuf::Heap(out)
    }
}

/// Zero-copy strict RFC 8259 parser for a non-empty comma-separated JSON array
/// suffix directly from the request body without copying into a `[...]` buffer.
fn parse_json_comma_separated_values(slice: &[u8]) -> Option<Vec<Value>> {
    let mut pos = skip_json_ws(slice, 0);
    if pos >= slice.len() {
        return None;
    }
    let mut out = Vec::with_capacity(2);
    loop {
        let mut stream = serde_json::Deserializer::from_slice(&slice[pos..]).into_iter::<Value>();
        let val = stream.next()?.ok()?;
        let consumed = stream.byte_offset();
        if consumed == 0 {
            return None;
        }
        out.push(val);
        pos = skip_json_ws(slice, pos + consumed);
        if pos >= slice.len() {
            return Some(out);
        }
        if slice[pos] != b',' {
            return None;
        }
        pos = skip_json_ws(slice, pos + 1);
        if pos >= slice.len() {
            return None;
        }
    }
}

#[inline]
fn raw_value_window_matches(
    body: &[u8],
    val_start: usize,
    remaining: usize,
    body_head64: Option<u64>,
    n: usize,
    head_fp: u64,
    tail_fp: u64,
) -> bool {
    if n == 0 || n >= remaining || (n >= 64 && Some(head_fp) != body_head64) {
        return false;
    }
    let after = skip_json_ws(body, val_start + n);
    if after >= body.len() || !matches!(body[after], b',' | b'}') {
        return false;
    }
    let slice = &body[val_start..val_start + n];
    tail_fp64(slice) == tail_fp && (n >= 64 || head_fp64(slice) == head_fp)
}

fn jump_shared_entry<T>(
    state: &std::sync::RwLock<RawCacheState>,
    body: &[u8],
    val_start: usize,
    select: impl Fn(&ProtocolCacheState) -> &[Arc<T>],
    meta: impl Fn(&T) -> Option<(&[u8], u64, u64)>,
) -> Option<Arc<T>> {
    let remaining = body.len().saturating_sub(val_start);
    if remaining < 3 {
        return None;
    }
    let body_head64 = (remaining >= 64).then(|| head_fp64(&body[val_start..val_start + 64]));
    let mut cands: [Option<Arc<T>>; 2] = [None, None];
    let mut count = 0usize;
    {
        let guard = state.read().unwrap_or_else(|e| e.into_inner());
        for entry in select(&guard.protocols) {
            let Some((raw, hfp, tfp)) = meta(entry) else {
                continue;
            };
            if raw_value_window_matches(
                body,
                val_start,
                remaining,
                body_head64,
                raw.len(),
                hfp,
                tfp,
            ) {
                cands[count] = Some(Arc::clone(entry));
                count += 1;
                if count == cands.len() {
                    break;
                }
            }
        }
    }
    cands.into_iter().take(count).flatten().find(|entry| {
        meta(entry).is_some_and(|(raw, _, _)| &body[val_start..val_start + raw.len()] == raw)
    })
}

#[inline]
fn is_live_single_system_dsml(handle: &RawRenderHandle) -> bool {
    matches!(handle, RawRenderHandle::Dsml { msg_len: 1, .. }) && handle.is_live()
}

impl RawChatPrefixCache {
    fn responses_input_candidates(
        &self,
        body: &[u8],
        inner_start: usize,
        prompt_cache_id: u64,
        known_instructions: Option<Option<(&[u8], u64)>>,
    ) -> ([Option<Arc<RawResponsesInputEntry>>; 4], usize) {
        let mut top = TopCandidates::new();
        let remaining = body.len().saturating_sub(inner_start);
        let body_head64 =
            (remaining >= 64).then(|| head_fp64(&body[inner_start..inner_start + 64]));
        let guard = self.state.read().unwrap_or_else(|e| e.into_inner());
        let p = &guard.protocols;
        if p.responses_inputs.is_empty() {
            return top.into_array();
        }
        p.responses_inputs.collect_candidates(
            body,
            inner_start,
            prompt_cache_id,
            body_head64,
            |meta| match known_instructions {
                None => true,
                Some(None) => meta.instructions_len == 0,
                Some(Some((slice, fp))) => {
                    meta.instructions_fp == fp && meta.instructions_len == slice.len()
                }
            },
            |entry| entry.render.is_live(),
            &mut top,
        );
        top.into_array()
    }

    fn jump_shared_responses_instructions(
        &self,
        body: &[u8],
        val_start: usize,
        prompt_cache_id: u64,
    ) -> Option<Arc<SharedResponsesInstructionsEntry>> {
        jump_shared_entry(
            &self.state,
            body,
            val_start,
            |p| &p.shared_responses_instructions,
            |e| {
                (e.prompt_cache_id == prompt_cache_id && e.render.is_live()).then_some((
                    e.raw_instructions.as_ref(),
                    e.head_fp,
                    e.tail_fp,
                ))
            },
        )
    }

    fn match_shared_responses_instructions(
        &self,
        raw_inst: &[u8],
        prompt_cache_id: u64,
    ) -> Option<Arc<SharedResponsesInstructionsEntry>> {
        if raw_inst.is_empty() {
            return None;
        }
        let inst_fp = opt_slice_fp(Some(raw_inst));
        let mut cands: [Option<Arc<SharedResponsesInstructionsEntry>>; 2] = [None, None];
        let mut count = 0usize;
        {
            let guard = self.state.read().unwrap_or_else(|e| e.into_inner());
            for entry in &guard.protocols.shared_responses_instructions {
                if entry.prompt_cache_id != prompt_cache_id
                    || entry.instructions_fp != inst_fp
                    || entry.raw_instructions.len() != raw_inst.len()
                    || !entry.render.is_live()
                {
                    continue;
                }
                cands[count] = Some(Arc::clone(entry));
                count += 1;
                if count == cands.len() {
                    break;
                }
            }
        }
        cands
            .into_iter()
            .take(count)
            .flatten()
            .find(|entry| entry.raw_instructions.as_ref() == raw_inst)
            .inspect(|entry| bump_shared_system_hit(&entry.hits, &entry.last_hit))
    }

    fn record_shared_responses_instructions_locked(
        guard: &mut RawCacheState,
        raw_inst: Arc<[u8]>,
        instructions_fp: u64,
        prompt_cache_id: u64,
        system_render: RawRenderHandle,
    ) -> Arc<[u8]> {
        let list = &mut guard.protocols.shared_responses_instructions;
        if let Some(pos) = list.iter().position(|old| {
            old.prompt_cache_id == prompt_cache_id
                && old.instructions_fp == instructions_fp
                && old.raw_instructions.len() == raw_inst.len()
                && old.raw_instructions.as_ref() == raw_inst.as_ref()
        }) {
            if list[pos].render.same_dsml(&system_render) {
                bump_shared_system_hit(&list[pos].hits, &list[pos].last_hit);
                if pos != 0 {
                    list[..=pos].rotate_right(1);
                }
                return Arc::clone(&list[0].raw_instructions);
            }
            list.remove(pos);
        }
        list.retain(|old| old.render.is_live());
        while list.len() >= MAX_SHARED_SYSTEM_ENTRIES {
            if !evict_shared_system_victim(list, |e| {
                (
                    e.hits.load(Ordering::Relaxed),
                    e.last_hit.load(Ordering::Relaxed),
                )
            }) {
                break;
            }
        }
        let head_fp = head_fp64(&raw_inst);
        let tail_fp = tail_fp64(&raw_inst);
        let entry = Arc::new(SharedResponsesInstructionsEntry {
            prompt_cache_id,
            raw_instructions: Arc::clone(&raw_inst),
            head_fp,
            tail_fp,
            instructions_fp,
            render: system_render,
            hits: AtomicU64::new(0),
            last_hit: AtomicU64::new(0),
        });
        list.insert(0, entry);
        raw_inst
    }

    fn record_shared_responses_instructions_only(
        &self,
        raw_inst: &[u8],
        prompt_cache_id: u64,
        system_render: RawRenderHandle,
    ) {
        if raw_inst.is_empty()
            || raw_inst.len() > MAX_MESSAGES_ENTRY_BYTES
            || !is_live_single_system_dsml(&system_render)
        {
            return;
        }
        let instructions_fp = opt_slice_fp(Some(raw_inst));
        let raw_arc: Arc<[u8]> = Arc::from(raw_inst);
        let mut guard = self.state.write().unwrap_or_else(|e| e.into_inner());
        Self::record_shared_responses_instructions_locked(
            &mut guard,
            raw_arc,
            instructions_fp,
            prompt_cache_id,
            system_render,
        );
        self.mark_populated(POP_RESPONSES);
    }

    fn responses_tool_candidates(
        &self,
        body: &[u8],
        val_start: usize,
    ) -> ([Option<Arc<RawResponsesToolsEntry>>; 2], usize) {
        let mut out: [Option<Arc<RawResponsesToolsEntry>>; 2] = [None, None];
        let mut count = 0usize;
        let remaining = body.len().saturating_sub(val_start);
        let body_head64 = (remaining >= 64).then(|| head_fp64(&body[val_start..val_start + 64]));
        let guard = self.state.read().unwrap_or_else(|e| e.into_inner());
        let p = &guard.protocols;
        if p.responses_tools_meta.is_empty() {
            return (out, 0);
        }
        for (idx, meta) in p.responses_tools_meta.iter().enumerate() {
            if raw_value_window_matches(
                body,
                val_start,
                remaining,
                body_head64,
                meta.len,
                meta.head_fp,
                meta.tail_fp,
            ) {
                out[count] = Some(Arc::clone(&p.responses_tools[idx]));
                count += 1;
                if count == out.len() {
                    break;
                }
            }
        }
        (out, count)
    }

    fn lookup_or_parse_protocol_shell(&self, shell_bytes: &[u8]) -> Option<Arc<Value>> {
        if shell_bytes.is_empty() || shell_bytes.len() > MAX_CONTROLS_SHELL_KEY_BYTES {
            return parse_batch_json(shell_bytes).ok().map(Arc::new);
        }
        let shell_fp = xxhash_rust::xxh3::xxh3_64(shell_bytes);
        let promote_min_pos = (MAX_PROTOCOL_SHELL_ENTRIES / 2).max(SIDE_TABLE_PROMOTE_MIN_POS);
        let promote_hit = {
            let guard = self.state.read().unwrap_or_else(|e| e.into_inner());
            let shells = &guard.protocols.protocol_shells;
            shells
                .iter()
                .position(|e| {
                    e.shell_fp == shell_fp
                        && e.shell_bytes.len() == shell_bytes.len()
                        && e.shell_bytes.as_ref() == shell_bytes
                })
                .map(|pos| (pos >= promote_min_pos, Arc::clone(&shells[pos].parsed)))
        };
        if let Some((should_promote, parsed)) = promote_hit {
            if should_promote {
                let mut guard = self.state.write().unwrap_or_else(|e| e.into_inner());
                let shells = &mut guard.protocols.protocol_shells;
                if let Some(cur_pos) = shells.iter().position(|e| {
                    e.shell_fp == shell_fp
                        && e.shell_bytes.len() == shell_bytes.len()
                        && e.shell_bytes.as_ref() == shell_bytes
                }) {
                    if cur_pos != 0 {
                        shells[..=cur_pos].rotate_right(1);
                    }
                }
            }
            return Some(parsed);
        }
        let parsed = Arc::new(parse_batch_json(shell_bytes).ok()?);
        let bytes = shell_bytes.len() + crate::prompt_token_cache::json_bytes(&parsed);
        if bytes <= MAX_PROTOCOL_SHELL_TOTAL_BYTES {
            let entry = Arc::new(ProtocolShellEntry {
                shell_bytes: Box::from(shell_bytes),
                shell_fp,
                parsed: Arc::clone(&parsed),
                bytes,
            });
            let mut dropped = Vec::new();
            {
                let mut guard = self.state.write().unwrap_or_else(|e| e.into_inner());
                let p = &mut guard.protocols;
                if let Some(pos) = p.protocol_shells.iter().position(|e| {
                    e.shell_fp == shell_fp
                        && e.shell_bytes.len() == shell_bytes.len()
                        && e.shell_bytes.as_ref() == shell_bytes
                }) {
                    if pos != 0 {
                        p.protocol_shells[..=pos].rotate_right(1);
                    }
                    return Some(Arc::clone(&p.protocol_shells[0].parsed));
                }
                while p.protocol_shells.len() >= MAX_PROTOCOL_SHELL_ENTRIES
                    || (p.protocol_shells_bytes.saturating_add(bytes)
                        > MAX_PROTOCOL_SHELL_TOTAL_BYTES
                        && !p.protocol_shells.is_empty())
                {
                    if let Some(evicted) = p.protocol_shells.pop() {
                        p.protocol_shells_bytes =
                            p.protocol_shells_bytes.saturating_sub(evicted.bytes);
                        dropped.push(evicted);
                    }
                }
                p.protocol_shells_bytes = p.protocol_shells_bytes.saturating_add(bytes);
                p.protocol_shells.insert(0, entry);
            }
            drop(dropped);
        }
        Some(parsed)
    }

    fn touch_responses_mru(&self, input_id: Option<u64>, tool_id: Option<u64>) {
        if input_id.is_none() && tool_id.is_none() {
            return;
        }
        let tool_min_pos = (MAX_TOOLS_ENTRIES / 2).max(SIDE_TABLE_PROMOTE_MIN_POS);
        {
            let guard = self.state.read().unwrap_or_else(|e| e.into_inner());
            let p = &guard.protocols;
            let input_needs = input_id.is_some_and(|id| {
                !p.responses_inputs.is_head_id(id) && p.responses_inputs.contains_id(id)
            });
            let tool_needs = tool_id.is_some_and(|id| {
                p.responses_tools_meta
                    .iter()
                    .position(|m| m.id == id)
                    .is_some_and(|pos| pos >= tool_min_pos)
            });
            if !input_needs && !tool_needs {
                return;
            }
        }
        let mut guard = self.state.write().unwrap_or_else(|e| e.into_inner());
        let p = &mut guard.protocols;
        if let Some(id) = input_id {
            p.responses_inputs.promote_by_id_with_cap(
                id,
                MAX_MESSAGES_ENTRIES,
                MAX_MESSAGES_TOTAL_BYTES,
            );
        }
        if let Some(id) = tool_id {
            p.promote_responses_tool_if_cold(id);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn record_responses_input_continued(
        &self,
        parent: Arc<RawResponsesInputEntry>,
        new_tool_call_ids: Vec<Box<str>>,
        raw_inner_prefix: RawBytePrefix,
        raw_inner_bytes: &[u8],
        head_fp: u64,
        tail_fp: u64,
        canonical_msg_count: usize,
        last_absorbs_fc: bool,
        prompt_cache_id: u64,
        render: RawRenderHandle,
        touch_tool_id: Option<u64>,
    ) {
        let charge =
            raw_inner_bytes.len() + parent.raw_instructions.as_ref().map_or(0, |b| b.len());
        if raw_inner_bytes.is_empty()
            || charge > MAX_MESSAGES_ENTRY_BYTES
            || canonical_msg_count == 0
            || !render.is_live()
        {
            self.touch_responses_mru(None, touch_tool_id);
            return;
        }
        let parent_id = parent.id;
        let raw_instructions = parent.raw_instructions.clone();
        let instructions_fp = parent.instructions_fp;
        let preferred_anchor = (parent.anchor_off > 0 && parent.anchor_off != SHORT_ANCHOR)
            .then_some((parent.anchor_off, parent.anchor_fp));
        let parent_seen_fallback = Arc::clone(&parent.seen_tool_call_ids);
        // Drop `parent` before taking the write lock so removing `parent_id`
        // leaves `seen_tool_call_ids` uniquely owned (`Arc::make_mut` mutates
        // in place with zero HashSet clone).
        drop(parent);
        let tail8 = tail8_of(raw_inner_bytes);
        let mut dropped = Vec::new();
        {
            let mut guard = self.state.write().unwrap_or_else(|e| e.into_inner());
            let mut seen =
                if let Some(old) = guard.protocols.responses_inputs.remove_by_id(parent_id) {
                    drop(parent_seen_fallback);
                    let s = Arc::clone(&old.seen_tool_call_ids);
                    drop(old);
                    s
                } else {
                    parent_seen_fallback
                };
            if !new_tool_call_ids.is_empty() {
                let set = Arc::make_mut(&mut seen);
                for id in new_tool_call_ids {
                    set.insert(id);
                }
            }
            Self::insert_responses_input_locked(
                &mut guard,
                raw_instructions,
                instructions_fp,
                raw_inner_prefix,
                raw_inner_bytes,
                head_fp,
                tail_fp,
                tail8,
                preferred_anchor,
                canonical_msg_count,
                last_absorbs_fc,
                prompt_cache_id,
                seen,
                render,
                true,
                &mut dropped,
            );
            if let Some(id) = touch_tool_id {
                guard.protocols.promote_responses_tool_if_cold(id);
            }
            self.mark_populated(POP_RESPONSES);
        }
        drop(dropped);
    }

    #[allow(clippy::too_many_arguments)]
    fn record_responses_input_full(
        &self,
        raw_instructions: Option<&[u8]>,
        shared_instructions_arc: Option<Arc<[u8]>>,
        raw_inner: &[u8],
        canonical_msg_count: usize,
        last_absorbs_fc: bool,
        prompt_cache_id: u64,
        seen_tool_call_ids: Arc<HashSet<Box<str>>>,
        render: RawRenderHandle,
        system_render: Option<RawRenderHandle>,
        can_share_instructions: bool,
        touch_tool_id: Option<u64>,
    ) {
        let inst_len = shared_instructions_arc
            .as_ref()
            .map_or_else(|| raw_instructions.map_or(0, <[u8]>::len), |b| b.len());
        let charge = raw_inner.len() + inst_len;
        if raw_inner.is_empty()
            || charge > MAX_MESSAGES_ENTRY_BYTES
            || canonical_msg_count == 0
            || !render.is_live()
        {
            self.touch_responses_mru(None, touch_tool_id);
            return;
        }
        let head_fp = head_fp64(raw_inner);
        let tail_fp = tail_fp64(raw_inner);
        let tail8 = tail8_of(raw_inner);
        let instructions_fp = shared_instructions_arc
            .as_deref()
            .map_or_else(|| opt_slice_fp(raw_instructions), |b| opt_slice_fp(Some(b)));
        let raw_inst_arc = shared_instructions_arc.or_else(|| raw_instructions.map(Arc::from));
        let prefix = RawBytePrefix::from_slice(raw_inner);
        let share_sys = (can_share_instructions && raw_inst_arc.is_some())
            .then(|| system_render.filter(is_live_single_system_dsml))
            .flatten();
        let mut dropped = Vec::new();
        {
            let mut guard = self.state.write().unwrap_or_else(|e| e.into_inner());
            let raw_inst_arc = match (raw_inst_arc, share_sys) {
                (Some(inst_arc), Some(sr)) => {
                    Some(Self::record_shared_responses_instructions_locked(
                        &mut guard,
                        inst_arc,
                        instructions_fp,
                        prompt_cache_id,
                        sr,
                    ))
                }
                (inst_opt, _) => inst_opt,
            };
            Self::insert_responses_input_locked(
                &mut guard,
                raw_inst_arc,
                instructions_fp,
                prefix,
                raw_inner,
                head_fp,
                tail_fp,
                tail8,
                None,
                canonical_msg_count,
                last_absorbs_fc,
                prompt_cache_id,
                seen_tool_call_ids,
                render,
                false,
                &mut dropped,
            );
            if let Some(id) = touch_tool_id {
                guard.protocols.promote_responses_tool_if_cold(id);
            }
            self.mark_populated(POP_RESPONSES);
        }
        drop(dropped);
    }

    #[allow(clippy::too_many_arguments)]
    fn insert_responses_input_locked(
        guard: &mut RawCacheState,
        raw_instructions: Option<Arc<[u8]>>,
        instructions_fp: u64,
        raw_inner_prefix: RawBytePrefix,
        raw_inner_bytes: &[u8],
        head_fp: u64,
        tail_fp: u64,
        tail8: u64,
        preferred_anchor: Option<(usize, u64)>,
        canonical_msg_count: usize,
        last_absorbs_fc: bool,
        prompt_cache_id: u64,
        seen_tool_call_ids: Arc<HashSet<Box<str>>>,
        render: RawRenderHandle,
        protected: bool,
        dropped: &mut Vec<Arc<RawResponsesInputEntry>>,
    ) {
        let p = &mut guard.protocols;
        if p.last_responses_prompt_cache_id != prompt_cache_id {
            p.sweep_dead_responses(dropped);
            p.last_responses_prompt_cache_id = prompt_cache_id;
        }
        let instructions_len = raw_instructions.as_ref().map_or(0, |b| b.len());
        let raw_inst_slice = raw_instructions.as_deref();
        let inner_len = raw_inner_bytes.len();
        let dup_key = dup_bucket_key(prompt_cache_id, inner_len, head_fp, tail_fp);
        p.responses_inputs.remove_duplicates(
            dup_key,
            |meta, entry| {
                meta.prompt_cache_id == prompt_cache_id
                    && meta.instructions_fp == instructions_fp
                    && meta.instructions_len == instructions_len
                    && meta.len == inner_len
                    && meta.head_fp == head_fp
                    && meta.tail_fp == tail_fp
                    && entry.raw_instructions.as_deref() == raw_inst_slice
                    && entry.raw_inner.matches(raw_inner_bytes)
            },
            dropped,
        );
        let charge = inner_len + instructions_len;
        if p.responses_inputs.len() >= MAX_MESSAGES_ENTRIES
            || p.responses_inputs.total_bytes().saturating_add(charge) > MAX_MESSAGES_TOTAL_BYTES
        {
            p.sweep_dead_responses_at_capacity(dropped);
        }
        while p.responses_inputs.len() >= MAX_MESSAGES_ENTRIES
            || (p.responses_inputs.total_bytes().saturating_add(charge) > MAX_MESSAGES_TOTAL_BYTES
                && !p.responses_inputs.is_empty())
        {
            if let Some(evicted) = p.responses_inputs.pop_lru() {
                dropped.push(evicted);
            }
        }
        let effective_preferred = preferred_anchor.or_else(|| {
            p.responses_inputs
                .adaptive_post_elem0_anchor(prompt_cache_id, head_fp, || {
                    post_first_element_anchor(raw_inner_bytes)
                })
        });
        let (anchor_off, anchor_fp) =
            p.responses_inputs
                .resolve_anchor(inner_len, head_fp, effective_preferred);
        let can_expire = render.can_expire();
        guard.next_id = guard.next_id.wrapping_add(1);
        let id = guard.next_id;
        let meta = ResponsesMeta {
            prompt_cache_id,
            instructions_fp,
            instructions_len,
            len: inner_len,
            head_fp,
            tail_fp,
            tail8,
        };
        let entry = Arc::new(RawResponsesInputEntry {
            id,
            raw_instructions,
            instructions_fp,
            raw_inner: raw_inner_prefix,
            head_fp,
            anchor_off,
            anchor_fp,
            canonical_msg_count,
            last_absorbs_fc,
            seen_tool_call_ids,
            render,
        });
        let entry_charge = entry.byte_charge();
        if protected {
            guard
                .protocols
                .responses_inputs
                .push_front_protected_with_expiry(
                    id,
                    entry_charge,
                    anchor_off,
                    anchor_fp,
                    dup_key,
                    meta,
                    entry,
                    MAX_MESSAGES_ENTRIES,
                    MAX_MESSAGES_TOTAL_BYTES,
                    can_expire,
                );
        } else {
            guard.protocols.responses_inputs.push_front_with_expiry(
                id,
                entry_charge,
                anchor_off,
                anchor_fp,
                dup_key,
                meta,
                entry,
                can_expire,
            );
        }
    }

    fn record_responses_tools_draft(
        &self,
        raw_tools: &[u8],
        responses_tools: Arc<CachedResponsesTools>,
        draft: CachedToolsDraft,
    ) {
        if raw_tools.is_empty()
            || raw_tools.len() > MAX_TOOLS_ENTRY_BYTES
            || !responses_tools.all_functions
            || responses_tools.echo_tools.is_empty()
        {
            return;
        }
        let head_fp = head_fp64(raw_tools);
        let tail_fp = tail_fp64(raw_tools);
        {
            let guard = self.state.read().unwrap_or_else(|e| e.into_inner());
            if guard
                .protocols
                .find_responses_tool(raw_tools, head_fp, tail_fp)
                == Some(0)
            {
                return;
            }
        }
        {
            let mut guard = self.state.write().unwrap_or_else(|e| e.into_inner());
            if let Some(pos) = guard
                .protocols
                .find_responses_tool(raw_tools, head_fp, tail_fp)
            {
                guard.protocols.rotate_responses_tool_front(pos);
                return;
            }
        }
        let charge = raw_tools.len();
        let raw_arc: Arc<[u8]> = Arc::from(raw_tools);
        let chat_tools_spec =
            Arc::new(draft.into_responses_spec(Arc::clone(&responses_tools.echo_tools)));
        let mut dropped = Vec::new();
        {
            let mut guard = self.state.write().unwrap_or_else(|e| e.into_inner());
            let p = &mut guard.protocols;
            if let Some(pos) = p.find_responses_tool(raw_tools, head_fp, tail_fp) {
                p.rotate_responses_tool_front(pos);
                return;
            }
            while p.responses_tools.len() >= MAX_TOOLS_ENTRIES
                || (p.responses_tools_bytes.saturating_add(charge) > MAX_TOOLS_TOTAL_BYTES
                    && !p.responses_tools.is_empty())
            {
                if let Some(evicted) = p.responses_tools.pop() {
                    p.responses_tools_meta.pop();
                    p.responses_tools_bytes = p
                        .responses_tools_bytes
                        .saturating_sub(evicted.raw_tools.len());
                    dropped.push(evicted);
                }
            }
            guard.next_id = guard.next_id.wrapping_add(1);
            let id = guard.next_id;
            let entry = Arc::new(RawResponsesToolsEntry {
                id,
                raw_tools: raw_arc,
                responses_tools,
                chat_tools_spec,
            });
            guard.protocols.responses_tools.insert(0, entry);
            guard.protocols.responses_tools_meta.insert(
                0,
                ToolsMeta {
                    id,
                    len: charge,
                    head_fp,
                    tail_fp,
                },
            );
            guard.protocols.responses_tools_bytes =
                guard.protocols.responses_tools_bytes.saturating_add(charge);
            self.mark_populated(POP_RESPONSES);
        }
        drop(dropped);
    }

    fn messages_api_candidates(
        &self,
        body: &[u8],
        inner_start: usize,
        prompt_cache_id: u64,
        deepseek_surface: bool,
        known_system: Option<Option<(&[u8], u64)>>,
    ) -> ([Option<Arc<RawMessagesApiEntry>>; 4], usize) {
        let mut top = TopCandidates::new();
        let remaining = body.len().saturating_sub(inner_start);
        let body_head64 =
            (remaining >= 64).then(|| head_fp64(&body[inner_start..inner_start + 64]));
        let guard = self.state.read().unwrap_or_else(|e| e.into_inner());
        let p = &guard.protocols;
        if p.messages_api.is_empty() {
            return top.into_array();
        }
        p.messages_api.collect_candidates(
            body,
            inner_start,
            prompt_cache_id,
            body_head64,
            |meta| {
                meta.deepseek_surface == deepseek_surface
                    && match known_system {
                        None => true,
                        Some(None) => meta.system_len == 0,
                        Some(Some((slice, fp))) => {
                            meta.system_fp == fp && meta.system_len == slice.len()
                        }
                    }
            },
            |entry| entry.render.is_live(),
            &mut top,
        );
        top.into_array()
    }

    fn jump_shared_messages_system(
        &self,
        body: &[u8],
        val_start: usize,
        prompt_cache_id: u64,
        deepseek_surface: bool,
    ) -> Option<Arc<SharedMessagesSystemEntry>> {
        jump_shared_entry(
            &self.state,
            body,
            val_start,
            |p| &p.shared_messages_systems,
            |e| {
                (e.prompt_cache_id == prompt_cache_id
                    && e.deepseek_surface == deepseek_surface
                    && e.render.is_live())
                .then_some((e.raw_system.as_ref(), e.head_fp, e.tail_fp))
            },
        )
    }

    fn match_shared_messages_system(
        &self,
        raw_sys: &[u8],
        prompt_cache_id: u64,
        deepseek_surface: bool,
    ) -> Option<Arc<SharedMessagesSystemEntry>> {
        if raw_sys.is_empty() {
            return None;
        }
        let sys_fp = opt_slice_fp(Some(raw_sys));
        let mut cands: [Option<Arc<SharedMessagesSystemEntry>>; 2] = [None, None];
        let mut count = 0usize;
        {
            let guard = self.state.read().unwrap_or_else(|e| e.into_inner());
            for entry in &guard.protocols.shared_messages_systems {
                if entry.prompt_cache_id != prompt_cache_id
                    || entry.deepseek_surface != deepseek_surface
                    || entry.system_fp != sys_fp
                    || entry.raw_system.len() != raw_sys.len()
                    || !entry.render.is_live()
                {
                    continue;
                }
                cands[count] = Some(Arc::clone(entry));
                count += 1;
                if count == cands.len() {
                    break;
                }
            }
        }
        cands
            .into_iter()
            .take(count)
            .flatten()
            .find(|entry| entry.raw_system.as_ref() == raw_sys)
            .inspect(|entry| bump_shared_system_hit(&entry.hits, &entry.last_hit))
    }

    fn record_shared_messages_system_locked(
        guard: &mut RawCacheState,
        raw_sys: Arc<[u8]>,
        system_fp: u64,
        deepseek_surface: bool,
        prompt_cache_id: u64,
        system_render: RawRenderHandle,
    ) -> Arc<[u8]> {
        let list = &mut guard.protocols.shared_messages_systems;
        if let Some(pos) = list.iter().position(|old| {
            old.prompt_cache_id == prompt_cache_id
                && old.deepseek_surface == deepseek_surface
                && old.system_fp == system_fp
                && old.raw_system.len() == raw_sys.len()
                && old.raw_system.as_ref() == raw_sys.as_ref()
        }) {
            if list[pos].render.same_dsml(&system_render) {
                bump_shared_system_hit(&list[pos].hits, &list[pos].last_hit);
                if pos != 0 {
                    list[..=pos].rotate_right(1);
                }
                return Arc::clone(&list[0].raw_system);
            }
            list.remove(pos);
        }
        list.retain(|old| old.render.is_live());
        while list.len() >= MAX_SHARED_SYSTEM_ENTRIES {
            if !evict_shared_system_victim(list, |e| {
                (
                    e.hits.load(Ordering::Relaxed),
                    e.last_hit.load(Ordering::Relaxed),
                )
            }) {
                break;
            }
        }
        let head_fp = head_fp64(&raw_sys);
        let tail_fp = tail_fp64(&raw_sys);
        let entry = Arc::new(SharedMessagesSystemEntry {
            prompt_cache_id,
            deepseek_surface,
            raw_system: Arc::clone(&raw_sys),
            head_fp,
            tail_fp,
            system_fp,
            render: system_render,
            hits: AtomicU64::new(0),
            last_hit: AtomicU64::new(0),
        });
        list.insert(0, entry);
        raw_sys
    }

    fn touch_messages_api_mru(&self, id: u64) {
        {
            let guard = self.state.read().unwrap_or_else(|e| e.into_inner());
            let p = &guard.protocols;
            if p.messages_api.is_head_id(id) || !p.messages_api.contains_id(id) {
                return;
            }
        }
        let mut guard = self.state.write().unwrap_or_else(|e| e.into_inner());
        guard.protocols.messages_api.promote_by_id_with_cap(
            id,
            MAX_MESSAGES_ENTRIES,
            MAX_MESSAGES_TOTAL_BYTES,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn record_messages_api_continued(
        &self,
        parent: &RawMessagesApiEntry,
        raw_inner_prefix: RawBytePrefix,
        raw_inner_bytes: &[u8],
        head_fp: u64,
        tail_fp: u64,
        canonical_msg_count: usize,
        prompt_cache_id: u64,
        render: RawRenderHandle,
    ) {
        let charge = raw_inner_bytes.len() + parent.raw_system.as_ref().map_or(0, |b| b.len());
        if raw_inner_bytes.is_empty()
            || charge > MAX_MESSAGES_ENTRY_BYTES
            || canonical_msg_count == 0
            || !render.is_live()
        {
            return;
        }
        let parent_id = parent.id;
        let deepseek_surface = parent.deepseek_surface;
        let raw_system = parent.raw_system.clone();
        let system_fp = parent.system_fp;
        let preferred_anchor = (parent.anchor_off > 0 && parent.anchor_off != SHORT_ANCHOR)
            .then_some((parent.anchor_off, parent.anchor_fp));
        let tail8 = tail8_of(raw_inner_bytes);
        let mut dropped = Vec::new();
        {
            let mut guard = self.state.write().unwrap_or_else(|e| e.into_inner());
            if let Some(old) = guard.protocols.messages_api.remove_by_id(parent_id) {
                dropped.push(old);
            }
            Self::insert_messages_api_locked(
                &mut guard,
                deepseek_surface,
                raw_system,
                system_fp,
                raw_inner_prefix,
                raw_inner_bytes,
                head_fp,
                tail_fp,
                tail8,
                preferred_anchor,
                canonical_msg_count,
                prompt_cache_id,
                render,
                true,
                &mut dropped,
            );
            self.mark_populated(POP_MESSAGES_API);
        }
        drop(dropped);
    }

    #[allow(clippy::too_many_arguments)]
    fn record_messages_api_full(
        &self,
        deepseek_surface: bool,
        raw_system: Option<&[u8]>,
        shared_system_arc: Option<Arc<[u8]>>,
        raw_inner: &[u8],
        canonical_msg_count: usize,
        prompt_cache_id: u64,
        render: RawRenderHandle,
        system_render: Option<RawRenderHandle>,
        can_share_system: bool,
    ) {
        let sys_len = shared_system_arc
            .as_ref()
            .map_or_else(|| raw_system.map_or(0, <[u8]>::len), |b| b.len());
        let charge = raw_inner.len() + sys_len;
        if raw_inner.is_empty()
            || charge > MAX_MESSAGES_ENTRY_BYTES
            || canonical_msg_count == 0
            || !render.is_live()
        {
            return;
        }
        let head_fp = head_fp64(raw_inner);
        let tail_fp = tail_fp64(raw_inner);
        let tail8 = tail8_of(raw_inner);
        let system_fp = shared_system_arc
            .as_deref()
            .map_or_else(|| opt_slice_fp(raw_system), |b| opt_slice_fp(Some(b)));
        let raw_sys_arc = shared_system_arc.or_else(|| raw_system.map(Arc::from));
        let prefix = RawBytePrefix::from_slice(raw_inner);
        let share_sys = (can_share_system && raw_sys_arc.is_some())
            .then(|| system_render.filter(is_live_single_system_dsml))
            .flatten();
        let mut dropped = Vec::new();
        {
            let mut guard = self.state.write().unwrap_or_else(|e| e.into_inner());
            let raw_sys_arc = match (raw_sys_arc, share_sys) {
                (Some(sys_arc), Some(sr)) => Some(Self::record_shared_messages_system_locked(
                    &mut guard,
                    sys_arc,
                    system_fp,
                    deepseek_surface,
                    prompt_cache_id,
                    sr,
                )),
                (sys_opt, _) => sys_opt,
            };
            Self::insert_messages_api_locked(
                &mut guard,
                deepseek_surface,
                raw_sys_arc,
                system_fp,
                prefix,
                raw_inner,
                head_fp,
                tail_fp,
                tail8,
                None,
                canonical_msg_count,
                prompt_cache_id,
                render,
                false,
                &mut dropped,
            );
            self.mark_populated(POP_MESSAGES_API);
        }
        drop(dropped);
    }

    #[allow(clippy::too_many_arguments)]
    fn insert_messages_api_locked(
        guard: &mut RawCacheState,
        deepseek_surface: bool,
        raw_system: Option<Arc<[u8]>>,
        system_fp: u64,
        raw_inner_prefix: RawBytePrefix,
        raw_inner_bytes: &[u8],
        head_fp: u64,
        tail_fp: u64,
        tail8: u64,
        preferred_anchor: Option<(usize, u64)>,
        canonical_msg_count: usize,
        prompt_cache_id: u64,
        render: RawRenderHandle,
        protected: bool,
        dropped: &mut Vec<Arc<RawMessagesApiEntry>>,
    ) {
        let p = &mut guard.protocols;
        if p.last_messages_prompt_cache_id != prompt_cache_id {
            p.sweep_dead_messages_api(dropped);
            p.last_messages_prompt_cache_id = prompt_cache_id;
        }
        let system_len = raw_system.as_ref().map_or(0, |b| b.len());
        let raw_sys_slice = raw_system.as_deref();
        let inner_len = raw_inner_bytes.len();
        let dup_key = dup_bucket_key(prompt_cache_id, inner_len, head_fp, tail_fp);
        p.messages_api.remove_duplicates(
            dup_key,
            |meta, entry| {
                meta.prompt_cache_id == prompt_cache_id
                    && meta.deepseek_surface == deepseek_surface
                    && meta.system_fp == system_fp
                    && meta.system_len == system_len
                    && meta.len == inner_len
                    && meta.head_fp == head_fp
                    && meta.tail_fp == tail_fp
                    && entry.raw_system.as_deref() == raw_sys_slice
                    && entry.raw_inner.matches(raw_inner_bytes)
            },
            dropped,
        );
        let charge = inner_len + system_len;
        if p.messages_api.len() >= MAX_MESSAGES_ENTRIES
            || p.messages_api.total_bytes().saturating_add(charge) > MAX_MESSAGES_TOTAL_BYTES
        {
            p.sweep_dead_messages_api_at_capacity(dropped);
        }
        while p.messages_api.len() >= MAX_MESSAGES_ENTRIES
            || (p.messages_api.total_bytes().saturating_add(charge) > MAX_MESSAGES_TOTAL_BYTES
                && !p.messages_api.is_empty())
        {
            if let Some(evicted) = p.messages_api.pop_lru() {
                dropped.push(evicted);
            }
        }
        let effective_preferred = preferred_anchor.or_else(|| {
            p.messages_api
                .adaptive_post_elem0_anchor(prompt_cache_id, head_fp, || {
                    post_first_element_anchor(raw_inner_bytes)
                })
        });
        let (anchor_off, anchor_fp) =
            p.messages_api
                .resolve_anchor(inner_len, head_fp, effective_preferred);
        let can_expire = render.can_expire();
        guard.next_id = guard.next_id.wrapping_add(1);
        let id = guard.next_id;
        let meta = MessagesApiMeta {
            prompt_cache_id,
            deepseek_surface,
            system_fp,
            system_len,
            len: inner_len,
            head_fp,
            tail_fp,
            tail8,
        };
        let entry = Arc::new(RawMessagesApiEntry {
            id,
            deepseek_surface,
            raw_system,
            system_fp,
            raw_inner: raw_inner_prefix,
            head_fp,
            anchor_off,
            anchor_fp,
            canonical_msg_count,
            render,
        });
        let entry_charge = entry.byte_charge();
        if protected {
            guard
                .protocols
                .messages_api
                .push_front_protected_with_expiry(
                    id,
                    entry_charge,
                    anchor_off,
                    anchor_fp,
                    dup_key,
                    meta,
                    entry,
                    MAX_MESSAGES_ENTRIES,
                    MAX_MESSAGES_TOTAL_BYTES,
                    can_expire,
                );
        } else {
            guard.protocols.messages_api.push_front_with_expiry(
                id,
                entry_charge,
                anchor_off,
                anchor_fp,
                dup_key,
                meta,
                entry,
                can_expire,
            );
        }
    }
}

struct MatchedResponsesInput {
    entry: Arc<RawResponsesInputEntry>,
    raw_inner_range: Range<usize>,
    suffix_range: Option<Range<usize>>,
}

struct MatchedSharedResponsesInstructions {
    entry: Arc<SharedResponsesInstructionsEntry>,
    input_val_range: Range<usize>,
}

struct SplicedResponsesBody {
    shell_buf: Option<ShellBuf>,
    instructions_range: Option<Range<usize>>,
    matched_input: Option<MatchedResponsesInput>,
    matched_shared_instructions: Option<MatchedSharedResponsesInstructions>,
    unmatched_input_inner: Option<Range<usize>>,
    matched_tools: Option<Arc<RawResponsesToolsEntry>>,
    tools_elided: bool,
    unmatched_tools_range: Option<Range<usize>>,
}

/// Strict order-independent top-level RFC 8259 scanner and splicer for
/// `POST /v1/responses`.
fn scan_and_splice_responses_body(
    cache: &RawChatPrefixCache,
    body: &[u8],
    prompt_cache_id: u64,
    allow_elide_tools: bool,
) -> Option<SplicedResponsesBody> {
    let mut pos = skip_json_ws(body, 0);
    if body.get(pos) != Some(&b'{') {
        return None;
    }
    pos = skip_json_ws(body, pos + 1);
    if body.get(pos) == Some(&b'}') {
        return None;
    }

    let mut seen_instructions = false;
    let mut seen_input = false;
    let mut seen_tools = false;

    let mut instructions_range: Option<Range<usize>> = None;
    let mut instructions_fp = 0u64;
    let mut prematched_shared_inst: Option<Arc<SharedResponsesInstructionsEntry>> = None;
    let mut input_inst_verified = false;
    let mut input_val_range: Option<Range<usize>> = None;
    let mut input_candidates: [Option<Arc<RawResponsesInputEntry>>; 4] = [None, None, None, None];
    let mut input_cand_count = 0usize;
    let mut pending_input_raw_inner: Option<Range<usize>> = None;
    let mut pending_input_suffix: Option<Range<usize>> = None;
    let mut unmatched_input_inner: Option<Range<usize>> = None;

    let mut matched_tools: Option<Arc<RawResponsesToolsEntry>> = None;
    let mut tools_val_range: Option<Range<usize>> = None;
    let mut unmatched_tools_range: Option<Range<usize>> = None;

    loop {
        let (key, after_key) = scan_unescaped_key(body, pos)?;
        pos = skip_json_ws(body, after_key);
        if body.get(pos) != Some(&b':') {
            return None;
        }
        pos = skip_json_ws(body, pos + 1);
        let val_start = pos;
        if val_start >= body.len() {
            return None;
        }

        if key == b"instructions" {
            if seen_instructions {
                return None;
            }
            seen_instructions = true;
            if body[val_start] == b'"' {
                if let Some(shared) =
                    cache.jump_shared_responses_instructions(body, val_start, prompt_cache_id)
                {
                    let val_end = val_start + shared.raw_instructions.len();
                    instructions_range = Some(val_start..val_end);
                    instructions_fp = shared.instructions_fp;
                    prematched_shared_inst = Some(shared);
                    pos = val_end;
                } else {
                    let val_end = skip_json_string(body, val_start)?;
                    if &body[val_start..val_end] != b"\"\"" {
                        instructions_fp = opt_slice_fp(Some(&body[val_start..val_end]));
                        instructions_range = Some(val_start..val_end);
                    }
                    pos = val_end;
                }
            } else if let Some(val_end) = is_exact_null(body, val_start) {
                pos = val_end;
            } else {
                return None;
            }
        } else if key == b"input" {
            if seen_input {
                return None;
            }
            seen_input = true;
            if body[val_start] == b'[' {
                let inner_start = skip_json_ws(body, val_start + 1);
                let known_inst = if seen_instructions {
                    Some(
                        instructions_range
                            .as_ref()
                            .map(|r| (&body[r.clone()], instructions_fp)),
                    )
                } else {
                    None
                };
                let (cands, cand_count) = cache.responses_input_candidates(
                    body,
                    inner_start,
                    prompt_cache_id,
                    known_inst,
                );
                let mut matched_len: Option<usize> = None;
                for entry in cands.into_iter().take(cand_count).flatten() {
                    let n = entry.raw_inner.len();
                    if let Some(best_n) = matched_len {
                        if n < best_n {
                            break;
                        }
                    }
                    if entry.raw_inner.matches(&body[inner_start..inner_start + n]) {
                        if let Some(expected_inst) = known_inst {
                            let inst_ok = match (&prematched_shared_inst, &entry.raw_instructions) {
                                (Some(sh), Some(ri)) if Arc::ptr_eq(ri, &sh.raw_instructions) => {
                                    true
                                }
                                _ => {
                                    entry.raw_instructions.as_deref()
                                        == expected_inst.map(|(s, _)| s)
                                }
                            };
                            if !inst_ok {
                                continue;
                            }
                            input_inst_verified = true;
                        }
                        matched_len = Some(n);
                        input_candidates[input_cand_count] = Some(entry);
                        input_cand_count += 1;
                        if seen_instructions {
                            break;
                        }
                    }
                }
                if let Some(n) = matched_len {
                    let after_prefix = inner_start + n;
                    let delim = skip_json_ws(body, after_prefix);
                    let (val_end, raw_inner_range, suffix_range) = match body.get(delim) {
                        Some(&b']') => (delim + 1, inner_start..after_prefix, None),
                        Some(&b',') => {
                            let suffix_start = delim + 1;
                            let arr_close = scan_array_tail_close(body, suffix_start)?;
                            let inner_end = trim_end_json_ws(body, arr_close);
                            (
                                arr_close + 1,
                                inner_start..inner_end,
                                Some(suffix_start..arr_close),
                            )
                        }
                        _ => return None,
                    };
                    input_val_range = Some(val_start..val_end);
                    pending_input_raw_inner = Some(raw_inner_range);
                    pending_input_suffix = suffix_range;
                    pos = val_end;
                } else {
                    let val_end = skip_json_value(body, val_start)?;
                    input_val_range = Some(val_start..val_end);
                    let inner_end = trim_end_json_ws(body, val_end - 1);
                    if inner_end > inner_start {
                        unmatched_input_inner = Some(inner_start..inner_end);
                    }
                    pos = val_end;
                }
            } else {
                let val_end = skip_json_value(body, val_start)?;
                if body[val_start] == b'"' {
                    input_val_range = Some(val_start..val_end);
                }
                pos = val_end;
            }
        } else if key == b"tools" {
            if seen_tools {
                return None;
            }
            seen_tools = true;
            let mut hit: Option<Arc<RawResponsesToolsEntry>> = None;
            if body[val_start] == b'[' {
                let (cands, cand_count) = cache.responses_tool_candidates(body, val_start);
                for entry in cands.into_iter().take(cand_count).flatten() {
                    let n = entry.raw_tools.len();
                    if &body[val_start..val_start + n] == entry.raw_tools.as_ref() {
                        hit = Some(entry);
                        break;
                    }
                }
            }
            if let Some(entry) = hit {
                let val_end = val_start + entry.raw_tools.len();
                tools_val_range = Some(val_start..val_end);
                matched_tools = Some(entry);
                pos = val_end;
            } else {
                let val_end = skip_json_value(body, val_start)?;
                if body[val_start] == b'[' {
                    unmatched_tools_range = Some(val_start..val_end);
                }
                pos = val_end;
            }
        } else {
            pos = skip_json_value(body, val_start)?;
        }

        pos = skip_json_ws(body, pos);
        match body.get(pos) {
            Some(&b',') => {
                pos = skip_json_ws(body, pos + 1);
                if body.get(pos) == Some(&b'}') {
                    return None;
                }
            }
            Some(&b'}') => {
                pos = skip_json_ws(body, pos + 1);
                if pos != body.len() {
                    return None;
                }
                break;
            }
            _ => return None,
        }
    }

    let final_inst_slice = instructions_range.as_ref().map(|r| &body[r.clone()]);
    let matched_input = if input_inst_verified {
        input_candidates[0].take()
    } else {
        input_candidates
            .into_iter()
            .take(input_cand_count)
            .flatten()
            .find(
                |entry| match (&prematched_shared_inst, &entry.raw_instructions) {
                    (Some(sh), Some(ri)) if Arc::ptr_eq(ri, &sh.raw_instructions) => true,
                    _ => entry.raw_instructions.as_deref() == final_inst_slice,
                },
            )
    }
    .and_then(|entry| {
        pending_input_raw_inner
            .clone()
            .map(|raw_inner_range| MatchedResponsesInput {
                entry,
                raw_inner_range,
                suffix_range: pending_input_suffix.clone(),
            })
    });
    if matched_input.is_none() && unmatched_input_inner.is_none() {
        unmatched_input_inner = pending_input_raw_inner;
    }

    let matched_shared_instructions = if matched_input.is_none() {
        match (final_inst_slice, input_val_range.clone()) {
            (Some(inst_slice), Some(in_range)) => {
                let shared = match prematched_shared_inst {
                    Some(sh) => {
                        bump_shared_system_hit(&sh.hits, &sh.last_hit);
                        Some(sh)
                    }
                    None => cache.match_shared_responses_instructions(inst_slice, prompt_cache_id),
                };
                shared.map(|entry| MatchedSharedResponsesInstructions {
                    entry,
                    input_val_range: in_range,
                })
            }
            _ => None,
        }
    } else {
        None
    };

    if matched_input.is_none() && matched_shared_instructions.is_none() && matched_tools.is_none() {
        return None;
    }

    let tools_elided = matched_tools.is_some() && allow_elide_tools;
    let mut elisions: [(Range<usize>, &[u8]); 3] = [(0..0, b""), (0..0, b""), (0..0, b"")];
    let mut elision_len = 0usize;
    if matched_input.is_some() || matched_shared_instructions.is_some() {
        if let Some(r) = input_val_range {
            elisions[elision_len] = (r, b"[]");
            elision_len += 1;
        }
        if let Some(r) = instructions_range.clone() {
            elisions[elision_len] = (r, b"\"\"");
            elision_len += 1;
        }
    }
    if tools_elided {
        if let Some(r) = tools_val_range {
            elisions[elision_len] = (r, b"[]");
            elision_len += 1;
        }
    }
    let shell_buf =
        (elision_len > 0).then(|| splice_elided_spans(body, &mut elisions[..elision_len]));

    Some(SplicedResponsesBody {
        shell_buf,
        instructions_range,
        matched_input,
        matched_shared_instructions,
        unmatched_input_inner,
        matched_tools,
        tools_elided,
        unmatched_tools_range,
    })
}

/// Pure top-level span finder used after a cold full Responses admission
/// succeeds so Turn 1 populates [`RawChatPrefixCache`].
fn scan_responses_raw_spans(
    body: &[u8],
) -> Option<(
    Option<Range<usize>>,
    Option<Range<usize>>,
    Option<Range<usize>>,
)> {
    let mut pos = skip_json_ws(body, 0);
    if body.get(pos) != Some(&b'{') {
        return None;
    }
    pos = skip_json_ws(body, pos + 1);
    if body.get(pos) == Some(&b'}') {
        return None;
    }

    let mut instructions_range: Option<Range<usize>> = None;
    let mut input_inner: Option<Range<usize>> = None;
    let mut tools_range: Option<Range<usize>> = None;
    let mut seen_instructions = false;
    let mut seen_input = false;
    let mut seen_tools = false;

    loop {
        let (key, after_key) = scan_unescaped_key(body, pos)?;
        pos = skip_json_ws(body, after_key);
        if body.get(pos) != Some(&b':') {
            return None;
        }
        pos = skip_json_ws(body, pos + 1);
        let val_start = pos;
        let val_end = skip_json_value(body, val_start)?;
        if key == b"instructions" {
            if seen_instructions {
                return None;
            }
            seen_instructions = true;
            if body[val_start] == b'"' && &body[val_start..val_end] != b"\"\"" {
                instructions_range = Some(val_start..val_end);
            } else if body[val_start] != b'"' && &body[val_start..val_end] != b"null" {
                return None;
            }
        } else if key == b"input" {
            if seen_input {
                return None;
            }
            seen_input = true;
            if body[val_start] == b'[' && val_end >= val_start + 2 {
                let inner_start = skip_json_ws(body, val_start + 1);
                let inner_end = trim_end_json_ws(body, val_end - 1);
                if inner_end > inner_start {
                    input_inner = Some(inner_start..inner_end);
                }
            }
        } else if key == b"tools" {
            if seen_tools {
                return None;
            }
            seen_tools = true;
            if body[val_start] == b'[' && val_end >= val_start + 2 {
                let inner_start = skip_json_ws(body, val_start + 1);
                let inner_end = trim_end_json_ws(body, val_end - 1);
                if inner_end > inner_start {
                    tools_range = Some(val_start..val_end);
                }
            }
        }
        pos = skip_json_ws(body, val_end);
        match body.get(pos) {
            Some(&b',') => {
                pos = skip_json_ws(body, pos + 1);
                if body.get(pos) == Some(&b'}') {
                    return None;
                }
            }
            Some(&b'}') => {
                pos = skip_json_ws(body, pos + 1);
                if pos != body.len() {
                    return None;
                }
                break;
            }
            _ => return None,
        }
    }
    Some((instructions_range, input_inner, tools_range))
}

/// Attempt to admit a raw UTF-8/JSON `POST /v1/responses` body directly
/// through [`RawChatPrefixCache`] without parsing historical `input`,
/// `instructions`, or cached flat `tools` into a JSON DOM.
#[allow(clippy::too_many_arguments)]
pub(crate) fn admit_responses_raw_bytes<C: ChatInputContext>(
    serving: &C,
    tokenizer: &ember_core::Tokenizer,
    headers: &str,
    body: &[u8],
    stamp: &RequestStamp,
    keep_payload: bool,
    allow_elide_tools: bool,
) -> RawResponsesAdmit {
    if keep_payload || !serving.chat().is_native() {
        return RawResponsesAdmit::Fallback;
    }
    let cache = serving.raw_body_cache();
    if !cache.is_responses_populated() {
        return RawResponsesAdmit::Fallback;
    }
    let prompt_cache_id = serving
        .prompt_tokens()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .id();
    let Some(spliced) =
        scan_and_splice_responses_body(cache, body, prompt_cache_id, allow_elide_tools)
    else {
        return RawResponsesAdmit::Fallback;
    };

    let shell_req: Arc<Value> = match spliced.shell_buf.as_ref().map(ShellBuf::as_slice) {
        Some(buf) => match cache.lookup_or_parse_protocol_shell(buf) {
            Some(v) => v,
            None => return RawResponsesAdmit::Fallback,
        },
        None => match parse_batch_json(body) {
            Ok(v) => Arc::new(v),
            Err(_) => return RawResponsesAdmit::Fallback,
        },
    };
    // Preserve exact error precedence for SSE stream resume across single and
    // batch routes by letting the full path reject `Last-Event-ID`.
    if requests_stream_resume(headers, &shell_req) {
        return RawResponsesAdmit::Fallback;
    }

    let Some(controls) = parse_responses_fast_controls(&shell_req) else {
        return RawResponsesAdmit::Fallback;
    };

    // Resolve tools: either prematched raw flat tools, or parse from `shell_req`.
    let (raw_tools_present, cached_responses_tools) = if let Some(tool_entry) =
        spliced.matched_tools.as_ref()
    {
        if validate_cached_tool_choice(&controls.tool_choice, Some(&tool_entry.responses_tools))
            .is_err()
        {
            return RawResponsesAdmit::Fallback;
        }
        if spliced.tools_elided && controls.tool_choice == ResponsesToolChoice::None {
            return RawResponsesAdmit::Fallback;
        }
        (true, Some(Arc::clone(&tool_entry.responses_tools)))
    } else {
        let present = controls.raw_tools.is_some_and(|v| !v.is_null());
        if present {
            let Some(entries) = controls.raw_tools.and_then(Value::as_array) else {
                return RawResponsesAdmit::Fallback;
            };
            if entries.is_empty() {
                if validate_cached_tool_choice(&controls.tool_choice, None).is_err() {
                    return RawResponsesAdmit::Fallback;
                }
                (true, None)
            } else {
                let Ok(cached) = lookup_or_validate_responses_tools(entries) else {
                    return RawResponsesAdmit::Fallback;
                };
                if !cached.all_functions
                    || validate_cached_tool_choice(&controls.tool_choice, Some(&cached)).is_err()
                {
                    return RawResponsesAdmit::Fallback;
                }
                (true, Some(cached))
            }
        } else {
            if validate_cached_tool_choice(&controls.tool_choice, None).is_err() {
                return RawResponsesAdmit::Fallback;
            }
            (false, None)
        }
    };

    let (
        canonical_msgs,
        images,
        suffix_msgs,
        new_last_absorbs_fc,
        unmatched_raw_items_absorbs,
        unmatched_can_share_inst,
        shared_seen_ids,
    ) = if let Some(matched) = spliced.matched_input.as_ref() {
        match matched.suffix_range.as_ref() {
            Some(range) => {
                let Some(suffix_raw_items) =
                    parse_json_comma_separated_values(&body[range.clone()])
                else {
                    return RawResponsesAdmit::Fallback;
                };
                let mut suffix_chat_msgs = Vec::with_capacity(suffix_raw_items.len());
                let mut suffix_images = Vec::new();
                let mut non_system = matched.entry.canonical_msg_count;
                let mut dummy_sys = String::new();
                if translate_responses_input_items(
                    &suffix_raw_items,
                    &mut dummy_sys,
                    &mut suffix_chat_msgs,
                    &mut suffix_images,
                    &mut non_system,
                    matched.entry.last_absorbs_fc,
                    true,
                )
                .is_none()
                {
                    return RawResponsesAdmit::Fallback;
                }
                if !suffix_images.is_empty() || suffix_chat_msgs.is_empty() {
                    return RawResponsesAdmit::Fallback;
                }
                let absorbs = responses_last_absorbs_fc(&suffix_raw_items, &suffix_chat_msgs);
                (
                    Vec::new(),
                    Vec::new(),
                    suffix_chat_msgs,
                    Some(absorbs),
                    None,
                    false,
                    None,
                )
            }
            None => (Vec::new(), Vec::new(), Vec::new(), None, None, false, None),
        }
    } else if let Some(shared) = spliced.matched_shared_instructions.as_ref() {
        // Shared leading `"instructions"` preamble hit: parse ONLY the Turn-1
        // `"input"` value directly from `body` and fail closed on any
        // `system`/`developer` role or image.
        let input_val: Value = match serde_json::from_slice(&body[shared.input_val_range.clone()]) {
            Ok(v) => v,
            Err(_) => return RawResponsesAdmit::Fallback,
        };
        let (suffix_chat_msgs, absorbs) = match input_val {
            Value::String(text) => {
                if text.is_empty() {
                    return RawResponsesAdmit::Fallback;
                }
                let mut turn = serde_json::Map::with_capacity(2);
                turn.insert("role".into(), Value::String("user".into()));
                turn.insert("content".into(), Value::String(text));
                (vec![Value::Object(turn)], None)
            }
            Value::Array(items) => {
                if items.is_empty() {
                    return RawResponsesAdmit::Fallback;
                }
                let mut suffix_chat_msgs = Vec::with_capacity(items.len());
                let mut suffix_images = Vec::new();
                let mut non_system = 0usize;
                let mut dummy_sys = String::new();
                if translate_responses_input_items(
                    &items,
                    &mut dummy_sys,
                    &mut suffix_chat_msgs,
                    &mut suffix_images,
                    &mut non_system,
                    false,
                    true,
                )
                .is_none()
                {
                    return RawResponsesAdmit::Fallback;
                }
                if !suffix_images.is_empty() || suffix_chat_msgs.is_empty() || non_system == 0 {
                    return RawResponsesAdmit::Fallback;
                }
                let absorbs = responses_last_absorbs_fc(&items, &suffix_chat_msgs);
                (suffix_chat_msgs, Some(absorbs))
            }
            _ => return RawResponsesAdmit::Fallback,
        };
        let seen = if suffix_chat_msgs
            .iter()
            .any(|m| m.get("tool_calls").is_some())
        {
            Arc::new(collect_tool_call_ids(&suffix_chat_msgs))
        } else {
            empty_tool_call_ids()
        };
        (
            Vec::new(),
            Vec::new(),
            suffix_chat_msgs,
            None,
            absorbs,
            false,
            Some(seen),
        )
    } else {
        // Unmatched `input` (only `tools` matched): translate full `input`
        // from `shell_req`.
        let Some(input_val) = controls.raw_input.filter(|v| !v.is_null()) else {
            return RawResponsesAdmit::Fallback;
        };
        let mut system = controls.instructions.to_string();
        let has_nonempty_inst = !system.is_empty() && spliced.instructions_range.is_some();
        let mut images = Vec::new();
        let mut messages: Vec<Value>;
        let mut non_system_count = 0usize;
        let mut absorbs_fc: Option<bool> = None;
        let can_share_inst: bool;
        if let Some(text) = input_val.as_str() {
            messages = Vec::with_capacity(2);
            if !text.is_empty() {
                if !system.is_empty() {
                    let mut turn = serde_json::Map::with_capacity(2);
                    turn.insert("role".into(), Value::String("system".into()));
                    turn.insert("content".into(), Value::String(std::mem::take(&mut system)));
                    messages.push(Value::Object(turn));
                }
                let mut turn = serde_json::Map::with_capacity(2);
                turn.insert("role".into(), Value::String("user".into()));
                turn.insert("content".into(), Value::String(text.to_string()));
                messages.push(Value::Object(turn));
                non_system_count = 1;
            }
            can_share_inst = has_nonempty_inst && !text.is_empty();
        } else {
            let Some(items) = input_val.as_array() else {
                return RawResponsesAdmit::Fallback;
            };
            messages = Vec::with_capacity(items.len() + usize::from(!system.is_empty()));
            if translate_responses_input_items(
                items,
                &mut system,
                &mut messages,
                &mut images,
                &mut non_system_count,
                false,
                false,
            )
            .is_none()
            {
                return RawResponsesAdmit::Fallback;
            }
            absorbs_fc = Some(responses_last_absorbs_fc(items, &messages));
            can_share_inst = has_nonempty_inst && !responses_items_have_system_role(items);
        }
        if non_system_count == 0 {
            return RawResponsesAdmit::Fallback;
        }
        (
            messages,
            images,
            Vec::new(),
            None,
            absorbs_fc,
            can_share_inst,
            None,
        )
    };

    let prebuilt_chat_tools = (!spliced.tools_elided)
        .then(|| {
            spliced
                .matched_tools
                .as_ref()
                .and_then(|t| t.chat_tools_spec.tools_json())
        })
        .flatten();
    let Some((canonical, plan)) = build_responses_chat_and_plan(
        &controls,
        canonical_msgs,
        images,
        cached_responses_tools.clone(),
        raw_tools_present,
        spliced.tools_elided,
        prebuilt_chat_tools,
        stamp,
    ) else {
        return RawResponsesAdmit::Fallback;
    };

    let messages_elided =
        spliced.matched_input.is_some() || spliced.matched_shared_instructions.is_some();
    let elided = ElidedBodyFields {
        messages: messages_elided,
        tools_declared: spliced.tools_elided.then(|| {
            spliced
                .matched_tools
                .as_ref()
                .expect("tools_elided implies matched_tools")
                .chat_tools_spec
                .declared_len()
        }),
    };
    let parent_input = spliced.matched_input.as_ref().map(|m| {
        (
            Arc::clone(&m.entry),
            m.raw_inner_range.clone(),
            m.suffix_range.is_some(),
        )
    });
    let shared_inst_arc = spliced
        .matched_shared_instructions
        .as_ref()
        .map(|s| Arc::clone(&s.entry.raw_instructions));
    let matched_tool_id = spliced.matched_tools.as_ref().map(|t| t.id);

    let prematched_messages = if let Some(m) = spliced.matched_input {
        Some(PrematchedMessages {
            prefix_len: m.entry.canonical_msg_count,
            suffix: suffix_msgs,
            seen_tool_call_ids: Arc::clone(&m.entry.seen_tool_call_ids),
            render: m.entry.render.clone(),
        })
    } else if let Some(shared) = spliced.matched_shared_instructions {
        Some(PrematchedMessages {
            prefix_len: 1,
            suffix: suffix_msgs,
            seen_tool_call_ids: empty_tool_call_ids(),
            render: shared.entry.render.clone(),
        })
    } else {
        None
    };

    let prematched = PrematchedChatRaw {
        messages: prematched_messages,
        tools: spliced
            .matched_tools
            .map(|t| Arc::clone(&t.chat_tools_spec)),
        tools_elided: spliced.tools_elided,
    };

    let outcome = chat_input_with_raw(
        serving,
        tokenizer,
        &canonical,
        "/v1/responses",
        Some(&prematched),
        true,
    );
    drop(prematched);

    let (input, mut hint) = match outcome {
        Ok(ChatInputRawOutcome::Admitted(input, hint)) => (input, hint),
        Ok(ChatInputRawOutcome::Fallback) => return RawResponsesAdmit::Fallback,
        Err(error) => return RawResponsesAdmit::Rejected(map_responses_chat_error(error)),
    };

    debug_assert!(!(spliced.tools_elided && input.native.is_none()));

    if input.grammar.is_none() && input.images.is_empty() && input.audio.is_none() {
        let inst_slice = spliced
            .instructions_range
            .as_ref()
            .map(|r| &body[r.clone()]);
        if let Some((parent_entry, raw_inner_range, had_suffix)) = parent_input {
            if had_suffix {
                let mut recorded = false;
                if let (Some(hint), Some(absorbs)) = (hint.as_mut(), new_last_absorbs_fc) {
                    if let Some(render) = hint.render.take() {
                        let full_inner = &body[raw_inner_range];
                        let parent_len = parent_entry.raw_inner.len();
                        if full_inner.len() > parent_len {
                            let new_prefix =
                                parent_entry.raw_inner.extended(&full_inner[parent_len..]);
                            let head_fp = if parent_len >= 64 {
                                parent_entry.head_fp
                            } else {
                                head_fp64(full_inner)
                            };
                            let tail_fp = tail_fp64(full_inner);
                            cache.record_responses_input_continued(
                                parent_entry,
                                std::mem::take(&mut hint.new_tool_call_ids),
                                new_prefix,
                                full_inner,
                                head_fp,
                                tail_fp,
                                hint.msg_count,
                                absorbs,
                                hint.prompt_cache_id,
                                render,
                                matched_tool_id,
                            );
                            recorded = true;
                        }
                    }
                }
                if !recorded {
                    cache.touch_responses_mru(None, matched_tool_id);
                }
            } else {
                let parent_id = parent_entry.id;
                drop(parent_entry);
                cache.touch_responses_mru(Some(parent_id), matched_tool_id);
            }
        } else if let Some(shared_arc) = shared_inst_arc {
            let mut recorded = false;
            if let (Some(inner_range), Some(hint), Some(absorbs), Some(seen)) = (
                spliced.unmatched_input_inner,
                hint.as_mut(),
                unmatched_raw_items_absorbs,
                shared_seen_ids,
            ) {
                if let Some(render) = hint.render.take() {
                    if hint.msg_count > 1 {
                        cache.record_responses_input_full(
                            None,
                            Some(shared_arc),
                            &body[inner_range],
                            hint.msg_count,
                            absorbs,
                            hint.prompt_cache_id,
                            seen,
                            render,
                            None,
                            false,
                            matched_tool_id,
                        );
                        recorded = true;
                    }
                }
            }
            if !recorded {
                cache.touch_responses_mru(None, matched_tool_id);
            }
        } else if let (Some(inner_range), Some(hint), Some(absorbs)) = (
            spliced.unmatched_input_inner,
            hint.as_mut(),
            unmatched_raw_items_absorbs,
        ) {
            let mut recorded = false;
            if let (Some(render), Some(canon_list)) = (
                hint.render.take(),
                canonical.get("messages").and_then(Value::as_array),
            ) {
                if !canon_list.is_empty() && canon_list.len() == hint.msg_count {
                    let seen = Arc::new(collect_tool_call_ids(canon_list));
                    let can_share = unmatched_can_share_inst
                        && canon_list.len() >= 2
                        && canon_list[0].get("role").and_then(Value::as_str) == Some("system");
                    cache.record_responses_input_full(
                        inst_slice,
                        None,
                        &body[inner_range],
                        hint.msg_count,
                        absorbs,
                        hint.prompt_cache_id,
                        seen,
                        render,
                        hint.system_render.take(),
                        can_share,
                        matched_tool_id,
                    );
                    recorded = true;
                }
            }
            if !recorded {
                cache.touch_responses_mru(None, matched_tool_id);
            }
        } else {
            if unmatched_can_share_inst {
                if let (Some(inst), Some(hint)) = (inst_slice, hint.as_mut()) {
                    if let Some(sys_render) = hint.system_render.take() {
                        cache.record_shared_responses_instructions_only(
                            inst,
                            hint.prompt_cache_id,
                            sys_render,
                        );
                    }
                }
            }
            cache.touch_responses_mru(None, matched_tool_id);
        }

        if let (Some(tr), Some(resp_tools), Some(draft)) = (
            spliced.unmatched_tools_range,
            cached_responses_tools,
            hint.and_then(|h| h.tools_draft),
        ) {
            cache.record_responses_tools_draft(&body[tr], resp_tools, draft);
        }
    }

    RawResponsesAdmit::Admitted {
        req: canonical,
        input,
        plan,
        elided,
    }
}

/// Populate [`RawChatPrefixCache`] after a cold full Responses admission
/// succeeded through the fast Responses parser.
#[allow(clippy::too_many_arguments)]
pub(crate) fn record_responses_raw_body_from_full(
    cache: &RawChatPrefixCache,
    body: &[u8],
    wire_req: &Value,
    canonical: &Value,
    hint: &RawRecordHint,
    cached_tools: Option<Arc<CachedResponsesTools>>,
    input: &ChatInput,
    fast_ok: bool,
    keep_payload: bool,
) {
    if !fast_ok
        || keep_payload
        || input.grammar.is_some()
        || !input.images.is_empty()
        || input.audio.is_some()
    {
        return;
    }
    if hint.render.is_none() && hint.tools_draft.is_none() && hint.system_render.is_none() {
        return;
    }
    let Some((instructions_range, input_inner, tools_range)) = scan_responses_raw_spans(body)
    else {
        return;
    };
    let inst_slice = instructions_range.as_ref().map(|r| &body[r.clone()]);
    if let (Some(inner_range), Some(render), Some(raw_items), Some(canon_list)) = (
        input_inner,
        hint.render.clone(),
        wire_req.get("input").and_then(Value::as_array),
        canonical.get("messages").and_then(Value::as_array),
    ) {
        if !raw_items.is_empty() && !canon_list.is_empty() && canon_list.len() == hint.msg_count {
            let seen = Arc::new(collect_tool_call_ids(canon_list));
            let absorbs = responses_last_absorbs_fc(raw_items, canon_list);
            let can_share = inst_slice.is_some()
                && !responses_items_have_system_role(raw_items)
                && canon_list.len() >= 2
                && canon_list[0].get("role").and_then(Value::as_str) == Some("system")
                && canon_list[0]
                    .get("content")
                    .and_then(Value::as_str)
                    .is_some_and(|s| !s.is_empty());
            cache.record_responses_input_full(
                inst_slice,
                None,
                &body[inner_range],
                hint.msg_count,
                absorbs,
                hint.prompt_cache_id,
                seen,
                render,
                hint.system_render.clone(),
                can_share,
                None,
            );
        }
    } else if let (Some(inst), Some(sys_render), Some(canon_list)) = (
        inst_slice,
        hint.system_render.clone(),
        canonical.get("messages").and_then(Value::as_array),
    ) {
        let string_input_ok = wire_req
            .get("input")
            .and_then(Value::as_str)
            .is_some_and(|s| !s.is_empty());
        if string_input_ok
            && canon_list.len() >= 2
            && canon_list[0].get("role").and_then(Value::as_str) == Some("system")
            && canon_list[0]
                .get("content")
                .and_then(Value::as_str)
                .is_some_and(|s| !s.is_empty())
        {
            cache.record_shared_responses_instructions_only(inst, hint.prompt_cache_id, sys_render);
        }
    }
    if let (Some(tr), Some(resp_tools), Some(draft)) =
        (tools_range, cached_tools, hint.tools_draft.clone())
    {
        cache.record_responses_tools_draft(&body[tr], resp_tools, draft);
    }
}

enum MessagesApiMatch {
    Prefix {
        entry: Arc<RawMessagesApiEntry>,
        raw_inner_range: Range<usize>,
        suffix_range: Option<Range<usize>>,
    },
    SharedSystem {
        entry: Arc<SharedMessagesSystemEntry>,
        raw_inner_range: Range<usize>,
        messages_val_range: Range<usize>,
    },
}

struct SplicedMessagesApiBody {
    shell_buf: ShellBuf,
    matched: MessagesApiMatch,
}

/// Strict order-independent top-level RFC 8259 scanner and splicer for
/// `POST /v1/messages` and `POST /anthropic/v1/messages`.
fn scan_and_splice_messages_body(
    cache: &RawChatPrefixCache,
    body: &[u8],
    prompt_cache_id: u64,
    deepseek_surface: bool,
) -> Option<SplicedMessagesApiBody> {
    let mut pos = skip_json_ws(body, 0);
    if body.get(pos) != Some(&b'{') {
        return None;
    }
    pos = skip_json_ws(body, pos + 1);
    if body.get(pos) == Some(&b'}') {
        return None;
    }

    let mut seen_system = false;
    let mut seen_messages = false;

    let mut system_range: Option<Range<usize>> = None;
    let mut system_fp = 0u64;
    let mut prematched_shared_sys: Option<Arc<SharedMessagesSystemEntry>> = None;
    let mut msg_sys_verified = false;
    let mut messages_val_range: Option<Range<usize>> = None;
    let mut msg_candidates: [Option<Arc<RawMessagesApiEntry>>; 4] = [None, None, None, None];
    let mut msg_cand_count = 0usize;
    let mut pending_raw_inner: Option<Range<usize>> = None;
    let mut pending_suffix: Option<Range<usize>> = None;
    let mut unmatched_messages_inner: Option<Range<usize>> = None;

    loop {
        let (key, after_key) = scan_unescaped_key(body, pos)?;
        pos = skip_json_ws(body, after_key);
        if body.get(pos) != Some(&b':') {
            return None;
        }
        pos = skip_json_ws(body, pos + 1);
        let val_start = pos;
        if val_start >= body.len() {
            return None;
        }

        if key == b"system" {
            if seen_system {
                return None;
            }
            seen_system = true;
            if matches!(body[val_start], b'"' | b'[') {
                if let Some(shared) = cache.jump_shared_messages_system(
                    body,
                    val_start,
                    prompt_cache_id,
                    deepseek_surface,
                ) {
                    let val_end = val_start + shared.raw_system.len();
                    system_range = Some(val_start..val_end);
                    system_fp = shared.system_fp;
                    prematched_shared_sys = Some(shared);
                    pos = val_end;
                } else {
                    let val_end = if body[val_start] == b'"' {
                        skip_json_string(body, val_start)?
                    } else {
                        skip_json_value(body, val_start)?
                    };
                    system_fp = opt_slice_fp(Some(&body[val_start..val_end]));
                    system_range = Some(val_start..val_end);
                    pos = val_end;
                }
            } else if let Some(val_end) = is_exact_null(body, val_start) {
                pos = val_end;
            } else {
                return None;
            }
        } else if key == b"messages" {
            if seen_messages {
                return None;
            }
            seen_messages = true;
            if body[val_start] != b'[' {
                return None;
            }
            let inner_start = skip_json_ws(body, val_start + 1);
            let known_sys = if seen_system {
                Some(system_range.as_ref().map(|r| (&body[r.clone()], system_fp)))
            } else {
                None
            };
            let (cands, cand_count) = cache.messages_api_candidates(
                body,
                inner_start,
                prompt_cache_id,
                deepseek_surface,
                known_sys,
            );
            let mut matched_len: Option<usize> = None;
            for entry in cands.into_iter().take(cand_count).flatten() {
                let n = entry.raw_inner.len();
                if let Some(best_n) = matched_len {
                    if n < best_n {
                        break;
                    }
                }
                if entry.raw_inner.matches(&body[inner_start..inner_start + n]) {
                    if let Some(expected_sys) = known_sys {
                        let sys_ok = match (&prematched_shared_sys, &entry.raw_system) {
                            (Some(sh), Some(rs)) if Arc::ptr_eq(rs, &sh.raw_system) => true,
                            _ => entry.raw_system.as_deref() == expected_sys.map(|(s, _)| s),
                        };
                        if !sys_ok {
                            continue;
                        }
                        msg_sys_verified = true;
                    }
                    matched_len = Some(n);
                    msg_candidates[msg_cand_count] = Some(entry);
                    msg_cand_count += 1;
                    if seen_system {
                        break;
                    }
                }
            }
            if let Some(n) = matched_len {
                let after_prefix = inner_start + n;
                let delim = skip_json_ws(body, after_prefix);
                let (val_end, raw_inner_range, suffix_range) = match body.get(delim) {
                    Some(&b']') => (delim + 1, inner_start..after_prefix, None),
                    Some(&b',') => {
                        let suffix_start = delim + 1;
                        let arr_close = scan_array_tail_close(body, suffix_start)?;
                        let inner_end = trim_end_json_ws(body, arr_close);
                        (
                            arr_close + 1,
                            inner_start..inner_end,
                            Some(suffix_start..arr_close),
                        )
                    }
                    _ => return None,
                };
                messages_val_range = Some(val_start..val_end);
                pending_raw_inner = Some(raw_inner_range);
                pending_suffix = suffix_range;
                pos = val_end;
            } else {
                let val_end = skip_json_value(body, val_start)?;
                messages_val_range = Some(val_start..val_end);
                let inner_end = trim_end_json_ws(body, val_end - 1);
                if inner_end > inner_start {
                    unmatched_messages_inner = Some(inner_start..inner_end);
                }
                pos = val_end;
            }
        } else {
            pos = skip_json_value(body, val_start)?;
        }

        pos = skip_json_ws(body, pos);
        match body.get(pos) {
            Some(&b',') => {
                pos = skip_json_ws(body, pos + 1);
                if body.get(pos) == Some(&b'}') {
                    return None;
                }
            }
            Some(&b'}') => {
                pos = skip_json_ws(body, pos + 1);
                if pos != body.len() {
                    return None;
                }
                break;
            }
            _ => return None,
        }
    }

    let msg_range = messages_val_range?;
    let final_sys_slice = system_range.as_ref().map(|r| &body[r.clone()]);
    let matched = if let Some(entry) = if msg_sys_verified {
        msg_candidates[0].take()
    } else {
        msg_candidates
            .into_iter()
            .take(msg_cand_count)
            .flatten()
            .find(|e| match (&prematched_shared_sys, &e.raw_system) {
                (Some(sh), Some(rs)) if Arc::ptr_eq(rs, &sh.raw_system) => true,
                _ => e.raw_system.as_deref() == final_sys_slice,
            })
    } {
        MessagesApiMatch::Prefix {
            entry,
            raw_inner_range: pending_raw_inner?,
            suffix_range: pending_suffix,
        }
    } else {
        let sys_slice = final_sys_slice?;
        let raw_inner_range = unmatched_messages_inner.or(pending_raw_inner)?;
        let shared = match prematched_shared_sys {
            Some(sh) => {
                bump_shared_system_hit(&sh.hits, &sh.last_hit);
                sh
            }
            None => {
                cache.match_shared_messages_system(sys_slice, prompt_cache_id, deepseek_surface)?
            }
        };
        MessagesApiMatch::SharedSystem {
            entry: shared,
            raw_inner_range,
            messages_val_range: msg_range.clone(),
        }
    };

    let mut elisions: [(Range<usize>, &[u8]); 2] = [(msg_range, b"[]"), (0..0, b"")];
    let mut elision_len = 1usize;
    if let Some(sys_r) = system_range {
        elisions[elision_len] = (sys_r, b"null");
        elision_len += 1;
    }
    let shell_buf = splice_elided_spans(body, &mut elisions[..elision_len]);

    Some(SplicedMessagesApiBody { shell_buf, matched })
}

/// Pure top-level span finder used after a cold full Messages admission
/// succeeds so Turn 1 populates [`RawChatPrefixCache`].
fn scan_messages_raw_spans(body: &[u8]) -> Option<(Option<Range<usize>>, Option<Range<usize>>)> {
    let mut pos = skip_json_ws(body, 0);
    if body.get(pos) != Some(&b'{') {
        return None;
    }
    pos = skip_json_ws(body, pos + 1);
    if body.get(pos) == Some(&b'}') {
        return None;
    }

    let mut system_range: Option<Range<usize>> = None;
    let mut messages_inner: Option<Range<usize>> = None;
    let mut seen_system = false;
    let mut seen_messages = false;

    loop {
        let (key, after_key) = scan_unescaped_key(body, pos)?;
        pos = skip_json_ws(body, after_key);
        if body.get(pos) != Some(&b':') {
            return None;
        }
        pos = skip_json_ws(body, pos + 1);
        let val_start = pos;
        let val_end = skip_json_value(body, val_start)?;
        if key == b"system" {
            if seen_system {
                return None;
            }
            seen_system = true;
            if matches!(body[val_start], b'"' | b'[') {
                system_range = Some(val_start..val_end);
            } else if &body[val_start..val_end] != b"null" {
                return None;
            }
        } else if key == b"messages" {
            if seen_messages {
                return None;
            }
            seen_messages = true;
            if body[val_start] == b'[' && val_end >= val_start + 2 {
                let inner_start = skip_json_ws(body, val_start + 1);
                let inner_end = trim_end_json_ws(body, val_end - 1);
                if inner_end > inner_start {
                    messages_inner = Some(inner_start..inner_end);
                }
            }
        }
        pos = skip_json_ws(body, val_end);
        match body.get(pos) {
            Some(&b',') => {
                pos = skip_json_ws(body, pos + 1);
                if body.get(pos) == Some(&b'}') {
                    return None;
                }
            }
            Some(&b'}') => {
                pos = skip_json_ws(body, pos + 1);
                if pos != body.len() {
                    return None;
                }
                break;
            }
            _ => return None,
        }
    }
    Some((system_range, messages_inner))
}

/// Attempt to admit a raw UTF-8/JSON `POST /v1/messages` or
/// `POST /anthropic/v1/messages` body directly through [`RawChatPrefixCache`]
/// without parsing historical `messages` or cached `system` into a JSON DOM.
#[allow(clippy::too_many_arguments)]
pub(crate) fn admit_messages_raw_bytes<C: ChatInputContext>(
    serving: &C,
    tokenizer: &ember_core::Tokenizer,
    headers: &str,
    body: &[u8],
    stamp: &RequestStamp,
    deepseek_surface: bool,
    files_empty: bool,
    keep_payload: bool,
) -> RawMessagesAdmit {
    if keep_payload || !files_empty || !serving.chat().is_native() {
        return RawMessagesAdmit::Fallback;
    }
    let cache = serving.raw_body_cache();
    if !cache.is_messages_api_populated() {
        return RawMessagesAdmit::Fallback;
    }
    let prompt_cache_id = serving
        .prompt_tokens()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .id();
    let Some(spliced) =
        scan_and_splice_messages_body(cache, body, prompt_cache_id, deepseek_surface)
    else {
        return RawMessagesAdmit::Fallback;
    };

    let Some(shell_req) = cache.lookup_or_parse_protocol_shell(spliced.shell_buf.as_slice()) else {
        return RawMessagesAdmit::Fallback;
    };
    if requests_stream_resume(headers, &shell_req) {
        return RawMessagesAdmit::Fallback;
    }
    let Some(controls) = parse_messages_fast_controls(&shell_req, true, deepseek_surface) else {
        return RawMessagesAdmit::Fallback;
    };
    if controls.output_format.is_some() {
        return RawMessagesAdmit::Fallback;
    }

    let (prefix_len, render, suffix_msgs) = match &spliced.matched {
        MessagesApiMatch::Prefix {
            entry,
            suffix_range,
            ..
        } => {
            let suffix_msgs: Vec<Value> = match suffix_range.as_ref() {
                Some(range) => {
                    let Some(suffix_raw_turns) =
                        parse_json_comma_separated_values(&body[range.clone()])
                    else {
                        return RawMessagesAdmit::Fallback;
                    };
                    let mut translated = Vec::with_capacity(suffix_raw_turns.len());
                    let Some(last_role) = translate_messages_turns_into(
                        &suffix_raw_turns,
                        deepseek_surface,
                        &mut translated,
                    ) else {
                        return RawMessagesAdmit::Fallback;
                    };
                    if last_role == "assistant" {
                        return RawMessagesAdmit::Fallback;
                    }
                    translated
                }
                None => Vec::new(),
            };
            (entry.canonical_msg_count, entry.render.clone(), suffix_msgs)
        }
        MessagesApiMatch::SharedSystem {
            entry,
            messages_val_range,
            ..
        } => {
            let raw_turns: Vec<Value> =
                match serde_json::from_slice(&body[messages_val_range.clone()]) {
                    Ok(v) => v,
                    Err(_) => return RawMessagesAdmit::Fallback,
                };
            if raw_turns.is_empty() {
                return RawMessagesAdmit::Fallback;
            }
            let mut translated = Vec::with_capacity(raw_turns.len());
            let Some(last_role) =
                translate_messages_turns_into(&raw_turns, deepseek_surface, &mut translated)
            else {
                return RawMessagesAdmit::Fallback;
            };
            if last_role == "assistant" {
                return RawMessagesAdmit::Fallback;
            }
            (1, entry.render.clone(), translated)
        }
    };

    if crate::serve::parse_cache_salt_json(&shell_req).is_err()
        || crate::serve::parse_prefix_requirement_json(&shell_req).is_err()
    {
        return RawMessagesAdmit::Fallback;
    }
    let Some((mut canonical, stop_sequences)) = build_messages_chat_body(controls, Vec::new())
    else {
        return RawMessagesAdmit::Fallback;
    };
    TestControls::carry(&shell_req, &mut canonical);
    crate::serve::carry_cache_salt(&shell_req, &mut canonical);
    crate::serve::carry_prefix_requirement(&shell_req, &mut canonical);
    let (id, _) = stamp.request_id("msg");
    let plan = MessagesPlan { id, stop_sequences };

    let prematched = PrematchedChatRaw {
        messages: Some(PrematchedMessages {
            prefix_len,
            suffix: suffix_msgs,
            seen_tool_call_ids: empty_tool_call_ids(),
            render,
        }),
        tools: None,
        tools_elided: false,
    };

    let outcome = chat_input_with_raw(
        serving,
        tokenizer,
        &canonical,
        "/v1/messages",
        Some(&prematched),
        true,
    );
    drop(prematched);

    let (input, mut hint) = match outcome {
        Ok(ChatInputRawOutcome::Admitted(input, hint)) => (input, hint),
        Ok(ChatInputRawOutcome::Fallback) => return RawMessagesAdmit::Fallback,
        Err(error) => return RawMessagesAdmit::Rejected(error),
    };

    if input.grammar.is_none() && input.images.is_empty() && input.audio.is_none() {
        match spliced.matched {
            MessagesApiMatch::Prefix {
                entry: parent_entry,
                raw_inner_range,
                suffix_range,
            } => {
                if suffix_range.is_some() {
                    if let Some(hint) = hint.as_mut() {
                        if let Some(render) = hint.render.take() {
                            let full_inner = &body[raw_inner_range];
                            let parent_len = parent_entry.raw_inner.len();
                            if full_inner.len() > parent_len {
                                let new_prefix =
                                    parent_entry.raw_inner.extended(&full_inner[parent_len..]);
                                let head_fp = if parent_len >= 64 {
                                    parent_entry.head_fp
                                } else {
                                    head_fp64(full_inner)
                                };
                                let tail_fp = tail_fp64(full_inner);
                                cache.record_messages_api_continued(
                                    &parent_entry,
                                    new_prefix,
                                    full_inner,
                                    head_fp,
                                    tail_fp,
                                    hint.msg_count,
                                    hint.prompt_cache_id,
                                    render,
                                );
                            }
                        }
                    }
                } else {
                    cache.touch_messages_api_mru(parent_entry.id);
                }
            }
            MessagesApiMatch::SharedSystem {
                entry: shared,
                raw_inner_range,
                ..
            } => {
                if let Some(hint) = hint.as_mut() {
                    if let Some(render) = hint.render.take() {
                        if hint.msg_count > 1 {
                            cache.record_messages_api_full(
                                deepseek_surface,
                                None,
                                Some(Arc::clone(&shared.raw_system)),
                                &body[raw_inner_range],
                                hint.msg_count,
                                hint.prompt_cache_id,
                                render,
                                None,
                                false,
                            );
                        }
                    }
                }
            }
        }
    }

    RawMessagesAdmit::Admitted {
        req: canonical,
        input,
        plan,
        elided: ElidedBodyFields {
            messages: true,
            tools_declared: None,
        },
    }
}

/// Populate [`RawChatPrefixCache`] after a cold full Messages admission
/// succeeded.
#[allow(clippy::too_many_arguments)]
pub(crate) fn record_messages_raw_body_from_full(
    cache: &RawChatPrefixCache,
    body: &[u8],
    canonical: &Value,
    hint: &RawRecordHint,
    input: &ChatInput,
    deepseek_surface: bool,
    files_empty: bool,
    keep_payload: bool,
) {
    if !files_empty
        || keep_payload
        || input.grammar.is_some()
        || !input.images.is_empty()
        || input.audio.is_some()
    {
        return;
    }
    let Some(render) = hint.render.clone() else {
        return;
    };
    let Some((system_range, Some(inner_range))) = scan_messages_raw_spans(body) else {
        return;
    };
    let Some(canon_list) = canonical.get("messages").and_then(Value::as_array) else {
        return;
    };
    if canon_list.is_empty() || canon_list.len() != hint.msg_count {
        return;
    }
    let sys_slice = system_range.as_ref().map(|r| &body[r.clone()]);
    let can_share = sys_slice.is_some()
        && canonical.get("response_format").is_none()
        && canon_list.len() >= 2
        && canon_list[0].get("role").and_then(Value::as_str) == Some("system");
    cache.record_messages_api_full(
        deepseek_surface,
        sys_slice,
        None,
        &body[inner_range],
        hint.msg_count,
        hint.prompt_cache_id,
        render,
        hint.system_render.clone(),
        can_share,
    );
}

#[cfg(test)]
impl RawChatPrefixCache {
    pub(super) fn protocol_responses_head_meta(&self) -> (usize, usize, Option<Arc<[u8]>>, usize) {
        let guard = self.state.read().unwrap_or_else(|e| e.into_inner());
        let p = &guard.protocols;
        let (inst, chunks) = p.responses_inputs.mru_first().map_or((None, 0), |e| {
            (e.raw_instructions.clone(), e.raw_inner.chunks.len())
        });
        let len = p.responses_inputs.len();
        (len, len, inst, chunks)
    }

    pub(super) fn protocol_responses_instructions_shared(&self) -> bool {
        let guard = self.state.read().unwrap_or_else(|e| e.into_inner());
        let p = &guard.protocols;
        match (
            p.responses_inputs
                .mru_first()
                .and_then(|e| e.raw_instructions.as_ref()),
            p.responses_inputs
                .mru_nth(1)
                .and_then(|e| e.raw_instructions.as_ref()),
        ) {
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }

    pub(super) fn protocol_messages_head_meta(&self) -> (usize, usize, Option<Arc<[u8]>>, usize) {
        let guard = self.state.read().unwrap_or_else(|e| e.into_inner());
        let p = &guard.protocols;
        let (sys, chunks) = p.messages_api.mru_first().map_or((None, 0), |e| {
            (e.raw_system.clone(), e.raw_inner.chunks.len())
        });
        let len = p.messages_api.len();
        (len, len, sys, chunks)
    }

    pub(super) fn protocol_shell_cache_probe(&self, shell: &[u8]) -> (bool, usize) {
        let ok = self.lookup_or_parse_protocol_shell(shell).is_some();
        let guard = self.state.read().unwrap_or_else(|e| e.into_inner());
        (ok, guard.protocols.protocol_shells.len())
    }

    pub(super) fn protocol_responses_head_seen_ptr(&self) -> Option<(usize, usize)> {
        let guard = self.state.read().unwrap_or_else(|e| e.into_inner());
        guard.protocols.responses_inputs.mru_first().map(|e| {
            (
                Arc::as_ptr(&e.seen_tool_call_ids) as usize,
                e.seen_tool_call_ids.len(),
            )
        })
    }

    pub(super) fn anchor_bucket_summaries(
        &self,
    ) -> ((usize, usize), (usize, usize), (usize, usize)) {
        let guard = self.state.read().unwrap_or_else(|e| e.into_inner());
        (
            guard.messages.anchor_bucket_summary(),
            guard.protocols.responses_inputs.anchor_bucket_summary(),
            guard.protocols.messages_api.anchor_bucket_summary(),
        )
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::serve::tests::pair;
    use crate::serve::{
        agent_conformance, chat_input_with, messages_plan_stamped, prepare_batch_lane,
        responses_input_with, responses_input_with_raw, Serving,
    };
    use serde_json::json;
    use std::sync::atomic::AtomicBool;

    const GEMMA4_TEMPLATE: &str =
        include_str!("../../../../../fixtures/chat-templates/gemma4-canonical-12b-26b.jinja");

    fn native_qwen_frontend() -> crate::chat_frontend::ChatFrontend {
        crate::chat_frontend::ChatFrontend::select(
            Some(include_str!(
                "../../../../ember-core/tests/chat_templates/qwen38.jinja"
            )),
            "<|im_start|>assistant\n",
            None,
        )
    }

    fn native_glm_frontend() -> crate::chat_frontend::ChatFrontend {
        crate::chat_frontend::ChatFrontend::select(
            Some(include_str!(
                "../../../../ember-core/tests/chat_templates/glm53.jinja"
            )),
            "<|assistant|>",
            None,
        )
    }

    fn native_gemma4_frontend() -> crate::chat_frontend::ChatFrontend {
        crate::chat_frontend::ChatFrontend::select(Some(GEMMA4_TEMPLATE), "<|turn>model\n", None)
    }

    pub(in super::super) fn family_serving(family: &str) -> Serving {
        let (mut serving, _) = agent_conformance::trace_serving_at_dsv41(128);
        match family {
            "dsv41" => serving,
            "qwen38" => {
                serving.chat = native_qwen_frontend();
                serving.render = ember_core::RenderOptions {
                    add_generation_prompt: true,
                    enable_thinking: Some(false),
                    ..ember_core::RenderOptions::default()
                };
                serving.contracts.model.vocabulary = 0;
                serving
            }
            "glm53" => {
                serving.chat = native_glm_frontend();
                serving.render = ember_core::RenderOptions {
                    add_generation_prompt: true,
                    enable_thinking: Some(false),
                    ..ember_core::RenderOptions::default()
                };
                serving.contracts.model.vocabulary = 0;
                serving
            }
            "gemma4" => {
                serving.chat = native_gemma4_frontend();
                serving.render = ember_core::RenderOptions {
                    add_generation_prompt: true,
                    enable_thinking: Some(false),
                    ..ember_core::RenderOptions::default()
                };
                serving.contracts.model.vocabulary = 0;
                serving
            }
            other => panic!("unknown family {other}"),
        }
    }

    pub(in super::super) fn flat_responses_tools() -> Vec<Value> {
        vec![
            json!({
                "type": "function",
                "name": "read_file",
                "description": "Read lines from a source file.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "start": {"type": "integer"},
                        "end": {"type": "integer"}
                    },
                    "required": ["path"]
                }
            }),
            json!({
                "type": "function",
                "name": "edit_file",
                "description": "Replace a target block in a file.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "target": {"type": "string"},
                        "replacement": {"type": "string"}
                    },
                    "required": ["path", "target", "replacement"]
                }
            }),
            json!({
                "type": "function",
                "name": "run_command",
                "description": "Run a shell command in the workspace.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "cmd": {"type": "string"},
                        "timeout_ms": {"type": "integer"}
                    },
                    "required": ["cmd"]
                }
            }),
            json!({
                "type": "function",
                "name": "search_repo",
                "description": "Search workspace files with ripgrep.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "pattern": {"type": "string"},
                        "glob": {"type": "string"}
                    },
                    "required": ["pattern"]
                }
            }),
        ]
    }

    pub(in super::super) fn assert_chat_inputs_equal(fast: &ChatInput, expected: &ChatInput) {
        assert_eq!(fast.ids, expected.ids);
        assert_eq!(fast.budget, expected.budget);
        assert_eq!(fast.session_boundary, expected.session_boundary);
        assert_eq!(fast.own_session_boundary, expected.own_session_boundary);
        assert_eq!(fast.replay_anchor, expected.replay_anchor);
        assert_eq!(fast.exact_end_ok, expected.exact_end_ok);
        assert_eq!(fast.shared_head, expected.shared_head);
        assert_eq!(fast.reasoning_expected, expected.reasoning_expected);
        assert_eq!(fast.streaming, expected.streaming);
        assert_eq!(fast.include_usage, expected.include_usage);
        assert_eq!(fast.include_timings, expected.include_timings);
        assert_eq!(fast.tool, expected.tool);
        assert_eq!(fast.n, expected.n);
        match (&fast.native, &expected.native) {
            (Some(a), Some(b)) => {
                assert_eq!(a.format, b.format);
                assert_eq!(a.declared_tools, b.declared_tools);
                assert_eq!(a.selected_tool, b.selected_tool);
                assert_eq!(a.require_call, b.require_call);
                assert_eq!(a.allow_parallel, b.allow_parallel);
                assert_eq!(a.schemas, b.schemas);
                assert_eq!(a.starts_in_tool_calls, b.starts_in_tool_calls);
            }
            (None, None) => {}
            _ => panic!("native parser presence diverged"),
        }
    }

    pub(in super::super) fn assert_responses_plans_equal(
        fast: &ResponsesPlan,
        expected: &ResponsesPlan,
    ) {
        assert_eq!(fast.id, expected.id);
        assert_eq!(fast.created_at, expected.created_at);
        assert_eq!(fast.metadata, expected.metadata);
        assert_eq!(fast.tools.as_deref(), expected.tools.as_deref());
        assert_eq!(fast.parallel_tool_calls, expected.parallel_tool_calls);
        assert_eq!(fast.tool_choice, expected.tool_choice);
    }

    pub(in super::super) fn admit_responses_full_and_record<C: ChatInputContext>(
        serving: &C,
        tokenizer: &ember_core::Tokenizer,
        body: &[u8],
        stamp: &RequestStamp,
    ) -> Result<(Value, ChatInput, ResponsesPlan), ProtocolError> {
        let req = parse_batch_json(body).expect("valid JSON");
        let parsed = responses_input_with_raw(serving, tokenizer, &req, stamp, true)?;
        if let Some(hint) = parsed.hint.as_ref() {
            record_responses_raw_body_from_full(
                serving.raw_body_cache(),
                body,
                &req,
                &parsed.chat,
                hint,
                parsed.cached_tools,
                &parsed.input,
                parsed.fast_ok,
                false,
            );
        }
        Ok((parsed.chat, parsed.input, parsed.plan))
    }

    pub(in super::super) fn admit_messages_full_and_record<C: ChatInputContext>(
        serving: &C,
        tokenizer: &ember_core::Tokenizer,
        body: &[u8],
        stamp: &RequestStamp,
        deepseek_surface: bool,
    ) -> Result<(Value, ChatInput, MessagesPlan), anyhow::Error> {
        let req = parse_batch_json(body)?;
        let (canonical, plan) = messages_plan_stamped(&req, stamp, deepseek_surface)
            .map_err(|e| anyhow::anyhow!("{}", e.message))?;
        let (input, hint) = match chat_input_with_raw(
            serving,
            tokenizer,
            &canonical,
            "/v1/messages",
            None,
            true,
        )? {
            ChatInputRawOutcome::Admitted(input, hint) => (input, hint),
            ChatInputRawOutcome::Fallback => unreachable!(),
        };
        if let Some(hint) = hint.as_ref() {
            record_messages_raw_body_from_full(
                serving.raw_body_cache(),
                body,
                &canonical,
                hint,
                &input,
                deepseek_surface,
                true,
                false,
            );
        }
        Ok((canonical, input, plan))
    }

    #[test]
    fn responses_multiturn_exact_parity_all_native_families() {
        let tools = flat_responses_tools();
        let instructions = "You are a careful systems engineer. Always verify with tests.";
        let stamp = RequestStamp::from_headers("X-Ember-Request-Stamp: 1.42\r\n");

        for family in ["dsv41", "qwen38", "glm53"] {
            let serving = family_serving(family);
            let oracle = family_serving(family);

            let mut items = vec![json!({
                "role": "user",
                "content": "Inspect crates/ember-cli/src/serve/handle.rs lines 1-40."
            })];
            let turn1 = serde_json::to_vec(&json!({
                "model": "test-model",
                "instructions": instructions,
                "input": items,
                "tools": tools,
                "tool_choice": "auto",
                "parallel_tool_calls": true,
                "max_output_tokens": 64,
                "stream": true,
                "metadata": {"session": family}
            }))
            .unwrap();

            // Cold Turn 1 returns Fallback, then populates cache.
            assert!(matches!(
                admit_responses_raw_bytes(
                    &serving,
                    &serving.tokenizer,
                    "",
                    &turn1,
                    &stamp,
                    false,
                    true,
                ),
                RawResponsesAdmit::Fallback
            ));
            let (full_req1, full_in1, full_plan1) =
                admit_responses_full_and_record(&serving, &serving.tokenizer, &turn1, &stamp)
                    .unwrap();
            let (oracle_req1, oracle_in1, oracle_plan1) = responses_input_with(
                &oracle,
                &oracle.tokenizer,
                &parse_batch_json(&turn1).unwrap(),
                &stamp,
            )
            .unwrap();
            assert_eq!(full_req1, oracle_req1);
            assert_chat_inputs_equal(&full_in1, &oracle_in1);
            assert_responses_plans_equal(&full_plan1, &oracle_plan1);
            assert_eq!(serving.raw_body_cache().protocol_stats(), (1, 1, 0));

            // Turn 2: append assistant message + function_call + function_call_output.
            items.push(json!({"role": "assistant", "content": "Reading handle.rs now."}));
            items.push(json!({
                "type": "function_call",
                "call_id": "call_1",
                "name": "read_file",
                "arguments": "{\"path\":\"crates/ember-cli/src/serve/handle.rs\",\"start\":1,\"end\":40}"
            }));
            items.push(json!({
                "type": "function_call_output",
                "call_id": "call_1",
                "output": "1: //! HTTP request handler\n2: use super::*;"
            }));

            // Turn 3: parallel burst of two function_calls + two outputs.
            let mut items3 = items.clone();
            items3.push(json!({
                "type": "function_call",
                "call_id": "call_2",
                "name": "search_repo",
                "arguments": "{\"pattern\":\"admit_responses\"}"
            }));
            items3.push(json!({
                "type": "function_call",
                "call_id": "call_3",
                "name": "run_command",
                "arguments": "{\"cmd\":\"git status -sb\"}"
            }));
            items3.push(json!({
                "type": "function_call_output",
                "call_id": "call_2",
                "output": "crates/ember-cli/src/serve/handle.rs:841"
            }));
            items3.push(json!({
                "type": "function_call_output",
                "call_id": "call_3",
                "output": "## main"
            }));

            // Turn 4: exact replay of Turn 3 (no suffix).
            let items4 = items3.clone();

            // Turn 5: another tool call + output continuing the agent loop (hits on all families).
            let mut items5 = items4.clone();
            items5.push(json!({
                "type": "function_call",
                "call_id": "call_4",
                "name": "read_file",
                "arguments": "{\"path\":\"crates/ember-cli/src/serve/raw_body_cache.rs\"}"
            }));
            items5.push(json!({
                "type": "function_call_output",
                "call_id": "call_4",
                "output": "//! Zero-DOM raw-byte cache"
            }));

            // Turn 6: assistant closes the tool loop and a new user turn begins.
            // On DSML this resets the tool-history window (`Fallback` -> full parity),
            // while Jinja hits directly.
            let mut items6 = items5.clone();
            items6.push(json!({
                "role": "assistant",
                "content": "I inspected both files."
            }));
            items6.push(json!({
                "role": "user",
                "content": "Now run the tests."
            }));

            // Turn 7: continuing the new tool loop after Turn 6 hits again on all families.
            let mut items7 = items6.clone();
            items7.push(json!({
                "type": "function_call",
                "call_id": "call_5",
                "name": "run_command",
                "arguments": "{\"cmd\":\"cargo test\"}"
            }));
            items7.push(json!({
                "type": "function_call_output",
                "call_id": "call_5",
                "output": "test result: ok."
            }));

            let turns: Vec<(Vec<Value>, Value, bool)> = vec![
                (items, json!("auto"), true),
                (items3, json!("auto"), true),
                (items4, json!("auto"), true),
                (items5, json!("auto"), true),
                (items6, json!("auto"), family != "dsv41"),
                (items7.clone(), json!("auto"), true),
                // Changing `tool_choice` to `required` / named function changes
                // the DSML `RenderKey` (fail closed to full path on DSML, exact
                // parity on every family).
                (items7.clone(), json!("required"), family != "dsv41"),
                (
                    items7,
                    json!({"type": "function", "name": "read_file"}),
                    family != "dsv41",
                ),
            ];

            for (turn_idx, (turn_items, tc, must_hit)) in turns.into_iter().enumerate() {
                let body = serde_json::to_vec(&json!({
                    "model": "test-model",
                    "instructions": instructions,
                    "input": turn_items,
                    "tools": tools,
                    "tool_choice": tc,
                    "parallel_tool_calls": true,
                    "max_output_tokens": 64,
                    "stream": true,
                    "metadata": {"session": family, "turn": turn_idx + 2}
                }))
                .unwrap();

                let (oracle_req, oracle_in, oracle_plan) = responses_input_with(
                    &oracle,
                    &oracle.tokenizer,
                    &parse_batch_json(&body).unwrap(),
                    &stamp,
                )
                .unwrap();

                match admit_responses_raw_bytes(
                    &serving,
                    &serving.tokenizer,
                    "",
                    &body,
                    &stamp,
                    false,
                    true,
                ) {
                    RawResponsesAdmit::Admitted {
                        req,
                        input,
                        plan,
                        elided,
                    } => {
                        assert!(elided.messages, "family={family} turn={}", turn_idx + 2);
                        assert_eq!(
                            elided.tools_declared,
                            Some(tools.len() as u32),
                            "family={family} turn={}",
                            turn_idx + 2
                        );
                        assert!(req.get("tools").is_none());
                        assert_chat_inputs_equal(&input, &oracle_in);
                        assert_responses_plans_equal(&plan, &oracle_plan);
                        let mut fast_shape =
                            crate::serve_log::RequestShape::from_body("responses", &req, None);
                        if let Some(count) = elided.tools_declared {
                            fast_shape.tools_declared = count;
                        }
                        let oracle_shape = crate::serve_log::RequestShape::from_body(
                            "responses",
                            &oracle_req,
                            None,
                        );
                        assert_eq!(fast_shape.tools_declared, oracle_shape.tools_declared);
                        assert_eq!(fast_shape.tool_choice, oracle_shape.tool_choice);
                        assert_eq!(fast_shape.max_tokens, oracle_shape.max_tokens);
                        assert_eq!(fast_shape.stream, oracle_shape.stream);
                    }
                    RawResponsesAdmit::Rejected(err) => {
                        panic!(
                            "unexpected rejection on {family} turn {}: {err:?}",
                            turn_idx + 2
                        );
                    }
                    RawResponsesAdmit::Fallback => {
                        assert!(
                            !must_hit,
                            "expected raw-byte hit on {family} turn {}",
                            turn_idx + 2
                        );
                        let (full_req, full_in, full_plan) = admit_responses_full_and_record(
                            &serving,
                            &serving.tokenizer,
                            &body,
                            &stamp,
                        )
                        .unwrap();
                        assert_eq!(full_req, oracle_req);
                        assert_chat_inputs_equal(&full_in, &oracle_in);
                        assert_responses_plans_equal(&full_plan, &oracle_plan);
                    }
                }
            }
            // In-place continuation keeps one entry for this session + one tool menu.
            assert_eq!(serving.raw_body_cache().protocol_stats(), (1, 1, 0));
        }

        // Non-native legacy frontend (Gemma 4 legacy renderer) must fail closed
        // and never populate the raw-byte cache.
        let legacy = family_serving("gemma4");
        assert!(!legacy.chat().is_native());
        let legacy_body = serde_json::to_vec(&json!({
            "model": "gemma4",
            "input": [{"role": "user", "content": "Hello"}],
            "max_output_tokens": 16
        }))
        .unwrap();
        let _ = admit_responses_full_and_record(&legacy, &legacy.tokenizer, &legacy_body, &stamp)
            .unwrap();
        assert_eq!(legacy.raw_body_cache().protocol_stats(), (0, 0, 0));
        assert!(matches!(
            admit_responses_raw_bytes(
                &legacy,
                &legacy.tokenizer,
                "",
                &legacy_body,
                &stamp,
                false,
                true,
            ),
            RawResponsesAdmit::Fallback
        ));
    }

    #[test]
    fn responses_new_session_hits_cached_tools_and_records_input() {
        let tools = flat_responses_tools();
        let stamp = RequestStamp::from_headers("X-Ember-Request-Stamp: 1.7\r\n");
        let serving = family_serving("dsv41");
        let oracle = family_serving("dsv41");

        let s1_t1 = serde_json::to_vec(&json!({
            "model": "m",
            "instructions": "Session one system.",
            "input": [{"role": "user", "content": "Hello from session 1"}],
            "tools": tools,
            "max_output_tokens": 32
        }))
        .unwrap();
        admit_responses_full_and_record(&serving, &serving.tokenizer, &s1_t1, &stamp).unwrap();
        assert_eq!(serving.raw_body_cache().protocol_stats(), (1, 1, 0));

        // Session 2 Turn 1: brand-new instructions & input, SAME tools -> hits tools cache!
        let s2_t1 = serde_json::to_vec(&json!({
            "model": "m",
            "instructions": "Session two system.",
            "input": [{"role": "user", "content": "Hello from session 2"}],
            "tools": tools,
            "max_output_tokens": 32
        }))
        .unwrap();
        let (_, oracle_in1, oracle_plan1) = responses_input_with(
            &oracle,
            &oracle.tokenizer,
            &parse_batch_json(&s2_t1).unwrap(),
            &stamp,
        )
        .unwrap();
        match admit_responses_raw_bytes(
            &serving,
            &serving.tokenizer,
            "",
            &s2_t1,
            &stamp,
            false,
            true,
        ) {
            RawResponsesAdmit::Admitted {
                input,
                plan,
                elided,
                ..
            } => {
                assert!(!elided.messages);
                assert_eq!(elided.tools_declared, Some(tools.len() as u32));
                assert_chat_inputs_equal(&input, &oracle_in1);
                assert_responses_plans_equal(&plan, &oracle_plan1);
            }
            _ => panic!("expected cached-tools hit on Session 2 Turn 1"),
        }
        // Session 2 Turn 1 also recorded its input prefix!
        assert_eq!(serving.raw_body_cache().protocol_stats(), (2, 1, 0));

        // Session 2 Turn 2 hits BOTH input prefix and tools!
        let s2_t2 = serde_json::to_vec(&json!({
            "model": "m",
            "instructions": "Session two system.",
            "input": [
                {"role": "user", "content": "Hello from session 2"},
                {"role": "assistant", "content": "Hi there!"},
                {"role": "user", "content": "Next question."}
            ],
            "tools": tools,
            "max_output_tokens": 32
        }))
        .unwrap();
        let (_, oracle_in2, oracle_plan2) = responses_input_with(
            &oracle,
            &oracle.tokenizer,
            &parse_batch_json(&s2_t2).unwrap(),
            &stamp,
        )
        .unwrap();
        match admit_responses_raw_bytes(
            &serving,
            &serving.tokenizer,
            "",
            &s2_t2,
            &stamp,
            false,
            true,
        ) {
            RawResponsesAdmit::Admitted {
                input,
                plan,
                elided,
                ..
            } => {
                assert!(elided.messages);
                assert_eq!(elided.tools_declared, Some(tools.len() as u32));
                assert_chat_inputs_equal(&input, &oracle_in2);
                assert_responses_plans_equal(&plan, &oracle_plan2);
            }
            _ => panic!("expected full prefix + tools hit on Session 2 Turn 2"),
        }
    }

    #[test]
    fn responses_last_absorbs_fc_coalescing_boundary_fails_closed() {
        let tools = flat_responses_tools();
        let stamp = RequestStamp::from_headers("X-Ember-Request-Stamp: 1.9\r\n");

        // Case A: Turn 1 ends with a plain assistant message; Turn 2 appends a
        // function_call (both directly and after a skipped empty user message).
        let serving = family_serving("dsv41");
        let t1_plain_asst = serde_json::to_vec(&json!({
            "model": "m",
            "input": [
                {"role": "user", "content": "Check repo"},
                {"role": "assistant", "content": "Let me inspect."}
            ],
            "tools": tools,
            "max_output_tokens": 32
        }))
        .unwrap();
        admit_responses_full_and_record(&serving, &serving.tokenizer, &t1_plain_asst, &stamp)
            .unwrap();

        let t2_attach_fc = serde_json::to_vec(&json!({
            "model": "m",
            "input": [
                {"role": "user", "content": "Check repo"},
                {"role": "assistant", "content": "Let me inspect."},
                {"type": "function_call", "call_id": "c1", "name": "read_file", "arguments": "{\"path\":\"a.rs\"}"}
            ],
            "tools": tools,
            "max_output_tokens": 32
        }))
        .unwrap();
        assert!(matches!(
            admit_responses_raw_bytes(
                &serving,
                &serving.tokenizer,
                "",
                &t2_attach_fc,
                &stamp,
                false,
                true,
            ),
            RawResponsesAdmit::Fallback
        ));

        let t2_empty_then_fc = serde_json::to_vec(&json!({
            "model": "m",
            "input": [
                {"role": "user", "content": "Check repo"},
                {"role": "assistant", "content": "Let me inspect."},
                {"role": "user", "content": ""},
                {"type": "function_call", "call_id": "c1", "name": "read_file", "arguments": "{\"path\":\"a.rs\"}"}
            ],
            "tools": tools,
            "max_output_tokens": 32
        }))
        .unwrap();
        assert!(matches!(
            admit_responses_raw_bytes(
                &serving,
                &serving.tokenizer,
                "",
                &t2_empty_then_fc,
                &stamp,
                false,
                true,
            ),
            RawResponsesAdmit::Fallback
        ));

        // Case B: Turn 1 ends with a function_call; Turn 2 appends a second
        // function_call that must coalesce into Turn 1's tool_calls array.
        let serving_b = family_serving("dsv41");
        let t1_fc = serde_json::to_vec(&json!({
            "model": "m",
            "input": [
                {"role": "user", "content": "Check repo"},
                {"type": "function_call", "call_id": "c1", "name": "read_file", "arguments": "{\"path\":\"a.rs\"}"}
            ],
            "tools": tools,
            "max_output_tokens": 32
        }))
        .unwrap();
        admit_responses_full_and_record(&serving_b, &serving_b.tokenizer, &t1_fc, &stamp).unwrap();

        let t2_coalesce_fc = serde_json::to_vec(&json!({
            "model": "m",
            "input": [
                {"role": "user", "content": "Check repo"},
                {"type": "function_call", "call_id": "c1", "name": "read_file", "arguments": "{\"path\":\"a.rs\"}"},
                {"type": "function_call", "call_id": "c2", "name": "read_file", "arguments": "{\"path\":\"b.rs\"}"},
                {"type": "function_call_output", "call_id": "c1", "output": "ok1"},
                {"type": "function_call_output", "call_id": "c2", "output": "ok2"}
            ],
            "tools": tools,
            "max_output_tokens": 32
        }))
        .unwrap();
        assert!(matches!(
            admit_responses_raw_bytes(
                &serving_b,
                &serving_b.tokenizer,
                "",
                &t2_coalesce_fc,
                &stamp,
                false,
                true,
            ),
            RawResponsesAdmit::Fallback
        ));
    }

    #[test]
    fn responses_instructions_keying_and_arbitrary_key_order() {
        let stamp = RequestStamp::from_headers("X-Ember-Request-Stamp: 1.11\r\n");
        let serving = family_serving("dsv41");
        let oracle = family_serving("dsv41");

        // Two sessions with identical first user message but different instructions.
        let a_t1 = br#"{"instructions":"You are Alpha.","input":[{"role":"user","content":"Hi"}],"max_output_tokens":16}"#;
        let b_t1 = br#"{"input":[{"role":"user","content":"Hi"}],"instructions":"You are Beta.","max_output_tokens":16}"#;
        let none_t1 = br#"{"input":[{"role":"user","content":"Hi"}],"max_output_tokens":16}"#;

        admit_responses_full_and_record(&serving, &serving.tokenizer, a_t1, &stamp).unwrap();
        admit_responses_full_and_record(&serving, &serving.tokenizer, b_t1, &stamp).unwrap();
        admit_responses_full_and_record(&serving, &serving.tokenizer, none_t1, &stamp).unwrap();
        assert_eq!(serving.raw_body_cache().protocol_stats(), (3, 0, 0));

        // Turn 2 with reversed key order ("input" before "instructions") hits the
        // matching instructions entry without cross-contamination, and `null`,
        // `""`, and omitted `instructions` continue the same session seamlessly.
        let cases: [&[u8]; 5] = [
            br#"{"input":[{"role":"user","content":"Hi"},{"role":"assistant","content":"A"},{"role":"user","content":"Next"}],"instructions":"You are Alpha.","max_output_tokens":16}"#,
            br#"{"instructions":"You are Beta.","input":[{"role":"user","content":"Hi"},{"role":"assistant","content":"B"},{"role":"user","content":"Next"}],"max_output_tokens":16}"#,
            br#"{"instructions":null,"input":[{"role":"user","content":"Hi"},{"role":"assistant","content":"N"},{"role":"user","content":"Next"}],"max_output_tokens":16}"#,
            br#"{"instructions":"","input":[{"role":"user","content":"Hi"},{"role":"assistant","content":"N"},{"role":"user","content":"Next"},{"role":"assistant","content":"E"},{"role":"user","content":"Next2"}],"max_output_tokens":16}"#,
            br#"{"input":[{"role":"user","content":"Hi"},{"role":"assistant","content":"N"},{"role":"user","content":"Next"},{"role":"assistant","content":"E"},{"role":"user","content":"Next2"},{"role":"assistant","content":"O"},{"role":"user","content":"Next3"}],"max_output_tokens":16}"#,
        ];
        for body in cases {
            let (_, oracle_in, oracle_plan) = responses_input_with(
                &oracle,
                &oracle.tokenizer,
                &parse_batch_json(body).unwrap(),
                &stamp,
            )
            .unwrap();
            match admit_responses_raw_bytes(
                &serving,
                &serving.tokenizer,
                "",
                body,
                &stamp,
                false,
                true,
            ) {
                RawResponsesAdmit::Admitted {
                    input,
                    plan,
                    elided,
                    ..
                } => {
                    assert!(elided.messages);
                    assert_chat_inputs_equal(&input, &oracle_in);
                    assert_responses_plans_equal(&plan, &oracle_plan);
                }
                _ => panic!("expected hit for {}", std::str::from_utf8(body).unwrap()),
            }
        }

        // Changing instructions to an unseen string must miss cleanly.
        let changed_inst = br#"{"instructions":"You are Gamma.","input":[{"role":"user","content":"Hi"},{"role":"assistant","content":"G"},{"role":"user","content":"Next"}],"max_output_tokens":16}"#;
        assert!(matches!(
            admit_responses_raw_bytes(
                &serving,
                &serving.tokenizer,
                "",
                changed_inst,
                &stamp,
                false,
                true,
            ),
            RawResponsesAdmit::Fallback
        ));
    }

    #[test]
    fn responses_fail_closed_edge_cases_and_no_counter_skew() {
        let tools = flat_responses_tools();
        let stamp = RequestStamp::from_headers("X-Ember-Request-Stamp: 1.13\r\n");
        let serving = family_serving("dsv41");
        let oracle = family_serving("dsv41");

        let t1 = serde_json::to_vec(&json!({
            "model": "m",
            "instructions": "Sys",
            "input": [{"role": "user", "content": "start"}],
            "tools": tools,
            "max_output_tokens": 32
        }))
        .unwrap();
        admit_responses_full_and_record(&serving, &serving.tokenizer, &t1, &stamp).unwrap();

        // `keep_payload = true` -> Fallback.
        assert!(matches!(
            admit_responses_raw_bytes(&serving, &serving.tokenizer, "", &t1, &stamp, true, true),
            RawResponsesAdmit::Fallback
        ));

        // `tool_choice: "none"` with elided tools -> Fallback BEFORE touching
        // PromptTokenCache counters.
        let tc_none = serde_json::to_vec(&json!({
            "model": "m",
            "instructions": "Sys",
            "input": [
                {"role": "user", "content": "start"},
                {"role": "assistant", "content": "ok"},
                {"role": "user", "content": "no tools"}
            ],
            "tools": tools,
            "tool_choice": "none",
            "max_output_tokens": 32
        }))
        .unwrap();
        let before_stats = serving.prompt_tokens().lock().unwrap().stats();
        assert!(matches!(
            admit_responses_raw_bytes(
                &serving,
                &serving.tokenizer,
                "",
                &tc_none,
                &stamp,
                false,
                true,
            ),
            RawResponsesAdmit::Fallback
        ));
        let after_stats = serving.prompt_tokens().lock().unwrap().stats();
        assert_eq!(before_stats, after_stats);

        // `Last-Event-ID` + `stream: true` -> Fallback.
        let t2_stream = serde_json::to_vec(&json!({
            "model": "m",
            "instructions": "Sys",
            "input": [
                {"role": "user", "content": "start"},
                {"role": "user", "content": "next"}
            ],
            "stream": true,
            "max_output_tokens": 32
        }))
        .unwrap();
        assert!(matches!(
            admit_responses_raw_bytes(
                &serving,
                &serving.tokenizer,
                "Last-Event-ID: 1\r\n",
                &t2_stream,
                &stamp,
                false,
                true,
            ),
            RawResponsesAdmit::Fallback
        ));

        // Duplicate/escaped keys, trailing comma, trailing garbage, late system,
        // image in suffix, empty-only suffix, parallel_tool_calls: false.
        let fallbacks: [&[u8]; 9] = [
            br#"{"instructions":"Sys","input":[{"role":"user","content":"start"}],"input":[{"role":"user","content":"other"}]}"#,
            br#"{"instructions":"Sys","instructions":"Sys","input":[{"role":"user","content":"start"}]}"#,
            br#"{"instructions":"Sys","\u0069nput":[{"role":"user","content":"start"}]}"#,
            br#"{"instructions":"Sys","input":[{"role":"user","content":"start"},]}"#,
            br#"{"instructions":"Sys","input":[{"role":"user","content":"start"}]} trailing"#,
            br#"{"instructions":"Sys","input":[{"role":"user","content":"start"},{"role":"system","content":"late"}]}"#,
            br#"{"instructions":"Sys","input":[{"role":"user","content":"start"},{"role":"user","content":[{"type":"input_image","image_url":"data:image/png;base64,AA=="}]}]}"#,
            br#"{"instructions":"Sys","input":[{"role":"user","content":"start"},{"role":"user","content":""}]}"#,
            br#"{"instructions":"Sys","input":[{"role":"user","content":"start"},{"role":"user","content":"next"}],"parallel_tool_calls":false,"tools":[{"type":"function","name":"read_file","description":"Read lines from a source file.","parameters":{"type":"object","properties":{"path":{"type":"string"},"start":{"type":"integer"},"end":{"type":"integer"}},"required":["path"]}}]}"#,
        ];
        for body in fallbacks {
            assert!(
                matches!(
                    admit_responses_raw_bytes(
                        &serving,
                        &serving.tokenizer,
                        "",
                        body,
                        &stamp,
                        false,
                        true,
                    ),
                    RawResponsesAdmit::Fallback
                ),
                "expected Fallback for {}",
                std::str::from_utf8(body).unwrap()
            );
        }

        // Deterministic `Rejected` error parity on duplicate `tool_call_id` in suffix.
        let t1_with_call = serde_json::to_vec(&json!({
            "model": "m",
            "instructions": "Sys",
            "input": [
                {"role": "user", "content": "start"},
                {"type": "function_call", "call_id": "dup_1", "name": "read_file", "arguments": "{\"path\":\"a\"}"},
                {"type": "function_call_output", "call_id": "dup_1", "output": "ok"}
            ],
            "tools": tools,
            "max_output_tokens": 32
        }))
        .unwrap();
        admit_responses_full_and_record(&serving, &serving.tokenizer, &t1_with_call, &stamp)
            .unwrap();

        let t2_dup_id = serde_json::to_vec(&json!({
            "model": "m",
            "instructions": "Sys",
            "input": [
                {"role": "user", "content": "start"},
                {"type": "function_call", "call_id": "dup_1", "name": "read_file", "arguments": "{\"path\":\"a\"}"},
                {"type": "function_call_output", "call_id": "dup_1", "output": "ok"},
                {"type": "function_call", "call_id": "dup_1", "name": "read_file", "arguments": "{\"path\":\"b\"}"},
                {"type": "function_call_output", "call_id": "dup_1", "output": "ok2"}
            ],
            "tools": tools,
            "max_output_tokens": 32
        }))
        .unwrap();
        let expected_err = responses_input_with(
            &oracle,
            &oracle.tokenizer,
            &parse_batch_json(&t2_dup_id).unwrap(),
            &stamp,
        )
        .err()
        .expect("oracle must reject duplicate tool_call_id");
        match admit_responses_raw_bytes(
            &serving,
            &serving.tokenizer,
            "",
            &t2_dup_id,
            &stamp,
            false,
            true,
        ) {
            RawResponsesAdmit::Rejected(err) => assert_eq!(err, expected_err),
            _ => panic!("expected Rejected matching oracle"),
        }
    }

    #[test]
    fn messages_multiturn_exact_parity_all_native_families_and_deepseek_surface() {
        let stamp = RequestStamp::from_headers("X-Ember-Request-Stamp: 1.21\r\n");

        for family in ["dsv41", "qwen38", "glm53"] {
            let serving = family_serving(family);
            let oracle = family_serving(family);

            // Multi-turn with block-array `system` and multi-block `content`.
            let sys_blocks = json!([
                {"type": "text", "text": "You are a concise Rust assistant."},
                {"type": "text", "text": "Prefer zero-copy slices."}
            ]);
            let mut msgs = vec![json!({
                "role": "user",
                "content": [
                    {"type": "text", "text": "Explain Arc::make_mut."},
                    {"type": "text", "text": "Give one short example."}
                ]
            })];
            let t1 = serde_json::to_vec(&json!({
                "model": "m",
                "max_tokens": 64,
                "system": sys_blocks,
                "messages": msgs,
                "stop_sequences": ["END"],
                "stream": true
            }))
            .unwrap();
            assert!(matches!(
                admit_messages_raw_bytes(
                    &serving,
                    &serving.tokenizer,
                    "",
                    &t1,
                    &stamp,
                    false,
                    true,
                    false,
                ),
                RawMessagesAdmit::Fallback
            ));
            admit_messages_full_and_record(&serving, &serving.tokenizer, &t1, &stamp, false)
                .unwrap();
            assert_eq!(serving.raw_body_cache().protocol_stats(), (0, 0, 1));

            // Turn 2: append assistant + user turns.
            msgs.push(json!({"role": "assistant", "content": "Arc::make_mut clones on write."}));
            msgs.push(json!({"role": "user", "content": "What if strong count is 1?"}));
            let t2 = serde_json::to_vec(&json!({
                "model": "m",
                "max_tokens": 64,
                "system": sys_blocks,
                "messages": msgs,
                "stop_sequences": ["END"],
                "stream": true
            }))
            .unwrap();

            // Turn 3: exact replay with reversed key order (`messages` before `system`).
            let t3_str = format!(
                "{{\"messages\":{},\"system\":{},\"model\":\"m\",\"max_tokens\":64,\"stop_sequences\":[\"END\"],\"stream\":true}}",
                serde_json::to_string(&msgs).unwrap(),
                serde_json::to_string(&sys_blocks).unwrap(),
            );

            for body in [t2.as_slice(), t3_str.as_bytes()] {
                let (oracle_canon, oracle_plan) =
                    messages_plan_stamped(&parse_batch_json(body).unwrap(), &stamp, false).unwrap();
                let oracle_in =
                    chat_input_with(&oracle, &oracle.tokenizer, &oracle_canon, "/v1/messages")
                        .unwrap();

                match admit_messages_raw_bytes(
                    &serving,
                    &serving.tokenizer,
                    "",
                    body,
                    &stamp,
                    false,
                    true,
                    false,
                ) {
                    RawMessagesAdmit::Admitted {
                        input,
                        plan,
                        elided,
                        ..
                    } => {
                        assert!(elided.messages);
                        assert_eq!(elided.tools_declared, None);
                        assert_chat_inputs_equal(&input, &oracle_in);
                        assert_eq!(plan.id, oracle_plan.id);
                        assert_eq!(plan.stop_sequences, oracle_plan.stop_sequences);
                    }
                    RawMessagesAdmit::Rejected(e) => {
                        panic!("unexpected rejection on {family}: {e:#}")
                    }
                    RawMessagesAdmit::Fallback => panic!("expected raw-byte hit on {family}"),
                }
            }
            assert_eq!(serving.raw_body_cache().protocol_stats(), (0, 0, 1));
        }

        // Non-native legacy frontend (Gemma 4 legacy renderer) must fail closed
        // on `/v1/messages` and never populate the cache.
        let legacy = family_serving("gemma4");
        let legacy_msg = serde_json::to_vec(&json!({
            "model": "gemma4",
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "Hello"}]
        }))
        .unwrap();
        let _ =
            admit_messages_full_and_record(&legacy, &legacy.tokenizer, &legacy_msg, &stamp, false)
                .unwrap();
        assert_eq!(legacy.raw_body_cache().protocol_stats(), (0, 0, 0));
        assert!(matches!(
            admit_messages_raw_bytes(
                &legacy,
                &legacy.tokenizer,
                "",
                &legacy_msg,
                &stamp,
                false,
                true,
                false,
            ),
            RawMessagesAdmit::Fallback
        ));

        // DeepSeek `/anthropic/v1/messages` surface: `latest_reminder`, omitted
        // `max_tokens`, and DeepSeek server tools + strict surface isolation.
        let ds_serving = family_serving("dsv41");
        let ds_oracle = family_serving("dsv41");
        let ds_t1 = serde_json::to_vec(&json!({
            "model": "deepseek-v4.1",
            "system": "System preamble.",
            "tools": [{"type": "deepseek_web_search", "name": "deepseek_web_search"}],
            "messages": [
                {"role": "latest_reminder", "content": "2026-12-08,Monday,UTC"},
                {"role": "user", "content": "Hello"}
            ]
        }))
        .unwrap();
        admit_messages_full_and_record(&ds_serving, &ds_serving.tokenizer, &ds_t1, &stamp, true)
            .unwrap();

        let ds_t2 = serde_json::to_vec(&json!({
            "model": "deepseek-v4.1",
            "system": "System preamble.",
            "tools": [{"type": "deepseek_web_search", "name": "deepseek_web_search"}],
            "messages": [
                {"role": "latest_reminder", "content": "2026-12-08,Monday,UTC"},
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi!"},
                {"role": "user", "content": "Follow up"}
            ]
        }))
        .unwrap();
        // Non-deepseek surface MUST NOT match the deepseek_surface cache entry!
        assert!(matches!(
            admit_messages_raw_bytes(
                &ds_serving,
                &ds_serving.tokenizer,
                "",
                &ds_t2,
                &stamp,
                false,
                true,
                false,
            ),
            RawMessagesAdmit::Fallback
        ));
        // Deepseek surface hits and matches oracle bit-for-bit!
        let (oracle_canon, oracle_plan) =
            messages_plan_stamped(&parse_batch_json(&ds_t2).unwrap(), &stamp, true).unwrap();
        let oracle_in = chat_input_with(
            &ds_oracle,
            &ds_oracle.tokenizer,
            &oracle_canon,
            "/v1/messages",
        )
        .unwrap();
        match admit_messages_raw_bytes(
            &ds_serving,
            &ds_serving.tokenizer,
            "",
            &ds_t2,
            &stamp,
            true,
            true,
            false,
        ) {
            RawMessagesAdmit::Admitted { input, plan, .. } => {
                assert_chat_inputs_equal(&input, &oracle_in);
                assert_eq!(plan.id, oracle_plan.id);
                assert_eq!(plan.stop_sequences, oracle_plan.stop_sequences);
            }
            _ => panic!("expected deepseek_surface raw-byte hit"),
        }
    }

    #[test]
    fn messages_fail_closed_edge_cases() {
        let stamp = RequestStamp::from_headers("X-Ember-Request-Stamp: 1.31\r\n");
        let serving = family_serving("dsv41");

        let t1_sys = serde_json::to_vec(&json!({
            "model": "m",
            "max_tokens": 32,
            "system": "Sys A",
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .unwrap();
        let t1_nosys = serde_json::to_vec(&json!({
            "model": "m",
            "max_tokens": 32,
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .unwrap();
        admit_messages_full_and_record(&serving, &serving.tokenizer, &t1_sys, &stamp, false)
            .unwrap();
        admit_messages_full_and_record(&serving, &serving.tokenizer, &t1_nosys, &stamp, false)
            .unwrap();

        // `files_empty = false` or `keep_payload = true` -> Fallback.
        assert!(matches!(
            admit_messages_raw_bytes(
                &serving,
                &serving.tokenizer,
                "",
                &t1_sys,
                &stamp,
                false,
                false,
                false,
            ),
            RawMessagesAdmit::Fallback
        ));
        assert!(matches!(
            admit_messages_raw_bytes(
                &serving,
                &serving.tokenizer,
                "",
                &t1_sys,
                &stamp,
                false,
                true,
                true,
            ),
            RawMessagesAdmit::Fallback
        ));

        let fallbacks: [&[u8]; 10] = [
            // `system: ""` must NEVER alias `system: null` / absent!
            br#"{"model":"m","max_tokens":32,"system":"","messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"a"},{"role":"user","content":"b"}]}"#,
            // Changed system string must miss.
            br#"{"model":"m","max_tokens":32,"system":"Sys B","messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"a"},{"role":"user","content":"b"}]}"#,
            // Trailing assistant prefill must fail closed to Anthropic 400.
            br#"{"model":"m","max_tokens":32,"system":"Sys A","messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"prefill"}]}"#,
            // `cache_control` in suffix block.
            br#"{"model":"m","max_tokens":32,"system":"Sys A","messages":[{"role":"user","content":"hi"},{"role":"user","content":[{"type":"text","text":"x","cache_control":{"type":"ephemeral"}}]}]}"#,
            // Document block in suffix.
            br#"{"model":"m","max_tokens":32,"system":"Sys A","messages":[{"role":"user","content":"hi"},{"role":"user","content":[{"type":"document","source":{"type":"file","file_id":"f1"}}]}]}"#,
            // Image block in suffix.
            br#"{"model":"m","max_tokens":32,"system":"Sys A","messages":[{"role":"user","content":"hi"},{"role":"user","content":[{"type":"image","source":{"type":"base64","data":"AA=="}}]}]}"#,
            // Tool-use block in suffix.
            br#"{"model":"m","max_tokens":32,"system":"Sys A","messages":[{"role":"user","content":"hi"},{"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","content":"ok"}]}]}"#,
            // Structured output `output_config`.
            br#"{"model":"m","max_tokens":32,"system":"Sys A","output_config":{"format":{"type":"json_schema","schema":{"type":"object"}}},"messages":[{"role":"user","content":"hi"}]}"#,
            // Duplicate `messages` key.
            br#"{"model":"m","max_tokens":32,"system":"Sys A","messages":[{"role":"user","content":"hi"}],"messages":[{"role":"user","content":"hi"}]}"#,
            // Escaped top-level key.
            br#"{"model":"m","max_tokens":32,"system":"Sys A","\u006dessages":[{"role":"user","content":"hi"}]}"#,
        ];
        for body in fallbacks {
            assert!(
                matches!(
                    admit_messages_raw_bytes(
                        &serving,
                        &serving.tokenizer,
                        "",
                        body,
                        &stamp,
                        false,
                        true,
                        false,
                    ),
                    RawMessagesAdmit::Fallback
                ),
                "expected Fallback for {}",
                std::str::from_utf8(body).unwrap()
            );
        }

        // Absent `system` and `system: null` DO match each other identically.
        let null_sys_t2 = br#"{"model":"m","max_tokens":32,"system":null,"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"ok"},{"role":"user","content":"next"}]}"#;
        assert!(matches!(
            admit_messages_raw_bytes(
                &serving,
                &serving.tokenizer,
                "",
                null_sys_t2,
                &stamp,
                false,
                true,
                false,
            ),
            RawMessagesAdmit::Admitted { .. }
        ));
    }

    #[test]
    fn responses_and_messages_batch_lane_parity() {
        let tools = flat_responses_tools();
        let world = crate::rank_group::RankWorld::new(vec![0, 1]).unwrap();
        let (mut serving, _) = agent_conformance::trace_serving_at_dsv41(128);
        serving.world = true;
        serving.test_world = Some(Arc::clone(&world));
        serving.prompt_tokens = world.prompt_tokens();
        let oracle = family_serving("dsv41");
        let (mut conn, _client) = pair();

        let resp_t1 = serde_json::to_vec(&json!({
            "model": "m",
            "instructions": "Batch sys.",
            "input": [{"role": "user", "content": "turn 1"}],
            "tools": tools,
            "max_output_tokens": 32
        }))
        .unwrap();
        let resp_t2 = serde_json::to_vec(&json!({
            "model": "m",
            "instructions": "Batch sys.",
            "input": [
                {"role": "user", "content": "turn 1"},
                {"type": "function_call", "call_id": "b1", "name": "read_file", "arguments": "{\"path\":\"x\"}"},
                {"type": "function_call_output", "call_id": "b1", "output": "done"}
            ],
            "tools": tools,
            "max_output_tokens": 32
        }))
        .unwrap();

        let hdr1 = "X-Ember-Request-Stamp: 1.50\r\n";
        let hdr2 = "X-Ember-Request-Stamp: 1.51\r\n";
        let lane1 =
            prepare_batch_lane(&mut serving, &mut conn, hdr1, &resp_t1, "/v1/responses").unwrap();
        assert_eq!(serving.raw_body_cache().protocol_stats(), (1, 1, 0));
        let lane2 =
            prepare_batch_lane(&mut serving, &mut conn, hdr2, &resp_t2, "/v1/responses").unwrap();
        let (_, oracle_in2, oracle_plan2) = responses_input_with(
            &oracle,
            &oracle.tokenizer,
            &parse_batch_json(&resp_t2).unwrap(),
            &RequestStamp::from_headers(hdr2),
        )
        .unwrap();
        assert_chat_inputs_equal(&lane2.input, &oracle_in2);
        match &lane2.reply {
            crate::serve::LaneReply::Responses { plan, .. } => {
                assert_responses_plans_equal(plan, &oracle_plan2);
                assert_eq!(plan.tools.as_deref().map(<[Value]>::len), Some(tools.len()));
            }
            _ => panic!("expected Responses reply"),
        }
        // `lane1` retained tools in canonical body; `lane2` elided tools and
        // `publication.rs` recovers `tools_declared` from `plan.tools`.
        assert!(lane1.req.get("tools").is_some());
        assert!(lane2.req.get("tools").is_none());

        // Messages batch lane on `/anthropic/v1/messages` Turn 1 (cold) + Turn 2 (warm).
        let msg_t1 = serde_json::to_vec(&json!({
            "model": "m",
            "system": "Anthropic batch sys.",
            "messages": [{"role": "user", "content": "hello"}]
        }))
        .unwrap();
        let msg_t2 = serde_json::to_vec(&json!({
            "model": "m",
            "system": "Anthropic batch sys.",
            "messages": [
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "world"},
                {"role": "user", "content": "again"}
            ]
        }))
        .unwrap();
        let hdr3 = "X-Ember-Request-Stamp: 1.52\r\n";
        let hdr4 = "X-Ember-Request-Stamp: 1.53\r\n";
        let _mlane1 = prepare_batch_lane(
            &mut serving,
            &mut conn,
            hdr3,
            &msg_t1,
            "/anthropic/v1/messages",
        )
        .unwrap();
        assert_eq!(serving.raw_body_cache().protocol_stats(), (1, 1, 1));
        let mlane2 = prepare_batch_lane(
            &mut serving,
            &mut conn,
            hdr4,
            &msg_t2,
            "/anthropic/v1/messages",
        )
        .unwrap();
        let (oracle_mcanon, _) = messages_plan_stamped(
            &parse_batch_json(&msg_t2).unwrap(),
            &RequestStamp::from_headers(hdr4),
            true,
        )
        .unwrap();
        let oracle_min =
            chat_input_with(&oracle, &oracle.tokenizer, &oracle_mcanon, "/v1/messages").unwrap();
        assert_chat_inputs_equal(&mlane2.input, &oracle_min);
    }

    #[test]
    fn concurrent_4_threads_responses_and_messages_parity() {
        let serving = family_serving("dsv41");
        let tokenizer = Arc::clone(&serving.tokenizer);
        let env = Arc::new(serving.batch_prep_env(Arc::new(AtomicBool::new(false))));
        let tools = Arc::new(flat_responses_tools());
        let stamp = RequestStamp::from_headers("X-Ember-Request-Stamp: 1.77\r\n");

        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for tid in 0..4usize {
                let env = Arc::clone(&env);
                let tokenizer = Arc::clone(&tokenizer);
                let tools = Arc::clone(&tools);
                let stamp = stamp.clone();
                handles.push(scope.spawn(move || {
                    let oracle = family_serving("dsv41");
                    let mut resp_items = vec![json!({
                        "role": "user",
                        "content": format!("worker {tid} initial task")
                    })];
                    let mut msg_turns = vec![json!({
                        "role": "user",
                        "content": format!("worker {tid} messages task")
                    })];
                    for turn in 0..6usize {
                        if turn > 0 {
                            let cid = format!("t{tid}_c{turn}");
                            resp_items.push(json!({
                                "type": "function_call",
                                "call_id": cid,
                                "name": "read_file",
                                "arguments": format!("{{\"path\":\"file_{tid}_{turn}.rs\"}}")
                            }));
                            resp_items.push(json!({
                                "type": "function_call_output",
                                "call_id": format!("t{tid}_c{turn}"),
                                "output": format!("contents {tid} {turn}")
                            }));
                            msg_turns.push(json!({
                                "role": "assistant",
                                "content": format!("reply {tid} {turn}")
                            }));
                            msg_turns.push(json!({
                                "role": "user",
                                "content": format!("next {tid} {turn}")
                            }));
                        }

                        // Responses turn
                        let rbody = serde_json::to_vec(&json!({
                            "model": "m",
                            "instructions": format!("Worker {tid} instructions."),
                            "input": resp_items,
                            "tools": *tools,
                            "max_output_tokens": 32
                        }))
                        .unwrap();
                        let (_, r_oracle_in, r_oracle_plan) = responses_input_with(
                            &oracle,
                            &oracle.tokenizer,
                            &parse_batch_json(&rbody).unwrap(),
                            &stamp,
                        )
                        .unwrap();
                        let (r_in, r_plan) = match admit_responses_raw_bytes(
                            env.as_ref(),
                            &tokenizer,
                            "",
                            &rbody,
                            &stamp,
                            false,
                            true,
                        ) {
                            RawResponsesAdmit::Admitted { input, plan, .. } => (input, plan),
                            RawResponsesAdmit::Fallback => {
                                let (_, input, plan) = admit_responses_full_and_record(
                                    env.as_ref(),
                                    &tokenizer,
                                    &rbody,
                                    &stamp,
                                )
                                .unwrap();
                                (input, plan)
                            }
                            RawResponsesAdmit::Rejected(e) => {
                                panic!("unexpected responses rejection: {e:?}")
                            }
                        };
                        assert_chat_inputs_equal(&r_in, &r_oracle_in);
                        assert_responses_plans_equal(&r_plan, &r_oracle_plan);

                        // Messages turn
                        let mbody = serde_json::to_vec(&json!({
                            "model": "m",
                            "max_tokens": 32,
                            "system": format!("Worker {tid} system."),
                            "messages": msg_turns
                        }))
                        .unwrap();
                        let (m_oracle_canon, m_oracle_plan) = messages_plan_stamped(
                            &parse_batch_json(&mbody).unwrap(),
                            &stamp,
                            false,
                        )
                        .unwrap();
                        let m_oracle_in = chat_input_with(
                            &oracle,
                            &oracle.tokenizer,
                            &m_oracle_canon,
                            "/v1/messages",
                        )
                        .unwrap();
                        let (m_in, m_plan) = match admit_messages_raw_bytes(
                            env.as_ref(),
                            &tokenizer,
                            "",
                            &mbody,
                            &stamp,
                            false,
                            true,
                            false,
                        ) {
                            RawMessagesAdmit::Admitted { input, plan, .. } => (input, plan),
                            RawMessagesAdmit::Fallback => {
                                let (_, input, plan) = admit_messages_full_and_record(
                                    env.as_ref(),
                                    &tokenizer,
                                    &mbody,
                                    &stamp,
                                    false,
                                )
                                .unwrap();
                                (input, plan)
                            }
                            RawMessagesAdmit::Rejected(e) => {
                                panic!("unexpected messages rejection: {e:#}")
                            }
                        };
                        assert_chat_inputs_equal(&m_in, &m_oracle_in);
                        assert_eq!(m_plan.id, m_oracle_plan.id);
                    }
                }));
            }
            for h in handles {
                h.join().expect("worker thread panicked");
            }
        });
    }

    #[test]
    #[ignore = "CPU microbenchmark; run with --release -- --ignored --nocapture"]
    fn bench_protocols_preamble_suffix_and_concurrent_prep() {
        use std::hint::black_box;
        use std::time::Instant;

        fn bench5(label: &str, iters: usize, mut f: impl FnMut() -> usize) {
            let mut sink = 0usize;
            for _ in 0..(iters / 10).max(4) {
                sink ^= black_box(f());
            }
            let mut runs = [0.0f64; 5];
            for r in &mut runs {
                let t0 = Instant::now();
                for _ in 0..iters {
                    sink ^= black_box(f());
                }
                *r = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
            }
            runs.sort_by(f64::total_cmp);
            eprintln!("BENCH {label:48} median={:8.3} us  runs=[{:.2}, {:.2}, {:.2}, {:.2}, {:.2}] (sink={sink})", runs[2], runs[0], runs[1], runs[2], runs[3], runs[4]);
        }

        let preamble =
            "You are a DeepSeek-V4.1 coding agent.\nUse `read_file(\"src/main.rs\")` carefully.\n"
                .repeat(820);
        let tools = flat_responses_tools();
        let big_output =
            "pub fn handle_turn(x: u64) -> u64 { /* \"quoted\" \\n */ x.wrapping_mul(31) }\n"
                .repeat(220);
        let serving = family_serving("dsv41");
        let tokenizer = Arc::clone(&serving.tokenizer);
        let env = Arc::new(serving.batch_prep_env(Arc::new(AtomicBool::new(false))));
        let stamp = RequestStamp::from_headers("X-Ember-Request-Stamp: 1.99\r\n");
        let t1_in = json!([
            {"role": "user", "content": "inspect the repo"},
            {"type": "function_call", "call_id": "c1", "name": "read_file", "arguments": "{\"path\":\"a.rs\"}"},
            {"type": "function_call_output", "call_id": "c1", "output": "fn a() {}"}
        ]);
        let resp_t1 = serde_json::to_vec(&json!({"model": "m", "instructions": preamble, "input": t1_in, "tools": tools, "max_output_tokens": 32})).unwrap();
        admit_responses_full_and_record(env.as_ref(), &tokenizer, &resp_t1, &stamp).unwrap();
        let mut t2_in = t1_in.as_array().unwrap().clone();
        t2_in.push(json!({"type": "function_call", "call_id": "c2", "name": "read_file", "arguments": "{\"path\":\"b.rs\"}"}));
        t2_in.push(json!({"type": "function_call_output", "call_id": "c2", "output": big_output}));
        let resp_t2 = serde_json::to_vec(&json!({"model": "m", "instructions": preamble, "input": t2_in, "tools": tools, "max_output_tokens": 32})).unwrap();
        let p_id = env.prompt_tokens().lock().unwrap().id();
        bench5("protocols scan_and_splice_responses 64K+16K", 1_000, || {
            let s = scan_and_splice_responses_body(env.raw_body_cache(), &resp_t2, p_id, true)
                .expect("hit");
            let sl = s.shell_buf.as_ref().map_or(0, |b| b.as_slice().len());
            let su = s
                .matched_input
                .as_ref()
                .and_then(|m| m.suffix_range.as_ref());
            sl + su.map_or(0, |r| r.len())
        });
        let m1 = json!([{"role": "user", "content": "inspect the repo"}, {"role": "assistant", "content": "checking"}, {"role": "user", "content": "continue"}]);
        let msg_t1 = serde_json::to_vec(
            &json!({"model": "m", "max_tokens": 32, "system": preamble, "messages": m1}),
        )
        .unwrap();
        admit_messages_full_and_record(env.as_ref(), &tokenizer, &msg_t1, &stamp, false).unwrap();
        let mut m2 = m1.as_array().unwrap().clone();
        m2.push(json!({"role": "assistant", "content": "working on it"}));
        m2.push(json!({"role": "user", "content": big_output}));
        let msg_t2 = serde_json::to_vec(
            &json!({"model": "m", "max_tokens": 32, "system": preamble, "messages": m2}),
        )
        .unwrap();
        bench5("protocols scan_and_splice_messages 64K+16K", 1_000, || {
            let s = scan_and_splice_messages_body(env.raw_body_cache(), &msg_t2, p_id, false)
                .expect("hit");
            s.shell_buf.as_slice().len()
        });
        let shells: Vec<Vec<u8>> = (0..20usize)
            .map(|i| format!(r#"{{"model":"m","instructions":"","input":[],"tools":[],"max_output_tokens":{}}}"#, 32 + i).into_bytes())
            .collect();
        for s in &shells {
            env.raw_body_cache()
                .lookup_or_parse_protocol_shell(s)
                .unwrap();
        }
        bench5(
            "protocols 4-thread concurrent shell lookup x200",
            40,
            || {
                std::thread::scope(|sc| {
                    let hs: Vec<_> = (0..4usize)
                        .map(|tid| {
                            let (cache, shells) = (env.raw_body_cache(), &shells);
                            sc.spawn(move || {
                                let mut acc = 0usize;
                                for k in 0..200usize {
                                    let v = cache
                                        .lookup_or_parse_protocol_shell(&shells[(tid + k) & 7]);
                                    acc += usize::from(v.unwrap().is_object());
                                }
                                acc
                            })
                        })
                        .collect();
                    hs.into_iter().map(|h| h.join().unwrap()).sum()
                })
            },
        );
    }

    #[test]
    fn parse_json_comma_separated_values_matches_wrapped_array_oracle() {
        for &raw in &[
            &b""[..], b"   \t\r\n ", b", {}", b"{}, ", b"{}, , {}", b"{} {}", b"truefalse",
            b"123abc", b"123\x0b", b"{\"a\":1}", b"{\"bad\":",
            b"  {\"role\":\"user\",\"content\":\"hi\"} , {\"role\":\"assistant\",\"content\":[1,2,3]}  ",
            b"1, 2, true, false, null, \"a,b\", [{\"x\":\"}]}\"}]",
        ] {
            let wrapped = [b"[", raw, b"]"].concat();
            let oracle = serde_json::from_slice::<Vec<Value>>(&wrapped).ok().filter(|v| !v.is_empty());
            assert_eq!(parse_json_comma_separated_values(raw), oracle, "raw={raw:?}");
        }
    }
}
