//! Zero-parse raw JSON message matching for [`super::PromptTokenCache`].
//!
//! Multi-turn coding-agent sessions re-send the full conversation on every turn,
//! with every historical `tool_calls[].function.arguments` encoded as a JSON
//! string. Matching raw `serde_json::Value` messages directly against cached
//! [`CachedMessage`] entries (via `memcmp` on recorded raw argument strings and
//! borrowed content slices) avoids cloning historical messages and re-running
//! `serde_json::from_str` on every earlier tool call before checking the render
//! cache.
//!
//! Every rule here mirrors `serve::request::parse_request_messages_with_layout`
//! (`MessagePartLayout::OfficialDsv41`, `keep_empty_assistant = true`, no audio
//! or developer turns) and `serve::reply_continue::normalise_replayed_replies`,
//! and fails closed (`false`) on any malformed, dropped, or non-aligned input so
//! the caller falls back to full conversion and emits identical errors and bytes.

use std::borrow::Cow;
use std::ops::Deref;
#[cfg(test)]
use std::ops::Range;
use std::sync::Arc;

use ember_core::dsml::{RenderedPrompt, RenderedPromptSuffix};
use serde_json::Value;

use super::chunked::{ChunkedRanges, ChunkedText};
use super::{same_json, CachedMessage};

/// Tool declarations stored in [`super::RenderKey`], supporting borrowed wire
/// slices, owned vectors, and immutable `Arc<[Value]>` menus shared between
/// `PromptTokenCache`, `CachedToolsDraft`, and `CachedToolsSpec` so returning
/// DSML turns prove tool-menu parity in O(1) via `Arc::ptr_eq`.
#[derive(Debug, Clone)]
pub(crate) enum RenderTools<'a> {
    Borrowed(&'a [Value]),
    Owned(Vec<Value>),
    Shared(Arc<[Value]>),
}

impl Default for RenderTools<'_> {
    fn default() -> Self {
        Self::Borrowed(&[])
    }
}

impl<'a> RenderTools<'a> {
    #[inline]
    pub(crate) fn as_slice(&self) -> &[Value] {
        match self {
            Self::Borrowed(s) => s,
            Self::Owned(v) => v.as_slice(),
            Self::Shared(a) => a.as_ref(),
        }
    }

    #[inline]
    pub(crate) fn shared_arc(&self) -> Option<Arc<[Value]>> {
        match self {
            Self::Shared(a) => Some(Arc::clone(a)),
            _ => None,
        }
    }

    #[inline]
    pub(crate) fn ptr_eq(&self, other: &RenderTools<'a>) -> bool {
        match (self, other) {
            (Self::Shared(a), Self::Shared(b)) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }

    pub(crate) fn into_shared(self) -> RenderTools<'static> {
        match self {
            Self::Borrowed(s) => RenderTools::Shared(Arc::from(s.to_vec())),
            Self::Owned(v) => RenderTools::Shared(Arc::from(v)),
            Self::Shared(a) => RenderTools::Shared(a),
        }
    }

    #[inline]
    pub(crate) fn from_cow(cow: Cow<'a, [Value]>) -> Self {
        match cow {
            Cow::Borrowed(s) => Self::Borrowed(s),
            Cow::Owned(v) => Self::Owned(v),
        }
    }

    #[cfg(test)]
    pub(crate) fn to_mut(&mut self) -> &mut Vec<Value> {
        if !matches!(self, Self::Owned(_)) {
            let owned = self.as_slice().to_vec();
            *self = Self::Owned(owned);
        }
        match self {
            Self::Owned(v) => v,
            _ => unreachable!(),
        }
    }
}

impl Deref for RenderTools<'_> {
    type Target = [Value];

    #[inline]
    fn deref(&self) -> &[Value] {
        self.as_slice()
    }
}

impl AsRef<[Value]> for RenderTools<'_> {
    #[inline]
    fn as_ref(&self) -> &[Value] {
        self.as_slice()
    }
}

/// Zero-copy `Arc`-backed chunked rendered prompt shared between `RenderEntry`
/// (which exposes the leading `..cut` prefix via [`SharedRenderedPrefix`]) and
/// the token-cache `Entry` (which keeps the full rendered prompt text and ranges).
#[derive(Debug, Clone)]
pub(crate) struct SharedRenderedPrompt {
    pub(crate) text: ChunkedText,
    pub(crate) special_ranges: ChunkedRanges,
    pub(crate) replay_end: Option<usize>,
    pub(crate) leading_system_end: Option<usize>,
    pub(crate) shared_context_end: Option<usize>,
    pub(crate) continues_marker: bool,
    /// When built by [`Self::from_continuation`], records `(prefix_text_len,
    /// prefix_ranges_len)` already validated on the parent [`SharedRenderedPrefix`]
    /// so `store_render_entries` inspects only newly appended suffix ranges.
    pub(crate) continued_from: Option<(usize, usize)>,
}

impl SharedRenderedPrompt {
    /// Zero-copy continuation builder: appends only `suffix` onto `prefix`'s
    /// immutable chunk chain without allocating or copying the historical prefix.
    pub(crate) fn from_continuation(
        prefix: &SharedRenderedPrefix,
        suffix: RenderedPromptSuffix,
    ) -> Self {
        let text = prefix.text_prefix().extended(suffix.text);
        let special_ranges = prefix.ranges_prefix().extended(suffix.special_ranges);
        Self {
            text,
            special_ranges,
            replay_end: suffix.replay_end,
            leading_system_end: suffix.leading_system_end,
            shared_context_end: suffix.shared_context_end,
            continues_marker: suffix.continues_marker,
            continued_from: Some((prefix.text_len, prefix.ranges_len)),
        }
    }
}

#[cfg(test)]
impl PartialEq<RenderedPrompt> for SharedRenderedPrompt {
    fn eq(&self, other: &RenderedPrompt) -> bool {
        self.text.eq_str(&other.text)
            && self.special_ranges.eq_slice(&other.special_ranges)
            && self.replay_end == other.replay_end
            && self.leading_system_end == other.leading_system_end
            && self.shared_context_end == other.shared_context_end
            && self.continues_marker == other.continues_marker
    }
}

impl From<RenderedPrompt> for SharedRenderedPrompt {
    #[inline]
    fn from(rendered: RenderedPrompt) -> Self {
        Self {
            text: ChunkedText::from_string(rendered.text),
            special_ranges: ChunkedRanges::from_vec(rendered.special_ranges),
            replay_end: rendered.replay_end,
            leading_system_end: rendered.leading_system_end,
            shared_context_end: rendered.shared_context_end,
            continues_marker: rendered.continues_marker,
            continued_from: None,
        }
    }
}

/// Slice view over a rendered prompt's leading prefix (`..text_len` bytes and
/// `..ranges_len` special-token ranges) backed by the same chunked `Arc`
/// buffers stored in the token cache — eliminating a 250 KiB–2.1 MiB prefix
/// copy and `mmap`/page-fault cycle on every continuing DSML turn.
#[derive(Debug, Clone)]
pub(crate) struct SharedRenderedPrefix {
    pub(super) full_text: ChunkedText,
    pub(super) text_len: usize,
    pub(super) full_ranges: ChunkedRanges,
    pub(super) ranges_len: usize,
    pub(crate) leading_system_end: Option<usize>,
}

impl SharedRenderedPrefix {
    #[inline]
    pub(crate) fn text_len(&self) -> usize {
        self.text_len
    }

    #[inline]
    pub(crate) fn ranges_len(&self) -> usize {
        self.ranges_len
    }

    #[inline]
    pub(crate) fn text_prefix(&self) -> ChunkedText {
        self.full_text.prefix_slice(self.text_len)
    }

    #[inline]
    pub(crate) fn ranges_prefix(&self) -> ChunkedRanges {
        self.full_ranges.prefix_slice(self.ranges_len)
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn text(&self) -> Cow<'_, str> {
        self.full_text.slice_to_cow(0..self.text_len)
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn special_ranges(&self) -> Cow<'_, [Range<usize>]> {
        self.full_ranges.prefix_to_cow(self.ranges_len)
    }

    #[cfg(test)]
    pub(crate) fn test_dummy() -> Self {
        Self {
            full_text: ChunkedText::from_string(String::new()),
            text_len: 0,
            full_ranges: ChunkedRanges::from_vec(Vec::new()),
            ranges_len: 0,
            leading_system_end: None,
        }
    }
}

/// Stored render-ring handle plus the interned shared DSML tool-menu `Arc` (if
/// non-empty) and optional shared leading-system preamble handle so cold Turn 0
/// seeds both `CachedToolsDraft` and `RawChatPrefixCache.shared_systems`.
pub(crate) struct StoredRender {
    pub(crate) prefix: Arc<SharedRenderedPrefix>,
    pub(crate) tools: Option<Arc<[Value]>>,
    pub(crate) system_prefix: Option<(Arc<SharedRenderedPrefix>, usize)>,
}

/// Stateless mirror of `serve::reply_continue::normalise_replayed_replies` for
/// an assistant message carrying non-empty `tool_calls`.
#[inline]
pub(super) fn normalized_assistant_tool_content(raw: &str, normalise_replies: bool) -> &str {
    if !normalise_replies {
        return raw;
    }
    if raw == "." {
        ""
    } else {
        raw.strip_suffix("\n\n").unwrap_or(raw)
    }
}

#[inline]
fn text_part_str(part: &Value) -> Option<&str> {
    let obj = part.as_object()?;
    let mut is_text = false;
    let mut text: Option<&str> = None;
    for (k, v) in obj {
        match k.as_str() {
            "type" => is_text = matches!(v.as_str(), Some("text" | "input_text" | "output_text")),
            "text" => text = v.as_str(),
            _ => {}
        }
    }
    if is_text {
        text
    } else {
        None
    }
}

/// Extract the borrowed effective `content` string of a raw JSON message for
/// the O(1) `(tail_content_len, tail_content_hash)` pre-filter, returning `None`
/// when `content` is a multi-part array (or invalid part) so the caller skips
/// the pre-filter and falls through to exact [`raw_matches_cached`].
#[inline]
pub(super) fn raw_tail_content_str(raw: &Value, normalise_replies: bool) -> Option<&str> {
    let obj = raw.as_object()?;
    let mut role: Option<&str> = None;
    let mut content: Option<&Value> = None;
    let mut has_tool_calls = false;
    for (k, v) in obj {
        match k.as_str() {
            "role" => role = v.as_str(),
            "content" => content = Some(v),
            "tool_calls" => has_tool_calls = v.as_array().is_some_and(|calls| !calls.is_empty()),
            _ => {}
        }
    }
    let norm = normalise_replies && role == Some("assistant") && has_tool_calls;
    match content {
        None
        | Some(Value::Null)
        | Some(Value::Bool(_))
        | Some(Value::Number(_))
        | Some(Value::Object(_)) => Some(""),
        Some(Value::String(s)) => Some(normalized_assistant_tool_content(s.as_str(), norm)),
        Some(Value::Array(parts)) => match parts.as_slice() {
            [] => Some(""),
            [only] => {
                let text = text_part_str(only)?;
                Some(normalized_assistant_tool_content(text, norm))
            }
            _ => None,
        },
    }
}

/// Whether a raw JSON suffix can safely continue a tool-bearing DSML prefix:
/// it must start with an `assistant` turn (so it never merges into a trailing
/// prefix `user`/`tool` run) and carry no `tool` result before an `assistant`
/// turn with non-empty `tool_calls` (establishing call ordering).
#[inline]
pub(super) fn raw_suffix_continues_tool_history(suffix: &[Value]) -> bool {
    let Some(first) = suffix.first().and_then(Value::as_object) else {
        return false;
    };
    let mut is_assistant = false;
    let mut has_tool_calls = false;
    for (k, v) in first {
        match k.as_str() {
            "role" => is_assistant = v.as_str() == Some("assistant"),
            "tool_calls" => has_tool_calls = v.as_array().is_some_and(|calls| !calls.is_empty()),
            _ => {}
        }
    }
    if !is_assistant {
        return false;
    }
    if has_tool_calls {
        return true;
    }
    for raw in &suffix[1..] {
        let Some(obj) = raw.as_object() else {
            return false;
        };
        let mut role: Option<&str> = None;
        let mut calls_non_empty = false;
        for (k, v) in obj {
            match k.as_str() {
                "role" => role = v.as_str(),
                "tool_calls" => {
                    calls_non_empty = v.as_array().is_some_and(|calls| !calls.is_empty());
                }
                _ => {}
            }
        }
        if role == Some("tool") {
            return false;
        }
        if role == Some("assistant") && calls_non_empty {
            return true;
        }
    }
    true
}

#[inline]
fn raw_content_matches(
    raw_content: Option<&Value>,
    expected: &str,
    norm_tool_content: bool,
) -> bool {
    match raw_content {
        None
        | Some(Value::Null)
        | Some(Value::Bool(_))
        | Some(Value::Number(_))
        | Some(Value::Object(_)) => expected.is_empty(),
        Some(Value::String(s)) => {
            normalized_assistant_tool_content(s.as_str(), norm_tool_content) == expected
        }
        Some(Value::Array(parts)) => match parts.as_slice() {
            [] => expected.is_empty(),
            [only] => {
                let Some(text) = text_part_str(only) else {
                    return false;
                };
                normalized_assistant_tool_content(text, norm_tool_content) == expected
            }
            many => {
                if norm_tool_content {
                    // Multi-part assistant tool-call content under reply
                    // normalization is rare; fail closed to the full path.
                    return false;
                }
                let mut rem = expected;
                for (idx, part) in many.iter().enumerate() {
                    let Some(text) = text_part_str(part) else {
                        return false;
                    };
                    if idx > 0 {
                        let Some(after_sep) = rem.strip_prefix("\n\n") else {
                            return false;
                        };
                        rem = after_sep;
                    }
                    let Some(after_text) = rem.strip_prefix(text) else {
                        return false;
                    };
                    rem = after_text;
                }
                rem.is_empty()
            }
        },
    }
}

fn raw_tool_calls_match(raw_tool_calls: Option<&Value>, cached: &CachedMessage) -> bool {
    match raw_tool_calls.filter(|value| !value.is_null()) {
        None => cached.message.tool_calls.is_empty(),
        Some(Value::Array(calls)) => {
            if calls.len() != cached.message.tool_calls.len() {
                return false;
            }
            for (idx, (raw_call, cached_call)) in
                calls.iter().zip(&cached.message.tool_calls).enumerate()
            {
                let Some(call_obj) = raw_call.as_object() else {
                    return false;
                };
                let mut kind: Option<&Value> = None;
                let mut function: Option<&Value> = None;
                let mut id: Option<&Value> = None;
                for (k, v) in call_obj {
                    match k.as_str() {
                        "type" => kind = Some(v),
                        "function" => function = Some(v),
                        "id" => id = Some(v),
                        _ => {}
                    }
                }
                match kind {
                    None | Some(Value::Null) => {}
                    Some(Value::String(kind)) if kind == "function" => {}
                    Some(_) => return false,
                }
                if id.and_then(Value::as_str) != cached_call.id.as_deref() {
                    return false;
                }
                let Some(fn_obj) = function.and_then(Value::as_object) else {
                    return false;
                };
                let mut name: Option<&str> = None;
                let mut arguments: Option<&Value> = None;
                for (k, v) in fn_obj {
                    match k.as_str() {
                        "name" => name = v.as_str(),
                        "arguments" => arguments = Some(v),
                        _ => {}
                    }
                }
                if name != Some(cached_call.name.as_str()) {
                    return false;
                }
                match arguments {
                    Some(Value::String(text)) => {
                        let stored = cached.raw_tool_args.get(idx).and_then(|opt| opt.as_deref());
                        if stored != Some(text.as_str()) {
                            return false;
                        }
                    }
                    Some(obj @ Value::Object(_)) => {
                        if !same_json(obj, &cached_call.arguments) {
                            return false;
                        }
                    }
                    None => {
                        if !cached_call
                            .arguments
                            .as_object()
                            .is_some_and(|map| map.is_empty())
                        {
                            return false;
                        }
                    }
                    Some(_) => return false,
                }
            }
            true
        }
        Some(_) => false,
    }
}

/// Prove that raw JSON message `raw` converts under `OfficialDsv41`
/// (`keep_empty_assistant = true`, no audio/developer turn, optional
/// `normalise_replies`) to a kept message byte-identical to `cached` with no
/// validation errors. Fails closed (`false`) on any discrepancy or malformed
/// field.
pub(super) fn raw_matches_cached(
    raw: &Value,
    cached: &CachedMessage,
    normalise_replies: bool,
) -> bool {
    let Some(obj) = raw.as_object() else {
        return false;
    };
    let mut role_val: Option<&Value> = None;
    let mut content_val: Option<&Value> = None;
    let mut tool_call_id_val: Option<&Value> = None;
    let mut reasoning_content_val: Option<&Value> = None;
    let mut thinking_val: Option<&Value> = None;
    let mut reasoning_val: Option<&Value> = None;
    let mut tool_calls_val: Option<&Value> = None;
    for (k, v) in obj {
        match k.as_str() {
            "role" => role_val = Some(v),
            "content" => content_val = Some(v),
            "tool_call_id" => tool_call_id_val = Some(v),
            "reasoning_content" => reasoning_content_val = Some(v),
            "thinking" => thinking_val = Some(v),
            "reasoning" => reasoning_val = Some(v),
            "tool_calls" => tool_calls_val = Some(v),
            "function_call" => {
                if !v.is_null() {
                    return false;
                }
            }
            _ => {}
        }
    }
    let role = role_val.and_then(Value::as_str).unwrap_or("user");
    if role != cached.message.role {
        return false;
    }
    // A kept DSML message must satisfy `parse_request_messages_with_layout`'s
    // `keep` predicate; reject synthetic empty fallback messages so a dropped
    // empty user message can never alias one.
    let cached_kept = !cached.message.content.is_empty()
        || !cached.message.tool_calls.is_empty()
        || role == "tool"
        || role == "assistant"
        || cached.message.reasoning.is_some();
    if !cached_kept {
        return false;
    }
    if tool_call_id_val.and_then(Value::as_str) != cached.message.tool_call_id.as_deref() {
        return false;
    }
    let effective_reasoning = if role == "assistant" {
        [reasoning_content_val, thinking_val, reasoning_val]
            .into_iter()
            .flatten()
            .find(|value| !value.is_null())
    } else {
        reasoning_content_val.filter(|value| !value.is_null())
    };
    match effective_reasoning {
        None => {
            if cached.message.reasoning.is_some() {
                return false;
            }
        }
        Some(Value::String(text)) => {
            if cached.message.reasoning.as_deref() != Some(text.as_str()) {
                return false;
            }
        }
        Some(_) => return false,
    }
    let norm_tool_content =
        normalise_replies && role == "assistant" && !cached.message.tool_calls.is_empty();
    if !raw_content_matches(content_val, &cached.message.content, norm_tool_content) {
        return false;
    }
    raw_tool_calls_match(tool_calls_val, cached)
}

impl super::PromptTokenCache {
    /// Look up a DSML render entry already identified via raw HTTP byte `memcmp`
    /// on the leading `prefix_msg_len` raw JSON messages (`prefix_ptr` is the
    /// `Arc<RenderedPrefix>` stored when those exact raw bytes were rendered).
    ///
    /// Mirrors [`Self::render_lookup_raw`] without walking historical raw JSON
    /// messages: verifies `Arc::ptr_eq(&entry.prefix, prefix_ptr)`,
    /// `entry.msg_len == prefix_msg_len`, `entry.key.as_ref() == key`, and (for
    /// continuations with tool history) `raw_suffix_continues_tool_history`.
    /// Fails closed (`RawRenderLookup::Miss`) if the entry was evicted or any
    /// check disagrees.
    pub(crate) fn render_lookup_prematched<'a>(
        &mut self,
        prefix_ptr: &std::sync::Arc<SharedRenderedPrefix>,
        prefix_msg_len: usize,
        raw_suffix: &[Value],
        key: &'a super::RenderKey<'a>,
        allow_exact: bool,
    ) -> super::RawRenderLookup<'a> {
        let is_exact = raw_suffix.is_empty();
        if prefix_msg_len == 0 || (is_exact && !allow_exact) {
            return super::RawRenderLookup::Miss;
        }
        let prefix_addr = std::sync::Arc::as_ptr(prefix_ptr) as usize;
        let Some(slot) = self
            .render_indices
            .by_prefix_ptr
            .get(&prefix_addr)
            .copied()
            .filter(|&slot| self.render.slot(slot).msg_len == prefix_msg_len)
        else {
            if !is_exact {
                if let Some(hit) = self.lookup_shared_system_prematched(
                    prefix_ptr,
                    prefix_msg_len,
                    raw_suffix,
                    key,
                    allow_exact,
                ) {
                    return super::RawRenderLookup::Prefix(hit);
                }
            }
            return super::RawRenderLookup::Miss;
        };
        let entry = self.render.slot(slot);
        if !is_exact && entry.has_tool_history && !raw_suffix_continues_tool_history(raw_suffix) {
            return super::RawRenderLookup::Miss;
        }
        if entry.key.as_ref() != key {
            return super::RawRenderLookup::Miss;
        }
        if is_exact {
            let promoted_slot = self.promote_render(slot);
            let entry = self.render.slot(promoted_slot);
            let reused_bytes = entry.full_text_len();
            let shared_first_turn = entry.shared_first_turn();
            let first_turn_no_assistant = entry.first_turn_no_assistant();
            self.render_hits += 1;
            self.render_reused_bytes += reused_bytes as u64;
            if let Some(tokenized) = entry.tokenized.clone() {
                self.hits += 1;
                self.reused_tokens += tokenized.ids.len() as u64;
                return super::RawRenderLookup::ExactTokenized {
                    tokenized,
                    shared_first_turn,
                    first_turn_no_assistant,
                };
            }
            return super::RawRenderLookup::ExactRendered {
                rendered: entry.reconstruct_prompt(),
                prefix: std::sync::Arc::clone(&entry.prefix),
                shared_first_turn,
                first_turn_no_assistant,
            };
        }
        let entry = self.render.slot(slot);
        super::RawRenderLookup::Prefix(super::RawRenderHit {
            hit: super::RenderHit {
                request_key: key,
                interned_key: std::sync::Arc::downgrade(&entry.key),
                key_hash: entry.key_hash,
                prefix: std::sync::Arc::clone(&entry.prefix),
                start: entry.start,
                covered: entry.messages.len(),
                last_role: entry
                    .messages
                    .last()
                    .expect("non-empty render entry")
                    .message
                    .role
                    .clone(),
                parent_ids: entry
                    .tokenized
                    .as_ref()
                    .map(|t| std::sync::Arc::downgrade(&t.ids)),
                shared_system_tokens: None,
                is_shared_system: false,
            },
            prefix_messages: entry.messages.clone(),
            prefix_msg_bytes: entry.msg_bytes,
            prefix_has_tool_history: entry.has_tool_history,
            prefix_has_assistant: entry.has_assistant,
            prefix_leading_systems: entry.leading_systems,
            prefix_all_leading_system: entry.all_leading_system,
            prefix_first_is_system: entry
                .messages
                .first()
                .is_some_and(|m| m.message.role == "system"),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prompt_token_cache::{
        PromptTokenCache, RawRenderLookup, RenderKey, RenderLookup, RenderStore,
    };
    use crate::serve::{parse_dsml_raw_suffix, request_messages_for_dsml_with_raw};
    use serde_json::json;
    use std::sync::Arc;

    fn normalise_replayed_replies(messages: &mut [ember_core::Message]) {
        for message in messages
            .iter_mut()
            .filter(|m| m.role == "assistant" && !m.tool_calls.is_empty())
        {
            if message.content == "." {
                message.content.clear();
            } else if let Some(kept) = message.content.strip_suffix("\n\n") {
                let len = kept.len();
                message.content.truncate(len);
            }
        }
    }

    fn sample_tools() -> Vec<Value> {
        vec![json!({
            "type": "function",
            "function": {
                "name": "edit_file",
                "description": "Edit a file block",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "target": {"type": "string"},
                        "line": {"type": "integer"}
                    },
                    "required": ["path", "target"]
                }
            }
        })]
    }

    fn dsml_opts() -> ember_core::RenderOptions {
        ember_core::RenderOptions {
            add_generation_prompt: true,
            enable_thinking: Some(true),
            style: ember_core::chat::TemplateStyle {
                thinking_by_default: true,
                reasoning_preamble: false,
                format: ember_core::chat::ChatFormat::DeepSeek,
            },
            reasoning_effort: None,
            preserve_thinking: Some(true),
            response_format: None,
            tool_choice_required: false,
        }
    }

    fn key_for(tools: &[Value]) -> RenderKey<'_> {
        RenderKey {
            thinking: true,
            drop_thinking: false,
            effort: None,
            tool_choice_required: false,
            response_format: None,
            tools: RenderTools::Borrowed(tools),
        }
    }

    #[test]
    fn raw_lookup_matches_prefix_and_exact_with_reply_normalisation_and_multipart() {
        let enc = ember_core::dsml::DsmlEncoder::from_builtin_asset();
        let opts = dsml_opts();
        let tools = sample_tools();
        let key = key_for(&tools);

        let turn1_req = json!({
            "tools": tools,
            "messages": [
                {"role": "system", "content": "System instructions."},
                {"role": "user", "content": [{"type": "text", "text": "Part A"}, {"type": "text", "text": "Part B"}]},
                {
                    "role": "assistant",
                    "content": ".",
                    "reasoning_content": "Check file first.",
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "edit_file",
                            "arguments": "{\"path\":\"a.rs\",\"target\":\"foo\",\"line\":10}"
                        }
                    }]
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "ok\n"}
            ]
        });

        let (mut msgs1, raw1) =
            request_messages_for_dsml_with_raw(&turn1_req, "", None, true).unwrap();
        normalise_replayed_replies(&mut msgs1);
        let rendered1 =
            SharedRenderedPrompt::from(enc.render_prompt(&msgs1, Some(&tools), &opts).unwrap());

        let mut cache = PromptTokenCache::new();
        let stored1 = cache
            .store_render_with_raw(
                msgs1.clone(),
                raw1,
                RenderStore::Full(key.clone()),
                msgs1.len(),
                &rendered1,
            )
            .expect("stored");
        cache.attach_render_tokens(
            &stored1.prefix,
            crate::prompt_token_cache::ExactTokenized {
                ids: Arc::new(vec![1, 2, 3, 4]),
                replay_tokens: 3,
                leading_system_tokens: Some(2),
                shared_context_tokens: None,
                continues_marker: true,
                max_id: 4,
            },
        );

        let raw_list1 = turn1_req["messages"].as_array().unwrap();
        match cache.render_lookup_raw(raw_list1, &key, true, true) {
            RawRenderLookup::ExactTokenized {
                tokenized,
                shared_first_turn,
                first_turn_no_assistant,
            } => {
                assert_eq!(&*tokenized.ids, &[1, 2, 3, 4]);
                assert!(!shared_first_turn);
                assert!(!first_turn_no_assistant);
            }
            _ => panic!("expected ExactTokenized raw hit on identical Turn 1"),
        }

        // Turn 2 extends Turn 1 with a trailing-newline assistant call + tool result.
        let mut raw_list2 = raw_list1.clone();
        raw_list2.push(json!({
            "role": "assistant",
            "content": "Applying fix\n\n",
            "reasoning_content": "Next edit.",
            "tool_calls": [{
                "id": "call_2",
                "type": "function",
                "function": {
                    "name": "edit_file",
                    "arguments": "{\"path\":\"b.rs\",\"target\":\"bar\",\"line\":20}"
                }
            }]
        }));
        raw_list2.push(json!({
            "role": "tool",
            "tool_call_id": "call_2",
            "content": "done"
        }));
        let turn2_req = json!({ "tools": tools, "messages": raw_list2.clone() });

        let raw_hit = match cache.render_lookup_raw(&raw_list2, &key, true, true) {
            RawRenderLookup::Prefix(hit) => hit,
            _ => panic!("expected Prefix raw hit on Turn 2"),
        };
        assert_eq!(raw_hit.covered(), 4);
        assert_eq!(raw_hit.last_role(), "tool");

        let (mut suffix_msgs, suffix_raw) =
            parse_dsml_raw_suffix(&raw_list2[raw_hit.covered()..], raw_hit.covered())
                .unwrap()
                .expect("aligned suffix");
        normalise_replayed_replies(&mut suffix_msgs);
        let fast_rendered2 = enc
            .render_prompt_continuing_parts(
                &suffix_msgs,
                raw_hit.start(),
                &opts,
                &raw_hit.prefix().text(),
                &raw_hit.prefix().special_ranges(),
                raw_hit.prefix().leading_system_end,
                Some(raw_hit.last_role()),
                true,
            )
            .unwrap();

        let (mut full_msgs2, _) =
            request_messages_for_dsml_with_raw(&turn2_req, "", None, true).unwrap();
        normalise_replayed_replies(&mut full_msgs2);
        let full_rendered2 = enc.render_prompt(&full_msgs2, Some(&tools), &opts).unwrap();
        assert_eq!(fast_rendered2.text, full_rendered2.text);
        assert_eq!(fast_rendered2.special_ranges, full_rendered2.special_ranges);
        assert_eq!(fast_rendered2.replay_end, full_rendered2.replay_end);
        assert_eq!(
            fast_rendered2.leading_system_end,
            full_rendered2.leading_system_end
        );
        assert_eq!(
            fast_rendered2.continues_marker,
            full_rendered2.continues_marker
        );

        let fast_rendered2_shared = SharedRenderedPrompt::from(fast_rendered2);
        let stored2 = cache.store_render_continued_raw(
            &raw_hit,
            suffix_msgs,
            suffix_raw,
            full_msgs2.len(),
            &fast_rendered2_shared,
        );
        assert!(stored2.is_some());

        // Turn 3 must hit Turn 2 (including Turn 2's normalized "Applying fix\n\n"!)
        let mut raw_list3 = raw_list2.clone();
        raw_list3.push(json!({
            "role": "assistant",
            "content": "Final check",
            "tool_calls": [{
                "id": "call_3",
                "type": "function",
                "function": {
                    "name": "edit_file",
                    "arguments": "{\"path\":\"c.rs\",\"target\":\"baz\",\"line\":30}"
                }
            }]
        }));
        match cache.render_lookup_raw(&raw_list3, &key, true, true) {
            RawRenderLookup::Prefix(hit) => assert_eq!(hit.covered(), 6),
            _ => panic!("expected Prefix raw hit on Turn 3 after continued raw store"),
        }
    }

    #[test]
    fn raw_lookup_fails_closed_on_malformed_reformatted_and_dropped_messages() {
        let enc = ember_core::dsml::DsmlEncoder::from_builtin_asset();
        let opts = dsml_opts();
        let tools = sample_tools();
        let key = key_for(&tools);

        let base_req = json!({
            "tools": tools,
            "messages": [
                {"role": "system", "content": "Sys 1"},
                {"role": "system", "content": "Sys 2"},
                {
                    "role": "assistant",
                    "content": "call",
                    "tool_calls": [{
                        "id": "c1",
                        "type": "function",
                        "function": {
                            "name": "edit_file",
                            "arguments": "{\"path\":\"a.rs\",\"target\":\"x\"}"
                        }
                    }]
                },
                {"role": "tool", "tool_call_id": "c1", "content": "ok"}
            ]
        });
        let (mut msgs, raw) =
            request_messages_for_dsml_with_raw(&base_req, "", None, true).unwrap();
        normalise_replayed_replies(&mut msgs);
        let rendered =
            SharedRenderedPrompt::from(enc.render_prompt(&msgs, Some(&tools), &opts).unwrap());
        let mut cache = PromptTokenCache::new();
        cache.store_render_with_raw(
            msgs.clone(),
            raw,
            RenderStore::Full(key.clone()),
            msgs.len(),
            &rendered,
        );

        let base_list = base_req["messages"].as_array().unwrap();

        // 1. Reformatted whitespace in arguments string fails closed on raw path,
        //    and fallback render_lookup still finds the semantic hit.
        let mut reformatted = base_list.clone();
        reformatted[2]["tool_calls"][0]["function"]["arguments"] =
            json!("{ \"path\": \"a.rs\", \"target\": \"x\" }");
        assert!(matches!(
            cache.render_lookup_raw(&reformatted, &key, true, true),
            RawRenderLookup::Miss
        ));
        let (mut parsed_reformatted, _) = request_messages_for_dsml_with_raw(
            &json!({"tools": tools, "messages": reformatted}),
            "",
            None,
            true,
        )
        .unwrap();
        normalise_replayed_replies(&mut parsed_reformatted);
        assert!(matches!(
            cache.render_lookup(&parsed_reformatted, &key, true),
            RenderLookup::ExactRendered { .. }
        ));

        // 2. Malformed prefix fields (function_call, bad reasoning_content, bad tool type,
        //    non-object arguments, unsupported content block) must all fail closed.
        let mut with_fn_call = base_list.clone();
        with_fn_call[0]["function_call"] = json!({"name": "legacy"});
        assert!(matches!(
            cache.render_lookup_raw(&with_fn_call, &key, true, true),
            RawRenderLookup::Miss
        ));

        let mut bad_reasoning = base_list.clone();
        bad_reasoning[2]["reasoning_content"] = json!(123);
        assert!(matches!(
            cache.render_lookup_raw(&bad_reasoning, &key, true, true),
            RawRenderLookup::Miss
        ));

        let mut bad_tc_type = base_list.clone();
        bad_tc_type[2]["tool_calls"][0]["type"] = json!("custom");
        assert!(matches!(
            cache.render_lookup_raw(&bad_tc_type, &key, true, true),
            RawRenderLookup::Miss
        ));

        let mut bad_content_part = base_list.clone();
        bad_content_part[1]["content"] = json!([{"type": "image_url", "image_url": {"url": "x"}}]);
        assert!(matches!(
            cache.render_lookup_raw(&bad_content_part, &key, true, true),
            RawRenderLookup::Miss
        ));

        // 3. Dropped empty user message in suffix returns None from parse_dsml_raw_suffix
        //    so caller falls back cleanly to full conversion.
        let suffix_with_empty = vec![
            json!({"role": "user", "content": ""}),
            json!({"role": "user", "content": "real"}),
        ];
        assert!(parse_dsml_raw_suffix(&suffix_with_empty, 4)
            .unwrap()
            .is_none());

        // 4. Malformed suffix preserves exact 0-based message index in error message.
        let bad_suffix = vec![json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": "c2",
                "type": "function",
                "function": {"name": "edit_file", "arguments": "{not json"}
            }]
        })];
        let err = parse_dsml_raw_suffix(&bad_suffix, 4)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("message 4 tool_calls `edit_file` arguments are not valid JSON"),
            "unexpected suffix error: {err}"
        );
    }

    #[test]
    fn shared_first_turn_matches_on_two_system_messages() {
        let enc = ember_core::dsml::DsmlEncoder::from_builtin_asset();
        let opts = dsml_opts();
        let key = RenderKey {
            thinking: true,
            drop_thinking: false,
            effort: None,
            tool_choice_required: false,
            response_format: None,
            tools: RenderTools::Borrowed(&[]),
        };
        let req = json!({
            "messages": [
                {"role": "system", "content": "Base harness"},
                {"role": "system", "content": "Workspace context"},
                {"role": "user", "content": "Solve task"}
            ]
        });
        let (msgs, raw) = request_messages_for_dsml_with_raw(&req, "", None, true).unwrap();
        let rendered = SharedRenderedPrompt::from(enc.render_prompt(&msgs, None, &opts).unwrap());
        let mut cache = PromptTokenCache::new();
        let stored = cache
            .store_render_with_raw(
                msgs.clone(),
                raw,
                RenderStore::Full(key.clone()),
                msgs.len(),
                &rendered,
            )
            .unwrap();
        cache.attach_render_tokens(
            &stored.prefix,
            crate::prompt_token_cache::ExactTokenized {
                ids: Arc::new(vec![10, 20]),
                replay_tokens: 2,
                leading_system_tokens: Some(1),
                shared_context_tokens: None,
                continues_marker: true,
                max_id: 20,
            },
        );
        match cache.render_lookup_raw(req["messages"].as_array().unwrap(), &key, true, true) {
            RawRenderLookup::ExactTokenized {
                shared_first_turn, ..
            } => assert!(shared_first_turn),
            _ => panic!("expected ExactTokenized with shared_first_turn = true"),
        }
    }

    #[test]
    fn single_pass_raw_match_handles_reordered_keys_and_malformed_calls() {
        let enc = ember_core::dsml::DsmlEncoder::from_builtin_asset();
        let tools = sample_tools();
        let opts = dsml_opts();
        let key = key_for(&tools);

        let canonical_req = json!({
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": [{"type": "text", "text": "part1"}, {"type": "text", "text": "part2"}]},
                {
                    "role": "assistant",
                    "content": "checking\n\n",
                    "reasoning_content": "plan",
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "edit_file", "arguments": "{\"path\":\"a.rs\",\"target\":\"x\"}"}
                    }]
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "ok"}
            ]
        });
        let (mut msgs, raw) =
            request_messages_for_dsml_with_raw(&canonical_req, "", None, true).unwrap();
        normalise_replayed_replies(&mut msgs);
        let rendered =
            SharedRenderedPrompt::from(enc.render_prompt(&msgs, Some(&tools), &opts).unwrap());
        let mut cache = PromptTokenCache::new();
        cache.store_render_with_raw(
            msgs.clone(),
            raw,
            RenderStore::Full(key.clone()),
            msgs.len(),
            &rendered,
        );

        // Reordered keys across message, multipart content, tool_call, and function objects must hit.
        let reordered = vec![
            json!({"content": "sys", "role": "system", "function_call": null}),
            json!({"content": [{"text": "part1", "type": "text"}, {"text": "part2", "type": "text"}], "role": "user"}),
            json!({
                "tool_calls": [{
                    "function": {"arguments": "{\"path\":\"a.rs\",\"target\":\"x\"}", "name": "edit_file"},
                    "id": "call_1",
                    "type": "function"
                }],
                "reasoning_content": "plan",
                "content": "checking\n\n",
                "role": "assistant"
            }),
            json!({"content": "ok", "tool_call_id": "call_1", "role": "tool"}),
        ];
        match cache.render_lookup_raw(&reordered, &key, true, true) {
            RawRenderLookup::ExactRendered {
                rendered: actual, ..
            } => assert_eq!(actual.text.to_string_flat(), rendered.text.to_string_flat()),
            _ => panic!("expected ExactRendered hit for reordered-key raw messages"),
        }

        // Non-object call or non-object function or non-null function_call must fail closed.
        let mut non_obj_call = reordered.clone();
        non_obj_call[2]["tool_calls"] = json!([123]);
        assert!(matches!(
            cache.render_lookup_raw(&non_obj_call, &key, true, true),
            RawRenderLookup::Miss
        ));

        let mut non_obj_fn = reordered.clone();
        non_obj_fn[2]["tool_calls"][0]["function"] = json!("bad");
        assert!(matches!(
            cache.render_lookup_raw(&non_obj_fn, &key, true, true),
            RawRenderLookup::Miss
        ));

        let mut non_null_fc = reordered.clone();
        non_null_fc[0]["function_call"] = json!({"name": "legacy"});
        assert!(matches!(
            cache.render_lookup_raw(&non_null_fc, &key, true, true),
            RawRenderLookup::Miss
        ));
    }

    #[test]
    fn shared_rendered_prefix_and_dsml_tools_ptr_eq_parity() {
        let enc = ember_core::dsml::DsmlEncoder::from_builtin_asset();
        let opts = dsml_opts();
        let tools = sample_tools();
        let key0 = key_for(&tools);

        let req0 = json!({
            "tools": tools,
            "messages": [
                {"role": "system", "content": "DSV41 harness."},
                {"role": "user", "content": "Inspect build."}
            ]
        });
        let (msgs0, raw0) = request_messages_for_dsml_with_raw(&req0, "", None, true).unwrap();
        let rendered0 =
            SharedRenderedPrompt::from(enc.render_prompt(&msgs0, Some(&tools), &opts).unwrap());
        let mut cache = PromptTokenCache::new();
        let stored0 = cache
            .store_render_with_raw(
                msgs0.clone(),
                raw0,
                RenderStore::Full(key0),
                msgs0.len(),
                &rendered0,
            )
            .expect("stored Turn 0");

        // SharedRenderedPrefix shares the exact same backing Arcs without copying.
        assert!(stored0.prefix.full_text.shares_backing(&rendered0.text));
        assert!(stored0
            .prefix
            .full_ranges
            .shares_backing(&rendered0.special_ranges));

        // Interned RenderKey converted tools into `RenderTools::Shared(Arc<[Value]>)`.
        let shared_tools = stored0.tools.expect("interned shared DSML tools Arc");
        let plan_auto = crate::grammar_serve::tool_plan(&req0).unwrap().unwrap();
        let draft = crate::grammar_serve::CachedToolsDraft::from_native_plan(
            &plan_auto,
            Arc::new(serde_json::Map::new()),
        )
        .with_dsml_declarations(Some(Arc::clone(&shared_tools)));
        let raw_tools_bytes: Arc<[u8]> = Arc::from(serde_json::to_vec(&tools).unwrap());
        let spec = draft.into_spec(raw_tools_bytes);

        // Full-menu (`auto`) returns the exact same Arc pointer -> O(1) RenderTools::ptr_eq!
        let from_spec = spec
            .dsml_declarations(&plan_auto)
            .expect("auto tool_choice reuses shared DSML declarations");
        assert!(Arc::ptr_eq(from_spec, &shared_tools));
        let key_shared = RenderKey {
            thinking: true,
            drop_thinking: false,
            effort: None,
            tool_choice_required: false,
            response_format: None,
            tools: RenderTools::Shared(Arc::clone(from_spec)),
        };
        assert!(cache.render[0].key.tools.ptr_eq(&key_shared.tools));
        assert_eq!(cache.render[0].key.as_ref(), &key_shared);

        // Named `tool_choice` (`Only`) must NOT reuse the full-menu shared Arc.
        let req_only = json!({
            "tools": tools,
            "tool_choice": {"type": "function", "function": {"name": "edit_file"}},
            "messages": req0["messages"]
        });
        let plan_only = crate::grammar_serve::tool_plan(&req_only).unwrap().unwrap();
        assert!(
            spec.dsml_declarations(&plan_only).is_none(),
            "named tool_choice must never alias full-menu DSML declarations"
        );
    }

    #[test]
    fn raw_match_handles_assistant_reasoning_aliases_and_input_output_text() {
        let req = json!({
            "messages": [
                {
                    "role": "user",
                    "thinking": "ignored on user",
                    "content": [{"type": "input_text", "text": "part1"}, {"type": "text", "text": "part2"}]
                },
                {
                    "role": "assistant",
                    "reasoning_content": null,
                    "thinking": "step 1",
                    "content": [{"type": "output_text", "text": "done"}]
                },
                {
                    "role": "assistant",
                    "reasoning": "step 2",
                    "content": "next"
                }
            ]
        });
        let (msgs, raw_args) = request_messages_for_dsml_with_raw(&req, "", None, true).unwrap();
        let raw_list = req["messages"].as_array().unwrap();
        for (raw, (msg, args)) in raw_list.iter().zip(msgs.iter().zip(raw_args.iter())) {
            let cached = CachedMessage {
                message: msg.clone(),
                raw_tool_args: args.clone(),
                bytes: 0,
            };
            assert!(raw_matches_cached(raw, &cached, false));
        }
        // Fail closed when an assistant alias carries a non-string value.
        let cached_asst = CachedMessage {
            message: msgs[1].clone(),
            raw_tool_args: raw_args[1].clone(),
            bytes: 0,
        };
        assert!(!raw_matches_cached(
            &json!({"role": "assistant", "thinking": 123, "content": "done"}),
            &cached_asst,
            false
        ));
        assert!(!raw_matches_cached(
            &json!({"role": "assistant", "reasoning": "different", "content": "done"}),
            &cached_asst,
            false
        ));
    }
}
