//! Zero-parse raw JSON message matching and cache-ID-scoped tokenized lookup
//! for [`super::JinjaChatTemplate`].
//!
//! Multi-turn coding-agent sessions on native Jinja frontends (Qwen 3.8,
//! GLM 5.3) re-send the full conversation on every turn, with every historical
//! `tool_calls[].function.arguments` encoded as a JSON string. Matching raw
//! `serde_json::Value` messages directly against cached [`CachedMsg`] nodes via
//! borrowed `memcmp` on content and recorded `raw_tool_args` eliminates:
//!
//! 1. Full `Message` cloning and historical `serde_json::from_str` re-parsing on
//!    TP4/TP8 sibling ranks (`ExactTokenized` / `ExactRendered`) and Rank 0
//!    Turn N -> Turn N+1 continuations (`Prefix`).
//! 2. Rendered prompt `String` copying and full-buffer plain token-cache scans
//!    on exact same-turn repeats when the originating `PromptTokenCache`
//!    (`cache_id`) has already attached its finalized `(ids, max_id)`.
//! 3. Prefix message fingerprinting and deep `same_json_strict` re-verification
//!    when continuing from a verified raw prefix.
//!
//! Every rule here mirrors `serve::request::parse_request_messages_core` under
//! `MessagePartLayout::Legacy` (`keep_empty_assistant = false`, no audio, no
//! `function_call`, rejecting synthetic empty-fallback messages) and fails
//! closed (`false`) on any malformed, dropped, or non-aligned input so callers
//! fall back to full conversion and emit byte-identical outputs and errors.

use std::sync::{Arc, Mutex};

use serde_json::Value as Json;

use crate::chat::{Message, RenderOptions};

use super::context::EncodedToolsKey;
use super::render_cache::{
    mix, msg_fingerprint, same_json_strict, str_fingerprint, tools_match, CachedMsg,
    RenderCacheEntry, RenderOutputCache, INLINE_CAND_CAP,
};

/// Finalized plain-encoded prompt tokens attached to a [`RenderCacheEntry`]
/// after a rank completes `PromptTokenCache` encoding for that exact render.
///
/// Keyed inside the entry by the originating `PromptTokenCache`'s monotonic
/// `cache_id` so two distinct caches or tokenizers sharing a compiled template
/// can never alias cached token ids.
#[derive(Clone)]
pub struct ExactPlainTokenized {
    pub ids: Arc<Vec<u32>>,
    pub max_id: u32,
}

/// Opaque handle to one cached [`super::JinjaChatTemplate`] render entry, used
/// by serving admission to attach finalized plain tokenization once per turn.
#[derive(Clone)]
pub struct JinjaRenderHandle(pub(super) Arc<RenderCacheEntry>);

impl JinjaRenderHandle {
    /// Number of messages stored in this cached render entry.
    #[must_use]
    pub fn msg_count(&self) -> usize {
        self.0.msgs.len()
    }

    /// Attach the finalized plain-encoded token ids and `max_id` produced by
    /// the cache identified by `cache_id`.
    pub fn attach_tokenized(&self, cache_id: u64, ids: Arc<Vec<u32>>, max_id: u32) {
        self.0.attach_tokenized(cache_id, ids, max_id);
    }

    /// Return previously attached tokenization for `cache_id`, if any.
    #[must_use]
    pub fn tokenized(&self, cache_id: u64) -> Option<ExactPlainTokenized> {
        self.0.tokenized(cache_id)
    }

    /// Construct a verified [`JinjaRawLookup`] directly from this handle when
    /// the caller has already proven (via raw HTTP byte `memcmp`) that the
    /// leading `self.msg_count()` raw JSON messages match this entry verbatim.
    ///
    /// Still verifies `tools` and `opts` parity before returning a hit and
    /// fails closed (`JinjaRawLookup::Miss`) on any mismatch.
    #[must_use]
    pub fn resolve_prematched(
        &self,
        has_suffix: bool,
        tools: Option<&[Json]>,
        opts: &RenderOptions,
        cache_id: u64,
    ) -> JinjaRawLookup {
        self.resolve_prematched_with_key(has_suffix, tools, None, opts, cache_id)
    }

    /// Variant of [`Self::resolve_prematched`] accepting a pre-encoded
    /// [`EncodedToolsKey`] derived from the exact `tools` slice (e.g. from a
    /// raw-byte-matched `CachedToolsSpec`). Proves tool equality in O(1) via
    /// `Arc::ptr_eq` (or a single SIMD `memcmp` on the first turn) instead of
    /// walking the full JSON tool schema AST, and carries the verified key into
    /// rendering so `ToolsValueCache` is skipped too.
    #[must_use]
    pub fn resolve_prematched_with_key(
        &self,
        has_suffix: bool,
        tools: Option<&[Json]>,
        tools_key: Option<&EncodedToolsKey>,
        opts: &RenderOptions,
        cache_id: u64,
    ) -> JinjaRawLookup {
        let entry = Arc::clone(&self.0);
        if entry.msgs.is_empty() {
            return JinjaRawLookup::Miss;
        }
        let verified_tools: Option<(u64, Arc<[u8]>)> = match (tools, tools_key) {
            (None, _) => {
                if entry.tools_encoded.is_some() {
                    return JinjaRawLookup::Miss;
                }
                None
            }
            (Some(_), Some(key)) => {
                let Some(cached_enc) = entry.tools_encoded.as_ref() else {
                    return JinjaRawLookup::Miss;
                };
                if !Arc::ptr_eq(cached_enc, &key.bytes)
                    && (entry.tools_hash != key.hash || cached_enc.as_ref() != key.bytes.as_ref())
                {
                    return JinjaRawLookup::Miss;
                }
                // Share `key.bytes` on the next stored entry so Turn N+1 onward
                // hits the single-instruction `Arc::ptr_eq` branch above.
                Some((key.hash, Arc::clone(&key.bytes)))
            }
            (Some(live), None) => {
                if !tools_match(Some(live), entry.tools_encoded.as_deref()) {
                    return JinjaRawLookup::Miss;
                }
                entry
                    .tools_encoded
                    .as_ref()
                    .map(|enc| (entry.tools_hash, Arc::clone(enc)))
            }
        };
        let opts_match = entry.opts.matches(opts);
        if !has_suffix {
            if !opts_match {
                return JinjaRawLookup::Miss;
            }
            if let Some(tok) = entry.tokenized(cache_id) {
                return JinjaRawLookup::ExactTokenized {
                    ids: tok.ids,
                    max_id: tok.max_id,
                    rendered_bytes: entry.rendered.len(),
                };
            }
            return JinjaRawLookup::ExactRendered {
                rendered: Arc::clone(&entry.rendered),
                handle: JinjaRenderHandle(entry),
            };
        }
        let parent_ids_hint = if opts_match {
            entry.tokenized(cache_id).map(|t| t.ids)
        } else {
            None
        };
        JinjaRawLookup::Prefix(JinjaRawPrefixHit {
            prefix_len: entry.msgs.len(),
            replace_parent: opts_match,
            parent_ids_hint,
            tools_verified: true,
            verified_tools,
            entry,
        })
    }
}

/// A verified raw-JSON prefix match against an immutable cached Jinja render.
pub struct JinjaRawPrefixHit {
    pub(super) entry: Arc<RenderCacheEntry>,
    pub(super) prefix_len: usize,
    pub(super) replace_parent: bool,
    pub(super) tools_verified: bool,
    pub(super) verified_tools: Option<(u64, Arc<[u8]>)>,
    parent_ids_hint: Option<Arc<Vec<u32>>>,
}

impl JinjaRawPrefixHit {
    /// Number of leading raw messages proven identical to the cached prefix.
    #[must_use]
    pub fn prefix_len(&self) -> usize {
        self.prefix_len
    }

    /// Resident parent token ids (from the same `cache_id`) to probe first in
    /// `PromptTokenCache`'s plain continuation lookup.
    #[must_use]
    pub fn parent_ids_hint(&self) -> Option<&Arc<Vec<u32>>> {
        self.parent_ids_hint.as_ref()
    }
}

/// Outcome of [`super::JinjaChatTemplate::lookup_raw`].
pub enum JinjaRawLookup {
    /// Exact match on raw messages, tools, and render options with finalized
    /// plain tokenization already attached for `cache_id`.
    ExactTokenized {
        ids: Arc<Vec<u32>>,
        max_id: u32,
        rendered_bytes: usize,
    },
    /// Exact match on raw messages, tools, and render options before plain
    /// tokenization has been attached for `cache_id`.
    ExactRendered {
        rendered: Arc<String>,
        handle: JinjaRenderHandle,
    },
    /// Verified prefix match covering `hit.prefix_len()` leading raw messages.
    Prefix(JinjaRawPrefixHit),
    /// No raw-JSON match; caller falls back to full message conversion.
    Miss,
}

/// Extract a borrowed effective `content` string for the O(1) tail prefilter
/// under `MessagePartLayout::Legacy`, returning `None` for multi-part arrays so
/// callers skip the prefilter and fall through to exact matching.
#[inline]
fn raw_tail_content_str_legacy(raw: &Json) -> Option<&str> {
    let obj = raw.as_object()?;
    let content = obj.get("content");
    match content {
        None
        | Some(Json::Null)
        | Some(Json::Bool(_))
        | Some(Json::Number(_))
        | Some(Json::Object(_)) => Some(""),
        Some(Json::String(s)) => Some(s.as_str()),
        Some(Json::Array(parts)) => match parts.as_slice() {
            [] => Some(""),
            [only] => Some(only.get("text").and_then(Json::as_str).unwrap_or("")),
            _ => None,
        },
    }
}

#[inline]
fn raw_tail_key_legacy(raw: &Json) -> Option<(usize, u64)> {
    raw_tail_content_str_legacy(raw).map(|text| (text.len(), str_fingerprint(text)))
}

#[inline]
fn raw_content_matches_legacy(raw_content: Option<&Json>, expected: &str) -> bool {
    match raw_content {
        None
        | Some(Json::Null)
        | Some(Json::Bool(_))
        | Some(Json::Number(_))
        | Some(Json::Object(_)) => expected.is_empty(),
        Some(Json::String(s)) => s.as_str() == expected,
        Some(Json::Array(parts)) => {
            let mut rem = expected;
            for part in parts {
                let piece = part.get("text").and_then(Json::as_str).unwrap_or("");
                let Some(after) = rem.strip_prefix(piece) else {
                    return false;
                };
                rem = after;
            }
            rem.is_empty()
        }
    }
}

fn raw_tool_calls_match(raw_tool_calls: Option<&Json>, cached: &CachedMsg) -> bool {
    match raw_tool_calls.filter(|value| !value.is_null()) {
        None => cached.message.tool_calls.is_empty(),
        Some(Json::Array(calls)) => {
            if calls.len() != cached.message.tool_calls.len() {
                return false;
            }
            for (idx, (raw_call, cached_call)) in
                calls.iter().zip(&cached.message.tool_calls).enumerate()
            {
                let Some(call_obj) = raw_call.as_object() else {
                    return false;
                };
                let mut kind: Option<&Json> = None;
                let mut function: Option<&Json> = None;
                let mut id: Option<&Json> = None;
                for (k, v) in call_obj {
                    match k.as_str() {
                        "type" => kind = Some(v),
                        "function" => function = Some(v),
                        "id" => id = Some(v),
                        _ => {}
                    }
                }
                match kind {
                    None | Some(Json::Null) => {}
                    Some(Json::String(kind)) if kind == "function" => {}
                    Some(_) => return false,
                }
                if id.and_then(Json::as_str) != cached_call.id.as_deref() {
                    return false;
                }
                let Some(fn_obj) = function.and_then(Json::as_object) else {
                    return false;
                };
                let mut name: Option<&str> = None;
                let mut arguments: Option<&Json> = None;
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
                    Some(Json::String(text)) => {
                        let stored = cached.raw_tool_args.get(idx).and_then(|opt| opt.as_deref());
                        if stored != Some(text.as_str()) {
                            return false;
                        }
                    }
                    Some(obj @ Json::Object(_)) => {
                        if !same_json_strict(obj, &cached_call.arguments) {
                            return false;
                        }
                    }
                    None => {
                        if !cached_call
                            .arguments
                            .as_object()
                            .is_some_and(serde_json::Map::is_empty)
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

/// Prove that raw JSON message `raw` converts under `MessagePartLayout::Legacy`
/// (`keep_empty_assistant = false`, no audio) to a kept message byte-identical
/// to `cached` with no validation errors. Fails closed (`false`) on any
/// discrepancy or malformed field.
pub(super) fn raw_matches_cached_legacy(raw: &Json, cached: &CachedMsg) -> bool {
    let Some(obj) = raw.as_object() else {
        return false;
    };
    let mut role_val: Option<&Json> = None;
    let mut content_val: Option<&Json> = None;
    let mut tool_call_id_val: Option<&Json> = None;
    let mut reasoning_content_val: Option<&Json> = None;
    let mut thinking_val: Option<&Json> = None;
    let mut reasoning_val: Option<&Json> = None;
    let mut tool_calls_val: Option<&Json> = None;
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
    let role = role_val.and_then(Json::as_str).unwrap_or("user");
    if role != cached.message.role {
        return false;
    }
    // Mirror `parse_request_messages_core` with `keep_empty_assistant = false`:
    // reject synthetic empty fallback messages so a dropped empty user or
    // assistant message can never alias one.
    let cached_kept = !cached.message.content.is_empty()
        || !cached.message.tool_calls.is_empty()
        || role == "tool"
        || cached.message.reasoning.is_some();
    if !cached_kept {
        return false;
    }
    if tool_call_id_val.and_then(Json::as_str) != cached.message.tool_call_id.as_deref() {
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
        Some(Json::String(text)) => {
            if cached.message.reasoning.as_deref() != Some(text.as_str()) {
                return false;
            }
        }
        Some(_) => return false,
    }
    if !raw_content_matches_legacy(content_val, &cached.message.content) {
        return false;
    }
    raw_tool_calls_match(tool_calls_val, cached)
}

fn collect_raw_prefix_candidates(
    guard: &RenderOutputCache,
    raw_messages: &[Json],
    n: usize,
    prefix_cands: &mut [Option<(u64, Arc<RenderCacheEntry>)>; INLINE_CAND_CAP],
    prefix_len: &mut usize,
    prefix_overflow: &mut Vec<(u64, Arc<RenderCacheEntry>)>,
) {
    for &m in guard.active_lens_desc() {
        if m >= n {
            continue;
        }
        let slots = match raw_tail_key_legacy(&raw_messages[m - 1]) {
            Some((tail_len, tail_fp)) => guard.slots_by_raw_tail(m, tail_len, tail_fp),
            None => guard.slots_by_len(m),
        };
        for &slot in slots {
            let (entry, stamp, _) = guard.slot_entry(slot);
            let cand = (stamp, Arc::clone(entry));
            if *prefix_len < INLINE_CAND_CAP {
                prefix_cands[*prefix_len] = Some(cand);
                *prefix_len += 1;
            } else {
                prefix_overflow.push(cand);
            }
        }
    }
}

/// Look up `raw_messages` directly against the template's render cache without
/// allocating `Message`s or running `serde_json::from_str` on historical tool
/// call arguments.
pub(super) fn lookup_raw(
    cache: &Mutex<RenderOutputCache>,
    raw_messages: &[Json],
    tools: Option<&[Json]>,
    opts: &RenderOptions,
    cache_id: u64,
) -> JinjaRawLookup {
    let n = raw_messages.len();
    if n == 0 {
        return JinjaRawLookup::Miss;
    }

    let mut exact_cands: [Option<(bool, u64, Arc<RenderCacheEntry>)>; INLINE_CAND_CAP] =
        [const { None }; INLINE_CAND_CAP];
    let mut exact_len = 0usize;
    let mut exact_overflow: Vec<(bool, u64, Arc<RenderCacheEntry>)> = Vec::new();
    let mut prefix_cands: [Option<(u64, Arc<RenderCacheEntry>)>; INLINE_CAND_CAP] =
        [const { None }; INLINE_CAND_CAP];
    let mut prefix_len = 0usize;
    let mut prefix_overflow: Vec<(u64, Arc<RenderCacheEntry>)> = Vec::new();

    // Compute the length-`n` tail fingerprint outside the cache mutex.
    let last_tail_key = raw_tail_key_legacy(&raw_messages[n - 1]);
    let mut collected_strict_prefixes = false;
    {
        let guard = cache.lock().unwrap_or_else(|e| e.into_inner());
        let same_len_slots = match last_tail_key {
            Some((tail_len, tail_fp)) => guard.slots_by_raw_tail(n, tail_len, tail_fp),
            None => guard.slots_by_len(n),
        };
        for &slot in same_len_slots {
            let (entry, stamp, is_hot_head) = guard.slot_entry(slot);
            if entry.opts.matches(opts) {
                let cand = (is_hot_head, stamp, Arc::clone(entry));
                if exact_len < INLINE_CAND_CAP {
                    exact_cands[exact_len] = Some(cand);
                    exact_len += 1;
                } else {
                    exact_overflow.push(cand);
                }
            } else {
                let cand = (stamp, Arc::clone(entry));
                if prefix_len < INLINE_CAND_CAP {
                    prefix_cands[prefix_len] = Some(cand);
                    prefix_len += 1;
                } else {
                    prefix_overflow.push(cand);
                }
            }
        }
        // When no exact candidate exists (the common Turn N -> Turn N+1 continuation
        // path), collect strict-prefix candidates in the same lock acquisition.
        if exact_len == 0 && exact_overflow.is_empty() {
            collect_raw_prefix_candidates(
                &guard,
                raw_messages,
                n,
                &mut prefix_cands,
                &mut prefix_len,
                &mut prefix_overflow,
            );
            collected_strict_prefixes = true;
        }
    }

    if exact_overflow.is_empty() {
        if exact_len > 1 {
            exact_cands[..exact_len].sort_by(|a, b| {
                let ga = a.as_ref().map_or(0, |c| c.1);
                let gb = b.as_ref().map_or(0, |c| c.1);
                gb.cmp(&ga)
            });
        }
    } else {
        exact_overflow.extend(
            exact_cands
                .iter_mut()
                .take(exact_len)
                .filter_map(Option::take),
        );
        exact_len = 0;
        exact_overflow.sort_by(|a, b| b.1.cmp(&a.1));
    }

    let mut msgs_exact_prefix: Option<Arc<RenderCacheEntry>> = None;
    let exact_iter = exact_cands
        .into_iter()
        .take(exact_len)
        .flatten()
        .chain(exact_overflow);
    for (is_hot_head, _, entry) in exact_iter {
        let msgs_equal = raw_messages
            .iter()
            .rev()
            .zip(entry.msgs.iter().rev())
            .all(|(r, c)| raw_matches_cached_legacy(r, c));
        if !msgs_equal {
            continue;
        }
        if tools_match(tools, entry.tools_encoded.as_deref()) {
            if !is_hot_head {
                let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
                guard.touch_entry(&entry);
            }
            if let Some(tok) = entry.tokenized(cache_id) {
                return JinjaRawLookup::ExactTokenized {
                    ids: tok.ids,
                    max_id: tok.max_id,
                    rendered_bytes: entry.rendered.len(),
                };
            }
            return JinjaRawLookup::ExactRendered {
                rendered: Arc::clone(&entry.rendered),
                handle: JinjaRenderHandle(entry),
            };
        }
        // Messages matched identically even though tools changed: reuse all
        // cached message `Value` nodes without re-parsing history.
        if msgs_exact_prefix.is_none() {
            msgs_exact_prefix = Some(entry);
        }
    }

    if let Some(entry) = msgs_exact_prefix {
        return JinjaRawLookup::Prefix(JinjaRawPrefixHit {
            prefix_len: entry.msgs.len(),
            replace_parent: false,
            tools_verified: false,
            verified_tools: None,
            parent_ids_hint: None,
            entry,
        });
    }

    if !collected_strict_prefixes {
        let guard = cache.lock().unwrap_or_else(|e| e.into_inner());
        collect_raw_prefix_candidates(
            &guard,
            raw_messages,
            n,
            &mut prefix_cands,
            &mut prefix_len,
            &mut prefix_overflow,
        );
    }

    // Check full-prefix candidates longest first (most recent wins ties).
    if prefix_overflow.is_empty() {
        if prefix_len > 1 {
            prefix_cands[..prefix_len].sort_by(|a, b| {
                let ka = a
                    .as_ref()
                    .map_or((0usize, 0u64), |(g, e)| (e.msgs.len(), *g));
                let kb = b
                    .as_ref()
                    .map_or((0usize, 0u64), |(g, e)| (e.msgs.len(), *g));
                kb.cmp(&ka)
            });
        }
        for (_, entry) in prefix_cands.into_iter().take(prefix_len).flatten() {
            let m = entry.msgs.len();
            let all_match = raw_messages[..m]
                .iter()
                .rev()
                .zip(entry.msgs.iter().rev())
                .all(|(r, c)| raw_matches_cached_legacy(r, c));
            if all_match {
                let opts_match = entry.opts.matches(opts);
                let replace_parent = m < n && opts_match;
                let parent_ids_hint = if m < n && opts_match {
                    entry.tokenized(cache_id).map(|t| t.ids)
                } else {
                    None
                };
                return JinjaRawLookup::Prefix(JinjaRawPrefixHit {
                    entry,
                    prefix_len: m,
                    replace_parent,
                    tools_verified: false,
                    verified_tools: None,
                    parent_ids_hint,
                });
            }
        }
    } else {
        let mut all_prefix: Vec<(u64, Arc<RenderCacheEntry>)> =
            Vec::with_capacity(prefix_len + prefix_overflow.len());
        all_prefix.extend(prefix_cands.into_iter().take(prefix_len).flatten());
        all_prefix.extend(prefix_overflow);
        all_prefix.sort_by(|a, b| (b.1.msgs.len(), b.0).cmp(&(a.1.msgs.len(), a.0)));
        for (_, entry) in all_prefix {
            let m = entry.msgs.len();
            let all_match = raw_messages[..m]
                .iter()
                .rev()
                .zip(entry.msgs.iter().rev())
                .all(|(r, c)| raw_matches_cached_legacy(r, c));
            if all_match {
                let opts_match = entry.opts.matches(opts);
                let replace_parent = m < n && opts_match;
                let parent_ids_hint = if m < n && opts_match {
                    entry.tokenized(cache_id).map(|t| t.ids)
                } else {
                    None
                };
                return JinjaRawLookup::Prefix(JinjaRawPrefixHit {
                    entry,
                    prefix_len: m,
                    replace_parent,
                    tools_verified: false,
                    verified_tools: None,
                    parent_ids_hint,
                });
            }
        }
    }

    JinjaRawLookup::Miss
}

/// Extend a cached entry's per-message fingerprint table with `suffix_messages`
/// and fold the combined conversation fingerprint identically to
/// `RenderOutputCache::lookup`.
pub(super) fn extend_fingerprints(
    prefix_fps: &[u64],
    suffix_messages: &[Message],
) -> (u64, Box<[u64]>) {
    let total = prefix_fps.len() + suffix_messages.len();
    let mut all_fps = Vec::with_capacity(total);
    all_fps.extend_from_slice(prefix_fps);
    for m in suffix_messages {
        all_fps.push(msg_fingerprint(m));
    }
    let mut msgs_fp = 0xcbf2_9ce4_8422_2325u64 ^ (total as u64);
    for &fp in &all_fps {
        msgs_fp = mix(msgs_fp, fp);
    }
    (msgs_fp, all_fps.into_boxed_slice())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat::{Message, RenderOptions, ToolCallMessage};
    use crate::chat_jinja::JinjaChatTemplate;
    use serde_json::json;

    const QWEN38_TEMPLATE: &str = include_str!("../../tests/chat_templates/qwen38.jinja");
    const GLM53_TEMPLATE: &str = include_str!("../../tests/chat_templates/glm53.jinja");

    fn sample_tools() -> Vec<Json> {
        vec![json!({
            "type": "function",
            "function": {
                "name": "edit_file",
                "description": "Edit a file block",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "line": {"type": "integer"}
                    },
                    "required": ["path"]
                }
            }
        })]
    }

    type RawArgsPerMsg = Vec<Vec<Option<Box<str>>>>;

    fn convert_legacy_raw(raw_msgs: &[Json]) -> (Vec<Message>, RawArgsPerMsg) {
        let mut msgs = Vec::new();
        let mut raw_args = Vec::new();
        for m in raw_msgs {
            let role = m.get("role").and_then(Json::as_str).unwrap_or("user");
            let content = match m.get("content") {
                Some(Json::String(s)) => s.clone(),
                Some(Json::Array(parts)) => parts
                    .iter()
                    .map(|p| p.get("text").and_then(Json::as_str).unwrap_or(""))
                    .collect::<Vec<_>>()
                    .join(""),
                _ => String::new(),
            };
            let reasoning = m
                .get("reasoning_content")
                .and_then(Json::as_str)
                .map(str::to_string);
            let tool_call_id = m
                .get("tool_call_id")
                .and_then(Json::as_str)
                .map(str::to_string);
            let mut tool_calls = Vec::new();
            let mut msg_raw = Vec::new();
            if let Some(calls) = m.get("tool_calls").and_then(Json::as_array) {
                for c in calls {
                    let f = c.get("function").unwrap();
                    let name = f.get("name").unwrap().as_str().unwrap().to_string();
                    let (arguments, raw_str) = match f.get("arguments") {
                        Some(Json::String(s)) => (
                            serde_json::from_str::<Json>(s).unwrap(),
                            Some(s.as_str().into()),
                        ),
                        Some(v @ Json::Object(_)) => (v.clone(), None),
                        _ => (json!({}), None),
                    };
                    tool_calls.push(ToolCallMessage {
                        id: c.get("id").and_then(Json::as_str).map(str::to_string),
                        name,
                        arguments,
                    });
                    msg_raw.push(raw_str);
                }
            }
            let keep = !content.is_empty()
                || !tool_calls.is_empty()
                || role == "tool"
                || reasoning.is_some();
            if keep {
                msgs.push(Message {
                    role: role.to_string(),
                    content,
                    reasoning,
                    tool_calls,
                    tool_call_id,
                });
                raw_args.push(msg_raw);
            }
        }
        (msgs, raw_args)
    }

    #[test]
    fn raw_cache_exact_tokenized_prefix_and_fail_closed_parity() {
        let tools = sample_tools();
        let opts = RenderOptions {
            add_generation_prompt: true,
            enable_thinking: Some(false),
            ..RenderOptions::default()
        };

        let turn1_raw = vec![
            json!({"role": "system", "content": "Be concise."}),
            json!({"role": "user", "content": [{"type": "text", "text": "Part 1 "}, {"type": "text", "text": "Part 2"}]}),
            json!({
                "role": "assistant",
                "content": "Checking file.",
                "reasoning_content": "Inspecting module.",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "edit_file",
                        "arguments": "{\"path\":\"a.rs\",\"line\":10}"
                    }
                }]
            }),
            json!({"role": "tool", "tool_call_id": "call_1", "content": "ok"}),
        ];
        let mut turn2_raw = turn1_raw.clone();
        turn2_raw.push(json!({
            "role": "assistant",
            "content": "Second edit.",
            "tool_calls": [{
                "id": "call_2",
                "type": "function",
                "function": {
                    "name": "edit_file",
                    "arguments": "{\"path\":\"b.rs\",\"line\":20}"
                }
            }]
        }));
        turn2_raw.push(json!({"role": "tool", "tool_call_id": "call_2", "content": "done"}));

        for (label, source) in [("qwen38", QWEN38_TEMPLATE), ("glm53", GLM53_TEMPLATE)] {
            let tpl = JinjaChatTemplate::compile(source).unwrap();
            let cache_a = 101u64;
            let cache_b = 202u64;

            // Cold miss
            assert!(matches!(
                tpl.lookup_raw(&turn1_raw, Some(&tools), &opts, cache_a),
                JinjaRawLookup::Miss
            ));

            // Full render + store with raw args
            let (msgs1, raw1) = convert_legacy_raw(&turn1_raw);
            let expected1 = tpl.render(&msgs1, Some(&tools), &opts).unwrap();
            let tpl = JinjaChatTemplate::compile(source).unwrap();
            let (rendered1, handle1) = tpl
                .render_with_raw_args(&msgs1, Some(raw1), Some(&tools), &opts)
                .unwrap();
            assert_eq!(rendered1, expected1, "{label}: cold render mismatch");
            let handle1 = handle1.expect("entry cached");

            // ExactRendered before tokenization attached
            match tpl.lookup_raw(&turn1_raw, Some(&tools), &opts, cache_a) {
                JinjaRawLookup::ExactRendered { rendered, .. } => {
                    assert_eq!(rendered.as_ref(), expected1.as_str());
                }
                _ => panic!("{label}: expected ExactRendered before attach"),
            }

            // Attach tokens for cache_a: cache_a hits ExactTokenized, cache_b stays ExactRendered.
            let ids1 = Arc::new(vec![10u32, 20, 30, 99]);
            handle1.attach_tokenized(cache_a, Arc::clone(&ids1), 99);
            match tpl.lookup_raw(&turn1_raw, Some(&tools), &opts, cache_a) {
                JinjaRawLookup::ExactTokenized {
                    ids,
                    max_id,
                    rendered_bytes,
                } => {
                    assert!(Arc::ptr_eq(&ids, &ids1));
                    assert_eq!(max_id, 99);
                    assert_eq!(rendered_bytes, expected1.len());
                }
                _ => panic!("{label}: expected ExactTokenized for cache_a"),
            }
            assert!(matches!(
                tpl.lookup_raw(&turn1_raw, Some(&tools), &opts, cache_b),
                JinjaRawLookup::ExactRendered { .. }
            ));

            // Turn 2 raw prefix hit with parent_ids_hint for cache_a
            let hit = match tpl.lookup_raw(&turn2_raw, Some(&tools), &opts, cache_a) {
                JinjaRawLookup::Prefix(hit) => hit,
                _ => panic!("{label}: expected raw Prefix hit on Turn 2"),
            };
            assert_eq!(hit.prefix_len(), turn1_raw.len());
            assert!(Arc::ptr_eq(hit.parent_ids_hint().unwrap(), &ids1));

            let (suffix_msgs, suffix_raw) = convert_legacy_raw(&turn2_raw[hit.prefix_len()..]);
            let (rendered2, handle2) = tpl
                .render_with_raw_prefix(&hit, &suffix_msgs, suffix_raw, Some(&tools), &opts)
                .unwrap();
            let (msgs2, _) = convert_legacy_raw(&turn2_raw);
            let fresh_tpl = JinjaChatTemplate::compile(source).unwrap();
            let expected2 = fresh_tpl.render(&msgs2, Some(&tools), &opts).unwrap();
            assert_eq!(
                rendered2, expected2,
                "{label}: Turn 2 prefix render mismatch"
            );
            let handle2 = handle2.expect("Turn 2 cached");
            let ids2 = Arc::new(vec![10u32, 20, 30, 99, 101, 102]);
            handle2.attach_tokenized(cache_a, Arc::clone(&ids2), 102);

            // ExactTokenized on Turn 2 repeat
            match tpl.lookup_raw(&turn2_raw, Some(&tools), &opts, cache_a) {
                JinjaRawLookup::ExactTokenized { ids, max_id, .. } => {
                    assert!(Arc::ptr_eq(&ids, &ids2));
                    assert_eq!(max_id, 102);
                }
                _ => panic!("{label}: expected ExactTokenized on Turn 2 repeat"),
            }

            // Changed tools -> Prefix reusing all 6 messages (not ExactTokenized!)
            let alt_tools = vec![json!({
                "type": "function",
                "function": {"name": "other_tool", "parameters": {"type": "object"}}
            })];
            match tpl.lookup_raw(&turn2_raw, Some(&alt_tools), &opts, cache_a) {
                JinjaRawLookup::Prefix(h) => {
                    assert_eq!(h.prefix_len(), turn2_raw.len());
                    assert!(h.parent_ids_hint().is_none());
                }
                _ => panic!("{label}: changed tools must not hit Exact"),
            }

            // Changed RenderOptions -> Prefix (not Exact)
            let alt_opts = RenderOptions {
                enable_thinking: Some(true),
                ..opts.clone()
            };
            assert!(matches!(
                tpl.lookup_raw(&turn2_raw, Some(&tools), &alt_opts, cache_a),
                JinjaRawLookup::Prefix(_)
            ));

            // Fail-closed cases: reformatted raw JSON args, function_call, bad reasoning_content
            let mut reformatted = turn2_raw.clone();
            reformatted[2]["tool_calls"][0]["function"]["arguments"] =
                json!("{ \"path\": \"a.rs\", \"line\": 10 }");
            assert!(matches!(
                tpl.lookup_raw(&reformatted, Some(&tools), &opts, cache_a),
                JinjaRawLookup::Miss
            ));

            let mut with_fn_call = turn2_raw.clone();
            with_fn_call[1]["function_call"] = json!({"name": "legacy"});
            assert!(matches!(
                tpl.lookup_raw(&with_fn_call, Some(&tools), &opts, cache_a),
                JinjaRawLookup::Miss
            ));

            let mut bad_reasoning = turn2_raw.clone();
            bad_reasoning[2]["reasoning_content"] = json!(123);
            assert!(matches!(
                tpl.lookup_raw(&bad_reasoning, Some(&tools), &opts, cache_a),
                JinjaRawLookup::Miss
            ));

            // Assistant reasoning aliases (`thinking`, `reasoning`) match cached
            // `reasoning_content` and fail closed when malformed.
            let mut alias_thinking = turn2_raw.clone();
            let saved_reasoning = alias_thinking[2]
                .as_object_mut()
                .unwrap()
                .remove("reasoning_content")
                .unwrap();
            alias_thinking[2]["thinking"] = saved_reasoning.clone();
            assert!(matches!(
                tpl.lookup_raw(&alias_thinking, Some(&tools), &opts, cache_a),
                JinjaRawLookup::ExactTokenized { .. } | JinjaRawLookup::ExactRendered { .. }
            ));

            let mut alias_reasoning = turn2_raw.clone();
            alias_reasoning[2]
                .as_object_mut()
                .unwrap()
                .remove("reasoning_content");
            alias_reasoning[2]["reasoning_content"] = json!(null);
            alias_reasoning[2]["reasoning"] = saved_reasoning;
            assert!(matches!(
                tpl.lookup_raw(&alias_reasoning, Some(&tools), &opts, cache_a),
                JinjaRawLookup::ExactTokenized { .. } | JinjaRawLookup::ExactRendered { .. }
            ));

            let mut bad_alias = turn2_raw.clone();
            bad_alias[2]
                .as_object_mut()
                .unwrap()
                .remove("reasoning_content");
            bad_alias[2]["thinking"] = json!(false);
            assert!(matches!(
                tpl.lookup_raw(&bad_alias, Some(&tools), &opts, cache_a),
                JinjaRawLookup::Miss
            ));

            // Empty dropped user/assistant message can never alias synthetic fallback
            let empty_tpl = JinjaChatTemplate::compile(source).unwrap();
            let fallback_msgs = vec![Message::user("")];
            let _ = empty_tpl.render_with_raw_args(&fallback_msgs, Some(vec![vec![]]), None, &opts);
            assert!(matches!(
                empty_tpl.lookup_raw(
                    &[json!({"role": "user", "content": ""})],
                    None,
                    &opts,
                    cache_a
                ),
                JinjaRawLookup::Miss
            ));
            assert!(matches!(
                empty_tpl.lookup_raw(
                    &[json!({"role": "assistant", "content": ""})],
                    None,
                    &opts,
                    cache_a
                ),
                JinjaRawLookup::Miss
            ));
        }
    }

    #[test]
    fn resolve_prematched_with_key_and_proven_prefix_parity() {
        let tools = sample_tools();
        let tools_key = EncodedToolsKey::encode(&tools).expect("tools key fits caps");
        let alt_tools = vec![json!({
            "type": "function",
            "function": {
                "name": "edit_file",
                "description": "Edit a file block",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "line": {"type": "string"}
                    },
                    "required": ["path"]
                }
            }
        })];
        let alt_key = EncodedToolsKey::encode(&alt_tools).expect("alt key fits caps");
        let opts = RenderOptions {
            add_generation_prompt: true,
            enable_thinking: Some(false),
            ..RenderOptions::default()
        };
        let cache_id = 77u64;

        for (label, source) in [("qwen38", QWEN38_TEMPLATE), ("glm53", GLM53_TEMPLATE)] {
            let tpl = JinjaChatTemplate::compile(source).unwrap();
            let oracle = JinjaChatTemplate::compile(source).unwrap();

            let turn1_raw = vec![
                json!({"role": "system", "content": "You are a coding assistant."}),
                json!({"role": "user", "content": "Inspect lib.rs."}),
            ];
            let (msgs1, raw1) = convert_legacy_raw(&turn1_raw);
            let out1 = tpl
                .render_with_raw_args_shared(&msgs1, Some(raw1), Some(&tools), &opts)
                .unwrap();
            assert_eq!(
                out1.rendered.as_str(),
                oracle.render(&msgs1, Some(&tools), &opts).unwrap(),
                "{label} turn 1"
            );
            assert!(out1.proven_prefix.is_none());
            let h1 = out1.handle.expect("turn 1 cached");

            // ExactRendered with matching EncodedToolsKey shares the exact Arc<String>.
            match h1.resolve_prematched_with_key(
                false,
                Some(&tools),
                Some(&tools_key),
                &opts,
                cache_id,
            ) {
                JinjaRawLookup::ExactRendered { rendered, .. } => {
                    assert!(Arc::ptr_eq(&rendered, &out1.rendered));
                }
                _ => panic!("{label}: expected ExactRendered with matching key"),
            }

            // Fail-closed: mismatched key, missing tools, extra tools, or changed opts -> Miss.
            assert!(matches!(
                h1.resolve_prematched_with_key(
                    false,
                    Some(&alt_tools),
                    Some(&alt_key),
                    &opts,
                    cache_id
                ),
                JinjaRawLookup::Miss
            ));
            assert!(matches!(
                h1.resolve_prematched_with_key(
                    true,
                    Some(&alt_tools),
                    Some(&alt_key),
                    &opts,
                    cache_id
                ),
                JinjaRawLookup::Miss
            ));
            assert!(matches!(
                h1.resolve_prematched_with_key(true, None, None, &opts, cache_id),
                JinjaRawLookup::Miss
            ));
            let alt_opts = RenderOptions {
                enable_thinking: Some(true),
                ..opts.clone()
            };
            assert!(matches!(
                h1.resolve_prematched_with_key(
                    false,
                    Some(&tools),
                    Some(&tools_key),
                    &alt_opts,
                    cache_id
                ),
                JinjaRawLookup::Miss
            ));

            // Turn 2: SIMD memcmp matches `tools_key` and promotes `key.bytes` onto Turn 2's entry.
            let mut turn2_raw = turn1_raw.clone();
            turn2_raw.push(json!({
                "role": "assistant",
                "content": "Reading lib.rs",
                "tool_calls": [{
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "edit_file", "arguments": "{\"path\":\"lib.rs\",\"line\":4}"}
                }]
            }));
            turn2_raw.push(json!({"role": "tool", "tool_call_id": "c1", "content": "ok"}));
            let hit2 = match h1.resolve_prematched_with_key(
                true,
                Some(&tools),
                Some(&tools_key),
                &opts,
                cache_id,
            ) {
                JinjaRawLookup::Prefix(hit) => hit,
                _ => panic!("{label}: expected Prefix hit on turn 2"),
            };
            assert!(hit2.tools_verified);
            let (s2_msgs, s2_raw) = convert_legacy_raw(&turn2_raw[hit2.prefix_len()..]);
            let out2 = tpl
                .render_with_raw_prefix_shared(&hit2, &s2_msgs, s2_raw, Some(&tools), &opts)
                .unwrap();
            let (full2, _) = convert_legacy_raw(&turn2_raw);
            assert_eq!(
                out2.rendered.as_str(),
                oracle.render(&full2, Some(&tools), &opts).unwrap(),
                "{label} turn 2"
            );
            let (parent_arc, proven_bytes) = out2
                .proven_prefix
                .as_ref()
                .expect("incremental resume produces proven_prefix");
            assert!(Arc::ptr_eq(parent_arc, &out1.rendered));
            assert!(*proven_bytes > 0);
            assert_eq!(
                &out2.rendered.as_bytes()[..*proven_bytes],
                &out1.rendered.as_bytes()[..*proven_bytes]
            );
            let h2 = out2.handle.expect("turn 2 cached");
            // Turn 2 stored entry now shares `tools_key.bytes` pointer for O(1) Turn 3 `Arc::ptr_eq`.
            assert!(Arc::ptr_eq(
                h2.0.tools_encoded.as_ref().unwrap(),
                &tools_key.bytes
            ));

            // Turn 3: hits O(1) `Arc::ptr_eq` path and produces exact output.
            let mut turn3_raw = turn2_raw.clone();
            turn3_raw.push(json!({"role": "assistant", "content": "Done."}));
            turn3_raw.push(json!({"role": "user", "content": "Run tests."}));
            let hit3 = match h2.resolve_prematched_with_key(
                true,
                Some(&tools),
                Some(&tools_key),
                &opts,
                cache_id,
            ) {
                JinjaRawLookup::Prefix(hit) => hit,
                _ => panic!("{label}: expected Prefix hit on turn 3"),
            };
            let (s3_msgs, s3_raw) = convert_legacy_raw(&turn3_raw[hit3.prefix_len()..]);
            let out3 = tpl
                .render_with_raw_prefix_shared(&hit3, &s3_msgs, s3_raw, Some(&tools), &opts)
                .unwrap();
            let (full3, _) = convert_legacy_raw(&turn3_raw);
            assert_eq!(
                out3.rendered.as_str(),
                oracle.render(&full3, Some(&tools), &opts).unwrap(),
                "{label} turn 3"
            );
            let (parent3, proven3) = out3.proven_prefix.as_ref().expect("turn 3 proven_prefix");
            assert!(Arc::ptr_eq(parent3, &out2.rendered));
            assert_eq!(
                &out3.rendered.as_bytes()[..*proven3],
                &out2.rendered.as_bytes()[..*proven3]
            );
        }
    }

    #[test]
    fn c64_round_robin_long_context_and_candidate_overflow_stay_resident_and_exact() {
        let tools = sample_tools();
        let opts = RenderOptions {
            add_generation_prompt: true,
            enable_thinking: Some(false),
            ..RenderOptions::default()
        };
        let cache_id = 91u64;

        // 1. C64 round-robin multi-agent turns stay 100% resident on Qwen 3.8 & GLM 5.3.
        for (label, source) in [("qwen38", QWEN38_TEMPLATE), ("glm53", GLM53_TEMPLATE)] {
            let tpl = JinjaChatTemplate::compile(source).unwrap();
            let oracle = JinjaChatTemplate::compile(source).unwrap();
            let mut sessions: Vec<Vec<Json>> = (0..64)
                .map(|sid| {
                    vec![
                        json!({"role": "system", "content": "You are a coding agent."}),
                        json!({"role": "user", "content": format!("Agent {sid:02}: inspect mod_{sid}.rs")}),
                    ]
                })
                .collect();

            for turn in 0..3usize {
                for (sid, raw_msgs) in sessions.iter_mut().enumerate() {
                    if turn > 0 {
                        raw_msgs.push(json!({
                            "role": "assistant",
                            "content": format!("Step {turn} for agent {sid}.")
                        }));
                        raw_msgs.push(json!({
                            "role": "user",
                            "content": format!("Continue step {turn} for agent {sid}.")
                        }));
                    }
                    let out = match tpl.lookup_raw(raw_msgs, Some(&tools), &opts, cache_id) {
                        JinjaRawLookup::Prefix(hit) => {
                            let (sm, sr) = convert_legacy_raw(&raw_msgs[hit.prefix_len()..]);
                            tpl.render_with_raw_prefix_shared(&hit, &sm, sr, Some(&tools), &opts)
                                .unwrap()
                        }
                        JinjaRawLookup::Miss => {
                            assert_eq!(
                                turn, 0,
                                "{label} agent {sid} turn {turn} unexpectedly missed"
                            );
                            let (m, r) = convert_legacy_raw(raw_msgs);
                            tpl.render_with_raw_args_shared(&m, Some(r), Some(&tools), &opts)
                                .unwrap()
                        }
                        _ => panic!("{label}: unexpected exact hit on growing turn"),
                    };
                    if sid % 16 == 0 {
                        let (full, _) = convert_legacy_raw(raw_msgs);
                        assert_eq!(
                            out.rendered.as_str(),
                            oracle.render(&full, Some(&tools), &opts).unwrap(),
                            "{label} agent {sid} turn {turn}"
                        );
                    }
                }
            }
            assert!(
                tpl.incremental.as_ref().unwrap().resume_hits() >= 128,
                "{label}: expected all 128 C64 continuations to resume incrementally"
            );
        }

        // 2. Long-context session past the old 1 MiB entry charge cap (~400 KB raw -> ~1.2 MiB charge)
        //    stays cached and resumes incrementally.
        let long_tpl = JinjaChatTemplate::compile(QWEN38_TEMPLATE).unwrap();
        let long_oracle = JinjaChatTemplate::compile(QWEN38_TEMPLATE).unwrap();
        let big_body = "fn alpha(x: usize) -> usize { x.wrapping_add(1) }\n".repeat(8_400);
        assert!(big_body.len() > 400_000);
        let mut long_raw = vec![
            json!({"role": "system", "content": "Long-context reviewer."}),
            json!({"role": "user", "content": big_body}),
        ];
        let (m0, r0) = convert_legacy_raw(&long_raw);
        let out0 = long_tpl
            .render_with_raw_args_shared(&m0, Some(r0), Some(&tools), &opts)
            .unwrap();
        assert!(
            out0.handle.is_some(),
            "long-context > 1 MiB charge entry must remain cached under 8 MiB entry cap"
        );
        long_raw.push(json!({"role": "assistant", "content": "Reviewed."}));
        long_raw.push(json!({"role": "user", "content": "Summarize line 1."}));
        let hit = match long_tpl.lookup_raw(&long_raw, Some(&tools), &opts, cache_id) {
            JinjaRawLookup::Prefix(hit) => hit,
            _ => panic!("expected Prefix hit on > 1 MiB charge long-context turn 2"),
        };
        let (sm, sr) = convert_legacy_raw(&long_raw[hit.prefix_len()..]);
        let out1 = long_tpl
            .render_with_raw_prefix_shared(&hit, &sm, sr, Some(&tools), &opts)
            .unwrap();
        let (full1, _) = convert_legacy_raw(&long_raw);
        assert_eq!(
            out1.rendered.as_str(),
            long_oracle.render(&full1, Some(&tools), &opts).unwrap()
        );
        assert!(out1.proven_prefix.is_some());
        assert_eq!(long_tpl.incremental.as_ref().unwrap().resume_hits(), 1);

        // 3. Candidate overflow (> INLINE_CAND_CAP = 8 entries sharing identical tail content).
        let ov_tpl = JinjaChatTemplate::compile(QWEN38_TEMPLATE).unwrap();
        let mut colliding: Vec<Vec<Json>> = (0..12)
            .map(|sid| {
                vec![
                    json!({"role": "system", "content": format!("Unique system #{sid}")}),
                    json!({"role": "user", "content": "Identical shared tail prompt"}),
                ]
            })
            .collect();
        for raw_msgs in &colliding {
            let (m, r) = convert_legacy_raw(raw_msgs);
            let _ = ov_tpl
                .render_with_raw_args_shared(&m, Some(r), None, &opts)
                .unwrap();
        }
        // Every one of the 12 colliding sessions must still hit both ExactRendered and Prefix.
        for (sid, raw_msgs) in colliding.iter_mut().enumerate() {
            assert!(
                matches!(
                    ov_tpl.lookup_raw(raw_msgs, None, &opts, cache_id),
                    JinjaRawLookup::ExactRendered { .. }
                ),
                "colliding session {sid} missed ExactRendered overflow"
            );
            raw_msgs.push(json!({"role": "assistant", "content": "ok"}));
            raw_msgs.push(json!({"role": "user", "content": format!("next {sid}")}));
            assert!(
                matches!(
                    ov_tpl.lookup_raw(raw_msgs, None, &opts, cache_id),
                    JinjaRawLookup::Prefix(_)
                ),
                "colliding session {sid} missed Prefix overflow"
            );
        }
    }
}
