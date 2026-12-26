//! Zero-DOM raw-byte prefix and tool-menu cache for `POST /v1/chat/completions`.
//!
//! Multi-turn coding-agent sessions re-send the entire conversation history
//! (`messages`: 50–500 KiB) and tool menu (`tools`: 15–30 KiB) on every turn.
//! Even with render-cache and BPE prefix reuse, `serde_json::from_slice` still
//! parses, allocates, validates, and drops every historical message DOM node on
//! every turn before any cache can run.
//!
//! This module caches the exact raw JSON byte spans of previously admitted,
//! text-only, 1:1 aligned native conversations (`RawMessagesEntry`) and
//! validated native tool arrays (`RawToolsEntry`). On subsequent turns:
//!
//! 1. A strict RFC 8259 top-level object scanner locates `"messages"` and
//!    `"tools"` without building a DOM.
//! 2. Matching `"messages"` against a cached `raw_inner` prefix via lock-free
//!    `memcmp` (guarded by O(1) head/tail fingerprints and delimiter checks)
//!    isolates only the newly appended suffix messages (~1–2 messages) for
//!    `serde_json::from_slice`, splices `"messages":[]` into a tiny ~200 B
//!    request shell, and passes the verified render handle and prefix
//!    `tool_call_id` set straight into `chat_input_with_raw`.
//! 3. Matching `"tools"` via lock-free `memcmp` reuses the pre-validated
//!    [`crate::grammar_serve::CachedToolsSpec`] directly (and optionally elides
//!    `"tools"` from the shell when callers do not need the raw array retained
//!    in `SharedBatchPrep.req`).
//!
//! Every malformed, duplicate-key, escaped-top-level-key, trailing-comma,
//! media-bearing, non-native, or unaligned case fails closed (`RawAdmit::Fallback`)
//! so the normal `serde_json::from_slice` + `chat_input` path runs and emits
//! byte-identical outputs, token ids, and error messages.

mod prefix_index;
mod protocols;
#[cfg(test)]
mod protocols_tests;
use prefix_index::{
    anchor_fp64, bump_shared_system_hit, dup_bucket_key, evict_shared_system_victim, tail8_of,
    IndexedPrefixLru, MsgMeta, RawBytePrefix, SharedSystemCounters, TopCandidates, SHORT_ANCHOR,
};
pub(crate) use protocols::{
    admit_messages_raw_bytes, admit_responses_raw_bytes, record_messages_raw_body_from_full,
    record_responses_raw_body_from_full, RawMessagesAdmit, RawResponsesAdmit,
};

use std::collections::HashSet;
use std::ops::Range;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, RwLock, Weak};

use serde_json::Value;

use super::dp_ep_prep::ChatInputContext;
use super::{chat_input_with_raw, parse_batch_json, requests_stream_resume, ChatInput};
use crate::grammar_serve::{collect_tool_call_ids, CachedToolsDraft, CachedToolsSpec};

/// Maximum cached conversation prefixes (covers C1024/C2048 concurrent
/// batching with headroom across up to 2,624 replicated traces without
/// cross-session eviction).
const MAX_MESSAGES_ENTRIES: usize = 4096;
/// Total byte budget across cached raw `messages` slices (1 GiB covers
/// C1024/C2048 multi-turn coding-agent sessions without cross-session byte
/// thrashing).
const MAX_MESSAGES_TOTAL_BYTES: usize = 1024 * 1024 * 1024;
/// Maximum byte length of a single cached `messages` raw slice.
const MAX_MESSAGES_ENTRY_BYTES: usize = 4 * 1024 * 1024;

/// Maximum cached raw `tools` arrays.
const MAX_TOOLS_ENTRIES: usize = 64;
/// Total byte budget across cached raw `tools` slices.
const MAX_TOOLS_TOTAL_BYTES: usize = 8 * 1024 * 1024;
/// Maximum byte length of a single cached `tools` raw slice.
const MAX_TOOLS_ENTRY_BYTES: usize = 512 * 1024;

/// Maximum cached compacted `(controls_shell, tools_id) -> Arc<Value>` entries
/// shared across multi-turn batch/DP-EP admissions.
const MAX_CONTROLS_SHELL_ENTRIES: usize = 64;
/// Total byte budget across cached compacted control shells (including their
/// retained `"tools"` DOM trees).
const MAX_CONTROLS_SHELL_TOTAL_BYTES: usize = 8 * 1024 * 1024;
/// Maximum spliced controls-shell key length (body with `"messages"` and
/// `"tools"` replaced by `[]`).
const MAX_CONTROLS_SHELL_KEY_BYTES: usize = 4096;
/// Maximum chunk chain length in [`RawBytePrefix`] before flattening once.
const MAX_PREFIX_CHUNKS: usize = 32;
/// Maximum shared leading-system raw prefixes retained side-by-side.
const MAX_SHARED_SYSTEM_ENTRIES: usize = 8;
/// Worst-case bounded host heap of the process-wide raw HTTP prefix cache:
/// three 1 GiB raw-prefix LRUs (`messages`, `responses_inputs`,
/// `messages_api`) plus a 1 GiB allowance for the bounded tools, controls and
/// protocol-shell side tables and shared-system prefixes. Charged once per
/// world by the auto Host-NUMA VMM sizer headroom.
pub(crate) const HOST_CACHE_CEILING_BYTES: usize =
    3 * MAX_MESSAGES_TOTAL_BYTES + 1024 * 1024 * 1024;

const POP_CHAT: u8 = 1 << 0;
const POP_RESPONSES: u8 = 1 << 1;
const POP_MESSAGES_API: u8 = 1 << 2;

/// Maximum JSON nesting depth scanned by the fast top-level value skipper
/// before failing closed to `serde_json`.
const MAX_SCAN_DEPTH: usize = 128;

/// Verified render-cache handle paired with a cached raw `messages` prefix.
#[derive(Clone)]
pub(crate) enum RawRenderHandle {
    Jinja(ember_core::chat_jinja::JinjaRenderHandle),
    Dsml {
        /// Non-owning pointer into `PromptTokenCache`'s `RenderEntry::prefix`.
        /// Drops to `strong_count() == 0` the instant `PromptTokenCache` evicts
        /// or resets the entry so dead handles are never selected or pinned.
        prefix: Weak<crate::prompt_token_cache::SharedRenderedPrefix>,
        msg_len: usize,
        normalise_replies: bool,
    },
}

/// Minimum LRU position in small side tables (`controls_shells`,
/// `protocol_shells`, `tools`, `responses_tools`) before a read-hit escalates
/// to an exclusive write lock to promote the entry to head when the table is
/// under half capacity. Prevents 8+ concurrent readers running 2–4 distinct
/// request shells or tool menus from ping-ponging `RwLock::write`.
const SIDE_TABLE_PROMOTE_MIN_POS: usize = 4;

impl RawRenderHandle {
    #[inline]
    fn is_live(&self) -> bool {
        match self {
            Self::Jinja(_) => true,
            Self::Dsml { prefix, .. } => prefix.strong_count() > 0,
        }
    }

    /// True when this handle can asynchronously become dead (DSML `Weak`
    /// render prefix). Jinja handles never expire, so full-cache inserts on
    /// Jinja tables skip dead-handle sweeps in O(1).
    #[inline]
    fn can_expire(&self) -> bool {
        matches!(self, Self::Dsml { .. })
    }

    #[inline]
    fn same_dsml(&self, other: &Self) -> bool {
        match (self, other) {
            (
                Self::Dsml {
                    prefix: a,
                    msg_len: la,
                    normalise_replies: na,
                },
                Self::Dsml {
                    prefix: b,
                    msg_len: lb,
                    normalise_replies: nb,
                },
            ) => la == lb && na == nb && Weak::ptr_eq(a, b),
            _ => false,
        }
    }
}

/// Prematched `messages` prefix plus only the parsed suffix messages.
pub(crate) struct PrematchedMessages {
    pub(crate) prefix_len: usize,
    pub(crate) suffix: Vec<Value>,
    pub(crate) seen_tool_call_ids: Arc<HashSet<Box<str>>>,
    pub(crate) render: RawRenderHandle,
}

/// Prematched raw-byte metadata supplied to `chat_input_with_raw`.
pub(crate) struct PrematchedChatRaw {
    pub(crate) messages: Option<PrematchedMessages>,
    pub(crate) tools: Option<Arc<CachedToolsSpec>>,
    pub(crate) tools_elided: bool,
}

/// Render and tool-menu metadata returned by `chat_input_with_raw` so callers
/// can populate or extend [`RawChatPrefixCache`] after admission succeeds.
pub(crate) struct RawRecordHint {
    pub(crate) render: Option<RawRenderHandle>,
    pub(crate) system_render: Option<RawRenderHandle>,
    pub(crate) tools_draft: Option<CachedToolsDraft>,
    pub(crate) new_tool_call_ids: Vec<Box<str>>,
    pub(crate) msg_count: usize,
    pub(crate) prompt_cache_id: u64,
}

/// Outcome of `chat_input_with_raw` when invoked with optional prematched raw
/// prefix/tools metadata.
pub(crate) enum ChatInputRawOutcome {
    Admitted(ChatInput, Option<RawRecordHint>),
    /// A fail-closed condition requires full JSON parsing and normal `chat_input`.
    Fallback,
}

/// Resolved prompt before image/audio expansion and token encoding inside
/// `chat_input_with_raw`.
pub(super) enum PromptResolved {
    Exact(crate::prompt_token_cache::ExactTokenized),
    ExactPlain {
        ids: Arc<Vec<u32>>,
        max_id: Option<u32>,
    },
    RenderedShared(
        crate::prompt_token_cache::SharedRenderedPrompt,
        Option<Arc<crate::prompt_token_cache::SharedRenderedPrefix>>,
        Option<crate::prompt_token_cache::ContinuationHint>,
    ),
    Rendered(ember_core::dsml::RenderedPrompt),
}

/// Resolve a native Jinja prompt from either a raw-byte-prematched handle or
/// raw JSON messages on `req`.
#[allow(clippy::too_many_arguments)]
pub(super) fn try_resolve_jinja_raw_for_chat<C: ChatInputContext>(
    serving: &C,
    tokenizer: &ember_core::Tokenizer,
    jinja: &ember_core::chat_jinja::JinjaChatTemplate,
    cache_id: u64,
    req: &Value,
    pm_msgs: Option<&PrematchedMessages>,
    allow_parallel_raw: bool,
    jinja_tools: Option<&[Value]>,
    jinja_tools_key: Option<&ember_core::chat_jinja::EncodedToolsKey>,
    opts: &ember_core::RenderOptions,
    record_raw_hint: bool,
) -> anyhow::Result<Option<(PromptResolved, Option<RawRenderHandle>, usize)>> {
    if let Some(pm) = pm_msgs {
        if let RawRenderHandle::Jinja(handle) = &pm.render {
            let lookup = handle.resolve_prematched_with_key(
                !pm.suffix.is_empty(),
                jinja_tools,
                jinja_tools_key,
                opts,
                cache_id,
            );
            if let super::JinjaRawOutcome::Resolved {
                ids,
                max_id,
                handle: new_h,
            } = super::resolve_jinja_raw_lookup(
                jinja,
                serving.prompt_tokens(),
                tokenizer,
                lookup,
                &pm.suffix,
                jinja_tools,
                opts,
                cache_id,
            )? {
                let (hint, count) = if record_raw_hint {
                    (
                        new_h.map(RawRenderHandle::Jinja),
                        pm.prefix_len + pm.suffix.len(),
                    )
                } else {
                    (None, 0)
                };
                return Ok(Some((
                    PromptResolved::ExactPlain { ids, max_id },
                    hint,
                    count,
                )));
            }
        }
        return Ok(None);
    }
    if allow_parallel_raw {
        if let Some(raw_list) = req
            .get("messages")
            .and_then(Value::as_array)
            .filter(|list| !list.is_empty())
        {
            if let super::JinjaRawOutcome::Resolved {
                ids,
                max_id,
                handle: new_h,
            } = super::try_resolve_jinja_raw(
                jinja,
                serving.prompt_tokens(),
                tokenizer,
                raw_list,
                jinja_tools,
                opts,
                cache_id,
            )? {
                let (hint, count) = if record_raw_hint {
                    (new_h.map(RawRenderHandle::Jinja), raw_list.len())
                } else {
                    (None, 0)
                };
                return Ok(Some((
                    PromptResolved::ExactPlain { ids, max_id },
                    hint,
                    count,
                )));
            }
        }
    }
    Ok(None)
}

/// Resolved DSML prompt plus raw-body recording handles produced by
/// [`try_resolve_dsml_raw_for_chat`].
pub(super) struct DsmlRawResolved {
    pub(super) resolved: PromptResolved,
    pub(super) shared_first_turn: bool,
    pub(super) first_turn_no_assistant: bool,
    pub(super) render_hint: Option<RawRenderHandle>,
    pub(super) system_render_hint: Option<RawRenderHandle>,
    pub(super) msg_count: usize,
    pub(super) tools_arc: Option<Arc<[Value]>>,
}

/// Resolve a native DSML prompt from either a raw-byte-prematched
/// `RenderedPrefix` or raw JSON messages on `req`.
#[allow(clippy::too_many_arguments)]
pub(super) fn try_resolve_dsml_raw_for_chat<C: ChatInputContext>(
    serving: &C,
    req: &Value,
    pm_msgs: Option<&PrematchedMessages>,
    render_cache: bool,
    allow_parallel_raw: bool,
    normalise_replies: bool,
    key: &crate::prompt_token_cache::RenderKey<'_>,
    native_tools: Option<&[Value]>,
    opts: &ember_core::RenderOptions,
    record_raw_hint: bool,
) -> anyhow::Result<Option<DsmlRawResolved>> {
    if !render_cache {
        return Ok(None);
    }
    let raw_lookup_and_slice = if let Some(pm) = pm_msgs {
        match &pm.render {
            RawRenderHandle::Dsml {
                prefix,
                msg_len,
                normalise_replies: rec_norm,
            } if *rec_norm == normalise_replies && *msg_len == pm.prefix_len => {
                prefix.upgrade().map(|prefix_arc| {
                    (
                        serving
                            .prompt_tokens()
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .render_lookup_prematched(
                                &prefix_arc,
                                pm.prefix_len,
                                &pm.suffix,
                                key,
                                opts.add_generation_prompt,
                            ),
                        pm.suffix.as_slice(),
                    )
                })
            }
            _ => None,
        }
    } else if allow_parallel_raw
        && !super::has_official_response_instruction(req)
        && super::request_level_image_count(req) == 0
    {
        req.get("messages")
            .and_then(Value::as_array)
            .filter(|list| !list.is_empty())
            .map(|raw_list| {
                let lookup = serving
                    .prompt_tokens()
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .render_lookup_raw(
                        raw_list,
                        key,
                        opts.add_generation_prompt,
                        normalise_replies,
                    );
                (lookup, raw_list.as_slice())
            })
    } else {
        None
    };

    let Some((raw_lookup, raw_slice)) = raw_lookup_and_slice else {
        return Ok(None);
    };
    match raw_lookup {
        crate::prompt_token_cache::RawRenderLookup::ExactTokenized {
            tokenized,
            shared_first_turn,
            first_turn_no_assistant,
        } => Ok(Some(DsmlRawResolved {
            resolved: PromptResolved::Exact(tokenized),
            shared_first_turn,
            first_turn_no_assistant,
            render_hint: None,
            system_render_hint: None,
            msg_count: 0,
            tools_arc: None,
        })),
        crate::prompt_token_cache::RawRenderLookup::ExactRendered {
            rendered,
            prefix,
            shared_first_turn,
            first_turn_no_assistant,
        } => {
            let (hint, count) = if record_raw_hint && pm_msgs.is_none() {
                let n = raw_slice.len();
                (
                    Some(RawRenderHandle::Dsml {
                        prefix: Arc::downgrade(&prefix),
                        msg_len: n,
                        normalise_replies,
                    }),
                    n,
                )
            } else {
                (None, 0)
            };
            Ok(Some(DsmlRawResolved {
                resolved: PromptResolved::RenderedShared(rendered, Some(prefix), None),
                shared_first_turn,
                first_turn_no_assistant,
                render_hint: hint,
                system_render_hint: None,
                msg_count: count,
                tools_arc: None,
            }))
        }
        crate::prompt_token_cache::RawRenderLookup::Prefix(raw_hit) => {
            let raw_suffix = if pm_msgs.is_some() {
                raw_slice
            } else {
                &raw_slice[raw_hit.covered()..]
            };
            let suffix_has_developer = raw_suffix
                .iter()
                .any(|message| message.get("role").and_then(Value::as_str) == Some("developer"));
            let Some((mut suffix_msgs, suffix_raw_args)) = (if suffix_has_developer {
                None
            } else {
                super::parse_dsml_raw_suffix(raw_suffix, raw_hit.covered())?
            }) else {
                return Ok(None);
            };
            if normalise_replies {
                crate::serve::reply_continue::normalise_replayed_replies(&mut suffix_msgs);
            }
            let suffix_aligned = raw_messages_structurally_aligned(
                raw_suffix,
                &suffix_msgs,
                true,
                normalise_replies,
            );
            let has_assistant = raw_hit.prefix_has_assistant
                || suffix_msgs
                    .iter()
                    .any(|message| message.role == "assistant");
            let leading_systems = if raw_hit.prefix_all_leading_system {
                raw_hit.prefix_leading_systems
                    + suffix_msgs
                        .iter()
                        .take_while(|message| message.role == "system")
                        .count()
            } else {
                raw_hit.prefix_leading_systems
            };
            let shared_first_turn = !has_assistant && leading_systems >= 2;
            let first_turn_no_assistant = !has_assistant;
            let prefix_ref = raw_hit.prefix();
            let continued = serving
                .chat()
                .render_prompt_continuing_suffix(
                    &suffix_msgs,
                    raw_hit.start(),
                    opts,
                    prefix_ref.text_len(),
                    prefix_ref.leading_system_end,
                    Some(raw_hit.last_role()),
                    !key.tools.is_empty(),
                )
                .ok();
            let inserted = (key.response_format.is_some() || !key.tools.is_empty())
                && !raw_hit.prefix_first_is_system;
            let total_msgs = raw_hit.covered() + suffix_msgs.len();
            let start = total_msgs + usize::from(inserted);
            let (shared_rendered, stored, hint) = if let Some(rendered_suffix) = continued {
                let shared_rendered =
                    crate::prompt_token_cache::SharedRenderedPrompt::from_continuation(
                        prefix_ref,
                        rendered_suffix,
                    );
                let hint = raw_hit.hit.continuation_hint();
                let mut cache = serving
                    .prompt_tokens()
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                cache.note_render_use(prefix_ref.text_len());
                let stored = cache.store_render_continued_raw(
                    &raw_hit,
                    suffix_msgs,
                    suffix_raw_args,
                    start,
                    &shared_rendered,
                );
                (shared_rendered, stored, hint)
            } else {
                let mut full_msgs = Vec::with_capacity(total_msgs);
                let mut full_raw = Vec::with_capacity(total_msgs);
                raw_hit.prefix_messages.for_each(|cached| {
                    full_msgs.push(cached.message.clone());
                    full_raw.push(cached.raw_tool_args.clone());
                });
                full_msgs.extend(suffix_msgs);
                full_raw.extend(suffix_raw_args);
                let rendered_prompt =
                    serving
                        .chat()
                        .render_prompt(&full_msgs, native_tools, opts)?;
                let shared_rendered =
                    crate::prompt_token_cache::SharedRenderedPrompt::from(rendered_prompt);
                let mut cache = serving
                    .prompt_tokens()
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                let stored = cache.store_render_with_raw(
                    full_msgs,
                    full_raw,
                    crate::prompt_token_cache::RenderStore::Full(key.clone()),
                    start,
                    &shared_rendered,
                );
                (shared_rendered, stored, None)
            };
            let interned_tools = stored.as_ref().and_then(|s| s.tools.clone());
            let system_prefix = stored.as_ref().and_then(|s| s.system_prefix.clone());
            let stored_prefix = stored.map(|s| s.prefix);
            let (raw_hint, sys_hint, count) = if record_raw_hint && suffix_aligned {
                match stored_prefix.as_ref() {
                    Some(p) => (
                        Some(RawRenderHandle::Dsml {
                            prefix: Arc::downgrade(p),
                            msg_len: total_msgs,
                            normalise_replies,
                        }),
                        system_prefix.map(|(sp, sys_len)| RawRenderHandle::Dsml {
                            prefix: Arc::downgrade(&sp),
                            msg_len: sys_len,
                            normalise_replies,
                        }),
                        total_msgs,
                    ),
                    None => (None, None, 0),
                }
            } else {
                (None, None, 0)
            };
            Ok(Some(DsmlRawResolved {
                resolved: PromptResolved::RenderedShared(shared_rendered, stored_prefix, hint),
                shared_first_turn,
                first_turn_no_assistant,
                render_hint: raw_hint,
                system_render_hint: sys_hint,
                msg_count: count,
                tools_arc: interned_tools,
            }))
        }
        crate::prompt_token_cache::RawRenderLookup::Miss => Ok(None),
    }
}

/// Fields replaced with `[]` in the spliced request shell returned by
/// [`admit_chat_raw_bytes`] (only ever populated when `keep_payload == false`).
///
/// Downstream reply and logging paths must never read `req["messages"]` when
/// `messages` is true (mirroring `compact_shared_req`, which likewise drops
/// `"messages"` when capture is off) or `req["tools"]` when `tools_declared` is
/// `Some(count)`; callers recover `RequestShape::tools_declared` from
/// `tools_declared` instead.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct ElidedBodyFields {
    pub(crate) messages: bool,
    pub(crate) tools_declared: Option<u32>,
}

/// Outcome of [`admit_chat_raw_bytes`].
pub(crate) enum RawAdmit {
    Admitted {
        /// Request shell carrying all top-level controls unchanged; any fields
        /// named in `elided` were spliced to `[]` to skip full DOM parsing.
        req: Value,
        input: ChatInput,
        elided: ElidedBodyFields,
    },
    /// Request asked for unsupported SSE stream resume (`Last-Event-ID` + `stream: true`).
    StreamResume,
    /// Deterministic admission validation failure identical to the full path.
    Rejected(anyhow::Error),
    /// Cache miss or fail-closed edge case: caller runs normal full JSON parse + `chat_input`.
    Fallback,
}

/// Outcome of [`admit_chat_raw_bytes_shared`] for batch and DP-EP lanes whose
/// `SharedBatchPrep.req` / `BatchLane.req` stores a compacted `Arc<Value>`
/// retaining `"tools"` in exact wire key order.
pub(crate) enum RawAdmitShared {
    Admitted {
        req: Arc<Value>,
        input: ChatInput,
        elided: ElidedBodyFields,
    },
    StreamResume,
    Rejected(anyhow::Error),
    Fallback,
}

struct RawMessagesEntry {
    id: u64,
    /// Originating `PromptTokenCache::id()` so entries from a reset or swapped
    /// token cache never shadow live entries.
    prompt_cache_id: u64,
    /// Trimmed inner bytes inside `"messages": [ <raw_inner> ]` (non-empty,
    /// valid UTF-8, guaranteed 1:1 raw-to-kept message alignment).
    raw_inner: RawBytePrefix,
    head_fp: u64,
    tail_fp: u64,
    tail8: u64,
    /// Session-partitioning anchor offset (`0`, a shared-system end `sys_end`,
    /// or [`SHORT_ANCHOR`] for `< 64 B` entries) and its 64-byte fingerprint.
    anchor_off: usize,
    anchor_fp: u64,
    /// `Some` only for entries stored in `RawCacheState.shared_systems` so
    /// regular conversation entries do not carry unused hit counters.
    shared_system: Option<Box<SharedSystemCounters>>,
    msg_count: usize,
    seen_tool_call_ids: Arc<HashSet<Box<str>>>,
    render: RawRenderHandle,
}

struct RawToolsEntry {
    id: u64,
    /// Exact trimmed raw JSON array bytes `[ ... ]` of a validated native `tools` menu.
    raw_tools: Arc<[u8]>,
    head_fp: u64,
    tail_fp: u64,
    spec: Arc<CachedToolsSpec>,
}

/// Cached compacted `Arc<Value>` (`compact_shared_req(full_req, false)`)
/// retaining `"tools"` in its exact wire key position with `"messages"` removed,
/// keyed by the spliced wire shell (`"messages":[]`, `"tools":[]`) and
/// `RawToolsEntry::id` (`0` when the request carried no cached tools).
struct RawControlsShellEntry {
    shell_bytes: Box<[u8]>,
    shell_fp: u64,
    tools_id: u64,
    compacted_req: Arc<Value>,
    is_stream: bool,
    bytes: usize,
}

#[derive(Default)]
struct RawCacheState {
    next_id: u64,
    last_prompt_cache_id: u64,
    messages: IndexedPrefixLru<RawMessagesEntry, MsgMeta>,
    shared_systems: Vec<Arc<RawMessagesEntry>>,
    tools: Vec<Arc<RawToolsEntry>>,
    tools_bytes: usize,
    controls_shells: Vec<Arc<RawControlsShellEntry>>,
    controls_shells_bytes: usize,
    protocols: protocols::ProtocolCacheState,
}

impl RawCacheState {
    fn sweep_dead_messages(&mut self, dropped: &mut Vec<Arc<RawMessagesEntry>>) {
        self.messages
            .sweep_dead(|entry| entry.render.is_live(), dropped);
        self.shared_systems.retain(|entry| entry.render.is_live());
    }

    fn sweep_dead_messages_at_capacity(&mut self, dropped: &mut Vec<Arc<RawMessagesEntry>>) {
        if self
            .messages
            .sweep_dead_at_capacity(|entry| entry.render.is_live(), dropped)
            > 0
        {
            self.shared_systems.retain(|entry| entry.render.is_live());
        }
    }
}

/// Thread-safe bounded cache of raw HTTP JSON conversation prefixes and `tools`
/// arrays shared across single-rank, TP/DP-EP rank workers, and off-rank
/// background pre-prep threads for `/v1/chat/completions`, `/v1/responses`,
/// and `/v1/messages` (including `/anthropic/v1/messages`).
pub(crate) struct RawChatPrefixCache {
    populated: AtomicU8,
    state: RwLock<RawCacheState>,
}

/// Live host-byte accounting for one [`RawChatPrefixCache`].
///
/// `total_bytes` sums the accounted raw message/tool/control-shell/protocol
/// buffers; `limit_bytes` is the sum of their configured byte budgets.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RawPrefixCacheBytes {
    pub(crate) total_bytes: u64,
    pub(crate) limit_bytes: u64,
}

impl Default for RawChatPrefixCache {
    fn default() -> Self {
        Self::new()
    }
}

enum ControlsShellLookup {
    Hit(Arc<Value>, bool),
    ToolsDonor(Arc<Value>),
    Miss,
}

impl RawChatPrefixCache {
    pub(crate) fn new() -> Self {
        Self {
            populated: AtomicU8::new(0),
            state: RwLock::new(RawCacheState::default()),
        }
    }

    /// Current live host bytes and configured byte ceiling for this cache.
    ///
    /// Sums only the byte-budgeted LRU/list pools (`messages`, `tools`,
    /// `controls_shells`, and `protocols`) so `total_bytes` is directly
    /// comparable to `limit_bytes` (`total_bytes <= limit_bytes`). The
    /// separate count-capped `shared_systems` list shares `RawBytePrefix`
    /// chunks already charged inside `messages` and is not budgeted in
    /// `limit_bytes`.
    pub(crate) fn live_bytes(&self) -> RawPrefixCacheBytes {
        let guard = self.state.read().unwrap_or_else(|e| e.into_inner());
        let messages_bytes = guard.messages.total_bytes() as u64;
        let tools_bytes = guard.tools_bytes as u64;
        let controls_shells_bytes = guard.controls_shells_bytes as u64;
        let protocols_bytes = guard.protocols.total_bytes() as u64;
        let total_bytes = messages_bytes
            .saturating_add(tools_bytes)
            .saturating_add(controls_shells_bytes)
            .saturating_add(protocols_bytes);
        let limit_bytes = MAX_MESSAGES_TOTAL_BYTES
            .saturating_add(MAX_TOOLS_TOTAL_BYTES)
            .saturating_add(MAX_CONTROLS_SHELL_TOTAL_BYTES)
            .saturating_add(guard.protocols.limit_bytes()) as u64;
        RawPrefixCacheBytes {
            total_bytes,
            limit_bytes,
        }
    }

    #[inline]
    fn is_populated(&self) -> bool {
        (self.populated.load(Ordering::Acquire) & POP_CHAT) != 0
    }

    #[inline]
    fn is_responses_populated(&self) -> bool {
        (self.populated.load(Ordering::Acquire) & POP_RESPONSES) != 0
    }

    #[inline]
    fn is_messages_api_populated(&self) -> bool {
        (self.populated.load(Ordering::Acquire) & POP_MESSAGES_API) != 0
    }

    #[inline]
    fn mark_populated(&self, flag: u8) {
        self.populated.fetch_or(flag, Ordering::Release);
    }

    /// Under a shared read lock, collect up to 4 live candidate
    /// `RawMessagesEntry` handles whose `(prompt_cache_id, len, delimiter,
    /// tail_fp, head_fp)` match `body[inner_start..]`, ordered longest-first
    /// (MRU breaks ties). Full `memcmp` runs lock-free after returning.
    fn message_candidates(
        &self,
        body: &[u8],
        inner_start: usize,
        prompt_cache_id: u64,
    ) -> ([Option<Arc<RawMessagesEntry>>; 4], usize) {
        let mut top = TopCandidates::new();
        let remaining = body.len().saturating_sub(inner_start);
        let body_head64 =
            (remaining >= 64).then(|| head_fp64(&body[inner_start..inner_start + 64]));
        let guard = self.state.read().unwrap_or_else(|e| e.into_inner());
        if guard.messages.is_empty() && guard.shared_systems.is_empty() {
            return top.into_array();
        }
        guard.messages.collect_candidates(
            body,
            inner_start,
            prompt_cache_id,
            body_head64,
            |_| true,
            |entry| entry.render.is_live(),
            &mut top,
        );
        for entry in &guard.shared_systems {
            if entry.prompt_cache_id != prompt_cache_id {
                continue;
            }
            let n = entry.raw_inner.len();
            if n == 0 || n >= remaining {
                continue;
            }
            if n >= 64 && Some(entry.head_fp) != body_head64 {
                continue;
            }
            if n >= 8 {
                let end = inner_start + n;
                let body_tail8 = u64::from_le_bytes(body[end - 8..end].try_into().expect("n >= 8"));
                if body_tail8 != entry.tail8 {
                    continue;
                }
            }
            // Shared leading-system entries only match strict extensions (a
            // trailing comma), never an exact `]` match.
            let after = skip_json_ws(body, inner_start + n);
            if after >= body.len() || body[after] != b',' {
                continue;
            }
            let slice = &body[inner_start..inner_start + n];
            if tail_fp64(slice) != entry.tail_fp {
                continue;
            }
            if n < 64 && head_fp64(slice) != entry.head_fp {
                continue;
            }
            if !entry.render.is_live() {
                continue;
            }
            // `shared_systems` has lower tie-break priority than `messages`
            // (`mru_rank >= 1`), and retains its own MRU order on ties.
            top.push(n, 0, entry);
        }
        top.into_array()
    }

    /// Under a shared read lock, collect up to 2 candidate `RawToolsEntry`
    /// handles whose `(len, delimiter, tail_fp, head_fp)` match
    /// `body[val_start..]`.
    fn tool_candidates(
        &self,
        body: &[u8],
        val_start: usize,
    ) -> ([Option<Arc<RawToolsEntry>>; 2], usize) {
        let mut out: [Option<Arc<RawToolsEntry>>; 2] = [None, None];
        let mut count = 0usize;
        let remaining = body.len().saturating_sub(val_start);
        let body_head64 = (remaining >= 64).then(|| head_fp64(&body[val_start..val_start + 64]));
        let guard = self.state.read().unwrap_or_else(|e| e.into_inner());
        if guard.tools.is_empty() {
            return (out, 0);
        }
        for entry in &guard.tools {
            let n = entry.raw_tools.len();
            if n == 0 || n >= remaining {
                continue;
            }
            if n >= 64 && Some(entry.head_fp) != body_head64 {
                continue;
            }
            let after = skip_json_ws(body, val_start + n);
            if after >= body.len() || !matches!(body[after], b',' | b'}') {
                continue;
            }
            let slice = &body[val_start..val_start + n];
            if tail_fp64(slice) != entry.tail_fp {
                continue;
            }
            if n < 64 && head_fp64(slice) != entry.head_fp {
                continue;
            }
            out[count] = Some(Arc::clone(entry));
            count += 1;
            if count == out.len() {
                break;
            }
        }
        (out, count)
    }

    fn lookup_controls_shell(
        &self,
        shell_bytes: &[u8],
        shell_fp: u64,
        tools_id: u64,
    ) -> ControlsShellLookup {
        // Fast reader-parallel path: steady-state C512 traffic hits MRU front
        // (`pos == 0`) or returns `ToolsDonor`/`Miss` without a write lock.
        let need_promote = {
            let guard = self.state.read().unwrap_or_else(|e| e.into_inner());
            let mut donor_pos: Option<usize> = None;
            let mut hit_pos: Option<(usize, Arc<Value>, bool)> = None;
            for (pos, e) in guard.controls_shells.iter().enumerate() {
                if e.tools_id == tools_id {
                    if e.shell_fp == shell_fp
                        && e.shell_bytes.len() == shell_bytes.len()
                        && e.shell_bytes.as_ref() == shell_bytes
                    {
                        hit_pos = Some((pos, Arc::clone(&e.compacted_req), e.is_stream));
                        break;
                    }
                    if tools_id != 0 && donor_pos.is_none() {
                        donor_pos = Some(pos);
                    }
                }
            }
            match hit_pos {
                Some((pos, req, is_stream))
                    if pos == 0
                        || (pos < SIDE_TABLE_PROMOTE_MIN_POS
                            && guard.controls_shells.len() < MAX_CONTROLS_SHELL_ENTRIES / 2) =>
                {
                    return ControlsShellLookup::Hit(req, is_stream);
                }
                Some((_, req, is_stream)) => Some((req, is_stream)),
                None => {
                    return match donor_pos {
                        Some(pos) => ControlsShellLookup::ToolsDonor(Arc::clone(
                            &guard.controls_shells[pos].compacted_req,
                        )),
                        None => ControlsShellLookup::Miss,
                    };
                }
            }
        };
        let (req, is_stream) = need_promote.expect("hit_pos > 0 returned Some");
        let mut guard = self.state.write().unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = guard.controls_shells.iter().position(|e| {
            e.tools_id == tools_id
                && e.shell_fp == shell_fp
                && e.shell_bytes.len() == shell_bytes.len()
                && e.shell_bytes.as_ref() == shell_bytes
        }) {
            if pos != 0 {
                guard.controls_shells[..=pos].rotate_right(1);
            }
        }
        ControlsShellLookup::Hit(req, is_stream)
    }

    fn record_controls_shell(
        &self,
        shell_bytes: &[u8],
        shell_fp: u64,
        tools_id: u64,
        compacted_req: Arc<Value>,
    ) {
        if shell_bytes.is_empty() || shell_bytes.len() > MAX_CONTROLS_SHELL_KEY_BYTES {
            return;
        }
        // Reader-parallel fast exit before traversing `json_bytes`, allocating
        // a shell entry, or taking an exclusive write lock on repeated Turn-0
        // bursts sharing an already-hot controls shell.
        let mut hit_needs_promote = false;
        {
            let guard = self.state.read().unwrap_or_else(|e| e.into_inner());
            if let Some(pos) = guard.controls_shells.iter().position(|e| {
                e.tools_id == tools_id
                    && e.shell_fp == shell_fp
                    && e.shell_bytes.len() == shell_bytes.len()
                    && e.shell_bytes.as_ref() == shell_bytes
            }) {
                if pos == 0
                    || (pos < SIDE_TABLE_PROMOTE_MIN_POS
                        && guard.controls_shells.len() < MAX_CONTROLS_SHELL_ENTRIES / 2)
                {
                    return;
                }
                hit_needs_promote = true;
            }
        }
        if hit_needs_promote {
            let mut guard = self.state.write().unwrap_or_else(|e| e.into_inner());
            if let Some(pos) = guard.controls_shells.iter().position(|e| {
                e.tools_id == tools_id
                    && e.shell_fp == shell_fp
                    && e.shell_bytes.len() == shell_bytes.len()
                    && e.shell_bytes.as_ref() == shell_bytes
            }) {
                if pos != 0 {
                    guard.controls_shells[..=pos].rotate_right(1);
                }
                return;
            }
        }
        let bytes = shell_bytes.len() + crate::prompt_token_cache::json_bytes(&compacted_req);
        if bytes > MAX_CONTROLS_SHELL_TOTAL_BYTES {
            return;
        }
        let is_stream = compacted_req
            .get("stream")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let entry = Arc::new(RawControlsShellEntry {
            shell_bytes: Box::from(shell_bytes),
            shell_fp,
            tools_id,
            compacted_req,
            is_stream,
            bytes,
        });
        let mut dropped = Vec::new();
        {
            let mut guard = self.state.write().unwrap_or_else(|e| e.into_inner());
            if let Some(pos) = guard.controls_shells.iter().position(|e| {
                e.tools_id == tools_id
                    && e.shell_fp == shell_fp
                    && e.shell_bytes.len() == shell_bytes.len()
                    && e.shell_bytes.as_ref() == shell_bytes
            }) {
                if pos != 0 {
                    guard.controls_shells[..=pos].rotate_right(1);
                }
                return;
            }
            while guard.controls_shells.len() >= MAX_CONTROLS_SHELL_ENTRIES
                || (guard.controls_shells_bytes.saturating_add(bytes)
                    > MAX_CONTROLS_SHELL_TOTAL_BYTES
                    && !guard.controls_shells.is_empty())
            {
                if let Some(evicted) = guard.controls_shells.pop() {
                    guard.controls_shells_bytes =
                        guard.controls_shells_bytes.saturating_sub(evicted.bytes);
                    dropped.push(evicted);
                }
            }
            guard.controls_shells_bytes = guard.controls_shells_bytes.saturating_add(bytes);
            guard.controls_shells.insert(0, entry);
        }
        drop(dropped);
    }

    fn touch_mru(&self, msg_id: Option<u64>, tool_id: Option<u64>) {
        if msg_id.is_none() && tool_id.is_none() {
            return;
        }
        // Reader-parallel fast exit when every named entry is already at MRU
        // head (e.g. concurrent Turn-0 sessions all hitting `tools[0]`).
        {
            let guard = self.state.read().unwrap_or_else(|e| e.into_inner());
            let msg_needs_promote = msg_id
                .is_some_and(|id| !guard.messages.is_head_id(id) && guard.messages.contains_id(id));
            let tool_needs_promote = tool_id.is_some_and(|id| {
                guard
                    .tools
                    .iter()
                    .position(|e| e.id == id)
                    .is_some_and(|pos| {
                        pos >= SIDE_TABLE_PROMOTE_MIN_POS
                            || (pos != 0 && guard.tools.len() >= MAX_TOOLS_ENTRIES / 2)
                    })
            });
            if !msg_needs_promote && !tool_needs_promote {
                return;
            }
        }
        let mut guard = self.state.write().unwrap_or_else(|e| e.into_inner());
        if let Some(id) = msg_id {
            guard.messages.promote_by_id_with_cap(
                id,
                MAX_MESSAGES_ENTRIES,
                MAX_MESSAGES_TOTAL_BYTES,
            );
        }
        if let Some(id) = tool_id {
            if let Some(pos) = guard.tools.iter().position(|e| e.id == id) {
                if pos != 0 {
                    guard.tools[..=pos].rotate_right(1);
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn record_messages_continued(
        &self,
        parent_id: u64,
        parent_seen_fallback: Arc<HashSet<Box<str>>>,
        new_tool_call_ids: Vec<Box<str>>,
        raw_inner_prefix: RawBytePrefix,
        raw_inner_bytes: &[u8],
        head_fp: u64,
        tail_fp: u64,
        preferred_anchor: Option<(usize, u64)>,
        msg_count: usize,
        prompt_cache_id: u64,
        render: RawRenderHandle,
        protected: bool,
    ) {
        if raw_inner_bytes.is_empty()
            || raw_inner_bytes.len() > MAX_MESSAGES_ENTRY_BYTES
            || msg_count == 0
            || !render.is_live()
        {
            return;
        }
        let tail8 = tail8_of(raw_inner_bytes);
        let mut dropped = Vec::new();
        {
            let mut guard = self.state.write().unwrap_or_else(|e| e.into_inner());
            let mut seen = if let Some(old) = guard.messages.remove_by_id(parent_id) {
                drop(parent_seen_fallback);
                let s = Arc::clone(&old.seen_tool_call_ids);
                // Drop `old` before `Arc::make_mut(&mut seen)` so `seen` stays
                // uniquely owned (`strong_count == 1`, zero HashSet clone).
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
            Self::insert_messages_locked(
                &mut guard,
                raw_inner_prefix,
                raw_inner_bytes,
                head_fp,
                tail_fp,
                tail8,
                preferred_anchor,
                msg_count,
                prompt_cache_id,
                seen,
                render,
                protected,
                &mut dropped,
            );
            self.mark_populated(POP_CHAT);
        }
        drop(dropped);
    }

    fn record_shared_system_locked(
        guard: &mut RawCacheState,
        sys_slice: &[u8],
        sys_head_fp: u64,
        sys_tail_fp: u64,
        sys_tail8: u64,
        sys_count: usize,
        prompt_cache_id: u64,
        system_render: RawRenderHandle,
    ) -> Arc<RawMessagesEntry> {
        if let Some(pos) = guard.shared_systems.iter().position(|old| {
            old.prompt_cache_id == prompt_cache_id
                && old.raw_inner.len() == sys_slice.len()
                && old.head_fp == sys_head_fp
                && old.tail_fp == sys_tail_fp
                && old.raw_inner.matches(sys_slice)
        }) {
            if guard.shared_systems[pos].render.same_dsml(&system_render) {
                if let Some(counters) = guard.shared_systems[pos].shared_system.as_deref() {
                    counters.bump();
                }
                if pos != 0 {
                    guard.shared_systems[..=pos].rotate_right(1);
                }
                return Arc::clone(&guard.shared_systems[0]);
            }
            guard.shared_systems.remove(pos);
        }
        guard.shared_systems.retain(|old| old.render.is_live());
        while guard.shared_systems.len() >= MAX_SHARED_SYSTEM_ENTRIES {
            if !evict_shared_system_victim(&mut guard.shared_systems, |e| {
                e.shared_system
                    .as_deref()
                    .map_or((0, 0), SharedSystemCounters::stats)
            }) {
                break;
            }
        }
        guard.next_id = guard.next_id.wrapping_add(1);
        let id = guard.next_id;
        let entry = Arc::new(RawMessagesEntry {
            id,
            prompt_cache_id,
            raw_inner: RawBytePrefix::from_slice(sys_slice),
            head_fp: sys_head_fp,
            tail_fp: sys_tail_fp,
            tail8: sys_tail8,
            anchor_off: 0,
            anchor_fp: 0,
            shared_system: Some(Box::new(SharedSystemCounters::new())),
            msg_count: sys_count,
            seen_tool_call_ids: Arc::new(HashSet::new()),
            render: system_render,
        });
        guard.shared_systems.insert(0, Arc::clone(&entry));
        entry
    }

    fn record_messages_full(
        &self,
        raw_inner: &[u8],
        msg_count: usize,
        prompt_cache_id: u64,
        seen_tool_call_ids: HashSet<Box<str>>,
        render: RawRenderHandle,
        system_render: Option<RawRenderHandle>,
    ) {
        if raw_inner.is_empty()
            || raw_inner.len() > MAX_MESSAGES_ENTRY_BYTES
            || msg_count == 0
            || !render.is_live()
        {
            return;
        }
        let head_fp = head_fp64(raw_inner);
        let tail_fp = tail_fp64(raw_inner);
        let tail8 = tail8_of(raw_inner);
        let seen = Arc::new(seen_tool_call_ids);
        let sys_spec = system_render
            .filter(RawRenderHandle::is_live)
            .and_then(|sr| {
                let sys_count = match &sr {
                    RawRenderHandle::Dsml { msg_len, .. }
                        if *msg_len > 0 && *msg_len < msg_count =>
                    {
                        *msg_len
                    }
                    _ => return None,
                };
                let sys_end = raw_messages_prefix_end(raw_inner, sys_count)?;
                let sys_slice = &raw_inner[..sys_end];
                let sys_head_fp = if sys_end >= 64 {
                    head_fp
                } else {
                    head_fp64(sys_slice)
                };
                let sys_tail_fp = tail_fp64(sys_slice);
                let sys_tail8 = tail8_of(sys_slice);
                let post_sys_anchor = (sys_end > 0
                    && sys_end
                        .checked_add(64)
                        .is_some_and(|e| e <= raw_inner.len()))
                .then(|| (sys_end, anchor_fp64(raw_inner, sys_end)));
                Some((
                    sys_end,
                    sys_count,
                    sys_head_fp,
                    sys_tail_fp,
                    sys_tail8,
                    post_sys_anchor,
                    sr,
                ))
            });
        let fallback_prefix = sys_spec
            .is_none()
            .then(|| RawBytePrefix::from_slice(raw_inner));
        let mut dropped = Vec::new();
        {
            let mut guard = self.state.write().unwrap_or_else(|e| e.into_inner());
            let (prefix, preferred_anchor) = if let Some((
                sys_end,
                sys_count,
                sys_head_fp,
                sys_tail_fp,
                sys_tail8,
                post_sys_anchor,
                sr,
            )) = sys_spec
            {
                let sys_entry = Self::record_shared_system_locked(
                    &mut guard,
                    &raw_inner[..sys_end],
                    sys_head_fp,
                    sys_tail_fp,
                    sys_tail8,
                    sys_count,
                    prompt_cache_id,
                    sr,
                );
                (
                    sys_entry.raw_inner.extended(&raw_inner[sys_end..]),
                    post_sys_anchor,
                )
            } else {
                (
                    fallback_prefix.expect("prefix prepared when sys_spec is None"),
                    None,
                )
            };
            Self::insert_messages_locked(
                &mut guard,
                prefix,
                raw_inner,
                head_fp,
                tail_fp,
                tail8,
                preferred_anchor,
                msg_count,
                prompt_cache_id,
                seen,
                render,
                false,
                &mut dropped,
            );
            self.mark_populated(POP_CHAT);
        }
        drop(dropped);
    }

    #[allow(clippy::too_many_arguments)]
    fn insert_messages_locked(
        guard: &mut RawCacheState,
        raw_inner_prefix: RawBytePrefix,
        raw_inner_bytes: &[u8],
        head_fp: u64,
        tail_fp: u64,
        tail8: u64,
        preferred_anchor: Option<(usize, u64)>,
        msg_count: usize,
        prompt_cache_id: u64,
        seen_tool_call_ids: Arc<HashSet<Box<str>>>,
        render: RawRenderHandle,
        protected: bool,
        dropped: &mut Vec<Arc<RawMessagesEntry>>,
    ) {
        if guard.last_prompt_cache_id != prompt_cache_id {
            guard.sweep_dead_messages(dropped);
            guard.last_prompt_cache_id = prompt_cache_id;
        }
        let charge = raw_inner_bytes.len();
        let dup_key = dup_bucket_key(prompt_cache_id, charge, head_fp, tail_fp);
        guard.messages.remove_duplicates(
            dup_key,
            |meta, entry| {
                meta.prompt_cache_id == prompt_cache_id
                    && meta.len == charge
                    && meta.head_fp == head_fp
                    && meta.tail_fp == tail_fp
                    && entry.raw_inner.matches(raw_inner_bytes)
            },
            dropped,
        );
        if guard.messages.len() >= MAX_MESSAGES_ENTRIES
            || guard.messages.total_bytes().saturating_add(charge) > MAX_MESSAGES_TOTAL_BYTES
        {
            guard.sweep_dead_messages_at_capacity(dropped);
        }
        while guard.messages.len() >= MAX_MESSAGES_ENTRIES
            || (guard.messages.total_bytes().saturating_add(charge) > MAX_MESSAGES_TOTAL_BYTES
                && !guard.messages.is_empty())
        {
            if let Some(evicted) = guard.messages.pop_lru() {
                dropped.push(evicted);
            }
        }
        let effective_preferred = preferred_anchor.or_else(|| {
            guard
                .messages
                .adaptive_post_elem0_anchor(prompt_cache_id, head_fp, || {
                    post_first_element_anchor(raw_inner_bytes)
                })
        });
        let (anchor_off, anchor_fp) =
            guard
                .messages
                .resolve_anchor(charge, head_fp, effective_preferred);
        let can_expire = render.can_expire();
        guard.next_id = guard.next_id.wrapping_add(1);
        let id = guard.next_id;
        let meta = MsgMeta {
            prompt_cache_id,
            len: charge,
            head_fp,
            tail_fp,
            tail8,
        };
        let entry = Arc::new(RawMessagesEntry {
            id,
            prompt_cache_id,
            raw_inner: raw_inner_prefix,
            head_fp,
            tail_fp,
            tail8,
            anchor_off,
            anchor_fp,
            shared_system: None,
            msg_count,
            seen_tool_call_ids,
            render,
        });
        if protected {
            guard.messages.push_front_protected_with_expiry(
                id,
                charge,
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
            guard.messages.push_front_with_expiry(
                id, charge, anchor_off, anchor_fp, dup_key, meta, entry, can_expire,
            );
        }
    }

    fn record_tools_draft(&self, raw_tools: &[u8], draft: CachedToolsDraft) -> Option<u64> {
        if raw_tools.is_empty() || raw_tools.len() > MAX_TOOLS_ENTRY_BYTES {
            return None;
        }
        let head_fp = head_fp64(raw_tools);
        let tail_fp = tail_fp64(raw_tools);
        let mut hit_needs_promote = false;
        {
            let guard = self.state.read().unwrap_or_else(|e| e.into_inner());
            if let Some(pos) = guard.tools.iter().position(|e| {
                e.raw_tools.len() == raw_tools.len()
                    && e.head_fp == head_fp
                    && e.tail_fp == tail_fp
                    && e.raw_tools.as_ref() == raw_tools
            }) {
                let id = guard.tools[pos].id;
                let needs_promote = pos >= SIDE_TABLE_PROMOTE_MIN_POS
                    || (pos != 0 && guard.tools.len() >= MAX_TOOLS_ENTRIES / 2);
                if !needs_promote {
                    return Some(id);
                }
                hit_needs_promote = true;
            }
        }
        if hit_needs_promote {
            let mut guard = self.state.write().unwrap_or_else(|e| e.into_inner());
            if let Some(pos) = guard.tools.iter().position(|e| {
                e.raw_tools.len() == raw_tools.len()
                    && e.head_fp == head_fp
                    && e.tail_fp == tail_fp
                    && e.raw_tools.as_ref() == raw_tools
            }) {
                let id = guard.tools[pos].id;
                if pos != 0 {
                    guard.tools[..=pos].rotate_right(1);
                }
                return Some(id);
            }
        }
        let charge = raw_tools.len();
        let raw_arc: Arc<[u8]> = Arc::from(raw_tools);
        let spec = Arc::new(draft.into_spec(Arc::clone(&raw_arc)));
        let mut dropped = Vec::new();
        let id = {
            let mut guard = self.state.write().unwrap_or_else(|e| e.into_inner());
            if let Some(pos) = guard.tools.iter().position(|e| {
                e.raw_tools.len() == raw_tools.len()
                    && e.head_fp == head_fp
                    && e.tail_fp == tail_fp
                    && e.raw_tools.as_ref() == raw_tools
            }) {
                let id = guard.tools[pos].id;
                if pos != 0 {
                    guard.tools[..=pos].rotate_right(1);
                }
                return Some(id);
            }
            while guard.tools.len() >= MAX_TOOLS_ENTRIES
                || (guard.tools_bytes.saturating_add(charge) > MAX_TOOLS_TOTAL_BYTES
                    && !guard.tools.is_empty())
            {
                if let Some(evicted) = guard.tools.pop() {
                    guard.tools_bytes = guard.tools_bytes.saturating_sub(evicted.raw_tools.len());
                    dropped.push(evicted);
                }
            }
            guard.next_id = guard.next_id.wrapping_add(1);
            let id = guard.next_id;
            let entry = Arc::new(RawToolsEntry {
                id,
                raw_tools: raw_arc,
                head_fp,
                tail_fp,
                spec,
            });
            guard.tools.insert(0, entry);
            guard.tools_bytes = guard.tools_bytes.saturating_add(charge);
            self.mark_populated(POP_CHAT);
            id
        };
        drop(dropped);
        Some(id)
    }

    #[cfg(test)]
    pub(crate) fn stats(&self) -> (usize, usize) {
        let guard = self.state.read().unwrap_or_else(|e| e.into_inner());
        (guard.messages.len(), guard.tools.len())
    }

    #[cfg(test)]
    pub(crate) fn protocol_stats(&self) -> (usize, usize, usize) {
        let guard = self.state.read().unwrap_or_else(|e| e.into_inner());
        guard.protocols.stats()
    }
}

#[inline]
fn head_fp64(bytes: &[u8]) -> u64 {
    let end = bytes.len().min(64);
    xxhash_rust::xxh3::xxh3_64(&bytes[..end])
}

#[inline]
fn tail_fp64(bytes: &[u8]) -> u64 {
    let start = bytes.len().saturating_sub(64);
    xxhash_rust::xxh3::xxh3_64(&bytes[start..])
}

#[inline]
fn is_json_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\r' | b'\n')
}

#[inline]
fn skip_json_ws(bytes: &[u8], mut pos: usize) -> usize {
    while pos < bytes.len() && is_json_ws(bytes[pos]) {
        pos += 1;
    }
    pos
}

#[inline]
fn trim_end_json_ws(bytes: &[u8], mut end: usize) -> usize {
    while end > 0 && is_json_ws(bytes[end - 1]) {
        end -= 1;
    }
    end
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn raw_has_avx2() -> bool {
    static STATE: AtomicU8 = AtomicU8::new(0);
    match STATE.load(Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => {
            let yes = std::arch::is_x86_feature_detected!("avx2");
            STATE.store(if yes { 1 } else { 2 }, Ordering::Relaxed);
            yes
        }
    }
}

/// Exact branchless backslash-run mask for a 64-byte JSON chunk.
///
/// Given the 64-bit mask `bs` of `\` bytes and `prev_escaped` (`0` or `1`,
/// whether byte 0 is already escaped by an odd trailing `\` run in the
/// previous chunk), returns a 64-bit mask whose bit `k` is `1` for every
/// non-backslash byte `k` (in particular `"`) that is escaped by an odd run of
/// unescaped backslashes, and updates `prev_escaped` to `0` or `1` for the
/// next 64-byte chunk.
#[cfg(any(target_arch = "x86_64", test))]
#[inline(always)]
fn compute_escaped_non_bs(bs: u64, prev_escaped: &mut u64) -> u64 {
    const EVEN_BITS: u64 = 0x5555_5555_5555_5555;
    const ODD_BITS: u64 = 0xAAAA_AAAA_AAAA_AAAA;
    let prev = *prev_escaped;
    let bs_active = bs & !prev;
    let starts = bs_active & !(bs_active << 1);
    let even_starts = starts & EVEN_BITS;
    let odd_starts = starts & ODD_BITS;
    let (even_carries, _) = bs_active.overflowing_add(even_starts);
    let (odd_carries, odd_overflow) = bs_active.overflowing_add(odd_starts);
    *prev_escaped = u64::from(odd_overflow);
    (((even_carries & ODD_BITS) | (odd_carries & EVEN_BITS)) & !bs_active) | prev
}

/// Scan an unescaped top-level JSON object key starting at `pos` (pointing at
/// opening `"`). Returns `(key_slice, pos_after_closing_quote)`. Fails closed
/// (`None`) on any backslash escape or control character so escaped keys like
/// `"\u006dessages"` can never alias `"messages"` or `"tools"`.
#[inline]
fn scan_unescaped_key(bytes: &[u8], pos: usize) -> Option<(&[u8], usize)> {
    if bytes.get(pos) != Some(&b'"') {
        return None;
    }
    let start = pos + 1;
    let mut i = start;
    const LO: u64 = 0x0101_0101_0101_0101;
    const HI: u64 = 0x8080_8080_8080_8080;
    const CTRL: u64 = u64::from_ne_bytes([0x20; 8]);
    const QUOTES: u64 = u64::from_ne_bytes([b'"'; 8]);
    const SLASHES: u64 = u64::from_ne_bytes([b'\\'; 8]);
    while i + 8 <= bytes.len() {
        let word = u64::from_ne_bytes(bytes[i..i + 8].try_into().expect("8 bytes"));
        let q = word ^ QUOTES;
        let s = word ^ SLASHES;
        let hits = (q.wrapping_sub(LO) & !q & HI)
            | (s.wrapping_sub(LO) & !s & HI)
            | (word.wrapping_sub(CTRL) & !word & HI);
        if hits != 0 {
            #[cfg(target_endian = "little")]
            {
                let lane = (hits.trailing_zeros() as usize) >> 3;
                i += lane;
                if bytes[i] == b'"' {
                    return Some((&bytes[start..i], i + 1));
                }
                return None;
            }
            #[cfg(not(target_endian = "little"))]
            {
                break;
            }
        }
        i += 8;
    }
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'"' {
            return Some((&bytes[start..i], i + 1));
        }
        if b == b'\\' || b < 0x20 {
            return None;
        }
        i += 1;
    }
    None
}

#[inline]
fn skip_json_string_tail_scalar(bytes: &[u8], mut i: usize) -> Option<usize> {
    while i < bytes.len() {
        let rel = memchr::memchr2(b'"', b'\\', &bytes[i..])?;
        i += rel;
        if bytes[i] == b'"' {
            return Some(i + 1);
        }
        i += 2;
        if i > bytes.len() {
            return None;
        }
    }
    None
}

/// # Safety
/// Caller must verify `is_x86_feature_detected!("avx2")`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn skip_json_string_avx2(bytes: &[u8], start: usize) -> Option<usize> {
    use std::arch::x86_64::*;
    let len = bytes.len();
    let ptr = bytes.as_ptr();
    let v_quot = _mm256_set1_epi8(b'"' as i8);
    let v_bs = _mm256_set1_epi8(b'\\' as i8);
    let mut i = start;
    let mut prev_escaped = 0u64;
    while i + 64 <= len {
        // SAFETY: `i + 64 <= len` guarantees 64 readable bytes at `ptr.add(i)`.
        let v0 = unsafe { _mm256_loadu_si256(ptr.add(i).cast::<__m256i>()) };
        // SAFETY: `i + 64 <= len` guarantees 32 readable bytes at `ptr.add(i + 32)`.
        let v1 = unsafe { _mm256_loadu_si256(ptr.add(i + 32).cast::<__m256i>()) };
        let q0 = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v0, v_quot)) as u32 as u64;
        let q1 = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v1, v_quot)) as u32 as u64;
        let quotes = q0 | (q1 << 32);
        let b0 = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v0, v_bs)) as u32 as u64;
        let b1 = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v1, v_bs)) as u32 as u64;
        let bs = b0 | (b1 << 32);
        let unescaped_quotes = if bs == 0 && prev_escaped == 0 {
            quotes
        } else {
            let escaped = compute_escaped_non_bs(bs, &mut prev_escaped);
            quotes & !escaped
        };
        if unescaped_quotes != 0 {
            return Some(i + unescaped_quotes.trailing_zeros() as usize + 1);
        }
        i += 64;
    }
    if prev_escaped != 0 {
        if i >= len {
            return None;
        }
        i += 1;
    }
    skip_json_string_tail_scalar(bytes, i)
}

/// SIMD-accelerated JSON string scanner starting at `pos` (pointing at opening
/// `"`), returning the byte index immediately after the closing `"`. Every
/// skipped slice is subsequently validated by `serde_json` (either in
/// `shell_buf`, `suffix_buf`, or prior to `scan_chat_raw_spans`).
#[inline]
fn skip_json_string(bytes: &[u8], pos: usize) -> Option<usize> {
    if bytes.get(pos) != Some(&b'"') {
        return None;
    }
    let start = pos + 1;
    #[cfg(target_arch = "x86_64")]
    if bytes.len().saturating_sub(start) >= 64 && raw_has_avx2() {
        // SAFETY: `raw_has_avx2()` confirmed AVX2 support.
        return unsafe { skip_json_string_avx2(bytes, start) };
    }
    skip_json_string_tail_scalar(bytes, start)
}

/// Scalar tail for balanced JSON container scanning starting at `i` with
/// pre-populated delimiter `stack[..depth]` and optional open-string carry.
fn scan_balanced_container_tail(
    bytes: &[u8],
    mut i: usize,
    mut stack: [u8; MAX_SCAN_DEPTH],
    mut depth: usize,
    in_string: bool,
    escaped: bool,
) -> Option<usize> {
    if in_string {
        if escaped {
            if i >= bytes.len() {
                return None;
            }
            i += 1;
        }
        i = skip_json_string_tail_scalar(bytes, i)?;
    }
    while i < bytes.len() {
        let b = bytes[i];
        match b {
            b'"' => {
                i = skip_json_string(bytes, i)?;
                continue;
            }
            b'{' => {
                if depth >= MAX_SCAN_DEPTH {
                    return None;
                }
                stack[depth] = b'}';
                depth += 1;
            }
            b'[' => {
                if depth >= MAX_SCAN_DEPTH {
                    return None;
                }
                stack[depth] = b']';
                depth += 1;
            }
            b'}' | b']' => {
                if depth == 0 || stack[depth - 1] != b {
                    return None;
                }
                depth -= 1;
                if depth == 0 {
                    return Some(i);
                }
            }
            _ => {}
        }
        i += 1;
    }
    None
}

/// 64-byte Zen-3-safe AVX2 simdjson-style balanced JSON container scanner.
///
/// Classifies `{`/`[` and `}`/`]` with two comparisons (`(v | 0x20) == 0x7b`
/// and `0x7d`), tracks escaped quotes via branchless [`compute_escaped_non_bs`],
/// computes `in_str` via 6-shift prefix-XOR (no `pclmulqdq` required), and
/// falls back cleanly to [`scan_balanced_container_tail`] if any stray `\`
/// appears outside a string (`(bs & !in_str) != 0`), preserving 100% bit-exact
/// parity with the scalar state machine on all valid and malformed byte inputs.
///
/// # Safety
/// Caller must verify `is_x86_feature_detected!("avx2")`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn scan_balanced_container_avx2(
    bytes: &[u8],
    start: usize,
    init_closer: u8,
) -> Option<usize> {
    use std::arch::x86_64::*;
    let len = bytes.len();
    let ptr = bytes.as_ptr();
    let v_bit5 = _mm256_set1_epi8(0x20);
    let v_open = _mm256_set1_epi8(0x7b); // '[' (0x5b) | 0x20 == '{' (0x7b)
    let v_close = _mm256_set1_epi8(0x7d); // ']' (0x5d) | 0x20 == '}' (0x7d)
    let v_quot = _mm256_set1_epi8(b'"' as i8);
    let v_bs = _mm256_set1_epi8(b'\\' as i8);

    let mut stack = [0u8; MAX_SCAN_DEPTH];
    stack[0] = init_closer;
    let mut depth = 1usize;
    let mut i = start;
    let mut prev_in_string = 0u64;
    let mut prev_escaped = 0u64;

    while i + 64 <= len {
        // SAFETY: `i + 64 <= len` guarantees 64 readable bytes at `ptr.add(i)`.
        let v0 = unsafe { _mm256_loadu_si256(ptr.add(i).cast::<__m256i>()) };
        // SAFETY: `i + 64 <= len` guarantees 32 readable bytes at `ptr.add(i + 32)`.
        let v1 = unsafe { _mm256_loadu_si256(ptr.add(i + 32).cast::<__m256i>()) };

        let q0 = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v0, v_quot)) as u32 as u64;
        let q1 = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v1, v_quot)) as u32 as u64;
        let quotes = q0 | (q1 << 32);

        let b0 = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v0, v_bs)) as u32 as u64;
        let b1 = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v1, v_bs)) as u32 as u64;
        let bs = b0 | (b1 << 32);

        let saved_in_string = prev_in_string;
        let saved_escaped = prev_escaped;

        let unescaped_quotes = if bs == 0 && prev_escaped == 0 {
            quotes
        } else {
            let escaped = compute_escaped_non_bs(bs, &mut prev_escaped);
            quotes & !escaped
        };

        let in_str = if unescaped_quotes == 0 {
            if prev_in_string != 0 {
                // Entire 64B chunk stays inside the open string: every `\` is
                // inside the string and no structural bracket is outside it.
                i += 64;
                continue;
            }
            0u64
        } else {
            let mut m = unescaped_quotes;
            m ^= m << 1;
            m ^= m << 2;
            m ^= m << 4;
            m ^= m << 8;
            m ^= m << 16;
            m ^= m << 32;
            m ^ prev_in_string
        };

        // If any backslash occurred outside a JSON string (only possible on
        // malformed input or past a closing delimiter inside this chunk),
        // delegate from `i` to the exact scalar state machine.
        if (bs & !in_str) != 0 {
            return scan_balanced_container_tail(
                bytes,
                i,
                stack,
                depth,
                saved_in_string != 0,
                saved_escaped != 0,
            );
        }

        prev_in_string = ((in_str as i64) >> 63) as u64;

        // Fast skip when the entire 64B chunk is inside a string (very common
        // in long prompt prose/code blocks).
        if in_str != u64::MAX {
            let lo0 = _mm256_or_si256(v0, v_bit5);
            let lo1 = _mm256_or_si256(v1, v_bit5);
            let br0 = _mm256_or_si256(
                _mm256_cmpeq_epi8(lo0, v_open),
                _mm256_cmpeq_epi8(lo0, v_close),
            );
            let br1 = _mm256_or_si256(
                _mm256_cmpeq_epi8(lo1, v_open),
                _mm256_cmpeq_epi8(lo1, v_close),
            );
            let brackets = (_mm256_movemask_epi8(br0) as u32 as u64)
                | ((_mm256_movemask_epi8(br1) as u32 as u64) << 32);
            let mut struct_mask = brackets & !in_str;
            while struct_mask != 0 {
                let lane = struct_mask.trailing_zeros() as usize;
                struct_mask &= struct_mask - 1;
                let pos = i + lane;
                let b = bytes[pos];
                match b {
                    b'{' => {
                        if depth >= MAX_SCAN_DEPTH {
                            return None;
                        }
                        stack[depth] = b'}';
                        depth += 1;
                    }
                    b'[' => {
                        if depth >= MAX_SCAN_DEPTH {
                            return None;
                        }
                        stack[depth] = b']';
                        depth += 1;
                    }
                    b'}' | b']' => {
                        if stack[depth - 1] != b {
                            return None;
                        }
                        depth -= 1;
                        if depth == 0 {
                            return Some(pos);
                        }
                    }
                    _ => {
                        unreachable!("only '{{', '}}', '[', ']' match (b | 0x20) in {{0x7b, 0x7d}}")
                    }
                }
            }
        }
        i += 64;
    }

    scan_balanced_container_tail(
        bytes,
        i,
        stack,
        depth,
        prev_in_string != 0,
        prev_escaped != 0,
    )
}

#[inline]
fn scan_balanced_container(bytes: &[u8], start: usize, init_closer: u8) -> Option<usize> {
    #[cfg(target_arch = "x86_64")]
    if bytes.len().saturating_sub(start) >= 64 && raw_has_avx2() {
        // SAFETY: `raw_has_avx2()` confirmed AVX2 support.
        return unsafe { scan_balanced_container_avx2(bytes, start, init_closer) };
    }
    let mut stack = [0u8; MAX_SCAN_DEPTH];
    stack[0] = init_closer;
    scan_balanced_container_tail(bytes, start, stack, 1, false, false)
}

/// Scan a balanced JSON value starting at `pos` (already positioned on the first
/// non-whitespace byte of the value), returning the byte index immediately
/// after the value. Fails closed on syntax anomalies or nesting above
/// [`MAX_SCAN_DEPTH`].
fn skip_json_value(bytes: &[u8], pos: usize) -> Option<usize> {
    let first = *bytes.get(pos)?;
    match first {
        b'"' => skip_json_string(bytes, pos),
        b'{' | b'[' => {
            let closer = if first == b'{' { b'}' } else { b']' };
            scan_balanced_container(bytes, pos + 1, closer).map(|end| end + 1)
        }
        b't' | b'f' | b'n' | b'-' | b'0'..=b'9' => {
            let mut i = pos + 1;
            while i < bytes.len() {
                let b = bytes[i];
                if is_json_ws(b) || matches!(b, b',' | b'}' | b']') {
                    break;
                }
                i += 1;
            }
            Some(i)
        }
        _ => None,
    }
}

/// Return the trimmed byte length of the first `count` JSON elements inside
/// a non-empty trimmed array-inner slice `raw_inner` (`elem0, elem1, ...`).
/// Fails closed (`None`) unless `count > 0`, every element scans cleanly, and
/// a comma follows element `count - 1` (proving `raw_inner` has strictly more
/// than `count` elements).
fn raw_messages_prefix_end(raw_inner: &[u8], count: usize) -> Option<usize> {
    if count == 0 || raw_inner.is_empty() {
        return None;
    }
    let mut pos = skip_json_ws(raw_inner, 0);
    let mut elem_end = 0usize;
    for idx in 0..count {
        elem_end = skip_json_value(raw_inner, pos)?;
        let after = skip_json_ws(raw_inner, elem_end);
        if after >= raw_inner.len() || raw_inner[after] != b',' {
            return None;
        }
        if idx + 1 < count {
            pos = skip_json_ws(raw_inner, after + 1);
            if pos >= raw_inner.len() {
                return None;
            }
        }
    }
    (elem_end > 0 && elem_end < raw_inner.len()).then_some(elem_end)
}

/// Compute a post-element-0 session-partitioning anchor `(elem0_end, fp)` when
/// `raw_inner` starts with a `>= 64 B` element 0 followed by at least 64 bytes
/// of subsequent elements. Used when `head_fp` (`anchor_off = 0`) collides
/// across concurrent sessions sharing a leading system/developer/user message.
pub(super) fn post_first_element_anchor(raw_inner: &[u8]) -> Option<(usize, u64)> {
    if raw_inner.len() < 128 {
        return None;
    }
    let elem0_end = raw_messages_prefix_end(raw_inner, 1)?;
    if elem0_end >= 64
        && elem0_end
            .checked_add(64)
            .is_some_and(|e| e <= raw_inner.len())
    {
        Some((elem0_end, anchor_fp64(raw_inner, elem0_end)))
    } else {
        None
    }
}

/// Starting immediately after the comma following a matched `"messages"` prefix,
/// scan only the newly appended suffix elements to the matching closing `]` of
/// the `"messages"` array. Returns the index of the closing `]`.
fn scan_array_tail_close(bytes: &[u8], start: usize) -> Option<usize> {
    let first_non_ws = skip_json_ws(bytes, start);
    if first_non_ws >= bytes.len() || bytes[first_non_ws] == b']' {
        // Trailing comma (`[prefix, ]`) or EOF: fail closed to `serde_json`.
        return None;
    }
    let close = scan_balanced_container(bytes, first_non_ws, b']')?;
    let trimmed_end = trim_end_json_ws(bytes, close);
    if trimmed_end <= first_non_ws || bytes[trimmed_end - 1] == b',' {
        return None;
    }
    Some(close)
}

struct MatchedMessagesSpan {
    entry: Arc<RawMessagesEntry>,
    raw_inner_range: Range<usize>,
    suffix_range: Option<Range<usize>>,
}

struct SplicedChatBody {
    /// If `Some`, the spliced JSON shell with `"messages"` (and optionally
    /// `"tools"`) replaced by `[]`. If `None`, nothing was elided so callers
    /// parse `body` directly without an extra copy.
    shell_buf: Option<Vec<u8>>,
    matched_messages: Option<MatchedMessagesSpan>,
    /// Present when `"messages"` was not prematched, so Turn 1 with cached
    /// `"tools"` can still record `"messages"` without rescanning `body`.
    unmatched_messages_inner: Option<Range<usize>>,
    /// Full `[...]` byte span of `"messages"` (whether matched or unmatched).
    messages_val_range: Option<Range<usize>>,
    matched_tools: Option<Arc<RawToolsEntry>>,
    /// Full `[...]` byte span of a matched `"tools"` array.
    tools_val_range: Option<Range<usize>>,
    tools_elided: bool,
    unmatched_tools_range: Option<Range<usize>>,
    /// True if any top-level key stripped by `compact_shared_req` other than
    /// `"messages"` (or `"response_format"`) was seen, disabling shared
    /// controls-shell caching.
    has_disqualifying_key: bool,
}

#[inline]
fn is_controls_shell_disqualifying_key(key: &[u8]) -> bool {
    matches!(
        key,
        b"input" | b"images" | b"prompt" | b"instructions" | b"audio" | b"response_format"
    )
}

/// Build the compact wire shell obtained by replacing `messages_val_range` and
/// `tools_val_range` (whichever are present) with `[]`, preserving every other
/// top-level byte verbatim. Returns `None` if the resulting key exceeds
/// [`MAX_CONTROLS_SHELL_KEY_BYTES`].
fn build_controls_shell_bytes(
    body: &[u8],
    messages_val: Option<Range<usize>>,
    tools_val: Option<Range<usize>>,
) -> Option<Vec<u8>> {
    let mut spans: [Option<Range<usize>>; 2] = [None, None];
    let mut n = 0usize;
    if let Some(r) = messages_val {
        spans[n] = Some(r);
        n += 1;
    }
    if let Some(r) = tools_val {
        spans[n] = Some(r);
        n += 1;
    }
    if n == 2 && spans[0].as_ref().unwrap().start > spans[1].as_ref().unwrap().start {
        spans.swap(0, 1);
    }
    let mut removed = 0usize;
    for r in spans[..n].iter().flatten() {
        removed = removed.saturating_add(r.end.saturating_sub(r.start));
    }
    let out_len = body.len().saturating_sub(removed).saturating_add(n * 2);
    if out_len == 0 || out_len > MAX_CONTROLS_SHELL_KEY_BYTES {
        return None;
    }
    let mut out = Vec::with_capacity(out_len);
    let mut cursor = 0usize;
    for r in spans[..n].iter().flatten() {
        out.extend_from_slice(&body[cursor..r.start]);
        out.extend_from_slice(b"[]");
        cursor = r.end;
    }
    out.extend_from_slice(&body[cursor..]);
    Some(out)
}

/// Materialize `compact_shared_req(full_req, false)` from a spliced controls
/// shell (`"messages":[]`, `"tools":[]`) and an optional matched `RawToolsEntry`
/// without re-parsing `"messages"` or `"tools"` JSON text. When an earlier
/// cached controls shell already parsed the same `tools_id` (e.g. a prior turn
/// with a different `max_tokens`), reuse its parsed `"tools"` value instead of
/// running `serde_json::from_slice` on the raw tool JSON again.
fn materialize_compacted_controls_shell(
    controls_shell_bytes: &[u8],
    matched_tools: Option<&RawToolsEntry>,
    tools_donor: Option<&Value>,
) -> Option<Arc<Value>> {
    let mut req = parse_batch_json(controls_shell_bytes).ok()?;
    if let Some(tools_entry) = matched_tools {
        let tools_val = match tools_donor.and_then(|donor| donor.get("tools")) {
            Some(existing) if existing.is_array() => existing.clone(),
            _ => Value::Array(tools_entry.spec.tools_json()?.to_vec()),
        };
        let map = req.as_object_mut()?;
        let slot = map.get_mut("tools")?;
        *slot = tools_val;
    }
    Some(super::batch::compact_shared_req(req, false))
}

/// Top-level RFC 8259 scanner + splicer.
///
/// Replaces a matched `"messages"` array (and, when `allow_elide_tools` is
/// true, a matched `"tools"` array) with `[]` in `shell_buf` while preserving
/// every other top-level key byte-for-byte. Callers receive an explicit
/// [`ElidedBodyFields`] marker on [`RawAdmit::Admitted`] so downstream logging
/// never silently observes `[]` for elided fields.
///
/// Fails closed (`None`) on non-object roots, escaped top-level keys, duplicate
/// `"messages"` / `"tools"` keys, syntax anomalies, trailing commas, trailing
/// bytes, or when neither `"messages"` nor `"tools"` matches any cached entry.
fn scan_and_splice_chat_body(
    cache: &RawChatPrefixCache,
    body: &[u8],
    prompt_cache_id: u64,
    allow_elide_tools: bool,
) -> Option<SplicedChatBody> {
    let mut pos = skip_json_ws(body, 0);
    if body.get(pos) != Some(&b'{') {
        return None;
    }
    pos += 1;

    let mut shell_buf: Option<Vec<u8>> = None;
    let mut copy_from = 0usize;

    let mut seen_messages = false;
    let mut seen_tools = false;
    let mut matched_messages: Option<MatchedMessagesSpan> = None;
    let mut unmatched_messages_inner: Option<Range<usize>> = None;
    let mut messages_val_range: Option<Range<usize>> = None;
    let mut matched_tools: Option<Arc<RawToolsEntry>> = None;
    let mut tools_val_range: Option<Range<usize>> = None;
    let mut tools_elided = false;
    let mut unmatched_tools_range: Option<Range<usize>> = None;
    let mut has_disqualifying_key = false;

    pos = skip_json_ws(body, pos);
    if body.get(pos) == Some(&b'}') {
        return None;
    }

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

        if key == b"messages" {
            if seen_messages {
                return None;
            }
            seen_messages = true;
            if body[val_start] != b'[' {
                return None;
            }
            let inner_start = skip_json_ws(body, val_start + 1);
            let (cands, cand_count) = cache.message_candidates(body, inner_start, prompt_cache_id);
            let mut best: Option<Arc<RawMessagesEntry>> = None;
            for entry in cands.into_iter().take(cand_count).flatten() {
                let n = entry.raw_inner.len();
                if entry.raw_inner.matches(&body[inner_start..inner_start + n]) {
                    if let Some(counters) = entry.shared_system.as_deref() {
                        counters.bump();
                    }
                    best = Some(entry);
                    break;
                }
            }
            if let Some(entry) = best {
                let after_prefix = inner_start + entry.raw_inner.len();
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
                let buf = shell_buf.get_or_insert_with(|| Vec::with_capacity(512));
                buf.extend_from_slice(&body[copy_from..val_start]);
                buf.extend_from_slice(b"[]");
                copy_from = val_end;
                pos = val_end;
                messages_val_range = Some(val_start..val_end);
                matched_messages = Some(MatchedMessagesSpan {
                    entry,
                    raw_inner_range,
                    suffix_range,
                });
            } else {
                let val_end = skip_json_value(body, val_start)?;
                let inner_end = trim_end_json_ws(body, val_end - 1);
                if inner_end > inner_start {
                    unmatched_messages_inner = Some(inner_start..inner_end);
                }
                messages_val_range = Some(val_start..val_end);
                pos = val_end;
            }
        } else if key == b"tools" {
            if seen_tools {
                return None;
            }
            seen_tools = true;
            let mut hit: Option<Arc<RawToolsEntry>> = None;
            if body[val_start] == b'[' {
                let (cands, cand_count) = cache.tool_candidates(body, val_start);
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
                if allow_elide_tools {
                    let buf = shell_buf.get_or_insert_with(|| Vec::with_capacity(512));
                    buf.extend_from_slice(&body[copy_from..val_start]);
                    buf.extend_from_slice(b"[]");
                    copy_from = val_end;
                    tools_elided = true;
                }
                pos = val_end;
                tools_val_range = Some(val_start..val_end);
                matched_tools = Some(entry);
            } else {
                let val_end = skip_json_value(body, val_start)?;
                if body[val_start] == b'[' {
                    unmatched_tools_range = Some(val_start..val_end);
                }
                pos = val_end;
            }
        } else {
            if is_controls_shell_disqualifying_key(key) {
                has_disqualifying_key = true;
            }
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

    if matched_messages.is_none() && matched_tools.is_none() {
        return None;
    }
    if let Some(buf) = shell_buf.as_mut() {
        buf.extend_from_slice(&body[copy_from..]);
    }
    Some(SplicedChatBody {
        shell_buf,
        matched_messages,
        unmatched_messages_inner,
        messages_val_range,
        matched_tools,
        tools_val_range,
        tools_elided,
        unmatched_tools_range,
        has_disqualifying_key,
    })
}

struct ScannedChatSpans {
    messages_val: Option<Range<usize>>,
    messages_inner: Option<Range<usize>>,
    tools_range: Option<Range<usize>>,
    has_disqualifying_key: bool,
}

/// Pure top-level span finder used after a cold full parse succeeds so Turn 1
/// can populate [`RawChatPrefixCache`]. Fails closed (`None`) on any duplicate
/// or escaped top-level key or non-object syntax.
fn scan_chat_raw_spans(body: &[u8]) -> Option<ScannedChatSpans> {
    let mut pos = skip_json_ws(body, 0);
    if body.get(pos) != Some(&b'{') {
        return None;
    }
    pos = skip_json_ws(body, pos + 1);
    if body.get(pos) == Some(&b'}') {
        return None;
    }
    let mut messages_val: Option<Range<usize>> = None;
    let mut messages_inner: Option<Range<usize>> = None;
    let mut tools_range: Option<Range<usize>> = None;
    let mut seen_messages = false;
    let mut seen_tools = false;
    let mut has_disqualifying_key = false;

    loop {
        let (key, after_key) = scan_unescaped_key(body, pos)?;
        pos = skip_json_ws(body, after_key);
        if body.get(pos) != Some(&b':') {
            return None;
        }
        pos = skip_json_ws(body, pos + 1);
        let val_start = pos;
        let val_end = skip_json_value(body, val_start)?;
        if key == b"messages" {
            if seen_messages {
                return None;
            }
            seen_messages = true;
            if body[val_start] == b'[' && val_end >= val_start + 2 {
                messages_val = Some(val_start..val_end);
                let inner_start = skip_json_ws(body, val_start + 1);
                let inner_end = trim_end_json_ws(body, val_end - 1);
                if inner_end > inner_start {
                    messages_inner = Some(inner_start..inner_end);
                }
            }
        } else if key == b"tools" {
            if seen_tools {
                return None;
            }
            seen_tools = true;
            if body[val_start] == b'[' {
                tools_range = Some(val_start..val_end);
            }
        } else if is_controls_shell_disqualifying_key(key) {
            has_disqualifying_key = true;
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
    Some(ScannedChatSpans {
        messages_val,
        messages_inner,
        tools_range,
        has_disqualifying_key,
    })
}

/// Zero-DOM fingerprint of a cold `/v1/chat/completions` request's leading
/// message (`messages[0]`, `>= 512` bytes, followed by at least one more
/// message) plus optional `"tools"` array, for single-flight coalescing across
/// concurrent DP-EP background prep workers during a cold arrival storm.
pub(super) fn cold_chat_preamble_key(body: &[u8]) -> Option<u64> {
    const MIN_PREAMBLE_BYTES: usize = 512;
    let spans = scan_chat_raw_spans(body)?;
    let raw_inner = &body[spans.messages_inner?];
    let first_end = raw_messages_prefix_end(raw_inner, 1)?;
    if first_end < MIN_PREAMBLE_BYTES {
        return None;
    }
    let first_fp = xxhash_rust::xxh3::xxh3_64(&raw_inner[..first_end]);
    let tools_fp = spans
        .tools_range
        .map_or(0, |r| xxhash_rust::xxh3::xxh3_64(&body[r]));
    let mut mix = [0u8; 24];
    mix[..8].copy_from_slice(&first_fp.to_le_bytes());
    mix[8..16].copy_from_slice(&(first_end as u64).to_le_bytes());
    mix[16..24].copy_from_slice(&tools_fp.to_le_bytes());
    Some(xxhash_rust::xxh3::xxh3_64(&mix))
}

#[inline]
fn normalize_assistant_tool_str(raw: &str, normalise_replies: bool) -> &str {
    if !normalise_replies {
        return raw;
    }
    if raw == "." {
        ""
    } else {
        raw.strip_suffix("\n\n").unwrap_or(raw)
    }
}

fn raw_content_matches_converted(
    raw_content: Option<&Value>,
    converted: &str,
    is_dsml: bool,
    norm: bool,
) -> bool {
    match raw_content {
        None
        | Some(Value::Null)
        | Some(Value::Bool(_))
        | Some(Value::Number(_))
        | Some(Value::Object(_)) => converted.is_empty(),
        Some(Value::String(s)) => normalize_assistant_tool_str(s.as_str(), norm) == converted,
        Some(Value::Array(parts)) => {
            if parts.is_empty() {
                return converted.is_empty();
            }
            if parts.len() == 1 {
                let text = if is_dsml {
                    if !matches!(
                        parts[0].get("type").and_then(Value::as_str),
                        Some("text" | "input_text" | "output_text")
                    ) {
                        return false;
                    }
                    let Some(t) = parts[0].get("text").and_then(Value::as_str) else {
                        return false;
                    };
                    t
                } else {
                    parts[0].get("text").and_then(Value::as_str).unwrap_or("")
                };
                return normalize_assistant_tool_str(text, norm) == converted;
            }
            let sep = if is_dsml { "\n\n" } else { "" };
            let mut joined = String::new();
            for (idx, part) in parts.iter().enumerate() {
                if idx > 0 && !sep.is_empty() {
                    joined.push_str(sep);
                }
                if is_dsml {
                    if !matches!(
                        part.get("type").and_then(Value::as_str),
                        Some("text" | "input_text" | "output_text")
                    ) {
                        return false;
                    }
                    let Some(t) = part.get("text").and_then(Value::as_str) else {
                        return false;
                    };
                    joined.push_str(t);
                } else if let Some(t) = part.get("text").and_then(Value::as_str) {
                    joined.push_str(t);
                }
            }
            normalize_assistant_tool_str(&joined, norm) == converted
        }
    }
}

/// Structurally verify that every converted [`ember_core::Message`] was derived
/// 1:1 from the corresponding raw JSON message (same count, role, content,
/// reasoning, tool_call_id, and tool_call `(id, name)` list, with no dropped
/// message paired with a synthetic insertion, no preamble/policy rewrite, no
/// `function_call`, and for DSML no `"developer"` fold).
pub(super) fn raw_messages_structurally_aligned(
    raw_list: &[Value],
    converted: &[ember_core::Message],
    is_dsml: bool,
    normalise_replies: bool,
) -> bool {
    if raw_list.is_empty() || raw_list.len() != converted.len() {
        return false;
    }
    for (raw, msg) in raw_list.iter().zip(converted.iter()) {
        let Some(obj) = raw.as_object() else {
            return false;
        };
        if obj.get("function_call").is_some_and(|v| !v.is_null()) {
            return false;
        }
        let raw_role = obj.get("role").and_then(Value::as_str).unwrap_or("user");
        if is_dsml && raw_role == "developer" {
            return false;
        }
        if msg.role != raw_role {
            return false;
        }
        let raw_tcid = obj.get("tool_call_id").and_then(Value::as_str);
        if msg.tool_call_id.as_deref() != raw_tcid {
            return false;
        }
        let raw_reasoning = if raw_role == "assistant" {
            ["reasoning_content", "thinking", "reasoning"]
                .into_iter()
                .find_map(|key| obj.get(key).filter(|v| !v.is_null()))
        } else {
            obj.get("reasoning_content").filter(|v| !v.is_null())
        };
        match raw_reasoning {
            None => {
                if msg.reasoning.is_some() {
                    return false;
                }
            }
            Some(Value::String(s)) => {
                if msg.reasoning.as_deref() != Some(s.as_str()) {
                    return false;
                }
            }
            Some(_) => return false,
        }
        match obj.get("tool_calls").filter(|v| !v.is_null()) {
            None => {
                if !msg.tool_calls.is_empty() {
                    return false;
                }
            }
            Some(Value::Array(calls)) => {
                if calls.len() != msg.tool_calls.len() {
                    return false;
                }
                for (rc, mc) in calls.iter().zip(msg.tool_calls.iter()) {
                    let Some(rc_obj) = rc.as_object() else {
                        return false;
                    };
                    if rc_obj.get("id").and_then(Value::as_str) != mc.id.as_deref() {
                        return false;
                    }
                    let rc_name = rc_obj
                        .get("function")
                        .and_then(|f| f.get("name"))
                        .and_then(Value::as_str);
                    if rc_name != Some(mc.name.as_str()) {
                        return false;
                    }
                }
            }
            Some(_) => return false,
        }
        let norm = normalise_replies && msg.role == "assistant" && !msg.tool_calls.is_empty();
        if !raw_content_matches_converted(obj.get("content"), &msg.content, is_dsml, norm) {
            return false;
        }
        // Reject a synthetic fallback `Message::user("")` synthesized when an
        // empty raw message was dropped: it would match `raw` structurally on
        // Turn 1 yet disappear once Turn 2 appends a real message.
        let kept_without_fallback = !msg.content.is_empty()
            || !msg.tool_calls.is_empty()
            || msg.role == "tool"
            || (is_dsml && msg.role == "assistant")
            || msg.reasoning.is_some();
        if !kept_without_fallback {
            return false;
        }
    }
    true
}

fn record_continued_messages_entry(
    cache: &RawChatPrefixCache,
    body: &[u8],
    parent_entry: Arc<RawMessagesEntry>,
    raw_inner_range: Range<usize>,
    new_tool_call_ids: Vec<Box<str>>,
    msg_count: usize,
    prompt_cache_id: u64,
    render: RawRenderHandle,
) {
    let raw_inner = &body[raw_inner_range];
    let parent_id = parent_entry.id;
    let parent_len = parent_entry.raw_inner.len();
    let head_fp = if parent_len >= 64 {
        parent_entry.head_fp
    } else {
        head_fp64(raw_inner)
    };
    let tail_fp = tail_fp64(raw_inner);
    let parent_is_shared_system = parent_entry.shared_system.is_some();
    let preferred_anchor = if parent_entry.anchor_off > 0 && parent_entry.anchor_off != SHORT_ANCHOR
    {
        Some((parent_entry.anchor_off, parent_entry.anchor_fp))
    } else if parent_is_shared_system
        && parent_len > 0
        && parent_len
            .checked_add(64)
            .is_some_and(|e| e <= raw_inner.len())
    {
        Some((parent_len, anchor_fp64(raw_inner, parent_len)))
    } else {
        None
    };
    let extended_prefix = parent_entry.raw_inner.extended(&raw_inner[parent_len..]);
    let parent_seen = Arc::clone(&parent_entry.seen_tool_call_ids);
    // Drop `parent_entry` before taking the cache write lock so removing
    // `parent_id` leaves `seen_tool_call_ids` uniquely owned (`Arc::make_mut`
    // avoids cloning the HashSet).
    drop(parent_entry);
    cache.record_messages_continued(
        parent_id,
        parent_seen,
        new_tool_call_ids,
        extended_prefix,
        raw_inner,
        head_fp,
        tail_fp,
        preferred_anchor,
        msg_count,
        prompt_cache_id,
        render,
        !parent_is_shared_system,
    );
}

fn parse_matched_suffix_msgs(
    body: &[u8],
    matched_messages: Option<&MatchedMessagesSpan>,
) -> Option<Vec<Value>> {
    match matched_messages.and_then(|m| m.suffix_range.as_ref()) {
        Some(range) => {
            let mut suffix_buf = Vec::with_capacity((range.end - range.start) + 2);
            suffix_buf.push(b'[');
            suffix_buf.extend_from_slice(&body[range.clone()]);
            suffix_buf.push(b']');
            let parsed: Vec<Value> = serde_json::from_slice(&suffix_buf).ok()?;
            if parsed.is_empty() {
                return None;
            }
            Some(parsed)
        }
        None => Some(Vec::new()),
    }
}

/// Attempt to admit a raw UTF-8/JSON `POST /v1/chat/completions` body directly
/// through [`RawChatPrefixCache`] without parsing historical `messages` (or,
/// when `allow_elide_tools` is true, cached `tools`) into a JSON DOM.
///
/// Always fails closed (`RawAdmit::Fallback`) when capture/request logging
/// requires the full payload (`keep_payload`), the frontend is non-native, the
/// cache is cold, or any syntax/semantic edge case disagrees.
#[allow(clippy::too_many_arguments)]
pub(crate) fn admit_chat_raw_bytes<C: ChatInputContext>(
    serving: &C,
    tokenizer: &ember_core::Tokenizer,
    headers: &str,
    body: &[u8],
    path: &str,
    keep_payload: bool,
    allow_elide_tools: bool,
) -> RawAdmit {
    if keep_payload
        || !serving.chat().is_native()
        || super::continuations::raw_body_mentions_continuation_id(body)
    {
        return RawAdmit::Fallback;
    }
    let cache = serving.raw_body_cache();
    if !cache.is_populated() {
        return RawAdmit::Fallback;
    }
    let prompt_cache_id = serving
        .prompt_tokens()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .id();
    let Some(spliced) = scan_and_splice_chat_body(cache, body, prompt_cache_id, allow_elide_tools)
    else {
        return RawAdmit::Fallback;
    };

    let req: Value = match spliced.shell_buf.as_deref() {
        Some(buf) => match parse_batch_json(buf) {
            Ok(v) => v,
            Err(_) => return RawAdmit::Fallback,
        },
        None => match parse_batch_json(body) {
            Ok(v) => v,
            Err(_) => return RawAdmit::Fallback,
        },
    };
    if requests_stream_resume(headers, &req) {
        return RawAdmit::StreamResume;
    }
    // If `"tools"` was elided from `req` and the caller explicitly set
    // `tool_choice: "none"`, `input.native` will be `None` so downstream
    // `RequestShape` logging would not recover `tools_declared` from
    // `native.declared_tools`; fall back to full parsing for this rare case.
    if spliced.tools_elided && req.get("tool_choice").and_then(Value::as_str) == Some("none") {
        return RawAdmit::Fallback;
    }

    let Some(suffix_msgs) = parse_matched_suffix_msgs(body, spliced.matched_messages.as_ref())
    else {
        return RawAdmit::Fallback;
    };

    let elided = ElidedBodyFields {
        messages: spliced.matched_messages.is_some(),
        tools_declared: spliced.tools_elided.then(|| {
            spliced
                .matched_tools
                .as_ref()
                .expect("tools_elided implies matched_tools")
                .spec
                .declared_len()
        }),
    };
    let parent_msg_meta = spliced.matched_messages.as_ref().map(|m| {
        (
            Arc::clone(&m.entry),
            m.raw_inner_range.clone(),
            m.suffix_range.is_some(),
        )
    });
    let matched_tool_id = spliced.matched_tools.as_ref().map(|t| t.id);

    let prematched = PrematchedChatRaw {
        messages: spliced.matched_messages.map(|m| PrematchedMessages {
            prefix_len: m.entry.msg_count,
            suffix: suffix_msgs,
            seen_tool_call_ids: Arc::clone(&m.entry.seen_tool_call_ids),
            render: m.entry.render.clone(),
        }),
        tools: spliced.matched_tools.map(|t| Arc::clone(&t.spec)),
        tools_elided: spliced.tools_elided,
    };

    let outcome = chat_input_with_raw(serving, tokenizer, &req, path, Some(&prematched), true);
    // Drop `prematched` before mutating cache entries so `Arc::make_mut` on
    // `seen_tool_call_ids` sees strong count 1 when uncontended.
    drop(prematched);

    let (input, mut hint) = match outcome {
        Ok(ChatInputRawOutcome::Admitted(input, hint)) => (input, hint),
        Ok(ChatInputRawOutcome::Fallback) => return RawAdmit::Fallback,
        Err(error) => return RawAdmit::Rejected(error),
    };

    // `chat_input_with_raw` already returned `Fallback` before touching
    // `PromptTokenCache` whenever `tools_elided && native_format.is_none()`.
    debug_assert!(!(spliced.tools_elided && input.native.is_none()));

    if let Err(refusal) = ember_core::grammar_schema::validate_raw_request_schema_bounds(&req, body)
    {
        return RawAdmit::Rejected(anyhow::Error::new(
            crate::grammar_serve::GrammarRefusal::unsupported_schema(&refusal),
        ));
    }

    // Record / extend cache state after successful admission.
    if !input.has_grammar() && input.images.is_empty() && input.audio.is_none() {
        if let Some((parent_entry, raw_inner_range, had_suffix)) = parent_msg_meta {
            if had_suffix {
                if let Some(hint) = hint.as_mut() {
                    if let Some(render) = hint.render.take() {
                        record_continued_messages_entry(
                            cache,
                            body,
                            parent_entry,
                            raw_inner_range,
                            std::mem::take(&mut hint.new_tool_call_ids),
                            hint.msg_count,
                            hint.prompt_cache_id,
                            render,
                        );
                    }
                }
            } else {
                let parent_id = parent_entry.id;
                drop(parent_entry);
                cache.touch_mru(Some(parent_id), matched_tool_id);
            }
        } else if let (Some(inner_range), Some(hint)) =
            (spliced.unmatched_messages_inner, hint.as_mut())
        {
            if let (Some(render), Some(raw_list)) = (
                hint.render.take(),
                req.get("messages").and_then(Value::as_array),
            ) {
                if !raw_list.is_empty() && raw_list.len() == hint.msg_count {
                    let seen = collect_tool_call_ids(raw_list);
                    cache.record_messages_full(
                        &body[inner_range],
                        hint.msg_count,
                        hint.prompt_cache_id,
                        seen,
                        render,
                        hint.system_render.take(),
                    );
                }
            }
            cache.touch_mru(None, matched_tool_id);
        }

        if let (Some(tools_range), Some(draft)) = (
            spliced.unmatched_tools_range,
            hint.and_then(|h| h.tools_draft),
        ) {
            cache.record_tools_draft(&body[tools_range], draft);
        }
    }

    RawAdmit::Admitted { req, input, elided }
}

/// Shared-`Arc<Value>` variant of [`admit_chat_raw_bytes`] for multi-rank TP4
/// and DP4-EP4 batch lanes (`SharedBatchPrep.req` / `BatchLane.req`).
///
/// Reuses cached compacted `(controls_shell, tools_id) -> Arc<Value>` entries
/// (with `"messages"` already stripped and `"tools"` retained in its exact wire
/// key position) so returning turns skip parsing the entire 15–30 KiB `"tools"`
/// JSON array and controls shell, and cold Turn-0 sibling sessions sharing a
/// cached tool menu skip parsing `"tools"` as well.
#[allow(clippy::too_many_arguments)]
pub(crate) fn admit_chat_raw_bytes_shared<C: ChatInputContext>(
    serving: &C,
    tokenizer: &ember_core::Tokenizer,
    headers: &str,
    body: &[u8],
    path: &str,
    keep_payload: bool,
) -> RawAdmitShared {
    #[cfg(test)]
    super::dp_ep_prep::record_test_admit_chat_raw_call();
    if keep_payload
        || !serving.chat().is_native()
        || super::continuations::raw_body_mentions_continuation_id(body)
    {
        return RawAdmitShared::Fallback;
    }
    let cache = serving.raw_body_cache();
    if !cache.is_populated() {
        return RawAdmitShared::Fallback;
    }
    let prompt_cache_id = serving
        .prompt_tokens()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .id();
    let Some(spliced) = scan_and_splice_chat_body(cache, body, prompt_cache_id, true) else {
        return RawAdmitShared::Fallback;
    };
    if spliced.has_disqualifying_key || spliced.messages_val_range.is_none() {
        return RawAdmitShared::Fallback;
    }
    let matched_tool_id = spliced.matched_tools.as_ref().map_or(0, |t| t.id);

    // Path A: returning turn with matched `messages` and no uncached `tools`.
    // `spliced.shell_buf` already has `"messages":[]` and `"tools":[]` spliced.
    if spliced.matched_messages.is_some() && spliced.unmatched_tools_range.is_none() {
        let Some(controls_shell_bytes) = spliced.shell_buf.as_deref() else {
            return RawAdmitShared::Fallback;
        };
        let shell_fp = xxhash_rust::xxh3::xxh3_64(controls_shell_bytes);
        let (shared_req, is_stream, shell_was_hit) =
            match cache.lookup_controls_shell(controls_shell_bytes, shell_fp, matched_tool_id) {
                ControlsShellLookup::Hit(req, is_stream) => (req, is_stream, true),
                ControlsShellLookup::ToolsDonor(donor) => {
                    let Some(req) = materialize_compacted_controls_shell(
                        controls_shell_bytes,
                        spliced.matched_tools.as_deref(),
                        Some(donor.as_ref()),
                    ) else {
                        return RawAdmitShared::Fallback;
                    };
                    let is_stream = req.get("stream").and_then(Value::as_bool).unwrap_or(false);
                    (req, is_stream, false)
                }
                ControlsShellLookup::Miss => {
                    let Some(req) = materialize_compacted_controls_shell(
                        controls_shell_bytes,
                        spliced.matched_tools.as_deref(),
                        None,
                    ) else {
                        return RawAdmitShared::Fallback;
                    };
                    let is_stream = req.get("stream").and_then(Value::as_bool).unwrap_or(false);
                    (req, is_stream, false)
                }
            };
        if is_stream && requests_stream_resume(headers, &shared_req) {
            return RawAdmitShared::StreamResume;
        }
        let Some(suffix_msgs) = parse_matched_suffix_msgs(body, spliced.matched_messages.as_ref())
        else {
            return RawAdmitShared::Fallback;
        };
        let elided = ElidedBodyFields {
            messages: true,
            tools_declared: None,
        };
        let parent_msg_meta = spliced.matched_messages.as_ref().map(|m| {
            (
                Arc::clone(&m.entry),
                m.raw_inner_range.clone(),
                m.suffix_range.is_some(),
            )
        });
        let prematched = PrematchedChatRaw {
            messages: spliced.matched_messages.map(|m| PrematchedMessages {
                prefix_len: m.entry.msg_count,
                suffix: suffix_msgs,
                seen_tool_call_ids: Arc::clone(&m.entry.seen_tool_call_ids),
                render: m.entry.render.clone(),
            }),
            tools: spliced.matched_tools.map(|t| Arc::clone(&t.spec)),
            // `shared_req` retains `"tools"` intact in exact wire key order.
            tools_elided: false,
        };
        let outcome = chat_input_with_raw(
            serving,
            tokenizer,
            &shared_req,
            path,
            Some(&prematched),
            true,
        );
        drop(prematched);
        let (input, mut hint) = match outcome {
            Ok(ChatInputRawOutcome::Admitted(input, hint)) => (input, hint),
            Ok(ChatInputRawOutcome::Fallback) => return RawAdmitShared::Fallback,
            Err(error) => return RawAdmitShared::Rejected(error),
        };
        if input.has_grammar() {
            return RawAdmitShared::Fallback;
        }
        if input.images.is_empty() && input.audio.is_none() {
            if !shell_was_hit {
                cache.record_controls_shell(
                    controls_shell_bytes,
                    shell_fp,
                    matched_tool_id,
                    Arc::clone(&shared_req),
                );
            }
            if let Some((parent_entry, raw_inner_range, had_suffix)) = parent_msg_meta {
                if had_suffix {
                    if let Some(hint) = hint.as_mut() {
                        if let Some(render) = hint.render.take() {
                            record_continued_messages_entry(
                                cache,
                                body,
                                parent_entry,
                                raw_inner_range,
                                std::mem::take(&mut hint.new_tool_call_ids),
                                hint.msg_count,
                                hint.prompt_cache_id,
                                render,
                            );
                        }
                    }
                } else {
                    let parent_id = parent_entry.id;
                    drop(parent_entry);
                    cache.touch_mru(
                        Some(parent_id),
                        (matched_tool_id != 0).then_some(matched_tool_id),
                    );
                }
            }
        }
        return RawAdmitShared::Admitted {
            req: shared_req,
            input,
            elided,
        };
    }

    // Path B: cold `messages` with a cached `tools` array (e.g. sibling Turn-0
    // sessions sharing one agent tool menu). `spliced.shell_buf` has ONLY
    // `"tools":[]` spliced so `serde_json` skips parsing the 15–30 KiB tool
    // schemas, while the returned `shared_req` comes from `controls_shells`
    // with `"tools"` intact and `"messages"` removed.
    if spliced.matched_messages.is_none() && spliced.matched_tools.is_some() {
        let Some(parse_buf) = spliced.shell_buf.as_deref() else {
            return RawAdmitShared::Fallback;
        };
        let Some(controls_shell_bytes) = build_controls_shell_bytes(
            body,
            spliced.messages_val_range.clone(),
            spliced.tools_val_range.clone(),
        ) else {
            return RawAdmitShared::Fallback;
        };
        let req_with_msgs = match parse_batch_json(parse_buf) {
            Ok(v) => v,
            Err(_) => return RawAdmitShared::Fallback,
        };
        if requests_stream_resume(headers, &req_with_msgs) {
            return RawAdmitShared::StreamResume;
        }
        if req_with_msgs.get("tool_choice").and_then(Value::as_str) == Some("none") {
            return RawAdmitShared::Fallback;
        }
        let prematched = PrematchedChatRaw {
            messages: None,
            tools: spliced.matched_tools.as_ref().map(|t| Arc::clone(&t.spec)),
            tools_elided: true,
        };
        let outcome = chat_input_with_raw(
            serving,
            tokenizer,
            &req_with_msgs,
            path,
            Some(&prematched),
            true,
        );
        drop(prematched);
        let (input, hint) = match outcome {
            Ok(ChatInputRawOutcome::Admitted(input, hint)) => (input, hint),
            Ok(ChatInputRawOutcome::Fallback) => return RawAdmitShared::Fallback,
            Err(error) => return RawAdmitShared::Rejected(error),
        };
        if input.has_grammar() {
            return RawAdmitShared::Fallback;
        }
        let shell_fp = xxhash_rust::xxh3::xxh3_64(&controls_shell_bytes);
        let shared_req =
            match cache.lookup_controls_shell(&controls_shell_bytes, shell_fp, matched_tool_id) {
                ControlsShellLookup::Hit(req, _) => req,
                other => {
                    let donor = match other {
                        ControlsShellLookup::ToolsDonor(d) => Some(d),
                        _ => None,
                    };
                    let Some(req) = materialize_compacted_controls_shell(
                        &controls_shell_bytes,
                        spliced.matched_tools.as_deref(),
                        donor.as_deref(),
                    ) else {
                        return RawAdmitShared::Fallback;
                    };
                    if input.images.is_empty() && input.audio.is_none() {
                        cache.record_controls_shell(
                            &controls_shell_bytes,
                            shell_fp,
                            matched_tool_id,
                            Arc::clone(&req),
                        );
                    }
                    req
                }
            };
        if input.images.is_empty() && input.audio.is_none() {
            if let (Some(inner_range), Some(hint)) =
                (spliced.unmatched_messages_inner, hint.as_ref())
            {
                if let (Some(render), Some(raw_list)) = (
                    hint.render.clone(),
                    req_with_msgs.get("messages").and_then(Value::as_array),
                ) {
                    if !raw_list.is_empty() && raw_list.len() == hint.msg_count {
                        let seen = collect_tool_call_ids(raw_list);
                        cache.record_messages_full(
                            &body[inner_range],
                            hint.msg_count,
                            hint.prompt_cache_id,
                            seen,
                            render,
                            hint.system_render.clone(),
                        );
                    }
                }
            }
            cache.touch_mru(None, Some(matched_tool_id));
        }
        return RawAdmitShared::Admitted {
            req: shared_req,
            input,
            elided: ElidedBodyFields {
                messages: false,
                tools_declared: None,
            },
        };
    }

    // Path C: matched `messages` paired with a newly changed uncached `tools`
    // array. Keep `tools` intact in `req`, validate exact numeric schema bounds
    // before caching, and compact into `Arc<Value>`.
    let Some(shell_buf) = spliced.shell_buf.as_deref() else {
        return RawAdmitShared::Fallback;
    };
    let req = match parse_batch_json(shell_buf) {
        Ok(v) => v,
        Err(_) => return RawAdmitShared::Fallback,
    };
    if requests_stream_resume(headers, &req) {
        return RawAdmitShared::StreamResume;
    }
    let Some(suffix_msgs) = parse_matched_suffix_msgs(body, spliced.matched_messages.as_ref())
    else {
        return RawAdmitShared::Fallback;
    };
    let parent_msg_meta = spliced.matched_messages.as_ref().map(|m| {
        (
            Arc::clone(&m.entry),
            m.raw_inner_range.clone(),
            m.suffix_range.is_some(),
        )
    });
    let prematched = PrematchedChatRaw {
        messages: spliced.matched_messages.map(|m| PrematchedMessages {
            prefix_len: m.entry.msg_count,
            suffix: suffix_msgs,
            seen_tool_call_ids: Arc::clone(&m.entry.seen_tool_call_ids),
            render: m.entry.render.clone(),
        }),
        tools: None,
        tools_elided: false,
    };
    let outcome = chat_input_with_raw(serving, tokenizer, &req, path, Some(&prematched), true);
    drop(prematched);
    let (input, mut hint) = match outcome {
        Ok(ChatInputRawOutcome::Admitted(input, hint)) => (input, hint),
        Ok(ChatInputRawOutcome::Fallback) => return RawAdmitShared::Fallback,
        Err(error) => return RawAdmitShared::Rejected(error),
    };
    if let Err(refusal) = ember_core::grammar_schema::validate_raw_request_schema_bounds(&req, body)
    {
        return RawAdmitShared::Rejected(anyhow::Error::new(
            crate::grammar_serve::GrammarRefusal::unsupported_schema(&refusal),
        ));
    }
    let shared_req = super::batch::compact_shared_req(req, input.has_grammar());
    if !input.has_grammar() && input.images.is_empty() && input.audio.is_none() {
        let new_tools_id = match (
            spliced.unmatched_tools_range.clone(),
            hint.as_mut().and_then(|h| h.tools_draft.take()),
        ) {
            (Some(tools_range), Some(draft)) => cache.record_tools_draft(&body[tools_range], draft),
            _ => None,
        };
        if let Some(tid) = new_tools_id {
            if let Some(controls_shell_bytes) = build_controls_shell_bytes(
                body,
                spliced.messages_val_range,
                spliced.unmatched_tools_range,
            ) {
                let shell_fp = xxhash_rust::xxh3::xxh3_64(&controls_shell_bytes);
                cache.record_controls_shell(
                    &controls_shell_bytes,
                    shell_fp,
                    tid,
                    Arc::clone(&shared_req),
                );
            }
        }
        if let Some((parent_entry, raw_inner_range, had_suffix)) = parent_msg_meta {
            if had_suffix {
                if let Some(hint) = hint.as_mut() {
                    if let Some(render) = hint.render.take() {
                        record_continued_messages_entry(
                            cache,
                            body,
                            parent_entry,
                            raw_inner_range,
                            std::mem::take(&mut hint.new_tool_call_ids),
                            hint.msg_count,
                            hint.prompt_cache_id,
                            render,
                        );
                    }
                }
            } else {
                let parent_id = parent_entry.id;
                drop(parent_entry);
                cache.touch_mru(Some(parent_id), new_tools_id);
            }
        }
    }
    RawAdmitShared::Admitted {
        req: shared_req,
        input,
        elided: ElidedBodyFields {
            messages: true,
            tools_declared: None,
        },
    }
}

/// Populate [`RawChatPrefixCache`] after a full fallback `parse_batch_json` +
/// `chat_input_with_raw(..., None, true)` succeeded on a native chat request.
pub(crate) fn record_chat_raw_body_from_full(
    cache: &RawChatPrefixCache,
    body: &[u8],
    req: &Value,
    hint: &RawRecordHint,
    input: &ChatInput,
    keep_payload: bool,
) {
    if keep_payload || input.has_grammar() || !input.images.is_empty() || input.audio.is_some() {
        return;
    }
    if hint.render.is_none() && hint.tools_draft.is_none() {
        return;
    }
    let Some(spans) = scan_chat_raw_spans(body) else {
        return;
    };
    if let (Some(inner_range), Some(render), Some(raw_list)) = (
        spans.messages_inner,
        hint.render.clone(),
        req.get("messages").and_then(Value::as_array),
    ) {
        if !raw_list.is_empty() && raw_list.len() == hint.msg_count {
            let seen = collect_tool_call_ids(raw_list);
            cache.record_messages_full(
                &body[inner_range],
                hint.msg_count,
                hint.prompt_cache_id,
                seen,
                render,
                hint.system_render.clone(),
            );
        }
    }
    if let (Some(tr), Some(draft)) = (spans.tools_range, hint.tools_draft.clone()) {
        cache.record_tools_draft(&body[tr], draft);
    }
}

/// Populate [`RawChatPrefixCache`] (including the shared compacted controls+tools
/// shell cache) from a cold full fallback admission and return the compacted
/// `Arc<Value>` for `SharedBatchPrep.req` / `BatchLane.req` with zero extra
/// cloning of `"tools"`.
pub(crate) fn record_chat_raw_body_and_compact(
    cache: &RawChatPrefixCache,
    body: &[u8],
    req: Value,
    hint: Option<&RawRecordHint>,
    input: &ChatInput,
    keep_payload: bool,
) -> Arc<Value> {
    let can_cache =
        !keep_payload && !input.has_grammar() && input.images.is_empty() && input.audio.is_none();
    let Some(hint) = hint.filter(|h| can_cache && (h.render.is_some() || h.tools_draft.is_some()))
    else {
        return super::batch::compact_shared_req(req, keep_payload || input.has_grammar());
    };
    let spans = scan_chat_raw_spans(body);
    let mut tools_id: Option<u64> = None;
    if let Some(spans) = spans.as_ref() {
        if let (Some(inner_range), Some(render), Some(raw_list)) = (
            spans.messages_inner.clone(),
            hint.render.clone(),
            req.get("messages").and_then(Value::as_array),
        ) {
            if !raw_list.is_empty() && raw_list.len() == hint.msg_count {
                let seen = collect_tool_call_ids(raw_list);
                cache.record_messages_full(
                    &body[inner_range],
                    hint.msg_count,
                    hint.prompt_cache_id,
                    seen,
                    render,
                    hint.system_render.clone(),
                );
            }
        }
        if let (Some(tr), Some(draft)) = (spans.tools_range.clone(), hint.tools_draft.clone()) {
            tools_id = cache.record_tools_draft(&body[tr], draft);
        }
    }
    let shared_req = super::batch::compact_shared_req(req, false);
    if let Some(spans) = spans {
        let tools_ok = spans.tools_range.is_none() || tools_id.is_some();
        if !spans.has_disqualifying_key && spans.messages_val.is_some() && tools_ok {
            if let Some(shell_bytes) =
                build_controls_shell_bytes(body, spans.messages_val, spans.tools_range)
            {
                let shell_fp = xxhash_rust::xxh3::xxh3_64(&shell_bytes);
                cache.record_controls_shell(
                    &shell_bytes,
                    shell_fp,
                    tools_id.unwrap_or(0),
                    Arc::clone(&shared_req),
                );
            }
        }
    }
    shared_req
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod simd_tests {
    use super::*;

    fn scan_unescaped_key_scalar(bytes: &[u8], pos: usize) -> Option<(&[u8], usize)> {
        if bytes.get(pos) != Some(&b'"') {
            return None;
        }
        let start = pos + 1;
        let mut i = start;
        while i < bytes.len() {
            let b = bytes[i];
            if b == b'"' {
                return Some((&bytes[start..i], i + 1));
            }
            if b == b'\\' || b < 0x20 {
                return None;
            }
            i += 1;
        }
        None
    }

    fn skip_json_string_scalar(bytes: &[u8], pos: usize) -> Option<usize> {
        if bytes.get(pos) != Some(&b'"') {
            return None;
        }
        skip_json_string_tail_scalar(bytes, pos + 1)
    }

    fn skip_json_value_scalar(bytes: &[u8], pos: usize) -> Option<usize> {
        let first = *bytes.get(pos)?;
        match first {
            b'"' => skip_json_string_scalar(bytes, pos),
            b'{' | b'[' => {
                let mut stack = [0u8; MAX_SCAN_DEPTH];
                stack[0] = if first == b'{' { b'}' } else { b']' };
                let mut depth = 1usize;
                let mut i = pos + 1;
                while i < bytes.len() {
                    let b = bytes[i];
                    match b {
                        b'"' => {
                            i = skip_json_string_scalar(bytes, i)?;
                            continue;
                        }
                        b'{' => {
                            if depth >= MAX_SCAN_DEPTH {
                                return None;
                            }
                            stack[depth] = b'}';
                            depth += 1;
                        }
                        b'[' => {
                            if depth >= MAX_SCAN_DEPTH {
                                return None;
                            }
                            stack[depth] = b']';
                            depth += 1;
                        }
                        b'}' | b']' => {
                            if depth == 0 || stack[depth - 1] != b {
                                return None;
                            }
                            depth -= 1;
                            if depth == 0 {
                                return Some(i + 1);
                            }
                        }
                        _ => {}
                    }
                    i += 1;
                }
                None
            }
            b't' | b'f' | b'n' | b'-' | b'0'..=b'9' => {
                let mut i = pos + 1;
                while i < bytes.len() {
                    let b = bytes[i];
                    if is_json_ws(b) || matches!(b, b',' | b'}' | b']') {
                        break;
                    }
                    i += 1;
                }
                Some(i)
            }
            _ => None,
        }
    }

    fn scan_array_tail_close_scalar(bytes: &[u8], start: usize) -> Option<usize> {
        let first_non_ws = skip_json_ws(bytes, start);
        if first_non_ws >= bytes.len() || bytes[first_non_ws] == b']' {
            return None;
        }
        let mut stack = [0u8; MAX_SCAN_DEPTH];
        stack[0] = b']';
        let mut depth = 1usize;
        let mut i = first_non_ws;
        while i < bytes.len() {
            let b = bytes[i];
            match b {
                b'"' => {
                    i = skip_json_string_scalar(bytes, i)?;
                    continue;
                }
                b'{' => {
                    if depth >= MAX_SCAN_DEPTH {
                        return None;
                    }
                    stack[depth] = b'}';
                    depth += 1;
                }
                b'[' => {
                    if depth >= MAX_SCAN_DEPTH {
                        return None;
                    }
                    stack[depth] = b']';
                    depth += 1;
                }
                b'}' | b']' => {
                    if depth == 0 || stack[depth - 1] != b {
                        return None;
                    }
                    depth -= 1;
                    if depth == 0 {
                        let trimmed_end = trim_end_json_ws(bytes, i);
                        if trimmed_end <= first_non_ws || bytes[trimmed_end - 1] == b',' {
                            return None;
                        }
                        return Some(i);
                    }
                }
                _ => {}
            }
            i += 1;
        }
        None
    }

    #[test]
    fn compute_escaped_non_bs_matches_scalar_state_machine_across_boundaries() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next_u64 = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };

        // Test extreme masks (all zeros, all ones, alternating, single-bit at 0/62/63)
        // plus 20,000 random masks chained across multi-chunk boundaries.
        let specials = [
            0u64,
            1,
            2,
            3,
            7,
            0x5555_5555_5555_5555,
            0xAAAA_AAAA_AAAA_AAAA,
            1u64 << 62,
            1u64 << 63,
            3u64 << 62,
            u64::MAX,
            u64::MAX - 1,
            u64::MAX >> 1,
        ];
        for &init_prev in &[0u64, 1u64] {
            for &bs in &specials {
                let mut fast_prev = init_prev;
                let fast_mask = compute_escaped_non_bs(bs, &mut fast_prev);

                let mut esc = init_prev != 0;
                let mut ref_mask = 0u64;
                for bit in 0..64 {
                    let is_bs = ((bs >> bit) & 1) != 0;
                    if !is_bs && esc {
                        ref_mask |= 1u64 << bit;
                    }
                    esc = is_bs && !esc;
                }
                assert_eq!(
                    fast_mask & !bs,
                    ref_mask,
                    "mask mismatch bs={bs:#x} init_prev={init_prev}"
                );
                assert_eq!(
                    fast_prev,
                    u64::from(esc),
                    "carry mismatch bs={bs:#x} init_prev={init_prev}"
                );
            }
        }

        let mut fast_prev = 0u64;
        let mut ref_esc = false;
        for step in 0..20_000usize {
            let bs = match step % 4 {
                0 => next_u64() & next_u64(),
                1 => next_u64() | next_u64(),
                2 => next_u64(),
                _ => {
                    let shift = (next_u64() % 64) as u32;
                    let len = (next_u64() % 64) as u32 + 1;
                    let run = if len == 64 {
                        u64::MAX
                    } else {
                        (1u64 << len) - 1
                    };
                    run.wrapping_shl(shift)
                }
            };
            let fast_mask = compute_escaped_non_bs(bs, &mut fast_prev);
            let mut ref_mask = 0u64;
            for bit in 0..64 {
                let is_bs = ((bs >> bit) & 1) != 0;
                if !is_bs && ref_esc {
                    ref_mask |= 1u64 << bit;
                }
                ref_esc = is_bs && !ref_esc;
            }
            assert_eq!(fast_mask & !bs, ref_mask, "step {step} bs={bs:#x}");
            assert_eq!(fast_prev, u64::from(ref_esc), "step {step} carry");
        }
    }

    #[test]
    fn avx2_scanners_match_scalar_oracle_across_all_256_bytes_boundaries_and_20k_fuzz() {
        // 1. All 256 byte values inside keys, strings, and container bodies.
        for b in 0u8..=255 {
            // Key test across offsets 0..=16.
            for pad in 0..=16usize {
                let mut key_buf = Vec::with_capacity(pad + 6);
                key_buf.push(b'"');
                key_buf.resize(1 + pad, b'k');
                key_buf.push(b);
                key_buf.extend_from_slice(b"tail\"");
                assert_eq!(
                    scan_unescaped_key(&key_buf, 0),
                    scan_unescaped_key_scalar(&key_buf, 0),
                    "key mismatch byte={b:#04x} pad={pad}"
                );
            }
            // Bracket/container test: verify (b | 0x20) has zero false positives across all 256 bytes.
            let mut obj = Vec::with_capacity(140);
            obj.extend_from_slice(br#"{"k":"#);
            obj.resize(70, b' ');
            obj.push(b);
            obj.resize(135, b' ');
            obj.push(b'}');
            assert_eq!(
                skip_json_value(&obj, 0),
                skip_json_value_scalar(&obj, 0),
                "container byte={b:#04x}"
            );
        }

        // 2. Backslash runs straddling 64-byte boundaries in strings & containers.
        for pad in [0usize, 1, 31, 32, 60, 61, 62, 63, 64, 65, 126, 127, 128] {
            for bs_count in [0usize, 1, 2, 3, 4, 63, 64, 65] {
                for tail in [
                    b"\"}" as &[u8],
                    b"\"}\"" as &[u8],
                    b"\"a\"}" as &[u8],
                    b"\"" as &[u8],
                    b"" as &[u8],
                    b"\"\\}" as &[u8],
                ] {
                    let mut s = Vec::with_capacity(pad + bs_count + tail.len() + 2);
                    s.push(b'"');
                    s.resize(1 + pad, b'x');
                    s.resize(1 + pad + bs_count, b'\\');
                    s.extend_from_slice(tail);
                    assert_eq!(
                        skip_json_string(&s, 0),
                        skip_json_string_scalar(&s, 0),
                        "string boundary pad={pad} bs={bs_count} tail={tail:?}"
                    );

                    let mut c = Vec::with_capacity(s.len() + 8);
                    c.extend_from_slice(b"{\"k\":");
                    c.extend_from_slice(&s);
                    c.extend_from_slice(b"}");
                    assert_eq!(
                        skip_json_value(&c, 0),
                        skip_json_value_scalar(&c, 0),
                        "container boundary pad={pad} bs={bs_count} tail={tail:?}"
                    );
                }
            }
        }

        // 3. Stray backslashes outside strings (before & after closing delimiter in same 64B chunk).
        for case in [
            b"{\"a\":1 \\ \"b\":2, \"pad\":\"01234567890123456789012345678901234567890123456789\"}"
                .as_slice(),
            b"{\"a\":\"01234567890123456789\"} \\ \"trailing_junk_012345678901234567890123456789\""
                .as_slice(),
            b"{\"a\":[\"012345678901234567890123456789012345678901234567890123456789\"]}\\tail"
                .as_slice(),
            b"{\"a\":\"hello\\\"world\",\"b\":\"[not a bracket {]\",\"c\":[1,2,3]}".as_slice(),
        ] {
            assert_eq!(skip_json_value(case, 0), skip_json_value_scalar(case, 0));
        }

        // 4. Max nesting depth boundary (128 accepted, 129 rejected).
        for depth in [127usize, 128, 129] {
            let mut nested = vec![b'['; depth];
            nested.extend(std::iter::repeat_n(b' ', 70));
            nested.extend(std::iter::repeat_n(b']', depth));
            assert_eq!(
                skip_json_value(&nested, 0),
                skip_json_value_scalar(&nested, 0),
                "depth={depth}"
            );
        }

        // 5. 20,000 deterministic fuzzed adversarial byte streams.
        let alphabet: &[u8] = b"{}[]\"\\, :a0\n\x01\x7f\x80\xff";
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut next_u64 = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut buf = Vec::with_capacity(256);
        for case_idx in 0..20_000usize {
            let len = (next_u64() % 220) as usize + 1;
            buf.clear();
            let first = match case_idx % 4 {
                0 => b'{',
                1 => b'[',
                2 => b'"',
                _ => b' ',
            };
            buf.push(first);
            for _ in 1..len {
                let idx = (next_u64() as usize) % alphabet.len();
                buf.push(alphabet[idx]);
            }
            assert_eq!(
                skip_json_string(&buf, 0),
                skip_json_string_scalar(&buf, 0),
                "fuzz string case={case_idx}"
            );
            assert_eq!(
                skip_json_value(&buf, 0),
                skip_json_value_scalar(&buf, 0),
                "fuzz value case={case_idx}"
            );
            assert_eq!(
                scan_array_tail_close(&buf, 0),
                scan_array_tail_close_scalar(&buf, 0),
                "fuzz tail case={case_idx}"
            );
            assert_eq!(
                scan_unescaped_key(&buf, 0),
                scan_unescaped_key_scalar(&buf, 0),
                "fuzz key case={case_idx}"
            );
        }
    }

    #[test]
    #[ignore = "paired release A/B benchmark: scalar vs 64B AVX2 simdjson structural & string scanners"]
    fn bench_raw_body_cache_avx2_scanners_ab() {
        use std::hint::black_box;
        use std::time::Instant;

        // W1: 500 KiB multi-turn /v1/chat/completions `messages` array (40 turns of escaped code).
        let mut w1 = Vec::with_capacity(520_000);
        w1.push(b'[');
        for t in 0..40usize {
            if t > 0 {
                w1.push(b',');
            }
            let role = if t % 2 == 0 { "user" } else { "assistant" };
            w1.extend_from_slice(format!(r#"{{"role":"{role}","content":""#).as_bytes());
            for line in 0..150usize {
                w1.extend_from_slice(
                    format!(
                        r#"fn step_{t}_{line}(x: u64) -> u64 {{ let s = \"ok\"; x.wrapping_add({line}) }}\n"#
                    )
                    .as_bytes(),
                );
            }
            w1.extend_from_slice(br#""}"#);
        }
        w1.push(b']');

        // W2: 64 KiB appended tool-output suffix for `scan_array_tail_close`.
        let mut w2 = Vec::with_capacity(68_000);
        w2.extend_from_slice(br#" {"role":"tool","tool_call_id":"call_42","content":""#);
        for line in 0..850usize {
            w2.extend_from_slice(
                format!(r#"src/module_{line}.rs:{line}: warning: unused \"var\" {{idx}}\n"#)
                    .as_bytes(),
            );
        }
        w2.extend_from_slice(br#""}]"#);

        // W3: 32 KiB `\n`- and `\"`-heavy `"instructions"` / `"system"` string.
        let mut w3 = Vec::with_capacity(34_000);
        w3.push(b'"');
        for line in 0..400usize {
            w3.extend_from_slice(
                format!(
                    r#"Rule {line:03}: Always preserve \"exact\" JSON parity on {{fields}} and [arrays].\n"#
                )
                .as_bytes(),
            );
        }
        w3.push(b'"');

        // W4: 32 KiB dense nested JSON Schema `tools` array (30 tools, heavy `{ } [ ]` density).
        let mut w4 = Vec::with_capacity(34_000);
        w4.push(b'[');
        for i in 0..30usize {
            if i > 0 {
                w4.push(b',');
            }
            w4.extend_from_slice(
                format!(
                    r#"{{"type":"function","function":{{"name":"tool_{i:02}","description":"Action {i:02} on workspace paths","parameters":{{"type":"object","properties":{{"path":{{"type":"string"}},"start_line":{{"type":"integer","minimum":1}},"end_line":{{"type":"integer","minimum":1}},"flags":{{"type":"array","items":{{"type":"string","enum":["a","b","c"]}}}},"opts":{{"type":"object","properties":{{"dry_run":{{"type":"boolean"}},"limit":{{"type":"integer"}}}}}}}},"required":["path","start_line"]}}}}}}"#
                )
                .as_bytes(),
            );
        }
        w4.push(b']');

        fn bench_pair(
            label: &str,
            bytes: &[u8],
            iters: usize,
            mut f_old: impl FnMut(&[u8]) -> Option<usize>,
            mut f_new: impl FnMut(&[u8]) -> Option<usize>,
        ) {
            let expect = f_old(bytes);
            assert_eq!(f_new(bytes), expect, "parity mismatch on {label}");
            let mut old_us = Vec::with_capacity(5);
            let mut new_us = Vec::with_capacity(5);
            for round in 0..5 {
                let run_one = |f: &mut dyn FnMut(&[u8]) -> Option<usize>| {
                    let t0 = Instant::now();
                    for _ in 0..iters {
                        assert_eq!(f(black_box(bytes)), expect);
                    }
                    t0.elapsed().as_secs_f64() * 1e6 / iters as f64
                };
                let (o, n) = if round % 2 == 0 {
                    (run_one(&mut f_old), run_one(&mut f_new))
                } else {
                    let n = run_one(&mut f_new);
                    let o = run_one(&mut f_old);
                    (o, n)
                };
                old_us.push(o);
                new_us.push(n);
            }
            old_us.sort_by(f64::total_cmp);
            new_us.sort_by(f64::total_cmp);
            let gb_s = (bytes.len() as f64) / (new_us[2] * 1e3);
            eprintln!(
                "RAW_CACHE_AVX2_AB {label} ({} B): scalar={:.2}us vs avx2={:.2}us ({:.2}x, {:.2} GB/s) | out={expect:?}",
                bytes.len(),
                old_us[2],
                new_us[2],
                old_us[2] / new_us[2],
                gb_s
            );
        }

        bench_pair(
            "W1_chat_500kb_value",
            &w1,
            40,
            |b| skip_json_value_scalar(b, 0),
            |b| skip_json_value(b, 0),
        );
        bench_pair(
            "W2_suffix_64kb_tail",
            &w2,
            200,
            |b| scan_array_tail_close_scalar(b, 0),
            |b| scan_array_tail_close(b, 0),
        );
        bench_pair(
            "W3_instructions_32kb_str",
            &w3,
            400,
            |b| skip_json_string_scalar(b, 0),
            |b| skip_json_string(b, 0),
        );
        bench_pair(
            "W4_tools_32kb_dense_struct",
            &w4,
            400,
            |b| skip_json_value_scalar(b, 0),
            |b| skip_json_value(b, 0),
        );
    }
}
