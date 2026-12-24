//! The DeepSeek V4.1 DSML prompt encoder.
//!
//! DeepSeek V4.1 ships no Jinja chat template. The checkpoint's own prompt
//! format is defined by a procedural encoder (`encoding.py` in the
//! DeepSeek-V4.1-Flash-1017 release, MIT), vendored verbatim at
//! `vendor/deepseek-encoder/` and pinned by [`ENCODING_REFERENCE_SHA256`].
//! This module is a faithful port of that encoder: same input model (roles,
//! content blocks, tool calls, thinking modes, numeric reasoning effort,
//! mid-conversation system messages, quick-instruction tasks, image blocks),
//! same output bytes. The official test vectors
//! (`vendor/deepseek-encoder/tests/`) are golden-tested against this port.
//!
//! Two entry points:
//!
//! - [`DsmlEncoder::render`] maps ember's serving [`Message`] model onto the
//!   encoder. Image parts arrive as the `\u{0}EMBER_IMAGE_n\u{0}` sentinel and
//!   pass through untouched, so the serving image-span substitution
//!   ([`crate::chat::replace_image_placeholder`]) keeps its post-render place.
//! - [`DsmlEncoder::render_case`] runs the encoder's own input model
//!   directly, which is what the official vectors need.
//!
//! No claim here touches the real DSV41 package: the vendored reference is
//! the only encoder source this port was proven against.

use crate::chat::{Message, RenderOptions};
use crate::chat_jinja::{
    append_python_json, append_python_tool, encode_serving_tools_key, match_serving_tools_key,
    python_dumps, serving_tools_quick_sig,
};
use crate::{Error, Result};
use serde_json::Value as Json;
use std::collections::HashMap;
use std::hash::{BuildHasher, Hasher, RandomState};
use std::sync::{Arc, Mutex, OnceLock};

/// sha256 of the vendored `vendor/deepseek-encoder/encoding.py`. An encoder
/// asset may pin this value; a mismatch is a drift refusal, not a warning.
pub const ENCODING_REFERENCE_SHA256: &str =
    "13231c592e958fb39e2af6001dae69d90e7a36b265702b9b390236fb387599e2";

/// The schema of a native encoder asset document (`deepseek-encoder/2`).
pub const ASSET_SCHEMA: &str = "deepseek-encoder/2";

/// The one encoder identity this port implements.
pub const ENCODER_ID: &str = "deepseek-v4.1";

/// The `deepseek-encoder/2` document the official packager derives from the
/// checkpoint's own `encoding/encoding.py`. A raw official export carries no
/// `deepseek_encoder` asset; `flarepack dsv41-encoder` writes exactly these
/// bytes (303 B, sha256 [`BUILTIN_ENCODER_ASSET_SHA256`]). The built-in
/// frontend parses this document instead of inventing an encoder description,
/// so a raw export and a patched copy select the same renderer.
pub const BUILTIN_ENCODER_ASSET: &[u8] = br#"{"schema":"deepseek-encoder/2","encoder":"deepseek-v4.1","license":"MIT (c) 2023 DeepSeek; DeepSeek-V4.1-Flash-1017 encoding/encoding.py (see the checkpoint's encoding/README.md and LICENSE)","tool_tag_separator":" ","reference_sha256":"13231c592e958fb39e2af6001dae69d90e7a36b265702b9b390236fb387599e2"}"#;

/// Byte length of [`BUILTIN_ENCODER_ASSET`], pinned by the packager.
pub const BUILTIN_ENCODER_ASSET_LEN: usize = 303;

/// SHA-256 of [`BUILTIN_ENCODER_ASSET`], pinned by the packager.
pub const BUILTIN_ENCODER_ASSET_SHA256: &str =
    "c992bb5fa8907217807c1b1153d2cd31170fc53d30dd8ff8ba502c43bcfa3ab5";

/// The built-in assistant-generation marker of the DeepSeek V4.1 family.
/// A raw export has no `frontend.assistant_marker`; this is the marker the
/// encoder emits, and the package's tokenizer must carry it as one added token.
pub const BUILTIN_ASSISTANT_MARKER: &str = ASSISTANT_SP;

/// The built-in message-end marker of the DeepSeek V4.1 family (`eos_token`).
pub const BUILTIN_MESSAGE_END_MARKER: &str = EOS;

/// The built-in system-turn marker of the DeepSeek V4.1 family.
pub const BUILTIN_SYSTEM_MARKER: &str = SYSTEM_SP;

const BOS: &str = "<｜begin▁of▁sentence｜>";
const EOS: &str = "<｜end▁of▁sentence｜>";
const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";
const DSML: &str = "｜DSML｜";
const SYSTEM_SP: &str = "<｜System｜>";
const USER_SP: &str = "<｜User｜>";
const ASSISTANT_SP: &str = "<｜Assistant｜>";
const LATEST_REMINDER_SP: &str = "<｜latest_reminder｜>";
/// The checkpoint `encoding.py` reference's image spelling. Only the full
/// vendored vectors (`Case::from_vector`, `recipe_serving == false`) render
/// it; the serving API writes the official spelling below.
const LEGACY_IMAGE_PLACEHOLDER: &str = "<｜deepseek_image｜>";
/// The pinned official encoder's image spelling (`deepseek-recipe-core/src/
/// special_tokens.rs:69`). Serving writes it; the HTTP lowering substitutes
/// the checkpoint's `image_placeholder_token_id`. A user-supplied copy of
/// either spelling is control syntax and is refused.
const OFFICIAL_IMAGE_PLACEHOLDER: &str = "<｜image｜>";

/// The `Block::Image` spelling the case's renderer writes: the reference
/// vector corpus keeps the `encoding.py` spelling byte for byte, serving uses
/// the official one.
fn image_placeholder(recipe_serving: bool) -> &'static str {
    if recipe_serving {
        OFFICIAL_IMAGE_PLACEHOLDER
    } else {
        LEGACY_IMAGE_PLACEHOLDER
    }
}

/// `REASONING_EFFORT_TEMPLATE`. The V4.1 effort prefix.
const REASONING_EFFORT_TEMPLATE: &str = "Reasoning Effort: {budget} \
(range 1-100, the higher the value, the more thorough the reasoning)\n\n";

/// The reference tool template, split at `{tool_schemas}` so declarations
/// stream into the prompt as plain text between the two fixed pieces.
const TOOLS_PREFIX: &str = "## Tools\n\nYou have access to a set of tools to help answer the user's question. You can invoke tools by writing a \"<{dsml}{sep}calls>\" block like the following:\n\n<{dsml}{sep}calls>\n<{dsml}{sep}invoke name=\"$TOOL_NAME\">\n<{dsml}{sep}parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</{dsml}{sep}parameter>\n...\n</{dsml}{sep}invoke>\n<{dsml}{sep}invoke name=\"$TOOL_NAME2\">\n...\n</{dsml}{sep}invoke>\n</{dsml}{sep}calls>\n\nString parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\nIf thinking_mode is enabled (triggered by {think_open}), you MUST output your complete reasoning inside {think_open}...{think_close} BEFORE any tool calls or final response.\n\nOtherwise, output directly after {think_close} with tool calls or final response.\n\n### Available Tool Schemas\n\n";
const TOOLS_SUFFIX: &str =
    "\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n";
const RESPONSE_FORMAT_TEMPLATE: &str =
    "## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n{schema}";

/// The eight DeepSeek-V4.1 visual grounding markers that retain their
/// added-vocabulary special token IDs (`129271..=129278`) when replayed inside
/// assistant content, reasoning, or tool-call arguments. Every other
/// control-token spelling in assistant text (and these eight inside user,
/// system, or tool messages) stays literal plain text.
pub const GROUNDING_TOKENS: [&str; 8] = [
    "<｜/polygon｜>",
    "<｜polygon｜>",
    "<｜/point｜>",
    "<｜point｜>",
    "<｜/box｜>",
    "<｜box｜>",
    "<｜/ref｜>",
    "<｜ref｜>",
];

/// Shared 4-byte UTF-8 prefix (`<｜`) of every entry in [`GROUNDING_TOKENS`],
/// used to skip scanning on ordinary ASCII/code text.
const GROUNDING_PREFIX: &str = "<｜";

/// The quick-instruction task tokens (`encoding.py`, `DS_TASK_SP_TOKENS`).
const TASK_TOKENS: [(&str, &str); 6] = [
    ("action", "<｜action｜>"),
    ("query", "<｜query｜>"),
    ("authority", "<｜authority｜>"),
    ("domain", "<｜domain｜>"),
    ("title", "<｜title｜>"),
    ("read_url", "<｜read_url｜>"),
];

/// A rendered prompt and the byte ranges of its explicit control tokens.
///
/// Only the ranges are control tokens. The same spelling inside message
/// content, reasoning, a tool result or a tool argument is ordinary text, so
/// tokenization must encode it without the added vocabulary.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RenderedPrompt {
    pub text: String,
    pub special_ranges: Vec<std::ops::Range<usize>>,
    /// Byte offset in `text` just past the assistant header that opens the
    /// continuation, when the production encoder rendered one.
    ///
    /// Everything before it is the part of this prompt that every replay of the
    /// same conversation reproduces: the header itself is re-rendered, while
    /// the token after it is chosen from the client's history (the recorded
    /// omp turns replay the closed marker where the generation prompt opened
    /// the block) and `tool_choice: required` appends a forced-call prefix
    /// after it. A caller that advertises a prefix must stop at or before this
    /// offset; `None` means the renderer emitted no such header (the
    /// full-fidelity checkpoint vectors, a Jinja template, a literal
    /// completion).
    pub replay_end: Option<usize>,
    /// Byte offset just past the last leading system message of the rendered
    /// conversation, when that conversation opens with at least one.
    ///
    /// This is the part every session rendered from the same harness preamble
    /// reproduces before its first user turn. A first-turn session checkpoint
    /// can store it instead of the page boundary past its own user message,
    /// which is what lets a later session share the head even when the task
    /// differs. The offset is recorded after context dropping, so a dropped
    /// opening can make a later system message the last leading one; the
    /// store's page-rounded span still has to match the next render's tokens.
    /// `None` when the rendered conversation opens with a non-system message
    /// or a renderer publishes no byte ranges.
    pub leading_system_end: Option<usize>,
    /// Byte offset immediately preceding the final `"user"` message when that
    /// message follows another `"user"` message (right before the `"\n\n"`
    /// separator, e.g. `[system?, user(repo_map), user(task)]`) or follows an
    /// `"assistant"` message (right after `<｜end▁of▁sentence｜>` and before
    /// `<｜User｜>`, e.g. Aider's `[system, ..., user(READ ONLY), assistant(ack),
    /// user(editable_files)]`).
    ///
    /// `None` when the prompt does not end in a `"user"` message preceded by
    /// another `"user"` or `"assistant"` message.
    pub shared_context_end: Option<usize>,
    /// Whether the next turn's render of this turn's reply reproduces the
    /// prompt's last token: under these render options the reply's assistant
    /// message will open with the same marker the generation prompt ends with,
    /// and no forced tool-call prefix follows that marker.
    ///
    /// That is the render evidence an exact prompt-end checkpoint needs
    /// (`--exact-continue`): every earlier prompt token is history the next
    /// render repeats byte for byte, so the prompt's end is a prefix of the
    /// next turn's prompt exactly when the marker is. A dropped-reasoning
    /// history re-renders the closed marker where the generation prompt
    /// opened the block, so the evidence fails. Always `false` for a
    /// non-serving render.
    pub continues_marker: bool,
}

/// Whether a later render of this turn's reply opens it with the marker the
/// generation tail ends with ([`append_generation_tail`]).
///
/// [`render_serving_message`] opens a past assistant message with the
/// thinking-open token exactly when it writes the reasoning block: thinking
/// mode with reasoning kept (a declared tool, or `preserve_thinking`). The
/// block always carries its closing marker, so an empty reasoning string still
/// opens with the open token. Chat mode opens every message, and ends the
/// tail, with the closed marker. A required (or named, which the serving front
/// maps to the same forced block) `tool_choice` appends a call-block prefix
/// after the marker, so the prompt's last token is neither marker and the
/// evidence fails. Pure over the case's switches, so a continuation and a full
/// render of one conversation agree.
fn continues_marker(case: &Case, has_tools: bool) -> bool {
    let keeps_reasoning = !case.drop_thinking || has_tools;
    case.recipe_serving
        && (!case.thinking_mode || keeps_reasoning)
        && !(case.tool_choice_required && has_tools)
}

/// A rendered conversation prefix a later render can append to.
///
/// `text` covers the first `start` messages of the full render, including the
/// leading BOS and the index-0 system markers, and stops **before** the final
/// assistant header. A continuation renders only the messages after `start`,
/// then writes the same header and marker the full render would. The result is
/// byte-identical when the covered messages, the render options and the tool
/// declarations are the same; the serving admission cache proves those
/// conditions before it hands one to [`DsmlEncoder::render_prompt_continuing`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RenderedPrefix {
    pub text: String,
    pub special_ranges: Vec<std::ops::Range<usize>>,
    /// The leading system preamble's byte end when the covered messages
    /// include it; see [`RenderedPrompt::leading_system_end`]. A continuation
    /// keeps it and extends it across suffix system messages so a first turn's
    /// session boundary is the same whether it was rendered fresh or continued.
    pub leading_system_end: Option<usize>,
    /// The conversation index the continuation renders from. Every covered
    /// message is before it, and it is at least one because every serving
    /// prompt opens with the BOS marker. A transformed render may merge
    /// adjacent user turns, so this is the converted prefix's length (plus an
    /// inserted system turn), not necessarily the merged case's count; the
    /// suffix render only depends on the value being greater than zero.
    pub start: usize,
}

/// Rendered suffix appended onto a cached DSML prefix without allocating or
/// copying the prefix bytes or control-token ranges.
///
/// `text` contains only the newly rendered bytes starting at the prefix's byte
/// length; every range in `special_ranges`, as well as `replay_end` and
/// `leading_system_end`, uses absolute byte offsets identical to a full
/// [`RenderedPrompt`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RenderedPromptSuffix {
    pub text: String,
    pub special_ranges: Vec<std::ops::Range<usize>>,
    pub replay_end: Option<usize>,
    pub leading_system_end: Option<usize>,
    pub shared_context_end: Option<usize>,
    pub continues_marker: bool,
}

/// Prompt accumulator that tracks control-token spans as it appends.
#[derive(Debug, Default)]
struct Out {
    base_offset: usize,
    text: String,
    special_ranges: Vec<std::ops::Range<usize>>,
}

impl Out {
    #[inline]
    fn abs_len(&self) -> usize {
        self.base_offset + self.text.len()
    }

    fn plain(&mut self, text: &str) {
        self.text.push_str(text);
    }

    fn special(&mut self, token: &str) {
        let start = self.abs_len();
        self.text.push_str(token);
        self.special_ranges.push(start..self.abs_len());
    }

    /// Append assistant content, reasoning, or tool-call parameter text,
    /// marking only the eight [`GROUNDING_TOKENS`] as explicit control ranges.
    /// Ordinary text without `<｜` takes the zero-scan [`Self::plain`] path.
    fn assistant_plain(&mut self, text: &str) {
        if !text.contains(GROUNDING_PREFIX) {
            self.plain(text);
            return;
        }
        let start_len = self.text.len();
        self.text.push_str(text);
        self.mark_grounding_ranges_from(start_len);
    }

    /// Scan `self.text[text_start..]` in-place and append control ranges for
    /// any [`GROUNDING_TOKENS`] matches, preserving absolute `base_offset`
    /// coordinates without extra allocations.
    fn mark_grounding_ranges_from(&mut self, text_start: usize) {
        let slice = &self.text[text_start..];
        if !slice.contains(GROUNDING_PREFIX) {
            return;
        }
        let mut cursor = 0usize;
        while let Some(rel) = slice[cursor..].find(GROUNDING_PREFIX) {
            let pos = cursor + rel;
            let tail = &slice[pos..];
            if let Some(&token) = GROUNDING_TOKENS.iter().find(|&&tok| tail.starts_with(tok)) {
                let abs_start = self.base_offset + text_start + pos;
                self.special_ranges.push(abs_start..abs_start + token.len());
                cursor = pos + token.len();
            } else {
                cursor = pos + GROUNDING_PREFIX.len();
            }
        }
    }

    /// Fill a template in one pass. `special` names the placeholders whose
    /// value is a control token; every other placeholder is plain text.
    fn filled(
        &mut self,
        template: &str,
        plain_fields: &[(&str, &str)],
        special_fields: &[(&str, &str)],
    ) {
        let mut rest = template;
        while let Some(open) = rest.find('{') {
            self.plain(&rest[..open]);
            let after = &rest[open + 1..];
            match after.find('}') {
                Some(close) => {
                    let key = &after[..close];
                    if let Some((_, value)) = special_fields.iter().find(|(name, _)| *name == key) {
                        self.special(value);
                    } else if let Some((_, value)) =
                        plain_fields.iter().find(|(name, _)| *name == key)
                    {
                        self.plain(value);
                    } else {
                        self.plain(&rest[open..open + close + 2]);
                    }
                    rest = &after[close + 1..];
                }
                None => {
                    self.plain("{");
                    rest = after;
                }
            }
        }
        self.plain(rest);
    }

    #[inline]
    fn push_with_dsml(&mut self, full: &str, dsml_offset: usize) {
        debug_assert_eq!(&full[dsml_offset..dsml_offset + DSML.len()], DSML);
        let dsml_start = self.abs_len() + dsml_offset;
        self.text.push_str(full);
        self.special_ranges
            .push(dsml_start..dsml_start + DSML.len());
    }

    #[inline]
    fn append_ref(&mut self, other: &Out) {
        let base = self.abs_len();
        self.text.push_str(&other.text);
        self.special_ranges.extend(
            other
                .special_ranges
                .iter()
                .map(|range| base + range.start..base + range.end),
        );
    }

    fn append(&mut self, other: Out) {
        let base = self.abs_len();
        self.text.push_str(&other.text);
        self.special_ranges.extend(
            other
                .special_ranges
                .into_iter()
                .map(|range| base + range.start..base + range.end),
        );
    }
}

/// Fill a `{field}` template in one pass, so a value that itself contains
/// braces (a JSON tool schema) is never re-substituted.
fn fill(template: &str, fields: &[(&str, &str)]) -> String {
    let mut out = String::with_capacity(template.len());
    let mut rest = template;
    while let Some(open) = rest.find('{') {
        out.push_str(&rest[..open]);
        let after = &rest[open + 1..];
        match after.find('}') {
            Some(close) => {
                let key = &after[..close];
                match fields.iter().find(|(name, _)| *name == key) {
                    Some((_, value)) => out.push_str(value),
                    None => {
                        out.push('{');
                        out.push_str(key);
                        out.push('}');
                    }
                }
                rest = &after[close + 1..];
            }
            None => {
                out.push('{');
                rest = after;
            }
        }
    }
    out.push_str(rest);
    out
}

/// The DSML tag names for one separator: ` calls`, ` invoke` and
/// ` parameter` when the separator is the official space.
fn tag(separator: &str, name: &str) -> String {
    format!("{separator}{name}")
}

/// The vendored DeepSeek V4.1 encoder, selected by an authenticated asset
/// document (or by tests directly).
#[derive(Clone)]
pub struct DsmlEncoder {
    /// The separator inside DSML tag names. The official encoder writes a
    /// space (`<｜DSML｜ calls>`); the value is carried by the asset so the
    /// emitted tags and the output parser agree.
    tag_separator: String,
    /// Clones share one immutable declaration block, never messages.
    tools: Arc<Mutex<ToolCache>>,
}

/// Maximum distinct rendered tool menus cached per [`DsmlEncoder`].
/// Sized for C256–C1024 multi-tenant / continuous cold-arrival churn workloads
/// so alternating repo/MCP tool menus stay resident without cache thrashing.
const DSML_TOOL_CACHE_CAP: usize = 256;
/// Maximum combined rendered bytes across all cached tool menus (`16 MiB` per
/// [`DsmlEncoder`], one encoder per chat frontend — `+12 MiB` over the legacy
/// `4 MiB` ceiling to keep up to 256 concurrent tenant menus resident).
const DSML_TOOL_CACHE_MAX_BYTES: usize = 16 * 1024 * 1024;
/// Maximum rendered byte length of a single cached tool menu.
const DSML_TOOL_CACHE_MAX_ENTRY_BYTES: usize = 256 * 1024;
/// Bounded `512`-entry ghost ring (`2× DSML_TOOL_CACHE_CAP`) so one-shot
/// encoders pay zero key-encoding / cloning cost and single unusual menus never
/// evict hot entries, while up to `512` cold tags stay tracked before rotating
/// out (comfortably absorbing `256` alternating menus under mixed cold churn).
const DSML_TOOL_CACHE_GHOST_CAP: usize = 512;
const DSML_TOOL_NONE_SLOT: u32 = u32::MAX;

#[inline]
const fn dsml_mix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Per-process randomly seeded SplitMix64 hasher for private `ToolCache` integer
/// and tuple indexes (zero `unsafe`, HashDoS-resistant, much faster than SipHash).
#[derive(Clone, Copy)]
struct ToolCacheBuildHasher(u64);

impl Default for ToolCacheBuildHasher {
    fn default() -> Self {
        static SEED: OnceLock<u64> = OnceLock::new();
        let seed = *SEED.get_or_init(|| RandomState::new().hash_one(0x9E37_79B9_7F4A_7C15u64));
        Self(seed)
    }
}

struct ToolCacheHasher(u64);

impl Hasher for ToolCacheHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.0;
        let mut chunks = bytes.chunks_exact(8);
        for chunk in &mut chunks {
            let word = u64::from_ne_bytes(chunk.try_into().expect("8-byte chunk"));
            h = dsml_mix64(h ^ word);
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            let mut tail = [0u8; 8];
            tail[..rem.len()].copy_from_slice(rem);
            h = dsml_mix64(h ^ u64::from_ne_bytes(tail));
        }
        self.0 = h;
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = dsml_mix64(self.0 ^ i);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.0 = dsml_mix64(self.0 ^ (i as u64));
    }

    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
}

impl BuildHasher for ToolCacheBuildHasher {
    type Hasher = ToolCacheHasher;

    #[inline]
    fn build_hasher(&self) -> ToolCacheHasher {
        ToolCacheHasher(self.0)
    }
}

type ToolFastMap<K, V> = HashMap<K, V, ToolCacheBuildHasher>;

/// Intrusive doubly-linked MRU→LRU list head/tail for slots sharing one
/// `(tools_len, quick_sig)` bucket (zero per-bucket heap allocations, `O(1)`
/// push-front / move-to-front / unlink, exact MRU window ordering).
#[derive(Clone, Copy)]
struct ToolSigList {
    head: u32,
    tail: u32,
}

struct ToolCacheSlot {
    entry: Arc<RenderedTools>,
    prev: u32,
    next: u32,
    sig_prev: u32,
    sig_next: u32,
}

/// O(1) slot-arena + intrusive doubly-linked LRU cache for rendered DSML tool
/// declaration blocks, indexed by `(tools_len, quick_sig)` (with per-bucket
/// intrusive MRU→LRU chains) and `Arc` pointer identity with an O(1)
/// hash-indexed ghost admission ring.
struct ToolCache {
    slots: Vec<Option<ToolCacheSlot>>,
    free_slots: Vec<u32>,
    by_sig: ToolFastMap<(usize, u64), ToolSigList>,
    by_ptr: ToolFastMap<usize, u32>,
    head: u32,
    tail: u32,
    live_count: usize,
    total_bytes: usize,
    cap: usize,
    max_bytes: usize,
    ghost_cap: usize,
    ghost_ring: Vec<u64>,
    ghost_counts: ToolFastMap<u64, u16>,
    ghost_next: usize,
    ghost_len: usize,
}

impl Default for ToolCache {
    fn default() -> Self {
        Self::with_limits(
            DSML_TOOL_CACHE_CAP,
            DSML_TOOL_CACHE_MAX_BYTES,
            DSML_TOOL_CACHE_GHOST_CAP,
        )
    }
}

impl ToolCache {
    fn with_limits(cap: usize, max_bytes: usize, ghost_cap: usize) -> Self {
        assert!(cap > 0, "ToolCache capacity must be non-zero");
        assert!(
            ghost_cap > 0,
            "ToolCache ghost ring capacity must be non-zero"
        );
        Self {
            slots: Vec::new(),
            free_slots: Vec::new(),
            by_sig: ToolFastMap::default(),
            by_ptr: ToolFastMap::default(),
            head: DSML_TOOL_NONE_SLOT,
            tail: DSML_TOOL_NONE_SLOT,
            live_count: 0,
            total_bytes: 0,
            cap,
            max_bytes,
            ghost_cap,
            ghost_ring: Vec::new(),
            ghost_counts: ToolFastMap::default(),
            ghost_next: 0,
            ghost_len: 0,
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.live_count
    }

    #[inline]
    fn head_entry(&self) -> Option<&Arc<RenderedTools>> {
        if self.head == DSML_TOOL_NONE_SLOT {
            return None;
        }
        self.slots[self.head as usize]
            .as_ref()
            .map(|slot| &slot.entry)
    }

    #[inline]
    fn unlink(&mut self, slot: u32) {
        let (prev, next) = {
            let s = self.slots[slot as usize]
                .as_ref()
                .expect("ToolCache live slot");
            (s.prev, s.next)
        };
        if prev != DSML_TOOL_NONE_SLOT {
            self.slots[prev as usize]
                .as_mut()
                .expect("ToolCache prev slot")
                .next = next;
        } else {
            self.head = next;
        }
        if next != DSML_TOOL_NONE_SLOT {
            self.slots[next as usize]
                .as_mut()
                .expect("ToolCache next slot")
                .prev = prev;
        } else {
            self.tail = prev;
        }
        let s = self.slots[slot as usize]
            .as_mut()
            .expect("ToolCache live slot");
        s.prev = DSML_TOOL_NONE_SLOT;
        s.next = DSML_TOOL_NONE_SLOT;
    }

    #[inline]
    fn push_front(&mut self, slot: u32) {
        let old_head = self.head;
        {
            let s = self.slots[slot as usize]
                .as_mut()
                .expect("ToolCache live slot");
            s.prev = DSML_TOOL_NONE_SLOT;
            s.next = old_head;
        }
        if old_head != DSML_TOOL_NONE_SLOT {
            self.slots[old_head as usize]
                .as_mut()
                .expect("ToolCache head slot")
                .prev = slot;
        } else {
            self.tail = slot;
        }
        self.head = slot;
    }

    #[inline]
    fn unlink_sig(&mut self, slot: u32) {
        let (sig_key, sig_prev, sig_next) = {
            let s = self.slots[slot as usize]
                .as_ref()
                .expect("ToolCache live slot");
            (
                (s.entry.tools_len, s.entry.quick_sig),
                s.sig_prev,
                s.sig_next,
            )
        };
        if sig_prev != DSML_TOOL_NONE_SLOT {
            self.slots[sig_prev as usize]
                .as_mut()
                .expect("ToolCache sig_prev slot")
                .sig_next = sig_next;
        }
        if sig_next != DSML_TOOL_NONE_SLOT {
            self.slots[sig_next as usize]
                .as_mut()
                .expect("ToolCache sig_next slot")
                .sig_prev = sig_prev;
        }
        if let std::collections::hash_map::Entry::Occupied(mut occ) = self.by_sig.entry(sig_key) {
            let list = occ.get_mut();
            if list.head == slot {
                list.head = sig_next;
            }
            if list.tail == slot {
                list.tail = sig_prev;
            }
            if list.head == DSML_TOOL_NONE_SLOT {
                occ.remove();
            }
        }
        let s = self.slots[slot as usize]
            .as_mut()
            .expect("ToolCache live slot");
        s.sig_prev = DSML_TOOL_NONE_SLOT;
        s.sig_next = DSML_TOOL_NONE_SLOT;
    }

    #[inline]
    fn push_sig_front(&mut self, slot: u32) {
        let sig_key = {
            let s = self.slots[slot as usize]
                .as_ref()
                .expect("ToolCache live slot");
            (s.entry.tools_len, s.entry.quick_sig)
        };
        let old_head = match self.by_sig.get_mut(&sig_key) {
            Some(list) => {
                let prev_head = list.head;
                list.head = slot;
                prev_head
            }
            None => {
                self.by_sig.insert(
                    sig_key,
                    ToolSigList {
                        head: slot,
                        tail: slot,
                    },
                );
                DSML_TOOL_NONE_SLOT
            }
        };
        {
            let s = self.slots[slot as usize]
                .as_mut()
                .expect("ToolCache live slot");
            s.sig_prev = DSML_TOOL_NONE_SLOT;
            s.sig_next = old_head;
        }
        if old_head != DSML_TOOL_NONE_SLOT {
            self.slots[old_head as usize]
                .as_mut()
                .expect("ToolCache sig head slot")
                .sig_prev = slot;
        }
    }

    #[inline]
    fn move_to_front(&mut self, slot: u32) {
        if self.head != slot {
            self.unlink(slot);
            self.push_front(slot);
        }
        let (sig_key, already_bucket_head) = {
            let s = self.slots[slot as usize]
                .as_ref()
                .expect("ToolCache live slot");
            (
                (s.entry.tools_len, s.entry.quick_sig),
                s.sig_prev == DSML_TOOL_NONE_SLOT,
            )
        };
        if !already_bucket_head {
            debug_assert!(self.by_sig.contains_key(&sig_key));
            self.unlink_sig(slot);
            self.push_sig_front(slot);
        }
    }

    #[inline]
    fn touch_by_ptr(&mut self, entry: &Arc<RenderedTools>) {
        let ptr = Arc::as_ptr(entry) as usize;
        if let Some(&slot) = self.by_ptr.get(&ptr) {
            self.move_to_front(slot);
        }
    }

    #[inline]
    fn saw_ghost(&self, tag: u64) -> bool {
        self.ghost_counts.contains_key(&tag)
    }

    #[inline]
    fn record_ghost(&mut self, tag: u64) {
        if self.ghost_len < self.ghost_cap {
            if self.ghost_ring.is_empty() {
                self.ghost_ring.resize(self.ghost_cap, 0);
            }
            self.ghost_ring[self.ghost_next] = tag;
            self.ghost_len += 1;
        } else {
            let old = self.ghost_ring[self.ghost_next];
            if old == tag {
                self.ghost_next = (self.ghost_next + 1) % self.ghost_cap;
                return;
            }
            if let std::collections::hash_map::Entry::Occupied(mut occ) =
                self.ghost_counts.entry(old)
            {
                let count = occ.get_mut();
                *count -= 1;
                if *count == 0 {
                    occ.remove();
                }
            }
            self.ghost_ring[self.ghost_next] = tag;
        }
        *self.ghost_counts.entry(tag).or_insert(0) += 1;
        self.ghost_next = (self.ghost_next + 1) % self.ghost_cap;
    }

    fn snapshot_candidates(
        &self,
        tools_len: usize,
        quick_sig: u64,
        out: &mut [Option<(bool, Arc<RenderedTools>)>; 4],
    ) -> usize {
        let Some(&list) = self.by_sig.get(&(tools_len, quick_sig)) else {
            return 0;
        };
        let mut count = 0usize;
        let mut cur = list.head;
        while cur != DSML_TOOL_NONE_SLOT && count < out.len() {
            if let Some(s) = self.slots[cur as usize].as_ref() {
                out[count] = Some((cur == self.head, Arc::clone(&s.entry)));
                count += 1;
                cur = s.sig_next;
            } else {
                break;
            }
        }
        count
    }

    fn evict_tail(&mut self) -> Option<Arc<RenderedTools>> {
        let slot = self.tail;
        if slot == DSML_TOOL_NONE_SLOT {
            return None;
        }
        self.unlink(slot);
        self.unlink_sig(slot);
        let removed = self.slots[slot as usize]
            .take()
            .expect("ToolCache tail slot");
        let entry = removed.entry;
        let ptr = Arc::as_ptr(&entry) as usize;
        let ptr_removed = self.by_ptr.remove(&ptr);
        debug_assert_eq!(ptr_removed, Some(slot));
        self.live_count -= 1;
        self.total_bytes = self.total_bytes.saturating_sub(entry.block.text.len());
        self.free_slots.push(slot);
        Some(entry)
    }

    /// Inserts `entry` at MRU head, returning any evicted entries so the caller
    /// can drop them outside the cache mutex.
    fn insert(&mut self, entry: Arc<RenderedTools>) -> Vec<Arc<RenderedTools>> {
        let charge = entry.block.text.len();
        if charge > DSML_TOOL_CACHE_MAX_ENTRY_BYTES {
            return Vec::new();
        }
        let sig_key = (entry.tools_len, entry.quick_sig);
        if let Some(&list) = self.by_sig.get(&sig_key) {
            let mut cur = list.head;
            let mut existing_slot = None;
            while cur != DSML_TOOL_NONE_SLOT {
                let Some(s) = self.slots[cur as usize].as_ref() else {
                    break;
                };
                if s.entry.key.as_ref() == entry.key.as_ref() {
                    existing_slot = Some(cur);
                    break;
                }
                cur = s.sig_next;
            }
            if let Some(slot) = existing_slot {
                self.move_to_front(slot);
                return Vec::new();
            }
        }
        let mut evicted = Vec::new();
        while self.live_count > 0
            && (self.live_count >= self.cap
                || self.total_bytes.saturating_add(charge) > self.max_bytes)
        {
            if let Some(old) = self.evict_tail() {
                evicted.push(old);
            } else {
                break;
            }
        }
        if self.live_count < self.cap && self.total_bytes.saturating_add(charge) <= self.max_bytes {
            let slot = if let Some(reuse) = self.free_slots.pop() {
                reuse
            } else {
                let idx = self.slots.len() as u32;
                self.slots.push(None);
                idx
            };
            let ptr = Arc::as_ptr(&entry) as usize;
            self.slots[slot as usize] = Some(ToolCacheSlot {
                entry,
                prev: DSML_TOOL_NONE_SLOT,
                next: DSML_TOOL_NONE_SLOT,
                sig_prev: DSML_TOOL_NONE_SLOT,
                sig_next: DSML_TOOL_NONE_SLOT,
            });
            self.push_front(slot);
            self.push_sig_front(slot);
            self.by_ptr.insert(ptr, slot);
            self.live_count += 1;
            self.total_bytes += charge;
        }
        evicted
    }

    #[cfg(test)]
    fn assert_invariants(&self) {
        let mut cur = self.head;
        let mut prev = DSML_TOOL_NONE_SLOT;
        let mut seen = 0usize;
        let mut bytes = 0usize;
        let mut lru_rank: HashMap<u32, usize> = HashMap::with_capacity(self.live_count);
        while cur != DSML_TOOL_NONE_SLOT {
            let s = self.slots[cur as usize]
                .as_ref()
                .expect("live slot on LRU chain");
            assert_eq!(s.prev, prev);
            let ptr = Arc::as_ptr(&s.entry) as usize;
            assert_eq!(self.by_ptr.get(&ptr), Some(&cur));
            assert!(
                self.by_sig
                    .contains_key(&(s.entry.tools_len, s.entry.quick_sig)),
                "by_sig bucket present"
            );
            lru_rank.insert(cur, seen);
            bytes += s.entry.block.text.len();
            prev = cur;
            cur = s.next;
            seen += 1;
            assert!(seen <= self.slots.len(), "cycle in ToolCache LRU");
        }
        assert_eq!(prev, self.tail);
        assert_eq!(seen, self.live_count);
        assert_eq!(bytes, self.total_bytes);
        assert_eq!(self.by_ptr.len(), self.live_count);
        let mut bucket_total = 0usize;
        for (&sig_key, &list) in &self.by_sig {
            assert_ne!(list.head, DSML_TOOL_NONE_SLOT, "empty by_sig list retained");
            let mut bcur = list.head;
            let mut bprev = DSML_TOOL_NONE_SLOT;
            let mut prev_rank: Option<usize> = None;
            while bcur != DSML_TOOL_NONE_SLOT {
                let s = self.slots[bcur as usize]
                    .as_ref()
                    .expect("live slot on by_sig chain");
                assert_eq!((s.entry.tools_len, s.entry.quick_sig), sig_key);
                assert_eq!(s.sig_prev, bprev);
                let rank = *lru_rank
                    .get(&bcur)
                    .expect("by_sig slot must be on global LRU chain");
                if let Some(pr) = prev_rank {
                    assert!(
                        pr < rank,
                        "by_sig bucket must stay in strict MRU->LRU order ({pr} < {rank})"
                    );
                }
                prev_rank = Some(rank);
                bprev = bcur;
                bcur = s.sig_next;
                bucket_total += 1;
                assert!(bucket_total <= self.live_count, "cycle in by_sig list");
            }
            assert_eq!(bprev, list.tail);
        }
        assert_eq!(bucket_total, self.live_count);
        let ghost_total: usize = self.ghost_counts.values().map(|&c| usize::from(c)).sum();
        assert_eq!(ghost_total, self.ghost_len);
    }
}

struct RenderedTools {
    tools_len: usize,
    quick_sig: u64,
    key: Box<[u8]>,
    block: Out,
}

enum ServingMenu<'a> {
    Cached(Arc<RenderedTools>),
    Render {
        tools: &'a [Json],
        /// `Some(quick_sig)` when the ghost ring confirmed this menu is reused
        /// and should be populated into `ToolCache` after rendering.
        fill_sig: Option<u64>,
    },
}

impl std::fmt::Debug for DsmlEncoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DsmlEncoder")
            .field("tag_separator", &self.tag_separator)
            .finish()
    }
}

impl Eq for DsmlEncoder {}

impl PartialEq for DsmlEncoder {
    fn eq(&self, other: &Self) -> bool {
        self.tag_separator == other.tag_separator
    }
}

impl Default for DsmlEncoder {
    fn default() -> Self {
        Self {
            tag_separator: " ".to_owned(),
            tools: Default::default(),
        }
    }
}

impl DsmlEncoder {
    /// The separator the output parser should accept for emitted tags.
    #[must_use]
    pub fn tag_separator(&self) -> &str {
        &self.tag_separator
    }

    /// The encoder selected by [`BUILTIN_ENCODER_ASSET`]. A raw official
    /// export carries no `deepseek_encoder` asset; this is the same document
    /// the packager's patch step would add. The constant is parsed, never
    /// bypassed, so a built-in encoder cannot drift from its pinned identity.
    #[must_use]
    pub fn from_builtin_asset() -> Self {
        let doc: Json = serde_json::from_slice(BUILTIN_ENCODER_ASSET)
            .expect("the built-in deepseek_encoder document is valid JSON");
        Self::from_asset_doc(&doc).expect("the built-in deepseek_encoder document is schema-valid")
    }

    /// Parse a `deepseek-encoder/2` asset document. Every key is checked:
    /// an unknown key, a wrong schema, an unknown encoder identity or a
    /// reference pin that disagrees with the vendored bytes is a typed
    /// refusal, because a document that "mostly" names the encoder could
    /// otherwise silently select a different prompt format.
    pub fn from_asset_doc(doc: &Json) -> Result<Self> {
        let object = doc.as_object().ok_or_else(|| {
            Error::Container("deepseek_encoder asset must be a JSON object".into())
        })?;
        for key in object.keys() {
            if !matches!(
                key.as_str(),
                "schema" | "encoder" | "tool_tag_separator" | "license" | "reference_sha256"
            ) {
                return Err(Error::Container(format!(
                    "deepseek_encoder asset carries unknown key {key:?}; accepted keys are \
                     schema, encoder, tool_tag_separator, license, reference_sha256"
                )));
            }
        }
        if object.get("schema").and_then(Json::as_str) != Some(ASSET_SCHEMA) {
            return Err(Error::Container(format!(
                "deepseek_encoder asset must declare schema {ASSET_SCHEMA:?} to select the \
                 native DSML encoder (schema deepseek-encoder/1 with a chat_template selects \
                 the Jinja form)"
            )));
        }
        if object.get("encoder").and_then(Json::as_str) != Some(ENCODER_ID) {
            return Err(Error::Container(format!(
                "deepseek_encoder asset names encoder {:?}; the only vendored encoder is \
                 {ENCODER_ID:?}",
                object.get("encoder").and_then(Json::as_str).unwrap_or("")
            )));
        }
        if let Some(pin) = object.get("reference_sha256") {
            let pin = pin
                .as_str()
                .ok_or_else(|| Error::Container("reference_sha256 must be a hex string".into()))?;
            if !pin.eq_ignore_ascii_case(ENCODING_REFERENCE_SHA256) {
                return Err(Error::Container(format!(
                    "deepseek_encoder asset pins reference sha256 {pin}, but the vendored \
                     encoder is {ENCODING_REFERENCE_SHA256}; refusing to run a drifted encoder"
                )));
            }
        }
        let tag_separator = match object.get("tool_tag_separator") {
            None => " ".to_owned(),
            Some(value) => value
                .as_str()
                .ok_or_else(|| Error::Container("tool_tag_separator must be a string".into()))?
                .to_owned(),
        };
        Ok(Self {
            tag_separator,
            tools: Default::default(),
        })
    }

    fn prepare_serving_tools<'a>(&'a self, tools: &'a [Json]) -> ServingMenu<'a> {
        let tools_len = tools.len();
        // Fast path: when there is a single cached menu matching length, snapshot
        // the MRU head under a ~15 ns lock without computing `quick_sig` first,
        // and verify lock-free.
        let mru = {
            let Ok(cache) = self.tools.try_lock() else {
                return ServingMenu::Render {
                    tools,
                    fill_sig: None,
                };
            };
            if cache.len() == 1 {
                cache
                    .head_entry()
                    .filter(|head| head.tools_len == tools_len)
                    .map(Arc::clone)
            } else {
                None
            }
        };
        if let Some(cand) = mru {
            if match_serving_tools_key(tools, &cand.key) {
                return ServingMenu::Cached(cand);
            }
        }

        let Some(quick_sig) = serving_tools_quick_sig(tools) else {
            return ServingMenu::Render {
                tools,
                fill_sig: None,
            };
        };
        // Never wait for another render. Perform an O(1) hash bucket lookup under
        // the lock, then run full key verification lock-free so concurrent
        // pre-prep threads never serialize or drop hits on `try_lock`.
        let mut cands: [Option<(bool, Arc<RenderedTools>)>; 4] = [None, None, None, None];
        let cand_count;
        let mut fill_sig = None;
        {
            let Ok(mut cache) = self.tools.try_lock() else {
                return ServingMenu::Render {
                    tools,
                    fill_sig: None,
                };
            };
            cand_count = cache.snapshot_candidates(tools_len, quick_sig, &mut cands);
            if cand_count == 0 {
                if cache.saw_ghost(quick_sig) {
                    fill_sig = Some(quick_sig);
                } else {
                    cache.record_ghost(quick_sig);
                }
            }
        }
        if cand_count > 0 {
            for slot in cands.into_iter().take(cand_count) {
                let Some((is_mru, cand)) = slot else {
                    continue;
                };
                if match_serving_tools_key(tools, &cand.key) {
                    if !is_mru {
                        if let Ok(mut cache) = self.tools.try_lock() {
                            cache.touch_by_ptr(&cand);
                        }
                    }
                    return ServingMenu::Cached(cand);
                }
            }
            // Rare quick_sig collision against a cached entry: admit via ghost
            // ring so colliding distinct menus can both live in the LRU.
            if let Ok(mut cache) = self.tools.try_lock() {
                let collision_tag = quick_sig ^ 0x9e37_79b9_7f4a_7c15;
                if cache.saw_ghost(collision_tag) {
                    fill_sig = Some(quick_sig);
                } else {
                    cache.record_ghost(collision_tag);
                }
            }
        }
        ServingMenu::Render { tools, fill_sig }
    }

    fn append_serving_tools(&self, prompt: &mut Out, menu: ServingMenu<'_>) -> Result<()> {
        let (tools, fill_sig) = match menu {
            ServingMenu::Cached(entry) => {
                prompt.append_ref(&entry.block);
                return Ok(());
            }
            ServingMenu::Render { tools, fill_sig } => (tools, fill_sig),
        };
        // Keep the stateless writer's direct-to-prompt miss path. Only retain
        // its validated substring and control ranges, relative to the block,
        // and construct the cache entry completely outside the mutex.
        let base = prompt.text.len();
        let first_range = prompt.special_ranges.len();
        render_tools_into(prompt, tools, self.tag_separator(), true)?;
        if let Some(quick_sig) = fill_sig {
            if prompt.text.len() - base <= DSML_TOOL_CACHE_MAX_ENTRY_BYTES {
                if let Some(key) = encode_serving_tools_key(tools) {
                    let block = Out {
                        base_offset: 0,
                        text: prompt.text[base..].to_owned(),
                        special_ranges: prompt.special_ranges[first_range..]
                            .iter()
                            .map(|r| r.start - base..r.end - base)
                            .collect(),
                    };
                    let entry = Arc::new(RenderedTools {
                        tools_len: tools.len(),
                        quick_sig,
                        key: key.into_boxed_slice(),
                        block,
                    });
                    let evicted = self
                        .tools
                        .try_lock()
                        .ok()
                        .map(|mut cache| cache.insert(entry));
                    drop(evicted);
                }
            }
        }
        Ok(())
    }

    /// Render an ember serving conversation. See the module docs for the
    /// image-sentinel contract.
    pub fn render(
        &self,
        messages: &[Message],
        tools: Option<&[Json]>,
        opts: &RenderOptions,
    ) -> Result<String> {
        self.render_prompt(messages, tools, opts)
            .map(|prompt| prompt.text)
    }

    /// Render an ember serving conversation with its control-token ranges.
    pub fn render_prompt(
        &self,
        messages: &[Message],
        tools: Option<&[Json]>,
        opts: &RenderOptions,
    ) -> Result<RenderedPrompt> {
        if messages.is_empty() {
            return Err(Error::Container("No messages provided.".into()));
        }
        Self::checked(render_serving_direct(
            messages,
            tools,
            opts,
            self,
            ServingContinuation::None,
        )?)
    }

    /// Render the messages after a proven prefix, without re-rendering the
    /// conversation it covers.
    ///
    /// `messages` is the suffix only (the messages after `start` in the full
    /// conversation); the caller has already converted it and proved that the
    /// covered messages and the render key are unchanged. `prefix` must end
    /// before the assistant header, as [`RenderedPrefix`] describes.
    /// `prefix_last_role` is the role of the last covered message, and
    /// `declared_tools` says whether the full conversation declares tools
    /// (the suffix case carries no declarations, but tool presence decides
    /// whether assistant reasoning is kept).
    ///
    /// The result is byte-identical to [`Self::render_prompt`] on the full
    /// conversation when the caller's proof holds. A tool-bearing history
    /// requires a suffix starting with an assistant call: it cannot merge into
    /// the prefix and supplies the call order for subsequent tool results.
    /// Otherwise the caller must prove the covered history is text-only.
    pub fn render_prompt_continuing(
        &self,
        messages: &[Message],
        start: usize,
        opts: &RenderOptions,
        prefix: &RenderedPrefix,
        prefix_last_role: Option<&str>,
        declared_tools: bool,
    ) -> Result<RenderedPrompt> {
        if messages.is_empty() {
            return Err(Error::Container(
                "a continuation needs at least one message after its prefix".into(),
            ));
        }
        if start == 0 || prefix.start != start {
            return Err(Error::Container(format!(
                "a continuation prefix covers {} message(s) from a claimed start {start}",
                prefix.start
            )));
        }
        self.render_prompt_continuing_parts(
            messages,
            start,
            opts,
            &prefix.text,
            &prefix.special_ranges,
            prefix.leading_system_end,
            prefix_last_role,
            declared_tools,
        )
    }

    fn validate_continuation_messages(messages: &[Message], start: usize) -> Result<()> {
        if messages.is_empty() {
            return Err(Error::Container(
                "a continuation needs at least one message after its prefix".into(),
            ));
        }
        if start == 0 {
            return Err(Error::Container(format!(
                "a continuation prefix covers 0 message(s) from a claimed start {start}",
            )));
        }
        // A suffix starting with an `assistant` turn (prose or tool call) never
        // merges into a trailing prefix `user`/`tool` run; it is self-contained
        // whenever no `tool` message appears before an `assistant` turn carrying
        // non-empty `tool_calls`. Any non-assistant-led suffix must stay
        // text-only (no `tool` messages or `tool_calls`).
        if messages[0].role == "assistant" {
            let mut seen_call_order = false;
            for message in messages {
                if message.role == "tool" && !seen_call_order {
                    return Err(Error::Container(
                        "a tool-bearing continuation must start with an assistant tool call".into(),
                    ));
                }
                if message.role == "assistant" && !message.tool_calls.is_empty() {
                    seen_call_order = true;
                }
            }
        } else if messages
            .iter()
            .any(|message| message.role == "tool" || !message.tool_calls.is_empty())
        {
            return Err(Error::Container(
                "a tool-bearing continuation must start with an assistant tool call".into(),
            ));
        }
        Ok(())
    }

    /// Slice-backed variant of [`Self::render_prompt_continuing`] accepting
    /// borrowed prefix text and special-token ranges so callers sharing a
    /// rendered prompt buffer do not clone the historical prefix first.
    #[allow(clippy::too_many_arguments)]
    pub fn render_prompt_continuing_parts(
        &self,
        messages: &[Message],
        start: usize,
        opts: &RenderOptions,
        prefix_text: &str,
        prefix_ranges: &[std::ops::Range<usize>],
        prefix_leading_system_end: Option<usize>,
        prefix_last_role: Option<&str>,
        declared_tools: bool,
    ) -> Result<RenderedPrompt> {
        Self::validate_continuation_messages(messages, start)?;
        Self::checked(render_serving_direct(
            messages,
            None,
            opts,
            self,
            ServingContinuation::FullPrefix {
                prefix: RenderedPrefixRef {
                    text: prefix_text,
                    special_ranges: prefix_ranges,
                    leading_system_end: prefix_leading_system_end,
                },
                last_role: prefix_last_role,
                declared_tools,
            },
        )?)
    }

    /// Suffix-only variant of [`Self::render_prompt_continuing_parts`] that
    /// renders only the newly appended messages starting at `prefix_len`,
    /// returning absolute byte offsets without allocating or copying the
    /// historical prefix text or control-token ranges.
    #[allow(clippy::too_many_arguments)]
    pub fn render_prompt_continuing_suffix(
        &self,
        messages: &[Message],
        start: usize,
        opts: &RenderOptions,
        prefix_len: usize,
        prefix_leading_system_end: Option<usize>,
        prefix_last_role: Option<&str>,
        declared_tools: bool,
    ) -> Result<RenderedPromptSuffix> {
        Self::validate_continuation_messages(messages, start)?;
        let rendered = render_serving_direct(
            messages,
            None,
            opts,
            self,
            ServingContinuation::SuffixOnly {
                prefix_len,
                leading_system_end: prefix_leading_system_end,
                last_role: prefix_last_role,
                declared_tools,
            },
        )?;
        let total_len = prefix_len.saturating_add(rendered.text.len());
        Self::checked_len(total_len)?;
        Ok(RenderedPromptSuffix {
            text: rendered.text,
            special_ranges: rendered.special_ranges,
            replay_end: rendered.replay_end,
            leading_system_end: rendered.leading_system_end,
            shared_context_end: rendered.shared_context_end,
            continues_marker: rendered.continues_marker,
        })
    }

    /// Render one full-fidelity encoder case (the official vector shape).
    pub fn render_case(&self, case: &Case) -> Result<String> {
        self.render_case_prompt(case).map(|prompt| prompt.text)
    }

    /// Render one full-fidelity encoder case with control-token ranges.
    pub fn render_case_prompt(&self, case: &Case) -> Result<RenderedPrompt> {
        self.run(case)
    }

    /// `encode_messages`: validate, merge tool messages, order tool results
    /// by their call order, process image blocks, then render. The order is
    /// load-bearing: results are sorted before images are processed, because
    /// the image order follows the final block order.
    ///
    /// A serving conversation with no tool turn, no two adjacent user turns
    /// and no structured content is already the post-transform list: every
    /// transform would only turn each text message into a single text block
    /// (and back), at the cost of several full copies of the prompt. The fast
    /// path renders the case's own list; [`Self::run_transformed`] is the
    /// reference the identity test compares it with.
    fn run(&self, case: &Case) -> Result<RenderedPrompt> {
        if case.recipe_serving && !needs_preprocessing(case) {
            return Self::checked(encode_text(&case.messages, 0, case)?);
        }
        self.run_transformed(case)
    }

    /// The full preprocessing path. [`Self::run`] takes the identity fast path
    /// for a serving conversation that needs none of it.
    fn run_transformed(&self, case: &Case) -> Result<RenderedPrompt> {
        // The checkpoint reference refused the image marker in text. The
        // pinned official encoder the serving path follows does not: a user or
        // tool-result text carrying `<｜image｜>` (or the older
        // `<｜deepseek_image｜>` spelling) is ordinary text and is encoded
        // without the added vocabulary, exactly like any other plain run. Only
        // the byte-for-byte reference-vector path keeps the refusal.
        if !case.recipe_serving {
            for message in case.context.iter().chain(&case.messages) {
                validate_no_image_tokens(message)?;
            }
        }
        let context = merge_tool_messages(case.context.clone());
        let messages = merge_tool_messages(case.messages.clone());
        let context_len = context.len();
        // Move both lists through the sort and the split; the previous form
        // cloned the whole message list twice more (`all` and `to_vec`) for no
        // gain.
        let mut sorted =
            sort_tool_results_by_call_order(context.into_iter().chain(messages).collect());
        let messages = sorted.split_off(context_len);
        let context = if sorted.is_empty() {
            Vec::new()
        } else {
            process_image_messages(sorted, !case.recipe_serving)?
        };
        let messages = process_image_messages(messages, !case.recipe_serving)?;
        let mut full = context;
        full.extend(messages);
        Self::checked(encode_text(&full, context_len, case)?)
    }

    /// Refuse a rendered prompt past the package's render limit.
    fn checked_len(total_bytes: usize) -> Result<()> {
        if total_bytes > crate::chat_jinja::MAX_RENDER_OUTPUT_BYTES {
            return Err(Error::Container(format!(
                "dsml prompt is {total_bytes} bytes, over the {}-byte render limit",
                crate::chat_jinja::MAX_RENDER_OUTPUT_BYTES
            )));
        }
        Ok(())
    }

    fn checked(prompt: RenderedPrompt) -> Result<RenderedPrompt> {
        Self::checked_len(prompt.text.len())?;
        Ok(prompt)
    }
}

/// Whether any preprocessing transform can change a serving render.
///
/// `merge_tool_messages` rewrites every user turn into a single text block and
/// merges a tool result into the preceding user turn; two adjacent user turns
/// merge; `sort_tool_results_by_call_order` can reorder a user turn's tool
/// results; `process_image_messages` rewrites structured blocks. A list with
/// none of those is already the render's input, and the transforms on it are
/// only allocations.
fn needs_preprocessing(case: &Case) -> bool {
    !case.context.is_empty()
        || case.messages.iter().any(|message| message.role == "tool")
        || case
            .messages
            .iter()
            .any(|message| !matches!(message.content, Content::Text(_)))
        || case
            .messages
            .windows(2)
            .any(|pair| pair[0].role == "user" && pair[1].role == "user")
}

/// One encoder case: messages plus the switches `encode_messages` takes.
#[derive(Debug, Clone, Default)]
pub struct Case {
    pub messages: Vec<DsmlMessage>,
    /// Prior turns the request does not pay for again. Serving always
    /// renders the whole conversation, so this stays empty there.
    pub context: Vec<DsmlMessage>,
    /// `thinking_mode == "thinking"`.
    pub thinking_mode: bool,
    /// `drop_thinking`, default true in the reference.
    pub drop_thinking: bool,
    pub reasoning_effort: Option<Effort>,
    /// The DSML tag separator the encoder writes inside tag names.
    tag_separator: String,
    /// `tool_choice` requires a call; open the tool-call block at the end.
    tool_choice_required: bool,
    /// Render with the production `deepseek-recipe` semantics (serving).
    /// The checkpoint's official vectors use the older `encoding.py` semantics,
    /// which this flag preserves for `render_case`.
    pub recipe_serving: bool,
}

impl Case {
    /// Map ember's serving model onto the encoder's. The image sentinel is
    /// carried, not interpreted.
    #[cfg(test)]
    fn from_serving(
        messages: &[Message],
        tools: Option<&[Json]>,
        opts: &RenderOptions,
        tag_separator: &str,
    ) -> Result<Self> {
        let mut mapped = Vec::with_capacity(messages.len());
        for message in messages {
            mapped.push(DsmlMessage {
                role: message.role.clone(),
                content: Content::Text(message.content.clone()),
                reasoning: message.reasoning.clone(),
                tool_calls: message
                    .tool_calls
                    .iter()
                    .map(|call| DsmlToolCall {
                        id: call.id.clone(),
                        name: call.name.clone(),
                        arguments: call.arguments.clone(),
                    })
                    .collect(),
                tool_call_id: message.tool_call_id.clone(),
                tools: Vec::new(),
                response_format: None,
                task: None,
                wo_eos: false,
            });
        }
        // A response format renders in the first system turn, like the tool
        // prompt. Insert the empty system turn the production encoder uses
        // when the conversation does not start with one.
        if opts.response_format.is_some() && mapped.first().is_none_or(|m| m.role != "system") {
            mapped.insert(
                0,
                DsmlMessage {
                    role: "system".into(),
                    ..DsmlMessage::default()
                },
            );
        }
        // The official API carries tool declarations on the system turn
        // (`load_cases` attaches them to the first message, and
        // `render_message` renders them only there). Attaching them anywhere
        // else would silently drop the declaration - refuse instead.
        if let Some(tools) = tools.filter(|t| !t.is_empty()) {
            if mapped.is_empty() {
                return Err(Error::Container("No messages provided.".into()));
            }
            // The production encoder renders the tool prompt in the first
            // system turn and inserts an empty system turn when the
            // conversation does not start with one.
            if mapped[0].role != "system" {
                mapped.insert(
                    0,
                    DsmlMessage {
                        role: "system".into(),
                        ..DsmlMessage::default()
                    },
                );
            }
            mapped[0].tools = tools.to_vec();
        }
        if let Some(format) = &opts.response_format {
            if let Some(first) = mapped.first_mut() {
                if first.role == "system" {
                    first.response_format = Some(format.clone());
                }
            }
        }
        Ok(Case {
            messages: mapped,
            context: Vec::new(),
            // The serving front end follows the official runtime's default
            // (thinking enabled) and honours an explicit request control. The
            // style is the one the selected package frontend carries, so a
            // caller that passes a chat-style frontend or opts in with
            // `enable_thinking: Some(false)` still gets chat mode.
            thinking_mode: opts
                .enable_thinking
                .unwrap_or(opts.style.thinking_by_default),
            // The official `drop_thinking` default is True: reasoning before
            // the last user turn is stripped unless the caller keeps it.
            drop_thinking: !opts.preserve_thinking.unwrap_or(false),
            reasoning_effort: match &opts.reasoning_effort {
                None => None,
                Some(text) => Some(Effort::parse(text)?),
            },
            tag_separator: tag_separator.to_owned(),
            tool_choice_required: opts.tool_choice_required,
            recipe_serving: true,
        })
    }

    /// Parse one official vector document: its `messages`, plus the
    /// `thinking_mode`, `reasoning_effort`, `context` and `tools` switches.
    pub fn from_vector(doc: &Json, tag_separator: &str) -> Result<Self> {
        // `load_cases`: a bare message array is one case with no switches;
        // `encode_case` then applies the caller default, chat mode.
        let doc = match doc {
            Json::Array(list) => {
                if list.first().and_then(|m| m.get("role")).is_some() {
                    &serde_json::json!({ "messages": list, "thinking_mode": "chat" })
                } else {
                    return Err(Error::Container(
                        "vector array holds no message objects".into(),
                    ));
                }
            }
            Json::Object(_) => doc,
            other => {
                return Err(Error::Container(format!(
                    "a vector must be a case object or a message array: {other}"
                )))
            }
        };
        let mut case = Case {
            tag_separator: tag_separator.to_owned(),
            ..Case::default()
        };
        if let Some(mode) = doc.get("thinking_mode").and_then(Json::as_str) {
            match mode {
                "thinking" => case.thinking_mode = true,
                "chat" => case.thinking_mode = false,
                other => {
                    return Err(Error::Container(format!(
                        "invalid thinking_mode {other:?}; expected \"chat\" or \"thinking\""
                    )))
                }
            }
        }
        if let Some(effort) = doc.get("reasoning_effort") {
            case.reasoning_effort = Some(Effort::from_json(effort)?);
        }
        case.context = doc
            .get("context")
            .and_then(Json::as_array)
            .map(|list| {
                list.iter()
                    .map(DsmlMessage::from_json)
                    .collect::<Result<Vec<_>>>()
            })
            .transpose()?
            .unwrap_or_default();
        let mut messages = Vec::new();
        for message in doc
            .get("messages")
            .and_then(Json::as_array)
            .ok_or_else(|| Error::Container("vector has no messages array".into()))?
        {
            messages.push(DsmlMessage::from_json(message)?);
        }
        // `load_cases` attaches the case's tools to the first message.
        if let Some(tools) = doc.get("tools").and_then(Json::as_array) {
            if messages.is_empty() {
                return Err(Error::Container(
                    "a vector with tools must contain at least one message".into(),
                ));
            }
            messages[0].tools = tools.clone();
        }
        case.messages = messages;
        Ok(case)
    }
}

/// The numeric reasoning effort (`encoding.py`, V4.1 change 2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Effort {
    Budget(u32),
    Low,
    /// `DEFAULT_REASONING_EFFORT = "high"`.
    #[default]
    High,
    Max,
}

impl Effort {
    fn parse(text: &str) -> Result<Self> {
        match text {
            "low" | "minimal" => Ok(Effort::Low),
            "high" | "medium" | "xhigh" => Ok(Effort::High),
            "max" | "ultra" => Ok(Effort::Max),
            other => other
                .parse::<u32>()
                .map(Effort::Budget)
                .map_err(|_| {
                    Error::Container(format!(
                        "invalid reasoning effort {other:?} for deepseek_v41; expected an \
                         integer in 1..=100 or one of \"low\", \"high\", \"max\""
                    ))
                })
                .and_then(Self::checked),
        }
    }

    fn from_json(value: &Json) -> Result<Self> {
        match value {
            Json::Number(n) => {
                let budget = n
                    .as_u64()
                    .and_then(|v| u32::try_from(v).ok())
                    .ok_or_else(|| Error::Container(format!("invalid reasoning effort {value}")))?;
                Self::Budget(budget).checked()
            }
            Json::String(text) => Self::parse(text),
            other => Err(Error::Container(format!(
                "invalid reasoning effort {other}; expected an integer or a string"
            ))),
        }
    }

    fn checked(self) -> Result<Self> {
        match self {
            Effort::Budget(n) if (1..=100).contains(&n) => Ok(self),
            Effort::Budget(n) => Err(Error::Container(format!(
                "invalid reasoning effort {n} for deepseek_v41; should be an integer within \
                 1..=100 or one of \"low\", \"high\", \"max\""
            ))),
            Effort::Low | Effort::High | Effort::Max => Ok(self),
        }
    }

    fn budget(self) -> u32 {
        match self {
            Effort::Budget(n) => n,
            Effort::Low => 50,
            Effort::High => 75,
            Effort::Max => 100,
        }
    }
}

/// One content block. Text is the common case; image blocks and merged tool
/// results are the structured forms.
#[derive(Debug, Clone, PartialEq)]
pub enum Block {
    Text(String),
    Image {
        url: String,
    },
    ToolResult {
        tool_use_id: String,
        content: ToolContent,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub enum ToolContent {
    Text(String),
    Blocks(Vec<Block>),
}

#[derive(Debug, Clone, PartialEq)]
pub enum Content {
    Text(String),
    Blocks(Vec<Block>),
}

impl Default for Content {
    fn default() -> Self {
        Content::Text(String::new())
    }
}

impl Content {
    fn into_blocks(self) -> Vec<Block> {
        match self {
            Content::Blocks(blocks) => blocks,
            Content::Text(text) => vec![Block::Text(text)],
        }
    }
}

/// One tool call an assistant turn carries.
#[derive(Debug, Clone, PartialEq)]
pub struct DsmlToolCall {
    /// The call id results are ordered by.
    pub id: Option<String>,
    pub name: String,
    /// The arguments object; the reference also tolerates a JSON string
    /// (including a double-encoded one).
    pub arguments: Json,
}

/// The encoder's own message model: one field per field `render_message`
/// reads.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct DsmlMessage {
    pub role: String,
    pub content: Content,
    pub reasoning: Option<String>,
    pub tool_calls: Vec<DsmlToolCall>,
    pub tool_call_id: Option<String>,
    /// Tool declarations this message carries (the system turn).
    pub tools: Vec<Json>,
    pub response_format: Option<Json>,
    pub task: Option<String>,
    pub wo_eos: bool,
}

impl DsmlMessage {
    fn from_json(doc: &Json) -> Result<Self> {
        let role = doc
            .get("role")
            .and_then(Json::as_str)
            .ok_or_else(|| Error::Container("vector message has no role".into()))?
            .to_owned();
        let mut content = match doc.get("content") {
            None | Some(Json::Null) => Content::Text(String::new()),
            Some(Json::String(text)) => Content::Text(text.clone()),
            Some(Json::Array(parts)) => Content::Blocks(blocks_from_json(parts)?),
            Some(other) => {
                return Err(Error::Container(format!(
                    "vector message content must be a string or an array of blocks: {other}"
                )))
            }
        };
        if let Some(parts) = doc.get("content_blocks").and_then(Json::as_array) {
            content = Content::Blocks(blocks_from_json(parts)?);
        }
        let tool_calls = doc
            .get("tool_calls")
            .and_then(Json::as_array)
            .map(|calls| {
                calls
                    .iter()
                    .map(|call| {
                        let function = call.get("function").ok_or_else(|| {
                            Error::Container("vector tool_call has no function".into())
                        })?;
                        let name =
                            function.get("name").and_then(Json::as_str).ok_or_else(|| {
                                Error::Container("vector tool_call has no name".into())
                            })?;
                        let arguments = match function.get("arguments") {
                            Some(Json::String(text)) => serde_json::from_str::<Json>(text)
                                .map_err(|error| {
                                    Error::Container(format!(
                                        "vector tool_call arguments are not valid JSON: {error}"
                                    ))
                                })?,
                            Some(other) => other.clone(),
                            None => Json::Object(serde_json::Map::new()),
                        };
                        Ok(DsmlToolCall {
                            id: call.get("id").and_then(Json::as_str).map(str::to_owned),
                            name: name.to_owned(),
                            arguments,
                        })
                    })
                    .collect::<Result<Vec<_>>>()
            })
            .transpose()?
            .unwrap_or_default();
        Ok(DsmlMessage {
            role,
            content,
            reasoning: doc
                .get("reasoning_content")
                .and_then(Json::as_str)
                .map(str::to_owned),
            tool_calls,
            tool_call_id: doc
                .get("tool_call_id")
                .and_then(Json::as_str)
                .map(str::to_owned),
            tools: doc
                .get("tools")
                .and_then(Json::as_array)
                .cloned()
                .unwrap_or_default(),
            response_format: doc.get("response_format").cloned(),
            task: doc.get("task").and_then(Json::as_str).map(str::to_owned),
            wo_eos: doc.get("wo_eos").and_then(Json::as_bool).unwrap_or(false),
        })
    }
}

fn blocks_from_json(parts: &[Json]) -> Result<Vec<Block>> {
    parts.iter().map(block_from_json).collect()
}

fn block_from_json(doc: &Json) -> Result<Block> {
    let kind = doc
        .get("type")
        .and_then(Json::as_str)
        .ok_or_else(|| Error::Container("vector content block has no type".into()))?;
    match kind {
        "text" => Ok(Block::Text(
            doc.get("text")
                .and_then(Json::as_str)
                .unwrap_or("")
                .to_owned(),
        )),
        "image" => {
            for key in ["source", "url", "data"] {
                if let Some(value) = doc.get(key) {
                    return Ok(Block::Image {
                        url: value.to_string(),
                    });
                }
            }
            Err(Error::Container(
                "image block does not contain a valid source".into(),
            ))
        }
        "image_url" => {
            let url = match doc.get("image_url") {
                Some(Json::String(url)) => url.clone(),
                Some(object) => object
                    .get("url")
                    .and_then(Json::as_str)
                    .unwrap_or("")
                    .to_owned(),
                _ => String::new(),
            };
            if url.is_empty() {
                return Err(Error::Container(
                    "image block does not contain a valid source".into(),
                ));
            }
            Ok(Block::Image { url })
        }
        "tool_result" => {
            let content = match doc.get("content") {
                Some(Json::String(text)) => ToolContent::Text(text.clone()),
                Some(Json::Array(parts)) => ToolContent::Blocks(blocks_from_json(parts)?),
                _ => ToolContent::Text(String::new()),
            };
            Ok(Block::ToolResult {
                tool_use_id: doc
                    .get("tool_use_id")
                    .and_then(Json::as_str)
                    .unwrap_or("")
                    .to_owned(),
                content,
            })
        }
        other => Err(Error::Container(format!(
            "vector content block type {other:?} is not supported"
        ))),
    }
}

/// `_validate_no_image_sp_tokens` for the reference vectors: the checkpoint
/// encoder refuses a user-supplied image marker. The serving path follows the
/// pinned official encoder instead, which treats the spelling as plain text.
///
/// The message never repeats the control spelling: a client that carries an
/// error into its next turn must not turn the error into a new refusal.
fn validate_no_image_tokens(message: &DsmlMessage) -> Result<()> {
    if let Content::Text(text) = &message.content {
        if text.contains(LEGACY_IMAGE_PLACEHOLDER) || text.contains(OFFICIAL_IMAGE_PLACEHOLDER) {
            return Err(Error::Container(
                "message content contains an image special token; images should be provided as \
                 image content blocks"
                    .into(),
            ));
        }
    }
    if let Some(reasoning) = &message.reasoning {
        if reasoning.contains(LEGACY_IMAGE_PLACEHOLDER)
            || reasoning.contains(OFFICIAL_IMAGE_PLACEHOLDER)
        {
            return Err(Error::Container(
                "reasoning_content contains an image special token".into(),
            ));
        }
    }
    Ok(())
}

/// `merge_tool_messages`: V4.1 has no standalone tool role; results become
/// `<tool_result>` blocks inside the preceding user turn.
fn merge_tool_messages(messages: Vec<DsmlMessage>) -> Vec<DsmlMessage> {
    let mut merged: Vec<DsmlMessage> = Vec::new();
    for message in messages {
        match message.role.as_str() {
            "tool" => {
                let mut message = message;
                let content = std::mem::take(&mut message.content);
                let block = Block::ToolResult {
                    tool_use_id: message.tool_call_id.clone().unwrap_or_default(),
                    content: match content {
                        Content::Blocks(blocks) => ToolContent::Blocks(blocks),
                        Content::Text(text) => ToolContent::Text(text),
                    },
                };
                let attach = matches!(merged.last(), Some(last) if last.role == "user"
                    && matches!(last.content, Content::Blocks(_)));
                if attach {
                    if let Some(Content::Blocks(blocks)) =
                        merged.last_mut().map(|message| &mut message.content)
                    {
                        blocks.push(block);
                    }
                } else {
                    merged.push(DsmlMessage {
                        role: "user".into(),
                        content: Content::Blocks(vec![block]),
                        ..DsmlMessage::default()
                    });
                }
            }
            "user" => {
                let mut message = message;
                let blocks = std::mem::take(&mut message.content).into_blocks();
                let attach = match merged.last() {
                    Some(last) => {
                        last.role == "user"
                            && matches!(last.content, Content::Blocks(_))
                            && last.task.is_none()
                    }
                    None => false,
                };
                if attach {
                    if let Some(Content::Blocks(existing)) =
                        merged.last_mut().map(|message| &mut message.content)
                    {
                        existing.extend(blocks);
                    }
                } else {
                    message.content = Content::Blocks(blocks);
                    merged.push(message);
                }
            }
            _ => merged.push(message),
        }
    }
    merged
}

/// `sort_tool_results_by_call_order`: inside one user turn, order the
/// `<tool_result>` blocks by the call order of the assistant turn before them.
fn sort_tool_results_by_call_order(mut messages: Vec<DsmlMessage>) -> Vec<DsmlMessage> {
    let mut order: Vec<(String, usize)> = Vec::new();
    for message in &mut messages {
        match message.role.as_str() {
            "assistant" if !message.tool_calls.is_empty() => {
                order.clear();
                for (index, call) in message.tool_calls.iter().enumerate() {
                    if let Some(id) = call.id.as_deref().filter(|id| !id.is_empty()) {
                        order.push((id.to_owned(), index));
                    }
                }
            }
            "user" => {
                let Content::Blocks(blocks) = &mut message.content else {
                    continue;
                };
                let tool_results = blocks
                    .iter()
                    .filter(|block| matches!(block, Block::ToolResult { .. }))
                    .count();
                if tool_results > 1 && !order.is_empty() {
                    let mut sorted: Vec<Block> = blocks
                        .iter()
                        .filter(|block| matches!(block, Block::ToolResult { .. }))
                        .cloned()
                        .collect();
                    sorted.sort_by_key(|block| match block {
                        Block::ToolResult { tool_use_id, .. } => order
                            .iter()
                            .find(|(id, _)| id == tool_use_id)
                            .map(|(_, index)| *index)
                            .unwrap_or(0),
                        _ => 0,
                    });
                    let mut next = 0usize;
                    for block in blocks.iter_mut() {
                        if matches!(block, Block::ToolResult { .. }) {
                            *block = sorted[next].clone();
                            next += 1;
                        }
                    }
                }
            }
            _ => {}
        }
    }
    messages
}

/// `process_image_messages`: validate that text blocks do not spoof image
/// placeholders while keeping genuine `Block::Image` entries intact so the
/// renderer can emit them as explicit `special_ranges`.
fn process_image_messages(
    messages: Vec<DsmlMessage>,
    refuse_markers: bool,
) -> Result<Vec<DsmlMessage>> {
    let mut out = Vec::with_capacity(messages.len());
    for mut message in messages {
        let blocks = match std::mem::take(&mut message.content) {
            Content::Blocks(blocks) => blocks,
            other => {
                // Plain text is already the rendered form: put it back.
                message.content = other;
                out.push(message);
                continue;
            }
        };
        message.content = Content::Blocks(process_image_blocks(blocks, refuse_markers)?);
        out.push(message);
    }
    Ok(out)
}

fn process_image_blocks(blocks: Vec<Block>, refuse_markers: bool) -> Result<Vec<Block>> {
    let mut out = Vec::with_capacity(blocks.len());
    for block in blocks {
        match block {
            Block::ToolResult {
                tool_use_id,
                content: ToolContent::Blocks(nested),
            } => out.push(Block::ToolResult {
                tool_use_id,
                content: ToolContent::Blocks(process_image_blocks(nested, refuse_markers)?),
            }),
            Block::Text(text) => {
                if refuse_markers
                    && (text.contains(LEGACY_IMAGE_PLACEHOLDER)
                        || text.contains(OFFICIAL_IMAGE_PLACEHOLDER))
                {
                    // Never echo the control spelling: an agent that quotes
                    // this error back into its next turn would poison the
                    // conversation.
                    return Err(Error::Container(
                        "text block contains an image placeholder: images should be separate \
                         content blocks"
                            .into(),
                    ));
                }
                out.push(Block::Text(text));
            }
            other => out.push(other),
        }
    }
    Ok(out)
}

/// `find_last_user_index`: mid-conversation system messages count as user
/// turns; a user turn holding only tool results does not. `usize::MAX` when
/// no turn qualifies.
fn find_last_user_index(messages: &[DsmlMessage]) -> usize {
    for (index, message) in messages.iter().enumerate().rev() {
        let is_turn = message.role == "user" || (message.role == "system" && index > 0);
        if !is_turn {
            continue;
        }
        if let Content::Blocks(blocks) = &message.content {
            if !blocks
                .iter()
                .any(|block| matches!(block, Block::Text(_) | Block::Image { .. }))
            {
                continue;
            }
        }
        return index;
    }
    usize::MAX
}

/// `_drop_thinking_messages`: the checkpoint reference drops non-essential
/// messages before the last user turn when thinking is dropped.
fn drop_thinking_messages(messages: &[DsmlMessage]) -> Vec<DsmlMessage> {
    let last_user = find_last_user_index(messages);
    messages
        .iter()
        .enumerate()
        .map(|(index, message)| (index, message.clone()))
        .filter_map(|(index, mut message)| {
            let keep = matches!(
                message.role.as_str(),
                "user" | "system" | "tool" | "latest_reminder" | "direct_search_results"
            ) || index >= last_user;
            if keep {
                Some(message)
            } else if message.role == "assistant" {
                message.reasoning = None;
                Some(message)
            } else {
                None
            }
        })
        .collect()
}

/// `_encode_messages_text`.
fn encode_text(full: &[DsmlMessage], context_len: usize, case: &Case) -> Result<RenderedPrompt> {
    let mut prompt = Out::default();
    if case.context.is_empty() {
        prompt.special(BOS);
    }
    // The reference keeps reasoning when the conversation renders a tool
    // prompt, and drops it otherwise. That is a rendering decision, not a
    // message filter: every message is still rendered.
    let has_tools = full.iter().any(|message| !message.tools.is_empty());
    let effective_drop = case.drop_thinking && !has_tools;
    // A serving render never takes the drop-thinking pass, and the case
    // already owns the message list: borrow it rather than cloning the whole
    // conversation just to index it. The `dropped` binding keeps the filtered
    // vector path's list alive for the render loop.
    let dropped;
    let (render_from, dropped_context_len): (&[DsmlMessage], usize) =
        if !case.recipe_serving && case.thinking_mode && effective_drop {
            dropped = drop_thinking_messages(full);
            (
                dropped.as_slice(),
                drop_thinking_messages(&case.context).len(),
            )
        } else {
            (full, context_len)
        };
    let mut leading_system_end = None;
    let mut leading_system = true;
    let mut shared_context_end = None;
    for index in dropped_context_len..render_from.len() {
        let msg_start = prompt.text.len();
        prompt.append(render_message(index, render_from, case, effective_drop)?);
        let msg = &render_from[index];
        if leading_system {
            if msg.role == "system" {
                leading_system_end = Some(prompt.text.len());
            } else {
                leading_system = false;
            }
        }
        // Mirror `render_serving_direct`: look at the preceding message across
        // the `dropped_context_len` boundary (`index > 0`), not only within the
        // appended suffix, and keep `<system-reminder>` frames from advancing
        // `shared_context_end` past a direct user prompt.
        let prev_is_assistant = index > 0 && render_from[index - 1].role == "assistant";
        let prev_is_context_user =
            index == dropped_context_len && index > 0 && render_from[index - 1].role == "user";
        shared_context_end = if case.recipe_serving && msg.role == "user" && msg.task.is_none() {
            match &msg.content {
                Content::Blocks(blocks) => {
                    let placeholder = image_placeholder(case.recipe_serving);
                    let mut prefix_out = render_message_prefix(index, &msg.role, case);
                    prefix_out.special(USER_SP);
                    let content_start = msg_start + prefix_out.text.len();
                    blocks_shared_context_end(
                        blocks,
                        msg_start,
                        content_start,
                        placeholder,
                        prev_is_assistant,
                        prev_is_context_user,
                    )
                }
                Content::Text(text)
                    if prev_is_assistant
                        || (prev_is_context_user && !is_system_reminder_frame(text)) =>
                {
                    Some(msg_start)
                }
                _ => None,
            }
        } else {
            None
        };
    }
    let replay_end = append_generation_tail(&mut prompt, case, has_tools);
    Ok(RenderedPrompt {
        text: prompt.text,
        special_ranges: prompt.special_ranges,
        replay_end,
        leading_system_end,
        shared_context_end,
        continues_marker: continues_marker(case, has_tools),
    })
}

/// Append the production generation prompt after the rendered messages.
///
/// The header is the last rendered bytes every replay reproduces. The marker
/// after it is not: the next render chooses it from the client's history (an
/// assistant turn whose reasoning was dropped renders the closed marker), and
/// a forced tool choice appends its call-block prefix after the marker.
fn append_generation_tail(prompt: &mut Out, case: &Case, has_tools: bool) -> Option<usize> {
    if !case.recipe_serving {
        return None;
    }
    prompt.special(ASSISTANT_SP);
    let replay_end = Some(prompt.abs_len());
    prompt.special(if case.thinking_mode {
        THINK_OPEN
    } else {
        THINK_CLOSE
    });
    if case.tool_choice_required && has_tools {
        prompt.plain("\n\n<");
        prompt.special(DSML);
        prompt.plain(" calls>\n");
    }
    replay_end
}

/// `render_message`: one message of a full-fidelity (vector) render. A
/// serving case takes [`render_serving_message`] instead, which is the same
/// role blocks without the vector-only lookahead and generation prompt.
fn render_message(
    index: usize,
    messages: &[DsmlMessage],
    case: &Case,
    drop_thinking: bool,
) -> Result<Out> {
    if case.recipe_serving {
        return render_serving_message(index, &messages[index], case, drop_thinking);
    }
    let message = &messages[index];
    let role = message.role.as_str();
    let mut prompt = render_message_prefix(index, role, case);
    if !render_role_block(index, message, case, &mut prompt)? {
        // The checkpoint reference opens the assistant marker from the
        // preceding turn; this branch keeps its official-vector bytes.
        let last_user = find_last_user_index(messages);
        let prev_has_task = index > 0 && messages[index - 1].task.is_some();
        if case.thinking_mode && !prev_has_task && (!drop_thinking || index >= last_user) {
            if let Some(reasoning) = &message.reasoning {
                prompt.assistant_plain(reasoning);
            }
            prompt.special(THINK_CLOSE);
        }
        prompt.assistant_plain(&text_of(message));
        if !message.tool_calls.is_empty() {
            prompt.append(render_tool_calls(&message.tool_calls, &case.tag_separator)?);
        }
        if !message.wo_eos {
            prompt.special(EOS);
        }
    }

    let last_user = find_last_user_index(messages);
    let next_is_turn = messages
        .get(index + 1)
        .map(|next| !matches!(next.role.as_str(), "assistant" | "latest_reminder"))
        .unwrap_or(false);
    if next_is_turn {
        return Ok(prompt);
    }
    if message.task.is_none() && (role == "user" || (role == "system" && index > 0)) {
        prompt.special(ASSISTANT_SP);
        if case.thinking_mode && (!drop_thinking || index >= last_user) {
            prompt.special(THINK_OPEN);
        } else {
            prompt.special(THINK_CLOSE);
        }
    }
    render_task(message, case, &mut prompt)?;
    Ok(prompt)
}

/// The production (serving) render of one message.
///
/// It writes the same role blocks as [`render_message`] but the assistant
/// marker is the production one (open only when the reasoning block carries
/// bytes), and there is no vector-only generation-prompt postlude. `index` is
/// the message's position in the full conversation, so a continuation that
/// renders only a suffix still gets the index-0 and reasoning rules right.
fn render_serving_message(
    index: usize,
    message: &DsmlMessage,
    case: &Case,
    drop_thinking: bool,
) -> Result<Out> {
    let mut prompt = render_message_prefix(index, &message.role, case);
    if !render_role_block(index, message, case, &mut prompt)? {
        // The production encoder renders the assistant marker itself. The
        // marker is the thinking-open token only when the reasoning block
        // carries bytes; an empty block renders the closed marker.
        let mut reasoning_block = Out::default();
        if case.thinking_mode && index > 0 && !drop_thinking {
            if let Some(reasoning) = &message.reasoning {
                reasoning_block.assistant_plain(reasoning);
            }
            reasoning_block.special(THINK_CLOSE);
        }
        prompt.special(ASSISTANT_SP);
        prompt.special(if reasoning_block.text.is_empty() {
            THINK_CLOSE
        } else {
            THINK_OPEN
        });
        prompt.append(reasoning_block);
        prompt.assistant_plain(&text_of(message));
        if !message.tool_calls.is_empty() {
            prompt.append(render_tool_calls(&message.tool_calls, &case.tag_separator)?);
        }
        if !message.wo_eos {
            prompt.special(EOS);
        }
    }
    render_task(message, case, &mut prompt)?;
    Ok(prompt)
}

/// The reasoning-effort preamble and the index-0 system marker both renderers
/// write before a role block.
fn render_message_prefix(index: usize, role: &str, case: &Case) -> Out {
    let mut prompt = Out::default();
    let effort = case.reasoning_effort.unwrap_or_default();
    let effort_prefix = if index == 0 && case.thinking_mode {
        fill(
            REASONING_EFFORT_TEMPLATE,
            &[("budget", &effort.budget().to_string())],
        )
    } else {
        String::new()
    };
    if index == 0 && (!effort_prefix.is_empty() || role == "system") {
        prompt.special(SYSTEM_SP);
    }
    prompt.plain(&effort_prefix);
    prompt
}

/// Every role except `assistant`, whose marker differs between the serving and
/// the vector renderer. Returns false when the caller must write the assistant
/// block itself.
fn render_role_block(
    index: usize,
    message: &DsmlMessage,
    case: &Case,
    prompt: &mut Out,
) -> Result<bool> {
    match message.role.as_str() {
        "system" => {
            if index > 0 {
                prompt.special(SYSTEM_SP);
            }
            render_text_and_images_into(prompt, message, image_placeholder(case.recipe_serving));
            if !message.tools.is_empty() {
                prompt.plain("\n\n");
                render_tools_into(
                    prompt,
                    &message.tools,
                    &case.tag_separator,
                    case.recipe_serving,
                )?;
            }
            if let Some(format) = &message.response_format {
                prompt.plain("\n\n");
                prompt.plain(&fill(
                    RESPONSE_FORMAT_TEMPLATE,
                    &[("schema", &python_dumps(format)?)],
                ));
            }
        }
        "user" => {
            prompt.special(USER_SP);
            render_user_content_into(prompt, message, image_placeholder(case.recipe_serving));
        }
        "latest_reminder" => {
            prompt.special(LATEST_REMINDER_SP);
            render_text_and_images_into(prompt, message, image_placeholder(case.recipe_serving));
        }
        "tool" => {
            return Err(Error::Container(
                "deepseek_v41 merges tool messages into user; preprocess with \
                 merge_tool_messages()"
                    .into(),
            ));
        }
        "assistant" => return Ok(false),
        other => {
            return Err(Error::Container(format!(
                "unknown message role {other:?} in the DeepSeek V4.1 encoder"
            )))
        }
    }
    Ok(true)
}

/// Quick-instruction tasks are not part of the V4.1 production encoder; keep
/// ember's task suffix for the packages that use it.
fn render_task(message: &DsmlMessage, case: &Case, prompt: &mut Out) -> Result<()> {
    let Some(task) = &message.task else {
        return Ok(());
    };
    let token = TASK_TOKENS
        .iter()
        .find(|(name, _)| name == task)
        .map(|(_, token)| *token)
        .ok_or_else(|| {
            Error::Container(format!(
                "invalid task '{task}'; valid tasks are action, query, authority, domain, \
                 title, read_url"
            ))
        })?;
    if task != "action" {
        prompt.special(token);
    } else {
        prompt.special(ASSISTANT_SP);
        prompt.special(if case.thinking_mode {
            THINK_OPEN
        } else {
            THINK_CLOSE
        });
        prompt.special(token);
    }
    Ok(())
}

/// Render text and image blocks for non-user roles (`system`,
/// `latest_reminder`), preserving genuine `Block::Image` entries as explicit
/// `special_ranges` joined by blank lines.
fn render_text_and_images_into(prompt: &mut Out, message: &DsmlMessage, placeholder: &str) {
    match &message.content {
        Content::Text(text) => prompt.plain(text),
        Content::Blocks(blocks) => {
            let mut emitted = 0usize;
            for block in blocks {
                match block {
                    Block::Text(text) => {
                        if emitted > 0 {
                            prompt.plain("\n\n");
                        }
                        prompt.plain(text);
                        emitted += 1;
                    }
                    Block::Image { .. } => {
                        if emitted > 0 {
                            prompt.plain("\n\n");
                        }
                        prompt.special(placeholder);
                        emitted += 1;
                    }
                    Block::ToolResult { .. } => {}
                }
            }
        }
    }
}

/// The text a role renders: block content joins its text blocks with one
/// blank line (the reference sets the same joined text on the message).
fn text_of(message: &DsmlMessage) -> String {
    match &message.content {
        Content::Text(text) => text.clone(),
        Content::Blocks(blocks) => blocks
            .iter()
            .filter_map(|block| match block {
                Block::Text(text) => Some(text.clone()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n\n"),
    }
}

/// Whether a user-role message carries a plugin-injected `<system-reminder>`
/// frame (such as workspace instructions, skill catalogs, runtime context, or
/// clock reminders).
#[inline]
fn is_system_reminder_frame(content: &str) -> bool {
    let trimmed = content.trim();
    trimmed.starts_with("<system-reminder>") && trimmed.ends_with("</system-reminder>")
}

/// Update `shared_context_end` across a `user -> user` boundary inside a
/// consecutive `user`/`tool` run.
///
/// - A `<system-reminder>` user message never advances the boundary: leading
///   reminders (such as `AGENTS.md` and `<available_skills>`) stay grouped ahead
///   of the first direct user prompt, and trailing per-turn reminders (such as
///   runtime context or clock) never overwrite the boundary past a cell's unique
///   task prompt or shadow `leading_system_boundary`.
/// - The first transition out of leading `<system-reminder>` messages into a
///   direct user prompt locks `shared_context_end` before that direct prompt so
///   multi-part user prompts keep the shared prefix boundary.
/// - Non-reminder harnesses (`[system, user(repo_map), user(task)]`,
///   `[user(h1), user(h2), user(task)]`) retain exact existing behavior.
#[inline]
fn advance_user_run_shared_context_end(
    shared_context_end: &mut Option<usize>,
    locked_after_leading_reminder: &mut bool,
    prev_was_reminder: bool,
    cur_content: &str,
    boundary_offset: usize,
) {
    if is_system_reminder_frame(cur_content) {
        return;
    }
    if !*locked_after_leading_reminder {
        *shared_context_end = Some(boundary_offset);
        if prev_was_reminder {
            *locked_after_leading_reminder = true;
        }
    }
}

fn blocks_shared_context_end(
    blocks: &[Block],
    msg_start: usize,
    content_start: usize,
    placeholder: &str,
    prev_is_assistant: bool,
    prev_is_context_user: bool,
) -> Option<usize> {
    let first = blocks.first()?;
    let mut shared_context_end = match first {
        Block::Text(text)
            if prev_is_assistant || (prev_is_context_user && !is_system_reminder_frame(text)) =>
        {
            Some(msg_start)
        }
        _ => None,
    };
    let mut locked_after_leading_reminder = false;
    let mut cursor = content_start;
    let mut scratch = Out::default();
    for (k, block) in blocks.iter().enumerate() {
        if k > 0 {
            match (&blocks[k - 1], block) {
                (Block::Text(prev_text), Block::Text(cur_text)) => {
                    advance_user_run_shared_context_end(
                        &mut shared_context_end,
                        &mut locked_after_leading_reminder,
                        is_system_reminder_frame(prev_text),
                        cur_text,
                        cursor,
                    );
                }
                _ => {
                    shared_context_end = None;
                    locked_after_leading_reminder = false;
                }
            }
            cursor += 2;
        }
        match block {
            Block::Text(text) => cursor += text.len(),
            Block::Image { .. } => cursor += placeholder.len(),
            Block::ToolResult { .. } => {
                scratch.text.clear();
                scratch.special_ranges.clear();
                render_user_block_into(&mut scratch, block, placeholder);
                cursor += scratch.text.len();
            }
        }
    }
    shared_context_end
}

fn render_user_block_into(prompt: &mut Out, block: &Block, placeholder: &str) {
    match block {
        Block::Text(text) => prompt.plain(text),
        Block::Image { .. } => prompt.special(placeholder),
        Block::ToolResult { content, .. } => {
            prompt.plain("<tool_result>");
            match content {
                ToolContent::Text(text) => prompt.plain(text),
                ToolContent::Blocks(inner_blocks) => {
                    for (inner_index, inner) in inner_blocks.iter().enumerate() {
                        if inner_index > 0 {
                            prompt.plain("\n\n");
                        }
                        match inner {
                            Block::Text(text) => prompt.plain(text),
                            Block::Image { .. } => prompt.special(placeholder),
                            other => {
                                prompt.plain(&format!("[Unsupported {}]", block_kind(other)));
                            }
                        }
                    }
                }
            }
            prompt.plain("</tool_result>");
        }
    }
}

/// The user turn renders every block: text as plain text, image blocks as
/// explicit special-token placeholders, tool results in their wrapper (also
/// preserving nested image blocks as explicit placeholders), and anything else
/// named as unsupported.
fn render_user_content_into(prompt: &mut Out, message: &DsmlMessage, placeholder: &str) {
    match &message.content {
        Content::Text(text) => prompt.plain(text),
        Content::Blocks(blocks) => {
            for (index, block) in blocks.iter().enumerate() {
                if index > 0 {
                    prompt.plain("\n\n");
                }
                render_user_block_into(prompt, block, placeholder);
            }
        }
    }
}

fn block_kind(block: &Block) -> &'static str {
    match block {
        Block::Text(_) => "text",
        Block::Image { .. } => "image",
        Block::ToolResult { .. } => "tool_result",
    }
}

/// Whether a tool declaration opts into deferred loading (`defer_loading: true`
/// either on the tool wrapper or inside `function`), omitting its schema from
/// the initial `### Available Tool Schemas` block.
fn is_tool_deferred(tool: &Json) -> bool {
    let Some(object) = tool.as_object() else {
        return false;
    };
    if object.get("defer_loading").and_then(Json::as_bool) == Some(true) {
        return true;
    }
    object
        .get("function")
        .and_then(Json::as_object)
        .and_then(|f| f.get("defer_loading"))
        .and_then(Json::as_bool)
        == Some(true)
}

fn space_tools_prefix() -> &'static Out {
    static PREFIX: OnceLock<Out> = OnceLock::new();
    PREFIX.get_or_init(|| {
        let mut out = Out {
            base_offset: 0,
            text: String::with_capacity(TOOLS_PREFIX.len() + 64),
            special_ranges: Vec::with_capacity(12),
        };
        out.filled(
            TOOLS_PREFIX,
            &[("sep", " ")],
            &[
                ("dsml", DSML),
                ("think_open", THINK_OPEN),
                ("think_close", THINK_CLOSE),
            ],
        );
        out
    })
}

fn render_tools_into(
    out: &mut Out,
    tools: &[Json],
    tag_separator: &str,
    recipe_serving: bool,
) -> Result<()> {
    if tag_separator == " " {
        out.append_ref(space_tools_prefix());
    } else {
        out.filled(
            TOOLS_PREFIX,
            &[("sep", tag_separator)],
            &[
                ("dsml", DSML),
                ("think_open", THINK_OPEN),
                ("think_close", THINK_CLOSE),
            ],
        );
    }
    let mut emitted = 0usize;
    for tool in tools {
        if recipe_serving && is_tool_deferred(tool) {
            continue;
        }
        if emitted != 0 {
            out.plain("\n");
        }
        if recipe_serving {
            append_serving_tool(&mut out.text, tool)?;
        } else {
            append_python_json(&mut out.text, &tool_from_openai_format_legacy(tool)?)?;
        }
        emitted += 1;
    }
    out.plain(TOOLS_SUFFIX);
    Ok(())
}

/// The function document the tool prompt serializes. The production encoder
/// lists exactly the name, description and parameter schema; the OpenAI
/// envelope and `strict` are request controls, not prompt material.
fn append_serving_tool(text: &mut String, tool: &Json) -> Result<()> {
    let object = tool.as_object().ok_or_else(|| {
        Error::Container("a tool declaration must be an object with a function".into())
    })?;
    let function = object
        .get("function")
        .and_then(Json::as_object)
        .ok_or_else(|| {
            Error::Container("a tool declaration must carry its function object".into())
        })?;
    let name = function
        .get("name")
        .and_then(Json::as_str)
        .ok_or_else(|| Error::Container("a tool function must carry a name".into()))?;
    let description = function
        .get("description")
        .and_then(Json::as_str)
        .unwrap_or("");
    append_python_tool(text, name, description, function.get("parameters"))
}

/// The checkpoint reference's function document: the declared function object
/// as written, including keys such as `strict` and any namespace merge.
fn tool_from_openai_format_legacy(tool: &Json) -> Result<Json> {
    let object = tool.as_object().ok_or_else(|| {
        Error::Container("a tool declaration must be an object with a function".into())
    })?;
    let mut function = object.get("function").cloned().ok_or_else(|| {
        Error::Container("a tool declaration must carry its function object".into())
    })?;
    let map = function.as_object_mut().ok_or_else(|| {
        Error::Container("a tool declaration's function must be an object".into())
    })?;
    let (namespace, description) = match object.get("namespace") {
        Some(Json::String(name)) => (Some(name.clone()), None),
        Some(value) => (
            value.get("name").and_then(Json::as_str).map(str::to_owned),
            value
                .get("description")
                .and_then(Json::as_str)
                .map(str::to_owned),
        ),
        None => (None, None),
    };
    let name = map
        .get("name")
        .and_then(Json::as_str)
        .ok_or_else(|| Error::Container("a tool function must carry a name".into()))?
        .to_owned();
    let (namespace, name) = split_tool_name(&name, namespace.as_deref())?;
    if let Some(description) = description {
        let existing = map.get("description").and_then(Json::as_str).unwrap_or("");
        map.insert(
            "description".into(),
            Json::String(format!("{description}\n{existing}")),
        );
    }
    map.insert(
        "name".into(),
        Json::String(match namespace {
            None => name,
            Some(namespace) => format!("{namespace}::{name}"),
        }),
    );
    Ok(function)
}

/// `_split_tool_name`.
fn split_tool_name(name: &str, namespace: Option<&str>) -> Result<(Option<String>, String)> {
    let (namespace, name) = match name.split_once("::") {
        None => (namespace.map(str::to_owned), name.to_owned()),
        Some((prefix, bare)) => {
            if let Some(explicit) = namespace {
                if explicit != prefix {
                    return Err(Error::Container(format!(
                        "conflicting tool namespaces: {explicit} != {prefix}"
                    )));
                }
            }
            (Some(prefix.to_owned()), bare.to_owned())
        }
    };
    if name.contains("::") {
        return Err(Error::Container(format!(
            "tool name must not contain '::': {name}"
        )));
    }
    if namespace
        .as_deref()
        .is_some_and(|namespace| namespace.contains("::"))
    {
        return Err(Error::Container(format!(
            "tool namespace must not contain '::': {}",
            namespace.unwrap_or_default()
        )));
    }
    Ok((namespace, name))
}

/// `_tool_name_for_encoding` for one call.
fn tool_name_for_encoding(call: &DsmlToolCall) -> Result<String> {
    let (namespace, name) = split_tool_name(&call.name, None)?;
    Ok(match namespace {
        None => name,
        Some(namespace) => format!("{namespace}::{name}"),
    })
}

/// `render_tool_calls`: the DSML block of an assistant turn.
fn render_tool_calls(calls: &[DsmlToolCall], tag_separator: &str) -> Result<Out> {
    let mut invocations: Vec<Out> = Vec::with_capacity(calls.len());
    for call in calls {
        let arguments = encode_arguments_to_dsml(call, tag_separator)?;
        let mut invocation = Out::default();
        invocation.filled(
            "<{dsml}{invoke} name=\"{name}\">\n",
            &[
                ("invoke", &tag(tag_separator, "invoke")),
                ("name", &tool_name_for_encoding(call)?),
            ],
            &[("dsml", DSML)],
        );
        invocation.append(arguments);
        invocation.plain("\n");
        invocation.filled(
            "</{dsml}{invoke}>",
            &[("invoke", &tag(tag_separator, "invoke"))],
            &[("dsml", DSML)],
        );
        invocations.push(invocation);
    }
    let mut out = Out::default();
    out.plain("\n\n");
    out.filled(
        "<{dsml}{calls}>\n",
        &[("calls", &tag(tag_separator, "calls"))],
        &[("dsml", DSML)],
    );
    for (index, invocation) in invocations.into_iter().enumerate() {
        if index > 0 {
            out.plain("\n");
        }
        out.append(invocation);
    }
    out.plain("\n");
    out.filled(
        "</{dsml}{calls}>",
        &[("calls", &tag(tag_separator, "calls"))],
        &[("dsml", DSML)],
    );
    Ok(out)
}

/// Direct zero-clone serving render over `&[Message]`.
///
/// Produces byte-for-byte identical output (`text`, `special_ranges`,
/// `replay_end`, `leading_system_end`, `continues_marker`) to
/// `Case::from_serving` + `DsmlEncoder::run_transformed`, without cloning the
/// conversation into `Vec<DsmlMessage>`, rebuilding merged/sorted `Vec<Block>`
/// copies, or allocating per-message/per-call `Out` buffers.
#[derive(Clone, Copy)]
struct RenderedPrefixRef<'a> {
    text: &'a str,
    special_ranges: &'a [std::ops::Range<usize>],
    leading_system_end: Option<usize>,
}

enum ServingContinuation<'a> {
    None,
    FullPrefix {
        prefix: RenderedPrefixRef<'a>,
        last_role: Option<&'a str>,
        declared_tools: bool,
    },
    SuffixOnly {
        prefix_len: usize,
        leading_system_end: Option<usize>,
        last_role: Option<&'a str>,
        declared_tools: bool,
    },
}

impl<'a> ServingContinuation<'a> {
    #[inline]
    fn is_some(&self) -> bool {
        !matches!(self, Self::None)
    }

    #[inline]
    fn declared_tools(&self) -> Option<bool> {
        match *self {
            Self::None => None,
            Self::FullPrefix { declared_tools, .. } | Self::SuffixOnly { declared_tools, .. } => {
                Some(declared_tools)
            }
        }
    }

    #[inline]
    fn last_role(&self) -> Option<&'a str> {
        match *self {
            Self::None => None,
            Self::FullPrefix { last_role, .. } | Self::SuffixOnly { last_role, .. } => last_role,
        }
    }
}

fn render_serving_direct(
    messages: &[Message],
    tools: Option<&[Json]>,
    opts: &RenderOptions,
    encoder: &DsmlEncoder,
    continuation: ServingContinuation<'_>,
) -> Result<RenderedPrompt> {
    let tag_separator = encoder.tag_separator();
    let thinking_mode = opts
        .enable_thinking
        .unwrap_or(opts.style.thinking_by_default);
    let drop_thinking = !opts.preserve_thinking.unwrap_or(false);
    let reasoning_effort = match &opts.reasoning_effort {
        None => None,
        Some(text) => Some(Effort::parse(text)?),
    };
    let tools_slice = tools.filter(|t| !t.is_empty());
    let has_tools = continuation
        .declared_tools()
        .unwrap_or(tools_slice.is_some());
    let effective_drop = drop_thinking && !has_tools;
    let tool_choice_required = opts.tool_choice_required;
    let insert_system = !continuation.is_some()
        && (opts.response_format.is_some() || has_tools)
        && messages[0].role != "system";

    let mut est_bytes = 256;
    let mut est_ranges = messages.len().saturating_mul(4) + 32;
    for m in messages {
        est_bytes += m.content.len()
            + m.reasoning.as_ref().map_or(0, String::len)
            + m.tool_calls.len() * 128
            + 48;
        // Once the menu or prefix fits, a single uncounted historical call
        // can still double the entire destination. Count the lengths we
        // already have; don't serialize structured values just to size them.
        if (tools_slice.is_some() || continuation.is_some()) && !m.tool_calls.is_empty() {
            est_ranges += 2; // calls block
            for call in &m.tool_calls {
                est_bytes += call.name.len();
                est_ranges += 2; // invoke
                if let Some(args) = call.arguments.as_object() {
                    est_ranges += args.len() * 2;
                    for (name, value) in args {
                        est_bytes += 72 + name.len() + value.as_str().map_or(0, str::len);
                    }
                }
            }
        }
    }
    // Match once, before allocating the destination. A large cached menu must
    // fit alongside the system text and history, not instead of them.
    let mut menu = tools_slice.map(|tools| encoder.prepare_serving_tools(tools));
    let menu_bytes = match &menu {
        Some(ServingMenu::Cached(entry)) => entry.block.text.len(),
        Some(ServingMenu::Render { tools, .. }) => tools
            .len()
            .saturating_mul(1600)
            .saturating_add(1024)
            .min(DSML_TOOL_CACHE_MAX_ENTRY_BYTES),
        None => 0,
    };
    let (mut prompt, mut leading_system_end, mut leading_system) = match &continuation {
        ServingContinuation::FullPrefix { prefix, .. } => {
            let mut ordered = 0;
            for range in prefix.special_ranges {
                if range.start < ordered || range.end < range.start || range.end > prefix.text.len()
                {
                    return Err(Error::Container(
                        "a continuation prefix carries a malformed control-token range".into(),
                    ));
                }
                ordered = range.end;
            }
            let mut out = Out {
                base_offset: 0,
                text: String::with_capacity(prefix.text.len() + est_bytes + menu_bytes),
                special_ranges: Vec::with_capacity(prefix.special_ranges.len() + est_ranges),
            };
            out.text.push_str(prefix.text);
            out.special_ranges.extend_from_slice(prefix.special_ranges);
            (
                out,
                prefix.leading_system_end,
                prefix.leading_system_end == Some(prefix.text.len()),
            )
        }
        ServingContinuation::SuffixOnly {
            prefix_len,
            leading_system_end,
            ..
        } => {
            let out = Out {
                base_offset: *prefix_len,
                text: String::with_capacity(est_bytes),
                special_ranges: Vec::with_capacity(est_ranges),
            };
            (
                out,
                *leading_system_end,
                *leading_system_end == Some(*prefix_len),
            )
        }
        ServingContinuation::None => {
            let mut out = Out {
                base_offset: 0,
                text: String::with_capacity(est_bytes + menu_bytes),
                special_ranges: Vec::with_capacity(est_ranges),
            };
            out.special(BOS);
            (out, None, true)
        }
    };

    let write_index0_prefix = |prompt: &mut Out, role: &str| {
        if thinking_mode {
            let mut n = reasoning_effort.unwrap_or_default().budget();
            prompt.special(SYSTEM_SP);
            let mut digits = [0u8; 10];
            let mut pos = digits.len();
            loop {
                pos -= 1;
                digits[pos] = b'0' + (n % 10) as u8;
                n /= 10;
                if n == 0 {
                    break;
                }
            }
            let digits_str = std::str::from_utf8(&digits[pos..]).expect("ASCII digits");
            prompt.text.push_str("Reasoning Effort: ");
            prompt.text.push_str(digits_str);
            prompt.text.push_str(
                " (range 1-100, the higher the value, the more thorough the reasoning)\n\n",
            );
        } else if role == "system" {
            prompt.special(SYSTEM_SP);
        }
    };

    // Only index zero is distinguished; merged or synthetic prefix turns
    // need not be recounted.
    let mut global_index = usize::from(continuation.is_some());

    if insert_system {
        write_index0_prefix(&mut prompt, "system");
        if let Some(menu) = menu.take() {
            prompt.plain("\n\n");
            encoder.append_serving_tools(&mut prompt, menu)?;
        }
        if let Some(format) = &opts.response_format {
            prompt.plain("\n\n");
            prompt.plain(
                "## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n",
            );
            append_python_json(&mut prompt.text, format)?;
        }
        leading_system_end = Some(prompt.abs_len());
        global_index = 1;
    }

    let mut last_call_order: &[crate::chat::ToolCallMessage] = &[];
    let mut sort_indices: Vec<usize> = Vec::new();
    let mut shared_context_end: Option<usize> = None;
    let mut i = 0usize;
    while i < messages.len() {
        let message = &messages[i];
        match message.role.as_str() {
            "system" => {
                if global_index == 0 {
                    write_index0_prefix(&mut prompt, "system");
                } else {
                    prompt.special(SYSTEM_SP);
                }
                prompt.plain(&message.content);
                if global_index == 0 {
                    if let Some(menu) = menu.take() {
                        prompt.plain("\n\n");
                        encoder.append_serving_tools(&mut prompt, menu)?;
                    }
                    if let Some(format) = &opts.response_format {
                        prompt.plain("\n\n");
                        prompt.plain(
                            "## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n",
                        );
                        append_python_json(&mut prompt.text, format)?;
                    }
                }
                if leading_system {
                    leading_system_end = Some(prompt.abs_len());
                }
                shared_context_end = None;
                global_index += 1;
                i += 1;
            }
            "user" | "tool" => {
                let run_start = i;
                let mut tool_count = 0usize;
                while i < messages.len() && matches!(messages[i].role.as_str(), "user" | "tool") {
                    if messages[i].role == "tool" {
                        tool_count += 1;
                    }
                    i += 1;
                }
                let run = &messages[run_start..i];
                if global_index == 0 {
                    write_index0_prefix(&mut prompt, "user");
                }
                let prev_was_assistant = if run_start == 0 {
                    continuation.last_role() == Some("assistant")
                } else {
                    messages[run_start - 1].role == "assistant"
                };
                let mut locked_after_leading_reminder = false;
                if run_start == 0 && continuation.last_role() == Some("user") {
                    if run[0].role == "user" && !is_system_reminder_frame(&run[0].content) {
                        shared_context_end = Some(prompt.abs_len());
                    } else {
                        shared_context_end = None;
                    }
                    prompt.plain("\n\n");
                } else {
                    if prev_was_assistant && run[0].role == "user" {
                        shared_context_end = Some(prompt.abs_len());
                    } else {
                        shared_context_end = None;
                    }
                    prompt.special(USER_SP);
                }
                let has_order = tool_count > 1
                    && last_call_order
                        .iter()
                        .any(|call| call.id.as_deref().is_some_and(|id| !id.is_empty()));
                if has_order {
                    sort_indices.clear();
                    for (pos, entry) in run.iter().enumerate() {
                        if entry.role == "tool" {
                            sort_indices.push(pos);
                        }
                    }
                    sort_indices.sort_by_key(|&pos| {
                        let tool_use_id = run[pos].tool_call_id.as_deref().unwrap_or("");
                        last_call_order
                            .iter()
                            .enumerate()
                            .find(|(_, call)| {
                                call.id.as_deref().filter(|id| !id.is_empty()) == Some(tool_use_id)
                            })
                            .map(|(idx, _)| idx)
                            .unwrap_or(0)
                    });
                    let mut next_tool = 0usize;
                    for (k, entry) in run.iter().enumerate() {
                        if k > 0 {
                            if run[k - 1].role == "user" && entry.role == "user" {
                                advance_user_run_shared_context_end(
                                    &mut shared_context_end,
                                    &mut locked_after_leading_reminder,
                                    is_system_reminder_frame(&run[k - 1].content),
                                    &entry.content,
                                    prompt.abs_len(),
                                );
                            } else {
                                shared_context_end = None;
                                locked_after_leading_reminder = false;
                            }
                            prompt.plain("\n\n");
                        }
                        if entry.role == "tool" {
                            let target = &run[sort_indices[next_tool]];
                            next_tool += 1;
                            prompt.plain("<tool_result>");
                            prompt.plain(&target.content);
                            prompt.plain("</tool_result>");
                        } else {
                            prompt.plain(&entry.content);
                        }
                    }
                } else {
                    for (k, entry) in run.iter().enumerate() {
                        if k > 0 {
                            if run[k - 1].role == "user" && entry.role == "user" {
                                advance_user_run_shared_context_end(
                                    &mut shared_context_end,
                                    &mut locked_after_leading_reminder,
                                    is_system_reminder_frame(&run[k - 1].content),
                                    &entry.content,
                                    prompt.abs_len(),
                                );
                            } else {
                                shared_context_end = None;
                                locked_after_leading_reminder = false;
                            }
                            prompt.plain("\n\n");
                        }
                        if entry.role == "tool" {
                            prompt.plain("<tool_result>");
                            prompt.plain(&entry.content);
                            prompt.plain("</tool_result>");
                        } else {
                            prompt.plain(&entry.content);
                        }
                    }
                }
                leading_system = false;
                global_index += 1;
            }
            "assistant" => {
                if global_index == 0 {
                    write_index0_prefix(&mut prompt, "assistant");
                }
                if !message.tool_calls.is_empty() {
                    last_call_order = &message.tool_calls;
                }
                prompt.special(ASSISTANT_SP);
                if thinking_mode && global_index > 0 && !effective_drop {
                    prompt.special(THINK_OPEN);
                    if let Some(reasoning) = &message.reasoning {
                        prompt.assistant_plain(reasoning);
                    }
                    prompt.special(THINK_CLOSE);
                } else {
                    prompt.special(THINK_CLOSE);
                }
                prompt.assistant_plain(&message.content);
                if !message.tool_calls.is_empty() {
                    render_serving_tool_calls_into(
                        &mut prompt,
                        &message.tool_calls,
                        tag_separator,
                    )?;
                }
                prompt.special(EOS);
                leading_system = false;
                shared_context_end = None;
                global_index += 1;
                i += 1;
            }
            "latest_reminder" => {
                if global_index == 0 {
                    write_index0_prefix(&mut prompt, "latest_reminder");
                }
                prompt.special(LATEST_REMINDER_SP);
                prompt.plain(&message.content);
                leading_system = false;
                shared_context_end = None;
                global_index += 1;
                i += 1;
            }
            other => {
                return Err(Error::Container(format!(
                    "unknown message role {other:?} in the DeepSeek V4.1 encoder"
                )));
            }
        }
    }

    prompt.special(ASSISTANT_SP);
    let replay_end = Some(prompt.abs_len());
    prompt.special(if thinking_mode {
        THINK_OPEN
    } else {
        THINK_CLOSE
    });
    if tool_choice_required && has_tools {
        prompt.plain("\n\n<");
        prompt.special(DSML);
        prompt.plain(" calls>\n");
    }
    let keeps_reasoning = !drop_thinking || has_tools;
    let continues_marker =
        (!thinking_mode || keeps_reasoning) && !(tool_choice_required && has_tools);
    Ok(RenderedPrompt {
        text: prompt.text,
        special_ranges: prompt.special_ranges,
        replay_end,
        leading_system_end,
        shared_context_end,
        continues_marker,
    })
}

/// Write an assistant turn's DSML tool-call block directly into `prompt`,
/// borrowing `Json::Object` arguments and string values without cloning.
fn render_serving_tool_calls_into(
    prompt: &mut Out,
    calls: &[crate::chat::ToolCallMessage],
    tag_separator: &str,
) -> Result<()> {
    let space_sep = tag_separator == " ";
    if space_sep {
        prompt.push_with_dsml("\n\n<｜DSML｜ calls>\n", 3);
    } else {
        prompt.plain("\n\n<");
        prompt.special(DSML);
        prompt.plain(tag_separator);
        prompt.plain("calls>\n");
    }
    for (index, call) in calls.iter().enumerate() {
        if index > 0 {
            prompt.plain("\n");
        }
        let parsed_storage: Option<Json>;
        let map = match &call.arguments {
            Json::Object(map) => map,
            Json::String(text) => {
                let first = match serde_json::from_str::<Json>(text) {
                    Ok(Json::String(inner)) => {
                        serde_json::from_str::<Json>(&inner).unwrap_or(Json::String(inner))
                    }
                    Ok(parsed) => parsed,
                    Err(_) => {
                        return Err(Error::Container(format!(
                            "tool call arguments for {} are not a JSON object: {}",
                            call.name, call.arguments
                        )));
                    }
                };
                parsed_storage = Some(first);
                match parsed_storage.as_ref().expect("stored") {
                    Json::Object(map) => map,
                    other => {
                        return Err(Error::Container(format!(
                            "tool call arguments for {} are not a JSON object: {other}",
                            call.name
                        )));
                    }
                }
            }
            other => {
                return Err(Error::Container(format!(
                    "tool call arguments for {} are not a JSON object: {other}",
                    call.name
                )));
            }
        };
        // Validate the tool name using the exact same `split_tool_name` rules
        // without allocating on the common namespace-free path.
        if let Some((prefix, bare)) = call.name.split_once("::") {
            if bare.contains("::") {
                return Err(Error::Container(format!(
                    "tool name must not contain '::': {bare}"
                )));
            }
            if prefix.contains("::") {
                return Err(Error::Container(format!(
                    "tool namespace must not contain '::': {prefix}"
                )));
            }
        }
        if space_sep {
            prompt.push_with_dsml("<｜DSML｜ invoke name=\"", 1);
            prompt.plain(&call.name);
            prompt.plain("\">\n");
            for (param_index, (key, value)) in map.iter().enumerate() {
                if param_index > 0 {
                    prompt.plain("\n");
                }
                prompt.push_with_dsml("<｜DSML｜ parameter name=\"", 1);
                prompt.assistant_plain(key);
                match value {
                    Json::String(text) => {
                        prompt.plain("\" string=\"true\">");
                        prompt.assistant_plain(text);
                    }
                    other => {
                        prompt.plain("\" string=\"false\">");
                        let value_start = prompt.text.len();
                        append_python_json(&mut prompt.text, other)?;
                        prompt.mark_grounding_ranges_from(value_start);
                    }
                }
                prompt.push_with_dsml("</｜DSML｜ parameter>", 2);
            }
            prompt.push_with_dsml("\n</｜DSML｜ invoke>", 3);
        } else {
            prompt.plain("<");
            prompt.special(DSML);
            prompt.plain(tag_separator);
            prompt.plain("invoke name=\"");
            prompt.plain(&call.name);
            prompt.plain("\">\n");
            for (param_index, (key, value)) in map.iter().enumerate() {
                if param_index > 0 {
                    prompt.plain("\n");
                }
                prompt.plain("<");
                prompt.special(DSML);
                prompt.plain(tag_separator);
                prompt.plain("parameter name=\"");
                prompt.assistant_plain(key);
                match value {
                    Json::String(text) => {
                        prompt.plain("\" string=\"true\">");
                        prompt.assistant_plain(text);
                    }
                    other => {
                        prompt.plain("\" string=\"false\">");
                        let value_start = prompt.text.len();
                        append_python_json(&mut prompt.text, other)?;
                        prompt.mark_grounding_ranges_from(value_start);
                    }
                }
                prompt.plain("</");
                prompt.special(DSML);
                prompt.plain(tag_separator);
                prompt.plain("parameter>");
            }
            prompt.plain("\n</");
            prompt.special(DSML);
            prompt.plain(tag_separator);
            prompt.plain("invoke>");
        }
    }
    if space_sep {
        prompt.push_with_dsml("\n</｜DSML｜ calls>", 3);
    } else {
        prompt.plain("\n</");
        prompt.special(DSML);
        prompt.plain(tag_separator);
        prompt.plain("calls>");
    }
    Ok(())
}

/// `encode_arguments_to_dsml`.
fn encode_arguments_to_dsml(call: &DsmlToolCall, tag_separator: &str) -> Result<Out> {
    let mut arguments = call.arguments.clone();
    for _ in 0..2 {
        match &arguments {
            Json::String(text) => match serde_json::from_str::<Json>(text) {
                Ok(parsed) => arguments = parsed,
                Err(_) => break,
            },
            _ => break,
        }
    }
    let entries: Vec<(String, &Json)> = match &arguments {
        Json::Object(map) => map.iter().map(|(k, v)| (k.clone(), v)).collect(),
        other => {
            return Err(Error::Container(format!(
                "tool call arguments for {} are not a JSON object: {other}",
                call.name
            )))
        }
    };
    let mut out = Out::default();
    for (index, (key, value)) in entries.iter().enumerate() {
        if index > 0 {
            out.plain("\n");
        }
        let parameter = tag(tag_separator, "parameter");
        out.plain("<");
        out.special(DSML);
        out.plain(&parameter);
        out.plain(" name=\"");
        out.assistant_plain(key);
        match value {
            Json::String(text) => {
                out.plain("\" string=\"true\">");
                out.assistant_plain(text);
            }
            other => {
                out.plain("\" string=\"false\">");
                let value_start = out.text.len();
                append_python_json(&mut out.text, other)?;
                out.mark_grounding_ranges_from(value_start);
            }
        }
        out.plain("</");
        out.special(DSML);
        out.plain(&parameter);
        out.plain(">");
    }
    Ok(out)
}

#[cfg(test)]
#[rustfmt::skip]
mod tests;

#[cfg(test)]
mod continuation_parity_tests {
    use super::*;
    use crate::chat::{Message, RenderOptions, ToolCallMessage};
    use serde_json::json;

    fn dsml_opts() -> RenderOptions {
        RenderOptions {
            add_generation_prompt: true,
            enable_thinking: Some(true),
            preserve_thinking: Some(true),
            ..RenderOptions::default()
        }
    }

    fn prefix_of(rendered: &RenderedPrompt, start: usize) -> RenderedPrefix {
        let replay_end = rendered.replay_end.expect("replay_end");
        let cut = replay_end - BUILTIN_ASSISTANT_MARKER.len();
        RenderedPrefix {
            text: rendered.text[..cut].to_owned(),
            special_ranges: rendered
                .special_ranges
                .iter()
                .filter(|r| r.end <= cut)
                .cloned()
                .collect(),
            leading_system_end: rendered.leading_system_end.filter(|&end| end <= cut),
            start,
        }
    }

    #[test]
    fn prose_followup_and_subsequent_tool_groups_match_full_render_byte_for_byte() {
        let enc = DsmlEncoder::from_builtin_asset();
        let opts = dsml_opts();
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read file",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}
            }
        })];

        // Turn 1 ends with a tool result after a tool call.
        let mut hist = vec![
            Message::system("You are a coding assistant."),
            Message::user("Inspect main.rs"),
            Message {
                role: "assistant".into(),
                content: "Checking main.rs.".into(),
                reasoning: Some("Let me open main.rs.".into()),
                tool_calls: vec![ToolCallMessage {
                    id: Some("call_1".into()),
                    name: "read_file".into(),
                    arguments: json!({"path": "src/main.rs"}),
                }],
                tool_call_id: None,
            },
            Message {
                role: "tool".into(),
                content: "fn main() {}".into(),
                reasoning: None,
                tool_calls: Vec::new(),
                tool_call_id: Some("call_1".into()),
            },
        ];
        let base_render = enc.render_prompt(&hist, Some(&tools), &opts).unwrap();
        let p1 = prefix_of(&base_render, hist.len());

        // 1. Prose assistant reply + user follow-up after tool history.
        let prose_suffix = vec![
            Message {
                role: "assistant".into(),
                content: "main.rs is empty.".into(),
                reasoning: Some("Verified.".into()),
                tool_calls: Vec::new(),
                tool_call_id: None,
            },
            Message::user("Now check lib.rs as well."),
        ];
        let cont1 = enc
            .render_prompt_continuing(&prose_suffix, hist.len(), &opts, &p1, Some("tool"), true)
            .unwrap();
        hist.extend(prose_suffix);
        let full1 = enc.render_prompt(&hist, Some(&tools), &opts).unwrap();
        assert_eq!(cont1, full1);

        // 2. Prose + multi-tool-call jump with out-of-order tool results.
        let p2 = prefix_of(&full1, hist.len());
        let mixed_suffix = vec![
            Message {
                role: "assistant".into(),
                content: "Sure, checking two files.".into(),
                reasoning: Some("Need lib.rs and mod.rs.".into()),
                tool_calls: Vec::new(),
                tool_call_id: None,
            },
            Message::user("Go ahead."),
            Message {
                role: "assistant".into(),
                content: "Reading both.".into(),
                reasoning: Some("Batch read.".into()),
                tool_calls: vec![
                    ToolCallMessage {
                        id: Some("call_a".into()),
                        name: "read_file".into(),
                        arguments: json!({"path": "src/a.rs"}),
                    },
                    ToolCallMessage {
                        id: Some("call_b".into()),
                        name: "read_file".into(),
                        arguments: json!({"path": "src/b.rs"}),
                    },
                ],
                tool_call_id: None,
            },
            // Intentionally reversed order: call_b before call_a.
            Message {
                role: "tool".into(),
                content: "b body".into(),
                reasoning: None,
                tool_calls: Vec::new(),
                tool_call_id: Some("call_b".into()),
            },
            Message {
                role: "tool".into(),
                content: "a body".into(),
                reasoning: None,
                tool_calls: Vec::new(),
                tool_call_id: Some("call_a".into()),
            },
        ];
        let cont2 = enc
            .render_prompt_continuing(&mixed_suffix, hist.len(), &opts, &p2, Some("user"), true)
            .unwrap();
        hist.extend(mixed_suffix);
        let full2 = enc.render_prompt(&hist, Some(&tools), &opts).unwrap();
        assert_eq!(cont2, full2);

        // 3. Unscoped `tool` before any assistant tool call in suffix is refused.
        let bad_tool_first = vec![Message {
            role: "tool".into(),
            content: "orphan".into(),
            reasoning: None,
            tool_calls: Vec::new(),
            tool_call_id: Some("call_1".into()),
        }];
        assert!(enc
            .render_prompt_continuing(&bad_tool_first, p1.start, &opts, &p1, Some("tool"), true)
            .is_err());

        let bad_prose_then_tool = vec![
            Message::assistant("prose only"),
            Message {
                role: "tool".into(),
                content: "orphan".into(),
                reasoning: None,
                tool_calls: Vec::new(),
                tool_call_id: Some("call_1".into()),
            },
        ];
        assert!(enc
            .render_prompt_continuing(
                &bad_prose_then_tool,
                p1.start,
                &opts,
                &p1,
                Some("tool"),
                true
            )
            .is_err());
    }

    #[test]
    fn multi_menu_tool_cache_ghost_admission_collisions_and_concurrency_match_reference() {
        let enc = DsmlEncoder::from_builtin_asset();
        let opts = dsml_opts();
        let msgs = vec![
            Message::system("You are a coding assistant."),
            Message::user("List files."),
        ];

        let make_menu = |idx: usize, param_type: &str, default_val: Json| -> Vec<Json> {
            vec![
                json!({
                    "type": "function",
                    "function": {
                        "name": format!("tool_{idx:02}"),
                        "description": format!("Run action #{idx:02} with \"quotes\"\nand\tcontrols."),
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "arg": {"type": param_type, "default": default_val},
                                "flag": {"type": "boolean"}
                            },
                            "required": ["arg"]
                        }
                    }
                }),
                json!({
                    "type": "function",
                    "function": {
                        "name": format!("helper_{idx:02}"),
                        "description": "Aux helper",
                        "parameters": {"type": "object", "properties": {}}
                    }
                }),
            ]
        };

        // 1. Sixteen distinct alternating menus warm on their second request
        //    and remain resident without thrashing, matching a fresh encoder.
        let menus: Vec<Vec<Json>> = (0..DSML_TOOL_CACHE_CAP)
            .map(|i| make_menu(i, "string", json!("ok")))
            .collect();
        let expected: Vec<RenderedPrompt> = menus
            .iter()
            .map(|m| {
                DsmlEncoder::from_builtin_asset()
                    .render_prompt(&msgs, Some(m), &opts)
                    .unwrap()
            })
            .collect();

        // First pass: one-shot menus stay out of cache (ghost ring only).
        for (menu, exp) in menus.iter().zip(&expected) {
            assert_eq!(enc.render_prompt(&msgs, Some(menu), &opts).unwrap(), *exp);
        }
        assert_eq!(enc.tools.lock().unwrap().len(), 0);

        // Second pass: ghost confirmed -> all DSML_TOOL_CACHE_CAP populate.
        for (menu, exp) in menus.iter().zip(&expected) {
            assert_eq!(enc.render_prompt(&msgs, Some(menu), &opts).unwrap(), *exp);
        }
        {
            let guard = enc.tools.lock().unwrap();
            assert_eq!(guard.len(), DSML_TOOL_CACHE_CAP);
            guard.assert_invariants();
        }

        // One-shot unseen menus must NOT evict any of the hot menus.
        for one_shot in DSML_TOOL_CACHE_CAP..(DSML_TOOL_CACHE_CAP + 12) {
            let m = make_menu(one_shot, "integer", json!(one_shot));
            let fresh = DsmlEncoder::from_builtin_asset()
                .render_prompt(&msgs, Some(&m), &opts)
                .unwrap();
            assert_eq!(enc.render_prompt(&msgs, Some(&m), &opts).unwrap(), fresh);
        }
        {
            let guard = enc.tools.lock().unwrap();
            assert_eq!(guard.len(), DSML_TOOL_CACHE_CAP);
            guard.assert_invariants();
        }
        for (menu, exp) in menus.iter().zip(&expected) {
            assert_eq!(enc.render_prompt(&msgs, Some(menu), &opts).unwrap(), *exp);
        }

        // 2. Quick-sig collision (identical tool names, description lengths, and
        //    property counts, differing only in parameter schema or numeric
        //    spelling `1` vs `1.0` vs `-0.0`, or key order, or absent vs null
        //    `parameters`) must NEVER alias.
        let collide_enc = DsmlEncoder::from_builtin_asset();
        let variants = [
            make_menu(0, "string", json!(1)),
            make_menu(0, "string", json!(1.0)),
            make_menu(0, "string", json!(-0.0)),
            make_menu(0, "number", json!(1)),
            vec![json!({
                "type": "function",
                "function": {"name": "no_params", "description": "desc"}
            })],
            vec![json!({
                "type": "function",
                "function": {"name": "no_params", "description": "desc", "parameters": null}
            })],
            vec![json!({
                "type": "function",
                "function": {"name": "no_params", "description": "desc", "parameters": {}}
            })],
        ];
        let variant_expected: Vec<RenderedPrompt> = variants
            .iter()
            .map(|v| {
                DsmlEncoder::from_builtin_asset()
                    .render_prompt(&msgs, Some(v), &opts)
                    .unwrap()
            })
            .collect();
        for _ in 0..3 {
            for (v, exp) in variants.iter().zip(&variant_expected) {
                assert_eq!(
                    collide_enc.render_prompt(&msgs, Some(v), &opts).unwrap(),
                    *exp
                );
            }
        }
        // Invalid tool still returns the exact same error without panicking.
        assert!(collide_enc
            .render_prompt(&msgs, Some(&[json!({"type": "function"})]), &opts)
            .is_err());

        // 3. Concurrent multi-thread renders across alternating menus match reference.
        std::thread::scope(|scope| {
            for tid in 0..4usize {
                let enc_ref = &enc;
                let msgs_ref = &msgs;
                let opts_ref = &opts;
                let menus_ref = &menus;
                let exp_ref = &expected;
                scope.spawn(move || {
                    for round in 0..24usize {
                        let idx = (tid * 5 + round) % menus_ref.len();
                        let got = enc_ref
                            .render_prompt(msgs_ref, Some(&menus_ref[idx]), opts_ref)
                            .unwrap();
                        assert_eq!(got, exp_ref[idx]);
                    }
                });
            }
        });
    }

    #[test]
    fn serving_tool_calls_fast_path_matches_case_reference_for_all_argument_shapes() {
        let enc = DsmlEncoder::from_builtin_asset();
        let opts = dsml_opts();
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "edit",
                "description": "Edit file",
                "parameters": {"type": "object", "properties": {"x": {"type": "string"}}}
            }
        })];
        let double_encoded = serde_json::to_string(
            &serde_json::to_string(&json!({
                "path": "a\"b\\c\n\t\x07",
                "count": 42,
                "ratio": 1.0,
                "neg_zero": -0.0,
                "nested": {"k<1>": [true, false, null, "αβγ"]}
            }))
            .unwrap(),
        )
        .unwrap();
        let msgs = vec![
            Message::system("Sys"),
            Message::user("Go"),
            Message {
                role: "assistant".into(),
                content: "Working".into(),
                reasoning: Some("Plan".into()),
                tool_calls: vec![
                    ToolCallMessage {
                        id: Some("c1".into()),
                        name: "edit".into(),
                        arguments: json!({"path": "x.rs", "n": 1, "f": 2.5, "ok": true}),
                    },
                    ToolCallMessage {
                        id: Some("c2".into()),
                        name: "edit".into(),
                        arguments: Json::String("{\"path\":\"y.rs\",\"arr\":[1,2]}".into()),
                    },
                    ToolCallMessage {
                        id: Some("c3".into()),
                        name: "edit".into(),
                        arguments: Json::String(double_encoded),
                    },
                ],
                tool_call_id: None,
            },
            Message {
                role: "tool".into(),
                content: "done".into(),
                reasoning: None,
                tool_calls: Vec::new(),
                tool_call_id: Some("c1".into()),
            },
        ];

        let direct = enc.render_prompt(&msgs, Some(&tools), &opts).unwrap();
        let case = Case::from_serving(&msgs, Some(&tools), &opts, enc.tag_separator()).unwrap();
        let reference = enc.run_transformed(&case).unwrap();
        assert_eq!(direct, reference);

        // Non-object / invalid JSON string arguments must produce the exact
        // same error message as the reference path.
        for bad_args in [
            Json::String("not-json".into()),
            Json::String("123".into()),
            Json::String("\"still-a-string\"".into()),
        ] {
            let bad_msgs = vec![
                Message::user("Go"),
                Message {
                    role: "assistant".into(),
                    content: String::new(),
                    reasoning: None,
                    tool_calls: vec![ToolCallMessage {
                        id: Some("bad".into()),
                        name: "edit".into(),
                        arguments: bad_args,
                    }],
                    tool_call_id: None,
                },
            ];
            let err_direct = enc
                .render_prompt(&bad_msgs, Some(&tools), &opts)
                .unwrap_err()
                .to_string();
            let bad_case =
                Case::from_serving(&bad_msgs, Some(&tools), &opts, enc.tag_separator()).unwrap();
            let err_ref = enc.run_transformed(&bad_case).unwrap_err().to_string();
            assert_eq!(err_direct, err_ref);
        }
    }

    #[test]
    fn tool_cache_o1_lru_and_ghost_ring_match_reference_oracle_across_2000_ops() {
        // Verbatim pre-change Vec + linear-ghost-ring reference model parametrized by limits.
        struct LegacyToolCache {
            entries: Vec<Arc<RenderedTools>>,
            total_bytes: usize,
            cap: usize,
            max_bytes: usize,
            ghost_ring: Vec<u64>,
            ghost_cap: usize,
            ghost_next: usize,
            ghost_len: usize,
        }
        impl LegacyToolCache {
            fn new(cap: usize, max_bytes: usize, ghost_cap: usize) -> Self {
                Self {
                    entries: Vec::new(),
                    total_bytes: 0,
                    cap,
                    max_bytes,
                    ghost_ring: vec![0; ghost_cap],
                    ghost_cap,
                    ghost_next: 0,
                    ghost_len: 0,
                }
            }
            fn saw_ghost(&self, tag: u64) -> bool {
                self.ghost_ring[..self.ghost_len].contains(&tag)
            }
            fn record_ghost(&mut self, tag: u64) {
                self.ghost_ring[self.ghost_next] = tag;
                self.ghost_next = (self.ghost_next + 1) % self.ghost_cap;
                if self.ghost_len < self.ghost_cap {
                    self.ghost_len += 1;
                }
            }
            fn touch_by_ptr(&mut self, cand: &Arc<RenderedTools>) {
                if let Some(pos) = self.entries.iter().position(|e| Arc::ptr_eq(e, cand)) {
                    if pos != 0 {
                        self.entries[..=pos].rotate_right(1);
                    }
                }
            }
            fn insert(&mut self, entry: Arc<RenderedTools>) {
                let charge = entry.block.text.len();
                if charge > DSML_TOOL_CACHE_MAX_ENTRY_BYTES {
                    return;
                }
                if let Some(pos) = self.entries.iter().position(|existing| {
                    existing.tools_len == entry.tools_len
                        && existing.quick_sig == entry.quick_sig
                        && existing.key.as_ref() == entry.key.as_ref()
                }) {
                    if pos != 0 {
                        self.entries[..=pos].rotate_right(1);
                    }
                    return;
                }
                while !self.entries.is_empty()
                    && (self.entries.len() >= self.cap
                        || self.total_bytes.saturating_add(charge) > self.max_bytes)
                {
                    if let Some(evicted) = self.entries.pop() {
                        self.total_bytes =
                            self.total_bytes.saturating_sub(evicted.block.text.len());
                    }
                }
                if self.entries.len() < self.cap
                    && self.total_bytes.saturating_add(charge) <= self.max_bytes
                {
                    self.total_bytes += charge;
                    self.entries.insert(0, entry);
                }
            }
            fn order_keys(&self) -> Vec<&[u8]> {
                self.entries.iter().map(|e| e.key.as_ref()).collect()
            }
        }

        let mut opt = ToolCache::with_limits(8, 2_000, 16);
        let mut leg = LegacyToolCache::new(8, 2_000, 16);

        let pool: Vec<Arc<RenderedTools>> = (0..24usize)
            .map(|i| {
                // Force an 8-way quick_sig collision bucket (indices 0..8, >4-candidate
                // window) plus 2-way collision pairs across the remaining 16 menus so
                // bucket MRU ordering vs LRU ordering is actively verified.
                let sig = if i < 8 {
                    0x1000u64
                } else {
                    0x1001u64 + ((i - 8) as u64 / 2)
                };
                let payload_len = 80 + (i % 5) * 90;
                Arc::new(RenderedTools {
                    tools_len: 4,
                    quick_sig: sig,
                    key: format!("menu_key_{i:02}").into_bytes().into_boxed_slice(),
                    block: Out {
                        base_offset: 0,
                        text: "x".repeat(payload_len),
                        special_ranges: Vec::new(),
                    },
                })
            })
            .collect();

        let mut seed: u64 = 0xD5A1_7001_CACE_2026;
        let mut next = || -> u64 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };

        let mut saw_over4_bucket_window = false;
        for step in 0..2000usize {
            let op = (next() as usize) % 4;
            let idx = (next() as usize) % pool.len();
            let cand = &pool[idx];
            match op {
                0 => {
                    // Ghost probe + record.
                    let tag = 100 + (next() % 24);
                    assert_eq!(opt.saw_ghost(tag), leg.saw_ghost(tag), "ghost step {step}");
                    if !opt.saw_ghost(tag) {
                        opt.record_ghost(tag);
                        leg.record_ghost(tag);
                    }
                }
                1 => {
                    // Insert (including duplicate key, byte-cap eviction, count-cap eviction).
                    let _ = opt.insert(Arc::clone(cand));
                    leg.insert(Arc::clone(cand));
                }
                _ => {
                    // Lookup by (tools_len, quick_sig): assert exact 4-candidate MRU window
                    // ordering matches LegacyToolCache's LRU-order scan, plus touch_by_ptr.
                    let mut cands = [None, None, None, None];
                    let n = opt.snapshot_candidates(cand.tools_len, cand.quick_sig, &mut cands);
                    let opt_window: Vec<(bool, &[u8])> = cands[..n]
                        .iter()
                        .flatten()
                        .map(|(is_mru, e)| (*is_mru, e.key.as_ref()))
                        .collect();
                    let leg_all: Vec<(bool, Arc<RenderedTools>)> = leg
                        .entries
                        .iter()
                        .enumerate()
                        .filter(|(_, e)| {
                            e.tools_len == cand.tools_len && e.quick_sig == cand.quick_sig
                        })
                        .map(|(pos, e)| (pos == 0, Arc::clone(e)))
                        .collect();
                    if leg_all.len() >= 5 {
                        saw_over4_bucket_window = true;
                    }
                    let leg_window: Vec<(bool, &[u8])> = leg_all
                        .iter()
                        .take(4)
                        .map(|(is_mru, e)| (*is_mru, e.key.as_ref()))
                        .collect();
                    assert_eq!(
                        opt_window, leg_window,
                        "snapshot_candidates 4-MRU window mismatch at step {step}"
                    );
                    let opt_hit = cands[..n]
                        .iter()
                        .flatten()
                        .find(|(_, e)| e.key.as_ref() == cand.key.as_ref())
                        .map(|(is_mru, e)| (*is_mru, Arc::clone(e)));
                    let leg_hit = leg_all
                        .iter()
                        .take(4)
                        .find(|(_, e)| e.key.as_ref() == cand.key.as_ref())
                        .map(|(is_mru, e)| (*is_mru, Arc::clone(e)));
                    assert_eq!(
                        opt_hit.as_ref().map(|(m, e)| (*m, e.key.as_ref())),
                        leg_hit.as_ref().map(|(m, e)| (*m, e.key.as_ref())),
                        "lookup mismatch at step {step}"
                    );
                    if let (Some((m1, e1)), Some((m2, e2))) = (opt_hit, leg_hit) {
                        if !m1 {
                            opt.touch_by_ptr(&e1);
                        }
                        if !m2 {
                            leg.touch_by_ptr(&e2);
                        }
                    }
                }
            }
            opt.assert_invariants();
            // Verify exact MRU->LRU order matches LegacyToolCache.
            let mut opt_order = Vec::with_capacity(opt.len());
            let mut cur = opt.head;
            while cur != DSML_TOOL_NONE_SLOT {
                let s = opt.slots[cur as usize].as_ref().unwrap();
                opt_order.push(s.entry.key.as_ref());
                cur = s.next;
            }
            assert_eq!(
                opt_order,
                leg.order_keys(),
                "LRU order mismatch step {step}"
            );
            assert_eq!(
                opt.total_bytes, leg.total_bytes,
                "bytes mismatch step {step}"
            );
        }
        assert!(
            saw_over4_bucket_window,
            "oracle must exercise >=5 same-quick_sig concurrent entries"
        );
    }

    #[test]
    fn tool_cache_five_way_quick_sig_collision_promotes_fifth_menu_into_mru_window() {
        let mut cache = ToolCache::with_limits(16, 64 * 1024, 32);
        let menus: Vec<Arc<RenderedTools>> = (0..6usize)
            .map(|i| {
                Arc::new(RenderedTools {
                    tools_len: 4,
                    quick_sig: 0xDEAD_BEEF,
                    key: format!("same_sig_menu_{i}").into_bytes().into_boxed_slice(),
                    block: Out {
                        base_offset: 0,
                        text: format!("rendered_menu_{i}"),
                        special_ranges: Vec::new(),
                    },
                })
            })
            .collect();
        for m in &menus {
            let _ = cache.insert(Arc::clone(m));
        }
        cache.assert_invariants();

        // After inserting 0..=5 in order, MRU order is [5, 4, 3, 2, 1, 0]; the
        // 4-candidate snapshot window must contain [5, 4, 3, 2] (not oldest 0..=3).
        let mut cands = [None, None, None, None];
        let n = cache.snapshot_candidates(4, 0xDEAD_BEEF, &mut cands);
        assert_eq!(n, 4);
        let keys: Vec<&[u8]> = cands[..n]
            .iter()
            .flatten()
            .map(|(_, e)| e.key.as_ref())
            .collect();
        assert_eq!(
            keys,
            vec![
                b"same_sig_menu_5".as_slice(),
                b"same_sig_menu_4".as_slice(),
                b"same_sig_menu_3".as_slice(),
                b"same_sig_menu_2".as_slice(),
            ]
        );
        assert!(cands[0].as_ref().unwrap().0, "slot 0 must be global MRU");

        // Re-inserting an older colliding menu (index 0, outside the top-4 window)
        // must dedup AND promote it to bucket head so subsequent lookups hit immediately.
        let _ = cache.insert(Arc::clone(&menus[0]));
        cache.assert_invariants();
        let mut cands2 = [None, None, None, None];
        let n2 = cache.snapshot_candidates(4, 0xDEAD_BEEF, &mut cands2);
        assert_eq!(n2, 4);
        assert_eq!(
            cands2[0].as_ref().unwrap().1.key.as_ref(),
            b"same_sig_menu_0"
        );
        assert!(cands2[0].as_ref().unwrap().0);

        // Promoting via touch_by_ptr also moves the entry to bucket head.
        cache.touch_by_ptr(&menus[3]);
        cache.assert_invariants();
        let mut cands3 = [None, None, None, None];
        let n3 = cache.snapshot_candidates(4, 0xDEAD_BEEF, &mut cands3);
        assert_eq!(n3, 4);
        assert_eq!(
            cands3[0].as_ref().unwrap().1.key.as_ref(),
            b"same_sig_menu_3"
        );
        assert!(cands3[0].as_ref().unwrap().0);
    }

    #[test]
    #[ignore = "manual release A/B benchmark (--release -- --ignored --nocapture --test-threads=1)"]
    fn bench_dsml_tool_cache_c64_c256_scaling_ab() {
        use std::hint::black_box;
        use std::time::Instant;

        let make_menu = |menu_id: usize| -> Vec<Json> {
            (0..8usize)
                .map(|t| {
                    json!({
                        "type": "function",
                        "function": {
                            "name": format!("repo{menu_id:03}_tool_{t:02}"),
                            "description": format!("Execute workspace operation #{t} for tenant {menu_id:03}"),
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "path": {"type": "string", "description": "Target file path"},
                                    "limit": {"type": "integer", "default": 100},
                                    "dry_run": {"type": "boolean"}
                                },
                                "required": ["path"]
                            }
                        }
                    })
                })
                .collect()
        };

        let opts = dsml_opts();
        let msgs = vec![
            Message::system("You are a coding assistant."),
            Message::user("Inspect the repository status."),
        ];

        let menus_16: Vec<Vec<Json>> = (0..16).map(make_menu).collect();
        let menus_64: Vec<Vec<Json>> = (0..64).map(make_menu).collect();
        let menus_256: Vec<Vec<Json>> = (0..256).map(make_menu).collect();

        let mut checksum: u64 = 0xcbf2_9ce4_8422_2325;
        let fold_prompt = |cksum: &mut u64, p: &RenderedPrompt| {
            let mut h = *cksum;
            for &b in p.text.as_bytes() {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
            h ^= p.special_ranges.len() as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
            for r in &p.special_ranges {
                h ^= (r.start as u64) ^ ((r.end as u64).rotate_left(32));
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
            *cksum = h;
        };

        // 1. 16-menu warm hit loop (both base and opt fit; tests O(1) index vs O(N) Vec scan).
        let enc16 = DsmlEncoder::from_builtin_asset();
        for _ in 0..2 {
            for m in &menus_16 {
                let _ = enc16.render_prompt(&msgs, Some(m), &opts).unwrap();
            }
        }
        let t0 = Instant::now();
        for r in 0..2000usize {
            let p = enc16
                .render_prompt(&msgs, Some(&menus_16[r % menus_16.len()]), &opts)
                .unwrap();
            fold_prompt(&mut checksum, &p);
        }
        let menu16_us = t0.elapsed().as_nanos() as f64 / (2000.0 * 1000.0);

        // 2. 64-menu C64 multi-tenant warm loop (thrashes base cap=16, 100% resident in cap=256).
        let enc64 = DsmlEncoder::from_builtin_asset();
        for _ in 0..2 {
            for m in &menus_64 {
                let _ = enc64.render_prompt(&msgs, Some(m), &opts).unwrap();
            }
        }
        let t1 = Instant::now();
        for r in 0..2048usize {
            let p = enc64
                .render_prompt(&msgs, Some(&menus_64[r % menus_64.len()]), &opts)
                .unwrap();
            fold_prompt(&mut checksum, &p);
        }
        let menu64_us = t1.elapsed().as_nanos() as f64 / (2048.0 * 1000.0);

        // 3. 256-menu C256 multi-tenant warm loop (thrashes base cap=16, 100% resident in cap=256).
        let enc256 = DsmlEncoder::from_builtin_asset();
        for _ in 0..2 {
            for m in &menus_256 {
                let _ = enc256.render_prompt(&msgs, Some(m), &opts).unwrap();
            }
        }
        let t2 = Instant::now();
        for r in 0..2048usize {
            let p = enc256
                .render_prompt(&msgs, Some(&menus_256[r % menus_256.len()]), &opts)
                .unwrap();
            fold_prompt(&mut checksum, &p);
        }
        let menu256_us = t2.elapsed().as_nanos() as f64 / (2048.0 * 1000.0);

        println!(
            "BENCH_DSML_TOOL_CACHE checksum={checksum} menu16_us={menu16_us:.2} \
             menu64_us={menu64_us:.2} menu256_us={menu256_us:.2}"
        );
        black_box(checksum);
    }
}
