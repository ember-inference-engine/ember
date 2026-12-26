//! Structured output (`response_format`) and combined `tools + response_format`
//! state machines for the speculative packed-mask plane.
//!
//! Keeps `llguidance` completely out of `<think>...</think>` reasoning (which
//! runs on the zero-upload `StopsOnly` fast path), precomputes `pos 0` during
//! Phase-1 GPU shadow, and advances/rewinds `GrammarRequest` in place on Wide
//! DP-EP (`&mut MaskLane`) with zero per-round `deep_clone()`.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock, Weak};

use anyhow::{Context, Result};
use ember_core::grammar::{GrammarMaskWrite, GrammarRequest};
use ember_core::reasoning::CloseScan;
use ember_core::tool_parser::{DraftMaskRows, ParserConfig};
use ember_core::Tokenizer;

use super::{DsmlMaskState, Vocabulary};

/// Exact outer DSML call-block openers recognized by `ember_core::tool_parser`.
const DSML_OUTER_OPEN: [&str; 4] = [
    "<｜DSML｜ calls>",
    "<｜DSML｜calls>",
    "<｜DSML｜ tool_calls>",
    "<｜DSML｜tool_calls>",
];

const DSML_TOKEN: &str = "｜DSML｜";

/// Inline capacity for [`InlineForcedTokens`]. Covers 100% of DeepSeek V4.1
/// SA-extended verifiers (`sa_ext_d = 10`, `width <= 16`) without heap
/// allocation, spilling transparently to a `Vec<u32>` only for wider graphs
/// (`> 16` forced tokens).
pub(crate) const INLINE_FORCED_TOKENS: usize = 16;

/// Small-buffer-optimized token sequence for [`ForcedDraftExtension`]: avoids
/// per-lane heap `Vec<u32>` alloc/free churn across `MaskWorkerPool` threads on
/// structured Wide waves.
#[derive(Clone)]
pub(crate) enum InlineForcedTokens {
    Inline {
        buf: [u32; INLINE_FORCED_TOKENS],
        len: u8,
    },
    Heap(Vec<u32>),
}

impl Default for InlineForcedTokens {
    #[inline]
    fn default() -> Self {
        Self::Inline {
            buf: [0; INLINE_FORCED_TOKENS],
            len: 0,
        }
    }
}

impl InlineForcedTokens {
    #[inline]
    pub(crate) fn as_slice(&self) -> &[u32] {
        match self {
            Self::Inline { buf, len } => &buf[..usize::from(*len)],
            Self::Heap(v) => v.as_slice(),
        }
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Inline { len, .. } => usize::from(*len),
            Self::Heap(v) => v.len(),
        }
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub(crate) fn push(&mut self, token: u32) {
        match self {
            Self::Inline { buf, len } => {
                let n = usize::from(*len);
                if n < INLINE_FORCED_TOKENS {
                    buf[n] = token;
                    *len = (n + 1) as u8;
                } else {
                    let mut v = Vec::with_capacity(INLINE_FORCED_TOKENS * 2);
                    v.extend_from_slice(&buf[..n]);
                    v.push(token);
                    *self = Self::Heap(v);
                }
            }
            Self::Heap(v) => v.push(token),
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    #[inline]
    pub(crate) fn clear(&mut self) {
        match self {
            Self::Inline { len, .. } => *len = 0,
            Self::Heap(v) => v.clear(),
        }
    }
}

impl std::ops::Deref for InlineForcedTokens {
    type Target = [u32];

    #[inline]
    fn deref(&self) -> &[u32] {
        self.as_slice()
    }
}

impl std::fmt::Debug for InlineForcedTokens {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list().entries(self.as_slice()).finish()
    }
}

impl PartialEq for InlineForcedTokens {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl Eq for InlineForcedTokens {}

/// Deterministic grammar-forced speculative draft extension computed from
/// `llguidance`'s Earley forced-byte lookahead beyond Phase-1 `prop_drafts`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct ForcedDraftExtension {
    /// Grammar-verified canonical BPE tokens to stage into
    /// `sa_extension_drafts` immediately after Phase-1 `prop_drafts`.
    pub(crate) tokens: InlineForcedTokens,
    /// Number of deterministic forced bytes discovered by `llguidance` at the
    /// extension boundary (0 when no forced prefix exists).
    pub(crate) forced_bytes_len: usize,
}

#[cfg_attr(not(test), allow(dead_code))]
impl ForcedDraftExtension {
    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.tokens.len()
    }
}

/// Immutable tokenizer-derived bitmaps shared across all ranks booted with the
/// same `Arc<Tokenizer>` (built once per process in ~5 ms).
pub(super) struct StructuredVocab {
    pub(super) has_close_provenance: bool,
    pub(super) close_marker_ids: Box<[u32]>,
    pub(super) whitespace_mask: Box<[u32]>,
    /// Tokens whose trimmed bytes legally start one of [`DSML_OUTER_OPEN`].
    pub(super) opener_first_mask: Box<[u32]>,
    /// For every strict non-empty prefix of [`DSML_OUTER_OPEN`], the exact
    /// bitmask of tokens that advance toward a valid opener.
    opener_step_masks: HashMap<Box<str>, Box<[u32]>>,
}

struct StructuredVocabSlot {
    tokenizer: Weak<Tokenizer>,
    vocab: Arc<Mutex<Weak<StructuredVocab>>>,
}

pub(super) fn cached_structured_vocab(tokenizer: &Arc<Tokenizer>) -> Arc<StructuredVocab> {
    static CACHE: OnceLock<Mutex<Vec<StructuredVocabSlot>>> = OnceLock::new();
    let registry = CACHE.get_or_init(|| Mutex::new(Vec::new()));
    let slot = {
        let mut slots = registry.lock().unwrap_or_else(|e| e.into_inner());
        slots.retain(|entry| entry.tokenizer.strong_count() > 0);
        if let Some(existing) = slots.iter().find(|entry| {
            entry
                .tokenizer
                .upgrade()
                .is_some_and(|tok| Arc::ptr_eq(&tok, tokenizer))
        }) {
            Arc::clone(&existing.vocab)
        } else {
            let vocab = Arc::new(Mutex::new(Weak::new()));
            slots.push(StructuredVocabSlot {
                tokenizer: Arc::downgrade(tokenizer),
                vocab: Arc::clone(&vocab),
            });
            vocab
        }
    };
    let mut guard = slot.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(existing) = guard.upgrade() {
        return existing;
    }
    let built = Arc::new(StructuredVocab::build(tokenizer));
    *guard = Arc::downgrade(&built);
    built
}

#[inline]
fn set_bit(mask: &mut [u32], id: u32) {
    let w = (id as usize) / 32;
    if w < mask.len() {
        mask[w] |= 1u32 << (id % 32);
    }
}

#[inline]
pub(super) fn clear_bit(mask: &mut [u32], id: u32) {
    let w = (id as usize) / 32;
    if w < mask.len() {
        mask[w] &= !(1u32 << (id % 32));
    }
}

#[inline]
pub(super) fn bit_is_set(mask: &[u32], id: u32) -> bool {
    let w = (id as usize) / 32;
    w < mask.len() && ((mask[w] >> (id % 32)) & 1) != 0
}

#[inline]
fn is_ascii_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\r' | b'\n')
}

#[inline]
fn trim_leading_ascii_ws(s: &str) -> &str {
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() && is_ascii_ws(bytes[i]) {
        i += 1;
    }
    &s[i..]
}

#[inline]
fn is_all_ascii_ws(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(is_ascii_ws)
}

/// True if `candidate` (prefix + piece) either stays a valid prefix of some
/// `DSML_OUTER_OPEN` or completes an opener followed only by ASCII whitespace.
fn opener_extension_valid(prefix: &str, piece: &str, piece_added: bool, provenance: bool) -> bool {
    if piece.is_empty() {
        return false;
    }
    if provenance {
        if prefix == "<" {
            return piece_added && piece == DSML_TOKEN;
        }
        if piece_added {
            return false;
        }
    }
    let mut combined = String::with_capacity(prefix.len() + piece.len());
    combined.push_str(prefix);
    combined.push_str(piece);
    if provenance && prefix.is_empty() && combined.len() > 1 {
        // `<` must arrive alone before the added `｜DSML｜` token.
        return false;
    }
    for opener in DSML_OUTER_OPEN {
        if opener.starts_with(&combined) {
            return true;
        }
        if let Some(tail) = combined.strip_prefix(opener) {
            let after_ws = trim_leading_ascii_ws(tail);
            // Allow tokens like `>` / `>\n` and merged BPE tokens like `><` or
            // `>\n<` that close `<｜DSML｜ calls>` and immediately begin
            // `<｜DSML｜ invoke` inside the opened frame.
            if after_ws.is_empty() || (!piece_added && after_ws == "<") {
                return true;
            }
        }
    }
    false
}

impl StructuredVocab {
    fn build(tokenizer: &Tokenizer) -> Self {
        let bound = tokenizer.id_bound();
        let words = bound.div_ceil(32);
        let has_close_provenance = tokenizer.has_close_provenance();
        let has_dsml_provenance = tokenizer.has_dsml_provenance();

        let mut close_marker_ids = Vec::new();
        let mut whitespace_mask = vec![0u32; words];
        let mut opener_first_mask = vec![0u32; words];

        // Collect every strict non-empty UTF-8 prefix across all four DSML
        // outer openers so step masks cover arbitrary BPE tokenizations.
        let mut prefixes: Vec<Box<str>> = Vec::new();
        for opener in DSML_OUTER_OPEN {
            for (idx, _) in opener.char_indices().skip(1) {
                let p = &opener[..idx];
                if !prefixes.iter().any(|existing| existing.as_ref() == p) {
                    prefixes.push(p.into());
                }
            }
        }
        let mut opener_step_masks: HashMap<Box<str>, Vec<u32>> = prefixes
            .iter()
            .map(|p| (p.clone(), vec![0u32; words]))
            .collect();

        for id_usize in 0..bound {
            let id = id_usize as u32;
            if tokenizer.is_close_marker_token(id) {
                close_marker_ids.push(id);
            }
            if tokenizer.is_special(id) {
                continue;
            }
            let Some(bytes) = tokenizer.token_bytes_slice(id) else {
                continue;
            };
            let Ok(text) = std::str::from_utf8(bytes) else {
                continue;
            };
            if text.is_empty() {
                continue;
            }
            let is_added = tokenizer.is_added(id);
            if !is_added && is_all_ascii_ws(text) {
                set_bit(&mut whitespace_mask, id);
            }
            // First token of a DSML opener (after optional leading whitespace).
            let trimmed = trim_leading_ascii_ws(text);
            if !trimmed.is_empty()
                && (!is_added || trimmed == text)
                && opener_extension_valid("", trimmed, is_added, has_dsml_provenance)
            {
                set_bit(&mut opener_first_mask, id);
            }
            // Subsequent tokens extending each strict non-empty opener prefix.
            for (prefix, mask) in &mut opener_step_masks {
                if opener_extension_valid(prefix, text, is_added, has_dsml_provenance) {
                    set_bit(mask, id);
                }
            }
        }

        Self {
            has_close_provenance,
            close_marker_ids: close_marker_ids.into_boxed_slice(),
            whitespace_mask: whitespace_mask.into_boxed_slice(),
            opener_first_mask: opener_first_mask.into_boxed_slice(),
            opener_step_masks: opener_step_masks
                .into_iter()
                .map(|(k, v)| (k, v.into_boxed_slice()))
                .collect(),
        }
    }

    #[inline]
    fn opener_step_mask(&self, prefix: &str) -> Option<&[u32]> {
        self.opener_step_masks.get(prefix).map(Box::as_ref)
    }
}

/// Update `trailing_backticks` (capped at 2) after observing visible bytes.
#[inline]
fn update_trailing_backticks(trailing: u8, bytes: &[u8]) -> u8 {
    let mut t = trailing;
    for &b in bytes {
        if b == b'`' {
            t = t.saturating_add(1).min(2);
        } else {
            t = 0;
        }
    }
    t
}

/// Lightweight reasoning-close tracker matching `ember_core::reasoning::CloseScan`.
///
/// On tokenizers with `has_close_provenance()` (e.g. DeepSeek V4.1 where
/// `</think>` is added token 128822), tracks `trailing_backticks` in O(1) and
/// forbids added close-marker tokens immediately after a single backtick so
/// every emitted close token is provably a real, unambiguous reasoning close.
/// On synthetic tokenizers without an added close token, falls back to
/// `CloseScan` over a bounded rolling buffer.
#[derive(Clone)]
pub(super) struct ReasoningGate {
    provenance: bool,
    trailing_backticks: u8,
    /// Fallback for synthetic tokenizers without added `</think>` provenance.
    fallback_text: String,
    fallback_scan: CloseScan,
}

impl ReasoningGate {
    pub(super) fn new(has_close_provenance: bool) -> Self {
        Self {
            provenance: has_close_provenance,
            trailing_backticks: 0,
            fallback_text: String::new(),
            fallback_scan: CloseScan::default(),
        }
    }

    #[inline]
    pub(super) fn blocks_close_markers(&self) -> bool {
        self.provenance && self.trailing_backticks == 1
    }

    /// Advance over one token inside `<think>...</think>`. Returns `Ok(true)`
    /// iff this token closed reasoning.
    pub(super) fn advance(&mut self, tokenizer: &Tokenizer, id: u32) -> bool {
        if tokenizer.is_special(id) {
            return false;
        }
        if self.provenance {
            if tokenizer.is_close_marker_token(id) && self.trailing_backticks != 1 {
                self.trailing_backticks = 0;
                return true;
            }
            if let Some(bytes) = tokenizer.token_bytes_slice(id) {
                self.trailing_backticks = update_trailing_backticks(self.trailing_backticks, bytes);
            }
            return false;
        }
        if let Some(bytes) = tokenizer.token_bytes_slice(id) {
            if let Ok(text) = std::str::from_utf8(bytes) {
                self.fallback_text.push_str(text);
                if self
                    .fallback_scan
                    .update(&self.fallback_text, false, None)
                    .is_some()
                {
                    return true;
                }
            }
        }
        false
    }

    /// True if every draft in `drafts` keeps the lane strictly inside
    /// `StopsOnly` reasoning (no stops, no close markers, no single-backtick
    /// ambiguity), allowing `classify_active_row` to hit zero-upload `NoOp`.
    fn drafts_stay_stops_only(
        &self,
        tokenizer: &Tokenizer,
        stop_ids: &[u32],
        drafts: &[u32],
    ) -> bool {
        if !self.provenance || self.trailing_backticks == 1 {
            return false;
        }
        let mut tb = self.trailing_backticks;
        for &id in drafts {
            if stop_ids.contains(&id) || tokenizer.is_close_marker_token(id) {
                return false;
            }
            if !tokenizer.is_special(id) {
                if let Some(bytes) = tokenizer.token_bytes_slice(id) {
                    tb = update_trailing_backticks(tb, bytes);
                    if tb == 1 {
                        return false;
                    }
                }
            }
        }
        true
    }
}

#[derive(Clone)]
enum Pos0Cache {
    Empty,
    Mask(Arc<[u32]>),
    Complete,
}

/// Maximum leading whitespace tokens permitted immediately after `</think>`
/// (or at the `Choose` boundary) before forcing the first JSON / DSML token.
/// Covers DeepSeek V4.1's natural `</think>\n\n{...}` habit without allowing
/// unbounded whitespace loops.
const MAX_LEADING_WS_TOKENS: u8 = 2;

/// Pure `response_format` (`json_object` / `json_schema`) mask lane state,
/// optionally preceded by a prompt-opened `<think>...</think>` block.
pub(super) struct StructuredMaskState {
    req: GrammarRequest,
    in_reasoning: bool,
    /// Remaining pure ASCII-whitespace tokens permitted before the first JSON
    /// token (handles DeepSeek's `</think>\n\n{` transition cleanly because
    /// `llguidance`'s root JSON schema starts at `{` without leading `\n\n`).
    leading_ws_remaining: u8,
    reasoning: ReasoningGate,
    pos0_cache: Pos0Cache,
    /// Non-EOS JSON tokens currently pushed speculatively onto `req` beyond
    /// the committed prefix (Wide DP-EP in-place optimization; always empty on
    /// `Clone` / `narrow_snapshot`).
    spec_tokens: Vec<u32>,
}

impl Clone for StructuredMaskState {
    fn clone(&self) -> Self {
        let mut req = self.req.deep_clone();
        if !self.spec_tokens.is_empty() {
            let _ = req.rollback(self.spec_tokens.len());
        }
        Self {
            req,
            in_reasoning: self.in_reasoning,
            leading_ws_remaining: self.leading_ws_remaining,
            reasoning: self.reasoning.clone(),
            pos0_cache: self.pos0_cache.clone(),
            spec_tokens: Vec::new(),
        }
    }
}

impl StructuredMaskState {
    pub(super) fn new(
        mut req: GrammarRequest,
        starts_in_reasoning: bool,
        has_close_provenance: bool,
    ) -> Result<Self> {
        // Pre-populate `pos0_cache` from `SchemaParserCache`'s cached initial
        // step right at admission so `write_prefill_mask(&self, ...)` never
        // needs `&mut self` or a second `compute_mask()`.
        let words = req.pad_words();
        let mut buf = vec![0u32; words];
        let pos0_cache = match req.write_mask_into(&mut buf)? {
            GrammarMaskWrite::Tokens => Pos0Cache::Mask(Arc::<[u32]>::from(buf)),
            GrammarMaskWrite::Complete => Pos0Cache::Complete,
        };
        Ok(Self {
            req,
            in_reasoning: starts_in_reasoning,
            leading_ws_remaining: if starts_in_reasoning {
                MAX_LEADING_WS_TOKENS
            } else {
                0
            },
            reasoning: ReasoningGate::new(has_close_provenance),
            pos0_cache,
            spec_tokens: Vec::new(),
        })
    }

    #[inline]
    pub(super) fn is_complete_initial(&self) -> bool {
        matches!(self.pos0_cache, Pos0Cache::Complete)
    }

    #[inline]
    pub(super) fn flush_speculative(&mut self) -> Result<()> {
        if !self.spec_tokens.is_empty() {
            self.req.rollback(self.spec_tokens.len())?;
            self.spec_tokens.clear();
        }
        Ok(())
    }

    /// Ensure `pos0_cache` holds the current committed JSON mask (called
    /// during Phase-1 GPU shadow while `packed-proposal` executes on GPU).
    pub(super) fn ensure_pos0_cached(&mut self) -> Result<()> {
        if self.in_reasoning || !matches!(self.pos0_cache, Pos0Cache::Empty) {
            return Ok(());
        }
        self.flush_speculative()?;
        let words = self.req.pad_words();
        let mut buf = vec![0u32; words];
        self.pos0_cache = match self.req.write_mask_into(&mut buf)? {
            GrammarMaskWrite::Tokens => Pos0Cache::Mask(Arc::<[u32]>::from(buf)),
            GrammarMaskWrite::Complete => Pos0Cache::Complete,
        };
        Ok(())
    }

    /// Advance committed state over `suffix`. Reuses any matching prefix of
    /// `self.spec_tokens` in place via partial `rollback`, then precomputes
    /// `pos0_cache` during Phase-1 GPU shadow. Returns `Ok(true)` if an EOS
    /// token terminated the lane.
    pub(super) fn catch_up(
        &mut self,
        tokenizer: &Tokenizer,
        stop_ids: &[u32],
        suffix: &[u32],
    ) -> Result<bool> {
        if suffix.is_empty() {
            self.flush_speculative()?;
            self.ensure_pos0_cached()?;
            return Ok(false);
        }
        let mut idx = 0usize;
        if self.in_reasoning {
            while idx < suffix.len() {
                let id = suffix[idx];
                idx += 1;
                if stop_ids.contains(&id) {
                    self.flush_speculative()?;
                    return Ok(true);
                }
                if self.reasoning.advance(tokenizer, id) {
                    self.in_reasoning = false;
                    break;
                }
            }
            if self.in_reasoning {
                // Still in reasoning; roll back any speculative JSON drafts
                // that ran past a rejected `</think>` draft on the prior round.
                self.flush_speculative()?;
                return Ok(false);
            }
        }
        let mut json_suffix = &suffix[idx..];
        while self.leading_ws_remaining > 0 && !json_suffix.is_empty() {
            let id = json_suffix[0];
            if is_pure_ascii_ws_token(tokenizer, id) {
                self.leading_ws_remaining -= 1;
                json_suffix = &json_suffix[1..];
            } else {
                self.leading_ws_remaining = 0;
                break;
            }
        }
        if json_suffix.is_empty() {
            // Just exited reasoning (or consumed leading post-`</think>`
            // whitespace); any speculative JSON tokens from a prior round must
            // be rolled back to position 0 of the JSON grammar (keeping
            // `pos0_cache` valid).
            self.flush_speculative()?;
            self.ensure_pos0_cached()?;
            return Ok(false);
        }
        // Match committed JSON tokens against our in-place speculative tail.
        let mut matched = 0usize;
        while matched < self.spec_tokens.len()
            && matched < json_suffix.len()
            && self.spec_tokens[matched] == json_suffix[matched]
        {
            matched += 1;
        }
        let rollback_n = self.spec_tokens.len() - matched;
        if rollback_n > 0 {
            self.req.rollback(rollback_n)?;
        }
        self.spec_tokens.clear();
        self.pos0_cache = Pos0Cache::Empty;

        for &id in &json_suffix[matched..] {
            if stop_ids.contains(&id) || self.req.eos_ids().contains(&id) {
                return Ok(true);
            }
            if self.req.is_complete() {
                anyhow::bail!(
                    "structured output received non-EOS token {id} after grammar completion"
                );
            }
            self.req
                .consume(id)
                .with_context(|| format!("structured output grammar rejected token {id}"))?;
        }
        self.ensure_pos0_cached()?;
        Ok(false)
    }

    /// Write the prefill (first generated token) mask into `row[..words]`.
    pub(super) fn write_prefill_mask(
        &self,
        svocab: &StructuredVocab,
        stop_ids: &[u32],
        row: &mut [u32],
    ) {
        if self.in_reasoning {
            write_reasoning_mask(svocab, &self.reasoning, stop_ids, row);
        } else {
            self.write_cached_pos0_with_ws(svocab, self.leading_ws_remaining > 0, row);
        }
    }

    #[inline]
    fn write_cached_pos0_with_ws(&self, svocab: &StructuredVocab, allow_ws: bool, out: &mut [u32]) {
        self.write_cached_pos0(out);
        if allow_ws && !matches!(self.pos0_cache, Pos0Cache::Complete) {
            for (dst, &ws) in out.iter_mut().zip(svocab.whitespace_mask.iter()) {
                *dst |= ws;
            }
        }
    }

    #[inline]
    fn write_cached_pos0(&self, out: &mut [u32]) {
        match &self.pos0_cache {
            Pos0Cache::Mask(mask) => {
                let n = mask.len().min(out.len());
                out[..n].copy_from_slice(&mask[..n]);
                if n < out.len() {
                    out[n..].fill(0);
                }
            }
            Pos0Cache::Complete => self.req.write_eos_only_mask(out),
            Pos0Cache::Empty => {
                // Defensive fallback if called without `ensure_pos0_cached`.
                let mut clone = self.req.deep_clone();
                match clone.write_mask_into(out) {
                    Ok(GrammarMaskWrite::Tokens) => {}
                    _ => clone.write_eos_only_mask(out),
                }
            }
        }
    }

    pub(super) fn classify_drafts(
        &self,
        tokenizer: &Tokenizer,
        stop_ids: &[u32],
        drafts: &[u32],
    ) -> Option<DraftMaskRows> {
        if self.in_reasoning
            && self
                .reasoning
                .drafts_stay_stops_only(tokenizer, stop_ids, drafts)
        {
            return Some(DraftMaskRows::StopsOnly(drafts.len() + 1));
        }
        None
    }

    /// Populate width-1 (`speculative{B}x1`) slot mask row.
    pub(super) fn fill_width_one_row(
        &mut self,
        svocab: &StructuredVocab,
        stop_ids: &[u32],
        out: &mut [u32],
    ) -> Result<DraftMaskRows> {
        if self.in_reasoning {
            if !self.reasoning.blocks_close_markers() {
                return Ok(DraftMaskRows::StopsOnly(1));
            }
            write_reasoning_mask(svocab, &self.reasoning, stop_ids, out);
            return Ok(DraftMaskRows::Written);
        }
        self.flush_speculative()?;
        self.ensure_pos0_cached()?;
        self.write_cached_pos0_with_ws(svocab, self.leading_ws_remaining > 0, out);
        Ok(DraftMaskRows::Written)
    }

    /// Wide DP-EP in-place midpoint fill (ZERO `deep_clone` per round!).
    pub(super) fn prepare_draft_masks_inplace(
        &mut self,
        tokenizer: &Tokenizer,
        svocab: &StructuredVocab,
        stop_ids: &[u32],
        drafts: &[u32],
        out: &mut [u32],
        words: usize,
    ) -> Result<DraftMaskRows> {
        let (rows, _ext) = self.prepare_draft_masks_with_forced_ext_inplace(
            tokenizer, svocab, stop_ids, drafts, 0, out, words,
        )?;
        Ok(rows)
    }

    /// Single-pass Wide DP-EP in-place midpoint fill + deterministic
    /// grammar-forced speculative extension (`0..=max_ext` tokens beyond
    /// `drafts`).
    ///
    /// Writes exact `llguidance` target mask rows for `0..=(drafts.len() +
    /// ext.len())` into `out` while pushing both `drafts` and `ext.tokens` onto
    /// `self.spec_tokens` so the next round's `catch_up` reuses accepted forced
    /// tokens in place with zero re-parsing or `deep_clone()`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare_draft_masks_with_forced_ext_inplace(
        &mut self,
        tokenizer: &Tokenizer,
        svocab: &StructuredVocab,
        stop_ids: &[u32],
        drafts: &[u32],
        max_ext: usize,
        out: &mut [u32],
        words: usize,
    ) -> Result<(DraftMaskRows, ForcedDraftExtension)> {
        self.flush_speculative()?;
        let base_limit = drafts.len() + 1;
        if self.in_reasoning
            && self
                .reasoning
                .drafts_stay_stops_only(tokenizer, stop_ids, drafts)
        {
            return Ok((
                DraftMaskRows::StopsOnly(base_limit),
                ForcedDraftExtension::default(),
            ));
        }
        if !self.in_reasoning {
            self.ensure_pos0_cached()?;
        }

        let mut probe_in_reasoning = self.in_reasoning;
        let mut probe_ws_rem = self.leading_ws_remaining;
        let mut probe_gate = if probe_in_reasoning {
            Some(self.reasoning.clone())
        } else {
            None
        };
        let mut prev_complete = false;

        // Position 0:
        let row0 = &mut out[..words];
        if probe_in_reasoning {
            let gate = probe_gate.as_ref().expect("reasoning gate present");
            write_reasoning_mask(svocab, gate, stop_ids, row0);
        } else {
            self.write_cached_pos0_with_ws(svocab, probe_ws_rem > 0, row0);
            prev_complete = matches!(self.pos0_cache, Pos0Cache::Complete);
        }

        for (k, &draft) in drafts.iter().enumerate() {
            let prev_row = &out[k * words..(k + 1) * words];
            let next_start = (k + 1) * words;
            if prev_complete
                || !bit_is_set(prev_row, draft)
                || stop_ids.contains(&draft)
                || self.req.eos_ids().contains(&draft)
            {
                out[next_start..base_limit * words].fill(u32::MAX);
                return Ok((DraftMaskRows::Written, ForcedDraftExtension::default()));
            }
            let dst = &mut out[next_start..next_start + words];
            if probe_in_reasoning {
                let gate = probe_gate.as_mut().expect("reasoning gate present");
                if gate.advance(tokenizer, draft) {
                    probe_in_reasoning = false;
                    // Transitioned from `<think>` to JSON mid-round!
                    // Allow leading post-`</think>` whitespace (e.g. `\n\n`)
                    // alongside initial JSON tokens.
                    self.write_cached_pos0_with_ws(svocab, probe_ws_rem > 0, dst);
                    prev_complete = matches!(self.pos0_cache, Pos0Cache::Complete);
                } else {
                    write_reasoning_mask(svocab, gate, stop_ids, dst);
                }
            } else if probe_ws_rem > 0 && is_pure_ascii_ws_token(tokenizer, draft) {
                probe_ws_rem -= 1;
                self.write_cached_pos0_with_ws(svocab, probe_ws_rem > 0, dst);
                prev_complete = matches!(self.pos0_cache, Pos0Cache::Complete);
            } else {
                probe_ws_rem = 0;
                self.req
                    .consume(draft)
                    .with_context(|| format!("speculative structured consume({draft}) failed"))?;
                self.spec_tokens.push(draft);
                match self.req.write_mask_into(dst)? {
                    GrammarMaskWrite::Tokens => {}
                    GrammarMaskWrite::Complete => {
                        self.req.write_eos_only_mask(dst);
                        prev_complete = true;
                    }
                }
            }
        }

        let mut ext = ForcedDraftExtension::default();
        if max_ext > 0 && !prev_complete && !probe_in_reasoning && probe_ws_rem == 0 {
            let max_fit = (out.len() / words).saturating_sub(base_limit).min(max_ext);
            if max_fit > 0 {
                let initial_row = &out[drafts.len() * words..(drafts.len() + 1) * words];
                let (candidates, _raw_forced_bytes) = self.req.forced_draft_tokens_with_mask(
                    tokenizer,
                    max_fit,
                    stop_ids,
                    Some(initial_row),
                )?;
                for (j, &tok) in candidates.iter().enumerate() {
                    let k = drafts.len() + j;
                    let prev_row = &out[k * words..(k + 1) * words];
                    if prev_complete
                        || !bit_is_set(prev_row, tok)
                        || stop_ids.contains(&tok)
                        || self.req.eos_ids().contains(&tok)
                    {
                        break;
                    }
                    self.req.consume(tok).with_context(|| {
                        format!("speculative forced-draft consume({tok}) failed")
                    })?;
                    self.spec_tokens.push(tok);
                    ext.tokens.push(tok);
                    ext.forced_bytes_len += tokenizer.token_bytes_slice(tok).map_or(0, <[u8]>::len);
                    let next_start = (k + 1) * words;
                    let dst = &mut out[next_start..next_start + words];
                    match self.req.write_mask_into(dst)? {
                        GrammarMaskWrite::Tokens => {}
                        GrammarMaskWrite::Complete => {
                            self.req.write_eos_only_mask(dst);
                            prev_complete = true;
                        }
                    }
                }
            }
        }
        Ok((DraftMaskRows::Written, ext))
    }

    /// Narrow TP4 read-only midpoint fill (`&StructuredMaskState` shared across
    /// all 4 TP ranks in `NarrowCohortSlot`). Clones `GrammarRequest` lazily
    /// only when a valid non-EOS JSON draft must be probed.
    pub(super) fn prepare_draft_masks_shared(
        &self,
        tokenizer: &Tokenizer,
        svocab: &StructuredVocab,
        stop_ids: &[u32],
        drafts: &[u32],
        out: &mut [u32],
        words: usize,
    ) -> Result<DraftMaskRows> {
        let (rows, _ext) = self.prepare_draft_masks_with_forced_ext_shared(
            tokenizer, svocab, stop_ids, drafts, 0, out, words,
        )?;
        Ok(rows)
    }

    /// Narrow TP4 read-only midpoint fill + deterministic grammar-forced
    /// speculative extension (`0..=max_ext` tokens beyond `drafts`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare_draft_masks_with_forced_ext_shared(
        &self,
        tokenizer: &Tokenizer,
        svocab: &StructuredVocab,
        stop_ids: &[u32],
        drafts: &[u32],
        max_ext: usize,
        out: &mut [u32],
        words: usize,
    ) -> Result<(DraftMaskRows, ForcedDraftExtension)> {
        let base_limit = drafts.len() + 1;
        if self.in_reasoning
            && self
                .reasoning
                .drafts_stay_stops_only(tokenizer, stop_ids, drafts)
        {
            return Ok((
                DraftMaskRows::StopsOnly(base_limit),
                ForcedDraftExtension::default(),
            ));
        }
        let mut probe_in_reasoning = self.in_reasoning;
        let mut probe_ws_rem = self.leading_ws_remaining;
        let mut probe_gate = if probe_in_reasoning {
            Some(self.reasoning.clone())
        } else {
            None
        };
        let mut probe_req: Option<GrammarRequest> = None;
        let mut prev_complete = false;

        let row0 = &mut out[..words];
        if probe_in_reasoning {
            let gate = probe_gate.as_ref().expect("reasoning gate present");
            write_reasoning_mask(svocab, gate, stop_ids, row0);
        } else {
            self.write_cached_pos0_with_ws(svocab, probe_ws_rem > 0, row0);
            prev_complete = matches!(self.pos0_cache, Pos0Cache::Complete);
        }

        for (k, &draft) in drafts.iter().enumerate() {
            let prev_row = &out[k * words..(k + 1) * words];
            let next_start = (k + 1) * words;
            if prev_complete
                || !bit_is_set(prev_row, draft)
                || stop_ids.contains(&draft)
                || self.req.eos_ids().contains(&draft)
            {
                out[next_start..base_limit * words].fill(u32::MAX);
                return Ok((DraftMaskRows::Written, ForcedDraftExtension::default()));
            }
            let dst = &mut out[next_start..next_start + words];
            if probe_in_reasoning {
                let gate = probe_gate.as_mut().expect("reasoning gate present");
                if gate.advance(tokenizer, draft) {
                    probe_in_reasoning = false;
                    self.write_cached_pos0_with_ws(svocab, probe_ws_rem > 0, dst);
                    prev_complete = matches!(self.pos0_cache, Pos0Cache::Complete);
                } else {
                    write_reasoning_mask(svocab, gate, stop_ids, dst);
                }
            } else if probe_ws_rem > 0 && is_pure_ascii_ws_token(tokenizer, draft) {
                probe_ws_rem -= 1;
                self.write_cached_pos0_with_ws(svocab, probe_ws_rem > 0, dst);
                prev_complete = matches!(self.pos0_cache, Pos0Cache::Complete);
            } else {
                probe_ws_rem = 0;
                let req = probe_req.get_or_insert_with(|| {
                    let mut cloned = self.req.deep_clone();
                    if !self.spec_tokens.is_empty() {
                        let _ = cloned.rollback(self.spec_tokens.len());
                    }
                    cloned
                });
                req.consume(draft)
                    .with_context(|| format!("narrow speculative consume({draft}) failed"))?;
                match req.write_mask_into(dst)? {
                    GrammarMaskWrite::Tokens => {}
                    GrammarMaskWrite::Complete => {
                        req.write_eos_only_mask(dst);
                        prev_complete = true;
                    }
                }
            }
        }

        let mut ext = ForcedDraftExtension::default();
        if max_ext > 0 && !prev_complete && !probe_in_reasoning && probe_ws_rem == 0 {
            let max_fit = (out.len() / words).saturating_sub(base_limit).min(max_ext);
            if max_fit > 0 {
                let req = probe_req.get_or_insert_with(|| {
                    let mut cloned = self.req.deep_clone();
                    if !self.spec_tokens.is_empty() {
                        let _ = cloned.rollback(self.spec_tokens.len());
                    }
                    cloned
                });
                let initial_row = &out[drafts.len() * words..(drafts.len() + 1) * words];
                let (candidates, _raw_forced_bytes) = req.forced_draft_tokens_with_mask(
                    tokenizer,
                    max_fit,
                    stop_ids,
                    Some(initial_row),
                )?;
                for (j, &tok) in candidates.iter().enumerate() {
                    let k = drafts.len() + j;
                    let prev_row = &out[k * words..(k + 1) * words];
                    if prev_complete
                        || !bit_is_set(prev_row, tok)
                        || stop_ids.contains(&tok)
                        || req.eos_ids().contains(&tok)
                    {
                        break;
                    }
                    req.consume(tok)
                        .with_context(|| format!("narrow forced-draft consume({tok}) failed"))?;
                    ext.tokens.push(tok);
                    ext.forced_bytes_len += tokenizer.token_bytes_slice(tok).map_or(0, <[u8]>::len);
                    let next_start = (k + 1) * words;
                    let dst = &mut out[next_start..next_start + words];
                    match req.write_mask_into(dst)? {
                        GrammarMaskWrite::Tokens => {}
                        GrammarMaskWrite::Complete => {
                            req.write_eos_only_mask(dst);
                            prev_complete = true;
                        }
                    }
                }
            }
        }
        Ok((DraftMaskRows::Written, ext))
    }
}

#[inline]
fn is_pure_ascii_ws_token(tokenizer: &Tokenizer, id: u32) -> bool {
    if tokenizer.is_special(id) || tokenizer.is_added(id) {
        return false;
    }
    tokenizer
        .token_bytes_slice(id)
        .and_then(|b| std::str::from_utf8(b).ok())
        .is_some_and(is_all_ascii_ws)
}

#[inline]
fn write_reasoning_mask(
    svocab: &StructuredVocab,
    gate: &ReasoningGate,
    stop_ids: &[u32],
    row: &mut [u32],
) {
    row.fill(u32::MAX);
    for &id in stop_ids {
        clear_bit(row, id);
    }
    if gate.blocks_close_markers() {
        for &id in svocab.close_marker_ids.iter() {
            clear_bit(row, id);
        }
    }
}

/// Disjoint choice state for combined `tools` + `response_format` (`tool_choice: auto`).
#[derive(Clone)]
enum ChoiceStage {
    /// Inside prompt-opened `<think>...</think>` reasoning before either
    /// `</think>` or an early marked `<｜DSML｜` tool call.
    Reasoning { gate: ReasoningGate, lt: bool },
    /// Disjoint decision point: up to `ws_remaining` leading ASCII whitespace
    /// tokens stay here; `<` latches DSML (`DsmlOpener` -> `Dsml`); any valid
    /// JSON starter latches `Json`.
    Choose { ws_remaining: u8 },
    /// Mid-opener (`<` .. `<｜DSML｜ calls>`): forces exact DSML outer opener
    /// completion so `<prose>` can never escape.
    DsmlOpener {
        dsml: Box<DsmlMaskState>,
        prefix: String,
    },
    /// Inside a DSML `<｜DSML｜ calls>...</｜DSML｜ calls>` block (`require_call = true`).
    Dsml(Box<DsmlMaskState>),
    /// Immediately after a completed `</｜DSML｜ calls>` block: allows EOS,
    /// whitespace, and (when `allow_parallel`) another `<` DSML opener.
    AfterDsmlCall { allow_parallel: bool },
    /// Latched into `llguidance` JSON schema mode until EOS.
    Json(Box<StructuredMaskState>),
}

/// Combined `tools` + `response_format` (`tool_choice: auto`) mask lane state.
#[derive(Clone)]
pub(super) struct ToolsOrStructuredState {
    stage: ChoiceStage,
    /// Stored pristine JSON state while in `Reasoning`/`Choose` so we can
    /// latch `Json` without recompiling the schema.
    pending_json: Option<Box<StructuredMaskState>>,
    /// DSML `ParserConfig` with `require_call = true` used when latching DSML.
    dsml_config: ParserConfig,
    /// Cached choice mask `(json_initial & !eos) | opener_first_mask`.
    choice_mask: Arc<[u32]>,
    /// EOS token ids for post-DSML completion masks.
    eos_ids: Arc<[u32]>,
    allow_parallel: bool,
}

impl ToolsOrStructuredState {
    pub(super) fn new(
        dsml_config: &ParserConfig,
        req: GrammarRequest,
        starts_in_reasoning: bool,
        svocab: &StructuredVocab,
        stop_ids: &[u32],
    ) -> Result<Self> {
        let eos_ids: Arc<[u32]> = Arc::from(req.eos_ids());
        let words = req.pad_words();
        let json = StructuredMaskState::new(req, false, svocab.has_close_provenance)?;
        let mut choice = vec![0u32; words];
        json.write_cached_pos0(&mut choice);
        // Never allow bare EOS at the choice point: the model must emit either
        // a valid JSON answer or a DSML tool call.
        for &id in stop_ids {
            clear_bit(&mut choice, id);
        }
        for &id in eos_ids.iter() {
            clear_bit(&mut choice, id);
        }
        for (dst, &op) in choice.iter_mut().zip(svocab.opener_first_mask.iter()) {
            *dst |= op;
        }
        let mut forced_cfg = dsml_config.clone();
        forced_cfg.starts_in_reasoning = false;
        forced_cfg.starts_in_tool_calls = false;
        forced_cfg.require_call = true;
        forced_cfg.enforce_declared_tools = true;
        let allow_parallel = forced_cfg.allow_parallel;

        let stage = if starts_in_reasoning {
            ChoiceStage::Reasoning {
                gate: ReasoningGate::new(svocab.has_close_provenance),
                lt: false,
            }
        } else {
            ChoiceStage::Choose {
                ws_remaining: MAX_LEADING_WS_TOKENS,
            }
        };

        Ok(Self {
            stage,
            pending_json: Some(Box::new(json)),
            dsml_config: forced_cfg,
            choice_mask: Arc::from(choice),
            eos_ids,
            allow_parallel,
        })
    }

    pub(super) fn flush_speculative(&mut self) -> Result<()> {
        if let ChoiceStage::Json(json) = &mut self.stage {
            json.flush_speculative()?;
        } else if let Some(json) = &mut self.pending_json {
            json.flush_speculative()?;
        }
        Ok(())
    }

    fn write_after_dsml_mask(
        &self,
        svocab: &StructuredVocab,
        stop_ids: &[u32],
        allow_parallel: bool,
        out: &mut [u32],
    ) {
        out.fill(0);
        let ws_n = svocab.whitespace_mask.len().min(out.len());
        out[..ws_n].copy_from_slice(&svocab.whitespace_mask[..ws_n]);
        if allow_parallel {
            for (dst, &op) in out.iter_mut().zip(svocab.opener_first_mask.iter()) {
                *dst |= op;
            }
        }
        for &id in stop_ids {
            set_bit(out, id);
        }
        for &id in self.eos_ids.iter() {
            set_bit(out, id);
        }
    }

    pub(super) fn write_prefill_mask(
        &self,
        vocab: &Vocabulary,
        svocab: &StructuredVocab,
        stop_ids: &[u32],
        row: &mut [u32],
    ) {
        match &self.stage {
            ChoiceStage::Reasoning { gate, .. } => {
                write_reasoning_mask(svocab, gate, stop_ids, row);
            }
            ChoiceStage::Choose { ws_remaining } => {
                let n = self.choice_mask.len().min(row.len());
                row[..n].copy_from_slice(&self.choice_mask[..n]);
                if n < row.len() {
                    row[n..].fill(0);
                }
                if *ws_remaining > 0 {
                    for (dst, &ws) in row.iter_mut().zip(svocab.whitespace_mask.iter()) {
                        *dst |= ws;
                    }
                }
            }
            ChoiceStage::DsmlOpener { prefix, .. } => {
                write_opener_prefix_mask(svocab, prefix, row);
            }
            ChoiceStage::Dsml(dsml) => {
                row.fill(u32::MAX);
                vocab.write_mask(&dsml.parser, &dsml.undecoded, stop_ids, row);
            }
            ChoiceStage::AfterDsmlCall { allow_parallel } => {
                self.write_after_dsml_mask(svocab, stop_ids, *allow_parallel, row);
            }
            ChoiceStage::Json(json) => {
                json.write_prefill_mask(svocab, stop_ids, row);
            }
        }
    }

    fn start_dsml_opener(
        &self,
        vocab: &Vocabulary,
        tokenizer: &Tokenizer,
        id: u32,
        trimmed: &str,
    ) -> Result<ChoiceStage> {
        let mut dsml = Box::new(DsmlMaskState::from_config(self.dsml_config.clone(), false));
        vocab
            .advance_token(&mut dsml.parser, &mut dsml.undecoded, id)
            .map_err(|e| anyhow::anyhow!("DSML opener start failed: {}", e.message))?;
        if dsml.parser.dsml_frame_open() {
            Ok(ChoiceStage::Dsml(dsml))
        } else {
            let _ = tokenizer;
            let prefix = trimmed.to_owned();
            Ok(ChoiceStage::DsmlOpener { dsml, prefix })
        }
    }

    /// Advance one token on `self`. Returns `Ok(true)` if EOS terminated the lane.
    fn advance_one(
        &mut self,
        vocab: &Vocabulary,
        tokenizer: &Tokenizer,
        stop_ids: &[u32],
        id: u32,
    ) -> Result<bool> {
        let is_stop = stop_ids.contains(&id) || self.eos_ids.contains(&id);
        match &mut self.stage {
            ChoiceStage::Reasoning { gate, lt } => {
                if is_stop {
                    return Ok(true);
                }
                let early_dsml = *lt
                    && tokenizer.is_visible_added(id)
                    && tokenizer.token_bytes_slice(id) == Some(DSML_TOKEN.as_bytes());
                if early_dsml {
                    let mut dsml = Box::new(DsmlMaskState::from_config_tool_first(
                        self.dsml_config.clone(),
                    ));
                    dsml.parser
                        .feed_kind("<", false)
                        .map_err(|e| anyhow::anyhow!("early DSML `<` failed: {}", e.message))?;
                    vocab
                        .advance_token(&mut dsml.parser, &mut dsml.undecoded, id)
                        .map_err(|e| anyhow::anyhow!("early DSML marker failed: {}", e.message))?;
                    self.pending_json = None;
                    self.stage = ChoiceStage::DsmlOpener {
                        dsml,
                        prefix: format!("<{DSML_TOKEN}"),
                    };
                    return Ok(false);
                }
                if gate.advance(tokenizer, id) {
                    self.stage = ChoiceStage::Choose {
                        ws_remaining: MAX_LEADING_WS_TOKENS,
                    };
                    return Ok(false);
                }
                if !tokenizer.is_special(id) {
                    *lt = !tokenizer.is_added(id)
                        && tokenizer
                            .token_bytes_slice(id)
                            .is_some_and(|b| b.ends_with(b"<"));
                }
                Ok(false)
            }
            ChoiceStage::Choose { ws_remaining } => {
                if is_stop {
                    return Ok(true);
                }
                if tokenizer.is_special(id) {
                    return Ok(false);
                }
                let bytes = tokenizer
                    .token_bytes_slice(id)
                    .with_context(|| format!("unknown token {id} at tools+json choice"))?;
                let text = std::str::from_utf8(bytes).unwrap_or("");
                let trimmed = trim_leading_ascii_ws(text);
                if trimmed.is_empty() {
                    // Pure leading whitespace: stay at the disjoint choice point
                    // up to MAX_LEADING_WS_TOKENS.
                    *ws_remaining = ws_remaining.saturating_sub(1);
                    return Ok(false);
                }
                if trimmed.starts_with('<') {
                    let next = self.start_dsml_opener(vocab, tokenizer, id, trimmed)?;
                    self.pending_json = None;
                    self.stage = next;
                    return Ok(false);
                }
                // Non-whitespace, non-`<`: latch JSON mode!
                let mut json = self
                    .pending_json
                    .take()
                    .context("missing pending JSON state at choice latch")?;
                let ended = json.catch_up(tokenizer, stop_ids, &[id])?;
                self.stage = ChoiceStage::Json(json);
                Ok(ended)
            }
            ChoiceStage::DsmlOpener { dsml, prefix } => {
                if is_stop {
                    return Ok(true);
                }
                vocab
                    .advance_token(&mut dsml.parser, &mut dsml.undecoded, id)
                    .map_err(|e| anyhow::anyhow!("DSML opener token failed: {}", e.message))?;
                if let Some(bytes) = tokenizer.token_bytes_slice(id) {
                    if let Ok(text) = std::str::from_utf8(bytes) {
                        prefix.push_str(text);
                    }
                }
                if dsml.parser.dsml_frame_open() {
                    let moved = std::mem::replace(
                        dsml,
                        Box::new(DsmlMaskState::from_config(self.dsml_config.clone(), false)),
                    );
                    self.stage = ChoiceStage::Dsml(moved);
                }
                Ok(false)
            }
            ChoiceStage::Dsml(dsml) => {
                if is_stop {
                    return Ok(true);
                }
                let was_open = dsml.parser.dsml_frame_open();
                dsml.advance(vocab, tokenizer, id)
                    .map_err(|e| anyhow::anyhow!("DSML masked token failed: {}", e.message))?;
                if was_open && !dsml.parser.dsml_frame_open() {
                    let starts_next_lt = self.allow_parallel
                        && !tokenizer.is_added(id)
                        && tokenizer
                            .token_bytes_slice(id)
                            .and_then(|b| std::str::from_utf8(b).ok())
                            .and_then(|s| s.rsplit_once('>'))
                            .is_some_and(|(_, tail)| trim_leading_ascii_ws(tail) == "<");
                    if starts_next_lt {
                        let mut next_dsml =
                            Box::new(DsmlMaskState::from_config(self.dsml_config.clone(), false));
                        next_dsml.parser.feed_kind("<", false).map_err(|e| {
                            anyhow::anyhow!("parallel DSML `<` failed: {}", e.message)
                        })?;
                        self.stage = ChoiceStage::DsmlOpener {
                            dsml: next_dsml,
                            prefix: "<".to_owned(),
                        };
                    } else {
                        self.stage = ChoiceStage::AfterDsmlCall {
                            allow_parallel: self.allow_parallel,
                        };
                    }
                }
                Ok(false)
            }
            ChoiceStage::AfterDsmlCall { allow_parallel } => {
                if is_stop {
                    return Ok(true);
                }
                if tokenizer.is_special(id) {
                    return Ok(false);
                }
                let bytes = tokenizer.token_bytes_slice(id).unwrap_or(&[]);
                let text = std::str::from_utf8(bytes).unwrap_or("");
                let trimmed = trim_leading_ascii_ws(text);
                if trimmed.is_empty() {
                    return Ok(false);
                }
                if *allow_parallel && trimmed.starts_with('<') {
                    let next = self.start_dsml_opener(vocab, tokenizer, id, trimmed)?;
                    self.stage = next;
                }
                Ok(false)
            }
            ChoiceStage::Json(json) => json.catch_up(tokenizer, stop_ids, &[id]),
        }
    }

    pub(super) fn catch_up(
        &mut self,
        vocab: &Vocabulary,
        tokenizer: &Tokenizer,
        stop_ids: &[u32],
        suffix: &[u32],
    ) -> Result<bool> {
        if let ChoiceStage::Json(json) = &mut self.stage {
            return json.catch_up(tokenizer, stop_ids, suffix);
        }
        for (i, &id) in suffix.iter().enumerate() {
            if self.advance_one(vocab, tokenizer, stop_ids, id)? {
                return Ok(true);
            }
            if let ChoiceStage::Json(json) = &mut self.stage {
                let rest = &suffix[i + 1..];
                return json.catch_up(tokenizer, stop_ids, rest);
            }
        }
        Ok(false)
    }

    pub(super) fn classify_drafts(
        &self,
        vocab: &Vocabulary,
        tokenizer: &Tokenizer,
        stop_ids: &[u32],
        drafts: &[u32],
    ) -> Option<DraftMaskRows> {
        match &self.stage {
            ChoiceStage::Reasoning { gate, lt } => {
                if *lt || !gate.drafts_stay_stops_only(tokenizer, stop_ids, drafts) {
                    return None;
                }
                let any_lt_or_dsml = drafts.iter().any(|&id| {
                    tokenizer
                        .token_bytes_slice(id)
                        .is_some_and(|b| b.contains(&b'<') || b == DSML_TOKEN.as_bytes())
                });
                (!any_lt_or_dsml).then_some(DraftMaskRows::StopsOnly(drafts.len() + 1))
            }
            ChoiceStage::Dsml(dsml) => {
                // Only use DSML fast classify while every draft keeps the frame
                // open (otherwise `AfterDsmlCall` must constrain the tail).
                match vocab.classify_draft_masks(&dsml.parser, &dsml.undecoded, stop_ids, drafts) {
                    Some(DraftMaskRows::StopsOnly(n)) => Some(DraftMaskRows::StopsOnly(n)),
                    _ => None,
                }
            }
            ChoiceStage::Json(json) => json.classify_drafts(tokenizer, stop_ids, drafts),
            ChoiceStage::Choose { .. }
            | ChoiceStage::DsmlOpener { .. }
            | ChoiceStage::AfterDsmlCall { .. } => None,
        }
    }

    pub(super) fn fill_width_one_row(
        &mut self,
        vocab: &Vocabulary,
        svocab: &StructuredVocab,
        stop_ids: &[u32],
        out: &mut [u32],
    ) -> Result<DraftMaskRows> {
        match &mut self.stage {
            ChoiceStage::Reasoning { gate, .. } if !gate.blocks_close_markers() => {
                Ok(DraftMaskRows::StopsOnly(1))
            }
            ChoiceStage::Json(json) => json.fill_width_one_row(svocab, stop_ids, out),
            _ => {
                self.write_prefill_mask(vocab, svocab, stop_ids, out);
                Ok(DraftMaskRows::Written)
            }
        }
    }

    pub(super) fn prepare_draft_masks_inplace(
        &mut self,
        vocab: &Vocabulary,
        tokenizer: &Tokenizer,
        svocab: &StructuredVocab,
        stop_ids: &[u32],
        drafts: &[u32],
        out: &mut [u32],
        words: usize,
    ) -> Result<DraftMaskRows> {
        let (rows, _ext) = self.prepare_draft_masks_with_forced_ext_inplace(
            vocab, tokenizer, svocab, stop_ids, drafts, 0, out, words,
        )?;
        Ok(rows)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare_draft_masks_with_forced_ext_inplace(
        &mut self,
        vocab: &Vocabulary,
        tokenizer: &Tokenizer,
        svocab: &StructuredVocab,
        stop_ids: &[u32],
        drafts: &[u32],
        max_ext: usize,
        out: &mut [u32],
        words: usize,
    ) -> Result<(DraftMaskRows, ForcedDraftExtension)> {
        if let ChoiceStage::Json(json) = &mut self.stage {
            return json.prepare_draft_masks_with_forced_ext_inplace(
                tokenizer, svocab, stop_ids, drafts, max_ext, out, words,
            );
        }
        // Fast path during pure `<think>` reasoning.
        if let Some(fast) = self.classify_drafts(vocab, tokenizer, stop_ids, drafts) {
            return Ok((fast, ForcedDraftExtension::default()));
        }
        // For `Reasoning` / `Choose` / `DsmlOpener` / `Dsml` / `AfterDsmlCall`,
        // clone only the tiny non-JSON or transition probe state.
        self.prepare_draft_masks_with_forced_ext_shared(
            vocab, tokenizer, svocab, stop_ids, drafts, max_ext, out, words,
        )
    }

    pub(super) fn prepare_draft_masks_shared(
        &self,
        vocab: &Vocabulary,
        tokenizer: &Tokenizer,
        svocab: &StructuredVocab,
        stop_ids: &[u32],
        drafts: &[u32],
        out: &mut [u32],
        words: usize,
    ) -> Result<DraftMaskRows> {
        let (rows, _ext) = self.prepare_draft_masks_with_forced_ext_shared(
            vocab, tokenizer, svocab, stop_ids, drafts, 0, out, words,
        )?;
        Ok(rows)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare_draft_masks_with_forced_ext_shared(
        &self,
        vocab: &Vocabulary,
        tokenizer: &Tokenizer,
        svocab: &StructuredVocab,
        stop_ids: &[u32],
        drafts: &[u32],
        max_ext: usize,
        out: &mut [u32],
        words: usize,
    ) -> Result<(DraftMaskRows, ForcedDraftExtension)> {
        if let ChoiceStage::Json(json) = &self.stage {
            return json.prepare_draft_masks_with_forced_ext_shared(
                tokenizer, svocab, stop_ids, drafts, max_ext, out, words,
            );
        }
        if let Some(fast) = self.classify_drafts(vocab, tokenizer, stop_ids, drafts) {
            return Ok((fast, ForcedDraftExtension::default()));
        }
        let base_limit = drafts.len() + 1;
        self.write_prefill_mask(vocab, svocab, stop_ids, &mut out[..words]);
        if base_limit <= 1 {
            return Ok((DraftMaskRows::Written, ForcedDraftExtension::default()));
        }
        let mut probe = self.clone();
        let mut prev_complete = false;
        for (k, &draft) in drafts.iter().enumerate() {
            let prev_row = &out[k * words..(k + 1) * words];
            let next_start = (k + 1) * words;
            if prev_complete
                || !bit_is_set(prev_row, draft)
                || stop_ids.contains(&draft)
                || self.eos_ids.contains(&draft)
            {
                out[next_start..base_limit * words].fill(u32::MAX);
                return Ok((DraftMaskRows::Written, ForcedDraftExtension::default()));
            }
            if probe.advance_one(vocab, tokenizer, stop_ids, draft)? {
                out[next_start..base_limit * words].fill(u32::MAX);
                return Ok((DraftMaskRows::Written, ForcedDraftExtension::default()));
            }
            let dst = &mut out[next_start..next_start + words];
            if let ChoiceStage::Json(json) = &mut probe.stage {
                json.ensure_pos0_cached()?;
                json.write_cached_pos0(dst);
                prev_complete = matches!(json.pos0_cache, Pos0Cache::Complete);
            } else {
                probe.write_prefill_mask(vocab, svocab, stop_ids, dst);
            }
        }

        let mut ext = ForcedDraftExtension::default();
        if max_ext > 0 && !prev_complete {
            if let ChoiceStage::Json(json) = &mut probe.stage {
                let max_fit = (out.len() / words).saturating_sub(base_limit).min(max_ext);
                if max_fit > 0 {
                    let initial_row = &out[drafts.len() * words..(drafts.len() + 1) * words];
                    let (candidates, _raw_forced_bytes) = json.req.forced_draft_tokens_with_mask(
                        tokenizer,
                        max_fit,
                        stop_ids,
                        Some(initial_row),
                    )?;
                    for (j, &tok) in candidates.iter().enumerate() {
                        let k = drafts.len() + j;
                        let prev_row = &out[k * words..(k + 1) * words];
                        if prev_complete
                            || !bit_is_set(prev_row, tok)
                            || stop_ids.contains(&tok)
                            || json.req.eos_ids().contains(&tok)
                        {
                            break;
                        }
                        json.req.consume(tok).with_context(|| {
                            format!("tools+json forced-draft consume({tok}) failed")
                        })?;
                        ext.tokens.push(tok);
                        ext.forced_bytes_len +=
                            tokenizer.token_bytes_slice(tok).map_or(0, <[u8]>::len);
                        let next_start = (k + 1) * words;
                        let dst = &mut out[next_start..next_start + words];
                        match json.req.write_mask_into(dst)? {
                            GrammarMaskWrite::Tokens => {}
                            GrammarMaskWrite::Complete => {
                                json.req.write_eos_only_mask(dst);
                                prev_complete = true;
                            }
                        }
                    }
                }
            }
        }
        Ok((DraftMaskRows::Written, ext))
    }
}

fn write_opener_prefix_mask(svocab: &StructuredVocab, prefix: &str, row: &mut [u32]) {
    if let Some(mask) = svocab.opener_step_mask(prefix) {
        let n = mask.len().min(row.len());
        row[..n].copy_from_slice(&mask[..n]);
        if n < row.len() {
            row[n..].fill(0);
        }
    } else {
        // Defensive fallback: never emit an all-zero mask that would fault the
        // sampler; fall back to neutral all-ones if an unexpected prefix occurs.
        row.fill(u32::MAX);
    }
}

#[cfg(test)]
#[path = "forced_draft_tests.rs"]
mod forced_draft_tests;

#[cfg(test)]
#[path = "structured_tests.rs"]
mod structured_tests;
