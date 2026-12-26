//! Rank-local handoff from a completed proposal to its target verifier.
use super::*;
use crate::contract_stage::PackageContracts;
use crate::dual_mode::live::NarrowCohortSlot;
use crate::packed_mask_contract::Layout;
use ember_core::tool_parser::{
    DraftMaskRows, DsmlMaskVocabulary, NativeParseError, NativeParser, NativeToolFormat,
    ParserConfig,
};
use std::sync::Arc;

mod staging_copy;
mod structured;

pub(crate) use self::structured::ForcedDraftExtension;
use self::structured::{
    cached_structured_vocab, StructuredMaskState, StructuredVocab, ToolsOrStructuredState,
};

type Vocabulary = DsmlMaskVocabulary<Arc<ember_core::Tokenizer>>;

struct VocabCacheSlot {
    tokenizer: std::sync::Weak<ember_core::Tokenizer>,
    vocab: Arc<std::sync::Mutex<std::sync::Weak<Vocabulary>>>,
}

/// Share the immutable 129k-token DSML mask vocabulary across TP ranks booted
/// with the same `Arc<Tokenizer>` so TP4 builds it once instead of four times.
fn cached_vocabulary(tokenizer: &Arc<ember_core::Tokenizer>) -> Arc<Vocabulary> {
    static CACHE: std::sync::OnceLock<std::sync::Mutex<Vec<VocabCacheSlot>>> =
        std::sync::OnceLock::new();
    let registry = CACHE.get_or_init(|| std::sync::Mutex::new(Vec::new()));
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
            let vocab = Arc::new(std::sync::Mutex::new(std::sync::Weak::new()));
            slots.push(VocabCacheSlot {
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
    let built = Arc::new(DsmlMaskVocabulary::new(Arc::clone(tokenizer)));
    *guard = Arc::downgrade(&built);
    built
}

/// One submitted request row handed to [`PackedMasks::publish_batch`].
pub(crate) struct PublishRow<'a> {
    pub(crate) row: usize,
    pub(crate) limit: usize,
    pub(crate) identity: (i64, i64),
    pub(crate) text: &'a [u32],
    pub(crate) lane: Option<&'a mut MaskLane>,
}

/// Per-lane DSML parser and thinking-preamble state.
#[derive(Clone)]
pub(super) struct DsmlMaskState {
    pub(super) parser: NativeParser,
    pub(super) undecoded: Vec<u8>,
    /// The prompt-opened reasoning block before the first marked tool marker.
    preamble: Option<Preamble>,
    /// The parser moved to the first marked tool marker, where the served
    /// projection starts its own.
    tool_first: bool,
    /// Whether the first close after that marker is a boundary.
    boundary: Option<bool>,
    /// The projection's parser resumes after a boundary close's newlines.
    skip_newlines: bool,
}

impl DsmlMaskState {
    pub(super) fn from_config(mut config: ParserConfig, starts_in_reasoning: bool) -> Self {
        config.starts_in_reasoning = starts_in_reasoning;
        Self {
            parser: NativeParser::new_mask_only(config),
            undecoded: Vec::new(),
            preamble: starts_in_reasoning.then_some(Preamble { lt: false }),
            tool_first: false,
            boundary: None,
            skip_newlines: false,
        }
    }

    pub(super) fn from_config_tool_first(mut config: ParserConfig) -> Self {
        config.starts_in_reasoning = false;
        Self {
            parser: NativeParser::new_mask_only(config),
            undecoded: Vec::new(),
            preamble: None,
            tool_first: true,
            boundary: None,
            skip_newlines: false,
        }
    }

    pub(super) fn advance(
        &mut self,
        vocab: &Vocabulary,
        tokenizer: &ember_core::Tokenizer,
        id: u32,
    ) -> Result<(), NativeParseError> {
        let marker = self.preamble.as_ref().is_some_and(|preamble| preamble.lt)
            && self.undecoded.is_empty()
            && tokenizer.is_visible_added(id)
            && tokenizer.token_bytes_slice(id) == Some("｜DSML｜".as_bytes());
        if marker {
            let mut config = (*self.parser.shared_config()).clone();
            config.starts_in_reasoning = false;
            self.parser = NativeParser::new_mask_only(config);
            self.preamble = None;
            self.tool_first = true;
            // The marker starts at the plain `<` the lane already consumed.
            self.parser.feed_kind("<", false)?;
        }
        if self.preamble.is_none() && self.tool_first {
            if self.skip_newlines {
                // A special token is invisible: the newlines may still follow.
                if !tokenizer.is_special(id) {
                    self.skip_newlines = false;
                    let plain = tokenizer
                        .visible_plain_utf8(id)
                        .filter(|_| !tokenizer.is_added(id) && self.undecoded.is_empty());
                    if let Some(rest) = plain.map(|text| text.trim_start_matches('\n')) {
                        if rest.is_empty() {
                            return Ok(());
                        }
                        return self.parser.feed_kind(rest, false).map(|_| ());
                    }
                }
            } else if self.boundary.is_none() && tokenizer.is_close_marker_token(id) {
                let splits = !self.parser.has_unfinished_call();
                self.boundary = Some(splits);
                if splits {
                    self.skip_newlines = true;
                    return Ok(());
                }
            }
        }
        vocab.advance_token(&mut self.parser, &mut self.undecoded, id)?;
        if let Some(preamble) = &mut self.preamble {
            // A special token is invisible: the visible text is unchanged.
            if !tokenizer.is_special(id) {
                preamble.lt = !tokenizer.is_added(id)
                    && self.undecoded.is_empty()
                    && tokenizer
                        .token_bytes_slice(id)
                        .is_some_and(|bytes| bytes.ends_with(b"<"));
            }
            if !self.parser.in_reasoning() {
                // The reasoning close was consumed; an ordinary lane from here.
                self.preamble = None;
            }
        }
        Ok(())
    }
}

#[derive(Clone)]
enum MaskMode {
    Dsml(Box<DsmlMaskState>),
    Structured(Box<StructuredMaskState>),
    ToolsOrStructured(Box<ToolsOrStructuredState>),
}

/// Independent of publication: buffered streams, stops and SSE holdbacks do not
/// change the token prefix against which the target verifies its drafts.
///
/// Covers DSML tool frames, structured outputs (`response_format`), and
/// combined `tools + response_format` on one unified speculative mask plane.
#[derive(Clone)]
pub(crate) struct MaskLane {
    stop_ids: Arc<[u32]>,
    committed: usize,
    identity: Option<(i64, i64)>,
    retired: bool,
    mode: MaskMode,
}

const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<MaskLane>();
};

/// A thinking-on stream's prompt-opened reasoning block.
#[derive(Clone)]
struct Preamble {
    /// The visible text ends in a plain `<`: the byte a marked `<|DSML|`
    /// marker starts with.
    lt: bool,
}

impl std::fmt::Debug for MaskLane {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MaskLane")
            .field("identity", &self.identity)
            .field("committed", &self.committed)
            .finish_non_exhaustive()
    }
}

fn collect_stop_ids(eos: &[u32], stops: &[Vec<u32>]) -> Arc<[u32]> {
    let mut stop_ids = eos.to_vec();
    stop_ids.extend(stops.iter().filter_map(|seq| match seq.as_slice() {
        [id] => Some(*id),
        _ => None,
    }));
    stop_ids.into()
}

impl MaskLane {
    pub(crate) fn new(
        config: &ParserConfig,
        reasoning: bool,
        eos: &[u32],
        stops: &[Vec<u32>],
    ) -> Option<Box<Self>> {
        if !matches!(config.format, NativeToolFormat::Dsml { .. }) {
            return None;
        }
        let starts_in_reasoning = reasoning && !config.starts_in_tool_calls;
        Some(Box::new(Self {
            stop_ids: collect_stop_ids(eos, stops),
            committed: 0,
            identity: None,
            retired: false,
            mode: MaskMode::Dsml(Box::new(DsmlMaskState::from_config(
                config.clone(),
                starts_in_reasoning,
            ))),
        }))
    }

    /// Build a speculative packed-mask lane for a pure `response_format`
    /// (`json_object` / `json_schema`) request, optionally preceded by
    /// prompt-opened `<think>...</think>` reasoning.
    pub(crate) fn new_structured(
        req: ember_core::grammar::GrammarRequest,
        reasoning: bool,
        tokenizer: &ember_core::Tokenizer,
        eos: &[u32],
        stops: &[Vec<u32>],
    ) -> Result<Box<Self>> {
        let state = StructuredMaskState::new(req, reasoning, tokenizer.has_close_provenance())?;
        anyhow::ensure!(
            !state.is_complete_initial(),
            "the grammar admits no token at admission; the request is unsatisfiable"
        );
        Ok(Box::new(Self {
            stop_ids: collect_stop_ids(eos, stops),
            committed: 0,
            identity: None,
            retired: false,
            mode: MaskMode::Structured(Box::new(state)),
        }))
    }

    /// Build a speculative packed-mask lane for combined `tools` +
    /// `response_format` on a DSML frontend. `required` / named tool choices
    /// delegate to pure DSML enforcement; `auto` enters the disjoint `<` DSML
    /// vs JSON schema choice state.
    pub(crate) fn new_tools_or_structured(
        config: &ParserConfig,
        req: ember_core::grammar::GrammarRequest,
        reasoning: bool,
        tokenizer: &Arc<ember_core::Tokenizer>,
        eos: &[u32],
        stops: &[Vec<u32>],
    ) -> Result<Box<Self>> {
        if !matches!(config.format, NativeToolFormat::Dsml { .. }) {
            return Self::new_structured(req, reasoning, tokenizer, eos, stops);
        }
        if config.require_call || config.selected_tool.is_some() || config.starts_in_tool_calls {
            return Self::new(config, reasoning, eos, stops)
                .context("DSML ParserConfig must build a DSML mask lane");
        }
        let stop_ids = collect_stop_ids(eos, stops);
        let svocab = cached_structured_vocab(tokenizer);
        let state =
            ToolsOrStructuredState::new(config, req, reasoning, &svocab, stop_ids.as_ref())?;
        Ok(Box::new(Self {
            stop_ids,
            committed: 0,
            identity: None,
            retired: false,
            mode: MaskMode::ToolsOrStructured(Box::new(state)),
        }))
    }

    /// True while this lane's incremental mask state has not retired.
    pub(in crate::serve) fn is_active(&self) -> bool {
        !self.retired
    }

    /// True when this lane carries a structured-output (`response_format`)
    /// constraint (pure or combined with `tools`).
    #[inline]
    pub(in crate::serve) fn is_structured(&self) -> bool {
        matches!(
            self.mode,
            MaskMode::Structured(_) | MaskMode::ToolsOrStructured(_)
        )
    }

    /// True when this lane's incremental parser is caught up to a committed
    /// output slice of length `committed_len`.
    #[inline]
    pub(in crate::serve) fn is_caught_up(&self, committed_len: usize) -> bool {
        self.committed == committed_len
    }

    /// True when this lane is retired or currently outside any open DSML frame
    /// in a state where plain (non-visible-added) draft and SA tail tokens keep
    /// every target row provably `AllOnes`.
    #[inline]
    pub(in crate::serve) fn sa_base_unconstrained(&self) -> bool {
        if self.retired {
            return true;
        }
        match &self.mode {
            MaskMode::Dsml(dsml) => dsml.parser.plain_drafts_unconstrained(),
            MaskMode::Structured(_) | MaskMode::ToolsOrStructured(_) => false,
        }
    }

    /// When this lane is active inside `Mode::DsmlValue` with an empty UTF-8
    /// carry buffer and plain tag-prefix state, returns `Some((max_extra_bytes,
    /// stop_ids))` such that any sequence of non-stop, non-added plain UTF-8
    /// draft + SA tokens within `max_extra_bytes` keeps every target row
    /// (`0..layout.width`) provably `DraftMaskRows::StopsOnly`.
    #[inline]
    pub(in crate::serve) fn sa_value_stops_only_headroom(&self) -> Option<(usize, &[u32])> {
        if self.retired {
            return None;
        }
        match &self.mode {
            MaskMode::Dsml(dsml) => dsml
                .parser
                .dsml_value_sa_byte_headroom(&dsml.undecoded)
                .map(|bytes| (bytes, self.stop_ids.as_ref())),
            MaskMode::Structured(_) | MaskMode::ToolsOrStructured(_) => None,
        }
    }

    /// True when this lane can legally accept SA tail extensions (either
    /// unconstrained `AllOnes` or `Mode::DsmlValue` `StopsOnly`).
    #[inline]
    pub(in crate::serve) fn sa_base_eligible(&self) -> bool {
        self.sa_base_unconstrained() || self.sa_value_stops_only_headroom().is_some()
    }

    /// True when this lane is an active structured-output (`response_format` or
    /// `tools + response_format`) lane eligible for zero-cost `llguidance`
    /// grammar-forced speculative draft extraction beyond Phase-1 proposals.
    #[inline]
    pub(in crate::serve) fn may_allow_forced_draft(&self) -> bool {
        !self.retired && self.is_structured()
    }

    /// Conservative pre-launch SA eligibility check before Phase-1 shadow
    /// `catch_up`: returns `true` when the lane is retired, has uncommitted
    /// tokens that may transition into an SA-eligible state during shadow
    /// catch-up, or is already in an SA-eligible base state (`AllOnes` or
    /// `Mode::DsmlValue` `StopsOnly`).
    #[inline]
    pub(in crate::serve) fn may_allow_sa(&self, committed_len: usize) -> bool {
        if self.is_structured() {
            return self.retired;
        }
        self.retired || self.committed != committed_len || self.sa_base_eligible()
    }

    /// Exact midpoint SA mask policy after Phase-1 shadow `catch_up`: returns
    /// `Unmasked` if retired, `Forbidden` if not caught up or inside a
    /// constrained DSML/structured state, `AllOnesPlain` outside open frames,
    /// or `DsmlValueStopsOnly` inside `Mode::DsmlValue` with byte headroom.
    #[inline]
    pub(in crate::serve) fn sa_midpoint_policy(
        &self,
        committed_len: usize,
    ) -> crate::mtp_serve::sa_tail::SaMaskPolicy<'_> {
        use crate::mtp_serve::sa_tail::SaMaskPolicy;
        if !self.is_active() {
            return SaMaskPolicy::Unmasked;
        }
        if !self.is_caught_up(committed_len) {
            return SaMaskPolicy::Forbidden;
        }
        if self.sa_base_unconstrained() {
            return SaMaskPolicy::AllOnesPlain;
        }
        if let Some((max_extra_bytes, stop_ids)) = self.sa_value_stops_only_headroom() {
            return SaMaskPolicy::DsmlValueStopsOnly {
                max_extra_bytes,
                stop_ids,
            };
        }
        SaMaskPolicy::Forbidden
    }

    /// Maximum prefix of `sa_candidates` that can extend `prop_drafts` while
    /// keeping every target mask row provably `AllOnes` (`u32::MAX`) or
    /// `StopsOnly` (`!stop_ids`) across `PackedMasks`'s `layout.width` stride.
    #[cfg(test)]
    #[must_use]
    pub(in crate::serve) fn allowed_sa_extension(
        &self,
        tokenizer: &ember_core::Tokenizer,
        prop_drafts: &[u32],
        sa_candidates: &[u32],
    ) -> usize {
        use crate::mtp_serve::sa_tail::SaTokenClass;
        let policy = self.sa_midpoint_policy(self.committed);
        let classify = |id| SaTokenClass::classify(tokenizer, id);
        let Some(rem_bytes) = policy.validate_prop_drafts(prop_drafts, &classify) else {
            return 0;
        };
        policy.allowed_sa_prefix(rem_bytes, sa_candidates, &classify)
    }

    /// True when every target row (`0..limit`) produced for this lane is
    /// provably `AllOnes` regardless of which Phase-1 drafts (`0..limit - 1`)
    /// `packed-proposal` emits. Matches `DsmlMaskVocabulary::drafts_unconstrained`
    /// conservatively so waves whose lanes are all draft-independent can skip
    /// `packed_drafts` reads and stream-chain Phase 1 -> Phase 2 with zero
    /// midpoint sync.
    pub(in crate::serve) fn is_unconditionally_unconstrained(&self, limit: usize) -> bool {
        if self.retired {
            return true;
        }
        let MaskMode::Dsml(dsml) = &self.mode else {
            return false;
        };
        if dsml.parser.dsml_frame_open() {
            return false;
        }
        if limit <= 1 {
            return true;
        }
        if dsml.parser.in_reasoning() {
            return match &dsml.preamble {
                None => limit <= 4,
                Some(preamble) => !preamble.lt && dsml.undecoded.is_empty() && limit <= 2,
            };
        }
        false
    }

    pub(in crate::serve) fn needs_prefill_overlay(&self) -> bool {
        match &self.mode {
            MaskMode::Dsml(dsml) => dsml.parser.dsml_frame_open(),
            MaskMode::Structured(_) | MaskMode::ToolsOrStructured(_) => !self.retired,
        }
    }

    /// Follow this request when its owner moves it to a world-agreed slot.
    pub(in crate::serve) fn move_slot(
        &mut self,
        old: i64,
        new: i64,
        generation: i64,
    ) -> Result<()> {
        self.move_slot_with_generation(old, generation, new, generation)
    }

    /// Follow this request when its owner moves it to a world-agreed slot
    /// and/or advances its device `Generation[slot]` epoch during dual-mode
    /// Phase-2c `restore*` or `NarrowJoin`.
    pub(in crate::serve) fn move_slot_with_generation(
        &mut self,
        old: i64,
        old_generation: i64,
        new: i64,
        new_generation: i64,
    ) -> Result<()> {
        if let Some(identity) = &mut self.identity {
            anyhow::ensure!(
                *identity == (old, old_generation),
                "packed mask slot move belongs to a different request"
            );
            *identity = (new, new_generation);
        }
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn dsml(&self) -> &DsmlMaskState {
        match &self.mode {
            MaskMode::Dsml(dsml) => dsml,
            _ => panic!("expected DSML MaskLane in test"),
        }
    }

    #[cfg(test)]
    pub(super) fn dsml_mut(&mut self) -> &mut DsmlMaskState {
        match &mut self.mode {
            MaskMode::Dsml(dsml) => dsml,
            _ => panic!("expected DSML MaskLane in test"),
        }
    }

    #[cfg(test)]
    pub(super) fn advance(
        &mut self,
        vocab: &Vocabulary,
        tokenizer: &ember_core::Tokenizer,
        id: u32,
    ) -> Result<(), NativeParseError> {
        self.dsml_mut().advance(vocab, tokenizer, id)
    }

    fn flush_speculative(&mut self) -> Result<()> {
        match &mut self.mode {
            MaskMode::Dsml(_) => Ok(()),
            MaskMode::Structured(s) => s.flush_speculative(),
            MaskMode::ToolsOrStructured(t) => t.flush_speculative(),
        }
    }

    fn catch_up(
        &mut self,
        vocab: &Vocabulary,
        tokenizer: &ember_core::Tokenizer,
        identity: (i64, i64),
        text: &[u32],
    ) -> Result<()> {
        if self.identity == Some(identity) && self.committed == text.len() {
            return Ok(());
        }
        anyhow::ensure!(
            self.identity.get_or_insert(identity) == &identity,
            "packed mask parser belongs to a different request generation"
        );
        let suffix = text
            .get(self.committed..)
            .context("packed mask committed prefix moved backwards")?;
        if !self.retired {
            match &mut self.mode {
                MaskMode::Dsml(dsml) => {
                    for &id in suffix {
                        if dsml.advance(vocab, tokenizer, id).is_err() {
                            anyhow::ensure!(
                                tokenizer.token_bytes_slice(id).is_some()
                                    || tokenizer.is_special(id),
                                "committed DSML token {id} is absent from the package tokenizer"
                            );
                            // The actual native projection owns malformed-frame handling.
                            // Once it cannot parse the prefix there is no further DSML
                            // state to constrain, here or in a hypothetical continuation.
                            self.retired = true;
                            break;
                        }
                    }
                }
                MaskMode::Structured(s) => {
                    if s.catch_up(tokenizer, &self.stop_ids, suffix)? {
                        self.retired = true;
                    }
                }
                MaskMode::ToolsOrStructured(t) => {
                    if t.catch_up(vocab, tokenizer, &self.stop_ids, suffix)? {
                        self.retired = true;
                    }
                }
            }
        }
        self.committed = text.len();
        Ok(())
    }

    fn write_prefill_mask(&self, vocab: &Vocabulary, svocab: &StructuredVocab, row: &mut [u32]) {
        match &self.mode {
            MaskMode::Dsml(dsml) => {
                row.fill(u32::MAX);
                vocab.write_mask(&dsml.parser, &[], &self.stop_ids, row);
            }
            MaskMode::Structured(s) => s.write_prefill_mask(svocab, &self.stop_ids, row),
            MaskMode::ToolsOrStructured(t) => {
                t.write_prefill_mask(vocab, svocab, &self.stop_ids, row)
            }
        }
    }

    fn fill_width_one_row(
        &mut self,
        vocab: &Vocabulary,
        svocab: &StructuredVocab,
        out: &mut [u32],
        words: usize,
    ) -> Result<DraftMaskRows> {
        if self.retired {
            return Ok(DraftMaskRows::AllOnes);
        }
        match &mut self.mode {
            MaskMode::Dsml(dsml) => vocab
                .prepare_draft_masks(
                    &dsml.parser,
                    &dsml.undecoded,
                    &self.stop_ids,
                    &[],
                    out,
                    words,
                )
                .map_err(|error| anyhow::anyhow!("width-1 DSML mask: {}", error.message)),
            MaskMode::Structured(s) => s.fill_width_one_row(svocab, &self.stop_ids, out),
            MaskMode::ToolsOrStructured(t) => {
                t.fill_width_one_row(vocab, svocab, &self.stop_ids, out)
            }
        }
    }

    fn classify_drafts(
        &self,
        vocab: &Vocabulary,
        tokenizer: &ember_core::Tokenizer,
        drafts: &[u32],
    ) -> Option<DraftMaskRows> {
        match &self.mode {
            MaskMode::Dsml(dsml) => {
                vocab.classify_draft_masks(&dsml.parser, &dsml.undecoded, &self.stop_ids, drafts)
            }
            MaskMode::Structured(s) => s.classify_drafts(tokenizer, &self.stop_ids, drafts),
            MaskMode::ToolsOrStructured(t) => {
                t.classify_drafts(vocab, tokenizer, &self.stop_ids, drafts)
            }
        }
    }

    fn prepare_draft_masks_inplace(
        &mut self,
        vocab: &Vocabulary,
        tokenizer: &ember_core::Tokenizer,
        svocab: &StructuredVocab,
        drafts: &[u32],
        out: &mut [u32],
        words: usize,
    ) -> Result<DraftMaskRows> {
        match &mut self.mode {
            MaskMode::Dsml(dsml) => vocab
                .prepare_draft_masks(
                    &dsml.parser,
                    &dsml.undecoded,
                    &self.stop_ids,
                    drafts,
                    out,
                    words,
                )
                .map_err(|error| anyhow::anyhow!("{}", error.message)),
            MaskMode::Structured(s) => {
                s.prepare_draft_masks_inplace(tokenizer, svocab, &self.stop_ids, drafts, out, words)
            }
            MaskMode::ToolsOrStructured(t) => t.prepare_draft_masks_inplace(
                vocab,
                tokenizer,
                svocab,
                &self.stop_ids,
                drafts,
                out,
                words,
            ),
        }
    }

    fn prepare_draft_masks_shared(
        &self,
        vocab: &Vocabulary,
        tokenizer: &ember_core::Tokenizer,
        svocab: &StructuredVocab,
        drafts: &[u32],
        out: &mut [u32],
        words: usize,
    ) -> Result<DraftMaskRows> {
        match &self.mode {
            MaskMode::Dsml(dsml) => vocab
                .prepare_draft_masks(
                    &dsml.parser,
                    &dsml.undecoded,
                    &self.stop_ids,
                    drafts,
                    out,
                    words,
                )
                .map_err(|error| anyhow::anyhow!("{}", error.message)),
            MaskMode::Structured(s) => {
                s.prepare_draft_masks_shared(tokenizer, svocab, &self.stop_ids, drafts, out, words)
            }
            MaskMode::ToolsOrStructured(t) => t.prepare_draft_masks_shared(
                vocab,
                tokenizer,
                svocab,
                &self.stop_ids,
                drafts,
                out,
                words,
            ),
        }
    }
    #[allow(clippy::too_many_arguments)]
    fn prepare_draft_masks_with_forced_ext_inplace(
        &mut self,
        vocab: &Vocabulary,
        tokenizer: &ember_core::Tokenizer,
        svocab: &StructuredVocab,
        drafts: &[u32],
        max_ext: usize,
        out: &mut [u32],
        words: usize,
    ) -> Result<(DraftMaskRows, ForcedDraftExtension)> {
        match &mut self.mode {
            MaskMode::Dsml(dsml) => vocab
                .prepare_draft_masks(
                    &dsml.parser,
                    &dsml.undecoded,
                    &self.stop_ids,
                    drafts,
                    out,
                    words,
                )
                .map(|rows| (rows, ForcedDraftExtension::default()))
                .map_err(|error| anyhow::anyhow!("{}", error.message)),
            MaskMode::Structured(s) => s.prepare_draft_masks_with_forced_ext_inplace(
                tokenizer,
                svocab,
                &self.stop_ids,
                drafts,
                max_ext,
                out,
                words,
            ),
            MaskMode::ToolsOrStructured(t) => t.prepare_draft_masks_with_forced_ext_inplace(
                vocab,
                tokenizer,
                svocab,
                &self.stop_ids,
                drafts,
                max_ext,
                out,
                words,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_draft_masks_with_forced_ext_shared(
        &self,
        vocab: &Vocabulary,
        tokenizer: &ember_core::Tokenizer,
        svocab: &StructuredVocab,
        drafts: &[u32],
        max_ext: usize,
        out: &mut [u32],
        words: usize,
    ) -> Result<(DraftMaskRows, ForcedDraftExtension)> {
        match &self.mode {
            MaskMode::Dsml(dsml) => vocab
                .prepare_draft_masks(
                    &dsml.parser,
                    &dsml.undecoded,
                    &self.stop_ids,
                    drafts,
                    out,
                    words,
                )
                .map(|rows| (rows, ForcedDraftExtension::default()))
                .map_err(|error| anyhow::anyhow!("{}", error.message)),
            MaskMode::Structured(s) => s.prepare_draft_masks_with_forced_ext_shared(
                tokenizer,
                svocab,
                &self.stop_ids,
                drafts,
                max_ext,
                out,
                words,
            ),
            MaskMode::ToolsOrStructured(t) => t.prepare_draft_masks_with_forced_ext_shared(
                vocab,
                tokenizer,
                svocab,
                &self.stop_ids,
                drafts,
                max_ext,
                out,
                words,
            ),
        }
    }
}

impl Live {
    /// Borrow this lane's active speculative packed-mask state (either
    /// standalone `response_format` or DSML / combined `tools + response_format`).
    #[inline]
    pub(crate) fn packed_mask(&self) -> Option<&MaskLane> {
        self.packed_mask
            .as_deref()
            .or_else(|| self.native.as_ref().and_then(|n| n.mask.as_deref()))
    }

    /// Mutably borrow this lane's active speculative packed-mask state.
    #[inline]
    pub(crate) fn packed_mask_mut(&mut self) -> Option<&mut MaskLane> {
        if let Some(mask) = self.packed_mask.as_deref_mut() {
            Some(mask)
        } else {
            self.native.as_mut().and_then(|n| n.mask.as_deref_mut())
        }
    }

    /// Disjointly borrow both the active packed mask (mutably) and MTP sidecar.
    #[inline]
    pub(crate) fn packed_mask_and_mtp(
        &mut self,
    ) -> (
        Option<&mut MaskLane>,
        Option<&crate::mtp_serve::ServingLane>,
    ) {
        let mask = if let Some(mask) = self.packed_mask.as_deref_mut() {
            Some(mask)
        } else {
            self.native.as_mut().and_then(|n| n.mask.as_deref_mut())
        };
        (mask, self.mtp.as_ref())
    }

    pub(crate) fn needs_packed_mask(&self) -> bool {
        self.packed_mask().is_some()
    }
}

impl Serving {
    pub(in crate::serve) fn masks_native_request(&self, config: Option<&ParserConfig>) -> bool {
        self.packed_masks.is_some()
            && config.is_some_and(|c| matches!(c.format, NativeToolFormat::Dsml { .. }))
    }

    /// Build the unified speculative [`MaskLane`] at request admission (DSML
    /// tools, pure `response_format`, or combined `tools + response_format`).
    pub(in crate::serve) fn build_admission_mask_lane(
        &self,
        native: Option<&ParserConfig>,
        packed_grammar: Option<ember_core::grammar::GrammarRequest>,
        reasoning_expected: bool,
        token_stops: &[Vec<u32>],
    ) -> Result<Option<Box<MaskLane>>> {
        if self.packed_masks.is_none() {
            return Ok(None);
        }
        match (native, packed_grammar) {
            (Some(config), Some(req)) => MaskLane::new_tools_or_structured(
                config,
                req,
                reasoning_expected,
                &self.tokenizer,
                &self.eos,
                token_stops,
            )
            .map(Some),
            (None, Some(req)) => MaskLane::new_structured(
                req,
                reasoning_expected,
                &self.tokenizer,
                &self.eos,
                token_stops,
            )
            .map(Some),
            (Some(config), None) => Ok(MaskLane::new(
                config,
                reasoning_expected,
                &self.eos,
                token_stops,
            )),
            (None, None) => Ok(None),
        }
    }

    /// Keep the width-one continuation and its draft state for constrained
    /// lanes, even when the planner selects a dense group. Ordinary dense
    /// lanes run their own group without ever reading the packed plane.
    pub(in crate::serve) fn plan_masked_cover(&mut self, live: &[Live]) -> Result<()> {
        if self.packed_masks.is_none() || !live.iter().any(Live::needs_packed_mask) {
            return Ok(());
        }
        let dense_masked = |g: &CohortGroup| {
            g.kind == CohortKind::Dense
                && g.lanes
                    .iter()
                    .any(|&i| live.get(i).is_some_and(Live::needs_packed_mask))
        };
        let needs_cover = if let Some(wide) = &self.wide_round {
            wide.groups.iter().any(dense_masked)
        } else if let Some(legacy) = &self.legacy_round {
            legacy.kind == LegacyKind::Dense
        } else {
            !wave_runs_spec(live)
        };
        if !needs_cover {
            return Ok(());
        }
        let plan = self.deterministic_cohort_plan(live);
        anyhow::ensure!(
            !plan.groups.is_empty() && !plan.groups.iter().any(dense_masked),
            "no signed width-one split continuation covers the DSML request group"
        );
        self.wide_round = Some(Arc::new(plan));
        self.legacy_round = None;
        Ok(())
    }
}

/// Active DSML lane threshold at or above which [`PackedMaskState::publish_batch_with_inner`]
/// and [`PackedMaskState::publish_narrow_batch_with_span`] run selective
/// `classify_draft_masks` dispatch and fan heavy rows across [`MaskWorkerPool`].
const PARALLEL_MASK_MIN_LANES: usize = 4;

/// Minimum genuinely heavy (`NeedsWork`) rows required before waking
/// [`MaskWorkerPool`] instead of executing inline on the caller thread.
const PARALLEL_MASK_POOL_MIN_WORK: usize = 5;

/// Minimum heavy rows per worker so sleeping helpers are never woken for one row.
const PARALLEL_MASK_MIN_ROWS_PER_WORKER: usize = 2;

/// Maximum worker threads used for parallel multi-lane DSML mask generation.
const PARALLEL_MASK_MAX_WORKERS: usize = 4;

enum ResidentRow {
    Unknown,
    AllOnes,
    Words {
        bits: Box<[u32]>,
        /// Exact producer description, when known. Keep the dense bits for
        /// precise upload bounds on transitions to or from any other mask.
        stops_only: Option<(usize, Arc<[u32]>)>,
        /// Guaranteed `bits[tail_ones_from..stride]` are all `u32::MAX`, so
        /// clamped verify rounds skip filling and scanning the neutral tail.
        tail_ones_from: usize,
    },
}

impl ResidentRow {
    /// Pure read-only check: whether this resident shadow already matches an
    /// identical `StopsOnly(n)` window with the same `stop_ids` (0-byte no-op).
    #[inline]
    fn matches_stop_window(&self, n: usize, ids: &Arc<[u32]>) -> bool {
        let Self::Words {
            stops_only: Some((prev, old_ids)),
            ..
        } = self
        else {
            return false;
        };
        *prev == n && (Arc::ptr_eq(old_ids, ids) || old_ids.as_ref() == ids.as_ref())
    }

    /// Pure read-only check: whether [`Self::resize_stop_window`] can patch
    /// this resident shadow in place for `StopsOnly(n)` without rebuilding the
    /// full bitmap or mutating state prior to staging.
    #[inline]
    fn can_resize_stop_window(&self, n: usize, ids: &Arc<[u32]>) -> bool {
        let Self::Words {
            stops_only: Some((prev, old_ids)),
            ..
        } = self
        else {
            return false;
        };
        *prev != n && (Arc::ptr_eq(old_ids, ids) || old_ids.as_ref() == ids.as_ref())
    }

    /// Two stop-only windows with identical stops differ only at those IDs
    /// between their reachable prefix lengths. Patch the device shadow there
    /// and return the same enclosing span as a full word diff. `None` means
    /// the description did not match; an empty span is a known no-op.
    fn resize_stop_window(
        &mut self,
        n: usize,
        ids: &Arc<[u32]>,
        words: usize,
    ) -> Option<std::ops::Range<usize>> {
        let Self::Words {
            bits,
            stops_only: Some((prev, old_ids)),
            tail_ones_from,
        } = self
        else {
            return None;
        };
        if !Arc::ptr_eq(old_ids, ids) && old_ids.as_ref() != ids.as_ref() {
            return None;
        }
        if *prev == n {
            return Some(0..0);
        }
        let first = n.min(*prev);
        let last = n.max(*prev);
        let mut start = words;
        let mut end = 0;
        for &id in ids.iter() {
            let word = id as usize / 32;
            if word >= words {
                continue;
            }
            let bit = 1 << (id % 32);
            start = start.min(word);
            end = end.max(word + 1);
            for pos in first..last {
                let dst = &mut bits[pos * words + word];
                if n > *prev {
                    *dst &= !bit;
                } else {
                    *dst |= bit;
                }
            }
        }
        *prev = n;
        *tail_ones_from = n * words;
        Some(if end == 0 {
            0..0
        } else {
            first * words + start..(last - 1) * words + end
        })
    }
}

/// Lazily allocated write-combined pinned mirror of the packed mask plane
/// (`batch * stride * 4` bytes) so each midpoint row uploads asynchronously on
/// the serving stream without synchronous legacy-stream-0 pageable copies.
struct PinnedMaskStaging {
    plane_bytes: usize,
    buf: Option<ember_cuda::Pinned>,
    failed: bool,
    last_upload: Option<(std::rc::Rc<ember_cuda::Cuda>, u64)>,
    batch_copies: Vec<(u64, usize, usize)>,
    #[cfg(test)]
    leak_witness: Option<std::rc::Rc<()>>,
}

impl Drop for PinnedMaskStaging {
    fn drop(&mut self) {
        if let Some((cuda, stream)) = self.last_upload.take() {
            if cuda.stream_sync(stream).is_err() {
                self.detach_mirror();
            }
        }
    }
}

impl PinnedMaskStaging {
    fn new(plane_bytes: usize) -> Self {
        Self {
            plane_bytes,
            buf: None,
            failed: false,
            last_upload: None,
            batch_copies: Vec::new(),
            #[cfg(test)]
            leak_witness: None,
        }
    }

    /// Opportunistically pin the mask staging mirror at boot so round 0 avoids
    /// a mid-Phase-1 `cuMemHostAlloc` global CUDA sync stall. Non-poisoning:
    /// leaves `self.failed = false` on error (e.g. CPU tests without a CUDA
    /// context).
    fn try_preallocate(&mut self) {
        if self.buf.is_none() && !self.failed {
            if let Ok(pinned) = ember_cuda::Pinned::new_writecombined(self.plane_bytes)
                .or_else(|_| ember_cuda::Pinned::new(self.plane_bytes))
            {
                self.buf = Some(pinned);
            }
        }
    }

    fn ensure_pinned(&mut self) -> Option<&mut ember_cuda::Pinned> {
        if self.buf.is_none() && !self.failed {
            match ember_cuda::Pinned::new_writecombined(self.plane_bytes)
                .or_else(|_| ember_cuda::Pinned::new(self.plane_bytes))
            {
                Ok(pinned) => self.buf = Some(pinned),
                Err(_) => self.failed = true,
            }
        }
        self.buf.as_mut()
    }

    fn upload(
        &mut self,
        cuda: &std::rc::Rc<ember_cuda::Cuda>,
        stream: u64,
        plane_byte_offset: usize,
        va: u64,
        words: &[u32],
    ) -> Result<()> {
        let bytes = words_as_bytes(words);
        let mut writes = staging_copy::Writes::default();
        // SAFETY: this scope owns the only write and finishes it before
        // borrowing the mirror for DMA. On unwinding, writes drops first.
        if !unsafe { self.stage_span(stream, plane_byte_offset, bytes, &mut writes)? } {
            return cuda.copy_htod(va, bytes);
        }
        writes.finish();
        self.last_upload = Some((std::rc::Rc::clone(cuda), stream));
        let pinned = self
            .buf
            .as_ref()
            .expect("staged span requires pinned buffer");
        let result = cuda.copy_htod_async(
            stream,
            va,
            &pinned.as_slice()[plane_byte_offset..plane_byte_offset + bytes.len()],
        );
        self.finish_submit(result)
    }

    fn detach_mirror(&mut self) {
        // A failed stream fence is not proof of completion. Never reuse or
        // release a source that a partially submitted upload may still read.
        if let Some(buf) = self.buf.take() {
            std::mem::forget(buf);
        }
        self.failed = true;
    }

    fn finish_submit(&mut self, result: Result<()>) -> Result<()> {
        if result.is_err() {
            // A later run can fail after earlier rows were enqueued, even
            // on the first batch. Do not retry the copy or hide its error.
            let (cuda, stream) = self.last_upload.take().expect("tracked before submit");
            if cuda.stream_sync(stream).is_err() {
                self.detach_mirror();
            }
        }
        result
    }

    fn begin_batch(&mut self) {
        self.batch_copies.clear();
    }

    /// Compact proposal rows arrive in physical order. If successive changed
    /// spans touch in both planes, submit them as one DMA without copying any
    /// untouched bytes from the pinned mirror.
    fn queue_copy(&mut self, va: u64, offset: usize, len: usize) {
        super::wave_upload::push_coalesced_copy(&mut self.batch_copies, va, offset, len);
    }

    /// # Safety
    /// Retain exclusive ownership of the mirror until `writes` finishes or
    /// drops. Stage only disjoint spans between fences.
    unsafe fn stage_span(
        &mut self,
        stream: u64,
        offset: usize,
        bytes: &[u8],
        writes: &mut staging_copy::Writes,
    ) -> Result<bool> {
        if stream == 0 {
            return Ok(false);
        }
        let Some(pinned) = self.ensure_pinned() else {
            return Ok(false);
        };
        let wc = pinned.is_writecombined();
        // SAFETY: the caller holds the mirror through the guard's fence and
        // guarantees that no pending write overlaps this span.
        unsafe { writes.copy(pinned.as_mut_slice(), offset, bytes, wc)? };
        Ok(true)
    }

    fn flush_batch(&mut self, cuda: &std::rc::Rc<ember_cuda::Cuda>, stream: u64) -> Result<()> {
        if self.batch_copies.is_empty() {
            return Ok(());
        }
        let pinned = self
            .buf
            .as_ref()
            .expect("staged batch copies require pinned buffer");
        self.last_upload = Some((std::rc::Rc::clone(cuda), stream));
        let result = match self.batch_copies.as_slice() {
            &[(va, offset, len)] => {
                cuda.copy_htod_async(stream, va, &pinned.as_slice()[offset..offset + len])
            }
            _ => {
                if !self.batch_copies.windows(2).all(|w| {
                    w[0].0
                        .checked_add(w[0].2 as u64)
                        .is_some_and(|end| end <= w[1].0)
                }) {
                    self.batch_copies.sort_unstable_by_key(|&(va, _, _)| va);
                }
                cuda.copy_htod_batch_async(stream, pinned.as_slice(), &self.batch_copies)
            }
        };
        self.batch_copies.clear();
        self.finish_submit(result)
    }
}

trait MaskBatchSink {
    fn stage_row(&mut self, plane_byte_offset: usize, va: u64, words: &[u32]) -> Result<()>;
    fn flush(&mut self) -> Result<()>;
}

struct PinnedBatchSink<'a> {
    writes: staging_copy::Writes,
    staging: &'a mut PinnedMaskStaging,
    cuda: &'a std::rc::Rc<ember_cuda::Cuda>,
    stream: u64,
}

impl MaskBatchSink for PinnedBatchSink<'_> {
    fn stage_row(&mut self, plane_byte_offset: usize, va: u64, words: &[u32]) -> Result<()> {
        let bytes = words_as_bytes(words);
        // SAFETY: the batch publisher rejects duplicate physical rows. The
        // sink borrows staging exclusively and owns writes until flush or
        // scope exit, including exits caused by a later row error.
        if unsafe {
            self.staging
                .stage_span(self.stream, plane_byte_offset, bytes, &mut self.writes)?
        } {
            self.staging.queue_copy(va, plane_byte_offset, bytes.len());
            Ok(())
        } else {
            self.cuda.copy_htod(va, bytes)
        }
    }

    fn flush(&mut self) -> Result<()> {
        self.writes.finish();
        self.staging.flush_batch(self.cuda, self.stream)
    }
}

#[inline]
fn words_as_bytes(words: &[u32]) -> &[u8] {
    #[cfg(not(target_endian = "little"))]
    compile_error!("packed mask upload requires a little-endian host");
    // SAFETY: `u32` has no padding bits and `words` is a valid slice for the
    // returned borrow's lifetime; every caller either copies the bytes into
    // pinned staging or passes them to synchronous `copy_htod`.
    unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), std::mem::size_of_val(words)) }
}

struct PackedMaskState {
    layout: Layout,
    vocabulary: Arc<Vocabulary>,
    structured_vocab: Arc<StructuredVocab>,
    tokenizer: Arc<ember_core::Tokenizer>,
    scratch: Box<[u32]>,
    /// Words at and beyond this index in `scratch` are already all ones.
    /// Travels with the buffer when a resident row is recycled as scratch.
    scratch_tail_ones_from: usize,
    /// Pre-filled `u32::MAX` row (`stride` words) used to clear unknown or
    /// previously constrained rows without refilling `scratch`.
    all_ones: Box<[u32]>,
    /// Rank-local shadow of each physical row on device (`Unknown`, `AllOnes`,
    /// or `Words`). Unconstrained prose/reasoning tokens skip filling, diffing,
    /// and uploading whenever the row is already `AllOnes`.
    resident: Vec<ResidentRow>,
    /// World-invariant flag: `true` only after an unmasked/retired lane has
    /// cleared this physical row to `AllOnes`, never set from speculative draft
    /// tokens so C=1 pipelining eligibility stays identical across all ranks.
    neutral: Vec<bool>,
    drafts: Vec<u32>,
    /// Reusable raw `i32` buffer for batched contiguous `packed_drafts` reads
    /// across multi-lane waves, collapsing per-lane mapped-host settles into
    /// one read while avoiding false conversion failures on inactive gap rows.
    drafts_batch: Vec<i32>,
    /// Reusable duplicate-row guard and rollback ledger for multi-lane
    /// [`PackedMasks::publish_batch`] waves.
    seen_rows: Vec<bool>,
    submitted_rows: Vec<usize>,
    parallel_active: Vec<(usize, usize, usize, usize)>,
    parallel_resizes: Vec<(usize, usize, usize)>,
    /// Sample this rank's CPU budget at its first wide midpoint, on the
    /// serving thread. Re-reading affinity and cgroup limits each round can
    /// cost more than preparing the masks for a neutral wave.
    mask_worker_limit: Option<usize>,
    /// Lazily spawned persistent helper pool for parallel multi-lane DSML mask
    /// generation (zero per-round `pthread_create`/`join` overhead; parks at
    /// 0% CPU when idle).
    mask_pool: Option<MaskWorkerPool>,
    /// True when boot-time binary attestation proved every wide `speculative{B}x1`
    /// graph enforces `sampling_grammar_mask` gated by the shared
    /// `state.grammar_enabled` vector and every wide `packed-proposal` graph
    /// re-stages `sampling_grammar_mask`.
    width_one_attested: bool,
    /// Per-physical-slot generation whose `init*`/`restore*` admission rung
    /// armed `state.grammar_enabled[slot] = 1` for DSML width-1 overlap. Any
    /// slot re-admitted or re-restored at a newer generation (e.g. dual-mode
    /// widen or slot move) automatically fails closed until armed again.
    width_one_armed_generations: crate::serve::SlotMap<i64>,
    /// Optional `llguidance` grammar engine attached when every active
    /// proposal graph binds `sampling_grammar_mask`, enabling speculative
    /// `response_format` (`json_object` / `json_schema`) and combined
    /// `tools + response_format` on this packed-mask plane.
    grammar_engine: Option<ember_core::grammar::GrammarEngine>,
}

pub(crate) struct PackedMasks {
    state: PackedMaskState,
    staging: PinnedMaskStaging,
    width_one_scratch: width_one_direct::WidthOneMaskScratch,
}

impl PackedMasks {
    /// Leak the pinned mask staging buffer and disarm the `cuStreamSynchronize`
    /// in `PinnedMaskStaging::drop` on stop/world-abort teardown, while letting
    /// `PackedMaskState` join its CPU worker pool cleanly.
    pub(in crate::serve) fn forget_cuda_for_stop(&mut self) {
        if let Some(last) = self.staging.last_upload.take() {
            std::mem::forget(last);
        }
        if let Some(buf) = self.staging.buf.take() {
            std::mem::forget(buf);
        }
        #[cfg(test)]
        if let Some(witness) = self.staging.leak_witness.take() {
            std::mem::forget(witness);
        }
    }

    #[cfg(test)]
    pub(in crate::serve) fn set_leak_witness_for_test(&mut self, witness: std::rc::Rc<()>) {
        self.staging.leak_witness = Some(witness);
    }

    /// Package capability, not a request flag. Never run an attested package
    /// with a fused verifier that cannot consume the conditional target rows.
    #[cfg(test)]
    pub(in crate::serve) fn for_boot(
        layout: Option<Layout>,
        split_enabled: bool,
        tokenizer: &Arc<ember_core::Tokenizer>,
    ) -> Result<Option<Self>> {
        Self::for_boot_with_width_one(layout, false, split_enabled, tokenizer)
    }

    pub(in crate::serve) fn for_boot_with_width_one(
        layout: Option<Layout>,
        width_one_attested: bool,
        split_enabled: bool,
        tokenizer: &Arc<ember_core::Tokenizer>,
    ) -> Result<Option<Self>> {
        let Some(layout) = layout else {
            return Ok(None);
        };
        if !split_enabled {
            return Err(crate::serve::config_refusal_message(
                "packed target masks require split speculative execution",
            ));
        }
        let mut masks = Self::new(layout, Arc::clone(tokenizer))?;
        masks.state.width_one_attested = width_one_attested;
        masks.staging.try_preallocate();
        Ok(Some(masks))
    }

    pub(crate) fn new(layout: Layout, tokenizer: Arc<ember_core::Tokenizer>) -> Result<Self> {
        anyhow::ensure!(
            layout.batch != 0
                && layout
                    .depth
                    .checked_add(1)
                    .is_some_and(|min_width| layout.width >= min_width)
                && layout.words >= tokenizer.id_bound().div_ceil(32),
            "invalid packed mask geometry"
        );
        let stride = layout
            .width
            .checked_mul(layout.words)
            .context("packed mask row size overflow")?;
        let plane_bytes = stride
            .checked_mul(layout.batch)
            .and_then(|n| n.checked_mul(4))
            .context("packed mask plane size overflow")?;
        Ok(Self {
            state: PackedMaskState {
                vocabulary: cached_vocabulary(&tokenizer),
                structured_vocab: cached_structured_vocab(&tokenizer),
                tokenizer,
                scratch: vec![u32::MAX; stride].into_boxed_slice(),
                scratch_tail_ones_from: 0,
                all_ones: vec![u32::MAX; stride].into_boxed_slice(),
                resident: (0..layout.batch).map(|_| ResidentRow::Unknown).collect(),
                neutral: vec![false; layout.batch],
                drafts: Vec::with_capacity(layout.depth),
                drafts_batch: Vec::with_capacity(layout.batch.saturating_mul(layout.depth)),
                seen_rows: vec![false; layout.batch],
                submitted_rows: Vec::with_capacity(layout.batch),
                parallel_active: Vec::with_capacity(layout.batch),
                parallel_resizes: Vec::with_capacity(layout.batch),
                mask_worker_limit: None,
                mask_pool: None,
                width_one_attested: false,
                width_one_armed_generations: crate::serve::SlotMap::default(),
                grammar_engine: None,
                layout,
            },
            staging: PinnedMaskStaging::new(plane_bytes),
            width_one_scratch: width_one_direct::WidthOneMaskScratch::default(),
        })
    }

    pub(crate) fn width_one_attested(&self) -> bool {
        self.state.width_one_attested
    }

    /// Attach an initialized `llguidance` grammar engine for speculative
    /// structured outputs (`response_format`) on this attested packed-mask
    /// plane. Requires matching mask width.
    pub(crate) fn attach_grammar_engine(&mut self, engine: ember_core::grammar::GrammarEngine) {
        if engine.mask_words() == self.state.layout.words {
            self.state.grammar_engine = Some(engine);
        }
    }

    /// The attached `llguidance` grammar engine for speculative structured
    /// outputs, when proposals were attested to bind `sampling_grammar_mask`.
    #[inline]
    pub(crate) fn grammar_engine(&self) -> Option<&ember_core::grammar::GrammarEngine> {
        self.state.grammar_engine.as_ref()
    }

    pub(crate) fn is_width_one_armed(&self, slot: i64, generation: i64) -> bool {
        self.state.width_one_attested
            && self.state.width_one_armed_generations.get(&slot).copied() == Some(generation)
    }

    /// Return an `AllOnes` admission grammar mask for dual-mode rank-local
    /// owner `init*`/`restore*` ops so carried-over `NarrowJoin` /
    /// `CommitMirror` lanes arrive with `state.grammar_enabled[slot] = 1` and
    /// `state.sampling_grammar_mask[slot] = AllOnes`, ready for width-1 DSML
    /// hetero overlap immediately upon `Narrow -> Wide` widen.
    ///
    /// Un-prefilled lanes whose prompt opened a DSML frame (`needs_prefill_overlay`)
    /// stay in Wide mode (`mask_requires_wide`) so their admission sampler gets
    /// the forced-opener overlay via `stage_prefill`; they return `None` here.
    pub(in crate::serve) fn dual_mode_width_one_admission_mask(
        &self,
        lane: &Live,
    ) -> Option<Vec<u32>> {
        if !self.state.width_one_attested || !lane.needs_packed_mask() {
            return None;
        }
        let mask_lane = lane.packed_mask()?;
        if lane.mtp.is_none() && mask_lane.needs_prefill_overlay() {
            return None;
        }
        Some(self.state.all_ones[..self.state.layout.words].to_vec())
    }

    /// Build the packed first-token (`sampling_grammar_mask`) row for a lane
    /// whose `needs_prefill_overlay()` is true (used by packed-prefill and
    /// Narrow prefill/admission).
    pub(in crate::serve) fn build_prefill_mask_row(&self, lane: &MaskLane) -> Vec<u32> {
        let mut row = vec![u32::MAX; self.state.layout.words];
        lane.write_prefill_mask(
            &self.state.vocabulary,
            &self.state.structured_vocab,
            &mut row,
        );
        row
    }

    /// Declared packed-mask row width in `u32` words.
    #[inline]
    pub(in crate::serve) fn mask_words(&self) -> usize {
        self.state.layout.words
    }

    /// Record that `(slot, generation)` completed a rank-local `init*`/`restore*`
    /// with `state.grammar_enabled[slot] = 1` armed for width-1 DSML overlap.
    pub(in crate::serve) fn note_width_one_armed(&mut self, slot: i64, generation: i64) {
        if self.state.width_one_attested {
            self.state
                .width_one_armed_generations
                .insert(slot, generation);
        }
    }

    /// True when width-1 DSML overlap is attested and every speculative-ready
    /// masked lane in `lives` had `state.grammar_enabled[slot] = 1` armed at
    /// its current `(slot, generation)` epoch.
    pub(crate) fn width_one_ready_for(&self, lives: &[Live]) -> bool {
        if !self.state.width_one_attested {
            return false;
        }
        lives.iter().all(|lane| {
            if lane.done
                || lane.host_return_pending()
                || lane.prefill.is_some()
                || lane.mtp_prefill.is_some()
                || !lane.needs_packed_mask()
            {
                return true;
            }
            lane.mtp
                .as_ref()
                .is_some_and(|sidecar| self.is_width_one_armed(lane.slot, sidecar.lane.generation))
        })
    }

    /// Take the reusable width-1 DSML mask scratch out of `self` so the caller
    /// can fill it and pass borrowed `&[(slot, &[u32])]` slices into direct
    /// wave staging without holding a mutable borrow on `self.packed_masks`.
    #[inline]
    pub(in crate::serve) fn take_width_one_scratch(
        &mut self,
    ) -> width_one_direct::WidthOneMaskScratch {
        std::mem::take(&mut self.width_one_scratch)
    }

    /// Return a previously taken width-1 DSML mask scratch to retain its heap
    /// capacity across rounds.
    #[inline]
    pub(in crate::serve) fn put_width_one_scratch(
        &mut self,
        scratch: width_one_direct::WidthOneMaskScratch,
    ) {
        self.width_one_scratch = scratch;
    }

    /// Populate `out` with any constrained per-slot `sampling_grammar_mask`
    /// rows required for a width-1 (`speculative{B}x1`) round covering
    /// `submitted` lanes, with zero per-round `16 KiB` `Vec<u8>` allocations.
    pub(in crate::serve) fn fill_width_one_masks(
        &mut self,
        submitted: &[usize],
        lanes: &[crate::mtp_serve::ServingLane],
        group: &mut [Live],
        out: &mut width_one_direct::WidthOneMaskScratch,
    ) -> Result<()> {
        width_one_direct::fill_width_one_masks(&mut self.state, submitted, lanes, group, out)
    }

    /// Compute any constrained per-slot `sampling_grammar_mask` writes required
    /// for a width-1 (`speculative{B}x1`) round covering `submitted` lanes.
    #[cfg(test)]
    pub(in crate::serve) fn build_width_one_mask_writes(
        &mut self,
        submitted: &[usize],
        lanes: &[crate::mtp_serve::ServingLane],
        group: &mut [Live],
    ) -> Result<Vec<(usize, ember_core::FrameWrite)>> {
        let mut scratch = self.take_width_one_scratch();
        let res = self.fill_width_one_masks(submitted, lanes, group, &mut scratch);
        let writes = res.map(|()| scratch.to_frame_writes());
        self.put_width_one_scratch(scratch);
        writes
    }

    /// Pre-warm pinned mask staging on a live CUDA stream without rescanning
    /// lanes that were already caught up.
    pub(crate) fn warm_staging(&mut self, stream: u64) {
        if stream != 0 {
            let _ = self.staging.ensure_pinned();
        }
    }

    /// Advance one lane's incremental DSML parser over newly committed tokens
    /// without touching pinned CUDA staging or allocating batch buffers.
    pub(crate) fn catch_up_lane(
        &self,
        identity: (i64, i64),
        text: &[u32],
        lane: &mut MaskLane,
    ) -> Result<()> {
        lane.catch_up(
            &self.state.vocabulary,
            &self.state.tokenizer,
            identity,
            text,
        )
    }

    /// Pre-warm pinned mask staging and advance one lane's incremental DSML
    /// parser while Phase 1 `packed-proposal` executes on the GPU. Pure host
    /// work (zero device reads and zero stream submissions); calling `publish`
    /// after Phase 1 sync sees `lane.committed == text.len()` and skips
    /// redundant catch-up in O(1).
    pub(crate) fn prepare_shadow_one(
        &mut self,
        stream: u64,
        identity: (i64, i64),
        text: &[u32],
        lane: Option<&mut MaskLane>,
    ) -> Result<()> {
        self.warm_staging(stream);
        if let Some(lane) = lane {
            self.catch_up_lane(identity, text, lane)?;
        }
        Ok(())
    }

    /// Pre-warm pinned mask staging and advance every submitted lane's
    /// incremental DSML parser inside Phase 1's GPU compute shadow. Pure host
    /// work; any error is returned to the caller to defer past Phase 1 sync
    /// and TP4 split-verify agreement.
    #[cfg(test)]
    pub(crate) fn prepare_shadow_batch<'a>(
        &mut self,
        stream: u64,
        items: impl IntoIterator<Item = ((i64, i64), &'a [u32], Option<&'a mut MaskLane>)>,
    ) -> Result<()> {
        self.warm_staging(stream);
        for (identity, text, lane) in items {
            if let Some(lane) = lane {
                self.catch_up_lane(identity, text, lane)?;
            }
        }
        Ok(())
    }

    /// Whether physical `row` has already been cleared to all-ones by a
    /// world-agreed unmasked/retired round (safe for C=1 pipelining across
    /// all ranks without risking a rank-local `PipelineSplit`).
    pub(crate) fn is_row_neutral(&self, row: usize) -> bool {
        self.state.neutral.get(row).copied().unwrap_or(false)
    }

    /// Make every row in `0..rows` the unconstrained all-ones row on device.
    ///
    /// A rank that joins a split verify round without a live lane publishes no
    /// target-mask row. The plane the captured verifier reads would then hold
    /// its boot contents (all-zero words), which allow no token. The CPU
    /// reference classifies such a row as `MaskError::Empty` rather than a mask
    /// to sample through, and every host publication path writes the
    /// unconstrained row for an inactive lane instead. The padded rows are not
    /// sampled here, so the all-ones row is their correct defined state.
    ///
    /// Only `resident` becomes `AllOnes`: `neutral` stays `false`, because the
    /// C=1 pipeline gate requires a world-agreed clear and this clear is
    /// rank-local. A later live publication on the row sets it the usual way
    /// and needs no device upload.
    pub(in crate::serve) fn neutralize_rows(
        &mut self,
        s: &crate::Session,
        stream: u64,
        rows: usize,
    ) -> Result<()> {
        let staging = &mut self.staging;
        let cuda = &s.cuda;
        self.state
            .neutralize_rows_with(rows, |plane_byte_offset, va, words| {
                staging.upload(cuda, stream, plane_byte_offset, va, words)
            })
    }

    /// A forced prompt can open the frame before the admission sampler. Set its
    /// active-row gate and mask, and replace the slot row on each sampling rung.
    /// When width-1 DSML overlap is attested, also arm `admission_grammar_enabled = 1`
    /// with an all-ones admission row on `init*`/`restore*` so subsequent
    /// `speculative{B}x1` hetero rounds can enforce `sampling_grammar_mask[slot]`.
    pub(crate) fn stage_prefill(
        &mut self,
        state: &mut MtpPrefillState,
        lane: &MaskLane,
        contracts: &PackageContracts,
    ) -> Result<bool> {
        let k = state.next;
        let graph = &state.reports[k].graph;
        let rung = contracts
            .model
            .graphs
            .iter()
            .find(|rung| &rung.name == graph)
            .context("packed DSML prefill rung has no signed graph contract")?;
        let admission = matches!(
            rung.kind,
            crate::contract_stage::kind::INIT | crate::contract_stage::kind::RESTORE
        );
        let sampling = is_sampling_launch(contracts, graph);
        let needs_overlay = lane.needs_prefill_overlay();
        let arm_width_one = admission && self.state.width_one_attested;
        if (!admission && !sampling) || (!needs_overlay && !arm_width_one) {
            return Ok(false);
        }
        let words = self.state.layout.words;
        let slot = usize::try_from(state.slot)?;
        if needs_overlay {
            self.state.scratch_tail_ones_from = self.state.scratch_tail_ones_from.max(words);
            let row = &mut self.state.scratch[..words];
            lane.write_prefill_mask(&self.state.vocabulary, &self.state.structured_vocab, row);
            if !state
                .local_launches
                .overlay_prefill_row(k, slot, row, admission, sampling, false)
            {
                overlay_prefill_row(&mut state.frame.writes, k, slot, row, admission, sampling);
            }
        } else if !state.local_launches.overlay_prefill_row(
            k,
            slot,
            &self.state.all_ones[..words],
            true,
            false,
            true,
        ) {
            overlay_prefill_row(
                &mut state.frame.writes,
                k,
                slot,
                &self.state.all_ones[..words],
                true,
                false,
            );
        }
        if arm_width_one {
            self.state
                .width_one_armed_generations
                .insert(state.slot, state.resume.generation);
        }
        Ok(true)
    }

    /// Share only the incremental mask parser, never the output history or SSE
    /// parser. Each VP rank applies its completed proposal to this same prefix.
    pub(in crate::serve) fn narrow_snapshot(
        &self,
        slot: i64,
        generation: i64,
        text: &[u32],
        lane: &mut MaskLane,
    ) -> Result<Option<Arc<MaskLane>>> {
        lane.catch_up(
            &self.state.vocabulary,
            &self.state.tokenizer,
            (slot, generation),
            text,
        )?;
        lane.flush_speculative()?;
        Ok((!lane.retired).then(|| Arc::new(lane.clone())))
    }

    pub(in crate::serve) fn publish_narrow(
        &mut self,
        s: &crate::Session,
        stream: u64,
        cohort: &[NarrowCohortSlot],
        batch: usize,
        max_width: usize,
    ) -> Result<()> {
        if batch <= 1 {
            return self.state.publish_narrow_with(
                cohort,
                batch,
                max_width,
                |src, count, drafts| read_packed_drafts(s, src, count, drafts),
                |offset, va, words| self.staging.upload(&s.cuda, stream, offset, va, words),
            );
        }
        if cohort.is_empty()
            && batch <= self.state.layout.batch
            && self.state.neutral[..batch].iter().all(|&n| n)
        {
            return Ok(());
        }
        self.staging.begin_batch();
        let mut sink = PinnedBatchSink {
            writes: staging_copy::Writes::default(),
            staging: &mut self.staging,
            cuda: &s.cuda,
            stream,
        };
        self.state.publish_narrow_batch_with_span(
            cohort,
            batch,
            max_width,
            |src, count, drafts| read_packed_drafts(s, src, count, drafts),
            |src, count, raw| read_packed_drafts_span_i32(s, src, count, raw),
            &mut sink,
        )
    }

    /// Called only after a successful wait on this rank's proposal. `row` is
    /// the submitted request row, not the persistent slot used for commits.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn publish(
        &mut self,
        s: &crate::Session,
        stream: u64,
        row: usize,
        limit: usize,
        identity: (i64, i64),
        text: &[u32],
        lane: Option<&mut MaskLane>,
    ) -> Result<()> {
        let staging = &mut self.staging;
        self.state.publish_with(
            row,
            limit,
            identity,
            text,
            lane,
            |src, count, drafts| read_packed_drafts(s, src, count, drafts),
            |plane_byte_offset, va, words| {
                staging.upload(&s.cuda, stream, plane_byte_offset, va, words)
            },
        )
    }

    /// Like [`Self::publish`], also extracting up to `max_ext` deterministic
    /// grammar-forced speculative draft tokens beyond `limit - 1` Phase-1
    /// drafts and staging exact `llguidance` target mask rows for all
    /// `limit + ext.tokens.len()` positions (`<= layout.width`).
    #[allow(dead_code)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn publish_with_forced_extension(
        &mut self,
        s: &crate::Session,
        stream: u64,
        row: usize,
        limit: usize,
        max_ext: usize,
        identity: (i64, i64),
        text: &[u32],
        lane: Option<&mut MaskLane>,
    ) -> Result<ForcedDraftExtension> {
        let staging = &mut self.staging;
        self.state.publish_with_max_ext(
            row,
            limit,
            max_ext,
            identity,
            text,
            lane,
            |src, count, drafts| read_packed_drafts(s, src, count, drafts),
            |plane_byte_offset, va, words| {
                staging.upload(&s.cuda, stream, plane_byte_offset, va, words)
            },
        )
    }

    /// Publish all submitted request rows for a multi-lane split wave: copies
    /// every changed span into the pinned mirror, fences once, and submits
    /// contiguous runs without transferring the gaps between them.
    pub(crate) fn publish_batch(
        &mut self,
        s: &crate::Session,
        stream: u64,
        rows: &mut [PublishRow<'_>],
    ) -> Result<()> {
        let _ = self.publish_batch_reporting_upload(s, stream, rows)?;
        Ok(())
    }

    /// Like [`Self::publish_batch`], returning `Ok(true)` iff at least one
    /// changed row uploaded bytes onto `stream`.
    pub(in crate::serve) fn publish_batch_reporting_upload(
        &mut self,
        s: &crate::Session,
        stream: u64,
        rows: &mut [PublishRow<'_>],
    ) -> Result<bool> {
        self.publish_batch_with_forced_extensions(s, stream, rows, &[], &mut [])
    }

    /// Like [`Self::publish_batch_reporting_upload`], also extracting up to
    /// `max_ext_by_row[entry.row]` deterministic grammar-forced draft tokens
    /// per active structured row (indexed by compact submission row `entry.row`)
    /// into `out_forced[entry.row]` while staging exact target mask rows for
    /// all `limit + forced.len()` positions across both serial and
    /// `MaskWorkerPool` parallel paths.
    pub(in crate::serve) fn publish_batch_with_forced_extensions(
        &mut self,
        s: &crate::Session,
        stream: u64,
        rows: &mut [PublishRow<'_>],
        max_ext_by_row: &[usize],
        out_forced: &mut [ForcedDraftExtension],
    ) -> Result<bool> {
        let has_max_ext = !max_ext_by_row.is_empty();
        match rows {
            [] => Ok(false),
            [only] => {
                let staging = &mut self.staging;
                let mut uploaded = false;
                let max_ext = max_ext_by_row.get(only.row).copied().unwrap_or(0);
                let ext = self.state.publish_with_max_ext(
                    only.row,
                    only.limit,
                    max_ext,
                    only.identity,
                    only.text,
                    only.lane.as_deref_mut(),
                    |src, count, drafts| read_packed_drafts(s, src, count, drafts),
                    |plane_byte_offset, va, words| {
                        uploaded = true;
                        staging.upload(&s.cuda, stream, plane_byte_offset, va, words)
                    },
                )?;
                if let Some(dst) = out_forced.get_mut(only.row) {
                    *dst = ext;
                }
                Ok(uploaded)
            }
            many => {
                self.staging.begin_batch();
                let mut sink = PinnedBatchSink {
                    writes: staging_copy::Writes::default(),
                    staging: &mut self.staging,
                    cuda: &s.cuda,
                    stream,
                };
                self.state.publish_batch_with_span_and_forced_ext(
                    many,
                    has_max_ext.then_some(max_ext_by_row),
                    if out_forced.is_empty() {
                        None
                    } else {
                        Some(out_forced)
                    },
                    |src, count, drafts| read_packed_drafts(s, src, count, drafts),
                    |src, count, raw| read_packed_drafts_span_i32(s, src, count, raw),
                    &mut sink,
                )?;
                Ok(!self.state.submitted_rows.is_empty())
            }
        }
    }

    /// Fail-closed rollback after a pre-sync shadow mask publication whose
    /// Phase-1 stream wait failed: the device rows may not hold the bytes the
    /// host resident shadow records, and the mirrored upload is unproven.
    pub(in crate::serve) fn abort_shadow_publish(&mut self) {
        for row in &mut self.state.resident {
            *row = ResidentRow::Unknown;
        }
        self.state.neutral.fill(false);
        self.staging.batch_copies.clear();
        if self.staging.last_upload.take().is_some() {
            self.staging.detach_mirror();
        }
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn publish_with(
        &mut self,
        row: usize,
        limit: usize,
        identity: (i64, i64),
        text: &[u32],
        lane: Option<&mut MaskLane>,
        read: impl FnOnce(u64, usize, &mut Vec<u32>) -> Result<()>,
        mut upload: impl FnMut(u64, &[u32]) -> Result<()>,
    ) -> Result<()> {
        self.state
            .publish_with(row, limit, identity, text, lane, read, |_, va, words| {
                upload(va, words)
            })
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn publish_with_forced_ext_for_test(
        &mut self,
        row: usize,
        limit: usize,
        max_ext: usize,
        identity: (i64, i64),
        text: &[u32],
        lane: Option<&mut MaskLane>,
        read: impl FnOnce(u64, usize, &mut Vec<u32>) -> Result<()>,
        mut upload: impl FnMut(u64, &[u32]) -> Result<()>,
    ) -> Result<ForcedDraftExtension> {
        self.state.publish_with_max_ext(
            row,
            limit,
            max_ext,
            identity,
            text,
            lane,
            read,
            |_, va, words| upload(va, words),
        )
    }

    #[cfg(test)]
    fn publish_batch_with(
        &mut self,
        rows: &mut [PublishRow<'_>],
        read: impl FnMut(u64, usize, &mut Vec<u32>) -> Result<()>,
        stage_row: impl FnMut(usize, u64, &[u32]) -> Result<()>,
        flush: impl FnMut() -> Result<()>,
    ) -> Result<()> {
        self.publish_batch_with_forced_ext_for_test(rows, &[], &mut [], read, stage_row, flush)
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn publish_batch_with_forced_ext_for_test(
        &mut self,
        rows: &mut [PublishRow<'_>],
        max_ext_by_row: &[usize],
        out_forced: &mut [ForcedDraftExtension],
        mut read: impl FnMut(u64, usize, &mut Vec<u32>) -> Result<()>,
        stage_row: impl FnMut(usize, u64, &[u32]) -> Result<()>,
        flush: impl FnMut() -> Result<()>,
    ) -> Result<()> {
        struct FnSink<S, F> {
            stage: S,
            flush: F,
        }
        impl<S, F> MaskBatchSink for FnSink<S, F>
        where
            S: FnMut(usize, u64, &[u32]) -> Result<()>,
            F: FnMut() -> Result<()>,
        {
            fn stage_row(&mut self, offset: usize, va: u64, words: &[u32]) -> Result<()> {
                (self.stage)(offset, va, words)
            }

            fn flush(&mut self) -> Result<()> {
                (self.flush)()
            }
        }
        let mut sink = FnSink {
            stage: stage_row,
            flush,
        };
        self.state.publish_batch_with_inner(
            rows,
            (!max_ext_by_row.is_empty()).then_some(max_ext_by_row),
            if out_forced.is_empty() {
                None
            } else {
                Some(out_forced)
            },
            &mut read,
            None,
            &mut sink,
        )
    }
}

fn read_packed_drafts(
    s: &crate::Session,
    src: u64,
    count: usize,
    drafts: &mut Vec<u32>,
) -> Result<()> {
    let bytes = count * 4;
    anyhow::ensure!(
        s.staging.covers_packed_drafts(src, bytes as u64),
        "packed draft row is not in mapped host memory"
    );
    // SAFETY: this rank's staging index checked the full plane against its mapped
    // allocations at boot, and the read fits that plane. Both callers synchronized
    // its only producing stream and have not submitted a successor.
    unsafe {
        s.readback().read_mapped_host_with(
            crate::session::readback::Site::FeedbackFrame,
            bytes,
            src,
            |raw| {
                for word in raw.chunks_exact(4) {
                    drafts.push(u32::try_from(i32::from_le_bytes(word.try_into()?))?);
                }
                Ok(())
            },
        )
    }
}

pub(in crate::serve) fn read_packed_drafts_span_i32(
    s: &crate::Session,
    src: u64,
    count: usize,
    out: &mut Vec<i32>,
) -> Result<()> {
    let bytes = count
        .checked_mul(4)
        .context("packed draft span byte length overflow")?;
    anyhow::ensure!(
        s.staging.covers_packed_drafts(src, bytes as u64),
        "packed draft span is not in mapped host memory"
    );
    // SAFETY: this rank's staging index checked the full `packed_drafts` plane
    // against its mapped host allocations at boot, and `covers_packed_drafts`
    // verified `src..src + bytes` lies inside that plane. The caller already
    // synchronized Phase 1 `packed-proposal` and has not launched Phase 2.
    unsafe {
        s.readback().read_mapped_host_with(
            crate::session::readback::Site::FeedbackFrame,
            bytes,
            src,
            |raw| {
                out.reserve(count);
                for word in raw.chunks_exact(4) {
                    out.push(i32::from_le_bytes(word.try_into()?));
                }
                Ok(())
            },
        )
    }
}

impl PackedMaskState {
    fn neutralize_rows_with(
        &mut self,
        rows: usize,
        mut upload: impl FnMut(usize, u64, &[u32]) -> Result<()>,
    ) -> Result<()> {
        let l = self.layout;
        anyhow::ensure!(
            rows <= l.batch,
            "packed neutral rows {rows} exceed the signed batch {}",
            l.batch
        );
        let stride = self.scratch.len();
        for row in 0..rows {
            if matches!(self.resident[row], ResidentRow::AllOnes) {
                continue;
            }
            let start = row
                .checked_mul(stride)
                .and_then(|offset| offset.checked_mul(4))
                .context("packed mask offset overflow")?;
            let va = l
                .mask_va
                .checked_add(start as u64)
                .context("packed mask address overflow")?;
            if let Err(error) = upload(start, va, &self.all_ones) {
                self.resident[row] = ResidentRow::Unknown;
                return Err(error);
            }
            self.resident[row] = ResidentRow::AllOnes;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn publish_with(
        &mut self,
        row: usize,
        limit: usize,
        identity: (i64, i64),
        text: &[u32],
        lane: Option<&mut MaskLane>,
        read: impl FnOnce(u64, usize, &mut Vec<u32>) -> Result<()>,
        upload: impl FnMut(usize, u64, &[u32]) -> Result<()>,
    ) -> Result<()> {
        let _ = self.publish_with_max_ext(row, limit, 0, identity, text, lane, read, upload)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn publish_with_max_ext(
        &mut self,
        row: usize,
        limit: usize,
        max_ext: usize,
        identity: (i64, i64),
        text: &[u32],
        mut lane: Option<&mut MaskLane>,
        read: impl FnOnce(u64, usize, &mut Vec<u32>) -> Result<()>,
        upload: impl FnMut(usize, u64, &[u32]) -> Result<()>,
    ) -> Result<ForcedDraftExtension> {
        self.check_row_limit(row, limit)?;
        if let Some(lane) = lane.as_deref_mut() {
            lane.catch_up(&self.vocabulary, &self.tokenizer, identity, text)?;
        }
        self.publish_ready_with_max_ext(
            row,
            limit,
            max_ext,
            lane.filter(|l| !l.retired).map(ActiveLane::Mut),
            read,
            upload,
        )
    }

    fn publish_narrow_with(
        &mut self,
        cohort: &[NarrowCohortSlot],
        batch: usize,
        max_width: usize,
        mut read: impl FnMut(u64, usize, &mut Vec<u32>) -> Result<()>,
        mut upload: impl FnMut(usize, u64, &[u32]) -> Result<()>,
    ) -> Result<()> {
        anyhow::ensure!(
            cohort.len() <= batch && batch <= self.layout.batch,
            "invalid narrow mask batch"
        );
        // The producer and consumer address compact submission rows, not
        // owner-local slots. Initialize recycled and padded rows as well.
        for row in 0..batch {
            let item = cohort.get(row);
            let limit = item.map_or(1, |c| c.desired_tokens.min(max_width));
            self.check_row_limit(row, limit)?;
            self.publish_ready_with(
                row,
                limit,
                item.and_then(|c| c.mask.as_deref())
                    .filter(|l| !l.retired)
                    .map(ActiveLane::Shared),
                &mut read,
                &mut upload,
            )?;
        }
        Ok(())
    }

    /// Batched narrow counterpart to [`Self::publish_batch_with_span`]: reads
    /// all active rows' packed drafts in one contiguous mapped-host span,
    /// selectively classifies active rows when `active_candidates >=
    /// PARALLEL_MASK_MIN_LANES` and fans heavy rows across [`MaskWorkerPool`],
    /// stages every changed row (active, plain, and padded `0..batch`) into
    /// `sink`, and issues a single coalesced `flush()`.
    fn publish_narrow_batch_with_span(
        &mut self,
        cohort: &[NarrowCohortSlot],
        batch: usize,
        max_width: usize,
        mut read: impl FnMut(u64, usize, &mut Vec<u32>) -> Result<()>,
        mut read_span: impl FnMut(u64, usize, &mut Vec<i32>) -> Result<()>,
        sink: &mut impl MaskBatchSink,
    ) -> Result<()> {
        const MAX_BATCH_DRAFT_SPAN_BYTES: usize = 64 * 1024;
        anyhow::ensure!(
            cohort.len() <= batch && batch <= self.layout.batch,
            "invalid narrow mask batch"
        );
        let depth = self.layout.depth;
        let mut min_draft_row = usize::MAX;
        let mut max_draft_row = 0usize;
        let mut draft_rows = 0usize;
        let mut active_candidates = 0usize;
        for row in 0..batch {
            let item = cohort.get(row);
            let limit = item.map_or(1, |c| c.desired_tokens.min(max_width));
            self.check_row_limit(row, limit)?;
            if let Some(lane) = item
                .and_then(|c| c.mask.as_deref())
                .filter(|lane| !lane.retired)
            {
                active_candidates += 1;
                if limit > 1 && !lane.is_unconditionally_unconstrained(limit) {
                    min_draft_row = min_draft_row.min(row);
                    max_draft_row = max_draft_row.max(row);
                    draft_rows += 1;
                }
            }
        }
        let prefetched_base = if draft_rows >= 2 && depth > 0 {
            let span_rows = max_draft_row - min_draft_row + 1;
            let span_words = span_rows.checked_mul(depth);
            let span_bytes = span_words.and_then(|w| w.checked_mul(4));
            if let (Some(words), Some(bytes)) = (span_words, span_bytes) {
                if bytes <= MAX_BATCH_DRAFT_SPAN_BYTES {
                    let byte_off = min_draft_row
                        .checked_mul(depth)
                        .and_then(|w| w.checked_mul(4))
                        .context("packed draft span offset overflow")?;
                    let base_src = self
                        .layout
                        .drafts_va
                        .checked_add(byte_off as u64)
                        .context("packed draft span address overflow")?;
                    self.drafts_batch.clear();
                    read_span(base_src, words, &mut self.drafts_batch)?;
                    (self.drafts_batch.len() == words).then_some(min_draft_row)
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };
        let prefetched_drafts: Option<(usize, Vec<i32>)> =
            prefetched_base.map(|base| (base, std::mem::take(&mut self.drafts_batch)));
        let parallel_workers = if active_candidates >= PARALLEL_MASK_MIN_LANES {
            *self.mask_worker_limit.get_or_insert_with(|| {
                std::thread::available_parallelism()
                    .map(std::num::NonZeroUsize::get)
                    .unwrap_or(1)
                    .clamp(1, PARALLEL_MASK_MAX_WORKERS)
            })
        } else {
            1
        };
        self.submitted_rows.clear();
        let step: Result<()> = if parallel_workers >= 2 {
            self.publish_narrow_batch_parallel(
                cohort,
                batch,
                max_width,
                &prefetched_drafts,
                &mut read,
                sink,
                parallel_workers,
            )
        } else {
            (|| {
                for row in 0..batch {
                    let item = cohort.get(row);
                    let limit = item.map_or(1, |c| c.desired_tokens.min(max_width));
                    let lane = item
                        .and_then(|c| c.mask.as_deref())
                        .filter(|l| !l.retired)
                        .map(ActiveLane::Shared);
                    let mut staged = false;
                    self.publish_ready_with(
                        row,
                        limit,
                        lane,
                        |src, count, drafts| {
                            if let Some((base, buf)) = &prefetched_drafts {
                                if let Some(rel) = row.checked_sub(*base) {
                                    let lo = rel.saturating_mul(depth);
                                    let hi = lo.saturating_add(count);
                                    if let Some(slice) = buf.get(lo..hi) {
                                        for &word in slice {
                                            drafts.push(u32::try_from(word)?);
                                        }
                                        return Ok(());
                                    }
                                }
                            }
                            read(src, count, drafts)
                        },
                        |plane_byte_offset, va, words| {
                            staged = true;
                            sink.stage_row(plane_byte_offset, va, words)
                        },
                    )?;
                    if staged {
                        self.submitted_rows.push(row);
                    }
                }
                if !self.submitted_rows.is_empty() {
                    sink.flush()?;
                }
                Ok(())
            })()
        };
        if let Some((_, buf)) = prefetched_drafts {
            self.drafts_batch = buf;
        }
        if let Err(e) = step {
            for &row in &self.submitted_rows {
                self.neutral[row] = false;
                self.resident[row] = ResidentRow::Unknown;
            }
            return Err(e);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn publish_narrow_batch_parallel(
        &mut self,
        cohort: &[NarrowCohortSlot],
        batch: usize,
        max_width: usize,
        prefetched_drafts: &Option<(usize, Vec<i32>)>,
        read: &mut dyn FnMut(u64, usize, &mut Vec<u32>) -> Result<()>,
        sink: &mut impl MaskBatchSink,
        workers: usize,
    ) -> Result<()> {
        let layout = self.layout;
        let stride = self.scratch.len();
        self.parallel_active.clear();
        self.drafts.clear();
        for (row, item) in cohort.iter().enumerate() {
            let Some(lane) = item.mask.as_deref().filter(|l| !l.retired) else {
                continue;
            };
            let limit = item.desired_tokens.min(max_width);
            let (draft_lo, draft_hi) = if lane.is_unconditionally_unconstrained(limit) {
                let end = self.drafts.len();
                (end, end)
            } else {
                self.gather_parallel_draft_row(row, limit, prefetched_drafts, read)?
            };
            self.parallel_active.push((row, limit, draft_lo, draft_hi));
        }

        let drafts_flat: &[u32] = &self.drafts;
        self.parallel_resizes.clear();
        let mut work: Vec<ActiveWork<'_>> = Vec::new();
        for &(row, limit, draft_lo, draft_hi) in &self.parallel_active {
            let lane = cohort[row]
                .mask
                .as_deref()
                .expect("active narrow index names a live mask lane");
            let drafts = &drafts_flat[draft_lo..draft_hi];
            match classify_active_row(
                &layout,
                &self.vocabulary,
                &self.tokenizer,
                &self.resident[row],
                lane,
                limit,
                drafts,
            ) {
                FastRowClass::NoOp => {}
                FastRowClass::InlineStopResize(n) => {
                    self.parallel_resizes.push((row, n, 0));
                }
                FastRowClass::NeedsWork => {
                    let resident = std::mem::replace(&mut self.resident[row], ResidentRow::Unknown);
                    work.push(ActiveWork {
                        entry_idx: row,
                        row,
                        limit,
                        max_ext: 0,
                        lane: ActiveLane::Shared(lane),
                        drafts,
                        resident,
                        forced_ext: ForcedDraftExtension::default(),
                        outcome: None,
                    });
                }
            }
        }
        if work.is_empty()
            && self.parallel_resizes.is_empty()
            && self.parallel_active.len() == batch
        {
            self.neutral[..batch].fill(false);
            return Ok(());
        }
        execute_active_work(
            &mut work,
            layout,
            stride,
            workers,
            &self.vocabulary,
            &self.structured_vocab,
            &self.tokenizer,
            &mut self.mask_pool,
            &mut self.scratch,
            &mut self.scratch_tail_ones_from,
        );

        let mut computed: Vec<(usize, ResidentRow, Option<(usize, u64, RowUpload)>)> =
            Vec::with_capacity(work.len());
        let mut first_err: Option<anyhow::Error> = None;
        for item in work {
            match item.outcome.expect("computed") {
                Ok(upload) => {
                    computed.push((item.row, item.resident, upload));
                }
                Err(err) => {
                    self.neutral[item.row] = false;
                    if first_err.is_none() {
                        first_err = Some(err);
                    }
                }
            }
        }
        if let Some(err) = first_err {
            for (row, _, _) in computed {
                self.neutral[row] = false;
            }
            return Err(err);
        }

        let mut work_iter = computed.into_iter().peekable();
        let mut resize_pos = 0usize;
        for row in 0..batch {
            if work_iter.peek().is_some_and(|(wrow, _, _)| *wrow == row) {
                let (_, resident, upload) = work_iter.next().expect("peeked");
                if let Some((start, va, source)) = upload {
                    let stage_res = match &source {
                        RowUpload::AllOnes(range) => {
                            sink.stage_row(start, va, &self.all_ones[range.clone()])
                        }
                        RowUpload::Resident(range) => match &resident {
                            ResidentRow::Words { bits, .. } => {
                                sink.stage_row(start, va, &bits[range.clone()])
                            }
                            _ => {
                                unreachable!("Resident upload always pairs with ResidentRow::Words")
                            }
                        },
                    };
                    if let Err(err) = stage_res {
                        self.neutral[row] = false;
                        for (rest_row, _, _) in work_iter {
                            self.neutral[rest_row] = false;
                        }
                        return Err(err);
                    }
                    self.submitted_rows.push(row);
                }
                self.resident[row] = resident;
                self.neutral[row] = false;
            } else if self
                .parallel_resizes
                .get(resize_pos)
                .is_some_and(|&(rrow, _, _)| rrow == row)
            {
                let (_, n, _) = self.parallel_resizes[resize_pos];
                resize_pos += 1;
                let lane = cohort[row]
                    .mask
                    .as_deref()
                    .expect("inline narrow stop resize names a live mask lane");
                let range = self.resident[row]
                    .resize_stop_window(n, &lane.stop_ids, layout.words)
                    .expect("can_resize_stop_window guaranteed matching stop window");
                self.neutral[row] = false;
                if !range.is_empty() {
                    let start = (row * stride + range.start) * 4;
                    let stage_res = layout
                        .mask_va
                        .checked_add(start as u64)
                        .context("packed mask address overflow")
                        .and_then(|va| {
                            let ResidentRow::Words { bits, .. } = &self.resident[row] else {
                                unreachable!("stop window requires a resident shadow")
                            };
                            sink.stage_row(start, va, &bits[range])
                        });
                    if let Err(err) = stage_res {
                        self.resident[row] = ResidentRow::Unknown;
                        for (rest_row, _, _) in work_iter {
                            self.neutral[rest_row] = false;
                        }
                        return Err(err);
                    }
                    self.submitted_rows.push(row);
                }
            } else if cohort
                .get(row)
                .and_then(|c| c.mask.as_deref())
                .is_none_or(|l| l.retired)
            {
                let limit = cohort
                    .get(row)
                    .map_or(1, |c| c.desired_tokens.min(max_width));
                let mut staged = false;
                let neutral_res = self.publish_ready_with(
                    row,
                    limit,
                    None,
                    |_, _, _| unreachable!("neutral narrow row never reads drafts"),
                    |plane_byte_offset, va, words| {
                        staged = true;
                        sink.stage_row(plane_byte_offset, va, words)
                    },
                );
                if let Err(err) = neutral_res {
                    for (rest_row, _, _) in work_iter {
                        self.neutral[rest_row] = false;
                    }
                    return Err(err);
                }
                if staged {
                    self.submitted_rows.push(row);
                }
            } else {
                // Proven active FastRowClass::NoOp row: clearing neutral keeps
                // C=1 pipeline eligibility world-invariant without staging bits.
                self.neutral[row] = false;
            }
        }
        if !self.submitted_rows.is_empty() {
            sink.flush()?;
        }
        Ok(())
    }

    fn check_row_limit(&self, row: usize, limit: usize) -> Result<()> {
        anyhow::ensure!(
            row < self.layout.batch && (1..=self.layout.width).contains(&limit),
            "packed mask request row {row} or prefix limit {limit} outside the signed layout"
        );
        Ok(())
    }

    fn publish_ready_with(
        &mut self,
        row: usize,
        limit: usize,
        lane: Option<ActiveLane<'_>>,
        read: impl FnOnce(u64, usize, &mut Vec<u32>) -> Result<()>,
        upload: impl FnMut(usize, u64, &[u32]) -> Result<()>,
    ) -> Result<()> {
        let _ = self.publish_ready_with_max_ext(row, limit, 0, lane, read, upload)?;
        Ok(())
    }

    fn publish_ready_with_max_ext(
        &mut self,
        row: usize,
        limit: usize,
        max_ext: usize,
        mut lane: Option<ActiveLane<'_>>,
        read: impl FnOnce(u64, usize, &mut Vec<u32>) -> Result<()>,
        mut upload: impl FnMut(usize, u64, &[u32]) -> Result<()>,
    ) -> Result<ForcedDraftExtension> {
        let l = &self.layout;
        let stride = self.scratch.len();
        let eff_max_ext = max_ext.min(l.width.saturating_sub(limit));
        let mut len = limit * l.words;
        let neutral = lane.is_none();
        if neutral && self.neutral[row] {
            return Ok(ForcedDraftExtension::default());
        }
        let (masks, forced_ext) = if let Some(lane_ref) = lane.as_mut() {
            if lane_ref.as_ref().is_unconditionally_unconstrained(limit) {
                (DraftMaskRows::AllOnes, ForcedDraftExtension::default())
            } else {
                self.drafts.clear();
                if limit > 1 {
                    anyhow::ensure!(
                        limit - 1 <= l.depth,
                        "packed mask constrained row {row} prefix limit {limit} exceeds signed draft depth {}",
                        l.depth
                    );
                    let offset = row
                        .checked_mul(l.depth)
                        .and_then(|v| v.checked_mul(4))
                        .context("packed draft offset overflow")?;
                    let src = l
                        .drafts_va
                        .checked_add(offset as u64)
                        .context("packed draft address overflow")?;
                    read(src, limit - 1, &mut self.drafts)?;
                    anyhow::ensure!(
                        self.drafts.len() == limit - 1
                            && self.drafts.iter().all(|&id| self
                                .tokenizer
                                .token_bytes_slice(id)
                                .is_some()
                                || self.tokenizer.is_special(id)),
                        "proposal returned an invalid packed draft row"
                    );
                }
                let max_len = (limit + eff_max_ext) * l.words;
                self.scratch_tail_ones_from = self.scratch_tail_ones_from.max(max_len);
                let (rows, ext) = lane_ref
                    .prepare_draft_masks_with_forced_ext(
                        &self.vocabulary,
                        &self.tokenizer,
                        &self.structured_vocab,
                        &self.drafts,
                        eff_max_ext,
                        &mut self.scratch[..max_len],
                        l.words,
                    )
                    .with_context(|| format!("packed mask row {row}"))?;
                len = (limit + ext.tokens.len()) * l.words;
                (rows, ext)
            }
        } else {
            (DraftMaskRows::AllOnes, ForcedDraftExtension::default())
        };

        if masks == DraftMaskRows::AllOnes {
            let changed = match &self.resident[row] {
                ResidentRow::AllOnes => {
                    self.neutral[row] = neutral;
                    return Ok(forced_ext);
                }
                ResidentRow::Unknown => Some(0..stride),
                ResidentRow::Words {
                    bits,
                    tail_ones_from,
                    ..
                } => {
                    let bound = (*tail_ones_from).min(stride);
                    super::wave_upload::simd_diff::changed_words_vs_fill_u32(
                        &bits[..bound],
                        u32::MAX,
                    )
                }
            };
            if let Some(changed) = changed {
                let start = row
                    .checked_mul(stride)
                    .and_then(|offset| offset.checked_add(changed.start))
                    .and_then(|offset| offset.checked_mul(4))
                    .context("packed mask offset overflow")?;
                let va = l
                    .mask_va
                    .checked_add(start as u64)
                    .context("packed mask address overflow")?;
                let words = &self.all_ones[changed];
                if let Err(e) = upload(start, va, words) {
                    self.neutral[row] = false;
                    self.resident[row] = ResidentRow::Unknown;
                    return Err(e);
                }
            }
            self.resident[row] = ResidentRow::AllOnes;
            self.neutral[row] = neutral;
            return Ok(forced_ext);
        }

        let lane = lane
            .as_ref()
            .map(ActiveLane::as_ref)
            .expect("constrained branch requires an active mask lane");
        let stops_only = if let DraftMaskRows::StopsOnly(n) = masks {
            let eff_n = effective_stops_only_rows(l, lane, limit, n);
            if let Some(range) =
                self.resident[row].resize_stop_window(eff_n, &lane.stop_ids, l.words)
            {
                self.neutral[row] = false;
                if range.is_empty() {
                    return Ok(forced_ext);
                }
                // `new` validated the byte extent of the whole plane.
                let start = (row * stride + range.start) * 4;
                let ResidentRow::Words { bits, .. } = &self.resident[row] else {
                    unreachable!("stop window requires a resident shadow")
                };
                let result = l
                    .mask_va
                    .checked_add(start as u64)
                    .context("packed mask address overflow")
                    .and_then(|va| upload(start, va, &bits[range]));
                if result.is_err() {
                    self.resident[row] = ResidentRow::Unknown;
                }
                return result.map(|()| forced_ext);
            }
            len = len.max(eff_n * l.words);
            self.scratch_tail_ones_from = self.scratch_tail_ones_from.max(len);
            DraftMaskRows::StopsOnly(eff_n).materialize(
                &mut self.scratch[..len],
                l.words,
                &lane.stop_ids,
            );
            Some((eff_n, Arc::clone(&lane.stop_ids)))
        } else {
            None
        };
        if len < self.scratch_tail_ones_from {
            self.scratch[len..self.scratch_tail_ones_from].fill(u32::MAX);
        }
        self.scratch_tail_ones_from = len;
        let changed = match &self.resident[row] {
            ResidentRow::Unknown => Some(0..stride),
            ResidentRow::AllOnes => {
                let bound = stops_only
                    .as_ref()
                    .map_or(len, |(n, _)| (n.saturating_mul(l.words)).min(len));
                super::wave_upload::simd_diff::changed_words_vs_fill_u32(
                    &self.scratch[..bound],
                    u32::MAX,
                )
            }
            ResidentRow::Words {
                bits,
                tail_ones_from,
                ..
            } => {
                let bound = len.max(*tail_ones_from).min(stride);
                changed_words(&bits[..bound], &self.scratch[..bound])
            }
        };
        let Some(changed) = changed else {
            if let ResidentRow::Words {
                stops_only: previous,
                ..
            } = &mut self.resident[row]
            {
                *previous = stops_only;
            }
            self.neutral[row] = false;
            return Ok(forced_ext);
        };
        let start = row
            .checked_mul(stride)
            .and_then(|offset| offset.checked_add(changed.start))
            .and_then(|offset| offset.checked_mul(4))
            .context("packed mask offset overflow")?;
        let va = l
            .mask_va
            .checked_add(start as u64)
            .context("packed mask address overflow")?;
        let words = &self.scratch[changed.clone()];
        if let Err(e) = upload(start, va, words) {
            self.neutral[row] = false;
            self.resident[row] = ResidentRow::Unknown;
            return Err(e);
        }
        match &mut self.resident[row] {
            ResidentRow::Words {
                bits,
                stops_only: previous,
                tail_ones_from,
            } => {
                // The producer filled the entire physical stride, including
                // unreachable positions. Keep that image and its tail watermark;
                // recycle the old shadow as scratch instead of copying again.
                std::mem::swap(bits, &mut self.scratch);
                std::mem::swap(tail_ones_from, &mut self.scratch_tail_ones_from);
                *previous = stops_only;
            }
            slot => {
                *slot = ResidentRow::Words {
                    bits: self.scratch.clone(),
                    stops_only,
                    tail_ones_from: len,
                };
            }
        }
        self.neutral[row] = false;
        Ok(forced_ext)
    }

    #[cfg(test)]
    fn publish_batch_with(
        &mut self,
        rows: &mut [PublishRow<'_>],
        mut read: impl FnMut(u64, usize, &mut Vec<u32>) -> Result<()>,
        sink: &mut impl MaskBatchSink,
    ) -> Result<()> {
        self.publish_batch_with_inner(rows, None, None, &mut read, None, sink)
    }

    #[cfg(test)]
    fn publish_batch_with_span(
        &mut self,
        rows: &mut [PublishRow<'_>],
        read: impl FnMut(u64, usize, &mut Vec<u32>) -> Result<()>,
        read_span: impl FnMut(u64, usize, &mut Vec<i32>) -> Result<()>,
        sink: &mut impl MaskBatchSink,
    ) -> Result<()> {
        self.publish_batch_with_span_and_forced_ext(rows, None, None, read, read_span, sink)
    }

    #[allow(clippy::too_many_arguments)]
    fn publish_batch_with_span_and_forced_ext(
        &mut self,
        rows: &mut [PublishRow<'_>],
        max_ext_by_row: Option<&[usize]>,
        out_forced: Option<&mut [ForcedDraftExtension]>,
        mut read: impl FnMut(u64, usize, &mut Vec<u32>) -> Result<()>,
        mut read_span: impl FnMut(u64, usize, &mut Vec<i32>) -> Result<()>,
        sink: &mut impl MaskBatchSink,
    ) -> Result<()> {
        self.publish_batch_with_inner(
            rows,
            max_ext_by_row,
            out_forced,
            &mut read,
            Some(&mut read_span),
            sink,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn publish_batch_with_inner(
        &mut self,
        rows: &mut [PublishRow<'_>],
        max_ext_by_row: Option<&[usize]>,
        mut out_forced: Option<&mut [ForcedDraftExtension]>,
        read: &mut dyn FnMut(u64, usize, &mut Vec<u32>) -> Result<()>,
        read_span: Option<&mut dyn FnMut(u64, usize, &mut Vec<i32>) -> Result<()>>,
        sink: &mut impl MaskBatchSink,
    ) -> Result<()> {
        const MAX_BATCH_DRAFT_SPAN_BYTES: usize = 64 * 1024;
        let batch = self.layout.batch;
        let width = self.layout.width;
        let depth = self.layout.depth;
        self.seen_rows.fill(false);
        let mut min_draft_row = usize::MAX;
        let mut max_draft_row = 0usize;
        let mut draft_rows = 0usize;
        let mut active_candidates = 0usize;
        for entry in rows.iter() {
            anyhow::ensure!(
                entry.row < batch && (1..=width).contains(&entry.limit),
                "packed mask request row {} or prefix limit {} outside the signed layout",
                entry.row,
                entry.limit
            );
            anyhow::ensure!(
                !self.seen_rows[entry.row],
                "duplicate packed mask request row {}",
                entry.row
            );
            self.seen_rows[entry.row] = true;
            if let Some(lane) = entry.lane.as_ref().filter(|lane| !lane.retired) {
                active_candidates += 1;
                if entry.limit > 1 && !lane.is_unconditionally_unconstrained(entry.limit) {
                    min_draft_row = min_draft_row.min(entry.row);
                    max_draft_row = max_draft_row.max(entry.row);
                    draft_rows += 1;
                }
            }
        }
        let prefetched_base = if let Some(read_span) = read_span {
            if draft_rows >= 2 && depth > 0 {
                let span_rows = max_draft_row - min_draft_row + 1;
                let span_words = span_rows.checked_mul(depth);
                let span_bytes = span_words.and_then(|w| w.checked_mul(4));
                if let (Some(words), Some(bytes)) = (span_words, span_bytes) {
                    if bytes <= MAX_BATCH_DRAFT_SPAN_BYTES {
                        let byte_off = min_draft_row
                            .checked_mul(depth)
                            .and_then(|w| w.checked_mul(4))
                            .context("packed draft span offset overflow")?;
                        let base_src = self
                            .layout
                            .drafts_va
                            .checked_add(byte_off as u64)
                            .context("packed draft span address overflow")?;
                        self.drafts_batch.clear();
                        read_span(base_src, words, &mut self.drafts_batch)?;
                        if self.drafts_batch.len() == words {
                            Some(min_draft_row)
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };
        let prefetched_drafts: Option<(usize, Vec<i32>)> =
            prefetched_base.map(|base| (base, std::mem::take(&mut self.drafts_batch)));
        let parallel_workers = if active_candidates >= PARALLEL_MASK_MIN_LANES {
            *self.mask_worker_limit.get_or_insert_with(|| {
                std::thread::available_parallelism()
                    .map(std::num::NonZeroUsize::get)
                    .unwrap_or(1)
                    .clamp(1, PARALLEL_MASK_MAX_WORKERS)
            })
        } else {
            1
        };
        self.submitted_rows.clear();
        let step: Result<()> = if parallel_workers >= 2 {
            self.publish_batch_parallel(
                rows,
                max_ext_by_row,
                out_forced.as_deref_mut(),
                &prefetched_drafts,
                read,
                sink,
                parallel_workers,
            )
        } else {
            (|| {
                for entry in rows.iter_mut() {
                    let row = entry.row;
                    let max_ext = max_ext_by_row
                        .and_then(|s| s.get(row).copied())
                        .unwrap_or(0);
                    let mut staged = false;
                    let ext = self.publish_with_max_ext(
                        row,
                        entry.limit,
                        max_ext,
                        entry.identity,
                        entry.text,
                        entry.lane.as_deref_mut(),
                        |src, count, drafts| {
                            if let Some((base, buf)) = &prefetched_drafts {
                                if let Some(rel) = row.checked_sub(*base) {
                                    let lo = rel.saturating_mul(depth);
                                    let hi = lo.saturating_add(count);
                                    if let Some(slice) = buf.get(lo..hi) {
                                        for &word in slice {
                                            drafts.push(u32::try_from(word)?);
                                        }
                                        return Ok(());
                                    }
                                }
                            }
                            read(src, count, drafts)
                        },
                        |plane_byte_offset, va, words| {
                            staged = true;
                            sink.stage_row(plane_byte_offset, va, words)
                        },
                    )?;
                    if let Some(dst) = out_forced.as_deref_mut().and_then(|s| s.get_mut(row)) {
                        *dst = ext;
                    }
                    if staged {
                        self.submitted_rows.push(row);
                    }
                }
                if !self.submitted_rows.is_empty() {
                    sink.flush()?;
                }
                Ok(())
            })()
        };
        if let Some((_, buf)) = prefetched_drafts {
            self.drafts_batch = buf;
        }
        if let Err(e) = step {
            for &row in &self.submitted_rows {
                self.neutral[row] = false;
                self.resident[row] = ResidentRow::Unknown;
            }
            return Err(e);
        }
        Ok(())
    }

    /// Parallel multi-lane DSML mask generation (`active_lanes >= PARALLEL_MASK_MIN_LANES`):
    /// validates and collects per-lane draft slices on the main thread, runs
    /// `classify_draft_masks` to elide steady/resized fast rows and runs
    /// `prepare_draft_masks` + `materialize` + `changed_words` across up to
    /// [`PARALLEL_MASK_MAX_WORKERS`] workers in the persistent [`MaskWorkerPool`]
    /// for heavy rows (reusing per-worker scratch buffers), then stages all
    /// changed spans and issues one `flush`.
    #[allow(clippy::too_many_arguments)]
    fn publish_batch_parallel(
        &mut self,
        rows: &mut [PublishRow<'_>],
        max_ext_by_row: Option<&[usize]>,
        mut out_forced: Option<&mut [ForcedDraftExtension]>,
        prefetched_drafts: &Option<(usize, Vec<i32>)>,
        read: &mut dyn FnMut(u64, usize, &mut Vec<u32>) -> Result<()>,
        sink: &mut impl MaskBatchSink,
        workers: usize,
    ) -> Result<()> {
        let layout = self.layout;
        let stride = self.scratch.len();
        // Phase 1: catch up incremental parsers (O(1) when Phase 1 shadow
        // pre-warmed them) and gather validated draft slices into `self.drafts`.
        self.parallel_active.clear();
        self.drafts.clear();
        for (entry_idx, entry) in rows.iter_mut().enumerate() {
            let Some(lane) = entry.lane.as_deref_mut() else {
                continue;
            };
            lane.catch_up(
                &self.vocabulary,
                &self.tokenizer,
                entry.identity,
                entry.text,
            )?;
            if lane.retired {
                continue;
            }
            let (draft_lo, draft_hi) = if lane.is_unconditionally_unconstrained(entry.limit) {
                let end = self.drafts.len();
                (end, end)
            } else {
                self.gather_parallel_draft_row(entry.row, entry.limit, prefetched_drafts, read)?
            };
            self.parallel_active
                .push((entry_idx, 0, draft_lo, draft_hi));
        }

        // Phase 2: classify each active row in O(limit) via `classify_draft_masks`
        // without mutating resident shadows. Steady `AllOnes` and `StopsOnly` rows
        // skip `MaskWorkerPool` completely (and resized `StopsOnly` rows patch
        // inline in Phase 3); only rows requiring bitmap work enter `work`,
        // receiving exclusive `&mut MaskLane` so structured lanes advance in
        // place with zero per-round `deep_clone()`.
        let rows_len = rows.len();
        let drafts_flat: &[u32] = &self.drafts;
        self.parallel_resizes.clear();
        let mut work: Vec<ActiveWork<'_>> = Vec::new();
        let mut active_pos = 0usize;
        for (entry_idx, entry) in rows.iter_mut().enumerate() {
            let Some(&(next_idx, _, draft_lo, draft_hi)) = self.parallel_active.get(active_pos)
            else {
                break;
            };
            if next_idx != entry_idx {
                continue;
            }
            active_pos += 1;
            let lane = entry
                .lane
                .as_deref_mut()
                .expect("active index names a live mask lane");
            let drafts = &drafts_flat[draft_lo..draft_hi];
            match classify_active_row(
                &layout,
                &self.vocabulary,
                &self.tokenizer,
                &self.resident[entry.row],
                lane,
                entry.limit,
                drafts,
            ) {
                FastRowClass::NoOp => {}
                FastRowClass::InlineStopResize(n) => {
                    self.parallel_resizes.push((entry_idx, entry.row, n));
                }
                FastRowClass::NeedsWork => {
                    let resident =
                        std::mem::replace(&mut self.resident[entry.row], ResidentRow::Unknown);
                    let max_ext = max_ext_by_row
                        .and_then(|s| s.get(entry.row).copied())
                        .unwrap_or(0);
                    work.push(ActiveWork {
                        entry_idx,
                        row: entry.row,
                        limit: entry.limit,
                        max_ext,
                        lane: ActiveLane::Mut(lane),
                        drafts,
                        resident,
                        forced_ext: ForcedDraftExtension::default(),
                        outcome: None,
                    });
                }
            }
        }
        if work.is_empty()
            && self.parallel_resizes.is_empty()
            && self.parallel_active.len() == rows_len
        {
            drop(work);
            for entry in rows.iter() {
                self.neutral[entry.row] = false;
            }
            return Ok(());
        }
        execute_active_work(
            &mut work,
            layout,
            stride,
            workers,
            &self.vocabulary,
            &self.structured_vocab,
            &self.tokenizer,
            &mut self.mask_pool,
            &mut self.scratch,
            &mut self.scratch_tail_ones_from,
        );

        // Strip borrows of `rows` and `self.drafts` now that `scope` joined,
        // aborting before staging anything if any lane failed.
        let mut computed: Vec<(
            usize,
            usize,
            ResidentRow,
            Option<(usize, u64, RowUpload)>,
            ForcedDraftExtension,
        )> = Vec::with_capacity(work.len());
        let mut first_err: Option<anyhow::Error> = None;
        for item in work {
            match item.outcome.expect("computed") {
                Ok(upload) => {
                    computed.push((
                        item.entry_idx,
                        item.row,
                        item.resident,
                        upload,
                        item.forced_ext,
                    ));
                }
                Err(err) => {
                    self.neutral[item.row] = false;
                    if first_err.is_none() {
                        first_err = Some(err);
                    }
                }
            }
        }
        if let Some(err) = first_err {
            for (_, row, _, _, _) in computed {
                self.neutral[row] = false;
            }
            return Err(err);
        }

        // Phase 3: apply & stage rows in original order (handling inline stop
        // resizes, active no-ops, and neutral rows inline) and issue one flush.
        let mut work_iter = computed.into_iter().peekable();
        let mut resize_pos = 0usize;
        for (entry_idx, entry) in rows.iter_mut().enumerate() {
            if work_iter
                .peek()
                .is_some_and(|(idx, _, _, _, _)| *idx == entry_idx)
            {
                let (_, row, resident, upload, forced_ext) = work_iter.next().expect("peeked");
                if let Some((start, va, source)) = upload {
                    let stage_res = match &source {
                        RowUpload::AllOnes(range) => {
                            sink.stage_row(start, va, &self.all_ones[range.clone()])
                        }
                        RowUpload::Resident(range) => match &resident {
                            ResidentRow::Words { bits, .. } => {
                                sink.stage_row(start, va, &bits[range.clone()])
                            }
                            _ => {
                                unreachable!("Resident upload always pairs with ResidentRow::Words")
                            }
                        },
                    };
                    if let Err(err) = stage_res {
                        self.neutral[row] = false;
                        for (_, rest_row, _, _, _) in work_iter {
                            self.neutral[rest_row] = false;
                        }
                        return Err(err);
                    }
                    self.submitted_rows.push(row);
                }
                if let Some(dst) = out_forced.as_deref_mut().and_then(|s| s.get_mut(row)) {
                    *dst = forced_ext;
                }
                self.resident[row] = resident;
                self.neutral[row] = false;
            } else if self
                .parallel_resizes
                .get(resize_pos)
                .is_some_and(|&(idx, _, _)| idx == entry_idx)
            {
                let (_, row, n) = self.parallel_resizes[resize_pos];
                resize_pos += 1;
                let lane = entry
                    .lane
                    .as_deref()
                    .expect("inline stop resize names a live mask lane");
                let range = self.resident[row]
                    .resize_stop_window(n, &lane.stop_ids, layout.words)
                    .expect("can_resize_stop_window guaranteed matching stop window");
                self.neutral[row] = false;
                if !range.is_empty() {
                    let start = (row * stride + range.start) * 4;
                    let stage_res = layout
                        .mask_va
                        .checked_add(start as u64)
                        .context("packed mask address overflow")
                        .and_then(|va| {
                            let ResidentRow::Words { bits, .. } = &self.resident[row] else {
                                unreachable!("stop window requires a resident shadow")
                            };
                            sink.stage_row(start, va, &bits[range])
                        });
                    if let Err(err) = stage_res {
                        self.resident[row] = ResidentRow::Unknown;
                        for (_, rest_row, _, _, _) in work_iter {
                            self.neutral[rest_row] = false;
                        }
                        return Err(err);
                    }
                    self.submitted_rows.push(row);
                }
            } else if entry.lane.as_deref().is_none_or(|lane| lane.retired) {
                let row = entry.row;
                let mut staged = false;
                let neutral_res = self.publish_with(
                    row,
                    entry.limit,
                    entry.identity,
                    entry.text,
                    None,
                    |_, _, _| unreachable!("neutral row never reads drafts"),
                    |plane_byte_offset, va, words| {
                        staged = true;
                        sink.stage_row(plane_byte_offset, va, words)
                    },
                );
                if let Err(err) = neutral_res {
                    for (_, rest_row, _, _, _) in work_iter {
                        self.neutral[rest_row] = false;
                    }
                    return Err(err);
                }
                if staged {
                    self.submitted_rows.push(row);
                }
            } else {
                // Proven active FastRowClass::NoOp row: clearing neutral keeps
                // C=1 pipeline eligibility world-invariant without staging bits.
                self.neutral[entry.row] = false;
            }
        }
        if !self.submitted_rows.is_empty() {
            sink.flush()?;
        }
        Ok(())
    }

    fn gather_parallel_draft_row(
        &mut self,
        row: usize,
        limit: usize,
        prefetched_drafts: &Option<(usize, Vec<i32>)>,
        read: &mut dyn FnMut(u64, usize, &mut Vec<u32>) -> Result<()>,
    ) -> Result<(usize, usize)> {
        let depth = self.layout.depth;
        let draft_lo = self.drafts.len();
        if limit > 1 {
            let count = limit - 1;
            anyhow::ensure!(
                count <= depth,
                "packed mask constrained row {row} prefix limit {limit} exceeds signed draft depth {depth}"
            );
            let mut copied = false;
            if let Some((base, buf)) = prefetched_drafts {
                if let Some(rel) = row.checked_sub(*base) {
                    let lo = rel.saturating_mul(depth);
                    let hi = lo.saturating_add(count);
                    if let Some(slice) = buf.get(lo..hi) {
                        self.drafts.reserve(count);
                        for &word in slice {
                            self.drafts.push(u32::try_from(word)?);
                        }
                        copied = true;
                    }
                }
            }
            if !copied {
                let offset = row
                    .checked_mul(depth)
                    .and_then(|v| v.checked_mul(4))
                    .context("packed draft offset overflow")?;
                let src = self
                    .layout
                    .drafts_va
                    .checked_add(offset as u64)
                    .context("packed draft address overflow")?;
                read(src, count, &mut self.drafts)?;
            }
            let slice = &self.drafts[draft_lo..];
            anyhow::ensure!(
                slice.len() == count
                    && slice.iter().all(|&id| {
                        self.tokenizer.token_bytes_slice(id).is_some()
                            || self.tokenizer.is_special(id)
                    }),
                "proposal returned an invalid packed draft row"
            );
        }
        Ok((draft_lo, self.drafts.len()))
    }
}

/// On SA-extended packages (`layout.width > layout.depth + 1`), when a
/// `Mode::DsmlValue` lane publishes at full proposal depth (`limit ==
/// layout.depth + 1`) with zero Phase-1 stop tokens (`n == limit`) and positive
/// SA byte headroom, promote `StopsOnly(n)` across the full `layout.width`
/// verifier stride so SA tail positions share the exact `StopsOnly` mask with
/// 0-byte `NoOp` steady-state uploads. Non-SA layouts (`width == depth + 1`)
/// and shorter limits remain bit-identical.
#[inline]
fn effective_stops_only_rows(layout: &Layout, lane: &MaskLane, limit: usize, n: usize) -> usize {
    if layout.width > layout.depth + 1
        && limit == layout.depth + 1
        && n == limit
        && lane.sa_value_stops_only_headroom().is_some()
    {
        layout.width
    } else {
        n
    }
}

#[inline]
fn classify_active_row(
    layout: &Layout,
    vocabulary: &Vocabulary,
    tokenizer: &ember_core::Tokenizer,
    resident: &ResidentRow,
    lane: &MaskLane,
    limit: usize,
    drafts: &[u32],
) -> FastRowClass {
    if layout.words == 0 {
        return FastRowClass::NeedsWork;
    }
    if lane.is_unconditionally_unconstrained(limit) {
        return if matches!(resident, ResidentRow::AllOnes) {
            FastRowClass::NoOp
        } else {
            FastRowClass::NeedsWork
        };
    }
    match lane.classify_drafts(vocabulary, tokenizer, drafts) {
        Some(DraftMaskRows::AllOnes) if matches!(resident, ResidentRow::AllOnes) => {
            FastRowClass::NoOp
        }
        Some(DraftMaskRows::StopsOnly(n)) => {
            let eff_n = effective_stops_only_rows(layout, lane, limit, n);
            if resident.matches_stop_window(eff_n, &lane.stop_ids) {
                FastRowClass::NoOp
            } else if resident.can_resize_stop_window(eff_n, &lane.stop_ids) {
                FastRowClass::InlineStopResize(eff_n)
            } else {
                FastRowClass::NeedsWork
            }
        }
        _ => FastRowClass::NeedsWork,
    }
}

#[allow(clippy::too_many_arguments)]
fn execute_active_work(
    work: &mut [ActiveWork<'_>],
    layout: Layout,
    stride: usize,
    workers: usize,
    vocabulary: &Vocabulary,
    structured_vocab: &StructuredVocab,
    tokenizer: &ember_core::Tokenizer,
    mask_pool: &mut Option<MaskWorkerPool>,
    scratch: &mut Box<[u32]>,
    scratch_tail_ones_from: &mut usize,
) {
    let active_workers = if work.len() < PARALLEL_MASK_POOL_MIN_WORK {
        1
    } else {
        workers
            .min(work.len() / PARALLEL_MASK_MIN_ROWS_PER_WORKER)
            .max(1)
    };
    if active_workers <= 1 {
        for item in work {
            item.outcome = Some(compute_active_mask_row(
                &layout,
                vocabulary,
                structured_vocab,
                tokenizer,
                item.row,
                item.limit,
                item.max_ext,
                &mut item.lane,
                item.drafts,
                &mut item.resident,
                &mut item.forced_ext,
                scratch,
                scratch_tail_ones_from,
            ));
        }
        return;
    }
    let pool = mask_pool.get_or_insert_with(|| MaskWorkerPool::new(active_workers - 1, stride));
    pool.ensure_helpers(active_workers - 1, stride);
    pool.execute(
        work,
        layout,
        vocabulary,
        structured_vocab,
        tokenizer,
        scratch,
        scratch_tail_ones_from,
        active_workers,
    );
}

enum FastRowClass {
    NoOp,
    InlineStopResize(usize),
    NeedsWork,
}

enum RowUpload {
    AllOnes(std::ops::Range<usize>),
    Resident(std::ops::Range<usize>),
}

enum ActiveLane<'a> {
    Mut(&'a mut MaskLane),
    Shared(&'a MaskLane),
}

impl ActiveLane<'_> {
    #[inline]
    fn as_ref(&self) -> &MaskLane {
        match self {
            Self::Mut(lane) => lane,
            Self::Shared(lane) => lane,
        }
    }

    fn prepare_draft_masks(
        &mut self,
        vocab: &Vocabulary,
        tokenizer: &ember_core::Tokenizer,
        svocab: &StructuredVocab,
        drafts: &[u32],
        out: &mut [u32],
        words: usize,
    ) -> Result<DraftMaskRows> {
        match self {
            Self::Mut(lane) => {
                lane.prepare_draft_masks_inplace(vocab, tokenizer, svocab, drafts, out, words)
            }
            Self::Shared(lane) => {
                lane.prepare_draft_masks_shared(vocab, tokenizer, svocab, drafts, out, words)
            }
        }
    }
    #[allow(clippy::too_many_arguments)]
    fn prepare_draft_masks_with_forced_ext(
        &mut self,
        vocab: &Vocabulary,
        tokenizer: &ember_core::Tokenizer,
        svocab: &StructuredVocab,
        drafts: &[u32],
        max_ext: usize,
        out: &mut [u32],
        words: usize,
    ) -> Result<(DraftMaskRows, ForcedDraftExtension)> {
        match self {
            Self::Mut(lane) => lane.prepare_draft_masks_with_forced_ext_inplace(
                vocab, tokenizer, svocab, drafts, max_ext, out, words,
            ),
            Self::Shared(lane) => lane.prepare_draft_masks_with_forced_ext_shared(
                vocab, tokenizer, svocab, drafts, max_ext, out, words,
            ),
        }
    }
}

struct ActiveWork<'a> {
    entry_idx: usize,
    row: usize,
    limit: usize,
    max_ext: usize,
    lane: ActiveLane<'a>,
    drafts: &'a [u32],
    resident: ResidentRow,
    forced_ext: ForcedDraftExtension,
    outcome: Option<Result<Option<(usize, u64, RowUpload)>>>,
}

const MASK_HELPER_SPIN_ITERS: u32 = 1_024;
const MASK_CALLER_SPIN_ITERS: u32 = 2_048;
const MASK_DISPATCH_ACTIVE_BITS: u32 = 16;
const MASK_DISPATCH_ACTIVE_MASK: u64 = (1u64 << MASK_DISPATCH_ACTIVE_BITS) - 1;
const MASK_DISPATCH_GEN_MASK: u64 = (1u64 << (64 - MASK_DISPATCH_ACTIVE_BITS)) - 1;

#[inline]
fn pack_mask_dispatch(generation: u64, active_helpers: usize) -> u64 {
    ((generation & MASK_DISPATCH_GEN_MASK) << MASK_DISPATCH_ACTIVE_BITS)
        | (active_helpers as u64 & MASK_DISPATCH_ACTIVE_MASK)
}

#[inline]
fn unpack_mask_dispatch(word: u64) -> (u64, usize) {
    (
        word >> MASK_DISPATCH_ACTIVE_BITS,
        (word & MASK_DISPATCH_ACTIVE_MASK) as usize,
    )
}

#[derive(Clone, Copy)]
struct MaskBatch {
    work_ptr: *mut ActiveWork<'static>,
    work_len: usize,
    layout: Layout,
    vocab_ptr: *const Vocabulary,
    svocab_ptr: *const StructuredVocab,
    tokenizer_ptr: *const ember_core::Tokenizer,
}

// SAFETY: `MaskBatch` lives in `MaskPoolShared::batch_slot` strictly while
// `MaskBatchGuard` is active on the stack of `MaskWorkerPool::execute`.
// `MaskBatchGuard::drop` unconditionally waits until every helper decrements
// `remaining` to 0 before returning or unwinding. `vocab_ptr` is read-only and
// lives for the full call; each worker claims exclusive indices in `0..work_len`
// via atomic `MaskPoolShared::next_item.fetch_add(1)`.
unsafe impl Send for MaskBatch {}
// SAFETY: same disjointness and `MaskBatchGuard` lifetime invariant as `Send`.
unsafe impl Sync for MaskBatch {}

/// 64-byte cache-line isolation wrapper so contended `MaskPoolShared` atomics
/// (`dispatch_word`, `next_item`, `remaining`, `batch_slot`) do not false-share
/// across helper threads during parallel DSML mask generation.
#[repr(align(64))]
struct CachePadded<T>(T);

impl<T> std::ops::Deref for CachePadded<T> {
    type Target = T;
    #[inline(always)]
    fn deref(&self) -> &T {
        &self.0
    }
}

struct MaskPoolShared {
    dispatch_word: CachePadded<std::sync::atomic::AtomicU64>,
    next_item: CachePadded<std::sync::atomic::AtomicUsize>,
    remaining: CachePadded<std::sync::atomic::AtomicUsize>,
    batch_slot: CachePadded<std::cell::UnsafeCell<std::mem::MaybeUninit<MaskBatch>>>,
    shutdown: std::sync::atomic::AtomicBool,
    sleeping_helpers: std::sync::atomic::AtomicUsize,
    caller_sleeping: std::sync::atomic::AtomicBool,
    panicked: std::sync::atomic::AtomicBool,
    wake_mu: std::sync::Mutex<()>,
    wake_cv: std::sync::Condvar,
    done_mu: std::sync::Mutex<()>,
    done_cv: std::sync::Condvar,
}

const _: () = assert!(std::mem::align_of::<MaskPoolShared>() >= 64);

// SAFETY: `batch_slot` is written strictly by `&mut MaskWorkerPool::execute`
// while `remaining == 0` and published atomically with `(generation, active_helpers)`
// via a `SeqCst` store to `dispatch_word`. A helper reads `batch_slot` only when
// a single `Acquire`/`SeqCst` load observes `gen != seen_gen && helper_id < active`,
// and `MaskBatchGuard::drop` blocks until every participating helper finishes
// and decrements `remaining` with `SeqCst`. Every other field is atomic or
// mutex-protected.
unsafe impl Sync for MaskPoolShared {}

struct MaskBatchGuard<'a> {
    shared: &'a MaskPoolShared,
}

impl Drop for MaskBatchGuard<'_> {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering;
        for _ in 0..MASK_CALLER_SPIN_ITERS {
            if self.shared.remaining.load(Ordering::Acquire) == 0 {
                return;
            }
            std::hint::spin_loop();
        }
        if self.shared.remaining.load(Ordering::Acquire) != 0 {
            let mut guard = self
                .shared
                .done_mu
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            self.shared.caller_sleeping.store(true, Ordering::SeqCst);
            while self.shared.remaining.load(Ordering::SeqCst) != 0 {
                guard = self
                    .shared
                    .done_cv
                    .wait(guard)
                    .unwrap_or_else(|e| e.into_inner());
            }
            self.shared.caller_sleeping.store(false, Ordering::Relaxed);
        }
    }
}

fn run_mask_worker_slice(
    batch: &MaskBatch,
    next_item: &std::sync::atomic::AtomicUsize,
    scratch: &mut Box<[u32]>,
    scratch_tail_ones_from: &mut usize,
) {
    use std::sync::atomic::Ordering;
    // SAFETY: `MaskBatchGuard` keeps `work`, `vocabulary`, `structured_vocab`,
    // and `tokenizer` alive until every helper returns and decrements
    // `remaining`.
    let (vocabulary, structured_vocab, tokenizer) =
        unsafe { (&*batch.vocab_ptr, &*batch.svocab_ptr, &*batch.tokenizer_ptr) };
    loop {
        let idx = next_item.fetch_add(1, Ordering::Relaxed);
        if idx >= batch.work_len {
            break;
        }
        // SAFETY: `idx < batch.work_len` and `next_item` was reset to 0 before
        // `dispatch_word` publication, so each atomic `fetch_add(1)` grants
        // exclusive mutable access to `batch.work_ptr.add(idx)` to one worker.
        let item = unsafe { &mut *batch.work_ptr.add(idx) };
        item.outcome = Some(compute_active_mask_row(
            &batch.layout,
            vocabulary,
            structured_vocab,
            tokenizer,
            item.row,
            item.limit,
            item.max_ext,
            &mut item.lane,
            item.drafts,
            &mut item.resident,
            &mut item.forced_ext,
            scratch,
            scratch_tail_ones_from,
        ));
    }
}

fn mask_helper_loop(
    helper_id: usize,
    initial_gen: u64,
    stride: usize,
    shared: Arc<MaskPoolShared>,
) {
    use std::sync::atomic::Ordering;
    let mut scratch = vec![u32::MAX; stride].into_boxed_slice();
    let mut scratch_tail_ones_from = 0usize;
    let mut seen_gen = initial_gen;
    loop {
        let mut spins = 0u32;
        let new_gen = loop {
            let (g, active) = unpack_mask_dispatch(shared.dispatch_word.load(Ordering::Acquire));
            if g != seen_gen {
                if helper_id < active {
                    break g;
                }
                seen_gen = g;
                spins = 0;
                continue;
            }
            if shared.shutdown.load(Ordering::Acquire) {
                return;
            }
            if spins < MASK_HELPER_SPIN_ITERS {
                spins += 1;
                std::hint::spin_loop();
                continue;
            }
            let mut guard = shared.wake_mu.lock().unwrap_or_else(|e| e.into_inner());
            shared.sleeping_helpers.fetch_add(1, Ordering::SeqCst);
            let parked = loop {
                let (g2, active2) =
                    unpack_mask_dispatch(shared.dispatch_word.load(Ordering::SeqCst));
                if g2 != seen_gen {
                    if helper_id < active2 {
                        break Some(g2);
                    }
                    seen_gen = g2;
                    continue;
                }
                if shared.shutdown.load(Ordering::SeqCst) {
                    break None;
                }
                guard = shared
                    .wake_cv
                    .wait(guard)
                    .unwrap_or_else(|e| e.into_inner());
            };
            shared.sleeping_helpers.fetch_sub(1, Ordering::Relaxed);
            drop(guard);
            match parked {
                Some(g2) => break g2,
                None => return,
            }
        };
        seen_gen = new_gen;
        // SAFETY: `helper_id < active` was observed from the same atomic load
        // that observed `new_gen != seen_gen`; `batch_slot` stays valid and
        // immutable until this helper decrements `remaining`.
        let batch = unsafe { (*shared.batch_slot.get()).assume_init_read() };
        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            run_mask_worker_slice(
                &batch,
                &shared.next_item,
                &mut scratch,
                &mut scratch_tail_ones_from,
            );
        }))
        .is_err()
        {
            shared.panicked.store(true, Ordering::Release);
        }
        if shared.remaining.fetch_sub(1, Ordering::SeqCst) == 1
            && shared.caller_sleeping.load(Ordering::SeqCst)
        {
            let _done = shared.done_mu.lock().unwrap_or_else(|e| e.into_inner());
            shared.done_cv.notify_one();
        }
    }
}

struct MaskWorkerPool {
    shared: Arc<MaskPoolShared>,
    threads: Vec<std::thread::JoinHandle<()>>,
    generation: u64,
}

impl MaskWorkerPool {
    fn new(helpers: usize, stride: usize) -> Self {
        use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize};
        let shared = Arc::new(MaskPoolShared {
            dispatch_word: CachePadded(AtomicU64::new(0)),
            next_item: CachePadded(AtomicUsize::new(0)),
            remaining: CachePadded(AtomicUsize::new(0)),
            batch_slot: CachePadded(std::cell::UnsafeCell::new(std::mem::MaybeUninit::uninit())),
            shutdown: AtomicBool::new(false),
            sleeping_helpers: AtomicUsize::new(0),
            caller_sleeping: AtomicBool::new(false),
            panicked: AtomicBool::new(false),
            wake_mu: std::sync::Mutex::new(()),
            wake_cv: std::sync::Condvar::new(),
            done_mu: std::sync::Mutex::new(()),
            done_cv: std::sync::Condvar::new(),
        });
        let mut pool = Self {
            shared,
            threads: Vec::with_capacity(helpers),
            generation: 0,
        };
        pool.ensure_helpers(helpers, stride);
        pool
    }

    fn ensure_helpers(&mut self, needed: usize, stride: usize) {
        let needed = needed.min(PARALLEL_MASK_MAX_WORKERS.saturating_sub(1));
        while self.threads.len() < needed {
            let helper_id = self.threads.len();
            let initial_gen = self.generation;
            let shared = Arc::clone(&self.shared);
            let handle = std::thread::Builder::new()
                .name(format!("ember-mask-{helper_id}"))
                .spawn(move || mask_helper_loop(helper_id, initial_gen, stride, shared))
                .expect("spawning persistent DSML mask helper");
            self.threads.push(handle);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn execute(
        &mut self,
        work: &mut [ActiveWork<'_>],
        layout: Layout,
        vocabulary: &Vocabulary,
        structured_vocab: &StructuredVocab,
        tokenizer: &ember_core::Tokenizer,
        caller_scratch: &mut Box<[u32]>,
        caller_tail_ones_from: &mut usize,
        workers: usize,
    ) {
        use std::sync::atomic::Ordering;
        let active_helpers = workers.saturating_sub(1).min(self.threads.len());
        // SAFETY: erasing only the lifetime of `ActiveWork<'_>` to `'static`
        // for `MaskBatch`; `MaskBatchGuard` guarantees every helper exits
        // `run_mask_worker_slice` before `execute` returns or unwinds.
        let work_ptr = work.as_mut_ptr().cast::<ActiveWork<'static>>();
        let batch = MaskBatch {
            work_ptr,
            work_len: work.len(),
            layout,
            vocab_ptr: vocabulary as *const Vocabulary,
            svocab_ptr: structured_vocab as *const StructuredVocab,
            tokenizer_ptr: tokenizer as *const ember_core::Tokenizer,
        };
        self.shared.next_item.store(0, Ordering::Relaxed);
        if active_helpers == 0 {
            run_mask_worker_slice(
                &batch,
                &self.shared.next_item,
                caller_scratch,
                caller_tail_ones_from,
            );
            return;
        }
        self.shared.panicked.store(false, Ordering::Relaxed);
        // SAFETY: `&mut self` and the previous `MaskBatchGuard` guarantee
        // `remaining == 0` so no helper reads `batch_slot` until `dispatch_word`
        // advances below.
        unsafe {
            (*self.shared.batch_slot.get()).write(batch);
        }
        self.shared
            .remaining
            .store(active_helpers, Ordering::Release);
        self.generation = self.generation.wrapping_add(1) & MASK_DISPATCH_GEN_MASK;
        self.shared.dispatch_word.store(
            pack_mask_dispatch(self.generation, active_helpers),
            Ordering::SeqCst,
        );
        if self.shared.sleeping_helpers.load(Ordering::SeqCst) != 0 {
            let _wake = self
                .shared
                .wake_mu
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if self.threads.len() == 1 {
                self.shared.wake_cv.notify_one();
            } else {
                self.shared.wake_cv.notify_all();
            }
        }
        let guard = MaskBatchGuard {
            shared: &self.shared,
        };
        run_mask_worker_slice(
            &batch,
            &self.shared.next_item,
            caller_scratch,
            caller_tail_ones_from,
        );
        drop(guard);
        assert!(
            !self.shared.panicked.load(Ordering::Acquire),
            "DSML mask helper thread panicked"
        );
    }
}

impl Drop for MaskWorkerPool {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering;
        self.shared.shutdown.store(true, Ordering::SeqCst);
        {
            let _wake = self
                .shared
                .wake_mu
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            self.shared.wake_cv.notify_all();
        }
        for handle in self.threads.drain(..) {
            let _ = handle.join();
        }
    }
}

/// Pure per-row DSML mask computation + shadow diff for one active, caught-up
/// lane. Recycles `ResidentRow::Words`'s backing buffer into `scratch` via
/// `std::mem::swap` and tracks `tail_ones_from` so clamped verify widths skip
/// filling and scanning the neutral `u32::MAX` tail.
#[allow(clippy::too_many_arguments)]
fn compute_active_mask_row(
    layout: &Layout,
    vocabulary: &Vocabulary,
    structured_vocab: &StructuredVocab,
    tokenizer: &ember_core::Tokenizer,
    row: usize,
    limit: usize,
    max_ext: usize,
    lane: &mut ActiveLane<'_>,
    drafts: &[u32],
    resident: &mut ResidentRow,
    out_forced: &mut ForcedDraftExtension,
    scratch: &mut Box<[u32]>,
    scratch_tail_ones_from: &mut usize,
) -> Result<Option<(usize, u64, RowUpload)>> {
    let stride = scratch.len();
    let eff_max_ext = max_ext.min(layout.width.saturating_sub(limit));
    let mut len = limit * layout.words;
    *out_forced = ForcedDraftExtension::default();
    let masks = if lane.as_ref().is_unconditionally_unconstrained(limit) {
        DraftMaskRows::AllOnes
    } else if eff_max_ext > 0 {
        let max_len = (limit + eff_max_ext) * layout.words;
        *scratch_tail_ones_from = (*scratch_tail_ones_from).max(max_len);
        let (rows, ext) = lane
            .prepare_draft_masks_with_forced_ext(
                vocabulary,
                tokenizer,
                structured_vocab,
                drafts,
                eff_max_ext,
                &mut scratch[..max_len],
                layout.words,
            )
            .with_context(|| format!("packed mask row {row}"))?;
        len = (limit + ext.tokens.len()) * layout.words;
        *out_forced = ext;
        rows
    } else {
        *scratch_tail_ones_from = (*scratch_tail_ones_from).max(len);
        lane.prepare_draft_masks(
            vocabulary,
            tokenizer,
            structured_vocab,
            drafts,
            &mut scratch[..len],
            layout.words,
        )
        .with_context(|| format!("packed mask row {row}"))?
    };

    if masks == DraftMaskRows::AllOnes {
        let changed = match resident {
            ResidentRow::AllOnes => return Ok(None),
            ResidentRow::Unknown => Some(0..stride),
            ResidentRow::Words {
                bits,
                tail_ones_from,
                ..
            } => {
                let bound = (*tail_ones_from).min(stride);
                super::wave_upload::simd_diff::changed_words_vs_fill_u32(&bits[..bound], u32::MAX)
            }
        };
        let upload = if let Some(changed) = changed {
            let start = row
                .checked_mul(stride)
                .and_then(|offset| offset.checked_add(changed.start))
                .and_then(|offset| offset.checked_mul(4))
                .context("packed mask offset overflow")?;
            let va = layout
                .mask_va
                .checked_add(start as u64)
                .context("packed mask address overflow")?;
            Some((start, va, RowUpload::AllOnes(changed)))
        } else {
            None
        };
        *resident = ResidentRow::AllOnes;
        return Ok(upload);
    }

    let lane_ref = lane.as_ref();
    let stops_only = if let DraftMaskRows::StopsOnly(n) = masks {
        let eff_n = effective_stops_only_rows(layout, lane_ref, limit, n);
        if let Some(range) = resident.resize_stop_window(eff_n, &lane_ref.stop_ids, layout.words) {
            if range.is_empty() {
                return Ok(None);
            }
            let start = (row * stride + range.start) * 4;
            let va = layout
                .mask_va
                .checked_add(start as u64)
                .context("packed mask address overflow")?;
            return Ok(Some((start, va, RowUpload::Resident(range))));
        }
        len = len.max(eff_n * layout.words);
        *scratch_tail_ones_from = (*scratch_tail_ones_from).max(len);
        DraftMaskRows::StopsOnly(eff_n).materialize(
            &mut scratch[..len],
            layout.words,
            &lane_ref.stop_ids,
        );
        Some((eff_n, Arc::clone(&lane_ref.stop_ids)))
    } else {
        None
    };
    if len < *scratch_tail_ones_from {
        scratch[len..*scratch_tail_ones_from].fill(u32::MAX);
    }
    *scratch_tail_ones_from = len;
    let changed = match resident {
        ResidentRow::Unknown => Some(0..stride),
        ResidentRow::AllOnes => {
            let bound = stops_only
                .as_ref()
                .map_or(len, |(n, _)| (n.saturating_mul(layout.words)).min(len));
            super::wave_upload::simd_diff::changed_words_vs_fill_u32(&scratch[..bound], u32::MAX)
        }
        ResidentRow::Words {
            bits,
            tail_ones_from,
            ..
        } => {
            let bound = len.max(*tail_ones_from).min(stride);
            changed_words(&bits[..bound], &scratch[..bound])
        }
    };
    let Some(changed) = changed else {
        if let ResidentRow::Words {
            stops_only: previous,
            ..
        } = resident
        {
            *previous = stops_only;
        }
        return Ok(None);
    };
    let start = row
        .checked_mul(stride)
        .and_then(|offset| offset.checked_add(changed.start))
        .and_then(|offset| offset.checked_mul(4))
        .context("packed mask offset overflow")?;
    let va = layout
        .mask_va
        .checked_add(start as u64)
        .context("packed mask address overflow")?;
    match resident {
        ResidentRow::Words {
            bits,
            stops_only: previous,
            tail_ones_from,
        } => {
            std::mem::swap(bits, scratch);
            std::mem::swap(tail_ones_from, scratch_tail_ones_from);
            *previous = stops_only;
        }
        slot => {
            *slot = ResidentRow::Words {
                bits: scratch.clone(),
                stops_only,
                tail_ones_from: len,
            };
        }
    }
    Ok(Some((start, va, RowUpload::Resident(changed))))
}

fn overlay_prefill_row(
    writes: &mut Vec<ember_core::FrameWrite>,
    launch: usize,
    slot: usize,
    row: &[u32],
    admission: bool,
    sampling: bool,
) {
    let mut overlay = |write: ember_core::FrameWrite| {
        if let Some(old) = writes.iter_mut().rev().find(|old| {
            old.launch == launch
                && old.buffer == write.buffer
                && old.offset == write.offset
                && old.len == write.len
        }) {
            *old = write;
        } else {
            // The original can span the whole padded plane. Preserve its other
            // rows: the prefill uploader keeps overlapping writes in frame order.
            writes.push(write);
        }
    };
    if admission {
        overlay(crate::grammar_serve::admission_mask_write(
            launch,
            0,
            row.len(),
            row,
        ));
        overlay(crate::grammar_serve::admission_enabled_write(
            launch, 0, true,
        ));
    }
    if sampling {
        overlay(crate::grammar_serve::mask_write(
            launch,
            slot,
            row.len(),
            row,
        ));
    }
}

#[inline]
fn changed_words(previous: &[u32], next: &[u32]) -> Option<std::ops::Range<usize>> {
    super::wave_upload::simd_diff::changed_words_u32(previous, next)
}

mod width_one_direct;

#[cfg(test)]
mod sa_mask_tests {
    use super::*;

    fn dsml_tokenizer_and_config() -> (Arc<ember_core::Tokenizer>, ParserConfig) {
        let tokenizer = ember_core::Tokenizer::from_json(
            r#"{"model":{"type":"BPE","vocab":{"<":0,"ĠinvokeĠname='run'>":1,"</":2,"Ġinvoke>":3,"Ġcalls>":4,"x":5}},"added_tokens":[{"id":6,"content":"｜DSML｜","special":false}]}"#.as_bytes(),
        )
        .unwrap();
        let mut config = ParserConfig::new(NativeToolFormat::Dsml {
            tag_separator: " ".into(),
        });
        config.starts_in_tool_calls = true;
        config.declared_tools = Some(vec!["run".into()]);
        (Arc::new(tokenizer), config)
    }

    #[test]
    fn sa_extended_layout_allows_width_above_depth_neutralizes_full_stride_and_refuses_constrained_overread(
    ) {
        let (tok, cfg) = dsml_tokenizer_and_config();
        let layout = Layout {
            drafts_va: 0x1000,
            mask_va: 0x4000,
            batch: 2,
            depth: 5,
            width: 16,
            words: 1,
        };
        let mut masks = PackedMasks::new(layout, Arc::clone(&tok))
            .expect("SA-extended layout (width=16, depth=5) must be accepted");
        assert_eq!(masks.state.all_ones.len(), 16);

        // Neutral row neutralizes the entire 16-column stride (not only depth + 1 = 6).
        let mut uploaded_len = 0usize;
        masks
            .state
            .publish_ready_with(
                0,
                16,
                None,
                |_, _, _| panic!("neutral row must not read packed_grammar_drafts"),
                |_off, _va, words| {
                    uploaded_len += words.len();
                    assert!(words.iter().all(|&w| w == u32::MAX));
                    Ok(())
                },
            )
            .expect("neutral row succeeds at width 16");
        assert_eq!(uploaded_len, 16);

        // Constrained row with `limit > depth + 1` fails closed before reading `packed_grammar_drafts`.
        let constrained = MaskLane::new(&cfg, false, &[5], &[vec![3]]).expect("DSML lane builds");
        assert!(
            !constrained.is_unconditionally_unconstrained(7),
            "DSML lane started inside tool_calls must be constrained"
        );
        let err = masks
            .state
            .publish_ready_with(
                1,
                7,
                Some(ActiveLane::Shared(&constrained)),
                |_, _, _| panic!("over-depth constrained row must fail before reading drafts"),
                |_, _, _| Ok(()),
            )
            .unwrap_err();
        assert!(
            err.to_string().contains("exceeds signed draft depth 5"),
            "unexpected error: {err}"
        );
        let par_err = masks
            .state
            .gather_parallel_draft_row(1, 7, &None, &mut |_, _, _| {
                panic!("over-depth parallel row must fail before reading drafts")
            })
            .unwrap_err();
        assert!(
            par_err.to_string().contains("exceeds signed draft depth 5"),
            "unexpected parallel error: {par_err}"
        );

        // Layout with `width < depth + 1` is still rejected.
        let bad = Layout { width: 5, ..layout };
        assert!(PackedMasks::new(bad, tok).is_err());
    }

    #[test]
    fn mask_pool_shared_isolates_contended_atomics_on_separate_cache_lines() {
        let d = std::mem::offset_of!(MaskPoolShared, dispatch_word);
        let n = std::mem::offset_of!(MaskPoolShared, next_item);
        let r = std::mem::offset_of!(MaskPoolShared, remaining);
        let b = std::mem::offset_of!(MaskPoolShared, batch_slot);
        let s = std::mem::offset_of!(MaskPoolShared, shutdown);
        assert!(n.abs_diff(d) >= 64);
        assert!(r.abs_diff(n) >= 64);
        assert!(b.abs_diff(r) >= 64);
        assert!(s.abs_diff(b) >= 64);
    }
}

#[cfg(test)]
mod c512_tests;
#[cfg(test)]
mod narrow_tests;
#[cfg(test)]
mod reasoning_tests;
#[cfg(test)]
mod tests;
