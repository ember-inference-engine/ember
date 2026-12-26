//! Live two-phase split Prompt+Self Suffix Automaton (SA) tail runtime
//! (`packed-proposal{B}x{D+1}-drafts{D}` -> mapped-host `packed_grammar_drafts`
//! -> `LaneSuffixTable` + `plan_phase2_sa_extensions` -> async H2D staging of
//! `sa_extension_drafts`, `sa_extension_lengths`, `speculative_prefix_limits`
//! -> `packed-verify{B}x{D+1+E}-drafts{D}-tokens{P}`).
//!
//! Pure `Send + Clone + Debug` state with `0` `unsafe` blocks: device reads and
//! H2D copies are injected by the caller (`split_stage.rs` / `narrow_split.rs`)
//! so every invariant (KV-page ceiling clamping, DSML mask exclusion, slot
//! generation isolation, H2D payload layout, dirty-length zeroing, and
//! post-commit SA hazard feedback) is directly testable on CPU.
//!
//! **Manifest-driven activation (0 new env vars / 0 new CLI flags):** On every
//! legacy / non-SA package (`sa_extension_depth == 0`, `sa_extension == None`),
//! every entrypoint is an O(1) no-op with zero heap allocations, zero CUDA
//! calls, and zero `/metrics` changes. On signed SA-extended packages
//! (`--sa-extension-depth > 0`), SA tail extension activates automatically
//! using the package's signed extension depth.

use anyhow::Result;
use ember_core::{SaHazardRegime, SA_IMMEDIATE_RECENCY_TOKENS, SUFFIX_AGREE_SINGLE};

#[cfg(test)]
use crate::dp_ep_spec_policy::hybrid::Phase2HybridPlan;
use crate::dp_ep_spec_policy::hybrid::{
    BatchSaLaneQuery, HybridSpecConfig, LaneSuffixTable, INLINE_HYBRID_LANES, SA_HAZARD_MAX,
    SA_HAZARD_MIN,
};
use crate::mtp_serve::split_depth::{sanitized_conf, SplitDepthController, SplitLaneInput};
use crate::mtp_serve::NamedSpecGraph;
#[cfg(test)]
use crate::mtp_serve::RoundPlan;
use crate::prefix_cache::CacheSalt;
use crate::session::sa_extension::SaExtensionBuffers;

mod direct_pack;
mod waterfill;
mod wide_stage;
use self::waterfill::unified_causal_waterfill;

#[cfg(test)]
mod consistency_tests;

/// Policy parameters for Prompt+Self SA tail extension (manifest-driven;
/// zero runtime env vars or CLI switches).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SaTailConfig {
    /// Whether SA tail staging is enabled on SA-extended packages (`true` in
    /// production; configurable in unit tests).
    pub(crate) enabled: bool,
    /// Minimum suffix match length (`ember_core::DEFAULT_MIN_MATCH_LEN` = 3).
    pub(crate) min_match_len: usize,
    /// Optional cap on SA extension tokens per lane (`0` = use package's full
    /// signed `sa_extension_depth`).
    pub(crate) max_ext_override: usize,
}

impl Default for SaTailConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            min_match_len: ember_core::DEFAULT_MIN_MATCH_LEN,
            max_ext_override: 0,
        }
    }
}

impl SaTailConfig {
    #[cfg(test)]
    pub(crate) fn for_test(enabled: bool) -> Self {
        Self {
            enabled,
            min_match_len: ember_core::DEFAULT_MIN_MATCH_LEN,
            max_ext_override: 0,
        }
    }

    #[inline]
    pub(crate) fn effective_ext_depth(&self, pkg_sa_ext: usize) -> usize {
        if !self.enabled || pkg_sa_ext == 0 {
            return 0;
        }
        if self.max_ext_override > 0 {
            pkg_sa_ext.min(self.max_ext_override)
        } else {
            pkg_sa_ext
        }
    }
}

/// Exact DSML sampling-mask policy governing SA tail eligibility and token
/// filtering for one lane during a split speculative round.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SaMaskPolicy<'a> {
    /// No active DSML mask (unmasked or retired): any in-vocab token is legal.
    Unmasked,
    /// Active DSML mask outside an open frame (`plain_drafts_unconstrained()`):
    /// every target row stays `AllOnes` iff no Phase-1 draft or SA token is
    /// `VisibleAdded`.
    AllOnesPlain,
    /// Active DSML mask inside `Mode::DsmlValue` (`dsml_value_sa_byte_headroom`):
    /// every target row (`0..layout.width`) stays `StopsOnly` iff every Phase-1
    /// draft and SA token is plain non-stop, non-added UTF-8 whose cumulative
    /// byte length stays within `max_extra_bytes`.
    DsmlValueStopsOnly {
        max_extra_bytes: usize,
        stop_ids: &'a [u32],
    },
    /// Active constrained DSML state (e.g. tag header/name/attributes or parser
    /// not caught up): SA extension disabled for this lane.
    Forbidden,
}

/// Per-token lexical class needed for DSML-safe SA filtering.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SaTokenClass {
    /// Ordinary non-added complete UTF-8 token with exact byte length.
    PlainUtf8(usize),
    /// Non-visible-added token that is not plain complete UTF-8 (e.g. partial
    /// UTF-8 byte fallback or invisible added control token): allowed under
    /// `AllOnesPlain`, forbidden under `DsmlValueStopsOnly`.
    OtherPlain,
    /// Visible added special token (e.g. `｜DSML｜`): forbidden under both
    /// `AllOnesPlain` and `DsmlValueStopsOnly`.
    VisibleAdded,
}

impl SaTokenClass {
    #[inline]
    pub(crate) fn classify(tokenizer: &ember_core::Tokenizer, id: u32) -> Self {
        if tokenizer.is_visible_added(id) {
            Self::VisibleAdded
        } else if !tokenizer.is_added(id) {
            match tokenizer.visible_plain_utf8(id) {
                Some(text) => Self::PlainUtf8(text.len()),
                None => Self::OtherPlain,
            }
        } else {
            Self::OtherPlain
        }
    }
}

impl SaMaskPolicy<'_> {
    #[inline]
    pub(crate) const fn allows_sa(self) -> bool {
        !matches!(self, Self::Forbidden)
    }

    #[inline]
    pub(crate) const fn hazard_regime(self) -> SaHazardRegime {
        match self {
            Self::DsmlValueStopsOnly { .. } => SaHazardRegime::DsmlValue,
            Self::Unmasked | Self::AllOnesPlain | Self::Forbidden => SaHazardRegime::Prose,
        }
    }

    /// Validate Phase-1 `prop_drafts` against this mask policy and return the
    /// remaining byte budget for SA tail tokens (`None` if `prop_drafts`
    /// disallows SA extension).
    #[inline]
    pub(crate) fn validate_prop_drafts(
        self,
        prop_drafts: &[u32],
        classify: &impl Fn(u32) -> SaTokenClass,
    ) -> Option<usize> {
        match self {
            Self::Forbidden => None,
            Self::Unmasked => Some(usize::MAX),
            Self::AllOnesPlain => {
                if prop_drafts
                    .iter()
                    .any(|&tok| classify(tok) == SaTokenClass::VisibleAdded)
                {
                    None
                } else {
                    Some(usize::MAX)
                }
            }
            Self::DsmlValueStopsOnly {
                max_extra_bytes,
                stop_ids,
            } => {
                let mut rem = max_extra_bytes;
                for &tok in prop_drafts {
                    if stop_ids.contains(&tok) {
                        return None;
                    }
                    match classify(tok) {
                        SaTokenClass::PlainUtf8(len) if len <= rem => rem -= len,
                        _ => return None,
                    }
                }
                Some(rem)
            }
        }
    }

    /// Return the maximal prefix length of `sa_tokens` permitted under this
    /// mask policy given `rem_bytes` remaining after `prop_drafts`.
    #[inline]
    pub(crate) fn allowed_sa_prefix(
        self,
        rem_bytes: usize,
        sa_tokens: &[u32],
        classify: &impl Fn(u32) -> SaTokenClass,
    ) -> usize {
        match self {
            Self::Unmasked => sa_tokens.len(),
            Self::Forbidden => 0,
            Self::AllOnesPlain => sa_tokens
                .iter()
                .position(|&tok| classify(tok) == SaTokenClass::VisibleAdded)
                .unwrap_or(sa_tokens.len()),
            Self::DsmlValueStopsOnly { stop_ids, .. } => {
                let mut rem = rem_bytes;
                for (idx, &tok) in sa_tokens.iter().enumerate() {
                    if stop_ids.contains(&tok) {
                        return idx;
                    }
                    match classify(tok) {
                        SaTokenClass::PlainUtf8(len) if len <= rem => rem -= len,
                        _ => return idx,
                    }
                }
                sa_tokens.len()
            }
        }
    }
}

/// Borrowed per-submitted-lane view for midpoint SA preview and Phase-2 staging.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SaLaneView<'a> {
    pub(crate) slot: usize,
    pub(crate) generation: u64,
    pub(crate) prompt_ids: &'a [u32],
    pub(crate) out_ids: &'a [u32],
    /// Phase-1 staged proposal prefix limit (`1..=prop_width`).
    pub(crate) base_ceiling: usize,
    /// Hard legal Phase-2 ceiling bounded by budget, context, leased KV pages,
    /// width-one pins, and `verify_width`.
    pub(crate) legal_phase2_ceiling: usize,
    /// Active DSML sampling-mask policy governing SA eligibility and filtering.
    pub(crate) mask_policy: SaMaskPolicy<'a>,
}

/// Borrowed post-commit lane outcome for [`SaTailRuntime::observe_commit`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct SaCommitLane<'a> {
    pub(crate) slot: usize,
    pub(crate) generation: u64,
    pub(crate) submission_row: Option<usize>,
    pub(crate) prompt_ids: &'a [u32],
    pub(crate) out_ids: &'a [u32],
    /// Device-verified draft extent (`survival_extent(record.offered, accepted, rejected)`),
    /// bounding actual GPU-verified SA tail positions so unverified/clamped rows
    /// or clean EOS exits never inject phantom rejections into `SuffixHazardEstimator`.
    pub(crate) verified_drafts: usize,
    pub(crate) accepted: usize,
    pub(crate) committed: bool,
    pub(crate) finished_or_refused: bool,
}

/// Per-lane SA tracking retained between Phase-2 staging and completion commit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PendingSaLane {
    slot: usize,
    generation: u64,
    dspark_offered: usize,
    sa_offered: usize,
    match_len: u16,
    agree_len: u8,
    near_recency: bool,
    regime: SaHazardRegime,
}

/// Per-round summary returned by [`SaTailRuntime::observe_commit`] for
/// Prometheus/JSON counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SaCommitStats {
    pub(crate) rounds: u64,
    pub(crate) triggered_lanes: u64,
    pub(crate) draft_tokens: u64,
    pub(crate) accepted_tokens: u64,
    pub(crate) h2d_bytes: u64,
}

/// Phase-1 midpoint preview built once after `packed-proposal` finishes and
/// reused for both causal verifier selection (`SplitDepthController` /
/// `DpEpSplitWorldController`) and Phase-2 SA staging.
#[derive(Clone, Debug, Default)]
pub(crate) struct SaMidpointPreview {
    /// Proposal learned DSpark draft depth (`D`).
    pub(crate) prop_depth: usize,
    /// Package SA tail extension depth (`E`).
    pub(crate) sa_ext_depth: usize,
    /// Effective SA extension depth (`sa_ext_depth`, or bounded in tests).
    pub(crate) effective_ext: usize,
    /// Per-submitted-row physical request slot ID.
    pub(crate) slots: Vec<usize>,
    /// Per-submitted-row request generation.
    pub(crate) generations: Vec<u64>,
    /// Per-submitted-row Phase-1 staged proposal prefix limit (`1..=prop_width`).
    pub(crate) base_ceilings: Vec<usize>,
    /// Flat `[submitted.len(), prop_depth]` Phase-1 DSpark draft token IDs.
    pub(crate) dspark_drafts_u32: Vec<u32>,
    /// Per-submitted-row legal Phase-2 token ceiling.
    pub(crate) phase2_ceilings: Vec<usize>,
    /// Per-submitted-row DSpark geometric hazard `h_d = (prod c_i)^(1/D)`.
    pub(crate) dspark_hazards: Vec<f64>,
    /// Per-submitted-row whether SA tail is allowed.
    pub(crate) sa_eligible: Vec<bool>,
    /// Per-submitted-row augmented ceiling (`base_ceiling + sa_cand_len`) for
    /// causal verifier rung selection.
    pub(crate) preview_ceilings: Vec<usize>,
    /// Flat storage of per-submitted-row augmented confidence slices
    /// (`[dspark_conf[0..D], sa_hazard_step_0, ...]`).
    pub(crate) preview_conf_flat: Vec<f32>,
    /// Per-submitted-row `(start, len)` into `preview_conf_flat`.
    pub(crate) preview_conf_spans: Vec<(usize, usize)>,
    /// Flat storage of midpoint-queried SA candidate tokens per submitted row,
    /// reused directly in Phase-2 waterfill without re-querying the automaton.
    pub(crate) sa_tokens_flat: Vec<u32>,
    /// Per-submitted-row `(start, len)` into `sa_tokens_flat`.
    pub(crate) sa_token_spans: Vec<(usize, usize)>,
    /// Per-submitted-row calibrated historical consistent SA hazard (`h_sa`).
    pub(crate) sa_hazards: Vec<f64>,
    /// Per-submitted-row calibrated post-divergence SA hazard (`h_div`).
    pub(crate) sa_diverged_hazards: Vec<f64>,
    /// Per-submitted-row continuation agreement length (`0..=cand_len` or
    /// [`SUFFIX_AGREE_SINGLE`]).
    pub(crate) sa_agree_lens: Vec<u8>,
    /// Per-submitted-row matched suffix length (`0` when no SA candidate matched).
    pub(crate) sa_match_lens: Vec<u16>,
    /// Per-submitted-row SA hazard calibration regime (`Prose` vs `DsmlValue`).
    pub(crate) sa_regimes: Vec<SaHazardRegime>,
    /// Per-submitted-row whether matched occurrence lies within immediate
    /// recency (`recency_distance <= SA_IMMEDIATE_RECENCY_TOKENS`).
    pub(crate) sa_near_recency: Vec<bool>,
    /// True if at least one submitted row matched >= 1 SA tail token.
    pub(crate) any_sa_candidate: bool,
    /// True if `preview_conf_flat` carries live Phase-1 DSpark confidences
    /// (`conf_matrix.is_some()`), enabling strictly-causal unified two-regime
    /// waterfill across DSpark and SA tail budgets.
    pub(crate) have_confidence: bool,
    /// Per-submitted-row interactive QoS flag (`RequestPriority::Interactive`).
    pub(crate) is_interactive: Vec<bool>,
    /// Per-submitted-row deterministic grammar-forced extension length (`0..=E`).
    pub(crate) grammar_forced_lens: Vec<u8>,
    /// True if at least one submitted row carries interactive QoS priority.
    pub(crate) any_interactive: bool,
    /// True if at least one submitted row carries grammar-forced extension tokens.
    pub(crate) any_grammar_forced: bool,
}

impl SaMidpointPreview {
    /// Cached SA candidate tokens for compact submission row `sub_row`.
    #[inline]
    pub(crate) fn sa_tokens(&self, sub_row: usize) -> &[u32] {
        let Some(&(start, len)) = self.sa_token_spans.get(sub_row) else {
            return &[];
        };
        self.sa_tokens_flat.get(start..start + len).unwrap_or(&[])
    }
    /// Slice Phase-1 DSpark draft tokens for compact submission row `sub_row`.
    #[inline]
    pub(crate) fn dspark_drafts(&self, sub_row: usize) -> &[u32] {
        let start = sub_row * self.prop_depth;
        let end = start + self.prop_depth;
        self.dspark_drafts_u32.get(start..end).unwrap_or(&[])
    }

    /// Augmented `(ceiling, confidence)` for compact submission row `sub_row`
    /// when scoring SA-extended verifier rungs in [`SplitDepthController`].
    #[inline]
    pub(crate) fn split_lane_override(&self, sub_row: usize) -> Option<(usize, &[f32])> {
        let ceiling = *self.preview_ceilings.get(sub_row)?;
        let &(start, len) = self.preview_conf_spans.get(sub_row)?;
        let conf = self.preview_conf_flat.get(start..start + len)?;
        Some((ceiling, conf))
    }

    /// Per-position SA hazard for compact submission row `sub_row` at 0-based
    /// SA offset `sa_step`: consistent hazard while `sa_step < agree_len`,
    /// diverged hazard at and beyond the branch point (`sa_step >= agree_len`).
    #[inline]
    pub(crate) fn sa_hazard_for_step(&self, sub_row: usize, sa_step: usize) -> f64 {
        let agree = self
            .sa_agree_lens
            .get(sub_row)
            .copied()
            .unwrap_or(SUFFIX_AGREE_SINGLE);
        if sa_step < usize::from(agree) {
            self.sa_hazards
                .get(sub_row)
                .copied()
                .unwrap_or(SA_HAZARD_MIN)
        } else {
            self.sa_diverged_hazards
                .get(sub_row)
                .copied()
                .unwrap_or(SA_HAZARD_MIN)
        }
    }

    pub(crate) fn clear(&mut self) {
        self.prop_depth = 0;
        self.sa_ext_depth = 0;
        self.effective_ext = 0;
        self.slots.clear();
        self.generations.clear();
        self.base_ceilings.clear();
        self.dspark_drafts_u32.clear();
        self.phase2_ceilings.clear();
        self.dspark_hazards.clear();
        self.sa_eligible.clear();
        self.preview_ceilings.clear();
        self.preview_conf_flat.clear();
        self.preview_conf_spans.clear();
        self.sa_tokens_flat.clear();
        self.sa_token_spans.clear();
        self.sa_hazards.clear();
        self.sa_diverged_hazards.clear();
        self.sa_agree_lens.clear();
        self.sa_match_lens.clear();
        self.sa_regimes.clear();
        self.sa_near_recency.clear();
        self.any_sa_candidate = false;
        self.have_confidence = false;
        self.is_interactive.clear();
        self.grammar_forced_lens.clear();
        self.any_interactive = false;
        self.any_grammar_forced = false;
    }
}

/// Pure-CPU computed Phase-2 staging payload returned by
/// [`SaTailRuntime::build_phase2_plan`].
#[cfg(test)]
#[derive(Clone, Debug)]
pub(crate) struct StagedSaPhase2 {
    pub(crate) plan: Phase2HybridPlan,
    /// Per-submitted-row updated `speculative_prefix_limits` (`len == submitted.len()`).
    pub(crate) updated_prefix_limits: Vec<i32>,
    /// Number of lanes whose SA extension length > 0.
    pub(crate) triggered_lanes: usize,
    /// Total SA tail tokens scheduled across the batch.
    pub(crate) total_sa_tokens: usize,
}

/// Per-rank live Prompt+Self SA tail runtime attached to
/// [`crate::mtp_serve::split_depth::SplitDepthController`].
#[derive(Clone, Debug)]
pub(crate) struct SaTailRuntime {
    config: SaTailConfig,
    table: LaneSuffixTable,
    /// Per-slot `(generation, synced_out_len)` for O(1) lazy automaton sync.
    synced_out_len: Vec<Option<(u64, usize)>>,
    /// Per-lane pending SA accounting from the most recent Phase-2 launch.
    pending_round: Vec<PendingSaLane>,
    /// Per-pending-row flag marking deterministic grammar-forced extension rows
    /// so `observe_commit` counts their accepted tokens without polluting
    /// heuristic `SuffixHazardEstimator` statistics.
    pending_grammar_forced: Vec<bool>,
    pending_triggered_lanes: u64,
    pending_draft_tokens: u64,
    pending_h2d_bytes: u64,
    pending_active: bool,
    /// Number of leading rows in device `sa_extension_lengths` that may hold
    /// non-zero values from a prior round (`0` = guaranteed all-zero on device).
    dirty_sa_rows: usize,
    /// Whether `sa_extension_lengths[0..max_batch]` has been cleared at least
    /// once on this rank (boot floor guarantees pre-poisoned device buffers are
    /// zeroed on first touch even when VMM/`--skip-upload` skipped boot clear).
    sa_lengths_boot_cleared: bool,
    /// Reusable mapped-host int32 readback scratch.
    pub(crate) drafts_i32_scratch: Vec<i32>,
    /// Reusable contiguous H2D byte pack buffer.
    h2d_pack_scratch: Vec<u8>,
    /// Reusable linear-time waterfill candidate buffer (`16 B/cand`, zero
    /// steady-state heap allocations on Wide SA rounds).
    pub(super) waterfill_scratch: Vec<waterfill::WaterfillCand>,
    /// Reusable scratch & output plan for High-C heterogeneous interactive QoS
    /// + grammar-forced waterfill (zero steady-state heap allocations).
    pub(super) high_c_burst_scratch: waterfill::high_c_burst::HighCBurstScratch,
    pub(super) high_c_burst_plan: waterfill::high_c_burst::HighCBurstPlan,
    /// Reusable Rank-0 Narrow SA midpoint preview buffer (eliminates 14
    /// per-round `Vec` alloc/drop pairs in `choose_and_agree_narrow_verifier_sa`).
    pub(crate) narrow_preview_scratch: SaMidpointPreview,
    /// Reusable Wide SA midpoint preview buffer (eliminates 14 per-round
    /// `Vec` alloc/drop pairs in `stage_and_run_split_wave`).
    pub(crate) wide_preview_scratch: SaMidpointPreview,
    /// Per-owned-row `(sub_row, match_len, agree_len, near_recency, regime)`
    /// captured during `extract_narrow_owned_sa_rows` for exact
    /// regime+4-class+recency post-commit feedback without widening cross-rank
    /// `NarrowSaOwnedRow` payloads with calibration metadata.
    narrow_owned_match_lens: Vec<(usize, u16, u8, bool, SaHazardRegime)>,
}

impl Default for SaTailRuntime {
    fn default() -> Self {
        Self::new(SaTailConfig::default())
    }
}

impl SaTailRuntime {
    pub(crate) fn new(config: SaTailConfig) -> Self {
        let hcfg = HybridSpecConfig {
            min_match_len: config.min_match_len,
            ..HybridSpecConfig::default()
        };
        Self {
            config,
            table: LaneSuffixTable::new(0, hcfg),
            synced_out_len: Vec::new(),
            pending_round: Vec::new(),
            pending_grammar_forced: Vec::new(),
            pending_triggered_lanes: 0,
            pending_draft_tokens: 0,
            pending_h2d_bytes: 0,
            pending_active: false,
            dirty_sa_rows: 0,
            sa_lengths_boot_cleared: false,
            drafts_i32_scratch: Vec::new(),
            h2d_pack_scratch: Vec::new(),
            waterfill_scratch: Vec::new(),
            high_c_burst_scratch: waterfill::high_c_burst::HighCBurstScratch::default(),
            high_c_burst_plan: waterfill::high_c_burst::HighCBurstPlan::default(),
            narrow_preview_scratch: SaMidpointPreview::default(),
            wide_preview_scratch: SaMidpointPreview::default(),
            narrow_owned_match_lens: Vec::new(),
        }
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn dirty_sa_rows(&self) -> usize {
        self.dirty_sa_rows
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn is_lane_synced(&self, slot: usize, generation: u64, out_len: usize) -> bool {
        matches!(
            self.synced_out_len.get(slot).and_then(|e| *e),
            Some((g, len)) if g == generation && len == out_len
        )
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn match_len_hazard(&self, match_len: usize) -> f64 {
        self.table.match_len_hazard(match_len)
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn match_len_hazard_in_regime(
        &self,
        regime: SaHazardRegime,
        match_len: usize,
    ) -> f64 {
        self.table.match_len_hazard_in_regime(regime, match_len)
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn consistent_hazard_in_regime(
        &self,
        regime: SaHazardRegime,
        match_len: usize,
        agree_len: u8,
    ) -> f64 {
        self.table
            .consistent_hazard_in_regime(regime, match_len, agree_len)
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn diverged_hazard_in_regime(&self, regime: SaHazardRegime) -> f64 {
        self.table.diverged_hazard_in_regime(regime)
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn immediate_diverged_hazard_in_regime(&self, regime: SaHazardRegime) -> f64 {
        self.table.immediate_diverged_hazard_in_regime(regime)
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn recency_multiplier_in_regime(
        &self,
        regime: SaHazardRegime,
        near_recency: bool,
    ) -> f64 {
        self.table
            .recency_multiplier_in_regime(regime, near_recency)
    }

    #[inline]
    pub(crate) fn is_pending(&self) -> bool {
        self.pending_active
    }

    /// Look up the staged `(dspark_offered, sa_offered)` draft counts for a
    /// committed lane `(submission_row, slot, generation)` before
    /// [`Self::observe_commit`] clears `pending_round`.
    #[inline]
    pub(crate) fn pending_lane_offers(
        &self,
        submission_row: Option<usize>,
        slot: usize,
        generation: u64,
    ) -> Option<(usize, usize)> {
        if !self.pending_active {
            return None;
        }
        submission_row
            .and_then(|sub_row| self.pending_round.get(sub_row).copied())
            .filter(|p| p.slot == slot && p.generation == generation)
            .map(|p| (p.dspark_offered, p.sa_offered))
    }

    /// True when SA tail extension should execute for a split wave targeting
    /// `sa_ext_depth` with validated device/mapped-host `buffers`.
    #[inline]
    pub(crate) fn is_active_for(
        &self,
        sa_ext_depth: usize,
        buffers: Option<SaExtensionBuffers>,
    ) -> bool {
        if self.config.effective_ext_depth(sa_ext_depth) == 0 {
            return false;
        }
        buffers.is_some_and(|b| b.ext_depth >= sa_ext_depth && b.ext_depth > 0 && b.prop_depth > 0)
    }

    /// Effective SA tail positions after both the runtime override and the
    /// hybrid ceiling (`MAX_HYBRID_TOTAL_DRAFTS - prop_depth`). Shared by the
    /// Narrow and Wide planners so a signed extension depth above the hybrid
    /// ceiling (e.g. `D=5, E=11`) never stages more drafts than the hybrid
    /// contract admits.
    #[inline]
    fn effective_tail_ext_depth(&self, prop_depth: usize, pkg_sa_ext: usize) -> usize {
        HybridSpecConfig {
            dspark_drafts: prop_depth,
            sa_tail_max_ext: self.config.effective_ext_depth(pkg_sa_ext),
            min_match_len: self.config.min_match_len,
            ..HybridSpecConfig::default()
        }
        .effective_tail_ext()
    }

    /// Enable or disable tenant-scoped cross-session [`ember_core::FleetCorpusSa`]
    /// fallback drafting and completion ingestion (disabled under `--deterministic`).
    pub(crate) fn set_fleet_corpus_enabled(&mut self, enabled: bool) {
        self.table.set_fleet_corpus_enabled(enabled);
    }

    /// Ingest a cleanly completed lane's committed output tokens into its
    /// tenant-isolated [`ember_core::FleetCorpusSa`] window (called strictly
    /// at clean retirement where `lane.done && lane.failure.is_none() && !lane.gone`).
    pub(crate) fn ingest_fleet_corpus_segment(
        &mut self,
        scope: Option<u64>,
        salt: Option<CacheSalt>,
        out_ids: &[u32],
    ) -> bool {
        self.table
            .ingest_fleet_corpus_segment_with_salt(scope, salt, out_ids)
    }

    /// Purge every [`ember_core::FleetCorpusSa`] window belonging to `salt`
    /// (invoked on `DELETE /v1/sessions/{id}`).
    pub(crate) fn purge_fleet_corpus_for_salt(&mut self, salt: Option<CacheSalt>) -> usize {
        self.table.purge_fleet_corpus_for_salt(salt)
    }

    #[cfg(test)]
    pub(crate) fn set_pending_for_test_empty(
        &mut self,
        slot: usize,
        generation: u64,
        dspark_offered: usize,
    ) {
        self.pending_round.clear();
        self.pending_round.push(PendingSaLane {
            slot,
            generation,
            dspark_offered,
            sa_offered: 0,
            match_len: 0,
            agree_len: SUFFIX_AGREE_SINGLE,
            near_recency: false,
            regime: SaHazardRegime::Prose,
        });
        self.pending_triggered_lanes = 0;
        self.pending_draft_tokens = 0;
        self.pending_h2d_bytes = 0;
        self.pending_active = true;
    }

    /// Lazily seed or catch up `(slot, generation)`'s `PromptSelfSuffixAutomaton`
    /// from its committed prompt (`prompt_ids`) and committed output (`out_ids`)
    /// while preserving any previously attached tenant fleet scope.
    pub(crate) fn sync_lane(
        &mut self,
        slot: usize,
        generation: u64,
        prompt_ids: &[u32],
        out_ids: &[u32],
    ) {
        if slot >= self.synced_out_len.len() {
            self.synced_out_len.resize(slot + 1, None);
        }
        match self.synced_out_len[slot] {
            Some((gen_prev, out_prev)) if gen_prev == generation && out_prev <= out_ids.len() => {
                if out_ids.len() > out_prev {
                    self.table
                        .extend_tokens(slot, generation, &out_ids[out_prev..]);
                    self.synced_out_len[slot] = Some((generation, out_ids.len()));
                }
            }
            _ => {
                // Fail closed: unscoped sync never attaches a lane to any
                // shared FleetCorpusSa scope (callers proving tenant isolation
                // must use `sync_lane_scoped`).
                self.table
                    .seed_prompt_with_scope(slot, generation, prompt_ids, None);
                if !out_ids.is_empty() {
                    self.table.extend_tokens(slot, generation, out_ids);
                }
                self.synced_out_len[slot] = Some((generation, out_ids.len()));
            }
        }
    }

    /// Tenant-scoped variant of [`Self::sync_lane`] attaching `fleet_scope` for
    /// cross-session [`ember_core::FleetCorpusSa`] isolation.
    pub(crate) fn sync_lane_scoped(
        &mut self,
        slot: usize,
        generation: u64,
        prompt_ids: &[u32],
        out_ids: &[u32],
        fleet_scope: Option<u64>,
    ) {
        if slot >= self.synced_out_len.len() {
            self.synced_out_len.resize(slot + 1, None);
        }
        match self.synced_out_len[slot] {
            Some((gen_prev, out_prev)) if gen_prev == generation && out_prev <= out_ids.len() => {
                self.table
                    .set_slot_fleet_scope(slot, generation, fleet_scope);
                if out_ids.len() > out_prev {
                    self.table
                        .extend_tokens(slot, generation, &out_ids[out_prev..]);
                    self.synced_out_len[slot] = Some((generation, out_ids.len()));
                }
            }
            _ => {
                self.table
                    .seed_prompt_with_scope(slot, generation, prompt_ids, fleet_scope);
                if !out_ids.is_empty() {
                    self.table.extend_tokens(slot, generation, out_ids);
                }
                self.synced_out_len[slot] = Some((generation, out_ids.len()));
            }
        }
    }

    /// Release `(slot, generation)` when a request finishes or rolls back.
    pub(crate) fn release_slot(&mut self, slot: usize, generation: u64) {
        self.table.release_slot(slot, generation);
        if let Some(entry) = self.synced_out_len.get_mut(slot) {
            if matches!(entry, Some((g, _)) if *g == generation) {
                *entry = None;
            }
        }
    }

    /// Current `(prefix_cache_plus_fleet_bytes, slot_table_bytes)` owned by `self.table`.
    #[inline]
    pub(crate) fn memory_bytes(&self) -> (u64, u64) {
        (
            self.table
                .prefix_cache_bytes()
                .saturating_add(self.table.fleet_corpus_bytes()) as u64,
            self.table.slot_table_bytes() as u64,
        )
    }

    /// Compute a lane's hard legal Phase-2 verification ceiling, bounded by:
    /// - remaining output token budget,
    /// - remaining model context window,
    /// - **leased KV pages** (`pages_len * page_tokens - consumed`,
    ///   eliminating any possibility of `e32` page-table overflow), and
    /// - `verify_width`.
    #[inline]
    pub(crate) fn legal_phase2_ceiling(
        lane: &crate::mtp_serve::ServingLane,
        pages_len: usize,
        page_tokens: usize,
        verify_width: usize,
    ) -> usize {
        if lane.lane.is_finished() || lane.lane.pending.is_none() || lane.width_one() {
            return usize::from(!lane.lane.is_finished() && lane.lane.pending.is_some());
        }
        let remaining = lane.lane.remaining(&lane.limits);
        let by_context = lane
            .limits
            .context_tokens
            .saturating_sub(lane.lane.consumed);
        let kv_capacity = pages_len.saturating_mul(page_tokens.max(1));
        let by_kv = kv_capacity.saturating_sub(lane.lane.consumed);
        remaining.min(by_context).min(by_kv).min(verify_width)
    }

    /// Compute the geometric per-step DSpark hazard `h_d = (prod c_i)^(1/D)`
    /// from Phase-1 `proposal_confidence` so `h_d^D == prod c_i` (exact
    /// probability that execution reaches SA position 0).
    #[inline]
    pub(crate) fn geometric_dspark_hazard(conf_row: Option<&[f32]>, prop_depth: usize) -> f64 {
        let Some(row) = conf_row.filter(|r| !r.is_empty() && prop_depth > 0) else {
            return 0.70;
        };
        let d = row.len().min(prop_depth);
        let mut prod = 1.0f64;
        for &raw in &row[..d] {
            let c = if raw.is_finite() {
                f64::from(raw).clamp(0.0, 1.0)
            } else {
                0.0
            };
            prod *= c;
        }
        if prod <= 0.0 {
            return SA_HAZARD_MIN;
        }
        prod.powf(1.0 / d as f64)
            .clamp(SA_HAZARD_MIN, SA_HAZARD_MAX)
    }

    /// Build the midpoint SA preview from Phase-1 `raw_drafts`
    /// (`packed_grammar_drafts`, row stride `raw_stride`) and per-row
    /// [`SaLaneView`]s. Pure CPU and directly testable without CUDA.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build_midpoint_preview(
        &mut self,
        raw_drafts: &[i32],
        raw_stride: usize,
        prop_width: usize,
        prop_depth: usize,
        verify_width: usize,
        sa_ext_depth: usize,
        views: &[SaLaneView<'_>],
        conf_matrix: Option<&crate::session::FeedbackMatrix>,
        vocab_size: u32,
        classify_token: impl Fn(u32) -> SaTokenClass,
        preview: &mut SaMidpointPreview,
    ) {
        preview.clear();
        let effective_ext = HybridSpecConfig {
            dspark_drafts: prop_depth,
            sa_tail_max_ext: self.config.effective_ext_depth(sa_ext_depth),
            ..HybridSpecConfig::default()
        }
        .effective_tail_ext();
        if views.is_empty() || effective_ext == 0 || prop_depth == 0 {
            return;
        }
        preview.prop_depth = prop_depth;
        preview.sa_ext_depth = sa_ext_depth;
        preview.effective_ext = effective_ext;
        preview.have_confidence = conf_matrix.is_some();
        preview.slots.reserve(views.len());
        preview.generations.reserve(views.len());
        preview.base_ceilings.reserve(views.len());
        preview
            .dspark_drafts_u32
            .resize(views.len() * prop_depth, 0);
        preview.phase2_ceilings.reserve(views.len());
        preview.dspark_hazards.reserve(views.len());
        preview.sa_eligible.reserve(views.len());
        preview.preview_ceilings.reserve(views.len());
        preview.preview_conf_spans.reserve(views.len());
        preview.sa_token_spans.reserve(views.len());
        preview.sa_hazards.reserve(views.len());
        preview.sa_diverged_hazards.reserve(views.len());
        preview.sa_agree_lens.reserve(views.len());
        preview.sa_match_lens.reserve(views.len());
        preview.sa_regimes.reserve(views.len());
        preview.sa_near_recency.reserve(views.len());

        let min_match_len = self.config.min_match_len;
        let n_views = views.len();
        // Pass 1: validate drafts, sync each eligible lane's automaton, and
        // prepare metadata for a single dense 16-way interleaved MLP SAM query
        // across the entire cohort (zero heap allocations for `B <= 256`).
        let mut stack_sa_rem = [0usize; INLINE_HYBRID_LANES];
        let mut stack_sa_room = [0usize; INLINE_HYBRID_LANES];
        let mut stack_elig_idx = [0usize; INLINE_HYBRID_LANES];
        let mut stack_elig_sub = [0usize; INLINE_HYBRID_LANES];
        let mut heap_sa_rem = if n_views > INLINE_HYBRID_LANES {
            vec![0usize; n_views]
        } else {
            Vec::new()
        };
        let mut heap_sa_room = if n_views > INLINE_HYBRID_LANES {
            vec![0usize; n_views]
        } else {
            Vec::new()
        };
        let mut heap_elig_idx = if n_views > INLINE_HYBRID_LANES {
            vec![0usize; n_views]
        } else {
            Vec::new()
        };
        let mut heap_elig_sub = if n_views > INLINE_HYBRID_LANES {
            vec![0usize; n_views]
        } else {
            Vec::new()
        };
        let sa_rem_buf: &mut [usize] = if n_views <= INLINE_HYBRID_LANES {
            &mut stack_sa_rem[..n_views]
        } else {
            &mut heap_sa_rem
        };
        let sa_room_buf: &mut [usize] = if n_views <= INLINE_HYBRID_LANES {
            &mut stack_sa_room[..n_views]
        } else {
            &mut heap_sa_room
        };
        let elig_idx_buf: &mut [usize] = if n_views <= INLINE_HYBRID_LANES {
            &mut stack_elig_idx[..n_views]
        } else {
            &mut heap_elig_idx
        };
        let elig_sub_buf: &mut [usize] = if n_views <= INLINE_HYBRID_LANES {
            &mut stack_elig_sub[..n_views]
        } else {
            &mut heap_elig_sub
        };
        let mut elig_count = 0usize;

        for (sub_row, view) in views.iter().enumerate() {
            let mut drafts_valid = true;
            let row_src = sub_row.saturating_mul(raw_stride);
            let row_dst = sub_row * prop_depth;
            if row_src + prop_depth <= raw_drafts.len() {
                for d in 0..prop_depth {
                    let raw = raw_drafts[row_src + d];
                    match u32::try_from(raw) {
                        Ok(tok) if tok < vocab_size => {
                            preview.dspark_drafts_u32[row_dst + d] = tok;
                        }
                        _ => {
                            drafts_valid = false;
                            preview.dspark_drafts_u32[row_dst + d] = 0;
                        }
                    }
                }
            } else {
                drafts_valid = false;
            }

            let sa_rem_bytes = if drafts_valid {
                view.mask_policy.validate_prop_drafts(
                    &preview.dspark_drafts_u32[row_dst..row_dst + prop_depth],
                    &classify_token,
                )
            } else {
                None
            };
            let legal_ceil = view.legal_phase2_ceiling.min(verify_width);
            let base_ceiling = view.base_ceiling.max(1).min(legal_ceil).max(1);
            let sa_allowed =
                sa_rem_bytes.is_some() && base_ceiling == prop_width && legal_ceil > prop_width;
            let phase2_ceil = if sa_allowed {
                legal_ceil.min(prop_width + effective_ext)
            } else {
                base_ceiling
            };
            let conf_row = conf_matrix.and_then(|m| m.row(sub_row));
            let h_d = Self::geometric_dspark_hazard(conf_row, prop_depth);
            let regime = view.mask_policy.hazard_regime();

            if sa_allowed {
                self.sync_lane(view.slot, view.generation, view.prompt_ids, view.out_ids);
                sa_rem_buf[sub_row] = sa_rem_bytes.unwrap_or(0);
                sa_room_buf[sub_row] = phase2_ceil.saturating_sub(prop_width).min(effective_ext);
                elig_idx_buf[sub_row] = elig_count;
                elig_sub_buf[elig_count] = sub_row;
                elig_count += 1;
            } else {
                elig_idx_buf[sub_row] = usize::MAX;
            }

            preview.slots.push(view.slot);
            preview.generations.push(view.generation);
            preview.base_ceilings.push(base_ceiling);
            preview.phase2_ceilings.push(phase2_ceil);
            preview.dspark_hazards.push(h_d);
            preview.sa_eligible.push(sa_allowed);
            preview.sa_regimes.push(regime);
        }

        // Pass 2: batched dense 16-way interleaved MLP SAM query over all
        // eligible lanes in the cohort.
        let mut stack_results = [None; INLINE_HYBRID_LANES];
        let mut heap_results = if elig_count > INLINE_HYBRID_LANES {
            vec![None; elig_count]
        } else {
            Vec::new()
        };
        let batch_results: &mut [Option<(
            ember_core::InlineSuffixExtension,
            f64,
            f64,
            SaHazardRegime,
        )>] = if elig_count <= INLINE_HYBRID_LANES {
            &mut stack_results[..elig_count]
        } else {
            &mut heap_results
        };
        if elig_count > 0 {
            const EMPTY_QUERY: BatchSaLaneQuery<'static> = BatchSaLaneQuery {
                slot: 0,
                generation: 0,
                dspark_drafts: &[],
                max_ext: 0,
                min_match_len: 1,
                regime: SaHazardRegime::Prose,
            };
            let mut stack_queries = [EMPTY_QUERY; INLINE_HYBRID_LANES];
            let mut heap_queries = if elig_count > INLINE_HYBRID_LANES {
                vec![EMPTY_QUERY; elig_count]
            } else {
                Vec::new()
            };
            let lane_queries: &mut [BatchSaLaneQuery<'_>] = if elig_count <= INLINE_HYBRID_LANES {
                &mut stack_queries[..elig_count]
            } else {
                &mut heap_queries
            };
            for (k, &sub_row) in elig_sub_buf[..elig_count].iter().enumerate() {
                let view = &views[sub_row];
                let row_dst = sub_row * prop_depth;
                lane_queries[k] = BatchSaLaneQuery {
                    slot: view.slot,
                    generation: view.generation,
                    dspark_drafts: &preview.dspark_drafts_u32[row_dst..row_dst + prop_depth],
                    max_ext: sa_room_buf[sub_row],
                    min_match_len,
                    regime: preview.sa_regimes[sub_row],
                };
            }
            self.table
                .query_batch_with_hazards_and_regime_in_regime(lane_queries, batch_results);
        }

        // Pass 3: assemble preview spans, grammar-filtered SA tokens, and
        // per-position confidence rows in exact `sub_row` order.
        for (sub_row, view) in views.iter().enumerate() {
            let base_ceiling = preview.base_ceilings[sub_row];
            let h_d = preview.dspark_hazards[sub_row];
            let conf_row = conf_matrix.and_then(|m| m.row(sub_row));
            let conf_start = preview.preview_conf_flat.len();
            if let Some(row_c) = conf_row {
                preview
                    .preview_conf_flat
                    .extend_from_slice(&row_c[..row_c.len().min(prop_depth)]);
            } else {
                for _ in 0..prop_depth {
                    preview.preview_conf_flat.push(h_d as f32);
                }
            }

            let mut preview_ceil = base_ceiling;
            let sa_start = preview.sa_tokens_flat.len();
            let mut sa_len = 0usize;
            let mut sa_h = SA_HAZARD_MIN;
            let mut sa_h_div = SA_HAZARD_MIN;
            let mut sa_agree_len = SUFFIX_AGREE_SINGLE;
            let mut sa_match_len = 0u16;
            let mut sa_near_recency = false;
            let ek = elig_idx_buf[sub_row];
            if ek != usize::MAX {
                if let Some((ext, h_cons, h_div, eff_regime)) = batch_results[ek] {
                    let tokens = ext.as_slice();
                    let sa_room = sa_room_buf[sub_row];
                    let cand_len = view.mask_policy.allowed_sa_prefix(
                        sa_rem_buf[sub_row],
                        &tokens[..tokens.len().min(sa_room)],
                        &classify_token,
                    );
                    if cand_len > 0 {
                        preview.any_sa_candidate = true;
                        preview.sa_regimes[sub_row] = eff_regime;
                        preview_ceil = prop_width + cand_len;
                        sa_len = cand_len;
                        sa_h = h_cons;
                        sa_h_div = h_div;
                        sa_agree_len = ext.agree_len;
                        sa_match_len = ext.match_len;
                        sa_near_recency = ext.recency_distance <= SA_IMMEDIATE_RECENCY_TOKENS;
                        preview
                            .sa_tokens_flat
                            .extend_from_slice(&tokens[..cand_len]);
                        let agree_steps = usize::from(sa_agree_len);
                        for step in 0..cand_len {
                            let h_step = if step < agree_steps { h_cons } else { h_div };
                            preview.preview_conf_flat.push(h_step as f32);
                        }
                    }
                }
            }

            let conf_len = preview.preview_conf_flat.len() - conf_start;
            preview.preview_conf_spans.push((conf_start, conf_len));
            preview.sa_token_spans.push((sa_start, sa_len));
            preview.sa_hazards.push(sa_h);
            preview.sa_diverged_hazards.push(sa_h_div);
            preview.sa_agree_lens.push(sa_agree_len);
            preview.sa_match_lens.push(sa_match_len);
            preview.sa_near_recency.push(sa_near_recency);
            preview.preview_ceilings.push(preview_ceil);
        }
    }

    /// Pack `(sa_extension_drafts, sa_extension_lengths, speculative_prefix_limits)`
    /// into one contiguous byte buffer, invoke `upload` with ascending-VA
    /// `(dst_va, offset, len)` descriptors, update `verify_plan.lengths`/`total_rows`
    /// and `verify_plan.named.graph` (widening commit bounds only when SA tail
    /// tokens are actively staged against validated manifest buffers), arm
    /// post-commit SA accounting, and return `Some(prefix_limits_dirty_bytes)`
    /// whenever `speculative_prefix_limits` was overwritten on device.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn upload_and_arm_phase2_with(
        &mut self,
        buffers: SaExtensionBuffers,
        chosen_verify: &NamedSpecGraph,
        sa_ext_d: usize,
        staged: &StagedSaPhase2,
        preview: &SaMidpointPreview,
        verify_plan: &mut RoundPlan,
        upload: impl FnOnce(&[u8], &mut [(u64, usize, usize)]) -> Result<()>,
    ) -> Result<Option<usize>> {
        let submitted_len = verify_plan.submitted.len();
        let max_graph_sa = chosen_verify
            .graph
            .width
            .saturating_sub(chosen_verify.graph.drafts.saturating_add(1));
        if submitted_len == 0
            || submitted_len != preview.slots.len()
            || sa_ext_d == 0
            || sa_ext_d > max_graph_sa
            || buffers.ext_depth != sa_ext_d
        {
            self.zero_dirty_sa_lengths_with(buffers, upload)?;
            self.clear_pending_round();
            return Ok(None);
        }

        let prev_dirty = self.dirty_sa_rows;
        if staged.total_sa_tokens == 0 {
            let limits_changed = staged.updated_prefix_limits.len() >= submitted_len
                && staged.updated_prefix_limits[..submitted_len]
                    .iter()
                    .enumerate()
                    .any(|(row, &lim)| {
                        let staged_lim = verify_plan
                            .submitted
                            .get(row)
                            .and_then(|&lane_idx| verify_plan.lengths.get(lane_idx))
                            .copied()
                            .flatten()
                            .or_else(|| preview.base_ceilings.get(row).copied())
                            .unwrap_or(1)
                            .max(1);
                        usize::try_from(lim).unwrap_or(1).max(1) != staged_lim
                    });
            if limits_changed {
                return self.upload_trimmed_prefix_limits_with(
                    buffers,
                    chosen_verify,
                    preview,
                    &staged.plan.sa_extension_lengths,
                    &staged.updated_prefix_limits,
                    verify_plan,
                    upload,
                );
            }
            let h2d_bytes = self.zero_dirty_sa_lengths_with(buffers, upload)?;
            self.record_pending_round_from_lens(
                chosen_verify.graph.drafts,
                preview,
                &staged.plan.sa_extension_lengths,
                0,
                0,
                h2d_bytes,
            );
            return Ok(None);
        }

        let len_rows = submitted_len.max(prev_dirty).min(buffers.max_batch);
        let drafts_words = submitted_len * sa_ext_d;
        if staged.plan.sa_extension_drafts.len() < drafts_words {
            anyhow::bail!(
                "SA extension draft staging buffer shorter than device tensor row stride \
                 ({} < {drafts_words} for {submitted_len}x{sa_ext_d})",
                staged.plan.sa_extension_drafts.len()
            );
        }
        let drafts_bytes = drafts_words * 4;
        let lengths_bytes = len_rows * 4;
        let limits_bytes = submitted_len * 4;
        let total_bytes = drafts_bytes + lengths_bytes + limits_bytes;

        self.h2d_pack_scratch.clear();
        self.h2d_pack_scratch.resize(total_bytes, 0);

        let drafts_off = 0usize;
        let lengths_off = drafts_bytes;
        let limits_off = drafts_bytes + lengths_bytes;
        let buf = &mut self.h2d_pack_scratch[..total_bytes];
        for (slot, &tok) in buf[..drafts_bytes]
            .chunks_exact_mut(4)
            .zip(&staged.plan.sa_extension_drafts[..drafts_words])
        {
            slot.copy_from_slice(&tok.to_le_bytes());
        }
        let active_len_rows = len_rows.min(staged.plan.sa_extension_lengths.len());
        for (slot, &len) in buf[lengths_off..lengths_off + active_len_rows * 4]
            .chunks_exact_mut(4)
            .zip(&staged.plan.sa_extension_lengths[..active_len_rows])
        {
            slot.copy_from_slice(&len.to_le_bytes());
        }
        for (slot, &lim) in buf[limits_off..limits_off + limits_bytes]
            .chunks_exact_mut(4)
            .zip(&staged.updated_prefix_limits[..submitted_len])
        {
            slot.copy_from_slice(&lim.to_le_bytes());
        }

        let mut copies = [
            (buffers.drafts_va, drafts_off, drafts_bytes),
            (buffers.lengths_va, lengths_off, lengths_bytes),
            (buffers.prefix_limits_va, limits_off, limits_bytes),
        ];
        copies.sort_unstable_by_key(|&(va, _, _)| va);
        upload(&self.h2d_pack_scratch, &mut copies)?;
        self.dirty_sa_rows = submitted_len;

        let mut new_total = 0usize;
        for (sub_row, &lane_idx) in verify_plan.submitted.iter().enumerate() {
            let new_len = usize::try_from(staged.updated_prefix_limits[sub_row])
                .unwrap_or(1)
                .max(1);
            if let Some(slot_len) = verify_plan.lengths.get_mut(lane_idx) {
                *slot_len = Some(new_len);
            }
            new_total = new_total.saturating_add(new_len);
        }
        verify_plan.total_rows = new_total;
        verify_plan.named.graph = chosen_verify.graph.with_sa_extension_depth(sa_ext_d);

        self.record_pending_round_from_lens(
            chosen_verify.graph.drafts,
            preview,
            &staged.plan.sa_extension_lengths,
            staged.triggered_lanes as u64,
            staged.total_sa_tokens as u64,
            total_bytes as u64,
        );
        Ok(Some(limits_bytes))
    }

    /// Ensure device `sa_extension_lengths` is zeroed when SA tail is inactive
    /// (e.g. 0-match round or Wide -> Narrow transition). Uploads `0` bytes
    /// whenever already clean.
    pub(crate) fn zero_dirty_sa_lengths_with(
        &mut self,
        buffers: SaExtensionBuffers,
        upload: impl FnOnce(&[u8], &mut [(u64, usize, usize)]) -> Result<()>,
    ) -> Result<u64> {
        let dirty = self.dirty_sa_rows.min(buffers.max_batch);
        if dirty == 0 {
            return Ok(0);
        }
        let bytes = dirty * 4;
        self.h2d_pack_scratch.clear();
        self.h2d_pack_scratch.resize(bytes, 0);
        let mut copies = [(buffers.lengths_va, 0usize, bytes)];
        upload(&self.h2d_pack_scratch, &mut copies)?;
        self.dirty_sa_rows = 0;
        Ok(bytes as u64)
    }

    pub(crate) fn clear_pending_round(&mut self) {
        self.pending_round.clear();
        self.pending_grammar_forced.clear();
        self.narrow_owned_match_lens.clear();
        self.pending_triggered_lanes = 0;
        self.pending_draft_tokens = 0;
        self.pending_h2d_bytes = 0;
        self.pending_active = false;
    }

    fn record_pending_round_from_lens(
        &mut self,
        dspark_depth: usize,
        preview: &SaMidpointPreview,
        sa_extension_lengths: &[i32],
        triggered_lanes: u64,
        draft_tokens: u64,
        h2d_bytes: u64,
    ) {
        self.pending_round.clear();
        self.pending_grammar_forced.clear();
        for sub_row in 0..preview.slots.len() {
            let sa_offered = sa_extension_lengths
                .get(sub_row)
                .copied()
                .and_then(|v| usize::try_from(v).ok())
                .unwrap_or(0);
            let is_forced = preview
                .grammar_forced_lens
                .get(sub_row)
                .copied()
                .unwrap_or(0)
                > 0;
            self.pending_grammar_forced.push(is_forced);
            let (match_len, agree_len, near_recency, regime) = if sa_offered > 0 && !is_forced {
                (
                    preview.sa_match_lens.get(sub_row).copied().unwrap_or(0),
                    preview
                        .sa_agree_lens
                        .get(sub_row)
                        .copied()
                        .unwrap_or(SUFFIX_AGREE_SINGLE),
                    preview
                        .sa_near_recency
                        .get(sub_row)
                        .copied()
                        .unwrap_or(false),
                    preview
                        .sa_regimes
                        .get(sub_row)
                        .copied()
                        .unwrap_or(SaHazardRegime::Prose),
                )
            } else {
                (0, SUFFIX_AGREE_SINGLE, false, SaHazardRegime::Prose)
            };
            self.pending_round.push(PendingSaLane {
                slot: preview.slots[sub_row],
                generation: preview.generations[sub_row],
                dspark_offered: dspark_depth,
                sa_offered,
                match_len,
                agree_len,
                near_recency,
                regime,
            });
        }
        self.pending_triggered_lanes = triggered_lanes;
        self.pending_draft_tokens = draft_tokens;
        self.pending_h2d_bytes = h2d_bytes;
        self.pending_active = true;
    }

    /// Observe a settled split verify round's committed outcomes, feeding
    /// newly committed tokens into each lane's `PromptSelfSuffixAutomaton` +
    /// `SuffixHazardEstimator`, releasing finished/refused slots, and returning
    /// Prometheus counter deltas (`None` when no SA-enabled round was armed).
    pub(crate) fn observe_commit(&mut self, lanes: &[SaCommitLane<'_>]) -> Option<SaCommitStats> {
        if !self.pending_active {
            return None;
        }
        let mut accepted_tokens = 0u64;
        for lane in lanes {
            if lane.committed {
                let pending = lane
                    .submission_row
                    .and_then(|sub_row| self.pending_round.get(sub_row).copied())
                    .filter(|p| p.slot == lane.slot && p.generation == lane.generation);
                let (dspark_offered, sa_offered, match_len, agree_len, near_recency, regime) =
                    pending.map_or(
                        (0, 0, 0, SUFFIX_AGREE_SINGLE, false, SaHazardRegime::Prose),
                        |p| {
                            (
                                p.dspark_offered,
                                p.sa_offered,
                                usize::from(p.match_len),
                                p.agree_len,
                                p.near_recency,
                                p.regime,
                            )
                        },
                    );
                let is_grammar_forced = pending.is_some()
                    && lane
                        .submission_row
                        .and_then(|sub_row| self.pending_grammar_forced.get(sub_row).copied())
                        .unwrap_or(false);
                let actual_sa_offered = lane
                    .verified_drafts
                    .saturating_sub(dspark_offered)
                    .min(sa_offered);
                let hazard_sa_offered = if is_grammar_forced {
                    0
                } else {
                    actual_sa_offered
                };
                if actual_sa_offered > 0 {
                    let sa_acc = lane
                        .accepted
                        .saturating_sub(dspark_offered)
                        .min(actual_sa_offered);
                    accepted_tokens = accepted_tokens.saturating_add(sa_acc as u64);
                }
                let prev_entry = self
                    .synced_out_len
                    .get(lane.slot)
                    .and_then(|e| *e)
                    .filter(|&(g, _)| g == lane.generation);
                if let Some((_, prev_out)) = prev_entry {
                    let new_tokens = if prev_out <= lane.out_ids.len() {
                        &lane.out_ids[prev_out..]
                    } else {
                        &[]
                    };
                    self.table
                        .observe_commit_with_consistency_and_recency_in_regime(
                            lane.slot,
                            lane.generation,
                            new_tokens,
                            dspark_offered,
                            hazard_sa_offered,
                            lane.accepted,
                            match_len,
                            agree_len,
                            near_recency,
                            regime,
                        );
                    if lane.slot >= self.synced_out_len.len() {
                        self.synced_out_len.resize(lane.slot + 1, None);
                    }
                    self.synced_out_len[lane.slot] = Some((lane.generation, lane.out_ids.len()));
                } else if !lane.finished_or_refused && hazard_sa_offered > 0 {
                    self.sync_lane(lane.slot, lane.generation, lane.prompt_ids, lane.out_ids);
                    self.table
                        .observe_commit_with_consistency_and_recency_in_regime(
                            lane.slot,
                            lane.generation,
                            &[],
                            dspark_offered,
                            hazard_sa_offered,
                            lane.accepted,
                            match_len,
                            agree_len,
                            near_recency,
                            regime,
                        );
                }
            }
            if lane.finished_or_refused {
                // Do NOT ingest into FleetCorpusSa here because
                // `finished_or_refused` collapses normal completion, refusal,
                // and client disconnect. Clean-only ingestion runs strictly in
                // `Serving::release_sa_tail_lane` where `lane.done &&
                // lane.failure.is_none() && !lane.gone` is established.
                self.release_slot(lane.slot, lane.generation);
            }
        }
        let stats = SaCommitStats {
            rounds: 1,
            triggered_lanes: self.pending_triggered_lanes,
            draft_tokens: self.pending_draft_tokens,
            accepted_tokens,
            h2d_bytes: self.pending_h2d_bytes,
        };
        self.clear_pending_round();
        Some(stats)
    }

    /// Overlay SA-extended ceilings and calibrated SA hazards from `preview`
    /// onto `inputs` so `SplitDepthController` / `DpEpSplitWorldController`
    /// price SA-extended verify rungs `P_sa` causally.
    #[inline]
    pub(crate) fn apply_preview_to_split_inputs<'a>(
        preview: &'a SaMidpointPreview,
        inputs: &mut [SplitLaneInput<'a>],
    ) {
        if !preview.any_sa_candidate {
            return;
        }
        for (sub_row, input) in inputs.iter_mut().enumerate() {
            if let Some((ceil, conf)) = preview.split_lane_override(sub_row) {
                if ceil > input.ceiling && conf.len() >= input.confidence.len() {
                    input.ceiling = ceil;
                    input.confidence = conf;
                }
            }
        }
    }

    /// Extract compact SA tail candidates for ONLY this rank's owned Narrow TP4
    /// cohort rows (`owner_rank == self.rank`), avoiding any cross-rank prompt
    /// replication while staying 1-to-1 aligned with `raw_drafts` submission
    /// row indices (`Refs #2334`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn extract_narrow_owned_sa_rows(
        &mut self,
        raw_drafts: &[i32],
        raw_stride: usize,
        prop_width: usize,
        prop_depth: usize,
        verify_width: usize,
        sa_ext_depth: usize,
        owned_views: &[(usize, SaLaneView<'_>)],
        vocab_size: u32,
        classify_token: impl Fn(u32) -> SaTokenClass,
    ) -> Vec<NarrowSaOwnedRow> {
        self.narrow_owned_match_lens.clear();
        let effective_ext = self.effective_tail_ext_depth(prop_depth, sa_ext_depth);
        if owned_views.is_empty() || effective_ext == 0 || prop_depth == 0 {
            return Vec::new();
        }
        const INLINE_PROP_DEPTH: usize = 16;
        const INLINE_NARROW_OWNED: usize = 32;
        let min_match_len = self.config.min_match_len;
        let mut out = Vec::with_capacity(owned_views.len());
        if owned_views.len() == 1 {
            let mut stack_drafts = [0u32; INLINE_PROP_DEPTH];
            let mut heap_drafts = if prop_depth > INLINE_PROP_DEPTH {
                vec![0u32; prop_depth]
            } else {
                Vec::new()
            };
            let &(row_idx, ref view) = &owned_views[0];
            let base_ceiling = view.base_ceiling.max(1);
            let legal_ceil = view.legal_phase2_ceiling.min(verify_width);
            if !view.mask_policy.allows_sa()
                || base_ceiling != prop_width
                || legal_ceil <= prop_width
            {
                return out;
            }
            let sa_room = legal_ceil.saturating_sub(prop_width).min(effective_ext);
            if sa_room == 0 {
                return out;
            }
            let drafts_dst: &mut [u32] = if prop_depth <= INLINE_PROP_DEPTH {
                &mut stack_drafts[..prop_depth]
            } else {
                &mut heap_drafts[..prop_depth]
            };
            let mut drafts_valid = true;
            let row_src = row_idx.saturating_mul(raw_stride);
            if row_src + prop_depth <= raw_drafts.len() {
                for (d, dst) in drafts_dst.iter_mut().enumerate() {
                    let raw = raw_drafts[row_src + d];
                    match u32::try_from(raw) {
                        Ok(tok) if tok < vocab_size => *dst = tok,
                        _ => {
                            drafts_valid = false;
                            break;
                        }
                    }
                }
            } else {
                drafts_valid = false;
            }
            let Some(sa_rem_bytes) = drafts_valid
                .then(|| {
                    view.mask_policy
                        .validate_prop_drafts(drafts_dst, &classify_token)
                })
                .flatten()
            else {
                return out;
            };
            self.sync_lane(view.slot, view.generation, view.prompt_ids, view.out_ids);
            let regime = view.mask_policy.hazard_regime();
            if let Some((ext, h_cons, h_div, eff_regime)) = self
                .table
                .query_candidate_with_hazards_and_regime_in_regime(
                    view.slot,
                    view.generation,
                    drafts_dst,
                    sa_room,
                    min_match_len,
                    regime,
                )
            {
                let tokens = ext.as_slice();
                let cand_len = view.mask_policy.allowed_sa_prefix(
                    sa_rem_bytes,
                    &tokens[..tokens.len().min(sa_room)],
                    &classify_token,
                );
                if cand_len > 0 {
                    self.narrow_owned_match_lens.push((
                        row_idx,
                        ext.match_len,
                        ext.agree_len,
                        ext.recency_distance <= SA_IMMEDIATE_RECENCY_TOKENS,
                        eff_regime,
                    ));
                    out.push(NarrowSaOwnedRow {
                        row_idx,
                        slot: view.slot,
                        generation: view.generation,
                        legal_phase2_ceiling: legal_ceil.min(prop_width + effective_ext),
                        sa_hazard: h_cons as f32,
                        sa_diverged_hazard: h_div as f32,
                        sa_agree_len: ext.agree_len,
                        sa_tokens: tokens[..cand_len].to_vec(),
                    });
                }
            }
            return out;
        }

        // Multi-lane Narrow path (`>= 2` owned lanes): batch all eligible
        // lanes into one dense interleaved MLP SAM query.
        let n_owned = owned_views.len();
        let total_draft_words = n_owned.saturating_mul(prop_depth);
        let mut stack_draft_pool = [0u32; INLINE_NARROW_OWNED * INLINE_PROP_DEPTH];
        let mut heap_draft_pool = if total_draft_words > stack_draft_pool.len() {
            vec![0u32; total_draft_words]
        } else {
            Vec::new()
        };
        let draft_pool: &mut [u32] = if total_draft_words <= stack_draft_pool.len() {
            &mut stack_draft_pool[..total_draft_words]
        } else {
            &mut heap_draft_pool
        };
        #[derive(Clone, Copy)]
        struct NarrowEligMeta {
            owned_idx: usize,
            row_idx: usize,
            sa_rem_bytes: usize,
            sa_room: usize,
            legal_ceil: usize,
            regime: SaHazardRegime,
        }
        let empty_meta = NarrowEligMeta {
            owned_idx: 0,
            row_idx: 0,
            sa_rem_bytes: 0,
            sa_room: 0,
            legal_ceil: 0,
            regime: SaHazardRegime::Prose,
        };
        let mut stack_meta = [empty_meta; INLINE_NARROW_OWNED];
        let mut heap_meta = if n_owned > INLINE_NARROW_OWNED {
            vec![empty_meta; n_owned]
        } else {
            Vec::new()
        };
        let meta_buf: &mut [NarrowEligMeta] = if n_owned <= INLINE_NARROW_OWNED {
            &mut stack_meta[..n_owned]
        } else {
            &mut heap_meta
        };
        let mut elig_count = 0usize;

        for (owned_idx, &(row_idx, ref view)) in owned_views.iter().enumerate() {
            let base_ceiling = view.base_ceiling.max(1);
            let legal_ceil = view.legal_phase2_ceiling.min(verify_width);
            if !view.mask_policy.allows_sa()
                || base_ceiling != prop_width
                || legal_ceil <= prop_width
            {
                continue;
            }
            let sa_room = legal_ceil.saturating_sub(prop_width).min(effective_ext);
            if sa_room == 0 {
                continue;
            }
            let dst_off = elig_count * prop_depth;
            let drafts_dst = &mut draft_pool[dst_off..dst_off + prop_depth];
            let mut drafts_valid = true;
            let row_src = row_idx.saturating_mul(raw_stride);
            if row_src + prop_depth <= raw_drafts.len() {
                for (d, dst) in drafts_dst.iter_mut().enumerate() {
                    let raw = raw_drafts[row_src + d];
                    match u32::try_from(raw) {
                        Ok(tok) if tok < vocab_size => *dst = tok,
                        _ => {
                            drafts_valid = false;
                            break;
                        }
                    }
                }
            } else {
                drafts_valid = false;
            }
            let Some(sa_rem_bytes) = drafts_valid
                .then(|| {
                    view.mask_policy
                        .validate_prop_drafts(drafts_dst, &classify_token)
                })
                .flatten()
            else {
                continue;
            };
            self.sync_lane(view.slot, view.generation, view.prompt_ids, view.out_ids);
            meta_buf[elig_count] = NarrowEligMeta {
                owned_idx,
                row_idx,
                sa_rem_bytes,
                sa_room,
                legal_ceil,
                regime: view.mask_policy.hazard_regime(),
            };
            elig_count += 1;
        }
        if elig_count == 0 {
            return out;
        }

        const EMPTY_QUERY: BatchSaLaneQuery<'static> = BatchSaLaneQuery {
            slot: 0,
            generation: 0,
            dspark_drafts: &[],
            max_ext: 0,
            min_match_len: 1,
            regime: SaHazardRegime::Prose,
        };
        let mut stack_queries = [EMPTY_QUERY; INLINE_NARROW_OWNED];
        let mut heap_queries = if elig_count > INLINE_NARROW_OWNED {
            vec![EMPTY_QUERY; elig_count]
        } else {
            Vec::new()
        };
        let lane_queries: &mut [BatchSaLaneQuery<'_>] = if elig_count <= INLINE_NARROW_OWNED {
            &mut stack_queries[..elig_count]
        } else {
            &mut heap_queries
        };
        let mut stack_results = [None; INLINE_NARROW_OWNED];
        let mut heap_results = if elig_count > INLINE_NARROW_OWNED {
            vec![None; elig_count]
        } else {
            Vec::new()
        };
        let batch_results: &mut [Option<(
            ember_core::InlineSuffixExtension,
            f64,
            f64,
            SaHazardRegime,
        )>] = if elig_count <= INLINE_NARROW_OWNED {
            &mut stack_results[..elig_count]
        } else {
            &mut heap_results
        };

        for k in 0..elig_count {
            let m = meta_buf[k];
            let view = &owned_views[m.owned_idx].1;
            let off = k * prop_depth;
            lane_queries[k] = BatchSaLaneQuery {
                slot: view.slot,
                generation: view.generation,
                dspark_drafts: &draft_pool[off..off + prop_depth],
                max_ext: m.sa_room,
                min_match_len,
                regime: m.regime,
            };
        }
        self.table
            .query_batch_with_hazards_and_regime_in_regime(lane_queries, batch_results);

        for k in 0..elig_count {
            let Some((ext, h_cons, h_div, eff_regime)) = batch_results[k] else {
                continue;
            };
            let m = meta_buf[k];
            let view = &owned_views[m.owned_idx].1;
            let tokens = ext.as_slice();
            let cand_len = view.mask_policy.allowed_sa_prefix(
                m.sa_rem_bytes,
                &tokens[..tokens.len().min(m.sa_room)],
                &classify_token,
            );
            if cand_len > 0 {
                self.narrow_owned_match_lens.push((
                    m.row_idx,
                    ext.match_len,
                    ext.agree_len,
                    ext.recency_distance <= SA_IMMEDIATE_RECENCY_TOKENS,
                    eff_regime,
                ));
                out.push(NarrowSaOwnedRow {
                    row_idx: m.row_idx,
                    slot: view.slot,
                    generation: view.generation,
                    legal_phase2_ceiling: m.legal_ceil.min(prop_width + effective_ext),
                    sa_hazard: h_cons as f32,
                    sa_diverged_hazard: h_div as f32,
                    sa_agree_len: ext.agree_len,
                    sa_tokens: tokens[..cand_len].to_vec(),
                });
            }
        }
        out
    }

    /// Populate Rank 0's [`SaMidpointPreview`] from the lockstep-exchanged
    /// fleet [`NarrowSaMergedBatch`] so `SplitDepthController` prices
    /// `W=16` Narrow verifiers causally with SA-extended ceilings and hazards.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build_narrow_preview_for_leader(
        &self,
        merged: &NarrowSaMergedBatch,
        base_ceilings: &[usize],
        prop_width: usize,
        verify_width: usize,
        conf_matrix: Option<&crate::session::FeedbackMatrix>,
        preview: &mut SaMidpointPreview,
    ) {
        preview.clear();
        let row_count = base_ceilings.len();
        let prop_depth = merged.prop_depth;
        let effective_ext = self.effective_tail_ext_depth(prop_depth, merged.sa_ext_depth);
        if row_count == 0 || prop_depth == 0 || effective_ext == 0 {
            return;
        }
        preview.prop_depth = prop_depth;
        preview.sa_ext_depth = merged.sa_ext_depth;
        preview.effective_ext = effective_ext;
        preview.have_confidence = conf_matrix.is_some();
        preview.slots.reserve(row_count);
        preview.generations.reserve(row_count);
        preview.base_ceilings.reserve(row_count);
        preview.phase2_ceilings.reserve(row_count);
        preview.dspark_hazards.reserve(row_count);
        preview.sa_eligible.reserve(row_count);
        preview.preview_ceilings.reserve(row_count);
        preview.preview_conf_spans.reserve(row_count);

        for (row_idx, &raw_base) in base_ceilings.iter().enumerate() {
            let base_ceiling = raw_base.max(1);
            let conf_row = conf_matrix.and_then(|m| m.row(row_idx));
            let h_d = Self::geometric_dspark_hazard(conf_row, prop_depth);
            let conf_start = preview.preview_conf_flat.len();
            if let Some(row_c) = conf_row {
                preview
                    .preview_conf_flat
                    .extend_from_slice(&row_c[..row_c.len().min(prop_depth)]);
            } else {
                for _ in 0..prop_depth {
                    preview.preview_conf_flat.push(h_d as f32);
                }
            }
            let entry = merged.rows.get(row_idx).and_then(Option::as_ref);
            let mut preview_ceil = base_ceiling;
            let mut phase2_ceil = base_ceiling;
            let mut sa_allowed = false;
            if let Some(ext) = entry {
                let legal = ext.legal_phase2_ceiling.min(verify_width);
                let sa_room = legal.saturating_sub(prop_width).min(effective_ext);
                let cand_len = ext.sa_tokens.len().min(sa_room);
                if base_ceiling == prop_width && cand_len > 0 {
                    sa_allowed = true;
                    preview.any_sa_candidate = true;
                    preview_ceil = prop_width + cand_len;
                    phase2_ceil = legal.min(prop_width + effective_ext);
                    for step in 0..cand_len {
                        preview.preview_conf_flat.push(ext.hazard_for_step(step));
                    }
                }
            }
            let conf_len = preview.preview_conf_flat.len() - conf_start;
            preview.slots.push(entry.map_or(row_idx, |e| e.slot));
            preview.generations.push(entry.map_or(0, |e| e.generation));
            preview.base_ceilings.push(base_ceiling);
            preview.preview_conf_spans.push((conf_start, conf_len));
            preview.preview_ceilings.push(preview_ceil);
            preview.phase2_ceilings.push(phase2_ceil);
            preview.dspark_hazards.push(h_d);
            preview.sa_eligible.push(sa_allowed);
        }
    }

    /// Deterministically allocate Phase-2 SA extension lengths (`0..=sa_ext_d`)
    /// and optional unified prefix limits (`1..=verify_width`) across all Narrow
    /// cohort rows within `chosen_verify.graph.packed` (`P_t`).
    ///
    /// When `conf_matrix` is `Some` (multi-verifier leader), runs the exact same
    /// strictly-causal unified two-regime waterfill as Wide `build_phase2_plan`
    /// and `SplitDepthController` (unlocking SA tails even on `P <= 6*L` rungs
    /// like `4x16-tokens16/24`, `8x16-tokens32/48`, `16x16-tokens64/96`),
    /// returning `(sa_lens, prefix_limits)` (`prefix_limits` non-empty whenever
    /// unified waterfill published causal prefix limits, including a zero-SA
    /// round that trims DSpark tails to fit `packed_cap`). When `conf_matrix`
    /// is `None`, allocates SA strictly from
    /// `rem_cap = max(0, P_t - sum(base_lim))`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn allocate_narrow_sa_plan(
        &self,
        merged: &NarrowSaMergedBatch,
        base_ceilings: &[usize],
        slot_gens: Option<&[(usize, i64)]>,
        chosen_verify: &NamedSpecGraph,
        sa_ext_d: usize,
        conf_matrix: Option<&crate::session::FeedbackMatrix>,
        calibration: Option<&SplitDepthController>,
    ) -> (Vec<u8>, Vec<u8>) {
        let row_count = base_ceilings.len();
        let mut lens = vec![0u8; row_count];
        let prop_depth = chosen_verify.graph.drafts;
        let effective_ext = self.effective_tail_ext_depth(prop_depth, sa_ext_d);
        if row_count == 0 || effective_ext == 0 || sa_ext_d == 0 || prop_depth == 0 {
            return (lens, Vec::new());
        }
        let prop_width = prop_depth + 1;
        let verify_width = chosen_verify.graph.width;
        let packed_cap = chosen_verify.graph.packed;
        let base_total: usize = base_ceilings.iter().map(|&b| b.max(1)).sum();
        let mut spare = packed_cap.saturating_sub(base_total);
        if conf_matrix.is_none() && spare == 0 {
            return (lens, Vec::new());
        }
        // O(B) non-binding fast path: compute feasible SA lengths once and
        // return directly without hazard math, allocation, or sorting whenever
        // `spare` covers every candidate (e.g. C1..C8 with W=16).
        let mut total_feasible = 0usize;
        for (row_idx, &raw_base) in base_ceilings.iter().enumerate() {
            if raw_base.max(1) != prop_width {
                continue;
            }
            let Some(ext) = merged.rows.get(row_idx).and_then(Option::as_ref) else {
                continue;
            };
            let max_extra = ext
                .legal_phase2_ceiling
                .min(verify_width)
                .saturating_sub(prop_width)
                .min(effective_ext)
                .min(sa_ext_d)
                .min(ext.sa_tokens.len());
            lens[row_idx] = max_extra as u8;
            total_feasible = total_feasible.saturating_add(max_extra);
        }
        // With confidence we must still run unified waterfill whenever the
        // base ceilings themselves exceed `packed_cap`, even if no SA token is
        // feasible: the waterfill trims those DSpark prefixes to fit the
        // chosen verifier's packed capacity. The no-confidence fallback only
        // allocates from spare capacity and returns directly when it covers
        // every feasible SA token.
        if total_feasible <= spare && (conf_matrix.is_none() || base_total <= packed_cap) {
            return (lens, Vec::new());
        }

        if let Some(conf) = conf_matrix {
            const INLINE_NARROW_ALLOC_ROWS: usize = 32;
            let mut stack_alloc = [1usize; INLINE_NARROW_ALLOC_ROWS];
            let mut heap_alloc = if row_count > INLINE_NARROW_ALLOC_ROWS {
                vec![1usize; row_count]
            } else {
                Vec::new()
            };
            let alloc_lens: &mut [usize] = if row_count <= INLINE_NARROW_ALLOC_ROWS {
                &mut stack_alloc[..row_count]
            } else {
                &mut heap_alloc
            };
            let _ = unified_causal_waterfill(
                row_count,
                prop_depth,
                packed_cap,
                base_ceilings,
                &lens,
                |row| {
                    if let Some(&(slot, gen)) = slot_gens.and_then(|s| s.get(row)) {
                        (slot, gen)
                    } else if let Some(ext) = merged.rows.get(row).and_then(Option::as_ref) {
                        (ext.slot, i64::try_from(ext.generation).unwrap_or(0))
                    } else {
                        (row, 0)
                    }
                },
                |row, d| conf.row(row).and_then(|r| r.get(d).copied()),
                |row, sa_step| {
                    merged
                        .rows
                        .get(row)
                        .and_then(Option::as_ref)
                        .map_or(0.0, |ext| sanitized_conf(ext.hazard_for_step(sa_step)))
                },
                calibration,
                alloc_lens,
            );
            // Even when waterfill selects zero SA tokens it may still trim
            // DSpark tail prefixes to fit `packed_cap`; always publish its
            // causal prefix limits so the Narrow packer can upload them.
            let mut prefix_limits = Vec::with_capacity(row_count);
            for row in 0..row_count {
                let len = alloc_lens[row].max(1).min(verify_width);
                lens[row] = len.saturating_sub(prop_width).min(sa_ext_d) as u8;
                prefix_limits.push(len as u8);
            }
            return (lens, prefix_limits);
        }

        // Fallback binding Narrow wave (`conf_matrix == None`): allocate strictly
        // out of `spare = P_t - sum(base_ceilings)` with per-position survival
        // `h_d^D * prod_{k<=step} h_sa(k)`.
        #[derive(Clone, Copy)]
        struct SaRowFrontier {
            gain: f64,
            h_cons: f64,
            h_div: f64,
            agree_len: usize,
            row: usize,
            step: usize,
            max_extra: usize,
        }
        impl SaRowFrontier {
            const EMPTY: Self = Self {
                gain: 0.0,
                h_cons: 0.0,
                h_div: 0.0,
                agree_len: usize::MAX,
                row: 0,
                step: 0,
                max_extra: 0,
            };
            #[inline(always)]
            fn beats(&self, other: &Self) -> bool {
                match self.gain.total_cmp(&other.gain) {
                    std::cmp::Ordering::Greater => true,
                    std::cmp::Ordering::Less => false,
                    std::cmp::Ordering::Equal => (self.row, self.step) < (other.row, other.step),
                }
            }
        }
        #[inline]
        fn sift_down(heap: &mut [SaRowFrontier], len: usize, mut pos: usize) {
            let item = heap[pos];
            loop {
                let left = (pos << 1) + 1;
                if left >= len {
                    break;
                }
                let right = left + 1;
                let best = if right < len && heap[right].beats(&heap[left]) {
                    right
                } else {
                    left
                };
                if heap[best].beats(&item) {
                    heap[pos] = heap[best];
                    pos = best;
                } else {
                    break;
                }
            }
            heap[pos] = item;
        }

        const INLINE_FRONTIER_ROWS: usize = 32;
        let mut stack_heap = [SaRowFrontier::EMPTY; INLINE_FRONTIER_ROWS];
        let mut vec_heap: Vec<SaRowFrontier> = if row_count > INLINE_FRONTIER_ROWS {
            Vec::with_capacity(row_count)
        } else {
            Vec::new()
        };
        let mut heap_len = 0usize;
        for (row_idx, len_slot) in lens.iter_mut().enumerate() {
            let max_extra = usize::from(*len_slot);
            *len_slot = 0;
            if max_extra == 0 {
                continue;
            }
            let ext = merged.rows[row_idx]
                .as_ref()
                .expect("non-zero max_extra guarantees merged row exists");
            let h_d = Self::geometric_dspark_hazard(None, prop_depth);
            let h_cons = f64::from(ext.sa_hazard).clamp(0.05, 0.999);
            let h_div = f64::from(ext.sa_diverged_hazard)
                .clamp(0.05, 0.999)
                .min(h_cons);
            let agree_len = usize::from(ext.sa_agree_len);
            let h0 = if 0 < agree_len { h_cons } else { h_div };
            let first_gain = h_d.powi(prop_depth as i32) * h0;
            let entry = SaRowFrontier {
                gain: first_gain,
                h_cons,
                h_div,
                agree_len,
                row: row_idx,
                step: 0,
                max_extra,
            };
            if row_count <= INLINE_FRONTIER_ROWS {
                stack_heap[heap_len] = entry;
                heap_len += 1;
            } else {
                vec_heap.push(entry);
            }
        }
        let heap: &mut [SaRowFrontier] = if row_count <= INLINE_FRONTIER_ROWS {
            &mut stack_heap[..heap_len]
        } else {
            heap_len = vec_heap.len();
            &mut vec_heap
        };
        for pos in (0..heap_len / 2).rev() {
            sift_down(heap, heap_len, pos);
        }
        while spare > 0 && heap_len > 0 {
            let top = heap[0];
            let next_len = usize::from(lens[top.row]) + 1;
            if next_len <= sa_ext_d {
                lens[top.row] = next_len as u8;
                spare -= 1;
            }
            let next_step = top.step + 1;
            if next_step < top.max_extra && next_len < sa_ext_d {
                let h_next = if next_step < top.agree_len {
                    top.h_cons
                } else {
                    top.h_div
                };
                heap[0] = SaRowFrontier {
                    gain: top.gain * h_next,
                    h_cons: top.h_cons,
                    h_div: top.h_div,
                    agree_len: top.agree_len,
                    row: top.row,
                    step: next_step,
                    max_extra: top.max_extra,
                };
                sift_down(heap, heap_len, 0);
            } else {
                heap_len -= 1;
                if heap_len > 0 {
                    heap[0] = heap[heap_len];
                    sift_down(heap, heap_len, 0);
                }
            }
        }
        (lens, Vec::new())
    }

    #[cfg(test)]
    pub(crate) fn allocate_narrow_sa_lengths(
        &self,
        merged: &NarrowSaMergedBatch,
        base_ceilings: &[usize],
        chosen_verify: &NamedSpecGraph,
        sa_ext_d: usize,
        conf_matrix: Option<&crate::session::FeedbackMatrix>,
    ) -> Vec<u8> {
        self.allocate_narrow_sa_plan(
            merged,
            base_ceilings,
            None,
            chosen_verify,
            sa_ext_d,
            conf_matrix,
            None,
        )
        .0
    }

    /// Pack and upload bit-identical Narrow Phase-2 SA tensors
    /// (`sa_extension_drafts`, `sa_extension_lengths`, `speculative_prefix_limits`)
    /// from the lockstep-agreed `(merged, agreed_sa_lens)`, arm per-rank owned
    /// post-commit accounting (`observe_commit`), and return the updated
    /// per-row ceilings and total row count for Engram + commit decoding.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn stage_and_upload_narrow_phase2_with(
        &mut self,
        buffers: SaExtensionBuffers,
        merged: &NarrowSaMergedBatch,
        base_ceilings: &[usize],
        agreed_sa_lens: &[u8],
        chosen_verify: &NamedSpecGraph,
        sa_ext_d: usize,
        owned_slot_gens: &[Option<(usize, u64)>],
        upload: impl FnOnce(&[u8], &mut [(u64, usize, usize)]) -> Result<()>,
    ) -> Result<NarrowSaUploadOutcome> {
        let mut updated_prefix_limits = vec![1usize; base_ceilings.len()];
        let (total_rows, dirty_prefix_bytes) = self.stage_and_upload_narrow_phase2_into(
            buffers,
            merged,
            base_ceilings,
            agreed_sa_lens,
            &[],
            chosen_verify,
            sa_ext_d,
            owned_slot_gens,
            &mut updated_prefix_limits,
            upload,
        )?;
        Ok(NarrowSaUploadOutcome {
            updated_prefix_limits,
            total_rows,
            dirty_prefix_bytes,
        })
    }

    fn record_narrow_pending_round(
        &mut self,
        dspark_depth: usize,
        owned_slot_gens: &[Option<(usize, u64)>],
        sa_lengths: &[i32],
        triggered_lanes: u64,
        draft_tokens: u64,
        h2d_bytes: u64,
    ) {
        self.pending_round.clear();
        self.pending_grammar_forced.clear();
        for (sub_row, &slot_gen) in owned_slot_gens.iter().enumerate() {
            let (slot, generation) = slot_gen.unwrap_or((usize::MAX, u64::MAX));
            let sa_offered = sa_lengths
                .get(sub_row)
                .copied()
                .and_then(|v| usize::try_from(v).ok())
                .unwrap_or(0);
            let (match_len, agree_len, near_recency, regime) = if sa_offered > 0 {
                self.narrow_owned_match_lens
                    .iter()
                    .find(|&&(row, _, _, _, _)| row == sub_row)
                    .map_or(
                        (0, SUFFIX_AGREE_SINGLE, false, SaHazardRegime::Prose),
                        |&(_, m, a, n, r)| (m, a, n, r),
                    )
            } else {
                (0, SUFFIX_AGREE_SINGLE, false, SaHazardRegime::Prose)
            };
            self.pending_round.push(PendingSaLane {
                slot,
                generation,
                dspark_offered: dspark_depth,
                sa_offered,
                match_len,
                agree_len,
                near_recency,
                regime,
            });
        }
        self.narrow_owned_match_lens.clear();
        self.pending_triggered_lanes = triggered_lanes;
        self.pending_draft_tokens = draft_tokens;
        self.pending_h2d_bytes = h2d_bytes;
        self.pending_active = true;
    }
}

/// Compact per-owned-row SA tail candidate exchanged across Narrow TP4 ranks
/// at the Phase-1 midpoint (zero prompt replication).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct NarrowSaOwnedRow {
    pub(crate) row_idx: usize,
    pub(crate) slot: usize,
    pub(crate) generation: u64,
    pub(crate) legal_phase2_ceiling: usize,
    pub(crate) sa_hazard: f32,
    pub(crate) sa_diverged_hazard: f32,
    pub(crate) sa_agree_len: u8,
    pub(crate) sa_tokens: Vec<u32>,
}

impl NarrowSaOwnedRow {
    /// Per-position SA survival hazard at 0-based SA offset `sa_step`:
    /// consistent hazard while `sa_step < sa_agree_len`, diverged hazard
    /// at and beyond the branch point.
    #[inline]
    pub(crate) fn hazard_for_step(&self, sa_step: usize) -> f32 {
        if sa_step < usize::from(self.sa_agree_len) {
            self.sa_hazard
        } else {
            self.sa_diverged_hazard
        }
    }
}

/// Fleet-wide merged Narrow SA candidate batch identical across all `W` ranks.
#[derive(Clone, Debug)]
pub(crate) struct NarrowSaMergedBatch {
    pub(crate) prop_depth: usize,
    pub(crate) sa_ext_depth: usize,
    pub(crate) rows: Vec<Option<NarrowSaOwnedRow>>,
}

/// Result of staging and uploading a Narrow Phase-2 SA wave.
#[cfg(test)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct NarrowSaUploadOutcome {
    pub(crate) updated_prefix_limits: Vec<usize>,
    pub(crate) total_rows: usize,
    pub(crate) dirty_prefix_bytes: Option<usize>,
}

#[cfg(test)]
mod tests;
