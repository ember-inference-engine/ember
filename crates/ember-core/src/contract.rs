//! The package's graph contracts: what each graph wants staged, and from where.
//!
//! A package carries, in plaintext near the end of the file, one record per graph:
//!
//! ```text
//! 32 <len> field 6, a GraphContract
//!   0a <len> "prefill64" 1: name
//!   12 <len> 2: an input
//!     0a <len> "request_state_rows" 1: buffer name
//!     10 <varint> 2: ValueSource
//!     18 <varint> 3: InputIndexing
//!     20 <sint64> (optional) 4: value_offset, a shift inside the row
//!     28 <sint64> (optional) 5: padding, what unused entries hold
//!     32 <len> (optional) 6: tensor, for a named vision tensor
//!   3a <len> (optional) 7: pending_token, a StateView whose field 1
//!                                  names the persistent device page the graph
//!                                  consumes as its next-token input
//!   40 <varint> 8: GraphOperation (INIT..SCORED_PREFILL)
//! ```
//!
//! That is the runtime's binding table, and it is the only place that says which
//! buffer a graph reads a value from: `request_state_rows <- 15` is
//! `LiveStateRows`, `row_slot_ids <- 2` is `RequestSlot`, and so on.
//!
//! Field 3 is the *indexing*, not a row number: `SCALAR` (1) is one value,
//! `SUBMISSION_ROW` (2) is one entry per submitted request, `REQUEST_ROW` (3) one
//! per request slot, `PACKED_TOKEN` (4) one per token, `ACTIVE_ROW` (5) one per
//! active lane. `helios/src/model/packing.rs` reads it the same way, and it is
//! what decides where a value lands: `slot * width` for a request row, `row *
//! width` for a submission, `token * width` for tokens. A replay that
//! does not read it can only guess from a capture of the reference package, which
//! is why a capture of another lane's package staged nothing.
//!
//! The records are not length-delimited as a block, so the parser scans for the
//! longest run of adjacent, individually valid records. Records that fail
//! validation are skipped rather than fatal: this is a decoder for a format whose
//! schema was recovered empirically, and being strict would make it useless on the
//! first package that adds a field.

use crate::pb::{fields, Val};

/// Upstream `ValueSource::SPECULATIVE_PREFIX_LIMIT`; Ember's own audio dialect
/// reuses the same wire number for `AudioTensor`. The buffer name decides the
/// meaning: upstream's packed speculative graphs bind exactly
/// [`SPECULATIVE_PREFIX_LIMIT_BUFFER`], while every audio tensor is named
/// `audio_*`.
pub const SPECULATIVE_PREFIX_LIMIT: u64 = 40;
/// The one buffer an upstream packed speculative graph binds as source 40.
pub const SPECULATIVE_PREFIX_LIMIT_BUFFER: &str = "speculative_prefix_limits";

/// One graph's declared inputs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GraphContract {
    pub name: String,
    /// Field 8: the graph's operation `INIT`, `PREFILL`, `SNAPSHOT`,...,
    /// `AUDIO`). The staging code needs it because a `Constant` source means
    /// different values for an init and a snapshot, and an audio tower carries
    /// no prompt tokens of its own.
    pub kind: u64,
    /// Field 4: how many state rows one request occupies.
    pub state_rows_per_request: u64,
    /// Field 5: the graph's completion draft cursor. Its `lag_tokens` is the
    /// package-declared gap between committed consumption and the draft cache
    /// (`0` for upstream ABI 6's speculative family, absent for a graph with
    /// no cursor). `None` means no cursor field; the admission record's own
    /// cursor then decides the lane's lag.
    pub draft_cursor_lag: Option<u64>,
    /// Field 7: the persistent device page this graph consumes as its next-token
    /// input. This is not a host-frame binding: the page is written by the
    /// previous launch's sampler and read directly by the graph, so staging a
    /// fail-closed sentinel into it would replace the token the graph is meant
    /// to consume. `None` when the graph takes its token from a host input
    /// (`ValueSource::PendingToken`) or does not consume one at all.
    pub pending_token: Option<String>,
    pub inputs: Vec<ContractInput>,
}

/// One buffer a graph reads, and the runtime value that fills it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContractInput {
    pub name: String,
    /// `ValueSource` enum value from the generated protobuf.
    pub source: u64,
    /// Field 3: `InputIndexing`, which decides where the value lands and how many
    /// entries it covers.
    pub indexing: u64,
    /// Field 4: a shift inside the row, `sint64`.
    pub value_offset: i64,
    /// Field 5: what entries a request does not fill hold, `sint64`.
    pub padding: i64,
    /// Field 6: a named vision or audio tensor, when the source is a tensor.
    pub tensor: Option<String>,
}

impl ContractInput {
    /// Upstream ABI 6's packed-speculative ceiling row: an immutable int32
    /// submission row of per-request verification prefixes. Ember's audio
    /// dialect shares wire number 40, so the declared buffer name is part of
    /// the test; both spellings are signed package facts.
    #[must_use]
    pub fn is_speculative_prefix_limit(&self) -> bool {
        self.source == SPECULATIVE_PREFIX_LIMIT && self.name == SPECULATIVE_PREFIX_LIMIT_BUFFER
    }

    /// Ember's additive audio tensors also use source 40, and every one is
    /// named `audio_*`; a packed speculative ceiling row never is.
    #[must_use]
    pub fn is_audio_tensor(&self) -> bool {
        self.source == SPECULATIVE_PREFIX_LIMIT && self.name.starts_with("audio_")
    }

    /// The enum name, for readers who do not keep the protobuf in their head.
    #[must_use]
    pub fn source_name(&self) -> &'static str {
        if self.is_speculative_prefix_limit() {
            return "SpeculativePrefixLimit";
        }
        // Names are the upstream enum's, lowercased and run together, so a reader
        // can grep `helios/proto/runtime_package.proto` for the same word.
        match self.source {
            0 => "Unspecified",
            1 => "Constant",
            2 => "RequestSlot",
            3 => "RequestGeneration",
            4 => "LiveRows",
            5 => "QueryLength",
            6 => "SampleEnabled",
            7 => "PromptToken",
            8 => "PendingToken",
            9 => "PromptAndPendingToken",
            10 => "PromptPosition",
            11 => "ImageFeatureIndex",
            12 => "ImageLeftContext",
            13 => "ImageRightContext",
            14 => "PageTable",
            15 => "LiveStateRows",
            16 => "LiveStateRow",
            17 => "PrefixStateRow",
            18 => "SnapshotStateRow",
            19 => "ConsumedTokens",
            20 => "SnapshotConsumedTokens",
            21 => "PrefillRow",
            22 => "SamplingSeed",
            23 => "SamplingParameters",
            24 => "SamplingTopK",
            25 => "MaxNewTokens",
            26 => "EosTokenIds",
            27 => "EosCount",
            28 => "PromptHistogram",
            29 => "GrammarMask",
            30 => "GrammarEnabled",
            31 => "CopyTokenIds",
            32 => "CopyTokenCount",
            33 => "CopyConsumedTokens",
            34 => "CopyGeneration",
            35 => "CopyGrammarMask",
            36 => "CopyGrammarCount",
            37 => "ImageTensor",
            38 => "ImageFeatureSlot",
            39 => "PromptTargetToken",
            40 => "AudioTensor",
            _ => "?",
        }
    }
}

/// The `InputIndexing` name for a contract's field 3.
#[must_use]
pub fn indexing_name(v: u64) -> &'static str {
    match v {
        0 => "Unspecified",
        1 => "Scalar",
        2 => "SubmissionRow",
        3 => "RequestRow",
        4 => "PackedToken",
        5 => "ActiveRow",
        _ => "?",
    }
}

/// The `GraphOperation` name for a contract's field 8.
#[must_use]
pub fn kind_name(v: u64) -> &'static str {
    match v {
        0 => "Unspecified",
        1 => "Init",
        2 => "Restore",
        3 => "Snapshot",
        4 => "Prefill",
        5 => "Decode",
        6 => "Resume",
        7 => "Vision",
        8 => "Speculative",
        9 => "Mixed",
        10 => "Proposal",
        11 => "Verification",
        12 => "ScoredPrefill",
        13 => "Audio",
        _ => "?",
    }
}

/// The package's model contract: the envelope that carries the graph contracts
/// plus the runtime's own configuration.
///
/// This is the declaration a synthesiser needs and a capture can never carry:
/// the vocabulary, the vision capacities and image layout, and the cache's page
/// size. `page_tokens` in particular is per package (16 here, 32 for the
/// reference), and guessing it shifts every page-table index.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelContract {
    pub version: u64,
    pub vocabulary: u64,
    pub vision: VisionCapacity,
    pub cache: CacheContract,
    pub frontend: FrontendContract,
    /// Ember's additive audio surface (field 8, version 1). Absent on every
    /// text/image-only package; an unknown nonzero version is retained so
    /// admission can refuse it rather than silently dropping the request.
    pub audio: Option<AudioCapacity>,
    pub graphs: Vec<GraphContract>,
}

/// `VisionCapacity`: what the vision graphs are sized for.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VisionCapacity {
    pub features_per_request: u64,
    pub max_images: u64,
    pub patches_per_feature: u64,
    pub patch_capacities: Vec<u64>,
    pub feature_slots: u64,
}

/// `AudioCapacity`: the request-owned mel staging and published feature arena.
///
/// This is Ember's versioned runtime contract for the buffers packager already
/// emits. Current packager does not emit this block; an audio graph without it
/// is not servable. Fields 2..=8 mirror `AudioPlan`; fields 9..=11 carry the
/// checkpoint's audio span markers so the prompt and scatter agree.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AudioCapacity {
    pub version: u64,
    pub feature_slots: u64,
    pub soft_tokens_per_request: u64,
    pub mel_frames_per_request: u64,
    pub mel_bins: u64,
    pub samples_per_request: u64,
    pub sample_rate: u64,
    pub soft_token_buckets: Vec<u64>,
    pub audio_token: u32,
    pub boa_token: u32,
    pub eoa_token: u32,
}

/// `CacheContract`: the page size and the buffers that hold page tables.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CacheContract {
    /// Tokens one KV page holds. A page table indexed with the wrong value
    /// describes pages that do not exist.
    pub page_tokens: u64,
    pub page_tables: Vec<PageTableView>,
    /// Count only: the region kinds are not needed to stage a text request.
    pub regions: usize,
}

/// `PageTableView`: which buffer holds a page table, and where its rows start.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PageTableView {
    pub buffer: String,
    pub page_offset: u64,
}

/// `ImageSpan` (`ImageTokenLayout.span`): the prompt envelope one image
/// occupies. `interior_tokens` are the per-row delimiters (one
/// `<|image_newline|>` per merged row in DeepSeek V4.1); `unscoped_tokens` are
/// image control ids that may appear outside a span.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ImageSpanContract {
    pub start_token: u32,
    pub end_token: u32,
    pub max_tokens: u64,
    pub interior_tokens: Vec<u32>,
    pub unscoped_tokens: Vec<u32>,
}

/// `ToolParser` (`runtime_package.proto:375-379`): the family's tool-call
/// grammar. The official runtime selects the parser from `kind` and the
/// renderer's tag spelling from `tag_separator`; Ember must not infer either
/// from an asset when the package declares it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ToolParserContract {
    /// `ToolParserKind`: 1 QwenCoder, 2 GlmArgumentTags, 3 Dsml, 4 Xtml,
    /// 5 MiniMaxXml, 6 GemmaCall, 7 Atem (`helios/src/model/contract.rs:63`).
    pub kind: u64,
    pub wrapping_newlines: u64,
    pub tag_separator: String,
}

/// `ReasoningParser` (`runtime_package.proto:386-392`): the spellings a
/// reasoning block opens and closes with.
///
/// A patched-schema package writes an `ImageSettings` wrapper at the same tag
/// (see [`frontend_of`]); this parse is strict enough to leave that arm alone
/// (its profiles are messages, not the varint `kind` and string markers here).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ReasoningParserContract {
    /// `ReasoningParserKind`: 1 think-tags (`helios/src/model/contract.rs`).
    pub kind: u64,
    pub open: String,
    pub close: String,
    pub wrapping_newlines: u64,
    pub terminal_markers: Vec<String>,
}

/// `PrefixBoundary` (`runtime_package.proto:393-401`): the leading turns the
/// encoder keeps verbatim instead of re-rendering.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PrefixBoundaryContract {
    pub roles: Vec<String>,
    pub append_role: Option<String>,
    pub continue_final_message: bool,
    pub minimum_messages: u64,
    pub required_start: String,
    pub required_end: String,
    pub required_marker: String,
}

/// `TokenizerSettings` (`runtime_package.proto:469-477`): the checkpoint's
/// special-token spellings. The official frontend seeds its template context
/// from these and resolves the literal-completion BOS id from `bos_token`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TokenizerSettings {
    pub bos_token: Option<String>,
    pub eos_token: Option<String>,
    pub unk_token: Option<String>,
    pub sep_token: Option<String>,
    pub pad_token: Option<String>,
    pub cls_token: Option<String>,
    pub mask_token: Option<String>,
    pub additional_special_tokens: Vec<String>,
}

/// `FrontendContract`: how a prompt is rendered and tokenised.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FrontendContract {
    /// `ToolParser`: the prompt's tool-call grammar and its tag separator.
    pub tools: Option<ToolParserContract>,
    /// `ReasoningParser`: the reasoning block's open/close markers. Absent on
    /// the patched schema whose field 2 is an `ImageSettings` wrapper.
    pub reasoning: Option<ReasoningParserContract>,
    /// `rejected_tokens`: input ids this frontend excludes. The text-only
    /// DeepSeek V4.1 contract names the image placeholder (129264) so a prompt
    /// cannot smuggle an image span into a package with no vision tower
    /// (`helios/src/model/prompt.rs:45-50`).
    pub rejected_tokens: Vec<u32>,
    /// `message_end_markers`: the spellings a finished assistant turn may end
    /// with. The official parser uses them to bound a turn; the DSML encoder
    /// emits EOS, which is one of them.
    pub message_end_markers: Vec<String>,
    /// `PrefixBoundary`: the leading turns kept verbatim by the encoder.
    pub prefix_boundary: Option<PrefixBoundaryContract>,
    /// `ImagePreparationKind`: 1 Qwen, 2 Mimo, 3 Deepseek, 4 Moonvit, 5 Step.
    pub image_preparation: Option<u64>,
    /// `ImageLayoutKind`: the tensor layout the vision graphs consume.
    pub image_layout: Option<u64>,
    /// mRoPE axes; three for text-and-image in Qwen3-VL.
    pub position_dimensions: u64,
    /// The one token that stands for one merged image feature.
    pub image_token: Option<u64>,
    /// The image span envelope (`ImageTokenLayout.span`). Present on the
    /// DeepSeek V4.1 row-major frontend, whose span is not a run of one token.
    pub image_span: Option<ImageSpanContract>,
    pub assistant_marker: String,
    /// Gemma 4's image profile (`f2.f9` in format 4, `f2.f11` in the patched
    /// v6 schema): patch side, pooling window and the processor's soft-token
    /// budget. The image span is the run the processor expands `<|image|>`
    /// into, bounded by these three numbers.
    pub image_patch: Option<u64>,
    pub image_pool: Option<u64>,
    pub image_soft_tokens: Option<u64>,
    /// The begin/end image delimiter token ids (`f2.f9.5/.6`, or
    /// `f2.f11.5/.6` in the patched v6 schema).
    pub boi_token: Option<u64>,
    pub eoi_token: Option<u64>,
}

/// `ImageLayoutKind`, by the name the runtime's packing code uses.
///
/// Tags 1..7 are the upstream `runtime_package.proto` enum, where 7 is the
/// DeepSeek V4.1 row-major profile and 3 is the older DeepSeek V4 profile.
/// Tags 8..11 are the local/patched schema ember has served Gemma packages
/// with (8/10 SigLIP, 9/11 Gemma 4), which reuse upstream's Glm/Bracketed
/// numbers; they are kept because real packages carry them. A tag ember has no
/// processor for still refuses by name rather than falling into the Qwen path.
#[must_use]
pub fn image_layout_name(v: u64) -> &'static str {
    match v {
        0 => "Unspecified",
        1 => "Qwen",
        2 => "Mimo",
        3 => "Deepseek",
        4 => "Moonvit",
        5 => "Step",
        6 => "Radio",
        7 => "DeepseekRowMajor",
        8 => "Siglip",
        9 => "Gemma4",
        10 => "Siglip",
        11 => "Gemma4",
        _ => "?",
    }
}

/// The frontend settings the package declares for itself.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FrontendSettings {
    /// `prompt_encoder`: 0 Jinja, 1 DeepSeek V4, 2 DeepSeek V4.1
    /// (`runtime_package.proto:460-464`). `None` is a package that predates
    /// the field; those packages keep the declaration-driven selection.
    pub prompt_encoder: Option<u64>,
    /// `template_encoding`: 0 text, 1 token segments
    /// (`runtime_package.proto:465-468`). Ember renders text only; a package
    /// that declares token segments is refused rather than rendered wrong.
    pub template_encoding: Option<u64>,
    /// The checkpoint's special-token spellings. `bos_token` resolves a literal
    /// completion's leading id (`helios/src/frontend/mod.rs:458-462`).
    pub tokenizer: TokenizerSettings,
    /// The runtime's stop ids. Staging none means a request that reaches its
    /// natural end runs to the token budget instead.
    pub eos_token_ids: Vec<u32>,
    /// `image_placeholder_token_id`: the token a rendered prompt carries for one
    /// image, when the frontend uses an id rather than text.
    pub image_placeholder_token: Option<u32>,
    pub image: Option<ImageSettings>,
}

/// `QwenImageSettings`: the processor's own bounds and ids.
///
/// This is the `ImageSettings` oneof's field 1. Its presence is the arm
/// declaration: the reference processor validates every declared arm, including
/// one whose fields are all protobuf defaults, so callers must not infer
/// presence from a non-zero value.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct QwenImage {
    pub min_pixels: u64,
    pub max_pixels: u64,
    /// Side of the position table the resampler samples from.
    pub position_side: u32,
    pub image_token_id: u32,
    pub video_token_id: u32,
}

impl QwenImage {
    /// `helios/src/frontend/images/qwen.rs::QwenProcessor::load`.
    pub fn validate(&self) -> Result<(), String> {
        if self.min_pixels == 0
            || self.max_pixels < self.min_pixels
            || self.position_side != 48
            || self.image_token_id == self.video_token_id
        {
            return Err(format!(
                "invalid prepared Qwen image settings: min_pixels {}, max_pixels {}, \
                 position_side {}, image_token_id {}, video_token_id {}",
                self.min_pixels,
                self.max_pixels,
                self.position_side,
                self.image_token_id,
                self.video_token_id
            ));
        }
        Ok(())
    }
}

/// The `ImageSettings` oneof: exactly one processor profile, when declared.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ImageSettings {
    /// The Qwen arm (oneof field 1), present even when every value is zero.
    pub qwen: Option<QwenImage>,
    /// Gemma 4's profile (`f2.f9` in format 4, `f2.f11` in the patched v6
    /// schema), when the package declares one.
    pub gemma4: Option<Gemma4Image>,
    /// The pinned upstream `f2.f9` `PatchMergeImageSettings`, when declared.
    pub patch_merge: Option<PatchMergeImage>,
    /// The local format-6 Gemma 4 dialect that reuses oneof field 9, when
    /// declared (patch 16 and field 2 = patch area).
    pub gemma4_v6: Option<PatchMergeGemma4V6>,
    /// The current schema's SigLIP profile (`f2.f10`), when declared.
    pub siglip: Option<SiglipImage>,
    /// The DeepSeek V4.1 row-major profile (`f2.f7`), when declared.
    pub deepseek_row_major: Option<DeepseekRowMajorImage>,
    /// The image placeholder token id, from whichever arm declares one.
    pub image_token_id: Option<u32>,
}

/// The `SiglipImageSettings` a format-6 package declares in `ImageSettings`
/// oneof field 10. The reference resizes every image to the square
/// `image_size`, cuts it into `patch`-side patches, and the tower's spatial
/// pool turns every `patches / image_seq_length` patches into one text token.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SiglipImage {
    pub image_size: u64,
    pub patch: u64,
    pub image_token_id: Option<u32>,
    pub image_seq_length: u64,
}

/// The `DeepseekRowMajorImageSettings` a package declares in `ImageSettings`
/// oneof field 7 (the DeepSeek V4.1 profile).
///
/// The reference validates `min_pixels` in 1..=64 Mi, `max_tokens` in 4..=1024
/// (and `max_width_height_ratio`, when present, non-zero). Patch 14 and merge 3
/// are the tower's fixed geometry, not declared here.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DeepseekRowMajorImage {
    pub min_pixels: u64,
    pub max_tokens: u64,
    pub max_width_height_ratio: Option<u64>,
}

impl DeepseekRowMajorImage {
    /// `helios/src/frontend/images/deepseek_row_major.rs:validate`.
    pub fn validate(&self) -> Result<(), String> {
        if self.min_pixels == 0
            || !(4..=1024).contains(&self.max_tokens)
            || self.min_pixels > 64 * 1024 * 1024
            || self.max_width_height_ratio == Some(0)
        {
            return Err(format!(
                "invalid row-major image resize settings: min_pixels {}, max_tokens {}, \
                 max_width_height_ratio {:?}",
                self.min_pixels, self.max_tokens, self.max_width_height_ratio
            ));
        }
        Ok(())
    }
}

/// The pinned upstream `PatchMergeImageSettings` (`oneof` field 9).
///
/// `helios/src/frontend/images/patch_merge.rs:14-29` accepts a 14-pixel patch
/// side, a non-zero minimum pixel budget, `max_pixels >= min_pixels`, finite
/// means, finite positive standard deviations, and three non-empty, pairwise
/// distinct envelope tokens. It does **not** require an identity
/// normalisation: its own CLIP test uses `mean = [0.48145466,...]` and
/// `std = [0.26862954,...]`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PatchMergeImage {
    pub patch_size: u32,
    pub min_pixels: u64,
    pub max_pixels: u64,
    /// Exactly three declared `image_mean` values, all finite.
    pub mean_is_finite: bool,
    /// Exactly three declared `image_std` values, all finite and positive.
    pub std_is_positive: bool,
    /// `image_token`, `start_token` and `end_token` are non-empty and distinct.
    pub tokens_are_distinct: bool,
}

impl PatchMergeImage {
    /// The reference check, in the reference's order.
    pub fn validate(&self) -> Result<(), String> {
        if self.patch_size != 14
            || self.min_pixels == 0
            || self.max_pixels < self.min_pixels
            || !self.mean_is_finite
            || !self.std_is_positive
            || !self.tokens_are_distinct
        {
            return Err(format!(
                "invalid temporal patch-merge image settings: patch_size {}, min_pixels {}, \
                 max_pixels {}, mean_is_finite {}, std_is_positive {}, tokens_are_distinct {}",
                self.patch_size,
                self.min_pixels,
                self.max_pixels,
                self.mean_is_finite,
                self.std_is_positive,
                self.tokens_are_distinct
            ));
        }
        Ok(())
    }

    /// Largest patch count implied by the pixel budget: `max_pixels / patch^2`.
    #[must_use]
    pub fn max_patches(&self) -> u64 {
        let patch = u64::from(self.patch_size);
        let Some(area) = patch.checked_mul(patch).filter(|area| *area > 0) else {
            return 0;
        };
        self.max_pixels / area
    }
}

/// The local format-6 Gemma 4 dialect that reuses oneof field 9.
///
/// The packager v6 writer encodes `patch_size = 16`, puts the patch area in
/// field 2, and puts `largest patch count * patch area` in field 3. That is not
/// the upstream `PatchMergeImageSettings` contract above (which requires patch
/// 14 and reads field 2 as `min_pixels`); the shape is recognised only when
/// both patch 16 and field 2 == 256 are present. The Gemma 4 tower does not
/// consume mean/std (`do_normalize = false`), so they are not constrained here;
/// the envelope tokens remain structural and must be distinct.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PatchMergeGemma4V6 {
    pub patch_size: u32,
    pub max_patches: u64,
    pub tokens_are_distinct: bool,
}

impl PatchMergeGemma4V6 {
    pub fn validate(&self) -> Result<(), String> {
        if self.patch_size != 16 || self.max_patches == 0 || !self.tokens_are_distinct {
            return Err(format!(
                "invalid local Gemma 4 patch-merge image settings: patch_size {}, \
                 max_patches {}, tokens_are_distinct {}",
                self.patch_size, self.max_patches, self.tokens_are_distinct
            ));
        }
        Ok(())
    }
}

/// The image processor geometry Gemma 4 declares in `f2.f9` (format 4) or
/// `f2.f11` (patched format 6). `max_soft_tokens` (280 on the E2B) is a cap: an
/// image already inside the budget keeps its resolution, and only an oversized
/// image downscales. The processor pools `pool x pool` patches into one image
/// token, so image tokens are `ceil(patches / pool^2)`, and the span is
/// bracketed with the two delimiter ids.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Gemma4Image {
    pub patch: u64,
    pub pool: u64,
    pub max_soft_tokens: u64,
    pub image_token_id: Option<u32>,
    pub boi_token_id: Option<u32>,
    pub eoi_token_id: Option<u32>,
}

/// `ServingContract`: the runtime's own sizing, next to the model contract.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ServingContract {
    pub model_id: String,
    pub identity: String,
    pub max_sequence_tokens: u64,
    pub prefill_chunk_size: u64,
    /// KV pages the package prepares.
    pub pages: u64,
    pub state_rows: u64,
    pub snapshots: u64,
    /// `page_tokens` here is the *serving* sizing; `ModelContract.cache.page_tokens`
    /// is the cache's. They agree, and both are read rather than assumed.
    pub page_tokens: u64,
    /// `ServingContract.f16` (`max_active`, optional).
    pub max_active: u64,
    pub speculative_widths: Vec<u64>,
    /// `ServingContract.f12`: the package prepares only this verification
    /// width when present.
    pub speculative_fixed_width: Option<u64>,
    /// `ServingContract.f13`: the draft carries request history across rounds.
    pub history_drafts: bool,
    /// `ServingContract.f14`: `mtp` or `copy`; empty means the default (MTP).
    pub speculative_proposal_source: String,
    /// `ServingContract.f24`: aggregate physical target rows the package
    /// prepared for speculative rounds.
    pub speculative_token_capacity: u64,
}

impl ServingContract {
    /// Parse the `ModelIndex.contract` record that contains the graph run.
    #[must_use]
    pub fn parse(bytes: &[u8]) -> Option<ServingContract> {
        let (_, run_start, _) = graph_run(bytes);
        let key = index_record(bytes, run_start)?;
        let body = field_body(bytes, key)?;
        Self::parse_record(body)
    }

    /// Parse a known `ServingContract` body (no enclosing-message scan).
    pub fn parse_record(body: &[u8]) -> Option<ServingContract> {
        let mut out = ServingContract::default();
        for f in fields(body).ok()? {
            match (f.num, f.value) {
                (1, Val::Bytes(b)) => out.model_id = String::from_utf8_lossy(b).into_owned(),
                (2, Val::Bytes(b)) => out.identity = String::from_utf8_lossy(b).into_owned(),
                (4, Val::Varint(v)) => out.max_sequence_tokens = v,
                (5, Val::Varint(v)) => out.prefill_chunk_size = v,
                (6, Val::Varint(v)) => out.pages = v,
                (7, Val::Varint(v)) => out.state_rows = v,
                (8, Val::Varint(v)) => out.snapshots = v,
                (9, Val::Varint(v)) => out.page_tokens = v,
                (16, Val::Varint(v)) => out.max_active = v,
                (11, Val::Bytes(b)) => {
                    let mut i = 0;
                    while let Ok(v) = crate::pb::read_varint(b, &mut i) {
                        out.speculative_widths.push(v);
                    }
                }
                (11, Val::Varint(v)) => out.speculative_widths.push(v),
                (12, Val::Varint(v)) => out.speculative_fixed_width = Some(v),
                (13, Val::Varint(v)) => out.history_drafts = v != 0,
                (14, Val::Bytes(b)) => {
                    out.speculative_proposal_source = String::from_utf8_lossy(b).into_owned();
                }
                (24, Val::Varint(v)) => out.speculative_token_capacity = v,
                _ => {}
            }
        }
        Some(out)
    }
}

impl FrontendSettings {
    /// Parse a known `FrontendSettings` body (format-6 `ModelIndex.f8`, or the
    /// format-4 `Info.f8` the packager writes with the same shape).
    pub fn parse_record(body: &[u8]) -> crate::Result<Self> {
        let mut out = FrontendSettings::default();
        for f in fields(body)? {
            match (f.num, f.value) {
                (1, Val::Bytes(b)) => {
                    out.tokenizer = tokenizer_settings_of(b).ok_or_else(|| {
                        crate::Error::Manifest("malformed FrontendSettings.tokenizer record".into())
                    })?;
                }
                (4, Val::Varint(v)) => out.template_encoding = Some(v),
                (5, Val::Varint(v)) => out.prompt_encoder = Some(v),
                (3, Val::Bytes(b)) => {
                    // The stop set decides when a request ends. A truncated
                    // packed list used to stop at the first bad varint and
                    // leave a shorter set; refuse the declaration instead.
                    let mut i = 0;
                    while i < b.len() {
                        let v = crate::pb::read_varint(b, &mut i)?;
                        out.eos_token_ids.push(u32::try_from(v).map_err(|_| {
                            crate::Error::Manifest(
                                "FrontendSettings.eos_token_ids entry exceeds u32".into(),
                            )
                        })?);
                    }
                }
                // The unpacked form is legal on the wire too.
                (3, Val::Varint(v)) => out.eos_token_ids.push(u32::try_from(v).map_err(|_| {
                    crate::Error::Manifest(
                        "FrontendSettings.eos_token_ids entry exceeds u32".into(),
                    )
                })?),
                (6, Val::Varint(v)) => {
                    out.image_placeholder_token = Some(u32::try_from(v).map_err(|_| {
                        crate::Error::Manifest(
                            "FrontendSettings.image_placeholder_token exceeds u32".into(),
                        )
                    })?);
                }
                (2, Val::Bytes(b)) => {
                    out.image = Some(image_settings_of(b).ok_or_else(|| {
                        crate::Error::Manifest("malformed FrontendSettings.image profile".into())
                    })?);
                }
                _ => {}
            }
        }
        Ok(out)
    }
}

/// Decode `TokenizerSettings` (`runtime_package.proto:469-477`). Fields 1..7
/// are optional spellings; field 8 is a message whose field 1 repeats.
/// `None` is a malformed wire body: the old default made a damaged record
/// indistinguishable from a package that declares no spellings.
fn tokenizer_settings_of(body: &[u8]) -> Option<TokenizerSettings> {
    let mut out = TokenizerSettings::default();
    for f in fields(body).ok()? {
        match (f.num, f.value) {
            (number @ 1..=7, Val::Bytes(b)) => {
                let text = String::from_utf8_lossy(b).into_owned();
                match number {
                    1 => out.bos_token = Some(text),
                    2 => out.eos_token = Some(text),
                    3 => out.unk_token = Some(text),
                    4 => out.sep_token = Some(text),
                    5 => out.pad_token = Some(text),
                    6 => out.cls_token = Some(text),
                    _ => out.mask_token = Some(text),
                }
            }
            (8, Val::Bytes(b)) => {
                for value in fields(b).ok()? {
                    if value.num == 1 {
                        if let Some(spelling) = value.as_bytes() {
                            out.additional_special_tokens
                                .push(String::from_utf8_lossy(spelling).into_owned());
                        }
                    }
                }
            }
            _ => {}
        }
    }
    Some(out)
}

/// Decode `ToolParser` (`runtime_package.proto:375-379`). `None` is a
/// malformed wire body; an unknown field is ignored as protobuf requires.
fn tool_parser_of(body: &[u8]) -> Option<ToolParserContract> {
    let mut out = ToolParserContract::default();
    for f in fields(body).ok()? {
        match (f.num, f.value) {
            (1, Val::Varint(v)) => out.kind = v,
            (2, Val::Varint(v)) => out.wrapping_newlines = v,
            (3, Val::Bytes(b)) => {
                out.tag_separator = String::from_utf8_lossy(b).into_owned();
            }
            _ => {}
        }
    }
    Some(out)
}

/// What the field-2 body is. The upstream schema puts `ReasoningParser` here;
/// the patched schema reuses the tag for an `ImageSettings` wrapper.
enum Field2Decode {
    Reasoning(ReasoningParserContract),
    ImageSettings,
    /// A wire body that is neither shape. Refused rather than read as an
    /// absent declaration: a wrong decode on both sides of a diff would
    /// otherwise compare equal and pass the export gate.
    Malformed,
}

/// Decode `ReasoningParser` (`runtime_package.proto:386-392`) when the field-2
/// body is that message.
///
/// A wrapper's sub-fields are messages (oneof profiles 1, 8, 9, 10, 11), while
/// this message's `kind` is a varint and its `open`/`close`/
/// `terminal_markers` are strings. A body that mixes the two shapes, or has a
/// field outside both, is malformed, not an absent reasoning parser.
fn reasoning_parser_of(body: &[u8]) -> Field2Decode {
    let fields = match fields(body) {
        Ok(fields) => fields,
        Err(_) => return Field2Decode::Malformed,
    };
    let mut out = ReasoningParserContract::default();
    let mut image = false;
    let mut reasoning = false;
    for f in fields {
        match (f.num, f.value) {
            (1, Val::Varint(v)) => {
                out.kind = v;
                reasoning = true;
            }
            (2, Val::Bytes(b)) => match std::str::from_utf8(b) {
                Ok(text) => {
                    out.open = text.to_owned();
                    reasoning = true;
                }
                Err(_) => return Field2Decode::Malformed,
            },
            (3, Val::Bytes(b)) => match std::str::from_utf8(b) {
                Ok(text) => {
                    out.close = text.to_owned();
                    reasoning = true;
                }
                Err(_) => return Field2Decode::Malformed,
            },
            (4, Val::Varint(v)) => {
                out.wrapping_newlines = v;
                reasoning = true;
            }
            (5, Val::Bytes(b)) => match std::str::from_utf8(b) {
                Ok(text) => {
                    out.terminal_markers.push(text.to_owned());
                    reasoning = true;
                }
                Err(_) => return Field2Decode::Malformed,
            },
            // The image wrapper's oneof profiles. Field 1 is Qwen; 8/10 are
            // SigLIP and 9/11 are Gemma 4 in the two schemas.
            (1 | 8 | 9 | 10 | 11, Val::Bytes(_)) => image = true,
            _ => return Field2Decode::Malformed,
        }
    }
    if image && reasoning {
        return Field2Decode::Malformed;
    }
    if image || !reasoning {
        return Field2Decode::ImageSettings;
    }
    if out.kind == 0
        && out.open.is_empty()
        && out.close.is_empty()
        && out.terminal_markers.is_empty()
    {
        // An empty declaration is not a reasoning parser; the wrapper owns the
        // tag when the package declares no parser.
        return Field2Decode::ImageSettings;
    }
    Field2Decode::Reasoning(out)
}

/// Decode `PrefixBoundary` (`runtime_package.proto:393-401`). `None` is a
/// malformed wire body.
fn prefix_boundary_of(body: &[u8]) -> Option<PrefixBoundaryContract> {
    let mut out = PrefixBoundaryContract::default();
    for f in fields(body).ok()? {
        match (f.num, f.value) {
            (1, Val::Bytes(b)) => out.roles.push(String::from_utf8_lossy(b).into_owned()),
            (2, Val::Bytes(b)) => out.append_role = Some(String::from_utf8_lossy(b).into_owned()),
            (3, Val::Varint(v)) => out.continue_final_message = v != 0,
            (4, Val::Varint(v)) => out.minimum_messages = v,
            (5, Val::Bytes(b)) => out.required_start = String::from_utf8_lossy(b).into_owned(),
            (6, Val::Bytes(b)) => out.required_end = String::from_utf8_lossy(b).into_owned(),
            (7, Val::Bytes(b)) => {
                out.required_marker = String::from_utf8_lossy(b).into_owned();
            }
            _ => {}
        }
    }
    Some(out)
}

/// The `ModelIndex.contract` key: the record whose body contains the graph run.
fn index_record(bytes: &[u8], run_start: usize) -> Option<usize> {
    (run_start.saturating_sub(1 << 20)..run_start)
        .rev()
        .find(|p| {
            bytes[*p] == 0x52 && {
                let mut at = *p + 1;
                match crate::pb::read_varint(bytes, &mut at) {
                    Ok(len) => {
                        let end = at.saturating_add(usize::try_from(len).unwrap_or(usize::MAX));
                        at <= run_start && run_start < end
                    }
                    Err(_) => false,
                }
            }
        })
}

/// Parse the `FrontendSettings` (`ModelIndex` field 8) that encloses the serving
/// contract.
///
/// Walked from the inside out like the model contract: the serving contract is
/// `ModelIndex` field 10, and the fields before it are each a length-delimited
/// record whose declared length ends exactly where the next one starts, so the
/// frontend is found by key (`0x42`) rather than by offset.
#[must_use]
pub fn parse_frontend_settings(bytes: &[u8]) -> Option<FrontendSettings> {
    let (_, run_start, _) = graph_run(bytes);
    if run_start == 0 {
        return None;
    }
    let index_key = index_record(bytes, run_start)?;
    // The fields before it are each length-delimited and end exactly where the
    // next key begins, so the frontend (field 8) is found by walking that chain.
    let key = field_ending_at(bytes, index_key, 0x42)?;
    let body = field_body(bytes, key)?;
    FrontendSettings::parse_record(body).ok()
}

/// One `Gemma4ImageSettings`: six varints, the same shape as the format-4
/// profile. Format 6 carries it in oneof field 11; a pre-v6 local package used
/// field 9.
fn gemma4_of(g4: &[u8]) -> Option<Gemma4Image> {
    let gf = fields(g4).ok()?;
    let get = |num: u32| gf.iter().find(|f| f.num == num).and_then(|f| f.as_u64());
    Some(Gemma4Image {
        patch: get(1)?,
        pool: get(2)?,
        max_soft_tokens: get(3)?,
        image_token_id: get(4).map(|v| v as u32),
        boi_token_id: get(5).map(|v| v as u32),
        eoi_token_id: get(6).map(|v| v as u32),
    })
}

/// Decode a protobuf `repeated float`: either unpacked `fixed32` fields or one
/// packed length-delimited field (both are legal wire forms). `None` means a
/// value with the wrong wire type or a packed body that is not a whole number
/// of f32s, which must fail closed rather than look like "no normalisation".
fn repeated_f32(gf: &[crate::pb::Field<'_>], num: u32) -> Option<Vec<f32>> {
    let mut out = Vec::new();
    for field in gf.iter().filter(|f| f.num == num) {
        match &field.value {
            Val::Fixed32(bits) => out.push(f32::from_bits(*bits)),
            Val::Bytes(bytes) => {
                if !bytes.len().is_multiple_of(4) {
                    return None;
                }
                for chunk in bytes.chunks_exact(4) {
                    out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                }
            }
            _ => return None,
        }
    }
    Some(out)
}

/// `ImageSettings`: a oneof whose Qwen arm (field 1) carries the bounds, whose
/// SigLIP arm is field 10 in the current schema, and whose Gemma 4 arm is field
/// 11 (field 9 in the pre-v6 local layout). A format-6 `PatchMerge` block also
/// uses field 9 but is a different family, told apart by its wire types.
fn image_settings_of(body: &[u8]) -> Option<ImageSettings> {
    let image = fields(body).ok()?;
    // Field 7 is the upstream `DeepseekRowMajorImageSettings`: min_pixels,
    // max_tokens and an optional maximum width/height ratio. Its absence of
    // the optional field is meaningful; an encoded zero is refused by the
    // profile's validator.
    if let Some(ds) = image.iter().find(|f| f.num == 7).and_then(|f| f.as_bytes()) {
        let df = fields(ds).ok()?;
        let get = |num: u32| df.iter().find(|f| f.num == num).and_then(|f| f.as_u64());
        return Some(ImageSettings {
            deepseek_row_major: Some(DeepseekRowMajorImage {
                min_pixels: get(1).unwrap_or(0),
                max_tokens: get(2).unwrap_or(0),
                max_width_height_ratio: get(3),
            }),
            ..Default::default()
        });
    }
    if let Some(qwen) = image.iter().find(|f| f.num == 1).and_then(|f| f.as_bytes()) {
        let qf = fields(qwen).ok()?;
        let get = |num: u32| qf.iter().find(|f| f.num == num).and_then(|f| f.as_u64());
        // The arm's presence is this `if`; an encoded zero is still declared.
        let image_token_id = get(4).unwrap_or(0) as u32;
        let video_token_id = get(5).unwrap_or(0) as u32;
        return Some(ImageSettings {
            qwen: Some(QwenImage {
                min_pixels: get(1).unwrap_or(0),
                max_pixels: get(2).unwrap_or(0),
                position_side: get(3).unwrap_or(0) as u32,
                image_token_id,
                video_token_id,
            }),
            image_token_id: Some(image_token_id),
            ..Default::default()
        });
    }
    // Field 10 is the current schema's `SiglipImageSettings`. Its token is
    // field 3; fields 1/2/4 are the square side, patch side and text-token
    // count, not the Gemma 4 patch/pool/budget triple.
    if let Some(siglip) = image
        .iter()
        .find(|f| f.num == 10)
        .and_then(|f| f.as_bytes())
    {
        let sf = fields(siglip).ok()?;
        let get = |num: u32| sf.iter().find(|f| f.num == num).and_then(|f| f.as_u64());
        let image_token_id = get(3).map(|v| v as u32);
        return Some(ImageSettings {
            image_token_id,
            siglip: Some(SiglipImage {
                image_size: get(1)?,
                patch: get(2)?,
                image_token_id,
                image_seq_length: get(4).unwrap_or(0),
            }),
            ..Default::default()
        });
    }
    // The patched v6 reader moved Gemma 4 from field 9 (PatchMerge) to field
    // 11. Read it before the field-9 heuristic so a package that still carries
    // both shapes (none from this writer) resolves to the current arm.
    if let Some(g4) = image
        .iter()
        .find(|f| f.num == 11)
        .and_then(|f| f.as_bytes())
    {
        return Some(ImageSettings {
            gemma4: gemma4_of(g4),
            ..Default::default()
        });
    }
    let g4 = image
        .iter()
        .find(|f| f.num == 9)
        .and_then(|f| f.as_bytes())?;
    let gf = fields(g4).ok()?;
    let get = |num: u32| gf.iter().find(|f| f.num == num).and_then(|f| f.as_u64());
    // The legacy Gemma 4 profile is six varints: patch, pool, soft-token
    // budget and three token ids. Require all three token ids as varints so a
    // malformed v6 block cannot masquerade as the legacy arm.
    let legacy = [4, 5, 6].iter().all(|num| {
        gf.iter()
            .any(|f| f.num == *num && matches!(f.value, Val::Varint(_)))
    });
    if legacy {
        return Some(ImageSettings {
            gemma4: gemma4_of(g4),
            ..Default::default()
        });
    }
    // Otherwise field 9 is one of the two v6 encodings. The pinned upstream
    // `PatchMergeImageSettings` reads fields 1-8 with field 2 as `min_pixels`.
    // The local packager writer reuses the shape for Gemma 4 with patch 16
    // and field 2 = patch area; that dialect is recognised only by both.
    let patch_size = u32::try_from(get(1).unwrap_or(0)).unwrap_or(u32::MAX);
    let min_pixels = get(2).unwrap_or(0);
    let max_pixels = get(3).unwrap_or(0);
    let text = |num: u32| -> Option<&str> {
        gf.iter()
            .find(|f| f.num == num)
            .and_then(|f| f.as_bytes())
            .and_then(|b| std::str::from_utf8(b).ok())
    };
    let image_token = text(6).unwrap_or_default();
    let start_token = text(7).unwrap_or_default();
    let end_token = text(8).unwrap_or_default();
    let tokens_are_distinct = !image_token.is_empty()
        && !start_token.is_empty()
        && !end_token.is_empty()
        && image_token != start_token
        && image_token != end_token
        && start_token != end_token;
    let patch_area = u64::from(patch_size).saturating_mul(u64::from(patch_size));
    if patch_size == 16 && min_pixels == patch_area {
        return Some(ImageSettings {
            gemma4_v6: Some(PatchMergeGemma4V6 {
                patch_size,
                max_patches: max_pixels.checked_div(patch_area).unwrap_or(0),
                tokens_are_distinct,
            }),
            ..Default::default()
        });
    }
    let mean = repeated_f32(&gf, 4);
    let std = repeated_f32(&gf, 5);
    Some(ImageSettings {
        patch_merge: Some(PatchMergeImage {
            patch_size,
            min_pixels,
            max_pixels,
            mean_is_finite: mean.is_some_and(|v| v.len() == 3 && v.iter().all(|x| x.is_finite())),
            std_is_positive: std
                .is_some_and(|v| v.len() == 3 && v.iter().all(|x| x.is_finite() && *x > 0.0)),
            tokens_are_distinct,
        }),
        ..Default::default()
    })
}

/// Parse the `ModelContract` that encloses the graph contract run.
///
/// The signed formats hand this function the exact `ModelContract` body, while
/// package readers hand it a file tail around that body. The exact parse is
/// tried first: it decodes every top-level field, so field order is irrelevant.
/// When the slice carries a prefix or suffix, the graph run is the anchor and
/// the envelope fields before *and* after it are read (see
/// [`parse_tail_model_contract`]).
#[must_use]
pub fn parse_model_contract(bytes: &[u8]) -> Option<ModelContract> {
    parse_exact_model_contract(bytes).or_else(|| parse_tail_model_contract(bytes))
}

/// Parse `bytes` as one complete `ModelContract` message.
///
/// Every top-level field is decoded, so neither the producer's field order nor
/// an added field can change the meaning of the same values. Fields this crate
/// does not model (the input vocabulary at 3, or a future addition) are
/// ignored. A known field with the wrong wire type, a malformed submessage, or
/// a malformed graph record fails the whole parse: a contract is either
/// exactly readable or refused, never half-defaulted.
fn parse_exact_model_contract(bytes: &[u8]) -> Option<ModelContract> {
    let mut version = None;
    let mut vocabulary = None;
    // Singular embedded messages are merged by protobuf when the same field
    // repeats: their wire bodies are concatenated, so a later copy only
    // overrides the scalar subfields it actually carries. Keeping the bodies
    // separate until the end does that without a hand-written merge per message.
    let mut vision_bodies: Vec<&[u8]> = Vec::new();
    let mut cache_bodies: Vec<&[u8]> = Vec::new();
    let mut frontend_bodies: Vec<&[u8]> = Vec::new();
    let mut audio_bodies: Vec<&[u8]> = Vec::new();
    let mut graphs = Vec::new();
    for field in fields(bytes).ok()? {
        match (field.num, field.value) {
            (1, Val::Varint(v)) => version = Some(v),
            (2, Val::Varint(v)) => vocabulary = Some(v),
            (3, Val::Varint(_)) => {}
            (4, Val::Bytes(b)) => {
                fields(b).ok()?;
                vision_bodies.push(b);
            }
            (5, Val::Bytes(b)) => {
                fields(b).ok()?;
                cache_bodies.push(b);
            }
            (6, Val::Bytes(b)) => graphs.push(graph_of_body(b)?),
            (7, Val::Bytes(b)) => {
                fields(b).ok()?;
                frontend_bodies.push(b);
            }
            (8, Val::Bytes(b)) => {
                fields(b).ok()?;
                audio_bodies.push(b);
            }
            (1..=8, _) => return None,
            _ => {}
        }
    }
    Some(ModelContract {
        version: version?,
        vocabulary: vocabulary?,
        vision: vision_of(&merged_body(&vision_bodies)),
        cache: cache_of(&merged_body(&cache_bodies)),
        // A payload-2 prepared contract may legitimately omit the frontend;
        // that is the empty frontend message, not an error. Only a present
        // field 7 that does not parse is malformed, and that refuses the
        // contract rather than serving an empty frontend as if declared.
        frontend: frontend_of(&merged_body(&frontend_bodies))?,
        audio: (!audio_bodies.is_empty()).then(|| audio_of(&merged_body(&audio_bodies))),
        graphs: (!graphs.is_empty()).then_some(graphs)?,
    })
}

/// The wire body of a singular embedded message: itself when written once,
/// otherwise its copies concatenated, which is protobuf's merge semantics.
fn merged_body<'a>(bodies: &[&'a [u8]]) -> std::borrow::Cow<'a, [u8]> {
    match bodies {
        [] => std::borrow::Cow::Borrowed(&[]),
        [body] => std::borrow::Cow::Borrowed(body),
        bodies => std::borrow::Cow::Owned(bodies.concat()),
    }
}

/// Parse the envelope around the graph run in a slice that is not framed.
///
/// The graph run anchors the envelope. [`envelope_field_before`] walks back
/// over complete fields to find the envelope's first byte, and
/// [`envelope_end`] walks forward over complete fields to find its last byte.
/// The span between them is then handed to [`parse_exact_model_contract`], so
/// the tail and exact paths share one set of semantics: field order is
/// irrelevant, unknown fields are ignored, singular embedded messages merge,
/// scalar fields are last-wins, and a present-but-malformed known field is a
/// refusal rather than a default.
///
/// A complete unknown field is part of the envelope: the official binding
/// skips it wherever it appears, so the scan crosses it on both sides instead
/// of ending the span at its key. A known number written with another wire
/// type is a refusal inside the span, exactly as `ModelContract::decode`
/// returns `UnexpectedWireType`; a complete field of *another shape* no longer
/// ends the envelope because there is no such shape that is not either a known
/// field (refused) or an unknown field (ignored).
///
/// At the forward edge, a boundary byte with the varint continuation bit is
/// the middle of a key and cannot start a field, so it ends the envelope as an
/// opaque suffix (the synthetic `\xffsuffix` tails). Any complete one-byte key
/// that `field_at` cannot finish is a truncated or malformed field — a cut
/// value, an invalid wire type, or field zero — and is refused, matching the
/// official binding's `BufferUnderflow` and `InvalidWireType`. At the backward
/// edge the same rule applies to
/// the prefix: an unframed slice either starts inside a varint key (a tail cut,
/// provable from the first byte's continuation bit), starts with a complete
/// sequence of fields, or the bytes that stop the backward walk are a
/// truncated contract field and the slice is refused. When no enclosing record
/// bounds the span, a known envelope key whose value crosses the envelope's
/// first byte is always a refusal; otherwise an opaque prefix would be
/// indistinguishable from a truncated field that the official binding rejects.
///
/// A slice with no graph is refused; an absent frontend is still the empty
/// frontend message, which payload-2 prepared contracts legitimately omit.
fn parse_tail_model_contract(bytes: &[u8]) -> Option<ModelContract> {
    let (graphs, run_start, run_end) = graph_run(bytes);
    if graphs.is_empty() {
        return None;
    }
    let mut start = run_start;
    while let Some(field) = envelope_field_before(bytes, start) {
        start = field;
    }
    // A real file tail embeds the contract as the body of a length-delimited
    // record. That record's declared length is the authoritative end of the
    // envelope: fields the enclosing record writes afterwards are not contract
    // fields even when their number and wire type would fit. Without a wrapper
    // (the synthetic prefixed tails and exact bodies), scan forward instead.
    let wrapper = envelope_wrapper_end(bytes, start).filter(|end| *end >= run_end);
    let end = match wrapper {
        Some(end) => end,
        None => {
            // An unframed slice has no declared boundary, so the bytes before
            // the span must be recognisable as something other than a
            // truncated contract field.
            if !prefix_is_opaque_or_fields(bytes, start)
                || truncated_known_field_before(bytes, start)
            {
                return None;
            }
            envelope_end(bytes, run_end)?
        }
    };
    parse_exact_model_contract(bytes.get(start..end)?)
}

/// The end of the length-delimited record whose body starts at `start`, when
/// its key and length sit immediately before it. The smallest end at or after
/// the graph run wins: nested wrappers all end later than the immediate one.
fn envelope_wrapper_end(bytes: &[u8], start: usize) -> Option<usize> {
    if start == 0 {
        return None;
    }
    let mut best: Option<usize> = None;
    for at in start.saturating_sub(16)..start {
        let mut key_end = at;
        let Ok(key) = crate::pb::read_varint(bytes, &mut key_end) else {
            continue;
        };
        if key & 7 != 2 || key >> 3 == 0 {
            continue;
        }
        let mut body = key_end;
        let Ok(declared) = crate::pb::read_varint(bytes, &mut body) else {
            continue;
        };
        if body != start {
            continue;
        }
        let Ok(declared) = usize::try_from(declared) else {
            continue;
        };
        let Some(end) = start.checked_add(declared) else {
            continue;
        };
        if end > bytes.len() {
            continue;
        }
        best = Some(best.map_or(end, |previous| previous.min(end)));
    }
    best
}

/// The largest envelope field the backward scan may cross. The span is a
/// bounded suffix of a file tail; a field larger than this is not searched.
const TAIL_ENVELOPE_FIELD_WINDOW: usize = 8192;

/// The start of a complete field that ends exactly at `end`, or `None` when
/// the preceding bytes are not one of those fields.
///
/// A field with a known envelope number is accepted only with its declared
/// wire type (fields 1..=3 varint, 4..=8 length-delimited), so a known number
/// written with the wrong shape is left outside the span and refused by the
/// boundary rules. A field with an unknown number is accepted with any wire
/// type `field_at` decodes, because the official binding ignores it.
///
/// The search returns the earliest match, which is the enclosing field: a key
/// byte inside a longer value also has to land exactly on `end` to match, and
/// the real key sits before it.
fn envelope_field_before(bytes: &[u8], end: usize) -> Option<usize> {
    let mut found: Option<usize> = None;
    for at in end.saturating_sub(TAIL_ENVELOPE_FIELD_WINDOW)..end {
        let Some((num, value, next)) = field_at(bytes, at) else {
            continue;
        };
        if next != end {
            continue;
        }
        if (1..=8).contains(&num)
            && !matches!(
                (num, &value),
                (1..=3, Val::Varint(_)) | (4..=8, Val::Bytes(_))
            )
        {
            continue;
        }
        found = Some(found.map_or(at, |previous| previous.min(at)));
    }
    found
}

/// Whether the bytes before `start` can be an opaque file-tail prefix rather
/// than the beginning of the contract.
///
/// A slice cut in the middle of a varint key has its first byte's continuation
/// bit set; nothing before the first complete field can be interpreted, so the
/// prefix is opaque by construction. Otherwise the span must start on a
/// complete-field boundary: either at the slice start or after a run of
/// complete fields. A prefix that is neither is a truncated contract field the
/// official binding would reject, and accepting the span would default it.
fn prefix_is_opaque_or_fields(bytes: &[u8], start: usize) -> bool {
    if start == 0 || bytes[0] & 0x80 != 0 {
        return true;
    }
    let mut at = 0;
    while at < start {
        let Some((num, value, next)) = field_at(bytes, at) else {
            return false;
        };
        if (1..=8).contains(&num)
            && !matches!(
                (num, &value),
                (1..=3, Val::Varint(_)) | (4..=8, Val::Bytes(_))
            )
        {
            return false;
        }
        at = next;
    }
    at == start
}

/// Whether a known envelope field before `start` declares a value that crosses
/// into the span. That field is truncated or embeds the graph, not an opaque
/// prefix: the official binding reads it and fails before reaching the graph.
fn truncated_known_field_before(bytes: &[u8], start: usize) -> bool {
    for at in start.saturating_sub(TAIL_ENVELOPE_FIELD_WINDOW)..start {
        let end = match bytes[at] {
            0x08 | 0x10 | 0x18 => {
                let mut p = at + 1;
                Some(match crate::pb::read_varint(bytes, &mut p) {
                    Ok(_) => p,
                    // A value cut by the slice end crosses every position.
                    Err(_) => bytes.len(),
                })
            }
            0x22 | 0x2a | 0x32 | 0x3a | 0x42 => {
                let mut p = at + 1;
                Some(match crate::pb::read_varint(bytes, &mut p) {
                    Ok(len) => match usize::try_from(len) {
                        Ok(len) => p.saturating_add(len),
                        Err(_) => bytes.len(),
                    },
                    Err(_) => bytes.len(),
                })
            }
            _ => None,
        };
        if end.is_some_and(|end| end > start) {
            return true;
        }
    }
    false
}

/// The end of the contiguous fields after the graph run.
///
/// Every complete field belongs to the envelope: a known number with its
/// declared wire type is contract data, an unknown number is skipped by the
/// official binding wherever it appears, and a known number with another wire
/// type is refused. A byte sequence that cannot begin a field ends the
/// envelope as an opaque suffix; a valid key whose value is cut by the slice
/// end is a truncated field and is refused.
fn envelope_end(bytes: &[u8], run_end: usize) -> Option<usize> {
    let mut at = run_end;
    while at < bytes.len() {
        match field_at(bytes, at) {
            Some((num, value, next)) => {
                if (1..=8).contains(&num)
                    && !matches!(
                        (num, &value),
                        (1..=3, Val::Varint(_)) | (4..=8, Val::Bytes(_))
                    )
                {
                    return None;
                }
                at = next;
            }
            None => {
                // A first byte without the continuation bit is a complete
                // one-byte key; since `field_at` could not finish it here, the
                // field is truncated or malformed (`BufferUnderflow`,
                // `InvalidWireType`, field zero) and the span is refused. A
                // continuation byte instead means the boundary sits inside a
                // multi-byte varint key: those bytes cannot be interpreted as
                // contract fields and are opaque file-tail data.
                if bytes[at] & 0x80 == 0 {
                    return None;
                }
                return Some(at);
            }
        }
    }
    Some(at)
}

/// One top-level protobuf field at `at`: `(number, value, offset after it)`.
fn field_at(bytes: &[u8], at: usize) -> Option<(u32, Val<'_>, usize)> {
    let (key, mut p) = varint(bytes, at)?;
    let num = u32::try_from(key >> 3).ok()?;
    if num == 0 {
        return None;
    }
    let value = match key & 7 {
        0 => {
            let (v, next) = varint(bytes, p)?;
            p = next;
            Val::Varint(v)
        }
        1 => {
            let end = p.checked_add(8)?;
            let v = u64::from_le_bytes(bytes.get(p..end)?.try_into().ok()?);
            p = end;
            Val::Fixed64(v)
        }
        5 => {
            let end = p.checked_add(4)?;
            let v = u32::from_le_bytes(bytes.get(p..end)?.try_into().ok()?);
            p = end;
            Val::Fixed32(v)
        }
        2 => {
            let (len, next) = varint(bytes, p)?;
            p = next;
            let end = p.checked_add(usize::try_from(len).ok()?)?;
            let v = bytes.get(p..end)?;
            p = end;
            Val::Bytes(v)
        }
        _ => return None,
    };
    Some((num, value, p))
}

/// The offset of a `key` + length-delimited field whose body ends exactly at `end`.
fn field_ending_at(bytes: &[u8], end: usize, key: u8) -> Option<usize> {
    let from = end.saturating_sub(8192);
    for at in from..end {
        if bytes[at] != key {
            continue;
        }
        let mut p = at + 1;
        let Ok(len) = crate::pb::read_varint(bytes, &mut p) else {
            continue;
        };
        if p.checked_add(usize::try_from(len).ok()?) == Some(end) {
            return Some(at);
        }
    }
    None
}

/// The body of a `key` + length-delimited field at `at`.
fn field_body(bytes: &[u8], at: usize) -> Option<&[u8]> {
    let mut p = at + 1;
    let len = crate::pb::read_varint(bytes, &mut p).ok()?;
    let end = p.checked_add(usize::try_from(len).ok()?)?;
    bytes.get(p..end)
}

fn vision_of(body: &[u8]) -> VisionCapacity {
    let mut out = VisionCapacity::default();
    for f in fields(body).unwrap_or_default() {
        match f.num {
            1 => out.features_per_request = f.as_u64().unwrap_or(0),
            2 => out.max_images = f.as_u64().unwrap_or(0),
            3 => out.patches_per_feature = f.as_u64().unwrap_or(0),
            4 => {
                if let Some(b) = f.as_bytes() {
                    let mut i = 0;
                    while let Ok(v) = crate::pb::read_varint(b, &mut i) {
                        out.patch_capacities.push(v);
                    }
                }
            }
            5 => out.feature_slots = f.as_u64().unwrap_or(0),
            _ => {}
        }
    }
    out
}

fn audio_of(body: &[u8]) -> AudioCapacity {
    let mut out = AudioCapacity::default();
    for f in fields(body).unwrap_or_default() {
        match f.num {
            1 => out.version = f.as_u64().unwrap_or(0),
            2 => out.feature_slots = f.as_u64().unwrap_or(0),
            3 => out.soft_tokens_per_request = f.as_u64().unwrap_or(0),
            4 => out.mel_frames_per_request = f.as_u64().unwrap_or(0),
            5 => out.mel_bins = f.as_u64().unwrap_or(0),
            6 => out.samples_per_request = f.as_u64().unwrap_or(0),
            7 => out.sample_rate = f.as_u64().unwrap_or(0),
            8 => {
                if let Some(b) = f.as_bytes() {
                    let mut i = 0;
                    while let Ok(v) = crate::pb::read_varint(b, &mut i) {
                        out.soft_token_buckets.push(v);
                    }
                }
            }
            9 => out.audio_token = f.as_u64().unwrap_or(0) as u32,
            10 => out.boa_token = f.as_u64().unwrap_or(0) as u32,
            11 => out.eoa_token = f.as_u64().unwrap_or(0) as u32,
            _ => {}
        }
    }
    out
}
fn cache_of(body: &[u8]) -> CacheContract {
    let mut out = CacheContract::default();
    for f in fields(body).unwrap_or_default() {
        match (f.num, f.value) {
            (1, Val::Varint(v)) => out.page_tokens = v,
            (2, Val::Bytes(_)) => out.regions += 1,
            (3, Val::Bytes(b)) => {
                let row = fields(b).unwrap_or_default();
                let buffer = row
                    .iter()
                    .find(|x| x.num == 1)
                    .and_then(|x| x.as_str())
                    .unwrap_or("")
                    .to_string();
                let page_offset = row
                    .iter()
                    .find(|x| x.num == 2)
                    .and_then(|x| x.as_u64())
                    .unwrap_or(0);
                out.page_tables.push(PageTableView {
                    buffer,
                    page_offset,
                });
            }
            _ => {}
        }
    }
    out
}

/// One `ImageSpan` (`ImageTokenLayout` field 2). Repeated interior/unscoped
/// tokens may be packed or written one per field; both are legal wire forms.
fn image_span_of(body: &[u8]) -> Option<ImageSpanContract> {
    let mut out = ImageSpanContract::default();
    let mut start = None;
    let mut end = None;
    let mut max = None;
    let push = |field: &crate::pb::Field<'_>, values: &mut Vec<u32>| -> Option<()> {
        match &field.value {
            Val::Varint(v) => values.push(u32::try_from(*v).ok()?),
            Val::Bytes(bytes) => {
                let mut i = 0;
                while i < bytes.len() {
                    values.push(u32::try_from(crate::pb::read_varint(bytes, &mut i).ok()?).ok()?);
                }
            }
            _ => return None,
        }
        Some(())
    };
    for field in fields(body).ok()? {
        match field.num {
            1 => start = Some(u32::try_from(field.as_u64()?).ok()?),
            2 => end = Some(u32::try_from(field.as_u64()?).ok()?),
            3 => max = Some(field.as_u64()?),
            4 => push(&field, &mut out.interior_tokens)?,
            5 => push(&field, &mut out.unscoped_tokens)?,
            _ => {}
        }
    }
    out.start_token = start?;
    out.end_token = end?;
    out.max_tokens = max?;
    Some(out)
}

/// Decode `FrontendContract` (`runtime_package.proto:405-423`).
///
/// `None` means a present declaration that cannot be decoded. The old
/// `unwrap_or_default()` arms made a malformed or extended declaration
/// indistinguishable from an absent one, so two packages that both failed to
/// decode compared equal and the export gate passed a wrong frontend.
fn frontend_of(body: &[u8]) -> Option<FrontendContract> {
    let mut out = FrontendContract::default();
    for f in fields(body).ok()? {
        match (f.num, f.value) {
            (1, Val::Bytes(b)) => out.tools = Some(tool_parser_of(b)?),
            (3, Val::Varint(v)) => out.image_preparation = Some(v),
            (4, Val::Varint(v)) => out.image_layout = Some(v),
            // Packed by default in proto3; the unpacked form is also legal.
            (5, Val::Varint(v)) => out.rejected_tokens.push(v as u32),
            (5, Val::Bytes(b)) => {
                let mut tokens = Vec::new();
                let mut at = 0;
                while at < b.len() {
                    let v = crate::pb::read_varint(b, &mut at).ok()?;
                    tokens.push(v as u32);
                }
                out.rejected_tokens.extend(tokens);
            }
            (6, Val::Varint(v)) => out.position_dimensions = v,
            (7, Val::Bytes(b)) => out.assistant_marker = String::from_utf8_lossy(b).into_owned(),
            (8, Val::Bytes(b)) => out
                .message_end_markers
                .push(String::from_utf8_lossy(b).into_owned()),
            (9, Val::Bytes(b)) => out.prefix_boundary = Some(prefix_boundary_of(b)?),
            (10, Val::Bytes(b)) => {
                let layout = fields(b).ok()?;
                out.image_token = layout.iter().find(|x| x.num == 1).and_then(|x| x.as_u64());
                if let Some(span) = layout.iter().find(|x| x.num == 2) {
                    out.image_span = Some(image_span_of(span.as_bytes()?)?);
                }
            }
            // f2 is the ImageSettings wrapper. Its oneof profile is f1 for the
            // Qwen processor, f8 (format 4) or f10 (patched v6) for SigLIP, f9
            // (pre-v6) or f11 (patched v6) for Gemma 4. The runtime reads the
            // profile, not the wrapper, so a Gemma 4 package carries its
            // patch/pool/soft-token geometry here. Reading only the Qwen field
            // left layout 9 with no front end at all, and the model was shown
            // its own `<|image|>` placeholder instead of the processor's
            // 256-token image span (measured on the E2B package: it answered
            // "Please provide an image" to a 768x768 PNG).
            (2, Val::Bytes(b)) => match reasoning_parser_of(b) {
                Field2Decode::Reasoning(reasoning) => out.reasoning = Some(reasoning),
                Field2Decode::Malformed => return None,
                Field2Decode::ImageSettings => {
                    for p in fields(b).ok()? {
                        let profile = p.as_bytes()?;
                        let profile = fields(profile).ok()?;
                        let value =
                            |n: u32| profile.iter().find(|x| x.num == n).and_then(|x| x.as_u64());
                        if p.num == 8 || p.num == 10 {
                            // SigLIP's field 3 is the image token; field 4 is
                            // the text-token count, not Gemma 4's soft-token
                            // budget.
                            out.image_token = value(3).or(out.image_token);
                            continue;
                        }
                        // Field 11 is the current Gemma 4 arm; field 9 is the
                        // pre-v6 local layout (and format 6's PatchMerge, whose
                        // six varints do not match this shape).
                        if p.num == 1 {
                            // The Qwen arm; its geometry is read by
                            // `image_settings_of`, not the frontend contract.
                            continue;
                        }
                        if p.num != 9 && p.num != 11 {
                            return None;
                        }
                        out.image_patch = value(1);
                        out.image_pool = value(2);
                        out.image_soft_tokens = value(3);
                        out.image_token = value(4).or(out.image_token);
                        out.boi_token = value(5);
                        out.eoi_token = value(6);
                    }
                }
            },
            _ => {}
        }
    }
    Some(out)
}

/// Parse every graph contract in `bytes`.
///
/// Returns the graphs of the longest consistent run, in file order.
/// The graph contracts plus where their run starts and ends in `bytes`.
///
/// The run's extents are what lets the *enclosing* `ModelContract` be found: the
/// envelope's other fields (vocabulary, vision capacities, cache geometry, the
/// frontend) are written before or after the run, and each is a length-delimited
/// field whose length lands exactly on the next one.
#[must_use]
pub fn graph_run(bytes: &[u8]) -> (Vec<GraphContract>, usize, usize) {
    let mut best: (Vec<GraphContract>, usize, usize) = (Vec::new(), 0, 0);
    let mut run: Vec<GraphContract> = Vec::new();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        if let Some((graph, end)) = record_at(bytes, i) {
            if run.is_empty() {
                start = i;
            }
            run.push(graph);
            i = end;
            continue;
        }
        if run.len() > best.0.len() {
            best = (std::mem::take(&mut run), start, i);
        }
        run.clear();
        i += 1;
    }
    if run.len() > best.0.len() {
        best = (run, start, i);
    }
    best
}

/// Parse every graph contract in `bytes`.
///
/// Returns the graphs of the longest consistent run, in file order.
#[must_use]
pub fn parse_contract(bytes: &[u8]) -> Vec<GraphContract> {
    let mut best: Vec<GraphContract> = Vec::new();
    let mut run: Vec<GraphContract> = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        if let Some((graph, end)) = record_at(bytes, i) {
            run.push(graph);
            i = end;
            continue;
        }
        if run.len() > best.len() {
            best = std::mem::take(&mut run);
        }
        run.clear();
        i += 1;
    }
    if run.len() > best.len() {
        best = run;
    }
    best
}

/// One `field 6` record at `at`, if it parses cleanly.
fn record_at(bytes: &[u8], at: usize) -> Option<(GraphContract, usize)> {
    let (key, mut p) = varint(bytes, at)?;
    if key >> 3 != 6 || key & 7 != 2 {
        return None;
    }
    let (len, next) = varint(bytes, p)?;
    p = next;
    let end = p.checked_add(usize::try_from(len).ok()?)?;
    if end > bytes.len() {
        return None;
    }
    Some((graph_of_body(&bytes[p..end])?, end))
}

/// One `GraphContract` from the body of a `field 6` record, if it is one.
fn graph_of_body(body: &[u8]) -> Option<GraphContract> {
    if body.len() < 8 {
        return None;
    }
    let mut name = None;
    let mut kind = 0;
    let mut rows = 0;
    let mut draft_cursor_lag = None;
    let mut pending_token = None;
    let mut inputs = Vec::new();
    for field in fields(body).ok()? {
        match (field.num, field.value) {
            (1, Val::Bytes(b)) => name = Some(text(b)?),
            (2, Val::Bytes(b)) => inputs.push(input_of(b)?),
            (4, Val::Varint(v)) => rows = v,
            // Field 5 is a `CompletionCursor`; field 2 is its declared lag.
            // A malformed cursor leaves the lane's admission-derived lag in
            // place rather than rejecting an otherwise readable contract.
            (5, Val::Bytes(b)) => draft_cursor_lag = cursor_lag(b),
            // Field 7 is a `StateView`; its field 1 names the persistent page.
            // A view without a readable name is ignored rather than rejecting a
            // record the rest of the staging already understands.
            (7, Val::Bytes(b)) => pending_token = view_name(b),
            (8, Val::Varint(v)) => kind = v,
            _ => {}
        }
    }
    let name = name?;
    // A `GraphContract` with no field-2 bindings is legal protobuf
    // (`repeated ValueBinding inputs = 2;`), and packager writes exactly that
    // for an audio tower: the recovered `runtime_package.proto` has no audio
    // `ValueSource`, so there is no source to name. The record still carries its
    // name and its operation (field 8). Requiring an input here split P2's
    // contiguous 52-record run at `audio64` (byte 7634); `graph_run` then kept
    // the 32-record state tail and the envelope header became unreachable
    // (`version 0`, vocabulary 0).
    //
    // Accept that shape only for audio-named records that declare an operation.
    // Any other named record with no bindings is still rejected: a nonzero
    // operation alone is not enough to identify a contract in a byte scan, and
    // accepting every such record would let unrelated bytes join a run.
    if inputs.is_empty() && (kind == 0 || !name.starts_with("audio")) {
        return None;
    }
    Some(GraphContract {
        name,
        kind,
        state_rows_per_request: rows,
        draft_cursor_lag,
        pending_token,
        inputs,
    })
}

/// `CompletionCursor.lag_tokens` (field 2), defaulting to zero when the
/// cursor message is present without it, as protobuf defines an absent scalar.
fn cursor_lag(body: &[u8]) -> Option<u64> {
    let mut lag = 0;
    for field in fields(body).ok()? {
        if let (2, Val::Varint(v)) = (field.num, field.value) {
            lag = v;
        }
    }
    Some(lag)
}

/// The buffer name of one `StateView` (field 1), if it has a readable one.
fn view_name(body: &[u8]) -> Option<String> {
    for field in fields(body).ok()? {
        if let (1, Val::Bytes(b)) = (field.num, field.value) {
            return text(b);
        }
    }
    None
}

fn input_of(body: &[u8]) -> Option<ContractInput> {
    let mut name = None;
    let mut source = None;
    let mut indexing = 0u64;
    let mut value_offset = 0i64;
    let mut padding = 0i64;
    let mut tensor = None;
    for field in fields(body).ok()? {
        match (field.num, field.value) {
            (1, Val::Bytes(b)) => name = Some(text(b)?),
            (2, Val::Varint(v)) => source = Some(v),
            (3, Val::Varint(v)) => indexing = v,
            (4, Val::Varint(v)) => value_offset = unzigzag(v),
            (5, Val::Varint(v)) => padding = unzigzag(v),
            (6, Val::Bytes(b)) => tensor = Some(text(b)?),
            _ => {}
        }
    }
    Some(ContractInput {
        name: name?,
        source: source?,
        indexing,
        value_offset,
        padding,
        tensor,
    })
}

/// `sint64` fields are zigzag-encoded varints, so -1 arrives as 1.
fn unzigzag(v: u64) -> i64 {
    ((v >> 1) as i64) ^ -((v & 1) as i64)
}

/// A buffer/graph name: printable ASCII, no spaces, bounded.
fn text(bytes: &[u8]) -> Option<String> {
    if bytes.is_empty() || bytes.len() > 48 {
        return None;
    }
    if !bytes
        .iter()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
    {
        return None;
    }
    std::str::from_utf8(bytes).ok().map(str::to_string)
}

fn varint(bytes: &[u8], mut i: usize) -> Option<(u64, usize)> {
    let (mut value, mut shift) = (0u64, 0u32);
    loop {
        let byte = *bytes.get(i)?;
        i += 1;
        value |= u64::from(byte & 0x7f) << shift;
        if byte & 0x80 == 0 {
            return Some((value, i));
        }
        shift += 7;
        if shift > 63 {
            return None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One field-2 input: name, source, index.
    fn input(name: &str, source: u64, index: u64) -> Vec<u8> {
        let mut out = vec![0x0a, name.len() as u8];
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(&[0x10, source as u8, 0x18, index as u8]);
        out
    }

    /// One field-6 graph contract.
    fn graph(name: &str, inputs: &[(&str, u64, u64)]) -> Vec<u8> {
        let mut body = vec![0x0a, name.len() as u8];
        body.extend_from_slice(name.as_bytes());
        for (n, s, i) in inputs {
            let b = input(n, *s, *i);
            body.push(0x12);
            body.push(b.len() as u8);
            body.extend_from_slice(&b);
        }
        let mut out = vec![0x32, body.len() as u8];
        out.extend_from_slice(&body);
        out
    }

    /// One field-6 graph contract with a field-7 `StateView` pending token.
    fn graph_with_pending(name: &str, kind: u64, pending: &str) -> Vec<u8> {
        let mut body = vec![0x0a, name.len() as u8];
        body.extend_from_slice(name.as_bytes());
        let input = input("request_state_rows", 15, 3);
        body.push(0x12);
        body.push(input.len() as u8);
        body.extend_from_slice(&input);
        let mut view = vec![0x0a, pending.len() as u8];
        view.extend_from_slice(pending.as_bytes());
        body.push(0x3a);
        body.push(view.len() as u8);
        body.extend_from_slice(&view);
        body.extend_from_slice(&[0x40, kind as u8]);
        let mut out = vec![0x32, body.len() as u8];
        out.extend_from_slice(&body);
        out
    }

    #[test]
    fn the_graph_contract_keeps_its_pending_token_view() {
        let mut blob = Vec::new();
        blob.extend(graph_with_pending("decode1", 5, "request_pending_token"));
        blob.extend(graph_with_pending("prefill64", 4, "request_pending_token"));
        let got = parse_contract(&blob);
        assert_eq!(got.len(), 2, "field 7 does not split the record run");
        assert_eq!(
            got[0].pending_token.as_deref(),
            Some("request_pending_token")
        );
        assert_eq!(got[0].kind, 5);
        assert_eq!(
            got[1].pending_token.as_deref(),
            Some("request_pending_token")
        );
        assert_eq!(got[1].kind, 4);

        // A graph without the view keeps `None`; the field is additive and does
        // not change the parse of an older contract.
        let plain = parse_contract(&graph("decode1", &[("request_state_rows", 15, 3)]));
        assert_eq!(plain[0].pending_token, None);
    }

    /// Field 5 is the completion cursor; its field 2 is the declared lag. The
    /// ABI-6 graphs carry it with lag 0, while a graph without the field keeps
    /// `None` so the admission-derived lag stays authoritative.
    #[test]
    fn the_graph_contract_keeps_the_draft_cursor_lag() {
        fn with_cursor(lag: Option<u64>, rows: u64) -> Vec<u8> {
            let mut body = vec![0x0a, 6];
            body.extend_from_slice(b"round1");
            let input = input("request_state_rows", 15, 3);
            body.push(0x12);
            body.push(input.len() as u8);
            body.extend_from_slice(&input);
            body.extend_from_slice(&[0x20, rows as u8]);
            if let Some(lag) = lag {
                body.extend_from_slice(&[0x2a, 0x02, 0x10, lag as u8]);
            }
            body.extend_from_slice(&[0x40, 8]);
            let mut out = vec![0x32, body.len() as u8];
            out.extend_from_slice(&body);
            out
        }

        let zero = parse_contract(&with_cursor(Some(0), 8));
        assert_eq!(zero.len(), 1);
        assert_eq!(zero[0].draft_cursor_lag, Some(0));
        assert_eq!(zero[0].state_rows_per_request, 8);

        let one = parse_contract(&with_cursor(Some(1), 1));
        assert_eq!(one[0].draft_cursor_lag, Some(1));

        let absent = parse_contract(&with_cursor(None, 1));
        assert_eq!(absent[0].draft_cursor_lag, None);
    }

    #[test]
    fn parses_a_run_of_graph_contracts() {
        let mut blob = Vec::new();
        blob.extend(graph(
            "prefill64",
            &[
                ("request_state_rows", 15, 3),
                ("row_slot_ids", 2, 2),
                ("query_lengths", 5, 2),
            ],
        ));
        blob.extend(graph("decode1", &[("request_pending_token", 22, 1)]));
        let got = parse_contract(&blob);
        assert_eq!(got.len(), 2);
        assert_eq!(got[0].name, "prefill64");
        assert_eq!(got[0].inputs[0].name, "request_state_rows");
        assert_eq!(got[0].inputs[0].source, 15);
        assert_eq!(got[0].inputs[0].source_name(), "LiveStateRows");
        assert_eq!(got[0].inputs[1].indexing, 2);
        assert_eq!(got[1].name, "decode1");
    }

    #[test]
    fn noise_before_and_after_does_not_break_the_scan() {
        let mut blob = b"\xff\xff garbage \x00".to_vec();
        blob.extend(graph("init1", &[("request_state_rows", 15, 3)]));
        blob.extend(graph("snapshot1", &[("state_row", 16, 2)]));
        blob.extend_from_slice(b"\x32\x01x junk");
        let got = parse_contract(&blob);
        assert_eq!(
            got.iter().map(|g| g.name.as_str()).collect::<Vec<_>>(),
            ["init1", "snapshot1"]
        );
    }

    /// One field-6 graph contract with no field-2 bindings. `kind == 0` leaves
    /// field 8 out; otherwise it is the declared `GraphOperation`.
    fn bare_graph(name: &str, kind: u8) -> Vec<u8> {
        let mut body = vec![0x0a, name.len() as u8];
        body.extend_from_slice(name.as_bytes());
        if kind != 0 {
            body.extend_from_slice(&[0x40, kind]);
        }
        let mut blob = vec![0x32, body.len() as u8];
        blob.extend_from_slice(&body);
        blob
    }

    #[test]
    fn a_record_without_inputs_is_not_a_contract() {
        // A bare name is not a contract, with or without an audio prefix.
        assert!(parse_contract(&bare_graph("init", 0)).is_empty());
        assert!(parse_contract(&bare_graph("audio64", 0)).is_empty());
        // Neither is a non-audio record that declares an operation: the
        // zero-input relaxation exists for packager's audio towers, not for
        // every named field-6 record a byte scan might find.
        assert!(parse_contract(&bare_graph("tower64", 5)).is_empty());
    }

    /// A graph contract with no field-2 bindings is still a contract when it is
    /// an audio tower and declares its operation (field 8). packager's audio
    /// graphs are exactly this shape: the recovered `runtime_package.proto` has
    /// no audio `ValueSource`, so an audio tower cannot name an input, but it
    /// still carries its name and `kind`. Rejecting these split P2's 52-record
    /// run and lost the whole envelope header.
    #[test]
    fn an_audio_graph_with_no_inputs_declares_its_operation() {
        let got = parse_contract(&bare_graph("audio64", 5));
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].name, "audio64");
        assert_eq!(got[0].kind, 5);
        assert!(got[0].inputs.is_empty());
    }

    /// A damaged settings record is refused rather than decoded as a shorter
    /// stop set or a package with no image profile.
    #[test]
    fn a_malformed_frontend_settings_record_is_refused() {
        // Field 3: a packed varint whose continuation bit runs past the body.
        assert!(FrontendSettings::parse_record(&[0x1a, 0x01, 0x80]).is_err());
        // Field 2: an image wrapper with no recognised oneof profile.
        assert!(FrontendSettings::parse_record(&[0x12, 0x02, 0x62, 0x00]).is_err());
        // Field 1: a truncated tokenizer sub-message.
        assert!(FrontendSettings::parse_record(&[0x0a, 0x02, 0x0a]).is_err());
    }

    /// `FrontendSettings` carries the official encoder selector and tokenizer
    /// spellings (`runtime_package.proto:452-477`). Ember used to drop all of
    /// them and infer the encoder from the model identity.
    #[test]
    fn the_frontend_settings_declare_the_encoder_and_tokenizer() {
        use crate::pb::{put_bytes, put_msg, put_str, put_u64};
        let mut tokenizer = Vec::new();
        put_str(&mut tokenizer, 1, "<｜begin▁of▁sentence｜>");
        put_str(&mut tokenizer, 2, "<｜end▁of▁sentence｜>");
        put_str(&mut tokenizer, 3, "<unk>");
        let mut extra = Vec::new();
        put_str(&mut extra, 1, "<｜System｜>");
        put_str(&mut extra, 1, "<｜Assistant｜>");
        put_msg(&mut tokenizer, 8, &extra);
        let mut settings = Vec::new();
        put_msg(&mut settings, 1, &tokenizer);
        put_bytes(&mut settings, 3, &[0x01, 0x80, 0x0e]);
        put_u64(&mut settings, 4, 0);
        put_u64(&mut settings, 5, 2);
        put_u64(&mut settings, 6, 129_264);
        let got = FrontendSettings::parse_record(&settings).expect("settings");
        assert_eq!(got.prompt_encoder, Some(2));
        assert_eq!(got.template_encoding, Some(0));
        assert_eq!(got.image_placeholder_token, Some(129_264));
        assert_eq!(got.eos_token_ids, vec![1, 1792]);
        assert_eq!(
            got.tokenizer.bos_token.as_deref(),
            Some("<｜begin▁of▁sentence｜>")
        );
        assert_eq!(
            got.tokenizer.eos_token.as_deref(),
            Some("<｜end▁of▁sentence｜>")
        );
        assert_eq!(got.tokenizer.unk_token.as_deref(), Some("<unk>"));
        assert_eq!(
            got.tokenizer.additional_special_tokens,
            ["<｜System｜>", "<｜Assistant｜>"]
        );
    }

    /// `FrontendContract.tools` and `message_end_markers` are the package's
    /// tool grammar and turn terminators (`runtime_package.proto:405-419`).
    /// Ember used to ignore both and infer the tool syntax from an asset.
    #[test]
    fn the_frontend_contract_declares_the_tool_parser_and_turn_end_markers() {
        use crate::pb::{put_msg, put_str, put_u64};
        let mut tools = Vec::new();
        put_u64(&mut tools, 1, 3);
        put_u64(&mut tools, 2, 0);
        put_str(&mut tools, 3, " ");
        let mut frontend = Vec::new();
        put_msg(&mut frontend, 1, &tools);
        put_str(&mut frontend, 7, "<｜Assistant｜>");
        put_str(&mut frontend, 8, "<｜User｜>");
        put_str(&mut frontend, 8, "<｜end▁of▁sentence｜>");
        let got = frontend_of(&frontend).expect("frontend");
        let tools = got.tools.expect("tool parser");
        assert_eq!(tools.kind, 3, "DSML");
        assert_eq!(tools.wrapping_newlines, 0);
        assert_eq!(tools.tag_separator, " ");
        assert_eq!(got.assistant_marker, "<｜Assistant｜>");
        assert_eq!(
            got.message_end_markers,
            ["<｜User｜>", "<｜end▁of▁sentence｜>"]
        );
    }

    /// A slice that is not an envelope parses to nothing rather than to a
    /// half-filled contract: staging decisions are made from these numbers.
    #[test]
    fn a_slice_without_an_envelope_is_not_a_contract() {
        assert!(parse_model_contract(&[0u8; 64]).is_none());
        assert!(parse_model_contract(b"no graphs here").is_none());
    }

    /// `ImageSettings` oneof field 7 is DeepSeek V4.1's resize profile; the
    /// placeholder token is a separate FrontendSettings field. A payload-2
    /// package exposes both through the same record.
    #[test]
    fn the_frontend_settings_carry_the_deepseek_row_major_profile() {
        use crate::pb::{put_msg, put_u64};
        let mut profile = Vec::new();
        put_u64(&mut profile, 1, 295_936);
        put_u64(&mut profile, 2, 1024);
        let mut image = Vec::new();
        put_msg(&mut image, 7, &profile);
        let mut record = Vec::new();
        put_msg(&mut record, 2, &image);
        put_u64(&mut record, 6, 129_264);
        let got = FrontendSettings::parse_record(&record).expect("frontend settings");
        let d = got
            .image
            .expect("image settings")
            .deepseek_row_major
            .expect("arm");
        assert_eq!(
            (d.min_pixels, d.max_tokens, d.max_width_height_ratio),
            (295_936, 1024, None)
        );
        assert_eq!(got.image_placeholder_token, Some(129_264));
        assert!(d.validate().is_ok());

        let mut zero_ratio = Vec::new();
        put_u64(&mut zero_ratio, 1, 295_936);
        put_u64(&mut zero_ratio, 2, 1024);
        put_u64(&mut zero_ratio, 3, 0);
        let mut image = Vec::new();
        put_msg(&mut image, 7, &zero_ratio);
        let got = image_settings_of(&image).expect("image settings");
        assert!(got.deepseek_row_major.expect("arm").validate().is_err());
    }

    /// `ImageTokenLayout.span` is the declared row-major image envelope:
    /// start/end ids, one interior newline id per merged row, and the 1024-token
    /// budget. A package that declares only the feature token cannot place the
    /// image span.
    #[test]
    fn the_frontend_contract_carries_the_deepseek_image_span() {
        use crate::pb::{put_msg, put_u64};
        let mut span = Vec::new();
        put_u64(&mut span, 1, 129_280);
        put_u64(&mut span, 2, 129_283);
        put_u64(&mut span, 3, 1024);
        put_u64(&mut span, 4, 129_282);
        let mut layout = Vec::new();
        put_u64(&mut layout, 1, 129_281);
        put_msg(&mut layout, 2, &span);
        let mut frontend = Vec::new();
        put_u64(&mut frontend, 3, 7);
        put_u64(&mut frontend, 4, 7);
        put_msg(&mut frontend, 10, &layout);
        let mut envelope = Vec::new();
        put_u64(&mut envelope, 1, 3);
        put_u64(&mut envelope, 2, 129_280);
        put_u64(&mut envelope, 3, 129_284);
        put_msg(&mut envelope, 4, &[]);
        put_msg(&mut envelope, 5, &[]);
        envelope.extend(graph("prefill64", &[("token_ids", 7, 4)]));
        put_msg(&mut envelope, 7, &frontend);
        let got = parse_model_contract(&envelope).expect("model contract");
        assert_eq!(got.frontend.image_layout, Some(7));
        assert_eq!(got.frontend.image_preparation, Some(7));
        assert_eq!(got.frontend.image_token, Some(129_281));
        let span = got.frontend.image_span.expect("image span");
        assert_eq!(span.start_token, 129_280);
        assert_eq!(span.end_token, 129_283);
        assert_eq!(span.max_tokens, 1024);
        assert_eq!(span.interior_tokens, [129_282]);
        assert!(span.unscoped_tokens.is_empty());
    }

    /// The same `f2.f9` block, read through the FrontendSettings (`Info.f8`)
    /// path that `contract_stage` uses for the loaded package. The image is
    /// declared as a Gemma 4 profile rather than a Qwen pixel bound.
    #[test]
    fn the_frontend_settings_carry_the_gemma4_image_profile() {
        use crate::pb::{put_msg, put_u64};
        let mut profile = Vec::new();
        put_u64(&mut profile, 1, 16);
        put_u64(&mut profile, 2, 3);
        put_u64(&mut profile, 3, 280);
        put_u64(&mut profile, 4, 258_880);
        put_u64(&mut profile, 5, 255_999);
        put_u64(&mut profile, 6, 258_882);
        let mut image = Vec::new();
        put_msg(&mut image, 9, &profile);
        let got = image_settings_of(&image).expect("gemma4 image settings");
        let g = got.gemma4.expect("gemma4 arm");
        assert_eq!((g.patch, g.pool, g.max_soft_tokens), (16, 3, 280));
        assert_eq!(g.image_token_id, Some(258_880));
        assert_eq!(g.boi_token_id, Some(255_999));
        assert_eq!(g.eoi_token_id, Some(258_882));
        assert!(got.qwen.is_none() && got.patch_merge.is_none() && got.gemma4_v6.is_none());
    }

    /// Build the `ImageSettings` body that carries one field-9 profile.
    #[cfg(test)]
    fn field_nine_profile(
        patch_size: u64,
        min_pixels: u64,
        max_pixels: u64,
        mean: &[f32],
        std: &[f32],
        packed: bool,
        tokens: (&str, &str, &str),
    ) -> Vec<u8> {
        use crate::pb::{put_f32, put_msg, put_packed_f32, put_str, put_u64};
        let mut profile = Vec::new();
        put_u64(&mut profile, 1, patch_size);
        put_u64(&mut profile, 2, min_pixels);
        put_u64(&mut profile, 3, max_pixels);
        if packed {
            put_packed_f32(&mut profile, 4, mean);
            put_packed_f32(&mut profile, 5, std);
        } else {
            for value in mean {
                put_f32(&mut profile, 4, *value);
            }
            for value in std {
                put_f32(&mut profile, 5, *value);
            }
        }
        put_str(&mut profile, 6, tokens.0);
        put_str(&mut profile, 7, tokens.1);
        put_str(&mut profile, 8, tokens.2);
        let mut image = Vec::new();
        put_msg(&mut image, 9, &profile);
        image
    }

    const CLIP_MEAN: [f32; 3] = [0.481_454_66, 0.457_827_5, 0.408_210_73];
    const CLIP_STD: [f32; 3] = [0.268_629_54, 0.261_302_6, 0.275_777_1];

    /// The reference accepts the CLIP normalisation its own `processor()` test
    /// uses. Both legal repeated-float wire forms must parse to the same arm.
    #[test]
    fn a_clip_patch_merge_profile_is_valid_in_both_float_wire_forms() {
        for packed in [false, true] {
            let image = field_nine_profile(
                14,
                3136,
                451_584,
                &CLIP_MEAN,
                &CLIP_STD,
                packed,
                ("image", "start", "end"),
            );
            let got = image_settings_of(&image).expect("patch-merge arm");
            assert!(got.gemma4_v6.is_none());
            let profile = got.patch_merge.expect("upstream PatchMerge arm");
            assert_eq!(
                (profile.patch_size, profile.min_pixels, profile.max_pixels),
                (14, 3136, 451_584)
            );
            assert!(profile.mean_is_finite && profile.std_is_positive);
            assert!(profile.tokens_are_distinct);
            profile.validate().expect("valid CLIP profile");
            assert_eq!(profile.max_patches(), 2_304);
        }
    }

    /// Everything the pinned `patch_merge.rs` refuses must be refused, including
    /// the packed form that used to look like "no normalisation".
    #[test]
    fn upstream_invalid_patch_merge_profiles_are_refused() {
        let identity_mean = [0.0, 0.0, 0.0];
        let identity_std = [1.0, 1.0, 1.0];
        let cases = [
            field_nine_profile(
                15,
                65_536,
                16_777_216,
                &identity_mean,
                &identity_std,
                false,
                ("a", "b", "c"),
            ),
            field_nine_profile(
                14,
                0,
                16_777_216,
                &identity_mean,
                &identity_std,
                false,
                ("a", "b", "c"),
            ),
            field_nine_profile(
                14,
                65_536,
                1024,
                &identity_mean,
                &identity_std,
                false,
                ("a", "b", "c"),
            ),
            field_nine_profile(
                14,
                65_536,
                16_777_216,
                &[f32::NAN, 0.0, 0.0],
                &identity_std,
                false,
                ("a", "b", "c"),
            ),
            field_nine_profile(
                14,
                65_536,
                16_777_216,
                &identity_mean,
                &[0.0, 0.0, 0.0],
                true,
                ("a", "b", "c"),
            ),
            field_nine_profile(
                14,
                65_536,
                16_777_216,
                &identity_mean,
                &[-1.0, 1.0, 1.0],
                false,
                ("a", "b", "c"),
            ),
            field_nine_profile(
                14,
                65_536,
                16_777_216,
                &[0.0, 0.0],
                &identity_std,
                false,
                ("a", "b", "c"),
            ),
            field_nine_profile(
                14,
                65_536,
                16_777_216,
                &identity_mean,
                &[1.0, 1.0, 1.0, 1.0],
                false,
                ("a", "b", "c"),
            ),
            field_nine_profile(
                14,
                65_536,
                16_777_216,
                &identity_mean,
                &identity_std,
                false,
                ("a", "a", "c"),
            ),
            field_nine_profile(
                14,
                65_536,
                16_777_216,
                &identity_mean,
                &identity_std,
                false,
                ("", "b", "c"),
            ),
        ];
        for image in cases {
            let got = image_settings_of(&image).expect("patch-merge arm parses");
            let profile = got.patch_merge.expect("upstream PatchMerge arm");
            let err = profile.validate().expect_err("profile must fail closed");
            assert!(err.contains("invalid temporal patch-merge"), "{err}");
        }

        // A packed body that is not a whole number of f32s is malformed, not
        // "no mean/std": it must fail closed too.
        use crate::pb::{put_bytes, put_msg, put_str, put_u64};
        let mut profile = Vec::new();
        put_u64(&mut profile, 1, 14);
        put_u64(&mut profile, 2, 65_536);
        put_u64(&mut profile, 3, 16_777_216);
        put_bytes(&mut profile, 4, &[0, 0, 0]);
        for token in [6, 7, 8] {
            put_str(&mut profile, token, "token");
        }
        let mut image = Vec::new();
        put_msg(&mut image, 9, &profile);
        let got = image_settings_of(&image).expect("malformed floats still parse");
        let profile = got.patch_merge.expect("upstream PatchMerge arm");
        assert!(!profile.mean_is_finite);
        assert!(profile.validate().is_err());
    }

    /// The local packager v6 Gemma 4 profile reuses field 9 with patch 16 and
    /// field 2 = patch area. It stays a separate arm so the upstream patch-14
    /// contract is not weakened and the P9 package still parses.
    #[test]
    fn the_local_format6_gemma4_profile_is_a_separate_arm() {
        let image = field_nine_profile(
            16,
            256,
            1_050_624,
            &[0.0, 0.0, 0.0],
            &[1.0, 1.0, 1.0],
            true,
            ("<|image|>", "<|image>", "<image|>"),
        );
        let got = image_settings_of(&image).expect("local Gemma 4 arm");
        assert!(got.patch_merge.is_none());
        let profile = got.gemma4_v6.expect("local Gemma 4 arm");
        assert_eq!(profile.patch_size, 16);
        assert_eq!(profile.max_patches, 4_104);
        profile.validate().expect("valid local profile");
    }

    /// An all-zero Qwen arm is declared, not absent. Validation, not a non-zero
    /// field, decides whether the package is refused.
    #[test]
    fn an_all_zero_qwen_arm_remains_declared() {
        use crate::pb::{put_msg, put_u64};
        for body in [vec![], {
            let mut arm = Vec::new();
            put_u64(&mut arm, 1, 0);
            put_u64(&mut arm, 2, 0);
            arm
        }] {
            let mut image = Vec::new();
            put_msg(&mut image, 1, &body);
            let got = image_settings_of(&image).expect("declared Qwen arm");
            let qwen = got.qwen.expect("present arm");
            assert_eq!((qwen.min_pixels, qwen.max_pixels), (0, 0));
            assert!(qwen.validate().is_err(), "zero arm must fail validation");
        }
    }

    /// The patched v6 schema moved the Gemma 4 arm from oneof field 9 to field
    /// 11, because field 9 is `PatchMergeImageSettings`. The reader must follow
    /// the current arm; otherwise a layout-11 package is fed the Qwen processor
    /// and answers from the text alone.
    #[test]
    fn a_v6_gemma4_profile_is_read_from_field_eleven() {
        use crate::pb::{put_msg, put_u64};
        let mut profile = Vec::new();
        put_u64(&mut profile, 1, 16);
        put_u64(&mut profile, 2, 3);
        put_u64(&mut profile, 3, 280);
        put_u64(&mut profile, 4, 258_880);
        put_u64(&mut profile, 5, 255_999);
        put_u64(&mut profile, 6, 258_882);
        let mut image = Vec::new();
        put_msg(&mut image, 11, &profile);
        let got = image_settings_of(&image).expect("v6 gemma4 image settings");
        let g = got.gemma4.expect("gemma4 arm");
        assert_eq!((g.patch, g.pool, g.max_soft_tokens), (16, 3, 280));
        assert_eq!(g.image_token_id, Some(258_880));
        assert_eq!(g.boi_token_id, Some(255_999));
        assert_eq!(g.eoi_token_id, Some(258_882));
        assert_eq!(image_layout_name(11), "Gemma4");
        assert_eq!(image_layout_name(10), "Siglip");
    }

    /// The current schema's SigLIP arm is oneof field 10 with four varints:
    /// square side, patch side, image token and text tokens per image. The
    /// name mapping alone did not make `image_geometry` consume it.
    #[test]
    fn a_v6_siglip_profile_is_read_from_field_ten() {
        use crate::pb::{put_msg, put_u64};
        let mut profile = Vec::new();
        put_u64(&mut profile, 1, 448);
        put_u64(&mut profile, 2, 14);
        put_u64(&mut profile, 3, 262_144);
        put_u64(&mut profile, 4, 64);
        let mut image = Vec::new();
        put_msg(&mut image, 10, &profile);
        let got = image_settings_of(&image).expect("v6 siglip image settings");
        let s = got.siglip.expect("siglip arm");
        assert_eq!((s.image_size, s.patch, s.image_seq_length), (448, 14, 64));
        assert_eq!(s.image_token_id, Some(262_144));
        assert_eq!(got.image_token_id, Some(262_144));
        assert!(got.gemma4.is_none() && got.patch_merge.is_none() && got.gemma4_v6.is_none());
        assert!(got.qwen.is_none());
    }

    /// `frontend_of` must follow the same arms as `image_settings_of`: field
    /// 11 carries Gemma 4's patch/pool/budget and delimiters, while field 10
    /// carries SigLIP's image token in its field 3 (not a soft-token budget).
    #[test]
    fn frontend_of_reads_the_v6_profile_arms() {
        use crate::pb::{put_msg, put_u64};
        let mut g4 = Vec::new();
        for (field, value) in [
            (1, 16),
            (2, 3),
            (3, 280),
            (4, 258_880),
            (5, 255_999),
            (6, 258_882),
        ] {
            put_u64(&mut g4, field, value);
        }
        let mut image = Vec::new();
        put_msg(&mut image, 11, &g4);
        let mut body = Vec::new();
        put_msg(&mut body, 2, &image);
        let f = frontend_of(&body).expect("frontend");
        assert_eq!(
            (f.image_patch, f.image_pool, f.image_soft_tokens),
            (Some(16), Some(3), Some(280))
        );
        assert_eq!(f.image_token, Some(258_880));
        assert_eq!((f.boi_token, f.eoi_token), (Some(255_999), Some(258_882)));

        let mut siglip = Vec::new();
        for (field, value) in [(1, 896), (2, 14), (3, 262_144), (4, 256)] {
            put_u64(&mut siglip, field, value);
        }
        let mut image = Vec::new();
        put_msg(&mut image, 10, &siglip);
        let mut body = Vec::new();
        put_msg(&mut body, 2, &image);
        let f = frontend_of(&body).expect("frontend");
        assert_eq!(f.image_token, Some(262_144));
        assert_eq!(f.image_patch, None);
        assert_eq!(f.image_soft_tokens, None);
    }

    /// A malformed or extended declaration is refused, not decoded as an
    /// absent one. The old field-2 classifier returned `None` for any tag
    /// outside 1..5, so an extended `ReasoningParser` looked like an image
    /// wrapper and a wrong decode could equal another wrong decode.
    #[test]
    fn a_malformed_frontend_body_is_refused_rather_than_read_as_absent() {
        use crate::pb::{put_msg, put_u64};
        let mut reasoning = Vec::new();
        put_u64(&mut reasoning, 1, 1);
        put_u64(&mut reasoning, 6, 1);
        let mut body = Vec::new();
        put_msg(&mut body, 2, &reasoning);
        assert!(frontend_of(&body).is_none(), "extended reasoning parser");

        // Both shapes in one field-2 body: the wrapper's message profile and
        // the reasoning marker cannot be the same declaration.
        let mut mixed = reasoning.clone();
        let mut qwen = Vec::new();
        put_u64(&mut qwen, 1, 1);
        put_msg(&mut mixed, 1, &qwen);
        let mut body = Vec::new();
        put_msg(&mut body, 2, &mixed);
        assert!(frontend_of(&body).is_none(), "mixed wrapper and parser");

        // Truncated packed tokens and a malformed prefix boundary.
        assert!(frontend_of(&[0x2a, 0x02, 0x80]).is_none(), "packed tokens");
        assert!(frontend_of(&[0x4a, 0x02, 0x08]).is_none(), "prefix");
    }

    /// The two `FrontendContract` bodies a DeepSeek V4.1 export writes, from
    /// the export recipe at pin `94c45add`
    /// (`ignition/recipes/deepseek41/contract.py:16-26,50`): `VISION_FRONTEND`
    /// for the image package and the text-only `FRONTEND` that
    /// `--language-model-only` selects. Both were serialized from that pin's
    /// helper (`ignition/preparation/contract.py:92-100`).
    ///
    /// The only permitted difference is the vision block (3, 4, 10) and the
    /// text-only input guard (5). Everything the chat path reads — tools (1),
    /// the reasoning parser (2), the assistant marker (7), the turn markers
    /// (8) and the prefix boundary (9) — is byte-identical, or the export gate
    /// is a STOP.
    const DSV41_VISION_FRONTEND: &str = concat!(
        "0a0508031a0120",
        "1215080112073c7468696e6b3e1a083c2f7468696e6b3e",
        "18072007",
        "3a113cefbd9c417373697374616e74efbd9c3e",
        "420c3cefbd9c55736572efbd9c3e",
        "421b3cefbd9c656e64e296816f66e2968173656e74656e6365efbd9c3e",
        "4a0a0a0673797374656d2001",
        "52160881f20712100880f2071083f207188008220382f207"
    );
    const DSV41_TEXT_FRONTEND: &str = concat!(
        "0a0508031a0120",
        "1215080112073c7468696e6b3e1a083c2f7468696e6b3e",
        "2a03f0f107",
        "3a113cefbd9c417373697374616e74efbd9c3e",
        "420c3cefbd9c55736572efbd9c3e",
        "421b3cefbd9c656e64e296816f66e2968173656e74656e6365efbd9c3e",
        "4a0a0a0673797374656d2001"
    );

    fn unhex(text: &str) -> Vec<u8> {
        assert!(text.len().is_multiple_of(2), "odd hex length");
        (0..text.len())
            .step_by(2)
            .map(|at| u8::from_str_radix(&text[at..at + 2], 16).expect("hex"))
            .collect()
    }

    /// The manifest comparison the export gate runs, in the reader: the two
    /// DeepSeek V4.1 frontends differ only in the vision fields plus the
    /// text-only input guard. A chat-path field that moves is a STOP.
    #[test]
    fn the_ds41_text_and_vision_frontends_carry_the_same_chat_contract() {
        let vision = frontend_of(&unhex(DSV41_VISION_FRONTEND)).expect("vision frontend");
        let text = frontend_of(&unhex(DSV41_TEXT_FRONTEND)).expect("text frontend");
        // Every field the chat path reads: tools, reasoning, markers,
        // prefix boundary, mRoPE axes.
        let chat = |f: &FrontendContract| {
            (
                f.tools.clone(),
                f.reasoning.clone(),
                f.assistant_marker.clone(),
                f.message_end_markers.clone(),
                f.prefix_boundary.clone(),
                f.position_dimensions,
            )
        };
        assert_eq!(chat(&vision), chat(&text), "a chat field differs");

        // The declarations themselves, so a mis-decode cannot pass by both
        // sides landing on the same wrong value.
        let tools = text.tools.clone().expect("tool parser");
        assert_eq!(
            (
                tools.kind,
                tools.wrapping_newlines,
                tools.tag_separator.as_str()
            ),
            (3, 0, " ")
        );
        let reasoning = text.reasoning.clone().expect("reasoning parser");
        assert_eq!(
            (
                reasoning.kind,
                reasoning.open.as_str(),
                reasoning.close.as_str()
            ),
            (1, "<think>", "</think>")
        );
        assert_eq!(
            text.message_end_markers,
            vec!["<｜User｜>", "<｜end▁of▁sentence｜>"]
        );
        assert_eq!(text.assistant_marker, "<｜Assistant｜>");
        let boundary = text.prefix_boundary.clone().expect("prefix boundary");
        assert_eq!(boundary.roles, vec!["system"]);
        assert_eq!(
            (boundary.minimum_messages, boundary.continue_final_message),
            (1, false)
        );

        // The permitted delta: the vision block is present only in the image
        // package, and the text-only package guards its image placeholder.
        assert_eq!(
            (vision.image_preparation, vision.image_layout),
            (Some(7), Some(7))
        );
        let span = vision.image_span.clone().expect("image span");
        assert_eq!(vision.image_token, Some(129_281));
        assert_eq!(
            (
                span.start_token,
                span.end_token,
                span.max_tokens,
                span.interior_tokens
            ),
            (129_280, 129_283, 1024, vec![129_282])
        );
        assert!(vision.rejected_tokens.is_empty());
        assert_eq!(
            (text.image_preparation, text.image_layout, text.image_token),
            (None, None, None)
        );
        assert!(text.image_span.is_none());
        assert_eq!(text.rejected_tokens, vec![129_264]);

        // The unpacked form of a repeated uint32 is legal protobuf too.
        use crate::pb::put_u64;
        let mut body = Vec::new();
        put_u64(&mut body, 5, 129_264);
        assert_eq!(
            frontend_of(&body).expect("frontend").rejected_tokens,
            vec![129_264]
        );
    }

    /// Gemma 4 declares its image processor in `f2.f9` (patch, pooling,
    /// soft-token budget, image/boi/eoi ids). Reading only the Qwen `f2.f1`
    /// profile left layout 9 with no front end, so the E2B was shown a single
    /// `<|image|>` placeholder instead of a 256-token image span.
    #[test]
    fn the_additive_audio_surface_round_trips_before_the_graph_run() {
        use crate::pb::{put_bytes, put_msg, put_u64, put_varint};
        let mut buckets = Vec::new();
        for cap in [64u64, 128, 256, 512, 750] {
            put_varint(&mut buckets, cap);
        }
        let mut audio = Vec::new();
        for (field, value) in [
            (1, 1),
            (2, 4),
            (3, 750),
            (4, 2_999),
            (5, 128),
            (6, 480_000),
            (7, 16_000),
        ] {
            put_u64(&mut audio, field, value);
        }
        put_bytes(&mut audio, 8, &buckets);
        put_u64(&mut audio, 9, 258_881);
        put_u64(&mut audio, 10, 256_000);
        put_u64(&mut audio, 11, 258_883);
        for audio_before_frontend in [false, true] {
            let mut envelope = Vec::new();
            put_u64(&mut envelope, 1, 1);
            put_u64(&mut envelope, 2, 262_144);
            put_u64(&mut envelope, 3, 262_144);
            put_msg(&mut envelope, 4, &[]);
            put_msg(&mut envelope, 5, &[]);
            if audio_before_frontend {
                put_msg(&mut envelope, 8, &audio);
                put_msg(&mut envelope, 7, &[]);
            } else {
                put_msg(&mut envelope, 7, &[]);
                put_msg(&mut envelope, 8, &audio);
            }
            envelope.extend(graph("audio64", &[("audio_num_tokens", 40, 1)]));
            let got = parse_model_contract(&envelope).expect("model contract");
            assert_eq!(got.version, 1);
            assert_eq!(got.vocabulary, 262_144);
            let audio = got.audio.expect("audio surface");
            assert_eq!(audio.version, 1);
            assert_eq!(audio.feature_slots, 4);
            assert_eq!(audio.soft_tokens_per_request, 750);
            assert_eq!(audio.mel_frames_per_request, 2_999);
            assert_eq!(audio.mel_bins, 128);
            assert_eq!(audio.samples_per_request, 480_000);
            assert_eq!(audio.sample_rate, 16_000);
            assert_eq!(audio.soft_token_buckets, [64, 128, 256, 512, 750]);
            assert_eq!(audio.audio_token, 258_881);
            assert_eq!(audio.boa_token, 256_000);
            assert_eq!(audio.eoa_token, 258_883);
            assert_eq!(got.graphs[0].inputs[0].source_name(), "AudioTensor");
            assert_eq!(kind_name(13), "Audio");
        }
    }

    /// Source 40 has two signed meanings. The declared buffer name decides
    /// which: upstream's packed speculative ceiling row or Ember's audio tensor.
    #[test]
    fn source_40_is_named_by_its_declared_buffer() {
        let input = |name: &str| ContractInput {
            name: name.to_string(),
            source: SPECULATIVE_PREFIX_LIMIT,
            indexing: 2,
            value_offset: 0,
            padding: 0,
            tensor: None,
        };
        let prefix = input(SPECULATIVE_PREFIX_LIMIT_BUFFER);
        assert!(prefix.is_speculative_prefix_limit());
        assert!(!prefix.is_audio_tensor());
        assert_eq!(prefix.source_name(), "SpeculativePrefixLimit");

        let audio = input("audio_num_tokens");
        assert!(!audio.is_speculative_prefix_limit());
        assert!(audio.is_audio_tensor());
        assert_eq!(audio.source_name(), "AudioTensor");
    }

    #[test]
    fn a_siglip_profile_is_not_an_audio_surface() {
        use crate::pb::{put_msg, put_u64};
        let mut profile = Vec::new();
        put_u64(&mut profile, 1, 14);
        put_u64(&mut profile, 2, 2);
        put_u64(&mut profile, 3, 256);
        put_u64(&mut profile, 4, 262_144);
        let mut image = Vec::new();
        put_msg(&mut image, 8, &profile);
        let mut frontend = Vec::new();
        put_msg(&mut frontend, 2, &image);
        let mut envelope = Vec::new();
        put_u64(&mut envelope, 1, 1);
        put_u64(&mut envelope, 2, 262_144);
        put_u64(&mut envelope, 3, 262_144);
        put_msg(&mut envelope, 4, &[]);
        put_msg(&mut envelope, 5, &[]);
        put_msg(&mut envelope, 7, &frontend);
        envelope.extend(graph("decode1", &[("request_pending_token", 22, 1)]));

        let got = parse_model_contract(&envelope).expect("model contract");
        assert!(got.audio.is_none(), "vision profile parsed as audio");
        assert_eq!(got.version, 1);
        assert_eq!(got.vocabulary, 262_144);
    }

    #[test]
    fn an_unknown_audio_capacity_version_is_retained_for_a_named_refusal() {
        use crate::pb::put_u64;
        let mut audio = Vec::new();
        put_u64(&mut audio, 1, 9);
        put_u64(&mut audio, 2, 1);
        put_u64(&mut audio, 3, 750);
        assert_eq!(audio_of(&audio).version, 9);
        assert_eq!(audio_of(&audio).soft_tokens_per_request, 750);
    }

    #[test]
    fn gemma4s_layout_nine_profile_is_read_from_its_image_wrapper() {
        use crate::pb::{put_msg, put_u64};
        let mut profile = Vec::new();
        put_u64(&mut profile, 1, 16); // patch_size
        put_u64(&mut profile, 2, 3); // pooling_kernel_size
        put_u64(&mut profile, 3, 280); // max_soft_tokens
        put_u64(&mut profile, 4, 258_880); // <|image|>
        put_u64(&mut profile, 5, 255_999); // <|image>
        put_u64(&mut profile, 6, 258_882); // <image|>
        let mut image = Vec::new();
        put_msg(&mut image, 9, &profile); // oneof profile: gemma4
        let mut frontend = Vec::new();
        put_u64(&mut frontend, 3, 9); // ImagePreparationKind
        put_u64(&mut frontend, 4, 9); // ImageLayoutKind
        put_msg(&mut frontend, 2, &image);

        let got = frontend_of(&frontend).expect("frontend");
        assert_eq!(got.image_layout, Some(9));
        assert_eq!(image_layout_name(9), "Gemma4");
        assert_eq!(got.image_patch, Some(16));
        assert_eq!(got.image_pool, Some(3));
        assert_eq!(got.image_soft_tokens, Some(280));
        assert_eq!(got.image_token, Some(258_880));
        assert_eq!(got.boi_token, Some(255_999));
        assert_eq!(got.eoi_token, Some(258_882));
    }

    // The 30-byte envelope from the F1 ticket, as four byte-exact wire orders.
    // Each piece is written out so the tests can assemble them in any order:
    // version=1, vocabulary=5, one field-6 graph (`g`, input `x` source 1,
    // kind 5 DECODE, 14 bytes), and one field-7 frontend (preparation 1,
    // layout 1, 3 position dimensions, marker "a\n", 12 bytes).
    const ENV_VERSION: &[u8] = &[0x08, 0x01];
    const ENV_VOCABULARY: &[u8] = &[0x10, 0x05];
    const ENV_GRAPH: &[u8] = &[
        0x32, 0x0c, // field 6, a 12-byte GraphContract
        0x0a, 0x01, b'g', // name
        0x12, 0x05, 0x0a, 0x01, b'x', 0x10, 0x01, // input `x` <- Constant(1)
        0x40, 0x05, // DECODE
    ];
    const ENV_FRONTEND: &[u8] = &[
        0x3a, 0x0a, // field 7, a 10-byte FrontendContract
        0x18, 0x01, // image_preparation 1
        0x20, 0x01, // image_layout 1
        0x30, 0x03, // position_dimensions 3
        0x3a, 0x02, b'a', b'\n', // assistant_marker
    ];

    fn envelope(parts: &[&[u8]]) -> Vec<u8> {
        parts.concat()
    }

    fn assert_ticket_envelope(got: &ModelContract) {
        assert_eq!(got.version, 1);
        assert_eq!(got.vocabulary, 5);
        assert_eq!(got.graphs.len(), 1, "one graph");
        assert_eq!(got.graphs[0].name, "g");
        assert_eq!(got.graphs[0].kind, 5, "DECODE");
        assert_eq!(got.graphs[0].inputs.len(), 1);
        assert_eq!(got.graphs[0].inputs[0].name, "x");
        assert_eq!(got.graphs[0].inputs[0].source, 1, "Constant");
        assert_eq!(got.frontend.position_dimensions, 3);
        assert_eq!(got.frontend.assistant_marker, "a\n");
        assert_eq!(got.frontend.image_preparation, Some(1));
        assert_eq!(got.frontend.image_layout, Some(1));
    }

    /// Field order is a wire detail, not semantics. Packager happened to write
    /// field 7 before field 6, which hid the old parser's assumption that every
    /// envelope field ends at the graph run's start; the official generated
    /// binding writes 6 then 7, and the old parser then returned a default
    /// frontend from the same 30 bytes.
    #[test]
    fn envelope_semantics_do_not_depend_on_field_order() {
        let orders: [(&str, &[&[u8]]); 4] = [
            (
                "envelope-1-2-6-7.bin",
                &[ENV_VERSION, ENV_VOCABULARY, ENV_GRAPH, ENV_FRONTEND],
            ),
            (
                "envelope-1-7-2-6.bin",
                &[ENV_VERSION, ENV_FRONTEND, ENV_VOCABULARY, ENV_GRAPH],
            ),
            (
                "envelope-6-2-7-1.bin",
                &[ENV_GRAPH, ENV_VOCABULARY, ENV_FRONTEND, ENV_VERSION],
            ),
            (
                "envelope-7-2-1-6.bin",
                &[ENV_FRONTEND, ENV_VOCABULARY, ENV_VERSION, ENV_GRAPH],
            ),
        ];
        for (name, parts) in orders {
            let bytes = envelope(parts);
            assert_eq!(bytes.len(), 30, "{name}: the ticket's exact envelope");
            let got = parse_model_contract(&bytes)
                .unwrap_or_else(|| panic!("{name} is not a model contract"));
            assert_ticket_envelope(&got);
        }
    }

    /// `unknown-field.bin`: a field 15 after the frontend is not part of the
    /// contract and must not change it.
    #[test]
    fn an_unknown_envelope_field_is_ignored() {
        let bytes = envelope(&[
            ENV_VERSION,
            ENV_GRAPH,
            ENV_VOCABULARY,
            ENV_FRONTEND,
            &[0x7a, 0x07, b'u', b'n', b'k', b'n', b'o', b'w', b'n'],
        ]);
        assert_eq!(bytes.len(), 39);
        assert_ticket_envelope(&parse_model_contract(&bytes).expect("unknown field ignored"));
    }

    /// Duplicate singular *messages* merge in protobuf, they are not replaced
    /// wholesale: a field in the first frontend copy and a different field in
    /// the second are both kept (the subfield each copy carries). Repeated
    /// field 6 is not singular: both graph records must survive.
    #[test]
    fn duplicate_envelope_fields_follow_protobuf_rules() {
        // First copy: assistant_marker "first" only.
        let first = [0x3a, 0x07, 0x3a, 0x05, b'f', b'i', b'r', b's', b't'];
        // Second copy: position_dimensions 7 only.
        let second = [0x3a, 0x02, 0x30, 0x07];
        let bytes = envelope(&[ENV_VERSION, ENV_VOCABULARY, &first, &second, ENV_GRAPH]);
        let got = parse_model_contract(&bytes).expect("contract");
        assert_eq!(
            got.frontend.assistant_marker, "first",
            "a message field only in the first copy survives the merge"
        );
        assert_eq!(
            got.frontend.position_dimensions, 7,
            "a scalar only in the second copy is merged in"
        );
        assert_eq!(got.frontend.image_preparation, None);

        // `duplicate-frontend.bin`: an empty first copy followed by a copy
        // carrying the ticket frontend. Last-wins subfields still hold inside
        // the merged message, so the marker is "last\n".
        let last = [
            0x3a, 0x0d, // field 7, 13 bytes
            0x18, 0x01, 0x20, 0x01, 0x30, 0x03, // preparation, layout, 3 axes
            0x3a, 0x05, b'l', b'a', b's', b't', b'\n', // marker "last\n"
        ];
        let bytes = envelope(&[ENV_VERSION, ENV_VOCABULARY, &[0x3a, 0x00], &last, ENV_GRAPH]);
        assert_eq!(bytes.len(), 35);
        let got = parse_model_contract(&bytes).expect("contract");
        assert_eq!(got.frontend.assistant_marker, "last\n");
        assert_eq!(got.frontend.position_dimensions, 3);

        let bytes = envelope(&[
            ENV_VERSION,
            ENV_VOCABULARY,
            ENV_FRONTEND,
            ENV_GRAPH,
            ENV_GRAPH,
        ]);
        let got = parse_model_contract(&bytes).expect("contract");
        assert_eq!(
            got.graphs
                .iter()
                .map(|g| g.name.as_str())
                .collect::<Vec<_>>(),
            ["g", "g"],
            "repeated graph field 6 appends in wire order"
        );
    }

    /// An absent field 7 is the empty frontend message, the shape payload-2
    /// prepared contracts legitimately use. The F1 bug was that a *present*
    /// frontend in the 6-then-7 order was replaced by that default.
    #[test]
    fn an_absent_frontend_is_the_empty_frontend() {
        // missing-frontend.bin: [1, 2, 6]
        let bytes = envelope(&[ENV_VERSION, ENV_VOCABULARY, ENV_GRAPH]);
        assert_eq!(bytes.len(), 18);
        let got = parse_model_contract(&bytes).expect("an absent frontend is empty");
        assert_eq!(got.frontend, FrontendContract::default());
        assert_eq!(got.version, 1);
        assert_eq!(got.vocabulary, 5);
        assert_eq!(got.graphs.len(), 1);
    }

    /// Fields that are genuinely absent or invalid are a refusal: staging
    /// decisions are made from these numbers.
    #[test]
    fn a_missing_or_invalid_envelope_field_fails_closed() {
        // missing-graph.bin: [1, 2, 7]
        let bytes = envelope(&[ENV_VERSION, ENV_VOCABULARY, ENV_FRONTEND]);
        assert_eq!(bytes.len(), 16);
        assert!(parse_model_contract(&bytes).is_none(), "no graph");

        let bytes = envelope(&[ENV_VERSION, ENV_FRONTEND, ENV_GRAPH]);
        assert!(parse_model_contract(&bytes).is_none(), "no vocabulary");

        let bytes = envelope(&[ENV_VOCABULARY, ENV_FRONTEND, ENV_GRAPH]);
        assert!(parse_model_contract(&bytes).is_none(), "no version");

        // invalid-frontend-wire.bin: field 7 written as a varint.
        let bytes = envelope(&[ENV_VERSION, ENV_VOCABULARY, ENV_GRAPH, &[0x38, 0x01]]);
        assert_eq!(bytes.len(), 20);
        assert!(
            parse_model_contract(&bytes).is_none(),
            "field 7 with the wrong wire type"
        );
    }

    /// A file tail carries a prefix around the envelope, so the exact parse
    /// fails and the graph run is the anchor. The fields after the run must be
    /// read too: the official 6-then-7 order puts the frontend there, and a
    /// trailing cache must combine with the pre-run version/vocabulary.
    #[test]
    fn the_tail_scan_reads_envelope_fields_after_the_graph_run() {
        let mut bytes = b"\xffprefix".to_vec();
        bytes.extend_from_slice(ENV_VERSION);
        bytes.extend_from_slice(ENV_VOCABULARY);
        bytes.extend_from_slice(ENV_GRAPH);
        bytes.extend_from_slice(ENV_FRONTEND);
        bytes.extend_from_slice(&[0x2a, 0x02, 0x08, 0x10]); // cache.page_tokens 16
        assert!(
            crate::pb::fields(&bytes).is_err(),
            "the prefix makes this a tail, not an exact body"
        );
        let got = parse_model_contract(&bytes).expect("tail contract");
        assert_eq!(got.version, 1);
        assert_eq!(got.vocabulary, 5);
        assert_eq!(got.graphs.len(), 1);
        assert_eq!(got.frontend.position_dimensions, 3);
        assert_eq!(got.frontend.assistant_marker, "a\n");
        assert_eq!(got.cache.page_tokens, 16);
    }

    /// The header can also follow the graph run (official 6,2,7,1 order) in a
    /// tail. Absence of a pre-run header must not refuse the slice before the
    /// forward scan has read it.
    #[test]
    fn the_tail_scan_reads_a_header_after_the_graph_run() {
        let mut bytes = b"\xffprefix".to_vec();
        bytes.extend_from_slice(ENV_GRAPH);
        bytes.extend_from_slice(ENV_VOCABULARY);
        bytes.extend_from_slice(ENV_FRONTEND);
        bytes.extend_from_slice(ENV_VERSION);
        assert!(
            crate::pb::fields(&bytes).is_err(),
            "the prefix makes this a tail, not an exact body"
        );
        let got = parse_model_contract(&bytes).expect("tail contract");
        assert_eq!(got.version, 1);
        assert_eq!(got.vocabulary, 5);
        assert_eq!(got.graphs.len(), 1);
        assert_eq!(got.frontend.assistant_marker, "a\n");
        assert_eq!(got.frontend.position_dimensions, 3);
    }

    /// A field 7 body that is not a protobuf message is not an empty frontend:
    /// accepting it would stage a contract that declared nothing.
    #[test]
    fn a_malformed_frontend_or_graph_body_fails_closed() {
        let bytes = envelope(&[
            ENV_VERSION,
            ENV_VOCABULARY,
            &[0x3a, 0x02, 0x0f, 0x01], // wire type 7 inside the frontend
            ENV_GRAPH,
        ]);
        assert!(parse_model_contract(&bytes).is_none(), "malformed frontend");

        // The official 6-then-7 order puts the same malformed frontend after
        // the graph run, where the tail scan must reject it too rather than
        // falling back to the empty frontend.
        let bytes = envelope(&[
            ENV_VERSION,
            ENV_VOCABULARY,
            ENV_GRAPH,
            &[0x3a, 0x02, 0x0f, 0x01], // wire type 7 inside the frontend
        ]);
        assert!(
            parse_model_contract(&bytes).is_none(),
            "malformed trailing frontend"
        );

        // Malformed vision/cache messages before the run are equally a
        // present-but-invalid field, not a default capacity.
        for field in [0x22, 0x2a] {
            let bytes = envelope(&[
                ENV_VERSION,
                ENV_VOCABULARY,
                &[field, 0x02, 0x0f, 0x01],
                ENV_GRAPH,
            ]);
            assert!(
                parse_model_contract(&bytes).is_none(),
                "malformed capacity field {field:#x}"
            );
        }

        let bytes = envelope(&[
            ENV_VERSION,
            ENV_VOCABULARY,
            ENV_FRONTEND,
            &[0x32, 0x02, 0xff, 0xff], // field 6 body is not a GraphContract
        ]);
        assert!(parse_model_contract(&bytes).is_none(), "malformed graph");
    }

    /// The R2 blocker: the official 30-byte envelope minus its last frontend
    /// byte silently returned `Some(frontend.position_dimensions = 0,
    /// assistant_marker = "")`. A present-but-truncated frontend must be a
    /// refusal, never the empty/default message. The pinned official binding
    /// (`prost` 0.14.4) returns `BufferUnderflow` for the same bytes.
    #[test]
    fn a_truncated_frontend_is_not_the_empty_frontend() {
        let complete = envelope(&[ENV_VERSION, ENV_VOCABULARY, ENV_GRAPH, ENV_FRONTEND]);
        assert_eq!(complete.len(), 30);
        for cut in 1..ENV_FRONTEND.len() {
            let bytes = &complete[..complete.len() - cut];
            assert!(
                parse_model_contract(bytes).is_none(),
                "frontend truncated by {cut} byte(s)"
            );
        }
        // The exact 29-byte fixture from the earlier check.
        assert!(
            parse_model_contract(&complete[..29]).is_none(),
            "the 29-byte truncated envelope"
        );
        // The same bytes after an opaque prefix take the tail path.
        let mut tail = b"\xfftruncated".to_vec();
        tail.extend_from_slice(&complete[..29]);
        assert!(
            parse_model_contract(&tail).is_none(),
            "the 29-byte truncated envelope in a tail"
        );

        // A graph truncated by one byte is refused by the same rule, not
        // reinterpreted as a shorter graph record.
        let graph_truncated = envelope(&[
            ENV_VERSION,
            ENV_VOCABULARY,
            ENV_FRONTEND,
            &ENV_GRAPH[..ENV_GRAPH.len() - 1],
        ]);
        assert_eq!(graph_truncated.len(), 29);
        assert!(
            parse_model_contract(&graph_truncated).is_none(),
            "truncated graph"
        );
    }

    /// Every known envelope field, present with a truncated value or a
    /// malformed body, is a refusal. This covers all eight numbers, not just
    /// field 7, and both sides of the graph run.
    #[test]
    fn every_known_envelope_field_fails_closed_when_truncated_or_malformed() {
        const PREFIX: &[u8] = b"\xfftruncated-tail";
        let complete = envelope(&[ENV_VERSION, ENV_VOCABULARY, ENV_GRAPH, ENV_FRONTEND]);
        // Varint fields 1..=3 lose their value; length-delimited fields 4..=8
        // declare more body bytes than the slice carries.
        let truncated: [(&str, &[u8]); 8] = [
            ("version", &[0x08, 0x80]),
            ("vocabulary", &[0x10, 0x80]),
            ("input vocabulary", &[0x18, 0x80]),
            ("vision", &[0x22, 0x05, 0x08]),
            ("cache", &[0x2a, 0x05, 0x08]),
            ("graphs", &[0x32, 0x05, 0x0a]),
            ("frontend", &[0x3a, 0x05, 0x08]),
            ("audio", &[0x42, 0x05, 0x08]),
        ];
        for (name, trailer) in truncated {
            let mut bytes = PREFIX.to_vec();
            bytes.extend_from_slice(&complete);
            bytes.extend_from_slice(trailer);
            assert!(
                parse_model_contract(&bytes).is_none(),
                "truncated {name} after the envelope"
            );
        }
        // A complete field of the right wire type whose body is not a message
        // is equally a present-but-malformed field.
        let malformed: [(&str, &[u8]); 5] = [
            ("vision", &[0x22, 0x02, 0x0f, 0x01]),
            ("cache", &[0x2a, 0x02, 0x0f, 0x01]),
            ("graphs", &[0x32, 0x02, 0xff, 0xff]),
            ("frontend", &[0x3a, 0x02, 0x0f, 0x01]),
            ("audio", &[0x42, 0x02, 0x0f, 0x01]),
        ];
        for (name, trailer) in malformed {
            let mut bytes = PREFIX.to_vec();
            bytes.extend_from_slice(&complete);
            bytes.extend_from_slice(trailer);
            assert!(
                parse_model_contract(&bytes).is_none(),
                "malformed {name} after the envelope"
            );
        }
        // The same malformed bodies before the graph run, where the backward
        // walk reaches them only because the wire header precedes them.
        for (name, field) in malformed {
            let mut bytes = PREFIX.to_vec();
            bytes.extend_from_slice(ENV_VERSION);
            bytes.extend_from_slice(ENV_VOCABULARY);
            bytes.extend_from_slice(field);
            bytes.extend_from_slice(ENV_GRAPH);
            assert!(
                parse_model_contract(&bytes).is_none(),
                "malformed {name} before the graph run"
            );
        }
        // Truncated varints before the run lose the header and are refused as
        // a missing version/vocabulary rather than parsed as something else.
        for trailer in [&[0x08u8, 0x80][..], &[0x10, 0x80], &[0x18, 0x80]] {
            let mut bytes = PREFIX.to_vec();
            bytes.extend_from_slice(ENV_VERSION);
            bytes.extend_from_slice(ENV_VOCABULARY);
            bytes.extend_from_slice(trailer);
            bytes.extend_from_slice(ENV_GRAPH);
            assert!(
                parse_model_contract(&bytes).is_none(),
                "truncated header field before the graph run"
            );
        }
    }

    /// The official binding parses the same 30 bytes in every field order. The
    /// tail path must agree: all 24 permutations of `1,2,6,7` after an opaque
    /// prefix return the ticket contract.
    #[test]
    fn the_tail_scan_is_field_order_independent_for_every_permutation() {
        const PREFIX: &[u8] = b"\xffpermutation-tail";
        let fields: [&[u8]; 4] = [ENV_VERSION, ENV_VOCABULARY, ENV_GRAPH, ENV_FRONTEND];
        let mut seen = 0;
        for a in 0..4 {
            for b in 0..4 {
                if b == a {
                    continue;
                }
                for c in 0..4 {
                    if c == a || c == b {
                        continue;
                    }
                    for d in 0..4 {
                        if d == a || d == b || d == c {
                            continue;
                        }
                        let order = [a, b, c, d];
                        let mut bytes = PREFIX.to_vec();
                        for index in order {
                            bytes.extend_from_slice(fields[index]);
                        }
                        assert!(
                            crate::pb::fields(&bytes).is_err(),
                            "order {order:?} is a tail, not an exact body"
                        );
                        let got = parse_model_contract(&bytes)
                            .unwrap_or_else(|| panic!("tail order {order:?} refused"));
                        assert_ticket_envelope(&got);
                        seen += 1;
                    }
                }
            }
        }
        assert_eq!(seen, 24, "every 1,2,6,7 permutation");
    }

    /// The enclosing record's declared length is the envelope's end. A field
    /// the enclosing record writes afterwards is not contract data even when
    /// its number and wire type fit: here outer field 1 would otherwise
    /// override `version` with 99.
    #[test]
    fn the_enclosing_record_length_bounds_the_tail_envelope() {
        let contract = envelope(&[ENV_VERSION, ENV_VOCABULARY, ENV_GRAPH, ENV_FRONTEND]);
        let mut bytes = vec![0x1a, 0x1e]; // length-delimited record, 30 bytes
        bytes.extend_from_slice(&contract);
        bytes.extend_from_slice(&[0x08, 0x63]); // outer field 1 = 99
        assert!(
            parse_exact_model_contract(&bytes).is_none(),
            "the wrapper makes this a tail"
        );
        let got = parse_model_contract(&bytes).expect("wrapped tail contract");
        assert_eq!(got.version, 1, "the outer field is outside the record");
        assert_ticket_envelope(&got);
    }

    /// Duplicate singular messages merge in a tail exactly as they do in an
    /// exact body. Last-wins would drop the first copy's non-default marker.
    #[test]
    fn duplicate_tail_frontends_merge_instead_of_last_wins() {
        let first = [0x3a, 0x07, 0x3a, 0x05, b'f', b'i', b'r', b's', b't'];
        let second = [0x3a, 0x02, 0x30, 0x07];
        for (label, parts) in [
            (
                "both before the run",
                envelope(&[ENV_VERSION, ENV_VOCABULARY, &first, &second, ENV_GRAPH]),
            ),
            (
                "one on each side",
                envelope(&[ENV_VERSION, ENV_VOCABULARY, &first, ENV_GRAPH, &second]),
            ),
        ] {
            let mut bytes = b"\xffduplicate-tail".to_vec();
            bytes.extend_from_slice(&parts);
            let got = parse_model_contract(&bytes)
                .unwrap_or_else(|| panic!("{label}: duplicate tail refused"));
            assert_eq!(got.frontend.assistant_marker, "first", "{label}");
            assert_eq!(got.frontend.position_dimensions, 7, "{label}");
            assert_eq!(got.frontend.image_preparation, None, "{label}");
        }
    }

    // The R4 earlier check's B1 geometries and B2 tail cases. Encodings follow the
    // official `ModelContract` schema: fields 1..=3 varint, 4..=8
    // length-delimited. A malformed field is one complete field whose value is
    // not a message (`0f` is wire type 7); for fields 1..=3 it is the number
    // written with the wrong wire type, which prost reports as
    // `UnexpectedWireType`. Field 8 has no number in the official proto, so a
    // complete malformed field 8 is skipped there; Ember models it as the
    // audio surface and refuses it rather than defaulting.
    const UNKNOWN_ENVELOPE_FIELD: &[u8] = &[0x7a, 0x02, 0x08, 0x01];
    const TRUNCATED_FIELDS: [&[u8]; 8] = [
        &[0x08, 0x80],
        &[0x10, 0x80],
        &[0x18, 0x80],
        &[0x22, 0x05, 0x08],
        &[0x2a, 0x05, 0x08],
        &[0x32, 0x05, 0x0a],
        &[0x3a, 0x05, 0x08],
        &[0x42, 0x05, 0x08],
    ];
    const MALFORMED_FIELDS: [&[u8]; 8] = [
        &[0x0a, 0x02, 0x0f, 0x01],
        &[0x12, 0x02, 0x0f, 0x01],
        &[0x1a, 0x02, 0x0f, 0x01],
        &[0x22, 0x02, 0x0f, 0x01],
        &[0x2a, 0x02, 0x0f, 0x01],
        &[0x32, 0x02, 0x0f, 0x01],
        &[0x3a, 0x02, 0x0f, 0x01],
        &[0x42, 0x02, 0x0f, 0x01],
    ];

    /// B1 geometry 1: the official binding skips an unknown field and then
    /// fails on the truncated known field behind it. The tail scan must keep
    /// scanning after a complete unknown field instead of ending the envelope
    /// at its key. The earlier check's exact 26 bytes (no prefix) must be refused.
    #[test]
    fn an_unknown_field_does_not_hide_a_truncated_field_after_it() {
        let repro = [
            0x08, 0x01, 0x10, 0x05, 0x32, 0x0c, 0x0a, 0x01, b'g', 0x12, 0x05, 0x0a, 0x01, 0x78,
            0x10, 0x01, 0x40, 0x05, 0x7a, 0x02, 0x08, 0x01, 0x3a, 0x0a, 0x18, 0x01,
        ];
        assert_eq!(repro.len(), 26, "the earlier check's exact repro");
        assert!(
            parse_model_contract(&repro).is_none(),
            "an unknown field must not end the envelope before a truncated frontend"
        );
        for (label, bad) in TRUNCATED_FIELDS
            .iter()
            .chain(MALFORMED_FIELDS.iter())
            .enumerate()
        {
            let bytes = envelope(&[
                ENV_VERSION,
                ENV_VOCABULARY,
                ENV_GRAPH,
                UNKNOWN_ENVELOPE_FIELD,
                bad,
                ENV_FRONTEND,
            ]);
            assert!(
                parse_model_contract(&bytes).is_none(),
                "field case {label} after an unknown field must be refused"
            );
        }
    }

    /// B1 geometry 2: a field cut off before the graph is part of the envelope,
    /// not an opaque prefix. The earlier check's 19 bytes (`3a 32` declares a
    /// 50-byte frontend that runs past the slice) and the invalid-wire and
    /// truncated-length variants are all `BufferUnderflow`/`InvalidWireType`
    /// in prost, so they must be `None` here.
    #[test]
    fn a_truncated_field_before_the_graph_is_not_a_prefix() {
        let repro = [
            0x3a, 0x32, 0x0c, 0x0a, 0x01, b'g', 0x12, 0x05, 0x0a, 0x01, 0x78, 0x10, 0x01, 0x40,
            0x05, 0x08, 0x01, 0x10, 0x05,
        ];
        assert_eq!(repro.len(), 19, "the earlier check's exact repro");
        assert!(
            parse_model_contract(&repro).is_none(),
            "a truncated frontend before the graph must not become a prefix"
        );
        for bad in [&[0x3a, 0x80][..], &[0x7f, 0x00], &[0x00], &[0x0f]] {
            let mut bytes = bad.to_vec();
            bytes.extend_from_slice(ENV_GRAPH);
            bytes.extend_from_slice(ENV_VERSION);
            bytes.extend_from_slice(ENV_VOCABULARY);
            assert!(
                parse_model_contract(&bytes).is_none(),
                "pre-graph bytes {bad:02x?} cannot be an opaque prefix"
            );
        }
        for (label, bad) in TRUNCATED_FIELDS
            .iter()
            .chain(MALFORMED_FIELDS.iter())
            .enumerate()
        {
            // Bare: the bad field is the whole prefix. The header follows the
            // graph, so an acceptor would return a defaulted contract.
            let mut bytes = bad.to_vec();
            bytes.extend_from_slice(ENV_GRAPH);
            bytes.extend_from_slice(ENV_VERSION);
            bytes.extend_from_slice(ENV_VOCABULARY);
            assert!(
                parse_model_contract(&bytes).is_none(),
                "truncated/malformed field case {label} before the graph"
            );
            // The same field behind a complete unknown field and header.
            let bytes = envelope(&[
                ENV_VERSION,
                ENV_VOCABULARY,
                UNKNOWN_ENVELOPE_FIELD,
                bad,
                ENV_GRAPH,
            ]);
            assert!(
                parse_model_contract(&bytes).is_none(),
                "field case {label} before the graph behind an unknown field"
            );
        }
    }

    /// B2: a malformed byte sequence after the envelope is a file-tail suffix,
    /// not contract data. Every `1,2,6,7` order followed by `\xffsuffix` must
    /// still read the full ticket envelope; the R4 head refused all 24 because
    /// the forward scan treated an invalid wire type as a truncated field.
    #[test]
    fn an_opaque_suffix_does_not_end_the_contract() {
        let fields = [ENV_VERSION, ENV_VOCABULARY, ENV_GRAPH, ENV_FRONTEND];
        let mut seen = 0;
        for a in 0..4 {
            for b in 0..4 {
                if b == a {
                    continue;
                }
                for c in 0..4 {
                    if c == a || c == b {
                        continue;
                    }
                    for d in 0..4 {
                        if d == a || d == b || d == c {
                            continue;
                        }
                        let mut bytes = Vec::new();
                        for index in [a, b, c, d] {
                            bytes.extend_from_slice(fields[index]);
                        }
                        bytes.extend_from_slice(b"\xffsuffix");
                        let got = parse_model_contract(&bytes)
                            .unwrap_or_else(|| panic!("suffix order {a}{b}{c}{d} refused"));
                        assert_ticket_envelope(&got);
                        seen += 1;
                    }
                }
            }
        }
        assert_eq!(seen, 24, "every 1,2,6,7 order with a malformed suffix");

        let mut bytes = b"\xffpermutation-tail".to_vec();
        bytes.extend_from_slice(ENV_VERSION);
        bytes.extend_from_slice(ENV_VOCABULARY);
        bytes.extend_from_slice(ENV_GRAPH);
        bytes.extend_from_slice(ENV_FRONTEND);
        bytes.extend_from_slice(b"\xffsuffix");
        assert_ticket_envelope(&parse_model_contract(&bytes).expect("both edges opaque"));

        // A one-byte key that `field_at` cannot finish is not an opaque
        // suffix: this is the R2 "invalid wire type 7 after the graph" case
        // (official `InvalidWireType`), with and without a frontend behind it.
        for (label, parts) in [
            (
                "invalid wire type at the end",
                envelope(&[ENV_VERSION, ENV_VOCABULARY, ENV_GRAPH, &[0x0f, 0x01]]),
            ),
            (
                "invalid wire type before the frontend",
                envelope(&[
                    ENV_VERSION,
                    ENV_VOCABULARY,
                    ENV_GRAPH,
                    &[0x0f, 0x01],
                    ENV_FRONTEND,
                ]),
            ),
            (
                "field zero after the envelope",
                envelope(&[ENV_VERSION, ENV_VOCABULARY, ENV_GRAPH, &[0x00]]),
            ),
        ] {
            assert!(
                parse_model_contract(&parts).is_none(),
                "{label} must be refused, not taken as a suffix"
            );
        }
    }

    /// B2: an unknown field between the graph and the frontend (or between a
    /// pre-graph frontend and the graph) is skipped, in an exact body and in a
    /// prefixed tail. Ending the span at the unknown field defaulted the
    /// frontend; the official binding returns the real one.
    #[test]
    fn an_unknown_field_inside_the_tail_keeps_the_frontend() {
        for (label, parts) in [
            (
                "between graph and frontend",
                envelope(&[
                    ENV_VERSION,
                    ENV_VOCABULARY,
                    ENV_GRAPH,
                    UNKNOWN_ENVELOPE_FIELD,
                    ENV_FRONTEND,
                ]),
            ),
            (
                "between frontend and graph",
                envelope(&[
                    ENV_VERSION,
                    ENV_VOCABULARY,
                    ENV_FRONTEND,
                    UNKNOWN_ENVELOPE_FIELD,
                    ENV_GRAPH,
                ]),
            ),
        ] {
            assert_ticket_envelope(
                &parse_model_contract(&parts).unwrap_or_else(|| panic!("{label}: exact body")),
            );
            let mut bytes = b"\xffunknown-tail".to_vec();
            bytes.extend_from_slice(&parts);
            assert_ticket_envelope(
                &parse_model_contract(&bytes).unwrap_or_else(|| panic!("{label}: prefixed tail")),
            );
        }
    }
}
