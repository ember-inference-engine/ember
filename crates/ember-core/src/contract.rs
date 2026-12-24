//! The package's graph contracts: what each graph wants staged, and from where.
//!
//! A package carries, in plaintext near the end of the file, one record per graph:
//!
//! ```text
//! 32 <len>            field 6, a GraphContract
//!   0a <len> "prefill64"          1: name
//!   12 <len>                      2: an input
//!     0a <len> "request_state_rows"  1: buffer name
//!     10 <varint>                    2: ValueSource
//!     18 <varint>                    3: InputIndexing
//!     20 <sint64>  (optional)        4: value_offset, a shift inside the row
//!     28 <sint64>  (optional)        5: padding, what unused entries hold
//!     32 <len>     (optional)        6: tensor, for a named vision tensor
//!   3a <len>      (optional)        7: pending_token, a StateView whose field 1
//!                                  names the persistent device page the graph
//!                                  consumes as its next-token input
//!   40 <varint>                      8: GraphOperation (INIT..TERMINAL_PREFILL)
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
/// Upstream `ValueSource::PROMPT_LOOKAHEAD_TOKEN` (hyperflare-inference #566):
/// the prompt tokens after a prefill lane's current chunk, read by the graph's
/// advisory Engram prefetch publisher. Ember does not consume that mailbox, so
/// it stages the contract's "no following chunk" value (see
/// `stage_contract.rs`).
pub const PROMPT_LOOKAHEAD_TOKEN: u64 = 41;
/// Upstream `ValueSource::PROMPT_LOOKAHEAD_LENGTH`: how many lookahead tokens
/// each prefill lane carries; zero means no following chunk.
pub const PROMPT_LOOKAHEAD_LENGTH: u64 = 42;

/// One graph's declared inputs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GraphContract {
    pub name: String,
    /// Field 8: the graph's operation (`INIT`, `PREFILL`, `SNAPSHOT`, ...,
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
            PROMPT_LOOKAHEAD_TOKEN => "PromptLookaheadToken",
            PROMPT_LOOKAHEAD_LENGTH => "PromptLookaheadLength",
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
        14 => "TerminalPrefill",
        _ => "?",
    }
}

/// `GraphOperation::RESUME`: resumes a restored exact-prefix session to sample
/// its first output token without re-running prompt prefill.
pub const RESUME_OPERATION: u64 = 6;

/// `GraphOperation::TERMINAL_PREFILL`: the prefill that completes every
/// continuation state (all layers, sampling, the resume hidden vector and the
/// draft context). An export that declares it may make its ordinary
/// `PREFILL` graphs encoder-only.
pub const TERMINAL_PREFILL: u64 = 14;

/// Signed single-lane terminal captures for heterogeneous DP-EP waves. The
/// optional MTP suffix changes the continuation state, not the token extent.
#[must_use]
pub fn coexec_terminal_prefill_capacity(name: &str) -> Option<usize> {
    let tail = name.strip_prefix("coexec_terminal_prefill")?;
    match tail.strip_suffix("-no-mtp").unwrap_or(tail) {
        "256" => Some(256),
        "512" => Some(512),
        "1024" => Some(1024),
        _ => None,
    }
}

/// Whether a `GraphOperation` stages a prompt chunk: `PREFILL` (4) or
/// `TERMINAL_PREFILL` (14). Both bind the same prefill input set.
#[must_use]
pub fn is_prefill_operation(kind: u64) -> bool {
    matches!(kind, 4 | TERMINAL_PREFILL)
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
/// This is Ember's versioned runtime contract for the buffers flarepack already
/// emits. Current flarepack does not emit this block; an audio graph without it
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
/// normalisation: its own CLIP test uses `mean = [0.48145466, ...]` and
/// `std = [0.26862954, ...]`.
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
/// The flarepack v6 writer encodes `patch_size = 16`, puts the patch area in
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
                    let mut image = image_settings_of(b).ok_or_else(|| {
                        crate::Error::Manifest("malformed FrontendSettings.image profile".into())
                    })?;
                    // Gemma 4 declares its image token inside the arm, while
                    // Qwen and SigLIP already lift theirs here. Keep the outer
                    // field populated for consumers that read it without the
                    // model contract's frontend fallback.
                    if image.image_token_id.is_none() {
                        image.image_token_id = image.gemma4.and_then(|g| g.image_token_id);
                    }
                    out.image = Some(image);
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
    let token = |num: u32| get(num).map(u32::try_from).transpose().ok();
    Some(Gemma4Image {
        patch: get(1)?,
        pool: get(2)?,
        max_soft_tokens: get(3)?,
        image_token_id: token(4)?,
        boi_token_id: token(5)?,
        eoi_token_id: token(6)?,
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
        let image_token_id = get(4).map(u32::try_from).transpose().ok()?.unwrap_or(0);
        let video_token_id = get(5).map(u32::try_from).transpose().ok()?.unwrap_or(0);
        let position_side = get(3).map(u32::try_from).transpose().ok()?.unwrap_or(0);
        return Some(ImageSettings {
            qwen: Some(QwenImage {
                min_pixels: get(1).unwrap_or(0),
                max_pixels: get(2).unwrap_or(0),
                position_side,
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
        let image_token_id = get(3).map(u32::try_from).transpose().ok()?;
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
            gemma4: Some(gemma4_of(g4)?),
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
            gemma4: Some(gemma4_of(g4)?),
            ..Default::default()
        });
    }
    // Otherwise field 9 is one of the two v6 encodings. The pinned upstream
    // `PatchMergeImageSettings` reads fields 1-8 with field 2 as `min_pixels`.
    // The local flarepack writer reuses the shape for Gemma 4 with patch 16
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
        audio: if audio_bodies.is_empty() {
            None
        } else {
            Some(audio_of(&merged_body(&audio_bodies))?)
        },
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
        let raw_num = key >> 3;
        if key & 7 != 2 || raw_num == 0 || raw_num > crate::pb::MAX_FIELD_NUMBER {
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
        // Scanning ascending: the first valid field landing on `end` is the
        // earliest (enclosing) match.
        return Some(at);
    }
    None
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
    let raw_num = key >> 3;
    if raw_num == 0 || raw_num > crate::pb::MAX_FIELD_NUMBER {
        return None;
    }
    let num = raw_num as u32;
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

fn audio_of(body: &[u8]) -> Option<AudioCapacity> {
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
            9 => {
                out.audio_token = u32::try_from(f.as_u64().unwrap_or(0)).ok()?;
            }
            10 => {
                out.boa_token = u32::try_from(f.as_u64().unwrap_or(0)).ok()?;
            }
            11 => {
                out.eoa_token = u32::try_from(f.as_u64().unwrap_or(0)).ok()?;
            }
            _ => {}
        }
    }
    Some(out)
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
            (5, Val::Varint(v)) => out.rejected_tokens.push(u32::try_from(v).ok()?),
            (5, Val::Bytes(b)) => {
                let mut tokens = Vec::new();
                let mut at = 0;
                while at < b.len() {
                    let v = crate::pb::read_varint(b, &mut at).ok()?;
                    tokens.push(u32::try_from(v).ok()?);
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
/// Scan `bytes[from..]` 8 bytes at a time for the first byte whose low 7 bits
/// equal `0x32` (field 6, length-delimited: canonical `0x32` or overlong `0xb2`).
#[inline]
fn find_field6_tag(bytes: &[u8], from: usize) -> Option<usize> {
    const MASK_7F: u64 = 0x7f7f_7f7f_7f7f_7f7f;
    const TARGET: u64 = 0x3232_3232_3232_3232;
    const LO: u64 = 0x0101_0101_0101_0101;
    const HI: u64 = 0x8080_8080_8080_8080;
    let mut i = from;
    let n = bytes.len();
    while i + 8 <= n {
        let word = u64::from_le_bytes([
            bytes[i],
            bytes[i + 1],
            bytes[i + 2],
            bytes[i + 3],
            bytes[i + 4],
            bytes[i + 5],
            bytes[i + 6],
            bytes[i + 7],
        ]);
        let diff = (word & MASK_7F) ^ TARGET;
        let has_zero = diff.wrapping_sub(LO) & !diff & HI;
        if has_zero != 0 {
            return Some(i + (has_zero.trailing_zeros() as usize >> 3));
        }
        i += 8;
    }
    while i < n {
        if bytes[i] & 0x7f == 0x32 {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// Stream every wire field of `body` without allocating a `Vec<Field>`,
/// applying the exact validation rules of `pb::fields`.
#[inline]
fn visit_wire_fields<'a>(
    body: &'a [u8],
    mut on_field: impl FnMut(u32, Val<'a>) -> Option<()>,
) -> Option<()> {
    let mut i = 0usize;
    while i < body.len() {
        let (key, next) = varint(body, i)?;
        i = next;
        let raw_num = key >> 3;
        if raw_num == 0 || raw_num > crate::pb::MAX_FIELD_NUMBER {
            return None;
        }
        let num = raw_num as u32;
        let value = match (key & 7) as u8 {
            0 => {
                let (v, next) = varint(body, i)?;
                i = next;
                Val::Varint(v)
            }
            1 => {
                let end = i.checked_add(8)?;
                let v = u64::from_le_bytes(body.get(i..end)?.try_into().ok()?);
                i = end;
                Val::Fixed64(v)
            }
            5 => {
                let end = i.checked_add(4)?;
                let v = u32::from_le_bytes(body.get(i..end)?.try_into().ok()?);
                i = end;
                Val::Fixed32(v)
            }
            2 => {
                let (len, next) = varint(body, i)?;
                i = next;
                let end = i.checked_add(usize::try_from(len).ok()?)?;
                let slice = body.get(i..end)?;
                i = end;
                Val::Bytes(slice)
            }
            _ => return None,
        };
        on_field(num, value)?;
    }
    Some(())
}

#[must_use]
pub fn graph_run(bytes: &[u8]) -> (Vec<GraphContract>, usize, usize) {
    let mut best: (Vec<GraphContract>, usize, usize) = (Vec::new(), 0, 0);
    let mut run: Vec<GraphContract> = Vec::new();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        if run.is_empty() {
            let Some(next) = find_field6_tag(bytes, i) else {
                break;
            };
            i = next;
        }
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
        if run.is_empty() {
            let Some(next) = find_field6_tag(bytes, i) else {
                break;
            };
            i = next;
        }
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
    visit_wire_fields(body, |num, value| {
        match (num, value) {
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
        Some(())
    })?;
    let name = name?;
    // A `GraphContract` with no field-2 bindings is legal protobuf
    // (`repeated ValueBinding inputs = 2;`), and flarepack writes exactly that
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
    visit_wire_fields(body, |num, value| {
        if let (2, Val::Varint(v)) = (num, value) {
            lag = v;
        }
        Some(())
    })?;
    Some(lag)
}

/// The buffer name of one `StateView` (field 1), if it has a readable one.
fn view_name(body: &[u8]) -> Option<String> {
    let mut first: Option<&[u8]> = None;
    visit_wire_fields(body, |num, value| {
        if first.is_none() {
            if let (1, Val::Bytes(b)) = (num, value) {
                first = Some(b);
            }
        }
        Some(())
    })?;
    text(first?)
}

fn input_of(body: &[u8]) -> Option<ContractInput> {
    let mut name = None;
    let mut source = None;
    let mut indexing = 0u64;
    let mut value_offset = 0i64;
    let mut padding = 0i64;
    let mut tensor = None;
    visit_wire_fields(body, |num, value| {
        match (num, value) {
            (1, Val::Bytes(b)) => name = Some(text(b)?),
            (2, Val::Varint(v)) => source = Some(v),
            (3, Val::Varint(v)) => indexing = v,
            (4, Val::Varint(v)) => value_offset = unzigzag(v),
            (5, Val::Varint(v)) => padding = unzigzag(v),
            (6, Val::Bytes(b)) => tensor = Some(text(b)?),
            _ => {}
        }
        Some(())
    })?;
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
        if shift > 63 || (shift == 63 && byte > 1) {
            return None;
        }
        value |= u64::from(byte & 0x7f) << shift;
        if byte & 0x80 == 0 {
            return Some((value, i));
        }
        shift += 7;
    }
}

#[cfg(test)]
#[rustfmt::skip]
mod tests;
