//! `ember-core` — the Flare package format, its crypto, and its graph blobs.
//!
//! Everything in this crate works offline and without a GPU: it is the layer
//! that turns a 107 GB artifact into typed, testable data.

pub mod audio;
pub mod cache;
pub mod chat;
pub mod chat_jinja;
pub mod completion;
pub mod container;
pub mod content;
pub mod contract;
pub mod crypto;
pub mod deterministic;
pub mod direct_io;
pub mod dsml;
pub mod engram;
pub mod error;
pub mod format6;
pub mod frame;
pub mod grammar;
pub mod grammar_claim;
pub mod grammar_schema;
pub mod graph;
pub mod kv_hygiene;
pub mod load;
pub mod log;
pub mod logprobs;
pub mod manifest;
pub mod mtp;
pub mod page_pool;
pub mod parallelism;
pub mod payload;
pub mod payload2;
pub mod pb;
pub mod plan;
pub mod ple;
pub mod preparation;
pub mod rank;
pub mod rank_launch;
pub mod rank_transport;
pub mod reasoning;
pub mod sampling;
pub mod stack_limit;
pub mod stage;
pub mod stage_contract;
pub mod suffix_draft;
pub mod tiebreak;
pub mod tokenizer;
pub mod tool_parser;
pub mod trust;
pub mod vision;
pub mod vmm;
mod wire;

pub use cache::{parse_patches, planes as cache_planes, Patch, Plane, PlaneKind};
pub use chat::{render as render_chat, Message, RenderOptions};
pub use content::{
    ContentIdentity, ContentIdentityItem, ContentVerification, DerivedContentIdentity,
};
pub use contract::{
    parse_contract, parse_frontend_settings, parse_model_contract, AudioCapacity, CacheContract,
    ContractInput, FrontendContract, FrontendSettings, GraphContract, ImageSettings, ModelContract,
    PageTableView, ServingContract, VisionCapacity,
};
pub use deterministic::{
    DepartureFence, FenceAbi, FenceError, FencePlan, MoeError, MoePlan, BUFFER_BYTES, KERNEL,
    MODULE, SPIN_LIMIT_CYCLES, WORLD,
};
pub use error::{Error, Result};
pub use format6::{Format6, Group, ProtectedResource, RankProtection, Span, StoredData};
pub use frame::{parse as parse_frame, Frame, FrameWrite, HostStage};
pub use grammar_claim::{validate_claim, GrammarClaimError, GrammarClaimView};
pub use grammar_schema::{
    canonical_bytes as canonical_schema_bytes, schema_sha256, schema_sha256_hex,
    validate as validate_grammar_schema, SchemaRefusal, MAX_SCHEMA_BYTES, MAX_SCHEMA_DEPTH,
    MAX_SCHEMA_VALIDATIONS,
};
pub use graph::{Bind, Edge, Graph, Memset, Node, Record, Slot};
pub use kv_hygiene::{HygieneStats, KvHygiene, PageHygiene};
pub use load::{LoadSchedule, UploadStep};
pub use logprobs::{
    chat_content, decode_frame, flag_bytes, frame_slice, validate_chat_logprobs, LaneTokens,
    LogprobGeometry, LogprobPlan, LogprobRejection, ResponseOptions, TokenLogprob, LOGPROB_FIELDS,
    LOGPROB_PAIR_FIELDS, MAX_LOGPROB_TOKEN_IDS, MAX_OUTPUT_TOKENS, MAX_TOP_LOGPROBS,
};
pub use manifest::{
    Asset, Backing, BaseModel, Blob, Buffer, CatalogRow, Device, Directory, Engram,
    ExecutionGraphRow, Facts, Footer, GraphRow, Info, InputBindingRow, Manifest, Memory,
    ModuleResource, Plan, Reservation, Row, Sampling, SamplingRange, SamplingRanges,
    SchedulerBuffer, SchedulerLayout, Section, Tokens, TunedBinding, TuningGraphRow,
};
pub use page_pool::{
    KvPoolExhausted, PageAllocPolicy, PageLease, PagePool, PagePoolError, PagePoolStats,
    PagePoolTierStats, PageTagCheck, PageTagMismatch, PageTier,
};
pub use parallelism::{
    AttentionParallel, CpPrefillContract, CpShardedKvDecodeContract, EpCodec, EpExpertLayout,
    EpShadowContract, EpShadowCsfCapacities, EpShadowSelection, ExpertParallel, NarrowModeContract,
    ParallelismContract, CP_GROUP_BIT_2, CP_GROUP_BIT_4, MAX_CP_SHARDED_KV_DECODE_BATCH,
    MAX_DP_EP_NARROW_LANES, MAX_EP_CP_PREFILL_TOKENS, MAX_EP_SHADOW_EXPERTS,
};
pub use payload::{Metadata, Package, PayloadIndex};
pub use payload2::{
    is_cp_decode_graph_name, is_narrow_graph_name, is_served_graph_name,
    strip_cp_decode_graph_prefix, strip_logical_decode_graph_prefix, strip_narrow_graph_prefix,
    unserved_graphs, LoadIoStats, Payload2, PayloadReader, SemanticContract, SemanticGraph,
    StoredPiece, StoredReadPlan, StoredReadPlanOptions, StoredRun, UnservedGraph,
    NARROW_GRAPH_PREFIX,
};
pub use plan::{kv_tokens_for, LoadPlan};
pub use ple::PleTable;
pub use sampling::{continuation_seed, ResolvedSampling, SamplingPolicy, SamplingRequest};
pub use stage::{
    synthesize, token_layout, RequestFrame, StageWrite, SynthSpec, TokenLayout, IMAGE_TOKEN,
};
pub use stage_contract::{plan_graph, Planned, StageCtx};
pub use suffix_draft::{
    build_tree_ancestor_masks, query_batch_multi_source_inline_consistent,
    query_dual_source_after_dspark_inline, query_dual_source_after_dspark_inline_consistent,
    query_multi_source_after_dspark_inline_consistent,
    query_multi_source_with_corpus_inline_consistent, sa_match_len_bucket,
    trim_extension_at_separator, verify_hybrid_dspark_sa_step, verify_tree_speculation_step,
    BatchSaQuery, BatchSaSource, FleetCorpusSa, HybridVerifyOutcome, InlineSuffixExtension,
    LaneHazardResidual, MatchLenHazardTable, PromptSelfSuffixAutomaton, SaHazardRegime,
    SharedPrefixSaCache, SuffixExtension, SuffixHazardEstimator, TreeBranchProposal,
    TreeVerifyNode, DEFAULT_FLEET_CORPUS_MAX_TOKENS, DEFAULT_MAX_QUERY_CONTEXT,
    DEFAULT_MAX_WINDOW_TOKENS, DEFAULT_MIN_MATCH_LEN, DEFAULT_SHARED_HEAD_PREFIX_TOKENS,
    DEFAULT_SHARED_PREFIX_SA_ENTRIES, DEFAULT_SHARED_PREFIX_SA_MAX_BYTES,
    DEFAULT_SHARED_PREFIX_SA_MAX_TOKENS, FLEET_CORPUS_SEPARATOR, FLEET_FALLBACK_MATCH_LEN,
    FLEET_MIN_INGEST_TOKENS, FLEET_MIN_MATCH_LEN, HEAD_FALLBACK_MATCH_LEN, MAX_INLINE_SUFFIX_EXT,
    SA_HAZARD_REGIMES, SA_IMMEDIATE_RECENCY_TOKENS, SA_MATCH_LEN_BUCKETS, SUFFIX_AGREE_SINGLE,
};
pub use tokenizer::{AddedToken, DeclaredControl, Tokenizer};
pub use trust::{TrustEntry, TrustRoot, TRUST_ROOT_SCHEMA};
pub use vision::{
    preprocess as preprocess_image, preprocess_row_major, row_major_geometry, ImagePositions,
    RowMajorGeometry, RowMajorTokens, VisionInputs, ROW_MAJOR_FLOATS,
};
pub use vmm::{parse_vmm, VmmAlloc, VmmMap, VmmPlan};
