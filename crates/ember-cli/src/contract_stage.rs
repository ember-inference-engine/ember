//! Building a request ladder from the package's own graph contracts.
//!
//! The staging module (`ember_core::stage_contract`) answers "what does this graph
//! want?". This answers "which graphs, in which order, and with which request
//! state" - the one part of a request that is a scheduler policy rather than a
//! package declaration.
//!
//! The ladder is the caller's `--graphs` list; each name is resolved to its
//! contract, and the request state for it follows from the graph's own declared
//! kind (`INIT`, `PREFILL`, `SNAPSHOT`, `DECODE`). That is why a package from
//! another packager needs no capture: its contracts say what it reads, and the
//! ladder says when.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use anyhow::{Context, Result};

use ember_core::{Frame, FrameWrite, LoadPlan, ModelContract, StageCtx};

pub(crate) mod deferred_local;
pub(crate) mod dual_checkpoint;
#[cfg(test)]
pub(crate) use chunk::smallest_decode as smallest_decode_for_test;
#[cfg(test)]
mod packed_lane_tests;
mod prefill_pipe;
mod publisher;

pub use publisher::{default_ladder_publisher, mtp_media_prefill_ladder};
pub(crate) use publisher::{
    default_ladder_publisher_cached, mtp_ladder_closes_after_snapshot_cached,
    mtp_prefill_ladder_cached,
};
#[cfg(test)]
pub use publisher::{mtp_ladder_closes_after_snapshot, mtp_prefill_ladder};
#[rustfmt::skip]
mod audio;
#[rustfmt::skip]
mod batch;
mod compiled_cache;
#[cfg(test)]
mod compiled_cache_tests;
#[rustfmt::skip]
mod chunk;
#[rustfmt::skip]
mod defaults;
#[rustfmt::skip]
mod plan;
#[rustfmt::skip]
mod vision;
#[rustfmt::skip]
mod window;
mod terminal;
pub(crate) use self::audio::*;
pub(crate) use self::batch::*;
pub(crate) use self::chunk::*;
pub(crate) use self::compiled_cache::CompiledContractCache;
pub(crate) use self::defaults::*;
pub(crate) use self::deferred_local::DeferredLocalLaunches;
pub(crate) use self::plan::*;
#[cfg(test)]
pub(crate) use self::terminal::terminal_39dbfb93_contract;
pub(crate) use self::terminal::TERMINAL_PREFILL_MIN_TOKENS;
pub(crate) use self::vision::*;
pub(crate) use self::window::*;

/// What one graph's staging looked like.
#[derive(Debug)]
pub struct Report {
    pub graph: String,
    pub bytes: usize,
    pub skipped: Vec<String>,
    /// Whether this launch samples a token. The planner computes it from the
    /// graph kind and window: a prefill only samples on its final chunk, while
    /// init/restore/snapshot/vision launches never do. The serving loop uses it
    /// to know when `request_pending_token` is this launch's fresh sample
    /// rather than the previous request's last token.
    pub sample: bool,
    /// Whether this launch reads `request_pending_token` as its next-token
    /// input. Such a launch has no staged sentinel (the page holds the previous
    /// sample), so "the sampler published nothing" must be decided from the
    /// completion record/status, not from the page: an empty record with a
    /// non-terminal status is the fail-closed return.
    pub pending_input: bool,
    /// The prompt positions a prefill launch stages, `[start, end)`. Empty for
    /// every non-prefill launch. The Engram reader stages the *next* prefill's
    /// rows after this launch, so it needs this exact window rather than a
    /// whole-prompt hash.
    pub prompt_start: usize,
    pub prompt_end: usize,
    /// The completion-table frame this launch writes. The runtime stages
    /// `frame_index` with every launch (the official executor alternates
    /// `next_sequence % frames`); the host must read this frame, not a mutable
    /// device word that a later launch may have advanced.
    pub frame: usize,
    /// The launch's `submission_sequence`, the per-step value the graph writes
    /// into every completion row. A decode row is this launch's only when the
    /// header names this sequence (or zero for a package that does not publish
    /// one).
    pub sequence: i64,
    /// For a snapshot launch, the consumed-token boundary its state row holds.
    /// A growable session uses it to extend the resident entry only at an exact
    /// page boundary the package actually wrote; every other launch is `None`.
    pub boundary: Option<usize>,
}

/// Field 8 of a graph contract: `GraphOperation`.
///
/// `pub(crate)` so the serving seams that must classify a launch by contract
/// (not by its name) can name the operation: the state-transfer completion row
/// is validated per kind (`serve::state_transfer_facts`).
pub(crate) mod kind {
    pub const INIT: u64 = 1;
    pub const RESTORE: u64 = 2;
    pub const SNAPSHOT: u64 = 3;
    pub const PREFILL: u64 = 4;
    pub const DECODE: u64 = 5;
    /// `GraphOperation::RESUME` (6): sample the first token of a request
    /// whose whole prompt a restore already supplied, from the state the
    /// prompt-end snapshot saved. It stages no tokens and runs no prefill.
    pub const RESUME: u64 = 6;
    pub const VISION: u64 = 7;
    pub const AUDIO: u64 = 13;
    pub const SPECULATIVE: u64 = 8;
    /// `GraphOperation::MIXED` (9). The dense ladder does not place it, but a
    /// launch that reaches a sampling seam through another planner still owns
    /// its pending page when it names one.
    pub const MIXED: u64 = 9;
    pub const SCORED_PREFILL: u64 = 12;
    /// `GraphOperation::TERMINAL_PREFILL` (14): the prefill that completes
    /// every continuation state. See [`super::is_ladder_prefill`].
    pub const TERMINAL_PREFILL: u64 = ember_core::contract::TERMINAL_PREFILL;

    /// `PREFILL` or `TERMINAL_PREFILL`: an operation that stages a prompt
    /// chunk with the prefill input set.
    #[must_use]
    pub fn is_prefill(kind: u64) -> bool {
        ember_core::contract::is_prefill_operation(kind)
    }
}

/// The parsed payload-format-2 package, if this path is one.
///
/// Cached per canonical path: a payload-2 package is parsed once, and the
/// serve helpers ask for the contract, page size, stop ids and identity several
/// times in one boot. Authentication (which writes the synthetic image) happens
/// later through `Package::verify_serving_rank` on the shared view.
fn cache() -> &'static Mutex<std::collections::HashMap<PathBuf, Option<Arc<ember_core::Payload2>>>>
{
    static CACHE: OnceLock<
        Mutex<std::collections::HashMap<PathBuf, Option<Arc<ember_core::Payload2>>>>,
    > = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(std::collections::HashMap::new()))
}

/// The cached parsed payload-2 view, without opening a package.
pub(crate) fn cached_payload2(package: &Path) -> Option<Arc<ember_core::Payload2>> {
    let key = std::fs::canonicalize(package).unwrap_or_else(|_| package.to_path_buf());
    cache().lock().unwrap().get(&key).cloned().flatten()
}

/// Share a parsed/authenticated payload-2 view so later helpers do not parse it again.
pub(crate) fn remember_payload2(package: &Path, payload2: Arc<ember_core::Payload2>) {
    let key = std::fs::canonicalize(package).unwrap_or_else(|_| package.to_path_buf());
    cache().lock().unwrap().insert(key, Some(payload2));
}

/// The package's parsed payload-2 view, opening it once per path. Opening does
/// not authenticate or materialize; the shared view is authenticated by the
/// serving verifier before any read.
pub(crate) fn payload2(package: &Path) -> Option<Arc<ember_core::Payload2>> {
    let key = std::fs::canonicalize(package).unwrap_or_else(|_| package.to_path_buf());
    if let Some(hit) = cache().lock().unwrap().get(&key) {
        return hit.clone();
    }
    let loaded = ember_core::Package::open(package)
        .ok()
        .and_then(|pkg| pkg.payload2_shared());
    cache().lock().unwrap().insert(key, loaded.clone());
    loaded
}

/// The declarations a package carries in its manifest tail, read once.
///
/// One read of the tail (up to 8 MiB) feeds three parses: the model contract,
/// the frontend settings and the serving contract. A server takes ownership of
/// this at boot and passes it to every request; reading it per request cost
/// about 220 ms of a 270 ms short request on the reference package
/// (`docs/60-performance-evidence.md`).
#[derive(Clone)]
pub struct PackageContracts {
    /// The package this was read from, for errors and diagnostics.
    pub path: std::path::PathBuf,
    pub model: ModelContract,
    pub frontend: ember_core::FrontendSettings,
    /// `serving.max_sequence_tokens`, or 0 when the package declares none.
    pub max_sequence_tokens: u64,
    /// `serving.page_tokens`, or 0 when the package declares none. This is a
    /// second declaration of the cache page size; the boot guard compares the
    /// two and refuses a disagreement.
    pub serving_page_tokens: u64,
    /// `serving.max_active`, or 0 when the package declares none.
    pub serving_concurrency: u64,
    /// `serving.model_id`, or empty when the package declares none.
    pub serving_model_id: String,
    /// `serving.snapshots`, or 0 when the package declares none.
    pub serving_snapshots: u64,
    /// `serving.prefill_chunk_size`, or 0 when the package declares none.
    /// The reference runtime prefills in chunks of this width; the ladder uses
    /// it unless the operator passes `--prefill-chunk`.
    pub prefill_chunk_size: u64,
}

/// An audio-named graph must declare ember's `AUDIO` operation — but only a
/// package that also declares an `AudioCapacity` can ever run one.
///
/// Without the surface, `request_audio` refuses every audio request by name
/// (`the package has no audio surface`) before a ladder is built, and
/// `smallest_decode` keeps the records out of the text ladder. flarepack's
/// `--include-audio` packages are exactly this shape: five `audio64..750`
/// contracts, no `AudioCapacity` (the upstream `ModelContract` has no audio
/// field), and no audio `GraphOperation` either (upstream reserves 13), so
/// their `kind` falls through to `DECODE`. With the parser fix those records
/// reach this gate; checking their operation unconditionally would refuse text
/// and vision on a package whose audio requests are already refused by name.
/// The gate is still required once a surface exists: a declared audio graph
/// with an unknown operation must not run.
fn validate_audio_graphs(model: &ModelContract) -> Result<()> {
    if model.audio.is_none() {
        return Ok(());
    }
    for graph in &model.graphs {
        if graph.name.starts_with("audio") && graph.kind != kind::AUDIO {
            anyhow::bail!(
                "{} declares graph operation {} ({}), not AUDIO (13); refusing an unknown audio graph version",
                graph.name,
                graph.kind,
                ember_core::contract::kind_name(graph.kind)
            );
        }
    }
    Ok(())
}

/// A vision package must declare a positive per-request image bound.
///
/// `max_images` is the only aggregate bound checked before an image is read or
/// decoded (`docs/75`). A package that declares a VISION graph but omits field 2
/// parses as `max_images = 0`, which no longer means "no limit": with no count
/// bound the raw pass would read and decode one entry per JSON entry, reopening
/// the allocation amplification #76 closed. Refuse such a package at boot rather
/// than serve it with an unbounded image list. A package without a VISION graph
/// may omit the field; its images are bounded to one and refused after
/// preprocessing by the missing-graph check.
fn validate_vision_capacity(model: &ModelContract) -> Result<()> {
    if model.graphs.iter().any(|graph| graph.kind == kind::VISION) && model.vision.max_images == 0 {
        anyhow::bail!(
            "the package declares a VISION graph but VisionCapacity.max_images is 0; \
             a vision package must declare a positive per-request image bound so the \
             raw image count can be bounded before any image is read or decoded"
        );
    }
    Ok(())
}

impl PackageContracts {
    /// Read the declarations from the **signed** envelope. Format 4 reads
    /// section 1 (`Info.f10.f3`, `Info.f8`, `BaseModel`), format 6 reads
    /// `ModelIndex.f10.f3`, `.f8` and `.f10`. Nothing is parsed from the file
    /// tail, where bytes appended after `flare.metadata` would shadow the
    /// signed records.
    pub fn load_signed(package: &Path, meta: &ember_core::Metadata<'_>) -> Result<Self> {
        let model = meta
            .model_contract()
            .with_context(|| format!("{} carries no signed model contract", package.display()))?;
        validate_vision_capacity(&model)?;
        validate_audio_graphs(&model)?;
        let frontend = meta.frontend_settings().with_context(|| {
            format!("{} carries malformed frontend settings", package.display())
        })?;
        let serving = meta.serving_contract().ok();
        Ok(Self {
            path: package.to_path_buf(),
            model,
            frontend,
            max_sequence_tokens: serving.as_ref().map_or(0, |s| s.max_sequence_tokens),
            serving_page_tokens: serving.as_ref().map_or(0, |s| s.page_tokens),
            serving_concurrency: serving.as_ref().map_or(0, |s| s.max_active),
            serving_model_id: serving
                .as_ref()
                .map_or_else(String::new, |s| s.model_id.clone()),
            serving_snapshots: serving.as_ref().map_or(0, |s| s.snapshots),
            prefill_chunk_size: serving.as_ref().map_or(0, |s| s.prefill_chunk_size),
        })
    }

    /// Test-only: parse a bare contract fixture from its tail. Product paths
    /// use [`PackageContracts::load_signed`]; no unsigned tail is read at
    /// serving time.
    #[cfg(test)]
    pub(crate) fn load_tail_for_test(package: &Path) -> Result<Self> {
        let tail = read_tail(package)?;
        let model = ember_core::parse_model_contract(&tail)
            .with_context(|| format!("{} carries no model contract", package.display()))?;
        validate_vision_capacity(&model)?;
        validate_audio_graphs(&model)?;
        let frontend = ember_core::parse_frontend_settings(&tail).unwrap_or_default();
        let serving = ember_core::ServingContract::parse(&tail);
        Ok(Self {
            path: package.to_path_buf(),
            model,
            frontend,
            max_sequence_tokens: serving.as_ref().map_or(0, |s| s.max_sequence_tokens),
            serving_page_tokens: serving.as_ref().map_or(0, |s| s.page_tokens),
            serving_concurrency: serving.as_ref().map_or(0, |s| s.max_active),
            serving_model_id: serving
                .as_ref()
                .map_or_else(String::new, |s| s.model_id.clone()),
            serving_snapshots: serving.as_ref().map_or(0, |s| s.snapshots),
            prefill_chunk_size: serving.as_ref().map_or(0, |s| s.prefill_chunk_size),
        })
    }

    /// Whether the graph is declared operation `PREFILL` (4) or
    /// `TERMINAL_PREFILL` (14). The cohort GEMV patch is a prefill choice; a
    /// decode graph's GEMV rows are lanes, not prompt tokens, and is never
    /// patched by it.
    #[must_use]
    pub fn is_prefill(&self, name: &str) -> bool {
        self.model
            .graphs
            .iter()
            .any(|graph| graph.name == name && kind::is_prefill(graph.kind))
    }

    /// The widest prefill bucket the package declares, or 0 when it declares
    /// none. A chunk wider than every bucket cannot be staged, so the default
    /// is clamped to this.
    #[must_use]
    pub fn widest_prefill_bucket(&self) -> usize {
        self.model
            .graphs
            .iter()
            .filter(|graph| is_ladder_prefill(&self.model.graphs, graph))
            .filter_map(|graph| capacity_of(&graph.name))
            .max()
            .unwrap_or(0)
    }

    /// The widest prefill graph the package can actually stage, from the
    /// signed buffer geometry (`packed_token_capacity`) with the name as
    /// fallback. Unlike [`Self::widest_prefill_bucket`], a graph whose captured
    /// buffer is narrower than its name counts at its captured width.
    ///
    /// `--prefill-policy ladder` raises the boot's chunk cap to this value when
    /// the operator did not pass `--prefill-chunk`; 0 means the package declares
    /// no prefill graph.
    #[must_use]
    pub fn widest_prefill_capacity(&self, plan: &LoadPlan) -> usize {
        self.model
            .graphs
            .iter()
            .filter(|graph| is_ladder_prefill(&self.model.graphs, graph))
            .filter_map(|graph| prefill_graph_capacity(graph, plan))
            .max()
            .unwrap_or(0)
    }

    /// The chunk width to use when the operator does not pass `--prefill-chunk`.
    ///
    /// The package's own `serving.prefill_chunk_size` is what the reference
    /// runtime prefills with, so it is followed, bounded by the widest bucket
    /// the package actually declares. A package that declares neither keeps the
    /// layout default: 128 on the reference gb202 layout, whose wide rungs are
    /// expensive to instantiate, else 2048.
    #[must_use]
    pub fn default_prefill_chunk(&self, reference_layout: bool) -> usize {
        if reference_layout {
            return 128;
        }
        let declared = usize::try_from(self.prefill_chunk_size).unwrap_or(0);
        let widest = self.widest_prefill_bucket();
        if declared > 0 && widest > 0 {
            return declared.min(widest).max(1);
        }
        2048
    }

    /// Refuse a cache/serving page-size disagreement. A zero in either
    /// declaration means the producer did not state it; two nonzero values
    /// must agree because page ids are physical.
    pub fn require_agreeing_page_tokens(&self) -> Result<usize> {
        let cache = self.model.cache.page_tokens;
        let serving = self.serving_page_tokens;
        if cache == 0 {
            anyhow::bail!(
                "the signed cache contract declares 0 tokens/page; a page size must be positive"
            );
        }
        if serving != 0 && serving != cache {
            anyhow::bail!(
                "the cache contract says {cache} tokens/page but the serving contract says \
                 {serving}; page ids are physical, so neither may be chosen silently"
            );
        }
        Ok(cache as usize)
    }

    /// The package's declared page size, at least one token.
    #[must_use]
    pub fn page_tokens(&self) -> usize {
        self.model.cache.page_tokens.max(1) as usize
    }

    /// The package's own stop ids, so `finish_reason` can tell a stop from a cap.
    #[must_use]
    pub fn eos_ids(&self) -> Vec<u32> {
        self.frontend.eos_token_ids.clone()
    }
}

/// The 8 MiB tail used by the offline contract-fixture decoder tests. The
/// serving path never reads it: declarations come from the signed envelope.
#[cfg(test)]
fn read_tail(package: &Path) -> Result<Vec<u8>> {
    use std::io::{Read, Seek, SeekFrom};
    let mut f =
        std::fs::File::open(package).with_context(|| format!("opening {}", package.display()))?;
    let size = f.metadata()?.len();
    let tail = size.min(8 << 20);
    f.seek(SeekFrom::Start(size - tail))?;
    let mut buf = vec![0u8; tail as usize];
    f.read_exact(&mut buf)?;
    Ok(buf)
}

/// Build the frame for a whole request: one staging block per named graph.
///
/// `prefix_tokens` bounds what a prefill may put in its first chunk; `budget` is
/// the request's token budget. A decode launch's own token is the one the previous
/// launch samples, so it is staged as -1 here and patched at replay time by the
/// caller, which is the only value a frame cannot know in advance.
/// A request that continues a cached prefix.
#[derive(Debug, Clone, Copy)]
pub struct Resume {
    /// Tokens the cached state already holds; the prefill starts after them.
    pub prefix_len: usize,
    /// The row a `restore` graph reads the cached state from (`PrefixStateRow`).
    pub prefix_slot: i64,
    /// The row this request's closing snapshot writes to (`SnapshotStateRow`).
    /// It has to advance on every request: two state commands that share a
    /// destination are rejected by the transfer.
    pub snapshot_slot: i64,
    /// The request row's generation. A server advances it per request: the
    /// maintenance kernel publishes a completion record only when the command's epoch
    /// matches the row's, so a second request reusing generation 1 is never admitted -
    /// its launches report `valid=0` and no token is ever sampled.
    pub generation: i64,
    /// First KV page owned by the cached prefix this request restores. A cache
    /// entry keeps the page range its prefix was written to; restoring into page
    /// zero would read unrelated KV and overwrite a different owner's window.
    pub page_base: i64,
}

/// Where a request lives in the two pools the package declares: the state rows and
/// the cache's pages.
///
/// A single request can take the first row and the first pages, which is what every
/// earlier version did. Two requests cannot: they would share the same pages (one
/// request's KV overwriting the other's) and the same state row. A scheduler hands
/// each admitted request its own window instead.
#[derive(Clone, Debug)]
pub struct Placement<'a> {
    /// The request slot this request occupies. The runtime keys its per-slot state by
    /// it - pending token, completion record, page-table row - so a second request
    /// prefilled at slot 0 is not a second request to the scheduler: its decode row
    /// samples nothing.
    pub slot: i64,
    /// The state row this request's own state lives in (`LiveStateRows`).
    pub state_slot: i64,
    /// The execution block this launch stages in `request_state_rows`: one for
    /// the dense and ABI-4 fifteen-input paths, the catalogue-wide maximum for
    /// an ABI-6 speculative catalogue. Flare applies the block to **every**
    /// `LiveStateRows` binding (`helios/src/model/packing.rs`), including the
    /// prefill that establishes a lane; a one-column prefill block leaves the
    /// speculative rows its own launch reads unwritten.
    pub execution_rows: u64,
    /// First page id this request owns when [`Self::pages`] is empty. Its pages run
    /// `page_base..page_base + n`.
    pub page_base: i64,
    /// The physical page ids a [`ember_core::PageLease`] granted this request, in
    /// token order. Empty means derive the legacy contiguous window from
    /// `page_base`. A non-empty list must hold at least the pages the prompt needs
    /// (decode appends a growth page at each page boundary); [`validated_page_window`]
    /// refuses a lease shorter than the prompt or one naming an id outside the mapped
    /// planes, rather than staging a table the request cannot use.
    pub pages: &'a [i32],
    /// Pages every KV plane of this boot backs, when the boot mapped its own planes.
    /// `page_window` refuses a request that would name a page past it (`docs/43`).
    pub backed_pages: Option<u64>,
    /// The vision feature slot this request leased. One request owns one slot for
    /// all of its images; a request with no image stages `-1`. `feature_slots`
    /// counts concurrent requests, so image k never takes slot k.
    pub feature_slot: i64,
    /// The audio feature slot this request's tower publishes into. Audio has its
    /// own arena and its own `feature_slots` declaration, so this is not the
    /// request slot and not the vision slot; a request with no audio stages
    /// `-1`. A mixed request therefore has two independent owners.
    pub audio_feature_slot: i64,
    /// The `admission_eos_count` this request's admission launch stages.
    /// `None` stages every declared stop id (the default policy). `Some(0)` is
    /// the official `ignore_eos` spelling: a stop id is committed as an
    /// ordinary token instead of clipping the round at it. An MTP lane whose
    /// request suppresses a terminal must pass `Some(0)` here, because the
    /// admission launch writes the request state every later round reads.
    pub eos_count: Option<usize>,
}

impl Default for Placement<'_> {
    fn default() -> Self {
        Self {
            slot: 0,
            state_slot: 1,
            execution_rows: 1,
            page_base: 0,
            pages: &[],
            backed_pages: None,
            feature_slot: 0,
            audio_feature_slot: 0,
            eos_count: None,
        }
    }
}

#[rustfmt::skip]
#[cfg(test)]
mod page_window_tests;

#[rustfmt::skip]
#[cfg(test)]
mod shared_sampling_tests;

#[rustfmt::skip]
#[cfg(test)]
mod audio_surface_tests;

#[rustfmt::skip]
#[cfg(test)]
mod grammar_indexing_tests;

#[rustfmt::skip]
#[cfg(test)]
mod split_ladder_tests;

#[rustfmt::skip]
#[cfg(test)]
mod vision_capacity_tests;

#[rustfmt::skip]
#[cfg(test)]
mod vision_bucket_tests;

#[rustfmt::skip]
#[cfg(test)]
mod multi_image_admission_tests;

#[rustfmt::skip]
#[cfg(test)]
mod payload2_contract_tests;

#[rustfmt::skip]
#[cfg(test)]
mod speculative_batch_tests;

#[cfg(test)]
mod upcast_rung_tests;

/// A CPU stand-in for the sampler path of a package whose decode graph names
/// `request_pending_token` as its next-token input (the DSV41 shape).
///
/// It stages the **real** ladder and applies each launch's writes to one int64
/// page, then models the one rule the device implements: a prefill sees the
/// staged sentinel and publishes its first token; a decode reads the page (the
/// previous sample) and publishes the next scripted token. With the sentinel
/// staged over the decode input, the decode reads `-1`, so the simulation stops
/// with the same empty publication every real rank produced.
#[cfg(test)]
pub(crate) mod pending_page_cpu {
    use super::{ladder_with_audio, PackageContracts, Placement};
    use ember_core::contract::{GraphContract, ModelContract};
    use ember_core::plan::{BufferBinding, LoadPlan};
    use ember_core::stage::Sampling;

    /// Tokens are published in this order: 66 ('a') onward. A test chooses a
    /// stop id from the same prefix to exercise `stop` instead of `length`.
    pub(crate) const FIRST_TOKEN: u32 = 66;

    #[derive(Debug, Clone, PartialEq, Eq)]
    pub(crate) struct CpuCompletion {
        pub tokens: Vec<u32>,
        pub stopped: bool,
    }

    fn graph(name: &str, kind: u64, pending: Option<&str>) -> GraphContract {
        GraphContract {
            name: name.to_string(),
            kind,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            pending_token: pending.map(str::to_string),
            inputs: Vec::new(),
        }
    }

    fn contract() -> PackageContracts {
        PackageContracts {
            path: std::path::PathBuf::from("/test/pending-page"),
            model: ModelContract {
                version: 1,
                vocabulary: 0,
                vision: Default::default(),
                cache: ember_core::contract::CacheContract {
                    page_tokens: 16,
                    ..Default::default()
                },
                frontend: Default::default(),
                audio: None,
                graphs: vec![
                    graph("init1", 1, None),
                    graph("prefill64", 4, None),
                    graph("decode1", 5, Some("request_pending_token")),
                ],
            },
            frontend: Default::default(),
            max_sequence_tokens: 4_096,
            serving_page_tokens: 16,
            serving_concurrency: 1,
            serving_model_id: "m".to_string(),
            serving_snapshots: 0,
            prefill_chunk_size: 0,
        }
    }

    fn plan(slots: u64) -> LoadPlan {
        LoadPlan {
            reservations: Vec::new(),
            allocations: Vec::new(),
            model_bytes: 0,
            stored_bytes: 0,
            modules: 0,
            kernels: 0,
            graphs: 0,
            concurrency: 1,
            state_pool_bytes: 0,
            scheduler_buffers: 0,
            buffers: vec![BufferBinding {
                name: "request_pending_token".to_string(),
                capacity: slots * 8,
                dtype: "int64".to_string(),
                shape: vec![slots],
                device: None,
                offset: None,
                arena_selector: None,
            }],
            violations: Vec::new(),
            notes: Vec::new(),
        }
    }

    /// Stage and sample one request. `ranks` copies start from the same staged
    /// frame with their own page; every copy must publish the same tokens.
    pub(crate) fn completions(budget: u32, eos: &[u32], ranks: usize) -> Vec<CpuCompletion> {
        let pkg = contract();
        let plan = plan(1);
        let names = super::default_ladder(&pkg, 3, budget).expect("the ladder plans");
        let refs: Vec<&str> = names.iter().map(String::as_str).collect();
        let ids = [1u32, 2, 3];
        let windows = vec![None; names.len()];
        let (frame, reports) = ladder_with_audio(
            &pkg,
            &plan,
            &refs,
            &ids,
            None,
            budget,
            &Sampling::default(),
            &[],
            None,
            &windows,
            Placement::default(),
        )
        .expect("the ladder stages");

        (0..ranks)
            .map(|_| {
                // The page starts as the previous request left it; the prefill's
                // sentinel is what makes this request's first read observable.
                let mut page = -1i64;
                let mut published = Vec::new();
                let mut next = FIRST_TOKEN;
                let mut stopped = false;
                'launches: for (launch, report) in reports.iter().enumerate() {
                    for write in frame.block(launch) {
                        if write.buffer == "request_pending_token" && write.offset == 0 {
                            let data = write.data.as_deref().expect("a staged sentinel value");
                            page = i64::from_le_bytes(data.try_into().expect("one int64"));
                        }
                    }
                    if !report.sample {
                        continue;
                    }
                    if report.graph.starts_with("decode") {
                        assert!(
                            report.pending_input,
                            "{} must be planned as a pending-page consumer",
                            report.graph
                        );
                        assert!(
                            page >= 0,
                            "{} read the fail-closed sentinel as its input",
                            report.graph
                        );
                        next = u32::try_from(page + 1).expect("a token id");
                    } else {
                        assert_eq!(
                            page, -1,
                            "{} did not start from the staged sentinel",
                            report.graph
                        );
                    }
                    page = i64::from(next);
                    if eos.contains(&next) {
                        stopped = true;
                        break 'launches;
                    }
                    published.push(next);
                    next += 1;
                }
                CpuCompletion {
                    tokens: published,
                    stopped,
                }
            })
            .collect()
    }
}

#[rustfmt::skip]
#[cfg(test)]
mod sampler_sentinel_tests;

#[rustfmt::skip]
#[cfg(test)]
mod prefill_chunk_tests;

#[cfg(test)]
mod terminal_prefill_tests;

#[rustfmt::skip]
#[cfg(test)]
mod prefill_shape_tests;

#[cfg(test)]
mod exact_resume_tests;
