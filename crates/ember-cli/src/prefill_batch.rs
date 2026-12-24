//! Cohort prefill: one launch for a batch of prompts, and the phase-3 DSV41
//! FP8 GEMV it patches in.
//!
//! The DSV41 package ships `batch_capacity: 1` for every one of its twenty
//! prefill graphs (`docs/157` §1, `docs/155` §3). A `batch_capacity: 1` graph
//! stages one request's prompt rows; handing it two requests' rows writes
//! lane 1 over lane 0 and every later lane decodes from lane 0's state. This
//! module therefore has two halves:
//!
//! * a **gate** that reads the signed execution widths and refuses a cohort
//!   unless the package declares a prefill graph wide enough for the lanes and
//!   the packed tokens. There is no silent fallback: a package with only
//!   `batch_capacity: 1` prefill graphs stays on the serial `prepare_live`
//!   ladder it has today;
//! * the **all-or-nothing node plan** for replacing the package's
//!   `dsv41_fp8_gemv_kernel` nodes with the phase-3
//!   `dsv41_fp8_gemv_batched_kernel`, which computes `lanes × m` rows against
//!   one weight plane. It is a PTX module the package does not carry, loaded
//!   by the driver exactly like `decode_attn`'s M22 module: if the image fails
//!   to load, a node's catalog width is not the frozen eight-argument ABI, or
//!   one node is malformed, no node is patched.
//!
//! The phase-3 kernel is bit-identical to its own batch-1 kernel per row
//! (`docs/157` is Ember's; flarepack's phase-3 note is the kernel receipt). It
//! is **not** bit-identical to the publisher's tilelang `fp8_gemm` block
//! order, so a patched graph must be compared against the patched serial
//! graph, not against an unpatched one. `--prefill-batch force` is the
//! development arm for that comparison; `auto` only takes a graph the package
//! itself declares wide enough.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::hash::{BuildHasher, Hasher, RandomState};

use crate::decode_attn::NodeView;

/// Reserved module name in the session's module table.
pub(crate) const MODULE: &str = "ember-prefill-batch";
/// The exported entry point.
pub(crate) const KERNEL: &str = "dsv41_fp8_gemv_batched_kernel";

/// PTX image for `dsv41_fp8_gemv_batched_kernel`, regenerated from
/// `flarepack/kernels/dsv41_fp8_gemv_phase3.cu` by
/// `tools/dsv41-phase4/prefill-batch-ptx.sh` (nvcc 13.4, `-arch=sm_120`).
const PTX: &str = include_str!("prefill_batch.ptx");

/// The kernel image as a NUL-terminated C string for `cuModuleLoadData`.
pub(crate) fn image() -> Vec<u8> {
    let mut bytes = PTX.as_bytes().to_vec();
    bytes.push(0);
    bytes
}

/// Operator choice for the cohort prefill.
#[derive(clap::ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PrefillBatch {
    /// Use a declared wide prefill graph when the package has one; otherwise
    /// keep the serial ladder and say why once.
    Auto,
    /// Never build or stage a cohort launch.
    Off,
    /// Development arm: require a declared wide graph and refuse to boot the
    /// cohort path otherwise. It does not invent a width the package did not
    /// sign.
    Require,
}

/// One signed prefill graph wide enough to be a cohort candidate.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct BatchGraph {
    pub name: String,
    /// The graph's declared `batch_capacity` (prompt rows per launch).
    pub batch: u64,
    /// The graph's packed token capacity: `packed_token_capacity` when the
    /// package states one, else `token_capacity`.
    pub tokens: u64,
    /// Per-request query length ceiling for this wide prefill graph, capped by
    /// the row's signed `token_capacity` when `packed_token_capacity > 0` (the
    /// compact `packed-terminal-prefill-b{B}-w{W}-p{P}` convention declares
    /// per-request `W` in `token_capacity` and total packed rows `P` in
    /// `packed_token_capacity`) and otherwise matching legacy
    /// `packed_prefill_max_query_tokens` (`2048` for `tokens >= 16384` and
    /// suffix-packing shapes with `batch <= 8`, `tokens >= 2048`, and
    /// `batch * 128 < tokens`; `1024` otherwise).
    pub max_query_tokens: u64,
    /// Matching encoder-only `prefill` twin when `name` is a `terminal_`
    /// packed prefill graph and the catalog exports the twin at the same
    /// `(batch, tokens)` shape.
    pub encoder_twin: Option<String>,
    /// Signed `speculation_enabled` flag from the execution catalog, used to
    /// keep MTP (`Some(true)` / plain) and dense (`Some(false)` / `-no-mtp`)
    /// cohorts on their own prefill graphs.
    pub speculation_enabled: Option<bool>,
}

impl BatchGraph {
    /// Per-request query-length cap for a multi-request packed prefill shape,
    /// matching `packed_prefill_max_query_tokens` in the DSV41 preparation
    /// recipe (`2048` for `tokens >= 16384` and suffix-packing shapes with
    /// `batch <= 8`, `tokens >= 2048`, and `batch * 128 < tokens`; `1024`
    /// otherwise).
    pub(crate) fn default_max_query_tokens(batch: u64, tokens: u64) -> u64 {
        if batch < 2 || tokens < 1 {
            return tokens.max(1);
        }
        if tokens >= 16_384 || (batch <= 8 && tokens >= 2_048 && batch.saturating_mul(128) < tokens)
        {
            tokens.min(2_048)
        } else {
            tokens.min(1_024)
        }
    }

    /// Build the candidate list from the signed execution rows.
    ///
    /// A `mixed` graph mixes prompt and decode rows and is not this path's
    /// contract. When the catalog declares `terminal_prefill` graphs, ordinary
    /// `prefill` rows with a `terminal_` twin are encoder-only
    /// (`contract_stage::is_ladder_prefill`), so only complete
    /// `terminal_prefill` graphs with `batch_capacity > 1` are candidates; a
    /// `batch_capacity: 1` terminal export (like `export6`) therefore still
    /// returns an empty list. Catalogs without `terminal_prefill` accept
    /// `prefill` graphs with `batch_capacity > 1`.
    pub(crate) fn from_execution(graphs: &[ember_core::manifest::ExecutionGraphRow]) -> Vec<Self> {
        Self::from_execution_scoped(graphs, false)
    }

    /// Build the narrow (`narrow-*` TP-Attention + EP-MoE) multi-request packed
    /// prefill candidate list from the signed execution rows, keeping it
    /// strictly disjoint from the wide DP-EP packed prefill list.
    pub(crate) fn from_execution_narrow(
        graphs: &[ember_core::manifest::ExecutionGraphRow],
    ) -> Vec<Self> {
        Self::from_execution_scoped(graphs, true)
    }

    /// Construct a [`BatchGraph`] descriptor from a validated wide single-strip
    /// `coexec_packed_terminal_prefill-b{B}-w{W}-p{P}[-no-mtp]` graph name
    /// (`recipes#92`), mirroring [`Self::from_execution`]'s per-request query cap.
    #[must_use]
    pub(crate) fn coexec_packed_terminal_from_name(
        name: &str,
        speculation_enabled: Option<bool>,
    ) -> Option<Self> {
        let (batch, width, tokens) =
            ember_core::payload2::parse_coexec_packed_terminal_prefill(name)?;
        let max_query_tokens = Self::default_max_query_tokens(batch, tokens).min(width);
        Some(Self {
            name: name.to_owned(),
            batch,
            tokens,
            max_query_tokens,
            encoder_twin: None,
            speculation_enabled,
        })
    }

    fn from_execution_scoped(
        graphs: &[ember_core::manifest::ExecutionGraphRow],
        narrow_only: bool,
    ) -> Vec<Self> {
        let in_scope = |row: &ember_core::manifest::ExecutionGraphRow| {
            // Match `payload2::facts::validate_execution_shape`,
            // `serve::run::engram_ready_graphs`, and `mtp_serve::spec`: graphs
            // outside every served name family are logged as present/not used
            // and skip preflight and Engram mailbox registration, and
            // `is_narrow_graph_name` returns `false` for `narrow-<unserved>`.
            // Never admit them into the wide or narrow packed prefill lists.
            if narrow_only {
                ember_core::is_narrow_graph_name(&row.name)
            } else {
                ember_core::is_served_graph_name(&row.name)
                    && !ember_core::is_narrow_graph_name(&row.name)
                    // Co-execution terminals never split or preempt the ordinary packed ladder.
                    && !crate::prefill_policy::is_coexec_terminal_prefill(&row.name)
                    && !crate::prefill_policy::is_coexec_packed_terminal_prefill(&row.name)
            }
        };
        let has_terminal = graphs
            .iter()
            .any(|row| in_scope(row) && row.kind == "terminal_prefill");
        let target_kind = if has_terminal {
            "terminal_prefill"
        } else {
            "prefill"
        };
        let mut candidates: Vec<Self> = graphs
            .iter()
            .filter(|row| in_scope(row) && row.kind == target_kind && row.batch_capacity > 1)
            .map(|row| {
                let tokens = if row.packed_token_capacity > 0 {
                    row.packed_token_capacity
                } else {
                    row.token_capacity
                };
                let default_max_query = Self::default_max_query_tokens(row.batch_capacity, tokens);
                let max_query_tokens = if row.packed_token_capacity > 0 && row.token_capacity > 0 {
                    default_max_query.min(row.token_capacity)
                } else {
                    default_max_query
                };
                let mut candidate = Self {
                    name: row.name.clone(),
                    batch: row.batch_capacity,
                    tokens,
                    max_query_tokens,
                    encoder_twin: None,
                    speculation_enabled: row.speculation_enabled,
                };
                candidate.encoder_twin = candidate.encoder_twin_in(graphs).map(str::to_string);
                candidate
            })
            .collect();
        candidates.sort_by(|a, b| {
            a.tokens
                .cmp(&b.tokens)
                .then_with(|| a.batch.cmp(&b.batch))
                .then_with(|| a.name.cmp(&b.name))
        });
        candidates
    }

    /// Return the matching encoder-only `prefill` twin for a `terminal_` or
    /// compact `packed-terminal-prefill-b{B}-w{W}-p{P}` packed prefill
    /// candidate when the signed execution table exports one with the same
    /// `batch_capacity`, packed token width, and per-request query ceiling.
    pub(crate) fn encoder_twin_in<'a>(
        &self,
        graphs: &'a [ember_core::manifest::ExecutionGraphRow],
    ) -> Option<&'a str> {
        let narrow = ember_core::is_narrow_graph_name(&self.name);
        let logical = ember_core::strip_narrow_graph_prefix(&self.name).unwrap_or(&self.name);
        let (expected_compact, base) = if let Some(rest) = logical.strip_prefix("terminal_") {
            (false, std::borrow::Cow::Borrowed(rest))
        } else if let Some(rest) = logical.strip_prefix("packed-terminal-prefill-") {
            (
                true,
                std::borrow::Cow::Owned(format!("packed-prefill-{rest}")),
            )
        } else {
            return None;
        };
        let expected_query_cap = if expected_compact {
            graphs
                .iter()
                .find(|r| r.name == self.name)
                .map_or(self.max_query_tokens, |r| r.token_capacity)
        } else {
            self.max_query_tokens
        };
        graphs.iter().find_map(|row| {
            if !ember_core::is_served_graph_name(&row.name)
                || ember_core::is_narrow_graph_name(&row.name) != narrow
            {
                return None;
            }
            let row_logical = ember_core::strip_narrow_graph_prefix(&row.name).unwrap_or(&row.name);
            let tokens = if row.packed_token_capacity > 0 {
                row.packed_token_capacity
            } else {
                row.token_capacity
            };
            let query_cap_ok = if expected_compact {
                row.packed_token_capacity > 0 && row.token_capacity == expected_query_cap
            } else {
                true
            };
            (row.kind == "prefill"
                && row_logical == base.as_ref()
                && row.batch_capacity == self.batch
                && tokens == self.tokens
                && query_cap_ok
                && row.speculation_enabled == self.speculation_enabled)
                .then_some(row.name.as_str())
        })
    }

    /// Resolve the graph name this candidate runs for a sampling (`sample =
    /// true`) or encoder-only (`sample = false`) cohort launch.
    #[inline]
    pub(crate) fn launch_name(&self, sample: bool) -> Option<&str> {
        if sample {
            return Some(self.name.as_str());
        }
        let logical = ember_core::strip_narrow_graph_prefix(&self.name)
            .or_else(|| self.name.strip_prefix(ember_core::NARROW_GRAPH_PREFIX))
            .unwrap_or(&self.name);
        if logical.starts_with("terminal_")
            || logical.starts_with("packed-terminal-prefill")
            || crate::prefill_policy::is_coexec_packed_terminal_prefill(logical)
        {
            return self.encoder_twin.as_deref();
        }
        Some(self.name.as_str())
    }
}

/// Why a cohort is not being used. The serving path logs this once per boot;
/// it is not a request error, because the serial ladder is a correct answer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Refusal {
    /// The package declares no prefill graph with `batch_capacity > 1`.
    NoWidePrefill,
    /// Every wide graph is narrower than this cohort or its packed tokens.
    TooNarrow { lanes: usize, tokens: usize },
    /// This wave contains a lane the cohort stager cannot pack.
    Ineligible(&'static str),
    /// The lanes disagree on a value the graph stages once for the launch.
    SettingsDiffer,
}

impl Refusal {
    /// The operator-facing reason. Short, and it names the missing fact.
    pub(crate) fn reason(&self) -> String {
        match self {
            Self::NoWidePrefill => "the package declares no prefill graph with \
                 batch_capacity > 1 (DSV41 ships batch_capacity: 1 for all twenty); \
                 keeping the serial per-lane ladder"
                .to_string(),
            Self::TooNarrow { lanes, tokens } => format!(
                "no declared wide prefill graph holds {lanes} lanes × {tokens} packed tokens; \
                 keeping the serial per-lane ladder"
            ),
            Self::Ineligible(why) => {
                format!("cohort prefill does not take this wave: {why}")
            }
            Self::SettingsDiffer => "the lanes disagree on sampling or budget, which a \
                 prefill graph stages once for the launch; keeping the serial ladder"
                .to_string(),
        }
    }
}

/// Pick the smallest declared graph that holds the cohort and its packed rows.
///
/// The batch capacity is a hard bound: a graph whose `batch_capacity` is 1
/// cannot take two lanes even when its token capacity is large. The token
/// bound is the graph's packed capacity, not its name (`docs/156`: that
/// narrow-capture package's `prefill256` holds 133 rows).
pub(crate) fn select(
    graphs: &[BatchGraph],
    lanes: usize,
    tokens: usize,
) -> Result<BatchGraph, Refusal> {
    if graphs.is_empty() {
        return Err(Refusal::NoWidePrefill);
    }
    graphs
        .iter()
        .filter(|g| g.batch >= lanes as u64 && g.tokens >= tokens as u64)
        .min_by_key(|g| (g.tokens, g.batch))
        .cloned()
        .ok_or(Refusal::TooNarrow { lanes, tokens })
}

/// A cohort launch this wave could make: one graph, one packed chunk per lane.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Plan {
    pub graph: BatchGraph,
    /// Tokens each lane may contribute to this launch's packed run.
    pub chunk: usize,
    /// `min(remaining, chunk)` summed over the lanes: what the launch stages.
    pub tokens: usize,
}

impl Plan {
    /// The chunk a cohort can take from each lane: the graph's packed capacity
    /// split across the lanes, bounded by the operator's prefill chunk.
    pub(crate) fn chunk(graph: &BatchGraph, lanes: usize, prefill_chunk: usize) -> usize {
        let per_lane = graph.tokens / lanes.max(1) as u64;
        let per_lane = usize::try_from(per_lane).unwrap_or(usize::MAX).max(1);
        per_lane.min(prefill_chunk.max(1))
    }
}

/// One prefill turn handed to [`plan_cohort_wave`].
///
/// Every field is derived purely from world-agreed `StepWork::prefill` turns
/// and replicated lane/package state so every rank builds the identical wave
/// plan in lockstep.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CohortTurnItem {
    pub slot: i64,
    pub tokens: usize,
    pub sample: bool,
    pub is_mtp: bool,
    pub eligible: bool,
    /// Shared-sampling compatibility group (relevant only when `sample == true`
    /// and the selected graph binds shared sampling inputs).
    pub settings_group: u64,
}

/// One execution step emitted by [`plan_cohort_wave`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum CohortStep {
    /// Execute a single turn through the existing serial `prefill_step`.
    Serial(usize),
    /// Pack two or more distinct-slot turns into one multi-request launch.
    Packed {
        graph: String,
        batch_capacity: u64,
        token_capacity: u64,
        sample: bool,
        is_mtp: bool,
        /// Indices into the input `items` slice, strictly distinct physical
        /// slots, preserving their relative `StepWork::prefill` order.
        turn_indices: Vec<usize>,
    },
}

#[derive(Clone, Copy)]
struct IndexedCohortGraph {
    tokens: u64,
    batch: u64,
    max_query_tokens: u64,
    graph_idx: u32,
}

impl IndexedCohortGraph {
    const EMPTY: Self = Self {
        tokens: 0,
        batch: 0,
        max_query_tokens: 0,
        graph_idx: 0,
    };
}

/// Per-process randomly seeded SplitMix64 hasher for `i64` physical slot maps
/// and sets (fast O(1) hashing on integer slots with zero HashDoS exposure).
#[derive(Clone, Copy)]
struct SeededSlotBuildHasher {
    seed: u64,
}

impl SeededSlotBuildHasher {
    fn new() -> Self {
        let mut h = RandomState::new().build_hasher();
        h.write_u64(0x9e37_79b9_7f4a_7c15);
        Self { seed: h.finish() }
    }
}

struct SeededSlotHasher {
    state: u64,
}

impl Hasher for SeededSlotHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.state = self.state.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ u64::from(b);
        }
    }

    #[inline]
    fn write_i64(&mut self, i: i64) {
        self.write_u64(i as u64);
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        let mut z = i
            .wrapping_add(self.state)
            .wrapping_add(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        self.state = z ^ (z >> 31);
    }

    #[inline]
    fn finish(&self) -> u64 {
        self.state
    }
}

impl BuildHasher for SeededSlotBuildHasher {
    type Hasher = SeededSlotHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        SeededSlotHasher { state: self.seed }
    }
}

const INLINE_COHORT_GRAPHS: usize = 48;
const INLINE_WIDTH_TIERS: usize = 8;

#[inline]
pub(crate) fn batch_graph_has_dense_split(graphs: &[BatchGraph]) -> bool {
    graphs
        .iter()
        .any(|g| g.speculation_enabled == Some(false) || g.name.ends_with("-no-mtp"))
}

/// Fast deterministic catalog identity hash (FNV-1a 64-bit) used to verify
/// that a prebuilt [`PackedWidthTiers`] matches the `graphs` slice passed to
/// `plan_cohort_wave_with_tiers`.
#[inline]
fn catalog_fingerprint(graphs: &[BatchGraph]) -> u64 {
    const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0100_0000_01b3;
    let mut h = FNV_OFFSET ^ (graphs.len() as u64);
    for g in graphs {
        h = h.wrapping_mul(FNV_PRIME) ^ g.batch;
        h = h.wrapping_mul(FNV_PRIME) ^ g.tokens;
        h = h.wrapping_mul(FNV_PRIME) ^ g.max_query_tokens;
        let mode_bits = match g.speculation_enabled {
            None => 0u64,
            Some(false) => 1u64,
            Some(true) => 2u64,
        } | (u64::from(g.encoder_twin.is_some()) << 2);
        h = h.wrapping_mul(FNV_PRIME) ^ mode_bits;
        h = h.wrapping_mul(FNV_PRIME) ^ (g.name.len() as u64);
        for &b in g.name.as_bytes() {
            h = h.wrapping_mul(FNV_PRIME) ^ u64::from(b);
        }
        if let Some(twin) = g.encoder_twin.as_deref() {
            h = h.wrapping_mul(FNV_PRIME) ^ (twin.len() as u64);
            for &b in twin.as_bytes() {
                h = h.wrapping_mul(FNV_PRIME) ^ u64::from(b);
            }
        }
    }
    h
}

#[inline]
fn batch_graph_mode_flags(g: &BatchGraph, has_dense_split: bool) -> [bool; 2] {
    let is_no_mtp = g.speculation_enabled == Some(false) || g.name.ends_with("-no-mtp");
    let match_dense = if has_dense_split {
        is_no_mtp
    } else {
        g.speculation_enabled != Some(true)
    };
    [match_dense, !is_no_mtp]
}

#[inline]
fn graph_has_explicit_sub_window_cap(g: &BatchGraph) -> bool {
    g.batch >= 2 && g.max_query_tokens < BatchGraph::default_max_query_tokens(g.batch, g.tokens)
}

/// Precomputed per-`(sample, is_mtp)` packed width-tier table shared by both
/// `plan_cohort_wave` and `dp_ep_packed_prefill_report`.
///
/// Each bucket stores deduplicated `(max_query_tokens, max_packed_tokens)`
/// pairs for `batch >= 2` graphs sorted strictly ascending by
/// `max_query_tokens`, enabling `O(T)` (`T <= 4..8`) per-lane tier lookup
/// instead of rescanning the full `BatchGraph` list.
///
/// Multi-width cohorting activates for a bucket only when it declares at least
/// two distinct `max_query_tokens` tiers AND at least one graph carries an
/// explicit sub-window width cap (`max_query_tokens < default_max_query_tokens`,
/// e.g. `recipes#159` `b{16,8,4,2}-w{128,256,512,1024}-p2048`). Single-width
/// Export 1f (`w=128`) and legacy shape-derived catalogs (`c64_packed_graphs`,
/// where every graph uses `default_max_query_tokens`) stay on the legacy FIFO
/// fast path with zero blast radius.
pub(crate) struct PackedWidthTiers {
    inline: [[(u64, u64); INLINE_WIDTH_TIERS]; 4],
    inline_len: [u8; 4],
    overflow: [Vec<(u64, u64)>; 4],
    explicit_multi_width: [bool; 4],
    graphs_inline: [IndexedCohortGraph; INLINE_COHORT_GRAPHS],
    graphs_overflow: Vec<IndexedCohortGraph>,
    graphs_use_overflow: bool,
    graph_ranges: [(usize, usize); 4],
    graph_bounds: [(u64, u64, u64); 4],
    catalog_fingerprint: u64,
}

impl PackedWidthTiers {
    #[inline]
    pub(crate) fn bucket_idx(sample: bool, is_mtp: bool) -> usize {
        (usize::from(sample) << 1) | usize::from(is_mtp)
    }

    fn build_graph_buckets(
        graphs: &[BatchGraph],
        has_dense_split: bool,
    ) -> (
        [IndexedCohortGraph; INLINE_COHORT_GRAPHS],
        Vec<IndexedCohortGraph>,
        bool,
        [(usize, usize); 4],
        [(u64, u64, u64); 4],
    ) {
        let mut counts = [0usize; 4];
        for g in graphs {
            let [match_dense, match_mtp] = batch_graph_mode_flags(g, has_dense_split);
            if g.launch_name(false).is_some() {
                counts[0] += usize::from(match_dense);
                counts[1] += usize::from(match_mtp);
            }
            if g.launch_name(true).is_some() {
                counts[2] += usize::from(match_dense);
                counts[3] += usize::from(match_mtp);
            }
        }

        let total = counts[0] + counts[1] + counts[2] + counts[3];
        let mut ranges = [(0usize, 0usize); 4];
        let mut cursor = [0usize; 4];
        let mut off = 0usize;
        for ((range, cur), count) in ranges.iter_mut().zip(cursor.iter_mut()).zip(counts) {
            *range = (off, off + count);
            *cur = off;
            off += count;
        }

        let use_overflow = total > INLINE_COHORT_GRAPHS;
        let mut inline = [IndexedCohortGraph::EMPTY; INLINE_COHORT_GRAPHS];
        let mut overflow = if use_overflow {
            vec![IndexedCohortGraph::EMPTY; total]
        } else {
            Vec::new()
        };
        let slice: &mut [IndexedCohortGraph] = if use_overflow {
            &mut overflow
        } else {
            &mut inline[..total]
        };

        let mut bounds = [(0u64, 0u64, 0u64); 4];
        for (graph_idx, g) in graphs.iter().enumerate() {
            let Ok(graph_idx_u32) = u32::try_from(graph_idx) else {
                continue;
            };
            let mode_matches = batch_graph_mode_flags(g, has_dense_split);
            for (sample_idx, sample) in [false, true].into_iter().enumerate() {
                if g.launch_name(sample).is_none() {
                    continue;
                }
                let entry = IndexedCohortGraph {
                    tokens: g.tokens,
                    batch: g.batch,
                    max_query_tokens: g.max_query_tokens,
                    graph_idx: graph_idx_u32,
                };
                for (mtp_idx, matched) in mode_matches.into_iter().enumerate() {
                    if !matched {
                        continue;
                    }
                    let b = (sample_idx << 1) | mtp_idx;
                    slice[cursor[b]] = entry;
                    cursor[b] += 1;
                    bounds[b].0 = bounds[b].0.max(entry.batch);
                    bounds[b].1 = bounds[b].1.max(entry.tokens);
                    bounds[b].2 = bounds[b].2.max(entry.max_query_tokens);
                }
            }
        }

        for (b, &(start, end)) in ranges.iter().enumerate() {
            let sample = (b >> 1) != 0;
            slice[start..end].sort_unstable_by(|a, b| {
                a.tokens
                    .cmp(&b.tokens)
                    .then_with(|| a.batch.cmp(&b.batch))
                    .then_with(|| {
                        graphs[a.graph_idx as usize]
                            .launch_name(sample)
                            .unwrap_or("")
                            .cmp(
                                graphs[b.graph_idx as usize]
                                    .launch_name(sample)
                                    .unwrap_or(""),
                            )
                    })
            });
        }

        (inline, overflow, use_overflow, ranges, bounds)
    }

    pub(crate) fn build(graphs: &[BatchGraph]) -> Self {
        let fingerprint = catalog_fingerprint(graphs);
        let has_dense_split = batch_graph_has_dense_split(graphs);
        let (graphs_inline, graphs_overflow, graphs_use_overflow, graph_ranges, graph_bounds) =
            Self::build_graph_buckets(graphs, has_dense_split);
        let mut inline = [[(0u64, 0u64); INLINE_WIDTH_TIERS]; 4];
        let mut inline_len = [0u8; 4];
        let mut overflow: [Vec<(u64, u64)>; 4] = std::array::from_fn(|_| Vec::new());
        let mut has_explicit_sub_window = [false; 4];

        for g in graphs {
            if g.batch < 2 {
                continue;
            }
            let mode_flags = batch_graph_mode_flags(g, has_dense_split);
            let explicit_cap = graph_has_explicit_sub_window_cap(g);
            for (sample_idx, sample) in [false, true].into_iter().enumerate() {
                if g.launch_name(sample).is_none() {
                    continue;
                }
                for (mtp_idx, matched) in mode_flags.into_iter().enumerate() {
                    if !matched {
                        continue;
                    }
                    let b = (sample_idx << 1) | mtp_idx;
                    has_explicit_sub_window[b] |= explicit_cap;
                    Self::insert_tier(
                        &mut inline[b],
                        &mut inline_len[b],
                        &mut overflow[b],
                        g.max_query_tokens,
                        g.tokens,
                    );
                }
            }
        }

        let mut explicit_multi_width = [false; 4];
        for b in 0..4 {
            let tier_count = if !overflow[b].is_empty() {
                overflow[b].len()
            } else {
                inline_len[b] as usize
            };
            explicit_multi_width[b] = has_explicit_sub_window[b] && tier_count >= 2;
        }

        Self {
            inline,
            inline_len,
            overflow,
            explicit_multi_width,
            graphs_inline,
            graphs_overflow,
            graphs_use_overflow,
            graph_ranges,
            graph_bounds,
            catalog_fingerprint: fingerprint,
        }
    }

    /// Return `true` iff this table was built for the exact same `graphs` slice
    /// (verified via `catalog_fingerprint` in debug assertions).
    #[inline]
    pub(crate) fn matches_catalog(&self, graphs: &[BatchGraph]) -> bool {
        self.catalog_fingerprint == catalog_fingerprint(graphs)
    }

    /// Sanctioned test/benchmark-only override forcing legacy FIFO selection
    /// while carrying `graphs`'s catalog fingerprint so `plan_cohort_wave_with_tiers`
    /// can compare tiered vs legacy FIFO apples-to-apples without weakening its
    /// catalog-identity assertion.
    #[cfg(test)]
    pub(crate) fn force_legacy_fifo_for_catalog(graphs: &[BatchGraph]) -> Self {
        let has_dense_split = batch_graph_has_dense_split(graphs);
        let (graphs_inline, graphs_overflow, graphs_use_overflow, graph_ranges, graph_bounds) =
            Self::build_graph_buckets(graphs, has_dense_split);
        Self {
            inline: [[(0u64, 0u64); INLINE_WIDTH_TIERS]; 4],
            inline_len: [0u8; 4],
            overflow: std::array::from_fn(|_| Vec::new()),
            explicit_multi_width: [false; 4],
            graphs_inline,
            graphs_overflow,
            graphs_use_overflow,
            graph_ranges,
            graph_bounds,
            catalog_fingerprint: catalog_fingerprint(graphs),
        }
    }

    fn insert_tier(
        inline: &mut [(u64, u64); INLINE_WIDTH_TIERS],
        inline_len: &mut u8,
        overflow: &mut Vec<(u64, u64)>,
        max_query: u64,
        tokens: u64,
    ) {
        if !overflow.is_empty() {
            match overflow.binary_search_by_key(&max_query, |&(q, _)| q) {
                Ok(pos) => overflow[pos].1 = overflow[pos].1.max(tokens),
                Err(pos) => overflow.insert(pos, (max_query, tokens)),
            }
            return;
        }
        let len = *inline_len as usize;
        match inline[..len].binary_search_by_key(&max_query, |&(q, _)| q) {
            Ok(pos) => inline[pos].1 = inline[pos].1.max(tokens),
            Err(pos) if len < INLINE_WIDTH_TIERS => {
                inline.copy_within(pos..len, pos + 1);
                inline[pos] = (max_query, tokens);
                *inline_len = (len + 1) as u8;
            }
            Err(pos) => {
                overflow.reserve(len + 1);
                overflow.extend_from_slice(&inline[..pos]);
                overflow.push((max_query, tokens));
                overflow.extend_from_slice(&inline[pos..len]);
                inline.fill((0, 0));
                *inline_len = 0;
            }
        }
    }

    #[inline]
    fn bucket_tiers(&self, bucket: usize) -> &[(u64, u64)] {
        if !self.overflow[bucket].is_empty() {
            &self.overflow[bucket]
        } else {
            &self.inline[bucket][..self.inline_len[bucket] as usize]
        }
    }

    #[inline]
    fn graph_slice(&self, bucket: usize) -> &[IndexedCohortGraph] {
        let (start, end) = self.graph_ranges[bucket];
        if self.graphs_use_overflow {
            &self.graphs_overflow[start..end]
        } else {
            &self.graphs_inline[start..end]
        }
    }

    #[inline]
    fn max_bounds(&self, bucket: usize) -> (u64, u64, u64) {
        self.graph_bounds[bucket]
    }

    #[inline]
    fn fits_any(&self, bucket: usize, lanes: usize, total_tokens: usize, longest: usize) -> bool {
        let need_lanes = lanes.max(2) as u64;
        let need_tokens = total_tokens as u64;
        let need_longest = longest as u64;
        let (max_b, max_t, max_q) = self.graph_bounds[bucket];
        if need_lanes > max_b || need_tokens > max_t || need_longest > max_q {
            return false;
        }
        self.graph_slice(bucket).iter().any(|g| {
            g.tokens >= need_tokens && g.batch >= need_lanes && g.max_query_tokens >= need_longest
        })
    }

    /// First match in the `(tokens, batch, name)`-sorted bucket is identical
    /// to taking the minimum `(tokens, batch, name)` across all matching graphs.
    #[inline]
    fn select<'a>(
        &self,
        graphs: &'a [BatchGraph],
        bucket: usize,
        lanes: usize,
        total_tokens: usize,
        longest: usize,
    ) -> Option<(&'a str, u64, u64)> {
        if lanes < 2 || total_tokens == 0 || longest == 0 {
            return None;
        }
        let need_lanes = lanes as u64;
        let need_tokens = total_tokens as u64;
        let need_longest = longest as u64;
        let (max_b, max_t, max_q) = self.graph_bounds[bucket];
        if need_lanes > max_b || need_tokens > max_t || need_longest > max_q {
            return None;
        }
        let sample = (bucket >> 1) != 0;
        for g in self.graph_slice(bucket) {
            if g.tokens >= need_tokens
                && g.batch >= need_lanes
                && g.max_query_tokens >= need_longest
            {
                let name = graphs
                    .get(g.graph_idx as usize)
                    .and_then(|bg| bg.launch_name(sample))?;
                return Some((name, g.batch, g.tokens));
            }
        }
        None
    }

    #[inline]
    pub(crate) fn has_multiple_tiers(&self, bucket: usize) -> bool {
        self.explicit_multi_width[bucket]
    }

    #[inline]
    pub(crate) fn any_multiple_tiers(&self) -> bool {
        self.explicit_multi_width.iter().any(|&v| v)
    }

    /// Human-readable boot-log summary of active multi-width cohorting tiers.
    pub(crate) fn boot_summary(&self) -> String {
        if !self.any_multiple_tiers() {
            return "single-tier FIFO".to_string();
        }
        const NAMES: [&str; 4] = [
            "encoder+dense",
            "encoder+mtp",
            "terminal+dense",
            "terminal+mtp",
        ];
        let mut parts = Vec::new();
        for (b, label) in NAMES.iter().enumerate() {
            if self.explicit_multi_width[b] {
                let widths: Vec<String> = self
                    .bucket_tiers(b)
                    .iter()
                    .map(|(max_q, _)| max_q.to_string())
                    .collect();
                parts.push(format!("{label}=[{}]", widths.join(",")));
            }
        }
        format!("multi-width ({})", parts.join(" "))
    }

    #[inline]
    fn tightest_tier_idx(&self, bucket: usize, tokens: usize) -> Option<usize> {
        let need = tokens as u64;
        self.bucket_tiers(bucket)
            .iter()
            .position(|&(max_q, max_toks)| max_q >= need && max_toks >= need)
    }

    /// Smallest declared `max_query_tokens` tier among `batch >= 2` graphs in
    /// `bucket` capable of packing a turn of `tokens` rows.
    #[inline]
    pub(crate) fn tightest_tier(&self, bucket: usize, tokens: usize) -> u64 {
        let tiers = self.bucket_tiers(bucket);
        self.tightest_tier_idx(bucket, tokens)
            .map_or(u64::MAX, |i| tiers[i].0)
    }

    /// Precompute each item's tightest width tier once for the slice.
    pub(crate) fn precompute_lane_tiers(&self, items: &[CohortTurnItem], out: &mut Vec<u64>) {
        out.clear();
        out.reserve(items.len());
        for item in items {
            let bucket = Self::bucket_idx(item.sample, item.is_mtp);
            out.push(self.tightest_tier(bucket, item.tokens));
        }
    }
}

/// Modeled short-prefix per-launch device cost in tenths of a millisecond
/// (matching `tools/wide_fleet_sim.py` `BASE_MS` / `ENCODER_SAVING_MS`), used
/// as a pure deterministic guard in `PrefillBatch::Auto` so packing never
/// chooses a launch dearer than running the group serially.
#[inline]
pub(crate) fn modeled_base_tenths_ms(tokens: u64, sample: bool) -> u64 {
    let base = match tokens {
        0..=128 => 233,
        129..=256 => 304,
        257..=512 => 390,
        513..=1_024 => 477,
        1_025..=2_048 => 668,
        2_049..=4_096 => 1_150,
        4_097..=8_192 => 2_106,
        _ => 4_018,
    };
    if sample {
        base
    } else {
        base.saturating_sub(128)
    }
}

#[inline]
fn solo_bucket(tokens: usize) -> u64 {
    for width in [128u64, 256, 512, 1_024, 2_048, 4_096, 8_192, 16_384] {
        if tokens as u64 <= width {
            return width;
        }
    }
    tokens as u64
}

/// Select compatible piggyback lanes for one fixed packed graph `(bg, graph_name)`
/// in DP-EP packed prefill reporting.
///
/// The oldest compatible lane always seeds the cohort (`(sample, is_mtp, settings)`).
/// Multi-width tier grouping is gated per `(sample, is_mtp)` bucket via
/// `width_tiers.has_multiple_tiers(bucket)` — matching `plan_cohort_wave` so a
/// shape-derived bucket (e.g. legacy `-no-mtp` graphs without explicit sub-window
/// caps) stays on exact legacy FIFO even when another bucket declares explicit
/// multi-width tiers.
///
/// When the seed lane's `(sample, is_mtp)` bucket has explicit multi-width
/// tiers (`width_tiers.has_multiple_tiers(bucket)`), callers MUST supply
/// `lane_tiers = Some(tiers)` with `tiers.len() == items.len()` (enforced by
/// `debug_assert!`; release builds degrade safely to legacy FIFO rather than
/// indexing out of bounds).
///
/// Scanning stops once `selected.len() >= bg.batch` OR `tokens >= bg.tokens`,
/// matching `plan_cohort_wave_with_tiers` so zero-token lanes are never packed
/// into a paid slot once the graph's token budget is already full.
#[allow(clippy::too_many_arguments)]
pub(crate) fn select_piggyback_lanes_for_graph(
    bg: &BatchGraph,
    graph_name: &str,
    has_dense_split: bool,
    width_tiers: &PackedWidthTiers,
    items: &[CohortTurnItem],
    lane_indices: &[usize],
    lane_tiers: Option<&[u64]>,
    selected: &mut Vec<usize>,
    smaller_peers: &mut Vec<(u64, usize, usize)>,
    larger_peers: &mut Vec<(u64, usize, usize)>,
) -> Option<(bool, bool, usize)> {
    selected.clear();
    smaller_peers.clear();
    larger_peers.clear();

    let mode_flags = batch_graph_mode_flags(bg, has_dense_split);
    let launch_matches = [
        bg.launch_name(false) == Some(graph_name),
        bg.launch_name(true) == Some(graph_name),
    ];
    let max_batch = bg.batch as usize;
    let max_tokens = bg.tokens as usize;
    let max_query = bg.max_query_tokens;

    let mut seed: Option<(bool, bool, u64)> = None;
    let mut seed_bucket = 0usize;
    let mut tiered_slice: Option<&[u64]> = None;
    let mut seed_tier = u64::MAX;
    let mut tokens = 0usize;
    let mut prev_lane_idx: Option<usize> = None;
    let mut lane_indices_ascending = true;
    let mut smaller_sorted = true;
    let mut larger_sorted = true;
    let mut smaller_tier_mask = 0u8;
    let mut larger_tier_mask = 0u8;
    let mut smaller_all_known = true;
    let mut larger_all_known = true;

    for (pos, (item, &idx)) in items.iter().zip(lane_indices).enumerate() {
        // Stop once either slot or token capacity is full (matches
        // `plan_cohort_wave_with_tiers`, avoiding packing zero-token lanes into
        // an already token-full cohort).
        if selected.len() >= max_batch || tokens >= max_tokens {
            break;
        }
        if let Some(prev) = prev_lane_idx {
            if idx < prev {
                lane_indices_ascending = false;
            }
        }
        prev_lane_idx = Some(idx);

        if item.tokens as u64 > max_query || item.tokens > max_tokens {
            continue;
        }
        if let Some((seed_sample, seed_is_mtp, seed_settings)) = seed {
            if item.sample != seed_sample || item.is_mtp != seed_is_mtp {
                continue;
            }
            if seed_sample && item.settings_group != seed_settings {
                continue;
            }
            if let Some(tiers) = tiered_slice {
                let cand_tier = tiers[pos];
                if cand_tier == seed_tier {
                    if tokens.saturating_add(item.tokens) <= max_tokens {
                        selected.push(idx);
                        tokens += item.tokens;
                    }
                } else if cand_tier < seed_tier {
                    if let Some(&(prev_t, prev_i, _)) = smaller_peers.last() {
                        if cand_tier > prev_t || (cand_tier == prev_t && idx < prev_i) {
                            smaller_sorted = false;
                        }
                    }
                    let bt = width_tiers.bucket_tiers(seed_bucket);
                    if bt.len() <= INLINE_WIDTH_TIERS {
                        if let Some(t_idx) = bt.iter().position(|&(q, _)| q == cand_tier) {
                            smaller_tier_mask |= 1u8 << t_idx;
                        } else {
                            smaller_all_known = false;
                        }
                    } else {
                        smaller_all_known = false;
                    }
                    smaller_peers.push((cand_tier, idx, item.tokens));
                } else {
                    if let Some(&(prev_t, prev_i, _)) = larger_peers.last() {
                        if cand_tier < prev_t || (cand_tier == prev_t && idx < prev_i) {
                            larger_sorted = false;
                        }
                    }
                    let bt = width_tiers.bucket_tiers(seed_bucket);
                    if bt.len() <= INLINE_WIDTH_TIERS {
                        if let Some(t_idx) = bt.iter().position(|&(q, _)| q == cand_tier) {
                            larger_tier_mask |= 1u8 << t_idx;
                        } else {
                            larger_all_known = false;
                        }
                    } else {
                        larger_all_known = false;
                    }
                    larger_peers.push((cand_tier, idx, item.tokens));
                }
            } else if tokens.saturating_add(item.tokens) <= max_tokens {
                selected.push(idx);
                tokens += item.tokens;
            }
        } else {
            if !launch_matches[usize::from(item.sample)] || !mode_flags[usize::from(item.is_mtp)] {
                continue;
            }
            let bucket = PackedWidthTiers::bucket_idx(item.sample, item.is_mtp);
            let wants_tiered = width_tiers.has_multiple_tiers(bucket);
            debug_assert!(
                !wants_tiered || lane_tiers.is_some_and(|tiers| tiers.len() == items.len()),
                "select_piggyback_lanes_for_graph: tiered bucket {bucket} requires lane_tiers.len() == items.len()"
            );
            tiered_slice = if wants_tiered {
                lane_tiers.filter(|tiers| tiers.len() == items.len())
            } else {
                None
            };
            let settings = if item.sample { item.settings_group } else { 0 };
            seed = Some((item.sample, item.is_mtp, settings));
            seed_bucket = bucket;
            if let Some(tiers) = tiered_slice {
                seed_tier = tiers[pos];
            }
            selected.push(idx);
            tokens = item.tokens;
        }
    }

    if tiered_slice.is_some() {
        let mut added_out_of_order = false;
        if selected.len() < max_batch && tokens < max_tokens && !smaller_peers.is_empty() {
            let before = selected.len();
            if smaller_sorted {
                for &(_, idx, item_toks) in smaller_peers.iter() {
                    if selected.len() >= max_batch || tokens >= max_tokens {
                        break;
                    }
                    if tokens.saturating_add(item_toks) <= max_tokens {
                        selected.push(idx);
                        tokens += item_toks;
                    }
                }
            } else if lane_indices_ascending && smaller_all_known {
                let bt = width_tiers.bucket_tiers(seed_bucket);
                for t_idx in (0..bt.len()).rev() {
                    if (smaller_tier_mask & (1u8 << t_idx)) == 0 {
                        continue;
                    }
                    let tier_q = bt[t_idx].0;
                    for &(t, idx, item_toks) in smaller_peers.iter() {
                        if selected.len() >= max_batch || tokens >= max_tokens {
                            break;
                        }
                        if t == tier_q && tokens.saturating_add(item_toks) <= max_tokens {
                            selected.push(idx);
                            tokens += item_toks;
                        }
                    }
                    if selected.len() >= max_batch || tokens >= max_tokens {
                        break;
                    }
                }
            } else {
                smaller_peers.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                for &(_, idx, item_toks) in smaller_peers.iter() {
                    if selected.len() >= max_batch || tokens >= max_tokens {
                        break;
                    }
                    if tokens.saturating_add(item_toks) <= max_tokens {
                        selected.push(idx);
                        tokens += item_toks;
                    }
                }
            }
            if selected.len() > before {
                added_out_of_order = true;
            }
        }
        if selected.len() < max_batch && tokens < max_tokens && !larger_peers.is_empty() {
            let before = selected.len();
            if larger_sorted {
                for &(_, idx, item_toks) in larger_peers.iter() {
                    if selected.len() >= max_batch || tokens >= max_tokens {
                        break;
                    }
                    if tokens.saturating_add(item_toks) <= max_tokens {
                        selected.push(idx);
                        tokens += item_toks;
                    }
                }
            } else if lane_indices_ascending && larger_all_known {
                let bt = width_tiers.bucket_tiers(seed_bucket);
                for (t_idx, &(tier_q, _)) in bt.iter().enumerate() {
                    if (larger_tier_mask & (1u8 << t_idx)) == 0 {
                        continue;
                    }
                    for &(t, idx, item_toks) in larger_peers.iter() {
                        if selected.len() >= max_batch || tokens >= max_tokens {
                            break;
                        }
                        if t == tier_q && tokens.saturating_add(item_toks) <= max_tokens {
                            selected.push(idx);
                            tokens += item_toks;
                        }
                    }
                    if selected.len() >= max_batch || tokens >= max_tokens {
                        break;
                    }
                }
            } else {
                larger_peers.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                for &(_, idx, item_toks) in larger_peers.iter() {
                    if selected.len() >= max_batch || tokens >= max_tokens {
                        break;
                    }
                    if tokens.saturating_add(item_toks) <= max_tokens {
                        selected.push(idx);
                        tokens += item_toks;
                    }
                }
            }
            if selected.len() > before {
                added_out_of_order = true;
            }
        }
        if added_out_of_order || !lane_indices_ascending {
            selected.sort_unstable();
        }
    }

    seed.map(|(sample, is_mtp, _)| (sample, is_mtp, tokens))
}

/// Partition one boundary's ordered `StepWork::prefill` turns into causal,
/// deterministic serial and packed cohort launches.
///
/// Invariants:
/// * Per-slot ordering is strictly preserved: turn `j` for `slot` never runs
///   before an earlier turn `i < j` for the same `slot`, and no packed launch
///   ever carries two turns for the same `slot`.
/// * Causally ready non-packable turns (such as `init`, `restore`, `snapshot`,
///   grammar/logprob lanes, or turns exceeding every wide graph) are drained
///   ahead of packed waves so every joiner's first prefill chunk becomes ready
///   together and packs into one launch.
/// * MTP (`is_mtp = true`) and Dense (`is_mtp = false`) turns are never mixed
///   in the same packed launch, and encoder (`sample = false`) and terminal
///   (`sample = true`) launches stay cleanly separated so encoder-only cohorts
///   always use the `encoder_twin` graph and skip the sampling head.
/// * Under `PrefillBatch::Auto`, a group only packs when its modeled base cost
///   is strictly cheaper than running its turns serially; `PrefillBatch::Require`
///   packs every valid group of `>= 2` lanes.
pub(crate) fn plan_cohort_wave(
    mode: PrefillBatch,
    graphs: &[BatchGraph],
    items: &[CohortTurnItem],
    enforce_shared_settings: bool,
) -> Vec<CohortStep> {
    if mode == PrefillBatch::Off || graphs.is_empty() || items.len() < 2 {
        return (0..items.len()).map(CohortStep::Serial).collect();
    }
    let width_tiers = PackedWidthTiers::build(graphs);
    plan_cohort_wave_with_tiers(mode, graphs, &width_tiers, items, enforce_shared_settings)
}

/// Same as [`plan_cohort_wave`], reusing a prebuilt [`PackedWidthTiers`].
///
/// Precondition: `width_tiers` MUST have been built from the exact same
/// `graphs` slice via [`PackedWidthTiers::build(graphs)`] (verified in debug
/// builds via `width_tiers.matches_catalog(graphs)`).
pub(crate) fn plan_cohort_wave_with_tiers(
    mode: PrefillBatch,
    graphs: &[BatchGraph],
    width_tiers: &PackedWidthTiers,
    items: &[CohortTurnItem],
    enforce_shared_settings: bool,
) -> Vec<CohortStep> {
    if mode == PrefillBatch::Off || graphs.is_empty() || items.len() < 2 {
        return (0..items.len()).map(CohortStep::Serial).collect();
    }
    debug_assert!(
        width_tiers.matches_catalog(graphs),
        "plan_cohort_wave_with_tiers: width_tiers was not built from `graphs`"
    );

    let n = items.len();
    let mut steps = Vec::with_capacity(n);

    // Build per-(bucket, tier) queue layout once (typically 4..10 queues total).
    let mut bucket_base = [0usize; 4];
    let mut bucket_len = [0usize; 4];
    let mut total_queues = 0usize;
    for b in 0..4 {
        bucket_base[b] = total_queues;
        let len = if width_tiers.has_multiple_tiers(b) {
            width_tiers.bucket_tiers(b).len()
        } else {
            1
        };
        bucket_len[b] = len;
        total_queues += len;
    }

    // Check once in O(N) whether every item occupies a distinct physical slot.
    // Inline bitset covers physical slots 0..2048 (C1..C2048) with zero heap
    // allocation; out-of-range or negative slots spill lazily to a seeded set.
    let mut all_distinct_slots = true;
    let mut seen_bits = [0u64; 32];
    let mut overflow_seen: Option<HashSet<i64, SeededSlotBuildHasher>> = None;
    for item in items {
        if let Ok(slot_u) = usize::try_from(item.slot) {
            if slot_u < 2048 {
                let word = slot_u >> 6;
                let mask = 1u64 << (slot_u & 63);
                if (seen_bits[word] & mask) != 0 {
                    all_distinct_slots = false;
                    break;
                }
                seen_bits[word] |= mask;
                continue;
            }
        }
        let set = overflow_seen.get_or_insert_with(|| {
            HashSet::with_capacity_and_hasher(16, SeededSlotBuildHasher::new())
        });
        if !set.insert(item.slot) {
            all_distinct_slots = false;
            break;
        }
    }

    const STATE_UNCHECKED: u8 = 0;
    const STATE_PACKABLE: u8 = 1;
    const STATE_DONE: u8 = 2;
    let mut inline_state = [STATE_UNCHECKED; 64];
    let mut heap_state: Vec<u8>;
    let state: &mut [u8] = if n <= inline_state.len() {
        &mut inline_state[..n]
    } else {
        heap_state = vec![STATE_UNCHECKED; n];
        &mut heap_state
    };

    let mut inline_solos = [0u64; 64];
    let mut heap_solos: Vec<u64> = Vec::new();
    let mut group: Vec<usize> = Vec::with_capacity(16);

    if all_distinct_slots {
        // Fast O(N) path: every turn is causally ready immediately. Partition
        // packable turns once into per-(bucket, tier) contiguous slices in
        // strictly ascending `idx` order so group selection never rescans
        // unrelated buckets/tiers, never sorts candidate vectors, and never
        // runs O(N) `ready.retain` compaction.
        let mut inline_item_q = [0u32; 64];
        let mut heap_item_q: Vec<u32>;
        let item_q: &mut [u32] = if n <= inline_item_q.len() {
            &mut inline_item_q[..n]
        } else {
            heap_item_q = vec![0u32; n];
            &mut heap_item_q
        };

        let mut inline_counts = [0usize; 32];
        let mut heap_counts: Vec<usize>;
        let q_counts: &mut [usize] = if total_queues <= inline_counts.len() {
            &mut inline_counts[..total_queues]
        } else {
            heap_counts = vec![0usize; total_queues];
            &mut heap_counts
        };

        let mut remaining = n;
        for (idx, item) in items.iter().enumerate() {
            let b = PackedWidthTiers::bucket_idx(item.sample, item.is_mtp);
            let q_opt = if !item.eligible || item.tokens == 0 {
                None
            } else if width_tiers.has_multiple_tiers(b) {
                let tier_idx = width_tiers.tightest_tier_idx(b, item.tokens);
                debug_assert_eq!(
                    tier_idx.is_some(),
                    width_tiers.fits_any(b, 2, item.tokens, item.tokens)
                );
                tier_idx.map(|t| bucket_base[b] + t)
            } else if width_tiers.fits_any(b, 2, item.tokens, item.tokens) {
                Some(bucket_base[b])
            } else {
                None
            };
            if let Some(q) = q_opt {
                state[idx] = STATE_PACKABLE;
                item_q[idx] = q as u32;
                q_counts[q] += 1;
            } else {
                state[idx] = STATE_DONE;
                remaining -= 1;
                steps.push(CohortStep::Serial(idx));
            }
        }

        if remaining == 0 {
            return steps;
        }

        let mut inline_head = [0usize; 32];
        let mut heap_head: Vec<usize>;
        let q_head: &mut [usize] = if total_queues <= inline_head.len() {
            &mut inline_head[..total_queues]
        } else {
            heap_head = vec![0usize; total_queues];
            &mut heap_head
        };
        let mut inline_end = [0usize; 32];
        let mut heap_end: Vec<usize>;
        let q_end: &mut [usize] = if total_queues <= inline_end.len() {
            &mut inline_end[..total_queues]
        } else {
            heap_end = vec![0usize; total_queues];
            &mut heap_end
        };
        let mut inline_write = [0usize; 32];
        let mut heap_write: Vec<usize>;
        let q_write: &mut [usize] = if total_queues <= inline_write.len() {
            &mut inline_write[..total_queues]
        } else {
            heap_write = vec![0usize; total_queues];
            &mut heap_write
        };

        let mut off = 0usize;
        for q in 0..total_queues {
            q_head[q] = off;
            q_write[q] = off;
            off += q_counts[q];
            q_end[q] = off;
        }

        let mut inline_flat = [0usize; 64];
        let mut heap_flat: Vec<usize>;
        let flat_queues: &mut [usize] = if remaining <= inline_flat.len() {
            &mut inline_flat[..remaining]
        } else {
            heap_flat = vec![0usize; remaining];
            &mut heap_flat
        };
        for idx in 0..n {
            if state[idx] == STATE_PACKABLE {
                let q = item_q[idx] as usize;
                let w = q_write[q];
                flat_queues[w] = idx;
                q_write[q] = w + 1;
            }
        }

        let mut next_head = 0usize;
        while remaining > 0 {
            while state[next_head] == STATE_DONE {
                next_head += 1;
            }
            let head = next_head;
            let head_item = items[head];
            let head_bucket = PackedWidthTiers::bucket_idx(head_item.sample, head_item.is_mtp);
            let (max_batch, max_tokens, _) = width_tiers.max_bounds(head_bucket);
            let head_q = item_q[head] as usize;
            let multi_width = width_tiers.has_multiple_tiers(head_bucket);
            let check_settings = head_item.sample && enforce_shared_settings;

            group.clear();
            group.push(head);
            let mut sum_tokens = head_item.tokens;
            let mut max_lane_tokens = head_item.tokens;

            // Advance `head_q` past any completed leading items so `head` is at `q_head[head_q]`.
            while q_head[head_q] < q_end[head_q] && state[flat_queues[q_head[head_q]]] == STATE_DONE
            {
                q_head[head_q] += 1;
            }
            debug_assert!(q_head[head_q] < q_end[head_q] && flat_queues[q_head[head_q]] == head);

            // Scan same-queue (same bucket, and same width tier when multi-width) peers.
            for &idx in &flat_queues[q_head[head_q] + 1..q_end[head_q]] {
                if group.len() as u64 >= max_batch || sum_tokens as u64 >= max_tokens {
                    break;
                }
                if state[idx] == STATE_DONE {
                    continue;
                }
                let cand = items[idx];
                if check_settings && cand.settings_group != head_item.settings_group {
                    continue;
                }
                let next_sum = sum_tokens.saturating_add(cand.tokens);
                let next_max = max_lane_tokens.max(cand.tokens);
                if width_tiers.fits_any(head_bucket, group.len() + 1, next_sum, next_max) {
                    group.push(idx);
                    sum_tokens = next_sum;
                    max_lane_tokens = next_max;
                }
            }

            if multi_width {
                let base_q = bucket_base[head_bucket];
                let tier_count = bucket_len[head_bucket];
                let head_tier_idx = head_q - base_q;

                // Top up slack from descending smaller tiers (strictly ascending `idx` per tier).
                if (group.len() as u64) < max_batch && (sum_tokens as u64) < max_tokens {
                    for t in (0..head_tier_idx).rev() {
                        let q = base_q + t;
                        while q_head[q] < q_end[q] && state[flat_queues[q_head[q]]] == STATE_DONE {
                            q_head[q] += 1;
                        }
                        for &idx in &flat_queues[q_head[q]..q_end[q]] {
                            if group.len() as u64 >= max_batch || sum_tokens as u64 >= max_tokens {
                                break;
                            }
                            if state[idx] == STATE_DONE {
                                continue;
                            }
                            let cand = items[idx];
                            if check_settings && cand.settings_group != head_item.settings_group {
                                continue;
                            }
                            let next_sum = sum_tokens.saturating_add(cand.tokens);
                            let next_max = max_lane_tokens.max(cand.tokens);
                            if width_tiers.fits_any(
                                head_bucket,
                                group.len() + 1,
                                next_sum,
                                next_max,
                            ) {
                                group.push(idx);
                                sum_tokens = next_sum;
                                max_lane_tokens = next_max;
                            }
                        }
                        if group.len() as u64 >= max_batch || sum_tokens as u64 >= max_tokens {
                            break;
                        }
                    }
                }

                // Only tap ascending larger tiers if `head` still has `< 2` lanes; lock
                // onto the first larger tier that contributes at least one lane.
                if group.len() < 2
                    && (group.len() as u64) < max_batch
                    && (sum_tokens as u64) < max_tokens
                {
                    for t in (head_tier_idx + 1)..tier_count {
                        let q = base_q + t;
                        while q_head[q] < q_end[q] && state[flat_queues[q_head[q]]] == STATE_DONE {
                            q_head[q] += 1;
                        }
                        for &idx in &flat_queues[q_head[q]..q_end[q]] {
                            if group.len() as u64 >= max_batch || sum_tokens as u64 >= max_tokens {
                                break;
                            }
                            if state[idx] == STATE_DONE {
                                continue;
                            }
                            let cand = items[idx];
                            if check_settings && cand.settings_group != head_item.settings_group {
                                continue;
                            }
                            let next_sum = sum_tokens.saturating_add(cand.tokens);
                            let next_max = max_lane_tokens.max(cand.tokens);
                            if width_tiers.fits_any(
                                head_bucket,
                                group.len() + 1,
                                next_sum,
                                next_max,
                            ) {
                                group.push(idx);
                                sum_tokens = next_sum;
                                max_lane_tokens = next_max;
                            }
                        }
                        if group.len() >= 2 {
                            break;
                        }
                    }
                }
            }

            let selected = select_and_trim_cohort_group(
                mode,
                graphs,
                width_tiers,
                items,
                head_bucket,
                head_item.sample,
                &mut group,
                sum_tokens,
                max_lane_tokens,
                &mut inline_solos,
                &mut heap_solos,
            );
            if let Some((graph, batch_capacity, token_capacity)) = selected {
                if multi_width {
                    // Preserve relative `StepWork::prefill` order after width-tier
                    // selection and Auto prefix truncation.
                    group.sort_unstable();
                }
                for &idx in &group {
                    state[idx] = STATE_DONE;
                    remaining -= 1;
                }
                q_head[head_q] += 1;
                steps.push(CohortStep::Packed {
                    graph: graph.to_owned(),
                    batch_capacity,
                    token_capacity,
                    sample: head_item.sample,
                    is_mtp: head_item.is_mtp,
                    turn_indices: group.to_vec(),
                });
            } else {
                state[head] = STATE_DONE;
                remaining -= 1;
                q_head[head_q] += 1;
                steps.push(CohortStep::Serial(head));
            }
        }

        return steps;
    }

    plan_cohort_wave_multi_turn(
        mode,
        graphs,
        width_tiers,
        items,
        enforce_shared_settings,
        &bucket_base,
        &bucket_len,
        total_queues,
        steps,
        state,
        &mut group,
        &mut inline_solos,
        &mut heap_solos,
    )
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn plan_cohort_wave_multi_turn(
    mode: PrefillBatch,
    graphs: &[BatchGraph],
    width_tiers: &PackedWidthTiers,
    items: &[CohortTurnItem],
    enforce_shared_settings: bool,
    bucket_base: &[usize; 4],
    bucket_len: &[usize; 4],
    total_queues: usize,
    mut steps: Vec<CohortStep>,
    state: &mut [u8],
    group: &mut Vec<usize>,
    inline_solos: &mut [u64; 64],
    heap_solos: &mut Vec<u64>,
) -> Vec<CohortStep> {
    const STATE_PACKABLE: u8 = 1;
    const STATE_DONE: u8 = 2;
    const NO_NEXT: u32 = u32::MAX;
    let n = items.len();

    // Multi-turn-per-slot causal path (`!all_distinct_slots`): pre-link each turn
    // to its same-slot successor in O(N), then maintain per-(bucket, tier) live
    // `BTreeSet`s so serial drains and cohort packing run in O(N log N) instead
    // of O(N²) / O(N³) rescans.
    let mut next_for_slot = vec![NO_NEXT; n];
    let mut newly_ready: Vec<usize> = Vec::with_capacity(n);
    let mut next_newly_ready: Vec<usize> = Vec::new();
    let mut dense_last = [NO_NEXT; 2048];
    let mut overflow_last: Option<HashMap<i64, u32, SeededSlotBuildHasher>> = None;
    for (i, item) in items.iter().enumerate() {
        let i_u32 = i as u32;
        if let Ok(slot_u) = usize::try_from(item.slot) {
            if slot_u < dense_last.len() {
                let prev = dense_last[slot_u];
                if prev == NO_NEXT {
                    newly_ready.push(i);
                } else {
                    next_for_slot[prev as usize] = i_u32;
                }
                dense_last[slot_u] = i_u32;
                continue;
            }
        }
        let map = overflow_last.get_or_insert_with(|| {
            HashMap::with_capacity_and_hasher(16, SeededSlotBuildHasher::new())
        });
        if let Some(prev) = map.insert(item.slot, i_u32) {
            next_for_slot[prev as usize] = i_u32;
        } else {
            newly_ready.push(i);
        }
    }

    let mut item_q = vec![0usize; n];
    let mut dynamic_queues: Vec<BTreeSet<usize>> =
        (0..total_queues).map(|_| BTreeSet::new()).collect();
    let mut remaining = n;

    let drain_ready = |newly_ready: &mut Vec<usize>,
                       next_newly_ready: &mut Vec<usize>,
                       state: &mut [u8],
                       item_q: &mut [usize],
                       dynamic_queues: &mut [BTreeSet<usize>],
                       steps: &mut Vec<CohortStep>,
                       remaining: &mut usize| {
        while !newly_ready.is_empty() {
            if newly_ready.len() > 1 {
                newly_ready.sort_unstable();
            }
            next_newly_ready.clear();
            for &idx in newly_ready.iter() {
                let item = items[idx];
                let b = PackedWidthTiers::bucket_idx(item.sample, item.is_mtp);
                let q_opt = if !item.eligible || item.tokens == 0 {
                    None
                } else if width_tiers.has_multiple_tiers(b) {
                    let tier_idx = width_tiers.tightest_tier_idx(b, item.tokens);
                    debug_assert_eq!(
                        tier_idx.is_some(),
                        width_tiers.fits_any(b, 2, item.tokens, item.tokens)
                    );
                    tier_idx.map(|t| bucket_base[b] + t)
                } else if width_tiers.fits_any(b, 2, item.tokens, item.tokens) {
                    Some(bucket_base[b])
                } else {
                    None
                };
                if let Some(q) = q_opt {
                    state[idx] = STATE_PACKABLE;
                    item_q[idx] = q;
                    dynamic_queues[q].insert(idx);
                } else {
                    state[idx] = STATE_DONE;
                    *remaining -= 1;
                    steps.push(CohortStep::Serial(idx));
                    let nxt = next_for_slot[idx];
                    if nxt != NO_NEXT {
                        next_newly_ready.push(nxt as usize);
                    }
                }
            }
            std::mem::swap(newly_ready, next_newly_ready);
        }
    };

    drain_ready(
        &mut newly_ready,
        &mut next_newly_ready,
        state,
        &mut item_q,
        &mut dynamic_queues,
        &mut steps,
        &mut remaining,
    );

    while remaining > 0 {
        let head = dynamic_queues
            .iter()
            .filter_map(|q| q.first().copied())
            .min()
            .expect("remaining > 0 guarantees at least one ready packable item");
        let head_item = items[head];
        let head_bucket = PackedWidthTiers::bucket_idx(head_item.sample, head_item.is_mtp);
        let (max_batch, max_tokens, _) = width_tiers.max_bounds(head_bucket);
        let head_q = item_q[head];
        let multi_width = width_tiers.has_multiple_tiers(head_bucket);
        let check_settings = head_item.sample && enforce_shared_settings;

        group.clear();
        group.push(head);
        let mut sum_tokens = head_item.tokens;
        let mut max_lane_tokens = head_item.tokens;

        for &idx in dynamic_queues[head_q].iter().skip(1) {
            if group.len() as u64 >= max_batch || sum_tokens as u64 >= max_tokens {
                break;
            }
            let cand = items[idx];
            if check_settings && cand.settings_group != head_item.settings_group {
                continue;
            }
            let next_sum = sum_tokens.saturating_add(cand.tokens);
            let next_max = max_lane_tokens.max(cand.tokens);
            if width_tiers.fits_any(head_bucket, group.len() + 1, next_sum, next_max) {
                group.push(idx);
                sum_tokens = next_sum;
                max_lane_tokens = next_max;
            }
        }

        if multi_width {
            let base_q = bucket_base[head_bucket];
            let tier_count = bucket_len[head_bucket];
            let head_tier_idx = head_q - base_q;

            if (group.len() as u64) < max_batch && (sum_tokens as u64) < max_tokens {
                for t in (0..head_tier_idx).rev() {
                    let q = base_q + t;
                    for &idx in &dynamic_queues[q] {
                        if group.len() as u64 >= max_batch || sum_tokens as u64 >= max_tokens {
                            break;
                        }
                        let cand = items[idx];
                        if check_settings && cand.settings_group != head_item.settings_group {
                            continue;
                        }
                        let next_sum = sum_tokens.saturating_add(cand.tokens);
                        let next_max = max_lane_tokens.max(cand.tokens);
                        if width_tiers.fits_any(head_bucket, group.len() + 1, next_sum, next_max) {
                            group.push(idx);
                            sum_tokens = next_sum;
                            max_lane_tokens = next_max;
                        }
                    }
                    if group.len() as u64 >= max_batch || sum_tokens as u64 >= max_tokens {
                        break;
                    }
                }
            }

            if group.len() < 2
                && (group.len() as u64) < max_batch
                && (sum_tokens as u64) < max_tokens
            {
                for t in (head_tier_idx + 1)..tier_count {
                    let q = base_q + t;
                    for &idx in &dynamic_queues[q] {
                        if group.len() as u64 >= max_batch || sum_tokens as u64 >= max_tokens {
                            break;
                        }
                        let cand = items[idx];
                        if check_settings && cand.settings_group != head_item.settings_group {
                            continue;
                        }
                        let next_sum = sum_tokens.saturating_add(cand.tokens);
                        let next_max = max_lane_tokens.max(cand.tokens);
                        if width_tiers.fits_any(head_bucket, group.len() + 1, next_sum, next_max) {
                            group.push(idx);
                            sum_tokens = next_sum;
                            max_lane_tokens = next_max;
                        }
                    }
                    if group.len() >= 2 {
                        break;
                    }
                }
            }
        }

        let selected = select_and_trim_cohort_group(
            mode,
            graphs,
            width_tiers,
            items,
            head_bucket,
            head_item.sample,
            group,
            sum_tokens,
            max_lane_tokens,
            inline_solos,
            heap_solos,
        );
        if let Some((graph, batch_capacity, token_capacity)) = selected {
            if multi_width {
                group.sort_unstable();
            }
            for &idx in group.iter() {
                state[idx] = STATE_DONE;
                remaining -= 1;
                dynamic_queues[item_q[idx]].remove(&idx);
                let nxt = next_for_slot[idx];
                if nxt != NO_NEXT {
                    newly_ready.push(nxt as usize);
                }
            }
            steps.push(CohortStep::Packed {
                graph: graph.to_owned(),
                batch_capacity,
                token_capacity,
                sample: head_item.sample,
                is_mtp: head_item.is_mtp,
                turn_indices: group.to_vec(),
            });
        } else {
            state[head] = STATE_DONE;
            remaining -= 1;
            dynamic_queues[head_q].remove(&head);
            let nxt = next_for_slot[head];
            if nxt != NO_NEXT {
                newly_ready.push(nxt as usize);
            }
            steps.push(CohortStep::Serial(head));
        }

        if !newly_ready.is_empty() {
            drain_ready(
                &mut newly_ready,
                &mut next_newly_ready,
                state,
                &mut item_q,
                &mut dynamic_queues,
                &mut steps,
                &mut remaining,
            );
        }
    }

    steps
}

#[allow(clippy::too_many_arguments)]
fn select_and_trim_cohort_group<'a>(
    mode: PrefillBatch,
    graphs: &'a [BatchGraph],
    width_tiers: &PackedWidthTiers,
    items: &[CohortTurnItem],
    head_bucket: usize,
    head_sample: bool,
    group: &mut Vec<usize>,
    sum_tokens: usize,
    max_lane_tokens: usize,
    inline_solos: &mut [u64; 64],
    heap_solos: &mut Vec<u64>,
) -> Option<(&'a str, u64, u64)> {
    let choose = |lanes, tokens, longest, solo_cost| {
        width_tiers
            .select(graphs, head_bucket, lanes, tokens, longest)
            .filter(|&(_, _, cap)| {
                mode == PrefillBatch::Require
                    || modeled_base_tenths_ms(cap, head_sample) < solo_cost
            })
    };
    let (solo_cost, group_solos): (u64, &[u64]) = if mode == PrefillBatch::Auto && group.len() >= 2
    {
        let g_len = group.len();
        let dst: &mut [u64] = if g_len <= inline_solos.len() {
            &mut inline_solos[..g_len]
        } else {
            heap_solos.resize(g_len, 0);
            &mut heap_solos[..g_len]
        };
        let mut total = 0u64;
        for (slot, &idx) in dst.iter_mut().zip(group.iter()) {
            let c = modeled_base_tenths_ms(solo_bucket(items[idx].tokens), head_sample);
            *slot = c;
            total += c;
        }
        (total, &*dst)
    } else {
        (0, &[])
    };
    let mut selected = choose(group.len(), sum_tokens, max_lane_tokens, solo_cost);
    if mode == PrefillBatch::Auto && group.len() > 2 {
        // Beat the accepted full pack, or (if refused) the lower bound on
        // retiring the head alone and then serving the largest remaining lane.
        let mut ceiling = selected.map_or_else(
            || group_solos[0] + group_solos[1..].iter().copied().max().unwrap(),
            |(_, _, cap)| modeled_base_tenths_ms(cap, head_sample),
        );
        let mut keep = group.len();
        let last_solo = group_solos[group.len() - 1];
        let (mut tokens, mut longest, mut cost) = (0, 0, 0);
        for (i, &idx) in group[..group.len() - 1].iter().enumerate() {
            tokens += items[idx].tokens;
            longest = longest.max(items[idx].tokens);
            cost += group_solos[i];
            let tail = solo_cost - cost;
            let prefix_floor = modeled_base_tenths_ms(tokens as u64, head_sample);
            // Later prefixes cost at least this much and still leave the last lane.
            if prefix_floor + last_solo >= ceiling {
                break;
            }
            if i == 0 || prefix_floor + tail >= ceiling {
                continue;
            }
            if let Some(graph) = choose(i + 1, tokens, longest, cost) {
                let price = modeled_base_tenths_ms(graph.2, head_sample) + tail;
                if price < ceiling {
                    ceiling = price;
                    selected = Some(graph);
                    keep = i + 1;
                }
            }
        }
        group.truncate(keep);
    }
    selected
}

/// Rows one block computes. The phase-3 measurement is tile-sensitive: more
/// rows per block reuse the converted weight column, fewer rows give small
/// shapes more blocks. The value changes only the launch shape, never the
/// per-row summation order.
pub(crate) fn rows_per_block(rows: u32, k: u32) -> u32 {
    let cap = rows.clamp(1, 8);
    if k <= 1280 {
        cap.min(4)
    } else {
        cap
    }
}

/// One node's replacement: the same five pointers, the same `rows/n/k`
/// scalars, and the phase-3 kernel's `rows_per_block` appended.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct GemvPatch {
    pub args: Vec<Vec<u8>>,
    pub grid: [u64; 3],
    pub block: [u64; 3],
    pub shared: u32,
}

/// Whether a catalog function is the frozen DSV41 FP8 GEMV ABI.
pub(crate) fn is_gemv(function: &str) -> bool {
    function == "dsv41_fp8_gemv_kernel"
}

/// Patch one node, or `None` when its catalog widths/arguments are not the
/// frozen ABI. A `None` anywhere makes the whole plan `None`: a graph with
/// half its GEMVs on the package kernel and half on the phase-3 kernel is a
/// kernel mix the cache key does not describe.
pub(crate) fn patched_gemv(node: &NodeView<'_>) -> Option<GemvPatch> {
    const PTRS: usize = 5;
    const TOTAL: usize = 8;
    if node.args.len() != TOTAL
        || node.kinds.len() != TOTAL
        || !node.kinds[..PTRS].iter().all(|k| *k == 8)
        || !node.kinds[PTRS..].iter().all(|k| *k == 4)
    {
        return None;
    }
    let scalar = |i: usize| -> Option<u32> {
        node.args[i]
            .as_slice()
            .try_into()
            .ok()
            .map(u32::from_le_bytes)
    };
    let rows = scalar(5)?;
    let n = scalar(6)?;
    let k = scalar(7)?;
    if rows == 0 || n == 0 || k == 0 || k % 32 != 0 {
        return None;
    }
    let rpb = rows_per_block(rows, k);
    let mut args = node.args.to_vec();
    args.push(rpb.to_le_bytes().to_vec());
    Some(GemvPatch {
        args,
        grid: [u64::from(n.div_ceil(4)), u64::from(rows.div_ceil(rpb)), 1],
        block: [128, 1, 1],
        shared: 0,
    })
}

/// All-or-nothing selection over a graph's nodes.
///
/// `None` means at least one `dsv41_fp8_gemv_kernel` node could not be
/// patched; the caller must leave every node on the package's kernel. A graph
/// with no GEMV node also returns `None` (nothing to do is not a selection).
pub(crate) fn select_gemvs(nodes: &[NodeView<'_>]) -> Option<Vec<GemvPatch>> {
    let mut patches = Vec::new();
    for node in nodes {
        match patched_gemv(node) {
            Some(p) => patches.push(p),
            None => return None,
        }
    }
    (!patches.is_empty()).then_some(patches)
}

#[cfg(test)]
mod tests;
