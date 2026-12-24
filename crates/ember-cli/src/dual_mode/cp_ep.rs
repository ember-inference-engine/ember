//! Elastic Context-Parallel Prefill & Sharded-KV Long-Context DSA Decode
//! (`CP4-EP4` & `DP2-CP2-EP4`) over existing DP4-EP4 resident weights (`Refs #2334`).
//!
//! Why `CP4-EP4` + `DP2-CP2-EP4` outperforms `DP2-TP2-EP4` on DeepSeek-V4.1
//! (40 layers = 20 encoder + 20 decoder, 64 attention heads, 384 routed experts,
//! `113,920 B / 128 tok = 890 B/tok` compressed MLA KV + DSA index):
//!
//! 1. **Zero extra weight VRAM (`0 B`):** Every DP4-EP4 rank already holds
//!    100% replicated attention (`qkv_a`, `q_b`, `wo_a`, `wo_b`, compressor,
//!    indexer), mHC, shared MLP, and `96 / 384` EP4 routed experts — avoiding
//!    the `+2.52 GiB/GPU` MXFP8 `scale_mma` repack tax of `DP2-TP2-EP4`.
//! 2. **`460×` smaller KV footprint per token (`>600×` less per-rank PCIe traffic
//!    at `C=4`) than 40-layer TP4 hidden AllReduce:**
//!    Splitting a `16,384`-token C1 chunk across 4 GPUs (`4,096` tok/GPU in
//!    Zig-Zag `2C = 8` causal-balanced sub-chunks) eliminates 40-layer BF16
//!    hidden AllReduces (`409,600 B/tok`) and exchanges only the 4 compressed
//!    MLA KV source layers (`[2, 8, 14, 20]`) + 4 decoder DSA index layers
//!    (`[24, 28, 32, 36]`) = `890 B/tok` (`10.43 MiB` P2P gather for `(3/4)`
//!    remote peers + `132 KiB` SWA-128 halos = `10.56 MiB`, `<0.41 ms` on
//!    the reference host's `27.0–28.1 GB/s` PCIe Gen4).
//! 3. **Exact `0.00%` Zig-Zag causal FLOP balance:** For any subgroup degree
//!    `C ∈ {2, 4}`, partitioning a chunk into `2C` equal sub-chunks and
//!    assigning local rank `r` the symmetric pair `(r, 2C - 1 - r)` gives every
//!    rank identical causal attention work (`(r + 0.5) + (2C - 1 - r + 0.5) = 2C`)
//!    for both cold prompts (`prefix_len == 0`) and cached continuations
//!    (`prefix_len > 0`).
//! 4. **`DP2-CP2-EP4` comes for free on `C=2` cold bursts:** Running the exact
//!    same Zig-Zag KV-gather over two disjoint 2-rank subgroups `[0, 1]` and
//!    `[2, 3]` while sharing the 4-rank EP4 MoE collective doubles `C=2`
//!    long-context prefill throughput with `0 B` extra weights and `0 B` extra
//!    EP slabs.
//! 5. **Dual post-prefill KV residency:**
//!    - [`CpKvResidency::ReplicatedForNarrowHandoff`] (`<= 128k` single-rank
//!      headroom): all-gathers `890 B/tok` pages across the CP subgroup so
//!      Narrow TP4 C1 decode begins at **`0 B` / `0 ms`** handoff cost.
//!    - [`CpKvResidency::ShardedForUltraLongDecode`] (`128k–1M` contexts
//!      exceeding one GPU's KV pool): keeps pages sharded `1 / C` per rank for
//!      **`4×` single-user GDDR7 KV capacity** and **`4×` DSA sparse-indexer
//!      scan bandwidth**, merging only `4 KiB/tok` top-512 index entries +
//!      `64 KiB/tok` `(O, LSE)` attention outputs (`~2.4 µs` on PCIe Gen4).

// Foundation control plane and P2P executor for follow-up recipe exports and
// `rank_group` / `dp_ep_wave` integration (Refs #2334); checked strictly under `test`.
#![cfg_attr(not(test), allow(dead_code))]

use std::collections::{BTreeMap, BTreeSet};

use anyhow::{bail, ensure, Context, Result};
use serde_json::{Map, Value};

use super::transfer::{
    coalesce_peer_page_copies, PeerCopyBackend, PeerMemoryTable, ResolvedPageCopy,
};
use super::{
    DEFAULT_MIN_FREE_PAGES_PER_PEER, DEFAULT_PAGE_BYTES, DEFAULT_PAGE_TOKENS,
    MEASURED_PCIE_GEN4_PEER_GB_S,
};

/// DeepSeek-V4.1 total transformer layers (`20` encoder + `20` decoder).
pub(crate) const DSV41_TOTAL_LAYERS: usize = 40;
/// DeepSeek-V4.1 encoder layers (`0..20`).
pub(crate) const DSV41_ENCODER_LAYERS: usize = 20;
/// DeepSeek-V4.1 compressed-MLA encoder KV source layers (`ratio = 2`).
pub(crate) const DSV41_ENCODER_KV_SOURCE_LAYERS: [usize; 3] = [2, 8, 14];
/// DeepSeek-V4.1 YOCO boundary KV source layer (`ratio = 1`).
pub(crate) const DSV41_YOCO_BOUNDARY_LAYER: usize = 20;
/// DeepSeek-V4.1 decoder DSA sparse-index source layers.
pub(crate) const DSV41_DECODER_INDEX_LAYERS: [usize; 4] = [24, 28, 32, 36];
/// DeepSeek-V4.1 sliding-window attention halo width on layers `0..1` (tokens).
pub(crate) const DSV41_SWA_HALO_TOKENS: usize = 128;
/// Compressed MLA + DSA KV bytes per token across all 8 planes (`113,920 / 128`).
pub(crate) const DSV41_KV_BYTES_PER_TOKEN: usize = DEFAULT_PAGE_BYTES / DEFAULT_PAGE_TOKENS;
/// Encoder-only compressed MLA KV + index bytes per token (`3 × 178 B`).
pub(crate) const DSV41_ENCODER_KV_BYTES_PER_TOKEN: usize = 534;
/// SWA-128 per-boundary halo payload (`128 × 528 B`).
pub(crate) const DSV41_SWA_HALO_BYTES_PER_BOUNDARY: usize = DSV41_SWA_HALO_TOKENS * 528;
/// 40-layer BF16 TP4 hidden AllReduce payload per token (`40 × 5,120 × 2 B`).
pub(crate) const DSV41_TP4_HIDDEN_AR_BYTES_PER_TOKEN: usize = DSV41_TOTAL_LAYERS * 5_120 * 2;
/// EP4 MoE MXFP4 dispatch payload per routed token (`up-flashinfer-lil#307`).
pub(crate) const DSV41_EP_MXFP4_DISPATCH_BYTES_PER_TOKEN: usize = 2_752;
/// EP4 MoE MXFP8 combine payload per routed token (`up-hyperflare-recipes#187`).
pub(crate) const DSV41_EP_MXFP8_COMBINE_BYTES_PER_TOKEN: usize = 5_328;
/// Expected unique remote peers per token on EP4 with `top_k = 6`:
/// `3 * (1 - (3/4)^6) = 2.466064453125`.
pub(crate) const DSV41_EP4_TOPK6_REMOTE_PEERS: f64 = 2.466_064_453_125;
/// Per-token top-512 `(score: f32, page_id: u32)` DSA sparse-index merge payload.
pub(crate) const DSV41_SHARDED_DSA_TOPK_MERGE_BYTES_PER_TOKEN: usize = 512 * 8;
/// Per-token `(O, LSE)` attention merge payload across CP ranks during sharded-KV decode.
pub(crate) const DSV41_SHARDED_OLSE_MERGE_BYTES_PER_TOKEN: usize = 65_536;

/// Default minimum uncached token span to engage `CP4-EP4` on a single cold prompt.
pub(crate) const DEFAULT_MIN_CP4_UNCACHED_TOKENS: usize = 4_096;
/// Default minimum uncached token span per prompt to engage `DP2-CP2-EP4` on 2 cold prompts.
pub(crate) const DEFAULT_MIN_CP2_UNCACHED_TOKENS: usize = 2_048;
/// Default context length threshold above which `CP4-EP4` prefers sharded-KV decode
/// when single-rank KV headroom is tight (`128k` tokens).
pub(crate) const DEFAULT_SHARDED_KV_MIN_CONTEXT_TOKENS: usize = 131_072;

/// Additive signed-manifest contract for Context-Parallel (`CP4-EP4` / `DP2-CP2-EP4`)
/// graphs embedded inside a DP4-EP4 package (`0 B` extra weight VRAM).
///
/// Manifest keys (`ParameterScope.DEPLOYMENT`) are locked 1:1 with the cross-repo
/// recipe/runtime contract (`david/ember#2334` `c133384` §3):
/// - `dp_ep_cp_prefill: bool` (opt-in `--dp-ep-cp-prefill`)
/// - `ep_cp_prefill_max_tokens: int` (max total CP chunk tokens at max group size,
///   e.g. `16384` for `CP4` → `4096` local tokens/rank, `8192` total for `DP2-CP2`)
/// - `dp_ep_cp_group_sizes: list[int]` (supported CP subgroup degrees, e.g. `[2, 4]`)
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CpEpContract {
    /// World size of the enclosing DP-EP fleet (typically `4`).
    pub(crate) world_size: usize,
    /// Supported CP subgroup degrees (`dp_ep_cp_group_sizes`, e.g. `[2, 4]`).
    pub(crate) group_sizes: Vec<usize>,
    /// Maximum total CP chunk tokens at the largest supported group size
    /// (`ep_cp_prefill_max_tokens`, e.g. `16384` for `CP4` → `4096`/rank).
    pub(crate) ep_cp_prefill_max_tokens: usize,
    /// KV page width in tokens (`128` for DSV41 ABI-6).
    pub(crate) page_tokens: usize,
    /// Whether `2C` Zig-Zag causal sub-chunking is active.
    pub(crate) zigzag: bool,
    /// Whether Phase-2 sharded-KV ultra-long DSA decode graphs (`cp{C}_decode*`) are exported.
    pub(crate) sharded_kv_decode: bool,
    /// Context length above which sharded-KV decode is preferred when single-rank
    /// headroom is constrained.
    pub(crate) sharded_kv_min_context_tokens: usize,
}

impl CpEpContract {
    /// Standard 4-GPU DeepSeek-V4.1 contract supporting both `CP4-EP4` (`16384` total)
    /// and `DP2-CP2-EP4` (`8192` total per 2-rank pair = `4096` local tokens/rank).
    #[must_use]
    pub(crate) fn dsv41_four_gpu() -> Self {
        Self {
            world_size: 4,
            group_sizes: vec![2, 4],
            ep_cp_prefill_max_tokens: 16_384,
            page_tokens: DEFAULT_PAGE_TOKENS,
            zigzag: true,
            sharded_kv_decode: true,
            sharded_kv_min_context_tokens: DEFAULT_SHARDED_KV_MIN_CONTEXT_TOKENS,
        }
    }

    /// Largest declared CP subgroup degree (e.g. `4` for `[2, 4]`).
    #[must_use]
    pub(crate) fn max_group_size(&self) -> usize {
        self.group_sizes.iter().copied().max().unwrap_or(0)
    }

    /// Maximum local tokens executed per rank per CP prefill chunk
    /// (`ep_cp_prefill_max_tokens / max_group_size`, e.g. `16384 / 4 = 4096`).
    #[must_use]
    pub(crate) fn max_local_tokens_per_rank(&self) -> usize {
        let max_g = self.max_group_size().max(1);
        self.ep_cp_prefill_max_tokens / max_g
    }

    /// Maximum total CP chunk tokens for subgroup degree `cp_degree`
    /// (`cp4_prefill16384` -> `16384`; `cp2_prefill8192` -> `8192`).
    #[must_use]
    pub(crate) fn max_total_tokens_for_group(&self, cp_degree: usize) -> usize {
        self.max_local_tokens_per_rank()
            .saturating_mul(cp_degree)
            .min(self.ep_cp_prefill_max_tokens)
    }

    /// Validate all structural invariants fail-closed.
    pub(crate) fn validate(&self) -> Result<()> {
        ensure!(
            self.world_size >= 2 && self.world_size.is_power_of_two(),
            "cp_ep world_size must be a power of two >= 2, got {}",
            self.world_size
        );
        ensure!(
            !self.group_sizes.is_empty(),
            "dp_ep_cp_group_sizes must declare at least one CP subgroup degree"
        );
        let mut seen_pow2_mask = 0u64;
        for &deg in &self.group_sizes {
            ensure!(
                deg >= 2
                    && deg <= self.world_size
                    && deg.is_power_of_two()
                    && self.world_size.is_multiple_of(deg),
                "dp_ep_cp_group_sizes degree {deg} must be a power-of-two divisor of world_size {}",
                self.world_size
            );
            let bit = 1u64 << deg.trailing_zeros();
            ensure!(
                (seen_pow2_mask & bit) == 0,
                "dp_ep_cp_group_sizes contains duplicate degree {deg}"
            );
            seen_pow2_mask |= bit;
        }
        ensure!(
            self.page_tokens > 0 && self.page_tokens.is_power_of_two(),
            "cp_ep page_tokens must be a power of two > 0, got {}",
            self.page_tokens
        );
        let max_g = self.max_group_size();
        let group_page_unit = max_g
            .checked_mul(self.page_tokens)
            .context("cp_ep max_group_size * page_tokens overflows usize")?;
        ensure!(
            self.ep_cp_prefill_max_tokens >= group_page_unit
                && self
                    .ep_cp_prefill_max_tokens
                    .is_multiple_of(group_page_unit),
            "ep_cp_prefill_max_tokens ({}) must be a positive multiple of max_group_size ({max_g}) * page_tokens ({})",
            self.ep_cp_prefill_max_tokens,
            self.page_tokens
        );
        let local_max = self.max_local_tokens_per_rank();
        // Zig-Zag splits each rank's local slice into 2 halves (`half_a` and `half_b`),
        // so `local_max` must fit at least 2 whole pages when Zig-Zag is on.
        if self.zigzag {
            let min_zigzag_local = self
                .page_tokens
                .checked_mul(2)
                .context("cp_ep page_tokens * 2 overflows usize")?;
            ensure!(
                local_max >= min_zigzag_local
                    && (local_max / self.page_tokens).is_multiple_of(2),
                "cp_ep zigzag requires per-rank local tokens ({local_max}) to be an even number of pages (page_tokens={})",
                self.page_tokens
            );
        }
        Ok(())
    }

    #[must_use]
    pub(crate) fn supports_degree(&self, cp_degree: usize) -> bool {
        self.group_sizes.contains(&cp_degree)
    }

    /// Serialize into additive JSON fields locked 1:1 with `c133384` §3.
    #[must_use]
    pub(crate) fn to_manifest_json(&self) -> Value {
        let mut obj = Map::new();
        obj.insert("dp_ep_cp_prefill".into(), Value::Bool(true));
        obj.insert(
            "ep_cp_prefill_max_tokens".into(),
            Value::from(self.ep_cp_prefill_max_tokens as u64),
        );
        obj.insert(
            "dp_ep_cp_group_sizes".into(),
            Value::Array(
                self.group_sizes
                    .iter()
                    .map(|&d| Value::from(d as u64))
                    .collect(),
            ),
        );
        if self.page_tokens != DEFAULT_PAGE_TOKENS {
            obj.insert(
                "cp_page_tokens".into(),
                Value::from(self.page_tokens as u64),
            );
        }
        if !self.zigzag {
            obj.insert("dp_ep_cp_zigzag".into(), Value::Bool(false));
        }
        if self.sharded_kv_decode {
            obj.insert("dp_ep_cp_sharded_kv_decode".into(), Value::Bool(true));
            if self.sharded_kv_min_context_tokens != DEFAULT_SHARDED_KV_MIN_CONTEXT_TOKENS {
                obj.insert(
                    "dp_ep_cp_sharded_kv_min_context_tokens".into(),
                    Value::from(self.sharded_kv_min_context_tokens as u64),
                );
            }
        }
        Value::Object(obj)
    }

    /// Parse optional additive CP-EP contract fields from a manifest parallelism object.
    ///
    /// Returns `Ok(None)` when `dp_ep_cp_prefill` is absent or `false` (legacy packages),
    /// and fails closed on malformed or inconsistent fields when enabled.
    pub(crate) fn from_manifest_json(
        obj: &Map<String, Value>,
        world_size: usize,
    ) -> Result<Option<Self>> {
        let enabled = match obj.get("dp_ep_cp_prefill") {
            None | Some(Value::Null) => false,
            Some(Value::Bool(b)) => *b,
            Some(_) => bail!("dp_ep_cp_prefill must be a boolean"),
        };
        if !enabled {
            for forbidden in [
                "dp_ep_cp_group_sizes",
                "ep_cp_prefill_max_tokens",
                "dp_ep_cp_sharded_kv_decode",
            ] {
                if let Some(v) = obj.get(forbidden) {
                    if !v.is_null() && v.as_bool() != Some(false) && v.as_u64() != Some(0) {
                        bail!("{forbidden} requires dp_ep_cp_prefill = true");
                    }
                }
            }
            return Ok(None);
        }

        let group_sizes = match obj.get("dp_ep_cp_group_sizes") {
            Some(Value::Array(items)) => {
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    let raw = item
                        .as_u64()
                        .context("dp_ep_cp_group_sizes elements must be non-negative integers")?;
                    out.push(
                        usize::try_from(raw)
                            .context("dp_ep_cp_group_sizes entry overflows usize")?,
                    );
                }
                out
            }
            _ => bail!("dp_ep_cp_group_sizes must be a non-empty array of integers"),
        };
        let parse_usize = |key: &str, default: Option<usize>| -> Result<usize> {
            match obj.get(key) {
                None | Some(Value::Null) => default
                    .with_context(|| format!("{key} is required when dp_ep_cp_prefill = true")),
                Some(Value::Number(n)) => {
                    let raw = n
                        .as_u64()
                        .with_context(|| format!("{key} must be a non-negative integer"))?;
                    usize::try_from(raw).with_context(|| format!("{key} overflows usize"))
                }
                Some(_) => bail!("{key} must be a non-negative integer"),
            }
        };
        let parse_bool = |key: &str, default: bool| -> Result<bool> {
            match obj.get(key) {
                None | Some(Value::Null) => Ok(default),
                Some(Value::Bool(b)) => Ok(*b),
                Some(_) => bail!("{key} must be a boolean"),
            }
        };

        let contract = Self {
            world_size,
            group_sizes,
            ep_cp_prefill_max_tokens: parse_usize("ep_cp_prefill_max_tokens", None)?,
            page_tokens: parse_usize("cp_page_tokens", Some(DEFAULT_PAGE_TOKENS))?,
            zigzag: parse_bool("dp_ep_cp_zigzag", true)?,
            sharded_kv_decode: parse_bool("dp_ep_cp_sharded_kv_decode", false)?,
            sharded_kv_min_context_tokens: parse_usize(
                "dp_ep_cp_sharded_kv_min_context_tokens",
                Some(DEFAULT_SHARDED_KV_MIN_CONTEXT_TOKENS),
            )?,
        };
        contract.validate()?;
        Ok(Some(contract))
    }
}

/// Kind of CP-EP graph exported on top of resident DP4-EP4 weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CpGraphKind {
    /// Non-terminal 20-layer encoder chunk (`cp{C}_prefill{T}[-no-mtp]`, `sample=false`).
    EncoderPrefill,
    /// Terminal 40-layer prefill chunk (`cp4_terminal_prefill{T}[-no-mtp]`, `sample=true`).
    TerminalPrefill,
    /// Sharded-KV ultra-long DSA decode step (`cp{C}_decode{B}[-no-mtp]`).
    ShardedKvDecode,
}

/// Parsed CP-EP graph contract descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CpGraphSpec {
    pub(crate) cp_degree: usize,
    pub(crate) kind: CpGraphKind,
    /// Total CP chunk token capacity `T` across the subgroup for prefill graphs
    /// (e.g. `cp4_prefill16384` -> `capacity = 16384`, `4096` local tokens/rank;
    /// `cp2_prefill8192` -> `capacity = 8192`, `4096` local tokens/rank), or
    /// batch capacity `B` for sharded-KV decode (`cp4_decode1`).
    pub(crate) capacity: usize,
    pub(crate) no_mtp: bool,
}

impl CpGraphSpec {
    /// Local token capacity per rank for prefill graphs (`capacity / cp_degree`).
    #[must_use]
    pub(crate) const fn local_tokens_per_rank(&self) -> usize {
        match self.kind {
            CpGraphKind::EncoderPrefill | CpGraphKind::TerminalPrefill => {
                self.capacity / self.cp_degree
            }
            CpGraphKind::ShardedKvDecode => self.capacity,
        }
    }
}

/// Parse an additive CP-EP graph name (`cp4_prefill16384`, `cp2_prefill8192`,
/// `cp4_terminal_prefill2048-no-mtp`, `cp4_decode1`).
///
/// Explicitly returns `None` for all existing Wide (`prefill*`, `terminal_prefill*`,
/// `coexec_prefill*`) and Narrow (`narrow-*`) graph names so CP-EP graphs stay
/// cleanly isolated from legacy ladders.
#[must_use]
pub(crate) fn parse_cp_graph_name(name: &str) -> Option<CpGraphSpec> {
    let (stem, no_mtp) = match name.strip_suffix("-no-mtp") {
        Some(base) => (base, true),
        None => (name, false),
    };
    if let Some(capacity) = crate::prefill_policy::cp4_terminal_prefill_capacity(name) {
        return Some(CpGraphSpec {
            cp_degree: 4,
            kind: CpGraphKind::TerminalPrefill,
            capacity,
            no_mtp,
        });
    }
    let rest = stem.strip_prefix("cp")?;
    let sep = rest.find('_')?;
    let deg_str = &rest[..sep];
    if deg_str.is_empty()
        || deg_str.starts_with('0')
        || !deg_str.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let cp_degree: usize = deg_str.parse().ok()?;
    if cp_degree < 2 || !cp_degree.is_power_of_two() {
        return None;
    }
    let tail = &rest[sep + 1..];
    let (kind, cap_str) = if let Some(c) = tail.strip_prefix("prefill") {
        (CpGraphKind::EncoderPrefill, c)
    } else if let Some(c) = tail.strip_prefix("decode") {
        (CpGraphKind::ShardedKvDecode, c)
    } else {
        return None;
    };
    if cap_str.is_empty()
        || cap_str.starts_with('0')
        || !cap_str.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let capacity: usize = cap_str.parse().ok()?;
    if capacity == 0 {
        return None;
    }
    if kind == CpGraphKind::EncoderPrefill && !capacity.is_multiple_of(cp_degree.saturating_mul(2))
    {
        return None;
    }
    Some(CpGraphSpec {
        cp_degree,
        kind,
        capacity,
        no_mtp,
    })
}

/// SWA-128 halo boundary copy needed on layers `0..1` before local attention.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SwaHaloDependency {
    /// Physical rank supplying the preceding 128-token SWA boundary tokens.
    pub(crate) src_rank: usize,
    /// Global logical token range `[start, end)` copied as halo (`len <= 128`).
    pub(crate) logical_start: usize,
    pub(crate) logical_end: usize,
    /// Local offset inside `src_rank`'s chunk where `logical_start` resides.
    pub(crate) src_local_offset: usize,
}

/// Per-rank slice inside a [`ZigZagPartition`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ZigZagRankSlice {
    /// Physical rank ID in `0..world_size`.
    pub(crate) rank: usize,
    /// Subgroup-local CP rank index in `0..cp_degree`.
    pub(crate) cp_rank: usize,
    /// Lower Zig-Zag sub-chunk index (`cp_rank`) and logical token range `[start, end)`.
    pub(crate) front_subchunk: usize,
    pub(crate) front_range: (usize, usize),
    /// Upper Zig-Zag sub-chunk index (`2 * cp_degree - 1 - cp_rank`) and logical token range.
    pub(crate) back_subchunk: usize,
    pub(crate) back_range: (usize, usize),
    /// Exact concatenated logical token positions executed on this rank (`RoPE` / `YaRN` IDs).
    pub(crate) logical_positions: Vec<u32>,
    /// Logical KV page indices owned & written by this rank during this chunk.
    pub(crate) owned_logical_pages: Vec<usize>,
    /// SWA-128 predecessor halo dependencies for `front_range` and `back_range` (if cross-rank).
    pub(crate) swa_halos: Vec<SwaHaloDependency>,
    /// Exact causal attention pair count (`sum_{t in slice} (t + 1)`) for FLOP balance audits.
    pub(crate) causal_flop_units: u128,
}

impl ZigZagRankSlice {
    #[must_use]
    pub(crate) fn local_tokens(&self) -> usize {
        self.logical_positions.len()
    }
}

/// Inline-backed sub-chunk exclusive end offsets (`2C <= 8` on stack; heap fallback for `C > 4`),
/// replacing the `chunk_len * 16 B` (`256 KiB` at 16k) `logical_to_local` table.
#[derive(Debug, Clone, PartialEq, Eq)]
enum SubchunkEnds {
    Inline { len: u8, ends: [usize; 8] },
    Heap(Vec<usize>),
}

impl SubchunkEnds {
    #[inline]
    fn as_slice(&self) -> &[usize] {
        match self {
            Self::Inline { len, ends } => &ends[..usize::from(*len)],
            Self::Heap(v) => v.as_slice(),
        }
    }
}

/// Closed-form exact sum `sum_{t = start}^{end - 1} (t + 1)` in `u128`.
#[inline]
fn causal_flops_range(start: usize, end: usize) -> u128 {
    let len = end.saturating_sub(start) as u128;
    if len == 0 {
        return 0;
    }
    // `len = end - start` and `start + end + 1` always have opposite parity,
    // so dividing the even factor by 2 first is exact and avoids overflow.
    let sum2 = (start as u128) + (end as u128) + 1;
    if len.is_multiple_of(2) {
        (len >> 1) * sum2
    } else {
        len * (sum2 >> 1)
    }
}

/// Append `[start, end)` cast to `u32` (caller verified `end - 1 <= u32::MAX`).
#[inline]
fn push_u32_range(dst: &mut Vec<u32>, start: usize, end: usize) {
    if start >= end {
        return;
    }
    if end <= u32::MAX as usize {
        dst.extend(start as u32..end as u32);
    } else {
        dst.extend(start as u32..u32::MAX);
        dst.push(u32::MAX);
    }
}

/// Iterate `pages` grouped into maximal contiguous ascending runs `(base_idx, start, len)`,
/// letting callers replace `K` separate `BTreeMap::get` searches with sequential
/// `BTreeMap::range` leaf scans while visiting every element in exact original order
/// (including `usize::MAX` without overflow).
#[inline]
fn for_each_contiguous_run<F>(pages: &[usize], mut f: F) -> Result<()>
where
    F: FnMut(usize, usize, usize) -> Result<()>,
{
    let mut i = 0usize;
    while i < pages.len() {
        let start = pages[i];
        let mut end_idx = i + 1;
        while end_idx < pages.len() {
            let prev = pages[end_idx - 1];
            if prev == usize::MAX || pages[end_idx] != prev + 1 {
                break;
            }
            // Keep `start + len <= usize::MAX` so `range(start..start + len)` never overflows.
            if pages[end_idx] == usize::MAX {
                break;
            }
            end_idx += 1;
        }
        f(i, start, end_idx - i)?;
        i = end_idx;
    }
    Ok(())
}

/// Exact `2C` Zig-Zag causal sequence partition of one logical prefill chunk
/// `[chunk_start, chunk_end)` across a CP subgroup `ranks` (`len = C ∈ {2, 4}`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ZigZagPartition {
    pub(crate) chunk_start: usize,
    pub(crate) chunk_end: usize,
    pub(crate) page_tokens: usize,
    pub(crate) subgroup_ranks: Vec<usize>,
    pub(crate) slices: Vec<ZigZagRankSlice>,
    /// Optional preceding prefix SWA-128 boundary range `[start, chunk_start)`
    /// needed on `cp_rank = 0` layers `0..1` when `chunk_start > 0` and prior
    /// prefix KV pages are sharded across ranks (`Mode B`).
    pub(crate) prefix_boundary_halo: Option<(usize, usize)>,
    /// Exclusive logical token end offsets of the `2C` sub-chunks (`64 B` inline for `C <= 4`).
    sub_ends: SubchunkEnds,
    /// Non-zero when all `2C` sub-chunks have identical token length (`O(1)` lookup).
    uniform_sub_len: usize,
    /// Exact log2 shift when `uniform_sub_len` is a power of two (`0` otherwise).
    uniform_sub_shift: u8,
}

impl ZigZagPartition {
    /// Build a Zig-Zag `2C` partition of `[chunk_start, chunk_start + chunk_len)` across
    /// `subgroup_ranks`.
    ///
    /// Guarantees:
    /// - Exact bijection between `[chunk_start, chunk_end)` and `(cp_rank, local_offset)`.
    /// - Page-aligned sub-chunks when `chunk_len` is a multiple of `2 * C * page_tokens`,
    ///   giving **exact `0.00%` causal attention FLOP skew** across all ranks in the subgroup
    ///   for any `chunk_start >= 0`.
    /// - Clean handling of smaller or unaligned terminal chunks by assigning whole pages
    ///   in Zig-Zag order and keeping any trailing partial page on its single owning outer
    ///   sub-chunk so page ownership stays disjoint (`1` owner per logical page, zero
    ///   cross-rank partial-page write races!).
    pub(crate) fn build(
        subgroup_ranks: &[usize],
        chunk_start: usize,
        chunk_len: usize,
        page_tokens: usize,
    ) -> Result<Self> {
        let cp_degree = subgroup_ranks.len();
        ensure!(
            cp_degree >= 2 && cp_degree.is_power_of_two(),
            "CP subgroup degree must be a power of two >= 2, got {cp_degree}"
        );
        ensure!(
            page_tokens > 0 && page_tokens.is_power_of_two(),
            "page_tokens must be a power of two > 0, got {page_tokens}"
        );
        ensure!(chunk_len > 0, "ZigZag chunk_len must be > 0");
        ensure!(
            chunk_start.is_multiple_of(page_tokens),
            "ZigZag chunk_start ({chunk_start}) must be page-aligned (page_tokens={page_tokens})"
        );
        let has_dup_rank = if cp_degree <= 64 {
            let mut seen_low = 0u64;
            let mut dup = false;
            for (i, &r) in subgroup_ranks.iter().enumerate() {
                if r < 64 {
                    let bit = 1u64 << r;
                    if (seen_low & bit) != 0 {
                        dup = true;
                        break;
                    }
                    seen_low |= bit;
                } else if subgroup_ranks[..i].contains(&r) {
                    dup = true;
                    break;
                }
            }
            dup
        } else {
            let uniq: BTreeSet<usize> = subgroup_ranks.iter().copied().collect();
            uniq.len() != cp_degree
        };
        ensure!(
            !has_dup_rank,
            "CP subgroup contains duplicate ranks: {subgroup_ranks:?}"
        );

        let chunk_end = chunk_start
            .checked_add(chunk_len)
            .context("chunk_start + chunk_len overflows usize")?;
        // Single upfront u32 range check replaces `chunk_len` per-token checks.
        let _ = u32::try_from(chunk_end - 1).context("position overflows u32")?;

        let first_page = chunk_start / page_tokens;
        let total_pages = chunk_len.div_ceil(page_tokens);
        let num_subchunks = cp_degree * 2;

        // Distribute `total_pages` across the `2C` sub-chunks evenly so aligned
        // multiples of `2C` pages yield exact 0% causal FLOP skew, while any
        // unaligned remainder gives each distinct CP rank at most +1 extra page
        // before any rank receives a second extra page (`max_shard_skew <= 1`
        // for every `total_pages >= 1`).
        let base_pages = total_pages / num_subchunks;
        let rem_pages = total_pages % num_subchunks;
        let back_rem = rem_pages.saturating_sub(cp_degree);

        let mut inline_ends = [0usize; 8];
        let mut inline_page_ranges = [(0usize, 0usize); 8];
        let mut heap_ends = if num_subchunks > 8 {
            Vec::with_capacity(num_subchunks)
        } else {
            Vec::new()
        };
        let mut heap_page_ranges = if num_subchunks > 8 {
            Vec::with_capacity(num_subchunks)
        } else {
            Vec::new()
        };

        // Convert closed-form per-subchunk page counts into exact `[start, end)` ranges.
        let mut cur_page = first_page;
        for idx in 0..num_subchunks {
            let extra = if idx < cp_degree {
                usize::from(idx < rem_pages)
            } else {
                usize::from(num_subchunks - 1 - idx < back_rem)
            };
            let p_start = cur_page;
            let p_end = cur_page + base_pages + extra;
            let t_end = p_end.saturating_mul(page_tokens).min(chunk_end);
            if num_subchunks <= 8 {
                inline_ends[idx] = t_end;
                inline_page_ranges[idx] = (p_start, p_end);
            } else {
                heap_ends.push(t_end);
                heap_page_ranges.push((p_start, p_end));
            }
            cur_page = p_end;
        }
        debug_assert_eq!(cur_page, first_page + total_pages);

        let sub_ends = if num_subchunks <= 8 {
            SubchunkEnds::Inline {
                len: num_subchunks as u8,
                ends: inline_ends,
            }
        } else {
            SubchunkEnds::Heap(heap_ends)
        };
        let ends_slice = sub_ends.as_slice();
        let page_ranges_slice: &[(usize, usize)] = if num_subchunks <= 8 {
            &inline_page_ranges[..num_subchunks]
        } else {
            heap_page_ranges.as_slice()
        };
        debug_assert_eq!(ends_slice.last().copied(), Some(chunk_end));

        let sub_range = |idx: usize| -> (usize, usize) {
            let start = if idx == 0 {
                chunk_start
            } else {
                ends_slice[idx - 1]
            };
            (start, ends_slice[idx])
        };

        let mut slices = Vec::with_capacity(cp_degree);
        for (cp_rank, &phys_rank) in subgroup_ranks.iter().enumerate() {
            let front_subchunk = cp_rank;
            let back_subchunk = num_subchunks - 1 - cp_rank;
            let front_range = sub_range(front_subchunk);
            let back_range = sub_range(back_subchunk);
            let front_len = front_range.1 - front_range.0;
            let back_len = back_range.1 - back_range.0;

            let mut logical_positions = Vec::with_capacity(front_len + back_len);
            push_u32_range(&mut logical_positions, front_range.0, front_range.1);
            push_u32_range(&mut logical_positions, back_range.0, back_range.1);

            let causal_flop_units = causal_flops_range(front_range.0, front_range.1)
                + causal_flops_range(back_range.0, back_range.1);

            let fp = page_ranges_slice[front_subchunk];
            let bp = page_ranges_slice[back_subchunk];
            let mut owned_logical_pages = Vec::with_capacity((fp.1 - fp.0) + (bp.1 - bp.0));
            owned_logical_pages.extend(fp.0..fp.1);
            owned_logical_pages.extend(bp.0..bp.1);

            slices.push(ZigZagRankSlice {
                rank: phys_rank,
                cp_rank,
                front_subchunk,
                front_range,
                back_subchunk,
                back_range,
                logical_positions,
                owned_logical_pages,
                swa_halos: Vec::new(),
                causal_flop_units,
            });
        }

        // Derive exact SWA-128 cross-rank boundary halos in O(C) directly over
        // sub-chunk intervals (preserving merged-span parity across the `C-1`/`C`
        // midpoint and arbitrary `page_tokens`).
        for cp_rank in 0..cp_degree {
            let front_range = slices[cp_rank].front_range;
            let back_range = slices[cp_rank].back_range;
            let mut halos: Vec<SwaHaloDependency> = Vec::new();
            for range in [front_range, back_range] {
                if range.0 >= range.1 || range.0 <= chunk_start {
                    continue;
                }
                let halo_start = range
                    .0
                    .saturating_sub(DSV41_SWA_HALO_TOKENS)
                    .max(chunk_start);
                let halo_end = range.0;
                let mut s = ends_slice.partition_point(|&e| e <= halo_start);
                while s < num_subchunks {
                    let s_start = if s == 0 {
                        chunk_start
                    } else {
                        ends_slice[s - 1]
                    };
                    if s_start >= halo_end {
                        break;
                    }
                    let s_end = ends_slice[s];
                    if s_start < s_end {
                        let seg_start = halo_start.max(s_start);
                        let seg_end = halo_end.min(s_end);
                        if seg_start < seg_end {
                            let src_cp = if s < cp_degree {
                                s
                            } else {
                                num_subchunks - 1 - s
                            };
                            if src_cp != cp_rank {
                                let src_rank = subgroup_ranks[src_cp];
                                if let Some(last) = halos.last_mut().filter(|h| {
                                    h.src_rank == src_rank && h.logical_end == seg_start
                                }) {
                                    last.logical_end = seg_end;
                                } else {
                                    let src_local_offset = if s < cp_degree {
                                        seg_start - s_start
                                    } else {
                                        let src_front = slices[src_cp].front_range;
                                        (src_front.1 - src_front.0) + (seg_start - s_start)
                                    };
                                    halos.push(SwaHaloDependency {
                                        src_rank,
                                        logical_start: seg_start,
                                        logical_end: seg_end,
                                        src_local_offset,
                                    });
                                }
                            }
                        }
                    }
                    s += 1;
                }
            }
            slices[cp_rank].swa_halos = halos;
        }

        let uniform_sub_len = if rem_pages == 0
            && base_pages > 0
            && chunk_len == total_pages.saturating_mul(page_tokens)
        {
            base_pages * page_tokens
        } else {
            0
        };
        let uniform_sub_shift = if uniform_sub_len > 0 && uniform_sub_len.is_power_of_two() {
            uniform_sub_len.trailing_zeros() as u8
        } else {
            u8::MAX
        };

        let prefix_boundary_halo = if chunk_start > 0 {
            Some((
                chunk_start.saturating_sub(DSV41_SWA_HALO_TOKENS),
                chunk_start,
            ))
        } else {
            None
        };

        Ok(Self {
            chunk_start,
            chunk_end,
            page_tokens,
            subgroup_ranks: subgroup_ranks.to_vec(),
            slices,
            prefix_boundary_halo,
            sub_ends,
            uniform_sub_len,
            uniform_sub_shift,
        })
    }

    /// Map a logical token position `pos ∈ [chunk_start, chunk_end)` to `(phys_rank, local_idx)`.
    #[inline]
    #[must_use]
    pub(crate) fn logical_to_local(&self, pos: usize) -> Option<(usize, usize)> {
        if pos < self.chunk_start || pos >= self.chunk_end {
            return None;
        }
        let cp_degree = self.subgroup_ranks.len();
        let num_subchunks = cp_degree * 2;
        if self.uniform_sub_len != 0 {
            let rel = pos - self.chunk_start;
            let (s, in_sub) = if self.uniform_sub_shift != u8::MAX {
                let s = rel >> self.uniform_sub_shift;
                let in_sub = rel & (self.uniform_sub_len - 1);
                (s, in_sub)
            } else {
                let s = rel / self.uniform_sub_len;
                let in_sub = rel - s * self.uniform_sub_len;
                (s, in_sub)
            };
            let (cp_rank, local_idx) = if s < cp_degree {
                (s, in_sub)
            } else {
                (num_subchunks - 1 - s, self.uniform_sub_len + in_sub)
            };
            return Some((self.subgroup_ranks[cp_rank], local_idx));
        }

        let ends = self.sub_ends.as_slice();
        let s = if ends.len() <= 8 {
            let mut idx = 0usize;
            while idx < ends.len() && ends[idx] <= pos {
                idx += 1;
            }
            idx
        } else {
            ends.partition_point(|&e| e <= pos)
        };
        let sub_start = if s == 0 {
            self.chunk_start
        } else {
            ends[s - 1]
        };
        let in_sub = pos - sub_start;
        let (cp_rank, local_idx) = if s < cp_degree {
            (s, in_sub)
        } else {
            let cp_rank = num_subchunks - 1 - s;
            let front = self.slices[cp_rank].front_range;
            (cp_rank, (front.1 - front.0) + in_sub)
        };
        Some((self.subgroup_ranks[cp_rank], local_idx))
    }

    /// Map `(phys_rank, local_idx)` back to its exact global logical token position.
    #[must_use]
    pub(crate) fn local_to_logical(&self, phys_rank: usize, local_idx: usize) -> Option<usize> {
        let slice = self.slices.iter().find(|s| s.rank == phys_rank)?;
        slice.logical_positions.get(local_idx).map(|&p| p as usize)
    }

    /// Causal attention FLOP imbalance ratio `(max - min) / mean` across ranks in the subgroup.
    /// Returns `0.0` for every aligned multiple of `2 * C * page_tokens`.
    #[must_use]
    pub(crate) fn causal_flop_skew_ratio(&self) -> f64 {
        if self.slices.is_empty() {
            return 0.0;
        }
        let mut min_f = u128::MAX;
        let mut max_f = 0u128;
        let mut sum_f = 0u128;
        for s in &self.slices {
            min_f = min_f.min(s.causal_flop_units);
            max_f = max_f.max(s.causal_flop_units);
            sum_f += s.causal_flop_units;
        }
        if sum_f == 0 {
            return 0.0;
        }
        let mean = sum_f as f64 / self.slices.len() as f64;
        (max_f - min_f) as f64 / mean
    }

    /// Build the exact per-destination P2P KV page all-gather copy list needed to
    /// replicate every rank's newly written `owned_logical_pages` onto all `C - 1`
    /// peers in this CP subgroup (`Mode A`: zero-copy Narrow TP4 handoff).
    ///
    /// `rank_page_tables[phys_rank]` maps `logical_page -> phys_page_id` on `phys_rank`.
    pub(crate) fn plan_kv_allgather_copies(
        &self,
        lane_id: u64,
        rank_page_tables: &BTreeMap<usize, BTreeMap<usize, u32>>,
    ) -> Result<Vec<ResolvedPageCopy>> {
        let peers = self.subgroup_ranks.len().saturating_sub(1);
        let total_owned: usize = self
            .slices
            .iter()
            .map(|s| s.owned_logical_pages.len())
            .sum();
        let mut copies = Vec::with_capacity(total_owned.saturating_mul(peers));
        let mut src_phys_cache: Vec<u32> = Vec::new();
        for src_slice in &self.slices {
            let src_table = rank_page_tables.get(&src_slice.rank).with_context(|| {
                format!("missing page table for CP source rank {}", src_slice.rank)
            })?;
            let owned = &src_slice.owned_logical_pages;
            src_phys_cache.clear();
            let mut src_cached = false;
            for &dst_rank in &self.subgroup_ranks {
                if dst_rank == src_slice.rank {
                    continue;
                }
                let dst_table = rank_page_tables
                    .get(&dst_rank)
                    .with_context(|| format!("missing page table for CP dest rank {dst_rank}"))?;
                if !src_cached {
                    if peers > 1 {
                        src_phys_cache.reserve(owned.len());
                    }
                    for_each_contiguous_run(owned, |_, run_start, run_len| {
                        if run_len == 1 {
                            let lp = run_start;
                            let &src_page_id = src_table.get(&lp).with_context(|| {
                                format!(
                                    "CP source rank {} missing logical page {lp}",
                                    src_slice.rank
                                )
                            })?;
                            let &dst_page_id = dst_table.get(&lp).with_context(|| {
                                format!("CP dest rank {dst_rank} missing logical page {lp}")
                            })?;
                            if peers > 1 {
                                src_phys_cache.push(src_page_id);
                            }
                            copies.push(ResolvedPageCopy {
                                lane_id,
                                src_rank: src_slice.rank,
                                dst_rank,
                                block_index: lp,
                                src_page_id,
                                dst_page_id,
                            });
                            return Ok(());
                        }
                        let run_end = run_start + run_len;
                        let mut src_iter = src_table.range(run_start..run_end);
                        let mut dst_iter = dst_table.range(run_start..run_end);
                        for lp in run_start..run_end {
                            let src_page_id = match src_iter.next() {
                                Some((&k, &pid)) if k == lp => pid,
                                _ => bail!(
                                    "CP source rank {} missing logical page {lp}",
                                    src_slice.rank
                                ),
                            };
                            let dst_page_id = match dst_iter.next() {
                                Some((&k, &pid)) if k == lp => pid,
                                _ => bail!("CP dest rank {dst_rank} missing logical page {lp}"),
                            };
                            if peers > 1 {
                                src_phys_cache.push(src_page_id);
                            }
                            copies.push(ResolvedPageCopy {
                                lane_id,
                                src_rank: src_slice.rank,
                                dst_rank,
                                block_index: lp,
                                src_page_id,
                                dst_page_id,
                            });
                        }
                        Ok(())
                    })?;
                    src_cached = true;
                } else {
                    for_each_contiguous_run(owned, |base_idx, run_start, run_len| {
                        if run_len == 1 {
                            let lp = run_start;
                            let &dst_page_id = dst_table.get(&lp).with_context(|| {
                                format!("CP dest rank {dst_rank} missing logical page {lp}")
                            })?;
                            copies.push(ResolvedPageCopy {
                                lane_id,
                                src_rank: src_slice.rank,
                                dst_rank,
                                block_index: lp,
                                src_page_id: src_phys_cache[base_idx],
                                dst_page_id,
                            });
                            return Ok(());
                        }
                        let run_end = run_start + run_len;
                        let mut dst_iter = dst_table.range(run_start..run_end);
                        for (off, lp) in (run_start..run_end).enumerate() {
                            let dst_page_id = match dst_iter.next() {
                                Some((&k, &pid)) if k == lp => pid,
                                _ => bail!("CP dest rank {dst_rank} missing logical page {lp}"),
                            };
                            copies.push(ResolvedPageCopy {
                                lane_id,
                                src_rank: src_slice.rank,
                                dst_rank,
                                block_index: lp,
                                src_page_id: src_phys_cache[base_idx + off],
                                dst_page_id,
                            });
                        }
                        Ok(())
                    })?;
                }
            }
        }
        Ok(copies)
    }
}

/// Receipt from executing one rank's incoming P2P KV all-gather for a CP subgroup.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct CpKvGatherReceipt {
    pub(crate) dst_rank: usize,
    pub(crate) pages_received: usize,
    pub(crate) coalesced_ops: usize,
    pub(crate) bytes_transferred: usize,
}

/// Execute `dst_rank`'s incoming coalesced P2P KV all-gather across all 8 MLA planes
/// using [`coalesce_peer_page_copies`] and [`PeerCopyBackend`].
pub(crate) fn execute_cp_kv_allgather_for_rank<B: PeerCopyBackend + ?Sized>(
    dst_rank: usize,
    all_copies: &[ResolvedPageCopy],
    memory: &PeerMemoryTable,
    stream: u64,
    backend: &B,
) -> Result<CpKvGatherReceipt> {
    let incoming_count = all_copies.iter().filter(|c| c.dst_rank == dst_rank).count();
    if incoming_count == 0 {
        return Ok(CpKvGatherReceipt {
            dst_rank,
            ..Default::default()
        });
    }
    let mut incoming = Vec::with_capacity(incoming_count);
    for c in all_copies {
        if c.dst_rank == dst_rank {
            incoming.push(*c);
        }
    }
    let ops = coalesce_peer_page_copies(&incoming, memory)?;
    let mut bytes_transferred = 0usize;
    for op in &ops {
        backend.copy_peer_async(
            dst_rank, stream, op.dst_va, op.dst_ctx, op.src_va, op.src_ctx, op.bytes,
        )?;
        bytes_transferred = bytes_transferred.saturating_add(op.bytes);
    }
    backend.stream_sync(dst_rank, stream)?;
    Ok(CpKvGatherReceipt {
        dst_rank,
        pages_received: incoming.len(),
        coalesced_ops: ops.len(),
        bytes_transferred,
    })
}

/// Post-prefill KV residency strategy for a CP-EP prefill trajectory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CpKvResidency {
    /// All-gather `890 B/tok` KV pages across the CP subgroup so every rank holds
    /// 100% of KV pages → **`0 B` / `0 ms` handoff to Narrow TP4 C1 decode**.
    ReplicatedForNarrowHandoff,
    /// Keep KV pages sharded `1 / C` across ranks (`4×` single-user GDDR7 KV
    /// capacity for `128k–1M` contexts + `4×` sparse DSA indexer scan BW).
    ShardedForUltraLongDecode,
}

/// Maximum logical page index stored in [`ShardedKvPageMap`]'s compact flat
/// `Vec<ShardedPageSlot>` (`65,536` pages = `8.38M` tokens at 128 tok/page,
/// `512 KiB` max); larger synthetic page IDs spill to `sparse_entries`.
const DENSE_SHARDED_PAGE_LIMIT: usize = 65_536;
const VACANT_RANK_IDX: u32 = u32::MAX;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ShardedPageSlot {
    rank_idx: u32,
    phys_page_id: u32,
}

impl ShardedPageSlot {
    const VACANT: Self = Self {
        rank_idx: VACANT_RANK_IDX,
        phys_page_id: 0,
    };
}

/// Zero-alloc duplicate detector for intra-partition page staging (`<= 512`
/// contiguous pages = 64k tokens on stack, flat bitset up to 64k pages,
/// `BTreeSet` fallback for huge sparse spans).
enum PartitionDupSet {
    Inline { base: usize, bits: [u64; 8] },
    Dense { base: usize, bits: Vec<u64> },
    Sparse(BTreeSet<usize>),
}

impl PartitionDupSet {
    fn for_span(min_lp: usize, max_lp: usize) -> Self {
        let span = max_lp - min_lp;
        if span < 512 {
            Self::Inline {
                base: min_lp,
                bits: [0u64; 8],
            }
        } else if span < DENSE_SHARDED_PAGE_LIMIT {
            Self::Dense {
                base: min_lp,
                bits: vec![0u64; (span >> 6) + 1],
            }
        } else {
            Self::Sparse(BTreeSet::new())
        }
    }

    #[inline]
    fn insert(&mut self, lp: usize) -> bool {
        match self {
            Self::Inline { base, bits } => {
                let off = lp - *base;
                let word = &mut bits[off >> 6];
                let mask = 1u64 << (off & 63);
                if (*word & mask) != 0 {
                    return false;
                }
                *word |= mask;
                true
            }
            Self::Dense { base, bits } => {
                let off = lp - *base;
                let word = &mut bits[off >> 6];
                let mask = 1u64 << (off & 63);
                if (*word & mask) != 0 {
                    return false;
                }
                *word |= mask;
                true
            }
            Self::Sparse(set) => set.insert(lp),
        }
    }
}

/// Inline-backed staging buffer (`<= 128` pages = 16k chunk on stack with 0 heap allocs).
enum StagedPages {
    Inline {
        len: usize,
        buf: [(usize, u32, u32); 128],
    },
    Heap(Vec<(usize, u32, u32)>),
}

impl StagedPages {
    fn with_capacity(cap: usize) -> Self {
        if cap <= 128 {
            Self::Inline {
                len: 0,
                buf: [(0, 0, 0); 128],
            }
        } else {
            Self::Heap(Vec::with_capacity(cap))
        }
    }

    #[inline]
    fn push(&mut self, entry: (usize, u32, u32)) {
        match self {
            Self::Inline { len, buf } => {
                buf[*len] = entry;
                *len += 1;
            }
            Self::Heap(v) => v.push(entry),
        }
    }

    #[inline]
    fn as_slice(&self) -> &[(usize, u32, u32)] {
        match self {
            Self::Inline { len, buf } => &buf[..*len],
            Self::Heap(v) => v.as_slice(),
        }
    }
}

/// Exact logical-page -> `(owner_rank, phys_page_id)` router for sharded-KV
/// ultra-long (`128k–1M`) DSA decode.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ShardedKvPageMap {
    pub(crate) lane_id: u64,
    pub(crate) subgroup_ranks: Vec<usize>,
    pub(crate) page_tokens: usize,
    /// Sorted physical rank IDs for O(1) index lookup & deterministic lowest-rank tie-break.
    sorted_ranks: Vec<usize>,
    /// Contiguous per-rank page counts aligned 1:1 with `sorted_ranks`.
    sorted_counts: Vec<usize>,
    /// Compact 8 B/page flat table for `logical_page < DENSE_SHARDED_PAGE_LIMIT`.
    dense_entries: Vec<ShardedPageSlot>,
    /// Sparse overflow for huge synthetic `logical_page >= DENSE_SHARDED_PAGE_LIMIT`.
    sparse_entries: BTreeMap<usize, (u32, u32)>,
    /// Exact total number of registered logical pages.
    total_entries: usize,
    /// Per-rank owned page count map kept in sync with `sorted_counts`.
    per_rank_counts: BTreeMap<usize, usize>,
}

impl ShardedKvPageMap {
    /// Construct an empty sharded KV map for `subgroup_ranks`.
    pub(crate) fn new(lane_id: u64, subgroup_ranks: &[usize], page_tokens: usize) -> Result<Self> {
        ensure!(
            subgroup_ranks.len() >= 2 && subgroup_ranks.len().is_power_of_two(),
            "ShardedKvPageMap subgroup size must be power of two >= 2"
        );
        let mut per_rank_counts = BTreeMap::new();
        for &r in subgroup_ranks {
            ensure!(
                per_rank_counts.insert(r, 0).is_none(),
                "duplicate rank {r} in ShardedKvPageMap"
            );
        }
        let sorted_ranks: Vec<usize> = per_rank_counts.keys().copied().collect();
        let sorted_counts = vec![0usize; sorted_ranks.len()];
        Ok(Self {
            lane_id,
            subgroup_ranks: subgroup_ranks.to_vec(),
            page_tokens: page_tokens.max(1),
            sorted_ranks,
            sorted_counts,
            dense_entries: Vec::new(),
            sparse_entries: BTreeMap::new(),
            total_entries: 0,
            per_rank_counts,
        })
    }

    #[inline]
    fn rank_idx_of(&self, rank: usize) -> Option<u32> {
        if self.sorted_ranks.len() <= 8 {
            for (i, &r) in self.sorted_ranks.iter().enumerate() {
                if r == rank {
                    return Some(i as u32);
                }
            }
            None
        } else {
            self.sorted_ranks
                .binary_search(&rank)
                .ok()
                .map(|i| i as u32)
        }
    }

    #[inline]
    fn contains_page(&self, logical_page: usize) -> bool {
        if logical_page < self.dense_entries.len() {
            self.dense_entries[logical_page].rank_idx != VACANT_RANK_IDX
        } else if self.sparse_entries.is_empty() {
            false
        } else {
            self.sparse_entries.contains_key(&logical_page)
        }
    }

    /// Record every rank's `owned_logical_pages` from a completed [`ZigZagPartition`].
    ///
    /// Atomically validates all ranks, page-table lookups, and duplicate logical
    /// pages before mutating entries or `per_rank_counts` so any error leaves
    /// the map unchanged.
    pub(crate) fn register_partition(
        &mut self,
        partition: &ZigZagPartition,
        rank_page_tables: &BTreeMap<usize, BTreeMap<usize, u32>>,
    ) -> Result<()> {
        let mut total_new = 0usize;
        let mut min_lp = usize::MAX;
        let mut max_lp = 0usize;
        for slice in &partition.slices {
            total_new += slice.owned_logical_pages.len();
            for &lp in &slice.owned_logical_pages {
                min_lp = min_lp.min(lp);
                max_lp = max_lp.max(lp);
            }
        }
        let mut staged = StagedPages::with_capacity(total_new);
        let mut staged_pages = if total_new > 1 {
            Some(PartitionDupSet::for_span(min_lp, max_lp))
        } else {
            None
        };
        let mut max_dense_lp: Option<usize> = None;
        let num_ranks = self.sorted_ranks.len();
        let mut inline_deltas = [0usize; 8];
        let mut heap_deltas = if num_ranks > 8 {
            vec![0usize; num_ranks]
        } else {
            Vec::new()
        };
        let deltas: &mut [usize] = if num_ranks <= 8 {
            &mut inline_deltas[..num_ranks]
        } else {
            heap_deltas.as_mut_slice()
        };

        for slice in &partition.slices {
            let rank_idx = self.rank_idx_of(slice.rank).with_context(|| {
                format!(
                    "partition rank {} not in ShardedKvPageMap {:?}",
                    slice.rank, self.subgroup_ranks
                )
            })?;
            let tbl = rank_page_tables
                .get(&slice.rank)
                .with_context(|| format!("missing page table for rank {}", slice.rank))?;
            let owned = &slice.owned_logical_pages;
            for_each_contiguous_run(owned, |_, run_start, run_len| {
                if run_len == 1 {
                    let lp = run_start;
                    let &phys = tbl.get(&lp).with_context(|| {
                        format!(
                            "rank {} missing physical page for logical page {lp}",
                            slice.rank
                        )
                    })?;
                    let is_dup = self.contains_page(lp)
                        || staged_pages.as_mut().is_some_and(|set| !set.insert(lp));
                    ensure!(
                        !is_dup,
                        "logical page {lp} already registered in ShardedKvPageMap"
                    );
                    if lp < DENSE_SHARDED_PAGE_LIMIT {
                        max_dense_lp = Some(max_dense_lp.map_or(lp, |m| m.max(lp)));
                    }
                    staged.push((lp, rank_idx, phys));
                    return Ok(());
                }
                let run_end = run_start + run_len;
                let mut iter = tbl.range(run_start..run_end);
                for lp in run_start..run_end {
                    let phys = match iter.next() {
                        Some((&k, &pid)) if k == lp => pid,
                        _ => bail!(
                            "rank {} missing physical page for logical page {lp}",
                            slice.rank
                        ),
                    };
                    let is_dup = self.contains_page(lp)
                        || staged_pages.as_mut().is_some_and(|set| !set.insert(lp));
                    ensure!(
                        !is_dup,
                        "logical page {lp} already registered in ShardedKvPageMap"
                    );
                    if lp < DENSE_SHARDED_PAGE_LIMIT {
                        max_dense_lp = Some(max_dense_lp.map_or(lp, |m| m.max(lp)));
                    }
                    staged.push((lp, rank_idx, phys));
                }
                Ok(())
            })?;
            deltas[rank_idx as usize] += owned.len();
        }

        // Phase 2: infallible atomic commit.
        if let Some(max_lp) = max_dense_lp {
            if max_lp >= self.dense_entries.len() {
                self.dense_entries
                    .resize(max_lp + 1, ShardedPageSlot::VACANT);
            }
        }
        for &(lp, rank_idx, phys) in staged.as_slice() {
            if lp < DENSE_SHARDED_PAGE_LIMIT {
                self.dense_entries[lp] = ShardedPageSlot {
                    rank_idx,
                    phys_page_id: phys,
                };
            } else {
                self.sparse_entries.insert(lp, (rank_idx, phys));
            }
        }
        self.total_entries += total_new;
        for (idx, &delta) in deltas.iter().enumerate() {
            if delta > 0 {
                self.sorted_counts[idx] += delta;
                let phys_rank = self.sorted_ranks[idx];
                *self
                    .per_rank_counts
                    .get_mut(&phys_rank)
                    .expect("pre-validated rank") += delta;
            }
        }
        Ok(())
    }

    /// Choose the least-loaded rank in the subgroup for the next decode KV page
    /// (deterministic tie-break by lowest rank ID) so shard skew stays `<= 1` page
    /// over arbitrary 100k+ decode trajectories.
    #[inline]
    #[must_use]
    pub(crate) fn choose_next_decode_owner(&self) -> usize {
        let mut best_idx = 0usize;
        let mut best_cnt = self.sorted_counts[0];
        for (i, &cnt) in self.sorted_counts.iter().enumerate().skip(1) {
            if cnt < best_cnt {
                best_cnt = cnt;
                best_idx = i;
            }
        }
        self.sorted_ranks[best_idx]
    }

    /// Append one newly allocated decode KV page on `owner_rank`.
    ///
    /// Fails closed without mutating entries or `per_rank_counts` if
    /// `logical_page` is already registered.
    pub(crate) fn register_decode_page(
        &mut self,
        logical_page: usize,
        owner_rank: usize,
        phys_page_id: u32,
    ) -> Result<()> {
        ensure!(
            !self.contains_page(logical_page),
            "logical page {logical_page} already registered"
        );
        let rank_idx = self.rank_idx_of(owner_rank).with_context(|| {
            format!(
                "owner_rank {owner_rank} not in subgroup {:?}",
                self.subgroup_ranks
            )
        })?;
        if logical_page < DENSE_SHARDED_PAGE_LIMIT {
            if logical_page >= self.dense_entries.len() {
                self.dense_entries
                    .resize(logical_page + 1, ShardedPageSlot::VACANT);
            }
            self.dense_entries[logical_page] = ShardedPageSlot {
                rank_idx,
                phys_page_id,
            };
        } else {
            self.sparse_entries
                .insert(logical_page, (rank_idx, phys_page_id));
        }
        self.total_entries += 1;
        self.sorted_counts[rank_idx as usize] += 1;
        *self
            .per_rank_counts
            .get_mut(&owner_rank)
            .expect("pre-validated rank") += 1;
        Ok(())
    }

    /// Look up `(owner_rank, phys_page_id)` for `logical_page`.
    #[inline]
    #[must_use]
    pub(crate) fn locate(&self, logical_page: usize) -> Option<(usize, u32)> {
        if logical_page < self.dense_entries.len() {
            let slot = self.dense_entries[logical_page];
            if slot.rank_idx != VACANT_RANK_IDX {
                return Some((self.sorted_ranks[slot.rank_idx as usize], slot.phys_page_id));
            }
            return None;
        }
        if self.sparse_entries.is_empty() {
            return None;
        }
        self.sparse_entries
            .get(&logical_page)
            .map(|&(rank_idx, phys)| (self.sorted_ranks[rank_idx as usize], phys))
    }

    /// Total logical pages tracked across the CP subgroup.
    #[inline]
    #[must_use]
    pub(crate) fn total_pages(&self) -> usize {
        self.total_entries
    }

    /// Per-rank local page count (`max - min <= 1` when balanced).
    #[inline]
    #[must_use]
    pub(crate) fn per_rank_page_counts(&self) -> &BTreeMap<usize, usize> {
        &self.per_rank_counts
    }

    /// Maximum shard page skew `max_rank_pages - min_rank_pages`.
    #[inline]
    #[must_use]
    pub(crate) fn max_shard_skew_pages(&self) -> usize {
        let mut min_c = usize::MAX;
        let mut max_c = 0usize;
        for &c in &self.sorted_counts {
            min_c = min_c.min(c);
            max_c = max_c.max(c);
        }
        if min_c == usize::MAX {
            0
        } else {
            max_c.saturating_sub(min_c)
        }
    }

    /// Per-token communication bytes for one sharded-KV DSA decode step:
    /// top-512 index merge (`4 KiB/tok`) + `(O, LSE)` attention merge (`64 KiB/tok`).
    #[must_use]
    pub(crate) fn decode_step_merge_bytes(&self, tokens_this_step: usize) -> usize {
        let peers = self.subgroup_ranks.len().saturating_sub(1);
        tokens_this_step
            * (DSV41_SHARDED_DSA_TOPK_MERGE_BYTES_PER_TOKEN
                + DSV41_SHARDED_OLSE_MERGE_BYTES_PER_TOKEN)
            * peers
            / self.subgroup_ranks.len().max(1)
    }
}

/// Candidate cold/long prefill request evaluated by the adaptive topology selector.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CpPrefillCandidate {
    pub(crate) lane_id: u64,
    pub(crate) prefix_len: usize,
    pub(crate) uncached_tokens: usize,
    pub(crate) remaining_budget: usize,
}

impl CpPrefillCandidate {
    #[must_use]
    pub(crate) fn total_prompt_tokens(&self) -> usize {
        self.prefix_len.saturating_add(self.uncached_tokens)
    }
}

/// Policy thresholds governing adaptive selection between `CP4-EP4`, `DP2-CP2-EP4`,
/// and existing `Wide DP4-EP4` / `Narrow TP4-EP4`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CpEpPolicy {
    pub(crate) min_cp4_uncached_tokens: usize,
    pub(crate) min_cp2_uncached_tokens: usize,
    pub(crate) min_free_pages_per_rank: usize,
}

impl Default for CpEpPolicy {
    fn default() -> Self {
        Self {
            min_cp4_uncached_tokens: DEFAULT_MIN_CP4_UNCACHED_TOKENS,
            min_cp2_uncached_tokens: DEFAULT_MIN_CP2_UNCACHED_TOKENS,
            min_free_pages_per_rank: DEFAULT_MIN_FREE_PAGES_PER_PEER,
        }
    }
}

/// One CP subgroup assignment inside a planned wave.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CpSubgroupAssignment {
    pub(crate) lane_id: u64,
    pub(crate) subgroup_ranks: Vec<usize>,
    pub(crate) chunk_start: usize,
    pub(crate) chunk_len: usize,
    pub(crate) residency: CpKvResidency,
    pub(crate) is_terminal: bool,
}

/// Selected multi-GPU topology for the next prefill wave on existing DP4-EP4 weights.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum CpEpTopologyPlan {
    /// All 4 ranks collaborate on 1 long cold prompt via Zig-Zag `CP4-EP4`.
    Cp4Ep4 {
        assignment: CpSubgroupAssignment,
        partition: ZigZagPartition,
    },
    /// Two disjoint 2-rank CP subgroups (`[0, 1]` and `[2, 3]`) execute 2 long
    /// cold prompts in parallel over the shared 4-rank EP4 MoE collective.
    Dp2Cp2Ep4 {
        assignments: [CpSubgroupAssignment; 2],
        partitions: [ZigZagPartition; 2],
    },
    /// Existing Wide DP4-EP4 (`#2337` / `#2356` `coexec_prefill`) or Narrow TP4
    /// is optimal for this arrival shape (e.g. `>= 4` distinct cold prompts,
    /// active decode co-execution, or short prompts).
    FallbackWideOrNarrow { reason: &'static str },
}

/// Choose the provably optimal prefill topology (`CP4-EP4` vs `DP2-CP2-EP4` vs
/// `Wide DP4-EP4` / `Narrow TP4`) on a single resident DP4-EP4 weight image.
pub(crate) fn plan_cp_ep_prefill_wave(
    contract: &CpEpContract,
    policy: &CpEpPolicy,
    candidates: &[CpPrefillCandidate],
    active_decode_lanes_total: usize,
    free_kv_pages_per_rank: &[usize],
) -> Result<CpEpTopologyPlan> {
    contract.validate()?;
    ensure!(
        free_kv_pages_per_rank.len() == contract.world_size,
        "free_kv_pages_per_rank len ({}) != world_size ({})",
        free_kv_pages_per_rank.len(),
        contract.world_size
    );
    if candidates.is_empty() {
        return Ok(CpEpTopologyPlan::FallbackWideOrNarrow {
            reason: "no_prefill_candidates",
        });
    }
    // When active decoders are present, elastic `1P+3D` / `2P+2D` via `#2356`
    // `coexec_prefill` + `#2352` `PrefillEvacuation` keeps decoders unblocked.
    if active_decode_lanes_total > 0 {
        return Ok(CpEpTopologyPlan::FallbackWideOrNarrow {
            reason: "active_decode_prefers_coexec_prefill",
        });
    }
    // `>= world_size` distinct cold prompts already saturate all DP ranks independently
    // with zero KV gather (`#2337` HeavyColdPrefillBurst).
    if candidates.len() >= contract.world_size {
        return Ok(CpEpTopologyPlan::FallbackWideOrNarrow {
            reason: "wide_dp_already_saturated",
        });
    }

    // Sort candidates deterministically by `(uncached_tokens DESC, lane_id ASC)`.
    // Since `candidates.len() < contract.world_size`, real fleets (`world_size <= 8`)
    // stay 100% stack-allocated with zero heap churn.
    let mut inline_ranked = [0usize; 8];
    let mut heap_ranked = Vec::new();
    let ranked_indices: &mut [usize] = if candidates.len() <= 8 {
        for (i, slot) in inline_ranked.iter_mut().take(candidates.len()).enumerate() {
            *slot = i;
        }
        &mut inline_ranked[..candidates.len()]
    } else {
        heap_ranked.extend(0..candidates.len());
        heap_ranked.as_mut_slice()
    };
    ranked_indices.sort_by(|&a, &b| {
        candidates[b]
            .uncached_tokens
            .cmp(&candidates[a].uncached_tokens)
            .then_with(|| candidates[a].lane_id.cmp(&candidates[b].lane_id))
    });

    let page_tokens = contract.page_tokens;
    let choose_residency = |prompt_pages: usize,
                            subgroup: &[usize],
                            total_prompt_tokens: usize|
     -> Result<CpKvResidency> {
        let min_free = subgroup
            .iter()
            .map(|&r| free_kv_pages_per_rank[r])
            .min()
            .unwrap_or(0);
        let replicated_fits =
            prompt_pages.saturating_add(policy.min_free_pages_per_rank) <= min_free;
        let prefer_sharded = contract.sharded_kv_decode
            && (total_prompt_tokens >= contract.sharded_kv_min_context_tokens || !replicated_fits);
        if prefer_sharded {
            let sharded_per_rank = prompt_pages.div_ceil(subgroup.len());
            let needed = sharded_per_rank.saturating_add(policy.min_free_pages_per_rank);
            ensure!(
                needed <= min_free,
                "insufficient sharded KV headroom ({min_free} free < {needed} needed)"
            );
            Ok(CpKvResidency::ShardedForUltraLongDecode)
        } else if replicated_fits {
            Ok(CpKvResidency::ReplicatedForNarrowHandoff)
        } else {
            let needed = prompt_pages.saturating_add(policy.min_free_pages_per_rank);
            bail!(
                "insufficient replicated KV headroom ({min_free} free < {needed} needed) and sharded_kv_decode disabled"
            )
        }
    };

    // Case 1: 2 or 3 concurrent long cold prompts on a 4-GPU fleet -> `DP2-CP2-EP4`
    // pairs the 2 heaviest prompts across disjoint 2-rank subgroups `[0, 1]` & `[2, 3]`.
    if ranked_indices.len() >= 2
        && contract.world_size == 4
        && contract.supports_degree(2)
        && candidates[ranked_indices[0]].uncached_tokens >= policy.min_cp2_uncached_tokens
        && candidates[ranked_indices[1]].uncached_tokens >= policy.min_cp2_uncached_tokens
    {
        const SUBGROUPS: [[usize; 2]; 2] = [[0, 1], [2, 3]];
        let max_chunk_agg = contract.max_total_tokens_for_group(2);
        let mut built_assigns = Vec::with_capacity(2);
        let mut built_parts = Vec::with_capacity(2);
        let mut all_fit = true;
        for (idx, &cand_idx) in ranked_indices.iter().take(2).enumerate() {
            let cand = &candidates[cand_idx];
            let chunk_start = (cand.prefix_len / page_tokens) * page_tokens;
            let remaining = cand.total_prompt_tokens().saturating_sub(chunk_start);
            let chunk_len = remaining.min(max_chunk_agg);
            let is_terminal = chunk_start.saturating_add(chunk_len) >= cand.total_prompt_tokens();
            let prompt_pages = cand.total_prompt_tokens().div_ceil(page_tokens);
            match choose_residency(prompt_pages, &SUBGROUPS[idx], cand.total_prompt_tokens()) {
                Ok(residency) => {
                    let partition = ZigZagPartition::build(
                        &SUBGROUPS[idx],
                        chunk_start,
                        chunk_len,
                        page_tokens,
                    )?;
                    built_assigns.push(CpSubgroupAssignment {
                        lane_id: cand.lane_id,
                        subgroup_ranks: SUBGROUPS[idx].to_vec(),
                        chunk_start,
                        chunk_len,
                        residency,
                        is_terminal,
                    });
                    built_parts.push(partition);
                }
                Err(_) => {
                    all_fit = false;
                    break;
                }
            }
        }
        if all_fit {
            let [a0, a1]: [CpSubgroupAssignment; 2] = built_assigns
                .try_into()
                .expect("two DP2-CP2-EP4 assignments");
            let [p0, p1]: [ZigZagPartition; 2] =
                built_parts.try_into().expect("two DP2-CP2-EP4 partitions");
            return Ok(CpEpTopologyPlan::Dp2Cp2Ep4 {
                assignments: [a0, a1],
                partitions: [p0, p1],
            });
        }
    }

    // Case 2: 1 dominant long cold prompt -> full-fleet `CP4-EP4` across `[0..world_size]`.
    let lead = &candidates[ranked_indices[0]];
    let deg = contract.world_size;
    let prompt_pages = lead.total_prompt_tokens().div_ceil(page_tokens);
    let min_free_any = free_kv_pages_per_rank.iter().copied().min().unwrap_or(0);
    let single_rank_oom =
        prompt_pages.saturating_add(policy.min_free_pages_per_rank) > min_free_any;
    if contract.supports_degree(deg)
        && lead.uncached_tokens > 0
        && (lead.uncached_tokens >= policy.min_cp4_uncached_tokens || single_rank_oom)
    {
        let subgroup: Vec<usize> = (0..deg).collect();
        let chunk_start = (lead.prefix_len / page_tokens) * page_tokens;
        let remaining = lead.total_prompt_tokens().saturating_sub(chunk_start);
        let chunk_len = remaining.min(contract.max_total_tokens_for_group(deg));
        let is_terminal = chunk_start.saturating_add(chunk_len) >= lead.total_prompt_tokens();
        if let Ok(residency) = choose_residency(prompt_pages, &subgroup, lead.total_prompt_tokens())
        {
            let partition = ZigZagPartition::build(&subgroup, chunk_start, chunk_len, page_tokens)?;
            return Ok(CpEpTopologyPlan::Cp4Ep4 {
                assignment: CpSubgroupAssignment {
                    lane_id: lead.lane_id,
                    subgroup_ranks: subgroup,
                    chunk_start,
                    chunk_len,
                    residency,
                    is_terminal,
                },
                partition,
            });
        }
    }

    Ok(CpEpTopologyPlan::FallbackWideOrNarrow {
        reason: "below_cp_threshold_or_kv_constrained",
    })
}

/// Calibrated Super 4× RTX PRO 6000 PCIe Gen4 (`28.1 GB/s`) per-chunk wire-traffic
/// comparison between `TP4` hidden AllReduce and `CP4-EP4` / `DP2-CP2-EP4` MLA KV gather.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct CpWireComparison {
    pub(crate) chunk_tokens: usize,
    pub(crate) cp_degree: usize,
    /// Per-rank 40-layer BF16 TP4 hidden AllReduce bytes for the same chunk.
    pub(crate) tp4_hidden_ar_bytes_per_rank: usize,
    /// Per-rank compressed MLA KV + DSA index gather bytes (`(C - 1) / C * 890 B/tok`).
    pub(crate) cp_kv_gather_bytes_per_rank: usize,
    /// Per-rank SWA-128 halo bytes across layers `0..1`.
    pub(crate) cp_swa_halo_bytes_per_rank: usize,
    /// Per-rank EP4 MoE A2A bytes per layer (`MXFP4` dispatch + `MXFP8` combine).
    pub(crate) cp_ep_a2a_bytes_per_rank_per_layer: usize,
    /// Ratio `tp4_hidden_ar_bytes_per_rank / (cp_kv_gather + cp_swa_halo)`.
    pub(crate) attention_wire_reduction_x: f64,
    /// Estimated PCIe Gen4 KV+halo gather time (microseconds) at 27.0 GB/s conservative floor.
    pub(crate) cp_kv_gather_us_gen4: f64,
}

/// Compute calibrated Super PCIe Gen4 attention/KV wire bytes for a CP chunk.
#[must_use]
pub(crate) fn estimate_cp_ep_vs_tp4_wire(
    chunk_tokens: usize,
    cp_degree: usize,
    encoder_only: bool,
) -> CpWireComparison {
    let c = cp_degree.max(2);
    let layers = if encoder_only {
        DSV41_ENCODER_LAYERS
    } else {
        DSV41_TOTAL_LAYERS
    };
    let kv_bpt = if encoder_only {
        DSV41_ENCODER_KV_BYTES_PER_TOKEN
    } else {
        DSV41_KV_BYTES_PER_TOKEN
    };
    // TP4 hidden AllReduce logical o_proj BF16 tensor per layer (conservative floor
    // before the 2*(W-1)/W = 1.5x ring-wire factor).
    let tp4_ar_per_tok = layers * 5_120 * 2;
    let tp4_hidden_ar_bytes_per_rank = chunk_tokens * tp4_ar_per_tok;

    // CP-EP gathers only the `(C - 1) / C` remote compressed MLA KV pages once per chunk.
    let cp_kv_gather_bytes_per_rank = chunk_tokens * kv_bpt * (c - 1) / c;
    // At most 2 SWA-128 halos per rank (one for `front_range`, one for `back_range`).
    let cp_swa_halo_bytes_per_rank = 2 * DSV41_SWA_HALO_BYTES_PER_BOUNDARY;
    let cp_attn_total = (cp_kv_gather_bytes_per_rank + cp_swa_halo_bytes_per_rank).max(1);

    let local_tokens = chunk_tokens / c;
    let ep_bpt = (DSV41_EP_MXFP4_DISPATCH_BYTES_PER_TOKEN + DSV41_EP_MXFP8_COMBINE_BYTES_PER_TOKEN)
        as f64
        * DSV41_EP4_TOPK6_REMOTE_PEERS;
    let cp_ep_a2a_bytes_per_rank_per_layer = (local_tokens as f64 * ep_bpt).round() as usize;

    let cp_kv_gather_us_gen4 = (cp_attn_total as f64) / (MEASURED_PCIE_GEN4_PEER_GB_S * 1e9) * 1e6;
    CpWireComparison {
        chunk_tokens,
        cp_degree: c,
        tp4_hidden_ar_bytes_per_rank,
        cp_kv_gather_bytes_per_rank,
        cp_swa_halo_bytes_per_rank,
        cp_ep_a2a_bytes_per_rank_per_layer,
        attention_wire_reduction_x: tp4_hidden_ar_bytes_per_rank as f64 / cp_attn_total as f64,
        cp_kv_gather_us_gen4,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dual_mode::transfer::test_vram::MockVramPeerBackend;
    use crate::dual_mode::transfer::{PeerRankMemory, PeerRowPool};
    use crate::session::KvPlane;

    fn test_vram_fixture(
        world: usize,
        pages: usize,
        state_rows: usize,
    ) -> (PeerMemoryTable, MockVramPeerBackend) {
        // 8 heterogeneous MLA planes (4 latent + 4 index), scaled for fast CPU tests.
        let plane_widths = [512u64, 128, 512, 128, 512, 128, 512, 128];
        let mut ranks = Vec::with_capacity(world);
        for r in 0..world {
            let mut cursor = ((r as u64) + 1) << 36;
            let mut kv_planes = Vec::with_capacity(plane_widths.len());
            for &pw in &plane_widths {
                kv_planes.push(KvPlane {
                    va: cursor,
                    pages: pages as u64,
                    page_bytes: pw,
                    ..Default::default()
                });
                cursor += (pages as u64) * pw + 4096;
            }
            let state_pool = PeerRowPool {
                base_va: cursor,
                row_stride: 4096,
                rows: state_rows,
            };
            ranks.push(PeerRankMemory {
                rank: r,
                context: 0x1000 + r as u64,
                kv_planes,
                state_pool,
                state_block_rows: 1,
                histogram_pool: None,
            });
        }
        let memory = PeerMemoryTable::new(ranks).expect("valid synthetic 4-rank peer memory");
        let backend = MockVramPeerBackend::from_memory(&memory);
        (memory, backend)
    }

    #[test]
    fn cp_ep_contract_manifest_round_trip_and_fail_closed_validation() {
        let std_c = CpEpContract::dsv41_four_gpu();
        std_c.validate().expect("standard 4-GPU contract valid");
        let val = std_c.to_manifest_json();
        let obj = val.as_object().expect("manifest object");
        let parsed = CpEpContract::from_manifest_json(obj, 4)
            .expect("round-trip parse")
            .expect("enabled");
        assert_eq!(parsed, std_c);

        // Legacy manifest omitting `dp_ep_cp_prefill` parses as `Ok(None)`.
        let empty = Map::new();
        assert_eq!(
            CpEpContract::from_manifest_json(&empty, 4).expect("legacy None"),
            None
        );

        // Declaring `dp_ep_cp_group_sizes` without `dp_ep_cp_prefill = true` fails closed.
        let mut stray = Map::new();
        stray.insert("dp_ep_cp_group_sizes".into(), serde_json::json!([2, 4]));
        assert!(CpEpContract::from_manifest_json(&stray, 4).is_err());

        // Odd page count per rank under Zig-Zag fails closed (`512 / 4 = 128 = 1 page/rank`).
        let mut bad = std_c.clone();
        bad.ep_cp_prefill_max_tokens = 512;
        assert!(bad.validate().is_err());

        // Non-divisor CP degree fails closed.
        let mut bad_deg = std_c;
        bad_deg.group_sizes = vec![3];
        assert!(bad_deg.validate().is_err());
    }

    #[test]
    fn parse_cp_graph_name_classifies_cp_graphs_and_isolates_legacy_catalogs() {
        let g4 = parse_cp_graph_name("cp4_prefill16384").expect("cp4_prefill16384");
        assert_eq!(
            g4,
            CpGraphSpec {
                cp_degree: 4,
                kind: CpGraphKind::EncoderPrefill,
                capacity: 16_384,
                no_mtp: false,
            }
        );
        assert_eq!(g4.local_tokens_per_rank(), 4_096);

        for (name, capacity, no_mtp) in [
            ("cp4_terminal_prefill2048", 2048, false),
            ("cp4_terminal_prefill4096-no-mtp", 4096, true),
        ] {
            let terminal = parse_cp_graph_name(name).expect("CP4 terminal");
            assert_eq!(
                terminal,
                CpGraphSpec {
                    cp_degree: 4,
                    kind: CpGraphKind::TerminalPrefill,
                    capacity,
                    no_mtp,
                }
            );
            assert_eq!(terminal.local_tokens_per_rank(), capacity / 4);
        }

        assert_eq!(
            parse_cp_graph_name("cp4_decode1"),
            Some(CpGraphSpec {
                cp_degree: 4,
                kind: CpGraphKind::ShardedKvDecode,
                capacity: 1,
                no_mtp: false,
            })
        );
        // Existing Wide, Narrow, and coexec_prefill graphs never collide.
        for legacy in [
            "prefill4096",
            "terminal_prefill4096",
            "coexec_prefill2048",
            "narrow-prefill4096",
            "cp1_prefill4096",
            "cp3_prefill4096",
            "cp04_prefill8192", // non-canonical leading zero on degree (`rev 9298` NOTE 1)
            "cp+4_prefill8192", // non-canonical sign on degree (`rev 9298` NOTE 1)
            "cp4_prefill016384", // non-canonical leading zero (`c133452` §2.2)
            "cp4_prefill4098",  // not divisible by 2 * cp_degree = 8
            "cp4_prefill4",     // divisible by 4, not by 2 * cp_degree = 8
            "cp2_prefill2",     // divisible by 2, not by 2 * cp_degree = 4
            "cp4_prefill0",
            "cp2_terminal_prefill8192-no-mtp",
            "cp4_terminal_prefill8192",
            "narrow-cp4_terminal_prefill2048",
        ] {
            assert_eq!(parse_cp_graph_name(legacy), None, "must not match {legacy}");
        }
    }

    #[test]
    fn zigzag_cp4_and_dp2_cp2_achieve_exact_zero_causal_flop_skew_and_bijection() {
        // Test both CP4-EP4 (C=4) and DP2-CP2-EP4 (C=2) across cold and cached chunks.
        for (ranks, chunk_start, chunk_len) in [
            (vec![0, 1, 2, 3], 0usize, 16_384usize),
            (vec![0, 1, 2, 3], 131_072, 16_384),
            (vec![0, 1, 2, 3], 524_288, 16_384),
            (vec![0, 1], 0, 8_192),
            (vec![2, 3], 65_536, 8_192),
        ] {
            let part = ZigZagPartition::build(&ranks, chunk_start, chunk_len, DEFAULT_PAGE_TOKENS)
                .expect("zigzag build");
            assert_eq!(
                part.causal_flop_skew_ratio(),
                0.0,
                "aligned Zig-Zag must have exact 0.00% causal FLOP skew for ranks={ranks:?} start={chunk_start}"
            );
            // Verify exact bijection across every single token position.
            let mut seen_positions = BTreeSet::new();
            let mut seen_pages = BTreeSet::new();
            for s in &part.slices {
                assert_eq!(s.local_tokens(), chunk_len / ranks.len());
                for (local_idx, &pos) in s.logical_positions.iter().enumerate() {
                    let pos_usize = pos as usize;
                    assert!(seen_positions.insert(pos_usize));
                    assert_eq!(part.logical_to_local(pos_usize), Some((s.rank, local_idx)));
                    assert_eq!(part.local_to_logical(s.rank, local_idx), Some(pos_usize));
                }
                for &lp in &s.owned_logical_pages {
                    assert!(
                        seen_pages.insert(lp),
                        "logical page {lp} must have exactly one owner rank"
                    );
                }
            }
            assert_eq!(seen_positions.len(), chunk_len);
            assert_eq!(seen_pages.len(), chunk_len / DEFAULT_PAGE_TOKENS);

            // Verify SWA-128 halos: rank 0 front_range starts at chunk_start (0 halos there),
            // while rank 0 back_range (subchunk 2C-1) needs exact 128-tok halo from subchunk 2C-2!
            let r0 = &part.slices[0];
            assert_eq!(r0.swa_halos.len(), 1);
            let h = r0.swa_halos[0];
            assert_eq!(h.logical_end - h.logical_start, DSV41_SWA_HALO_TOKENS);
            assert_eq!(h.logical_end, r0.back_range.0);
            assert_eq!(h.src_rank, ranks[1]);
            // Verify prefix boundary halo for cached continuations (`rev 9298` NOTE 4).
            if chunk_start == 0 {
                assert_eq!(part.prefix_boundary_halo, None);
            } else {
                assert_eq!(
                    part.prefix_boundary_halo,
                    Some((chunk_start - DSV41_SWA_HALO_TOKENS, chunk_start))
                );
            }
        }

        // Small unaligned chunks keep per-rank page skew `<= 1` across every
        // `total_pages = 1..=16` (`rev 9298` NOTE 3).
        for total_pages in 1..=16usize {
            let p = ZigZagPartition::build(
                &[0, 1, 2, 3],
                0,
                total_pages * DEFAULT_PAGE_TOKENS - 17,
                DEFAULT_PAGE_TOKENS,
            )
            .expect("small unaligned partition");
            let min_p = p
                .slices
                .iter()
                .map(|s| s.owned_logical_pages.len())
                .min()
                .unwrap();
            let max_p = p
                .slices
                .iter()
                .map(|s| s.owned_logical_pages.len())
                .max()
                .unwrap();
            assert!(
                max_p - min_p <= 1,
                "total_pages={total_pages} must keep shard skew <= 1, got {min_p}..={max_p}"
            );
        }

        // Unaligned terminal tail (e.g. 5,003 tokens) still forms an exact bijection
        // with strictly disjoint page ownership.
        let tail = ZigZagPartition::build(&[0, 1, 2, 3], 16_384, 5_003, DEFAULT_PAGE_TOKENS)
            .expect("unaligned tail");
        let total_tok: usize = tail.slices.iter().map(ZigZagRankSlice::local_tokens).sum();
        assert_eq!(total_tok, 5_003);
        let mut owners = BTreeSet::new();
        for s in &tail.slices {
            for &lp in &s.owned_logical_pages {
                assert!(owners.insert(lp));
            }
        }
        assert_eq!(owners.len(), 5_003usize.div_ceil(DEFAULT_PAGE_TOKENS));
    }

    #[test]
    fn mock_vram_cp4_ep4_allgather_is_bit_exact_for_zero_copy_narrow_handoff() {
        let pages_per_rank = 160usize;
        let (memory, backend) = test_vram_fixture(4, pages_per_rank, 16);
        let chunk_len = 16_384usize; // 128 pages across 4 ranks = 32 pages/rank
        let part = ZigZagPartition::build(&[0, 1, 2, 3], 0, chunk_len, DEFAULT_PAGE_TOKENS)
            .expect("cp4 zigzag");

        // Each rank maps logical page `p` to a distinct physical page slot `(p + rank * 7) % 160`.
        let mut page_tables: BTreeMap<usize, BTreeMap<usize, u32>> = BTreeMap::new();
        for r in 0..4usize {
            let mut tbl = BTreeMap::new();
            for lp in 0..128usize {
                tbl.insert(lp, ((lp + r * 7) % pages_per_rank) as u32);
            }
            page_tables.insert(r, tbl);
        }

        // Seed unique deterministic byte patterns into each owner rank's `owned_logical_pages`
        // across all 8 MLA planes.
        let mut expected_bytes: BTreeMap<(usize, usize), Vec<u8>> = BTreeMap::new();
        for s in &part.slices {
            let tbl = &page_tables[&s.rank];
            for &lp in &s.owned_logical_pages {
                let phys = tbl[&lp];
                for plane in 0..memory.plane_count() {
                    let (va, ctx, len) = memory.kv_run_va(s.rank, plane, phys, 1).unwrap();
                    let pat: Vec<u8> = (0..len)
                        .map(|i| ((lp * 31 + plane * 17 + s.rank * 7 + i) & 0xFF) as u8)
                        .collect();
                    backend.write_bytes(ctx, va, &pat);
                    expected_bytes.insert((lp, plane), pat);
                }
            }
        }

        let copies = part
            .plan_kv_allgather_copies(101, &page_tables)
            .expect("plan allgather");
        // 128 logical pages × 3 remote peers each = 384 page copies total (96 incoming/rank).
        assert_eq!(copies.len(), 128 * 3);

        for dst_rank in 0..4usize {
            let receipt = execute_cp_kv_allgather_for_rank(dst_rank, &copies, &memory, 1, &backend)
                .expect("execute cp4 allgather");
            assert_eq!(receipt.pages_received, 96);
            assert_eq!(receipt.bytes_transferred, 96 * memory.total_page_bytes());
        }

        // Every single rank now holds 100% bit-exact KV across all 128 pages × 8 planes
        // -> zero-copy handoff into Narrow TP4 C1 decode!
        for r in 0..4usize {
            let tbl = &page_tables[&r];
            for lp in 0..128usize {
                let phys = tbl[&lp];
                for plane in 0..memory.plane_count() {
                    let (va, ctx, len) = memory.kv_run_va(r, plane, phys, 1).unwrap();
                    let got = backend.read_bytes(ctx, va, len);
                    assert_eq!(
                        got,
                        expected_bytes[&(lp, plane)],
                        "rank {r} logical page {lp} plane {plane} mismatch after CP4 allgather"
                    );
                }
            }
        }
    }

    #[test]
    fn mock_vram_dp2_cp2_ep4_concurrent_subgroups_stay_strictly_isolated_and_bit_exact() {
        let pages_per_rank = 128usize;
        let (memory, backend) = test_vram_fixture(4, pages_per_rank, 8);
        let contract = CpEpContract::dsv41_four_gpu();
        let policy = CpEpPolicy::default();

        // 2 concurrent 8k cold prompts -> adaptive selector picks `DP2-CP2-EP4` ([0,1] & [2,3]).
        let candidates = vec![
            CpPrefillCandidate {
                lane_id: 10,
                prefix_len: 0,
                uncached_tokens: 8_192,
                remaining_budget: 512,
            },
            CpPrefillCandidate {
                lane_id: 20,
                prefix_len: 0,
                uncached_tokens: 8_192,
                remaining_budget: 512,
            },
        ];
        let plan = plan_cp_ep_prefill_wave(&contract, &policy, &candidates, 0, &[512; 4])
            .expect("plan dp2-cp2");
        let CpEpTopologyPlan::Dp2Cp2Ep4 {
            assignments,
            partitions,
        } = plan
        else {
            panic!("expected Dp2Cp2Ep4 plan, got {plan:?}");
        };
        assert_eq!(assignments[0].subgroup_ranks, vec![0, 1]);
        assert_eq!(assignments[1].subgroup_ranks, vec![2, 3]);
        assert_eq!(
            assignments[0].residency,
            CpKvResidency::ReplicatedForNarrowHandoff
        );

        // Execute BOTH subgroup all-gathers independently on the 4-rank MockVramPeerBackend.
        let mut expected_sub: [BTreeMap<(usize, usize), Vec<u8>>; 2] =
            [BTreeMap::new(), BTreeMap::new()];
        for g in 0..2usize {
            let part = &partitions[g];
            let mut tbls = BTreeMap::new();
            for &r in &part.subgroup_ranks {
                let mut t = BTreeMap::new();
                for lp in 0..64usize {
                    t.insert(lp, lp as u32);
                }
                tbls.insert(r, t);
            }
            for s in &part.slices {
                for &lp in &s.owned_logical_pages {
                    let phys = tbls[&s.rank][&lp];
                    for plane in 0..memory.plane_count() {
                        let (va, ctx, len) = memory.kv_run_va(s.rank, plane, phys, 1).unwrap();
                        let tag = if g == 0 { 0xA0u8 } else { 0x50u8 };
                        let pat: Vec<u8> = (0..len)
                            .map(|i| tag ^ ((lp * 13 + plane * 5 + i) & 0x3F) as u8)
                            .collect();
                        backend.write_bytes(ctx, va, &pat);
                        expected_sub[g].insert((lp, plane), pat);
                    }
                }
            }
            let copies = part
                .plan_kv_allgather_copies(assignments[g].lane_id, &tbls)
                .expect("subgroup copies");
            // Zero cross-subgroup traffic!
            for c in &copies {
                assert!(part.subgroup_ranks.contains(&c.src_rank));
                assert!(part.subgroup_ranks.contains(&c.dst_rank));
            }
            for &dst in &part.subgroup_ranks {
                let rec = execute_cp_kv_allgather_for_rank(dst, &copies, &memory, 1, &backend)
                    .expect("subgroup gather");
                assert_eq!(rec.pages_received, 32);
            }
        }

        // Verify subgroup 0 ranks (0,1) match prompt A and subgroup 1 ranks (2,3) match prompt B.
        for g in 0..2usize {
            for &r in &assignments[g].subgroup_ranks {
                for lp in 0..64usize {
                    for plane in 0..memory.plane_count() {
                        let (va, ctx, len) = memory.kv_run_va(r, plane, lp as u32, 1).unwrap();
                        assert_eq!(
                            backend.read_bytes(ctx, va, len),
                            expected_sub[g][&(lp, plane)]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn ultra_long_512k_selects_sharded_kv_decode_and_keeps_shard_skew_within_one_page() {
        let contract = CpEpContract::dsv41_four_gpu();
        let policy = CpEpPolicy::default();
        // Single 512k prompt = 4,096 pages. Each rank only has 2,048 free pages:
        // Narrow TP4 / replicated would OOM (4,096 > 2,048), while Sharded CP4-EP4
        // needs only 1,024 pages/rank and succeeds!
        let cand = CpPrefillCandidate {
            lane_id: 42,
            prefix_len: 0,
            uncached_tokens: 524_288,
            remaining_budget: 4_096,
        };
        let plan = plan_cp_ep_prefill_wave(&contract, &policy, &[cand], 0, &[2_048; 4])
            .expect("512k sharded plan");
        let CpEpTopologyPlan::Cp4Ep4 {
            assignment,
            partition,
        } = plan
        else {
            panic!("expected Cp4Ep4 sharded plan, got {plan:?}");
        };
        assert_eq!(
            assignment.residency,
            CpKvResidency::ShardedForUltraLongDecode
        );
        assert_eq!(assignment.chunk_len, 16_384);
        assert!(!assignment.is_terminal);

        let mut sharded = ShardedKvPageMap::new(42, &[0, 1, 2, 3], DEFAULT_PAGE_TOKENS).unwrap();
        let mut tbls = BTreeMap::new();
        for r in 0..4usize {
            let mut t = BTreeMap::new();
            for lp in 0..128usize {
                t.insert(lp, lp as u32);
            }
            tbls.insert(r, t);
        }
        sharded
            .register_partition(&partition, &tbls)
            .expect("register chunk 0");
        assert_eq!(sharded.total_pages(), 128);
        assert_eq!(sharded.max_shard_skew_pages(), 0);

        // Simulate 101 new decode pages appended round-robin via `choose_next_decode_owner`.
        for step in 0..101usize {
            let lp = 128 + step;
            let owner = sharded.choose_next_decode_owner();
            sharded
                .register_decode_page(lp, owner, (500 + step) as u32)
                .unwrap();
            assert_eq!(sharded.locate(lp), Some((owner, (500 + step) as u32)));
            assert!(sharded.max_shard_skew_pages() <= 1);
        }
        assert_eq!(sharded.total_pages(), 229);
        // Duplicate registration fails closed atomically without mutating existing
        // entries or `per_rank_counts` (`rev 9298` NOTE 2).
        let snap_loc = sharded.locate(0);
        let snap_counts = sharded.per_rank_page_counts().clone();
        assert!(sharded.register_decode_page(0, 3, 9_999).is_err());
        assert_eq!(sharded.locate(0), snap_loc);
        assert_eq!(sharded.per_rank_page_counts(), &snap_counts);
        assert!(sharded.register_partition(&partition, &tbls).is_err());
        assert_eq!(sharded.locate(0), snap_loc);
        assert_eq!(sharded.per_rank_page_counts(), &snap_counts);
        // Verify compact `(O, LSE)` + top-512 DSA merge payload per token (`52.2 KiB/tok` across 3/4 peers).
        assert_eq!(
            sharded.decode_step_merge_bytes(1),
            (DSV41_SHARDED_DSA_TOPK_MERGE_BYTES_PER_TOKEN
                + DSV41_SHARDED_OLSE_MERGE_BYTES_PER_TOKEN)
                * 3
                / 4
        );
    }

    #[test]
    fn topology_selector_falls_back_to_wide_when_decode_active_or_four_cold_prompts() {
        let contract = CpEpContract::dsv41_four_gpu();
        let policy = CpEpPolicy::default();
        let one_long = vec![CpPrefillCandidate {
            lane_id: 1,
            prefix_len: 0,
            uncached_tokens: 16_384,
            remaining_budget: 256,
        }];
        // Active decoders -> defer to `#2356` `coexec_prefill` + `#2352` `PrefillEvacuation`.
        assert_eq!(
            plan_cp_ep_prefill_wave(&contract, &policy, &one_long, 12, &[4_096; 4]).unwrap(),
            CpEpTopologyPlan::FallbackWideOrNarrow {
                reason: "active_decode_prefers_coexec_prefill"
            }
        );
        // 4 distinct cold prompts -> Wide DP4-EP4 already saturates all 4 GPUs (`#2337`).
        let four_long: Vec<CpPrefillCandidate> = (0..4u64)
            .map(|id| CpPrefillCandidate {
                lane_id: id,
                prefix_len: 0,
                uncached_tokens: 16_384,
                remaining_budget: 256,
            })
            .collect();
        assert_eq!(
            plan_cp_ep_prefill_wave(&contract, &policy, &four_long, 0, &[4_096; 4]).unwrap(),
            CpEpTopologyPlan::FallbackWideOrNarrow {
                reason: "wide_dp_already_saturated"
            }
        );
        // Degenerate zero-uncached candidate under single-rank OOM falls back safely.
        let zero_uncached = vec![CpPrefillCandidate {
            lane_id: 99,
            prefix_len: 262_144,
            uncached_tokens: 0,
            remaining_budget: 256,
        }];
        assert_eq!(
            plan_cp_ep_prefill_wave(&contract, &policy, &zero_uncached, 0, &[1_024; 4]).unwrap(),
            CpEpTopologyPlan::FallbackWideOrNarrow {
                reason: "below_cp_threshold_or_kv_constrained"
            }
        );
    }

    #[test]
    fn super_pcie_gen4_wire_math_confirms_460x_attention_wire_reduction_over_tp4() {
        let cmp = estimate_cp_ep_vs_tp4_wire(16_384, 4, false);
        // 40-layer BF16 TP4 hidden AR: 16,384 × 409,600 B = 6,710,886,400 B (6.25 GiB)
        assert_eq!(cmp.tp4_hidden_ar_bytes_per_rank, 16_384 * 409_600);
        // CP4 MLA KV gather (3/4 peers × 890 B/tok × 16,384) = 10,936,320 B (10.43 MiB) + 135 KiB halo
        assert_eq!(cmp.cp_kv_gather_bytes_per_rank, 16_384 * 890 * 3 / 4);
        assert!(
            cmp.attention_wire_reduction_x > 600.0,
            "expected >600x per-rank attention/KV wire reduction at 16k (3/4 gather factor), got {:.1}x",
            cmp.attention_wire_reduction_x
        );
        // Under 0.5 ms on 27.0 GB/s conservative PCIe Gen4 P2P floor!
        assert!(
            cmp.cp_kv_gather_us_gen4 < 500.0,
            "expected <500 us KV gather at 16k, got {:.1} us",
            cmp.cp_kv_gather_us_gen4
        );
    }

    #[test]
    #[ignore = "CPU release microbenchmark: run with --release -- --ignored --nocapture"]
    fn bench_cp4_dp2_cp2_ep4_planning_and_kv_gather_ab() {
        let contract = CpEpContract::dsv41_four_gpu();
        let policy = CpEpPolicy::default();
        let cand = [CpPrefillCandidate {
            lane_id: 1,
            prefix_len: 0,
            uncached_tokens: 131_072,
            remaining_budget: 256,
        }];
        let iters = 200usize;
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            let p = plan_cp_ep_prefill_wave(&contract, &policy, &cand, 0, &[4_096; 4]).unwrap();
            std::hint::black_box(p);
        }
        let plan_us = t0.elapsed().as_micros() as f64 / iters as f64;
        let wire_16k = estimate_cp_ep_vs_tp4_wire(16_384, 4, false);
        let wire_8k_dp2 = estimate_cp_ep_vs_tp4_wire(8_192, 2, false);
        println!(
            "bench_cp4_dp2_cp2_ep4_planning_and_kv_gather_ab: plan_16k={plan_us:.1} us/eval | \
             CP4-EP4 16k: tp4_ar={:.1} MiB vs cp_kv+halo={:.2} MiB ({:.1}x reduction, {:.1} us Gen4 P2P) | \
             DP2-CP2-EP4 8k/subgroup: tp4_ar={:.1} MiB vs cp_kv+halo={:.2} MiB ({:.1}x reduction, {:.1} us Gen4 P2P)",
            wire_16k.tp4_hidden_ar_bytes_per_rank as f64 / (1024.0 * 1024.0),
            (wire_16k.cp_kv_gather_bytes_per_rank + wire_16k.cp_swa_halo_bytes_per_rank) as f64
                / (1024.0 * 1024.0),
            wire_16k.attention_wire_reduction_x,
            wire_16k.cp_kv_gather_us_gen4,
            wire_8k_dp2.tp4_hidden_ar_bytes_per_rank as f64 / (1024.0 * 1024.0),
            (wire_8k_dp2.cp_kv_gather_bytes_per_rank + wire_8k_dp2.cp_swa_halo_bytes_per_rank)
                as f64
                / (1024.0 * 1024.0),
            wire_8k_dp2.attention_wire_reduction_x,
            wire_8k_dp2.cp_kv_gather_us_gen4,
        );
    }

    #[test]
    #[ignore = "CPU release microbenchmark: run with --release -- --ignored --nocapture"]
    fn bench_cp_ep_hot_paths_ab() {
        fn mix(h: &mut u64, v: u64) {
            *h ^= v;
            *h = h.wrapping_mul(0x1000_0000_01b3);
        }
        fn hash_partition(part: &ZigZagPartition, probes: usize) -> u64 {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            mix(&mut h, part.chunk_start as u64);
            mix(&mut h, part.chunk_end as u64);
            mix(&mut h, part.slices.len() as u64);
            if let Some((a, b)) = part.prefix_boundary_halo {
                mix(&mut h, a as u64);
                mix(&mut h, b as u64);
            }
            for s in &part.slices {
                mix(&mut h, s.rank as u64);
                mix(&mut h, s.front_range.0 as u64);
                mix(&mut h, s.front_range.1 as u64);
                mix(&mut h, s.back_range.0 as u64);
                mix(&mut h, s.back_range.1 as u64);
                mix(&mut h, s.causal_flop_units as u64);
                mix(&mut h, (s.causal_flop_units >> 64) as u64);
                mix(&mut h, s.logical_positions.len() as u64);
                if let Some(&first) = s.logical_positions.first() {
                    mix(&mut h, u64::from(first));
                }
                if let Some(&last) = s.logical_positions.last() {
                    mix(&mut h, u64::from(last));
                }
                mix(&mut h, s.owned_logical_pages.len() as u64);
                for &p in &s.owned_logical_pages {
                    mix(&mut h, p as u64);
                }
                mix(&mut h, s.swa_halos.len() as u64);
                for halo in &s.swa_halos {
                    mix(&mut h, halo.src_rank as u64);
                    mix(&mut h, halo.logical_start as u64);
                    mix(&mut h, halo.logical_end as u64);
                    mix(&mut h, halo.src_local_offset as u64);
                }
            }
            let len = part.chunk_end - part.chunk_start;
            let stride = (len / probes.max(1)).max(1);
            let mut off = 0usize;
            for _ in 0..probes {
                let pos = part.chunk_start + (off % len);
                if let Some((r, local)) = part.logical_to_local(pos) {
                    mix(&mut h, r as u64);
                    mix(&mut h, local as u64);
                }
                off = off.wrapping_add(stride);
            }
            h
        }

        let contract = CpEpContract::dsv41_four_gpu();
        let policy = CpEpPolicy::default();

        // 1. CP4-EP4 16k prefill wave plan
        let cand_cp4 = [CpPrefillCandidate {
            lane_id: 1,
            prefix_len: 131_072,
            uncached_tokens: 131_072,
            remaining_budget: 256,
        }];
        let iters_plan = 2_000usize;
        let mut ck_cp4 = 0u64;
        let t0 = std::time::Instant::now();
        for _ in 0..iters_plan {
            let p = plan_cp_ep_prefill_wave(&contract, &policy, &cand_cp4, 0, &[4_096; 4]).unwrap();
            if let CpEpTopologyPlan::Cp4Ep4 { partition, .. } = p {
                ck_cp4 ^= hash_partition(&partition, 16);
            }
        }
        let cp4_us = t0.elapsed().as_secs_f64() * 1e6 / iters_plan as f64;
        let ck_cp4_once =
            match plan_cp_ep_prefill_wave(&contract, &policy, &cand_cp4, 0, &[4_096; 4]).unwrap() {
                CpEpTopologyPlan::Cp4Ep4 { partition, .. } => hash_partition(&partition, 256),
                _ => unreachable!(),
            };

        // 2. DP2-CP2-EP4 two 8k prompts wave plan
        let cand_dp2 = [
            CpPrefillCandidate {
                lane_id: 10,
                prefix_len: 0,
                uncached_tokens: 8_192,
                remaining_budget: 512,
            },
            CpPrefillCandidate {
                lane_id: 20,
                prefix_len: 65_536,
                uncached_tokens: 8_192,
                remaining_budget: 512,
            },
        ];
        let mut ck_dp2 = 0u64;
        let t1 = std::time::Instant::now();
        for _ in 0..iters_plan {
            let p = plan_cp_ep_prefill_wave(&contract, &policy, &cand_dp2, 0, &[4_096; 4]).unwrap();
            if let CpEpTopologyPlan::Dp2Cp2Ep4 { partitions, .. } = p {
                ck_dp2 ^= hash_partition(&partitions[0], 8) ^ hash_partition(&partitions[1], 8);
            }
        }
        let dp2_us = t1.elapsed().as_secs_f64() * 1e6 / iters_plan as f64;
        let ck_dp2_once =
            match plan_cp_ep_prefill_wave(&contract, &policy, &cand_dp2, 0, &[4_096; 4]).unwrap() {
                CpEpTopologyPlan::Dp2Cp2Ep4 { partitions, .. } => {
                    hash_partition(&partitions[0], 256) ^ hash_partition(&partitions[1], 256)
                }
                _ => unreachable!(),
            };

        // 3. ZigZag build + 256 lookups + plan_kv_allgather_copies (16k aligned)
        let mut page_tables: BTreeMap<usize, BTreeMap<usize, u32>> = BTreeMap::new();
        for r in 0..4usize {
            let mut tbl = BTreeMap::new();
            for lp in 1_024..1_152usize {
                tbl.insert(lp, ((lp - 1_024) * 4 + r) as u32);
            }
            page_tables.insert(r, tbl);
        }
        let iters_zz = 2_000usize;
        let mut ck_zz = 0u64;
        let t2 = std::time::Instant::now();
        for _ in 0..iters_zz {
            let part = ZigZagPartition::build(&[0, 1, 2, 3], 131_072, 16_384, 128).unwrap();
            let copies = part.plan_kv_allgather_copies(7, &page_tables).unwrap();
            ck_zz ^= hash_partition(&part, 256) ^ (copies.len() as u64);
        }
        let zz_aligned_us = t2.elapsed().as_secs_f64() * 1e6 / iters_zz as f64;
        let ck_zz_once = {
            let part = ZigZagPartition::build(&[0, 1, 2, 3], 131_072, 16_384, 128).unwrap();
            let copies = part.plan_kv_allgather_copies(7, &page_tables).unwrap();
            let mut h = hash_partition(&part, 256);
            for c in &copies {
                mix(&mut h, c.src_rank as u64);
                mix(&mut h, c.dst_rank as u64);
                mix(&mut h, c.block_index as u64);
                mix(&mut h, u64::from(c.src_page_id));
                mix(&mut h, u64::from(c.dst_page_id));
            }
            h
        };

        // 4. Unaligned terminal tail (5,003 tokens) build + 256 lookups
        let iters_tail = 4_000usize;
        let mut ck_tail = 0u64;
        let t3 = std::time::Instant::now();
        for _ in 0..iters_tail {
            let part = ZigZagPartition::build(&[0, 1, 2, 3], 16_384, 5_003, 128).unwrap();
            ck_tail ^= hash_partition(&part, 256);
        }
        let zz_tail_us = t3.elapsed().as_secs_f64() * 1e6 / iters_tail as f64;
        let ck_tail_once = hash_partition(
            &ZigZagPartition::build(&[0, 1, 2, 3], 16_384, 5_003, 128).unwrap(),
            256,
        );

        // 5. ShardedKvPageMap 512k lifecycle (32 chunks = 4,096 pages + 1,024 decode pages + 16,384 locates)
        let chunks: Vec<ZigZagPartition> = (0..32usize)
            .map(|c| ZigZagPartition::build(&[0, 1, 2, 3], c * 16_384, 16_384, 128).unwrap())
            .collect();
        let mut full_tbls: BTreeMap<usize, BTreeMap<usize, u32>> = BTreeMap::new();
        for r in 0..4usize {
            let mut tbl = BTreeMap::new();
            for lp in 0..4_096usize {
                tbl.insert(lp, (lp * 4 + r) as u32);
            }
            full_tbls.insert(r, tbl);
        }
        let iters_map = 200usize;
        let mut ck_map_once = 0u64;
        let t4 = std::time::Instant::now();
        for iter in 0..iters_map {
            let mut map = ShardedKvPageMap::new(42, &[0, 1, 2, 3], 128).unwrap();
            for part in &chunks {
                map.register_partition(part, &full_tbls).unwrap();
            }
            for step in 0..1_024usize {
                let owner = map.choose_next_decode_owner();
                map.register_decode_page(4_096 + step, owner, (20_000 + step) as u32)
                    .unwrap();
            }
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            mix(&mut h, map.total_pages() as u64);
            mix(&mut h, map.max_shard_skew_pages() as u64);
            for (&r, &cnt) in map.per_rank_page_counts() {
                mix(&mut h, r as u64);
                mix(&mut h, cnt as u64);
            }
            for i in 0..16_384usize {
                let lp = (i * 97 + 13) % 5_120;
                if let Some((r, pid)) = map.locate(lp) {
                    mix(&mut h, r as u64);
                    mix(&mut h, u64::from(pid));
                }
            }
            if iter == 0 {
                ck_map_once = h;
            }
            std::hint::black_box(h);
        }
        let sharded_us = t4.elapsed().as_secs_f64() * 1e6 / iters_map as f64;
        std::hint::black_box((ck_cp4, ck_dp2, ck_zz, ck_tail));

        println!(
            "[cp_ep_bench] plan_cp4_16k={cp4_us:.2}us(ck={ck_cp4_once:#018x}) \
             plan_dp2_cp2_8k={dp2_us:.2}us(ck={ck_dp2_once:#018x}) \
             zz_aligned_16k_allgather={zz_aligned_us:.2}us(ck={ck_zz_once:#018x}) \
             zz_tail_5003={zz_tail_us:.2}us(ck={ck_tail_once:#018x}) \
             sharded_512k_lifecycle={sharded_us:.2}us(ck={ck_map_once:#018x})"
        );
    }

    #[test]
    fn zigzag_partition_matches_reference_oracle_across_degrees_page_sizes_and_swa_midpoints() {
        // Exact scalar reference matching the pre-optimization implementation.
        fn ref_build(
            subgroup_ranks: &[usize],
            chunk_start: usize,
            chunk_len: usize,
            page_tokens: usize,
        ) -> (Vec<ZigZagRankSlice>, Vec<(usize, usize)>) {
            let cp_degree = subgroup_ranks.len();
            let chunk_end = chunk_start + chunk_len;
            let first_page = chunk_start / page_tokens;
            let total_pages = chunk_len.div_ceil(page_tokens);
            let num_subchunks = cp_degree * 2;
            let base_pages = total_pages / num_subchunks;
            let rem_pages = total_pages % num_subchunks;
            let mut sub_pages = vec![base_pages; num_subchunks];
            for k in 0..rem_pages {
                let idx = if k < cp_degree {
                    k
                } else {
                    num_subchunks - 1 - (k - cp_degree)
                };
                sub_pages[idx] += 1;
            }
            let mut sub_ranges = Vec::with_capacity(num_subchunks);
            let mut sub_page_ranges = Vec::with_capacity(num_subchunks);
            let mut cur_page = first_page;
            for &pc in &sub_pages {
                let p_start = cur_page;
                let p_end = cur_page + pc;
                sub_ranges.push((
                    (p_start * page_tokens).min(chunk_end),
                    (p_end * page_tokens).min(chunk_end),
                ));
                sub_page_ranges.push((p_start, p_end));
                cur_page = p_end;
            }
            let mut logical_to_local = vec![(usize::MAX, usize::MAX); chunk_len];
            let mut slices = Vec::with_capacity(cp_degree);
            for (cp_rank, &phys_rank) in subgroup_ranks.iter().enumerate() {
                let front_subchunk = cp_rank;
                let back_subchunk = num_subchunks - 1 - cp_rank;
                let front_range = sub_ranges[front_subchunk];
                let back_range = sub_ranges[back_subchunk];
                let mut logical_positions = Vec::new();
                let mut causal_flop_units = 0u128;
                for pos in front_range.0..front_range.1 {
                    let local_idx = logical_positions.len();
                    logical_to_local[pos - chunk_start] = (phys_rank, local_idx);
                    logical_positions.push(pos as u32);
                    causal_flop_units += (pos as u128) + 1;
                }
                for pos in back_range.0..back_range.1 {
                    let local_idx = logical_positions.len();
                    logical_to_local[pos - chunk_start] = (phys_rank, local_idx);
                    logical_positions.push(pos as u32);
                    causal_flop_units += (pos as u128) + 1;
                }
                let fp = sub_page_ranges[front_subchunk];
                let bp = sub_page_ranges[back_subchunk];
                let mut owned_logical_pages = Vec::new();
                owned_logical_pages.extend(fp.0..fp.1);
                owned_logical_pages.extend(bp.0..bp.1);
                slices.push(ZigZagRankSlice {
                    rank: phys_rank,
                    cp_rank,
                    front_subchunk,
                    front_range,
                    back_subchunk,
                    back_range,
                    logical_positions,
                    owned_logical_pages,
                    swa_halos: Vec::new(),
                    causal_flop_units,
                });
            }
            for (cp_rank, slice) in slices.iter_mut().enumerate() {
                let mut halos = Vec::new();
                for range in [slice.front_range, slice.back_range] {
                    if range.0 >= range.1 || range.0 <= chunk_start {
                        continue;
                    }
                    let halo_start = range
                        .0
                        .saturating_sub(DSV41_SWA_HALO_TOKENS)
                        .max(chunk_start);
                    let halo_end = range.0;
                    let mut cur = halo_start;
                    while cur < halo_end {
                        let (src_rank, src_off) = logical_to_local[cur - chunk_start];
                        let mut span_end = cur + 1;
                        while span_end < halo_end
                            && logical_to_local[span_end - chunk_start].0 == src_rank
                        {
                            span_end += 1;
                        }
                        if src_rank != subgroup_ranks[cp_rank] {
                            halos.push(SwaHaloDependency {
                                src_rank,
                                logical_start: cur,
                                logical_end: span_end,
                                src_local_offset: src_off,
                            });
                        }
                        cur = span_end;
                    }
                }
                slice.swa_halos = halos;
            }
            (slices, logical_to_local)
        }

        // Cover C ∈ {2, 4, 8} (both inline and heap subchunk paths), high rank IDs >= 64,
        // small page_tokens < 128 so SWA-128 halos span multiple subchunks & cross the
        // `(C-1, C)` midpoint, plus aligned (pow2 & non-pow2 uniform) and unaligned tails.
        let rank_sets: [&[usize]; 4] = [
            &[0, 1],
            &[3, 1, 2, 0],
            &[64, 129, 7, 200],
            &[0, 1, 2, 3, 4, 5, 6, 7],
        ];
        for ranks in rank_sets {
            for page_tokens in [1usize, 4, 16, 32, 64, 128] {
                let c = ranks.len();
                let lengths = [
                    1,
                    page_tokens,
                    page_tokens * 2 + 1,
                    page_tokens * (c * 2),
                    page_tokens * (c * 2 * 3), // non-pow2 uniform multiple (3 * 2C pages)
                    page_tokens * (c * 2 + 3) - 1,
                ];
                for chunk_start in [0usize, page_tokens * 5] {
                    for &chunk_len in &lengths {
                        let got =
                            ZigZagPartition::build(ranks, chunk_start, chunk_len, page_tokens)
                                .expect("valid build");
                        let (want_slices, want_l2l) =
                            ref_build(ranks, chunk_start, chunk_len, page_tokens);
                        assert_eq!(
                            got.slices, want_slices,
                            "slice mismatch ranks={ranks:?} pt={page_tokens} start={chunk_start} len={chunk_len}"
                        );
                        for (rel, &want) in want_l2l.iter().enumerate() {
                            let pos = chunk_start + rel;
                            assert_eq!(
                                got.logical_to_local(pos),
                                Some(want),
                                "logical_to_local({pos}) mismatch ranks={ranks:?} pt={page_tokens} len={chunk_len}"
                            );
                        }
                        assert_eq!(got.logical_to_local(chunk_start.wrapping_sub(1)), None);
                        assert_eq!(got.logical_to_local(chunk_start + chunk_len), None);
                    }
                }
            }
        }

        // Duplicate high rank (>= 64) fails closed.
        assert!(ZigZagPartition::build(&[70, 1, 70, 2], 0, 512, 128).is_err());

        // Exact u32::MAX boundary succeeds; u32::MAX + 1 overflows fail-closed.
        let near_max_start = ((u32::MAX as usize) + 1) - 512;
        let ok_max = ZigZagPartition::build(&[0, 1], near_max_start, 512, 128)
            .expect("chunk ending exactly at u32::MAX must succeed");
        assert_eq!(
            ok_max.slices[0].logical_positions.last().copied(),
            Some(u32::MAX)
        );
        assert!(ZigZagPartition::build(&[0, 1], near_max_start, 513, 128).is_err());
    }

    #[test]
    fn sharded_kv_map_sparse_dense_and_atomic_rollback_match_oracle() {
        let ranks = [70usize, 2, 10, 5];
        let mut map = ShardedKvPageMap::new(9, &ranks, 128).expect("map init");
        let mut oracle: BTreeMap<usize, (usize, u32)> = BTreeMap::new();
        let mut counts: BTreeMap<usize, usize> = ranks.iter().map(|&r| (r, 0)).collect();

        // Register dense partition (pages 0..32) + sparse partition (pages >= DENSE_SHARDED_PAGE_LIMIT).
        let p_dense = ZigZagPartition::build(&ranks, 0, 32 * 128, 128).unwrap();
        let sparse_first_page = DENSE_SHARDED_PAGE_LIMIT + 10;
        let p_sparse =
            ZigZagPartition::build(&ranks, sparse_first_page * 128, 16 * 128, 128).unwrap();

        let mut tbls: BTreeMap<usize, BTreeMap<usize, u32>> = BTreeMap::new();
        for &r in &ranks {
            let mut t = BTreeMap::new();
            for lp in 0..32usize {
                t.insert(lp, (lp * 10 + r) as u32);
            }
            for lp in sparse_first_page..(sparse_first_page + 16) {
                t.insert(lp, (lp as u32).wrapping_mul(3).wrapping_add(r as u32));
            }
            tbls.insert(r, t);
        }

        map.register_partition(&p_dense, &tbls).expect("dense reg");
        for s in &p_dense.slices {
            for &lp in &s.owned_logical_pages {
                oracle.insert(lp, (s.rank, tbls[&s.rank][&lp]));
                *counts.get_mut(&s.rank).unwrap() += 1;
            }
        }
        map.register_partition(&p_sparse, &tbls)
            .expect("sparse reg");
        for s in &p_sparse.slices {
            for &lp in &s.owned_logical_pages {
                oracle.insert(lp, (s.rank, tbls[&s.rank][&lp]));
                *counts.get_mut(&s.rank).unwrap() += 1;
            }
        }

        // Mix dense, boundary, and sparse decode pages verifying deterministic lowest-rank tie-break.
        for (i, lp) in [
            50usize,
            DENSE_SHARDED_PAGE_LIMIT - 1,
            DENSE_SHARDED_PAGE_LIMIT,
            DENSE_SHARDED_PAGE_LIMIT + 999,
            usize::MAX,
        ]
        .into_iter()
        .enumerate()
        {
            let want_owner = *counts
                .iter()
                .min_by_key(|&(&r, &c)| (c, r))
                .map(|(r, _)| r)
                .unwrap();
            let got_owner = map.choose_next_decode_owner();
            assert_eq!(got_owner, want_owner);
            let phys = 9_000 + i as u32;
            map.register_decode_page(lp, got_owner, phys).unwrap();
            oracle.insert(lp, (got_owner, phys));
            *counts.get_mut(&got_owner).unwrap() += 1;
        }

        assert_eq!(map.total_pages(), oracle.len());
        assert_eq!(map.per_rank_page_counts(), &counts);
        for (&lp, &want) in &oracle {
            assert_eq!(map.locate(lp), Some(want));
        }
        assert_eq!(map.locate(999), None);
        assert_eq!(map.locate(DENSE_SHARDED_PAGE_LIMIT + 500), None);

        // Atomic rollback tests: unknown rank, missing page, duplicate intra-partition page,
        // and duplicate sparse page must all leave `map` byte-identical.
        let snap = map.clone();
        assert!(map.register_decode_page(usize::MAX, 2, 1).is_err());
        assert_eq!(map, snap);
        assert!(map.register_decode_page(123, 999, 1).is_err());
        assert_eq!(map, snap);

        // Missing physical page on slice 2's rank in a new partition fails atomically
        // after slices 0 and 1 have already staged.
        let p_new = ZigZagPartition::build(&ranks, 64 * 128, 16 * 128, 128).unwrap();
        let drop_rank = p_new.slices[2].rank;
        let drop_lp = p_new.slices[2].owned_logical_pages[1];
        let mut partial_tbls = BTreeMap::new();
        for &r in &ranks {
            let mut t = BTreeMap::new();
            for lp in 64..80usize {
                if !(r == drop_rank && lp == drop_lp) {
                    t.insert(lp, lp as u32);
                }
            }
            partial_tbls.insert(r, t);
        }
        assert!(map.register_partition(&p_new, &partial_tbls).is_err());
        assert_eq!(map, snap);

        // Intra-partition duplicate page fails atomically.
        let mut dup_part = p_new.clone();
        dup_part.slices[1].owned_logical_pages[0] = dup_part.slices[0].owned_logical_pages[0];
        let mut full_new_tbls = BTreeMap::new();
        for &r in &ranks {
            let mut t = BTreeMap::new();
            for lp in 64..80usize {
                t.insert(lp, lp as u32);
            }
            full_new_tbls.insert(r, t);
        }
        assert!(map.register_partition(&dup_part, &full_new_tbls).is_err());
        assert_eq!(map, snap);

        // Verify `plan_kv_allgather_copies` exact error precedence (missing src page before dst page).
        let mut bad_tbls = full_new_tbls.clone();
        let first_owned = p_new.slices[0].owned_logical_pages[0];
        bad_tbls.get_mut(&ranks[0]).unwrap().remove(&first_owned);
        bad_tbls.get_mut(&ranks[1]).unwrap().remove(&first_owned);
        let err = p_new
            .plan_kv_allgather_copies(1, &bad_tbls)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("CP source rank"),
            "expected source error before dest error, got: {err}"
        );
    }
}
