//! Position-Independent Block-Composable MLA KV ("CacheBlend-for-MLA").
//!
//! **Model scope (fail-closed):** This module targets **decoupled-RoPE MLA**
//! architectures (such as DeepSeek-V3 and DeepSeek-V4) that store each KV token
//! per layer as separate `(c_kv: 512 dim NoPE, k_pe: 64 dim RoPE)` components:
//! - **`c_kv` (`88.9%` of KV bytes):** 100% **RoPE-free (position-invariant)**
//!   compressed KV latent, reused zero-copy from immutable shared source pages.
//! - **`k_pe` (`11.1%` of KV bytes):** single shared rotary positional key,
//!   rotated **out-of-place into freshly allocated CoW destination pages** using
//!   the model's exact YaRN-adjusted `inv_freq` table so shared cached source
//!   blocks at `source_start_pos` are never mutated.
//!
//! **DeepSeek-V4.1-Flash incompatibility (explicitly guarded):** DeepSeek-V4.1-Flash
//! (`ModelType.DSV41 = 3`) stores 4 shared compressed global KV sources
//! (`kv_source_layer_ids = [2, 8, 14, 20]`: 3 ratio-2 + 1 ratio-1 = `113,920 B/page`
//! across 8 planes) as full 512-dim post-RoPE FP4 records with no decoupled `k_pe`
//! plane and ratio-2 token-pair pooling. [`ComposableMlaConfig::validate`] rejects
//! [`MlaKvFormat::PostRopeCompressedRatio2`] fail-closed.
//!
//! This module (`0` `unsafe` blocks):
//! 1. Indexes immutable, tenant- and domain-isolated, position-independent
//!    per-file / per-chunk KV spans in [`ComposableMlaRegistry`] keyed by
//!    collision-resistant SHA-256 content digests (`EMBER-MLA-BLOCK-V1`) with
//!    bounded `lru_queue` compaction.
//! 2. Plans multi-file splices ([`ComposableMlaRegistry::plan_composable_splice`])
//!    combining exact `DirectPrefix` reuse, zero-copy `c_kv` + CoW `k_pe` signed
//!    `delta_pos = pos_dst - pos_src` RoPE-rebase operations, selective sparse
//!    cross-attention (HKV) recompute budgets, and a fail-closed cost gate.
//! 3. Provides exact CPU reference oracles for the Wave 2 GPU kernels:
//!    - [`compute_yarn_inv_freq`] + [`apply_rope_delta_k_pe_f32`]: exact YaRN-aware
//!      out-of-place complex-pair rotary delta kernel satisfying
//!      `RoPE_delta(RoPE(k_raw, pos_src), pos_dst - pos_src) == RoPE(k_raw, pos_dst)`.
//!    - [`score_layer1_hkv_divergence_top_k`]: exact CacheBlend layer-1 L2
//!      deviation top-`k` token selector for selective cross-attention refresh.

#![allow(dead_code)]

use std::cmp::Reverse;
use std::collections::{HashMap, HashSet, VecDeque};

use anyhow::{ensure, Result};
use sha2::{Digest, Sha256};

/// Domain separator for collision-resistant content-block digests.
const BLOCK_DIGEST_TAG: &[u8] = b"EMBER-MLA-BLOCK-V1\0";

/// Decoupled MLA latent width (`c_kv`, RoPE-free, `88.9%` of KV page on DSV3/V4).
pub(crate) const DECOUPLED_MLA_C_KV_DIM: usize = 512;
/// Decoupled MLA positional key width (`k_pe`, RoPE-bearing, `11.1%` on DSV3/V4).
pub(crate) const DECOUPLED_MLA_K_PE_DIM: usize = 64;
/// Default DeepSeek-V3 decoupled MLA layer count.
pub(crate) const DEEPSEEK_V3_MLA_LAYERS: u64 = 61;
/// Default DeepSeek-V3/V4 RoPE base theta.
pub(crate) const DEEPSEEK_V3_ROPE_THETA: f64 = 10_000.0;

/// KV cache layout family declared by the loaded model package.
///
/// Decoupled `k_pe`-only RoPE rebasing is sound ONLY for
/// [`MlaKvFormat::DecoupledNoPeCkvKpe`] (e.g. DeepSeek-V3 / DeepSeek-V4).
/// Post-RoPE compressed / pair-pooled layouts such as DeepSeek-V4.1-Flash
/// (`kv_source_layer_ids = [2, 8, 14, 20]`, `113,920 B/page` across 8 planes,
/// full 512-dim post-RoPE FP4 records with ratio-2 token-pair pooling) are
/// rejected fail-closed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum MlaKvFormat {
    /// Separate RoPE-free `c_kv` (`512` dim) and RoPE `k_pe` (`64` dim) planes.
    DecoupledNoPeCkvKpe,
    /// Compressed post-RoPE layout with ratio-2 token-pair pooling and no
    /// decoupled `k_pe` plane (e.g. DeepSeek-V4.1-Flash). Rejected fail-closed.
    PostRopeCompressedRatio2,
}

/// YaRN rotary scaling configuration matching DeepSeek-V3 / DeepSeek-V4.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct YarnRopeParams {
    pub(crate) head_dim: usize,
    pub(crate) rope_theta: f64,
    pub(crate) factor: f64,
    pub(crate) beta_fast: f64,
    pub(crate) beta_slow: f64,
    pub(crate) original_max_position_embeddings: usize,
}

impl YarnRopeParams {
    /// Standard DeepSeek-V3 / DeepSeek-V4 YaRN `k_pe` parameters
    /// (`head_dim = 64, rope_theta = 10000, factor = 40, beta_fast = 32,
    /// beta_slow = 1, original_max_position_embeddings = 4096`).
    #[must_use]
    pub(crate) const fn deepseek_v3_default() -> Self {
        Self {
            head_dim: DECOUPLED_MLA_K_PE_DIM,
            rope_theta: DEEPSEEK_V3_ROPE_THETA,
            factor: 40.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
            original_max_position_embeddings: 4_096,
        }
    }
}

/// Compute unscaled standard RoPE inverse frequencies `theta^(-2i / head_dim)`
/// for `i in 0..head_dim/2`.
pub(crate) fn compute_standard_inv_freq(head_dim: usize, rope_theta: f64) -> Result<Vec<f64>> {
    ensure!(
        head_dim >= 2 && head_dim.is_multiple_of(2),
        "k_pe head_dim ({head_dim}) must be a positive even integer"
    );
    ensure!(
        rope_theta.is_finite() && rope_theta > 1.0,
        "rope_theta ({rope_theta}) must be finite and > 1.0"
    );
    let half = head_dim / 2;
    Ok((0..half)
        .map(|i| rope_theta.powf(-((2 * i) as f64) / (head_dim as f64)))
        .collect())
}

/// Compute exact DeepSeek-V3 / DeepSeek-V4 YaRN-blended inverse frequencies
/// `inv_freq[0..head_dim/2]`, matching `DeepseekV3YarnRotaryEmbedding`.
pub(crate) fn compute_yarn_inv_freq(params: YarnRopeParams) -> Result<Vec<f64>> {
    ensure!(
        params.head_dim >= 2 && params.head_dim.is_multiple_of(2),
        "k_pe head_dim ({}) must be a positive even integer",
        params.head_dim
    );
    ensure!(
        params.rope_theta.is_finite() && params.rope_theta > 1.0,
        "rope_theta ({}) must be finite and > 1.0",
        params.rope_theta
    );
    ensure!(
        params.factor.is_finite() && params.factor >= 1.0,
        "YaRN factor ({}) must be finite and >= 1.0",
        params.factor
    );
    ensure!(
        params.beta_fast.is_finite()
            && params.beta_slow.is_finite()
            && params.beta_fast > 0.0
            && params.beta_slow > 0.0
            && params.beta_fast >= params.beta_slow,
        "YaRN beta_fast ({}) and beta_slow ({}) must be positive with beta_fast >= beta_slow",
        params.beta_fast,
        params.beta_slow
    );
    ensure!(
        params.original_max_position_embeddings >= 2,
        "original_max_position_embeddings ({}) must be >= 2",
        params.original_max_position_embeddings
    );

    let base_inv_freq = compute_standard_inv_freq(params.head_dim, params.rope_theta)?;
    if (params.factor - 1.0).abs() < f64::EPSILON {
        return Ok(base_inv_freq);
    }

    let dim = params.head_dim as f64;
    let half = params.head_dim / 2;
    let max_pos = params.original_max_position_embeddings as f64;
    let log_base = params.rope_theta.ln();
    let find_correction_dim = |num_rotations: f64| -> f64 {
        (dim * (max_pos / (num_rotations * 2.0 * std::f64::consts::PI)).ln()) / (2.0 * log_base)
    };
    let low = find_correction_dim(params.beta_fast)
        .floor()
        .clamp(0.0, (half - 1) as f64);
    let high = find_correction_dim(params.beta_slow)
        .ceil()
        .clamp(0.0, (half - 1) as f64);
    let span = (high - low).max(1e-3);

    let mut out = Vec::with_capacity(half);
    for (i, &freq_extrap) in base_inv_freq.iter().enumerate() {
        let ramp = (((i as f64) - low) / span).clamp(0.0, 1.0);
        let freq_interp = freq_extrap / params.factor;
        // High-frequency dims (i <= low, ramp == 0) stay unscaled (extrapolation);
        // low-frequency dims (i >= high, ramp == 1) scale by 1 / factor (interpolation).
        out.push(freq_interp * ramp + freq_extrap * (1.0 - ramp));
    }
    Ok(out)
}

/// 32-byte collision-resistant SHA-256 content digest of one token block.
pub(crate) type ContentDigest = [u8; 32];

/// Compute domain-separated SHA-256 content digest over `tokens` (strictly
/// independent of absolute prompt position `pos_src`).
#[must_use]
pub(crate) fn content_digest_for_tokens(tokens: &[u32]) -> ContentDigest {
    let mut hasher = Sha256::new();
    hasher.update(BLOCK_DIGEST_TAG);
    hasher.update((tokens.len() as u64).to_le_bytes());
    let mut buf = [0u8; 512];
    for chunk in tokens.chunks(128) {
        let byte_len = chunk.len() * 4;
        for (dst, &tok) in buf[..byte_len].chunks_exact_mut(4).zip(chunk) {
            dst.copy_from_slice(&tok.to_le_bytes());
        }
        hasher.update(&buf[..byte_len]);
    }
    hasher.finalize().into()
}

/// Lookup key ensuring zero cross-model, cross-geometry, or cross-tenant reuse.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct ComposableBlockKey {
    domain: [u8; 32],
    tenant_hash: Option<[u8; 32]>,
    page_tokens: usize,
    token_len: usize,
    content_digest: ContentDigest,
}

/// Configuration for [`ComposableMlaRegistry`] and splice planning.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ComposableMlaConfig {
    /// Declared model KV format (`DecoupledNoPeCkvKpe` required; post-RoPE
    /// compressed ratio-2 layouts such as DeepSeek-V4.1-Flash are rejected
    /// fail-closed).
    pub(crate) kv_format: MlaKvFormat,
    /// Maximum cached content blocks tracked in the registry.
    pub(crate) max_blocks: usize,
    /// Maximum aggregate KV pages indexed across all cached content blocks.
    pub(crate) max_total_pages: usize,
    /// Minimum contiguous pages required for a block to be indexed/spliced
    /// (default `4` pages = `512` tokens on 128-token pages).
    pub(crate) min_splice_pages: usize,
    /// Always-recomputed warmup tokens immediately at the start of every
    /// non-prefix spliced block seam (absorbs sudden boundary context shifts).
    pub(crate) boundary_warmup_tokens: usize,
    /// Selective sparse HKV cross-attention recompute ratio in basis points
    /// (`1_000` bps = `10%` of spliced tokens recomputed across layers `>= 1`).
    pub(crate) sparse_recompute_ratio_bps: u32,
    /// Minimum net prefill-compute reduction (`bps`, e.g. `3_500` = `35%`)
    /// required before activating composable splicing over ordinary prefill.
    pub(crate) min_net_savings_bps: u32,
    /// Equivalent prefill-token cost charged per RoPE-rebased page to account
    /// for CoW `k_pe` allocation and rotation (`~11.1%` of decoupled MLA page).
    pub(crate) rope_rebase_equiv_tokens_per_page: usize,
    /// `c_kv` bytes per KV page across all decoupled MLA layers (zero-copy).
    pub(crate) c_kv_bytes_per_page: u64,
    /// `k_pe` bytes per KV page across all decoupled MLA layers (CoW RoPE-rebase).
    pub(crate) k_pe_bytes_per_page: u64,
}

impl Default for ComposableMlaConfig {
    fn default() -> Self {
        // Decoupled MLA reference geometry (DeepSeek-V3/V4: 61 layers * 128 tokens/page
        // * FP8 bytes: c_kv = 512 dim [88.9%], k_pe = 64 dim [11.1%]).
        let c_kv_bytes_per_page = DEEPSEEK_V3_MLA_LAYERS * 128 * (DECOUPLED_MLA_C_KV_DIM as u64);
        let k_pe_bytes_per_page = DEEPSEEK_V3_MLA_LAYERS * 128 * (DECOUPLED_MLA_K_PE_DIM as u64);
        Self {
            kv_format: MlaKvFormat::DecoupledNoPeCkvKpe,
            max_blocks: 8_192,
            max_total_pages: 262_144,
            min_splice_pages: 4,
            boundary_warmup_tokens: 16,
            sparse_recompute_ratio_bps: 1_000,
            min_net_savings_bps: 3_500,
            rope_rebase_equiv_tokens_per_page: 2,
            c_kv_bytes_per_page,
            k_pe_bytes_per_page,
        }
    }
}

impl ComposableMlaConfig {
    pub(crate) fn validate(&self) -> Result<()> {
        ensure!(
            self.kv_format == MlaKvFormat::DecoupledNoPeCkvKpe,
            "composable k_pe-only RoPE rebasing requires MlaKvFormat::DecoupledNoPeCkvKpe \
             (DSV3/DSV4); post-RoPE compressed ratio-2 layouts such as DeepSeek-V4.1-Flash \
             (8-plane 113,920 B/page full post-RoPE FP4 records) are unsupported"
        );
        ensure!(self.max_blocks >= 1, "max_blocks must be >= 1");
        ensure!(self.max_total_pages >= 1, "max_total_pages must be >= 1");
        ensure!(self.min_splice_pages >= 1, "min_splice_pages must be >= 1");
        ensure!(
            self.sparse_recompute_ratio_bps <= 5_000,
            "sparse_recompute_ratio_bps ({}) must be <= 5000 (50%)",
            self.sparse_recompute_ratio_bps
        );
        ensure!(
            self.min_net_savings_bps <= 10_000,
            "min_net_savings_bps ({}) must be <= 10000",
            self.min_net_savings_bps
        );
        Ok(())
    }
}

/// Registration input for one immutable, page-aligned MLA content block
/// (e.g., one cached source file, system doc, or tool output).
#[derive(Debug, Clone)]
pub(crate) struct RegisterComposableBlock<'a> {
    pub(crate) domain: [u8; 32],
    pub(crate) tenant_hash: Option<[u8; 32]>,
    pub(crate) page_tokens: usize,
    /// Original start position `pos_src` where this block's `k_pe` was encoded.
    pub(crate) source_start_pos: usize,
    /// Exact token slice of this block (`len == kv_pages.len() * page_tokens`).
    pub(crate) tokens: &'a [u32],
    /// Physical KV page IDs holding this block's `(c_kv, k_pe)` pages.
    pub(crate) kv_pages: Vec<u64>,
    /// Optional known structural/high-salience token offsets inside `0..tokens.len()`.
    pub(crate) boundary_salience_offsets: Vec<u16>,
}

/// Stored metadata for one position-independent cached MLA content block.
#[derive(Debug, Clone)]
pub(crate) struct ComposableBlockRecord {
    pub(crate) block_id: u64,
    key: ComposableBlockKey,
    pub(crate) source_start_pos: usize,
    pub(crate) kv_pages: Vec<u64>,
    pub(crate) boundary_salience_offsets: Vec<u16>,
    pub(crate) pin_count: u32,
    pub(crate) hit_count: u64,
    lru_epoch: u64,
}

impl ComposableBlockRecord {
    #[inline]
    #[must_use]
    pub(crate) fn token_len(&self) -> usize {
        self.key.token_len
    }

    #[inline]
    #[must_use]
    pub(crate) fn page_count(&self) -> usize {
        self.kv_pages.len()
    }

    #[inline]
    #[must_use]
    pub(crate) fn content_digest(&self) -> ContentDigest {
        self.key.content_digest
    }
}

/// Caller-supplied candidate chunk span `(start_token, end_token)` (e.g., file
/// boundaries extracted from repository context or tool-result frames).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PromptChunkSpan {
    pub(crate) start_token: usize,
    pub(crate) end_token: usize,
}

/// Single step in an assembled [`ComposableSplicePlan`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum SpliceOp {
    /// Exact strict-prefix reuse (`0..end_token`): `0` RoPE rotation, `0` HKV recompute.
    DirectPrefix {
        target_start: usize,
        token_len: usize,
    },
    /// Position-independent cached decoupled-MLA block spliced at `target_start`:
    /// `c_kv` (`88.9%`) is read zero-copy from immutable `src_kv_pages`, while
    /// whenever `needs_rope_rebase == true`, `k_pe` (`11.1%`) MUST be rotated
    /// out-of-place by `delta_pos` into `cow_k_pe_pages_required` freshly
    /// allocated Copy-on-Write destination pages (NEVER mutating `src_kv_pages`
    /// in-place, preserving `source_start` for concurrent/future readers).
    RebasedMlaBlock {
        block_id: u64,
        target_start: usize,
        source_start: usize,
        delta_pos: i64,
        token_len: usize,
        /// Immutable shared source KV pages (`c_kv` read zero-copy; `k_pe` read-only).
        src_kv_pages: Vec<u64>,
        needs_rope_rebase: bool,
        /// True iff the executor MUST allocate fresh CoW destination `k_pe`
        /// pages before applying [`apply_rope_delta_k_pe_f32`] (`== needs_rope_rebase`).
        needs_cow_k_pe_pages: bool,
        /// Exact number of fresh CoW destination `k_pe` pages to allocate (`0` when `delta_pos == 0`).
        cow_k_pe_pages_required: usize,
        warmup_tokens: usize,
        sparse_recompute_budget: usize,
        c_kv_zero_copy_bytes: u64,
        k_pe_rebase_bytes: u64,
    },
    /// Uncached cold gap that must run normal full prefill.
    ColdPrefill {
        target_start: usize,
        token_len: usize,
    },
}

/// Complete splice, RoPE-delta, and selective sparse-recompute plan for one prompt.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ComposableSplicePlan {
    /// True iff composable splicing beats ordinary prefix+prefill by at least
    /// `config.min_net_savings_bps` (fail-closed otherwise).
    pub(crate) worth_splice: bool,
    pub(crate) prompt_tokens: usize,
    pub(crate) strict_prefix_tokens: usize,
    pub(crate) spliced_reuse_tokens: usize,
    pub(crate) cold_gap_tokens: usize,
    pub(crate) sparse_recompute_tokens: usize,
    pub(crate) rope_rebase_pages: usize,
    /// Total fresh CoW destination `k_pe` pages required so cached source blocks
    /// are never mutated in-place (`== rope_rebase_pages`).
    pub(crate) total_cow_k_pe_pages_required: usize,
    pub(crate) rope_rebase_equiv_tokens: usize,
    pub(crate) c_kv_zero_copy_bytes: u64,
    pub(crate) k_pe_rebase_bytes: u64,
    /// Net prefill compute reduction relative to uncached suffix (`prompt - strict_prefix`).
    pub(crate) net_savings_bps: u32,
    /// Effective prefill speedup multiplier on the uncached suffix (`>= 1.0`).
    pub(crate) effective_suffix_speedup_x: f64,
    pub(crate) ops: Vec<SpliceOp>,
}

/// Cumulative registry diagnostics snapshot.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct ComposableRegistryStats {
    pub(crate) live_blocks: usize,
    pub(crate) live_pages: usize,
    pub(crate) inserts_total: u64,
    pub(crate) evictions_total: u64,
    pub(crate) page_invalidations_total: u64,
    pub(crate) tenant_purges_total: u64,
    pub(crate) splice_plans_accepted: u64,
    pub(crate) splice_plans_rejected_cost: u64,
    pub(crate) spliced_tokens_total: u64,
}

type FastU64Map<V> = HashMap<u64, V, crate::serve::SlotBuildHasher>;
type FastU64Set = HashSet<u64, crate::serve::SlotBuildHasher>;

/// Bounded LRU registry of immutable, position-independent MLA KV blocks.
#[derive(Debug)]
pub(crate) struct ComposableMlaRegistry {
    config: ComposableMlaConfig,
    next_block_id: u64,
    lru_clock: u64,
    live_pages: usize,
    pinned_blocks: usize,
    pinned_pages: usize,
    records: FastU64Map<ComposableBlockRecord>,
    by_key: HashMap<ComposableBlockKey, u64>,
    page_to_blocks: FastU64Map<Vec<u64>>,
    lru_queue: VecDeque<(u64, u64)>,
    stats: ComposableRegistryStats,
}

impl Default for ComposableMlaRegistry {
    fn default() -> Self {
        Self::new(ComposableMlaConfig::default()).expect("default ComposableMlaConfig is valid")
    }
}

impl ComposableMlaRegistry {
    pub(crate) fn new(config: ComposableMlaConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self {
            config,
            next_block_id: 1,
            lru_clock: 0,
            live_pages: 0,
            pinned_blocks: 0,
            pinned_pages: 0,
            records: FastU64Map::default(),
            by_key: HashMap::new(),
            page_to_blocks: FastU64Map::default(),
            lru_queue: VecDeque::new(),
            stats: ComposableRegistryStats::default(),
        })
    }

    #[inline]
    #[must_use]
    pub(crate) fn config(&self) -> ComposableMlaConfig {
        self.config
    }

    #[must_use]
    pub(crate) fn stats(&self) -> ComposableRegistryStats {
        ComposableRegistryStats {
            live_blocks: self.records.len(),
            live_pages: self.live_pages,
            ..self.stats
        }
    }

    /// Register one immutable, page-aligned MLA content block, returning its
    /// `block_id` (`None` if smaller than `min_splice_pages`, larger than total
    /// budget, or all existing blocks are pinned and cannot be evicted).
    pub(crate) fn register_block(
        &mut self,
        req: RegisterComposableBlock<'_>,
    ) -> Result<Option<u64>> {
        ensure!(req.page_tokens >= 1, "page_tokens must be >= 1");
        ensure!(
            req.tokens.len() == req.kv_pages.len().saturating_mul(req.page_tokens),
            "block token length ({}) must equal kv_pages.len() ({}) * page_tokens ({})",
            req.tokens.len(),
            req.kv_pages.len(),
            req.page_tokens
        );
        let page_count = req.kv_pages.len();
        if page_count < self.config.min_splice_pages || page_count > self.config.max_total_pages {
            return Ok(None);
        }

        let key = ComposableBlockKey {
            domain: req.domain,
            tenant_hash: req.tenant_hash,
            page_tokens: req.page_tokens,
            token_len: req.tokens.len(),
            content_digest: content_digest_for_tokens(req.tokens),
        };

        if let Some(&existing_id) = self.by_key.get(&key) {
            self.touch_lru(existing_id);
            return Ok(Some(existing_id));
        }

        if !self.ensure_capacity_for(page_count) {
            return Ok(None);
        }

        let block_id = self.next_block_id;
        self.next_block_id = self.next_block_id.saturating_add(1);
        self.lru_clock = self.lru_clock.saturating_add(1);
        let epoch = self.lru_clock;

        for &pid in &req.kv_pages {
            self.page_to_blocks.entry(pid).or_default().push(block_id);
        }
        self.live_pages = self.live_pages.saturating_add(page_count);
        self.by_key.insert(key, block_id);
        self.lru_queue.push_back((block_id, epoch));
        self.records.insert(
            block_id,
            ComposableBlockRecord {
                block_id,
                key,
                source_start_pos: req.source_start_pos,
                kv_pages: req.kv_pages,
                boundary_salience_offsets: req.boundary_salience_offsets,
                pin_count: 0,
                hit_count: 0,
                lru_epoch: epoch,
            },
        );
        self.stats.inserts_total = self.stats.inserts_total.saturating_add(1);
        Ok(Some(block_id))
    }

    /// Pin a cached block so LRU eviction cannot reclaim it during active splice.
    pub(crate) fn pin_block(&mut self, block_id: u64) -> bool {
        let Some(rec) = self.records.get_mut(&block_id) else {
            return false;
        };
        if rec.pin_count == 0 {
            self.pinned_blocks = self.pinned_blocks.saturating_add(1);
            self.pinned_pages = self.pinned_pages.saturating_add(rec.kv_pages.len());
        }
        rec.pin_count = rec.pin_count.saturating_add(1);
        true
    }

    /// Release a pin previously acquired by [`Self::pin_block`].
    pub(crate) fn unpin_block(&mut self, block_id: u64) -> bool {
        let Some(rec) = self.records.get_mut(&block_id) else {
            return false;
        };
        if rec.pin_count == 0 {
            return true;
        }
        rec.pin_count -= 1;
        if rec.pin_count == 0 {
            self.pinned_blocks = self.pinned_blocks.saturating_sub(1);
            self.pinned_pages = self.pinned_pages.saturating_sub(rec.kv_pages.len());
        }
        true
    }

    /// Immediately invalidate every cached block referencing any physical page
    /// ID in `evicted_pages` (e.g. when KV pool or VMM reclaims a page).
    pub(crate) fn invalidate_page_ids(&mut self, evicted_pages: &[u64]) -> usize {
        let mut doomed = FastU64Set::default();
        for &pid in evicted_pages {
            if let Some(ids) = self.page_to_blocks.get(&pid) {
                for &id in ids {
                    doomed.insert(id);
                }
            }
        }
        let mut removed = 0usize;
        for id in doomed {
            if self.remove_block(id) {
                removed += 1;
            }
        }
        self.stats.page_invalidations_total = self
            .stats
            .page_invalidations_total
            .saturating_add(removed as u64);
        removed
    }

    /// Purge all cached blocks belonging to `tenant_hash` (strict tenant delete).
    pub(crate) fn purge_tenant(&mut self, tenant_hash: [u8; 32]) -> usize {
        let doomed: Vec<u64> = self
            .records
            .values()
            .filter(|r| r.key.tenant_hash == Some(tenant_hash))
            .map(|r| r.block_id)
            .collect();
        let mut removed = 0usize;
        for id in doomed {
            if self.remove_block(id) {
                removed += 1;
            }
        }
        self.stats.tenant_purges_total = self.stats.tenant_purges_total.saturating_add(1);
        removed
    }

    /// Plan a multi-file, position-independent MLA KV splice over `tokens`
    /// beyond any already-matched `strict_prefix_tokens`, evaluating semantic
    /// `candidate_spans` (e.g., file/tool boundaries) plus aligned fallback
    /// windows against this registry.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn plan_composable_splice(
        &mut self,
        domain: [u8; 32],
        tenant_hash: Option<[u8; 32]>,
        page_tokens: usize,
        tokens: &[u32],
        strict_prefix_tokens: usize,
        candidate_spans: &[PromptChunkSpan],
    ) -> Result<ComposableSplicePlan> {
        ensure!(page_tokens >= 1, "page_tokens must be >= 1");
        let prompt_len = tokens.len();
        let prefix_len = strict_prefix_tokens.min(prompt_len);
        // Must leave at least 1 suffix token for next-token sampling parity.
        let max_splice_end = prompt_len.saturating_sub(1);

        let mut ops = Vec::new();
        if prefix_len > 0 {
            ops.push(SpliceOp::DirectPrefix {
                target_start: 0,
                token_len: prefix_len,
            });
        }

        // Normalize and sort caller-provided candidate spans strictly past `prefix_len`.
        let mut spans: Vec<PromptChunkSpan> = candidate_spans
            .iter()
            .copied()
            .filter(|s| {
                s.start_token >= prefix_len
                    && s.end_token <= max_splice_end
                    && s.end_token > s.start_token
                    && (s.end_token - s.start_token).is_multiple_of(page_tokens)
            })
            .collect();
        spans.sort_unstable_by_key(|s| (s.start_token, Reverse(s.end_token)));

        let mut cursor = prefix_len;
        let mut spliced_reuse_tokens = 0usize;
        let mut cold_gap_tokens = 0usize;
        let mut sparse_recompute_tokens = 0usize;
        let mut rope_rebase_pages = 0usize;
        let mut c_kv_zero_copy_bytes = 0u64;
        let mut k_pe_rebase_bytes = 0u64;
        let mut touched_ids = Vec::new();

        for span in spans {
            if span.start_token < cursor {
                continue;
            }
            let len = span.end_token - span.start_token;
            let pages = len / page_tokens;
            if pages < self.config.min_splice_pages {
                continue;
            }
            let key = ComposableBlockKey {
                domain,
                tenant_hash,
                page_tokens,
                token_len: len,
                content_digest: content_digest_for_tokens(
                    &tokens[span.start_token..span.end_token],
                ),
            };
            let Some(&block_id) = self.by_key.get(&key) else {
                continue;
            };
            let Some(rec) = self.records.get(&block_id) else {
                continue;
            };

            if span.start_token > cursor {
                let gap = span.start_token - cursor;
                ops.push(SpliceOp::ColdPrefill {
                    target_start: cursor,
                    token_len: gap,
                });
                cold_gap_tokens += gap;
            }

            let delta_pos = (span.start_token as i64) - (rec.source_start_pos as i64);
            let needs_rope_rebase = delta_pos != 0;
            let warmup = self.config.boundary_warmup_tokens.min(len);
            let ratio_recompute = ((len as u64)
                .saturating_mul(u64::from(self.config.sparse_recompute_ratio_bps))
                .div_ceil(10_000)) as usize;
            let sparse_budget = ratio_recompute.max(warmup).min(len);

            let block_c_kv_bytes = (pages as u64).saturating_mul(self.config.c_kv_bytes_per_page);
            let block_k_pe_bytes = if needs_rope_rebase {
                (pages as u64).saturating_mul(self.config.k_pe_bytes_per_page)
            } else {
                0
            };

            spliced_reuse_tokens += len;
            sparse_recompute_tokens += sparse_budget;
            if needs_rope_rebase {
                rope_rebase_pages += pages;
            }
            c_kv_zero_copy_bytes = c_kv_zero_copy_bytes.saturating_add(block_c_kv_bytes);
            k_pe_rebase_bytes = k_pe_rebase_bytes.saturating_add(block_k_pe_bytes);
            touched_ids.push(block_id);

            let cow_k_pe_pages_required = if needs_rope_rebase { pages } else { 0 };
            ops.push(SpliceOp::RebasedMlaBlock {
                block_id,
                target_start: span.start_token,
                source_start: rec.source_start_pos,
                delta_pos,
                token_len: len,
                src_kv_pages: rec.kv_pages.clone(),
                needs_rope_rebase,
                needs_cow_k_pe_pages: needs_rope_rebase,
                cow_k_pe_pages_required,
                warmup_tokens: warmup,
                sparse_recompute_budget: sparse_budget,
                c_kv_zero_copy_bytes: block_c_kv_bytes,
                k_pe_rebase_bytes: block_k_pe_bytes,
            });
            cursor = span.end_token;
        }

        if cursor < prompt_len {
            let tail = prompt_len - cursor;
            ops.push(SpliceOp::ColdPrefill {
                target_start: cursor,
                token_len: tail,
            });
            cold_gap_tokens += tail;
        }

        let uncached_suffix = prompt_len.saturating_sub(prefix_len);
        let rope_rebase_equiv_tokens =
            rope_rebase_pages.saturating_mul(self.config.rope_rebase_equiv_tokens_per_page);
        let effective_compute_tokens = cold_gap_tokens
            .saturating_add(sparse_recompute_tokens)
            .saturating_add(rope_rebase_equiv_tokens);

        let (net_savings_bps, effective_suffix_speedup_x) = if uncached_suffix == 0
            || spliced_reuse_tokens == 0
            || effective_compute_tokens >= uncached_suffix
        {
            (0u32, 1.0f64)
        } else {
            let saved = uncached_suffix - effective_compute_tokens;
            let bps = ((saved as u64) * 10_000 / (uncached_suffix as u64)) as u32;
            let speedup = (uncached_suffix as f64) / (effective_compute_tokens.max(1) as f64);
            (bps, speedup)
        };

        let worth_splice =
            spliced_reuse_tokens > 0 && net_savings_bps >= self.config.min_net_savings_bps;
        if worth_splice {
            for id in touched_ids {
                self.touch_lru(id);
                if let Some(rec) = self.records.get_mut(&id) {
                    rec.hit_count = rec.hit_count.saturating_add(1);
                }
            }
            self.stats.splice_plans_accepted = self.stats.splice_plans_accepted.saturating_add(1);
            self.stats.spliced_tokens_total = self
                .stats
                .spliced_tokens_total
                .saturating_add(spliced_reuse_tokens as u64);
        } else {
            self.stats.splice_plans_rejected_cost =
                self.stats.splice_plans_rejected_cost.saturating_add(1);
        }

        Ok(ComposableSplicePlan {
            worth_splice,
            prompt_tokens: prompt_len,
            strict_prefix_tokens: prefix_len,
            spliced_reuse_tokens,
            cold_gap_tokens,
            sparse_recompute_tokens,
            rope_rebase_pages,
            total_cow_k_pe_pages_required: rope_rebase_pages,
            rope_rebase_equiv_tokens,
            c_kv_zero_copy_bytes,
            k_pe_rebase_bytes,
            net_savings_bps,
            effective_suffix_speedup_x,
            ops,
        })
    }

    #[cfg(test)]
    #[inline]
    #[must_use]
    pub(crate) fn lru_queue_len(&self) -> usize {
        self.lru_queue.len()
    }

    #[cfg(test)]
    #[inline]
    #[must_use]
    pub(crate) fn pinned_counts(&self) -> (usize, usize) {
        (self.pinned_blocks, self.pinned_pages)
    }

    fn compact_lru_if_needed(&mut self) {
        let max_queue = self.records.len().saturating_mul(2).saturating_add(64);
        if self.lru_queue.len() <= max_queue {
            return;
        }
        self.lru_queue.retain(|&(id, epoch)| {
            self.records
                .get(&id)
                .is_some_and(|rec| rec.lru_epoch == epoch)
        });
    }

    fn touch_lru(&mut self, block_id: u64) {
        self.lru_clock = self.lru_clock.saturating_add(1);
        let epoch = self.lru_clock;
        if let Some(rec) = self.records.get_mut(&block_id) {
            rec.lru_epoch = epoch;
            self.lru_queue.push_back((block_id, epoch));
        }
        self.compact_lru_if_needed();
    }

    fn ensure_capacity_for(&mut self, needed_pages: usize) -> bool {
        // Fail closed before evicting any unpinned block when pinned blocks or
        // pages alone leave insufficient headroom for the incoming block.
        if self.pinned_blocks >= self.config.max_blocks
            || self.pinned_pages.saturating_add(needed_pages) > self.config.max_total_pages
        {
            return false;
        }
        let mut deferred_pinned = Vec::new();
        while self.records.len() >= self.config.max_blocks
            || self.live_pages.saturating_add(needed_pages) > self.config.max_total_pages
        {
            let Some((cand_id, cand_epoch)) = self.lru_queue.pop_front() else {
                for item in deferred_pinned.into_iter().rev() {
                    self.lru_queue.push_front(item);
                }
                return false;
            };
            let Some(rec) = self.records.get(&cand_id) else {
                continue;
            };
            if rec.lru_epoch != cand_epoch {
                continue;
            }
            if rec.pin_count > 0 {
                deferred_pinned.push((cand_id, cand_epoch));
                continue;
            }
            if self.remove_block(cand_id) {
                self.stats.evictions_total = self.stats.evictions_total.saturating_add(1);
            }
        }
        // Restore skipped pinned entries to the front in reverse so their
        // original LRU ordering relative to newer entries is preserved.
        for item in deferred_pinned.into_iter().rev() {
            self.lru_queue.push_front(item);
        }
        true
    }

    fn remove_block(&mut self, block_id: u64) -> bool {
        let Some(rec) = self.records.remove(&block_id) else {
            return false;
        };
        if rec.pin_count > 0 {
            self.pinned_blocks = self.pinned_blocks.saturating_sub(1);
            self.pinned_pages = self.pinned_pages.saturating_sub(rec.kv_pages.len());
        }
        if self.by_key.get(&rec.key).copied() == Some(block_id) {
            self.by_key.remove(&rec.key);
        }
        self.live_pages = self.live_pages.saturating_sub(rec.kv_pages.len());
        for pid in rec.kv_pages {
            if let Some(list) = self.page_to_blocks.get_mut(&pid) {
                list.retain(|&id| id != block_id);
                if list.is_empty() {
                    self.page_to_blocks.remove(&pid);
                }
            }
        }
        self.compact_lru_if_needed();
        true
    }
}

/// Exact CPU reference oracle for the Wave 2 out-of-place CoW `k_pe` RoPE-delta
/// CUDA kernel on decoupled-RoPE MLA architectures (DeepSeek-V3 / DeepSeek-V4).
///
/// Applies interleaved `(2i, 2i + 1)` complex rotary delta `R(delta_pos)` using
/// the model's exact precomputed `inv_freq` table (e.g. from
/// [`compute_yarn_inv_freq`] so long-context YaRN frequency scaling matches the
/// model bit-for-bit). Writes strictly out-of-place from immutable `src_k_pe`
/// into freshly allocated CoW destination `dst_k_pe` so shared cached source
/// pages at `pos_src` are never mutated.
pub(crate) fn apply_rope_delta_k_pe_f32(
    src_k_pe: &[f32],
    dst_k_pe: &mut [f32],
    head_dim: usize,
    delta_pos: i64,
    inv_freq: &[f64],
) -> Result<()> {
    ensure!(
        head_dim >= 2 && head_dim.is_multiple_of(2),
        "k_pe head_dim ({head_dim}) must be a positive even integer"
    );
    let half = head_dim / 2;
    ensure!(
        inv_freq.len() == half,
        "inv_freq length ({}) must equal head_dim / 2 ({half})",
        inv_freq.len()
    );
    ensure!(
        inv_freq.iter().all(|&f| f.is_finite() && f > 0.0),
        "all inv_freq entries must be finite and > 0.0"
    );
    ensure!(
        src_k_pe.len() == dst_k_pe.len(),
        "src_k_pe length ({}) must equal dst_k_pe length ({})",
        src_k_pe.len(),
        dst_k_pe.len()
    );
    ensure!(
        src_k_pe.len().is_multiple_of(head_dim),
        "k_pe slice length ({}) must be a multiple of head_dim ({head_dim})",
        src_k_pe.len()
    );
    if delta_pos == 0 {
        dst_k_pe.copy_from_slice(src_k_pe);
        return Ok(());
    }
    if src_k_pe.is_empty() {
        return Ok(());
    }

    let delta_f64 = delta_pos as f64;
    let mut cos_tab = Vec::with_capacity(half);
    let mut sin_tab = Vec::with_capacity(half);
    for &freq in inv_freq {
        let angle = delta_f64 * freq;
        cos_tab.push(angle.cos());
        sin_tab.push(angle.sin());
    }

    for (src_tok, dst_tok) in src_k_pe
        .chunks_exact(head_dim)
        .zip(dst_k_pe.chunks_exact_mut(head_dim))
    {
        for i in 0..half {
            let x0 = f64::from(src_tok[2 * i]);
            let x1 = f64::from(src_tok[2 * i + 1]);
            let c = cos_tab[i];
            let s = sin_tab[i];
            dst_tok[2 * i] = (x0 * c - x1 * s) as f32;
            dst_tok[2 * i + 1] = (x0 * s + x1 * c) as f32;
        }
    }
    Ok(())
}

/// Exact CacheBlend layer-1 HKV-deviation top-`k` selector: given a spliced
/// block's per-token layer-1 L2 deviation scores (between freshly cross-attended
/// layer-1 KV and cached self-contained layer-1 KV), always selects the leading
/// `warmup_tokens` at the splice seam plus the highest-deviation interior
/// tokens up to `budget_tokens`, returning sorted ascending local token offsets.
pub(crate) fn score_layer1_hkv_divergence_top_k(
    token_deviations: &[f32],
    warmup_tokens: usize,
    budget_tokens: usize,
) -> Vec<usize> {
    let n = token_deviations.len();
    if n == 0 || budget_tokens == 0 {
        return Vec::new();
    }
    let cap = budget_tokens.min(n);
    let warmup = warmup_tokens.min(cap);
    let mut selected: Vec<usize> = (0..warmup).collect();
    let rem = cap - warmup;
    if rem == 0 || warmup >= n {
        return selected;
    }

    let mut interior: Vec<(usize, f32)> = token_deviations
        .iter()
        .enumerate()
        .skip(warmup)
        .map(|(idx, &score)| (idx, if score.is_finite() { score } else { 0.0 }))
        .collect();
    if interior.len() > rem {
        interior
            .select_nth_unstable_by(rem, |a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        interior.truncate(rem);
    }
    selected.extend(interior.into_iter().map(|(idx, _)| idx));
    selected.sort_unstable();
    selected
}

#[cfg(test)]
mod tests;
