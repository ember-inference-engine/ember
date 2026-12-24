//! Package parallelism metadata (TP4 default vs opt-in DP-Attention + EP-MoE).
//!
//! Legacy TP4 packages omit the `parallelism` block in `server_config`; parsing
//! defaults cleanly to tensor-parallel attention and tensor-parallel experts
//! with zero behavior change. Packages prepared with `--dp-ep` declare
//! `attention_parallel = "dp"` and `expert_parallel = "ep"` together with the
//! PCIe All-to-All wire codecs and expert-sharding layout so Ember can size
//! independent per-rank KV page pools and coordinate lockstep EP waves.

use serde_json::Value;

use crate::error::{Error, Result};

/// Attention execution topology across ranks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AttentionParallel {
    /// Tensor-parallel attention: all ranks share the same active requests and
    /// replicate the latent KV cache across cards.
    #[default]
    Tp,
    /// Data-parallel attention: each rank serves an independent partition of
    /// active requests with its own rank-local KV cache pool (`W×` KV capacity).
    Dp,
}

/// Routed MoE execution topology across ranks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ExpertParallel {
    /// Tensor-parallel MoE: every rank holds `N / W` columns of every expert
    /// and synchronizes via PCIe All-Reduce.
    #[default]
    Tp,
    /// Expert-parallel MoE: each rank holds `E / W` full-width experts and
    /// exchanges deduplicated token payloads via PCIe All-to-All.
    Ep,
}

/// Wire quantization codec used by `PCIeEpAllToAll` dispatch/combine phases.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EpCodec {
    /// Native SM120 MXFP4 (`E2M1` + `UE8M0`/32), 2,752 B/token at `H = 5120`.
    Mxfp4,
    /// Native SM120 MXFP8 (`E4M3` + `UE8M0`/32), 5,280 B/token at `H = 5120`.
    #[default]
    Mxfp8,
    /// Lossless BF16 wire transport, 10,240 B/token at `H = 5120`.
    Bf16,
}

impl EpCodec {
    /// Canonical lowercase name matching `server_config.parallelism` and `PreparationManifest`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Mxfp4 => "mxfp4",
            Self::Mxfp8 => "mxfp8",
            Self::Bf16 => "bf16",
        }
    }
    /// Parse a wire codec name from `server_config.parallelism`.
    pub fn parse(raw: &str) -> Result<Self> {
        match raw {
            "mxfp4" => Ok(Self::Mxfp4),
            "mxfp8" => Ok(Self::Mxfp8),
            "bf16" => Ok(Self::Bf16),
            other => Err(Error::Manifest(format!(
                "unknown EP wire codec {other:?}; expected 'mxfp4', 'mxfp8', or 'bf16'"
            ))),
        }
    }

    /// Bytes per hidden vector (`hidden_size` elements, multiple of 32) on the wire.
    #[must_use]
    pub const fn payload_bytes(self, hidden_size: usize) -> usize {
        match self {
            Self::Mxfp4 => hidden_size / 2 + hidden_size / 32,
            Self::Mxfp8 => hidden_size + hidden_size / 32,
            Self::Bf16 => hidden_size * 2,
        }
    }
}

/// Mapping of global expert indices `0..E` to owning EP ranks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EpExpertLayout {
    /// Rank `r` owns experts `r, r + W, r + 2W, ...` (balances hotspots).
    #[default]
    Interleaved,
    /// Rank `r` owns contiguous block `[r * (E / W) .. (r + 1) * (E / W))`.
    Contiguous,
}

impl EpExpertLayout {
    /// Canonical lowercase name matching `server_config.parallelism` and `PreparationManifest`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Interleaved => "interleaved",
            Self::Contiguous => "contiguous",
        }
    }

    /// Parse an expert-sharding layout name from `server_config.parallelism`.
    pub fn parse(raw: &str) -> Result<Self> {
        match raw {
            "interleaved" => Ok(Self::Interleaved),
            "contiguous" => Ok(Self::Contiguous),
            other => Err(Error::Manifest(format!(
                "unknown EP expert layout {other:?}; expected 'interleaved' or 'contiguous'"
            ))),
        }
    }

    /// Return the owning rank for `global_expert` across `world_size` EP ranks.
    #[must_use]
    pub const fn owner_rank(
        self,
        global_expert: usize,
        local_experts: usize,
        world_size: usize,
    ) -> usize {
        if world_size <= 1 || local_experts == 0 {
            return 0;
        }
        match self {
            Self::Interleaved => global_expert % world_size,
            Self::Contiguous => global_expert / local_experts,
        }
    }
}

/// Maximum supported heterogeneous EP receive buffer capacity (matching
/// `DeepSeek41Parameters.ep_hetero_recv_tokens <= 32768`).
pub const MAX_EP_HETERO_RECV_TOKENS: usize = 32_768;

/// Maximum concurrent lane cap a dual-mode DP-EP package may declare for its
/// embedded TP-Attention + EP-MoE narrow graph family.
pub const MAX_DP_EP_NARROW_LANES: usize = 64;

/// Maximum supported context-parallel prefill chunk capacity (`cp4_prefill16384`,
/// matching `up-hyperflare-recipes#199` `ep_cp_prefill_max_tokens <= 16,384`).
pub const MAX_EP_CP_PREFILL_TOKENS: usize = 16_384;

/// Maximum per-rank hot-expert shadow replication slots a DP-EP package may
/// declare (`--ep-shadow-experts`, `up-hyperflare-recipes#200`, `Refs #2334`).
pub const MAX_EP_SHADOW_EXPERTS: usize = 64;

/// How a DP-EP package populated its export-time hot-expert shadow slots
/// (`ep_shadow_selection` in `PreparationManifest`, `up-hyperflare-recipes#200/#202`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EpShadowSelection {
    /// Ranked remote experts per layer by static `router_correction_bias`.
    RouterCorrectionBias,
    /// Selected remote experts from an operator-supplied `--ep-shadow-profile` JSON.
    Profile,
    /// Deterministic fallback picking the lowest remote expert IDs per layer.
    FirstK,
}

impl EpShadowSelection {
    /// Parse the canonical string form stored in preparation manifests and JSON.
    pub fn parse(raw: &str) -> Result<Self> {
        match raw {
            "router_correction_bias" => Ok(Self::RouterCorrectionBias),
            "profile" => Ok(Self::Profile),
            "first_k" => Ok(Self::FirstK),
            other => Err(Error::Manifest(format!(
                "unknown ep_shadow_selection {other:?}; expected 'router_correction_bias', 'profile', or 'first_k'"
            ))),
        }
    }

    /// Canonical string form emitted in JSON and human summaries.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RouterCorrectionBias => "router_correction_bias",
            Self::Profile => "profile",
            Self::FirstK => "first_k",
        }
    }
}

/// Signed per-layer CSF exception-record capacities (`C_l >= 16, C_l % 16 == 0`
/// on `K_l > 0` layers; `0` on `K_l == 0` layers) authorizing online 6-plane
/// P2P CSF shadow swaps with `page_bases` rebasing (`david/ember#2641 c146354`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EpShadowCsfCapacities {
    pub w13: [u32; 40],
    pub w2: [u32; 40],
}

/// Opt-in DP-EP hot-expert shadow replication contract (`--ep-shadow-experts`,
/// `up-flashinfer-lil#321`, `up-hyperflare-recipes#200/#202`, `Refs #2334`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EpShadowContract {
    /// Per-rank slot ceiling, uniform across MoE layers unless `layer_experts` is present.
    pub experts_per_rank: usize,
    /// Signed DSV4.1 main-layer slot counts, indexed by model layer (never draft).
    pub layer_experts: Option<[u8; 40]>,
    /// Optional signed CSF per-slot exception record capacities for live 6-plane P2P swaps.
    pub csf_record_capacities: Option<EpShadowCsfCapacities>,
    /// Cold-start selection policy used at export time.
    pub selection: EpShadowSelection,
    /// Optional SHA-256 digest of the `--ep-shadow-profile` JSON (`selection == Profile`,
    /// or named elastic presets pairing `selection == RouterCorrectionBias` with `layer_experts`).
    pub profile_sha256: Option<[u8; 32]>,
}

impl EpShadowContract {
    /// Construct a validated shadow-expert contract.
    pub fn new(
        experts_per_rank: usize,
        selection: EpShadowSelection,
        profile_sha256: Option<[u8; 32]>,
    ) -> Result<Self> {
        Self::new_with_layer_experts(experts_per_rank, selection, profile_sha256, None)
    }

    /// Construct and validate a shadow contract with optional per-layer slot
    /// counts, validating the full `(selection, profile_sha256, layer_experts)`
    /// tuple atomically (e.g. named elastic presets pairing
    /// `router_correction_bias` with both `ep_shadow_profile_sha256` and
    /// `ep_shadow_layer_experts`).
    pub fn new_with_layer_experts(
        experts_per_rank: usize,
        selection: EpShadowSelection,
        profile_sha256: Option<[u8; 32]>,
        layer_experts: Option<[u8; 40]>,
    ) -> Result<Self> {
        let contract = Self {
            experts_per_rank,
            layer_experts,
            csf_record_capacities: None,
            selection,
            profile_sha256,
        };
        contract.validate()?;
        Ok(contract)
    }

    /// Apply the profile's exact per-layer allocation, including zero-slot layers.
    pub fn with_layer_experts(mut self, layers: [u8; 40]) -> Result<Self> {
        self.layer_experts = Some(layers);
        self.validate()?;
        Ok(self)
    }

    /// Attach signed per-layer CSF record capacities (`w13`, `w2`) for online
    /// 6-plane P2P CSF shadow swaps.
    pub fn with_csf_record_capacities(mut self, w13: [u32; 40], w2: [u32; 40]) -> Result<Self> {
        self.csf_record_capacities = Some(EpShadowCsfCapacities { w13, w2 });
        self.validate()?;
        Ok(self)
    }

    /// Signed W13 CSF `record_capacity` for `model_layer` when declared.
    #[must_use]
    pub fn csf_w13_record_capacity(&self, model_layer: usize) -> Option<u32> {
        self.csf_record_capacities
            .and_then(|c| c.w13.get(model_layer).copied())
    }

    /// Signed W2 CSF `record_capacity` for `model_layer` when declared.
    #[must_use]
    pub fn csf_w2_record_capacity(&self, model_layer: usize) -> Option<u32> {
        self.csf_record_capacities
            .and_then(|c| c.w2.get(model_layer).copied())
    }

    /// Legacy contracts use uniform slots. Explicit profiles exclude draft layers.
    #[must_use]
    pub fn slots_for_layer(&self, model_layer: usize) -> usize {
        match &self.layer_experts {
            Some(layers) => usize::from(layers.get(model_layer).copied().unwrap_or(0)),
            None => self.experts_per_rank,
        }
    }

    /// Total weight slots on one rank. Only legacy contracts need a layer count.
    #[must_use]
    pub fn total_slots_per_rank(&self, num_layers: usize) -> usize {
        match &self.layer_experts {
            Some(layers) => layers.iter().copied().map(usize::from).sum(),
            None => num_layers.saturating_mul(self.experts_per_rank),
        }
    }

    /// Parse a 64-hex-character SHA-256 digest string into 32 raw bytes.
    pub fn parse_profile_sha256(raw: &str) -> Result<[u8; 32]> {
        if raw.len() != 64 {
            return Err(Error::Manifest(format!(
                "ep_shadow_profile_sha256 must be 64 hex characters, got length {}",
                raw.len()
            )));
        }
        let mut out = [0u8; 32];
        let bytes = raw.as_bytes();
        for (i, slot) in out.iter_mut().enumerate() {
            let hi = hex_nibble(bytes[i * 2]).ok_or_else(|| {
                Error::Manifest(format!(
                    "ep_shadow_profile_sha256 contains non-hex character at byte {}",
                    i * 2
                ))
            })?;
            let lo = hex_nibble(bytes[i * 2 + 1]).ok_or_else(|| {
                Error::Manifest(format!(
                    "ep_shadow_profile_sha256 contains non-hex character at byte {}",
                    i * 2 + 1
                ))
            })?;
            *slot = (hi << 4) | lo;
        }
        Ok(out)
    }

    /// Format `profile_sha256` as lowercase 64-character hex when present.
    #[must_use]
    pub fn profile_sha256_hex(&self) -> Option<String> {
        self.profile_sha256.map(format_sha256_hex)
    }

    /// Validate shadow slot count and selection/profile-digest invariants.
    pub fn validate(&self) -> Result<()> {
        if self.experts_per_rank == 0 || self.experts_per_rank > MAX_EP_SHADOW_EXPERTS {
            return Err(Error::Manifest(format!(
                "ep_shadow_experts ({}) must be in 1..={MAX_EP_SHADOW_EXPERTS}",
                self.experts_per_rank
            )));
        }
        if let Some(layers) = &self.layer_experts {
            if !matches!(
                self.selection,
                EpShadowSelection::Profile | EpShadowSelection::RouterCorrectionBias
            ) || self.profile_sha256.is_none()
            {
                return Err(Error::Manifest(
                    "ep_shadow_layer_experts requires ep_shadow_selection in {'profile','router_correction_bias'} and ep_shadow_profile_sha256".into(),
                ));
            }
            if self.experts_per_rank > 16 {
                return Err(Error::Manifest(format!(
                    "ep_shadow_layer_experts requires ep_shadow_experts <= 16, got {}",
                    self.experts_per_rank
                )));
            }
            for (layer, &slots) in layers.iter().enumerate() {
                if usize::from(slots) > self.experts_per_rank {
                    return Err(Error::Manifest(format!(
                        "ep_shadow_layer_experts[{layer}] ({slots}) exceeds ep_shadow_experts ({})",
                        self.experts_per_rank
                    )));
                }
            }
        }
        let allows_profile_sha = self.selection == EpShadowSelection::Profile
            || (self.selection == EpShadowSelection::RouterCorrectionBias
                && self.layer_experts.is_some());
        if self.profile_sha256.is_some() && !allows_profile_sha {
            return Err(Error::Manifest(format!(
                "ep_shadow_profile_sha256 requires ep_shadow_selection='profile' or paired ep_shadow_layer_experts with 'router_correction_bias' (got '{}')",
                self.selection.as_str()
            )));
        }
        if let Some(csf) = &self.csf_record_capacities {
            for layer in 0..40 {
                let slots = self.slots_for_layer(layer);
                for (proj, cap) in [("w13", csf.w13[layer]), ("w2", csf.w2[layer])] {
                    if slots == 0 {
                        if cap != 0 {
                            return Err(Error::Manifest(format!(
                                "ep_shadow_csf_{proj}_record_capacity[{layer}] ({cap}) must be 0 on zero-slot layer"
                            )));
                        }
                    } else if cap < 16 || !cap.is_multiple_of(16) {
                        return Err(Error::Manifest(format!(
                            "ep_shadow_csf_{proj}_record_capacity[{layer}] ({cap}) must be >= 16 and divisible by 16"
                        )));
                    }
                }
            }
        }
        Ok(())
    }

    /// JSON representation embedded inside [`ParallelismContract::to_json`].
    #[must_use]
    pub fn to_json(&self) -> Value {
        let mut map = serde_json::Map::new();
        map.insert(
            "ep_shadow_experts".into(),
            serde_json::json!(self.experts_per_rank),
        );
        map.insert(
            "ep_shadow_selection".into(),
            Value::String(self.selection.as_str().into()),
        );
        if let Some(hex) = self.profile_sha256_hex() {
            map.insert("ep_shadow_profile_sha256".into(), Value::String(hex));
        }
        if let Some(layers) = &self.layer_experts {
            map.insert(
                "ep_shadow_layer_experts".into(),
                serde_json::json!(&layers[..]),
            );
        }
        if let Some(csf) = &self.csf_record_capacities {
            map.insert(
                "ep_shadow_csf_w13_record_capacity".into(),
                serde_json::json!(&csf.w13[..]),
            );
            map.insert(
                "ep_shadow_csf_w2_record_capacity".into(),
                serde_json::json!(&csf.w2[..]),
            );
        }
        Value::Object(map)
    }
}

fn hex_nibble(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

fn format_sha256_hex(digest: [u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for b in digest {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// Bitmask bit indicating 2-rank context-parallel prefill (`DP2-CP2-EP4`,
/// `cp2_prefill{T}` over fixed contiguous rank pairs `{0,1}` & `{2,3}`).
pub const CP_GROUP_BIT_2: u8 = 1 << 0;

/// Bitmask bit indicating 4-rank context-parallel prefill (`CP4-EP4`,
/// `cp4_prefill{T}` across all 4 ranks).
pub const CP_GROUP_BIT_4: u8 = 1 << 1;

/// Opt-in context-parallel prefill contract (`--dp-ep-cp-prefill`, `Refs #2334`).
///
/// Reuses DP4-EP4's already-resident replicated 64-head attention and EP4 MoE
/// weights (`0 B` extra weight VRAM, `0 B` extra EP slab VRAM) to split single
/// cold prompts across all 4 ranks (`CP4-EP4`, `cp4_prefill{T}`) or two
/// concurrent cold prompts across fixed contiguous rank pairs `{0,1}` & `{2,3}`
/// (`DP2-CP2-EP4`, `cp2_prefill{T}`) over shared 4-rank EP4 MoE.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CpPrefillContract {
    /// Maximum total CP chunk token capacity across the largest exported CP
    /// group (e.g. `16_384` for `CP4-EP4`, `8_192` for `DP2-CP2-EP4`).
    pub max_tokens: usize,
    /// Bitmask of supported CP group sizes (`CP_GROUP_BIT_2` and/or `CP_GROUP_BIT_4`).
    pub group_sizes_mask: u8,
    /// Whether `half_b` uses Zig-Zag flipped rank order `(cp_size - 1 - cp_rank)`
    /// before un-flipping into chronological KV order (default `true`).
    pub zigzag: bool,
}

impl CpPrefillContract {
    /// Construct a validated context-parallel prefill contract from sorted
    /// unique group sizes (`[2]`, `[4]`, or `[2, 4]`).
    pub fn new(max_tokens: usize, group_sizes: &[usize], zigzag: bool) -> Result<Self> {
        if group_sizes.is_empty() {
            return Err(Error::Manifest(
                "dp_ep_cp_group_sizes must be non-empty".to_string(),
            ));
        }
        let mut mask = 0u8;
        let mut prev = 0usize;
        for &g in group_sizes {
            if g <= prev {
                return Err(Error::Manifest(format!(
                    "dp_ep_cp_group_sizes ({group_sizes:?}) must be strictly ascending without duplicates"
                )));
            }
            prev = g;
            match g {
                2 => mask |= CP_GROUP_BIT_2,
                4 => mask |= CP_GROUP_BIT_4,
                other => {
                    return Err(Error::Manifest(format!(
                        "unsupported dp_ep_cp_group_sizes entry {other}; expected 2 or 4"
                    )));
                }
            }
        }
        let contract = Self {
            max_tokens,
            group_sizes_mask: mask,
            zigzag,
        };
        if contract.max_tokens == 0 || contract.max_tokens > MAX_EP_CP_PREFILL_TOKENS {
            return Err(Error::Manifest(format!(
                "ep_cp_prefill_max_tokens ({}) must be in 1..={MAX_EP_CP_PREFILL_TOKENS}",
                contract.max_tokens
            )));
        }
        let align = 2 * contract.max_group_size();
        if !contract.max_tokens.is_multiple_of(align) {
            return Err(Error::Manifest(format!(
                "ep_cp_prefill_max_tokens ({}) must be divisible by 2 * max_cp_group ({align})",
                contract.max_tokens
            )));
        }
        Ok(contract)
    }

    /// True when this contract declares support for `cp_size`-rank CP prefill (`2` or `4`).
    #[must_use]
    pub const fn supports_group(self, cp_size: usize) -> bool {
        match cp_size {
            2 => (self.group_sizes_mask & CP_GROUP_BIT_2) != 0,
            4 => (self.group_sizes_mask & CP_GROUP_BIT_4) != 0,
            _ => false,
        }
    }

    /// Largest CP group size supported by this contract (`4` or `2`, or `0` if empty).
    #[must_use]
    pub const fn max_group_size(self) -> usize {
        if (self.group_sizes_mask & CP_GROUP_BIT_4) != 0 {
            4
        } else if (self.group_sizes_mask & CP_GROUP_BIT_2) != 0 {
            2
        } else {
            0
        }
    }

    /// Sorted ascending list of supported CP group sizes.
    #[must_use]
    pub fn group_sizes(self) -> Vec<usize> {
        let mut out = Vec::with_capacity(2);
        if self.supports_group(2) {
            out.push(2);
        }
        if self.supports_group(4) {
            out.push(4);
        }
        out
    }

    /// Validate that every declared CP group size divides `world_size` and that
    /// `max_tokens` respects alignment and global bounds.
    pub fn validate(&self, world_size: usize) -> Result<()> {
        if world_size != 2 && world_size != 4 {
            return Err(Error::Manifest(format!(
                "dp_ep_cp_prefill requires world_size 2 or 4 (got {world_size})"
            )));
        }
        let valid_bits = CP_GROUP_BIT_2 | CP_GROUP_BIT_4;
        if self.group_sizes_mask == 0 || (self.group_sizes_mask & !valid_bits) != 0 {
            return Err(Error::Manifest(format!(
                "invalid dp_ep_cp_group_sizes bitmask {:#x}",
                self.group_sizes_mask
            )));
        }
        for g in self.group_sizes() {
            if g > world_size || !world_size.is_multiple_of(g) {
                return Err(Error::Manifest(format!(
                    "dp_ep_cp_group_sizes entry {g} does not divide world_size ({world_size})"
                )));
            }
        }
        if self.max_tokens == 0 || self.max_tokens > MAX_EP_CP_PREFILL_TOKENS {
            return Err(Error::Manifest(format!(
                "ep_cp_prefill_max_tokens ({}) must be in 1..={MAX_EP_CP_PREFILL_TOKENS}",
                self.max_tokens
            )));
        }
        let align = 2 * self.max_group_size();
        if !self.max_tokens.is_multiple_of(align) {
            return Err(Error::Manifest(format!(
                "ep_cp_prefill_max_tokens ({}) must be divisible by 2 * max_cp_group ({align})",
                self.max_tokens
            )));
        }
        Ok(())
    }

    /// JSON representation embedded inside [`ParallelismContract::to_json`].
    #[must_use]
    pub fn to_json(&self) -> Value {
        serde_json::json!({
            "ep_cp_prefill_max_tokens": self.max_tokens,
            "dp_ep_cp_group_sizes": self.group_sizes(),
            "dp_ep_cp_zigzag": self.zigzag,
        })
    }
}

/// Maximum concurrent batch capacity a CP sharded-KV decode contract may declare.
pub const MAX_CP_SHARDED_KV_DECODE_BATCH: usize = MAX_DP_EP_NARROW_LANES;

/// Opt-in DP-EP context-parallel sharded-KV decode contract
/// (`--dp-ep-cp-sharded-kv-decode`, `CP4-EP4` / `CP2-EP4` page-striped KV
/// decode across `group_size` ranks, `Refs #2479`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CpShardedKvDecodeContract {
    /// Number of ranks participating in each page-striped KV shard group (`2` or `4`).
    pub group_size: usize,
    /// Bitmask of declared decode batch capacities (`bit (c - 1)` for `c in 1..=64`).
    capacities_mask: u64,
}

impl CpShardedKvDecodeContract {
    /// Construct a validated CP sharded-KV decode contract.
    pub fn new(group_size: usize, capacities: &[usize]) -> Result<Self> {
        if group_size != 2 && group_size != 4 {
            return Err(Error::Manifest(format!(
                "dp_ep_cp_sharded_kv_group_size ({group_size}) must be 2 or 4"
            )));
        }
        if capacities.is_empty() {
            return Err(Error::Manifest(
                "dp_ep_cp_sharded_kv_capacities must be non-empty".to_string(),
            ));
        }
        let mut mask = 0u64;
        for &cap in capacities {
            if cap == 0 || cap > MAX_CP_SHARDED_KV_DECODE_BATCH {
                return Err(Error::Manifest(format!(
                    "dp_ep_cp_sharded_kv_capacities entry ({cap}) must be in 1..={MAX_CP_SHARDED_KV_DECODE_BATCH}"
                )));
            }
            let bit = 1u64 << (cap - 1);
            if (mask & bit) != 0 {
                return Err(Error::Manifest(format!(
                    "duplicate dp_ep_cp_sharded_kv_capacities entry {cap}"
                )));
            }
            mask |= bit;
        }
        Ok(Self {
            group_size,
            capacities_mask: mask,
        })
    }

    /// True when this contract declares sharded-KV decode support for batch `batch`.
    #[must_use]
    pub const fn supports_capacity(self, batch: usize) -> bool {
        batch >= 1
            && batch <= MAX_CP_SHARDED_KV_DECODE_BATCH
            && (self.capacities_mask & (1u64 << (batch - 1))) != 0
    }

    /// Largest declared decode batch capacity (`0` only if empty).
    #[must_use]
    pub const fn max_capacity(self) -> usize {
        if self.capacities_mask == 0 {
            0
        } else {
            64 - self.capacities_mask.leading_zeros() as usize
        }
    }

    /// Sorted ascending list of declared decode batch capacities.
    #[must_use]
    pub fn capacities(self) -> Vec<usize> {
        let mut out = Vec::with_capacity(self.capacities_mask.count_ones() as usize);
        let mut m = self.capacities_mask;
        while m != 0 {
            let tz = m.trailing_zeros() as usize;
            out.push(tz + 1);
            m &= m - 1;
        }
        out
    }

    /// Validate that `group_size` divides `world_size` and every capacity fits
    /// within the package's narrow-mode lane cap.
    pub fn validate(&self, world_size: usize, narrow_max_lanes: usize) -> Result<()> {
        if world_size != 2 && world_size != 4 {
            return Err(Error::Manifest(format!(
                "dp_ep_cp_sharded_kv_decode requires world_size 2 or 4 (got {world_size})"
            )));
        }
        if self.group_size != 2 && self.group_size != 4 {
            return Err(Error::Manifest(format!(
                "dp_ep_cp_sharded_kv_group_size ({}) must be 2 or 4",
                self.group_size
            )));
        }
        if self.group_size > world_size || !world_size.is_multiple_of(self.group_size) {
            return Err(Error::Manifest(format!(
                "dp_ep_cp_sharded_kv_group_size ({}) does not divide world_size ({world_size})",
                self.group_size
            )));
        }
        if self.capacities_mask == 0 {
            return Err(Error::Manifest(
                "dp_ep_cp_sharded_kv_capacities must be non-empty".to_string(),
            ));
        }
        let max_cap = self.max_capacity();
        if max_cap > MAX_CP_SHARDED_KV_DECODE_BATCH {
            return Err(Error::Manifest(format!(
                "dp_ep_cp_sharded_kv_capacities max ({max_cap}) exceeds {MAX_CP_SHARDED_KV_DECODE_BATCH}"
            )));
        }
        if narrow_max_lanes > 0 && max_cap > narrow_max_lanes {
            return Err(Error::Manifest(format!(
                "dp_ep_cp_sharded_kv_capacities max ({max_cap}) exceeds narrow_mode max_lanes ({narrow_max_lanes})"
            )));
        }
        Ok(())
    }

    /// JSON representation embedded inside [`ParallelismContract::to_json`].
    #[must_use]
    pub fn to_json(&self) -> Value {
        serde_json::json!({
            "dp_ep_cp_sharded_kv_group_size": self.group_size,
            "dp_ep_cp_sharded_kv_capacities": self.capacities(),
        })
    }
}

/// Low-load execution topology embedded inside a DP-EP package.
///
/// A dual-mode package carries one resident weight image (EP-sharded routed MoE
/// plus TP-sliced dense/attention/LM-head projections) and serves low-load
/// waves with TP-Attention + EP-local-MoE (`narrow-*` graphs) while switching
/// to full DP-Attention + EP-MoE at higher concurrency.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NarrowModeContract {
    pub attention: AttentionParallel,
    pub experts: ExpertParallel,
    pub max_lanes: usize,
}

impl NarrowModeContract {
    /// Construct a validated TP-Attention + EP-MoE narrow contract for up to
    /// `max_lanes` concurrent lanes.
    pub fn tp_ep(max_lanes: usize) -> Result<Self> {
        let contract = Self {
            attention: AttentionParallel::Tp,
            experts: ExpertParallel::Ep,
            max_lanes,
        };
        contract.validate()?;
        Ok(contract)
    }

    /// Validate that the narrow topology is TP-Attention + EP-MoE with a
    /// bounded positive lane cap.
    pub fn validate(&self) -> Result<()> {
        if self.attention != AttentionParallel::Tp || self.experts != ExpertParallel::Ep {
            return Err(Error::Manifest(format!(
                "unsupported narrow_mode pairing attention={:?} experts={:?}; expected TP+EP",
                self.attention, self.experts
            )));
        }
        if self.max_lanes == 0 || self.max_lanes > MAX_DP_EP_NARROW_LANES {
            return Err(Error::Manifest(format!(
                "dp_ep_narrow_lanes ({}) must be in 1..={MAX_DP_EP_NARROW_LANES}",
                self.max_lanes
            )));
        }
        Ok(())
    }

    /// JSON representation embedded inside [`ParallelismContract::to_json`].
    #[must_use]
    pub fn to_json(&self) -> Value {
        serde_json::json!({
            "attention_parallel": "tp",
            "expert_parallel": "ep",
            "max_lanes": self.max_lanes,
        })
    }
}

/// Resolved execution topology declared by a package's `server_config`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParallelismContract {
    pub attention: AttentionParallel,
    pub experts: ExpertParallel,
    pub dp_world_size: usize,
    pub ep_world_size: usize,
    pub ep_dispatch_codec: EpCodec,
    pub ep_combine_codec: EpCodec,
    pub ep_expert_layout: EpExpertLayout,
    pub ep_ping_pong: bool,
    /// Cross-rank heterogeneous EP receive token budget (`--ep-hetero-recv-tokens`),
    /// `0` when homogeneous lockstep graphs are required.
    pub ep_hetero_recv_tokens: usize,
    /// Per-rank single-strip local token ceiling (`ep_max_local_tokens`), `0`
    /// when legacy defaults apply (`< 2048` if `ep_ping_pong`, else `<= 4096`).
    pub ep_max_local_tokens: usize,
    /// Per-strip cross-rank EP receive token budget provisioned on two-strip
    /// TBO prefill graphs (`ep_tbo_hetero_recv_tokens`), `0` when two-strip
    /// heterogeneous prefill matching is disabled.
    pub ep_tbo_hetero_recv_tokens: usize,
    /// Minimum even local token count at which prefill graphs execute two EP
    /// strips per MoE layer (`ep_prefill_tbo_min_tokens`), `0` when absent.
    pub ep_prefill_tbo_min_tokens: usize,
    /// Maximum single-strip token capacity of opt-in `FullMainOnly`
    /// co-execution prefill graphs, `0` when absent. Each signed rung also
    /// bounds its own window, including the distinct terminal captures.
    pub ep_coexec_prefill_max_tokens: usize,
    /// Optional context-parallel prefill contract (`--dp-ep-cp-prefill`,
    /// `CP4-EP4` / `DP2-CP2-EP4`, `Refs #2334`).
    pub cp_prefill: Option<CpPrefillContract>,
    /// Optional context-parallel sharded-KV decode contract
    /// (`--dp-ep-cp-sharded-kv-decode`, `CP4-EP4` / `CP2-EP4`, `Refs #2479`).
    pub cp_sharded_kv_decode: Option<CpShardedKvDecodeContract>,
    /// Optional hot-expert shadow replication contract (`--ep-shadow-experts`,
    /// `up-flashinfer-lil#321`, `up-hyperflare-recipes#200/#202`, `Refs #2334`).
    pub ep_shadow: Option<EpShadowContract>,
    /// Whether PCIe EP All-to-All kernels were exported with opt-in SM120
    /// `.L1::no_allocate` streaming BAR1 transfers (`up-flashinfer-lil#322`).
    pub ep_streaming_bar1: bool,
    /// Optional embedded low-load TP-Attention + EP-MoE graph family contract.
    pub narrow_mode: Option<NarrowModeContract>,
}

impl ParallelismContract {
    /// Default TP contract used when a package omits `server_config.parallelism`.
    #[must_use]
    pub const fn tp_default(world_size: usize) -> Self {
        let _ = world_size;
        Self {
            attention: AttentionParallel::Tp,
            experts: ExpertParallel::Tp,
            dp_world_size: 1,
            ep_world_size: 1,
            ep_dispatch_codec: EpCodec::Mxfp8,
            ep_combine_codec: EpCodec::Mxfp8,
            ep_expert_layout: EpExpertLayout::Interleaved,
            ep_ping_pong: false,
            ep_hetero_recv_tokens: 0,
            ep_max_local_tokens: 0,
            ep_tbo_hetero_recv_tokens: 0,
            ep_prefill_tbo_min_tokens: 0,
            ep_coexec_prefill_max_tokens: 0,
            cp_prefill: None,
            cp_sharded_kv_decode: None,
            ep_shadow: None,
            ep_streaming_bar1: false,
            narrow_mode: None,
        }
    }

    /// Construct a validated DP-Attention + EP-MoE contract for `world_size` ranks.
    pub fn dp_ep(
        world_size: usize,
        ep_dispatch_codec: EpCodec,
        ep_combine_codec: EpCodec,
        ep_expert_layout: EpExpertLayout,
        ep_ping_pong: bool,
    ) -> Result<Self> {
        if ep_combine_codec == EpCodec::Mxfp4 {
            return Err(Error::Manifest(
                "ep_combine_codec must be 'mxfp8' or 'bf16' (mxfp4 combine is not supported)"
                    .to_string(),
            ));
        }
        let contract = Self {
            attention: AttentionParallel::Dp,
            experts: ExpertParallel::Ep,
            dp_world_size: world_size,
            ep_world_size: world_size,
            ep_dispatch_codec,
            ep_combine_codec,
            ep_expert_layout,
            ep_ping_pong,
            ep_hetero_recv_tokens: 0,
            ep_max_local_tokens: 0,
            ep_tbo_hetero_recv_tokens: 0,
            ep_prefill_tbo_min_tokens: 0,
            ep_coexec_prefill_max_tokens: 0,
            cp_prefill: None,
            cp_sharded_kv_decode: None,
            ep_shadow: None,
            ep_streaming_bar1: false,
            narrow_mode: None,
        };
        contract.validate(world_size)?;
        Ok(contract)
    }

    /// Attach a validated `ep_hetero_recv_tokens` budget to this contract.
    pub fn with_ep_hetero_recv_tokens(mut self, tokens: usize) -> Result<Self> {
        if tokens > MAX_EP_HETERO_RECV_TOKENS {
            return Err(Error::Manifest(format!(
                "ep_hetero_recv_tokens ({tokens}) exceeds maximum {MAX_EP_HETERO_RECV_TOKENS}"
            )));
        }
        if tokens > 0 && !self.is_dp_ep() {
            return Err(Error::Manifest(
                "ep_hetero_recv_tokens requires DP-Attention + EP-MoE parallelism".to_string(),
            ));
        }
        self.ep_hetero_recv_tokens = tokens;
        Ok(self)
    }

    /// Attach validated two-strip / single-strip EP local token boundaries to
    /// this DP-EP contract.
    pub fn with_ep_tbo_contract(
        mut self,
        ep_max_local_tokens: usize,
        ep_tbo_hetero_recv_tokens: usize,
        ep_prefill_tbo_min_tokens: usize,
    ) -> Result<Self> {
        self.ep_max_local_tokens = ep_max_local_tokens;
        self.ep_tbo_hetero_recv_tokens = ep_tbo_hetero_recv_tokens;
        self.ep_prefill_tbo_min_tokens = ep_prefill_tbo_min_tokens;
        self.validate(self.dp_world_size)?;
        Ok(self)
    }

    /// Attach a validated `ep_coexec_prefill_max_tokens` ceiling (`recipes#196`)
    /// to this DP-EP contract.
    pub fn with_ep_coexec_prefill_max_tokens(mut self, max_tokens: usize) -> Result<Self> {
        self.ep_coexec_prefill_max_tokens = max_tokens;
        self.validate(self.dp_world_size)?;
        Ok(self)
    }

    /// Attach an optional validated context-parallel prefill contract
    /// (`--dp-ep-cp-prefill`, `CP4-EP4` / `DP2-CP2-EP4`) to this DP-EP contract.
    pub fn with_cp_prefill(mut self, cp: Option<CpPrefillContract>) -> Result<Self> {
        self.cp_prefill = cp;
        self.validate(self.dp_world_size)?;
        Ok(self)
    }

    /// Attach an optional validated context-parallel sharded-KV decode contract
    /// (`--dp-ep-cp-sharded-kv-decode`, `Refs #2479`) to this DP-EP contract.
    pub fn with_cp_sharded_kv_decode(
        mut self,
        sharded: Option<CpShardedKvDecodeContract>,
    ) -> Result<Self> {
        self.cp_sharded_kv_decode = sharded;
        self.validate(self.dp_world_size)?;
        Ok(self)
    }

    /// Attach an optional validated hot-expert shadow replication contract
    /// (`--ep-shadow-experts`) to this DP-EP contract.
    pub fn with_ep_shadow(mut self, shadow: Option<EpShadowContract>) -> Result<Self> {
        self.ep_shadow = shadow;
        self.validate(self.dp_world_size)?;
        Ok(self)
    }

    /// Attach the opt-in SM120 streaming BAR1 `.L1::no_allocate` flag
    /// (`up-flashinfer-lil#322`) to this DP-EP contract.
    pub fn with_ep_streaming_bar1(mut self, streaming_bar1: bool) -> Result<Self> {
        self.ep_streaming_bar1 = streaming_bar1;
        self.validate(self.dp_world_size)?;
        Ok(self)
    }

    /// Attach a validated narrow-mode contract to a DP-EP package.
    pub fn with_narrow_mode(mut self, narrow: NarrowModeContract) -> Result<Self> {
        if !self.is_dp_ep() {
            return Err(Error::Manifest(
                "narrow_mode requires DP-Attention + EP-MoE parallelism".to_string(),
            ));
        }
        narrow.validate()?;
        self.narrow_mode = Some(narrow);
        Ok(self)
    }

    /// Attach an optional narrow-mode lane cap (`0` disables narrow mode).
    pub fn with_dp_ep_narrow_lanes(mut self, max_lanes: usize) -> Result<Self> {
        if max_lanes == 0 {
            self.narrow_mode = None;
            return Ok(self);
        }
        self.with_narrow_mode(NarrowModeContract::tp_ep(max_lanes)?)
    }

    /// Human-readable one-line summary for `ember inspect` and boot logs.
    ///
    /// The heterogeneous receive budget is always named, including a signed
    /// zero: omitting it made "declared no overlap budget" and "this build
    /// never emitted the field" identical in the boot log.
    #[must_use]
    pub fn summary(&self) -> String {
        if self.is_dp_ep() {
            let pp = if self.ep_ping_pong { ", ping-pong" } else { "" };
            let hetero = format!(", hetero_recv={}", self.ep_hetero_recv_tokens);
            let max_local = if self.ep_max_local_tokens > 0 {
                format!(", max_local={}", self.ep_max_local_tokens)
            } else {
                String::new()
            };
            let tbo_hetero = if self.ep_tbo_hetero_recv_tokens > 0 {
                format!(
                    ", tbo_hetero_recv={} (min={})",
                    self.ep_tbo_hetero_recv_tokens, self.ep_prefill_tbo_min_tokens
                )
            } else if self.ep_prefill_tbo_min_tokens > 0 {
                format!(", prefill_tbo_min={}", self.ep_prefill_tbo_min_tokens)
            } else {
                String::new()
            };
            let coexec = if self.ep_coexec_prefill_max_tokens > 0 {
                format!(", coexec_prefill<={}", self.ep_coexec_prefill_max_tokens)
            } else {
                String::new()
            };
            let cp = match self.cp_prefill {
                Some(cp) => {
                    let groups = cp
                        .group_sizes()
                        .into_iter()
                        .map(|g| format!("CP{g}"))
                        .collect::<Vec<_>>()
                        .join("/");
                    let zz = if cp.zigzag { ", zigzag" } else { "" };
                    format!(", cp_prefill<={} ({groups}{zz})", cp.max_tokens)
                }
                None => String::new(),
            };
            let mut shadow = match self.ep_shadow {
                Some(sh) => match sh.profile_sha256_hex() {
                    Some(hex) => format!(
                        ", shadow={} ({}:{})",
                        sh.experts_per_rank,
                        sh.selection.as_str(),
                        &hex[..8]
                    ),
                    None => format!(
                        ", shadow={} ({})",
                        sh.experts_per_rank,
                        sh.selection.as_str()
                    ),
                },
                None => String::new(),
            };
            if let Some(sh) = &self.ep_shadow {
                if let Some(layers) = &sh.layer_experts {
                    use std::fmt::Write;
                    let active = layers.iter().filter(|&&k| k > 0).count();
                    let slots = sh.total_slots_per_rank(layers.len());
                    write!(shadow, ", shadow_layers={active}/40, shadow_slots={slots}").unwrap();
                }
            }
            let streaming = if self.ep_streaming_bar1 {
                ", streaming_bar1"
            } else {
                ""
            };
            let narrow = match self.narrow_mode {
                Some(n) => format!(", narrow<={}", n.max_lanes),
                None => String::new(),
            };
            let sharded = match self.cp_sharded_kv_decode {
                Some(sh) => {
                    let caps = sh
                        .capacities()
                        .into_iter()
                        .map(|c| c.to_string())
                        .collect::<Vec<_>>()
                        .join(",");
                    format!(", cp{}_sharded_kv_decode=[{caps}]", sh.group_size)
                }
                None => String::new(),
            };
            format!(
                "DP{}-EP{} (dispatch={}, combine={}, layout={}{pp}{hetero}{max_local}{tbo_hetero}{coexec}{cp}{shadow}{streaming}{narrow}{sharded})",
                self.dp_world_size,
                self.ep_world_size,
                self.ep_dispatch_codec.as_str(),
                self.ep_combine_codec.as_str(),
                self.ep_expert_layout.as_str(),
            )
        } else {
            "TP (replicated attention + tensor-parallel MoE)".to_string()
        }
    }

    /// Total active request slots across the fleet for a given per-rank slot count.
    ///
    /// Under DP-EP each DP rank owns an independent request-slot table and KV pool,
    /// so fleet capacity is `per_rank * dp_world_size`; under TP all ranks execute
    /// the same active batch, so fleet capacity equals `per_rank`.
    #[must_use]
    pub const fn fleet_concurrency(&self, per_rank: usize) -> usize {
        if self.is_dp_ep() {
            per_rank.saturating_mul(self.dp_world_size)
        } else {
            per_rank
        }
    }

    /// Human-readable active-slot width distinguishing per-rank and fleet totals
    /// under DP-EP (for example `"128/rank · C512 fleet"`).
    #[must_use]
    pub fn concurrency_summary(&self, per_rank: usize) -> String {
        if self.is_dp_ep() {
            format!(
                "{per_rank}/rank · C{} fleet",
                self.fleet_concurrency(per_rank)
            )
        } else {
            format!("C{per_rank}")
        }
    }

    /// JSON representation for `ember inspect --json` and `/health` telemetry.
    #[must_use]
    pub fn to_json(&self) -> Value {
        if self.is_dp_ep() {
            let mut map = serde_json::Map::new();
            map.insert("attention_parallel".into(), Value::String("dp".into()));
            map.insert("expert_parallel".into(), Value::String("ep".into()));
            map.insert(
                "dp_world_size".into(),
                serde_json::json!(self.dp_world_size),
            );
            map.insert(
                "ep_world_size".into(),
                serde_json::json!(self.ep_world_size),
            );
            map.insert(
                "ep_dispatch_codec".into(),
                Value::String(self.ep_dispatch_codec.as_str().into()),
            );
            map.insert(
                "ep_combine_codec".into(),
                Value::String(self.ep_combine_codec.as_str().into()),
            );
            map.insert(
                "ep_expert_layout".into(),
                Value::String(self.ep_expert_layout.as_str().into()),
            );
            map.insert("ep_ping_pong".into(), Value::Bool(self.ep_ping_pong));
            // Always present, including a signed zero: a consumer must be able
            // to tell "no overlap budget" from "the field was never emitted".
            map.insert(
                "ep_hetero_recv_tokens".into(),
                serde_json::json!(self.ep_hetero_recv_tokens),
            );
            if self.ep_max_local_tokens > 0 {
                map.insert(
                    "ep_max_local_tokens".into(),
                    serde_json::json!(self.ep_max_local_tokens),
                );
            }
            if self.ep_tbo_hetero_recv_tokens > 0 {
                map.insert(
                    "ep_tbo_hetero_recv_tokens".into(),
                    serde_json::json!(self.ep_tbo_hetero_recv_tokens),
                );
            }
            if self.ep_prefill_tbo_min_tokens > 0 {
                map.insert(
                    "ep_prefill_tbo_min_tokens".into(),
                    serde_json::json!(self.ep_prefill_tbo_min_tokens),
                );
            }
            if self.ep_coexec_prefill_max_tokens > 0 {
                map.insert(
                    "ep_coexec_prefill_max_tokens".into(),
                    serde_json::json!(self.ep_coexec_prefill_max_tokens),
                );
            }
            if let Some(cp) = self.cp_prefill {
                map.insert("cp_prefill".into(), cp.to_json());
            }
            if let Some(sharded) = self.cp_sharded_kv_decode {
                map.insert("dp_ep_cp_sharded_kv_decode".into(), Value::Bool(true));
                map.insert(
                    "dp_ep_cp_sharded_kv_group_size".into(),
                    serde_json::json!(sharded.group_size),
                );
                map.insert(
                    "dp_ep_cp_sharded_kv_capacities".into(),
                    serde_json::json!(sharded.capacities()),
                );
                map.insert("cp_sharded_kv_decode".into(), sharded.to_json());
            }
            if let Some(shadow) = self.ep_shadow {
                map.insert(
                    "ep_shadow_experts".into(),
                    serde_json::json!(shadow.experts_per_rank),
                );
                map.insert("ep_shadow".into(), shadow.to_json());
            }
            if self.ep_streaming_bar1 {
                map.insert("ep_streaming_bar1".into(), Value::Bool(true));
            }
            if let Some(narrow) = self.narrow_mode {
                map.insert(
                    "dp_ep_narrow_lanes".into(),
                    serde_json::json!(narrow.max_lanes),
                );
                map.insert("narrow_mode".into(), narrow.to_json());
            }
            Value::Object(map)
        } else {
            serde_json::json!({
                "attention_parallel": "tp",
                "expert_parallel": "tp",
                "dp_world_size": 1,
                "ep_world_size": 1,
            })
        }
    }

    /// Parse optional `parallelism` metadata from a package's `server_config` JSON.
    ///
    /// When the `parallelism` field is absent or `null`, returns
    /// [`Self::tp_default`] so legacy TP packages behave identically.
    pub fn from_server_config_json(config: &Value, world_size: usize) -> Result<Self> {
        let Some(section) = config.get("parallelism") else {
            return Ok(Self::tp_default(world_size));
        };
        if section.is_null() {
            return Ok(Self::tp_default(world_size));
        }
        let obj = section.as_object().ok_or_else(|| {
            Error::Manifest("server_config.parallelism must be a JSON object".to_string())
        })?;
        let attention = match obj
            .get("attention_parallel")
            .and_then(Value::as_str)
            .unwrap_or("tp")
        {
            "tp" => AttentionParallel::Tp,
            "dp" => AttentionParallel::Dp,
            other => {
                return Err(Error::Manifest(format!(
                    "unknown attention_parallel {other:?}; expected 'tp' or 'dp'"
                )));
            }
        };
        let experts = match obj
            .get("expert_parallel")
            .and_then(Value::as_str)
            .unwrap_or("tp")
        {
            "tp" => ExpertParallel::Tp,
            "ep" => ExpertParallel::Ep,
            other => {
                return Err(Error::Manifest(format!(
                    "unknown expert_parallel {other:?}; expected 'tp' or 'ep'"
                )));
            }
        };
        let dp_world_size = obj.get("dp_world_size").and_then(Value::as_u64).map_or(
            if attention == AttentionParallel::Dp {
                world_size
            } else {
                1
            },
            |v| usize::try_from(v).unwrap_or(0),
        );
        let ep_world_size = obj.get("ep_world_size").and_then(Value::as_u64).map_or(
            if experts == ExpertParallel::Ep {
                world_size
            } else {
                1
            },
            |v| usize::try_from(v).unwrap_or(0),
        );
        let ep_dispatch_codec = match obj.get("ep_dispatch_codec").and_then(Value::as_str) {
            Some(raw) => EpCodec::parse(raw)?,
            None => EpCodec::Mxfp8,
        };
        let ep_combine_codec = match obj.get("ep_combine_codec").and_then(Value::as_str) {
            Some(raw) => EpCodec::parse(raw)?,
            None => EpCodec::Mxfp8,
        };
        if ep_combine_codec == EpCodec::Mxfp4 {
            return Err(Error::Manifest(
                "ep_combine_codec must be 'mxfp8' or 'bf16' (mxfp4 combine is not supported)"
                    .to_string(),
            ));
        }
        let ep_expert_layout = match obj.get("ep_expert_layout").and_then(Value::as_str) {
            Some(raw) => EpExpertLayout::parse(raw)?,
            None => EpExpertLayout::Interleaved,
        };
        let ep_ping_pong = match obj.get("ep_ping_pong") {
            None | Some(Value::Null) => false,
            Some(Value::Bool(v)) => *v,
            Some(_) => {
                return Err(Error::Manifest(
                    "server_config.parallelism.ep_ping_pong must be a boolean".to_string(),
                ));
            }
        };
        let parse_opt_usize = |key: &str| -> Result<usize> {
            match obj.get(key) {
                None | Some(Value::Null) => Ok(0),
                Some(Value::Number(n)) => {
                    let raw = n.as_u64().ok_or_else(|| {
                        Error::Manifest(format!(
                            "server_config.parallelism.{key} must be a non-negative integer"
                        ))
                    })?;
                    usize::try_from(raw).map_err(|_| {
                        Error::Manifest(format!(
                            "server_config.parallelism.{key} ({raw}) is out of range"
                        ))
                    })
                }
                Some(_) => Err(Error::Manifest(format!(
                    "server_config.parallelism.{key} must be an integer"
                ))),
            }
        };
        let ep_hetero_recv_tokens = parse_opt_usize("ep_hetero_recv_tokens")?;
        let ep_max_local_tokens = parse_opt_usize("ep_max_local_tokens")?;
        let ep_tbo_hetero_recv_tokens = parse_opt_usize("ep_tbo_hetero_recv_tokens")?;
        let ep_prefill_tbo_min_tokens = parse_opt_usize("ep_prefill_tbo_min_tokens")?;
        let ep_coexec_prefill_max_tokens = parse_opt_usize("ep_coexec_prefill_max_tokens")?;
        let dp_ep_narrow_lanes: Option<usize> = match obj.get("dp_ep_narrow_lanes") {
            None | Some(Value::Null) => None,
            Some(Value::Number(n)) => {
                let raw = n.as_u64().ok_or_else(|| {
                    Error::Manifest(
                        "server_config.parallelism.dp_ep_narrow_lanes must be a non-negative integer"
                            .to_string(),
                    )
                })?;
                let parsed = usize::try_from(raw).map_err(|_| {
                    Error::Manifest(format!(
                        "server_config.parallelism.dp_ep_narrow_lanes ({raw}) is out of range"
                    ))
                })?;
                Some(parsed)
            }
            Some(_) => {
                return Err(Error::Manifest(
                    "server_config.parallelism.dp_ep_narrow_lanes must be an integer".to_string(),
                ));
            }
        };
        let narrow_mode = match obj.get("narrow_mode") {
            None | Some(Value::Null) => match dp_ep_narrow_lanes {
                None | Some(0) => None,
                Some(max_lanes) => Some(NarrowModeContract::tp_ep(max_lanes)?),
            },
            Some(Value::Object(narrow_obj)) => {
                let narrow_attn = match narrow_obj.get("attention_parallel") {
                    Some(Value::String(raw)) => match raw.as_str() {
                        "tp" => AttentionParallel::Tp,
                        "dp" => AttentionParallel::Dp,
                        other => {
                            return Err(Error::Manifest(format!(
                                "unknown narrow_mode.attention_parallel {other:?}; expected 'tp'"
                            )));
                        }
                    },
                    None | Some(Value::Null) => {
                        return Err(Error::Manifest(
                            "server_config.parallelism.narrow_mode requires attention_parallel"
                                .to_string(),
                        ));
                    }
                    Some(_) => {
                        return Err(Error::Manifest(
                            "server_config.parallelism.narrow_mode.attention_parallel must be a string"
                                .to_string(),
                        ));
                    }
                };
                let narrow_experts = match narrow_obj.get("expert_parallel") {
                    Some(Value::String(raw)) => match raw.as_str() {
                        "tp" => ExpertParallel::Tp,
                        "ep" => ExpertParallel::Ep,
                        other => {
                            return Err(Error::Manifest(format!(
                                "unknown narrow_mode.expert_parallel {other:?}; expected 'ep'"
                            )));
                        }
                    },
                    None | Some(Value::Null) => {
                        return Err(Error::Manifest(
                            "server_config.parallelism.narrow_mode requires expert_parallel"
                                .to_string(),
                        ));
                    }
                    Some(_) => {
                        return Err(Error::Manifest(
                            "server_config.parallelism.narrow_mode.expert_parallel must be a string"
                                .to_string(),
                        ));
                    }
                };
                let obj_max_lanes = match narrow_obj.get("max_lanes") {
                    Some(Value::Number(n)) => {
                        let raw = n.as_u64().ok_or_else(|| {
                            Error::Manifest(
                                "server_config.parallelism.narrow_mode.max_lanes must be a non-negative integer"
                                    .to_string(),
                            )
                        })?;
                        usize::try_from(raw).map_err(|_| {
                            Error::Manifest(format!(
                                "server_config.parallelism.narrow_mode.max_lanes ({raw}) is out of range"
                            ))
                        })?
                    }
                    None | Some(Value::Null) => {
                        return Err(Error::Manifest(
                            "server_config.parallelism.narrow_mode requires max_lanes".to_string(),
                        ));
                    }
                    Some(_) => {
                        return Err(Error::Manifest(
                            "server_config.parallelism.narrow_mode.max_lanes must be an integer"
                                .to_string(),
                        ));
                    }
                };
                if let Some(flat_lanes) = dp_ep_narrow_lanes {
                    if flat_lanes != obj_max_lanes {
                        return Err(Error::Manifest(format!(
                            "server_config.parallelism.dp_ep_narrow_lanes ({flat_lanes}) \
                             disagrees with narrow_mode.max_lanes ({obj_max_lanes})"
                        )));
                    }
                }
                let narrow = NarrowModeContract {
                    attention: narrow_attn,
                    experts: narrow_experts,
                    max_lanes: obj_max_lanes,
                };
                narrow.validate()?;
                Some(narrow)
            }
            Some(_) => {
                return Err(Error::Manifest(
                    "server_config.parallelism.narrow_mode must be a JSON object".to_string(),
                ));
            }
        };

        let cp_prefill = match obj.get("cp_prefill") {
            None | Some(Value::Null) => None,
            Some(Value::Object(cp_obj)) => {
                let max_tokens = match cp_obj.get("ep_cp_prefill_max_tokens") {
                    Some(Value::Number(n)) => {
                        let raw = n.as_u64().ok_or_else(|| {
                            Error::Manifest(
                                "server_config.parallelism.cp_prefill.ep_cp_prefill_max_tokens must be a non-negative integer"
                                    .to_string(),
                            )
                        })?;
                        usize::try_from(raw).map_err(|_| {
                            Error::Manifest(format!(
                                "server_config.parallelism.cp_prefill.ep_cp_prefill_max_tokens ({raw}) is out of range"
                            ))
                        })?
                    }
                    _ => {
                        return Err(Error::Manifest(
                            "server_config.parallelism.cp_prefill requires integer ep_cp_prefill_max_tokens"
                                .to_string(),
                        ));
                    }
                };
                let groups_arr = cp_obj
                    .get("dp_ep_cp_group_sizes")
                    .and_then(Value::as_array)
                    .ok_or_else(|| {
                        Error::Manifest(
                            "server_config.parallelism.cp_prefill requires array dp_ep_cp_group_sizes"
                                .to_string(),
                        )
                    })?;
                let mut groups = Vec::with_capacity(groups_arr.len());
                for item in groups_arr {
                    let raw = item.as_u64().ok_or_else(|| {
                        Error::Manifest(
                            "server_config.parallelism.cp_prefill.dp_ep_cp_group_sizes entries must be non-negative integers"
                                .to_string(),
                        )
                    })?;
                    let parsed = usize::try_from(raw).map_err(|_| {
                        Error::Manifest(format!(
                            "server_config.parallelism.cp_prefill.dp_ep_cp_group_sizes entry ({raw}) is out of range"
                        ))
                    })?;
                    groups.push(parsed);
                }
                let zigzag = match cp_obj.get("dp_ep_cp_zigzag") {
                    None | Some(Value::Null) => true,
                    Some(Value::Bool(v)) => *v,
                    Some(_) => {
                        return Err(Error::Manifest(
                            "server_config.parallelism.cp_prefill.dp_ep_cp_zigzag must be a boolean"
                                .to_string(),
                        ));
                    }
                };
                Some(CpPrefillContract::new(max_tokens, &groups, zigzag)?)
            }
            Some(_) => {
                return Err(Error::Manifest(
                    "server_config.parallelism.cp_prefill must be a JSON object".to_string(),
                ));
            }
        };

        let ep_streaming_bar1 = match obj.get("ep_streaming_bar1") {
            None | Some(Value::Null) => false,
            Some(Value::Bool(v)) => *v,
            Some(_) => {
                return Err(Error::Manifest(
                    "server_config.parallelism.ep_streaming_bar1 must be a boolean".to_string(),
                ));
            }
        };
        let flat_shadow_experts: Option<usize> = match obj.get("ep_shadow_experts") {
            None | Some(Value::Null) => None,
            Some(Value::Number(n)) => {
                let raw = n.as_u64().ok_or_else(|| {
                    Error::Manifest(
                        "server_config.parallelism.ep_shadow_experts must be a non-negative integer"
                            .to_string(),
                    )
                })?;
                let parsed = usize::try_from(raw).map_err(|_| {
                    Error::Manifest(format!(
                        "server_config.parallelism.ep_shadow_experts ({raw}) is out of range"
                    ))
                })?;
                Some(parsed)
            }
            Some(_) => {
                return Err(Error::Manifest(
                    "server_config.parallelism.ep_shadow_experts must be an integer".to_string(),
                ));
            }
        };
        let nested = match obj.get("ep_shadow") {
            None | Some(Value::Null) => None,
            Some(Value::Object(sh_obj)) => {
                let obj_experts = match sh_obj.get("ep_shadow_experts") {
                    Some(Value::Number(n)) => {
                        let raw = n.as_u64().ok_or_else(|| {
                            Error::Manifest(
                                "server_config.parallelism.ep_shadow.ep_shadow_experts must be a non-negative integer"
                                    .to_string(),
                            )
                        })?;
                        usize::try_from(raw).map_err(|_| {
                            Error::Manifest(format!(
                                "server_config.parallelism.ep_shadow.ep_shadow_experts ({raw}) is out of range"
                            ))
                        })?
                    }
                    _ => {
                        return Err(Error::Manifest(
                            "server_config.parallelism.ep_shadow requires integer ep_shadow_experts"
                                .to_string(),
                        ));
                    }
                };
                if let Some(flat_k) = flat_shadow_experts {
                    if flat_k != obj_experts {
                        return Err(Error::Manifest(format!(
                            "server_config.parallelism.ep_shadow_experts ({flat_k}) \
                             disagrees with ep_shadow.ep_shadow_experts ({obj_experts})"
                        )));
                    }
                }
                Some((sh_obj, obj_experts))
            }
            Some(_) => {
                return Err(Error::Manifest(
                    "server_config.parallelism.ep_shadow must be a JSON object".to_string(),
                ));
            }
        };
        let shadow_field = |key: &str| -> Result<Option<&Value>> {
            let flat = obj.get(key);
            let inner = nested.and_then(|(map, _)| map.get(key));
            if let (Some(a), Some(b)) = (flat, inner) {
                if a != b {
                    return Err(Error::Manifest(format!(
                        "server_config.parallelism.{key} disagrees with ep_shadow.{key}"
                    )));
                }
            }
            Ok(inner.or(flat))
        };
        let selection = shadow_field("ep_shadow_selection")?.filter(|v| !v.is_null());
        let digest = shadow_field("ep_shadow_profile_sha256")?.filter(|v| !v.is_null());
        let layers = shadow_field("ep_shadow_layer_experts")?;
        let csf_w13 = shadow_field("ep_shadow_csf_w13_record_capacity")?;
        let csf_w2 = shadow_field("ep_shadow_csf_w2_record_capacity")?;
        let ep_shadow = match nested.map(|(_, k)| k).or(flat_shadow_experts).unwrap_or(0) {
            0 if nested.is_none() => {
                for (key, value) in [
                    ("ep_shadow_selection", selection),
                    ("ep_shadow_profile_sha256", digest),
                    ("ep_shadow_layer_experts", layers),
                    ("ep_shadow_csf_w13_record_capacity", csf_w13),
                    ("ep_shadow_csf_w2_record_capacity", csf_w2),
                ] {
                    if value.is_some() {
                        return Err(Error::Manifest(format!(
                            "server_config.parallelism.{key} requires ep_shadow_experts > 0"
                        )));
                    }
                }
                None
            }
            k => {
                if selection.is_none() && (digest.is_some() || layers.is_some()) {
                    return Err(Error::Manifest(
                        "ep_shadow_profile_sha256 and ep_shadow_layer_experts require explicit ep_shadow_selection"
                            .into(),
                    ));
                }
                let sel = match selection {
                    None => EpShadowSelection::RouterCorrectionBias,
                    Some(Value::String(raw)) => EpShadowSelection::parse(raw)?,
                    _ => {
                        return Err(Error::Manifest(
                            "ep_shadow_selection must be a string".into(),
                        ))
                    }
                };
                let sha = match digest {
                    None => None,
                    Some(Value::String(raw)) => Some(EpShadowContract::parse_profile_sha256(raw)?),
                    _ => {
                        return Err(Error::Manifest(
                            "ep_shadow_profile_sha256 must be a string".into(),
                        ))
                    }
                };
                let parsed_layers = match layers {
                    None => None,
                    Some(raw) => {
                        let mut counts = [0u8; 40];
                        let values = raw
                            .as_array()
                            .filter(|v| v.len() == counts.len())
                            .ok_or_else(|| {
                                Error::Manifest(
                                    "ep_shadow_layer_experts must be an array of 40 integers"
                                        .into(),
                                )
                            })?;
                        for (layer, value) in values.iter().enumerate() {
                            counts[layer] = value
                                .as_u64()
                                .and_then(|v| u8::try_from(v).ok())
                                .ok_or_else(|| {
                                    Error::Manifest(format!(
                                        "ep_shadow_layer_experts[{layer}] must be an unsigned byte"
                                    ))
                                })?;
                        }
                        Some(counts)
                    }
                };
                let mut shadow =
                    EpShadowContract::new_with_layer_experts(k, sel, sha, parsed_layers)?;
                match (csf_w13, csf_w2) {
                    (None, None) => {}
                    (Some(raw_w13), Some(raw_w2)) => {
                        let parse_caps = |raw: &Value, key: &str| -> Result<[u32; 40]> {
                            let mut out = [0u32; 40];
                            let values = raw
                                .as_array()
                                .filter(|v| v.len() == out.len())
                                .ok_or_else(|| {
                                    Error::Manifest(format!(
                                        "{key} must be an array of 40 integers"
                                    ))
                                })?;
                            for (layer, value) in values.iter().enumerate() {
                                out[layer] = value
                                    .as_u64()
                                    .and_then(|v| u32::try_from(v).ok())
                                    .ok_or_else(|| {
                                        Error::Manifest(format!(
                                            "{key}[{layer}] must be an unsigned 32-bit integer"
                                        ))
                                    })?;
                            }
                            Ok(out)
                        };
                        let w13 = parse_caps(raw_w13, "ep_shadow_csf_w13_record_capacity")?;
                        let w2 = parse_caps(raw_w2, "ep_shadow_csf_w2_record_capacity")?;
                        shadow = shadow.with_csf_record_capacities(w13, w2)?;
                    }
                    _ => {
                        return Err(Error::Manifest(
                            "ep_shadow_csf_w13_record_capacity and ep_shadow_csf_w2_record_capacity \
                             must be declared together"
                                .into(),
                        ));
                    }
                }
                Some(shadow)
            }
        };

        let cp_sharded_kv_decode = {
            let flat_enabled = match obj.get("dp_ep_cp_sharded_kv_decode") {
                None | Some(Value::Null) => None,
                Some(Value::Bool(v)) => Some(*v),
                Some(_) => {
                    return Err(Error::Manifest(
                        "server_config.parallelism.dp_ep_cp_sharded_kv_decode must be a boolean"
                            .to_string(),
                    ));
                }
            };
            let parse_caps = |val: &Value, ctx: &str| -> Result<Vec<usize>> {
                let arr = val.as_array().ok_or_else(|| {
                    Error::Manifest(format!("{ctx} must be an array of integers"))
                })?;
                let mut caps = Vec::with_capacity(arr.len());
                for item in arr {
                    let raw = item.as_u64().ok_or_else(|| {
                        Error::Manifest(format!("{ctx} entries must be non-negative integers"))
                    })?;
                    let parsed = usize::try_from(raw).map_err(|_| {
                        Error::Manifest(format!("{ctx} entry ({raw}) is out of range"))
                    })?;
                    caps.push(parsed);
                }
                Ok(caps)
            };
            let parse_group = |val: &Value, ctx: &str| -> Result<usize> {
                let raw = val.as_u64().ok_or_else(|| {
                    Error::Manifest(format!("{ctx} must be a non-negative integer"))
                })?;
                usize::try_from(raw)
                    .map_err(|_| Error::Manifest(format!("{ctx} ({raw}) is out of range")))
            };
            let flat_group = match obj.get("dp_ep_cp_sharded_kv_group_size") {
                None | Some(Value::Null) => None,
                Some(v) => Some(parse_group(
                    v,
                    "server_config.parallelism.dp_ep_cp_sharded_kv_group_size",
                )?),
            };
            let flat_caps = match obj.get("dp_ep_cp_sharded_kv_capacities") {
                None | Some(Value::Null) => None,
                Some(v) => Some(parse_caps(
                    v,
                    "server_config.parallelism.dp_ep_cp_sharded_kv_capacities",
                )?),
            };
            let nested = match obj.get("cp_sharded_kv_decode") {
                None | Some(Value::Null) => None,
                Some(Value::Object(sh_obj)) => {
                    let g = sh_obj
                        .get("dp_ep_cp_sharded_kv_group_size")
                        .ok_or_else(|| {
                            Error::Manifest(
                                "server_config.parallelism.cp_sharded_kv_decode requires dp_ep_cp_sharded_kv_group_size"
                                    .to_string(),
                            )
                        })?;
                    let g = parse_group(
                        g,
                        "server_config.parallelism.cp_sharded_kv_decode.dp_ep_cp_sharded_kv_group_size",
                    )?;
                    let c = sh_obj
                        .get("dp_ep_cp_sharded_kv_capacities")
                        .ok_or_else(|| {
                            Error::Manifest(
                                "server_config.parallelism.cp_sharded_kv_decode requires dp_ep_cp_sharded_kv_capacities"
                                    .to_string(),
                            )
                        })?;
                    let c = parse_caps(
                        c,
                        "server_config.parallelism.cp_sharded_kv_decode.dp_ep_cp_sharded_kv_capacities",
                    )?;
                    Some(CpShardedKvDecodeContract::new(g, &c)?)
                }
                Some(_) => {
                    return Err(Error::Manifest(
                        "server_config.parallelism.cp_sharded_kv_decode must be a JSON object"
                            .to_string(),
                    ));
                }
            };
            if flat_enabled == Some(false) {
                if nested.is_some()
                    || flat_group.unwrap_or(0) > 0
                    || flat_caps.as_ref().is_some_and(|v| !v.is_empty())
                {
                    return Err(Error::Manifest(
                        "server_config.parallelism declares CP sharded-KV decode details while dp_ep_cp_sharded_kv_decode=false"
                            .to_string(),
                    ));
                }
                None
            } else if let Some(n) = nested {
                if let Some(fg) = flat_group {
                    if fg != n.group_size {
                        return Err(Error::Manifest(format!(
                            "server_config.parallelism.dp_ep_cp_sharded_kv_group_size ({fg}) disagrees with cp_sharded_kv_decode ({})",
                            n.group_size
                        )));
                    }
                }
                if let Some(ref fc) = flat_caps {
                    let parsed_flat = CpShardedKvDecodeContract::new(n.group_size, fc)?;
                    if parsed_flat != n {
                        return Err(Error::Manifest(
                            "server_config.parallelism.dp_ep_cp_sharded_kv_capacities disagrees with cp_sharded_kv_decode"
                                .to_string(),
                        ));
                    }
                }
                Some(n)
            } else if flat_enabled == Some(true) {
                let g = flat_group.ok_or_else(|| {
                    Error::Manifest(
                        "server_config.parallelism.dp_ep_cp_sharded_kv_decode=true requires dp_ep_cp_sharded_kv_group_size"
                            .to_string(),
                    )
                })?;
                let c = flat_caps.ok_or_else(|| {
                    Error::Manifest(
                        "server_config.parallelism.dp_ep_cp_sharded_kv_decode=true requires dp_ep_cp_sharded_kv_capacities"
                            .to_string(),
                    )
                })?;
                Some(CpShardedKvDecodeContract::new(g, &c)?)
            } else if flat_group.unwrap_or(0) > 0
                || flat_caps.as_ref().is_some_and(|v| !v.is_empty())
            {
                return Err(Error::Manifest(
                    "server_config.parallelism declares CP sharded-KV decode fields without dp_ep_cp_sharded_kv_decode=true"
                        .to_string(),
                ));
            } else {
                None
            }
        };

        let contract = Self {
            attention,
            experts,
            dp_world_size,
            ep_world_size,
            ep_dispatch_codec,
            ep_combine_codec,
            ep_expert_layout,
            ep_ping_pong,
            ep_hetero_recv_tokens,
            ep_max_local_tokens,
            ep_tbo_hetero_recv_tokens,
            ep_prefill_tbo_min_tokens,
            ep_coexec_prefill_max_tokens,
            cp_prefill,
            cp_sharded_kv_decode,
            ep_shadow,
            ep_streaming_bar1,
            narrow_mode,
        };
        contract.validate(world_size)?;
        Ok(contract)
    }

    /// Validate that the declared topology matches the active rank count.
    pub fn validate(&self, world_size: usize) -> Result<()> {
        if self.ep_hetero_recv_tokens > MAX_EP_HETERO_RECV_TOKENS {
            return Err(Error::Manifest(format!(
                "ep_hetero_recv_tokens ({}) exceeds maximum {MAX_EP_HETERO_RECV_TOKENS}",
                self.ep_hetero_recv_tokens
            )));
        }
        if self.ep_tbo_hetero_recv_tokens > MAX_EP_HETERO_RECV_TOKENS {
            return Err(Error::Manifest(format!(
                "ep_tbo_hetero_recv_tokens ({}) exceeds maximum {MAX_EP_HETERO_RECV_TOKENS}",
                self.ep_tbo_hetero_recv_tokens
            )));
        }
        if self.ep_max_local_tokens > MAX_EP_HETERO_RECV_TOKENS {
            return Err(Error::Manifest(format!(
                "ep_max_local_tokens ({}) exceeds maximum {MAX_EP_HETERO_RECV_TOKENS}",
                self.ep_max_local_tokens
            )));
        }
        if self.ep_prefill_tbo_min_tokens > MAX_EP_HETERO_RECV_TOKENS {
            return Err(Error::Manifest(format!(
                "ep_prefill_tbo_min_tokens ({}) exceeds maximum {MAX_EP_HETERO_RECV_TOKENS}",
                self.ep_prefill_tbo_min_tokens
            )));
        }
        if self.ep_coexec_prefill_max_tokens > MAX_EP_HETERO_RECV_TOKENS {
            return Err(Error::Manifest(format!(
                "ep_coexec_prefill_max_tokens ({}) exceeds maximum {MAX_EP_HETERO_RECV_TOKENS}",
                self.ep_coexec_prefill_max_tokens
            )));
        }
        if self.ep_prefill_tbo_min_tokens > 0 && !self.ep_prefill_tbo_min_tokens.is_multiple_of(2) {
            return Err(Error::Manifest(format!(
                "ep_prefill_tbo_min_tokens ({}) must be an even integer",
                self.ep_prefill_tbo_min_tokens
            )));
        }
        if let Some(narrow) = self.narrow_mode {
            narrow.validate()?;
        }
        match (self.attention, self.experts) {
            (AttentionParallel::Tp, ExpertParallel::Tp) => {
                if self.dp_world_size != 1 || self.ep_world_size != 1 {
                    return Err(Error::Manifest(format!(
                        "TP package must declare dp_world_size=1 and ep_world_size=1, got dp={} ep={}",
                        self.dp_world_size, self.ep_world_size
                    )));
                }
                if self.ep_hetero_recv_tokens > 0 {
                    return Err(Error::Manifest(
                        "ep_hetero_recv_tokens requires DP-Attention + EP-MoE parallelism"
                            .to_string(),
                    ));
                }
                if self.ep_max_local_tokens > 0 {
                    return Err(Error::Manifest(
                        "ep_max_local_tokens requires DP-Attention + EP-MoE parallelism"
                            .to_string(),
                    ));
                }
                if self.ep_tbo_hetero_recv_tokens > 0 {
                    return Err(Error::Manifest(
                        "ep_tbo_hetero_recv_tokens requires DP-Attention + EP-MoE parallelism"
                            .to_string(),
                    ));
                }
                if self.ep_prefill_tbo_min_tokens > 0 {
                    return Err(Error::Manifest(
                        "ep_prefill_tbo_min_tokens requires DP-Attention + EP-MoE parallelism"
                            .to_string(),
                    ));
                }
                if self.ep_coexec_prefill_max_tokens > 0 {
                    return Err(Error::Manifest(
                        "ep_coexec_prefill_max_tokens requires DP-Attention + EP-MoE parallelism"
                            .to_string(),
                    ));
                }
                if self.cp_prefill.is_some() {
                    return Err(Error::Manifest(
                        "cp_prefill requires DP-Attention + EP-MoE parallelism".to_string(),
                    ));
                }
                if self.cp_sharded_kv_decode.is_some() {
                    return Err(Error::Manifest(
                        "cp_sharded_kv_decode requires DP-Attention + EP-MoE parallelism"
                            .to_string(),
                    ));
                }
                if self.ep_shadow.is_some() {
                    return Err(Error::Manifest(
                        "ep_shadow requires DP-Attention + EP-MoE parallelism".to_string(),
                    ));
                }
                if self.ep_streaming_bar1 {
                    return Err(Error::Manifest(
                        "ep_streaming_bar1 requires DP-Attention + EP-MoE parallelism".to_string(),
                    ));
                }
                if self.narrow_mode.is_some() {
                    return Err(Error::Manifest(
                        "narrow_mode requires DP-Attention + EP-MoE parallelism".to_string(),
                    ));
                }
            }
            (AttentionParallel::Dp, ExpertParallel::Ep) => {
                if world_size < 2 {
                    return Err(Error::Manifest(format!(
                        "DP-Attention + EP-MoE requires world_size >= 2, got {world_size}"
                    )));
                }
                if self.dp_world_size != world_size || self.ep_world_size != world_size {
                    return Err(Error::Manifest(format!(
                        "DP-EP world sizes (dp={}, ep={}) must match package world_size ({world_size})",
                        self.dp_world_size, self.ep_world_size
                    )));
                }
                if self.ep_tbo_hetero_recv_tokens > 0 {
                    if self.ep_prefill_tbo_min_tokens == 0 {
                        return Err(Error::Manifest(
                            "ep_tbo_hetero_recv_tokens requires ep_prefill_tbo_min_tokens > 0"
                                .to_string(),
                        ));
                    }
                    if self.ep_max_local_tokens == 0
                        || self.ep_max_local_tokens >= self.ep_prefill_tbo_min_tokens
                    {
                        return Err(Error::Manifest(format!(
                            "ep_max_local_tokens ({}) must be positive and strictly less than \
                             ep_prefill_tbo_min_tokens ({}) when ep_tbo_hetero_recv_tokens > 0",
                            self.ep_max_local_tokens, self.ep_prefill_tbo_min_tokens
                        )));
                    }
                }
                if self.ep_coexec_prefill_max_tokens > 0 {
                    if self.ep_hetero_recv_tokens < 512 {
                        return Err(Error::Manifest(format!(
                            "ep_coexec_prefill_max_tokens ({}) requires ep_hetero_recv_tokens >= 512, got {}",
                            self.ep_coexec_prefill_max_tokens, self.ep_hetero_recv_tokens
                        )));
                    }
                    if self.ep_coexec_prefill_max_tokens > self.ep_hetero_recv_tokens {
                        return Err(Error::Manifest(format!(
                            "ep_coexec_prefill_max_tokens ({}) exceeds ep_hetero_recv_tokens ({})",
                            self.ep_coexec_prefill_max_tokens, self.ep_hetero_recv_tokens
                        )));
                    }
                }
                if let Some(cp) = self.cp_prefill {
                    cp.validate(world_size)?;
                }
                if let Some(sharded) = self.cp_sharded_kv_decode {
                    let Some(narrow) = self.narrow_mode else {
                        return Err(Error::Manifest(
                            "dp_ep_cp_sharded_kv_decode requires narrow_mode (dp_ep_narrow_lanes > 0)"
                                .to_string(),
                        ));
                    };
                    sharded.validate(world_size, narrow.max_lanes)?;
                    if let Some(cp) = self.cp_prefill {
                        if !cp.supports_group(sharded.group_size) {
                            return Err(Error::Manifest(format!(
                                "dp_ep_cp_sharded_kv_group_size ({}) is not declared in dp_ep_cp_group_sizes ({:?})",
                                sharded.group_size,
                                cp.group_sizes()
                            )));
                        }
                    }
                }
                if let Some(shadow) = self.ep_shadow {
                    shadow.validate()?;
                }
            }
            (a, e) => {
                return Err(Error::Manifest(format!(
                    "unsupported parallelism pairing attention={a:?} experts={e:?}; expected TP+TP or DP+EP"
                )));
            }
        }
        Ok(())
    }

    /// True when the package uses independent DP-Attention ranks coupled by EP-MoE.
    #[must_use]
    pub const fn is_dp_ep(&self) -> bool {
        matches!(
            (self.attention, self.experts),
            (AttentionParallel::Dp, ExpertParallel::Ep)
        )
    }

    /// True when the package was exported with cross-rank heterogeneous EP receive
    /// buffers (`--ep-hetero-recv-tokens > 0` or `--ep-tbo-hetero-recv-tokens > 0`),
    /// permitting ranks to run different compatible EP graphs concurrently when
    /// world live tokens fit the strip budget.
    #[must_use]
    pub const fn supports_hetero_dp_ep(&self) -> bool {
        self.is_dp_ep() && (self.ep_hetero_recv_tokens > 0 || self.ep_tbo_hetero_recv_tokens > 0)
    }

    /// Whether the package enables single-strip `FullMainOnly` co-execution.
    /// Terminal and non-terminal captures are discovered independently.
    #[must_use]
    pub const fn supports_coexec_prefill(&self) -> bool {
        self.is_dp_ep()
            && self.ep_coexec_prefill_max_tokens > 0
            && self.ep_hetero_recv_tokens >= 512
    }

    /// True when the package exports opt-in context-parallel prefill graphs
    /// (`CP4-EP4` `cp4_prefill{T}` and/or `DP2-CP2-EP4` `cp2_prefill{T}`).
    #[must_use]
    pub const fn supports_cp_prefill(&self) -> bool {
        self.is_dp_ep() && self.cp_prefill.is_some()
    }

    /// True when this DP-EP package supports `cp_size`-rank CP prefill (`2` or `4`).
    #[must_use]
    pub const fn supports_cp_group(&self, cp_size: usize) -> bool {
        match self.cp_prefill {
            Some(cp) if self.is_dp_ep() => cp.supports_group(cp_size),
            _ => false,
        }
    }

    /// Maximum CP chunk token capacity declared by this package, or `0` when disabled.
    #[must_use]
    pub const fn ep_cp_prefill_max_tokens(&self) -> usize {
        match self.cp_prefill {
            Some(cp) if self.is_dp_ep() => cp.max_tokens,
            _ => 0,
        }
    }

    /// True when the package embeds a low-load TP-Attention + EP-MoE narrow
    /// graph family alongside its wide DP-Attention + EP-MoE graphs.
    #[must_use]
    pub const fn supports_narrow_mode(&self) -> bool {
        self.is_dp_ep() && self.narrow_mode.is_some()
    }

    /// True when the package exports opt-in CP page-striped sharded-KV decode
    /// graphs (`--dp-ep-cp-sharded-kv-decode`, `Refs #2479`).
    #[must_use]
    pub const fn supports_cp_sharded_kv_decode(&self) -> bool {
        self.is_dp_ep() && self.narrow_mode.is_some() && self.cp_sharded_kv_decode.is_some()
    }

    /// True when the package declares shadow replication, even for an all-cold profile.
    #[must_use]
    pub const fn supports_ep_shadow(&self) -> bool {
        self.is_dp_ep() && self.ep_shadow.is_some()
    }

    /// Per-rank shadow slot ceiling declared by this package,
    /// or `0` when shadow replication is disabled.
    #[must_use]
    pub const fn ep_shadow_experts(&self) -> usize {
        match self.ep_shadow {
            Some(shadow) if self.is_dp_ep() => shadow.experts_per_rank,
            _ => 0,
        }
    }

    /// True when the package's PCIe EP All-to-All kernels were exported with
    /// opt-in SM120 `.L1::no_allocate` streaming BAR1 transfers.
    #[must_use]
    pub const fn ep_streaming_bar1(&self) -> bool {
        self.is_dp_ep() && self.ep_streaming_bar1
    }

    /// Maximum concurrent lanes supported by the embedded narrow graph family,
    /// or `0` when the package has no narrow mode.
    #[must_use]
    pub const fn narrow_max_lanes(&self) -> usize {
        match self.narrow_mode {
            Some(narrow) => narrow.max_lanes,
            None => 0,
        }
    }

    /// Aggregate KV page capacity across all independent DP ranks.
    ///
    /// Under TP, every rank replicates the same `pages_per_rank` pages; under
    /// DP-Attention, each rank holds an independent pool so aggregate KV
    /// capacity scales by `dp_world_size`.
    #[must_use]
    pub const fn total_kv_pages(&self, pages_per_rank: usize) -> usize {
        if self.is_dp_ep() {
            pages_per_rank.saturating_mul(self.dp_world_size)
        } else {
            pages_per_rank
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn missing_parallelism_defaults_to_tp_unchanged() {
        let cfg = json!({"pages": 16384, "page_tokens": 128});
        let p = ParallelismContract::from_server_config_json(&cfg, 4).unwrap();
        assert_eq!(p, ParallelismContract::tp_default(4));
        assert!(!p.is_dp_ep());
        assert_eq!(p.total_kv_pages(16_384), 16_384);
    }

    #[test]
    fn parses_dp_ep_contract_and_scales_kv_pages() {
        let cfg = json!({
            "pages": 15_000,
            "parallelism": {
                "attention_parallel": "dp",
                "expert_parallel": "ep",
                "dp_world_size": 4,
                "ep_world_size": 4,
                "ep_dispatch_codec": "mxfp4",
                "ep_combine_codec": "mxfp8",
                "ep_expert_layout": "interleaved"
            }
        });
        let p = ParallelismContract::from_server_config_json(&cfg, 4).unwrap();
        assert!(p.is_dp_ep());
        assert_eq!(p.dp_world_size, 4);
        assert_eq!(p.ep_world_size, 4);
        assert_eq!(p.ep_dispatch_codec, EpCodec::Mxfp4);
        assert_eq!(p.ep_combine_codec, EpCodec::Mxfp8);
        assert_eq!(p.ep_expert_layout, EpExpertLayout::Interleaved);
        assert_eq!(p.total_kv_pages(15_000), 60_000);
        assert_eq!(EpCodec::Mxfp4.payload_bytes(5120), 2720);
        assert_eq!(EpCodec::Mxfp8.payload_bytes(5120), 5280);
        assert_eq!(EpCodec::Bf16.payload_bytes(5120), 10240);
    }

    #[test]
    fn rejects_invalid_or_mismatched_dp_ep_metadata() {
        let mismatch = json!({
            "parallelism": {
                "attention_parallel": "dp",
                "expert_parallel": "ep",
                "dp_world_size": 2,
                "ep_world_size": 4
            }
        });
        assert!(ParallelismContract::from_server_config_json(&mismatch, 4).is_err());

        let bad_combine = json!({
            "parallelism": {
                "attention_parallel": "dp",
                "expert_parallel": "ep",
                "dp_world_size": 4,
                "ep_world_size": 4,
                "ep_combine_codec": "mxfp4"
            }
        });
        assert!(ParallelismContract::from_server_config_json(&bad_combine, 4).is_err());

        let half_dp = json!({
            "parallelism": {
                "attention_parallel": "dp",
                "expert_parallel": "tp"
            }
        });
        assert!(ParallelismContract::from_server_config_json(&half_dp, 4).is_err());
    }

    #[test]
    fn expert_owner_rank_covers_interleaved_and_contiguous() {
        for g in 0..384 {
            assert_eq!(EpExpertLayout::Interleaved.owner_rank(g, 96, 4), g % 4);
            assert_eq!(EpExpertLayout::Contiguous.owner_rank(g, 96, 4), g / 96);
        }
    }

    #[test]
    fn parses_and_validates_ep_hetero_recv_tokens() {
        let cfg = json!({
            "parallelism": {
                "attention_parallel": "dp",
                "expert_parallel": "ep",
                "dp_world_size": 4,
                "ep_world_size": 4,
                "ep_hetero_recv_tokens": 2048
            }
        });
        let p = ParallelismContract::from_server_config_json(&cfg, 4).unwrap();
        assert!(p.supports_hetero_dp_ep());
        assert_eq!(p.ep_hetero_recv_tokens, 2048);
        assert!(p.summary().contains("hetero_recv=2048"));
        assert_eq!(p.to_json()["ep_hetero_recv_tokens"], 2048);

        let over = json!({
            "parallelism": {
                "attention_parallel": "dp",
                "expert_parallel": "ep",
                "dp_world_size": 4,
                "ep_world_size": 4,
                "ep_hetero_recv_tokens": 65536
            }
        });
        assert!(ParallelismContract::from_server_config_json(&over, 4).is_err());

        let tp_hetero = json!({
            "parallelism": {
                "attention_parallel": "tp",
                "expert_parallel": "tp",
                "ep_hetero_recv_tokens": 2048
            }
        });
        assert!(ParallelismContract::from_server_config_json(&tp_hetero, 4).is_err());
    }

    #[test]
    fn dp_ep_contract_names_a_signed_zero_hetero_budget() {
        // The C64 package signs zero. Both the boot one-liner and the JSON view
        // must say so, or a ladder reader cannot tell it apart from a build
        // that never emitted the field.
        let plain = ParallelismContract::dp_ep(
            4,
            EpCodec::Mxfp8,
            EpCodec::Mxfp8,
            EpExpertLayout::Interleaved,
            false,
        )
        .unwrap();
        assert_eq!(plain.ep_hetero_recv_tokens, 0);
        assert!(
            plain.summary().contains("hetero_recv=0"),
            "{}",
            plain.summary()
        );
        assert_eq!(plain.to_json()["ep_hetero_recv_tokens"], 0);
        // A round trip keeps the explicit zero.
        let roundtrip = ParallelismContract::from_server_config_json(
            &json!({ "parallelism": plain.to_json() }),
            4,
        )
        .unwrap();
        assert_eq!(roundtrip.ep_hetero_recv_tokens, 0);
    }

    #[test]
    fn parses_and_validates_dual_mode_narrow_contract() {
        let cfg = json!({
            "parallelism": {
                "attention_parallel": "dp",
                "expert_parallel": "ep",
                "dp_world_size": 4,
                "ep_world_size": 4,
                "dp_ep_narrow_lanes": 24
            }
        });
        let p = ParallelismContract::from_server_config_json(&cfg, 4).unwrap();
        assert!(p.supports_narrow_mode());
        assert_eq!(p.narrow_max_lanes(), 24);
        assert_eq!(
            p.narrow_mode,
            Some(NarrowModeContract {
                attention: AttentionParallel::Tp,
                experts: ExpertParallel::Ep,
                max_lanes: 24,
            })
        );
        assert!(p.summary().contains("narrow<=24"));
        let serialized = p.to_json();
        assert_eq!(serialized["dp_ep_narrow_lanes"], 24);
        assert_eq!(serialized["narrow_mode"]["attention_parallel"], "tp");
        assert_eq!(serialized["narrow_mode"]["expert_parallel"], "ep");
        assert_eq!(serialized["narrow_mode"]["max_lanes"], 24);

        // Round-trip from `to_json()` succeeds.
        let roundtrip =
            ParallelismContract::from_server_config_json(&json!({ "parallelism": serialized }), 4)
                .unwrap();
        assert_eq!(roundtrip, p);

        // Existing DP-EP packages without narrow mode omit the new JSON fields.
        let plain = ParallelismContract::dp_ep(
            4,
            EpCodec::Mxfp8,
            EpCodec::Mxfp8,
            EpExpertLayout::Interleaved,
            false,
        )
        .unwrap();
        assert!(!plain.supports_narrow_mode());
        assert_eq!(plain.narrow_max_lanes(), 0);
        assert!(plain.to_json().get("dp_ep_narrow_lanes").is_none());
        assert!(plain.to_json().get("narrow_mode").is_none());

        // Zero lanes disables narrow mode cleanly.
        let disabled = json!({
            "parallelism": {
                "attention_parallel": "dp",
                "expert_parallel": "ep",
                "dp_world_size": 4,
                "ep_world_size": 4,
                "dp_ep_narrow_lanes": 0
            }
        });
        let p_disabled = ParallelismContract::from_server_config_json(&disabled, 4).unwrap();
        assert!(!p_disabled.supports_narrow_mode());

        // Disagreement between flat `dp_ep_narrow_lanes` and `narrow_mode.max_lanes` fails closed.
        let disagree = json!({
            "parallelism": {
                "attention_parallel": "dp",
                "expert_parallel": "ep",
                "dp_world_size": 4,
                "ep_world_size": 4,
                "dp_ep_narrow_lanes": 24,
                "narrow_mode": {
                    "attention_parallel": "tp",
                    "expert_parallel": "ep",
                    "max_lanes": 16
                }
            }
        });
        assert!(ParallelismContract::from_server_config_json(&disagree, 4).is_err());

        // Over-cap lane count fails closed.
        let over_cap = json!({
            "parallelism": {
                "attention_parallel": "dp",
                "expert_parallel": "ep",
                "dp_world_size": 4,
                "ep_world_size": 4,
                "dp_ep_narrow_lanes": MAX_DP_EP_NARROW_LANES + 1
            }
        });
        assert!(ParallelismContract::from_server_config_json(&over_cap, 4).is_err());

        // Pure TP package cannot declare narrow mode.
        let tp_narrow = json!({
            "parallelism": {
                "attention_parallel": "tp",
                "expert_parallel": "tp",
                "dp_ep_narrow_lanes": 16
            }
        });
        assert!(ParallelismContract::from_server_config_json(&tp_narrow, 4).is_err());

        // Non-TP+EP narrow pairing fails closed.
        let bad_pairing = json!({
            "parallelism": {
                "attention_parallel": "dp",
                "expert_parallel": "ep",
                "dp_world_size": 4,
                "ep_world_size": 4,
                "narrow_mode": {
                    "attention_parallel": "tp",
                    "expert_parallel": "tp",
                    "max_lanes": 16
                }
            }
        });
        assert!(ParallelismContract::from_server_config_json(&bad_pairing, 4).is_err());

        // Omitted or non-string fields inside `narrow_mode` fail closed instead of defaulting.
        for bad_narrow in [
            json!({ "max_lanes": 24 }),
            json!({ "attention_parallel": "tp", "max_lanes": 24 }),
            json!({ "expert_parallel": "ep", "max_lanes": 24 }),
            json!({ "attention_parallel": 123, "expert_parallel": "ep", "max_lanes": 24 }),
            json!({ "attention_parallel": "tp", "expert_parallel": true, "max_lanes": 24 }),
            json!({ "attention_parallel": "tp", "expert_parallel": "ep" }),
        ] {
            let cfg = json!({
                "parallelism": {
                    "attention_parallel": "dp",
                    "expert_parallel": "ep",
                    "dp_world_size": 4,
                    "ep_world_size": 4,
                    "dp_ep_narrow_lanes": 24,
                    "narrow_mode": bad_narrow
                }
            });
            assert!(
                ParallelismContract::from_server_config_json(&cfg, 4).is_err(),
                "expected fail-closed refusal for narrow_mode={bad_narrow}"
            );
        }
    }

    #[test]
    fn concurrency_summary_reports_fleet_width_for_dp_ep_only() {
        let dp = ParallelismContract::dp_ep(
            4,
            EpCodec::Mxfp8,
            EpCodec::Mxfp8,
            EpExpertLayout::Interleaved,
            false,
        )
        .unwrap();
        assert_eq!(dp.fleet_concurrency(64), 256);
        assert_eq!(dp.concurrency_summary(64), "64/rank · C256 fleet");
        assert_eq!(dp.fleet_concurrency(128), 512);
        assert_eq!(dp.concurrency_summary(128), "128/rank · C512 fleet");
        assert_eq!(dp.fleet_concurrency(256), 1024);
        assert_eq!(dp.concurrency_summary(256), "256/rank · C1024 fleet");

        let tp = ParallelismContract::tp_default(4);
        assert_eq!(tp.fleet_concurrency(64), 64);
        assert_eq!(tp.concurrency_summary(64), "C64");
    }

    #[test]
    fn parses_and_validates_ep_tbo_contract_and_preserves_legacy_json_invariance() {
        // Legacy DP-EP contract with all TBO fields zero omits them from JSON & summary.
        let plain = ParallelismContract::dp_ep(
            4,
            EpCodec::Mxfp8,
            EpCodec::Mxfp8,
            EpExpertLayout::Interleaved,
            false,
        )
        .unwrap()
        .with_ep_hetero_recv_tokens(12_288)
        .unwrap();
        let plain_json = plain.to_json();
        assert!(plain_json.get("ep_max_local_tokens").is_none());
        assert!(plain_json.get("ep_tbo_hetero_recv_tokens").is_none());
        assert!(plain_json.get("ep_prefill_tbo_min_tokens").is_none());
        assert!(!plain.summary().contains("max_local"));
        assert!(!plain.summary().contains("tbo_hetero_recv"));

        // Full recipes#187 two-strip TBO hetero contract roundtrips cleanly.
        let tbo = plain.with_ep_tbo_contract(1023, 8192, 1024).unwrap();
        assert!(tbo.supports_hetero_dp_ep());
        let tbo_json = tbo.to_json();
        assert_eq!(tbo_json["ep_max_local_tokens"], 1023);
        assert_eq!(tbo_json["ep_tbo_hetero_recv_tokens"], 8192);
        assert_eq!(tbo_json["ep_prefill_tbo_min_tokens"], 1024);
        assert!(tbo.summary().contains("max_local=1023"));
        assert!(tbo.summary().contains("tbo_hetero_recv=8192 (min=1024)"));
        let roundtrip =
            ParallelismContract::from_server_config_json(&json!({ "parallelism": tbo_json }), 4)
                .unwrap();
        assert_eq!(roundtrip, tbo);

        // Two-strip TBO hetero budget alone enables hetero DP-EP support.
        let tbo_only = ParallelismContract::dp_ep(
            4,
            EpCodec::Mxfp4,
            EpCodec::Mxfp8,
            EpExpertLayout::Interleaved,
            false,
        )
        .unwrap()
        .with_ep_tbo_contract(1023, 8192, 1024)
        .unwrap();
        assert!(tbo_only.supports_hetero_dp_ep());

        // Conservative verify-TBO clamp (ep_max_local_tokens=626, no two-strip hetero).
        let clamped = plain.with_ep_tbo_contract(626, 0, 0).unwrap();
        assert_eq!(clamped.ep_max_local_tokens, 626);
        assert_eq!(clamped.ep_tbo_hetero_recv_tokens, 0);
        assert!(clamped.to_json().get("ep_tbo_hetero_recv_tokens").is_none());

        // Fail-closed validation cases.
        for (max_local, tbo_recv, min_toks) in [
            (1023, 8192, 0),    // tbo_recv > 0 without min_toks
            (1023, 8192, 1025), // odd min_toks
            (1024, 8192, 1024), // max_local >= min_toks
            (1023, MAX_EP_HETERO_RECV_TOKENS + 1, 1024),
            (MAX_EP_HETERO_RECV_TOKENS + 1, 0, 0),
        ] {
            assert!(
                plain
                    .with_ep_tbo_contract(max_local, tbo_recv, min_toks)
                    .is_err(),
                "expected refusal for ({max_local}, {tbo_recv}, {min_toks})"
            );
        }
        // Pure TP rejects any nonzero TBO field.
        let tp = ParallelismContract::tp_default(4);
        assert!(tp.with_ep_tbo_contract(1023, 0, 0).is_err());
        assert!(tp.with_ep_tbo_contract(0, 8192, 1024).is_err());
    }

    #[test]
    fn parses_and_validates_coexec_prefill_contract_and_preserves_legacy_json() {
        let plain = ParallelismContract::dp_ep(
            4,
            EpCodec::Mxfp8,
            EpCodec::Mxfp8,
            EpExpertLayout::Interleaved,
            false,
        )
        .unwrap()
        .with_ep_hetero_recv_tokens(8192)
        .unwrap();
        assert!(!plain.supports_coexec_prefill());
        assert!(plain
            .to_json()
            .get("ep_coexec_prefill_max_tokens")
            .is_none());
        assert!(!plain.summary().contains("coexec_prefill"));

        let coexec = plain.with_ep_coexec_prefill_max_tokens(2048).unwrap();
        assert!(coexec.supports_coexec_prefill());
        assert_eq!(coexec.ep_coexec_prefill_max_tokens, 2048);
        let coexec_json = coexec.to_json();
        assert_eq!(coexec_json["ep_coexec_prefill_max_tokens"], 2048);
        assert!(coexec.summary().contains("coexec_prefill<=2048"));
        let roundtrip =
            ParallelismContract::from_server_config_json(&json!({ "parallelism": coexec_json }), 4)
                .unwrap();
        assert_eq!(roundtrip, coexec);

        // Co-execution works alongside --dp-ep-prefill-tbo where max_local < coexec_max.
        let tbo_coexec = plain
            .with_ep_tbo_contract(1023, 8192, 1024)
            .unwrap()
            .with_ep_coexec_prefill_max_tokens(2048)
            .unwrap();
        assert!(tbo_coexec.supports_coexec_prefill());
        assert_eq!(tbo_coexec.ep_max_local_tokens, 1023);
        assert_eq!(tbo_coexec.ep_coexec_prefill_max_tokens, 2048);

        // Fail-closed validation cases.
        assert!(plain.with_ep_coexec_prefill_max_tokens(8193).is_err());
        assert!(ParallelismContract::dp_ep(
            4,
            EpCodec::Mxfp8,
            EpCodec::Mxfp8,
            EpExpertLayout::Interleaved,
            false,
        )
        .unwrap()
        .with_ep_hetero_recv_tokens(256)
        .unwrap()
        .with_ep_coexec_prefill_max_tokens(256)
        .is_err());
        assert!(ParallelismContract::tp_default(4)
            .with_ep_coexec_prefill_max_tokens(2048)
            .is_err());
    }

    #[test]
    fn parses_and_validates_cp_prefill_contract_and_preserves_legacy_json() {
        let plain = ParallelismContract::dp_ep(
            4,
            EpCodec::Mxfp8,
            EpCodec::Mxfp8,
            EpExpertLayout::Interleaved,
            false,
        )
        .unwrap();
        assert!(!plain.supports_cp_prefill());
        assert!(!plain.supports_cp_group(2));
        assert!(!plain.supports_cp_group(4));
        assert_eq!(plain.ep_cp_prefill_max_tokens(), 0);
        assert!(plain.to_json().get("cp_prefill").is_none());
        assert!(!plain.summary().contains("cp_prefill"));

        let cp = CpPrefillContract::new(16_384, &[2, 4], true).unwrap();
        let with_cp = plain.with_cp_prefill(Some(cp)).unwrap();
        assert!(with_cp.supports_cp_prefill());
        assert!(with_cp.supports_cp_group(2));
        assert!(with_cp.supports_cp_group(4));
        assert!(!with_cp.supports_cp_group(3));
        assert_eq!(with_cp.ep_cp_prefill_max_tokens(), 16_384);
        assert!(with_cp
            .summary()
            .contains("cp_prefill<=16384 (CP2/CP4, zigzag)"));

        let cp_json = with_cp.to_json();
        assert_eq!(cp_json["cp_prefill"]["ep_cp_prefill_max_tokens"], 16_384);
        assert_eq!(cp_json["cp_prefill"]["dp_ep_cp_group_sizes"], json!([2, 4]));
        assert_eq!(cp_json["cp_prefill"]["dp_ep_cp_zigzag"], true);
        let roundtrip =
            ParallelismContract::from_server_config_json(&json!({ "parallelism": cp_json }), 4)
                .unwrap();
        assert_eq!(roundtrip, with_cp);

        // Omitted dp_ep_cp_zigzag in JSON defaults to true.
        let mut omitted_zz = cp_json.clone();
        omitted_zz["cp_prefill"]
            .as_object_mut()
            .unwrap()
            .remove("dp_ep_cp_zigzag");
        let rt_omitted =
            ParallelismContract::from_server_config_json(&json!({ "parallelism": omitted_zz }), 4)
                .unwrap();
        assert!(rt_omitted.cp_prefill.unwrap().zigzag);

        // Fail-closed validation cases.
        assert!(CpPrefillContract::new(16_384, &[], true).is_err());
        assert!(CpPrefillContract::new(16_384, &[4, 2], true).is_err());
        assert!(CpPrefillContract::new(16_384, &[2, 2], true).is_err());
        assert!(CpPrefillContract::new(16_384, &[3], true).is_err());
        assert!(CpPrefillContract::new(0, &[4], true).is_err());
        assert!(CpPrefillContract::new(MAX_EP_CP_PREFILL_TOKENS + 8, &[4], true).is_err());
        assert!(CpPrefillContract::new(4092, &[4], true).is_err()); // not divisible by 2*4=8
        assert!(CpPrefillContract::new(4094, &[2], true).is_err()); // not divisible by 2*2=4

        // CP4 rejected on world_size=2; CP2 accepted on world_size=2.
        let dp2 = ParallelismContract::dp_ep(
            2,
            EpCodec::Mxfp8,
            EpCodec::Mxfp8,
            EpExpertLayout::Interleaved,
            false,
        )
        .unwrap();
        assert!(dp2
            .with_cp_prefill(Some(CpPrefillContract::new(16_384, &[4], true).unwrap()))
            .is_err());
        assert!(dp2
            .with_cp_prefill(Some(CpPrefillContract::new(8_192, &[2], true).unwrap()))
            .is_ok());
        // Pure TP rejects cp_prefill, and unsupported world_size=8 fails closed.
        assert!(ParallelismContract::tp_default(4)
            .with_cp_prefill(Some(cp))
            .is_err());
        let dp8 = ParallelismContract::dp_ep(
            8,
            EpCodec::Mxfp8,
            EpCodec::Mxfp8,
            EpExpertLayout::Interleaved,
            false,
        )
        .unwrap();
        assert!(dp8.with_cp_prefill(Some(cp)).is_err());
    }

    #[test]
    fn ep_shadow_layer_experts_round_trip_and_cross_check_flat_and_nested_json() {
        let mut layers = [0u8; 40];
        layers[1] = 16;
        layers[39] = 3;
        let shadow = EpShadowContract::new(16, EpShadowSelection::Profile, Some([0xab; 32]))
            .unwrap()
            .with_layer_experts(layers)
            .unwrap();
        let contract = ParallelismContract::dp_ep(
            4,
            EpCodec::Mxfp8,
            EpCodec::Bf16,
            EpExpertLayout::Interleaved,
            false,
        )
        .unwrap()
        .with_ep_shadow(Some(shadow))
        .unwrap();
        let parse =
            |p: &Value| ParallelismContract::from_server_config_json(&json!({"parallelism": p}), 4);
        let mut p = contract.to_json();
        assert_eq!(
            p["ep_shadow"]["ep_shadow_layer_experts"],
            json!(&layers[..])
        );
        assert_eq!(parse(&p).unwrap(), contract);
        assert!(contract
            .summary()
            .contains("shadow_layers=2/40, shadow_slots=19"));
        for key in [
            "ep_shadow_selection",
            "ep_shadow_profile_sha256",
            "ep_shadow_layer_experts",
        ] {
            p[key] = p["ep_shadow"][key].clone();
        }
        assert_eq!(parse(&p).unwrap(), contract);
        for (key, bad) in [
            ("ep_shadow_layer_experts", json!(vec![0; 40])),
            ("ep_shadow_selection", json!("first_k")),
            ("ep_shadow_profile_sha256", json!("00".repeat(32))),
        ] {
            let mut mismatch = p.clone();
            mismatch[key] = bad;
            assert!(parse(&mismatch).is_err());
        }
        p.as_object_mut().unwrap().remove("ep_shadow");
        assert_eq!(parse(&p).unwrap(), contract);
        for bad in [
            Value::Null,
            json!(vec![0; 39]),
            json!(vec![0; 41]),
            json!(vec![256; 40]),
        ] {
            p["ep_shadow_layer_experts"] = bad;
            assert!(parse(&p).is_err());
        }
        p["ep_shadow_layer_experts"] = json!(vec![0; 40]);
        let cold = parse(&p).unwrap();
        assert_eq!(cold.ep_shadow.unwrap().layer_experts, Some([0; 40]));
        assert_eq!(cold.ep_shadow.unwrap().total_slots_per_rank(40), 0);
        assert_eq!(parse(&cold.to_json()).unwrap(), cold);
        p["ep_shadow_profile_sha256"] = Value::Null;
        assert!(parse(&p).is_err());
    }

    #[test]
    fn ep_shadow_router_correction_bias_named_preset_requires_paired_layers_and_digest() {
        let mut layers = [0u8; 40];
        layers[0] = 8;
        layers[19] = 4;
        layers[39] = 2;
        let sha_hex = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
        let sha = EpShadowContract::parse_profile_sha256(sha_hex).unwrap();
        let shadow = EpShadowContract::new_with_layer_experts(
            8,
            EpShadowSelection::RouterCorrectionBias,
            Some(sha),
            Some(layers),
        )
        .unwrap();
        let contract = ParallelismContract::dp_ep(
            4,
            EpCodec::Mxfp8,
            EpCodec::Bf16,
            EpExpertLayout::Interleaved,
            false,
        )
        .unwrap()
        .with_ep_shadow(Some(shadow))
        .unwrap();
        let parse =
            |p: &Value| ParallelismContract::from_server_config_json(&json!({"parallelism": p}), 4);
        let p = contract.to_json();
        assert_eq!(parse(&p).unwrap(), contract);
        assert!(contract
            .summary()
            .contains("shadow=8 (router_correction_bias:01234567)"));
        assert!(contract
            .summary()
            .contains("shadow_layers=3/40, shadow_slots=14"));

        // Flat form without nested `ep_shadow` object also round-trips.
        let flat = json!({
            "attention_parallel": "dp",
            "expert_parallel": "ep",
            "dp_world_size": 4,
            "ep_world_size": 4,
            "ep_dispatch_codec": "mxfp8",
            "ep_combine_codec": "bf16",
            "ep_shadow_experts": 8,
            "ep_shadow_selection": "router_correction_bias",
            "ep_shadow_profile_sha256": sha_hex,
            "ep_shadow_layer_experts": &layers[..],
        });
        assert_eq!(parse(&flat).unwrap(), contract);

        // Fail-closed: unpaired digest, unpaired layers, and first_k with paired fields are rejected.
        assert!(EpShadowContract::new_with_layer_experts(
            8,
            EpShadowSelection::RouterCorrectionBias,
            Some(sha),
            None,
        )
        .is_err());
        assert!(EpShadowContract::new_with_layer_experts(
            8,
            EpShadowSelection::RouterCorrectionBias,
            None,
            Some(layers),
        )
        .is_err());
        assert!(EpShadowContract::new_with_layer_experts(
            8,
            EpShadowSelection::FirstK,
            Some(sha),
            Some(layers),
        )
        .is_err());
    }

    #[test]
    fn parses_and_validates_ep_shadow_and_streaming_bar1_preserving_legacy_json() {
        let plain = ParallelismContract::dp_ep(
            4,
            EpCodec::Mxfp8,
            EpCodec::Bf16,
            EpExpertLayout::Interleaved,
            false,
        )
        .unwrap();
        assert!(!plain.supports_ep_shadow());
        assert_eq!(plain.ep_shadow_experts(), 0);
        assert!(!plain.ep_streaming_bar1());
        assert!(plain.to_json().get("ep_shadow").is_none());
        assert!(plain.to_json().get("ep_shadow_experts").is_none());
        assert!(plain.to_json().get("ep_streaming_bar1").is_none());
        assert!(!plain.summary().contains("shadow="));
        assert!(!plain.summary().contains("streaming_bar1"));

        let sha_hex = "a1b2c3d4e5f60718293a4b5c6d7e8f90a1b2c3d4e5f60718293a4b5c6d7e8f90";
        let sha = EpShadowContract::parse_profile_sha256(sha_hex).unwrap();
        let shadow = EpShadowContract::new(4, EpShadowSelection::Profile, Some(sha)).unwrap();
        let enriched = plain
            .with_ep_shadow(Some(shadow))
            .unwrap()
            .with_ep_streaming_bar1(true)
            .unwrap();
        assert!(enriched.supports_ep_shadow());
        assert_eq!(enriched.ep_shadow_experts(), 4);
        assert!(enriched.ep_streaming_bar1());
        assert!(enriched.summary().contains("shadow=4 (profile:a1b2c3d4)"));
        assert!(enriched.summary().contains("streaming_bar1"));

        let j = enriched.to_json();
        assert_eq!(j["ep_shadow_experts"], 4);
        assert_eq!(j["ep_shadow"]["ep_shadow_experts"], 4);
        assert_eq!(j["ep_shadow"]["ep_shadow_selection"], "profile");
        assert_eq!(j["ep_shadow"]["ep_shadow_profile_sha256"], sha_hex);
        assert!(j["ep_shadow"].get("ep_shadow_layer_experts").is_none());
        assert_eq!(j["ep_streaming_bar1"], true);

        let rt =
            ParallelismContract::from_server_config_json(&json!({ "parallelism": j }), 4).unwrap();
        assert_eq!(rt, enriched);

        // Flat JSON form without nested `ep_shadow` object also round-trips.
        let flat = json!({
            "parallelism": {
                "attention_parallel": "dp",
                "expert_parallel": "ep",
                "dp_world_size": 4,
                "ep_world_size": 4,
                "ep_dispatch_codec": "mxfp8",
                "ep_combine_codec": "bf16",
                "ep_shadow_experts": 8,
                "ep_shadow_selection": "first_k",
                "ep_streaming_bar1": true
            }
        });
        let flat_rt = ParallelismContract::from_server_config_json(&flat, 4).unwrap();
        assert_eq!(flat_rt.ep_shadow_experts(), 8);
        assert_eq!(
            flat_rt.ep_shadow.unwrap().selection,
            EpShadowSelection::FirstK
        );
        assert!(flat_rt.ep_streaming_bar1());

        // Fail-closed rejections: TP rejects shadow/streaming, mismatched flat vs object,
        // sha256 on non-profile, invalid hex, and zero/oversized slot counts.
        assert!(ParallelismContract::tp_default(4)
            .with_ep_shadow(Some(shadow))
            .is_err());
        assert!(ParallelismContract::tp_default(4)
            .with_ep_streaming_bar1(true)
            .is_err());
        assert!(EpShadowContract::new(0, EpShadowSelection::FirstK, None).is_err());
        assert!(
            EpShadowContract::new(MAX_EP_SHADOW_EXPERTS + 1, EpShadowSelection::FirstK, None)
                .is_err()
        );
        assert!(
            EpShadowContract::new(4, EpShadowSelection::RouterCorrectionBias, Some(sha),).is_err()
        );
        assert!(EpShadowContract::parse_profile_sha256("deadbeef").is_err());
        assert!(EpShadowContract::parse_profile_sha256(&"z".repeat(64)).is_err());

        let mut mismatch = j.clone();
        mismatch["ep_shadow_experts"] = json!(8);
        assert!(ParallelismContract::from_server_config_json(
            &json!({ "parallelism": mismatch }),
            4
        )
        .is_err());
    }

    #[test]
    fn parses_and_validates_cp_sharded_kv_decode_contract_and_preserves_legacy_json() {
        let plain = ParallelismContract::dp_ep(
            4,
            EpCodec::Mxfp8,
            EpCodec::Mxfp8,
            EpExpertLayout::Interleaved,
            false,
        )
        .unwrap()
        .with_dp_ep_narrow_lanes(32)
        .unwrap();
        assert!(!plain.supports_cp_sharded_kv_decode());
        let plain_json = plain.to_json();
        assert!(plain_json.get("dp_ep_cp_sharded_kv_decode").is_none());
        assert!(plain_json.get("cp_sharded_kv_decode").is_none());

        let sharded = CpShardedKvDecodeContract::new(4, &[1, 2, 4]).unwrap();
        assert_eq!(sharded.group_size, 4);
        assert_eq!(sharded.capacities(), vec![1, 2, 4]);
        assert_eq!(sharded.max_capacity(), 4);
        assert!(sharded.supports_capacity(1));
        assert!(sharded.supports_capacity(2));
        assert!(!sharded.supports_capacity(3));
        assert!(sharded.supports_capacity(4));

        let cp = CpPrefillContract::new(16_384, &[2, 4], true).unwrap();
        let enriched = plain
            .with_cp_prefill(Some(cp))
            .unwrap()
            .with_cp_sharded_kv_decode(Some(sharded))
            .unwrap();
        assert!(enriched.supports_cp_sharded_kv_decode());
        assert!(enriched.summary().contains("cp4_sharded_kv_decode=[1,2,4]"));

        let j = enriched.to_json();
        assert_eq!(j["dp_ep_cp_sharded_kv_decode"], true);
        assert_eq!(j["dp_ep_cp_sharded_kv_group_size"], 4);
        assert_eq!(j["dp_ep_cp_sharded_kv_capacities"], json!([1, 2, 4]));
        assert_eq!(
            j["cp_sharded_kv_decode"]["dp_ep_cp_sharded_kv_group_size"],
            4
        );
        let rt =
            ParallelismContract::from_server_config_json(&json!({ "parallelism": j }), 4).unwrap();
        assert_eq!(rt, enriched);

        // Flat JSON form without nested `cp_sharded_kv_decode` object round-trips cleanly.
        let flat = json!({
            "parallelism": {
                "attention_parallel": "dp",
                "expert_parallel": "ep",
                "dp_world_size": 4,
                "ep_world_size": 4,
                "dp_ep_narrow_lanes": 32,
                "dp_ep_cp_sharded_kv_decode": true,
                "dp_ep_cp_sharded_kv_group_size": 4,
                "dp_ep_cp_sharded_kv_capacities": [1, 2, 4]
            }
        });
        let flat_rt = ParallelismContract::from_server_config_json(&flat, 4).unwrap();
        assert!(flat_rt.supports_cp_sharded_kv_decode());
        assert_eq!(flat_rt.cp_sharded_kv_decode, Some(sharded));

        // Fail-closed rejections: TP, missing narrow_mode, non-divisor group, invalid/duplicate/empty caps,
        // capacity exceeding narrow_mode, group missing from cp_prefill, and flat/nested mismatch.
        assert!(ParallelismContract::tp_default(4)
            .with_cp_sharded_kv_decode(Some(sharded))
            .is_err());
        assert!(ParallelismContract::dp_ep(
            4,
            EpCodec::Mxfp8,
            EpCodec::Mxfp8,
            EpExpertLayout::Interleaved,
            false,
        )
        .unwrap()
        .with_cp_sharded_kv_decode(Some(sharded))
        .is_err());
        assert!(CpShardedKvDecodeContract::new(3, &[1, 2, 4]).is_err());
        assert!(CpShardedKvDecodeContract::new(4, &[]).is_err());
        assert!(CpShardedKvDecodeContract::new(4, &[0, 1]).is_err());
        assert!(CpShardedKvDecodeContract::new(4, &[1, 2, 2]).is_err());
        assert!(CpShardedKvDecodeContract::new(4, &[MAX_CP_SHARDED_KV_DECODE_BATCH + 1]).is_err());
        assert!(sharded.validate(2, 32).is_err());
        assert!(sharded.validate(4, 2).is_err());

        let cp2_only = CpPrefillContract::new(8_192, &[2], true).unwrap();
        assert!(plain
            .with_cp_prefill(Some(cp2_only))
            .unwrap()
            .with_cp_sharded_kv_decode(Some(sharded))
            .is_err());

        let mut bad_flat = j.clone();
        bad_flat["dp_ep_cp_sharded_kv_group_size"] = json!(2);
        assert!(ParallelismContract::from_server_config_json(
            &json!({ "parallelism": bad_flat }),
            4
        )
        .is_err());
    }

    #[test]
    fn ep_shadow_csf_record_capacities_round_trip_and_fail_closed() {
        let mut layers = [0u8; 40];
        let mut w13 = [0u32; 40];
        let mut w2 = [0u32; 40];
        layers[0] = 4;
        layers[39] = 8;
        w13[0] = 256;
        w2[0] = 192;
        w13[39] = 320;
        w2[39] = 256;
        let shadow = EpShadowContract::new(8, EpShadowSelection::Profile, Some([0xcd; 32]))
            .unwrap()
            .with_layer_experts(layers)
            .unwrap()
            .with_csf_record_capacities(w13, w2)
            .unwrap();
        let contract = ParallelismContract::dp_ep(
            4,
            EpCodec::Mxfp8,
            EpCodec::Mxfp8,
            EpExpertLayout::Interleaved,
            false,
        )
        .unwrap()
        .with_ep_shadow(Some(shadow))
        .unwrap();
        let j = contract.to_json();
        let rt =
            ParallelismContract::from_server_config_json(&json!({ "parallelism": j }), 4).unwrap();
        assert_eq!(rt, contract);
        assert_eq!(rt.ep_shadow.unwrap().csf_w13_record_capacity(39), Some(320));
        assert_eq!(rt.ep_shadow.unwrap().csf_w2_record_capacity(1), Some(0));

        // Fail-closed checks: nonzero on K_l == 0, < 16 or unaligned on K_l > 0, half-present, null.
        let mut bad_zero = w13;
        bad_zero[1] = 16;
        assert!(shadow.with_csf_record_capacities(bad_zero, w2).is_err());
        let mut bad_small = w2;
        bad_small[0] = 8;
        assert!(shadow.with_csf_record_capacities(w13, bad_small).is_err());
        let mut bad_align = w13;
        bad_align[0] = 20;
        assert!(shadow.with_csf_record_capacities(bad_align, w2).is_err());

        let mut half = j.clone();
        half["ep_shadow"]
            .as_object_mut()
            .unwrap()
            .remove("ep_shadow_csf_w2_record_capacity");
        assert!(
            ParallelismContract::from_server_config_json(&json!({ "parallelism": half }), 4)
                .is_err()
        );
        let mut null_w13 = j.clone();
        null_w13["ep_shadow"]["ep_shadow_csf_w13_record_capacity"] = Value::Null;
        assert!(ParallelismContract::from_server_config_json(
            &json!({ "parallelism": null_w13 }),
            4
        )
        .is_err());
    }
}
