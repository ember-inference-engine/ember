//! Two-tier online VRAM + Host-NUMA CUDA VMM live KV plane planner and mapper
//! (`Refs #2334`; `#906/#970` + DSV4.1 per-plane DSA index pinning).
//!
//! When enabled via `EMBER_KV_HOST_VMM_GIB` (or `EMBER_KV_HOST_VMM_BYTES`),
//! this module extends non-shared KV planes inside their already-reserved
//! contiguous CUDA virtual address ranges (`[e.va .. e.va + e.declared)`):
//!
//! - Physical page IDs `0..vram_pages` live 100% in device VRAM across every
//!   KV plane (`CU_MEM_LOCATION_TYPE_DEVICE`).
//! - Physical page IDs `vram_pages..vram_pages + host_vmm_pages` map bulky
//!   KV/latent planes to Host-NUMA CUDA VMM (`CU_MEM_LOCATION_TYPE_HOST_NUMA`),
//!   while keeping compact DSA index planes (`*.index_page`) **pinned in VRAM**
//!   by default (`pin_index_planes_in_vram = true`) so sparse indexing stays at
//!   full GDDR7 bandwidth while live KV capacity expands 3x-5x with zero kernel
//!   or graph changes.
//! - Coupled with `PagePool::with_tiers`, hot active lanes strictly allocate
//!   from `0..vram_pages` before ever spilling into Host-NUMA VMM.

use anyhow::{bail, ensure, Context, Result};

#[cfg(test)]
use super::layout::PlaneLayout;
use super::layout::{Declared, PlaneEntry};
use super::KvPlane;

/// Default minimum fraction of the VRAM KV budget preserved for hot VRAM KV
/// pages when carving pinned DSA index extensions (`70%` = `7_000` bps).
///
/// On DSV4.1 DP4-EP4 (`~10.65 GiB` = `93,488` VRAM pages/GPU, `92,160 B` latent
/// and `21,760 B` pinned DSA index per page), `70%` preserves `~65,441` hot
/// GDDR7 pages/GPU (`261,764` fleet hot pages — covering 145–256 concurrent
/// live sessions in GDDR7) while allowing up to `30%` (`~3.19 GiB/GPU`) of
/// pinned `*.index_page` extensions, unlocking `~157,500` Host-NUMA VMM
/// pages/GPU (`+630k` fleet warm prefix pages = `+80.6M` tokens, `~2.39x` total
/// KV). On single-slab interleaved exports (`kv_pages`), no index carve is
/// needed so `~99.4%` of VRAM stays hot GDDR7 while `+32 GiB/rank` adds
/// `~301k` Host-NUMA pages/GPU (`>4.2x` total live KV).
pub(crate) const DEFAULT_MIN_VRAM_KV_FRACTION_BPS: u32 = 7_000;

/// Environment variable configuring per-rank Host-NUMA VMM KV budget in GiB
/// (`auto` or unset on paged `ember serve` boots sizes from host RAM headroom;
/// `0`/`off`/`false`/`none` forces 100% pure VRAM).
pub(crate) const ENV_KV_HOST_VMM_GIB: &str = "EMBER_KV_HOST_VMM_GIB";
/// Environment variable configuring per-rank Host-NUMA VMM KV budget in exact
/// bytes (takes precedence over `EMBER_KV_HOST_VMM_GIB` when set).
pub(crate) const ENV_KV_HOST_VMM_BYTES: &str = "EMBER_KV_HOST_VMM_BYTES";
/// Environment variable controlling whether DSA `*.index_page` planes stay
/// pinned in VRAM across the extended page range (defaults to `true`).
pub(crate) const ENV_KV_HOST_VMM_PIN_INDEX: &str = "EMBER_KV_HOST_VMM_PIN_INDEX";

/// Minimum auto-resolved per-rank Host-NUMA VMM KV budget (`4 GiB`). Smaller
/// hosts fail closed to pure VRAM rather than mapping a tiny host-VMM tail.
pub(crate) const MIN_AUTO_HOST_VMM_BYTES_PER_RANK: u64 = 4 << 30;
/// Maximum auto-resolved per-rank Host-NUMA VMM KV budget (`32 GiB`, ~301k
/// DSV4.1 pages/GPU = +154M fleet live KV tokens on DP4-EP4).
pub(crate) const MAX_AUTO_HOST_VMM_BYTES_PER_RANK: u64 = 32 << 30;
/// Host RAM floor preserved for OS, runtime, and cold `HostTier` above Engram
/// and `SnapshotOverflow` before carving auto Host-NUMA VMM budgets (`32 GiB`).
pub(crate) const AUTO_HOST_VMM_OS_HEADROOM_BYTES: u64 = 32 << 30;
/// Bounded per-rank host ceiling of the shared suffix-SA cache
/// (`SharedPrefixSaCache`, `2 GiB/rank`; mirrors
/// `DEFAULT_SHARED_PREFIX_SA_MAX_BYTES` in `ember-core` and must move together
/// with it whenever the SA cap changes, until `ember-cli` can import that
/// constant directly). The auto sizer charges this once per rank so Host-NUMA
/// KV is never budgeted over host RAM the bounded suffix cache can occupy.
pub(crate) const AUTO_HOST_VMM_SHARED_SA_CACHE_BYTES_PER_RANK: u64 = 2 << 30;
/// Numerator/denominator (`3/4` = `75%`) of post-Engram, post-overflow,
/// post-OS-headroom host RAM allocated to live GPU-direct Host-NUMA VMM.
///
/// With L2 Host-NUMA VMM serving as the active host KV cache (and L2 evictions
/// no longer synchronously parking into cold `HostTier`), allocating `75%` of
/// net headroom leaves the remaining `25%` plus `AUTO_HOST_VMM_OS_HEADROOM_BYTES`
/// (`32 GiB`) free for OS page cache, runtime growth, and optional shadow
/// pre-parks (which self-size to half of remaining headroom).
pub(crate) const AUTO_HOST_VMM_HEADROOM_NUM: u64 = 3;
pub(crate) const AUTO_HOST_VMM_HEADROOM_DEN: u64 = 4;
/// Alignment floor applied to the auto-resolved per-rank Host-NUMA VMM KV
/// budget (`2 MiB`, the standard Hopper/Blackwell CUDA VMM physical mapping
/// granularity). Previously the budget was floored to whole GiB, discarding up
/// to `1 GiB - 2 MiB` per rank (`~8.8k` DSV41 latent pages/rank) even though
/// every mapping segment is granularity-aligned and the `25% + 32 GiB` host
/// safety cushion already bounds total allocation.
pub(crate) const AUTO_HOST_VMM_BUDGET_ALIGN_BYTES: u64 = 2 << 20;
/// Maximum byte size of one Host-NUMA VMM physical allocation segment (`2 GiB`).
///
/// Splitting each plane's Host-NUMA tail into contiguous granularity-aligned
/// chunks inside the same reserved plane VA range prevents single-shot
/// multi-GiB `cuMemCreate(HOST_NUMA)` failures on saturated or fragmented NUMA
/// nodes and lets a single plane fill its local NUMA node before spilling
/// remaining chunks onto peer NUMA nodes or `CU_MEM_LOCATION_TYPE_HOST`.
pub(crate) const MAX_HOST_NUMA_SEGMENT_BYTES: u64 = 2 << 30;

/// Live process-wide `SnapshotOverflow` host bytes already pre-pinned across
/// booting rank threads (`prepin_virtual_ring_host_overflow`) before
/// `finalize_boot_cache_state` adopts them. Subtracting this from the planned
/// world overflow total inside `boot_auto_host_vmm_budget_bytes` keeps
/// `usable - pending_overflow` invariant regardless of how many sibling ranks
/// finished pre-pinning before the first rank maps KV planes.
static PREPINNED_HOST_OVERFLOW_BYTES: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// RAII accounting guard for bytes pre-pinned by one rank's
/// `prepin_virtual_ring_host_overflow`.
pub(crate) struct PrepinnedHostOverflowGuard(u64);

impl PrepinnedHostOverflowGuard {
    pub(crate) fn register(bytes: u64) -> Self {
        PREPINNED_HOST_OVERFLOW_BYTES.fetch_add(bytes, std::sync::atomic::Ordering::AcqRel);
        Self(bytes)
    }
}

impl Drop for PrepinnedHostOverflowGuard {
    fn drop(&mut self) {
        PREPINNED_HOST_OVERFLOW_BYTES.fetch_sub(self.0, std::sync::atomic::Ordering::AcqRel);
    }
}

/// Process-wide host overflow bytes currently held by live
/// [`PrepinnedHostOverflowGuard`] instances.
#[must_use]
pub(crate) fn prepinned_host_overflow_bytes() -> u64 {
    PREPINNED_HOST_OVERFLOW_BYTES.load(std::sync::atomic::Ordering::Acquire)
}

/// Boot-time eligibility and host-RAM reservation context for automatic
/// Host-NUMA VMM KV mapping.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct HostVmmBootContext {
    /// True on `ember serve` boots that run a live paged KV pool
    /// (`!deterministic && cache_gib == 0 && prefix_cache && session_cache && (kv_pool_pages != 0 || auto_pool_possible)`).
    /// False on `ember infer`, `--deterministic`, `--cache-gib > 0`, and
    /// static-window boots so implicit default-on auto VMM never runs without
    /// a live `VmmTierRuntime`.
    pub(crate) allow_default_auto: bool,
    /// Planned host-RAM footprint (in bytes) of Engram planes that will be
    /// populated after `map_declared_planes` (before `engram_resident::start`
    /// publishes `total_bytes`), so auto budget sizing never over-commits host
    /// RAM on cold boots.
    pub(crate) planned_engram_host_bytes: u64,
    /// Total planned `SnapshotOverflow` pinned host-RAM bytes across all ranks
    /// (`Some(0)` when no host overflow will be pinned; `None` falls back to
    /// reserving a quarter of post-Engram usable host RAM). Already pre-pinned
    /// bytes tracked by [`PrepinnedHostOverflowGuard`] are deducted at
    /// auto-sizing time so boot-seed slabs are never double-counted.
    pub(crate) planned_overflow_host_bytes: Option<u64>,
}

/// Configuration governing optional two-tier VRAM + Host-NUMA VMM KV planes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct HostVmmTierConfig {
    /// Per-rank Host-NUMA physical memory budget in bytes (`0` when disabled or
    /// pending `auto_budget` resolution).
    pub(crate) host_budget_bytes: u64,
    /// When `true` (`EMBER_KV_HOST_VMM_GIB=auto` or default-on paged `serve`),
    /// size the per-rank Host-NUMA VMM budget automatically from remaining
    /// usable host RAM after Engram, snapshot overflow, and OS headroom, once
    /// per process across all ranks.
    pub(crate) auto_budget: bool,
    /// When `true`, DSA index planes (`*.index_page`) remain 100% backed by
    /// device VRAM across both `vram_pages` and `host_vmm_pages`.
    pub(crate) pin_index_planes_in_vram: bool,
    /// Minimum basis-points fraction (`0..=10_000`) of the VRAM KV budget
    /// guaranteed to stay reserved for hot VRAM KV pages rather than pinned
    /// index extensions.
    pub(crate) min_vram_kv_fraction_bps: u32,
}

impl Default for HostVmmTierConfig {
    fn default() -> Self {
        Self {
            host_budget_bytes: 0,
            auto_budget: false,
            pin_index_planes_in_vram: true,
            min_vram_kv_fraction_bps: DEFAULT_MIN_VRAM_KV_FRACTION_BPS,
        }
    }
}

impl HostVmmTierConfig {
    /// Parse two-tier VMM settings from process environment variables.
    ///
    /// When both `EMBER_KV_HOST_VMM_BYTES` and `EMBER_KV_HOST_VMM_GIB` are
    /// unset/empty, `allow_default_auto` decides whether automatic Host-NUMA
    /// VMM sizing engages by default (`true` on paged `ember serve` boots).
    /// Explicit `EMBER_KV_HOST_VMM_GIB=0|off|false|none` or
    /// `EMBER_KV_HOST_VMM_BYTES=0` always disables Host-NUMA VMM.
    pub(crate) fn from_env_with_default_auto(allow_default_auto: bool) -> Result<Self> {
        let raw_bytes = std::env::var(ENV_KV_HOST_VMM_BYTES).ok();
        let raw_gib = std::env::var(ENV_KV_HOST_VMM_GIB).ok();
        let raw_pin = std::env::var(ENV_KV_HOST_VMM_PIN_INDEX).ok();
        Self::from_env_values_with_default_auto(
            raw_bytes.as_deref(),
            raw_gib.as_deref(),
            raw_pin.as_deref(),
            allow_default_auto,
        )
    }

    #[cfg(test)]
    pub(crate) fn from_env_values(
        raw_bytes: Option<&str>,
        raw_gib: Option<&str>,
        raw_pin: Option<&str>,
    ) -> Result<Self> {
        Self::from_env_values_with_default_auto(raw_bytes, raw_gib, raw_pin, false)
    }

    pub(crate) fn from_env_values_with_default_auto(
        raw_bytes: Option<&str>,
        raw_gib: Option<&str>,
        raw_pin: Option<&str>,
        allow_default_auto: bool,
    ) -> Result<Self> {
        let bytes_val = raw_bytes.map(str::trim).filter(|s| !s.is_empty());
        let gib_val = raw_gib.map(str::trim).filter(|s| !s.is_empty());
        let (host_budget_bytes, auto_budget) = if let Some(trimmed) = bytes_val {
            let parsed = trimmed.parse::<u64>().with_context(|| {
                format!(
                    "invalid {ENV_KV_HOST_VMM_BYTES}={:?} (expected integer bytes)",
                    raw_bytes.unwrap_or_default()
                )
            })?;
            (parsed, false)
        } else if let Some(trimmed) = gib_val {
            if trimmed.eq_ignore_ascii_case("auto") {
                (0, true)
            } else if matches!(
                trimmed.to_ascii_lowercase().as_str(),
                "off" | "false" | "none"
            ) {
                (0, false)
            } else {
                let gib: u64 = trimmed.parse().with_context(|| {
                    format!(
                        "invalid {ENV_KV_HOST_VMM_GIB}={:?} (expected integer GiB, \"auto\", or \"off\")",
                        raw_gib.unwrap_or_default()
                    )
                })?;
                let bytes = gib.checked_shl(30).with_context(|| {
                    format!("{ENV_KV_HOST_VMM_GIB}={gib} overflows u64 byte budget")
                })?;
                (bytes, false)
            }
        } else {
            (0, allow_default_auto)
        };
        let pin_index_planes_in_vram = match raw_pin {
            Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
                "" | "1" | "true" | "yes" | "on" => true,
                "0" | "false" | "no" | "off" => false,
                other => bail!(
                    "invalid {ENV_KV_HOST_VMM_PIN_INDEX}={other:?} (expected 0/1 or true/false)"
                ),
            },
            None => true,
        };
        Ok(Self {
            host_budget_bytes,
            auto_budget,
            pin_index_planes_in_vram,
            min_vram_kv_fraction_bps: DEFAULT_MIN_VRAM_KV_FRACTION_BPS,
        })
    }

    #[must_use]
    pub(crate) const fn enabled(&self) -> bool {
        self.host_budget_bytes > 0 || self.auto_budget
    }

    /// Resolve `auto_budget` into a concrete per-rank byte budget once per
    /// process so concurrently booting rank threads size symmetrically.
    #[must_use]
    pub(crate) fn resolved_for_boot(
        mut self,
        degree: usize,
        planned_engram_host_bytes: u64,
        planned_overflow_host_bytes: Option<u64>,
    ) -> Self {
        if self.auto_budget {
            self.host_budget_bytes = boot_auto_host_vmm_budget_bytes(
                degree,
                planned_engram_host_bytes,
                planned_overflow_host_bytes,
            );
            self.auto_budget = false;
        }
        self
    }
}

/// Unwarmed (not-yet-locked) Engram host-RAM bytes that still must be reserved
/// out of `usable_host_bytes` before sizing Host-NUMA VMM.
///
/// Both `/proc/meminfo`'s `MemAvailable` and cgroup v2 headroom count unlocked
/// page-cache pages (`active_file + inactive_file`) as reclaimable/free and
/// exclude **only** `mlock`ed (`unevictable`) pages. Subtracting
/// `published.locked_bytes` — rather than `resident_bytes` or `warmed_bytes` —
/// keeps `usable - unwarmed` strictly invariant across every stage of boot:
/// before `engram_resident::start`, during NUMA `rehome`, right after
/// `warm.run()`'s initial `mincore` sample (which jumps `resident_bytes` to
/// the already-cached file size while `locked_bytes` is still `0`), mid-walk,
/// after `done`, and on unlocked (`mlock=off`/refused) boots where Engram still
/// needs its full RAM reservation to avoid major faults.
#[must_use]
pub(crate) fn unwarmed_engram_host_bytes(
    published: crate::engram_resident::EngramResidentCounters,
    planned_engram_host_bytes: u64,
) -> u64 {
    let total = published.total_bytes.max(planned_engram_host_bytes);
    total.saturating_sub(published.locked_bytes)
}

/// Conservative planned Engram host-RAM footprint from package metadata before
/// `EngramBootSources::open_shared_with_policy` completes (used on the eager
/// pre-seed cache-mapping path).
#[must_use]
pub(crate) fn planned_engram_host_bytes_for_metadata(
    meta: &ember_core::Metadata,
    rank: Option<usize>,
    engram_choice: crate::engram_delivery::EngramMode,
    placement: &ember_core::engram::EngramPlacementPolicy,
) -> u64 {
    if !crate::engram_delivery::boots_row_sources(engram_choice) {
        return 0;
    }
    let raw_total = match meta {
        ember_core::Metadata::P2(p2) => {
            let r = rank.unwrap_or(0) as u32;
            p2.rank_view(r)
                .ok()
                .and_then(|rv| rv.engram.as_ref())
                .or(p2.engram.as_ref())
                .map_or(0, |engram| {
                    engram.tables.iter().fold(0u64, |acc, t| {
                        acc.saturating_add(t.weights_bytes)
                            .saturating_add(t.scales_bytes)
                    })
                })
        }
        ember_core::Metadata::V6(f6) => ember_core::engram::EngramCatalog::from_format6_index(
            f6.index,
            &f6.data,
            f6.payload_len,
        )
        .ok()
        .flatten()
        .map_or(0, |catalog| {
            catalog.tables.iter().fold(0u64, |acc, t| {
                acc.saturating_add(t.weights.bytes)
                    .saturating_add(t.scales.bytes)
            })
        }),
        ember_core::Metadata::V4(_) => 0,
    };
    match placement.ram_budget_bytes {
        Some(cap) if placement.pinned_layers.is_empty() => raw_total.min(cap),
        _ => raw_total,
    }
}

/// Safe per-rank Host-NUMA VMM KV budget for `EMBER_KV_HOST_VMM_GIB=auto`.
///
/// Subtracts unwarmed (not-yet-locked) Engram bytes, reserves either the exact
/// remaining unpinned `SnapshotOverflow` host-RAM bytes (`pending_overflow_host_bytes`)
/// or a quarter of post-Engram host memory when unknown, plus
/// [`AUTO_HOST_VMM_OS_HEADROOM_BYTES`] (`32 GiB`) for OS/runtime, then takes
/// [`AUTO_HOST_VMM_HEADROOM_NUM`] / [`AUTO_HOST_VMM_HEADROOM_DEN`] (`3/4`) of
/// the remaining headroom split evenly across `degree` ranks (leaving the other
/// quarter plus the `32 GiB` floor for OS page cache and optional cold
/// `HostTier`), floored to [`AUTO_HOST_VMM_BUDGET_ALIGN_BYTES`] (`2 MiB` CUDA
/// VMM mapping granularity) and clamped to
/// `[MIN_AUTO_HOST_VMM_BYTES_PER_RANK, MAX_AUTO_HOST_VMM_BYTES_PER_RANK]`.
/// Returns `0` (fail closed to pure VRAM) when host memory is unknown or below
/// the minimum per-rank threshold.
#[must_use]
pub(crate) fn resolve_auto_host_vmm_budget_bytes_with(
    usable_host_bytes: Option<u64>,
    engram_unwarmed_bytes: u64,
    pending_overflow_host_bytes: Option<u64>,
    degree: usize,
) -> u64 {
    let Some(usable) = usable_host_bytes else {
        return 0;
    };
    let after_engram = usable.saturating_sub(engram_unwarmed_bytes);
    let overflow_reserve = pending_overflow_host_bytes.unwrap_or(after_engram / 4);
    let after_overflow = after_engram.saturating_sub(overflow_reserve);
    let net_headroom = after_overflow.saturating_sub(AUTO_HOST_VMM_OS_HEADROOM_BYTES);
    let world_budget = ((u128::from(net_headroom) * u128::from(AUTO_HOST_VMM_HEADROOM_NUM))
        / u128::from(AUTO_HOST_VMM_HEADROOM_DEN)) as u64;
    let per_rank = world_budget / degree.max(1) as u64;
    let per_rank_aligned =
        (per_rank / AUTO_HOST_VMM_BUDGET_ALIGN_BYTES) * AUTO_HOST_VMM_BUDGET_ALIGN_BYTES;
    if per_rank_aligned < MIN_AUTO_HOST_VMM_BYTES_PER_RANK {
        0
    } else {
        per_rank_aligned.min(MAX_AUTO_HOST_VMM_BYTES_PER_RANK)
    }
}

/// Legacy wrapper over [`resolve_auto_host_vmm_budget_bytes_with`] using the
/// conservative quarter-of-`after_engram` overflow reservation fallback.
#[cfg(test)]
#[must_use]
pub(crate) fn resolve_auto_host_vmm_budget_bytes(
    usable_host_bytes: Option<u64>,
    engram_unwarmed_bytes: u64,
    degree: usize,
) -> u64 {
    resolve_auto_host_vmm_budget_bytes_with(usable_host_bytes, engram_unwarmed_bytes, None, degree)
}

/// Bounded host-cache ceilings that share host RAM with the auto-budgeted
/// Host-NUMA VMM KV and must be reserved before its 75% split: the per-rank
/// shared suffix-SA cache (`2 GiB/rank`), the process-wide `PromptTokenCache`
/// (`MAX_BYTES + RENDER_BYTES`, 3 GiB) and the process-wide
/// `RawChatPrefixCache` (3 GiB raw LRUs + 1 GiB side-table allowance, 4 GiB).
/// The latter two are process-wide, so they are charged once per world, not
/// multiplied by `degree`.
#[must_use]
pub(crate) fn host_cache_headroom_bytes(degree: usize) -> u64 {
    let ranks = degree.max(1) as u64;
    AUTO_HOST_VMM_SHARED_SA_CACHE_BYTES_PER_RANK
        .saturating_mul(ranks)
        .saturating_add(crate::prompt_token_cache::HOST_CACHE_CEILING_BYTES as u64)
        .saturating_add(crate::serve::raw_body_cache::HOST_CACHE_CEILING_BYTES as u64)
}

/// Auto Host-NUMA VMM budget with the bounded host-cache ceilings
/// ([`host_cache_headroom_bytes`]) removed from `usable_host_bytes` before
/// [`resolve_auto_host_vmm_budget_bytes_with`] applies the overflow reserve,
/// OS headroom, 75% split and `2 MiB` granularity floor. When the caller has no
/// exact overflow figure, the quarter-of-post-Engram fallback is computed on
/// the *original* post-Engram memory (matching the auto-sizer log) and then
/// passed explicitly, so cache accounting never shrinks the fallback overflow
/// reserve. Fails closed to `0` when the caches consume all usable host memory.
#[must_use]
pub(crate) fn resolve_auto_host_vmm_budget_bytes_with_host_caches(
    usable_host_bytes: Option<u64>,
    engram_unwarmed_bytes: u64,
    pending_overflow_host_bytes: Option<u64>,
    degree: usize,
) -> u64 {
    let Some(usable) = usable_host_bytes else {
        return 0;
    };
    let after_engram = usable.saturating_sub(engram_unwarmed_bytes);
    let overflow_reserve = pending_overflow_host_bytes.unwrap_or(after_engram / 4);
    let usable_after_caches = usable.saturating_sub(host_cache_headroom_bytes(degree));
    resolve_auto_host_vmm_budget_bytes_with(
        Some(usable_after_caches),
        engram_unwarmed_bytes,
        Some(overflow_reserve),
        degree,
    )
}

/// Process-wide [`resolve_auto_host_vmm_budget_bytes_with_host_caches`] decided
/// once by the first rank thread to map KV planes so all ranks in a multi-GPU
/// world agree before any rank calls `cuMemCreate(HOST_NUMA)`.
pub(crate) fn boot_auto_host_vmm_budget_bytes(
    degree: usize,
    planned_engram_host_bytes: u64,
    planned_overflow_host_bytes: Option<u64>,
) -> u64 {
    static BYTES: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *BYTES.get_or_init(|| {
        // Read in-flight Engram locked bytes and pre-pinned overflow bytes
        // *before* `HostMemory::read()` so any concurrent `mlock` or slab pin
        // that lands between the reads errs strictly conservative (never
        // double-counting the same bytes as both free and already paid).
        let engram_pub = crate::engram_resident::published_counters();
        let unwarmed = unwarmed_engram_host_bytes(engram_pub, planned_engram_host_bytes);
        let already_prepinned = prepinned_host_overflow_bytes();
        let pending_overflow =
            planned_overflow_host_bytes.map(|planned| planned.saturating_sub(already_prepinned));
        let host = ember_core::engram::resident::HostMemory::read();
        let usable = match host.cgroup {
            ember_core::engram::resident::CgroupHeadroom::Unlimited => host.available,
            ember_core::engram::resident::CgroupHeadroom::Limited(headroom) => {
                host.available.map(|available| available.min(headroom))
            }
            ember_core::engram::resident::CgroupHeadroom::Unknown => None,
        };
        let host_caches = host_cache_headroom_bytes(degree);
        let per_rank = resolve_auto_host_vmm_budget_bytes_with_host_caches(
            usable,
            unwarmed,
            pending_overflow,
            degree,
        );
        const GIB: f64 = (1u64 << 30) as f64;
        let avail_str = host.available.map_or_else(
            || "unknown".to_string(),
            |b| format!("{:.2} GiB", b as f64 / GIB),
        );
        let cgroup_str = match host.cgroup {
            ember_core::engram::resident::CgroupHeadroom::Unlimited => "unlimited".to_string(),
            ember_core::engram::resident::CgroupHeadroom::Limited(b) => {
                format!("{:.2} GiB", b as f64 / GIB)
            }
            ember_core::engram::resident::CgroupHeadroom::Unknown => "unknown".to_string(),
        };
        let engram_total = engram_pub.total_bytes.max(planned_engram_host_bytes);
        let overflow_str = match pending_overflow {
            Some(bytes) => format!("{:.2} GiB [exact]", bytes as f64 / GIB),
            None => {
                let fallback = usable.map_or(0, |u| u.saturating_sub(unwarmed) / 4);
                format!("{:.2} GiB [quarter]", fallback as f64 / GIB)
            }
        };
        let ranks = degree.max(1);
        let world_total = per_rank.saturating_mul(ranks as u64);
        serve_out!(
            "[    NOTE  ] Cache.  Host-NUMA VMM auto sizer: {:.2} GiB/rank × {ranks} = {:.2} GiB \
             (avail {avail_str}, cgroup {cgroup_str}, engram_unwarmed {:.2} GiB \
             [locked {:.2}/{:.2} GiB], overflow_pending {overflow_str}, host_caches {:.0} GiB, \
             os_headroom {:.0} GiB)",
            per_rank as f64 / GIB,
            world_total as f64 / GIB,
            unwarmed as f64 / GIB,
            engram_pub.locked_bytes as f64 / GIB,
            engram_total as f64 / GIB,
            host_caches as f64 / GIB,
            AUTO_HOST_VMM_OS_HEADROOM_BYTES as f64 / GIB,
        );
        per_rank
    })
}

/// Device VRAM held back from `vram_kv_budget` to cover owning-GPU MMU page
/// tables for `host_budget_bytes` of mapped Host-NUMA VMM (`~1/512` = `2 MiB`
/// per `1 GiB` mapped on the owning GPU context, rounded up to `granularity`),
/// keeping `POST_GRAPH_FREE_MARGIN` intact when Host-NUMA VMM is active.
#[must_use]
pub(crate) fn host_vmm_mmu_pt_reserve_bytes(host_budget_bytes: u64, granularity: u64) -> u64 {
    if host_budget_bytes == 0 {
        return 0;
    }
    align_up(host_budget_bytes.div_ceil(512), granularity.max(1))
}

/// Whether a KV plane holds sparse DSA index entries that should stay pinned in
/// GDDR7 VRAM while bulky latent/KV planes spill to Host-NUMA VMM.
#[must_use]
pub(crate) fn is_dsa_index_plane(name: &str) -> bool {
    name.ends_with(".index_page") || name.ends_with(".index")
}

/// Physical memory tier backing one contiguous segment of a mapped KV plane.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BackingTier {
    /// Device VRAM (`CU_MEM_LOCATION_TYPE_DEVICE`) holding hot KV pages.
    Vram,
    /// Device VRAM (`CU_MEM_LOCATION_TYPE_DEVICE`) pinning a DSA index plane
    /// across the extended Host-NUMA page range.
    VramPinnedIndex,
    /// Host-NUMA CUDA VMM (`CU_MEM_LOCATION_TYPE_HOST_NUMA*`) holding cold
    /// spillover KV pages inside the same contiguous plane VA range.
    HostNuma,
}

/// One granularity-aligned physical mapping segment inside a KV plane.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PlaneTierSegment {
    pub(crate) plane_name: String,
    pub(crate) va: u64,
    pub(crate) bytes: u64,
    pub(crate) tier: BackingTier,
}

/// Complete per-plane two-tier mapping plan for all non-shared KV planes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TwoTierVmmPlan {
    pub(crate) segments: Vec<PlaneTierSegment>,
    pub(crate) kv_planes: Vec<KvPlane>,
    pub(crate) ranges: Vec<(String, u64, u64)>,
    pub(crate) vram_pages: u64,
    pub(crate) host_vmm_pages: u64,
    pub(crate) total_pages: u64,
    pub(crate) vram_bytes: u64,
    pub(crate) pinned_index_vram_bytes: u64,
    pub(crate) host_vmm_bytes: u64,
    pub(crate) pinned_index_planes: usize,
    pub(crate) host_spilled_planes: usize,
}

/// Per-plane VA geometry and tiering flag consumed by online VMM page migration
/// and DSA-directed sparse prefetch (`session/vmm_migrate.rs`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct VmmPlaneDescriptor {
    pub(crate) name: String,
    pub(crate) va: u64,
    pub(crate) page_bytes: u64,
    pub(crate) total_pages: u64,
    /// `true` when this plane stays 100% pinned in device VRAM across both
    /// `0..vram_pages` and `vram_pages..total_pages` (e.g. `*.index_page`).
    pub(crate) pinned_in_vram: bool,
    /// Leading `BackingTier::Vram` `cuMemMap` segment size in bytes (`0` on
    /// single-segment or pinned-index planes).
    pub(crate) vmm_vram_bytes: u64,
    /// Per-segment `BackingTier::HostNuma` `cuMemMap` chunk size in bytes (`0`
    /// when the plane has no Host-NUMA spillover segments).
    pub(crate) vmm_host_chunk_bytes: u64,
}

impl VmmPlaneDescriptor {
    /// Bytes remaining from `va` until the next `cuMemMap` segment boundary on
    /// this plane (`u64::MAX` for single-segment or pinned-index planes).
    #[inline]
    #[must_use]
    pub(crate) const fn segment_remaining_bytes(&self, va: u64) -> u64 {
        if self.pinned_in_vram {
            return u64::MAX;
        }
        super::layout::vmm_segment_remaining_bytes(
            self.va,
            self.vmm_vram_bytes,
            self.vmm_host_chunk_bytes,
            va,
        )
    }
}

impl TwoTierVmmPlan {
    /// Build per-plane descriptors linking each mapped `KvPlane` to its name
    /// and VRAM-pinning status for [`super::vmm_migrate`].
    #[must_use]
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn plane_descriptors(&self) -> Vec<VmmPlaneDescriptor> {
        self.kv_planes
            .iter()
            .zip(self.ranges.iter())
            .map(|(plane, (name, _, _))| {
                let pinned_in_vram = self
                    .segments
                    .iter()
                    .any(|seg| seg.plane_name == *name && seg.tier == BackingTier::VramPinnedIndex);
                VmmPlaneDescriptor {
                    name: name.clone(),
                    va: plane.va,
                    page_bytes: plane.page_bytes,
                    total_pages: plane.pages,
                    pinned_in_vram,
                    vmm_vram_bytes: if pinned_in_vram {
                        0
                    } else {
                        plane.vmm_vram_bytes
                    },
                    vmm_host_chunk_bytes: if pinned_in_vram {
                        0
                    } else {
                        plane.vmm_host_chunk_bytes
                    },
                }
            })
            .collect()
    }
}

#[inline]
fn align_up(value: u64, gran: u64) -> u64 {
    if value == 0 {
        return 0;
    }
    value.div_ceil(gran).saturating_mul(gran)
}

#[inline]
fn align_down(value: u64, gran: u64) -> u64 {
    (value / gran).saturating_mul(gran)
}

struct EvaluatedCounts {
    vram_bytes: u64,
    pinned_index_vram_bytes: u64,
    host_vmm_bytes: u64,
    actual_vram_pages: u64,
    actual_total_pages: u64,
}

fn evaluate_plane_split(
    kv_entries: &[&PlaneEntry],
    vram_pages: u64,
    host_pages: u64,
    pin_index: bool,
    gran: u64,
    page_table_reach: u64,
) -> EvaluatedCounts {
    let total_target = vram_pages.saturating_add(host_pages);
    let mut vram_bytes = 0u64;
    let mut pinned_index_vram_bytes = 0u64;
    let mut host_vmm_bytes = 0u64;
    let mut actual_total_pages = page_table_reach;
    let mut actual_vram_pages = u64::MAX;

    for entry in kv_entries {
        let max_bytes = align_down(entry.declared, gran);
        let pinned = pin_index && is_dsa_index_plane(&entry.name);
        let want_total =
            align_up(total_target.saturating_mul(entry.unit_bytes), gran).min(max_bytes);
        let plane_total_pages = want_total / entry.unit_bytes;
        actual_total_pages = actual_total_pages.min(plane_total_pages);
        if pinned {
            vram_bytes = vram_bytes.saturating_add(want_total);
            let hot_index =
                align_up(vram_pages.saturating_mul(entry.unit_bytes), gran).min(want_total);
            pinned_index_vram_bytes =
                pinned_index_vram_bytes.saturating_add(want_total.saturating_sub(hot_index));
        } else {
            let want_vram = align_up(vram_pages.saturating_mul(entry.unit_bytes), gran)
                .min(want_total)
                .min(max_bytes);
            let want_host = want_total.saturating_sub(want_vram);
            vram_bytes = vram_bytes.saturating_add(want_vram);
            host_vmm_bytes = host_vmm_bytes.saturating_add(want_host);
            actual_vram_pages = actual_vram_pages.min(want_vram / entry.unit_bytes);
        }
    }
    if actual_vram_pages == u64::MAX {
        actual_vram_pages = actual_total_pages;
    } else {
        actual_vram_pages = actual_vram_pages.min(actual_total_pages);
    }

    EvaluatedCounts {
        vram_bytes,
        pinned_index_vram_bytes,
        host_vmm_bytes,
        actual_vram_pages,
        actual_total_pages,
    }
}

/// Plan a two-tier VRAM + Host-NUMA VMM KV mapping for all mapped non-shared KV
/// planes in `layout`.
///
/// Solves the joint `(vram_pages, host_vmm_pages)` budget so:
/// 1. Total VRAM bytes across all KV planes (hot VRAM pages + pinned DSA index
///    extensions) never exceed `vram_kv_budget`.
/// 2. Total Host-NUMA bytes across spilled KV planes never exceed
///    `config.host_budget_bytes`.
/// 3. Every mapping segment is aligned to `granularity` and stays strictly
///    within each plane's reserved `declared` VA extent and `page_table_reach`.
/// 4. At least `min_vram_kv_fraction_bps` of `vram_kv_budget` remains dedicated
///    to hot VRAM KV pages whenever index pinning carves VRAM.
///
/// Returns `Ok(None)` when disabled (`host_budget_bytes == 0`), when no KV
/// planes are present, or when no Host-NUMA spillover pages can be added beyond
/// the existing VRAM layout.
pub(crate) fn plan_two_tier_vmm_extension(
    entries: &[PlaneEntry],
    vram_kv_budget: u64,
    page_table_reach: u64,
    config: HostVmmTierConfig,
    granularity: u64,
) -> Result<Option<TwoTierVmmPlan>> {
    if !config.enabled() {
        return Ok(None);
    }
    ensure!(granularity > 0, "VMM granularity must be positive");
    ensure!(
        config.min_vram_kv_fraction_bps <= 10_000,
        "min_vram_kv_fraction_bps ({}) must be <= 10000",
        config.min_vram_kv_fraction_bps
    );

    let kv_entries: Vec<&PlaneEntry> = entries
        .iter()
        .filter(|e| e.maps && e.name != "continuations" && e.unit_bytes > 0)
        .collect();
    if kv_entries.is_empty() || vram_kv_budget == 0 || page_table_reach == 0 {
        return Ok(None);
    }

    // Virtual reach cap across every KV plane's reserved VA range and page table width.
    let mut max_total_pages = page_table_reach;
    let mut latent_stride = 0u64;
    let mut pinned_index_stride = 0u64;
    let mut pinned_index_planes = 0usize;
    let mut host_spilled_planes = 0usize;
    for entry in &kv_entries {
        let usable_declared = align_down(entry.declared, granularity);
        max_total_pages = max_total_pages.min(usable_declared / entry.unit_bytes);
        if config.pin_index_planes_in_vram && is_dsa_index_plane(&entry.name) {
            pinned_index_stride = pinned_index_stride.saturating_add(entry.unit_bytes);
            pinned_index_planes += 1;
        } else {
            latent_stride = latent_stride.saturating_add(entry.unit_bytes);
            host_spilled_planes += 1;
        }
    }
    if host_spilled_planes == 0 || latent_stride == 0 {
        return Ok(None);
    }

    let total_stride = latent_stride.saturating_add(pinned_index_stride);
    let existing_mapped_pages = kv_entries
        .iter()
        .map(|e| e.size / e.unit_bytes)
        .min()
        .unwrap_or(0);
    let baseline_vram_pages = (vram_kv_budget / total_stride)
        .max(existing_mapped_pages)
        .min(max_total_pages);
    if max_total_pages <= baseline_vram_pages {
        // Pure VRAM already saturates the package's reserved VA / page-table reach.
        return Ok(None);
    }

    // Reserve at least `min_vram_kv_fraction_bps` of `vram_kv_budget` for hot VRAM pages.
    // Whenever a non-zero VRAM floor is requested and pure VRAM already fits at least one
    // page, keep `min_vram_pages >= 1` so small VRAM budgets cannot round down to zero hot
    // VRAM pages while carving pinned index planes.
    let min_hot_vram_bytes = ((u128::from(vram_kv_budget)
        * u128::from(config.min_vram_kv_fraction_bps))
        / 10_000) as u64;
    let floor_pages = if config.min_vram_kv_fraction_bps > 0 && baseline_vram_pages > 0 {
        (min_hot_vram_bytes / total_stride).max(1)
    } else {
        min_hot_vram_bytes / total_stride
    };
    let min_vram_pages = floor_pages.min(baseline_vram_pages);

    // Upper bound on spillover Host-NUMA pages from host budget, pinned-index VRAM room,
    // and reserved VA reach.
    let max_host_by_host_budget = config.host_budget_bytes / latent_stride;
    let max_host_by_index_vram = if pinned_index_stride > 0 {
        vram_kv_budget.saturating_sub(min_vram_pages.saturating_mul(total_stride))
            / pinned_index_stride
    } else {
        u64::MAX
    };
    let max_host_by_reach = max_total_pages.saturating_sub(min_vram_pages);
    let mut host_pages = max_host_by_host_budget
        .min(max_host_by_index_vram)
        .min(max_host_by_reach);

    if host_pages == 0 {
        return Ok(None);
    }

    // Given `host_pages`, maximize hot VRAM pages fitting inside remaining VRAM budget.
    let solve_vram_pages = |h_pages: u64| -> u64 {
        let index_vram = h_pages.saturating_mul(pinned_index_stride);
        let rem_vram = vram_kv_budget.saturating_sub(index_vram);
        (rem_vram / total_stride).min(max_total_pages.saturating_sub(h_pages))
    };

    let mut vram_pages = solve_vram_pages(host_pages);
    // Ensure granularity alignment rounding never pushes VRAM or Host-NUMA over budget.
    for _ in 0..16 {
        let eval = evaluate_plane_split(
            &kv_entries,
            vram_pages,
            host_pages,
            config.pin_index_planes_in_vram,
            granularity,
            page_table_reach,
        );
        if eval.vram_bytes <= vram_kv_budget && eval.host_vmm_bytes <= config.host_budget_bytes {
            break;
        }
        if eval.host_vmm_bytes > config.host_budget_bytes {
            let excess = eval.host_vmm_bytes - config.host_budget_bytes;
            let drop = excess.div_ceil(latent_stride).max(1);
            host_pages = host_pages.saturating_sub(drop);
            vram_pages = solve_vram_pages(host_pages);
        }
        if eval.vram_bytes > vram_kv_budget {
            let excess = eval.vram_bytes - vram_kv_budget;
            let drop_v = excess.div_ceil(total_stride).max(1);
            if vram_pages.saturating_sub(drop_v) >= min_vram_pages {
                vram_pages -= drop_v;
            } else if pinned_index_stride > 0 && host_pages > 0 {
                let drop_h = excess.div_ceil(pinned_index_stride).max(1);
                host_pages = host_pages.saturating_sub(drop_h);
                vram_pages = solve_vram_pages(host_pages);
            } else {
                vram_pages = vram_pages.saturating_sub(drop_v);
            }
        }
        if host_pages == 0 {
            return Ok(None);
        }
    }

    let final_eval = evaluate_plane_split(
        &kv_entries,
        vram_pages,
        host_pages,
        config.pin_index_planes_in_vram,
        granularity,
        page_table_reach,
    );
    if final_eval.vram_bytes > vram_kv_budget
        || final_eval.host_vmm_bytes > config.host_budget_bytes
        || final_eval.actual_vram_pages < min_vram_pages
        || final_eval.actual_total_pages <= final_eval.actual_vram_pages
        || final_eval.actual_total_pages <= baseline_vram_pages
    {
        return Ok(None);
    }

    let mut segments = Vec::with_capacity(kv_entries.len() * 2);
    let mut kv_planes = Vec::with_capacity(kv_entries.len());
    let mut ranges = Vec::with_capacity(kv_entries.len());
    let total_target = vram_pages.saturating_add(host_pages);

    for entry in &kv_entries {
        let max_bytes = align_down(entry.declared, granularity);
        let pinned = config.pin_index_planes_in_vram && is_dsa_index_plane(&entry.name);
        let total_bytes =
            align_up(total_target.saturating_mul(entry.unit_bytes), granularity).min(max_bytes);
        let (vmm_vram_bytes, vmm_host_chunk_bytes) = if pinned {
            if total_bytes > 0 {
                segments.push(PlaneTierSegment {
                    plane_name: entry.name.clone(),
                    va: entry.va,
                    bytes: total_bytes,
                    tier: BackingTier::VramPinnedIndex,
                });
            }
            (0, 0)
        } else {
            let v_bytes = align_up(vram_pages.saturating_mul(entry.unit_bytes), granularity)
                .min(total_bytes)
                .min(max_bytes);
            let h_bytes = total_bytes.saturating_sub(v_bytes);
            if v_bytes > 0 {
                segments.push(PlaneTierSegment {
                    plane_name: entry.name.clone(),
                    va: entry.va,
                    bytes: v_bytes,
                    tier: BackingTier::Vram,
                });
            }
            if h_bytes > 0 {
                let chunk_cap =
                    align_down(MAX_HOST_NUMA_SEGMENT_BYTES, granularity).max(granularity);
                let mut offset = 0u64;
                while offset < h_bytes {
                    let chunk = (h_bytes - offset).min(chunk_cap);
                    segments.push(PlaneTierSegment {
                        plane_name: entry.name.clone(),
                        va: entry.va.saturating_add(v_bytes).saturating_add(offset),
                        bytes: chunk,
                        tier: BackingTier::HostNuma,
                    });
                    offset = offset.saturating_add(chunk);
                }
                (v_bytes, chunk_cap)
            } else {
                (0, 0)
            }
        };
        kv_planes.push(KvPlane {
            va: entry.va,
            page_bytes: entry.unit_bytes,
            pages: final_eval.actual_total_pages,
            vmm_vram_bytes,
            vmm_host_chunk_bytes,
        });
        ranges.push((
            entry.name.clone(),
            entry.va,
            entry.va.saturating_add(total_bytes),
        ));
    }

    Ok(Some(TwoTierVmmPlan {
        segments,
        kv_planes,
        ranges,
        vram_pages: final_eval.actual_vram_pages,
        host_vmm_pages: final_eval
            .actual_total_pages
            .saturating_sub(final_eval.actual_vram_pages),
        total_pages: final_eval.actual_total_pages,
        vram_bytes: final_eval.vram_bytes,
        pinned_index_vram_bytes: final_eval.pinned_index_vram_bytes,
        host_vmm_bytes: final_eval.host_vmm_bytes,
        pinned_index_planes,
        host_spilled_planes,
    }))
}

/// Plan two-tier VRAM + Host-NUMA VMM while sizing the owning-GPU MMU
/// page-table reserve from the Host-NUMA bytes the plan actually maps.
///
/// `execute_two_tier_vmm_map` maps Host-NUMA segments before VRAM segments, so
/// their owning-GPU MMU page-table entries consume device VRAM before the hot
/// KV segments are mapped. Reserving against the full configured
/// [`HostVmmTierConfig::host_budget_bytes`] keeps
/// [`crate::session::POST_GRAPH_FREE_MARGIN`] intact, but when the package's
/// declared VA extent or `page_table_reach` caps the Host-NUMA tail below the
/// budget it withholds VRAM that can safely back hot KV pages instead.
///
/// Try tighter reserves without trading away hot or total page capacity.
/// Every accepted plan is computed with `raw_vram_kv_budget - reserve` and
/// satisfies `reserve >= host_vmm_mmu_pt_reserve_bytes(plan.host_vmm_bytes)`,
/// so `plan.vram_bytes + reserve <= raw_vram_kv_budget` and the post-graph
/// margin is preserved. If the initial plan declines, keep pure VRAM. A
/// later decline does not invalidate an earlier feasible layout.
pub(crate) fn plan_two_tier_vmm_extension_with_mmu_pt_reserve(
    entries: &[PlaneEntry],
    raw_vram_kv_budget: u64,
    page_table_reach: u64,
    config: HostVmmTierConfig,
    gran: u64,
) -> Result<Option<(TwoTierVmmPlan, u64)>> {
    if !config.enabled() {
        return Ok(None);
    }
    let plan_for = |host_budget_bytes| {
        plan_within_host_budget(
            entries,
            raw_vram_kv_budget,
            page_table_reach,
            HostVmmTierConfig {
                host_budget_bytes,
                ..config
            },
            gran,
        )
    };
    let candidate = plan_for(config.host_budget_bytes)?;
    // Both auto sizing and explicit byte limits can leave a fractional
    // GiB tail that pushes the MMU reserve up by a full granule.
    let whole = (config.host_budget_bytes >> 30) << 30;
    if whole != 0 && whole != config.host_budget_bytes {
        if let Some(previous) = plan_for(whole)? {
            let capacity = |p: &TwoTierVmmPlan| (p.total_pages, p.vram_pages);
            if candidate
                .as_ref()
                .is_none_or(|(p, _)| capacity(&previous.0) > capacity(p))
            {
                return Ok(Some(previous));
            }
        }
    }
    Ok(candidate)
}

fn plan_within_host_budget(
    entries: &[PlaneEntry],
    raw_vram_kv_budget: u64,
    page_table_reach: u64,
    config: HostVmmTierConfig,
    gran: u64,
) -> Result<Option<(TwoTierVmmPlan, u64)>> {
    let mut reserve = host_vmm_mmu_pt_reserve_bytes(config.host_budget_bytes, gran);
    let mut rejected = 0;
    let mut best: Option<(TwoTierVmmPlan, u64)> = None;
    for _ in 0..16 {
        let vram_kv_budget = raw_vram_kv_budget.saturating_sub(reserve);
        let Some(plan) =
            plan_two_tier_vmm_extension(entries, vram_kv_budget, page_table_reach, config, gran)?
        else {
            break;
        };
        let needed = host_vmm_mmu_pt_reserve_bytes(plan.host_vmm_bytes, gran);
        if needed > reserve {
            // A larger VRAM allowance can pin more index pages and grow
            // spillover. Try its new requirement below the last safe bound.
            rejected = reserve;
            if best.as_ref().is_none_or(|(_, safe)| needed >= *safe) {
                break;
            }
        } else {
            // Plane rounding and the hot floor make capacity non-monotone.
            if best.as_ref().is_some_and(|(old, _)| {
                plan.total_pages < old.total_pages || plan.vram_pages < old.vram_pages
            }) {
                break;
            }
            best = Some((plan, reserve));
            if needed == reserve || needed <= rejected {
                break;
            }
        }
        reserve = needed;
    }
    Ok(best)
}

/// Device mapping abstraction enabling CPU-only mock testing of two-tier VMM
/// mapping alongside real `ember_cuda::Cuda`.
pub(crate) trait VmmTierMapper {
    fn map_vram_at(&mut self, va: u64, bytes: u64, label: &str) -> Result<u64>;
    fn map_host_numa_at(&mut self, va: u64, bytes: u64, label: &str) -> Result<u64>;
    fn rollback_segment(&mut self, va: u64, bytes: u64, handle: u64);
    fn clear_range(&mut self, va: u64, bytes: u64, label: &str) -> Result<()>;
}

/// Execute a validated [`TwoTierVmmPlan`] against `mapper` and update
/// `declared` in place with the extended page counts, tier boundary, KV plane
/// geometry, and mapped ranges.
///
/// Maps all [`BackingTier::HostNuma`] segments **first** and tracks every
/// mapped segment (both Host-NUMA and VRAM) so any failure during Host-NUMA
/// mapping, VRAM mapping, or boot clearing rolls back all mapped segments
/// atomically in reverse order before returning `Err`, leaving `declared`
/// untouched for a clean pure-VRAM fallback.
pub(crate) fn execute_two_tier_vmm_map<M: VmmTierMapper>(
    plan: &TwoTierVmmPlan,
    declared: &mut Declared,
    zero: bool,
    mapper: &mut M,
) -> Result<()> {
    let mut mapped: Vec<(u64, u64, u64)> = Vec::with_capacity(plan.segments.len());
    let rollback_all = |mapper: &mut M, mapped: Vec<(u64, u64, u64)>| {
        for (va, bytes, handle) in mapped.into_iter().rev() {
            mapper.rollback_segment(va, bytes, handle);
        }
    };
    // Phase 1: map all Host-NUMA spillover segments first; roll back atomically on error.
    for seg in &plan.segments {
        if seg.tier != BackingTier::HostNuma {
            continue;
        }
        match mapper.map_host_numa_at(seg.va, seg.bytes, &seg.plane_name) {
            Ok(handle) => mapped.push((seg.va, seg.bytes, handle)),
            Err(err) => {
                rollback_all(mapper, mapped);
                return Err(err);
            }
        }
    }
    // Phase 2: map VRAM (hot + pinned index) segments; roll back both VRAM and Host-NUMA on error.
    for seg in &plan.segments {
        if seg.tier == BackingTier::HostNuma {
            continue;
        }
        match mapper.map_vram_at(seg.va, seg.bytes, &seg.plane_name) {
            Ok(handle) => mapped.push((seg.va, seg.bytes, handle)),
            Err(err) => {
                rollback_all(mapper, mapped);
                return Err(err);
            }
        }
    }
    // Phase 3: clear segments when `--kv-hygiene strict` requests boot zeroing.
    if zero {
        for seg in &plan.segments {
            if let Err(err) = mapper.clear_range(seg.va, seg.bytes, &seg.plane_name) {
                rollback_all(mapper, mapped);
                return Err(err);
            }
        }
    }

    let continuation_bytes = declared
        .ranges
        .iter()
        .find(|(name, _, _)| name == "continuations")
        .map_or(0, |(_, lo, hi)| hi.saturating_sub(*lo));
    declared
        .ranges
        .retain(|(name, _, _)| name == "continuations");
    declared.ranges.extend(plan.ranges.iter().cloned());
    declared.kv_planes = plan.kv_planes.clone();
    declared.vmm_planes = plan.plane_descriptors();
    declared.pages = plan.total_pages;
    declared.vram_pages = plan.vram_pages;
    declared.host_vmm_pages = plan.host_vmm_pages;
    declared.bytes = continuation_bytes
        .saturating_add(plan.vram_bytes)
        .saturating_add(plan.host_vmm_bytes);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const GRAN: u64 = 2 * 1024 * 1024;
    const GIB: u64 = 1 << 30;

    /// Synthetic 8-plane DeepSeek-V4.1 layout matching the exact 113,920 B/page
    /// heterogeneous ratio (~90,624 B across 4 latent planes + ~23,296 B across
    /// 4 DSA index planes).
    fn synthetic_dsv41_layout(declared_pages: u64, vram_pages_baseline: u64) -> PlaneLayout {
        let specs = [
            ("layer2.latent_page", 22_656u64),
            ("layer2.index_page", 5_824u64),
            ("layer8.latent_page", 22_656u64),
            ("layer8.index_page", 5_824u64),
            ("layer14.latent_page", 22_656u64),
            ("layer14.index_page", 5_824u64),
            ("layer20.latent_page", 22_656u64),
            ("layer20.index_page", 5_824u64),
        ];
        let mut cursor = 0x10_0000_0000u64;
        let mut entries = Vec::new();
        let mut kv_planes = Vec::new();
        let mut ranges = Vec::new();
        let mut total_bytes = 0u64;

        // Add dedicated continuations entry (must stay untouched by KV tiering).
        let cont_bytes = 64 * 1024 * 1024;
        entries.push(PlaneEntry {
            name: "continuations".to_string(),
            va: cursor,
            declared: cont_bytes,
            size: cont_bytes,
            unit_bytes: 0,
            maps: true,
        });
        ranges.push(("continuations".to_string(), cursor, cursor + cont_bytes));
        total_bytes += cont_bytes;
        cursor += cont_bytes + GRAN;

        for (name, unit) in specs {
            let decl = align_up(declared_pages * unit, GRAN);
            let sz = align_up(vram_pages_baseline * unit, GRAN).min(decl);
            entries.push(PlaneEntry {
                name: name.to_string(),
                va: cursor,
                declared: decl,
                size: sz,
                unit_bytes: unit,
                maps: true,
            });
            kv_planes.push(KvPlane {
                va: cursor,
                page_bytes: unit,
                pages: sz / unit,
                ..Default::default()
            });
            ranges.push((name.to_string(), cursor, cursor + sz));
            total_bytes += sz;
            cursor += decl + GRAN;
        }
        PlaneLayout {
            entries,
            declared: Declared {
                mapped: 9,
                bytes: total_bytes,
                covered: 0,
                pages: vram_pages_baseline,
                vram_pages: vram_pages_baseline,
                host_vmm_pages: 0,
                page_bytes: 5_824,
                ranges,
                snapshot_row_lo: 257,
                snapshot_pages: Vec::new(),
                kv_planes,
                vmm_planes: Vec::new(),
            },
        }
    }

    #[derive(Default)]
    struct MockMapper {
        vram_maps: Vec<(String, u64, u64)>,
        host_maps: Vec<(String, u64, u64)>,
        rollbacks: Vec<(u64, u64, u64)>,
        clears: Vec<(String, u64, u64)>,
        op_order: Vec<&'static str>,
        fail_host_after: Option<usize>,
        fail_vram_after: Option<usize>,
    }

    impl VmmTierMapper for MockMapper {
        fn map_vram_at(&mut self, va: u64, bytes: u64, label: &str) -> Result<u64> {
            assert!(bytes.is_multiple_of(GRAN));
            if self
                .fail_vram_after
                .is_some_and(|limit| self.vram_maps.len() >= limit)
            {
                bail!("injected vram failure on {label}");
            }
            self.op_order.push("vram");
            let handle = 200 + self.vram_maps.len() as u64;
            self.vram_maps.push((label.to_string(), va, bytes));
            Ok(handle)
        }

        fn map_host_numa_at(&mut self, va: u64, bytes: u64, label: &str) -> Result<u64> {
            assert!(bytes.is_multiple_of(GRAN));
            if self
                .fail_host_after
                .is_some_and(|limit| self.host_maps.len() >= limit)
            {
                bail!("injected host-numa failure on {label}");
            }
            self.op_order.push("host");
            let handle = 100 + self.host_maps.len() as u64;
            self.host_maps.push((label.to_string(), va, bytes));
            Ok(handle)
        }

        fn rollback_segment(&mut self, va: u64, bytes: u64, handle: u64) {
            self.rollbacks.push((va, bytes, handle));
        }

        fn clear_range(&mut self, va: u64, bytes: u64, label: &str) -> Result<()> {
            self.clears.push((label.to_string(), va, bytes));
            Ok(())
        }
    }

    #[test]
    fn dsv41_two_tier_vmm_preserves_70pct_hot_vram_and_expands_live_kv_with_pinned_dsa_index() {
        // Live Super 4x RTX PRO 6000 geometry: ~10.65 GiB VRAM KV (93,488 pages/GPU)
        // + auto 32 GiB Host-NUMA budget, 500k declared VA reach.
        let vram_budget = 93_488 * 113_920;
        let baseline_pages = vram_budget / 113_920;
        let mut layout = synthetic_dsv41_layout(500_000, baseline_pages);

        let cfg = HostVmmTierConfig {
            host_budget_bytes: MAX_AUTO_HOST_VMM_BYTES_PER_RANK,
            auto_budget: false,
            pin_index_planes_in_vram: true,
            min_vram_kv_fraction_bps: DEFAULT_MIN_VRAM_KV_FRACTION_BPS,
        };
        let plan = plan_two_tier_vmm_extension(&layout.entries, vram_budget, 500_000, cfg, GRAN)
            .unwrap()
            .expect("should produce a two-tier VMM plan");

        // Strict budget & alignment invariants.
        assert!(plan.vram_bytes <= vram_budget);
        assert!(plan.host_vmm_bytes <= cfg.host_budget_bytes);
        assert_eq!(plan.pinned_index_planes, 4);
        assert_eq!(plan.host_spilled_planes, 4);
        assert_eq!(plan.vram_pages + plan.host_vmm_pages, plan.total_pages);
        // Default 70% hot-VRAM floor preserves ~65k hot GDDR7 pages/GPU (above
        // 145–256 active sessions) while expanding total live KV >2.1x (~200k+ pages/GPU,
        // +136k Host-NUMA VMM pages/GPU = +545k fleet warm prefix pages).
        assert!(
            plan.vram_pages >= (baseline_pages * 7 / 10).saturating_sub(256),
            "expected >=70% hot VRAM pages preserved, got {} vs baseline {}",
            plan.vram_pages,
            baseline_pages
        );
        assert!(
            plan.host_vmm_pages >= 130_000,
            "expected >=130k Host-NUMA pages/GPU, got {}",
            plan.host_vmm_pages
        );
        assert!(
            plan.total_pages > baseline_pages * 2,
            "expected >2x live pages, got {} vs baseline {}",
            plan.total_pages,
            baseline_pages
        );
        assert!(plan.pinned_index_vram_bytes > 0);

        // Explicit 25% hot-VRAM floor still unlocks >3x live pages when requested.
        let aggressive_cfg = HostVmmTierConfig {
            host_budget_bytes: 36 * GIB,
            auto_budget: false,
            pin_index_planes_in_vram: true,
            min_vram_kv_fraction_bps: 2_500,
        };
        let aggressive_plan = plan_two_tier_vmm_extension(
            &layout.entries,
            12 * GIB + 512 * 1024 * 1024,
            500_000,
            aggressive_cfg,
            GRAN,
        )
        .unwrap()
        .expect("aggressive floor plan");
        assert!(aggressive_plan.total_pages > ((12 * GIB + 512 * 1024 * 1024) / 113_920) * 3);

        // Execute against mock mapper and verify EVERY index plane is 100% VRAM
        // and EVERY latent plane is split into contiguous [VRAM | HostNuma].
        let mut mapper = MockMapper::default();
        execute_two_tier_vmm_map(&plan, &mut layout.declared, true, &mut mapper).unwrap();

        // 4 index planes (VRAM only) + 4 latent planes (VRAM prefix + chunked HostNuma tail).
        let expected_host_segs = plan
            .segments
            .iter()
            .filter(|s| s.tier == BackingTier::HostNuma)
            .count();
        assert_eq!(mapper.vram_maps.len(), 8);
        assert_eq!(mapper.host_maps.len(), expected_host_segs);
        assert!(expected_host_segs >= 4);
        assert_eq!(mapper.clears.len(), 8 + expected_host_segs);
        for (name, _, bytes) in &mapper.host_maps {
            assert!(
                !is_dsa_index_plane(name),
                "index plane {name} must stay pinned in VRAM"
            );
            assert!(
                *bytes > 0 && *bytes <= MAX_HOST_NUMA_SEGMENT_BYTES,
                "host segment for {name} must stay within MAX_HOST_NUMA_SEGMENT_BYTES, got {bytes}"
            );
        }
        // Contiguity check: for every latent plane, its Host-NUMA chunks form an
        // exact contiguous chain starting immediately after the VRAM hot prefix.
        let mut mapped_host_bytes_total = 0u64;
        for (name, vram_va, vram_bytes) in &mapper.vram_maps {
            if is_dsa_index_plane(name) {
                continue;
            }
            let mut expected_va = *vram_va + *vram_bytes;
            let mut plane_host_chunks = 0usize;
            for (h_name, host_va, host_bytes) in &mapper.host_maps {
                if h_name != name {
                    continue;
                }
                assert_eq!(*host_va, expected_va);
                assert!(*host_bytes > 0);
                expected_va += *host_bytes;
                mapped_host_bytes_total += *host_bytes;
                plane_host_chunks += 1;
            }
            assert!(
                plane_host_chunks >= 1,
                "latent plane {name} must spill to Host-NUMA"
            );
        }
        assert_eq!(mapped_host_bytes_total, plan.host_vmm_bytes);
        assert_eq!(layout.declared.pages, plan.total_pages);
        assert_eq!(layout.declared.vram_pages, plan.vram_pages);
        assert_eq!(layout.declared.host_vmm_pages, plan.host_vmm_pages);
        assert_eq!(layout.declared.vmm_planes.len(), 8);
        assert_eq!(
            layout
                .declared
                .vmm_planes
                .iter()
                .filter(|p| p.pinned_in_vram)
                .count(),
            4
        );
        assert_eq!(
            layout
                .declared
                .vmm_planes
                .iter()
                .filter(|p| !p.pinned_in_vram)
                .count(),
            4
        );
        assert!(layout
            .declared
            .ranges
            .iter()
            .any(|(n, _, _)| n == "continuations"));
    }

    #[test]
    fn two_tier_mmu_pt_reserve_prefers_hot_pages_on_fractional_budget_tie() {
        let entry = PlaneEntry {
            name: "layer0.latent_page".to_string(),
            va: GRAN,
            declared: 4096 * GRAN,
            size: 1004 * GRAN,
            unit_bytes: GRAN,
            maps: true,
        };
        for (extra, expected) in [(1, (1000, 3048, 4)), (2, (999, 3049, 5))] {
            let config = HostVmmTierConfig {
                host_budget_bytes: 4 * GIB + extra * GRAN,
                auto_budget: false,
                pin_index_planes_in_vram: false,
                min_vram_kv_fraction_bps: 7_000,
            };
            let (plan, reserve) = plan_two_tier_vmm_extension_with_mmu_pt_reserve(
                std::slice::from_ref(&entry),
                entry.size,
                4096,
                config,
                GRAN,
            )
            .unwrap()
            .unwrap();
            assert_eq!(
                (plan.vram_pages, plan.total_pages, reserve / GRAN),
                expected
            );
            assert!(plan.vram_bytes + reserve <= entry.size);
            assert!(plan.host_vmm_bytes <= config.host_budget_bytes);
        }
    }

    #[test]
    fn two_tier_mmu_pt_reserve_handles_pinned_rebound_and_rounding() {
        // Each index plane stays in VRAM across the entire mapped range.
        let plan =
            |latent_count: usize, latent_unit, index_unit, baseline: u64, reach, host_gib: u64| {
                let mut entries = Vec::new();
                let mut va = GRAN;
                let mut raw = 0;
                for i in 0..=latent_count {
                    let (name, unit_bytes) = if i == latent_count {
                        ("layer0.index_page".to_string(), index_unit)
                    } else {
                        (format!("layer{i}.latent_page"), latent_unit)
                    };
                    let size = baseline * unit_bytes;
                    let declared = reach * unit_bytes;
                    entries.push(PlaneEntry {
                        name,
                        va,
                        declared,
                        size,
                        unit_bytes,
                        maps: true,
                    });
                    va += declared;
                    raw += size;
                }
                let config = HostVmmTierConfig {
                    host_budget_bytes: host_gib * GIB,
                    auto_budget: false,
                    pin_index_planes_in_vram: true,
                    min_vram_kv_fraction_bps: 7_000,
                };
                let (p, reserve) = plan_two_tier_vmm_extension_with_mmu_pt_reserve(
                    &entries, raw, reach, config, GRAN,
                )
                .unwrap()
                .unwrap();
                assert!(p.vram_bytes + reserve <= raw);
                assert!(host_vmm_mmu_pt_reserve_bytes(p.host_vmm_bytes, GRAN) <= reserve);
                (p.vram_pages, p.total_pages, reserve / GRAN)
            };
        // 22 granules -> 510 host pages -> 1 granule. That trial maps
        // 516 host pages, requiring two granules, not a return to 22.
        assert_eq!(plan(1, GRAN, GRAN, 861, 1_118, 22), (602, 1_118, 2));
        // Tightening 3 -> 1 raises the floor from 20 to 21. Rounding
        // four latent planes up to 24 hot pages cuts total pages to 88.
        assert_eq!(plan(4, GRAN / 4, GRAN / 8, 32, 256, 3), (20, 104, 3));
    }

    #[test]
    fn two_tier_mmu_pt_reserve_tracks_actual_host_vmm_bytes_and_reclaims_vram() {
        let vram_budget = 93_488 * 113_920;
        let baseline_pages = vram_budget / 113_920;
        let reach = 120_000u64;
        let layout = synthetic_dsv41_layout(reach, baseline_pages);
        let cfg = HostVmmTierConfig {
            host_budget_bytes: MAX_AUTO_HOST_VMM_BYTES_PER_RANK,
            auto_budget: false,
            pin_index_planes_in_vram: true,
            min_vram_kv_fraction_bps: DEFAULT_MIN_VRAM_KV_FRACTION_BPS,
        };
        let budget_reserve = host_vmm_mmu_pt_reserve_bytes(cfg.host_budget_bytes, GRAN);
        let (plan, reserve) = plan_two_tier_vmm_extension_with_mmu_pt_reserve(
            &layout.entries,
            vram_budget,
            reach,
            cfg,
            GRAN,
        )
        .unwrap()
        .expect("declared reach should still allow a Host-NUMA tail");

        // The declared reach caps host spillover far below the 32 GiB budget,
        // so the reserve must shrink to the mapped Host-NUMA bytes.
        assert!(plan.host_vmm_bytes < cfg.host_budget_bytes);
        assert!(reserve < budget_reserve);
        assert_eq!(
            reserve,
            host_vmm_mmu_pt_reserve_bytes(plan.host_vmm_bytes, GRAN)
        );
        assert!(plan.vram_bytes <= vram_budget.saturating_sub(reserve));
        assert!(plan.vram_bytes.saturating_add(reserve) <= vram_budget);

        // The reclaimed reserve becomes hot VRAM KV pages instead of idle
        // page-table headroom, never widening past the declared reach.
        let legacy = plan_two_tier_vmm_extension(
            &layout.entries,
            vram_budget.saturating_sub(budget_reserve),
            reach,
            cfg,
            GRAN,
        )
        .unwrap()
        .expect("the conservative budget-reserve plan must still exist");
        assert!(plan.vram_pages > legacy.vram_pages);
        assert!(plan.total_pages >= legacy.total_pages);
        assert!(plan.total_pages <= reach);
    }

    #[test]
    fn two_tier_mmu_pt_reserve_matches_budget_reserve_when_host_budget_is_used() {
        let vram_budget = 93_488 * 113_920;
        let baseline_pages = vram_budget / 113_920;
        let reach = 500_000u64;
        let layout = synthetic_dsv41_layout(reach, baseline_pages);
        // Without pinned DSA index planes the Host-NUMA budget binds before
        // the owning-GPU VRAM budget or declared reach does.
        let cfg = HostVmmTierConfig {
            host_budget_bytes: MAX_AUTO_HOST_VMM_BYTES_PER_RANK,
            auto_budget: false,
            pin_index_planes_in_vram: false,
            min_vram_kv_fraction_bps: DEFAULT_MIN_VRAM_KV_FRACTION_BPS,
        };
        let budget_reserve = host_vmm_mmu_pt_reserve_bytes(cfg.host_budget_bytes, GRAN);
        let (plan, reserve) = plan_two_tier_vmm_extension_with_mmu_pt_reserve(
            &layout.entries,
            vram_budget,
            reach,
            cfg,
            GRAN,
        )
        .unwrap()
        .expect("500k declared reach should use the full Host-NUMA budget");
        assert_eq!(reserve, budget_reserve);
        let legacy = plan_two_tier_vmm_extension(
            &layout.entries,
            vram_budget.saturating_sub(budget_reserve),
            reach,
            cfg,
            GRAN,
        )
        .unwrap()
        .expect("conservative plan");
        assert_eq!(plan.vram_pages, legacy.vram_pages);
        assert_eq!(plan.total_pages, legacy.total_pages);
        assert_eq!(plan.host_vmm_bytes, legacy.host_vmm_bytes);
    }

    #[test]
    fn unpinned_index_mode_preserves_full_vram_and_expands_5x_across_all_planes() {
        let vram_budget = 12 * GIB + 512 * 1024 * 1024;
        let baseline_pages = vram_budget / 113_920;
        let layout = synthetic_dsv41_layout(600_000, baseline_pages);

        let cfg = HostVmmTierConfig {
            host_budget_bytes: 48 * GIB,
            auto_budget: false,
            pin_index_planes_in_vram: false,
            min_vram_kv_fraction_bps: DEFAULT_MIN_VRAM_KV_FRACTION_BPS,
        };
        let plan = plan_two_tier_vmm_extension(&layout.entries, vram_budget, 600_000, cfg, GRAN)
            .unwrap()
            .expect("unpinned two-tier VMM plan");

        assert!(plan.vram_bytes <= vram_budget);
        assert!(plan.host_vmm_bytes <= cfg.host_budget_bytes);
        assert_eq!(plan.pinned_index_planes, 0);
        assert_eq!(plan.host_spilled_planes, 8);
        assert_eq!(plan.pinned_index_vram_bytes, 0);
        // Almost 100% of VRAM stays hot pages + ~450k Host-NUMA pages -> ~4.8x total!
        assert!(plan.vram_pages >= baseline_pages.saturating_sub(256));
        assert!(plan.total_pages > baseline_pages * 4);
    }

    #[test]
    fn disabled_or_va_saturated_layout_returns_none_with_zero_change() {
        let vram_budget = 12 * GIB;
        let baseline_pages = vram_budget / 113_920;
        let layout = synthetic_dsv41_layout(baseline_pages, baseline_pages);

        // Disabled config returns None.
        assert!(plan_two_tier_vmm_extension(
            &layout.entries,
            vram_budget,
            500_000,
            HostVmmTierConfig::default(),
            GRAN,
        )
        .unwrap()
        .is_none());

        // Enabled config when VA declared extent is already saturated returns None.
        let enabled = HostVmmTierConfig {
            host_budget_bytes: 32 * GIB,
            ..HostVmmTierConfig::default()
        };
        assert!(
            plan_two_tier_vmm_extension(&layout.entries, vram_budget, 500_000, enabled, GRAN)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn env_config_parser_handles_bytes_gib_pin_index_and_rejects_garbage() {
        assert_eq!(
            HostVmmTierConfig::from_env_values(None, None, None).unwrap(),
            HostVmmTierConfig::default()
        );
        let c1 = HostVmmTierConfig::from_env_values(None, Some("36"), Some("true")).unwrap();
        assert_eq!(c1.host_budget_bytes, 36 * GIB);
        assert!(c1.pin_index_planes_in_vram);

        // Exact bytes takes precedence over GiB, while empty/whitespace bytes falls through to GiB.
        let c2 =
            HostVmmTierConfig::from_env_values(Some("67108864"), Some("36"), Some("0")).unwrap();
        assert_eq!(c2.host_budget_bytes, 67_108_864);
        assert!(!c2.pin_index_planes_in_vram);

        let c3 = HostVmmTierConfig::from_env_values(Some(""), Some("36"), Some("")).unwrap();
        assert_eq!(c3.host_budget_bytes, 36 * GIB);
        assert!(c3.pin_index_planes_in_vram);

        let c4 = HostVmmTierConfig::from_env_values(Some("   "), Some("12"), None).unwrap();
        assert_eq!(c4.host_budget_bytes, 12 * GIB);
        assert!(c4.pin_index_planes_in_vram);

        assert!(HostVmmTierConfig::from_env_values(Some("not-a-num"), None, None).is_err());
        assert!(HostVmmTierConfig::from_env_values(None, Some("36"), Some("maybe")).is_err());
    }

    #[test]
    fn small_vram_budget_preserves_nonzero_hot_vram_floor() {
        // Tiny VRAM budget where 25% of baseline_vram_pages would integer-divide to 0:
        // planner must never produce a plan with `vram_pages == 0` when a positive VRAM
        // floor was requested.
        let vram_budget = 2 * GRAN * 8; // 32 MiB across 8 planes -> small page count
        let baseline_pages = vram_budget / 113_920;
        let layout = synthetic_dsv41_layout(40_000, baseline_pages.max(1));
        let cfg = HostVmmTierConfig {
            host_budget_bytes: 2 * GIB,
            auto_budget: false,
            pin_index_planes_in_vram: true,
            min_vram_kv_fraction_bps: DEFAULT_MIN_VRAM_KV_FRACTION_BPS,
        };
        if let Some(plan) =
            plan_two_tier_vmm_extension(&layout.entries, vram_budget, 40_000, cfg, GRAN).unwrap()
        {
            assert!(
                plan.vram_pages >= 1,
                "positive min_vram_kv_fraction_bps must preserve at least 1 hot VRAM page"
            );
            assert!(plan.vram_bytes <= vram_budget);
            assert!(plan.host_vmm_bytes <= cfg.host_budget_bytes);
        }
    }

    #[test]
    fn zero_false_skips_boot_clears_and_full_vram_floor_blocks_index_carve() {
        let vram_budget = 12 * GIB;
        let baseline_pages = vram_budget / 113_920;
        let mut layout = synthetic_dsv41_layout(400_000, baseline_pages);

        // Requiring 100% of VRAM for hot KV leaves zero room to carve pinned DSA index
        // extensions, so the planner cleanly declines rather than violating the floor.
        let strict_floor = HostVmmTierConfig {
            host_budget_bytes: 36 * GIB,
            auto_budget: false,
            pin_index_planes_in_vram: true,
            min_vram_kv_fraction_bps: 10_000,
        };
        assert!(plan_two_tier_vmm_extension(
            &layout.entries,
            vram_budget,
            400_000,
            strict_floor,
            GRAN
        )
        .unwrap()
        .is_none());

        // When `zero = false`, execute_two_tier_vmm_map maps both tiers with zero boot clears.
        let cfg = HostVmmTierConfig {
            host_budget_bytes: 24 * GIB,
            auto_budget: false,
            pin_index_planes_in_vram: true,
            min_vram_kv_fraction_bps: DEFAULT_MIN_VRAM_KV_FRACTION_BPS,
        };
        let plan = plan_two_tier_vmm_extension(&layout.entries, vram_budget, 400_000, cfg, GRAN)
            .unwrap()
            .expect("two-tier plan");
        let mut mapper = MockMapper::default();
        execute_two_tier_vmm_map(&plan, &mut layout.declared, false, &mut mapper).unwrap();
        let expected_host_segs = plan
            .segments
            .iter()
            .filter(|s| s.tier == BackingTier::HostNuma)
            .count();
        assert_eq!(mapper.vram_maps.len(), 8);
        assert_eq!(mapper.host_maps.len(), expected_host_segs);
        assert!(mapper.clears.is_empty());
        // Host-NUMA segments always map strictly before VRAM segments so any
        // Host-NUMA failure rolls back cleanly without touching VRAM.
        assert!(mapper.op_order[..expected_host_segs]
            .iter()
            .all(|&op| op == "host"));
        assert!(mapper.op_order[expected_host_segs..]
            .iter()
            .all(|&op| op == "vram"));
    }

    #[test]
    fn host_numa_and_vram_mapping_failures_roll_back_atomically() {
        let vram_budget = 12 * GIB;
        let baseline_pages = vram_budget / 113_920;
        let mut layout = synthetic_dsv41_layout(400_000, baseline_pages);
        let original_pages = layout.declared.pages;

        let cfg = HostVmmTierConfig {
            host_budget_bytes: 24 * GIB,
            ..HostVmmTierConfig::default()
        };
        let plan = plan_two_tier_vmm_extension(&layout.entries, vram_budget, 400_000, cfg, GRAN)
            .unwrap()
            .expect("two-tier plan");
        let host_seg_count = plan
            .segments
            .iter()
            .filter(|s| s.tier == BackingTier::HostNuma)
            .count();
        assert!(host_seg_count >= 4);

        // Phase 1 failure on the 3rd Host-NUMA chunk: first 2 handles must roll
        // back in reverse order, ZERO VRAM maps may occur, and `declared` stays intact.
        let mut mapper = MockMapper {
            fail_host_after: Some(2),
            ..MockMapper::default()
        };
        assert!(execute_two_tier_vmm_map(&plan, &mut layout.declared, true, &mut mapper).is_err());
        assert_eq!(mapper.host_maps.len(), 2);
        assert_eq!(mapper.vram_maps.len(), 0);
        assert_eq!(mapper.clears.len(), 0);
        assert_eq!(mapper.rollbacks.len(), 2);
        assert_eq!(mapper.rollbacks[0].2, 101);
        assert_eq!(mapper.rollbacks[1].2, 100);
        assert_eq!(layout.declared.pages, original_pages);
        assert_eq!(layout.declared.host_vmm_pages, 0);

        // Phase 2 failure on the 3rd VRAM plane: rolls back the 2 mapped VRAM
        // segments AND all Host-NUMA chunks in reverse order so a subsequent
        // pure-VRAM fallback never collides with leftover VAs or leaks handles.
        let mut mapper = MockMapper {
            fail_vram_after: Some(2),
            ..MockMapper::default()
        };
        assert!(execute_two_tier_vmm_map(&plan, &mut layout.declared, true, &mut mapper).is_err());
        assert_eq!(mapper.host_maps.len(), host_seg_count);
        assert_eq!(mapper.vram_maps.len(), 2);
        assert_eq!(mapper.clears.len(), 0);
        let rolled: Vec<u64> = mapper.rollbacks.iter().map(|r| r.2).collect();
        let mut expected_rolled = vec![201u64, 200u64];
        for i in (0..host_seg_count as u64).rev() {
            expected_rolled.push(100 + i);
        }
        assert_eq!(rolled, expected_rolled);
        assert_eq!(layout.declared.pages, original_pages);
        assert_eq!(layout.declared.host_vmm_pages, 0);
    }

    #[test]
    fn auto_host_vmm_budget_2mib_alignment_recovers_capacity_within_headroom() {
        const MIB: u64 = 1 << 20;
        let align = AUTO_HOST_VMM_BUDGET_ALIGN_BYTES;
        assert_eq!(align, GRAN);

        // Non-integral 430 GiB / 189 GiB Engram scenario: whole-GiB flooring
        // discarded 912 MiB/rank; 2 MiB flooring recovers all but the final
        // sub-granularity remainder while staying inside the 25% + 32 GiB
        // host safety cushion.
        let usable = 430 * GIB;
        let engram = 189 * GIB;
        let usable_after_engram = usable - engram;
        let fallback_overflow = usable_after_engram / 4;
        let net_headroom =
            usable_after_engram - fallback_overflow - AUTO_HOST_VMM_OS_HEADROOM_BYTES;
        let world_budget = (net_headroom as u128 * AUTO_HOST_VMM_HEADROOM_NUM as u128)
            / AUTO_HOST_VMM_HEADROOM_DEN as u128;
        let budget = resolve_auto_host_vmm_budget_bytes(Some(usable), engram, 4);
        assert_eq!(budget % align, 0);
        assert_eq!(budget, 27 * GIB + 912 * MIB);
        assert_eq!(budget - ((budget >> 30) << 30), 912 * MIB);
        assert_eq!(budget - 27 * GIB, 912 * MIB);
        assert!(u128::from(budget) * 4 <= world_budget);
        // At least 25% of post-Engram, post-overflow host plus the 32 GiB OS
        // reservation stays untouched at world scope.
        let world_allocated = budget * 4;
        assert!(usable_after_engram - fallback_overflow - world_allocated >= 32 * GIB);
        assert!(
            (usable_after_engram - fallback_overflow - world_allocated)
                >= (usable_after_engram - fallback_overflow) / 4
        );

        // Every auto-resolved budget is mapping-granularity aligned and clamped
        // to [MIN, MAX]; the sub-granularity remainder is never rounded up.
        for usable_gib in [48u64, 64, 128, 155, 192, 256, 430, 512, 1024] {
            let b = resolve_auto_host_vmm_budget_bytes(Some(usable_gib * GIB), 0, 4);
            assert_eq!(b % align, 0, "usable {usable_gib} GiB budget {b}");
            assert!(
                b == 0
                    || (MIN_AUTO_HOST_VMM_BYTES_PER_RANK..=MAX_AUTO_HOST_VMM_BYTES_PER_RANK)
                        .contains(&b)
            );
        }

        // Mapped Host-NUMA KV pages follow the recovered budget on the
        // synthetic DSV41 layout (all plane bytes spill to Host-NUMA): the
        // 912 MiB budget increase maps 8,392 additional DSV41 113,920 B
        // Host-NUMA pages/rank after per-plane 2 MiB granularity rounding
        // (~4.30M fleet KV tokens at 128 tokens/page across 4 ranks).
        let vram_budget = 8 * GIB;
        let baseline_pages = vram_budget / 113_920;
        let old_budget = 27 * GIB;
        let make_cfg = |host_budget_bytes| HostVmmTierConfig {
            host_budget_bytes,
            auto_budget: false,
            pin_index_planes_in_vram: false,
            min_vram_kv_fraction_bps: 0,
        };
        let old_layout = synthetic_dsv41_layout(500_000, baseline_pages);
        let old_plan = plan_two_tier_vmm_extension(
            &old_layout.entries,
            vram_budget,
            500_000,
            make_cfg(old_budget),
            GRAN,
        )
        .unwrap()
        .expect("old budget plan");
        let new_layout = synthetic_dsv41_layout(500_000, baseline_pages);
        let new_plan = plan_two_tier_vmm_extension(
            &new_layout.entries,
            vram_budget,
            500_000,
            make_cfg(budget),
            GRAN,
        )
        .unwrap()
        .expect("aligned budget plan");
        let recovered_pages = new_plan.host_vmm_pages - old_plan.host_vmm_pages;
        assert_eq!(recovered_pages, 8_392);
        assert!(new_plan.host_vmm_bytes <= budget);
        assert!(new_plan.host_vmm_bytes > old_plan.host_vmm_bytes);
        // Four ranks × 128 tokens/DSV41 page × 8,392 recovered pages/rank.
        assert_eq!(recovered_pages * 128 * 4, 4_296_704);
    }

    #[test]
    fn auto_host_vmm_budget_is_engram_invariant_safe_and_computes_mmu_pt_reserve() {
        // Parsing `EMBER_KV_HOST_VMM_GIB=auto` enables `auto_budget` without an explicit byte cap.
        let auto_cfg = HostVmmTierConfig::from_env_values(None, Some("AUTO"), None).unwrap();
        assert!(auto_cfg.auto_budget);
        assert!(auto_cfg.enabled());
        assert_eq!(auto_cfg.host_budget_bytes, 0);

        // Explicit BYTES still overrides `GIB=auto`.
        let override_cfg =
            HostVmmTierConfig::from_env_values(Some("67108864"), Some("auto"), None).unwrap();
        assert!(!override_cfg.auto_budget);
        assert_eq!(override_cfg.host_budget_bytes, 67_108_864);

        // Default-on paged `ember serve` boots enable `auto_budget` when env vars
        // are unset, while explicit `0`/`off`/`false`/`none` or `BYTES=0` disable it.
        let default_on =
            HostVmmTierConfig::from_env_values_with_default_auto(None, None, None, true).unwrap();
        assert!(default_on.auto_budget);
        assert!(default_on.enabled());
        for off in ["0", "off", "OFF", "false", "none"] {
            let disabled =
                HostVmmTierConfig::from_env_values_with_default_auto(None, Some(off), None, true)
                    .unwrap();
            assert!(!disabled.enabled(), "{off:?} must disable default-auto VMM");
        }
        let disabled_bytes =
            HostVmmTierConfig::from_env_values_with_default_auto(Some("0"), None, None, true)
                .unwrap();
        assert!(!disabled_bytes.enabled());
        // Non-paged / deterministic / `ember infer` boots stay off when unset.
        let default_off =
            HostVmmTierConfig::from_env_values_with_default_auto(None, None, None, false).unwrap();
        assert!(!default_off.enabled());

        // Cold-boot and mid-warm Engram reservation: `MemAvailable` and cgroup
        // headroom only exclude `mlock`ed (`unevictable`) pages, while unlocked
        // `resident_bytes` / `warmed_bytes` still count as reclaimable file
        // cache. `unwarmed_engram_host_bytes` must therefore deduct only
        // `locked_bytes` so `usable - unwarmed` stays invariant across cold
        // boot, initial `mincore` sample (`resident > 0, locked == 0`),
        // mid-walk locking, warm done, and unlocked (`mlock=off`) boots.
        let planned_engram = 196 * GIB;
        let cold_pub = crate::engram_resident::EngramResidentCounters::default();
        assert_eq!(
            unwarmed_engram_host_bytes(cold_pub, planned_engram),
            planned_engram
        );
        let pre_lock_cached_pub = crate::engram_resident::EngramResidentCounters {
            total_bytes: planned_engram,
            warmed_bytes: 0,
            resident_bytes: 169 * GIB,
            locked_bytes: 0,
            ..Default::default()
        };
        assert_eq!(
            unwarmed_engram_host_bytes(pre_lock_cached_pub, planned_engram),
            planned_engram,
            "unlocked resident page-cache bytes are still in MemAvailable/cgroup headroom and must not reduce unwarmed reservation"
        );
        let unlocked_done_pub = crate::engram_resident::EngramResidentCounters {
            total_bytes: planned_engram,
            warmed_bytes: planned_engram,
            resident_bytes: planned_engram,
            locked_bytes: 0,
            ..Default::default()
        };
        assert_eq!(
            unwarmed_engram_host_bytes(unlocked_done_pub, planned_engram),
            planned_engram,
            "unlocked warm (mlock off/refused) must still reserve full Engram RAM"
        );
        let half_locked_pub = crate::engram_resident::EngramResidentCounters {
            total_bytes: planned_engram,
            warmed_bytes: 120 * GIB,
            resident_bytes: 169 * GIB,
            locked_bytes: 100 * GIB,
            ..Default::default()
        };
        assert_eq!(
            unwarmed_engram_host_bytes(half_locked_pub, planned_engram),
            96 * GIB
        );
        let warm_locked_pub = crate::engram_resident::EngramResidentCounters {
            total_bytes: planned_engram,
            warmed_bytes: planned_engram,
            resident_bytes: planned_engram,
            locked_bytes: planned_engram,
            ..Default::default()
        };
        assert_eq!(
            unwarmed_engram_host_bytes(warm_locked_pub, planned_engram),
            0
        );
        // 256 GiB host with 196 GiB planned Engram fails closed to 0 GiB/rank
        // instead of over-committing Host-NUMA VMM before Engram warms.
        assert_eq!(
            resolve_auto_host_vmm_budget_bytes(
                Some(256 * GIB),
                unwarmed_engram_host_bytes(cold_pub, planned_engram),
                4,
            ),
            0
        );

        // 430 GiB 4-rank host with 189 GiB Engram: identical budget across
        // 0% locked, initial mincore sample (169 GiB resident, 0 locked),
        // 50% locked, and 100% locked.
        let engram_bytes = 189 * GIB;
        let at_cold = resolve_auto_host_vmm_budget_bytes(Some(430 * GIB), engram_bytes, 4);
        let at_sampled = resolve_auto_host_vmm_budget_bytes(
            Some(430 * GIB),
            unwarmed_engram_host_bytes(
                crate::engram_resident::EngramResidentCounters {
                    total_bytes: engram_bytes,
                    resident_bytes: 169 * GIB,
                    locked_bytes: 0,
                    ..Default::default()
                },
                engram_bytes,
            ),
            4,
        );
        let at_mid = resolve_auto_host_vmm_budget_bytes(
            Some(430 * GIB - 100 * GIB),
            unwarmed_engram_host_bytes(
                crate::engram_resident::EngramResidentCounters {
                    total_bytes: engram_bytes,
                    resident_bytes: 169 * GIB,
                    warmed_bytes: 110 * GIB,
                    locked_bytes: 100 * GIB,
                    ..Default::default()
                },
                engram_bytes,
            ),
            4,
        );
        let at_warm = resolve_auto_host_vmm_budget_bytes(Some(430 * GIB - engram_bytes), 0, 4);
        assert_eq!(at_cold, at_sampled);
        assert_eq!(at_cold, at_mid);
        assert_eq!(at_cold, at_warm);
        // 430 GiB - 189 GiB Engram = 241 GiB; 3/4 headroom, -32 GiB OS,
        // 3/4 live, /4 ranks = 27.890625 GiB -> 2 MiB-aligned floor
        // 27 GiB + 912 MiB (previously floored to 27 GiB, losing 912 MiB/rank).
        assert_eq!(at_cold, 27 * GIB + 912 * (1 << 20));

        // Exact pending SnapshotOverflow reservation avoids double-taxing
        // already-pinned boot-seed slabs and stays invariant as ranks pre-pin.
        // 448 GiB cgroup Super scenario: ~185 GiB post-Engram headroom, 46.4 GiB
        // planned C1024 overflow with 6.7 GiB boot-seed already pinned -> 39.7 GiB pending.
        let pending_c1024 = 40 * GIB;
        let super_before_seed =
            resolve_auto_host_vmm_budget_bytes_with(Some(192 * GIB), 0, Some(47 * GIB), 4);
        let super_after_seed =
            resolve_auto_host_vmm_budget_bytes_with(Some(185 * GIB), 0, Some(pending_c1024), 4);
        assert_eq!(super_before_seed, super_after_seed);
        assert_eq!(super_after_seed, 21 * GIB + 192 * (1 << 20));
        // Tighter 155 GiB post-Engram Super boot still yields 15.5625 GiB/rank
        // (15 GiB + 576 MiB; 62.25 GiB world, leaving 52.75 GiB free above
        // Engram + Overflow + VMM).
        assert_eq!(
            resolve_auto_host_vmm_budget_bytes_with(Some(155 * GIB), 0, Some(pending_c1024), 4),
            15 * GIB + 576 * (1 << 20)
        );
        // Dense / non-overflow boot (`Some(0)`) pays no 25% overflow tax.
        assert_eq!(
            resolve_auto_host_vmm_budget_bytes_with(Some(160 * GIB), 0, Some(0), 4),
            24 * GIB
        );
        // PrepinnedHostOverflowGuard balances cleanly across acquire/drop.
        let base_prepinned = prepinned_host_overflow_bytes();
        {
            let _g1 = PrepinnedHostOverflowGuard::register(2 * GIB);
            let _g2 = PrepinnedHostOverflowGuard::register(3 * GIB);
            assert_eq!(prepinned_host_overflow_bytes(), base_prepinned + 5 * GIB);
        }
        assert_eq!(prepinned_host_overflow_bytes(), base_prepinned);

        // 512 GiB 4-rank host with 189 GiB Engram and 1 TiB host both cap at 32 GiB/rank.
        assert_eq!(
            resolve_auto_host_vmm_budget_bytes(Some(512 * GIB), engram_bytes, 4),
            MAX_AUTO_HOST_VMM_BYTES_PER_RANK
        );
        assert_eq!(
            resolve_auto_host_vmm_budget_bytes(Some(1024 * GIB), engram_bytes, 4),
            MAX_AUTO_HOST_VMM_BYTES_PER_RANK
        );

        // Small host or unknown memory fails closed to 0 (pure VRAM).
        assert_eq!(resolve_auto_host_vmm_budget_bytes(None, 0, 4), 0);
        assert_eq!(resolve_auto_host_vmm_budget_bytes(Some(32 * GIB), 0, 1), 0);

        // Owning-GPU MMU page-table headroom: 2 MiB per 1 GiB mapped, granularity-aligned.
        assert_eq!(host_vmm_mmu_pt_reserve_bytes(0, GRAN), 0);
        assert_eq!(host_vmm_mmu_pt_reserve_bytes(24 * GIB, GRAN), 48 << 20);
        assert_eq!(host_vmm_mmu_pt_reserve_bytes(32 * GIB, GRAN), 64 << 20);

        // `vmm_physical_page_reach` unlocks full int32 page-id reach (`i32::MAX + 1`,
        // bounded per-plane by `declared / unit_bytes`) instead of capping at `C * R`.
        let mk_plan = |buffers: Vec<ember_core::plan::BufferBinding>| ember_core::LoadPlan {
            reservations: Vec::new(),
            allocations: Vec::new(),
            model_bytes: 0,
            stored_bytes: 0,
            modules: 0,
            kernels: 0,
            graphs: 0,
            concurrency: 256,
            state_pool_bytes: 0,
            scheduler_buffers: buffers.len(),
            buffers,
            violations: Vec::new(),
            notes: Vec::new(),
        };
        let int32_plan = mk_plan(vec![ember_core::plan::BufferBinding {
            name: "page_tables".into(),
            capacity: 256 * 1024 * 4,
            dtype: "int32".into(),
            shape: vec![256, 1024],
            device: None,
            offset: None,
            arena_selector: None,
        }]);
        assert_eq!(
            super::super::layout::vmm_physical_page_reach(&int32_plan),
            i32::MAX as u64 + 1
        );
        let int16_plan = mk_plan(vec![ember_core::plan::BufferBinding {
            name: "page_tables".into(),
            capacity: 256 * 1024 * 2,
            dtype: "int16".into(),
            shape: vec![256, 1024],
            device: None,
            offset: None,
            arena_selector: None,
        }]);
        assert_eq!(
            super::super::layout::vmm_physical_page_reach(&int16_plan),
            1024
        );
        assert_eq!(
            super::super::layout::vmm_physical_page_reach(&mk_plan(Vec::new())),
            1
        );
    }

    #[test]
    fn payload2_interleaved_kv_pages_with_zero_alloc_declared_unlocks_host_numa_vmm() {
        // Exact Payload-2 Export #1 layout on 4x RTX PRO 6000 (96 GiB):
        // `payload2/rank.rs` sets `Device::size == 0` AND `Device::size2 == 0`
        // (`Allocation::declared == 0`) for runtime-sized planes while
        // `cache.kv_pages` carries the signed reserved geometry (`96 GiB` /
        // `~904,838` pages of `113,920 B`) inside a `96 GiB` `Reservation`.
        const GIB: u64 = 1 << 30;
        const PAGE_BYTES: u64 = 113_920;
        const MAX_PAGES: u64 = (96 * GIB) / PAGE_BYTES;
        const PLANE_CAP: u64 = MAX_PAGES * PAGE_BYTES;
        const STATE_BYTES: u64 = 641 * 3_043_840;
        const CONT_VA: u64 = 0x09_0000_0000;
        const KV_VA: u64 = 0x20_0000_0000;

        let plan = ember_core::LoadPlan {
            reservations: vec![
                ember_core::manifest::Reservation {
                    base: CONT_VA,
                    size: 64 * GIB,
                },
                ember_core::manifest::Reservation {
                    base: KV_VA,
                    size: 96 * GIB,
                },
            ],
            allocations: vec![
                ember_core::plan::Allocation {
                    name: "continuations".into(),
                    va: CONT_VA,
                    size: 0,
                    declared: 0,
                    storage: String::new(),
                    extents: 0,
                    stored: 0,
                    arena: 0,
                    memory: ember_core::Memory::Device,
                },
                ember_core::plan::Allocation {
                    name: "kv_pages".into(),
                    va: KV_VA,
                    size: 0,
                    declared: 0,
                    storage: String::new(),
                    extents: 0,
                    stored: 0,
                    arena: 1,
                    memory: ember_core::Memory::Device,
                },
            ],
            model_bytes: 0,
            stored_bytes: 0,
            modules: 0,
            kernels: 0,
            graphs: 0,
            concurrency: 256,
            state_pool_bytes: STATE_BYTES,
            scheduler_buffers: 3,
            buffers: vec![
                ember_core::plan::BufferBinding {
                    name: "state_pool".into(),
                    capacity: STATE_BYTES,
                    dtype: "uint8".into(),
                    shape: vec![641, 3_043_840],
                    device: Some("continuations".into()),
                    offset: Some(0),
                    arena_selector: None,
                },
                ember_core::plan::BufferBinding {
                    name: "cache.kv_pages".into(),
                    capacity: PLANE_CAP,
                    dtype: "uint8".into(),
                    shape: vec![MAX_PAGES, PAGE_BYTES],
                    device: Some("kv_pages".into()),
                    offset: Some(0),
                    arena_selector: None,
                },
                ember_core::plan::BufferBinding {
                    name: "page_tables".into(),
                    capacity: 256 * 512 * 4,
                    dtype: "int32".into(),
                    shape: vec![256, 512],
                    device: None,
                    offset: None,
                    arena_selector: None,
                },
            ],
            violations: Vec::new(),
            notes: Vec::new(),
        };

        // Super post-graph VRAM KV budget: ~10.65 GiB (~93,488 pages/GPU).
        let raw_vram_kv = 93_488 * PAGE_BYTES;
        let layout = super::super::layout::declared_plane_layout(&plan, raw_vram_kv);
        let kv_entry = layout
            .entries
            .iter()
            .find(|e| e.name == "kv_pages")
            .expect("kv_pages entry");
        assert!(kv_entry.maps);
        assert_eq!(kv_entry.declared, PLANE_CAP);
        assert_eq!(layout.declared.pages, 93_488);

        let cfg = HostVmmTierConfig {
            host_budget_bytes: MAX_AUTO_HOST_VMM_BYTES_PER_RANK,
            auto_budget: true,
            pin_index_planes_in_vram: true,
            min_vram_kv_fraction_bps: DEFAULT_MIN_VRAM_KV_FRACTION_BPS,
        };
        let mmu_reserve = host_vmm_mmu_pt_reserve_bytes(cfg.host_budget_bytes, GRAN);
        let vram_kv_budget = raw_vram_kv - mmu_reserve;
        let pt_reach = super::super::layout::vmm_physical_page_reach(&plan);

        let tier =
            plan_two_tier_vmm_extension(&layout.entries, vram_kv_budget, pt_reach, cfg, GRAN)
                .unwrap()
                .expect("Payload-2 interleaved kv_pages must plan two-tier Host-NUMA VMM");
        assert_eq!(tier.pinned_index_planes, 0);
        assert_eq!(tier.host_spilled_planes, 1);
        assert!(
            tier.vram_pages >= 92_000,
            "single-slab interleaved KV should retain ~99% of VRAM hot, got {}",
            tier.vram_pages
        );
        assert!(
            tier.host_vmm_pages >= 300_000,
            "32 GiB Host-NUMA budget should add ~301k pages/GPU, got {}",
            tier.host_vmm_pages
        );
        assert!(tier.total_pages >= 390_000);
        assert!(tier.vram_bytes <= vram_kv_budget);
        assert!(tier.host_vmm_bytes <= cfg.host_budget_bytes);

        // Verify Export #1 single-slab `kv_pages` splits its Host-NUMA tail into
        // contiguous `<= MAX_HOST_NUMA_SEGMENT_BYTES` chunks inside `[KV_VA ..)`
        // rather than issuing a single monolithic 15..32 GiB `cuMemCreate`.
        let vram_segs: Vec<&PlaneTierSegment> = tier
            .segments
            .iter()
            .filter(|s| s.tier == BackingTier::Vram)
            .collect();
        let host_segs: Vec<&PlaneTierSegment> = tier
            .segments
            .iter()
            .filter(|s| s.tier == BackingTier::HostNuma)
            .collect();
        assert_eq!(vram_segs.len(), 1);
        assert_eq!(vram_segs[0].va, KV_VA);
        assert!(
            host_segs.len() >= 15,
            "32 GiB single-slab Host-NUMA tail must split into <=2 GiB chunks, got {}",
            host_segs.len()
        );
        let mut cursor = vram_segs[0].va + vram_segs[0].bytes;
        let mut host_total = 0u64;
        for seg in &host_segs {
            assert_eq!(seg.plane_name, "kv_pages");
            assert_eq!(seg.va, cursor);
            assert!(seg.bytes > 0 && seg.bytes <= MAX_HOST_NUMA_SEGMENT_BYTES);
            assert!(seg.bytes.is_multiple_of(GRAN));
            cursor += seg.bytes;
            host_total += seg.bytes;
        }
        assert_eq!(host_total, tier.host_vmm_bytes);
        assert_eq!(tier.ranges, vec![("kv_pages".to_string(), KV_VA, cursor)]);
    }

    #[test]
    fn declared_plane_layout_clips_reserved_extent_to_reservation_and_next_allocation() {
        const GIB: u64 = 1 << 30;
        const PAGE_BYTES: u64 = 65_536;
        const HUGE_PAGES: u64 = (80 * GIB) / PAGE_BYTES;
        const HUGE_CAP: u64 = HUGE_PAGES * PAGE_BYTES;

        let mk_alloc = |name: &str, va: u64, size: u64| ember_core::plan::Allocation {
            name: name.into(),
            va,
            size,
            declared: 0,
            storage: String::new(),
            extents: 0,
            stored: 0,
            arena: 0,
            memory: ember_core::Memory::Device,
        };
        let mk_cache_buf = |plane: &str| ember_core::plan::BufferBinding {
            name: format!("cache.{plane}"),
            capacity: HUGE_CAP,
            dtype: "uint8".into(),
            shape: vec![HUGE_PAGES, PAGE_BYTES],
            device: Some(plane.into()),
            offset: Some(0),
            arena_selector: None,
        };

        let plan = ember_core::LoadPlan {
            reservations: vec![
                // Reservation 0 ends 20 GiB after plane_a (capacity says 80 GiB).
                ember_core::manifest::Reservation {
                    base: 0x10_0000_0000,
                    size: 20 * GIB,
                },
                // Reservation 1 is 80 GiB, but `device-guard` sits 16 GiB above plane_b.
                ember_core::manifest::Reservation {
                    base: 0x40_0000_0000,
                    size: 80 * GIB,
                },
            ],
            allocations: vec![
                mk_alloc("plane_a", 0x10_0000_0000, 0),
                mk_alloc("plane_b", 0x40_0000_0000, 0),
                mk_alloc("device-guard", 0x40_0000_0000 + 16 * GIB, 2 * GRAN),
                // Plane outside all declared reservations must fail closed to 0.
                mk_alloc("plane_outside", 0x90_0000_0000, 0),
            ],
            model_bytes: 0,
            stored_bytes: 0,
            modules: 0,
            kernels: 0,
            graphs: 0,
            concurrency: 64,
            state_pool_bytes: 0,
            scheduler_buffers: 4,
            buffers: vec![
                mk_cache_buf("plane_a"),
                mk_cache_buf("plane_b"),
                mk_cache_buf("plane_outside"),
                ember_core::plan::BufferBinding {
                    name: "page_tables".into(),
                    capacity: 64 * 512 * 4,
                    dtype: "int32".into(),
                    shape: vec![64, 512],
                    device: None,
                    offset: None,
                    arena_selector: None,
                },
            ],
            violations: Vec::new(),
            notes: Vec::new(),
        };

        let layout = super::super::layout::declared_plane_layout(&plan, 4 * GIB);
        let by_name = |name: &str| {
            layout
                .entries
                .iter()
                .find(|e| e.name == name)
                .expect("plane entry")
        };
        assert_eq!(by_name("plane_a").declared, 20 * GIB);
        assert_eq!(by_name("plane_b").declared, 16 * GIB);
        assert_eq!(by_name("plane_outside").declared, 0);
    }

    #[test]
    fn auto_host_vmm_budget_reserves_bounded_host_cache_ceilings() {
        const MIB: u64 = 1 << 20;
        let degree = 4;
        let caches = host_cache_headroom_bytes(degree);
        assert_eq!(
            caches,
            AUTO_HOST_VMM_SHARED_SA_CACHE_BYTES_PER_RANK * 4
                + crate::prompt_token_cache::HOST_CACHE_CEILING_BYTES as u64
                + crate::serve::raw_body_cache::HOST_CACHE_CEILING_BYTES as u64
        );
        assert_eq!(caches, 8 * GIB + 3 * GIB + 4 * GIB);
        assert_eq!(
            host_cache_headroom_bytes(1),
            caches - AUTO_HOST_VMM_SHARED_SA_CACHE_BYTES_PER_RANK * 3
        );

        let usable = 430 * GIB;
        let engram = 189 * GIB;
        let overflow = 47 * GIB;
        let with_caches = resolve_auto_host_vmm_budget_bytes_with_host_caches(
            Some(usable),
            engram,
            Some(overflow),
            degree,
        );
        let explicit = resolve_auto_host_vmm_budget_bytes_with(
            Some(usable - caches),
            engram,
            Some(overflow),
            degree,
        );
        let legacy =
            resolve_auto_host_vmm_budget_bytes_with(Some(usable), engram, Some(overflow), degree);
        assert_eq!(with_caches, explicit);
        assert_eq!(with_caches % AUTO_HOST_VMM_BUDGET_ALIGN_BYTES, 0);
        // (430 - 15 - 189 - 47 - 32) = 147 GiB -> * 3 / 4 / 4 = 27.5625 GiB = 27 GiB + 576 MiB.
        assert_eq!(with_caches, 27 * GIB + 576 * MIB);
        assert!(with_caches < legacy);
        assert!(
            with_caches == 0
                || (MIN_AUTO_HOST_VMM_BYTES_PER_RANK..=MAX_AUTO_HOST_VMM_BYTES_PER_RANK)
                    .contains(&with_caches)
        );
        // Bounded caches + Host-NUMA KV stay inside post-Engram/post-overflow
        // host RAM (the 32 GiB OS floor and 25% remainder also stay untouched).
        assert!(
            u128::from(with_caches) * 4 + u128::from(caches)
                <= u128::from(usable - engram - overflow)
        );
        // Feeding the fractional 2 MiB-aligned host-cache-reserved budget into
        // the actual-mapped MMU PT reserve planner keeps both VRAM + reserve
        // and Host-NUMA bytes within budget.
        let vram_budget = 93_488 * 113_920;
        let reach = 120_000u64;
        let layout = synthetic_dsv41_layout(reach, vram_budget / 113_920);
        let cfg = HostVmmTierConfig {
            host_budget_bytes: with_caches,
            auto_budget: false,
            pin_index_planes_in_vram: true,
            min_vram_kv_fraction_bps: DEFAULT_MIN_VRAM_KV_FRACTION_BPS,
        };
        let (plan, reserve) = plan_two_tier_vmm_extension_with_mmu_pt_reserve(
            &layout.entries,
            vram_budget,
            reach,
            cfg,
            GRAN,
        )
        .unwrap()
        .expect("reach-capped layout with host-cache-reserved auto budget must plan");
        assert!(plan.host_vmm_bytes <= with_caches);
        assert!(plan.vram_bytes.saturating_add(reserve) <= vram_budget);
        assert_eq!(
            reserve,
            host_vmm_mmu_pt_reserve_bytes(plan.host_vmm_bytes, GRAN)
        );
        // Fail closed when the bounded caches alone consume usable host RAM.
        assert_eq!(
            resolve_auto_host_vmm_budget_bytes_with_host_caches(
                Some(caches / 2),
                0,
                Some(0),
                degree,
            ),
            0
        );
        assert_eq!(
            resolve_auto_host_vmm_budget_bytes_with_host_caches(None, 0, Some(0), degree),
            0
        );

        // Unknown-overflow fallback: the quarter reserve is computed on the
        // original post-Engram memory (matching the auto-sizer log) and cache
        // accounting is subtracted separately. 160 GiB post-Engram retains the
        // 40 GiB quarter: (160 - 15 - 40 - 32) = 73 GiB -> * 3 / 4 / 4 =
        // 13.6875 GiB = 13 GiB + 704 MiB (< 14 GiB; shrinking the quarter to
        // 36.25 GiB would have yielded 14 GiB + 400 MiB).
        let unknown_usable = 160 * GIB;
        let original_quarter = unknown_usable / 4;
        let unknown = resolve_auto_host_vmm_budget_bytes_with_host_caches(
            Some(unknown_usable),
            0,
            None,
            degree,
        );
        assert_eq!(
            unknown,
            resolve_auto_host_vmm_budget_bytes_with(
                Some(unknown_usable - caches),
                0,
                Some(original_quarter),
                degree,
            )
        );
        assert_eq!(unknown, 13 * GIB + 704 * MIB);
        assert!((13 * GIB..14 * GIB).contains(&unknown));
    }
}
