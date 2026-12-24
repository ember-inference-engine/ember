//! Boot-time KV plane mapping, world capacity rendezvous, KV pool, snapshot
//! overflow, and warm-restart state finalization.
//!
//! On contract declared-plane boots (`contract_mode && vmm.is_none() &&
//! !plan_is_reference_layout`), every reachable serving graph is instantiated
//! and uploaded *before* [`map_boot_cache_planes`] runs — matching upstream
//! `helios` (`prepare_graphs` -> `allocate_caches`). `cuMemGetInfo()` then
//! reflects the exact driver cost of every graph executable, so when every
//! boot graph seeded cleanly (`all_boot_graphs_seeded == true`), cache sizing
//! holds [`crate::session::cache_free_margin_for_boot`] (`POST_GRAPH_FREE_MARGIN`
//! plus per-plane VMM granularity rounding) instead of stranding the pre-graph
//! 2 GiB [`crate::session::PLANE_FREE_MARGIN`]. Whenever any boot graph remains
//! lazy, or on legacy/reference/VMM boots, sizing fails closed to the full
//! 2 GiB margin.

use std::path::Path;

use anyhow::{Context, Result};
use ember_core::page_pool::{PageAllocPolicy, PagePool};
use ember_core::KvHygiene;

use super::cache::prefix_model_digest;
use super::kv_boot::{
    backed_snapshot_hi, boot_cache, boot_seed_host_overflow_rows, kv_pool_boot,
    reference_snapshot_pool_covers, session_auto_pool_capacity, session_cache_auto_pool_note,
    world_clamped_backing, BootCache, AUTO_VIRTUAL_SNAPSHOT_RING_ROWS,
};
use super::snapshot_overflow::{
    boot_host_overflow_rows, host_overflow_rows, host_slab_plan, overflow_rows,
    snapshot_overflow_rows, DeferredHostRows, SnapshotOverflow, DEFAULT_HOST_OVERFLOW_ROWS,
    HOST_SLAB_TARGET_BYTES, TRANSFER_ROWS,
};
use super::{
    AdapterIdentity, ContentDigest, ContentOrigin, ContextGeometry, ContinuationMode,
    EngramIdentity, PrefixBoot, RenderIdentity, Serving, WarmRestartState,
};
use crate::session::{BackedPages, Declared, StateRows};
use crate::Session;

#[path = "vmm_tier_live.rs"]
pub(in crate::serve) mod vmm_tier_live;

/// Result of [`map_boot_cache_planes`]: mapped declared/region planes, backed
/// page count, and world-clamped page ceiling (if TP).
pub(super) struct BootMappedCache {
    pub(super) declared: Option<Declared>,
    pub(super) backed: Option<BackedPages>,
    pub(super) kv_planes: Vec<crate::session::KvPlane>,
    pub(super) world_pages: Option<u64>,
}

/// Result of [`finalize_boot_cache_state`]: all `Serving` cache/pool/overflow
/// fields derived from [`BootMappedCache`].
pub(super) struct BootCacheFinalized {
    pub(super) prefix_boot: Option<PrefixBoot>,
    pub(super) slot_lo: i64,
    pub(super) slot_hi: i64,
    pub(super) snapshot_row_lo: i64,
    pub(super) snapshot_pages: Vec<std::ops::Range<u32>>,
    pub(super) reserved_snapshots: std::collections::BTreeSet<i64>,
    pub(super) kv_pool: Option<PagePool>,
    pub(super) exact_resume: bool,
    pub(super) exact_continue: bool,
    pub(super) reply_continue: bool,
    pub(super) overflow: Option<SnapshotOverflow>,
    pub(super) deferred_host_rows: Option<DeferredHostRows>,
    pub(super) warm_restart: Option<WarmRestartState>,
}

/// Pre-computed package content identity for prefix caching, journal, and
/// planner ledger (independent of mapped KV capacity).
pub(super) struct PrefixContentIdentity {
    pub(super) content_id: Option<ContentDigest>,
    pub(super) content_origin: Option<ContentOrigin>,
    pub(super) weights: Option<ContentDigest>,
}

/// Upper bound for automatic per-rank host overflow rows at ultra-wide
/// concurrency (`512/rank`, C2048 fleet: ~4,925 live prefix entries/rank plus
/// reply rows; still bounded by `available / 4 / degree` in
/// [`host_overflow_rows`]).
pub(crate) const MAX_AUTO_HOST_OVERFLOW_ROWS: u64 = 8192;

/// Target automatic per-rank pinned host overflow rows scaled to `max_batch`.
///
/// Preserves [`DEFAULT_HOST_OVERFLOW_ROWS`] (`2,560`) through `max_batch <= 160`
/// (`<= C512` fleet at `128/rank`; `160 * 16 = 2,560`), scaling as `max_batch * 16`
/// clamped to `[2,560, 8,192]` (`4,096` at `256/rank` C1024 and `8,192` at `512/rank`
/// C2048) so wide fleets do not exhaust host snapshot rows while KV pages remain free.
#[must_use]
pub(crate) fn default_host_overflow_rows_for_batch(max_batch: usize) -> u64 {
    if max_batch <= 128 {
        DEFAULT_HOST_OVERFLOW_ROWS
    } else {
        (max_batch as u64)
            .saturating_mul(16)
            .clamp(DEFAULT_HOST_OVERFLOW_ROWS, MAX_AUTO_HOST_OVERFLOW_ROWS)
    }
}

/// [`host_overflow_rows`] for this boot with explicit per-rank target `declared`,
/// decided once per process so concurrently booting rank threads observe the
/// same available-memory reading and size symmetrically.
pub(super) fn boot_host_overflow_rows_for(declared: u64, row_bytes: u64, degree: usize) -> u64 {
    if declared == DEFAULT_HOST_OVERFLOW_ROWS {
        return boot_host_overflow_rows(row_bytes, degree);
    }
    static ROWS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *ROWS.get_or_init(|| {
        host_overflow_rows(
            declared,
            row_bytes,
            super::host_tier::usable_host_bytes(),
            degree,
        )
    })
}

/// Whether this boot can safely instantiate all serving graphs before mapping
/// its runtime-sized declared KV planes.
pub(super) fn pre_cache_graph_seed_eligible(
    contract_mode: bool,
    has_vmm: bool,
    reference_layout: bool,
) -> bool {
    contract_mode && !has_vmm && !reference_layout
}

/// Multi-rank log tag `(rank_one_based, degree)` for `Cache.` lines, or `None`
/// on single-rank boots (including a one-device `--gpus 0` world) so
/// single-rank logs stay unchanged.
pub(super) fn boot_rank_tag(rank: Option<usize>) -> Option<(usize, usize)> {
    boot_rank_tag_for(
        rank,
        crate::rank_group::installed().map(|world| world.degree()),
    )
}

fn boot_rank_tag_for(rank: Option<usize>, degree: Option<usize>) -> Option<(usize, usize)> {
    degree
        .filter(|&d| d > 1)
        .map(|d| (rank.unwrap_or(0) + 1, d))
}

/// Total bytes one logical KV page occupies across every mapped KV plane.
///
/// `BackedPages::page_bytes` carries only the last mapped plane's width on
/// declared-plane boots (e.g. `8,704 B` for DeepSeek-V4.1-Flash's
/// `layer20.index_page` vs `113,920 B` across all 8 planes, or `8,192 B` for
/// a 4-tensor `nvfp4_4o6k` scale plane vs `1,179,648 B` across 32 planes).
/// World-capacity telemetry, `PrefixBoot::page_bytes` (Prometheus
/// `ember_prefix_cache_bytes{,_capacity}`), and the auto-paged KV MiB line
/// sum every mapped plane, falling back to `backed.page_bytes` only when no
/// per-plane list was recorded.
pub(super) fn mapped_page_bytes(
    kv_planes: &[crate::session::KvPlane],
    backed: Option<BackedPages>,
) -> u64 {
    let sum = kv_planes
        .iter()
        .fold(0u64, |acc, plane| acc.saturating_add(plane.page_bytes));
    if sum > 0 {
        sum
    } else {
        backed.map_or(0, |b| b.page_bytes)
    }
}

/// Derive the signed/derived package content identity once (when prefix caching
/// is enabled) so journal, planner ledger, and `PrefixBoot` share it without
/// repeating `content::derive`.
pub(super) fn derive_prefix_content_identity(
    s: &mut Session,
    meta: &ember_core::Metadata<'_>,
    package: &Path,
    serving_model_id: &str,
    prefix_cache: bool,
) -> Result<Option<PrefixContentIdentity>> {
    if !prefix_cache {
        return Ok(None);
    }
    let content = meta.content()?;
    let (content_id, content_origin) = match content.as_ref() {
        Some(declared) => (
            Some(ContentDigest::new(declared.digest)),
            Some(ContentOrigin::Declared),
        ),
        None => {
            let started = std::time::Instant::now();
            let derived =
                ember_core::content::derive(&mut s.pkg, meta, &s.pk).with_context(|| {
                    format!(
                        "deriving the package content identity of {} for prefix reuse",
                        package.display()
                    )
                })?;
            let elapsed_ms = started.elapsed().as_millis() as u64;
            (
                Some(ContentDigest::new(derived.identity.digest)),
                Some(ContentOrigin::DerivedV2 {
                    bytes_hashed: derived.bytes_hashed,
                    elapsed_ms,
                }),
            )
        }
    };
    let weights = Some(prefix_model_digest(
        content.as_ref(),
        serving_model_id,
        &s.plan,
    ));
    Ok(Some(PrefixContentIdentity {
        content_id,
        content_origin,
        weights,
    }))
}

/// Map declared or region KV planes, finish boot-time KV zeroing, and run the
/// world capacity / dual-mode peer-memory rendezvous.
#[allow(clippy::too_many_arguments)]
pub(super) fn map_boot_cache_planes(
    s: &mut Session,
    vmm: Option<&ember_core::VmmPlan>,
    cache_gib: u64,
    cache_state_rows: Option<StateRows>,
    hygiene: KvHygiene,
    rank: Option<usize>,
    mtp_execution_block: Option<u64>,
    free_margin: u64,
    ep_shadow_mode: crate::dual_mode::shadow_eplb::EpShadowMode,
    host_vmm_ctx: crate::session::vmm_tier::HostVmmBootContext,
) -> Result<BootMappedCache> {
    let rank_tag = boot_rank_tag(rank);
    let rank_prefix = crate::session::format_rank_prefix(rank_tag);
    let (declared, mut hygiene_boot) = crate::session::map_cache_and_patch_with_margin(
        s,
        vmm,
        None,
        false,
        cache_gib << 30,
        cache_state_rows,
        hygiene,
        free_margin,
        rank_tag,
        host_vmm_ctx,
    )?;
    let mut backed = declared.as_ref().and_then(Declared::backed);
    let mut kv_planes: Vec<crate::session::KvPlane> = declared
        .as_ref()
        .map(|d| d.kv_planes.clone())
        .unwrap_or_default();
    let region_owner = crate::session::explicit_region_mapper_runs(declared.as_ref());
    crate::session::apply_state_writes(s)?;
    if cache_gib > 0 {
        if let Some(declared) = declared.as_ref() {
            serve_out!(
                "[    OK    ] Cache.  {rank_prefix}--cache-gib {cache_gib} GiB applied to the \
                 package's own {} planes: {} pages of {} B per plane (memory_capacity)",
                declared.mapped,
                declared.pages,
                declared.page_bytes
            );
        } else if region_owner {
            if let Some(region) = crate::session::map_cache_region(
                &s.cuda,
                &s.plan,
                cache_gib << 30,
                hygiene,
                &mut hygiene_boot,
            )? {
                backed = Some(BackedPages {
                    pages: region.pages,
                    page_bytes: region.page_bytes,
                });
                kv_planes = region.planes.clone();
                crate::session::write_buffer_i64s(
                    s,
                    "memory_capacity",
                    &[region.states as i64, region.pages as i64],
                )?;
                if let Ok(back) = crate::session::read_i64s(s, "memory_capacity", 2) {
                    serve_out!(
                        "[    OK    ] Cache.  {rank_prefix}memory_capacity reads back {back:?}"
                    );
                }
                serve_out!(
                    "[    OK    ] Cache.  {rank_prefix}memory_capacity = [{} state rows, {} pages], \
                     page 0 at {:#x}",
                    region.states,
                    region.pages,
                    region.base
                );
                let concurrency = s.plan.concurrency.max(1) as usize;
                let slots: Vec<i32> = (0..concurrency as i32).collect();
                if crate::session::write_buffer_i32s(s, "row_slot_ids", &slots).is_err() {
                    serve_err!("[  warn  ] Schedule. no row_slot_ids in this package");
                }
                let generations: Vec<i64> = vec![1; concurrency];
                if crate::session::write_buffer_i64s(s, "row_generations", &generations).is_err() {
                    serve_err!("[  warn  ] Schedule. no row_generations in this package");
                }
            }
        }
    }
    if hygiene.zeroes_at_boot() {
        if kv_planes.is_empty() {
            serve_err!(
                "[  warn  ] Hygiene.  --kv-hygiene {hygiene} has no mapped KV plane geometry \
                 for this boot; first-use and reuse clears are inactive (the boot-time pass \
                 still ran). A reference-layout serve needs a declared or region-mapped \
                 plane to clear a page id"
            );
        }
        hygiene_boot.finish(&s.cuda, hygiene, 0)?;
    }
    if let Some(b) = backed {
        serve_out!(
            "[    OK    ] Cache.  {rank_prefix}request window bounded by {} pages of {} B per plane",
            b.pages,
            b.page_bytes
        );
    }
    let mut world_pages: Option<u64> = None;
    if let Some(world) = crate::rank_group::installed() {
        let total_page_bytes = mapped_page_bytes(&kv_planes, backed);
        let kv_bytes = backed
            .map(|b| b.pages.saturating_mul(total_page_bytes))
            .or_else(|| {
                declared
                    .as_ref()
                    .map(|d| d.pages.saturating_mul(d.total_page_bytes()))
            })
            .unwrap_or(0);
        let local_pages = backed.map_or(0, |b| b.pages);
        let backed_state_rows: Option<usize> = declared
            .as_ref()
            .filter(|d| d.snapshot_row_lo > 0)
            .and_then(|d| {
                usize::try_from(
                    d.snapshot_row_lo
                        .saturating_add(d.snapshot_pages.len() as i64),
                )
                .ok()
            })
            .filter(|rows| *rows > 0);
        let state_bytes = declared
            .as_ref()
            .and_then(|d| {
                d.ranges
                    .iter()
                    .find(|(name, _, _)| name == "continuations")
                    .map(|(_, start, end)| end.saturating_sub(*start))
            })
            .unwrap_or_else(|| crate::session::state_pool_bytes(&s.plan));
        let capacity = world
            .report_capacity(rank.unwrap_or(0), kv_bytes, local_pages, state_bytes)
            .map_err(|error| anyhow::anyhow!("{error}"))?;
        if world.parallelism().is_dp_ep() {
            if let Some((total_pages, min_pages, max_pages)) = world.dp_ep_capacity_summary() {
                serve_out!(
                    "[    OK    ] World capacity.  DP-EP independent KV pools · \
                     fleet {} page(s) total (per-rank {}..={} page(s)) · \
                     this rank mapped {} page(s) ({:.2} GiB KV) · \
                     state {:.2} GiB (rank {} limiting)",
                    total_pages,
                    min_pages,
                    max_pages,
                    local_pages,
                    kv_bytes as f64 / (1u64 << 30) as f64,
                    capacity.state_bytes as f64 / (1u64 << 30) as f64,
                    capacity.state_limiting_rank,
                );
            }
            if let Some(dm) = world.dual_mode() {
                let state_va = crate::session::buffer_va(s, "state_pool")
                    .or_else(|| {
                        s.plan
                            .allocations
                            .iter()
                            .find(|a| a.name == "continuations" && a.va != 0)
                            .map(|a| a.va)
                    })
                    .ok_or_else(|| {
                        crate::serve::config_refusal(anyhow::anyhow!(
                            "dual-mode peer memory requires a mapped state_pool / continuations VA"
                        ))
                    })?;
                let histogram_va = crate::session::buffer_va(s, "admission_histogram");
                let state_block_rows =
                    mtp_execution_block.map_or(1, |rows| usize::try_from(rows).unwrap_or(1).max(1));
                let mut peer_mem = crate::dual_mode::transfer::peer_rank_memory_from_plan(
                    rank.unwrap_or(0),
                    s.cuda.context_handle(),
                    &kv_planes,
                    &s.plan,
                    state_va,
                    state_block_rows,
                    histogram_va,
                )
                .map_err(crate::serve::config_refusal)?;
                if let Some(backed_rows) = backed_state_rows {
                    peer_mem.state_pool.rows = peer_mem.state_pool.rows.min(backed_rows);
                }
                if let Some(vram_pages) = declared
                    .as_ref()
                    .filter(|d| d.host_vmm_pages > 0 && d.vram_pages > 0)
                    .map(|d| d.vram_pages)
                {
                    clamp_peer_rank_memory_to_vram_tier(&mut peer_mem, vram_pages);
                }
                if let Some(table) = dm
                    .register_peer_memory(peer_mem)
                    .map_err(crate::serve::config_refusal)?
                {
                    serve_out!(
                        "[    OK    ] Peer memory.  {} ranks · {} MLA KV planes ({} B/page) · \
                         state block {}x{} B",
                        table.world_size(),
                        table.plane_count(),
                        table.total_page_bytes(),
                        table.state_block_rows(),
                        table.state_row_bytes(),
                    );
                    let shadow_snap = dm.shadow_eplb_snapshot();
                    let par = world.parallelism();
                    serve_out!(
                        "{}",
                        format_dp_ep_boot_features(&DpEpBootFeatureInputs {
                            parallelism: &par,
                            wide_rebalance_enabled: world.wide_rebalance().is_enabled(),
                            shadow_eplb: shadow_snap.as_ref(),
                            pkg_has_split_spec: dir_has_split_spec_graphs(&s.dir),
                            hygiene,
                            has_kv_planes: !kv_planes.is_empty(),
                            p2p_peer_mem: true,
                        })
                    );
                }
            } else if rank.unwrap_or(0) == 0 {
                let par = world.parallelism();
                let wide_shadow_snap = par.ep_shadow.map(|ep_shadow| {
                    crate::dual_mode::shadow_eplb::ShadowEplbHealthSnapshot {
                        mode: ep_shadow_mode,
                        selection: Some(ep_shadow.selection),
                        adaptive_ready: false,
                        num_layers: 0,
                        world_size: par.dp_world_size,
                        local_experts: 0,
                        shadow_slots_per_rank: ep_shadow.experts_per_rank,
                        planes_per_layer: 0,
                        bytes_per_expert_layer: 0,
                        shadow_vram_bytes_per_rank: 0,
                        populated_slots: 0,
                        total_slots: 0,
                        refresh_epoch: 0,
                        total_swaps_applied: 0,
                        total_swap_p2p_bytes: 0,
                        static_only_reason: Some("wide-only DP-EP boot".into()),
                        routing: Default::default(),
                        elastic_active_k_layer_alloc: Vec::new(),
                    }
                });
                serve_out!(
                    "{}",
                    format_dp_ep_boot_features(&DpEpBootFeatureInputs {
                        parallelism: &par,
                        wide_rebalance_enabled: world.wide_rebalance().is_enabled(),
                        shadow_eplb: wide_shadow_snap.as_ref(),
                        pkg_has_split_spec: dir_has_split_spec_graphs(&s.dir),
                        hygiene,
                        has_kv_planes: !kv_planes.is_empty(),
                        p2p_peer_mem: false,
                    })
                );
            }
            if let Some(probe) = crate::serve::dual_mode_probe::active_probe() {
                let state_va = crate::session::buffer_va(s, "state_pool")
                    .or_else(|| {
                        s.plan
                            .allocations
                            .iter()
                            .find(|a| a.name == "continuations" && a.va != 0)
                            .map(|a| a.va)
                    })
                    .ok_or_else(|| {
                        crate::serve::config_refusal(anyhow::anyhow!(
                            "dual-mode probe requires a mapped state_pool / continuations VA"
                        ))
                    })?;
                let histogram_va = crate::session::buffer_va(s, "admission_histogram");
                let state_block_rows =
                    mtp_execution_block.map_or(1, |rows| usize::try_from(rows).unwrap_or(1).max(1));
                let mut peer_mem = crate::dual_mode::transfer::peer_rank_memory_from_plan(
                    rank.unwrap_or(0),
                    s.cuda.context_handle(),
                    &kv_planes,
                    &s.plan,
                    state_va,
                    state_block_rows,
                    histogram_va,
                )
                .map_err(crate::serve::config_refusal)?;
                if let Some(backed_rows) = backed_state_rows {
                    peer_mem.state_pool.rows = peer_mem.state_pool.rows.min(backed_rows);
                }
                if let Some(vram_pages) = declared
                    .as_ref()
                    .filter(|d| d.host_vmm_pages > 0 && d.vram_pages > 0)
                    .map(|d| d.vram_pages)
                {
                    clamp_peer_rank_memory_to_vram_tier(&mut peer_mem, vram_pages);
                }
                probe
                    .register_peer_memory(peer_mem)
                    .map_err(crate::serve::config_refusal)?;
            }
        } else {
            world_pages = Some(capacity.kv_pages);
            serve_out!(
                "[    OK    ] World capacity.  KV {:.2} GiB / {} page(s) (rank {} limiting) · \
                 state {:.2} GiB (rank {} limiting) · this rank mapped {:.2} GiB KV",
                capacity.kv_bytes as f64 / (1u64 << 30) as f64,
                capacity.kv_pages,
                capacity.kv_limiting_rank,
                capacity.state_bytes as f64 / (1u64 << 30) as f64,
                capacity.state_limiting_rank,
                kv_bytes as f64 / (1u64 << 30) as f64,
            );
            let local_pages = backed.map_or(0, |local| local.pages);
            backed = world_clamped_backing(backed, world_pages);
            if let Some(after) = backed {
                if after.pages < local_pages {
                    serve_out!(
                        "[    OK    ] World capacity.  placement and the KV pool clamped from \
                         {} to {} pages (the world minimum)",
                        local_pages,
                        after.pages
                    );
                }
            }
        }
    }
    Ok(BootMappedCache {
        declared,
        backed,
        kv_planes,
        world_pages,
    })
}

/// Minimum usable resident snapshot rows per rank required by the boot
/// self-test (`step_long_and_join` holds `long` and `join` concurrently).
pub(crate) const SELF_TEST_MIN_RESIDENT_SNAPSHOT_ROWS: i64 = 2;

/// Refuse a prefix-cached shared snapshot ring when the boot self-test is
/// enabled and carving any overflow `TRANSFER_ROWS` leaves fewer than
/// [`SELF_TEST_MIN_RESIDENT_SNAPSHOT_ROWS`] (`2`) usable resident snapshot rows
/// per rank.
///
/// Without this check, `--snapshot-rows 2` on an MTP overflow-enabled boot
/// passes `snapshot_ring_for_boot` (`2 >= 2`), carves `TRANSFER_ROWS = 1`
/// leaving `1` usable resident row, boots all ranks, and then aborts during
/// self-test `join` with `503 snapshot_capacity`.
pub(super) fn validate_self_test_snapshot_rows(
    self_test_enabled: bool,
    prefix_cache: bool,
    shared_ring: bool,
    raw_snapshot_rows: i64,
    transfer_rows: i64,
    explicit_snapshot_rows_cap: u64,
) -> std::result::Result<(), String> {
    if !self_test_enabled || !prefix_cache || !shared_ring {
        return Ok(());
    }
    let usable = raw_snapshot_rows.saturating_sub(transfer_rows);
    if usable >= SELF_TEST_MIN_RESIDENT_SNAPSHOT_ROWS {
        return Ok(());
    }
    let min_total = SELF_TEST_MIN_RESIDENT_SNAPSHOT_ROWS.saturating_add(transfer_rows);
    let carve_detail = if transfer_rows > 0 {
        format!(
            "after carving {transfer_rows} overflow transfer row(s) from the \
             {raw_snapshot_rows}-row ring"
        )
    } else {
        format!("in the {raw_snapshot_rows}-row ring")
    };
    if explicit_snapshot_rows_cap > 0 {
        Err(format!(
            "--snapshot-rows {explicit_snapshot_rows_cap} leaves only {usable} usable resident \
             snapshot row(s) {carve_detail}; the boot self-test runs `long` and `join` \
             concurrently and requires at least {SELF_TEST_MIN_RESIDENT_SNAPSHOT_ROWS} usable \
             resident snapshot rows (pass --snapshot-rows {min_total} or higher, or \
             --self-test off)"
        ))
    } else {
        Err(format!(
            "the backed {raw_snapshot_rows}-row snapshot ring leaves only {usable} usable \
             resident snapshot row(s) {carve_detail}; the boot self-test runs `long` and `join` \
             concurrently and requires at least {SELF_TEST_MIN_RESIDENT_SNAPSHOT_ROWS} usable \
             resident snapshot rows (pass --self-test off or free VRAM for at least {min_total} \
             snapshot rows)"
        ))
    }
}

/// Total planned `SnapshotOverflow` pinned host-RAM bytes across the world for
/// [`crate::session::vmm_tier::HostVmmBootContext::planned_overflow_host_bytes`].
#[must_use]
pub(super) fn vmm_overflow_bytes(
    overflow_expected: bool,
    overflow_host_rows: u64,
    overflow_row_bytes: Option<u64>,
) -> Option<u64> {
    if !overflow_expected || overflow_host_rows == 0 {
        return Some(0);
    }
    let stride = overflow_row_bytes.filter(|&s| s > 0)?;
    let degree = crate::rank_group::installed().map_or(1, |world| world.degree()) as u64;
    Some(
        overflow_host_rows
            .saturating_mul(stride)
            .saturating_mul(degree),
    )
}

/// Host overflow memory pre-pinned before shrinking the physical GPU snapshot
/// ring (`serve/run.rs`), ensuring any runtime `cuMemHostRegister` / `RLIMIT_MEMLOCK`
/// failure fails closed to the legacy physical GPU ring and full `256`-row
/// device overflow reserve *before* KV planes are mapped.
pub(super) enum PrepinnedHostOverflow {
    /// Full synchronous pinned host buffer (`!defer_host_pin`).
    Full {
        rows: u64,
        pinned: ember_cuda::Pinned,
        _guard: crate::session::vmm_tier::PrepinnedHostOverflowGuard,
    },
    /// Uniform-stride boot-seed host slabs (`defer_host_pin`, e.g.
    /// `EMBER_ENGRAM_PLACEMENT=cards`); remaining slabs defer until Engram warm
    /// finishes.
    BootSeed {
        total_host_rows: u64,
        seeded_rows: u64,
        rows_per_slab: u64,
        slabs: Vec<(u64, ember_cuda::Pinned)>,
        _guard: crate::session::vmm_tier::PrepinnedHostOverflowGuard,
    },
}

/// Allocate and register the uniform-stride boot-seed host overflow slabs for
/// a wide `defer_host_pin` boot. Returns `Ok(None)` when `boot_seed_host_overflow_rows`
/// is `0` (low-batch or zero host rows), or `Err` if any slab allocation or
/// CUDA registration fails (dropping any earlier slabs cleanly).
fn pin_boot_seed_host_slabs(
    host_rows: u64,
    batch_cap: usize,
    stride: u64,
) -> Result<Option<(u64, u64, Vec<(u64, ember_cuda::Pinned)>)>> {
    let seed_rows =
        boot_seed_host_overflow_rows(host_rows, batch_cap, stride, HOST_SLAB_TARGET_BYTES);
    if seed_rows == 0 {
        return Ok(None);
    }
    let (rows_per_slab, slab_counts) = host_slab_plan(
        i64::try_from(seed_rows).unwrap_or(i64::MAX),
        stride,
        HOST_SLAB_TARGET_BYTES,
    );
    let mut seed_slabs = Vec::with_capacity(slab_counts.len());
    for slab_rows in slab_counts {
        let slab_bytes = slab_rows
            .checked_mul(stride)
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| {
                anyhow::anyhow!("boot-seed host slab {slab_rows} x {stride} B overflows usize")
            })?;
        let pinned = ember_cuda::PreparedHostSlab::allocate_thp(slab_bytes)
            .and_then(ember_cuda::PreparedHostSlab::register_mapped)?;
        seed_slabs.push((slab_rows, pinned));
    }
    Ok(Some((seed_rows, rows_per_slab, seed_slabs)))
}

/// Pre-pin the host overflow slice required to back the shrunk
/// [`AUTO_VIRTUAL_SNAPSHOT_RING_ROWS`] physical GPU snapshot ring *before*
/// `serve/run.rs` commits to the shrunk ring or the reduced device-overflow
/// VRAM reserve.
pub(super) fn prepin_virtual_ring_host_overflow(
    host_rows: u64,
    batch_cap: usize,
    stride: u64,
    defer_host_pin: bool,
) -> Result<PrepinnedHostOverflow> {
    if defer_host_pin {
        let Some((seeded_rows, rows_per_slab, slabs)) =
            pin_boot_seed_host_slabs(host_rows, batch_cap, stride)?
        else {
            anyhow::bail!("boot-seed host overflow slice resolved to 0 rows");
        };
        let pinned_bytes = seeded_rows.saturating_mul(stride);
        Ok(PrepinnedHostOverflow::BootSeed {
            total_host_rows: host_rows,
            seeded_rows,
            rows_per_slab,
            slabs,
            _guard: crate::session::vmm_tier::PrepinnedHostOverflowGuard::register(pinned_bytes),
        })
    } else {
        let bytes = host_rows
            .checked_mul(stride)
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| {
                anyhow::anyhow!("host overflow {host_rows} x {stride} B overflows usize")
            })?;
        let pinned = ember_cuda::Pinned::new_mapped(bytes)?;
        Ok(PrepinnedHostOverflow::Full {
            rows: host_rows,
            pinned,
            _guard: crate::session::vmm_tier::PrepinnedHostOverflowGuard::register(bytes as u64),
        })
    }
}

/// Effective host-row count passed to [`resolve_overflow_device_rows`] on a
/// `defer_host_pin` boot after attempting the synchronous boot-seed pin.
///
/// - On low-batch boots (`seed_rows == 0`, physical ring already exceeds
///   `batch_cap`), keeps `host_rows` so the legacy `2`-row host-backed device
///   target applies while full host pinning defers behind Engram warm.
/// - On wide boots (`seed_rows > 0`), uses `seeded_rows` (`> 0` when boot-seed
///   pinning succeeded, or `0` on pin failure so `resolve_overflow_device_rows`
///   fails closed to the full `256`-row device overflow tier instead of
///   shrinking `device_rows` to `2`).
#[must_use]
fn effective_deferred_host_rows_for_device_sizing(
    host_rows: u64,
    seed_rows: u64,
    seeded_rows: u64,
) -> u64 {
    if seed_rows > 0 {
        seeded_rows
    } else {
        host_rows
    }
}

/// Whether the boot carves one package-ring row as the overflow reply-store
/// transfer scratch.
///
/// The automatic virtual ring target is
/// [`AUTO_VIRTUAL_SNAPSHOT_RING_ROWS`] = `32` hot rows + [`TRANSFER_ROWS`]
/// (`33` total). A package that backs only the `32` hot rows (for example
/// Export 2's signed `state_pool` snapshot count of `32`, clamped by the
/// mapper to the physically backed rows) must not lose one of those `32`
/// rows to a permanent carve: that leaves only `31` resident destinations and
/// forces the 32nd warm CP snapshot seal to fall back to zero-live. Keep the
/// legacy carve for every other ring size (including `33+`, where the carve
/// still leaves the full `32` hot rows).
pub(super) fn carve_overflow_transfer_row(
    snapshot_rows: i64,
    snapshot_overflow: u64,
    reply_rows: bool,
) -> bool {
    if snapshot_overflow == 0
        || !reply_rows
        || snapshot_rows <= TRANSFER_ROWS
        || snapshot_rows == AUTO_VIRTUAL_SNAPSHOT_RING_ROWS as i64 - TRANSFER_ROWS
    {
        return false;
    }
    true
}

/// Inputs for [`finalize_boot_cache_state`].
pub(super) struct FinalizeBootCacheArgs<'a> {
    pub(super) vmm: Option<&'a ember_core::VmmPlan>,
    pub(super) contracts: &'a crate::contract_stage::PackageContracts,
    pub(super) mapped: &'a BootMappedCache,
    pub(super) prefix_identity: Option<&'a PrefixContentIdentity>,
    pub(super) contract_mode: bool,
    pub(super) prefix_cache: bool,
    pub(super) session_cache_enabled: bool,
    pub(super) deterministic: bool,
    pub(super) mtp_serving: bool,
    pub(super) self_test_enabled: bool,
    pub(super) continuation_mode: ContinuationMode,
    pub(super) engram_mode: crate::engram_delivery::EngramMode,
    pub(super) namespace: &'a str,
    pub(super) tokenizer_digest: [u8; 32],
    pub(super) batch_cap: usize,
    pub(super) snapshots: u64,
    pub(super) snapshot_rows_cap: u64,
    pub(super) mtp_execution_block: Option<u64>,
    pub(super) page_tokens: usize,
    pub(super) serving_page_tokens: u64,
    pub(super) declares_page_tables: bool,
    pub(super) page_table_reach: u64,
    pub(super) max_tokens: u64,
    pub(super) addressable_tokens: u64,
    pub(super) prefill_chunk: usize,
    pub(super) kv_pool_pages: usize,
    pub(super) auto_pool_possible: bool,
    pub(super) auto_pool_blocker: Option<&'static str>,
    pub(super) hygiene: KvHygiene,
    pub(super) overflow_row_bytes: Option<u64>,
    pub(super) overflow_free_margin: u64,
    pub(super) prepinned_host_overflow: Option<PrepinnedHostOverflow>,
    pub(super) host_pin_failed_early: bool,
    pub(super) warm_restart: Option<crate::warm_restart::Config>,
    pub(super) rank: Option<usize>,
}

/// Build `PrefixBoot`, snapshot ring bounds, `PagePool`, `SnapshotOverflow`,
/// and `WarmRestartState` from [`BootMappedCache`].
pub(super) fn finalize_boot_cache_state(
    s: &mut Session,
    args: FinalizeBootCacheArgs<'_>,
) -> Result<BootCacheFinalized> {
    let declared = &args.mapped.declared;
    let backed = args.mapped.backed;
    let kv_planes = &args.mapped.kv_planes;
    let world_pages = args.mapped.world_pages;
    let rank_tag = boot_rank_tag(args.rank);
    let rank_prefix = crate::session::format_rank_prefix(rank_tag);
    let rank_suffix = crate::session::format_rank_suffix(rank_tag);

    let prefix_boot = if args.prefix_cache {
        args.prefix_identity.map(|identity| PrefixBoot {
            content_id: identity.content_id,
            content_origin: identity.content_origin,
            weights: identity.weights,
            tokenizer: Some(ContentDigest::new(args.tokenizer_digest)),
            namespace: crate::serve::cache::cache_namespace(args.namespace, args.continuation_mode),
            mode: args.continuation_mode,
            context: ContextGeometry {
                context_tokens: args.addressable_tokens.min(u32::MAX as u64) as u32,
                page_tokens: args.page_tokens as u32,
            },
            adapter: AdapterIdentity::Base,
            engram: match args.engram_mode {
                crate::engram_delivery::EngramMode::Full => EngramIdentity::Full,
                crate::engram_delivery::EngramMode::Skip => EngramIdentity::Off,
            },
            capacity_pages: backed.map(|pages| pages.pages),
            page_bytes: mapped_page_bytes(kv_planes, backed),
        })
    } else {
        None
    };
    if let Some(boot) = prefix_boot.as_ref() {
        serve_out!(
            "[    OK    ] Prefix. identity {} · {} capacity page(s) of {} B · adapter {} · \
             state mode {}",
            boot.identity_description(),
            boot.capacity_pages
                .map_or("unbounded".to_string(), |pages| pages.to_string()),
            boot.page_bytes,
            if matches!(boot.adapter, AdapterIdentity::Base) {
                "base"
            } else {
                "unsupported"
            },
            args.continuation_mode.code()
        );
    }

    let shared = declared
        .as_ref()
        .is_some_and(|d| d.snapshot_row_lo > 0 && !d.snapshot_pages.is_empty());
    if args.contract_mode && !shared {
        let (va, rows, bytes) = crate::session::scratch_state_requirement(
            &s.plan,
            args.batch_cap,
            args.mtp_execution_block,
        )?;
        let end = va
            .checked_add(bytes)
            .ok_or_else(|| anyhow::anyhow!("scratch state range address overflows"))?;
        let mapped = declared.as_ref().is_some_and(|d| {
            d.ranges
                .iter()
                .any(|(name, start, stop)| name == "continuations" && *start <= va && *stop >= end)
        }) || args.vmm.is_some_and(|v| v.covers(va, bytes))
            || reference_snapshot_pool_covers(
                crate::session::plan_is_reference_layout(&s.plan),
                args.vmm.is_some(),
                true,
                va,
                bytes,
                ember_core::cache::SNAPSHOT_BYTES,
            );
        if !mapped {
            return Err(crate::serve::config_refusal_message(format!(
                "dedicated snapshot fallback does not map null/live/scratch state through row {}",
                rows - 1
            )));
        }
        let capacity = crate::session::read_i64s(s, "memory_capacity", 2)?;
        if capacity.first().copied().unwrap_or(0) < rows as i64 {
            crate::session::write_buffer_i64s(
                s,
                "memory_capacity",
                &[rows as i64, capacity.get(1).copied().unwrap_or(0)],
            )?;
        }
        let effective = crate::session::read_i64s(s, "memory_capacity", 2)?;
        if effective.first().copied().unwrap_or(0) < rows as i64 {
            return Err(crate::serve::config_refusal_message(format!(
                "memory_capacity covers {} state rows, but scratch snapshots require {rows}",
                effective.first().copied().unwrap_or(0)
            )));
        }
    }
    let boot = if shared {
        boot_cache(
            args.prefix_cache,
            args.page_tokens,
            args.serving_page_tokens,
            args.snapshots,
            args.batch_cap,
            args.mtp_execution_block,
        )
        .map_err(crate::serve::config_refusal)?
    } else {
        let per_request = args.mtp_execution_block.unwrap_or(2);
        let slot_lo = (args.batch_cap as i64)
            .saturating_mul(i64::try_from(per_request).unwrap_or(i64::MAX))
            .saturating_add(1);
        BootCache {
            slot_lo,
            slot_hi: slot_lo - 1,
        }
    };
    let (slot_lo, declared_hi) = (boot.slot_lo, boot.slot_hi);
    let backed_ring = declared
        .as_ref()
        .filter(|declared| declared.snapshot_row_lo > 0)
        .map(|declared| declared.snapshot_pages.len() as i64);
    let slot_hi = backed_snapshot_hi(slot_lo, declared_hi, backed_ring);
    let snapshot_rows = slot_hi.saturating_sub(slot_lo).saturating_add(1);

    let auto_pool_capacity = if args.auto_pool_possible {
        session_auto_pool_capacity(backed, world_pages)
    } else {
        0
    };
    let auto_pool = args.auto_pool_possible && auto_pool_capacity > 0;
    let (pool_boot, auto_pool_fallback) = match kv_pool_boot(
        if auto_pool {
            auto_pool_capacity
        } else {
            args.kv_pool_pages
        },
        args.contract_mode,
        args.prefix_cache,
        args.contracts.model.cache.page_tokens,
        args.serving_page_tokens,
        args.declares_page_tables,
        args.page_table_reach,
        args.max_tokens,
        backed,
    ) {
        Ok(boot) => (boot, None),
        Err(error) if args.auto_pool_possible && args.kv_pool_pages == 0 => (None, Some(error)),
        Err(error) => return Err(crate::serve::config_refusal(error)),
    };
    if let Some(error) = auto_pool_fallback {
        serve_err!(
            "[  NOTE  ] KV pool. the session cache could not auto-page this package \
             ({error}); it stays on the legacy static slices and its hits will restore \
             but not grow"
        );
    } else if args.auto_pool_possible && auto_pool_capacity == 0 {
        serve_err!(
            "[  NOTE  ] KV pool. the session cache found no mapped KV pages to auto-page; \
             it stays on the legacy static slices and its hits will restore but not grow"
        );
    } else if let Some(missing) = args.auto_pool_blocker {
        serve_err!("{}", session_cache_auto_pool_note(missing));
    }
    let pool_policy = if args.deterministic {
        PageAllocPolicy::FirstFit
    } else {
        PageAllocPolicy::Buddy
    };
    let kv_pool = pool_boot.map(|boot| {
        let host_vmm_pages =
            declared
                .as_ref()
                .filter(|d| d.host_vmm_pages > 0)
                .map_or(0usize, |d| {
                    let vram = usize::try_from(d.vram_pages).unwrap_or(usize::MAX);
                    boot.capacity_pages.saturating_sub(vram)
                });
        if host_vmm_pages > 0 {
            let vram_pages = boot.capacity_pages - host_vmm_pages;
            PagePool::with_tiers(vram_pages, host_vmm_pages, args.hygiene, pool_policy)
        } else {
            PagePool::with_hygiene_and_policy(boot.capacity_pages, args.hygiene, pool_policy)
        }
    });
    if let (Some(d), Some(pool)) = (
        declared
            .as_ref()
            .filter(|d| d.host_vmm_pages > 0 && !d.vmm_planes.is_empty()),
        kv_pool.as_ref().filter(|p| p.has_host_vmm_tier()),
    ) {
        let vmm_cfg = crate::session::vmm_controller::VmmTierRuntimeConfig::default();
        let precreated = s
            .vmm_copy_stream
            .take()
            .map(crate::session::vmm_controller::VmmCopyStream::into_parts);
        let runtime = crate::session::vmm_controller::VmmTierRuntime::new_cuda_with_precreated(
            std::rc::Rc::clone(&s.cuda),
            d.vmm_planes.clone(),
            d.vram_pages,
            d.host_vmm_pages,
            precreated,
            Some(pool),
            vmm_cfg,
        )?;
        let ring_cap = runtime.staging_ring_capacity();
        let cfg = runtime.config();
        s.vmm_runtime = Some(runtime);
        let ring_note = if ring_cap > 0 {
            format!(", staging_ring={ring_cap} page(s) reserved")
        } else {
            String::new()
        };
        serve_out!(
            "[    OK    ] VMM tier. {rank_prefix}live wave-boundary migrator active: \
             demote {:.1}%->{:.1}% (max {} MiB/step), promote floor {:.1}% free \
             (max {} MiB/step){ring_note}",
            cfg.policy.demote_high_water_bps as f64 / 100.0,
            cfg.policy.demote_low_water_bps as f64 / 100.0,
            cfg.policy.max_demote_bytes_per_step / (1024 * 1024),
            cfg.policy.promote_min_vram_free_bps as f64 / 100.0,
            cfg.policy.max_promote_bytes_per_step / (1024 * 1024),
        );
    } else {
        s.vmm_copy_stream = None;
    }
    if let Some(boot) = pool_boot {
        let backing = backed.map_or(0, |b| b.pages);
        let suffix = if backing > boot.capacity_pages as u64 {
            format!(" ({} of {backing} mapped pages)", boot.capacity_pages)
        } else {
            String::new()
        };
        let policy_label = match pool_policy {
            PageAllocPolicy::FirstFit => "first-fit",
            PageAllocPolicy::Buddy => "buddy-contiguous",
        };
        let tier_suffix = kv_pool
            .as_ref()
            .map(PagePool::tier_stats)
            .filter(|ts| ts.host_vmm_capacity > 0)
            .map_or_else(String::new, |ts| {
                format!(
                    " [{} VRAM + {} Host-NUMA VMM]",
                    ts.vram_capacity, ts.host_vmm_capacity
                )
            });
        serve_out!(
            "[    OK    ] KV pool. {} pages x {} tokens, fixed capacity, {policy_label} \
             leases{tier_suffix}{suffix}{rank_suffix}",
            boot.capacity_pages,
            boot.page_tokens
        );
        if auto_pool {
            let mib = (boot.capacity_pages as u64)
                .saturating_mul(mapped_page_bytes(kv_planes, backed))
                / (1024 * 1024);
            serve_out!(
                "[    OK    ] KV pool. session cache auto-paged {mib} MiB of the \
                 package's mapped KV ({} page(s) x {} tokens); no extra KV allocation, \
                 --kv-pool-pages overrides{rank_suffix}",
                boot.capacity_pages,
                boot.page_tokens
            );
        }
        if args.hygiene.reserves_page_zero() && boot.capacity_pages > 0 {
            serve_out!(
                "[    OK    ] KV pool. physical page 0 withheld under --kv-hygiene strict; \
                 {} usable page(s) (cost: one page per plane)",
                boot.capacity_pages - 1
            );
        }
    } else if !kv_planes.is_empty() && args.hygiene.reserves_page_zero() {
        serve_out!(
            "[    NOTE  ] Hygiene.  --kv-hygiene strict reserves page 0 only in the paged \
             --kv-pool-pages allocator; the legacy static windows start at page 0"
        );
    }

    let restore_graph = args
        .contracts
        .model
        .graphs
        .iter()
        .any(|graph| graph.kind == crate::contract_stage::kind::RESTORE);
    let resume_graph = crate::contract_stage::resume_graph_name(&args.contracts.model).is_some();
    let exact_capable = args.prefix_cache
        && args.session_cache_enabled
        && kv_pool.is_some()
        && restore_graph
        && resume_graph;
    let exact_resume = !args.deterministic && exact_capable;
    let exact_continue = exact_resume;
    let reply_continue = exact_continue && args.mtp_serving && snapshot_rows > TRANSFER_ROWS;
    let reply_rows = super::kv_boot::virtual_ring_reply_rows_allowed(
        args.deterministic,
        args.prefix_cache,
        args.session_cache_enabled,
        kv_pool.is_some(),
        restore_graph,
        resume_graph,
        args.mtp_serving,
        snapshot_rows > TRANSFER_ROWS,
        true,
    );
    let snapshot_overflow = snapshot_overflow_rows(reply_rows, snapshot_rows);
    let carve_transfer_row =
        carve_overflow_transfer_row(snapshot_rows, snapshot_overflow, reply_rows);
    let transfer_rows: Vec<i64> = if carve_transfer_row {
        anyhow::ensure!(
            snapshot_rows > TRANSFER_ROWS,
            "the declared {snapshot_rows}-row ring is too small to carve a transfer row \
             for the reply store"
        );
        ((slot_hi - TRANSFER_ROWS + 1)..=slot_hi).collect()
    } else {
        Vec::new()
    };
    let overflow_base = slot_hi;
    let slot_hi = slot_hi - transfer_rows.len() as i64;
    let raw_snapshot_rows = snapshot_rows;
    let snapshot_rows = raw_snapshot_rows.saturating_sub(transfer_rows.len() as i64);
    validate_self_test_snapshot_rows(
        args.self_test_enabled,
        args.prefix_cache,
        shared,
        raw_snapshot_rows,
        transfer_rows.len() as i64,
        args.snapshot_rows_cap,
    )
    .map_err(crate::serve::config_refusal_message)?;
    let mut deferred_host_rows = None;
    let mut prepinned_host_overflow = args.prepinned_host_overflow;
    let overflow = match (snapshot_overflow, args.overflow_row_bytes) {
        (0, _) => None,
        (_, Some(stride)) => {
            let degree = crate::rank_group::installed().map_or(1, |world| world.degree());
            let target_host_rows = default_host_overflow_rows_for_batch(args.batch_cap);
            let host_rows = boot_host_overflow_rows_for(target_host_rows, stride, degree);
            let defer_host_pin = host_rows > 0 && crate::engram_resident::placement_active();
            let mut pinned_host: Option<ember_cuda::Pinned> = None;
            let mut boot_seed_ready: Option<(u64, u64, u64, Vec<(u64, ember_cuda::Pinned)>)> = None;
            let effective_host_rows = match prepinned_host_overflow.take() {
                Some(PrepinnedHostOverflow::BootSeed {
                    total_host_rows,
                    seeded_rows,
                    rows_per_slab,
                    slabs,
                    _guard: _,
                }) => {
                    boot_seed_ready = Some((total_host_rows, seeded_rows, rows_per_slab, slabs));
                    seeded_rows
                }
                Some(PrepinnedHostOverflow::Full {
                    rows,
                    pinned,
                    _guard: _,
                }) => {
                    pinned_host = Some(pinned);
                    rows
                }
                None if args.host_pin_failed_early => 0,
                None if defer_host_pin => {
                    let seed_target = boot_seed_host_overflow_rows(
                        host_rows,
                        args.batch_cap,
                        stride,
                        HOST_SLAB_TARGET_BYTES,
                    );
                    let seeded_rows =
                        match pin_boot_seed_host_slabs(host_rows, args.batch_cap, stride) {
                            Ok(Some((seeded, rows_per_slab, slabs))) => {
                                boot_seed_ready = Some((host_rows, seeded, rows_per_slab, slabs));
                                seeded
                            }
                            Ok(None) => 0,
                            Err(error) => {
                                serve_err!(
                                "[  warn  ] Overflow. could not pin {seed_target} boot-seed host \
                                 row(s): {error:#}; falling back to full device overflow rows \
                                 until deferred host pin lands"
                            );
                                0
                            }
                        };
                    effective_deferred_host_rows_for_device_sizing(
                        host_rows,
                        seed_target,
                        seeded_rows,
                    )
                }
                None if host_rows > 0 => {
                    match ember_cuda::Pinned::new_mapped((host_rows * stride) as usize) {
                        Ok(pinned) => {
                            pinned_host = Some(pinned);
                            host_rows
                        }
                        Err(error) => {
                            serve_err!(
                                "[  warn  ] Overflow. could not pin {host_rows} host row(s): {error:#}; \
                                 failing closed to device overflow rows alone"
                            );
                            0
                        }
                    }
                }
                None => {
                    if DEFAULT_HOST_OVERFLOW_ROWS > 0 {
                        serve_err!(
                            "[  NOTE  ] Overflow. no pinned host rows: usable host memory is unknown \
                             or below one row per rank"
                        );
                    }
                    0
                }
            };
            let room = s
                .cuda
                .mem_info()
                .ok()
                .map(|(free, _)| free.saturating_sub(args.overflow_free_margin));
            let (target_device_rows, rows) =
                resolve_overflow_device_rows(snapshot_overflow, effective_host_rows, stride, room);
            if rows < target_device_rows {
                serve_err!(
                    "[  NOTE  ] Overflow. clamped to {rows} of the target {target_device_rows} \
                     device row(s): {:.1} GiB free after the plane margin",
                    room.unwrap_or(0) as f64 / (1024.0 * 1024.0 * 1024.0),
                );
            }
            let mut tier = SnapshotOverflow::new(
                i64::try_from(target_device_rows).unwrap_or(i64::MAX),
                i64::try_from(rows)
                    .with_context(|| format!("the overflow tier's {rows} rows overflow the ids"))?,
                overflow_base,
                &transfer_rows,
                stride,
            )?;
            let buf = ember_cuda::DeviceBuffer::new(tier.bytes() as usize)?;
            tier.attach(buf);
            match s.cuda.event_create_disable_timing() {
                Ok(ev) => tier.attach_write_event(ev),
                Err(error) => serve_err!(
                    "[  warn  ] Overflow. could not create write-completion event: \
                     {error:#}; virtual checkpoints will wait for stream sync before cross-rank sharing"
                ),
            }
            if let Some((total_host_rows, seed_rows, rows_per_slab, seed_slabs)) = boot_seed_ready {
                let mut seeded_rows = 0u64;
                match tier.adopt_host_slabs(
                    i64::try_from(seed_rows).with_context(|| {
                        format!(
                            "the overflow tier's {seed_rows} boot-seed host rows overflow the ids"
                        )
                    })?,
                    rows_per_slab,
                    seed_slabs,
                ) {
                    Ok(()) => seeded_rows = seed_rows,
                    Err(error) => {
                        serve_err!(
                            "[  warn  ] Overflow. could not attach {seed_rows} boot-seed \
                             host row(s): {error:#}; deferring full host pin"
                        );
                    }
                }
                let remaining_host_rows = total_host_rows.saturating_sub(seeded_rows);
                if remaining_host_rows > 0 {
                    deferred_host_rows = Some(DeferredHostRows::register(
                        &tier,
                        i64::try_from(remaining_host_rows).with_context(|| {
                            format!(
                                "the overflow tier's {remaining_host_rows} host rows overflow the ids"
                            )
                        })?,
                    )?);
                }
            } else if defer_host_pin {
                if host_rows > 0 {
                    deferred_host_rows = Some(DeferredHostRows::register(
                        &tier,
                        i64::try_from(host_rows).with_context(|| {
                            format!("the overflow tier's {host_rows} host rows overflow the ids")
                        })?,
                    )?);
                }
            } else if let Some(pinned) = pinned_host {
                tier = tier.with_host_rows(i64::try_from(effective_host_rows).with_context(
                    || {
                        format!(
                            "the overflow tier's {effective_host_rows} host rows overflow the ids"
                        )
                    },
                )?)?;
                tier.attach_host(pinned)?;
            }
            Some(tier)
        }
        (_, None) => {
            anyhow::bail!(
                "the automatic overflow tier needs the package's declared state_pool row stride"
            )
        }
    };

    serve_out!(
        "[    OK    ] Cache.  page_tokens {}, {snapshot_rows} snapshot rows \
         ({slot_lo}..={slot_hi}), prefill chunk {}, prefix cache {}{rank_suffix}",
        args.page_tokens,
        args.prefill_chunk,
        if shared && args.prefix_cache {
            "on"
        } else {
            "off (scratch recompute)"
        }
    );
    if let Some(tier) = overflow.as_ref() {
        let gib = |bytes: u64| bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        if let Some(deferred) = deferred_host_rows.as_ref() {
            if tier.host_rows() > 0 {
                serve_out!(
                    "[    OK    ] Overflow. {} Ember rows ({:.2} GiB/rank) + {} boot-seed host \
                     row(s) ({:.2} GiB/rank pinned) + {} host row(s) pending the Engram warm \
                     ({:.2} GiB/rank) + {} transfer row(s); hot tier {slot_lo}..={slot_hi}",
                    tier.rows() - tier.host_rows(),
                    gib(tier.bytes()),
                    tier.host_rows(),
                    gib(tier.host_bytes()),
                    deferred.rows(),
                    gib(deferred.bytes()),
                    transfer_rows.len()
                );
            } else {
                serve_out!(
                    "[    OK    ] Overflow. {} Ember rows ({:.2} GiB/rank) + {} host row(s) \
                     pending the Engram warm ({:.2} GiB/rank) + {} transfer row(s); \
                     hot tier {slot_lo}..={slot_hi}",
                    tier.rows() - tier.host_rows(),
                    gib(tier.bytes()),
                    deferred.rows(),
                    gib(deferred.bytes()),
                    transfer_rows.len()
                );
            }
        } else {
            serve_out!(
                "[    OK    ] Overflow. {} Ember rows ({:.2} GiB/rank) + {} host row(s) \
                 ({:.2} GiB/rank pinned) + {} transfer row(s); hot tier {slot_lo}..={slot_hi}",
                tier.rows() - tier.host_rows(),
                gib(tier.bytes()),
                tier.host_rows(),
                gib(tier.host_bytes()),
                transfer_rows.len()
            );
        }
    }
    let live_snapshot_capacity = snapshot_rows.saturating_add(
        overflow
            .as_ref()
            .filter(|tier| {
                args.mtp_execution_block.is_some()
                    && tier.host_rows() > 0
                    && tier.transfer_row().is_some()
            })
            .map_or(0, SnapshotOverflow::rows),
    );
    if snapshot_rows > 0 && live_snapshot_capacity < args.batch_cap as i64 {
        serve_out!(
            "[  NOTE  ] Cache.  {rank_prefix}the {snapshot_rows}-row ring is smaller than --max-batch \
             {}: a full ring answers 503 snapshot_capacity",
            args.batch_cap
        );
    }

    let warm_restart = match args.warm_restart {
        Some(config) => {
            let identity = (|| -> Result<WarmRestartState> {
                let boot = prefix_boot
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("the prefix identity is incomplete"))?;
                if !boot.complete() {
                    anyhow::bail!(
                        "the prefix identity is incomplete ({})",
                        boot.unknown_reason().unwrap_or("unknown")
                    );
                }
                let content_id = boot
                    .content_id
                    .ok_or_else(|| anyhow::anyhow!("the package content id is absent"))?;
                let content_kind = match boot.content_origin {
                    Some(ContentOrigin::Declared) => 1,
                    Some(ContentOrigin::DerivedV2 { .. }) => 2,
                    None => anyhow::bail!("the content-id origin is absent"),
                };
                let package_domain = boot
                    .key(
                        Vec::new(),
                        RenderIdentity {
                            style: 0,
                            thinking: false,
                        },
                    )
                    .domain_digest();
                let widths: Vec<u64> = kv_planes.iter().map(|plane| plane.page_bytes).collect();
                if widths.is_empty() {
                    anyhow::bail!("no KV plane is mapped");
                }
                let state_row_bytes = crate::warm_restart::store_row_bytes(
                    s.plan
                        .buffers
                        .iter()
                        .find(|buffer| buffer.name == "state_pool")
                        .and_then(|buffer| buffer.shape.get(1).copied()),
                )?;
                let world = crate::rank_group::installed().map_or(1, |world| world.degree());
                let layout = crate::warm_restart::layout_digest(
                    args.page_tokens as u32,
                    state_row_bytes,
                    args.rank.unwrap_or(0) as u16,
                    world as u16,
                    &widths,
                );
                Ok(WarmRestartState {
                    config,
                    identity: crate::warm_restart::StoreIdentity {
                        content_id: *content_id.as_bytes(),
                        content_kind,
                        package_domain,
                        binary_digest: crate::warm_restart::binary_digest()?,
                        layout_digest: layout,
                        page_tokens: args.page_tokens as u32,
                        state_row_bytes: u32::try_from(state_row_bytes)
                            .context("the state row does not fit u32")?,
                        rank: args.rank.unwrap_or(0) as u16,
                        world: world as u16,
                    },
                })
            })();
            match identity {
                Ok(state) => Some(state),
                Err(error) => {
                    serve_err!("[  NOTE  ] Warm restart. disabled: {error:#}; booting cold");
                    None
                }
            }
        }
        None => None,
    };

    Ok(BootCacheFinalized {
        prefix_boot,
        slot_lo,
        slot_hi,
        snapshot_row_lo: declared.as_ref().map_or(0, |d| d.snapshot_row_lo),
        snapshot_pages: declared
            .as_ref()
            .map(|d| d.snapshot_pages.clone())
            .unwrap_or_default(),
        reserved_snapshots: transfer_rows.into_iter().collect(),
        kv_pool,
        exact_resume,
        exact_continue,
        reply_continue,
        overflow,
        deferred_host_rows,
        warm_restart,
    })
}

impl Serving {
    /// Seed the boot graph ladders and both catalogue tiers
    /// *before* mapping runtime-sized KV planes, returning the fail-closed
    /// free-memory margin for [`map_boot_cache_planes`].
    pub(super) fn preinstantiate_boot_graphs_pre_cache(
        &mut self,
        plane_budget: u64,
        state_rows: Option<StateRows>,
        rank: Option<usize>,
    ) -> Result<u64> {
        let gran = self.s.cuda.granularity()? as u64;
        let seed_margin =
            crate::session::pre_cache_seed_margin(&self.s.plan, plane_budget, state_rows, gran)?;
        let free_before = self.s.cuda.mem_info().ok().map(|(free, _)| free);
        let decode_ok = self.preinstantiate_decode_ladder_with_margin(seed_margin, false);
        self.probe_spec_frames();
        let restore_ok = self.preinstantiate_restore_graph_with_margin(seed_margin, false);
        let joiner_ok = self.preinstantiate_joiner_prefill_ladder_with_margin(seed_margin, false);
        let spec_ok = self.preinstantiate_speculative_ladder_with_margin(seed_margin, false);
        let twins_ok = self.preinstantiate_speculative_twins_with_margin(seed_margin, false);
        self.preinstantiate_catalogue_with_margin(seed_margin, false);
        self.preinstantiate_catalogue_deferred_with_margin(seed_margin, false);

        // Probe once before overflow and KV sizing. Only unused CUDA async
        // graph pool pages can be trimmed, not fixed export allocations.
        crate::vram_ledger::trim_and_log_graph_stage(
            &self.s.cuda,
            self.rank,
            self.rank_world_ref().map_or(1, |world| world.degree()),
            "pre-cache-graphs",
            "after ladder and catalogue passes",
            free_before,
        );

        let lazy = self.graphs_ready.report().lazy;
        let all_boot_graphs_seeded =
            decode_ok && restore_ok && joiner_ok && spec_ok && twins_ok && lazy == 0;
        let cache_margin =
            crate::session::cache_free_margin_for_boot(&self.s.plan, all_boot_graphs_seeded, gran);
        if !all_boot_graphs_seeded {
            let rank_prefix = crate::session::format_rank_prefix(boot_rank_tag(rank));
            serve_out!(
                "[  NOTE  ] Cache.  {rank_prefix}keeping the full {:.2} GiB allocator margin \
                 because one or more boot graphs remained lazy (catalogue lazy={lazy})",
                cache_margin as f64 / (1024.0 * 1024.0 * 1024.0),
            );
        }
        Ok(cache_margin)
    }

    /// Install the post-graph mapped cache and finalized pool/overflow state
    /// into `self`.
    pub(super) fn apply_boot_cache(
        &mut self,
        mapped: BootMappedCache,
        finalized: BootCacheFinalized,
    ) -> Option<DeferredHostRows> {
        self.backed = mapped.backed;
        self.kv_planes = mapped.kv_planes;
        self.world_pages = mapped.world_pages;
        self.prefix_boot = finalized.prefix_boot;
        self.slot_lo = finalized.slot_lo;
        self.slot_hi = finalized.slot_hi;
        self.next_slot = finalized.slot_lo;
        self.snapshot_row_lo = finalized.snapshot_row_lo;
        self.snapshot_pages = finalized.snapshot_pages;
        self.reserved_snapshots = finalized.reserved_snapshots;
        self.kv_pool = finalized.kv_pool;
        self.exact_resume = finalized.exact_resume;
        self.exact_continue = finalized.exact_continue;
        self.reply_continue = finalized.reply_continue;
        self.overflow = finalized.overflow;
        self.warm_restart = finalized.warm_restart;
        finalized.deferred_host_rows
    }
}

/// Resolve `(target_device_rows, clamped_device_rows)` for `SnapshotOverflow`
/// after host-overflow pinning has already succeeded or failed, so a failed
/// `Pinned::new_mapped` or boot-seed slab pin fails closed to full
/// `snapshot_overflow` device rows (`256`, clamped to available VRAM) instead
/// of the `2`-row host-backed target.
fn resolve_overflow_device_rows(
    snapshot_overflow: u64,
    effective_host_rows: u64,
    stride: u64,
    room: Option<u64>,
) -> (u64, u64) {
    let target_device_rows =
        super::kv_boot::device_overflow_rows_for_boot(snapshot_overflow, effective_host_rows);
    let rows = overflow_rows(target_device_rows, stride, room);
    (target_device_rows, rows)
}

/// Whether the loaded package directory declares paired split-speculative
/// graphs (`packed-proposal*` and `packed-verify*`, wide or `narrow-*`).
pub(crate) fn dir_has_split_spec_graphs(dir: &ember_core::Directory) -> bool {
    let mut has_proposal = false;
    let mut has_verify = false;
    for graph in &dir.graphs {
        let logical = ember_core::strip_logical_decode_graph_prefix(&graph.name);
        if logical.starts_with("packed-proposal") {
            has_proposal = true;
        } else if logical.starts_with("packed-verify") {
            has_verify = true;
        }
        if has_proposal && has_verify {
            return true;
        }
    }
    false
}

/// Inputs to [`format_dp_ep_boot_features`] describing the loaded package's
/// signed contract and active runtime configuration.
pub(crate) struct DpEpBootFeatureInputs<'a> {
    pub(crate) parallelism: &'a ember_core::ParallelismContract,
    pub(crate) wide_rebalance_enabled: bool,
    pub(crate) shadow_eplb: Option<&'a crate::dual_mode::shadow_eplb::ShadowEplbHealthSnapshot>,
    pub(crate) pkg_has_split_spec: bool,
    pub(crate) hygiene: KvHygiene,
    pub(crate) has_kv_planes: bool,
    pub(crate) p2p_peer_mem: bool,
}

/// Format the single-line DP-EP `[ features ]` startup summary so operators can
/// verify at a glance which runtime and package-contract speed paths are active
/// versus dormant (`off(<reason>)`) on the loaded package (`Refs #2334`).
pub(crate) fn format_dp_ep_boot_features(inputs: &DpEpBootFeatureInputs<'_>) -> String {
    let parallelism = inputs.parallelism;
    let dual_catalog = if let Some(narrow) = parallelism.narrow_mode {
        format!("on(narrow<={})", narrow.max_lanes)
    } else {
        "off(no_pkg_narrow)".to_string()
    };
    let coexec = if parallelism.ep_coexec_prefill_max_tokens > 0 {
        format!("on(cap={})", parallelism.ep_coexec_prefill_max_tokens)
    } else {
        "off(no_pkg_graphs)".to_string()
    };
    let cp_prefill = if parallelism.cp_prefill.is_some() {
        format!("on(cap={})", parallelism.ep_cp_prefill_max_tokens())
    } else {
        "off(no_pkg_graphs)".to_string()
    };
    let shadow = match (parallelism.ep_shadow, inputs.shadow_eplb) {
        (Some(c), _) if c.layer_experts == Some([0; 40]) => "off(all_layers_cold)".to_string(),
        (Some(_), Some(snap)) if snap.mode == crate::dual_mode::shadow_eplb::EpShadowMode::Off => {
            "off(ab_control)".to_string()
        }
        (Some(c), Some(snap))
            if snap.mode == crate::dual_mode::shadow_eplb::EpShadowMode::Static =>
        {
            format!("on(K={},static)", c.experts_per_rank)
        }
        (Some(c), Some(snap))
            if snap.mode == crate::dual_mode::shadow_eplb::EpShadowMode::Probe
                && snap.adaptive_ready =>
        {
            format!("on(K={},adaptive+probe)", c.experts_per_rank)
        }
        (Some(c), Some(snap))
            if snap.mode == crate::dual_mode::shadow_eplb::EpShadowMode::Probe =>
        {
            format!("on(K={},probe)", c.experts_per_rank)
        }
        (Some(c), Some(snap)) if snap.adaptive_ready => {
            format!("on(K={},adaptive)", c.experts_per_rank)
        }
        (Some(c), _) => format!("on(K={},static)", c.experts_per_rank),
        (None, _) => "off(no_pkg_shadow)".to_string(),
    };
    let streaming_bar1 = if parallelism.ep_streaming_bar1 {
        "on"
    } else {
        "off(no_pkg_flag)"
    };
    let wide_rebal = if inputs.wide_rebalance_enabled {
        "on"
    } else {
        "off(env)"
    };
    let p2p_peer_mem = if inputs.p2p_peer_mem {
        "on"
    } else {
        "off(wide_only)"
    };
    let split_spec = if !inputs.pkg_has_split_spec {
        "off(no_pkg_graphs)"
    } else {
        "on"
    };
    let reuse_async = match inputs.hygiene {
        KvHygiene::ReuseAsync if inputs.has_kv_planes => "on",
        KvHygiene::ReuseAsync => "off(no_kv_planes)",
        KvHygiene::Strict => "off(strict)",
        KvHygiene::Boot => "off(boot)",
        KvHygiene::Off => "off(off)",
    };
    format!(
        "[ features ] DP{w}-EP{w} · dual_catalog={dual_catalog} · coexec_prefill={coexec} · \
         cp_prefill={cp_prefill} · shadow_eplb={shadow} · streaming_bar1={streaming_bar1} · \
         wide_rebalance={wide_rebal} · p2p_peer_mem={p2p_peer_mem} · split_spec={split_spec} · \
         reuse_async={reuse_async}",
        w = parallelism.dp_world_size,
    )
}

/// Clamp `PeerRankMemory::kv_planes` to the physical GDDR7 VRAM page extent
/// when Two-Tier Host-NUMA CUDA VMM is active (`host_vmm_pages > 0`).
///
/// Cross-GPU BAR1 PCIe P2P (`cuMemcpyPeerAsync`) can address only physical
/// GDDR7 VRAM pages (`0..vram_pages`). Clamping the registered peer plane
/// extent at boot ensures [`crate::dual_mode::transfer::PeerMemoryTable::kv_run_va`]
/// structurally refuses any Host-NUMA VMM page ID (`pid >= vram_pages`) with a
/// clean rollback error across all callers rather than faulting with
/// `CUDA_ERROR_INVALID_VALUE`.
fn clamp_peer_rank_memory_to_vram_tier(
    peer_mem: &mut crate::dual_mode::transfer::PeerRankMemory,
    vram_pages: u64,
) {
    if vram_pages == 0 {
        return;
    }
    for plane in &mut peer_mem.kv_planes {
        plane.pages = plane.pages.min(vram_pages);
    }
}

#[cfg(test)]
mod tests {
    use super::{
        boot_rank_tag_for, carve_overflow_transfer_row, mapped_page_bytes,
        pre_cache_graph_seed_eligible, resolve_overflow_device_rows,
        validate_self_test_snapshot_rows, SELF_TEST_MIN_RESIDENT_SNAPSHOT_ROWS, TRANSFER_ROWS,
    };
    use crate::session::{BackedPages, KvPlane};

    #[test]
    fn pre_cache_graph_seed_requires_contract_declared_non_vmm_boot() {
        for contract in [false, true] {
            for has_vmm in [false, true] {
                for reference_layout in [false, true] {
                    let expected = contract && !has_vmm && !reference_layout;
                    assert_eq!(
                        pre_cache_graph_seed_eligible(contract, has_vmm, reference_layout),
                        expected,
                        "contract={contract} has_vmm={has_vmm} reference_layout={reference_layout}"
                    );
                }
            }
        }
    }

    #[test]
    fn boot_rank_tag_omits_single_rank_and_degree_one_worlds() {
        assert_eq!(boot_rank_tag_for(None, None), None);
        assert_eq!(boot_rank_tag_for(Some(0), None), None);
        assert_eq!(boot_rank_tag_for(Some(0), Some(1)), None);
        assert_eq!(boot_rank_tag_for(None, Some(4)), Some((1, 4)));
        assert_eq!(boot_rank_tag_for(Some(2), Some(4)), Some((3, 4)));
    }

    #[test]
    fn mapped_page_bytes_sums_mixed_width_dsv41_and_nvfp4_4o6k_planes() {
        // DeepSeek-V4.1-Flash: 3 ratio-2 sources (18,432 latent + 4,352 index)
        // + 1 ratio-1 source (36,864 latent + 8,704 index) = 113,920 B/page.
        let dsv41_widths = [
            18_432u64, 4_352, 18_432, 4_352, 18_432, 4_352, 36_864, 8_704,
        ];
        let dsv41_planes: Vec<KvPlane> = dsv41_widths
            .iter()
            .enumerate()
            .map(|(i, &w)| KvPlane {
                va: 0x1_0000_0000 + (i as u64) * 0x1000_0000,
                page_bytes: w,
                pages: 78_400,
                ..Default::default()
            })
            .collect();
        let dsv41_backed = Some(BackedPages {
            pages: 78_400,
            page_bytes: 8_704, // last mapped plane only
        });
        assert_eq!(mapped_page_bytes(&dsv41_planes, dsv41_backed), 113_920);
        assert_eq!(
            78_400u64 * mapped_page_bytes(&dsv41_planes, dsv41_backed),
            8_931_328_000
        );

        // FlashInfer #143 4-tensor nvfp4_4o6k (8 global layers x {K,V: 65,536 B,
        // K_scales,V_scales: 8,192 B}) = 1,179,648 B/page (9.00 GiB per 8,192 pages).
        let mut nvfp4_planes = Vec::with_capacity(32);
        for layer in 0..8u64 {
            for (kind, w) in [(0, 65_536u64), (1, 65_536), (2, 8_192), (3, 8_192)] {
                nvfp4_planes.push(KvPlane {
                    va: 0x2_0000_0000 + (layer * 4 + kind) * 0x4000_0000,
                    page_bytes: w,
                    pages: 8_192,
                    ..Default::default()
                });
            }
        }
        let nvfp4_backed = Some(BackedPages {
            pages: 8_192,
            page_bytes: 8_192,
        });
        assert_eq!(mapped_page_bytes(&nvfp4_planes, nvfp4_backed), 1_179_648);
        assert_eq!(
            8_192u64 * mapped_page_bytes(&nvfp4_planes, nvfp4_backed),
            9u64 << 30
        );

        // Empty plane list falls back to backed.page_bytes (or 0 when absent).
        assert_eq!(mapped_page_bytes(&[], dsv41_backed), 8_704);
        assert_eq!(mapped_page_bytes(&[], None), 0);
    }

    #[test]
    fn overflow_device_rows_fail_closed_to_full_target_when_host_pin_unavailable() {
        const ROW: u64 = 3_043_840;
        const GIB: u64 = 1 << 30;

        // Host pin succeeded (effective_host_rows > 0): keep HOST_BACKED_DEVICE_OVERFLOW_ROWS (2) device rows.
        assert_eq!(
            resolve_overflow_device_rows(256, 2_560, ROW, Some(4 * GIB)),
            (2, 2)
        );
        // Host pin failed (effective_host_rows == 0): fail closed back to full 256 device rows.
        assert_eq!(
            resolve_overflow_device_rows(256, 0, ROW, Some(4 * GIB)),
            (256, 256)
        );
        // Host pin failed under tight VRAM: target is 256, clamped to what fits in `room`.
        assert_eq!(
            resolve_overflow_device_rows(256, 0, ROW, Some(100 * ROW)),
            (256, 100)
        );
        // Overflow disabled stays 0 regardless of host rows.
        assert_eq!(
            resolve_overflow_device_rows(0, 0, ROW, Some(4 * GIB)),
            (0, 0)
        );
    }

    #[test]
    fn self_test_refuses_snapshot_rows_below_two_usable_after_transfer_carve() {
        // Explicit `--snapshot-rows 2` with MTP overflow carving `TRANSFER_ROWS = 1`
        // leaves only 1 usable resident row and must fail closed up front with an
        // actionable geometry message pointing to `--snapshot-rows 3` or `--self-test off`.
        let err = validate_self_test_snapshot_rows(true, true, true, 2, TRANSFER_ROWS, 2)
            .expect_err("--snapshot-rows 2 post-carve must be refused when self-test is enabled");
        assert!(err.contains("--snapshot-rows 2"), "err={err}");
        assert!(
            err.contains("only 1 usable resident snapshot row"),
            "err={err}"
        );
        assert!(
            err.contains("after carving 1 overflow transfer row"),
            "err={err}"
        );
        assert!(err.contains("--snapshot-rows 3"), "err={err}");
        assert!(err.contains("--self-test off"), "err={err}");

        // Backed ring clamped to 2 rows without explicit `--snapshot-rows` also refuses
        // with the backed-ring diagnostic.
        let backed_err = validate_self_test_snapshot_rows(true, true, true, 2, TRANSFER_ROWS, 0)
            .expect_err("backed 2-row ring post-carve must be refused when self-test is enabled");
        assert!(
            backed_err.contains("backed 2-row snapshot ring"),
            "backed_err={backed_err}"
        );
        assert!(
            backed_err.contains("at least 3 snapshot rows"),
            "backed_err={backed_err}"
        );

        // Backed 1-row ring with 0 carved transfer rows refuses without naming overflow carving.
        let one_row_err = validate_self_test_snapshot_rows(true, true, true, 1, 0, 0)
            .expect_err("backed 1-row ring must be refused when self-test is enabled");
        assert!(
            one_row_err.contains("in the 1-row ring"),
            "one_row_err={one_row_err}"
        );
        assert!(
            !one_row_err.contains("carving"),
            "one_row_err={one_row_err}"
        );

        // Turning self-test off explicitly permits `--snapshot-rows 2` (1 usable row).
        assert!(validate_self_test_snapshot_rows(false, true, true, 2, TRANSFER_ROWS, 2).is_ok());

        // `>= 3` raw rows with 1 carved transfer row leaves `>= 2` usable rows and passes.
        assert!(validate_self_test_snapshot_rows(
            true,
            true,
            true,
            SELF_TEST_MIN_RESIDENT_SNAPSHOT_ROWS + TRANSFER_ROWS,
            TRANSFER_ROWS,
            3
        )
        .is_ok());
        assert!(validate_self_test_snapshot_rows(true, true, true, 4, TRANSFER_ROWS, 4).is_ok());

        // Dense/non-overflow boots (`transfer_rows == 0`) with `--snapshot-rows 2` keep 2 usable
        // rows and continue to pass.
        assert!(validate_self_test_snapshot_rows(true, true, true, 2, 0, 2).is_ok());

        // Prefix-cache-off or non-shared rings bypass the resident snapshot check.
        assert!(validate_self_test_snapshot_rows(true, false, true, 1, 0, 0).is_ok());
        assert!(validate_self_test_snapshot_rows(true, true, false, 0, 0, 0).is_ok());
    }

    #[test]
    fn dp_ep_boot_features_summary_reflects_legacy_and_combined_packages() {
        let legacy = ember_core::ParallelismContract::dp_ep(
            4,
            ember_core::EpCodec::Mxfp8,
            ember_core::EpCodec::Bf16,
            ember_core::EpExpertLayout::Interleaved,
            false,
        )
        .unwrap();
        let line = super::format_dp_ep_boot_features(&super::DpEpBootFeatureInputs {
            parallelism: &legacy,
            wide_rebalance_enabled: true,
            shadow_eplb: None,
            pkg_has_split_spec: false,
            hygiene: super::KvHygiene::Strict,
            has_kv_planes: true,
            p2p_peer_mem: false,
        });
        assert!(line.starts_with("[ features ] DP4-EP4"));
        assert!(line.contains("dual_catalog=off(no_pkg_narrow)"), "{line}");
        assert!(line.contains("coexec_prefill=off(no_pkg_graphs)"), "{line}");
        assert!(line.contains("cp_prefill=off(no_pkg_graphs)"), "{line}");
        assert!(line.contains("shadow_eplb=off(no_pkg_shadow)"), "{line}");
        assert!(line.contains("streaming_bar1=off(no_pkg_flag)"), "{line}");
        assert!(line.contains("wide_rebalance=on"), "{line}");
        assert!(line.contains("p2p_peer_mem=off(wide_only)"), "{line}");
        assert!(line.contains("split_spec=off(no_pkg_graphs)"), "{line}");
        assert!(line.contains("reuse_async=off(strict)"), "{line}");

        let boot_line = super::format_dp_ep_boot_features(&super::DpEpBootFeatureInputs {
            parallelism: &legacy,
            wide_rebalance_enabled: false,
            shadow_eplb: None,
            pkg_has_split_spec: false,
            hygiene: super::KvHygiene::Boot,
            has_kv_planes: true,
            p2p_peer_mem: false,
        });
        assert!(boot_line.contains("wide_rebalance=off(env)"), "{boot_line}");
        assert!(boot_line.contains("reuse_async=off(boot)"), "{boot_line}");

        let no_planes_line = super::format_dp_ep_boot_features(&super::DpEpBootFeatureInputs {
            parallelism: &legacy,
            wide_rebalance_enabled: true,
            shadow_eplb: None,
            pkg_has_split_spec: false,
            hygiene: super::KvHygiene::ReuseAsync,
            has_kv_planes: false,
            p2p_peer_mem: false,
        });
        assert!(
            no_planes_line.contains("reuse_async=off(no_kv_planes)"),
            "{no_planes_line}"
        );

        let mut combined = ember_core::ParallelismContract::dp_ep(
            4,
            ember_core::EpCodec::Mxfp8,
            ember_core::EpCodec::Bf16,
            ember_core::EpExpertLayout::Interleaved,
            false,
        )
        .unwrap();
        combined.narrow_mode = Some(ember_core::NarrowModeContract::tp_ep(32).unwrap());
        combined.ep_coexec_prefill_max_tokens = 256;
        combined.cp_prefill =
            Some(ember_core::CpPrefillContract::new(16_384, &[2, 4], false).unwrap());
        combined.ep_shadow = Some(
            ember_core::EpShadowContract::new(
                4,
                ember_core::EpShadowSelection::RouterCorrectionBias,
                None,
            )
            .unwrap(),
        );
        combined.ep_streaming_bar1 = true;

        let snap = crate::dual_mode::shadow_eplb::ShadowEplbHealthSnapshot {
            mode: crate::dual_mode::shadow_eplb::EpShadowMode::Auto,
            selection: Some(ember_core::EpShadowSelection::RouterCorrectionBias),
            adaptive_ready: true,
            num_layers: 40,
            world_size: 4,
            local_experts: 96,
            shadow_slots_per_rank: 4,
            planes_per_layer: 8,
            bytes_per_expert_layer: 18_800_656,
            shadow_vram_bytes_per_rank: 40 * (4 * 18_800_656 + 384 * 4),
            populated_slots: 40 * 4 * 4,
            total_slots: 40 * 4 * 4,
            refresh_epoch: 0,
            total_swaps_applied: 0,
            total_swap_p2p_bytes: 0,
            static_only_reason: None,
            routing: crate::dual_mode::shadow_eplb::ShadowRoutingSummary::default(),
            elastic_active_k_layer_alloc: Vec::new(),
        };
        let combined_line = super::format_dp_ep_boot_features(&super::DpEpBootFeatureInputs {
            parallelism: &combined,
            wide_rebalance_enabled: true,
            shadow_eplb: Some(&snap),
            pkg_has_split_spec: true,
            hygiene: super::KvHygiene::ReuseAsync,
            has_kv_planes: true,
            p2p_peer_mem: true,
        });
        assert!(
            combined_line.contains("dual_catalog=on(narrow<=32)"),
            "{combined_line}"
        );
        assert!(
            combined_line.contains("coexec_prefill=on(cap=256)"),
            "{combined_line}"
        );
        assert!(
            combined_line.contains("cp_prefill=on(cap=16384)"),
            "{combined_line}"
        );
        assert!(
            combined_line.contains("shadow_eplb=on(K=4,adaptive)"),
            "{combined_line}"
        );
        assert!(
            combined_line.contains("streaming_bar1=on"),
            "{combined_line}"
        );
        assert!(combined_line.contains("p2p_peer_mem=on"), "{combined_line}");
        assert!(combined_line.contains("reuse_async=on"), "{combined_line}");

        let mut probe_snap = snap.clone();
        probe_snap.mode = crate::dual_mode::shadow_eplb::EpShadowMode::Probe;
        let probe_line = super::format_dp_ep_boot_features(&super::DpEpBootFeatureInputs {
            parallelism: &combined,
            wide_rebalance_enabled: true,
            shadow_eplb: Some(&probe_snap),
            pkg_has_split_spec: true,
            hygiene: super::KvHygiene::ReuseAsync,
            has_kv_planes: true,
            p2p_peer_mem: true,
        });
        assert!(
            probe_line.contains("shadow_eplb=on(K=4,adaptive+probe)"),
            "{probe_line}"
        );

        let mut static_snap = snap.clone();
        static_snap.mode = crate::dual_mode::shadow_eplb::EpShadowMode::Static;
        static_snap.adaptive_ready = false;
        let static_line = super::format_dp_ep_boot_features(&super::DpEpBootFeatureInputs {
            parallelism: &combined,
            wide_rebalance_enabled: true,
            shadow_eplb: Some(&static_snap),
            pkg_has_split_spec: true,
            hygiene: super::KvHygiene::ReuseAsync,
            has_kv_planes: true,
            p2p_peer_mem: true,
        });
        assert!(
            static_line.contains("shadow_eplb=on(K=4,static)"),
            "{static_line}"
        );

        let mut off_snap = snap;
        off_snap.mode = crate::dual_mode::shadow_eplb::EpShadowMode::Off;
        off_snap.adaptive_ready = false;
        let off_line = super::format_dp_ep_boot_features(&super::DpEpBootFeatureInputs {
            parallelism: &combined,
            wide_rebalance_enabled: true,
            shadow_eplb: Some(&off_snap),
            pkg_has_split_spec: true,
            hygiene: super::KvHygiene::ReuseAsync,
            has_kv_planes: true,
            p2p_peer_mem: true,
        });
        assert!(
            off_line.contains("shadow_eplb=off(ab_control)"),
            "{off_line}"
        );
    }

    #[test]
    fn dir_has_split_spec_graphs_requires_both_proposal_and_verify() {
        let mk_graph = |name: &str| ember_core::manifest::GraphRow {
            name: name.to_string(),
            kind: 0,
            flags: None,
            file: String::new(),
            non_edge_records: 0,
            edge_records: 0,
            kernel_ids: Vec::new(),
        };
        let mk_dir = |names: &[&str]| ember_core::Directory {
            magic: Vec::new(),
            reservations: Vec::new(),
            scheduler: None,
            context: ember_core::manifest::CudaContext {
                flags: 0,
                cache: 0,
                limits: Vec::new(),
            },
            devices: Vec::new(),
            modules: Vec::new(),
            catalog: Vec::new(),
            graphs: names.iter().map(|n| mk_graph(n)).collect(),
            files: Vec::new(),
            table3: Vec::new(),
            table4: Vec::new(),
            footer: ember_core::manifest::Footer {
                total: 0,
                hash: [0; 32],
                external: 0,
            },
            reservations_sha: String::new(),
        };

        assert!(!super::dir_has_split_spec_graphs(&mk_dir(&[
            "prefill1x4096",
            "packed-speculative1x6",
        ])));
        assert!(!super::dir_has_split_spec_graphs(&mk_dir(&[
            "packed-proposal1x6-drafts5",
        ])));
        assert!(super::dir_has_split_spec_graphs(&mk_dir(&[
            "packed-proposal1x6-drafts5",
            "packed-verify1x6-drafts5-tokens6",
        ])));
        assert!(super::dir_has_split_spec_graphs(&mk_dir(&[
            "narrow-packed-proposal1x6-drafts5",
            "narrow-packed-verify1x16-drafts5-tokens16",
        ])));
    }

    #[test]
    fn clamp_peer_rank_memory_to_vram_tier_blocks_host_vmm_pages_in_peer_memory_table() {
        use crate::dual_mode::transfer::{PeerMemoryTable, PeerRankMemory, PeerRowPool};

        let make_rank = |rank: usize, total_pages: u64, vram_pages: u64| {
            let base = (rank as u64 + 1) << 36;
            let mut mem = PeerRankMemory {
                rank,
                context: (rank + 1) as u64,
                kv_planes: vec![
                    KvPlane {
                        va: base + 0x1000_0000,
                        pages: total_pages,
                        page_bytes: 65_536,
                        ..Default::default()
                    },
                    KvPlane {
                        va: base + 0x2000_0000,
                        pages: total_pages,
                        page_bytes: 16_384,
                        ..Default::default()
                    },
                ],
                state_pool: PeerRowPool {
                    base_va: base + 0x3000_0000,
                    row_stride: 4096,
                    rows: 16,
                },
                state_block_rows: 1,
                histogram_pool: None,
            };
            super::clamp_peer_rank_memory_to_vram_tier(&mut mem, vram_pages);
            mem
        };

        // Two-tier VMM: 64 physical VRAM pages + 192 Host-NUMA pages = 256 total.
        let r0 = make_rank(0, 256, 64);
        let r1 = make_rank(1, 256, 64);
        assert!(r0.kv_planes.iter().all(|p| p.pages == 64));
        assert!(r1.kv_planes.iter().all(|p| p.pages == 64));

        let table = PeerMemoryTable::new(vec![r0, r1]).expect("valid clamped peer memory table");
        // Physical VRAM boundary pages [0..64) resolve cleanly.
        assert!(table.kv_run_va(0, 0, 0, 1).is_ok());
        assert!(table.kv_run_va(0, 0, 63, 1).is_ok());
        assert!(table.kv_run_va(1, 1, 63, 1).is_ok());
        // Host-NUMA VMM pages [64..256) MUST fail closed before cuMemcpyPeerAsync!
        assert!(
            table.kv_run_va(0, 0, 64, 1).is_err(),
            "Host-NUMA VMM page 64 must be refused by PeerMemoryTable BAR1 bounds"
        );
        assert!(
            table.kv_run_va(1, 1, 63, 2).is_err(),
            "run crossing from VRAM page 63 into Host-NUMA page 64 must be refused"
        );
        assert!(table.kv_run_va(1, 0, 200, 1).is_err());

        // Guard: vram_pages == 0 is a no-op (never zeroes out plane extent).
        let r_zero = make_rank(0, 128, 0);
        assert!(r_zero.kv_planes.iter().all(|p| p.pages == 128));
    }

    #[test]
    fn deferred_boot_seed_pin_failure_falls_back_to_full_device_overflow_rows() {
        const ROW: u64 = 3_043_840;
        const GIB: u64 = 1 << 30;
        // Wide boot (`seed_rows > 0`): if boot-seed pin fails (`seeded_rows == 0`),
        // effective_host_rows drops to 0 so device overflow falls back to 256 rows,
        // NOT the 2-row host-backed target.
        let eff_failed = super::effective_deferred_host_rows_for_device_sizing(4_096, 594, 0);
        assert_eq!(eff_failed, 0);
        let (target_failed, rows_failed) =
            super::resolve_overflow_device_rows(256, eff_failed, ROW, Some(10 * GIB));
        assert_eq!((target_failed, rows_failed), (256, 256));

        // When boot-seed pin succeeds (`seeded_rows == 594`), device overflow shrinks to 2 rows.
        let eff_ok = super::effective_deferred_host_rows_for_device_sizing(4_096, 594, 594);
        assert_eq!(eff_ok, 594);
        let (target_ok, rows_ok) =
            super::resolve_overflow_device_rows(256, eff_ok, ROW, Some(10 * GIB));
        assert_eq!(
            (target_ok, rows_ok),
            (
                super::super::kv_boot::HOST_BACKED_DEVICE_OVERFLOW_ROWS,
                super::super::kv_boot::HOST_BACKED_DEVICE_OVERFLOW_ROWS
            )
        );

        // Low-batch boot (`seed_rows == 0`): keeps deferred `host_rows` target (`2` device rows).
        let eff_low = super::effective_deferred_host_rows_for_device_sizing(2_560, 0, 0);
        assert_eq!(eff_low, 2_560);
    }

    #[test]
    fn all_32_declared_snapshot_rows_stay_hot_without_a_transfer_carve() {
        // Export 2 state_pool = 32 snapshot rows: 32 hot, zero carve.
        assert!(!carve_overflow_transfer_row(32, 256, true));
        // The automatic 33-row ring (32 hot + 1 transfer) keeps its carve.
        assert!(carve_overflow_transfer_row(33, 256, true));
        // Legacy >33 rings keep the carve; small rings keep legacy behavior;
        // no overflow / no reply rows / <=1 row never carve.
        assert!(carve_overflow_transfer_row(256, 256, true));
        assert!(carve_overflow_transfer_row(8, 256, true));
        assert!(!carve_overflow_transfer_row(1, 256, true));
        assert!(!carve_overflow_transfer_row(32, 0, true));
        assert!(!carve_overflow_transfer_row(32, 256, false));
    }
}
