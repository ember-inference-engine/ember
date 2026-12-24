//! Boot clearing, declared-plane mapping and page-table writes.
use super::*;
/// The state rows a contract boot reserves, and how their snapshot half is
/// backed.
///
/// `execution` rows hold live lane state. Rows `execution..rows` are the
/// snapshot ring. `aliased` selects the legacy shared layout (snapshot rows
/// borrow KV page ranges); a paged KV boot mints dedicated rows instead, because
/// a pool lease is an arbitrary id set and must never share bytes with a
/// snapshot row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StateRows {
    pub execution: u64,
    pub rows: u64,
    pub aliased: bool,
}

/// One boot's clearing pass: the bytes it wrote, its start time, and the single
/// log line the mapping code emits after the fence.
///
/// Every hygiene mode that clears bytes uses this accumulator, so `boot` and
/// `strict` cannot diverge into two subtly different boot passes. `off` routes
/// its legacy default clears (planes, arenas) through the same accumulator, but
/// `finish` is only called for `boot`/`strict`, so `off` prints no boot line.
#[derive(Debug)]
pub(crate) struct BootClear {
    bytes: u64,
    started: std::time::Instant,
}

impl BootClear {
    pub(crate) fn new() -> Self {
        Self {
            bytes: 0,
            started: std::time::Instant::now(),
        }
    }

    /// Zero `[va, va + len)` and account for it.
    pub(crate) fn clear(
        &mut self,
        cuda: &ember_cuda::Cuda,
        va: u64,
        len: u64,
        what: &str,
    ) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let len = usize::try_from(len)
            .with_context(|| format!("hygiene clear of {what} ({len} B) does not fit usize"))?;
        cuda.memset_d8(va, 0, len)
            .with_context(|| format!("zeroing {what} ({len} B at {va:#x})"))?;
        self.bytes = self.bytes.saturating_add(len as u64);
        Ok(())
    }

    /// Fence the pass on the default stream and log its one boot line.
    ///
    /// `cuMemsetD8` is asynchronous with respect to the host on device memory;
    /// this synchronisation is what makes "before the first launch" true rather
    /// than a claim about program order.
    pub(crate) fn finish(
        &mut self,
        cuda: &ember_cuda::Cuda,
        hygiene: KvHygiene,
        reuse_cleared: u64,
    ) -> Result<()> {
        cuda.stream_sync(0)
            .context("fencing the kv-hygiene boot pass")?;
        serve_out!(
            "[    OK    ] Hygiene.  {}: cleared {:.2} MiB in {:.1} ms (fenced), {} page(s) \
             cleared on reuse",
            hygiene,
            self.bytes as f64 / (1024.0 * 1024.0),
            self.started.elapsed().as_secs_f64() * 1000.0,
            reuse_cleared
        );
        Ok(())
    }
}

/// Whether the declared KV planes are zeroed this boot.
///
/// Always `true`: declared KV planes are zeroed at boot regardless of
/// `KvHygiene` mode.
pub(crate) fn zero_declared_planes(_hygiene: KvHygiene) -> bool {
    true
}

/// Whether the plan's arenas are zeroed this boot.
///
/// Always `true`: device scratch arenas are zeroed at boot regardless of
/// `KvHygiene` mode.
pub(crate) fn zero_arenas(_hygiene: KvHygiene) -> bool {
    true
}

/// Whether an allocation is an arena the boot pass owns.
///
/// Package payload is the model, host-backed blocks are not ours to write, and a
/// `Memory::Peer` allocation lives in another rank's memory even though its VA is
/// in this plan: zeroing it would memset the peer's bytes at its owner's address.
pub(crate) fn boot_clearable_arena(a: &ember_core::plan::Allocation) -> bool {
    a.memory != ember_core::Memory::Peer
        && a.storage.is_empty()
        && !a.name.starts_with("host-")
        && a.size != 0
}

/// Whether the forced scratch pass may clear bytes in this allocation.
///
/// A PEER allocation is another rank's memory. A mapped-host allocation (or a
/// `host-*` block) is registered host memory: `map_host_at` zeroes it on first
/// touch and the host owns its contents, so it is not this boot's
/// `cuMemCreate` scratch. The default arena pass excludes the same classes.
pub(crate) fn scratch_clearable(a: &ember_core::plan::Allocation) -> bool {
    a.memory != ember_core::Memory::Peer
        && a.memory != ember_core::Memory::MappedHost
        && !a.name.starts_with("host-")
}

/// A device that can zero a byte range; the scratch pass is written against this
/// so a CPU test can record the exact ranges it memsets.
pub(crate) trait ScratchClearDevice {
    fn zero(&self, va: u64, len: usize) -> Result<()>;
}

impl ScratchClearDevice for ember_cuda::Cuda {
    fn zero(&self, va: u64, len: usize) -> Result<()> {
        self.memset_d8(va, 0, len)
    }
}

/// Refuse a module image that is not a CUDA cubin.
///
/// The official loader refuses one before `cuModuleLoadData`
/// (`helios/src/runtime_package/mod.rs:678-690`). Skipping it here made an
/// unreferenced bad module invisible and a referenced one fail later as an
/// unresolved function, which reads as a graph problem rather than a package
/// defect.
pub(crate) fn check_module_image(name: &str, image: &[u8]) -> Result<()> {
    if image.starts_with(b"\x7fELF") {
        return Ok(());
    }
    Err(ember_core::Error::Unsupported {
        feature: "module-image",
        detail: format!(
            "module {name} is not an ELF cubin ({} B); the official loader refuses a module \
             image that is not a cubin",
            image.len()
        ),
    }
    .into())
}

/// Clear the bytes of every allocation the payload does not completely cover.
///
/// The pass is unconditional: the official loader zeroes every allocation with
/// `stored_bytes < nbytes` before the payload
/// (`helios/src/runtime_package/mod.rs:616-628`).
///
/// `clear_in_full` is the placement decision, and only the caller can make it:
///
/// * `true` (the official position): this boot's own `cuMemCreate`/`cuMemMap`
///   pages are about to be filled by the upload, so clearing the **whole**
///   allocation is safe - the payload overwrites its own bytes. Flare does the
///   same for every allocation with `stored_bytes < nbytes`
///   (`helios/src/runtime_package/mod.rs:616-630`).
/// * `false`: the physical pages may already hold payload (a VMM trace boot maps
///   the publisher's allocations, possibly aliased) or no upload will run
///   (`--skip-upload`). Only the complement of the signed extents is cleared;
///   that set is package-free by construction and never overlaps a stored byte.
///
/// `extents_by_name` is indexed by allocation name; a name with no manifest
/// device row has no extents and the whole allocation is free.
///
/// Returns `(bytes cleared, allocations touched)`.
pub(crate) fn clear_scratch<D: ScratchClearDevice + ?Sized>(
    dev: &D,
    allocations: &[ember_core::plan::Allocation],
    extents_by_name: &std::collections::HashMap<&str, &[ember_core::manifest::Extent]>,
    clear_in_full: bool,
) -> Result<(u64, usize)> {
    let mut bytes = 0u64;
    let mut cleared = 0usize;
    for a in allocations {
        // A peer allocation is another rank's memory, and a host-backed block is
        // registered host memory (the default arena pass excludes it too):
        // neither is this boot's `cuMemCreate` scratch to clear. A size-0
        // allocation is a declared cache plane or state pool and is mapped (and
        // cleared, when the mode asks) by the cache mapper.
        if a.size == 0 || !scratch_clearable(a) {
            continue;
        }
        let extents = extents_by_name.get(a.name.as_str()).copied().unwrap_or(&[]);
        let free = ember_core::plan::package_free_ranges(a.size, extents);
        if free.is_empty() {
            continue;
        }
        let would_erase =
            ember_core::plan::bytes_a_tail_clear_would_erase(a.size, a.stored, extents);
        if would_erase != 0 {
            serve_err!(
                "[  warn  ] Zero scratch.  {}: a prefix-tail clear at +{:#x} would erase \
                 {would_erase} B of stored payload; clearing in full before payload",
                a.name,
                a.stored
            );
        }
        if clear_in_full {
            let len = usize::try_from(a.size)
                .with_context(|| format!("zeroing scratch {} ({} B)", a.name, a.size))?;
            dev.zero(a.va, len)
                .with_context(|| format!("zeroing scratch {} ({len} B at +0x0)", a.name))?;
            bytes = bytes.saturating_add(a.size);
        } else {
            for (start, end) in free {
                // Ranges are `(start, end)`. Treating `end` as a length runs the
                // memset past the allocation (`cuMemsetD8: invalid argument` on
                // device-458, 9 MiB past its 32 MiB end).
                let len = end - start;
                let len = usize::try_from(len).with_context(|| {
                    format!("zeroing scratch {} ({len} B at +{start:#x})", a.name)
                })?;
                dev.zero(a.va + start, len).with_context(|| {
                    format!("zeroing scratch {} ({len} B at +{start:#x})", a.name)
                })?;
                bytes = bytes.saturating_add(len as u64);
            }
        }
        cleared += 1;
    }
    Ok((bytes, cleared))
}

/// Physical byte budget for a dedicated (`!aliased`) runtime-sized
/// `continuations` pool backing only `min(pool_rows, rows.rows)` rows.
///
/// Returns `Some((backed_rows, backed_bytes))` when `state_rows` requests a
/// dedicated state mapping and `state_pool` lives in a runtime-sized
/// (`size == 0`) `continuations` allocation. Shared/aliased layouts,
/// `state_rows == None`, and preloaded (`size > 0`) allocations return `None`
/// and retain full-pool sizing.
pub(super) fn dedicated_continuation_sizing(
    plan: &ember_core::LoadPlan,
    state_rows: Option<StateRows>,
    geometry: Option<(u64, u64)>,
    alignment: u64,
) -> Result<Option<(u64, u64)>> {
    let (Some(rows), Some((pool_rows, stride))) = (state_rows, geometry) else {
        return Ok(None);
    };
    if rows.aliased {
        return Ok(None);
    }
    let Some(pool) = plan.buffers.iter().find(|b| b.name == "state_pool") else {
        return Ok(None);
    };
    let alloc_name = pool
        .device
        .as_deref()
        .filter(|s| !s.is_empty())
        .unwrap_or("continuations");
    if alloc_name != "continuations" {
        return Ok(None);
    }
    let Some(allocation) = plan
        .allocations
        .iter()
        .find(|a| a.name == alloc_name && a.va != 0 && a.memory != ember_core::Memory::Peer)
    else {
        return Ok(None);
    };
    if allocation.size != 0 {
        return Ok(None);
    }
    let full_bytes = state_pool_bytes(plan);
    let offset = pool.offset.unwrap_or(0);
    let max_rows = pool_rows.min(full_bytes.saturating_sub(offset) / stride);
    anyhow::ensure!(
        max_rows >= rows.execution,
        "the dedicated state mapping backs {max_rows} rows but execution needs {}",
        rows.execution
    );
    let backed_rows = max_rows.min(rows.rows.max(rows.execution));
    let raw_bytes = offset.saturating_add(backed_rows.saturating_mul(stride));
    let alignment = alignment.max(1);
    let backed_bytes = raw_bytes
        .div_ceil(alignment)
        .saturating_mul(alignment)
        .min(full_bytes);
    Ok(Some((backed_rows, backed_bytes)))
}

/// Shrink a mapped runtime-sized `continuations` entry (and its recorded range
/// and byte total) to the dedicated row backing computed by
/// [`dedicated_continuation_sizing`].
pub(super) fn shrink_dedicated_continuations(layout: &mut PlaneLayout, backed_bytes: u64) {
    let Some(entry) = layout
        .entries
        .iter_mut()
        .find(|e| e.name == "continuations" && e.maps)
    else {
        return;
    };
    if backed_bytes >= entry.size {
        return;
    }
    let saved = entry.size - backed_bytes;
    entry.size = backed_bytes;
    layout.declared.bytes = layout.declared.bytes.saturating_sub(saved);
    if let Some(range) = layout
        .declared
        .ranges
        .iter_mut()
        .find(|(name, _, _)| name == "continuations")
    {
        range.2 = entry.va.saturating_add(backed_bytes);
    }
}

/// Map the planes a package declares only by address.
///
/// A foreign package carries no cache of its own: it declares `layer3.key` and friends
/// as allocations of size 0 at fixed addresses, and the sizes live in the scheduler
/// table under `cache.<name>` or the buffer's `arena_selector` (from which the
/// reference sizes its own VMM). `state_pool` is the same idea for `continuations`.
/// Without mapping them a foreign package faults on its first `kv_write_kernel`,
/// because the plane addresses are baked into the graph's kernel arguments.
///
/// Format the `[    NOTE  ] Cache.` clamp line, tagging multi-rank lines with
/// `rank R/D: ` and noting the held headroom whenever it differs from the
/// pre-graph 2 GiB [`PLANE_FREE_MARGIN`].
pub(crate) fn format_cache_clamp_note(
    rank_tag: Option<(usize, usize)>,
    natural: u64,
    free: u64,
    chosen: u64,
    free_margin: u64,
) -> String {
    const GIB: f64 = (1u64 << 30) as f64;
    let prefix = format_rank_prefix(rank_tag);
    if free_margin != PLANE_FREE_MARGIN {
        format!(
            "[    NOTE  ] Cache.  {prefix}{:.2} GiB of declared planes would not fit {:.2} GiB \
             free; clamping the planes to {:.2} GiB ({:.2} GiB post-graph headroom held)",
            natural as f64 / GIB,
            free as f64 / GIB,
            chosen as f64 / GIB,
            free_margin as f64 / GIB,
        )
    } else {
        format!(
            "[    NOTE  ] Cache.  {prefix}{:.2} GiB of declared planes would not fit {:.2} GiB \
             free; clamping the planes to {:.2} GiB",
            natural as f64 / GIB,
            free as f64 / GIB,
            chosen as f64 / GIB,
        )
    }
}

/// A plane's scheduler capacity describes a whole card of concurrent requests
/// (`[129787, 65536]` on the Qwen3.5 package, 8.5 GiB each, 102 GiB for twelve planes).
/// A request addresses pages through `page_tables`, whose row shape (`shape.last()`)
/// bounds how many it can name; mapping that many pages' worth per plane is the
/// request's real need and keeps the twelve planes inside one card.
///
/// `free_margin` is the headroom withheld from `cuMemGetInfo()` on auto-clamped
/// boots ([`PLANE_FREE_MARGIN`] before graph seeding, or
/// [`cache_free_margin_for_boot`] once every boot graph is already resident).
/// `rank_tag` tags multi-rank `Cache.` lines with `rank R/D: `.
#[allow(clippy::too_many_arguments)]
pub(crate) fn map_declared_planes(
    cuda: &ember_cuda::Cuda,
    plan: &ember_core::LoadPlan,
    budget: u64,
    state_rows: Option<StateRows>,
    hygiene: KvHygiene,
    boot: &mut BootClear,
    free_margin: u64,
    rank_tag: Option<(usize, usize)>,
    host_vmm_ctx: super::vmm_tier::HostVmmBootContext,
) -> Result<Declared> {
    let rank_prefix = format_rank_prefix(rank_tag);
    let free = if budget == 0 {
        cuda.mem_info().ok().map(|(free, _total)| free)
    } else {
        None
    };
    let cap_default = default_plane_cap_bytes(budget, free);
    let alignment = cuda.granularity()? as u64;
    // Shared layouts back only execution rows physically; dedicated layouts
    // back only `min(pool_rows, execution + configured_snapshots)` rows
    // instead of the full declared state pool tail.
    let geometry = state_rows
        .map(|rows| state_pool_geometry(plan, rows.execution))
        .transpose()?;
    let dedicated = dedicated_continuation_sizing(plan, state_rows, geometry, alignment)?;
    let fixed_state_bytes = if let Some((_, bytes)) = dedicated {
        bytes
    } else {
        state_rows
            .zip(geometry)
            .filter(|(rows, _)| rows.aliased)
            .map(|(rows, (_, stride))| (rows.execution * stride).div_ceil(alignment) * alignment)
            .unwrap_or_else(|| state_pool_bytes(plan))
    };
    let (mut cap, mut clamp) = capped_plane_bytes_with_state_and_margin(
        plan,
        cap_default,
        budget,
        free,
        fixed_state_bytes,
        free_margin,
    )?;
    let mut layout = declared_plane_layout(plan, cap);
    if let Some((_, backed_bytes)) = dedicated {
        shrink_dedicated_continuations(&mut layout, backed_bytes);
    }
    let pool_rows = match (state_rows, geometry) {
        (Some(rows), Some((cap, stride))) if !rows.aliased => {
            let cap = cap.min(dedicated_state_bytes(plan, &layout) / stride);
            anyhow::ensure!(
                cap >= rows.execution,
                "the dedicated state mapping backs {cap} rows but execution needs {}",
                rows.execution
            );
            Some(cap)
        }
        (_, geometry) => geometry.map(|(rows, _)| rows),
    };
    let requested_rows = state_rows.map(|rows| rows.rows);
    // The state pool is a fixed allocation: a declared ring longer than it is
    // addressed by rows that do not exist, so clip it here. The shared layout
    // applies the second bound (KV alias bytes); the dedicated fallback maps
    // the whole pool and can back exactly `pool_rows`.
    let state_rows = state_rows.zip(pool_rows).map(|(rows, cap)| StateRows {
        rows: rows.rows.min(cap),
        ..rows
    });
    let shared = state_rows
        .filter(|rows| rows.aliased)
        .and_then(|rows| shared_cache_layout(plan, &layout, rows.execution, rows.rows, alignment));
    // Print the capacity note only for the arm the boot will actually use, so
    // the note and the `Cache.` line agree. A shared layout that the aliasing
    // planes cannot back falls through to the dedicated state pool; that arm is
    // named below rather than reporting a row count it will not map.
    match shared.as_ref() {
        Some(shared) => {
            if let Some(requested) = requested_rows {
                if shared.rows < requested {
                    let execution = state_rows.map_or(0, |rows| rows.execution);
                    serve_out!(
                        "[    NOTE  ] Cache.  {rank_prefix}snapshot ring clipped to {} rows of the {} \
                         declared: the state pool or the aliasing KV planes back {} whole \
                         rows at {} B per row",
                        shared.rows.saturating_sub(execution),
                        requested.saturating_sub(execution),
                        shared.rows,
                        plan.buffers
                            .iter()
                            .find(|b| b.name == "state_pool")
                            .and_then(|b| b.shape.get(1).copied())
                            .unwrap_or(0)
                    );
                }
            }
        }
        None => {
            if let (Some(rows), Some(requested)) =
                (state_rows.filter(|rows| !rows.aliased), requested_rows)
            {
                if rows.rows < requested {
                    serve_out!(
                        "[    NOTE  ] Cache.  {rank_prefix}snapshot ring clipped to {} rows of the {} \
                         declared: the state pool maps {} row(s)",
                        rows.rows.saturating_sub(rows.execution),
                        requested.saturating_sub(rows.execution),
                        pool_rows.unwrap_or(0)
                    );
                }
            } else if state_rows.is_some_and(|rows| rows.aliased) {
                serve_out!(
                    "[    NOTE  ] Cache.  {rank_prefix}the KV planes cannot alias a shared ring; the \
                     state pool backs {} dedicated rows",
                    pool_rows.unwrap_or(0)
                );
            }
        }
    }
    if shared.is_none()
        && state_rows.is_some_and(|rows| rows.aliased)
        && fixed_state_bytes != state_pool_bytes(plan)
    {
        // The reduced reservation was only a hypothesis. A full/unsafe alias
        // geometry must pay for the dedicated pool it is actually about to map.
        (cap, clamp) = capped_plane_bytes_with_state_and_margin(
            plan,
            cap_default,
            budget,
            free,
            state_pool_bytes(plan),
            free_margin,
        )?;
        layout = declared_plane_layout(plan, cap);
    }
    if let Some((chosen, natural)) = clamp {
        serve_out!(
            "{}",
            format_cache_clamp_note(rank_tag, natural, free.unwrap_or(0), chosen, free_margin)
        );
    }
    if crate::serve_log::trace_plan_enabled() {
        for e in &layout.entries {
            serve_err!(
                "[plane] {} va={:#x} declared={} size={}",
                e.name,
                e.va,
                e.declared,
                e.size
            );
        }
    }
    let zero = zero_declared_planes(hygiene);
    let mut declared = layout.declared;
    if let Some(shared) = shared {
        let continuation = layout
            .entries
            .iter()
            .find(|e| e.name == "continuations" && e.maps)
            .expect("shared layout requires continuations");
        cuda.map_at(continuation.va, shared.fixed_bytes)
            .context("mapping dedicated execution state rows")?;
        let planes: Vec<&PlaneEntry> = layout
            .entries
            .iter()
            .filter(|e| e.maps && e.name != "continuations")
            .collect();
        for chunk in &shared.chunks {
            let plane = planes[chunk.plane];
            let handle = cuda
                .create(chunk.bytes)
                .with_context(|| format!("creating shared cache chunk for {}", plane.name))?;
            let plane_va = plane.va + chunk.offset;
            cuda.map_handle(handle, plane_va, chunk.bytes, 0)
                .with_context(|| format!("mapping shared KV chunk at {plane_va:#x}"))?;
            cuda.set_access(plane_va, chunk.bytes)?;
            if chunk.row_bytes > 0 {
                let row_va = continuation.va + chunk.row_offset;
                cuda.map_handle(handle, row_va, chunk.row_bytes, 0)
                    .with_context(|| format!("aliasing snapshot state at {row_va:#x}"))?;
                cuda.set_access(row_va, chunk.row_bytes)?;
            }
        }
        // Every mapped physical byte is cleared exactly once: execution rows
        // directly, and all KV pages through their plane mappings (never
        // through aliases). A plane lends only the pages the shared row can
        // name, so its chunk extent - not its declared size - is what exists to
        // clear.
        let mut covered = vec![0u64; planes.len()];
        for chunk in &shared.chunks {
            covered[chunk.plane] = covered[chunk.plane].max(chunk.offset + chunk.bytes);
        }
        if zero {
            boot.clear(
                cuda,
                continuation.va,
                shared.fixed_bytes,
                "dedicated execution state rows",
            )?;
            for (plane, entry) in planes.iter().enumerate() {
                boot.clear(cuda, entry.va, covered[plane], &entry.name)?;
            }
        }
        declared.pages = shared.pages;
        declared.vram_pages = shared.pages;
        declared.host_vmm_pages = 0;
        declared.bytes = shared
            .chunks
            .iter()
            .fold(shared.fixed_bytes, |n, c| n.saturating_add(c.bytes));
        let execution = state_rows.expect("shared layout has state rows").execution;
        declared.snapshot_row_lo = i64::try_from(execution).unwrap_or(i64::MAX);
        declared.snapshot_pages = shared.aliases;
        if let Some(range) = declared
            .ranges
            .iter_mut()
            .find(|(name, _, _)| name == "continuations")
        {
            range.2 = continuation.va + shared.row_end;
        }
        serve_out!(
            "[    OK    ] Cache.  {rank_prefix}{} snapshot rows alias KV pages; {} dedicated execution rows",
            declared.snapshot_pages.len(),
            execution
        );
    } else {
        let degree = crate::rank_group::installed().map_or(1, |world| world.degree());
        let raw_host_vmm_cfg = super::vmm_tier::HostVmmTierConfig::from_env_with_default_auto(
            host_vmm_ctx.allow_default_auto,
        )?;
        let auto_requested = raw_host_vmm_cfg.auto_budget;
        let host_vmm_cfg = raw_host_vmm_cfg.resolved_for_boot(
            degree,
            host_vmm_ctx.planned_engram_host_bytes,
            host_vmm_ctx.planned_overflow_host_bytes,
        );
        let mut two_tier_mapped = false;
        if auto_requested && !host_vmm_cfg.enabled() {
            serve_out!(
                "[    NOTE  ] Cache.  {rank_prefix}Host-NUMA VMM auto budget resolved to 0 GiB/rank \
                 (insufficient host RAM headroom); staying pure VRAM"
            );
        }
        if host_vmm_cfg.enabled() {
            match cuda.supports_host_numa_vmm() {
                Ok(true) => {
                    let numa_id = match cuda.host_numa_id() {
                        Ok(id) => id,
                        Err(err) => {
                            serve_err!(
                                "[  warn  ] Cache.  {rank_prefix}Host-NUMA id query failed ({err}); \
                                 using online NUMA node discovery / CU_MEM_LOCATION_TYPE_HOST"
                            );
                            None
                        }
                    };
                    let host_gran = cuda.host_numa_granularity(numa_id).map(|g| g as u64);
                    match host_gran {
                        Ok(host_gran) => {
                            let gran = alignment.max(host_gran).max(1);
                            let raw_vram_kv_budget = layout
                                .entries
                                .iter()
                                .filter(|e| e.maps && e.name != "continuations")
                                .fold(0u64, |acc, e| acc.saturating_add(e.size));
                            // Reserve owning-GPU MMU page-table headroom (`~2 MiB / GiB`
                            // of Host-NUMA VMM) out of the VRAM KV budget so mapping
                            // Host-NUMA VMM first never erodes `POST_GRAPH_FREE_MARGIN`.
                            // Size that holdback to the Host-NUMA bytes actually
                            // planned so an unreachable host budget does not hold
                            // hot KV pages back.
                            let pt_reach = super::layout::vmm_physical_page_reach(plan);
                            if let Some((tier_plan, mmu_pt_reserve)) =
                                super::vmm_tier::plan_two_tier_vmm_extension_with_mmu_pt_reserve(
                                    &layout.entries,
                                    raw_vram_kv_budget,
                                    pt_reach,
                                    host_vmm_cfg,
                                    gran,
                                )?
                            {
                                struct CudaVmmMapper<'a> {
                                    cuda: &'a ember_cuda::Cuda,
                                    boot: &'a mut BootClear,
                                    numa_id: Option<i32>,
                                }
                                impl super::vmm_tier::VmmTierMapper for CudaVmmMapper<'_> {
                                    fn map_vram_at(
                                        &mut self,
                                        va: u64,
                                        bytes: u64,
                                        label: &str,
                                    ) -> Result<u64> {
                                        self.cuda.map_at(va, bytes).with_context(|| {
                                            format!(
                                                "mapping VRAM tier {label} ({bytes} B) at {va:#x}"
                                            )
                                        })
                                    }
                                    fn map_host_numa_at(
                                        &mut self,
                                        va: u64,
                                        bytes: u64,
                                        label: &str,
                                    ) -> Result<u64> {
                                        self.cuda
                                            .map_host_numa_at(va, bytes, self.numa_id)
                                            .with_context(|| {
                                                format!(
                                                    "mapping Host-NUMA VMM tier {label} ({bytes} B, preferred_numa={:?}) at {va:#x}",
                                                    self.numa_id
                                                )
                                            })
                                    }
                                    fn rollback_segment(
                                        &mut self,
                                        va: u64,
                                        bytes: u64,
                                        handle: u64,
                                    ) {
                                        self.cuda.unmap_vmm_segment(va, bytes, handle);
                                    }
                                    fn clear_range(
                                        &mut self,
                                        va: u64,
                                        bytes: u64,
                                        label: &str,
                                    ) -> Result<()> {
                                        self.boot.clear(self.cuda, va, bytes, label)
                                    }
                                }
                                let mut mapper = CudaVmmMapper {
                                    cuda,
                                    boot,
                                    numa_id,
                                };
                                match super::vmm_tier::execute_two_tier_vmm_map(
                                    &tier_plan,
                                    &mut declared,
                                    zero,
                                    &mut mapper,
                                ) {
                                    Ok(()) => {
                                        // Map dedicated continuations only after two-tier KV
                                        // succeeds so a rollback falls through cleanly to the
                                        // pure-VRAM path without double-mapping continuations.
                                        for e in &layout.entries {
                                            if e.maps && e.name == "continuations" {
                                                cuda.map_at(e.va, e.size).with_context(|| {
                                                    format!(
                                                        "mapping {} ({} B) at {:#x}",
                                                        e.name, e.size, e.va
                                                    )
                                                })?;
                                                if zero {
                                                    boot.clear(cuda, e.va, e.size, &e.name)?;
                                                }
                                            }
                                        }
                                        const GIB: f64 = (1u64 << 30) as f64;
                                        let budget_mode = if auto_requested {
                                            format!(
                                                " [auto={:.2} GiB/rank]",
                                                host_vmm_cfg.host_budget_bytes as f64 / GIB
                                            )
                                        } else {
                                            String::new()
                                        };
                                        serve_out!(
                                            "[    OK    ] Cache.  {rank_prefix}two-tier VMM{budget_mode}: {} VRAM + {} Host-NUMA = {} pages \
                                             ({:.2} GiB VRAM [incl. {:.2} GiB pinned DSA index across {} plane(s), {:.0} MiB MMU PT headroom] + {:.2} GiB Host-NUMA across {} plane(s))",
                                            tier_plan.vram_pages,
                                            tier_plan.host_vmm_pages,
                                            tier_plan.total_pages,
                                            tier_plan.vram_bytes as f64 / GIB,
                                            tier_plan.pinned_index_vram_bytes as f64 / GIB,
                                            tier_plan.pinned_index_planes,
                                            mmu_pt_reserve as f64 / (1024.0 * 1024.0),
                                            tier_plan.host_vmm_bytes as f64 / GIB,
                                            tier_plan.host_spilled_planes,
                                        );
                                        two_tier_mapped = true;
                                    }
                                    Err(err) => {
                                        serve_err!(
                                            "[  warn  ] Cache.  {rank_prefix}Host-NUMA VMM mapping failed ({err:#}); \
                                             falling back cleanly to pure VRAM"
                                        );
                                    }
                                }
                            } else {
                                let kv_count = layout
                                    .entries
                                    .iter()
                                    .filter(|e| {
                                        e.maps && e.name != "continuations" && e.unit_bytes > 0
                                    })
                                    .count();
                                let min_reserved_pages = layout
                                    .entries
                                    .iter()
                                    .filter(|e| {
                                        e.maps && e.name != "continuations" && e.unit_bytes > 0
                                    })
                                    .map(|e| ((e.declared / gran) * gran) / e.unit_bytes)
                                    .min()
                                    .unwrap_or(0);
                                let mmu_pt_reserve = super::vmm_tier::host_vmm_mmu_pt_reserve_bytes(
                                    host_vmm_cfg.host_budget_bytes,
                                    gran,
                                );
                                serve_out!(
                                    "[    NOTE  ] Cache.  {rank_prefix}Host-NUMA VMM planner stayed pure VRAM \
                                     (host_budget={} MiB, raw_vram_kv={} MiB, mmu_pt_reserve={} MiB, \
                                     kv_planes={}, baseline_pages={}, max_reserved_pages={}, pt_reach={}, gran={} KiB)",
                                    host_vmm_cfg.host_budget_bytes / (1024 * 1024),
                                    raw_vram_kv_budget / (1024 * 1024),
                                    mmu_pt_reserve / (1024 * 1024),
                                    kv_count,
                                    declared.pages,
                                    min_reserved_pages,
                                    pt_reach,
                                    gran / 1024,
                                );
                            }
                        }
                        Err(err) => {
                            serve_err!(
                                "[  warn  ] Cache.  {rank_prefix}Host-NUMA VMM granularity query failed ({err}); \
                                 falling back cleanly to pure VRAM"
                            );
                        }
                    }
                }
                Ok(false) => {
                    serve_out!(
                        "[    NOTE  ] Cache.  {rank_prefix}Host-NUMA VMM requested ({} MiB) but device/driver \
                         does not advertise HOST_NUMA_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED; staying pure VRAM",
                        host_vmm_cfg.host_budget_bytes / (1024 * 1024)
                    );
                }
                Err(err) => {
                    serve_err!(
                        "[  warn  ] Cache.  {rank_prefix}Host-NUMA VMM capability probe failed ({err}); \
                         falling back to pure VRAM"
                    );
                }
            }
        }
        if !two_tier_mapped {
            for e in &layout.entries {
                if !e.maps {
                    continue;
                }
                cuda.map_at(e.va, e.size)
                    .with_context(|| format!("mapping {} ({} B) at {:#x}", e.name, e.size, e.va))?;
                if zero {
                    boot.clear(cuda, e.va, e.size, &e.name)?;
                }
            }
        }
        // Dedicated snapshot rows: `continuations` maps only the backed rows
        // (`min(pool_rows, execution + configured_snapshots)`), and
        // `memory_capacity[0]` advertises that exact count. An empty alias
        // range means `snapshot_alias_at` returns `None` (no KV page backs the
        // row), while the ring stays addressable by the prefix allocator.
        if let Some(rows) = state_rows.filter(|rows| !rows.aliased) {
            declared.snapshot_row_lo = i64::try_from(rows.execution).unwrap_or(i64::MAX);
            let ring = rows.rows.saturating_sub(rows.execution);
            declared.snapshot_pages =
                vec![u32::MAX..u32::MAX; usize::try_from(ring).unwrap_or(usize::MAX)];
            if ring == 0 {
                serve_out!(
                    "[    OK    ] Cache.  {rank_prefix}{} dedicated execution rows (0..={}); 0 snapshot rows",
                    rows.execution,
                    rows.execution.saturating_sub(1)
                );
            } else {
                serve_out!(
                    "[    OK    ] Cache.  {rank_prefix}{} snapshot rows use dedicated state ({}..={}); no KV aliases",
                    declared.snapshot_pages.len(),
                    rows.execution,
                    rows.rows.saturating_sub(1)
                );
            }
        }
    }
    declared.limit_kv_planes();
    Ok(declared)
}

/// Entries in one `page_tables` row: `shape.last()` when declared, else the
/// whole byte capacity as int32. `[4, 1024]` must yield 1024, not 4096.
#[inline]
fn page_table_entries_for(shape: &[u64], capacity: u64) -> usize {
    shape
        .last()
        .copied()
        .filter(|n| *n > 0)
        .map_or(usize::try_from(capacity / 4).unwrap_or(usize::MAX), |n| {
            usize::try_from(n).unwrap_or(usize::MAX)
        })
}

#[cfg(test)]
pub(crate) fn page_table_entries(buffer: &ember_core::plan::BufferBinding) -> usize {
    page_table_entries_for(&buffer.shape, buffer.capacity)
}

/// The device operations a strict reuse clear needs.
///
/// `clear_kv_page_ids`/`clear_kv_page_span` used to name `ember_cuda::Cuda`
/// directly, so no CPU test could observe the bytes a clear writes. This narrow
/// seam keeps the bound checks and the geometry expansion in one place and lets a
/// test substitute an in-memory buffer; fencing stays a caller operation.
pub(crate) trait KvClearDevice {
    fn clear_bytes(&self, va: u64, len: usize) -> Result<()>;
    fn fence_stream(&self, stream: u64) -> Result<()>;

    /// Whether this device supports stream-ordered asynchronous clears via
    /// [`Self::clear_bytes_on`] (`cuMemsetD8Async`).
    ///
    /// When `true`, clears queued on the serving stream are strictly FIFO
    /// ordered after prior launches and before subsequent launches on that
    /// stream, eliminating pre-clear drains and legacy default-stream (`0`)
    /// fences.
    fn supports_async_clear(&self) -> bool {
        false
    }

    /// Enqueue an asynchronous byte zero on `stream`. Implementations that do
    /// not override [`Self::supports_async_clear`] fall back to
    /// [`Self::clear_bytes`].
    fn clear_bytes_on(&self, _stream: u64, va: u64, len: usize) -> Result<()> {
        self.clear_bytes(va, len)
    }
}

impl KvClearDevice for ember_cuda::Cuda {
    fn clear_bytes(&self, va: u64, len: usize) -> Result<()> {
        self.memset_d8(va, 0, len)
    }

    fn fence_stream(&self, stream: u64) -> Result<()> {
        self.stream_sync(stream)
    }

    fn supports_async_clear(&self) -> bool {
        true
    }

    fn clear_bytes_on(&self, stream: u64, va: u64, len: usize) -> Result<()> {
        self.memset_d8_async(stream, va, 0, len)
    }
}

/// A `Session` holds its device as `Rc<Cuda>`, and callers pass that handle
/// straight through; forwarding keeps the seam usable without an explicit
/// dereference at every call site.
impl KvClearDevice for std::rc::Rc<ember_cuda::Cuda> {
    fn clear_bytes(&self, va: u64, len: usize) -> Result<()> {
        (**self).clear_bytes(va, len)
    }

    fn fence_stream(&self, stream: u64) -> Result<()> {
        (**self).fence_stream(stream)
    }

    fn supports_async_clear(&self) -> bool {
        (**self).supports_async_clear()
    }

    fn clear_bytes_on(&self, stream: u64, va: u64, len: usize) -> Result<()> {
        (**self).clear_bytes_on(stream, va, len)
    }
}

/// Clear the KV bytes behind a set of physical page ids over any device that
/// can zero a byte range.
///
/// Called only under `--kv-hygiene strict`, and only for pages a new owner is
/// about to write. `planes` is the mapped geometry (`Declared::kv_planes`), so a
/// page id is expanded through **every** plane that backs it: clearing one plane
/// would leave the same id's K or V partner holding the previous request.
///
/// A page id past a plane's backing is an error, not a skip: staging must not
/// change owner on bytes the mapping does not have.
pub(crate) fn clear_kv_page_ids_with<D: KvClearDevice + ?Sized>(
    device: &D,
    planes: &[KvPlane],
    ids: &[i32],
) -> Result<u64> {
    clear_kv_page_ids_impl(device, None, planes, ids)
}

/// Stream-ordered async variant of [`clear_kv_page_ids_with`].
pub(crate) fn clear_kv_page_ids_on_with<D: KvClearDevice + ?Sized>(
    device: &D,
    stream: u64,
    planes: &[KvPlane],
    ids: &[i32],
) -> Result<u64> {
    clear_kv_page_ids_impl(device, Some(stream), planes, ids)
}

#[inline]
fn dispatch_clear<D: KvClearDevice + ?Sized>(
    device: &D,
    stream: Option<u64>,
    va: u64,
    len: usize,
) -> Result<()> {
    match stream {
        Some(s) => device.clear_bytes_on(s, va, len),
        None => device.clear_bytes(va, len),
    }
}

fn emit_plane_runs<D: KvClearDevice + ?Sized>(
    device: &D,
    stream: Option<u64>,
    planes: &[KvPlane],
    runs: &[(u64, u64)],
) -> Result<()> {
    for plane in planes {
        let page_bytes = usize::try_from(plane.page_bytes)
            .with_context(|| format!("page width {} does not fit usize", plane.page_bytes))?;
        let max_pages_per_call = if page_bytes == 0 {
            u64::MAX
        } else {
            (usize::MAX / page_bytes).max(1) as u64
        };
        for &(start, count) in runs {
            let mut offset = 0u64;
            while offset < count {
                let chunk = (count - offset).min(max_pages_per_call);
                let chunk_start = start + offset;
                let mut at = plane
                    .va
                    .checked_add(chunk_start.saturating_mul(plane.page_bytes))
                    .ok_or_else(|| anyhow::anyhow!("strict KV clear address overflows"))?;
                let mut rem = (chunk as usize) * page_bytes;
                let clear_context = || {
                    if chunk == 1 {
                        format!(
                            "clearing KV page {chunk_start} in the plane at {:#x}",
                            plane.va
                        )
                    } else {
                        format!(
                            "clearing KV pages {chunk_start}..{} in the plane at {:#x}",
                            chunk_start + chunk,
                            plane.va
                        )
                    }
                };
                if rem == 0 {
                    dispatch_clear(device, stream, at, 0).with_context(clear_context)?;
                } else {
                    while rem > 0 {
                        let seg_rem = usize::try_from(plane.segment_remaining_bytes(at))
                            .unwrap_or(usize::MAX)
                            .max(1);
                        let piece = rem.min(seg_rem);
                        dispatch_clear(device, stream, at, piece).with_context(clear_context)?;
                        rem -= piece;
                        if rem > 0 {
                            at = at.checked_add(piece as u64).ok_or_else(|| {
                                anyhow::anyhow!("strict KV clear address overflows")
                            })?;
                        }
                    }
                }
                offset += chunk;
            }
        }
    }
    Ok(())
}

fn clear_kv_page_ids_impl<D: KvClearDevice + ?Sized>(
    device: &D,
    stream: Option<u64>,
    planes: &[KvPlane],
    ids: &[i32],
) -> Result<u64> {
    if ids.is_empty() || planes.is_empty() {
        return Ok(0);
    }
    let first = u64::try_from(ids[0])
        .with_context(|| format!("a strict KV clear names negative page {}", ids[0]))?;
    let mut prev = first;
    let mut sorted_strict = true;
    for &raw in &ids[1..] {
        let id = u64::try_from(raw)
            .with_context(|| format!("a strict KV clear names negative page {raw}"))?;
        if id <= prev {
            sorted_strict = false;
        }
        prev = id;
    }
    // Zero-allocation fast path when `ids` is already strictly ascending and
    // forms a single contiguous run `[first, first + len)`.
    let count = ids.len() as u64;
    if sorted_strict && prev - first + 1 == count {
        for plane in planes {
            if prev >= plane.pages {
                let first_bad = plane.pages.max(first);
                anyhow::bail!(
                    "strict KV clear names page {first_bad}, but the plane at {:#x} backs {} page(s)",
                    plane.va,
                    plane.pages
                );
            }
            let _ = usize::try_from(plane.page_bytes)
                .with_context(|| format!("page width {} does not fit usize", plane.page_bytes))?;
            plane
                .va
                .checked_add(prev.saturating_mul(plane.page_bytes))
                .ok_or_else(|| anyhow::anyhow!("strict KV clear address overflows"))?;
        }
        emit_plane_runs(device, stream, planes, &[(first, count)])?;
        return Ok(count);
    }

    let mut unique = Vec::with_capacity(ids.len());
    for &id in ids {
        unique.push(id as u64);
    }
    if !sorted_strict {
        unique.sort_unstable();
        unique.dedup();
    }
    let total_unique = unique.len() as u64;
    let max_id = *unique.last().expect("non-empty unique page ids");
    // Validate every plane before issuing any device memset so an out-of-bounds
    // id or address overflow can never leave a half-cleared plane.
    for plane in planes {
        if max_id >= plane.pages {
            let first_bad = unique[unique.partition_point(|&id| id < plane.pages)];
            anyhow::bail!(
                "strict KV clear names page {first_bad}, but the plane at {:#x} backs {} page(s)",
                plane.va,
                plane.pages
            );
        }
        let _ = usize::try_from(plane.page_bytes)
            .with_context(|| format!("page width {} does not fit usize", plane.page_bytes))?;
        plane
            .va
            .checked_add(max_id.saturating_mul(plane.page_bytes))
            .ok_or_else(|| anyhow::anyhow!("strict KV clear address overflows"))?;
    }
    // Coalesce sorted unique page ids into maximal contiguous runs `[start, start + count)`
    // once across all planes, reducing P * N per-page driver memsets to P * runs.
    const STACK_RUNS: usize = 32;
    let mut stack_runs = [(0u64, 0u64); STACK_RUNS];
    let mut stack_len = 0usize;
    let mut heap_runs: Vec<(u64, u64)> = Vec::new();
    let mut push_run = |run: (u64, u64)| {
        if heap_runs.is_empty() && stack_len < STACK_RUNS {
            stack_runs[stack_len] = run;
            stack_len += 1;
        } else {
            if heap_runs.is_empty() {
                heap_runs.reserve(STACK_RUNS * 2);
                heap_runs.extend_from_slice(&stack_runs[..stack_len]);
            }
            heap_runs.push(run);
        }
    };
    let mut run_start = unique[0];
    let mut run_len = 1u64;
    for &id in &unique[1..] {
        if id == run_start + run_len {
            run_len += 1;
        } else {
            push_run((run_start, run_len));
            run_start = id;
            run_len = 1;
        }
    }
    push_run((run_start, run_len));
    let runs: &[(u64, u64)] = if heap_runs.is_empty() {
        &stack_runs[..stack_len]
    } else {
        &heap_runs
    };
    emit_plane_runs(device, stream, planes, runs)?;
    Ok(total_unique)
}

/// Clear a contiguous span of physical page ids on any device that can zero a
/// byte range.
///
/// The common case: a fresh request owns `first..first + pages` in every plane,
/// so the whole span is one memset per plane. A span past a plane's backing is
/// refused before any byte is written.
pub(crate) fn clear_kv_page_span_with<D: KvClearDevice + ?Sized>(
    device: &D,
    planes: &[KvPlane],
    first: u64,
    pages: u64,
) -> Result<u64> {
    clear_kv_page_span_impl(device, None, planes, first, pages)
}

/// Stream-ordered async variant of [`clear_kv_page_span_with`].
pub(crate) fn clear_kv_page_span_on_with<D: KvClearDevice + ?Sized>(
    device: &D,
    stream: u64,
    planes: &[KvPlane],
    first: u64,
    pages: u64,
) -> Result<u64> {
    clear_kv_page_span_impl(device, Some(stream), planes, first, pages)
}

fn clear_kv_page_span_impl<D: KvClearDevice + ?Sized>(
    device: &D,
    stream: Option<u64>,
    planes: &[KvPlane],
    first: u64,
    pages: u64,
) -> Result<u64> {
    if pages == 0 || planes.is_empty() {
        return Ok(0);
    }
    let end = first
        .checked_add(pages)
        .ok_or_else(|| anyhow::anyhow!("strict KV clear span overflows"))?;
    // Validate every plane before issuing any device memset so an out-of-bounds
    // or overflowing later plane can never leave an earlier plane half-cleared.
    for plane in planes {
        if end > plane.pages {
            anyhow::bail!(
                "strict KV clear names pages {first}..{end}, but the plane at {:#x} backs {}",
                plane.va,
                plane.pages
            );
        }
        plane
            .va
            .checked_add(
                first
                    .checked_mul(plane.page_bytes)
                    .ok_or_else(|| anyhow::anyhow!("strict KV clear address overflows"))?,
            )
            .ok_or_else(|| anyhow::anyhow!("strict KV clear address overflows"))?;
        pages
            .checked_mul(plane.page_bytes)
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| anyhow::anyhow!("strict KV clear length overflows usize"))?;
    }
    emit_plane_runs(device, stream, planes, &[(first, pages)])?;
    Ok(pages)
}

/// Reinterpret a slice of `i32` as its exact little-endian byte image on
/// little-endian hosts without allocation or element-by-element copying.
#[cfg(target_endian = "little")]
#[inline]
fn i32_slice_as_le_bytes(values: &[i32]) -> &[u8] {
    // SAFETY: `i32` has no padding bytes and `u8` has alignment 1; on a
    // little-endian target `values` already holds its exact little-endian byte
    // representation, and `std::mem::size_of_val(values) <= isize::MAX` because
    // `values` is a valid Rust slice.
    unsafe {
        std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), std::mem::size_of_val(values))
    }
}

/// Stage a request's whole page table: `pages` from page 0, `-1` past its end.
///
/// The publisher's own runtime fills the row for the entire request, because the KV
/// write indexes it by `position / page_tokens` from the first prefill through the last
/// decode step. A row that carries only one launch's pages aliases every later page onto
/// page 0 - which is silent corruption for a prompt longer than one chunk.
pub(crate) fn write_page_table(s: &mut Session, pages: &[i32]) -> Result<()> {
    if !s.staging.scheduler_buffers.contains_key("page_tables") {
        return Ok(());
    }
    let Some((dev, off)) = ember_core::RequestFrame::address(&s.dir, "page_tables") else {
        return Ok(());
    };
    let Some(&(alloc_va, alloc_size)) = s.staging.allocs.get(&dev) else {
        anyhow::bail!("unknown allocation {dev} for page_tables");
    };
    let Some(buffer) = s.staging.plan_buffers.get("page_tables") else {
        return Ok(());
    };
    // `capacity` is bytes and a package may declare several rows (one per
    // request slot): `[4, 1024]` is four rows of 1024 int32 entries, not one
    // row of 4096. Writing `capacity / 4` entries staged lane 0's pages over
    // every lane's row, so a batched decode read lane 0's cache for all four
    // requests. The row width is `shape.last()`; capacity is the fallback for a
    // package whose shape is absent. This writes row 0 only.
    let entries = page_table_entries_for(&buffer.shape, buffer.capacity);
    let nbytes = entries
        .checked_mul(4)
        .ok_or_else(|| anyhow::anyhow!("page_tables row of {entries} entries overflows usize"))?;
    if nbytes as u64 > buffer.capacity {
        anyhow::bail!(
            "page_tables declares {entries} entries per row ({nbytes} B) but the signed buffer \
             capacity is {} B",
            buffer.capacity
        );
    }
    let end = off
        .checked_add(nbytes as u64)
        .ok_or_else(|| anyhow::anyhow!("page_tables staging offset overflows u64"))?;
    if end > alloc_size {
        anyhow::bail!(
            "page_tables row at {off:#x} (+{nbytes} B) exceeds allocation {dev} ({alloc_size} B)"
        );
    }
    let dst = alloc_va
        .checked_add(off)
        .ok_or_else(|| anyhow::anyhow!("page_tables destination overflows u64"))?;
    #[cfg(target_endian = "little")]
    if pages.len() >= entries {
        s.cuda
            .copy_htod(dst, i32_slice_as_le_bytes(&pages[..entries]))
            .with_context(|| {
                format!(
                    "staging page_tables ({} pages of {entries})",
                    pages.len().min(entries)
                )
            })?;
        return Ok(());
    }
    let bytes = page_table_row_bytes(pages, entries);
    s.cuda.copy_htod(dst, &bytes).with_context(|| {
        format!(
            "staging page_tables ({} pages of {entries})",
            pages.len().min(entries)
        )
    })?;
    Ok(())
}

/// Resolve the device VA and entry count for one request row of `page_tables`
/// without issuing a synchronous legacy stream-0 copy.
///
/// Returns `Ok(None)` when `pages` is empty or the package declares no
/// `page_tables` scheduler buffer. Otherwise validates that row `slot` fits
/// inside the declared `page_tables` capacity and returns `Ok(Some((va, entries)))`
/// so the caller can pack and submit the row asynchronously on `self.stream`.
pub(crate) fn page_table_row_target(
    s: &Session,
    slot: usize,
    pages: &[i32],
) -> Result<Option<(u64, usize)>> {
    if pages.is_empty() {
        return Ok(None);
    }
    let Some(sched) = s.staging.scheduler_buffers.get("page_tables") else {
        return Ok(None);
    };
    let base_va = match &sched.base_va {
        Ok(va) => *va,
        Err(dev) => anyhow::bail!("unknown allocation {dev} for page_tables"),
    };
    let Some(buffer) = s.staging.plan_buffers.get("page_tables") else {
        return Ok(None);
    };
    let entries = buffer
        .shape
        .get(1)
        .copied()
        .map_or(buffer.capacity as usize / 4, |row| row as usize);
    let at = slot.saturating_mul(entries).saturating_mul(4);
    let bytes_len = entries.saturating_mul(4);
    if entries == 0 || at.saturating_add(bytes_len) > buffer.capacity as usize {
        anyhow::bail!(
            "page_tables row {slot} ({entries} entries) is outside the declared {} B",
            buffer.capacity
        );
    }
    Ok(Some((base_va + at as u64, entries)))
}

/// Write the little-endian byte image of one page-table row (`pages` from entry
/// 0 and `-1i32` / `0xFF` bytes past its end) directly into `dst` (which must
/// have length `entries * 4`), avoiding any intermediate heap allocation.
pub(crate) fn fill_page_table_row_bytes(pages: &[i32], entries: usize, dst: &mut [u8]) {
    let total = entries * 4;
    debug_assert_eq!(dst.len(), total);
    let take = pages.len().min(entries);
    let prefix_bytes = take * 4;
    #[cfg(target_endian = "little")]
    {
        if take > 0 {
            dst[..prefix_bytes].copy_from_slice(i32_slice_as_le_bytes(&pages[..take]));
        }
    }
    #[cfg(not(target_endian = "little"))]
    {
        for (chunk, &value) in dst[..prefix_bytes].chunks_exact_mut(4).zip(&pages[..take]) {
            chunk.copy_from_slice(&value.to_le_bytes());
        }
    }
    dst[prefix_bytes..total].fill(0xFF);
}

/// Write bytes `[byte_lo .. byte_lo + dst.len())` of one padded page-table row
/// (`pages` from entry 0, `-1i32` / `0xFF` bytes past its end up to
/// `entries * 4`) directly into `dst`, avoiding any full-row staging copy when
/// only a prefix or interior delta differs from device memory.
pub(crate) fn fill_page_table_row_subrange(
    pages: &[i32],
    entries: usize,
    byte_lo: usize,
    dst: &mut [u8],
) {
    let total = entries * 4;
    let byte_hi = byte_lo + dst.len();
    debug_assert!(byte_hi <= total);
    if dst.is_empty() {
        return;
    }
    let take = pages.len().min(entries);
    let prefix_bytes = take * 4;
    let active_hi = byte_hi.min(prefix_bytes);
    if byte_lo < active_hi {
        let active_len = active_hi - byte_lo;
        #[cfg(target_endian = "little")]
        {
            let src = i32_slice_as_le_bytes(&pages[..take]);
            dst[..active_len].copy_from_slice(&src[byte_lo..active_hi]);
        }
        #[cfg(not(target_endian = "little"))]
        {
            let mut out_pos = 0usize;
            let mut cur = byte_lo;
            while cur < active_hi {
                let word = pages[cur / 4].to_le_bytes();
                let in_word = cur % 4;
                let copy = (4 - in_word).min(active_hi - cur);
                dst[out_pos..out_pos + copy].copy_from_slice(&word[in_word..in_word + copy]);
                out_pos += copy;
                cur += copy;
            }
        }
        if active_len < dst.len() {
            dst[active_len..].fill(0xFF);
        }
    } else {
        dst.fill(0xFF);
    }
}

/// Little-endian byte image of one page-table row: `pages` from entry 0 and
/// `-1i32` (`0xFF` bytes) past its end, built in one allocation without an
/// intermediate `Vec<i32>` or double-writing the prefix bytes.
#[must_use]
pub(crate) fn page_table_row_bytes(pages: &[i32], entries: usize) -> Vec<u8> {
    let total = entries * 4;
    let take = pages.len().min(entries);
    let mut bytes = Vec::with_capacity(total);
    #[cfg(target_endian = "little")]
    {
        if take > 0 {
            bytes.extend_from_slice(i32_slice_as_le_bytes(&pages[..take]));
        }
    }
    #[cfg(not(target_endian = "little"))]
    {
        for &value in &pages[..take] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
    bytes.resize(total, 0xFF);
    bytes
}

/// The row a request's page table carries: its pages from 0, `-1` past the end.
///
/// `-1` is the package's "no page" sentinel, so a table longer than the request reads as
/// unowned rather than as page 0. Truncating to the row is deliberate: a prompt longer
/// than the row cannot be served from one request, and silently dropping the tail would
/// alias those tokens onto whatever the neighbouring entries held.
#[cfg(test)]
#[must_use]
pub(crate) fn page_table_row(pages: &[i32], entries: usize) -> Vec<i32> {
    let mut row = vec![-1i32; entries];
    let take = pages.len().min(entries);
    row[..take].copy_from_slice(&pages[..take]);
    row
}

/// Write an int32 buffer the graphs never bind (`row_slot_ids` is one: the schedule
/// table the maintenance kernel reads to learn which request row names which slot).
pub(crate) fn write_buffer_i32s(s: &mut Session, name: &str, values: &[i32]) -> Result<()> {
    let va = s.staging.scheduler_va(name)?;
    #[cfg(target_endian = "little")]
    {
        s.cuda.copy_htod(va, i32_slice_as_le_bytes(values))?;
    }
    #[cfg(not(target_endian = "little"))]
    {
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for v in values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        s.cuda.copy_htod(va, &bytes)?;
    }
    Ok(())
}

/// Write int32 words at `<buffer>+<offset>`: the diagnostic for a package that
/// carries runtime state outside its scheduler table. `EMBER_STATE_WRITE` takes
/// comma-separated `buffer+offset=value` triples, e.g.
/// `state_num_ops+512=1,memory_capacity+1024=1`.
pub(crate) fn apply_state_writes(s: &mut Session) -> Result<()> {
    static SPEC: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    let Some(spec) = SPEC
        .get_or_init(|| std::env::var("EMBER_STATE_WRITE").ok())
        .as_deref()
    else {
        return Ok(());
    };
    for part in spec.split(',').filter(|p| !p.trim().is_empty()) {
        let (target, value) = part.split_once('=').ok_or_else(|| {
            anyhow::anyhow!("EMBER_STATE_WRITE: {part} is not buffer+offset=value")
        })?;
        let (buffer, offset) = match target.split_once('+') {
            Some((b, o)) => {
                let o = o.trim();
                let parsed = match o.strip_prefix("0x") {
                    Some(hex) => u64::from_str_radix(hex, 16)?,
                    None => o.parse::<u64>()?,
                };
                (b.trim(), parsed)
            }
            None => (target.trim(), 0),
        };
        let value: i32 = value.trim().parse()?;
        // A buffer name resolves through the manifest; a name like `device-186` addresses
        // the allocation itself, which is how a package's own runtime blob is reached.
        let base_va = match s.staging.scheduler_va(buffer) {
            Ok(va) => va,
            Err(_) if buffer.starts_with("device-") => s
                .staging
                .allocation_va(buffer)
                .ok_or_else(|| anyhow::anyhow!("EMBER_STATE_WRITE: unknown allocation {buffer}"))?,
            Err(err) => anyhow::bail!("EMBER_STATE_WRITE: {err}"),
        };
        s.cuda.copy_htod(base_va + offset, &value.to_le_bytes())?;
    }
    Ok(())
}

/// Write an int64 buffer the graphs never bind: the runtime's own words about the
/// package, which a staged request never touches (`memory_capacity` is one).
pub(crate) fn write_buffer_i64s(s: &mut Session, name: &str, values: &[i64]) -> Result<()> {
    let va = s.staging.scheduler_va(name)?;
    let mut bytes = Vec::with_capacity(values.len() * 8);
    for v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    s.cuda.copy_htod(va, &bytes)?;
    Ok(())
}

#[cfg(test)]
mod dedicated_continuation_tests {
    use super::*;
    use ember_core::plan::{Allocation, BufferBinding, LoadPlan};

    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;
    const ALIGN: u64 = 2 * MIB;
    const ROW: u64 = 3_043_840;
    const POOL_ROWS: u64 = 577;
    const FULL_STATE: u64 = POOL_ROWS * ROW;

    fn dsv41_wide_plan() -> LoadPlan {
        let widths = [
            18_432u64, 4_352, 18_432, 4_352, 18_432, 4_352, 36_864, 8_704,
        ];
        let declared_pages = 895_973u64;
        let mut allocations = Vec::new();
        let mut buffers = Vec::new();
        for (i, width) in widths.iter().enumerate() {
            let name = format!("kv-{i}");
            allocations.push(Allocation {
                name: name.clone(),
                va: 0x1000 + i as u64 * 0x200000,
                size: 0,
                declared: ALIGN,
                storage: String::new(),
                extents: 0,
                stored: 0,
                arena: 0,
                memory: ember_core::Memory::Device,
            });
            buffers.push(BufferBinding {
                name: format!("cache.{i}"),
                capacity: declared_pages * width,
                dtype: "u8".to_string(),
                shape: vec![declared_pages, *width],
                device: None,
                offset: None,
                arena_selector: Some(name),
            });
        }
        allocations.push(Allocation {
            name: "continuations".to_string(),
            va: 0x9_0000_0000,
            size: 0,
            declared: ALIGN,
            storage: String::new(),
            extents: 0,
            stored: 0,
            arena: 0,
            memory: ember_core::Memory::Device,
        });
        buffers.push(BufferBinding {
            name: "state_pool".to_string(),
            capacity: FULL_STATE,
            dtype: "u8".to_string(),
            shape: vec![POOL_ROWS, ROW],
            device: None,
            offset: None,
            arena_selector: None,
        });
        buffers.push(BufferBinding {
            name: "page_tables".to_string(),
            capacity: 64 * 8_192 * 4,
            dtype: "int32".to_string(),
            shape: vec![64, 8_192],
            device: None,
            offset: None,
            arena_selector: None,
        });
        LoadPlan {
            reservations: Vec::new(),
            allocations,
            model_bytes: 0,
            stored_bytes: 0,
            modules: 0,
            kernels: 0,
            graphs: 0,
            concurrency: 64,
            state_pool_bytes: FULL_STATE,
            scheduler_buffers: buffers.len(),
            buffers,
            violations: Vec::new(),
            notes: Vec::new(),
        }
    }

    #[test]
    fn dedicated_continuation_sizing_backs_only_needed_rows_and_expands_kv_planes() {
        let p = dsv41_wide_plan();
        let page_bytes = 113_920u64;
        // Anchor the clamp at 88,250 baseline KV pages while retaining the full
        // 2 GiB plane margin; using `reserved_pool_bytes_with_state` makes the
        // incremental delta test invariant to whether the snapshot-pool double
        // charge has already been fixed.
        let base_reserve = reserved_pool_bytes_with_state(&p, FULL_STATE);
        let chosen = 88_250u64 * page_bytes + base_reserve;
        let free = chosen + PLANE_FREE_MARGIN;
        let (base_cap, _) =
            capped_plane_bytes_with_state(&p, 2 * GIB, 0, Some(free), FULL_STATE).unwrap();
        let base_layout = declared_plane_layout(&p, base_cap);
        assert_eq!(base_layout.declared.pages, 88_250);

        // Verify the exact backed rows, 2 MiB-aligned continuation mapping,
        // range/byte shrinking, and KV page gains across wide/unified shapes.
        let cases = [
            // (execution, configured_snapshots, expected_rows, expected_aligned_bytes, expected_kv_pages_delta)
            (65u64, 0u64, 65u64, 199_229_440u64, 13_668u64),
            (65, 32, 97, 295_698_432, 12_821),
            (65, 65, 130, 396_361_728, 11_937),
            (129, 32, 161, 490_733_568, 11_109),
            (65, 512, 577, FULL_STATE, 0),
            // Requests beyond `pool_rows` clip to `pool_rows` (`min(pool_rows, ...)`).
            (65, 1024, 577, FULL_STATE, 0),
        ];

        for (execution, snapshots, expected_rows, expected_bytes, expected_delta) in cases {
            let sr = Some(StateRows {
                execution,
                rows: execution + snapshots,
                aliased: false,
            });
            let geom = Some(state_pool_geometry(&p, execution).unwrap());
            let (backed_rows, backed_bytes) = dedicated_continuation_sizing(&p, sr, geom, ALIGN)
                .unwrap()
                .expect("dedicated runtime-sized continuations");
            assert_eq!(
                backed_rows, expected_rows,
                "exec={execution} snap={snapshots}"
            );
            assert_eq!(
                backed_bytes, expected_bytes,
                "exec={execution} snap={snapshots}"
            );
            assert!(backed_bytes >= backed_rows * ROW);
            assert!(backed_bytes <= FULL_STATE);

            let (cap, clamp) =
                capped_plane_bytes_with_state(&p, 2 * GIB, 0, Some(free), backed_bytes).unwrap();
            assert_eq!(clamp.map(|(c, _)| c), Some(chosen));
            let mut layout = declared_plane_layout(&p, cap);
            shrink_dedicated_continuations(&mut layout, backed_bytes);

            let cont = layout
                .entries
                .iter()
                .find(|e| e.name == "continuations")
                .unwrap();
            assert_eq!(cont.size, backed_bytes);
            assert_eq!(
                layout
                    .declared
                    .ranges
                    .iter()
                    .find(|(n, _, _)| n == "continuations"),
                Some(&("continuations".to_string(), cont.va, cont.va + backed_bytes))
            );
            assert_eq!(dedicated_state_bytes(&p, &layout) / ROW, backed_rows);
            assert_eq!(
                layout.declared.pages - base_layout.declared.pages,
                expected_delta,
                "exec={execution} snap={snapshots}"
            );
        }
    }

    #[test]
    fn dedicated_continuation_sizing_skips_aliased_and_preloaded_pools() {
        let mut p = dsv41_wide_plan();
        let geom = Some(state_pool_geometry(&p, 65).unwrap());

        // Aliased shared layouts are sized by `shared_cache_layout`, not here.
        let aliased = Some(StateRows {
            execution: 65,
            rows: 97,
            aliased: true,
        });
        assert_eq!(
            dedicated_continuation_sizing(&p, aliased, geom, ALIGN).unwrap(),
            None
        );
        assert_eq!(
            dedicated_continuation_sizing(&p, None, None, ALIGN).unwrap(),
            None
        );

        // Preloaded `continuations` (`size > 0`) keeps its preloaded extent.
        p.allocations
            .iter_mut()
            .find(|a| a.name == "continuations")
            .unwrap()
            .size = FULL_STATE;
        let dedicated = Some(StateRows {
            execution: 65,
            rows: 97,
            aliased: false,
        });
        assert_eq!(
            dedicated_continuation_sizing(&p, dedicated, geom, ALIGN).unwrap(),
            None
        );
    }
}
