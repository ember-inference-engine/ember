//! KV plane, state-pool and cache layout arithmetic.
use super::*;
/// CUDA driver attribute id for `CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES`.
pub(crate) const CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: u32 = 8;

/// Apply every signed `Function.attributes` pair through `apply_row`, also
/// passing each catalog row's index so callers can seed [`KernelMetaCache`]
/// directly during the boot attribute walk.
///
/// The official loader walks each function's pairs once, after the cubin load
/// and before any graph (`helios/src/runtime_package/mod.rs:744-749`). Keeping
/// the walk separate from the CUDA call lets a CPU test pin the exact
/// `(module, function, id, value)` set a package asks for.
///
/// The callback receives a whole row so the caller can resolve its function
/// once and apply every pair to that handle: the previous per-pair callback
/// re-resolved the function for each attribute.
pub(crate) fn apply_catalog_attributes_indexed<'a, F>(
    catalog: &'a [ember_core::CatalogRow],
    mut apply_row: F,
) -> Result<usize>
where
    F: FnMut(
        usize,
        &'a ember_core::CatalogRow,
        &'a [ember_core::manifest::Attribute],
    ) -> Result<usize>,
{
    let mut applied = 0usize;
    for (cat_idx, row) in catalog.iter().enumerate() {
        if row.attrs.is_empty() {
            continue;
        }
        applied += apply_row(cat_idx, row, &row.attrs)?;
    }
    Ok(applied)
}

/// Apply every signed `Function.attributes` pair through `apply_row`.
#[cfg(test)]
pub(crate) fn apply_catalog_attributes<F>(
    catalog: &[ember_core::CatalogRow],
    mut apply_row: F,
) -> Result<usize>
where
    F: FnMut(&ember_core::CatalogRow, &[ember_core::manifest::Attribute]) -> Result<usize>,
{
    apply_catalog_attributes_indexed(catalog, |_cat_idx, row, attrs| apply_row(row, attrs))
}

/// Compare a signed catalog row's parameter widths with the loaded cubin.
///
/// The official loader requires `cuFuncGetParamInfo(i).size` to equal the
/// signed `parameter_sizes[i]` for every declared parameter, and a failing
/// probe at index `len` to prove the cubin declares no more
/// (`helios/src/runtime_package/mod.rs:717-741`). A mismatch becomes a typed
/// refusal here instead of an illegal access on the first launch.
pub(crate) fn check_kernel_abi(
    signed: &[u32],
    widths: &[usize],
    module: &str,
    function: &str,
    has_extra: impl FnOnce(usize) -> Result<bool>,
) -> Result<()> {
    for (index, expected) in signed.iter().enumerate() {
        let Some(&size) = widths.get(index) else {
            return Err(ember_core::Error::Unsupported {
                feature: "kernel-abi",
                detail: format!(
                    "{module} {function}: the cubin declares no parameter {index}, but the \
                     signed catalog declares {} parameter(s)",
                    signed.len()
                ),
            }
            .into());
        };
        if size != *expected as usize {
            return Err(ember_core::Error::Unsupported {
                feature: "kernel-abi",
                detail: format!(
                    "{module} {function}: parameter {index} is {size} B in the cubin and {} B \
                     in the signed catalog",
                    *expected
                ),
            }
            .into());
        }
    }
    if widths.len() > signed.len() || has_extra(signed.len())? {
        return Err(ember_core::Error::Unsupported {
            feature: "kernel-abi",
            detail: format!(
                "{module} {function}: the cubin declares more than the {} parameter(s) the \
                 signed catalog lists",
                signed.len()
            ),
        }
        .into());
    }
    Ok(())
}

/// Build and instantiate one of the publisher's graphs on the loaded session.
///
/// Edges index **records**, not kernel nodes: bind and meta records occupy slots
/// in the same index space (max edge index 1688 == 1595 + 90 + 5 - 1). A builder
/// that assumed node indices would silently drop those 99 edges, so every record
/// gets a graph node and the edge loop resolves through the record table.
/// Map the cache planes and install the publisher's patch records.
///
/// The cache is not in the package: the runtime maps the planes the publisher
/// maps and then writes the patch records it left behind, so the kernels find
/// their cache. Shared by `infer` and `serve`.
/// Whether a package's cache planes sit on the publisher's gb202 layout.
///
/// The reference package names its planes starting at `cache::FIRST_BLOCK` with
/// `cache::BLOCK_STRIDE` between them, because that is where the runtime it was
/// captured from put them. A package that sizes its own cache places them wherever
/// its packer chose (the store's qwen3-0.6b starts at the snapshot base), and then
/// its own declarations are the whole truth.
pub(crate) fn plan_is_reference_layout(plan: &ember_core::LoadPlan) -> bool {
    plan.allocations
        .iter()
        .filter(|a| a.name.starts_with("kv-") && a.va != 0)
        .map(|a| a.va)
        .min()
        .is_some_and(|first| first == ember_core::cache::FIRST_BLOCK)
}

/// Return the number of contiguous bytes from `va` to the end of the current
/// `cuMemMap` backing segment on a KV plane mapped at `plane_va`.
///
/// A single-segment pure-VRAM or pinned-index plane carries
/// `vmm_vram_bytes == 0 && vmm_host_chunk_bytes == 0` and returns `u64::MAX`
/// (zero splitting). A two-tier VMM plane carries its exact `BackingTier::Vram`
/// segment length (`vmm_vram_bytes`) followed by `vmm_host_chunk_bytes`-sized
/// `BackingTier::HostNuma` segments (`MAX_HOST_NUMA_SEGMENT_BYTES` aligned down
/// to VMM granularity). Splitting CUDA DMA (`cuMemcpyDtoDAsync`,
/// `cuMemsetD8Async`, `cuMemcpyDtoHAsync`, `cuMemcpyHtoDAsync`) at this return
/// value guarantees no single transfer ever straddles two distinct `cuMemMap`
/// allocation handles (`CUDA_ERROR_INVALID_VALUE`).
#[inline]
#[must_use]
pub(crate) const fn vmm_segment_remaining_bytes(
    plane_va: u64,
    vmm_vram_bytes: u64,
    vmm_host_chunk_bytes: u64,
    va: u64,
) -> u64 {
    if vmm_vram_bytes == 0 && vmm_host_chunk_bytes == 0 {
        return u64::MAX;
    }
    let off = va.saturating_sub(plane_va);
    if off < vmm_vram_bytes {
        vmm_vram_bytes - off
    } else if vmm_host_chunk_bytes > 0 {
        let host_off = off - vmm_vram_bytes;
        vmm_host_chunk_bytes - (host_off % vmm_host_chunk_bytes)
    } else {
        u64::MAX
    }
}

/// One mapped KV plane: where page 0 begins, one page's bytes, and how many
/// page ids it backs.
///
/// This is the geometry a `strict` clear needs. `Declared` used to keep only the
/// narrowest plane's page count and the last plane's width, which is enough to
/// bound a request but not enough to clear a page id: the planes do not have to
/// share a page width, and each plane maps at its own VA.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct KvPlane {
    pub va: u64,
    pub page_bytes: u64,
    pub pages: u64,
    /// Leading `BackingTier::Vram` `cuMemMap` segment size in bytes (`0` on
    /// single-segment pure-VRAM or pinned-index planes).
    pub vmm_vram_bytes: u64,
    /// Per-segment `BackingTier::HostNuma` `cuMemMap` chunk size in bytes (`0`
    /// when the plane has no Host-NUMA spillover segments).
    pub vmm_host_chunk_bytes: u64,
}

impl KvPlane {
    /// Construct a single-segment pure-VRAM KV plane (`vmm_vram_bytes = 0`,
    /// `vmm_host_chunk_bytes = 0`).
    #[inline]
    #[must_use]
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) const fn single_segment(va: u64, page_bytes: u64, pages: u64) -> Self {
        Self {
            va,
            page_bytes,
            pages,
            vmm_vram_bytes: 0,
            vmm_host_chunk_bytes: 0,
        }
    }

    /// Bytes remaining from `va` until the next `cuMemMap` segment boundary on
    /// this plane (`u64::MAX` for single-segment planes).
    #[inline]
    #[must_use]
    pub(crate) const fn segment_remaining_bytes(&self, va: u64) -> u64 {
        vmm_segment_remaining_bytes(self.va, self.vmm_vram_bytes, self.vmm_host_chunk_bytes, va)
    }
}

/// What `map_declared_planes` did.
#[derive(Default, Debug)]
pub(crate) struct Declared {
    pub mapped: usize,
    /// Physical bytes allocated. Snapshot aliases do not increase this count.
    pub bytes: u64,
    pub covered: usize,
    /// The fewest KV pages any mapped plane can address.
    pub pages: u64,
    /// Leading KV pages (`0..vram_pages`) backed 100% by device VRAM across
    /// every mapped plane. Equals `pages` on single-tier pure-VRAM boots.
    pub vram_pages: u64,
    /// Trailing spillover KV pages (`vram_pages..pages`) backed by Host-NUMA
    /// CUDA VMM (`0` on single-tier pure-VRAM boots).
    pub host_vmm_pages: u64,
    /// The scheduler page width of the *last* mapped KV plane. Informational:
    /// `pages` is the narrowest plane's count, so the two need not come from the
    /// same plane.
    pub page_bytes: u64,
    /// Every `[start, end)` this call mapped. A caller that maps another region
    /// (the snapshot pool at `SNAPSHOT_BASE`) has to test against these: a package
    /// may place its own cache planes exactly there, and mapping the pool on top of
    /// them fails `cuMemMap` with `CUDA_ERROR_INVALID_VALUE` at boot.
    pub ranges: Vec<(String, u64, u64)>,
    /// First snapshot row. Rows below this have dedicated physical backing.
    pub snapshot_row_lo: i64,
    /// KV page ids each snapshot row physically aliases, indexed from
    /// `snapshot_row_lo`. Empty for a fully dedicated state pool.
    pub snapshot_pages: Vec<std::ops::Range<u32>>,
    /// Every mapped KV plane, in the order the layout visited them. The state
    /// pool (`continuations`) is not a page plane and is absent.
    pub kv_planes: Vec<KvPlane>,
    /// Per-plane two-tier VMM metadata (`va`, `page_bytes`, `total_pages`,
    /// `pinned_in_vram`) populated when `host_vmm_pages > 0`; empty on
    /// single-tier pure-VRAM boots.
    pub vmm_planes: Vec<super::vmm_tier::VmmPlaneDescriptor>,
}

/// The pages one request may name on this boot: what every mapped KV plane backs.
///
/// A request's page ids are physical (`page_window` turns them into int32 entries),
/// so an id at or past `pages` addresses memory nobody mapped. `pages` is the
/// narrowest mapped plane's count, so an id valid here is valid in all of them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BackedPages {
    pub pages: u64,
    /// Bytes one page costs across every plane. Informational: it is what the
    /// public `context_limit` message reports, so a caller can size the answer.
    pub page_bytes: u64,
}

impl Declared {
    /// The bound a request window has to respect, when this boot mapped planes and
    /// could read their page width. `None` means there is nothing to bound against:
    /// no plane was mapped, or the package declares no cache of its own.
    pub(crate) fn backed(&self) -> Option<BackedPages> {
        (self.pages > 0 && self.page_bytes > 0).then_some(BackedPages {
            pages: self.pages,
            page_bytes: self.page_bytes,
        })
    }

    /// Total bytes one logical KV page occupies across every mapped plane.
    ///
    /// Mixed-width layouts (such as DeepSeek-V4.1-Flash's 8 NVFP4/MXFP4 planes
    /// summing to 113,920 B or 4-tensor `nvfp4_4o6k` data + scale planes) do
    /// not share a single plane stride; summing `kv_planes` avoids reporting
    /// only the last narrow scale/index plane's width.
    pub(crate) fn total_page_bytes(&self) -> u64 {
        let sum = self
            .kv_planes
            .iter()
            .fold(0u64, |acc, plane| acc.saturating_add(plane.page_bytes));
        if sum > 0 {
            sum
        } else {
            self.page_bytes
        }
    }

    /// Clamp every plane's page count to the request-visible bound.
    ///
    /// The shared layout maps fewer pages than a plane's declared size (it lends
    /// only the ids its rows can name), so a clear must never touch an id past
    /// `pages` even though the plane's VA arithmetic would accept it.
    pub(crate) fn limit_kv_planes(&mut self) {
        for plane in &mut self.kv_planes {
            plane.pages = plane.pages.min(self.pages);
        }
    }
}

/// Whether the explicit-budget region mapper still has work to do this boot.
///
/// `map_declared_planes` is the one mapper for a package that names its cache
/// planes: it splits the budget across them, maps each plane once and writes
/// `memory_capacity` for the pages it mapped. A region mapper afterwards maps the
/// same VAs a second time, which `cuMemMap` refuses with `CUDA_ERROR_INVALID_VALUE`
/// (docs/36) - and its page arithmetic is different, so even a successful map would
/// advertise a page count the mapping does not have. So the region mapper runs only
/// on a boot where the declared-plane mapper did not: a VMM trace, or the reference
/// (gb202) layout.
pub(crate) fn explicit_region_mapper_runs(declared: Option<&Declared>) -> bool {
    declared.is_none()
}

/// The smallest per-plane unit: the fallback page width and the floor a budget
/// split can produce.
pub(crate) const MIN_PLANE_BYTES: u64 = 65_536;
/// Legacy per-plane fallback ceiling used only when neither an explicit
/// `--cache-gib` budget nor a live `cuMemGetInfo()` free-VRAM reading is
/// available to bound runtime-sized KV planes.
pub(crate) const FALLBACK_PLANE_CAP: u64 = 2 << 30;
/// Free memory kept for the allocator when no cache budget was given and boot
/// graphs have not yet been instantiated. The boot decode ladder holds the same
/// margin before it instantiates anything, because a CUDA graph executable is
/// device-resident too (`decode_ladder`).
pub(crate) const PLANE_FREE_MARGIN: u64 = 2 << 30;

/// Per-plane ceiling passed into [`capped_plane_bytes_with_state_and_margin`].
///
/// Multi-plane packages (e.g. 8-plane DSV41 or 32-plane Qwen-27B) reached
/// `N * 2 GiB > free`, so the free-memory clamp filled available VRAM even with
/// a `2 GiB` per-plane cap. Single-plane coalesced MLA exports (such as the
/// 1214 DP4-EP4 package with one `113,920 B/page` plane) only reached
/// `1 * 2 GiB = 2.00 GiB` (`18,850` pages), stranding ~9 GiB/GPU of free VRAM
/// and clamping explicit `--cache-gib > 2` back down to `2 GiB`.
///
/// Whenever either an explicit `budget > 0` or a live `free` VRAM reading is
/// present, return `u64::MAX` so KV planes are bounded by the package's
/// scheduler capacity / `page_tables` reach and by `budget` or
/// `free - free_margin`. Keep [`FALLBACK_PLANE_CAP`] (`2 GiB`) only when both
/// `budget == 0` and `free.is_none()`.
#[inline]
pub(crate) fn default_plane_cap_bytes(budget: u64, free: Option<u64>) -> u64 {
    if budget > 0 || free.is_some() {
        u64::MAX
    } else {
        FALLBACK_PLANE_CAP
    }
}
/// Free memory kept for runtime driver bookkeeping, `SnapshotOverflow`, staging
/// arenas, streams, events, and profiling once every reachable boot graph has
/// already been instantiated and uploaded before cache mapping.
///
/// Matches upstream `helios` (`helios/src/runtime_core/memory.rs`,
/// `HEADROOM_BYTES = 64 MiB`) after uploading all graphs, plus one VMM mapping
/// granule per mapped plane in [`cache_free_margin_for_boot`] (`+4 MiB` on
/// coalesced 1-plane DSV41). Reclaims 32 MiB/GPU (~295 KV pages/GPU) beyond the
/// earlier 96 MiB hold while keeping post-graph runtime headroom intact.
pub(crate) const POST_GRAPH_FREE_MARGIN: u64 = 64 << 20;

/// Free-memory headroom the plane mapper holds back from `cuMemGetInfo()`.
///
/// When every reachable boot graph is already resident on the device
/// (`all_boot_graphs_seeded == true`), `cuMemGetInfo()` already reflects the
/// exact driver cost of every graph executable. Keeping
/// [`POST_GRAPH_FREE_MARGIN`] plus one VMM mapping granule per KV plane (and
/// one for `continuations` when a state pool is present, absorbing
/// `cuMemCreate` upward granularity rounding across all mapped planes)
/// guarantees at least [`POST_GRAPH_FREE_MARGIN`] remains free after mapping.
///
/// Fail-closed: whenever any boot graph remained lazy (or graph seeding runs
/// after cache mapping on a legacy/reference/VMM boot), retain the full
/// [`PLANE_FREE_MARGIN`].
pub(crate) fn cache_free_margin_for_boot(
    plan: &ember_core::LoadPlan,
    all_boot_graphs_seeded: bool,
    alignment: u64,
) -> u64 {
    if !all_boot_graphs_seeded {
        return PLANE_FREE_MARGIN;
    }
    let mapped_planes = kv_plane_count(plan).saturating_add(u64::from(state_pool_bytes(plan) > 0));
    let plane_rounding = mapped_planes.saturating_mul(alignment.max(1));
    POST_GRAPH_FREE_MARGIN
        .saturating_add(plane_rounding)
        .min(PLANE_FREE_MARGIN)
}

/// Minimum free VRAM pre-cache graph instantiation must leave behind so the
/// subsequent `map_declared_planes` pass still has room for post-graph
/// headroom, the state/snapshot pools, and at least the minimum KV cache
/// (`budget` when `--cache-gib` is set, or [`MIN_PLANE_BYTES`] per plane when
/// auto-clamping).
pub(crate) fn pre_cache_seed_margin(
    plan: &ember_core::LoadPlan,
    budget: u64,
    state_rows: Option<StateRows>,
    alignment: u64,
) -> Result<u64> {
    let alignment = alignment.max(1);
    let geometry = state_rows
        .map(|rows| state_pool_geometry(plan, rows.execution))
        .transpose()?;
    let dedicated = super::dedicated_continuation_sizing(plan, state_rows, geometry, alignment)?;
    let fixed_state_bytes = if let Some((_, bytes)) = dedicated {
        bytes
    } else {
        state_rows
            .zip(geometry)
            .filter(|(rows, _)| rows.aliased)
            .map(|(rows, (_, stride))| {
                rows.execution
                    .saturating_mul(stride)
                    .div_ceil(alignment)
                    .saturating_mul(alignment)
            })
            .unwrap_or_else(|| state_pool_bytes(plan))
    };
    let reserve = reserved_pool_bytes_with_state(plan, fixed_state_bytes);
    let min_kv = if budget > 0 {
        budget
    } else {
        kv_plane_count(plan).saturating_mul(MIN_PLANE_BYTES)
    };
    let headroom = cache_free_margin_for_boot(plan, true, alignment);
    Ok(headroom.saturating_add(reserve).saturating_add(min_kv))
}

/// Optional multi-rank prefix (`"rank R/D: "`) for `Cache.` boot lines so
/// concurrent rank boot threads cannot scramble rank attribution in shared
/// logs while single-rank output stays unchanged.
pub(crate) fn format_rank_prefix(rank_tag: Option<(usize, usize)>) -> String {
    match rank_tag {
        Some((rank_one_based, degree)) => format!("rank {rank_one_based}/{degree}: "),
        None => String::new(),
    }
}

/// Optional multi-rank trailing suffix (`" (rank R/D)"`) for boot lines whose
/// leading tokens are parsed by external tooling (`KV pool. <N> pages ...`,
/// `Cache.  page_tokens <N>`), preserving existing regexes while still
/// attributing every line on multi-rank boots.
pub(crate) fn format_rank_suffix(rank_tag: Option<(usize, usize)>) -> String {
    match rank_tag {
        Some((rank_one_based, degree)) => format!(" (rank {rank_one_based}/{degree})"),
        None => String::new(),
    }
}

pub(crate) fn buffer_capacity(plan: &ember_core::LoadPlan, name: &str) -> u64 {
    plan.buffers
        .iter()
        .find(|b| b.name == name)
        .map_or(0, |b| b.capacity)
}

/// Bytes the package's state pool (`continuations`) maps.
///
/// This is not the KV-plane rule: `continuations` is sized by the package, from
/// `state_pool` first and the scheduler's `state_pool_bytes` second, and it does
/// not take part in the budget split.
pub(crate) fn state_pool_bytes(plan: &ember_core::LoadPlan) -> u64 {
    buffer_capacity(plan, "state_pool").max(plan.state_pool_bytes)
}

/// Whole addressable rows and byte stride for a contract state pool. A flat
/// byte buffer has no row axis; its length is not a count of state rows.
pub(super) fn state_pool_geometry(
    plan: &ember_core::LoadPlan,
    required: u64,
) -> Result<(u64, u64)> {
    let pool = plan
        .buffers
        .iter()
        .find(|b| b.name == "state_pool")
        .filter(|b| b.shape.len() == 2 && b.shape[1] > 0)
        .ok_or_else(|| anyhow::anyhow!("snapshot rows need a two-dimensional state_pool"))?;
    let stride = pool.shape[1];
    let rows = pool.shape[0].min(pool.capacity / stride);
    anyhow::ensure!(
        rows >= required,
        "the state pool has {rows} row(s) but the execution block needs {required}"
    );
    Ok((rows, stride))
}

/// Virtual state range that must be backed for null, live, and per-lane scratch
/// rows on a non-shared contract boot. Declared shape alone is not sufficient;
/// the caller also checks the actual mapped range and effective memory capacity.
pub(crate) fn scratch_state_requirement(
    plan: &ember_core::LoadPlan,
    batch_cap: usize,
    execution_block: Option<u64>,
) -> Result<(u64, u64, u64)> {
    let per_request = execution_block.unwrap_or(2);
    let rows = 1u64.saturating_add(per_request.saturating_mul(batch_cap.max(1) as u64));
    let (_, stride) = state_pool_geometry(plan, rows)?;
    let bytes = rows * stride; // Bounded by the checked pool capacity.
    let va = plan
        .allocations
        .iter()
        .find(|a| a.name == "continuations" && a.va != 0)
        .map(|a| a.va)
        .ok_or_else(|| anyhow::anyhow!("scratch snapshots need continuations storage"))?;
    Ok((va, rows, bytes))
}

/// The scheduler buffer a KV plane is linked to.
///
/// A package links a plane to its scheduler entry two ways: the buffer's
/// `arena_selector` (the flarepack shape: `kv-3-key` -> `cache.3.main_k_cache`,
/// 69 MB each) or the buffer name `cache.<alloc>` (the ignition shape:
/// `layer3.key` -> `cache.layer3.key`). The selector is the authoritative one;
/// guessing `cache.<alloc>` alone silently sized every flarepack plane at the
/// allocation's `declared` 2 MiB - 32 pages instead of 1,056 - so the cache
/// looked fine and every long prompt would have run out of pages.
#[derive(Default, Clone, Copy)]
struct LayoutFxBuildHasher;

struct LayoutFxHasher(u64);

impl std::hash::BuildHasher for LayoutFxBuildHasher {
    type Hasher = LayoutFxHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        LayoutFxHasher(0)
    }
}

impl std::hash::Hasher for LayoutFxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, mut bytes: &[u8]) {
        const K: u64 = 0x517c_c1b7_2722_0a95;
        let mut h = self.0;
        while bytes.len() >= 8 {
            let word = u64::from_ne_bytes(bytes[..8].try_into().expect("eight bytes"));
            h = (h.rotate_left(5) ^ word).wrapping_mul(K);
            bytes = &bytes[8..];
        }
        if bytes.len() >= 4 {
            let word = u64::from(u32::from_ne_bytes(
                bytes[..4].try_into().expect("four bytes"),
            ));
            h = (h.rotate_left(5) ^ word).wrapping_mul(K);
            bytes = &bytes[4..];
        }
        if bytes.len() >= 2 {
            let word = u64::from(u16::from_ne_bytes(
                bytes[..2].try_into().expect("two bytes"),
            ));
            h = (h.rotate_left(5) ^ word).wrapping_mul(K);
            bytes = &bytes[2..];
        }
        if let Some(&b) = bytes.first() {
            h = (h.rotate_left(5) ^ u64::from(b)).wrapping_mul(K);
        }
        self.0 = h;
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.0 = (self.0.rotate_left(5) ^ u64::from(i)).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

/// Pre-indexed `O(1)` lookup table for [`scheduler_plane`] across a `LoadPlan`,
/// preserving exact selector-first then `cache.<alloc>` first-match semantics.
struct PlaneLookup<'a> {
    by_selector: std::collections::HashMap<
        &'a str,
        &'a ember_core::plan::BufferBinding,
        LayoutFxBuildHasher,
    >,
    by_cache_name: std::collections::HashMap<
        &'a str,
        &'a ember_core::plan::BufferBinding,
        LayoutFxBuildHasher,
    >,
    state_pool_bytes: u64,
    page_table_total: u64,
}

impl<'a> PlaneLookup<'a> {
    fn new(plan: &'a ember_core::LoadPlan) -> Self {
        let mut by_selector = std::collections::HashMap::with_capacity_and_hasher(
            plan.buffers.len(),
            LayoutFxBuildHasher,
        );
        let mut by_cache_name = std::collections::HashMap::with_capacity_and_hasher(
            plan.buffers.len(),
            LayoutFxBuildHasher,
        );
        let mut state_cap = 0u64;
        let mut found_state = false;
        let mut page_table_buf: Option<&ember_core::plan::BufferBinding> = None;
        for b in &plan.buffers {
            if let Some(sel) = b.arena_selector.as_deref() {
                by_selector.entry(sel).or_insert(b);
            }
            if let Some(tail) = b.name.strip_prefix("cache.") {
                by_cache_name.entry(tail).or_insert(b);
            }
            if !found_state && b.name == "state_pool" {
                state_cap = b.capacity;
                found_state = true;
            }
            if page_table_buf.is_none() && b.name == "page_tables" {
                page_table_buf = Some(b);
            }
        }
        let page_table_total = match page_table_buf {
            None => 1,
            Some(table) => {
                let width = ember_core::plan::dtype_width(&table.dtype);
                if width == 4 {
                    (table.capacity / width).max(1)
                } else {
                    page_table_reach(plan)
                }
            }
        };
        Self {
            by_selector,
            by_cache_name,
            state_pool_bytes: state_cap.max(plan.state_pool_bytes),
            page_table_total,
        }
    }

    #[inline]
    fn plane(&self, alloc_name: &str) -> Option<&'a ember_core::plan::BufferBinding> {
        self.by_selector
            .get(alloc_name)
            .or_else(|| self.by_cache_name.get(alloc_name))
            .copied()
    }

    #[inline]
    fn page_width(&self, alloc_name: &str) -> u64 {
        plane_page_width(self.plane(alloc_name))
    }

    /// The bytes a runtime-sized allocation can ever map: its declared second
    /// length word or the linked scheduler capacity, whichever is larger.
    fn plane_extent(&self, a: &ember_core::plan::Allocation) -> u64 {
        let capacity = if a.name == "continuations" {
            self.state_pool_bytes
        } else {
            self.plane(&a.name).map_or(0, |p| p.capacity)
        };
        a.declared.max(capacity)
    }

    /// Whether a runtime-sized allocation is shadowed by a preloaded one.
    ///
    /// `declared_plane_layout` cannot map a plane whose range intersects an
    /// allocation that already occupies those bytes. The budget split and the
    /// logical page cap must use the same answer, at the allocation's **whole
    /// declared/capacity extent**: a plane that maps no bytes must not take a
    /// share of the KV budget, and a plane whose mapped extent grows with the
    /// cap must not become mappable in the cap arithmetic while the layout
    /// still refuses it. Using the full extent is the conservative direction:
    /// it can only leave a plane unmapped, never map bytes the package did not
    /// declare.
    fn shadowed(&self, plan: &ember_core::LoadPlan, a: &ember_core::plan::Allocation) -> bool {
        if a.size != 0 || a.va == 0 {
            return false;
        }
        let end = a.va.saturating_add(self.plane_extent(a));
        plan.allocations
            .iter()
            .any(|o| o.size > 0 && a.va < o.va.saturating_add(o.size) && o.va < end)
    }

    /// Whether an allocation is a KV plane the layout can actually map.
    fn mappable_plane(
        &self,
        plan: &ember_core::LoadPlan,
        a: &ember_core::plan::Allocation,
    ) -> bool {
        a.size == 0
            && a.va != 0
            && a.name != "continuations"
            && self.plane_extent(a) > 0
            && !self.shadowed(plan, a)
    }

    #[inline]
    fn kv_plane_bytes(&self, a: &ember_core::plan::Allocation, reach: u64, cap: u64) -> u64 {
        let Some(plane) = self.plane(&a.name) else {
            return a.declared.min(cap);
        };
        if plane.capacity == 0 {
            a.declared.min(cap)
        } else {
            let page_bytes = plane_page_width(Some(plane));
            plane
                .capacity
                .min(reach.saturating_mul(page_bytes))
                .min(cap)
        }
    }

    fn logical_page_cap(&self, plan: &ember_core::LoadPlan, cap: u64) -> u64 {
        let mut total_width = 0u64;
        let mut planes = 0u64;
        let mut min_declared = u64::MAX;
        for a in &plan.allocations {
            if !self.mappable_plane(plan, a) {
                continue;
            }
            let plane = self.plane(&a.name);
            let width = plane_page_width(plane).max(1);
            total_width = total_width.saturating_add(width);
            planes += 1;
            if let Some(p) = plane {
                if p.capacity > 0 {
                    min_declared = min_declared.min(p.capacity / width);
                }
            }
        }
        if total_width == 0 {
            return 0;
        }
        let pages = (cap.saturating_mul(planes) / total_width).min(min_declared);
        pages.min(self.page_table_total).max(1)
    }

    #[inline]
    fn allocation_bytes_with_page_cap(
        &self,
        a: &ember_core::plan::Allocation,
        entries: u64,
        page_cap: u64,
        width: u64,
    ) -> u64 {
        if a.name == "continuations" {
            self.state_pool_bytes
        } else {
            let cap = page_cap.saturating_mul(width.max(1));
            self.kv_plane_bytes(a, entries, cap)
        }
    }
}

#[inline]
fn plane_page_width(plane: Option<&ember_core::plan::BufferBinding>) -> u64 {
    let Some(plane) = plane else {
        return MIN_PLANE_BYTES;
    };
    let Some(pages) = plane.shape.first().copied().filter(|n| *n > 0) else {
        return MIN_PLANE_BYTES;
    };
    if plane.capacity == 0 {
        return MIN_PLANE_BYTES;
    }
    plane.capacity.div_ceil(pages)
}

#[cfg(test)]
pub(crate) fn scheduler_plane<'a>(
    plan: &'a ember_core::LoadPlan,
    a: &ember_core::plan::Allocation,
) -> Option<&'a ember_core::plan::BufferBinding> {
    plan.buffers
        .iter()
        .find(|b| b.arena_selector.as_deref() == Some(a.name.as_str()))
        .or_else(|| {
            plan.buffers
                .iter()
                .find(|b| b.name.strip_prefix("cache.") == Some(a.name.as_str()))
        })
}

/// The scheduler capacity a KV plane is linked to, before the overall ceiling.
#[cfg(test)]
pub(crate) fn scheduler_plane_bytes(
    plan: &ember_core::LoadPlan,
    a: &ember_core::plan::Allocation,
) -> u64 {
    scheduler_plane(plan, a).map_or(0, |b| b.capacity)
}

/// Bytes one cache page occupies, from the scheduler entry's own geometry.
///
/// A cache buffer's shape is `[pages, ...per-page...]`: the first axis is the
/// page count, while `capacity` is bytes. Therefore `capacity / shape[0]` is
/// the page width, and it is the wire contract for both real shapes:
///
/// - flarepack BF16 `[8208, 128, 2, 256]`, capacity 1,075,838,976 ->
///   `1,075,838,976 / 8,208 = 131,072` (the last axis, 256, is a head_dim);
/// - flattened ignition `[24335, 131072]`, capacity `24335 * 131072` ->
///   131,072.
///
/// The reference plan is multidimensional too: `[112695, 64, 2, 256]`,
/// capacity 3,692,789,760 -> 32,768. Never use `shape.last()`: on the
/// multidimensional packs it is a head dimension, not a page width.
///
/// For a missing/zero first axis there is no page count to divide by, so keep
/// the established 65,536 B floor rather than guessing a trailing axis. If the
/// capacity is not an exact multiple of the page count, round the width up:
/// that can only reduce the advertised page count, never exceed the mapped
/// bytes.
#[cfg(test)]
pub(crate) fn scheduler_page_width(
    plan: &ember_core::LoadPlan,
    a: &ember_core::plan::Allocation,
) -> u64 {
    let Some(plane) = scheduler_plane(plan, a) else {
        return MIN_PLANE_BYTES;
    };
    let Some(pages) = plane.shape.first().copied().filter(|n| *n > 0) else {
        return MIN_PLANE_BYTES;
    };
    if plane.capacity == 0 {
        return MIN_PLANE_BYTES;
    }
    plane.capacity.div_ceil(pages)
}

/// Entries one request's `page_tables` row can address.
///
/// `BufferBinding::capacity` is bytes, never a page count: `plan.rs` says so and
/// `write_page_table` stages `capacity / 4` int32 entries. The scheduler shape is
/// `[rows, entries-per-row]`, so its last axis is the request reach. The reference
/// and flarepack tables are int32 `[16, 4096]` (262,144 B), and the dense ignition
/// table is 2,048 entries; treating the byte capacity as a count overstated the
/// reach 4x (262,144 instead of 65,536 int32 entries).
///
/// A table with no shape falls back to `capacity / width` entries, where the width
/// comes from the declared dtype (`ember_core::plan::dtype_width`): a `uint32` page
/// table is the same four-byte entry as an `int32` one, and comparing the dtype to the
/// literal `"int32"` alone silently made such a package a one-page server. That
/// fallback is the *whole* table's entry count (there is no row geometry to divide
/// by), so it is an upper bound rather than one request's row. A dtype that is not
/// 32-bit, or is unknown (`dtype_width` reports 1 for those), is outside the contract:
/// one entry is the safe bound rather than turning raw bytes into a count.
pub(crate) fn page_table_reach(plan: &ember_core::LoadPlan) -> u64 {
    let Some(table) = plan.buffers.iter().find(|b| b.name == "page_tables") else {
        return 1;
    };
    if let Some(entries) = table.shape.last().copied().filter(|n| *n > 0) {
        return entries;
    }
    let width = ember_core::plan::dtype_width(&table.dtype);
    if width == 4 {
        (table.capacity / width).max(1)
    } else {
        1
    }
}

/// Page ids the **whole** `page_tables` buffer can address.
///
/// One row is not the pool: a table with `C` request rows of `R` int32 entries
/// holds `C * R` page ids, and every row may name a different physical page.
/// [`page_table_reach`] is the per-request limit (`R`); this total is the bound
/// on a boot's mapped pages, because a page id past it could not be staged into
/// any row. `write_page_table_row` derives the row count from the same
/// `capacity / (R * 4)` arithmetic, so a mapped page is always addressable.
pub(crate) fn page_table_total_entries(plan: &ember_core::LoadPlan) -> u64 {
    let Some(table) = plan.buffers.iter().find(|b| b.name == "page_tables") else {
        return 1;
    };
    let width = ember_core::plan::dtype_width(&table.dtype);
    if width == 4 {
        (table.capacity / width).max(1)
    } else {
        page_table_reach(plan)
    }
}

/// Physical page-id reach addressable by `page_tables` for Two-Tier Host-NUMA
/// VMM KV planes.
///
/// For `int32` page tables (`width == 4`), any physical page ID in `0..=i32::MAX`
/// is representable in a table slot; `plan_two_tier_vmm_extension` still clips
/// strictly to each KV plane's reserved `declared` VA extent. Unlike pure-VRAM
/// mapping (where `C * R` active entries is already larger than GPU VRAM), a
/// two-tier Host-NUMA KV cache holds idle cached prefix pages beyond the
/// simultaneously active `C * R` entries. Non-`int32` tables fail closed to
/// [`page_table_total_entries`].
pub(crate) fn vmm_physical_page_reach(plan: &ember_core::LoadPlan) -> u64 {
    let Some(table) = plan.buffers.iter().find(|b| b.name == "page_tables") else {
        return 1;
    };
    if ember_core::plan::dtype_width(&table.dtype) == 4 {
        i32::MAX as u64 + 1
    } else {
        page_table_total_entries(plan)
    }
}

/// Bytes one KV plane maps at `cap`, bounded by the page ids the whole page
/// table can address (`entries`, not one row's reach) and the byte ceiling.
#[cfg(test)]
pub(crate) fn kv_plane_bytes(
    plan: &ember_core::LoadPlan,
    a: &ember_core::plan::Allocation,
    reach: u64,
    cap: u64,
) -> u64 {
    let plane = scheduler_plane_bytes(plan, a);
    if plane == 0 {
        a.declared.min(cap)
    } else {
        // The reach bound and the advertised page count must use the scheduler
        // page width, not `a.declared`: a selector-linked flarepack plane declares
        // 2 MiB while its page is 65,536 B. `reach` and `page_bytes` are both
        // package-controlled words, so their product saturates: a malformed shape with
        // a huge last axis would otherwise wrap in a release build and map *less* than
        // the request can address.
        let page_bytes = scheduler_page_width(plan, a);
        plane.min(reach.saturating_mul(page_bytes)).min(cap)
    }
}

/// How many KV planes the package declares. The state pool is not one.
pub(crate) fn kv_plane_count(plan: &ember_core::LoadPlan) -> u64 {
    let lookup = PlaneLookup::new(plan);
    plan.allocations
        .iter()
        .filter(|a| lookup.mappable_plane(plan, a))
        .count()
        .max(1) as u64
}

/// The declared KV-plane geometry a package signs, before the free-memory
/// clamp. This is what a builder's pack gate compares: the count, the per-page
/// byte cost (sum of the plane widths), the largest page count every mapped
/// plane can address, and the continuation row geometry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct KvPlaneLedger {
    pub count: usize,
    pub page_bytes: u64,
    pub declared_pages: u64,
    pub state_rows: u64,
    pub state_row_bytes: u64,
    /// Declared plane names whose whole extent is covered by a preloaded
    /// allocation. They map no bytes and are not part of `count`.
    pub shadowed: Vec<String>,
}

pub(crate) fn kv_plane_ledger(plan: &ember_core::LoadPlan) -> KvPlaneLedger {
    let lookup = PlaneLookup::new(plan);
    let mut count = 0usize;
    let mut page_bytes = 0u64;
    let mut declared_pages = u64::MAX;
    let mut shadowed = Vec::new();
    for a in &plan.allocations {
        if a.size != 0 || a.va == 0 || a.name == "continuations" {
            continue;
        }
        if lookup.shadowed(plan, a) {
            shadowed.push(a.name.clone());
            continue;
        }
        if lookup.plane_extent(a) == 0 {
            continue;
        }
        let width = lookup.page_width(&a.name).max(1);
        count += 1;
        page_bytes = page_bytes.saturating_add(width);
        let pages = match lookup.plane(&a.name) {
            Some(plane) if plane.capacity > 0 => plane.capacity / width,
            _ => a.declared / width,
        };
        declared_pages = declared_pages.min(pages);
    }
    if count == 0 {
        declared_pages = 0;
    }
    let (state_rows, state_row_bytes) = plan
        .buffers
        .iter()
        .find(|b| b.name == "state_pool")
        .and_then(|b| b.shape.first().copied().zip(b.shape.get(1).copied()))
        .unwrap_or((0, 0));
    KvPlaneLedger {
        count,
        page_bytes,
        declared_pages,
        state_rows,
        state_row_bytes,
        shadowed,
    }
}

/// Page widths of the KV planes, in plan order.
#[cfg(test)]
pub(crate) fn kv_plane_widths(plan: &ember_core::LoadPlan) -> Vec<u64> {
    let lookup = PlaneLookup::new(plan);
    plan.allocations
        .iter()
        .filter(|a| a.size == 0 && a.va != 0 && a.name != "continuations")
        .map(|a| lookup.page_width(&a.name).max(1))
        .collect()
}

/// Logical pages a per-plane byte ceiling actually backs.
///
/// `cap` is the equal per-plane split `capped_plane_bytes...` produces. A page
/// id must mean the same page in every plane, so the boot can only back the
/// largest page count every plane holds. Charging the total KV budget
/// (`cap * planes`) at the sum of the plane page widths is what keeps those
/// counts equal; splitting the budget equally by bytes makes the widest plane
/// the limiter and wastes the narrow planes (8 GiB across the DSV41 package's
/// eight mixed-width planes yielded 29,127 pages instead of 75,403). The result
/// is bounded by each plane's declared page capacity and by the whole page
/// table's entries.
#[cfg(test)]
pub(crate) fn logical_page_cap(plan: &ember_core::LoadPlan, cap: u64) -> u64 {
    PlaneLookup::new(plan).logical_page_cap(plan, cap)
}

/// Bytes one allocation maps when the budget is expressed as a page count.
/// Continuations is the state pool, not a KV plane.
#[cfg(test)]
pub(crate) fn allocation_bytes_with_page_cap(
    plan: &ember_core::LoadPlan,
    a: &ember_core::plan::Allocation,
    entries: u64,
    page_cap: u64,
) -> u64 {
    if a.name == "continuations" {
        state_pool_bytes(plan)
    } else {
        let cap = page_cap.saturating_mul(scheduler_page_width(plan, a).max(1));
        kv_plane_bytes(plan, a, entries, cap)
    }
}

/// What every declared plane would map at the default ceiling, with the state
/// pool's actual physical size substituted for its virtual declaration.
pub(crate) fn natural_plane_bytes_with_state(
    plan: &ember_core::LoadPlan,
    cap: u64,
    state_bytes: u64,
) -> u64 {
    let lookup = PlaneLookup::new(plan);
    let entries = lookup.page_table_total;
    let page_cap = lookup.logical_page_cap(plan, cap);
    plan.allocations
        .iter()
        .filter(|a| a.size == 0 && a.va != 0)
        .map(|a| {
            if a.name == "continuations" {
                state_bytes
            } else if lookup.shadowed(plan, a) {
                0
            } else {
                let width = lookup.page_width(&a.name);
                lookup.allocation_bytes_with_page_cap(a, entries, page_cap, width)
            }
        })
        .fold(0u64, |total, bytes| total.saturating_add(bytes))
}

/// Bytes the state and snapshot pools reserve out of a *free-memory* clamp before
/// the KV planes split the rest. They are not charged to an explicit budget.
///
/// `map_cache_and_patch` only maps a separate snapshot pool when
/// `snapshot_pool_decision` returns `SnapshotPool::Map`. When `plan.allocations`
/// already covers the snapshot base (via a preloaded allocation,
/// `plan.state_pool_bytes > 0` on `continuations`, or a runtime-mapped
/// `continuations` allocation backed by `state_bytes > 0`), no second snapshot
/// pool is mapped and charging one would subtract the state pool twice against
/// the KV planes.
pub(crate) fn reserved_pool_bytes_with_state(plan: &ember_core::LoadPlan, state_bytes: u64) -> u64 {
    let base = plan
        .allocations
        .iter()
        .find(|a| a.name == "continuations")
        .map(|a| a.va)
        .filter(|va| *va != 0)
        .unwrap_or(ember_core::cache::SNAPSHOT_BASE);
    let snapshot_covered = plan.allocations.iter().any(|a| {
        if a.name == "continuations" && a.size == 0 && a.va != 0 && state_bytes > 0 {
            let end = a.va.saturating_add(state_bytes);
            let overlapped = plan
                .allocations
                .iter()
                .any(|o| o.size > 0 && a.va < o.va.saturating_add(o.size) && o.va < end);
            if !overlapped && (a.va..end).contains(&base) {
                return true;
            }
        }
        let size = if a.name == "continuations" {
            plan.state_pool_bytes
        } else {
            a.size
        };
        size > 0 && (a.va..a.va.saturating_add(size)).contains(&base)
    });
    if snapshot_covered {
        state_bytes
    } else {
        let snapshot = ember_core::cache::SNAPSHOT_BYTES.max(plan.state_pool_bytes);
        state_bytes.saturating_add(snapshot)
    }
}

/// The per-plane ceiling a budget produces.
///
/// A budget splits across the planes a package declares by address. Without one,
/// each plane gets the whole ceiling, which is right for a package whose geometry
/// fits the card and fatal for one whose geometry was exported for a bigger one:
/// the Qwen3.8-27B pack declares 32 planes of 3.19 GB (95.1 GiB), so at a 2 GiB
/// ceiling it still asked for 64 GiB on top of 26.2 GiB of weights and died
/// `cuMemCreate: out of memory` on the 32nd plane - on a free 96 GB card, with the
/// weights at only 26 GiB, which reads as "the model does not fit" when the request
/// was simply larger than the card. The free-memory clamp below is what makes the
/// pack servable there; `--cache-gib` states the same budget explicitly.
///
/// `free` is only consulted when the caller gave no budget, matching the clamp's
/// meaning. Returns the cap and, when the clamp fired, `(chosen, natural)` for the
/// caller to report.
///
/// The two paths account differently, and deliberately so: the clamp's number comes
/// from free VRAM, which the pools already occupy, so the pools come out of it; an
/// explicit `--cache-gib` is the caller's KV budget, and the pools are mapped whole on
/// top of it.
#[cfg(test)]
pub(crate) fn capped_plane_bytes_with_state(
    plan: &ember_core::LoadPlan,
    cap_default: u64,
    budget: u64,
    free: Option<u64>,
    state_bytes: u64,
) -> Result<(u64, Option<(u64, u64)>)> {
    capped_plane_bytes_with_state_and_margin(
        plan,
        cap_default,
        budget,
        free,
        state_bytes,
        PLANE_FREE_MARGIN,
    )
}

/// [`capped_plane_bytes_with_state`] with an explicit free-memory headroom
/// (`free_margin`). Callers that map caches before graph instantiation pass
/// [`PLANE_FREE_MARGIN`]; callers that instantiate and upload every boot graph
/// first pass [`cache_free_margin_for_boot`].
pub(crate) fn capped_plane_bytes_with_state_and_margin(
    plan: &ember_core::LoadPlan,
    cap_default: u64,
    budget: u64,
    free: Option<u64>,
    state_bytes: u64,
    free_margin: u64,
) -> Result<(u64, Option<(u64, u64)>)> {
    let mut chosen = budget;
    let mut natural = 0;
    let mut clamped = false;
    if chosen == 0 {
        natural = natural_plane_bytes_with_state(plan, cap_default, state_bytes);
        if let Some(free) = free {
            if natural.saturating_add(free_margin) > free {
                chosen = free.saturating_sub(free_margin);
                clamped = true;
            }
        }
    }
    let clamp = clamped.then_some((chosen, natural));
    if chosen == 0 {
        return Ok((cap_default, clamp));
    }
    // Two allocations are not KV planes: the package's state pool (`continuations`)
    // and the snapshot pool the caller maps at SNAPSHOT_BASE. They are charged to the
    // budget only on the clamp path, because that number is derived from *free VRAM*
    // and the pools already occupy it: leaving them out is what made the first clamp a
    // no-op on the 27B - 66.7 GiB over 32 planes is 2.08 GiB each, so the 2 GiB
    // ceiling still won and the map failed on the last plane with 5.45 GiB of state
    // pool and 64 GiB of cache already committed.
    //
    // An explicit `--cache-gib` is a KV-cache budget instead: it states how much KV
    // the caller wants, and the pools are mapped whole whatever it says - they cannot
    // be made smaller, so charging them to it only refuses a boot the card can serve.
    // Measured: the flarepack Qwen3.5-0.8B declares a 15.34 GiB state pool, so
    // `--cache-gib 8` was refused outright even though 8 GiB of KV fits beside it.
    let kv_budget = if clamped {
        let reserve = reserved_pool_bytes_with_state(plan, state_bytes);
        if chosen <= reserve {
            anyhow::bail!(
                "the free-memory clamp leaves {:.2} GiB for the cache, which cannot hold \
                 this package's {:.2} GiB of state and snapshot pools",
                chosen as f64 / (1024.0 * 1024.0 * 1024.0),
                reserve as f64 / (1024.0 * 1024.0 * 1024.0)
            );
        }
        chosen - reserve
    } else {
        chosen
    };
    let cap = cap_default.min((kv_budget / kv_plane_count(plan)).max(MIN_PLANE_BYTES));
    Ok((cap, clamp))
}

#[cfg(test)]
pub(crate) fn capped_plane_bytes(
    plan: &ember_core::LoadPlan,
    cap_default: u64,
    budget: u64,
    free: Option<u64>,
) -> Result<(u64, Option<(u64, u64)>)> {
    capped_plane_bytes_with_state(plan, cap_default, budget, free, state_pool_bytes(plan))
}

/// One allocation the plane loop visits, and whether it is actually mapped.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PlaneEntry {
    pub(crate) name: String,
    pub(crate) va: u64,
    pub(crate) declared: u64,
    pub(crate) size: u64,
    pub(crate) unit_bytes: u64,
    pub(crate) maps: bool,
}

/// The pure part of `map_declared_planes`: what would be mapped, in order.
#[derive(Debug, Default)]
pub(crate) struct PlaneLayout {
    pub(crate) entries: Vec<PlaneEntry>,
    pub(crate) declared: Declared,
}

/// Bytes the dedicated mapper can actually use at the state pool's offset.
/// A runtime-sized continuation is backed only when this layout maps it.
/// A preloaded allocation owns `size` bytes, not its advertised `declared`
/// extent. Neither an overlapping range nor a reservation is backing.
pub(super) fn dedicated_state_bytes(plan: &ember_core::LoadPlan, layout: &PlaneLayout) -> u64 {
    let Some(pool) = plan.buffers.iter().find(|b| b.name == "state_pool") else {
        return 0;
    };
    let name = pool
        .device
        .as_deref()
        .filter(|s| !s.is_empty())
        .unwrap_or("continuations");
    let Some(allocation) = plan
        .allocations
        .iter()
        .find(|a| a.name == name && a.va != 0 && a.memory != ember_core::Memory::Peer)
    else {
        return 0;
    };
    let bytes = if allocation.size == 0 && name == "continuations" {
        layout
            .entries
            .iter()
            .find(|e| e.name == name && e.maps)
            .map_or(0, |e| e.size)
    } else {
        allocation.size
    };
    bytes.saturating_sub(pool.offset.unwrap_or(0))
}

/// One physical KV allocation and the continuation range that borrows it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CacheChunk {
    pub(crate) plane: usize,
    pub(crate) offset: u64,
    pub(crate) bytes: u64,
    pub(crate) row_offset: u64,
    pub(crate) row_bytes: u64,
}

/// Fixed execution rows plus KV-backed snapshot aliases at unchanged VAs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SharedCacheLayout {
    pub(crate) fixed_bytes: u64,
    pub(crate) row_end: u64,
    /// Rows this layout actually backs: the requested capacity clipped to the
    /// state pool and to the largest whole-row count the aliasable KV planes
    /// can lend. `row_capacity - execution_rows` snapshot rows are addressable.
    pub(crate) rows: u64,
    /// Page ids every plane lends to the shared rows. The boot advertises this
    /// as the request capacity; ids past it have no aliasable page.
    pub(crate) pages: u64,
    pub(crate) chunks: Vec<CacheChunk>,
    pub(crate) aliases: Vec<std::ops::Range<u32>>,
}

pub(crate) fn alias_plane(unit: u64, largest: u64, row: u64, page: u64, alignment: u64) -> bool {
    unit == largest || alignment.div_ceil(unit.max(1)) <= row.div_ceil(page.max(1))
}

pub(crate) fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

/// The page count a shared row can lend from every plane.
///
/// Planes need not share a page width: the P21 page-64 package's sliding layers
/// use 32,768 B pages and its full-attention layers 65,536 B. A page id still
/// names one page in every plane, so all planes must lend the same count. The
/// chunks also end on the mapper's `alignment`, so round the count down to the
/// largest multiple that lands on an alignment boundary in every plane:
/// otherwise the last chunk would map past a plane that is a few bytes short.
pub(crate) fn shared_page_count(
    planes: &[(usize, u64)],
    declared_pages: u64,
    alignment: u64,
) -> u64 {
    let step = planes
        .iter()
        .try_fold(1u64, |step, (_, unit)| {
            let unit = (*unit).max(1);
            let boundary = alignment / gcd_u64(alignment, unit);
            let common = gcd_u64(step, boundary);
            step.checked_div(common)?.checked_mul(boundary)
        })
        .unwrap_or(0);
    if step == 0 {
        return 0;
    }
    declared_pages / step * step
}

/// Plan the publisher's shared cache: physical storage ends after the execution
/// rows, while high KV pages are also mapped into every snapshot row. Returning
/// `None` leaves the caller on the old, fully dedicated layout; it never permits
/// a partially backed row.
pub(crate) fn shared_cache_layout(
    plan: &ember_core::LoadPlan,
    layout: &PlaneLayout,
    execution_rows: u64,
    row_capacity: u64,
    alignment: u64,
) -> Option<SharedCacheLayout> {
    if alignment == 0 || execution_rows == 0 || row_capacity < execution_rows {
        return None;
    }
    let pool = plan.buffers.iter().find(|b| b.name == "state_pool")?;
    if pool.shape.len() != 2 || pool.shape[0] < execution_rows || pool.shape[1] == 0 {
        return None;
    }
    let row_bytes = pool.shape[1];
    let continuation = layout
        .entries
        .iter()
        .position(|e| e.name == "continuations" && e.maps)?;
    let planes: Vec<(usize, u64)> = layout
        .entries
        .iter()
        .enumerate()
        .filter(|(at, e)| *at != continuation && e.maps)
        .map(|(at, e)| (at, e.unit_bytes))
        .collect();
    if planes.is_empty() || planes.iter().any(|(_, unit)| *unit == 0) {
        return None;
    }
    // The page-id contract requires one logical page index in every plane, and
    // every plane must lend the same page count: a plane whose page width
    // differs from its neighbours otherwise holds a different number of pages
    // for the same row. Odd per-plane tails stay on the dedicated mapper rather
    // than aliasing only a subset of a model's layers.
    let pages = shared_page_count(&planes, layout.declared.pages, alignment);
    if pages == 0
        || planes
            .iter()
            .any(|(at, unit)| layout.entries[*at].size < pages.saturating_mul(*unit))
    {
        return None;
    }
    let fixed_bytes = execution_rows.checked_mul(row_bytes)?.div_ceil(alignment) * alignment;
    let largest = planes.iter().map(|(_, unit)| *unit).max()?;
    let page_bytes = planes
        .iter()
        .try_fold(0u64, |n, (_, unit)| n.checked_add(*unit))?;
    let eligible: Vec<bool> = planes
        .iter()
        .map(|(_, unit)| alias_plane(*unit, largest, row_bytes, page_bytes, alignment))
        .collect();
    // A snapshot row is backed only by the eligible planes (the dense plane,
    // plus any plane whose granularity fits one row's page cost). Their whole
    // mapped extents are the alias budget; a requested ring that asks for more
    // whole rows than this is clipped here, not silently described by a slot
    // count the device cannot back.
    let alias_bytes = planes
        .iter()
        .zip(&eligible)
        .filter(|(_, eligible)| **eligible)
        .try_fold(0u64, |total, ((_, unit), _)| {
            let bytes = pages.checked_mul(*unit)?;
            total.checked_add(bytes.div_ceil(alignment) * alignment)
        })?;
    let available = fixed_bytes.checked_add(alias_bytes)?;
    // The largest whole-row count the budget backs. `available` is a multiple
    // of `alignment` (both terms are rounded up to it), so
    // `row * row_bytes <= available` is exactly
    // `align_up(row * row_bytes) <= available`; the division states the bound
    // in one step. The old decrement loop was O(requested - backed), and a
    // malformed signed package can declare a huge `snapshots`/`state_pool` row
    // count, which would have spent that many iterations before serving.
    let backed_rows = available / row_bytes;
    let row_capacity = row_capacity
        .min(pool.shape[0])
        .min(backed_rows.max(execution_rows));
    let row_end = row_capacity.checked_mul(row_bytes)?.div_ceil(alignment) * alignment;
    // The ring addresses `[fixed_bytes, row_end)` inside the continuations
    // allocation. `row_end` can exceed the state pool's exact bytes by less
    // than one mapping granule because the pool's rows are rounded up to the
    // granularity `cuMemMap` requires; every allocation is placed on that
    // granularity, so that tail is reserved address space and cannot overlap
    // another mapped allocation. Keep the bound explicit for a future change
    // that stops rounding the allocation extent.
    let continuation_bytes = state_pool_bytes(plan);
    debug_assert!(
        row_end <= continuation_bytes.div_ceil(alignment) * alignment,
        "snapshot ring ends {row_end} B, past the aligned state pool extent"
    );
    let snapshots = row_capacity - execution_rows;
    let mut aliases = vec![u32::MAX..u32::MAX; usize::try_from(snapshots).ok()?];
    let mut cursor = fixed_bytes;
    let mut chunks = Vec::new();
    for (plane, (_, unit)) in planes.iter().enumerate() {
        if !eligible[plane] {
            // A dedicated plane backs the page ids the ring can name, not the
            // whole clamped extent: `pages * unit` is exactly that range, and
            // `shared_page_count` rounded `pages` so this product is a mapping
            // granularity multiple. Mapping `entry.size` instead passed a
            // non-granular extent to cuMemMap, which refuses it with
            // CUDA_ERROR_NOT_SUPPORTED (measured on the 12B: its full-attention
            // planes are 131,072 B pages whose aligned allocation is clamped to
            // 89,391,104 B - not a 2 MiB multiple - and the kernel aborted at
            // kv-5-key).
            let bytes = pages.checked_mul(*unit)?;
            chunks.push(CacheChunk {
                plane,
                offset: 0,
                bytes,
                row_offset: cursor,
                row_bytes: 0,
            });
        }
    }
    let group = if snapshots == 0 {
        pages.max(1)
    } else {
        (row_bytes / page_bytes.max(1) / 8).clamp(1, 32)
    };
    for group_id in (0..pages.div_ceil(group)).rev() {
        let first = group_id * group;
        let last = (first + group).min(pages);
        for (plane, (_, unit)) in planes.iter().enumerate() {
            if !eligible[plane] {
                continue;
            }
            let unit = *unit;
            let offset = first * unit / alignment * alignment;
            let end = if last == pages {
                (last * unit).div_ceil(alignment) * alignment
            } else {
                last * unit / alignment * alignment
            };
            if end == offset {
                continue;
            }
            let bytes = end - offset;
            let mapped = bytes.min(row_end.saturating_sub(cursor));
            if mapped > 0 {
                let first_row = (cursor / row_bytes).max(execution_rows);
                let last_row = (cursor + mapped).div_ceil(row_bytes).min(row_capacity);
                for row in first_row..last_row {
                    let start = offset + (row * row_bytes).saturating_sub(cursor);
                    let end = offset + ((row + 1) * row_bytes).min(cursor + mapped) - cursor;
                    let range = &mut aliases[usize::try_from(row - execution_rows).ok()?];
                    if range.start == u32::MAX {
                        range.end = 0;
                    }
                    range.start = range.start.min(u32::try_from(start / unit).ok()?);
                    range.end = range
                        .end
                        .max(u32::try_from(end.div_ceil(unit).min(pages)).ok()?);
                }
            }
            chunks.push(CacheChunk {
                plane,
                offset,
                bytes,
                row_offset: cursor,
                row_bytes: mapped,
            });
            cursor += mapped;
        }
        if cursor == row_end {
            for (plane, (_, unit)) in planes.iter().enumerate() {
                if !eligible[plane] {
                    continue;
                }
                let bytes = first * unit / alignment * alignment;
                if bytes != 0 {
                    chunks.push(CacheChunk {
                        plane,
                        offset: 0,
                        bytes,
                        row_offset: cursor,
                        row_bytes: 0,
                    });
                }
            }
            break;
        }
    }
    if cursor < row_end {
        return None;
    }
    for (snapshot, range) in aliases.iter_mut().enumerate() {
        if (execution_rows + snapshot as u64 + 1) * row_bytes <= fixed_bytes {
            *range = 0..0;
        } else if range.start >= range.end {
            return None;
        }
    }
    Some(SharedCacheLayout {
        fixed_bytes,
        row_end,
        rows: row_capacity,
        pages,
        chunks,
        aliases,
    })
}

/// Safe reserved VA byte extent for runtime-sized allocation `a`.
///
/// Payload-2 runtime-sized KV allocations keep `Allocation::size == 0` and
/// `Allocation::declared == 0` (`Device::size2 == 0`), while flarepack
/// selector-linked allocations often carry a small placeholder `declared`
/// (e.g. `2 MiB`) and record the real reserved geometry in the linked
/// scheduler buffer's `capacity` ([`PlaneLookup::plane_extent`]).
///
/// Bounding `plane_extent` by the enclosing `plan.reservations` range (when
/// reservations are declared) and by the start of the nearest higher
/// non-peer allocation guarantees Host-NUMA VMM spillover mappings can
/// never cross a `cuMemAddressReserve` boundary or collide with another
/// allocation.
fn reserved_plane_extent(
    plan: &ember_core::LoadPlan,
    lookup: &PlaneLookup<'_>,
    a: &ember_core::plan::Allocation,
    occupied_starts: &[u64],
) -> u64 {
    let mut extent = lookup.plane_extent(a);
    if extent == 0 || a.va == 0 {
        return 0;
    }
    if !plan.reservations.is_empty() {
        let Some(res_limit) = plan.reservations.iter().find_map(|r| {
            let end = r.base.checked_add(r.size)?;
            (r.base <= a.va && a.va < end).then(|| end - a.va)
        }) else {
            return 0;
        };
        extent = extent.min(res_limit);
    }
    let next_idx = occupied_starts.partition_point(|&start| start <= a.va);
    if let Some(&next_va) = occupied_starts.get(next_idx) {
        extent = extent.min(next_va - a.va);
    }
    extent
}

/// Decide the planes a package declares only by address.
///
/// `cap` is the equal per-plane byte ceiling from `capped_plane_bytes...`. The
/// layout converts it to a logical page count ([`logical_page_cap`]) and maps
/// that many pages in **every** plane: a page id names one page in each plane,
/// so a plane with wider pages must receive proportionally more bytes. The
/// earlier equal-byte split made the widest plane the limiter and silently
/// shrank the whole pool (the 32-lane 128k refusal).
pub(crate) fn declared_plane_layout(plan: &ember_core::LoadPlan, cap: u64) -> PlaneLayout {
    let lookup = PlaneLookup::new(plan);
    let entries = lookup.page_table_total;
    let page_cap = lookup.logical_page_cap(plan, cap);
    let mut occupied_starts: Vec<u64> = plan
        .allocations
        .iter()
        .filter(|o| {
            o.va != 0
                && o.memory != ember_core::Memory::Peer
                && (o.size > 0 || lookup.plane_extent(o) > 0)
        })
        .map(|o| o.va)
        .collect();
    occupied_starts.sort_unstable();
    occupied_starts.dedup();
    let mut mapped_allocs: Vec<(u64, u64)> = plan
        .allocations
        .iter()
        .filter(|o| o.size > 0)
        .map(|o| (o.va, o.va + o.size))
        .collect();
    if mapped_allocs.len() > 1 {
        mapped_allocs.sort_unstable_by_key(|&(start, _)| start);
        let mut write = 0usize;
        for read in 1..mapped_allocs.len() {
            let (start, end) = mapped_allocs[read];
            if start <= mapped_allocs[write].1 {
                mapped_allocs[write].1 = mapped_allocs[write].1.max(end);
            } else {
                write += 1;
                mapped_allocs[write] = (start, end);
            }
        }
        mapped_allocs.truncate(write + 1);
    }
    let mut out = PlaneLayout::default();
    let mut declared_pages = u64::MAX;
    for a in &plan.allocations {
        if a.size != 0 || a.va == 0 {
            continue;
        }
        let page_width = lookup.page_width(&a.name);
        let size = lookup.allocation_bytes_with_page_cap(a, entries, page_cap, page_width);
        let overlaps = if size > 0 && !mapped_allocs.is_empty() {
            let end = a.va + size;
            let pos = mapped_allocs.partition_point(|&(start, _)| start < end);
            (pos > 0 && mapped_allocs[pos - 1].1 > a.va) || lookup.shadowed(plan, a)
        } else {
            false
        };
        let maps = size > 0 && !overlaps;
        if overlaps {
            out.declared.covered += 1;
        }
        let declared = reserved_plane_extent(plan, &lookup, a, &occupied_starts);
        out.entries.push(PlaneEntry {
            name: a.name.clone(),
            va: a.va,
            declared,
            size,
            unit_bytes: page_width,
            maps,
        });
        if !maps {
            continue;
        }
        out.declared
            .ranges
            .push((a.name.clone(), a.va, a.va + size));
        if a.name != "continuations" {
            // What the plane can hold in *pages*: `scheduler_page_width` is
            // `capacity / shape[0]`, so a plane mapped to `size` bytes addresses
            // `size / page_width` pages. Sizing and pagination read the same
            // scheduler entry, so the advertised pages never exceed its backing.
            out.declared.page_bytes = page_width;
            let pages = size / page_width;
            out.declared.kv_planes.push(KvPlane {
                va: a.va,
                page_bytes: page_width,
                pages,
                ..Default::default()
            });
            declared_pages = declared_pages.min(pages);
        }
        out.declared.bytes += size;
        out.declared.mapped += 1;
    }
    if declared_pages != u64::MAX {
        out.declared.pages = declared_pages;
        out.declared.vram_pages = declared_pages;
    }
    out
}
