//! Cache-region mapping and snapshot placement.
use super::*;
/// The cache arena a package leaves for the runtime to place: the reservation with no
/// allocations in it, a fixed page size across all planes, and the state row that sits
/// in front of the pages.
#[derive(Debug, Clone)]
pub(crate) struct CacheRegion {
    /// Where page 0 of layer 0 begins.
    pub base: u64,
    /// Bytes one page costs across every plane (`sum` of each plane's page stride).
    pub page_bytes: u64,
    /// How many pages fit the budget.
    pub pages: u64,
    /// State rows the package offers (`memory_capacity[0]`).
    pub states: u64,
    /// Every mapped plane, for a `strict` clear.
    pub planes: Vec<KvPlane>,
}

/// The planes `map_cache_region` would place: a `cache.*` scheduler buffer whose
/// allocation sits at a fixed address with no manifest size.
///
/// Kept pure so a test can compare this set with the VAs `map_declared_planes`
/// maps. For every package ember has served they are the same addresses, which is
/// exactly why the region mapper must not run after the declared-plane mapper
/// (docs/36): it would map each of them a second time.
pub(crate) fn region_planes(plan: &ember_core::LoadPlan) -> Vec<(u64, u64)> {
    let mut planes: Vec<(u64, u64)> = Vec::new(); // (va, bytes per page)
    for b in &plan.buffers {
        let Some(device) = b.device.as_deref() else {
            continue;
        };
        let Some(a) = plan.allocations.iter().find(|a| a.name == device) else {
            continue;
        };
        if b.name.starts_with("cache.") && a.size == 0 && a.va != 0 {
            let unit = match b.shape.first().copied().filter(|n| *n > 0) {
                Some(pages) if b.capacity > 0 => b.capacity.div_ceil(pages),
                _ => b.shape.get(1).copied().unwrap_or(0),
            };
            if unit > 0 {
                planes.push((a.va, unit));
            }
        }
    }
    planes
}

/// Pure page-count and per-plane extent calculation for [`map_cache_region`].
///
/// Sums heterogeneous plane widths (e.g. mixed latent/index or NVFP4 data/scale
/// planes) instead of multiplying the first plane's stride by the plane count,
/// so every plane receives the same logical page count without over-mapping
/// narrow planes.
pub(crate) fn region_plane_layout(
    planes: &[(u64, u64)],
    budget: u64,
) -> Result<(u64, u64, Vec<KvPlane>)> {
    let per_page = planes
        .iter()
        .fold(0u64, |acc, (_, unit)| acc.saturating_add(*unit));
    let pages = budget / per_page.max(1);
    if pages == 0 {
        anyhow::bail!("cache budget {budget} B cannot hold one {per_page}-byte page");
    }
    let mapped = planes
        .iter()
        .map(|(va, unit)| KvPlane {
            va: *va,
            page_bytes: *unit,
            pages,
            ..Default::default()
        })
        .collect();
    Ok((pages, per_page, mapped))
}

/// Place the cache a reference-packed package declares but leaves to the runtime.
///
/// The package names each plane and its address (`layer3.key` at `0x897c0200000`, spaced
/// by its declared capacity) and says how many bytes one page costs (`cache.layer3.key`,
/// shape `[24335, 131072]`). What it does *not* decide is how much of that to map: the
/// declared total here is 95 GiB of planes plus a 5.45 GiB state pool, which does not fit
/// beside 22.4 GiB of weights on a 96 GiB card. The reference runtime solves this the
/// same way - `--kv-cache-limit memory` - by mapping fewer **pages**, never smaller ones,
/// so every plane keeps its address and only `memory_capacity` (a buffer no graph binds)
/// changes. That is why a package can be served at a fraction of its declared capacity.
pub(crate) fn map_cache_region(
    cuda: &ember_cuda::Cuda,
    plan: &ember_core::LoadPlan,
    budget: u64,
    hygiene: KvHygiene,
    boot: &mut BootClear,
) -> Result<Option<CacheRegion>> {
    let planes = region_planes(plan);
    if planes.is_empty() {
        return Ok(None);
    }
    // Pages are the unit of capacity: every plane gets the same count so a page id
    // means the same thing in every mapped plane.
    let states = plan
        .buffers
        .iter()
        .find(|b| b.name == "state_pool")
        .map(|b| b.shape.first().copied().unwrap_or(0))
        .unwrap_or(0);
    let (pages, per_page, mapped) = region_plane_layout(&planes, budget)?;
    // The region mapper did not clear at the base commit, so `off` keeps that
    // behaviour; `boot`/`strict` add the one-time zero pass.
    let zero = hygiene.zeroes_at_boot();
    for plane in &mapped {
        let plane_bytes = plane.pages.saturating_mul(plane.page_bytes);
        cuda.map_at(plane.va, plane_bytes)
            .with_context(|| format!("mapping {} pages at {:#x}", pages, plane.va))?;
        if zero {
            boot.clear(
                cuda,
                plane.va,
                plane_bytes,
                &format!("region plane at {:#x}", plane.va),
            )?;
        }
    }
    // The state pool is small and the graphs address into it directly, so it is mapped
    // whole.
    let pool = plan
        .allocations
        .iter()
        .find(|a| a.name == "continuations")
        .and_then(|a| {
            plan.buffers
                .iter()
                .find(|b| b.name == "state_pool")
                .map(|b| (a.va, b.capacity))
        });
    let mut span = pages.saturating_mul(per_page);
    if let Some((va, size)) = pool {
        if va != 0 && size > 0 {
            // `map_declared_planes` already mapped the head of this pool (the package's
            // `state_pool_bytes`, a few MiB), so map the rest: mapping the whole range
            // again is refused by cuMemMap with CUDA_ERROR_INVALID_VALUE.
            let gran = cuda.granularity()?.max(1) as u64;
            let already = plan
                .state_pool_bytes
                .min(size)
                .div_ceil(gran)
                .saturating_mul(gran);
            let rest = size.saturating_sub(already);
            if rest > 0 {
                let at = va.saturating_add(already);
                cuda.map_at(at, rest)
                    .with_context(|| format!("mapping the state pool {rest} B at {at:#x}"))?;
                if zero {
                    boot.clear(cuda, at, rest, "region state pool")?;
                }
                span = span.saturating_add(rest);
            }
        }
    }
    serve_out!(
        "[    OK    ] Cache.  arena {:.2} GiB: {} planes x {pages} pages ({per_page} B/page), {states} state rows",
        span as f64 / 2f64.powi(30),
        mapped.len(),
    );
    Ok(Some(CacheRegion {
        base: mapped[0].va,
        page_bytes: per_page,
        pages,
        states,
        planes: mapped,
    }))
}

/// What the snapshot pool at `SNAPSHOT_BASE` needs, given the ranges this boot
/// actually mapped.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum SnapshotPool {
    /// Nothing covers the base: map `bytes` there.
    Map { bytes: u64 },
    /// An allocation (usually `continuations`) already covers the base.
    Covered,
    /// A mapped range intersects the pool; mapping it again would overlap.
    Overlaps { name: String, start: u64, end: u64 },
}

/// Decide whether to map the snapshot pool, and what already owns the base.
///
/// The `covered` test is deliberately separate from the mapped ranges: a package
/// that declares `continuations` at the base has an allocation there even when the
/// plane loop mapped nothing (`size == 0` in the manifest), and the ignition shape
/// relies on that. The overlap test uses the ranges actually mapped, because a
/// plane whose manifest size is 0 still occupies its mapped address range - the
/// flarepack shape puts `kv-3-key` exactly at `SNAPSHOT_BASE`, and cuMemMap refuses
/// to map the pool on top of it with `CUDA_ERROR_INVALID_VALUE`.
pub(crate) fn snapshot_pool_decision(
    plan: &ember_core::LoadPlan,
    ranges: &[(String, u64, u64)],
    base: u64,
    pool_floor: u64,
) -> SnapshotPool {
    let covered = plan.allocations.iter().any(|a| {
        let size = if a.name == "continuations" {
            plan.state_pool_bytes
        } else {
            a.size
        };
        size > 0 && a.va <= base && base < a.va + size
    });
    let pool_bytes = pool_floor.max(plan.state_pool_bytes);
    let clash = ranges
        .iter()
        .find(|(_, start, end)| *start < base + pool_bytes && base < *end);
    if let Some((name, start, end)) = clash {
        SnapshotPool::Overlaps {
            name: name.clone(),
            start: *start,
            end: *end,
        }
    } else if covered {
        SnapshotPool::Covered
    } else {
        SnapshotPool::Map { bytes: pool_bytes }
    }
}

/// Format the `[    OK    ] Cache.  [rank R/D: ]memory_capacity = [...]` line.
///
/// The substring `memory_capacity = [<rows> state rows, <pages> pages` is kept
/// verbatim so every gate and harness regex parses both single-rank and
/// multi-rank lines unchanged, while multi-rank boots tag each line with its
/// owning rank so concurrent rank threads cannot scramble attribution.
pub(crate) fn format_memory_capacity_line(
    rank_tag: Option<(usize, usize)>,
    state_rows: i64,
    pages: u64,
    page_bytes: u64,
) -> String {
    let prefix = format_rank_prefix(rank_tag);
    format!(
        "[    OK    ] Cache.  {prefix}memory_capacity = [{state_rows} state rows, {pages} pages of {page_bytes} B]"
    )
}

pub(crate) fn map_cache_and_patch(
    s: &mut Session,
    vmm: Option<&ember_core::VmmPlan>,
    patches: Option<&Path>,
    no_cache: bool,
    plane_budget: u64,
    state_rows: Option<StateRows>,
    hygiene: KvHygiene,
) -> Result<(Option<Declared>, BootClear)> {
    map_cache_and_patch_with_margin(
        s,
        vmm,
        patches,
        no_cache,
        plane_budget,
        state_rows,
        hygiene,
        PLANE_FREE_MARGIN,
        None,
        super::vmm_tier::HostVmmBootContext::default(),
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn map_cache_and_patch_with_margin(
    s: &mut Session,
    vmm: Option<&ember_core::VmmPlan>,
    patches: Option<&Path>,
    no_cache: bool,
    plane_budget: u64,
    state_rows: Option<StateRows>,
    hygiene: KvHygiene,
    free_margin: u64,
    rank_tag: Option<(usize, usize)>,
    host_vmm_ctx: super::vmm_tier::HostVmmBootContext,
) -> Result<(Option<Declared>, BootClear)> {
    let mut boot = BootClear::new();
    let rank_prefix = format_rank_prefix(rank_tag);
    // Two kinds of package, and the difference decides who owns the cache geometry.
    //
    // A package whose scheduler table gives each `kv-<layer>-<kind>` selector a
    // capacity declares its cache: the allocation has size 0 at a fixed address and the
    // capacity is the geometry, so mapping it is reading the package's own declaration.
    // The reference package is the other kind. Its planes sit on the publisher's gb202
    // layout (first plane at `cache::FIRST_BLOCK`, stride `cache::BLOCK_STRIDE`) and its
    // capacities are the *un-aliased* per-layer caches - 3.4 GiB each, 134 GiB for the
    // package - which is more than any card. The runtime instead maps a compressed,
    // page-aliased version and installs it with a patch table, and that is what
    // `cache_planes()` encodes. So the layout is the signal, not the presence of planes.
    let reference_layout = plan_is_reference_layout(&s.plan);
    // The gb202 layout implies the gb202 table: they were captured from the same boot,
    // and the package carries no cache pointers of its own (that is what "the cache
    // lives in the runtime" means). So the reference package keeps working without a
    // flag, while no other package can ever be handed this table - the layout check
    // above is what decides. An explicit --patches still wins.
    const REFERENCE_TABLE: &str = "fixtures/gb202-cache-patches.txt";
    let patches = match patches {
        Some(p) => Some(p),
        None if reference_layout && Path::new(REFERENCE_TABLE).exists() => {
            serve_out!("[    OK    ] Cache.  gb202 layout: using {REFERENCE_TABLE}");
            Some(Path::new(REFERENCE_TABLE))
        }
        None => None,
    };
    // What the declared-plane mapper did, when it ran. The caller needs it for two
    // things an explicit budget used to get wrong: the pages a request may name, and
    // the fact that a region mapper must not run on top of it (docs/36).
    let mut declared: Option<Declared> = None;
    if vmm.is_none() && !reference_layout {
        let declared_planes = map_declared_planes(
            &s.cuda,
            &s.plan,
            plane_budget,
            state_rows,
            hygiene,
            &mut boot,
            free_margin,
            rank_tag,
            host_vmm_ctx,
        )?;
        if declared_planes.mapped > 0 {
            serve_out!(
                "[    OK    ] Cache.  {rank_prefix}{} planes from the package's own geometry, {:.2} GiB \
                 written down in its scheduler table",
                declared_planes.mapped,
                declared_planes.bytes as f64 / (1024.0 * 1024.0 * 1024.0)
            );
        }
        // The scheduler's page capacity is a number the package exported (34 pages on the
        // Qwen3.5 package: the prefill chunk plus two per slot), and the kernels bound
        // every page index by it. The reference runtime overwrites it at boot with the
        // pages it mapped; ember only did that on the `--cache-gib` path, so a package
        // carrying its own planes kept the export value and refused every prompt past 34
        // pages - 4,352 tokens - with the package's own `error 32`, which reads like a
        // model limit rather than a cache one.
        if !no_cache && declared_planes.mapped > 0 && declared_planes.pages > 0 {
            let rows = crate::session::read_i64s(s, "memory_capacity", 2).unwrap_or_default();
            let state_rows = if declared_planes.snapshot_row_lo > 0 {
                // The mapper can clip the requested ring to the state pool and
                // to the aliasable KV bytes, so advertise the rows it actually
                // backed, not the rows the boot asked for.
                Some(
                    declared_planes
                        .snapshot_row_lo
                        .saturating_add(declared_planes.snapshot_pages.len() as i64),
                )
            } else {
                None
            }
            .or_else(|| rows.first().copied())
            .unwrap_or(1)
            .max(1);
            crate::session::write_buffer_i64s(
                s,
                "memory_capacity",
                &[state_rows, declared_planes.pages as i64],
            )?;
            serve_out!(
                "{}",
                format_memory_capacity_line(
                    rank_tag,
                    state_rows,
                    declared_planes.pages,
                    declared_planes.total_page_bytes()
                )
            );
        }
        if patches.is_some() {
            serve_out!(
                "[    NOTE  ] Cache.  patch table not applied: this package carries its own \
                 cache geometry"
            );
        }
        // A foreign package whose graphs walk the snapshot slots still needs that
        // range mapped. The reference layout branch below maps it at
        // `SNAPSHOT_BASE`, but a package that declares its cache geometry by plane
        // never reaches that branch: `init1` then references `0x0880_0000_0000`
        // (and a slot inside it) that no allocation covers, and the first launch of
        // the ladder dies with an illegal memory access that reads as a kernel bug.
        // The package declares how many bytes its state needs; the base is the one
        // its own graphs already name.
        if !no_cache {
            // The snapshot pool's base is rank-local: rank 0's is
            // `SNAPSHOT_BASE`, rank r's is its own `continuations` allocation
            // (the package places one per rank, 1 TiB apart). Using the fixed
            // rank-0 base in a same-process world asks rank r to map a pool on
            // top of rank 0's mapping; `cuMemMap` refuses with
            // CUDA_ERROR_INVALID_VALUE.
            let base = s
                .plan
                .allocations
                .iter()
                .find(|a| a.name == "continuations")
                .map(|a| a.va)
                .filter(|va| *va != 0)
                .unwrap_or(ember_core::cache::SNAPSHOT_BASE);
            let pool_floor: u64 = ember_core::cache::SNAPSHOT_BYTES;
            // A package may put its own cache planes at `SNAPSHOT_BASE` (the
            // flarepack shape does: `kv-3-key` starts exactly there). Mapping the pool
            // on top of a live plane is an overlapping `cuMemMap`, which CUDA reports
            // as `CUDA_ERROR_INVALID_VALUE` - indistinguishable from a bad address -
            // and it took the package down at boot before a single request. The plane
            // has `size == 0` in the manifest, so the decision uses the ranges this
            // boot actually mapped, not the manifest extents.
            match snapshot_pool_decision(&s.plan, &declared_planes.ranges, base, pool_floor) {
                SnapshotPool::Map { bytes } => {
                    s.cuda
                        .map_at(base, bytes)
                        .with_context(|| format!("mapping the snapshot pool at {base:#x}"))?;
                    if hygiene.zeroes_at_boot() {
                        boot.clear(&s.cuda, base, bytes, "snapshot pool")?;
                    }
                    serve_out!(
                        "[    OK    ] Cache.  snapshot pool {bytes} B at {base:#x} (the package declares {} B of state)",
                        s.plan.state_pool_bytes
                    );
                }
                SnapshotPool::Overlaps { name, start, end } => {
                    serve_out!(
                        "[    NOTE  ] Cache.  snapshot pool at {base:#x} is already mapped by {name} \
                         ({start:#x}..{end:#x}); not mapping it on top"
                    );
                }
                SnapshotPool::Covered => {}
            }
        }
        declared = Some(declared_planes);
    }
    if !no_cache {
        if vmm.is_some() {
            // The trace already mapped the cache, paged and aliased: planes at
            // their own VAs *and* pages packed into the pool at the third
            // reservation's base. Re-mapping here would collide with it.
            serve_out!("[    OK    ] Cache.  from the VMM trace");
        } else if reference_layout {
            let t = std::time::Instant::now();
            let mut bytes = 0u64;
            for pl in ember_core::cache_planes() {
                s.cuda
                    .map_at(pl.va, pl.bytes)
                    .with_context(|| format!("mapping cache plane {pl:?}"))?;
                bytes += pl.bytes;
            }
            // The snapshot pool's used depth is a property of the graph family:
            // gb202's own graphs reach 245 MiB, but a package whose walk points
            // further into the pool faults on an unmapped slot that looks like a
            // kernel bug.
            let pool_bytes: u64 = ember_core::cache::SNAPSHOT_BYTES;
            s.cuda
                .map_at(ember_core::cache::SNAPSHOT_BASE, pool_bytes)
                .context("mapping snapshot slots")?;
            // `--kv-hygiene boot|strict` clears the reference layout's planes and
            // snapshot slots once, then fences before any graph is built. This is
            // the same pass a payload-2 declared-plane boot runs; keeping it here
            // means a reference replay and a foreign package get the same guarantee.
            if hygiene.zeroes_at_boot() {
                for pl in ember_core::cache_planes() {
                    boot.clear(&s.cuda, pl.va, pl.bytes, "reference cache plane")?;
                }
                boot.clear(
                    &s.cuda,
                    ember_core::cache::SNAPSHOT_BASE,
                    pool_bytes,
                    "reference snapshot pool",
                )?;
            }
            serve_out!(
                "[    OK    ] Cache.  39 planes + snapshot slots, {:.2} GiB, {:.1}s",
                bytes as f64 / (1u64 << 30) as f64,
                t.elapsed().as_secs_f32()
            );
        }

        // A patch table is a set of host-written words at fixed device addresses: it
        // encodes the cache geometry of the *process it was captured from*. Handing a
        // package someone else's table is not a soft mismatch - cuMemcpyHtoD to an
        // address that is not a cache plane in this plan faults inside libcuda, with
        // no error line (measured: SIGSEGV at the first record's destination, si_code
        // SEGV_ACCERR, backtrace through cuMemcpyHtoD_v2). So check every destination
        // against the planes this process mapped, and refuse the whole table if any
        // one of them is outside. Fail closed, and say which package the table fits.
        if let Some(patches) = patches {
            let text = std::fs::read_to_string(patches)
                .with_context(|| format!("reading patches {}", patches.display()))?;
            let recs = ember_core::parse_patches(&text)?;
            // The destinations are not the planes themselves: a patch record overwrites
            // a pointer *inside a package blob* (the publisher's are in device-543 and
            // device-544), so the addresses that must exist are the plan's allocations.
            // Check those first, then the planes and the pool.
            let mut spans: Vec<(u64, u64)> = s
                .plan
                .allocations
                .iter()
                .filter(|a| a.size > 0)
                .map(|a| (a.va, a.va + a.size))
                .collect();
            spans.extend(
                ember_core::cache_planes()
                    .iter()
                    .map(|pl| (pl.va, pl.va + pl.bytes)),
            );
            let pool: u64 = ember_core::cache::SNAPSHOT_BYTES;
            spans.push((
                ember_core::cache::SNAPSHOT_BASE,
                ember_core::cache::SNAPSHOT_BASE + pool,
            ));
            let outside: Vec<u64> = recs
                .iter()
                .filter(|r| {
                    let hi = r.va + r.bytes.len() as u64;
                    !spans.iter().any(|(lo, end)| r.va >= *lo && hi <= *end)
                })
                .map(|r| r.va)
                .collect();
            if !outside.is_empty() {
                anyhow::bail!(
                    "patch table {} belongs to a different package: {} of {} destinations \
                     are outside the cache planes this process mapped (first {:#x}). A \
                     patch table is the captured cache geometry of one package's boot; \
                     writing it elsewhere faults inside cuMemcpyHtoD. Pass the table \
                     captured for this package, or --no-cache to run without a cache.",
                    patches.display(),
                    outside.len(),
                    recs.len(),
                    outside[0]
                );
            }
            let t = std::time::Instant::now();
            let mut written = 0usize;
            for rec in &recs {
                s.cuda
                    .copy_htod(rec.va, &rec.bytes)
                    .with_context(|| format!("patching {:#x}", rec.va))?;
                written += rec.bytes.len();
            }
            serve_out!(
                "[    OK    ] Patch cache tables.  {} records, {} B, {:.1}s",
                recs.len(),
                written,
                t.elapsed().as_secs_f32()
            );
        } else {
            serve_out!("[    NOTE  ] Cache.  no patch table given (--patches); tables stay as the package wrote them");
        }
        if vmm.is_some() && hygiene.zeroes_at_boot() {
            // The VMM trace owns its own allocation set (including the weights) and
            // has no package-declared cache geometry. Zeroing the whole trace would
            // erase the model. Say so instead of pretending the mode applied.
            serve_err!(
                "[  warn  ] Hygiene.  --kv-hygiene {hygiene} does not clear a VMM trace boot; \
                 the trace maps the publisher's weights and cache as one allocation set"
            );
        }
    }

    if zero_arenas(hygiene) {
        // Everything the plan allocates but the package does not fill: scheduler
        // tables, completion/pending rows, scratch and other arenas. Package payload
        // is the model and host-backed blocks are not ours to write. This runs after
        // the cache mapping so a plane is never double-counted; the two sets are
        // disjoint by construction (declared planes have manifest size 0). A peer
        // allocation's VA is in this plan but its bytes are another rank's memory,
        // so the boot pass must leave it alone.
        let mut zeroed = 0usize;
        let mut bytes = 0u64;
        for a in &s.plan.allocations {
            if !boot_clearable_arena(a) {
                continue;
            }
            boot.clear(&s.cuda, a.va, a.size, &a.name)?;
            zeroed += 1;
            bytes = bytes.saturating_add(a.size);
        }
        // `off` keeps the base loader's one-line arena report; `boot`/`strict`
        // accounted for these bytes in the single `Hygiene.` line `finish` prints.
        if !hygiene.zeroes_at_boot() {
            serve_out!(
                "[    OK    ] Arenas.  zeroed {}, {:.2} GiB",
                zeroed,
                bytes as f64 / (1u64 << 30) as f64
            );
        }
    }

    Ok((declared, boot))
}
