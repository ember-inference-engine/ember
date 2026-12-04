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
/// `boot`/`strict` always clear. `off` keeps the base loader's default (clear
/// unless `EMBER_NO_ZERO_PLANES` is set), so selecting `off` does not silently
/// drop the clears the loader performed before the hygiene flag existed.
pub(crate) fn zero_declared_planes(hygiene: KvHygiene) -> bool {
    zero_declared_planes_for(hygiene, std::env::var("EMBER_NO_ZERO_PLANES").is_ok())
}

pub(crate) fn zero_declared_planes_for(hygiene: KvHygiene, no_zero_planes: bool) -> bool {
    hygiene.zeroes_at_boot() || !no_zero_planes
}

/// Whether the plan's arenas are zeroed this boot.
///
/// `boot`/`strict` always clear. `off` keeps the base loader's default (clear
/// unless `EMBER_NO_ZERO_ARENAS` is set).
pub(crate) fn zero_arenas(hygiene: KvHygiene) -> bool {
    zero_arenas_for(hygiene, std::env::var("EMBER_NO_ZERO_ARENAS").is_ok())
}

pub(crate) fn zero_arenas_for(hygiene: KvHygiene, no_zero_arenas: bool) -> bool {
    hygiene.zeroes_at_boot() || !no_zero_arenas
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

/// Map the planes a package declares only by address.
///
/// A foreign package carries no cache of its own: it declares `layer3.key` and friends
/// as allocations of size 0 at fixed addresses, and the sizes live in the scheduler
/// table under `cache.<name>` or the buffer's `arena_selector` (from which the
/// reference sizes its own VMM). `state_pool` is the same idea for `continuations`.
/// Without mapping them a foreign package faults on its first `kv_write_kernel`,
/// because the plane addresses are baked into the graph's kernel arguments.
///
/// A plane's scheduler capacity describes a whole card of concurrent requests
/// (`[129787, 65536]` on the Qwen3.5 package, 8.5 GiB each, 102 GiB for twelve planes).
/// A request addresses pages through `page_tables`, whose row shape (`shape.last()`)
/// bounds how many it can name; mapping that many pages' worth per plane is the
/// request's real need and keeps the twelve planes inside one card.
pub(crate) fn map_declared_planes(
    cuda: &ember_cuda::Cuda,
    plan: &ember_core::LoadPlan,
    budget: u64,
    state_rows: Option<StateRows>,
    hygiene: KvHygiene,
    boot: &mut BootClear,
) -> Result<Declared> {
    let cap_default: u64 = 2 << 30;
    let free = if budget == 0 {
        cuda.mem_info().ok().map(|(free, _total)| free)
    } else {
        None
    };
    let alignment = cuda.granularity()? as u64;
    // Only the shared layout shrinks the dedicated reservation to its execution
    // rows; a dedicated ring maps the whole state pool and must budget for it.
    let fixed_state_bytes = state_rows
        .filter(|rows| rows.aliased)
        .and_then(|rows| {
            plan.buffers
                .iter()
                .find(|b| b.name == "state_pool")
                .filter(|b| b.shape.len() == 2)
                .map(|b| {
                    rows.execution
                        .saturating_mul(b.shape[1])
                        .div_ceil(alignment)
                        * alignment
                })
        })
        .unwrap_or_else(|| state_pool_bytes(plan));
    let (mut cap, mut clamp) =
        capped_plane_bytes_with_state(plan, cap_default, budget, free, fixed_state_bytes)?;
    let mut layout = declared_plane_layout(plan, cap);
    let requested_rows = state_rows.map(|rows| rows.rows);
    let pool_rows = plan
        .buffers
        .iter()
        .find(|b| b.name == "state_pool")
        .and_then(|b| b.shape.first().copied());
    if let (Some(rows), Some(cap)) = (state_rows, pool_rows) {
        anyhow::ensure!(
            cap >= rows.execution,
            "the state pool has {cap} row(s) but the execution block needs {}; \
             this package cannot stage its live rows",
            rows.execution
        );
    }
    // The state pool is a fixed allocation: a declared ring longer than it is
    // addressed by rows that do not exist, so clip it here. The shared layout
    // applies the second bound (KV alias bytes); the dedicated fallback maps
    // the whole pool and can back exactly `pool_rows`.
    let state_rows = state_rows.map(|rows| crate::session::StateRows {
        rows: pool_rows.map_or(rows.rows, |cap| rows.rows.min(cap.max(rows.execution))),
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
                        "[    NOTE  ] Cache.  snapshot ring clipped to {} rows of the {} \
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
                        "[    NOTE  ] Cache.  snapshot ring clipped to {} rows of the {} \
                         declared: the state pool maps {} row(s)",
                        rows.rows.saturating_sub(rows.execution),
                        requested.saturating_sub(rows.execution),
                        pool_rows.unwrap_or(0)
                    );
                }
            } else if state_rows.is_some_and(|rows| rows.aliased) {
                serve_out!(
                    "[    NOTE  ] Cache.  the KV planes cannot alias a shared ring; the \
                     state pool backs {} dedicated rows",
                    pool_rows.unwrap_or(0)
                );
            }
        }
    }
    if shared.is_none() && fixed_state_bytes != state_pool_bytes(plan) {
        // The reduced reservation was only a hypothesis. A full/unsafe alias
        // geometry must pay for the dedicated pool it is actually about to map.
        (cap, clamp) = capped_plane_bytes(plan, cap_default, budget, free)?;
        layout = declared_plane_layout(plan, cap);
    }
    if let Some((chosen, natural)) = clamp {
        serve_out!(
            "[    NOTE  ] Cache.  {:.2} GiB of declared planes would not fit {:.2} GiB \
             free; clamping the planes to {:.2} GiB",
            natural as f64 / (1024.0 * 1024.0 * 1024.0),
            free.unwrap_or(0) as f64 / (1024.0 * 1024.0 * 1024.0),
            chosen as f64 / (1024.0 * 1024.0 * 1024.0)
        );
    }
    for e in &layout.entries {
        if std::env::var("EMBER_TRACE_PLAN").is_ok() {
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
            "[    OK    ] Cache.  {} snapshot rows alias KV pages; {} dedicated execution rows",
            declared.snapshot_pages.len(),
            execution
        );
    } else {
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
        // Dedicated snapshot rows: the state pool is mapped in full, so rows
        // above the live lanes hold real bytes. An empty alias range means
        // `snapshot_alias_at` returns `None` (no KV page backs the row), while
        // the ring is still addressable and reserved by the prefix allocator.
        if let Some(rows) = state_rows.filter(|rows| !rows.aliased) {
            declared.snapshot_row_lo = i64::try_from(rows.execution).unwrap_or(i64::MAX);
            let ring = rows.rows.saturating_sub(rows.execution);
            declared.snapshot_pages =
                vec![u32::MAX..u32::MAX; usize::try_from(ring).unwrap_or(usize::MAX)];
            serve_out!(
                "[    OK    ] Cache.  {} snapshot rows use dedicated state ({}..={}); no KV aliases",
                declared.snapshot_pages.len(),
                rows.execution,
                rows.rows.saturating_sub(1)
            );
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
                let at = plane
                    .va
                    .checked_add(chunk_start.saturating_mul(plane.page_bytes))
                    .ok_or_else(|| anyhow::anyhow!("strict KV clear address overflows"))?;
                let len = (chunk as usize) * page_bytes;
                dispatch_clear(device, stream, at, len).with_context(|| {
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
                })?;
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
    for plane in planes {
        let at = plane.va + first * plane.page_bytes;
        let len = (pages * plane.page_bytes) as usize;
        dispatch_clear(device, stream, at, len).with_context(|| {
            format!(
                "clearing KV pages {first}..{end} in the plane at {:#x}",
                plane.va
            )
        })?;
    }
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

/// Write one request row of the target page table.
///
/// [`write_page_table`] is the single-request form: it fills the declared
/// capacity starting at row 0. A batch lane must write only its own row, or a
/// later lane's page window would overwrite every sibling's table. The row
/// width comes from the declared shape, never from the whole capacity.
pub(crate) fn write_page_table_row(s: &mut Session, slot: usize, pages: &[i32]) -> Result<()> {
    if pages.is_empty() {
        return Ok(());
    }
    let Some(sched) = s.staging.scheduler_buffers.get("page_tables") else {
        return Ok(());
    };
    let base_va = match &sched.base_va {
        Ok(va) => *va,
        Err(dev) => anyhow::bail!("unknown allocation {dev} for page_tables"),
    };
    let Some(buffer) = s.staging.plan_buffers.get("page_tables") else {
        return Ok(());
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
    let dst = base_va + at as u64;
    #[cfg(target_endian = "little")]
    if pages.len() >= entries {
        s.cuda
            .copy_htod(dst, i32_slice_as_le_bytes(&pages[..entries]))
            .with_context(|| format!("staging page_tables row {slot}"))?;
        return Ok(());
    }
    let bytes = page_table_row_bytes(pages, entries);
    s.cuda
        .copy_htod(dst, &bytes)
        .with_context(|| format!("staging page_tables row {slot}"))?;
    Ok(())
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
