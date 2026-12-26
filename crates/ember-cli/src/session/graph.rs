//! Graph construction and the decode/prefill kernel surface.
use super::*;

/// Whether a catalog row is a kernel the experimental overlay installed.
///
/// A selected target is the operator's measurement. Every other per-boot
/// selection (lane attention, the owned decode step, the phase-3 GEMV, the
/// logits-gather chain) must leave these records exactly as the overlay bound
/// them; a plan that claimed one would silently replace the kernel the overlay
/// was asked to test.
pub(crate) fn overlay_row(row: &ember_core::manifest::CatalogRow) -> bool {
    row.module.starts_with(crate::overlay::MODULE_PREFIX)
}

pub(crate) fn apply_launch_attributes(
    slots: &[ember_core::graph::Slot],
    mut set: impl FnMut(u64, &[u8]) -> Result<()>,
) -> Result<()> {
    for slot in slots {
        set(slot.index, &slot.blob)?;
    }
    Ok(())
}

pub(crate) fn build_graph_with(
    s: &mut Session,
    g: &ember_core::Graph,
    name: &str,
    limit: usize,
    skip: &[usize],
    start: usize,
) -> Result<u64> {
    build_graph_with_attn(s, g, name, limit, skip, start, false, None, false, None)
}

/// The M22 decode-attention entry point, loaded at most once per session.
///
/// The package's cubin carries no kernel that stages one K/V tile for several
/// query heads, so this one ships as driver-JIT'ed PTX (`decode_attn`). A
/// driver that will not load it leaves every decode attention node on the
/// package's own `attn_split_kernel` with its own split count: the fallback is
/// the pre-change launch, never a broken one.
pub(crate) fn ember_decode_kernel(s: &mut Session) -> Option<ember_cuda::Function> {
    if !s.decode_heads_tried {
        s.decode_heads_tried = true;
        let image = crate::decode_attn::image();
        if let Err(e) = s
            .stack_limit
            .ensure_for_unverified_ptx(&s.cuda, crate::decode_attn::MODULE)
        {
            serve_err!(
                "[  warn  ] Attention. could not restore stack limit for decode heads kernel: {e}"
            );
            return None;
        }
        match s.cuda.load_module(&image) {
            Ok(module) => {
                s.modules
                    .insert(crate::decode_attn::MODULE.to_string(), module);
                serve_out!("[    OK    ] Attention. decode heads kernel loaded (driver PTX JIT)");
            }
            Err(e) => serve_err!(
                "[  warn  ] Attention. decode heads kernel unavailable, keeping the \
                 package's attn_split_kernel: {e}"
            ),
        }
    }
    let module = s.modules.get(crate::decode_attn::MODULE)?;
    s.cuda.function(module, crate::decode_attn::KERNEL).ok()
}

/// The phase-3 DSV41 FP8 GEMV entry point, loaded at most once per session.
///
/// The kernel is device code the package's cubin does not carry, so it ships as
/// driver-JIT'ed PTX (`prefill_batch.ptx`, generated from flarepack's
/// `kernels/dsv41_fp8_gemv_phase3.cu`). A driver that will not load it leaves
/// every `dsv41_fp8_gemv_kernel` node on the publisher's kernel: the fallback
/// is the pre-change launch, never a broken one.
pub(crate) fn ember_prefill_batch_kernel(s: &mut Session) -> Option<ember_cuda::Function> {
    if !s.prefill_batch_tried {
        s.prefill_batch_tried = true;
        if let Err(e) = s
            .stack_limit
            .ensure_for_unverified_ptx(&s.cuda, crate::prefill_batch::MODULE)
        {
            serve_err!(
                "[  warn  ] Prefill batch.  could not restore stack limit for phase-3 DSV41 FP8 GEMV: {e}"
            );
            return None;
        }
        match s.cuda.load_module(&crate::prefill_batch::image()) {
            Ok(module) => {
                s.modules
                    .insert(crate::prefill_batch::MODULE.to_string(), module);
                serve_out!(
                    "[    OK    ] Prefill batch.  phase-3 DSV41 FP8 GEMV loaded \
                     (driver PTX JIT)"
                );
            }
            Err(e) => serve_err!(
                "[  warn  ] Prefill batch.  phase-3 DSV41 FP8 GEMV unavailable, keeping \
                 the publisher's dsv41_fp8_gemv_kernel: {e}"
            ),
        }
    }
    let module = s.modules.get(crate::prefill_batch::MODULE)?;
    s.cuda.function(module, crate::prefill_batch::KERNEL).ok()
}

/// The three phase-5 step kernels from one driver-JIT'ed PTX module.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DecodeBatchKernels {
    pub split: ember_cuda::Function,
    pub combine: ember_cuda::Function,
    pub gemv: ember_cuda::Function,
}

/// The phase-5 multi-row decode kernels, loaded at most once per session.
///
/// The image carries the split/fold attention pair, the checkpoint's activation
/// quantizer and both FP8 GEMV entries. The serve path only needs the split,
/// fold and batched GEMV; the quantizer stays the package's node because it is
/// the same kernel. A driver that will not JIT the image leaves every node on
/// the package's kernels: the fallback is the pre-change launch.
pub(crate) fn ember_decode_batch_kernels(s: &mut Session) -> Option<DecodeBatchKernels> {
    if !s.decode_batch_tried {
        s.decode_batch_tried = true;
        if let Err(e) = s
            .stack_limit
            .ensure_for_unverified_ptx(&s.cuda, crate::decode_batch::MODULE)
        {
            serve_err!(
                "[  warn  ] Decode step.  could not restore stack limit for phase-5 multi-row kernels: {e}"
            );
            return None;
        }
        match s.cuda.load_module(&crate::decode_batch::image()) {
            Ok(module) => {
                s.modules
                    .insert(crate::decode_batch::MODULE.to_string(), module);
                serve_out!(
                    "[    OK    ] Decode step.  phase-5 multi-row kernels loaded \
                     (driver PTX JIT)"
                );
            }
            Err(e) => serve_err!(
                "[  warn  ] Decode step.  phase-5 multi-row kernels unavailable, keeping \
                 the package's split/fold and FP8 kernels: {e}"
            ),
        }
    }
    let module = s.modules.get(crate::decode_batch::MODULE)?;
    let split = s
        .cuda
        .function(module, crate::decode_batch::SPLIT_KERNEL)
        .ok()?;
    let combine = s
        .cuda
        .function(module, crate::decode_batch::COMBINE_KERNEL)
        .ok()?;
    let gemv = s
        .cuda
        .function(module, crate::decode_batch::GEMV_BATCHED_KERNEL)
        .ok()?;
    Some(DecodeBatchKernels {
        split,
        combine,
        gemv,
    })
}

/// Map (or grow) one dedicated partials band for M22.
///
/// The package's own `attn_partials` band is exactly its baked 32-split plan
/// for 8 rows; pointing a 128-split fold at it reads/writes 12.6 MB past the
/// declared buffer. The band is mapped once and reused by every variant; a
/// later, larger plan grows it, while already-built graphs keep the old range.
pub(crate) fn decode_partials_band(s: &mut Session, bytes: u64) -> Result<u64> {
    if let Some((va, size)) = s.decode_band {
        if size >= bytes {
            return Ok(va);
        }
    }
    let gran = s.cuda.granularity()? as u64;
    let size = bytes.max(1).div_ceil(gran) * gran;
    let va = s
        .cuda
        .reserve(size, 0)
        .with_context(|| format!("reserving {size} B decode partials band"))?;
    s.cuda
        .map_at(va, size)
        .with_context(|| format!("mapping {size} B decode partials band at {va:#x}"))?;
    s.decode_band = Some((va, size));
    serve_out!("[    OK    ] Attention. decode partials band {size} B at {va:#x}");
    Ok(va)
}

/// The package's page/state/KV dtypes must be the ones the split ABI reads.
///
/// The activation buffers are not named in the scheduler table, so the dtype
/// evidence is the package's own page table, row/consumed/live rows and K/V
/// planes. Missing or unexpected declarations fail closed. An `attn_partials`
/// scheduler row, when a package declares one, must be float32.
pub(crate) fn decode_dtype_ok(s: &Session) -> bool {
    let dtype_width = |name: &str, want: &[&str]| {
        s.plan
            .buffers
            .iter()
            .find(|b| b.name == name)
            .is_some_and(|b| want.contains(&b.dtype.as_str()))
    };
    let page_ok = s
        .plan
        .buffers
        .iter()
        .find(|b| b.name == "page_tables")
        .is_some_and(|b| ember_core::plan::dtype_width(&b.dtype) == 4);
    let state_ok = dtype_width("row_slot_ids", &["int32", "uint32"])
        && dtype_width("live_rows", &["int32", "uint32"])
        && dtype_width("consumed_tokens", &["int64", "uint64"]);
    let kv_ok =
        s.plan
            .buffers
            .iter()
            .any(|b| b.name.ends_with(".main_k_cache") && b.dtype == "bfloat16" && b.capacity > 0)
            && s.plan.buffers.iter().any(|b| {
                b.name.ends_with(".main_v_cache") && b.dtype == "bfloat16" && b.capacity > 0
            });
    let partials_ok = s
        .plan
        .buffers
        .iter()
        .filter(|b| b.name == "attn_partials")
        .all(|b| b.dtype == "float32");
    page_ok && state_ok && kv_ok && partials_ok
}

pub(crate) fn decode_node_view<'a>(
    node: &'a ember_core::graph::Node,
    row: &'a ember_core::CatalogRow,
) -> crate::decode_attn::NodeView<'a> {
    crate::decode_attn::NodeView {
        args: &node.args,
        grid: node.grid,
        block: node.block,
        kinds: &row.kinds,
    }
}

/// The M22 split/combine plan a graph would use at `final_pos`.
///
/// Shared by `build_graph_with_attn` and the boot ladder so a cache hit runs
/// the exact plan a cold build would have selected. An empty plan means every
/// split/combine node keeps the package's own pair.
pub(crate) fn decode_plan_for(
    s: &Session,
    g: &ember_core::Graph,
    final_pos: u64,
) -> crate::decode_attn::Plan {
    let mut splits = Vec::new();
    let mut combines = Vec::new();
    for record in &g.records {
        let ember_core::Record::Node(node) = record else {
            continue;
        };
        let Some(row) = s.dir.catalog.get(node.catalog as usize) else {
            continue;
        };
        if s.overlay.is_some() && overlay_row(row) {
            continue;
        }
        if row.function == "attn_split_kernel" {
            splits.push(decode_node_view(node, row));
        } else if row.function == "attn_combine_kernel" {
            combines.push(decode_node_view(node, row));
        }
    }
    crate::decode_attn::plan(
        splits.into_iter(),
        combines.into_iter(),
        final_pos,
        decode_dtype_ok(s),
    )
}

/// Plan stability per position bucket, for the boot ladder's key seeding.
///
/// A bucket's cache key names only the bucket, so the boot may seed it only
/// when every position the bucket can receive selects the same plan. The range
/// is `(bucket / 2, bucket]` (position 0 belongs to bucket 1). The split count
/// is monotonic in position, so comparing the plan at both ends proves the
/// whole range: equal endpoints mean every intermediate position agrees.
pub(crate) fn decode_plan_geometries(
    s: &mut Session,
    g: &ember_core::Graph,
    buckets: &[u64],
) -> Vec<crate::decode_ladder::BucketPlan> {
    use crate::decode_ladder::BucketPlan;
    // Without the driver-JIT'ed heads kernel the builder never patches a node,
    // so every bucket is position-independent.
    if ember_decode_kernel(s).is_none() {
        return vec![BucketPlan::Empty; buckets.len()];
    }
    let mut splits = Vec::new();
    let mut combines = Vec::new();
    for record in &g.records {
        let ember_core::Record::Node(node) = record else {
            continue;
        };
        let Some(row) = s.dir.catalog.get(node.catalog as usize) else {
            continue;
        };
        if s.overlay.is_some() && overlay_row(row) {
            continue;
        }
        if row.function == "attn_split_kernel" {
            splits.push(decode_node_view(node, row));
        } else if row.function == "attn_combine_kernel" {
            combines.push(decode_node_view(node, row));
        }
    }
    let dtype_ok = decode_dtype_ok(s);
    buckets
        .iter()
        .map(|bucket| {
            let low = if *bucket <= 1 { 0 } else { bucket / 2 + 1 };
            let low_plan = crate::decode_attn::plan(
                splits.iter().copied(),
                combines.iter().copied(),
                low,
                dtype_ok,
            );
            let high_plan = crate::decode_attn::plan(
                splits.iter().copied(),
                combines.iter().copied(),
                *bucket,
                dtype_ok,
            );
            crate::decode_ladder::bucket_plan(
                (!low_plan.is_empty()).then_some(low_plan.geometry.as_str()),
                (!high_plan.is_empty()).then_some(high_plan.geometry.as_str()),
            )
        })
        .collect()
}

/// Published together, only after the loaded function matches the signed row.
#[derive(Clone)]
pub(crate) struct CheckedKernel<F> {
    pub(crate) func: F,
    pub(crate) widths: std::sync::Arc<[usize]>,
}

/// Session-wide cache of resolved CUDA kernel handles, parameter width
/// tables, configured dynamic shared-memory ceilings, lane-attention kernel
/// lookups, row-0 GEMV kernel lookup, and static device allocation addresses.
///
/// Package modules in `Session.modules` are loaded once at `Session::open`
/// and never unloaded or replaced, and CUDA
/// `CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES` persists on each
/// `CUfunction` for the lifetime of its module. Persisting this cache across
/// all ~158+ graph builds replaces repeated `cuModuleGetFunction`,
/// `cuFuncGetParamInfo`, and `cuFuncSetAttribute` driver calls with O(1)
/// indexed lookups.
pub(crate) struct KernelMetaCacheInner<F> {
    /// Function handles already resolved during `apply_catalog_attributes` (or
    /// first graph build), avoiding duplicate `cuModuleGetFunction` calls and
    /// per-node `Session.modules` HashMap string lookups on cached rows.
    resolved_funcs: Vec<Option<F>>,
    checked_funcs: Vec<Option<CheckedKernel<F>>>,
    smem: Vec<u32>,
    lane_funcs: std::collections::HashMap<String, Option<F>>,
    gemv_row0: Option<Option<F>>,
    device_info: Option<std::collections::HashMap<String, (u64, bool)>>,
}

impl<F> Default for KernelMetaCacheInner<F> {
    fn default() -> Self {
        Self {
            resolved_funcs: Vec::new(),
            checked_funcs: Vec::new(),
            smem: Vec::new(),
            lane_funcs: std::collections::HashMap::new(),
            gemv_row0: None,
            device_info: None,
        }
    }
}

impl<F: Copy> KernelMetaCacheInner<F> {
    pub(crate) fn new(catalog_len: usize) -> Self {
        Self {
            resolved_funcs: vec![None; catalog_len],
            checked_funcs: vec![None; catalog_len],
            smem: vec![0; catalog_len],
            lane_funcs: std::collections::HashMap::new(),
            gemv_row0: None,
            device_info: None,
        }
    }

    pub(crate) fn ensure_catalog_len(&mut self, len: usize) {
        if self.resolved_funcs.len() < len {
            self.resolved_funcs.resize(len, None);
        }
        if self.checked_funcs.len() < len {
            self.checked_funcs.resize(len, None);
        }
        if self.smem.len() < len {
            self.smem.resize(len, 0);
        }
    }

    /// Walk `catalog`'s signed function attributes once at boot, applying every
    /// `(id, value)` pair in catalog order while pre-seeding `resolved_funcs`
    /// with each resolved handle and `smem` with every applied
    /// `CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES` (`id == 8`) ceiling.
    ///
    /// If multiple catalog rows name the same `(module, function)` and a later
    /// row overwrites attribute 8, every previously seeded index for that
    /// function is synchronized to the last applied value so `smem` never
    /// overstates the driver's configured ceiling.
    pub(crate) fn seed_from_catalog_attributes(
        &mut self,
        catalog: &[ember_core::CatalogRow],
        mut resolve_func: impl FnMut(&ember_core::CatalogRow) -> Option<F>,
        mut set_attr: impl FnMut(&ember_core::CatalogRow, F, i32, i32) -> Result<()>,
    ) -> Result<usize> {
        self.ensure_catalog_len(catalog.len());
        let mut smem_rows_by_func: std::collections::HashMap<(&str, &str), Vec<usize>> =
            std::collections::HashMap::new();
        apply_catalog_attributes_indexed(catalog, |cat_idx, row, attributes| {
            let Some(func) = resolve_func(row) else {
                return Ok(0);
            };
            self.resolved_funcs[cat_idx] = Some(func);
            for attribute in attributes {
                set_attr(row, func, attribute.id as i32, attribute.value)?;
                if attribute.id == CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES {
                    let configured = u32::try_from(attribute.value).unwrap_or(0);
                    self.smem[cat_idx] = configured;
                    let key = (row.module.as_str(), row.function.as_str());
                    let indices = smem_rows_by_func.entry(key).or_default();
                    for &prev in indices.iter() {
                        self.smem[prev] = configured;
                    }
                    if !indices.contains(&cat_idx) {
                        indices.push(cat_idx);
                    }
                }
            }
            Ok(attributes.len())
        })
    }

    /// Whether `cat_idx` already has a resolved or ABI-checked function handle
    /// from an immutable loaded module in `Session.modules`.
    #[inline]
    pub(crate) fn has_known_func(&self, cat_idx: usize) -> bool {
        self.checked_funcs.get(cat_idx).is_some_and(Option::is_some)
            || self
                .resolved_funcs
                .get(cat_idx)
                .is_some_and(Option::is_some)
    }

    /// Return an already-resolved function handle for `cat_idx` without issuing
    /// another `cuModuleGetFunction` call.
    #[inline]
    pub(crate) fn resolved_or_checked_func(&self, cat_idx: usize) -> Option<F> {
        if let Some(Some(kernel)) = self.checked_funcs.get(cat_idx) {
            Some(kernel.func)
        } else {
            self.resolved_funcs.get(cat_idx).copied().flatten()
        }
    }

    /// Return the ABI-checked function handle for `cat_idx`, reusing any
    /// handle pre-seeded during `seed_from_catalog_attributes` (so
    /// `resolve_func` / `cuModuleGetFunction` is skipped on pre-seeded rows)
    /// and running `check_abi` once per used catalog row.
    #[inline]
    pub(crate) fn resolve_checked_func_with<E>(
        &mut self,
        cat_idx: usize,
        resolve_func: impl FnOnce() -> std::result::Result<F, E>,
        check_abi: impl FnOnce(F) -> Result<std::sync::Arc<[usize]>>,
    ) -> Result<std::result::Result<F, E>> {
        if let Some(kernel) = &self.checked_funcs[cat_idx] {
            return Ok(Ok(kernel.func));
        }
        let func = if let Some(f) = self.resolved_funcs[cat_idx] {
            f
        } else {
            match resolve_func() {
                Ok(f) => {
                    self.resolved_funcs[cat_idx] = Some(f);
                    f
                }
                Err(e) => return Ok(Err(e)),
            }
        };
        let widths = check_abi(func)?;
        self.checked_funcs[cat_idx] = Some(CheckedKernel { func, widths });
        Ok(Ok(func))
    }

    #[inline]
    pub(crate) fn record_smem_if_needed<E>(
        &mut self,
        cat_idx: usize,
        need: u32,
        set: impl FnOnce(u32) -> std::result::Result<(), E>,
    ) -> std::result::Result<bool, E> {
        if cat_idx >= self.smem.len() {
            self.smem.resize(cat_idx + 1, 0);
        }
        if self.smem[cat_idx] < need {
            set(need)?;
            self.smem[cat_idx] = need;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    #[inline]
    pub(crate) fn resolve_lane_func_with(
        &mut self,
        module_name: &str,
        resolve: impl FnOnce() -> Option<F>,
    ) -> Option<F> {
        if let Some(&cached) = self.lane_funcs.get(module_name) {
            cached
        } else {
            let resolved = resolve();
            self.lane_funcs.insert(module_name.to_string(), resolved);
            resolved
        }
    }

    #[inline]
    pub(crate) fn resolve_gemv_row0_with(
        &mut self,
        resolve: impl FnOnce() -> Option<F>,
    ) -> Option<F> {
        if let Some(cached) = self.gemv_row0 {
            cached
        } else {
            let resolved = resolve();
            self.gemv_row0 = Some(resolved);
            resolved
        }
    }

    /// Probe whether any catalog row naming `attn_paged_kernel` belongs to a
    /// loaded module exporting `attn_prefill_kernel`, warming `lane_funcs` on
    /// every probed module.
    ///
    /// Graph building (`build_graph_with_attn_inner`) only ever resolves
    /// `attn_prefill_kernel` from `row.module` on `attn_paged_kernel` rows;
    /// filtering by the catalog avoids scanning all loaded cubins (10,804+ per
    /// rank on Payload-2 DSV41 packages) when `attn_paged_kernel` is absent.
    pub(crate) fn probe_lane_attn_available<M>(
        &mut self,
        catalog: &[ember_core::manifest::CatalogRow],
        modules: &std::collections::HashMap<String, M>,
        mut resolve: impl FnMut(&M) -> Option<F>,
    ) -> bool {
        let mut seen: std::collections::HashSet<&str> = std::collections::HashSet::new();
        let mut found = false;
        for row in catalog {
            if row.function != "attn_paged_kernel" {
                continue;
            }
            if !seen.insert(row.module.as_str()) {
                continue;
            }
            let func = self.resolve_lane_func_with(row.module.as_str(), || {
                modules.get(row.module.as_str()).and_then(&mut resolve)
            });
            if func.is_some() {
                found = true;
            }
        }
        found
    }

    /// Resolve `bf16_gemv_row0_t64_kernel` only when the catalog actually
    /// declares `bf16_gemv_vec_t64_kernel`, probing those modules first and
    /// falling back to remaining loaded modules only if needed.
    ///
    /// Packages without `bf16_gemv_vec_t64_kernel` can never apply `gemv_row0`
    /// to any node, so they cache `None` with zero `cuModuleGetFunction` calls.
    pub(crate) fn resolve_gemv_row0_for_catalog<M>(
        &mut self,
        catalog: &[ember_core::manifest::CatalogRow],
        modules: &std::collections::HashMap<String, M>,
        mut resolve: impl FnMut(&M) -> Option<F>,
    ) -> Option<F> {
        self.resolve_gemv_row0_with(|| {
            let mut candidate_modules: std::collections::HashSet<&str> =
                std::collections::HashSet::new();
            for row in catalog {
                if row.function == "bf16_gemv_vec_t64_kernel" {
                    candidate_modules.insert(row.module.as_str());
                }
            }
            if candidate_modules.is_empty() {
                return None;
            }
            for &name in &candidate_modules {
                if let Some(m) = modules.get(name) {
                    if let Some(f) = resolve(m) {
                        return Some(f);
                    }
                }
            }
            modules.iter().find_map(|(name, m)| {
                if candidate_modules.contains(name.as_str()) {
                    None
                } else {
                    resolve(m)
                }
            })
        })
    }

    #[inline]
    pub(crate) fn device_info(
        &mut self,
        devices: &[ember_core::Device],
    ) -> &std::collections::HashMap<String, (u64, bool)> {
        self.device_info.get_or_insert_with(|| {
            let mut map = std::collections::HashMap::with_capacity(devices.len());
            for d in devices {
                map.entry(d.name.clone())
                    .or_insert((d.va, d.memory == ember_core::Memory::Peer));
            }
            map
        })
    }

    #[cfg(test)]
    pub(crate) fn has_device_info(&self) -> bool {
        self.device_info.is_some()
    }

    /// Snapshot the catalog-indexed function, ABI-checked width, smem, and
    /// lane-attention tables so scoped worker threads can build `CUgraph`
    /// templates in parallel without touching `Session`.
    pub(crate) fn snapshot_for_parallel(
        &mut self,
        catalog_len: usize,
    ) -> (Vec<Option<F>>, Vec<Option<CheckedKernel<F>>>, Vec<u32>) {
        self.ensure_catalog_len(catalog_len);
        (
            self.resolved_funcs.clone(),
            self.checked_funcs.clone(),
            self.smem.clone(),
        )
    }

    pub(crate) fn snapshot_lane_funcs(&self) -> std::collections::HashMap<String, Option<F>> {
        self.lane_funcs.clone()
    }

    /// Merge newly resolved functions, ABI-checked widths, raised
    /// dynamic-smem ceilings, and lane-attention lookups discovered during a
    /// parallel graph-build pass back into the session cache.
    pub(crate) fn merge_parallel_updates(
        &mut self,
        resolved: impl IntoIterator<Item = (usize, F)>,
        checked: impl IntoIterator<Item = (usize, CheckedKernel<F>)>,
        smem: impl IntoIterator<Item = (usize, u32)>,
        lane_funcs: impl IntoIterator<Item = (String, Option<F>)>,
    ) {
        for (idx, func) in resolved {
            if idx >= self.resolved_funcs.len() {
                self.resolved_funcs.resize(idx + 1, None);
            }
            if self.resolved_funcs[idx].is_none() {
                self.resolved_funcs[idx] = Some(func);
            }
        }
        for (idx, kernel) in checked {
            if idx >= self.checked_funcs.len() {
                self.checked_funcs.resize(idx + 1, None);
            }
            if self.checked_funcs[idx].is_none() {
                self.checked_funcs[idx] = Some(kernel);
            }
        }
        for (idx, ceiling) in smem {
            if idx >= self.smem.len() {
                self.smem.resize(idx + 1, 0);
            }
            if ceiling > self.smem[idx] {
                self.smem[idx] = ceiling;
            }
        }
        for (module, func) in lane_funcs {
            self.lane_funcs.entry(module).or_insert(func);
        }
    }
}

pub(crate) type KernelMetaCache = KernelMetaCacheInner<ember_cuda::Function>;

/// A built uninstantiated `CUgraph` template ready for one or more
/// `cuGraphInstantiate*` calls (so speculative twins instantiate directly from
/// the primary speculative ladder's template without re-reading, re-lowering,
/// or rebuilding the graph).
pub(crate) struct BuiltCudaGraph {
    pub(crate) graph: u64,
    pub(crate) name: String,
    pub(crate) peer_bind: bool,
    pub(crate) all_binds_built: bool,
    pub(crate) flags: Option<u64>,
    pub(crate) keep_graph: bool,
}

/// Destroy a retained `CUgraph` template unless capture/profiler policy pins it.
pub(crate) fn destroy_built_graph(cuda: &ember_cuda::Cuda, built: BuiltCudaGraph) {
    if !built.keep_graph {
        let _ = cuda.graph_destroy(built.graph);
    }
}

/// Instantiate a built `CUgraph` template into an executable `CUgraphExec` and
/// register its copy-order and capture metadata.
pub(crate) fn instantiate_built_graph(s: &mut Session, built: &BuiltCudaGraph) -> Result<u64> {
    let exec =
        super::seed_profile::measure("instantiate", Some(&built.name), || match built.flags {
            Some(flags) => s.cuda.graph_instantiate_with_flags(built.graph, flags),
            None => s.cuda.graph_instantiate(built.graph),
        })?;
    s.cuda
        .register_copy_graph(exec, &built.name, built.peer_bind, built.all_binds_built);
    if built.peer_bind {
        serve_out!(
            "[    OK    ] Peer-copy graph.  {}: host DMA excluded across TP ranks",
            built.name
        );
    }
    if let Some(capture) = s.capture.as_ref() {
        capture.register_exec(exec, built.graph);
    }
    Ok(exec)
}

/// Build and instantiate a plain graph, optionally returning its `CUgraph`
/// template so a subsequent speculative twin can instantiate directly from it
/// without re-building nodes, edges, or argument arenas.
pub(crate) fn build_graph_with_template(
    s: &mut Session,
    g: &ember_core::Graph,
    name: &str,
    retain_template: bool,
) -> Result<(u64, Option<BuiltCudaGraph>)> {
    build_graph_with_attn_inner(
        s,
        g,
        name,
        usize::MAX,
        &[],
        0,
        false,
        None,
        false,
        None,
        retain_template,
    )
}

/// The full-input prefill attention the package's own cubin also exports.
///
/// A package's module is one cubin containing every flarepack kernel; the
/// catalog row the graph names is only the publisher's *choice*. For
/// head_dim 512 the publisher's `attn_paged_kernel` fallback walks the causal
/// range once per (row, head) with a block-wide reduction per key, while
/// `attn_prefill_kernel` in the same cubin walks it once per 8 rows with a
/// 32-position K/V tile in shared memory (measured 3.7-4.0x faster at
/// 4k-131k keys, `docs/long-context-speed-2026-10-30.md`).
///
/// The substitution is opt-in, text/media-free only, and never invented:
/// unless the loaded module resolves `attn_prefill_kernel`, the catalog
/// function is used unchanged. The lane kernel reads ImageRightContext as
/// `int32` where the package's buffer is `int64`, so its graph passes a null
/// `right`; a request with an image span must keep the paged graph (the policy
/// in `serve` selects the variant by request shape).
pub(crate) fn build_graph_with_attn(
    s: &mut Session,
    g: &ember_core::Graph,
    name: &str,
    limit: usize,
    skip: &[usize],
    start: usize,
    lane_attn: bool,
    decode: Option<crate::decode_attn::Request>,
    patch_gemv: bool,
    owned_decode: Option<&[crate::decode_batch::Row]>,
) -> Result<u64> {
    let (exec, _) = build_graph_with_attn_inner(
        s,
        g,
        name,
        limit,
        skip,
        start,
        lane_attn,
        decode,
        patch_gemv,
        owned_decode,
        false,
    )?;
    Ok(exec)
}

#[allow(clippy::too_many_arguments)]
fn build_graph_with_attn_inner(
    s: &mut Session,
    g: &ember_core::Graph,
    name: &str,
    limit: usize,
    skip: &[usize],
    start: usize,
    lane_attn: bool,
    decode: Option<crate::decode_attn::Request>,
    patch_gemv: bool,
    owned_decode: Option<&[crate::decode_batch::Row]>,
    retain_template: bool,
) -> Result<(u64, Option<BuiltCudaGraph>)> {
    // The experimental overlay is applied at the loader seam, where the
    // authenticated source blob and the rank-lowered executable are both in
    // hand: its node digests pin the package record bodies, which argument
    // lowering rewrites. The session's preflight cached the transformed graph,
    // and `load_graph_for_launch` returns that copy before reading the package.
    // A signed kindle asset and an experiment claim the same records; the boot
    // refuses the combination before device work, and a build that reaches
    // here must not apply one plan on top of the other.
    if s.overlay.is_some() && s.kindle.is_some() {
        bail!(
            "graph {name}: a signed kindle plan and an experimental overlay both claim this \
             graph; refusing to mix them"
        );
    }
    // A signed kindle overlay replaces whole nodes, not just a launch shape.
    // The plan is computed once per graph and either every matched node is
    // rewritten or the graph keeps its package kernels. `require` is the
    // development arm: a plan error is a boot failure, never a silent mix.
    let kindle_plan = if s.kindle_mode == crate::kindle::Mode::Off {
        None
    } else if let Some(loaded) = &s.kindle {
        match crate::kindle::plan_graph(loaded, name, g, &s.dir.catalog) {
            Ok(plan) => plan,
            Err(error) if s.kindle_mode == crate::kindle::Mode::Require => {
                bail!("kindle overlay refused graph {name}: {error:#}")
            }
            Err(error) => {
                serve_err!("[  warn  ] Kindle. graph {name} keeps the package kernels: {error:#}");
                None
            }
        }
    } else {
        None
    };
    // Fail-closed is a boot line, not a silent fallback: a graph the overlay
    // selected but could not cover keeps the package node and says so once.
    if kindle_plan.is_none() {
        if let Some(loaded) = &s.kindle {
            let selected = loaded.overlay.rules.iter().any(|rule| {
                rule.graphs()
                    .iter()
                    .any(|pattern| crate::kindle::matches_graph(name, pattern))
            });
            if selected && s.kindle_mode != crate::kindle::Mode::Off {
                serve_err!(
                    "[  warn  ] Kindle. graph {name} keeps the package node: no launch-sequence node was covered"
                );
            }
        }
    }
    // The launch-flag policy for the whole boot.
    let launch_flags = ember_cuda::launch_flags()?;
    let kindle_graph;
    let g = match kindle_plan {
        Some(plan) => {
            serve_out!(
                "[    OK    ] Kindle. {name}: {} fused pair(s), {} batched node(s), {} launch-sequence node(s), {} routed chain(s), {} replaced node(s), {} record(s) removed",
                plan.stats.fused_pairs,
                plan.stats.batched_nodes,
                plan.stats.sequence_nodes,
                plan.stats.routed_nodes,
                plan.stats.replaced_nodes,
                plan.stats.removed_nodes
            );
            kindle_graph = plan.graph;
            &kindle_graph
        }
        None => g,
    };
    // The records the overlay owns, by non-edge ordinal. This is the set every
    // other per-boot selection must not rewrite; it stays empty with no
    // overlay, so the shipped path does not scan.
    let overlay_records: std::collections::BTreeSet<usize> = if s.overlay.is_none() {
        std::collections::BTreeSet::new()
    } else {
        let mut records = std::collections::BTreeSet::new();
        let mut ordinal = 0usize;
        for record in &g.records {
            if matches!(record, ember_core::Record::Edge(_)) {
                continue;
            }
            if let ember_core::Record::Node(node) = record {
                if s.dir
                    .catalog
                    .get(node.catalog as usize)
                    .is_some_and(overlay_row)
                {
                    records.insert(ordinal);
                }
            }
            ordinal += 1;
        }
        records
    };
    // D2 (`docs/498` §3.2): every signed collective gets one departure-fence
    // node after it. The plan is built below, after the logits-gather decision,
    // so the record the fast chain replaces can be dropped from it. `full`
    // refuses a truncated diagnostic build because the missing collectives
    // would leave the world's counters at different heights.
    if crate::deterministic::is_full(s.deterministic)
        && (limit != usize::MAX || !skip.is_empty() || start != 0)
    {
        anyhow::bail!(
            "Determinism. full refuses a truncated graph build ({name}: start {start}, \
             {} skipped kernel(s), limit {limit}): every collective needs its fence",
            skip.len()
        );
    }
    // Phase-5: one selection per kernel class. Attention claims the phase-5
    // split/fold pair only when it validates; the final logits GEMV claims the
    // contiguous GEMV run at the graph's producer end only when it is the
    // frozen DSV41 ABI and baked for these rows. A fused foreign attention (the
    // real DSV41 package) therefore leaves the package attention untouched but
    // no longer blocks the final GEMV class. The graph's own `decodeN` width is
    // still a hard bound; the module is loaded only after a class is claimed, so
    // a package with no matching nodes never pays for the image.
    let owned_plan = match owned_decode {
        None => None,
        Some(rows) => match crate::decode_batch::graph_width(name) {
            None => {
                serve_err!(
                    "[  warn  ] Decode step.  {name} is not a decodeN graph; keeping the \
                     package's kernels"
                );
                None
            }
            Some(declared) => {
                match crate::decode_batch::select_graph(
                    g,
                    &s.dir.catalog,
                    declared,
                    rows.len() as u32,
                ) {
                    Ok(selection) if selection.claimed() => match ember_decode_batch_kernels(s) {
                        Some(kernels) => {
                            serve_out!(
                                "[    OK    ] Decode step.  {name}: {} split/fold pair(s), {} \
                                     final logits GEMV node(s) on the Ember-owned kernels for {} \
                                     row(s){}",
                                selection.split.len(),
                                selection.gemv.len(),
                                rows.len(),
                                if selection.n == 0 {
                                    String::new()
                                } else {
                                    format!(", n {}", selection.n)
                                }
                            );
                            for kept in &selection.kept_package {
                                serve_err!(
                                    "[  warn  ] Decode step.  {name}: {kept} stays on the \
                                         package's kernels"
                                );
                            }
                            Some((selection, kernels))
                        }
                        None => None,
                    },
                    Ok(selection) => {
                        for kept in &selection.kept_package {
                            serve_err!(
                                "[  warn  ] Decode step.  {name} keeps the package's kernels: \
                                 {kept}"
                            );
                        }
                        None
                    }
                    Err(refusal) => {
                        serve_err!(
                            "[  warn  ] Decode step.  {name} keeps the package's kernels: {}",
                            refusal.reason()
                        );
                        None
                    }
                }
            }
        },
    };
    if let Some((selection, _)) = owned_plan.as_ref() {
        for patch in selection
            .split
            .iter()
            .chain(selection.combine.iter())
            .chain(selection.gemv.iter())
        {
            if overlay_records.contains(&patch.index) {
                bail!(
                    "graph {name}: record {} is an overlay target and would be replaced by the \
                     owned decode step; select one path for a record",
                    patch.index
                );
            }
        }
    }
    let (nn, ne, nb, nm) = g.counts();
    // Full delivery is ordered by the captured wait, not by host timing. A
    // consuming graph that lost its wait (a diagnostic split, a different
    // capture) would let `_lookup` race the transfer stream, so refuse it by
    // name rather than serve rows whose order is not enforced.
    if s.engram_ready_graphs.contains(name) && !s.engram_ready_events.is_empty() {
        let seen: std::collections::HashSet<&str> =
            g.event_waits().map(|wait| wait.event.as_str()).collect();
        for event in &s.engram_ready_events {
            if !seen.contains(event.as_str()) {
                bail!(
                    "graph {name} consumes Engram but has no captured readiness wait for \
                     {event}; --engram full cannot order its rows"
                );
            }
        }
    }
    let t = std::time::Instant::now();
    // A speculative/MTP packed-row graph is excluded before any selection:
    // its rows are not one lane each and row0 must never be broadcast. No
    // production request is packed today (MTPDENSESTEP: `Request::new` takes
    // no packed bit and a captured speculative launch passes `None`), so this
    // filter is latent rather than live.
    let decode_request = if owned_plan.is_some() {
        None
    } else {
        decode.filter(|request| !request.packed_rows())
    };
    // M22: a decode graph's split-KV attention, planned once from its split and
    // combine nodes. This is one atomic decision: the PTX module must load, the
    // package's dtypes must match the ABI, a split and its fold must agree on
    // geometry and split count, and the dedicated partials band must be mapped
    // before any node is patched. If any step fails, `None` leaves every node on
    // the package's original split/combine pair.
    let (decode_kernel, decode_plan, decode_band) = match decode_request {
        None => (None, None, None),
        Some(request) => match ember_decode_kernel(s) {
            None => {
                serve_err!(
                    "[  warn  ] Attention. decode heads unavailable; every decode node keeps \
                     the package's split/combine pair"
                );
                (None, None, None)
            }
            Some(kernel) => {
                let plan = decode_plan_for(s, g, request.final_pos());
                if plan.is_empty() {
                    (None, None, None)
                } else {
                    match decode_partials_band(s, plan.max_bytes) {
                        Ok(band) if plan.fits(band) => {
                            if crate::serve_log::trace_heads_enabled() {
                                serve_err!(
                                    "[ heads ] band {band:#x}, plan {} ({} B needed)",
                                    plan.geometry,
                                    plan.max_bytes
                                );
                            }
                            (Some(kernel), Some(plan), Some(band))
                        }
                        Ok(band) => {
                            serve_err!(
                                "[  warn  ] Attention. decode partials band {band:#x} is too \
                                 small for {} B; keeping the package's split/combine pair",
                                plan.max_bytes
                            );
                            (None, None, None)
                        }
                        Err(e) => {
                            serve_err!(
                                "[  warn  ] Attention. decode partials band unavailable ({e}); \
                                 keeping the package's split/combine pair"
                            );
                            (None, None, None)
                        }
                    }
                }
            }
        },
    };
    // M22: with exactly one live lane the decode graph's GEMVs compute the same
    // row 8 times. The package's cubin also exports `bf16_gemv_row0_t64_kernel`,
    // which walks row 0 once and broadcasts it to the graph's capacity rows: the
    // same 8-argument ABI, the same grid, the same fp32 accumulation order per
    // row, so row 0 is bit-identical and rows 1..7 are simply not stale garbage
    // any more. `Request::row0` checks the actual live-row count and the node's
    // `m`, and packed-row graphs are already excluded above.
    let gemv_row0 = decode_request
        .filter(|_| owned_plan.is_none())
        .filter(|request| crate::decode_attn::row0_allowed(name, request.live_rows(), false, 1))
        .and_then(|_| {
            let cuda = &s.cuda;
            let catalog = &s.dir.catalog;
            let modules = &s.modules;
            s.kernel_meta
                .resolve_gemv_row0_for_catalog(catalog, modules, |m| {
                    cuda.function(m, "bf16_gemv_row0_t64_kernel").ok()
                })
        });
    // The phase-3 DSV41 FP8 GEMV is one atomic selection over every
    // `dsv41_fp8_gemv_kernel` node in this graph: either every node has the
    // frozen eight-argument ABI and the PTX module loads, or no node is
    // patched. A graph with half its GEMVs on one kernel is a kernel mix the
    // cache key does not describe, and its per-row result would depend on
    // which half a row happened to touch.
    let gemv_patches = if owned_plan.is_none() && patch_gemv && start == 0 && skip.is_empty() {
        let views: Vec<crate::decode_attn::NodeView<'_>> = g
            .records
            .iter()
            .filter_map(|record| match record {
                ember_core::Record::Node(node) => {
                    let row = s.dir.catalog.get(node.catalog as usize)?;
                    (crate::prefill_batch::is_gemv(&row.function) && !overlay_row(row))
                        .then(|| decode_node_view(node, row))
                }
                _ => None,
            })
            .collect();
        crate::prefill_batch::select_gemvs(&views)
    } else {
        None
    };
    let gemv_plan = gemv_patches.and_then(|patches| {
        ember_prefill_batch_kernel(s).map(|kernel| {
            serve_out!(
                "[    OK    ] Prefill batch.  {} DSV41 FP8 GEMV node(s) patched to the \
                 phase-3 batched kernel",
                patches.len()
            );
            (kernel, patches)
        })
    });
    // The logits all-gather is decided per site: the site's hot node has the
    // 38-argument ABI, its batch is the site's row count, its shard is the
    // site's frozen layout, its output feeds at least the site's consumer
    // floor (three on a dense target gather, one on a speculative target above
    // one row and on the draft site), and no other record references that
    // output in a form the builder cannot rewrite. Each site's four
    // one-destination copy launches and the rendezvous are a chain, so a
    // truncated or suffix build must not claim it (`limit`/`skip` are
    // diagnostic builds, never the serving graph). Every decision is recorded
    // for the one boot line; a site the chain does not cover keeps the signed
    // node.
    let gather_plan = if start == 0 && skip.is_empty() && limit == usize::MAX {
        let selection = if let Some(buffers) = s.logits_gather.as_ref() {
            let devices: Vec<crate::logits_gather::DeviceRange<'_>> = s
                .dir
                .devices
                .iter()
                .map(|device| crate::logits_gather::DeviceRange {
                    name: &device.name,
                    va: device.va,
                })
                .collect();
            crate::logits_gather::plan_for(Some(buffers), g, &s.dir.catalog, &devices, name)
        } else {
            Ok(None)
        };
        match selection {
            Ok(Some(selection)) => {
                // A gather chain rewrites the gather node, its consumers and
                // the binds that address the old buffer. Any of those being an
                // overlay target would replace the kernel under measurement.
                for plan in &selection.plans {
                    let touched = std::iter::once(plan.index)
                        .chain(plan.consumers.iter().map(|(index, _)| *index))
                        .chain(plan.binds.iter().map(|bind| bind.index));
                    for index in touched {
                        if overlay_records.contains(&index) {
                            bail!(
                                "graph {name}: record {index} is an overlay target and would be \
                                 rewritten by the logits gather chain; select a different overlay target"
                            );
                        }
                    }
                }
                for (site, refusal) in &selection.refusals {
                    serve_err!(
                        "[  warn  ] Logits gather. {name}: {} keeps the package's AllGatherHeads: {}",
                        site.label(),
                        refusal.reason()
                    );
                }
                if selection.is_empty() {
                    crate::logits_gather::record(s, name, crate::logits_gather::Route::Package);
                    if crate::logits_gather::covers(name, s.logits_gather.as_ref())
                        && selection.refusals.is_empty()
                    {
                        serve_err!(
                            "[  warn  ] Logits gather. {name} keeps the package's AllGatherHeads: \
                             no hot 38-argument gather with the graph's row count"
                        );
                    }
                    None
                } else {
                    match crate::logits_gather::kernels(s) {
                        Some(kernels) => {
                            crate::logits_gather::record(
                                s,
                                name,
                                crate::logits_gather::Route::Fast,
                            );
                            for plan in &selection.plans {
                                serve_out!("{}", crate::logits_gather::claim_line(name, plan));
                            }
                            Some((selection.plans, kernels))
                        }
                        None => {
                            crate::logits_gather::record(
                                s,
                                name,
                                crate::logits_gather::Route::Package,
                            );
                            None
                        }
                    }
                }
            }
            Ok(None) => {
                crate::logits_gather::record(s, name, crate::logits_gather::Route::Package);
                if crate::logits_gather::covers(name, s.logits_gather.as_ref()) {
                    serve_err!(
                        "[  warn  ] Logits gather. {name} keeps the package's AllGatherHeads: \
                         no hot 38-argument gather with the graph's row count"
                    );
                }
                None
            }
            Err(refusal) => {
                crate::logits_gather::record(s, name, crate::logits_gather::Route::Package);
                serve_err!(
                    "[  warn  ] Logits gather. {name} keeps the package's AllGatherHeads: {}",
                    refusal.reason()
                );
                None
            }
        }
    } else {
        None
    };
    // D2's plan is built after the gather decision: each claimed fast gather
    // replaces its `AllGatherHeadsLaunch` record, so every claimed record is
    // dropped from the fence plan. The 1-row sampling broadcast and any site
    // that kept the package node are fenced in place.
    let fence_plan = if crate::deterministic::is_full(s.deterministic) {
        let mut plan = crate::deterministic::plan(g, &s.dir.catalog, s.deterministic)?;
        if let Some((gathers, _)) = gather_plan.as_ref() {
            for gather in gathers {
                plan = plan.without(gather.index);
            }
        }
        if !plan.is_empty() {
            serve_out!(
                "[    OK    ] Determinism. {name}: {} departure-fence site(s) per launch",
                plan.len()
            );
        }
        Some(plan)
    } else {
        None
    };
    // D3's fail-closed half, at the same seam as the fence plan: a `full`
    // build must prove every MoE phase-2 node atom-free. The dynamic
    // signature every prefill graph of this package binds scatters its routed
    // experts with `REDG.E.ADD.BF16x2`, so its output is CTA-order-dependent
    // — the one arithmetic hazard the D2 departure fence cannot cover, and
    // the divergence the #511 A1 re-run measured at the prefill sampling
    // launch. The two-pass substitute is not built; the refusal is the
    // designed behaviour, never a silent nondeterministic launch.
    if crate::deterministic::is_full(s.deterministic) {
        let moe = crate::deterministic::moe(g, &s.dir.catalog, s.deterministic)?;
        if !moe.is_empty() {
            serve_out!(
                "[    OK    ] Determinism. {name}: moe phase-2 {}",
                moe.summary()
            );
        }
    }
    let shadow_probe_plan = if let Some(probe) = s.shadow_probe.as_ref() {
        let plan =
            crate::dual_mode::shadow_probe::plan_graph_probes(g, &s.dir.catalog, &s.plan, probe)?;
        Some(plan)
    } else {
        None
    };
    let mut gemv_used = 0usize;
    let graph = s.cuda.graph_create()?;
    // Release the uninstantiated `CUgraph` template once `cuGraphInstantiate*`
    // has cloned it (and on any error unwind), freeing host/driver graph memory
    // across all pre-instantiated graphs. Keep the template alive when
    // `EMBER_CAPTURE` is active so `LiveCapture::graphs` handle keys cannot be
    // reused by the driver, and on success under `EMBER_PROFILER_SAFE` so
    // `cuGraphDestroy` never races another rank's CUPTI-traced build.
    struct GraphTemplateGuard {
        cuda: std::rc::Rc<ember_cuda::Cuda>,
        graph: u64,
        keep: bool,
    }
    impl Drop for GraphTemplateGuard {
        fn drop(&mut self) {
            if !self.keep {
                let _ = self.cuda.graph_destroy(self.graph);
            }
        }
    }
    let mut graph_guard = GraphTemplateGuard {
        cuda: std::rc::Rc::clone(&s.cuda),
        graph,
        keep: s.capture.is_some(),
    };
    // One kernel and one argument block serve every fence in this graph: the
    // four published VAs, this rank and the spin bound are identical for every
    // site, and the counters (not the arguments) name the barrier instance.
    let fence = match (&fence_plan, s.fence) {
        (Some(plan), Some(buffer)) if !plan.is_empty() => {
            let kernel = crate::deterministic::kernel(s)?;
            let args = ember_cuda::AlignedArgs::new(&buffer.args())?;
            Some((kernel, args))
        }
        (Some(plan), None) if !plan.is_empty() => {
            anyhow::bail!(
                "Determinism. graph {name} has {} collective(s) but no departure-fence buffer",
                plan.len()
            );
        }
        _ => None,
    };
    let shadow_probe_kernel = match &shadow_probe_plan {
        Some(plan) if !plan.is_empty() => Some(crate::dual_mode::shadow_probe::resolve_kernel(
            &s.cuda, &s.modules,
        )?),
        _ => None,
    };
    let mut shadow_probes_added = 0usize;
    let mut pending_probe_joins: Vec<(u64, usize)> = Vec::new();
    // Edges index **records**, not kernel nodes: bind and meta records occupy
    // slots in the same index space (max edge index 1688 == 1595 + 90 + 5 - 1).
    let mut record_node: Vec<Option<u64>> = Vec::with_capacity(nn + nb + nm);
    // A record may emit a chain (the fast logits gather is four copy kernels
    // plus a rendezvous). Incoming edges must enter the first node and
    // outgoing edges leave the last, so the chain is a single record with an
    // internal order and the graph's dependencies stay intact.
    let mut record_first: Vec<Option<u64>> = Vec::with_capacity(nn + nb + nm);
    let mut arg_scratch = ember_cuda::AlignedArgs::default();
    let mut unresolved = 0usize;
    let mut nodes_added = 0usize;
    let mut built_binds = 0;
    let mut peer_bind = false;
    let mut overlay_nodes_added = 0usize;
    let mut skipped = Vec::new();
    let mut fences_added = 0usize;
    let mut attributes_applied = 0usize;
    let mut attr_id_mask = 0u64;
    let mut attr_id_overflow: Option<std::collections::BTreeSet<u64>> = None;
    // Hoist per-graph environment switches and build O(1) lookup tables once
    // before the record loop (up to ~10,700 nodes per graph).
    let trace_heads = crate::serve_log::trace_heads_enabled();
    let dump_node_ranges: Option<Vec<(usize, usize)>> =
        crate::serve_log::dump_node_env().map(|v| {
            v.split(',')
                .filter_map(|p| {
                    let p = p.trim();
                    match p.split_once('-') {
                        Some((a, b)) => Some((a.parse().ok()?, b.parse().ok()?)),
                        None => {
                            let n: usize = p.parse().ok()?;
                            Some((n, n))
                        }
                    }
                })
                .collect()
        });
    let dump_buffer: Option<&str> = dump_node_ranges
        .as_ref()
        .and_then(|_| crate::serve_log::dump_buffer_env());
    let skip_set: Option<std::collections::HashSet<usize>> =
        (!skip.is_empty()).then(|| skip.iter().copied().collect());
    let mut owned_split_by_idx: std::collections::HashMap<usize, usize> =
        std::collections::HashMap::new();
    let mut owned_combine_by_idx: std::collections::HashMap<usize, usize> =
        std::collections::HashMap::new();
    let mut owned_gemv_by_idx: std::collections::HashMap<usize, usize> =
        std::collections::HashMap::new();
    if let Some((selection, _)) = owned_plan.as_ref() {
        owned_split_by_idx.reserve(selection.split.len());
        for (pos, patch) in selection.split.iter().enumerate() {
            owned_split_by_idx.entry(patch.index).or_insert(pos);
        }
        owned_combine_by_idx.reserve(selection.combine.len());
        for (pos, patch) in selection.combine.iter().enumerate() {
            owned_combine_by_idx.entry(patch.index).or_insert(pos);
        }
        owned_gemv_by_idx.reserve(selection.gemv.len());
        for (pos, patch) in selection.gemv.iter().enumerate() {
            owned_gemv_by_idx.entry(patch.index).or_insert(pos);
        }
    }
    let mut gather_plan_by_idx: std::collections::HashMap<usize, usize> =
        std::collections::HashMap::new();
    let mut gather_consumer_idx: std::collections::HashSet<usize> =
        std::collections::HashSet::new();
    if let Some((plans, _)) = gather_plan.as_ref() {
        for (pos, plan) in plans.iter().enumerate() {
            gather_plan_by_idx.entry(plan.index).or_insert(pos);
            for (idx, _) in &plan.consumers {
                gather_consumer_idx.insert(*idx);
            }
        }
    }
    s.kernel_meta.ensure_catalog_len(s.dir.catalog.len());
    let engram_ready_graph = s.engram_ready_graphs.contains(name);

    for r in &g.records {
        match r {
            ember_core::Record::Edge(_) => continue,
            ember_core::Record::Node(node) => {
                let i = record_node.len();
                // A suffix launch skips everything before `start` but still
                // counts it, so kernel ordinals stay absolute.
                if nodes_added < start {
                    if overlay_records.contains(&i) {
                        bail!(
                            "graph {name}: diagnostic start {start} excludes overlay target \
                             record {i}; the selected replacement must be built"
                        );
                    }
                    record_node.push(None);
                    record_first.push(None);
                    nodes_added += 1;
                    continue;
                }
                if skip_set
                    .as_ref()
                    .is_some_and(|set| set.contains(&nodes_added))
                {
                    if overlay_records.contains(&i) {
                        bail!(
                            "graph {name}: diagnostic skip excludes overlay target record {i}; \
                             the selected replacement must be built"
                        );
                    }
                    skipped.push(i);
                    record_node.push(None);
                    record_first.push(None);
                    nodes_added += 1;
                    continue;
                }
                let cat_idx = node.catalog as usize;
                let row = s.dir.catalog.get(cat_idx).ok_or_else(|| {
                    anyhow::anyhow!("record {i}: catalog {} out of range", node.catalog)
                })?;
                let overlay_owned = overlay_row(row);
                // Package modules in `Session.modules` are immutable once loaded,
                // so a catalog row already present in `s.kernel_meta` proved its
                // module exists; skip the per-node String HashMap probe on the
                // ~1.69M-node/rank steady-state graph-build loop.
                let mut module_opt: Option<&ember_cuda::Module> = None;
                if !s.kernel_meta.has_known_func(cat_idx) {
                    let Some(m) = s.modules.get(&row.module) else {
                        if overlay_owned {
                            bail!(
                                "graph {name}: overlay target record {i} names module {} which this \
                                 session did not load",
                                row.module
                            );
                        }
                        unresolved += 1;
                        record_node.push(None);
                        record_first.push(None);
                        continue;
                    };
                    module_opt = Some(m);
                }
                // A package's cubin carries every flarepack kernel, not only
                // the function its catalog names. For a 512-wide full-attention
                // prefill the lane kernel is the same computation with a shared
                // K/V tile; use it when the module exports it. The paged
                // fallback stays the answer for decode, sliding windows, and any
                // package whose cubin lacks the lane entry point.
                if let Some((plans, kernels)) = gather_plan.as_ref() {
                    if let Some(&plan_pos) = gather_plan_by_idx.get(&i) {
                        let plan = &plans[plan_pos];
                        let mut previous: Option<u64> = None;
                        let mut first: Option<u64> = None;
                        for destination in 0..crate::logits_gather::WORLD {
                            let args = plan.dst_args(destination);
                            let aligned = arg_scratch.pack(&args)?;
                            let id = s
                                .cuda
                                .graph_add_kernel_ref(
                                    graph,
                                    previous.as_slice(),
                                    &kernels.dst,
                                    [
                                        crate::logits_gather::DST_GRID[0] as u32,
                                        crate::logits_gather::DST_GRID[1] as u32,
                                        crate::logits_gather::DST_GRID[2] as u32,
                                    ],
                                    [
                                        crate::logits_gather::DST_BLOCK[0] as u32,
                                        crate::logits_gather::DST_BLOCK[1] as u32,
                                        crate::logits_gather::DST_BLOCK[2] as u32,
                                    ],
                                    0,
                                    aligned,
                                    None,
                                )
                                .map_err(|e| {
                                    anyhow::anyhow!(
                                        "record {i} fast logits gather dst {destination}: {e}"
                                    )
                                })?;
                            if first.is_none() {
                                first = Some(id);
                            }
                            previous = Some(id);
                        }
                        let args = plan.rendezvous_args();
                        let aligned = arg_scratch.pack(&args)?;
                        let last = s
                            .cuda
                            .graph_add_kernel_ref(
                                graph,
                                previous.as_slice(),
                                &kernels.rendezvous,
                                crate::logits_gather::RENDEZVOUS_GRID.map(|n| n as u32),
                                crate::logits_gather::RENDEZVOUS_BLOCK.map(|n| n as u32),
                                0,
                                aligned,
                                None,
                            )
                            .map_err(|e| {
                                anyhow::anyhow!("record {i} fast logits gather rendezvous: {e}")
                            })?;
                        let mut tail = crate::logits_gather::repeat_logits::arm_snapshot(
                            &s.cuda,
                            &mut s.logits_gather,
                            graph,
                            name,
                            plan,
                            last,
                        )?;
                        // Verification arm: the package gather and compare, never serving.
                        if crate::logits_gather::verify_enabled() {
                            serve_err!(
                                "[ verify ] {name}: adding the package gather and compare for {} row(s)",
                                plan.rows
                            );
                            if let Some(compare) = kernels.compare {
                                let Some(old_func) =
                                    s.kernel_meta.resolved_or_checked_func(cat_idx).or_else(|| {
                                        let m =
                                            module_opt.or_else(|| s.modules.get(&row.module))?;
                                        s.cuda.function(m, &row.function).ok()
                                    })
                                else {
                                    bail!("record {i}: the verification gather did not resolve");
                                };
                                let aligned = arg_scratch.pack(&node.args)?;
                                let old_id = s
                                    .cuda
                                    .graph_add_kernel_ref(
                                        graph,
                                        &[tail],
                                        &old_func,
                                        [
                                            node.grid[0] as u32,
                                            node.grid[1] as u32,
                                            node.grid[2] as u32,
                                        ],
                                        [
                                            node.block[0] as u32,
                                            node.block[1] as u32,
                                            node.block[2] as u32,
                                        ],
                                        node.shared as u32,
                                        aligned,
                                        None,
                                    )
                                    .map_err(|e| {
                                        anyhow::anyhow!(
                                            "record {i} verification package gather: {e}"
                                        )
                                    })?;
                                for slot in &node.slots {
                                    s.cuda.graph_set_kernel_attribute(
                                        old_id, slot.index, &slot.blob,
                                    )?;
                                }
                                // `plan` came from `logits_gather::select`,
                                // which only builds one from a node whose
                                // 38-argument ABI parsed (`gather_abi`), so
                                // index 1 exists.
                                let old_out = u64::from_le_bytes(
                                    node.args[1].as_slice().try_into().unwrap_or([0u8; 8]),
                                );
                                let count = plan.rows as u64
                                    * crate::logits_gather::WORLD as u64
                                    * u64::from(plan.local_packs);
                                let verify_args = vec![
                                    plan.local.to_le_bytes().to_vec(),
                                    old_out.to_le_bytes().to_vec(),
                                    (count as u32).to_le_bytes().to_vec(),
                                    plan.verify.to_le_bytes().to_vec(),
                                ];
                                let aligned = arg_scratch.pack(&verify_args)?;
                                tail = s
                                    .cuda
                                    .graph_add_kernel_ref(
                                        graph,
                                        &[old_id],
                                        &compare,
                                        [
                                            crate::logits_gather::DST_GRID[0] as u32,
                                            crate::logits_gather::DST_GRID[1] as u32,
                                            crate::logits_gather::DST_GRID[2] as u32,
                                        ],
                                        [
                                            crate::logits_gather::DST_BLOCK[0] as u32,
                                            crate::logits_gather::DST_BLOCK[1] as u32,
                                            crate::logits_gather::DST_BLOCK[2] as u32,
                                        ],
                                        0,
                                        aligned,
                                        None,
                                    )
                                    .map_err(|e| {
                                        anyhow::anyhow!(
                                            "record {i} logits verification compare: {e}"
                                        )
                                    })?;
                            }
                        }
                        record_first.push(first);
                        record_node.push(Some(tail));
                        nodes_added += 1;
                        if nodes_added >= limit {
                            break;
                        }
                        continue;
                    }
                }
                let lane_shape =
                    if lane_attn && !overlay_owned && row.function == "attn_paged_kernel" {
                        lane_prefill_shape(&node.args)
                    } else {
                        None
                    };
                let lane_func = lane_shape.and_then(|_| {
                    let cuda = &s.cuda;
                    let modules = &s.modules;
                    s.kernel_meta
                        .resolve_lane_func_with(row.module.as_str(), || {
                            let m = module_opt.or_else(|| modules.get(&row.module))?;
                            cuda.function(m, "attn_prefill_kernel").ok()
                        })
                });
                let mut grid = node.grid;
                let mut block = node.block;
                let mut shared = node.shared;
                let mut lane_args: Option<Vec<Vec<u8>>> = None;
                let mut decode_args: Option<Vec<Vec<u8>>> = None;
                let mut owned_decode_args: Option<&[Vec<u8>]> = None;
                let mut decode_func = None;
                let mut gemv_args: Option<&[Vec<u8>]> = None;
                let mut gemv_func = None;
                // A consumer of either claimed gather reads its replacement
                // buffer at the same offset. Only whole 8-byte arguments are
                // rewritten; the logits pointer is never inside a descriptor.
                // A node that reads both outputs has each plan's rewrites
                // merged: an argument a plan changed from the node's own value
                // is that plan's relocated address.
                let gather_consumer_args: Option<Vec<Vec<u8>>> = if gather_consumer_idx.contains(&i)
                {
                    gather_plan.as_ref().and_then(|(plans, _)| {
                        let mut merged: Option<Vec<Vec<u8>>> = None;
                        for plan in plans {
                            let Some((_, args)) =
                                plan.consumers.iter().find(|(index, _)| *index == i)
                            else {
                                continue;
                            };
                            match &mut merged {
                                None => merged = Some(args.clone()),
                                Some(current) => {
                                    for (slot, arg) in args.iter().enumerate() {
                                        if arg != &node.args[slot] {
                                            current[slot] = arg.clone();
                                        }
                                    }
                                }
                            }
                        }
                        merged
                    })
                } else {
                    None
                };
                let owned = owned_plan.as_ref();
                let owned_kernels = owned.map(|(_, kernels)| *kernels);
                let owned_split = owned.and_then(|(selection, _)| {
                    owned_split_by_idx.get(&i).map(|&pos| &selection.split[pos])
                });
                let owned_combine = owned.and_then(|(selection, _)| {
                    owned_combine_by_idx
                        .get(&i)
                        .map(|&pos| &selection.combine[pos])
                });
                let owned_gemv = owned.and_then(|(selection, _)| {
                    owned_gemv_by_idx.get(&i).map(|&pos| &selection.gemv[pos])
                });
                let view = decode_node_view(node, row);
                if let (Some(kernels), Some(patch)) = (owned_kernels, owned_gemv) {
                    gemv_func = Some(kernels.gemv);
                    gemv_args = Some(patch.args.as_slice());
                    grid = patch.grid;
                    block = patch.block;
                    shared = u64::from(patch.shared);
                }
                if let Some((kernel, patches)) = gemv_plan.as_ref() {
                    if !overlay_owned && crate::prefill_batch::is_gemv(&row.function) {
                        let patch = patches.get(gemv_used).ok_or_else(|| {
                            anyhow::anyhow!(
                                "record {i}: the GEMV plan has fewer patches than nodes"
                            )
                        })?;
                        gemv_used += 1;
                        gemv_func = Some(*kernel);
                        gemv_args = Some(patch.args.as_slice());
                        grid = patch.grid;
                        block = patch.block;
                        shared = u64::from(patch.shared);
                    }
                }
                let func = if let (Some(kernels), Some(_)) = (owned_kernels, owned_gemv) {
                    kernels.gemv
                } else if let (Some(kernels), Some(patch)) = (owned_kernels, owned_split) {
                    grid = patch.grid;
                    block = patch.block;
                    shared = u64::from(patch.shared);
                    owned_decode_args = Some(patch.args.as_slice());
                    kernels.split
                } else if let (Some(kernels), Some(patch)) = (owned_kernels, owned_combine) {
                    grid = patch.grid;
                    block = patch.block;
                    shared = u64::from(patch.shared);
                    owned_decode_args = Some(patch.args.as_slice());
                    kernels.combine
                } else {
                    match (lane_shape, lane_func) {
                        (Some((rows, heads, head_dim)), Some(f)) => {
                            grid = [heads as u64, u64::from(rows.div_ceil(8)), 1];
                            block = [256, 1, 1];
                            shared = lane_prefill_smem(head_dim);
                            let mut args = node.args.clone();
                            // The lane kernel reads ImageRightContext as int32 while
                            // the package stages int64; a text/media-free graph has
                            // no span, so a null pointer is exact and cannot read
                            // the wrong width. Media requests build the paged graph.
                            // `lane_shape` is `Some` only when
                            // `lane_prefill_shape` saw exactly 21 arguments
                            // (`session.rs:1325`), so index 10 exists.
                            args[10] = vec![0u8; 8];
                            lane_args = Some(args);
                            f
                        }
                        _ => {
                            let cuda = &s.cuda;
                            let modules = &s.modules;
                            let resolved = s.kernel_meta.resolve_checked_func_with(
                                cat_idx,
                                || {
                                    let m = module_opt
                                        .or_else(|| modules.get(&row.module))
                                        .ok_or_else(|| {
                                            anyhow::anyhow!("module {} not loaded", row.module)
                                        })?;
                                    cuda.function(m, &row.function)
                                },
                                |f| {
                                    // The loaded cubin's parameter layout must equal
                                    // the signed catalog widths: `cuFuncLoad` and
                                    // `cuFuncGetParamInfo` in the official loader
                                    // (`helios/src/runtime_package/mod.rs:717-741`).
                                    // Only a package-resolved function is compared;
                                    // an Ember-owned substitute has its own ABI.
                                    // Checked once per catalog row.
                                    let widths = cuda.parameter_widths(&f)?;
                                    check_kernel_abi(
                                        &row.kinds,
                                        &widths,
                                        &row.module,
                                        &row.function,
                                        |index| Ok(cuda.func_param_info(&f, index)?.is_some()),
                                    )?;
                                    Ok(widths)
                                },
                            )?;
                            match resolved {
                                Ok(f) => f,
                                Err(e) => {
                                    unresolved += 1;
                                    if unresolved <= 3 {
                                        serve_err!(
                                            "  record {i}: {} {}: {e}",
                                            row.module,
                                            row.function
                                        );
                                    }
                                    record_node.push(None);
                                    record_first.push(None);
                                    continue;
                                }
                            }
                        }
                    }
                };
                // M22 decode attention: the package's split-KV partial layout and
                // split axis, with one K/V tile staged for every query head of
                // the K/V head (docs/long-context-decode-2026-10-31.md). The
                // split and its fold are patched from the same atomic selection;
                // if the module, geometry or band was rejected there is no plan
                // and both halves stay exactly as the package shipped them.
                // The phase-5 owned step owns the same two node names, so its
                // selection excludes M22 entirely.
                if owned_plan.is_none() && !overlay_owned {
                    if decode_request.is_some() && decode_plan.is_none() && trace_heads {
                        if row.function == "attn_split_kernel" {
                            serve_err!(
                                "[ heads ] fallback split node {nodes_added}: grid {:?} splits {} \
                                 (package pair)",
                                node.grid,
                                node.grid[2]
                            );
                        } else if row.function == "attn_combine_kernel" {
                            serve_err!(
                                "[ heads ] fallback combine node {nodes_added}: splits {:?} \
                                 (package pair)",
                                crate::decode_attn::combine_splits(&view)
                            );
                        }
                    }
                    if let (Some(plan), Some(band)) = (decode_plan.as_ref(), decode_band) {
                        if let Some(entry) = crate::decode_attn::for_split(plan, &view) {
                            let bytes = entry.bytes;
                            if bytes > s.decode_band.map_or(0, |(_, size)| size) {
                                bail!(
                                    "decode split node {nodes_added} needs {bytes} B, band is {:?}",
                                    s.decode_band
                                );
                            }
                            grid = [1, grid[1], u64::from(entry.splits)];
                            block = [256, 1, 1];
                            shared = crate::decode_attn::tile_bytes(entry.head_dim);
                            decode_func = decode_kernel;
                            decode_args = crate::decode_attn::patched_split(&node.args, band);
                            if trace_heads {
                                serve_err!(
                                    "[ heads ] node {nodes_added}: split grid {grid:?} smem \
                                     {shared}, head_dim {}, splits {}, {bytes} B",
                                    entry.head_dim,
                                    entry.splits
                                );
                            }
                        }
                        if let Some(entry) = crate::decode_attn::for_combine(plan, &view) {
                            if entry.bytes > s.decode_band.map_or(0, |(_, size)| size) {
                                bail!(
                                    "decode combine node {nodes_added} needs {} B, band is {:?}",
                                    entry.bytes,
                                    s.decode_band
                                );
                            }
                            decode_args =
                                crate::decode_attn::patched_combine(&node.args, entry.splits, band);
                            if trace_heads {
                                serve_err!(
                                    "[ heads ] node {nodes_added}: combine splits {} band {band:#x}",
                                    entry.splits
                                );
                            }
                        }
                    }
                }
                let row0_this_node = !overlay_owned
                    && decode_request.is_some_and(|request| {
                        crate::decode_attn::gemv_rows(&view).is_some_and(|m| request.row0(name, m))
                    });
                let mut package_func = owned_gemv.is_none()
                    && owned_split.is_none()
                    && owned_combine.is_none()
                    && !(lane_shape.is_some() && lane_func.is_some());
                let func = match (gemv_func, gemv_row0, row.function.as_str()) {
                    (Some(f), _, _) => {
                        package_func = false;
                        f
                    }
                    (None, Some(f), "bf16_gemv_vec_t64_kernel") if row0_this_node => {
                        package_func = false;
                        f
                    }
                    _ => match decode_func {
                        Some(f) => {
                            package_func = false;
                            f
                        }
                        None => func,
                    },
                };
                // EMBER_DUMP_NODE=<ordinal>: resolve one node's arguments to
                // allocation + buffer, which is how a faulting kernel is named.
                let dump_hit = dump_node_ranges.as_ref().is_some_and(|ranges| {
                    ranges
                        .iter()
                        .any(|&(a, b)| nodes_added >= a && nodes_added <= b)
                });
                // `EMBER_DUMP_BUFFER=<name>` narrows the same dump to the nodes that
                // touch one buffer: a graph has hundreds of launches, and the answer to
                // "who writes this word" is one of them.
                let dump_hit = dump_hit
                    && match dump_buffer {
                        Some(want) => node.args.iter().any(|arg| {
                            let value = match arg.len() {
                                8 => u64::from_le_bytes(arg.as_slice().try_into().unwrap()),
                                4 => u32::from_le_bytes(arg.as_slice().try_into().unwrap()) as u64,
                                _ => return false,
                            };
                            s.plan.allocations.iter().any(|a| {
                                value >= a.va
                                    && value < a.va.saturating_add(a.size)
                                    && s.plan.buffers.iter().any(|b| {
                                        b.device.as_deref() == Some(a.name.as_str())
                                            && b.name == want
                                            && b.offset.is_some_and(|o| {
                                                let off = value - a.va;
                                                off >= o && off < o + b.capacity
                                            })
                                    })
                            })
                        }),
                        None => true,
                    };
                if dump_hit {
                    serve_out!(
                        "[node {nodes_added}] cat[{}] {} {} grid {:?} block {:?} smem {}",
                        node.catalog,
                        row.module,
                        row.function,
                        node.grid,
                        node.block,
                        node.shared
                    );
                    for (ai, arg) in node.args.iter().enumerate() {
                        let value = match arg.len() {
                            8 => u64::from_le_bytes(arg.as_slice().try_into().unwrap()),
                            4 => u32::from_le_bytes(arg.as_slice().try_into().unwrap()) as u64,
                            _ => {
                                serve_out!(
                                    "    a{ai}: {} bytes (not a scalar or pointer)",
                                    arg.len()
                                );
                                continue;
                            }
                        };
                        let hit = s
                            .plan
                            .allocations
                            .iter()
                            .find(|a| value >= a.va && value < a.va.saturating_add(a.size));
                        match hit {
                            Some(a) => {
                                let off = value - a.va;
                                let name = s
                                    .plan
                                    .buffers
                                    .iter()
                                    .filter(|b| b.device.as_deref() == Some(a.name.as_str()))
                                    .filter_map(|b| b.offset.map(|o| (o, &b.name)))
                                    .filter(|(o, _)| *o <= off)
                                    .max_by_key(|(o, _)| *o)
                                    .map(|(o, n)| format!(" {n}+{}", off - o))
                                    .unwrap_or_default();
                                // What the kernel will actually read there: the state
                                // machine's validity depends on these words, and a
                                // correct address with a stale value looks identical.
                                let mut peek = [0u8; 32];
                                let words = match s.readback().read(
                                    readback::Site::GraphPeek,
                                    &mut peek,
                                    value,
                                ) {
                                    Ok(()) => peek
                                        .as_chunks::<8>()
                                        .0
                                        .iter()
                                        .map(|c| i64::from_le_bytes(*c))
                                        .collect::<Vec<_>>(),
                                    Err(_) => Vec::new(),
                                };
                                serve_out!(
                                    "    a{ai}={value:#x} -> {}+{:#x}{name} = {words:?}",
                                    a.name,
                                    off
                                );
                            }
                            None => {
                                serve_out!("    a{ai}={value:#x} -> (outside every allocation)")
                            }
                        }
                    }
                }
                if shared > 48 * 1024 {
                    let need = shared as u32;
                    let cat_idx = node.catalog as usize;
                    if package_func {
                        let cuda = &s.cuda;
                        s.kernel_meta
                            .record_smem_if_needed(cat_idx, need, |bytes| {
                                cuda.set_max_dynamic_smem(&func, bytes)
                            })?;
                    } else {
                        s.cuda.set_max_dynamic_smem(&func, need)?;
                    }
                }
                let args_ref: &[Vec<u8>] = gather_consumer_args
                    .as_deref()
                    .or(gemv_args)
                    .or(lane_args.as_deref())
                    .or(decode_args.as_deref())
                    .or(owned_decode_args)
                    .unwrap_or(node.args.as_slice());
                let cached_widths = if package_func {
                    let cat_idx = node.catalog as usize;
                    s.kernel_meta.checked_funcs[cat_idx]
                        .as_ref()
                        .map(|kernel| kernel.widths.as_ref())
                } else {
                    None
                };
                let aligned = arg_scratch.pack(args_ref)?;
                let id =
                    s.cuda
                        .graph_add_kernel_ref(
                            graph,
                            &[],
                            &func,
                            [grid[0] as u32, grid[1] as u32, grid[2] as u32],
                            [block[0] as u32, block[1] as u32, block[2] as u32],
                            shared as u32,
                            aligned,
                            cached_widths,
                        )
                        .map_err(|e| {
                            anyhow::anyhow!(
                    "record {i} cat[{}] {} {}: grid {:?} block {:?} smem {} args {:?}: {e}",
                    node.catalog, row.module, row.function, node.grid, node.block, node.shared,
                    node.args.iter().map(|a| a.len()).collect::<Vec<_>>())
                        })?;
                apply_launch_attributes(&node.slots, |index, blob| {
                    s.cuda.graph_set_kernel_attribute(id, index, blob)?;
                    attributes_applied += 1;
                    if index < 64 {
                        attr_id_mask |= 1u64 << index;
                    } else {
                        attr_id_overflow
                            .get_or_insert_with(std::collections::BTreeSet::new)
                            .insert(index);
                    }
                    Ok(())
                })?;
                if let Some(capture) = s.capture.as_ref() {
                    if !gather_plan_by_idx.contains_key(&i) {
                        capture.note_node(
                            graph,
                            name,
                            ember_capture::live::NodeSpec {
                                ordinal: nodes_added as u64,
                                catalog: node.catalog,
                                module: row.module.clone(),
                                function: row.function.clone(),
                                entry: row.function.clone(),
                                grid: [grid[0] as u32, grid[1] as u32, grid[2] as u32],
                                block: [block[0] as u32, block[1] as u32, block[2] as u32],
                                shared: shared as u32,
                                args: args_ref.to_vec(),
                            },
                        );
                    }
                }
                // The fence is the record's tail: incoming edges still enter
                // the package node, every outgoing edge leaves the fence. A
                // successor's other incoming edges are separate records and are
                // untouched.
                let mut tail = id;
                if let (Some((kernel, args)), Some(plan)) = (fence.as_ref(), fence_plan.as_ref()) {
                    if plan.contains(i) {
                        tail = s
                            .cuda
                            .graph_add_kernel(graph, &[id], kernel, [1, 1, 1], [1, 1, 1], 0, args)
                            .map_err(|error| {
                                anyhow::anyhow!(
                                    "record {i} departure fence after {}: {error}",
                                    row.function
                                )
                            })?;
                        fences_added += 1;
                    }
                }
                if let (Some(probe_kernel), Some(probe_plan), Some(probe_state)) = (
                    shadow_probe_kernel.as_ref(),
                    shadow_probe_plan.as_ref(),
                    s.shadow_probe.as_ref(),
                ) {
                    if let Some(site) = probe_plan.site_for_record(i) {
                        let probe_args = probe_state.kernel_args_for_site(site);
                        let probe_aligned = arg_scratch.pack(&probe_args)?;
                        let probe_id = s
                            .cuda
                            .graph_add_kernel_ref(
                                graph,
                                &[tail],
                                probe_kernel,
                                crate::dual_mode::shadow_probe::GRID_DIM,
                                crate::dual_mode::shadow_probe::BLOCK_DIM,
                                0,
                                probe_aligned,
                                Some(&crate::dual_mode::shadow_probe::PARAM_WIDTHS),
                            )
                            .map_err(|error| {
                                anyhow::anyhow!(
                                    "record {i} shadow probe after {}: {error}",
                                    row.function
                                )
                            })?;
                        if let Some(join_idx) = site.join_record_idx {
                            // Keep `tail` unchanged so `_EpShadowRoutePlanLaunch ->
                            // _EpDispatchPush*` retains its direct PDL dependency, and
                            // join the parallel observer onto `join_idx` before `topk_ids`
                            // can ever be reused.
                            pending_probe_joins.push((probe_id, join_idx));
                        } else {
                            tail = probe_id;
                        }
                        shadow_probes_added += 1;
                    }
                }
                if overlay_owned {
                    overlay_nodes_added += 1;
                }
                record_node.push(Some(tail));
                record_first.push(Some(id));
                nodes_added += 1;
                if nodes_added >= limit {
                    break;
                }
            }
            ember_core::Record::Bind(b) => {
                let i = record_node.len();
                // A bind whose resolved range starts inside either site's old
                // gathered tensor is re-pointed at the same offset in that
                // site's fast buffer (`Plan::binds`): the chain writes the
                // same bytes there, the record's `size` moves with the address
                // (a destination that covers the tensor runs past its end),
                // and every reader of the region is relocated by the same
                // delta. A bind's two sides can land in the two sites' old
                // gathered tensors, so each side comes from the plan whose
                // tensor contains it; taking one plan's entry whole would leave
                // the other side on the package address the claimed chain no
                // longer writes.
                let relocation = gather_plan
                    .as_ref()
                    .map(|(plans, _)| crate::logits_gather::relocated(plans, i));
                let (src, src_peer, dst, dst_peer) = {
                    let info = s.kernel_meta.device_info(&s.dir.devices);
                    let endpoint = |allocation: &str,
                                    offset: u64,
                                    relocated: Option<u64>|
                     -> Result<_> {
                        let &(va, is_peer) = info.get(allocation).ok_or_else(|| {
                            anyhow::anyhow!("record {i}: bind names unknown device {allocation}")
                        })?;
                        Ok((relocated.unwrap_or(va + offset), is_peer))
                    };
                    let (src, src_peer) =
                        endpoint(&b.src, b.src_offset, relocation.and_then(|x| x.src))?;
                    let (dst, dst_peer) =
                        endpoint(&b.dst, b.dst_offset, relocation.and_then(|x| x.dst))?;
                    (src, src_peer, dst, dst_peer)
                };
                peer_bind |= src_peer || dst_peer;
                built_binds += 1;
                let id = s.cuda.graph_add_memcpy(graph, &[], dst, src, b.size)?;
                record_node.push(Some(id));
                record_first.push(Some(id));
            }
            ember_core::Record::Memset(m) => {
                let i = record_node.len();
                let dst = {
                    let info = s.kernel_meta.device_info(&s.dir.devices);
                    info.get(m.dst.as_str()).map(|&(va, _)| va).ok_or_else(|| {
                        anyhow::anyhow!("record {i}: memset names unknown device {}", m.dst)
                    })?
                };
                let params = memset_params(m);
                serve_out!(
                    "[    OK    ] Add memset record {i}: {} + {} = {:#x} <- {:#x} x {} B, pitch {}, height {}, {} B",
                    m.dst,
                    m.dst_offset,
                    dst + m.dst_offset,
                    params.value,
                    params.element_size,
                    params.pitch,
                    params.height,
                    m.bytes()
                );
                let id = s
                    .cuda
                    .graph_add_memset(graph, &[], dst + m.dst_offset, params)?;
                record_node.push(Some(id));
                record_first.push(Some(id));
            }
            ember_core::Record::EventWait(wait) => {
                // The signed DSV41 graphs carry the official runtime's
                // external readiness waits as opaque records. Only a
                // consuming graph under `--engram full` instantiates the
                // wait; every other graph keeps the legacy empty-node
                // placeholder, so the PLE mailbox and diagnostic packages do
                // not block on an event this process never records.
                let honored = engram_ready_graph && s.engram_ready_events.contains(&wait.event);
                let id = if honored {
                    let event = s.readiness_event(&wait.event)?;
                    s.cuda.graph_add_event_wait(graph, &[], event)?
                } else {
                    if engram_ready_graph {
                        serve_err!(
                            "[  warn  ] Engram. graph {name} has a readiness wait for {} but it \
                             is not a catalog event; keeping an empty node",
                            wait.event
                        );
                    }
                    s.cuda.graph_add_empty(graph, &[])?
                };
                record_node.push(Some(id));
                record_first.push(Some(id));
            }
            ember_core::Record::Meta(m) => {
                let id = s.cuda.graph_add_empty(graph, &[])?;
                let index = record_node.len();
                record_node.push(Some(id));
                record_first.push(Some(id));
                // The emitter puts a 12-byte shadow meta after the node block
                // (`{2: 1, 3: 8 zero bytes}`); it is the record 0 -> 1
                // dependency, the first link of the chain (`walk::emit`). An
                // empty graph node alone does not order the first two kernels:
                // the audio tower's two SSCP convs raced, and a 750-token
                // request read the second conv's input before the first had
                // written it (run-to-run tensor cosine 0.1 on the same input).
                if index >= 2 && m.as_slice() == ember_core::Graph::SHADOW {
                    if let (Some(from), Some(to)) = (record_node[0], record_node[1]) {
                        // Ember's own ordering edge: the package has no tag for it.
                        s.cuda.graph_add_dependency(graph, from, to)?;
                    }
                }
            }
        }
    }
    if overlay_nodes_added != overlay_records.len() {
        bail!(
            "graph {name}: built {overlay_nodes_added} of {} overlay replacement node(s); a \
             limit, skip or unresolved record dropped a selected target",
            overlay_records.len()
        );
    }
    let records_elapsed = t.elapsed();
    super::seed_profile::record("records", Some(name), t, records_elapsed);
    serve_out!(
        "[    OK    ] Add records.  {} kernel nodes, {nb} binds, {nm} meta, {unresolved} unresolved  {:.1}s",
        nodes_added,
        records_elapsed.as_secs_f32()
    );
    let mut logged_attr_ids = Vec::with_capacity(
        attr_id_mask.count_ones() as usize + attr_id_overflow.as_ref().map_or(0, |s| s.len()),
    );
    let mut rem_mask = attr_id_mask;
    while rem_mask != 0 {
        let bit = rem_mask.trailing_zeros();
        logged_attr_ids.push(u64::from(bit));
        rem_mask &= rem_mask - 1;
    }
    if let Some(overflow) = attr_id_overflow {
        logged_attr_ids.extend(overflow);
    }
    serve_out!(
        "[    OK    ] Attributes.  {attributes_applied} cuGraphKernelNodeSetAttribute call(s), \
         ids {:?}; launch flags {}",
        logged_attr_ids,
        launch_flags.receipt()
    );
    if unresolved > 0 {
        bail!("{unresolved} records could not resolve a function");
    }
    if let Some(plan) = fence_plan.as_ref() {
        if fences_added != plan.len() {
            anyhow::bail!(
                "Determinism. graph {name}: {} departure fence(s) inserted for {} planned site(s): \
                 a collective ran without its fence",
                fences_added,
                plan.len()
            );
        }
    }
    if let Some(plan) = shadow_probe_plan.as_ref() {
        if shadow_probes_added != plan.len() {
            anyhow::bail!(
                "Shadow probe. graph {name}: {shadow_probes_added} probe node(s) inserted for {} planned site(s)",
                plan.len()
            );
        }
    }
    let t = std::time::Instant::now();
    let ordering = g.ordering(&skipped)?;
    let mut from_nodes: Vec<u64> = Vec::with_capacity(ne + ordering.len());
    let mut to_nodes: Vec<u64> = Vec::with_capacity(ne + ordering.len());
    let mut dangling = 0usize;
    for e in g.edges().chain(&ordering) {
        match (
            record_node.get(e.from as usize).and_then(|x| *x),
            record_first.get(e.to as usize).and_then(|x| *x),
        ) {
            (Some(from), Some(to)) => {
                from_nodes.push(from);
                to_nodes.push(to);
            }
            _ => dangling += 1,
        }
    }
    for (probe_node, join_idx) in pending_probe_joins {
        let Some(join_target) = record_first.get(join_idx).and_then(|x| *x) else {
            anyhow::bail!(
                "Shadow probe. graph {name}: parallel join target record {join_idx} missing"
            );
        };
        from_nodes.push(probe_node);
        to_nodes.push(join_target);
    }
    let edges = from_nodes.len();
    if !from_nodes.is_empty() {
        s.cuda
            .graph_add_dependencies(graph, &from_nodes, &to_nodes)?;
    }
    let edges_elapsed = t.elapsed();
    super::seed_profile::record("edges", Some(name), t, edges_elapsed);
    serve_out!(
        "[    OK    ] Add edges.  {edges}/{ne} ({dangling} dangling)  {:.1}s",
        edges_elapsed.as_secs_f32()
    );

    // The graph's own instantiate flags: the signed `GraphIndex.flags` word,
    // passed verbatim as the official loader does
    // (`helios/src/runtime_package/mod.rs:1011-1014`). A carrier that does not
    // model the word (format 4 and format 6) keeps the zero instantiate flags.
    let flags = s.dir.graph(name).and_then(|row| row.flags);
    let mut built = BuiltCudaGraph {
        graph,
        name: name.to_string(),
        peer_bind,
        all_binds_built: built_binds == nb,
        flags,
        keep_graph: s.capture.is_some(),
    };
    let exec = instantiate_built_graph(s, &built)?;
    if shadow_probes_added > 0 {
        if let Some(probe) = s.shadow_probe.as_mut() {
            probe.note_graph_patched(shadow_probes_added);
        }
        if let Some(dm) = crate::rank_group::installed_ref().and_then(|w| w.dual_mode()) {
            dm.record_shadow_probe_graph_patched(shadow_probes_added as u64);
        }
    }
    if ember_cuda::profiler_safe_enabled() {
        built.keep_graph = true;
        graph_guard.keep = true;
    }
    let _ = (nn, ne, nb, nm);
    let kept_template = if retain_template
        && !built.keep_graph
        && s.capture.is_none()
        && !ember_cuda::profiler_safe_enabled()
    {
        graph_guard.keep = true;
        Some(built)
    } else {
        if !retain_template
            && !built.keep_graph
            && s.capture.is_none()
            && !ember_cuda::profiler_safe_enabled()
            && super::graph_pair::maybe_retain_pair_template(s, exec, &built)
        {
            graph_guard.keep = true;
        }
        None
    };
    Ok((exec, kept_template))
}

/// The `CUDA_MEMSET_NODE_PARAMS` fields of one graph memset record.
///
/// Every signed field is passed through verbatim: the official runtime builds
/// its parameter block straight from the record
/// (`helios/src/runtime_package/mod.rs:885-911`), so a value, element size,
/// width, pitch or height reinterpreted on the way here is a different write.
pub(crate) fn memset_params(m: &ember_core::Memset) -> ember_cuda::MemsetParams {
    ember_cuda::MemsetParams {
        pitch: m.pitch,
        value: m.value,
        element_size: m.element_size,
        width: m.width,
        height: m.height,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ember_core::graph::Slot;

    #[test]
    fn current_launch_passes_captured_slots_in_order_and_keeps_driver_flags() {
        let flags = ember_cuda::launch_flags().unwrap();
        assert_eq!(flags.graph_instantiate_flags(), 0x1);
        assert_eq!(flags.stream_create_flags(), 0x1);
        let slots = [
            Slot {
                index: 8,
                blob: vec![0xfe, 0x03],
            },
            Slot {
                index: 2,
                blob: vec![0x7a],
            },
        ];
        let mut calls = 0;
        apply_launch_attributes(&slots, |index, blob| {
            assert_eq!(index, slots[calls].index);
            assert_eq!(blob, slots[calls].blob.as_slice());
            calls += 1;
            Ok(())
        })
        .unwrap();
        assert_eq!(calls, slots.len());
    }

    #[test]
    fn a_failed_launch_attribute_stops_the_node_and_returns_the_driver_error() {
        let slots = [4, 5, 8].map(|index| Slot {
            index,
            blob: vec![0; 8],
        });
        let mut calls = 0;
        let err = apply_launch_attributes(&slots, |id, _| {
            calls += 1;
            anyhow::ensure!(id != 5, "driver refused attribute 5");
            Ok(())
        })
        .unwrap_err();
        assert_eq!(calls, 2);
        assert_eq!(err.to_string(), "driver refused attribute 5");
    }

    #[test]
    fn kernel_meta_cache_persists_across_graphs_and_tracks_smem_high_water_mark() {
        let mut cache: KernelMetaCacheInner<u64> = KernelMetaCacheInner::new(2);

        // Shared-memory ceiling is monotonic; failures do not advance it.
        let mut smem_calls = Vec::new();
        assert!(cache
            .record_smem_if_needed(1, 65_536, |b| {
                smem_calls.push(b);
                Err::<(), _>("refused")
            })
            .is_err());
        assert!(cache
            .record_smem_if_needed(1, 65_536, |b| {
                smem_calls.push(b);
                Ok::<(), &str>(())
            })
            .unwrap());
        assert!(!cache
            .record_smem_if_needed(1, 49_152, |b| {
                smem_calls.push(b);
                Ok::<(), &str>(())
            })
            .unwrap());
        assert!(!cache
            .record_smem_if_needed(1, 65_536, |b| {
                smem_calls.push(b);
                Ok::<(), &str>(())
            })
            .unwrap());
        assert!(cache
            .record_smem_if_needed(1, 98_304, |b| {
                smem_calls.push(b);
                Ok::<(), &str>(())
            })
            .unwrap());
        assert_eq!(smem_calls, vec![65_536, 65_536, 98_304]);

        // Lane funcs, gemv_row0, and device_info cache once.
        let mut lane_calls = 0usize;
        assert_eq!(
            cache.resolve_lane_func_with("mod_a", || {
                lane_calls += 1;
                Some(0x11)
            }),
            Some(0x11)
        );
        assert_eq!(
            cache.resolve_lane_func_with("mod_a", || {
                lane_calls += 1;
                Some(0x22)
            }),
            Some(0x11)
        );
        assert_eq!(
            cache.resolve_lane_func_with("mod_b", || {
                lane_calls += 1;
                None
            }),
            None
        );
        assert_eq!(
            cache.resolve_lane_func_with("mod_b", || {
                lane_calls += 1;
                Some(0x33)
            }),
            None
        );
        assert_eq!(lane_calls, 2);

        let mut row0_calls = 0usize;
        assert_eq!(
            cache.resolve_gemv_row0_with(|| {
                row0_calls += 1;
                Some(0x99)
            }),
            Some(0x99)
        );
        assert_eq!(
            cache.resolve_gemv_row0_with(|| {
                row0_calls += 1;
                None
            }),
            Some(0x99)
        );
        assert_eq!(row0_calls, 1);

        let devices = vec![
            ember_core::Device {
                name: "weights".into(),
                size: 4096,
                size2: 0,
                storage: String::new(),
                extents: Vec::new(),
                va: 0x1000,
                memory: ember_core::Memory::Device,
                relocations: 0,
            },
            ember_core::Device {
                name: "peer_buf".into(),
                size: 4096,
                size2: 0,
                storage: String::new(),
                extents: Vec::new(),
                va: 0x2000,
                memory: ember_core::Memory::Peer,
                relocations: 0,
            },
        ];
        assert!(!cache.has_device_info());
        let info = cache.device_info(&devices);
        assert_eq!(info.get("weights"), Some(&(0x1000, false)));
        assert_eq!(info.get("peer_buf"), Some(&(0x2000, true)));
        assert!(cache.has_device_info());
    }

    #[test]
    fn seed_from_catalog_attributes_reuses_handles_and_smem_and_syncs_duplicates() {
        let mk_row = |module: &str, function: &str, attrs: &[(u32, i32)]| ember_core::CatalogRow {
            module: module.to_string(),
            function: function.to_string(),
            kinds: vec![8, 8],
            attrs: attrs
                .iter()
                .map(|&(id, value)| ember_core::manifest::Attribute { id, value })
                .collect(),
        };
        let catalog = vec![
            mk_row("m0", "k_high_smem", &[(8, 98_304), (9, 100)]),
            mk_row("m0", "k_no_attrs", &[]),
            mk_row("m1", "k_dup_func", &[(8, 98_304)]),
            mk_row("m1", "k_dup_func", &[(8, 65_536)]),
            mk_row("missing_mod", "k_missing", &[(8, 98_304)]),
        ];
        let mut cache: KernelMetaCacheInner<u64> = KernelMetaCacheInner::new(catalog.len());
        let mut boot_resolves = 0usize;
        let mut applied_pairs = Vec::new();
        let applied = cache
            .seed_from_catalog_attributes(
                &catalog,
                |row| {
                    if row.module == "missing_mod" {
                        return None;
                    }
                    boot_resolves += 1;
                    Some(match row.function.as_str() {
                        "k_high_smem" => 101,
                        "k_dup_func" => 202,
                        _ => 303,
                    })
                },
                |_row, func, id, val| {
                    applied_pairs.push((func, id, val));
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(applied, 4);
        assert_eq!(boot_resolves, 3);
        assert_eq!(
            applied_pairs,
            vec![
                (101, 8, 98_304),
                (101, 9, 100),
                (202, 8, 98_304),
                (202, 8, 65_536),
            ]
        );
        // Pre-seeded rows are known without touching `Session.modules`.
        assert!(cache.has_known_func(0));
        assert!(!cache.has_known_func(1));
        assert!(cache.has_known_func(2));
        assert!(cache.has_known_func(3));
        assert!(!cache.has_known_func(4));

        // Graph build on pre-seeded row 0 skips `cuModuleGetFunction` and checks ABI once.
        let mut graph_resolves = 0usize;
        let mut abi_checks = 0usize;
        let f0 = cache
            .resolve_checked_func_with(
                0,
                || -> std::result::Result<u64, &str> {
                    graph_resolves += 1;
                    Ok(999)
                },
                |_f| {
                    abi_checks += 1;
                    Ok(std::sync::Arc::from([8usize, 8]))
                },
            )
            .unwrap()
            .unwrap();
        assert_eq!(f0, 101);
        assert_eq!(graph_resolves, 0, "pre-seeded handle reused");
        assert_eq!(abi_checks, 1);

        // Second lookup hits `checked_funcs` with 0 resolves and 0 ABI checks.
        let f0_again = cache
            .resolve_checked_func_with(
                0,
                || -> std::result::Result<u64, &str> {
                    graph_resolves += 1;
                    Ok(999)
                },
                |_f| {
                    abi_checks += 1;
                    Ok(std::sync::Arc::from([8usize, 8]))
                },
            )
            .unwrap()
            .unwrap();
        assert_eq!(f0_again, 101);
        assert_eq!((graph_resolves, abi_checks), (0, 1));

        // Attr-less row 1 resolves once on first use and caches thereafter.
        let f1 = cache
            .resolve_checked_func_with(
                1,
                || -> std::result::Result<u64, &str> {
                    graph_resolves += 1;
                    Ok(303)
                },
                |_f| {
                    abi_checks += 1;
                    Ok(std::sync::Arc::from([8usize, 8]))
                },
            )
            .unwrap()
            .unwrap();
        assert_eq!(f1, 303);
        assert!(cache.has_known_func(1));
        assert_eq!((graph_resolves, abi_checks), (1, 2));

        // Pre-seeded smem skips duplicate `cuFuncSetAttribute` <= 98_304 and raises above it.
        let mut smem_calls = Vec::new();
        assert!(!cache
            .record_smem_if_needed(0, 98_304, |b| {
                smem_calls.push((0, b));
                Ok::<(), &str>(())
            })
            .unwrap());
        assert!(cache
            .record_smem_if_needed(0, 131_072, |b| {
                smem_calls.push((0, b));
                Ok::<(), &str>(())
            })
            .unwrap());

        // Duplicate function row 2 was synchronized down to row 3's final 65_536 ceiling,
        // so requesting 98_304 on row 2 MUST re-issue `cuFuncSetAttribute(98_304)`.
        assert!(!cache
            .record_smem_if_needed(2, 65_536, |b| {
                smem_calls.push((2, b));
                Ok::<(), &str>(())
            })
            .unwrap());
        assert!(cache
            .record_smem_if_needed(2, 98_304, |b| {
                smem_calls.push((2, b));
                Ok::<(), &str>(())
            })
            .unwrap());
        assert_eq!(smem_calls, vec![(0, 131_072), (2, 98_304)]);
    }

    #[test]
    fn catalog_filtered_cubin_probes_skip_10804_modules_when_absent_and_warm_cache_when_present() {
        use ember_core::manifest::CatalogRow;

        let make_row = |module: &str, function: &str| CatalogRow {
            module: module.to_string(),
            function: function.to_string(),
            kinds: Vec::new(),
            attrs: Vec::new(),
        };

        // 1. DSV41-shaped package: 10,804 modules, zero `attn_paged_kernel` or
        //    `bf16_gemv_vec_t64_kernel` rows -> 0 driver probes for both.
        let mut dsv41_modules: std::collections::HashMap<String, usize> =
            std::collections::HashMap::with_capacity(10_804);
        let mut dsv41_catalog: Vec<CatalogRow> = Vec::with_capacity(10_804);
        for i in 0..10_804usize {
            let name = format!("module-{i}");
            dsv41_modules.insert(name.clone(), i);
            dsv41_catalog.push(make_row(&name, "dsv41_fp8_gemv_kernel"));
        }
        let mut dsv41_cache: KernelMetaCacheInner<u64> = KernelMetaCacheInner::default();
        let mut probes = 0usize;
        assert!(
            !dsv41_cache.probe_lane_attn_available(&dsv41_catalog, &dsv41_modules, |_| {
                probes += 1;
                Some(1)
            })
        );
        assert_eq!(
            probes, 0,
            "absent attn_paged_kernel must issue zero driver probes"
        );
        assert_eq!(
            dsv41_cache.resolve_gemv_row0_for_catalog(&dsv41_catalog, &dsv41_modules, |_| {
                probes += 1;
                Some(2)
            }),
            None
        );
        assert_eq!(
            probes, 0,
            "absent bf16_gemv_vec_t64_kernel must issue zero driver probes"
        );
        // Subsequent call hits the cached `Some(None)` with zero probes.
        assert_eq!(
            dsv41_cache.resolve_gemv_row0_for_catalog(&dsv41_catalog, &dsv41_modules, |_| {
                probes += 1;
                Some(2)
            }),
            None
        );
        assert_eq!(probes, 0);

        // 2. Flarepack-shaped package: target functions live in `mod-target` among
        //    many other modules -> 1 probe each, and `lane_funcs` is warmed.
        let mut fp_modules: std::collections::HashMap<String, usize> =
            std::collections::HashMap::new();
        for i in 0..128usize {
            fp_modules.insert(format!("mod-{i}"), i);
        }
        fp_modules.insert("mod-target".to_string(), 999);
        let fp_catalog = vec![
            make_row("mod-target", "attn_paged_kernel"),
            make_row("mod-target", "attn_paged_kernel"),
            make_row("mod-target", "bf16_gemv_vec_t64_kernel"),
        ];
        let mut fp_cache: KernelMetaCacheInner<u64> = KernelMetaCacheInner::default();
        let mut lane_probes = 0usize;
        assert!(
            fp_cache.probe_lane_attn_available(&fp_catalog, &fp_modules, |&id| {
                lane_probes += 1;
                (id == 999).then_some(777)
            })
        );
        assert_eq!(
            lane_probes, 1,
            "duplicate attn_paged_kernel rows in one module probe once"
        );
        // Graph build hits the warmed `lane_funcs` cache with zero extra probes.
        assert_eq!(
            fp_cache.resolve_lane_func_with("mod-target", || {
                lane_probes += 1;
                Some(888)
            }),
            Some(777)
        );
        assert_eq!(lane_probes, 1);

        let mut gemv_probes = 0usize;
        assert_eq!(
            fp_cache.resolve_gemv_row0_for_catalog(&fp_catalog, &fp_modules, |&id| {
                gemv_probes += 1;
                (id == 999).then_some(555)
            }),
            Some(555)
        );
        assert_eq!(
            gemv_probes, 1,
            "candidate module containing bf16_gemv_vec_t64_kernel is probed first"
        );

        // 3. Split-module fallback: `bf16_gemv_vec_t64_kernel` in `mod-0`,
        //    `bf16_gemv_row0_t64_kernel` in `mod-target` -> fallback still finds it.
        let split_catalog = vec![make_row("mod-0", "bf16_gemv_vec_t64_kernel")];
        let mut split_cache: KernelMetaCacheInner<u64> = KernelMetaCacheInner::default();
        let mut probed_ids = Vec::new();
        assert_eq!(
            split_cache.resolve_gemv_row0_for_catalog(&split_catalog, &fp_modules, |&id| {
                probed_ids.push(id);
                (id == 999).then_some(444)
            }),
            Some(444)
        );
        assert_eq!(
            probed_ids[0], 0,
            "declared candidate module is still tried first"
        );
    }
}
