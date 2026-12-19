//! Multi-rank module decode worker sizing and pipelined async module-global
//! uploads during [`super::Session`] boot.

use anyhow::{bail, Context, Result};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

/// Size of the lazily allocated pinned staging buffer for async module-global
/// uploads (4 MiB). Allocated only when a package declares initialized module
/// globals; larger individual globals flush and fall back to synchronous H2D.
const GLOBAL_STAGE_BYTES: usize = 4 << 20;

/// Compute the per-rank parallel cubin-decode worker count for a payload-2
/// boot.
///
/// Single-rank boots (`degree <= 1`) keep the existing up-to-16 worker cap;
/// multi-rank boots in the same process divide host CPUs across `degree`
/// concurrent rank threads (clamped to `1..=8` per rank) so four ranks do not
/// spawn `4 x 16 = 64` threads thrashing a 30-CPU host.
pub(super) fn p2_module_decode_workers(items_len: usize, total_bytes: u64, degree: usize) -> usize {
    if items_len <= 1 || total_bytes < super::PARALLEL_MODULE_MIN_BYTES {
        return 1;
    }
    let cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let degree = degree.max(1);
    let per_rank_cap = if degree > 1 {
        // With single-flight sharing, sibling ranks hitting in-flight cubins
        // block cheaply on per-entry condvars rather than burning CPU; capping
        // at half host CPUs (up to 12) lets the active rank saturate CPU cores
        // without 4x16=64-thread oversubscription.
        (cpus / 2).clamp(1, 12)
    } else {
        cpus.clamp(1, 16)
    };
    per_rank_cap
        .min(items_len)
        .min(((total_bytes / (256 << 10)) as usize).max(1))
}

/// Parse `EMBER_MODULE_OVERRIDE="module-3=/path[,name=/path]"` once at boot.
pub(super) fn parse_module_overrides() -> HashMap<String, Vec<String>> {
    std::env::var_os("EMBER_MODULE_OVERRIDE")
        .map(|spec| {
            let text = spec.to_string_lossy();
            let mut map: HashMap<String, Vec<String>> = HashMap::new();
            for part in text.split(',') {
                if let Some((name, path)) = part.split_once('=') {
                    map.entry(name.to_string())
                        .or_default()
                        .push(path.to_string());
                }
            }
            map
        })
        .unwrap_or_default()
}

/// Collect `(dir.modules index, payload offset, payload size)` for every
/// declared module whose cubin file exists in `module_files`.
pub(super) fn collect_p2_module_items(
    dir_modules: &[ember_core::manifest::ModuleResource],
    module_files: &HashMap<&str, &ember_core::manifest::FileRow>,
) -> Vec<(usize, u64, u64)> {
    dir_modules
        .iter()
        .enumerate()
        .filter_map(|(idx, m)| {
            module_files
                .get(m.cubin.as_str())
                .map(|f| (idx, f.offset, f.size))
        })
        .collect()
}

/// Enqueue initialized module globals resolved on the concurrent boot-module
/// thread onto `globals_uploader` on the owning rank thread (reading any
/// non-Payload-2 asset global bytes from `pkg` on demand).
pub(super) fn enqueue_pending_module_globals(
    cuda: &ember_cuda::Cuda,
    pkg: &mut ember_core::Package,
    dir: &ember_core::manifest::Directory,
    globals_uploader: &mut AsyncGlobalUploader,
    pending: Vec<PendingModuleGlobal>,
) -> Result<()> {
    for global in pending {
        let bytes = match global.bytes {
            Some(b) => b,
            None => {
                let b = pkg.read_file(dir, &global.file).with_context(|| {
                    format!(
                        "module {} global {} ({})",
                        global.module_name, global.symbol, global.file
                    )
                })?;
                if b.len() as u64 != global.size {
                    bail!(
                        "module {} global {}: manifest declares {} B, payload row holds {} B",
                        global.module_name,
                        global.symbol,
                        global.size,
                        b.len()
                    );
                }
                b
            }
        };
        globals_uploader
            .enqueue(cuda, global.address, &bytes)
            .with_context(|| {
                format!(
                    "uploading module {} global {}",
                    global.module_name, global.symbol
                )
            })?;
    }
    Ok(())
}

/// Fail-closed eligibility gate for overlapping Payload-2 module decoding and
/// `cuModuleLoadData` concurrently with `upload_stored_plan` weight DMA on the
/// owning rank's CUDA context.
pub(super) fn can_overlap_p2_boot_modules(
    skip_upload: bool,
    has_boot_reader: bool,
    is_p2: bool,
    module_count: usize,
    has_overrides: bool,
    has_capture: bool,
) -> bool {
    !skip_upload && has_boot_reader && is_p2 && module_count > 1 && !has_overrides && !has_capture
}

/// Per-rank cubin-decode worker budget when overlapping with concurrent weight
/// DMA: leaves dedicated host headroom for the rank weight-upload threads
/// while saturating idle CPU cores with shared-single-flight cubin decode.
pub(super) fn p2_module_decode_workers_for_overlap(
    items_len: usize,
    total_bytes: u64,
    degree: usize,
) -> usize {
    let base = p2_module_decode_workers(items_len, total_bytes, degree);
    if base <= 1 {
        return 1;
    }
    let cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let overlap_cap = if degree > 1 {
        (cpus / 2).clamp(1, 8)
    } else {
        cpus.clamp(1, 12)
    };
    base.min(overlap_cap)
}

/// Precomputed worker-side cubin deduplication probe for a single decoded
/// module, moving multi-megabyte ELF64 read-only scans and SHA-256 hashing off
/// the serial `cuModuleLoadData` thread onto the parallel decode workers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DedupProbe {
    /// Not evaluated on a worker (e.g. non-candidate or direct unit test).
    Unchecked,
    /// Worker verified `!cubin_is_readonly_dedup_safe(pt)`.
    Unsafe,
    /// Worker verified `cubin_is_readonly_dedup_safe(pt)` and computed `sha256(pt)`.
    Digest([u8; 32]),
}

/// Pipelined payload-2 module decode sharing authenticated cubin plaintext
/// across `degree` concurrent rank threads via
/// [`ember_core::payload2::PayloadReader::read_resource_shared`], optionally
/// computing per-module ELF64 stack bounds in parallel on the decode workers,
/// and checking `cancel` before each decode/consume step so an early
/// weight-upload error halts remaining cubin work promptly.
#[allow(clippy::too_many_arguments)]
pub(super) fn decode_p2_modules_pipelined_shared_with_stack<F>(
    p2: &Arc<ember_core::payload2::Payload2>,
    items: &[(usize, u64, u64)],
    degree: usize,
    overlap_with_weights: bool,
    cancel: &AtomicBool,
    stack_symbols: Option<&HashMap<usize, Vec<String>>>,
    mut on_module: F,
) -> Result<()>
where
    F: FnMut(usize, Arc<Vec<u8>>, Option<std::result::Result<Option<u64>, String>>) -> Result<()>,
{
    decode_p2_modules_pipelined_shared_inner(
        p2,
        items,
        degree,
        overlap_with_weights,
        cancel,
        stack_symbols,
        None,
        |mod_idx, pt, stack_need, _| on_module(mod_idx, pt, stack_need),
    )
}

#[allow(clippy::too_many_arguments)]
fn decode_p2_modules_pipelined_shared_inner<F>(
    p2: &Arc<ember_core::payload2::Payload2>,
    items: &[(usize, u64, u64)],
    degree: usize,
    overlap_with_weights: bool,
    cancel: &AtomicBool,
    stack_symbols: Option<&HashMap<usize, Vec<String>>>,
    dedup_actions: Option<&[ModuleAction]>,
    mut on_module: F,
) -> Result<()>
where
    F: FnMut(
        usize,
        Arc<Vec<u8>>,
        Option<std::result::Result<Option<u64>, String>>,
        DedupProbe,
    ) -> Result<()>,
{
    if items.is_empty() {
        return Ok(());
    }
    let total_bytes: u64 = items
        .iter()
        .fold(0u64, |acc, &(_, _, sz)| acc.saturating_add(sz));
    let workers = if overlap_with_weights {
        p2_module_decode_workers_for_overlap(items.len(), total_bytes, degree)
    } else {
        p2_module_decode_workers(items.len(), total_bytes, degree)
    };
    super::pipeline_in_order_with_state(
        items,
        workers,
        || p2.reader().map_err(anyhow::Error::from),
        |reader, &(mod_idx, offset, size)| {
            if cancel.load(Ordering::Acquire) || crate::serve::shutdown::requested() {
                bail!("boot module load canceled");
            }
            let pt = reader
                .read_resource_shared(offset, size, degree)
                .map_err(anyhow::Error::from)?;
            let stack_need = stack_symbols.and_then(|map| map.get(&mod_idx)).map(|syms| {
                ember_core::stack_limit::module_max_stack_need(&pt, syms.iter().map(String::as_str))
            });
            let probe = match dedup_actions.and_then(|actions| actions.get(mod_idx).copied()) {
                Some(ModuleAction::DedupCandidate { .. }) => {
                    if ember_core::stack_limit::cubin_is_readonly_dedup_safe(&pt) {
                        DedupProbe::Digest(ember_core::crypto::sha256(&pt))
                    } else {
                        DedupProbe::Unsafe
                    }
                }
                _ => DedupProbe::Unchecked,
            };
            Ok((pt, stack_need, probe))
        },
        |pos, (pt, stack_need, probe)| {
            if cancel.load(Ordering::Acquire) || crate::serve::shutdown::requested() {
                bail!("boot module load canceled");
            }
            on_module(items[pos].0, pt, stack_need, probe)
        },
    )
}

#[cfg(test)]
pub(super) fn decode_p2_modules_pipelined_shared_cancelable<F>(
    p2: &Arc<ember_core::payload2::Payload2>,
    items: &[(usize, u64, u64)],
    degree: usize,
    overlap_with_weights: bool,
    cancel: &AtomicBool,
    mut on_module: F,
) -> Result<()>
where
    F: FnMut(usize, Arc<Vec<u8>>) -> Result<()>,
{
    decode_p2_modules_pipelined_shared_with_stack(
        p2,
        items,
        degree,
        overlap_with_weights,
        cancel,
        None,
        |mod_idx, pt, _| on_module(mod_idx, pt),
    )
}

/// Pipelined payload-2 module decode sharing authenticated cubin plaintext
/// across `degree` concurrent rank threads via
/// [`ember_core::payload2::PayloadReader::read_resource_shared`].
#[cfg(test)]
pub(super) fn decode_p2_modules_pipelined_shared<F>(
    p2: &Arc<ember_core::payload2::Payload2>,
    items: &[(usize, u64, u64)],
    degree: usize,
    mut on_module: F,
) -> Result<()>
where
    F: FnMut(usize, Arc<Vec<u8>>) -> Result<()>,
{
    let never = AtomicBool::new(false);
    decode_p2_modules_pipelined_shared_with_stack(
        p2,
        items,
        degree,
        false,
        &never,
        None,
        |mod_idx, pt, _| on_module(mod_idx, pt),
    )
}

/// One initialized module global resolved on the concurrent module-loader
/// thread and handed back to the owning rank thread for [`AsyncGlobalUploader`]
/// enqueue (avoiding cross-thread `copy_order` mutation).
pub(super) struct PendingModuleGlobal {
    pub(super) module_name: String,
    pub(super) symbol: String,
    pub(super) file: String,
    pub(super) address: u64,
    pub(super) size: u64,
    pub(super) bytes: Option<Vec<u8>>,
}

/// Read any signed `kindle.kernels` asset (pure host I/O) and observe both
/// `kindle.kernels` and `--overlay` auxiliary cubins into `stack_plan` before
/// module loading so `CU_LIMIT_STACK_SIZE` is sized and applied strictly before
/// the first `cuModuleLoadData` call.
pub(super) fn preload_auxiliary_cubins(
    pkg: &mut ember_core::Package,
    kindle_mode: crate::kindle::Mode,
    overlay: Option<&crate::overlay::Overlay>,
    rank: usize,
    stack_plan: &mut super::stack_limit::StackLimitPlan,
) -> Result<Option<crate::kindle::Loaded>> {
    let kindle_loaded = if kindle_mode != crate::kindle::Mode::Off {
        match crate::kindle::load(pkg)? {
            Some(loaded) => {
                if overlay.is_some() {
                    bail!(
                        "--overlay refuses the package's signed {} asset: the signed kindle plan \
                         and an experimental overlay must not claim the same graph",
                        crate::kindle::OVERLAY_ASSET
                    );
                }
                stack_plan.observe_auxiliary_cubin(crate::kindle::MODULE, &loaded.cubin);
                Some(loaded)
            }
            None if kindle_mode == crate::kindle::Mode::Require => {
                bail!(
                    "--kindle require: the package carries no {} asset",
                    crate::kindle::OVERLAY_ASSET
                )
            }
            None => None,
        }
    } else {
        None
    };
    if let Some(overlay) = overlay {
        for image in overlay.modules_for(rank) {
            stack_plan.observe_auxiliary_cubin(&image.name, image.bytes.as_ref());
        }
    }
    Ok(kindle_loaded)
}

/// Load a pre-verified `kindle.kernels` cubin onto `cuda` and wire its catalog
/// and scratch arena once `CU_LIMIT_STACK_SIZE` has already been applied.
pub(super) fn install_preloaded_kindle(
    mut loaded: crate::kindle::Loaded,
    kindle_mode: crate::kindle::Mode,
    cuda: &ember_cuda::Cuda,
    dir: &mut ember_core::manifest::Directory,
    modules: &mut HashMap<String, ember_cuda::Module>,
) -> Result<crate::kindle::Loaded> {
    let module = cuda
        .load_module(&loaded.cubin)
        .context("load kindle.kernels asset")?;
    let targets = loaded.install_catalog(&mut dir.catalog);
    modules.insert(crate::kindle::MODULE.to_string(), module);
    match loaded.configure_scratch(dir) {
        Ok(()) => {}
        Err(error) if kindle_mode == crate::kindle::Mode::Require => {
            return Err(error.context("configure kindle scratch arena"));
        }
        Err(error) => {
            loaded.scratch = None;
            serve_err!(
                "[  warn  ] Kindle. scratch arena unavailable, routed graphs keep the package nodes: {error:#}"
            );
        }
    }
    serve_out!(
        "[    OK    ] Kindle. overlay loaded: {} function(s), {} rule(s), {} target row(s)",
        loaded.overlay.functions.len(),
        loaded.overlay.rules.len(),
        targets.len()
    );
    if let Some(arena) = &loaded.scratch {
        let offset = dir
            .device(&arena.device)
            .map(|device| arena.base.saturating_sub(device.va))
            .unwrap_or(arena.base);
        serve_out!(
            "[    OK    ] Kindle. scratch arena: device {}, offset {:#x}, {} B",
            arena.device,
            offset,
            arena.bytes
        );
    }
    Ok(loaded)
}

/// Output produced by [`load_p2_modules_overlapped`] once weight DMA finishes.
pub(super) struct OverlapModuleLoadOutput {
    pub(super) modules: HashMap<String, ember_cuda::Module>,
    pub(super) pending_globals: Vec<PendingModuleGlobal>,
    pub(super) applied_stack: Option<ember_core::stack_limit::AutoStackLimit>,
}

/// Per-module disposition chosen from signed rank catalog metadata before
/// loading cubins on the overlapped Payload-2 boot path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ModuleAction {
    /// Load unconditionally with its own `CUmodule` handle (declares
    /// initialized globals, has conflicting per-function catalog attributes,
    /// has a unique `(decoded_len, sig_id)`, or failed closed).
    AlwaysLoad,
    /// Global-free and unreferenced across every matching rank catalog when no
    /// matching catalog names `bf16_gemv_vec_t64_kernel`. Still validated via
    /// `check_module_image` before skipping `cuModuleLoadData`.
    SkipUnreferenced,
    /// Global-free, non-conflicting canonical catalog signature `sig_id`, and
    /// at least one sibling shares the same `(cubin_len, sig_id)`. Deduplicated
    /// only after `cubin_is_readonly_dedup_safe(pt)` and exact SHA-256 match.
    DedupCandidate { sig_id: u32 },
}

/// Summary counters emitted by [`ModuleDedupCache`] when at least one module is
/// deduplicated or skipped.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct ModuleLoadStats {
    total: usize,
    loaded: usize,
    deduplicated: usize,
    deduplicated_bytes: u64,
    unreferenced_skipped: usize,
    unreferenced_bytes: u64,
}

/// Zero-allocation borrowed attribute slice view for canonical module
/// signature deduplication.
#[derive(Clone, Copy)]
struct AttrsSlice<'a>(&'a [ember_core::manifest::Attribute]);

impl PartialEq for AttrsSlice<'_> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.0.len() == other.0.len()
            && self
                .0
                .iter()
                .zip(other.0)
                .all(|(a, b)| a.id == b.id && a.value == b.value)
    }
}

impl Eq for AttrsSlice<'_> {}

impl std::hash::Hash for AttrsSlice<'_> {
    #[inline]
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.0.len().hash(state);
        for a in self.0 {
            a.id.hash(state);
            a.value.hash(state);
        }
    }
}

type BorrowedModuleSig<'a> = Vec<(u32, &'a str, AttrsSlice<'a>)>;

/// Static, fail-closed module deduplication plan derived purely from signed
/// in-memory rank views (zero payload I/O).
struct ModuleDedupPlan {
    actions: Vec<ModuleAction>,
}

impl ModuleDedupPlan {
    fn from_catalogs(
        dir_modules: &[ember_core::manifest::ModuleResource],
        cubin_sizes: &[u64],
        catalogs: &[(u32, &[ember_core::CatalogRow])],
    ) -> Self {
        if catalogs.is_empty() || dir_modules.len() != cubin_sizes.len() {
            return Self {
                actions: vec![ModuleAction::AlwaysLoad; dir_modules.len()],
            };
        }

        let mut mod_idx_by_name: HashMap<&str, usize> = HashMap::with_capacity(dir_modules.len());
        let mut canonical_idx: Vec<usize> = Vec::with_capacity(dir_modules.len());
        let mut needs_sig: Vec<bool> = vec![false; dir_modules.len()];
        for (idx, m) in dir_modules.iter().enumerate() {
            let first = *mod_idx_by_name.entry(m.name.as_str()).or_insert(idx);
            canonical_idx.push(first);
            if m.globals.is_empty() {
                needs_sig[first] = true;
            }
        }

        let mut can_skip_unreferenced = true;
        let mut referenced: Vec<bool> = vec![false; dir_modules.len()];
        let mut per_mod: Vec<BorrowedModuleSig<'_>> =
            (0..dir_modules.len()).map(|_| Vec::new()).collect();
        for &(rank_id, catalog) in catalogs {
            for row in catalog {
                if can_skip_unreferenced && row.function == "bf16_gemv_vec_t64_kernel" {
                    can_skip_unreferenced = false;
                }
                if let Some(&first) = mod_idx_by_name.get(row.module.as_str()) {
                    referenced[first] = true;
                    if needs_sig[first] {
                        per_mod[first].push((
                            rank_id,
                            row.function.as_str(),
                            AttrsSlice(&row.attrs),
                        ));
                    }
                }
            }
        }

        let mut sig_intern: HashMap<BorrowedModuleSig<'_>, u32> = HashMap::new();
        let mut canonical_sig: Vec<Option<Option<u32>>> = vec![None; dir_modules.len()];
        let mut tentative: Vec<Option<u32>> = vec![None; dir_modules.len()];
        let mut len_sig_counts: HashMap<(u64, u32), usize> = HashMap::new();
        let mut actions = vec![ModuleAction::AlwaysLoad; dir_modules.len()];

        for (idx, m) in dir_modules.iter().enumerate() {
            if !m.globals.is_empty() {
                continue;
            }
            let first = canonical_idx[idx];
            if !referenced[first] {
                if can_skip_unreferenced {
                    actions[idx] = ModuleAction::SkipUnreferenced;
                }
                continue;
            }
            let maybe_sig = if let Some(cached) = canonical_sig[first] {
                cached
            } else {
                let mut rows = std::mem::take(&mut per_mod[first]);
                rows.sort_unstable_by(|a, b| (a.0, a.1).cmp(&(b.0, b.1)));
                let mut write = 0usize;
                let mut conflict = false;
                for read in 0..rows.len() {
                    if write > 0
                        && rows[write - 1].0 == rows[read].0
                        && rows[write - 1].1 == rows[read].1
                    {
                        if rows[write - 1].2 != rows[read].2 {
                            conflict = true;
                            break;
                        }
                    } else {
                        rows[write] = rows[read];
                        write += 1;
                    }
                }
                let computed = if conflict {
                    None
                } else {
                    rows.truncate(write);
                    let next_id = u32::try_from(sig_intern.len()).unwrap_or(u32::MAX);
                    Some(*sig_intern.entry(rows).or_insert(next_id))
                };
                canonical_sig[first] = Some(computed);
                computed
            };
            if let Some(sig_id) = maybe_sig {
                tentative[idx] = Some(sig_id);
                *len_sig_counts
                    .entry((cubin_sizes[idx], sig_id))
                    .or_insert(0) += 1;
            }
        }
        for (idx, maybe_sig) in tentative.into_iter().enumerate() {
            if let Some(sig_id) = maybe_sig {
                if len_sig_counts
                    .get(&(cubin_sizes[idx], sig_id))
                    .copied()
                    .unwrap_or(0)
                    >= 2
                {
                    actions[idx] = ModuleAction::DedupCandidate { sig_id };
                }
            }
        }
        Self { actions }
    }

    /// Build a plan matching `dir_modules` against `p2`'s signed in-memory rank
    /// views. Fails closed (`AlwaysLoad` for every module) if no rank view
    /// matches `dir_modules` verbatim.
    fn for_payload2(
        p2: &ember_core::payload2::Payload2,
        dir_modules: &[ember_core::manifest::ModuleResource],
        module_files: &HashMap<&str, &ember_core::manifest::FileRow>,
    ) -> Self {
        let matching: Vec<(u32, &[ember_core::CatalogRow])> = p2
            .rank_views()
            .iter()
            .filter(|view| {
                let mods = &view.directory.modules;
                mods.len() == dir_modules.len()
                    && mods.iter().zip(dir_modules).all(|(a, b)| {
                        a.name == b.name && a.cubin == b.cubin && a.globals.len() == b.globals.len()
                    })
            })
            .map(|view| (view.rank, view.directory.catalog.as_slice()))
            .collect();
        if matching.is_empty() {
            return Self {
                actions: vec![ModuleAction::AlwaysLoad; dir_modules.len()],
            };
        }
        let cubin_sizes: Vec<u64> = dir_modules
            .iter()
            .map(|m| module_files.get(m.cubin.as_str()).map_or(0, |f| f.size))
            .collect();
        Self::from_catalogs(dir_modules, &cubin_sizes, &matching)
    }

    #[inline]
    fn action(&self, mod_idx: usize) -> ModuleAction {
        self.actions
            .get(mod_idx)
            .copied()
            .unwrap_or(ModuleAction::AlwaysLoad)
    }
}

/// Runtime cache sharing `CUmodule` handles across byte-identical, read-only,
/// global-free cubins that carry identical signed catalog attribute signatures.
struct ModuleDedupCache<M: Copy> {
    plan: ModuleDedupPlan,
    loaded: HashMap<(usize, [u8; 32], u32), M>,
    stats: ModuleLoadStats,
}

impl<M: Copy> ModuleDedupCache<M> {
    fn new(plan: ModuleDedupPlan) -> Self {
        Self {
            plan,
            loaded: HashMap::new(),
            stats: ModuleLoadStats::default(),
        }
    }

    /// Resolve `mod_idx` (`m`, validated plaintext `pt`) to `Ok(None)` when
    /// skipped as unreferenced global-free, `Ok(Some(handle))` from cache when
    /// deduplicated, or `Ok(Some(load(pt)?))` otherwise.
    #[cfg(test)]
    fn resolve_or_load(
        &mut self,
        mod_idx: usize,
        m: &ember_core::manifest::ModuleResource,
        pt: &[u8],
        load: impl FnOnce(&[u8]) -> Result<M>,
    ) -> Result<Option<M>> {
        self.resolve_or_load_with_probe(mod_idx, m, pt, DedupProbe::Unchecked, load)
    }

    /// Resolve `mod_idx` using an optional worker-precomputed [`DedupProbe`]
    /// so read-only ELF64 scanning and SHA-256 hashing run off the serial CUDA
    /// thread whenever possible.
    fn resolve_or_load_with_probe(
        &mut self,
        mod_idx: usize,
        m: &ember_core::manifest::ModuleResource,
        pt: &[u8],
        probe: DedupProbe,
        load: impl FnOnce(&[u8]) -> Result<M>,
    ) -> Result<Option<M>> {
        self.stats.total += 1;
        if !m.globals.is_empty() {
            let handle = load(pt)?;
            self.stats.loaded += 1;
            return Ok(Some(handle));
        }
        match self.plan.action(mod_idx) {
            ModuleAction::SkipUnreferenced => {
                self.stats.unreferenced_skipped += 1;
                self.stats.unreferenced_bytes = self
                    .stats
                    .unreferenced_bytes
                    .saturating_add(pt.len() as u64);
                Ok(None)
            }
            ModuleAction::DedupCandidate { sig_id } => {
                let digest = match probe {
                    DedupProbe::Digest(d) => Some(d),
                    DedupProbe::Unsafe => None,
                    DedupProbe::Unchecked => {
                        if ember_core::stack_limit::cubin_is_readonly_dedup_safe(pt) {
                            Some(ember_core::crypto::sha256(pt))
                        } else {
                            None
                        }
                    }
                };
                if let Some(digest) = digest {
                    let key = (pt.len(), digest, sig_id);
                    if let Some(&existing) = self.loaded.get(&key) {
                        self.stats.deduplicated += 1;
                        self.stats.deduplicated_bytes = self
                            .stats
                            .deduplicated_bytes
                            .saturating_add(pt.len() as u64);
                        return Ok(Some(existing));
                    }
                    let handle = load(pt)?;
                    self.loaded.insert(key, handle);
                    self.stats.loaded += 1;
                    return Ok(Some(handle));
                }
                let handle = load(pt)?;
                self.stats.loaded += 1;
                Ok(Some(handle))
            }
            ModuleAction::AlwaysLoad => {
                let handle = load(pt)?;
                self.stats.loaded += 1;
                Ok(Some(handle))
            }
        }
    }

    fn note_skipped_unreferenced(&mut self, bytes: usize) {
        self.stats.total += 1;
        self.stats.unreferenced_skipped += 1;
        self.stats.unreferenced_bytes = self.stats.unreferenced_bytes.saturating_add(bytes as u64);
    }

    fn log_if_effective(&self) {
        if self.stats.deduplicated == 0 && self.stats.unreferenced_skipped == 0 {
            return;
        }
        const MIB: f64 = 1024.0 * 1024.0;
        serve_out!(
            "[    OK    ] Modules.  loaded {}/{} ({} duplicate read-only global-free skipped, \
             {:.2} MiB cubin; {} unreferenced global-free skipped, {:.2} MiB cubin)",
            self.stats.loaded,
            self.stats.total,
            self.stats.deduplicated,
            self.stats.deduplicated_bytes as f64 / MIB,
            self.stats.unreferenced_skipped,
            self.stats.unreferenced_bytes as f64 / MIB,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn load_one_overlapped_module(
    loader: &ember_cuda::BoundModuleLoader<'_>,
    globals_reader: &mut ember_core::payload2::PayloadReader,
    mod_idx: usize,
    m: &ember_core::manifest::ModuleResource,
    pt: &[u8],
    probe: DedupProbe,
    module_files: &HashMap<&str, &ember_core::manifest::FileRow>,
    dedup: &mut ModuleDedupCache<ember_cuda::Module>,
    modules: &mut HashMap<String, ember_cuda::Module>,
    pending_globals: &mut Vec<PendingModuleGlobal>,
) -> Result<()> {
    let Some(module) =
        dedup.resolve_or_load_with_probe(mod_idx, m, pt, probe, |img| loader.load_module(img))?
    else {
        return Ok(());
    };
    for global in &m.globals {
        if global.file.is_empty() {
            continue;
        }
        let bytes = match module_files.get(global.file.as_str()) {
            Some(file) => globals_reader
                .try_read_slice(file.offset, file.size)
                .with_context(|| {
                    format!(
                        "module {} global {} ({})",
                        m.name, global.symbol, global.file
                    )
                })?,
            None => None,
        };
        if let Some(ref b) = bytes {
            if b.len() as u64 != global.size {
                bail!(
                    "module {} global {}: manifest declares {} B, payload row holds {} B",
                    m.name,
                    global.symbol,
                    global.size,
                    b.len()
                );
            }
        }
        let (address, size) = loader
            .module_global(&module, &global.symbol)
            .with_context(|| format!("module {} global {}", m.name, global.symbol))?;
        if size as u64 != global.size {
            bail!(
                "module {} global {}: manifest declares {} B, cubin global holds {} B",
                m.name,
                global.symbol,
                global.size,
                size
            );
        }
        pending_globals.push(PendingModuleGlobal {
            module_name: m.name.clone(),
            symbol: global.symbol.clone(),
            file: global.file.clone(),
            address,
            size: global.size,
            bytes,
        });
    }
    modules.insert(m.name.clone(), module);
    Ok(())
}

/// Decode and load all Payload-2 cubins and resolve their initialized globals
/// on a helper thread bound to `boot_ctx` concurrently with weight uploads.
///
/// When `stack_plan.needs_pre_load_analysis(deterministic_full)` is true, all
/// cubins are decoded and statically analyzed in parallel first so
/// `cuCtxSetLimit(CU_LIMIT_STACK_SIZE, ...)` is applied strictly before the
/// first `cuModuleLoadData` call (while still overlapped with weight DMA).
#[allow(clippy::too_many_arguments)]
pub(super) fn load_p2_modules_overlapped(
    boot_ctx: ember_cuda::BootModuleContext<'_>,
    p2: &Arc<ember_core::payload2::Payload2>,
    dir_modules: &[ember_core::manifest::ModuleResource],
    module_files: &HashMap<&str, &ember_core::manifest::FileRow>,
    items: &[(usize, u64, u64)],
    degree: usize,
    cancel: &AtomicBool,
    stack_plan: &mut super::stack_limit::StackLimitPlan,
    deterministic_full: bool,
) -> Result<OverlapModuleLoadOutput> {
    let inner: Result<OverlapModuleLoadOutput> = boot_ctx.with_bound(|loader| {
        let mut globals_reader = p2.reader()?;
        let plan = ModuleDedupPlan::for_payload2(p2, dir_modules, module_files);
        let dedup_actions = plan.actions.clone();
        let mut dedup = ModuleDedupCache::new(plan);
        let mut modules = HashMap::with_capacity(items.len());
        let mut pending_globals = Vec::new();
        let applied_stack = if stack_plan.needs_pre_load_analysis(deterministic_full) {
            let stack_symbols = stack_plan.needed_by_mod_idx().cloned();
            let mut decoded: Vec<(usize, Arc<Vec<u8>>, DedupProbe)> =
                Vec::with_capacity(items.len());
            decode_p2_modules_pipelined_shared_inner(
                p2,
                items,
                degree,
                true,
                cancel,
                stack_symbols.as_ref(),
                Some(&dedup_actions),
                |mod_idx, pt, stack_need, probe| {
                    let m = &dir_modules[mod_idx];
                    super::check_module_image(&m.name, &pt)?;
                    if let Some(res) = stack_need {
                        stack_plan.observe_summary(&m.name, res);
                    }
                    if m.globals.is_empty()
                        && dedup.plan.action(mod_idx) == ModuleAction::SkipUnreferenced
                    {
                        dedup.note_skipped_unreferenced(pt.len());
                        return Ok(());
                    }
                    decoded.push((mod_idx, pt, probe));
                    Ok(())
                },
            )?;
            let applied = stack_plan
                .resolve_and_apply(deterministic_full, |bytes| loader.set_stack_limit(bytes))?;
            for (mod_idx, pt, probe) in decoded {
                if cancel.load(Ordering::Acquire) || crate::serve::shutdown::requested() {
                    bail!("boot module load canceled");
                }
                let m = &dir_modules[mod_idx];
                load_one_overlapped_module(
                    loader,
                    &mut globals_reader,
                    mod_idx,
                    m,
                    &pt,
                    probe,
                    module_files,
                    &mut dedup,
                    &mut modules,
                    &mut pending_globals,
                )?;
            }
            applied
        } else {
            let applied = stack_plan
                .resolve_and_apply(deterministic_full, |bytes| loader.set_stack_limit(bytes))?;
            decode_p2_modules_pipelined_shared_inner(
                p2,
                items,
                degree,
                true,
                cancel,
                None,
                Some(&dedup_actions),
                |mod_idx, pt, _, probe| {
                    let m = &dir_modules[mod_idx];
                    super::check_module_image(&m.name, &pt)?;
                    load_one_overlapped_module(
                        loader,
                        &mut globals_reader,
                        mod_idx,
                        m,
                        &pt,
                        probe,
                        module_files,
                        &mut dedup,
                        &mut modules,
                        &mut pending_globals,
                    )
                },
            )?;
            applied
        };
        dedup.log_if_effective();
        Ok(OverlapModuleLoadOutput {
            modules,
            pending_globals,
            applied_stack,
        })
    })?;
    inner
}

/// Run weight upload on the owning rank thread concurrently with module
/// decoding/loading on a scoped `"ember-boot-modules"` thread.
///
/// Always joins the scoped module thread before returning (guaranteeing any
/// `BootModuleContext` thread-context restore completes before `Cuda` drops),
/// cancels remaining module work if weight upload fails, and preserves exact
/// serial error precedence (a weight-upload error wins over a downstream or
/// canceled module-load error). Falls back to serial execution if thread
/// creation fails.
pub(super) fn run_overlapped_weight_and_module_load<U, M, FUpload, FModules>(
    upload_fn: FUpload,
    modules_fn: FModules,
) -> Result<(U, M)>
where
    M: Send,
    FUpload: FnOnce(&AtomicBool) -> Result<U>,
    FModules: FnOnce(&AtomicBool) -> Result<M> + Send,
{
    let cancel = AtomicBool::new(false);
    let slot = std::sync::Mutex::new(Some(modules_fn));
    std::thread::scope(|scope| {
        let cancel_ref = &cancel;
        let slot_ref = &slot;
        let spawned = std::thread::Builder::new()
            .name("ember-boot-modules".into())
            .spawn_scoped(scope, move || {
                let run_modules = slot_ref
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .take()
                    .expect("boot module loader closure available");
                run_modules(cancel_ref)
            });
        match spawned {
            Ok(handle) => {
                let upload_res = upload_fn(cancel_ref);
                if upload_res.is_err() {
                    cancel.store(true, Ordering::Release);
                }
                let mod_join = handle.join();
                let uploaded = upload_res?;
                let loaded = match mod_join {
                    Ok(res) => res?,
                    Err(_) => bail!("boot module loader thread panicked"),
                };
                Ok((uploaded, loaded))
            }
            Err(_) => {
                let uploaded = upload_fn(cancel_ref)?;
                let run_modules = slot
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .take()
                    .expect("fallback boot module loader closure available");
                let loaded = run_modules(cancel_ref)?;
                Ok((uploaded, loaded))
            }
        }
    })
}

/// Run one leg of the overlapped Load and record its wall time in `millis`
/// when it returns, whether or not it failed.
pub(super) fn timed<T>(
    millis: &std::sync::atomic::AtomicU64,
    leg: impl FnOnce() -> Result<T>,
) -> Result<T> {
    let started = std::time::Instant::now();
    let result = leg();
    millis.store(
        u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
        Ordering::Relaxed,
    );
    result
}

/// The `Load overlap.` line: how long the weight upload and the module load
/// each took while they ran together, and how long both took. The longer leg
/// is the one a faster disk or a faster module loader can shorten; the other
/// is already hidden behind it. If the overlap fell back to running the two
/// one after the other, the shared time is their sum.
///
/// The `modules` leg is `load_p2_modules_overlapped` alone: decode, load and
/// the reads of initialized globals. Their H2D copies are enqueued after the
/// overlap and finish later inside `Load.`, so with large globals the module
/// side of this line is smaller than the module work was.
pub(super) fn overlap_line(
    weights_ms: u64,
    modules: usize,
    modules_ms: u64,
    together: std::time::Duration,
) -> String {
    format!(
        "[    OK    ] Load overlap.  weights {:.1}s · {} modules {:.1}s · {:.1}s together",
        weights_ms as f64 / 1e3,
        modules,
        modules_ms as f64 / 1e3,
        together.as_secs_f64()
    )
}

/// Pipelined asynchronous uploader for initialized CUDA module globals.
///
/// Replaces per-global synchronous stream-0 `cuMemcpyHtoD` roundtrips with
/// async H2D copies out of one lazily created 4 MiB pinned staging buffer on a
/// dedicated boot stream, overlapping DMA with subsequent `cuModuleLoadData`
/// calls and fencing once via [`Self::finish`] at the end of module loading.
pub(super) struct AsyncGlobalUploader {
    stream: Option<u64>,
    pinned: Option<ember_cuda::Pinned>,
    used: usize,
    pending: bool,
    fallback_sync: bool,
}

impl AsyncGlobalUploader {
    pub(super) fn new() -> Self {
        Self {
            stream: None,
            pinned: None,
            used: 0,
            pending: false,
            fallback_sync: false,
        }
    }

    fn ensure_ready(&mut self, cuda: &ember_cuda::Cuda) -> bool {
        if self.fallback_sync {
            return false;
        }
        if self.stream.is_some() && self.pinned.is_some() {
            return true;
        }
        let Ok(stream) = cuda.stream_create() else {
            self.fallback_sync = true;
            return false;
        };
        match ember_cuda::Pinned::new(GLOBAL_STAGE_BYTES) {
            Ok(pinned) => {
                self.stream = Some(stream);
                self.pinned = Some(pinned);
                true
            }
            Err(_) => {
                let _ = cuda.stream_destroy(stream);
                self.fallback_sync = true;
                false
            }
        }
    }

    fn flush(&mut self, cuda: &ember_cuda::Cuda) -> Result<()> {
        if self.pending {
            if let Some(stream) = self.stream {
                cuda.stream_sync(stream)?;
            }
            self.pending = false;
        }
        self.used = 0;
        Ok(())
    }

    pub(super) fn enqueue(
        &mut self,
        cuda: &ember_cuda::Cuda,
        address: u64,
        bytes: &[u8],
    ) -> Result<()> {
        if bytes.is_empty() {
            return Ok(());
        }
        if !self.ensure_ready(cuda) {
            return cuda.copy_htod(address, bytes);
        }
        let cap = self.pinned.as_ref().map_or(0, ember_cuda::Pinned::len);
        if bytes.len() > cap {
            self.flush(cuda)?;
            return cuda.copy_htod(address, bytes);
        }
        if self.used.saturating_add(bytes.len()) > cap {
            self.flush(cuda)?;
        }
        let stream = self.stream.expect("checked in ensure_ready");
        let start = self.used;
        let end = start + bytes.len();
        let pinned = self.pinned.as_mut().expect("checked in ensure_ready");
        pinned.as_mut_slice()[start..end].copy_from_slice(bytes);
        cuda.copy_htod_async(stream, address, &pinned.as_slice()[start..end])?;
        self.used = end;
        self.pending = true;
        Ok(())
    }

    /// Synchronize any queued module-global DMA and release the temporary
    /// stream and pinned staging buffer.
    pub(super) fn finish(&mut self, cuda: &ember_cuda::Cuda) -> Result<()> {
        let sync_res = self.flush(cuda);
        if let Some(stream) = self.stream.take() {
            let _ = cuda.stream_destroy(stream);
        }
        self.pinned = None;
        sync_res
    }

    /// Error-path teardown: wait for any in-flight async DMA before releasing
    /// the pinned staging buffer and boot stream so no copy reads freed host
    /// memory.
    pub(super) fn abort(&mut self, cuda: &ember_cuda::Cuda) {
        if self.pending {
            if let Some(stream) = self.stream {
                let _ = cuda.stream_sync(stream);
            }
            self.pending = false;
        }
        if let Some(stream) = self.stream.take() {
            let _ = cuda.stream_destroy(stream);
        }
        self.pinned = None;
        self.used = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn p2_module_decode_workers_scales_by_degree_and_preserves_single_rank() {
        let big = 64u64 << 20;
        let single = p2_module_decode_workers(10_000, big, 1);
        let quad = p2_module_decode_workers(10_000, big, 4);
        assert!((1..=16).contains(&single));
        assert!((1..=12).contains(&quad));
        assert!(
            quad <= single,
            "4-rank per-rank cap ({quad}) must not exceed single-rank ({single})"
        );
        // Tiny / single-module batches stay single-threaded.
        assert_eq!(p2_module_decode_workers(1, big, 4), 1);
        assert_eq!(p2_module_decode_workers(10, 1024, 4), 1);
    }

    #[test]
    fn shared_pipelined_decode_matches_sequential_and_deduplicates_across_four_ranks() {
        let fixtures = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures");
        let pub_raw = std::fs::read(fixtures.join("publisher-abi5-fixture.json")).unwrap();
        let pub_val: serde_json::Value = serde_json::from_slice(&pub_raw).unwrap();
        let entry = pub_val.as_array().map(|a| &a[0]).unwrap_or(&pub_val);
        let mut p2_key = [0u8; 32];
        for (i, b) in entry["public_key"].as_array().unwrap().iter().enumerate() {
            p2_key[i] = u8::try_from(b.as_u64().unwrap()).unwrap();
        }
        let mut pkg =
            ember_core::Package::open(fixtures.join("abi5-ple-spec.safetensors")).unwrap();
        pkg.verify_serving(&p2_key).unwrap();
        let p2 = pkg.payload2_shared().unwrap();
        let raw = pkg.manifest_raw.clone();
        let meta = pkg.metadata_of(&raw).unwrap();
        let dir = meta.directory().unwrap();
        let spans: Vec<(usize, u64, u64)> = dir
            .graphs
            .iter()
            .enumerate()
            .filter_map(|(i, g)| dir.file(&g.file).map(|f| (i, f.offset, f.size)))
            .collect();
        assert!(!spans.is_empty());

        let mut seq_reader = pkg.payload2_reader().unwrap().unwrap();
        let seq_out: Vec<(usize, Vec<u8>)> = spans
            .iter()
            .map(|&(i, off, sz)| (i, seq_reader.read_resource(off, sz).unwrap()))
            .collect();

        // Simulate 4 concurrent ranks decoding the exact same shared Payload2.
        let barrier = Arc::new(std::sync::Barrier::new(4));
        let handles: Vec<_> = (0..4)
            .map(|_| {
                let p2 = Arc::clone(&p2);
                let spans = spans.clone();
                let barrier = Arc::clone(&barrier);
                std::thread::spawn(move || {
                    barrier.wait();
                    let mut out = Vec::with_capacity(spans.len());
                    decode_p2_modules_pipelined_shared(&p2, &spans, 4, |idx, pt| {
                        out.push((idx, pt.to_vec()));
                        Ok(())
                    })
                    .unwrap();
                    out
                })
            })
            .collect();

        for h in handles {
            assert_eq!(h.join().unwrap(), seq_out);
        }
    }

    #[test]
    fn can_overlap_p2_boot_modules_enforces_every_fail_closed_gate() {
        assert!(can_overlap_p2_boot_modules(
            false, true, true, 2, false, false
        ));
        assert!(can_overlap_p2_boot_modules(
            false, true, true, 10_804, false, false
        ));
        assert!(!can_overlap_p2_boot_modules(
            true, true, true, 8, false, false
        ));
        assert!(!can_overlap_p2_boot_modules(
            false, false, true, 8, false, false
        ));
        assert!(!can_overlap_p2_boot_modules(
            false, true, false, 8, false, false
        ));
        assert!(!can_overlap_p2_boot_modules(
            false, true, true, 0, false, false
        ));
        assert!(!can_overlap_p2_boot_modules(
            false, true, true, 1, false, false
        ));
        assert!(!can_overlap_p2_boot_modules(
            false, true, true, 8, true, false
        ));
        assert!(!can_overlap_p2_boot_modules(
            false, true, true, 8, false, true
        ));

        let big = 64u64 << 20;
        let single_ov = p2_module_decode_workers_for_overlap(10_000, big, 1);
        let quad_ov = p2_module_decode_workers_for_overlap(10_000, big, 4);
        assert!((1..=12).contains(&single_ov));
        assert!((1..=8).contains(&quad_ov));
        assert!(quad_ov <= single_ov);
    }

    #[test]
    fn overlapped_weight_and_module_load_runs_concurrently_cancels_and_preserves_precedence() {
        use std::sync::atomic::AtomicUsize;

        // 1. Prove true concurrency with a 2-party barrier (would deadlock if serial).
        let barrier = Arc::new(std::sync::Barrier::new(2));
        let b_up = Arc::clone(&barrier);
        let b_mod = Arc::clone(&barrier);
        let (up_val, mod_val) = run_overlapped_weight_and_module_load(
            move |_cancel| {
                b_up.wait();
                Ok(75_000_000_000u64)
            },
            move |_cancel| {
                b_mod.wait();
                Ok(10_804usize)
            },
        )
        .expect("concurrent upload + module load succeeds");
        assert_eq!(up_val, 75_000_000_000);
        assert_eq!(mod_val, 10_804);

        // 2. Upload error cancels module loader, joins it cleanly before returning,
        //    and takes precedence over the canceled/failed module loader error.
        let mod_finished = Arc::new(AtomicBool::new(false));
        let mod_saw_cancel = Arc::new(AtomicBool::new(false));
        let fin_ref = Arc::clone(&mod_finished);
        let saw_ref = Arc::clone(&mod_saw_cancel);
        let err = run_overlapped_weight_and_module_load::<u64, usize, _, _>(
            |_cancel| bail!("injected weight DMA failure"),
            move |cancel| {
                while !cancel.load(Ordering::Acquire) {
                    std::thread::yield_now();
                }
                saw_ref.store(true, Ordering::Release);
                fin_ref.store(true, Ordering::Release);
                bail!("secondary module failure after cancel")
            },
        )
        .expect_err("weight failure must propagate");
        assert!(mod_finished.load(Ordering::Acquire));
        assert!(mod_saw_cancel.load(Ordering::Acquire));
        assert!(err.to_string().contains("injected weight DMA failure"));

        // 3. Module error propagates cleanly when weight upload succeeds.
        let mod_err = run_overlapped_weight_and_module_load::<u64, usize, _, _>(
            |_cancel| Ok(42),
            |_cancel| bail!("injected cubin verification failure"),
        )
        .expect_err("module failure must propagate");
        assert!(mod_err
            .to_string()
            .contains("injected cubin verification failure"));

        // 4. Cancelable Payload-2 pipeline halts promptly when `cancel` is already set.
        let fixtures = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures");
        let pub_raw = std::fs::read(fixtures.join("publisher-abi5-fixture.json")).unwrap();
        let pub_val: serde_json::Value = serde_json::from_slice(&pub_raw).unwrap();
        let entry = pub_val.as_array().map(|a| &a[0]).unwrap_or(&pub_val);
        let mut p2_key = [0u8; 32];
        for (i, b) in entry["public_key"].as_array().unwrap().iter().enumerate() {
            p2_key[i] = u8::try_from(b.as_u64().unwrap()).unwrap();
        }
        let mut pkg =
            ember_core::Package::open(fixtures.join("abi5-ple-spec.safetensors")).unwrap();
        pkg.verify_serving(&p2_key).unwrap();
        let p2 = pkg.payload2_shared().unwrap();
        let raw = pkg.manifest_raw.clone();
        let meta = pkg.metadata_of(&raw).unwrap();
        let dir = meta.directory().unwrap();
        let spans: Vec<(usize, u64, u64)> = dir
            .graphs
            .iter()
            .enumerate()
            .filter_map(|(i, g)| dir.file(&g.file).map(|f| (i, f.offset, f.size)))
            .collect();
        let pre_canceled = AtomicBool::new(true);
        let visited = AtomicUsize::new(0);
        let cancel_res = decode_p2_modules_pipelined_shared_cancelable(
            &p2,
            &spans,
            4,
            true,
            &pre_canceled,
            |_, _| {
                visited.fetch_add(1, Ordering::Relaxed);
                Ok(())
            },
        );
        assert!(cancel_res.is_err());
        assert_eq!(visited.load(Ordering::Relaxed), 0);
    }

    fn tiny_elf64_cubin(sec_name: &str, kind: u32, flags: u64, size: u64, fill: u8) -> Vec<u8> {
        let mut shstrtab = vec![0u8];
        let shstr_off = shstrtab.len() as u32;
        shstrtab.extend_from_slice(b".shstrtab\0");
        let sec_off = shstrtab.len() as u32;
        shstrtab.extend_from_slice(sec_name.as_bytes());
        shstrtab.push(0);

        let mut out = vec![0u8; 64];
        out[0..4].copy_from_slice(b"\x7fELF");
        out[4] = 2;
        out[5] = 1;
        out[6] = 1;
        let str_file_off = out.len() as u64;
        out.extend_from_slice(&shstrtab);
        let data_file_off = if kind == 8 {
            0
        } else {
            let off = out.len() as u64;
            out.resize(out.len() + size as usize, fill);
            off
        };
        let shoff = out.len() as u64;
        for (name, skind, sflags, off, ssize) in [
            (0u32, 0u32, 0u64, 0u64, 0u64),
            (shstr_off, 3, 0, str_file_off, shstrtab.len() as u64),
            (sec_off, kind, flags, data_file_off, size),
        ] {
            let mut h = [0u8; 64];
            h[0..4].copy_from_slice(&name.to_le_bytes());
            h[4..8].copy_from_slice(&skind.to_le_bytes());
            h[8..16].copy_from_slice(&sflags.to_le_bytes());
            h[24..32].copy_from_slice(&off.to_le_bytes());
            h[32..40].copy_from_slice(&ssize.to_le_bytes());
            out.extend_from_slice(&h);
        }
        out[0x28..0x30].copy_from_slice(&shoff.to_le_bytes());
        out[0x3a..0x3c].copy_from_slice(&64u16.to_le_bytes());
        out[0x3c..0x3e].copy_from_slice(&3u16.to_le_bytes());
        out[0x3e..0x40].copy_from_slice(&1u16.to_le_bytes());
        out
    }

    #[test]
    fn module_dedup_shares_readonly_global_free_and_fails_closed_otherwise() {
        use ember_core::manifest::{Attribute, CatalogRow, Global, ModuleResource};

        let mk_mod = |name: &str, with_global: bool| ModuleResource {
            name: name.to_string(),
            cubin: format!("{name}.cubin"),
            globals: if with_global {
                vec![Global {
                    symbol: "g".into(),
                    file: "g.bin".into(),
                    size: 4,
                }]
            } else {
                Vec::new()
            },
        };
        let mk_row = |module: &str, function: &str, attrs: &[(u32, i32)]| CatalogRow {
            module: module.to_string(),
            function: function.to_string(),
            kinds: vec![8],
            attrs: attrs
                .iter()
                .map(|&(id, value)| Attribute { id, value })
                .collect(),
        };

        let ro_a = tiny_elf64_cubin(".text.k", 1, 0x6, 32, 0xAA);
        let ro_b = tiny_elf64_cubin(".text.k", 1, 0x6, 32, 0xBB);
        let rw_g = tiny_elf64_cubin(".nv.global.init", 1, 0x3, 32, 0xCC);
        let mods = vec![
            mk_mod("m_ro_0", false),
            mk_mod("m_ro_1_dup", false),
            mk_mod("m_ro_2_diff_attr", false),
            mk_mod("m_ro_3_diff_bytes", false),
            mk_mod("m_rw_0", false),
            mk_mod("m_rw_1_dup", false),
            mk_mod("m_glob_0", true),
            mk_mod("m_glob_1_dup", true),
            mk_mod("m_conflict_0", false),
            mk_mod("m_conflict_1", false),
            mk_mod("m_unused", false),
        ];
        let images: Vec<&[u8]> = vec![
            &ro_a, &ro_a, &ro_a, &ro_b, &rw_g, &rw_g, &ro_a, &ro_a, &ro_a, &ro_a, &ro_a,
        ];
        let sizes: Vec<u64> = images.iter().map(|b| b.len() as u64).collect();
        let catalog = vec![
            mk_row("m_ro_0", "k", &[(8, 49_152)]),
            mk_row("m_ro_1_dup", "k", &[(8, 49_152)]),
            mk_row("m_ro_2_diff_attr", "k", &[(8, 98_304)]),
            mk_row("m_ro_3_diff_bytes", "k", &[(8, 49_152)]),
            mk_row("m_rw_0", "k", &[(8, 49_152)]),
            mk_row("m_rw_1_dup", "k", &[(8, 49_152)]),
            mk_row("m_glob_0", "k", &[(8, 49_152)]),
            mk_row("m_glob_1_dup", "k", &[(8, 49_152)]),
            mk_row("m_conflict_0", "k", &[(8, 49_152)]),
            mk_row("m_conflict_0", "k", &[(8, 65_536)]),
            mk_row("m_conflict_1", "k", &[(8, 49_152)]),
            mk_row("m_conflict_1", "k", &[(8, 65_536)]),
        ];

        let plan = ModuleDedupPlan::from_catalogs(&mods, &sizes, &[(0, &catalog)]);
        let mut cache: ModuleDedupCache<u64> = ModuleDedupCache::new(plan);
        let mut next_handle = 100u64;
        let mut resolved: HashMap<String, u64> = HashMap::new();
        for (idx, (m, img)) in mods.iter().zip(&images).enumerate() {
            if let Some(h) = cache
                .resolve_or_load(idx, m, img, |_| {
                    let h = next_handle;
                    next_handle += 1;
                    Ok(h)
                })
                .unwrap()
            {
                resolved.insert(m.name.clone(), h);
            }
        }
        assert_eq!(resolved["m_ro_0"], resolved["m_ro_1_dup"]);
        assert_ne!(resolved["m_ro_0"], resolved["m_ro_2_diff_attr"]);
        assert_ne!(resolved["m_ro_0"], resolved["m_ro_3_diff_bytes"]);
        assert_ne!(resolved["m_rw_0"], resolved["m_rw_1_dup"]);
        assert_ne!(resolved["m_glob_0"], resolved["m_glob_1_dup"]);
        assert_ne!(resolved["m_conflict_0"], resolved["m_conflict_1"]);
        assert!(!resolved.contains_key("m_unused"));
        assert_eq!(cache.stats.total, 11);
        assert_eq!(cache.stats.loaded, 9);
        assert_eq!(cache.stats.deduplicated, 1);
        assert_eq!(cache.stats.deduplicated_bytes, ro_a.len() as u64);
        assert_eq!(cache.stats.unreferenced_skipped, 1);
        assert_eq!(cache.stats.unreferenced_bytes, ro_a.len() as u64);

        // When `bf16_gemv_vec_t64_kernel` appears in the catalog, unreferenced
        // modules stay loaded so `resolve_gemv_row0_for_catalog` can scan them.
        let mut gemv_cat = catalog.clone();
        gemv_cat.push(mk_row("m_ro_0", "bf16_gemv_vec_t64_kernel", &[]));
        let gemv_plan = ModuleDedupPlan::from_catalogs(&mods, &sizes, &[(0, &gemv_cat)]);
        assert_eq!(gemv_plan.action(10), ModuleAction::AlwaysLoad);
        assert!(super::super::check_module_image("m_unused", b"bad").is_err());

        // Precomputed worker-side `DedupProbe` must produce identical handle
        // sharing and stats as inline `DedupProbe::Unchecked`.
        let probe_plan = ModuleDedupPlan::from_catalogs(&mods, &sizes, &[(0, &catalog)]);
        let mut probed_cache: ModuleDedupCache<u64> = ModuleDedupCache::new(probe_plan);
        let mut next_h = 100u64;
        let mut probed_resolved: HashMap<String, u64> = HashMap::new();
        for (idx, (m, img)) in mods.iter().zip(&images).enumerate() {
            let probe = if matches!(
                probed_cache.plan.action(idx),
                ModuleAction::DedupCandidate { .. }
            ) {
                if ember_core::stack_limit::cubin_is_readonly_dedup_safe(img) {
                    DedupProbe::Digest(ember_core::crypto::sha256(img))
                } else {
                    DedupProbe::Unsafe
                }
            } else {
                DedupProbe::Unchecked
            };
            if let Some(h) = probed_cache
                .resolve_or_load_with_probe(idx, m, img, probe, |_| {
                    let h = next_h;
                    next_h += 1;
                    Ok(h)
                })
                .unwrap()
            {
                probed_resolved.insert(m.name.clone(), h);
            }
        }
        assert_eq!(probed_resolved, resolved);
        assert_eq!(probed_cache.stats, cache.stats);
    }

    #[test]
    #[ignore = "CPU A/B microbenchmark for zero-alloc borrowed ModuleDedupPlan::from_catalogs"]
    fn bench_module_dedup_plan_from_catalogs() {
        use ember_core::manifest::{Attribute, CatalogRow, ModuleResource};
        use std::collections::{BTreeMap, HashSet};

        // Realistic 4-rank DSV4.1-scale package: 400 modules x 4 ranks x 16 functions = 25,600 rows.
        let n_mods = 400usize;
        let mods: Vec<ModuleResource> = (0..n_mods)
            .map(|i| ModuleResource {
                name: format!("module_{i:04}"),
                cubin: format!("module_{i:04}.cubin"),
                globals: Vec::new(),
            })
            .collect();
        let sizes: Vec<u64> = (0..n_mods)
            .map(|i| 131_072 + ((i % 20) as u64) * 4096)
            .collect();
        let catalogs_owned: Vec<(u32, Vec<CatalogRow>)> = (0..4u32)
            .map(|rank| {
                let mut rows = Vec::with_capacity(n_mods * 16);
                for (m, mod_res) in mods.iter().enumerate() {
                    let sig_group = m % 20;
                    for f in 0..16usize {
                        rows.push(CatalogRow {
                            module: mod_res.name.clone(),
                            function: format!("kernel_group_{sig_group}_fn_{f:02}"),
                            kinds: vec![8],
                            attrs: vec![
                                Attribute {
                                    id: 8,
                                    value: (49_152 + f * 1024) as i32,
                                },
                                Attribute {
                                    id: 12,
                                    value: (sig_group as i32) * 16,
                                },
                            ],
                        });
                    }
                }
                (rank, rows)
            })
            .collect();
        let catalogs: Vec<(u32, &[CatalogRow])> = catalogs_owned
            .iter()
            .map(|(r, rows)| (*r, rows.as_slice()))
            .collect();

        // Pre-PR baseline mirroring owned BTreeMap + Vec<(u32, i32)> + String clone.
        fn old_from_catalogs(
            dir_modules: &[ModuleResource],
            cubin_sizes: &[u64],
            catalogs: &[(u32, &[CatalogRow])],
        ) -> Vec<ModuleAction> {
            let can_skip_unreferenced = !catalogs.iter().any(|(_, cat)| {
                cat.iter()
                    .any(|row| row.function == "bf16_gemv_vec_t64_kernel")
            });
            let mut referenced: HashSet<&str> = HashSet::with_capacity(dir_modules.len());
            let mut conflicting: HashSet<&str> = HashSet::new();
            let mut per_mod: HashMap<&str, BTreeMap<(u32, &str), Vec<(u32, i32)>>> =
                HashMap::with_capacity(dir_modules.len());
            for &(rank_id, catalog) in catalogs {
                for row in catalog {
                    let mname = row.module.as_str();
                    referenced.insert(mname);
                    if conflicting.contains(mname) {
                        continue;
                    }
                    let attrs: Vec<(u32, i32)> =
                        row.attrs.iter().map(|a| (a.id, a.value)).collect();
                    let entry = per_mod.entry(mname).or_default();
                    match entry.get(&(rank_id, row.function.as_str())) {
                        Some(prev) if prev != &attrs => {
                            conflicting.insert(mname);
                        }
                        Some(_) => {}
                        None => {
                            entry.insert((rank_id, row.function.as_str()), attrs);
                        }
                    }
                }
            }
            let mut sig_intern: HashMap<Vec<(u32, String, Vec<(u32, i32)>)>, u32> = HashMap::new();
            let mut tentative: Vec<Option<u32>> = vec![None; dir_modules.len()];
            let mut len_sig_counts: HashMap<(u64, u32), usize> = HashMap::new();
            let mut actions = vec![ModuleAction::AlwaysLoad; dir_modules.len()];
            for (idx, m) in dir_modules.iter().enumerate() {
                if !m.globals.is_empty() {
                    continue;
                }
                if !referenced.contains(m.name.as_str()) {
                    if can_skip_unreferenced {
                        actions[idx] = ModuleAction::SkipUnreferenced;
                    }
                    continue;
                }
                if conflicting.contains(m.name.as_str()) {
                    continue;
                }
                let sig: Vec<(u32, String, Vec<(u32, i32)>)> = per_mod
                    .get(m.name.as_str())
                    .map(|map| {
                        map.iter()
                            .map(|(&(r, f), attrs)| (r, f.to_string(), attrs.clone()))
                            .collect()
                    })
                    .unwrap_or_default();
                let next_id = u32::try_from(sig_intern.len()).unwrap_or(u32::MAX);
                let sig_id = *sig_intern.entry(sig).or_insert(next_id);
                tentative[idx] = Some(sig_id);
                *len_sig_counts
                    .entry((cubin_sizes[idx], sig_id))
                    .or_insert(0) += 1;
            }
            for (idx, maybe_sig) in tentative.into_iter().enumerate() {
                if let Some(sig_id) = maybe_sig {
                    if len_sig_counts
                        .get(&(cubin_sizes[idx], sig_id))
                        .copied()
                        .unwrap_or(0)
                        >= 2
                    {
                        actions[idx] = ModuleAction::DedupCandidate { sig_id };
                    }
                }
            }
            actions
        }

        let got = ModuleDedupPlan::from_catalogs(&mods, &sizes, &catalogs).actions;
        let want = old_from_catalogs(&mods, &sizes, &catalogs);
        assert_eq!(got, want);

        let iters = 60u32;
        let mut new_ns = 0.0f64;
        let mut old_ns = 0.0f64;
        for _ in 0..iters {
            let t0 = std::time::Instant::now();
            let p = ModuleDedupPlan::from_catalogs(
                std::hint::black_box(&mods),
                std::hint::black_box(&sizes),
                std::hint::black_box(&catalogs),
            );
            std::hint::black_box(p.actions.len());
            new_ns += t0.elapsed().as_secs_f64() * 1e9;

            let t1 = std::time::Instant::now();
            let p_old = old_from_catalogs(
                std::hint::black_box(&mods),
                std::hint::black_box(&sizes),
                std::hint::black_box(&catalogs),
            );
            std::hint::black_box(p_old.len());
            old_ns += t1.elapsed().as_secs_f64() * 1e9;
        }
        let new_us = new_ns / (1e3 * f64::from(iters));
        let old_us = old_ns / (1e3 * f64::from(iters));
        eprintln!(
            "BENCH_MODULE_DEDUP from_catalogs_25k={old_us:.1}->{new_us:.1}us ({:.2}x)",
            old_us / new_us
        );
    }
}
