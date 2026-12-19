//! Parallel, context-bound `CUgraph` template construction for boot-time
//! Payload-2 graph seeding.
//!
//! During boot seeding (`preinstantiate_speculative_ladder`,
//! `preinstantiate_catalogue`, and deferred tier-2 seeding), the rank's main
//! thread previously built every uninstantiated `CUgraph` serially (up to
//! ~10,700 `cuGraphAddKernelNode_v2`, `cuGraphKernelNodeSetAttribute`, bind,
//! memset, event-wait, ordering, and `cuGraphAddDependencies_v2` calls per
//! graph across ~130+ graphs) before running `cuGraphInstantiateWithFlags` and
//! `cuGraphUpload`.
//!
//! Building an uninstantiated `CUgraph` allocates host-side graph storage only
//! and touches zero GPU VRAM. This module lets the persistent Payload-2
//! streaming worker threads build pure-package `CUgraph` templates in parallel
//! on distinct `CUgraph` handles through [`ember_cuda::BootGraphContext`] and
//! [`ember_cuda::BoundGraphBuilder`], overlapping CPU/driver graph-record
//! construction with foreground `cuGraphInstantiateWithFlags`, `cuGraphUpload`,
//! and deterministic VRAM-margin accounting on the rank's main thread.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use anyhow::{bail, Result};
use ember_core::graph::{CompactGraph, CompactNode, CompactRecord};
use ember_core::manifest::CatalogRow;
use ember_core::rank::OwnArgumentAudit;
use ember_core::Graph;
#[cfg(test)]
use ember_core::Record;

use crate::logits_gather::{self, Buffers, DeviceRange, Plan as GatherPlan, Route as GatherRoute};
#[cfg(test)]
use crate::session::{apply_launch_attributes, lane_prefill_shape};
use crate::session::{
    check_kernel_abi, instantiate_built_graph, lane_prefill_smem, memset_params, seed_profile,
    BuiltCudaGraph, CheckedKernel, KernelMetaCacheInner,
};
use crate::Session;

/// Abstract driver operations required to construct an uninstantiated `CUgraph`
/// template on a worker thread.
///
/// Monomorphized over [`ember_cuda::BoundGraphBuilder`] on the serving path
/// (zero virtual dispatch) and over deterministic recording/hashing backends in
/// CPU parity tests and paired release benchmarks.
pub(crate) trait GraphBuildBackend {
    type Module: Copy + Send + Sync;
    type Function: Copy + Send + Sync;

    fn function(&self, module: &Self::Module, name: &str) -> Result<Self::Function>;
    fn func_param_info(&self, f: &Self::Function, index: usize) -> Result<Option<(usize, usize)>>;
    fn parameter_widths_uncached(&self, f: &Self::Function) -> Result<Arc<[usize]>>;
    fn set_max_dynamic_smem(&self, f: &Self::Function, bytes: u32) -> Result<()>;
    fn graph_create(&self) -> Result<u64>;
    #[allow(clippy::too_many_arguments)]
    fn graph_add_kernel_ref(
        &self,
        graph: u64,
        deps: &[u64],
        func: &Self::Function,
        grid: [u32; 3],
        block: [u32; 3],
        smem: u32,
        args: ember_cuda::AlignedArgRef<'_>,
        widths: &[usize],
    ) -> Result<u64>;
    fn graph_set_kernel_attribute(&self, node: u64, id: u64, value: &[u8]) -> Result<()>;
    fn graph_add_memcpy(
        &self,
        graph: u64,
        deps: &[u64],
        dst: u64,
        src: u64,
        len: u64,
    ) -> Result<u64>;
    fn graph_add_memset(
        &self,
        graph: u64,
        deps: &[u64],
        dst: u64,
        params: ember_cuda::MemsetParams,
    ) -> Result<u64>;
    fn graph_add_empty(&self, graph: u64, deps: &[u64]) -> Result<u64>;
    fn graph_add_event_wait(&self, graph: u64, deps: &[u64], event: u64) -> Result<u64>;
    fn graph_add_dependency(&self, graph: u64, from: u64, to: u64) -> Result<()>;
    fn graph_add_dependencies(&self, graph: u64, from: &[u64], to: &[u64]) -> Result<()>;
    fn graph_instantiate_with_flags(&self, graph: u64, flags: u64) -> Result<u64>;
    fn graph_destroy(&self, graph: u64) -> Result<()>;
}

impl GraphBuildBackend for ember_cuda::BoundGraphBuilder<'_> {
    type Module = ember_cuda::Module;
    type Function = ember_cuda::Function;

    #[inline]
    fn function(&self, module: &Self::Module, name: &str) -> Result<Self::Function> {
        ember_cuda::BoundGraphBuilder::function(self, module, name)
    }

    #[inline]
    fn func_param_info(&self, f: &Self::Function, index: usize) -> Result<Option<(usize, usize)>> {
        ember_cuda::BoundGraphBuilder::func_param_info(self, f, index)
    }

    #[inline]
    fn parameter_widths_uncached(&self, f: &Self::Function) -> Result<Arc<[usize]>> {
        ember_cuda::BoundGraphBuilder::parameter_widths_uncached(self, f)
    }

    #[inline]
    fn set_max_dynamic_smem(&self, f: &Self::Function, bytes: u32) -> Result<()> {
        ember_cuda::BoundGraphBuilder::set_max_dynamic_smem(self, f, bytes)
    }

    #[inline]
    fn graph_create(&self) -> Result<u64> {
        ember_cuda::BoundGraphBuilder::graph_create(self)
    }

    #[inline]
    fn graph_add_kernel_ref(
        &self,
        graph: u64,
        deps: &[u64],
        func: &Self::Function,
        grid: [u32; 3],
        block: [u32; 3],
        smem: u32,
        args: ember_cuda::AlignedArgRef<'_>,
        widths: &[usize],
    ) -> Result<u64> {
        ember_cuda::BoundGraphBuilder::graph_add_kernel_ref(
            self, graph, deps, func, grid, block, smem, args, widths,
        )
    }

    #[inline]
    fn graph_set_kernel_attribute(&self, node: u64, id: u64, value: &[u8]) -> Result<()> {
        ember_cuda::BoundGraphBuilder::graph_set_kernel_attribute(self, node, id, value)
    }

    #[inline]
    fn graph_add_memcpy(
        &self,
        graph: u64,
        deps: &[u64],
        dst: u64,
        src: u64,
        len: u64,
    ) -> Result<u64> {
        ember_cuda::BoundGraphBuilder::graph_add_memcpy(self, graph, deps, dst, src, len)
    }

    #[inline]
    fn graph_add_memset(
        &self,
        graph: u64,
        deps: &[u64],
        dst: u64,
        params: ember_cuda::MemsetParams,
    ) -> Result<u64> {
        ember_cuda::BoundGraphBuilder::graph_add_memset(self, graph, deps, dst, params)
    }

    #[inline]
    fn graph_add_empty(&self, graph: u64, deps: &[u64]) -> Result<u64> {
        ember_cuda::BoundGraphBuilder::graph_add_empty(self, graph, deps)
    }

    #[inline]
    fn graph_add_event_wait(&self, graph: u64, deps: &[u64], event: u64) -> Result<u64> {
        ember_cuda::BoundGraphBuilder::graph_add_event_wait(self, graph, deps, event)
    }

    #[inline]
    fn graph_add_dependency(&self, graph: u64, from: u64, to: u64) -> Result<()> {
        ember_cuda::BoundGraphBuilder::graph_add_dependency(self, graph, from, to)
    }

    #[inline]
    fn graph_add_dependencies(&self, graph: u64, from: &[u64], to: &[u64]) -> Result<()> {
        ember_cuda::BoundGraphBuilder::graph_add_dependencies(self, graph, from, to)
    }

    #[inline]
    fn graph_instantiate_with_flags(&self, graph: u64, flags: u64) -> Result<u64> {
        ember_cuda::BoundGraphBuilder::graph_instantiate_with_flags(self, graph, flags)
    }

    #[inline]
    fn graph_destroy(&self, graph: u64) -> Result<()> {
        ember_cuda::BoundGraphBuilder::graph_destroy(self, graph)
    }
}

#[derive(Clone)]
enum CatalogRowError {
    MissingModule,
    MissingFunc(String),
    Abi(String),
}

#[derive(Clone)]
struct CachedLaneKernel<F> {
    func: F,
    widths: Option<Arc<[usize]>>,
    smem: u32,
}

/// Thread-safe, per-catalog-row function handle, ABI-verified parameter-width,
/// monotonic dynamic-shared-memory, and `attn_prefill_kernel` table shared
/// across worker threads during one streaming boot-seed pass.
pub(crate) struct PreparedCatalog<M, F> {
    rows: Vec<CatalogRow>,
    modules: HashMap<String, M>,
    resolved_funcs: Vec<OnceLock<Option<F>>>,
    checked_funcs: Vec<OnceLock<std::result::Result<CheckedKernel<F>, CatalogRowError>>>,
    smem: Vec<AtomicU32>,
    smem_lock: Mutex<()>,
    lane_funcs: Mutex<HashMap<String, Option<CachedLaneKernel<F>>>>,
}

impl<M: Copy + Send + Sync, F: Copy + Send + Sync> PreparedCatalog<M, F> {
    #[cfg(test)]
    pub(crate) fn from_parts(
        rows: Vec<CatalogRow>,
        modules: HashMap<String, M>,
        resolved: &[Option<F>],
        checked: &[Option<CheckedKernel<F>>],
        smem: &[u32],
    ) -> Self {
        Self::from_parts_with_lane(rows, modules, resolved, checked, smem, HashMap::new())
    }

    pub(crate) fn from_parts_with_lane(
        rows: Vec<CatalogRow>,
        modules: HashMap<String, M>,
        resolved: &[Option<F>],
        checked: &[Option<CheckedKernel<F>>],
        smem: &[u32],
        lane_funcs: HashMap<String, Option<F>>,
    ) -> Self {
        let len = rows.len();
        let mut resolved_locks = Vec::with_capacity(len);
        let mut checked_locks = Vec::with_capacity(len);
        let mut smem_atomics = Vec::with_capacity(len);
        for idx in 0..len {
            let r_lock = OnceLock::new();
            if let Some(f) = resolved.get(idx).copied().flatten() {
                let _ = r_lock.set(Some(f));
            }
            resolved_locks.push(r_lock);

            let c_lock = OnceLock::new();
            if let Some(Some(kernel)) = checked.get(idx) {
                let _ = c_lock.set(Ok(kernel.clone()));
            }
            checked_locks.push(c_lock);

            let initial_smem = smem.get(idx).copied().unwrap_or(0);
            smem_atomics.push(AtomicU32::new(initial_smem));
        }
        let lane_map: HashMap<String, Option<CachedLaneKernel<F>>> = lane_funcs
            .into_iter()
            .map(|(module, func)| {
                (
                    module,
                    func.map(|f| CachedLaneKernel {
                        func: f,
                        widths: None,
                        smem: 0,
                    }),
                )
            })
            .collect();
        Self {
            rows,
            modules,
            resolved_funcs: resolved_locks,
            checked_funcs: checked_locks,
            smem: smem_atomics,
            smem_lock: Mutex::new(()),
            lane_funcs: Mutex::new(lane_map),
        }
    }

    fn resolve_lane_kernel<B>(
        &self,
        backend: &B,
        module_name: &str,
    ) -> Result<Option<(F, Arc<[usize]>)>>
    where
        B: GraphBuildBackend<Module = M, Function = F>,
    {
        let mut guard = self
            .lane_funcs
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(entry) = guard.get_mut(module_name) {
            let Some(cached) = entry.as_mut() else {
                return Ok(None);
            };
            if let Some(widths) = cached.widths.as_ref() {
                return Ok(Some((cached.func, Arc::clone(widths))));
            }
            let widths = backend.parameter_widths_uncached(&cached.func)?;
            cached.widths = Some(Arc::clone(&widths));
            return Ok(Some((cached.func, widths)));
        }
        let resolved = self
            .modules
            .get(module_name)
            .and_then(|m| backend.function(m, "attn_prefill_kernel").ok());
        match resolved {
            Some(func) => {
                let widths = backend.parameter_widths_uncached(&func)?;
                guard.insert(
                    module_name.to_string(),
                    Some(CachedLaneKernel {
                        func,
                        widths: Some(Arc::clone(&widths)),
                        smem: 0,
                    }),
                );
                Ok(Some((func, widths)))
            }
            None => {
                guard.insert(module_name.to_string(), None);
                Ok(None)
            }
        }
    }

    fn ensure_lane_dynamic_smem<B>(
        &self,
        backend: &B,
        module_name: &str,
        func: &F,
        need: u32,
    ) -> Result<()>
    where
        B: GraphBuildBackend<Module = M, Function = F>,
    {
        let _smem_guard = self
            .smem_lock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let mut guard = self
            .lane_funcs
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(Some(cached)) = guard.get_mut(module_name) {
            if cached.smem >= need {
                return Ok(());
            }
            backend.set_max_dynamic_smem(func, need)?;
            cached.smem = need;
            return Ok(());
        }
        backend.set_max_dynamic_smem(func, need)
    }

    #[inline]
    pub(crate) fn row(&self, cat_idx: usize) -> Option<&CatalogRow> {
        self.rows.get(cat_idx)
    }

    fn resolve_checked<B>(
        &self,
        backend: &B,
        cat_idx: usize,
        row: &CatalogRow,
    ) -> &std::result::Result<CheckedKernel<F>, CatalogRowError>
    where
        B: GraphBuildBackend<Module = M, Function = F>,
    {
        self.checked_funcs[cat_idx].get_or_init(|| {
            let func = if let Some(&Some(f)) = self.resolved_funcs[cat_idx].get() {
                f
            } else {
                let Some(module) = self.modules.get(&row.module) else {
                    return Err(CatalogRowError::MissingModule);
                };
                match backend.function(module, &row.function) {
                    Ok(f) => {
                        let _ = self.resolved_funcs[cat_idx].set(Some(f));
                        f
                    }
                    Err(e) => return Err(CatalogRowError::MissingFunc(e.to_string())),
                }
            };
            let widths = backend
                .parameter_widths_uncached(&func)
                .map_err(|e| CatalogRowError::Abi(format!("{e:#}")))?;
            check_kernel_abi(&row.kinds, &widths, &row.module, &row.function, |index| {
                Ok(backend.func_param_info(&func, index)?.is_some())
            })
            .map_err(|e| CatalogRowError::Abi(format!("{e:#}")))?;
            Ok(CheckedKernel { func, widths })
        })
    }

    fn ensure_dynamic_smem<B>(&self, backend: &B, cat_idx: usize, func: &F, need: u32) -> Result<()>
    where
        B: GraphBuildBackend<Module = M, Function = F>,
    {
        if self.smem[cat_idx].load(Ordering::Acquire) >= need {
            return Ok(());
        }
        let _guard = self
            .smem_lock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if self.smem[cat_idx].load(Ordering::Acquire) >= need {
            return Ok(());
        }
        backend.set_max_dynamic_smem(func, need)?;
        self.smem[cat_idx].store(need, Ordering::Release);
        Ok(())
    }

    /// Merge newly resolved functions, ABI-checked widths, and raised
    /// dynamic-smem ceilings back into `Session::kernel_meta`.
    pub(crate) fn merge_into(&self, cache: &mut KernelMetaCacheInner<F>) {
        let resolved = self
            .resolved_funcs
            .iter()
            .enumerate()
            .filter_map(|(idx, lock)| lock.get().copied().flatten().map(|f| (idx, f)));
        let checked = self
            .checked_funcs
            .iter()
            .enumerate()
            .filter_map(|(idx, lock)| {
                lock.get()
                    .and_then(|res| res.as_ref().ok())
                    .map(|kernel| (idx, kernel.clone()))
            });
        let smem = self
            .smem
            .iter()
            .enumerate()
            .map(|(idx, ceiling)| (idx, ceiling.load(Ordering::Acquire)));
        let lane_funcs: Vec<(String, Option<F>)> = self
            .lane_funcs
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .iter()
            .map(|(module, entry)| (module.clone(), entry.as_ref().map(|c| c.func)))
            .collect();
        cache.merge_parallel_updates(resolved, checked, smem, lane_funcs);
    }
}

/// Pre-resolved fast logits-gather kernels and peer buffer metadata, immutable
/// across worker threads.
pub(crate) struct PreparedGatherKernels<F> {
    pub(crate) dst: F,
    pub(crate) dst_widths: Arc<[usize]>,
    pub(crate) rendezvous: F,
    pub(crate) rendezvous_widths: Arc<[usize]>,
}

pub(crate) struct PreparedLogitsGather<F> {
    pub(crate) buffers: Buffers,
    pub(crate) kernels: Option<PreparedGatherKernels<F>>,
    /// True when `Session::logits_gather_tried` was still `false` before the
    /// pass began, so any `decode*`/`speculative*` name falls back to the main
    /// thread rather than skipping lazy PTX module load.
    pub(crate) kernels_unloaded: bool,
    pub(crate) devices: Vec<(String, u64)>,
}

/// Pre-resolved `ember_shadow_route_probe` kernel and immutable per-rank table
/// map, shared across worker threads so parallel CUDA graph construction stays
/// enabled whenever online adaptive shadow EPLB or `--ep-shadow=probe` is armed.
pub(crate) struct PreparedShadowProbe<F> {
    pub(crate) spec: crate::dual_mode::shadow_probe::ShadowProbeGraphSpec,
    pub(crate) kernel: F,
}

/// Immutable per-pass snapshot used by worker threads to build uninstantiated
/// `CUgraph` templates without borrowing `Session`.
pub(crate) struct ParallelGraphBuildContext<M, F> {
    pub(crate) catalog: PreparedCatalog<M, F>,
    pub(crate) device_info: HashMap<String, (u64, bool)>,
    pub(crate) graph_flags: HashMap<String, Option<u64>>,
    pub(crate) engram_ready_graphs: HashSet<String>,
    pub(crate) engram_ready_events: HashSet<String>,
    pub(crate) engram_ready_handles: HashMap<String, u64>,
    pub(crate) logits_gather: Option<PreparedLogitsGather<F>>,
    pub(crate) shadow_probe: Option<PreparedShadowProbe<F>>,
    pub(crate) launch_flags_receipt: &'static str,
    pub(crate) default_instantiate_flags: u64,
}

fn is_logits_gather_candidate(name: &str) -> bool {
    name.starts_with("decode")
        || name.starts_with("speculative")
        || name.starts_with("packed-speculative")
}

/// Whether a session is globally eligible to construct pure-package `CUgraph`
/// templates on scoped worker threads.
///
/// Diagnostic and rewrite modes (`overlay`, `kindle`, `EMBER_CAPTURE`,
/// `EMBER_PROFILER_SAFE`, `--deterministic full`, `EMBER_DUMP_NODE`,
/// `EMBER_LOGITS_VERIFY`, `EMBER_TRACE_REPEAT_LOGITS`) stay on the serial main
/// thread so their per-node tracing, capture, and rewrite behavior stays
/// bit-for-bit unchanged.
pub(crate) fn session_parallel_build_eligible(s: &Session) -> bool {
    if s.overlay.is_some()
        || s.kindle.is_some()
        || s.capture.is_some()
        || crate::deterministic::is_full(s.deterministic)
        || ember_cuda::profiler_safe_enabled()
        || crate::serve_log::dump_node_enabled()
    {
        return false;
    }
    if let Some(buffers) = s.logits_gather.as_ref() {
        if buffers.repeat.is_some()
            || logits_gather::verify_enabled()
            || logits_gather::repeat_logits::enabled()
        {
            return false;
        }
    }
    true
}

impl ParallelGraphBuildContext<ember_cuda::Module, ember_cuda::Function> {
    /// Snapshot the session state needed to construct pure-package `CUgraph`
    /// templates in parallel. Returns `None` if the session is ineligible or
    /// any prerequisite fails to prepare.
    pub(crate) fn try_new(s: &mut Session, candidate_names: &[&str]) -> Option<Self> {
        if !session_parallel_build_eligible(s) {
            return None;
        }
        let launch_flags = ember_cuda::launch_flags().ok()?;

        // Pre-create Engram readiness events only if at least one candidate
        // graph actually consumes them.
        if !s.engram_ready_events.is_empty()
            && candidate_names
                .iter()
                .any(|name| s.engram_ready_graphs.contains(*name))
        {
            let events: Vec<String> = s.engram_ready_events.iter().cloned().collect();
            for event in &events {
                if s.readiness_event(event).is_err() {
                    return None;
                }
            }
        }

        // Eagerly probe the fast logits-gather PTX module once on the owning
        // rank thread when the pass includes decode/speculative candidates, so
        // `s.logits_gather_tried` does not stay `false` and force every
        // decode/speculative graph back onto the serial main thread.
        if s.logits_gather.is_some()
            && !s.logits_gather_tried
            && candidate_names
                .iter()
                .any(|name| is_logits_gather_candidate(name))
        {
            let _ = logits_gather::kernels(s);
        }

        let logits_gather = if let Some(buffers) = s.logits_gather.as_ref() {
            let kernels = if s.logits_gather_tried {
                s.modules.get(logits_gather::MODULE).and_then(|module| {
                    let dst = s.cuda.function(module, logits_gather::DST_KERNEL).ok()?;
                    let dst_widths = s.cuda.parameter_widths(&dst).ok()?;
                    let rendezvous = s
                        .cuda
                        .function(module, logits_gather::RENDEZVOUS_KERNEL)
                        .ok()?;
                    let rendezvous_widths = s.cuda.parameter_widths(&rendezvous).ok()?;
                    Some(PreparedGatherKernels {
                        dst,
                        dst_widths,
                        rendezvous,
                        rendezvous_widths,
                    })
                })
            } else {
                None
            };
            Some(PreparedLogitsGather {
                buffers: Buffers {
                    target: buffers.target,
                    draft: buffers.draft,
                    repeat: None,
                },
                kernels,
                kernels_unloaded: !s.logits_gather_tried,
                devices: s
                    .dir
                    .devices
                    .iter()
                    .map(|d| (d.name.clone(), d.va))
                    .collect(),
            })
        } else {
            None
        };

        let catalog_len = s.dir.catalog.len();
        let (resolved, checked, smem) = s.kernel_meta.snapshot_for_parallel(catalog_len);
        let lane_funcs = s.kernel_meta.snapshot_lane_funcs();
        let device_info = s.kernel_meta.device_info(&s.dir.devices).clone();
        let graph_flags: HashMap<String, Option<u64>> = s
            .dir
            .graphs
            .iter()
            .map(|row| (row.name.clone(), row.flags))
            .collect();
        let catalog = PreparedCatalog::from_parts_with_lane(
            s.dir.catalog.clone(),
            s.modules.clone(),
            &resolved,
            &checked,
            &smem,
            lane_funcs,
        );

        let shadow_probe = if let Some(probe) = s.shadow_probe.as_ref() {
            let kernel =
                crate::dual_mode::shadow_probe::resolve_kernel(&s.cuda, &s.modules).ok()?;
            Some(PreparedShadowProbe {
                spec: probe.graph_spec(&s.plan),
                kernel,
            })
        } else {
            None
        };

        Some(Self {
            catalog,
            device_info,
            graph_flags,
            engram_ready_graphs: s.engram_ready_graphs.clone(),
            engram_ready_events: s.engram_ready_events.clone(),
            engram_ready_handles: s.engram_ready_handles.clone(),
            logits_gather,
            shadow_probe,
            launch_flags_receipt: launch_flags.receipt(),
            default_instantiate_flags: launch_flags.graph_instantiate_flags(),
        })
    }

    pub(crate) fn merge_into_session(&self, s: &mut Session) {
        self.catalog.merge_into(&mut s.kernel_meta);
    }
}

impl<M, F> ParallelGraphBuildContext<M, F> {
    /// Whether `name` can be built directly on a worker thread under this
    /// context (all pure-package graphs, plus `decode*`/`speculative*` once the
    /// fast logits-gather module has already been probed).
    pub(crate) fn can_build_name(&self, name: &str) -> bool {
        if let Some(lg) = self.logits_gather.as_ref() {
            if lg.kernels_unloaded && is_logits_gather_candidate(name) {
                return false;
            }
        }
        true
    }
}

/// Ordered log lines and route updates produced while building one `CUgraph`
/// template on a worker thread, replayed on the rank's main thread when that
/// graph is consumed so stdout/stderr ordering matches the serial builder.
#[derive(Debug, Default)]
pub(crate) struct PrebuiltGraphLogs {
    pub(crate) gather_route: Option<GatherRoute>,
    pub(crate) gather_warns: Vec<String>,
    pub(crate) gather_claims: Vec<String>,
    pub(crate) record_outs: Vec<String>,
    pub(crate) record_errs: Vec<String>,
    pub(crate) nodes_added: usize,
    pub(crate) nb: usize,
    pub(crate) nm: usize,
    pub(crate) unresolved: usize,
    pub(crate) attributes_applied: usize,
    pub(crate) logged_attr_ids: Vec<u64>,
    pub(crate) launch_flags_receipt: &'static str,
    pub(crate) edges_added: usize,
    pub(crate) ne: usize,
    pub(crate) dangling: usize,
    pub(crate) shadow_probes_added: usize,
}

impl PrebuiltGraphLogs {
    fn replay_gather(&self, s: &mut Session, name: &str) {
        for warn in &self.gather_warns {
            serve_err!("{warn}");
        }
        if let Some(route) = self.gather_route {
            logits_gather::record(s, name, route);
        }
        for claim in &self.gather_claims {
            serve_out!("{claim}");
        }
    }

    fn replay_records_and_attrs(&self, records_elapsed: Duration) {
        for err in &self.record_errs {
            serve_err!("{err}");
        }
        for out in &self.record_outs {
            serve_out!("{out}");
        }
        serve_out!(
            "[    OK    ] Add records.  {} kernel nodes, {} binds, {} meta, {} unresolved  {:.1}s",
            self.nodes_added,
            self.nb,
            self.nm,
            self.unresolved,
            records_elapsed.as_secs_f32()
        );
        serve_out!(
            "[    OK    ] Attributes.  {} cuGraphKernelNodeSetAttribute call(s), ids {:?}; launch flags {}",
            self.attributes_applied,
            self.logged_attr_ids,
            self.launch_flags_receipt
        );
    }

    fn replay_edges(&self, edges_elapsed: Duration) {
        serve_out!(
            "[    OK    ] Add edges.  {}/{} ({} dangling)  {:.1}s",
            self.edges_added,
            self.ne,
            self.dangling,
            edges_elapsed.as_secs_f32()
        );
    }
}

/// Safety cushion kept above the caller's VRAM `margin` before allowing a
/// background worker to pre-instantiate a `CUgraphExec` ahead of the main
/// thread's `SeedLedger` probe. When free headroom drops below this band,
/// workers fall back seamlessly to uninstantiated `CUgraph` templates (0 VRAM).
pub(crate) const PREINST_SAFETY_HEADROOM_BYTES: u64 = 512 * 1024 * 1024;

/// Lock-free VRAM headroom budget governing off-thread
/// `cuGraphInstantiateWithFlags` (with a 512 MiB safety cushion) and worker
/// `CUgraph` template construction (against raw `free - margin` headroom)
/// during one streaming catalogue-seed pass.
pub(crate) struct PreinstBudget {
    remaining: AtomicU64,
    headroom: AtomicU64,
}

impl PreinstBudget {
    pub(crate) fn new(free_vram: u64, margin: u64) -> Self {
        Self {
            remaining: AtomicU64::new(Self::available(free_vram, margin)),
            headroom: AtomicU64::new(free_vram.saturating_sub(margin)),
        }
    }

    fn available(free_vram: u64, margin: u64) -> u64 {
        free_vram
            .saturating_sub(margin)
            .saturating_sub(PREINST_SAFETY_HEADROOM_BYTES)
    }

    /// Whether raw probed headroom (`free - margin`, without the 512 MiB
    /// pre-instantiation cushion) can fit a graph estimated at `estimate`
    /// bytes. When `false`, workers skip `cuGraphCreate`/`cuGraphAdd*` template
    /// construction and hand back the decoded graph so the main thread refuses
    /// (or builds, if headroom increased) with identical semantics and zero
    /// wasted driver template churn.
    #[inline]
    pub(crate) fn can_fit_template(&self, estimate: u64) -> bool {
        self.headroom.load(Ordering::Acquire) >= estimate
    }

    /// Reserve `estimate` bytes of VRAM headroom for one off-thread
    /// `cuGraphInstantiateWithFlags`. Returns `false` when headroom is below
    /// the safety cushion so the worker returns an uninstantiated template.
    pub(crate) fn try_reserve(&self, estimate: u64) -> bool {
        let need = estimate.max(1);
        self.remaining
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                cur.checked_sub(need)
            })
            .is_ok()
    }

    /// Refresh remaining headroom from a freshly probed `cuMemGetInfo` sample.
    pub(crate) fn rebase(&self, free_vram: u64, margin: u64) {
        self.headroom
            .store(free_vram.saturating_sub(margin), Ordering::Release);
        self.remaining
            .store(Self::available(free_vram, margin), Ordering::Release);
    }
}

/// Artifact produced by a background graph-build worker: either an
/// uninstantiated `CUgraph` template or an already-instantiated `CUgraphExec`
/// whose `CUgraph` template has already been destroyed on the worker thread.
pub(crate) enum PrebuiltArtifact {
    Template(BuiltCudaGraph),
    Instantiated {
        exec: u64,
        name: String,
        peer_bind: bool,
        all_binds_built: bool,
        instantiate_start: Instant,
        instantiate_elapsed: Duration,
    },
}

/// Completed worker-built graph artifact plus its timing/log metadata.
pub(crate) struct PrebuiltGraphTemplate {
    pub(crate) artifact: PrebuiltArtifact,
    pub(crate) counts: (usize, usize, usize, usize),
    pub(crate) records_start: Instant,
    pub(crate) records_elapsed: Duration,
    pub(crate) edges_start: Instant,
    pub(crate) edges_elapsed: Duration,
    pub(crate) logs: PrebuiltGraphLogs,
}

/// Failure during off-thread `CUgraph` template construction, carrying buffered
/// gather/record logs so the main thread reports the exact same warnings and
/// treats it as a build error (after VRAM budget checks) rather than a load
/// error.
pub(crate) struct PrebuiltBuildError {
    pub(crate) name: String,
    pub(crate) logs: PrebuiltGraphLogs,
    pub(crate) records_elapsed: Option<Duration>,
    pub(crate) edges_elapsed: Option<Duration>,
    pub(crate) error: anyhow::Error,
}

/// RAII owner for a worker-built `CUgraph` template or `CUgraphExec`. If the
/// main thread cancels early (SIGINT, margin rollback, probe failure), `Drop`
/// binds the owning context and destroys the handle so zero driver graph or
/// VRAM handles leak.
pub(crate) struct OwnedPrebuiltGraph<'a> {
    graph_ctx: ember_cuda::BootGraphContext<'a>,
    template: Option<PrebuiltGraphTemplate>,
}

impl<'a> OwnedPrebuiltGraph<'a> {
    pub(crate) fn new(
        graph_ctx: ember_cuda::BootGraphContext<'a>,
        template: PrebuiltGraphTemplate,
    ) -> Self {
        Self {
            graph_ctx,
            template: Some(template),
        }
    }

    pub(crate) fn take_template(&mut self) -> Option<PrebuiltGraphTemplate> {
        self.template.take()
    }
}

impl Drop for OwnedPrebuiltGraph<'_> {
    fn drop(&mut self) {
        if let Some(template) = self.template.take() {
            match template.artifact {
                PrebuiltArtifact::Template(built) => {
                    if !built.keep_graph {
                        let graph = built.graph;
                        let _ = self
                            .graph_ctx
                            .with_bound(|builder| builder.graph_destroy(graph));
                    }
                }
                PrebuiltArtifact::Instantiated { exec, .. } => {
                    let _ = self
                        .graph_ctx
                        .with_bound(|builder| builder.graph_exec_destroy(exec));
                }
            }
        }
    }
}

/// Scoped off-thread `cuGraphDestroy` queue so tearing down finished 1k–10k
/// node `CUgraph` templates overlaps with the main thread's next
/// `cuGraphInstantiateWithFlags` and `cuGraphUpload`.
pub(crate) struct AsyncGraphDestroyer {
    tx: std::sync::mpsc::SyncSender<u64>,
}

impl AsyncGraphDestroyer {
    /// Hand `graph` off to the background destroyer thread. Returns `false` if
    /// the queue is closed and the caller should destroy synchronously.
    pub(crate) fn destroy(&self, graph: u64) -> bool {
        self.tx.send(graph).is_ok()
    }
}

/// Run `f` with a scoped off-thread `CUgraph` destroyer bound to `graph_ctx`,
/// draining and joining every queued `cuGraphDestroy` before returning.
pub(crate) fn with_async_graph_destroyer<R>(
    graph_ctx: Option<ember_cuda::BootGraphContext<'_>>,
    f: impl FnOnce(Option<&AsyncGraphDestroyer>) -> R,
) -> R {
    let Some(ctx) = graph_ctx else {
        return f(None);
    };
    let (tx, rx) = std::sync::mpsc::sync_channel::<u64>(64);
    std::thread::scope(|scope| {
        let worker = std::thread::Builder::new().spawn_scoped(scope, move || {
            let _ = ctx.with_bound(|builder| {
                while let Ok(graph) = rx.recv() {
                    let _ = builder.graph_destroy(graph);
                }
            });
        });
        let destroyer = worker.is_ok().then_some(AsyncGraphDestroyer { tx });
        let out = f(destroyer.as_ref());
        drop(destroyer);
        if let Ok(handle) = worker {
            let _ = handle.join();
        }
        out
    })
}

/// One prebuilt item delivered from a Payload-2 streaming worker to the rank's
/// main thread.
pub(crate) struct ReadyPrebuiltGraph<'a> {
    pub(crate) counts: (usize, usize, usize, usize),
    pub(crate) audit: Option<OwnArgumentAudit>,
    pub(crate) result: std::result::Result<OwnedPrebuiltGraph<'a>, Box<PrebuiltBuildError>>,
}

enum WidthsRef<'a> {
    Borrowed(&'a [usize]),
    Owned(Arc<[usize]>),
}

impl AsRef<[usize]> for WidthsRef<'_> {
    #[inline(always)]
    fn as_ref(&self) -> &[usize] {
        match self {
            Self::Borrowed(s) => s,
            Self::Owned(a) => a.as_ref(),
        }
    }
}

/// Zero-allocation compact-arena counterpart to [`lane_prefill_shape`].
#[inline]
fn lane_prefill_shape_compact(g: &CompactGraph, node: &CompactNode) -> Option<(u32, u32, u32)> {
    if node.arg_count != 21 {
        return None;
    }
    let word = |i: usize| -> Option<u32> {
        g.node_arg(node, i)
            .and_then(|a| a.try_into().ok())
            .map(u32::from_le_bytes)
    };
    let rows = word(12)?;
    let heads = word(13)?;
    let head_dim = word(15)?;
    let window = word(19)?;
    (rows > 1 && heads > 0 && window == 0 && head_dim == 512).then_some((rows, heads, head_dim))
}

#[inline]
fn logits_gather_may_select(name: &str) -> bool {
    crate::decode_batch::graph_width(name).is_some() || ember_core::mtp::is_speculative_name(name)
}

fn resolve_gather_selection<'a, F>(
    selection: std::result::Result<Option<logits_gather::Selection>, logits_gather::Refusal>,
    lg: &'a PreparedLogitsGather<F>,
    name: &str,
    logs: &mut PrebuiltGraphLogs,
) -> Option<(Vec<GatherPlan>, &'a PreparedGatherKernels<F>)> {
    match selection {
        Ok(Some(selection)) => {
            for (site, refusal) in &selection.refusals {
                logs.gather_warns.push(format!(
                    "[  warn  ] Logits gather. {name}: {} keeps the package's AllGatherHeads: {}",
                    site.label(),
                    refusal.reason()
                ));
            }
            if selection.is_empty() {
                logs.gather_route = Some(GatherRoute::Package);
                if logits_gather::covers(name, Some(&lg.buffers)) && selection.refusals.is_empty() {
                    logs.gather_warns.push(format!(
                        "[  warn  ] Logits gather. {name} keeps the package's AllGatherHeads: \
                             no hot 38-argument gather with the graph's row count"
                    ));
                }
                None
            } else if let Some(kernels) = lg.kernels.as_ref() {
                logs.gather_route = Some(GatherRoute::Fast);
                for plan in &selection.plans {
                    logs.gather_claims
                        .push(logits_gather::claim_line(name, plan));
                }
                Some((selection.plans, kernels))
            } else {
                logs.gather_route = Some(GatherRoute::Package);
                None
            }
        }
        Ok(None) => {
            logs.gather_route = Some(GatherRoute::Package);
            if logits_gather::covers(name, Some(&lg.buffers)) {
                logs.gather_warns.push(format!(
                    "[  warn  ] Logits gather. {name} keeps the package's AllGatherHeads: \
                         no hot 38-argument gather with the graph's row count"
                ));
            }
            None
        }
        Err(refusal) => {
            logs.gather_route = Some(GatherRoute::Package);
            logs.gather_warns.push(format!(
                "[  warn  ] Logits gather. {name} keeps the package's AllGatherHeads: {}",
                refusal.reason()
            ));
            None
        }
    }
}

fn emit_fast_gather_chain<B: GraphBuildBackend>(
    backend: &B,
    graph: u64,
    record_idx: usize,
    plan: &GatherPlan,
    kernels: &PreparedGatherKernels<B::Function>,
    arg_scratch: &mut ember_cuda::AlignedArgs,
) -> Result<(Option<u64>, u64)> {
    let mut previous: Option<u64> = None;
    let mut first: Option<u64> = None;
    for destination in 0..logits_gather::WORLD {
        let args = plan.dst_args(destination);
        let aligned = arg_scratch.pack(&args)?;
        let id = backend
            .graph_add_kernel_ref(
                graph,
                previous.as_slice(),
                &kernels.dst,
                [
                    logits_gather::DST_GRID[0] as u32,
                    logits_gather::DST_GRID[1] as u32,
                    logits_gather::DST_GRID[2] as u32,
                ],
                [
                    logits_gather::DST_BLOCK[0] as u32,
                    logits_gather::DST_BLOCK[1] as u32,
                    logits_gather::DST_BLOCK[2] as u32,
                ],
                0,
                aligned,
                &kernels.dst_widths,
            )
            .map_err(|e| {
                anyhow::anyhow!("record {record_idx} fast logits gather dst {destination}: {e}")
            })?;
        if first.is_none() {
            first = Some(id);
        }
        previous = Some(id);
    }
    let args = plan.rendezvous_args();
    let aligned = arg_scratch.pack(&args)?;
    let tail = backend
        .graph_add_kernel_ref(
            graph,
            previous.as_slice(),
            &kernels.rendezvous,
            logits_gather::RENDEZVOUS_GRID.map(|n| n as u32),
            logits_gather::RENDEZVOUS_BLOCK.map(|n| n as u32),
            0,
            aligned,
            &kernels.rendezvous_widths,
        )
        .map_err(|e| anyhow::anyhow!("record {record_idx} fast logits gather rendezvous: {e}"))?;
    Ok((first, tail))
}

/// Construct an uninstantiated `CUgraph` template for one pure-package graph
/// using `backend`, matching `build_graph_with_attn_inner` bit-for-bit across
/// every record type, attribute, bind relocation, event wait, and edge batch.
#[cfg(test)]
pub(crate) fn build_graph_template_with_backend<B>(
    ctx: &ParallelGraphBuildContext<B::Module, B::Function>,
    backend: &B,
    g: &Graph,
    name: &str,
) -> std::result::Result<PrebuiltGraphTemplate, Box<PrebuiltBuildError>>
where
    B: GraphBuildBackend,
{
    build_graph_artifact_with_backend(ctx, backend, g, name, false, false)
}

/// Construct a `CUgraph` template (with optional `lane_attn` prefill
/// substitution) and optionally instantiate it + destroy the template on the
/// calling worker thread via `backend`.
///
/// Kept as the bit-exact reference oracle for [`build_compact_graph_artifact_with_backend`]
/// parity tests and paired A/B benchmarks; production builds always use the
/// flat-arena compact path directly.
#[cfg(test)]
pub(crate) fn build_graph_artifact_with_backend<B>(
    ctx: &ParallelGraphBuildContext<B::Module, B::Function>,
    backend: &B,
    g: &Graph,
    name: &str,
    lane_attn: bool,
    instantiate: bool,
) -> std::result::Result<PrebuiltGraphTemplate, Box<PrebuiltBuildError>>
where
    B: GraphBuildBackend,
{
    let mut logs = PrebuiltGraphLogs {
        launch_flags_receipt: ctx.launch_flags_receipt,
        ..Default::default()
    };
    let fail =
        |logs: PrebuiltGraphLogs, records_elapsed: Option<Duration>, error: anyhow::Error| {
            Box::new(PrebuiltBuildError {
                name: name.to_string(),
                logs,
                records_elapsed,
                edges_elapsed: None,
                error,
            })
        };

    let (nn, ne, nb, nm) = g.counts();
    logs.nb = nb;
    logs.nm = nm;
    logs.ne = ne;

    // Engram readiness completeness check (`session/graph.rs:955-966`).
    let engram_ready_graph = ctx.engram_ready_graphs.contains(name);
    if engram_ready_graph && !ctx.engram_ready_events.is_empty() {
        let seen: HashSet<&str> = g.event_waits().map(|wait| wait.event.as_str()).collect();
        for event in &ctx.engram_ready_events {
            if !seen.contains(event.as_str()) {
                return Err(fail(
                    logs,
                    None,
                    anyhow::anyhow!(
                        "graph {name} consumes Engram but has no captured readiness wait for \
                         {event}; --engram full cannot order its rows"
                    ),
                ));
            }
        }
    }

    // Fast logits all-gather planning (`session/graph.rs:1093-1189`).
    let gather_plan: Option<(Vec<GatherPlan>, &PreparedGatherKernels<B::Function>)> =
        if let Some(lg) = ctx
            .logits_gather
            .as_ref()
            .filter(|_| logits_gather_may_select(name))
        {
            let devices: Vec<DeviceRange<'_>> = lg
                .devices
                .iter()
                .map(|(dev_name, va)| DeviceRange {
                    name: dev_name.as_str(),
                    va: *va,
                })
                .collect();
            let selection =
                logits_gather::plan_for(Some(&lg.buffers), g, &ctx.catalog.rows, &devices, name);
            resolve_gather_selection(selection, lg, name, &mut logs)
        } else {
            logs.gather_route = Some(GatherRoute::Package);
            None
        };

    let shadow_probe_plan = if let Some(sp) = ctx.shadow_probe.as_ref() {
        match crate::dual_mode::shadow_probe::plan_graph_probes_from_spec(
            g,
            &ctx.catalog.rows,
            &sp.spec,
        ) {
            Ok(plan) => Some(plan),
            Err(err) => return Err(fail(logs, None, err)),
        }
    } else {
        None
    };

    let records_start = Instant::now();
    let graph = match backend.graph_create() {
        Ok(graph) => graph,
        Err(error) => return Err(fail(logs, None, error)),
    };

    struct LocalGraphGuard<'b, B: GraphBuildBackend> {
        backend: &'b B,
        graph: u64,
        disarmed: bool,
    }
    impl<B: GraphBuildBackend> Drop for LocalGraphGuard<'_, B> {
        fn drop(&mut self) {
            if !self.disarmed {
                let _ = self.backend.graph_destroy(self.graph);
            }
        }
    }
    let mut graph_guard = LocalGraphGuard {
        backend,
        graph,
        disarmed: false,
    };

    let mut gather_plan_by_idx: HashMap<usize, usize> = HashMap::new();
    let mut gather_consumer_idx: HashSet<usize> = HashSet::new();
    if let Some((plans, _)) = gather_plan.as_ref() {
        for (pos, plan) in plans.iter().enumerate() {
            gather_plan_by_idx.entry(plan.index).or_insert(pos);
            for (idx, _) in &plan.consumers {
                gather_consumer_idx.insert(*idx);
            }
        }
    }

    let mut record_node: Vec<Option<u64>> = Vec::with_capacity(nn + nb + nm);
    let mut record_first: Vec<Option<u64>> = Vec::with_capacity(nn + nb + nm);
    let mut pending_probe_joins: Vec<(u64, usize)> = Vec::new();
    let mut shadow_probes_added = 0usize;
    let mut arg_scratch = ember_cuda::AlignedArgs::default();
    let mut unresolved = 0usize;
    let mut nodes_added = 0usize;
    let mut built_binds = 0usize;
    let mut peer_bind = false;
    let mut attributes_applied = 0usize;
    let mut attr_id_mask = 0u64;
    let mut attr_id_overflow: Option<BTreeSet<u64>> = None;

    for r in &g.records {
        match r {
            Record::Edge(_) => continue,
            Record::Node(node) => {
                let i = record_node.len();
                let cat_idx = node.catalog as usize;
                let Some(row) = ctx.catalog.row(cat_idx) else {
                    return Err(fail(
                        logs,
                        None,
                        anyhow::anyhow!("record {i}: catalog {} out of range", node.catalog),
                    ));
                };

                if let Some((plans, kernels)) = gather_plan.as_ref() {
                    if let Some(&plan_pos) = gather_plan_by_idx.get(&i) {
                        let (first, tail) = match emit_fast_gather_chain(
                            backend,
                            graph,
                            i,
                            &plans[plan_pos],
                            kernels,
                            &mut arg_scratch,
                        ) {
                            Ok(pair) => pair,
                            Err(e) => return Err(fail(logs, None, e)),
                        };
                        record_first.push(first);
                        record_node.push(Some(tail));
                        nodes_added += 1;
                        continue;
                    }
                }

                let lane_shape = if lane_attn && row.function == "attn_paged_kernel" {
                    lane_prefill_shape(&node.args)
                } else {
                    None
                };
                let lane_resolved = match lane_shape {
                    Some(_) => match ctx.catalog.resolve_lane_kernel(backend, &row.module) {
                        Ok(found) => found,
                        Err(e) => return Err(fail(logs, None, e)),
                    },
                    None => None,
                };

                let mut grid = node.grid;
                let mut block = node.block;
                let mut shared = node.shared;
                let mut lane_args: Option<Vec<Vec<u8>>> = None;

                let (func, widths, package_func) = match (lane_shape, lane_resolved) {
                    (Some((rows, heads, head_dim)), Some((lane_func, lane_widths))) => {
                        grid = [heads as u64, u64::from(rows.div_ceil(8)), 1];
                        block = [256, 1, 1];
                        shared = lane_prefill_smem(head_dim);
                        let mut args = node.args.clone();
                        args[10] = vec![0u8; 8];
                        lane_args = Some(args);
                        (lane_func, WidthsRef::Owned(lane_widths), false)
                    }
                    _ => match ctx.catalog.resolve_checked(backend, cat_idx, row) {
                        Ok(kernel) => (
                            kernel.func,
                            WidthsRef::Borrowed(kernel.widths.as_ref()),
                            true,
                        ),
                        Err(CatalogRowError::MissingModule) => {
                            unresolved += 1;
                            record_node.push(None);
                            record_first.push(None);
                            continue;
                        }
                        Err(CatalogRowError::MissingFunc(e)) => {
                            unresolved += 1;
                            if unresolved <= 3 {
                                logs.record_errs.push(format!(
                                    "  record {i}: {} {}: {e}",
                                    row.module, row.function
                                ));
                            }
                            record_node.push(None);
                            record_first.push(None);
                            continue;
                        }
                        Err(CatalogRowError::Abi(e)) => {
                            return Err(fail(logs, None, anyhow::anyhow!("{e}")));
                        }
                    },
                };

                let gather_consumer_args: Option<Vec<Vec<u8>>> =
                    if !gather_consumer_idx.is_empty() && gather_consumer_idx.contains(&i) {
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

                if shared > 48 * 1024 {
                    let smem_res = if package_func {
                        ctx.catalog
                            .ensure_dynamic_smem(backend, cat_idx, &func, shared as u32)
                    } else {
                        ctx.catalog.ensure_lane_dynamic_smem(
                            backend,
                            &row.module,
                            &func,
                            shared as u32,
                        )
                    };
                    if let Err(e) = smem_res {
                        return Err(fail(logs, None, e));
                    }
                }

                let args_ref: &[Vec<u8>] = gather_consumer_args
                    .as_deref()
                    .or(lane_args.as_deref())
                    .unwrap_or(node.args.as_slice());
                let aligned = match arg_scratch.pack(args_ref) {
                    Ok(a) => a,
                    Err(e) => return Err(fail(logs, None, e.into())),
                };
                let id = match backend.graph_add_kernel_ref(
                    graph,
                    &[],
                    &func,
                    [grid[0] as u32, grid[1] as u32, grid[2] as u32],
                    [block[0] as u32, block[1] as u32, block[2] as u32],
                    shared as u32,
                    aligned,
                    widths.as_ref(),
                ) {
                    Ok(id) => id,
                    Err(e) => {
                        return Err(fail(
                            logs,
                            None,
                            anyhow::anyhow!(
                                "record {i} cat[{}] {} {}: grid {:?} block {:?} smem {} args {:?}: {e}",
                                node.catalog,
                                row.module,
                                row.function,
                                node.grid,
                                node.block,
                                node.shared,
                                node.args.iter().map(|a| a.len()).collect::<Vec<_>>()
                            ),
                        ));
                    }
                };
                if let Err(e) = apply_launch_attributes(&node.slots, |index, blob| {
                    backend.graph_set_kernel_attribute(id, index, blob)?;
                    attributes_applied += 1;
                    if index < 64 {
                        attr_id_mask |= 1u64 << index;
                    } else {
                        attr_id_overflow
                            .get_or_insert_with(BTreeSet::new)
                            .insert(index);
                    }
                    Ok(())
                }) {
                    return Err(fail(logs, None, e));
                }
                let mut tail = id;
                if let (Some(sp), Some(probe_plan)) =
                    (ctx.shadow_probe.as_ref(), shadow_probe_plan.as_ref())
                {
                    if let Some(site) = probe_plan.site_for_record(i) {
                        let probe_args = sp.spec.kernel_args_for_site(site);
                        let probe_aligned = match arg_scratch.pack(&probe_args) {
                            Ok(a) => a,
                            Err(e) => return Err(fail(logs, None, e.into())),
                        };
                        let probe_id = match backend.graph_add_kernel_ref(
                            graph,
                            &[tail],
                            &sp.kernel,
                            crate::dual_mode::shadow_probe::GRID_DIM,
                            crate::dual_mode::shadow_probe::BLOCK_DIM,
                            0,
                            probe_aligned,
                            &crate::dual_mode::shadow_probe::PARAM_WIDTHS,
                        ) {
                            Ok(pid) => pid,
                            Err(error) => {
                                return Err(fail(
                                    logs,
                                    None,
                                    anyhow::anyhow!(
                                        "record {i} shadow probe after {}: {error}",
                                        row.function
                                    ),
                                ));
                            }
                        };
                        if let Some(join_idx) = site.join_record_idx {
                            pending_probe_joins.push((probe_id, join_idx));
                        } else {
                            tail = probe_id;
                        }
                        shadow_probes_added += 1;
                    }
                }
                record_node.push(Some(tail));
                record_first.push(Some(id));
                nodes_added += 1;
            }
            Record::Bind(b) => {
                let i = record_node.len();
                let relocation = gather_plan
                    .as_ref()
                    .map(|(plans, _)| logits_gather::relocated(plans, i));
                let endpoint = |allocation: &str,
                                offset: u64,
                                relocated: Option<u64>|
                 -> Result<(u64, bool)> {
                    let &(va, is_peer) = ctx.device_info.get(allocation).ok_or_else(|| {
                        anyhow::anyhow!("record {i}: bind names unknown device {allocation}")
                    })?;
                    Ok((relocated.unwrap_or(va + offset), is_peer))
                };
                let (src, src_peer) =
                    match endpoint(&b.src, b.src_offset, relocation.and_then(|x| x.src)) {
                        Ok(v) => v,
                        Err(e) => return Err(fail(logs, None, e)),
                    };
                let (dst, dst_peer) =
                    match endpoint(&b.dst, b.dst_offset, relocation.and_then(|x| x.dst)) {
                        Ok(v) => v,
                        Err(e) => return Err(fail(logs, None, e)),
                    };
                peer_bind |= src_peer || dst_peer;
                built_binds += 1;
                let id = match backend.graph_add_memcpy(graph, &[], dst, src, b.size) {
                    Ok(id) => id,
                    Err(e) => return Err(fail(logs, None, e)),
                };
                record_node.push(Some(id));
                record_first.push(Some(id));
            }
            Record::Memset(m) => {
                let i = record_node.len();
                let Some(&(dst, _)) = ctx.device_info.get(m.dst.as_str()) else {
                    return Err(fail(
                        logs,
                        None,
                        anyhow::anyhow!("record {i}: memset names unknown device {}", m.dst),
                    ));
                };
                let params = memset_params(m);
                logs.record_outs.push(format!(
                    "[    OK    ] Add memset record {i}: {} + {} = {:#x} <- {:#x} x {} B, pitch {}, height {}, {} B",
                    m.dst,
                    m.dst_offset,
                    dst + m.dst_offset,
                    params.value,
                    params.element_size,
                    params.pitch,
                    params.height,
                    m.bytes()
                ));
                let id = match backend.graph_add_memset(graph, &[], dst + m.dst_offset, params) {
                    Ok(id) => id,
                    Err(e) => return Err(fail(logs, None, e)),
                };
                record_node.push(Some(id));
                record_first.push(Some(id));
            }
            Record::EventWait(wait) => {
                let honored = engram_ready_graph && ctx.engram_ready_events.contains(&wait.event);
                let id = if honored {
                    let Some(&event) = ctx.engram_ready_handles.get(&wait.event) else {
                        return Err(fail(
                            logs,
                            None,
                            anyhow::anyhow!(
                                "Engram readiness event {} was not pre-created",
                                wait.event
                            ),
                        ));
                    };
                    match backend.graph_add_event_wait(graph, &[], event) {
                        Ok(id) => id,
                        Err(e) => return Err(fail(logs, None, e)),
                    }
                } else {
                    if engram_ready_graph {
                        logs.record_errs.push(format!(
                            "[  warn  ] Engram. graph {name} has a readiness wait for {} but it \
                             is not a catalog event; keeping an empty node",
                            wait.event
                        ));
                    }
                    match backend.graph_add_empty(graph, &[]) {
                        Ok(id) => id,
                        Err(e) => return Err(fail(logs, None, e)),
                    }
                };
                record_node.push(Some(id));
                record_first.push(Some(id));
            }
            Record::Meta(m) => {
                let id = match backend.graph_add_empty(graph, &[]) {
                    Ok(id) => id,
                    Err(e) => return Err(fail(logs, None, e)),
                };
                let index = record_node.len();
                record_node.push(Some(id));
                record_first.push(Some(id));
                if index >= 2 && m.as_slice() == Graph::SHADOW {
                    if let (Some(from), Some(to)) = (record_node[0], record_node[1]) {
                        if let Err(e) = backend.graph_add_dependency(graph, from, to) {
                            return Err(fail(logs, None, e));
                        }
                    }
                }
            }
        }
    }

    let records_elapsed = records_start.elapsed();
    let mut logged_attr_ids = Vec::with_capacity(
        attr_id_mask.count_ones() as usize + attr_id_overflow.as_ref().map_or(0, BTreeSet::len),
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
    logs.nodes_added = nodes_added;
    logs.unresolved = unresolved;
    logs.attributes_applied = attributes_applied;
    logs.logged_attr_ids = logged_attr_ids;

    if unresolved > 0 {
        return Err(fail(
            logs,
            Some(records_elapsed),
            anyhow::anyhow!("{unresolved} records could not resolve a function"),
        ));
    }

    if let Some(plan) = shadow_probe_plan.as_ref() {
        if shadow_probes_added != plan.len() {
            return Err(fail(
                logs,
                Some(records_elapsed),
                anyhow::anyhow!(
                    "Shadow probe. graph {name}: {shadow_probes_added} probe node(s) inserted for {} planned site(s)",
                    plan.len()
                ),
            ));
        }
    }
    logs.shadow_probes_added = shadow_probes_added;

    let edges_start = Instant::now();
    let ordering = match g.ordering(&[]) {
        Ok(ordering) => ordering,
        Err(e) => return Err(fail(logs, Some(records_elapsed), e.into())),
    };
    let mut from_nodes: Vec<u64> =
        Vec::with_capacity(ne + ordering.len() + pending_probe_joins.len());
    let mut to_nodes: Vec<u64> =
        Vec::with_capacity(ne + ordering.len() + pending_probe_joins.len());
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
            return Err(fail(
                logs,
                Some(records_elapsed),
                anyhow::anyhow!(
                    "Shadow probe. graph {name}: parallel join target record {join_idx} missing"
                ),
            ));
        };
        from_nodes.push(probe_node);
        to_nodes.push(join_target);
    }
    let edges_added = from_nodes.len();
    if !from_nodes.is_empty() {
        if let Err(e) = backend.graph_add_dependencies(graph, &from_nodes, &to_nodes) {
            return Err(fail(logs, Some(records_elapsed), e));
        }
    }
    let edges_elapsed = edges_start.elapsed();
    logs.edges_added = edges_added;
    logs.dangling = dangling;

    let flags = ctx.graph_flags.get(name).copied().flatten();
    let artifact = if instantiate {
        let instantiate_start = Instant::now();
        let inst_flags = flags.unwrap_or(ctx.default_instantiate_flags);
        let exec = match backend.graph_instantiate_with_flags(graph, inst_flags) {
            Ok(exec) => exec,
            Err(error) => {
                return Err(Box::new(PrebuiltBuildError {
                    name: name.to_string(),
                    logs,
                    records_elapsed: Some(records_elapsed),
                    edges_elapsed: Some(edges_elapsed),
                    error,
                }));
            }
        };
        let instantiate_elapsed = instantiate_start.elapsed();
        graph_guard.disarmed = true;
        let _ = backend.graph_destroy(graph);
        PrebuiltArtifact::Instantiated {
            exec,
            name: name.to_string(),
            peer_bind,
            all_binds_built: built_binds == nb,
            instantiate_start,
            instantiate_elapsed,
        }
    } else {
        graph_guard.disarmed = true;
        PrebuiltArtifact::Template(BuiltCudaGraph {
            graph,
            name: name.to_string(),
            peer_bind,
            all_binds_built: built_binds == nb,
            flags,
            keep_graph: false,
        })
    };
    Ok(PrebuiltGraphTemplate {
        artifact,
        counts: (nn, ne, nb, nm),
        records_start,
        records_elapsed,
        edges_start,
        edges_elapsed,
        logs,
    })
}

/// Zero-per-argument-allocation counterpart to [`build_graph_artifact_with_backend`]
/// operating directly on a flat-arena [`CompactGraph`].
///
/// Produces bit-identical `CUgraph` driver calls, attributes, edges, logs, and
/// error behavior while packing kernel arguments directly from `g`'s contiguous
/// byte slab (`AlignedArgs::pack_slices`), borrowing catalog widths without
/// per-node `Arc::clone`, and iterating `g.edges()` contiguously.
pub(crate) fn build_compact_graph_artifact_with_backend<B>(
    ctx: &ParallelGraphBuildContext<B::Module, B::Function>,
    backend: &B,
    g: &CompactGraph,
    name: &str,
    lane_attn: bool,
    instantiate: bool,
) -> std::result::Result<PrebuiltGraphTemplate, Box<PrebuiltBuildError>>
where
    B: GraphBuildBackend,
{
    let mut logs = PrebuiltGraphLogs {
        launch_flags_receipt: ctx.launch_flags_receipt,
        ..Default::default()
    };
    let fail =
        |logs: PrebuiltGraphLogs, records_elapsed: Option<Duration>, error: anyhow::Error| {
            Box::new(PrebuiltBuildError {
                name: name.to_string(),
                logs,
                records_elapsed,
                edges_elapsed: None,
                error,
            })
        };

    let (nn, ne, nb, nm) = g.counts();
    logs.nb = nb;
    logs.nm = nm;
    logs.ne = ne;

    // Engram readiness completeness check (`session/graph.rs:955-966`).
    let engram_ready_graph = ctx.engram_ready_graphs.contains(name);
    if engram_ready_graph && !ctx.engram_ready_events.is_empty() {
        let seen: HashSet<&str> = g
            .event_waits()
            .iter()
            .map(|wait| wait.event.as_str())
            .collect();
        for event in &ctx.engram_ready_events {
            if !seen.contains(event.as_str()) {
                return Err(fail(
                    logs,
                    None,
                    anyhow::anyhow!(
                        "graph {name} consumes Engram but has no captured readiness wait for \
                         {event}; --engram full cannot order its rows"
                    ),
                ));
            }
        }
    }

    // Fast logits all-gather planning directly on `&CompactGraph` (zero `to_graph()`).
    let gather_plan: Option<(Vec<GatherPlan>, &PreparedGatherKernels<B::Function>)> =
        if let Some(lg) = ctx
            .logits_gather
            .as_ref()
            .filter(|_| logits_gather_may_select(name))
        {
            let devices: Vec<DeviceRange<'_>> = lg
                .devices
                .iter()
                .map(|(dev_name, va)| DeviceRange {
                    name: dev_name.as_str(),
                    va: *va,
                })
                .collect();
            let selection = logits_gather::plan_for_compact(
                Some(&lg.buffers),
                g,
                &ctx.catalog.rows,
                &devices,
                name,
            );
            resolve_gather_selection(selection, lg, name, &mut logs)
        } else {
            logs.gather_route = Some(GatherRoute::Package);
            None
        };

    let shadow_probe_plan = if let Some(sp) = ctx.shadow_probe.as_ref() {
        match crate::dual_mode::shadow_probe::plan_compact_graph_probes_from_spec(
            g,
            &ctx.catalog.rows,
            &sp.spec,
        ) {
            Ok(plan) => Some(plan),
            Err(err) => return Err(fail(logs, None, err)),
        }
    } else {
        None
    };

    let records_start = Instant::now();
    let graph = match backend.graph_create() {
        Ok(graph) => graph,
        Err(error) => return Err(fail(logs, None, error)),
    };

    struct LocalGraphGuard<'b, B: GraphBuildBackend> {
        backend: &'b B,
        graph: u64,
        disarmed: bool,
    }
    impl<B: GraphBuildBackend> Drop for LocalGraphGuard<'_, B> {
        fn drop(&mut self) {
            if !self.disarmed {
                let _ = self.backend.graph_destroy(self.graph);
            }
        }
    }
    let mut graph_guard = LocalGraphGuard {
        backend,
        graph,
        disarmed: false,
    };

    let mut gather_plan_by_idx: HashMap<usize, usize> = HashMap::new();
    let mut gather_consumer_idx: HashSet<usize> = HashSet::new();
    if let Some((plans, _)) = gather_plan.as_ref() {
        for (pos, plan) in plans.iter().enumerate() {
            gather_plan_by_idx.entry(plan.index).or_insert(pos);
            for (idx, _) in &plan.consumers {
                gather_consumer_idx.insert(*idx);
            }
        }
    }

    let mut record_node: Vec<Option<u64>> = Vec::with_capacity(nn + nb + nm);
    // Only allocate `record_first` when a multi-node fast-gather or shadow-probe
    // chain can split a record's entry and exit handles.
    let need_record_first =
        gather_plan.is_some() || shadow_probe_plan.as_ref().is_some_and(|p| !p.is_empty());
    let mut record_first: Option<Vec<Option<u64>>> =
        need_record_first.then(|| Vec::with_capacity(nn + nb + nm));
    let mut pending_probe_joins: Vec<(u64, usize)> = Vec::new();
    let mut shadow_probes_added = 0usize;
    let mut arg_scratch = ember_cuda::AlignedArgs::default();
    let mut unresolved = 0usize;
    let mut nodes_added = 0usize;
    let mut built_binds = 0usize;
    let mut peer_bind = false;
    let mut attributes_applied = 0usize;
    let mut attr_id_mask = 0u64;
    let mut attr_id_overflow: Option<BTreeSet<u64>> = None;

    for &r in &g.records {
        match r {
            CompactRecord::Edge(_) => continue,
            CompactRecord::Node(node_idx) => {
                let node = &g.nodes[node_idx as usize];
                let i = record_node.len();
                let cat_idx = node.catalog as usize;
                let Some(row) = ctx.catalog.row(cat_idx) else {
                    return Err(fail(
                        logs,
                        None,
                        anyhow::anyhow!("record {i}: catalog {} out of range", node.catalog),
                    ));
                };

                if let Some((plans, kernels)) = gather_plan.as_ref() {
                    if let Some(&plan_pos) = gather_plan_by_idx.get(&i) {
                        let (first, tail) = match emit_fast_gather_chain(
                            backend,
                            graph,
                            i,
                            &plans[plan_pos],
                            kernels,
                            &mut arg_scratch,
                        ) {
                            Ok(pair) => pair,
                            Err(e) => return Err(fail(logs, None, e)),
                        };
                        if let Some(rf) = record_first.as_mut() {
                            rf.push(first);
                        }
                        record_node.push(Some(tail));
                        nodes_added += 1;
                        continue;
                    }
                }

                let lane_shape = if lane_attn && row.function == "attn_paged_kernel" {
                    lane_prefill_shape_compact(g, node)
                } else {
                    None
                };
                let lane_resolved = match lane_shape {
                    Some(_) => match ctx.catalog.resolve_lane_kernel(backend, &row.module) {
                        Ok(found) => found,
                        Err(e) => return Err(fail(logs, None, e)),
                    },
                    None => None,
                };

                let mut grid = node.grid;
                let mut block = node.block;
                let mut shared = node.shared;
                let mut use_lane_override = false;

                let (func, widths, package_func) = match (lane_shape, lane_resolved) {
                    (Some((rows, heads, head_dim)), Some((lane_func, lane_widths))) => {
                        grid = [heads as u64, u64::from(rows.div_ceil(8)), 1];
                        block = [256, 1, 1];
                        shared = lane_prefill_smem(head_dim);
                        use_lane_override = true;
                        (lane_func, WidthsRef::Owned(lane_widths), false)
                    }
                    _ => match ctx.catalog.resolve_checked(backend, cat_idx, row) {
                        Ok(kernel) => (
                            kernel.func,
                            WidthsRef::Borrowed(kernel.widths.as_ref()),
                            true,
                        ),
                        Err(CatalogRowError::MissingModule) => {
                            unresolved += 1;
                            record_node.push(None);
                            if let Some(rf) = record_first.as_mut() {
                                rf.push(None);
                            }
                            continue;
                        }
                        Err(CatalogRowError::MissingFunc(e)) => {
                            unresolved += 1;
                            if unresolved <= 3 {
                                logs.record_errs.push(format!(
                                    "  record {i}: {} {}: {e}",
                                    row.module, row.function
                                ));
                            }
                            record_node.push(None);
                            if let Some(rf) = record_first.as_mut() {
                                rf.push(None);
                            }
                            continue;
                        }
                        Err(CatalogRowError::Abi(e)) => {
                            return Err(fail(logs, None, anyhow::anyhow!("{e}")));
                        }
                    },
                };

                let gather_consumer_args: Option<Vec<Vec<u8>>> =
                    if !gather_consumer_idx.is_empty() && gather_consumer_idx.contains(&i) {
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
                                            if g.node_arg(node, slot) != Some(arg.as_slice()) {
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

                if shared > 48 * 1024 {
                    let smem_res = if package_func {
                        ctx.catalog
                            .ensure_dynamic_smem(backend, cat_idx, &func, shared as u32)
                    } else {
                        ctx.catalog.ensure_lane_dynamic_smem(
                            backend,
                            &row.module,
                            &func,
                            shared as u32,
                        )
                    };
                    if let Err(e) = smem_res {
                        return Err(fail(logs, None, e));
                    }
                }

                const ZERO8: [u8; 8] = [0u8; 8];
                let aligned = if let Some(args) = gather_consumer_args.as_deref() {
                    match arg_scratch.pack(args) {
                        Ok(a) => a,
                        Err(e) => return Err(fail(logs, None, e.into())),
                    }
                } else if use_lane_override {
                    let mut slices: [&[u8]; 21] = [&[]; 21];
                    for (dst, src) in slices.iter_mut().zip(g.node_args(node)) {
                        *dst = src;
                    }
                    slices[10] = &ZERO8;
                    match arg_scratch.pack_slices(slices.into_iter()) {
                        Ok(a) => a,
                        Err(e) => return Err(fail(logs, None, e.into())),
                    }
                } else {
                    match arg_scratch.pack_slices(g.node_args(node)) {
                        Ok(a) => a,
                        Err(e) => return Err(fail(logs, None, e.into())),
                    }
                };
                let id = match backend.graph_add_kernel_ref(
                    graph,
                    &[],
                    &func,
                    [grid[0] as u32, grid[1] as u32, grid[2] as u32],
                    [block[0] as u32, block[1] as u32, block[2] as u32],
                    shared as u32,
                    aligned,
                    widths.as_ref(),
                ) {
                    Ok(id) => id,
                    Err(e) => {
                        return Err(fail(
                            logs,
                            None,
                            anyhow::anyhow!(
                                "record {i} cat[{}] {} {}: grid {:?} block {:?} smem {} args {:?}: {e}",
                                node.catalog,
                                row.module,
                                row.function,
                                node.grid,
                                node.block,
                                node.shared,
                                g.node_args(node).map(|a| a.len()).collect::<Vec<_>>()
                            ),
                        ));
                    }
                };
                for (index, blob) in g.node_slots(node) {
                    if let Err(e) = backend.graph_set_kernel_attribute(id, index, blob) {
                        return Err(fail(logs, None, e));
                    }
                    attributes_applied += 1;
                    if index < 64 {
                        attr_id_mask |= 1u64 << index;
                    } else {
                        attr_id_overflow
                            .get_or_insert_with(BTreeSet::new)
                            .insert(index);
                    }
                }
                let mut tail = id;
                if let (Some(sp), Some(probe_plan)) =
                    (ctx.shadow_probe.as_ref(), shadow_probe_plan.as_ref())
                {
                    if let Some(site) = probe_plan.site_for_record(i) {
                        let probe_args = sp.spec.kernel_args_for_site(site);
                        let probe_aligned = match arg_scratch.pack(&probe_args) {
                            Ok(a) => a,
                            Err(e) => return Err(fail(logs, None, e.into())),
                        };
                        let probe_id = match backend.graph_add_kernel_ref(
                            graph,
                            &[tail],
                            &sp.kernel,
                            crate::dual_mode::shadow_probe::GRID_DIM,
                            crate::dual_mode::shadow_probe::BLOCK_DIM,
                            0,
                            probe_aligned,
                            &crate::dual_mode::shadow_probe::PARAM_WIDTHS,
                        ) {
                            Ok(pid) => pid,
                            Err(error) => {
                                return Err(fail(
                                    logs,
                                    None,
                                    anyhow::anyhow!(
                                        "record {i} shadow probe after {}: {error}",
                                        row.function
                                    ),
                                ));
                            }
                        };
                        if let Some(join_idx) = site.join_record_idx {
                            pending_probe_joins.push((probe_id, join_idx));
                        } else {
                            tail = probe_id;
                        }
                        shadow_probes_added += 1;
                    }
                }
                record_node.push(Some(tail));
                if let Some(rf) = record_first.as_mut() {
                    rf.push(Some(id));
                }
                nodes_added += 1;
            }
            CompactRecord::Bind(bind_idx) => {
                let b = &g.binds[bind_idx as usize];
                let i = record_node.len();
                let relocation = gather_plan
                    .as_ref()
                    .map(|(plans, _)| logits_gather::relocated(plans, i));
                let endpoint = |allocation: &str,
                                offset: u64,
                                relocated: Option<u64>|
                 -> Result<(u64, bool)> {
                    let &(va, is_peer) = ctx.device_info.get(allocation).ok_or_else(|| {
                        anyhow::anyhow!("record {i}: bind names unknown device {allocation}")
                    })?;
                    Ok((relocated.unwrap_or(va + offset), is_peer))
                };
                let (src, src_peer) =
                    match endpoint(&b.src, b.src_offset, relocation.and_then(|x| x.src)) {
                        Ok(v) => v,
                        Err(e) => return Err(fail(logs, None, e)),
                    };
                let (dst, dst_peer) =
                    match endpoint(&b.dst, b.dst_offset, relocation.and_then(|x| x.dst)) {
                        Ok(v) => v,
                        Err(e) => return Err(fail(logs, None, e)),
                    };
                peer_bind |= src_peer || dst_peer;
                built_binds += 1;
                let id = match backend.graph_add_memcpy(graph, &[], dst, src, b.size) {
                    Ok(id) => id,
                    Err(e) => return Err(fail(logs, None, e)),
                };
                record_node.push(Some(id));
                if let Some(rf) = record_first.as_mut() {
                    rf.push(Some(id));
                }
            }
            CompactRecord::Memset(memset_idx) => {
                let m = &g.memsets[memset_idx as usize];
                let i = record_node.len();
                let Some(&(dst, _)) = ctx.device_info.get(m.dst.as_str()) else {
                    return Err(fail(
                        logs,
                        None,
                        anyhow::anyhow!("record {i}: memset names unknown device {}", m.dst),
                    ));
                };
                let params = memset_params(m);
                logs.record_outs.push(format!(
                    "[    OK    ] Add memset record {i}: {} + {} = {:#x} <- {:#x} x {} B, pitch {}, height {}, {} B",
                    m.dst,
                    m.dst_offset,
                    dst + m.dst_offset,
                    params.value,
                    params.element_size,
                    params.pitch,
                    params.height,
                    m.bytes()
                ));
                let id = match backend.graph_add_memset(graph, &[], dst + m.dst_offset, params) {
                    Ok(id) => id,
                    Err(e) => return Err(fail(logs, None, e)),
                };
                record_node.push(Some(id));
                if let Some(rf) = record_first.as_mut() {
                    rf.push(Some(id));
                }
            }
            CompactRecord::EventWait(wait_idx) => {
                let wait = &g.event_waits[wait_idx as usize];
                let honored = engram_ready_graph && ctx.engram_ready_events.contains(&wait.event);
                let id = if honored {
                    let Some(&event) = ctx.engram_ready_handles.get(&wait.event) else {
                        return Err(fail(
                            logs,
                            None,
                            anyhow::anyhow!(
                                "Engram readiness event {} was not pre-created",
                                wait.event
                            ),
                        ));
                    };
                    match backend.graph_add_event_wait(graph, &[], event) {
                        Ok(id) => id,
                        Err(e) => return Err(fail(logs, None, e)),
                    }
                } else {
                    if engram_ready_graph {
                        logs.record_errs.push(format!(
                            "[  warn  ] Engram. graph {name} has a readiness wait for {} but it \
                             is not a catalog event; keeping an empty node",
                            wait.event
                        ));
                    }
                    match backend.graph_add_empty(graph, &[]) {
                        Ok(id) => id,
                        Err(e) => return Err(fail(logs, None, e)),
                    }
                };
                record_node.push(Some(id));
                if let Some(rf) = record_first.as_mut() {
                    rf.push(Some(id));
                }
            }
            CompactRecord::Meta(meta_idx) => {
                let id = match backend.graph_add_empty(graph, &[]) {
                    Ok(id) => id,
                    Err(e) => return Err(fail(logs, None, e)),
                };
                let index = record_node.len();
                record_node.push(Some(id));
                if let Some(rf) = record_first.as_mut() {
                    rf.push(Some(id));
                }
                if index >= 2 && g.meta_bytes(meta_idx) == Graph::SHADOW {
                    if let (Some(from), Some(to)) = (record_node[0], record_node[1]) {
                        if let Err(e) = backend.graph_add_dependency(graph, from, to) {
                            return Err(fail(logs, None, e));
                        }
                    }
                }
            }
        }
    }

    let records_elapsed = records_start.elapsed();
    let mut logged_attr_ids = Vec::with_capacity(
        attr_id_mask.count_ones() as usize + attr_id_overflow.as_ref().map_or(0, BTreeSet::len),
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
    logs.nodes_added = nodes_added;
    logs.unresolved = unresolved;
    logs.attributes_applied = attributes_applied;
    logs.logged_attr_ids = logged_attr_ids;

    if unresolved > 0 {
        return Err(fail(
            logs,
            Some(records_elapsed),
            anyhow::anyhow!("{unresolved} records could not resolve a function"),
        ));
    }

    if let Some(plan) = shadow_probe_plan.as_ref() {
        if shadow_probes_added != plan.len() {
            return Err(fail(
                logs,
                Some(records_elapsed),
                anyhow::anyhow!(
                    "Shadow probe. graph {name}: {shadow_probes_added} probe node(s) inserted for {} planned site(s)",
                    plan.len()
                ),
            ));
        }
    }
    logs.shadow_probes_added = shadow_probes_added;

    let edges_start = Instant::now();
    let edges = g.edges();
    let mut from_nodes: Vec<u64> = Vec::with_capacity(edges.len() + pending_probe_joins.len());
    let mut to_nodes: Vec<u64> = Vec::with_capacity(edges.len() + pending_probe_joins.len());
    let mut dangling = 0usize;
    let to_table = record_first.as_deref().unwrap_or(&record_node);
    for e in edges {
        match (
            record_node.get(e.from as usize).and_then(|x| *x),
            to_table.get(e.to as usize).and_then(|x| *x),
        ) {
            (Some(from), Some(to)) => {
                from_nodes.push(from);
                to_nodes.push(to);
            }
            _ => dangling += 1,
        }
    }
    for (probe_node, join_idx) in pending_probe_joins {
        let Some(join_target) = to_table.get(join_idx).and_then(|x| *x) else {
            return Err(fail(
                logs,
                Some(records_elapsed),
                anyhow::anyhow!(
                    "Shadow probe. graph {name}: parallel join target record {join_idx} missing"
                ),
            ));
        };
        from_nodes.push(probe_node);
        to_nodes.push(join_target);
    }
    let edges_added = from_nodes.len();
    if !from_nodes.is_empty() {
        if let Err(e) = backend.graph_add_dependencies(graph, &from_nodes, &to_nodes) {
            return Err(fail(logs, Some(records_elapsed), e));
        }
    }
    let edges_elapsed = edges_start.elapsed();
    logs.edges_added = edges_added;
    logs.dangling = dangling;

    let flags = ctx.graph_flags.get(name).copied().flatten();
    let artifact = if instantiate {
        let instantiate_start = Instant::now();
        let inst_flags = flags.unwrap_or(ctx.default_instantiate_flags);
        let exec = match backend.graph_instantiate_with_flags(graph, inst_flags) {
            Ok(exec) => exec,
            Err(error) => {
                return Err(Box::new(PrebuiltBuildError {
                    name: name.to_string(),
                    logs,
                    records_elapsed: Some(records_elapsed),
                    edges_elapsed: Some(edges_elapsed),
                    error,
                }));
            }
        };
        let instantiate_elapsed = instantiate_start.elapsed();
        graph_guard.disarmed = true;
        let _ = backend.graph_destroy(graph);
        PrebuiltArtifact::Instantiated {
            exec,
            name: name.to_string(),
            peer_bind,
            all_binds_built: built_binds == nb,
            instantiate_start,
            instantiate_elapsed,
        }
    } else {
        graph_guard.disarmed = true;
        PrebuiltArtifact::Template(BuiltCudaGraph {
            graph,
            name: name.to_string(),
            peer_bind,
            all_binds_built: built_binds == nb,
            flags,
            keep_graph: false,
        })
    };
    Ok(PrebuiltGraphTemplate {
        artifact,
        counts: (nn, ne, nb, nm),
        records_start,
        records_elapsed,
        edges_start,
        edges_elapsed,
        logs,
    })
}

/// Replay a worker-built `CUgraph` artifact's logs and finalize it on the
/// owning rank thread:
/// * for [`PrebuiltArtifact::Instantiated`], registers copy-order metadata with
///   zero main-thread `cuGraphInstantiateWithFlags` or `cuGraphDestroy`;
/// * for [`PrebuiltArtifact::Template`], runs `instantiate_built_graph` and
///   either retains the template for a speculative twin or hands `cuGraphDestroy`
///   off to `destroyer` off the critical path.
pub(crate) fn finalize_prebuilt_graph(
    s: &mut Session,
    result: std::result::Result<OwnedPrebuiltGraph<'_>, Box<PrebuiltBuildError>>,
    retain_template: bool,
    destroyer: Option<&AsyncGraphDestroyer>,
) -> Result<(u64, Option<BuiltCudaGraph>)> {
    let mut owned = match result {
        Ok(owned) => owned,
        Err(build_err) => {
            build_err.logs.replay_gather(s, &build_err.name);
            if let Some(records_elapsed) = build_err.records_elapsed {
                build_err.logs.replay_records_and_attrs(records_elapsed);
            } else {
                for err in &build_err.logs.record_errs {
                    serve_err!("{err}");
                }
                for out in &build_err.logs.record_outs {
                    serve_out!("{out}");
                }
            }
            if let Some(edges_elapsed) = build_err.edges_elapsed {
                build_err.logs.replay_edges(edges_elapsed);
            }
            return Err(build_err.error);
        }
    };
    let Some(template) = owned.take_template() else {
        bail!("prebuilt CUDA graph template already consumed");
    };
    let (nn, ne, _nb, _nm) = template.counts;

    match template.artifact {
        PrebuiltArtifact::Instantiated {
            exec,
            name,
            peer_bind,
            all_binds_built,
            instantiate_start,
            instantiate_elapsed,
        } => {
            template.logs.replay_gather(s, &name);
            seed_profile::record(
                "records",
                Some(&name),
                template.records_start,
                template.records_elapsed,
            );
            template
                .logs
                .replay_records_and_attrs(template.records_elapsed);
            seed_profile::record(
                "edges",
                Some(&name),
                template.edges_start,
                template.edges_elapsed,
            );
            template.logs.replay_edges(template.edges_elapsed);
            seed_profile::record(
                "instantiate",
                Some(&name),
                instantiate_start,
                instantiate_elapsed,
            );
            s.cuda
                .register_copy_graph(exec, &name, peer_bind, all_binds_built);
            if peer_bind {
                serve_out!(
                    "[    OK    ] Peer-copy graph.  {}: host DMA excluded across TP ranks",
                    name
                );
            }
            let total_elapsed =
                template.records_elapsed + template.edges_elapsed + instantiate_elapsed;
            if template.logs.shadow_probes_added > 0 {
                if let Some(probe) = s.shadow_probe.as_mut() {
                    probe.note_graph_patched(template.logs.shadow_probes_added);
                }
                if let Some(dm) = crate::rank_group::installed_ref().and_then(|w| w.dual_mode()) {
                    dm.record_shadow_probe_graph_patched(template.logs.shadow_probes_added as u64);
                }
            }
            println!(
                "[    OK    ] Instantiate {name}.  {nn} nodes, {ne} edges, {:.1}s",
                total_elapsed.as_secs_f32()
            );
            Ok((exec, None))
        }
        PrebuiltArtifact::Template(built) => {
            let inst_start = Instant::now();
            let name = built.name.clone();

            struct MainGraphGuard {
                cuda: std::rc::Rc<ember_cuda::Cuda>,
                graph: u64,
                keep: bool,
            }
            impl Drop for MainGraphGuard {
                fn drop(&mut self) {
                    if !self.keep {
                        let _ = self.cuda.graph_destroy(self.graph);
                    }
                }
            }
            let mut graph_guard = MainGraphGuard {
                cuda: std::rc::Rc::clone(&s.cuda),
                graph: built.graph,
                keep: built.keep_graph || s.capture.is_some(),
            };

            template.logs.replay_gather(s, &name);
            seed_profile::record(
                "records",
                Some(&name),
                template.records_start,
                template.records_elapsed,
            );
            template
                .logs
                .replay_records_and_attrs(template.records_elapsed);
            seed_profile::record(
                "edges",
                Some(&name),
                template.edges_start,
                template.edges_elapsed,
            );
            template.logs.replay_edges(template.edges_elapsed);

            let exec = instantiate_built_graph(s, &built)?;
            if template.logs.shadow_probes_added > 0 {
                if let Some(probe) = s.shadow_probe.as_mut() {
                    probe.note_graph_patched(template.logs.shadow_probes_added);
                }
                if let Some(dm) = crate::rank_group::installed_ref().and_then(|w| w.dual_mode()) {
                    dm.record_shadow_probe_graph_patched(template.logs.shadow_probes_added as u64);
                }
            }
            let total_elapsed =
                template.records_elapsed + template.edges_elapsed + inst_start.elapsed();
            println!(
                "[    OK    ] Instantiate {name}.  {nn} nodes, {ne} edges, {:.1}s",
                total_elapsed.as_secs_f32()
            );

            let kept_template = if retain_template
                && !built.keep_graph
                && s.capture.is_none()
                && !ember_cuda::profiler_safe_enabled()
            {
                graph_guard.keep = true;
                Some(built)
            } else {
                if !graph_guard.keep && !ember_cuda::profiler_safe_enabled() {
                    if let Some(d) = destroyer {
                        if d.destroy(built.graph) {
                            graph_guard.keep = true;
                        }
                    }
                }
                None
            };
            Ok((exec, kept_template))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ember_core::graph::{Bind, Edge, EventWait, Memset, Node, Slot};
    use std::sync::atomic::AtomicU64;

    #[derive(Debug, Clone, PartialEq, Eq)]
    enum RecordedOp {
        Create(u64),
        Kernel {
            graph: u64,
            deps: Vec<u64>,
            func: u64,
            grid: [u32; 3],
            block: [u32; 3],
            smem: u32,
            arg_bytes: Vec<Vec<u8>>,
            widths: Vec<usize>,
        },
        Attr {
            node: u64,
            id: u64,
            value: Vec<u8>,
        },
        Memcpy {
            graph: u64,
            dst: u64,
            src: u64,
            len: u64,
        },
        Memset {
            graph: u64,
            dst: u64,
            params: ember_cuda::MemsetParams,
        },
        Empty {
            graph: u64,
        },
        EventWait {
            graph: u64,
            event: u64,
        },
        Dep {
            graph: u64,
            from: u64,
            to: u64,
        },
        Deps {
            graph: u64,
            pairs: Vec<(u64, u64)>,
        },
        Instantiate {
            graph: u64,
            flags: u64,
            exec: u64,
        },
        Destroy(u64),
    }

    struct MockBackend {
        next_graph: AtomicU64,
        next_exec: AtomicU64,
        next_node: AtomicU64,
        funcs: HashMap<(u64, String), (u64, Vec<usize>)>,
        smem_calls: Mutex<Vec<(u64, u32)>>,
        ops: Mutex<Vec<RecordedOp>>,
        destroyed: Mutex<Vec<u64>>,
        fail_on_kernel_call: Option<usize>,
        fail_on_instantiate: bool,
        kernel_calls: AtomicU64,
    }

    impl MockBackend {
        fn new(funcs: HashMap<(u64, String), (u64, Vec<usize>)>) -> Self {
            Self {
                next_graph: AtomicU64::new(100),
                next_exec: AtomicU64::new(1000),
                next_node: AtomicU64::new(1),
                funcs,
                smem_calls: Mutex::new(Vec::new()),
                ops: Mutex::new(Vec::new()),
                destroyed: Mutex::new(Vec::new()),
                fail_on_kernel_call: None,
                fail_on_instantiate: false,
                kernel_calls: AtomicU64::new(0),
            }
        }
    }

    impl GraphBuildBackend for MockBackend {
        type Module = u64;
        type Function = u64;

        fn function(&self, module: &u64, name: &str) -> Result<u64> {
            self.funcs
                .get(&(*module, name.to_string()))
                .map(|(f, _)| *f)
                .ok_or_else(|| anyhow::anyhow!("missing function {name} in module {module}"))
        }

        fn func_param_info(&self, f: &u64, index: usize) -> Result<Option<(usize, usize)>> {
            let widths = self
                .funcs
                .values()
                .find(|(id, _)| id == f)
                .map(|(_, w)| w)
                .ok_or_else(|| anyhow::anyhow!("unknown func {f}"))?;
            Ok(widths.get(index).map(|&sz| (index * 8, sz)))
        }

        fn parameter_widths_uncached(&self, f: &u64) -> Result<Arc<[usize]>> {
            let widths = self
                .funcs
                .values()
                .find(|(id, _)| id == f)
                .map(|(_, w)| w.clone())
                .ok_or_else(|| anyhow::anyhow!("unknown func {f}"))?;
            Ok(widths.into())
        }

        fn set_max_dynamic_smem(&self, f: &u64, bytes: u32) -> Result<()> {
            self.smem_calls.lock().unwrap().push((*f, bytes));
            Ok(())
        }

        fn graph_create(&self) -> Result<u64> {
            let g = self.next_graph.fetch_add(1, Ordering::Relaxed);
            self.ops.lock().unwrap().push(RecordedOp::Create(g));
            Ok(g)
        }

        fn graph_add_kernel_ref(
            &self,
            graph: u64,
            deps: &[u64],
            func: &u64,
            grid: [u32; 3],
            block: [u32; 3],
            smem: u32,
            args: ember_cuda::AlignedArgRef<'_>,
            widths: &[usize],
        ) -> Result<u64> {
            let call = self.kernel_calls.fetch_add(1, Ordering::Relaxed) as usize + 1;
            if self.fail_on_kernel_call == Some(call) {
                bail!("injected kernel add failure at call {call}");
            }
            let mut arg_bytes = Vec::with_capacity(args.lengths().len());
            args.with_pointers(|ptrs| {
                for (&ptr, len) in ptrs.iter().zip(args.lengths()) {
                    // SAFETY: `AlignedArgRef::with_pointers` yields valid
                    // pointers to `len` initialized bytes for this closure.
                    let slice = unsafe { std::slice::from_raw_parts(ptr.cast::<u8>(), len) };
                    arg_bytes.push(slice.to_vec());
                }
            });
            let node = self.next_node.fetch_add(1, Ordering::Relaxed);
            self.ops.lock().unwrap().push(RecordedOp::Kernel {
                graph,
                deps: deps.to_vec(),
                func: *func,
                grid,
                block,
                smem,
                arg_bytes,
                widths: widths.to_vec(),
            });
            Ok(node)
        }

        fn graph_set_kernel_attribute(&self, node: u64, id: u64, value: &[u8]) -> Result<()> {
            self.ops.lock().unwrap().push(RecordedOp::Attr {
                node,
                id,
                value: value.to_vec(),
            });
            Ok(())
        }

        fn graph_add_memcpy(
            &self,
            graph: u64,
            _deps: &[u64],
            dst: u64,
            src: u64,
            len: u64,
        ) -> Result<u64> {
            let node = self.next_node.fetch_add(1, Ordering::Relaxed);
            self.ops.lock().unwrap().push(RecordedOp::Memcpy {
                graph,
                dst,
                src,
                len,
            });
            Ok(node)
        }

        fn graph_add_memset(
            &self,
            graph: u64,
            _deps: &[u64],
            dst: u64,
            params: ember_cuda::MemsetParams,
        ) -> Result<u64> {
            let node = self.next_node.fetch_add(1, Ordering::Relaxed);
            self.ops
                .lock()
                .unwrap()
                .push(RecordedOp::Memset { graph, dst, params });
            Ok(node)
        }

        fn graph_add_empty(&self, graph: u64, _deps: &[u64]) -> Result<u64> {
            let node = self.next_node.fetch_add(1, Ordering::Relaxed);
            self.ops.lock().unwrap().push(RecordedOp::Empty { graph });
            Ok(node)
        }

        fn graph_add_event_wait(&self, graph: u64, _deps: &[u64], event: u64) -> Result<u64> {
            let node = self.next_node.fetch_add(1, Ordering::Relaxed);
            self.ops
                .lock()
                .unwrap()
                .push(RecordedOp::EventWait { graph, event });
            Ok(node)
        }

        fn graph_add_dependency(&self, graph: u64, from: u64, to: u64) -> Result<()> {
            self.ops
                .lock()
                .unwrap()
                .push(RecordedOp::Dep { graph, from, to });
            Ok(())
        }

        fn graph_add_dependencies(&self, graph: u64, from: &[u64], to: &[u64]) -> Result<()> {
            let pairs = from.iter().copied().zip(to.iter().copied()).collect();
            self.ops
                .lock()
                .unwrap()
                .push(RecordedOp::Deps { graph, pairs });
            Ok(())
        }

        fn graph_instantiate_with_flags(&self, graph: u64, flags: u64) -> Result<u64> {
            if self.fail_on_instantiate {
                bail!("injected cuGraphInstantiateWithFlags error");
            }
            let exec = self.next_exec.fetch_add(1, Ordering::Relaxed);
            self.ops
                .lock()
                .unwrap()
                .push(RecordedOp::Instantiate { graph, flags, exec });
            Ok(exec)
        }

        fn graph_destroy(&self, graph: u64) -> Result<()> {
            self.destroyed.lock().unwrap().push(graph);
            self.ops.lock().unwrap().push(RecordedOp::Destroy(graph));
            Ok(())
        }
    }

    fn test_catalog_row(module: &str, function: &str, kinds: Vec<u32>) -> CatalogRow {
        CatalogRow {
            module: module.to_string(),
            function: function.to_string(),
            kinds,
            attrs: Vec::new(),
        }
    }

    #[test]
    fn parallel_builder_handles_all_record_types_attributes_shadow_and_engram_waits() {
        let rows = vec![
            test_catalog_row("m0", "kern_a", vec![8, 4]),
            test_catalog_row("m0", "kern_hi_smem", vec![8]),
        ];
        let mut modules = HashMap::new();
        modules.insert("m0".to_string(), 1u64);
        let mut funcs = HashMap::new();
        funcs.insert((1u64, "kern_a".to_string()), (11u64, vec![8, 4]));
        funcs.insert((1u64, "kern_hi_smem".to_string()), (22u64, vec![8]));

        let mut device_info = HashMap::new();
        device_info.insert("local_buf".to_string(), (0x1000_0000, false));
        device_info.insert("peer_buf".to_string(), (0x2000_0000, true));

        let mut graph_flags = HashMap::new();
        graph_flags.insert("prefill512".to_string(), Some(0x9));

        let mut engram_ready_graphs = HashSet::new();
        engram_ready_graphs.insert("prefill512".to_string());
        let mut engram_ready_events = HashSet::new();
        engram_ready_events.insert("engram_t0".to_string());
        let mut engram_ready_handles = HashMap::new();
        engram_ready_handles.insert("engram_t0".to_string(), 0xEE00);

        let ctx = ParallelGraphBuildContext {
            catalog: PreparedCatalog::from_parts(rows, modules, &[], &[], &[0, 0]),
            device_info,
            graph_flags,
            engram_ready_graphs,
            engram_ready_events,
            engram_ready_handles,
            logits_gather: None,
            launch_flags_receipt: "current (attributes applied; instantiate 0x1; stream 0x1)",
            shadow_probe: None,
            default_instantiate_flags: 0x1,
        };

        let graph = Graph {
            records: vec![
                Record::Node(Node {
                    catalog: 0,
                    grid: [2, 3, 1],
                    block: [128, 1, 1],
                    shared: 1024,
                    args: vec![
                        0xAABB_CCDDu64.to_le_bytes().to_vec(),
                        7u32.to_le_bytes().to_vec(),
                    ],
                    slots: vec![
                        Slot {
                            index: 8,
                            blob: vec![1, 2, 3, 4],
                        },
                        Slot {
                            index: 2,
                            blob: vec![9],
                        },
                    ],
                }),
                Record::Node(Node {
                    catalog: 1,
                    grid: [1, 1, 1],
                    block: [64, 1, 1],
                    shared: 65_536,
                    args: vec![0x1122u64.to_le_bytes().to_vec()],
                    slots: Vec::new(),
                }),
                Record::Bind(Bind {
                    src: "local_buf".to_string(),
                    src_offset: 16,
                    dst: "peer_buf".to_string(),
                    dst_offset: 32,
                    size: 256,
                }),
                Record::Memset(Memset {
                    dst: "local_buf".to_string(),
                    dst_offset: 64,
                    pitch: 64,
                    value: 0,
                    element_size: 4,
                    width: 16,
                    height: 1,
                    raw: Vec::new(),
                }),
                Record::EventWait(EventWait {
                    event: "engram_t0".to_string(),
                    raw: Vec::new(),
                }),
                Record::EventWait(EventWait {
                    event: "unknown_ev".to_string(),
                    raw: Vec::new(),
                }),
                Record::Meta(Graph::SHADOW.to_vec()),
                Record::Edge(Edge {
                    from: 0,
                    to: 1,
                    tag: [0u8; 8],
                }),
                Record::Edge(Edge {
                    from: 1,
                    to: 2,
                    tag: [0u8; 8],
                }),
                Record::Edge(Edge {
                    from: 4,
                    to: 5,
                    tag: [0u8; 8],
                }),
            ],
        };

        let backend = MockBackend::new(funcs);
        let tpl = match build_graph_template_with_backend(&ctx, &backend, &graph, "prefill512") {
            Ok(tpl) => tpl,
            Err(e) => panic!("expected build success, got: {}", e.error),
        };

        let PrebuiltArtifact::Template(built) = tpl.artifact else {
            panic!("expected uninstantiated template");
        };
        assert_eq!(built.graph, 100);
        assert!(built.peer_bind);
        assert!(built.all_binds_built);
        assert_eq!(built.flags, Some(0x9));
        assert_eq!(tpl.logs.nodes_added, 2);
        assert_eq!(tpl.logs.attributes_applied, 2);
        assert_eq!(tpl.logs.logged_attr_ids, vec![2, 8]);
        assert_eq!(tpl.logs.edges_added, 3);
        assert_eq!(tpl.logs.record_errs.len(), 1); // unknown_ev warning
        assert_eq!(tpl.logs.record_outs.len(), 1); // memset line
        assert_eq!(*backend.smem_calls.lock().unwrap(), vec![(22, 65_536)]);
        assert!(backend.destroyed.lock().unwrap().is_empty());

        let ops = backend.ops.lock().unwrap();
        assert!(ops.contains(&RecordedOp::Memcpy {
            graph: 100,
            dst: 0x2000_0020,
            src: 0x1000_0010,
            len: 256,
        }));
        assert!(ops.contains(&RecordedOp::EventWait {
            graph: 100,
            event: 0xEE00,
        }));
        assert!(ops.contains(&RecordedOp::Dep {
            graph: 100,
            from: 1,
            to: 2,
        }));
        assert!(ops.contains(&RecordedOp::Deps {
            graph: 100,
            pairs: vec![(1, 2), (2, 3), (5, 6)],
        }));

        // Verify cache merge back into KernelMetaCacheInner.
        let mut cache: KernelMetaCacheInner<u64> = KernelMetaCacheInner::new(2);
        ctx.catalog.merge_into(&mut cache);
        assert_eq!(cache.resolved_or_checked_func(0), Some(11));
        assert_eq!(cache.resolved_or_checked_func(1), Some(22));
        // Second smem check at <= 65_536 must be a no-op after merge.
        let mut smem_called = false;
        cache
            .record_smem_if_needed(1, 65_536, |_| {
                smem_called = true;
                Ok::<(), &str>(())
            })
            .unwrap();
        assert!(!smem_called);
    }

    #[test]
    fn parallel_builder_destroys_graph_on_midbuild_error_and_checks_abi_and_engram_wait() {
        let rows = vec![test_catalog_row("m0", "kern_bad_abi", vec![8, 8])];
        let mut modules = HashMap::new();
        modules.insert("m0".to_string(), 1u64);
        let mut funcs = HashMap::new();
        // Cubin reports 4 B for arg 1 instead of signed 8 B -> ABI mismatch.
        funcs.insert((1u64, "kern_bad_abi".to_string()), (11u64, vec![8, 4]));

        let ctx = ParallelGraphBuildContext {
            catalog: PreparedCatalog::from_parts(rows, modules, &[], &[], &[0]),
            device_info: HashMap::new(),
            graph_flags: HashMap::new(),
            engram_ready_graphs: HashSet::new(),
            engram_ready_events: HashSet::new(),
            engram_ready_handles: HashMap::new(),
            logits_gather: None,
            launch_flags_receipt: "current",
            shadow_probe: None,
            default_instantiate_flags: 0x1,
        };
        let graph = Graph {
            records: vec![Record::Node(Node {
                catalog: 0,
                grid: [1, 1, 1],
                block: [1, 1, 1],
                shared: 0,
                args: vec![vec![0; 8], vec![0; 8]],
                slots: Vec::new(),
            })],
        };
        let backend = MockBackend::new(funcs);
        let err = match build_graph_template_with_backend(&ctx, &backend, &graph, "g_abi") {
            Ok(_) => panic!("expected ABI mismatch error"),
            Err(e) => e,
        };
        assert!(
            err.error.to_string().contains("4 B in the cubin"),
            "unexpected error: {}",
            err.error
        );
        // `LocalGraphGuard` must destroy graph 100 on error unwind.
        assert_eq!(*backend.destroyed.lock().unwrap(), vec![100]);

        // Missing required Engram readiness event fails before graph_create.
        let mut engram_graphs = HashSet::new();
        engram_graphs.insert("g_engram".to_string());
        let mut engram_events = HashSet::new();
        engram_events.insert("ev_req".to_string());
        let ctx_engram = ParallelGraphBuildContext {
            catalog: PreparedCatalog::from_parts(Vec::new(), HashMap::new(), &[], &[], &[]),
            device_info: HashMap::new(),
            graph_flags: HashMap::new(),
            engram_ready_graphs: engram_graphs,
            engram_ready_events: engram_events,
            engram_ready_handles: HashMap::new(),
            logits_gather: None,
            launch_flags_receipt: "current",
            shadow_probe: None,
            default_instantiate_flags: 0x1,
        };
        let backend2 = MockBackend::new(HashMap::new());
        let err2 = match build_graph_template_with_backend(
            &ctx_engram,
            &backend2,
            &Graph { records: vec![] },
            "g_engram",
        ) {
            Ok(_) => panic!("expected missing Engram wait error"),
            Err(e) => e,
        };
        assert!(err2.error.to_string().contains("ev_req"));
        assert!(backend2.ops.lock().unwrap().is_empty());
    }

    #[test]
    fn parallel_builder_concurrent_workers_share_smem_updates_and_match_serial_parity() {
        let base = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures");
        let decode1 = std::fs::read(format!("{base}/graph-28-decode1.bin")).unwrap();
        let g = Graph::parse(&decode1).unwrap();

        let max_cat = g
            .records
            .iter()
            .filter_map(|r| match r {
                Record::Node(n) => Some(n.catalog as usize),
                _ => None,
            })
            .max()
            .unwrap_or(0);
        let mut rows = Vec::with_capacity(max_cat + 1);
        let mut funcs = HashMap::new();
        // Inspect first occurrence of each catalog row to derive exact signed widths.
        let mut widths_by_cat: Vec<Vec<u32>> = vec![Vec::new(); max_cat + 1];
        for r in &g.records {
            if let Record::Node(n) = r {
                let c = n.catalog as usize;
                if widths_by_cat[c].is_empty() {
                    widths_by_cat[c] = n.args.iter().map(|a| a.len() as u32).collect();
                }
            }
        }
        for (cat, kinds) in widths_by_cat.into_iter().enumerate() {
            let fname = format!("f_{cat}");
            let w_usize: Vec<usize> = kinds.iter().map(|&k| k as usize).collect();
            funcs.insert((1u64, fname.clone()), (1000 + cat as u64, w_usize));
            rows.push(test_catalog_row("m0", &fname, kinds));
        }
        let mut modules = HashMap::new();
        modules.insert("m0".to_string(), 1u64);
        let mut device_info = HashMap::new();
        for r in &g.records {
            match r {
                Record::Bind(b) => {
                    device_info.entry(b.src.clone()).or_insert((0x1000, false));
                    device_info.entry(b.dst.clone()).or_insert((0x2000, false));
                }
                Record::Memset(m) => {
                    device_info.entry(m.dst.clone()).or_insert((0x3000, false));
                }
                _ => {}
            }
        }

        let ctx = ParallelGraphBuildContext {
            catalog: PreparedCatalog::from_parts(rows, modules, &[], &[], &vec![0u32; max_cat + 1]),
            device_info,
            graph_flags: HashMap::new(),
            engram_ready_graphs: HashSet::new(),
            engram_ready_events: HashSet::new(),
            engram_ready_handles: HashMap::new(),
            logits_gather: None,
            launch_flags_receipt: "current",
            shadow_probe: None,
            default_instantiate_flags: 0x1,
        };
        let backend = MockBackend::new(funcs);

        let serial = build_graph_template_with_backend(&ctx, &backend, &g, "decode1")
            .unwrap_or_else(|e| panic!("serial build failed: {}", e.error));

        let parallel_results: Vec<PrebuiltGraphTemplate> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..4)
                .map(|_| {
                    let ctx_ref = &ctx;
                    let backend_ref = &backend;
                    let g_ref = &g;
                    scope.spawn(move || {
                        build_graph_template_with_backend(ctx_ref, backend_ref, g_ref, "decode1")
                            .unwrap_or_else(|e| panic!("worker build failed: {}", e.error))
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        let PrebuiltArtifact::Template(serial_built) = &serial.artifact else {
            panic!("expected serial template");
        };
        for tpl in parallel_results {
            let PrebuiltArtifact::Template(built) = &tpl.artifact else {
                panic!("expected parallel template");
            };
            assert_eq!(tpl.counts, serial.counts);
            assert_eq!(tpl.logs.nodes_added, serial.logs.nodes_added);
            assert_eq!(tpl.logs.attributes_applied, serial.logs.attributes_applied);
            assert_eq!(tpl.logs.logged_attr_ids, serial.logs.logged_attr_ids);
            assert_eq!(tpl.logs.edges_added, serial.logs.edges_added);
            assert_eq!(tpl.logs.dangling, serial.logs.dangling);
            assert_eq!(built.peer_bind, serial_built.peer_bind);
            assert_eq!(built.all_binds_built, serial_built.all_binds_built);
        }
    }

    #[test]
    fn parallel_builder_isolates_unresolved_nodes_and_guards_unloaded_logits_gather() {
        let rows = vec![
            test_catalog_row("m_present", "missing_fn", vec![8]),
            test_catalog_row("m_absent", "any_fn", vec![8]),
        ];
        let mut modules = HashMap::new();
        modules.insert("m_present".to_string(), 1u64);

        let ctx = ParallelGraphBuildContext {
            catalog: PreparedCatalog::from_parts(rows, modules, &[], &[], &[0, 0]),
            device_info: HashMap::new(),
            graph_flags: HashMap::new(),
            engram_ready_graphs: HashSet::new(),
            engram_ready_events: HashSet::new(),
            engram_ready_handles: HashMap::new(),
            logits_gather: Some(PreparedLogitsGather {
                buffers: Buffers {
                    target: logits_gather::Buffer::new([0x1000; logits_gather::WORLD], 0, 1 << 20),
                    draft: None,
                    repeat: None,
                },
                kernels: None,
                kernels_unloaded: true,
                devices: Vec::new(),
            }),
            launch_flags_receipt: "current",
            shadow_probe: None,
            default_instantiate_flags: 0x1,
        };
        // Unloaded logits-gather module skips decode/speculative candidates so
        // the main thread can load it lazily, while still building prefill/init
        // graphs in parallel.
        assert!(!ctx.can_build_name("decode1"));
        assert!(!ctx.can_build_name("packed-speculative1x8-drafts7-tokens2"));
        assert!(ctx.can_build_name("prefill4096"));
        assert!(ctx.can_build_name("packed-proposal1x8-drafts7"));
        assert!(ctx.can_build_name("packed-verify1x8-drafts7-tokens2"));

        let graph = Graph {
            records: vec![
                Record::Node(Node {
                    catalog: 0,
                    grid: [1, 1, 1],
                    block: [32, 1, 1],
                    shared: 0,
                    args: vec![vec![0; 8]],
                    slots: Vec::new(),
                }),
                Record::Node(Node {
                    catalog: 1,
                    grid: [1, 1, 1],
                    block: [32, 1, 1],
                    shared: 0,
                    args: vec![vec![0; 8]],
                    slots: Vec::new(),
                }),
            ],
        };
        let backend = MockBackend::new(HashMap::new());
        let err = match build_graph_template_with_backend(&ctx, &backend, &graph, "prefill512") {
            Ok(_) => panic!("expected unresolved error"),
            Err(e) => e,
        };
        assert!(err
            .error
            .to_string()
            .contains("2 records could not resolve a function"));
        assert_eq!(err.logs.unresolved, 2);
        // Only the missing function inside a loaded module emits a record warning
        // (matching `session/graph.rs:1393-1405, 1737-1743`).
        assert_eq!(err.logs.record_errs.len(), 1);
        assert!(err.records_elapsed.is_some());
        assert_eq!(*backend.destroyed.lock().unwrap(), vec![100]);
    }

    #[test]
    fn parallel_builder_supports_lane_attn_worker_instantiate_and_preinst_budget() {
        let mut args: Vec<Vec<u8>> = vec![vec![0u8; 8]; 21];
        args[10] = 0xDEAD_BEEFu64.to_le_bytes().to_vec();
        for (index, value) in [
            (11usize, 0u32),
            (12, 512),
            (13, 8),
            (14, 1),
            (15, 512),
            (16, 64),
            (17, 1.0f32.to_bits()),
            (18, 3),
            (19, 0),
            (20, 16384),
        ] {
            args[index] = value.to_le_bytes().to_vec();
        }
        let kinds: Vec<u32> = args.iter().map(|a| a.len() as u32).collect();
        let widths: Vec<usize> = args.iter().map(Vec::len).collect();

        let rows = vec![test_catalog_row("m0", "attn_paged_kernel", kinds)];
        let mut modules = HashMap::new();
        modules.insert("m0".to_string(), 1u64);
        let mut funcs = HashMap::new();
        funcs.insert(
            (1u64, "attn_paged_kernel".to_string()),
            (11u64, widths.clone()),
        );
        funcs.insert((1u64, "attn_prefill_kernel".to_string()), (77u64, widths));

        let mut graph_flags = HashMap::new();
        graph_flags.insert("prefill512".to_string(), Some(0x9));
        let ctx = ParallelGraphBuildContext {
            catalog: PreparedCatalog::from_parts(rows, modules, &[], &[], &[0]),
            device_info: HashMap::new(),
            graph_flags,
            engram_ready_graphs: HashSet::new(),
            engram_ready_events: HashSet::new(),
            engram_ready_handles: HashMap::new(),
            logits_gather: None,
            launch_flags_receipt: "current",
            shadow_probe: None,
            default_instantiate_flags: 0x1,
        };
        let graph = Graph {
            records: vec![Record::Node(Node {
                catalog: 0,
                grid: [8, 512, 1],
                block: [128, 1, 1],
                shared: 0,
                args: args.clone(),
                slots: Vec::new(),
            })],
        };
        let backend = MockBackend::new(funcs);

        // 1. Worker build with `lane_attn = true` + `instantiate = true`:
        // substitutes `attn_prefill_kernel` (func 77), nulls `args[10]`, raises
        // dynamic smem, instantiates with graph flags `0x9`, and destroys the
        // `CUgraph` template immediately on the worker thread.
        let res =
            build_graph_artifact_with_backend(&ctx, &backend, &graph, "prefill512", true, true)
                .unwrap_or_else(|e| panic!("worker lane_attn instantiate failed: {}", e.error));
        match res.artifact {
            PrebuiltArtifact::Instantiated { exec, .. } => assert_eq!(exec, 1000),
            PrebuiltArtifact::Template(_) => panic!("expected PrebuiltArtifact::Instantiated"),
        }
        assert_eq!(*backend.destroyed.lock().unwrap(), vec![100]);
        let ops = backend.ops.lock().unwrap().clone();
        let lane_kernel = ops.iter().find_map(|op| match op {
            RecordedOp::Kernel {
                func,
                grid,
                block,
                smem,
                arg_bytes,
                ..
            } => Some((*func, *grid, *block, *smem, arg_bytes.clone())),
            _ => None,
        });
        let (func, grid, block, smem, arg_bytes) = lane_kernel.expect("lane kernel recorded");
        assert_eq!(func, 77);
        assert_eq!(grid, [8, 64, 1]);
        assert_eq!(block, [256, 1, 1]);
        assert_eq!(smem, lane_prefill_smem(512) as u32);
        assert_eq!(arg_bytes[10], vec![0u8; 8]);
        assert!(ops.contains(&RecordedOp::Instantiate {
            graph: 100,
            flags: 0x9,
            exec: 1000,
        }));

        // Verify lane_funcs merges back cleanly into KernelMetaCacheInner.
        let mut cache: KernelMetaCacheInner<u64> = KernelMetaCacheInner::new(1);
        ctx.catalog.merge_into(&mut cache);
        assert_eq!(cache.snapshot_lane_funcs().get("m0"), Some(&Some(77)));

        // 2. Instantiation error destroys the template cleanly and propagates edges_elapsed.
        let mut fail_backend = MockBackend::new(backend.funcs.clone());
        fail_backend.fail_on_instantiate = true;
        let err = match build_graph_artifact_with_backend(
            &ctx,
            &fail_backend,
            &graph,
            "prefill512",
            false,
            true,
        ) {
            Ok(_) => panic!("expected instantiate failure"),
            Err(e) => e,
        };
        assert!(err.records_elapsed.is_some());
        assert!(err.edges_elapsed.is_some());
        assert_eq!(*fail_backend.destroyed.lock().unwrap(), vec![100]);

        // 3. `PreinstBudget` enforces the 512 MiB safety cushion and rebases cleanly.
        let margin = 1u64 << 30;
        let budget =
            PreinstBudget::new(margin + PREINST_SAFETY_HEADROOM_BYTES + (64 << 20), margin);
        assert!(budget.try_reserve(32 << 20));
        assert!(budget.try_reserve(32 << 20));
        assert!(!budget.try_reserve(1));
        budget.rebase(margin + PREINST_SAFETY_HEADROOM_BYTES + (16 << 20), margin);
        assert!(budget.try_reserve(16 << 20));
        assert!(!budget.try_reserve(1));
        assert!(budget.can_fit_template(PREINST_SAFETY_HEADROOM_BYTES + (16 << 20)));
        assert!(!budget.can_fit_template(PREINST_SAFETY_HEADROOM_BYTES + (16 << 20) + 1));
        budget.rebase(margin + (4 << 20), margin);
        assert!(!budget.try_reserve(1));
        assert!(budget.can_fit_template(4 << 20));
        assert!(!budget.can_fit_template((4 << 20) + 1));
        budget.rebase(margin, margin);
        assert!(!budget.can_fit_template(4 << 10));
    }

    #[test]
    fn compact_builder_matches_full_builder_recorded_ops_bit_for_bit() {
        // 1. Mixed records: normal + hi-smem nodes, low & overflow (>63) slots,
        //    local + peer binds, memset, honored + unhonored Engram event waits,
        //    SHADOW meta + ordinary meta, canonical + dangling edges.
        let mut memset_inner = Vec::new();
        let mut dst_ep = Vec::new();
        ember_core::pb::put_bytes(&mut dst_ep, 1, b"dst_dev");
        ember_core::pb::put_u64(&mut dst_ep, 2, 32);
        ember_core::pb::put_bytes(&mut memset_inner, 1, &dst_ep);
        ember_core::pb::put_u64(&mut memset_inner, 2, 64);
        ember_core::pb::put_u64(&mut memset_inner, 3, 0x55);
        ember_core::pb::put_u64(&mut memset_inner, 4, 4);
        ember_core::pb::put_u64(&mut memset_inner, 5, 16);
        ember_core::pb::put_u64(&mut memset_inner, 6, 1);
        let mut memset_raw = Vec::new();
        ember_core::pb::put_bytes(&mut memset_raw, 2, &memset_inner);

        let mk_ew = |name: &str| {
            let mut inner = Vec::new();
            ember_core::pb::put_bytes(&mut inner, 1, name.as_bytes());
            let mut raw = Vec::new();
            ember_core::pb::put_bytes(&mut raw, 5, &inner);
            EventWait {
                event: name.into(),
                raw,
            }
        };

        let mut lane_args: Vec<Vec<u8>> = vec![vec![0u8; 8]; 21];
        lane_args[10] = 0xCAFE_BABEu64.to_le_bytes().to_vec();
        for (index, value) in [
            (11usize, 0u32),
            (12, 512),
            (13, 8),
            (14, 1),
            (15, 512),
            (16, 64),
            (17, 1.0f32.to_bits()),
            (18, 3),
            (19, 0),
            (20, 16384),
        ] {
            lane_args[index] = value.to_le_bytes().to_vec();
        }
        let lane_kinds: Vec<u32> = lane_args.iter().map(|a| a.len() as u32).collect();
        let lane_widths: Vec<usize> = lane_args.iter().map(Vec::len).collect();

        let rows = vec![
            test_catalog_row("m0", "kern_a", vec![8, 4, 128]),
            test_catalog_row("m0", "kern_hi_smem", vec![8]),
            test_catalog_row("m0", "attn_paged_kernel", lane_kinds),
        ];
        let mut modules = HashMap::new();
        modules.insert("m0".to_string(), 1u64);
        let mut funcs = HashMap::new();
        funcs.insert((1u64, "kern_a".to_string()), (11u64, vec![8, 4, 128]));
        funcs.insert((1u64, "kern_hi_smem".to_string()), (22u64, vec![8]));
        funcs.insert(
            (1u64, "attn_paged_kernel".to_string()),
            (33u64, lane_widths.clone()),
        );
        funcs.insert(
            (1u64, "attn_prefill_kernel".to_string()),
            (77u64, lane_widths),
        );

        let mut device_info = HashMap::new();
        device_info.insert("src_dev".to_string(), (0x1000_0000u64, false));
        device_info.insert("dst_dev".to_string(), (0x2000_0000u64, false));
        device_info.insert("peer_dev".to_string(), (0x3000_0000u64, true));

        let mut engram_ready_graphs = HashSet::new();
        engram_ready_graphs.insert("prefill512".to_string());
        let mut engram_ready_events = HashSet::new();
        engram_ready_events.insert("engram_ready".to_string());
        let mut engram_ready_handles = HashMap::new();
        engram_ready_handles.insert("engram_ready".to_string(), 0xEE01u64);

        let mut graph_flags = HashMap::new();
        graph_flags.insert("prefill512".to_string(), Some(0x9));

        let mk_ctx = |with_logits_gather: bool| ParallelGraphBuildContext {
            catalog: PreparedCatalog::from_parts(rows.clone(), modules.clone(), &[], &[], &[0]),
            device_info: device_info.clone(),
            graph_flags: graph_flags.clone(),
            engram_ready_graphs: engram_ready_graphs.clone(),
            engram_ready_events: engram_ready_events.clone(),
            engram_ready_handles: engram_ready_handles.clone(),
            logits_gather: with_logits_gather.then(|| PreparedLogitsGather {
                buffers: logits_gather::Buffers {
                    target: logits_gather::Buffer::new([0x1000; logits_gather::WORLD], 0, 1 << 20),
                    draft: None,
                    repeat: None,
                },
                kernels: None,
                kernels_unloaded: false,
                devices: Vec::new(),
            }),
            launch_flags_receipt: "current",
            shadow_probe: None,
            default_instantiate_flags: 0x1,
        };

        let blob = Graph {
            records: vec![
                Record::Node(Node {
                    catalog: 0,
                    grid: [4, 2, 1],
                    block: [128, 1, 1],
                    shared: 0,
                    args: vec![
                        0x8000_1000u64.to_le_bytes().to_vec(),
                        42u32.to_le_bytes().to_vec(),
                        vec![0x3c; 128],
                    ],
                    slots: vec![
                        Slot {
                            index: 2,
                            blob: vec![0xaa; 64],
                        },
                        Slot {
                            index: 68,
                            blob: vec![0xbb; 16],
                        },
                    ],
                }),
                Record::Node(Node {
                    catalog: 1,
                    grid: [2, 1, 1],
                    block: [64, 1, 1],
                    shared: 65536,
                    args: vec![0x8000_2000u64.to_le_bytes().to_vec()],
                    slots: Vec::new(),
                }),
                Record::Node(Node {
                    catalog: 2,
                    grid: [8, 512, 1],
                    block: [128, 1, 1],
                    shared: 0,
                    args: lane_args,
                    slots: Vec::new(),
                }),
                Record::Bind(Bind {
                    src: "src_dev".into(),
                    src_offset: 16,
                    dst: "dst_dev".into(),
                    dst_offset: 64,
                    size: 256,
                }),
                Record::Bind(Bind {
                    src: "peer_dev".into(),
                    src_offset: 0,
                    dst: "dst_dev".into(),
                    dst_offset: 512,
                    size: 128,
                }),
                Record::Memset(Memset {
                    dst: "dst_dev".into(),
                    dst_offset: 32,
                    pitch: 64,
                    value: 0x55,
                    element_size: 4,
                    width: 16,
                    height: 1,
                    raw: memset_raw,
                }),
                Record::EventWait(mk_ew("engram_ready")),
                Record::EventWait(mk_ew("unknown_ev")),
                Record::Meta(Graph::SHADOW.to_vec()),
                Record::Meta(vec![0x78, 0x01]),
                Record::Edge(Edge {
                    from: 0,
                    to: 1,
                    tag: [1; 8],
                }),
                Record::Edge(Edge {
                    from: 1,
                    to: 2,
                    tag: [2; 8],
                }),
                Record::Edge(Edge {
                    from: 99,
                    to: 100,
                    tag: [3; 8],
                }),
            ],
        }
        .encode();
        let full_graph = Graph::parse(&blob).expect("parse full");
        let compact_graph = CompactGraph::parse(&blob).expect("parse compact");

        let assert_logs_eq = |a: &PrebuiltGraphLogs, b: &PrebuiltGraphLogs, label: &str| {
            assert_eq!(a.gather_route, b.gather_route, "gather_route: {label}");
            assert_eq!(a.gather_warns, b.gather_warns, "gather_warns: {label}");
            assert_eq!(a.gather_claims, b.gather_claims, "gather_claims: {label}");
            assert_eq!(a.nb, b.nb, "nb: {label}");
            assert_eq!(a.nm, b.nm, "nm: {label}");
            assert_eq!(a.ne, b.ne, "ne: {label}");
            assert_eq!(a.nodes_added, b.nodes_added, "nodes_added: {label}");
            assert_eq!(a.unresolved, b.unresolved, "unresolved: {label}");
            assert_eq!(
                a.attributes_applied, b.attributes_applied,
                "attributes_applied: {label}"
            );
            assert_eq!(
                a.logged_attr_ids, b.logged_attr_ids,
                "logged_attr_ids: {label}"
            );
            assert_eq!(a.edges_added, b.edges_added, "edges_added: {label}");
            assert_eq!(a.dangling, b.dangling, "dangling: {label}");
            assert_eq!(a.record_errs, b.record_errs, "record_errs: {label}");
            assert_eq!(a.record_outs, b.record_outs, "record_outs: {label}");
        };

        for (label, name, lane_attn, instantiate, with_lg) in [
            ("template_plain", "prefill512", false, false, false),
            ("lane_instantiate", "prefill512", true, true, false),
            ("unselected_with_lg", "prefill512", true, false, true),
            ("selected_decode_lg", "decode1", false, false, true),
        ] {
            let ctx_ref = mk_ctx(with_lg);
            let ctx_cmp = mk_ctx(with_lg);
            let backend_ref = MockBackend::new(funcs.clone());
            let backend_cmp = MockBackend::new(funcs.clone());

            let res_ref = build_graph_artifact_with_backend(
                &ctx_ref,
                &backend_ref,
                &full_graph,
                name,
                lane_attn,
                instantiate,
            )
            .unwrap_or_else(|e| panic!("full {label} failed: {}", e.error));
            let res_cmp = build_compact_graph_artifact_with_backend(
                &ctx_cmp,
                &backend_cmp,
                &compact_graph,
                name,
                lane_attn,
                instantiate,
            )
            .unwrap_or_else(|e| panic!("compact {label} failed: {}", e.error));

            assert_eq!(res_cmp.counts, res_ref.counts, "counts: {label}");
            assert_logs_eq(&res_cmp.logs, &res_ref.logs, label);
            assert_eq!(
                *backend_cmp.ops.lock().unwrap(),
                *backend_ref.ops.lock().unwrap(),
                "ops mismatch: {label}"
            );
            assert_eq!(
                *backend_cmp.smem_calls.lock().unwrap(),
                *backend_ref.smem_calls.lock().unwrap(),
                "smem_calls mismatch: {label}"
            );
            assert_eq!(
                *backend_cmp.destroyed.lock().unwrap(),
                *backend_ref.destroyed.lock().unwrap(),
                "destroyed mismatch: {label}"
            );
            match (&res_cmp.artifact, &res_ref.artifact) {
                (PrebuiltArtifact::Template(a), PrebuiltArtifact::Template(b)) => {
                    assert_eq!(a.graph, b.graph, "template graph: {label}");
                    assert_eq!(a.name, b.name, "template name: {label}");
                    assert_eq!(a.peer_bind, b.peer_bind, "peer_bind: {label}");
                    assert_eq!(
                        a.all_binds_built, b.all_binds_built,
                        "all_binds_built: {label}"
                    );
                    assert_eq!(a.flags, b.flags, "flags: {label}");
                }
                (
                    PrebuiltArtifact::Instantiated {
                        exec: e_a,
                        name: n_a,
                        peer_bind: p_a,
                        all_binds_built: ab_a,
                        ..
                    },
                    PrebuiltArtifact::Instantiated {
                        exec: e_b,
                        name: n_b,
                        peer_bind: p_b,
                        all_binds_built: ab_b,
                        ..
                    },
                ) => {
                    assert_eq!(e_a, e_b, "exec: {label}");
                    assert_eq!(n_a, n_b, "name: {label}");
                    assert_eq!(p_a, p_b, "peer_bind: {label}");
                    assert_eq!(ab_a, ab_b, "all_binds_built: {label}");
                }
                _ => panic!("artifact variant mismatch: {label}"),
            }
        }

        // Error-path parity: instantiate failure destroys template and preserves elapsed markers.
        let ctx_ref = mk_ctx(false);
        let ctx_cmp = mk_ctx(false);
        let mut fail_ref = MockBackend::new(funcs.clone());
        let mut fail_cmp = MockBackend::new(funcs);
        fail_ref.fail_on_instantiate = true;
        fail_cmp.fail_on_instantiate = true;
        let err_ref = build_graph_artifact_with_backend(
            &ctx_ref,
            &fail_ref,
            &full_graph,
            "prefill512",
            false,
            true,
        )
        .err()
        .expect("ref instantiate err");
        let err_cmp = build_compact_graph_artifact_with_backend(
            &ctx_cmp,
            &fail_cmp,
            &compact_graph,
            "prefill512",
            false,
            true,
        )
        .err()
        .expect("compact instantiate err");
        assert_eq!(err_cmp.error.to_string(), err_ref.error.to_string());
        assert_logs_eq(&err_cmp.logs, &err_ref.logs, "instantiate_err");
        assert_eq!(
            err_cmp.records_elapsed.is_some(),
            err_ref.records_elapsed.is_some()
        );
        assert_eq!(
            err_cmp.edges_elapsed.is_some(),
            err_ref.edges_elapsed.is_some()
        );
        assert_eq!(
            *fail_cmp.destroyed.lock().unwrap(),
            *fail_ref.destroyed.lock().unwrap()
        );
    }

    struct ChecksumBackend {
        funcs: HashMap<(u64, String), (u64, Vec<usize>)>,
        next_graph: std::sync::atomic::AtomicU64,
        next_node: std::sync::atomic::AtomicU64,
        checksum: std::sync::atomic::AtomicU64,
    }
    impl ChecksumBackend {
        fn new(funcs: HashMap<(u64, String), (u64, Vec<usize>)>) -> Self {
            Self {
                funcs,
                next_graph: std::sync::atomic::AtomicU64::new(1),
                next_node: std::sync::atomic::AtomicU64::new(1),
                checksum: std::sync::atomic::AtomicU64::new(0),
            }
        }
        #[inline(always)]
        fn mix(&self, v: u64) {
            self.checksum
                .fetch_add(v.wrapping_mul(0x9E37_79B9_7F4A_7C15), Ordering::Relaxed);
        }
        fn take_checksum(&self) -> u64 {
            self.checksum.swap(0, Ordering::Relaxed)
        }
    }
    impl GraphBuildBackend for ChecksumBackend {
        type Module = u64;
        type Function = u64;

        fn function(&self, module: &u64, name: &str) -> Result<u64> {
            self.funcs
                .get(&(*module, name.to_string()))
                .map(|(f, _)| *f)
                .ok_or_else(|| anyhow::anyhow!("missing {name}"))
        }
        fn func_param_info(&self, f: &u64, index: usize) -> Result<Option<(usize, usize)>> {
            let w = self
                .funcs
                .values()
                .find(|(id, _)| id == f)
                .map(|(_, w)| w)
                .ok_or_else(|| anyhow::anyhow!("unknown {f}"))?;
            Ok(w.get(index).map(|&sz| (index * 8, sz)))
        }
        fn parameter_widths_uncached(&self, f: &u64) -> Result<Arc<[usize]>> {
            let w = self
                .funcs
                .values()
                .find(|(id, _)| id == f)
                .map(|(_, w)| w.clone())
                .ok_or_else(|| anyhow::anyhow!("unknown {f}"))?;
            Ok(w.into())
        }
        fn set_max_dynamic_smem(&self, f: &u64, bytes: u32) -> Result<()> {
            self.mix(*f ^ u64::from(bytes));
            Ok(())
        }
        fn graph_create(&self) -> Result<u64> {
            Ok(self.next_graph.fetch_add(1, Ordering::Relaxed))
        }
        fn graph_add_kernel_ref(
            &self,
            _graph: u64,
            _deps: &[u64],
            func: &u64,
            grid: [u32; 3],
            block: [u32; 3],
            smem: u32,
            args: ember_cuda::AlignedArgRef<'_>,
            widths: &[usize],
        ) -> Result<u64> {
            let mut h = *func
                ^ (u64::from(grid[0]) << 1)
                ^ (u64::from(block[0]) << 17)
                ^ (u64::from(smem) << 33)
                ^ (widths.len() as u64);
            args.with_pointers(|ptrs| {
                for (&ptr, len) in ptrs.iter().zip(args.lengths()) {
                    // SAFETY: `AlignedArgRef` guarantees `len` initialized bytes at `ptr`.
                    let bytes = unsafe { std::slice::from_raw_parts(ptr.cast::<u8>(), len) };
                    let first = bytes.first().copied().unwrap_or(0) as u64;
                    let last = bytes.last().copied().unwrap_or(0) as u64;
                    h = h.rotate_left(7) ^ ((len as u64) << 16) ^ (first << 8) ^ last;
                }
            });
            self.mix(h);
            Ok(self.next_node.fetch_add(1, Ordering::Relaxed))
        }
        fn graph_set_kernel_attribute(&self, _node: u64, id: u64, value: &[u8]) -> Result<()> {
            self.mix(id ^ (value.len() as u64) ^ u64::from(value.first().copied().unwrap_or(0)));
            Ok(())
        }
        fn graph_add_memcpy(
            &self,
            _graph: u64,
            _deps: &[u64],
            dst: u64,
            src: u64,
            len: u64,
        ) -> Result<u64> {
            self.mix(dst ^ src.rotate_left(13) ^ len);
            Ok(self.next_node.fetch_add(1, Ordering::Relaxed))
        }
        fn graph_add_memset(
            &self,
            _graph: u64,
            _deps: &[u64],
            dst: u64,
            params: ember_cuda::MemsetParams,
        ) -> Result<u64> {
            self.mix(dst ^ u64::from(params.value) ^ params.width);
            Ok(self.next_node.fetch_add(1, Ordering::Relaxed))
        }
        fn graph_add_empty(&self, _graph: u64, _deps: &[u64]) -> Result<u64> {
            self.mix(0xE117);
            Ok(self.next_node.fetch_add(1, Ordering::Relaxed))
        }
        fn graph_add_event_wait(&self, _graph: u64, _deps: &[u64], event: u64) -> Result<u64> {
            self.mix(event);
            Ok(self.next_node.fetch_add(1, Ordering::Relaxed))
        }
        fn graph_add_dependency(&self, _graph: u64, from: u64, to: u64) -> Result<()> {
            self.mix(from ^ to.rotate_left(5));
            Ok(())
        }
        fn graph_add_dependencies(&self, _graph: u64, from: &[u64], to: &[u64]) -> Result<()> {
            self.mix((from.len() as u64) ^ ((to.len() as u64) << 24));
            Ok(())
        }
        fn graph_instantiate_with_flags(&self, graph: u64, flags: u64) -> Result<u64> {
            self.mix(graph ^ flags);
            Ok(graph + 10_000)
        }
        fn graph_destroy(&self, _graph: u64) -> Result<()> {
            Ok(())
        }
    }

    #[test]
    #[ignore = "paired A/B benchmark: run with --release -- --ignored --nocapture"]
    fn bench_compact_graph_lower_and_build_ab() {
        use ember_core::manifest::CudaContext;
        use ember_core::rank::schedule::RankSchedule;
        use ember_core::rank::{LowerContext, LowerPlan, RankGraph};
        use ember_core::{Device, Directory, Footer, GraphRow, Memory, Reservation};

        // Synthesize a DSV4.1-Flash-scale graph: 10,700 nodes x 14 args
        // (8x8B VAs, 5x4B scalars, 1x128B TMA) + 2,400 slots + 16 binds +
        // 8 memsets + 22,000 edges.
        const N_NODES: usize = 10_700;
        const N_EDGES: usize = 22_000;
        const N_KERNELS: usize = 128;

        let arg_kinds: Vec<u32> = vec![8, 8, 8, 8, 8, 8, 8, 8, 4, 4, 4, 4, 4, 128];
        let arg_widths: Vec<usize> = arg_kinds.iter().map(|&k| k as usize).collect();

        let rows: Vec<CatalogRow> = (0..N_KERNELS)
            .map(|k| test_catalog_row("m0", &format!("k_{k}"), arg_kinds.clone()))
            .collect();
        let mut modules = HashMap::new();
        modules.insert("m0".to_string(), 1u64);
        let mut funcs = HashMap::new();
        for k in 0..N_KERNELS {
            funcs.insert(
                (1u64, format!("k_{k}")),
                ((k + 1) as u64, arg_widths.clone()),
            );
        }

        let mut records: Vec<Record> = Vec::with_capacity(N_NODES + N_EDGES + 32);
        for i in 0..N_NODES {
            let mut args = Vec::with_capacity(14);
            for a in 0..8 {
                let va = 0x8_0000_0000u64 + ((i as u64 * 8 + a as u64) & 0xFFFFF) * 16;
                args.push(va.to_le_bytes().to_vec());
            }
            for a in 0..5 {
                let scalar = ((i * 7 + a) as u32).to_le_bytes();
                args.push(scalar.to_vec());
            }
            let mut tma = vec![0u8; 128];
            tma[0] = (i & 0xFF) as u8;
            tma[127] = ((i >> 8) & 0xFF) as u8;
            args.push(tma);
            let slots = if i % 4 == 0 && i < 9600 {
                vec![Slot {
                    index: 3,
                    blob: vec![(i & 0xFF) as u8; 64],
                }]
            } else {
                Vec::new()
            };
            records.push(Record::Node(Node {
                catalog: (i % N_KERNELS) as u64,
                grid: [16, (i % 64 + 1) as u64, 1],
                block: [128, 1, 1],
                shared: if i % 32 == 0 { 65536 } else { 0 },
                args,
                slots,
            }));
        }
        for b in 0..16u64 {
            records.push(Record::Bind(Bind {
                src: "weights".into(),
                src_offset: b * 256,
                dst: "scratch".into(),
                dst_offset: b * 256,
                size: 256,
            }));
        }
        for e in 0..N_EDGES {
            let from = (e % (N_NODES - 1)) as u64;
            let to = from + 1;
            records.push(Record::Edge(Edge {
                from,
                to,
                tag: [(e & 0xFF) as u8; 8],
            }));
        }
        let synth = Graph { records };
        let (n_nodes, n_edges, n_binds, n_metas) = synth.counts();
        let blob = synth.encode();
        eprintln!(
            "DSV4.1-scale synthetic graph: {:.2} MiB, {} nodes, {} args, {} edges",
            blob.len() as f64 / (1024.0 * 1024.0),
            n_nodes,
            n_nodes * 14,
            n_edges
        );

        let target = Directory {
            magic: Vec::new(),
            reservations: vec![Reservation {
                base: 0x8_0000_0000,
                size: 0x2_0000_0000,
            }],
            scheduler: None,
            context: CudaContext::default(),
            devices: vec![
                Device {
                    name: "weights".into(),
                    size: 0x1_0000_0000,
                    size2: 0,
                    storage: String::new(),
                    extents: Vec::new(),
                    va: 0x8_0000_0000,
                    memory: Memory::Device,
                    relocations: 0,
                },
                Device {
                    name: "scratch".into(),
                    size: 0x1_0000_0000,
                    size2: 0,
                    storage: String::new(),
                    extents: Vec::new(),
                    va: 0x9_0000_0000,
                    memory: Memory::Device,
                    relocations: 0,
                },
            ],
            modules: Vec::new(),
            catalog: rows.clone(),
            graphs: Vec::new(),
            files: Vec::new(),
            table3: Vec::new(),
            table4: Vec::new(),
            footer: Footer {
                total: 0,
                hash: [0u8; 32],
                external: 0,
            },
            reservations_sha: String::new(),
        };
        let rank0 = Directory {
            magic: Vec::new(),
            reservations: Vec::new(),
            scheduler: None,
            context: CudaContext::default(),
            devices: Vec::new(),
            modules: Vec::new(),
            catalog: Vec::new(),
            graphs: Vec::new(),
            files: Vec::new(),
            table3: Vec::new(),
            table4: Vec::new(),
            footer: Footer {
                total: 0,
                hash: [0u8; 32],
                external: 0,
            },
            reservations_sha: String::new(),
        };
        let schedule = RankSchedule {
            rank: 1,
            steps: Vec::new(),
        };
        let lower_ctx = LowerContext::new(1, &target, &rank0, &schedule, &[]);
        let lower_plan = LowerPlan::new(&lower_ctx).expect("lower plan");

        let rg = RankGraph {
            rank: 1,
            name: "prefill4096".into(),
            row: GraphRow {
                name: "prefill4096".into(),
                kind: 0,
                flags: None,
                file: "prefill4096.bin".into(),
                non_edge_records: (n_nodes + n_binds + n_metas) as u64,
                edge_records: n_edges as u64,
                kernel_ids: Vec::new(),
            },
            binding: None,
            bytes: blob,
        };

        let mut device_info = HashMap::new();
        device_info.insert("weights".to_string(), (0x8_0000_0000u64, false));
        device_info.insert("scratch".to_string(), (0x9_0000_0000u64, false));
        let build_ctx = ParallelGraphBuildContext {
            catalog: PreparedCatalog::from_parts(rows, modules, &[], &[], &[0]),
            device_info,
            graph_flags: HashMap::new(),
            engram_ready_graphs: HashSet::new(),
            engram_ready_events: HashSet::new(),
            engram_ready_handles: HashMap::new(),
            logits_gather: None,
            launch_flags_receipt: "current",
            shadow_probe: None,
            default_instantiate_flags: 0x1,
        };
        let backend = ChecksumBackend::new(funcs);

        // Warmup once to populate `PreparedCatalog` caches (function handles &
        // dynamic smem watermarks) before asserting bit-exact parity.
        {
            let warm = lower_plan.lower_with_workers(&rg, 1).expect("warm lower");
            let _ = build_graph_artifact_with_backend(
                &build_ctx,
                &backend,
                &warm.graph,
                "prefill4096",
                false,
                false,
            )
            .unwrap_or_else(|e| panic!("warm build: {}", e.error));
            let _ = backend.take_checksum();
        }

        // Exact parity proof (audit + counts + build checksum across all 149,800 args).
        let base_lowered = lower_plan.lower_with_workers(&rg, 1).expect("base lower");
        let base_tpl = build_graph_artifact_with_backend(
            &build_ctx,
            &backend,
            &base_lowered.graph,
            "prefill4096",
            false,
            false,
        )
        .unwrap_or_else(|e| panic!("base build: {}", e.error));
        let base_ck = backend.take_checksum();
        let base_audit = base_lowered.own_audit.clone();
        drop(base_lowered);

        let opt_lowered = lower_plan.lower_compact(&rg).expect("compact lower");
        let opt_tpl = build_compact_graph_artifact_with_backend(
            &build_ctx,
            &backend,
            &opt_lowered.graph,
            "prefill4096",
            false,
            false,
        )
        .unwrap_or_else(|e| panic!("compact build: {}", e.error));
        let opt_ck = backend.take_checksum();
        assert_eq!(opt_lowered.own_audit, base_audit, "audit mismatch");
        assert_eq!(opt_tpl.counts, base_tpl.counts, "counts mismatch");
        assert_eq!(opt_ck, base_ck, "build checksum mismatch");
        drop(opt_lowered);

        // 5-round interleaved single-graph A/B (lower_with_workers(1) + full build + drop
        // vs lower_compact + compact build + drop), plus per-phase breakdown.
        let mut s_base_ms = Vec::new();
        let mut s_opt_ms = Vec::new();
        let mut s_base_lower_ms = Vec::new();
        let mut s_opt_lower_ms = Vec::new();
        for round in 0..5 {
            let run_base = || {
                let t0 = Instant::now();
                let lg = lower_plan.lower_with_workers(&rg, 1).unwrap();
                let t_low = t0.elapsed().as_secs_f64() * 1e3;
                let _ = build_graph_artifact_with_backend(
                    &build_ctx,
                    &backend,
                    &lg.graph,
                    "prefill4096",
                    false,
                    false,
                )
                .unwrap_or_else(|e| panic!("base build failed: {}", e.error));
                drop(lg);
                assert_eq!(backend.take_checksum(), base_ck);
                (t_low, t0.elapsed().as_secs_f64() * 1e3)
            };
            let run_opt = || {
                let t0 = Instant::now();
                let lg = lower_plan.lower_compact(&rg).unwrap();
                let t_low = t0.elapsed().as_secs_f64() * 1e3;
                let _ = build_compact_graph_artifact_with_backend(
                    &build_ctx,
                    &backend,
                    &lg.graph,
                    "prefill4096",
                    false,
                    false,
                )
                .unwrap_or_else(|e| panic!("compact build failed: {}", e.error));
                drop(lg);
                assert_eq!(backend.take_checksum(), base_ck);
                (t_low, t0.elapsed().as_secs_f64() * 1e3)
            };
            let ((bl, b), (ol, o)) = if round % 2 == 0 {
                (run_base(), run_opt())
            } else {
                let o = run_opt();
                let b = run_base();
                (b, o)
            };
            s_base_lower_ms.push(bl);
            s_opt_lower_ms.push(ol);
            s_base_ms.push(b);
            s_opt_ms.push(o);
        }
        s_base_lower_ms.sort_by(f64::total_cmp);
        s_opt_lower_ms.sort_by(f64::total_cmp);
        s_base_ms.sort_by(f64::total_cmp);
        s_opt_ms.sort_by(f64::total_cmp);
        eprintln!(
            "1-graph lower-only (5 rounds): old_1t median={:.2}ms vs compact median={:.2}ms ({:.2}x)",
            s_base_lower_ms[2],
            s_opt_lower_ms[2],
            s_base_lower_ms[2] / s_opt_lower_ms[2]
        );
        eprintln!(
            "1-graph lower+build+drop (5 rounds): old_1t median={:.2}ms vs compact median={:.2}ms ({:.2}x)",
            s_base_ms[2],
            s_opt_ms[2],
            s_base_ms[2] / s_opt_ms[2]
        );

        // 5-round interleaved 4-worker concurrent streaming A/B
        // (old `plan.lower(&rg)` nested-threads + full build + drop vs
        //  new `plan.lower_compact(&rg)` + compact build + drop).
        let mut p_base_ms = Vec::new();
        let mut p_opt_ms = Vec::new();
        for round in 0..5 {
            let run_base_4w = || {
                let t0 = Instant::now();
                std::thread::scope(|sc| {
                    for _ in 0..4 {
                        sc.spawn(|| {
                            let lg = lower_plan.lower(&rg).unwrap();
                            let _ = build_graph_artifact_with_backend(
                                &build_ctx,
                                &backend,
                                &lg.graph,
                                "prefill4096",
                                false,
                                false,
                            )
                            .unwrap_or_else(|e| panic!("base 4w build failed: {}", e.error));
                            drop(lg);
                        });
                    }
                });
                let _ = backend.take_checksum();
                t0.elapsed().as_secs_f64() * 1e3
            };
            let run_opt_4w = || {
                let t0 = Instant::now();
                std::thread::scope(|sc| {
                    for _ in 0..4 {
                        sc.spawn(|| {
                            let lg = lower_plan.lower_compact(&rg).unwrap();
                            let _ = build_compact_graph_artifact_with_backend(
                                &build_ctx,
                                &backend,
                                &lg.graph,
                                "prefill4096",
                                false,
                                false,
                            )
                            .unwrap_or_else(|e| panic!("compact 4w build failed: {}", e.error));
                            drop(lg);
                        });
                    }
                });
                let _ = backend.take_checksum();
                t0.elapsed().as_secs_f64() * 1e3
            };
            let (b, o) = if round % 2 == 0 {
                (run_base_4w(), run_opt_4w())
            } else {
                let o = run_opt_4w();
                let b = run_base_4w();
                (b, o)
            };
            p_base_ms.push(b);
            p_opt_ms.push(o);
        }
        p_base_ms.sort_by(f64::total_cmp);
        p_opt_ms.sort_by(f64::total_cmp);
        eprintln!(
            "4-worker concurrent boot-stream (4 graphs, 5 rounds): old_nested median={:.2}ms vs compact median={:.2}ms ({:.2}x)",
            p_base_ms[2],
            p_opt_ms[2],
            p_base_ms[2] / p_opt_ms[2]
        );
    }

    #[test]
    fn compact_build_matches_full_build_with_tp4_logits_gather_dense_and_speculative() {
        let target_out = 0x0001_0000_0000u64;
        let draft_out = 0x0002_0000_0000u64;
        let other_va = 0x0003_0000_0000u64;
        let mut gather_kinds = vec![8u32; 34];
        gather_kinds.extend([4u32; 4]);
        let gather_widths: Vec<usize> = gather_kinds.iter().map(|&k| k as usize).collect();
        let rows = vec![
            test_catalog_row("m0", "AllGatherHeadsLaunch", gather_kinds),
            test_catalog_row("m0", "sampler_consume", vec![8, 8]),
            test_catalog_row("m0", "plain_op", vec![8]),
        ];
        let mut modules = HashMap::new();
        modules.insert("m0".to_string(), 1u64);
        let mut funcs = HashMap::new();
        funcs.insert(
            (1u64, "AllGatherHeadsLaunch".to_string()),
            (10u64, gather_widths),
        );
        funcs.insert((1u64, "sampler_consume".to_string()), (20u64, vec![8, 8]));
        funcs.insert((1u64, "plain_op".to_string()), (30u64, vec![8]));

        let mut device_info = HashMap::new();
        device_info.insert("logits_dev".to_string(), (target_out, false));
        device_info.insert("draft_dev".to_string(), (draft_out, false));
        device_info.insert("other_dev".to_string(), (other_va, true));
        let devices = vec![
            ("logits_dev".to_string(), target_out),
            ("draft_dev".to_string(), draft_out),
            ("other_dev".to_string(), other_va),
        ];

        let mk_ctx = || ParallelGraphBuildContext {
            catalog: PreparedCatalog::from_parts(rows.clone(), modules.clone(), &[], &[], &[0]),
            device_info: device_info.clone(),
            graph_flags: HashMap::new(),
            engram_ready_graphs: HashSet::new(),
            engram_ready_events: HashSet::new(),
            engram_ready_handles: HashMap::new(),
            logits_gather: Some(PreparedLogitsGather {
                buffers: logits_gather::Buffers {
                    target: logits_gather::Buffer::new(
                        [
                            0x10_0000_0000,
                            0x20_0000_0000,
                            0x30_0000_0000,
                            0x40_0000_0000,
                        ],
                        1,
                        logits_gather::MAX_BYTES,
                    ),
                    draft: Some(logits_gather::Buffer::new(
                        [
                            0x50_0000_0000,
                            0x60_0000_0000,
                            0x70_0000_0000,
                            0x80_0000_0000,
                        ],
                        1,
                        logits_gather::DRAFT_BYTES,
                    )),
                    repeat: None,
                },
                kernels: Some(PreparedGatherKernels {
                    dst: 901u64,
                    dst_widths: Arc::from([8usize, 8, 4, 4, 4]),
                    rendezvous: 902u64,
                    rendezvous_widths: Arc::from([8usize, 8, 8, 8, 4]),
                }),
                kernels_unloaded: false,
                devices: devices.clone(),
            }),
            launch_flags_receipt: "current",
            shadow_probe: None,
            default_instantiate_flags: 0,
        };

        let make_gather = |src: u64, out: u64, batch: u32, heads: u32, packs: u32| {
            let mut args = Vec::with_capacity(38);
            args.push(src.to_le_bytes().to_vec());
            args.push(out.to_le_bytes().to_vec());
            for k in 0..32u64 {
                args.push((0x9000_0000u64 + k * 64).to_le_bytes().to_vec());
            }
            args.push(batch.to_le_bytes().to_vec());
            args.push(heads.to_le_bytes().to_vec());
            args.push(packs.to_le_bytes().to_vec());
            args.push(16u32.to_le_bytes().to_vec());
            Record::Node(Node {
                catalog: 0,
                grid: [16, 1, 1],
                block: [256, 1, 1],
                shared: 0,
                args,
                slots: Vec::new(),
            })
        };
        let make_consumer = |a: u64, b: u64| {
            Record::Node(Node {
                catalog: 1,
                grid: [1, 1, 1],
                block: [128, 1, 1],
                shared: 0,
                args: vec![a.to_le_bytes().to_vec(), b.to_le_bytes().to_vec()],
                slots: Vec::new(),
            })
        };
        let make_plain = |a: u64| {
            Record::Node(Node {
                catalog: 2,
                grid: [1, 1, 1],
                block: [64, 1, 1],
                shared: 0,
                args: vec![a.to_le_bytes().to_vec()],
                slots: Vec::new(),
            })
        };

        let shard = u64::from(logits_gather::EXPECTED_LOCAL_PACKS) * 16;
        // Case 1: Dense decode4 fast-gather replacement (edge into & out of gather chain,
        //         3 consumers, relocated covering bind).
        let dense_blob = Graph {
            records: vec![
                make_plain(0x0007_0000_0000),
                make_gather(0x0005_0000_0000, target_out, 4, 1010, 8),
                make_consumer(target_out, target_out + shard),
                make_consumer(target_out + 2 * logits_gather::WORLD_ROW_BYTES, 0x1234),
                make_consumer(target_out + 3 * logits_gather::WORLD_ROW_BYTES, 0x5678),
                Record::Bind(ember_core::Bind {
                    dst: "logits_dev".into(),
                    dst_offset: 0,
                    src: "other_dev".into(),
                    src_offset: 0,
                    size: 6 * logits_gather::WORLD_ROW_BYTES,
                }),
                Record::Edge(ember_core::Edge {
                    from: 0,
                    to: 1,
                    tag: [0; 8],
                }),
                Record::Edge(ember_core::Edge {
                    from: 1,
                    to: 2,
                    tag: [1; 8],
                }),
                Record::Edge(ember_core::Edge {
                    from: 1,
                    to: 5,
                    tag: [2; 8],
                }),
            ],
        }
        .encode();

        // Case 2: Dual-site packed speculative graph (target + draft BOTH claimed,
        //         consumer reading BOTH tensors, cross-site bind).
        let spec_name = "packed-speculative1x8-drafts7-tokens8";
        let spec_blob = Graph {
            records: vec![
                make_plain(0x0007_0000_0000),
                make_gather(0x0005_1000_0000, target_out, 8, 1010, 8),
                make_gather(0x0005_2000_0000, draft_out, 7, 505, 8),
                make_consumer(target_out, draft_out + logits_gather::DRAFT_ROW_BYTES),
                Record::Bind(ember_core::Bind {
                    dst: "logits_dev".into(),
                    dst_offset: 0,
                    src: "draft_dev".into(),
                    src_offset: 0,
                    size: logits_gather::DRAFT_WORLD_ROW_BYTES,
                }),
                Record::Edge(ember_core::Edge {
                    from: 0,
                    to: 1,
                    tag: [0; 8],
                }),
                Record::Edge(ember_core::Edge {
                    from: 1,
                    to: 2,
                    tag: [1; 8],
                }),
                Record::Edge(ember_core::Edge {
                    from: 2,
                    to: 3,
                    tag: [2; 8],
                }),
            ],
        }
        .encode();

        // Case 3: ForeignLayout refusal keeps package gather and records exact warning.
        let refused_blob = Graph {
            records: vec![
                make_gather(0x0005_0000_0000, target_out, 4, 999, 8),
                make_consumer(target_out, 0),
                make_consumer(target_out, 0),
                make_consumer(target_out, 0),
            ],
        }
        .encode();

        for (label, name, blob, expect_fast) in [
            ("dense_decode4_fast", "decode4", dense_blob, true),
            ("spec_dual_site_fast", spec_name, spec_blob, true),
            ("dense_decode4_refused", "decode4", refused_blob, false),
        ] {
            let full = Graph::parse(&blob).expect("parse full");
            let compact = CompactGraph::parse(&blob).expect("parse compact");
            let ctx_ref = mk_ctx();
            let ctx_cmp = mk_ctx();
            let backend_ref = MockBackend::new(funcs.clone());
            let backend_cmp = MockBackend::new(funcs.clone());

            let res_ref = build_graph_artifact_with_backend(
                &ctx_ref,
                &backend_ref,
                &full,
                name,
                false,
                false,
            )
            .unwrap_or_else(|e| panic!("full {label} failed: {}", e.error));
            let res_cmp = build_compact_graph_artifact_with_backend(
                &ctx_cmp,
                &backend_cmp,
                &compact,
                name,
                false,
                false,
            )
            .unwrap_or_else(|e| panic!("compact {label} failed: {}", e.error));

            assert_eq!(res_cmp.counts, res_ref.counts, "counts: {label}");
            assert_eq!(
                res_cmp.logs.gather_route, res_ref.logs.gather_route,
                "gather_route: {label}"
            );
            assert_eq!(
                res_cmp.logs.gather_claims, res_ref.logs.gather_claims,
                "gather_claims: {label}"
            );
            assert_eq!(
                res_cmp.logs.gather_warns, res_ref.logs.gather_warns,
                "gather_warns: {label}"
            );
            assert_eq!(
                res_cmp.logs.edges_added, res_ref.logs.edges_added,
                "edges_added: {label}"
            );
            assert_eq!(
                *backend_cmp.ops.lock().unwrap(),
                *backend_ref.ops.lock().unwrap(),
                "driver ops mismatch: {label}"
            );
            if expect_fast {
                assert_eq!(
                    res_cmp.logs.gather_route,
                    Some(GatherRoute::Fast),
                    "{label}"
                );
                assert!(!res_cmp.logs.gather_claims.is_empty(), "{label}");
            } else {
                assert_eq!(
                    res_cmp.logs.gather_route,
                    Some(GatherRoute::Package),
                    "{label}"
                );
                assert!(!res_cmp.logs.gather_warns.is_empty(), "{label}");
            }
        }
    }

    #[test]
    #[ignore = "paired release A/B benchmark: TP4 decode32 logits_gather to_graph()+full vs direct CompactGraph"]
    fn bench_tp4_decode32_logits_gather_compact_ab() {
        use ember_core::manifest::CudaContext;
        use ember_core::rank::schedule::RankSchedule;
        use ember_core::rank::{LowerContext, LowerPlan, RankGraph};
        use ember_core::{Device, Directory, Edge, Footer, GraphRow, Memory, Reservation, Slot};

        let target_out = 0x0001_0000_0000u64;
        let other_va = 0x0002_0000_0000u64;
        let n_nodes = 10_700usize;
        let n_edges = 22_000usize;
        let mut records = Vec::with_capacity(n_nodes + n_edges + 2);
        let mut gather_kinds = vec![8u32; 34];
        gather_kinds.extend([4u32; 4]);
        let gather_widths: Vec<usize> = gather_kinds.iter().map(|&k| k as usize).collect();

        let shard = u64::from(logits_gather::EXPECTED_LOCAL_PACKS) * 16;
        // Record 0..n_nodes-5: normal kernel nodes (14 args each, occasional 64B TMA slot).
        for idx in 0..(n_nodes - 5) {
            let mut args = Vec::with_capacity(14);
            for a in 0..10usize {
                let va = other_va + (((idx * 10 + a) % 4096) as u64) * 64;
                args.push(va.to_le_bytes().to_vec());
            }
            for a in 0..4usize {
                args.push(((idx + a) as u32).to_le_bytes().to_vec());
            }
            let slots = if idx % 64 == 0 {
                vec![Slot {
                    index: 1,
                    blob: vec![0x11u8; 64],
                }]
            } else {
                Vec::new()
            };
            records.push(Record::Node(Node {
                catalog: (idx % 16) as u64,
                grid: [128, 1, 1],
                block: [256, 1, 1],
                shared: if idx % 16 == 0 { 64 * 1024 } else { 0 },
                args,
                slots,
            }));
        }
        // Record n_nodes-5: hot 38-arg AllGatherHeadsLaunch for decode32.
        let gather_idx = records.len();
        let mut g_args = Vec::with_capacity(38);
        g_args.push((other_va + 4096).to_le_bytes().to_vec());
        g_args.push(target_out.to_le_bytes().to_vec());
        for k in 0..32u64 {
            g_args.push((other_va + 8192 + k * 64).to_le_bytes().to_vec());
        }
        g_args.push(32u32.to_le_bytes().to_vec());
        g_args.push(1010u32.to_le_bytes().to_vec());
        g_args.push(8u32.to_le_bytes().to_vec());
        g_args.push(16u32.to_le_bytes().to_vec());
        records.push(Record::Node(Node {
            catalog: 16,
            grid: [64, 1, 1],
            block: [256, 1, 1],
            shared: 0,
            args: g_args,
            slots: Vec::new(),
        }));
        // 4 sampler consumer nodes reading target_out.
        for c in 0..4u64 {
            records.push(Record::Node(Node {
                catalog: 17,
                grid: [1, 1, 1],
                block: [256, 1, 1],
                shared: 0,
                args: vec![
                    (target_out + c * shard).to_le_bytes().to_vec(),
                    other_va.to_le_bytes().to_vec(),
                ],
                slots: Vec::new(),
            }));
        }
        // 1 covering bind relocating target_out.
        records.push(Record::Bind(ember_core::Bind {
            dst: "logits_dev".into(),
            dst_offset: 0,
            src: "other_dev".into(),
            src_offset: 0,
            size: 32 * logits_gather::WORLD_ROW_BYTES,
        }));
        for e in 0..n_edges {
            records.push(Record::Edge(Edge {
                from: (e % (n_nodes - 1)) as u64,
                to: ((e % (n_nodes - 1)) + 1) as u64,
                tag: [0; 8],
            }));
        }
        let non_edge_count = (n_nodes + 1) as u64;
        let blob = Graph { records }.encode();
        eprintln!(
            "TP4 decode32 bench blob: {} bytes ({} nodes, gather_idx={}, {} edges)",
            blob.len(),
            n_nodes,
            gather_idx,
            n_edges
        );

        let mut catalog = Vec::new();
        let mut funcs = HashMap::new();
        for c in 0..16u64 {
            let fname = format!("kern_{c}");
            let kinds = vec![8u32, 8, 8, 8, 8, 8, 8, 8, 8, 8, 4, 4, 4, 4];
            let widths: Vec<usize> = kinds.iter().map(|&k| k as usize).collect();
            catalog.push(test_catalog_row("m0", &fname, kinds));
            funcs.insert((1u64, fname), (100 + c, widths));
        }
        catalog.push(test_catalog_row("m0", "AllGatherHeadsLaunch", gather_kinds));
        funcs.insert(
            (1u64, "AllGatherHeadsLaunch".to_string()),
            (200u64, gather_widths),
        );
        catalog.push(test_catalog_row("m0", "sampler_consume", vec![8, 8]));
        funcs.insert((1u64, "sampler_consume".to_string()), (201u64, vec![8, 8]));

        let target_dir = Directory {
            magic: Vec::new(),
            reservations: vec![
                Reservation {
                    base: target_out,
                    size: 64 << 20,
                },
                Reservation {
                    base: other_va,
                    size: 64 << 20,
                },
            ],
            scheduler: None,
            context: CudaContext::default(),
            devices: vec![
                Device {
                    name: "logits_dev".into(),
                    size: 64 << 20,
                    size2: 0,
                    storage: String::new(),
                    extents: Vec::new(),
                    va: target_out,
                    memory: Memory::Device,
                    relocations: 0,
                },
                Device {
                    name: "other_dev".into(),
                    size: 64 << 20,
                    size2: 0,
                    storage: String::new(),
                    extents: Vec::new(),
                    va: other_va,
                    memory: Memory::Device,
                    relocations: 0,
                },
            ],
            modules: Vec::new(),
            catalog: catalog.clone(),
            graphs: Vec::new(),
            files: Vec::new(),
            table3: Vec::new(),
            table4: Vec::new(),
            footer: Footer {
                total: 0,
                hash: [0u8; 32],
                external: 0,
            },
            reservations_sha: String::new(),
        };
        let rank0 = Directory {
            magic: Vec::new(),
            reservations: Vec::new(),
            scheduler: None,
            context: CudaContext::default(),
            devices: Vec::new(),
            modules: Vec::new(),
            catalog: Vec::new(),
            graphs: Vec::new(),
            files: Vec::new(),
            table3: Vec::new(),
            table4: Vec::new(),
            footer: Footer {
                total: 0,
                hash: [0u8; 32],
                external: 0,
            },
            reservations_sha: String::new(),
        };
        let schedule = RankSchedule {
            rank: 1,
            steps: Vec::new(),
        };
        let lower_ctx = LowerContext::new(1, &target_dir, &rank0, &schedule, &[]);
        let lower_plan = LowerPlan::new(&lower_ctx).expect("lower plan");

        let rg = RankGraph {
            rank: 1,
            name: "decode32".into(),
            row: GraphRow {
                name: "decode32".into(),
                kind: 0,
                flags: None,
                file: "decode32.bin".into(),
                non_edge_records: non_edge_count,
                edge_records: n_edges as u64,
                kernel_ids: Vec::new(),
            },
            binding: None,
            bytes: blob,
        };

        let mut modules = HashMap::new();
        modules.insert("m0".to_string(), 1u64);
        let mut device_info = HashMap::new();
        device_info.insert("logits_dev".to_string(), (target_out, false));
        device_info.insert("other_dev".to_string(), (other_va, false));
        let build_ctx = ParallelGraphBuildContext {
            catalog: PreparedCatalog::from_parts(catalog, modules, &[], &[], &[0; 18]),
            device_info,
            graph_flags: HashMap::new(),
            engram_ready_graphs: HashSet::new(),
            engram_ready_events: HashSet::new(),
            engram_ready_handles: HashMap::new(),
            logits_gather: Some(PreparedLogitsGather {
                buffers: logits_gather::Buffers {
                    target: logits_gather::Buffer::new(
                        [
                            0x10_0000_0000,
                            0x20_0000_0000,
                            0x30_0000_0000,
                            0x40_0000_0000,
                        ],
                        0,
                        logits_gather::MAX_BYTES,
                    ),
                    draft: None,
                    repeat: None,
                },
                kernels: Some(PreparedGatherKernels {
                    dst: 901u64,
                    dst_widths: Arc::from([8usize, 8, 4, 4, 4]),
                    rendezvous: 902u64,
                    rendezvous_widths: Arc::from([8usize, 8, 8, 8, 4]),
                }),
                kernels_unloaded: false,
                devices: vec![
                    ("logits_dev".to_string(), target_out),
                    ("other_dev".to_string(), other_va),
                ],
            }),
            launch_flags_receipt: "current",
            shadow_probe: None,
            default_instantiate_flags: 0,
        };
        let backend = ChecksumBackend::new(funcs);

        // Warmup once so PreparedCatalog caches are populated before parity check.
        {
            let lg = lower_plan.lower_compact(&rg).unwrap();
            let _ = build_compact_graph_artifact_with_backend(
                &build_ctx, &backend, &lg.graph, "decode32", false, false,
            )
            .unwrap_or_else(|e| panic!("warm: {}", e.error));
            let _ = backend.take_checksum();
        }

        // Exact parity verification: old (`to_graph` + full build) vs new (direct compact).
        let old_lg = lower_plan.lower_compact(&rg).unwrap();
        let old_full = old_lg.graph.to_graph();
        let old_tpl = build_graph_artifact_with_backend(
            &build_ctx, &backend, &old_full, "decode32", false, false,
        )
        .unwrap_or_else(|e| panic!("old build: {}", e.error));
        let old_ck = backend.take_checksum();
        drop(old_full);
        drop(old_lg);

        let new_lg = lower_plan.lower_compact(&rg).unwrap();
        let new_tpl = build_compact_graph_artifact_with_backend(
            &build_ctx,
            &backend,
            &new_lg.graph,
            "decode32",
            false,
            false,
        )
        .unwrap_or_else(|e| panic!("new build: {}", e.error));
        let new_ck = backend.take_checksum();
        assert_eq!(new_tpl.logs.gather_route, Some(GatherRoute::Fast));
        assert_eq!(new_tpl.logs.gather_claims, old_tpl.logs.gather_claims);
        assert_eq!(new_tpl.counts, old_tpl.counts);
        assert_eq!(new_ck, old_ck, "decode32 checksum mismatch");
        drop(new_lg);

        // 5-round interleaved A/B:
        // - Old (`upstream/main`): `lower_compact` -> `to_graph()` -> `build_graph_artifact_with_backend`
        // - New (direct compact):  `lower_compact` -> `build_compact_graph_artifact_with_backend`
        let mut s_old_build_ms = Vec::new();
        let mut s_new_build_ms = Vec::new();
        let mut s_old_total_ms = Vec::new();
        let mut s_new_total_ms = Vec::new();
        for round in 0..5 {
            let run_old = || {
                let t0 = Instant::now();
                let lg = lower_plan.lower_compact(&rg).unwrap();
                let t_b0 = Instant::now();
                let full = lg.graph.to_graph();
                let _ = build_graph_artifact_with_backend(
                    &build_ctx, &backend, &full, "decode32", false, false,
                )
                .unwrap_or_else(|e| panic!("old: {}", e.error));
                drop(full);
                let tb = t_b0.elapsed().as_secs_f64() * 1e3;
                drop(lg);
                assert_eq!(backend.take_checksum(), old_ck);
                (tb, t0.elapsed().as_secs_f64() * 1e3)
            };
            let run_new = || {
                let t0 = Instant::now();
                let lg = lower_plan.lower_compact(&rg).unwrap();
                let t_b0 = Instant::now();
                let _ = build_compact_graph_artifact_with_backend(
                    &build_ctx, &backend, &lg.graph, "decode32", false, false,
                )
                .unwrap_or_else(|e| panic!("new: {}", e.error));
                let tb = t_b0.elapsed().as_secs_f64() * 1e3;
                drop(lg);
                assert_eq!(backend.take_checksum(), old_ck);
                (tb, t0.elapsed().as_secs_f64() * 1e3)
            };
            let ((ob, ot), (nb, nt)) = if round % 2 == 0 {
                (run_old(), run_new())
            } else {
                let n = run_new();
                let o = run_old();
                (o, n)
            };
            s_old_build_ms.push(ob);
            s_new_build_ms.push(nb);
            s_old_total_ms.push(ot);
            s_new_total_ms.push(nt);
        }
        s_old_build_ms.sort_by(f64::total_cmp);
        s_new_build_ms.sort_by(f64::total_cmp);
        s_old_total_ms.sort_by(f64::total_cmp);
        s_new_total_ms.sort_by(f64::total_cmp);
        eprintln!(
            "TP4 decode32 select+build+drop (5 rounds): old(to_graph+full) median={:.2}ms vs new(direct compact) median={:.2}ms ({:.2}x)",
            s_old_build_ms[2],
            s_new_build_ms[2],
            s_old_build_ms[2] / s_new_build_ms[2]
        );
        eprintln!(
            "TP4 decode32 lower+select+build+drop (5 rounds): old median={:.2}ms vs new median={:.2}ms ({:.2}x)",
            s_old_total_ms[2],
            s_new_total_ms[2],
            s_old_total_ms[2] / s_new_total_ms[2]
        );

        let mut p_old_ms = Vec::new();
        let mut p_new_ms = Vec::new();
        for round in 0..5 {
            let run_old_4w = || {
                let t0 = Instant::now();
                std::thread::scope(|sc| {
                    for _ in 0..4 {
                        sc.spawn(|| {
                            let lg = lower_plan.lower_compact(&rg).unwrap();
                            let full = lg.graph.to_graph();
                            let _ = build_graph_artifact_with_backend(
                                &build_ctx, &backend, &full, "decode32", false, false,
                            )
                            .unwrap_or_else(|e| panic!("old 4w: {}", e.error));
                            drop(full);
                            drop(lg);
                        });
                    }
                });
                let _ = backend.take_checksum();
                t0.elapsed().as_secs_f64() * 1e3
            };
            let run_new_4w = || {
                let t0 = Instant::now();
                std::thread::scope(|sc| {
                    for _ in 0..4 {
                        sc.spawn(|| {
                            let lg = lower_plan.lower_compact(&rg).unwrap();
                            let _ = build_compact_graph_artifact_with_backend(
                                &build_ctx, &backend, &lg.graph, "decode32", false, false,
                            )
                            .unwrap_or_else(|e| panic!("new 4w: {}", e.error));
                            drop(lg);
                        });
                    }
                });
                let _ = backend.take_checksum();
                t0.elapsed().as_secs_f64() * 1e3
            };
            let (o, n) = if round % 2 == 0 {
                (run_old_4w(), run_new_4w())
            } else {
                let n = run_new_4w();
                let o = run_old_4w();
                (o, n)
            };
            p_old_ms.push(o);
            p_new_ms.push(n);
        }
        p_old_ms.sort_by(f64::total_cmp);
        p_new_ms.sort_by(f64::total_cmp);
        eprintln!(
            "TP4 decode32 4-rank concurrent boot-stream (4 graphs, 5 rounds): old median={:.2}ms vs new median={:.2}ms ({:.2}x)",
            p_old_ms[2],
            p_new_ms[2],
            p_old_ms[2] / p_new_ms[2]
        );
    }
}
