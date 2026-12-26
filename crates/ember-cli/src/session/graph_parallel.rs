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
        retained_template: Option<(u64, Option<u64>)>,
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
                PrebuiltArtifact::Instantiated {
                    exec,
                    retained_template,
                    ..
                } => {
                    let _ = self.graph_ctx.with_bound(|builder| {
                        let _ = builder.graph_exec_destroy(exec);
                        if let Some((graph, _)) = retained_template {
                            let _ = builder.graph_destroy(graph);
                        }
                    });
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
        let retained_template =
            super::graph_pair::take_or_destroy_worker_template(name, graph, flags, |g| {
                let _ = backend.graph_destroy(g);
            });
        PrebuiltArtifact::Instantiated {
            exec,
            name: name.to_string(),
            peer_bind,
            all_binds_built: built_binds == nb,
            instantiate_start,
            instantiate_elapsed,
            retained_template,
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
        let retained_template =
            super::graph_pair::take_or_destroy_worker_template(name, graph, flags, |g| {
                let _ = backend.graph_destroy(g);
            });
        PrebuiltArtifact::Instantiated {
            exec,
            name: name.to_string(),
            peer_bind,
            all_binds_built: built_binds == nb,
            instantiate_start,
            instantiate_elapsed,
            retained_template,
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
            retained_template,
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
            if let Some((graph, flags)) = retained_template {
                super::graph_pair::finalize_instantiated_pair_template(
                    s,
                    exec,
                    &name,
                    graph,
                    peer_bind,
                    all_binds_built,
                    flags,
                    retain_template,
                    destroyer,
                );
            }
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
                if !retain_template
                    && !built.keep_graph
                    && s.capture.is_none()
                    && !ember_cuda::profiler_safe_enabled()
                    && super::graph_pair::maybe_retain_pair_template(s, exec, &built)
                {
                    graph_guard.keep = true;
                } else if !graph_guard.keep && !ember_cuda::profiler_safe_enabled() {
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
#[path = "graph_parallel_tests.rs"]
mod tests;
