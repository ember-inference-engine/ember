//! Batched and pipelined graph loading for boot-time graph seeding, decode
//! ladder pre-instantiation, and logprobs surface validation.
//!
//! Serial `load_graph_for_launch` re-parsed the package metadata, rebuilt
//! `LowerPlan` VA-interval and device-extent tables, and decompressed/parsed
//! every graph one at a time on a single thread (and reloaded adjacent `#lane`
//! / image prefill twins twice). The helpers here parse metadata once (zero
//! `man_raw` byte cloning via `Arc<[u8]>`), deduplicate unique graph names
//! within a batch via `Arc<Graph>`, share one [`ember_core::rank::LowerPlan`],
//! parallelize blob read/decrypt/decompress + protobuf parsing + rank lowering
//! without nested thread oversubscription, and (for Payload-2 packages) overlap
//! background CPU prefetch of window `k + 1` with GPU instantiation of window `k`.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use anyhow::Result;
use ember_core::rank::{LowerContext, LowerPlan, OwnArgumentAudit, RankGraph};
use ember_core::{Graph, Metadata, Payload2};

use crate::{RankContext, Session};

/// Number of unique graph names prefetched per bounded boot-seed window (used
/// by the non-Payload-2 batched fallback and `logprobs_claim` / `queued` paths).
pub(crate) const SEED_PREFETCH_WINDOW: usize = 8;

/// Maximum number of decoded+lowered graphs kept ahead of the foreground CUDA
/// thread during streaming Payload-2 prefetch. Bounds peak host RAM while
/// preventing a single large prefill/vision graph at the head of the queue from
/// stalling sibling workers behind small decode graphs.
pub(crate) const SEED_STREAM_INFLIGHT: usize = 24;

/// Maximum number of prebuilt uninstantiated `CUgraph` templates kept ahead of
/// the foreground rank thread during parallel graph-template construction.
/// Keeps all streaming workers saturated while capping driver host-graph RAM
/// (the source `ember_core::Graph` is dropped on the worker as soon as its
/// `CUgraph` is built).
pub(crate) const SEED_GRAPH_BUILD_INFLIGHT: usize = 12;

/// Number of unique graph names loaded per chunk in `logprobs_claim` boot
/// validation so peak host memory stays bounded while parallelizing across cores.
pub(crate) const LOGPROBS_LOAD_BATCH: usize = 16;

/// One loaded graph together with its optional rank-argument audit receipt.
pub(crate) struct LoadedGraph {
    pub(crate) graph: Arc<Graph>,
    pub(crate) audit: Option<OwnArgumentAudit>,
}

/// Off-thread prebuild directive for one contiguous [`SeedRun`].
#[derive(Debug, Clone)]
pub(crate) enum RunPrebuildPlan {
    /// Leave off-thread `CUgraph` construction disabled for this run (e.g. `#gemv`).
    Skip,
    /// Single-seed run: build one `CUgraph` template with `lane_attn`, and
    /// optionally instantiate + destroy the template on the worker thread when
    /// `allow_instantiate` is true and the VRAM headroom budget permits.
    Single {
        lane_attn: bool,
        allow_instantiate: bool,
    },
    /// Multi-seed run sharing one lowered [`Graph`] (e.g. a prefill rung's
    /// `#lane` and image twins): build one artifact per `(lane_attn, allow_instantiate)`.
    Multi(Vec<(bool, bool)>),
}

impl RunPrebuildPlan {
    pub(crate) fn is_enabled(&self) -> bool {
        !matches!(self, Self::Skip)
    }
}

/// Outcome of streaming one unique graph name from Payload-2 with optional
/// off-thread `CUgraph` construction/instantiation on the same worker pool.
pub(crate) enum PrefetchedSeedGraph<'a> {
    /// Decoded, lowered, and constructed into a `CUgraph` template or
    /// `CUgraphExec` on a worker thread (the source [`Graph`] has already been
    /// dropped off-thread).
    Prebuilt(crate::session::graph_parallel::ReadyPrebuiltGraph<'a>),
    /// Multi-seed twin run decoded and lowered once, with every variant built
    /// on the worker thread from the shared [`Graph`] before dropping it.
    PrebuiltBatch {
        audit: Option<OwnArgumentAudit>,
        items: Vec<crate::session::graph_parallel::ReadyPrebuiltGraph<'a>>,
    },
    /// Decoded and lowered only (ineligible for off-thread `CUgraph` build or
    /// parallel build disabled); the rank thread builds it on the main path.
    Ready(LoadedGraph),
    /// Not a direct `MaterializeOp::Resource` step; the rank thread falls back
    /// to `Package::graph*`.
    NeedsFallback,
    /// Isolated per-graph read/parse/lower error.
    Err(anyhow::Error),
}

/// One contiguous slice of a seed list sharing at most `max_unique` distinct
/// graph names. Adjacent twins naming the same graph (such as a prefill rung's
/// `#lane` and image shapes) are kept together in the same window so the graph
/// is decoded, parsed, and lowered once and shared via `Arc<Graph>`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SeedWindow {
    pub(crate) start: usize,
    pub(crate) end: usize,
    pub(crate) unique_names: Vec<String>,
    pub(crate) seed_to_unique: Vec<usize>,
}

/// Partition `items` into contiguous windows of at most `max_unique` unique
/// graph names while never splitting an adjacent duplicate-name pair across
/// windows.
pub(crate) fn plan_seed_windows<T>(
    items: &[T],
    name_of: impl Fn(&T) -> &str,
    max_unique: usize,
) -> Vec<SeedWindow> {
    if items.is_empty() {
        return Vec::new();
    }
    let limit = max_unique.max(1);
    let mut windows = Vec::new();
    let mut i = 0usize;
    while i < items.len() {
        let start = i;
        let mut unique_names: Vec<String> = Vec::with_capacity(limit);
        let mut index_by_name: HashMap<&str, usize> = HashMap::with_capacity(limit);
        let mut seed_to_unique: Vec<usize> = Vec::new();
        while i < items.len() {
            let name = name_of(&items[i]);
            if let Some(&u) = index_by_name.get(name) {
                seed_to_unique.push(u);
                i += 1;
                continue;
            }
            if unique_names.len() >= limit {
                break;
            }
            let u = unique_names.len();
            unique_names.push(name.to_string());
            index_by_name.insert(name, u);
            seed_to_unique.push(u);
            i += 1;
        }
        windows.push(SeedWindow {
            start,
            end: i,
            unique_names,
            seed_to_unique,
        });
    }
    windows
}

/// Emit the one-shot `Rank args.` receipt line for `name` if it has not yet
/// been recorded in `own_audits`. Keeping this on the main thread when a seed
/// or rung is actually consumed preserves exact log order and avoids spurious
/// output for prefetched graphs skipped on SIGINT or early rollback.
pub(crate) fn emit_rank_audit(
    own_audits: &mut std::collections::BTreeSet<String>,
    name: &str,
    audit: Option<&OwnArgumentAudit>,
) {
    let Some(audit) = audit else {
        return;
    };
    if own_audits.insert(name.to_string()) {
        if audit.unmapped_count() == 0 {
            serve_out!("[    OK    ] Rank args.  {name}: {}", audit.receipt());
        } else {
            serve_err!("[  warn  ] Rank args.  {name}: {}", audit.receipt());
        }
    }
}

/// Parse a batch of raw graph blobs in parallel with bounded concurrency so
/// inner per-graph parsers do not oversubscribe the CPU.
pub(crate) fn parse_blobs_parallel_with_max_workers(
    blobs: &[Vec<u8>],
    max_workers: usize,
) -> Vec<ember_core::Result<Graph>> {
    if blobs.is_empty() {
        return Vec::new();
    }
    let budget = max_workers.max(1);
    if blobs.len() == 1 || budget == 1 {
        return blobs
            .iter()
            .map(|b| Graph::parse_with_workers(b, budget))
            .collect();
    }
    let workers = budget.min(blobs.len());
    let inner_workers = (budget / workers).max(1);
    let chunk = blobs.len().div_ceil(workers);
    let chunk_count = blobs.len().div_ceil(chunk);
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(chunk_count);
        let mut buckets: Vec<Option<Vec<ember_core::Result<Graph>>>> =
            (0..chunk_count).map(|_| None).collect();
        for (worker_idx, slice) in blobs.chunks(chunk).enumerate() {
            let slice_len = slice.len();
            let run_chunk = move || -> Vec<ember_core::Result<Graph>> {
                slice
                    .iter()
                    .map(|b| Graph::parse_with_workers(b, inner_workers))
                    .collect()
            };
            match std::thread::Builder::new().spawn_scoped(scope, run_chunk) {
                Ok(handle) => handles.push((worker_idx, slice_len, handle)),
                Err(_) => buckets[worker_idx] = Some(run_chunk()),
            }
        }
        for (worker_idx, slice_len, handle) in handles {
            let chunk_res = handle.join().unwrap_or_else(|_| {
                (0..slice_len)
                    .map(|_| {
                        Err(ember_core::Error::Graph(
                            "graph parse worker panicked".into(),
                        ))
                    })
                    .collect()
            });
            buckets[worker_idx] = Some(chunk_res);
        }
        buckets.into_iter().flatten().flatten().collect()
    })
}

/// One contiguous run of seed items sharing the same graph name (such as a
/// prefill rung's `#lane` and image twins), so the graph is decoded, parsed,
/// and lowered once and immediately dropped after the run is instantiated.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SeedRun {
    pub(crate) name: String,
    pub(crate) start: usize,
    pub(crate) end: usize,
}

/// Group consecutive items sharing the same graph name into [`SeedRun`]s while
/// preserving exact item order.
pub(crate) fn plan_seed_runs<T>(items: &[T], name_of: impl Fn(&T) -> &str) -> Vec<SeedRun> {
    if items.is_empty() {
        return Vec::new();
    }
    let mut runs: Vec<SeedRun> = Vec::with_capacity(items.len());
    let mut i = 0usize;
    while i < items.len() {
        let start = i;
        let name = name_of(&items[i]);
        i += 1;
        while i < items.len() && name_of(&items[i]) == name {
            i += 1;
        }
        runs.push(SeedRun {
            name: name.to_string(),
            start,
            end: i,
        });
    }
    runs
}

/// Worker count reserved for background Payload-2 prefetch while the foreground
/// thread is instantiating CUDA graphs: shares host CPUs cleanly across all
/// in-process `--gpus` ranks without starving the CUDA driver threads.
pub(crate) fn prefetch_worker_budget() -> usize {
    let cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let ranks_in_process = crate::rank_group::installed()
        .map_or(1, |w| w.degree())
        .max(1);
    if ranks_in_process > 1 {
        (cpus / ranks_in_process).clamp(1, 8)
    } else {
        (cpus / 2).clamp(1, 8)
    }
}

/// Stream a list of graph names from an authenticated [`Payload2`] through the
/// persistent bounded worker pool, additionally constructing uninstantiated
/// `CUgraph` templates on the same worker threads for every eligible graph when
/// `prebuilt` is `Some`.
///
/// Any unconsumed `CUgraph` templates created ahead of an early stop (SIGINT,
/// VRAM margin rollback, or probe failure) are destroyed automatically via
/// [`crate::session::graph_parallel::OwnedPrebuiltGraph::drop`] before this
/// function returns.
#[allow(clippy::too_many_arguments)]
pub(crate) fn stream_payload2_graphs_prebuilt<'a>(
    p2: &Payload2,
    rank: Option<u32>,
    lower_plan: Option<&LowerPlan<'_>>,
    names: &[&str],
    plans: &[RunPrebuildPlan],
    prebuilt: Option<(
        ember_cuda::BootGraphContext<'a>,
        &crate::session::graph_parallel::ParallelGraphBuildContext<
            ember_cuda::Module,
            ember_cuda::Function,
        >,
    )>,
    preinst_budget: Option<(
        &crate::session::graph_parallel::PreinstBudget,
        &(dyn Fn(usize) -> u64 + Sync),
    )>,
    cancel: &AtomicBool,
    max_workers: usize,
    max_inflight: usize,
    mut consume: impl FnMut(
        usize,
        PrefetchedSeedGraph<'a>,
        Option<(std::time::Instant, std::time::Duration)>,
    ) -> bool,
) {
    use crate::session::graph_parallel::{
        build_compact_graph_artifact_with_backend, OwnedPrebuiltGraph, ReadyPrebuiltGraph,
    };
    use ember_core::graph::CompactGraph;

    if names.is_empty() || cancel.load(Ordering::Acquire) || crate::serve::shutdown::requested() {
        return;
    }
    let effective_rank = match (rank, lower_plan) {
        (Some(r), Some(_)) => Some(r),
        _ => None,
    };

    enum StreamOutcome<'a> {
        Prebuilt(ReadyPrebuiltGraph<'a>),
        PrebuiltBatch {
            audit: Option<OwnArgumentAudit>,
            items: Vec<ReadyPrebuiltGraph<'a>>,
        },
        Loaded(LoadedGraph),
    }

    let transform = |idx: usize,
                     raw: ember_core::payload2::DirectGraphRaw|
     -> std::result::Result<StreamOutcome<'a>, String> {
        let prebuild_target =
            if !cancel.load(Ordering::Acquire) && !crate::serve::shutdown::requested() {
                match (prebuilt, plans.get(idx)) {
                    (Some((graph_ctx, build_ctx)), Some(plan))
                        if plan.is_enabled() && build_ctx.can_build_name(names[idx]) =>
                    {
                        Some((graph_ctx, build_ctx, plan))
                    }
                    _ => None,
                }
            } else {
                None
            };

        if let Some((graph_ctx, build_ctx, plan)) = prebuild_target {
            let (compact, audit) = match raw {
                ember_core::payload2::DirectGraphRaw::Rank(rg) => {
                    let lplan = lower_plan.expect("rank stream requires LowerPlan");
                    lplan
                        .lower_compact(&rg)
                        .map(|lg| (lg.graph, Some(lg.own_audit)))
                        .map_err(|e| e.to_string())?
                }
                ember_core::payload2::DirectGraphRaw::RankZero(bytes) => {
                    let compact = CompactGraph::parse(&bytes).map_err(|e| e.to_string())?;
                    (compact, None)
                }
            };
            let active = !cancel.load(Ordering::Acquire) && !crate::serve::shutdown::requested();
            let has_unmapped = audit.as_ref().is_some_and(|a| a.unmapped_count() > 0);
            if active && !has_unmapped {
                let name = names[idx];
                let counts = compact.counts();
                let template_fits = match preinst_budget {
                    Some((budget, estimate_fn)) => budget.can_fit_template(estimate_fn(counts.0)),
                    None => true,
                };
                if !template_fits {
                    return Ok(StreamOutcome::Loaded(LoadedGraph {
                        graph: Arc::new(compact.into_graph()),
                        audit,
                    }));
                }
                let reserve_inst = |allow_inst: bool| -> bool {
                    if !allow_inst {
                        return false;
                    }
                    match preinst_budget {
                        Some((budget, estimate_fn)) => budget.try_reserve(estimate_fn(counts.0)),
                        None => false,
                    }
                };
                match plan {
                    RunPrebuildPlan::Skip => {}
                    RunPrebuildPlan::Single {
                        lane_attn,
                        allow_instantiate,
                    } => {
                        let do_inst = reserve_inst(*allow_instantiate);
                        match graph_ctx.with_bound(|builder| {
                            build_compact_graph_artifact_with_backend(
                                build_ctx, builder, &compact, name, *lane_attn, do_inst,
                            )
                        }) {
                            Ok(Ok(template)) => {
                                drop(compact);
                                return Ok(StreamOutcome::Prebuilt(ReadyPrebuiltGraph {
                                    counts,
                                    audit,
                                    result: Ok(OwnedPrebuiltGraph::new(graph_ctx, template)),
                                }));
                            }
                            Ok(Err(build_err)) => {
                                drop(compact);
                                return Ok(StreamOutcome::Prebuilt(ReadyPrebuiltGraph {
                                    counts,
                                    audit,
                                    result: Err(build_err),
                                }));
                            }
                            Err(_) => {
                                // Context bind failure on the worker: fall through
                                // cleanly to the rank's main thread.
                            }
                        }
                    }
                    RunPrebuildPlan::Multi(variants) if !variants.is_empty() => {
                        let built_all = graph_ctx.with_bound(|builder| {
                            let mut items = Vec::with_capacity(variants.len());
                            for &(lane_attn, allow_instantiate) in variants {
                                let do_inst = reserve_inst(allow_instantiate);
                                let res = build_compact_graph_artifact_with_backend(
                                    build_ctx, builder, &compact, name, lane_attn, do_inst,
                                )
                                .map(|tpl| OwnedPrebuiltGraph::new(graph_ctx, tpl));
                                items.push(ReadyPrebuiltGraph {
                                    counts,
                                    audit: None,
                                    result: res,
                                });
                            }
                            items
                        });
                        if let Ok(items) = built_all {
                            drop(compact);
                            return Ok(StreamOutcome::PrebuiltBatch { audit, items });
                        }
                    }
                    RunPrebuildPlan::Multi(_) => {}
                }
            }
            return Ok(StreamOutcome::Loaded(LoadedGraph {
                graph: Arc::new(compact.into_graph()),
                audit,
            }));
        }

        // Fallback path (prebuild disabled or ineligible): bound inner workers
        // to `1` so already-parallel Payload-2 streaming workers never spawn
        // nested 16-thread parser pools per graph.
        let (graph, audit) = match raw {
            ember_core::payload2::DirectGraphRaw::Rank(rg) => {
                let lplan = lower_plan.expect("rank stream requires LowerPlan");
                lplan
                    .lower_with_workers(&rg, 1)
                    .map(|lg| (lg.graph, Some(lg.own_audit)))
                    .map_err(|e| e.to_string())?
            }
            ember_core::payload2::DirectGraphRaw::RankZero(bytes) => {
                let graph = Graph::parse_with_workers(&bytes, 1).map_err(|e| e.to_string())?;
                (graph, None)
            }
        };
        Ok(StreamOutcome::Loaded(LoadedGraph {
            graph: Arc::new(graph),
            audit,
        }))
    };

    let mut delivered = 0usize;
    let res = p2.stream_graphs_direct_indexed(
        effective_rank,
        names,
        max_workers,
        max_inflight,
        cancel,
        transform,
        |idx, item, wait| {
            delivered = idx + 1;
            let prefetched = match item {
                Ok(Some(StreamOutcome::Prebuilt(ready))) => PrefetchedSeedGraph::Prebuilt(ready),
                Ok(Some(StreamOutcome::PrebuiltBatch { audit, items })) => {
                    PrefetchedSeedGraph::PrebuiltBatch { audit, items }
                }
                Ok(Some(StreamOutcome::Loaded(loaded))) => PrefetchedSeedGraph::Ready(loaded),
                Ok(None) => PrefetchedSeedGraph::NeedsFallback,
                Err(msg) => PrefetchedSeedGraph::Err(anyhow::anyhow!("{msg}")),
            };
            consume(idx, prefetched, wait)
        },
    );
    if let Err(error) = res {
        let msg = error.to_string();
        for idx in delivered..names.len() {
            if cancel.load(Ordering::Acquire) || crate::serve::shutdown::requested() {
                break;
            }
            if !consume(
                idx,
                PrefetchedSeedGraph::Err(anyhow::anyhow!("{msg}")),
                None,
            ) {
                break;
            }
        }
    }
}

/// Load and (for rank sessions) lower a batch of named graphs in parallel,
/// parsing metadata once and deduplicating repeated names via `Arc<Graph>`.
///
/// Rank-argument audit receipts are returned on each [`LoadedGraph`] rather
/// than printed eagerly so callers with early-exit paths (`preinstantiate_decode_ladder`,
/// `logprobs_claim`, `seed_catalogue`) emit receipts via [`emit_rank_audit`]
/// only for graphs actually reached.
pub(crate) fn load_graphs_for_launch_batch(
    s: &mut Session,
    names: &[&str],
    namespace: &str,
) -> Vec<Result<LoadedGraph>> {
    if names.is_empty() {
        return Vec::new();
    }
    let man_raw = Arc::clone(&s.man_raw);
    let meta = match s.pkg.metadata_of(&man_raw) {
        Ok(meta) => meta,
        Err(e) => {
            let msg = e.to_string();
            return (0..names.len())
                .map(|_| Err(anyhow::anyhow!("{msg}")))
                .collect();
        }
    };
    load_graphs_for_launch_batch_with_meta(s, &meta, names, namespace)
}

/// Same as [`load_graphs_for_launch_batch`], reusing a pre-parsed [`Metadata`]
/// across multiple bounded batches (eliminating repeated manifest parsing on
/// format-4/6 packages).
pub(crate) fn load_graphs_for_launch_batch_with_meta(
    s: &mut Session,
    meta: &Metadata<'_>,
    names: &[&str],
    namespace: &str,
) -> Vec<Result<LoadedGraph>> {
    if names.is_empty() {
        return Vec::new();
    }
    // Deduplicate requested names in first-seen order so repeated names share
    // one decoded `Arc<Graph>`.
    let mut unique_names: Vec<&str> = Vec::new();
    let mut index_by_name: HashMap<&str, usize> = HashMap::with_capacity(names.len());
    let mut slot_to_unique: Vec<usize> = Vec::with_capacity(names.len());
    for &name in names {
        let u = match index_by_name.get(name) {
            Some(&u) => u,
            None => {
                let u = unique_names.len();
                unique_names.push(name);
                index_by_name.insert(name, u);
                u
            }
        };
        slot_to_unique.push(u);
    }

    let mut unique_results: Vec<Option<Result<LoadedGraph>>> =
        (0..unique_names.len()).map(|_| None).collect();
    let mut pkg_unique_indices: Vec<usize> = Vec::new();
    let mut pkg_names: Vec<&str> = Vec::new();
    for (u, &name) in unique_names.iter().enumerate() {
        if let Some(graph) = s.overlay.as_ref().and_then(|overlay| overlay.graph(name)) {
            unique_results[u] = Some(Ok(LoadedGraph {
                graph: Arc::new(graph.clone()),
                audit: None,
            }));
        } else {
            pkg_unique_indices.push(u);
            pkg_names.push(name);
        }
    }

    if !pkg_names.is_empty() {
        let cpus = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(16);
        if let Some(context) = s.rank_ctx.take() {
            let batch_res = load_rank_batch_with_context(
                &mut s.pkg, meta, &s.pk, namespace, &context, &pkg_names,
            );
            s.rank_ctx = Some(context);
            for (u, res) in pkg_unique_indices.into_iter().zip(batch_res) {
                unique_results[u] = Some(res);
            }
        } else {
            match s.pkg.graph_blobs_batch(meta, &s.pk, namespace, &pkg_names) {
                Ok(raw_blobs) => {
                    let mut ok_indices: Vec<usize> = Vec::with_capacity(raw_blobs.len());
                    let mut ok_blobs: Vec<Vec<u8>> = Vec::with_capacity(raw_blobs.len());
                    for (u, res) in pkg_unique_indices.into_iter().zip(raw_blobs) {
                        match res {
                            Ok(bytes) => {
                                ok_indices.push(u);
                                ok_blobs.push(bytes);
                            }
                            Err(e) => unique_results[u] = Some(Err(e.into())),
                        }
                    }
                    let parsed = parse_blobs_parallel_with_max_workers(&ok_blobs, cpus);
                    for (u, res) in ok_indices.into_iter().zip(parsed) {
                        unique_results[u] = Some(
                            res.map(|graph| LoadedGraph {
                                graph: Arc::new(graph),
                                audit: None,
                            })
                            .map_err(Into::into),
                        );
                    }
                }
                Err(e) => {
                    let msg = e.to_string();
                    for u in pkg_unique_indices {
                        unique_results[u] = Some(Err(anyhow::anyhow!("{msg}")));
                    }
                }
            }
        }
    }

    let mut remaining = vec![0usize; unique_names.len()];
    for &u in &slot_to_unique {
        remaining[u] += 1;
    }
    let mut out = Vec::with_capacity(names.len());
    for u in slot_to_unique {
        remaining[u] -= 1;
        let res = if remaining[u] == 0 {
            unique_results[u]
                .take()
                .expect("unique graph result present on last use")
        } else {
            match unique_results[u]
                .as_ref()
                .expect("unique graph result present for duplicate")
            {
                Ok(loaded) => Ok(LoadedGraph {
                    graph: Arc::clone(&loaded.graph),
                    audit: loaded.audit.clone(),
                }),
                Err(e) => Err(anyhow::anyhow!("{e:#}")),
            }
        };
        out.push(res);
    }
    out
}

fn load_rank_batch_with_context(
    pkg: &mut ember_core::Package,
    meta: &Metadata<'_>,
    pk: &[u8; 32],
    namespace: &str,
    context: &RankContext,
    names: &[&str],
) -> Vec<Result<LoadedGraph>> {
    let raw = match pkg.graphs_for_rank_batch(meta, pk, namespace, context.rank, names) {
        Ok(raw) => raw,
        Err(e) => {
            let msg = e.to_string();
            return (0..names.len())
                .map(|_| Err(anyhow::anyhow!("{msg}")))
                .collect();
        }
    };
    let lower_ctx = LowerContext::new(
        context.rank,
        &context.directory,
        &context.rank_zero,
        &context.schedule,
        &context.tensors,
    );
    let plan = match LowerPlan::new(&lower_ctx) {
        Ok(plan) => plan,
        Err(e) => {
            let msg = e.to_string();
            return (0..names.len())
                .map(|_| Err(anyhow::anyhow!("{msg}")))
                .collect();
        }
    };
    let mut ok_indices: Vec<usize> = Vec::with_capacity(raw.len());
    let mut ok_graphs: Vec<RankGraph> = Vec::with_capacity(raw.len());
    let mut out: Vec<Option<Result<LoadedGraph>>> = (0..raw.len()).map(|_| None).collect();
    for (idx, item) in raw.into_iter().enumerate() {
        match item {
            Ok(rg) => {
                ok_indices.push(idx);
                ok_graphs.push(rg);
            }
            Err(e) => out[idx] = Some(Err(e.into())),
        }
    }
    let lowered = plan.lower_batch(&ok_graphs);
    for (idx, res) in ok_indices.into_iter().zip(lowered) {
        out[idx] = Some(
            res.map(|lg| LoadedGraph {
                graph: Arc::new(lg.graph),
                audit: Some(lg.own_audit),
            })
            .map_err(Into::into),
        );
    }
    out.into_iter()
        .map(|slot| slot.expect("every rank batch slot filled"))
        .collect()
}

/// Emit `own_audits` on `Session` for one consumed graph, when the session is
/// rank-local.
pub(crate) fn record_session_audit(s: &mut Session, name: &str, audit: Option<&OwnArgumentAudit>) {
    if let Some(ctx) = s.rank_ctx.as_mut() {
        emit_rank_audit(&mut ctx.own_audits, name, audit);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_seed_windows_keeps_adjacent_twins_together_and_bounds_unique_names() {
        let seeds = [
            "init1",
            "prefill128",
            "prefill128", // image twin
            "prefill256",
            "prefill256", // image twin
            "prefill512",
            "prefill512", // image twin
            "speculative1x1",
            "speculative1x2",
        ];
        let windows = plan_seed_windows(&seeds, |s| s, 3);
        // Window 0 holds 3 unique names: init1, prefill128 (x2), prefill256 (x2) -> 5 seeds!
        assert_eq!(windows.len(), 2);
        assert_eq!(windows[0].start, 0);
        assert_eq!(windows[0].end, 5);
        assert_eq!(
            windows[0].unique_names,
            ["init1", "prefill128", "prefill256"]
        );
        assert_eq!(windows[0].seed_to_unique, [0, 1, 1, 2, 2]);
        // Window 1 holds prefill512 (x2), speculative1x1, speculative1x2 -> 4 seeds!
        assert_eq!(windows[1].start, 5);
        assert_eq!(windows[1].end, 9);
        assert_eq!(
            windows[1].unique_names,
            ["prefill512", "speculative1x1", "speculative1x2"]
        );
        assert_eq!(windows[1].seed_to_unique, [0, 0, 1, 2]);
    }

    #[test]
    fn plan_seed_runs_groups_adjacent_twins_and_preserves_order() {
        let seeds = [
            "init1",
            "prefill128",
            "prefill128",
            "prefill256",
            "prefill256",
            "prefill128", // non-adjacent repeat starts a fresh run so peak RAM stays bounded
            "speculative1x1",
        ];
        let runs = plan_seed_runs(&seeds, |s| s);
        assert_eq!(
            runs,
            vec![
                SeedRun {
                    name: "init1".into(),
                    start: 0,
                    end: 1,
                },
                SeedRun {
                    name: "prefill128".into(),
                    start: 1,
                    end: 3,
                },
                SeedRun {
                    name: "prefill256".into(),
                    start: 3,
                    end: 5,
                },
                SeedRun {
                    name: "prefill128".into(),
                    start: 5,
                    end: 6,
                },
                SeedRun {
                    name: "speculative1x1".into(),
                    start: 6,
                    end: 7,
                },
            ]
        );
    }

    #[test]
    fn parse_blobs_parallel_matches_serial_graph_parse_bit_for_bit() {
        let base = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures");
        let decode1 = std::fs::read(format!("{base}/graph-28-decode1.bin")).unwrap();
        let vision = std::fs::read(format!("{base}/graph-0-vision16384.bin")).unwrap();
        let expected_d = Graph::parse(&decode1).unwrap();
        let expected_v = Graph::parse(&vision).unwrap();
        let blobs = vec![
            decode1.clone(),
            vision.clone(),
            decode1,
            vision,
            b"\x01\x00\x00\x00".to_vec(), // truncated bad blob stays isolated
        ];
        let parsed = parse_blobs_parallel_with_max_workers(&blobs, 4);
        assert_eq!(parsed.len(), 5);
        assert_eq!(parsed[0].as_ref().unwrap().records, expected_d.records);
        assert_eq!(parsed[1].as_ref().unwrap().records, expected_v.records);
        assert_eq!(parsed[2].as_ref().unwrap().records, expected_d.records);
        assert_eq!(parsed[3].as_ref().unwrap().records, expected_v.records);
        assert!(parsed[4].is_err(), "corrupt blob must isolate its error");
    }
}
