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

/// Number of unique graph names prefetched per bounded boot-seed window.
/// Keeps peak host RAM bounded while providing enough parallelism across CPU
/// cores and hiding CPU decode/lower behind GPU `cuGraphInstantiate`/`Upload`.
pub(crate) const SEED_PREFETCH_WINDOW: usize = 8;

/// Number of unique graph names loaded per chunk in `logprobs_claim` boot
/// validation so peak host memory stays bounded while parallelizing across cores.
pub(crate) const LOGPROBS_LOAD_BATCH: usize = 16;

/// One loaded graph together with its optional rank-argument audit receipt.
pub(crate) struct LoadedGraph {
    pub(crate) graph: Arc<Graph>,
    pub(crate) audit: Option<OwnArgumentAudit>,
}

/// Outcome of prefetching one unique graph name from Payload-2 on a worker
/// thread before the main CUDA thread consumes it.
pub(crate) enum PrefetchedGraph {
    /// Decoded, parsed, and (for rank sessions) lowered directly from Payload-2.
    Ready(LoadedGraph),
    /// The graph's span is not a direct `MaterializeOp::Resource` step; the
    /// main thread falls back to `load_graph_for_launch`.
    NeedsFallback,
    /// Per-graph read/parse/lower error, isolated to this graph name.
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

/// Worker count reserved for background Payload-2 prefetch while the foreground
/// thread is instantiating CUDA graphs: enough to saturate decompression and
/// protobuf parsing without starving the CUDA driver thread.
pub(crate) fn prefetch_worker_budget() -> usize {
    let cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    (cpus / 2).clamp(1, 8)
}

/// Prefetch one window of unique graph names directly from an authenticated
/// [`Payload2`] view (and lower them against `lower_plan` for multi-rank
/// sessions) without borrowing [`Session`].
pub(crate) fn prefetch_payload2_window(
    p2: &Payload2,
    rank: Option<u32>,
    lower_plan: Option<&LowerPlan<'_>>,
    unique_names: &[String],
    cancel: &AtomicBool,
    max_workers: usize,
) -> Vec<PrefetchedGraph> {
    if unique_names.is_empty()
        || cancel.load(Ordering::Acquire)
        || crate::serve::shutdown::requested()
    {
        return Vec::new();
    }
    let name_refs: Vec<&str> = unique_names.iter().map(String::as_str).collect();
    match (rank, lower_plan) {
        (Some(rank_u32), Some(plan)) => {
            let raw = match p2.read_rank_graphs_direct(rank_u32, &name_refs, max_workers) {
                Ok(v) => v,
                Err(e) => {
                    let msg = e.to_string();
                    return (0..unique_names.len())
                        .map(|_| PrefetchedGraph::Err(anyhow::anyhow!("{msg}")))
                        .collect();
                }
            };
            if cancel.load(Ordering::Acquire) || crate::serve::shutdown::requested() {
                return Vec::new();
            }
            let mut ready_indices: Vec<usize> = Vec::with_capacity(raw.len());
            let mut ready_graphs: Vec<RankGraph> = Vec::with_capacity(raw.len());
            let mut out: Vec<Option<PrefetchedGraph>> = (0..raw.len()).map(|_| None).collect();
            for (idx, item) in raw.into_iter().enumerate() {
                match item {
                    Ok(Some(rg)) => {
                        ready_indices.push(idx);
                        ready_graphs.push(rg);
                    }
                    Ok(None) => out[idx] = Some(PrefetchedGraph::NeedsFallback),
                    Err(e) => out[idx] = Some(PrefetchedGraph::Err(e.into())),
                }
            }
            let lowered = plan.lower_batch_with_max_workers(&ready_graphs, max_workers);
            for (idx, res) in ready_indices.into_iter().zip(lowered) {
                out[idx] = Some(match res {
                    Ok(lg) => PrefetchedGraph::Ready(LoadedGraph {
                        graph: Arc::new(lg.graph),
                        audit: Some(lg.own_audit),
                    }),
                    Err(e) => PrefetchedGraph::Err(e.into()),
                });
            }
            out.into_iter()
                .map(|slot| slot.expect("every prefetch slot filled"))
                .collect()
        }
        _ => {
            let raw = match p2.read_graph_blobs_direct(&name_refs, max_workers) {
                Ok(v) => v,
                Err(e) => {
                    let msg = e.to_string();
                    return (0..unique_names.len())
                        .map(|_| PrefetchedGraph::Err(anyhow::anyhow!("{msg}")))
                        .collect();
                }
            };
            if cancel.load(Ordering::Acquire) || crate::serve::shutdown::requested() {
                return Vec::new();
            }
            let mut ready_indices: Vec<usize> = Vec::with_capacity(raw.len());
            let mut ready_blobs: Vec<Vec<u8>> = Vec::with_capacity(raw.len());
            let mut out: Vec<Option<PrefetchedGraph>> = (0..raw.len()).map(|_| None).collect();
            for (idx, item) in raw.into_iter().enumerate() {
                match item {
                    Ok(Some(bytes)) => {
                        ready_indices.push(idx);
                        ready_blobs.push(bytes);
                    }
                    Ok(None) => out[idx] = Some(PrefetchedGraph::NeedsFallback),
                    Err(e) => out[idx] = Some(PrefetchedGraph::Err(e.into())),
                }
            }
            let parsed = parse_blobs_parallel_with_max_workers(&ready_blobs, max_workers);
            for (idx, res) in ready_indices.into_iter().zip(parsed) {
                out[idx] = Some(match res {
                    Ok(graph) => PrefetchedGraph::Ready(LoadedGraph {
                        graph: Arc::new(graph),
                        audit: None,
                    }),
                    Err(e) => PrefetchedGraph::Err(e.into()),
                });
            }
            out.into_iter()
                .map(|slot| slot.expect("every prefetch slot filled"))
                .collect()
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

    let mut unique_results: Vec<Option<Result<LoadedGraph>>> = if let Some(context) = &s.rank_ctx {
        load_rank_batch_with_context(&mut s.pkg, meta, &s.pk, namespace, context, &unique_names)
            .into_iter()
            .map(Some)
            .collect()
    } else {
        let mut results: Vec<Option<Result<LoadedGraph>>> =
            (0..unique_names.len()).map(|_| None).collect();
        match s.pkg.graph_blobs_batch(meta, &s.pk, namespace, &unique_names) {
            Ok(raw_blobs) => {
                let mut ok_indices = Vec::with_capacity(raw_blobs.len());
                let mut ok_blobs = Vec::with_capacity(raw_blobs.len());
                for (u, res) in raw_blobs.into_iter().enumerate() {
                    match res {
                        Ok(bytes) => {
                            ok_indices.push(u);
                            ok_blobs.push(bytes);
                        }
                        Err(e) => results[u] = Some(Err(e.into())),
                    }
                }
                let cpus = std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(1)
                    .min(16);
                let parsed = parse_blobs_parallel_with_max_workers(&ok_blobs, cpus);
                for (u, res) in ok_indices.into_iter().zip(parsed) {
                    results[u] = Some(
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
                for result in &mut results {
                    *result = Some(Err(anyhow::anyhow!("{msg}")));
                }
            }
        }
        results
    };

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
    fn parse_blobs_parallel_matches_serial_graph_parse_bit_for_bit() {
        let graph = |to| Graph {
            records: vec![ember_core::Record::Edge(ember_core::Edge {
                from: 0,
                to,
                tag: [0; 8],
            })],
        };
        let a = graph(1).encode();
        let b = graph(2).encode();
        let first = Graph::parse(&a).unwrap();
        let second = Graph::parse(&b).unwrap();
        let blobs = vec![
            a.clone(),
            b.clone(),
            a,
            b,
            b"\x01\x00\x00\x00".to_vec(), // truncated bad blob stays isolated
        ];
        let parsed = parse_blobs_parallel_with_max_workers(&blobs, 4);
        assert_eq!(parsed.len(), 5);
        assert_eq!(parsed[0].as_ref().unwrap().records, first.records);
        assert_eq!(parsed[1].as_ref().unwrap().records, second.records);
        assert_eq!(parsed[2].as_ref().unwrap().records, first.records);
        assert_eq!(parsed[3].as_ref().unwrap().records, second.records);
        assert!(parsed[4].is_err(), "corrupt blob must isolate its error");
    }
}
