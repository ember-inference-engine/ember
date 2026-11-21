//! Graph construction and the decode/prefill kernel surface.
use super::*;
pub(crate) fn build_graph_with(
    s: &mut Session,
    g: &ember_core::Graph,
    name: &str,
    limit: usize,
    skip: &[usize],
    start: usize,
) -> Result<u64> {
    build_graph_with_attn(
        s, g, name, limit, skip, start, false, None, false, None, false,
    )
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
        // Integration-test seam for the earlier check's forced module failure: load an
        // image the driver rejects with CUDA_ERROR_INVALID_IMAGE. Every node
        // must then stay on the package's own split/combine pair.
        let image = if std::env::var("EMBER_DECODE_HEADS_BAD_IMAGE").is_ok() {
            b"not a PTX image\0".to_vec()
        } else {
            crate::decode_attn::image()
        };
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
/// driver-JIT'ed PTX `prefill_batch.ptx`, generated from packager's
/// `kernels/dsv41_fp8_gemv_phase3.cu`). A driver that will not load it leaves
/// every `dsv41_fp8_gemv_kernel` node on the publisher's kernel: the fallback
/// is the pre-change launch, never a broken one.
pub(crate) fn ember_prefill_batch_kernel(s: &mut Session) -> Option<ember_cuda::Function> {
    if !s.prefill_batch_tried {
        s.prefill_batch_tried = true;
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
        // Forced-failure seam: every decode node must stay on the package's
        // own kernels when the module cannot be loaded.
        let image = if std::env::var("EMBER_DECODE_BATCH_BAD_IMAGE").is_ok() {
            b"not a PTX image\0".to_vec()
        } else {
            crate::decode_batch::image()
        };
        match s.cuda.load_module(&image) {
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
/// is `bucket / 2, bucket]` (position 0 belongs to bucket 1). The split count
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
    buckets
        .iter()
        .map(|bucket| {
            let low = if *bucket <= 1 { 0 } else { bucket / 2 + 1 };
            let low_plan = decode_plan_for(s, g, low);
            let high_plan = decode_plan_for(s, g, *bucket);
            crate::decode_ladder::bucket_plan(
                (!low_plan.is_empty()).then_some(low_plan.geometry.as_str()),
                (!high_plan.is_empty()).then_some(high_plan.geometry.as_str()),
            )
        })
        .collect()
}

/// The full-input prefill attention the package's own cubin also exports.
///
/// A package's module is one cubin containing every packager kernel; the
/// catalog row the graph names is only the publisher's *choice*. For
/// head_dim 512 the publisher's `attn_paged_kernel` fallback walks the causal
/// range once per (row, head) with a block-wide reduction per key, while
/// `attn_prefill_kernel` in the same cubin walks it once per 8 rows with a
/// 32-position K/V tile in shared memory (measured 3.7-4.0x faster at
/// 4k-131k keys,.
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
    shift_state_base: bool,
) -> Result<u64> {
    // One launch-flag policy for the whole boot, resolved before any node is
    // recorded so an invalid EMBER_LAUNCH_FLAGS spelling fails here rather
    // than after thousands of CUDA calls. The driver-side flags are read by
    // the same resolver inside ember-cuda.
    let launch_flags = ember_cuda::launch_flags()?;
    // D2 every signed collective gets one departure-fence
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
    // Dense state base: the signed `decodeN` attention addresses compact row
    // `r` at `state_pool + layer_band + r * 0x2e7200`, while the concat writer
    // fills the staged one-based row. Move every attention base by one row
    // stride so row `r` reads the row the writer filled. This is one atomic
    // decision over every `UnifiedDecodeKernel` node: a malformed node, a
    // different stride or a base outside the state pool leaves the graph
    // exactly as the package signed it.
    let state_base = if shift_state_base {
        match crate::decode_state::shiftable(name) {
            Some(width) => match crate::decode_state::state_pool(&s.plan) {
                Some(pool) => match crate::decode_state::select(g, &s.dir.catalog, pool, width) {
                    Ok(patches) => {
                        serve_out!(
                            "[    OK    ] State base.  {name}: {} UnifiedDecodeKernel node(s) \
                             read state row r+1 (+{:#x})",
                            patches.len(),
                            crate::decode_state::STATE_ROW_STRIDE
                        );
                        Some(patches)
                    }
                    Err(refusal) => {
                        serve_err!(
                            "[  warn  ] State base.  {name} keeps the signed state base: {}",
                            refusal.reason()
                        );
                        None
                    }
                },
                None => {
                    serve_err!(
                        "[  warn  ] State base.  {name} has no mapped state_pool; keeping the \
                         signed state base"
                    );
                    None
                }
            },
            None => None,
        }
    } else {
        None
    };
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
                            if std::env::var("EMBER_TRACE_HEADS").is_ok() {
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
            s.modules
                .values()
                .find_map(|m| s.cuda.function(m, "bf16_gemv_row0_t64_kernel").ok())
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
                    crate::prefill_batch::is_gemv(&row.function)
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
        let devices: Vec<crate::logits_gather::DeviceRange<'_>> = s
            .dir
            .devices
            .iter()
            .map(|device| crate::logits_gather::DeviceRange {
                name: &device.name,
                va: device.va,
            })
            .collect();
        let selection = crate::logits_gather::plan_for(
            s.logits_gather_mode,
            s.logits_gather.as_ref(),
            g,
            &s.dir.catalog,
            &devices,
            name,
        );
        match selection {
            Ok(Some(selection)) => {
                for (site, refusal) in &selection.refusals {
                    serve_err!(
                        "[  warn  ] Logits gather. {name}: {} keeps the package's AllGatherHeads: {}",
                        site.label(),
                        refusal.reason()
                    );
                }
                if selection.is_empty() {
                    crate::logits_gather::record(s, name, crate::logits_gather::Route::Package);
                    if s.logits_gather_mode.fast()
                        && s.logits_gather.is_some()
                        && crate::logits_gather::covers(name, s.logits_gather.as_ref())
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
                if s.logits_gather_mode.fast()
                    && s.logits_gather.is_some()
                    && crate::logits_gather::covers(name, s.logits_gather.as_ref())
                {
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
    // the divergence the A1 re-run measured at the prefill sampling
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
    let mut gemv_used = 0usize;
    let graph = s.cuda.graph_create()?;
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
    // Edges index **records**, not kernel nodes: bind and meta records occupy
    // slots in the same index space (max edge index 1688 == 1595 + 90 + 5 - 1).
    let mut record_node: Vec<Option<u64>> = Vec::with_capacity(nn + nb + nm);
    // A record may emit a chain (the fast logits gather is four copy kernels
    // plus a rendezvous). Incoming edges must enter the first node and
    // outgoing edges leave the last, so the chain is a single record with an
    // internal order and the graph's dependencies stay intact.
    let mut record_first: Vec<Option<u64>> = Vec::with_capacity(nn + nb + nm);
    let mut arg_store: Vec<ember_cuda::AlignedArgs> = Vec::with_capacity(nn);
    let mut unresolved = 0usize;
    let mut nodes_added = 0usize;
    let mut skipped = Vec::new();
    let mut fences_added = 0usize;
    let mut attributes_applied = 0usize;
    let mut attribute_ids = std::collections::BTreeSet::new();

    for r in &g.records {
        match r {
            ember_core::Record::Edge(_) => continue,
            ember_core::Record::Node(node) => {
                let i = record_node.len();
                // A suffix launch (EMBER_SPLIT_*) skips everything before `start`
                // but still counts it, so kernel ordinals stay absolute.
                if nodes_added < start {
                    record_node.push(None);
                    record_first.push(None);
                    nodes_added += 1;
                    continue;
                }
                if skip.contains(&nodes_added) {
                    skipped.push(i);
                    record_node.push(None);
                    record_first.push(None);
                    nodes_added += 1;
                    continue;
                }
                let row = s.dir.catalog.get(node.catalog as usize).ok_or_else(|| {
                    anyhow::anyhow!("record {i}: catalog {} out of range", node.catalog)
                })?;
                let Some(module) = s.modules.get(&row.module) else {
                    unresolved += 1;
                    record_node.push(None);
                    record_first.push(None);
                    continue;
                };
                // A package's cubin carries every packager kernel, not only
                // the function its catalog names. For a 512-wide full-attention
                // prefill the lane kernel is the same computation with a shared
                // K/V tile; use it when the module exports it. The paged
                // fallback stays the answer for decode, sliding windows, and any
                // package whose cubin lacks the lane entry point.
                if let Some((plans, kernels)) = gather_plan.as_ref() {
                    if let Some(plan) = plans.iter().find(|plan| plan.index == i) {
                        let mut previous: Option<u64> = None;
                        let mut first: Option<u64> = None;
                        for destination in 0..crate::logits_gather::WORLD {
                            let args = plan.dst_args(destination);
                            let aligned = ember_cuda::AlignedArgs::new(&args)?;
                            let deps: Vec<u64> = previous.into_iter().collect();
                            let id = s
                                .cuda
                                .graph_add_kernel(
                                    graph,
                                    &deps,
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
                                    &aligned,
                                )
                                .map_err(|e| {
                                    anyhow::anyhow!(
                                        "record {i} fast logits gather dst {destination}: {e}"
                                    )
                                })?;
                            // The driver has copied the parameter values; the
                            // block itself must outlive the graph exec (see
                            // `Session::graph_args`), so keep it in the store.
                            arg_store.push(aligned);
                            if first.is_none() {
                                first = Some(id);
                            }
                            previous = Some(id);
                        }
                        let args = plan.rendezvous_args();
                        let aligned = ember_cuda::AlignedArgs::new(&args)?;
                        let last = s
                            .cuda
                            .graph_add_kernel(
                                graph,
                                previous.as_slice(),
                                &kernels.rendezvous,
                                crate::logits_gather::RENDEZVOUS_GRID.map(|n| n as u32),
                                crate::logits_gather::RENDEZVOUS_BLOCK.map(|n| n as u32),
                                0,
                                &aligned,
                            )
                            .map_err(|e| {
                                anyhow::anyhow!("record {i} fast logits gather rendezvous: {e}")
                            })?;
                        arg_store.push(aligned);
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
                                let Some(old_func) = s.cuda.function(module, &row.function).ok()
                                else {
                                    bail!("record {i}: the verification gather did not resolve");
                                };
                                let aligned = ember_cuda::AlignedArgs::new(&node.args)?;
                                let old_id = s
                                    .cuda
                                    .graph_add_kernel(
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
                                        &aligned,
                                    )
                                    .map_err(|e| {
                                        anyhow::anyhow!(
                                            "record {i} verification package gather: {e}"
                                        )
                                    })?;
                                arg_store.push(aligned);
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
                                let aligned = ember_cuda::AlignedArgs::new(&verify_args)?;
                                tail = s
                                    .cuda
                                    .graph_add_kernel(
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
                                        &aligned,
                                    )
                                    .map_err(|e| {
                                        anyhow::anyhow!(
                                            "record {i} logits verification compare: {e}"
                                        )
                                    })?;
                                arg_store.push(aligned);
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
                let lane_shape = if lane_attn && row.function == "attn_paged_kernel" {
                    lane_prefill_shape(&node.args)
                } else {
                    None
                };
                let lane_func =
                    lane_shape.and_then(|_| s.cuda.function(module, "attn_prefill_kernel").ok());
                let mut grid = node.grid;
                let mut block = node.block;
                let mut shared = node.shared;
                let mut lane_args: Option<Vec<Vec<u8>>> = None;
                let mut decode_args: Option<Vec<Vec<u8>>> = None;
                let mut decode_func = None;
                let mut gemv_args: Option<Vec<Vec<u8>>> = None;
                let mut gemv_func = None;
                let state_args: Option<Vec<Vec<u8>>> = state_base
                    .as_ref()
                    .and_then(|patches| patches.iter().find(|patch| patch.index == i))
                    .map(|patch| patch.args.clone());
                // A consumer of either claimed gather reads its replacement
                // buffer at the same offset. Only whole 8-byte arguments are
                // rewritten; the logits pointer is never inside a descriptor.
                // A node that reads both outputs has each plan's rewrites
                // merged: an argument a plan changed from the node's own value
                // is that plan's relocated address.
                let gather_consumer_args: Option<Vec<Vec<u8>>> =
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
                    });
                if let Some(args) = state_args.as_ref() {
                    if std::env::var("EMBER_TRACE_STATE_BASE").is_ok() {
                        let before = u64::from_le_bytes(
                            node.args[1].as_slice().try_into().unwrap_or([0u8; 8]),
                        );
                        let after =
                            u64::from_le_bytes(args[1].as_slice().try_into().unwrap_or([0u8; 8]));
                        serve_err!(
                            "[ state base ] node {i} cat[{}] {} a1 {before:#x} -> {after:#x}",
                            node.catalog,
                            row.function
                        );
                    }
                }
                let owned = owned_plan.as_ref();
                let owned_kernels = owned.map(|(_, kernels)| *kernels);
                let owned_split = owned.and_then(|(selection, _)| {
                    selection.split.iter().find(|patch| patch.index == i)
                });
                let owned_combine = owned.and_then(|(selection, _)| {
                    selection.combine.iter().find(|patch| patch.index == i)
                });
                let owned_gemv = owned.and_then(|(selection, _)| {
                    selection.gemv.iter().find(|patch| patch.index == i)
                });
                let view = decode_node_view(node, row);
                if let (Some(kernels), Some(patch)) = (owned_kernels, owned_gemv) {
                    gemv_func = Some(kernels.gemv);
                    gemv_args = Some(patch.args.clone());
                    grid = patch.grid;
                    block = patch.block;
                    shared = u64::from(patch.shared);
                }
                if let Some((kernel, patches)) = gemv_plan.as_ref() {
                    if crate::prefill_batch::is_gemv(&row.function) {
                        let patch = patches.get(gemv_used).ok_or_else(|| {
                            anyhow::anyhow!(
                                "record {i}: the GEMV plan has fewer patches than nodes"
                            )
                        })?;
                        gemv_used += 1;
                        gemv_func = Some(*kernel);
                        gemv_args = Some(patch.args.clone());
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
                    decode_args = Some(patch.args.clone());
                    kernels.split
                } else if let (Some(kernels), Some(patch)) = (owned_kernels, owned_combine) {
                    grid = patch.grid;
                    block = patch.block;
                    shared = u64::from(patch.shared);
                    decode_args = Some(patch.args.clone());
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
                        _ => match s.cuda.function(module, &row.function) {
                            Ok(f) => {
                                // The loaded cubin's parameter layout must equal
                                // the signed catalog widths: `cuFuncLoad` and
                                // `cuFuncGetParamInfo` in the official loader
                                // (`helios/src/runtime_package/mod.rs:717-741`).
                                // Only a package-resolved function is compared;
                                // an Ember-owned substitute has its own ABI.
                                // Checked once per catalog row.
                                if s.abi_checked.insert(node.catalog) {
                                    check_kernel_abi(
                                        &row.kinds,
                                        &row.module,
                                        &row.function,
                                        |index| s.cuda.func_param_info(&f, index),
                                    )?;
                                }
                                f
                            }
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
                        },
                    }
                };
                // M22 decode attention: the package's split-KV partial layout and
                // split axis, with one K/V tile staged for every query head of
                // the K/V head. The
                // split and its fold are patched from the same atomic selection;
                // if the module, geometry or band was rejected there is no plan
                // and both halves stay exactly as the package shipped them.
                // The phase-5 owned step owns the same two node names, so its
                // selection excludes M22 entirely.
                if owned_plan.is_none() {
                    if decode_request.is_some()
                        && decode_plan.is_none()
                        && std::env::var("EMBER_TRACE_HEADS").is_ok()
                    {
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
                            if std::env::var("EMBER_TRACE_HEADS").is_ok() {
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
                            if std::env::var("EMBER_TRACE_HEADS").is_ok() {
                                serve_err!(
                                    "[ heads ] node {nodes_added}: combine splits {} band {band:#x}",
                                    entry.splits
                                );
                            }
                        }
                    }
                }
                let row0_this_node = decode_request.is_some_and(|request| {
                    crate::decode_attn::gemv_rows(&view).is_some_and(|m| request.row0(name, m))
                });
                let func = match (gemv_func, gemv_row0, row.function.as_str()) {
                    (Some(f), _, _) => f,
                    (None, Some(f), "bf16_gemv_vec_t64_kernel") if row0_this_node => f,
                    _ => decode_func.unwrap_or(func),
                };
                // EMBER_DUMP_NODE=<ordinal>: resolve one node's arguments to
                // allocation + buffer, which is how a faulting kernel is named.
                let dump_hit = std::env::var("EMBER_DUMP_NODE").ok().is_some_and(|v| {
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
                        .any(|(a, b)| nodes_added >= a && nodes_added <= b)
                });
                // `EMBER_DUMP_BUFFER=<name>` narrows the same dump to the nodes that
                // touch one buffer: a graph has hundreds of launches, and the answer to
                // "who writes this word" is one of them.
                let dump_hit = dump_hit
                    && match std::env::var("EMBER_DUMP_BUFFER") {
                        Ok(want) => node.args.iter().any(|arg| {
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
                        Err(_) => true,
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
                                let words = match s.cuda.copy_dtoh(&mut peek, value) {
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
                    s.cuda.set_max_dynamic_smem(&func, shared as u32)?;
                }
                let args_ref: &[Vec<u8>] = gather_consumer_args
                    .as_deref()
                    .or(gemv_args.as_deref())
                    .or(lane_args.as_deref())
                    .or(decode_args.as_deref())
                    .or(state_args.as_deref())
                    .unwrap_or(node.args.as_slice());
                let aligned = ember_cuda::AlignedArgs::new(args_ref)?;
                let id =
                    s.cuda
                        .graph_add_kernel(
                            graph,
                            &[],
                            &func,
                            [grid[0] as u32, grid[1] as u32, grid[2] as u32],
                            [block[0] as u32, block[1] as u32, block[2] as u32],
                            shared as u32,
                            &aligned,
                        )
                        .map_err(|e| {
                            anyhow::anyhow!(
                    "record {i} cat[{}] {} {}: grid {:?} block {:?} smem {} args {:?}: {e}",
                    node.catalog, row.module, row.function, node.grid, node.block, node.shared,
                    node.args.iter().map(|a| a.len()).collect::<Vec<_>>())
                        })?;
                arg_store.push(aligned);
                // Probe commit a6a98e3b applies the captured node attributes by
                // default; `EMBER_LAUNCH_FLAGS=legacy` restores the pre-probe
                // behaviour (no attributes, instantiate/stream flags 0).
                // `EMBER_NO_LAUNCH_ATTRS` remains the narrow diagnostic guard
                // the tier-1 width-8 table was measured with (attributes only).
                if launch_flags.attributes_applied()
                    && std::env::var_os("EMBER_NO_LAUNCH_ATTRS").is_none()
                {
                    for slot in &node.slots {
                        s.cuda
                            .graph_set_kernel_attribute(id, slot.index, &slot.blob)?;
                        attributes_applied += 1;
                        attribute_ids.insert(slot.index);
                    }
                }
                let chained = gather_plan
                    .as_ref()
                    .is_some_and(|(plans, _)| plans.iter().any(|plan| plan.index == i));
                if !chained {
                    if let Some(capture) = s.capture.as_ref() {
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
                let src = match relocation.and_then(|entry| entry.src) {
                    Some(src) => src,
                    None => {
                        va_named(&s.dir, &b.src).ok_or_else(|| {
                            anyhow::anyhow!("record {i}: bind names unknown device {}", b.src)
                        })? + b.src_offset
                    }
                };
                let dst = match relocation.and_then(|entry| entry.dst) {
                    Some(dst) => dst,
                    None => {
                        va_named(&s.dir, &b.dst).ok_or_else(|| {
                            anyhow::anyhow!("record {i}: bind names unknown device {}", b.dst)
                        })? + b.dst_offset
                    }
                };
                let id = s.cuda.graph_add_memcpy(graph, &[], dst, src, b.size)?;
                record_node.push(Some(id));
                record_first.push(Some(id));
            }
            ember_core::Record::Memset(m) => {
                let i = record_node.len();
                let dst = va_named(&s.dir, &m.dst).ok_or_else(|| {
                    anyhow::anyhow!("record {i}: memset names unknown device {}", m.dst)
                })?;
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
                let honored = s.engram_ready_graphs.contains(name)
                    && s.engram_ready_events.contains(&wait.event);
                let id = if honored {
                    let event = s.readiness_event(&wait.event)?;
                    s.cuda.graph_add_event_wait(graph, &[], event)?
                } else {
                    if s.engram_ready_graphs.contains(name) {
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
                        s.cuda.graph_add_dependency(graph, from, to, None)?;
                    }
                }
            }
        }
    }
    serve_out!(
        "[    OK    ] Add records.  {} kernel nodes, {nb} binds, {nm} meta, {unresolved} unresolved  {:.1}s",
        nodes_added,
        t.elapsed().as_secs_f32()
    );
    serve_out!(
        "[    OK    ] Attributes.  {attributes_applied} cuGraphKernelNodeSetAttribute call(s), \
         ids {:?}; {}={}",
        attribute_ids.iter().copied().collect::<Vec<_>>(),
        ember_cuda::LAUNCH_FLAGS_ENV,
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
    if let Some((_, args)) = fence {
        arg_store.push(args);
    }

    let t = std::time::Instant::now();
    let mut edges = 0usize;
    let mut dangling = 0usize;
    let typed = ember_cuda::typed_edges_enabled();
    let mut annotated = 0usize;
    let chain = ember_core::graph::chain_selected(name);
    for e in g.edges().chain(&g.ordering(&skipped, chain)?) {
        match (
            record_node.get(e.from as usize).and_then(|x| *x),
            record_first.get(e.to as usize).and_then(|x| *x),
        ) {
            (Some(from), Some(to)) => {
                s.cuda.graph_add_dependency(graph, from, to, Some(e.tag))?;
                if typed && e.tag != [0; 8] {
                    annotated += 1;
                }
                edges += 1;
            }
            _ => dangling += 1,
        }
    }
    if typed {
        serve_out!(
            "[    OK    ] Add edges.  {edges}/{ne} ({dangling} dangling, {annotated} typed)  {:.1}s",
            t.elapsed().as_secs_f32()
        );
    } else {
        serve_out!(
            "[    OK    ] Add edges.  {edges}/{ne} ({dangling} dangling)  {:.1}s",
            t.elapsed().as_secs_f32()
        );
    }

    // The graph's own instantiate flags: the signed `GraphIndex.flags` word,
    // passed verbatim as the official loader does
    // (`helios/src/runtime_package/mod.rs:1011-1014`). A carrier that does not
    // model the word (format 4 and format 6) keeps the global policy, and
    // `EMBER_LAUNCH_FLAGS=legacy` keeps its diagnostic zero.
    let exec = match s.dir.graph(name).and_then(|row| row.flags) {
        Some(flags) if matches!(launch_flags, ember_cuda::LaunchFlags::Current) => {
            s.cuda.graph_instantiate_with_flags(graph, flags)?
        }
        _ => s.cuda.graph_instantiate(graph)?,
    };
    if let Some(capture) = s.capture.as_ref() {
        capture.register_exec(exec, graph);
    }
    // Keep every argument block alive: the graph nodes point at them.
    s.graph_args.append(&mut arg_store);
    let _ = (nn, ne, nb, nm);
    Ok(exec)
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
