//! Static and live per-rank VRAM accounting for DP4-EP4 boots.
//!
//! Two complementary views share this module:
//! - [`compute_memory_inventory`]: offline, zero-I/O breakdown of one rank's
//!   signed allocations (full-stored, partial-stored tails, pure scratch +
//!   top-16, 2 MiB VMM rounding waste), module cubin duplicate potential,
//!   kernel-catalog attributes, and captured graph node/edge totals. Surfaces
//!   under `ember plan --json` (`memory_inventory`) and one summary line in
//!   `ember plan`.
//! - Live rank-tagged `[    OK    ] Memory.  rank r/d ...` line formatters for
//!   cache mapping and per-tier / per-family / narrow-vs-wide graph seeding.
//!   Existing `[    OK    ] Load.`, `[    OK    ] Cache.`, and
//!   `[    OK    ] Graph seed.` line formats stay untouched for `tools/host-paths`.

use std::collections::{HashMap, HashSet};

use ember_core::manifest::{Directory, Memory};
use ember_core::payload2::ModuleResourceSummary;
use ember_core::plan::package_free_ranges;
use ember_core::LoadPlan;
use serde::Serialize;

/// Standard CUDA VMM physical allocation granularity on Hopper/Blackwell GPUs.
const VMM_GRANULARITY_BYTES: u64 = 2 << 20;

/// Conservative per-node graph resident-memory estimate matching
/// `crate::serve::ladder::GRAPH_BYTES_PER_NODE` (4 KiB/node).
const GRAPH_BYTES_PER_NODE: u64 = 4 << 10;

/// Maximum number of largest pure-scratch device allocations reported.
const TOP_PURE_SCRATCH_LIMIT: usize = 16;

const MIB: f64 = 1024.0 * 1024.0;
const GIB: f64 = 1024.0 * 1024.0 * 1024.0;

/// One pure-scratch (zero stored bytes) device allocation entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub(crate) struct ScratchAllocation {
    pub name: String,
    pub va: u64,
    pub size: u64,
    pub arena: usize,
}

/// Static allocation breakdown for one rank.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub(crate) struct AllocationInventory {
    pub device_count: usize,
    pub device_bytes: u64,
    pub vmm_2mib_rounded_bytes: u64,
    pub vmm_2mib_waste_bytes: u64,
    pub stored_bytes: u64,
    pub full_stored_count: usize,
    pub full_stored_bytes: u64,
    pub partial_stored_count: usize,
    pub partial_stored_bytes: u64,
    pub partial_free_tail_bytes: u64,
    pub pure_scratch_count: usize,
    pub pure_scratch_bytes: u64,
    pub runtime_sized_count: usize,
    pub mapped_host_count: usize,
    pub mapped_host_bytes: u64,
    pub peer_count: usize,
    pub peer_bytes: u64,
    pub top_pure_scratch: Vec<ScratchAllocation>,
}

/// Static module and Payload-2 cubin deduplication potential for one rank.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub(crate) struct ModuleInventory {
    pub total: usize,
    pub with_globals: usize,
    pub global_free: usize,
    pub unreferenced_global_free: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub unique_cubin_digests: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub duplicate_cubins: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub duplicate_global_free: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub duplicate_global_free_same_attrs: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_decoded_bytes: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub duplicate_decoded_bytes: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub duplicate_global_free_decoded_bytes: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub duplicate_global_free_same_attrs_decoded_bytes: Option<u64>,
}

/// Static kernel-catalog summary for one rank.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub(crate) struct CatalogInventory {
    pub rows: usize,
    pub rows_with_attrs: usize,
    pub total_attrs: usize,
    pub zero_value_attrs: usize,
    pub unique_module_refs: usize,
    pub has_all_gather_heads: bool,
    pub has_bf16_gemv_vec_t64: bool,
}

/// Static captured-graph census for one rank.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub(crate) struct GraphInventory {
    pub total: usize,
    pub narrow: usize,
    pub wide: usize,
    pub no_mtp: usize,
    pub total_non_edge_records: u64,
    pub total_edge_records: u64,
    pub estimated_resident_bytes: u64,
}

/// Complete offline per-rank memory inventory surfaced by `ember plan --json`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub(crate) struct MemoryInventory {
    pub allocations: AllocationInventory,
    pub modules: ModuleInventory,
    pub catalog: CatalogInventory,
    pub graphs: GraphInventory,
}

type ModuleCatalogSig<'a> = Vec<(&'a str, Vec<(u32, i32)>)>;

fn canonical_module_sigs(dir: &Directory) -> HashMap<&str, ModuleCatalogSig<'_>> {
    let mut by_module: HashMap<&str, ModuleCatalogSig<'_>> = HashMap::new();
    for row in &dir.catalog {
        let attrs: Vec<(u32, i32)> = row.attrs.iter().map(|a| (a.id, a.value)).collect();
        by_module
            .entry(row.module.as_str())
            .or_default()
            .push((row.function.as_str(), attrs));
    }
    for sig in by_module.values_mut() {
        sig.sort_unstable();
    }
    by_module
}

/// Compute a static per-rank [`MemoryInventory`] strictly from signed in-memory
/// metadata (zero payload I/O, zero GPU calls).
pub(crate) fn compute_memory_inventory(
    plan: &LoadPlan,
    dir: &Directory,
    p2_modules: Option<&[ModuleResourceSummary]>,
) -> MemoryInventory {
    let device_extents: HashMap<&str, &[ember_core::manifest::Extent]> = dir
        .devices
        .iter()
        .map(|d| (d.name.as_str(), d.extents.as_slice()))
        .collect();

    let mut allocs = AllocationInventory::default();
    let mut pure_scratch: Vec<ScratchAllocation> = Vec::new();
    for a in &plan.allocations {
        if a.memory == Memory::Peer {
            allocs.peer_count += 1;
            allocs.peer_bytes = allocs.peer_bytes.saturating_add(a.size);
            continue;
        }
        if a.is_mapped_host() {
            allocs.mapped_host_count += 1;
            allocs.mapped_host_bytes = allocs.mapped_host_bytes.saturating_add(a.size);
            continue;
        }
        if a.size == 0 {
            allocs.runtime_sized_count += 1;
            continue;
        }
        allocs.device_count += 1;
        allocs.device_bytes = allocs.device_bytes.saturating_add(a.size);
        let rounded = a
            .size
            .div_ceil(VMM_GRANULARITY_BYTES)
            .saturating_mul(VMM_GRANULARITY_BYTES);
        allocs.vmm_2mib_rounded_bytes = allocs.vmm_2mib_rounded_bytes.saturating_add(rounded);
        allocs.vmm_2mib_waste_bytes = allocs
            .vmm_2mib_waste_bytes
            .saturating_add(rounded.saturating_sub(a.size));
        allocs.stored_bytes = allocs.stored_bytes.saturating_add(a.stored);

        let free_bytes = device_extents
            .get(a.name.as_str())
            .map(|extents| {
                package_free_ranges(a.size, extents)
                    .into_iter()
                    .fold(0u64, |acc, (s, e)| acc.saturating_add(e.saturating_sub(s)))
            })
            .unwrap_or_else(|| a.size.saturating_sub(a.stored));

        if free_bytes == a.size {
            allocs.pure_scratch_count += 1;
            allocs.pure_scratch_bytes = allocs.pure_scratch_bytes.saturating_add(a.size);
            pure_scratch.push(ScratchAllocation {
                name: a.name.clone(),
                va: a.va,
                size: a.size,
                arena: a.arena,
            });
        } else if free_bytes == 0 {
            allocs.full_stored_count += 1;
            allocs.full_stored_bytes = allocs.full_stored_bytes.saturating_add(a.size);
        } else {
            allocs.partial_stored_count += 1;
            allocs.partial_stored_bytes = allocs.partial_stored_bytes.saturating_add(a.size);
            allocs.partial_free_tail_bytes =
                allocs.partial_free_tail_bytes.saturating_add(free_bytes);
        }
    }
    pure_scratch.sort_by(|l, r| r.size.cmp(&l.size).then_with(|| l.name.cmp(&r.name)));
    pure_scratch.truncate(TOP_PURE_SCRATCH_LIMIT);
    allocs.top_pure_scratch = pure_scratch;

    let mut referenced_modules: HashSet<&str> = HashSet::with_capacity(dir.modules.len());
    let mut rows_with_attrs = 0usize;
    let mut total_attrs = 0usize;
    let mut zero_value_attrs = 0usize;
    let mut has_bf16_gemv_vec_t64 = false;
    for row in &dir.catalog {
        referenced_modules.insert(row.module.as_str());
        if !row.attrs.is_empty() {
            rows_with_attrs += 1;
            total_attrs += row.attrs.len();
            zero_value_attrs += row.attrs.iter().filter(|a| a.value == 0).count();
        }
        if row.function == "bf16_gemv_vec_t64_kernel" {
            has_bf16_gemv_vec_t64 = true;
        }
    }
    let catalog = CatalogInventory {
        rows: dir.catalog.len(),
        rows_with_attrs,
        total_attrs,
        zero_value_attrs,
        unique_module_refs: referenced_modules.len(),
        has_all_gather_heads: crate::logits_gather::catalog_has_gather(&dir.catalog),
        has_bf16_gemv_vec_t64,
    };

    let with_globals = dir.modules.iter().filter(|m| !m.globals.is_empty()).count();
    let global_free = dir.modules.len().saturating_sub(with_globals);
    let unreferenced_global_free = dir
        .modules
        .iter()
        .filter(|m| m.globals.is_empty() && !referenced_modules.contains(m.name.as_str()))
        .count();

    let mut modules = ModuleInventory {
        total: dir.modules.len(),
        with_globals,
        global_free,
        unreferenced_global_free,
        ..ModuleInventory::default()
    };

    if let Some(summaries) = p2_modules {
        let sigs = canonical_module_sigs(dir);
        let empty_sig: ModuleCatalogSig<'_> = Vec::new();
        let mut seen_all: HashSet<(u64, u32, &[[u8; 32]])> =
            HashSet::with_capacity(summaries.len());
        let mut seen_gf: HashSet<(u64, u32, &[[u8; 32]])> = HashSet::with_capacity(summaries.len());
        let mut seen_gf_sig: HashSet<((u64, u32, &[[u8; 32]]), &ModuleCatalogSig<'_>)> =
            HashSet::with_capacity(summaries.len());
        let mut total_decoded = 0u64;
        let mut dup_all = 0usize;
        let mut dup_all_bytes = 0u64;
        let mut dup_gf = 0usize;
        let mut dup_gf_bytes = 0u64;
        let mut dup_gf_sig = 0usize;
        let mut dup_gf_sig_bytes = 0u64;
        for m in summaries {
            total_decoded = total_decoded.saturating_add(m.decoded_nbytes);
            let key = (m.decoded_nbytes, m.chunk_nbytes, m.chunk_sha256.as_slice());
            if !seen_all.insert(key) {
                dup_all += 1;
                dup_all_bytes = dup_all_bytes.saturating_add(m.decoded_nbytes);
            }
            if !m.has_globals {
                if !seen_gf.insert(key) {
                    dup_gf += 1;
                    dup_gf_bytes = dup_gf_bytes.saturating_add(m.decoded_nbytes);
                }
                let sig = sigs.get(m.name.as_str()).unwrap_or(&empty_sig);
                if !seen_gf_sig.insert((key, sig)) {
                    dup_gf_sig += 1;
                    dup_gf_sig_bytes = dup_gf_sig_bytes.saturating_add(m.decoded_nbytes);
                }
            }
        }
        modules.unique_cubin_digests = Some(seen_all.len());
        modules.duplicate_cubins = Some(dup_all);
        modules.duplicate_global_free = Some(dup_gf);
        modules.duplicate_global_free_same_attrs = Some(dup_gf_sig);
        modules.total_decoded_bytes = Some(total_decoded);
        modules.duplicate_decoded_bytes = Some(dup_all_bytes);
        modules.duplicate_global_free_decoded_bytes = Some(dup_gf_bytes);
        modules.duplicate_global_free_same_attrs_decoded_bytes = Some(dup_gf_sig_bytes);
    }

    let mut narrow = 0usize;
    let mut no_mtp = 0usize;
    let mut total_non_edge = 0u64;
    let mut total_edge = 0u64;
    for g in &dir.graphs {
        if ember_core::strip_narrow_graph_prefix(&g.name).is_some() {
            narrow += 1;
        }
        if g.name.ends_with("-no-mtp") {
            no_mtp += 1;
        }
        total_non_edge = total_non_edge.saturating_add(g.non_edge_records);
        total_edge = total_edge.saturating_add(g.edge_records);
    }
    let graphs = GraphInventory {
        total: dir.graphs.len(),
        narrow,
        wide: dir.graphs.len().saturating_sub(narrow),
        no_mtp,
        total_non_edge_records: total_non_edge,
        total_edge_records: total_edge,
        estimated_resident_bytes: total_non_edge.saturating_mul(GRAPH_BYTES_PER_NODE),
    };

    MemoryInventory {
        allocations: allocs,
        modules,
        catalog,
        graphs,
    }
}

/// Concise one-line text summary appended to `ember plan`.
pub(crate) fn format_plan_summary_line(inv: &MemoryInventory) -> String {
    let dup_note = match (
        inv.modules.duplicate_global_free_same_attrs,
        inv.modules.duplicate_global_free_same_attrs_decoded_bytes,
    ) {
        (Some(n), Some(bytes)) => format!("  dup_gf_cubins {n} ({:.2} MiB)", bytes as f64 / MIB),
        _ => String::new(),
    };
    format!(
        "memory: device {:.2} GiB (stored {:.2} GiB, pure_scratch {} / {:.1} MiB, \
         partial_tail {:.1} MiB, vmm_waste {:.1} MiB)  unref_gf_modules {}{}  \
         graphs {} (narrow {}, wide {}, no_mtp {}, est {:.1} MiB)  all_gather_heads {}",
        inv.allocations.device_bytes as f64 / GIB,
        inv.allocations.stored_bytes as f64 / GIB,
        inv.allocations.pure_scratch_count,
        inv.allocations.pure_scratch_bytes as f64 / MIB,
        inv.allocations.partial_free_tail_bytes as f64 / MIB,
        inv.allocations.vmm_2mib_waste_bytes as f64 / MIB,
        inv.modules.unreferenced_global_free,
        dup_note,
        inv.graphs.total,
        inv.graphs.narrow,
        inv.graphs.wide,
        inv.graphs.no_mtp,
        inv.graphs.estimated_resident_bytes as f64 / MIB,
        inv.catalog.has_all_gather_heads,
    )
}

/// One-based `r/d` rank tag matching existing session/serve boot log lines.
pub(crate) fn rank_tag(rank: usize, degree: usize) -> String {
    format!("{}/{}", rank + 1, degree.max(1))
}

/// Format the optional CUDA graph async-allocator pool suffix from
/// [`ember_cuda::GraphMemStats`].
pub(crate) fn format_graph_pool(
    stats: Option<ember_cuda::GraphMemStats>,
    trimmed_pool_bytes: u64,
    reclaimed_vram_bytes: u64,
) -> String {
    let Some(s) = stats else {
        return String::new();
    };
    let trim = if trimmed_pool_bytes > 0 || reclaimed_vram_bytes > 0 {
        format!(
            " (trimmed {:.1} MiB pool, +{:.1} MiB free)",
            trimmed_pool_bytes as f64 / MIB,
            reclaimed_vram_bytes as f64 / MIB,
        )
    } else {
        String::new()
    };
    format!(
        " | graph_pool used {:.1}/{:.1} MiB, reserved {:.1}/{:.1} MiB{trim}",
        s.used_current as f64 / MIB,
        s.used_high as f64 / MIB,
        s.reserved_current as f64 / MIB,
        s.reserved_high as f64 / MIB,
    )
}

/// Outcome of querying and optionally trimming CUDA's per-device graph memory
/// pool after a boot graph stage (startup tuning, pre-catalogue ladders, or
/// catalogue tier 1/2).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct StageTrimOutcome {
    pub free_after: Option<u64>,
    pub graph_pool: Option<ember_cuda::GraphMemStats>,
    pub trimmed_pool_bytes: u64,
    pub reclaimed_vram_bytes: u64,
}

/// Pure testable state machine for probing `graph_mem_stats`, trimming when
/// `reclaimable() > 0`, and re-probing free VRAM and pool stats.
pub(crate) fn probe_and_trim_graph_pool(
    mut mem_info: impl FnMut() -> Option<u64>,
    mut graph_stats: impl FnMut() -> Option<ember_cuda::GraphMemStats>,
    mut trim: impl FnMut() -> bool,
) -> StageTrimOutcome {
    let free_before_trim = mem_info();
    let stats_before = graph_stats();
    if let Some(before) = stats_before {
        if before.reclaimable() > 0 && trim() {
            let stats_after = graph_stats().unwrap_or(before);
            let free_after_trim = mem_info().or(free_before_trim);
            let trimmed_pool_bytes = before
                .reserved_current
                .saturating_sub(stats_after.reserved_current);
            let reclaimed_vram_bytes = match (free_before_trim, free_after_trim) {
                (Some(b), Some(a)) => a.saturating_sub(b),
                _ => 0,
            };
            return StageTrimOutcome {
                free_after: free_after_trim,
                graph_pool: Some(stats_after),
                trimmed_pool_bytes,
                reclaimed_vram_bytes,
            };
        }
    }
    StageTrimOutcome {
        free_after: free_before_trim,
        graph_pool: stats_before,
        trimmed_pool_bytes: 0,
        reclaimed_vram_bytes: 0,
    }
}

/// Format a companion rank-tagged `[    OK    ] Memory.  rank r/d <stage>: ...`
/// line covering free VRAM delta and CUDA graph-pool attributes.
pub(crate) fn format_stage_memory_line(
    rank: usize,
    degree: usize,
    stage: &str,
    detail: &str,
    free_before: Option<u64>,
    outcome: StageTrimOutcome,
) -> String {
    let free_span = match (free_before, outcome.free_after) {
        (Some(before), Some(after)) => {
            if before >= after {
                format!(
                    " | free {:.2} -> {:.2} GiB (delta -{:.1} MiB)",
                    before as f64 / GIB,
                    after as f64 / GIB,
                    (before - after) as f64 / MIB,
                )
            } else {
                format!(
                    " | free {:.2} -> {:.2} GiB (delta +{:.1} MiB)",
                    before as f64 / GIB,
                    after as f64 / GIB,
                    (after - before) as f64 / MIB,
                )
            }
        }
        (None, Some(after)) => format!(" | free {:.2} GiB", after as f64 / GIB),
        _ => String::new(),
    };
    let pool = format_graph_pool(
        outcome.graph_pool,
        outcome.trimmed_pool_bytes,
        outcome.reclaimed_vram_bytes,
    );
    format!(
        "[    OK    ] Memory.  rank {} {stage}: {detail}{free_span}{pool}",
        rank_tag(rank, degree),
    )
}

/// Probe `cuda`, trim unreferenced pages from its graph memory pool whenever
/// `reclaimable() > 0`, and emit one rank-tagged `[    OK    ] Memory.` line
/// (silent on non-CUDA stub builds where neither probe returns data).
pub(crate) fn trim_and_log_graph_stage(
    cuda: &ember_cuda::Cuda,
    rank: usize,
    degree: usize,
    stage: &str,
    detail: &str,
    free_before: Option<u64>,
) {
    let outcome = probe_and_trim_graph_pool(
        || cuda.mem_info().ok().map(|(free, _total)| free),
        || cuda.graph_mem_stats().ok(),
        || cuda.graph_mem_trim().is_ok(),
    );
    if free_before.is_none() && outcome.free_after.is_none() && outcome.graph_pool.is_none() {
        return;
    }
    serve_out!(
        "{}",
        format_stage_memory_line(rank, degree, stage, detail, free_before, outcome)
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_inventory_matches_real_abi5_gemma4_manifest() {
        let manifest = std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../fixtures/abi5-gemma4-e2b-manifest.bin"
        ))
        .expect("committed ABI5 manifest fixture");
        // Wrap the bare `flare.manifest` fixture in a minimal safetensors
        // envelope with `flare.locations` (field 1 varint = format version 2)
        // so `Package::open` executes the exact production Payload-2 parser.
        let locations: &[u8] = &[0x08, 0x02];
        let m_len = manifest.len();
        let l_end = m_len + locations.len();
        let header = serde_json::to_vec(&serde_json::json!({
            "__metadata__": { "format": "flare-payload" },
            "flare.manifest": {
                "dtype": "U8",
                "shape": [m_len],
                "data_offsets": [0, m_len],
            },
            "flare.locations": {
                "dtype": "U8",
                "shape": [locations.len()],
                "data_offsets": [m_len, l_end],
            },
        }))
        .expect("serialize safetensors header");
        let tmp_path = std::env::temp_dir().join(format!(
            "ember-vram-ledger-gemma4-{}.safetensors",
            std::process::id()
        ));
        let mut container = Vec::with_capacity(8 + header.len() + l_end);
        container.extend_from_slice(&(header.len() as u64).to_le_bytes());
        container.extend_from_slice(&header);
        container.extend_from_slice(&manifest);
        container.extend_from_slice(locations);
        std::fs::write(&tmp_path, &container).expect("write temp container");
        let pkg = ember_core::Package::open(&tmp_path).expect("open wrapped ABI5 fixture");
        let _ = std::fs::remove_file(&tmp_path);
        let raw = pkg.manifest_raw.clone();
        let man = pkg.metadata_of(&raw).expect("parse payload2 metadata");
        let view = ember_core::rank::plan_rank(&man, None).expect("plan rank 0");
        let p2_mods = man
            .as_payload2()
            .expect("payload2 fixture")
            .rank_view(0)
            .expect("rank 0 view")
            .module_summaries();
        let inv = compute_memory_inventory(&view.load.plan, &view.load.directory, Some(&p2_mods));

        assert_eq!(inv.modules.total, 1_500);
        assert_eq!(inv.modules.global_free, 638);
        assert_eq!(inv.modules.with_globals, 862);
        assert_eq!(inv.modules.duplicate_cubins, Some(229));
        assert_eq!(inv.modules.duplicate_global_free, Some(182));
        assert_eq!(inv.modules.duplicate_global_free_same_attrs, Some(182));
        assert_eq!(inv.allocations.pure_scratch_count, 46);
        assert_eq!(inv.allocations.pure_scratch_bytes, 1_980 * 1024 * 1024);
        assert!(inv.allocations.top_pure_scratch.len() <= TOP_PURE_SCRATCH_LIMIT);
        assert!(!inv.catalog.has_all_gather_heads);
        assert_eq!(inv.graphs.narrow + inv.graphs.wide, inv.graphs.total);

        let line = format_plan_summary_line(&inv);
        assert!(line.contains("pure_scratch 46 / 1980.0 MiB"), "{line}");
        assert!(line.contains("dup_gf_cubins 182"), "{line}");
    }

    #[test]
    fn probe_and_trim_skips_when_clean_and_reports_reclaimed_pool_bytes() {
        let mut trims = 0usize;
        let clean = ember_cuda::GraphMemStats {
            used_current: 32 << 20,
            used_high: 32 << 20,
            reserved_current: 32 << 20,
            reserved_high: 32 << 20,
        };
        let out = probe_and_trim_graph_pool(
            || Some(2 << 30),
            || Some(clean),
            || {
                trims += 1;
                true
            },
        );
        assert_eq!(trims, 0, "no trim when reserved == used");
        assert_eq!(out.trimmed_pool_bytes, 0);
        assert_eq!(out.reclaimed_vram_bytes, 0);

        let before = ember_cuda::GraphMemStats {
            used_current: 0,
            used_high: 128 << 20,
            reserved_current: 128 << 20,
            reserved_high: 128 << 20,
        };
        let after = ember_cuda::GraphMemStats {
            used_current: 0,
            used_high: 128 << 20,
            reserved_current: 0,
            reserved_high: 128 << 20,
        };
        let mut step = 0usize;
        let mut free_step = 0usize;
        let out = probe_and_trim_graph_pool(
            || {
                free_step += 1;
                Some(if free_step == 1 {
                    (2 << 30) - (128 << 20)
                } else {
                    2 << 30
                })
            },
            || {
                step += 1;
                Some(if step == 1 { before } else { after })
            },
            || {
                trims += 1;
                true
            },
        );
        assert_eq!(trims, 1);
        assert_eq!(out.trimmed_pool_bytes, 128 << 20);
        assert_eq!(out.reclaimed_vram_bytes, 128 << 20);
        assert_eq!(out.free_after, Some(2 << 30));

        let line = format_stage_memory_line(
            2,
            4,
            "startup-tuning",
            "163 graph(s) destroyed",
            Some(2 << 30),
            out,
        );
        assert!(line.starts_with("[    OK    ] Memory.  rank 3/4 startup-tuning:"));
        assert!(
            line.contains("trimmed 128.0 MiB pool, +128.0 MiB free"),
            "{line}"
        );
    }

    #[test]
    fn pre_cache_trim_reports_only_observed_free_memory_not_pool_slack() {
        let before = ember_cuda::GraphMemStats {
            used_current: 64 << 20,
            used_high: 64 << 20,
            reserved_current: 192 << 20,
            reserved_high: 192 << 20,
        };
        let after = ember_cuda::GraphMemStats {
            reserved_current: 96 << 20,
            ..before
        };
        let mut stats = [before, after].into_iter();
        let mut free = [1024 << 20, 1056 << 20].into_iter();
        let outcome = probe_and_trim_graph_pool(|| free.next(), || stats.next(), || true);
        assert_eq!(outcome.trimmed_pool_bytes, 96 << 20);
        assert_eq!(outcome.reclaimed_vram_bytes, 32 << 20);
        assert_eq!(outcome.free_after, Some(1056 << 20));
        assert_eq!(outcome.graph_pool, Some(after));
    }
}
