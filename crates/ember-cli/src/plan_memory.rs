//! Offline, CPU-only VRAM & host-RAM capacity planner (`ember plan-memory`).
//!
//! Opens a package or bare manifest without initializing CUDA or touching a
//! device, runs the exact static `vram_ledger`, `kv_plane_ledger`,
//! `serve::kv_boot` snapshot/overflow sizing, and Engram table accounting, and
//! projects per-rank and fleet KV page/token capacity plus host-RAM fit against
//! operator-supplied hardware budgets (`Refs #2334`, parity with
//! `inference#928`).

use std::path::Path;

use anyhow::{Context, Result};
use ember_core::{Metadata, Package, ParallelismContract};
use serde::Serialize;

use crate::contract_stage::PackageContracts;
use crate::mtp_serve::{PackageEligibility, SpeculativeCatalog};
use crate::publisher_key;
use crate::serve::{
    auto_snapshot_rows_cap_with_host_overflow, batch_cap_with_spec, cache_state_rows_for,
    configured_snapshots_for, decode_width, device_overflow_reserve_bytes_for_boot,
    device_overflow_rows_for_boot, plan_host_overflow_rows, session_cache_auto_pool,
    virtual_ring_reply_rows_allowed, DEFAULT_SNAPSHOT_OVERFLOW_ROWS, TRANSFER_ROWS,
};
use crate::session::kv_plane_ledger;
use crate::vram_ledger::compute_memory_inventory;

const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
const DEFAULT_PAGE_TOKENS_FALLBACK: u64 = 128;

/// Engram host-RAM placement mode modeled by `ember plan-memory`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, clap::ValueEnum)]
#[serde(rename_all = "snake_case")]
pub(crate) enum PlanEngramMode {
    /// Load every declared Engram table into host RAM (default serving mode).
    Full,
    /// Skip Engram tables (`--engram skip`, zero Engram host RAM).
    Skip,
}

/// Hardware and serving-flag overrides supplied to [`plan_memory_report`].
#[derive(Debug, Clone)]
pub(crate) struct PlanMemoryArgs {
    pub(crate) vram_gib: f64,
    pub(crate) vram_margin_gib: f64,
    pub(crate) host_ram_gib: Option<f64>,
    pub(crate) kv_budget_gib: Option<f64>,
    pub(crate) max_batch: Option<usize>,
    pub(crate) snapshot_rows: u64,
    pub(crate) host_tier_gib: f64,
    pub(crate) host_overflow_rows: u64,
    pub(crate) engram_mode: PlanEngramMode,
    pub(crate) rank: Option<usize>,
    pub(crate) all_ranks: bool,
    pub(crate) require_content_id: bool,
    pub(crate) defer_byte_proof: bool,
    pub(crate) paranoid: bool,
}

impl Default for PlanMemoryArgs {
    fn default() -> Self {
        Self {
            vram_gib: 96.0,
            vram_margin_gib: 1.5,
            host_ram_gib: None,
            kv_budget_gib: None,
            max_batch: None,
            snapshot_rows: 0,
            host_tier_gib: 0.0,
            host_overflow_rows: 0,
            engram_mode: PlanEngramMode::Full,
            rank: None,
            all_ranks: false,
            require_content_id: false,
            defer_byte_proof: false,
            paranoid: false,
        }
    }
}

/// One declared Engram table's host-RAM footprint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub(crate) struct EngramTableMemory {
    pub(crate) layer: u32,
    pub(crate) rows: u64,
    pub(crate) selected_rows: u64,
    pub(crate) weights_bytes: u64,
    pub(crate) scales_bytes: u64,
    pub(crate) total_bytes: u64,
    pub(crate) encoding: String,
}

/// Per-rank static VRAM, KV projection, and host-memory breakdown.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub(crate) struct RankMemoryPlan {
    pub(crate) rank: usize,
    pub(crate) degree: usize,
    pub(crate) target_vram_bytes: u64,
    pub(crate) vram_margin_bytes: u64,
    pub(crate) weights_bytes: u64,
    pub(crate) scratch_bytes: u64,
    pub(crate) vmm_2mib_rounded_bytes: u64,
    pub(crate) vmm_2mib_waste_bytes: u64,
    pub(crate) estimated_graph_bytes: u64,
    pub(crate) mapped_host_bytes: u64,
    pub(crate) peer_bytes: u64,
    pub(crate) effective_batch: usize,
    pub(crate) state_row_bytes: u64,
    pub(crate) declared_state_rows: u64,
    pub(crate) effective_state_rows: u64,
    pub(crate) snapshot_cap_applied: u64,
    pub(crate) state_vram_bytes: u64,
    pub(crate) device_overflow_rows: u64,
    pub(crate) device_overflow_vram_bytes: u64,
    pub(crate) fixed_vram_bytes: u64,
    pub(crate) kv_plane_count: usize,
    pub(crate) kv_page_bytes: u64,
    pub(crate) page_tokens: u64,
    pub(crate) page_tokens_source: String,
    pub(crate) declared_kv_pages: u64,
    pub(crate) available_kv_vram_bytes: u64,
    pub(crate) projected_kv_pages: u64,
    pub(crate) projected_kv_tokens: u64,
    pub(crate) max_concurrent_tokens_per_lane: u64,
    pub(crate) headroom_vram_bytes: i64,
    pub(crate) engram_tables: Vec<EngramTableMemory>,
    pub(crate) engram_ram_bytes: u64,
    pub(crate) host_tier_bytes: u64,
    pub(crate) host_overflow_bytes: u64,
    pub(crate) vram_fits: bool,
}

/// Fleet-level aggregate memory projection across all modeled ranks.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub(crate) struct FleetMemorySummary {
    pub(crate) world_size: usize,
    pub(crate) dp_world_size: usize,
    pub(crate) ep_world_size: usize,
    pub(crate) is_dp_ep: bool,
    pub(crate) fleet_concurrency: usize,
    pub(crate) fleet_kv_pages: u64,
    pub(crate) fleet_kv_tokens: u64,
    pub(crate) total_vram_bytes: u64,
    pub(crate) total_fixed_vram_bytes: u64,
    pub(crate) total_kv_vram_bytes: u64,
    pub(crate) total_engram_ram_bytes: u64,
    pub(crate) total_host_tier_bytes: u64,
    pub(crate) total_host_overflow_bytes: u64,
    pub(crate) total_mapped_host_bytes: u64,
    pub(crate) total_host_ram_bytes: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) target_host_ram_bytes: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) host_ram_fits: Option<bool>,
    pub(crate) vram_fits: bool,
    pub(crate) fits: bool,
}

/// Complete offline `ember plan-memory` report.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub(crate) struct MemoryPlanReport {
    pub(crate) model_id: String,
    pub(crate) parallelism: String,
    pub(crate) max_sequence_tokens: u64,
    pub(crate) engram_mode: PlanEngramMode,
    pub(crate) ranks: Vec<RankMemoryPlan>,
    pub(crate) fleet: FleetMemorySummary,
    pub(crate) warnings: Vec<String>,
}

fn gib_to_bytes(gib: f64, flag: &str) -> Result<u64> {
    if !gib.is_finite() || gib < 0.0 {
        anyhow::bail!("{flag} must be a non-negative finite number of GiB");
    }
    Ok((gib * GIB).round() as u64)
}

fn format_gib(bytes: u64) -> String {
    format!("{:.2} GiB", bytes as f64 / GIB)
}

fn format_signed_gib(bytes: i64) -> String {
    format!("{:+.2} GiB", bytes as f64 / GIB)
}

/// Build an offline CPU-only [`MemoryPlanReport`] for a package or bare
/// manifest blob without initializing CUDA.
pub(crate) fn plan_memory_report(
    manifest: &Path,
    publisher: Option<&Path>,
    receipt_cache: Option<&Path>,
    args: &PlanMemoryArgs,
) -> Result<MemoryPlanReport> {
    let target_vram_bytes = gib_to_bytes(args.vram_gib, "--vram-gib")?;
    if target_vram_bytes == 0 {
        anyhow::bail!("--vram-gib must be greater than zero");
    }
    let vram_margin_bytes = gib_to_bytes(args.vram_margin_gib, "--vram-margin-gib")?;
    let target_host_ram_bytes = args
        .host_ram_gib
        .map(|g| gib_to_bytes(g, "--host-ram-gib"))
        .transpose()?;
    let kv_budget_bytes = args
        .kv_budget_gib
        .map(|g| gib_to_bytes(g, "--kv-budget-gib"))
        .transpose()?;
    let host_tier_bytes = gib_to_bytes(args.host_tier_gib, "--host-tier-gib")?;

    let manifest = Package::primary_path(manifest);
    let mut pkg = None;
    let raw = {
        let mut f = std::fs::File::open(&manifest)
            .with_context(|| format!("open {}", manifest.display()))?;
        let mut first = [0u8; 8];
        let n = std::io::Read::read(&mut f, &mut first)?;
        let looks_container =
            n == 8 && u64::from_le_bytes(first) > 0 && u64::from_le_bytes(first) < 1 << 24;
        if looks_container {
            let p = Package::open(&manifest)?;
            let raw = p.manifest_raw.clone();
            pkg = Some(p);
            raw
        } else {
            std::fs::read(&manifest)?
        }
    };
    let man = match &pkg {
        Some(p) => p.metadata_of(&raw)?,
        None => Metadata::parse(&raw, u64::MAX)?,
    };
    if args.require_content_id && ember_core::content::read(&man)?.is_none() {
        anyhow::bail!(
            "manifest has no content_id and --require-content-id was requested \
             (legacy package; re-cut it to obtain a content identity)"
        );
    }

    let mut _byte_pass_held = None;
    if man.as_payload2().is_some() {
        let publisher = publisher.ok_or_else(|| {
            anyhow::anyhow!(
                "payload-format-2 packages must be authenticated before planning memory; \
                 pass --publisher"
            )
        })?;
        let key = publisher_key(publisher)?;
        let pkg = pkg.as_ref().expect("opened above");
        if args.defer_byte_proof {
            let payload2 = pkg.payload2_shared().expect("a payload-2 package");
            _byte_pass_held = Some(payload2.foreground_hold());
            payload2.admit(&key, ember_core::payload2::AdmissionOptions::fast())?;
            eprintln!(
                "[  warn  ] --defer-byte-proof: signatures and structure verified; stored \
                 payload bytes were NOT verified"
            );
        } else {
            crate::readonly::admit_readonly(
                pkg,
                &key,
                &manifest,
                publisher,
                receipt_cache,
                args.paranoid,
            )?;
        }
    }

    let parallelism = man.parallelism()?;
    let p2 = man.as_payload2();
    let contracts = PackageContracts::load_signed(&manifest, &man).ok();
    let total_ranks = man.ranks().max(1);
    let rank_indices: Vec<usize> = if args.all_ranks {
        (0..total_ranks).collect()
    } else if let Some(rank) = args.rank {
        vec![rank]
    } else {
        vec![0]
    };

    let model_id = contracts
        .as_ref()
        .map(|c| c.serving_model_id.as_str())
        .filter(|id| !id.is_empty())
        .or_else(|| p2.map(|p| p.model_id.as_str()).filter(|id| !id.is_empty()))
        .map(str::to_string)
        .unwrap_or_else(|| {
            manifest
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| "unknown".to_string())
        });
    let max_sequence_tokens = contracts
        .as_ref()
        .map(|c| c.max_sequence_tokens)
        .filter(|&t| t > 0)
        .or_else(|| p2.map(|p| p.max_sequence_tokens).filter(|&t| t > 0))
        .unwrap_or(0);
    let serving_page_tokens = contracts
        .as_ref()
        .map(|c| c.serving_page_tokens)
        .filter(|&t| t > 0)
        .or_else(|| p2.map(|p| p.page_tokens).filter(|&t| t > 0))
        .unwrap_or(0);
    let model_page_tokens = contracts
        .as_ref()
        .map(|c| c.model.cache.page_tokens)
        .filter(|&t| t > 0)
        .unwrap_or(0);
    let (page_tokens, page_tokens_source) = if serving_page_tokens > 0 {
        (serving_page_tokens, "serving_contract".to_string())
    } else if model_page_tokens > 0 {
        (model_page_tokens, "model_contract".to_string())
    } else {
        (DEFAULT_PAGE_TOKENS_FALLBACK, "default_128".to_string())
    };
    let mtp_catalog =
        contracts
            .as_ref()
            .and_then(|c| match SpeculativeCatalog::classify(&c.model) {
                PackageEligibility::Eligible(cat) => Some(cat),
                _ => None,
            });
    let execution_block = mtp_catalog
        .as_ref()
        .and_then(|cat| cat.abi6().then(|| cat.execution_rows()));
    let format6_engram = match &man {
        ember_core::Metadata::V6(f6) => ember_core::engram::EngramCatalog::from_format6_index(
            f6.index,
            &f6.data,
            f6.payload_len,
        )
        .ok()
        .flatten(),
        _ => None,
    };

    let mut ranks = Vec::with_capacity(rank_indices.len());
    let mut warnings = Vec::new();
    for rank_idx in rank_indices {
        let req_rank = if total_ranks > 1 || args.rank.is_some() {
            Some(rank_idx)
        } else {
            None
        };
        let view = ember_core::rank::plan_rank(&man, req_rank)
            .map_err(|error| anyhow::anyhow!("{error}"))?;
        if let Some(p2) = p2 {
            p2.preflight_for_rank(view.selection.rank as u32)?;
        } else {
            man.preflight()?;
        }
        let plan = &view.load.plan;
        let kv_ledger = kv_plane_ledger(plan);
        let p2_rank = p2.and_then(|p| p.rank_view(view.selection.rank as u32).ok());
        let p2_modules = p2_rank.map(ember_core::payload2::Payload2RankView::module_summaries);
        let inv = compute_memory_inventory(plan, &view.load.directory, p2_modules.as_deref());

        let declared_concurrency = contracts
            .as_ref()
            .map(|c| c.serving_concurrency)
            .filter(|&c| c > 0)
            .unwrap_or_else(|| plan.concurrency.max(1)) as usize;
        let requested_batch = args
            .max_batch
            .filter(|&b| b > 0)
            .unwrap_or(declared_concurrency);
        let effective_batch = if parallelism.is_dp_ep() {
            let lockstep_dense = contracts.as_ref().and_then(|c| {
                c.model
                    .graphs
                    .iter()
                    .filter(|g| g.kind == crate::contract_stage::kind::DECODE)
                    .filter_map(|g| g.name.strip_prefix("decode")?.parse::<usize>().ok())
                    .filter(|&w| w > 0)
                    .max()
            });
            let fused_spec = mtp_catalog
                .as_ref()
                .and_then(|cat| cat.graphs().iter().map(|g| g.graph.batch).max());
            match lockstep_dense.or(fused_spec).filter(|&w| w > 0) {
                Some(width) => declared_concurrency.min(requested_batch).min(width).max(1),
                None => declared_concurrency.min(requested_batch).max(1),
            }
        } else {
            let dense_width = contracts.as_ref().and_then(|c| decode_width(&c.model));
            let spec_width = mtp_catalog.as_ref().map(SpeculativeCatalog::max_batch);
            batch_cap_with_spec(
                declared_concurrency,
                dense_width,
                spec_width,
                requested_batch,
            )
        };

        let has_page_tables = plan.buffers.iter().any(|b| b.name == "page_tables");
        let auto_pool_initial = session_cache_auto_pool(
            0,
            true,
            contracts.is_some(),
            model_page_tokens,
            serving_page_tokens,
            has_page_tables,
        );
        let declared_state_rows = kv_ledger.state_rows.max(p2.map_or(0, |p| p.state_rows));
        let state_row_bytes = kv_ledger.state_row_bytes;
        let declared_snapshots = contracts
            .as_ref()
            .map(|c| c.serving_snapshots)
            .filter(|&s| s > 0)
            .or_else(|| p2.map(|p| p.snapshots).filter(|&s| s > 0))
            .unwrap_or(declared_state_rows);
        let want_overflow = state_row_bytes > 0 && kv_ledger.count > 0;
        let has_restore_graph = contracts.as_ref().is_some_and(|c| {
            c.model
                .graphs
                .iter()
                .any(|g| g.kind == crate::contract_stage::kind::RESTORE)
        });
        let has_resume_graph = contracts
            .as_ref()
            .is_some_and(|c| crate::contract_stage::resume_graph_name(&c.model).is_some());
        let plan_reply_rows = virtual_ring_reply_rows_allowed(
            false,
            true,
            true,
            auto_pool_initial,
            has_restore_graph,
            has_resume_graph,
            mtp_catalog.is_some(),
            declared_snapshots > TRANSFER_ROWS as u64,
            true,
        );
        let effective_host_overflow_rows = match args.host_ram_gib {
            Some(gib) if gib > 0.0 && state_row_bytes > 0 => plan_host_overflow_rows(
                args.host_overflow_rows,
                state_row_bytes,
                Some((gib * GIB) as u64),
                view.selection.degree,
            ),
            _ => args.host_overflow_rows,
        };
        let auto_cap = auto_snapshot_rows_cap_with_host_overflow(
            declared_snapshots,
            args.snapshot_rows,
            effective_batch,
            execution_block,
            auto_pool_initial,
            if want_overflow && plan_reply_rows {
                effective_host_overflow_rows
            } else {
                0
            },
        );
        let effective_cap = if args.snapshot_rows > 0 {
            args.snapshot_rows
        } else {
            auto_cap
        };
        let effective_snapshots = configured_snapshots_for(
            declared_snapshots,
            effective_cap,
            effective_batch,
            execution_block,
        );
        let effective_state_rows = match cache_state_rows_for(
            true,
            effective_batch,
            effective_snapshots,
            usize::from(auto_pool_initial),
            true,
            execution_block,
        ) {
            Ok(Some(sr)) => {
                if declared_state_rows > 0 {
                    sr.rows.min(declared_state_rows)
                } else {
                    sr.rows
                }
            }
            Ok(None) | Err(_) => declared_state_rows,
        };
        let state_vram_bytes = effective_state_rows.saturating_mul(state_row_bytes);

        let weights_bytes = inv.allocations.full_stored_bytes.saturating_add(
            inv.allocations
                .partial_stored_bytes
                .saturating_sub(inv.allocations.partial_free_tail_bytes),
        );
        let scratch_bytes = inv
            .allocations
            .pure_scratch_bytes
            .saturating_add(inv.allocations.partial_free_tail_bytes);
        let base_fixed = inv
            .allocations
            .vmm_2mib_rounded_bytes
            .saturating_add(inv.graphs.estimated_resident_bytes)
            .saturating_add(state_vram_bytes);
        let free_before_overflow = target_vram_bytes.saturating_sub(base_fixed);
        let device_overflow_rows = if want_overflow {
            device_overflow_rows_for_boot(
                DEFAULT_SNAPSHOT_OVERFLOW_ROWS,
                effective_host_overflow_rows,
            )
        } else {
            0
        };
        let device_overflow_vram_bytes = device_overflow_reserve_bytes_for_boot(
            want_overflow,
            (state_row_bytes > 0).then_some(state_row_bytes),
            Some(free_before_overflow),
            vram_margin_bytes,
            effective_host_overflow_rows,
        );
        let fixed_vram_bytes = base_fixed
            .saturating_add(device_overflow_vram_bytes)
            .saturating_add(vram_margin_bytes);
        let raw_available_kv = target_vram_bytes.saturating_sub(fixed_vram_bytes);
        let available_kv_vram_bytes = match kv_budget_bytes {
            Some(cap) => raw_available_kv.min(cap),
            None => raw_available_kv,
        };
        let projected_kv_pages = if kv_ledger.count > 0 && kv_ledger.page_bytes > 0 {
            let from_vram = available_kv_vram_bytes / kv_ledger.page_bytes;
            if kv_ledger.declared_pages > 0 {
                from_vram.min(kv_ledger.declared_pages)
            } else {
                from_vram
            }
        } else {
            0
        };
        let projected_kv_tokens = projected_kv_pages.saturating_mul(page_tokens);
        let max_concurrent_tokens_per_lane = projected_kv_tokens / (effective_batch.max(1) as u64);
        let headroom_vram_bytes = target_vram_bytes as i64 - fixed_vram_bytes as i64;
        let vram_fits = fixed_vram_bytes < target_vram_bytes
            && (kv_ledger.count == 0 || projected_kv_pages > 0);

        let engram_tables: Vec<EngramTableMemory> = match args.engram_mode {
            PlanEngramMode::Skip => Vec::new(),
            PlanEngramMode::Full => {
                if let Some(engram) = p2_rank
                    .and_then(|rv| rv.engram.as_ref())
                    .or_else(|| p2.and_then(|p| p.engram.as_ref()))
                {
                    engram
                        .tables
                        .iter()
                        .map(|t| EngramTableMemory {
                            layer: t.layer,
                            rows: t.rows,
                            selected_rows: t.selected_rows,
                            weights_bytes: t.weights_bytes,
                            scales_bytes: t.scales_bytes,
                            total_bytes: t.weights_bytes.saturating_add(t.scales_bytes),
                            encoding: t.encoding_label().to_string(),
                        })
                        .collect()
                } else if let Some(catalog) = format6_engram.as_ref() {
                    catalog
                        .tables
                        .iter()
                        .map(|t| EngramTableMemory {
                            layer: t.layer,
                            rows: t.rows,
                            selected_rows: t.selected.rows,
                            weights_bytes: t.weights.bytes,
                            scales_bytes: t.scales.bytes,
                            total_bytes: t.weights.bytes.saturating_add(t.scales.bytes),
                            encoding: match t.encoding {
                                ember_core::engram::Encoding::Fp8E4m3E8m0 => "fp8_e4m3_e8m0",
                                ember_core::engram::Encoding::Nvfp4E4m3Global => {
                                    "nvfp4_e4m3_global"
                                }
                            }
                            .to_string(),
                        })
                        .collect()
                } else {
                    Vec::new()
                }
            }
        };
        let engram_ram_bytes = engram_tables
            .iter()
            .fold(0u64, |acc, t| acc.saturating_add(t.total_bytes));
        let host_overflow_bytes = effective_host_overflow_rows.saturating_mul(state_row_bytes);

        if inv.allocations.vmm_2mib_waste_bytes >= 512 << 20 {
            warnings.push(format!(
                "rank {}: 2 MiB VMM alignment rounding wastes {}",
                view.selection.rank,
                format_gib(inv.allocations.vmm_2mib_waste_bytes)
            ));
        }
        if !vram_fits {
            warnings.push(format!(
                "rank {}: fixed VRAM {} exceeds target {} (headroom {})",
                view.selection.rank,
                format_gib(fixed_vram_bytes),
                format_gib(target_vram_bytes),
                format_signed_gib(headroom_vram_bytes)
            ));
        } else if max_sequence_tokens > 0 && projected_kv_tokens < max_sequence_tokens {
            warnings.push(format!(
                "rank {}: projected KV capacity ({} tokens) is below declared max_sequence_tokens ({})",
                view.selection.rank, projected_kv_tokens, max_sequence_tokens
            ));
        }

        ranks.push(RankMemoryPlan {
            rank: view.selection.rank,
            degree: view.selection.degree,
            target_vram_bytes,
            vram_margin_bytes,
            weights_bytes,
            scratch_bytes,
            vmm_2mib_rounded_bytes: inv.allocations.vmm_2mib_rounded_bytes,
            vmm_2mib_waste_bytes: inv.allocations.vmm_2mib_waste_bytes,
            estimated_graph_bytes: inv.graphs.estimated_resident_bytes,
            mapped_host_bytes: inv.allocations.mapped_host_bytes,
            peer_bytes: inv.allocations.peer_bytes,
            effective_batch,
            state_row_bytes,
            declared_state_rows,
            effective_state_rows,
            snapshot_cap_applied: effective_cap,
            state_vram_bytes,
            device_overflow_rows,
            device_overflow_vram_bytes,
            fixed_vram_bytes,
            kv_plane_count: kv_ledger.count,
            kv_page_bytes: kv_ledger.page_bytes,
            page_tokens,
            page_tokens_source: page_tokens_source.clone(),
            declared_kv_pages: kv_ledger.declared_pages,
            available_kv_vram_bytes,
            projected_kv_pages,
            projected_kv_tokens,
            max_concurrent_tokens_per_lane,
            headroom_vram_bytes,
            engram_tables,
            engram_ram_bytes,
            host_tier_bytes,
            host_overflow_bytes,
            vram_fits,
        });
    }

    let fleet = summarize_fleet(&ranks, &parallelism, total_ranks, target_host_ram_bytes);
    if fleet.host_ram_fits == Some(false) {
        warnings.push(format!(
            "host RAM required ({}) exceeds target ({})",
            format_gib(fleet.total_host_ram_bytes),
            format_gib(target_host_ram_bytes.unwrap_or(0))
        ));
    }

    Ok(MemoryPlanReport {
        model_id,
        parallelism: parallelism.summary(),
        max_sequence_tokens,
        engram_mode: args.engram_mode,
        ranks,
        fleet,
        warnings,
    })
}

fn summarize_fleet(
    ranks: &[RankMemoryPlan],
    parallelism: &ParallelismContract,
    world_size: usize,
    target_host_ram_bytes: Option<u64>,
) -> FleetMemorySummary {
    let is_dp_ep = parallelism.is_dp_ep();
    let dp_world_size = if is_dp_ep {
        parallelism.dp_world_size.max(1)
    } else {
        1
    };
    let ep_world_size = if is_dp_ep {
        parallelism.ep_world_size.max(1)
    } else {
        1
    };
    let scale = if ranks.len() == world_size {
        1usize
    } else {
        world_size
    };
    let per_rank_batch = ranks.first().map_or(1, |r| r.effective_batch);
    let fleet_concurrency = if is_dp_ep {
        per_rank_batch.saturating_mul(dp_world_size)
    } else {
        per_rank_batch
    };
    let (fleet_kv_pages, fleet_kv_tokens) = if is_dp_ep {
        let sum_pages: u64 = ranks
            .iter()
            .fold(0u64, |acc, r| acc.saturating_add(r.projected_kv_pages))
            .saturating_mul(scale as u64);
        let sum_tokens: u64 = ranks
            .iter()
            .fold(0u64, |acc, r| acc.saturating_add(r.projected_kv_tokens))
            .saturating_mul(scale as u64);
        (sum_pages, sum_tokens)
    } else {
        let min_pages = ranks
            .iter()
            .map(|r| r.projected_kv_pages)
            .min()
            .unwrap_or(0);
        let min_tokens = ranks
            .iter()
            .map(|r| r.projected_kv_tokens)
            .min()
            .unwrap_or(0);
        (min_pages, min_tokens)
    };
    let sum_scaled = |f: fn(&RankMemoryPlan) -> u64| -> u64 {
        ranks
            .iter()
            .fold(0u64, |acc, r| acc.saturating_add(f(r)))
            .saturating_mul(scale as u64)
    };
    let total_vram_bytes = sum_scaled(|r| r.target_vram_bytes);
    let total_fixed_vram_bytes = sum_scaled(|r| r.fixed_vram_bytes);
    let total_kv_vram_bytes = sum_scaled(|r| r.available_kv_vram_bytes);
    let total_engram_ram_bytes = sum_scaled(|r| r.engram_ram_bytes);
    let total_host_tier_bytes = sum_scaled(|r| r.host_tier_bytes);
    let total_host_overflow_bytes = sum_scaled(|r| r.host_overflow_bytes);
    let total_mapped_host_bytes = sum_scaled(|r| r.mapped_host_bytes);
    let total_host_ram_bytes = total_engram_ram_bytes
        .saturating_add(total_host_tier_bytes)
        .saturating_add(total_host_overflow_bytes)
        .saturating_add(total_mapped_host_bytes);
    let vram_fits = ranks.iter().all(|r| r.vram_fits);
    let host_ram_fits = target_host_ram_bytes.map(|cap| total_host_ram_bytes <= cap);
    let fits = vram_fits && host_ram_fits.unwrap_or(true);

    FleetMemorySummary {
        world_size,
        dp_world_size,
        ep_world_size,
        is_dp_ep,
        fleet_concurrency,
        fleet_kv_pages,
        fleet_kv_tokens,
        total_vram_bytes,
        total_fixed_vram_bytes,
        total_kv_vram_bytes,
        total_engram_ram_bytes,
        total_host_tier_bytes,
        total_host_overflow_bytes,
        total_mapped_host_bytes,
        total_host_ram_bytes,
        target_host_ram_bytes,
        host_ram_fits,
        vram_fits,
        fits,
    }
}

/// CLI entrypoint for `ember plan-memory`.
pub(crate) fn plan_memory_cmd(
    manifest: &Path,
    publisher: Option<&Path>,
    receipt_cache: Option<&Path>,
    json: bool,
    args: &PlanMemoryArgs,
) -> Result<()> {
    let report = plan_memory_report(manifest, publisher, receipt_cache, args)?;
    if json {
        println!("{}", serde_json::to_string_pretty(&report)?);
        return Ok(());
    }
    print_report(&report);
    Ok(())
}

fn print_report(report: &MemoryPlanReport) {
    println!("model           {}", report.model_id);
    println!("parallelism     {}", report.parallelism);
    if report.max_sequence_tokens > 0 {
        println!("max_seq_tokens  {}", report.max_sequence_tokens);
    }
    println!(
        "verdict         {}",
        if report.fleet.fits {
            "FITS"
        } else {
            "EXCEEDS_BUDGET"
        }
    );
    for r in &report.ranks {
        println!();
        println!(
            "rank {}/{} (target VRAM {}, margin {}, batch {})",
            r.rank,
            r.degree,
            format_gib(r.target_vram_bytes),
            format_gib(r.vram_margin_bytes),
            r.effective_batch,
        );
        println!(
            "  weights+scratch  {} VMM-rounded (weights {}, scratch {}, 2MiB waste {})",
            format_gib(r.vmm_2mib_rounded_bytes),
            format_gib(r.weights_bytes),
            format_gib(r.scratch_bytes),
            format_gib(r.vmm_2mib_waste_bytes),
        );
        println!(
            "  graphs+state     graphs {}, state {} ({} rows x {} B), dev-overflow {} ({} rows)",
            format_gib(r.estimated_graph_bytes),
            format_gib(r.state_vram_bytes),
            r.effective_state_rows,
            r.state_row_bytes,
            format_gib(r.device_overflow_vram_bytes),
            r.device_overflow_rows,
        );
        println!(
            "  fixed VRAM       {}  (available for KV {}, headroom {})",
            format_gib(r.fixed_vram_bytes),
            format_gib(r.available_kv_vram_bytes),
            format_signed_gib(r.headroom_vram_bytes),
        );
        println!(
            "  KV projection    {} page(s) x {} tok/page ({}) = {} tokens (~{} tok/lane @ B={}) [{} plane(s), {} B/page]",
            r.projected_kv_pages,
            r.page_tokens,
            r.page_tokens_source,
            r.projected_kv_tokens,
            r.max_concurrent_tokens_per_lane,
            r.effective_batch,
            r.kv_plane_count,
            r.kv_page_bytes,
        );
        if !r.engram_tables.is_empty() {
            println!(
                "  engram RAM       {} across {} table(s)",
                format_gib(r.engram_ram_bytes),
                r.engram_tables.len()
            );
        }
    }
    println!();
    println!(
        "fleet ({} rank(s), concurrency {}): KV {} page(s) / {} tokens | fixed VRAM {} / {} | host RAM {}",
        report.fleet.world_size,
        report.fleet.fleet_concurrency,
        report.fleet.fleet_kv_pages,
        report.fleet.fleet_kv_tokens,
        format_gib(report.fleet.total_fixed_vram_bytes),
        format_gib(report.fleet.total_vram_bytes),
        format_gib(report.fleet.total_host_ram_bytes),
    );
    if !report.warnings.is_empty() {
        println!("warnings:");
        for w in &report.warnings {
            println!("  - {w}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn fixture(name: &str) -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures")
            .join(name)
    }

    #[test]
    fn plan_memory_runs_offline_on_real_gb202_and_payload2_packages() {
        let args = PlanMemoryArgs {
            vram_gib: 96.0,
            vram_margin_gib: 1.5,
            host_ram_gib: Some(256.0),
            host_tier_gib: 16.0,
            ..PlanMemoryArgs::default()
        };
        let gb202 = plan_memory_report(&fixture("gb202-manifest.bin"), None, None, &args)
            .expect("plan_memory_report on gb202-manifest.bin");
        assert_eq!(gb202.ranks.len(), 1);
        assert_eq!(
            gb202.max_sequence_tokens, 262_144,
            "gb202 signed serving contract declares 262,144 max_sequence_tokens"
        );
        let r = &gb202.ranks[0];
        assert_eq!(
            r.page_tokens, 64,
            "gb202 signed contract declares 64-token KV pages"
        );
        assert!(
            r.effective_state_rows <= 119,
            "gb202 signed snapshots=118 must not over-report 135 state-pool rows (got {})",
            r.effective_state_rows
        );
        assert!(r.vmm_2mib_rounded_bytes > 0, "gb202 device allocs");
        assert!(
            r.weights_bytes + r.scratch_bytes <= r.vmm_2mib_rounded_bytes,
            "weights + scratch must not double-count partial_free_tail_bytes"
        );
        assert!(r.kv_plane_count > 0, "gb202 kv planes");
        assert!(r.kv_page_bytes > 0, "gb202 kv page bytes");
        assert!(r.projected_kv_pages > 0, "gb202 projected kv pages");
        assert!(r.vram_fits, "gb202 should fit in 96 GiB");
        assert_eq!(gb202.fleet.host_ram_fits, Some(true));
        assert!(gb202.fleet.fits);

        // Payload-2 packages require publisher authentication before planning.
        let p2_err = plan_memory_report(&fixture("abi5-ple-spec.safetensors"), None, None, &args)
            .expect_err("payload2 without --publisher must refuse")
            .to_string();
        assert!(
            p2_err.contains("must be authenticated"),
            "unexpected refusal: {p2_err}"
        );

        // Authenticated single-rank Payload-2 package plans cleanly offline.
        let p2_args = PlanMemoryArgs {
            defer_byte_proof: true,
            ..args
        };
        let p2 = plan_memory_report(
            &fixture("abi5-ple-spec.safetensors"),
            Some(&fixture("publisher-abi5-fixture.json")),
            None,
            &p2_args,
        )
        .expect("authenticated single-rank payload2 plan-memory");
        assert_eq!(p2.ranks.len(), 1);
        assert!(p2.ranks[0].vmm_2mib_rounded_bytes > 0);
        assert!(p2.ranks[0].vram_fits);
        assert!(p2.fleet.fits);
    }

    #[test]
    fn plan_memory_reports_oom_when_vram_or_host_ram_budget_is_too_small() {
        let tight_vram = PlanMemoryArgs {
            vram_gib: 0.5,
            vram_margin_gib: 0.25,
            ..PlanMemoryArgs::default()
        };
        let oom = plan_memory_report(&fixture("gb202-manifest.bin"), None, None, &tight_vram)
            .expect("report succeeds even on OOM verdict");
        assert!(!oom.ranks[0].vram_fits);
        assert!(!oom.fleet.fits);
        assert!(
            oom.warnings.iter().any(|w| w.contains("exceeds target")),
            "expected VRAM warning, got {:?}",
            oom.warnings
        );

        let tight_host = PlanMemoryArgs {
            vram_gib: 96.0,
            host_ram_gib: Some(1.0),
            host_tier_gib: 8.0,
            ..PlanMemoryArgs::default()
        };
        let host_oom = plan_memory_report(&fixture("gb202-manifest.bin"), None, None, &tight_host)
            .expect("host OOM report");
        assert!(host_oom.fleet.vram_fits);
        assert_eq!(host_oom.fleet.host_ram_fits, Some(false));
        assert!(!host_oom.fleet.fits);
    }

    #[test]
    fn plan_memory_honors_kv_budget_cap_and_multi_rank_payload2_all_ranks() {
        let capped = PlanMemoryArgs {
            vram_gib: 96.0,
            kv_budget_gib: Some(1.0),
            ..PlanMemoryArgs::default()
        };
        let uncapped = PlanMemoryArgs {
            vram_gib: 96.0,
            kv_budget_gib: None,
            ..PlanMemoryArgs::default()
        };
        let rep_cap =
            plan_memory_report(&fixture("gb202-manifest.bin"), None, None, &capped).unwrap();
        let rep_uncap =
            plan_memory_report(&fixture("gb202-manifest.bin"), None, None, &uncapped).unwrap();
        assert!(rep_cap.ranks[0].available_kv_vram_bytes <= (1u64 << 30));
        assert!(rep_cap.ranks[0].projected_kv_pages <= rep_uncap.ranks[0].projected_kv_pages);

        // Multi-rank Payload-2 package with --all-ranks authenticates and plans every rank.
        let p2_args = PlanMemoryArgs {
            vram_gib: 96.0,
            all_ranks: true,
            defer_byte_proof: true,
            ..PlanMemoryArgs::default()
        };
        let p2_report = plan_memory_report(
            &fixture("abi5-ple-spec-tp2.safetensors"),
            Some(&fixture("publisher-abi5-fixture.json")),
            None,
            &p2_args,
        )
        .expect("two-rank payload2 plan-memory");
        assert_eq!(p2_report.ranks.len(), 2);
        assert_eq!(p2_report.fleet.world_size, 2);
        assert_eq!(p2_report.ranks[0].rank, 0);
        assert_eq!(p2_report.ranks[1].rank, 1);
    }

    #[test]
    fn fleet_summary_sums_dp_ep_kv_and_replicates_tp_kv() {
        let base_rank = RankMemoryPlan {
            rank: 0,
            degree: 4,
            target_vram_bytes: 96 << 30,
            vram_margin_bytes: 1 << 30,
            weights_bytes: 70 << 30,
            scratch_bytes: 4 << 30,
            vmm_2mib_rounded_bytes: 74 << 30,
            vmm_2mib_waste_bytes: 0,
            estimated_graph_bytes: 2 << 30,
            mapped_host_bytes: 0,
            peer_bytes: 0,
            effective_batch: 64,
            state_row_bytes: 3 << 20,
            declared_state_rows: 1024,
            effective_state_rows: 160,
            snapshot_cap_applied: 96,
            state_vram_bytes: 480 << 20,
            device_overflow_rows: 16,
            device_overflow_vram_bytes: 48 << 20,
            fixed_vram_bytes: 78 << 30,
            kv_plane_count: 1,
            kv_page_bytes: 113_920,
            page_tokens: 128,
            page_tokens_source: "contract".to_string(),
            declared_kv_pages: 100_000,
            available_kv_vram_bytes: 18 << 30,
            projected_kv_pages: 50_000,
            projected_kv_tokens: 50_000 * 128,
            max_concurrent_tokens_per_lane: (50_000 * 128) / 64,
            headroom_vram_bytes: 18 << 30,
            engram_tables: Vec::new(),
            engram_ram_bytes: 20 << 30,
            host_tier_bytes: 16 << 30,
            host_overflow_bytes: 0,
            vram_fits: true,
        };
        let dp_ep = ParallelismContract {
            attention: ember_core::parallelism::AttentionParallel::Dp,
            experts: ember_core::parallelism::ExpertParallel::Ep,
            dp_world_size: 4,
            ep_world_size: 4,
            ..ParallelismContract::tp_default(4)
        };
        let tp4 = ParallelismContract::tp_default(4);
        let dp_fleet =
            summarize_fleet(std::slice::from_ref(&base_rank), &dp_ep, 4, Some(512 << 30));
        assert!(dp_fleet.is_dp_ep);
        assert_eq!(dp_fleet.fleet_concurrency, 256);
        assert_eq!(dp_fleet.fleet_kv_pages, 200_000);
        assert_eq!(dp_fleet.fleet_kv_tokens, 200_000 * 128);
        assert_eq!(dp_fleet.total_engram_ram_bytes, 80 << 30);
        assert_eq!(dp_fleet.host_ram_fits, Some(true));

        let tp_fleet = summarize_fleet(&[base_rank], &tp4, 4, Some(512 << 30));
        assert!(!tp_fleet.is_dp_ep);
        assert_eq!(tp_fleet.fleet_concurrency, 64);
        assert_eq!(tp_fleet.fleet_kv_pages, 50_000);
        assert_eq!(tp_fleet.fleet_kv_tokens, 50_000 * 128);
    }

    #[test]
    fn cli_parses_plan_memory_subcommand_flags() {
        use clap::Parser;
        let cli = crate::Cli::try_parse_from([
            "ember",
            "plan-memory",
            "model.safetensors",
            "--vram-gib",
            "80",
            "--vram-margin-gib",
            "2.0",
            "--host-ram-gib",
            "256",
            "--kv-budget-gib",
            "16",
            "--max-batch",
            "64",
            "--snapshot-rows",
            "96",
            "--host-tier-gib",
            "32",
            "--host-overflow-rows",
            "1024",
            "--engram",
            "skip",
            "--all-ranks",
            "--json",
        ])
        .expect("plan-memory CLI parses");
        match cli.cmd {
            crate::Cmd::PlanMemory {
                vram_gib,
                vram_margin_gib,
                host_ram_gib,
                kv_budget_gib,
                max_batch,
                snapshot_rows,
                host_tier_gib,
                host_overflow_rows,
                engram,
                all_ranks,
                json,
                ..
            } => {
                assert_eq!(vram_gib, 80.0);
                assert_eq!(vram_margin_gib, 2.0);
                assert_eq!(host_ram_gib, Some(256.0));
                assert_eq!(kv_budget_gib, Some(16.0));
                assert_eq!(max_batch, Some(64));
                assert_eq!(snapshot_rows, 96);
                assert_eq!(host_tier_gib, 32.0);
                assert_eq!(host_overflow_rows, 1024);
                assert_eq!(engram, PlanEngramMode::Skip);
                assert!(all_ranks);
                assert!(json);
            }
            _ => panic!("expected Cmd::PlanMemory"),
        }
    }
}
