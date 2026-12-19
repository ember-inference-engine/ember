//! Hybrid per-table host-RAM and disk placement for Engram weight planes
//! (`inference#1142` parity, Refs #2334).
//!
//! Large Engram models (e.g. DSV4.1's two ~98.3 GiB FP8 weight tables plus
//! ~6.14 GiB of scales) often exceed host RAM on 128–192 GiB boxes while still
//! having enough RAM to keep one or more whole tables resident and `mlock`ed.
//! Previously, placement was all-or-nothing: either every table was `mmap`ed
//! (causing `resident::plan` to return `Skipped("memory")` and leaving *every*
//! table unwarmed and un-`mlock`ed) or direct disk I/O was forced globally.
//!
//! This module provides [`EngramPlacementPolicy`] -> [`EngramPlacementPlan`],
//! which now **auto-fits by default** from live host RAM and cgroup v2 headroom
//! ([`EngramPlacementPlan::plan_auto`] / [`EngramPlacementPlan::plan_for_host`]):
//! - on large-RAM hosts (e.g. Super, where `MemAvailable` and cgroup headroom
//!   cover all tables plus [`super::resident::warm_reserve`]), every table stays
//!   `TableBacking::Resident` (full RAM mapping + resident warm/`mlock` +
//!   2 MiB hugetlb scales, zero change);
//! - on memory-constrained hosts where full mapping would exceed the warmable
//!   budget, automatically keeps every scale plane resident (32× smaller than
//!   weights) plus as many whole weight tables as fit in RAM (so they pass
//!   `resident::warm_admission` and get warmed + `mlock`ed cleanly), and routes
//!   only the overflowing table(s) to direct disk I/O (`DirectReader` + bounded
//!   `RowCache`) so they never pollute the page cache;
//! - explicit `--engram-ram-budget` / `--engram-pin-tables` CLI flags
//!   continue to override auto-fit deterministically (`--engram-ram-budget 0`
//!   forces every table onto direct disk I/O).

use std::collections::HashSet;
use std::fmt;

use super::resident::warm_reserve;
use super::source::{available_memory_bytes, cgroup_headroom, CgroupHeadroom};
use super::EngramCatalog;
use crate::{Error, Result};

const GIB_F64: f64 = (1u64 << 30) as f64;

/// Minimum aggregate Engram weight-plane size (`1 GiB`) before default auto-fit
/// considers spilling tables to direct disk I/O. Small synthetic/unit-test
/// catalogs stay resident even inside tightly constrained containers.
pub const AUTO_HYBRID_MIN_WEIGHT_BYTES: u64 = 1 << 30;

/// Per-table weight-plane backing selected by [`EngramPlacementPlan`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum TableBacking {
    /// Read-only `mmap` backing eligible for the boot resident warm + `mlock` pass.
    Resident,
    /// Positional direct disk I/O (`DirectReader` + bounded `RowCache`), excluded
    /// from the page-cache warm pass so host RAM stays free for resident tables.
    Disk,
}

impl fmt::Display for TableBacking {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Resident => f.write_str("ram"),
            Self::Disk => f.write_str("disk"),
        }
    }
}

/// Opt-in host-RAM budget and per-layer pinning controls for Engram placement.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EngramPlacementPolicy {
    /// Total host-RAM budget in bytes for Engram planes (scales + weights).
    /// `None` keeps the existing unbounded default.
    pub ram_budget_bytes: Option<u64>,
    /// Ordered layer IDs explicitly pinned to host RAM.
    pub pinned_layers: Vec<u32>,
}

fn gib_to_bytes(gib: f64, source: &str) -> Result<u64> {
    if !gib.is_finite() || gib < 0.0 {
        return Err(Error::Manifest(format!(
            "{source} must be a non-negative finite number of GiB (got {gib})"
        )));
    }
    let bytes = gib * GIB_F64;
    if !bytes.is_finite() || bytes > u64::MAX as f64 {
        return Err(Error::Manifest(format!(
            "{source} value {gib} GiB overflows u64 bytes"
        )));
    }
    Ok(bytes.floor() as u64)
}

impl EngramPlacementPolicy {
    /// True when neither a RAM budget nor explicit pinned layers were requested.
    #[must_use]
    pub fn is_default(&self) -> bool {
        self.ram_budget_bytes.is_none() && self.pinned_layers.is_empty()
    }

    /// Resolve placement policy from explicit CLI flags.
    pub fn from_cli(cli_ram_budget_gib: Option<f64>, cli_pin_tables: &[u32]) -> Result<Self> {
        let ram_budget_bytes = match cli_ram_budget_gib {
            Some(gib) => Some(gib_to_bytes(gib, "--engram-ram-budget")?),
            None => None,
        };
        Ok(Self {
            ram_budget_bytes,
            pinned_layers: cli_pin_tables.to_vec(),
        })
    }
}

/// Planned placement for one catalog table.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct TablePlacement {
    pub layer: u32,
    pub weight_bytes: u64,
    pub scale_bytes: u64,
    pub backing: TableBacking,
    pub pinned: bool,
}

/// Deterministic per-table placement decision for an [`EngramCatalog`].
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct EngramPlacementPlan {
    pub tables: Vec<TablePlacement>,
    pub resident_weight_bytes: u64,
    pub disk_weight_bytes: u64,
    pub total_scale_bytes: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ram_budget_bytes: Option<u64>,
    /// True when default host-RAM auto-fit spilled one or more tables to disk
    /// because the catalog exceeded the host's warmable RAM headroom.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub auto_fitted: bool,
}

/// Effective free host RAM available to Engram planes: `MemAvailable`, capped
/// by the cgroup v2 memory headroom when running inside a limited cgroup.
///
/// Unlike `resident::lock_available` (which fails closed on
/// [`CgroupHeadroom::Unknown`] before issuing `mlock` syscalls), placement
/// planning intentionally falls back to host `MemAvailable` when cgroup v2
/// limits are unreadable or absent so non-cgroup-v2 hosts still auto-fit
/// against live host RAM while `mlock` admission remains independently gated.
#[must_use]
fn effective_host_ram_bytes(available: Option<u64>, cgroup: CgroupHeadroom) -> Option<u64> {
    match cgroup {
        CgroupHeadroom::Limited(headroom) => Some(available.map_or(headroom, |a| a.min(headroom))),
        CgroupHeadroom::Unlimited | CgroupHeadroom::Unknown => available,
    }
}

impl EngramPlacementPlan {
    /// Plan per-table RAM vs disk backing for `catalog` under `policy`,
    /// automatically fitting tables into live host RAM + cgroup v2 headroom
    /// when `policy` is default and the catalog exceeds warmable memory.
    pub fn plan_auto(catalog: &EngramCatalog, policy: &EngramPlacementPolicy) -> Result<Self> {
        Self::plan_for_host(catalog, policy, available_memory_bytes(), cgroup_headroom())
    }

    /// Pure, host-injectable core of [`Self::plan_auto`].
    ///
    /// When `policy.is_default()` and total Engram weights are at least
    /// [`AUTO_HYBRID_MIN_WEIGHT_BYTES`], compares `total_weights + total_scales`
    /// against `effective_avail - warm_reserve(effective_avail)` (the exact
    /// threshold enforced by [`super::resident::warm_admission`]):
    /// - if all tables fit (or host memory is unreadable), every table stays
    ///   [`TableBacking::Resident`] (`auto_fitted == false`, zero change on
    ///   large-RAM hosts such as Super);
    /// - if total tables exceed the warmable budget, automatically places
    ///   scales + as many whole weight tables as fit in RAM (so the resident
    ///   subset passes `warm_admission` and gets warmed/`mlock`ed cleanly) and
    ///   spills only the overflowing table(s) to direct disk I/O (`auto_fitted == true`).
    pub fn plan_for_host(
        catalog: &EngramCatalog,
        policy: &EngramPlacementPolicy,
        host_available: Option<u64>,
        cgroup: CgroupHeadroom,
    ) -> Result<Self> {
        if !policy.is_default() {
            return Self::plan(catalog, policy);
        }
        let total_weight_bytes = catalog
            .tables
            .iter()
            .try_fold(0u64, |acc, t| acc.checked_add(t.weights.bytes))
            .ok_or_else(|| Error::Manifest("Engram weight plane sizes overflow u64".into()))?;
        let total_scale_bytes = catalog
            .tables
            .iter()
            .try_fold(0u64, |acc, t| acc.checked_add(t.scales.bytes))
            .ok_or_else(|| Error::Manifest("Engram scale plane sizes overflow u64".into()))?;
        if total_weight_bytes < AUTO_HYBRID_MIN_WEIGHT_BYTES {
            return Self::plan(catalog, policy);
        }
        let Some(avail) = effective_host_ram_bytes(host_available, cgroup) else {
            return Self::plan(catalog, policy);
        };
        let warmable_budget = avail.saturating_sub(warm_reserve(avail));
        let total_bytes = total_weight_bytes.saturating_add(total_scale_bytes);
        if total_bytes <= warmable_budget {
            return Self::plan(catalog, policy);
        }
        let mut plan = Self::plan(
            catalog,
            &EngramPlacementPolicy {
                ram_budget_bytes: Some(warmable_budget),
                pinned_layers: Vec::new(),
            },
        )?;
        plan.auto_fitted = true;
        Ok(plan)
    }

    /// Plan per-table RAM vs disk backing for `catalog` under `policy`.
    pub fn plan(catalog: &EngramCatalog, policy: &EngramPlacementPolicy) -> Result<Self> {
        let valid_layers: HashSet<u32> = catalog.tables.iter().map(|t| t.layer).collect();
        let mut pinned_order = Vec::new();
        let mut pinned_set = HashSet::new();
        for &layer in &policy.pinned_layers {
            if !valid_layers.contains(&layer) {
                let mut known: Vec<u32> = catalog.tables.iter().map(|t| t.layer).collect();
                known.sort_unstable();
                return Err(Error::Manifest(format!(
                    "pinned Engram layer {layer} is not in this package's catalog (valid layers: {known:?})"
                )));
            }
            if pinned_set.insert(layer) {
                pinned_order.push(layer);
            }
        }

        let total_scale_bytes = catalog
            .tables
            .iter()
            .try_fold(0u64, |acc, t| acc.checked_add(t.scales.bytes))
            .ok_or_else(|| Error::Manifest("Engram scale plane sizes overflow u64".into()))?;

        let mut backings = vec![TableBacking::Disk; catalog.tables.len()];
        if policy.is_default() {
            // Default unbounded policy: every table stays on the mapped path.
            backings.fill(TableBacking::Resident);
        } else if let Some(budget) = policy.ram_budget_bytes {
            let mut remaining = budget.saturating_sub(total_scale_bytes);
            // Phase 1: pinned layers must fit inside the budget; fail closed if not.
            let mut pinned_needed = 0u64;
            for &layer in &pinned_order {
                let idx = catalog
                    .tables
                    .iter()
                    .position(|t| t.layer == layer)
                    .expect("validated pinned layer exists");
                let weight_bytes = catalog.tables[idx].weights.bytes;
                pinned_needed = pinned_needed.saturating_add(weight_bytes);
                if weight_bytes <= remaining && total_scale_bytes <= budget {
                    backings[idx] = TableBacking::Resident;
                    remaining -= weight_bytes;
                } else {
                    let required_gib =
                        (total_scale_bytes.saturating_add(pinned_needed)) as f64 / GIB_F64;
                    let budget_gib = budget as f64 / GIB_F64;
                    return Err(Error::Manifest(format!(
                        "pinned Engram layer(s) {pinned_order:?} plus resident scales require \
                         {required_gib:.2} GiB, exceeding --engram-ram-budget {budget_gib:.2} GiB"
                    )));
                }
            }
            // Phase 2: greedily fit unpinned tables (smallest weight plane first,
            // tie-broken by ascending layer ID) into any remaining RAM budget.
            if total_scale_bytes <= budget {
                let mut unpinned: Vec<(usize, u64, u32)> = catalog
                    .tables
                    .iter()
                    .enumerate()
                    .filter(|(_, t)| !pinned_set.contains(&t.layer))
                    .map(|(idx, t)| (idx, t.weights.bytes, t.layer))
                    .collect();
                unpinned.sort_by_key(|&(_, bytes, layer)| (bytes, layer));
                for (idx, weight_bytes, _) in unpinned {
                    if weight_bytes <= remaining {
                        backings[idx] = TableBacking::Resident;
                        remaining -= weight_bytes;
                    }
                }
            }
        } else {
            // Explicit pin list without a numeric budget: pinned tables stay
            // resident in RAM and unpinned tables spill to direct disk I/O.
            for (idx, table) in catalog.tables.iter().enumerate() {
                if pinned_set.contains(&table.layer) {
                    backings[idx] = TableBacking::Resident;
                }
            }
        }

        let mut tables = Vec::with_capacity(catalog.tables.len());
        let mut resident_weight_bytes = 0u64;
        let mut disk_weight_bytes = 0u64;
        for (table, backing) in catalog.tables.iter().zip(backings) {
            match backing {
                TableBacking::Resident => {
                    resident_weight_bytes =
                        resident_weight_bytes.saturating_add(table.weights.bytes);
                }
                TableBacking::Disk => {
                    disk_weight_bytes = disk_weight_bytes.saturating_add(table.weights.bytes);
                }
            }
            tables.push(TablePlacement {
                layer: table.layer,
                weight_bytes: table.weights.bytes,
                scale_bytes: table.scales.bytes,
                backing,
                pinned: pinned_set.contains(&table.layer),
            });
        }
        Ok(Self {
            tables,
            resident_weight_bytes,
            disk_weight_bytes,
            total_scale_bytes,
            ram_budget_bytes: policy.ram_budget_bytes,
            auto_fitted: false,
        })
    }

    /// Backing chosen for `layer`, defaulting to [`TableBacking::Resident`].
    #[must_use]
    pub fn backing_for_layer(&self, layer: u32) -> TableBacking {
        self.tables
            .iter()
            .find(|t| t.layer == layer)
            .map_or(TableBacking::Resident, |t| t.backing)
    }

    /// True when at least one table is RAM-resident and at least one spills to disk.
    #[must_use]
    pub fn is_hybrid(&self) -> bool {
        self.resident_weight_bytes > 0 && self.disk_weight_bytes > 0
    }

    /// Layer IDs placed in host RAM (`mmap`), in catalog order.
    #[must_use]
    pub fn resident_layers(&self) -> Vec<u32> {
        self.tables
            .iter()
            .filter(|t| t.backing == TableBacking::Resident)
            .map(|t| t.layer)
            .collect()
    }

    /// Layer IDs routed to direct disk I/O, in catalog order.
    #[must_use]
    pub fn disk_layers(&self) -> Vec<u32> {
        self.tables
            .iter()
            .filter(|t| t.backing == TableBacking::Disk)
            .map(|t| t.layer)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engram::{
        Encoding, EngramRowLayout, EngramTable, HashGeometry, HashMethod, PlaneRef, SelectedSpan,
        TableBuffers,
    };

    const GIB: u64 = 1 << 30;

    fn synthetic_table(layer: u32, weight_bytes: u64, scale_bytes: u64) -> EngramTable {
        EngramTable {
            layer,
            rows: weight_bytes / 256,
            width: 256,
            scale_block: 32,
            encoding: Encoding::Fp8E4m3E8m0,
            weights: PlaneRef {
                offset: 0,
                bytes: weight_bytes,
            },
            scales: PlaneRef {
                offset: weight_bytes,
                bytes: scale_bytes,
            },
            hash: HashGeometry {
                method: HashMethod::XorModulo,
                orders: vec![2],
                multipliers: vec![1, 3],
                primes: vec![7],
                offsets: vec![0],
            },
            buffers: TableBuffers::default(),
            selected: SelectedSpan {
                rank: 0,
                first_row: 0,
                rows: weight_bytes / 256,
            },
            global_scale: 1.0,
            row_layout: EngramRowLayout::SpanLocal,
            staged: None,
        }
    }

    fn dsv41_like_catalog() -> EngramCatalog {
        // Mirrors DeepSeek-V4.1: two tables (layers 1 and 14), ~98.3 GiB weights + ~3.07 GiB scales each.
        EngramCatalog {
            token_map: vec![0, 1, 2],
            pad_token_id: 2,
            compressed_vocabulary: 3,
            tables: vec![
                synthetic_table(1, 98 * GIB, 3 * GIB),
                synthetic_table(14, 99 * GIB, 3 * GIB),
            ],
        }
    }

    #[test]
    fn default_policy_keeps_all_tables_resident() {
        let cat = dsv41_like_catalog();
        let plan = EngramPlacementPlan::plan(&cat, &EngramPlacementPolicy::default()).unwrap();
        assert!(!plan.is_hybrid());
        assert_eq!(plan.resident_layers(), vec![1, 14]);
        assert!(plan.disk_layers().is_empty());
        assert_eq!(plan.resident_weight_bytes, 197 * GIB);
        assert_eq!(plan.disk_weight_bytes, 0);
        assert_eq!(plan.total_scale_bytes, 6 * GIB);
    }

    #[test]
    fn budget_splits_dsv41_tables_hybrid_and_respects_pinned_priority() {
        let cat = dsv41_like_catalog();

        // 256 GiB fits both tables + scales.
        let wide = EngramPlacementPlan::plan(
            &cat,
            &EngramPlacementPolicy {
                ram_budget_bytes: Some(256 * GIB),
                pinned_layers: Vec::new(),
            },
        )
        .unwrap();
        assert!(!wide.is_hybrid());
        assert_eq!(wide.resident_layers(), vec![1, 14]);

        // 128 GiB fits scales (6 GiB) + smaller table layer 1 (98 GiB) = 104 GiB;
        // layer 14 (99 GiB) spills to disk.
        let hybrid = EngramPlacementPlan::plan(
            &cat,
            &EngramPlacementPolicy {
                ram_budget_bytes: Some(128 * GIB),
                pinned_layers: Vec::new(),
            },
        )
        .unwrap();
        assert!(hybrid.is_hybrid());
        assert_eq!(hybrid.resident_layers(), vec![1]);
        assert_eq!(hybrid.disk_layers(), vec![14]);
        assert_eq!(hybrid.resident_weight_bytes, 98 * GIB);
        assert_eq!(hybrid.disk_weight_bytes, 99 * GIB);

        // Pinning layer 14 under 128 GiB pins layer 14 in RAM and spills layer 1 to disk.
        let pinned_14 = EngramPlacementPlan::plan(
            &cat,
            &EngramPlacementPolicy {
                ram_budget_bytes: Some(128 * GIB),
                pinned_layers: vec![14],
            },
        )
        .unwrap();
        assert!(pinned_14.is_hybrid());
        assert_eq!(pinned_14.resident_layers(), vec![14]);
        assert_eq!(pinned_14.disk_layers(), vec![1]);
        assert!(pinned_14.tables[1].pinned);
        assert!(!pinned_14.tables[0].pinned);

        // Zero budget spills every weight plane to disk.
        let zero = EngramPlacementPlan::plan(
            &cat,
            &EngramPlacementPolicy {
                ram_budget_bytes: Some(0),
                pinned_layers: Vec::new(),
            },
        )
        .unwrap();
        assert!(!zero.is_hybrid());
        assert!(zero.resident_layers().is_empty());
        assert_eq!(zero.disk_layers(), vec![1, 14]);
        assert_eq!(zero.resident_weight_bytes, 0);
        assert_eq!(zero.disk_weight_bytes, 197 * GIB);

        // Explicit pin list without numeric budget pins listed tables and spills the rest.
        let pin_only = EngramPlacementPlan::plan(
            &cat,
            &EngramPlacementPolicy {
                ram_budget_bytes: None,
                pinned_layers: vec![1],
            },
        )
        .unwrap();
        assert!(pin_only.is_hybrid());
        assert_eq!(pin_only.resident_layers(), vec![1]);
        assert_eq!(pin_only.disk_layers(), vec![14]);
    }

    #[test]
    fn invalid_pins_or_overbudget_pins_fail_closed() {
        let cat = dsv41_like_catalog();

        // Unknown layer ID fails closed naming valid layers.
        let err = EngramPlacementPlan::plan(
            &cat,
            &EngramPlacementPolicy {
                ram_budget_bytes: None,
                pinned_layers: vec![99],
            },
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("99") && err.contains("[1, 14]"), "{err}");

        // Pinned layer exceeding budget fails closed naming layer & budget.
        let err = EngramPlacementPlan::plan(
            &cat,
            &EngramPlacementPolicy {
                ram_budget_bytes: Some(50 * GIB),
                pinned_layers: vec![1],
            },
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("exceeding") && err.contains("50.00"), "{err}");

        // Negative or non-finite CLI GiB fails closed.
        assert!(EngramPlacementPolicy::from_cli(Some(-1.0), &[]).is_err());
        assert!(EngramPlacementPolicy::from_cli(Some(f64::NAN), &[]).is_err());
        assert!(EngramPlacementPolicy::from_cli(Some(f64::INFINITY), &[]).is_err());
        let ok = EngramPlacementPolicy::from_cli(Some(0.0), &[1, 14]).unwrap();
        assert_eq!(ok.ram_budget_bytes, Some(0));
        assert_eq!(ok.pinned_layers, vec![1, 14]);
    }

    #[test]
    fn auto_fit_keeps_all_resident_on_large_host_and_spills_cleanly_on_tight_host() {
        let cat = dsv41_like_catalog();
        let default = EngramPlacementPolicy::default();

        // 1. Super-sized host (512 GiB avail, 384 GiB cgroup -> warmable = 336 GiB >= 203 GiB):
        //    all tables stay full RAM-resident with zero auto-fit spill.
        let super_plan = EngramPlacementPlan::plan_for_host(
            &cat,
            &default,
            Some(512 * GIB),
            CgroupHeadroom::Limited(384 * GIB),
        )
        .unwrap();
        assert!(!super_plan.auto_fitted);
        assert!(!super_plan.is_hybrid());
        assert_eq!(super_plan.resident_layers(), vec![1, 14]);
        assert!(super_plan.disk_layers().is_empty());
        assert_eq!(super_plan.ram_budget_bytes, None);

        // 2. 128 GiB host (122 GiB avail -> reserve 16 GiB -> warmable 106 GiB):
        //    scales (6 GiB) + layer 1 (98 GiB) fit in RAM; layer 14 (99 GiB) spills
        //    to disk AND the resident subset provably passes `warm_admission` even
        //    after scales are loaded into RAM.
        let host_128 = 122 * GIB;
        let tight_plan = EngramPlacementPlan::plan_for_host(
            &cat,
            &default,
            Some(host_128),
            CgroupHeadroom::Unlimited,
        )
        .unwrap();
        assert!(tight_plan.auto_fitted);
        assert!(tight_plan.is_hybrid());
        assert_eq!(tight_plan.resident_layers(), vec![1]);
        assert_eq!(tight_plan.disk_layers(), vec![14]);
        assert_eq!(tight_plan.ram_budget_bytes, Some(106 * GIB));
        let avail_after_scales = host_128 - tight_plan.total_scale_bytes;
        assert!(
            super::super::resident::warm_admission(
                tight_plan.resident_weight_bytes,
                Some(avail_after_scales),
            )
            .is_ok(),
            "auto-fitted resident subset must pass resident::warm_admission after scale load"
        );

        // 3. Large host inside a tight 128 GiB cgroup respects cgroup cap.
        let cgroup_plan = EngramPlacementPlan::plan_for_host(
            &cat,
            &default,
            Some(512 * GIB),
            CgroupHeadroom::Limited(122 * GIB),
        )
        .unwrap();
        assert!(cgroup_plan.auto_fitted);
        assert_eq!(cgroup_plan.resident_layers(), vec![1]);
        assert_eq!(cgroup_plan.disk_layers(), vec![14]);

        // 4. 64 GiB host (warmable 48 GiB < 6 + 98 GiB): spills both weight tables cleanly.
        let small_host = EngramPlacementPlan::plan_for_host(
            &cat,
            &default,
            Some(64 * GIB),
            CgroupHeadroom::Unlimited,
        )
        .unwrap();
        assert!(small_host.auto_fitted);
        assert!(small_host.resident_layers().is_empty());
        assert_eq!(small_host.disk_layers(), vec![1, 14]);

        // 5. Unknown host memory or small (< 1 GiB) synthetic catalogs stay resident.
        let unknown =
            EngramPlacementPlan::plan_for_host(&cat, &default, None, CgroupHeadroom::Unknown)
                .unwrap();
        assert!(!unknown.auto_fitted);
        assert_eq!(unknown.resident_layers(), vec![1, 14]);

        let tiny_cat = EngramCatalog {
            token_map: vec![0, 1, 2],
            pad_token_id: 2,
            compressed_vocabulary: 3,
            tables: vec![
                synthetic_table(1, 64 << 20, 2 << 20),
                synthetic_table(14, 64 << 20, 2 << 20),
            ],
        };
        let tiny_plan = EngramPlacementPlan::plan_for_host(
            &tiny_cat,
            &default,
            Some(4 * GIB),
            CgroupHeadroom::Limited(4 * GIB),
        )
        .unwrap();
        assert!(!tiny_plan.auto_fitted);
        assert_eq!(tiny_plan.resident_layers(), vec![1, 14]);

        // 6. Explicit policy always overrides auto-fit.
        let explicit = EngramPlacementPlan::plan_for_host(
            &cat,
            &EngramPlacementPolicy {
                ram_budget_bytes: Some(256 * GIB),
                pinned_layers: Vec::new(),
            },
            Some(64 * GIB),
            CgroupHeadroom::Unlimited,
        )
        .unwrap();
        assert!(!explicit.auto_fitted);
        assert_eq!(explicit.resident_layers(), vec![1, 14]);
    }
}
