//! Cross-rank fixed device allocation audit for multi-rank Payload-2 boots.
//!
//! `World mapping.` reports each rank's total owned extent (which sums fixed
//! `Device` allocations, `MappedHost` buffers, and runtime-sized virtual VA
//! extents into one number). When an export embeds extra fixed `Device`
//! allocations (for example fragmented `graph_pool` segments) into a subset of
//! ranks, those ranks boot with less free VRAM and clamp their KV pools lower
//! than their peers.
//!
//! This module separates fixed `Device` bytes from host/virtual extents before
//! `Cuda::new` and, whenever a rank declares more fixed `Device` bytes than the
//! world minimum, names the exact unmatched allocations and their stored byte
//! counts so export-side asymmetry is visible on the first boot line.

use std::any::Any;
use std::collections::HashMap;
use std::sync::{Arc, Condvar, Mutex, OnceLock, Weak};

use ember_core::payload2::{Payload2, Payload2RankView, RankAllocationBinding};
use ember_core::rank::{ValidatedWorld, WorldError};
use ember_core::LoadPlan;

type WorldCacheKey = ([u8; 32], usize);
type WorldBuildOutcome = std::result::Result<Arc<ValidatedWorld>, WorldError>;
type WorldBuildWaiter = Arc<(Mutex<Option<Option<WorldBuildOutcome>>>, Condvar)>;
type OwnerWeak = Weak<dyn Any + Send + Sync>;

enum WorldCacheSlot {
    Building(WorldBuildWaiter),
    Ready(Arc<ValidatedWorld>),
}

struct WorldCacheEntry {
    owner: OwnerWeak,
    slot: WorldCacheSlot,
}

fn world_validation_cache() -> &'static Mutex<HashMap<WorldCacheKey, WorldCacheEntry>> {
    static CACHE: OnceLock<Mutex<HashMap<WorldCacheKey, WorldCacheEntry>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

struct WorldInFlightGuard<'a> {
    cache: &'a Mutex<HashMap<WorldCacheKey, WorldCacheEntry>>,
    key: WorldCacheKey,
    waiter: WorldBuildWaiter,
    finished: bool,
}

impl WorldInFlightGuard<'_> {
    fn publish(mut self, outcome: WorldBuildOutcome, owner: OwnerWeak) -> WorldBuildOutcome {
        self.finished = true;
        {
            let mut map = self
                .cache
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            match &outcome {
                Ok(validated) => {
                    map.insert(
                        self.key,
                        WorldCacheEntry {
                            owner,
                            slot: WorldCacheSlot::Ready(Arc::clone(validated)),
                        },
                    );
                }
                Err(_) => {
                    if matches!(
                        map.get(&self.key).map(|e| &e.slot),
                        Some(WorldCacheSlot::Building(_))
                    ) {
                        map.remove(&self.key);
                    }
                }
            }
        }
        let (lock, cvar) = &*self.waiter;
        let mut done = lock.lock().unwrap_or_else(|poison| poison.into_inner());
        *done = Some(Some(outcome.clone()));
        cvar.notify_all();
        outcome
    }
}

impl Drop for WorldInFlightGuard<'_> {
    fn drop(&mut self) {
        if self.finished {
            return;
        }
        {
            let mut map = self
                .cache
                .lock()
                .unwrap_or_else(|poison| poison.into_inner());
            if matches!(
                map.get(&self.key).map(|e| &e.slot),
                Some(WorldCacheSlot::Building(_))
            ) {
                map.remove(&self.key);
            }
        }
        let (lock, cvar) = &*self.waiter;
        let mut done = lock.lock().unwrap_or_else(|poison| poison.into_inner());
        *done = Some(None);
        cvar.notify_all();
    }
}

/// Generic single-flight `Weak`-pruned world validation cache core.
fn validated_world_single_flight<F>(
    cache: &Mutex<HashMap<WorldCacheKey, WorldCacheEntry>>,
    key: WorldCacheKey,
    owner: OwnerWeak,
    validate: F,
) -> WorldBuildOutcome
where
    F: FnOnce() -> std::result::Result<ValidatedWorld, WorldError>,
{
    loop {
        let waiter = {
            let mut map = cache.lock().unwrap_or_else(|poison| poison.into_inner());
            // Drop entries whose owning `Payload2` has been freed so addresses
            // can never alias across distinct packages and test memory never leaks.
            map.retain(|_, entry| entry.owner.strong_count() > 0);
            match map.get(&key) {
                Some(entry) => match &entry.slot {
                    WorldCacheSlot::Ready(validated) => return Ok(Arc::clone(validated)),
                    WorldCacheSlot::Building(waiter) => Arc::clone(waiter),
                },
                None => {
                    let waiter: WorldBuildWaiter = Arc::new((Mutex::new(None), Condvar::new()));
                    map.insert(
                        key,
                        WorldCacheEntry {
                            owner: owner.clone(),
                            slot: WorldCacheSlot::Building(Arc::clone(&waiter)),
                        },
                    );
                    drop(map);
                    let guard = WorldInFlightGuard {
                        cache,
                        key,
                        waiter,
                        finished: false,
                    };
                    let outcome = validate().map(Arc::new);
                    return guard.publish(outcome, owner);
                }
            }
        };
        let (lock, cvar) = &*waiter;
        let mut done = lock.lock().unwrap_or_else(|poison| poison.into_inner());
        while done.is_none() {
            done = cvar.wait(done).unwrap_or_else(|poison| poison.into_inner());
        }
        if let Some(Some(outcome)) = done.as_ref() {
            return outcome.clone();
        }
        // Previous leader panicked and removed its `Building` slot: loop so
        // waiting threads re-elect one new single-flight leader and cache the
        // recovery result instead of stampeding `validate()`.
    }
}

/// Validate a shared Payload-2 same-process world once across all booting
/// ranks. Concurrent rank threads coalesce on the leader's single-flight
/// validation and share the immutable `Arc<ValidatedWorld>`, eliminating 4×
/// redundant world validation in `--gpus` boots.
pub(crate) fn validated_payload2_world(p2: &Arc<Payload2>) -> WorldBuildOutcome {
    let key = (p2.package_id, Arc::as_ptr(p2) as usize);
    let owner: OwnerWeak = Arc::downgrade(p2) as OwnerWeak;
    validated_world_single_flight(world_validation_cache(), key, owner, || {
        ember_core::rank::validate_payload2_world(p2.rank_views())
    })
}

const GIB: f64 = (1u64 << 30) as f64;
const MIB: f64 = (1u64 << 20) as f64;
const MAX_NAMED_EXTRAS: usize = 4;

/// Fixed vs host vs virtual owned extent breakdown for one rank.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RankFixedDeviceSummary {
    pub rank: usize,
    pub fixed_device_allocs: usize,
    pub fixed_device_bytes: u64,
    pub mapped_host_bytes: u64,
    pub runtime_va_bytes: u64,
}

/// One fixed `Device` allocation present on a heavier rank that is unmatched in
/// the world-minimum rank's size multiset.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ExtraDeviceAllocation {
    pub name: String,
    pub bytes: u64,
    pub stored_bytes: u64,
}

/// Cross-rank fixed `Device` asymmetry report for one rank above the world
/// minimum.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RankAsymmetryReport {
    pub rank: usize,
    pub degree: usize,
    pub fixed_device_allocs: usize,
    pub fixed_device_bytes: u64,
    pub min_rank: usize,
    pub min_fixed_device_allocs: usize,
    pub min_fixed_device_bytes: u64,
    pub extra_bytes: u64,
    pub alloc_delta: isize,
    pub extras: Vec<ExtraDeviceAllocation>,
}

/// Summarize owned allocations of a single rank by backing kind.
pub(crate) fn summarize_rank_allocations(
    rank: usize,
    allocations: &[RankAllocationBinding],
) -> RankFixedDeviceSummary {
    let mut fixed_device_allocs = 0usize;
    let mut fixed_device_bytes = 0u64;
    let mut mapped_host_bytes = 0u64;
    let mut runtime_va_bytes = 0u64;
    for alloc in allocations {
        match alloc.memory {
            // Memory::Device
            0 => {
                if alloc.runtime_sized {
                    runtime_va_bytes = runtime_va_bytes.saturating_add(alloc.extent);
                } else if alloc.extent > 0 {
                    fixed_device_allocs += 1;
                    fixed_device_bytes = fixed_device_bytes.saturating_add(alloc.extent);
                }
            }
            // Memory::MappedHost
            1 => {
                mapped_host_bytes = mapped_host_bytes.saturating_add(alloc.extent);
            }
            // Memory::Peer (owned by another rank)
            _ => {}
        }
    }
    RankFixedDeviceSummary {
        rank,
        fixed_device_allocs,
        fixed_device_bytes,
        mapped_host_bytes,
        runtime_va_bytes,
    }
}

/// Summarize owned allocations of a single Payload-2 rank view by backing kind.
pub(crate) fn summarize_rank_view(view: &Payload2RankView) -> RankFixedDeviceSummary {
    summarize_rank_allocations(view.rank as usize, &view.allocations)
}

/// Audit `rank` against all sibling rank views in a Payload-2 world.
///
/// Returns `Some(report)` when `rank` declares strictly more fixed `Device`
/// bytes than the lightest rank in `views`. Unmatched allocations are located
/// by subtracting the minimum rank's fixed-`Device` byte-size multiset from
/// `rank`'s fixed `Device` allocations so sequential `device-N` numbering
/// shifts between ranks still isolate the exact extra segments.
pub(crate) fn audit_rank_fixed_device_asymmetry(
    views: &[Payload2RankView],
    rank: usize,
    plan: &LoadPlan,
) -> Option<RankAsymmetryReport> {
    let slices: Vec<(usize, &[RankAllocationBinding])> = views
        .iter()
        .map(|view| (view.rank as usize, view.allocations.as_slice()))
        .collect();
    audit_rank_fixed_device_asymmetry_slices(&slices, rank, plan)
}

pub(crate) fn audit_rank_fixed_device_asymmetry_slices(
    ranks: &[(usize, &[RankAllocationBinding])],
    rank: usize,
    plan: &LoadPlan,
) -> Option<RankAsymmetryReport> {
    if ranks.len() < 2 {
        return None;
    }
    let summaries: Vec<RankFixedDeviceSummary> = ranks
        .iter()
        .map(|&(rank_id, allocs)| summarize_rank_allocations(rank_id, allocs))
        .collect();
    let this_idx = ranks.iter().position(|&(rank_id, _)| rank_id == rank)?;
    let this = summaries[this_idx];
    let (min_idx, min_summary) = summaries.iter().enumerate().min_by_key(|(_, summary)| {
        (
            summary.fixed_device_bytes,
            summary.fixed_device_allocs,
            summary.rank,
        )
    })?;
    if this.fixed_device_bytes <= min_summary.fixed_device_bytes {
        return None;
    }

    let mut baseline_sizes: HashMap<u64, usize> = HashMap::new();
    for alloc in ranks[min_idx].1 {
        if alloc.memory == 0 && !alloc.runtime_sized && alloc.extent > 0 {
            *baseline_sizes.entry(alloc.extent).or_insert(0) += 1;
        }
    }
    let stored_by_name: HashMap<&str, u64> = plan
        .allocations
        .iter()
        .map(|alloc| (alloc.name.as_str(), alloc.stored))
        .collect();

    let mut extras: Vec<ExtraDeviceAllocation> = Vec::new();
    for alloc in ranks[this_idx].1 {
        if alloc.memory != 0 || alloc.runtime_sized || alloc.extent == 0 {
            continue;
        }
        if let Some(count) = baseline_sizes.get_mut(&alloc.extent) {
            if *count > 0 {
                *count -= 1;
                continue;
            }
        }
        extras.push(ExtraDeviceAllocation {
            name: alloc.name.clone(),
            bytes: alloc.extent,
            stored_bytes: stored_by_name
                .get(alloc.name.as_str())
                .copied()
                .unwrap_or(0),
        });
    }
    extras.sort_by(|left, right| {
        right
            .bytes
            .cmp(&left.bytes)
            .then_with(|| left.name.cmp(&right.name))
    });

    Some(RankAsymmetryReport {
        rank,
        degree: ranks.len(),
        fixed_device_allocs: this.fixed_device_allocs,
        fixed_device_bytes: this.fixed_device_bytes,
        min_rank: min_summary.rank,
        min_fixed_device_allocs: min_summary.fixed_device_allocs,
        min_fixed_device_bytes: min_summary.fixed_device_bytes,
        extra_bytes: this.fixed_device_bytes - min_summary.fixed_device_bytes,
        alloc_delta: this.fixed_device_allocs as isize - min_summary.fixed_device_allocs as isize,
        extras,
    })
}

fn format_bytes_human(bytes: u64) -> String {
    if bytes >= (1u64 << 30) {
        format!("{:.2} GiB", bytes as f64 / GIB)
    } else if bytes >= (1u64 << 20) {
        format!("{:.1} MiB", bytes as f64 / MIB)
    } else {
        format!("{bytes} B")
    }
}

/// Format the `[  NOTE  ] World mapping.` line for a rank with extra fixed
/// `Device` bytes relative to its lightest peer.
pub(crate) fn format_asymmetry_note(report: &RankAsymmetryReport) -> String {
    let extras_tail = if report.extras.is_empty() {
        String::new()
    } else {
        let shown: Vec<String> = report
            .extras
            .iter()
            .take(MAX_NAMED_EXTRAS)
            .map(|extra| {
                format!(
                    "{} ({}, {} stored)",
                    extra.name,
                    format_bytes_human(extra.bytes),
                    format_bytes_human(extra.stored_bytes),
                )
            })
            .collect();
        let more = report.extras.len().saturating_sub(MAX_NAMED_EXTRAS);
        if more > 0 {
            format!(
                "; unmatched fixed device allocation(s): {}, +{more} more",
                shown.join(", ")
            )
        } else {
            format!(
                "; unmatched fixed device allocation(s): {}",
                shown.join(", ")
            )
        }
    };
    format!(
        "[  NOTE  ] World mapping.  rank {}/{}: package declares {:.2} GiB fixed device \
         memory ({} alloc(s)), +{} ({:+} alloc(s)) above world minimum {:.2} GiB ({} alloc(s)) \
         on rank {}/{}{extras_tail}",
        report.rank + 1,
        report.degree,
        report.fixed_device_bytes as f64 / GIB,
        report.fixed_device_allocs,
        format_bytes_human(report.extra_bytes),
        report.alloc_delta,
        report.min_fixed_device_bytes as f64 / GIB,
        report.min_fixed_device_allocs,
        report.min_rank + 1,
        report.degree,
    )
}

/// Print the `World mapping.` summary line (splitting fixed `Device` bytes out
/// of total owned extents) and emit the asymmetry note whenever this rank
/// declares more fixed `Device` bytes than the lightest peer in the world.
pub(crate) fn log_world_mapping(
    view: &Payload2RankView,
    all_views: &[Payload2RankView],
    rank: usize,
    degree: usize,
    mapping: &ember_core::rank::RankMapping,
    plan: &LoadPlan,
    schedules: usize,
) {
    let fixed_summary = summarize_rank_view(view);
    serve_out!(
        "[    OK    ] World mapping.  rank {}/{}, {} owned allocation(s) ({:.2} GiB; {:.2} \
         GiB fixed device across {} alloc(s)), {} reserved VA arena(s); {} PEER view(s) \
         ({:.2} GiB) read at their owners' VAs; all {} rank schedules validated before the \
         device",
        rank + 1,
        degree,
        mapping.owned.len(),
        mapping.owned_bytes() as f64 / GIB,
        fixed_summary.fixed_device_bytes as f64 / GIB,
        fixed_summary.fixed_device_allocs,
        mapping.reserved.len(),
        mapping.peers.len(),
        mapping.peer_bytes() as f64 / GIB,
        schedules,
    );
    if let Some(report) = audit_rank_fixed_device_asymmetry(all_views, rank, plan) {
        serve_out!("{}", format_asymmetry_note(&report));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ember_core::plan::Allocation as PlanAllocation;
    use ember_core::Memory;

    fn binding(
        name: &str,
        va: u64,
        extent: u64,
        memory: u64,
        runtime_sized: bool,
    ) -> RankAllocationBinding {
        RankAllocationBinding {
            name: name.into(),
            address: Some(va),
            extent,
            memory,
            alignment: 2 << 20,
            runtime_sized,
        }
    }

    fn plan_for_rank(allocs: &[(&str, u64, u64)]) -> LoadPlan {
        let mut plan = LoadPlan {
            reservations: Vec::new(),
            allocations: Vec::new(),
            model_bytes: 0,
            stored_bytes: 0,
            modules: 0,
            kernels: 0,
            graphs: 0,
            concurrency: 1,
            state_pool_bytes: 0,
            scheduler_buffers: 0,
            buffers: Vec::new(),
            violations: Vec::new(),
            notes: Vec::new(),
        };
        for &(name, size, stored) in allocs {
            plan.allocations.push(PlanAllocation {
                name: name.into(),
                va: 0x8000_0000_0000,
                size,
                declared: size,
                storage: String::new(),
                extents: usize::from(stored > 0),
                stored,
                arena: 0,
                memory: Memory::Device,
            });
        }
        plan
    }

    #[test]
    fn symmetric_world_emits_no_asymmetry_report() {
        let gib = 1u64 << 30;
        let allocs: Vec<Vec<RankAllocationBinding>> = (0u32..4)
            .map(|r| {
                vec![
                    binding(
                        "weights",
                        0x10_0000_0000 + u64::from(r) * (1 << 40),
                        78 * gib,
                        0,
                        false,
                    ),
                    binding(
                        "scratch",
                        0x10_0000_0000 + u64::from(r) * (1 << 40) + 80 * gib,
                        4 * gib,
                        0,
                        false,
                    ),
                    binding(
                        "kv-0",
                        0x10_0000_0000 + u64::from(r) * (1 << 40) + 90 * gib,
                        180 * gib,
                        0,
                        true,
                    ),
                ]
            })
            .collect();
        let slices: Vec<(usize, &[RankAllocationBinding])> = allocs
            .iter()
            .enumerate()
            .map(|(r, v)| (r, v.as_slice()))
            .collect();
        let plan = plan_for_rank(&[("weights", 78 * gib, 78 * gib), ("scratch", 4 * gib, 0)]);
        for r in 0..4 {
            assert_eq!(
                audit_rank_fixed_device_asymmetry_slices(&slices, r, &plan),
                None
            );
        }
        let summary = summarize_rank_allocations(0, &allocs[0]);
        assert_eq!(summary.fixed_device_allocs, 2);
        assert_eq!(summary.fixed_device_bytes, 82 * gib);
        assert_eq!(summary.runtime_va_bytes, 180 * gib);
    }

    #[test]
    fn isolates_two_zero_stored_extra_allocations_despite_index_shift() {
        let mib = 1u64 << 20;
        let gib = 1u64 << 30;
        // Mirrors Run 1 narrowmo / Run 2 pr41: full ranks have 82 GiB fixed,
        // short rank has +2 zero-stored graph_pool segments (1,642 MiB + 1,530 MiB
        // = 3,172 MiB = 3.0976 GiB) inserted before later device-N names.
        let base_allocs = |r: u32, extra: bool| {
            let base = 0x80_0000_0000u64 + u64::from(r) * (1 << 40);
            let mut v = vec![
                binding("device-0", base, 78 * gib, 0, false),
                binding("device-1", base + 80 * gib, 4 * gib, 0, false),
            ];
            if extra {
                v.push(binding("device-2", base + 85 * gib, 1642 * mib, 0, false));
                v.push(binding("device-3", base + 87 * gib, 1530 * mib, 0, false));
                // Tail allocation shifted from device-2 -> device-4.
                v.push(binding("device-4", base + 89 * gib, 64 * mib, 0, false));
            } else {
                v.push(binding("device-2", base + 85 * gib, 64 * mib, 0, false));
            }
            v.push(binding("host-ctl", base + 90 * gib, 4 * mib, 1, false));
            v.push(binding("kv-0", base + 92 * gib, 180 * gib, 0, true));
            v
        };
        let allocs = [
            base_allocs(0, false),
            base_allocs(1, true),
            base_allocs(2, false),
            base_allocs(3, true),
        ];
        let slices: Vec<(usize, &[RankAllocationBinding])> = allocs
            .iter()
            .enumerate()
            .map(|(r, v)| (r, v.as_slice()))
            .collect();
        let plan_r1 = plan_for_rank(&[
            ("device-0", 78 * gib, 78 * gib),
            ("device-1", 4 * gib, 0),
            ("device-2", 1642 * mib, 0),
            ("device-3", 1530 * mib, 0),
            ("device-4", 64 * mib, 64 * mib),
        ]);
        assert!(audit_rank_fixed_device_asymmetry_slices(&slices, 0, &plan_r1).is_none());
        let report = audit_rank_fixed_device_asymmetry_slices(&slices, 1, &plan_r1)
            .expect("rank 1 must report +3.10 GiB asymmetry");
        assert_eq!(report.rank, 1);
        assert_eq!(report.min_rank, 0);
        assert_eq!(report.extra_bytes, 3172 * mib);
        assert_eq!(report.alloc_delta, 2);
        assert_eq!(
            report.extras,
            vec![
                ExtraDeviceAllocation {
                    name: "device-2".into(),
                    bytes: 1642 * mib,
                    stored_bytes: 0,
                },
                ExtraDeviceAllocation {
                    name: "device-3".into(),
                    bytes: 1530 * mib,
                    stored_bytes: 0,
                },
            ]
        );
        let note = format_asymmetry_note(&report);
        assert!(note.contains("rank 2/4"), "{note}");
        assert!(note.contains("+3.10 GiB (+2 alloc(s))"), "{note}");
        assert!(note.contains("device-2 (1.60 GiB, 0 B stored)"), "{note}");
        assert!(note.contains("device-3 (1.49 GiB, 0 B stored)"), "{note}");
    }

    #[test]
    fn isolates_partial_single_segment_and_stored_bytes_asymmetry() {
        let mib = 1u64 << 20;
        let gib = 1u64 << 30;
        // Mirrors Run 2 pr41 (69,445 middle rank): rank 0 has +2 segments
        // (1,642 + 1,530 MiB), rank 1 has +1 segment (1,642 MiB), ranks 2-3
        // are full (world minimum).
        let rank_allocs = |r: u32, extra_sizes: &[u64]| {
            let base = 0x80_0000_0000u64 + u64::from(r) * (1 << 40);
            let mut v = vec![binding("device-0", base, 78 * gib, 0, false)];
            for (idx, &sz) in extra_sizes.iter().enumerate() {
                v.push(binding(
                    &format!("device-{}", idx + 1),
                    base + (80 + idx as u64 * 2) * gib,
                    sz,
                    0,
                    false,
                ));
            }
            v
        };
        let allocs = [
            rank_allocs(0, &[1642 * mib, 1530 * mib]),
            rank_allocs(1, &[1642 * mib]),
            rank_allocs(2, &[]),
            rank_allocs(3, &[]),
        ];
        let slices: Vec<(usize, &[RankAllocationBinding])> = allocs
            .iter()
            .enumerate()
            .map(|(r, v)| (r, v.as_slice()))
            .collect();
        let plan_r1 = plan_for_rank(&[
            ("device-0", 78 * gib, 78 * gib),
            ("device-1", 1642 * mib, 256 * mib),
        ]);
        let report = audit_rank_fixed_device_asymmetry_slices(&slices, 1, &plan_r1)
            .expect("middle rank must report +1.60 GiB asymmetry");
        assert_eq!(report.min_rank, 2);
        assert_eq!(report.extra_bytes, 1642 * mib);
        assert_eq!(report.alloc_delta, 1);
        assert_eq!(report.extras.len(), 1);
        assert_eq!(report.extras[0].stored_bytes, 256 * mib);
        let note = format_asymmetry_note(&report);
        assert!(note.contains("rank 2/4"), "{note}");
        assert!(note.contains("+1.60 GiB (+1 alloc(s))"), "{note}");
        assert!(note.contains("256.0 MiB stored"), "{note}");
    }

    #[test]
    fn handles_unsorted_rank_view_slices_by_rank_id() {
        let mib = 1u64 << 20;
        let gib = 1u64 << 30;
        let light = vec![binding("device-0", 0x80_0000_0000, 78 * gib, 0, false)];
        let heavy = vec![
            binding("device-0", 0x180_0000_0000, 78 * gib, 0, false),
            binding("device-1", 0x180_0000_0000 + 80 * gib, 1642 * mib, 0, false),
        ];
        // Deliberately unsorted rank_ids: indices do not equal rank_id.
        let slices: Vec<(usize, &[RankAllocationBinding])> = vec![
            (3, heavy.as_slice()),
            (2, light.as_slice()),
            (0, light.as_slice()),
            (1, heavy.as_slice()),
        ];
        let plan_r3 = plan_for_rank(&[
            ("device-0", 78 * gib, 78 * gib),
            ("device-1", 1642 * mib, 0),
        ]);
        assert!(audit_rank_fixed_device_asymmetry_slices(&slices, 0, &plan_r3).is_none());
        assert!(audit_rank_fixed_device_asymmetry_slices(&slices, 2, &plan_r3).is_none());
        let report = audit_rank_fixed_device_asymmetry_slices(&slices, 3, &plan_r3)
            .expect("rank 3 must be matched by rank_id even when placed at index 0");
        assert_eq!(report.rank, 3);
        assert_eq!(report.min_rank, 0);
        assert_eq!(report.extra_bytes, 1642 * mib);
        assert_eq!(report.extras.len(), 1);
        assert_eq!(report.extras[0].name, "device-1");
    }

    #[test]
    fn validated_world_single_flight_deduplicates_four_ranks_and_prunes_on_owner_drop() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Barrier;

        let make_world = || -> std::result::Result<ValidatedWorld, WorldError> {
            let schedules = vec![
                ember_core::rank::schedule::RankSchedule {
                    rank: 0,
                    steps: Vec::new(),
                },
                ember_core::rank::schedule::RankSchedule {
                    rank: 1,
                    steps: Vec::new(),
                },
            ];
            let mapping = ember_core::rank::WorldMapping::from_schedules(&schedules)?;
            mapping.validate()?;
            Ok(ValidatedWorld { schedules, mapping })
        };

        let cache: Mutex<HashMap<WorldCacheKey, WorldCacheEntry>> = Mutex::new(HashMap::new());
        let owner = Arc::new(42u64);
        let key: WorldCacheKey = ([7u8; 32], Arc::as_ptr(&owner) as usize);
        let calls = Arc::new(AtomicUsize::new(0));
        let bar = Arc::new(Barrier::new(4));

        // 4 concurrent ranks coalesce onto a single validation and share the exact `Arc`.
        let outcomes: Vec<Arc<ValidatedWorld>> = std::thread::scope(|s| {
            let handles: Vec<_> = (0..4)
                .map(|_| {
                    let cache = &cache;
                    let owner_w: OwnerWeak = Arc::downgrade(&owner) as OwnerWeak;
                    let calls = Arc::clone(&calls);
                    let bar = Arc::clone(&bar);
                    s.spawn(move || {
                        bar.wait();
                        validated_world_single_flight(cache, key, owner_w, || {
                            calls.fetch_add(1, Ordering::SeqCst);
                            std::thread::sleep(std::time::Duration::from_millis(15));
                            make_world()
                        })
                        .expect("valid world")
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        assert_eq!(
            calls.load(Ordering::SeqCst),
            1,
            "world must validate once across 4 ranks"
        );
        for w in &outcomes[1..] {
            assert!(Arc::ptr_eq(&outcomes[0], w));
        }

        // Subsequent rank hit also reuses cache without calling validate.
        let hit =
            validated_world_single_flight(&cache, key, Arc::downgrade(&owner) as OwnerWeak, || {
                calls.fetch_add(1, Ordering::SeqCst);
                make_world()
            })
            .unwrap();
        assert!(Arc::ptr_eq(&outcomes[0], &hit));
        assert_eq!(calls.load(Ordering::SeqCst), 1);

        // Once the owning package drops, stale entries are pruned automatically on next call.
        drop(owner);
        let owner2 = Arc::new(99u64);
        let err_key: WorldCacheKey = ([8u8; 32], Arc::as_ptr(&owner2) as usize);
        let err_calls = Arc::new(AtomicUsize::new(0));
        let err_bar = Arc::new(Barrier::new(4));
        std::thread::scope(|s| {
            let handles: Vec<_> = (0..4)
                .map(|_| {
                    let cache = &cache;
                    let owner_w: OwnerWeak = Arc::downgrade(&owner2) as OwnerWeak;
                    let err_calls = Arc::clone(&err_calls);
                    let err_bar = Arc::clone(&err_bar);
                    s.spawn(move || {
                        err_bar.wait();
                        validated_world_single_flight(cache, err_key, owner_w, || {
                            err_calls.fetch_add(1, Ordering::SeqCst);
                            std::thread::sleep(std::time::Duration::from_millis(15));
                            ember_core::rank::validate_payload2_world(&[])
                        })
                    })
                })
                .collect();
            for h in handles {
                assert!(h.join().unwrap().is_err());
            }
        });
        assert_eq!(err_calls.load(Ordering::SeqCst), 1);
        assert!(
            cache.lock().unwrap().is_empty(),
            "stale dropped entry must be pruned and errors must not be cached"
        );
    }

    #[test]
    fn single_flight_waiters_re_elect_one_leader_and_cache_after_leader_panic() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Barrier;

        let make_world = || -> std::result::Result<ValidatedWorld, WorldError> {
            let schedules = vec![ember_core::rank::schedule::RankSchedule {
                rank: 0,
                steps: Vec::new(),
            }];
            let mapping = ember_core::rank::WorldMapping::from_schedules(&schedules)?;
            Ok(ValidatedWorld { schedules, mapping })
        };

        let cache: Mutex<HashMap<WorldCacheKey, WorldCacheEntry>> = Mutex::new(HashMap::new());
        let owner = Arc::new(77u64);
        let key: WorldCacheKey = ([0x5Au8; 32], Arc::as_ptr(&owner) as usize);
        let leader_entered = Arc::new(Barrier::new(2));
        let waiters_ready = Arc::new(Barrier::new(4));
        let recovery_calls = Arc::new(AtomicUsize::new(0));

        let outcomes: Vec<Arc<ValidatedWorld>> = std::thread::scope(|s| {
            // Panicking initial leader holds the `Building` slot until all 3
            // waiters have queued on its condvar, then panics.
            let c_lead = &cache;
            let ow_lead: OwnerWeak = Arc::downgrade(&owner) as OwnerWeak;
            let le = Arc::clone(&leader_entered);
            let wr = Arc::clone(&waiters_ready);
            let panicking = s.spawn(move || {
                let _ = validated_world_single_flight(
                    c_lead,
                    key,
                    ow_lead,
                    || -> std::result::Result<ValidatedWorld, WorldError> {
                        le.wait();
                        wr.wait();
                        std::thread::sleep(std::time::Duration::from_millis(10));
                        panic!("simulated leader panic");
                    },
                );
            });

            // Wait until the leader has inserted `Building` into `cache`.
            leader_entered.wait();

            let mut handles = Vec::new();
            for _ in 0..3 {
                let c = &cache;
                let ow: OwnerWeak = Arc::downgrade(&owner) as OwnerWeak;
                let wr = Arc::clone(&waiters_ready);
                let rc = Arc::clone(&recovery_calls);
                handles.push(s.spawn(move || {
                    wr.wait();
                    validated_world_single_flight(c, key, ow, || {
                        rc.fetch_add(1, Ordering::SeqCst);
                        std::thread::sleep(std::time::Duration::from_millis(15));
                        make_world()
                    })
                    .expect("recovered world")
                }));
            }
            assert!(panicking.join().is_err(), "initial leader must panic");
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        assert_eq!(
            recovery_calls.load(Ordering::SeqCst),
            1,
            "waking waiters must re-elect exactly one leader after a panic"
        );
        for w in &outcomes[1..] {
            assert!(Arc::ptr_eq(&outcomes[0], w));
        }

        // Subsequent caller hits the cached `Ready` entry with zero extra calls.
        let cached =
            validated_world_single_flight(&cache, key, Arc::downgrade(&owner) as OwnerWeak, || {
                recovery_calls.fetch_add(1, Ordering::SeqCst);
                make_world()
            })
            .expect("cached hit");
        assert!(Arc::ptr_eq(&outcomes[0], &cached));
        assert_eq!(recovery_calls.load(Ordering::SeqCst), 1);
    }
}
