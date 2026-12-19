//! Per-rank execution schedule: reserve, allocate/map, then view.
//!
//! [`RankSchedule::for_world_n`] turns a validated [`RankTable`] of any
//! coherent degree into one ordered schedule per rank, indexed by rank id
//! (not section position). [`RankSchedule::for_world`] is the two-rank
//! shorthand kept for callers that must have exactly two ranks. Each schedule
//! is the metadata half of bringing one rank up:
//!
//! 1. reserve the rank's VA arenas, in the order the section declares them;
//! 2. allocate each DEVICE/MAPPED_HOST allocation or map each PEER allocation,
//!    in the order the bundle declares them;
//! 3. view every tensor the rank owns, in catalog order.
//!
//! This module is pure metadata: it reads no payload, opens no device, maps
//! nothing, starts no thread and claims no signature. It refuses a table it
//! cannot schedule without guessing, and it never emits a partial schedule:
//! every check runs before the first step is returned.
//!
//! PEER (`memory == 2`) is always [`ScheduleStep::MapPeer`], never
//! [`ScheduleStep::Allocate`], and is excluded from the cross-rank owned-range
//! check because mapping another rank's allocation on purpose is the one
//! legitimate overlap.
//!
//! A zero-byte allocation extent cannot prove that any nonzero view is
//! contained, so the only accepted view of such an allocation is a zero-byte
//! view at offset zero. The plan reader treats a zero extent as "unknown";
//! this layer treats it as unprovable and refuses rather than guessing.

#[cfg(test)]
use std::collections::HashSet;

use thiserror::Error;

use crate::rank::plan::{
    fast_map_with_capacity, fast_set_with_capacity, find_cross_rank_overlap, DeviceRange, FastMap,
    FastSet, RankSection, RankTable, RankTensorView, Tensor, TensorStorage, VaRange,
};
use crate::rank::RankId;

/// One rank's ordered bring-up steps.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RankSchedule {
    pub rank: RankId,
    /// Reservations, then allocations/mappings, then views.
    pub steps: Vec<ScheduleStep>,
}

/// One step in a rank's schedule.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScheduleStep {
    /// Reserve a VA arena before any allocation lands in it.
    Reserve { range: VaRange },
    /// Create/allocate a DEVICE or MAPPED_HOST allocation.
    Allocate { allocation: DeviceRange },
    /// Map a PEER allocation owned by the other rank.
    MapPeer { allocation: DeviceRange },
    /// Bind a prepared weight view over an already allocated/mapped allocation.
    View { tensor: Tensor },
    /// Bind a signed payload-backed tensor view (an ABI5 Engram shard or other
    /// rank-local plane) that has no device allocation copy.
    ViewPayload { tensor: RankTensorView },
}

/// Result of deriving schedules from a rank table.
pub type ScheduleResult<T> = std::result::Result<T, ScheduleError>;

/// Why a rank table cannot be turned into a rank schedule.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ScheduleError {
    #[error(
        "the world declares tp={declared_tp} with {sections} rank section(s); a schedule requires one section per declared rank"
    )]
    UnsupportedWorld { declared_tp: usize, sections: usize },

    #[error("rank sections must be exactly ranks 0..n with no duplicates, got {ranks:?}")]
    InvalidRanks { ranks: Vec<RankId> },

    #[error(
        "the world is coherent with {degree} ranks, but this two-rank API cannot schedule it; use for_world_n"
    )]
    TwoRankOnly { degree: usize },

    #[error("rank {rank} carries no tensors; a schedule cannot prove what it views")]
    EmptyTensorSection { rank: RankId },

    #[error("rank {rank} has a tensor with an empty name; tensor ownership is unprovable")]
    EmptyTensorName { rank: RankId },

    #[error("rank {rank} has an allocation with an empty name; tensor references cannot resolve")]
    EmptyAllocationName { rank: RankId },

    #[error(
        "rank {rank} declares allocation {name} more than once; allocation names must be unique within a rank"
    )]
    DuplicateAllocation { rank: RankId, name: String },

    #[error(
        "rank {rank} lists tensor {name} more than once; every tensor must be scheduled exactly once"
    )]
    DuplicateTensor { rank: RankId, name: String },

    #[error(
        "tensor {tensor} is owned by rank {first_rank} and rank {second_rank}; a tensor must be owned by exactly one rank"
    )]
    DuplicateTensorOwnership {
        tensor: String,
        first_rank: RankId,
        second_rank: RankId,
    },

    #[error(
        "rank {rank} tensor {tensor} names allocation {allocation}, which the rank does not declare"
    )]
    UnknownAllocation {
        rank: RankId,
        tensor: String,
        allocation: String,
    },

    #[error(
        "rank {rank} allocation {allocation} has memory kind {memory}; expected 0 (DEVICE), 1 (MAPPED_HOST) or 2 (PEER)"
    )]
    UnknownMemoryKind {
        rank: RankId,
        allocation: String,
        memory: u64,
    },

    #[error("rank {rank} reservation {base:#x}+{bytes} overflows the address space")]
    ReservationOverflow { rank: RankId, base: u64, bytes: u64 },

    #[error("rank {rank} allocation {allocation} at {va:#x}+{bytes} overflows the address space")]
    AllocationOverflow {
        rank: RankId,
        allocation: String,
        va: u64,
        bytes: u64,
    },

    #[error("rank {rank} tensor {tensor} offset {offset}+{bytes} overflows the address space")]
    TensorOffsetOverflow {
        rank: RankId,
        tensor: String,
        offset: u64,
        bytes: u64,
    },

    #[error("rank {rank} tensor {tensor} VA range {base:#x}+{bytes} overflows the address space")]
    TensorVaOverflow {
        rank: RankId,
        tensor: String,
        base: u64,
        bytes: u64,
    },

    #[error(
        "rank {rank} tensor {tensor} VA does not match allocation {allocation} address plus offset; expected {expected:?}, actual {actual:?}"
    )]
    TensorVaMismatch {
        rank: RankId,
        tensor: String,
        allocation: String,
        expected: Option<VaRange>,
        actual: Option<VaRange>,
    },

    #[error(
        "rank {rank} tensor {tensor} view {offset}+{extent} exceeds allocation {allocation} extent {allocation_extent}"
    )]
    ViewOutOfRange {
        rank: RankId,
        tensor: String,
        allocation: String,
        offset: u64,
        extent: u64,
        allocation_extent: u64,
    },

    #[error(
        "rank {first_rank} reservation {first_base:#x}+{first_bytes} overlaps rank {second_rank} reservation {second_base:#x}+{second_bytes}; per-rank reservations must be disjoint"
    )]
    ReservationOverlap {
        first_rank: RankId,
        first_base: u64,
        first_bytes: u64,
        second_rank: RankId,
        second_base: u64,
        second_bytes: u64,
    },

    #[error(
        "rank {first_rank} allocation {first_name} {first_base:#x}+{first_bytes} overlaps rank {second_rank} allocation {second_name} {second_base:#x}+{second_bytes}; owned allocations must be disjoint across ranks"
    )]
    AllocationOverlap {
        first_rank: RankId,
        first_name: String,
        first_base: u64,
        first_bytes: u64,
        second_rank: RankId,
        second_name: String,
        second_base: u64,
        second_bytes: u64,
    },

    #[error(
        "rank {rank} views tensor {tensor} before allocation {allocation} is allocated or mapped"
    )]
    ViewBeforeAllocation {
        rank: RankId,
        tensor: String,
        allocation: String,
    },

    #[error("rank {rank} step {step} is out of order: {detail}")]
    StepOutOfOrder {
        rank: RankId,
        step: usize,
        detail: String,
    },
}

impl RankSchedule {
    /// Derive every rank schedule of one coherent world, or refuse the whole
    /// table.
    ///
    /// The result is indexed by rank id: `schedules[rank].rank == rank`
    /// regardless of section order; sections are located by their `rank` field.
    /// `schedules.len()` is the world's degree.
    pub fn for_world_n(table: &RankTable) -> ScheduleResult<Vec<RankSchedule>> {
        let sections = validate(table)?;
        sections
            .into_iter()
            .map(build_schedule)
            .collect::<ScheduleResult<Vec<_>>>()
    }

    /// Derive exactly the two rank schedules, or refuse the whole table.
    ///
    /// `[0]` is rank 0 and `[1]` is rank 1 regardless of section order; sections
    /// are located by their `rank` field. A coherent world of any other degree
    /// is refused with [`ScheduleError::TwoRankOnly`] (not an unsupported
    /// world); call [`RankSchedule::for_world_n`] for those.
    pub fn for_world(table: &RankTable) -> ScheduleResult<[RankSchedule; 2]> {
        let schedules = Self::for_world_n(table)?;
        let degree = schedules.len();
        schedules
            .try_into()
            .map_err(|_| ScheduleError::TwoRankOnly { degree })
    }

    /// Derive one ABI5 rank's schedule from its planned `Payload2RankView`.
    ///
    /// Payload-2 ranks are separate processes (or separate rank views), so
    /// their virtual addresses may legitimately be identical; this builder
    /// validates only the selected rank's internal extents and never applies
    /// the same-process format-4/6 cross-rank disjointness rule. It accepts
    /// payload-backed Engram shard views (`ViewPayload`) as first-class tensor
    /// views instead of refusing a rank that owns weights but no device copy.
    pub fn for_payload2_rank(
        view: &crate::payload2::Payload2RankView,
    ) -> ScheduleResult<RankSchedule> {
        let rank = view.rank as RankId;
        if view.tensors.is_empty() {
            return Err(ScheduleError::EmptyTensorSection { rank });
        }
        let mut allocations: FastMap<&str, (&crate::payload2::RankAllocationBinding, u64)> =
            fast_map_with_capacity(view.allocations.len());
        for allocation in &view.allocations {
            if allocation.name.is_empty() {
                return Err(ScheduleError::EmptyAllocationName { rank });
            }
            if allocation.memory > 2 {
                return Err(ScheduleError::UnknownMemoryKind {
                    rank,
                    allocation: allocation.name.clone(),
                    memory: allocation.memory,
                });
            }
            if allocation.extent == 0 {
                return Err(ScheduleError::AllocationOverflow {
                    rank,
                    allocation: allocation.name.clone(),
                    va: allocation.address.unwrap_or(0),
                    bytes: allocation.extent,
                });
            }
            if let Some(address) = allocation.address {
                if address.checked_add(allocation.extent).is_none() {
                    return Err(ScheduleError::AllocationOverflow {
                        rank,
                        allocation: allocation.name.clone(),
                        va: address,
                        bytes: allocation.extent,
                    });
                }
            }
            if allocations
                .insert(allocation.name.as_str(), (allocation, allocation.extent))
                .is_some()
            {
                return Err(ScheduleError::DuplicateAllocation {
                    rank,
                    name: allocation.name.clone(),
                });
            }
        }
        for reservation in &view.reservations {
            if reservation.base.checked_add(reservation.size).is_none() {
                return Err(ScheduleError::ReservationOverflow {
                    rank,
                    base: reservation.base,
                    bytes: reservation.size,
                });
            }
        }
        let mut tensors: FastSet<&str> = fast_set_with_capacity(view.tensors.len());
        let mut last_alloc: Option<(&str, (&crate::payload2::RankAllocationBinding, u64))> = None;
        for tensor in &view.tensors {
            if tensor.name.is_empty() {
                return Err(ScheduleError::EmptyTensorName { rank });
            }
            if !tensors.insert(tensor.name.as_str()) {
                return Err(ScheduleError::DuplicateTensor {
                    rank,
                    name: tensor.name.clone(),
                });
            }
            match &tensor.storage {
                TensorStorage::Allocation { allocation, offset } => {
                    let (binding, extent) = if let Some((last_name, entry)) = last_alloc {
                        if last_name == allocation.as_str() {
                            entry
                        } else {
                            let found =
                                allocations
                                    .get(allocation.as_str())
                                    .copied()
                                    .ok_or_else(|| ScheduleError::UnknownAllocation {
                                        rank,
                                        tensor: tensor.name.clone(),
                                        allocation: allocation.clone(),
                                    })?;
                            last_alloc = Some((found.0.name.as_str(), found));
                            found
                        }
                    } else {
                        let found =
                            allocations
                                .get(allocation.as_str())
                                .copied()
                                .ok_or_else(|| ScheduleError::UnknownAllocation {
                                    rank,
                                    tensor: tensor.name.clone(),
                                    allocation: allocation.clone(),
                                })?;
                        last_alloc = Some((found.0.name.as_str(), found));
                        found
                    };
                    let end = offset.checked_add(tensor.bytes).ok_or_else(|| {
                        ScheduleError::TensorOffsetOverflow {
                            rank,
                            tensor: tensor.name.clone(),
                            offset: *offset,
                            bytes: tensor.bytes,
                        }
                    })?;
                    if end > extent {
                        return Err(ScheduleError::ViewOutOfRange {
                            rank,
                            tensor: tensor.name.clone(),
                            allocation: allocation.clone(),
                            offset: *offset,
                            extent: tensor.bytes,
                            allocation_extent: extent,
                        });
                    }
                    let expected = binding
                        .address
                        .map(|address| VaRange::new(address.saturating_add(*offset), tensor.bytes));
                    if expected != tensor.va {
                        return Err(ScheduleError::TensorVaMismatch {
                            rank,
                            tensor: tensor.name.clone(),
                            allocation: allocation.clone(),
                            expected,
                            actual: tensor.va,
                        });
                    }
                }
                TensorStorage::Payload { payload_id, offset } => {
                    if payload_id.is_empty() || tensor.bytes == 0 {
                        return Err(ScheduleError::ViewOutOfRange {
                            rank,
                            tensor: tensor.name.clone(),
                            allocation: "<payload>".into(),
                            offset: *offset,
                            extent: tensor.bytes,
                            allocation_extent: 0,
                        });
                    }
                }
            }
        }
        let mut steps = Vec::with_capacity(
            view.reservations.len() + view.allocations.len() + view.tensors.len(),
        );
        for reservation in &view.reservations {
            steps.push(ScheduleStep::Reserve {
                range: VaRange::new(reservation.base, reservation.size),
            });
        }
        for allocation in &view.allocations {
            let range = DeviceRange {
                name: allocation.name.clone(),
                va: allocation.address.unwrap_or(0),
                bytes: allocation.extent,
                memory: allocation.memory,
            };
            if allocation.memory == 2 {
                steps.push(ScheduleStep::MapPeer { allocation: range });
            } else {
                steps.push(ScheduleStep::Allocate { allocation: range });
            }
        }
        for tensor in &view.tensors {
            if matches!(tensor.storage, TensorStorage::Payload { .. }) {
                steps.push(ScheduleStep::ViewPayload {
                    tensor: tensor.clone(),
                });
            } else {
                let TensorStorage::Allocation { allocation, offset } = &tensor.storage else {
                    unreachable!()
                };
                steps.push(ScheduleStep::View {
                    tensor: Tensor {
                        name: tensor.name.clone(),
                        dtype: tensor.dtype.clone(),
                        bytes: tensor.bytes,
                        allocation: allocation.clone(),
                        offset: *offset,
                        va: tensor.va,
                    },
                });
            }
        }
        // Every reservation, allocation/mapping, and view invariant verified
        // above is preserved by the strict Reserve -> Allocate/MapPeer -> View
        // emission order, so an extra full-step re-hashing pass is unnecessary.
        Ok(RankSchedule { rank, steps })
    }

    #[cfg(test)]
    pub(crate) fn validate_steps_for_test(
        rank: RankId,
        steps: &[ScheduleStep],
    ) -> ScheduleResult<()> {
        validate_steps(rank, steps)
    }

    /// Derive every rank schedule of one ABI5 world. The views must be
    /// ordered by rank id; rank-local schedules are independent and may share
    /// virtual addresses because ABI5 ranks are separate processes.
    pub fn for_payload2_world(
        views: &[crate::payload2::Payload2RankView],
    ) -> ScheduleResult<Vec<RankSchedule>> {
        if views.is_empty()
            || views
                .iter()
                .enumerate()
                .any(|(pos, view)| view.rank as RankId != pos)
        {
            let ranks: Vec<RankId> = views.iter().map(|view| view.rank as RankId).collect();
            return Err(ScheduleError::InvalidRanks { ranks });
        }
        let total_tensors: usize = views.iter().map(|view| view.tensors.len()).sum();
        if views.len() >= 2 && total_tensors >= 1024 {
            // Rank-local schedule builds are completely independent; fan ranks
            // 1..N onto scoped workers while the caller builds rank 0, then
            // join in strict rank order so lowest-rank error precedence is
            // preserved deterministically.
            return std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(views.len() - 1);
                for view in &views[1..] {
                    handles.push(scope.spawn(move || Self::for_payload2_rank(view)));
                }
                let first = Self::for_payload2_rank(&views[0]);
                let mut rest = Vec::with_capacity(handles.len());
                for handle in handles {
                    rest.push(handle.join().expect("rank schedule worker panicked"));
                }
                let mut schedules = Vec::with_capacity(views.len());
                schedules.push(first?);
                for result in rest {
                    schedules.push(result?);
                }
                Ok(schedules)
            });
        }
        views.iter().map(Self::for_payload2_rank).collect()
    }
}

/// Run every check before any step is emitted.
fn validate(table: &RankTable) -> ScheduleResult<Vec<&RankSection>> {
    let sections = locate_sections(table)?;
    for section in &sections {
        validate_rank(section)?;
    }
    validate_ownership(&sections)?;
    validate_cross_rank(&sections)?;
    Ok(sections)
}

/// Locate one section per rank, ordered by rank id. A table is only schedulable
/// when it declares one section per rank and every rank `0..n` appears exactly
/// once.
fn locate_sections(table: &RankTable) -> ScheduleResult<Vec<&RankSection>> {
    let degree = table.sections.len();
    if table.declared_tp == 0 || table.declared_tp != degree {
        return Err(ScheduleError::UnsupportedWorld {
            declared_tp: table.declared_tp,
            sections: degree,
        });
    }
    let ranks: Vec<RankId> = table.sections.iter().map(|section| section.rank).collect();
    let mut ordered: Vec<Option<&RankSection>> = vec![None; degree];
    for section in &table.sections {
        if section.rank >= degree || ordered[section.rank].replace(section).is_some() {
            return Err(ScheduleError::InvalidRanks { ranks });
        }
    }
    let mut located = Vec::with_capacity(degree);
    for slot in ordered {
        let Some(section) = slot else {
            return Err(ScheduleError::InvalidRanks { ranks });
        };
        located.push(section);
    }
    Ok(located)
}

fn validate_rank(section: &RankSection) -> ScheduleResult<()> {
    let rank = section.rank;
    if section.tensors.is_empty() {
        return Err(ScheduleError::EmptyTensorSection { rank });
    }

    for range in &section.va_ranges {
        if range.base.checked_add(range.bytes).is_none() {
            return Err(ScheduleError::ReservationOverflow {
                rank,
                base: range.base,
                bytes: range.bytes,
            });
        }
    }

    let mut allocations: FastMap<&str, &DeviceRange> =
        fast_map_with_capacity(section.devices.len());
    for device in &section.devices {
        if device.name.is_empty() {
            return Err(ScheduleError::EmptyAllocationName { rank });
        }
        if device.memory > 2 {
            return Err(ScheduleError::UnknownMemoryKind {
                rank,
                allocation: device.name.clone(),
                memory: device.memory,
            });
        }
        if device.va != 0 && device.va.checked_add(device.bytes).is_none() {
            return Err(ScheduleError::AllocationOverflow {
                rank,
                allocation: device.name.clone(),
                va: device.va,
                bytes: device.bytes,
            });
        }
        if allocations.insert(device.name.as_str(), device).is_some() {
            return Err(ScheduleError::DuplicateAllocation {
                rank,
                name: device.name.clone(),
            });
        }
    }

    let mut tensors: FastSet<&str> = fast_set_with_capacity(section.tensors.len());
    let mut last_alloc: Option<(&str, &DeviceRange)> = None;
    for tensor in &section.tensors {
        if tensor.name.is_empty() {
            return Err(ScheduleError::EmptyTensorName { rank });
        }
        if !tensors.insert(tensor.name.as_str()) {
            return Err(ScheduleError::DuplicateTensor {
                rank,
                name: tensor.name.clone(),
            });
        }
        let device = if let Some((last_name, last_dev)) = last_alloc {
            if last_name == tensor.allocation.as_str() {
                last_dev
            } else {
                let found = allocations
                    .get(tensor.allocation.as_str())
                    .copied()
                    .ok_or_else(|| ScheduleError::UnknownAllocation {
                        rank,
                        tensor: tensor.name.clone(),
                        allocation: tensor.allocation.clone(),
                    })?;
                last_alloc = Some((found.name.as_str(), found));
                found
            }
        } else {
            let found = allocations
                .get(tensor.allocation.as_str())
                .copied()
                .ok_or_else(|| ScheduleError::UnknownAllocation {
                    rank,
                    tensor: tensor.name.clone(),
                    allocation: tensor.allocation.clone(),
                })?;
            last_alloc = Some((found.name.as_str(), found));
            found
        };
        validate_view(rank, tensor, device)?;
    }

    Ok(())
}

fn validate_view(rank: RankId, tensor: &Tensor, device: &DeviceRange) -> ScheduleResult<()> {
    let extent = tensor.offset.checked_add(tensor.bytes).ok_or_else(|| {
        ScheduleError::TensorOffsetOverflow {
            rank,
            tensor: tensor.name.clone(),
            offset: tensor.offset,
            bytes: tensor.bytes,
        }
    })?;
    if extent > device.bytes {
        return Err(ScheduleError::ViewOutOfRange {
            rank,
            tensor: tensor.name.clone(),
            allocation: device.name.clone(),
            offset: tensor.offset,
            extent: tensor.bytes,
            allocation_extent: device.bytes,
        });
    }

    // The recorded tensor VA is checked for arithmetic before it is compared;
    // a range that cannot exist is not a mismatch.
    if let Some(actual) = tensor.va {
        if actual.base.checked_add(actual.bytes).is_none() {
            return Err(ScheduleError::TensorVaOverflow {
                rank,
                tensor: tensor.name.clone(),
                base: actual.base,
                bytes: actual.bytes,
            });
        }
    }

    let expected = if device.va == 0 {
        None
    } else {
        let base = device.va.checked_add(tensor.offset).ok_or_else(|| {
            ScheduleError::TensorVaOverflow {
                rank,
                tensor: tensor.name.clone(),
                base: device.va,
                bytes: tensor.offset,
            }
        })?;
        // `device.va + device.bytes` was checked above and
        // `tensor.offset + tensor.bytes <= device.bytes`, but keep the
        // arithmetic explicit: the expected range must itself be representable.
        base.checked_add(tensor.bytes)
            .ok_or_else(|| ScheduleError::TensorVaOverflow {
                rank,
                tensor: tensor.name.clone(),
                base,
                bytes: tensor.bytes,
            })?;
        Some(VaRange::new(base, tensor.bytes))
    };

    if expected != tensor.va {
        return Err(ScheduleError::TensorVaMismatch {
            rank,
            tensor: tensor.name.clone(),
            allocation: device.name.clone(),
            expected,
            actual: tensor.va,
        });
    }
    Ok(())
}

/// Every tensor name must be owned by exactly one rank.
fn validate_ownership(sections: &[&RankSection]) -> ScheduleResult<()> {
    let total_tensors: usize = sections.iter().map(|s| s.tensors.len()).sum();
    let mut owners: FastMap<&str, RankId> = fast_map_with_capacity(total_tensors);
    for section in sections {
        for tensor in &section.tensors {
            if let Some(first_rank) = owners.insert(tensor.name.as_str(), section.rank) {
                return Err(ScheduleError::DuplicateTensorOwnership {
                    tensor: tensor.name.clone(),
                    first_rank,
                    second_rank: section.rank,
                });
            }
        }
    }
    Ok(())
}

/// Reservations and owned allocations must be pairwise disjoint across ranks,
/// exactly like [`RankTable::validate`]. PEER allocations are excluded: an
/// intentional peer mapping may overlap the owner's range.
fn validate_cross_rank(sections: &[&RankSection]) -> ScheduleResult<()> {
    if let Some(((first_rank, a), (second_rank, b))) =
        find_cross_rank_overlap(sections.iter().flat_map(|section| {
            section.va_ranges.iter().map(|range| {
                (
                    range.base,
                    range.base.saturating_add(range.bytes),
                    section.rank,
                    *range,
                )
            })
        }))
    {
        return Err(ScheduleError::ReservationOverlap {
            first_rank,
            first_base: a.base,
            first_bytes: a.bytes,
            second_rank,
            second_base: b.base,
            second_bytes: b.bytes,
        });
    }

    if let Some(((first_rank, a), (second_rank, b))) =
        find_cross_rank_overlap(sections.iter().flat_map(|section| {
            section
                .devices
                .iter()
                .filter(|device| device.memory != 2 && device.va != 0)
                .map(|device| {
                    (
                        device.va,
                        device.va.saturating_add(device.bytes),
                        section.rank,
                        device,
                    )
                })
        }))
    {
        return Err(ScheduleError::AllocationOverlap {
            first_rank,
            first_name: a.name.clone(),
            first_base: a.va,
            first_bytes: a.bytes,
            second_rank,
            second_name: b.name.clone(),
            second_base: b.va,
            second_bytes: b.bytes,
        });
    }

    Ok(())
}

fn build_schedule(section: &RankSection) -> ScheduleResult<RankSchedule> {
    let mut steps =
        Vec::with_capacity(section.va_ranges.len() + section.devices.len() + section.tensors.len());
    for range in &section.va_ranges {
        steps.push(ScheduleStep::Reserve { range: *range });
    }
    for device in &section.devices {
        if device.memory == 2 {
            steps.push(ScheduleStep::MapPeer {
                allocation: device.clone(),
            });
        } else {
            steps.push(ScheduleStep::Allocate {
                allocation: device.clone(),
            });
        }
    }
    for tensor in &section.tensors {
        steps.push(ScheduleStep::View {
            tensor: tensor.clone(),
        });
    }
    Ok(RankSchedule {
        rank: section.rank,
        steps,
    })
}

/// A real pass over the emitted steps: reservations first, then every
/// allocation/mapping, then views that only reference step 2 allocations.
#[cfg(test)]
fn validate_steps(rank: RankId, steps: &[ScheduleStep]) -> ScheduleResult<()> {
    let mut allocated: HashSet<&str> = HashSet::new();
    let mut saw_allocation = false;
    let mut saw_view = false;
    for (index, step) in steps.iter().enumerate() {
        match step {
            ScheduleStep::Reserve { .. } => {
                if saw_allocation {
                    return Err(ScheduleError::StepOutOfOrder {
                        rank,
                        step: index,
                        detail: "a reservation appears after an allocation or mapping".into(),
                    });
                }
            }
            ScheduleStep::Allocate { allocation } | ScheduleStep::MapPeer { allocation } => {
                if saw_view {
                    return Err(ScheduleError::StepOutOfOrder {
                        rank,
                        step: index,
                        detail: "an allocation or mapping appears after a view".into(),
                    });
                }
                saw_allocation = true;
                allocated.insert(allocation.name.as_str());
            }
            ScheduleStep::View { tensor } => {
                if !allocated.contains(tensor.allocation.as_str()) {
                    return Err(ScheduleError::ViewBeforeAllocation {
                        rank,
                        tensor: tensor.name.clone(),
                        allocation: tensor.allocation.clone(),
                    });
                }
                saw_view = true;
            }
            ScheduleStep::ViewPayload { tensor } => {
                // A payload-backed view has no allocation of its own; it is a
                // checked binding over the authenticated synthetic image.
                if tensor.name.is_empty() || tensor.bytes == 0 {
                    return Err(ScheduleError::EmptyTensorName { rank });
                }
                saw_view = true;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rank::plan::{DeviceRange, RankSection, RankTable, Tensor, VaRange};
    use std::collections::{BTreeMap, BTreeSet};

    fn allocation(name: &str, va: u64, bytes: u64, memory: u64) -> DeviceRange {
        DeviceRange {
            name: name.into(),
            va,
            bytes,
            memory,
        }
    }

    fn view(name: &str, allocation: &str, offset: u64, bytes: u64, va: Option<VaRange>) -> Tensor {
        Tensor {
            name: name.into(),
            dtype: "bf16".into(),
            bytes,
            allocation: allocation.into(),
            offset,
            va,
        }
    }

    fn section(
        rank: RankId,
        tensors: Vec<Tensor>,
        devices: Vec<DeviceRange>,
        va_ranges: Vec<VaRange>,
    ) -> RankSection {
        RankSection {
            rank,
            tensors,
            devices,
            va_ranges,
        }
    }

    /// Two valid ranks with disjoint reservations and owned allocations.
    fn valid_table() -> RankTable {
        let first = section(
            0,
            vec![view("w0", "dev0", 0, 8, Some(VaRange::new(0x1000, 8)))],
            vec![allocation("dev0", 0x1000, 0x100, 0)],
            vec![VaRange::new(0x1_0000, 0x1000)],
        );
        let second = section(
            1,
            vec![view("w1", "dev1", 8, 8, Some(VaRange::new(0x2008, 8)))],
            vec![allocation("dev1", 0x2000, 0x100, 0)],
            vec![VaRange::new(0x2_0000, 0x1000)],
        );
        RankTable {
            declared_tp: 2,
            sections: vec![first, second],
        }
    }

    /// A world where rank 1 maps rank 0's allocation as PEER on purpose.
    fn peer_table() -> RankTable {
        let first = section(
            0,
            vec![view("w0", "dev0", 0, 8, Some(VaRange::new(0x1000, 8)))],
            vec![allocation("dev0", 0x1000, 0x100, 0)],
            vec![VaRange::new(0x1_0000, 0x1000)],
        );
        let second = section(
            1,
            vec![view("w1", "peer-dev0", 0, 8, Some(VaRange::new(0x1000, 8)))],
            vec![allocation("peer-dev0", 0x1000, 0x100, 2)],
            vec![VaRange::new(0x2_0000, 0x1000)],
        );
        RankTable {
            declared_tp: 2,
            sections: vec![first, second],
        }
    }

    fn view_names(schedule: &RankSchedule) -> Vec<&str> {
        schedule
            .steps
            .iter()
            .filter_map(|step| match step {
                ScheduleStep::View { tensor } => Some(tensor.name.as_str()),
                _ => None,
            })
            .collect()
    }

    /// Four valid ranks with pairwise-disjoint reservations and owned
    /// allocations, each owning exactly one tensor.
    fn four_rank_table() -> RankTable {
        let sections: Vec<RankSection> = (0..4)
            .map(|rank| {
                let rank = rank as RankId;
                let step = rank as u64 + 1;
                let va = 0x1000 * step;
                section(
                    rank,
                    vec![view(
                        &format!("w{rank}"),
                        &format!("dev{rank}"),
                        0,
                        8,
                        Some(VaRange::new(va, 8)),
                    )],
                    vec![allocation(&format!("dev{rank}"), va, 0x100, 0)],
                    vec![VaRange::new(0x1_0000 * step, 0x1000)],
                )
            })
            .collect();
        RankTable {
            declared_tp: 4,
            sections,
        }
    }

    #[test]
    fn the_same_table_yields_equal_schedules_and_equal_debug_output() {
        let table = valid_table();
        let first = RankSchedule::for_world(&table).unwrap();
        let second = RankSchedule::for_world(&table).unwrap();
        assert_eq!(first, second);
        assert_eq!(format!("{first:?}"), format!("{second:?}"));
    }

    #[test]
    fn both_ranks_cover_every_tensor_exactly_once() {
        let table = valid_table();
        let schedules = RankSchedule::for_world(&table).unwrap();
        assert_eq!(schedules[0].rank, 0);
        assert_eq!(schedules[1].rank, 1);
        assert_eq!(view_names(&schedules[0]), vec!["w0"]);
        assert_eq!(view_names(&schedules[1]), vec!["w1"]);

        let mut seen: BTreeMap<&str, usize> = BTreeMap::new();
        for schedule in &schedules {
            for name in view_names(schedule) {
                *seen.entry(name).or_default() += 1;
            }
        }
        let expected: BTreeSet<&str> = table
            .sections
            .iter()
            .flat_map(|section| section.tensors.iter().map(|tensor| tensor.name.as_str()))
            .collect();
        assert_eq!(seen.len(), expected.len());
        assert!(seen
            .iter()
            .all(|(name, count)| expected.contains(name) && *count == 1));
    }

    #[test]
    fn reservations_and_allocations_precede_every_dependent_view() {
        let schedules = RankSchedule::for_world(&valid_table()).unwrap();
        for schedule in &schedules {
            let mut phase = 0;
            let mut allocated: BTreeSet<&str> = BTreeSet::new();
            for step in &schedule.steps {
                match step {
                    ScheduleStep::Reserve { .. } => assert_eq!(phase, 0),
                    ScheduleStep::Allocate { allocation }
                    | ScheduleStep::MapPeer { allocation } => {
                        assert!(phase <= 1);
                        phase = 1;
                        allocated.insert(allocation.name.as_str());
                    }
                    ScheduleStep::View { tensor } => {
                        assert!(phase <= 1);
                        assert!(allocated.contains(tensor.allocation.as_str()));
                        phase = 2;
                    }
                    ScheduleStep::ViewPayload { tensor } => {
                        assert!(phase <= 1);
                        assert!(!tensor.name.is_empty());
                        phase = 2;
                    }
                }
            }
        }
    }

    #[test]
    fn peer_allocations_are_mapped_not_allocated_and_may_overlap_the_owner() {
        let schedules = RankSchedule::for_world(&peer_table()).unwrap();
        assert_eq!(
            schedules[1].steps[1],
            ScheduleStep::MapPeer {
                allocation: allocation("peer-dev0", 0x1000, 0x100, 2)
            }
        );
        assert!(!schedules[1]
            .steps
            .iter()
            .any(|step| matches!(step, ScheduleStep::Allocate { .. })));
        assert_eq!(view_names(&schedules[1]), vec!["w1"]);
    }

    #[test]
    fn an_unsupported_declared_world_is_refused_with_both_counts() {
        let mut table = valid_table();
        table.declared_tp = 4;
        assert_eq!(
            RankSchedule::for_world(&table).unwrap_err(),
            ScheduleError::UnsupportedWorld {
                declared_tp: 4,
                sections: 2
            }
        );

        let mut truncated = valid_table();
        truncated.sections.truncate(1);
        assert_eq!(
            RankSchedule::for_world(&truncated).unwrap_err(),
            ScheduleError::UnsupportedWorld {
                declared_tp: 2,
                sections: 1
            }
        );
    }

    #[test]
    fn rank_sections_must_be_exactly_zero_and_one() {
        let mut duplicate = valid_table();
        duplicate.sections[1].rank = 0;
        assert_eq!(
            RankSchedule::for_world(&duplicate).unwrap_err(),
            ScheduleError::InvalidRanks { ranks: vec![0, 0] }
        );

        let mut out_of_range = valid_table();
        out_of_range.sections[1].rank = 2;
        assert_eq!(
            RankSchedule::for_world(&out_of_range).unwrap_err(),
            ScheduleError::InvalidRanks { ranks: vec![0, 2] }
        );
    }

    #[test]
    fn schedules_are_ordered_by_the_rank_field_not_section_position() {
        let mut table = valid_table();
        table.sections.swap(0, 1);
        let schedules = RankSchedule::for_world(&table).unwrap();
        assert_eq!(schedules[0].rank, 0);
        assert_eq!(schedules[1].rank, 1);
        assert_eq!(view_names(&schedules[0]), vec!["w0"]);
        assert_eq!(view_names(&schedules[1]), vec!["w1"]);
        assert_eq!(
            schedules[0].steps[0],
            ScheduleStep::Reserve {
                range: VaRange::new(0x1_0000, 0x1000)
            }
        );
    }

    #[test]
    fn a_rank_without_tensors_is_refused() {
        let mut table = valid_table();
        table.sections[1].tensors.clear();
        assert_eq!(
            RankSchedule::for_world(&table).unwrap_err(),
            ScheduleError::EmptyTensorSection { rank: 1 }
        );
    }

    #[test]
    fn a_tensor_listed_twice_in_one_rank_is_refused() {
        let mut table = valid_table();
        let duplicate = table.sections[0].tensors[0].clone();
        table.sections[0].tensors.push(duplicate);
        assert_eq!(
            RankSchedule::for_world(&table).unwrap_err(),
            ScheduleError::DuplicateTensor {
                rank: 0,
                name: "w0".into()
            }
        );
    }

    #[test]
    fn a_tensor_owned_by_two_ranks_is_refused_with_both_ranks() {
        let mut table = valid_table();
        table.sections[1].tensors[0].name = "w0".into();
        assert_eq!(
            RankSchedule::for_world(&table).unwrap_err(),
            ScheduleError::DuplicateTensorOwnership {
                tensor: "w0".into(),
                first_rank: 0,
                second_rank: 1
            }
        );
    }

    #[test]
    fn an_empty_tensor_name_is_refused() {
        let mut table = valid_table();
        table.sections[0].tensors[0].name = String::new();
        assert_eq!(
            RankSchedule::for_world(&table).unwrap_err(),
            ScheduleError::EmptyTensorName { rank: 0 }
        );
    }

    #[test]
    fn an_empty_allocation_name_is_refused() {
        let mut table = valid_table();
        table.sections[0].devices[0].name = String::new();
        assert_eq!(
            RankSchedule::for_world(&table).unwrap_err(),
            ScheduleError::EmptyAllocationName { rank: 0 }
        );
    }

    #[test]
    fn a_duplicate_allocation_name_in_one_rank_is_refused() {
        let mut table = valid_table();
        let duplicate = table.sections[0].devices[0].clone();
        table.sections[0].devices.push(duplicate);
        assert_eq!(
            RankSchedule::for_world(&table).unwrap_err(),
            ScheduleError::DuplicateAllocation {
                rank: 0,
                name: "dev0".into()
            }
        );
    }

    #[test]
    fn allocation_names_are_rank_scoped_and_may_repeat_across_ranks() {
        let mut table = valid_table();
        table.sections[1].devices[0].name = "dev0".into();
        table.sections[1].tensors[0].allocation = "dev0".into();
        let schedules = RankSchedule::for_world(&table).unwrap();
        assert_eq!(
            schedules[0].steps[1],
            ScheduleStep::Allocate {
                allocation: allocation("dev0", 0x1000, 0x100, 0)
            }
        );
        assert_eq!(
            schedules[1].steps[1],
            ScheduleStep::Allocate {
                allocation: allocation("dev0", 0x2000, 0x100, 0)
            }
        );
    }

    #[test]
    fn an_unknown_allocation_is_refused_by_name() {
        let mut table = valid_table();
        table.sections[0].tensors[0].allocation = "missing".into();
        assert_eq!(
            RankSchedule::for_world(&table).unwrap_err(),
            ScheduleError::UnknownAllocation {
                rank: 0,
                tensor: "w0".into(),
                allocation: "missing".into()
            }
        );
    }

    #[test]
    fn a_tensor_cannot_borrow_the_other_ranks_allocation_name() {
        let mut table = valid_table();
        table.sections[0].tensors[0].allocation = "dev1".into();
        assert_eq!(
            RankSchedule::for_world(&table).unwrap_err(),
            ScheduleError::UnknownAllocation {
                rank: 0,
                tensor: "w0".into(),
                allocation: "dev1".into()
            }
        );
    }

    #[test]
    fn a_tensor_offset_that_overflows_is_refused() {
        let mut table = valid_table();
        table.sections[0].tensors[0].offset = u64::MAX;
        assert_eq!(
            RankSchedule::for_world(&table).unwrap_err(),
            ScheduleError::TensorOffsetOverflow {
                rank: 0,
                tensor: "w0".into(),
                offset: u64::MAX,
                bytes: 8
            }
        );
    }

    #[test]
    fn an_allocation_address_that_overflows_is_refused() {
        let mut table = valid_table();
        table.sections[0].devices[0].va = u64::MAX;
        table.sections[0].devices[0].bytes = 2;
        assert_eq!(
            RankSchedule::for_world(&table).unwrap_err(),
            ScheduleError::AllocationOverflow {
                rank: 0,
                allocation: "dev0".into(),
                va: u64::MAX,
                bytes: 2
            }
        );
    }

    #[test]
    fn a_reservation_address_that_overflows_is_refused() {
        let mut table = valid_table();
        table.sections[0].va_ranges[0] = VaRange::new(u64::MAX, 4);
        assert_eq!(
            RankSchedule::for_world(&table).unwrap_err(),
            ScheduleError::ReservationOverflow {
                rank: 0,
                base: u64::MAX,
                bytes: 4
            }
        );
    }

    #[test]
    fn a_tensor_va_range_that_overflows_is_refused() {
        let mut table = valid_table();
        table.sections[0].tensors[0].va = Some(VaRange::new(u64::MAX, 2));
        assert_eq!(
            RankSchedule::for_world(&table).unwrap_err(),
            ScheduleError::TensorVaOverflow {
                rank: 0,
                tensor: "w0".into(),
                base: u64::MAX,
                bytes: 2
            }
        );
    }

    #[test]
    fn a_tensor_va_that_disagrees_with_the_allocation_is_refused() {
        let mut table = valid_table();
        table.sections[0].tensors[0].offset = 2;
        table.sections[0].tensors[0].va = Some(VaRange::new(0x1000, 8));
        assert_eq!(
            RankSchedule::for_world(&table).unwrap_err(),
            ScheduleError::TensorVaMismatch {
                rank: 0,
                tensor: "w0".into(),
                allocation: "dev0".into(),
                expected: Some(VaRange::new(0x1002, 8)),
                actual: Some(VaRange::new(0x1000, 8))
            }
        );
    }

    #[test]
    fn a_view_outside_its_allocation_is_refused() {
        let mut table = valid_table();
        table.sections[0].devices[0].va = 0;
        table.sections[0].devices[0].bytes = 16;
        table.sections[0].tensors[0].offset = 12;
        table.sections[0].tensors[0].va = None;
        assert_eq!(
            RankSchedule::for_world(&table).unwrap_err(),
            ScheduleError::ViewOutOfRange {
                rank: 0,
                tensor: "w0".into(),
                allocation: "dev0".into(),
                offset: 12,
                extent: 8,
                allocation_extent: 16
            }
        );
    }

    #[test]
    fn a_zero_extent_allocation_cannot_contain_a_nonzero_view() {
        let mut table = valid_table();
        table.sections[0].devices[0].va = 0;
        table.sections[0].devices[0].bytes = 0;
        table.sections[0].tensors[0].va = None;
        assert_eq!(
            RankSchedule::for_world(&table).unwrap_err(),
            ScheduleError::ViewOutOfRange {
                rank: 0,
                tensor: "w0".into(),
                allocation: "dev0".into(),
                offset: 0,
                extent: 8,
                allocation_extent: 0
            }
        );
    }

    #[test]
    fn an_empty_view_at_the_allocation_end_is_allowed() {
        let mut table = valid_table();
        table.sections[0].devices[0].bytes = 0x100;
        table.sections[0].tensors[0].offset = 0x100;
        table.sections[0].tensors[0].bytes = 0;
        table.sections[0].tensors[0].va = Some(VaRange::new(0x1100, 0));
        let schedules = RankSchedule::for_world(&table).unwrap();
        let ScheduleStep::View { tensor } = &schedules[0].steps[2] else {
            panic!("rank 0 step 2 is the tensor view");
        };
        assert_eq!(tensor.offset, 0x100);
        assert_eq!(tensor.bytes, 0);
        assert_eq!(tensor.va, Some(VaRange::new(0x1100, 0)));
    }

    #[test]
    fn an_addressable_allocation_requires_a_tensor_va() {
        let mut table = valid_table();
        table.sections[0].tensors[0].va = None;
        assert_eq!(
            RankSchedule::for_world(&table).unwrap_err(),
            ScheduleError::TensorVaMismatch {
                rank: 0,
                tensor: "w0".into(),
                allocation: "dev0".into(),
                expected: Some(VaRange::new(0x1000, 8)),
                actual: None
            }
        );
    }

    #[test]
    fn an_addressless_allocation_refuses_a_recorded_tensor_va() {
        let mut table = valid_table();
        table.sections[0].devices[0].va = 0;
        table.sections[0].tensors[0].va = Some(VaRange::new(0x1000, 8));
        assert_eq!(
            RankSchedule::for_world(&table).unwrap_err(),
            ScheduleError::TensorVaMismatch {
                rank: 0,
                tensor: "w0".into(),
                allocation: "dev0".into(),
                expected: None,
                actual: Some(VaRange::new(0x1000, 8))
            }
        );
    }

    #[test]
    fn overlapping_reservations_across_ranks_are_refused() {
        let mut table = valid_table();
        table.sections[0].va_ranges = vec![VaRange::new(0x1000, 0x1000)];
        table.sections[1].va_ranges = vec![VaRange::new(0x1000, 0x1000)];
        assert_eq!(
            RankSchedule::for_world(&table).unwrap_err(),
            ScheduleError::ReservationOverlap {
                first_rank: 0,
                first_base: 0x1000,
                first_bytes: 0x1000,
                second_rank: 1,
                second_base: 0x1000,
                second_bytes: 0x1000
            }
        );
    }

    #[test]
    fn adjacent_reservations_are_not_an_overlap() {
        let mut table = valid_table();
        table.sections[0].va_ranges = vec![VaRange::new(0x1000, 0x1000)];
        table.sections[1].va_ranges = vec![VaRange::new(0x2000, 0x1000)];
        assert!(RankSchedule::for_world(&table).is_ok());
    }

    #[test]
    fn overlapping_owned_allocations_across_ranks_are_refused() {
        let mut table = valid_table();
        table.sections[1].devices[0].va = 0x1000;
        table.sections[1].tensors[0].offset = 8;
        table.sections[1].tensors[0].va = Some(VaRange::new(0x1008, 8));
        assert_eq!(
            RankSchedule::for_world(&table).unwrap_err(),
            ScheduleError::AllocationOverlap {
                first_rank: 0,
                first_name: "dev0".into(),
                first_base: 0x1000,
                first_bytes: 0x100,
                second_rank: 1,
                second_name: "dev1".into(),
                second_base: 0x1000,
                second_bytes: 0x100
            }
        );
    }

    #[test]
    fn mapped_host_allocations_are_owned_and_still_overlap_checked() {
        let mut table = valid_table();
        table.sections[0].devices[0].memory = 1;
        let schedules = RankSchedule::for_world(&table).unwrap();
        assert_eq!(
            schedules[0].steps[1],
            ScheduleStep::Allocate {
                allocation: allocation("dev0", 0x1000, 0x100, 1)
            }
        );

        table.sections[1].devices[0].va = 0x1000;
        table.sections[1].tensors[0].offset = 8;
        table.sections[1].tensors[0].va = Some(VaRange::new(0x1008, 8));
        assert_eq!(
            RankSchedule::for_world(&table).unwrap_err(),
            ScheduleError::AllocationOverlap {
                first_rank: 0,
                first_name: "dev0".into(),
                first_base: 0x1000,
                first_bytes: 0x100,
                second_rank: 1,
                second_name: "dev1".into(),
                second_base: 0x1000,
                second_bytes: 0x100
            }
        );
    }

    #[test]
    fn an_unknown_memory_kind_is_refused_and_never_treated_as_owned() {
        let mut table = valid_table();
        table.sections[0].devices[0].memory = 7;
        assert_eq!(
            RankSchedule::for_world(&table).unwrap_err(),
            ScheduleError::UnknownMemoryKind {
                rank: 0,
                allocation: "dev0".into(),
                memory: 7
            }
        );
    }

    #[test]
    fn the_step_validator_refuses_a_view_before_its_allocation() {
        let steps = vec![
            ScheduleStep::View {
                tensor: view("w0", "dev0", 0, 8, None),
            },
            ScheduleStep::Allocate {
                allocation: allocation("dev0", 0x1000, 0x100, 0),
            },
        ];
        assert_eq!(
            validate_steps(0, &steps).unwrap_err(),
            ScheduleError::ViewBeforeAllocation {
                rank: 0,
                tensor: "w0".into(),
                allocation: "dev0".into()
            }
        );
    }

    #[test]
    fn the_step_validator_refuses_a_reservation_after_an_allocation() {
        let steps = vec![
            ScheduleStep::Allocate {
                allocation: allocation("dev0", 0x1000, 0x100, 0),
            },
            ScheduleStep::Reserve {
                range: VaRange::new(0x1_0000, 0x1000),
            },
        ];
        assert!(matches!(
            validate_steps(0, &steps),
            Err(ScheduleError::StepOutOfOrder {
                rank: 0,
                step: 1,
                ..
            })
        ));
    }

    #[test]
    fn four_rank_world_yields_every_rank_and_tensor_exactly_once() {
        let table = four_rank_table();
        let schedules = RankSchedule::for_world_n(&table).unwrap();
        assert_eq!(schedules.len(), 4);

        for (rank, schedule) in schedules.iter().enumerate() {
            assert_eq!(schedule.rank, rank as RankId);
            let expected = format!("w{rank}");
            assert_eq!(view_names(schedule), vec![expected.as_str()]);
            let step = rank as u64 + 1;
            assert_eq!(
                schedule.steps[0],
                ScheduleStep::Reserve {
                    range: VaRange::new(0x1_0000 * step, 0x1000)
                }
            );
            assert_eq!(
                schedule.steps[1],
                ScheduleStep::Allocate {
                    allocation: allocation(&format!("dev{rank}"), 0x1000 * step, 0x100, 0)
                }
            );
            assert_eq!(
                schedule.steps[2],
                ScheduleStep::View {
                    tensor: view(
                        &expected,
                        &format!("dev{rank}"),
                        0,
                        8,
                        Some(VaRange::new(0x1000 * step, 8))
                    )
                }
            );
        }

        let mut seen: BTreeMap<&str, usize> = BTreeMap::new();
        for schedule in &schedules {
            for name in view_names(schedule) {
                *seen.entry(name).or_default() += 1;
            }
        }
        let expected: BTreeSet<&str> = table
            .sections
            .iter()
            .flat_map(|section| section.tensors.iter().map(|tensor| tensor.name.as_str()))
            .collect();
        assert_eq!(seen.len(), expected.len());
        assert!(seen
            .iter()
            .all(|(name, count)| expected.contains(name) && *count == 1));
    }

    #[test]
    fn four_rank_reservations_and_allocations_are_pairwise_disjoint() {
        let schedules = RankSchedule::for_world_n(&four_rank_table()).unwrap();
        let mut reservations = Vec::new();
        let mut allocations = Vec::new();
        for schedule in &schedules {
            for step in &schedule.steps {
                match step {
                    ScheduleStep::Reserve { range } => reservations.push(*range),
                    ScheduleStep::Allocate { allocation } => {
                        allocations.push(VaRange::new(allocation.va, allocation.bytes))
                    }
                    _ => {}
                }
            }
        }
        assert_eq!(reservations.len(), 4);
        assert_eq!(allocations.len(), 4);
        for (index, first) in reservations.iter().enumerate() {
            for second in &reservations[index + 1..] {
                assert!(!first.overlaps(second));
            }
        }
        for (index, first) in allocations.iter().enumerate() {
            for second in &allocations[index + 1..] {
                assert!(!first.overlaps(second));
            }
        }
    }

    #[test]
    fn four_rank_schedules_follow_the_signed_rank_after_shuffling_sections() {
        let mut table = four_rank_table();
        table.sections.reverse();
        let schedules = RankSchedule::for_world_n(&table).unwrap();
        let ranks: Vec<RankId> = schedules.iter().map(|schedule| schedule.rank).collect();
        assert_eq!(ranks, vec![0, 1, 2, 3]);
        let names: Vec<Vec<&str>> = schedules.iter().map(view_names).collect();
        assert_eq!(names, vec![vec!["w0"], vec!["w1"], vec!["w2"], vec!["w3"]]);
        assert_eq!(
            schedules[0].steps[0],
            ScheduleStep::Reserve {
                range: VaRange::new(0x1_0000, 0x1000)
            }
        );
        assert_eq!(
            schedules[3].steps[0],
            ScheduleStep::Reserve {
                range: VaRange::new(0x4_0000, 0x1000)
            }
        );
    }

    #[test]
    fn four_rank_duplicate_tensor_ownership_is_refused() {
        let mut table = four_rank_table();
        table.sections[3].tensors[0].name = "w0".into();
        assert_eq!(
            RankSchedule::for_world_n(&table).unwrap_err(),
            ScheduleError::DuplicateTensorOwnership {
                tensor: "w0".into(),
                first_rank: 0,
                second_rank: 3
            }
        );
    }

    #[test]
    fn four_rank_overlapping_reservations_are_refused() {
        let mut table = four_rank_table();
        table.sections[2].va_ranges = vec![VaRange::new(0x1_0000, 0x1000)];
        assert_eq!(
            RankSchedule::for_world_n(&table).unwrap_err(),
            ScheduleError::ReservationOverlap {
                first_rank: 0,
                first_base: 0x1_0000,
                first_bytes: 0x1000,
                second_rank: 2,
                second_base: 0x1_0000,
                second_bytes: 0x1000
            }
        );
    }

    #[test]
    fn four_rank_overlapping_allocations_are_refused() {
        let mut table = four_rank_table();
        table.sections[3].devices[0].va = 0x1000;
        table.sections[3].tensors[0].va = Some(VaRange::new(0x1000, 8));
        assert_eq!(
            RankSchedule::for_world_n(&table).unwrap_err(),
            ScheduleError::AllocationOverlap {
                first_rank: 0,
                first_name: "dev0".into(),
                first_base: 0x1000,
                first_bytes: 0x100,
                second_rank: 3,
                second_name: "dev3".into(),
                second_base: 0x1000,
                second_bytes: 0x100
            }
        );
    }

    #[test]
    fn four_rank_missing_or_duplicate_rank_is_refused() {
        let mut missing = four_rank_table();
        missing.sections.remove(2);
        missing.declared_tp = 3;
        assert_eq!(
            RankSchedule::for_world_n(&missing).unwrap_err(),
            ScheduleError::InvalidRanks {
                ranks: vec![0, 1, 3]
            }
        );

        let mut duplicate = four_rank_table();
        duplicate.sections[3].rank = 1;
        assert_eq!(
            RankSchedule::for_world_n(&duplicate).unwrap_err(),
            ScheduleError::InvalidRanks {
                ranks: vec![0, 1, 2, 1]
            }
        );
    }

    #[test]
    fn two_rank_api_refuses_a_coherent_world_of_another_degree() {
        assert_eq!(
            RankSchedule::for_world(&four_rank_table()).unwrap_err(),
            ScheduleError::TwoRankOnly { degree: 4 }
        );

        let mut single = four_rank_table();
        single.declared_tp = 1;
        single.sections.truncate(1);
        assert_eq!(
            RankSchedule::for_world(&single).unwrap_err(),
            ScheduleError::TwoRankOnly { degree: 1 }
        );
    }

    #[test]
    fn an_empty_or_incoherent_world_is_unsupported() {
        let empty = RankTable {
            declared_tp: 0,
            sections: Vec::new(),
        };
        assert_eq!(
            RankSchedule::for_world_n(&empty).unwrap_err(),
            ScheduleError::UnsupportedWorld {
                declared_tp: 0,
                sections: 0
            }
        );

        let incoherent = RankTable {
            declared_tp: 2,
            sections: Vec::new(),
        };
        assert_eq!(
            RankSchedule::for_world_n(&incoherent).unwrap_err(),
            ScheduleError::UnsupportedWorld {
                declared_tp: 2,
                sections: 0
            }
        );
    }

    #[test]
    fn a_parsed_wire_fixture_yields_the_two_rank_schedule() {
        // Hand-encoded two-rank v6 envelope: reservations 0x1000/0x2000,
        // allocations at the same addresses, one 8-byte view per rank.
        let bytes = hex::decode(concat!(
            "080612201111111111111111111111111111111111111111111111111111111111111111",
            "1a2022222222222222222222222222222222222222222222222222222222222222222206",
            "0801120230022204080212002204080312002a4e0804124a12480a020c0012120a0a64",
            "65766963652d30303010802038802032060880201080206226080112220a02773012",
            "046266313618022201042a01013a0e0a0a6465766963652d30303010002a50080412",
            "4c080112480a020c0012120a0a6465766963652d3030301080203880403206088040",
            "1080206226080112220a02773112046266313618022201042a01013a0e0a0a646576",
            "6963652d3030301000"
        ))
        .unwrap();
        let table = RankTable::parse(&bytes).unwrap();
        let schedules = RankSchedule::for_world(&table).unwrap();

        assert_eq!(schedules[0].rank, 0);
        assert_eq!(schedules[1].rank, 1);
        assert_eq!(view_names(&schedules[0]), vec!["w0"]);
        assert_eq!(view_names(&schedules[1]), vec!["w1"]);

        assert_eq!(
            schedules[0].steps[0],
            ScheduleStep::Reserve {
                range: VaRange::new(0x1000, 0x1000)
            }
        );
        assert_eq!(
            schedules[1].steps[0],
            ScheduleStep::Reserve {
                range: VaRange::new(0x2000, 0x1000)
            }
        );

        for schedule in &schedules {
            for step in &schedule.steps {
                if let ScheduleStep::View { tensor } = step {
                    assert_eq!(tensor.bytes, 8);
                    assert_eq!(tensor.dtype, "bf16");
                    assert_eq!(tensor.allocation, "device-000");
                }
            }
        }
    }
}
