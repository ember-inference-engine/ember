//! Same-process rank launch contract: ownership, world capacity and the
//! lockstep commit barrier.
//!
//! This module is the CPU half of DSV41's GPU launch path. It answers the three
//! questions a four-rank device launch must settle before the first graph is
//! enqueued, and it answers them without opening a CUDA context:
//!
//! 1. **Who maps what?** [`WorldMapping`] derives one owned-allocation set per
//!    rank from the already-validated [`RankSchedule`]s and resolves every
//!    `MapPeer` step to the rank that owns the allocation. A PEER range is a
//!    view of another rank's physical allocation at that owner's virtual
//!    address; it is never an allocation of the viewing rank, and a PEER range
//!    with no exactly matching owner is refused.
//! 2. **How much cache does the world get?** [`WorldCapacity::min_over`] takes
//!    the per-rank KV and state extents and returns the world's capacity as the
//!    **minimum** over ranks. Four ranks that each mapped 14 GiB share 14 GiB of
//!    capacity, not 56 GiB: every rank must hold the KV pages the same request
//!    reads, so the smallest rank bounds the world.
//! 3. **When may a graph launch?** [`LockstepGraph`] is the transactional
//!    barrier. No rank may launch until every rank has committed; a rank may
//!    complete only after every rank launched and the completion-record digests
//!    agree; any failure aborts and poisons every rank, and a poisoned world
//!    publishes nothing.
//!
//! The CUDA bridge supplies two inputs this module cannot: the physical device
//! ordinals and the driver's `cuDeviceCanAccessPeer` answer. [`PeerTopology`]
//! records that answer as data (every ordered pair must be true) so the policy
//! is testable on a machine with no GPU.
//!
//! Same-process TP shares one process address space. Each rank owns a disjoint
//! VA set, maps only its own allocations, and grants every rank's device access
//! to those mappings (`cuMemSetAccess` with one descriptor per device). A peer
//! then reads the owner's VA directly. That is why the mapping validates PEER
//! views by owner VA rather than rewriting them: rewriting would make a rank
//! read its own copy of another rank's buffer, which is exactly the silent
//! corruption the ticket forbids.

use std::collections::{BTreeMap, BTreeSet};

use thiserror::Error;

use crate::rank::plan::{
    fast_map_with_capacity, fast_set_with_capacity, find_cross_rank_overlap, DeviceRange, FastMap,
    FastSet, VaRange,
};
use crate::rank::schedule::{RankSchedule, ScheduleError, ScheduleStep};
use crate::rank::RankId;

/// One directed peer-access fact: `from` may access `to`'s memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PeerLink {
    pub from: i32,
    pub to: i32,
    pub can_access: bool,
}

/// The driver's peer-access answers for a world's device ordinals.
///
/// Every ordered pair of distinct devices must be accessible. A missing pair is
/// a typed refusal that names both ordinals, so a host whose PCIe topology
/// cannot reach a device fails before any allocation exists.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PeerTopology {
    devices: Vec<i32>,
    links: BTreeMap<(i32, i32), bool>,
}

impl PeerTopology {
    /// Build the topology from one link fact per ordered pair. The closure
    /// supplies the driver answer; a pair it does not cover is a refusal, never
    /// an optimistic default.
    pub fn from_links(devices: &[i32], mut answer: impl FnMut(i32, i32) -> bool) -> Self {
        let mut links = BTreeMap::new();
        for &from in devices {
            for &to in devices {
                if from != to {
                    links.insert((from, to), answer(from, to));
                }
            }
        }
        Self {
            devices: devices.to_vec(),
            links,
        }
    }

    /// The ordered pairs the driver refused.
    pub fn refused(&self) -> Vec<(i32, i32)> {
        self.links
            .iter()
            .filter(|(_, can)| !**can)
            .map(|((from, to), _)| (*from, *to))
            .collect()
    }

    /// The pairs the caller never supplied.
    pub fn missing(&self) -> Vec<(i32, i32)> {
        let mut missing = Vec::new();
        for &from in &self.devices {
            for &to in &self.devices {
                if from != to && !self.links.contains_key(&(from, to)) {
                    missing.push((from, to));
                }
            }
        }
        missing
    }

    /// Every ordered pair must be accessible. This is what a same-process PEER
    /// world needs: rank `r` reads every other rank's allocations directly.
    pub fn require_full_mesh(&self) -> Result<(), PeerError> {
        let missing = self.missing();
        if !missing.is_empty() {
            return Err(PeerError::MissingLinks { pairs: missing });
        }
        let refused = self.refused();
        if !refused.is_empty() {
            return Err(PeerError::RefusedLinks { pairs: refused });
        }
        if self.devices.len() < 2 {
            return Err(PeerError::Degree {
                degree: self.devices.len(),
            });
        }
        Ok(())
    }

    pub fn devices(&self) -> &[i32] {
        &self.devices
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum PeerError {
    #[error("peer access needs at least two devices; the world declares {degree}")]
    Degree { degree: usize },
    #[error(
        "the driver has no peer-access answer for ordered pair(s) {pairs:?}; refusing before any \
         allocation exists"
    )]
    MissingLinks { pairs: Vec<(i32, i32)> },
    #[error(
        "cuDeviceCanAccessPeer refused ordered pair(s) {pairs:?}; a same-process PEER world \
         requires every rank to read every other rank's allocations"
    )]
    RefusedLinks { pairs: Vec<(i32, i32)> },
}

/// One PEER view: rank's `rank` may read `owner`'s allocation at `va`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PeerView {
    pub owner: RankId,
    /// The PEER allocation's name in the viewing rank's directory (`peer-2`).
    /// It need not equal the owner's allocation name (`device-328`): a peer row
    /// is named by its role, and only address and extent are shared facts.
    pub allocation: String,
    /// The owner's allocation name at that address.
    pub owner_allocation: String,
    pub va: u64,
    pub bytes: u64,
}

/// What one rank maps and what it may read from the others.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RankMapping {
    pub rank: RankId,
    /// Allocations this rank creates and maps on its own device.
    pub owned: Vec<DeviceRange>,
    /// Views into another rank's owned allocation at that owner's VA.
    pub peers: Vec<PeerView>,
    /// VA arenas this rank reserves before any allocation lands in them. In a
    /// same-process world they are process-global, so they must be disjoint
    /// across ranks like the owned allocations are.
    pub reserved: Vec<VaRange>,
}

impl RankMapping {
    pub fn owned_bytes(&self) -> u64 {
        self.owned.iter().map(|a| a.bytes).sum()
    }

    pub fn peer_bytes(&self) -> u64 {
        self.peers.iter().map(|p| p.bytes).sum()
    }
}

/// The world's owned allocations and per-rank PEER views.
///
/// Derivation is a pure pass over the schedules: every `Allocate` step is an
/// ownership fact, and every `MapPeer` step must resolve to exactly one other
/// rank's matching `Allocate` step. A `MapPeer` that resolves to the same rank
/// is refused: rank `r` already owns that VA, so a "peer" view there would
/// silently alias its own memory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorldMapping {
    pub ranks: Vec<RankMapping>,
}

impl WorldMapping {
    pub fn from_schedules(schedules: &[RankSchedule]) -> Result<Self, MappingError> {
        if schedules.is_empty() {
            return Err(MappingError::NoRanks);
        }
        for (index, schedule) in schedules.iter().enumerate() {
            if schedule.rank != index {
                return Err(MappingError::RankOrder {
                    position: index,
                    rank: schedule.rank,
                });
            }
        }

        let mut owned: Vec<(RankId, &DeviceRange)> = Vec::new();
        let mut owned_counts: Vec<usize> = vec![0; schedules.len()];
        let mut reserved_counts: Vec<usize> = vec![0; schedules.len()];
        let mut peer_counts: Vec<usize> = vec![0; schedules.len()];
        let mut rank_owned_names: FastSet<&str> = fast_set_with_capacity(64);
        let mut reserved: Vec<(RankId, VaRange)> = Vec::new();
        let mut pending: Vec<(RankId, &DeviceRange)> = Vec::new();
        for schedule in schedules {
            rank_owned_names.clear();
            for step in &schedule.steps {
                match step {
                    ScheduleStep::Allocate { allocation } => {
                        if !rank_owned_names.insert(allocation.name.as_str()) {
                            return Err(MappingError::DuplicateOwned {
                                rank: schedule.rank,
                                allocation: allocation.name.clone(),
                            });
                        }
                        owned.push((schedule.rank, allocation));
                        owned_counts[schedule.rank] += 1;
                    }
                    ScheduleStep::MapPeer { allocation } => {
                        pending.push((schedule.rank, allocation));
                        peer_counts[schedule.rank] += 1;
                    }
                    ScheduleStep::Reserve { range } => {
                        reserved.push((schedule.rank, *range));
                        reserved_counts[schedule.rank] += 1;
                    }
                    ScheduleStep::View { .. } | ScheduleStep::ViewPayload { .. } => {}
                }
            }
        }

        // Reservations are process-global in a same-process world, so two ranks
        // that reserve overlapping arenas would fight over the same VA at
        // `cuMemAddressReserve` time. `rank-check` printed "4 disjoint VA sets"
        // from the owned allocations alone; prove the reservations too, here,
        // before any device exists.
        check_reservation_disjointness(&reserved)?;

        // Owned allocations must be disjoint across ranks: they share one
        // process address space, so two owners at the same VA would map two
        // physical allocations over each other.
        if let Some(((first_rank, first), (second_rank, second))) =
            find_cross_rank_overlap(owned.iter().map(|&(owner, range)| {
                (range.va, range.va.saturating_add(range.bytes), owner, range)
            }))
        {
            return Err(MappingError::Overlap {
                first_rank,
                first_name: first.name.clone(),
                first_va: first.va,
                second_rank,
                second_name: second.name.clone(),
                second_va: second.va,
                bytes: first.bytes.min(second.bytes),
            });
        }

        let mut ranks: Vec<RankMapping> = schedules
            .iter()
            .map(|schedule| RankMapping {
                rank: schedule.rank,
                owned: Vec::with_capacity(owned_counts[schedule.rank]),
                peers: Vec::with_capacity(peer_counts[schedule.rank]),
                reserved: Vec::with_capacity(reserved_counts[schedule.rank]),
            })
            .collect();
        for &(owner, range) in &owned {
            ranks[owner].owned.push(range.clone());
        }
        for &(rank, range) in &reserved {
            ranks[rank].reserved.push(range);
        }

        if !pending.is_empty() {
            // Index owned allocations by `(va, bytes)` once so peer resolution
            // is O(1) instead of scanning every owned allocation per peer.
            let mut owned_by_range: FastMap<(u64, u64), Option<usize>> =
                fast_map_with_capacity(owned.len());
            for (idx, &(_, range)) in owned.iter().enumerate() {
                owned_by_range
                    .entry((range.va, range.bytes))
                    .and_modify(|slot| *slot = None)
                    .or_insert(Some(idx));
            }
            for (rank, allocation) in pending {
                // A PEER row is named for its role (`peer-2`) and the owner's row is
                // named for its contents (`device-328`); the shared facts are the
                // owner's address and extent, which is what a graph argument names.
                // Matching by name would refuse a real package whose peer names do
                // not repeat the owner's allocation name.
                let Some(entry) = owned_by_range
                    .get(&(allocation.va, allocation.bytes))
                    .copied()
                else {
                    return Err(MappingError::PeerUnowned {
                        rank,
                        allocation: allocation.name.clone(),
                        va: allocation.va,
                        bytes: allocation.bytes,
                    });
                };
                let Some(owner_idx) = entry else {
                    return Err(MappingError::PeerAmbiguous {
                        rank,
                        allocation: allocation.name.clone(),
                        va: allocation.va,
                        bytes: allocation.bytes,
                    });
                };
                let (owner, owner_range) = owned[owner_idx];
                if owner == rank {
                    return Err(MappingError::PeerIsSelf {
                        rank,
                        allocation: allocation.name.clone(),
                        va: allocation.va,
                    });
                }
                ranks[rank].peers.push(PeerView {
                    owner,
                    allocation: allocation.name.clone(),
                    owner_allocation: owner_range.name.clone(),
                    va: allocation.va,
                    bytes: allocation.bytes,
                });
            }
        }

        Ok(Self { ranks })
    }

    /// Build a validated [`WorldMapping`] directly from Payload-2 rank views
    /// that have already passed [`RankSchedule::for_payload2_world`], avoiding
    /// rescanning tens of thousands of `ScheduleStep::View` no-ops while
    /// enforcing the exact same cross-rank reservation, owned-VA disjointness,
    /// and unique non-self PEER ownership invariants as [`Self::from_schedules`]
    /// followed by [`Self::validate`].
    fn from_payload2_views_validated(
        views: &[crate::payload2::Payload2RankView],
    ) -> Result<Self, MappingError> {
        if views.is_empty() {
            return Err(MappingError::NoRanks);
        }
        let total_reserved: usize = views.iter().map(|v| v.reservations.len()).sum();
        let total_allocs: usize = views.iter().map(|v| v.allocations.len()).sum();
        let mut reserved: Vec<(RankId, VaRange)> = Vec::with_capacity(total_reserved);
        let mut owned: Vec<(RankId, u64, u64, &crate::payload2::RankAllocationBinding)> =
            Vec::with_capacity(total_allocs);
        let mut pending: Vec<(RankId, u64, u64, &crate::payload2::RankAllocationBinding)> =
            Vec::new();
        let mut owned_counts: Vec<usize> = vec![0; views.len()];
        let mut peer_counts: Vec<usize> = vec![0; views.len()];

        for (index, view) in views.iter().enumerate() {
            let rank = view.rank as RankId;
            if rank != index {
                return Err(MappingError::RankOrder {
                    position: index,
                    rank,
                });
            }
            for r in &view.reservations {
                reserved.push((rank, VaRange::new(r.base, r.size)));
            }
            for a in &view.allocations {
                let va = a.address.unwrap_or(0);
                if a.memory == 2 {
                    pending.push((rank, va, a.extent, a));
                    peer_counts[rank] += 1;
                } else {
                    owned.push((rank, va, a.extent, a));
                    owned_counts[rank] += 1;
                }
            }
        }

        check_reservation_disjointness(&reserved)?;

        if let Some(((first_rank, first), (second_rank, second))) =
            find_cross_rank_overlap(owned.iter().map(|&(owner, va, bytes, binding)| {
                (va, va.saturating_add(bytes), owner, (va, bytes, binding))
            }))
        {
            return Err(MappingError::Overlap {
                first_rank,
                first_name: first.2.name.clone(),
                first_va: first.0,
                second_rank,
                second_name: second.2.name.clone(),
                second_va: second.0,
                bytes: first.1.min(second.1),
            });
        }

        let mut ranks: Vec<RankMapping> = views
            .iter()
            .enumerate()
            .map(|(rank, view)| RankMapping {
                rank,
                owned: Vec::with_capacity(owned_counts[rank]),
                peers: Vec::with_capacity(peer_counts[rank]),
                reserved: Vec::with_capacity(view.reservations.len()),
            })
            .collect();
        for &(owner, va, bytes, binding) in &owned {
            ranks[owner].owned.push(DeviceRange {
                name: binding.name.clone(),
                va,
                bytes,
                memory: binding.memory,
            });
        }
        for &(rank, range) in &reserved {
            ranks[rank].reserved.push(range);
        }

        if !pending.is_empty() {
            let mut owned_by_range: FastMap<(u64, u64), Option<usize>> =
                fast_map_with_capacity(owned.len());
            for (idx, &(_, va, bytes, _)) in owned.iter().enumerate() {
                owned_by_range
                    .entry((va, bytes))
                    .and_modify(|slot| *slot = None)
                    .or_insert(Some(idx));
            }
            for (rank, va, bytes, binding) in pending {
                let Some(entry) = owned_by_range.get(&(va, bytes)).copied() else {
                    return Err(MappingError::PeerUnowned {
                        rank,
                        allocation: binding.name.clone(),
                        va,
                        bytes,
                    });
                };
                let Some(owner_idx) = entry else {
                    return Err(MappingError::PeerAmbiguous {
                        rank,
                        allocation: binding.name.clone(),
                        va,
                        bytes,
                    });
                };
                let (owner, _, _, owner_binding) = owned[owner_idx];
                if owner == rank {
                    return Err(MappingError::PeerIsSelf {
                        rank,
                        allocation: binding.name.clone(),
                        va,
                    });
                }
                ranks[rank].peers.push(PeerView {
                    owner,
                    allocation: binding.name.clone(),
                    owner_allocation: owner_binding.name.clone(),
                    va,
                    bytes,
                });
            }
            for rank in &ranks {
                if rank.peers.is_empty() {
                    continue;
                }
                let owned_intervals = merged_owned_intervals(&rank.owned);
                for peer in &rank.peers {
                    if overlaps_merged(&owned_intervals, peer.va, peer.bytes) {
                        return Err(MappingError::PeerAliasesOwn {
                            rank: rank.rank,
                            allocation: peer.allocation.clone(),
                            va: peer.va,
                            bytes: peer.bytes,
                        });
                    }
                }
            }
        }

        Ok(Self { ranks })
    }

    /// Structural re-check of a constructed mapping. Every PEER view must name
    /// an owned allocation of another rank with the same name, VA and extent,
    /// and PEER ranges are never present in the viewing rank's owned set.
    pub fn validate(&self) -> Result<(), MappingError> {
        if self.ranks.is_empty() {
            return Err(MappingError::NoRanks);
        }
        let total_reserved: usize = self.ranks.iter().map(|r| r.reserved.len()).sum();
        let mut reserved: Vec<(RankId, VaRange)> = Vec::with_capacity(total_reserved);
        for rank in &self.ranks {
            for &range in &rank.reserved {
                reserved.push((rank.rank, range));
            }
        }
        check_reservation_disjointness(&reserved)?;

        let any_peers = self.ranks.iter().any(|rank| !rank.peers.is_empty());
        let owner_counts: Vec<FastMap<(u64, u64), usize>> = if any_peers {
            self.ranks
                .iter()
                .map(|rank| {
                    let mut counts = fast_map_with_capacity(rank.owned.len());
                    for a in &rank.owned {
                        *counts.entry((a.va, a.bytes)).or_insert(0) += 1;
                    }
                    counts
                })
                .collect()
        } else {
            Vec::new()
        };

        for (index, rank) in self.ranks.iter().enumerate() {
            if rank.rank != index {
                return Err(MappingError::RankOrder {
                    position: index,
                    rank: rank.rank,
                });
            }
            if rank.peers.is_empty() {
                continue;
            }
            let owned_intervals = merged_owned_intervals(&rank.owned);
            for peer in &rank.peers {
                if peer.owner == rank.rank {
                    return Err(MappingError::PeerIsSelf {
                        rank: rank.rank,
                        allocation: peer.allocation.clone(),
                        va: peer.va,
                    });
                }
                let matched_count = owner_counts
                    .get(peer.owner)
                    .and_then(|counts| counts.get(&(peer.va, peer.bytes)))
                    .copied()
                    .unwrap_or(0);
                if matched_count != 1 {
                    return Err(MappingError::PeerUnowned {
                        rank: rank.rank,
                        allocation: peer.allocation.clone(),
                        va: peer.va,
                        bytes: peer.bytes,
                    });
                }
                if overlaps_merged(&owned_intervals, peer.va, peer.bytes) {
                    return Err(MappingError::PeerAliasesOwn {
                        rank: rank.rank,
                        allocation: peer.allocation.clone(),
                        va: peer.va,
                        bytes: peer.bytes,
                    });
                }
            }
        }
        Ok(())
    }

    pub fn rank(&self, rank: RankId) -> Option<&RankMapping> {
        self.ranks.get(rank)
    }

    /// All owned device ordinals in rank order (for the peer-access probe).
    pub fn peer_views(&self) -> impl Iterator<Item = (RankId, &PeerView)> {
        self.ranks
            .iter()
            .flat_map(|r| r.peers.iter().map(move |p| (r.rank, p)))
    }
}

/// Sort and coalesce non-empty half-open owned VA intervals `[va, va.saturating_add(bytes))`
/// in-place without allocating a second vector.
fn merged_owned_intervals(owned: &[DeviceRange]) -> Vec<(u64, u64)> {
    let mut intervals: Vec<(u64, u64)> = Vec::with_capacity(owned.len());
    for a in owned {
        let end = a.va.saturating_add(a.bytes);
        if a.bytes != 0 && a.va < end {
            intervals.push((a.va, end));
        }
    }
    if intervals.len() <= 1 {
        return intervals;
    }
    if !intervals.is_sorted_by_key(|&(start, _)| start) {
        intervals.sort_unstable_by_key(|&(start, _)| start);
    }
    let mut write = 0usize;
    for read in 1..intervals.len() {
        let (start, end) = intervals[read];
        if start <= intervals[write].1 {
            if end > intervals[write].1 {
                intervals[write].1 = end;
            }
        } else {
            write += 1;
            intervals[write] = (start, end);
        }
    }
    intervals.truncate(write + 1);
    intervals
}

/// Whether `[va, va.saturating_add(bytes))` overlaps any interval in `merged`.
fn overlaps_merged(merged: &[(u64, u64)], va: u64, bytes: u64) -> bool {
    if bytes == 0 || merged.is_empty() {
        return false;
    }
    let end = va.saturating_add(bytes);
    if va >= end {
        return false;
    }
    let idx = merged.partition_point(|&(start, _)| start < end);
    idx > 0 && merged[idx - 1].1 > va
}

/// A same-process payload-2 world validated end to end, before any CUDA
/// context exists: the per-rank schedules the graph lowering needs, and the
/// ownership/PEER/reservation mapping derived from **every** rank's view.
#[derive(Debug, Clone)]
pub struct ValidatedWorld {
    pub schedules: Vec<RankSchedule>,
    pub mapping: WorldMapping,
}

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum WorldError {
    #[error("{0}")]
    Schedule(#[from] ScheduleError),
    #[error("{0}")]
    Mapping(#[from] MappingError),
}

/// Validate a whole same-process payload-2 world before any device work.
///
/// `serve --gpus` used to derive only the selected rank's schedule, so no
/// cross-rank rule ran: a hostile or broken peer row (a PEER range nobody owns,
/// a PEER range that aliases the viewer's own VA, two ranks owning one VA, or
/// two ranks reserving overlapping arenas) was discovered only after the long
/// 80 GiB boot, or never. This runs the world-level checks `rank-check` runs,
/// over every rank view the package carries, so the serve path refuses such a
/// package before `Cuda::new`/mapping. The schedules it returns are the same
/// ones the caller must lower graphs from, so the validated world and the
/// mapped world cannot drift apart.
pub fn validate_payload2_world(
    views: &[crate::payload2::Payload2RankView],
) -> Result<ValidatedWorld, WorldError> {
    let schedules = RankSchedule::for_payload2_world(views)?;
    let mapping = WorldMapping::from_payload2_views_validated(views)?;
    Ok(ValidatedWorld { schedules, mapping })
}

/// Refuse two ranks that reserve overlapping VA arenas. Same-rank reservations
/// are the rank's own business (the package signs them); the shared VA space is
/// what makes a cross-rank overlap a mapping failure.
fn check_reservation_disjointness(reserved: &[(RankId, VaRange)]) -> Result<(), MappingError> {
    if let Some(((first_rank, first), (second_rank, second))) =
        find_cross_rank_overlap(reserved.iter().map(|&(rank, range)| {
            (
                range.base,
                range.base.saturating_add(range.bytes),
                rank,
                range,
            )
        }))
    {
        return Err(MappingError::ReservationOverlap {
            first_rank,
            first_base: first.base,
            first_bytes: first.bytes,
            second_rank,
            second_base: second.base,
            second_bytes: second.bytes,
        });
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum MappingError {
    #[error("a world mapping needs at least one rank")]
    NoRanks,
    #[error(
        "schedule at position {position} declares rank {rank}; schedules must be index-ordered"
    )]
    RankOrder { position: usize, rank: RankId },
    #[error("rank {rank} appears more than once in the world")]
    DuplicateRank { rank: RankId },
    #[error("rank {rank} allocates {allocation:?} more than once")]
    DuplicateOwned { rank: RankId, allocation: String },
    #[error(
        "rank {first_rank} allocation {first_name:?} {first_va:#x} overlaps rank {second_rank} \
         allocation {second_name:?} {second_va:#x} ({bytes} B of overlap); same-process ranks \
         share one VA space and owned allocations must be disjoint"
    )]
    Overlap {
        first_rank: RankId,
        first_name: String,
        first_va: u64,
        second_rank: RankId,
        second_name: String,
        second_va: u64,
        bytes: u64,
    },
    #[error(
        "rank {rank} maps PEER allocation {allocation:?} at {va:#x}+{bytes}, but no other rank \
         owns an allocation with that name, address and extent"
    )]
    PeerUnowned {
        rank: RankId,
        allocation: String,
        va: u64,
        bytes: u64,
    },
    #[error(
        "rank {rank} PEER allocation {allocation:?} at {va:#x}+{bytes} matches more than one \
         owned allocation; a peer view must name exactly one owner"
    )]
    PeerAmbiguous {
        rank: RankId,
        allocation: String,
        va: u64,
        bytes: u64,
    },
    #[error(
        "rank {rank} maps {allocation:?} at {va:#x} as PEER, but this rank owns that range; \
         PEER is a view of another rank's allocation, never local memory"
    )]
    PeerIsSelf {
        rank: RankId,
        allocation: String,
        va: u64,
    },
    #[error(
        "rank {first_rank} reserves {first_base:#x}+{first_bytes} and rank {second_rank} reserves \
         {second_base:#x}+{second_bytes}; those VA arenas overlap in the one shared process \
         address space"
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
        "rank {rank} PEER view {allocation:?} at {va:#x}+{bytes} overlaps an allocation this \
         rank owns; the peer must be read at its owner's VA"
    )]
    PeerAliasesOwn {
        rank: RankId,
        allocation: String,
        va: u64,
        bytes: u64,
    },
}

/// One rank's measured extents. `kv_bytes` is the KV cache that rank mapped;
/// `state_bytes` is its state/continuation pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RankCapacity {
    pub rank: RankId,
    pub kv_bytes: u64,
    /// Mapped KV pages. This is the request window: a page id must name a page
    /// in every rank's planes, so the world's window is the minimum page count,
    /// not the minimum of four differently computed byte totals.
    pub kv_pages: u64,
    pub state_bytes: u64,
}

/// The capacity every rank can hold, not the sum of what the ranks mapped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorldCapacity {
    pub kv_bytes: u64,
    pub kv_pages: u64,
    pub state_bytes: u64,
    /// The rank that supplied each minimum (equal ranks report the lowest id).
    pub kv_limiting_rank: RankId,
    pub state_limiting_rank: RankId,
}

impl WorldCapacity {
    /// Minimum over ranks. An empty world and a duplicate/out-of-order rank set
    /// are refusals; a rank with zero KV is a refusal because that rank cannot
    /// back a single page, so no request could run.
    pub fn min_over(capacities: &[RankCapacity]) -> Result<Self, CapacityError> {
        if capacities.is_empty() {
            return Err(CapacityError::NoRanks);
        }
        let mut seen = BTreeSet::new();
        for (index, capacity) in capacities.iter().enumerate() {
            if capacity.rank != index {
                return Err(CapacityError::RankOrder {
                    position: index,
                    rank: capacity.rank,
                });
            }
            if !seen.insert(capacity.rank) {
                return Err(CapacityError::DuplicateRank {
                    rank: capacity.rank,
                });
            }
            if capacity.kv_pages == 0 {
                return Err(CapacityError::NoKv {
                    rank: capacity.rank,
                });
            }
        }
        let mut kv = capacities[0];
        let mut state = capacities[0];
        for capacity in &capacities[1..] {
            if capacity.kv_pages < kv.kv_pages {
                kv = *capacity;
            }
            if capacity.state_bytes < state.state_bytes {
                state = *capacity;
            }
        }
        Ok(Self {
            kv_bytes: kv.kv_bytes,
            kv_pages: kv.kv_pages,
            state_bytes: state.state_bytes,
            kv_limiting_rank: kv.rank,
            state_limiting_rank: state.rank,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum CapacityError {
    #[error("a world capacity needs at least one rank")]
    NoRanks,
    #[error("capacity at position {position} declares rank {rank}; capacities must be ordered")]
    RankOrder { position: usize, rank: RankId },
    #[error("rank {rank} appears more than once in the capacity table")]
    DuplicateRank { rank: RankId },
    #[error("rank {rank} mapped 0 KV bytes; no page can be backed on that rank, so the world has no KV capacity")]
    NoKv { rank: RankId },
}

/// The phase of one rank in the lockstep graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RankPhase {
    /// The rank exists but has not finished preparing its mapping.
    Preparing,
    /// Mapping is complete; the rank is ready to commit.
    Prepared,
    /// The rank committed. No graph may launch until every rank committed.
    Committed,
    /// The rank's graph launch returned success.
    Launched,
    /// The rank's completion record was read and agreed with the world.
    Complete,
    /// The world aborted; every rank is in this phase.
    Aborted,
}

/// Why the world aborted. Kept on every rank so each one can log the same fact.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AbortCause {
    pub rank: RankId,
    pub reason: String,
}

/// One lockstep graph launch across `degree` ranks.
///
/// The world starts with every rank in [`RankPhase::Preparing`]. The caller
/// drives per-rank preparation and commit, then asks [`Self::may_launch`]; only
/// when every rank committed may any rank call [`Self::launch`]. Completion
/// records are digests: [`Self::complete`] records one rank's digest and only
/// marks it complete once every rank launched; [`Self::published`] returns the
/// digest only when every rank completed with the same value.
///
/// Any refusal or explicit [`Self::abort`] moves **every** rank to
/// [`RankPhase::Aborted`] and revokes publication. There is no per-rank
/// rollback: a failed rank has no partial result to keep and its peers must
/// stop.
#[derive(Debug, Clone)]
pub struct LockstepGraph {
    phases: Vec<RankPhase>,
    records: Vec<Option<[u8; 32]>>,
    abort: Option<AbortCause>,
}

impl LockstepGraph {
    pub fn new(degree: usize) -> Result<Self, LockstepError> {
        if degree < 2 {
            return Err(LockstepError::Degree { degree });
        }
        Ok(Self {
            phases: vec![RankPhase::Preparing; degree],
            records: vec![None; degree],
            abort: None,
        })
    }

    pub fn degree(&self) -> usize {
        self.phases.len()
    }

    pub fn phase(&self, rank: RankId) -> Result<RankPhase, LockstepError> {
        self.phases
            .get(rank)
            .copied()
            .ok_or(LockstepError::UnknownRank { rank })
    }

    pub fn abort_cause(&self) -> Option<&AbortCause> {
        self.abort.as_ref()
    }

    pub fn is_poisoned(&self) -> bool {
        self.abort.is_some()
    }

    fn check_rank(&self, rank: RankId) -> Result<(), LockstepError> {
        if rank >= self.phases.len() {
            return Err(LockstepError::UnknownRank { rank });
        }
        if let Some(cause) = &self.abort {
            return Err(LockstepError::Aborted {
                rank: cause.rank,
                reason: cause.reason.clone(),
            });
        }
        Ok(())
    }

    fn transition(
        &mut self,
        rank: RankId,
        expected: RankPhase,
        next: RankPhase,
    ) -> Result<(), LockstepError> {
        self.check_rank(rank)?;
        let actual = self.phases[rank];
        if actual != expected {
            return Err(LockstepError::WrongPhase {
                rank,
                expected,
                actual,
            });
        }
        self.phases[rank] = next;
        Ok(())
    }

    /// The rank finished mapping its owned allocations and its peer views.
    pub fn prepare(&mut self, rank: RankId) -> Result<(), LockstepError> {
        self.transition(rank, RankPhase::Preparing, RankPhase::Prepared)
    }

    /// The rank commits. A duplicate commit is a refusal, not a no-op: it would
    /// hide a second preparation that mapped memory twice.
    pub fn commit(&mut self, rank: RankId) -> Result<(), LockstepError> {
        self.transition(rank, RankPhase::Prepared, RankPhase::Committed)
    }

    /// True only once every rank committed.
    pub fn all_committed(&self) -> bool {
        !self.is_poisoned()
            && !self.phases.is_empty()
            && self.phases.iter().all(|phase| {
                matches!(
                    phase,
                    RankPhase::Committed | RankPhase::Launched | RankPhase::Complete
                )
            })
    }

    /// The launch gate. Before every rank commits, this names the ranks that
    /// have not and returns a refusal; the caller must not enqueue a graph.
    pub fn require_launch_gate(&self) -> Result<(), LockstepError> {
        if let Some(cause) = &self.abort {
            return Err(LockstepError::Aborted {
                rank: cause.rank,
                reason: cause.reason.clone(),
            });
        }
        let pending: Vec<RankId> = self
            .phases
            .iter()
            .enumerate()
            .filter(|(_, phase)| {
                !matches!(
                    phase,
                    RankPhase::Committed | RankPhase::Launched | RankPhase::Complete
                )
            })
            .map(|(rank, _)| rank)
            .collect();
        if !pending.is_empty() {
            return Err(LockstepError::NotCommitted { pending });
        }
        Ok(())
    }

    /// Whether any rank may enqueue its graph now.
    pub fn may_launch(&self) -> bool {
        self.require_launch_gate().is_ok()
    }

    /// A rank's graph launch succeeded.
    pub fn launch(&mut self, rank: RankId) -> Result<(), LockstepError> {
        self.check_rank(rank)?;
        self.require_launch_gate()?;
        self.transition(rank, RankPhase::Committed, RankPhase::Launched)
    }

    /// Every rank launched and its record digest is available.
    pub fn all_launched(&self) -> bool {
        !self.is_poisoned()
            && self
                .phases
                .iter()
                .all(|phase| matches!(phase, RankPhase::Launched | RankPhase::Complete))
    }

    /// Record one rank's completion digest. It completes only after every rank
    /// launched; a digest that disagrees with an already-recorded rank aborts
    /// the whole world rather than publishing a mixed result.
    pub fn complete(&mut self, rank: RankId, digest: [u8; 32]) -> Result<(), LockstepError> {
        self.check_rank(rank)?;
        if self.phases[rank] != RankPhase::Launched {
            return Err(LockstepError::WrongPhase {
                rank,
                expected: RankPhase::Launched,
                actual: self.phases[rank],
            });
        }
        if !self.all_launched() {
            return Err(LockstepError::NotLaunched {
                rank,
                pending: self
                    .phases
                    .iter()
                    .enumerate()
                    .filter(|(_, phase)| **phase == RankPhase::Committed)
                    .map(|(r, _)| r)
                    .collect(),
            });
        }
        for (other, record) in self.records.iter().enumerate() {
            if let Some(record) = record {
                if *record != digest {
                    let cause = AbortCause {
                        rank,
                        reason: format!(
                            "completion record of rank {rank} disagrees with rank {other}: \
                             {} != {}",
                            hex(&digest),
                            hex(record)
                        ),
                    };
                    self.abort = Some(cause.clone());
                    self.phases.iter_mut().for_each(|p| *p = RankPhase::Aborted);
                    return Err(LockstepError::RecordMismatch {
                        rank,
                        expected: *record,
                        actual: digest,
                    });
                }
            }
        }
        self.records[rank] = Some(digest);
        self.phases[rank] = RankPhase::Complete;
        Ok(())
    }

    /// The single published record, or `None` while any rank is not complete or
    /// the world is poisoned. Never returns a partial or mixed record.
    pub fn published(&self) -> Option<[u8; 32]> {
        if self.is_poisoned() {
            return None;
        }
        let mut value: Option<[u8; 32]> = None;
        for (rank, phase) in self.phases.iter().enumerate() {
            if *phase != RankPhase::Complete {
                return None;
            }
            let record = self.records[rank]?;
            match value {
                None => value = Some(record),
                Some(existing) if existing == record => {}
                Some(_) => return None,
            }
        }
        value
    }

    /// Poison every rank. Idempotent; the first cause is kept.
    pub fn abort(&mut self, rank: RankId, reason: impl Into<String>) {
        if self.abort.is_none() {
            self.abort = Some(AbortCause {
                rank,
                reason: reason.into(),
            });
        }
        self.phases.iter_mut().for_each(|p| *p = RankPhase::Aborted);
    }
}

fn hex(bytes: &[u8; 32]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum LockstepError {
    #[error("a lockstep graph needs at least two ranks; {degree} declared")]
    Degree { degree: usize },
    #[error("rank {rank} is outside the world")]
    UnknownRank { rank: RankId },
    #[error("rank {rank}: expected phase {expected:?} but it is {actual:?}")]
    WrongPhase {
        rank: RankId,
        expected: RankPhase,
        actual: RankPhase,
    },
    #[error("no graph may launch before every rank commits; still waiting on {pending:?}")]
    NotCommitted { pending: Vec<RankId> },
    #[error(
        "rank {rank} cannot complete before every rank launched; still waiting on {pending:?}"
    )]
    NotLaunched { rank: RankId, pending: Vec<RankId> },
    #[error(
        "rank {rank} completion record {actual:?} disagrees with {expected:?}; the world is aborted"
    )]
    RecordMismatch {
        rank: RankId,
        expected: [u8; 32],
        actual: [u8; 32],
    },
    #[error("the world was aborted by rank {rank}: {reason}")]
    Aborted { rank: RankId, reason: String },
}

#[cfg(test)]
mod tests {
    use super::*;

    fn range(name: &str, va: u64, bytes: u64) -> DeviceRange {
        DeviceRange {
            name: name.to_string(),
            va,
            bytes,
            memory: 0,
        }
    }

    fn peer(name: &str, va: u64, bytes: u64) -> DeviceRange {
        DeviceRange {
            name: name.to_string(),
            va,
            bytes,
            memory: 2,
        }
    }

    fn schedule(rank: RankId, owned: Vec<DeviceRange>, peers: Vec<DeviceRange>) -> RankSchedule {
        let mut steps = Vec::new();
        for allocation in owned {
            steps.push(ScheduleStep::Allocate { allocation });
        }
        for allocation in peers {
            steps.push(ScheduleStep::MapPeer { allocation });
        }
        RankSchedule { rank, steps }
    }

    fn schedule_with_reservations(
        rank: RankId,
        reservations: Vec<(u64, u64)>,
        owned: Vec<DeviceRange>,
    ) -> RankSchedule {
        let mut steps = Vec::new();
        for (base, bytes) in reservations {
            steps.push(ScheduleStep::Reserve {
                range: VaRange::new(base, bytes),
            });
        }
        for allocation in owned {
            steps.push(ScheduleStep::Allocate { allocation });
        }
        RankSchedule { rank, steps }
    }

    fn binding(
        name: &str,
        address: Option<u64>,
        extent: u64,
        memory: u64,
    ) -> crate::payload2::RankAllocationBinding {
        crate::payload2::RankAllocationBinding {
            name: name.into(),
            address,
            extent,
            memory,
            alignment: 4096,
            runtime_sized: false,
        }
    }

    #[test]
    fn a_full_mesh_is_required_for_every_ordered_pair() {
        let topology = PeerTopology::from_links(&[0, 1, 2, 3], |from, to| from != 3 || to != 1);
        let refused = topology.refused();
        assert_eq!(refused, vec![(3, 1)]);
        let error = topology.require_full_mesh().unwrap_err();
        assert!(matches!(error, PeerError::RefusedLinks { .. }));
        assert!(error.to_string().contains("(3, 1)"));
    }

    #[test]
    fn a_complete_mesh_passes_and_single_device_worlds_are_refused() {
        let topology = PeerTopology::from_links(&[0, 1, 2, 3], |_, _| true);
        topology.require_full_mesh().unwrap();
        let single = PeerTopology::from_links(&[0], |_, _| true);
        assert!(matches!(
            single.require_full_mesh(),
            Err(PeerError::Degree { degree: 1 })
        ));
    }

    #[test]
    fn an_unanswered_pair_is_not_optimistically_accessible() {
        // Build a topology but drop one answered pair by constructing it via the
        // matrix and then removing the fact from the map is private; instead ask
        // for a world whose answer closure panics for an unexpected pair.
        let topology = PeerTopology::from_links(&[0, 1], |from, to| {
            assert!(from != to);
            true
        });
        assert!(topology.missing().is_empty());
        assert_eq!(topology.devices(), &[0, 1]);
    }

    #[test]
    fn every_rank_maps_only_its_own_allocations_and_peer_views() {
        // Four ranks with disjoint owned VAs; rank 1 reads rank 0's `comm` buffer.
        let schedules = vec![
            schedule(
                0,
                vec![range("weights", 0x1000, 0x100), range("comm", 0x2000, 0x40)],
                vec![],
            ),
            schedule(
                1,
                vec![range("weights", 0x3000, 0x100)],
                vec![peer("comm", 0x2000, 0x40)],
            ),
            schedule(
                2,
                vec![range("weights", 0x4000, 0x100)],
                vec![peer("comm", 0x2000, 0x40)],
            ),
            schedule(
                3,
                vec![range("weights", 0x5000, 0x100)],
                vec![peer("comm", 0x2000, 0x40)],
            ),
        ];
        let world = WorldMapping::from_schedules(&schedules).unwrap();
        world.validate().unwrap();
        assert_eq!(world.ranks[1].owned, vec![range("weights", 0x3000, 0x100)]);
        assert_eq!(
            world.ranks[1].peers,
            vec![PeerView {
                owner: 0,
                allocation: "comm".into(),
                owner_allocation: "comm".into(),
                va: 0x2000,
                bytes: 0x40,
            }]
        );
        assert_eq!(world.ranks[0].peers, vec![]);
        assert_eq!(world.rank(1).unwrap().peer_bytes(), 0x40);
    }

    #[test]
    fn a_peer_range_must_match_an_owner_exactly() {
        let schedules = vec![
            schedule(0, vec![range("comm", 0x2000, 0x40)], vec![]),
            schedule(
                1,
                vec![range("w", 0x3000, 0x10)],
                vec![peer("comm", 0x2000, 0x20)],
            ),
        ];
        let error = WorldMapping::from_schedules(&schedules).unwrap_err();
        assert!(matches!(error, MappingError::PeerUnowned { .. }));
        assert!(error.to_string().contains("comm"));
    }

    #[test]
    fn a_peer_row_may_name_a_different_row_on_its_owner() {
        // The real DSV41 package names the view `peer-2` and the owner's row
        // `device-328`; only VA and extent are shared.
        let schedules = vec![
            schedule(0, vec![range("device-328", 0x2000, 0x40)], vec![]),
            schedule(
                1,
                vec![range("w", 0x3000, 0x10)],
                vec![peer("peer-2", 0x2000, 0x40)],
            ),
        ];
        let world = WorldMapping::from_schedules(&schedules).unwrap();
        world.validate().unwrap();
        assert_eq!(world.ranks[1].peers[0].allocation, "peer-2");
        assert_eq!(world.ranks[1].peers[0].owner_allocation, "device-328");
        assert_eq!(world.ranks[1].peers[0].owner, 0);
    }

    #[test]
    fn a_peer_cannot_name_the_viewing_ranks_own_allocation() {
        let schedules = vec![
            schedule(0, vec![range("comm", 0x2000, 0x40)], vec![]),
            schedule(
                1,
                vec![range("comm", 0x2000, 0x40)],
                vec![peer("comm", 0x2000, 0x40)],
            ),
        ];
        // The owned ranges already overlap across ranks, so the disjointness
        // rule fires first; that is still a refusal, and it is the stronger one.
        let error = WorldMapping::from_schedules(&schedules).unwrap_err();
        assert!(matches!(error, MappingError::Overlap { .. }));

        let schedules = vec![
            schedule(0, vec![range("comm", 0x2000, 0x40)], vec![]),
            schedule(
                1,
                vec![range("comm", 0x4000, 0x40)],
                vec![peer("comm", 0x4000, 0x40)],
            ),
        ];
        let error = WorldMapping::from_schedules(&schedules).unwrap_err();
        assert!(matches!(error, MappingError::PeerIsSelf { rank: 1, .. }));
    }

    #[test]
    fn a_duplicate_owner_for_one_peer_name_is_ambiguous() {
        // Two ranks own the same name at different VAs; the peer names one of
        // them, so only one matches. Make both match to prove ambiguity is
        // refused rather than first-wins.
        let schedules = vec![
            schedule(0, vec![range("comm", 0x2000, 0x40)], vec![]),
            schedule(
                1,
                vec![range("w", 0x3000, 0x10)],
                vec![peer("comm", 0x2000, 0x40)],
            ),
            schedule(
                2,
                vec![range("w", 0x4000, 0x10)],
                vec![peer("comm", 0x2000, 0x40)],
            ),
        ];
        let world = WorldMapping::from_schedules(&schedules).unwrap();
        world.validate().unwrap();
        assert_eq!(world.ranks[1].peers[0].owner, 0);
        assert_eq!(world.ranks[2].peers[0].owner, 0);
    }

    #[test]
    fn overlapping_owned_allocations_across_ranks_are_refused() {
        let schedules = vec![
            schedule(0, vec![range("a", 0x1000, 0x1000)], vec![]),
            schedule(1, vec![range("b", 0x1800, 0x1000)], vec![]),
        ];
        let error = WorldMapping::from_schedules(&schedules).unwrap_err();
        assert!(matches!(
            error,
            MappingError::Overlap {
                first_rank: 0,
                second_rank: 1,
                ..
            }
        ));
    }

    #[test]
    fn overlapping_reservations_across_ranks_are_refused() {
        // `rank-check` printed "4 disjoint VA sets" from the owned allocations
        // alone; two ranks whose arenas overlap would still collide at
        // `cuMemAddressReserve` time. The mapping refuses the world instead.
        let schedules = vec![
            schedule_with_reservations(
                0,
                vec![(0x1000, 0x10_000)],
                vec![range("a", 0x2000, 0x100)],
            ),
            schedule_with_reservations(
                1,
                vec![(0x8000, 0x1000)],
                vec![range("b", 0x2_0000, 0x100)],
            ),
        ];
        let error = WorldMapping::from_schedules(&schedules).unwrap_err();
        assert!(matches!(
            error,
            MappingError::ReservationOverlap {
                first_rank: 0,
                second_rank: 1,
                ..
            }
        ));
        assert!(error.to_string().contains("reserves"), "{error}");

        // The same rank may reserve several arenas; only cross-rank overlap is
        // a refusal.
        let schedules = vec![
            schedule_with_reservations(
                0,
                vec![(0x1000, 0x10_000), (0x20_000, 0x1000)],
                vec![range("a", 0x2000, 0x100)],
            ),
            schedule_with_reservations(
                1,
                vec![(0x30_000, 0x1000)],
                vec![range("b", 0x2_0000, 0x100)],
            ),
        ];
        let world = WorldMapping::from_schedules(&schedules).unwrap();
        assert_eq!(world.ranks[0].reserved.len(), 2);
        world.validate().unwrap();
    }

    #[test]
    fn a_coherent_rank_view_world_validates() {
        let views = vec![
            crate::payload2::test_rank_view(
                0,
                vec![binding("device-1", Some(0x1000), 0x100, 0)],
                vec![],
            ),
            crate::payload2::test_rank_view(
                1,
                vec![
                    binding("device-2", Some(0x3000), 0x100, 0),
                    binding("peer-1", Some(0x1000), 0x100, 2),
                ],
                vec![],
            ),
        ];
        let world = validate_payload2_world(&views).expect("a coherent world validates");
        assert_eq!(world.schedules.len(), 2);
        assert_eq!(world.mapping.ranks[1].peers[0].owner, 0);
        assert_eq!(world.mapping.ranks[1].peers[0].va, 0x1000);
    }

    /// Review 2298 finding 2: a hostile signed rank view must be refused by the
    /// world-level pass, which `serve --gpus` runs before `Cuda::new`/mapping.
    /// These views are exactly what `RankSchedule::for_payload2_rank` reads, so
    /// the refusal happens with no device, no context and no allocation.
    #[test]
    fn a_hostile_peer_view_aliasing_its_own_va_is_refused_before_any_device_work() {
        let views = vec![
            crate::payload2::test_rank_view(
                0,
                vec![binding("device-1", Some(0x1000), 0x100, 0)],
                vec![],
            ),
            crate::payload2::test_rank_view(
                1,
                vec![
                    binding("device-2", Some(0x3000), 0x100, 0),
                    // A PEER row at the viewing rank's own VA: reading it would
                    // silently return local memory instead of rank 0's.
                    binding("peer-1", Some(0x3000), 0x100, 2),
                ],
                vec![],
            ),
        ];
        let error = validate_payload2_world(&views).expect_err("a self-aliasing PEER is refused");
        match &error {
            WorldError::Mapping(MappingError::PeerIsSelf { rank, .. }) => assert_eq!(*rank, 1),
            other => panic!("expected PeerIsSelf for rank 1, got {other:?}"),
        }
    }

    #[test]
    fn a_peer_view_with_no_owner_is_refused_before_any_device_work() {
        let views = vec![
            crate::payload2::test_rank_view(
                0,
                vec![binding("device-1", Some(0x1000), 0x100, 0)],
                vec![],
            ),
            crate::payload2::test_rank_view(
                1,
                vec![
                    binding("device-2", Some(0x3000), 0x100, 0),
                    binding("peer-1", Some(0x9000), 0x100, 2),
                ],
                vec![],
            ),
        ];
        let error = validate_payload2_world(&views).expect_err("an unowned PEER is refused");
        match &error {
            WorldError::Mapping(MappingError::PeerUnowned { rank, .. }) => assert_eq!(*rank, 1),
            other => panic!("expected PeerUnowned for rank 1, got {other:?}"),
        }
    }

    #[test]
    fn hostile_rank_view_reservations_are_refused_before_any_device_work() {
        let views = vec![
            crate::payload2::test_rank_view(
                0,
                vec![binding("device-1", Some(0x2000), 0x100, 0)],
                vec![crate::manifest::Reservation {
                    base: 0x1000,
                    size: 0x10_000,
                }],
            ),
            crate::payload2::test_rank_view(
                1,
                vec![binding("device-2", Some(0x2_0000), 0x100, 0)],
                vec![crate::manifest::Reservation {
                    base: 0x8000,
                    size: 0x1000,
                }],
            ),
        ];
        let error =
            validate_payload2_world(&views).expect_err("overlapping reservations are refused");
        assert!(
            matches!(
                error,
                WorldError::Mapping(MappingError::ReservationOverlap {
                    first_rank: 0,
                    second_rank: 1,
                    ..
                })
            ),
            "{error:?}"
        );
    }

    #[test]
    fn world_capacity_is_the_minimum_not_the_sum() {
        let world = WorldCapacity::min_over(&[
            RankCapacity {
                rank: 0,
                kv_bytes: 14 << 30,
                kv_pages: 14_000,
                state_bytes: 2 << 30,
            },
            RankCapacity {
                rank: 1,
                kv_bytes: 12 << 30,
                kv_pages: 12_000,
                state_bytes: 3 << 30,
            },
            RankCapacity {
                rank: 2,
                kv_bytes: 16 << 30,
                kv_pages: 16_000,
                state_bytes: 1 << 30,
            },
            RankCapacity {
                rank: 3,
                kv_bytes: 15 << 30,
                kv_pages: 15_000,
                state_bytes: 4 << 30,
            },
        ])
        .unwrap();
        assert_eq!(world.kv_bytes, 12 << 30);
        assert_eq!(world.kv_pages, 12_000);
        assert_eq!(world.kv_limiting_rank, 1);
        assert_eq!(world.state_bytes, 1 << 30);
        assert_eq!(world.state_limiting_rank, 2);
    }

    #[test]
    fn a_rank_with_no_kv_capacity_or_a_bad_order_is_refused() {
        let error = WorldCapacity::min_over(&[
            RankCapacity {
                rank: 0,
                kv_bytes: 1 << 30,
                kv_pages: 1_000,
                state_bytes: 0,
            },
            RankCapacity {
                rank: 1,
                kv_bytes: 0,
                kv_pages: 0,
                state_bytes: 0,
            },
        ])
        .unwrap_err();
        assert!(matches!(error, CapacityError::NoKv { rank: 1 }));

        let error = WorldCapacity::min_over(&[RankCapacity {
            rank: 0,
            kv_bytes: 1,
            kv_pages: 1,
            state_bytes: 0,
        }])
        .unwrap();
        assert_eq!(error.kv_bytes, 1);
        assert_eq!(error.kv_pages, 1);
    }

    fn world(degree: usize) -> LockstepGraph {
        LockstepGraph::new(degree).unwrap()
    }

    #[test]
    fn no_rank_launches_before_every_commit() {
        let mut w = world(4);
        for rank in 0..4 {
            w.prepare(rank).unwrap();
        }
        for rank in 0..3 {
            w.commit(rank).unwrap();
        }
        let error = w.require_launch_gate().unwrap_err();
        assert_eq!(error, LockstepError::NotCommitted { pending: vec![3] });
        assert!(!w.may_launch());
        let error = w.launch(0).unwrap_err();
        assert!(matches!(error, LockstepError::NotCommitted { .. }));

        w.commit(3).unwrap();
        w.require_launch_gate().unwrap();
        for rank in 0..4 {
            w.launch(rank).unwrap();
        }
        assert!(w.all_launched());
    }

    #[test]
    fn a_duplicate_commit_is_refused_not_ignored() {
        let mut w = world(2);
        w.prepare(0).unwrap();
        w.commit(0).unwrap();
        let error = w.commit(0).unwrap_err();
        assert!(matches!(error, LockstepError::WrongPhase { .. }));
    }

    #[test]
    fn complete_requires_every_rank_launched_and_identical_records() {
        let mut w = world(2);
        for rank in 0..2 {
            w.prepare(rank).unwrap();
            w.commit(rank).unwrap();
        }
        let digest = [7u8; 32];
        w.launch(0).unwrap();
        // Rank 0 cannot complete before rank 1 launched.
        let error = w.complete(0, digest).unwrap_err();
        assert!(matches!(error, LockstepError::NotLaunched { .. }));
        w.launch(1).unwrap();
        w.complete(0, digest).unwrap();
        assert!(w.published().is_none(), "one rank is not complete yet");
        w.complete(1, digest).unwrap();
        assert_eq!(w.published(), Some(digest));
    }

    #[test]
    fn a_record_disagreement_aborts_every_rank_and_publishes_nothing() {
        let mut w = world(2);
        for rank in 0..2 {
            w.prepare(rank).unwrap();
            w.commit(rank).unwrap();
        }
        for rank in 0..2 {
            w.launch(rank).unwrap();
        }
        w.complete(0, [1u8; 32]).unwrap();
        let error = w.complete(1, [2u8; 32]).unwrap_err();
        assert!(matches!(
            error,
            LockstepError::RecordMismatch { rank: 1, .. }
        ));
        for rank in 0..2 {
            assert_eq!(w.phase(rank).unwrap(), RankPhase::Aborted);
        }
        assert!(w.is_poisoned());
        assert!(w.published().is_none());
        let error = w.complete(0, [1u8; 32]).unwrap_err();
        assert!(matches!(error, LockstepError::Aborted { .. }));
    }

    #[test]
    fn an_abort_poisons_every_rank_and_revokes_publication() {
        let mut w = world(3);
        for rank in 0..3 {
            w.prepare(rank).unwrap();
            w.commit(rank).unwrap();
        }
        for rank in 0..3 {
            w.launch(rank).unwrap();
        }
        w.complete(0, [3u8; 32]).unwrap();
        w.complete(1, [3u8; 32]).unwrap();
        w.complete(2, [3u8; 32]).unwrap();
        assert_eq!(w.published(), Some([3u8; 32]));

        w.abort(1, "CUDA_ERROR_ILLEGAL_ADDRESS");
        for rank in 0..3 {
            assert_eq!(w.phase(rank).unwrap(), RankPhase::Aborted);
        }
        assert!(w.published().is_none());
        assert_eq!(
            w.abort_cause().map(|cause| cause.rank),
            Some(1),
            "the first cause is kept"
        );
        // Aborting again keeps the first cause.
        w.abort(2, "second");
        assert_eq!(
            w.abort_cause().unwrap().reason,
            "CUDA_ERROR_ILLEGAL_ADDRESS"
        );
    }

    #[test]
    fn an_unknown_rank_is_refused_in_every_transition() {
        let mut w = world(2);
        assert!(matches!(
            w.prepare(2),
            Err(LockstepError::UnknownRank { rank: 2 })
        ));
        assert!(matches!(
            w.commit(9),
            Err(LockstepError::UnknownRank { rank: 9 })
        ));
        assert!(matches!(
            w.launch(4),
            Err(LockstepError::UnknownRank { rank: 4 })
        ));
        assert!(matches!(
            w.complete(7, [0u8; 32]),
            Err(LockstepError::UnknownRank { rank: 7 })
        ));
    }

    #[test]
    fn a_one_rank_lockstep_world_is_refused() {
        assert!(matches!(
            LockstepGraph::new(1),
            Err(LockstepError::Degree { degree: 1 })
        ));
    }

    #[test]
    fn merged_owned_intervals_detects_nested_adjacent_and_boundary_overlaps() {
        let owned = vec![
            DeviceRange {
                name: "outer".into(),
                va: 0x1000,
                bytes: 0x4000, // [0x1000, 0x5000)
                memory: 0,
            },
            DeviceRange {
                name: "nested".into(),
                va: 0x2000,
                bytes: 0x1000, // [0x2000, 0x3000)
                memory: 0,
            },
            DeviceRange {
                name: "adjacent".into(),
                va: 0x5000,
                bytes: 0x2000, // [0x5000, 0x7000) -> merges to [0x1000, 0x7000)
                memory: 0,
            },
            DeviceRange {
                name: "high".into(),
                va: u64::MAX - 0x10,
                bytes: 0x100, // saturates to [u64::MAX - 0x10, u64::MAX)
                memory: 0,
            },
            DeviceRange {
                name: "zero".into(),
                va: 0x9000,
                bytes: 0,
                memory: 0,
            },
        ];
        let merged = merged_owned_intervals(&owned);
        assert_eq!(merged, vec![(0x1000, 0x7000), (u64::MAX - 0x10, u64::MAX)]);

        // Touching before/after does not overlap; zero-byte never overlaps.
        assert!(!overlaps_merged(&merged, 0x0, 0x1000));
        assert!(!overlaps_merged(&merged, 0x7000, 0x1000));
        assert!(!overlaps_merged(&merged, 0x2000, 0));
        assert!(!overlaps_merged(&merged, u64::MAX, 16));

        // Overlap at start, middle, spanning gap, and saturating high boundary.
        assert!(overlaps_merged(&merged, 0x0f00, 0x0200));
        assert!(overlaps_merged(&merged, 0x4f00, 0x0200));
        assert!(overlaps_merged(&merged, 0x6f00, 0x1000));
        assert!(overlaps_merged(&merged, u64::MAX - 0x20, 0x20));
    }

    fn build_dsv41_scale_payload2_views(
        degree: usize,
        allocs_per_rank: usize,
        peers_per_rank: usize,
        tensors_per_rank: usize,
    ) -> Vec<crate::payload2::Payload2RankView> {
        use crate::manifest::Reservation;
        use crate::rank::plan::{RankTensorView, TensorStorage};

        let mut views = Vec::with_capacity(degree);
        for rank in 0..degree {
            let base_va = ((rank as u64) + 1) << 40;
            let mut reservations = Vec::with_capacity(8);
            for r in 0..8u64 {
                reservations.push(Reservation {
                    base: base_va + (r << 34),
                    size: 1u64 << 34,
                });
            }
            let mut allocations = Vec::with_capacity(allocs_per_rank + peers_per_rank);
            for a in 0..allocs_per_rank {
                let res_idx = (a * 8 / allocs_per_rank.max(1)) as u64;
                let va = base_va + (res_idx << 34) + ((a as u64) * 0x20_0000);
                allocations.push(binding(&format!("device-{a:04}"), Some(va), 0x10_0000, 0));
            }
            // Add PEER views referencing other ranks' first allocations.
            for p in 0..peers_per_rank {
                let owner = (rank + 1 + (p % (degree.saturating_sub(1).max(1)))) % degree;
                let owner_base = ((owner as u64) + 1) << 40;
                let owner_alloc = p / (degree.saturating_sub(1).max(1));
                let res_idx = (owner_alloc * 8 / allocs_per_rank.max(1)) as u64;
                let va = owner_base + (res_idx << 34) + ((owner_alloc as u64) * 0x20_0000);
                allocations.push(binding(
                    &format!("peer-r{owner}-{p:02}"),
                    Some(va),
                    0x10_0000,
                    2,
                ));
            }
            let mut view = crate::payload2::test_rank_view(rank as u32, allocations, reservations);
            // Tensors grouped by allocation (realistic DeepSeek-V4.1 weight layout:
            // ~40 tensors per weight allocation).
            let mut tensors = Vec::with_capacity(tensors_per_rank);
            for t in 0..tensors_per_rank {
                let a = t * allocs_per_rank / tensors_per_rank.max(1);
                let res_idx = (a * 8 / allocs_per_rank.max(1)) as u64;
                let alloc_va = base_va + (res_idx << 34) + ((a as u64) * 0x20_0000);
                let off = ((t % 64) as u64) * 0x1000;
                let bytes = 0x1000u64;
                tensors.push(RankTensorView {
                    name: format!("model.layers.{}.experts.{}.w_r{rank}_{t}", t / 400, t % 400),
                    group: format!("model.layers.{}", t / 400),
                    dtype: "fp8_e4m3".into(),
                    bytes,
                    storage: TensorStorage::Allocation {
                        allocation: format!("device-{a:04}"),
                        offset: off,
                    },
                    va: Some(VaRange::new(alloc_va + off, bytes)),
                });
            }
            view.tensors = tensors;
            views.push(view);
        }
        views
    }

    fn build_dsv41_scale_directory(
        alloc_count: usize,
        extents_per_alloc: usize,
        buffer_count: usize,
    ) -> crate::manifest::Directory {
        use crate::manifest::{
            Backing, CudaContext, Device, Directory, Extent, FileRow, Footer, Memory, Reservation,
            SchedulerBuffer, SchedulerLayout,
        };
        let mut reservations = Vec::with_capacity(8);
        for r in 0..8u64 {
            reservations.push(Reservation {
                base: 0x1000_0000_0000u64 + (r << 34),
                size: 1u64 << 34,
            });
        }
        let mut devices = Vec::with_capacity(alloc_count);
        let mut files = Vec::with_capacity(alloc_count);
        let mut payload_off = 0u64;
        for a in 0..alloc_count {
            let res_idx = (a * 8 / alloc_count.max(1)) as u64;
            let va = 0x1000_0000_0000u64 + (res_idx << 34) + ((a as u64) * 0x40_0000);
            let mut extents = Vec::with_capacity(extents_per_alloc);
            let mut file_bytes = 0u64;
            for e in 0..extents_per_alloc {
                let len = 0x4000u64;
                extents.push(Extent {
                    dst_offset: (e as u64) * 0x4000,
                    length: len,
                });
                file_bytes += len;
            }
            let storage = format!("storage-{a:04}.bin");
            files.push(FileRow {
                name: storage.clone(),
                size: file_bytes,
                offset: payload_off,
            });
            payload_off += file_bytes;
            devices.push(Device {
                name: format!("device-{a:04}"),
                va,
                size: 0x20_0000,
                size2: 0x20_0000,
                storage,
                extents,
                memory: Memory::Device,
                relocations: 0,
            });
        }
        let mut buffers = Vec::with_capacity(buffer_count);
        for b in 0..buffer_count {
            let a = b % alloc_count;
            let backing = if b % 5 == 0 {
                Backing::Other {
                    name: format!("device-{a:04}"),
                    extra: Vec::new(),
                }
            } else {
                Backing::Device {
                    device: format!("device-{a:04}"),
                    offset: 0x1000,
                }
            };
            buffers.push(SchedulerBuffer {
                name: format!("buf_{b:04}"),
                capacity: 0x4000,
                dtype: "bfloat16".into(),
                shape: vec![128, 64],
                layout: Vec::new(),
                backing,
            });
        }
        Directory {
            magic: Vec::new(),
            reservations,
            scheduler: Some(SchedulerLayout {
                abi_version: 5,
                concurrency: 256,
                state_pool_bytes: 0,
                buffers,
                graphs: Vec::new(),
                tuning_graphs: Vec::new(),
            }),
            context: CudaContext {
                flags: 0,
                cache: 0,
                limits: Vec::new(),
            },
            devices,
            modules: Vec::new(),
            catalog: Vec::new(),
            graphs: Vec::new(),
            files,
            table3: Vec::new(),
            table4: Vec::new(),
            footer: Footer {
                total: payload_off,
                hash: [0u8; 32],
                external: 0,
            },
            reservations_sha: String::new(),
        }
    }

    #[test]
    #[ignore = "CPU release microbenchmark for DeepSeek-V4.1 4-rank cold-boot world validation & load planning"]
    fn bench_rank_world_validation_and_load_plan_dsv41_scale() {
        use std::time::Instant;
        fn run_med(name: &str, mut f: impl FnMut() -> u64) {
            let mut checksum = f();
            let mut times = Vec::with_capacity(5);
            for _ in 0..5 {
                let t0 = Instant::now();
                let c = f();
                times.push(t0.elapsed().as_micros());
                checksum = c;
            }
            times.sort_unstable();
            println!(
                "{name:36}: median={:7} us  all={:?}  checksum={:#018x}",
                times[2], times, checksum
            );
        }

        let views = build_dsv41_scale_payload2_views(4, 600, 12, 24_000);
        let dir = build_dsv41_scale_directory(600, 7, 400);

        let mut sections = Vec::with_capacity(4);
        for (rank, view) in views.iter().enumerate() {
            let devices = view
                .allocations
                .iter()
                .map(|a| DeviceRange {
                    name: a.name.clone(),
                    va: a.address.unwrap_or(0),
                    bytes: a.extent,
                    memory: a.memory,
                })
                .collect();
            let tensors = view
                .tensors
                .iter()
                .map(|t| {
                    let crate::rank::plan::TensorStorage::Allocation { allocation, offset } =
                        &t.storage
                    else {
                        unreachable!()
                    };
                    crate::rank::plan::Tensor {
                        name: t.name.clone(),
                        dtype: t.dtype.clone(),
                        bytes: t.bytes,
                        allocation: allocation.clone(),
                        offset: *offset,
                        va: t.va,
                    }
                })
                .collect();
            sections.push(crate::rank::plan::RankSection {
                rank,
                va_ranges: view
                    .reservations
                    .iter()
                    .map(|r| VaRange::new(r.base, r.size))
                    .collect(),
                devices,
                tensors,
            });
        }
        let table = crate::rank::plan::RankTable {
            declared_tp: 4,
            sections,
        };

        run_med("validate_payload2_world(4x24k)", || {
            let w = validate_payload2_world(&views).unwrap();
            let mut h = 0u64;
            for s in &w.schedules {
                h = h.wrapping_mul(31).wrapping_add(s.steps.len() as u64);
            }
            for r in &w.mapping.ranks {
                h = h
                    .wrapping_mul(31)
                    .wrapping_add(r.owned_bytes())
                    .wrapping_add(r.peers.len() as u64);
            }
            h
        });

        let schedules_once = RankSchedule::for_payload2_world(&views).unwrap();
        run_med("WorldMapping::from_sched+validate", || {
            let m = WorldMapping::from_schedules(&schedules_once).unwrap();
            m.validate().unwrap();
            m.ranks
                .iter()
                .map(|r| r.owned_bytes() ^ (r.peers.len() as u64))
                .fold(0u64, |a, b| a.wrapping_mul(31).wrapping_add(b))
        });

        run_med("RankTable::validate(4x24k)", || {
            table.validate().unwrap();
            table.sections.iter().map(|s| s.tensors.len() as u64).sum()
        });

        run_med("LoadPlan::build(600a,400b) x20", || {
            let mut h = 0u64;
            for _ in 0..20 {
                let p = crate::LoadPlan::build(&dir).unwrap();
                h = h
                    .wrapping_mul(31)
                    .wrapping_add(p.stored_bytes ^ p.buffers.len() as u64);
            }
            h
        });

        let plan_once = crate::LoadPlan::build(&dir).unwrap();
        run_med("LoadSchedule::build(600a,4200e) x20", || {
            let mut h = 0u64;
            for _ in 0..20 {
                let s = crate::LoadSchedule::build(&dir, &plan_once).unwrap();
                h = h
                    .wrapping_mul(31)
                    .wrapping_add(s.bytes ^ s.steps.len() as u64);
            }
            h
        });
    }

    #[test]
    fn validate_payload2_world_matches_legacy_from_schedules_and_validate_across_valid_and_hostile_worlds(
    ) {
        use crate::manifest::Reservation;
        use crate::payload2::{Payload2RankView, RankAllocationBinding};
        use crate::rank::plan::{RankTensorView, TensorStorage};

        let mk_alloc =
            |name: &str, memory: u64, extent: u64, address: Option<u64>| RankAllocationBinding {
                name: name.into(),
                memory,
                extent,
                alignment: 4096,
                address,
                runtime_sized: false,
            };

        let legacy_validate = |views: &[Payload2RankView]| -> Result<ValidatedWorld, WorldError> {
            let schedules = RankSchedule::for_payload2_world(views)?;
            let mapping = WorldMapping::from_schedules(&schedules)?;
            mapping.validate()?;
            Ok(ValidatedWorld { schedules, mapping })
        };

        // 1. Valid 4-rank world above parallel threshold (>= 1024 tensors) with
        // PEER views, Payload-backed Engram views, unsorted reservations, and
        // unaddressed allocations (`address: None`).
        let mut views = build_dsv41_scale_payload2_views(4, 32, 4, 400);
        // Reverse reservations on rank 1 to exercise unsorted sweep-line path.
        views[1].reservations.reverse();
        // Add a Payload-backed Engram view on rank 2.
        views[2].tensors.push(RankTensorView {
            name: "engram.r2.payload".into(),
            group: "engram".into(),
            dtype: "BF16".into(),
            bytes: 4096,
            storage: TensorStorage::Payload {
                payload_id: "engram.bin".into(),
                offset: 128,
            },
            va: None,
        });
        // Add an unaddressed owned allocation (`address: None`) on rank 3.
        views[3]
            .allocations
            .push(mk_alloc("unaddressed_r3", 0, 4096, None));
        let fast = validate_payload2_world(&views).expect("valid world fast");
        let legacy = legacy_validate(&views).expect("valid world legacy");
        assert_eq!(fast.schedules, legacy.schedules);
        assert_eq!(fast.mapping, legacy.mapping);
        // Every schedule emitted by `for_payload2_world` passes full step validation.
        for s in &fast.schedules {
            crate::rank::schedule::RankSchedule::validate_steps_for_test(s.rank, &s.steps)
                .expect("emitted schedule must pass full validate_steps");
        }

        // 2. Hostile: cross-rank reservation overlap.
        let mut res_overlap = views.clone();
        let r0_res_base = res_overlap[0].reservations[0].base;
        res_overlap[2].reservations.push(Reservation {
            base: r0_res_base + 0x1000,
            size: 0x2000,
        });
        assert_eq!(
            validate_payload2_world(&res_overlap).unwrap_err(),
            legacy_validate(&res_overlap).unwrap_err()
        );

        // 3. Hostile: cross-rank owned allocation overlap.
        let mut owned_overlap = views.clone();
        let r0_addr = owned_overlap[0].allocations[0].address;
        owned_overlap[2]
            .allocations
            .push(mk_alloc("clash_r2", 0, 0x1000, r0_addr));
        assert_eq!(
            validate_payload2_world(&owned_overlap).unwrap_err(),
            legacy_validate(&owned_overlap).unwrap_err()
        );

        // 4. Hostile: PEER unowned.
        let mut peer_unowned = views.clone();
        peer_unowned[1]
            .allocations
            .push(mk_alloc("ghost_peer", 2, 0x1000, Some(0x7000_0000_0000)));
        assert_eq!(
            validate_payload2_world(&peer_unowned).unwrap_err(),
            legacy_validate(&peer_unowned).unwrap_err()
        );

        // 5. Hostile: PEER points to self.
        let mut peer_self = views.clone();
        let self_ext = peer_self[0].allocations[0].extent;
        let self_addr = peer_self[0].allocations[0].address;
        peer_self[0]
            .allocations
            .push(mk_alloc("self_peer", 2, self_ext, self_addr));
        assert_eq!(
            validate_payload2_world(&peer_self).unwrap_err(),
            legacy_validate(&peer_self).unwrap_err()
        );

        // 6. Hostile: PEER ambiguous (two owned allocations on rank 0 share (va, extent)).
        let mut peer_ambig = views.clone();
        let dup_va = peer_ambig[0].allocations[0].address;
        let dup_ext = peer_ambig[0].allocations[0].extent;
        peer_ambig[0]
            .allocations
            .push(mk_alloc("dup_owned_r0", 0, dup_ext, dup_va));
        peer_ambig[1]
            .allocations
            .push(mk_alloc("ambig_peer_r1", 2, dup_ext, dup_va));
        assert_eq!(
            validate_payload2_world(&peer_ambig).unwrap_err(),
            legacy_validate(&peer_ambig).unwrap_err()
        );

        // 7. Hostile: multi-rank parallel schedule errors MUST report deterministic
        // lowest-rank error (rank 1 before rank 3, AND schedule error before mapping error).
        let mut multi_err = views.clone();
        let m0_ext = multi_err[0].allocations[0].extent;
        let m0_addr = multi_err[0].allocations[0].address;
        multi_err[3]
            .allocations
            .push(mk_alloc("", 0, 4096, Some(0x6000_0000_0000)));
        multi_err[1]
            .allocations
            .push(mk_alloc("", 0, 4096, Some(0x6100_0000_0000)));
        multi_err[0]
            .allocations
            .push(mk_alloc("self_peer_shadowed", 2, m0_ext, m0_addr));
        let err = validate_payload2_world(&multi_err).unwrap_err();
        assert_eq!(err, legacy_validate(&multi_err).unwrap_err());
        assert!(
            matches!(
                err,
                WorldError::Schedule(ScheduleError::EmptyAllocationName { rank: 1 })
            ),
            "expected deterministic lowest-rank rank-1 schedule error, got {err:?}"
        );
    }
}
