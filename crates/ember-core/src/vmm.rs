//! The publisher's own virtual-memory layout, replayed from its trace.
//!
//! `cache.rs` models the cache from the outside in: a stride, a block count and
//! three plane offsets inferred from a map log. That was enough to place the
//! planes at the right virtual addresses, but it is a *reconstruction*, and it
//! got two things wrong that only a full trace shows:
//!
//! * each K/V plane is 640 MiB mapped, not the 672 MiB its token geometry
//!   implies, and each compressed-K plane is 80 MiB, not 90;
//! * the cache is **paged**: 7 447 separate 2 MiB allocations, and every one of
//!   them is mapped *twice* - once at its offset inside a plane, and once packed
//!   contiguously into a pool at the base of the third reservation.
//!
//! The second point is why a replay that allocates each plane as one big block
//! faults: the publisher's `snapshot` graphs address the cache through the
//! *pool* (`snapshot1`'s faulting node takes the third reservation's base as its
//! first argument), and a plane-shaped allocation leaves that pool unmapped.
//! Aliasing matters too - the two mappings must be the same physical pages, or
//! state written through a plane would be invisible through the pool.
//!
//! So the replay reproduces the trace instead of the geometry: one allocation per
//! `CREATE`, one `cuMemMap` per `MAP`, with the recorded sizes and offsets. The
//! trace is 8 064 allocations and 15 511 mappings covering 94.0 GiB of physical
//! memory; the fixture is the compact form produced by `tools/vmm-reduce.py`
//! from a full `cuMemAddressReserve`/`cuMemCreate`/`cuMemMap` interposition log.

pub mod cold_codec;

use crate::error::{Error, Result};

/// One `cuMemMap`: `bytes` at `offset` inside the allocation, placed at `va`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VmmMap {
    pub va: u64,
    pub offset: u64,
    pub bytes: u64,
}

/// One `cuMemCreate`, with every mapping made of it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VmmAlloc {
    pub id: usize,
    pub size: u64,
    pub maps: Vec<VmmMap>,
}

/// The publisher's whole VMM layout for one boot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VmmPlan {
    pub reservations: Vec<(u64, u64)>,
    pub allocs: Vec<VmmAlloc>,
    /// Sorted `(start, prefix_max_end)` index over every `VmmMap` for `O(log M)`
    /// single-mapping containment queries in [`Self::covers`].
    cover_index: Vec<(u64, u64)>,
}

impl VmmPlan {
    /// Physical bytes the publisher allocates (each allocation counted once).
    pub fn physical_bytes(&self) -> u64 {
        self.allocs.iter().map(|a| a.size).sum()
    }

    /// Virtual bytes mapped (aliases counted again).
    pub fn mapped_bytes(&self) -> u64 {
        self.allocs
            .iter()
            .flat_map(|a| &a.maps)
            .map(|m| m.bytes)
            .sum()
    }

    pub fn map_count(&self) -> usize {
        self.allocs.iter().map(|a| a.maps.len()).sum()
    }

    /// Allocations the publisher mapped to more than one virtual range.
    pub fn aliased(&self) -> usize {
        self.allocs.iter().filter(|a| a.maps.len() > 1).count()
    }

    /// Is `[va, va+bytes)` entirely inside one recorded mapping?
    pub fn covers(&self, va: u64, bytes: u64) -> bool {
        let target = va.saturating_add(bytes);
        let pos = self.cover_index.partition_point(|&(start, _)| start <= va);
        pos > 0 && self.cover_index[pos - 1].1 >= target
    }

    /// The reservation containing `va`, if any.
    pub fn reservation_of(&self, va: u64) -> Option<(u64, u64)> {
        self.reservations
            .iter()
            .copied()
            .find(|(base, size)| va >= *base && va < base.saturating_add(*size))
    }
}

/// Parse the compact trace produced by `tools/vmm-reduce.py`.
///
/// Strict by design: an unknown record, a mapping of an unknown allocation, a
/// range that escapes its allocation, or a mapping outside every reservation is
/// an error, because the replay must not silently accept a layout the publisher
/// never made.
pub fn parse_vmm(text: &str) -> Result<VmmPlan> {
    let mut reservations: Vec<(u64, u64)> = Vec::new();
    let mut allocs: Vec<VmmAlloc> = Vec::new();
    let mut cur: Option<usize> = None;

    for (n, raw) in text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut f = line.split_whitespace();
        let kind = f.next().unwrap_or_default();
        let bad = || Error::Parse {
            what: "vmm",
            line: n + 1,
            detail: format!("malformed record: {raw}"),
        };
        match kind {
            "reserve" => {
                let base = f.next().ok_or_else(bad)?;
                let size = f.next().ok_or_else(bad)?;
                let base =
                    u64::from_str_radix(base.trim_start_matches("0x"), 16).map_err(|_| bad())?;
                let size: u64 = size.parse().map_err(|_| bad())?;
                reservations.push((base, size));
            }
            "alloc" => {
                let id: usize = f.next().ok_or_else(bad)?.parse().map_err(|_| bad())?;
                let size: u64 = f.next().ok_or_else(bad)?.parse().map_err(|_| bad())?;
                if id != allocs.len() {
                    return Err(Error::Parse {
                        what: "vmm",
                        line: n + 1,
                        detail: format!(
                            "allocation id {id} out of order (expected {})",
                            allocs.len()
                        ),
                    });
                }
                allocs.push(VmmAlloc {
                    id,
                    size,
                    maps: Vec::new(),
                });
                cur = Some(id);
            }
            "map" => {
                let id: usize = f.next().ok_or_else(bad)?.parse().map_err(|_| bad())?;
                let va = f.next().ok_or_else(bad)?;
                let off: u64 = f.next().ok_or_else(bad)?.parse().map_err(|_| bad())?;
                let bytes: u64 = f.next().ok_or_else(bad)?.parse().map_err(|_| bad())?;
                let va = u64::from_str_radix(va.trim_start_matches("0x"), 16).map_err(|_| bad())?;
                let a = allocs.get_mut(id).ok_or_else(|| Error::Parse {
                    what: "vmm",
                    line: n + 1,
                    detail: format!("map names unknown allocation {id}"),
                })?;
                if off.saturating_add(bytes) > a.size {
                    return Err(Error::Parse {
                        what: "vmm",
                        line: n + 1,
                        detail: format!(
                            "map {:#x}+{} escapes allocation {id} of {} B",
                            va, bytes, a.size
                        ),
                    });
                }
                a.maps.push(VmmMap {
                    va,
                    offset: off,
                    bytes,
                });
                cur = Some(id);
            }
            _ => return Err(bad()),
        }
    }

    if reservations.is_empty() {
        return Err(Error::Parse {
            what: "vmm",
            line: 1,
            detail: "no reservation records".into(),
        });
    }
    for a in &allocs {
        for m in &a.maps {
            let inside = reservations
                .iter()
                .any(|(base, size)| m.va >= *base && m.va < base.saturating_add(*size));
            if !inside {
                return Err(Error::Parse {
                    what: "vmm",
                    line: 1,
                    detail: format!(
                        "allocation {} maps {:#x} outside every reservation",
                        a.id, m.va
                    ),
                });
            }
        }
    }
    let _ = cur;
    let mut cover_index: Vec<(u64, u64)> = allocs
        .iter()
        .flat_map(|a| a.maps.iter())
        .map(|m| (m.va, m.va.saturating_add(m.bytes)))
        .collect();
    cover_index.sort_unstable_by_key(|&(start, _)| start);
    let mut max_end = 0u64;
    for (_, end) in &mut cover_index {
        max_end = max_end.max(*end);
        *end = max_end;
    }
    Ok(VmmPlan {
        reservations,
        allocs,
        cover_index,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const SMALL: &str = "\
# synthetic: one reservation, one aliased allocation and one plain one
reserve 0x88000000000 205084688384
alloc 0 2097152
map 0 0x897c0000000 0 2097152
map 0 0x88000000000 0 2097152
alloc 1 69206016
map 1 0x88002000000 0 69206016
";

    #[test]
    fn aliases_are_counted_once_physically() {
        let p = parse_vmm(SMALL).unwrap();
        assert_eq!(p.allocs.len(), 2);
        assert_eq!(p.physical_bytes(), 2 * 1024 * 1024 + 69_206_016);
        assert_eq!(p.mapped_bytes(), 2 * (2 * 1024 * 1024) + 69_206_016);
        assert_eq!(p.map_count(), 3);
        assert_eq!(p.aliased(), 1);
        assert!(p.covers(0x897c0000000, 2 * 1024 * 1024));
        assert!(!p.covers(0x897c0000000, 2 * 1024 * 1024 + 1));
        assert_eq!(
            p.reservation_of(0x897c0000000),
            Some((0x88000000000, 205084688384))
        );
        assert_eq!(p.reservation_of(0x80000000000), None);
    }

    #[test]
    fn a_mapping_may_not_escape_its_allocation() {
        let text =
            "reserve 0x88000000000 205084688384\nalloc 0 1048576\nmap 0 0x88000000000 0 2097152\n";
        assert!(parse_vmm(text).is_err());
    }

    #[test]
    fn a_mapping_must_land_inside_a_reservation() {
        let text =
            "reserve 0x88000000000 205084688384\nalloc 0 2097152\nmap 0 0x90000000000 0 2097152\n";
        assert!(parse_vmm(text).is_err());
    }

    #[test]
    fn the_captured_layout_parses_and_matches_the_trace() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures/gb202-vmm.txt");
        let Ok(text) = std::fs::read_to_string(path) else {
            return; // fixture is optional for a source-only checkout
        };
        let p = parse_vmm(&text).unwrap();
        assert_eq!(p.reservations.len(), 3);
        assert_eq!(p.allocs.len(), 8064);
        assert_eq!(p.map_count(), 15511);
        assert_eq!(p.aliased(), 7447);
        // 94.018 GiB of physical memory, 108.562 GiB of virtual mappings.
        assert_eq!(p.physical_bytes(), 100_950_605_824);
        assert_eq!(p.mapped_bytes(), 116_568_096_768);
        // Every K plane is 287 two-MiB pages plus one 66 MiB head chunk (640 MiB),
        // and those pages are the ones that reappear in the pool at the base.
        assert!(p.covers(0x897c0000000, 69_206_016));
        assert!(p.covers(0x8807bc00000, 2 * 1024 * 1024));
        // The old model's 672 MiB plane ran into unmapped space.
        assert!(!p.covers(0x897c0000000 + 640 * 1024 * 1024, 1));
    }

    #[test]
    fn covers_prefix_max_index_matches_linear_scan() {
        let linear = |plan: &VmmPlan, va: u64, bytes: u64| {
            plan.allocs
                .iter()
                .flat_map(|a| &a.maps)
                .any(|m| va >= m.va && va.saturating_add(bytes) <= m.va.saturating_add(m.bytes))
        };

        // Nested intervals, identical start VAs with different lengths, zero-byte
        // probes, and saturation near u64::MAX.
        let synthetic = "\
reserve 0x1000 1048576
alloc 0 65536
map 0 0x2000 0 65536
map 0 0x2000 0 4096
map 0 0x4000 0 4096
alloc 1 4096
map 1 0x30000 0 4096
";
        let p = parse_vmm(synthetic).unwrap();
        let probes = [
            (0x0fff, 1),
            (0x1fff, 2),
            (0x2000, 0),
            (0x2000, 4096),
            (0x2000, 65536),
            (0x2000, 65537),
            (0x4000, 4096),
            (0x4000, 8192),
            (0x5000, 0xd000),
            (0x5000, 0xd001),
            (0x12000, 0),
            (0x12000, 1),
            (0x2ffff, 2),
            (0x30000, 4096),
            (0x30000, 4097),
            (u64::MAX - 10, 20),
        ];
        for (va, bytes) in probes {
            assert_eq!(
                p.covers(va, bytes),
                linear(&p, va, bytes),
                "mismatch at va={va:#x} bytes={bytes}"
            );
        }

        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures/gb202-vmm.txt");
        if let Ok(text) = std::fs::read_to_string(path) {
            let captured = parse_vmm(&text).unwrap();
            for m in captured.allocs.iter().flat_map(|a| &a.maps).step_by(37) {
                for (va, bytes) in [
                    (m.va.saturating_sub(1), 1),
                    (m.va, m.bytes),
                    (m.va, m.bytes.saturating_add(1)),
                    (m.va + m.bytes / 2, m.bytes / 2),
                    (m.va.saturating_add(m.bytes), 1),
                ] {
                    assert_eq!(
                        captured.covers(va, bytes),
                        linear(&captured, va, bytes),
                        "gb202 mismatch at va={va:#x} bytes={bytes}"
                    );
                }
            }
        }
    }
}
