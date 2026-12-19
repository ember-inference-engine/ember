//! Pointer relocation: turn a record's recorded addresses into fresh buffers
//! without losing aliasing or interior offsets.
//!
//! A CUDA kernel receives pointers, not offsets. Replay therefore keeps every
//! pointer into one allocation in the same relative position. The record already
//! deduplicated arguments into allocations: two arguments that pointed at
//! `base` and `base+16` share one recorded image that starts at `base`, so the
//! bytes below the interior pointer are restored too.
//!
//! A peer pointer is a separate buffer even when its recorded address collides
//! with a local one; it stays on its owning device in the relocation table.

use anyhow::{bail, Result};

use crate::record::{Loaded, RangeRecord};

/// One recorded allocation and the before-image bytes the record has for it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BufferPlan {
    pub device: i32,
    /// The recorded address of the allocation base.
    pub old_base: u64,
    /// The allocation's full size when the session knew it; `captured` when it
    /// did not.
    pub size: u64,
    pub size_known: bool,
    /// Bytes from the base that the record covers.
    pub captured: u64,
    /// The readable ranges, relative to the base.
    pub ranges: Vec<RangeRecord>,
    /// Dense before-image at `0 .. captured`; bytes outside `ranges` stay zero
    /// and are marked in `covered`.
    pub data: Vec<u8>,
    /// Whether each byte of `data` came from a captured range.
    pub covered: Vec<bool>,
}

/// A fresh buffer assigned by the caller.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Assignment {
    pub device: i32,
    pub old_base: u64,
    pub new_base: u64,
    /// Bytes to map at `new_base`; at least the plan's `captured`.
    pub size: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Relocation {
    /// Index into `record.allocations`.
    pub allocation: usize,
    pub device: i32,
    pub old_base: u64,
    pub new_base: u64,
    pub size: u64,
    pub size_known: bool,
}

/// The rewritten argument block plus the relocation table that was checked.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Relocated {
    pub args: Vec<Vec<u8>>,
    pub relocations: Vec<Relocation>,
}

fn key(pointer: &crate::record::PointerRecord, record: &Loaded) -> Result<(i32, u64)> {
    let allocation = record
        .record
        .allocations
        .get(pointer.allocation)
        .ok_or_else(|| {
            anyhow::anyhow!(
                "pointer names allocation {} of {}",
                pointer.allocation,
                record.record.allocations.len()
            )
        })?;
    Ok((allocation.device, allocation.base))
}

/// O(A log A) sweep-line detector for same-device half-open interval overlaps
/// matching `a.start < b.end && b.start < a.end` (including zero-length spans
/// strictly inside a longer span). Callers fall back to the original pair loop
/// only on the rare error path so error messages preserve exact first-pair order.
fn has_device_overlap(spans: &mut [(i32, u64, u64)]) -> bool {
    if spans.len() < 2 {
        return false;
    }
    spans.sort_unstable();
    let mut prev_dev = spans[0].0;
    let mut max_end = spans[0].2;
    let mut max_end_start = spans[0].1;
    for &(dev, start, end) in &spans[1..] {
        if dev != prev_dev {
            prev_dev = dev;
            max_end = end;
            max_end_start = start;
            continue;
        }
        if start < max_end && (max_end_start < start || end > start) {
            return true;
        }
        if end > max_end {
            max_end = end;
            max_end_start = start;
        }
    }
    false
}

/// Validate allocation counts, before-image lengths, range bounds, and
/// non-overlapping recorded spans without cloning before-images or allocating
/// per-byte coverage bitmaps.
fn validate_allocations(record: &Loaded) -> Result<()> {
    if record.before.len() != record.record.allocations.len()
        || record.after.len() != record.record.allocations.len()
    {
        bail!(
            "record has {} allocation(s) but {} before and {} after image(s)",
            record.record.allocations.len(),
            record.before.len(),
            record.after.len()
        );
    }
    for (index, allocation) in record.record.allocations.iter().enumerate() {
        let data = &record.before[index];
        if data.len() as u64 != allocation.captured {
            bail!(
                "allocation {}: before-image is {} B but captured is {}",
                index,
                data.len(),
                allocation.captured
            );
        }
        let captured = allocation.captured as usize;
        for range in &allocation.ranges {
            let start = range.offset as usize;
            let stop = start
                .checked_add(range.length as usize)
                .ok_or_else(|| anyhow::anyhow!("allocation {index}: range overflows"))?;
            if stop > captured {
                bail!(
                    "allocation {index}: range {}+{} is outside captured",
                    range.offset,
                    range.length
                );
            }
        }
    }
    let allocations = &record.record.allocations;
    let mut spans: Vec<(i32, u64, u64)> = allocations
        .iter()
        .map(|a| (a.device, a.base, a.base.saturating_add(a.captured)))
        .collect();
    if has_device_overlap(&mut spans) {
        for (i, a) in allocations.iter().enumerate() {
            for b in &allocations[i + 1..] {
                if a.device == b.device
                    && a.base < b.base.saturating_add(b.captured)
                    && b.base < a.base.saturating_add(a.captured)
                {
                    bail!(
                        "recorded allocations at {:#x}+{} and {:#x}+{} overlap on device {}; \
                         they cannot be relocated independently",
                        a.base,
                        a.captured,
                        b.base,
                        b.captured,
                        a.device
                    );
                }
            }
        }
    }
    Ok(())
}

/// Build one buffer per recorded allocation. Deduplication already happened in
/// the record, so this is a checked projection, not a regrouping.
pub fn plan(record: &Loaded) -> Result<Vec<BufferPlan>> {
    validate_allocations(record)?;
    let mut plans = Vec::with_capacity(record.record.allocations.len());
    for (index, allocation) in record.record.allocations.iter().enumerate() {
        let data = &record.before[index];
        let mut covered = vec![false; allocation.captured as usize];
        for range in &allocation.ranges {
            let start = range.offset as usize;
            let stop = start + range.length as usize;
            covered[start..stop].fill(true);
        }
        plans.push(BufferPlan {
            device: allocation.device,
            old_base: allocation.base,
            size: allocation.size,
            size_known: allocation.size_known,
            captured: allocation.captured,
            ranges: allocation.ranges.clone(),
            data: data.clone(),
            covered,
        });
    }
    Ok(plans)
}

/// Rewrite every pointer argument against the caller's fresh buffers, refusing
/// incomplete or contradictory relocation tables.
pub fn apply(record: &Loaded, assignments: &[Assignment]) -> Result<Relocated> {
    validate_allocations(record)?;
    let allocations = &record.record.allocations;
    if allocations.len() != assignments.len() {
        bail!(
            "relocation has {} buffer(s) for {} recorded buffer(s)",
            assignments.len(),
            allocations.len()
        );
    }
    for assignment in assignments {
        if assignment.new_base == 0 {
            bail!(
                "relocation for {:#x} on device {} has a null address",
                assignment.old_base,
                assignment.device
            );
        }
        if assignment.new_base.checked_add(assignment.size).is_none() {
            bail!(
                "relocation for {:#x} on device {} overflows",
                assignment.old_base,
                assignment.device
            );
        }
    }
    let mut assignment_spans: Vec<(i32, u64, u64)> = assignments
        .iter()
        .map(|a| (a.device, a.new_base, a.new_base.saturating_add(a.size)))
        .collect();
    if has_device_overlap(&mut assignment_spans) {
        for (i, a) in assignments.iter().enumerate() {
            for b in &assignments[i + 1..] {
                if a.device == b.device
                    && a.new_base < b.new_base.saturating_add(b.size)
                    && b.new_base < a.new_base.saturating_add(a.size)
                {
                    bail!(
                        "relocations {:#x}+{} and {:#x}+{} overlap on device {}",
                        a.new_base,
                        a.size,
                        b.new_base,
                        b.size,
                        a.device
                    );
                }
            }
        }
    }
    let mut by_key: std::collections::HashMap<(i32, u64), &Assignment> =
        std::collections::HashMap::with_capacity(assignments.len());
    for assignment in assignments {
        by_key
            .entry((assignment.device, assignment.old_base))
            .or_insert(assignment);
    }
    let mut relocations = Vec::with_capacity(assignments.len());
    for allocation in allocations {
        let assignment = by_key
            .get(&(allocation.device, allocation.base))
            .copied()
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "no relocation for device {} address {:#x}",
                    allocation.device,
                    allocation.base
                )
            })?;
        if assignment.size < allocation.captured {
            bail!(
                "relocation for {:#x} is {} B but the record captures {}",
                allocation.base,
                assignment.size,
                allocation.captured
            );
        }
        relocations.push(Relocation {
            allocation: relocations.len(),
            device: allocation.device,
            old_base: allocation.base,
            new_base: assignment.new_base,
            size: assignment.size,
            size_known: allocation.size_known,
        });
    }
    let mut args = Vec::with_capacity(record.record.args.len());
    for (index, arg) in record.record.args.iter().enumerate() {
        let mut bytes = hex::decode(&arg.bytes)
            .map_err(|error| anyhow::anyhow!("argument {index} bytes: {error}"))?;
        if let Some(pointer) = &arg.pointer {
            if bytes.len() != 8 {
                bail!("argument {index} is a pointer with {} byte(s)", bytes.len());
            }
            let relocation = relocations.get(pointer.allocation).ok_or_else(|| {
                anyhow::anyhow!(
                    "argument {index}: allocation {} has no relocation",
                    pointer.allocation
                )
            })?;
            let (expected_device, expected_base) = key(pointer, record)?;
            if relocation.device != expected_device || relocation.old_base != expected_base {
                bail!(
                    "argument {index}: allocation {} relocation does not match the record",
                    pointer.allocation
                );
            }
            let address = relocation
                .new_base
                .checked_add(pointer.offset)
                .ok_or_else(|| anyhow::anyhow!("argument {index} address overflows"))?;
            let outside = address
                .checked_add(pointer.extent)
                .is_none_or(|end| end > relocation.new_base + relocation.size);
            if outside {
                bail!(
                    "argument {index}: {address:#x}+{} is outside its {}-byte buffer",
                    pointer.extent,
                    relocation.size
                );
            }
            bytes[..8].copy_from_slice(&address.to_le_bytes());
        }
        args.push(bytes);
    }
    Ok(Relocated { args, relocations })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::record::{
        AllocationRecord, ArgRecord, NodeRef, PackageRef, PointerRecord, Record, FORMAT,
    };

    fn allocation(
        index: usize,
        base: u64,
        size: u64,
        ranges: &[(u64, u64)],
        before: &[u8],
    ) -> (AllocationRecord, Vec<u8>) {
        (
            AllocationRecord {
                index,
                device: 0,
                base,
                size,
                size_known: true,
                name: "a".into(),
                memory: "device".into(),
                captured: before.len() as u64,
                ranges: ranges
                    .iter()
                    .map(|(offset, length)| RangeRecord {
                        offset: *offset,
                        length: *length,
                    })
                    .collect(),
                unmapped: Vec::new(),
                before: String::new(),
                before_sha256: String::new(),
                after: String::new(),
                after_sha256: String::new(),
            },
            before.to_vec(),
        )
    }

    fn record() -> Loaded {
        let (a, a_before) =
            allocation(0, 0x1000, 0x100, &[(0, 32)], &(0u8..32).collect::<Vec<_>>());
        let (peer, peer_before) = allocation(1, 0x2000, 0x100, &[(0, 8)], &[0xaa; 8]);
        let mut peer = peer;
        peer.device = 1;
        peer.name = "peer".into();
        peer.memory = "peer".into();
        let args = vec![
            ArgRecord {
                index: 0,
                width: 8,
                bytes: hex::encode(0x1010u64.to_le_bytes()),
                pointer: Some(PointerRecord {
                    value: 0x1010,
                    device: 0,
                    allocation: 0,
                    offset: 16,
                    extent: 16,
                }),
            },
            ArgRecord {
                index: 1,
                width: 8,
                bytes: hex::encode(0x1000u64.to_le_bytes()),
                pointer: Some(PointerRecord {
                    value: 0x1000,
                    device: 0,
                    allocation: 0,
                    offset: 0,
                    extent: 32,
                }),
            },
            ArgRecord {
                index: 2,
                width: 8,
                bytes: hex::encode(0x2000u64.to_le_bytes()),
                pointer: Some(PointerRecord {
                    value: 0x2000,
                    device: 1,
                    allocation: 1,
                    offset: 0,
                    extent: 8,
                }),
            },
            ArgRecord {
                index: 3,
                width: 4,
                bytes: hex::encode(7u32.to_le_bytes()),
                pointer: None,
            },
        ];
        Loaded {
            record: Record {
                format: FORMAT.into(),
                created_unix: 0,
                graph: "decode8".into(),
                occurrence: 0,
                launch_index: 0,
                device: 0,
                package: PackageRef {
                    path: "/tmp/pkg".into(),
                    package_id: "00".into(),
                    format: 6,
                    rank: 0,
                },
                node: NodeRef {
                    ordinal: 1,
                    catalog: 1,
                    module: "m".into(),
                    module_sha256: None,
                    function: "f".into(),
                    entry: "f".into(),
                    grid: [1, 1, 1],
                    block: [1, 1, 1],
                    shared: 0,
                },
                allocations: vec![a, peer],
                args,
            },
            before: vec![a_before, peer_before],
            after: vec![vec![0; 32], vec![0; 8]],
        }
    }

    #[test]
    fn two_arguments_into_one_allocation_share_one_buffer() {
        let loaded = record();
        let plans = plan(&loaded).expect("plan");
        assert_eq!(plans.len(), 2);
        assert_eq!(plans[0].captured, 32);
        let assignments = vec![
            Assignment {
                device: 0,
                old_base: 0x1000,
                new_base: 0x9000,
                size: 32,
            },
            Assignment {
                device: 1,
                old_base: 0x2000,
                new_base: 0xa000,
                size: 8,
            },
        ];
        let relocated = apply(&loaded, &assignments).expect("apply");
        assert_eq!(
            u64::from_le_bytes(relocated.args[0][..8].try_into().unwrap()),
            0x9010
        );
        assert_eq!(
            u64::from_le_bytes(relocated.args[1][..8].try_into().unwrap()),
            0x9000
        );
        assert_eq!(
            u64::from_le_bytes(relocated.args[2][..8].try_into().unwrap()),
            0xa000
        );
        assert_eq!(relocated.relocations.len(), 2);
    }

    #[test]
    fn an_interior_pointer_keeps_the_bytes_below_it() {
        let loaded = record();
        let plans = plan(&loaded).expect("plan");
        let assignment = Assignment {
            device: 0,
            old_base: 0x1000,
            new_base: 0x9000,
            size: 32,
        };
        let relocated = apply(
            &loaded,
            &[
                assignment,
                Assignment {
                    device: 1,
                    old_base: 0x2000,
                    new_base: 0xa000,
                    size: 8,
                },
            ],
        )
        .expect("apply");
        let pointer = u64::from_le_bytes(relocated.args[0][..8].try_into().unwrap());
        assert_eq!(pointer, 0x9010);
        // A kernel that reads below its pointer argument sees the same bytes in
        // the replay buffer as it saw in the captured allocation.
        let replayed = &plans[0].data;
        assert_eq!(&replayed[..16], &(0u8..16).collect::<Vec<_>>());
        assert_eq!(&replayed[16..32], &(16u8..32).collect::<Vec<_>>());
        let pointer_offset = (pointer - 0x9000) as usize;
        assert_eq!(
            &replayed[pointer_offset - 8..pointer_offset],
            &[8u8, 9, 10, 11, 12, 13, 14, 15]
        );
    }

    #[test]
    fn a_window_leaves_uncaptured_bytes_zero_and_marked() {
        let (allocation, before) = allocation(
            0,
            0x1000,
            0x100,
            &[(8, 4)],
            &[0, 0, 0, 0, 0, 0, 0, 0, 7, 8, 9, 10],
        );
        let mut loaded = record();
        loaded.record.allocations = vec![allocation];
        loaded.before = vec![before];
        loaded.after = vec![vec![0; 12]];
        loaded.record.args = vec![ArgRecord {
            index: 0,
            width: 8,
            bytes: hex::encode(0x1000u64.to_le_bytes()),
            pointer: Some(PointerRecord {
                value: 0x1000,
                device: 0,
                allocation: 0,
                offset: 0,
                extent: 12,
            }),
        }];
        let plans = plan(&loaded).expect("plan");
        assert_eq!(plans[0].captured, 12);
        assert_eq!(&plans[0].covered[..8], &[false; 8]);
        assert_eq!(&plans[0].covered[8..], &[true; 4]);
        assert_eq!(&plans[0].data[8..12], &[7, 8, 9, 10]);
    }

    #[test]
    fn a_missing_or_overlapping_relocation_is_refused() {
        let loaded = record();
        let assignments = vec![
            Assignment {
                device: 0,
                old_base: 0x1000,
                new_base: 0x9000,
                size: 32,
            },
            Assignment {
                device: 0,
                old_base: 0x2000,
                new_base: 0x9010,
                size: 8,
            },
        ];
        let mut conflicting = loaded.clone();
        conflicting.record.allocations[1].device = 0;
        conflicting.record.args[2].pointer.as_mut().unwrap().device = 0;
        let error = apply(&conflicting, &assignments).expect_err("overlap");
        assert!(error.to_string().contains("overlap"), "{error}");
        let error = apply(&loaded, &assignments[..1]).expect_err("missing");
        assert!(error.to_string().contains("buffer(s)"), "{error}");
    }

    #[test]
    fn has_device_overlap_matches_pairwise_oracle_across_edge_cases() {
        let oracle = |spans: &[(i32, u64, u64)]| -> bool {
            for (i, a) in spans.iter().enumerate() {
                for b in &spans[i + 1..] {
                    if a.0 == b.0 && a.1 < b.2 && b.1 < a.2 {
                        return true;
                    }
                }
            }
            false
        };
        let cases: Vec<Vec<(i32, u64, u64)>> = vec![
            vec![],
            vec![(0, 10, 20)],
            // Touching boundaries are disjoint.
            vec![(0, 10, 20), (0, 20, 30), (0, 0, 10)],
            // Identical addresses on different devices are disjoint.
            vec![(0, 0x1000, 0x2000), (1, 0x1000, 0x2000)],
            // Zero-length span at boundary is disjoint, strictly inside overlaps.
            vec![(0, 10, 20), (0, 10, 10), (0, 20, 20)],
            vec![(0, 10, 20), (0, 15, 15)],
            vec![(0, 10, 30), (0, 15, 30), (0, 15, 15)],
            // Nested and partial overlaps on second device.
            vec![(0, 0, 100), (1, 10, 50), (1, 49, 60)],
            // Saturating end near u64::MAX.
            vec![(0, u64::MAX - 10, u64::MAX), (0, u64::MAX - 5, u64::MAX)],
            vec![
                (0, u64::MAX - 10, u64::MAX - 5),
                (0, u64::MAX - 5, u64::MAX),
            ],
        ];
        for (idx, case) in cases.iter().enumerate() {
            let mut copy = case.clone();
            assert_eq!(
                has_device_overlap(&mut copy),
                oracle(case),
                "case {idx}: {case:?}"
            );
        }
    }
}
