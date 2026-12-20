//! The upload schedule: turning manifest extents into device writes.
//!
//! Every allocation with payload is stitched from disjoint extents of exactly
//! one `storage-*.bin`.
//!
//! The extent's first field is the **destination** offset inside the
//! allocation; the source is read **sequentially** from the start of the
//! storage file. Two invariants pin this reading on gb202:
//!
//! * for all 544 payload files, `Σ extent.length == file.size` exactly;
//! * for all 544 allocations, `max(dst_offset + length) <= allocation.size`,
//!   with no overlapping extents.
//!
//! Read the other way round (extent offset as a file offset) 235 of the 544
//! files overflow, which is what the first version of this module did.
//!
//! Measured: 603 allocations, 544 with payload, 4 181 extents,
//! 77 781 188 999 bytes — exactly the sum of the storage files.

use crate::manifest::Directory;
use crate::plan::LoadPlan;
use crate::rank::plan::fast_map_with_capacity;
use crate::Result;
use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct UploadStep {
    pub allocation: String,
    pub va: u64,
    pub dst_offset: u64,
    pub payload_offset: u64,
    pub len: u64,
    pub storage: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct LoadSchedule {
    pub steps: Vec<UploadStep>,
    pub bytes: u64,
    /// Allocations that carry no payload (mapped, zero-filled, or peer).
    pub empty_allocations: usize,
}

impl LoadSchedule {
    pub fn build(dir: &Directory, plan: &LoadPlan) -> Result<Self> {
        let mut devices = fast_map_with_capacity(dir.devices.len());
        for device in &dir.devices {
            devices.entry(device.name.as_str()).or_insert(device);
        }
        let mut files = fast_map_with_capacity(dir.files.len());
        for file in &dir.files {
            files.entry(file.name.as_str()).or_insert(file);
        }
        let total_extents: usize = plan.allocations.iter().map(|a| a.extents).sum();
        let mut steps = Vec::with_capacity(total_extents);
        let mut bytes = 0u64;
        let mut empty = 0usize;

        for alloc in &plan.allocations {
            let device = devices
                .get(alloc.name.as_str())
                .copied()
                .ok_or_else(|| crate::Error::Manifest(format!("no device {}", alloc.name)))?;
            if device.extents.is_empty() {
                empty += 1;
                continue;
            }
            let file = files.get(device.storage.as_str()).copied().ok_or_else(|| {
                crate::Error::Manifest(format!(
                    "{} names storage {} which is not in the file table",
                    device.name, device.storage
                ))
            })?;
            let mut src = 0u64;
            let mut destinations: Vec<(u64, u64)> = Vec::with_capacity(device.extents.len());
            for e in &device.extents {
                let dst_end = e.dst_offset.checked_add(e.length).ok_or_else(|| {
                    crate::Error::Manifest(format!(
                        "{} extent destination {} (+{} B) overflows u64",
                        device.name, e.dst_offset, e.length
                    ))
                })?;
                if dst_end > device.size.max(device.size2) {
                    return Err(crate::Error::Manifest(format!(
                        "{} extent at {} (+{} B) exceeds the allocation ({} B)",
                        device.name,
                        e.dst_offset,
                        e.length,
                        device.size.max(device.size2)
                    )));
                }
                if e.length != 0 {
                    destinations.push((e.dst_offset, dst_end));
                }
                let src_end = src.checked_add(e.length).ok_or_else(|| {
                    crate::Error::Manifest(format!(
                        "{} extent source range overflows u64",
                        device.name
                    ))
                })?;
                if src_end > file.size {
                    return Err(crate::Error::Manifest(format!(
                        "{} extents read {src_end} B but {} is {} B",
                        device.name, file.name, file.size
                    )));
                }
                let payload_offset = file.offset.checked_add(src).ok_or_else(|| {
                    crate::Error::Manifest(format!("{} payload offset overflows u64", device.name))
                })?;
                steps.push(UploadStep {
                    allocation: device.name.clone(),
                    va: device.va,
                    dst_offset: e.dst_offset,
                    payload_offset,
                    len: e.length,
                    storage: file.name.clone(),
                });
                src = src_end;
                bytes = bytes.checked_add(e.length).ok_or_else(|| {
                    crate::Error::Manifest(format!(
                        "total upload bytes overflow u64 for {}",
                        device.name
                    ))
                })?;
            }
            // The upload schedule assumes extents target disjoint destination
            // ranges inside one allocation (see the module invariant). A
            // malformed package that makes two writes cover the same bytes
            // must be refused rather than silently accepting whichever copy
            // the upload order leaves behind.
            if destinations.len() > 1 {
                if destinations.windows(2).any(|pair| pair[0].0 > pair[1].0) {
                    destinations.sort_unstable();
                }
                if let Some(pair) = destinations.windows(2).find(|pair| pair[1].0 < pair[0].1) {
                    return Err(crate::Error::Manifest(format!(
                        "{} destination extents overlap: {} (+{} B) and {} (+{} B)",
                        device.name,
                        pair[0].0,
                        pair[0].1 - pair[0].0,
                        pair[1].0,
                        pair[1].1 - pair[1].0
                    )));
                }
            }
            if src != file.size {
                return Err(crate::Error::Manifest(format!(
                    "{} reads {src} B of {} but the file is {} B",
                    device.name, file.name, file.size
                )));
            }
        }

        // Upload in address order: it keeps the destination range monotone,
        // which is what a streaming loader wants.
        if !steps.is_sorted_by_key(|s| (s.va, s.dst_offset)) {
            steps.sort_by_key(|s| (s.va, s.dst_offset));
        }
        Ok(LoadSchedule {
            steps,
            bytes,
            empty_allocations: empty,
        })
    }

    pub fn allocated_bytes(&self, plan: &LoadPlan) -> u64 {
        plan.model_bytes
    }

    /// Contiguous destination ranges, for a loader that issues one copy per
    /// extent group instead of one per extent.
    pub fn coalesced(&self) -> Vec<(u64, Vec<&UploadStep>)> {
        let mut out: Vec<(u64, Vec<&UploadStep>)> = Vec::new();
        for s in &self.steps {
            match out.last_mut() {
                Some((va, v)) if *va == s.va => v.push(s),
                _ => out.push((s.va, vec![s])),
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Manifest;

    fn dir() -> Directory {
        let base = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures");
        let raw = std::fs::read(format!("{base}/gb202-manifest.bin")).unwrap();
        Manifest::parse(&raw).unwrap().directory().unwrap()
    }

    #[test]
    fn schedule_covers_every_stored_byte() {
        let d = dir();
        let plan = LoadPlan::build(&d).unwrap();
        let s = LoadSchedule::build(&d, &plan).unwrap();
        assert_eq!(s.steps.len(), 4181, "extent count");
        assert_eq!(s.bytes, 77_781_188_999);
        assert_eq!(s.empty_allocations, 603 - 544);
        assert_eq!(plan.stored_bytes, s.bytes);
    }

    #[test]
    fn a_destination_offset_overflow_is_refused_without_a_panic() {
        let mut d = dir();
        let device = d
            .devices
            .iter_mut()
            .find(|device| !device.extents.is_empty())
            .unwrap();
        device.extents[0].dst_offset = u64::MAX;
        let plan = LoadPlan::build(&d).unwrap();
        let err = LoadSchedule::build(&d, &plan).unwrap_err();
        assert!(matches!(err, crate::Error::Manifest(_)), "{err:?}");
        assert!(err.to_string().contains("overflows u64"), "{err}");
    }

    #[test]
    fn overlapping_destination_extents_are_refused_without_a_panic() {
        let mut d = dir();
        let device = d
            .devices
            .iter_mut()
            .find(|device| device.extents.iter().filter(|e| e.length != 0).count() >= 2)
            .unwrap();
        let mut nonzero = device.extents.iter_mut().filter(|e| e.length != 0);
        nonzero.next().unwrap().dst_offset = 0;
        nonzero.next().unwrap().dst_offset = 0;
        let plan = LoadPlan::build(&d).unwrap();
        let err = LoadSchedule::build(&d, &plan).unwrap_err();
        assert!(matches!(err, crate::Error::Manifest(_)), "{err:?}");
        assert!(
            err.to_string().contains("destination extents overlap"),
            "{err}"
        );
    }

    #[test]
    fn destinations_never_overflow_their_allocation() {
        let d = dir();
        let plan = LoadPlan::build(&d).unwrap();
        let s = LoadSchedule::build(&d, &plan).unwrap();
        for step in &s.steps {
            let dev = d.device(&step.allocation).unwrap();
            assert!(step.dst_offset + step.len <= dev.size.max(dev.size2));
            assert!(step.va >= dev.va);
        }
    }

    #[test]
    fn coalescing_preserves_bytes() {
        let d = dir();
        let plan = LoadPlan::build(&d).unwrap();
        let s = LoadSchedule::build(&d, &plan).unwrap();
        let total: u64 = s
            .coalesced()
            .iter()
            .map(|(_, v)| v.iter().map(|x| x.len).sum::<u64>())
            .sum();
        assert_eq!(total, s.bytes);
    }

    #[test]
    fn duplicate_device_and_file_names_preserve_first_match_and_unsorted_stable_sort() {
        let mut d = dir();
        // Keep two payload-bearing devices and insert a duplicate name after the first.
        let first_idx = d
            .devices
            .iter()
            .position(|dev| !dev.extents.is_empty())
            .unwrap();
        let second_idx = d
            .devices
            .iter()
            .enumerate()
            .position(|(i, dev)| i != first_idx && !dev.extents.is_empty())
            .unwrap();
        let first_dev = d.devices[first_idx].clone();
        let mut dup_dev = first_dev.clone();
        // Give the duplicate a distinct size/va so choosing it would immediately diverge.
        dup_dev.va = first_dev.va.wrapping_add(0x10_0000);
        dup_dev.extents = vec![crate::manifest::Extent {
            dst_offset: 0,
            length: 1,
        }];
        let second_dev = d.devices[second_idx].clone();

        let first_file = d
            .files
            .iter()
            .find(|f| f.name == first_dev.storage)
            .unwrap()
            .clone();
        let mut dup_file = first_file.clone();
        dup_file.size = first_file.size.saturating_add(4096);
        let second_file = d
            .files
            .iter()
            .find(|f| f.name == second_dev.storage)
            .unwrap()
            .clone();

        // Build a synthetic directory with unsorted VA order + duplicate names.
        d.devices = vec![first_dev.clone(), dup_dev, second_dev.clone()];
        d.files = vec![first_file.clone(), dup_file, second_file.clone()];

        // Reverse `plan.allocations` so `(va, dst_offset)` is initially unsorted.
        let mut plan = LoadPlan::build(&dir()).unwrap();
        plan.allocations
            .retain(|a| a.name == first_dev.name || a.name == second_dev.name);
        plan.allocations.sort_by_key(|a| std::cmp::Reverse(a.va));

        let sched = LoadSchedule::build(&d, &plan).expect("first-match duplicate names succeed");
        assert!(sched.steps.is_sorted_by_key(|s| (s.va, s.dst_offset)));
        assert_eq!(sched.bytes, first_file.size + second_file.size);
        for step in &sched.steps {
            if step.allocation == first_dev.name {
                assert_eq!(step.va, first_dev.va, "must resolve first-match device");
            }
        }
    }
}
