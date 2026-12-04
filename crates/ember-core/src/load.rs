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
use crate::Result;
use serde::Serialize;
use std::collections::HashMap;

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
        let mut devices = HashMap::with_capacity(dir.devices.len());
        for device in &dir.devices {
            devices.entry(device.name.as_str()).or_insert(device);
        }
        let mut files = HashMap::with_capacity(dir.files.len());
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
            if src != file.size {
                return Err(crate::Error::Manifest(format!(
                    "{} reads {src} B of {} but the file is {} B",
                    device.name, file.name, file.size
                )));
            }
        }

        // Upload in address order: it keeps the destination range monotone,
        // which is what a streaming loader wants.
        steps.sort_by_key(|s| (s.va, s.dst_offset));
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
