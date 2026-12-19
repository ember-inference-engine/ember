//! The load plan: everything that must be true before a GPU is asked to do
//! anything.
//!
//! This is the "Prepare model" and "Allocate model memory" stages of the
//! runtime, derived from the manifest alone:
//!
//! * three VA reservations (`bundle.f6`),
//! * one allocation per `device-*` with its declared address and extents,
//! * the scheduler's buffer table (`bundle.f7`) resolved onto those allocations,
//! * the catalog/module/graph counts the kernel stage will consume.
//!
//! The invariants here are exactly the ones the runtime enforces and names:
//! `model allocations require recorded addresses`, `recorded device allocation
//! lies outside its reservation`, `allocation range overflow`,
//! `rank allocation addresses overlap`, `execution buffer exceeds its allocation`.

use std::sync::OnceLock;

use crate::manifest::{Backing, Device, Directory, Extent, Reservation};
use crate::rank::plan::{fast_map_with_capacity, FastMap};
use crate::Result;
use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct Allocation {
    pub name: String,
    pub va: u64,
    pub size: u64,
    /// The record's second length word. For a cache plane the manifest names the
    /// address and this is the only place the geometry can come from: the payload
    /// carries no bytes for it (`size` is 0), because the runtime sizes the cache.
    pub declared: u64,
    pub storage: String,
    pub extents: usize,
    /// Bytes actually present in the payload for this allocation.
    pub stored: u64,
    /// Which reservation this address falls into.
    pub arena: usize,
    /// `Allocation.memory`: device, mapped host or another rank's device.
    pub memory: crate::manifest::Memory,
}

impl Allocation {
    /// Whether the loader places process host memory at [`Allocation::va`]
    /// (`Cuda::map_host_at`) instead of a device VMM allocation.
    ///
    /// Two declarations select host mapping: `Allocation.memory == MappedHost`
    /// and the legacy `host-*` name. The load plan validates exactly this
    /// predicate, and the session, replay and Engram paths must use the same
    /// one so a mapping the validation proved cannot be one the loader skips.
    pub fn is_mapped_host(&self) -> bool {
        self.memory == crate::manifest::Memory::MappedHost || self.name.starts_with("host-")
    }
}

/// The host page size the fixed-address `mmap`/`cuMemHostRegister` path rounds
/// to. `sysconf` is thread-safe and reads no caller memory; a platform that
/// cannot report it gets the 4 KiB CUDA host-registration granularity.
fn host_page_size() -> u64 {
    static PAGE_SIZE: OnceLock<u64> = OnceLock::new();
    *PAGE_SIZE.get_or_init(|| {
        #[cfg(unix)]
        {
            // SAFETY: `_SC_PAGESIZE` is a valid sysconf name and takes no pointer.
            let size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
            if size > 0 {
                size as u64
            } else {
                4096
            }
        }
        #[cfg(not(unix))]
        {
            4096
        }
    })
}

/// The byte ranges inside `[0, size)` that no payload extent fills.
///
/// [`Allocation::stored`] is the **sum** of the extent lengths, not the end of a
/// prefix. A package may place a tensor at a non-zero destination offset inside
/// a multi-tensor allocation, and extents need not be adjacent. A boot pass
/// that clears `[stored, size)` for such an allocation erases package bytes, so
/// callers that want "the bytes the package never supplies" must use this
/// complement of the union of the extents instead.
///
/// Extents are clipped to the allocation; zero-length and out-of-range extents
/// contribute nothing. Adjacent or overlapping extents are merged.
pub fn package_free_ranges(size: u64, extents: &[Extent]) -> Vec<(u64, u64)> {
    let mut stored: Vec<(u64, u64)> = extents
        .iter()
        .filter(|extent| extent.length != 0)
        .map(|extent| {
            let start = extent.dst_offset.min(size);
            let end = extent.dst_offset.saturating_add(extent.length).min(size);
            (start, end)
        })
        .filter(|(start, end)| start < end)
        .collect();
    stored.sort_unstable();
    let mut free = Vec::new();
    let mut cursor = 0u64;
    for (start, end) in stored {
        if start > cursor {
            free.push((cursor, start));
        }
        cursor = cursor.max(end);
    }
    if cursor < size {
        free.push((cursor, size));
    }
    free
}

/// Bytes of stored payload a `[stored, size)` tail clear would have erased.
///
/// This is the diagnostic that names the allocations the old prefix model
/// mis-classified. It is zero for a package whose extents fill a prefix.
pub fn bytes_a_tail_clear_would_erase(size: u64, stored: u64, extents: &[Extent]) -> u64 {
    let start = stored.min(size);
    extents
        .iter()
        .filter(|extent| extent.length != 0)
        .map(|extent| {
            let lo = extent.dst_offset.max(start).min(size);
            let hi = extent.dst_offset.saturating_add(extent.length).min(size);
            hi.saturating_sub(lo)
        })
        .sum()
}

#[derive(Debug, Clone, Serialize)]
pub struct BufferBinding {
    pub name: String,
    pub capacity: u64,
    pub dtype: String,
    /// Element shape as the package declares it. A staging value's *width* is
    /// `shape[1..].product()`: one token of `prefill_positions` is three axes,
    /// one row of `row_slot_ids` is sixteen slots. Without it a synthesizer can
    /// only guess those numbers from a capture of one publisher.
    pub shape: Vec<u64>,
    pub device: Option<String>,
    pub offset: Option<u64>,
    pub arena_selector: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct LoadPlan {
    pub reservations: Vec<Reservation>,
    pub allocations: Vec<Allocation>,
    /// Sum of declared allocation sizes (the GPU address space we reserve).
    pub model_bytes: u64,
    /// Sum of payload extents (the bytes actually copied).
    pub stored_bytes: u64,
    pub modules: usize,
    pub kernels: usize,
    pub graphs: usize,
    pub concurrency: u64,
    pub state_pool_bytes: u64,
    pub scheduler_buffers: usize,
    pub buffers: Vec<BufferBinding>,
    /// Hard failures: the runtime would reject the package.
    pub violations: Vec<String>,
    /// Things we cannot decide from the manifest yet (buffer layouts).
    pub notes: Vec<String>,
}

#[inline]
fn arena_of_bounds(
    bounds: &[Option<(u64, u64)>],
    addr: u64,
    size: u64,
    hint: &mut usize,
) -> Option<usize> {
    let end = addr.saturating_add(size);
    if let Some(Some((base, r_end))) = bounds.get(*hint) {
        if addr >= *base && end <= *r_end {
            return Some(*hint);
        }
    }
    for (idx, bound) in bounds.iter().enumerate() {
        if let Some((base, r_end)) = bound {
            if addr >= *base && end <= *r_end {
                *hint = idx;
                return Some(idx);
            }
        }
    }
    None
}

impl LoadPlan {
    pub fn build(dir: &Directory) -> Result<Self> {
        Self::build_with(dir, &dir.reservations)
    }

    pub fn build_with(dir: &Directory, reservations: &[Reservation]) -> Result<Self> {
        let mut violations = Vec::new();
        let notes = Vec::new();
        let mut allocations = Vec::with_capacity(dir.devices.len());
        let mut model_bytes = 0u64;
        let mut stored_bytes = 0u64;
        let mut inline_bounds: [Option<(u64, u64)>; 16] = [None; 16];
        let heap_bounds: Vec<Option<(u64, u64)>>;
        let res_bounds: &[Option<(u64, u64)>] = if reservations.len() <= inline_bounds.len() {
            for (slot, r) in inline_bounds.iter_mut().zip(reservations.iter()) {
                *slot = r.base.checked_add(r.size).map(|end| (r.base, end));
            }
            &inline_bounds[..reservations.len()]
        } else {
            heap_bounds = reservations
                .iter()
                .map(|r| r.base.checked_add(r.size).map(|end| (r.base, end)))
                .collect();
            &heap_bounds
        };
        let mut last_arena = 0usize;

        for d in &dir.devices {
            let extents: u64 = d
                .extents
                .iter()
                .try_fold(0u64, |total, e| total.checked_add(e.length))
                .ok_or_else(|| {
                    crate::Error::Manifest(format!("{} extent byte total overflows u64", d.name))
                })?;
            if d.memory == crate::manifest::Memory::Peer {
                // A PEER allocation is another rank's device memory at that
                // owner's address. It is a view, not local memory: it carries
                // no stored bytes, is never mapped by this rank, and does not
                // count toward this rank's model footprint. The rank launcher
                // owns the peer set and validates it against the other ranks
                // (`rank::launch::WorldMapping`); the plan only records it so
                // address resolution and diagnostics see the declaration.
                if extents != 0 {
                    return Err(crate::Error::Manifest(format!(
                        "peer allocation {} carries {extents} stored byte(s); a PEER view is                          another rank's memory and must not carry a payload",
                        d.name
                    )));
                }
                allocations.push(Allocation {
                    name: d.name.clone(),
                    va: d.va,
                    size: d.size,
                    declared: d.size2,
                    storage: d.storage.clone(),
                    extents: 0,
                    stored: 0,
                    arena: usize::MAX,
                    memory: d.memory,
                });
                continue;
            }
            stored_bytes = stored_bytes
                .checked_add(extents)
                .ok_or_else(|| crate::Error::Manifest("total stored bytes overflow u64".into()))?;
            model_bytes = model_bytes
                .checked_add(d.size)
                .ok_or_else(|| crate::Error::Manifest("total model bytes overflow u64".into()))?;
            let arena =
                match arena_of_bounds(res_bounds, d.va, d.size.max(d.size2), &mut last_arena) {
                    Some(a) => a,
                    None => {
                        if d.va != 0 && d.name.starts_with("device-") {
                            violations.push(format!(
                                "{} at {:#x} (+{} B) is outside every reservation",
                                d.name, d.va, d.size
                            ));
                        }
                        usize::MAX
                    }
                };
            if d.memory == crate::manifest::Memory::MappedHost || d.name.starts_with("host-") {
                // `Cuda::map_host_at` calls `mmap` at this exact VA with
                // `MAP_FIXED_NOREPLACE` and then registers the range. The
                // kernel requires a page-aligned address and range, and Ember's
                // graphs address the host VA directly, so a signed-but-wrong
                // package must be refused here (a typed load error) rather than
                // at a partial device boot. Upstream validates the same fields
                // in `helios/src/core/schema.rs:465-475`.
                let page = host_page_size();
                if d.size == 0 || d.size < d.size2 {
                    return Err(crate::Error::Manifest(format!(
                        "mapped-host allocation {} at {:#x} declares {} mapped byte(s) for a \
                         {} B extent",
                        d.name,
                        d.va,
                        d.size,
                        d.size2.max(d.size)
                    )));
                }
                if d.va == 0 {
                    return Err(crate::Error::Manifest(format!(
                        "mapped-host allocation {} has no recorded address",
                        d.name
                    )));
                }
                if d.va % page != 0 || d.size % page != 0 {
                    return Err(crate::Error::Manifest(format!(
                        "mapped-host allocation {} at {:#x} ({}) is not {page}-byte aligned",
                        d.name, d.va, d.size
                    )));
                }
                // A mapped-host address is allowed inside a declared
                // reservation: the ABI5 fixtures put `host-requests` at
                // 0x20000 inside reservation 1, and the kernel cannot see a
                // `cuMemAddressReserve`, so the `mmap` is still placed
                // atomically by `MAP_FIXED_NOREPLACE`. A collision with a
                // later `cuMemMap` is a driver error, not a host write into
                // another mapping.
                if d.va.checked_add(d.size).is_none() {
                    return Err(crate::Error::Manifest(format!(
                        "mapped-host allocation {} at {:#x} ({}) ends past the address space",
                        d.name, d.va, d.size
                    )));
                }
            }
            allocations.push(Allocation {
                name: d.name.clone(),
                va: d.va,
                size: d.size,
                declared: d.size2,
                storage: d.storage.clone(),
                extents: d.extents.len(),
                stored: extents,
                arena,
                memory: d.memory,
            });
        }

        // Overlap check inside each reservation. PEER views are another rank's
        // address space and are allowed to alias what this rank owns (the
        // owner's range is the view), so they are excluded here exactly as
        // `RankSchedule` excludes them from owned-allocation disjointness.
        let mut sorted: Vec<&Allocation> = Vec::with_capacity(allocations.len());
        for a in &allocations {
            if a.va != 0 && a.memory != crate::manifest::Memory::Peer {
                sorted.push(a);
            }
        }
        if !sorted.is_sorted_by_key(|a| a.va) {
            sorted.sort_by_key(|a| a.va);
        }
        for w in sorted.windows(2) {
            let (a, b) = (w[0], w[1]);
            match a.va.checked_add(a.size.max(a.declared)) {
                Some(end) if end > b.va => violations.push(format!(
                    "{} ends at {end:#x} but {} starts at {:#x}",
                    a.name, b.name, b.va
                )),
                None => violations.push(format!(
                    "{} at {:#x} (+{} B) ends past the address space",
                    a.name,
                    a.va,
                    a.size.max(a.declared)
                )),
                _ => {}
            }
        }

        // Scheduler buffers must land inside a declared allocation.
        let mut buffers = Vec::with_capacity(dir.scheduler.as_ref().map_or(0, |s| s.buffers.len()));
        if let Some(s) = &dir.scheduler {
            // Only pay FastMap construction when the device table is large
            // enough to amortize hashing; preserve `dir.device(name)`
            // first-match semantics either way.
            let device_by_name: Option<FastMap<&str, &Device>> =
                (dir.devices.len() > 32 && s.buffers.len() > 8).then(|| {
                    let mut map = fast_map_with_capacity(dir.devices.len());
                    for d in &dir.devices {
                        map.entry(d.name.as_str()).or_insert(d);
                    }
                    map
                });
            let lookup_device = |name: &str| -> Option<&Device> {
                match &device_by_name {
                    Some(map) => map.get(name).copied(),
                    None => dir.device(name),
                }
            };
            for b in &s.buffers {
                let (device, offset, selector, prefetched) = match &b.backing {
                    Backing::Device { device, offset } => {
                        (Some(device.clone()), Some(*offset), None, None)
                    }
                    Backing::Kv { selector } => (None, None, Some(selector.clone()), None),
                    // A backing that names a real device but carries no offset
                    // means offset 0: protobuf omits a zero scalar, so the field is
                    // simply absent. That lost `vision_interpolation_weights` (zero
                    // offset into its own allocation) and `ple_requests` (the host
                    // mailbox at its allocation's base).
                    //
                    // Only when the buffer fits the named device, though: a pool
                    // buffer (`state_pool`, 16 GiB) that names a small allocation is
                    // described by some other mechanism, and pretending it starts at
                    // zero makes it look like an overflow.
                    Backing::Other { name, .. } => {
                        let found = lookup_device(name);
                        let fits = found.is_some_and(|d| b.capacity <= d.size.max(d.size2));
                        (
                            Some(name.clone()),
                            if fits { Some(0) } else { None },
                            None,
                            found,
                        )
                    }
                };
                if let (Some(dev), Some(off)) = (&device, offset) {
                    let found = prefetched.or_else(|| lookup_device(dev));
                    match found {
                        Some(d) => {
                            // `capacity` is a **byte** count, not an element
                            // count: all 57 device-backed buffers fit their
                            // allocation exactly under that reading and only
                            // 44 do under capacity*width(). (e.g. token_ids
                            // 32768 B = 4096 int64 tokens = the prefill chunk;
                            // page_tables 262144 B = 65536 int32 pages.)
                            let limit = d.size.max(d.size2);
                            let end = off.saturating_add(b.capacity);
                            // A zero-sized allocation is a declared runtime
                            // plane: payload-2 keeps `nbytes == 0` and the
                            // scheduler buffer's capacity is the mapping
                            // geometry the loader will use, so its capacity is
                            // not bounded by the recorded size.
                            if limit == 0 {
                                if off != 0 {
                                    violations.push(format!(
                                        "declared plane buffer {} starts at +{off:#x}, not 0",
                                        b.name
                                    ));
                                }
                            } else if off >= limit || end > limit {
                                violations.push(format!(
                                    "execution buffer {} exceeds its allocation ({end} > {})",
                                    b.name,
                                    d.size.max(d.size2)
                                ));
                            }
                        }
                        None => violations.push(format!(
                            "scheduler buffer {} names unknown allocation {dev}",
                            b.name
                        )),
                    }
                }
                buffers.push(BufferBinding {
                    name: b.name.clone(),
                    capacity: b.capacity,
                    dtype: b.dtype.clone(),
                    shape: b.shape.clone(),
                    device,
                    offset,
                    arena_selector: selector,
                });
            }
        }

        Ok(LoadPlan {
            reservations: reservations.to_vec(),
            allocations,
            model_bytes,
            stored_bytes,
            modules: dir.modules.len(),
            kernels: dir.catalog.len(),
            graphs: dir.graphs.len(),
            concurrency: dir.scheduler.as_ref().map(|s| s.concurrency).unwrap_or(0),
            state_pool_bytes: dir
                .scheduler
                .as_ref()
                .map(|s| s.state_pool_bytes)
                .unwrap_or(0),
            scheduler_buffers: buffers.len(),
            buffers,
            violations,
            notes,
        })
    }

    pub fn gib(bytes: u64) -> f64 {
        bytes as f64 / (1u64 << 30) as f64
    }

    /// Allocations that carry payload bytes, i.e. the weight upload.
    pub fn storage_allocations(&self) -> impl Iterator<Item = &Allocation> {
        self.allocations.iter().filter(|a| a.extents > 0)
    }

    /// Whether `[va, va + len)` lies inside one allocation this plan maps as
    /// process host memory.
    ///
    /// `build_with` refuses a mapped-host allocation whose address or size is
    /// not page aligned, so a `true` result here means the VA is backed by a
    /// live anonymous mapping that `Cuda::map_host_at` created in this process
    /// — the precondition for a raw host read or write at that address.
    /// A zero-length range inside the allocation is accepted; a range that
    /// overflows `u64` is not.
    pub fn is_mapped_host_range(&self, va: u64, len: u64) -> bool {
        let Some(end) = va.checked_add(len) else {
            return false;
        };
        self.allocations.iter().any(|a| {
            a.is_mapped_host()
                && a.va != 0
                && a.size != 0
                && va >= a.va
                && end <= a.va.saturating_add(a.size)
        })
    }

    /// The package's generation-logprob capability, or `Ok(None)` when it
    /// declares none (`logprobs.rs`; `docs/56`). `Err` means the buffers exist
    /// but do not form the layout the reference runtime accepts — the plan is
    /// loadable but logprobs must not be served from it.
    pub fn logprob_geometry(&self) -> Result<Option<crate::logprobs::LogprobGeometry>> {
        crate::logprobs::LogprobGeometry::from_buffers(&self.buffers)
    }
}

/// Element width for interpreting a buffer's dtype. Note that the scheduler
/// table's `capacity` is in bytes, so this is only used for token arithmetic.
pub fn dtype_width(dtype: &str) -> u64 {
    match dtype {
        "int64" | "uint64" | "float64" => 8,
        "int32" | "uint32" | "float32" => 4,
        "bfloat16" | "float16" | "int16" | "uint16" => 2,
        _ => 1,
    }
}

/// Compute the upper bound on resident KV tokens from a byte budget and the
/// per-token footprint implied by the plan's cache buffers.
pub fn kv_tokens_for(budget: u64, dir: &Directory) -> Option<u64> {
    let per_layer = dir
        .scheduler
        .as_ref()?
        .buffers
        .iter()
        .filter(|b| b.name.contains("_cache") && !b.name.contains("compressed"))
        .try_fold(0u64, |total, b| total.checked_add(b.capacity))?;
    let pages = dir
        .scheduler
        .as_ref()?
        .buffers
        .iter()
        .find(|b| b.name == "page_tables")?
        .capacity;
    let _ = pages;
    if per_layer == 0 {
        None
    } else {
        budget.checked_div(per_layer)
    }
}

impl Device {
    pub fn stored(&self) -> u64 {
        self.extents
            .iter()
            .fold(0u64, |total, e| total.saturating_add(e.length))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Manifest;

    fn dir() -> crate::Directory {
        let base = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures");
        let raw = std::fs::read(format!("{base}/gb202-manifest.bin")).unwrap();
        Manifest::parse(&raw).unwrap().directory().unwrap()
    }

    #[test]
    fn reservations_are_the_three_arenas() {
        let d = dir();
        assert_eq!(d.reservations.len(), 3);
        assert_eq!(d.reservations[0].base, 0x0800_0000_0000);
        assert_eq!(d.reservations[0].size, 80_530_636_800);
        assert_eq!(d.reservations[2].base, 0x0880_0000_0000);
    }

    #[test]
    fn load_plan_matches_the_boot_transcript() {
        let plan = LoadPlan::build(&dir()).unwrap();
        // docs/09 recorded: 74.8 GiB allocated, 72.4 GiB loaded, c16.
        assert!(
            (LoadPlan::gib(plan.model_bytes) - 74.8).abs() < 0.05,
            "{:.2}",
            LoadPlan::gib(plan.model_bytes)
        );
        assert!(
            (LoadPlan::gib(plan.stored_bytes) - 72.4).abs() < 0.05,
            "{:.2}",
            LoadPlan::gib(plan.stored_bytes)
        );
        assert_eq!(plan.concurrency, 16);
        assert_eq!(plan.kernels, 2704);
        assert_eq!(plan.modules, 2658);
        assert_eq!(plan.graphs, 88);
        assert!(plan.violations.is_empty(), "{:?}", plan.violations);
    }

    #[test]
    fn a_real_plan_without_the_buffers_has_no_logprob_capability() {
        // The gb202 layout declares completion_records and admission buffers but
        // no `completion_logprobs`/`logprob_requested`, the flarepack signature
        // (`docs/41` §2.2). The capability comes from the plan, not from a guess.
        let plan = LoadPlan::build(&dir()).unwrap();
        assert_eq!(plan.logprob_geometry().unwrap(), None);
    }

    #[test]
    fn scheduler_capacity_is_in_bytes() {
        let d = dir();
        let s = d.scheduler.as_ref().unwrap();
        let mut checked = 0;
        for b in &s.buffers {
            if let Backing::Device { device, offset } = &b.backing {
                let dev = d.device(device).unwrap();
                assert!(
                    offset + b.capacity <= dev.size.max(dev.size2),
                    "{} does not fit as bytes",
                    b.name
                );
                checked += 1;
            }
        }
        assert!(checked >= 50, "{checked} device-backed buffers");
    }

    #[test]
    fn kv_buffers_name_selectors() {
        let d = dir();
        let kv: Vec<_> = d
            .scheduler
            .as_ref()
            .unwrap()
            .buffers
            .iter()
            .filter(|b| matches!(b.backing, Backing::Kv { .. }))
            .collect();
        assert_eq!(kv.len(), 39, "13 groups x (K, V, compressed)");
        assert!(kv.iter().any(|b| b.name == "cache.48.compressed_k_cache"));
    }

    #[test]
    fn the_reference_host_allocation_is_page_aligned_and_covered() {
        let d = dir();
        let plan = LoadPlan::build(&d).unwrap();
        let host = plan
            .allocations
            .iter()
            .find(|a| a.is_mapped_host())
            .expect("the reference package maps host-0");
        assert_eq!(host.va, 0xc0000000000);
        assert_eq!(host.size, 528_384);
        assert!(host.va % 4096 == 0 && host.size % 4096 == 0);
        // The fixed host mailbox the replay diagnostic reads.
        assert!(plan.is_mapped_host_range(0xc0000080000, 8));
        // A device allocation is not host memory, and a range that leaves the
        // allocation is refused.
        assert!(!plan.is_mapped_host_range(host.va + host.size, 1));
        assert!(!plan.is_mapped_host_range(host.va, host.size + 1));
    }

    #[test]
    fn a_host_allocation_off_a_page_boundary_is_refused_at_load() {
        let mut d = dir();
        let host = d
            .devices
            .iter_mut()
            .find(|device| device.name.starts_with("host-"))
            .expect("the reference package declares host-0");
        host.va += 1;
        let error = LoadPlan::build(&d).unwrap_err().to_string();
        assert!(error.contains("not 4096-byte aligned"), "{error}");

        let mut d = dir();
        let host = d
            .devices
            .iter_mut()
            .find(|device| device.name.starts_with("host-"))
            .unwrap();
        host.size -= 1;
        let error = LoadPlan::build(&d).unwrap_err().to_string();
        assert!(error.contains("not 4096-byte aligned"), "{error}");
    }

    #[test]
    fn a_host_allocation_with_no_mapped_size_is_refused_at_load() {
        let mut d = dir();
        let host = d
            .devices
            .iter_mut()
            .find(|device| device.name.starts_with("host-"))
            .unwrap();
        host.size = 0;
        let error = LoadPlan::build(&d).unwrap_err().to_string();
        assert!(error.contains("declares"), "{error}");

        let mut d = dir();
        let host = d
            .devices
            .iter_mut()
            .find(|device| device.name.starts_with("host-"))
            .unwrap();
        host.size2 = host.size + 4096;
        let error = LoadPlan::build(&d).unwrap_err().to_string();
        assert!(error.contains("declares"), "{error}");
    }

    #[test]
    fn hostile_reservation_and_extent_totals_do_not_panic() {
        let mut d = dir();
        d.reservations[0].base = u64::MAX;
        d.reservations[0].size = 16;
        let _ = LoadPlan::build(&d);

        let mut d = dir();
        let dev = d
            .devices
            .iter_mut()
            .find(|device| device.extents.len() >= 2)
            .unwrap();
        dev.extents[0].length = u64::MAX;
        dev.extents[1].length = 1;
        let error = LoadPlan::build(&d).unwrap_err().to_string();
        assert!(error.contains("overflows u64"), "{error}");
    }

    fn extent(dst_offset: u64, length: u64) -> crate::manifest::Extent {
        crate::manifest::Extent { dst_offset, length }
    }

    #[test]
    fn package_free_ranges_are_the_extent_complement() {
        assert_eq!(package_free_ranges(0x3000, &[]), vec![(0, 0x3000)]);
        // A prefix leaves exactly its tail.
        assert_eq!(
            package_free_ranges(0x3000, &[extent(0, 0x1000)]),
            vec![(0x1000, 0x3000)]
        );
        // `stored` is the sum of lengths (0x1000), but the tensor starts at
        // 0x1000: the old [stored, size) clear would erase it.
        assert_eq!(
            package_free_ranges(0x3000, &[extent(0x1000, 0x1000)]),
            vec![(0, 0x1000), (0x2000, 0x3000)]
        );
        // Adjacent extents merge into one stored span.
        assert_eq!(
            package_free_ranges(0x3000, &[extent(0, 0x800), extent(0x800, 0x800)]),
            vec![(0x1000, 0x3000)]
        );
        // Clipping and overlap are safe.
        assert_eq!(
            package_free_ranges(0x3000, &[extent(0x2000, 0x2000)]),
            vec![(0, 0x2000)]
        );
        assert_eq!(
            package_free_ranges(0x3000, &[extent(0, 0x1000), extent(0x800, 0x1000)]),
            vec![(0x1800, 0x3000)]
        );
    }

    #[test]
    fn a_tail_clear_over_a_non_prefix_extent_names_the_bytes_it_would_erase() {
        let extents = [extent(0x3800, 0x100), extent(0x4400, 0x100)];
        assert_eq!(
            bytes_a_tail_clear_would_erase(0x200000, 0x200, &extents),
            0x200
        );
        // A genuine prefix is reported safe.
        assert_eq!(
            bytes_a_tail_clear_would_erase(0x200000, 0x2000, &[extent(0, 0x2000)]),
            0
        );
    }

    #[test]
    fn arena_lookup_handles_more_than_16_reservations_and_backing_other_fit_and_overflow() {
        let mut d = dir();
        // Add 24 extra disjoint reservations above the inline 16-entry threshold.
        let base_start = 0x5000_0000_0000u64;
        for i in 0..24u64 {
            d.reservations.push(crate::manifest::Reservation {
                base: base_start + i * 0x10_0000,
                size: 0x8_0000,
            });
        }
        let target_res_idx = d.reservations.len() - 1;
        let target_base = d.reservations[target_res_idx].base;
        d.devices.push(crate::manifest::Device {
            name: "device-high-arena".into(),
            size: 0x4_0000,
            size2: 0x4_0000,
            storage: String::new(),
            extents: Vec::new(),
            va: target_base + 0x1000,
            memory: crate::manifest::Memory::Device,
            relocations: 0,
        });
        if let Some(sched) = d.scheduler.as_mut() {
            sched.buffers.push(crate::manifest::SchedulerBuffer {
                name: "other_fits".into(),
                dtype: "bfloat16".into(),
                capacity: 0x2_0000,
                shape: vec![128, 512],
                layout: Vec::new(),
                backing: crate::manifest::Backing::Other {
                    name: "device-high-arena".into(),
                    extra: Vec::new(),
                },
            });
            sched.buffers.push(crate::manifest::SchedulerBuffer {
                name: "other_too_large".into(),
                dtype: "bfloat16".into(),
                capacity: 0x10_0000,
                shape: vec![1024, 512],
                layout: Vec::new(),
                backing: crate::manifest::Backing::Other {
                    name: "device-high-arena".into(),
                    extra: Vec::new(),
                },
            });
        }
        let plan = LoadPlan::build(&d).expect("plan with >16 reservations and Backing::Other");
        let high = plan
            .allocations
            .iter()
            .find(|a| a.name == "device-high-arena")
            .unwrap();
        assert_eq!(high.arena, target_res_idx);
        let fits = plan
            .buffers
            .iter()
            .find(|b| b.name == "other_fits")
            .unwrap();
        assert_eq!(fits.offset, Some(0));
        let too_large = plan
            .buffers
            .iter()
            .find(|b| b.name == "other_too_large")
            .unwrap();
        assert_eq!(too_large.offset, None);
    }
}
