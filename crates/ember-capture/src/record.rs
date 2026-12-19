//! The on-disk record: one kernel launch, its argument block and the bytes of
//! every allocation a pointer argument named, before and after the launch.
//!
//! A record is a directory:
//!
//! ```text
//! record.json
//! bytes/alloc000.before.bin
//! bytes/alloc000.after.bin
//! ```
//!
//! Images are per allocation, not per argument: N arguments into one buffer
//! store its bytes once, and an interior pointer is captured from its
//! allocation's base, so a kernel that reads below its pointer argument finds
//! the same bytes at replay time. `ranges` in the manifest says exactly which
//! byte ranges were readable; a caller-named window over a reservation leaves
//! the unread gaps in `unmapped` instead of pretending they are zero.
//!
//! `record.json` is the manifest and is human-reviewable. The sidecars are the
//! bytes exactly as read from the device; storing them as hex in the manifest
//! would double a multi-megabyte tile for no benefit.

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::path::{Path, PathBuf};

use crate::sha256_hex;

/// Bumped when a reader would silently misread an older record.
pub const FORMAT: &str = "ember-launch-capture/2";

/// Format of the digest-only manifest, which carries no captured bytes.
pub const DIGEST_FORMAT: &str = "ember-launch-digest/1";

/// Where the captured module came from. `module_sha256` is the SHA-256 of the
/// decrypted cubin image, not of the package file.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PackageRef {
    pub path: String,
    /// The package's own id (`Manifest.hash_a` / `ProtectedIndex.package_id`).
    pub package_id: String,
    /// Envelope version: 4, 6 or 2.
    pub format: u64,
    /// Rank whose signed directory supplied the module.
    pub rank: u32,
}

/// The kernel identity and launch geometry.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct NodeRef {
    /// Kernel ordinal inside the graph (0-based, in record order).
    pub ordinal: u64,
    /// Catalog row index.
    pub catalog: u64,
    pub module: String,
    /// SHA-256 of the decrypted cubin. `None` when the module was not loaded
    /// through the package (a driver-JIT'ed Ember kernel, for example).
    pub module_sha256: Option<String>,
    /// Catalog entry name.
    pub function: String,
    /// Entry point actually resolved for the launch. Equal to `function` for a
    /// package kernel.
    pub entry: String,
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub shared: u32,
}

/// A byte range inside an allocation, relative to its base.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub struct RangeRecord {
    pub offset: u64,
    pub length: u64,
}

impl RangeRecord {
    pub fn end(&self) -> u64 {
        self.offset.saturating_add(self.length)
    }
}

/// One allocation a pointer argument named, with its single before/after image.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AllocationRecord {
    /// Dense index into [`Record::allocations`].
    pub index: usize,
    /// Owning device. For a peer view this is the owner's device, not the
    /// capturing rank's device.
    pub device: i32,
    /// Relocation base: the session allocation's base, or the pointer value for
    /// a buffer outside the session's table.
    pub base: u64,
    /// The allocation's full size when the session knows it; otherwise the
    /// highest captured end.
    pub size: u64,
    /// False when the size came from a caller window rather than the session.
    pub size_known: bool,
    pub name: String,
    /// `device`, `mapped-host`, `peer` or `unknown`.
    pub memory: String,
    /// Bytes covered by `ranges`: `max(offset + length)`.
    pub captured: u64,
    /// Readable ranges that were captured, sorted and non-overlapping.
    pub ranges: Vec<RangeRecord>,
    /// Ranges that were requested but could not be read (unmapped pages inside
    /// a reservation).
    pub unmapped: Vec<RangeRecord>,
    /// Relative path of the before-image (`captured` bytes, holes zero).
    pub before: String,
    pub before_sha256: String,
    /// Relative path of the after-image.
    pub after: String,
    pub after_sha256: String,
}

/// One argument of the block, byte for byte.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ArgRecord {
    pub index: usize,
    pub width: u32,
    /// Hex of the argument value exactly as it was handed to the driver.
    pub bytes: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pointer: Option<PointerRecord>,
}

/// A pointer argument, expressed as an allocation and an offset into it.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PointerRecord {
    /// The recorded address.
    pub value: u64,
    /// Owning device. Equal to the allocation's device.
    pub device: i32,
    /// Index into [`Record::allocations`].
    pub allocation: usize,
    /// Distance from the allocation base.
    pub offset: u64,
    /// Bytes from `value` that the record covers (the argument's window, or the
    /// rest of its allocation). Always at least one and inside `captured`.
    pub extent: u64,
}

/// The manifest.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Record {
    pub format: String,
    /// Seconds since the Unix epoch; no clock formatting is needed to sort
    /// records, and the exact moment is not evidence.
    pub created_unix: u64,
    pub graph: String,
    /// Zero-based launch of this graph that was selected.
    pub occurrence: u64,
    /// Zero-based launch of this graph that this record is from.
    pub launch_index: u64,
    /// The device that launched the graph.
    pub device: i32,
    pub package: PackageRef,
    pub node: NodeRef,
    /// Every distinct allocation named by a pointer argument, deduplicated.
    pub allocations: Vec<AllocationRecord>,
    pub args: Vec<ArgRecord>,
}

/// A record plus its decoded sidecars. `before[i]`/`after[i]` are the dense
/// images of `record.allocations[i]`, `captured` bytes each.
#[derive(Debug, Clone)]
pub struct Loaded {
    pub record: Record,
    pub before: Vec<Vec<u8>>,
    pub after: Vec<Vec<u8>>,
}

impl Record {
    /// Write the manifest and every sidecar into a fresh directory.
    ///
    /// The directory is built under a temporary name and renamed into place,
    /// so a refused or interrupted capture never leaves a record that looks
    /// complete. An existing directory is refused rather than overlayed.
    pub fn save(&self, before: &[Vec<u8>], after: &[Vec<u8>], dir: &Path) -> Result<()> {
        if before.len() != self.allocations.len() || after.len() != self.allocations.len() {
            bail!(
                "record has {} allocation(s) but {} before and {} after image(s)",
                self.allocations.len(),
                before.len(),
                after.len()
            );
        }
        if dir.exists() {
            bail!(
                "capture directory {} already exists; pick a fresh directory",
                dir.display()
            );
        }
        let parent = dir.parent().unwrap_or_else(|| Path::new("."));
        std::fs::create_dir_all(parent)
            .with_context(|| format!("creating capture parent {}", parent.display()))?;
        let name = dir
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("capture");
        let tmp: PathBuf = parent.join(format!(".{name}.tmp-{}", std::process::id()));
        if tmp.exists() {
            std::fs::remove_dir_all(&tmp)
                .with_context(|| format!("removing stale {}", tmp.display()))?;
        }
        std::fs::create_dir(&tmp).with_context(|| format!("creating {}", tmp.display()))?;
        let result = (|| -> Result<()> {
            std::fs::create_dir(tmp.join("bytes"))?;
            let mut total_bytes = 0usize;
            for (index, allocation) in self.allocations.iter().enumerate() {
                let before_bytes = &before[index];
                let after_bytes = &after[index];
                if before_bytes.len() as u64 != allocation.captured {
                    bail!(
                        "allocation {index}: before-image is {} B but captured is {}",
                        before_bytes.len(),
                        allocation.captured
                    );
                }
                if after_bytes.len() as u64 != allocation.captured {
                    bail!(
                        "allocation {index}: after-image is {} B but captured is {}",
                        after_bytes.len(),
                        allocation.captured
                    );
                }
                total_bytes = total_bytes
                    .saturating_add(before_bytes.len())
                    .saturating_add(after_bytes.len());
            }
            let write_jobs: Vec<(PathBuf, &[u8])> = self
                .allocations
                .iter()
                .enumerate()
                .flat_map(|(index, allocation)| {
                    [
                        (tmp.join(&allocation.before), before[index].as_slice()),
                        (tmp.join(&allocation.after), after[index].as_slice()),
                    ]
                })
                .collect();
            let workers = if write_jobs.len() >= 2 && total_bytes >= 64 * 1024 {
                std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(1)
                    .min(write_jobs.len())
            } else {
                1
            };
            if workers <= 1 {
                for (path, bytes) in write_jobs {
                    std::fs::write(path, bytes)?;
                }
            } else {
                let per_worker = write_jobs.len().div_ceil(workers);
                let first_err: Option<std::io::Error> = std::thread::scope(|scope| {
                    let mut handles = Vec::with_capacity(workers);
                    for chunk in write_jobs.chunks(per_worker) {
                        handles.push(scope.spawn(move || {
                            for (path, bytes) in chunk {
                                if let Err(err) = std::fs::write(path, bytes) {
                                    return Some(err);
                                }
                            }
                            None
                        }));
                    }
                    let mut first = None;
                    for h in handles {
                        let res = h.join().expect("record save sidecar worker panicked");
                        if first.is_none() {
                            first = res;
                        }
                    }
                    first
                });
                if let Some(err) = first_err {
                    return Err(err.into());
                }
            }
            let json = serde_json::to_vec_pretty(self)?;
            std::fs::write(tmp.join("record.json"), json)?;
            Ok(())
        })();
        match result {
            Ok(()) => {
                std::fs::rename(&tmp, dir)
                    .with_context(|| format!("publishing capture to {}", dir.display()))?;
                Ok(())
            }
            Err(error) => {
                let _ = std::fs::remove_dir_all(&tmp);
                Err(error)
            }
        }
    }

    /// Read a record directory and verify every sidecar digest.
    pub fn load(dir: &Path) -> Result<Loaded> {
        let manifest = dir.join("record.json");
        let raw =
            std::fs::read(&manifest).with_context(|| format!("reading {}", manifest.display()))?;
        let record: Record = serde_json::from_slice(&raw)
            .with_context(|| format!("parsing {}", manifest.display()))?;
        if record.format != FORMAT {
            bail!(
                "{} is a {:?} record; this reader understands {FORMAT:?}",
                manifest.display(),
                record.format
            );
        }
        let alloc_count = record.allocations.len();
        let meta_results: Vec<Result<()>> = record
            .allocations
            .iter()
            .enumerate()
            .map(|(position, allocation)| {
                if allocation.index != position {
                    bail!(
                        "record.json: allocation index {} is not dense (position {position})",
                        allocation.index
                    );
                }
                if allocation.captured == 0 {
                    bail!("record.json: allocation {position} captures 0 bytes");
                }
                check_ranges(
                    position,
                    "ranges",
                    &allocation.ranges,
                    Some(allocation.captured),
                )?;
                check_ranges(position, "unmapped", &allocation.unmapped, None)?;
                let last = allocation.ranges.last().map(RangeRecord::end).unwrap_or(0);
                if last != allocation.captured {
                    bail!(
                        "record.json: allocation {position} declares captured {} but its last \
                         range ends at {last}",
                        allocation.captured
                    );
                }
                if allocation.size < allocation.captured {
                    bail!(
                        "record.json: allocation {position} is {} B but captured {}",
                        allocation.size,
                        allocation.captured
                    );
                }
                if !allocation.size_known && allocation.size != allocation.captured {
                    bail!(
                        "record.json: allocation {position} has an unknown size of {} but \
                         captured {}",
                        allocation.size,
                        allocation.captured
                    );
                }
                Ok(())
            })
            .collect();

        // Build sidecar read+hash tasks only up to the first metadata failure
        // (matching sequential short-circuit semantics while preserving exact
        // read-before-hash and allocation-index error precedence).
        let valid_prefix = meta_results
            .iter()
            .position(Result::is_err)
            .unwrap_or(alloc_count);
        let sidecar_count = valid_prefix * 2;
        let total_captured: u64 = record.allocations[..valid_prefix]
            .iter()
            .map(|a| a.captured.saturating_mul(2))
            .sum();
        let workers = if sidecar_count >= 2 && total_captured >= 64 * 1024 {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
                .min(sidecar_count)
        } else {
            1
        };

        type SidecarReadResult = (Result<Vec<u8>>, Option<Result<()>>);

        let read_and_check = |task_idx: usize| -> SidecarReadResult {
            let position = task_idx / 2;
            let is_before = task_idx.is_multiple_of(2);
            let allocation = &record.allocations[position];
            let (name, want, which) = if is_before {
                (&allocation.before, &allocation.before_sha256, "before")
            } else {
                (&allocation.after, &allocation.after_sha256, "after")
            };
            let read_res = (|| -> Result<Vec<u8>> {
                let path = sidecar(dir, name)?;
                let bytes =
                    std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
                if bytes.len() as u64 != allocation.captured {
                    bail!(
                        "{} holds {} B but the manifest declares captured {}",
                        path.display(),
                        bytes.len(),
                        allocation.captured
                    );
                }
                Ok(bytes)
            })();
            match read_res {
                Ok(bytes) => {
                    let got = sha256_hex(&bytes);
                    let sha_res = if got != *want {
                        Err(anyhow::anyhow!(
                            "allocation {position} {which}-image sha256 is {got}, manifest says \
                             {want}"
                        ))
                    } else {
                        Ok(())
                    };
                    (Ok(bytes), Some(sha_res))
                }
                Err(err) => (Err(err), None),
            }
        };

        let mut sidecar_results: Vec<SidecarReadResult> = if workers <= 1 {
            (0..sidecar_count).map(read_and_check).collect()
        } else {
            let per_worker = sidecar_count.div_ceil(workers);
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(workers);
                for worker in 0..workers {
                    let lo = worker * per_worker;
                    if lo >= sidecar_count {
                        break;
                    }
                    let hi = (lo + per_worker).min(sidecar_count);
                    handles.push(scope.spawn(move || {
                        let mut out = Vec::with_capacity(hi - lo);
                        for task_idx in lo..hi {
                            out.push(read_and_check(task_idx));
                        }
                        out
                    }));
                }
                let mut all = Vec::with_capacity(sidecar_count);
                for h in handles {
                    all.extend(h.join().expect("record load sidecar worker panicked"));
                }
                all
            })
        };

        let mut before = Vec::with_capacity(alloc_count);
        let mut after = Vec::with_capacity(alloc_count);
        let mut sidecar_iter = sidecar_results.drain(..);
        for meta in meta_results {
            meta?;
            let (before_read, before_sha) = sidecar_iter.next().expect("before sidecar");
            let (after_read, after_sha) = sidecar_iter.next().expect("after sidecar");
            let before_bytes = before_read?;
            let after_bytes = after_read?;
            if let Some(res) = before_sha {
                res?;
            }
            if let Some(res) = after_sha {
                res?;
            }
            before.push(before_bytes);
            after.push(after_bytes);
        }
        validate_args(&record)?;
        Ok(Loaded {
            record,
            before,
            after,
        })
    }
}

/// One argument's before and after digest, with no bytes kept.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DigestArg {
    pub index: usize,
    pub width: u32,
    /// Offset from the argument's resolved allocation base.
    pub offset: u64,
    /// Number of bytes hashed before and after.
    pub length: u64,
    pub before_sha256: String,
    pub after_sha256: String,
}

/// A launch recorded by digest only: the same identity, argument geometry and
/// window as [`Record`], but only the hashes of what was read and what changed.
///
/// A digest directory holds one file:
///
/// ```text
/// digest.json
/// ```
///
/// It is enough to tell two runs apart and to prove a replay saw the same
/// inputs and produced the same outputs, without paying to store the bytes.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DigestRecord {
    pub format: String,
    pub graph: String,
    pub launch_index: u64,
    pub device: i32,
    pub package_id: String,
    pub node: NodeRef,
    pub arguments: Vec<DigestArg>,
}

impl DigestRecord {
    /// Write the manifest into a fresh directory.
    ///
    /// The directory is built under a temporary name and renamed into place,
    /// so a refused or interrupted capture never leaves a digest that looks
    /// complete. An existing directory is refused rather than overlayed.
    pub fn save(&self, dir: &Path) -> Result<()> {
        if dir.exists() {
            bail!(
                "capture directory {} already exists; pick a fresh directory",
                dir.display()
            );
        }
        let parent = dir.parent().unwrap_or_else(|| Path::new("."));
        std::fs::create_dir_all(parent)
            .with_context(|| format!("creating capture parent {}", parent.display()))?;
        let name = dir
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("capture");
        let tmp: PathBuf = parent.join(format!(".{name}.tmp-{}", std::process::id()));
        if tmp.exists() {
            std::fs::remove_dir_all(&tmp)
                .with_context(|| format!("removing stale {}", tmp.display()))?;
        }
        std::fs::create_dir(&tmp).with_context(|| format!("creating {}", tmp.display()))?;
        let result = (|| -> Result<()> {
            let json = serde_json::to_vec_pretty(self)?;
            std::fs::write(tmp.join("digest.json"), json)?;
            Ok(())
        })();
        match result {
            Ok(()) => {
                std::fs::rename(&tmp, dir)
                    .with_context(|| format!("publishing capture to {}", dir.display()))?;
                Ok(())
            }
            Err(error) => {
                let _ = std::fs::remove_dir_all(&tmp);
                Err(error)
            }
        }
    }

    /// Read a digest manifest and verify its argument geometry and hashes.
    pub fn load(dir: &Path) -> Result<Self> {
        let manifest = dir.join("digest.json");
        let raw =
            std::fs::read(&manifest).with_context(|| format!("reading {}", manifest.display()))?;
        let digest: DigestRecord = serde_json::from_slice(&raw)
            .with_context(|| format!("parsing {}", manifest.display()))?;
        if digest.format != DIGEST_FORMAT {
            bail!(
                "{} is a {:?} record; this reader understands {DIGEST_FORMAT:?}",
                manifest.display(),
                digest.format
            );
        }
        let mut previous = None;
        for arg in &digest.arguments {
            if arg.width == 0 {
                bail!("digest.json: argument {} has width 0", arg.index);
            }
            if arg.length == 0 {
                bail!("digest.json: argument {} hashes 0 bytes", arg.index);
            }
            if arg.offset.checked_add(arg.length).is_none() {
                bail!(
                    "digest.json: argument {} window {}+{} overflows",
                    arg.index,
                    arg.offset,
                    arg.length
                );
            }
            if previous.is_some_and(|last| arg.index <= last) {
                bail!(
                    "digest.json: argument index {} is not strictly increasing",
                    arg.index
                );
            }
            previous = Some(arg.index);
            let check = |hash: &str, which: &str| -> Result<()> {
                let decoded = hex::decode(hash).with_context(|| {
                    format!("digest.json: argument {} {which} sha256", arg.index)
                })?;
                if decoded.len() != 32 {
                    bail!(
                        "digest.json: argument {} {which} sha256 is {} byte(s), not 32",
                        arg.index,
                        decoded.len()
                    );
                }
                Ok(())
            };
            check(&arg.before_sha256, "before")?;
            check(&arg.after_sha256, "after")?;
        }
        Ok(digest)
    }
}

fn check_ranges(
    allocation: usize,
    field: &str,
    ranges: &[RangeRecord],
    bound: Option<u64>,
) -> Result<()> {
    let mut previous_end = None;
    for range in ranges {
        if range.length == 0 {
            bail!("record.json: allocation {allocation} {field} has a zero-length range");
        }
        if let Some(captured) = bound {
            if range.end() > captured {
                bail!(
                    "record.json: allocation {allocation} {field} range {}+{} is above \
                     captured {captured}",
                    range.offset,
                    range.length
                );
            }
        }
        if let Some(end) = previous_end {
            if range.offset < end {
                bail!(
                    "record.json: allocation {allocation} {field} ranges overlap or are unsorted"
                );
            }
        }
        previous_end = Some(range.end());
    }
    Ok(())
}

fn validate_args(record: &Record) -> Result<()> {
    let mut seen = HashSet::new();
    for arg in &record.args {
        if arg.index >= record.args.len() {
            bail!("record.json: argument index {} is not dense", arg.index);
        }
        if arg.width == 0 {
            bail!("record.json: argument {} has width 0", arg.index);
        }
        let decoded = hex::decode(&arg.bytes)
            .with_context(|| format!("record.json: argument {} bytes", arg.index))?;
        if decoded.len() != arg.width as usize {
            bail!(
                "record.json: argument {} declares width {} but carries {} byte(s)",
                arg.index,
                arg.width,
                decoded.len()
            );
        }
        let Some(pointer) = &arg.pointer else {
            continue;
        };
        if arg.width != 8 {
            bail!(
                "record.json: argument {} is a pointer with width {}",
                arg.index,
                arg.width
            );
        }
        if !seen.insert(arg.index) {
            bail!("record.json: argument {} appears twice", arg.index);
        }
        let allocation = record.allocations.get(pointer.allocation).ok_or_else(|| {
            anyhow::anyhow!(
                "record.json: argument {} names allocation {} of {}",
                arg.index,
                pointer.allocation,
                record.allocations.len()
            )
        })?;
        if pointer.value != allocation.base.saturating_add(pointer.offset) {
            bail!(
                "record.json: argument {} value {:#x} is not allocation {}+{:#x}",
                arg.index,
                pointer.value,
                allocation.index,
                pointer.offset
            );
        }
        if pointer.device != allocation.device {
            bail!(
                "record.json: argument {} is on device {} but its allocation is on {}",
                arg.index,
                pointer.device,
                allocation.device
            );
        }
        if pointer.extent == 0 {
            bail!("record.json: argument {} covers 0 bytes", arg.index);
        }
        if pointer
            .offset
            .checked_add(pointer.extent)
            .is_none_or(|end| end > allocation.captured)
        {
            bail!(
                "record.json: argument {} window {}+{} is outside allocation {captured}",
                arg.index,
                pointer.offset,
                pointer.extent,
                captured = allocation.captured
            );
        }
    }
    Ok(())
}

impl Loaded {
    /// The bytes from one pointer argument's address (not from its allocation's
    /// base). `None` for a scalar argument.
    pub fn before_of(&self, arg: usize) -> Option<&[u8]> {
        self.slice_of(arg, &self.before)
    }

    /// The bytes from one pointer argument's address after the launch.
    pub fn after_of(&self, arg: usize) -> Option<&[u8]> {
        self.slice_of(arg, &self.after)
    }

    fn slice_of<'a>(&'a self, arg: usize, images: &'a [Vec<u8>]) -> Option<&'a [u8]> {
        let pointer = self.record.args.get(arg)?.pointer.as_ref()?;
        let image = images.get(pointer.allocation)?;
        let start = pointer.offset as usize;
        let stop = start + pointer.extent as usize;
        image.get(start..stop)
    }

    /// The full captured image of one allocation, including bytes below an
    /// interior pointer argument.
    pub fn allocation_before(&self, allocation: usize) -> Option<&[u8]> {
        self.before.get(allocation).map(Vec::as_slice)
    }

    pub fn allocation_after(&self, allocation: usize) -> Option<&[u8]> {
        self.after.get(allocation).map(Vec::as_slice)
    }
}

/// Resolve a sidecar name and refuse anything that leaves the record
/// directory. A record is evidence, but it is still read from a path a user
/// names.
fn sidecar(dir: &Path, name: &str) -> Result<PathBuf> {
    let relative = Path::new(name);
    if relative.is_absolute()
        || relative
            .components()
            .any(|c| !matches!(c, std::path::Component::Normal(_)))
    {
        bail!("sidecar path {name:?} is not a plain relative path");
    }
    Ok(dir.join(relative))
}

pub(crate) fn first_diff_serial(a: &[u8], b: &[u8]) -> Option<usize> {
    const CHUNK: usize = 64;
    let common = a.len().min(b.len());
    let mut off = 0usize;
    let ac = a[..common].chunks_exact(CHUNK);
    let bc = b[..common].chunks_exact(CHUNK);
    let a_rem = ac.remainder();
    let b_rem = bc.remainder();
    for (ca, cb) in ac.zip(bc) {
        if ca != cb {
            let pos = ca
                .iter()
                .zip(cb)
                .position(|(x, y)| x != y)
                .expect("chunks differ");
            return Some(off + pos);
        }
        off += CHUNK;
    }
    if let Some(pos) = a_rem.iter().zip(b_rem).position(|(x, y)| x != y) {
        return Some(off + pos);
    }
    (a.len() != b.len()).then_some(common)
}

pub(crate) fn first_diff(a: &[u8], b: &[u8]) -> Option<usize> {
    let common = a.len().min(b.len());
    let workers = if common >= 512 * 1024 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(common / (128 * 1024))
    } else {
        1
    };
    if workers <= 1 {
        return first_diff_serial(a, b);
    }
    let chunk = common.div_ceil(workers);
    let found = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        for w in 0..workers {
            let lo = w * chunk;
            if lo >= common {
                break;
            }
            let hi = (lo + chunk).min(common);
            handles.push(
                scope.spawn(move || first_diff_serial(&a[lo..hi], &b[lo..hi]).map(|pos| lo + pos)),
            );
        }
        let mut best = None;
        for h in handles {
            let res = h.join().expect("first_diff worker panicked");
            if best.is_none() {
                best = res;
            }
        }
        best
    });
    found.or_else(|| (a.len() != b.len()).then_some(common))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp(name: &str) -> PathBuf {
        let path = std::env::temp_dir().join(format!(
            "ember-capture-{name}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&path);
        path
    }

    type Snapshot = (Record, Vec<Vec<u8>>, Vec<Vec<u8>>);

    fn sample() -> Snapshot {
        let before = vec![1u8, 2, 3, 4, 5, 6, 7, 8];
        let after = vec![9u8, 8, 7, 6, 5, 4, 3, 2];
        let record = Record {
            format: FORMAT.into(),
            created_unix: 1,
            graph: "decode8".into(),
            occurrence: 0,
            launch_index: 3,
            device: 0,
            package: PackageRef {
                path: "/tmp/pkg".into(),
                package_id: "aa".into(),
                format: 6,
                rank: 0,
            },
            node: NodeRef {
                ordinal: 7,
                catalog: 11,
                module: "module-3".into(),
                module_sha256: Some("bb".into()),
                function: "gemm".into(),
                entry: "gemm".into(),
                grid: [1, 2, 1],
                block: [256, 1, 1],
                shared: 4096,
            },
            allocations: vec![AllocationRecord {
                index: 0,
                device: 0,
                base: 0x1000,
                size: 0x100,
                size_known: true,
                name: "weights".into(),
                memory: "device".into(),
                captured: before.len() as u64,
                ranges: vec![RangeRecord {
                    offset: 0,
                    length: before.len() as u64,
                }],
                unmapped: Vec::new(),
                before: "bytes/alloc000.before.bin".into(),
                before_sha256: sha256_hex(&before),
                after: "bytes/alloc000.after.bin".into(),
                after_sha256: sha256_hex(&after),
            }],
            args: vec![
                ArgRecord {
                    index: 0,
                    width: 8,
                    bytes: "1020304050607080".into(),
                    pointer: None,
                },
                ArgRecord {
                    index: 1,
                    width: 8,
                    bytes: hex::encode(0x1004u64.to_le_bytes()),
                    pointer: Some(PointerRecord {
                        value: 0x1004,
                        device: 0,
                        allocation: 0,
                        offset: 4,
                        extent: 4,
                    }),
                },
            ],
        };
        (record, vec![before], vec![after])
    }

    #[test]
    fn a_record_round_trips_through_its_directory() {
        let (record, before, after) = sample();
        let dir = temp("roundtrip");
        record.save(&before, &after, &dir).expect("save");
        let loaded = Record::load(&dir).expect("load");
        assert_eq!(loaded.record.node.function, "gemm");
        assert_eq!(loaded.before_of(1), Some(&[5u8, 6, 7, 8][..]));
        assert_eq!(loaded.after_of(1), Some(&[5u8, 4, 3, 2][..]));
        // The full allocation, including the bytes before the interior pointer,
        // is part of the record.
        assert_eq!(
            loaded.allocation_before(0),
            Some(&[1u8, 2, 3, 4, 5, 6, 7, 8][..])
        );
        assert_eq!(loaded.record.args[0].width, 8);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn an_existing_directory_is_refused_instead_of_overlaid() {
        let (record, before, after) = sample();
        let dir = temp("exists");
        std::fs::create_dir_all(&dir).unwrap();
        let error = record.save(&before, &after, &dir).expect_err("refused");
        assert!(error.to_string().contains("already exists"), "{error}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_tampered_sidecar_is_refused_by_digest() {
        let (record, before, after) = sample();
        let dir = temp("tamper");
        record.save(&before, &after, &dir).expect("save");
        let path = dir.join("bytes/alloc000.after.bin");
        std::fs::write(&path, [0u8; 8]).unwrap();
        let error = Record::load(&dir).expect_err("tampered");
        assert!(error.to_string().contains("sha256"), "{error}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_sidecar_outside_the_record_is_refused() {
        let error = sidecar(Path::new("/tmp/r"), "../escape").expect_err("escape");
        assert!(error.to_string().contains("relative"), "{error}");
    }

    #[test]
    fn a_pointer_window_outside_the_captured_allocation_is_refused() {
        let (mut record, before, after) = sample();
        record.args[1].pointer.as_mut().unwrap().extent = 8;
        let dir = temp("window-outside");
        record.save(&before, &after, &dir).expect("save");
        let error = Record::load(&dir).expect_err("outside");
        assert!(error.to_string().contains("outside allocation"), "{error}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn overlapping_ranges_are_refused() {
        let (mut record, before, after) = sample();
        record.allocations[0].ranges = vec![
            RangeRecord {
                offset: 0,
                length: 4,
            },
            RangeRecord {
                offset: 2,
                length: 6,
            },
        ];
        let dir = temp("overlap");
        record.save(&before, &after, &dir).expect("save");
        let error = Record::load(&dir).expect_err("overlap");
        assert!(error.to_string().contains("overlap"), "{error}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    fn digest_sample() -> DigestRecord {
        let before = [1u8, 2, 3, 4, 5, 6, 7, 8];
        let after = [9u8, 8, 7, 6, 5, 4, 3, 2];
        DigestRecord {
            format: DIGEST_FORMAT.into(),
            graph: "decode8".into(),
            launch_index: 3,
            device: 0,
            package_id: "aa".into(),
            node: sample().0.node,
            arguments: vec![
                DigestArg {
                    index: 0,
                    width: 8,
                    offset: 0,
                    length: 8,
                    before_sha256: sha256_hex(&before),
                    after_sha256: sha256_hex(&after),
                },
                DigestArg {
                    index: 1,
                    width: 8,
                    offset: 4,
                    length: 4,
                    before_sha256: sha256_hex(&before[4..]),
                    after_sha256: sha256_hex(&after[4..]),
                },
            ],
        }
    }

    #[test]
    fn a_digest_record_round_trips_without_sidecars() {
        let record = digest_sample();
        let dir = temp("digest-roundtrip");
        record.save(&dir).expect("save");
        let loaded = DigestRecord::load(&dir).expect("load");
        assert_eq!(loaded, record);
        assert_eq!(loaded.graph, "decode8");
        assert_eq!(loaded.launch_index, 3);
        assert_eq!(loaded.package_id, "aa");
        assert_eq!(loaded.arguments.len(), 2);
        assert_eq!(loaded.arguments[1].offset, 4);
        assert_eq!(
            loaded.arguments[1].before_sha256,
            sha256_hex(&[5u8, 6, 7, 8])
        );
        // A digest record keeps no bytes: only digest.json is written.
        assert!(dir.join("digest.json").is_file());
        assert!(!dir.join("bytes").exists());
        let entries: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect();
        assert_eq!(entries, vec![std::ffi::OsString::from("digest.json")]);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn an_existing_directory_is_refused_by_digest_save() {
        let record = digest_sample();
        let dir = temp("digest-exists");
        std::fs::create_dir_all(&dir).unwrap();
        let error = record.save(&dir).expect_err("refused");
        assert!(error.to_string().contains("already exists"), "{error}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_digest_with_the_wrong_format_is_refused() {
        let record = digest_sample();
        let dir = temp("digest-format");
        record.save(&dir).expect("save");
        let mut other = record.clone();
        other.format = "ember-launch-digest/2".into();
        let json = serde_json::to_vec_pretty(&other).unwrap();
        std::fs::write(dir.join("digest.json"), json).unwrap();
        let error = DigestRecord::load(&dir).expect_err("format");
        assert!(
            error.to_string().contains("ember-launch-digest/2"),
            "{error}"
        );
        assert!(error.to_string().contains(DIGEST_FORMAT), "{error}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_digest_with_a_bad_hash_is_refused() {
        let record = digest_sample();
        let dir = temp("digest-hash");
        record.save(&dir).expect("save");
        // Odd-length hex is refused by the decoder.
        let mut odd = record.clone();
        odd.arguments[0].before_sha256 = "abc".into();
        let json = serde_json::to_vec_pretty(&odd).unwrap();
        std::fs::write(dir.join("digest.json"), json).unwrap();
        let error = DigestRecord::load(&dir).expect_err("odd hash");
        assert!(error.to_string().contains("before"), "{error}");
        assert!(error.to_string().contains("sha256"), "{error}");
        // Even-length hex shorter than 32 bytes is refused by the length check.
        let mut short = record.clone();
        short.arguments[0].before_sha256 = "00".into();
        let json = serde_json::to_vec_pretty(&short).unwrap();
        std::fs::write(dir.join("digest.json"), json).unwrap();
        let error = DigestRecord::load(&dir).expect_err("short hash");
        assert!(error.to_string().contains("not 32"), "{error}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn first_diff_matches_naive_across_chunk_boundaries() {
        let naive = |a: &[u8], b: &[u8]| -> Option<usize> {
            a.iter()
                .zip(b.iter())
                .position(|(x, y)| x != y)
                .or_else(|| (a.len() != b.len()).then(|| a.len().min(b.len())))
        };
        for len in [0usize, 1, 7, 63, 64, 65, 127, 128, 129, 255, 256, 257] {
            let a: Vec<u8> = (0..len)
                .map(|i| (i.wrapping_mul(31) & 0xff) as u8)
                .collect();
            assert_eq!(first_diff(&a, &a), naive(&a, &a));
            if len > 0 {
                for pos in [
                    0,
                    1.min(len - 1),
                    len / 2,
                    63.min(len - 1),
                    64.min(len - 1),
                    65.min(len - 1),
                    127.min(len - 1),
                    128.min(len - 1),
                    len - 1,
                ] {
                    let mut b = a.clone();
                    b[pos] ^= 0x5a;
                    assert_eq!(first_diff(&a, &b), naive(&a, &b), "len={len} pos={pos}");
                }
            }
            let mut longer = a.clone();
            longer.push(0x42);
            assert_eq!(first_diff(&a, &longer), naive(&a, &longer));
            assert_eq!(first_diff(&longer, &a), naive(&longer, &a));
        }
        // Large slice >= 512 KiB exercises parallel first_diff.
        let big_len = 600 * 1024usize;
        let big_a: Vec<u8> = (0..big_len)
            .map(|i| (i.wrapping_mul(17) & 0xff) as u8)
            .collect();
        assert_eq!(first_diff(&big_a, &big_a), None);
        for pos in [0usize, 131_071, 131_072, 300_123, big_len - 1] {
            let mut big_b = big_a.clone();
            big_b[pos] ^= 0x80;
            assert_eq!(first_diff(&big_a, &big_b), Some(pos), "big pos={pos}");
        }
    }

    #[test]
    fn parallel_save_and_load_preserve_bytes_and_lowest_index_error_precedence() {
        let (mut base_rec, _, _) = sample();
        let alloc_sz = 32 * 1024usize;
        let mut allocs = Vec::new();
        let mut befores = Vec::new();
        let mut afters = Vec::new();
        for i in 0..4usize {
            let b: Vec<u8> = (0..alloc_sz)
                .map(|j| ((j.wrapping_mul(23) ^ (i * 19)) & 0xff) as u8)
                .collect();
            let a: Vec<u8> = (0..alloc_sz)
                .map(|j| ((j.wrapping_mul(41) ^ (i * 7)) & 0xff) as u8)
                .collect();
            allocs.push(AllocationRecord {
                index: i,
                device: 0,
                base: 0x1000 + (i as u64) * 0x10_000,
                size: alloc_sz as u64,
                size_known: true,
                name: format!("buf{i}"),
                memory: "device".into(),
                captured: alloc_sz as u64,
                ranges: vec![RangeRecord {
                    offset: 0,
                    length: alloc_sz as u64,
                }],
                unmapped: Vec::new(),
                before: format!("bytes/alloc{i:03}.before.bin"),
                before_sha256: sha256_hex(&b),
                after: format!("bytes/alloc{i:03}.after.bin"),
                after_sha256: sha256_hex(&a),
            });
            befores.push(b);
            afters.push(a);
        }
        base_rec.allocations = allocs;
        base_rec.args.clear();
        let dir = temp("parallel-roundtrip");
        base_rec.save(&befores, &afters, &dir).unwrap();
        let loaded = Record::load(&dir).unwrap();
        assert_eq!(loaded.before, befores);
        assert_eq!(loaded.after, afters);

        // Corrupt both allocation 1 after-image and allocation 2 before-image:
        // lowest index (allocation 1 after) must be reported first.
        let mut bad1 = afters[1].clone();
        bad1[77] ^= 0xff;
        std::fs::write(dir.join("bytes/alloc001.after.bin"), &bad1).unwrap();
        let mut bad2 = befores[2].clone();
        bad2[13] ^= 0xff;
        std::fs::write(dir.join("bytes/alloc002.before.bin"), &bad2).unwrap();
        let err = Record::load(&dir).unwrap_err().to_string();
        assert!(err.contains("allocation 1 after-image sha256"), "{err}");

        // Missing after-image on allocation 0 must surface before before-image
        // sha256 mismatch on allocation 0 (matching sequential read-before-hash).
        let mut bad0 = befores[0].clone();
        bad0[0] ^= 0x01;
        std::fs::write(dir.join("bytes/alloc000.before.bin"), &bad0).unwrap();
        std::fs::remove_file(dir.join("bytes/alloc000.after.bin")).unwrap();
        let err = Record::load(&dir).unwrap_err().to_string();
        assert!(err.contains("reading "), "{err}");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
