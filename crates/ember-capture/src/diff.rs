//! Compare two records of the same launch.
//!
//! The report separates identity (module hash, entry, geometry, argument
//! widths, allocation windows) from bytes. Identity differences are expected
//! between two runtimes — Ember and Flare do not share a cubin — while a byte
//! difference is the answer the capture exists to produce.
//!
//! Bytes are compared per allocation, not per argument: an interior pointer's
//! argument slice starts at the pointer, so only the allocation row can show a
//! difference in the bytes below it, and N arguments into one buffer produce
//! one allocation row instead of N copies.

use anyhow::{bail, Result};
use serde::Serialize;

use crate::record::{first_diff, first_diff_serial, Loaded, PointerRecord, Record};

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct ByteDiff {
    pub equal: bool,
    pub a_len: usize,
    pub b_len: usize,
    /// First offset that differs, or the shorter length when one side ends.
    pub first: Option<usize>,
}

impl ByteDiff {
    fn of(a: &[u8], b: &[u8]) -> Self {
        let first = first_diff(a, b);
        Self {
            equal: first.is_none(),
            a_len: a.len(),
            b_len: b.len(),
            first,
        }
    }

    fn of_serial(a: &[u8], b: &[u8]) -> Self {
        let first = first_diff_serial(a, b);
        Self {
            equal: first.is_none(),
            a_len: a.len(),
            b_len: b.len(),
            first,
        }
    }
}

/// Derive a pointer argument's window `ByteDiff` in O(1) from its parent
/// allocation's `ByteDiff` whenever both sides name the same aligned window and
/// the parent allocation has no earlier difference below the interior pointer.
fn pointer_window_diff(
    pa: &PointerRecord,
    pb: &PointerRecord,
    arg_a: Option<&[u8]>,
    arg_b: Option<&[u8]>,
    parent_diff: Option<&ByteDiff>,
) -> ByteDiff {
    if pa.allocation == pb.allocation && pa.offset == pb.offset && pa.extent == pb.extent {
        if let (Some(sa), Some(sb), Some(parent)) = (arg_a, arg_b, parent_diff) {
            let start = pa.offset as usize;
            let stop = start.saturating_add(sa.len());
            if sa.len() == sb.len() {
                if parent.equal {
                    return ByteDiff {
                        equal: true,
                        a_len: sa.len(),
                        b_len: sb.len(),
                        first: None,
                    };
                }
                if let Some(first) = parent.first {
                    if first >= stop {
                        return ByteDiff {
                            equal: true,
                            a_len: sa.len(),
                            b_len: sb.len(),
                            first: None,
                        };
                    }
                    if first >= start {
                        return ByteDiff {
                            equal: false,
                            a_len: sa.len(),
                            b_len: sb.len(),
                            first: Some(first - start),
                        };
                    }
                }
            }
        }
    }
    ByteDiff::of(arg_a.unwrap_or(&[]), arg_b.unwrap_or(&[]))
}

/// One allocation row: one sidecar pair per record.
#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct AllocationDiff {
    pub index: usize,
    /// `a`'s name, or `b`'s when only the right record has the allocation.
    pub name: String,
    pub device: Option<i32>,
    pub captured: Option<u64>,
    pub input: Option<ByteDiff>,
    pub output: Option<ByteDiff>,
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct ArgDiff {
    pub index: usize,
    /// `scalar`, `pointer`, or `missing`.
    pub kind: String,
    pub width: u32,
    /// For a pointer: recorded device, extent and allocation index.
    pub device: Option<i32>,
    pub extent: Option<u64>,
    pub allocation: Option<usize>,
    /// Input bytes: the argument's own value for a scalar, the pointer window
    /// for a pointer.
    pub input: Option<ByteDiff>,
    /// Output bytes: the pointer window after the launch; absent for a scalar.
    pub output: Option<ByteDiff>,
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct DiffReport {
    pub identity_differences: Vec<String>,
    pub allocations: Vec<AllocationDiff>,
    pub args: Vec<ArgDiff>,
    /// True only when identity and every compared byte agree.
    pub same: bool,
    /// True when every input and output image agrees, even if identity differs.
    pub bytes_same: bool,
}

fn field(name: &str, a: impl std::fmt::Display, b: impl std::fmt::Display) -> Option<String> {
    let (a, b) = (a.to_string(), b.to_string());
    (a != b).then(|| format!("{name}: {a} / {b}"))
}

fn identity(a: &Record, b: &Record) -> Vec<String> {
    let mut out = Vec::new();
    out.extend(field("graph", &a.graph, &b.graph));
    out.extend(field("node.ordinal", a.node.ordinal, b.node.ordinal));
    out.extend(field("node.catalog", a.node.catalog, b.node.catalog));
    out.extend(field("node.module", &a.node.module, &b.node.module));
    out.extend(field(
        "node.module_sha256",
        a.node.module_sha256.as_deref().unwrap_or("-"),
        b.node.module_sha256.as_deref().unwrap_or("-"),
    ));
    out.extend(field("node.function", &a.node.function, &b.node.function));
    out.extend(field("node.entry", &a.node.entry, &b.node.entry));
    out.extend(field(
        "node.grid",
        format!("{:?}", a.node.grid),
        format!("{:?}", b.node.grid),
    ));
    out.extend(field(
        "node.block",
        format!("{:?}", a.node.block),
        format!("{:?}", b.node.block),
    ));
    out.extend(field("node.shared", a.node.shared, b.node.shared));
    out.extend(field("arg.count", a.args.len(), b.args.len()));
    out.extend(field(
        "allocation.count",
        a.allocations.len(),
        b.allocations.len(),
    ));
    for index in 0..a.allocations.len().max(b.allocations.len()) {
        for (which, record) in [("a", a), ("b", b)] {
            let Some(allocation) = record.allocations.get(index) else {
                out.push(format!("allocation.{index}: missing in {which}"));
                continue;
            };
            let other = if which == "a" { b } else { a };
            if let Some(theirs) = other.allocations.get(index) {
                out.extend(field(
                    &format!("allocation.{index}.captured"),
                    allocation.captured,
                    theirs.captured,
                ));
                out.extend(field(
                    &format!("allocation.{index}.device"),
                    allocation.device,
                    theirs.device,
                ));
                out.extend(field(
                    &format!("allocation.{index}.name"),
                    &allocation.name,
                    &theirs.name,
                ));
                out.extend(field(
                    &format!("allocation.{index}.size_known"),
                    allocation.size_known,
                    theirs.size_known,
                ));
            }
        }
    }
    for index in 0..a.args.len().max(b.args.len()) {
        let (left, right) = (a.args.get(index), b.args.get(index));
        if let (Some(left), Some(right)) = (left, right) {
            if let (Some(pa), Some(pb)) = (&left.pointer, &right.pointer) {
                out.extend(field(&format!("arg.{index}.device"), pa.device, pb.device));
                out.extend(field(&format!("arg.{index}.extent"), pa.extent, pb.extent));
                out.extend(field(
                    &format!("arg.{index}.allocation"),
                    pa.allocation,
                    pb.allocation,
                ));
            }
        }
    }
    out.dedup();
    out
}

/// Compare two records. Argument indexes are aligned by position; a record
/// that skips an index is refused rather than silently shifted.
pub fn diff(a: &Loaded, b: &Loaded) -> Result<DiffReport> {
    for (which, record) in [("a", a), ("b", b)] {
        for (position, arg) in record.record.args.iter().enumerate() {
            if arg.index != position {
                bail!(
                    "record {which}: argument {position} declares index {}; diff needs a dense block",
                    arg.index
                );
            }
        }
    }
    let identity_differences = identity(&a.record, &b.record);
    let common_allocs = a.record.allocations.len().min(b.record.allocations.len());
    let total_alloc_jobs = common_allocs * 2;
    let total_alloc_bytes: usize = (0..common_allocs)
        .map(|i| {
            a.allocation_before(i)
                .unwrap_or(&[])
                .len()
                .min(b.allocation_before(i).unwrap_or(&[]).len())
                + a.allocation_after(i)
                    .unwrap_or(&[])
                    .len()
                    .min(b.allocation_after(i).unwrap_or(&[]).len())
        })
        .sum();
    let alloc_workers = if total_alloc_jobs >= 2 && total_alloc_bytes >= 256 * 1024 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(total_alloc_jobs)
    } else {
        1
    };
    let alloc_diffs: Vec<ByteDiff> = if alloc_workers <= 1 {
        let mut out = Vec::with_capacity(total_alloc_jobs);
        for index in 0..common_allocs {
            out.push(ByteDiff::of(
                a.allocation_before(index).unwrap_or(&[]),
                b.allocation_before(index).unwrap_or(&[]),
            ));
            out.push(ByteDiff::of(
                a.allocation_after(index).unwrap_or(&[]),
                b.allocation_after(index).unwrap_or(&[]),
            ));
        }
        out
    } else {
        let per_worker = total_alloc_jobs.div_ceil(alloc_workers);
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(alloc_workers);
            for w in 0..alloc_workers {
                let lo = w * per_worker;
                if lo >= total_alloc_jobs {
                    break;
                }
                let hi = (lo + per_worker).min(total_alloc_jobs);
                handles.push(scope.spawn(move || {
                    let mut out = Vec::with_capacity(hi - lo);
                    for job in lo..hi {
                        let index = job / 2;
                        let bd = if job.is_multiple_of(2) {
                            ByteDiff::of_serial(
                                a.allocation_before(index).unwrap_or(&[]),
                                b.allocation_before(index).unwrap_or(&[]),
                            )
                        } else {
                            ByteDiff::of_serial(
                                a.allocation_after(index).unwrap_or(&[]),
                                b.allocation_after(index).unwrap_or(&[]),
                            )
                        };
                        out.push(bd);
                    }
                    out
                }));
            }
            let mut all = Vec::with_capacity(total_alloc_jobs);
            for h in handles {
                all.extend(h.join().expect("allocation diff worker panicked"));
            }
            all
        })
    };

    let mut allocations =
        Vec::with_capacity(a.record.allocations.len().max(b.record.allocations.len()));
    let mut bytes_same = true;
    let mut alloc_diff_iter = alloc_diffs.into_iter();
    for index in 0..a.record.allocations.len().max(b.record.allocations.len()) {
        let left = a.record.allocations.get(index);
        let right = b.record.allocations.get(index);
        let (Some(left), Some(_right)) = (left, right) else {
            let present = left.or(right).expect("one side");
            allocations.push(AllocationDiff {
                index,
                name: present.name.clone(),
                device: Some(present.device),
                captured: Some(present.captured),
                input: Some(ByteDiff {
                    equal: false,
                    a_len: left.map_or(0, |_| present.captured as usize),
                    b_len: right.map_or(0, |_| present.captured as usize),
                    first: Some(0),
                }),
                output: None,
            });
            bytes_same = false;
            continue;
        };
        let input = alloc_diff_iter.next().expect("allocation input diff");
        let output = alloc_diff_iter.next().expect("allocation output diff");
        if !input.equal || !output.equal {
            bytes_same = false;
        }
        allocations.push(AllocationDiff {
            index,
            name: left.name.clone(),
            device: Some(left.device),
            captured: Some(left.captured),
            input: Some(input),
            output: Some(output),
        });
    }
    let mut args = Vec::with_capacity(a.record.args.len().max(b.record.args.len()));
    for index in 0..a.record.args.len().max(b.record.args.len()) {
        let left = a.record.args.get(index);
        let right = b.record.args.get(index);
        let (Some(left), Some(right)) = (left, right) else {
            let present = left.or(right).expect("one side");
            args.push(ArgDiff {
                index,
                kind: "missing".into(),
                width: present.width,
                device: present.pointer.as_ref().map(|p| p.device),
                extent: present.pointer.as_ref().map(|p| p.extent),
                allocation: present.pointer.as_ref().map(|p| p.allocation),
                input: Some(ByteDiff {
                    equal: false,
                    a_len: left.map_or(0, |_| present.width as usize),
                    b_len: right.map_or(0, |_| present.width as usize),
                    first: Some(0),
                }),
                output: None,
            });
            bytes_same = false;
            continue;
        };
        let kind = match (&left.pointer, &right.pointer) {
            (Some(_), Some(_)) => "pointer",
            (None, None) => "scalar",
            _ => "different-kind",
        };
        let mut input = None;
        let mut output = None;
        match (left.pointer.as_ref(), right.pointer.as_ref()) {
            (Some(pa), Some(pb)) => {
                if pa.device != pb.device
                    || pa.extent != pb.extent
                    || pa.allocation != pb.allocation
                {
                    bytes_same = false;
                }
                let parent_alloc =
                    (pa.allocation < common_allocs).then(|| &allocations[pa.allocation]);
                input = Some(pointer_window_diff(
                    pa,
                    pb,
                    a.before_of(index),
                    b.before_of(index),
                    parent_alloc.and_then(|al| al.input.as_ref()),
                ));
                output = Some(pointer_window_diff(
                    pa,
                    pb,
                    a.after_of(index),
                    b.after_of(index),
                    parent_alloc.and_then(|al| al.output.as_ref()),
                ));
            }
            (None, None) => {
                let av = hex::decode(&left.bytes).unwrap_or_default();
                let bv = hex::decode(&right.bytes).unwrap_or_default();
                input = Some(ByteDiff::of(&av, &bv));
            }
            _ => {}
        }
        if input.as_ref().is_some_and(|d| !d.equal)
            || output.as_ref().is_some_and(|d| !d.equal)
            || kind == "different-kind"
        {
            bytes_same = false;
        }
        args.push(ArgDiff {
            index,
            kind: kind.into(),
            width: left.width.max(right.width),
            device: left
                .pointer
                .as_ref()
                .or(right.pointer.as_ref())
                .map(|p| p.device),
            extent: left
                .pointer
                .as_ref()
                .or(right.pointer.as_ref())
                .map(|p| p.extent),
            allocation: left
                .pointer
                .as_ref()
                .or(right.pointer.as_ref())
                .map(|p| p.allocation),
            input,
            output,
        });
    }
    let same = identity_differences.is_empty() && bytes_same;
    Ok(DiffReport {
        identity_differences,
        allocations,
        args,
        same,
        bytes_same,
    })
}

impl DiffReport {
    pub fn render(&self) -> String {
        let mut out = String::new();
        out.push_str(if self.same {
            "diff: identical\n"
        } else if self.bytes_same {
            "diff: same bytes, different identity\n"
        } else {
            "diff: different\n"
        });
        if !self.identity_differences.is_empty() {
            out.push_str("identity:\n");
            for line in &self.identity_differences {
                out.push_str(&format!("  {line}\n"));
            }
        }
        for allocation in &self.allocations {
            out.push_str(&format!(
                "allocation {} {} (device {}, {} B captured)\n",
                allocation.index,
                allocation.name,
                allocation.device.unwrap_or(-1),
                allocation.captured.unwrap_or(0)
            ));
            for (name, diff) in [("input", &allocation.input), ("output", &allocation.output)] {
                let Some(diff) = diff else {
                    continue;
                };
                if diff.equal {
                    out.push_str(&format!("  {name}  SAME ({} B)\n", diff.a_len));
                } else {
                    out.push_str(&format!(
                        "  {name}  DIFF first +{} (a={} B, b={} B)\n",
                        diff.first.unwrap_or(0),
                        diff.a_len,
                        diff.b_len
                    ));
                }
            }
        }
        for arg in &self.args {
            out.push_str(&format!("arg {} {} {} B", arg.index, arg.kind, arg.width));
            if let Some(device) = arg.device {
                out.push_str(&format!(", device {device}"));
            }
            if let Some(extent) = arg.extent {
                out.push_str(&format!(", extent {extent}"));
            }
            out.push('\n');
            for (name, diff) in [("input", &arg.input), ("output", &arg.output)] {
                let Some(diff) = diff else {
                    continue;
                };
                if diff.equal {
                    out.push_str(&format!("  {name}  SAME ({} B)\n", diff.a_len));
                } else {
                    out.push_str(&format!(
                        "  {name}  DIFF first +{} (a={} B, b={} B)\n",
                        diff.first.unwrap_or(0),
                        diff.a_len,
                        diff.b_len
                    ));
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::record::{
        AllocationRecord, ArgRecord, NodeRef, PackageRef, PointerRecord, RangeRecord, FORMAT,
    };

    fn loaded(before: &[u8], after: &[u8], scalar: u32) -> Loaded {
        let allocation = AllocationRecord {
            index: 0,
            device: 0,
            base: 0x1000,
            size: before.len() as u64,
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
            before_sha256: crate::sha256_hex(before),
            after: "bytes/alloc000.after.bin".into(),
            after_sha256: crate::sha256_hex(after),
        };
        Loaded {
            record: Record {
                format: FORMAT.into(),
                created_unix: 0,
                graph: "decode8".into(),
                occurrence: 0,
                launch_index: 0,
                device: 0,
                package: PackageRef {
                    path: "/tmp/p".into(),
                    package_id: "0".into(),
                    format: 6,
                    rank: 0,
                },
                node: NodeRef {
                    ordinal: 1,
                    catalog: 1,
                    module: "m".into(),
                    module_sha256: Some("aa".into()),
                    function: "f".into(),
                    entry: "f".into(),
                    grid: [1, 1, 1],
                    block: [1, 1, 1],
                    shared: 0,
                },
                allocations: vec![allocation],
                args: vec![
                    ArgRecord {
                        index: 0,
                        width: 8,
                        bytes: hex::encode(0x1000u64.to_le_bytes()),
                        pointer: Some(PointerRecord {
                            value: 0x1000,
                            device: 0,
                            allocation: 0,
                            offset: 0,
                            extent: before.len() as u64,
                        }),
                    },
                    ArgRecord {
                        index: 1,
                        width: 4,
                        bytes: hex::encode(scalar.to_le_bytes()),
                        pointer: None,
                    },
                ],
            },
            before: vec![before.to_vec()],
            after: vec![after.to_vec()],
        }
    }

    #[test]
    fn identical_records_report_no_difference() {
        let a = loaded(&[1, 2, 3], &[4, 5], 7);
        let b = loaded(&[1, 2, 3], &[4, 5], 7);
        let report = diff(&a, &b).unwrap();
        assert!(report.same);
        assert!(report.render().contains("identical"));
    }

    #[test]
    fn input_and_output_differences_are_named_per_argument_and_allocation() {
        let a = loaded(&[1, 2, 3], &[4, 5, 6], 7);
        let b = loaded(&[1, 9, 3], &[4, 6, 6], 7);
        let report = diff(&a, &b).unwrap();
        assert!(!report.bytes_same);
        assert_eq!(report.allocations[0].input.as_ref().unwrap().first, Some(1));
        assert_eq!(
            report.allocations[0].output.as_ref().unwrap().first,
            Some(1)
        );
        assert_eq!(report.args[0].output.as_ref().unwrap().first, Some(1));
        let text = report.render();
        assert!(text.contains("input  DIFF first +1"), "{text}");
        assert!(text.contains("output  DIFF first +1"), "{text}");
    }

    #[test]
    fn a_scalar_difference_is_an_input_difference() {
        let a = loaded(&[1], &[1], 7);
        let b = loaded(&[1], &[1], 8);
        let report = diff(&a, &b).unwrap();
        assert!(!report.bytes_same);
        assert_eq!(report.args[1].kind, "scalar");
        assert_eq!(report.args[1].input.as_ref().unwrap().first, Some(0));
        assert!(report.args[1].output.is_none());
    }

    #[test]
    fn a_difference_below_an_interior_pointer_is_visible_in_the_allocation_row() {
        let mut a = loaded(&[1, 2, 3, 4], &[0, 0, 0, 0], 7);
        let mut b = a.clone();
        a.record.args[0].pointer.as_mut().unwrap().offset = 2;
        a.record.args[0].pointer.as_mut().unwrap().extent = 2;
        b.record.args[0].pointer.as_mut().unwrap().offset = 2;
        b.record.args[0].pointer.as_mut().unwrap().extent = 2;
        b.before[0][0] = 9;
        let report = diff(&a, &b).unwrap();
        assert!(!report.bytes_same);
        // The argument window starts at the pointer and is identical.
        assert!(report.args[0].input.as_ref().unwrap().equal);
        // The allocation row names the byte below it.
        assert_eq!(report.allocations[0].input.as_ref().unwrap().first, Some(0));
    }

    #[test]
    fn parallel_diff_and_pointer_short_circuit_match_direct_byte_scan() {
        // Three 256 KiB allocations (> 256 KiB parallel allocation threshold)
        // covering all pointer_window_diff branches: identical parent, diff
        // after window, diff inside window, diff below interior pointer, and
        // mismatched offset/extent.
        let alloc_sz = 256 * 1024usize;
        let mut allocs = Vec::new();
        let mut befores = Vec::new();
        let mut afters = Vec::new();
        for i in 0..3usize {
            let b: Vec<u8> = (0..alloc_sz)
                .map(|j| ((j.wrapping_mul(29) ^ (i * 41)) & 0xff) as u8)
                .collect();
            let a: Vec<u8> = (0..alloc_sz)
                .map(|j| ((j.wrapping_mul(13) ^ (i * 73)) & 0xff) as u8)
                .collect();
            allocs.push(AllocationRecord {
                index: i,
                device: 0,
                base: 0x1_0000_0000 + (i as u64) * 0x0010_0000,
                size: alloc_sz as u64,
                size_known: true,
                name: format!("a{i}"),
                memory: "device".into(),
                captured: alloc_sz as u64,
                ranges: vec![RangeRecord {
                    offset: 0,
                    length: alloc_sz as u64,
                }],
                unmapped: Vec::new(),
                before: format!("bytes/alloc{i:03}.before.bin"),
                before_sha256: crate::sha256_hex(&b),
                after: format!("bytes/alloc{i:03}.after.bin"),
                after_sha256: crate::sha256_hex(&a),
            });
            befores.push(b);
            afters.push(a);
        }
        let mk_ptr = |idx: usize, alloc: usize, off: u64, ext: u64| ArgRecord {
            index: idx,
            width: 8,
            bytes: hex::encode((allocs[alloc].base + off).to_le_bytes()),
            pointer: Some(PointerRecord {
                value: allocs[alloc].base + off,
                device: 0,
                allocation: alloc,
                offset: off,
                extent: ext,
            }),
        };
        let args = vec![
            mk_ptr(0, 0, 0, alloc_sz as u64), // identical parent
            mk_ptr(1, 1, 1024, 4096),         // diff after window (at 8000)
            mk_ptr(2, 1, 4096, 8192),         // diff inside window (at 8000 -> +3904)
            mk_ptr(3, 2, 4096, 8192),         // diff below interior pointer (at 128), window clean
            mk_ptr(4, 2, 4096, 16384),        // diff below (128) AND inside (12_000 -> +7904)
        ];
        let a = Loaded {
            record: Record {
                format: FORMAT.into(),
                created_unix: 0,
                graph: "g".into(),
                occurrence: 0,
                launch_index: 0,
                device: 0,
                package: PackageRef {
                    path: "p".into(),
                    package_id: "0".into(),
                    format: 6,
                    rank: 0,
                },
                node: NodeRef {
                    ordinal: 0,
                    catalog: 0,
                    module: "m".into(),
                    module_sha256: None,
                    function: "f".into(),
                    entry: "f".into(),
                    grid: [1, 1, 1],
                    block: [1, 1, 1],
                    shared: 0,
                },
                allocations: allocs,
                args,
            },
            before: befores,
            after: afters,
        };
        let mut b = a.clone();
        b.before[1][8000] ^= 0xff;
        b.after[1][8000] ^= 0xff;
        b.before[2][128] ^= 0xff;
        b.after[2][128] ^= 0xff;
        b.after[2][12_000] ^= 0xff;

        let report = diff(&a, &b).unwrap();
        assert!(!report.bytes_same);
        for (idx, arg_diff) in report.args.iter().enumerate() {
            let want_in = ByteDiff::of_serial(
                a.before_of(idx).unwrap_or(&[]),
                b.before_of(idx).unwrap_or(&[]),
            );
            let want_out = ByteDiff::of_serial(
                a.after_of(idx).unwrap_or(&[]),
                b.after_of(idx).unwrap_or(&[]),
            );
            assert_eq!(arg_diff.input.as_ref(), Some(&want_in), "arg {idx} input");
            assert_eq!(
                arg_diff.output.as_ref(),
                Some(&want_out),
                "arg {idx} output"
            );
        }
        assert!(report.args[0].input.as_ref().unwrap().equal);
        assert!(report.args[1].input.as_ref().unwrap().equal);
        assert_eq!(report.args[2].input.as_ref().unwrap().first, Some(3904));
        assert!(report.args[3].input.as_ref().unwrap().equal);
        assert_eq!(report.args[4].output.as_ref().unwrap().first, Some(7904));
    }
}
