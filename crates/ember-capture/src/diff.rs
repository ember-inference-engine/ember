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

use crate::record::{first_diff, Loaded, Record};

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
    let mut allocations = Vec::new();
    let mut bytes_same = true;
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
        let input = ByteDiff::of(
            a.allocation_before(index).unwrap_or(&[]),
            b.allocation_before(index).unwrap_or(&[]),
        );
        let output = ByteDiff::of(
            a.allocation_after(index).unwrap_or(&[]),
            b.allocation_after(index).unwrap_or(&[]),
        );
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
    let mut args = Vec::new();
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
                input = Some(ByteDiff::of(
                    a.before_of(index).unwrap_or(&[]),
                    b.before_of(index).unwrap_or(&[]),
                ));
                output = Some(ByteDiff::of(
                    a.after_of(index).unwrap_or(&[]),
                    b.after_of(index).unwrap_or(&[]),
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
}
