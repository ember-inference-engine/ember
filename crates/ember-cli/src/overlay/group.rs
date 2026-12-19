//! The multi-source (N-to-1) half of the overlay planner.
//!
//! A fusion removes source nodes, so it is allowed only when the planner can
//! prove the contraction keeps every dependency and every device write the
//! signed graph relied on:
//!
//! * the sources form a chain in the original graph (the caller checks the
//!   direct links), and no path through outside nodes joins two sources;
//! * every source carries the same captured launch-attribute set and the same
//!   function attributes, so one replacement node can inherit them without
//!   dropping or guessing a value;
//! * every source's pinned ABI declares its device writes (`outputs`). Each
//!   non-dead write pointer must be passed to the fused launch, either by a
//!   binding covering the same pointer word or by another source that declares
//!   and binds the identical pointer value (a shared write). A dead write is
//!   accepted only when no other binding materializes it and no surviving
//!   kernel argument contains that pointer value.
//!
//! The producer contract is an author attestation tied to the source body and
//! entry: opaque SASS effects cannot be recovered from graph bytes. The graph
//! still supplies the contradictions (unbound writes, written pointers that
//! survive in other kernel arguments, dependency cycles), and those always
//! refuse.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use anyhow::{anyhow, bail, Result};
use ember_core::graph::{Graph, Node, Record, Slot};

use super::{Binding, Bindings, Source};

/// One validated dead write, kept until every other edit has been prepared so
/// the caller can scan their bound bytes for the same pointer value.
#[derive(Debug, Clone)]
pub(super) struct DeadOutput {
    pub(super) slot: usize,
    pub(super) arg: usize,
    pub(super) offset: usize,
    pub(super) value: [u8; 8],
}

#[derive(Debug, Clone, Copy)]
struct Read {
    source: usize,
    arg: usize,
    offset: usize,
    len: usize,
}

#[cfg(test)]
impl Read {
    fn covers(&self, source: usize, arg: usize, offset: usize) -> bool {
        self.source == source
            && self.arg == arg
            && offset >= self.offset
            && offset.checked_add(8).is_some_and(|end| {
                self.offset
                    .checked_add(self.len)
                    .is_some_and(|read_end| end <= read_end)
            })
    }
}

/// Merge the captured launch-attribute sets of a fusion's sources.
///
/// The driver consumes each 64-byte value verbatim, so equality is exact and
/// order-insensitive: the same ids must be present in every source with the
/// same bytes. There is deliberately no padding/default normalization; a
/// value the planner cannot compare byte-for-byte is not one it can prove
/// equal.
pub(super) fn fusion_slots(nodes: &[Node], slots: &[usize]) -> Result<Vec<Slot>> {
    let baseline = slot_map(&nodes[0], slots[0])?;
    for (position, node) in nodes.iter().enumerate().skip(1) {
        let candidate = slot_map(node, slots[position])?;
        if candidate == baseline {
            continue;
        }
        for (id, value) in &baseline {
            match candidate.get(id) {
                None => bail!(
                    "overlay fusion source node {} is missing captured launch attribute {id} \
                     carried by source node {}; a fused node cannot drop an attribute",
                    slots[position],
                    slots[0]
                ),
                Some(other) if other != value => bail!(
                    "overlay fusion captured launch attribute {id} differs between source nodes \
                     {} and {}: {} vs {}; a fused node can inherit only one value",
                    slots[0],
                    slots[position],
                    hex::encode(*value),
                    hex::encode(*other)
                ),
                Some(_) => {}
            }
        }
        for id in candidate.keys() {
            if !baseline.contains_key(id) {
                bail!(
                    "overlay fusion source node {} carries captured launch attribute {id} that \
                     source node {} does not; a fused node cannot invent an attribute",
                    slots[position],
                    slots[0]
                );
            }
        }
        unreachable!("a differing slot map has at least one differing id");
    }
    Ok(baseline
        .into_iter()
        .map(|(index, blob)| Slot {
            index,
            blob: blob.to_vec(),
        })
        .collect())
}

fn slot_map(node: &Node, slot: usize) -> Result<BTreeMap<u64, &[u8]>> {
    let mut map = BTreeMap::new();
    for attribute in &node.slots {
        match attribute.index {
            7 | 12 => bail!(
                "overlay fusion source node {slot} inherits captured launch attribute {} which \
                 names an event handle the overlay cannot bind",
                attribute.index
            ),
            15 => bail!(
                "overlay fusion source node {slot} inherits captured launch attribute 15 which \
                 is not a CUDA 13.4 launch attribute"
            ),
            0..=14 | 16 | 17 | 18 => {}
            other => bail!(
                "overlay fusion source node {slot} inherits unknown captured launch attribute \
                 {other}"
            ),
        }
        if attribute.blob.is_empty() || attribute.blob.len() > 64 {
            bail!(
                "overlay fusion source node {slot} launch attribute {} carries {} B (expected \
                 1..=64)",
                attribute.index,
                attribute.blob.len()
            );
        }
        if map
            .insert(attribute.index, attribute.blob.as_slice())
            .is_some()
        {
            bail!(
                "overlay fusion source node {slot} repeats captured launch attribute {}; \
                 refusing to collapse a duplicate id",
                attribute.index
            );
        }
    }
    Ok(map)
}

/// Validate one fusion's producer write contract and return the writes the
/// operator declared dead. `sources` are the manifest entries in source-list
/// order; `nodes` are their executable nodes in the same order.
pub(super) fn check_outputs(
    index: usize,
    sources: &[Source],
    nodes: &[Node],
    bindings: &Bindings,
    arg_sizes: &[u32],
) -> Result<Vec<DeadOutput>> {
    // A swap removes no node, so it has no lifetime to prove. Keep accepting
    // the field (an emitter may populate it uniformly) but do not invent a
    // materialization requirement for a single source.
    let fuse = sources.len() > 1;
    let reads = binding_reads(bindings, arg_sizes);
    let mut declared: Vec<(usize, usize, usize, [u8; 8], bool)> = Vec::new();

    for (position, source) in sources.iter().enumerate() {
        let Some(outputs) = &source.outputs else {
            if fuse {
                bail!(
                    "overlay edit {index}: fusion source node {} is missing the producer \
                     `outputs` contract; declare every write region (an explicit [] is a \
                     no-write kernel)",
                    source.node
                );
            }
            continue;
        };
        let node = &nodes[position];
        let mut regions_by_arg: std::collections::HashMap<usize, BTreeMap<usize, usize>> =
            std::collections::HashMap::new();
        for output in outputs {
            let Some(argument) = node.args.get(output.arg) else {
                bail!(
                    "overlay edit {index}: fusion source node {} declares a write at argument \
                     {}, but that node carries {} argument(s)",
                    source.node,
                    output.arg,
                    node.args.len()
                );
            };
            let end = output.offset.checked_add(8).ok_or_else(|| {
                anyhow!(
                    "overlay edit {index}: source node {} write offset {} + 8 B overflows",
                    source.node,
                    output.offset
                )
            })?;
            if end > argument.len() {
                bail!(
                    "overlay edit {index}: fusion source node {} declares an 8-byte write at \
                     argument {} offset {}, past that {} B argument",
                    source.node,
                    output.arg,
                    output.offset,
                    argument.len()
                );
            }
            let arg_regions = regions_by_arg.entry(output.arg).or_default();
            let overlaps_prev = arg_regions
                .range(..=output.offset)
                .next_back()
                .is_some_and(|(_, &prev_end)| output.offset < prev_end);
            let overlaps_next = arg_regions
                .range(output.offset..)
                .next()
                .is_some_and(|(&next_start, _)| next_start < end);
            if overlaps_prev || overlaps_next {
                bail!(
                    "overlay edit {index}: fusion source node {} declares overlapping write \
                     regions in argument {} (offset {})",
                    source.node,
                    output.arg,
                    output.offset
                );
            }
            arg_regions.insert(output.offset, end);
            let value: [u8; 8] = argument[output.offset..end]
                .try_into()
                .expect("an eight-byte window");
            declared.push((position, output.arg, output.offset, value, output.dead));
        }
    }

    if !fuse {
        return Ok(Vec::new());
    }

    // Index reads by `(source, arg)` as sorted `(start, prefix_max_end)` spans
    // so checking whether any single binding read covers `[offset, offset + 8)`
    // runs in O(log R_sa) without merging disjoint adjacent reads.
    let mut reads_by_sa: std::collections::HashMap<(usize, usize), Vec<(usize, usize)>> =
        std::collections::HashMap::new();
    for read in &reads {
        if let Some(read_end) = read.offset.checked_add(read.len) {
            reads_by_sa
                .entry((read.source, read.arg))
                .or_default()
                .push((read.offset, read_end));
        }
    }
    for spans in reads_by_sa.values_mut() {
        spans.sort_unstable_by_key(|&(start, _)| start);
        let mut max_end = 0usize;
        for span in spans.iter_mut() {
            max_end = max_end.max(span.1);
            span.1 = max_end;
        }
    }
    let is_directly_read = |position: usize, arg: usize, offset: usize| -> bool {
        let Some(end) = offset.checked_add(8) else {
            return false;
        };
        let Some(spans) = reads_by_sa.get(&(position, arg)) else {
            return false;
        };
        let idx = spans.partition_point(|&(start, _)| start <= offset);
        idx > 0 && spans[idx - 1].1 >= end
    };

    // Pass 1: compute direct coverage for every declared write once and index
    // which source position(s) materialize each non-dead pointer value:
    // `Some(pos)` = only `pos`, `None` = two or more distinct source positions.
    let mut direct_flags = Vec::with_capacity(declared.len());
    let mut materialized_by_value: std::collections::HashMap<[u8; 8], Option<usize>> =
        std::collections::HashMap::new();
    for &(position, arg, offset, value, dead) in &declared {
        let direct = is_directly_read(position, arg, offset);
        direct_flags.push(direct);
        if !dead && direct {
            materialized_by_value
                .entry(value)
                .and_modify(|owner| {
                    if *owner != Some(position) {
                        *owner = None;
                    }
                })
                .or_insert(Some(position));
        }
    }

    // A shared write is materialized when another source's declared,
    // non-dead write has the same pointer value and that declaration's own
    // binding passes the pointer bytes to the fused launch. Matching declared
    // writes (rather than arbitrary equal bytes) keeps a coincidental scalar
    // or literal from posing as a pointer.
    let mut dead_outputs = Vec::new();
    for (&(position, arg, offset, value, dead), direct) in declared.iter().zip(direct_flags) {
        let source = &sources[position];
        let shared = materialized_by_value
            .get(&value)
            .is_some_and(|owner| owner.is_none_or(|other| other != position));
        if dead {
            if direct || shared {
                bail!(
                    "overlay edit {index}: source node {} declares its write at argument {} \
                     offset {} (pointer {}) dead, but a binding materializes that pointer; a \
                     dead write must not be passed to the fused launch",
                    source.node,
                    arg,
                    offset,
                    hex::encode(value)
                );
            }
            dead_outputs.push(DeadOutput {
                slot: source.node,
                arg,
                offset,
                value,
            });
        } else if !direct && !shared {
            bail!(
                "overlay edit {index}: source node {} write at argument {} offset {} (pointer \
                 {}) is not materialized; bind that pointer (or an identical declared write from \
                 another source) into the fused launch, or declare it dead only if it has no \
                 surviving use",
                source.node,
                arg,
                offset,
                hex::encode(value)
            );
        }
    }
    Ok(dead_outputs)
}

fn binding_reads(bindings: &Bindings, arg_sizes: &[u32]) -> Vec<Read> {
    let Bindings::Explicit(entries) = bindings else {
        return Vec::new();
    };
    entries
        .iter()
        .enumerate()
        .filter_map(|(position, binding)| match binding {
            Binding::Copy { node, arg } => Some(Read {
                source: *node,
                arg: *arg,
                offset: 0,
                len: arg_sizes[position] as usize,
            }),
            Binding::Slice { node, arg, offset } => Some(Read {
                source: *node,
                arg: *arg,
                offset: usize::try_from(*offset).ok()?,
                len: arg_sizes[position] as usize,
            }),
            Binding::Literal { .. } => None,
        })
        .collect()
}

/// Whether the graph carries the emitter's SHADOW meta at non-edge slot 2 or
/// later. The builder lowers that record to an implicit `record 0 -> record 1`
/// dependency beside the signed edges; a contraction that removes or renumbers
/// either of the first two slots would silently change a dependency that is not
/// in `Graph::edges`.
pub(super) fn has_shadow_meta(graph: &Graph) -> bool {
    let mut slot = 0usize;
    for record in &graph.records {
        if matches!(record, Record::Edge(_)) {
            continue;
        }
        let ordinal = slot;
        slot += 1;
        if ordinal >= 2 {
            if let Record::Meta(bytes) = record {
                if bytes.as_slice() == Graph::SHADOW {
                    return true;
                }
            }
        }
    }
    false
}

/// Return the first `(argument, offset)` in `args` whose bytes contain the
/// exact pointer value. Every byte offset is searched; a pointer may live at a
/// descriptor field that is not 8-byte aligned.
pub(super) fn find_pointer(args: &[Vec<u8>], value: &[u8; 8]) -> Option<(usize, usize)> {
    for (arg, bytes) in args.iter().enumerate() {
        if bytes.len() < 8 {
            continue;
        }
        if let Some(offset) = bytes
            .windows(8)
            .position(|window| window == value.as_slice())
        {
            return Some((arg, offset));
        }
    }
    None
}

/// A concrete path through outside nodes from `from` to `to`. Edges whose two
/// endpoints are both sources of the fusion under test are removed by the
/// contraction; the returned path is therefore exactly the outside detour
/// that becomes a cycle.
pub(super) fn outside_path(
    graph: &Graph,
    slot_count: usize,
    sources: &BTreeSet<usize>,
    from: usize,
    to: usize,
) -> Option<Vec<usize>> {
    if from == to {
        return Some(vec![from]);
    }
    if from >= slot_count || to >= slot_count {
        return None;
    }
    let mut is_source = vec![false; slot_count];
    for &slot in sources {
        if slot < slot_count {
            is_source[slot] = true;
        }
    }
    let mut adjacency: Vec<Vec<usize>> = vec![Vec::new(); slot_count];
    for edge in graph.edges() {
        let start = edge.from as usize;
        let end = edge.to as usize;
        if start >= slot_count || end >= slot_count {
            continue;
        }
        if is_source[start] && is_source[end] {
            continue;
        }
        adjacency[start].push(end);
    }
    for next in &mut adjacency {
        if next.len() > 1 {
            next.sort_unstable();
            next.dedup();
        }
    }
    let mut previous = vec![usize::MAX; slot_count];
    let mut seen = vec![false; slot_count];
    let mut queue = VecDeque::from([from]);
    seen[from] = true;
    while let Some(node) = queue.pop_front() {
        for &next in &adjacency[node] {
            if seen[next] {
                continue;
            }
            seen[next] = true;
            previous[next] = node;
            if next == to {
                let mut path = vec![to];
                let mut cursor = to;
                while cursor != from {
                    cursor = previous[cursor];
                    path.push(cursor);
                }
                path.reverse();
                return Some(path);
            }
            queue.push_back(next);
        }
    }
    None
}

pub(super) fn path_text(path: &[usize]) -> String {
    path.iter()
        .map(|node| node.to_string())
        .collect::<Vec<_>>()
        .join(" -> ")
}

#[cfg(test)]
mod check_outputs_tests {
    use super::*;
    use crate::overlay::Output;

    #[test]
    fn check_outputs_indexed_materialization_matches_read_covers_oracle() {
        let ptr_a = 0x1000_0000_0000_0001u64.to_le_bytes();
        let ptr_b = 0x2000_0000_0000_0002u64.to_le_bytes();
        let ptr_dead = 0x3000_0000_0000_0003u64.to_le_bytes();

        let make_node = |p0: [u8; 8], p1: [u8; 8]| {
            let mut arg0 = Vec::with_capacity(16);
            arg0.extend_from_slice(&p0);
            arg0.extend_from_slice(&p1);
            Node {
                catalog: 0,
                grid: [1, 1, 1],
                block: [1, 1, 1],
                shared: 0,
                args: vec![arg0],
                slots: Vec::new(),
            }
        };

        // Source 0 directly binds ptr_a; source 1 shares ptr_a and has an unmaterialized dead ptr_dead.
        let sources = vec![
            Source {
                node: 10,
                entry: "s0".into(),
                node_sha256: String::new(),
                outputs: Some(vec![
                    Output {
                        arg: 0,
                        offset: 0,
                        dead: false,
                    },
                    Output {
                        arg: 0,
                        offset: 8,
                        dead: false,
                    },
                ]),
            },
            Source {
                node: 11,
                entry: "s1".into(),
                node_sha256: String::new(),
                outputs: Some(vec![
                    Output {
                        arg: 0,
                        offset: 0,
                        dead: false,
                    },
                    Output {
                        arg: 0,
                        offset: 8,
                        dead: true,
                    },
                ]),
            },
        ];
        let nodes = vec![make_node(ptr_a, ptr_b), make_node(ptr_a, ptr_dead)];
        let bindings = Bindings::Explicit(vec![
            Binding::Slice {
                node: 0,
                arg: 0,
                offset: 0,
            },
            Binding::Slice {
                node: 0,
                arg: 0,
                offset: 8,
            },
        ]);
        let arg_sizes = vec![8, 8];
        let reads = binding_reads(&bindings, &arg_sizes);
        assert!(reads.iter().any(|r| r.covers(0, 0, 0)));
        assert!(!reads.iter().any(|r| r.covers(1, 0, 0)));

        let dead = check_outputs(0, &sources, &nodes, &bindings, &arg_sizes).expect("valid");
        assert_eq!(dead.len(), 1);
        assert_eq!(dead[0].slot, 11);
        assert_eq!(dead[0].value, ptr_dead);

        // Two adjacent 4-byte reads [0, 4) and [4, 8) must NOT coalesce to cover an 8-byte write.
        let split_bindings = Bindings::Explicit(vec![
            Binding::Slice {
                node: 0,
                arg: 0,
                offset: 0,
            },
            Binding::Slice {
                node: 0,
                arg: 0,
                offset: 4,
            },
            Binding::Slice {
                node: 0,
                arg: 0,
                offset: 8,
            },
        ]);
        let split_sizes = vec![4, 4, 8];
        let split_reads = binding_reads(&split_bindings, &split_sizes);
        assert!(!split_reads.iter().any(|r| r.covers(0, 0, 0)));
        let err = check_outputs(0, &sources, &nodes, &split_bindings, &split_sizes)
            .unwrap_err()
            .to_string();
        assert!(err.contains("not materialized"), "{err}");

        // Overlapping write regions on the same argument are refused.
        let mut overlap_sources = sources.clone();
        overlap_sources[0].outputs = Some(vec![
            Output {
                arg: 0,
                offset: 0,
                dead: false,
            },
            Output {
                arg: 0,
                offset: 4,
                dead: false,
            },
        ]);
        let err = check_outputs(0, &overlap_sources, &nodes, &bindings, &arg_sizes)
            .unwrap_err()
            .to_string();
        assert!(err.contains("overlapping write"), "{err}");
    }
}
