//! The `launch_sequence` kindle rule: one package node becomes four launches.
//!
//! The existing `engram_fused` and `batched_gemv` rules are one-node ->
//! one-node substitutions. The routed-expert node in the mini package is a
//! single node, but its real implementation is the four-launch sequence
//! `quantise+route -> gate/up -> down -> scatter`. This module plans that
//! substitution without touching a graph the rule cannot prove complete.
//!
//! # Source ABI
//!
//! The source node's signed catalog row must carry exactly [`SOURCE_WIDTHS`]:
//! 21 device pointers followed by six `u32`s. The pointer order is
//!
//! ```text
//! x, topk_ids, topk_w, y,
//! wg, sg, wu, su, wd, sd,
//! xq, xs, hq, hs, dout,
//! gids, offsets, rows, pair_w, pair_of_row, num_groups
//! ```
//!
//! and the scalars are `rows, history, topk, hidden, inter, experts`. `x`,
//! `topk_ids` and `topk_w` describe `rows*history` rows; `y` is the BF16
//! output of the same shape.
//!
//! # Target ABI
//!
//! The rule lists four target symbols in launch order. Their frozen parameter
//! widths are [`QUANT_WIDTHS`], [`GATEUP_WIDTHS`], [`DOWN_WIDTHS`] and
//! [`SCATTER_WIDTHS`]. The gate/up kernel takes a 40-byte `GroupedArgs` by
//! value and the quantiser a 72-byte `RouteArgs`; both structs are packed here
//! with the same field order the device code uses. Every target symbol and
//! width is declared in the signed overlay, so a counterfactual cubin is
//! refused before this module runs.
//!
//! # Fail closed
//!
//! A node whose symbol matches but whose ABI, shape, grid or target catalog
//! rows do not is an error for the whole graph; the caller keeps the package
//! node. A graph with no matching node is reported as unchanged by the caller.

use std::collections::{BTreeMap, HashMap, HashSet};

use anyhow::{bail, Result};
use ember_core::graph::{Edge, Graph, Node, Record};
use ember_core::manifest::CatalogRow;
use serde::{Deserialize, Serialize};

pub(crate) const KIND: &str = "launch_sequence";

/// The source node's 27-argument ABI.
pub(crate) const SOURCE_WIDTHS: &[u32] = &[
    8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 4, 4, 4, 4, 4, 4,
];

/// `quant_route`: x, xq, xs, RouteArgs(72), K, rows.
pub(crate) const QUANT_WIDTHS: &[u32] = &[8, 8, 8, 72, 4, 4];
/// `gate/up`: 6 operands, GroupedArgs(40), N, K, hq, hs, dbg_g, dbg_u, sink.
pub(crate) const GATEUP_WIDTHS: &[u32] = &[8, 8, 8, 8, 8, 8, 40, 4, 4, 8, 8, 8, 8, 8];
/// `down`: hq, hs, wd, sd, GroupedArgs(40), N, K, dout.
pub(crate) const DOWN_WIDTHS: &[u32] = &[8, 8, 8, 8, 40, 4, 4, 8];
/// `scatter`: dout, pair_w, pair_of_row, N, out.
pub(crate) const SCATTER_WIDTHS: &[u32] = &[8, 8, 8, 4, 8];

const SOURCE_ARGS: usize = 27;
const QUANT_ARGS: usize = 6;
const GATEUP_ARGS: usize = 14;
const DOWN_ARGS: usize = 8;
const SCATTER_ARGS: usize = 5;

const HISTORY_MAX: u32 = 60;

fn default_match() -> String {
    "auto".to_string()
}

/// The signed `launch_sequence` rule.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct SequenceRule {
    pub id: String,
    pub kind: String,
    pub source: String,
    /// Target symbols in launch order: quantise+route, gate/up, down, scatter.
    pub targets: Vec<String>,
    pub graphs: Vec<String>,
    #[serde(default = "default_match", rename = "match")]
    pub match_mode: String,
    /// Optional source ABI echo. When present it must equal [`SOURCE_WIDTHS`].
    #[serde(default)]
    pub source_parameter_sizes: Vec<u32>,
}

impl SequenceRule {
    pub(crate) fn widths_ok(&self) -> bool {
        self.source_parameter_sizes.is_empty() || self.source_parameter_sizes == SOURCE_WIDTHS
    }
}

fn scalar(args: &[Vec<u8>], index: usize) -> Option<u32> {
    args.get(index)?
        .as_slice()
        .try_into()
        .ok()
        .map(u32::from_le_bytes)
}

fn pointer(args: &[Vec<u8>], index: usize) -> Option<u64> {
    let bytes: [u8; 8] = args.get(index)?.as_slice().try_into().ok()?;
    let value = u64::from_le_bytes(bytes);
    (value != 0).then_some(value)
}

/// `GroupedArgs` by value, little-endian, 40 bytes.
fn grouped_args(
    group_ids: u64,
    offsets: u64,
    rows: u64,
    groups: u32,
    tiles: u32,
    num_groups: u64,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(40);
    out.extend_from_slice(&group_ids.to_le_bytes());
    out.extend_from_slice(&offsets.to_le_bytes());
    out.extend_from_slice(&rows.to_le_bytes());
    out.extend_from_slice(&groups.to_le_bytes());
    out.extend_from_slice(&tiles.to_le_bytes());
    out.extend_from_slice(&num_groups.to_le_bytes());
    debug_assert_eq!(out.len(), 40);
    out
}

/// `RouteArgs` by value, little-endian, 72 bytes (pointer fields, then `E`,
/// then four bytes of tail padding).
fn route_args(fields: [u64; 8], experts: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(72);
    for value in fields {
        out.extend_from_slice(&value.to_le_bytes());
    }
    out.extend_from_slice(&experts.to_le_bytes());
    out.extend_from_slice(&[0u8; 4]);
    debug_assert_eq!(out.len(), 72);
    out
}

fn row<'a>(catalog: &'a [CatalogRow], node: &Node) -> Option<&'a CatalogRow> {
    catalog.get(usize::try_from(node.catalog).ok()?)
}

/// Plan the substitution. `targets` are the four catalog indices in launch
/// order; `source_widths` is the frozen source ABI. Returns the number of
/// source nodes replaced (0 means no node matched this rule).
pub(crate) fn plan_sequence(
    graph: &mut Graph,
    catalog: &[CatalogRow],
    targets: &[usize],
    rule: &SequenceRule,
    source_widths: &[u32],
) -> Result<usize> {
    if targets.len() != 4 {
        bail!(
            "rule {:?} declares {} targets, expected 4",
            rule.id,
            targets.len()
        );
    }
    let target_rows: Vec<&CatalogRow> = targets
        .iter()
        .map(|index| {
            catalog.get(*index).ok_or_else(|| {
                anyhow::anyhow!(
                    "rule {:?} target catalog index {index} is out of range",
                    rule.id
                )
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let want = [QUANT_WIDTHS, GATEUP_WIDTHS, DOWN_WIDTHS, SCATTER_WIDTHS];
    for (index, (row, widths)) in target_rows.iter().zip(want).enumerate() {
        if row.kinds != widths {
            bail!(
                "rule {:?} target {index} ({}) carries widths {:?}, expected {widths:?}",
                rule.id,
                row.function,
                row.kinds
            );
        }
    }

    let mut replacements: BTreeMap<usize, Vec<Node>> = BTreeMap::new();
    for (index, record) in graph.records.iter().enumerate() {
        let Record::Node(node) = record else {
            continue;
        };
        let Some(row) = row(catalog, node) else {
            continue;
        };
        let by_name = row.function == rule.source;
        let by_abi = rule.match_mode == "abi" && row.kinds == source_widths;
        let matches = match rule.match_mode.as_str() {
            "function" => by_name,
            "abi" => by_abi,
            "auto" => by_name || by_abi,
            other => bail!("rule {:?} has unknown match {other:?}", rule.id),
        };
        if !matches {
            continue;
        }
        if row.kinds != source_widths {
            bail!(
                "rule {:?} node {index} carries widths {:?}, expected the frozen source ABI {source_widths:?}",
                rule.id,
                row.kinds
            );
        }
        replacements.insert(index, sequence_nodes(node, targets, rule)?);
    }
    if replacements.is_empty() {
        return Ok(0);
    }

    // Map each old record index to its first new index. A replaced source
    // occupies the four slots of its sequence. Move records out in one pass so
    // untouched nodes are not cloned and edges are collected simultaneously.
    let replaced_count = replacements.len();
    let mut repl_lens: Vec<usize> = vec![0; graph.records.len()];
    for (&old, nodes) in &replacements {
        repl_lens[old] = nodes.len();
    }
    let old_records = std::mem::take(&mut graph.records);
    let mut out: Vec<Record> = Vec::with_capacity(old_records.len() + 3 * replaced_count);
    let mut edges: Vec<Edge> = Vec::new();
    let mut map: Vec<Option<usize>> = vec![None; old_records.len()];
    let mut raw_pos = 0usize;
    for (old, record) in old_records.into_iter().enumerate() {
        if let Some(nodes) = replacements.remove(&old) {
            map[old] = Some(raw_pos);
            raw_pos += nodes.len();
            out.extend(nodes.into_iter().map(Record::Node));
            continue;
        }
        match record {
            Record::Edge(edge) => {
                map[old] = Some(raw_pos);
                raw_pos += 1;
                edges.push(edge);
            }
            other => {
                map[old] = Some(raw_pos);
                raw_pos += 1;
                out.push(other);
            }
        }
    }
    // Edges are rebuilt after the non-edge records, matching the emitter's
    // record order. A replaced source's inbound edge enters its first launch;
    // its outbound edge leaves the fourth.
    let mut seen: HashSet<(u64, u64)> = HashSet::with_capacity(edges.len() + 3 * replaced_count);
    let mut push = |from: u64, to: u64, tag: [u8; 8]| {
        if from == to || !seen.insert((from, to)) {
            return;
        }
        out.push(Record::Edge(Edge { from, to, tag }));
    };
    for (old, &len) in repl_lens.iter().enumerate() {
        if len == 0 {
            continue;
        }
        let base = map[old].expect("a replaced record has a mapped index") as u64;
        for pair in 0..3u64 {
            push(base + pair, base + pair + 1, [0u8; 8]);
        }
    }
    for edge in edges {
        let from_old = usize::try_from(edge.from).ok().filter(|i| *i < map.len());
        let to_old = usize::try_from(edge.to).ok().filter(|i| *i < map.len());
        let (Some(from_old), Some(to_old)) = (from_old, to_old) else {
            continue; // a dangling edge the captured blob already had
        };
        let from = if repl_lens[from_old] > 0 {
            map[from_old].expect("replaced source has a base") as u64 + repl_lens[from_old] as u64
                - 1
        } else {
            match map[from_old] {
                Some(index) => index as u64,
                None => continue,
            }
        };
        // A replaced destination enters the sequence's first launch, which is
        // exactly the base index `map` already holds.
        let to = match map[to_old] {
            Some(index) => index as u64,
            None => continue,
        };
        push(from, to, edge.tag);
    }
    graph.records = out;
    Ok(replaced_count)
}

fn sequence_nodes(node: &Node, targets: &[usize], rule: &SequenceRule) -> Result<Vec<Node>> {
    if node.args.len() != SOURCE_ARGS {
        bail!(
            "rule {:?} source node has {} arguments, expected {SOURCE_ARGS}",
            rule.id,
            node.args.len()
        );
    }
    let args = &node.args;
    let x = pointer(args, 0).ok_or_else(|| anyhow::anyhow!("source x is null"))?;
    let topk_ids = pointer(args, 1).ok_or_else(|| anyhow::anyhow!("source topk_ids is null"))?;
    let topk_w = pointer(args, 2).ok_or_else(|| anyhow::anyhow!("source topk_w is null"))?;
    let y = pointer(args, 3).ok_or_else(|| anyhow::anyhow!("source y is null"))?;
    let wg = pointer(args, 4).ok_or_else(|| anyhow::anyhow!("source wg is null"))?;
    let sg = pointer(args, 5).ok_or_else(|| anyhow::anyhow!("source sg is null"))?;
    let wu = pointer(args, 6).ok_or_else(|| anyhow::anyhow!("source wu is null"))?;
    let su = pointer(args, 7).ok_or_else(|| anyhow::anyhow!("source su is null"))?;
    let wd = pointer(args, 8).ok_or_else(|| anyhow::anyhow!("source wd is null"))?;
    let sd = pointer(args, 9).ok_or_else(|| anyhow::anyhow!("source sd is null"))?;
    let xq = pointer(args, 10).ok_or_else(|| anyhow::anyhow!("source xq is null"))?;
    let xs = pointer(args, 11).ok_or_else(|| anyhow::anyhow!("source xs is null"))?;
    let hq = pointer(args, 12).ok_or_else(|| anyhow::anyhow!("source hq is null"))?;
    let hs = pointer(args, 13).ok_or_else(|| anyhow::anyhow!("source hs is null"))?;
    let dout = pointer(args, 14).ok_or_else(|| anyhow::anyhow!("source dout is null"))?;
    let gids = pointer(args, 15).ok_or_else(|| anyhow::anyhow!("source gids is null"))?;
    let offs = pointer(args, 16).ok_or_else(|| anyhow::anyhow!("source offsets is null"))?;
    let rowidx = pointer(args, 17).ok_or_else(|| anyhow::anyhow!("source rows is null"))?;
    let pair_w = pointer(args, 18).ok_or_else(|| anyhow::anyhow!("source pair_w is null"))?;
    let pair_of_row =
        pointer(args, 19).ok_or_else(|| anyhow::anyhow!("source pair_of_row is null"))?;
    let ng = pointer(args, 20).ok_or_else(|| anyhow::anyhow!("source num_groups is null"))?;
    let rows = scalar(args, 21).ok_or_else(|| anyhow::anyhow!("source rows is not u32"))?;
    let history = scalar(args, 22).ok_or_else(|| anyhow::anyhow!("source history is not u32"))?;
    let topk = scalar(args, 23).ok_or_else(|| anyhow::anyhow!("source topk is not u32"))?;
    let hidden = scalar(args, 24).ok_or_else(|| anyhow::anyhow!("source hidden is not u32"))?;
    let inter = scalar(args, 25).ok_or_else(|| anyhow::anyhow!("source inter is not u32"))?;
    let experts = scalar(args, 26).ok_or_else(|| anyhow::anyhow!("source experts is not u32"))?;

    if rows == 0 || history == 0 || history > HISTORY_MAX || topk == 0 {
        bail!(
            "rule {:?} source geometry rows={rows} history={history} topk={topk} is not supported",
            rule.id
        );
    }
    if hidden == 0 || hidden % 32 != 0 || inter == 0 || inter % 32 != 0 || experts == 0 {
        bail!(
            "rule {:?} source geometry hidden={hidden} inter={inter} experts={experts} is not supported",
            rule.id
        );
    }
    if inter % 32 != 0 {
        bail!("inter {inter} is not a multiple of 32");
    }
    let total = rows
        .checked_mul(history)
        .ok_or_else(|| anyhow::anyhow!("rows*history overflows u32"))?;
    let pairs = total
        .checked_mul(topk)
        .ok_or_else(|| anyhow::anyhow!("rows*history*topk overflows u32"))?;
    let cap = experts.min(pairs);
    // One pair per (row, top-k slot) can land on one expert; a row whose
    // slots are distinct contributes at most one pair per expert. Tile count
    // is still derived from every pair so a package that packs both slots on
    // one expert cannot truncate the group.
    let tiles = pairs.div_ceil(16);
    let kblocks = hidden / 32;
    let quant_grid_y = kblocks.div_ceil(8);
    let down_grid_y = hidden.div_ceil(64);
    if down_grid_y == 0 || quant_grid_y == 0 {
        bail!("rule {:?}: zero-sized target grid", rule.id);
    }
    // The real kernels' per-expert stride assumes contiguous planes. The
    // source ABI names only the plane bases, so no stride is derived here.

    let quant = Node {
        catalog: targets[0] as u64,
        grid: [u64::from(total), u64::from(quant_grid_y), 1],
        block: [256, 1, 1],
        shared: 0,
        args: vec![
            x.to_le_bytes().to_vec(),
            xq.to_le_bytes().to_vec(),
            xs.to_le_bytes().to_vec(),
            route_args(
                [
                    topk_ids,
                    topk_w,
                    gids,
                    offs,
                    rowidx,
                    pair_w,
                    pair_of_row,
                    ng,
                ],
                experts,
            ),
            hidden.to_le_bytes().to_vec(),
            total.to_le_bytes().to_vec(),
        ],
        slots: Vec::new(),
    };
    debug_assert_eq!(quant.args.len(), QUANT_ARGS);

    let grouped = grouped_args(gids, offs, rowidx, cap, tiles, ng);
    let gateup = Node {
        catalog: targets[1] as u64,
        grid: [u64::from(cap), u64::from(inter / 32), u64::from(tiles)],
        block: [128, 1, 1],
        shared: 0,
        args: vec![
            xq.to_le_bytes().to_vec(),
            xs.to_le_bytes().to_vec(),
            wg.to_le_bytes().to_vec(),
            sg.to_le_bytes().to_vec(),
            wu.to_le_bytes().to_vec(),
            su.to_le_bytes().to_vec(),
            grouped.clone(),
            inter.to_le_bytes().to_vec(),
            hidden.to_le_bytes().to_vec(),
            hq.to_le_bytes().to_vec(),
            hs.to_le_bytes().to_vec(),
            vec![0u8; 8],
            vec![0u8; 8],
            vec![0u8; 8],
        ],
        slots: Vec::new(),
    };
    debug_assert_eq!(gateup.args.len(), GATEUP_ARGS);

    let down = Node {
        catalog: targets[2] as u64,
        grid: [u64::from(cap), u64::from(down_grid_y), u64::from(tiles)],
        block: [256, 1, 1],
        shared: 0,
        args: vec![
            hq.to_le_bytes().to_vec(),
            hs.to_le_bytes().to_vec(),
            wd.to_le_bytes().to_vec(),
            sd.to_le_bytes().to_vec(),
            grouped,
            hidden.to_le_bytes().to_vec(),
            inter.to_le_bytes().to_vec(),
            dout.to_le_bytes().to_vec(),
        ],
        slots: Vec::new(),
    };
    debug_assert_eq!(down.args.len(), DOWN_ARGS);

    let scatter = Node {
        catalog: targets[3] as u64,
        grid: [u64::from(hidden.div_ceil(8 * 256)), u64::from(total), 1],
        block: [256, 1, 1],
        shared: 0,
        args: vec![
            dout.to_le_bytes().to_vec(),
            pair_w.to_le_bytes().to_vec(),
            pair_of_row.to_le_bytes().to_vec(),
            hidden.to_le_bytes().to_vec(),
            y.to_le_bytes().to_vec(),
        ],
        slots: Vec::new(),
    };
    debug_assert_eq!(scatter.args.len(), SCATTER_ARGS);

    Ok(vec![quant, gateup, down, scatter])
}

// ---------------------------------------------------------------------------
// `routed_sequence`: the three-node mini package boundary becomes the
// route/gateup/down(/sum)/scatter chain, owning a tail arena on one package
// device for its routing arrays.
// ---------------------------------------------------------------------------

pub(crate) const ROUTED_KIND: &str = "routed_sequence";

/// Frozen source widths for the three-node package boundary.
pub(crate) const SOURCE_GATEUP_WIDTHS: &[u32] = &[8, 8, 8, 8, 8, 8, 8, 8, 4];
pub(crate) const SOURCE_ACT_WIDTHS: &[u32] = &[8, 8, 8, 4];
pub(crate) const SOURCE_PHASE2_WIDTHS: &[u32] = &[8, 8, 8, 8, 8, 8, 8, 4, 4];

/// Frozen target widths from the design.
pub(crate) const ROUTE_WIDTHS: &[u32] = &[8, 8, 8, 8, 8, 8, 8, 8, 4, 4];
pub(crate) const ROUTED_GATEUP_WIDTHS: &[u32] = &[8, 8, 8, 8, 40, 8, 8, 4, 4, 4];
pub(crate) const ROUTED_PHASE2_WIDTHS: &[u32] = &[8, 8, 8, 8, 8, 8, 8, 8, 8, 4, 4, 4, 4];
pub(crate) const ROUTED_DOWN_WIDTHS: &[u32] = &[8, 8, 8, 8, 40, 8, 4, 4];
pub(crate) const ROUTED_DOWN_TP2_WIDTHS: &[u32] = &[8, 8, 8, 8, 40, 8, 4, 4, 4, 4];
pub(crate) const ROUTED_SUM_WIDTHS: &[u32] = &[8, 8, 4, 4, 4];
pub(crate) const ROUTED_SCATTER_WIDTHS: &[u32] = &[8, 8, 8, 8, 4, 8, 4];

/// Target roles in launch order for a world size. `tp: 2` inserts the
/// per-world down and the sum between gate/up and scatter.
pub(crate) fn routed_roles(tp: u32) -> Option<&'static [&'static [u32]]> {
    const TP1: &[&[u32]] = &[ROUTE_WIDTHS, ROUTED_GATEUP_WIDTHS, ROUTED_PHASE2_WIDTHS];
    const TP2: &[&[u32]] = &[
        ROUTE_WIDTHS,
        ROUTED_GATEUP_WIDTHS,
        ROUTED_DOWN_TP2_WIDTHS,
        ROUTED_SUM_WIDTHS,
        ROUTED_SCATTER_WIDTHS,
    ];
    match tp {
        1 => Some(TP1),
        2 => Some(TP2),
        _ => None,
    }
}

/// The model geometry the scratch sizing is derived from.
#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Geometry {
    pub hidden: u32,
    pub inter: u32,
    pub experts: u32,
    pub topk: u32,
    pub history: u32,
    pub max_rows: u32,
}

impl Geometry {
    /// Validate one geometry and return `total_pairs = max_rows*history*topk`.
    pub(crate) fn total_pairs(&self) -> Result<u64> {
        if self.hidden == 0 || !self.hidden.is_multiple_of(32) {
            bail!(
                "routed_sequence geometry hidden={} is not a positive multiple of 32",
                self.hidden
            );
        }
        if self.inter == 0 || !self.inter.is_multiple_of(32) {
            bail!(
                "routed_sequence geometry inter={} is not a positive multiple of 32",
                self.inter
            );
        }
        if self.experts == 0 {
            bail!("routed_sequence geometry has no experts");
        }
        if self.topk == 0 {
            bail!("routed_sequence geometry has topk=0");
        }
        if self.history == 0 || self.history > HISTORY_MAX {
            bail!(
                "routed_sequence geometry history={} is outside 1..={HISTORY_MAX}",
                self.history
            );
        }
        if self.max_rows == 0 {
            bail!("routed_sequence geometry has max_rows=0");
        }
        let rows = u64::from(self.max_rows)
            .checked_mul(u64::from(self.history))
            .ok_or_else(|| anyhow::anyhow!("routed_sequence rows*history overflows u64"))?;
        rows.checked_mul(u64::from(self.topk))
            .ok_or_else(|| anyhow::anyhow!("routed_sequence rows*history*topk overflows u64"))
    }
}

/// The signed `routed_sequence` rule.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct RoutedSequenceRule {
    pub id: String,
    pub kind: String,
    pub gateup: String,
    pub act: String,
    pub phase2: String,
    /// Target symbols in launch order (4 for `tp: 1`, 5 for `tp: 2`).
    pub targets: Vec<String>,
    pub graphs: Vec<String>,
    #[serde(default = "default_match", rename = "match")]
    pub match_mode: String,
    pub geometry: Geometry,
    /// Package device whose tail the overlay's scratch arrays live in.
    pub scratch_device: String,
    pub tp: u32,
}

impl RoutedSequenceRule {
    /// Bytes the rule's routing arrays need: `total_pairs`-sized grouping
    /// arrays, the BF16 down output, and (for `tp: 2`) the f32 partials. Every
    /// array starts on a 256-byte boundary. `u64::MAX` means the geometry
    /// overflows and no arena can satisfy it.
    pub(crate) fn scratch_bytes(&self) -> u64 {
        routed_layout(&self.geometry, self.tp).map_or(u64::MAX, |layout| layout.bytes)
    }
}

/// The tail of one package device the routed overlay owns. `base` is the
/// first byte the overlay may use; every rule's arrays are carved from it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ScratchArena {
    pub device: String,
    pub base: u64,
    pub bytes: u64,
}

#[derive(Clone, Copy, Debug)]
struct ScratchLayout {
    gids: u64,
    offs: u64,
    rows: u64,
    pair_w: u64,
    pair_of_row: u64,
    num_live: u64,
    dout: u64,
    partials: u64,
    bytes: u64,
}

fn align_256(offset: u64) -> Result<u64> {
    offset
        .checked_add(255)
        .map(|value| value & !255u64)
        .ok_or_else(|| anyhow::anyhow!("routed scratch offset overflows u64"))
}

fn take(offset: &mut u64, bytes: u64) -> Result<u64> {
    let start = align_256(*offset)?;
    *offset = start
        .checked_add(bytes)
        .ok_or_else(|| anyhow::anyhow!("routed scratch size overflows u64"))?;
    Ok(start)
}

fn mul(a: u64, b: u64, what: &str) -> Result<u64> {
    a.checked_mul(b)
        .ok_or_else(|| anyhow::anyhow!("routed scratch {what} overflows u64"))
}

/// The arena layout for one rule. All offsets are relative to `base` and every
/// array starts 256-byte aligned; `bytes` is the max end offset.
fn routed_layout(geometry: &Geometry, tp: u32) -> Result<ScratchLayout> {
    let pairs = geometry.total_pairs()?;
    let experts = u64::from(geometry.experts);
    let hidden = u64::from(geometry.hidden);
    let mut offset = 0u64;
    let gids = take(&mut offset, mul(experts, 4, "gids")?)?;
    let offs = take(&mut offset, mul(experts + 1, 4, "offs")?)?;
    let rows = take(&mut offset, mul(pairs, 4, "rows")?)?;
    let pair_w = take(&mut offset, mul(pairs, 4, "pair_w")?)?;
    let pair_of_row = take(&mut offset, mul(pairs, 4, "pair_of_row")?)?;
    // `num_live` is two u32 words: `[0] = live pair count`, `[1] = group
    // count`. The route writes both; `GroupedArgs.num_groups_dev` points at
    // the second word so a block beyond the live groups exits.
    let num_live = take(&mut offset, 8)?;
    let dout = take(&mut offset, mul(mul(pairs, hidden, "dout")?, 2, "dout")?)?;
    let partials = if tp == 2 {
        take(
            &mut offset,
            mul(
                mul(mul(pairs, hidden, "partials")?, 4, "partials")?,
                2,
                "partials",
            )?,
        )?
    } else {
        0
    };
    Ok(ScratchLayout {
        gids,
        offs,
        rows,
        pair_w,
        pair_of_row,
        num_live,
        dout,
        partials,
        // The arena size is itself aligned so `device.va + extent - bytes`
        // stays 256-byte aligned whenever the device extent is.
        bytes: align_256(offset)?,
    })
}

fn need_pointer(rule: &RoutedSequenceRule, node: &Node, index: usize, what: &str) -> Result<u64> {
    pointer(&node.args, index).ok_or_else(|| {
        anyhow::anyhow!(
            "rule {:?}: {what} argument {index} is missing or null",
            rule.id
        )
    })
}

fn need_scalar(rule: &RoutedSequenceRule, node: &Node, index: usize, what: &str) -> Result<u32> {
    scalar(&node.args, index)
        .ok_or_else(|| anyhow::anyhow!("rule {:?}: {what} argument {index} is not a u32", rule.id))
}

fn graph_node(graph: &Graph, index: usize) -> Option<&Node> {
    match graph.records.get(index)? {
        Record::Node(node) => Some(node),
        _ => None,
    }
}

#[derive(Clone, Copy)]
struct RoutedSource {
    a8: u64,
    ascale: u64,
    w13: u64,
    sfb: u64,
    topk_ids: u64,
    topk_w: u64,
    w2: u64,
    s2: u64,
    hq: u64,
    hs: u64,
    y: u64,
}

struct Chain {
    gateup: usize,
    act: usize,
    phase2: usize,
    pairs: u32,
    source: RoutedSource,
}

/// Plan the substitution for every `gateup -> act -> phase2` chain the graph
/// carries. `targets` are the catalog indices in launch order; `arena` is the
/// tail region the routing arrays are carved from. Returns the number of
/// chains replaced (0 means the graph carries none of the three source
/// functions).
///
/// Every mismatch is an error: a graph with one of the three functions but no
/// provable chain keeps its package nodes.
pub(crate) fn plan_routed_sequence(
    graph: &mut Graph,
    catalog: &[CatalogRow],
    targets: &[usize],
    rule: &RoutedSequenceRule,
    arena: Option<ScratchArena>,
) -> Result<usize> {
    let roles = routed_roles(rule.tp).ok_or_else(|| {
        anyhow::anyhow!(
            "rule {:?} declares tp {}; routed_sequence supports tp 1 and 2",
            rule.id,
            rule.tp
        )
    })?;
    if targets.len() != roles.len() {
        bail!(
            "rule {:?} declares {} targets, expected {} for tp {}",
            rule.id,
            targets.len(),
            roles.len(),
            rule.tp
        );
    }
    let target_rows: Vec<&CatalogRow> = targets
        .iter()
        .map(|index| {
            catalog.get(*index).ok_or_else(|| {
                anyhow::anyhow!(
                    "rule {:?} target catalog index {index} is out of range",
                    rule.id
                )
            })
        })
        .collect::<Result<Vec<_>>>()?;
    for (index, (catalog_row, widths)) in target_rows.iter().zip(roles).enumerate() {
        if catalog_row.kinds != *widths {
            bail!(
                "rule {:?} target {index} ({}) carries widths {:?}, expected {widths:?}",
                rule.id,
                catalog_row.function,
                catalog_row.kinds
            );
        }
    }
    let total_pairs = rule.geometry.total_pairs()?;

    let Some(arena) = arena else {
        bail!(
            "rule {:?}: routed_sequence needs a scratch arena and none was configured",
            rule.id
        );
    };
    if arena.base == 0 || arena.base % 256 != 0 {
        bail!(
            "rule {:?}: scratch arena base {:#x} is not a 256-byte-aligned address",
            rule.id,
            arena.base
        );
    }
    let layout = routed_layout(&rule.geometry, rule.tp)?;
    if arena.bytes < layout.bytes {
        bail!(
            "rule {:?}: scratch arena holds {} B on device {:?} but routed_sequence needs {} B",
            rule.id,
            arena.bytes,
            arena.device,
            layout.bytes
        );
    }
    arena
        .base
        .checked_add(arena.bytes)
        .ok_or_else(|| anyhow::anyhow!("rule {:?}: scratch arena end overflows u64", rule.id))?;

    // Group the source nodes by their signed catalog function. Matching is by
    // function name (the design's contract); a graph with none of the three
    // is simply not this rule's graph.
    let mut gateups: Vec<usize> = Vec::new();
    let mut acts: Vec<usize> = Vec::new();
    let mut phase2s: Vec<usize> = Vec::new();
    for (index, record) in graph.records.iter().enumerate() {
        let Record::Node(node) = record else {
            continue;
        };
        let Some(catalog_row) = row(catalog, node) else {
            continue;
        };
        if catalog_row.function == rule.gateup {
            gateups.push(index);
        } else if catalog_row.function == rule.act {
            acts.push(index);
        } else if catalog_row.function == rule.phase2 {
            phase2s.push(index);
        }
    }
    if gateups.is_empty() && acts.is_empty() && phase2s.is_empty() {
        return Ok(0);
    }
    if gateups.is_empty() || acts.is_empty() || phase2s.is_empty() {
        bail!(
            "rule {:?}: graph has {} gateup, {} act and {} phase2 node(s); the boundary is partial",
            rule.id,
            gateups.len(),
            acts.len(),
            phase2s.len()
        );
    }
    for (indices, widths, what) in [
        (&gateups, SOURCE_GATEUP_WIDTHS, "gateup"),
        (&acts, SOURCE_ACT_WIDTHS, "act"),
        (&phase2s, SOURCE_PHASE2_WIDTHS, "phase2"),
    ] {
        for index in indices {
            let node = graph_node(graph, *index).ok_or_else(|| {
                anyhow::anyhow!("rule {:?}: record {index} is not a node", rule.id)
            })?;
            let catalog_row = row(catalog, node).ok_or_else(|| {
                anyhow::anyhow!("rule {:?}: node {index} has no catalog row", rule.id)
            })?;
            if catalog_row.kinds != widths {
                bail!(
                    "rule {:?} {what} node {index} carries widths {:?}, expected the frozen source ABI {widths:?}",
                    rule.id,
                    catalog_row.kinds
                );
            }
            if node.args.len() != widths.len() {
                bail!(
                    "rule {:?} {what} node {index} carries {} arguments, expected {}",
                    rule.id,
                    node.args.len(),
                    widths.len()
                );
            }
        }
    }

    // Index only edges joining gateup -> act and act -> phase2 in one O(E)
    // scan instead of building a full-graph BTreeSet and scanning all acts/phase2s
    // per gateup.
    let n_records = graph.records.len();
    let mut is_gateup = vec![false; n_records];
    for &i in &gateups {
        is_gateup[i] = true;
    }
    let mut is_act = vec![false; n_records];
    for &i in &acts {
        is_act[i] = true;
    }
    let mut is_phase2 = vec![false; n_records];
    for &i in &phase2s {
        is_phase2[i] = true;
    }
    let mut gateup_to_act: HashMap<usize, Vec<usize>> = HashMap::with_capacity(gateups.len());
    let mut act_to_phase2: HashMap<usize, Vec<usize>> = HashMap::with_capacity(acts.len());
    for record in &graph.records {
        let Record::Edge(edge) = record else {
            continue;
        };
        let (Ok(from), Ok(to)) = (usize::try_from(edge.from), usize::try_from(edge.to)) else {
            continue;
        };
        if from >= n_records || to >= n_records {
            continue;
        }
        if is_gateup[from] && is_act[to] {
            let list = gateup_to_act.entry(from).or_default();
            if !list.contains(&to) {
                list.push(to);
            }
        } else if is_act[from] && is_phase2[to] {
            let list = act_to_phase2.entry(from).or_default();
            if !list.contains(&to) {
                list.push(to);
            }
        }
    }

    let mut used_act = vec![false; n_records];
    let mut used_act_count = 0usize;
    let mut used_phase2 = vec![false; n_records];
    let mut used_phase2_count = 0usize;
    let mut chains: Vec<Chain> = Vec::with_capacity(gateups.len());
    for gateup in &gateups {
        let g = *gateup;
        let gateup_node = graph_node(graph, g)
            .ok_or_else(|| anyhow::anyhow!("rule {:?}: record {g} is not a node", rule.id))?;
        let a8 = need_pointer(rule, gateup_node, 0, "gateup")?;
        let ascale = need_pointer(rule, gateup_node, 1, "gateup")?;
        let w13 = need_pointer(rule, gateup_node, 2, "gateup")?;
        let sfb = need_pointer(rule, gateup_node, 3, "gateup")?;
        let projections = need_pointer(rule, gateup_node, 4, "gateup")?;
        let topk_ids = need_pointer(rule, gateup_node, 5, "gateup")?;
        let gateup_pairs = need_scalar(rule, gateup_node, 8, "gateup")?;

        // The act node is the gateup's successor in the signed graph.
        let mut successors = gateup_to_act
            .get(&g)
            .into_iter()
            .flatten()
            .copied()
            .filter(|index| !used_act[*index]);
        let act = match (successors.next(), successors.next()) {
            (Some(act), None) => act,
            (None, _) => bail!("rule {:?}: gateup node {g} has no act successor", rule.id),
            (_, Some(_)) => bail!(
                "rule {:?}: gateup node {g} has more than one act successor",
                rule.id
            ),
        };
        let act_node = graph_node(graph, act)
            .ok_or_else(|| anyhow::anyhow!("rule {:?}: record {act} is not a node", rule.id))?;
        let act_projections = need_pointer(rule, act_node, 0, "act")?;
        if act_projections != projections {
            bail!(
                "rule {:?}: act node {act} projections {act_projections:#x} != gateup node {g} projections {projections:#x}",
                rule.id
            );
        }
        let hq = need_pointer(rule, act_node, 1, "act")?;
        let hs = need_pointer(rule, act_node, 2, "act")?;
        let act_pairs = need_scalar(rule, act_node, 3, "act")?;

        // The phase2 node is the act node's successor.
        let mut successors = act_to_phase2
            .get(&act)
            .into_iter()
            .flatten()
            .copied()
            .filter(|index| !used_phase2[*index]);
        let phase2 = match (successors.next(), successors.next()) {
            (Some(phase2), None) => phase2,
            (None, _) => bail!("rule {:?}: act node {act} has no phase2 successor", rule.id),
            (_, Some(_)) => bail!(
                "rule {:?}: act node {act} has more than one phase2 successor",
                rule.id
            ),
        };
        let phase2_node = graph_node(graph, phase2)
            .ok_or_else(|| anyhow::anyhow!("rule {:?}: record {phase2} is not a node", rule.id))?;
        let phase2_hq = need_pointer(rule, phase2_node, 0, "phase2")?;
        if phase2_hq != hq {
            bail!(
                "rule {:?}: phase2 node {phase2} hq {phase2_hq:#x} != act node {act} hq {hq:#x}",
                rule.id
            );
        }
        let phase2_hs = need_pointer(rule, phase2_node, 1, "phase2")?;
        if phase2_hs != hs {
            bail!(
                "rule {:?}: phase2 node {phase2} hs {phase2_hs:#x} != act node {act} hs {hs:#x}",
                rule.id
            );
        }
        let w2 = need_pointer(rule, phase2_node, 2, "phase2")?;
        let s2 = need_pointer(rule, phase2_node, 3, "phase2")?;
        let topk_w = need_pointer(rule, phase2_node, 5, "phase2")?;
        let y = need_pointer(rule, phase2_node, 6, "phase2")?;
        let phase2_pairs = need_scalar(rule, phase2_node, 7, "phase2")?;
        let topk = need_scalar(rule, phase2_node, 8, "phase2")?;

        if gateup_pairs != act_pairs || gateup_pairs != phase2_pairs {
            bail!(
                "rule {:?}: source num_pairs disagrees (gateup {gateup_pairs}, act {act_pairs}, phase2 {phase2_pairs})",
                rule.id
            );
        }
        if gateup_pairs == 0 || u64::from(gateup_pairs) > total_pairs {
            bail!(
                "rule {:?}: source num_pairs {gateup_pairs} is outside 1..={total_pairs}",
                rule.id
            );
        }
        if topk != rule.geometry.topk {
            bail!(
                "rule {:?}: phase2 topk {topk} != rule geometry topk {}",
                rule.id,
                rule.geometry.topk
            );
        }

        used_act[act] = true;
        used_act_count += 1;
        used_phase2[phase2] = true;
        used_phase2_count += 1;
        chains.push(Chain {
            gateup: g,
            act,
            phase2,
            pairs: gateup_pairs,
            source: RoutedSource {
                a8,
                ascale,
                w13,
                sfb,
                topk_ids,
                topk_w,
                w2,
                s2,
                hq,
                hs,
                y,
            },
        });
    }
    if used_act_count != acts.len() || used_phase2_count != phase2s.len() {
        bail!(
            "rule {:?}: {} act and {} phase2 node(s) do not belong to a gateup chain",
            rule.id,
            acts.len() - used_act_count,
            phase2s.len() - used_phase2_count
        );
    }

    // Build every chain's target nodes before touching the graph.
    let mut built: Vec<Option<Vec<Node>>> = Vec::with_capacity(chains.len());
    let mut built_lens: Vec<usize> = Vec::with_capacity(chains.len());
    for chain in &chains {
        let nodes = routed_nodes(
            rule,
            targets,
            chain,
            &layout,
            &arena,
            u64::from(chain.pairs),
        )?;
        built_lens.push(nodes.len());
        built.push(Some(nodes));
    }

    let mut chain_of: Vec<Option<usize>> = vec![None; n_records];
    for (index, chain) in chains.iter().enumerate() {
        chain_of[chain.gateup] = Some(index);
        chain_of[chain.act] = Some(index);
        chain_of[chain.phase2] = Some(index);
    }

    // Validate all edges against chain boundaries BEFORE taking `graph.records`
    // so an error leaves the caller's graph intact.
    for record in &graph.records {
        let Record::Edge(edge) = record else {
            continue;
        };
        let from_old = usize::try_from(edge.from).ok().filter(|i| *i < n_records);
        let to_old = usize::try_from(edge.to).ok().filter(|i| *i < n_records);
        let (Some(from_old), Some(to_old)) = (from_old, to_old) else {
            continue;
        };
        if let (Some(from_chain), Some(to_chain)) = (chain_of[from_old], chain_of[to_old]) {
            if from_chain == to_chain {
                continue;
            }
        }
        if let Some(from_chain) = chain_of[from_old] {
            if chains[from_chain].phase2 != from_old {
                bail!(
                    "rule {:?}: chain node {from_old} has an outbound edge to {to_old}",
                    rule.id
                );
            }
        }
        if let Some(to_chain) = chain_of[to_old] {
            if chains[to_chain].gateup != to_old {
                bail!(
                    "rule {:?}: chain node {to_old} has an inbound edge from {from_old}",
                    rule.id
                );
            }
        }
    }

    let old_records = std::mem::take(&mut graph.records);
    let mut out: Vec<Record> = Vec::with_capacity(old_records.len() + 4 * chains.len());
    let mut edges: Vec<Edge> = Vec::new();
    let mut first: Vec<usize> = vec![0; chains.len()];
    let mut last: Vec<usize> = vec![0; chains.len()];
    let mut map: Vec<Option<usize>> = vec![None; n_records];
    let mut raw_pos = 0usize;
    for (old, record) in old_records.into_iter().enumerate() {
        if let Some(chain) = chain_of[old] {
            // The target chain is emitted where the gateup node was; the act
            // and phase2 records disappear.
            if chains[chain].gateup == old {
                let nodes = built[chain].take().expect("gateup emitted once");
                first[chain] = raw_pos;
                last[chain] = raw_pos + nodes.len() - 1;
                raw_pos += nodes.len();
                out.extend(nodes.into_iter().map(Record::Node));
            }
            map[old] = Some(first[chain]);
            continue;
        }
        match record {
            Record::Edge(edge) => {
                map[old] = Some(raw_pos);
                raw_pos += 1;
                edges.push(edge);
            }
            other => {
                map[old] = Some(raw_pos);
                raw_pos += 1;
                out.push(other);
            }
        }
    }

    let mut seen: HashSet<(u64, u64)> = HashSet::with_capacity(edges.len() + 4 * chains.len());
    let mut push = |from: u64, to: u64, tag: [u8; 8]| {
        if from == to || !seen.insert((from, to)) {
            return;
        }
        out.push(Record::Edge(Edge { from, to, tag }));
    };
    for (chain, &len) in built_lens.iter().enumerate() {
        let base = first[chain] as u64;
        for pair in 0..len as u64 - 1 {
            push(base + pair, base + pair + 1, [0u8; 8]);
        }
    }
    for edge in edges {
        let from_old = usize::try_from(edge.from).ok().filter(|i| *i < map.len());
        let to_old = usize::try_from(edge.to).ok().filter(|i| *i < map.len());
        let (Some(from_old), Some(to_old)) = (from_old, to_old) else {
            continue; // a dangling edge the captured blob already had
        };
        if let (Some(from_chain), Some(to_chain)) = (chain_of[from_old], chain_of[to_old]) {
            if from_chain == to_chain {
                continue;
            }
        }
        let from = match chain_of[from_old] {
            Some(chain) => last[chain] as u64,
            None => match map[from_old] {
                Some(index) => index as u64,
                None => continue,
            },
        };
        let to = match map[to_old] {
            Some(index) => index as u64,
            None => continue,
        };
        push(from, to, edge.tag);
    }
    graph.records = out;
    Ok(chains.len())
}

/// The target nodes for one chain, in launch order.
fn routed_nodes(
    rule: &RoutedSequenceRule,
    targets: &[usize],
    chain: &Chain,
    layout: &ScratchLayout,
    arena: &ScratchArena,
    total_pairs: u64,
) -> Result<Vec<Node>> {
    // Every array's start offset is below `layout.bytes`, and `layout.bytes`
    // is the maximum end offset, so `layout.bytes <= arena.bytes` (checked by
    // the caller) proves every individual allocation fits the arena.
    for (what, offset) in [
        ("gids", layout.gids),
        ("offs", layout.offs),
        ("rows", layout.rows),
        ("pair_w", layout.pair_w),
        ("pair_of_row", layout.pair_of_row),
        ("num_live", layout.num_live),
        ("dout", layout.dout),
        ("partials", layout.partials),
    ] {
        if offset >= layout.bytes {
            bail!(
                "rule {:?}: {what} scratch offset {offset} is outside the {} B layout",
                rule.id,
                layout.bytes
            );
        }
    }
    let addr = |offset: u64| -> Result<u64> {
        arena.base.checked_add(offset).ok_or_else(|| {
            anyhow::anyhow!("rule {:?}: scratch address {offset:#x} overflows", rule.id)
        })
    };
    let gids = addr(layout.gids)?;
    let offs = addr(layout.offs)?;
    let rows_addr = addr(layout.rows)?;
    let pair_w = addr(layout.pair_w)?;
    let pair_of_row = addr(layout.pair_of_row)?;
    let num_live = addr(layout.num_live)?;
    let dout = addr(layout.dout)?;
    let partials = addr(layout.partials)?;

    let pairs = u32::try_from(total_pairs).map_err(|_| {
        anyhow::anyhow!(
            "rule {:?}: total_pairs {total_pairs} does not fit the u32 route argument",
            rule.id
        )
    })?;
    let experts = rule.geometry.experts;
    let hidden = rule.geometry.hidden;
    let inter = rule.geometry.inter;
    let topk = rule.geometry.topk;
    let world = rule.tp;
    let cap = experts.min(pairs);
    let tiles = pairs.div_ceil(16);
    let rows = pairs / topk;
    if tiles == 0 || rows == 0 {
        bail!("rule {:?}: zero-sized target grid", rule.id);
    }

    let src = &chain.source;
    let route = Node {
        catalog: targets[0] as u64,
        grid: [1, 1, 1],
        block: [256, 1, 1],
        shared: 0,
        args: vec![
            src.topk_ids.to_le_bytes().to_vec(),
            src.topk_w.to_le_bytes().to_vec(),
            gids.to_le_bytes().to_vec(),
            offs.to_le_bytes().to_vec(),
            rows_addr.to_le_bytes().to_vec(),
            pair_w.to_le_bytes().to_vec(),
            pair_of_row.to_le_bytes().to_vec(),
            num_live.to_le_bytes().to_vec(),
            experts.to_le_bytes().to_vec(),
            pairs.to_le_bytes().to_vec(),
        ],
        slots: Vec::new(),
    };
    debug_assert_eq!(route.args.len(), ROUTE_WIDTHS.len());

    // `num_live + 4` is the second u32 word the route writes (group count):
    // `num_live` is a byte address, so the next word is four bytes, not one.
    // A block past the live groups must see zero and exit instead of reading
    // an uninitialised `gids[g]`.
    let grouped = grouped_args(gids, offs, rows_addr, cap, tiles, num_live + 4);
    let gateup = Node {
        catalog: targets[1] as u64,
        grid: [u64::from(cap), u64::from(tiles), u64::from(world)],
        block: [128, 1, 1],
        shared: 0,
        args: vec![
            src.a8.to_le_bytes().to_vec(),
            src.ascale.to_le_bytes().to_vec(),
            src.w13.to_le_bytes().to_vec(),
            src.sfb.to_le_bytes().to_vec(),
            grouped.clone(),
            src.hq.to_le_bytes().to_vec(),
            src.hs.to_le_bytes().to_vec(),
            inter.to_le_bytes().to_vec(),
            hidden.to_le_bytes().to_vec(),
            world.to_le_bytes().to_vec(),
        ],
        slots: Vec::new(),
    };
    debug_assert_eq!(gateup.args.len(), ROUTED_GATEUP_WIDTHS.len());

    if world == 1 {
        // TP1 replaces the package's phase2 node with one target that keeps
        // the package arithmetic (down, BF16 round, slot-order weighted sum)
        // but reads the route's pair map, so inactive rows do no down work.
        let phase2 = Node {
            catalog: targets[2] as u64,
            grid: [u64::from(rows), u64::from(hidden.div_ceil(128)), 1],
            block: [128, 1, 1],
            shared: 0,
            args: vec![
                src.hq.to_le_bytes().to_vec(),
                src.hs.to_le_bytes().to_vec(),
                src.w2.to_le_bytes().to_vec(),
                src.s2.to_le_bytes().to_vec(),
                src.topk_ids.to_le_bytes().to_vec(),
                pair_w.to_le_bytes().to_vec(),
                pair_of_row.to_le_bytes().to_vec(),
                num_live.to_le_bytes().to_vec(),
                src.y.to_le_bytes().to_vec(),
                hidden.to_le_bytes().to_vec(),
                inter.to_le_bytes().to_vec(),
                topk.to_le_bytes().to_vec(),
                pairs.to_le_bytes().to_vec(),
            ],
            slots: Vec::new(),
        };
        debug_assert_eq!(phase2.args.len(), ROUTED_PHASE2_WIDTHS.len());
        return Ok(vec![route, gateup, phase2]);
    }

    let down_out = if world == 2 { partials } else { dout };
    let mut down_args = vec![
        src.hq.to_le_bytes().to_vec(),
        src.hs.to_le_bytes().to_vec(),
        src.w2.to_le_bytes().to_vec(),
        src.s2.to_le_bytes().to_vec(),
        grouped,
        down_out.to_le_bytes().to_vec(),
        hidden.to_le_bytes().to_vec(),
        inter.to_le_bytes().to_vec(),
    ];
    if world == 2 {
        down_args.push(world.to_le_bytes().to_vec());
        down_args.push(pairs.to_le_bytes().to_vec());
    }
    let down = Node {
        catalog: targets[2] as u64,
        // `down_tp2_body` writes `partials[blockIdx.z * ...]` and `sum_body`
        // folds `world` planes; a `grid.z` of 1 leaves every rank but 0
        // uninitialised. The TP1 path returns above and never builds this node.
        grid: [u64::from(cap), u64::from(tiles), u64::from(world)],
        block: [128, 1, 1],
        shared: 0,
        args: down_args,
        slots: Vec::new(),
    };
    debug_assert_eq!(
        down.args.len(),
        if world == 2 {
            ROUTED_DOWN_TP2_WIDTHS.len()
        } else {
            ROUTED_DOWN_WIDTHS.len()
        }
    );

    let mut nodes = vec![route, gateup, down];
    if world == 2 {
        let sum = Node {
            catalog: targets[3] as u64,
            grid: [u64::from(pairs), u64::from(hidden.div_ceil(128)), 1],
            block: [128, 1, 1],
            shared: 0,
            args: vec![
                partials.to_le_bytes().to_vec(),
                dout.to_le_bytes().to_vec(),
                pairs.to_le_bytes().to_vec(),
                hidden.to_le_bytes().to_vec(),
                world.to_le_bytes().to_vec(),
            ],
            slots: Vec::new(),
        };
        debug_assert_eq!(sum.args.len(), ROUTED_SUM_WIDTHS.len());
        nodes.push(sum);
    }
    let scatter = Node {
        catalog: targets[targets.len() - 1] as u64,
        grid: [u64::from(rows), u64::from(hidden.div_ceil(128)), 1],
        block: [128, 1, 1],
        shared: 0,
        args: vec![
            dout.to_le_bytes().to_vec(),
            pair_w.to_le_bytes().to_vec(),
            pair_of_row.to_le_bytes().to_vec(),
            num_live.to_le_bytes().to_vec(),
            hidden.to_le_bytes().to_vec(),
            src.y.to_le_bytes().to_vec(),
            topk.to_le_bytes().to_vec(),
        ],
        slots: Vec::new(),
    };
    debug_assert_eq!(scatter.args.len(), ROUTED_SCATTER_WIDTHS.len());
    nodes.push(scatter);
    Ok(nodes)
}

// ---------------------------------------------------------------------------
// `symbol_replace`: one package node becomes one overlay node at the same
// address, with no argument remapping.
//
// The two kernels the rule names must carry exactly the same parameter ABI
// (`parameter_sizes`), so every argument the package node was launched with is
// also a valid argument for the target. That is what makes the substitution a
// pure arithmetic check: the dense node and the overlay target compute the
// same values from the same operands, and the only thing the rule contributes
// is the replacement kernel's launch shape.
//
// The launch is derived from the node's own scalar arguments: `grid.x` is
// `args[launch.rows_arg] * args[launch.history_arg]`, `grid.y`/`grid.z` are 1,
// and the block comes from the rule. The node's captured grid must already be
// that extent, so a source whose extent means something else is refused.
//
// Fail closed: an ABI mismatch, a null pointer, a zero or overflowing extent,
// a captured grid the rule cannot reproduce, a target with different widths,
// or an unknown `match` mode is an error for the whole graph. The caller keeps
// the package node.
// ---------------------------------------------------------------------------

pub(crate) const REPLACE_KIND: &str = "symbol_replace";

/// The node scalars the launch is derived from, and the target block.
#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ReplaceLaunch {
    pub rows_arg: usize,
    pub history_arg: usize,
    pub block: [u32; 3],
}

/// The signed `symbol_replace` rule.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct SymbolReplaceRule {
    pub id: String,
    pub kind: String,
    pub source: String,
    pub target: String,
    pub graphs: Vec<String>,
    #[serde(default = "default_match", rename = "match")]
    pub match_mode: String,
    /// Frozen parameter widths, pointers first (8) then scalars (4).
    pub parameter_sizes: Vec<u32>,
    pub launch: ReplaceLaunch,
}

impl SymbolReplaceRule {
    /// Widths must be a pointer prefix followed only by scalars, and the
    /// launch indices must name two of those scalars.
    pub(crate) fn widths_ok(&self) -> bool {
        let widths = self.parameter_sizes.as_slice();
        if widths.is_empty() {
            return false;
        }
        let Some(first_scalar) = widths.iter().position(|width| *width != 8) else {
            return false;
        };
        if first_scalar == 0 || widths[first_scalar..].iter().any(|width| *width != 4) {
            return false;
        }
        let last = widths.len() - 1;
        self.launch.rows_arg >= first_scalar
            && self.launch.rows_arg <= last
            && self.launch.history_arg >= first_scalar
            && self.launch.history_arg <= last
            && self.launch.rows_arg != self.launch.history_arg
            && self.launch.block.iter().all(|dim| *dim > 0)
    }
}

/// Replace every node the rule matches in `graph` with one target node.
/// Returns the number of nodes replaced (0 means the graph carries none of the
/// source function).
pub(crate) fn plan_symbol_replace(
    graph: &mut Graph,
    catalog: &[CatalogRow],
    target: usize,
    rule: &SymbolReplaceRule,
) -> Result<usize> {
    let widths = rule.parameter_sizes.as_slice();
    if !rule.widths_ok() {
        bail!(
            "rule {:?} parameter widths {:?} / launch {:?} are not a pointer-prefix ABI with two scalar launch arguments",
            rule.id,
            rule.parameter_sizes,
            rule.launch
        );
    }
    let target_row = catalog.get(target).ok_or_else(|| {
        anyhow::anyhow!("rule {:?} target index {target} is out of range", rule.id)
    })?;
    if target_row.kinds != widths {
        bail!(
            "rule {:?} target {} carries widths {:?}, expected the source ABI {widths:?}",
            rule.id,
            target_row.function,
            target_row.kinds
        );
    }
    let block: [u64; 3] = [
        u64::from(rule.launch.block[0]),
        u64::from(rule.launch.block[1]),
        u64::from(rule.launch.block[2]),
    ];
    let mut updates: Vec<(usize, u64)> = Vec::new();
    for (index, record) in graph.records.iter().enumerate() {
        let Record::Node(node) = record else {
            continue;
        };
        let Some(catalog_row) = row(catalog, node) else {
            continue;
        };
        let by_name = catalog_row.function == rule.source;
        let by_abi = rule.match_mode == "abi" && catalog_row.kinds == widths;
        let matches = match rule.match_mode.as_str() {
            "function" => by_name,
            "abi" => by_abi,
            "auto" => by_name || by_abi,
            other => bail!("rule {:?} has unknown match {other:?}", rule.id),
        };
        if !matches {
            continue;
        }
        if catalog_row.kinds != widths {
            bail!(
                "rule {:?} node {index} carries widths {:?}, expected the frozen source ABI {widths:?}",
                rule.id,
                catalog_row.kinds
            );
        }
        if node.args.len() != widths.len() {
            bail!(
                "rule {:?} node {index} carries {} arguments, expected {}",
                rule.id,
                node.args.len(),
                widths.len()
            );
        }
        for (arg, width) in widths.iter().enumerate() {
            if *width == 8 && pointer(&node.args, arg).is_none() {
                bail!(
                    "rule {:?} node {index} argument {arg} is a null pointer",
                    rule.id
                );
            }
        }
        let rows = scalar(&node.args, rule.launch.rows_arg)
            .ok_or_else(|| anyhow::anyhow!("rule {:?}: rows argument is not a u32", rule.id))?;
        let history = scalar(&node.args, rule.launch.history_arg)
            .ok_or_else(|| anyhow::anyhow!("rule {:?}: history argument is not a u32", rule.id))?;
        let total = u64::from(rows)
            .checked_mul(u64::from(history))
            .ok_or_else(|| anyhow::anyhow!("rule {:?}: rows*history overflows u64", rule.id))?;
        if rows == 0 || history == 0 || total == 0 {
            bail!(
                "rule {:?} node {index} has rows={rows} history={history}",
                rule.id
            );
        }
        if node.grid != [total, 1, 1] {
            bail!(
                "rule {:?} node {index} captured grid {:?} != rows*history [{total}, 1, 1]",
                rule.id,
                node.grid
            );
        }
        updates.push((index, total));
    }
    let count = updates.len();
    if count == 0 {
        return Ok(0);
    }
    // A one-for-one replacement keeps every record index, argument, slot and
    // edge: mutate the validated nodes in place with zero args/slots clones.
    let target_cat = target as u64;
    for (index, total) in updates {
        let Record::Node(node) = &mut graph.records[index] else {
            unreachable!("validated node index");
        };
        node.catalog = target_cat;
        node.grid = [total, 1, 1];
        node.block = block;
        node.shared = 0;
    }
    Ok(count)
}

#[cfg(test)]
#[rustfmt::skip]
mod tests;
