//! The live half: select launches, snapshot their pointer arguments before and
//! after, and publish one record per selected node.
//!
//! Everything here is a no-op until [`Config::from_env`] has seen
//! `EMBER_CAPTURE`; the session calls `note_node`/`register_exec` while building
//! a graph, and the driver hook calls [`LiveCapture::before_launch`] and one of
//! [`LiveCapture::after_sync`] / [`LiveCapture::after_event_sync`].
//!
//! Bytes are captured per allocation, from the allocation base. An interior
//! pointer therefore keeps the bytes below it, N arguments into one buffer are
//! read once, and a replay restores the whole allocation instead of zeroing the
//! region a kernel might read beneath its argument.

use anyhow::{bail, Context, Result};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Mutex;

use crate::record::{
    AllocationRecord, ArgRecord, DigestArg, DigestRecord, NodeRef, PackageRef, PointerRecord,
    RangeRecord, Record, DIGEST_FORMAT, FORMAT,
};
use crate::{parse_env_u64, sha256_hex, ADDRESS_FLOOR, DEFAULT_MAX_BYTES};

pub const ENV_CAPTURE: &str = "EMBER_CAPTURE";
pub const ENV_CAPTURE_DIR: &str = "EMBER_CAPTURE_DIR";
pub const ENV_UNKNOWN_BYTES: &str = "EMBER_CAPTURE_UNKNOWN_BYTES";
pub const ENV_WINDOWS: &str = "EMBER_CAPTURE_WINDOWS";
pub const ENV_ARG_MAX_BYTES: &str = "EMBER_CAPTURE_ARG_MAX_BYTES";
pub const ENV_DIGEST: &str = "EMBER_CAPTURE_DIGEST";

/// A windowed read of a reservation splits a failed range down to this
/// granularity to find mapped pages. Successful large ranges are read whole.
const READ_GRANULE: u64 = 4096;

/// A range selection larger than this is refused rather than expanded.
const MAX_RANGE_NODES: u64 = 4096;

/// One `graph:node[:occurrence][@launch=K[,K...]]` selection from
/// `EMBER_CAPTURE`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Selection {
    pub graph: String,
    pub node: NodeSelector,
    /// Which matching node in `graph` to capture, zero-based. Default 0: the
    /// first attention node, for example, when the same kernel runs 40 times.
    pub occurrence: u64,
    /// Zero-based launches of `graph` to capture. Default `[0]`: the graph's
    /// first launch after boot. `@launch=3,4,5` captures three launches in one
    /// process.
    pub launches: Vec<u64>,
    /// True when `@launch=` was written. Directory naming uses it to keep a
    /// launch-selected record apart from a default first-launch record.
    pub launch_explicit: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NodeSelector {
    /// Kernel ordinal inside the graph.
    Ordinal(u64),
    /// Catalog function name (the entry name a package kernel is launched by).
    Function(String),
    /// Every kernel node in the graph; used to fingerprint a whole graph.
    All,
}

impl Selection {
    pub fn parse(text: &str) -> Result<Self> {
        let items = split_items(text)?;
        if items.len() != 1 {
            bail!(
                "{ENV_CAPTURE}={text:?} names {} selections; use parse_list",
                items.len()
            );
        }
        let item = &items[0];
        let (core, launches, launch_explicit) = split_launch(item)?;
        let mut selections = parse_one(item, core, launches, launch_explicit)?;
        if selections.len() != 1 {
            bail!(
                "{ENV_CAPTURE}={text:?} expands to {} selections",
                selections.len()
            );
        }
        Ok(selections.remove(0))
    }

    /// Parse a comma- or semicolon-separated list. An ordinal range
    /// (`decode8:71-73`) expands to one selection per ordinal, so a bisect over
    /// N nodes is one boot. `@launch=3,4,5` attaches to the preceding
    /// selection and is counted per graph from 0 after boot.
    pub fn parse_list(text: &str) -> Result<Vec<Self>> {
        let items = split_items(text)?;
        let mut out = Vec::new();
        for item in &items {
            let (core, launches, launch_explicit) = split_launch(item)?;
            out.extend(parse_one(item, core, launches, launch_explicit)?);
        }
        Ok(out)
    }

    fn matches(&self, node: &NodeSpec) -> bool {
        match &self.node {
            NodeSelector::Ordinal(ordinal) => node.ordinal == *ordinal,
            NodeSelector::Function(name) => node.function == *name || node.entry == *name,
            NodeSelector::All => true,
        }
    }

    /// `graph:node[:occurrence]`, without the launch attribute.
    pub fn describe_node(&self) -> String {
        let node = match &self.node {
            NodeSelector::Ordinal(ordinal) => format!("#{ordinal}"),
            NodeSelector::Function(name) => name.clone(),
            NodeSelector::All => "*".to_string(),
        };
        if self.occurrence == 0 {
            format!("{}:{node}", self.graph)
        } else {
            format!("{}:{node}:{}", self.graph, self.occurrence)
        }
    }

    pub fn describe(&self) -> String {
        let base = self.describe_node();
        if self.launch_explicit {
            let launches = self
                .launches
                .iter()
                .map(u64::to_string)
                .collect::<Vec<_>>()
                .join(",");
            format!("{base}@launch={launches}")
        } else {
            base
        }
    }
}

/// Split `EMBER_CAPTURE` on its top-level separators. Commas inside
/// `@launch=3,4,5` are part of the launch list: a following token joins that
/// list while it is a bare number.
fn split_items(text: &str) -> Result<Vec<String>> {
    let tokens: Vec<&str> = text
        .split([',', ';'])
        .map(str::trim)
        .filter(|item| !item.is_empty())
        .collect();
    if tokens.is_empty() {
        bail!("{ENV_CAPTURE} names no selection");
    }
    let mut items = Vec::new();
    let mut current = String::new();
    let mut in_launches = false;
    for token in tokens {
        if current.is_empty() {
            current.push_str(token);
            in_launches = token.contains("@launch=");
        } else if in_launches && token.parse::<u64>().is_ok() {
            current.push(',');
            current.push_str(token);
        } else {
            items.push(std::mem::take(&mut current));
            current.push_str(token);
            in_launches = token.contains("@launch=");
        }
    }
    if !current.is_empty() {
        items.push(current);
    }
    Ok(items)
}

/// Split the optional `@launch=` attribute from one selection.
fn split_launch(item: &str) -> Result<(&str, Vec<u64>, bool)> {
    let mut attributes = item.split('@');
    let core = attributes.next().unwrap_or("").trim();
    let attributes: Vec<&str> = attributes.collect();
    if attributes.is_empty() {
        return Ok((core, vec![0], false));
    }
    if attributes.len() > 1 {
        bail!("{ENV_CAPTURE}={item:?} has more than one @ attribute");
    }
    let attribute = attributes[0].trim();
    let (name, value) = attribute
        .split_once('=')
        .ok_or_else(|| anyhow::anyhow!("{ENV_CAPTURE}={item:?}: @{attribute} needs =K"))?;
    if name.trim() != "launch" {
        bail!("{ENV_CAPTURE}={item:?}: unknown attribute @{name}");
    }
    let mut launches = Vec::new();
    for value in value.split(',') {
        let value = value.trim();
        if value.is_empty() {
            bail!("{ENV_CAPTURE}={item:?}: @launch= names an empty launch");
        }
        let launch = value
            .parse::<u64>()
            .with_context(|| format!("{ENV_CAPTURE}={item:?}: launch {value:?} is not a number"))?;
        if launches.contains(&launch) {
            bail!("{ENV_CAPTURE}={item:?}: launch {launch} is named twice");
        }
        launches.push(launch);
    }
    Ok((core, launches, true))
}

fn parse_one(
    item: &str,
    core: &str,
    launches: Vec<u64>,
    launch_explicit: bool,
) -> Result<Vec<Selection>> {
    let mut parts = core.splitn(3, ':');
    let graph = parts.next().unwrap_or("").trim();
    if graph.is_empty() {
        bail!("{ENV_CAPTURE}={item:?} has no graph name");
    }
    let node = parts
        .next()
        .map(str::trim)
        .filter(|node| !node.is_empty())
        .ok_or_else(|| {
            anyhow::anyhow!("{ENV_CAPTURE}={item:?} has no node ordinal or kernel name")
        })?;
    let occurrence = match parts.next().map(str::trim) {
        None | Some("") => 0,
        Some(value) => value.parse::<u64>().with_context(|| {
            format!("{ENV_CAPTURE}={item:?}: occurrence {value:?} is not a number")
        })?,
    };
    if node == "*" {
        if occurrence != 0 {
            bail!("{ENV_CAPTURE}={item:?}: * selects every node and takes no occurrence");
        }
        return Ok(vec![Selection {
            graph: graph.to_string(),
            node: NodeSelector::All,
            occurrence: 0,
            launches,
            launch_explicit,
        }]);
    }
    if let Some((start, end)) = ordinal_range(node) {
        if end < start {
            bail!("{ENV_CAPTURE}={item:?}: range {start}-{end} runs backwards");
        }
        if end - start + 1 > MAX_RANGE_NODES {
            bail!(
                "{ENV_CAPTURE}={item:?}: range {start}-{end} names more than \
                 {MAX_RANGE_NODES} nodes"
            );
        }
        return Ok((start..=end)
            .map(|ordinal| Selection {
                graph: graph.to_string(),
                node: NodeSelector::Ordinal(ordinal),
                occurrence,
                launches: launches.clone(),
                launch_explicit,
            })
            .collect());
    }
    let node = match node.parse::<u64>() {
        Ok(ordinal) => NodeSelector::Ordinal(ordinal),
        Err(_) => NodeSelector::Function(node.to_string()),
    };
    Ok(vec![Selection {
        graph: graph.to_string(),
        node,
        occurrence,
        launches,
        launch_explicit,
    }])
}

fn ordinal_range(node: &str) -> Option<(u64, u64)> {
    let (start, end) = node.split_once('-')?;
    if start.is_empty() || end.is_empty() {
        return None;
    }
    let start = start.parse::<u64>().ok()?;
    let end = end.parse::<u64>().ok()?;
    Some((start, end))
}

/// One `argument:offset:length` window from `EMBER_CAPTURE_WINDOWS`.
///
/// The offset is relative to the argument's pointer value, which is what a
/// caller that knows "the first 8 rows start here" can name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WindowSpec {
    pub arg: usize,
    pub offset: u64,
    pub length: u64,
}

impl WindowSpec {
    pub fn parse_list(text: &str) -> Result<Vec<Self>> {
        let mut out = Vec::new();
        for item in text
            .split([',', ';'])
            .map(str::trim)
            .filter(|i| !i.is_empty())
        {
            let mut parts = item.split(':');
            let arg = parts
                .next()
                .ok_or_else(|| anyhow::anyhow!("{ENV_WINDOWS}={item:?} has no argument index"))?
                .trim()
                .parse::<usize>()
                .with_context(|| {
                    format!("{ENV_WINDOWS}={item:?}: argument index is not a number")
                })?;
            let offset = parts
                .next()
                .ok_or_else(|| anyhow::anyhow!("{ENV_WINDOWS}={item:?} has no offset"))
                .and_then(parse_number)?;
            let length = parts
                .next()
                .ok_or_else(|| anyhow::anyhow!("{ENV_WINDOWS}={item:?} has no length"))
                .and_then(parse_number)?;
            if parts.next().is_some() {
                bail!("{ENV_WINDOWS}={item:?} has more than three fields");
            }
            if length == 0 {
                bail!("{ENV_WINDOWS}={item:?}: length 0 names no bytes");
            }
            if out.iter().any(|window: &WindowSpec| window.arg == arg) {
                bail!("{ENV_WINDOWS}={item:?}: argument {arg} has two windows");
            }
            out.push(Self {
                arg,
                offset,
                length,
            });
        }
        Ok(out)
    }
}

fn parse_env_flag(name: &str) -> Result<bool> {
    match std::env::var(name) {
        Ok(value) => match value.trim().to_ascii_lowercase().as_str() {
            "" | "0" | "false" | "no" | "off" => Ok(false),
            "1" | "true" | "yes" | "on" => Ok(true),
            other => bail!("{name}={other:?} is not a boolean (use 1 or 0)"),
        },
        Err(std::env::VarError::NotPresent) => Ok(false),
        Err(error) => bail!("{name}: {error}"),
    }
}

fn parse_number(value: &str) -> Result<u64> {
    let value = value.trim();
    let parsed = match value
        .strip_prefix("0x")
        .or_else(|| value.strip_prefix("0X"))
    {
        Some(hex) => u64::from_str_radix(hex, 16),
        None => value.parse::<u64>(),
    };
    parsed.with_context(|| format!("{value:?} is not a byte number"))
}

/// One allocation the session mapped, already resolved to its owning device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RegionKind {
    Device,
    MappedHost,
    Peer,
}

impl RegionKind {
    pub fn as_str(self) -> &'static str {
        match self {
            RegionKind::Device => "device",
            RegionKind::MappedHost => "mapped-host",
            RegionKind::Peer => "peer",
        }
    }
}

#[derive(Debug, Clone)]
pub struct Region {
    pub name: String,
    pub base: u64,
    pub size: u64,
    pub kind: RegionKind,
    /// Owning device; for a peer view this is the other rank's device.
    pub device: i32,
}

#[derive(Debug, Clone)]
pub struct NodeSpec {
    pub ordinal: u64,
    pub catalog: u64,
    pub module: String,
    pub function: String,
    pub entry: String,
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub shared: u32,
    pub args: Vec<Vec<u8>>,
}

/// Everything the startup parser needs. `None` from [`Config::from_env`] is
/// the off position.
#[derive(Debug, Clone)]
pub struct Config {
    pub selections: Vec<Selection>,
    pub output_dir: PathBuf,
    pub unknown_bytes: Option<u64>,
    pub max_bytes: u64,
    pub arg_max_bytes: Option<u64>,
    pub windows: Vec<WindowSpec>,
    /// Write only per-argument SHA-256 digests, not the before/after bytes.
    pub digest: bool,
    pub device: i32,
    pub package: PackageRef,
}

impl Config {
    /// Parse the capture environment. `world` means the process runs several
    /// ranks; each rank then writes under its own subdirectory so four rank
    /// threads with one environment do not race for `record.json`.
    pub fn from_env(
        package: PackageRef,
        device: i32,
        rank: u32,
        world: bool,
    ) -> Result<Option<Self>> {
        let raw = match std::env::var(ENV_CAPTURE) {
            Ok(value) if !value.trim().is_empty() => value,
            Ok(_) => return Ok(None),
            Err(std::env::VarError::NotPresent) => return Ok(None),
            Err(error) => bail!("{ENV_CAPTURE}: {error}"),
        };
        let selections = Selection::parse_list(&raw)?;
        let dir = std::env::var(ENV_CAPTURE_DIR)
            .map(|dir| dir.trim().to_string())
            .ok()
            .filter(|dir| !dir.is_empty())
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "{ENV_CAPTURE} is set but {ENV_CAPTURE_DIR} names no output directory"
                )
            })?;
        let mut output_dir = PathBuf::from(dir);
        if world {
            output_dir = output_dir.join(format!("rank{rank}"));
        }
        let unknown_bytes = parse_env_u64(ENV_UNKNOWN_BYTES)?;
        let max_bytes = DEFAULT_MAX_BYTES;
        let arg_max_bytes = parse_env_u64(ENV_ARG_MAX_BYTES)?;
        if arg_max_bytes == Some(0) {
            bail!("{ENV_ARG_MAX_BYTES}=0 cannot capture any pointer");
        }
        if let Some(cap) = arg_max_bytes {
            if cap > max_bytes {
                bail!(
                    "{ENV_ARG_MAX_BYTES}={cap} is above the {max_bytes}-byte capture ceiling; \
                     lower the per-argument cap"
                );
            }
        }
        let windows = match std::env::var(ENV_WINDOWS) {
            Ok(value) if !value.trim().is_empty() => WindowSpec::parse_list(&value)?,
            _ => Vec::new(),
        };
        let digest = parse_env_flag(ENV_DIGEST)?;
        Ok(Some(Self {
            selections,
            output_dir,
            unknown_bytes,
            max_bytes,
            arg_max_bytes,
            windows,
            digest,
            device,
            package,
        }))
    }

    pub fn window(&self, arg: usize) -> Option<WindowSpec> {
        self.windows
            .iter()
            .copied()
            .find(|window| window.arg == arg)
    }

    /// Largest byte range one allocation may capture when no window names it.
    fn capture_limit(&self) -> u64 {
        self.arg_max_bytes
            .unwrap_or(self.max_bytes)
            .min(self.max_bytes)
    }
}

/// A device read used by the live capture. The production implementation is a
/// `Cuda` handle plus the peer contexts; tests use a byte map.
pub trait Reader {
    fn read(&self, device: i32, address: u64, length: usize) -> Result<Vec<u8>>;
}

struct GraphSpec {
    name: String,
    nodes: Vec<NodeSpec>,
}

struct PendingAllocation {
    record: AllocationRecord,
    before: Vec<u8>,
}

enum NodeSnapshot {
    Full {
        allocations: Vec<PendingAllocation>,
        args: Vec<ArgRecord>,
    },
    Digest(PendingDigest),
}

struct PendingNode {
    selection: usize,
    launch_slot: usize,
    dir: PathBuf,
    node: NodeSpec,
    snapshot: NodeSnapshot,
}

struct PendingDigest {
    args: Vec<PendingDigestArg>,
    groups: Vec<Group>,
}

struct PendingDigestArg {
    record: DigestArg,
    /// Window start, the base of the digest group this argument joined.
    base: u64,
    /// Window start relative to its group's base.
    group_offset: u64,
}

struct Pending {
    stream: u64,
    graph: String,
    launch_index: u64,
    device: i32,
    nodes: Vec<PendingNode>,
}

#[derive(Default)]
struct Inner {
    modules: HashMap<String, String>,
    graphs: HashMap<u64, GraphSpec>,
    execs: HashMap<u64, u64>,
    launches: HashMap<u64, u64>,
    pending: Option<Pending>,
    /// One flag per `Config::selections` entry and per launch in its
    /// `launches` list; true once that record is saved.
    captured: Vec<Vec<bool>>,
    refusal: Option<String>,
}

/// The recorder. One per session (one per rank); the driver hook calls it from
/// the launching thread.
pub struct LiveCapture {
    config: Config,
    regions: Vec<Region>,
    /// Sorted `(base, end, orig_index)` over non-empty regions for O(log R)
    /// lookup when `regions_disjoint` holds.
    region_index: Vec<(u64, u64, usize)>,
    regions_disjoint: bool,
    /// Sorted, merged non-overlapping `[base, end)` reservation spans for
    /// O(log V) membership checks.
    merged_reservations: Vec<(u64, u64)>,
    /// Pre-indexed selection indices per graph name so `before_launch` checks
    /// only selections targeting the launching graph.
    selections_by_graph: HashMap<String, Vec<usize>>,
    inner: Mutex<Inner>,
}

/// One pointer argument's resolved allocation and requested window.
struct Candidate {
    device: i32,
    base: u64,
    size: u64,
    size_known: bool,
    name: String,
    memory: String,
    fallback: bool,
    ranges: Vec<RangeRecord>,
}

struct Group {
    device: i32,
    base: u64,
    size: u64,
    size_known: bool,
    name: String,
    memory: String,
    fallback: bool,
    ranges: Vec<RangeRecord>,
    members: Vec<usize>,
}

impl Group {
    fn extent(&self) -> u64 {
        let ranges = self.ranges.last().map(RangeRecord::end).unwrap_or(0);
        ranges.max(if self.size_known { self.size } else { 0 })
    }
}

impl LiveCapture {
    pub fn new(config: Config, regions: Vec<Region>, reservations: Vec<(u64, u64)>) -> Self {
        let captured = config
            .selections
            .iter()
            .map(|selection| vec![false; selection.launches.len()])
            .collect();
        let mut selections_by_graph: HashMap<String, Vec<usize>> = HashMap::new();
        for (index, selection) in config.selections.iter().enumerate() {
            selections_by_graph
                .entry(selection.graph.clone())
                .or_default()
                .push(index);
        }
        let mut region_index: Vec<(u64, u64, usize)> = regions
            .iter()
            .enumerate()
            .filter(|(_, r)| r.size != 0)
            .map(|(idx, r)| (r.base, r.base.saturating_add(r.size), idx))
            .collect();
        region_index.sort_unstable_by_key(|&(base, _, idx)| (base, idx));
        let regions_disjoint = region_index.windows(2).all(|pair| pair[0].1 <= pair[1].0);
        let mut sorted_res: Vec<(u64, u64)> = reservations
            .into_iter()
            .filter(|&(_, size)| size != 0)
            .map(|(base, size)| (base, base.saturating_add(size)))
            .collect();
        sorted_res.sort_unstable_by_key(|&(base, _)| base);
        let mut merged_reservations: Vec<(u64, u64)> = Vec::with_capacity(sorted_res.len());
        for (base, end) in sorted_res {
            match merged_reservations.last_mut() {
                Some(last) if base <= last.1 => last.1 = last.1.max(end),
                _ => merged_reservations.push((base, end)),
            }
        }
        Self {
            config,
            regions,
            region_index,
            regions_disjoint,
            merged_reservations,
            selections_by_graph,
            inner: Mutex::new(Inner {
                captured,
                ..Inner::default()
            }),
        }
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    /// Hash and remember a decrypted cubin under its logical module name.
    pub fn register_module(&self, name: &str, image: &[u8]) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.modules.insert(name.to_string(), sha256_hex(image));
    }

    /// Register one graph node. Called once per node while the graph is built;
    /// `args` is the exact argument list handed to the driver (after any
    /// runtime patch), so a replay reconstructs the launch, not the catalog
    /// record it came from.
    pub fn note_node(&self, graph: u64, graph_name: &str, node: NodeSpec) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(spec) = inner.graphs.get(&graph) {
            if spec.name != graph_name {
                // One driver graph id cannot be two package graphs; refuse the
                // capture rather than filing nodes under the wrong name.
                let existing = spec.name.clone();
                inner.refusal = Some(format!(
                    "graph id {graph} was registered as both {existing} and {graph_name}"
                ));
                return;
            }
        }
        let spec = inner.graphs.entry(graph).or_insert_with(|| GraphSpec {
            name: graph_name.to_string(),
            nodes: Vec::new(),
        });
        spec.nodes.push(node);
    }

    /// Associate the instantiated executable with its graph.
    pub fn register_exec(&self, exec: u64, graph: u64) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.execs.insert(exec, graph);
    }

    /// Snapshot the selected nodes' inputs on a selected launch. Returns the
    /// launch index captured, or `None` when this launch is not selected.
    ///
    /// Launches are counted per graph from 0 after boot. A selection without
    /// `@launch=` selects launch 0, preserving the round-2 behaviour; a list
    /// (`@launch=3,4,5`) captures each named launch in one process.
    pub fn before_launch(
        &self,
        exec: u64,
        stream: u64,
        reader: &dyn Reader,
    ) -> Result<Option<u64>> {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let Some(&graph_id) = inner.execs.get(&exec) else {
            return Ok(None);
        };
        let Some(graph_name) = inner.graphs.get(&graph_id).map(|graph| graph.name.clone()) else {
            return Ok(None);
        };
        let Some(graph_selections) = self.selections_by_graph.get(&graph_name) else {
            return Ok(None);
        };
        if let Some(reason) = &inner.refusal {
            bail!("capture refused: {reason}");
        }
        if let Some(pending) = &inner.pending {
            // Any later launch of a watched graph can overwrite the buffers a
            // capture is still waiting to re-read, even when that launch is
            // not itself selected.
            let reason = format!(
                "graph {} was launched again before the capture of its launch {} synchronised; \
                 the buffers it recorded can no longer be trusted",
                pending.graph, pending.launch_index
            );
            inner.refusal = Some(reason.clone());
            bail!("capture refused: {reason}");
        }
        let launch_index = {
            let counter = inner.launches.entry(graph_id).or_insert(0);
            let current = *counter;
            *counter += 1;
            current
        };
        let targets: Vec<(usize, usize)> = graph_selections
            .iter()
            .filter_map(|&index| {
                let selection = &self.config.selections[index];
                let slot = selection
                    .launches
                    .iter()
                    .position(|launch| *launch == launch_index)?;
                (!inner.captured[index][slot]).then_some((index, slot))
            })
            .collect();
        if targets.is_empty() {
            return Ok(None);
        }
        let Some(graph) = inner.graphs.get(&graph_id) else {
            return Ok(None);
        };
        let mut selected_nodes = Vec::new();
        for (selection_index, launch_slot) in targets {
            let selection = &self.config.selections[selection_index];
            if matches!(selection.node, NodeSelector::All) {
                if graph.nodes.is_empty() {
                    let reason = format!("graph {} has no kernel nodes", graph.name);
                    inner.refusal = Some(reason.clone());
                    bail!("capture refused: {reason}");
                }
                if graph.nodes.len() as u64 > MAX_RANGE_NODES {
                    let reason = format!(
                        "graph {} has {} kernel nodes, more than the {MAX_RANGE_NODES}-node \
                         selection limit; name an ordinal range instead",
                        graph.name,
                        graph.nodes.len()
                    );
                    inner.refusal = Some(reason.clone());
                    bail!("capture refused: {reason}");
                }
                for node in &graph.nodes {
                    selected_nodes.push((selection_index, launch_slot, node.clone()));
                }
                continue;
            }
            let matches: Vec<&NodeSpec> = graph
                .nodes
                .iter()
                .filter(|node| selection.matches(node))
                .collect();
            if matches.is_empty() {
                // A selection that names the right graph but no node in it is
                // almost always a misspelt entry or an ordinal from another
                // build. Name the candidates once instead of failing silently.
                let mut distinct: Vec<(String, u64, usize)> = Vec::new();
                let mut distinct_index: HashMap<&str, usize> = HashMap::new();
                for node in &graph.nodes {
                    if let Some(&pos) = distinct_index.get(node.entry.as_str()) {
                        distinct[pos].2 += 1;
                    } else {
                        distinct_index.insert(node.entry.as_str(), distinct.len());
                        distinct.push((node.entry.clone(), node.ordinal, 1));
                    }
                }
                let candidates = distinct
                    .iter()
                    .take(64)
                    .map(|(entry, ordinal, count)| format!("#{ordinal} {entry} x{count}"))
                    .collect::<Vec<_>>()
                    .join(", ");
                let reason = format!(
                    "no node in graph {} matches {}; {} distinct kernel(s): {}",
                    graph.name,
                    selection.describe(),
                    distinct.len(),
                    candidates
                );
                inner.refusal = Some(reason.clone());
                bail!("capture refused: {reason}");
            }
            let occurrence = usize::try_from(selection.occurrence).unwrap_or(usize::MAX);
            if occurrence >= matches.len() {
                let reason = format!(
                    "{} matches {} node(s) in graph {}, not occurrence {}; use 0..{}",
                    selection.describe(),
                    matches.len(),
                    graph.name,
                    selection.occurrence,
                    matches.len() - 1
                );
                inner.refusal = Some(reason.clone());
                bail!("capture refused: {reason}");
            }
            selected_nodes.push((selection_index, launch_slot, matches[occurrence].clone()));
        }
        let mut nodes = Vec::with_capacity(selected_nodes.len());
        let mut used_dirs: std::collections::HashSet<PathBuf> =
            std::collections::HashSet::with_capacity(selected_nodes.len());
        for (selection_index, launch_slot, node) in selected_nodes {
            let snapshot = if self.config.digest {
                match self.snapshot_digest(&node, reader) {
                    Ok(digest) => NodeSnapshot::Digest(digest),
                    Err(error) => {
                        inner.refusal = Some(format!("{error:#}"));
                        return Err(error);
                    }
                }
            } else {
                match self.snapshot_node(&node, reader) {
                    Ok((allocations, args)) => NodeSnapshot::Full { allocations, args },
                    Err(error) => {
                        inner.refusal = Some(format!("{error:#}"));
                        return Err(error);
                    }
                }
            };
            let selection = &self.config.selections[selection_index];
            let dir = self.node_dir(&graph_name, &node, selection, launch_index, &used_dirs);
            used_dirs.insert(dir.clone());
            nodes.push(PendingNode {
                selection: selection_index,
                launch_slot,
                dir,
                node,
                snapshot,
            });
        }
        inner.pending = Some(Pending {
            stream,
            graph: graph_name,
            launch_index,
            device: self.config.device,
            nodes,
        });
        Ok(Some(launch_index))
    }

    /// Take the after-images once the launch's stream has synchronised and
    /// publish every selected record. Returns the directories written.
    pub fn after_sync(&self, stream: u64, reader: &dyn Reader) -> Result<Vec<PathBuf>> {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let Some(pending) = inner.pending.as_ref() else {
            return Ok(Vec::new());
        };
        if pending.stream != stream {
            return Ok(Vec::new());
        }
        let pending = inner.pending.take().expect("checked above");
        self.finish(pending, reader, &mut inner)
    }

    /// Take the after-images after any synchronisation completed on the
    /// launching thread. The `ember-cuda` hook records an event on the launch
    /// stream and waits for it before calling this, so a decode step that is
    /// event-synced rather than stream-synced still writes its record.
    pub fn after_event_sync(&self, reader: &dyn Reader) -> Result<Vec<PathBuf>> {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let Some(pending) = inner.pending.take() else {
            return Ok(Vec::new());
        };
        self.finish(pending, reader, &mut inner)
    }

    fn finish(
        &self,
        pending: Pending,
        reader: &dyn Reader,
        inner: &mut Inner,
    ) -> Result<Vec<PathBuf>> {
        if inner.refusal.is_some() {
            // A refusal after the before-images were taken (an overlapping
            // launch, for example) means the after-images can no longer be
            // trusted. Drop the pending capture instead of publishing it.
            return Ok(Vec::new());
        }
        let result = self.finish_records(pending, reader, inner);
        if let Err(error) = &result {
            inner.refusal = Some(format!("{error:#}"));
        }
        result
    }

    fn finish_records(
        &self,
        pending: Pending,
        reader: &dyn Reader,
        inner: &mut Inner,
    ) -> Result<Vec<PathBuf>> {
        let mut written = Vec::with_capacity(pending.nodes.len());
        for pending_node in pending.nodes {
            let PendingNode {
                selection,
                launch_slot,
                dir,
                node,
                snapshot,
            } = pending_node;
            let module_sha256 = inner.modules.get(&node.module).cloned();
            match snapshot {
                NodeSnapshot::Full {
                    mut allocations,
                    args,
                } => {
                    let mut after_images = Vec::with_capacity(allocations.len());
                    for allocation in &allocations {
                        let mut after = vec![0u8; allocation.record.captured as usize];
                        for range in &allocation.record.ranges {
                            let bytes = read_range_from(
                                reader,
                                &allocation.record.device,
                                allocation.record.base,
                                &allocation.record.name,
                                range,
                                "after-image",
                            )
                            .with_context(|| {
                                format!(
                                    "reading after-image for allocation {} of node {}",
                                    allocation.record.index, node.ordinal
                                )
                            })?;
                            let start = range.offset as usize;
                            after[start..start + bytes.len()].copy_from_slice(&bytes);
                        }
                        after_images.push(after);
                    }
                    let mut before_images = Vec::with_capacity(allocations.len());
                    for allocation in allocations.iter_mut() {
                        let index = allocation.record.index;
                        allocation.record.before = format!("bytes/alloc{index:03}.before.bin");
                        allocation.record.before_sha256 = sha256_hex(&allocation.before);
                        allocation.record.after = format!("bytes/alloc{index:03}.after.bin");
                        allocation.record.after_sha256 = sha256_hex(&after_images[index]);
                        before_images.push(std::mem::take(&mut allocation.before));
                    }
                    let record = Record {
                        format: FORMAT.to_string(),
                        created_unix: std::time::SystemTime::now()
                            .duration_since(std::time::UNIX_EPOCH)
                            .map(|d| d.as_secs())
                            .unwrap_or(0),
                        graph: pending.graph.clone(),
                        occurrence: self.config.selections[selection].occurrence,
                        launch_index: pending.launch_index,
                        device: pending.device,
                        package: self.config.package.clone(),
                        node: node_ref(&node, module_sha256),
                        allocations: allocations
                            .into_iter()
                            .map(|allocation| allocation.record)
                            .collect(),
                        args,
                    };
                    record.save(&before_images, &after_images, &dir)?;
                }
                NodeSnapshot::Digest(digest) => {
                    let arguments = finish_digest(digest, reader)?;
                    let record = DigestRecord {
                        format: DIGEST_FORMAT.to_string(),
                        graph: pending.graph.clone(),
                        launch_index: pending.launch_index,
                        device: pending.device,
                        package_id: self.config.package.package_id.clone(),
                        node: node_ref(&node, module_sha256),
                        arguments,
                    };
                    record.save(&dir)?;
                }
            }
            inner.captured[selection][launch_slot] = true;
            written.push(dir);
        }
        Ok(written)
    }

    /// Diagnostic explanation for a capture that never wrote a record.
    pub fn pending_reason(&self) -> Option<String> {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pending) = &inner.pending {
            return Some(format!(
                "graph {} launch {} was captured but its stream never synchronised; no record \
                 was written",
                pending.graph, pending.launch_index
            ));
        }
        let mut missing = Vec::new();
        for (selection, captured) in self.config.selections.iter().zip(&inner.captured) {
            for (slot, done) in captured.iter().enumerate() {
                if !done {
                    missing.push(format!(
                        "{}@launch={}",
                        selection.describe_node(),
                        selection.launches[slot]
                    ));
                }
            }
        }
        if missing.is_empty() {
            None
        } else {
            Some(format!(
                "selection(s) {} never matched a completed graph launch; no record was written",
                missing.join(", ")
            ))
        }
    }

    /// Record why a later launch will not be captured. Used by the session when
    /// the driver hook itself reports a read failure.
    pub fn disable(&self, reason: impl Into<String>) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.refusal = Some(reason.into());
    }

    /// The refusal reason, if capture stopped.
    pub fn refusal(&self) -> Option<String> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .refusal
            .clone()
    }

    /// Whether every selected launch is captured (or the capture was refused).
    pub fn finished(&self) -> bool {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.pending.is_none()
            && (inner.refusal.is_some()
                || inner
                    .captured
                    .iter()
                    .all(|captured| captured.iter().all(|done| *done)))
    }

    /// The stream whose launch is waiting for an after-image.
    pub fn pending_stream(&self) -> Option<u64> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pending
            .as_ref()
            .map(|pending| pending.stream)
    }

    fn node_dir(
        &self,
        graph: &str,
        node: &NodeSpec,
        selection: &Selection,
        launch: u64,
        used_dirs: &std::collections::HashSet<PathBuf>,
    ) -> PathBuf {
        if self.config.selections.len() == 1
            && selection.launches.len() == 1
            && !matches!(selection.node, NodeSelector::All)
        {
            return self.config.output_dir.clone();
        }
        let mut base = format!("{}-{:04}-{}", slug(graph), node.ordinal, slug(&node.entry));
        if selection.launch_explicit {
            base = format!("{base}-launch{launch}");
        }
        let mut dir = self.config.output_dir.join(&base);
        let mut suffix = 2;
        while used_dirs.contains(&dir) {
            dir = self.config.output_dir.join(format!("{base}-{suffix}"));
            suffix += 1;
        }
        dir
    }

    fn mode_for(&self, value: u64) -> Option<Region> {
        self.region_for(value).cloned()
    }

    fn snapshot_node(
        &self,
        node: &NodeSpec,
        reader: &dyn Reader,
    ) -> Result<(Vec<PendingAllocation>, Vec<ArgRecord>)> {
        let mut candidates: Vec<Candidate> = Vec::new();
        let mut pointers: Vec<Option<(usize, u64)>> = vec![None; node.args.len()];
        for (index, bytes) in node.args.iter().enumerate() {
            let width = u32::try_from(bytes.len())
                .map_err(|_| anyhow::anyhow!("argument {index} is wider than u32"))?;
            if width != 8 {
                continue;
            }
            let value = u64::from_le_bytes(bytes.as_slice().try_into().expect("width 8"));
            let window = self.config.window(index);
            let limit = self.config.capture_limit();
            let resolved = match self.mode_for(value) {
                Some(region) => {
                    let end = region
                        .base
                        .checked_add(region.size)
                        .ok_or_else(|| anyhow::anyhow!("allocation {} overflows", region.name))?;
                    Some((region, true, end))
                }
                None if window.is_some() => Some((
                    unknown_region(&format!("argument-{index}"), value, self.config.device),
                    false,
                    0,
                )),
                None if value >= ADDRESS_FLOOR
                    && (self.config.unknown_bytes.is_some() || self.in_reservation(value)) =>
                {
                    Some((
                        unknown_region(&format!("argument-{index}"), value, self.config.device),
                        false,
                        0,
                    ))
                }
                None => None,
            };
            let Some((region, size_known, region_end)) = resolved else {
                continue;
            };
            let offset = value - region.base;
            let (start, end, fallback) = match window {
                Some(window) => {
                    let start = offset.checked_add(window.offset).ok_or_else(|| {
                        anyhow::anyhow!("argument {index}: window offset overflows")
                    })?;
                    let end = start.checked_add(window.length).ok_or_else(|| {
                        anyhow::anyhow!("argument {index}: window length overflows")
                    })?;
                    if size_known && end > region_end {
                        bail!(
                            "capture refused: argument {index} window {}+{} ends {end:#x} beyond \
                             {} ({region_end:#x})",
                            window.offset,
                            window.length,
                            region.name
                        );
                    }
                    if end > limit {
                        bail!(
                            "capture refused: argument {index} window {}+{} ends at {end}, above \
                             the {limit}-byte per-argument capture cap; raise {ENV_ARG_MAX_BYTES} \
                             for a larger window",
                            window.offset,
                            window.length
                        );
                    }
                    (start, end, !size_known)
                }
                None if size_known => {
                    if region.size > limit && self.config.arg_max_bytes.is_none() {
                        bail!(
                            "capture refused: {} is {} B, above the {limit}-byte ceiling; set \
                             {ENV_ARG_MAX_BYTES} to capture a prefix, set \
                             {ENV_WINDOWS}={index}:offset:length for the rows that matter",
                            region.name,
                            region.size
                        );
                    }
                    let end = region.size.min(limit);
                    if offset >= end {
                        bail!(
                            "capture refused: argument {index} points {offset} B into {} but the \
                             {end}-byte capture cap stops before it; set \
                             {ENV_WINDOWS}={index}:offset:length for the rows that matter, or \
                             raise {ENV_ARG_MAX_BYTES}",
                            region.name
                        );
                    }
                    (0, end, false)
                }
                None => {
                    let length = self.config.unknown_bytes.ok_or_else(|| {
                        anyhow::anyhow!(
                            "capture refused: argument {index} is {value:#x}, inside no \
                             allocation; set {ENV_WINDOWS}={index}:offset:length or \
                             {ENV_UNKNOWN_BYTES} to name its length"
                        )
                    })?;
                    if length > limit {
                        bail!(
                            "capture refused: argument {index} would capture {length} B, above \
                             the {limit}-byte per-argument cap; raise {ENV_ARG_MAX_BYTES}"
                        );
                    }
                    (0, length, true)
                }
            };
            if end <= start {
                bail!("capture refused: argument {index} captures no bytes");
            }
            let range = RangeRecord {
                offset: start,
                length: end - start,
            };
            let device = region.device;
            let base = region.base;
            let candidate = Candidate {
                device,
                base,
                size: if size_known { region.size } else { end },
                size_known,
                name: region.name,
                memory: region.kind.as_str().to_string(),
                fallback,
                ranges: vec![range],
            };
            let candidate_index = candidates.len();
            candidates.push(candidate);
            pointers[index] = Some((candidate_index, end - offset));
        }

        let groups = group_candidates(candidates);
        let mut group_of = HashMap::new();
        for (group_index, group) in groups.iter().enumerate() {
            for &member in &group.members {
                group_of.insert(member, group_index);
            }
        }
        let mut allocations = Vec::with_capacity(groups.len());
        for (index, mut group) in groups.into_iter().enumerate() {
            let mut ranges = std::mem::take(&mut group.ranges);
            merge_ranges(&mut ranges);
            if group.size_known {
                if let Some(end) = ranges.last().map(RangeRecord::end) {
                    if end > group.size {
                        bail!(
                            "capture refused: allocation {} ranges end at {end} beyond its {} B",
                            group.name,
                            group.size
                        );
                    }
                }
            }
            let (ranges, unmapped, before) = if group.fallback {
                read_mapped(reader, &group, &ranges)?
            } else {
                read_whole(reader, &group, &ranges)?
            };
            if ranges.is_empty() {
                bail!(
                    "capture refused: allocation {} has no readable bytes in {}+{}",
                    group.name,
                    group.base,
                    group.extent()
                );
            }
            let captured = ranges.last().map(RangeRecord::end).unwrap_or(0);
            let size = if group.size_known {
                group.size
            } else {
                captured
            };
            allocations.push(PendingAllocation {
                record: AllocationRecord {
                    index,
                    device: group.device,
                    base: group.base,
                    size,
                    size_known: group.size_known,
                    name: group.name,
                    memory: group.memory,
                    captured,
                    ranges,
                    unmapped,
                    before: String::new(),
                    before_sha256: String::new(),
                    after: String::new(),
                    after_sha256: String::new(),
                },
                before,
            });
        }

        let mut args = Vec::with_capacity(node.args.len());
        for (index, bytes) in node.args.iter().enumerate() {
            let width = u32::try_from(bytes.len())
                .map_err(|_| anyhow::anyhow!("argument {index} is wider than u32"))?;
            let pointer = match pointers[index] {
                Some((candidate_index, requested_extent)) => {
                    let group_index = *group_of.get(&candidate_index).ok_or_else(|| {
                        anyhow::anyhow!("argument {index}: allocation grouping lost its candidate")
                    })?;
                    let allocation = &allocations[group_index].record;
                    let value = u64::from_le_bytes(bytes.as_slice().try_into().expect("width 8"));
                    let offset = value - allocation.base;
                    if offset >= allocation.captured {
                        bail!(
                            "capture refused: argument {index} at {value:#x} is above the \
                             {}-byte readable part of {}",
                            allocation.captured,
                            allocation.name
                        );
                    }
                    let extent = requested_extent.min(allocation.captured - offset);
                    if extent == 0 {
                        bail!(
                            "capture refused: argument {index} at {value:#x} has no readable bytes"
                        );
                    }
                    Some(PointerRecord {
                        value,
                        device: allocation.device,
                        allocation: group_index,
                        offset,
                        extent,
                    })
                }
                None => None,
            };
            args.push(ArgRecord {
                index,
                width,
                bytes: hex::encode(bytes),
                pointer,
            });
        }
        Ok((allocations, args))
    }

    /// Read each pointer argument's window and keep only its SHA-256. The
    /// window starts at the pointer for a whole-allocation argument, or at
    /// `pointer + offset` for a caller window, and is bounded by the
    /// per-argument cap. No before or after bytes are retained.
    fn snapshot_digest(&self, node: &NodeSpec, reader: &dyn Reader) -> Result<PendingDigest> {
        let mut candidates: Vec<Candidate> = Vec::new();
        let mut args: Vec<PendingDigestArg> = Vec::new();
        for (index, bytes) in node.args.iter().enumerate() {
            let width = u32::try_from(bytes.len())
                .map_err(|_| anyhow::anyhow!("argument {index} is wider than u32"))?;
            if width != 8 {
                continue;
            }
            let value = u64::from_le_bytes(bytes.as_slice().try_into().expect("width 8"));
            let window = self.config.window(index);
            let limit = self.config.capture_limit();
            let resolved = match self.mode_for(value) {
                Some(region) => {
                    let end = region
                        .base
                        .checked_add(region.size)
                        .ok_or_else(|| anyhow::anyhow!("allocation {} overflows", region.name))?;
                    Some((region, true, end))
                }
                None if window.is_some() => Some((
                    unknown_region(&format!("argument-{index}"), value, self.config.device),
                    false,
                    0,
                )),
                None if value >= ADDRESS_FLOOR
                    && (self.config.unknown_bytes.is_some() || self.in_reservation(value)) =>
                {
                    Some((
                        unknown_region(&format!("argument-{index}"), value, self.config.device),
                        false,
                        0,
                    ))
                }
                None => None,
            };
            let Some((region, size_known, region_end)) = resolved else {
                continue;
            };
            let (start, length, offset, fallback) = match window {
                Some(window) => {
                    let start = value.checked_add(window.offset).ok_or_else(|| {
                        anyhow::anyhow!("argument {index}: window offset overflows")
                    })?;
                    let end = start.checked_add(window.length).ok_or_else(|| {
                        anyhow::anyhow!("argument {index}: window length overflows")
                    })?;
                    if size_known && end > region_end {
                        bail!(
                            "capture refused: argument {index} window {}+{} ends {end:#x} beyond \
                             {} ({region_end:#x})",
                            window.offset,
                            window.length,
                            region.name
                        );
                    }
                    if window.length > limit {
                        bail!(
                            "capture refused: argument {index} window length {} is above the \
                             {limit}-byte per-argument digest cap; raise {ENV_ARG_MAX_BYTES} \
                             for a larger window",
                            window.length
                        );
                    }
                    (start, window.length, start - region.base, !size_known)
                }
                None if size_known => {
                    let length = (region_end - value).min(limit);
                    if length == 0 {
                        bail!(
                            "capture refused: argument {index} at {value:#x} has no bytes before \
                             the end of {}",
                            region.name
                        );
                    }
                    (value, length, value - region.base, false)
                }
                None => {
                    let length = self.config.unknown_bytes.ok_or_else(|| {
                        anyhow::anyhow!(
                            "capture refused: argument {index} is {value:#x}, inside no \
                             allocation; set {ENV_WINDOWS}={index}:offset:length or \
                             {ENV_UNKNOWN_BYTES} to name its length"
                        )
                    })?;
                    if length > limit {
                        bail!(
                            "capture refused: argument {index} would hash {length} B, above the \
                             {limit}-byte per-argument digest cap; raise {ENV_ARG_MAX_BYTES}"
                        );
                    }
                    (value, length, 0, true)
                }
            };
            if length == 0 {
                bail!("capture refused: argument {index} hashes no bytes");
            }
            candidates.push(Candidate {
                device: region.device,
                base: start,
                size: length,
                size_known: false,
                name: region.name,
                memory: region.kind.as_str().to_string(),
                fallback,
                ranges: vec![RangeRecord { offset: 0, length }],
            });
            args.push(PendingDigestArg {
                record: DigestArg {
                    index,
                    width,
                    offset,
                    length,
                    before_sha256: String::new(),
                    after_sha256: String::new(),
                },
                base: start,
                group_offset: 0,
            });
        }

        let mut groups = group_candidates(candidates);
        for group in &mut groups {
            let mut ranges = std::mem::take(&mut group.ranges);
            merge_ranges(&mut ranges);
            let (ranges, _unmapped, before) = if group.fallback {
                read_mapped(reader, group, &ranges)?
            } else {
                read_whole(reader, group, &ranges)?
            };
            if ranges.is_empty() {
                bail!(
                    "capture refused: allocation {} has no readable bytes in {}+{}",
                    group.name,
                    group.base,
                    group.extent()
                );
            }
            group.ranges = ranges;
            let available_end = before.len() as u64;
            for &member in &group.members {
                let arg = &mut args[member];
                let shift = arg.base.checked_sub(group.base).ok_or_else(|| {
                    anyhow::anyhow!(
                        "argument {}: window starts before its digest group",
                        arg.record.index
                    )
                })?;
                let available = available_end.saturating_sub(shift);
                if available == 0 {
                    bail!(
                        "capture refused: argument {} has no readable bytes in {}",
                        arg.record.index,
                        group.name
                    );
                }
                let length = arg.record.length.min(available);
                let start = usize::try_from(shift).map_err(|_| {
                    anyhow::anyhow!("argument {}: offset is wider than usize", arg.record.index)
                })?;
                let end = start
                    + usize::try_from(length).map_err(|_| {
                        anyhow::anyhow!("argument {}: length is wider than usize", arg.record.index)
                    })?;
                arg.record.length = length;
                arg.group_offset = shift;
                arg.record.before_sha256 = sha256_hex(&before[start..end]);
            }
        }
        Ok(PendingDigest { args, groups })
    }

    fn region_for(&self, value: u64) -> Option<&Region> {
        if self.regions_disjoint {
            let idx = self
                .region_index
                .partition_point(|&(base, _, _)| base <= value);
            if idx == 0 {
                return None;
            }
            let &(base, end, orig_idx) = &self.region_index[idx - 1];
            return (value >= base && value < end).then(|| &self.regions[orig_idx]);
        }
        self.regions.iter().find(|region| {
            region.size != 0 && value >= region.base && value < region.base + region.size
        })
    }

    fn in_reservation(&self, value: u64) -> bool {
        let idx = self
            .merged_reservations
            .partition_point(|&(base, _)| base <= value);
        idx > 0 && value < self.merged_reservations[idx - 1].1
    }
}

/// Re-read each digest group once and fill every member argument's after hash.
fn finish_digest(digest: PendingDigest, reader: &dyn Reader) -> Result<Vec<DigestArg>> {
    let PendingDigest { mut args, groups } = digest;
    for group in &groups {
        let (_, _, after) = read_whole(reader, group, &group.ranges)?;
        for &member in &group.members {
            let arg = &mut args[member];
            let start = usize::try_from(arg.group_offset).map_err(|_| {
                anyhow::anyhow!(
                    "argument {}: digest offset is wider than usize",
                    arg.record.index
                )
            })?;
            let end = start
                + usize::try_from(arg.record.length).map_err(|_| {
                    anyhow::anyhow!(
                        "argument {}: digest length is wider than usize",
                        arg.record.index
                    )
                })?;
            if end > after.len() {
                bail!(
                    "capture refused: argument {} after-image is {} B, shorter than the {}-byte \
                     before-image in {}",
                    arg.record.index,
                    after.len(),
                    arg.record.length,
                    group.name
                );
            }
            arg.record.after_sha256 = sha256_hex(&after[start..end]);
        }
    }
    Ok(args.into_iter().map(|arg| arg.record).collect())
}

fn node_ref(node: &NodeSpec, module_sha256: Option<String>) -> NodeRef {
    NodeRef {
        ordinal: node.ordinal,
        catalog: node.catalog,
        module: node.module.clone(),
        module_sha256,
        function: node.function.clone(),
        entry: node.entry.clone(),
        grid: node.grid,
        block: node.block,
        shared: node.shared,
    }
}

fn unknown_region(name: &str, value: u64, device: i32) -> Region {
    Region {
        name: name.to_string(),
        base: value,
        size: 0,
        kind: RegionKind::Device,
        device,
    }
}

fn slug(text: &str) -> String {
    let mut out: String = text
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '-'
            }
        })
        .collect();
    out.truncate(48);
    out
}

fn group_candidates(candidates: Vec<Candidate>) -> Vec<Group> {
    let mut order: Vec<usize> = (0..candidates.len()).collect();
    order.sort_by_key(|&index| (candidates[index].device, candidates[index].base));
    let mut groups: Vec<Group> = Vec::new();
    for candidate_index in order {
        let candidate = &candidates[candidate_index];
        // Candidates are visited in non-decreasing `(device, base)` order.
        // Once a new group starts on a device, every earlier group on that
        // device ended at or before the new group's base and can never match a
        // subsequent candidate; only the most recently opened group can match.
        let matches_last = groups.last().is_some_and(|group| {
            group.device == candidate.device
                && candidate.base >= group.base
                && (candidate.base - group.base) < group.extent()
        });
        let is_new = !matches_last;
        if is_new {
            groups.push(Group {
                device: candidate.device,
                base: candidate.base,
                size: candidate.size,
                size_known: candidate.size_known,
                name: candidate.name.clone(),
                memory: candidate.memory.clone(),
                fallback: candidate.fallback,
                ranges: Vec::new(),
                members: Vec::new(),
            });
        }
        let group = groups.last_mut().expect("group exists");
        if !is_new {
            let start = candidate.base - group.base;
            if candidate.size_known {
                group.size = group.size.max(candidate.size + start);
            }
            group.size_known &= candidate.size_known;
            group.fallback |= candidate.fallback;
        }
        let shift = candidate.base - group.base;
        group
            .ranges
            .extend(candidate.ranges.iter().map(|range| RangeRecord {
                offset: range.offset + shift,
                length: range.length,
            }));
        group.members.push(candidate_index);
    }
    groups
}

fn merge_ranges(ranges: &mut Vec<RangeRecord>) {
    ranges.sort_by_key(|range| range.offset);
    let mut merged: Vec<RangeRecord> = Vec::with_capacity(ranges.len());
    for range in ranges.drain(..) {
        match merged.last_mut() {
            Some(last) if range.offset <= last.end() => {
                let end = last.end().max(range.end());
                last.length = end - last.offset;
            }
            _ => merged.push(range),
        }
    }
    *ranges = merged;
}

fn read_whole(
    reader: &dyn Reader,
    group: &Group,
    ranges: &[RangeRecord],
) -> Result<(Vec<RangeRecord>, Vec<RangeRecord>, Vec<u8>)> {
    let captured = ranges.last().map(RangeRecord::end).unwrap_or(0);
    let mut data = vec![0u8; usize::try_from(captured).unwrap_or(usize::MAX)];
    for range in ranges {
        let bytes = read_range(reader, group, range, "before-image")?;
        let start = range.offset as usize;
        data[start..start + bytes.len()].copy_from_slice(&bytes);
    }
    Ok((ranges.to_vec(), Vec::new(), data))
}

fn read_range(
    reader: &dyn Reader,
    group: &Group,
    range: &RangeRecord,
    which: &str,
) -> Result<Vec<u8>> {
    read_range_from(reader, &group.device, group.base, &group.name, range, which)
}

fn read_range_from(
    reader: &dyn Reader,
    device: &i32,
    base: u64,
    name: &str,
    range: &RangeRecord,
    which: &str,
) -> Result<Vec<u8>> {
    let address = base
        .checked_add(range.offset)
        .ok_or_else(|| anyhow::anyhow!("{which}: allocation {name} address overflows"))?;
    let length = usize::try_from(range.length)
        .map_err(|_| anyhow::anyhow!("{which}: range is wider than usize"))?;
    reader.read(*device, address, length).with_context(|| {
        format!(
            "{which} for {name} at {address:#x} ({} B, device {device})",
            range.length
        )
    })
}

/// Read the readable subranges of `ranges`, recording the rest as unmapped.
/// A failed range is halved only when it is larger than [`READ_GRANULE`], so a
/// window that crosses one reservation hole costs `O(log n)` reads.
fn read_mapped(
    reader: &dyn Reader,
    group: &Group,
    ranges: &[RangeRecord],
) -> Result<(Vec<RangeRecord>, Vec<RangeRecord>, Vec<u8>)> {
    let mut mapped: Vec<(u64, Vec<u8>)> = Vec::new();
    let mut unmapped: Vec<RangeRecord> = Vec::new();
    let mut first_error: Option<anyhow::Error> = None;
    for range in ranges {
        probe(
            reader,
            group,
            range.offset,
            range.length,
            &mut mapped,
            &mut unmapped,
            &mut first_error,
        );
    }
    if mapped.is_empty() {
        let error = first_error
            .map(|error| format!("{error:#}"))
            .unwrap_or_else(|| "no byte was readable".to_string());
        bail!(
            "capture refused: allocation {}: none of the requested ranges is readable: {error}",
            group.name
        );
    }
    mapped.sort_by_key(|(offset, _)| *offset);
    let captured = mapped
        .iter()
        .map(|(offset, bytes)| offset + bytes.len() as u64)
        .max()
        .unwrap_or(0);
    let mut data = vec![0u8; captured as usize];
    let mut read_ranges: Vec<RangeRecord> = Vec::new();
    for (offset, bytes) in mapped {
        let start = offset as usize;
        data[start..start + bytes.len()].copy_from_slice(&bytes);
        match read_ranges.last_mut() {
            Some(last) if last.offset + last.length == offset => {
                last.length += bytes.len() as u64;
            }
            _ => read_ranges.push(RangeRecord {
                offset,
                length: bytes.len() as u64,
            }),
        }
    }
    merge_ranges(&mut unmapped);
    Ok((read_ranges, unmapped, data))
}

#[allow(clippy::too_many_arguments)]
fn probe(
    reader: &dyn Reader,
    group: &Group,
    offset: u64,
    length: u64,
    mapped: &mut Vec<(u64, Vec<u8>)>,
    unmapped: &mut Vec<RangeRecord>,
    first_error: &mut Option<anyhow::Error>,
) {
    let range = RangeRecord { offset, length };
    match read_range(reader, group, &range, "before-image") {
        Ok(bytes) => mapped.push((offset, bytes)),
        Err(error) if length > READ_GRANULE => {
            if first_error.is_none() {
                *first_error = Some(error);
            }
            let half = length / 2;
            probe(reader, group, offset, half, mapped, unmapped, first_error);
            probe(
                reader,
                group,
                offset + half,
                length - half,
                mapped,
                unmapped,
                first_error,
            );
        }
        Err(error) => {
            if first_error.is_none() {
                *first_error = Some(error);
            }
            unmapped.push(range);
        }
    }
}

#[cfg(test)]
#[rustfmt::skip]
mod tests;

#[cfg(test)]
mod live_index_parity_tests {
    use super::*;

    fn test_config() -> Config {
        Config {
            selections: Vec::new(),
            output_dir: PathBuf::from("/tmp/ember-capture-parity-test"),
            unknown_bytes: None,
            max_bytes: DEFAULT_MAX_BYTES,
            arg_max_bytes: None,
            windows: Vec::new(),
            digest: false,
            device: 0,
            package: PackageRef {
                path: "pkg.safetensors".into(),
                package_id: "00".repeat(32),
                format: 2,
                rank: 0,
            },
        }
    }

    fn make_region(name: &str, base: u64, size: u64) -> Region {
        Region {
            name: name.to_string(),
            base,
            size,
            kind: RegionKind::Device,
            device: 0,
        }
    }

    #[test]
    fn region_for_and_in_reservation_match_linear_scan() {
        // Disjoint regions + zero-size region + overlapping/adjacent/saturating reservations.
        let regions = vec![
            make_region("r_high", 0x8000, 0x1000),
            make_region("r_zero", 0x2000, 0),
            make_region("r_low", 0x1000, 0x1000),
            make_region("r_mid", 0x2000, 0x400),
        ];
        let reservations = vec![
            (0x2000, 0x1000),
            (0x1000, 0x1000),
            (0x2500, 0x1000),
            (0x5000, 0),
            (u64::MAX - 16, 64),
        ];
        let cap = LiveCapture::new(test_config(), regions.clone(), reservations.clone());
        assert!(cap.regions_disjoint);
        for probe in [
            0,
            0x0fff,
            0x1000,
            0x1fff,
            0x2000,
            0x23ff,
            0x2400,
            0x34ff,
            0x3500,
            0x5000,
            0x7fff,
            0x8000,
            0x8fff,
            0x9000,
            u64::MAX - 17,
            u64::MAX - 16,
            u64::MAX - 1,
        ] {
            let want_r = regions
                .iter()
                .find(|r| r.size != 0 && probe >= r.base && probe < r.base.saturating_add(r.size))
                .map(|r| r.name.as_str());
            assert_eq!(
                cap.region_for(probe).map(|r| r.name.as_str()),
                want_r,
                "disjoint region probe={probe:#x}"
            );
            let want_res = reservations
                .iter()
                .any(|&(b, s)| s != 0 && probe >= b && probe < b.saturating_add(s));
            assert_eq!(
                cap.in_reservation(probe),
                want_res,
                "reservation probe={probe:#x}"
            );
        }

        // Overlapping regions fall back to first-match declaration order.
        let overlapping = vec![
            make_region("first_wide", 0x1000, 0x2000),
            make_region("second_narrow", 0x1500, 0x400),
        ];
        let cap = LiveCapture::new(test_config(), overlapping.clone(), Vec::new());
        assert!(!cap.regions_disjoint);
        for probe in [0x0fff, 0x1000, 0x1500, 0x18ff, 0x2fff, 0x3000] {
            let want = overlapping
                .iter()
                .find(|r| r.size != 0 && probe >= r.base && probe < r.base + r.size)
                .map(|r| r.name.as_str());
            assert_eq!(
                cap.region_for(probe).map(|r| r.name.as_str()),
                want,
                "overlapping probe={probe:#x}"
            );
        }
    }

    #[test]
    fn group_candidates_matches_naive_quadratic_oracle() {
        fn naive_group_candidates(candidates: Vec<Candidate>) -> Vec<Group> {
            let mut order: Vec<usize> = (0..candidates.len()).collect();
            order.sort_by_key(|&index| (candidates[index].device, candidates[index].base));
            let mut groups: Vec<Group> = Vec::new();
            for candidate_index in order {
                let candidate = &candidates[candidate_index];
                let shifted: Vec<RangeRecord> = candidate
                    .ranges
                    .iter()
                    .map(|range| RangeRecord {
                        offset: range.offset,
                        length: range.length,
                    })
                    .collect();
                let found = groups.iter().position(|group| {
                    if group.device != candidate.device || candidate.base < group.base {
                        return false;
                    }
                    let start = candidate.base - group.base;
                    start < group.extent()
                });
                let is_new = found.is_none();
                let group_index = found.unwrap_or_else(|| {
                    groups.push(Group {
                        device: candidate.device,
                        base: candidate.base,
                        size: candidate.size,
                        size_known: candidate.size_known,
                        name: candidate.name.clone(),
                        memory: candidate.memory.clone(),
                        fallback: candidate.fallback,
                        ranges: Vec::new(),
                        members: Vec::new(),
                    });
                    groups.len() - 1
                });
                let group = &mut groups[group_index];
                if !is_new {
                    let start = candidate.base - group.base;
                    if candidate.size_known {
                        group.size = group.size.max(candidate.size + start);
                    }
                    group.size_known &= candidate.size_known;
                    group.fallback |= candidate.fallback;
                }
                let shift = candidate.base - group.base;
                group
                    .ranges
                    .extend(shifted.into_iter().map(|range| RangeRecord {
                        offset: range.offset + shift,
                        length: range.length,
                    }));
                group.members.push(candidate_index);
            }
            groups
        }

        let make =
            |device: i32, base: u64, size: u64, size_known: bool, fallback: bool| Candidate {
                device,
                base,
                size,
                size_known,
                name: format!("c_{device}_{base:#x}"),
                memory: "device".into(),
                fallback,
                ranges: vec![RangeRecord {
                    offset: 0,
                    length: size.min(256),
                }],
            };

        let samples = vec![
            make(0, 0x1000, 0x400, true, false),
            make(0, 0x1200, 0x500, false, true),
            make(0, 0x1600, 0x100, true, false),
            make(0, 0x1800, 0x100, false, false),
            make(0, 0x1880, 0x200, true, true),
            make(1, 0x1000, 0x200, true, false),
            make(1, 0x1100, 0x300, true, false),
            make(1, 0x2000, 0x100, false, false),
            make(0, 0x1000, 0x100, false, false),
        ];

        let clone_samples = |src: &[Candidate]| -> Vec<Candidate> {
            src.iter()
                .map(|c| Candidate {
                    device: c.device,
                    base: c.base,
                    size: c.size,
                    size_known: c.size_known,
                    name: c.name.clone(),
                    memory: c.memory.clone(),
                    fallback: c.fallback,
                    ranges: c.ranges.clone(),
                })
                .collect()
        };

        let got = group_candidates(clone_samples(&samples));
        let want = naive_group_candidates(samples);
        assert_eq!(got.len(), want.len());
        for (g, w) in got.iter().zip(&want) {
            assert_eq!(g.device, w.device);
            assert_eq!(g.base, w.base);
            assert_eq!(g.size, w.size);
            assert_eq!(g.size_known, w.size_known);
            assert_eq!(g.name, w.name);
            assert_eq!(g.memory, w.memory);
            assert_eq!(g.fallback, w.fallback);
            assert_eq!(g.ranges, w.ranges);
            assert_eq!(g.members, w.members);
        }
    }

    #[test]
    fn node_dir_deduplicates_collisions_with_hash_set() {
        let cap = LiveCapture::new(test_config(), Vec::new(), Vec::new());
        let selection = Selection::parse("decode:0").unwrap();
        let node = NodeSpec {
            ordinal: 0,
            catalog: 0,
            module: "m0".into(),
            function: "k0".into(),
            entry: "k0".into(),
            grid: [1, 1, 1],
            block: [1, 1, 1],
            shared: 0,
            args: Vec::new(),
        };
        let mut used = std::collections::HashSet::new();
        let d0 = cap.node_dir("decode", &node, &selection, 0, &used);
        used.insert(d0.clone());
        let d1 = cap.node_dir("decode", &node, &selection, 0, &used);
        used.insert(d1.clone());
        let d2 = cap.node_dir("decode", &node, &selection, 0, &used);
        assert_ne!(d0, d1);
        assert_ne!(d1, d2);
        assert!(d1.to_string_lossy().ends_with("-2"));
        assert!(d2.to_string_lossy().ends_with("-3"));
    }
}
