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
pub const ENV_MAX_BYTES: &str = "EMBER_CAPTURE_MAX_BYTES";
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
        let max_bytes = parse_env_u64(ENV_MAX_BYTES)?.unwrap_or(DEFAULT_MAX_BYTES);
        if max_bytes == 0 {
            bail!("{ENV_MAX_BYTES}=0 cannot capture any pointer");
        }
        let arg_max_bytes = parse_env_u64(ENV_ARG_MAX_BYTES)?;
        if arg_max_bytes == Some(0) {
            bail!("{ENV_ARG_MAX_BYTES}=0 cannot capture any pointer");
        }
        if let Some(cap) = arg_max_bytes {
            if cap > max_bytes {
                bail!(
                    "{ENV_ARG_MAX_BYTES}={cap} is above {ENV_MAX_BYTES}={max_bytes}; \
                     raise {ENV_MAX_BYTES} or lower the per-argument cap"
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
    reservations: Vec<(u64, u64)>,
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
        Self {
            config,
            regions,
            reservations,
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
        if !self
            .config
            .selections
            .iter()
            .any(|selection| selection.graph == graph_name)
        {
            return Ok(None);
        }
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
        let targets: Vec<(usize, usize)> = self
            .config
            .selections
            .iter()
            .enumerate()
            .filter_map(|(index, selection)| {
                if selection.graph != graph_name {
                    return None;
                }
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
                for node in &graph.nodes {
                    match distinct
                        .iter_mut()
                        .find(|(entry, _, _)| *entry == node.entry)
                    {
                        Some((_, _, count)) => *count += 1,
                        None => distinct.push((node.entry.clone(), node.ordinal, 1)),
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
            let dir = self.node_dir(&graph_name, &node, selection, launch_index, &nodes);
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
        pending: &[PendingNode],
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
        while pending.iter().any(|other| other.dir == dir) {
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
                             (and {ENV_MAX_BYTES}) for a larger window",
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
                             {ENV_WINDOWS}={index}:offset:length for the rows that matter, or \
                             raise {ENV_MAX_BYTES}",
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
                             the {limit}-byte per-argument cap; raise {ENV_ARG_MAX_BYTES} (and \
                             {ENV_MAX_BYTES})"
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
                             (and {ENV_MAX_BYTES}) for a larger window",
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
                             {limit}-byte per-argument digest cap; raise {ENV_ARG_MAX_BYTES} \
                             (and {ENV_MAX_BYTES})"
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
        self.regions.iter().find(|region| {
            region.size != 0 && value >= region.base && value < region.base + region.size
        })
    }

    fn in_reservation(&self, value: u64) -> bool {
        self.reservations
            .iter()
            .any(|(base, size)| value >= *base && value < base.saturating_add(*size))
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
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    #[derive(Default)]
    struct Fake {
        memory: BTreeMap<(i32, u64), Vec<u8>>,
        reads: std::cell::Cell<usize>,
    }

    impl Fake {
        fn with(device: i32, base: u64, bytes: &[u8]) -> Self {
            let mut fake = Self::default();
            fake.add(device, base, bytes);
            fake
        }

        fn add(&mut self, device: i32, base: u64, bytes: &[u8]) {
            self.memory.insert((device, base), bytes.to_vec());
        }

        fn set(&mut self, device: i32, base: u64, bytes: &[u8]) {
            self.memory.insert((device, base), bytes.to_vec());
        }

        fn reads(&self) -> usize {
            self.reads.get()
        }
    }

    impl Reader for Fake {
        fn read(&self, device: i32, address: u64, length: usize) -> Result<Vec<u8>> {
            self.reads.set(self.reads.get() + 1);
            for ((d, base), bytes) in &self.memory {
                if *d == device
                    && address >= *base
                    && address + length as u64 <= base + bytes.len() as u64
                {
                    let offset = (address - base) as usize;
                    return Ok(bytes[offset..offset + length].to_vec());
                }
            }
            bail!("fake device {device}: no bytes at {address:#x}+{length}")
        }
    }

    fn package() -> PackageRef {
        PackageRef {
            path: "/tmp/pkg".into(),
            package_id: "00".into(),
            format: 6,
            rank: 0,
        }
    }

    fn config(selection: &str, output_dir: PathBuf) -> Config {
        Config {
            selections: Selection::parse_list(selection).unwrap(),
            output_dir,
            unknown_bytes: None,
            max_bytes: 1 << 20,
            arg_max_bytes: None,
            windows: Vec::new(),
            digest: false,
            device: 0,
            package: package(),
        }
    }

    fn node(ordinal: u64, function: &str, arg: u64) -> NodeSpec {
        node_args(ordinal, function, &[arg])
    }

    fn node_args(ordinal: u64, function: &str, args: &[u64]) -> NodeSpec {
        NodeSpec {
            ordinal,
            catalog: 1,
            module: "module-3".into(),
            function: function.into(),
            entry: function.into(),
            grid: [1, 1, 1],
            block: [128, 1, 1],
            shared: 0,
            args: args.iter().map(|arg| arg.to_le_bytes().to_vec()).collect(),
        }
    }

    fn temp(name: &str) -> PathBuf {
        let path = std::env::temp_dir().join(format!(
            "ember-capture-live-{name}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&path);
        path
    }

    fn setup(
        selection: &str,
        dir: PathBuf,
        function: &str,
        arg: u64,
        region: Region,
    ) -> (LiveCapture, Fake) {
        let capture = LiveCapture::new(
            config(selection, dir),
            vec![region.clone()],
            vec![(region.base, region.size)],
        );
        capture.register_module("module-3", b"\x7fELF fake");
        capture.note_node(0x100, "decode8", node(5, function, arg));
        capture.register_exec(0x200, 0x100);
        let fake = Fake::with(region.device, region.base, &(0u8..=255).collect::<Vec<_>>());
        (capture, fake)
    }

    fn region() -> Region {
        Region {
            name: "device-3".into(),
            base: 0x1000,
            size: 256,
            kind: RegionKind::Device,
            device: 0,
        }
    }

    #[test]
    fn one_selected_launch_writes_a_record_with_both_images() {
        let dir = temp("record");
        let (capture, fake) = setup("decode8:kernel:0", dir.clone(), "kernel", 0x1000, region());
        assert_eq!(capture.before_launch(0x200, 7, &fake).unwrap(), Some(0));
        let written = capture.after_sync(7, &fake).unwrap();
        assert_eq!(written, vec![dir.clone()]);
        let loaded = Record::load(&dir).unwrap();
        let allocation = &loaded.record.allocations[0];
        assert_eq!(allocation.base, 0x1000);
        assert_eq!(allocation.size, 256);
        assert_eq!(allocation.captured, 256);
        assert_eq!(allocation.ranges.len(), 1);
        assert_eq!(loaded.record.args[0].pointer.as_ref().unwrap().extent, 256);
        assert_eq!(loaded.before_of(0).unwrap()[0], 0);
        assert_eq!(loaded.after_of(0).unwrap()[0], 0);
        assert_eq!(loaded.record.node.ordinal, 5);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn an_interior_pointer_records_the_whole_allocation_from_its_base() {
        let dir = temp("interior");
        let region = region();
        let capture = LiveCapture::new(
            config("decode8:kernel", dir.clone()),
            vec![region.clone()],
            vec![(region.base, region.size)],
        );
        capture.note_node(0x100, "decode8", node(0, "kernel", 0x1010));
        capture.register_exec(0x200, 0x100);
        let fake = Fake::with(0, 0x1000, &(0u8..=255).collect::<Vec<_>>());
        capture.before_launch(0x200, 7, &fake).unwrap();
        capture.after_sync(7, &fake).unwrap();
        let loaded = Record::load(&dir).unwrap();
        let pointer = loaded.record.args[0].pointer.as_ref().unwrap();
        assert_eq!(pointer.offset, 16);
        assert_eq!(pointer.extent, 240);
        assert_eq!(loaded.record.allocations[0].captured, 256);
        // The bytes below the pointer are part of the before-image.
        assert_eq!(loaded.allocation_before(0).unwrap()[0], 0);
        assert_eq!(loaded.before_of(0).unwrap()[0], 16);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn an_interior_pointer_replays_the_bytes_below_it() {
        let dir = temp("interior-replay");
        let region = region();
        let capture = LiveCapture::new(
            config("decode8:kernel", dir.clone()),
            vec![region.clone()],
            vec![(region.base, region.size)],
        );
        capture.note_node(0x100, "decode8", node(0, "kernel", 0x1010));
        capture.register_exec(0x200, 0x100);
        let fake = Fake::with(0, 0x1000, &(0u8..=255).collect::<Vec<_>>());
        capture.before_launch(0x200, 7, &fake).unwrap();
        capture.after_sync(7, &fake).unwrap();
        let loaded = Record::load(&dir).unwrap();
        let plans = crate::relocate::plan(&loaded).unwrap();
        assert_eq!(plans.len(), 1);
        assert_eq!(plans[0].data, (0u8..=255).collect::<Vec<_>>());
        let relocated = crate::relocate::apply(
            &loaded,
            &[crate::relocate::Assignment {
                device: 0,
                old_base: 0x1000,
                new_base: 0x9000,
                size: 256,
            }],
        )
        .unwrap();
        let pointer = u64::from_le_bytes(relocated.args[0][..8].try_into().unwrap());
        assert_eq!(pointer, 0x9010);
        let below = &plans[0].data[..16];
        assert_eq!(below, &(0u8..16).collect::<Vec<_>>());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn two_arguments_into_one_allocation_store_it_once() {
        let dir = temp("dedup-args");
        let region = region();
        let capture = LiveCapture::new(
            config("decode8:kernel", dir.clone()),
            vec![region.clone()],
            vec![(region.base, region.size)],
        );
        capture.note_node(
            0x100,
            "decode8",
            node_args(0, "kernel", &[0x1000, 0x1010, 0x1040]),
        );
        capture.register_exec(0x200, 0x100);
        let fake = Fake::with(0, 0x1000, &(0u8..=255).collect::<Vec<_>>());
        capture.before_launch(0x200, 7, &fake).unwrap();
        capture.after_sync(7, &fake).unwrap();
        let loaded = Record::load(&dir).unwrap();
        assert_eq!(loaded.record.allocations.len(), 1);
        assert_eq!(loaded.before.len(), 1);
        assert_eq!(loaded.record.args[1].pointer.as_ref().unwrap().offset, 16);
        assert_eq!(loaded.record.args[2].pointer.as_ref().unwrap().offset, 64);
        let files = std::fs::read_dir(dir.join("bytes")).unwrap().count();
        assert_eq!(files, 2, "one before and one after sidecar");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn peer_views_of_one_buffer_are_stored_once() {
        let dir = temp("dedup-peer");
        let mut region = region();
        region.size = 512;
        region.kind = RegionKind::Peer;
        region.device = 3;
        let capture = LiveCapture::new(
            config("decode8:kernel", dir.clone()),
            vec![region.clone()],
            vec![(region.base, region.size)],
        );
        let args: Vec<u64> = (0..34).map(|index| 0x1000 + index * 8).collect();
        capture.note_node(0x100, "decode8", node_args(0, "kernel", &args));
        capture.register_exec(0x200, 0x100);
        let fake = Fake::with(3, 0x1000, &[0xaa; 512]);
        capture.before_launch(0x200, 7, &fake).unwrap();
        capture.after_sync(7, &fake).unwrap();
        let loaded = Record::load(&dir).unwrap();
        assert_eq!(loaded.record.allocations.len(), 1);
        assert_eq!(loaded.record.allocations[0].device, 3);
        assert!(loaded
            .record
            .args
            .iter()
            .all(|arg| arg.pointer.as_ref().unwrap().device == 3));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn an_event_synced_launch_writes_the_record_without_stream_sync() {
        let dir = temp("event-sync");
        let (capture, fake) = setup("decode8:kernel", dir.clone(), "kernel", 0x1000, region());
        capture.before_launch(0x200, 7, &fake).unwrap();
        assert_eq!(capture.pending_stream(), Some(7));
        let written = capture.after_event_sync(&fake).unwrap();
        assert_eq!(written, vec![dir.clone()]);
        assert!(Record::load(&dir).is_ok());
        assert!(capture.pending_reason().is_none());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_pending_capture_makes_the_next_launch_refuse_loudly() {
        let dir = temp("pending-refuse");
        let (capture, fake) = setup("decode8:kernel", dir.clone(), "kernel", 0x1000, region());
        capture.before_launch(0x200, 7, &fake).unwrap();
        let error = capture.before_launch(0x200, 7, &fake).expect_err("refused");
        assert!(error.to_string().contains("synchronised"), "{error}");
        assert!(capture.refusal().is_some());
        assert!(!dir.exists());
        // The after-image would be read after the second launch, so the
        // already-taken before-image is dropped, not published.
        assert!(capture.after_sync(7, &fake).unwrap().is_empty());
        assert!(capture.after_event_sync(&fake).unwrap().is_empty());
        assert!(!dir.exists());
        assert!(capture.pending_reason().unwrap().contains("never matched"));
    }

    #[test]
    fn a_caller_window_captures_only_that_range() {
        let dir = temp("window");
        let mut config = config("decode8:kernel", dir.clone());
        config.unknown_bytes = None;
        config.windows = WindowSpec::parse_list("0:8:4").unwrap();
        let capture = LiveCapture::new(config, Vec::new(), vec![(0x2_0000_0000, 0x1000)]);
        capture.note_node(0x100, "decode8", node(0, "kernel", 0x2_0000_0000));
        capture.register_exec(0x200, 0x100);
        let mut memory = [0u8; 16];
        memory[8..12].copy_from_slice(&[7, 8, 9, 10]);
        let fake = Fake::with(0, 0x2_0000_0000, &memory);
        capture.before_launch(0x200, 7, &fake).unwrap();
        capture.after_sync(7, &fake).unwrap();
        let loaded = Record::load(&dir).unwrap();
        let allocation = &loaded.record.allocations[0];
        assert!(!allocation.size_known);
        assert_eq!(allocation.base, 0x2_0000_0000);
        assert_eq!(allocation.captured, 12);
        assert_eq!(
            allocation.ranges,
            vec![RangeRecord {
                offset: 8,
                length: 4
            }]
        );
        assert_eq!(&loaded.allocation_before(0).unwrap()[8..12], &[7, 8, 9, 10]);
        assert_eq!(loaded.record.args[0].pointer.as_ref().unwrap().extent, 12);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn unmapped_pages_inside_a_window_are_recorded_not_read() {
        let dir = temp("unmapped");
        let mut config = config("decode8:kernel", dir.clone());
        config.windows = WindowSpec::parse_list("0:0:8192").unwrap();
        let capture = LiveCapture::new(config, Vec::new(), vec![(0x2_0000_0000, 0x10000)]);
        capture.note_node(0x100, "decode8", node(0, "kernel", 0x2_0000_0000));
        capture.register_exec(0x200, 0x100);
        // Only the first 4 KiB page exists; the second half of the window is a
        // hole, as the real 1.56 GB state_pool has.
        let fake = Fake::with(0, 0x2_0000_0000, &[0x5a; 4096]);
        capture.before_launch(0x200, 7, &fake).unwrap();
        capture.after_sync(7, &fake).unwrap();
        let loaded = Record::load(&dir).unwrap();
        let allocation = &loaded.record.allocations[0];
        assert_eq!(
            allocation.ranges,
            vec![RangeRecord {
                offset: 0,
                length: 4096
            }]
        );
        assert_eq!(
            allocation.unmapped,
            vec![RangeRecord {
                offset: 4096,
                length: 4096
            }]
        );
        assert_eq!(allocation.captured, 4096);
        // The argument is clamped to the readable prefix.
        assert_eq!(loaded.record.args[0].pointer.as_ref().unwrap().extent, 4096);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_per_argument_cap_truncates_the_allocation_from_its_base() {
        let dir = temp("cap");
        let mut config = config("decode8:kernel", dir.clone());
        config.arg_max_bytes = Some(64);
        let region = region();
        let capture = LiveCapture::new(
            config,
            vec![region.clone()],
            vec![(region.base, region.size)],
        );
        capture.note_node(0x100, "decode8", node(0, "kernel", 0x1010));
        capture.register_exec(0x200, 0x100);
        let fake = Fake::with(0, 0x1000, &(0u8..=255).collect::<Vec<_>>());
        capture.before_launch(0x200, 7, &fake).unwrap();
        capture.after_sync(7, &fake).unwrap();
        let loaded = Record::load(&dir).unwrap();
        let allocation = &loaded.record.allocations[0];
        assert_eq!(allocation.captured, 64);
        assert_eq!(allocation.size, 256);
        assert_eq!(loaded.record.args[0].pointer.as_ref().unwrap().extent, 48);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn an_allocation_above_the_ceiling_refuses_without_an_explicit_cap() {
        let dir = temp("ceiling");
        let mut config = config("decode8:kernel", dir.clone());
        config.max_bytes = 128;
        let region = region();
        let capture = LiveCapture::new(config, vec![region.clone()], Vec::new());
        capture.note_node(0x100, "decode8", node(0, "kernel", 0x1000));
        capture.register_exec(0x200, 0x100);
        let fake = Fake::with(0, 0x1000, &[0; 256]);
        let error = capture.before_launch(0x200, 7, &fake).expect_err("refused");
        assert!(
            error.to_string().contains("EMBER_CAPTURE_ARG_MAX_BYTES"),
            "{error}"
        );
        assert!(!dir.exists());
    }

    #[test]
    fn a_pointer_beyond_the_cap_is_refused_with_the_window_hint() {
        let dir = temp("cap-refused");
        let mut config = config("decode8:kernel", dir.clone());
        config.arg_max_bytes = Some(16);
        let region = region();
        let capture = LiveCapture::new(config, vec![region], Vec::new());
        capture.note_node(0x100, "decode8", node(0, "kernel", 0x1020));
        capture.register_exec(0x200, 0x100);
        let fake = Fake::with(0, 0x1000, &[0; 256]);
        let error = capture.before_launch(0x200, 7, &fake).expect_err("refused");
        assert!(
            error.to_string().contains("EMBER_CAPTURE_WINDOWS"),
            "{error}"
        );
        assert!(!dir.exists());
    }

    #[test]
    fn a_three_node_list_captures_three_records_on_one_launch() {
        let dir = temp("list");
        let region = region();
        let capture = LiveCapture::new(
            config("decode8:1-3", dir.clone()),
            vec![region.clone()],
            vec![(region.base, region.size)],
        );
        capture.note_node(0x100, "decode8", node(1, "kernel-a", 0x1000));
        capture.note_node(0x100, "decode8", node(2, "kernel-b", 0x1010));
        capture.note_node(0x100, "decode8", node(3, "kernel-c", 0x1020));
        capture.register_exec(0x200, 0x100);
        let fake = Fake::with(0, 0x1000, &(0u8..=255).collect::<Vec<_>>());
        assert_eq!(capture.before_launch(0x200, 7, &fake).unwrap(), Some(0));
        let written = capture.after_sync(7, &fake).unwrap();
        assert_eq!(written.len(), 3);
        for path in &written {
            let loaded = Record::load(path).unwrap();
            assert!(loaded.record.node.ordinal >= 1 && loaded.record.node.ordinal <= 3);
        }
        assert!(capture.finished());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_node_range_and_windows_parse() {
        let selections = Selection::parse_list("decode8:10-12,decode16:kernel:1").unwrap();
        assert_eq!(selections.len(), 4);
        assert_eq!(selections[0].node, NodeSelector::Ordinal(10));
        assert_eq!(selections[2].node, NodeSelector::Ordinal(12));
        assert_eq!(selections[3].graph, "decode16");
        assert_eq!(selections[3].occurrence, 1);
        let windows = WindowSpec::parse_list("1:0:24354816;2:0x1000:4096").unwrap();
        assert_eq!(windows[0].arg, 1);
        assert_eq!(windows[0].length, 24_354_816);
        assert_eq!(windows[1].offset, 0x1000);
        assert!(WindowSpec::parse_list("1:0:0").is_err());
        assert!(WindowSpec::parse_list("1:0:1,1:0:2").is_err());

        let launches =
            Selection::parse_list("decode8:10-12@launch=3,4,5,decode16:*@launch=0").unwrap();
        assert_eq!(launches.len(), 4);
        for selection in &launches[..3] {
            assert_eq!(selection.launches, vec![3, 4, 5]);
            assert!(selection.launch_explicit);
            let NodeSelector::Ordinal(ordinal) = &selection.node else {
                panic!("expected an ordinal selection");
            };
            assert_eq!(selection.describe_node(), format!("decode8:#{ordinal}"));
        }
        assert_eq!(launches[3].node, NodeSelector::All);
        assert_eq!(launches[3].launches, vec![0]);
        assert!(launches[3].launch_explicit);
        assert_eq!(launches[3].describe(), "decode16:*@launch=0");
        let single = Selection::parse("decode8:kernel@launch=3,4,5").unwrap();
        assert_eq!(single.launches, vec![3, 4, 5]);
        assert_eq!(single.describe(), "decode8:kernel@launch=3,4,5");
        assert!(Selection::parse_list("decode8:0@launch=3,3").is_err());
        assert!(Selection::parse_list("decode8:0@launch=").is_err());
        assert!(Selection::parse_list("decode8:*:1").is_err());
        assert!(Selection::parse_list("decode8:0@step=3").is_err());
    }

    #[test]
    fn the_named_node_occurrence_is_the_one_captured() {
        let dir = temp("occurrence");
        let capture = LiveCapture::new(
            config("decode8:kernel:2", dir.clone()),
            vec![region()],
            vec![(region().base, region().size)],
        );
        capture.register_module("module-3", b"elf");
        for ordinal in 0..3 {
            capture.note_node(0x100, "decode8", node(ordinal, "kernel", 0x1000));
        }
        capture.register_exec(0x200, 0x100);
        let fake = Fake::with(0, 0x1000, &(0u8..=255).collect::<Vec<_>>());
        assert_eq!(capture.before_launch(0x200, 7, &fake).unwrap(), Some(0));
        assert_eq!(capture.after_sync(7, &fake).unwrap(), vec![dir.clone()]);
        let loaded = Record::load(&dir).unwrap();
        assert_eq!(loaded.record.node.ordinal, 2);
        // One record per selection per process: a later launch of the same
        // graph is not captured even when it matches the same node.
        assert_eq!(capture.before_launch(0x200, 7, &fake).unwrap(), None);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn an_occurrence_past_the_matching_nodes_is_refused() {
        let dir = temp("occurrence-past");
        let capture = LiveCapture::new(
            config("decode8:kernel:3", dir.clone()),
            vec![region()],
            Vec::new(),
        );
        capture.note_node(0x100, "decode8", node(0, "kernel", 0x1000));
        capture.register_exec(0x200, 0x100);
        let fake = Fake::with(0, 0x1000, &[0; 8]);
        let error = capture.before_launch(0x200, 7, &fake).expect_err("refused");
        assert!(error.to_string().contains("not occurrence 3"), "{error}");
    }

    #[test]
    fn an_unknown_extent_without_a_caller_length_is_refused_and_writes_nothing() {
        let dir = temp("unknown");
        let capture = LiveCapture::new(
            config("decode8:kernel", dir.clone()),
            Vec::new(),
            vec![(0x2_0000_0000, 0x1000)],
        );
        // The address is inside a reservation but in no allocation.
        capture.note_node(0x100, "decode8", node(0, "kernel", 0x2_0000_0000));
        capture.register_exec(0x200, 0x100);
        let fake = Fake::default();
        let error = capture.before_launch(0x200, 7, &fake).expect_err("refused");
        assert!(
            error.to_string().contains("unknown extent")
                || error.to_string().contains("inside no allocation"),
            "{error}"
        );
        assert!(!dir.exists());
        assert!(capture.refusal().is_some());
    }

    #[test]
    fn a_caller_length_captures_an_unknown_extent_as_such() {
        let dir = temp("unknown-sized");
        let mut config = config("decode8:kernel", dir.clone());
        config.unknown_bytes = Some(8);
        let capture = LiveCapture::new(config, Vec::new(), Vec::new());
        capture.register_module("module-3", b"elf");
        capture.note_node(0x100, "decode8", node(0, "kernel", 0x2_0000_0000));
        capture.register_exec(0x200, 0x100);
        let fake = Fake::with(0, 0x2_0000_0000, &[1, 2, 3, 4, 5, 6, 7, 8]);
        capture.before_launch(0x200, 7, &fake).unwrap();
        capture.after_sync(7, &fake).unwrap();
        let loaded = Record::load(&dir).unwrap();
        let allocation = &loaded.record.allocations[0];
        assert!(!allocation.size_known);
        assert_eq!(allocation.size, 8);
        assert_eq!(allocation.captured, 8);
        assert_eq!(allocation.memory, "device");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_peer_allocation_is_captured_from_its_owning_device() {
        let dir = temp("peer");
        let mut region = region();
        region.kind = RegionKind::Peer;
        region.device = 3;
        let (capture, fake) = setup("decode8:kernel", dir.clone(), "kernel", 0x1000, region);
        capture.before_launch(0x200, 7, &fake).unwrap();
        capture.after_sync(7, &fake).unwrap();
        let loaded = Record::load(&dir).unwrap();
        assert_eq!(loaded.record.allocations[0].device, 3);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn repeated_kernel_names_take_the_first_occurrence_by_default() {
        let dir = temp("ambiguous");
        let capture = LiveCapture::new(
            config("decode8:kernel", dir.clone()),
            vec![region()],
            Vec::new(),
        );
        capture.note_node(0x100, "decode8", node(4, "kernel", 0x1000));
        capture.note_node(0x100, "decode8", node(5, "kernel", 0x1000));
        capture.register_exec(0x200, 0x100);
        let fake = Fake::with(0, 0x1000, &[1; 256]);
        assert_eq!(capture.before_launch(0x200, 7, &fake).unwrap(), Some(0));
        capture.after_sync(7, &fake).unwrap();
        let loaded = Record::load(&dir).unwrap();
        assert_eq!(loaded.record.node.ordinal, 4);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_failed_read_refuses_the_capture_instead_of_dropping_the_argument() {
        let dir = temp("read-failure");
        let (capture, _) = setup("decode8:kernel", dir.clone(), "kernel", 0x1000, region());
        let error = capture
            .before_launch(0x200, 7, &Fake::default())
            .expect_err("refused");
        assert!(error.to_string().contains("before-image"), "{error}");
        assert!(!dir.exists());
        assert!(capture.refusal().is_some());
    }

    #[test]
    fn a_selected_launch_is_captured_at_launch_three() {
        let dir = temp("launch-three");
        let (capture, mut fake) = setup(
            "decode8:kernel@launch=3",
            dir.clone(),
            "kernel",
            0x1000,
            region(),
        );
        for launch in 0..3 {
            assert_eq!(capture.before_launch(0x200, 7, &fake).unwrap(), None);
            assert!(capture.after_sync(7, &fake).unwrap().is_empty());
            assert!(capture.pending_stream().is_none());
            assert!(!dir.exists());
            fake.set(0, 0x1000, &[launch as u8 + 1; 256]);
        }
        assert_eq!(fake.reads(), 0, "earlier launches must not read buffers");
        assert_eq!(capture.before_launch(0x200, 7, &fake).unwrap(), Some(3));
        assert_eq!(capture.pending_stream(), Some(7));
        fake.set(0, 0x1000, &[0x55; 256]);
        assert_eq!(capture.after_sync(7, &fake).unwrap(), vec![dir.clone()]);
        let loaded = Record::load(&dir).unwrap();
        assert_eq!(loaded.record.launch_index, 3);
        assert_eq!(loaded.before_of(0).unwrap()[0], 3);
        assert_eq!(loaded.after_of(0).unwrap()[0], 0x55);
        assert!(fake.reads() > 0);
        assert!(capture.finished());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_launch_list_captures_each_launch_in_one_process() {
        let dir = temp("launch-list");
        let (capture, mut fake) = setup(
            "decode8:kernel@launch=1,3",
            dir.clone(),
            "kernel",
            0x1000,
            region(),
        );
        assert_eq!(capture.before_launch(0x200, 7, &fake).unwrap(), None);
        assert!(capture.after_sync(7, &fake).unwrap().is_empty());
        fake.set(0, 0x1000, &[0xa1; 256]);
        assert_eq!(capture.before_launch(0x200, 7, &fake).unwrap(), Some(1));
        fake.set(0, 0x1000, &[0xa2; 256]);
        let first = capture.after_sync(7, &fake).unwrap();
        assert_eq!(first.len(), 1);
        assert!(first[0]
            .file_name()
            .unwrap()
            .to_str()
            .unwrap()
            .contains("-launch1"));
        assert_eq!(capture.before_launch(0x200, 7, &fake).unwrap(), None);
        assert!(capture.after_sync(7, &fake).unwrap().is_empty());
        fake.set(0, 0x1000, &[0xb1; 256]);
        assert_eq!(capture.before_launch(0x200, 7, &fake).unwrap(), Some(3));
        fake.set(0, 0x1000, &[0xb2; 256]);
        let second = capture.after_sync(7, &fake).unwrap();
        assert_eq!(second.len(), 1);
        assert!(second[0]
            .file_name()
            .unwrap()
            .to_str()
            .unwrap()
            .contains("-launch3"));
        let one = Record::load(&first[0]).unwrap();
        assert_eq!(one.record.launch_index, 1);
        assert_eq!(one.before_of(0).unwrap()[0], 0xa1);
        assert_eq!(one.after_of(0).unwrap()[0], 0xa2);
        let three = Record::load(&second[0]).unwrap();
        assert_eq!(three.record.launch_index, 3);
        assert_eq!(three.before_of(0).unwrap()[0], 0xb1);
        assert_eq!(three.after_of(0).unwrap()[0], 0xb2);
        assert!(capture.finished());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn digest_mode_writes_only_argument_hashes() {
        let dir = temp("digest");
        let mut config = config("decode8:kernel@launch=2", dir.clone());
        config.digest = true;
        let region = region();
        let capture = LiveCapture::new(
            config,
            vec![region.clone()],
            vec![(region.base, region.size)],
        );
        capture.register_module("module-3", b"elf");
        capture.note_node(0x100, "decode8", node(5, "kernel", 0x1000));
        capture.register_exec(0x200, 0x100);
        let mut fake = Fake::with(0, 0x1000, &(0u8..=255).collect::<Vec<_>>());
        assert_eq!(capture.before_launch(0x200, 7, &fake).unwrap(), None);
        assert!(capture.after_sync(7, &fake).unwrap().is_empty());
        assert_eq!(capture.before_launch(0x200, 7, &fake).unwrap(), None);
        assert!(capture.after_sync(7, &fake).unwrap().is_empty());
        fake.set(0, 0x1000, &[0x11; 256]);
        assert_eq!(capture.before_launch(0x200, 7, &fake).unwrap(), Some(2));
        fake.set(0, 0x1000, &[0x22; 256]);
        assert_eq!(capture.after_sync(7, &fake).unwrap(), vec![dir.clone()]);
        let digest = DigestRecord::load(&dir).unwrap();
        assert_eq!(digest.format, DIGEST_FORMAT);
        assert_eq!(digest.graph, "decode8");
        assert_eq!(digest.launch_index, 2);
        assert_eq!(digest.device, 0);
        assert_eq!(digest.package_id, "00");
        assert_eq!(digest.node.ordinal, 5);
        assert_eq!(digest.arguments.len(), 1);
        let arg = &digest.arguments[0];
        assert_eq!(arg.index, 0);
        assert_eq!(arg.width, 8);
        assert_eq!(arg.offset, 0);
        assert_eq!(arg.length, 256);
        assert_eq!(arg.before_sha256, sha256_hex(&[0x11; 256]));
        assert_eq!(arg.after_sha256, sha256_hex(&[0x22; 256]));
        assert!(dir.join("digest.json").is_file());
        assert!(!dir.join("record.json").exists());
        assert!(!dir.join("bytes").exists());
        assert!(capture.finished());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn digest_hashes_only_the_caller_window() {
        let dir = temp("digest-window");
        let mut config = config("decode8:kernel@launch=1", dir.clone());
        config.digest = true;
        config.windows = WindowSpec::parse_list("0:4:4").unwrap();
        let region = region();
        let capture = LiveCapture::new(
            config,
            vec![region.clone()],
            vec![(region.base, region.size)],
        );
        capture.register_module("module-3", b"elf");
        capture.note_node(0x100, "decode8", node(5, "kernel", 0x1010));
        capture.register_exec(0x200, 0x100);
        let mut fake = Fake::with(0, 0x1000, &(0u8..=255).collect::<Vec<_>>());
        assert_eq!(capture.before_launch(0x200, 7, &fake).unwrap(), None);
        assert!(capture.after_sync(7, &fake).unwrap().is_empty());
        assert_eq!(capture.before_launch(0x200, 7, &fake).unwrap(), Some(1));
        let mut after = vec![0xee; 256];
        after[20..24].copy_from_slice(&[9, 9, 9, 9]);
        fake.set(0, 0x1000, &after);
        assert_eq!(capture.after_sync(7, &fake).unwrap(), vec![dir.clone()]);
        let digest = DigestRecord::load(&dir).unwrap();
        let arg = &digest.arguments[0];
        assert_eq!(arg.offset, 20);
        assert_eq!(arg.length, 4);
        assert_eq!(arg.before_sha256, sha256_hex(&[20, 21, 22, 23]));
        assert_eq!(arg.after_sha256, sha256_hex(&[9, 9, 9, 9]));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn launch_indexes_are_counted_per_graph() {
        let dir = temp("per-graph");
        let region = region();
        let capture = LiveCapture::new(
            config("decode8:kernel@launch=2", dir.clone()),
            vec![region.clone()],
            vec![(region.base, region.size)],
        );
        capture.note_node(0x100, "decode8", node(0, "kernel", 0x1000));
        capture.note_node(0x101, "decode16", node(0, "other", 0x1000));
        capture.register_exec(0x200, 0x100);
        capture.register_exec(0x300, 0x101);
        let fake = Fake::with(0, 0x1000, &(0u8..=255).collect::<Vec<_>>());
        for _ in 0..3 {
            assert_eq!(capture.before_launch(0x300, 7, &fake).unwrap(), None);
            assert!(capture.after_sync(7, &fake).unwrap().is_empty());
        }
        assert_eq!(capture.before_launch(0x200, 7, &fake).unwrap(), None);
        assert!(capture.after_sync(7, &fake).unwrap().is_empty());
        assert_eq!(capture.before_launch(0x200, 7, &fake).unwrap(), None);
        assert_eq!(capture.before_launch(0x200, 7, &fake).unwrap(), Some(2));
        assert_eq!(capture.after_sync(7, &fake).unwrap(), vec![dir.clone()]);
        assert_eq!(Record::load(&dir).unwrap().record.launch_index, 2);
        assert!(capture.finished());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_star_digest_sweep_covers_every_node_at_the_selected_launch() {
        let dir = temp("all-nodes");
        let mut config = config("decode8:*@launch=1", dir.clone());
        config.digest = true;
        let region = region();
        let capture = LiveCapture::new(
            config,
            vec![region.clone()],
            vec![(region.base, region.size)],
        );
        capture.note_node(0x100, "decode8", node(1, "kernel-a", 0x1000));
        capture.note_node(0x100, "decode8", node(2, "kernel-b", 0x1010));
        capture.register_exec(0x200, 0x100);
        let fake = Fake::with(0, 0x1000, &(0u8..=255).collect::<Vec<_>>());
        assert_eq!(capture.before_launch(0x200, 7, &fake).unwrap(), None);
        assert_eq!(capture.before_launch(0x200, 7, &fake).unwrap(), Some(1));
        let written = capture.after_sync(7, &fake).unwrap();
        assert_eq!(written.len(), 2);
        let mut ordinals: Vec<u64> = written
            .iter()
            .map(|path| DigestRecord::load(path).unwrap().node.ordinal)
            .collect();
        ordinals.sort_unstable();
        assert_eq!(ordinals, vec![1, 2]);
        for path in &written {
            assert!(path
                .file_name()
                .unwrap()
                .to_str()
                .unwrap()
                .contains("-launch1"));
            let digest = DigestRecord::load(path).unwrap();
            assert_eq!(digest.launch_index, 1);
            assert_eq!(digest.arguments.len(), 1);
            assert!(path.join("digest.json").is_file());
            assert!(!path.join("record.json").exists());
        }
        assert!(capture.finished());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
