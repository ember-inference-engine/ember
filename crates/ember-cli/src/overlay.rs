//! The experimental kernel/node overlay: an official package plus a flat
//! directory of replacement cubins and a JSON manifest that names the exact
//! graph nodes to rebind.
//!
//! An overlay is deliberately *not* a package and not signed by the package's
//! publisher. It is an operator-owned, local experiment: the boot flag that
//! reads it is off by default, regardless of which package the register names.
//! Because it is outside the package's signature, every seam that can be
//! pinned is pinned and everything else fails closed:
//!
//! * `base_primary_sha256` pins the primary file; the caller compares it with
//!   the package's actual SHA-256 before any rank opens a device.
//! * `deployment` must equal the payload's selected `deployment_id`, and every
//!   edit's `rank` must be inside the selected world.
//! * `module` is one flat filename directly inside the overlay directory (no
//!   separators, no `..`, no symlinks); its bytes are re-hashed against
//!   `module_sha256` before they can reach `cuModuleLoadData`.
//! * `node` is the **non-edge record ordinal** - the same slot space the graph
//!   builder and every `Edge` endpoint use (`record_node` in
//!   `session/graph.rs`), which is CUDA's graph-node identity and includes the
//!   captured non-kernel nodes (binds, memsets, waits, meta).
//! * `node_sha256` is the SHA-256 of that record's exact uncompressed protobuf
//!   body with the 4-byte little-endian length prefix excluded. The planner
//!   hashes the raw length-framed stream the caller read from the package, one
//!   body per `Graph::records` entry; it never re-encodes a record.
//!
//! Three v1 edit shapes exist:
//!
//! * **same-ABI swap** (`sources.len() == 1`, `bindings: "inherit"`): the node
//!   keeps its arguments, captured attribute slots, and (unless the manifest
//!   states them) its grid/block/shared geometry. `arg_sizes` must equal the
//!   source catalog row's parameter widths exactly, and the replacement
//!   catalog row inherits that row's function attributes.
//! * **one-node explicit rebind** (`sources.len() == 1`, explicit bindings):
//!   the same node keeps its captured attribute slots and source function
//!   attributes, but its arguments are rebuilt from bounded bindings. A
//!   binding copies a whole old argument (`{node, arg}`), slices exactly the
//!   new width out of one (`{node, arg, offset}`), or emits a 4-byte scalar
//!   (`{u32: N}`). The new signature may differ; grid/block/shared_bytes must
//!   be explicit. No edge changes.
//! * **N-to-1 fusion** (`sources.len() > 1`, explicit bindings): the listed
//!   sources must be a provably ordered chain - strictly ascending node
//!   ordinals, a direct edge between each consecutive pair, and no path
//!   through outside nodes that joins two sources. The replacement takes the
//!   last source's slot, every outside dependency and its tag is preserved,
//!   internal edges are dropped only when they carry the ordinary zero
//!   dependency tag, and every new argument is copied from the explicitly
//!   named old node/argument. Geometry is mandatory and explicit. Every
//!   source carries the producer `outputs` contract (the complete list of
//!   its write-pointer words, `[]` for a no-write kernel): each non-dead word
//!   must reach the replacement through a binding (directly or as another
//!   source's identical declared write), and a dead word refuses if a
//!   surviving kernel argument still carries that pointer or the graph has a
//!   device-name `Bind`. Captured launch slots and function attributes are
//!   inherited only when every source's set is byte-identical; nothing is
//!   dropped or merged arbitrarily. Contraction-created duplicate edges
//!   collapse when their full tags agree and refuse when they do not.
//!
//! The planner never touches the caller's graph. It returns a rewritten clone
//! only after every edit targeting that `(rank, graph)` has succeeded, so a
//! graph is never half-patched. The caller treats any `Err` as a boot failure:
//! the overlay is require-only, unlike `--kindle auto`.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::{Component, Path};
use std::sync::Arc;

use anyhow::{anyhow, bail, Context, Result};
use ember_core::graph::{Edge, Graph, Node, Record};
use ember_core::manifest::{Attribute, CatalogRow};
use serde::Deserialize;
use sha2::{Digest, Sha256};

mod group;
#[cfg(test)]
mod official;

pub(crate) const SCHEMA: &str = "ember.kernel-overlay.v1";

/// Reserved module-name prefix. `Session::modules` is keyed by module name, so
/// every overlay cubin gets a name that cannot collide with a package module.
pub(crate) const MODULE_PREFIX: &str = "overlay:";

/// CUDA's kernel parameter-space limit. A replacement whose declared
/// parameters exceed it is refused before the driver sees it.
const MAX_PARAMETER_BYTES: u64 = 32_764;
const MAX_BLOCK_THREADS: u64 = 1024;
/// The largest per-block dynamic shared-memory request on the architectures
/// this build targets (Hopper/Blackwell: 227 KiB). A larger request is a boot
/// refusal rather than a first-launch `CUDA_ERROR_INVALID_VALUE`.
const MAX_SHARED_BYTES: u64 = 227 * 1024;

// ---------------------------------------------------------------------------
// Manifest
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    schema: String,
    base_primary_sha256: String,
    deployment: String,
    edits: Vec<EditSpec>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct EditSpec {
    rank: u32,
    graph: String,
    sources: Vec<SourceSpec>,
    module: String,
    module_sha256: String,
    entry: String,
    arg_sizes: Vec<u32>,
    bindings: BindingSpec,
    #[serde(default)]
    grid: Option<[u64; 3]>,
    #[serde(default)]
    block: Option<[u64; 3]>,
    #[serde(default)]
    shared_bytes: Option<u64>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct SourceSpec {
    node: u32,
    entry: String,
    node_sha256: String,
    /// Producer memory-effect contract: the complete list of source-ABI write
    /// regions. Required for a multi-source fusion (an explicit `[]` states
    /// that the kernel writes no device buffer); ignored for a swap, where no
    /// node is removed.
    #[serde(default)]
    outputs: Option<Vec<OutputSpec>>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct OutputSpec {
    arg: u32,
    #[serde(default)]
    offset: u64,
    /// The operator attests that this write is not passed to the fused launch
    /// and has no surviving use after contraction.
    #[serde(default)]
    dead: bool,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum BindingSpec {
    /// The literal string `"inherit"` (checked after parsing).
    Word(String),
    Explicit(Vec<BindingSpecEntry>),
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum BindingSpecEntry {
    /// A byte slice of an old argument. Tried before `Copy` so an explicit
    /// `offset` selects the slice form.
    Slice(SliceSpec),
    /// The whole old argument.
    Copy(CopySpec),
    /// A 4-byte little-endian scalar. `u32` cannot name a device address.
    Literal(LiteralSpec),
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct SliceSpec {
    node: u32,
    arg: u32,
    offset: u64,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct CopySpec {
    node: u32,
    arg: u32,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct LiteralSpec {
    #[serde(rename = "u32")]
    value: u32,
}

#[derive(Debug, Clone)]
pub(crate) struct Source {
    pub(crate) node: usize,
    pub(crate) entry: String,
    pub(crate) node_sha256: String,
    /// `None` means the edit did not declare a producer contract. A fusion
    /// requires every source to carry one (possibly empty).
    pub(crate) outputs: Option<Vec<Output>>,
}

/// One source-ABI write region: the 8-byte device-pointer word at
/// `args[arg][offset..offset + 8]`. The contract is attested by the kernel
/// author and pinned to this source body/entry digest; opaque SASS effects
/// cannot be recovered from the graph alone.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Output {
    pub(crate) arg: usize,
    pub(crate) offset: usize,
    /// The write is not needed by the fused launch and has no known surviving
    /// use after contraction.
    pub(crate) dead: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Binding {
    /// Copy the whole old argument; its width must equal the new width.
    Copy { node: usize, arg: usize },
    /// Copy a byte slice of an old argument; exactly the new width must fit
    /// within the old argument from `offset`.
    Slice {
        node: usize,
        arg: usize,
        offset: u64,
    },
    /// Emit this scalar as exactly four little-endian bytes.
    Literal { value: u32 },
}

#[derive(Debug, Clone)]
pub(crate) enum Bindings {
    Inherit,
    Explicit(Vec<Binding>),
}

#[derive(Debug, Clone)]
pub(crate) struct Edit {
    pub(crate) rank: usize,
    pub(crate) graph: String,
    pub(crate) sources: Vec<Source>,
    /// Reserved `Session::modules` key (`overlay:<filename>`).
    pub(crate) module: String,
    pub(crate) filename: String,
    pub(crate) module_sha256: String,
    pub(crate) entry: String,
    pub(crate) arg_sizes: Vec<u32>,
    pub(crate) bindings: Bindings,
    pub(crate) grid: Option<[u64; 3]>,
    pub(crate) block: Option<[u64; 3]>,
    pub(crate) shared_bytes: Option<u64>,
}

/// One digest-verified replacement module. Bytes are shared so cloning the
/// whole [`Overlay`] per rank thread is cheap.
#[derive(Debug, Clone)]
pub(crate) struct ModuleImage {
    /// Reserved module name handed to the session's module table.
    pub(crate) name: String,
    /// The manifest's flat filename, for boot/error lines.
    pub(crate) filename: String,
    /// Digest-verified cubin bytes, shared across rank sessions.
    pub(crate) bytes: Arc<[u8]>,
}

#[derive(Debug, Clone)]
pub(crate) struct Overlay {
    base_primary_sha256: String,
    deployment: String,
    edits: Vec<Edit>,
    modules: Vec<ModuleImage>,
}

/// The result of planning one graph. `graph` is a clone of the caller's graph
/// with every targeted edit applied; `receipts` is the per-node audit.
#[derive(Debug, Clone)]
pub(crate) struct GraphPlan {
    pub(crate) graph: Graph,
    pub(crate) receipts: Vec<Receipt>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SourceReceipt {
    pub(crate) node: usize,
    pub(crate) entry: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Receipt {
    pub(crate) rank: usize,
    pub(crate) graph: String,
    pub(crate) sources: Vec<SourceReceipt>,
    /// The replaced node's ordinal in the rewritten graph.
    pub(crate) replacement_node: usize,
    pub(crate) module: String,
    pub(crate) entry: String,
    pub(crate) grid: [u64; 3],
    pub(crate) block: [u64; 3],
    pub(crate) shared: u64,
    pub(crate) fused: bool,
}

impl Overlay {
    pub(crate) fn load(directory: &Path) -> Result<Overlay> {
        let dir = std::fs::canonicalize(directory)
            .with_context(|| format!("overlay directory {}", directory.display()))?;
        if !dir.is_dir() {
            bail!("overlay path {} is not a directory", dir.display());
        }
        let manifest_path = dir.join("overlay.json");
        let meta = std::fs::symlink_metadata(&manifest_path)
            .with_context(|| format!("overlay manifest {}", manifest_path.display()))?;
        if meta.file_type().is_symlink() || !meta.file_type().is_file() {
            bail!(
                "overlay manifest {} is not a regular file",
                manifest_path.display()
            );
        }
        let raw = std::fs::read(&manifest_path)
            .with_context(|| format!("reading {}", manifest_path.display()))?;
        let manifest: Manifest = serde_json::from_slice(&raw).with_context(|| {
            format!(
                "{} is not an ember.kernel-overlay.v1 manifest",
                manifest_path.display()
            )
        })?;

        if manifest.schema != SCHEMA {
            bail!("overlay schema {:?} is not {SCHEMA}", manifest.schema);
        }
        let base_primary_sha256 = digest_hex(&manifest.base_primary_sha256, "base_primary_sha256")?;
        if manifest.deployment.is_empty() {
            bail!("overlay deployment must not be empty");
        }
        if manifest.edits.is_empty() {
            bail!("overlay declares no edits");
        }

        let mut edits = Vec::with_capacity(manifest.edits.len());
        // Multiple disjoint edits per (rank, graph) are the normal case (the
        // official prefill graph needs 36 independent swaps). A node may be a
        // source exactly once; overlapping edits are refused here so the
        // planner never has to choose between two replacements for one record.
        let mut source_nodes: BTreeSet<(usize, String, usize)> = BTreeSet::new();
        for (index, spec) in manifest.edits.into_iter().enumerate() {
            let edit = normalize_edit(index, spec)?;
            for source in &edit.sources {
                if !source_nodes.insert((edit.rank, edit.graph.clone(), source.node)) {
                    bail!(
                        "overlay edit {index} targets rank {} graph {:?} node {} more than once",
                        edit.rank,
                        edit.graph,
                        source.node
                    );
                }
            }
            edits.push(edit);
        }

        // Cache each loaded module's verified SHA-256 once so repeated edits
        // referencing the same cubin check digest agreement in O(1) instead of
        // re-hashing multi-megabyte cubins on every edit.
        let mut modules: BTreeMap<String, (ModuleImage, String)> = BTreeMap::new();
        for edit in &edits {
            if let Some((_, actual)) = modules.get(&edit.filename) {
                if *actual != edit.module_sha256 {
                    bail!(
                        "overlay module {:?} is pinned to both {actual} and {} across edits",
                        edit.filename,
                        edit.module_sha256
                    );
                }
                continue;
            }
            let image = read_module(&dir, edit)?;
            modules.insert(edit.filename.clone(), (image, edit.module_sha256.clone()));
        }
        // A module file that no edit names is not an error: an operator may
        // keep several candidates in one directory. Only named bytes matter.

        Ok(Overlay {
            base_primary_sha256,
            deployment: manifest.deployment,
            edits,
            modules: modules.into_values().map(|(image, _)| image).collect(),
        })
    }

    /// The pinned SHA-256 of the package primary file, lowercase hex.
    pub(crate) fn base_primary_sha256(&self) -> &str {
        &self.base_primary_sha256
    }

    pub(crate) fn deployment(&self) -> &str {
        &self.deployment
    }

    /// Whole-world source count, including every input to an N-to-one fusion.
    /// Only report it as applied after all require-only preflights succeed.
    pub(crate) fn nodes_replaced(&self) -> usize {
        self.edits.iter().map(|edit| edit.sources.len()).sum()
    }

    /// Refuse an overlay that was generated for a different deployment or a
    /// rank outside the selected world. `world_size` is the package's selected
    /// rank degree; ranks are zero-based.
    pub(crate) fn check_target(&self, deployment: &str, world_size: usize) -> Result<()> {
        if deployment != self.deployment {
            bail!(
                "overlay deployment {:?} does not match the selected deployment {deployment:?}",
                self.deployment
            );
        }
        if world_size == 0 {
            bail!("overlay cannot bind a world with no ranks");
        }
        for (index, edit) in self.edits.iter().enumerate() {
            if edit.rank >= world_size {
                bail!(
                    "overlay edit {index} targets rank {} but the selected world has \
                     {world_size} rank(s)",
                    edit.rank
                );
            }
        }
        Ok(())
    }

    /// Unique graph names with at least one edit for `rank`, sorted. The boot
    /// preflight uses this to plan every target before the listener opens.
    pub(crate) fn graphs(&self, rank: usize) -> impl Iterator<Item = &str> + '_ {
        self.edits
            .iter()
            .filter(move |edit| edit.rank == rank)
            .map(|edit| edit.graph.as_str())
            .collect::<BTreeSet<_>>()
            .into_iter()
    }

    /// The digest-verified replacement modules this rank's edits use, one per
    /// unique filename. A rank-local catalog load must not touch another
    /// rank's modules (its sessions have their own catalog and module table).
    pub(crate) fn modules_for(&self, rank: usize) -> impl Iterator<Item = &ModuleImage> + '_ {
        let names: BTreeSet<&str> = self
            .edits
            .iter()
            .filter(move |edit| edit.rank == rank)
            .map(|edit| edit.module.as_str())
            .collect();
        self.modules
            .iter()
            .filter(move |image| names.contains(image.name.as_str()))
    }

    /// Append the catalog rows this rank's edits need and return the unique
    /// appended indices. Only `rank`'s edits are considered: the other ranks'
    /// source symbols may not exist in this rank's signed catalog, and each
    /// rank owns its catalog instance.
    ///
    /// Safe to call twice on the same catalog (a repeated call finds the rows
    /// it already installed). 36 swaps that share one replacement module and
    /// entry yield one row and one index, not 36 duplicate validations.
    ///
    /// A same-ABI swap inherits the source function's `cuFuncSetAttribute`
    /// values: the source entry must resolve to exactly one attribute set in
    /// the package catalog, which the new row copies. A fusion inherits the
    /// one set every source entry agrees on; a source with a different set is
    /// refused rather than dropped or picked arbitrarily.
    pub(crate) fn install_catalog(
        &self,
        rank: usize,
        catalog: &mut Vec<CatalogRow>,
    ) -> Result<Vec<usize>> {
        // Index existing catalog rows once so N edits on a C-row catalog run
        // in O(C + N) instead of O(N * C).
        enum SourceEntryState {
            Unique(Vec<Attribute>),
            Ambiguous,
        }
        let mut by_function: HashMap<String, SourceEntryState> =
            HashMap::with_capacity(catalog.len());
        let mut by_mod_fn: HashMap<(String, String), usize> = HashMap::with_capacity(catalog.len());
        for (pos, row) in catalog.iter().enumerate() {
            by_mod_fn
                .entry((row.module.clone(), row.function.clone()))
                .or_insert(pos);
            match by_function.get_mut(&row.function) {
                None => {
                    by_function.insert(
                        row.function.clone(),
                        SourceEntryState::Unique(row.attrs.clone()),
                    );
                }
                Some(SourceEntryState::Unique(existing)) if *existing != row.attrs => {
                    *by_function.get_mut(&row.function).unwrap() = SourceEntryState::Ambiguous;
                }
                _ => {}
            }
        }
        let resolve_source_attrs = |by_function: &HashMap<String, SourceEntryState>,
                                    entry: &str,
                                    index: usize|
         -> Result<Vec<Attribute>> {
            match by_function.get(entry) {
                None => bail!(
                    "overlay edit {index}: source entry {entry:?} is not in the package catalog"
                ),
                Some(SourceEntryState::Ambiguous) => bail!(
                    "overlay edit {index}: source entry {entry:?} resolves to more than one \
                     function attribute set; a same-ABI swap cannot choose one"
                ),
                Some(SourceEntryState::Unique(attrs)) => Ok(attrs.clone()),
            }
        };

        let mut installed = BTreeSet::new();
        for (index, edit) in self
            .edits
            .iter()
            .enumerate()
            .filter(|(_, edit)| edit.rank == rank)
        {
            let attrs = if edit.sources.len() == 1 {
                resolve_source_attrs(&by_function, &edit.sources[0].entry, index)?
            } else {
                let mut merged: Option<(usize, Vec<Attribute>)> = None;
                for source in &edit.sources {
                    let src_attrs = resolve_source_attrs(&by_function, &source.entry, index)?;
                    match &merged {
                        None => merged = Some((source.node, src_attrs)),
                        Some((first, expected)) if *expected != src_attrs => bail!(
                            "overlay edit {index}: fusion source nodes {first} and {} resolve to \
                             different function attribute sets; a fused row can inherit only \
                             attributes every source agrees on",
                            source.node
                        ),
                        Some(_) => {}
                    }
                }
                merged.map(|(_, attrs)| attrs).unwrap_or_default()
            };
            let key = (edit.module.clone(), edit.entry.clone());
            if let Some(&existing) = by_mod_fn.get(&key) {
                let installed_row = &catalog[existing];
                if installed_row.kinds != edit.arg_sizes || installed_row.attrs != attrs {
                    bail!(
                        "overlay edit {index}: catalog row {} {} conflicts with an installed row \
                         (parameter widths or attributes differ)",
                        edit.module,
                        edit.entry
                    );
                }
                installed.insert(existing);
                continue;
            }
            let new_pos = catalog.len();
            match by_function.get_mut(&edit.entry) {
                None => {
                    by_function.insert(edit.entry.clone(), SourceEntryState::Unique(attrs.clone()));
                }
                Some(SourceEntryState::Unique(existing)) if *existing != attrs => {
                    *by_function.get_mut(&edit.entry).unwrap() = SourceEntryState::Ambiguous;
                }
                _ => {}
            }
            by_mod_fn.insert(key, new_pos);
            catalog.push(CatalogRow {
                module: edit.module.clone(),
                function: edit.entry.clone(),
                kinds: edit.arg_sizes.clone(),
                attrs,
            });
            installed.insert(new_pos);
        }
        Ok(installed.into_iter().collect())
    }

    /// Plan every edit for `(rank, graph)`. Returns `Ok(None)` when no edit
    /// targets it. Neither input nor `catalog` is modified; the rewritten
    /// graph is a clone of `executable`.
    ///
    /// `source_blob` is the exact length-prefixed graph blob read from the
    /// package (uncompressed, before any rank lowering). Its bodies are
    /// aligned one-for-one with `executable.records`; `node_sha256` is checked
    /// against *those* original bodies, never against [`Graph::encode`]:
    /// protobuf may omit a default field or carry unknown fields, so
    /// re-encoding is not a substitute for the signed bytes. `record_bodies`
    /// strips only the 4-byte length prefix, and the reconciled executable
    /// graph supplies record classification (an omitted-default edge is an
    /// edge there even when a raw parse would call it meta).
    ///
    /// `executable` is the graph the builder will instantiate. It may have
    /// rank-local/lowered argument bytes, so every copied argument and every
    /// inherited geometry value comes from it, never from `source_blob`. In
    /// the unlowered case pass the parsed source graph.
    ///
    /// Any number of disjoint edits may target one `(rank, graph)` (the
    /// official prefill graphs need 36 independent swaps), but no node may be
    /// a source twice. All fusions in the graph are contracted together and
    /// the resulting quotient graph must stay acyclic; a single fusion is
    /// refused if an outside path joins two of its own sources.
    pub(crate) fn plan_graph(
        &self,
        rank: usize,
        graph_name: &str,
        source_blob: &[u8],
        executable: &Graph,
        catalog: &[CatalogRow],
    ) -> Result<Option<GraphPlan>> {
        let edits: Vec<&Edit> = self
            .edits
            .iter()
            .filter(|edit| edit.rank == rank && edit.graph == graph_name)
            .collect();
        if edits.is_empty() {
            return Ok(None);
        }
        // The raw bodies are aligned one-for-one with `Graph::records`; the
        // caller's reconciled graph supplies the record classification (rank
        // lowering resolves omitted-default edges that a raw re-parse cannot).
        // Only the hash reads the raw bytes.
        let bodies = record_bodies(source_blob)?;
        if bodies.len() != executable.records.len() {
            bail!(
                "overlay source graph {graph_name:?}: {} length-framed record bod(ies) for {} \
                 executable record(s); refusing to hash a different graph",
                bodies.len(),
                executable.records.len()
            );
        }
        let mut out = executable.clone();
        let receipts = apply_edits(&mut out, &bodies, &edits, rank, catalog)?;
        Ok(Some(GraphPlan {
            graph: out,
            receipts,
        }))
    }
}

fn normalize_edit(index: usize, spec: EditSpec) -> Result<Edit> {
    if spec.graph.is_empty() {
        bail!("overlay edit {index} names an empty graph");
    }
    if spec.sources.is_empty() {
        bail!("overlay edit {index} names no source nodes");
    }
    if spec.entry.is_empty() {
        bail!("overlay edit {index} names an empty entry point");
    }
    // Zero-argument kernels are legal: `arg_sizes: []` with `bindings: "inherit"`
    // (or an empty explicit binding list) is an exact, bindable signature.
    let mut total = 0u64;
    for (arg, width) in spec.arg_sizes.iter().enumerate() {
        if *width == 0 {
            bail!("overlay edit {index}: argument {arg} has zero width");
        }
        total = total
            .checked_add(u64::from(*width))
            .ok_or_else(|| anyhow!("overlay edit {index}: argument widths overflow"))?;
    }
    if total > MAX_PARAMETER_BYTES {
        bail!(
            "overlay edit {index}: {} B of parameters exceeds CUDA's {MAX_PARAMETER_BYTES} B \
             kernel parameter space",
            total
        );
    }
    let mut sources = Vec::with_capacity(spec.sources.len());
    for (position, source) in spec.sources.into_iter().enumerate() {
        if source.entry.is_empty() {
            bail!("overlay edit {index}: source {position} names an empty entry point");
        }
        if position > 0 && (source.node as usize) <= sources.last().map_or(0, |s: &Source| s.node) {
            bail!(
                "overlay edit {index}: source node {} is not strictly ascending (sources must be \
                 listed in proven execution order)",
                source.node
            );
        }
        let node = source.node;
        let outputs = source
            .outputs
            .map(|outputs| {
                outputs
                    .into_iter()
                    .map(|output| {
                        let offset = usize::try_from(output.offset).map_err(|_| {
                            anyhow!(
                                "overlay edit {index}: source {node} output offset {} does not \
                                 fit the host address space",
                                output.offset
                            )
                        })?;
                        Ok(Output {
                            arg: output.arg as usize,
                            offset,
                            dead: output.dead,
                        })
                    })
                    .collect::<Result<Vec<_>>>()
            })
            .transpose()?;
        sources.push(Source {
            node: node as usize,
            entry: source.entry,
            node_sha256: digest_hex(&source.node_sha256, "source node_sha256")?,
            outputs,
        });
    }
    if sources.len() == 1 && sources.iter().any(|source| source.outputs.is_some()) {
        bail!(
            "overlay edit {index}: `outputs` is a producer contract for a multi-source fusion; \
             a one-source edit must not carry it"
        );
    }
    if sources.len() > 1 {
        for pair in sources.windows(2) {
            if pair[0].node == pair[1].node {
                bail!(
                    "overlay edit {index}: duplicate source node {}",
                    pair[0].node
                );
            }
        }
    }
    let bindings = match spec.bindings {
        BindingSpec::Word(word) => {
            if word != "inherit" {
                bail!("overlay edit {index}: bindings word {word:?} is not \"inherit\"");
            }
            if sources.len() != 1 {
                bail!(
                    "overlay edit {index}: bindings \"inherit\" needs exactly one source, not {}",
                    sources.len()
                );
            }
            Bindings::Inherit
        }
        BindingSpec::Explicit(entries) => {
            if entries.len() != spec.arg_sizes.len() {
                bail!(
                    "overlay edit {index}: {} binding(s) for {} replacement argument(s)",
                    entries.len(),
                    spec.arg_sizes.len()
                );
            }
            let mut bindings = Vec::with_capacity(entries.len());
            for (position, entry) in entries.into_iter().enumerate() {
                let binding = match entry {
                    BindingSpecEntry::Slice(slice) => Binding::Slice {
                        node: slice.node as usize,
                        arg: slice.arg as usize,
                        offset: slice.offset,
                    },
                    BindingSpecEntry::Copy(copy) => Binding::Copy {
                        node: copy.node as usize,
                        arg: copy.arg as usize,
                    },
                    BindingSpecEntry::Literal(literal) => {
                        if spec.arg_sizes[position] != 4 {
                            bail!(
                                "overlay edit {index}: binding {position} is a u32 literal but \
                                 the replacement argument is {} B; a literal is exactly 4 B",
                                spec.arg_sizes[position]
                            );
                        }
                        Binding::Literal {
                            value: literal.value,
                        }
                    }
                };
                if let Binding::Copy { node, .. } | Binding::Slice { node, .. } = binding {
                    if node >= sources.len() {
                        bail!(
                            "overlay edit {index}: binding {position} names source {node}, but \
                             the edit has {} source(s)",
                            sources.len()
                        );
                    }
                }
                bindings.push(binding);
            }
            Bindings::Explicit(bindings)
        }
    };
    if let Some(grid) = spec.grid {
        check_grid(index, grid)?;
    }
    if let Some(block) = spec.block {
        check_block(index, block)?;
    }
    if let Some(shared) = spec.shared_bytes {
        if shared > MAX_SHARED_BYTES {
            bail!(
                "overlay edit {index}: {shared} B of dynamic shared memory exceeds the \
                 {MAX_SHARED_BYTES} B per-block limit"
            );
        }
    }
    // A same-ABI swap may inherit geometry; anything that rebinds or fuses has
    // to state the full launch shape so the new kernel cannot run with a
    // geometry copied from a different signature.
    match &bindings {
        Bindings::Explicit(_) if spec.grid.is_none() => {
            bail!("overlay edit {index}: explicit bindings must state grid");
        }
        Bindings::Explicit(_) if spec.block.is_none() => {
            bail!("overlay edit {index}: explicit bindings must state block");
        }
        Bindings::Explicit(_) if spec.shared_bytes.is_none() => {
            bail!("overlay edit {index}: explicit bindings must state shared_bytes");
        }
        _ => {}
    }
    let filename = flat_filename(&spec.module)
        .with_context(|| format!("overlay edit {index}: module filename {:?}", spec.module))?;
    if filename == "overlay.json" {
        bail!("overlay edit {index}: a module cannot be the manifest itself");
    }
    Ok(Edit {
        rank: spec.rank as usize,
        graph: spec.graph,
        sources,
        module: format!("{MODULE_PREFIX}{filename}"),
        filename,
        module_sha256: digest_hex(&spec.module_sha256, "module_sha256")?,
        entry: spec.entry,
        arg_sizes: spec.arg_sizes,
        bindings,
        grid: spec.grid,
        block: spec.block,
        shared_bytes: spec.shared_bytes,
    })
}

fn check_grid(index: usize, grid: [u64; 3]) -> Result<()> {
    for (axis, value) in grid.iter().enumerate() {
        if *value == 0 || *value > u64::from(u32::MAX) {
            bail!(
                "overlay edit {index}: grid axis {axis} is {value}; CUDA accepts 1..={}",
                u32::MAX
            );
        }
    }
    Ok(())
}

fn check_block(index: usize, block: [u64; 3]) -> Result<()> {
    for (axis, value) in block.iter().enumerate() {
        if *value == 0 || *value > MAX_BLOCK_THREADS {
            bail!(
                "overlay edit {index}: block axis {axis} is {value}; CUDA accepts 1..=\
                 {MAX_BLOCK_THREADS}"
            );
        }
    }
    let threads = block
        .iter()
        .try_fold(1u64, |total, value| total.checked_mul(*value))
        .ok_or_else(|| anyhow!("overlay edit {index}: block dimensions overflow"))?;
    if threads > MAX_BLOCK_THREADS {
        bail!(
            "overlay edit {index}: block is {threads} threads; the per-block limit is \
             {MAX_BLOCK_THREADS}"
        );
    }
    Ok(())
}

/// `module` must be one flat filename: no separator, no `.`/`..`, no absolute
/// path. Path isolation is completed by [`read_module`], which refuses
/// symlinks and re-canonicalizes the result inside the overlay directory.
fn flat_filename(name: &str) -> Result<String> {
    if name.is_empty() {
        bail!("filename is empty");
    }
    if name.contains('/') || name.contains('\\') || name.chars().any(char::is_control) {
        bail!(
            "{name:?} contains a path separator or control character; a module must be one flat \
             filename"
        );
    }
    let mut components = Path::new(name).components();
    match (components.next(), components.next()) {
        (Some(Component::Normal(part)), None) if part == std::ffi::OsStr::new(name) => {
            Ok(name.to_owned())
        }
        _ => bail!("{name:?} is not one normal filename component"),
    }
}

fn read_module(dir: &Path, edit: &Edit) -> Result<ModuleImage> {
    let path = dir.join(&edit.filename);
    let meta = std::fs::symlink_metadata(&path)
        .with_context(|| format!("overlay module {}", path.display()))?;
    if meta.file_type().is_symlink() {
        bail!(
            "overlay module {} is a symlink; v1 requires a regular file inside the overlay \
             directory",
            path.display()
        );
    }
    if !meta.file_type().is_file() {
        bail!("overlay module {} is not a regular file", path.display());
    }
    let canonical = std::fs::canonicalize(&path)
        .with_context(|| format!("overlay module {}", path.display()))?;
    if canonical.parent() != Some(dir) {
        bail!(
            "overlay module {} resolves outside the overlay directory {}",
            path.display(),
            dir.display()
        );
    }
    let bytes = std::fs::read(&canonical)
        .with_context(|| format!("reading overlay module {}", canonical.display()))?;
    let actual = sha256_hex(&bytes);
    if actual != edit.module_sha256 {
        bail!(
            "overlay module {:?}: bytes hash to {actual}, manifest pins {}",
            edit.filename,
            edit.module_sha256
        );
    }
    check_overlay_cubin(&edit.filename, &bytes)?;
    Ok(ModuleImage {
        name: edit.module.clone(),
        filename: edit.filename.clone(),
        bytes: Arc::from(bytes),
    })
}

// ---------------------------------------------------------------------------
// Cubin shape: ELF64 CUDA, and no initialized globals
// ---------------------------------------------------------------------------

fn check_overlay_cubin(filename: &str, bytes: &[u8]) -> Result<()> {
    if !bytes.starts_with(b"\x7fELF") {
        bail!("overlay module {filename:?} is not an ELF cubin");
    }
    if bytes.len() < 64 {
        bail!("overlay module {filename:?} has a truncated ELF header");
    }
    if bytes[4] != 2 || bytes[5] != 1 {
        bail!("overlay module {filename:?} is not a 64-bit little-endian ELF cubin");
    }
    let machine = read_u16(bytes, 18)
        .ok_or_else(|| anyhow!("overlay module {filename:?}: bad ELF header"))?;
    if machine != 190 {
        bail!("overlay module {filename:?} declares ELF machine {machine}, not CUDA (190)");
    }
    let shoff = read_u64(bytes, 40)
        .and_then(|value| usize::try_from(value).ok())
        .ok_or_else(|| anyhow!("overlay module {filename:?}: bad section-header offset"))?;
    let shentsize = usize::from(
        read_u16(bytes, 58)
            .ok_or_else(|| anyhow!("overlay module {filename:?}: bad section-header size"))?,
    );
    let shnum = usize::from(
        read_u16(bytes, 60)
            .ok_or_else(|| anyhow!("overlay module {filename:?}: bad section count"))?,
    );
    let shstrndx = usize::from(
        read_u16(bytes, 62)
            .ok_or_else(|| anyhow!("overlay module {filename:?}: bad section-name index"))?,
    );
    if shnum == 0 {
        return Ok(());
    }
    if shentsize < 64 {
        bail!("overlay module {filename:?}: section headers are {shentsize} B, need at least 64");
    }
    let table_end = shoff
        .checked_add(
            shnum
                .checked_mul(shentsize)
                .ok_or_else(|| anyhow!("overlay module {filename:?}: section table overflows"))?,
        )
        .ok_or_else(|| anyhow!("overlay module {filename:?}: section table overflows"))?;
    if table_end > bytes.len() {
        bail!("overlay module {filename:?}: section table runs past the image");
    }
    if shstrndx >= shnum {
        bail!(
            "overlay module {filename:?}: section-name table index {shstrndx} is outside \
             {shnum} section(s)"
        );
    }
    let shstr = shoff + shstrndx * shentsize;
    let str_offset = read_u64(bytes, shstr + 24)
        .and_then(|value| usize::try_from(value).ok())
        .ok_or_else(|| anyhow!("overlay module {filename:?}: bad section-name offset"))?;
    let str_size = read_u64(bytes, shstr + 32)
        .and_then(|value| usize::try_from(value).ok())
        .ok_or_else(|| anyhow!("overlay module {filename:?}: bad section-name size"))?;
    let str_end = str_offset
        .checked_add(str_size)
        .ok_or_else(|| anyhow!("overlay module {filename:?}: section-name table overflows"))?;
    if str_end > bytes.len() {
        bail!("overlay module {filename:?}: section-name table runs past the image");
    }
    let names = &bytes[str_offset..str_end];
    for section in 0..shnum {
        let base = shoff + section * shentsize;
        let name_offset = usize::try_from(
            read_u32(bytes, base)
                .ok_or_else(|| anyhow!("overlay module {filename:?}: bad section name"))?,
        )
        .expect("a u32 fits usize on the supported hosts");
        let section_type = read_u32(bytes, base + 4)
            .ok_or_else(|| anyhow!("overlay module {filename:?}: bad section type"))?;
        let size = read_u64(bytes, base + 32)
            .ok_or_else(|| anyhow!("overlay module {filename:?}: bad section size"))?;
        let Some(name) = section_name(names, name_offset) else {
            bail!(
                "overlay module {filename:?}: section {section} name is outside the \
                 section-name table"
            );
        };
        // `SHT_NOBITS` (8) is the driver-zeroed, uninitialized case the module
        // loader already produces. Any other non-empty `.init` global section
        // would need a host upload this overlay cannot supply.
        if size > 0 && section_type != 8 && initialized_global_name(name) {
            let name = String::from_utf8_lossy(name);
            bail!(
                "overlay module {filename:?} carries initialized global data in {name:?}; an \
                 overlay module must not require module-global initialization"
            );
        }
    }
    Ok(())
}

fn initialized_global_name(name: &[u8]) -> bool {
    (name.starts_with(b".nv.global") || name.starts_with(b".nv.constant"))
        && name.ends_with(b".init")
}

fn section_name(names: &[u8], offset: usize) -> Option<&[u8]> {
    let rest = names.get(offset..)?;
    let end = rest.iter().position(|byte| *byte == 0)?;
    Some(&rest[..end])
}

fn read_u16(bytes: &[u8], offset: usize) -> Option<u16> {
    Some(u16::from_le_bytes(
        bytes.get(offset..offset + 2)?.try_into().ok()?,
    ))
}

fn read_u32(bytes: &[u8], offset: usize) -> Option<u32> {
    Some(u32::from_le_bytes(
        bytes.get(offset..offset + 4)?.try_into().ok()?,
    ))
}

fn read_u64(bytes: &[u8], offset: usize) -> Option<u64> {
    Some(u64::from_le_bytes(
        bytes.get(offset..offset + 8)?.try_into().ok()?,
    ))
}

// ---------------------------------------------------------------------------
// Binding
// ---------------------------------------------------------------------------

/// One validated edit, before all edits are committed to a rewritten graph.
#[derive(Debug, Clone)]
struct Prepared {
    receipt: Receipt,
    node: Option<Node>,
    /// Slot that holds the replacement in the rewritten graph.
    keep: usize,
    /// Source slots of this edit. A swap has exactly one; a fusion has >= 2.
    sources: BTreeSet<usize>,
    /// Fusion sources other than `keep`.
    removed: Vec<usize>,
    /// Writes the producer contract declares dead. Checked against every
    /// surviving node's arguments once all edits are prepared.
    dead_outputs: Vec<group::DeadOutput>,
}

/// Precomputed per-graph indices shared across all edits in [`apply_edits`].
struct GraphEditIndex<'a> {
    slot_record: Vec<usize>,
    catalog_by_key: HashMap<(&'a str, &'a str, &'a [u32]), usize>,
    has_shadow_meta: bool,
    edge_pairs: Option<HashSet<(usize, usize)>>,
    dangling_by_node: Option<HashMap<usize, (u64, u64)>>,
}

fn bound_arg(nodes: &[Node], position: usize, node: usize, arg: usize) -> Result<&Vec<u8>> {
    let source = nodes.get(node).ok_or_else(|| {
        anyhow!(
            "overlay binding {position} names source {node}; the edit has {}",
            nodes.len()
        )
    })?;
    source.args.get(arg).ok_or_else(|| {
        anyhow!(
            "overlay binding {position} names argument {arg} of source {node}; that node \
             carries {} argument(s)",
            source.args.len()
        )
    })
}

fn prepare_edit(
    index: usize,
    graph: &Graph,
    bodies: &[&[u8]],
    edit: &Edit,
    rank: usize,
    catalog: &[CatalogRow],
    ctx: &GraphEditIndex<'_>,
) -> Result<Prepared> {
    let slot_record = &ctx.slot_record;
    let slot_count = slot_record.len();

    let row_index = ctx
        .catalog_by_key
        .get(&(
            edit.module.as_str(),
            edit.entry.as_str(),
            edit.arg_sizes.as_slice(),
        ))
        .copied()
        .ok_or_else(|| {
            anyhow!(
                "overlay catalog row {} {} {:?} is not installed; call install_catalog before \
                 planning",
                edit.module,
                edit.entry,
                edit.arg_sizes
            )
        })?;

    let mut source_nodes = Vec::with_capacity(edit.sources.len());
    let mut source_rows = Vec::with_capacity(edit.sources.len());
    let mut receipts = Vec::with_capacity(edit.sources.len());
    for source in &edit.sources {
        let record_index = *slot_record.get(source.node).ok_or_else(|| {
            anyhow!(
                "overlay source node {} is outside the graph's {slot_count} non-edge record(s)",
                source.node
            )
        })?;
        let Record::Node(node) = &graph.records[record_index] else {
            bail!(
                "overlay source node {} is not a kernel node; only kernel records can be replaced",
                source.node
            );
        };
        let row = catalog.get(node.catalog as usize).ok_or_else(|| {
            anyhow!(
                "overlay source node {} names catalog {} outside {} row(s)",
                source.node,
                node.catalog,
                catalog.len()
            )
        })?;
        if row.function != source.entry {
            bail!(
                "overlay source node {} is {:?}, manifest names {:?}",
                source.node,
                row.function,
                source.entry
            );
        }
        let actual = sha256_hex(bodies[record_index]);
        if actual != source.node_sha256 {
            bail!(
                "overlay source node {} record hashes to {actual}, manifest pins {}",
                source.node,
                source.node_sha256
            );
        }
        source_nodes.push(node.clone());
        source_rows.push(row);
        receipts.push(SourceReceipt {
            node: source.node,
            entry: source.entry.clone(),
        });
    }
    let source_set: BTreeSet<usize> = edit.sources.iter().map(|source| source.node).collect();
    let source_slots: Vec<usize> = edit.sources.iter().map(|source| source.node).collect();

    let (args, fused) = match &edit.bindings {
        Bindings::Inherit => {
            if edit.sources.len() != 1 {
                bail!(
                    "overlay swap with \"inherit\" bindings has {} sources",
                    edit.sources.len()
                );
            }
            let node = &source_nodes[0];
            // Same ABI: the frozen catalog widths, the captured argument
            // lengths and the manifest must all agree. A longer captured
            // argument (padding) would silently change the driver's copy.
            if source_rows[0].kinds != edit.arg_sizes {
                bail!(
                    "overlay same-ABI swap at node {}: source catalog declares {:?}, manifest \
                     states {:?}",
                    edit.sources[0].node,
                    source_rows[0].kinds,
                    edit.arg_sizes
                );
            }
            if node.args.len() != edit.arg_sizes.len() {
                bail!(
                    "overlay same-ABI swap at node {}: node carries {} argument(s), manifest \
                     states {}",
                    edit.sources[0].node,
                    node.args.len(),
                    edit.arg_sizes.len()
                );
            }
            for (arg, (bytes, width)) in node.args.iter().zip(&edit.arg_sizes).enumerate() {
                if bytes.len() != *width as usize {
                    bail!(
                        "overlay same-ABI swap at node {}: argument {arg} is {} B, manifest \
                         states {width} B",
                        edit.sources[0].node,
                        bytes.len()
                    );
                }
            }
            let installed = &catalog[row_index];
            if installed.attrs != source_rows[0].attrs {
                bail!(
                    "overlay same-ABI swap at node {} changes function attributes; a swap must \
                     keep the source row's attributes unchanged",
                    edit.sources[0].node
                );
            }
            (node.args.clone(), false)
        }
        Bindings::Explicit(bindings) => {
            if bindings.len() != edit.arg_sizes.len() {
                bail!(
                    "overlay explicit binding has {} binding(s) for {} argument width(s)",
                    bindings.len(),
                    edit.arg_sizes.len()
                );
            }
            let mut args = Vec::with_capacity(bindings.len());
            for (position, binding) in bindings.iter().enumerate() {
                let width = edit.arg_sizes[position] as usize;
                match binding {
                    Binding::Copy { node, arg } => {
                        let bytes = bound_arg(&source_nodes, position, *node, *arg)?;
                        if bytes.len() != width {
                            bail!(
                                "overlay binding {position} copies {} B from source {} argument \
                                 {}, manifest states {width} B",
                                bytes.len(),
                                node,
                                arg
                            );
                        }
                        args.push(bytes.clone());
                    }
                    Binding::Slice { node, arg, offset } => {
                        let bytes = bound_arg(&source_nodes, position, *node, *arg)?;
                        let start = usize::try_from(*offset).map_err(|_| {
                            anyhow!(
                                "overlay binding {position}: offset {offset} does not fit the \
                                 host address space"
                            )
                        })?;
                        let end = start.checked_add(width).ok_or_else(|| {
                            anyhow!(
                                "overlay binding {position}: offset {offset} + {width} B \
                                 overflows"
                            )
                        })?;
                        if end > bytes.len() {
                            bail!(
                                "overlay binding {position}: slice {start}..{end} exceeds the \
                                 {} B of source {node} argument {arg}",
                                bytes.len()
                            );
                        }
                        args.push(bytes[start..end].to_vec());
                    }
                    Binding::Literal { value } => {
                        if width != 4 {
                            bail!(
                                "overlay binding {position}: a u32 literal is 4 B but the \
                                 replacement argument is {width} B"
                            );
                        }
                        args.push(value.to_le_bytes().to_vec());
                    }
                }
            }
            if edit.sources.len() == 1 {
                // A one-node explicit rebind is still a swap: the captured
                // launch slots and the source function's attributes survive.
                if catalog[row_index].attrs != source_rows[0].attrs {
                    bail!(
                        "overlay explicit rebind at node {} changes function attributes; a \
                         one-node rebind must keep the source row's attributes unchanged",
                        edit.sources[0].node
                    );
                }
            }
            (args, edit.sources.len() > 1)
        }
    };

    let explicit = matches!(edit.bindings, Bindings::Explicit(_));
    let (grid, block, shared) = if explicit {
        (
            edit.grid
                .ok_or_else(|| anyhow!("overlay explicit edit has no explicit grid"))?,
            edit.block
                .ok_or_else(|| anyhow!("overlay explicit edit has no explicit block"))?,
            edit.shared_bytes
                .ok_or_else(|| anyhow!("overlay explicit edit has no explicit shared_bytes"))?,
        )
    } else {
        let source = &source_nodes[0];
        (
            edit.grid.unwrap_or(source.grid),
            edit.block.unwrap_or(source.block),
            edit.shared_bytes.unwrap_or(source.shared),
        )
    };

    let (keep, removed) = if fused {
        // Load enforces this, but the plan is also a public seam.
        for pair in edit.sources.windows(2) {
            if pair[0].node >= pair[1].node {
                bail!(
                    "overlay fusion sources are not strictly ascending: {} then {}",
                    pair[0].node,
                    pair[1].node
                );
            }
        }
        if (source_set.contains(&0) || source_set.contains(&1)) && ctx.has_shadow_meta {
            bail!(
                "overlay fusion sources [{:?}] remove or renumber a node in the first two slots, \
                 but this graph carries the implicit SHADOW 0 -> 1 dependency the builder adds \
                 beside the signed edges; refusing to change an unreconciled dependency",
                edit.sources
                    .iter()
                    .map(|source| source.node)
                    .collect::<Vec<_>>()
            );
        }
        let edge_pairs = ctx.edge_pairs.as_ref().expect("built for fusion edits");
        for pair in edit.sources.windows(2) {
            let joined = edge_pairs.contains(&(pair[0].node, pair[1].node));
            if !joined {
                if let Some(path) =
                    group::outside_path(graph, slot_count, &source_set, pair[0].node, pair[1].node)
                {
                    bail!(
                        "overlay fusion sources {} and {} are not joined by a direct edge; the \
                         outside path {} joins them, so contracting the group would create a \
                         dependency cycle",
                        pair[0].node,
                        pair[1].node,
                        group::path_text(&path)
                    );
                }
                bail!(
                    "overlay fusion sources {} and {} are not joined by a direct edge and no \
                     path joins them; the chain is not proven ordered",
                    pair[0].node,
                    pair[1].node
                );
            }
        }
        if let Some(dangling) = ctx.dangling_by_node.as_ref() {
            if !dangling.is_empty() {
                for edge in graph.edges() {
                    let from = edge.from as usize;
                    let to = edge.to as usize;
                    if (from >= slot_count || to >= slot_count)
                        && (source_set.contains(&from) || source_set.contains(&to))
                    {
                        bail!(
                            "overlay fusion source has a dangling edge {} -> {}",
                            edge.from,
                            edge.to
                        );
                    }
                }
            }
        }
        for (position, row) in source_rows.iter().enumerate().skip(1) {
            if row.attrs != source_rows[0].attrs {
                bail!(
                    "overlay fusion source nodes {} and {} resolve to different function \
                     attribute sets; a fused row can inherit only attributes every source \
                     agrees on",
                    edit.sources[0].node,
                    edit.sources[position].node
                );
            }
        }
        if catalog[row_index].attrs != source_rows[0].attrs {
            bail!(
                "overlay fusion at source nodes [{:?}]: the installed catalog row does not carry \
                 the sources' shared function attributes; call install_catalog before planning",
                edit.sources
                    .iter()
                    .map(|source| source.node)
                    .collect::<Vec<_>>()
            );
        }
        let keep = edit
            .sources
            .last()
            .expect("a validated edit has a source")
            .node;
        let removed = edit
            .sources
            .iter()
            .map(|source| source.node)
            .filter(|node| *node != keep)
            .collect();
        (keep, removed)
    } else {
        (edit.sources[0].node, Vec::new())
    };

    let dead_outputs = group::check_outputs(
        index,
        &edit.sources,
        &source_nodes,
        &edit.bindings,
        &edit.arg_sizes,
    )?;
    let slots = if fused {
        group::fusion_slots(&source_nodes, &source_slots)?
    } else {
        source_nodes[0].slots.clone()
    };
    let node = Node {
        catalog: row_index as u64,
        grid,
        block,
        shared,
        args,
        slots,
    };
    Ok(Prepared {
        receipt: Receipt {
            rank,
            graph: edit.graph.clone(),
            sources: receipts,
            // Filled once the committed graph numbers its slots.
            replacement_node: 0,
            module: edit.module.clone(),
            entry: edit.entry.clone(),
            grid,
            block,
            shared,
            fused,
        },
        node: Some(node),
        keep,
        sources: source_set,
        removed,
        dead_outputs,
    })
}

/// Scan `args` for any pointer value in `dead_set`, recording the first
/// `(owner, arg, offset)` hit for each matched pointer value.
fn record_dead_hits(
    args: &[Vec<u8>],
    owner: usize,
    dead_set: &HashSet<[u8; 8]>,
    hits: &mut HashMap<[u8; 8], (usize, usize, usize)>,
) {
    for (arg, bytes) in args.iter().enumerate() {
        if bytes.len() < 8 {
            continue;
        }
        if bytes.len() == 8 {
            let word: [u8; 8] = bytes.as_slice().try_into().expect("8 bytes");
            if dead_set.contains(&word) {
                hits.entry(word).or_insert((owner, arg, 0));
            }
            continue;
        }
        for (offset, window) in bytes.windows(8).enumerate() {
            let word: [u8; 8] = window.try_into().expect("8-byte window");
            if dead_set.contains(&word) {
                hits.entry(word).or_insert((owner, arg, offset));
            }
        }
    }
}

/// Validate every edit against the original graph, contract all fusions
/// together, and commit one rewritten record list.
fn apply_edits(
    graph: &mut Graph,
    bodies: &[&[u8]],
    edits: &[&Edit],
    rank: usize,
    catalog: &[CatalogRow],
) -> Result<Vec<Receipt>> {
    let mut slot_record = Vec::with_capacity(graph.records.len());
    for (rec_index, record) in graph.records.iter().enumerate() {
        if !matches!(record, Record::Edge(_)) {
            slot_record.push(rec_index);
        }
    }
    let slot_count = slot_record.len();
    let mut catalog_by_key: HashMap<(&str, &str, &[u32]), usize> =
        HashMap::with_capacity(catalog.len());
    for (pos, row) in catalog.iter().enumerate() {
        catalog_by_key
            .entry((
                row.module.as_str(),
                row.function.as_str(),
                row.kinds.as_slice(),
            ))
            .or_insert(pos);
    }
    let any_fusion = edits.iter().any(|edit| edit.sources.len() > 1);
    let has_shadow_meta = any_fusion && group::has_shadow_meta(graph);
    let (edge_pairs, dangling_by_node) = if any_fusion {
        let mut pairs = HashSet::new();
        let mut dangling = HashMap::new();
        for edge in graph.edges() {
            let from = edge.from as usize;
            let to = edge.to as usize;
            pairs.insert((from, to));
            if from >= slot_count || to >= slot_count {
                if from < slot_count {
                    dangling.entry(from).or_insert((edge.from, edge.to));
                }
                if to < slot_count {
                    dangling.entry(to).or_insert((edge.from, edge.to));
                }
            }
        }
        (Some(pairs), Some(dangling))
    } else {
        (None, None)
    };
    let ctx = GraphEditIndex {
        slot_record,
        catalog_by_key,
        has_shadow_meta,
        edge_pairs,
        dangling_by_node,
    };

    let mut prepared = Vec::with_capacity(edits.len());
    let mut used_sources = vec![false; slot_count];
    for (index, edit) in edits.iter().enumerate() {
        let prepared_edit = prepare_edit(index, graph, bodies, edit, rank, catalog, &ctx)?;
        for &source in &prepared_edit.sources {
            if source >= slot_count || used_sources[source] {
                bail!(
                    "overlay edit {index} of graph {:?} targets node {source}, which another \
                     edit also targets; every source node must belong to exactly one edit",
                    edit.graph
                );
            }
            used_sources[source] = true;
        }
        prepared.push(prepared_edit);
    }
    // A dead write is an operator attestation, but the graph can still
    // contradict it. Any surviving kernel argument or another edit's bound
    // bytes that carry the exact pointer mean the write is live after all.
    // A Record::Bind addresses memory by device name, so without the signed
    // allocation map an exact pointer scan cannot prove that a named bind does
    // not read the buffer; refuse that case instead of claiming a proof.
    let total_dead: usize = prepared.iter().map(|edit| edit.dead_outputs.len()).sum();
    if total_dead > 0 {
        if graph.binds().next().is_some() {
            bail!(
                "overlay dead-write declaration cannot be proven on a graph carrying \
                 Record::Bind device-name references; no allocation map is available to rule \
                 out an indirect read"
            );
        }
        if total_dead == 1 {
            for (index, edit) in prepared.iter().enumerate() {
                for dead in &edit.dead_outputs {
                    for (other_index, other) in prepared.iter().enumerate() {
                        if let Some((arg, offset)) = group::find_pointer(
                            &other.node.as_ref().expect("prepared node").args,
                            &dead.value,
                        ) {
                            bail!(
                                "overlay edit {index}: source node {} declares its write at \
                                 argument {} offset {} (pointer {}) dead, but edit \
                                 {other_index}'s replacement argument {arg} offset {offset} \
                                 carries that pointer",
                                dead.slot,
                                dead.arg,
                                dead.offset,
                                hex::encode(dead.value)
                            );
                        }
                    }
                    let mut slot = 0usize;
                    for record in &graph.records {
                        if matches!(record, Record::Edge(_)) {
                            continue;
                        }
                        let ordinal = slot;
                        slot += 1;
                        let Record::Node(node) = record else {
                            continue;
                        };
                        if used_sources[ordinal] {
                            continue;
                        }
                        if let Some((arg, offset)) = group::find_pointer(&node.args, &dead.value) {
                            bail!(
                                "overlay edit {index}: source node {} declares its write at \
                                 argument {} offset {} (pointer {}) dead, but surviving node \
                                 {ordinal} argument {arg} offset {offset} carries that pointer; \
                                 a known reader cannot be waived",
                                dead.slot,
                                dead.arg,
                                dead.offset,
                                hex::encode(dead.value)
                            );
                        }
                    }
                }
            }
        } else {
            // Multiple dead writes: scan prepared replacements and surviving
            // graph nodes once in O(N * A + D) instead of O(D * N * A),
            // preserving exact first-match error reporting order.
            let mut dead_set: HashSet<[u8; 8]> = HashSet::with_capacity(total_dead);
            for edit in &prepared {
                for dead in &edit.dead_outputs {
                    dead_set.insert(dead.value);
                }
            }
            let mut prepared_hits: HashMap<[u8; 8], (usize, usize, usize)> = HashMap::new();
            for (other_index, other) in prepared.iter().enumerate() {
                record_dead_hits(
                    &other.node.as_ref().expect("prepared node").args,
                    other_index,
                    &dead_set,
                    &mut prepared_hits,
                );
            }
            let mut surviving_hits: HashMap<[u8; 8], (usize, usize, usize)> = HashMap::new();
            let mut slot = 0usize;
            for record in &graph.records {
                if matches!(record, Record::Edge(_)) {
                    continue;
                }
                let ordinal = slot;
                slot += 1;
                let Record::Node(node) = record else {
                    continue;
                };
                if used_sources[ordinal] {
                    continue;
                }
                record_dead_hits(&node.args, ordinal, &dead_set, &mut surviving_hits);
            }
            for (index, edit) in prepared.iter().enumerate() {
                for dead in &edit.dead_outputs {
                    if let Some(&(other_index, arg, offset)) = prepared_hits.get(&dead.value) {
                        bail!(
                            "overlay edit {index}: source node {} declares its write at argument \
                             {} offset {} (pointer {}) dead, but edit {other_index}'s replacement \
                             argument {arg} offset {offset} carries that pointer",
                            dead.slot,
                            dead.arg,
                            dead.offset,
                            hex::encode(dead.value)
                        );
                    }
                    if let Some(&(ordinal, arg, offset)) = surviving_hits.get(&dead.value) {
                        bail!(
                            "overlay edit {index}: source node {} declares its write at argument \
                             {} offset {} (pointer {}) dead, but surviving node {ordinal} \
                             argument {arg} offset {offset} carries that pointer; a known reader \
                             cannot be waived",
                            dead.slot,
                            dead.arg,
                            dead.offset,
                            hex::encode(dead.value)
                        );
                    }
                }
            }
        }
    }
    refuse_cycles(graph, slot_count, &prepared)?;

    let mut removed = vec![false; slot_count];
    let mut replacement_at: Vec<Option<usize>> = vec![None; slot_count];
    let mut removed_by: Vec<Option<usize>> = vec![None; slot_count];
    let mut fusion_of: Vec<Option<usize>> = vec![None; slot_count];
    for (index, edit) in prepared.iter().enumerate() {
        if edit.keep >= slot_count {
            bail!(
                "overlay edit {index} keeps node {} outside the graph",
                edit.keep
            );
        }
        replacement_at[edit.keep] = Some(index);
        if edit.receipt.fused {
            fusion_of[edit.keep] = Some(index);
        }
        for slot in &edit.removed {
            if *slot >= slot_count {
                bail!("overlay edit {index} removes node {slot} outside the graph");
            }
            removed[*slot] = true;
            removed_by[*slot] = Some(index);
            if edit.receipt.fused {
                fusion_of[*slot] = Some(index);
            }
        }
    }
    let mut new_index: Vec<Option<usize>> = vec![None; slot_count];
    let mut next = 0usize;
    for (slot, mapped) in new_index.iter_mut().enumerate() {
        if !removed[slot] {
            *mapped = Some(next);
            next += 1;
        }
    }
    for edit in &mut prepared {
        edit.receipt.replacement_node = new_index[edit.keep]
            .ok_or_else(|| anyhow!("overlay kept node {} disappeared", edit.keep))?;
    }
    // A removed slot resolves to the replacement of the edit that removed it;
    // every kept slot resolves to its new ordinal.
    let resolved_slot: Vec<Option<usize>> = (0..slot_count)
        .map(|slot| match removed_by[slot] {
            Some(edit) => new_index[prepared[edit].keep],
            None => new_index[slot],
        })
        .collect();

    let any_fused = prepared.iter().any(|edit| edit.receipt.fused);
    // Validate internal-edge tags and duplicate contraction tags BEFORE moving
    // `graph.records` so an error leaves the caller's graph intact.
    if any_fused {
        let mut mapped_check: HashMap<(u64, u64), ([u8; 8], bool)> = HashMap::new();
        for edge in graph.edges() {
            let from = edge.from as usize;
            let to = edge.to as usize;
            if from >= slot_count || to >= slot_count {
                continue;
            }
            if fusion_of[from].is_some() && fusion_of[from] == fusion_of[to] {
                if edge.tag != [0; 8] {
                    bail!(
                        "overlay fusion removes internal edge {from} -> {to} carrying \
                         dependency tag {} (from_port {}, to_port {}, type {}); refusing to \
                         treat an annotated early/programmatic dependency as ordinary \
                         completion",
                        hex::encode(edge.tag),
                        edge.tag[0],
                        edge.tag[1],
                        edge.tag[2]
                    );
                }
                continue;
            }
            let remapped = removed[from] || removed[to];
            let from = resolved_slot[from].ok_or_else(|| {
                anyhow!(
                    "overlay graph edge {} -> {to} leaves a removed node",
                    edge.from
                )
            })?;
            let to = resolved_slot[to].ok_or_else(|| {
                anyhow!(
                    "overlay graph edge {} -> {to} enters a removed node",
                    edge.from
                )
            })?;
            let pair = (from as u64, to as u64);
            match mapped_check.get(&pair) {
                Some((previous_tag, previous_remapped)) if *previous_remapped || remapped => {
                    if *previous_tag != edge.tag {
                        bail!(
                            "overlay contraction maps two edges onto dependency {from} \
                             -> {to} with incompatible tags {} and {}; preserve unique \
                             equal tags or fail rather than pick one",
                            hex::encode(*previous_tag),
                            hex::encode(edge.tag)
                        );
                    }
                }
                Some(_) => {}
                None => {
                    mapped_check.insert(pair, (edge.tag, remapped));
                }
            }
        }
    }

    let old_records = std::mem::take(&mut graph.records);
    let mut records = Vec::with_capacity(
        old_records
            .len()
            .saturating_sub(prepared.iter().map(|edit| edit.removed.len()).sum()),
    );
    let mut mapped_edges: Option<HashMap<(u64, u64), bool>> = any_fused.then(HashMap::new);
    let mut ordinal = 0usize;
    for record in old_records {
        match record {
            Record::Edge(edge) => {
                let from = edge.from as usize;
                let to = edge.to as usize;
                if from >= slot_count || to >= slot_count {
                    let mapped_from = if from < slot_count {
                        resolved_slot[from].unwrap_or(from)
                    } else {
                        from
                    };
                    let mapped_to = if to < slot_count {
                        resolved_slot[to].unwrap_or(to)
                    } else {
                        to
                    };
                    records.push(Record::Edge(Edge {
                        from: mapped_from as u64,
                        to: mapped_to as u64,
                        tag: edge.tag,
                    }));
                    continue;
                }
                if fusion_of[from].is_some() && fusion_of[from] == fusion_of[to] {
                    continue;
                }
                let remapped = removed[from] || removed[to];
                let from = resolved_slot[from].expect("validated edge source");
                let to = resolved_slot[to].expect("validated edge target");
                let pair = (from as u64, to as u64);
                if let Some(mapped_edges) = mapped_edges.as_mut() {
                    match mapped_edges.get(&pair) {
                        Some(previous_remapped) if *previous_remapped || remapped => {
                            continue;
                        }
                        Some(_) => {}
                        None => {
                            mapped_edges.insert(pair, remapped);
                        }
                    }
                }
                records.push(Record::Edge(Edge {
                    from: from as u64,
                    to: to as u64,
                    tag: edge.tag,
                }));
            }
            other => {
                let slot = ordinal;
                ordinal += 1;
                if removed[slot] {
                    continue;
                }
                match replacement_at[slot] {
                    Some(edit) => records.push(Record::Node(
                        prepared[edit].node.take().expect("replacement node"),
                    )),
                    None => records.push(other),
                }
            }
        }
    }
    graph.records = records;
    Ok(prepared.into_iter().map(|edit| edit.receipt).collect())
}

/// Contract every fusion's source set into one quotient component and prove
/// the result is acyclic. This is the "all edits at once" check: two fusions
/// compose correctly only if replacing each chain by one node cannot create a
/// cycle through outside nodes or through the other fusion.
fn refuse_cycles(graph: &Graph, slot_count: usize, prepared: &[Prepared]) -> Result<()> {
    if !prepared.iter().any(|edit| edit.receipt.fused) {
        return Ok(());
    }
    // Slots keep their own component. Each fusion gets one fresh component;
    // a swap removes nothing, so its source slot is already its component.
    let mut fusion_of: Vec<Option<usize>> = vec![None; slot_count];
    let mut fusion_component: Vec<Option<usize>> = vec![None; prepared.len()];
    let mut components = slot_count;
    for (index, edit) in prepared.iter().enumerate() {
        if !edit.receipt.fused {
            continue;
        }
        let component = components;
        components += 1;
        fusion_component[index] = Some(component);
        for slot in &edit.sources {
            if *slot >= slot_count {
                bail!("overlay fusion source {slot} is outside the graph");
            }
            fusion_of[*slot] = Some(index);
        }
    }
    let component = |slot: usize| -> usize {
        fusion_of[slot]
            .and_then(|index| fusion_component[index])
            .unwrap_or(slot)
    };
    let mut adjacency: Vec<Vec<usize>> = vec![Vec::new(); components];
    let mut indegree = vec![0usize; components];
    for edge in graph.edges() {
        let from = edge.from as usize;
        let to = edge.to as usize;
        if from >= slot_count || to >= slot_count {
            continue;
        }
        if let (Some(a), Some(b)) = (fusion_of[from], fusion_of[to]) {
            if a == b {
                continue; // this fusion's internal edge is removed
            }
        }
        let from = component(from);
        let to = component(to);
        if from == to {
            bail!(
                "overlay edits contract graph into a dependency cycle at component {from}: an \
                 outside node joins two nodes of the same fusion"
            );
        }
        adjacency[from].push(to);
    }
    for next in &mut adjacency {
        if next.len() > 1 {
            next.sort_unstable();
            next.dedup();
        }
        for &to in next.iter() {
            indegree[to] += 1;
        }
    }
    let mut queue: std::collections::VecDeque<usize> = indegree
        .iter()
        .enumerate()
        .filter(|(_, degree)| **degree == 0)
        .map(|(node, _)| node)
        .collect();
    let mut seen = 0usize;
    while let Some(node) = queue.pop_front() {
        seen += 1;
        for &next in &adjacency[node] {
            indegree[next] -= 1;
            if indegree[next] == 0 {
                queue.push_back(next);
            }
        }
    }
    if seen != components {
        // Kahn leaves cycles *and their descendants*. Walk predecessors in
        // the residual graph: every remaining vertex has a remaining parent,
        // so the first repetition identifies a real cycle, not a blocked tail.
        let mut parent = vec![None; components];
        for (from, successors) in adjacency.iter().enumerate() {
            if indegree[from] != 0 {
                for &to in successors {
                    parent[to] = Some(from);
                }
            }
        }
        let mut node = indegree.iter().position(|&n| n > 0).unwrap();
        let mut position = BTreeMap::new();
        let mut path = Vec::new();
        let first = loop {
            if let Some(first) = position.insert(node, path.len()) {
                break first;
            }
            path.push(node);
            node = parent[node].expect("a residual vertex has a predecessor");
        };
        path.push(node);
        let cycle = path[first..]
            .iter()
            .rev()
            .map(|&component| {
                fusion_component
                    .iter()
                    .enumerate()
                    .find(|(_, id)| **id == Some(component))
                    .map_or_else(
                        || component.to_string(),
                        |(edit, _)| format!("fusion{:?}", prepared[edit].sources),
                    )
            })
            .collect::<Vec<_>>()
            .join(" -> ");
        bail!("overlay edits create a dependency cycle: {cycle}");
    }
    Ok(())
}

fn record_bodies(encoded: &[u8]) -> Result<Vec<&[u8]>> {
    let mut bodies = Vec::new();
    let mut offset = 0usize;
    while offset < encoded.len() {
        if encoded.len() - offset < 4 {
            bail!("graph encoding ends with a partial record length");
        }
        let len = u32::from_le_bytes(
            encoded[offset..offset + 4]
                .try_into()
                .expect("the slice is four bytes"),
        ) as usize;
        if len == 0 || offset + 4 + len > encoded.len() {
            bail!("graph encoding declares a {len} B record past its end");
        }
        bodies.push(&encoded[offset + 4..offset + 4 + len]);
        offset += 4 + len;
    }
    Ok(bodies)
}

fn digest_hex(text: &str, what: &str) -> Result<String> {
    if text.len() != 64 {
        bail!("{what} must be 64 hex characters, got {:?}", text.len());
    }
    let bytes = hex::decode(text).map_err(|error| anyhow!("{what}: {error}"))?;
    if bytes.len() != 32 {
        bail!("{what} decodes to {} B, need 32", bytes.len());
    }
    Ok(hex::encode(bytes))
}

fn sha256_hex(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
#[rustfmt::skip]
mod tests;
