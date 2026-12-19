//! Signed kindle node overlays for a payload-v2 package.
//!
//! A flarepack patch table can add two authenticated frontend assets without
//! rewriting the package's captured graphs:
//!
//! * `kindle.nodes` — this module's JSON schema, naming the exact node
//!   substitutions and the cubin asset;
//! * `kindle.kernels` — one SM120 cubin carrying the kindle entry points.
//!
//! The package's graph blobs stay byte-identical and signed by the base
//! publisher's data; the patch re-signs the envelope with the publisher that
//! supplies the overlay. Ember matches nodes by the signed catalog function
//! name (or, when the publisher strips symbols to `_fN`, by the frozen
//! parameter widths), rewrites the launch from the node's own arguments, and
//! patches a graph only when every matched node has the frozen ABI. There is
//! no partial graph: every matching rule stages its rewrite on one candidate,
//! and the candidate is returned only after the last rule succeeds, so a node
//! the plan cannot prove (in any rule) leaves the whole graph on the package's
//! kernels and a later refusal also drops an earlier rewrite.
//!
//! Two substitutions are defined:
//!
//! * `engram_fused`: the package's `dsv41_engram_gather_kernel` ->
//!   `dsv41_fp8_gemv_kernel` pair becomes one
//!   `dsv41_fp8_gemv_engram_fused_kernel` node. The gather's output pointers
//!   must be exactly the gemv's input pointers, the pair must be joined by an
//!   edge, and nothing else may read those pointers.
//! * `batched_gemv`: a remaining `dsv41_fp8_gemv_kernel` becomes
//!   `dsv41_fp8_gemv_batched_kernel` with the phase-3 row tile. This is the
//!   same arithmetic with more rows per block, so the per-row result is
//!   bit-identical to the batch-1 kernel.
//!
//! The overlay does not carry addresses or capacities. A package may have a
//! different VA map, a different rank count or a different graph width; the
//! node's own arguments are the launch contract.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use anyhow::{bail, Context, Result};
use ember_core::graph::{Edge, Graph, Node, Record};
use ember_core::manifest::{Backing, CatalogRow};
use serde::{Deserialize, Serialize};
use sha2::Digest;

/// A structured refusal at the overlay seam. `KernelDigestMismatch` is typed
/// so a caller can distinguish a tampered cubin from an I/O or parse failure
/// without matching prose.
#[derive(Debug, thiserror::Error)]
pub(crate) enum Error {
    #[error("kindle kernel asset sha256 {actual} != overlay {expected}")]
    KernelDigestMismatch { expected: String, actual: String },
}

pub(crate) const OVERLAY_ASSET: &str = "kindle.nodes";
pub(crate) const KERNEL_ASSET: &str = "kindle.kernels";
pub(crate) const MODULE: &str = "kindle-overlay";
pub(crate) const SCHEMA: &str = "flare.kindle-nodes.v1";

/// Operator choice for the signed overlay.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum)]
pub(crate) enum Mode {
    /// Apply a present overlay; a package without one boots unchanged.
    #[default]
    Auto,
    /// Never read or apply an overlay.
    Off,
    /// Refuse boot when the package carries no signed overlay.
    Require,
}

pub(crate) const BATCHED: &str = "dsv41_fp8_gemv_batched_kernel";
pub(crate) const FUSED: &str = "dsv41_fp8_gemv_engram_fused_kernel";
pub(crate) const GATHER: &str = "dsv41_engram_gather_kernel";
pub(crate) const GEMV: &str = "dsv41_fp8_gemv_kernel";

const BATCHED_WIDTHS: &[u32] = &[8, 8, 8, 8, 8, 4, 4, 4, 4];
const FUSED_WIDTHS: &[u32] = &[8, 8, 8, 8, 8, 8, 4, 4, 4, 4, 4, 4, 4];
const GATHER_WIDTHS: &[u32] = &[8, 8, 8, 8, 8, 4, 4, 4, 4];
const GEMV_WIDTHS: &[u32] = &[8, 8, 8, 8, 8, 4, 4, 4];

/// The package's batch-1 GEMV is the frozen eight-argument row.
const GEMV_ARGS: usize = 8;
const BATCHED_ARGS: usize = 9;
const FUSED_ARGS: usize = 13;

fn default_match() -> String {
    "auto".to_string()
}

/// How a rule finds its source nodes. `function` trusts the signed catalog
/// name (flarepack-built packages keep semantic symbols); `abi` matches the
/// frozen parameter widths (the publisher strips names to `_fN`); `auto`
/// uses the name when at least one node carries it and the ABI otherwise.
fn valid_match(mode: &str) -> bool {
    matches!(mode, "auto" | "function" | "abi")
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Function {
    pub symbol: String,
    pub parameter_sizes: Vec<u32>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct BatchedGemv {
    pub id: String,
    pub kind: String,
    pub source: String,
    pub target: String,
    pub graphs: Vec<String>,
    #[serde(default = "default_match", rename = "match")]
    pub match_mode: String,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct EngramFused {
    pub id: String,
    pub kind: String,
    pub gather: String,
    pub gemv: String,
    pub target: String,
    pub graphs: Vec<String>,
    #[serde(default = "default_match", rename = "match")]
    pub match_mode: String,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(untagged)]
pub(crate) enum Rule {
    Batched(BatchedGemv),
    Fused(EngramFused),
    Sequence(crate::kindle_seq::SequenceRule),
    Routed(crate::kindle_seq::RoutedSequenceRule),
    Replace(crate::kindle_seq::SymbolReplaceRule),
}

impl Rule {
    fn id(&self) -> &str {
        match self {
            Self::Batched(rule) => &rule.id,
            Self::Fused(rule) => &rule.id,
            Self::Sequence(rule) => &rule.id,
            Self::Routed(rule) => &rule.id,
            Self::Replace(rule) => &rule.id,
        }
    }

    fn target(&self) -> &str {
        match self {
            Self::Batched(rule) => &rule.target,
            Self::Fused(rule) => &rule.target,
            Self::Sequence(rule) => rule.targets.first().map(String::as_str).unwrap_or(""),
            Self::Routed(rule) => rule.targets.first().map(String::as_str).unwrap_or(""),
            Self::Replace(rule) => &rule.target,
        }
    }

    fn match_mode(&self) -> &str {
        match self {
            Self::Batched(rule) => &rule.match_mode,
            Self::Fused(rule) => &rule.match_mode,
            Self::Sequence(rule) => &rule.match_mode,
            Self::Routed(rule) => &rule.match_mode,
            Self::Replace(rule) => &rule.match_mode,
        }
    }

    pub(crate) fn graphs(&self) -> &[String] {
        match self {
            Self::Batched(rule) => &rule.graphs,
            Self::Fused(rule) => &rule.graphs,
            Self::Sequence(rule) => &rule.graphs,
            Self::Routed(rule) => &rule.graphs,
            Self::Replace(rule) => &rule.graphs,
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Overlay {
    pub schema: String,
    pub asset: String,
    pub asset_sha256: String,
    pub arch: String,
    pub functions: Vec<Function>,
    pub rules: Vec<Rule>,
}

/// A parsed overlay plus the catalog indices Ember assigned to its targets.
#[derive(Clone, Debug)]
pub(crate) struct Loaded {
    pub overlay: Overlay,
    /// `symbol -> catalog index`, appended after the package's signed rows.
    pub targets: BTreeMap<String, usize>,
    /// The cubin bytes; kept so a command can report the digest without a
    /// second asset read.
    pub cubin: Vec<u8>,
    /// The tail arena the routed rules carve their routing arrays from. `None`
    /// until [`Loaded::configure_scratch`] runs, and after a failed
    /// configuration in `auto` mode so `plan_graph` refuses the graph.
    pub scratch: Option<crate::kindle_seq::ScratchArena>,
}

impl Overlay {
    pub(crate) fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let overlay: Overlay =
            serde_json::from_slice(bytes).context("parse kindle.nodes overlay")?;
        overlay.validate()?;
        Ok(overlay)
    }

    fn validate(&self) -> Result<()> {
        if self.schema != SCHEMA {
            bail!("kindle overlay schema {:?} is not {SCHEMA:?}", self.schema);
        }
        if self.asset.is_empty() {
            bail!("kindle overlay asset name is empty");
        }
        if self.asset_sha256.len() != 64
            || !self
                .asset_sha256
                .bytes()
                .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
        {
            bail!("kindle overlay asset_sha256 is not 64 lowercase hex characters");
        }
        if self.arch.is_empty() {
            bail!("kindle overlay arch is empty");
        }
        if self.functions.is_empty() || self.rules.is_empty() {
            bail!("kindle overlay must declare at least one function and one rule");
        }
        // A `launch_sequence` rule names four target symbols whose widths are
        // fixed by their role. Collect them first so the function table can
        // admit exactly those symbols without weakening the two frozen rules.
        let expected: [&[u32]; 4] = [
            crate::kindle_seq::QUANT_WIDTHS,
            crate::kindle_seq::GATEUP_WIDTHS,
            crate::kindle_seq::DOWN_WIDTHS,
            crate::kindle_seq::SCATTER_WIDTHS,
        ];
        let mut sequence_symbols: BTreeMap<&str, &[u32]> = BTreeMap::new();
        for rule in &self.rules {
            if let Rule::Sequence(rule) = rule {
                if rule.targets.len() != 4 {
                    bail!(
                        "rule {:?} declares {} sequence targets, expected 4",
                        rule.id,
                        rule.targets.len()
                    );
                }
                for (index, symbol) in rule.targets.iter().enumerate() {
                    if sequence_symbols
                        .insert(symbol.as_str(), expected[index])
                        .is_some()
                    {
                        bail!("kindle overlay repeats sequence target symbol {symbol:?}");
                    }
                }
            }
        }
        // A `routed_sequence` rule names four (tp 1) or five (tp 2) target
        // symbols. Two rules may share a symbol (`kindle_mini_route`) only at
        // the same widths; a symbol inside one rule may appear once.
        let mut routed_symbols: BTreeMap<&str, &[u32]> = BTreeMap::new();
        for rule in &self.rules {
            if let Rule::Routed(rule) = rule {
                let roles = crate::kindle_seq::routed_roles(rule.tp).ok_or_else(|| {
                    anyhow::anyhow!(
                        "rule {:?} declares tp {}; routed_sequence supports tp 1 and 2",
                        rule.id,
                        rule.tp
                    )
                })?;
                if rule.targets.len() != roles.len() {
                    bail!(
                        "rule {:?} declares {} routed_sequence targets, expected {} for tp {}",
                        rule.id,
                        rule.targets.len(),
                        roles.len(),
                        rule.tp
                    );
                }
                let mut own = BTreeSet::new();
                for (index, symbol) in rule.targets.iter().enumerate() {
                    if !own.insert(symbol.as_str()) {
                        bail!("rule {:?} repeats target symbol {symbol:?}", rule.id);
                    }
                    let widths = roles[index];
                    match routed_symbols.get(symbol.as_str()) {
                        Some(existing) if *existing == widths => {}
                        Some(existing) => bail!(
                            "kindle overlay declares {symbol:?} at widths {existing:?} and {widths:?}"
                        ),
                        None => {
                            routed_symbols.insert(symbol.as_str(), widths);
                        }
                    }
                }
            }
        }
        // A `symbol_replace` rule names exactly one target symbol whose ABI is
        // the source's, verbatim. The source is a package symbol, so only the
        // target joins the function table.
        let mut replace_symbols: BTreeMap<&str, &[u32]> = BTreeMap::new();
        for rule in &self.rules {
            if let Rule::Replace(rule) = rule {
                if rule.kind != crate::kindle_seq::REPLACE_KIND {
                    bail!(
                        "rule {:?} is not the symbol_replace shape this build knows",
                        rule.id
                    );
                }
                if rule.source.is_empty() || rule.target.is_empty() {
                    bail!("rule {:?} has an empty source or target", rule.id);
                }
                if rule.source == rule.target {
                    bail!("rule {:?} replaces a symbol with itself", rule.id);
                }
                if !rule.widths_ok() {
                    bail!(
                        "rule {:?} parameter widths {:?} / launch {:?} are not a pointer-prefix ABI with two scalar launch arguments",
                        rule.id,
                        rule.parameter_sizes,
                        rule.launch
                    );
                }
                match replace_symbols.get(rule.target.as_str()) {
                    Some(existing) if *existing == rule.parameter_sizes.as_slice() => {}
                    Some(existing) => bail!(
                        "kindle overlay declares {:?} at widths {existing:?} and {:?}",
                        rule.target,
                        rule.parameter_sizes
                    ),
                    None => {
                        replace_symbols.insert(rule.target.as_str(), &rule.parameter_sizes);
                    }
                }
            }
        }
        let mut symbols = BTreeSet::new();
        for function in &self.functions {
            if !symbols.insert(function.symbol.as_str()) {
                bail!("kindle overlay repeats function {}", function.symbol);
            }
            let frozen = match function.symbol.as_str() {
                BATCHED => BATCHED_WIDTHS,
                FUSED => FUSED_WIDTHS,
                other => match sequence_symbols.get(other) {
                    Some(widths) if function.parameter_sizes.as_slice() == *widths => continue,
                    Some(widths) => bail!(
                        "{} parameter widths {:?} != sequence role {widths:?}",
                        function.symbol,
                        function.parameter_sizes
                    ),
                    None => match routed_symbols.get(other) {
                        Some(widths) if function.parameter_sizes.as_slice() == *widths => continue,
                        Some(widths) => bail!(
                            "{} parameter widths {:?} != routed role {widths:?}",
                            function.symbol,
                            function.parameter_sizes
                        ),
                        None => match replace_symbols.get(other) {
                            Some(widths) if function.parameter_sizes.as_slice() == *widths => {
                                continue
                            }
                            Some(widths) => bail!(
                                "{} parameter widths {:?} != symbol_replace widths {widths:?}",
                                function.symbol,
                                function.parameter_sizes
                            ),
                            None => bail!("kindle overlay names unsupported function {other:?}"),
                        },
                    },
                },
            };
            if function.parameter_sizes != frozen {
                bail!(
                    "{} parameter widths {:?} != frozen {frozen:?}",
                    function.symbol,
                    function.parameter_sizes
                );
            }
        }
        let mut ids = BTreeSet::new();
        let mut fused_seen = false;
        let has_fused = self.rules.iter().any(|rule| matches!(rule, Rule::Fused(_)));
        for rule in &self.rules {
            if !ids.insert(rule.id()) {
                bail!("kindle overlay repeats rule id {:?}", rule.id());
            }
            if !symbols.contains(rule.target()) {
                bail!(
                    "rule {:?} targets undeclared function {:?}",
                    rule.id(),
                    rule.target()
                );
            }
            if rule.graphs().is_empty() {
                bail!("rule {:?} declares no graph patterns", rule.id());
            }
            for pattern in rule.graphs() {
                if pattern.is_empty()
                    || pattern.matches('*').count() > 1
                    || (pattern.contains('*') && !pattern.ends_with('*'))
                {
                    bail!(
                        "rule {:?} graph pattern {pattern:?} is not a prefix glob",
                        rule.id()
                    );
                }
            }
            if !valid_match(rule.match_mode()) {
                bail!(
                    "rule {:?} match {:?} is not auto, function or abi",
                    rule.id(),
                    rule.match_mode()
                );
            }
            match rule {
                Rule::Batched(rule) => {
                    if rule.kind != "batched_gemv" || rule.source != GEMV || rule.target != BATCHED
                    {
                        bail!(
                            "rule {:?} is not the batched_gemv shape this build knows",
                            rule.id
                        );
                    }
                    if has_fused && !fused_seen {
                        bail!(
                            "rule {:?}: engram_fused must run before batched_gemv",
                            rule.id
                        );
                    }
                }
                Rule::Fused(rule) => {
                    if rule.kind != "engram_fused"
                        || rule.gather != GATHER
                        || rule.gemv != GEMV
                        || rule.target != FUSED
                    {
                        bail!(
                            "rule {:?} is not the engram_fused shape this build knows",
                            rule.id
                        );
                    }
                    fused_seen = true;
                }
                Rule::Sequence(rule) => {
                    if rule.kind != crate::kindle_seq::KIND || rule.source.is_empty() {
                        bail!(
                            "rule {:?} is not the launch_sequence shape this build knows",
                            rule.id
                        );
                    }
                    if !rule.widths_ok() {
                        bail!(
                            "rule {:?} source_parameter_sizes {:?} != frozen {:?}",
                            rule.id,
                            rule.source_parameter_sizes,
                            crate::kindle_seq::SOURCE_WIDTHS
                        );
                    }
                    for (index, symbol) in rule.targets.iter().enumerate() {
                        let declared = self
                            .functions
                            .iter()
                            .find(|function| &function.symbol == symbol)
                            .ok_or_else(|| {
                                anyhow::anyhow!(
                                    "rule {:?} targets undeclared function {symbol:?}",
                                    rule.id
                                )
                            })?;
                        if declared.parameter_sizes.as_slice() != expected[index] {
                            bail!(
                                "rule {:?} target {} has widths {:?}, expected role {index} {:?}",
                                rule.id,
                                symbol,
                                declared.parameter_sizes,
                                expected[index]
                            );
                        }
                    }
                    if rule.targets.iter().any(|symbol| symbol == &rule.source) {
                        bail!("rule {:?} lists its source as a target", rule.id);
                    }
                }
                Rule::Routed(rule) => {
                    if rule.kind != crate::kindle_seq::ROUTED_KIND
                        || rule.gateup.is_empty()
                        || rule.act.is_empty()
                        || rule.phase2.is_empty()
                    {
                        bail!(
                            "rule {:?} is not the routed_sequence shape this build knows",
                            rule.id
                        );
                    }
                    if rule.gateup == rule.act
                        || rule.gateup == rule.phase2
                        || rule.act == rule.phase2
                    {
                        bail!(
                            "rule {:?} names the same source symbol for two of gateup/act/phase2",
                            rule.id
                        );
                    }
                    if rule.scratch_device.is_empty() {
                        bail!("rule {:?} declares no scratch device", rule.id);
                    }
                    if rule.targets.iter().any(|symbol| {
                        symbol == &rule.gateup || symbol == &rule.act || symbol == &rule.phase2
                    }) {
                        bail!("rule {:?} lists its source as a target", rule.id);
                    }
                    if let Err(error) = rule.geometry.total_pairs() {
                        bail!("rule {:?}: {error:#}", rule.id);
                    }
                    let roles = crate::kindle_seq::routed_roles(rule.tp).ok_or_else(|| {
                        anyhow::anyhow!(
                            "rule {:?} declares tp {}; routed_sequence supports tp 1 and 2",
                            rule.id,
                            rule.tp
                        )
                    })?;
                    if rule.targets.len() != roles.len() {
                        bail!(
                            "rule {:?} declares {} routed_sequence targets, expected {} for tp {}",
                            rule.id,
                            rule.targets.len(),
                            roles.len(),
                            rule.tp
                        );
                    }
                    for (index, symbol) in rule.targets.iter().enumerate() {
                        let declared = self
                            .functions
                            .iter()
                            .find(|function| &function.symbol == symbol)
                            .ok_or_else(|| {
                                anyhow::anyhow!(
                                    "rule {:?} targets undeclared function {symbol:?}",
                                    rule.id
                                )
                            })?;
                        if declared.parameter_sizes.as_slice() != roles[index] {
                            bail!(
                                "rule {:?} target {} has widths {:?}, expected role {index} {:?}",
                                rule.id,
                                symbol,
                                declared.parameter_sizes,
                                roles[index]
                            );
                        }
                    }
                }
                Rule::Replace(rule) => {
                    let declared = self
                        .functions
                        .iter()
                        .find(|function| function.symbol == rule.target)
                        .ok_or_else(|| {
                            anyhow::anyhow!(
                                "rule {:?} targets undeclared function {:?}",
                                rule.id,
                                rule.target
                            )
                        })?;
                    if declared.parameter_sizes != rule.parameter_sizes {
                        bail!(
                            "rule {:?} target {} has widths {:?}, expected the source ABI {:?}",
                            rule.id,
                            rule.target,
                            declared.parameter_sizes,
                            rule.parameter_sizes
                        );
                    }
                }
            }
        }
        if has_fused && !fused_seen {
            bail!("kindle overlay has an engram_fused rule that never validated");
        }
        Ok(())
    }

    fn catalog_rows(&self) -> Vec<CatalogRow> {
        self.functions
            .iter()
            .map(|function| CatalogRow {
                module: MODULE.to_string(),
                function: function.symbol.clone(),
                kinds: function.parameter_sizes.clone(),
                attrs: Vec::new(),
            })
            .collect()
    }
}

/// Read and authenticate the two assets. `None` means this package carries no
/// kindle overlay; a malformed or mismatched overlay is an error, never a
/// silent fallback.
pub(crate) fn load(pkg: &mut ember_core::Package) -> Result<Option<Loaded>> {
    let names: Vec<String> = pkg.assets()?.into_iter().map(|asset| asset.name).collect();
    if !names.iter().any(|name| name == OVERLAY_ASSET) {
        if names.iter().any(|name| name == KERNEL_ASSET) {
            bail!("package carries {KERNEL_ASSET} without {OVERLAY_ASSET}");
        }
        return Ok(None);
    }
    let bytes = pkg
        .read_asset(OVERLAY_ASSET)
        .with_context(|| format!("read signed asset {OVERLAY_ASSET}"))?;
    let overlay = Overlay::from_bytes(&bytes)?;
    if overlay.asset != KERNEL_ASSET {
        bail!(
            "kindle overlay names asset {:?}; this build reads {KERNEL_ASSET}",
            overlay.asset
        );
    }
    let cubin = pkg
        .read_asset(KERNEL_ASSET)
        .with_context(|| format!("read signed asset {KERNEL_ASSET}"))?;
    let actual = hex::encode(sha2::Sha256::digest(&cubin));
    if actual != overlay.asset_sha256 {
        return Err(Error::KernelDigestMismatch {
            expected: overlay.asset_sha256.clone(),
            actual,
        }
        .into());
    }
    Ok(Some(Loaded {
        overlay,
        targets: BTreeMap::new(),
        cubin,
        scratch: None,
    }))
}

impl Loaded {
    /// Append this overlay's catalog rows to `catalog` and return the target
    /// index map. Called once, when the session loads the module.
    pub(crate) fn install_catalog(
        &mut self,
        catalog: &mut Vec<CatalogRow>,
    ) -> BTreeMap<String, usize> {
        let start = catalog.len();
        let rows = self.overlay.catalog_rows();
        for (offset, row) in rows.iter().enumerate() {
            self.targets.insert(row.function.clone(), start + offset);
        }
        catalog.extend(rows);
        self.targets.clone()
    }

    /// Resolve the routed rules' scratch device and prove the arena's range is
    /// one the package itself leaves spare.
    ///
    /// Every routed rule names one package device; the arena is the last
    /// `max(rule.scratch_bytes())` bytes of that device's *mapped* range
    /// (`device.size`, the range `session.rs` maps — `size2` is only the
    /// package's declared extent and never lengthens it). A missing device, a
    /// device shorter than the rules need, a named allocation that carries a
    /// payload, or an arena that overlaps any address the package already uses
    /// is an error: the caller decides `require` (fail boot) or `auto`
    /// (leave `scratch` unset, so `plan_graph` refuses every routed graph and
    /// the package nodes stay). Nothing here replaces the package's nodes; only
    /// `Ok` does, via the returned arena.
    ///
    /// The proof is everything the signed directory exposes:
    ///
    /// * the named allocation must be storage-less (a `Device` allocation with
    ///   no payload extent), so no package data lives anywhere in its mapped
    ///   range;
    /// * no recorded payload extent of *any* allocation may overlap the arena;
    /// * no other allocation's mapped range may overlap it;
    /// * no scheduler buffer backed by a declared device may overlap it.
    ///
    /// The package's activation bands are not part of the directory, so a band
    /// the packager does not publish cannot be checked here: the storage-less
    /// allocation is the package's own statement that its whole range is free,
    /// and a package that fails these checks keeps its own nodes.
    pub(crate) fn configure_scratch(&mut self, dir: &ember_core::Directory) -> Result<()> {
        self.scratch = None;
        let mut device_name: Option<&str> = None;
        let mut bytes = 0u64;
        for rule in &self.overlay.rules {
            let Rule::Routed(rule) = rule else {
                continue;
            };
            if rule.scratch_device.is_empty() {
                bail!("rule {:?} declares no scratch device", rule.id);
            }
            match device_name {
                None => device_name = Some(rule.scratch_device.as_str()),
                Some(name) if name != rule.scratch_device => bail!(
                    "routed rules name different scratch devices ({name:?} and {:?}); \
                     one arena cannot serve both",
                    rule.scratch_device
                ),
                Some(_) => {}
            }
            bytes = bytes.max(rule.scratch_bytes());
        }
        let Some(name) = device_name else {
            return Ok(());
        };
        let device = dir.device(name).ok_or_else(|| {
            anyhow::anyhow!(
                "routed rules name scratch device {name:?}; the package plan has no such allocation"
            )
        })?;
        if device.memory != ember_core::Memory::Device {
            bail!(
                "routed rules name scratch device {name:?}; it is {:?} memory, not a device allocation",
                device.memory
            );
        }
        // A storage-less allocation is the package's own statement that no
        // payload lands anywhere in its mapped range. A storage-backed device
        // may be used by the front of the range, and a band the directory does
        // not publish could reach into the tail; both fail closed.
        if !device.extents.is_empty() {
            bail!(
                "routed rules name scratch device {name:?}, which carries {} payload extent(s); \
                 only a storage-less allocation whose whole range is spare can host the arena",
                device.extents.len()
            );
        }
        // The mapped range is `size`. `size2` is what the package *declares*;
        // using `size.max(size2)` here would place the arena past the bytes
        // `session.rs` actually maps whenever the declaration is larger.
        let size = device.size;
        if bytes > size {
            bail!("routed rules need {bytes} B of scratch but device {name:?} maps {size} B");
        }
        let end = checked_end(device.va, size, "scratch device")?;
        let Some(base) = end.checked_sub(bytes) else {
            bail!("device {name:?} tail at {end:#x} underflows {bytes} B");
        };

        // Nothing the package records may live in the arena.
        for other in &dir.devices {
            for extent in &other.extents {
                let start = checked_end(other.va, extent.dst_offset, "payload extent")?;
                let stop = checked_end(start, extent.length, "payload extent")?;
                if ranges_overlap(start, extent.length, base, bytes) {
                    bail!(
                        "the routed scratch arena {base:#x}..{end:#x} on device {name:?} \
                         overlaps {start:#x}..{stop:#x}, the payload extent of {}; \
                         the tail is not spare",
                        other.name
                    );
                }
            }
            if other.name == name || other.va == 0 || other.size == 0 {
                continue;
            }
            let stop = checked_end(other.va, other.size, "allocation")?;
            if ranges_overlap(other.va, other.size, base, bytes) {
                bail!(
                    "the routed scratch arena {base:#x}..{end:#x} on device {name:?} \
                     overlaps allocation {} at {:#x}..{stop:#x}; the tail is not spare",
                    other.name,
                    other.va
                );
            }
        }
        if let Some(scheduler) = &dir.scheduler {
            for buffer in &scheduler.buffers {
                let Backing::Device {
                    device: backer,
                    offset,
                } = &buffer.backing
                else {
                    // A `kv-*` selector is sized at boot, not at a fixed VA;
                    // `Other` carries no address at all.
                    continue;
                };
                let Some(backing) = dir.device(backer) else {
                    bail!(
                        "scheduler buffer {:?} is backed by undeclared device {backer:?}; \
                         cannot prove the routed arena does not overlap it",
                        buffer.name
                    );
                };
                let start = checked_end(backing.va, *offset, "scheduler buffer")?;
                let stop = checked_end(start, buffer.capacity, "scheduler buffer")?;
                if ranges_overlap(start, buffer.capacity, base, bytes) {
                    bail!(
                        "the routed scratch arena {base:#x}..{end:#x} on device {name:?} \
                         overlaps scheduler buffer {:?} at {start:#x}..{stop:#x}; \
                         the tail is not spare",
                        buffer.name
                    );
                }
            }
        }

        self.scratch = Some(crate::kindle_seq::ScratchArena {
            device: name.to_string(),
            base,
            bytes,
        });
        Ok(())
    }
}

/// Whether two half-open ranges share a byte. A zero-length range is empty.
fn ranges_overlap(a: u64, a_len: u64, b: u64, b_len: u64) -> bool {
    a < b.saturating_add(b_len) && b < a.saturating_add(a_len)
}

fn checked_end(base: u64, len: u64, what: &str) -> Result<u64> {
    base.checked_add(len)
        .with_context(|| format!("{what} at {base:#x} (+{len} B) ends past the address space"))
}

/// One node's replacement plan, before it is written into a cloned graph.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Stats {
    pub graphs: usize,
    pub fused_pairs: usize,
    pub removed_nodes: usize,
    pub batched_nodes: usize,
    pub sequence_nodes: usize,
    /// `gateup -> act -> phase2` chains replaced by the routed rule.
    pub routed_nodes: usize,
    /// Package nodes replaced one-for-one by the `symbol_replace` rule.
    pub replaced_nodes: usize,
}

#[derive(Clone, Debug)]
pub(crate) struct GraphPlan {
    pub graph: Graph,
    pub stats: Stats,
}

/// Apply every matching rule to one graph, all-or-nothing.
///
/// `Ok(None)` means no rule matched, or no rule changed a node. `Err` means a
/// matching rule refused a node: the candidate graph is dropped, the caller's
/// graph is untouched, and `--kindle require` can surface the refusal. The
/// caller must keep the package graph on both `None` and `Err`.
pub(crate) fn plan_graph(
    loaded: &Loaded,
    name: &str,
    graph: &Graph,
    catalog: &[CatalogRow],
) -> Result<Option<GraphPlan>> {
    // Fast path: avoid cloning multi-megabyte graphs that no installed rule targets.
    let any_rule = loaded.overlay.rules.iter().any(|rule| {
        rule.graphs()
            .iter()
            .any(|pattern| matches_graph(name, pattern))
            && loaded.targets.contains_key(rule.target())
    });
    if !any_rule {
        return Ok(None);
    }
    // Every rule stages its patch on this private clone. The clone is returned
    // only after every matching rule has succeeded, which is the all-or-nothing
    // commit: on error `out` is dropped, so an earlier rule's patch never leaks
    // into the caller's graph.
    let mut out = graph.clone();
    let mut stats = Stats::default();
    for rule in &loaded.overlay.rules {
        if !rule
            .graphs()
            .iter()
            .any(|pattern| matches_graph(name, pattern))
        {
            continue;
        }
        let target = match loaded.targets.get(rule.target()) {
            Some(index) => *index,
            None => continue, // the catalog was not installed; caller's bug
        };
        match rule {
            Rule::Fused(rule) => {
                let count = plan_fused(
                    &mut out,
                    catalog,
                    target,
                    &rule.gather,
                    &rule.gemv,
                    &rule.match_mode,
                )
                .with_context(|| format!("kindle rule {:?} in graph {name}", rule.id))?;
                if count > 0 {
                    stats.fused_pairs += count;
                    stats.removed_nodes += count;
                }
            }
            Rule::Batched(rule) => {
                let count = plan_batched(&mut out, catalog, target, &rule.source, &rule.match_mode)
                    .with_context(|| format!("kindle rule {:?} in graph {name}", rule.id))?;
                if count > 0 {
                    stats.batched_nodes += count;
                }
            }
            Rule::Sequence(rule) => {
                let mut indices = Vec::with_capacity(rule.targets.len());
                for symbol in &rule.targets {
                    let index = loaded.targets.get(symbol).copied().ok_or_else(|| {
                        anyhow::anyhow!("sequence target {symbol:?} has no catalog row")
                    })?;
                    indices.push(index);
                }
                let count = crate::kindle_seq::plan_sequence(
                    &mut out,
                    catalog,
                    &indices,
                    rule,
                    crate::kindle_seq::SOURCE_WIDTHS,
                )
                .with_context(|| format!("kindle rule {:?} in graph {name}", rule.id))?;
                if count > 0 {
                    stats.sequence_nodes += count;
                    stats.removed_nodes += count;
                }
            }
            Rule::Routed(rule) => {
                let mut indices = Vec::with_capacity(rule.targets.len());
                for symbol in &rule.targets {
                    let index = loaded.targets.get(symbol).copied().ok_or_else(|| {
                        anyhow::anyhow!("routed target {symbol:?} has no catalog row")
                    })?;
                    indices.push(index);
                }
                let count = crate::kindle_seq::plan_routed_sequence(
                    &mut out,
                    catalog,
                    &indices,
                    rule,
                    loaded.scratch.clone(),
                )
                .with_context(|| format!("kindle rule {:?} in graph {name}", rule.id))?;
                if count > 0 {
                    stats.routed_nodes += count;
                    // Three source nodes per chain become the target chain.
                    stats.removed_nodes += 3 * count;
                }
            }
            Rule::Replace(rule) => {
                let count = crate::kindle_seq::plan_symbol_replace(&mut out, catalog, target, rule)
                    .with_context(|| format!("kindle rule {:?} in graph {name}", rule.id))?;
                if count > 0 {
                    stats.replaced_nodes += count;
                }
            }
        }
    }
    if stats.fused_pairs + stats.batched_nodes + stats.removed_nodes + stats.replaced_nodes == 0 {
        return Ok(None);
    }
    stats.graphs = 1;
    Ok(Some(GraphPlan { graph: out, stats }))
}

pub(crate) fn matches_graph(name: &str, pattern: &str) -> bool {
    match pattern.strip_suffix('*') {
        Some(prefix) => name.starts_with(prefix),
        None => name == pattern,
    }
}

fn function<'a>(catalog: &'a [CatalogRow], node: &Node) -> Option<&'a str> {
    catalog
        .get(usize::try_from(node.catalog).ok()?)
        .map(|row| row.function.as_str())
}

fn row<'a>(catalog: &'a [CatalogRow], node: &Node) -> Option<&'a CatalogRow> {
    catalog.get(usize::try_from(node.catalog).ok()?)
}

fn scalar(args: &[Vec<u8>], index: usize) -> Option<u32> {
    args.get(index)?
        .as_slice()
        .try_into()
        .ok()
        .map(u32::from_le_bytes)
}

/// Rows one block computes for the phase-3 kernel. The tile changes only the
/// launch shape, never the per-row summation order: more rows reuse a
/// converted weight column, fewer rows give a small K more blocks.
pub(crate) fn rows_per_block(rows: u32, k: u32) -> u32 {
    let cap = rows.clamp(1, 8);
    if k <= 1280 {
        cap.min(4)
    } else {
        cap
    }
}

fn patched_batched(node: &Node, catalog: &[CatalogRow]) -> Option<(Vec<Vec<u8>>, [u64; 3])> {
    let row = row(catalog, node)?;
    if row.kinds != GEMV_WIDTHS {
        return None;
    }
    if node.args.len() != GEMV_ARGS {
        return None;
    }
    let rows = scalar(&node.args, 5)?;
    let n = scalar(&node.args, 6)?;
    let k = scalar(&node.args, 7)?;
    if rows == 0 || n == 0 || k == 0 || k % 32 != 0 {
        return None;
    }
    // The batch-1 kernel launches one row per grid.y; a different launch
    // geometry is not this ABI even when the argument widths match.
    if node.grid[1] != u64::from(rows) {
        return None;
    }
    let rpb = rows_per_block(rows, k);
    let mut args = node.args.clone();
    args.push(rpb.to_le_bytes().to_vec());
    debug_assert_eq!(args.len(), BATCHED_ARGS);
    Some((
        args,
        [u64::from(n.div_ceil(4)), u64::from(rows.div_ceil(rpb)), 1],
    ))
}

fn plan_batched(
    graph: &mut Graph,
    catalog: &[CatalogRow],
    target: usize,
    source: &str,
    match_mode: &str,
) -> Result<usize> {
    let named = graph.records.iter().any(|record| match record {
        Record::Node(node) => function(catalog, node) == Some(source),
        _ => false,
    });
    let by_abi = match_mode == "abi" || (match_mode == "auto" && !named);
    let mut patches = Vec::new();
    for (index, record) in graph.records.iter().enumerate() {
        let Record::Node(node) = record else {
            continue;
        };
        let Some(row) = row(catalog, node) else {
            continue;
        };
        let matches = ((match_mode == "function" || (match_mode == "auto" && named))
            && row.function == source)
            || (by_abi && row.kinds == GEMV_WIDTHS);
        if !matches {
            continue;
        }
        let Some((args, grid)) = patched_batched(node, catalog) else {
            bail!("graph node {index} does not carry the frozen {GEMV} ABI");
        };
        patches.push((index, args, grid));
    }
    let count = patches.len();
    for (index, args, grid) in patches {
        let Record::Node(node) = &mut graph.records[index] else {
            unreachable!("node indices came from a node scan");
        };
        node.catalog = u64::try_from(target).unwrap_or(u64::MAX);
        node.args = args;
        node.grid = grid;
        node.block = [128, 1, 1];
        node.shared = 0;
    }
    Ok(count)
}

/// Count distinct sorted node indices in `a ∪ b` excluding `skip`.
fn distinct_readers_excluding(a: &[usize], b: &[usize], skip: usize) -> usize {
    let (mut i, mut j, mut count) = (0usize, 0usize, 0usize);
    while i < a.len() && j < b.len() {
        let va = a[i];
        let vb = b[j];
        let v = if va < vb {
            i += 1;
            va
        } else if vb < va {
            j += 1;
            vb
        } else {
            i += 1;
            j += 1;
            va
        };
        if v != skip {
            count += 1;
        }
    }
    for &v in &a[i..] {
        if v != skip {
            count += 1;
        }
    }
    for &v in &b[j..] {
        if v != skip {
            count += 1;
        }
    }
    count
}

fn plan_fused(
    graph: &mut Graph,
    catalog: &[CatalogRow],
    target: usize,
    gather_symbol: &str,
    gemv_symbol: &str,
    match_mode: &str,
) -> Result<usize> {
    let mut named_gather = false;
    let mut named_gemv = false;
    for record in &graph.records {
        let Record::Node(node) = record else {
            continue;
        };
        let Some(name) = function(catalog, node) else {
            continue;
        };
        if name == gather_symbol {
            named_gather = true;
        }
        if name == gemv_symbol {
            named_gemv = true;
        }
        if named_gather && named_gemv {
            break;
        }
    }
    let gather_by_abi = match_mode == "abi" || (match_mode == "auto" && !named_gather);
    let gemv_by_abi = match_mode == "abi" || (match_mode == "auto" && !named_gemv);
    let gather_by_name = match_mode == "function" || (match_mode == "auto" && named_gather);
    let gemv_by_name = match_mode == "function" || (match_mode == "auto" && named_gemv);
    let mut gathers = Vec::new();
    let mut gemvs = Vec::new();
    for (index, record) in graph.records.iter().enumerate() {
        let Record::Node(node) = record else {
            continue;
        };
        let Some(row) = row(catalog, node) else {
            continue;
        };
        if (gather_by_name && row.function == gather_symbol)
            || (gather_by_abi && row.kinds == GATHER_WIDTHS)
        {
            gathers.push(index);
        }
        if (gemv_by_name && row.function == gemv_symbol)
            || (gemv_by_abi && row.kinds == GEMV_WIDTHS)
        {
            gemvs.push(index);
        }
    }
    if gathers.is_empty() || gemvs.is_empty() {
        return Ok(0);
    }

    // Index outgoing edges from candidate gathers in one O(E) pass.
    let mut is_gather = vec![false; graph.records.len()];
    for &gi in &gathers {
        is_gather[gi] = true;
    }
    let mut outgoing: HashMap<usize, Vec<u64>> = HashMap::with_capacity(gathers.len());
    for edge in graph.edges() {
        if let Ok(from) = usize::try_from(edge.from) {
            if from < is_gather.len() && is_gather[from] {
                outgoing.entry(from).or_default().push(edge.to);
            }
        }
    }

    // Lazily validated once the first gather passes its own ABI/geometry checks,
    // preserving exact error precedence while turning O(G * M * E + G * N * A)
    // into O(N * A + E).
    let mut gemvs_by_pair: Option<HashMap<(&[u8], &[u8]), Vec<usize>>> = None;
    let mut arg_readers: Option<HashMap<&[u8], Vec<usize>>> = None;

    let mut pairs: BTreeMap<usize, usize> = BTreeMap::new(); // gather -> gemv
    let mut matched_gemvs: HashSet<usize> = HashSet::with_capacity(gathers.len());
    for &gi in &gathers {
        let Record::Node(gather) = &graph.records[gi] else {
            unreachable!();
        };
        if gather.args.len() != GATHER_WIDTHS.len()
            || row(catalog, gather).map(|row| row.kinds.as_slice()) != Some(GATHER_WIDTHS)
        {
            bail!("gather node {gi} does not carry the frozen ABI");
        }
        let g_rows = scalar(&gather.args, 5).unwrap_or(0);
        let g_k = scalar(&gather.args, 6).unwrap_or(0);
        let ids_per_row = scalar(&gather.args, 7).unwrap_or(0);
        let blocks_per_id = scalar(&gather.args, 8).unwrap_or(0);
        if g_rows == 0
            || g_k == 0
            || !g_k.is_multiple_of(32)
            || ids_per_row == 0
            || blocks_per_id == 0
            || blocks_per_id & (blocks_per_id - 1) != 0
            || g_k != ids_per_row * blocks_per_id * 32
        {
            bail!("gather node {gi} has an unsupported geometry");
        }
        let gemv_index = match gemvs_by_pair.as_ref() {
            Some(index) => index,
            None => {
                let mut index: HashMap<(&[u8], &[u8]), Vec<usize>> =
                    HashMap::with_capacity(gemvs.len());
                for &mi in &gemvs {
                    let Record::Node(gemv) = &graph.records[mi] else {
                        unreachable!();
                    };
                    if gemv.args.len() != GEMV_ARGS
                        || row(catalog, gemv).map(|row| row.kinds.as_slice()) != Some(GEMV_WIDTHS)
                    {
                        bail!("gemv node {mi} does not carry the frozen ABI");
                    }
                    index
                        .entry((gemv.args[0].as_slice(), gemv.args[1].as_slice()))
                        .or_default()
                        .push(mi);
                }
                gemvs_by_pair.insert(index)
            }
        };
        let a = gather.args[3].as_slice();
        let a_s = gather.args[4].as_slice();
        let outs = outgoing.get(&gi).map(Vec::as_slice).unwrap_or(&[]);
        let mut found = None;
        if let Some(candidates) = gemv_index.get(&(a, a_s)) {
            for &mi in candidates {
                let Record::Node(gemv) = &graph.records[mi] else {
                    unreachable!();
                };
                if scalar(&gemv.args, 5) != Some(g_rows)
                    || scalar(&gemv.args, 7) != Some(g_k)
                    || gemv.grid[1] != u64::from(g_rows)
                {
                    continue;
                }
                if !outs.contains(&(mi as u64)) {
                    continue;
                }
                if found.is_some() {
                    bail!("gather node {gi} has more than one matching gemv");
                }
                found = Some(mi);
            }
        }
        let Some(mi) = found else {
            continue;
        };
        // The pair must be the only consumer of the gather's materialized
        // activation. Index all watched gather activation pointers in one
        // graph pass so each gather checks its reader count in O(1).
        let readers_map = arg_readers.get_or_insert_with(|| {
            let mut map: HashMap<&[u8], Vec<usize>> = HashMap::with_capacity(gathers.len() * 2);
            for &cand_gi in &gathers {
                if let Record::Node(cand) = &graph.records[cand_gi] {
                    if cand.args.len() == GATHER_WIDTHS.len() {
                        map.entry(cand.args[3].as_slice()).or_default();
                        map.entry(cand.args[4].as_slice()).or_default();
                    }
                }
            }
            for (index, record) in graph.records.iter().enumerate() {
                let Record::Node(node) = record else {
                    continue;
                };
                for arg in &node.args {
                    if let Some(list) = map.get_mut(arg.as_slice()) {
                        if list.last() != Some(&index) {
                            list.push(index);
                        }
                    }
                }
            }
            map
        });
        let list_a = readers_map.get(a).map(Vec::as_slice).unwrap_or(&[]);
        let list_as = readers_map.get(a_s).map(Vec::as_slice).unwrap_or(&[]);
        let readers = distinct_readers_excluding(list_a, list_as, gi);
        if readers != 1 {
            bail!("gather node {gi} has {readers} activation reader(s), need exactly 1");
        }
        if !outs.iter().all(|&to| to == mi as u64) {
            bail!("gather node {gi} has an outgoing edge outside the pair");
        }
        if !matched_gemvs.insert(mi) {
            bail!("gemv node {mi} matches more than one gather");
        }
        pairs.insert(gi, mi);
    }
    if pairs.is_empty() {
        return Ok(0);
    }

    // Build replacement args/grid for each fused pair before moving `graph.records`.
    let mut fused_updates: HashMap<usize, (Vec<Vec<u8>>, [u64; 3])> =
        HashMap::with_capacity(pairs.len());
    let mut removed = vec![false; graph.records.len()];
    for (&gi, &mi) in &pairs {
        removed[gi] = true;
        let Record::Node(gather) = &graph.records[gi] else {
            unreachable!();
        };
        let Record::Node(gemv) = &graph.records[mi] else {
            unreachable!();
        };
        let rows = scalar(&gemv.args, 5).unwrap_or(0);
        let n = scalar(&gemv.args, 6).unwrap_or(0);
        let k = scalar(&gemv.args, 7).unwrap_or(0);
        let ids_per_row = scalar(&gather.args, 7).unwrap_or(0);
        let blocks_per_id = scalar(&gather.args, 8).unwrap_or(0);
        let shift = blocks_per_id.trailing_zeros();
        let mask = blocks_per_id.wrapping_sub(1);
        let rpb = rows_per_block(rows, k);
        let args = vec![
            gather.args[0].clone(), // table_w
            gather.args[1].clone(), // table_s
            gather.args[2].clone(), // row_ids
            gemv.args[2].clone(),   // b
            gemv.args[3].clone(),   // b_s
            gemv.args[4].clone(),   // out
            rows.to_le_bytes().to_vec(),
            n.to_le_bytes().to_vec(),
            k.to_le_bytes().to_vec(),
            rpb.to_le_bytes().to_vec(),
            ids_per_row.to_le_bytes().to_vec(),
            shift.to_le_bytes().to_vec(),
            mask.to_le_bytes().to_vec(),
        ];
        debug_assert_eq!(args.len(), FUSED_ARGS);
        let grid = [u64::from(n.div_ceil(4)), u64::from(rows.div_ceil(rpb)), 1];
        fused_updates.insert(mi, (args, grid));
    }

    // Move non-edge records into `new_records` in one pass (zero full-graph clone)
    // and collect original edges simultaneously.
    let old_records = std::mem::take(&mut graph.records);
    let mut new_records = Vec::with_capacity(old_records.len().saturating_sub(pairs.len()));
    let mut old_edges = Vec::new();
    let mut old_to_new: Vec<Option<usize>> = Vec::with_capacity(old_records.len());
    let mut raw_kept = 0usize;
    let target_cat = u64::try_from(target).unwrap_or(u64::MAX);
    for (old, record) in old_records.into_iter().enumerate() {
        if removed[old] {
            old_to_new.push(None);
            continue;
        }
        match record {
            Record::Edge(edge) => {
                old_to_new.push(Some(raw_kept));
                raw_kept += 1;
                old_edges.push(edge);
            }
            Record::Node(mut node) => {
                old_to_new.push(Some(raw_kept));
                raw_kept += 1;
                if let Some((args, grid)) = fused_updates.remove(&old) {
                    node.catalog = target_cat;
                    node.args = args;
                    node.grid = grid;
                    node.block = [128, 1, 1];
                    node.shared = 0;
                }
                new_records.push(Record::Node(node));
            }
            other => {
                old_to_new.push(Some(raw_kept));
                raw_kept += 1;
                new_records.push(other);
            }
        }
    }

    // Rewire edges through the removed gathers and the one-past-each-gather
    // index shift. A fused node takes both the gather's inbound control edges
    // and its outbound pair edge is dropped (the fused node computes both).
    let mut seen: HashSet<(u64, u64)> = HashSet::with_capacity(old_edges.len());
    let map = |old: u64| -> Option<u64> {
        old_to_new
            .get(usize::try_from(old).ok()?)
            .and_then(|mapped| *mapped)
            .map(|index| index as u64)
    };
    for edge in old_edges {
        let from_removed = usize::try_from(edge.from)
            .ok()
            .is_some_and(|i| i < removed.len() && removed[i]);
        let to_removed = usize::try_from(edge.to)
            .ok()
            .is_some_and(|i| i < removed.len() && removed[i]);
        if from_removed && to_removed {
            // The pair edge (or an edge between two gathers, which the
            // outgoing-edge check above already refuses). A fused node
            // computes both halves, so this edge is not kept.
            continue;
        }
        let endpoint = |removed_end: bool, old: u64| -> Option<u64> {
            if removed_end {
                let gather = usize::try_from(old).ok()?;
                let mi = *pairs.get(&gather)?;
                old_to_new[mi].map(|index| index as u64)
            } else {
                map(old)
            }
        };
        let (Some(from), Some(to)) = (
            endpoint(from_removed, edge.from),
            endpoint(to_removed, edge.to),
        ) else {
            // A dangling edge in the captured graph was already skipped by
            // the builder; it must stay skipped here, not be remapped to 0.
            continue;
        };
        if from == to {
            continue;
        }
        if seen.insert((from, to)) {
            new_records.push(Record::Edge(Edge {
                from,
                to,
                tag: edge.tag,
            }));
        }
    }
    graph.records = new_records;
    Ok(pairs.len())
}

#[cfg(test)]
#[rustfmt::skip]
mod tests;
