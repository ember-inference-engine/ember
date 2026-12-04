//! Package eligibility, the graph catalogue and ABI validation.
use super::*;

pub(crate) const SPECULATIVE_KIND: u64 = 8;

/// A typed refusal from the speculative package surface.
///
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SpecRefusal {
    /// The complete operation does not bind a draft page view, or the package
    /// declares one that no graph uses.
    MissingDraft { graph: String, detail: String },
    /// The graph width is outside ABI-4's 1..=8, or disagrees with the signed
    /// `ServingContract.speculative_widths`.
    WrongWidth {
        graph: String,
        width: usize,
        declared: Vec<u64>,
        detail: String,
    },
    /// `completion_speculative_survival` is present with the wrong shape or
    /// element type. It is optional, but a malformed one is not ignorable.
    MalformedConfidenceFrame {
        buffer: String,
        shape: Vec<u64>,
        detail: String,
    },
    /// The tokenizer's id space, the signed base vocabulary and the model
    /// vocabulary do not describe one id space.
    MismatchedVocab { detail: String },
    /// The graph is not the measured 15-input complete speculative operation.
    CorruptGraph { graph: String, detail: String },
    /// The package asks for an ABI/runtime surface this build cannot execute.
    UnsupportedAbi { detail: String },
    /// The signed base identity is missing or is not an MTP base.
    StaleBase { detail: String },
    /// Two graphs claim the same name; graph lookup would be ambiguous.
    DuplicateGraph { graph: String },
}

impl std::fmt::Display for SpecRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SpecRefusal::MissingDraft { graph, detail } => {
                write!(f, "{graph}: missing draft page view ({detail})")
            }
            SpecRefusal::WrongWidth {
                graph,
                width,
                declared,
                detail,
            } => write!(
                f,
                "{graph}: verification width {width} is not usable (declared {declared:?}): {detail}"
            ),
            SpecRefusal::MalformedConfidenceFrame {
                buffer,
                shape,
                detail,
            } => write!(
                f,
                "{buffer}: malformed confidence frame {shape:?}: {detail}"
            ),
            SpecRefusal::MismatchedVocab { detail } => {
                write!(f, "mismatched vocabulary: {detail}")
            }
            SpecRefusal::CorruptGraph { graph, detail } => {
                write!(f, "{graph}: corrupt speculative graph: {detail}")
            }
            SpecRefusal::UnsupportedAbi { detail } => {
                write!(f, "unsupported speculative ABI: {detail}")
            }
            SpecRefusal::StaleBase { detail } => {
                write!(f, "stale or unverifiable base model: {detail}")
            }
            SpecRefusal::DuplicateGraph { graph } => {
                write!(f, "the package declares {graph} more than once")
            }
        }
    }
}

impl std::error::Error for SpecRefusal {}

/// The package-level declarations the model contract does not carry.
///
/// Built without a device from `Metadata`; [`validate_package`] consumes it.
/// The fields are signed facts, not inferences from graph names: the base
/// identity and vocabulary come from `BaseModel`, the widths from
/// `ServingContract.speculative_widths`, and the id space from the tokenizer
/// blob the package ships.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SpecPackageFacts {
    pub manifest_version: u64,
    /// Payload-format-2 execution ABI, when the carrier declares one.
    pub execution_abi: Option<u32>,
    /// Payload-format-2 prepared-contract version, when the carrier declares
    /// one. ABI 5 pairs with contract 3; ABI 4 with contract 2.
    pub contract_version: Option<u32>,
    pub base_model: String,
    pub base_commit: String,
    pub base_spec: String,
    pub base_vocabulary: u64,
    /// `PackageBody.model_identity`, the signed package-level identity.
    pub package_identity: String,
    /// `ServingContract.identity`, the 64-hex checkpoint/preparation identity.
    pub serving_identity: String,
    /// `ServingContract.model_id`.
    pub serving_model_id: String,
    pub tokenizer_id_space: u32,
    pub eos_ids: Vec<u64>,
    pub declared_widths: Vec<u64>,
    pub fixed_width: Option<u64>,
    pub token_capacity: u64,
    /// `Execution.completion_token_capacity` (ABI 6 field 7): the token slots
    /// one completion row carries (`16 + T` words). `0` keeps the ABI-5
    /// implicit `T = 8`; a legacy format-4 package leaves it zero.
    pub completion_capacity: u64,
    pub proposal_source: String,
    pub history_drafts: bool,
    pub state_rows: u64,
    pub pages: u64,
    pub page_tokens: u64,
}

impl SpecPackageFacts {
    /// Read the signed facts a speculative boot must validate. A missing block
    /// leaves an empty field so [`validate_package`] can return its typed
    /// refusal rather than an opaque parser error.
    #[must_use]
    pub fn from_metadata(meta: &Metadata<'_>, tokenizer_id_space: u32) -> Self {
        let facts = meta.facts().ok();
        let base = facts.as_ref().and_then(|facts| facts.info.base.as_ref());
        let eos_ids = facts
            .as_ref()
            .and_then(|facts| facts.info.tokens.as_ref())
            .map(|tokens| tokens.eos_ids.clone())
            .unwrap_or_default();
        let serving = meta.serving_contract().ok();
        let payload2 = meta.as_payload2();
        let mut out = Self {
            manifest_version: meta.version(),
            execution_abi: payload2.map(|package| package.execution_abi),
            contract_version: payload2.map(|package| package.contract_version),
            base_model: base.map(|base| base.id.clone()).unwrap_or_default(),
            base_commit: base.map(|base| base.commit.clone()).unwrap_or_default(),
            base_spec: base.map(|base| base.spec.clone()).unwrap_or_default(),
            base_vocabulary: base.map(|base| base.plan.vocab).unwrap_or(0),
            package_identity: payload2
                .map(|package| package.model_identity.clone())
                .unwrap_or_default(),
            serving_identity: serving
                .as_ref()
                .map(|serving| serving.identity.clone())
                .unwrap_or_default(),
            serving_model_id: serving
                .as_ref()
                .map(|serving| serving.model_id.clone())
                .unwrap_or_default(),
            tokenizer_id_space,
            eos_ids,
            declared_widths: serving
                .as_ref()
                .map(|serving| serving.speculative_widths.clone())
                .unwrap_or_default(),
            fixed_width: serving
                .as_ref()
                .and_then(|serving| serving.speculative_fixed_width),
            token_capacity: serving
                .as_ref()
                .map_or(0, |serving| serving.speculative_token_capacity),
            completion_capacity: payload2.map_or(0, |package| package.completion_token_capacity),
            proposal_source: serving
                .as_ref()
                .map(|serving| serving.speculative_proposal_source.clone())
                .unwrap_or_default(),
            history_drafts: serving
                .as_ref()
                .is_some_and(|serving| serving.history_drafts),
            state_rows: serving.as_ref().map_or(0, |serving| serving.state_rows),
            pages: serving.as_ref().map_or(0, |serving| serving.pages),
            page_tokens: serving.as_ref().map_or(0, |serving| serving.page_tokens),
        };
        // A payload-2 package has no format-4 `BaseModel` block; its signed
        // `ServingContract` is the parent/base identity. `model_identity`
        // names the package's model, `identity` names the prepared checkpoint.
        if payload2.is_some() && out.base_model.trim().is_empty() {
            out.base_model = out.serving_model_id.clone();
        }
        out
    }

    /// The signed declaration that makes a missing/speculative graph a
    /// refusal rather than an ordinary dense boot. `--mtp` must never turn a
    /// declared capability into an unannounced dense fallback.
    #[must_use]
    pub fn declared_speculation(&self, model: &ModelContract) -> Option<String> {
        if !self.declared_widths.is_empty() {
            return Some(format!(
                "ServingContract.speculative_widths {:?}",
                self.declared_widths
            ));
        }
        if self.fixed_width.is_some() {
            return Some("ServingContract.speculative_fixed_width".to_string());
        }
        if self.token_capacity != 0 {
            return Some("ServingContract.speculative_token_capacity".to_string());
        }
        if !self.proposal_source.trim().is_empty() {
            return Some("ServingContract.speculative_proposal_source".to_string());
        }
        model
            .graphs
            .iter()
            .find(|graph| is_speculative_name(&graph.name))
            .map(|graph| format!("graph {}", graph.name))
    }
}

/// A graph name, its captured extents, and who allocates the verification
/// prefixes. `device_prefix` is true for upstream ABI 6 packed graphs that bind
/// `speculative_prefix_limits` (source 40) and leave the actual prefix choice
/// to the captured program; the host then stages ceilings, not exact lengths.
/// `draft_bindings` is false for upstream ABI 6's continuation and packed
/// rounds, which bind no draft page view: DSpark proposals are generated
/// inside the captured program. A packed round on a recipe that wires the
/// Helios copy-proposal buffers also binds the four copy rows (`-1` ids and
/// consumed, zero count and generation), but the host stages no proposals and
/// the graphs still answer `false`.
/// `state_rows_per_request` is the graph's declared execution block: upstream
/// ABI 6's packed rounds declare eight, its width-one continuations declare
/// one, and ABI 4's fifteen-input operation declares one.
/// `draft_cursor_lag` is the graph contract's own cursor lag; upstream ABI 6
/// declares zero, while a graph without a cursor field leaves the admission
/// record's lag in place.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NamedSpecGraph {
    pub name: String,
    pub graph: SpecGraph,
    pub device_prefix: bool,
    pub draft_bindings: bool,
    pub state_rows_per_request: u64,
    pub draft_cursor_lag: Option<u64>,
}

/// Sampling capability shared by the speculative graphs a request can reach.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum SpecSampler {
    /// The captured target rows are gathered before the sampler
    /// (`_scores`/`_finish`); every request filter is supported.
    #[default]
    GatheredLogits,
    /// A sharded target without a verified filter on every rung.
    VocabularyUnfiltered,
    /// Every rung launches the sharded target verifier and its filter cutoff.
    VocabularyFiltered,
}

/// Exact compiled-function names of the vocabulary-parallel verifier.
///
/// The target-specific pair is `_score_tiles` (the sharded vocabulary tile
/// scorer) and `_complete_block` (the step that completes the target block
/// after those tiles). The generic `_finish_distribution` node also appears in
/// the draft and dense samplers, so it is not a marker by itself. The names
/// must be exact: the draft proposal uses `_score_tiles_markov_batched`, a
/// different function.
const VOCABULARY_PARALLEL_TILES: &str = "_score_tiles";
pub(crate) const VOCABULARY_PARALLEL_COMPLETE: &str = "_complete_block";
pub(crate) const VOCABULARY_FILTER_CUTOFF: &str = "_vocabulary_filter_cutoff";

/// Classify one speculative frame by its launches in the verified rank-0
/// executable catalogue.
///
/// This is graph membership, not catalogue-name presence: the Wave-6
/// catalogue itself carries `_scores` rows for its dense graphs and
/// `_score_tiles_markov_batched` rows for the draft, so a name search selects
/// neither family. A frame that launches the target-specific
/// `_score_tiles`/`_complete_block` pair is vocabulary-parallel. A generic
/// gathered `_scores` launch elsewhere in the same frame does not override
/// that positive pair. The exact target cutoff must run in the same frame to
/// qualify it for filtered sampling. A catalogue entry alone proves nothing.
///
/// Every kernel node's catalogue index is resolved against the same verified
/// rank catalogue the frame was read with. A graph body that names a row
/// outside that catalogue is an error, never a silent "gathered" answer.
#[must_use = "a verifier classification must be applied to the catalogue"]
pub(crate) fn spec_sampler_from_frame(
    graph: &ember_core::Graph,
    catalog: &[ember_core::CatalogRow],
) -> Result<SpecSampler> {
    let mut tiles = false;
    let mut complete = false;
    let mut cutoff = false;
    let mut kernels = 0usize;
    for node in graph.nodes() {
        let index = usize::try_from(node.catalog).map_err(|_| {
            anyhow::anyhow!(
                "kernel catalogue index {} does not fit the host address space",
                node.catalog
            )
        })?;
        let row = catalog
            .get(index)
            .filter(|row| !row.function.is_empty())
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "kernel catalogue index {index} is outside the verified rank catalogue \
                     ({} rows)",
                    catalog.len()
                )
            })?;
        kernels += 1;
        match row.function.as_str() {
            VOCABULARY_PARALLEL_TILES => tiles = true,
            VOCABULARY_PARALLEL_COMPLETE => complete = true,
            VOCABULARY_FILTER_CUTOFF => cutoff = true,
            _ => {}
        }
    }
    if kernels == 0 {
        bail!("the selected speculative graph has no kernel nodes");
    }
    match (tiles && complete, cutoff) {
        (true, true) => Ok(SpecSampler::VocabularyFiltered),
        (true, false) => Ok(SpecSampler::VocabularyUnfiltered),
        (false, false) => Ok(SpecSampler::GatheredLogits),
        (false, true) => bail!("vocabulary filter cutoff launched without its target verifier"),
    }
}

/// Two-phase split speculative graphs (`packed-proposal{B}x{W}-drafts{D}` +
/// `packed-verify{B}x{W}-drafts{D}-tokens{P}`) validated as paired families.
/// Empty on fused-only packages.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct SplitSpecFamily {
    pub(crate) proposals: std::sync::Arc<[NamedSpecGraph]>,
    pub(crate) verifiers: std::sync::Arc<[NamedSpecGraph]>,
    /// Planning view for split-only packages (width-one continuations from
    /// `graphs` plus one widest verify anchor per `(B, W, D)`), kept empty
    /// whenever the package already ships fused draft-bearing graphs.
    pub(crate) split_only_planning: std::sync::Arc<[NamedSpecGraph]>,
}

/// The usable speculative catalog declared by one package.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpeculativeCatalog {
    // Dispatch holds a catalogue across mutable serving calls. Share the
    // boot-classified rows rather than copying every graph name each round.
    pub(crate) graphs: std::sync::Arc<[NamedSpecGraph]>,
    /// Validated two-phase split proposal/verify graph pairs, if the package
    /// exports them (`--split-speculative`).
    split: SplitSpecFamily,
    host_staged_engram: bool,
    /// The compiled verifier the captured graphs launch. Detected once at boot
    /// from the verified rank-0 frame's launch records and the catalogue those
    /// records resolve against; every request reads this copy.
    sampler: SpecSampler,
}

/// Package eligibility is deliberately not inferred from a `spec: mtp`
/// declaration. Zero complete speculative graphs means an ordinary dense
/// fallback; a malformed or unsupported speculative declaration is a refusal.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PackageEligibility {
    Eligible(SpeculativeCatalog),
    NoSpeculativeGraphs,
    Unusable(SpecRefusal),
}

/// One measured binding of the complete ABI-4 speculative operation.
pub(crate) struct SpecInput {
    pub(crate) buffer: &'static str,
    pub(crate) source: u64,
    pub(crate) indexing: u64,
    pub(crate) padding: i64,
}

/// The fifteen inputs of the captured gb202 operation, in contract order.
/// `page_tables` and `draft_page_tables` are resolved against the package's
/// declared cache views by name, not assumed from this table.
pub(crate) const REQUIRED_INPUTS: [SpecInput; 15] = [
    SpecInput {
        buffer: "request_state_rows",
        source: 15,
        indexing: 3,
        padding: 0,
    },
    SpecInput {
        buffer: "row_slot_ids",
        source: 2,
        indexing: 2,
        padding: -1,
    },
    SpecInput {
        buffer: "row_generations",
        source: 3,
        indexing: 2,
        padding: 0,
    },
    SpecInput {
        buffer: "live_rows",
        source: 4,
        indexing: 1,
        padding: 0,
    },
    SpecInput {
        buffer: "query_lengths",
        source: 5,
        indexing: 2,
        padding: 0,
    },
    SpecInput {
        buffer: "page_tables",
        source: 14,
        indexing: 3,
        padding: 0,
    },
    SpecInput {
        buffer: "sample_enabled",
        source: 6,
        indexing: 2,
        padding: 0,
    },
    SpecInput {
        buffer: "sampling_grammar_mask",
        source: 29,
        indexing: 3,
        padding: 0,
    },
    SpecInput {
        buffer: "draft_page_tables",
        source: 14,
        indexing: 3,
        padding: 0,
    },
    SpecInput {
        buffer: "copy_token_ids",
        source: 31,
        indexing: 3,
        padding: 0,
    },
    SpecInput {
        buffer: "copy_token_count",
        source: 32,
        indexing: 3,
        padding: 0,
    },
    SpecInput {
        buffer: "copy_expected_consumed",
        source: 33,
        indexing: 3,
        padding: 0,
    },
    SpecInput {
        buffer: "copy_generation",
        source: 34,
        indexing: 3,
        padding: 0,
    },
    SpecInput {
        buffer: "copy_grammar_mask",
        source: 35,
        indexing: 3,
        padding: 0,
    },
    SpecInput {
        buffer: "copy_grammar_mask_count",
        source: 36,
        indexing: 3,
        padding: 0,
    },
];

/// The four copy-proposal sources upstream ABI 6's packed round appends to the
/// eight forward inputs. The Helios contract declares six copy bindings for a
/// `speculative` graph (`ignition/preparation/contract.py:46-48`); the DSV4.1
/// recipe wires only the four proposal rows into a packed graph, so a graph
/// that also declares the grammar-mask pair (35/36) is ABI-4's surface.
pub(crate) const ABI6_COPY_SOURCES: [u64; 4] = [31, 32, 33, 34];

impl SpeculativeCatalog {
    #[cfg(test)]
    pub(crate) fn for_tests(graphs: Vec<NamedSpecGraph>) -> Self {
        Self {
            graphs: graphs.into(),
            split: SplitSpecFamily::default(),
            host_staged_engram: false,
            sampler: SpecSampler::GatheredLogits,
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn classify(model: &ModelContract) -> PackageEligibility {
        match Self::classify_typed(model) {
            Ok(eligibility) => eligibility,
            Err(refusal) => PackageEligibility::Unusable(refusal),
        }
    }

    fn classify_typed(
        model: &ModelContract,
    ) -> std::result::Result<PackageEligibility, SpecRefusal> {
        let mut graphs = Vec::new();
        let mut split_proposals = Vec::new();
        let mut split_verifiers = Vec::new();
        let mut seen_names: std::collections::HashSet<&str> = std::collections::HashSet::new();
        for contract in &model.graphs {
            if !ember_core::is_served_graph_name(&contract.name) {
                continue;
            }
            if contract.kind == 10 || contract.kind == 11 {
                return Err(SpecRefusal::UnsupportedAbi {
                    detail: format!(
                        "{} declares operation {}; this build executes one complete \
                         SPECULATIVE (8) operation, not a separate proposal/verification graph",
                        contract.name, contract.kind
                    ),
                });
            }
            if contract.kind != SPECULATIVE_KIND {
                if ember_core::mtp::is_any_speculative_name(&contract.name) {
                    return Err(SpecRefusal::CorruptGraph {
                        graph: contract.name.clone(),
                        detail: format!(
                            "the name is speculative but the operation is {} ({}), not SPECULATIVE (8)",
                            contract.kind,
                            ember_core::contract::kind_name(contract.kind)
                        ),
                    });
                }
                continue;
            }
            if !seen_names.insert(contract.name.as_str()) {
                return Err(SpecRefusal::DuplicateGraph {
                    graph: contract.name.clone(),
                });
            }
            if ember_core::mtp::is_split_speculative_name(&contract.name) {
                let split = parse_split_graph_name(&contract.name)?;
                let (device_prefix, draft_bindings) = usable_contract(model, contract)?;
                if !device_prefix || draft_bindings {
                    return Err(SpecRefusal::CorruptGraph {
                        graph: contract.name.clone(),
                        detail: "a two-phase split speculative graph must use ABI-6 \
                                 speculative_prefix_limits without ABI-4 draft page bindings"
                            .to_string(),
                    });
                }
                let named = NamedSpecGraph {
                    name: contract.name.clone(),
                    graph: split.graph,
                    device_prefix,
                    draft_bindings,
                    state_rows_per_request: contract.state_rows_per_request,
                    draft_cursor_lag: contract.draft_cursor_lag,
                };
                match split.phase {
                    ember_core::mtp::SplitPhase::Proposal => split_proposals.push(named),
                    ember_core::mtp::SplitPhase::Verify => split_verifiers.push(named),
                }
                continue;
            }
            let graph = parse_graph_name(&contract.name)?;
            let (device_prefix, draft_bindings) = usable_contract(model, contract)?;
            graphs.push(NamedSpecGraph {
                name: contract.name.clone(),
                graph,
                device_prefix,
                draft_bindings,
                state_rows_per_request: contract.state_rows_per_request,
                draft_cursor_lag: contract.draft_cursor_lag,
            });
        }
        if graphs.is_empty() && split_proposals.is_empty() && split_verifiers.is_empty() {
            return Ok(PackageEligibility::NoSpeculativeGraphs);
        }
        // Validate strict pairing between split proposals and split verifiers:
        // every verifier must name an exported proposal of identical (B, W, D),
        // and every proposal must have at least one matching verifier.
        for verifier in &split_verifiers {
            let has_proposal = split_proposals.iter().any(|proposal| {
                proposal.graph.batch == verifier.graph.batch
                    && proposal.graph.width == verifier.graph.width
                    && proposal.graph.drafts == verifier.graph.drafts
            });
            if !has_proposal {
                return Err(SpecRefusal::CorruptGraph {
                    graph: verifier.name.clone(),
                    detail: format!(
                        "split verify graph has no matching packed-proposal{}x{}-drafts{} graph",
                        verifier.graph.batch, verifier.graph.width, verifier.graph.drafts
                    ),
                });
            }
        }
        for proposal in &split_proposals {
            let has_verifier = split_verifiers.iter().any(|verifier| {
                verifier.graph.batch == proposal.graph.batch
                    && verifier.graph.width == proposal.graph.width
                    && verifier.graph.drafts == proposal.graph.drafts
            });
            if !has_verifier {
                return Err(SpecRefusal::CorruptGraph {
                    graph: proposal.name.clone(),
                    detail: format!(
                        "split proposal graph has no matching packed-verify{}x{}-drafts{}-tokens* graph",
                        proposal.graph.batch, proposal.graph.width, proposal.graph.drafts
                    ),
                });
            }
        }
        graphs.sort_by_key(|g| (g.graph.batch, g.graph.width));
        split_proposals.sort_by_key(|g| (g.graph.batch, g.graph.width, g.graph.drafts));
        split_verifiers
            .sort_by_key(|g| (g.graph.batch, g.graph.packed, g.graph.width, g.graph.drafts));
        let has_fused_draft = graphs
            .iter()
            .any(|g| g.graph.width > 1 && g.graph.drafts > 0);
        let split_only_planning = if !split_proposals.is_empty() && !has_fused_draft {
            let mut planning = graphs.clone();
            for proposal in &split_proposals {
                if let Some(widest) = split_verifiers
                    .iter()
                    .filter(|v| {
                        v.graph.batch == proposal.graph.batch
                            && v.graph.width == proposal.graph.width
                            && v.graph.drafts == proposal.graph.drafts
                    })
                    .max_by_key(|v| v.graph.packed)
                {
                    planning.push(widest.clone());
                }
            }
            planning.sort_by_key(|g| (g.graph.batch, g.graph.width));
            planning.into()
        } else {
            std::sync::Arc::from([])
        };
        Ok(PackageEligibility::Eligible(Self {
            graphs: graphs.into(),
            split: SplitSpecFamily {
                proposals: split_proposals.into(),
                verifiers: split_verifiers.into(),
                split_only_planning,
            },
            host_staged_engram: false,
            sampler: SpecSampler::default(),
        }))
    }

    /// Validate the package-level surface that the model contract cannot
    /// answer: execution ABI, signed base identity and vocabulary, declared
    /// widths, the ABI-4 completion table and the optional confidence frame.
    ///
    /// This runs on the package's signed declarations before any CUDA context
    /// exists. `NoSpeculativeGraphs` is returned unchanged so a dense package
    /// keeps its ordinary ladder; every other failure is a refusal.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn validate_package(
        model: &ModelContract,
        plan: &LoadPlan,
        facts: &SpecPackageFacts,
    ) -> std::result::Result<PackageEligibility, SpecRefusal> {
        let eligibility = Self::classify_typed(model)?;
        let PackageEligibility::Eligible(catalog) = eligibility else {
            if let Some(declared) = facts.declared_speculation(model) {
                return Err(SpecRefusal::CorruptGraph {
                    graph: declared.clone(),
                    detail: format!(
                        "the package declares {declared} but captures no complete SPECULATIVE (8) \
                         operation; refusing the speculative boot instead of running dense"
                    ),
                });
            }
            return Ok(eligibility);
        };
        let legacy = facts.manifest_version == 4;
        let payload2_abi5_or_abi6 = facts.manifest_version == 2
            && matches!(facts.execution_abi, Some(5 | 6))
            && facts.contract_version == Some(3);
        if !legacy && !payload2_abi5_or_abi6 {
            return Err(SpecRefusal::UnsupportedAbi {
                detail: format!(
                    "speculative graphs require manifest 4 or payload format 2 with execution \
                     ABI 6 or 5 / prepared contract 3; ABI 5 and 6 share this contract 3 \
                     surface, and the package declares manifest {}, execution ABI {:?}, \
                     prepared contract {:?}",
                    facts.manifest_version, facts.execution_abi, facts.contract_version
                ),
            });
        }
        if legacy {
            if facts.base_model.trim().is_empty() || facts.base_commit.trim().is_empty() {
                return Err(SpecRefusal::StaleBase {
                    detail: "the signed BaseModel block has no id or commit".to_string(),
                });
            }
            if !facts.base_spec.eq_ignore_ascii_case("mtp") {
                return Err(SpecRefusal::StaleBase {
                    detail: format!(
                        "the signed base declares speculation {:?}, not MTP",
                        facts.base_spec
                    ),
                });
            }
            if facts.base_vocabulary != 0 && facts.base_vocabulary != model.vocabulary {
                return Err(SpecRefusal::MismatchedVocab {
                    detail: format!(
                        "the base plan declares vocabulary {} but the model contract declares {}",
                        facts.base_vocabulary, model.vocabulary
                    ),
                });
            }
            validate_widths(&catalog, &facts.declared_widths)?;
        } else {
            // Payload-2/ABI5 carries the base identity in `ServingContract`:
            // `identity` is the prepared-checkpoint digest and `model_id` the
            // served model. `PackageBody.model_identity` names the package.
            if facts.package_identity.trim().is_empty() || facts.serving_model_id.trim().is_empty()
            {
                return Err(SpecRefusal::StaleBase {
                    detail: "the signed package has no model identity or model id".to_string(),
                });
            }
            if facts.serving_identity.len() != 64
                || !facts
                    .serving_identity
                    .bytes()
                    .all(|byte| byte.is_ascii_hexdigit())
            {
                return Err(SpecRefusal::StaleBase {
                    detail: format!(
                        "ServingContract.identity is not the 64-hex prepared-checkpoint identity: {:?}",
                        facts.serving_identity
                    ),
                });
            }
            if facts.pages == 0 || facts.state_rows == 0 || facts.page_tokens == 0 {
                return Err(SpecRefusal::CorruptGraph {
                    graph: "speculative*".to_string(),
                    detail: format!(
                        "the serving contract declares no state/pool geometry: pages {}, \
                         state_rows {}, page_tokens {}",
                        facts.pages, facts.state_rows, facts.page_tokens
                    ),
                });
            }
            let source = facts.proposal_source.trim();
            if !source.is_empty() && !source.eq_ignore_ascii_case("mtp") {
                return Err(SpecRefusal::UnsupportedAbi {
                    detail: format!(
                        "ServingContract.speculative_proposal_source is {source:?}; this build \
                         executes the MTP proposal source only"
                    ),
                });
            }
            validate_widths_abi5(&catalog, &facts.declared_widths)?;
            if let Some(fixed) = facts.fixed_width {
                if !facts.declared_widths.contains(&fixed) {
                    return Err(SpecRefusal::WrongWidth {
                        graph: "speculative*".to_string(),
                        width: fixed as usize,
                        declared: facts.declared_widths.clone(),
                        detail: "the fixed width is not in the signed widths".to_string(),
                    });
                }
                if let Some(graph) = catalog
                    .all_graphs()
                    .find(|graph| graph.graph.width as u64 != fixed)
                {
                    return Err(SpecRefusal::WrongWidth {
                        graph: graph.name.clone(),
                        width: graph.graph.width,
                        declared: facts.declared_widths.clone(),
                        detail: format!(
                            "the package fixes verification width {fixed} but this graph declares {}",
                            graph.graph.width
                        ),
                    });
                }
            }
            if facts.token_capacity != 0 {
                for graph in catalog.all_graphs() {
                    if graph.graph.packed as u64 > facts.token_capacity {
                        return Err(SpecRefusal::WrongWidth {
                            graph: graph.name.clone(),
                            width: graph.graph.width,
                            declared: facts.declared_widths.clone(),
                            detail: format!(
                                "the graph reserves {} packed rows but \
                                 ServingContract.speculative_token_capacity is {}",
                                graph.graph.packed, facts.token_capacity
                            ),
                        });
                    }
                }
            }
        }
        if facts.tokenizer_id_space == 0 || u64::from(facts.tokenizer_id_space) > model.vocabulary {
            return Err(SpecRefusal::MismatchedVocab {
                detail: format!(
                    "the tokenizer id space is {} but the model contract declares {} ids",
                    facts.tokenizer_id_space, model.vocabulary
                ),
            });
        }
        if let Some(eos) = facts.eos_ids.iter().find(|eos| **eos >= model.vocabulary) {
            return Err(SpecRefusal::MismatchedVocab {
                detail: format!(
                    "terminal id {eos} is outside the model contract's {} ids",
                    model.vocabulary
                ),
            });
        }
        validate_load_plan(model, plan, &catalog)?;
        // `Execution.completion_token_capacity` is the package's T; 0 keeps
        // the ABI-5 implicit 8 for legacy and payload-2 ABI-5 carriers.
        let capacity = if facts.completion_capacity == 0 {
            8
        } else {
            facts.completion_capacity
        };
        // A captured graph can only verify a round its row can hold. This is
        // the speculative-path mirror of `payload2::validate_abi6_execution`.
        if let Some(graph) = catalog
            .all_graphs()
            .find(|graph| graph.graph.width as u64 > capacity)
        {
            return Err(SpecRefusal::WrongWidth {
                graph: graph.name.clone(),
                width: graph.graph.width,
                declared: facts.declared_widths.clone(),
                detail: format!(
                    "the graph verifies {} tokens but completion_token_capacity is {capacity}, \
                     so its completion row carries only {capacity} token slots",
                    graph.graph.width
                ),
            });
        }
        let layout = completion_layout(plan, capacity)?;
        validate_confidence(plan, layout, &catalog, capacity)?;
        Ok(PackageEligibility::Eligible(catalog))
    }

    pub fn graphs(&self) -> &[NamedSpecGraph] {
        &self.graphs
    }

    /// Whether this package declares validated two-phase split proposal and
    /// verification graphs (`packed-proposal*` + `packed-verify*`).
    #[must_use]
    pub fn has_split(&self) -> bool {
        !self.split.proposals.is_empty()
    }

    /// Whether this package declares any complete fused draft-bearing graph
    /// (`width > 1 && drafts > 0`).
    #[must_use]
    pub fn has_fused_draft(&self) -> bool {
        self.graphs
            .iter()
            .any(|g| g.graph.width > 1 && g.graph.drafts > 0)
    }

    /// Phase-1 split proposal graphs (`packed-proposal{B}x{W}-drafts{D}`).
    #[must_use]
    pub fn split_proposals(&self) -> &[NamedSpecGraph] {
        &self.split.proposals
    }

    /// Phase-2 split verify graphs (`packed-verify{B}x{W}-drafts{D}-tokens{P}`).
    #[must_use]
    pub fn split_verifiers(&self) -> &[NamedSpecGraph] {
        &self.split.verifiers
    }

    /// Every served speculative graph declared by this package (complete
    /// graphs plus split proposal and verify graphs).
    pub fn all_graphs(&self) -> impl Iterator<Item = &NamedSpecGraph> {
        self.graphs
            .iter()
            .chain(self.split.proposals.iter())
            .chain(self.split.verifiers.iter())
    }

    /// Graphs visible to the pre-round batch/width planners. On fused-only and
    /// A/B packages this is `self.graphs`; on split-only packages it adds one
    /// widest verify anchor per `(B, W, D)` so batch planning still selects
    /// draft-bearing waves.
    #[must_use]
    pub(crate) fn planning_graphs(&self) -> &[NamedSpecGraph] {
        if self.split.split_only_planning.is_empty() {
            &self.graphs
        } else {
            &self.split.split_only_planning
        }
    }

    /// Find the phase-1 split proposal matching a planned packed round's
    /// `(batch, width, drafts)`.
    #[must_use]
    pub fn split_proposal_for(
        &self,
        batch: usize,
        width: usize,
        drafts: usize,
    ) -> Option<&NamedSpecGraph> {
        self.split
            .proposals
            .iter()
            .find(|p| p.graph.batch == batch && p.graph.width == width && p.graph.drafts == drafts)
    }

    /// All phase-2 split verify graphs matching `proposal` whose `packed`
    /// capacity lies in `[min_packed, max_packed]` (`max_packed == 0` means
    /// unbounded), sorted ascending by `packed`.
    #[must_use]
    pub fn split_verifiers_for(
        &self,
        proposal: &NamedSpecGraph,
        min_packed: usize,
        max_packed: usize,
    ) -> Vec<&NamedSpecGraph> {
        self.split
            .verifiers
            .iter()
            .filter(|v| {
                v.graph.batch == proposal.graph.batch
                    && v.graph.width == proposal.graph.width
                    && v.graph.drafts == proposal.graph.drafts
                    && v.graph.packed >= min_packed
                    && (max_packed == 0 || v.graph.packed <= max_packed)
            })
            .collect()
    }

    /// Record that this package's Engram rows are staged by the host (token
    /// map, no request mailbox). The boot seam sets this from the parsed
    /// catalog; a catalog without one keeps the wide packed graphs eligible.
    #[must_use]
    pub fn with_host_staged_engram(mut self, host_staged: bool) -> Self {
        self.host_staged_engram = host_staged;
        self
    }

    /// Prefer a positive-draft packed frame: on packages with a whole-vocabulary
    /// verifier that one read establishes the restriction. Filter support, unlike
    /// a restriction, needs concordant evidence from every reachable graph,
    /// including width-one continuations.
    pub(crate) fn classify_sampler(
        &self,
        mut frame: impl FnMut(&str) -> Result<SpecSampler>,
    ) -> Result<SpecSampler> {
        // Only target frames establish filter support; a split proposal runs Q.
        let graphs = self.graphs().iter().chain(self.split_verifiers());
        let first = graphs
            .clone()
            .find(|g| g.graph.drafts > 0 && g.graph.packed > g.graph.batch)
            .or_else(|| graphs.clone().find(|g| g.graph.drafts > 0))
            .or_else(|| graphs.clone().next())
            .context("the eligible speculative catalogue declares no graph to classify")?;
        let mut sampler = frame(&first.name)?;
        for graph in graphs {
            if sampler == SpecSampler::VocabularyUnfiltered {
                break;
            }
            if !std::ptr::eq(graph, first) && frame(&graph.name)? != sampler {
                sampler = SpecSampler::VocabularyUnfiltered;
            }
        }
        Ok(sampler)
    }

    #[must_use]
    pub(crate) fn with_sampler(mut self, sampler: SpecSampler) -> Self {
        self.sampler = sampler;
        self
    }

    pub(super) fn vocabulary_parallel(&self) -> bool {
        self.sampler != SpecSampler::GatheredLogits
    }

    /// Whether the captured verifier can sample this request's distribution.
    ///
    /// Gathered logits and a sharded target with a verified filter cutoff
    /// support request filters. A whole-vocabulary verifier rejects a `top_k`
    /// inside `(0, vocabulary)`, any `top_p != 1.0` and any `min_p != 0.0`.
    /// A caller that gets `false` must keep the request off the speculative
    /// ladder; the program could emit no proposals (device `INVALID_SPECULATION`).
    ///
    /// `top_k <= 0` and `top_k >= vocabulary` are the package's keep-all
    /// spellings (`admission_top_k` stages `-1` for every `k <= 0`), so they do
    /// not truncate the sharded vocabulary. `temperature` is not a filter here:
    /// a positive temperature with the greedy triple is refused by its
    /// `top_k = 1`, not by the value itself.
    #[must_use]
    pub fn supports_sampling(
        &self,
        sampling: &ember_core::stage::Sampling,
        vocabulary: u64,
    ) -> bool {
        if self.sampler != SpecSampler::VocabularyUnfiltered {
            return true;
        }
        let keeps_every_token = sampling.top_k <= 0
            || u64::try_from(sampling.top_k).is_ok_and(|top_k| top_k >= vocabulary);
        keeps_every_token && sampling.top_p == 1.0 && sampling.min_p == 0.0
    }

    /// Whether this package stages its Engram rows on the host. A wide packed
    /// round is not launchable then; the planner keeps the wave at width one.
    #[must_use]
    pub(crate) fn host_staged_engram(&self) -> bool {
        self.host_staged_engram
    }

    pub fn max_batch(&self) -> usize {
        self.all_graphs().map(|g| g.graph.batch).max().unwrap_or(1)
    }

    pub fn max_width(&self) -> usize {
        self.all_graphs().map(|g| g.graph.width).max().unwrap_or(1)
    }

    /// The largest live cohort this signed catalogue can verify with drafts
    /// under `policy`, bounded by [`crate::mtp_cohort::MAX_WIDE_COHORT_LANES`].
    ///
    /// The cap is a batch the package captured, never an invented width: a
    /// shape must have a draft-bearing width, spare verification rows
    /// (`P > B`), fit the policy's draft and row budgets, and not be a
    /// host-staged Engram wave the planner keeps at width one. The widest
    /// width-one graph is not evidence for a wider cohort. Zero means the
    /// package has no eligible draft shape, so the caller keeps the four-lane
    /// default. The cap counts the whole live wave; a planner may still split
    /// it into several launches of the same captured batch.
    pub fn wide_cohort_cap(&self, policy: &VerificationPolicy) -> usize {
        if self.host_staged_engram || policy.draft_tokens == 0 {
            return 0;
        }
        let max_width = policy
            .draft_tokens
            .saturating_add(1)
            .min(MAX_SPECULATIVE_WIDTH);
        self.graphs
            .iter()
            .chain(self.split.verifiers.iter())
            .filter(|named| {
                let graph = named.graph;
                graph.width > 1
                    && graph.width <= max_width
                    && graph.drafts > 0
                    && graph.packed > graph.batch
                    && (policy.max_verification_tokens == 0
                        || graph.packed <= policy.max_verification_tokens)
            })
            .map(|named| named.graph.batch)
            .max()
            .unwrap_or(0)
            .min(crate::mtp_cohort::MAX_WIDE_COHORT_LANES)
    }

    /// Whether this catalogue is the ABI-6 family (eight inputs, or a packed
    /// round with the four copy rows on top, twelve).
    ///
    /// The format — not the declared block width — decides the boot geometry:
    /// a legal ABI-6 catalogue whose graphs all declare one row still lays its
    /// requests out at `1 + slot * 1`, never the dense two-row shape. ABI-4's
    /// fifteen-input operation binds the draft view and answers `false`.
    #[must_use]
    pub fn abi6(&self) -> bool {
        self.all_graphs().any(|graph| !graph.draft_bindings)
    }

    /// State rows one request of this catalogue occupies.
    ///
    /// Upstream Flare derives `execution_rows` as the maximum
    /// `state_rows_per_request` over the graphs it can launch and numbers a
    /// request's state slot `1 + slot * execution_rows` (`helios/src/model.rs`,
    /// `scheduler.rs`). ABI 6's packed rounds declare eight; its width-one
    /// continuations declare one but are staged with the catalogue-wide block,
    /// exactly like Flare. The fifteen-input ABI-4 catalogue answers one, so
    /// its `state_slot = 1 + slot` layout is unchanged.
    #[must_use]
    pub fn execution_rows(&self) -> u64 {
        self.all_graphs()
            .filter(|graph| !graph.draft_bindings)
            .map(|graph| graph.state_rows_per_request.max(1))
            .max()
            .unwrap_or(1)
    }

    /// The execution block one selected graph stages.
    ///
    /// ABI-4's fifteen-input operation keeps its own one-row declaration;
    /// every ABI-6 graph uses the catalogue-wide maximum so a width-one
    /// continuation and a packed round share one state layout.
    #[must_use]
    pub fn execution_rows_for(&self, named: &NamedSpecGraph) -> u64 {
        if named.draft_bindings {
            named.state_rows_per_request.max(1)
        } else {
            self.execution_rows()
        }
    }
}

impl NamedSpecGraph {
    /// Bind the selected graph's declared draft-cursor lag onto a lane's
    /// limits. Upstream ABI 6's speculative graphs declare zero, so field 13
    /// of their completion record is `consumed`; a graph without a cursor
    /// field leaves the admission-derived lag untouched (the ABI-4 path).
    pub fn apply_commit_lag(&self, limits: &mut ember_core::mtp::Limits) {
        if let Some(lag) = self.draft_cursor_lag {
            limits.lag_tokens = Some(usize::try_from(lag).unwrap_or(usize::MAX));
        }
    }
}

impl SpeculativeCatalog {
    /// Captured draft depth: the deepest proposal block any graph performs.
    /// A requested depth above this is a ceiling, never a graph invented at
    /// runtime.
    pub fn max_drafts(&self) -> usize {
        self.all_graphs().map(|g| g.graph.drafts).max().unwrap_or(0)
    }

    /// The batch a serving wave should group under `policy` so a draft-bearing
    /// graph can be selected, or [`Self::max_batch`] when every graph is width
    /// one.
    ///
    /// The widest captured batch is a capacity, not a wave size. A
    /// reference-derived catalog adds width-one graphs for every captured batch
    /// (including the admission concurrency) but packed graphs only where
    /// `P >= B + 1` fits the package's token capacity. When the packed capacity
    /// stops at the admission batch, the widest batch is width-one only while
    /// the batch below it has draft-bearing graphs. Grouping all 32 live lanes
    /// under `max_batch` then leaves the planner no choice except width one on
    /// every round; splitting the wave at the largest draft-bearing batch keeps
    /// the packed graphs selectable.
    ///
    /// The same policy filters as [`Self::plan_with_policy`] apply: a graph
    /// above the draft-token ceiling or the verification-row budget is not a
    /// candidate, and a packed graph with no spare row (`P == B`) can only run
    /// width one, so it does not make its batch a draft-bearing one. A catalog
    /// with no such graph falls back to `max_batch` and keeps the old
    /// width-one batching.
    pub fn wave_batch(&self, policy: &VerificationPolicy) -> usize {
        // A package with host-staged Engram rows runs multi-lane waves at width
        // one; group them at the largest captured width-one batch, not at a
        // packed batch the planner would then have to abandon.
        if self.host_staged_engram {
            return self
                .graphs
                .iter()
                .filter(|named| named.graph.width == 1)
                .map(|named| named.graph.batch)
                .max()
                .unwrap_or_else(|| self.max_batch())
                .max(1);
        }
        let max_width = if policy.draft_tokens == 0 {
            1
        } else {
            policy
                .draft_tokens
                .saturating_add(1)
                .min(MAX_SPECULATIVE_WIDTH)
        };
        self.graphs
            .iter()
            .chain(self.split.verifiers.iter())
            .filter(|named| named.graph.width > 1 && named.graph.drafts > 0)
            .filter(|named| named.graph.width <= max_width)
            .filter(|named| named.graph.packed > named.graph.batch)
            .filter(|named| {
                policy.max_verification_tokens == 0
                    || named.graph.packed <= policy.max_verification_tokens
            })
            .map(|named| named.graph.batch)
            .max()
            .unwrap_or_else(|| self.max_batch())
            .max(1)
    }

    /// A packed catalog names at least one explicitly packed graph or one of
    /// the legacy `speculative{B}x{W}p{P}` names whose `P` is below `B * W`.
    /// Its graphs may reserve fewer target rows than `B * W`, so the host can
    /// trim per-request prefixes to a shared row budget instead of padding every
    /// lane to the captured width.
    pub fn is_packed(&self) -> bool {
        self.has_split()
            || self.graphs.iter().any(|graph| {
                graph.name.starts_with("packed-speculative")
                    || graph.graph.packed < graph.graph.rows()
            })
    }

    /// Select one real graph for a wave. Width is a ceiling, not a value the
    /// runtime invents: if the requested width has no graph at this batch
    /// cardinality, the widest narrower declared graph is used. Any grammar or
    /// host-stop lane pins the whole wave to width one.
    #[cfg(test)]
    pub fn graph_for(
        &self,
        lanes: usize,
        requested_width: usize,
        width_one: bool,
    ) -> Result<&NamedSpecGraph> {
        if lanes == 0 {
            bail!("a speculative wave needs at least one lane");
        }
        let width = if width_one { 1 } else { requested_width.max(1) };
        self.graphs
            .iter()
            .filter(|g| g.graph.batch >= lanes && g.graph.width <= width)
            .max_by_key(|g| (g.graph.width, usize::MAX - g.graph.batch))
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "the package has no speculative graph for {lanes} lane(s) at verification width <= {width}"
                )
            })
    }

    /// Plan per-lane query lengths against both the graph's B/P geometry and
    /// each lane's own budget/context. This is the fixed-width compatibility
    /// form; serving uses [`SpeculativeCatalog::plan_with_policy`] so the
    /// requested draft limit, adaptive prefix selection and verification
    /// budget all apply to the same round.
    #[cfg(test)]
    pub fn plan(&self, lanes: &[ServingLane], requested_width: usize) -> Result<RoundPlan> {
        self.plan_with_policy(
            lanes,
            &VerificationPolicy {
                draft_tokens: requested_width.saturating_sub(1),
                adaptive: false,
                max_verification_tokens: 0,
                alpha: 1.0,
            },
        )
    }

    /// Plan one round under the DSpark serving policy.
    ///
    /// `draft_tokens` is a ceiling, not a captured shape: every candidate
    /// graph is one of the package's own packed graphs, and a lane's prefix is
    /// trimmed to what that graph and the lane's remaining budget/context can
    /// verify. Fixed mode takes the widest captured graph that fits the wave
    /// and reserves each lane's full prefix. Adaptive mode scores every draft
    /// slot by `survival ** alpha`, allocates the highest-scoring contiguous
    /// prefixes up to the graph's packed capacity, and chooses the graph with
    /// the best expected emitted-token value per captured row.
    #[allow(dead_code)] // compatibility/test entry point; serving prices with costs
    pub fn plan_with_policy(
        &self,
        lanes: &[ServingLane],
        policy: &VerificationPolicy,
    ) -> Result<RoundPlan> {
        self.plan_inner(lanes, policy, None, std::time::Instant::now())
            .map(|(plan, _, _)| plan)
    }

    /// Plan one round using the boot's measured costs. With one adaptive lane,
    /// a matched calibration pins a feasible rung; otherwise the controller
    /// prices feasible widths by expected emitted tokens per measured wall time.
    /// If no controller rung is feasible, measured selection still considers
    /// the package's other launchable graphs. Multi-lane adaptive waves price
    /// each shape's cohort mask and submit only the selected lanes.
    pub fn plan_with_costs(
        &self,
        lanes: &[ServingLane],
        policy: &VerificationPolicy,
        costs: &RoundCosts,
    ) -> Result<RoundPlan> {
        self.plan_with_costs_priced(lanes, policy, costs)
            .map(|(plan, _, _)| plan)
    }

    /// [`Self::plan_with_costs`] with the price the boundary guard reads: the
    /// plan's expected emitted tokens and the measured round time the price
    /// used. A `None` duration is the unmeasured exploration candidate.
    pub(crate) fn plan_with_costs_priced(
        &self,
        lanes: &[ServingLane],
        policy: &VerificationPolicy,
        costs: &RoundCosts,
    ) -> Result<(RoundPlan, f64, Option<u64>)> {
        self.plan_with_costs_priced_at(lanes, policy, costs, std::time::Instant::now())
    }

    /// [`Self::plan_with_costs_priced`] with the clock frozen for this decision.
    ///
    /// Every TTL read in one decision (`fresh_window`, `median`)
    /// uses this one instant. Independent `Instant::now()` calls could straddle
    /// [`ROUND_COST_TTL`]: a shape's whole window is fresh to one read and
    /// stale to the next, so the plan explores an unmeasured shape while the
    /// guard priced a measured one.
    pub(crate) fn plan_with_costs_priced_at(
        &self,
        lanes: &[ServingLane],
        policy: &VerificationPolicy,
        costs: &RoundCosts,
        now: std::time::Instant,
    ) -> Result<(RoundPlan, f64, Option<u64>)> {
        self.plan_inner(lanes, policy, Some(costs), now)
    }

    fn plan_inner(
        &self,
        lanes: &[ServingLane],
        policy: &VerificationPolicy,
        costs: Option<&RoundCosts>,
        now: std::time::Instant,
    ) -> Result<(RoundPlan, f64, Option<u64>)> {
        let catalog = SelectionCatalog {
            graphs: self.planning_graphs(),
            host_staged_engram: self.host_staged_engram,
            prior_packed: ROUND_COST_PRIOR_PACKED,
            decision_id: None,
        };
        if crate::planner_ledger::enabled() && !crate::planner_ledger::select::trace_suppressed() {
            let width_one = lanes.iter().any(ServingLane::width_one);
            let route =
                crate::planner_ledger::select::PlanRouteFacts::measured(lanes.len(), width_one);
            return crate::planner_ledger::select::plan_traced(
                &catalog, lanes, policy, costs, None, now, &route,
            );
        }
        catalog.select(lanes, policy, costs, None, now)
    }
}

/// Whether a graph name claims speculative semantics in either accepted form.
pub(crate) fn is_speculative_name(name: &str) -> bool {
    ember_core::mtp::is_speculative_name(name)
}

/// Parse one graph name and refuse a width ABI-5 cannot run. The error keeps
/// the offending number so a boot log names the package's own declaration, not
/// a generic "unsupported shape". The extents themselves are parsed once, by
/// [`SpecGraph::from_name`].
pub(crate) fn parse_graph_name(name: &str) -> std::result::Result<SpecGraph, SpecRefusal> {
    let rest = name
        .strip_prefix("packed-speculative")
        .or_else(|| name.strip_prefix("speculative"))
        .ok_or_else(|| SpecRefusal::CorruptGraph {
            graph: name.to_string(),
            detail: "a SPECULATIVE graph must be named speculative{B}x{W}[p{P}] or \
                     packed-speculative{B}x{W}-drafts{D}-tokens{P}"
                .to_string(),
        })?;
    if let Some((_, after)) = rest.split_once('x') {
        let width_text = after
            .split_once(['p', '-'])
            .map_or(after, |(width, _)| width);
        if let Ok(width) = width_text.parse::<usize>() {
            if !(1..=MAX_SPECULATIVE_WIDTH).contains(&width) {
                return Err(SpecRefusal::WrongWidth {
                    graph: name.to_string(),
                    width,
                    declared: Vec::new(),
                    detail: format!("ABI-5/6 verification width is 1..={MAX_SPECULATIVE_WIDTH}"),
                });
            }
        }
    }
    SpecGraph::from_name(name).ok_or_else(|| SpecRefusal::CorruptGraph {
        graph: name.to_string(),
        detail: format!(
            "a SPECULATIVE graph must be named speculative{{B}}x{{W}}[p{{P}}] or \
             packed-speculative{{B}}x{{W}}-drafts{{D}}-tokens{{P}} with B >= 1, \
             W in 1..={MAX_SPECULATIVE_WIDTH}, D <= W and B <= P <= B * W"
        ),
    })
}

/// Parse one two-phase split speculative graph name (`packed-proposal*` or
/// `packed-verify*`) with the same ABI-5/6 width guard as [`parse_graph_name`].
fn parse_split_graph_name(
    name: &str,
) -> std::result::Result<ember_core::mtp::SplitSpecGraph, SpecRefusal> {
    if let Some(rest) = name
        .strip_prefix("packed-proposal")
        .or_else(|| name.strip_prefix("packed-verify"))
    {
        if let Some((_, after)) = rest.split_once('x') {
            let width_text = after.split_once('-').map_or(after, |(width, _)| width);
            if let Ok(width) = width_text.parse::<usize>() {
                if !(2..=MAX_SPECULATIVE_WIDTH).contains(&width) {
                    return Err(SpecRefusal::WrongWidth {
                        graph: name.to_string(),
                        width,
                        declared: Vec::new(),
                        detail: format!(
                            "ABI-6 split speculative verification width is 2..={MAX_SPECULATIVE_WIDTH}"
                        ),
                    });
                }
            }
        }
    }
    ember_core::mtp::SplitSpecGraph::from_name(name).ok_or_else(|| SpecRefusal::CorruptGraph {
        graph: name.to_string(),
        detail: format!(
            "a split SPECULATIVE graph must be named packed-proposal{{B}}x{{W}}-drafts{{D}} \
             or packed-verify{{B}}x{{W}}-drafts{{D}}-tokens{{P}} with B >= 1, \
             W in 2..={MAX_SPECULATIVE_WIDTH}, 1 <= D <= W and B <= P <= B * W"
        ),
    })
}

/// Require exactly one binding for `required` with the declared indexing and
/// padding. This is the ABI-4/ABI-6 shared row/frame surface; the length source
/// and page views are validated separately because the two accepted shapes own
/// them differently.
pub(crate) fn require_binding<'a>(
    contract: &'a GraphContract,
    required: &SpecInput,
) -> std::result::Result<&'a ember_core::ContractInput, SpecRefusal> {
    let matches: Vec<&ember_core::ContractInput> = contract
        .inputs
        .iter()
        .filter(|input| input.source == required.source)
        .collect();
    if matches.len() != 1 {
        return Err(SpecRefusal::CorruptGraph {
            graph: contract.name.clone(),
            detail: format!(
                "source {} ({}) appears {} time(s); exactly one is required",
                required.source,
                required.buffer,
                matches.len()
            ),
        });
    }
    let input = matches[0];
    if input.name != required.buffer
        || input.indexing != required.indexing
        || input.padding != required.padding
        || input.value_offset != 0
        || input.tensor.is_some()
    {
        return Err(SpecRefusal::CorruptGraph {
            graph: contract.name.clone(),
            detail: format!(
                "{} is bound as name={:?} indexing={} padding={} offset={} tensor={:?}; \
                 the ABI binding is name={:?} indexing={} padding={} offset=0 tensor=None",
                input.name,
                input.name,
                input.indexing,
                input.padding,
                input.value_offset,
                input.tensor,
                required.buffer,
                required.indexing,
                required.padding
            ),
        });
    }
    Ok(input)
}

/// A page-table binding must use RequestRow indexing, no padding/offset/tensor,
/// and name a cache view the model contract declares. The DSV41 package binds
/// only the target view; the ABI-4 complete operation binds target plus draft.
pub(crate) fn require_page_view(
    model: &ModelContract,
    contract: &GraphContract,
    input: &ember_core::ContractInput,
) -> std::result::Result<(), SpecRefusal> {
    if input.indexing != 3
        || input.padding != 0
        || input.value_offset != 0
        || input.tensor.is_some()
    {
        return Err(SpecRefusal::CorruptGraph {
            graph: contract.name.clone(),
            detail: format!(
                "page table {} uses indexing={} padding={} offset={} tensor={:?}; \
                 expected RequestRow/0/0/None",
                input.name, input.indexing, input.padding, input.value_offset, input.tensor
            ),
        });
    }
    if !model
        .cache
        .page_tables
        .iter()
        .any(|view| view.buffer == input.name)
    {
        return Err(SpecRefusal::CorruptGraph {
            graph: contract.name.clone(),
            detail: format!(
                "binds page table {} without a declared cache view",
                input.name
            ),
        });
    }
    Ok(())
}

/// The complete captured operation must expose every binding the staging code
/// writes, with the exact indexing and padding the ABI-4 operation declares.
/// A missing draft view, a shifted value offset or an extra input is a refusal:
/// the generic stager would otherwise write a plausible value into the wrong
/// place.
pub(crate) fn usable_contract(
    model: &ModelContract,
    contract: &GraphContract,
) -> std::result::Result<(bool, bool), SpecRefusal> {
    // One length binding, exclusively: an exact host-selected `query_lengths`
    // row, or upstream ABI 6's immutable `speculative_prefix_limits` ceiling
    // row whose captured program allocates inside `P`. Binding both is a
    // different ABI, not a superset.
    let query: Vec<&ember_core::ContractInput> = contract
        .inputs
        .iter()
        .filter(|input| input.source == 5)
        .collect();
    let prefix: Vec<&ember_core::ContractInput> = contract
        .inputs
        .iter()
        .filter(|input| input.is_speculative_prefix_limit())
        .collect();
    let device_prefix = match (prefix.as_slice(), query.as_slice()) {
        ([length], []) => {
            if length.name != ember_core::contract::SPECULATIVE_PREFIX_LIMIT_BUFFER
                || length.indexing != 2
                || length.padding != 0
                || length.value_offset != 0
                || length.tensor.is_some()
            {
                return Err(SpecRefusal::CorruptGraph {
                    graph: contract.name.clone(),
                    detail: format!(
                        "{} is bound as name={:?} indexing={} padding={} offset={} tensor={:?}; \
                         the packed speculative ceiling is name={:?} indexing=2 padding=0 \
                         offset=0 tensor=None",
                        length.source_name(),
                        length.name,
                        length.indexing,
                        length.padding,
                        length.value_offset,
                        length.tensor,
                        ember_core::contract::SPECULATIVE_PREFIX_LIMIT_BUFFER
                    ),
                });
            }
            true
        }
        ([], [length]) => {
            if length.name != "query_lengths"
                || length.indexing != 2
                || length.padding != 0
                || length.value_offset != 0
                || length.tensor.is_some()
            {
                return Err(SpecRefusal::CorruptGraph {
                    graph: contract.name.clone(),
                    detail: format!(
                        "query_lengths is bound as name={:?} indexing={} padding={} offset={} \
                         tensor={:?}; the ABI-4 binding is name=\"query_lengths\" indexing=2 \
                         padding=0 offset=0 tensor=None",
                        length.name,
                        length.indexing,
                        length.padding,
                        length.value_offset,
                        length.tensor
                    ),
                });
            }
            false
        }
        ([_, ..], [_, ..]) => {
            return Err(SpecRefusal::CorruptGraph {
                graph: contract.name.clone(),
                detail: "binds both query_lengths and speculative_prefix_limits; a captured \
                         program declares exactly one length source"
                    .to_string(),
            });
        }
        ([], []) => {
            return Err(SpecRefusal::CorruptGraph {
                graph: contract.name.clone(),
                detail: "binds neither query_lengths nor speculative_prefix_limits; the complete \
                         operation declares exactly one length source"
                    .to_string(),
            });
        }
        _ => {
            return Err(SpecRefusal::CorruptGraph {
                graph: contract.name.clone(),
                detail: "declares more than one length binding; the complete operation \
                         declares exactly one"
                    .to_string(),
            });
        }
    };
    let page_inputs: Vec<&ember_core::ContractInput> = contract
        .inputs
        .iter()
        .filter(|input| input.source == 14)
        .collect();
    let has_draft_view = page_inputs
        .iter()
        .any(|input| input.name.to_ascii_lowercase().contains("draft"));
    // Three shapes are complete on their own:
    //
    //
    // The copy grammar pair (35/36) is ABI-4's surface: the DSV4.1 recipe
    // appends only the four proposal rows, so a graph that declares the pair
    // here is a different (refused) shape. Anything else is a truncated
    // operation, not another ABI: a fourteen-input graph with every non-draft
    // binding is the ABI-4 operation missing its draft view (`MissingDraft`),
    // and every other count is corrupt.
    let declares_copy = contract
        .inputs
        .iter()
        .any(|input| ABI6_COPY_SOURCES.contains(&input.source));
    let abi6_copy = contract.inputs.len() == 8 + ABI6_COPY_SOURCES.len() && declares_copy;
    let draft_bindings = if contract.inputs.len() == 8 || abi6_copy {
        // Upstream ABI 6's packed rounds declare up to `MAX_SPECULATIVE_WIDTH`
        // state rows per request; its width-one continuations declare one.
        // Flare accepts the format's `1..=MAX_SPECULATIVE_WIDTH` block and
        // stages every ABI-6 graph with the catalogue-wide maximum, so the
        // declaration is checked against that range rather than ABI-4's exact
        // one.
        if !(1..=MAX_SPECULATIVE_WIDTH as u64).contains(&contract.state_rows_per_request) {
            return Err(SpecRefusal::CorruptGraph {
                graph: contract.name.clone(),
                detail: format!(
                    "declares {} state row(s) per request; the ABI-6 speculative family is \
                         1..={MAX_SPECULATIVE_WIDTH}",
                    contract.state_rows_per_request
                ),
            });
        }
        if has_draft_view {
            return Err(SpecRefusal::CorruptGraph {
                graph: contract.name.clone(),
                detail: "the ABI-6 round binds a draft page view; it declares only the \
                             target view and lets the captured program own proposals"
                    .to_string(),
            });
        }
        for required in REQUIRED_INPUTS
            .iter()
            .filter(|required| matches!(required.source, 15 | 2 | 3 | 4 | 6 | 29))
        {
            require_binding(contract, required)?;
        }
        if page_inputs.len() != 1 {
            return Err(SpecRefusal::CorruptGraph {
                graph: contract.name.clone(),
                detail: format!(
                    "binds {} page table view(s); the ABI-6 forward rule binds exactly \
                         the target view",
                    page_inputs.len()
                ),
            });
        }
        let page = page_inputs[0];
        if page.name != "page_tables" {
            return Err(SpecRefusal::CorruptGraph {
                graph: contract.name.clone(),
                detail: format!(
                    "the ABI-6 round binds page table {:?}; the target view is \
                         \"page_tables\"",
                    page.name
                ),
            });
        }
        require_page_view(model, contract, page)?;
        // A packed graph that declares any copy-proposal row must declare
        // exactly one binding for each of the four: the host stages one
        // "no proposals" row per request and the captured program reads all
        // of them. A duplicate, missing or misbound row is a refusal, never
        // a partially staged wave.
        if abi6_copy {
            for required in REQUIRED_INPUTS
                .iter()
                .filter(|required| ABI6_COPY_SOURCES.contains(&required.source))
            {
                require_binding(contract, required)?;
            }
        }
        false
    } else if contract.inputs.len() == REQUIRED_INPUTS.len() {
        if contract.state_rows_per_request != 1 {
            return Err(SpecRefusal::CorruptGraph {
                graph: contract.name.clone(),
                detail: format!(
                    "declares {} state row(s) per request; ABI-4 speculative rows are one",
                    contract.state_rows_per_request
                ),
            });
        }
        for required in &REQUIRED_INPUTS {
            // Page tables are validated as the target/draft pair below; the
            // single length binding is chosen and validated above.
            if required.source == 14 || required.source == 5 {
                continue;
            }
            require_binding(contract, required)?;
        }
        if page_inputs.len() != 2 {
            if !has_draft_view {
                return Err(SpecRefusal::MissingDraft {
                    graph: contract.name.clone(),
                    detail: format!(
                        "binds {} page table view(s) and none is the draft view",
                        page_inputs.len()
                    ),
                });
            }
            return Err(SpecRefusal::CorruptGraph {
                graph: contract.name.clone(),
                detail: format!(
                    "binds {} page table views; a complete operation binds exactly the target and draft views",
                    page_inputs.len()
                ),
            });
        }
        for input in &page_inputs {
            require_page_view(model, contract, input)?;
        }
        let draft = page_inputs
            .iter()
            .copied()
            .find(|input| input.name.to_ascii_lowercase().contains("draft"))
            .ok_or_else(|| SpecRefusal::MissingDraft {
                graph: contract.name.clone(),
                detail: "the operation binds no draft page view".to_string(),
            })?;
        let target = page_inputs
            .iter()
            .copied()
            .find(|input| !input.name.to_ascii_lowercase().contains("draft"))
            .ok_or_else(|| SpecRefusal::CorruptGraph {
                graph: contract.name.clone(),
                detail: "the operation binds no target page view".to_string(),
            })?;
        let view_of = |name: &str| {
            model
                .cache
                .page_tables
                .iter()
                .find(|view| view.buffer == name)
        };
        let draft_view = view_of(&draft.name).ok_or_else(|| SpecRefusal::MissingDraft {
            graph: contract.name.clone(),
            detail: format!("draft page table {} has no declared view", draft.name),
        })?;
        let target_view = view_of(&target.name).ok_or_else(|| SpecRefusal::CorruptGraph {
            graph: contract.name.clone(),
            detail: format!("target page table {} has no declared view", target.name),
        })?;
        if draft_view.page_offset == target_view.page_offset {
            return Err(SpecRefusal::MissingDraft {
                graph: contract.name.clone(),
                detail: format!(
                    "the draft view aliases the target view at page offset {}",
                    draft_view.page_offset
                ),
            });
        }
        true
    } else {
        let declared = contract.inputs.len();
        // A fourteen-input ABI-4 graph that carries every non-draft binding is
        // the complete operation missing only its draft view; name that
        // refusal. Any other count is a truncated/foreign operation, not a
        // missing draft.
        if declared == REQUIRED_INPUTS.len() - 1 && !has_draft_view {
            return Err(SpecRefusal::MissingDraft {
                graph: contract.name.clone(),
                detail: "the operation binds no draft page view".to_string(),
            });
        }
        if contract
            .inputs
            .iter()
            .any(|input| matches!(input.source, 35 | 36))
        {
            return Err(SpecRefusal::CorruptGraph {
                graph: contract.name.clone(),
                detail: format!(
                    "declares {declared} input(s) and binds the copy grammar sources 35/36; \
                     the upstream ABI-6 copy round binds exactly the four proposal rows \
                     (copy_token_ids 31, copy_token_count 32, copy_expected_consumed 33, \
                     copy_generation 34) on top of the eight forward inputs, and the grammar \
                     pair is ABI-4's surface"
                ),
            });
        }
        return Err(SpecRefusal::CorruptGraph {
            graph: contract.name.clone(),
            detail: format!(
                "declares {declared} input(s); the complete ABI-4 operation declares {}, the \
                 upstream ABI-6 packed copy round declares 12 and its continuation declares 8",
                REQUIRED_INPUTS.len()
            ),
        });
    };
    if model.cache.page_tokens == 0 || model.cache.regions == 0 {
        return Err(SpecRefusal::CorruptGraph {
            graph: contract.name.clone(),
            detail: "the cache declares no pages; a speculative round has no backing".to_string(),
        });
    }
    Ok((device_prefix, draft_bindings))
}

/// The load plan must back every input the catalog's graphs actually bind, and
/// the length and copy rows must have the right dtype/capacity. It is not
/// required to carry the ABI-4 draft view when the catalog is the upstream
/// ABI-6 shape: the captured program allocates its own proposals. A packed
/// ABI-6 graph that declares the four copy rows needs those buffers, and they
/// must be stageable for every request slot. Otherwise the first launch after
/// prefill would fail with "cannot be staged" after GPU work, and a missing or
/// narrow buffer would only be discovered per request.
pub(crate) fn validate_load_plan(
    model: &ModelContract,
    plan: &LoadPlan,
    catalog: &SpeculativeCatalog,
) -> std::result::Result<(), SpecRefusal> {
    if !plan.violations.is_empty() {
        return Err(SpecRefusal::CorruptGraph {
            graph: "load plan".to_string(),
            detail: format!("violations: {}", plan.violations.join("; ")),
        });
    }
    let mut model_graphs: std::collections::HashMap<&str, &GraphContract> =
        std::collections::HashMap::with_capacity(model.graphs.len());
    for contract in &model.graphs {
        model_graphs
            .entry(contract.name.as_str())
            .or_insert(contract);
    }
    let mut plan_buffers: std::collections::HashMap<&str, &ember_core::plan::BufferBinding> =
        std::collections::HashMap::with_capacity(plan.buffers.len());
    for buffer in &plan.buffers {
        plan_buffers.entry(buffer.name.as_str()).or_insert(buffer);
    }
    let state_rows_buffer = plan_buffers.get("request_state_rows").copied();
    let state_rows_width = state_rows_buffer.map(|s| s.shape.iter().skip(1).product::<u64>());
    let slots = plan.concurrency.max(1);
    for named in catalog.all_graphs() {
        let contract = model_graphs
            .get(named.name.as_str())
            .copied()
            .ok_or_else(|| SpecRefusal::CorruptGraph {
                graph: "load plan".to_string(),
                detail: format!("the catalog names {} but the model does not", named.name),
            })?;
        for input in &contract.inputs {
            if !plan_buffers.contains_key(input.name.as_str()) {
                return Err(SpecRefusal::CorruptGraph {
                    graph: "load plan".to_string(),
                    detail: format!(
                        "the speculative input {} has no declared buffer",
                        input.name
                    ),
                });
            }
        }
        // `request_state_rows` is a block: one int64 column per state row this
        // request occupies. A plan whose row is narrower than the catalogue's
        // execution block would truncate `state_slot + column` at the first
        // column; refuse it before any launch writes a partial block.
        let Some(width) = state_rows_width else {
            return Err(SpecRefusal::CorruptGraph {
                graph: "load plan".to_string(),
                detail: "the state-row block has no declared buffer".to_string(),
            });
        };
        let required = catalog.execution_rows_for(named);
        if width < required {
            return Err(SpecRefusal::CorruptGraph {
                graph: named.name.clone(),
                detail: format!(
                    "request_state_rows is {}-wide but the state layout needs {required} \
                     column(s) per request",
                    width
                ),
            });
        }
        // A copy-proposal row is staged once per submitted lane at that lane's
        // physical slot (`slot * row`), and the stager dispatches on the
        // plan's dtype. A non-integer buffer would be reported as a skipped
        // input after admission; a buffer narrower than the plan's request
        // capacity would write past its allocation, because a REQUEST_ROW
        // write is not capacity-checked. Refuse both at boot, before any
        // launch stages a partial wave.
        for input in &contract.inputs {
            if !ABI6_COPY_SOURCES.contains(&input.source) {
                continue;
            }
            let Some(&buffer) = plan_buffers.get(input.name.as_str()) else {
                // The generic loop above refused a missing buffer.
                continue;
            };
            if buffer.dtype != "int32" && buffer.dtype != "int64" {
                return Err(SpecRefusal::CorruptGraph {
                    graph: named.name.clone(),
                    detail: format!(
                        "{} is {}; a copy-proposal row is staged as int32 or int64 \
                         (one integer per request slot)",
                        buffer.name, buffer.dtype
                    ),
                });
            }
            let element = ember_core::plan::dtype_width(&buffer.dtype).max(1);
            let row = buffer
                .shape
                .get(1..)
                .map_or(1, |shape| shape.iter().product::<u64>())
                .max(1);
            let elements = buffer.capacity / element;
            let needed = row.saturating_mul(slots);
            if elements < needed {
                return Err(SpecRefusal::CorruptGraph {
                    graph: named.name.clone(),
                    detail: format!(
                        "{} holds {elements} integer(s) but staging one no-proposal row for \
                         each of {slots} request slot(s) at a {row}-element row needs {needed}",
                        buffer.name
                    ),
                });
            }
        }
    }
    for graph in catalog.all_graphs() {
        let (buffer_name, dtype) = if graph.device_prefix {
            (
                ember_core::contract::SPECULATIVE_PREFIX_LIMIT_BUFFER,
                "int32",
            )
        } else {
            ("query_lengths", "int32")
        };
        let Some(&buffer) = plan_buffers.get(buffer_name) else {
            return Err(SpecRefusal::CorruptGraph {
                graph: graph.name.clone(),
                detail: format!(
                    "the {} length binding has no declared buffer",
                    if graph.device_prefix {
                        "speculative_prefix_limits"
                    } else {
                        "query_lengths"
                    }
                ),
            });
        };
        if buffer.dtype != dtype || buffer.capacity < graph.graph.batch as u64 * 4 {
            return Err(SpecRefusal::CorruptGraph {
                graph: graph.name.clone(),
                detail: format!(
                    "{buffer_name} is {} with {} B; {} uses one int32 submission row per \
                     captured request row ({} B minimum)",
                    buffer.dtype,
                    buffer.capacity,
                    graph.name,
                    graph.graph.batch as u64 * 4
                ),
            });
        }
    }
    Ok(())
}

/// Signed widths and captured graphs must describe one catalog. A graph whose
/// width the package did not declare is a wrong width even when the name is
/// inside ABI-4's 1..=8, because the serving contract is the signed claim.
///
/// A declared width above eight is a ceiling no served graph can use: every
/// served speculative name is still parsed with `W` in 1..=8, and a wider graph
/// is present/not used. Recipes the package declares the union of the MTP widths and
/// its copy-round widths here, so the declaration is tolerated rather than
/// refused; a zero width is not a catalogue entry and stays a refusal.
pub(crate) fn validate_widths(
    catalog: &SpeculativeCatalog,
    declared: &[u64],
) -> std::result::Result<(), SpecRefusal> {
    if declared.is_empty() {
        return Err(SpecRefusal::WrongWidth {
            graph: "speculative*".to_string(),
            width: 0,
            declared: Vec::new(),
            detail: "the serving contract declares no speculative_widths".to_string(),
        });
    }
    for width in declared {
        if *width == 0 {
            return Err(SpecRefusal::WrongWidth {
                graph: "speculative*".to_string(),
                width: 0,
                declared: declared.to_vec(),
                detail: "a declared width is zero".to_string(),
            });
        }
    }
    for graph in catalog.all_graphs() {
        if !declared.contains(&(graph.graph.width as u64)) {
            return Err(SpecRefusal::WrongWidth {
                graph: graph.name.clone(),
                width: graph.graph.width,
                declared: declared.to_vec(),
                detail: "the graph width is not in the signed widths".to_string(),
            });
        }
    }
    // A declared width with no captured graph is a ceiling, not a refusal:
    // `graph_for` picks the widest narrower graph the package actually ships.
    Ok(())
}

/// Payload-2/ABI5 widths are a sorted, unique catalogue that includes width
/// one (upstream's `speculation::validate_widths`). Requiring the shape makes
/// a shuffled or duplicated declaration a refusal instead of a graph selector
/// accident; ABI-4's historical validation is left untouched.
pub(crate) fn validate_widths_abi5(
    catalog: &SpeculativeCatalog,
    declared: &[u64],
) -> std::result::Result<(), SpecRefusal> {
    validate_widths(catalog, declared)?;
    if declared.first() != Some(&1) || declared.windows(2).any(|pair| pair[0] >= pair[1]) {
        return Err(SpecRefusal::WrongWidth {
            graph: "speculative*".to_string(),
            width: 0,
            declared: declared.to_vec(),
            detail: "ABI-5 speculative widths must be sorted, unique and include 1".to_string(),
        });
    }
    Ok(())
}

/// One complete completion layout, or a typed refusal.
///
/// ABI-4 and ABI-5 implicitly write 24-word rows (`T = 8`). ABI-6 sizes the
/// row from `Execution.completion_token_capacity`: `16 + T` words for the
/// declared `T`. `capacity` is that declaration, or 8 for the implicit
/// layouts; a row that does not match it is refused by name rather than read
/// at the wrong stride.
///
pub(crate) fn completion_layout(
    plan: &LoadPlan,
    capacity: u64,
) -> std::result::Result<RecordLayout, SpecRefusal> {
    if capacity == 0 {
        return Err(SpecRefusal::UnsupportedAbi {
            detail: "completion_token_capacity is 0; a completion row needs at least one token \
                     slot (16 + T words)"
                .to_string(),
        });
    }
    let Some(expected) = 16usize.checked_add(usize::try_from(capacity).unwrap_or(usize::MAX))
    else {
        return Err(SpecRefusal::UnsupportedAbi {
            detail: format!("completion_token_capacity is {capacity}; a 16 + T word row overflows"),
        });
    };
    let buffer = plan
        .buffers
        .iter()
        .find(|buffer| buffer.name == "completion_records")
        .ok_or_else(|| SpecRefusal::UnsupportedAbi {
            detail: "the package declares no completion_records table".to_string(),
        })?;
    if buffer.dtype != "int64" {
        return Err(SpecRefusal::UnsupportedAbi {
            detail: format!("completion_records is {}, not int64", buffer.dtype),
        });
    }
    let layout =
        RecordLayout::from_shape(&buffer.shape).ok_or_else(|| SpecRefusal::UnsupportedAbi {
            detail: format!(
                "completion_records has shape {:?}, which is not a [frames, lanes, words] table",
                buffer.shape
            ),
        })?;
    if layout.words() != expected {
        return Err(SpecRefusal::UnsupportedAbi {
            detail: format!(
                "completion rows are 16 + T words ({expected} for completion_token_capacity \
                 {capacity}); the package declares {}",
                layout.words()
            ),
        });
    }
    Ok(layout)
}

/// `completion_speculative_survival` is optional. When present it is
/// `float32[2, capacity, T - 1]`, one cumulative survival row per request slot
/// and draft depth (`helios/src/execution/manifest.rs:537-541`). Ember reads
/// the declared row after every speculative round and folds it into the
/// host-prefix profile, so a malformed frame is a refusal: silently ignoring
/// it would present a package as MTP-capable with a broken acceptance surface.
///
/// `proposal_confidence` is `float32[2, request_slots, draft_capacity]` with
/// `1 <= draft_capacity < T`. Every captured device-prefix graph's
/// `confidence_width` (its `draft_tokens`) must fit that depth; the depth may
/// be wider than any one graph (`manifest.rs:543-547,572-581`). Ember reads
/// the declared row after every packed round.
/// Any other confidence/survival-named buffer is outside the ABI this build
/// knows and is refused the same way.
pub(crate) fn validate_confidence(
    plan: &LoadPlan,
    completion: RecordLayout,
    catalog: &SpeculativeCatalog,
    capacity: u64,
) -> std::result::Result<(), SpecRefusal> {
    // One cumulative survival row per draft depth. The completion table's
    // declared capacity owns the depth: 7 for T=8, 4 for the 4-draft package.
    let expected = [2, completion.lanes() as u64, capacity - 1];
    let device_drafts = catalog
        .all_graphs()
        .filter(|graph| graph.device_prefix)
        .map(|graph| graph.graph.drafts as u64)
        .max()
        .unwrap_or(0);
    let mut saw_proposal_confidence = false;
    for buffer in &plan.buffers {
        if buffer.name == "completion_speculative_survival" {
            if buffer.shape != expected.to_vec() {
                return Err(SpecRefusal::MalformedConfidenceFrame {
                    buffer: buffer.name.clone(),
                    shape: buffer.shape.clone(),
                    detail: format!("expected {expected:?}"),
                });
            }
            if !matches!(buffer.dtype.as_str(), "float32" | "f32" | "float") {
                return Err(SpecRefusal::MalformedConfidenceFrame {
                    buffer: buffer.name.clone(),
                    shape: buffer.shape.clone(),
                    detail: format!("expected float32, found {}", buffer.dtype),
                });
            }
        } else if buffer.name == "proposal_confidence" {
            saw_proposal_confidence = true;
            if device_drafts == 0 {
                return Err(SpecRefusal::UnsupportedAbi {
                    detail: "proposal_confidence is declared but no captured graph binds \
                             speculative_prefix_limits; this build reads the confidence \
                             only for device prefix allocation"
                        .to_string(),
                });
            }
            // Official: `f32[2, request_capacity, 1..T-1]`; the buffer depth
            // may exceed a graph's confidence width.
            let depth = buffer.shape.get(2).copied().unwrap_or(0);
            if buffer.shape.len() != 3
                || buffer.shape[0] != 2
                || buffer.shape[1] != completion.lanes() as u64
                || depth == 0
                || depth > capacity - 1
                || depth < device_drafts
            {
                return Err(SpecRefusal::MalformedConfidenceFrame {
                    buffer: buffer.name.clone(),
                    shape: buffer.shape.clone(),
                    detail: format!(
                        "expected [2, {}, 1..={}] covering the captured {device_drafts}-draft \
                         device-prefix program",
                        completion.lanes(),
                        capacity - 1
                    ),
                });
            }
            if !matches!(buffer.dtype.as_str(), "float32" | "f32" | "float") {
                return Err(SpecRefusal::MalformedConfidenceFrame {
                    buffer: buffer.name.clone(),
                    shape: buffer.shape.clone(),
                    detail: format!("expected float32, found {}", buffer.dtype),
                });
            }
        } else if buffer.name.contains("confidence") || buffer.name.contains("survival") {
            return Err(SpecRefusal::UnsupportedAbi {
                detail: format!(
                    "{} is a confidence/survival buffer this build does not read",
                    buffer.name
                ),
            });
        }
    }
    if device_drafts != 0 && !saw_proposal_confidence {
        return Err(SpecRefusal::UnsupportedAbi {
            detail: format!(
                "a captured graph binds speculative_prefix_limits and performs \
                 {device_drafts} draft(s), but the package declares no proposal_confidence \
                 output"
            ),
        });
    }
    Ok(())
}

/// Speculation requires a complete completion row, not a header-only package
/// whose next lane would be consumed as fields 8..15 and the token vector.
///
/// ABI-4 and ABI-5 write 24 words; ABI-6 declares `16 + T` through the plan's
/// own row width. The capacity is read from the declared row rather than from
/// `token_capacity()` (which clamps to the served maximum of eight): recipes
/// the package declares a 40-word row because of its unserved copy-only graphs, and
/// this gate must accept that package while still leaving the signed
/// declaration to `validate_package`. The signed declaration was already
/// checked there; this after-verification gate only has the mapped plan.
pub fn require_abi4_records(plan: &LoadPlan) -> Result<RecordLayout> {
    let layout = plan
        .buffers
        .iter()
        .find(|buffer| buffer.name == "completion_records")
        .and_then(|buffer| RecordLayout::from_shape(&buffer.shape))
        .ok_or_else(|| {
            anyhow::anyhow!("the package declares no complete completion_records table")
        })?;
    let capacity = layout
        .words()
        .checked_sub(ember_core::completion::RECORD_FIELD_WORDS)
        .filter(|capacity| *capacity > 0)
        .ok_or_else(|| anyhow::anyhow!("completion_records has no token slot"))?;
    completion_layout(plan, capacity as u64).map_err(anyhow::Error::msg)
}

#[cfg(test)]
mod validate_load_plan_index_tests {
    use super::*;
    use ember_core::contract::{
        CacheContract, ContractInput, FrontendContract, PageTableView, VisionCapacity,
    };

    fn make_plan_and_model(
        extra_buffers_before: Vec<ember_core::plan::BufferBinding>,
        extra_buffers_after: Vec<ember_core::plan::BufferBinding>,
    ) -> (ModelContract, SpeculativeCatalog, LoadPlan) {
        let inputs: Vec<ContractInput> = REQUIRED_INPUTS
            .iter()
            .map(|required| ContractInput {
                name: required.buffer.to_string(),
                source: required.source,
                indexing: required.indexing,
                value_offset: 0,
                padding: required.padding,
                tensor: None,
            })
            .collect();
        let model = ModelContract {
            version: 4,
            vocabulary: 32000,
            vision: VisionCapacity::default(),
            cache: CacheContract {
                page_tokens: 128,
                page_tables: vec![
                    PageTableView {
                        buffer: "page_tables".into(),
                        page_offset: 0,
                    },
                    PageTableView {
                        buffer: "draft_page_tables".into(),
                        page_offset: 1,
                    },
                ],
                regions: 2,
            },
            frontend: FrontendContract::default(),
            audio: None,
            graphs: vec![GraphContract {
                pending_token: None,
                name: "packed-speculative2x4-drafts3-tokens8".into(),
                kind: SPECULATIVE_KIND,
                state_rows_per_request: 1,
                draft_cursor_lag: None,
                inputs,
            }],
        };
        let catalog = match SpeculativeCatalog::classify(&model) {
            PackageEligibility::Eligible(c) => c,
            other => panic!("expected eligible catalog, got {other:?}"),
        };
        let mut buffers = extra_buffers_before;
        let push_buf = |buffers: &mut Vec<ember_core::plan::BufferBinding>,
                        name: &str,
                        shape: &[u64],
                        dtype: &str| {
            let width = if dtype == "int64" { 8 } else { 4 };
            buffers.push(ember_core::plan::BufferBinding {
                name: name.to_string(),
                capacity: shape.iter().product::<u64>() * width,
                dtype: dtype.to_string(),
                shape: shape.to_vec(),
                device: None,
                offset: None,
                arena_selector: None,
            });
        };
        for required in REQUIRED_INPUTS.iter() {
            if required.buffer == "request_state_rows" {
                push_buf(&mut buffers, required.buffer, &[4, 8], "int64");
            } else {
                push_buf(&mut buffers, required.buffer, &[4], "int32");
            }
        }
        push_buf(&mut buffers, "page_tables", &[4, 8], "int32");
        push_buf(&mut buffers, "draft_page_tables", &[4, 8], "int32");
        push_buf(&mut buffers, "completion_records", &[2, 4, 24], "int64");
        buffers.extend(extra_buffers_after);

        let plan = LoadPlan {
            reservations: Vec::new(),
            allocations: Vec::new(),
            model_bytes: 0,
            stored_bytes: 0,
            modules: 0,
            kernels: 0,
            graphs: 0,
            concurrency: 4,
            state_pool_bytes: 0,
            scheduler_buffers: 0,
            buffers,
            violations: Vec::new(),
            notes: Vec::new(),
        };
        (model, catalog, plan)
    }

    #[test]
    fn validate_load_plan_preserves_first_match_buffer_semantics() {
        // A trailing narrower duplicate must be ignored because the first entry wins.
        let trailing_bad = ember_core::plan::BufferBinding {
            name: "request_state_rows".into(),
            capacity: 0,
            dtype: "int64".into(),
            shape: vec![4, 0],
            device: None,
            offset: None,
            arena_selector: None,
        };
        let (model, catalog, plan) = make_plan_and_model(Vec::new(), vec![trailing_bad]);
        validate_load_plan(&model, &plan, &catalog).expect("first matching buffer must win");

        // A leading narrower duplicate must fail even when a valid entry follows.
        let leading_bad = ember_core::plan::BufferBinding {
            name: "request_state_rows".into(),
            capacity: 0,
            dtype: "int64".into(),
            shape: vec![4, 0],
            device: None,
            offset: None,
            arena_selector: None,
        };
        let (model, catalog, plan) = make_plan_and_model(vec![leading_bad], Vec::new());
        let err = validate_load_plan(&model, &plan, &catalog)
            .expect_err("leading narrow duplicate must refuse");
        assert!(
            matches!(err, SpecRefusal::CorruptGraph { .. }),
            "unexpected refusal: {err:?}"
        );
    }

    #[test]
    fn validate_load_plan_refuses_missing_input_buffer() {
        let (model, catalog, mut plan) = make_plan_and_model(Vec::new(), Vec::new());
        plan.buffers.retain(|b| b.name != "request_state_rows");
        let err = validate_load_plan(&model, &plan, &catalog)
            .expect_err("missing request_state_rows must refuse");
        assert!(
            matches!(err, SpecRefusal::CorruptGraph { .. }),
            "unexpected refusal: {err:?}"
        );
    }
}
