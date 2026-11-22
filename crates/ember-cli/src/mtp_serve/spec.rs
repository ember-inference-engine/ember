//! Package eligibility, the graph catalogue and ABI validation.
use super::*;

pub(crate) const SPECULATIVE_KIND: u64 = 8;

/// A typed refusal from the speculative package surface.
///
/// Every variant is a boot-time refusal: the server must stop before CUDA work
/// and must not fall back to the dense ladder. The only dense fallback is
/// [`PackageEligibility::NoSpeculativeGraphs`], which is not a refusal. The
/// variants are the M1 validation matrix.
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
/// `draft_bindings` is false for upstream ABI 6's eight-input continuation and
/// packed rounds, which bind no draft page view and no copy rows: DSpark
/// proposals are generated inside the captured program.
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

/// The usable speculative catalog declared by one package.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpeculativeCatalog {
    pub(crate) graphs: Vec<NamedSpecGraph>,
    /// This package's token-mapped Engram rows are host-staged and it exposes
    /// no `engram_<layer>_requests` mailbox. A wide multi-lane packed round
    /// cannot place the draft positions (they are device-generated) and the
    /// pending positions are only a host-known compact layout at width one, so
    /// the planner keeps multi-lane waves on a width-one continuation until the
    /// mailbox handshake exists.
    host_staged_engram: bool,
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

impl SpeculativeCatalog {
    /// Classify the complete `SPECULATIVE` operations this serving slice knows
    /// how to stage. A separate proposal/verification graph is refused rather
    /// than ignored: ABI-4 drafts, verifies, accepts and commits inside one
    /// captured operation, so a package that asks for a
    /// second launch is a different ABI this build cannot execute.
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
        for contract in &model.graphs {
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
                if is_speculative_name(&contract.name) {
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
            let graph = parse_graph_name(&contract.name)?;
            let (device_prefix, draft_bindings) = usable_contract(model, contract)?;
            if graphs
                .iter()
                .any(|g: &NamedSpecGraph| g.name == contract.name)
            {
                return Err(SpecRefusal::DuplicateGraph {
                    graph: contract.name.clone(),
                });
            }
            graphs.push(NamedSpecGraph {
                name: contract.name.clone(),
                graph,
                device_prefix,
                draft_bindings,
                state_rows_per_request: contract.state_rows_per_request,
                draft_cursor_lag: contract.draft_cursor_lag,
            });
        }
        if graphs.is_empty() {
            return Ok(PackageEligibility::NoSpeculativeGraphs);
        }
        graphs.sort_by_key(|g| (g.graph.batch, g.graph.width));
        Ok(PackageEligibility::Eligible(Self {
            graphs,
            host_staged_engram: false,
        }))
    }

    /// Validate the package-level surface that the model contract cannot
    /// answer: execution ABI, signed base identity and vocabulary, declared
    /// widths, the ABI-4 completion table and the optional confidence frame.
    ///
    /// This runs on the package's signed declarations before any CUDA context
    /// exists. `NoSpeculativeGraphs` is returned unchanged so a dense package
    /// keeps its ordinary ladder; every other failure is a refusal.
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
                    .graphs()
                    .iter()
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
                for graph in catalog.graphs() {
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
            .graphs()
            .iter()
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

    /// Record that this package's Engram rows are staged by the host (token
    /// map, no request mailbox). The boot seam sets this from the parsed
    /// catalog; a catalog without one keeps the wide packed graphs eligible.
    #[must_use]
    pub fn with_host_staged_engram(mut self, host_staged: bool) -> Self {
        self.host_staged_engram = host_staged;
        self
    }

    /// Whether this package stages its Engram rows on the host. A wide packed
    /// round is not launchable then; the planner keeps the wave at width one.
    #[must_use]
    pub(crate) fn host_staged_engram(&self) -> bool {
        self.host_staged_engram
    }

    pub fn max_batch(&self) -> usize {
        self.graphs.iter().map(|g| g.graph.batch).max().unwrap_or(1)
    }

    pub fn max_width(&self) -> usize {
        self.graphs.iter().map(|g| g.graph.width).max().unwrap_or(1)
    }

    /// Whether this catalogue is the ABI-6 eight-input family.
    ///
    /// The format — not the declared block width — decides the boot geometry:
    /// a legal ABI-6 catalogue whose graphs all declare one row still lays its
    /// requests out at `1 + slot * 1`, never the dense two-row shape. ABI-4's
    /// fifteen-input operation binds the draft view and answers `false`.
    #[must_use]
    pub fn abi6(&self) -> bool {
        self.graphs.iter().any(|graph| !graph.draft_bindings)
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
        self.graphs
            .iter()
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
    /// Build a catalogue directly from named shapes for CPU tests.
    #[cfg(test)]
    pub(crate) fn for_tests(graphs: Vec<NamedSpecGraph>) -> Self {
        Self {
            graphs,
            host_staged_engram: false,
        }
    }

    /// Captured draft depth: the deepest proposal block any graph performs.
    /// A requested depth above this is a ceiling, never a graph invented at
    /// runtime.
    pub fn max_drafts(&self) -> usize {
        self.graphs
            .iter()
            .map(|g| g.graph.drafts)
            .max()
            .unwrap_or(0)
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
        self.graphs.iter().any(|graph| {
            graph.name.starts_with("packed-speculative") || graph.graph.packed < graph.graph.rows()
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

    /// Plan one round with the reference's measured-cost width choice.
    ///
    /// The candidate set is every captured shape the wave can launch. A
    /// one-lane adaptive round is the reference's width choice: each shape's
    /// rows are priced by the lane's per-depth forecast
    /// ([`AcceptanceProfile`]) and the official `ValueRate` ordering is the
    /// tie-break (`utility.rs:100-118`, `policy.rs:1092-1114`). A shape with
    /// no fresh measurement is explored first, exactly as the reference sorts
    /// zero-duration candidates ahead of measured ones.
    ///
    /// Once measured, the round follows the switch rule
    /// ([`SwitchContext`]): the rung that actually ran after its post-probe
    /// window keeps the cell until a rung **wider than the prior** beats it by
    /// [`RUNG_SWITCH_MARGIN`] over its own
    /// [`ROUND_COST_FULL_SAMPLES`] post-probe rounds, and one round in
    /// [`ROUND_COST_PROBE_PERIOD`] probes the least-sampled wider rung without
    /// a ranking window so retired rungs stay live. With no incumbent — no
    /// qualified leader and no prior rung ([`ROUND_COST_PRIOR_PACKED`] by
    /// default) — the choice is the argmax of the whole fresh window's served
    /// rate
    /// ([`Candidate::better_than_cost`]). A multi-lane wave prices every
    /// captured shape's own cohort mask (`mtp_cohort`, the reference's
    /// `scheduler/rounds.rs:296-436`); the mask's lanes are submitted and the
    /// others are left for the next round.
    ///
    /// Absent a matched one-lane calibration, the default measured path is the
    /// acceptance-adaptive controller ([`crate::mtp_width::WidthController`]): the choice
    /// is the argmax of `(1 + sum P(accepted >= k)) / T(w)` over the launchable
    /// widths, the estimate is the decayed per-depth acceptance the committed
    /// rounds observed, and `T(w)` is the boot's measured round time. The
    /// switch rule above is skipped in that mode; `EMBER_MTP_WIDTH_CONTROLLER=0`
    /// restores it. A set `EMBER_MTP_RUNG_PRIOR` is the A/B control and pins
    /// that rung on either path: the controller never moves a pinned cell.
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
    /// Every TTL read in one decision (`fresh_window`, `median`, `rank_window`)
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
        self.plan_inner_with_prior_priced(lanes, policy, costs, prior_override(), now)
    }

    #[cfg(test)]
    pub(crate) fn plan_inner_with_prior(
        &self,
        lanes: &[ServingLane],
        policy: &VerificationPolicy,
        costs: Option<&RoundCosts>,
        prior_pin: Option<usize>,
    ) -> Result<RoundPlan> {
        self.plan_inner_with_prior_priced(
            lanes,
            policy,
            costs,
            prior_pin,
            std::time::Instant::now(),
        )
        .map(|(plan, _, _)| plan)
    }

    fn plan_inner_with_prior_priced(
        &self,
        lanes: &[ServingLane],
        policy: &VerificationPolicy,
        costs: Option<&RoundCosts>,
        prior_pin: Option<usize>,
        now: std::time::Instant,
    ) -> Result<(RoundPlan, f64, Option<u64>)> {
        policy.validate().map_err(anyhow::Error::new)?;
        if lanes.is_empty() {
            bail!("a speculative wave needs at least one lane");
        }
        let width_one = lanes.iter().any(ServingLane::width_one);
        let live: Vec<usize> = lanes
            .iter()
            .enumerate()
            .filter_map(|(index, lane)| (!lane.lane.is_finished()).then_some(index))
            .collect();
        if live.is_empty() {
            bail!("a speculative wave needs at least one live lane");
        }
        for &index in &live {
            let lane = &lanes[index];
            if !lane.has_legal_transition() {
                bail!(
                    "live lane {index} has no legal transition (budget, context or pending state)"
                );
            }
        }
        // The mask is priced against the boot's measured round table, so it is
        // a serving decision (`plan_with_costs`). The fixed-width compatibility
        // entry point (`plan_with_policy`, no costs) keeps the full-cohort
        // plan its tests pin.
        let masked_cohort = live.len() > 1 && policy.adaptive && !width_one && costs.is_some();
        // A masked cohort may fit a budget smaller than the live count: the
        // mask is what consumes `P`, not every live lane. The unmasked paths
        // still need one pending row per lane.
        if policy.max_verification_tokens != 0
            && policy.max_verification_tokens < live.len()
            && !masked_cohort
        {
            return Err(anyhow::Error::new(PolicyRefusal::BudgetTooSmall {
                budget: policy.max_verification_tokens,
                lanes: live.len(),
            }));
        }
        let max_width = if width_one || policy.draft_tokens == 0 {
            1
        } else {
            policy
                .draft_tokens
                .saturating_add(1)
                .min(MAX_SPECULATIVE_WIDTH)
        };

        // The reference's per-round cohort mask (ported in `mtp_cohort`):
        // every captured shape prices its own mask of up to `shape.batch`
        // lanes, and the lanes outside the mask are not submitted this round
        // (`scheduler/rounds.rs:296-436`, `utility.rs:123-144`). A mask of one
        // is still a packed round for that lane; the one-lane path below keeps
        // the measured width chooser.
        if masked_cohort {
            let Some(priced) = self.plan_cohort(lanes, &live, policy, costs, now) else {
                return Err(anyhow::Error::new(PolicyRefusal::NoCapturedGraph {
                    lanes: lanes.len(),
                    live: live.len(),
                    drafts: policy.draft_tokens,
                    budget: policy.max_verification_tokens,
                }));
            };
            return Ok(priced);
        }

        // Flare's `prune_padding` rule: a captured shape wider than the cohort
        // is padding, and a smaller captured batch that already fits the cohort
        // makes it strictly worse. `graphs` is sorted by batch, so the first
        // batch that yields a candidate is the narrowest one that can run; every
        // later, wider batch is a padded shape and must not be selected. Running
        // a padded speculative capture is not a capacity win: on the real DSV41
        // package `packed-speculative4x8` with two lanes tripped a device-side
        // scatter index assert (`CUDA_ERROR_ASSERT`), while the exact
        // `packed-speculative2x8` ran.
        let measured_width_choice =
            costs.is_some() && policy.adaptive && live.len() == 1 && !width_one;
        // Whether this wave can launch `named` at all. A shape that fails here
        // is not a candidate, so it cannot be the incumbent either.
        let can_launch = |named: &NamedSpecGraph| {
            named.graph.batch >= lanes.len()
                && (if width_one {
                    named.graph.width == 1
                } else {
                    named.graph.width <= max_width
                })
                // The host can place a pending Engram row only when the packed
                // order is one position per lane (width one) or there is one
                // lane. A wide multi-lane packed round's draft positions are
                // generated inside the captured program; without the
                // reference's `engram_<layer>_requests` mailbox they cannot be
                // staged, so keep the cohort on the width-one continuation.
                && !(self.host_staged_engram && live.len() > 1 && named.graph.width > 1)
                && (policy.max_verification_tokens == 0
                    || named.graph.packed <= policy.max_verification_tokens)
                && named.graph.packed >= live.len()
        };
        // Feasible emitted extent, including the pending position. The paid
        // graph can be wider at a request or context boundary.
        let rung_width = |named: &NamedSpecGraph| -> usize {
            mtp::lane_ceiling(&lanes[live[0]].lane, &lanes[live[0]].limits, &named.graph)
                .min(policy.draft_tokens.saturating_add(1))
                .min(named.graph.width)
                .min(named.graph.packed.max(1))
        };
        let controlled = measured_width_choice && costs.is_some_and(RoundCosts::width_controller);
        // Prefer the matched client-rate calibration to a prediction from the
        // depths the current chooser offered. An explicit A/B pin wins; an
        // infeasible calibration leaves the ordinary controller in charge.
        let calibration = costs
            .filter(|_| controlled && policy.draft_tokens == 7)
            .and_then(|c| c.calibrated_one_lane);
        let pinned = prior_pin.or(calibration.map(usize::from)).and_then(|p| {
            self.graphs.iter().find(|named| {
                is_prior_rung_at(&named.graph, p)
                    && (prior_pin.is_some()
                        || named.name == ember_core::payload2::ONE_LANE_CALIBRATED_GRAPH)
                    && can_launch(named)
            })
        });
        let controller = if controlled && prior_pin.is_none() && pinned.is_none() {
            let costs = costs.expect("the measured width choice prices a cost table");
            let mut extents = [0; crate::mtp_width::MAX_WIDTH + 1];
            for named in self
                .graphs
                .iter()
                .filter(|g| g.graph.batch == 1 && can_launch(g))
            {
                let p = named.graph.packed;
                let extent = rung_width(named);
                if extent > 1 && p < extents.len() {
                    extents[p] = extents[p].max(extent);
                }
            }
            let fresh = lanes[live[0]].lane.generated <= 1;
            Some((
                costs.width_estimate().choose_extents(&extents, fresh),
                costs,
                extents,
            ))
        } else {
            None
        };
        let forced_width = controller
            .as_ref()
            .and_then(|(choice, _, extents)| choice.map(|c| (c.width, extents[c.width])));
        let forced_name = pinned.map(|named| named.name.as_str());
        // The one-lane switch decision's incumbent. The
        // leader is the rung that actually ran after it had a full post-probe
        // window; until one qualifies, the prior rung holds the cell
        // (`tokens3` by default, `EMBER_MTP_RUNG_PRIOR` when set), so the arm
        // is not decided by whichever rung the sweep's three-round draw priced
        // high. With neither, there is no incumbent and the chooser keeps its
        // old argmax.
        let switch = if measured_width_choice && forced_width.is_none() && forced_name.is_none() {
            let costs = costs.expect("the measured width choice prices a cost table");
            let prior = self
                .graphs
                .iter()
                .find(|named| is_prior_rung(&named.graph))
                .map(|named| named.name.as_str());
            let leader = costs.leader.as_deref().filter(|name| {
                costs
                    .fresh_window_at(now, name)
                    .is_some_and(|window| window.samples >= ROUND_COST_MIN_SAMPLES)
            });
            leader
                .or(prior)
                .filter(|name| {
                    self.graphs
                        .iter()
                        .any(|named| named.name == *name && can_launch(named))
                })
                .map(|incumbent| {
                    let rank = costs.rank_window_at(now, incumbent);
                    // Only a rung wider than the prior displaces it: `tokens2`
                    // and the width-one continuation are not challengers. The
                    // probe target is the wider rung without a ranking window
                    // that has the fewest samples, tie-broken by the higher
                    // whole-window rate, so probes spread over the ladder and
                    // keep a retired rung's evidence current instead of
                    // filling one challenger's window. With the default prior
                    // that is ~13 probes in the 231-round `ab` cell over the
                    // five wider rungs (`tokens4`-`tokens8`): no rung reaches
                    // its eight post-probe rounds, so the prior keeps the cell,
                    // the C1 cost is ~1 %, and the rule still adapts in a
                    // longer cell.
                    let probe_target = self
                        .graphs
                        .iter()
                        .filter(|named| {
                            named.name != incumbent
                                && can_launch(named)
                                && named.graph.width > 1
                                && named.graph.packed > prior_packed()
                                && costs.rank_window_at(now, &named.name).is_none()
                        })
                        .min_by(|left, right| {
                            let window =
                                |named: &NamedSpecGraph| costs.fresh_window_at(now, &named.name);
                            window(left)
                                .map_or(0, |window| window.samples)
                                .cmp(&window(right).map_or(0, |window| window.samples))
                                .then_with(|| {
                                    window(right).map_or(0.0, |window| window.rate()).total_cmp(
                                        &window(left).map_or(0.0, |window| window.rate()),
                                    )
                                })
                        })
                        .map(|named| named.name.clone());
                    SwitchContext {
                        incumbent: incumbent.to_string(),
                        incumbent_rate: rank.map_or(0.0, |window| window.rate()),
                        incumbent_rankable: rank.is_some(),
                        probe_due: costs.rounds != 0
                            && costs.rounds.is_multiple_of(ROUND_COST_PROBE_PERIOD),
                        probe_target,
                    }
                })
        } else {
            None
        };
        let mut best: Option<Candidate> = None;
        let mut narrowest_batch: Option<usize> = None;
        for named in &self.graphs {
            if !can_launch(named) {
                continue;
            }
            if forced_width.is_some_and(|(p, extent)| {
                named.graph.batch != 1 || named.graph.packed != p || rung_width(named) != extent
            }) {
                continue;
            }
            if forced_name.is_some_and(|name| named.name != name) {
                continue;
            }
            // One lane on a measured-cost plan is the case the reference's
            // width choice owns: price every captured shape by its own fresh
            // window — the rounds it served and their wall time — and the
            // lane's per-depth forecast. Two or more lanes took the cohort
            // mask path above. A shape below
            // `ROUND_COST_MIN_SAMPLES` fresh rounds stays an exploration
            // candidate (`duration = None`, `rate = None`), so one cold or
            // noisy round never prices it; its post-probe ranking window
            // (`rank_rate`) is `None` until `ROUND_COST_RANK_SAMPLES`.
            let prepared = if let (Some(costs), true) = (costs, measured_width_choice) {
                let (lengths, value) = cost_width(named, &lanes[live[0]], policy)?;
                let window = costs.fresh_window_at(now, &named.name);
                let samples = window.map_or(0, |window| window.samples);
                let measured = window.filter(|_| samples >= ROUND_COST_MIN_SAMPLES);
                let duration = measured.and_then(|_| costs.median_at(now, &named.name));
                let rate = measured.map(|window| window.rate());
                let rank_rate = costs
                    .rank_window_at(now, &named.name)
                    .map(|window| window.rate());
                (lengths, value, duration, samples, rate, rank_rate)
            } else {
                let prepared = if width_one {
                    fixed_lengths(named, lanes, policy)?
                } else if policy.adaptive {
                    adaptive_lengths(named, lanes, policy)?
                } else {
                    fixed_lengths(named, lanes, policy)?
                };
                let Some((lengths, value)) = prepared else {
                    continue;
                };
                (lengths, value, None, 0, None, None)
            };
            let (lengths, value, duration, samples, rate, rank_rate) = prepared;
            if best.is_some() && batch_is_padded(named.graph.batch, narrowest_batch) {
                break;
            }
            if best.is_none() {
                narrowest_batch = Some(named.graph.batch);
            }
            let mut candidate = Candidate {
                plan: RoundPlan {
                    named: named.clone(),
                    lengths,
                    submitted: live.clone(),
                    total_rows: 0,
                },
                value,
                cost: (live.len() + named.graph.packed) as f32,
                width: named.graph.width,
                packed: named.graph.packed,
                device_prefix: named.device_prefix,
                name: named.name.clone(),
                duration,
                samples,
                rate,
                rank_rate,
                class: 0,
            };
            candidate.class = switch
                .as_ref()
                .map_or(0, |switch| candidate.switch_class(switch));
            let better = if switch.is_some() {
                best.as_ref()
                    .is_none_or(|current| candidate.outranks_switch(current))
            } else if measured_width_choice {
                best.as_ref()
                    .is_none_or(|current| candidate.better_than_cost(current))
            } else {
                best.as_ref().is_none_or(|current| {
                    candidate.better_than(current, policy.adaptive, width_one)
                })
            };
            if better {
                best = Some(candidate);
            }
        }
        let Some(mut candidate) = best else {
            return Err(anyhow::Error::new(PolicyRefusal::NoCapturedGraph {
                lanes: lanes.len(),
                live: live.len(),
                drafts: policy.draft_tokens,
                budget: policy.max_verification_tokens,
            }));
        };
        if let Some((Some(choice), costs, _)) = controller.as_ref() {
            if width_trace_enabled() {
                emit_width_trace(width_trace_line(
                    &candidate.plan.named.name,
                    choice,
                    costs.width_estimate(),
                ));
            }
        }
        candidate.plan.total_rows = candidate
            .plan
            .lengths
            .iter()
            .flatten()
            .copied()
            .sum::<usize>();
        Ok((candidate.plan, candidate.value, candidate.duration))
    }

    /// Price every captured shape's own cohort mask and keep the best.
    ///
    /// This is the reference's `packed_round_candidates` / `select_plan`
    /// pair (`scheduler/rounds.rs:296-436`, `scheduler/policy.rs:1087-1145`):
    /// for each shape, `best_cohort` keeps up to `shape.batch` lanes by their
    /// own expected yield, the packed rows are allocated inside that mask, and
    /// the shape is priced by expected tokens per measured millisecond. A shape
    /// below [`ROUND_COST_MIN_SAMPLES`] fresh rounds is the reference's
    /// optimistic exploration candidate. `submitted` is the mask; a lane
    /// outside it keeps its sidecar and the next round may choose it.
    fn plan_cohort(
        &self,
        lanes: &[ServingLane],
        live: &[usize],
        policy: &VerificationPolicy,
        costs: Option<&RoundCosts>,
        now: std::time::Instant,
    ) -> Option<(RoundPlan, f64, Option<u64>)> {
        let max_width = policy
            .draft_tokens
            .saturating_add(1)
            .min(MAX_SPECULATIVE_WIDTH);
        let mut best: Option<(RoundPlan, f64, Option<u64>, ValueRate, usize, usize, String)> = None;
        // A shape narrower than the lanes at the wait bound could not hold
        // them all; the next round would force the same set again.
        let forced = live
            .iter()
            .filter(|&&index| lanes[index].skipped >= crate::mtp_cohort::MAX_COHORT_SKIP_ROUNDS)
            .count();
        // `prune_padding`: a captured batch wider than the live cohort is
        // padding once a narrower batch can hold it. gb202's 4-row graph with
        // two lanes tripped the device scatter index; the exact 2-row ran.
        let mut narrowest_live_batch: Option<usize> = None;
        for named in &self.graphs {
            let graph = &named.graph;
            // A width-one shape verifies no draft, so it is not a packed mask
            // candidate. The reference still runs it as a speculative round
            // that absorbs the MTP feedback (`policy.rs:280-289`); Ember runs
            // it as its own boundary (`serve::LegacyKind::WidthOne`).
            // The host-staged Engram gate is the same rule as `can_launch`: a
            // wide multi-lane packed round's draft positions are device-owned,
            // and the host cannot place their rows.
            if narrowest_live_batch.is_some_and(|narrowest| graph.batch > narrowest) {
                break;
            }
            if graph.width <= 1
                || graph.drafts == 0
                || graph.width > max_width
                || graph.batch == 0
                || graph.batch < forced
                || self.host_staged_engram
                || (policy.max_verification_tokens != 0
                    && graph.packed > policy.max_verification_tokens)
            {
                continue;
            }
            if narrowest_live_batch.is_none() && graph.batch >= live.len() {
                narrowest_live_batch = Some(graph.batch);
            }
            // A device-prefix graph prices the confidence forecast; a
            // host-allocated graph prices accepted survival
            // (`rounds.rs:133-139`).
            let curves: Vec<Vec<f64>> = live
                .iter()
                .map(|&index| {
                    if named.device_prefix {
                        lanes[index].forecast.curve()
                    } else {
                        lanes[index].survival.curve()
                    }
                })
                .collect();
            let inputs: Vec<crate::mtp_cohort::LaneInput<'_>> = live
                .iter()
                .enumerate()
                .map(|(position, &index)| {
                    let lane = &lanes[index];
                    let ceiling = mtp::lane_ceiling(&lane.lane, &lane.limits, graph)
                        .min(policy.draft_tokens.saturating_add(1))
                        .min(graph.width)
                        .min(graph.packed.max(1));
                    crate::mtp_cohort::LaneInput {
                        position,
                        ceiling,
                        survival: curves[position].as_slice(),
                        skipped: lane.skipped,
                    }
                })
                .collect();
            let shape = crate::mtp_cohort::ShapeInput {
                batch: graph.batch,
                width: graph.width,
                packed: graph.packed,
                device_prefix: named.device_prefix,
                // The one-lane path's three-sample gate: below it a shape is
                // still the exploration candidate, so one cold round never
                // prices it. The median is the nine-round cost ring.
                duration_us: costs.and_then(|costs| {
                    costs
                        .fresh_window_at(now, &named.name)
                        .filter(|window| window.samples >= ROUND_COST_MIN_SAMPLES)
                        .and_then(|_| costs.median_at(now, &named.name))
                }),
            };
            let Some(choice) = crate::mtp_cohort::choose(
                &shape,
                &inputs,
                f64::from(policy.alpha),
                OUTPUT_TOKEN_VALUE,
                DECODE_AGE_PRICE,
            ) else {
                continue;
            };
            let mut lengths = vec![None; lanes.len()];
            let mut submitted = Vec::with_capacity(choice.mask.count_ones() as usize);
            let mut total_rows = 0usize;
            for (position, &index) in live.iter().enumerate() {
                let length = choice.lengths[position];
                if length > 0 {
                    lengths[index] = Some(length);
                    submitted.push(index);
                    total_rows += length;
                }
            }
            if submitted.is_empty() {
                continue;
            }
            let plan = RoundPlan {
                named: named.clone(),
                lengths,
                submitted,
                total_rows,
            };
            let mask_size = choice.mask.count_ones() as usize;
            let better =
                best.as_ref()
                    .is_none_or(|(_, _, _, rate, other_mask, other_batch, name)| {
                        let ordering = choice.rate.compare(*rate);
                        ordering.is_gt()
                            || (ordering.is_eq()
                                && (mask_size > *other_mask
                                    || (mask_size == *other_mask
                                        && (graph.batch < *other_batch
                                            || (graph.batch == *other_batch
                                                && named.name < *name)))))
                    });
            if better {
                best = Some((
                    plan,
                    choice.expected_tokens,
                    shape.duration_us,
                    choice.rate,
                    mask_size,
                    graph.batch,
                    named.name.clone(),
                ));
            }
        }
        best.map(|(plan, expected, duration, _, _, _, _)| (plan, expected, duration))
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
            if !(1..=8).contains(&width) {
                return Err(SpecRefusal::WrongWidth {
                    graph: name.to_string(),
                    width,
                    declared: Vec::new(),
                    detail: "ABI-5 verification width is 1..=8".to_string(),
                });
            }
        }
    }
    SpecGraph::from_name(name).ok_or_else(|| SpecRefusal::CorruptGraph {
        graph: name.to_string(),
        detail: "a SPECULATIVE graph must be named speculative{B}x{W}[p{P}] or \
                 packed-speculative{B}x{W}-drafts{D}-tokens{P} with B >= 1, W in 1..=8, \
                 D <= W and B <= P <= B * W"
            .to_string(),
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
    // Two shapes are complete on their own:
    //
    // * fifteen inputs — ABI-4's complete operation binds target + draft page
    //   views and the six copy rows, because the host may stage drafts;
    // * eight inputs — upstream ABI-6's continuation (`speculative{B}x1`) and
    //   packed DSpark round bind one target view and exactly one length row.
    //   DSpark proposals and their confidence live inside the captured program,
    //   so there is no draft view and no copy row to stage.
    //
    // Anything between them is a truncated operation, not a third ABI: a
    // fourteen-input graph with every non-draft binding is the ABI-4 operation
    // missing its draft view (`MissingDraft`), and every other count is corrupt.
    let draft_bindings = match contract.inputs.len() {
        8 => {
            // Upstream ABI 6's packed rounds declare eight state rows per
            // request; its width-one continuations declare one. Flare accepts
            // the format's 1..=8 block and stages every ABI-6 graph with the
            // catalogue-wide maximum, so the declaration is checked against
            // that range rather than ABI-4's exact one.
            if !(1..=8).contains(&contract.state_rows_per_request) {
                return Err(SpecRefusal::CorruptGraph {
                    graph: contract.name.clone(),
                    detail: format!(
                        "declares {} state row(s) per request; the ABI-6 speculative family is \
                         1..=8",
                        contract.state_rows_per_request
                    ),
                });
            }
            if has_draft_view {
                return Err(SpecRefusal::CorruptGraph {
                    graph: contract.name.clone(),
                    detail: "the eight-input ABI-6 round binds a draft page view; it declares \
                             only the target view and lets the captured program own proposals"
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
                        "binds {} page table view(s); the eight-input ABI-6 round binds exactly \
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
                        "the eight-input ABI-6 round binds page table {:?}; the target view is \
                         \"page_tables\"",
                        page.name
                    ),
                });
            }
            require_page_view(model, contract, page)?;
            false
        }
        complete if complete == REQUIRED_INPUTS.len() => {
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
        }
        declared => {
            // A fourteen-input ABI-4 graph that carries every non-draft binding
            // is the complete operation missing only its draft view; name that
            // refusal. Any other count is a truncated/foreign operation, not a
            // missing draft.
            if declared == REQUIRED_INPUTS.len() - 1 && !has_draft_view {
                return Err(SpecRefusal::MissingDraft {
                    graph: contract.name.clone(),
                    detail: "the operation binds no draft page view".to_string(),
                });
            }
            return Err(SpecRefusal::CorruptGraph {
                graph: contract.name.clone(),
                detail: format!(
                    "declares {declared} input(s); the complete ABI-4 operation declares {} and \
                     the upstream ABI-6 continuation declares 8",
                    REQUIRED_INPUTS.len()
                ),
            });
        }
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
/// the length row must have the right dtype/capacity. It is not required to
/// carry the ABI-4 draft view or copy rows when the catalog is the upstream
/// ABI-6 eight-input shape: those buffers are never staged by these graphs.
/// Otherwise the first launch after prefill would fail with "cannot be staged"
/// after GPU work, and a missing buffer would only be discovered per request.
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
    for named in catalog.graphs() {
        let contract = model
            .graphs
            .iter()
            .find(|contract| contract.name == named.name)
            .ok_or_else(|| SpecRefusal::CorruptGraph {
                graph: "load plan".to_string(),
                detail: format!("the catalog names {} but the model does not", named.name),
            })?;
        for input in &contract.inputs {
            if !plan.buffers.iter().any(|buffer| buffer.name == input.name) {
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
        let Some(state) = plan
            .buffers
            .iter()
            .find(|buffer| buffer.name == "request_state_rows")
        else {
            return Err(SpecRefusal::CorruptGraph {
                graph: "load plan".to_string(),
                detail: "the state-row block has no declared buffer".to_string(),
            });
        };
        let width = state.shape.iter().skip(1).product::<u64>();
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
    }
    for graph in catalog.graphs() {
        let (buffer_name, dtype) = if graph.device_prefix {
            (
                ember_core::contract::SPECULATIVE_PREFIX_LIMIT_BUFFER,
                "int32",
            )
        } else {
            ("query_lengths", "int32")
        };
        let Some(buffer) = plan
            .buffers
            .iter()
            .find(|buffer| buffer.name == buffer_name)
        else {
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
        if !(1..=8).contains(width) {
            return Err(SpecRefusal::WrongWidth {
                graph: "speculative*".to_string(),
                width: *width as usize,
                declared: declared.to_vec(),
                detail: "a declared width is outside ABI-4's 1..=8".to_string(),
            });
        }
    }
    for graph in catalog.graphs() {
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
/// row from `Execution.completion_token_capacity`: `16 + T` words for
/// `T` in `1..=8`. `capacity` is that declaration, or 8 for the implicit
/// layouts; a row that does not match it is refused by name rather than read
/// at the wrong stride. Kept separate from the `anyhow` wrapper so boot
/// validation can name the matrix row.
pub(crate) fn completion_layout(
    plan: &LoadPlan,
    capacity: u64,
) -> std::result::Result<RecordLayout, SpecRefusal> {
    if !(1..=8).contains(&capacity) {
        return Err(SpecRefusal::UnsupportedAbi {
            detail: format!(
                "completion_token_capacity is {capacity}; a completion row is 16 + T words \
                 for T in 1..=8"
            ),
        });
    }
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
    let expected = 16 + capacity as usize;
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
        .graphs()
        .iter()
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
/// own row width. The capacity is read back from the shape here because this
/// after-verification gate only has the mapped plan; the signed declaration
/// was already checked by `validate_package`.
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
        .token_capacity()
        .ok_or_else(|| anyhow::anyhow!("completion_records has no token slot"))?;
    completion_layout(plan, capacity as u64).map_err(anyhow::Error::msg)
}
