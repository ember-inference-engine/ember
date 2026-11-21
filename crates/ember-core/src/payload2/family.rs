//! Signed execution facts for transfer of a measured one-lane calibration.
//! Graph bytes contain the catalog indices, not a manifest-level dependency
//! list. An unchanged runnable graph can only use the original function
//! prefix: compare that prefix and its modules, not appended scorer kernels.

use super::*;
use crate::mtp::SpecGraph;

#[derive(Debug, PartialEq, Eq)]
struct FamilyFacts<'a> {
    format_version: u32,
    execution_abi: u32,
    contract_version: u32,
    signer: [u8; 32],
    model_identity: &'a str,
    model_id: &'a str,
    serving_identity: &'a str,
    page_tokens: u64,
    completion_token_capacity: u64,
    speculative_fixed_width: Option<u64>,
    speculative_widths: &'a [u64],
    history_drafts: bool,
    speculative_proposal_source: &'a str,
    speculative_token_capacity: u64,
    tensor_parallel: u32,
    world: usize,
    ranks: Vec<RankFacts<'a>>,
}

#[derive(Debug, PartialEq, Eq)]
struct RankFacts<'a> {
    rank: u32,
    /// The measured ordered prefix, by signed position.
    functions: &'a [Function],
    modules: Vec<ModuleFact<'a>>,
    ladder: Vec<LadderFact<'a>>,
}

#[derive(Debug, PartialEq, Eq)]
struct ModuleFact<'a> {
    name: &'a str,
    cubin: ExecutableFacts<'a>,
    /// Every signed global, including its exact payload slice extent,
    /// descriptor digest and relocation content.
    globals: &'a [ModuleGlobal],
}

/// The signed content of one executable resource: its stored chunk chain and
/// the signed decoded/chunk framing. Resource ids and storage offsets are not
/// content and are excluded.
#[derive(Debug, PartialEq, Eq)]
struct ExecutableFacts<'a> {
    kind: u64,
    stored_nbytes: u64,
    decoded_nbytes: u64,
    chunk_nbytes: u64,
    /// Signed digests of the **stored** compressed chunks, in order, not of
    /// decoded bytes. The decoded length and chunk size frame the chain.
    chunks: &'a [[u8; 32]],
}

#[derive(Debug, PartialEq, Eq)]
struct LadderFact<'a> {
    /// The full signed execution row: name, source, geometry, input bindings
    /// and tuning producers.
    graph: &'a GraphExecution,
    /// The full prepared contract row: inputs, state, draft path, embedding
    /// tables and tuning producers.
    contract: &'a SemanticGraph,
    row_flags: u64,
    executable: ExecutableFacts<'a>,
}

impl Payload2 {
    /// Whether `candidate` serves the same measured one-lane family as this
    /// reference package.
    ///
    /// This package is the measured reference: its full signed function table
    /// supplies the prefix counts. `None` means the reference itself is
    /// incomplete (no competitive batch-one verify ladder, no exact
    /// [`ONE_LANE_CALIBRATED_GRAPH`] on a rank, or an unresolved executable
    /// dependency). `Some(false)` means the candidate is incomplete or differs
    /// in one of the measured facts. `Some(true)` is a carry-over match.
    #[must_use]
    pub fn matches_one_lane_family(&self, candidate: &Payload2) -> Option<bool> {
        let ranks = &self.rank_views;
        let reference = self.one_lane_family_facts(ranks)?;
        Some(candidate.one_lane_family_facts(ranks).as_ref() == Some(&reference))
    }

    fn one_lane_family_facts(&self, reference: &[Payload2RankView]) -> Option<FamilyFacts<'_>> {
        let world = self.rank_views.len();
        if world == 0 || world != reference.len() {
            return None;
        }
        let mut ranks = Vec::with_capacity(world);
        for (index, (view, measured)) in self.rank_views.iter().zip(reference).enumerate() {
            if view.rank as usize != index || view.rank != measured.rank {
                return None;
            }
            let count = measured.body.functions.len();
            let functions = view.body.functions.get(..count)?;
            ranks.push(RankFacts {
                rank: view.rank,
                functions,
                modules: module_facts(view, functions)?,
                ladder: ladder_facts(view, &self.contract)?,
            });
        }
        Some(FamilyFacts {
            format_version: self.format_version,
            execution_abi: self.execution_abi,
            contract_version: self.contract_version,
            signer: self.signer,
            model_identity: &self.model_identity,
            model_id: &self.model_id,
            serving_identity: &self.serving_identity,
            page_tokens: self.page_tokens,
            completion_token_capacity: self.completion_token_capacity,
            speculative_fixed_width: self.speculative_fixed_width,
            speculative_widths: &self.speculative_widths,
            history_drafts: self.history_drafts,
            speculative_proposal_source: &self.speculative_proposal_source,
            speculative_token_capacity: self.speculative_token_capacity,
            tensor_parallel: self.tensor_parallel,
            world,
            ranks,
        })
    }
}

/// Every module reached by the measured function prefix, once, sorted by name.
fn module_facts<'a>(
    view: &'a Payload2RankView,
    functions: &'a [Function],
) -> Option<Vec<ModuleFact<'a>>> {
    let modules: BTreeMap<&str, &Module> = view
        .body
        .modules
        .iter()
        .map(|module| (module.name.as_str(), module))
        .collect();
    if modules.len() != view.body.modules.len() {
        return None;
    }
    let referenced: BTreeSet<&str> = functions
        .iter()
        .map(|function| function.module.as_str())
        .collect();
    let mut facts = Vec::with_capacity(referenced.len());
    for name in referenced {
        let module = *modules.get(name)?;
        facts.push(ModuleFact {
            name: &module.name,
            cubin: executable_facts(view, module.cubin, 1)?,
            globals: module.globals.as_slice(),
        });
    }
    Some(facts)
}

/// The signed batch-one verify ladder of one rank, sorted by graph name.
///
/// Only speculative one-request graphs that actually draft are selected, so an
/// unrelated scorer graph or function cannot change the family. The exact
/// [`ONE_LANE_CALIBRATED_GRAPH`] must be present; a ladder without it has a
/// different one-lane price and no measurable family.
fn ladder_facts<'a>(
    view: &'a Payload2RankView,
    contract: &'a SemanticContract,
) -> Option<Vec<LadderFact<'a>>> {
    let execution = view.body.execution.as_ref()?;
    let rows: BTreeMap<&str, &Graph> = view
        .body
        .graphs
        .iter()
        .map(|graph| (graph.name.as_str(), graph))
        .collect();
    let contracts: BTreeMap<&str, &SemanticGraph> = contract
        .graphs
        .iter()
        .map(|graph| (graph.name.as_str(), graph))
        .collect();
    if rows.len() != view.body.graphs.len() || contracts.len() != contract.graphs.len() {
        return None;
    }

    let mut selected: Vec<&GraphExecution> = Vec::new();
    let mut names = BTreeSet::new();
    for graph in &execution.graphs {
        if graph.batch_capacity != 1 {
            continue;
        }
        let Some(extents) = SpecGraph::from_name(&graph.name) else {
            continue;
        };
        if extents.batch != 1
            || extents.drafts == 0
            || !(graph.kind == "speculative" || crate::mtp::is_speculative_name(&graph.name))
        {
            continue;
        }
        if !names.insert(graph.name.as_str()) {
            return None;
        }
        selected.push(graph);
    }
    if !names.contains(ONE_LANE_CALIBRATED_GRAPH) {
        return None;
    }
    selected.sort_by(|left, right| left.name.as_bytes().cmp(right.name.as_bytes()));

    let mut facts = Vec::with_capacity(selected.len());
    for graph in selected {
        let row = *rows.get(graph.name.as_str())?;
        let semantic = *contracts.get(graph.name.as_str())?;
        // This calibration doesn't identify the executable of a tuning producer.
        if !semantic.tuned_bindings.is_empty() || !graph.tuned_bindings.is_empty() {
            return None;
        }
        facts.push(LadderFact {
            graph,
            contract: semantic,
            row_flags: row.flags,
            executable: executable_facts(view, row.resource, 2)?,
        });
    }
    Some(facts)
}

/// Compare the signed content of one executable resource. `kind` selects the
/// cubin (1) or graph (2) class; a resource id or storage offset is not content.
fn executable_facts<'a>(
    view: &'a Payload2RankView,
    resource_index: u64,
    kind: u64,
) -> Option<ExecutableFacts<'a>> {
    let resource = view.body.resources.get(resource_index as usize)?;
    if resource.kind != kind || resource.decoded_nbytes == 0 || resource.chunk_nbytes == 0 {
        return None;
    }
    if resource.chunk_sha256.is_empty() {
        return None;
    }
    known_slice(&resource.stored, &view.descriptors)?;
    Some(ExecutableFacts {
        kind: resource.kind,
        stored_nbytes: resource.stored.nbytes,
        decoded_nbytes: resource.decoded_nbytes,
        chunk_nbytes: u64::from(resource.chunk_nbytes),
        chunks: resource.chunk_sha256.as_slice(),
    })
}

/// Refuse an unbacked or empty signed slice: a signed descriptor must describe
/// a stored payload that contains the whole span.
fn known_slice(slice: &PayloadSlice, descriptors: &BTreeMap<Vec<u8>, u64>) -> Option<()> {
    let described = descriptors.get(&slice.payload_id)?;
    if *described == 0 || slice.nbytes == 0 {
        return None;
    }
    let end = slice.offset.checked_add(slice.nbytes)?;
    (end <= *described).then_some(())
}
