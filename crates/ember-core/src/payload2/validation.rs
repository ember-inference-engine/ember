//! Ember's own rank-schema and Engram validation rules.
//!
//! The payload-2 wire reader only decodes signed bodies. This module states the
//! invariants those bodies must satisfy before the loader maps a page, builds a
//! schedule or stages a hash plane. The three rank entry points (signed-body
//! parse, rank 0 under its package scope, and a non-selected rank under its own
//! scope) share one rule walk; only the authority that authorises a payload use
//! and the error wording differ.

use super::parse::{validate_engram_buffer, EngramSpanSet};
use super::schema::{engram_encoding_geometry, packed_tokens};
use super::validate::{
    allocation_extent, validate_execution_shape, validate_head_partitions,
    validate_prepared_catalog, validate_tuning,
};
use super::*;

/// Which rank's signed schema is being walked, and how its payload uses are
/// authorised.
enum RankAuthority<'a> {
    /// The parse-time `RankBody` check: no descriptor scope exists yet.
    Parse,
    /// Rank 0 of the authenticated package: package + selected-rank descriptors.
    RankZero,
    /// A non-selected rank: its own descriptor scope and planned steps.
    View(&'a Payload2RankView),
}

impl RankAuthority<'_> {
    fn wording(&self) -> RankWording {
        match self {
            RankAuthority::Parse => RankWording::Parse,
            RankAuthority::RankZero => RankWording::RankZero,
            RankAuthority::View(view) => RankWording::View(view.rank),
        }
    }
}

/// The exact refusal text each entry point has always produced. The invariant
/// is shared; the attribution is part of the product, so it stays explicit.
enum RankWording {
    Parse,
    RankZero,
    View(u32),
}

impl RankWording {
    fn prefix(&self) -> String {
        match self {
            RankWording::View(rank) => format!("rank {rank} "),
            _ => String::new(),
        }
    }

    fn no_allocations(&self) -> String {
        format!("{}has no allocations", self.prefix())
    }
    fn no_graphs(&self) -> String {
        format!("{}has no graphs", self.prefix())
    }
    fn no_graphs_or_allocations(&self) -> String {
        "rank has no graphs or allocations".into()
    }
    fn allocation_name(&self) -> String {
        match self {
            RankWording::Parse => "allocation names must be nonempty and unique".into(),
            RankWording::RankZero => "allocation has an empty name".into(),
            RankWording::View(rank) => format!("rank {rank} has an allocation with an empty name"),
        }
    }
    fn duplicate_allocation(&self, name: &str) -> String {
        match self {
            RankWording::Parse => "allocation names must be nonempty and unique".into(),
            RankWording::RankZero => format!("duplicate allocation name {name:?}"),
            RankWording::View(rank) => format!("rank {rank} repeats allocation name {name:?}"),
        }
    }
    fn allocation_alignment(&self, allocation: &Allocation) -> String {
        match self {
            RankWording::Parse => format!(
                "allocation {} alignment {} is not a power of two",
                allocation.name, allocation.alignment
            ),
            _ => format!(
                "{}allocation {} alignment {} is not a power of two",
                self.prefix(),
                allocation.name,
                allocation.alignment
            ),
        }
    }
    fn no_extent(&self, allocation: &Allocation) -> String {
        format!(
            "{}allocation {} has no extent",
            self.prefix(),
            allocation.name
        )
    }
    fn unaligned_address(&self, allocation: &Allocation, address: u64) -> String {
        match self {
            RankWording::Parse => format!(
                "allocation {} address {address:#x} is not aligned to {}",
                allocation.name, allocation.alignment
            ),
            RankWording::RankZero => format!(
                "allocation {} address {address:#x} is unaligned for its {} B alignment",
                allocation.name, allocation.alignment
            ),
            RankWording::View(rank) => format!(
                "rank {rank} allocation {} address {address:#x} is unaligned for its {} B alignment",
                allocation.name, allocation.alignment
            ),
        }
    }
    fn mapped_host_pages(&self, allocation: &Allocation) -> String {
        format!(
            "allocation {} mapped-host span must cover complete pages",
            allocation.name
        )
    }
    fn missing_address(&self, allocation: &Allocation) -> String {
        match (self, allocation.memory) {
            (RankWording::Parse, _) => format!(
                "allocation {} has no recorded address for its memory kind",
                allocation.name
            ),
            (_, Memory::MappedHost) => format!(
                "{}mapped host allocation {} has no address",
                self.prefix(),
                allocation.name
            ),
            _ => format!(
                "{}peer allocation {} has no address",
                self.prefix(),
                allocation.name
            ),
        }
    }
    fn initializer_unknown_allocation(&self, init: &Initializer) -> String {
        format!(
            "{}initializer names allocation {:?} which the rank does not declare",
            self.prefix(),
            init.allocation
        )
    }
    fn initializer_role(&self, init: &Initializer) -> String {
        format!(
            "initializer in {:?} uses unknown payload role {} (weights, tuned weights or \
             initial state)",
            init.allocation, init.source.role
        )
    }
    fn initializer_overflow(&self, init: &Initializer) -> String {
        match self {
            RankWording::Parse => {
                format!(
                    "initializer in {:?} destination overflows u64",
                    init.allocation
                )
            }
            RankWording::RankZero => "initializer destination overflow".into(),
            RankWording::View(rank) => {
                format!("rank {rank} initializer destination overflows u64")
            }
        }
    }
    fn initializer_outside(&self, init: &Initializer, end: u64, extent: u64) -> String {
        match self {
            RankWording::Parse => format!(
                "initializer in {:?} ends at {end} B, outside its {extent} B allocation",
                init.allocation
            ),
            _ => format!(
                "{}initializer for allocation {} at {} (+{} B) is outside the {extent} B extent",
                self.prefix(),
                init.allocation,
                init.destination_offset,
                init.source.slice.nbytes
            ),
        }
    }
    fn initializer_overlap(&self, name: &str) -> String {
        match self {
            RankWording::Parse => format!("initializers for {name} overlap"),
            RankWording::RankZero => format!("initializers for allocation {name} overlap"),
            RankWording::View(rank) => {
                format!("rank {rank} initializers for allocation {name} overlap")
            }
        }
    }
    fn resource_id(&self, index: usize, resource: &Resource) -> String {
        match self {
            RankWording::Parse => "executable resource ids must be nonzero and unique".into(),
            RankWording::RankZero if resource.resource_id == 0 => {
                format!("executable resource {index} has no assigned id")
            }
            RankWording::RankZero => {
                format!("duplicate executable resource id {}", resource.resource_id)
            }
            RankWording::View(rank) => {
                format!("rank {rank} executable resource {index} has no id or repeats one")
            }
        }
    }
    fn resource_kind(&self, resource: &Resource) -> String {
        format!(
            "{}executable resource {} declares unknown kind {}",
            self.prefix(),
            resource.resource_id,
            resource.kind
        )
    }
    fn resource_length(&self, resource: &Resource) -> String {
        format!(
            "{}executable resource {} declares an invalid stored/decoded length",
            self.prefix(),
            resource.resource_id
        )
    }
    fn resource_chunk(&self, resource: &Resource) -> String {
        format!(
            "{}executable resource {} uses chunk size {} (this reader requires {MAX_CHUNK})",
            self.prefix(),
            resource.resource_id,
            resource.chunk_nbytes
        )
    }
    fn resource_chunks(&self, resource: &Resource, chunks: u64) -> String {
        format!(
            "{}executable resource {} commits to {} chunk(s) but stores {chunks}",
            self.prefix(),
            resource.resource_id,
            resource.chunk_sha256.len()
        )
    }
    fn module_name(&self, module: &Module) -> String {
        match self {
            RankWording::Parse => "module names must be nonempty and unique".into(),
            RankWording::RankZero => {
                format!("invalid or duplicate module name {:?}", module.name)
            }
            RankWording::View(rank) => format!(
                "rank {rank} has an invalid or duplicate module name {:?}",
                module.name
            ),
        }
    }
    fn module_missing_resource(&self, module: &Module, rank: &Rank) -> String {
        format!(
            "{}module {} names resource {} but the rank has {}",
            self.prefix(),
            module.name,
            module.cubin,
            rank.resources.len()
        )
    }
    fn module_cubin(&self, module: &Module) -> String {
        match self {
            RankWording::Parse => format!(
                "module {} cubin reference {} is not a cubin resource",
                module.name, module.cubin
            ),
            _ => format!(
                "{}module {} cubin reference is not a cubin resource",
                self.prefix(),
                module.name
            ),
        }
    }
    fn global_symbol(&self, module: &Module, global: &ModuleGlobal) -> String {
        match self {
            RankWording::Parse => format!(
                "module {} global symbols must be nonempty and unique",
                module.name
            ),
            RankWording::RankZero => format!(
                "invalid or duplicate module global symbol {:?}",
                global.symbol
            ),
            RankWording::View(rank) => format!(
                "rank {rank} module {} has an invalid or duplicate global symbol {:?}",
                module.name, global.symbol
            ),
        }
    }
    fn global_role(&self, module: &Module, global: &ModuleGlobal) -> String {
        format!(
            "module {} global {:?} must use the initial-state role",
            module.name, global.symbol
        )
    }
    fn global_length(&self, module: &Module, global: &ModuleGlobal) -> String {
        format!(
            "{}module {} global {:?} declares {} B but its payload slice carries {} B",
            self.prefix(),
            module.name,
            global.symbol,
            global.nbytes,
            global.contents.slice.nbytes
        )
    }
    fn global_relocation(&self, module: &Module, global: &ModuleGlobal, message: &str) -> String {
        format!(
            "{}module {} global {:?} relocation: {message}",
            self.prefix(),
            module.name,
            global.symbol
        )
    }
    fn function_module(&self, function: &Function) -> String {
        match self {
            RankWording::Parse => format!(
                "function {:?} names an absent module {:?}",
                function.symbol, function.module
            ),
            _ => format!(
                "{}function {:?} names absent module {:?}",
                self.prefix(),
                function.symbol,
                function.module
            ),
        }
    }
    fn function_symbol(&self, function: &Function) -> String {
        match self {
            RankWording::Parse => format!(
                "function {:?} has an invalid symbol or too many parameters",
                function.symbol
            ),
            RankWording::RankZero => "function has an empty symbol".into(),
            RankWording::View(rank) => {
                format!("rank {rank} has a function with an empty symbol")
            }
        }
    }
    fn graph_name(&self, graph: &Graph) -> String {
        match self {
            RankWording::Parse => "graph names must be nonempty and unique".into(),
            RankWording::RankZero => {
                format!("invalid or duplicate graph name {:?}", graph.name)
            }
            RankWording::View(rank) => format!(
                "rank {rank} has an invalid or duplicate graph name {:?}",
                graph.name
            ),
        }
    }
    fn graph_missing_resource(&self, graph: &Graph, rank: &Rank) -> String {
        format!(
            "{}graph {} names resource {} but the rank has {}",
            self.prefix(),
            graph.name,
            graph.resource,
            rank.resources.len()
        )
    }
    fn graph_resource(&self, graph: &Graph) -> String {
        match self {
            RankWording::Parse => format!(
                "graph {} resource reference {} is not a graph resource",
                graph.name, graph.resource
            ),
            _ => format!(
                "{}graph {} resource reference is not a graph resource",
                self.prefix(),
                graph.name
            ),
        }
    }
    fn graph_nodes(&self, graph: &Graph) -> String {
        format!("{}graph {} has no nodes", self.prefix(), graph.name)
    }
    fn allocation_relocation(&self, allocation: &Allocation, message: &str) -> String {
        format!(
            "{}payload-relocation for allocation {}: {message}",
            self.prefix(),
            allocation.name
        )
    }
}

/// Validate the rank-schema half of a signed `RankBody` at parse time.
pub(super) fn validate_rank(rank: &Rank) -> Result<()> {
    // A metadata-only stub (used by contract readers and tests) has no
    // placement to validate; `preflight` refuses it before serving.
    if rank.allocations.is_empty()
        && rank.graphs.is_empty()
        && rank.resources.is_empty()
        && rank.initializers.is_empty()
    {
        return Ok(());
    }
    validate_rank_body(None, rank, &RankAuthority::Parse).map(|_| ())
}

/// Validate rank 0's signed schema and its package-scoped materialization.
pub(super) fn validate_rank_zero(payload: &Payload2) -> Result<()> {
    let rank = &payload.selected_rank;
    validate_rank_body(Some(payload), rank, &RankAuthority::RankZero)?;
    let mut seen_assets = vec![false; payload.asset_plans.len()];
    for step in &payload.steps {
        if let MaterializeOp::Asset(seen) = step.op {
            if let Some(slot) = seen_assets.get_mut(seen) {
                *slot = true;
            }
        }
        match step.scope {
            StepScope::Rank(scope) if scope == rank.rank => match &step.op {
                MaterializeOp::Slice(source) => {
                    payload.check_use(source, &[1, 2, 3])?;
                }
                MaterializeOp::Asset(index) => {
                    let plan = payload.asset_plans.get(*index).ok_or_else(|| {
                        Error::Manifest("asset plan index is out of range".into())
                    })?;
                    payload.check_use(&plan.source, &[6])?;
                }
                MaterializeOp::Resource(index) => {
                    if *index >= rank.resources.len() {
                        return Err(Error::Manifest(
                            "resource plan index is out of range".into(),
                        ));
                    }
                }
            },
            StepScope::Package => {
                if let MaterializeOp::Asset(index) = &step.op {
                    let plan = payload.asset_plans.get(*index).ok_or_else(|| {
                        Error::Manifest("asset plan index is out of range".into())
                    })?;
                    payload.check_use(&plan.source, &[6])?;
                }
            }
            StepScope::Rank(_) => {}
        }
    }
    let extra_views = &payload.rank_views[1..];
    let workers = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1)
        .clamp(1, 8)
        .min(extra_views.len());
    if workers > 1 {
        let chunk = extra_views.len().div_ceil(workers);
        let chunk_count = extra_views.chunks(chunk).len();
        let results: Vec<Result<()>> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(chunk_count);
            let mut chunks: Vec<Option<Result<()>>> = (0..chunk_count).map(|_| None).collect();
            for (worker, slice) in extra_views.chunks(chunk).enumerate() {
                match std::thread::Builder::new().spawn_scoped(scope, move || {
                    for view in slice {
                        validate_rank_view(payload, view)?;
                        validate_engram_for_view(payload, view)?;
                    }
                    Ok(())
                }) {
                    Ok(handle) => handles.push((worker, handle)),
                    Err(_) => {
                        let mut res = Ok(());
                        for view in slice {
                            if let Err(err) = validate_rank_view(payload, view)
                                .and_then(|()| validate_engram_for_view(payload, view))
                            {
                                res = Err(err);
                                break;
                            }
                        }
                        chunks[worker] = Some(res);
                    }
                }
            }
            for (worker, handle) in handles {
                let res = handle.join().unwrap_or_else(|_| {
                    Err(Error::Manifest("rank validation worker panicked".into()))
                });
                chunks[worker] = Some(res);
            }
            chunks.into_iter().flatten().collect()
        });
        for result in results {
            result?;
        }
    } else {
        for view in extra_views {
            validate_rank_view(payload, view)?;
            validate_engram_for_view(payload, view)?;
        }
    }
    for (index, plan) in payload.asset_plans.iter().enumerate() {
        if !seen_assets[index] {
            return Err(Error::Manifest(format!(
                "asset {} has no materialization step",
                plan.name
            )));
        }
    }
    Ok(())
}

/// Validate one non-selected rank under its own descriptor scope.
pub(super) fn validate_rank_view(payload: &Payload2, view: &Payload2RankView) -> Result<()> {
    validate_rank_body(Some(payload), &view.body, &RankAuthority::View(view))?;
    let execution = view
        .body
        .execution
        .as_ref()
        .ok_or_else(|| Error::Manifest(format!("rank {} has no execution block", view.rank)))?;
    validate_execution_shape(
        &view.directory,
        &payload.contract,
        execution.input_frame_bytes,
    )?;
    validate_tuning(&view.directory, &payload.contract)?;
    for step in &view.steps {
        if step.scope != StepScope::Rank(view.rank) {
            return Err(Error::Manifest(format!(
                "rank {} view carries a materialization step scoped to {:?}",
                view.rank, step.scope
            )));
        }
        match &step.op {
            MaterializeOp::Slice(source) => {
                payload.check_use_in(source, &[1, 2, 3], &view.descriptors)?;
            }
            MaterializeOp::Resource(index) => {
                if *index >= view.body.resources.len() {
                    return Err(Error::Manifest(format!(
                        "rank {} resource plan index is out of range",
                        view.rank
                    )));
                }
            }
            MaterializeOp::Asset(_) => {
                return Err(Error::Manifest(format!(
                    "rank {} view carries a package asset step",
                    view.rank
                )));
            }
        }
    }
    Ok(())
}

/// The one walk every rank body takes. Returns the declared extents so a
/// caller can authorise relocation bounds without recomputing them.
fn validate_rank_body(
    payload: Option<&Payload2>,
    rank: &Rank,
    authority: &RankAuthority<'_>,
) -> Result<BTreeMap<String, u64>> {
    let words = authority.wording();
    if !matches!(authority, RankAuthority::Parse) {
        if rank.allocations.is_empty() {
            return Err(Error::Manifest(words.no_allocations()));
        }
        if rank.graphs.is_empty() {
            return Err(Error::Manifest(words.no_graphs()));
        }
    }
    let mut extents = BTreeMap::new();
    let mut names = BTreeSet::new();
    for allocation in &rank.allocations {
        if allocation.name.is_empty() {
            return Err(Error::Manifest(words.allocation_name()));
        }
        if matches!(authority, RankAuthority::Parse) && !names.insert(allocation.name.as_str()) {
            return Err(Error::Manifest(
                words.duplicate_allocation(&allocation.name),
            ));
        }
        if !allocation.alignment.is_power_of_two() {
            return Err(Error::Manifest(words.allocation_alignment(allocation)));
        }
        let extent = allocation_extent_for(allocation, authority)?;
        if extent == 0 {
            return Err(Error::Manifest(words.no_extent(allocation)));
        }
        if let Some(address) = allocation.address {
            if address == 0 || address % allocation.alignment != 0 {
                return Err(Error::Manifest(
                    words.unaligned_address(allocation, address),
                ));
            }
            if matches!(authority, RankAuthority::Parse)
                && allocation.memory == Memory::MappedHost
                && (extent % 4096 != 0 || address % 4096 != 0)
            {
                return Err(Error::Manifest(words.mapped_host_pages(allocation)));
            }
        } else if allocation.memory == Memory::MappedHost || allocation.memory == Memory::Peer {
            return Err(Error::Manifest(words.missing_address(allocation)));
        }
        if !matches!(authority, RankAuthority::Parse) && !names.insert(allocation.name.as_str()) {
            return Err(Error::Manifest(
                words.duplicate_allocation(&allocation.name),
            ));
        }
        extents.insert(allocation.name.clone(), extent);
    }
    if matches!(authority, RankAuthority::Parse) {
        let prepared: BTreeMap<&str, u64> = extents
            .iter()
            .map(|(name, extent)| (name.as_str(), *extent))
            .collect();
        validate_prepared_catalog(rank, &prepared)?;
    }

    let mut spans: BTreeMap<&str, Vec<(u64, u64)>> = BTreeMap::new();
    for init in &rank.initializers {
        let extent = *extents
            .get(&init.allocation)
            .ok_or_else(|| Error::Manifest(words.initializer_unknown_allocation(init)))?;
        check_rank_use(payload, authority, &init.source, &[1, 2, 3])?;
        if matches!(authority, RankAuthority::Parse) && !matches!(init.source.role, 1..=3) {
            return Err(Error::Manifest(words.initializer_role(init)));
        }
        let end = init
            .destination_offset
            .checked_add(init.source.slice.nbytes)
            .ok_or_else(|| Error::Manifest(words.initializer_overflow(init)))?;
        if end > extent || end == init.destination_offset {
            return Err(Error::Manifest(
                words.initializer_outside(init, end, extent),
            ));
        }
        spans
            .entry(init.allocation.as_str())
            .or_default()
            .push((init.destination_offset, end));
    }
    for (name, runs) in &mut spans {
        runs.sort_unstable();
        if runs.windows(2).any(|pair| pair[1].0 < pair[0].1) {
            return Err(Error::Manifest(words.initializer_overlap(name)));
        }
    }

    let mut resource_ids = BTreeSet::new();
    let mut kinds = Vec::with_capacity(rank.resources.len());
    for (index, resource) in rank.resources.iter().enumerate() {
        if resource.resource_id == 0 || !resource_ids.insert(resource.resource_id) {
            return Err(Error::Manifest(words.resource_id(index, resource)));
        }
        if !matches!(resource.kind, 1 | 2) {
            return Err(Error::Manifest(words.resource_kind(resource)));
        }
        kinds.push(resource.kind);
        if !matches!(authority, RankAuthority::Parse) {
            check_rank_slice(payload, authority, &resource.stored)?;
            if resource.decoded_nbytes == 0
                || resource.decoded_nbytes > MAX_RESOURCE_IN_MEMORY
                || resource.stored.nbytes == 0
                || resource.stored.nbytes > MAX_RESOURCE_IN_MEMORY
            {
                return Err(Error::Manifest(words.resource_length(resource)));
            }
            if resource.chunk_nbytes as usize != MAX_CHUNK {
                return Err(Error::Manifest(words.resource_chunk(resource)));
            }
            let chunks = resource.stored.nbytes.div_ceil(MAX_CHUNK as u64);
            if resource.chunk_sha256.len() as u64 != chunks {
                return Err(Error::Manifest(words.resource_chunks(resource, chunks)));
            }
        }
    }

    let mut module_names = BTreeSet::new();
    for module in &rank.modules {
        if module.name.is_empty() || !module_names.insert(module.name.as_str()) {
            return Err(Error::Manifest(words.module_name(module)));
        }
        let kind = kinds.get(module.cubin as usize);
        if kind != Some(&1) {
            if kind.is_none() && !matches!(authority, RankAuthority::Parse) {
                return Err(Error::Manifest(words.module_missing_resource(module, rank)));
            }
            return Err(Error::Manifest(words.module_cubin(module)));
        }
        let mut symbols = BTreeSet::new();
        for global in &module.globals {
            if global.symbol.is_empty() || !symbols.insert(global.symbol.as_str()) {
                return Err(Error::Manifest(words.global_symbol(module, global)));
            }
            if matches!(authority, RankAuthority::Parse) {
                if global.contents.role != 3 {
                    return Err(Error::Manifest(words.global_role(module, global)));
                }
            } else {
                check_rank_use(payload, authority, &global.contents, &[3])?;
            }
            if global.nbytes == 0 || global.contents.slice.nbytes != global.nbytes {
                return Err(Error::Manifest(words.global_length(module, global)));
            }
            if !matches!(authority, RankAuthority::Parse) {
                let span = [(0, global.nbytes)];
                relocation_bounds(
                    payload,
                    &global.relocations,
                    global.nbytes,
                    &extents,
                    Some(&span),
                    |message| words.global_relocation(module, global, message),
                )?;
            }
        }
    }

    for function in &rank.functions {
        if !module_names.contains(function.module.as_str()) {
            return Err(Error::Manifest(words.function_module(function)));
        }
        if function.symbol.is_empty()
            || (matches!(authority, RankAuthority::Parse) && function.parameter_sizes.len() > 128)
        {
            return Err(Error::Manifest(words.function_symbol(function)));
        }
    }

    let mut graph_names = BTreeSet::new();
    for graph in &rank.graphs {
        if graph.name.is_empty() || !graph_names.insert(graph.name.as_str()) {
            return Err(Error::Manifest(words.graph_name(graph)));
        }
        let kind = kinds.get(graph.resource as usize);
        if kind != Some(&2) {
            if kind.is_none() && !matches!(authority, RankAuthority::Parse) {
                return Err(Error::Manifest(words.graph_missing_resource(graph, rank)));
            }
            return Err(Error::Manifest(words.graph_resource(graph)));
        }
        if graph.node_count == 0 {
            return Err(Error::Manifest(words.graph_nodes(graph)));
        }
    }
    if rank.graphs.is_empty() || rank.allocations.is_empty() {
        return Err(Error::Manifest(words.no_graphs_or_allocations()));
    }
    if !matches!(authority, RankAuthority::Parse) {
        for allocation in &rank.allocations {
            let extent = extents[&allocation.name];
            relocation_bounds(
                payload,
                &allocation.relocations,
                extent,
                &extents,
                spans.get(allocation.name.as_str()).map(Vec::as_slice),
                |message| words.allocation_relocation(allocation, message),
            )?;
        }
    }
    Ok(extents)
}

fn allocation_extent_for(allocation: &Allocation, authority: &RankAuthority<'_>) -> Result<u64> {
    if matches!(authority, RankAuthority::Parse) {
        if let Some(sizing) = allocation.sizing {
            if allocation.nbytes != 0
                || allocation.address.is_none()
                || allocation.memory != Memory::Device
                || !allocation.relocations.is_empty()
                || !matches!(sizing.capacity, 0 | 1)
                || sizing.unit_bytes == 0
                || sizing.maximum == 0
            {
                return Err(Error::Manifest(format!(
                    "allocation {} has an invalid runtime-sized declaration",
                    allocation.name
                )));
            }
            return sizing
                .unit_bytes
                .checked_mul(sizing.maximum)
                .ok_or_else(|| {
                    Error::Manifest(format!(
                        "allocation {} runtime-sized extent overflows u64",
                        allocation.name
                    ))
                })?
                .div_ceil(allocation.alignment)
                .checked_mul(allocation.alignment)
                .ok_or_else(|| {
                    Error::Manifest(format!(
                        "allocation {} runtime-sized aligned extent overflows u64",
                        allocation.name
                    ))
                });
        }
    }
    allocation_extent(allocation)
}

fn check_rank_use(
    payload: Option<&Payload2>,
    authority: &RankAuthority<'_>,
    value: &PayloadUse,
    permitted: &[u64],
) -> Result<()> {
    match authority {
        RankAuthority::Parse => Ok(()),
        RankAuthority::RankZero => payload
            .expect("rank-zero authority carries its package")
            .check_use(value, permitted)
            .map(|_| ()),
        RankAuthority::View(view) => payload
            .expect("view authority carries its package")
            .check_use_in(value, permitted, &view.descriptors)
            .map(|_| ()),
    }
}

fn check_rank_slice(
    payload: Option<&Payload2>,
    authority: &RankAuthority<'_>,
    slice: &PayloadSlice,
) -> Result<()> {
    match authority {
        RankAuthority::Parse => Ok(()),
        RankAuthority::RankZero => payload
            .expect("rank-zero authority carries its package")
            .check_slice(slice)
            .map(|_| ()),
        RankAuthority::View(view) => payload
            .expect("view authority carries its package")
            .check_slice_in(slice, &view.descriptors)
            .map(|_| ()),
    }
}

fn relocation_bounds(
    payload: Option<&Payload2>,
    relocations: &[Relocation],
    extent: u64,
    extents: &BTreeMap<String, u64>,
    own_spans: Option<&[(u64, u64)]>,
    label: impl Fn(&str) -> String,
) -> Result<()> {
    let payload = payload.expect("relocations are checked under a package scope");
    match payload.validate_relocation_bounds(relocations, extent, extents, own_spans) {
        Ok(()) => Ok(()),
        Err(Error::Manifest(message)) => Err(Error::Manifest(label(&message))),
        Err(other) => Err(other),
    }
}

// ------------------------------------------------------------------- Engram

/// Validate the signed Engram catalog and cross-check every binding its
/// consumers rely on.
pub(super) fn validate_engram(payload: &Payload2) -> Result<()> {
    let Some(planned) = payload.engram.as_ref() else {
        if let Some(graph) = payload
            .contract
            .graphs
            .iter()
            .find(|graph| !graph.embedding_tables.is_empty())
        {
            return Err(Error::Manifest(format!(
                "graph {} consumes embedding table {}, but the deployment declares no \
                 Engram catalog",
                graph.name, graph.embedding_tables[0]
            )));
        }
        return Ok(());
    };
    let wire = payload
        .engram_wire
        .as_ref()
        .ok_or_else(|| Error::Manifest("Engram catalog has no signed body".into()))?;
    let execution = payload
        .selected_rank
        .execution
        .as_ref()
        .ok_or_else(|| Error::Manifest("rank has no execution block".into()))?;
    validate_engram_catalog(payload, planned, wire)?;
    validate_engram_bindings(
        payload,
        planned,
        wire,
        &payload.selected_rank,
        execution,
        EngramRank::Selected(payload.selected_rank.rank),
    )?;
    for graph in &payload.contract.graphs {
        for table in &graph.embedding_tables {
            if *table as usize >= planned.tables.len() {
                return Err(Error::Manifest(format!(
                    "graph {} names embedding table {} but the Engram catalog stages {}",
                    graph.name,
                    table,
                    planned.tables.len()
                )));
            }
        }
    }
    payload.validate_engram_staged_widths()
}

/// Validate the Engram bindings of a non-selected rank. The shard selected by
/// `plan_rank_view` was already checked for table/shard coverage by rank 0's
/// catalog validation; this checks that *this rank's* execution block declares
/// the buffers, event and host mailbox the reader writes.
pub(super) fn validate_engram_for_view(payload: &Payload2, view: &Payload2RankView) -> Result<()> {
    let Some(planned) = view.engram.as_ref() else {
        return Ok(());
    };
    let wire = payload
        .engram_wire
        .as_ref()
        .ok_or_else(|| Error::Manifest("Engram catalog has no signed body".into()))?;
    let execution = view
        .body
        .execution
        .as_ref()
        .ok_or_else(|| Error::Manifest(format!("rank {} has no execution block", view.rank)))?;
    validate_engram_bindings(
        payload,
        planned,
        wire,
        &view.body,
        execution,
        EngramRank::View(view.rank),
    )
}

/// Which rank's names are being attributed in a binding refusal.
#[derive(Clone, Copy)]
enum EngramRank {
    Selected(u32),
    View(u32),
}

impl EngramRank {
    fn prefix(&self, layer: u32) -> String {
        match self {
            EngramRank::Selected(_) => format!("Engram table {layer}"),
            EngramRank::View(rank) => format!("rank {rank} Engram table {layer}"),
        }
    }
    fn rank_phrase(&self) -> String {
        match self {
            EngramRank::Selected(rank) => format!("rank {rank}"),
            EngramRank::View(_) => "the rank".into(),
        }
    }
    fn unbound(&self, layer: u32, kind: &str, name: &str) -> String {
        format!(
            "{} names {kind} {name} which {} does not declare",
            self.prefix(layer),
            self.rank_phrase()
        )
    }
    fn catalog_consumer_missing(&self) -> String {
        match self {
            EngramRank::Selected(_) => {
                "Engram catalog has no prefill/decode/speculative/mixed consumer".into()
            }
            EngramRank::View(rank) => format!(
                "rank {rank} Engram catalog has no prefill/decode/speculative/mixed consumer"
            ),
        }
    }
    fn zero_tokens(&self) -> String {
        match self {
            EngramRank::Selected(_) => "Engram consumers declare zero packed tokens".into(),
            EngramRank::View(rank) => {
                format!("rank {rank} Engram consumers declare zero packed tokens")
            }
        }
    }
    fn mailbox_allocation(&self, label: &str, buffer: &str, allocation: &str) -> String {
        match self {
            EngramRank::Selected(rank) => format!(
                "Engram {label} buffer {buffer} names allocation {allocation} which rank {rank} \
                 does not declare"
            ),
            EngramRank::View(rank) => format!(
                "rank {rank} Engram {label} buffer {buffer} names allocation {allocation} which \
                 the rank does not declare"
            ),
        }
    }
    fn planned_heads(&self, table: &Payload2EngramTable, shape: &[u64]) -> String {
        let count = table.staged_heads();
        match self {
            EngramRank::Selected(rank) => format!(
                "Engram table {} planned {count} staged head(s) but rank {rank}'s hash buffer {} \
                 has shape {shape:?}",
                table.layer, table.hash_buffer
            ),
            EngramRank::View(rank) => format!(
                "rank {rank} Engram table {} planned {count} staged head(s) but its hash buffer {} \
                 has shape {shape:?}",
                table.layer, table.hash_buffer
            ),
        }
    }
}

fn validate_engram_catalog(
    payload: &Payload2,
    planned: &Payload2Engram,
    wire: &EngramWire,
) -> Result<()> {
    if planned.tables.is_empty() || wire.tables.is_empty() {
        return Err(Error::Manifest("Engram catalog has no tables".into()));
    }
    if planned.compressed_vocabulary == 0 {
        return Err(Error::Manifest(
            "Engram catalog declares a zero compressed vocabulary".into(),
        ));
    }
    if planned.token_map.is_empty() {
        if planned.pad_token_id >= planned.compressed_vocabulary {
            return Err(Error::Manifest(format!(
                "Engram pad token {} is outside the {} compressed vocabulary ids",
                planned.pad_token_id, planned.compressed_vocabulary
            )));
        }
    } else {
        if planned.pad_token_id >= planned.token_map.len() as u32 {
            return Err(Error::Manifest(format!(
                "Engram pad token {} is outside the {} token-map entries",
                planned.pad_token_id,
                planned.token_map.len()
            )));
        }
        if let Some(token) = planned
            .token_map
            .iter()
            .find(|token| **token >= planned.compressed_vocabulary)
        {
            return Err(Error::Manifest(format!(
                "Engram token map entry {token} is outside the {} compressed vocabulary ids",
                planned.compressed_vocabulary
            )));
        }
    }
    if planned.tables.len() != wire.tables.len() {
        return Err(Error::Manifest(
            "Engram catalog table count changed between parse and staging".into(),
        ));
    }

    let world = if payload.tensor_parallel == 0 {
        payload.rank_ids.len().max(1)
    } else {
        usize::try_from(payload.tensor_parallel).unwrap_or(1)
    };
    let mut layers = BTreeSet::new();
    let mut buffer_owners = BTreeSet::new();
    let mut events = BTreeSet::new();
    let mut occupied = EngramSpanSet::default();
    for (table, wire_table) in planned.tables.iter().zip(wire.tables.iter()) {
        let (width, block, weight_row, scale_row) = engram_encoding_geometry(table.encoding)
            .ok_or_else(|| {
                Error::Manifest(format!(
                    "Engram table {} declares unsupported encoding {}",
                    table.layer, table.encoding
                ))
            })?;
        if table.rows == 0
            || table.embedding_width != width
            || table.scale_block != block
            || !layers.insert(table.layer)
        {
            return Err(Error::Manifest(format!(
                "Engram table {} declares invalid geometry: rows {} width {} block {} \
                 (encoding {} requires {width}/{block})",
                table.layer, table.rows, table.embedding_width, table.scale_block, table.encoding
            )));
        }
        if table.encoding == 2 && (!table.global_scale.is_finite() || table.global_scale <= 0.0) {
            return Err(Error::Manifest(format!(
                "Engram table {} uses NVFP4 without a finite positive global scale",
                table.layer
            )));
        }
        let order = match wire_table.method {
            2 if planned.token_map.is_empty() && !wire_table.request_buffer.is_empty() => 3,
            1 if !planned.token_map.is_empty() => 4,
            method => {
                return Err(Error::Manifest(format!(
                    "Engram table {} declares unsupported hash method {method} for a {} token map",
                    table.layer,
                    if planned.token_map.is_empty() {
                        "absent"
                    } else {
                        "present"
                    }
                )));
            }
        };
        let heads = (order - 1) * 8;
        let expected_orders: Vec<u32> = (2..=order as u32)
            .flat_map(|order| std::iter::repeat_n(order, 8))
            .collect();
        if table.orders != expected_orders
            || table.multipliers.len() != order
            || table.primes.len() != heads
            || table.offsets.len() != heads
        {
            return Err(Error::Manifest(format!(
                "Engram table {} has inconsistent hash geometry: {} orders, {} multipliers, \
                 {} primes, {} offsets for {heads} heads",
                table.layer,
                table.orders.len(),
                table.multipliers.len(),
                table.primes.len(),
                table.offsets.len()
            )));
        }
        for buffer in [
            &table.weight_buffer,
            &table.scale_buffer,
            &table.hash_buffer,
            &table.ready_event,
        ] {
            if buffer.is_empty() {
                return Err(Error::Manifest(format!(
                    "Engram table {} has an empty binding name",
                    table.layer
                )));
            }
        }
        for buffer in [
            &table.weight_buffer,
            &table.scale_buffer,
            &table.hash_buffer,
        ] {
            if !buffer_owners.insert(buffer.clone()) {
                return Err(Error::Manifest(format!(
                    "Engram buffer {buffer} is bound by more than one table"
                )));
            }
        }
        if !events.insert(table.ready_event.clone()) {
            return Err(Error::Manifest(format!(
                "Engram readiness event {} is bound by more than one table",
                table.ready_event
            )));
        }

        // Shard coverage: contiguous, nonempty, in rank order and exact.
        let min_rows = if wire_table.shards.is_empty() {
            table.rows
        } else {
            if wire_table.shards.len() != world {
                return Err(Error::Manifest(format!(
                    "Engram table {} partitions {} row(s) across {} shard(s) but the \
                     deployment signs {world} rank(s)",
                    table.layer,
                    table.rows,
                    wire_table.shards.len()
                )));
            }
            if wire_table.weights.is_some() || wire_table.scales.is_some() {
                return Err(Error::Manifest(format!(
                    "Engram table {} carries shared planes and partitions",
                    table.layer
                )));
            }
            let mut end = 0u64;
            let mut min_rows = u64::MAX;
            for (position, shard) in wire_table.shards.iter().enumerate() {
                if shard.rank as usize != position || shard.first_row != end || shard.rows == 0 {
                    return Err(Error::Manifest(format!(
                        "Engram table {} partition {position} must start at row {end} \
                         with a nonempty rank-ordered span; found rank {} first_row {} rows {}",
                        table.layer, shard.rank, shard.first_row, shard.rows
                    )));
                }
                end = end.checked_add(shard.rows).ok_or_else(|| {
                    Error::Manifest(format!(
                        "Engram table {} partition rows overflow u64",
                        table.layer
                    ))
                })?;
                if end > table.rows {
                    return Err(Error::Manifest(format!(
                        "Engram table {} partitions exceed the {} declared row(s)",
                        table.layer, table.rows
                    )));
                }
                for (label, plane) in [("weights", &shard.weights), ("scales", &shard.scales)] {
                    let plane = plane.as_ref().ok_or_else(|| {
                        Error::Manifest(format!(
                            "Engram table {} partition {} has no {label} plane",
                            table.layer, shard.rank
                        ))
                    })?;
                    payload.check_use_in(plane, &[1, 2], &payload.engram_descriptors)?;
                    let expected = shard.rows
                        * if label == "weights" {
                            weight_row
                        } else {
                            scale_row
                        };
                    if plane.slice.nbytes != expected {
                        return Err(Error::Manifest(format!(
                            "Engram table {} partition {} {label} plane carries {} B; \
                             {} row(s) require {expected} B",
                            table.layer, shard.rank, plane.slice.nbytes, shard.rows
                        )));
                    }
                    push_engram_span(
                        &mut occupied,
                        plane,
                        format!(
                            "Engram table {} partition {} {label}",
                            table.layer, shard.rank
                        ),
                    )?;
                }
                min_rows = min_rows.min(shard.rows);
                if shard.rank == table.selected_rank
                    && (shard.first_row != table.selected_first_row
                        || shard.rows != table.selected_rows)
                {
                    return Err(Error::Manifest(format!(
                        "Engram table {} staged the wrong rank span",
                        table.layer
                    )));
                }
            }
            if end != table.rows {
                return Err(Error::Manifest(format!(
                    "Engram table {} partitions cover {end} of {} row(s)",
                    table.layer, table.rows
                )));
            }
            min_rows
        };
        if wire_table.shards.is_empty() {
            for (label, plane, row_bytes) in [
                ("weights", &wire_table.weights, weight_row),
                ("scales", &wire_table.scales, scale_row),
            ] {
                let plane = plane.as_ref().ok_or_else(|| {
                    Error::Manifest(format!("Engram table {} has no {label} plane", table.layer))
                })?;
                payload.check_use_in(plane, &[1, 2], &payload.engram_descriptors)?;
                let expected = table.rows * row_bytes;
                if plane.slice.nbytes != expected {
                    return Err(Error::Manifest(format!(
                        "Engram table {} {label} plane carries {} B; {} row(s) require \
                         {expected} B",
                        table.layer, plane.slice.nbytes, table.rows
                    )));
                }
                push_engram_span(
                    &mut occupied,
                    plane,
                    format!("Engram table {} {label}", table.layer),
                )?;
            }
        }
        if table.selected_rows == 0
            || table.selected_rows * weight_row != table.weights_bytes
            || table.selected_rows * scale_row != table.scales_bytes
        {
            return Err(Error::Manifest(format!(
                "Engram table {} selected plane geometry is incomplete: {} row(s), \
                 {} weight B, {} scale B",
                table.layer, table.selected_rows, table.weights_bytes, table.scales_bytes
            )));
        }
        for ((multiplier, prime), offset) in table
            .multipliers
            .iter()
            .zip(&table.primes)
            .zip(&table.offsets)
        {
            let span_local = table.row_layout == EngramRowLayout::SpanLocal;
            if *multiplier == 0
                || multiplier
                    .checked_mul(u64::from(planned.compressed_vocabulary))
                    .is_none_or(|value| value > i64::MAX as u64)
                || *prime < 2
                || (span_local
                    && offset
                        .checked_add(*prime)
                        .is_none_or(|end| end > min_rows || end > i64::MAX as u64))
            {
                return Err(Error::Manifest(format!(
                    "Engram table {} hash geometry is out of the {} row partition",
                    table.layer, min_rows
                )));
            }
        }
        if table.row_layout == EngramRowLayout::HeadPartitioned {
            validate_head_partitions(table, &wire_table.shards, !planned.token_map.is_empty())?;
        }
    }
    Ok(())
}

fn validate_engram_bindings(
    payload: &Payload2,
    planned: &Payload2Engram,
    wire: &EngramWire,
    rank: &Rank,
    execution: &Execution,
    attribution: EngramRank,
) -> Result<()> {
    let world = if payload.tensor_parallel == 0 {
        payload.rank_ids.len().max(1)
    } else {
        usize::try_from(payload.tensor_parallel).unwrap_or(1)
    };
    let consumers: Vec<&GraphExecution> = execution
        .graphs
        .iter()
        .filter(|graph| {
            // A graph outside every served family is never staged, so it must
            // not raise the Engram row count this package must back.
            is_served_graph_name(&graph.name)
                && matches!(
                    graph.kind.as_str(),
                    "prefill" | "terminal_prefill" | "decode" | "speculative" | "mixed"
                )
        })
        .collect();
    let tokens = consumers
        .iter()
        .map(|graph| packed_tokens(graph))
        .max()
        .ok_or_else(|| Error::Manifest(attribution.catalog_consumer_missing()))?;
    if tokens == 0 {
        return Err(Error::Manifest(attribution.zero_tokens()));
    }

    let mut buffer_by_name: std::collections::HashMap<&str, &Buffer> =
        std::collections::HashMap::with_capacity(execution.buffers.len());
    for buffer in &execution.buffers {
        buffer_by_name.entry(buffer.name.as_str()).or_insert(buffer);
    }
    let rank_events: std::collections::HashSet<&str> =
        rank.events.iter().map(String::as_str).collect();
    let mut alloc_by_name: std::collections::HashMap<&str, &Allocation> =
        std::collections::HashMap::with_capacity(rank.allocations.len());
    for allocation in &rank.allocations {
        alloc_by_name
            .entry(allocation.name.as_str())
            .or_insert(allocation);
    }

    let mut owners = BTreeSet::new();
    for (table, wire_table) in planned.tables.iter().zip(wire.tables.iter()) {
        let buffer = |name: &str| buffer_by_name.get(name).copied();
        for (kind, name) in [
            ("weight buffer", &table.weight_buffer),
            ("scale buffer", &table.scale_buffer),
            ("hash buffer", &table.hash_buffer),
        ] {
            if !owners.insert(name.clone()) {
                return Err(Error::Manifest(format!(
                    "Engram buffer {name} is bound by more than one table"
                )));
            }
            if buffer(name).is_none() {
                return Err(Error::Manifest(attribution.unbound(
                    table.layer,
                    kind,
                    name,
                )));
            }
        }
        let weight_buffer = buffer(&table.weight_buffer).expect("checked above");
        let scale_buffer = buffer(&table.scale_buffer).expect("checked above");
        let hash_buffer = buffer(&table.hash_buffer).expect("checked above");
        // The hash width is the compact/full declaration. Derive it from the
        // signed buffer and prove the plan recorded the same answer.
        let staging = engram_staging(
            wire_table,
            table.selected_rank,
            table.selected_first_row,
            table.selected_rows,
            world,
            hash_buffer.shape.get(1).copied(),
        )?;
        if staging.heads != table.staged_heads() {
            return Err(Error::Manifest(
                attribution.planned_heads(table, &hash_buffer.shape),
            ));
        }
        let staged = staging.heads as u64;
        let (_, _, weight_row, scale_row) =
            engram_encoding_geometry(table.encoding).ok_or_else(|| {
                Error::Manifest(format!(
                    "{} declares unsupported encoding {}",
                    attribution.prefix(table.layer),
                    table.encoding
                ))
            })?;
        validate_engram_buffer(
            weight_buffer,
            "uint8",
            &[tokens * staged, weight_row],
            1,
            table.layer,
            "weights",
        )?;
        validate_engram_buffer(
            scale_buffer,
            "uint8",
            &[tokens * staged, scale_row],
            1,
            table.layer,
            "scales",
        )?;
        validate_engram_buffer(
            hash_buffer,
            "int64",
            &[tokens, staged],
            8,
            table.layer,
            "hashes",
        )?;
        if !table.ready_event.is_empty() && !rank_events.contains(table.ready_event.as_str()) {
            return Err(Error::Manifest(attribution.unbound(
                table.layer,
                "readiness event",
                &table.ready_event,
            )));
        }
        if table.request_buffer.is_empty() {
            if planned.token_map.is_empty() {
                return Err(Error::Manifest(format!(
                    "{} has no request mailbox for its GPU hash source",
                    attribution.prefix(table.layer)
                )));
            }
        } else {
            if !owners.insert(table.request_buffer.clone()) {
                return Err(Error::Manifest(format!(
                    "Engram request buffer {} aliases another binding",
                    table.request_buffer
                )));
            }
            let request = buffer(&table.request_buffer).ok_or_else(|| {
                Error::Manifest(attribution.unbound(
                    table.layer,
                    "request buffer",
                    &table.request_buffer,
                ))
            })?;
            validate_engram_buffer(
                request,
                "int64",
                &[tokens * staged + 1],
                8,
                table.layer,
                "requests",
            )?;
            validate_engram_mailbox(&alloc_by_name, request, "request", attribution)?;
        }
        if !wire_table.prefetch_buffer.is_empty() {
            // Upstream's advisory prefetch mailbox:
            // the prefill graph publishes its lookahead rows here for a disk
            // reader. Ember never reads it, but the graph writes it, so its
            // backing is held to upstream's own rules.
            let name = &wire_table.prefetch_buffer;
            if table.request_buffer.is_empty() {
                return Err(Error::Manifest(format!(
                    "{} declares prefetch buffer {name} without a request mailbox",
                    attribution.prefix(table.layer)
                )));
            }
            if !owners.insert(name.clone()) {
                return Err(Error::Manifest(format!(
                    "Engram prefetch buffer {name} aliases another binding"
                )));
            }
            let prefetch = buffer(name).ok_or_else(|| {
                Error::Manifest(attribution.unbound(table.layer, "prefetch buffer", name))
            })?;
            // Row ids, then the count and sequence words: at least one id slot,
            // at most one per staged row.
            let slots = prefetch.shape.first().copied().unwrap_or(0);
            if prefetch.dtype != "int64"
                || prefetch.shape.len() != 1
                || prefetch.strides != [1]
                || prefetch.nbytes != slots.saturating_mul(8)
                || !(3..=(tokens * staged).saturating_add(2)).contains(&slots)
            {
                return Err(Error::Manifest(format!(
                    "Engram table {} prefetch buffer {name} is {} {:?} ({} B); \
                     expected int64 [3..={}]",
                    table.layer,
                    prefetch.dtype,
                    prefetch.shape,
                    prefetch.nbytes,
                    (tokens * staged).saturating_add(2)
                )));
            }
            validate_engram_mailbox(&alloc_by_name, prefetch, "prefetch", attribution)?;
        }
        if planned.token_map.is_empty() {
            for graph in &consumers {
                let bytes = packed_tokens(graph) * staged * 8;
                if !graph
                    .input_bindings
                    .iter()
                    .any(|binding| binding.buffer == table.hash_buffer && binding.nbytes >= bytes)
                {
                    return Err(Error::Manifest(format!(
                        "{} is consumed by {} but the graph binds no {} window of at least {bytes} B",
                        attribution.prefix(table.layer),
                        graph.name,
                        table.hash_buffer
                    )));
                }
            }
        }
    }
    Ok(())
}

/// An Engram host mailbox (`label` request or prefetch) lies inside a declared
/// mapped-host allocation, 8-B aligned.
fn validate_engram_mailbox(
    alloc_by_name: &std::collections::HashMap<&str, &Allocation>,
    mailbox: &Buffer,
    label: &str,
    attribution: EngramRank,
) -> Result<()> {
    let name = &mailbox.name;
    let reference = mailbox.reference.as_ref().ok_or_else(|| {
        Error::Manifest(format!(
            "Engram {label} buffer {name} has no backing allocation"
        ))
    })?;
    let offset = reference.offset.unwrap_or(0);
    let allocation = alloc_by_name
        .get(reference.allocation.as_str())
        .copied()
        .ok_or_else(|| {
            Error::Manifest(attribution.mailbox_allocation(label, name, &reference.allocation))
        })?;
    if allocation.memory != Memory::MappedHost || offset % 8 != 0 {
        return Err(Error::Manifest(format!(
            "Engram {label} buffer {name} must be mapped-host storage aligned to 8 B"
        )));
    }
    let end = offset.checked_add(mailbox.nbytes).ok_or_else(|| {
        Error::Manifest(format!("Engram {label} buffer {name} range overflows u64"))
    })?;
    if end > allocation.nbytes {
        return Err(Error::Manifest(format!(
            "Engram {label} buffer {name} extends past its {}-B mapped-host allocation",
            allocation.nbytes
        )));
    }
    Ok(())
}
