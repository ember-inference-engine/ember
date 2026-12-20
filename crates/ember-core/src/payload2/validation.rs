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
    validate_rank_body(None, rank, &RankAuthority::Parse)
}

/// Validate rank 0's signed schema and its package-scoped materialization.
pub(super) fn validate_rank_zero(payload: &Payload2) -> Result<()> {
    let rank = &payload.selected_rank;
    let validate_rank0 = || -> Result<Vec<bool>> {
        validate_rank_body(Some(payload), rank, &RankAuthority::RankZero)?;
        let mut seen_assets = vec![false; payload.asset_plans.len()];
        let mut desc_cache = DescriptorLookupCache::new(&payload.descriptors);
        for step in &payload.steps {
            if let MaterializeOp::Asset(seen) = step.op {
                if let Some(slot) = seen_assets.get_mut(seen) {
                    *slot = true;
                }
            }
            match step.scope {
                StepScope::Rank(scope) if scope == rank.rank => match &step.op {
                    MaterializeOp::Slice(source) => {
                        desc_cache.check_use(payload, source, &[1, 2, 3])?;
                    }
                    MaterializeOp::Asset(index) => {
                        let plan = payload.asset_plans.get(*index).ok_or_else(|| {
                            Error::Manifest("asset plan index is out of range".into())
                        })?;
                        desc_cache.check_use(payload, &plan.source, &[6])?;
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
                        desc_cache.check_use(payload, &plan.source, &[6])?;
                    }
                }
                StepScope::Rank(_) => {}
            }
        }
        Ok(seen_assets)
    };
    let extra_views = &payload.rank_views[1..];
    let max_threads = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1)
        .clamp(1, 8);
    let seen_assets = if !extra_views.is_empty() && max_threads > 1 {
        let extra_workers = (max_threads - 1).min(extra_views.len());
        let chunk = extra_views.len().div_ceil(extra_workers);
        let chunk_count = extra_views.chunks(chunk).len();
        let (rank0_res, extra_results): (Result<Vec<bool>>, Vec<Result<()>>) =
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(chunk_count);
                let mut inline_chunks: Vec<(usize, &[Payload2RankView])> = Vec::new();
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
                        Err(_) => inline_chunks.push((worker, slice)),
                    }
                }
                let rank0_res = validate_rank0();
                for (worker, slice) in inline_chunks {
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
                for (worker, handle) in handles {
                    let res = handle.join().unwrap_or_else(|_| {
                        Err(Error::Manifest("rank validation worker panicked".into()))
                    });
                    chunks[worker] = Some(res);
                }
                (rank0_res, chunks.into_iter().flatten().collect())
            });
        let seen_assets = rank0_res?;
        for result in extra_results {
            result?;
        }
        seen_assets
    } else {
        let seen_assets = validate_rank0()?;
        for view in extra_views {
            validate_rank_view(payload, view)?;
            validate_engram_for_view(payload, view)?;
        }
        seen_assets
    };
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
    // Serving reads one completion row layout for the world. Rank 0's T
    // cannot authorize a sibling that signed a different ABI-6 row width.
    if execution.abi_version == 6
        && execution.completion_token_capacity != payload.completion_token_capacity
    {
        return Err(Error::Manifest(format!(
            "rank {} declares completion_token_capacity {}; rank 0 declares {}",
            view.rank, execution.completion_token_capacity, payload.completion_token_capacity
        )));
    }
    validate_execution_shape(
        &view.directory,
        &payload.contract,
        execution.input_frame_bytes,
    )?;
    validate_tuning(&view.directory, &payload.contract)?;
    let mut desc_cache = DescriptorLookupCache::new(&view.descriptors);
    for step in &view.steps {
        if step.scope != StepScope::Rank(view.rank) {
            return Err(Error::Manifest(format!(
                "rank {} view carries a materialization step scoped to {:?}",
                view.rank, step.scope
            )));
        }
        match &step.op {
            MaterializeOp::Slice(source) => {
                desc_cache.check_use(payload, source, &[1, 2, 3])?;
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

/// The one walk every rank body takes, checking allocation geometry,
/// initializers, resources, modules, functions, graphs and relocations.
fn validate_rank_body(
    payload: Option<&Payload2>,
    rank: &Rank,
    authority: &RankAuthority<'_>,
) -> Result<()> {
    let words = authority.wording();
    let is_parse = matches!(authority, RankAuthority::Parse);
    if !is_parse {
        if rank.allocations.is_empty() {
            return Err(Error::Manifest(words.no_allocations()));
        }
        if rank.graphs.is_empty() {
            return Err(Error::Manifest(words.no_graphs()));
        }
    }
    let mut extents_by_name: FastMap<&str, (usize, u64)> =
        fast_map_with_capacity(rank.allocations.len());
    let mut alloc_extents: Vec<u64> = Vec::with_capacity(rank.allocations.len());
    for (index, allocation) in rank.allocations.iter().enumerate() {
        if allocation.name.is_empty() {
            return Err(Error::Manifest(words.allocation_name()));
        }
        if is_parse && extents_by_name.contains_key(allocation.name.as_str()) {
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
            if is_parse
                && allocation.memory == Memory::MappedHost
                && (extent % 4096 != 0 || address % 4096 != 0)
            {
                return Err(Error::Manifest(words.mapped_host_pages(allocation)));
            }
        } else if allocation.memory == Memory::MappedHost || allocation.memory == Memory::Peer {
            return Err(Error::Manifest(words.missing_address(allocation)));
        }
        if !is_parse && extents_by_name.contains_key(allocation.name.as_str()) {
            return Err(Error::Manifest(
                words.duplicate_allocation(&allocation.name),
            ));
        }
        extents_by_name.insert(allocation.name.as_str(), (index, extent));
        alloc_extents.push(extent);
    }
    if is_parse {
        validate_prepared_catalog(rank, &alloc_extents)?;
    }

    let mut desc_cache = match authority {
        RankAuthority::Parse => None,
        RankAuthority::RankZero => Some(DescriptorLookupCache::new(
            &payload
                .expect("rank-zero authority carries its package")
                .descriptors,
        )),
        RankAuthority::View(view) => Some(DescriptorLookupCache::new(&view.descriptors)),
    };

    // Store all initializer spans in one flat buffer + per-allocation count
    // table so normal ranks pay 2 small contiguous allocations instead of one
    // heap `Vec` per allocation (eliminating hundreds of alloc/free ops per
    // rank under multi-threaded validation).
    let mut init_records: Vec<(usize, u64, u64)> = Vec::with_capacity(rank.initializers.len());
    let mut span_counts: Vec<usize> = vec![0usize; rank.allocations.len()];
    let mut any_multi_span = false;
    for init in &rank.initializers {
        let &(alloc_idx, extent) = extents_by_name
            .get(init.allocation.as_str())
            .ok_or_else(|| Error::Manifest(words.initializer_unknown_allocation(init)))?;
        if let Some(cache) = desc_cache.as_mut() {
            cache.check_use(
                payload.expect("package authority carries its package"),
                &init.source,
                &[1, 2, 3],
            )?;
        }
        if is_parse && !matches!(init.source.role, 1..=3) {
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
        let c = span_counts[alloc_idx] + 1;
        span_counts[alloc_idx] = c;
        if c > 1 {
            any_multi_span = true;
        }
        init_records.push((alloc_idx, init.destination_offset, end));
    }
    let need_reloc_spans = !is_parse
        && rank
            .allocations
            .iter()
            .any(|alloc| !alloc.relocations.is_empty());
    let mut span_offsets: Vec<usize> = Vec::new();
    let mut flat_spans: Vec<(u64, u64)> = Vec::new();
    if any_multi_span || need_reloc_spans {
        span_offsets.resize(rank.allocations.len() + 1, 0);
        let mut cursor = 0usize;
        for (idx, &count) in span_counts.iter().enumerate() {
            span_offsets[idx] = cursor;
            cursor += count;
        }
        span_offsets[rank.allocations.len()] = cursor;
        flat_spans.resize(cursor, (0, 0));
        let mut write_pos = span_offsets[..rank.allocations.len()].to_vec();
        for &(alloc_idx, start, end) in &init_records {
            let slot = write_pos[alloc_idx];
            flat_spans[slot] = (start, end);
            write_pos[alloc_idx] = slot + 1;
        }
        // Check overlap per allocation while keeping the exact lexicographically
        // smallest allocation-name precedence of a `BTreeMap` walk.
        let mut min_overlap_name: Option<&str> = None;
        for alloc_idx in 0..rank.allocations.len() {
            let lo = span_offsets[alloc_idx];
            let hi = span_offsets[alloc_idx + 1];
            if hi - lo <= 1 {
                continue;
            }
            let runs = &mut flat_spans[lo..hi];
            if runs.windows(2).any(|pair| pair[0].0 > pair[1].0) {
                runs.sort_unstable();
            }
            if runs.windows(2).any(|pair| pair[1].0 < pair[0].1) {
                let name = rank.allocations[alloc_idx].name.as_str();
                if min_overlap_name.is_none_or(|prev| name < prev) {
                    min_overlap_name = Some(name);
                }
            }
        }
        if let Some(name) = min_overlap_name {
            return Err(Error::Manifest(words.initializer_overlap(name)));
        }
    }

    let mut resource_ids: FastSet<u64> = fast_set_with_capacity(rank.resources.len());
    let mut kinds = Vec::with_capacity(rank.resources.len());
    for (index, resource) in rank.resources.iter().enumerate() {
        if resource.resource_id == 0 || !resource_ids.insert(resource.resource_id) {
            return Err(Error::Manifest(words.resource_id(index, resource)));
        }
        if !matches!(resource.kind, 1 | 2) {
            return Err(Error::Manifest(words.resource_kind(resource)));
        }
        kinds.push(resource.kind);
        if !is_parse {
            if let Some(cache) = desc_cache.as_mut() {
                cache.check_slice(
                    payload.expect("package authority carries its package"),
                    &resource.stored,
                )?;
            }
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

    let mut module_names: FastSet<&str> = fast_set_with_capacity(rank.modules.len());
    let mut symbols: FastSet<&str> = fast_set_with_capacity(8);
    for module in &rank.modules {
        if module.name.is_empty() || !module_names.insert(module.name.as_str()) {
            return Err(Error::Manifest(words.module_name(module)));
        }
        let kind = kinds.get(module.cubin as usize);
        if kind != Some(&1) {
            if kind.is_none() && !is_parse {
                return Err(Error::Manifest(words.module_missing_resource(module, rank)));
            }
            return Err(Error::Manifest(words.module_cubin(module)));
        }
        let check_dups = module.globals.len() > 1;
        if check_dups {
            symbols.clear();
        }
        for global in &module.globals {
            if global.symbol.is_empty() || (check_dups && !symbols.insert(global.symbol.as_str())) {
                return Err(Error::Manifest(words.global_symbol(module, global)));
            }
            if is_parse {
                if global.contents.role != 3 {
                    return Err(Error::Manifest(words.global_role(module, global)));
                }
            } else if let Some(cache) = desc_cache.as_mut() {
                cache.check_use(
                    payload.expect("package authority carries its package"),
                    &global.contents,
                    &[3],
                )?;
            }
            if global.nbytes == 0 || global.contents.slice.nbytes != global.nbytes {
                return Err(Error::Manifest(words.global_length(module, global)));
            }
            if !is_parse && !global.relocations.is_empty() {
                let span = [(0, global.nbytes)];
                relocation_bounds(
                    payload,
                    &global.relocations,
                    global.nbytes,
                    &extents_by_name,
                    Some(&span),
                    |message| words.global_relocation(module, global, message),
                )?;
            }
        }
    }

    let mut last_module: &str = "";
    for function in &rank.functions {
        let mod_name = function.module.as_str();
        if mod_name.is_empty() || (mod_name != last_module && !module_names.contains(mod_name)) {
            return Err(Error::Manifest(words.function_module(function)));
        }
        last_module = mod_name;
        if function.symbol.is_empty() || (is_parse && function.parameter_sizes.len() > 128) {
            return Err(Error::Manifest(words.function_symbol(function)));
        }
    }

    let mut graph_names: FastSet<&str> = fast_set_with_capacity(rank.graphs.len());
    for graph in &rank.graphs {
        if graph.name.is_empty() || !graph_names.insert(graph.name.as_str()) {
            return Err(Error::Manifest(words.graph_name(graph)));
        }
        let kind = kinds.get(graph.resource as usize);
        if kind != Some(&2) {
            if kind.is_none() && !is_parse {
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
    if need_reloc_spans {
        for (alloc_idx, allocation) in rank.allocations.iter().enumerate() {
            if allocation.relocations.is_empty() {
                continue;
            }
            let extent = alloc_extents[alloc_idx];
            let lo = span_offsets[alloc_idx];
            let hi = span_offsets[alloc_idx + 1];
            let own_spans = (lo < hi).then_some(&flat_spans[lo..hi]);
            relocation_bounds(
                payload,
                &allocation.relocations,
                extent,
                &extents_by_name,
                own_spans,
                |message| words.allocation_relocation(allocation, message),
            )?;
        }
    }
    Ok(())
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

fn relocation_bounds(
    payload: Option<&Payload2>,
    relocations: &[Relocation],
    extent: u64,
    extents: &FastMap<&str, (usize, u64)>,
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
    let mut layers: FastSet<u32> = fast_set_with_capacity(planned.tables.len());
    let mut buffer_owners: FastSet<&str> = fast_set_with_capacity(planned.tables.len() * 3);
    let mut events: FastSet<&str> = fast_set_with_capacity(planned.tables.len());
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
            if !buffer_owners.insert(buffer.as_str()) {
                return Err(Error::Manifest(format!(
                    "Engram buffer {buffer} is bound by more than one table"
                )));
            }
        }
        if !events.insert(table.ready_event.as_str()) {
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
                    let row_bytes = if label == "weights" {
                        weight_row
                    } else {
                        scale_row
                    };
                    let expected = shard.rows.checked_mul(row_bytes).ok_or_else(|| {
                        Error::Manifest(format!(
                            "Engram table {} partition {} {label} byte extent overflows u64",
                            table.layer, shard.rank
                        ))
                    })?;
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
                let expected = table.rows.checked_mul(row_bytes).ok_or_else(|| {
                    Error::Manifest(format!(
                        "Engram table {} {label} byte extent overflows u64",
                        table.layer
                    ))
                })?;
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
        let selected_weights = table.selected_rows.checked_mul(weight_row).ok_or_else(|| {
            Error::Manifest(format!(
                "Engram table {} selected weights byte extent overflows u64",
                table.layer
            ))
        })?;
        let selected_scales = table.selected_rows.checked_mul(scale_row).ok_or_else(|| {
            Error::Manifest(format!(
                "Engram table {} selected scales byte extent overflows u64",
                table.layer
            ))
        })?;
        if table.selected_rows == 0
            || selected_weights != table.weights_bytes
            || selected_scales != table.scales_bytes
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
        .map(|graph| {
            super::facts::validate_packed_capacity(
                &graph.name,
                &graph.kind,
                graph.batch_capacity,
                graph.token_capacity,
                graph.packed_token_capacity,
            )?;
            Ok(graph)
        })
        .collect::<Result<_>>()?;
    let tokens = consumers
        .iter()
        .map(|graph| packed_tokens(graph))
        .max()
        .ok_or_else(|| Error::Manifest(attribution.catalog_consumer_missing()))?;
    if tokens == 0 {
        return Err(Error::Manifest(attribution.zero_tokens()));
    }

    let mut buffer_by_name: FastMap<&str, &Buffer> =
        fast_map_with_capacity(execution.buffers.len());
    for buffer in &execution.buffers {
        buffer_by_name.entry(buffer.name.as_str()).or_insert(buffer);
    }
    let mut rank_events: FastSet<&str> = fast_set_with_capacity(rank.events.len());
    for event in &rank.events {
        rank_events.insert(event.as_str());
    }
    let mut alloc_by_name: FastMap<&str, &Allocation> =
        fast_map_with_capacity(rank.allocations.len());
    for allocation in &rank.allocations {
        alloc_by_name
            .entry(allocation.name.as_str())
            .or_insert(allocation);
    }

    let mut owners: FastSet<&str> = fast_set_with_capacity(planned.tables.len() * 5);
    for (table, wire_table) in planned.tables.iter().zip(wire.tables.iter()) {
        let buffer = |name: &str| buffer_by_name.get(name).copied();
        for (kind, name) in [
            ("weight buffer", &table.weight_buffer),
            ("scale buffer", &table.scale_buffer),
            ("hash buffer", &table.hash_buffer),
        ] {
            if !owners.insert(name.as_str()) {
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
        let staged_rows = tokens.checked_mul(staged).ok_or_else(|| {
            Error::Manifest(format!(
                "{} token-by-staged-head row count overflows u64",
                attribution.prefix(table.layer)
            ))
        })?;
        validate_engram_buffer(
            weight_buffer,
            "uint8",
            &[staged_rows, weight_row],
            1,
            table.layer,
            "weights",
        )?;
        validate_engram_buffer(
            scale_buffer,
            "uint8",
            &[staged_rows, scale_row],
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
            if !owners.insert(table.request_buffer.as_str()) {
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
            let request_rows = staged_rows.checked_add(1).ok_or_else(|| {
                Error::Manifest(format!(
                    "{} request buffer row count overflows u64",
                    attribution.prefix(table.layer)
                ))
            })?;
            validate_engram_buffer(
                request,
                "int64",
                &[request_rows],
                8,
                table.layer,
                "requests",
            )?;
            validate_engram_mailbox(&alloc_by_name, request, "request", attribution)?;
        }
        if !wire_table.prefetch_buffer.is_empty() {
            // Upstream's advisory prefetch mailbox (hyperflare-inference #566):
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
            if !owners.insert(name.as_str()) {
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
            let max_slots = staged_rows.checked_add(2).ok_or_else(|| {
                Error::Manifest(format!(
                    "{} prefetch buffer row bound overflows u64",
                    attribution.prefix(table.layer)
                ))
            })?;
            if prefetch.dtype != "int64"
                || prefetch.shape.len() != 1
                || prefetch.strides != [1]
                || prefetch.nbytes != slots.saturating_mul(8)
                || !(3..=max_slots).contains(&slots)
            {
                return Err(Error::Manifest(format!(
                    "Engram table {} prefetch buffer {name} is {} {:?} ({} B); \
                     expected int64 [3..={max_slots}]",
                    table.layer,
                    prefetch.dtype,
                    prefetch.shape,
                    prefetch.nbytes
                )));
            }
            validate_engram_mailbox(&alloc_by_name, prefetch, "prefetch", attribution)?;
        }
        if planned.token_map.is_empty() {
            for graph in &consumers {
                let bytes = packed_tokens(graph)
                    .checked_mul(staged)
                    .and_then(|rows| rows.checked_mul(8))
                    .ok_or_else(|| {
                        Error::Manifest(format!(
                            "{} bytes required by {} overflow u64",
                            attribution.prefix(table.layer),
                            graph.name
                        ))
                    })?;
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
    alloc_by_name: &FastMap<&str, &Allocation>,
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

#[cfg(test)]
mod coldboot_perf_tests {
    use super::*;
    use crate::pb::{put_bytes, put_msg, put_str, put_u64, put_varint};

    fn put_packed(out: &mut Vec<u8>, field_num: u32, vals: &[u64]) {
        let mut buf = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            put_varint(&mut buf, v);
        }
        put_bytes(out, field_num, &buf);
    }

    fn pb_slice(id: &[u8; 32], offset: u64, nbytes: u64) -> Vec<u8> {
        let mut out = Vec::with_capacity(48);
        put_bytes(&mut out, 1, id);
        put_u64(&mut out, 2, offset);
        put_u64(&mut out, 3, nbytes);
        out
    }

    fn pb_use(id: &[u8; 32], offset: u64, nbytes: u64, role: u64) -> Vec<u8> {
        let mut out = Vec::with_capacity(56);
        put_msg(&mut out, 1, &pb_slice(id, offset, nbytes));
        put_u64(&mut out, 2, role);
        out
    }

    fn pb_desc(id: &[u8; 32], nbytes: u64) -> Vec<u8> {
        let mut out = Vec::with_capacity(48);
        put_bytes(&mut out, 1, id);
        put_u64(&mut out, 2, nbytes);
        out
    }

    struct ScalePackage {
        _dir: PathBuf,
        path: PathBuf,
        public_key: [u8; 32],
        rank0_raw: Vec<u8>,
    }

    impl Drop for ScalePackage {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self._dir);
        }
    }

    fn build_dsv41_scale_package(world: u32, with_tuning: bool) -> ScalePackage {
        use ed25519_dalek::{Signer, SigningKey};

        let sk = SigningKey::from_bytes(&[42u8; 32]);
        let pk = sk.verifying_key().to_bytes();
        let signer = sha256(&pk);
        let package_id = sha256(b"dsv41-scale-coldboot-bench-pkg");
        let sign = |kind: u32, first: u32, second: u32, body: &[u8]| -> Vec<u8> {
            sk.sign(&crate::crypto::signature_message_v5(
                &package_id,
                &signer,
                kind,
                first,
                second,
                body,
            ))
            .to_bytes()
            .to_vec()
        };

        let n_allocs = 256usize;
        let inits_per_alloc = 8usize;
        let n_prepared = 2048usize;
        let n_modules = 4096usize;
        let n_functions = 6144usize;
        let n_spec_graphs = 24usize;
        let n_unserved = 8usize;
        let n_buffers = 256usize;
        let n_assets = 4usize;

        // Shared backing tensors: weights (4), resources (2), globals (1), assets (4).
        let weight_blob_len = 256 * 1024usize;
        let res_blob_len = 256 * 1024usize;
        let global_blob_len = 128 * 1024usize;

        let mut payload_tensors: Vec<(String, Vec<u8>)> = Vec::new();
        let mut loc_entries: Vec<([u8; 32], String)> = Vec::new();

        let mut weight_ids = Vec::with_capacity(4);
        for w in 0..4u8 {
            let mut blob = vec![0x10u8.wrapping_add(w); weight_blob_len];
            blob[0] = w;
            let id = sha256(&blob);
            let tname = format!("payloads.weights.{w}");
            loc_entries.push((id, tname.clone()));
            payload_tensors.push((tname, blob));
            weight_ids.push(id);
        }

        // Valid tiny zstd frame for resources.
        let zstd_frame = zstd::bulk::compress(b"cubin-or-graph-stub", 1).expect("zstd");
        let frame_sha = sha256(&zstd_frame);
        let frame_len = zstd_frame.len() as u64;
        let mut res_blob = vec![0u8; res_blob_len];
        res_blob[..zstd_frame.len()].copy_from_slice(&zstd_frame);
        let res_id = sha256(&res_blob);
        loc_entries.push((res_id, "payloads.resources.0".into()));
        payload_tensors.push(("payloads.resources.0".into(), res_blob));

        let global_blob = vec![0x33u8; global_blob_len];
        let global_id = sha256(&global_blob);
        loc_entries.push((global_id, "payloads.globals.0".into()));
        payload_tensors.push(("payloads.globals.0".into(), global_blob));

        let mut asset_ids = Vec::with_capacity(n_assets);
        let mut asset_shas = Vec::with_capacity(n_assets);
        let mut asset_lens = Vec::with_capacity(n_assets);
        for a in 0..n_assets {
            let bytes = format!("{{\"asset\":{a},\"kind\":\"frontend\"}}").into_bytes();
            let id = sha256(&bytes);
            let tname = format!("payloads.asset.{a}");
            loc_entries.push((id, tname.clone()));
            asset_lens.push(bytes.len() as u64);
            asset_ids.push(id);
            asset_shas.push(id);
            payload_tensors.push((tname, bytes));
        }

        // Locations protobuf.
        let mut locations_pb = Vec::new();
        put_u64(&mut locations_pb, 1, 2);
        for (id, tname) in &loc_entries {
            let mut loc = Vec::new();
            put_bytes(&mut loc, 1, id);
            put_str(&mut loc, 2, "");
            put_str(&mut loc, 3, tname);
            put_msg(&mut locations_pb, 2, &loc);
        }

        type BenchGraphSpec = (
            String,
            &'static str,
            u64,
            u64,
            u64,
            u64,
            Option<u64>,
            Option<u64>,
            Option<bool>,
            u64,
            u64,
        );
        // Graph names: 1 init + 1 restore + 1 snapshot + 8 prefill + 8 decode +
        // 24 speculative (packed-speculative{B}x8-drafts7-tokens{P}) + 8 unserved copy-speculative.
        let mut graph_specs: Vec<BenchGraphSpec> = Vec::new();
        graph_specs.push(("init".into(), "init", 1, 1, 0, 1, None, None, None, 0, 0));
        graph_specs.push((
            "restore".into(),
            "restore",
            1,
            1,
            0,
            2,
            None,
            None,
            None,
            0,
            0,
        ));
        graph_specs.push((
            "snapshot".into(),
            "snapshot",
            1,
            1,
            0,
            3,
            None,
            None,
            None,
            0,
            0,
        ));
        for i in 0..8u64 {
            let tok = 128 * (i + 1);
            graph_specs.push((
                format!("prefill{tok}"),
                "prefill",
                1,
                tok,
                0,
                4,
                None,
                None,
                None,
                0,
                0,
            ));
        }
        for i in 0..8u64 {
            let b = 1u64 << (i % 6);
            graph_specs.push((
                format!("decode{b}_{i}"),
                "decode",
                b,
                1,
                0,
                5,
                None,
                None,
                None,
                0,
                0,
            ));
        }
        for i in 0..n_spec_graphs {
            let b = (i as u64) + 1;
            let p = b * 8;
            let name = if i % 2 == 0 {
                format!("packed-speculative{b}x8-drafts7-tokens{p}")
            } else {
                format!("narrow-packed-speculative{b}x8-drafts7-tokens{p}")
            };
            graph_specs.push((
                name,
                "speculative",
                b,
                8,
                p,
                8,
                Some(7),
                Some(8),
                Some(true),
                1,
                7,
            ));
        }
        for i in 0..n_unserved {
            let b = (i as u64) + 1;
            graph_specs.push((
                format!("copy-speculative{b}x4"),
                "speculative",
                b,
                4,
                0,
                8,
                Some(3),
                Some(4),
                Some(true),
                2,
                0,
            ));
        }
        let n_graphs = graph_specs.len();

        // SemanticContract protobuf.
        let mut contract_pb = Vec::new();
        put_u64(&mut contract_pb, 1, 3); // contract version 3
        put_u64(&mut contract_pb, 2, 129280);
        for (gname, _, _, _, _, op_kind, _, _, _, _, _) in &graph_specs {
            let mut gc = Vec::new();
            put_str(&mut gc, 1, gname);
            let mut in_view = Vec::new();
            put_str(&mut in_view, 1, "input_ids");
            put_msg(&mut gc, 2, &in_view);
            if *op_kind == 8 {
                let mut lim_view = Vec::new();
                put_str(
                    &mut lim_view,
                    1,
                    crate::contract::SPECULATIVE_PREFIX_LIMIT_BUFFER,
                );
                put_msg(&mut gc, 2, &lim_view);
                let mut sv = Vec::new();
                put_str(&mut sv, 1, "draft_cursor");
                let mut dc = Vec::new();
                put_msg(&mut dc, 1, &sv);
                put_msg(&mut gc, 5, &dc);
            }
            put_u64(&mut gc, 8, *op_kind);
            if with_tuning && *op_kind != 8 {
                let mut tb = Vec::new();
                put_str(&mut tb, 1, "tuned_out_0");
                put_str(&mut tb, 2, "tune_graph_0");
                put_msg(&mut gc, 9, &tb);
            }
            put_msg(&mut contract_pb, 6, &gc);
        }

        // Build each RankBody.
        let deployment_id = "dsv41-dp4-ep4-sm120";
        let mut rank_bodies: Vec<Vec<u8>> = Vec::with_capacity(world as usize);
        let mut rank_commitments: Vec<(u32, [u8; 32])> = Vec::with_capacity(world as usize);

        for r in 0..world {
            let mut rb = Vec::with_capacity(2 * 1024 * 1024);
            put_u64(&mut rb, 1, u64::from(r));
            put_str(&mut rb, 2, deployment_id);

            // Context
            let mut ctx = Vec::new();
            put_u64(&mut ctx, 1, 24);
            put_msg(&mut rb, 3, &ctx);

            // Reservation
            let base_va = (u64::from(r) + 1) << 36;
            let mut resv = Vec::new();
            put_u64(&mut resv, 1, base_va);
            put_u64(&mut resv, 2, 1u64 << 32);
            put_msg(&mut rb, 4, &resv);

            // Allocations (256): each 4 MiB, aligned to 4096.
            let alloc_size = 4u64 << 20;
            for a in 0..n_allocs {
                let mut alloc = Vec::new();
                let aname = format!("weights_layer_{a:03}");
                put_str(&mut alloc, 1, &aname);
                put_u64(&mut alloc, 2, alloc_size);
                put_u64(&mut alloc, 3, 4096);
                put_u64(&mut alloc, 4, base_va + (a as u64) * alloc_size);
                put_u64(&mut alloc, 5, 0); // Device
                put_msg(&mut rb, 5, &alloc);
            }

            // Initializers (256 * 8 = 2048): 64 B each inside weights_layer_{a:03}.
            for a in 0..n_allocs {
                let aname = format!("weights_layer_{a:03}");
                let wid = &weight_ids[a & 3];
                for j in 0..inits_per_alloc {
                    let mut init = Vec::new();
                    put_str(&mut init, 1, &aname);
                    let dst_off = (j as u64) * 1024;
                    put_u64(&mut init, 2, dst_off);
                    let src_off =
                        ((a * inits_per_alloc + j) as u64 * 64) % (weight_blob_len as u64 - 64);
                    put_msg(&mut init, 3, &pb_use(wid, src_off, 64, 1));
                    put_msg(&mut rb, 6, &init);
                }
            }

            // Rank-local descriptors (all weight/resource/global payloads).
            for wid in &weight_ids {
                put_msg(&mut rb, 7, &pb_desc(wid, weight_blob_len as u64));
            }
            put_msg(&mut rb, 7, &pb_desc(&res_id, res_blob_len as u64));
            put_msg(&mut rb, 7, &pb_desc(&global_id, global_blob_len as u64));

            // Resources: n_modules cubins (kind=1) + n_graphs graphs (kind=2) + optional tuning graph.
            let extra_tune = usize::from(with_tuning);
            let total_res = n_modules + n_graphs + extra_tune;
            for idx in 0..total_res {
                let res_num = (u64::from(r) + 1) * 100_000 + (idx as u64) + 1;
                let kind = if idx < n_modules { 1u64 } else { 2u64 };
                let mut res_msg = Vec::new();
                put_u64(&mut res_msg, 1, res_num);
                put_u64(&mut res_msg, 2, kind);
                put_msg(&mut res_msg, 3, &pb_slice(&res_id, 0, frame_len));
                put_u64(&mut res_msg, 4, 19);
                put_u64(&mut res_msg, 5, MAX_CHUNK as u64);
                put_bytes(&mut res_msg, 6, &frame_sha);
                put_msg(&mut rb, 8, &res_msg);
            }

            // Modules: 4096 modules, each with 1 module global.
            for m in 0..n_modules {
                let mut mm = Vec::new();
                put_str(&mut mm, 1, &format!("cubin_mod_{m:05}"));
                put_u64(&mut mm, 2, m as u64);
                let mut gm = Vec::new();
                put_str(&mut gm, 1, &format!("g_sym_{m:05}"));
                put_u64(&mut gm, 2, 16);
                let goff = ((m as u64) * 16) % (global_blob_len as u64 - 16);
                put_msg(&mut gm, 3, &pb_use(&global_id, goff, 16, 3));
                put_msg(&mut mm, 3, &gm);
                put_msg(&mut rb, 9, &mm);
            }

            // Functions: 6144 functions, each with 8 parameter sizes + 2 attributes.
            for f in 0..n_functions {
                let mut fm = Vec::new();
                put_str(&mut fm, 1, &format!("cubin_mod_{:05}", f % n_modules));
                put_str(&mut fm, 2, &format!("kernel_fn_{f:05}"));
                put_packed(&mut fm, 3, &[8, 8, 8, 8, 4, 4, 8, 8]);
                for (aid, aval) in [(1u64, 49152u64), (8u64, 1u64)] {
                    let mut am = Vec::new();
                    put_u64(&mut am, 1, aid);
                    put_u64(&mut am, 2, aval);
                    put_msg(&mut fm, 4, &am);
                }
                put_msg(&mut rb, 10, &fm);
            }

            // Graphs.
            for (gi, (gname, ..)) in graph_specs.iter().enumerate() {
                let mut gm = Vec::new();
                put_str(&mut gm, 1, gname);
                put_u64(&mut gm, 2, 0);
                put_u64(&mut gm, 3, (n_modules + gi) as u64);
                put_u64(&mut gm, 4, 128);
                put_u64(&mut gm, 5, 256);
                put_msg(&mut rb, 11, &gm);
            }
            if with_tuning {
                let mut gm = Vec::new();
                put_str(&mut gm, 1, "tune_graph_0");
                put_u64(&mut gm, 2, 0);
                put_u64(&mut gm, 3, (n_modules + n_graphs) as u64);
                put_u64(&mut gm, 4, 8);
                put_u64(&mut gm, 5, 16);
                put_msg(&mut rb, 11, &gm);
            }

            // Execution block.
            let mut exec = Vec::new();
            put_u64(&mut exec, 1, 6); // ABI 6
            put_u64(&mut exec, 2, 32); // concurrency
            put_u64(&mut exec, 3, 4096); // input_frame_bytes
            for b in 0..n_buffers {
                let mut bm = Vec::new();
                let (bname, bdtype, bshape, bstrides, bnbytes) = if b == 0 {
                    (
                        "input_ids".to_string(),
                        "int64",
                        vec![32u64],
                        vec![1u64],
                        256u64,
                    )
                } else if b == 1 {
                    (
                        "completion_records".to_string(),
                        "int64",
                        vec![2u64, 32, 24],
                        vec![768u64, 24, 1],
                        2 * 32 * 24 * 8,
                    )
                } else if b == 2 && with_tuning {
                    (
                        "tune_status_0".to_string(),
                        "int32",
                        vec![1u64],
                        vec![1u64],
                        4u64,
                    )
                } else if b == 3 && with_tuning {
                    (
                        "tuned_out_0".to_string(),
                        "uint8",
                        vec![1024u64],
                        vec![1u64],
                        1024u64,
                    )
                } else {
                    (
                        format!("buf_{b:04}"),
                        "uint8",
                        vec![1024u64],
                        vec![1u64],
                        1024u64,
                    )
                };
                put_str(&mut bm, 1, &bname);
                put_u64(&mut bm, 2, bnbytes);
                put_str(&mut bm, 3, bdtype);
                put_packed(&mut bm, 4, &bshape);
                put_packed(&mut bm, 5, &bstrides);
                let mut bref = Vec::new();
                put_str(&mut bref, 1, &format!("weights_layer_{:03}", b % n_allocs));
                put_u64(&mut bref, 2, 65536 + (b as u64) * 4096);
                put_msg(&mut bm, 6, &bref);
                put_msg(&mut exec, 4, &bm);
            }
            for (gname, kind, bcap, tcap, pcap, op_kind, dt, vt, se, ds, cw) in &graph_specs {
                let mut ge = Vec::new();
                put_str(&mut ge, 1, gname);
                put_str(&mut ge, 2, kind);
                put_str(&mut ge, 3, "general");
                put_u64(&mut ge, 4, *bcap);
                put_u64(&mut ge, 5, *tcap);
                let mut ib = Vec::new();
                put_str(&mut ib, 1, "input_ids");
                put_u64(&mut ib, 2, 0);
                put_u64(&mut ib, 3, 256);
                put_msg(&mut ge, 6, &ib);
                if let Some(v) = *dt {
                    put_u64(&mut ge, 7, v);
                }
                if let Some(v) = *vt {
                    put_u64(&mut ge, 8, v);
                }
                put_u64(&mut ge, 9, *ds);
                if let Some(v) = *se {
                    put_u64(&mut ge, 10, u64::from(v));
                }
                put_u64(&mut ge, 13, *pcap);
                put_u64(&mut ge, 14, *cw);
                if with_tuning && *op_kind != 8 {
                    let mut tb = Vec::new();
                    put_str(&mut tb, 1, "tuned_out_0");
                    put_str(&mut tb, 2, "tune_graph_0");
                    put_msg(&mut ge, 15, &tb);
                }
                put_msg(&mut exec, 5, &ge);
            }
            if with_tuning {
                let mut tg = Vec::new();
                put_str(&mut tg, 1, "tune_graph_0");
                put_str(&mut tg, 2, "tuned_out_0");
                put_str(&mut tg, 3, "tune_status_0");
                put_msg(&mut exec, 6, &tg);
            }
            put_u64(&mut exec, 7, 8); // completion_token_capacity
            put_msg(&mut rb, 14, &exec);

            // PreparedWeightCatalog (2048 views).
            let mut pwc = Vec::new();
            put_u64(&mut pwc, 1, 1);
            for v in 0..n_prepared {
                let mut vw = Vec::new();
                put_str(
                    &mut vw,
                    1,
                    &format!("model.layers.{}.proj.{}.weight", v / 32, v % 32),
                );
                put_str(&mut vw, 2, "weights");
                put_str(&mut vw, 3, "fp8");
                put_u64(&mut vw, 4, 1);
                put_packed(&mut vw, 5, &[32, 32]);
                put_packed(&mut vw, 6, &[32, 1]);
                put_str(&mut vw, 7, "row_major");
                put_u64(&mut vw, 8, (v % n_allocs) as u64);
                put_u64(&mut vw, 9, ((v / n_allocs) as u64) * 1024);
                put_u64(&mut vw, 10, 1024);
                let mut src = Vec::new();
                put_str(&mut src, 1, &format!("src.t.{v}"));
                let mut rng = Vec::new();
                put_u64(&mut rng, 1, 0);
                put_u64(&mut rng, 2, 1024);
                put_msg(&mut src, 2, &rng);
                put_msg(&mut vw, 12, &src);
                put_msg(&mut pwc, 2, &vw);
            }
            put_msg(&mut rb, 16, &pwc);

            rank_commitments.push((r, sha256(&rb)));
            rank_bodies.push(rb);
        }

        // ServingContract.
        let mut serving = Vec::new();
        put_str(&mut serving, 1, "deepseek-v41-scale");
        put_str(&mut serving, 2, "scale-id");
        put_bytes(&mut serving, 3, &contract_pb);
        put_u64(&mut serving, 4, 131072);
        put_u64(&mut serving, 5, 4096);
        put_u64(&mut serving, 6, 4096);
        put_u64(&mut serving, 7, 128);
        put_u64(&mut serving, 8, 64);
        put_u64(&mut serving, 9, 64);
        put_u64(&mut serving, 16, 32);

        // DeploymentBody.
        let mut dep_body = Vec::new();
        put_str(&mut dep_body, 1, deployment_id);
        put_packed(&mut dep_body, 2, &[12, 0]); // sm_120
        put_u64(&mut dep_body, 3, u64::from(world));
        put_bytes(&mut dep_body, 4, &serving);
        for &(r, digest) in &rank_commitments {
            let mut rc = Vec::new();
            put_u64(&mut rc, 1, u64::from(r));
            put_bytes(&mut rc, 2, &digest);
            put_msg(&mut dep_body, 9, &rc);
        }
        let dep_digest = sha256(&dep_body);

        // PackageBody.
        let mut pkg_body = Vec::new();
        put_u64(&mut pkg_body, 1, 2);
        put_bytes(&mut pkg_body, 2, &package_id);
        put_str(&mut pkg_body, 3, "deepseek-v41");
        put_str(&mut pkg_body, 4, "sm120");
        let mut pub_meta = Vec::new();
        put_str(&mut pub_meta, 1, "local-development");
        put_str(&mut pub_meta, 2, "local-development");
        put_u64(&mut pub_meta, 3, 1);
        put_msg(&mut pkg_body, 5, &pub_meta);
        for a in 0..n_assets {
            put_msg(&mut pkg_body, 8, &pb_desc(&asset_ids[a], asset_lens[a]));
            let mut asset = Vec::new();
            put_str(&mut asset, 1, &format!("asset_{a}.json"));
            put_msg(&mut asset, 2, &pb_use(&asset_ids[a], 0, asset_lens[a], 6));
            put_bytes(&mut asset, 3, &asset_shas[a]);
            put_msg(&mut pkg_body, 9, &asset);
        }
        let mut dep_comm = Vec::new();
        put_str(&mut dep_comm, 1, deployment_id);
        put_bytes(&mut dep_comm, 2, &dep_digest);
        put_msg(&mut pkg_body, 10, &dep_comm);

        // ProtectedPackage envelope.
        let mut env = Vec::new();
        put_u64(&mut env, 1, 2);
        put_bytes(&mut env, 2, &package_id);
        put_bytes(&mut env, 3, &signer);
        put_bytes(&mut env, 4, &pkg_body);
        put_bytes(&mut env, 5, &sign(1, 0, 0, &pkg_body));

        let mut sd = Vec::new();
        put_u64(&mut sd, 1, 0);
        put_bytes(&mut sd, 2, &dep_body);
        put_bytes(&mut sd, 3, &sign(2, 0, 0, &dep_body));
        put_msg(&mut env, 6, &sd);

        for (r, rb) in rank_bodies.iter().enumerate() {
            let mut sr = Vec::new();
            put_u64(&mut sr, 1, 0);
            put_u64(&mut sr, 2, r as u64);
            put_bytes(&mut sr, 3, rb);
            put_bytes(&mut sr, 4, &sign(3, 0, r as u32, rb));
            put_msg(&mut env, 7, &sr);
        }

        let container = build_container(&env, &locations_pb, None, &payload_tensors);
        let dir = std::env::temp_dir().join(format!(
            "ember-p2-coldboot-bench-{}-{}",
            std::process::id(),
            NEXT_TEMP.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).expect("mkdir");
        let path = dir.join("model.safetensors");
        std::fs::write(&path, &container).expect("write container");

        ScalePackage {
            _dir: dir,
            path,
            public_key: pk,
            rank0_raw: rank_bodies.into_iter().next().expect("rank 0"),
        }
    }

    fn fnv_mix(mut h: u64, bytes: &[u8]) -> u64 {
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x1000_0000_01b3);
        }
        h
    }

    fn payload_checksum(p2: &Payload2) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        h = fnv_mix(h, &(p2.world as u64).to_le_bytes());
        h = fnv_mix(h, &(p2.directory.files.len() as u64).to_le_bytes());
        h = fnv_mix(h, &(p2.steps.len() as u64).to_le_bytes());
        h = fnv_mix(h, &p2.payload_len.to_le_bytes());
        for view in &p2.rank_views {
            h = fnv_mix(h, &view.rank.to_le_bytes());
            h = fnv_mix(h, &view.body_sha256);
            h = fnv_mix(h, &(view.tensors.len() as u64).to_le_bytes());
            h = fnv_mix(h, &(view.storage_extents.len() as u64).to_le_bytes());
            h = fnv_mix(h, &(view.steps.len() as u64).to_le_bytes());
            h = fnv_mix(h, &(view.descriptors.len() as u64).to_le_bytes());
            if let Some(first) = view.tensors.first() {
                h = fnv_mix(h, first.name.as_bytes());
            }
            if let Some(last) = view.tensors.last() {
                h = fnv_mix(h, last.name.as_bytes());
            }
            if let Some(ext) = view.storage_extents.last() {
                h = fnv_mix(h, ext.name.as_bytes());
                h = fnv_mix(h, ext.source.as_bytes());
            }
        }
        h
    }

    #[test]
    #[ignore]
    fn bench_payload2_coldboot_dsv41_scale() {
        let pkg = build_dsv41_scale_package(4, false);
        let tuned_pkg = build_dsv41_scale_package(4, true);

        let mut primary = File::open(&pkg.path).expect("open primary");
        let layout = container::read_header(&mut primary).expect("read header");
        let mut tuned_primary = File::open(&tuned_pkg.path).expect("open tuned primary");
        let tuned_layout = container::read_header(&mut tuned_primary).expect("read tuned header");

        // Warmup.
        let p2_warm = Payload2::open(&pkg.path, &layout, &mut primary).expect("open warm");
        p2_warm.verify_signatures(&pkg.public_key).expect("sigs");
        p2_warm.validate_authenticated().expect("val");
        let mut sources = p2_warm.new_sources().expect("sources");
        p2_warm
            .validate_stored_layout(&mut sources)
            .expect("layout");
        let spans_warm = p2_warm.stored_spans().expect("spans");
        let plan_warm = p2_warm.stored_plan().expect("plan");
        let p2_tuned =
            Payload2::open(&tuned_pkg.path, &tuned_layout, &mut tuned_primary).expect("open tuned");

        // 1. parse_rank_with_descriptors (includes RankAuthority::Parse validate_rank)
        let iters_parse = 5;
        let t0 = Instant::now();
        let mut parse_chk = 0u64;
        for _ in 0..iters_parse {
            let parsed = parse_rank_with_descriptors(&pkg.rank0_raw).expect("parse rank");
            parse_chk ^= (parsed.rank.modules.len() as u64)
                .wrapping_add(parsed.rank.functions.len() as u64)
                .wrapping_add(parsed.rank.initializers.len() as u64)
                .wrapping_add(parsed.descriptors.len() as u64);
        }
        let parse_us = t0.elapsed().as_secs_f64() * 1e6 / iters_parse as f64;

        // 2. Payload2::open (4-rank full open: manifest + locations + parallel parse + parallel plan)
        let iters_open = 5;
        let t0 = Instant::now();
        let mut open_chk = 0u64;
        for _ in 0..iters_open {
            let p2 = Payload2::open(&pkg.path, &layout, &mut primary).expect("open");
            open_chk = payload_checksum(&p2);
        }
        let open_us = t0.elapsed().as_secs_f64() * 1e6 / iters_open as f64;

        // 3. verify_signatures (cold, uncached envelope)
        let iters_sig = 5;
        let t0 = Instant::now();
        let mut sig_chk = 0u64;
        for _ in 0..iters_sig {
            sig_chk ^= p2_warm.verify_signatures(&pkg.public_key).expect("sigs") as u64;
        }
        let sig_us = t0.elapsed().as_secs_f64() * 1e6 / iters_sig as f64;

        // 4. validate_authenticated (4-rank schema + execution shape + tuning + steps)
        let iters_val = 10;
        let t0 = Instant::now();
        for _ in 0..iters_val {
            p2_warm.validate_authenticated().expect("val");
        }
        let val_us = t0.elapsed().as_secs_f64() * 1e6 / iters_val as f64;

        // 5. validate_stored_layout (41,220 steps)
        let iters_layout = 20;
        let t0 = Instant::now();
        for _ in 0..iters_layout {
            let mut src = p2_warm.new_sources().expect("src");
            p2_warm.validate_stored_layout(&mut src).expect("layout");
        }
        let layout_us = t0.elapsed().as_secs_f64() * 1e6 / iters_layout as f64;

        // 6. stored_spans (41,220 steps)
        let iters_spans = 20;
        let t0 = Instant::now();
        let mut spans_chk = 0u64;
        for _ in 0..iters_spans {
            let spans = p2_warm.stored_spans().expect("spans");
            let mut h = spans.len() as u64;
            for s in &spans {
                h = fnv_mix(h, &s.id);
                h = fnv_mix(h, &s.size.to_le_bytes());
            }
            spans_chk = h;
        }
        let spans_us = t0.elapsed().as_secs_f64() * 1e6 / iters_spans as f64;

        // 7. stored_plan (41,220 steps)
        let iters_plan = 20;
        let t0 = Instant::now();
        let mut plan_chk = 0u64;
        for _ in 0..iters_plan {
            let plan = p2_warm.stored_plan().expect("plan");
            let mut h = (plan.payloads.len() as u64) ^ ((plan.resources.len() as u64) << 32);
            for (id, _) in &plan.payloads {
                h = fnv_mix(h, id);
            }
            plan_chk = h;
        }
        let plan_us = t0.elapsed().as_secs_f64() * 1e6 / iters_plan as f64;

        // 8. validate_tuning (tuned 4-rank catalog) + validate_execution_shape + unserved_graphs
        let iters_meta = 200;
        let t0 = Instant::now();
        let mut meta_chk = 0u64;
        for _ in 0..iters_meta {
            for view in &p2_tuned.rank_views {
                validate_execution_shape(&view.directory, &p2_tuned.contract, 4096)
                    .expect("exec shape");
                validate_tuning(&view.directory, &p2_tuned.contract).expect("tuning");
                let unserved = unserved_graphs(&view.directory, &p2_tuned.contract);
                meta_chk ^= unserved.len() as u64;
            }
        }
        let meta_us = t0.elapsed().as_secs_f64() * 1e6 / iters_meta as f64;

        // 9. End-to-end fast cold boot (open + verify_signatures + validate_authenticated + validate_stored_layout + stored_spans)
        let iters_e2e = 5;
        let t0 = Instant::now();
        let mut e2e_chk = 0u64;
        for _ in 0..iters_e2e {
            let p2 = Payload2::open(&pkg.path, &layout, &mut primary).expect("open");
            p2.verify_signatures(&pkg.public_key).expect("sigs");
            p2.validate_rank_set().expect("rank_set");
            p2.validate_authenticated().expect("val");
            p2.refuse_relocations().expect("reloc");
            let mut src = p2.new_sources().expect("src");
            p2.validate_stored_layout(&mut src).expect("layout");
            let sp = p2.stored_spans().expect("spans");
            e2e_chk = payload_checksum(&p2) ^ (sp.len() as u64);
        }
        let e2e_us = t0.elapsed().as_secs_f64() * 1e6 / iters_e2e as f64;

        assert_eq!(spans_warm.len(), 10);
        assert_eq!(plan_warm.resources.len(), 4 * (4096 + 51));
        eprintln!(
            "BENCH parse_rank_us={parse_us:.1} open_us={open_us:.1} sig_us={sig_us:.1} \
             val_auth_us={val_us:.1} stored_layout_us={layout_us:.1} stored_spans_us={spans_us:.1} \
             stored_plan_us={plan_us:.1} exec_tuning_unserved_us={meta_us:.1} e2e_boot_us={e2e_us:.1} \
             | chk parse={parse_chk:#x} open={open_chk:#x} sig={sig_chk:#x} \
             spans={spans_chk:#x} plan={plan_chk:#x} meta={meta_chk:#x} e2e={e2e_chk:#x}"
        );
    }

    #[test]
    fn string_formatters_match_legacy_format_character_for_character() {
        for world in [1usize, 2, 4, 8] {
            for rank_id in [0u32, 1, 7] {
                let qual = |s: String| {
                    if world > 1 {
                        format!("rank-{rank_id}-{s}")
                    } else {
                        s
                    }
                };
                for idx in [0usize, 1, 9, 10, 999, 12345] {
                    for val in [0u64, 1, 9, 10, 4096, u64::MAX] {
                        assert_eq!(
                            fmt_rank_alloc_file(world, rank_id, idx, "weights_0"),
                            qual(format!("alloc-{idx}-weights_0"))
                        );
                        assert_eq!(
                            fmt_rank_alloc_extent(world, rank_id, idx, "weights_0", val),
                            qual(format!("alloc-{idx}-weights_0@{val}"))
                        );
                        assert_eq!(
                            fmt_rank_resource_file(world, rank_id, idx, val),
                            qual(format!("resource-{idx}-{val}"))
                        );
                        assert_eq!(
                            fmt_rank_global_file(world, rank_id, idx, 3, "g_sym"),
                            qual(format!("global-{idx}-3-g_sym"))
                        );
                        assert_eq!(
                            fmt_prefixed_u64("resource:", val),
                            format!("resource:{val}")
                        );
                        assert_eq!(
                            fmt_init_tensor_name(idx, "weights_0", val),
                            format!("initializer:{idx}:weights_0@{val}")
                        );
                    }
                }
            }
        }
        assert_eq!(fmt_prefixed_str("initializer:", "w0"), "initializer:w0");
        assert_eq!(fmt_global_source("mod_a", "sym_b"), "global:mod_a.sym_b");
    }

    #[test]
    fn overlap_error_precedence_matches_lexicographic_btree_order() {
        let pid = [7u8; 32];
        let mk_alloc = |name: &str, va: u64| Allocation {
            name: name.into(),
            nbytes: 4096,
            alignment: 4096,
            address: Some(va),
            memory: Memory::Device,
            sizing: None,
            relocations: Vec::new(),
        };
        let mk_init = |alloc: &str, off: u64, len: u64| Initializer {
            allocation: alloc.into(),
            destination_offset: off,
            source: PayloadUse {
                role: 1,
                slice: PayloadSlice {
                    payload_id: pid.to_vec(),
                    offset: 0,
                    nbytes: len,
                },
            },
        };
        let rank = Rank {
            rank: 0,
            deployment_id: "dep".into(),
            context: CudaContext::default(),
            reservations: Vec::new(),
            // Deliberately unsorted allocation names; both "zeta" and "alpha" overlap.
            allocations: vec![
                mk_alloc("zeta", 0x10000),
                mk_alloc("mid", 0x20000),
                mk_alloc("alpha", 0x30000),
            ],
            initializers: vec![
                mk_init("zeta", 64, 128),
                mk_init("zeta", 0, 128),
                mk_init("mid", 128, 64),
                mk_init("mid", 0, 64),
                mk_init("alpha", 96, 64),
                mk_init("alpha", 64, 64),
            ],
            resources: vec![Resource {
                resource_id: 1,
                kind: 2,
                stored: PayloadSlice {
                    payload_id: pid.to_vec(),
                    offset: 0,
                    nbytes: 16,
                },
                decoded_nbytes: 16,
                chunk_nbytes: MAX_CHUNK as u32,
                chunk_sha256: vec![[1u8; 32]],
            }],
            modules: Vec::new(),
            functions: Vec::new(),
            graphs: vec![Graph {
                name: "init".into(),
                flags: 0,
                resource: 0,
                node_count: 1,
                edge_count: 0,
            }],
            events: Vec::new(),
            prepared_weights: None,
            execution: None,
            body_sha256: [0u8; 32],
        };
        let err = validate_rank(&rank).unwrap_err().to_string();
        assert_eq!(
            err, "manifest: initializers for alpha overlap",
            "must report lexicographically smallest overlapping allocation name"
        );
    }

    #[test]
    fn parse_rank_precount_preserves_wire_error_precedence_on_large_malformed_body() {
        let mut raw = Vec::new();
        put_u64(&mut raw, 1, 0);
        put_str(&mut raw, 2, "dep");
        // Pad valid reservations past 1024 B so pre-count triggers.
        for i in 0..160u64 {
            let mut r = Vec::new();
            put_u64(&mut r, 1, (i + 1) * 0x10000);
            put_u64(&mut r, 2, 0x1000);
            put_msg(&mut raw, 4, &r);
        }
        // Field 5 (allocation) with invalid memory kind = 99.
        let mut bad_alloc = Vec::new();
        put_str(&mut bad_alloc, 1, "bad_mem_alloc");
        put_u64(&mut bad_alloc, 2, 4096);
        put_u64(&mut bad_alloc, 3, 4096);
        put_u64(&mut bad_alloc, 5, 99);
        put_msg(&mut raw, 5, &bad_alloc);
        // Trailing truncated field after field 5: must NOT shadow field 5's inner error.
        raw.push((6u8 << 3) | 2);
        raw.push(0x7f); // claims 127 bytes, 0 follow
        assert!(raw.len() >= 1024);
        let err = parse_rank_with_descriptors(&raw)
            .err()
            .expect("expected malformed body error")
            .to_string();
        assert!(
            err.contains("unknown memory kind 99"),
            "inner field error must precede trailing truncation, got: {err}"
        );
    }

    #[test]
    fn descriptor_lookup_cache_matches_check_slice_and_use_on_every_error_class() {
        let pkg = build_dsv41_scale_package(1, false);
        let mut primary = File::open(&pkg.path).expect("open");
        let layout = container::read_header(&mut primary).expect("header");
        let p2 = Payload2::open(&pkg.path, &layout, &mut primary).expect("open p2");
        let mut descriptors = p2.descriptors.clone();
        let zero_id = [0xeeu8; 32];
        descriptors.insert(zero_id.to_vec(), 0);
        let short_id = vec![0xabu8; 16];
        descriptors.insert(short_id.clone(), 128);
        let valid_id = p2.descriptors.keys().next().unwrap().clone();
        let valid_len = p2.descriptors[&valid_id];

        let mut cache = DescriptorLookupCache::new(&descriptors);
        let cases = [
            // Valid repeated hits (primes last_id, then hits last_id, then short_id fallback)
            PayloadUse {
                role: 1,
                slice: PayloadSlice {
                    payload_id: valid_id.clone(),
                    offset: 0,
                    nbytes: 16,
                },
            },
            PayloadUse {
                role: 1,
                slice: PayloadSlice {
                    payload_id: valid_id.clone(),
                    offset: 16,
                    nbytes: 16,
                },
            },
            PayloadUse {
                role: 1,
                slice: PayloadSlice {
                    payload_id: short_id.clone(),
                    offset: 0,
                    nbytes: 64,
                },
            },
            // Error cases
            PayloadUse {
                role: 1,
                slice: PayloadSlice {
                    payload_id: vec![0x99u8; 32],
                    offset: 0,
                    nbytes: 8,
                },
            },
            PayloadUse {
                role: 1,
                slice: PayloadSlice {
                    payload_id: zero_id.to_vec(),
                    offset: 0,
                    nbytes: 8,
                },
            },
            PayloadUse {
                role: 1,
                slice: PayloadSlice {
                    payload_id: valid_id.clone(),
                    offset: 0,
                    nbytes: 0,
                },
            },
            PayloadUse {
                role: 1,
                slice: PayloadSlice {
                    payload_id: valid_id.clone(),
                    offset: u64::MAX,
                    nbytes: 16,
                },
            },
            PayloadUse {
                role: 1,
                slice: PayloadSlice {
                    payload_id: valid_id.clone(),
                    offset: valid_len,
                    nbytes: 1,
                },
            },
            PayloadUse {
                role: 0,
                slice: PayloadSlice {
                    payload_id: valid_id.clone(),
                    offset: 0,
                    nbytes: 8,
                },
            },
            PayloadUse {
                role: 99,
                slice: PayloadSlice {
                    payload_id: valid_id.clone(),
                    offset: 0,
                    nbytes: 8,
                },
            },
            PayloadUse {
                role: 6,
                slice: PayloadSlice {
                    payload_id: valid_id,
                    offset: 0,
                    nbytes: 8,
                },
            },
        ];
        for case in &cases {
            let expected = p2
                .check_use_in(case, &[1, 2, 3], &descriptors)
                .map_err(|e| e.to_string());
            let actual = cache
                .check_use(&p2, case, &[1, 2, 3])
                .map_err(|e| e.to_string());
            assert_eq!(actual, expected, "mismatch on {case:?}");
        }
    }

    #[test]
    fn zero_clone_tensor_dedup_catches_prefix_adversary_buffer_and_prepared_aliases() {
        let pkg = build_dsv41_scale_package(1, false);
        let mut primary = File::open(&pkg.path).expect("open");
        let layout = container::read_header(&mut primary).expect("header");
        let p2 = Payload2::open(&pkg.path, &layout, &mut primary).expect("open p2");
        let mut rank = p2.rank_views[0].body.clone();
        // Give an execution buffer the exact synthesized initializer name of alloc 0 @ 0.
        rank.execution.as_mut().unwrap().buffers[0].name =
            "initializer:0:weights_layer_000@0".into();
        let dep = Deployment {
            deployment_id: p2.deployment_id.clone(),
            architecture: vec![12, 0],
            tensor_parallel: 1,
            cluster_world: None,
            contract: p2.contract.clone(),
            contract_raw: p2.contract_raw.clone(),
            model_id: p2.model_id.clone(),
            identity: p2.serving_identity.clone(),
            max_sequence_tokens: p2.max_sequence_tokens,
            prefill_chunk_size: p2.prefill_chunk_size,
            pages: p2.pages,
            state_rows: p2.state_rows,
            snapshots: p2.snapshots,
            page_tokens: p2.page_tokens,
            served_names: p2.served_names.clone(),
            max_active: Some(p2.max_active),
            speculative_widths: p2.speculative_widths.clone(),
            speculative_fixed_width: p2.speculative_fixed_width,
            history_drafts: p2.history_drafts,
            speculative_proposal_source: p2.speculative_proposal_source.clone(),
            speculative_token_capacity: p2.speculative_token_capacity,
            engram: None,
            parallelism: p2.parallelism,
            ranks: Vec::new(),
        };
        let mut files = Vec::new();
        let mut off = 0u64;
        let err = plan_rank_view(
            rank,
            &dep,
            1,
            p2.descriptors.clone(),
            None,
            p2.state_rows,
            &mut files,
            &mut off,
        )
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("aliases a tensor view name"),
            "buffer matching synthesized initializer name must be rejected, got: {err}"
        );
    }

    #[test]
    fn verify_signatures_parallel_preserves_commitment_before_signature_error_precedence() {
        let pkg = build_dsv41_scale_package(4, false);
        assert!(pkg.rank0_raw.len() >= 256 * 1024);
        let mut primary = File::open(&pkg.path).expect("open");
        let layout = container::read_header(&mut primary).expect("header");

        // 1. Corrupt rank 2 body -> BOTH commitment digest and Ed25519 signature fail;
        //    commitment refusal must still win.
        let mut p2_body = Payload2::open(&pkg.path, &layout, &mut primary).expect("open");
        p2_body.signed_ranks[2].body[10] ^= 0xff;
        let err = p2_body
            .verify_signatures(&pkg.public_key)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("deployment 0 rank 2 body differs from its commitment"),
            "commitment mismatch must precede signature refusal, got: {err}"
        );

        // 2. Corrupt only rank 2 signature -> commitment passes, signature error reported.
        let mut p2_sig = Payload2::open(&pkg.path, &layout, &mut primary).expect("open");
        p2_sig.signed_ranks[2].signature[0] ^= 0x01;
        let err = p2_sig
            .verify_signatures(&pkg.public_key)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("signature invalid"),
            "expected signature invalid error, got: {err}"
        );
    }

    #[test]
    fn stored_plan_and_stored_spans_match_reference_on_cross_scope_and_scrambled_steps() {
        let pkg = build_dsv41_scale_package(2, false);
        let mut primary = File::open(&pkg.path).expect("open");
        let layout = container::read_header(&mut primary).expect("header");
        let mut p2 = Payload2::open(&pkg.path, &layout, &mut primary).expect("open");
        // Scramble steps order to exercise the unsorted resource & repeated-scope paths.
        p2.steps.reverse();

        // Reference BTreeMap/BTreeSet oracle for stored_plan.
        let mut ref_claims: BTreeMap<(Vec<u8>, u64), StepScope> = BTreeMap::new();
        let mut ref_res: BTreeSet<(StepScope, usize)> = BTreeSet::new();
        for step in &p2.steps {
            match &step.op {
                MaterializeOp::Slice(source) => {
                    let size = p2
                        .descriptors_for_scope(step.scope)
                        .unwrap()
                        .get(source.slice.payload_id.as_slice())
                        .copied()
                        .unwrap_or(0);
                    ref_claims
                        .entry((source.slice.payload_id.clone(), size))
                        .or_insert(step.scope);
                }
                MaterializeOp::Asset(_) => {}
                MaterializeOp::Resource(index) => {
                    ref_res.insert((step.scope, *index));
                }
            }
        }
        let expected_payloads: Vec<(Vec<u8>, StepScope)> = ref_claims
            .into_iter()
            .map(|((id, _), scope)| (id, scope))
            .collect();
        let expected_res: Vec<(StepScope, usize)> = ref_res.into_iter().collect();

        let actual = p2.stored_plan().expect("stored_plan");
        assert_eq!(actual.payloads, expected_payloads);
        assert_eq!(actual.resources, expected_res);

        // Mutate rank 1's descriptor for a shared weight payload to a conflicting size:
        // stored_spans must refuse, and stored_plan must emit BOTH (id, size0) and (id, size1).
        let shared_id = p2.rank_views[0].descriptors.keys().next().unwrap().clone();
        let orig_size = p2.rank_views[1].descriptors[&shared_id];
        p2.rank_views[1]
            .descriptors
            .insert(shared_id.clone(), orig_size + 64);
        let err = p2.stored_spans().unwrap_err().to_string();
        assert!(
            err.contains("is described with two sizes"),
            "conflicting cross-rank descriptor size must fail stored_spans, got: {err}"
        );
        let plan_conflict = p2.stored_plan().expect("stored_plan tracks both lengths");
        let count_for_id = plan_conflict
            .payloads
            .iter()
            .filter(|(id, _)| id == &shared_id)
            .count();
        assert_eq!(count_for_id, 2);
    }

    #[test]
    fn shared_cubin_refcount_preserves_filename_across_multiple_modules() {
        let pkg = build_dsv41_scale_package(1, false);
        let mut primary = File::open(&pkg.path).expect("open");
        let layout = container::read_header(&mut primary).expect("header");
        let p2 = Payload2::open(&pkg.path, &layout, &mut primary).expect("open");
        let mut rank = p2.rank_views[0].body.clone();
        // Point modules 0, 1, and 2 at the same cubin resource index 0.
        rank.modules[1].cubin = 0;
        rank.modules[2].cubin = 0;
        let dep = Deployment {
            deployment_id: p2.deployment_id.clone(),
            architecture: vec![12, 0],
            tensor_parallel: 1,
            cluster_world: None,
            contract: p2.contract.clone(),
            contract_raw: p2.contract_raw.clone(),
            model_id: p2.model_id.clone(),
            identity: p2.serving_identity.clone(),
            max_sequence_tokens: p2.max_sequence_tokens,
            prefill_chunk_size: p2.prefill_chunk_size,
            pages: p2.pages,
            state_rows: p2.state_rows,
            snapshots: p2.snapshots,
            page_tokens: p2.page_tokens,
            served_names: p2.served_names.clone(),
            max_active: Some(p2.max_active),
            speculative_widths: p2.speculative_widths.clone(),
            speculative_fixed_width: p2.speculative_fixed_width,
            history_drafts: p2.history_drafts,
            speculative_proposal_source: p2.speculative_proposal_source.clone(),
            speculative_token_capacity: p2.speculative_token_capacity,
            engram: None,
            parallelism: p2.parallelism,
            ranks: Vec::new(),
        };
        let mut files = Vec::new();
        let mut off = 0u64;
        let view = plan_rank_view(
            rank,
            &dep,
            1,
            p2.descriptors.clone(),
            None,
            p2.state_rows,
            &mut files,
            &mut off,
        )
        .expect("plan shared cubin");
        let expected = format!("resource-0-{}", view.body.resources[0].resource_id);
        assert_eq!(view.directory.modules[0].cubin, expected);
        assert_eq!(view.directory.modules[1].cubin, expected);
        assert_eq!(view.directory.modules[2].cubin, expected);
    }

    #[test]
    fn validate_tuning_and_unserved_graphs_cover_tuned_untuned_and_mismatch_paths() {
        let tuned_pkg = build_dsv41_scale_package(1, true);
        let mut primary = File::open(&tuned_pkg.path).expect("open");
        let layout = container::read_header(&mut primary).expect("header");
        let p2 = Payload2::open(&tuned_pkg.path, &layout, &mut primary).expect("open");
        validate_execution_shape(&p2.directory, &p2.contract, 4096).expect("exec shape");
        validate_tuning(&p2.directory, &p2.contract).expect("tuned valid");
        let unserved = unserved_graphs(&p2.directory, &p2.contract);
        assert_eq!(unserved.len(), 8);
        assert!(unserved[0].name.starts_with("copy-speculative"));
        assert!(unserved[0].reason.contains("copy-only speculative round"));

        // Single-binding mismatch fast path in validate_tuning.
        let mut bad_contract = p2.contract.clone();
        bad_contract.graphs[0].tuned_bindings[0].tuning_graph = "wrong_graph".into();
        let err = validate_tuning(&p2.directory, &bad_contract)
            .unwrap_err()
            .to_string();
        assert!(err.contains("semantic tuned bindings differ"));

        // Untuned duplicate buffer name rejection.
        let untuned_pkg = build_dsv41_scale_package(1, false);
        let mut p_un = File::open(&untuned_pkg.path).expect("open");
        let l_un = container::read_header(&mut p_un).expect("header");
        let mut p2_un = Payload2::open(&untuned_pkg.path, &l_un, &mut p_un).expect("open");
        validate_tuning(&p2_un.directory, &p2_un.contract).expect("untuned valid");
        p2_un.directory.scheduler.as_mut().unwrap().buffers[5].name = "input_ids".into();
        let err = validate_tuning(&p2_un.directory, &p2_un.contract)
            .unwrap_err()
            .to_string();
        assert!(err.contains("buffer names must be nonempty and unique"));
    }
}
