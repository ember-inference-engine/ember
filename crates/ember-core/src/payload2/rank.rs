//! Plan one signed rank into a self-contained view.

use super::*;

/// Rank-view metadata shared between rank 0's inline layout and
/// [`plan_rank_view`], so rank 0 never has to rebuild a duplicate `Directory`,
/// Engram plan, or materialization step list just to extract these tables.
pub(super) struct RankViewMetadata {
    pub(super) tensors: Vec<crate::rank::plan::RankTensorView>,
    pub(super) graphs: Vec<RankGraphBinding>,
    pub(super) speculation: Option<RankSpeculationBinding>,
    pub(super) ple: Vec<RankPleBinding>,
    pub(super) allocations: Vec<RankAllocationBinding>,
    pub(super) reservations: Vec<Reservation>,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn plan_rank_view_metadata(
    rank: &Rank,
    deployment: &Deployment,
    alloc_index_by_name: &FastMap<&str, usize>,
    alloc_extents: &[u64],
    inits_by_alloc: &[Vec<&Initializer>],
    engram_wire: Option<&EngramWire>,
    engram: Option<&Payload2Engram>,
    storage_extents: &mut Vec<RankStorageExtent>,
) -> Result<RankViewMetadata> {
    // Every signed payload-backed tensor this rank owns: the Engram shard
    // planes, plus prepared-weight catalog views (allocation-backed). An
    // initializer that has no prepared view is exposed as an allocation-backed
    // byte view so a dense rank still has a tensor record rather than being
    // refused by a format-6 scheduler assumption.
    let prepared_len = rank
        .prepared_weights
        .as_ref()
        .map_or(0, |catalog| catalog.views.len());
    let buffer_len = rank
        .execution
        .as_ref()
        .map_or(0, |execution| execution.buffers.len());
    let tensor_cap = prepared_len
        + rank.initializers.len()
        + buffer_len
        + engram.map_or(0, |plan| plan.tables.len() * 2);
    let mut tensors: Vec<crate::rank::plan::RankTensorView> = Vec::with_capacity(tensor_cap);
    // Borrowed set for prepared-weight and buffer names avoids cloning tens of
    // thousands of `String` keys; synthesized `initializer:` and `engram.`
    // names are uniquely keyed by integer tuples and cross-checked on the cold
    // prefix-collision branch.
    let mut borrowed_names: FastSet<&str> = fast_set_with_capacity(prepared_len + buffer_len);
    if let Some(catalog) = rank.prepared_weights.as_ref() {
        for view in &catalog.views {
            let allocation = &rank.allocations[view.allocation];
            let va = allocation.address.and_then(|address| {
                address
                    .checked_add(view.offset)
                    .and_then(|base| base.checked_add(view.nbytes).map(|_| base))
                    .map(|base| crate::rank::plan::VaRange::new(base, view.nbytes))
            });
            if !borrowed_names.insert(view.name.as_str()) {
                return Err(Error::Manifest(format!(
                    "rank {} prepared weight {:?} is declared more than once",
                    rank.rank, view.name
                )));
            }
            tensors.push(crate::rank::plan::RankTensorView {
                name: view.name.clone(),
                group: view.group.clone(),
                dtype: view.dtype.clone(),
                bytes: view.nbytes,
                storage: crate::rank::plan::TensorStorage::Allocation {
                    allocation: allocation.name.clone(),
                    offset: view.offset,
                },
                va,
            });
        }
    }
    let init_start = tensors.len();
    let mut init_seen: FastSet<(usize, u64)> = fast_set_with_capacity(rank.initializers.len());
    for (index, allocation) in rank.allocations.iter().enumerate() {
        let inits = &inits_by_alloc[index];
        if inits.is_empty() {
            continue;
        }
        for init in inits {
            if !init_seen.insert((index, init.destination_offset)) {
                continue;
            }
            let name = fmt_init_tensor_name(index, &allocation.name, init.destination_offset);
            if !borrowed_names.is_empty() && borrowed_names.contains(name.as_str()) {
                continue;
            }
            let va = allocation.address.and_then(|address| {
                address
                    .checked_add(init.destination_offset)
                    .and_then(|base| base.checked_add(init.source.slice.nbytes).map(|_| base))
                    .map(|base| crate::rank::plan::VaRange::new(base, init.source.slice.nbytes))
            });
            tensors.push(crate::rank::plan::RankTensorView {
                name,
                group: "initializer".into(),
                dtype: "u8".into(),
                bytes: init.source.slice.nbytes,
                storage: crate::rank::plan::TensorStorage::Allocation {
                    allocation: allocation.name.clone(),
                    offset: init.destination_offset,
                },
                va,
            });
        }
    }
    let init_end = tensors.len();
    let engram_start = tensors.len();
    if let (Some(engram), Some(wire)) = (engram, engram_wire) {
        let mut engram_seen: FastSet<(u32, u8)> = fast_set_with_capacity(engram.tables.len() * 2);
        for (planned, table) in engram.tables.iter().zip(wire.tables.iter()) {
            let (weights, scales) = if table.shards.is_empty() {
                (table.weights.as_ref(), table.scales.as_ref())
            } else {
                let shard = table.shards.iter().find(|shard| shard.rank == rank.rank);
                match shard {
                    Some(shard) => (shard.weights.as_ref(), shard.scales.as_ref()),
                    None => continue,
                }
            };
            for (label_id, label, plane, bytes) in [
                (0u8, "weights", weights, planned.weights_bytes),
                (1u8, "scales", scales, planned.scales_bytes),
            ] {
                let plane = plane.ok_or_else(|| {
                    Error::Manifest(format!(
                        "rank {} Engram table {} has no {label} plane",
                        rank.rank, planned.layer
                    ))
                })?;
                if !engram_seen.insert((planned.layer, label_id)) {
                    continue;
                }
                let name = format!("engram.{}.rank-{}.{}", planned.layer, rank.rank, label);
                if !borrowed_names.is_empty() && borrowed_names.contains(name.as_str()) {
                    continue;
                }
                tensors.push(crate::rank::plan::RankTensorView {
                    name: name.clone(),
                    group: format!("engram.layer-{}", planned.layer),
                    dtype: "u8".into(),
                    bytes,
                    storage: crate::rank::plan::TensorStorage::Payload {
                        payload_id: plane.slice.payload_id.clone(),
                        offset: plane.slice.offset,
                    },
                    va: None,
                });
                storage_extents.push(RankStorageExtent {
                    name,
                    bytes,
                    source: format!("engram.layer-{}.{label}", planned.layer),
                });
            }
        }
    }
    let engram_end = tensors.len();

    // Execution buffers with a signed allocation reference are rank-local
    // views too. They are runtime scratch, not weight bytes, but a boot
    // preflight needs a concrete rank-owned view and the scheduler must be able
    // to check every binding against the same allocation table.
    if let Some(execution) = rank.execution.as_ref() {
        for buffer in &execution.buffers {
            let Some(reference) = &buffer.reference else {
                continue;
            };
            let allocation_name = &reference.allocation;
            let offset = reference.offset.unwrap_or(0);
            let &alloc_idx = alloc_index_by_name
                .get(allocation_name.as_str())
                .ok_or_else(|| {
                    Error::Manifest(format!(
                        "rank {} buffer {} names allocation {} which the rank does not declare",
                        rank.rank, buffer.name, allocation_name
                    ))
                })?;
            let allocation = &rank.allocations[alloc_idx];
            let extent = alloc_extents[alloc_idx];
            let end = offset.checked_add(buffer.nbytes).ok_or_else(|| {
                Error::Manifest(format!(
                    "rank {} buffer {} range overflows u64",
                    rank.rank, buffer.name
                ))
            })?;
            if buffer.nbytes == 0 || end > extent {
                return Err(Error::Manifest(format!(
                    "rank {} buffer {} range {}+{} B exceeds allocation {} ({extent} B)",
                    rank.rank, buffer.name, offset, buffer.nbytes, allocation.name
                )));
            }
            let aliases_synth = (buffer.name.starts_with("initializer:")
                && tensors[init_start..init_end]
                    .iter()
                    .any(|t| t.name == buffer.name))
                || (buffer.name.starts_with("engram.")
                    && tensors[engram_start..engram_end]
                        .iter()
                        .any(|t| t.name == buffer.name));
            if aliases_synth || !borrowed_names.insert(buffer.name.as_str()) {
                return Err(Error::Manifest(format!(
                    "rank {} buffer {} aliases a tensor view name",
                    rank.rank, buffer.name
                )));
            }
            let va = allocation.address.and_then(|address| {
                address
                    .checked_add(offset)
                    .and_then(|base| base.checked_add(buffer.nbytes).map(|_| base))
                    .map(|base| crate::rank::plan::VaRange::new(base, buffer.nbytes))
            });
            tensors.push(crate::rank::plan::RankTensorView {
                name: buffer.name.clone(),
                group: "buffer".into(),
                dtype: buffer.dtype.clone(),
                bytes: buffer.nbytes,
                storage: crate::rank::plan::TensorStorage::Allocation {
                    allocation: allocation.name.clone(),
                    offset,
                },
                va,
            });
        }
    }

    let mut graphs = Vec::with_capacity(rank.graphs.len());
    let execution = rank
        .execution
        .as_ref()
        .ok_or_else(|| Error::Manifest(format!("rank {} has no execution block", rank.rank)))?;
    let mut exec_graph_by_name: FastMap<&str, &GraphExecution> =
        fast_map_with_capacity(execution.graphs.len());
    for item in &execution.graphs {
        exec_graph_by_name.entry(item.name.as_str()).or_insert(item);
    }
    for graph in &rank.graphs {
        let descriptor = exec_graph_by_name.get(graph.name.as_str()).copied();
        graphs.push(RankGraphBinding {
            name: graph.name.clone(),
            resource_id: rank
                .resources
                .get(graph.resource as usize)
                .map_or(0, |resource| resource.resource_id),
            node_count: graph.node_count,
            edge_count: graph.edge_count,
            kind: descriptor.map_or_else(String::new, |item| item.kind.clone()),
            sampling_mode: descriptor.map_or_else(String::new, |item| item.sampling_mode.clone()),
            batch_capacity: descriptor.map_or(0, |item| item.batch_capacity),
            token_capacity: descriptor.map_or(0, |item| item.token_capacity),
            packed_token_capacity: descriptor.map_or(0, |item| item.packed_token_capacity),
            draft_tokens: descriptor.and_then(|item| item.draft_tokens),
            verify_tokens: descriptor.and_then(|item| item.verify_tokens),
            speculation_enabled: descriptor.and_then(|item| item.speculation_enabled),
            draft_source: descriptor.map_or(0, |item| item.draft_source),
        });
    }
    let speculative_graphs: Vec<String> = graphs
        .iter()
        .filter(|graph| {
            let logical = crate::strip_logical_decode_graph_prefix(&graph.name);
            graph.kind == "speculative" || crate::mtp::is_any_speculative_name(logical)
        })
        .map(|graph| graph.name.clone())
        .collect();
    let speculation = (!deployment.speculative_widths.is_empty() || !speculative_graphs.is_empty())
        .then(|| RankSpeculationBinding {
            widths: deployment.speculative_widths.clone(),
            fixed_width: deployment.speculative_fixed_width,
            token_capacity: deployment.speculative_token_capacity,
            proposal_source: deployment.speculative_proposal_source.clone(),
            graphs: speculative_graphs,
        });
    let ple = engram
        .map(|engram| {
            engram
                .tables
                .iter()
                .map(|table| RankPleBinding {
                    layer: table.layer,
                    first_row: table.selected_first_row,
                    rows: table.selected_rows,
                    weight_bytes: table.weights_bytes,
                    scale_bytes: table.scales_bytes,
                    encoding: table.encoding,
                    weight_buffer: table.weight_buffer.clone(),
                    scale_buffer: table.scale_buffer.clone(),
                    hash_buffer: table.hash_buffer.clone(),
                    request_buffer: table.request_buffer.clone(),
                    ready_event: table.ready_event.clone(),
                })
                .collect()
        })
        .unwrap_or_default();
    let allocations = rank
        .allocations
        .iter()
        .enumerate()
        .map(|(index, allocation)| RankAllocationBinding {
            name: allocation.name.clone(),
            address: allocation.address,
            extent: alloc_extents[index],
            memory: match allocation.memory {
                Memory::Device => 0,
                Memory::MappedHost => 1,
                Memory::Peer => 2,
            },
            alignment: allocation.alignment,
            runtime_sized: allocation.sizing.is_some(),
        })
        .collect();

    Ok(RankViewMetadata {
        tensors,
        graphs,
        speculation,
        ple,
        allocations,
        reservations: rank.reservations.clone(),
    })
}

/// Plan one rank's signed body into a self-contained view.
///
/// Everything here is derived from the rank's own `RankBody` plus the selected
/// deployment's signed Engram catalog. Payload slices are authorized by
/// `descriptors` (package + deployment + this rank); allocation offsets stay
/// rank-local and are never translated through another rank's allocation. The
/// synthetic-image offsets are package-global because all ranks share one
/// authenticated image; they are not device addresses and carry no VA claim.
#[allow(clippy::too_many_arguments)]
pub(super) fn plan_rank_view(
    rank: Rank,
    deployment: &Deployment,
    world: usize,
    descriptors: BTreeMap<Vec<u8>, u64>,
    engram_wire: Option<&EngramWire>,
    state_rows: u64,
    files: &mut Vec<FileRow>,
    offset: &mut u64,
) -> Result<Payload2RankView> {
    let rank_id = rank.rank;
    let (directory, engram, meta, storage_extents, steps) = {
        let rank = &rank;
        let total_globals: usize = rank.modules.iter().map(|m| m.globals.len()).sum();
        files.reserve(rank.allocations.len() + rank.resources.len() + total_globals);
        let mut steps: Vec<MaterializeStep> =
            Vec::with_capacity(rank.initializers.len() + rank.resources.len() + total_globals);
        let mut alloc_index_by_name: FastMap<&str, usize> =
            fast_map_with_capacity(rank.allocations.len());
        let mut alloc_extents: Vec<u64> = Vec::with_capacity(rank.allocations.len());
        for (index, allocation) in rank.allocations.iter().enumerate() {
            let extent = allocation_extent(allocation)?;
            if alloc_index_by_name
                .insert(allocation.name.as_str(), index)
                .is_some()
            {
                return Err(Error::Manifest(format!(
                    "rank {} repeats allocation name {:?}",
                    rank.rank, allocation.name
                )));
            }
            alloc_extents.push(extent);
        }
        let mut inits_by_alloc: Vec<Vec<&Initializer>> = vec![Vec::new(); rank.allocations.len()];
        for init in &rank.initializers {
            let Some(&alloc_idx) = alloc_index_by_name.get(init.allocation.as_str()) else {
                return Err(Error::Manifest(format!(
                    "rank {} initializer names allocation {:?} which the rank does not declare",
                    rank.rank, init.allocation
                )));
            };
            inits_by_alloc[alloc_idx].push(init);
        }

        let mut extents_by_alloc: Vec<Vec<Extent>> = vec![Vec::new(); rank.allocations.len()];
        let mut storage_by_alloc: Vec<String> = vec![String::new(); rank.allocations.len()];
        let mut storage_extents: Vec<RankStorageExtent> =
            Vec::with_capacity(rank.initializers.len() + rank.resources.len() + total_globals);
        let mut sorted_inits: Vec<&Initializer> = Vec::new();
        for (index, allocation) in rank.allocations.iter().enumerate() {
            let raw_own = &inits_by_alloc[index];
            if raw_own.is_empty() {
                continue;
            }
            let own: &[&Initializer] = if raw_own.len() > 1 {
                sorted_inits.clear();
                sorted_inits.extend_from_slice(raw_own);
                if sorted_inits
                    .windows(2)
                    .any(|w| w[0].destination_offset > w[1].destination_offset)
                {
                    sorted_inits.sort_by_key(|initializer| initializer.destination_offset);
                }
                &sorted_inits
            } else {
                raw_own.as_slice()
            };
            let mut extents_here = Vec::with_capacity(own.len());
            let mut end = 0u64;
            let name = fmt_rank_alloc_file(world, rank_id, index, &allocation.name);
            let init_source = fmt_prefixed_str("initializer:", &allocation.name);
            let start = *offset;
            let limit = alloc_extents[index];
            for &init in own {
                let len = init.source.slice.nbytes;
                if len == 0 {
                    return Err(Error::Manifest(format!(
                        "rank {} allocation {}: initializer at {} carries no bytes",
                        rank.rank, allocation.name, init.destination_offset
                    )));
                }
                if init.destination_offset < end {
                    return Err(Error::Manifest(format!(
                        "rank {} allocation {}: initializer at {} overlaps the previous range \
                     (destinations must be disjoint)",
                        rank.rank, allocation.name, init.destination_offset
                    )));
                }
                let init_end = init.destination_offset.checked_add(len).ok_or_else(|| {
                    Error::Manifest(format!(
                    "rank {} allocation {}: initializer destination {} (+{len} B) overflows u64",
                    rank.rank, allocation.name, init.destination_offset
                ))
                })?;
                if init_end > limit {
                    return Err(Error::Manifest(format!(
                    "rank {} allocation {}: initializer at {} (+{len} B) exceeds the {limit} B \
                     allocation",
                    rank.rank, allocation.name, init.destination_offset
                )));
                }
                steps.push(MaterializeStep {
                    file: name.clone(),
                    offset: *offset,
                    size: len,
                    op: MaterializeOp::Slice(init.source.clone()),
                    scope: StepScope::Rank(rank.rank),
                });
                *offset = offset.checked_add(len).ok_or_else(|| {
                    Error::Manifest(format!(
                        "rank {} materialized payload offset overflows u64 at allocation {}",
                        rank.rank, allocation.name
                    ))
                })?;
                extents_here.push(Extent {
                    dst_offset: init.destination_offset,
                    length: len,
                });
                storage_extents.push(RankStorageExtent {
                    name: fmt_rank_alloc_extent(
                        world,
                        rank_id,
                        index,
                        &allocation.name,
                        init.destination_offset,
                    ),
                    bytes: len,
                    source: init_source.clone(),
                });
                end = init_end;
            }
            let size = *offset - start;
            files.push(FileRow {
                name: name.clone(),
                offset: start,
                size,
            });
            extents_by_alloc[index] = extents_here;
            storage_by_alloc[index] = name;
        }

        let mut resource_files: Vec<String> = Vec::with_capacity(rank.resources.len());
        for (index, resource) in rank.resources.iter().enumerate() {
            let name = fmt_rank_resource_file(world, rank_id, index, resource.resource_id);
            let start = *offset;
            *offset = offset.checked_add(resource.decoded_nbytes).ok_or_else(|| {
                Error::Manifest(format!(
                    "rank {} executable resource {} decoded length overflows the payload image",
                    rank.rank, resource.resource_id
                ))
            })?;
            files.push(FileRow {
                name: name.clone(),
                offset: start,
                size: resource.decoded_nbytes,
            });
            steps.push(MaterializeStep {
                file: name.clone(),
                offset: start,
                size: resource.decoded_nbytes,
                op: MaterializeOp::Resource(index),
                scope: StepScope::Rank(rank.rank),
            });
            storage_extents.push(RankStorageExtent {
                name: name.clone(),
                bytes: resource.decoded_nbytes,
                source: fmt_prefixed_u64("resource:", resource.resource_id),
            });
            resource_files.push(name);
        }

        let mut global_file_names: Vec<String> = Vec::with_capacity(total_globals);
        for (module_index, module) in rank.modules.iter().enumerate() {
            for (global_index, global) in module.globals.iter().enumerate() {
                if global.contents.slice.nbytes != global.nbytes {
                    return Err(Error::Manifest(format!(
                    "rank {} module {} global {:?} declares {} B but its payload slice carries {} B",
                    rank.rank, module.name, global.symbol, global.nbytes, global.contents.slice.nbytes
                )));
                }
                if global.nbytes == 0 {
                    return Err(Error::Manifest(format!(
                        "rank {} module {} global {:?} declares no bytes",
                        rank.rank, module.name, global.symbol
                    )));
                }
                let name = fmt_rank_global_file(
                    world,
                    rank_id,
                    module_index,
                    global_index,
                    &global.symbol,
                );
                let start = *offset;
                *offset = offset.checked_add(global.nbytes).ok_or_else(|| {
                    Error::Manifest(format!(
                        "rank {} module {} global {:?} length overflows the payload image",
                        rank.rank, module.name, global.symbol
                    ))
                })?;
                files.push(FileRow {
                    name: name.clone(),
                    offset: start,
                    size: global.nbytes,
                });
                steps.push(MaterializeStep {
                    file: name.clone(),
                    offset: start,
                    size: global.nbytes,
                    op: MaterializeOp::Slice(global.contents.clone()),
                    scope: StepScope::Rank(rank.rank),
                });
                storage_extents.push(RankStorageExtent {
                    name: name.clone(),
                    bytes: global.nbytes,
                    source: fmt_global_source(&module.name, &global.symbol),
                });
                global_file_names.push(name);
            }
        }

        let engram = match engram_wire {
            Some(engram) => Some(plan_engram(
                engram,
                rank.rank,
                world,
                rank.execution.as_ref(),
                files,
                &mut steps,
                offset,
            )?),
            None => None,
        };

        let meta = plan_rank_view_metadata(
            rank,
            deployment,
            &alloc_index_by_name,
            &alloc_extents,
            &inits_by_alloc,
            engram_wire,
            engram.as_ref(),
            &mut storage_extents,
        )?;
        let execution = rank
            .execution
            .as_ref()
            .ok_or_else(|| Error::Manifest(format!("rank {} has no execution block", rank.rank)))?;

        let mut devices = Vec::with_capacity(rank.allocations.len());
        for (index, allocation) in rank.allocations.iter().enumerate() {
            devices.push(Device {
                name: allocation.name.clone(),
                size: allocation.nbytes,
                size2: allocation.nbytes,
                storage: std::mem::take(&mut storage_by_alloc[index]),
                extents: std::mem::take(&mut extents_by_alloc[index]),
                va: allocation.address.unwrap_or(0),
                memory: allocation.memory,
                relocations: allocation.relocations.len(),
            });
        }

        // Count resource references so singly-referenced (and last-referenced)
        // resource filenames move directly without extra `String` clones.
        let mut resource_refs = vec![0u32; resource_files.len()];
        for module in &rank.modules {
            if let Some(slot) = resource_refs.get_mut(module.cubin as usize) {
                *slot = slot.saturating_add(1);
            }
        }
        for graph in &rank.graphs {
            if let Some(slot) = resource_refs.get_mut(graph.resource as usize) {
                *slot = slot.saturating_add(1);
            }
        }
        let mut global_names_iter = global_file_names.into_iter();
        let mut modules = Vec::with_capacity(rank.modules.len());
        for module in &rank.modules {
            let res_idx = module.cubin as usize;
            if res_idx >= resource_files.len() {
                return Err(Error::Manifest(format!(
                    "rank {} module {} names resource {} but the rank has {}",
                    rank.rank,
                    module.name,
                    module.cubin,
                    rank.resources.len()
                )));
            }
            resource_refs[res_idx] = resource_refs[res_idx].saturating_sub(1);
            let cubin = if resource_refs[res_idx] == 0 {
                std::mem::take(&mut resource_files[res_idx])
            } else {
                resource_files[res_idx].clone()
            };
            let mut globals = Vec::with_capacity(module.globals.len());
            for global in &module.globals {
                let file = global_names_iter
                    .next()
                    .expect("global file names match module globals");
                globals.push(Global {
                    symbol: global.symbol.clone(),
                    file,
                    size: global.nbytes,
                });
            }
            modules.push(ModuleResource {
                name: module.name.clone(),
                cubin,
                globals,
            });
        }

        let mut catalog = Vec::with_capacity(rank.functions.len());
        for function in &rank.functions {
            let mut kinds = Vec::with_capacity(function.parameter_sizes.len());
            for width in &function.parameter_sizes {
                kinds.push(u32::try_from(*width).map_err(|_| {
                    Error::Manifest(format!(
                    "rank {} function {} declares a {width} B parameter, wider than a catalog u32",
                    rank.rank, function.symbol
                ))
                })?);
            }
            catalog.push(CatalogRow {
                module: function.module.clone(),
                function: function.symbol.clone(),
                kinds,
                attrs: function
                    .attributes
                    .iter()
                    .map(|(id, value)| crate::manifest::Attribute {
                        id: *id,
                        value: *value,
                    })
                    .collect(),
            });
        }

        let mut directory_graphs = Vec::with_capacity(rank.graphs.len());
        for graph in &rank.graphs {
            let res_idx = graph.resource as usize;
            if res_idx >= resource_files.len() {
                return Err(Error::Manifest(format!(
                    "rank {} graph {} names resource {} but the rank has {}",
                    rank.rank,
                    graph.name,
                    graph.resource,
                    rank.resources.len()
                )));
            }
            resource_refs[res_idx] = resource_refs[res_idx].saturating_sub(1);
            let file = if resource_refs[res_idx] == 0 {
                std::mem::take(&mut resource_files[res_idx])
            } else {
                resource_files[res_idx].clone()
            };
            directory_graphs.push(crate::manifest::GraphRow {
                name: graph.name.clone(),
                kind: 0,
                flags: Some(graph.flags),
                file,
                non_edge_records: graph.node_count,
                edge_records: graph.edge_count,
                kernel_ids: Vec::new(),
            });
        }

        let buffers = scheduler_buffers(execution);
        let scheduler = SchedulerLayout {
            abi_version: execution.abi_version as u64,
            concurrency: execution.max_active,
            state_pool_bytes: state_pool_bytes(execution, &rank.allocations, state_rows)?,
            buffers,
            graphs: execution
                .graphs
                .iter()
                .map(|graph| ExecutionGraphRow {
                    name: graph.name.clone(),
                    kind: graph.kind.clone(),
                    sampling_mode: graph.sampling_mode.clone(),
                    batch_capacity: graph.batch_capacity,
                    token_capacity: graph.token_capacity,
                    packed_token_capacity: graph.packed_token_capacity,
                    prefill_capacity: graph.prefill_capacity,
                    draft_tokens: graph.draft_tokens,
                    verify_tokens: graph.verify_tokens,
                    speculation_enabled: graph.speculation_enabled,
                    draft_source: graph.draft_source,
                    confidence_width: graph.confidence_width,
                    estimated_duration_ns: graph.estimated_duration_ns,
                    input_bindings: graph.input_bindings.clone(),
                    tuned_bindings: graph.tuned_bindings.clone(),
                })
                .collect(),
            tuning_graphs: execution
                .tuning_graphs
                .iter()
                .map(|graph| TuningGraphRow {
                    name: graph.name.clone(),
                    outputs: graph.outputs.clone(),
                    status_buffer: graph.status_buffer.clone(),
                })
                .collect(),
        };

        let mut magic = Vec::new();
        for architecture in &deployment.architecture {
            magic.extend_from_slice(&architecture.to_le_bytes());
        }

        let directory = Directory {
            magic,
            reservations: rank.reservations.clone(),
            scheduler: Some(scheduler),
            context: rank.context.clone(),
            devices,
            modules,
            catalog,
            graphs: directory_graphs,
            files: Vec::new(),
            table3: Vec::new(),
            table4: Vec::new(),
            footer: Footer {
                total: 0,
                hash: [0u8; 32],
                external: 0,
            },
            reservations_sha: String::new(),
        };

        (directory, engram, meta, storage_extents, steps)
    };

    Ok(Payload2RankView {
        rank: rank.rank,
        deployment_id: rank.deployment_id.clone(),
        body_sha256: rank.body_sha256,
        directory,
        engram,
        tensors: meta.tensors,
        graphs: meta.graphs,
        speculation: meta.speculation,
        ple: meta.ple,
        allocations: meta.allocations,
        reservations: meta.reservations,
        storage_extents,
        descriptors,
        steps,
        body: rank,
    })
}
