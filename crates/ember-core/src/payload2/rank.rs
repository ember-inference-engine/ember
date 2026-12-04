//! Plan one signed rank into a self-contained view.

use super::*;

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
    rank: &Rank,
    deployment: &Deployment,
    world: usize,
    descriptors: BTreeMap<Vec<u8>, u64>,
    engram_wire: Option<&EngramWire>,
    state_rows: u64,
    files: &mut Vec<FileRow>,
    offset: &mut u64,
) -> Result<Payload2RankView> {
    let qual = |base: String| -> String {
        if world > 1 {
            format!("rank-{}-{base}", rank.rank)
        } else {
            base
        }
    };
    let mut steps: Vec<MaterializeStep> = Vec::new();
    let mut alloc_by_name: HashMap<&str, (&Allocation, u64)> =
        HashMap::with_capacity(rank.allocations.len());
    for allocation in &rank.allocations {
        let extent = allocation_extent(allocation)?;
        if alloc_by_name
            .insert(allocation.name.as_str(), (allocation, extent))
            .is_some()
        {
            return Err(Error::Manifest(format!(
                "rank {} repeats allocation name {:?}",
                rank.rank, allocation.name
            )));
        }
    }
    let mut initializers_by_alloc: HashMap<&str, Vec<&Initializer>> =
        HashMap::with_capacity(rank.allocations.len());
    for init in &rank.initializers {
        if !alloc_by_name.contains_key(init.allocation.as_str()) {
            return Err(Error::Manifest(format!(
                "rank {} initializer names allocation {:?} which the rank does not declare",
                rank.rank, init.allocation
            )));
        }
        initializers_by_alloc
            .entry(init.allocation.as_str())
            .or_default()
            .push(init);
    }

    let mut extents: HashMap<&str, Vec<Extent>> =
        HashMap::with_capacity(initializers_by_alloc.len());
    let mut storage: HashMap<&str, (String, u64)> =
        HashMap::with_capacity(initializers_by_alloc.len());
    let mut storage_extents: Vec<RankStorageExtent> = Vec::new();
    for (index, allocation) in rank.allocations.iter().enumerate() {
        let Some(raw_own) = initializers_by_alloc.get(allocation.name.as_str()) else {
            continue;
        };
        let mut own = raw_own.clone();
        own.sort_by_key(|initializer| initializer.destination_offset);
        let mut extents_here = Vec::with_capacity(own.len());
        let mut end = 0u64;
        let name = qual(format!("alloc-{index}-{}", allocation.name));
        let start = *offset;
        let limit = alloc_by_name[allocation.name.as_str()].1;
        for init in own {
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
                name: qual(format!(
                    "alloc-{index}-{}@{}",
                    allocation.name, init.destination_offset
                )),
                bytes: len,
                source: format!("initializer:{}", allocation.name),
            });
            end = init_end;
        }
        let size = *offset - start;
        files.push(FileRow {
            name: name.clone(),
            offset: start,
            size,
        });
        extents.insert(allocation.name.as_str(), extents_here);
        storage.insert(allocation.name.as_str(), (name, size));
    }

    let mut resource_files: Vec<(String, u64)> = Vec::new();
    for (index, resource) in rank.resources.iter().enumerate() {
        let name = qual(format!("resource-{index}-{}", resource.resource_id));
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
        resource_files.push((name, resource.decoded_nbytes));
        storage_extents.push(RankStorageExtent {
            name: qual(format!("resource-{index}-{}", resource.resource_id)),
            bytes: resource.decoded_nbytes,
            source: format!("resource:{}", resource.resource_id),
        });
    }

    let mut global_files: Vec<Vec<(String, u64)>> = Vec::new();
    for (module_index, module) in rank.modules.iter().enumerate() {
        let mut rows = Vec::new();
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
            let name = qual(format!(
                "global-{module_index}-{global_index}-{}",
                global.symbol
            ));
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
            rows.push((name, global.nbytes));
            storage_extents.push(RankStorageExtent {
                name: qual(format!(
                    "global-{module_index}-{global_index}-{}",
                    global.symbol
                )),
                bytes: global.nbytes,
                source: format!("global:{}.{}", module.name, global.symbol),
            });
        }
        global_files.push(rows);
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

    // Every signed payload-backed tensor this rank owns: the Engram shard
    // planes, plus prepared-weight catalog views (allocation-backed). An
    // initializer that has no prepared view is exposed as an allocation-backed
    // byte view so a dense rank still has a tensor record rather than being
    // refused by a format-6 scheduler assumption.
    let mut tensors: Vec<crate::rank::plan::RankTensorView> = Vec::new();
    let mut tensor_names: BTreeSet<String> = BTreeSet::new();
    if let Some(catalog) = rank.prepared_weights.as_ref() {
        for view in &catalog.views {
            let allocation = &rank.allocations[view.allocation];
            let va = allocation.address.and_then(|address| {
                address
                    .checked_add(view.offset)
                    .and_then(|base| base.checked_add(view.nbytes).map(|_| base))
                    .map(|base| crate::rank::plan::VaRange::new(base, view.nbytes))
            });
            if !tensor_names.insert(view.name.clone()) {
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
    for (index, allocation) in rank.allocations.iter().enumerate() {
        let Some(inits) = initializers_by_alloc.get(allocation.name.as_str()) else {
            continue;
        };
        for init in inits {
            let name = format!(
                "initializer:{index}:{}@{}",
                allocation.name, init.destination_offset
            );
            if !tensor_names.insert(name.clone()) {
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
    if let (Some(engram), Some(wire)) = (engram.as_ref(), engram_wire) {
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
            for (label, plane, bytes) in [
                ("weights", weights, planned.weights_bytes),
                ("scales", scales, planned.scales_bytes),
            ] {
                let plane = plane.ok_or_else(|| {
                    Error::Manifest(format!(
                        "rank {} Engram table {} has no {label} plane",
                        rank.rank, planned.layer
                    ))
                })?;
                let name = format!("engram.{}.rank-{}.{}", planned.layer, rank.rank, label);
                if !tensor_names.insert(name.clone()) {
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
                    name: name.clone(),
                    bytes,
                    source: format!("engram.layer-{}.{label}", planned.layer),
                });
            }
        }
    }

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
            let &(allocation, extent) =
                alloc_by_name.get(allocation_name.as_str()).ok_or_else(|| {
                    Error::Manifest(format!(
                        "rank {} buffer {} names allocation {} which the rank does not declare",
                        rank.rank, buffer.name, allocation_name
                    ))
                })?;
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
            if !tensor_names.insert(buffer.name.clone()) {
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
    let mut exec_graph_by_name: HashMap<&str, &GraphExecution> =
        HashMap::with_capacity(execution.graphs.len());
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
        .filter(|graph| graph.kind == "speculative" || crate::mtp::is_speculative_name(&graph.name))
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
        .as_ref()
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
        .map(|allocation| RankAllocationBinding {
            name: allocation.name.clone(),
            address: allocation.address,
            extent: alloc_by_name[allocation.name.as_str()].1,
            memory: match allocation.memory {
                Memory::Device => 0,
                Memory::MappedHost => 1,
                Memory::Peer => 2,
            },
            alignment: allocation.alignment,
            runtime_sized: allocation.sizing.is_some(),
        })
        .collect();

    let mut devices = Vec::with_capacity(rank.allocations.len());
    for allocation in &rank.allocations {
        let file = storage
            .get(allocation.name.as_str())
            .map(|(file, _)| file.clone())
            .unwrap_or_default();
        devices.push(Device {
            name: allocation.name.clone(),
            size: allocation.nbytes,
            size2: allocation.nbytes,
            storage: file,
            extents: extents.remove(allocation.name.as_str()).unwrap_or_default(),
            va: allocation.address.unwrap_or(0),
            memory: allocation.memory,
            relocations: allocation.relocations.len(),
        });
    }

    let mut modules = Vec::new();
    for (module_index, module) in rank.modules.iter().enumerate() {
        let cubin = resource_files
            .get(module.cubin as usize)
            .ok_or_else(|| {
                Error::Manifest(format!(
                    "rank {} module {} names resource {} but the rank has {}",
                    rank.rank,
                    module.name,
                    module.cubin,
                    rank.resources.len()
                ))
            })?
            .0
            .clone();
        modules.push(ModuleResource {
            name: module.name.clone(),
            cubin,
            globals: module
                .globals
                .iter()
                .zip(global_files.get(module_index).into_iter().flatten())
                .map(|(global, (file, size))| Global {
                    symbol: global.symbol.clone(),
                    file: file.clone(),
                    size: *size,
                })
                .collect(),
        });
    }

    let mut catalog = Vec::new();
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

    let mut directory_graphs = Vec::new();
    for graph in &rank.graphs {
        let file = resource_files
            .get(graph.resource as usize)
            .ok_or_else(|| {
                Error::Manifest(format!(
                    "rank {} graph {} names resource {} but the rank has {}",
                    rank.rank,
                    graph.name,
                    graph.resource,
                    rank.resources.len()
                ))
            })?
            .0
            .clone();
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
        context: CudaContext::default(),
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

    Ok(Payload2RankView {
        rank: rank.rank,
        deployment_id: rank.deployment_id.clone(),
        body_sha256: rank.body_sha256,
        directory,
        engram,
        tensors,
        graphs,
        speculation,
        ple,
        allocations,
        reservations: rank.reservations.clone(),
        storage_extents,
        descriptors,
        steps,
        body: rank.clone(),
    })
}
