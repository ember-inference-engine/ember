//! Package open, signed bodies and the selected rank set.

use super::schema::S_PAYLOAD_USE;
use super::*;
use crate::wire::Message;

impl Payload2 {
    /// Parse a payload-format-2 primary. `layout` and `primary` are the package
    /// container already opened by [`crate::Package::open`].
    pub fn open(path: &Path, layout: &Layout, primary: &mut File) -> Result<Self> {
        let manifest_raw = read_tensor(layout, primary, MANIFEST)?
            .ok_or_else(|| Error::Container("no flare.manifest tensor".into()))?;
        let locations_raw = read_tensor(layout, primary, LOCATIONS)?
            .ok_or_else(|| Error::Container("payload packages require flare.locations".into()))?;
        let locations = parse_locations(&locations_raw)?;
        let mut location_index: HashMap<Vec<u8>, usize> = HashMap::with_capacity(locations.len());
        for (idx, loc) in locations.iter().enumerate() {
            location_index.entry(loc.id.clone()).or_insert(idx);
        }
        let location_index = Arc::new(location_index);
        let envelope = Msg::new(&manifest_raw);
        let envelope_version = envelope.u64_or(1, 0)? as u32;
        if envelope_version != FORMAT_VERSION {
            return Err(Error::Unsupported {
                feature: "payload-format",
                detail: format!(
                    "unsupported payload package format version {envelope_version}; \
                     this runtime requires {FORMAT_VERSION}"
                ),
            });
        }
        let package_id = fixed_digest(envelope.bytes(2)?.unwrap_or(&[]), "package id")?;
        let signer = fixed_digest(envelope.bytes(3)?.unwrap_or(&[]), "signer fingerprint")?;
        let package_body = envelope
            .bytes(4)?
            .ok_or_else(|| Error::Manifest("payload envelope carries no package body".into()))?;
        let package_signature = envelope.bytes(5)?.unwrap_or(&[]).to_vec();
        let body = Msg::new(package_body);
        let mut package_commitments = Vec::new();
        for commitment in body.msgs(10)? {
            package_commitments.push(BodyCommitment {
                deployment_id: commitment.str_or(1, "")?,
                digest: fixed_digest(
                    commitment.bytes(2)?.unwrap_or(&[]),
                    "deployment body digest",
                )?,
            });
        }
        let format_version = body.u64_or(1, 0)? as u32;
        if format_version != FORMAT_VERSION {
            return Err(Error::Unsupported {
                feature: "payload-format",
                detail: format!(
                    "unsupported package body format version {format_version}; \
                     this runtime requires {FORMAT_VERSION}"
                ),
            });
        }
        let model_identity = body.str_or(3, "")?;
        let hardware_identity = body.str_or(4, "")?;
        let publisher = body.msg(5)?.unwrap_or(Msg::new(&[]));
        let namespace = publisher.str_or(1, "")?;
        let official_source = publisher.str_or(2, "")?;
        let development = publisher.u64_or(3, 0)? != 0;
        // The declaration is inside the signed package body. Parse it before
        // any payload byte is read; `authenticate` validates and recomputes it
        // before materialization. A malformed or duplicate declaration fails
        // here, not after an executable has been mapped.
        let content = read_content_identity(&body)?;
        let frontend = body.msg(6)?;
        let sampling_msg = body.msg(7)?;
        let frontend_eos = match &frontend {
            Some(f) => f.packed_varints(3)?,
            None => Vec::new(),
        };
        let tokens_eos = frontend
            .and_then(|f| f.msg(1).ok().flatten())
            .and_then(|t| t.str_or(2, "").ok())
            .unwrap_or_default();
        // A malformed signed settings record is refused here, before any
        // payload byte is read. `.ok()` used to turn it into the defaults, so
        // `inspect`/`contract` and the export gate could not see the damage.
        let frontend_settings = match &frontend {
            Some(f) => Some(crate::contract::FrontendSettings::parse_record(f.0)?),
            None => None,
        };
        let frontend_image = frontend_settings
            .as_ref()
            .and_then(|settings| settings.image);
        let frontend_placeholder = frontend_settings
            .as_ref()
            .and_then(|settings| settings.image_placeholder_token);
        let sampling = sampling_msg.map(crate::manifest::sampling_of).transpose()?;

        let mut descriptors: BTreeMap<Vec<u8>, u64> = BTreeMap::new();
        for d in body.msgs(8)? {
            add_descriptor(&mut descriptors, d.0)?;
        }

        // ---- deployments and ranks ------------------------------------
        let (mut deployments, signed_ranks) = signed_bodies::read(envelope, layout, primary)?;

        let mut parsed_deployments = Vec::new();
        let mut global_resource_ids: BTreeSet<u64> = BTreeSet::new();
        for deployment in &mut deployments {
            let index = deployment.index;
            let d = Msg::new(&deployment.body);
            let deployment_id = d.str_or(1, "")?;
            let architecture: Vec<i32> =
                d.packed_varints(2)?.into_iter().map(|v| v as i32).collect();
            let tensor_parallel = d.u64_or(3, 0)? as u32;
            if architecture.len() != 2
                || architecture[0] <= 0
                || architecture[1] < 0
                || architecture.iter().any(|value| *value > 1024)
            {
                return Err(Error::Manifest(format!(
                    "deployment {deployment_id:?} architecture {architecture:?} is not a \
                     compute capability"
                )));
            }
            let cluster_world = match d.msg(5)? {
                Some(cluster) => {
                    let world = cluster.u64_or(1, 0)?;
                    if world == 0 {
                        return Err(Error::Manifest(format!(
                            "deployment {deployment_id:?} declares a zero world size"
                        )));
                    }
                    Some(world as u32)
                }
                None => None,
            };
            let serving = d
                .bytes(4)?
                .ok_or_else(|| Error::Manifest("deployment has no serving contract".into()))?;
            let info = parse_serving(serving)?;
            for r in d.msgs(8)? {
                add_descriptor(&mut descriptors, r.0)?;
            }
            for commitment in d.msgs(9)? {
                deployment.rank_commitments.push(RankCommitment {
                    rank: commitment.u64_or(1, 0)? as u32,
                    digest: fixed_digest(commitment.bytes(2)?.unwrap_or(&[]), "rank body digest")?,
                });
            }
            let matching_ranks: Vec<&SignedRank> = signed_ranks
                .iter()
                .filter(|signed| signed.deployment == index)
                .collect();
            let workers = std::thread::available_parallelism()
                .map(std::num::NonZeroUsize::get)
                .unwrap_or(1)
                .clamp(1, 8)
                .min(matching_ranks.len());
            let parsed_rank_results: Vec<Result<Rank>> = if workers > 1 {
                let chunk = matching_ranks.len().div_ceil(workers);
                let chunk_count = matching_ranks.chunks(chunk).len();
                std::thread::scope(|scope| {
                    let mut handles = Vec::with_capacity(chunk_count);
                    let mut chunks: Vec<Option<Vec<Result<Rank>>>> =
                        (0..chunk_count).map(|_| None).collect();
                    for (worker, slice) in matching_ranks.chunks(chunk).enumerate() {
                        let slice_len = slice.len();
                        match std::thread::Builder::new().spawn_scoped(scope, move || {
                            slice
                                .iter()
                                .map(|signed| parse_rank(&signed.body))
                                .collect::<Vec<_>>()
                        }) {
                            Ok(handle) => handles.push((worker, slice_len, handle)),
                            Err(_) => {
                                chunks[worker] = Some(
                                    slice
                                        .iter()
                                        .map(|signed| parse_rank(&signed.body))
                                        .collect::<Vec<_>>(),
                                );
                            }
                        }
                    }
                    for (worker, slice_len, handle) in handles {
                        let res = handle.join().unwrap_or_else(|_| {
                            (0..slice_len)
                                .map(|_| Err(Error::Manifest("rank parse worker panicked".into())))
                                .collect()
                        });
                        chunks[worker] = Some(res);
                    }
                    chunks.into_iter().flatten().flatten().collect()
                })
            } else {
                matching_ranks
                    .iter()
                    .map(|signed| parse_rank(&signed.body))
                    .collect()
            };
            let mut ranks = Vec::with_capacity(matching_ranks.len());
            for (signed, body) in matching_ranks.into_iter().zip(parsed_rank_results) {
                let rank = signed.rank;
                let raw = &signed.body;
                let body = body?;
                if body.rank != rank {
                    return Err(Error::Manifest(format!(
                        "signed rank {rank} carries body rank {}",
                        body.rank
                    )));
                }
                for resource in &body.resources {
                    if !global_resource_ids.insert(resource.resource_id) {
                        return Err(Error::Manifest(format!(
                            "executable resource id {} is reused across the signed ranks",
                            resource.resource_id
                        )));
                    }
                }
                for r in Msg::new(raw).msgs(7)? {
                    add_descriptor(&mut descriptors, r.0)?;
                }
                ranks.push(body);
            }
            if ranks.is_empty() {
                return Err(Error::Manifest(format!(
                    "deployment {deployment_id:?} (index {index}) signs no rank"
                )));
            }
            if tensor_parallel != 0 && tensor_parallel as usize != ranks.len() {
                return Err(Error::Manifest(format!(
                    "deployment {deployment_id:?} declares tensor parallel {tensor_parallel}                      but signs {} rank(s)",
                    ranks.len()
                )));
            }
            // `DeploymentBody.rebuild` (6) on older exports, `preparation`
            // (10) on newer ones: the width the export was prepared for must
            // be the width the deployment signs.
            if let Some((tp, source)) =
                crate::preparation::declared_tensor_parallel(d.msg(6)?, d.msg(10)?)?
            {
                if tp != ranks.len() {
                    return Err(Error::Manifest(format!(
                        "deployment {deployment_id:?}: the {} declares tensor parallel {tp} \
                         but the deployment signs {} rank(s)",
                        source.manifest(),
                        ranks.len()
                    )));
                }
            }
            for body in &ranks {
                if body.deployment_id != deployment_id {
                    return Err(Error::Manifest(format!(
                        "rank {} names deployment {:?}; its parent is {:?}",
                        body.rank, body.deployment_id, deployment_id
                    )));
                }
            }
            ranks.sort_by_key(|r| r.rank);
            let contract = parse_semantic_contract(&info.model_contract)?;
            let engram = match d.msg(7)? {
                Some(raw) => Some(parse_engram(raw.0)?),
                None => None,
            };
            parsed_deployments.push(Deployment {
                deployment_id,
                architecture,
                tensor_parallel,
                cluster_world,
                contract,
                contract_raw: info.model_contract,
                model_id: info.model_id,
                identity: info.identity,
                max_sequence_tokens: info.max_sequence_tokens,
                prefill_chunk_size: info.prefill_chunk_size,
                pages: info.pages,
                state_rows: info.state_rows,
                snapshots: info.snapshots,
                page_tokens: info.page_tokens,
                served_names: info.served_names,
                max_active: info.max_active,
                speculative_widths: info.speculative_widths,
                speculative_fixed_width: info.speculative_fixed_width,
                history_drafts: info.history_drafts,
                speculative_proposal_source: info.speculative_proposal_source,
                speculative_token_capacity: info.speculative_token_capacity,
                engram,
                ranks,
            });
        }

        // ---- ABI / contract gate, before any payload work --------------
        for deployment in &parsed_deployments {
            for rank in &deployment.ranks {
                let execution = rank.execution.as_ref().ok_or_else(|| {
                    Error::Manifest(format!(
                        "rank {} has no execution block; the payload carrier requires one",
                        rank.rank
                    ))
                })?;
                check_versions(execution.abi_version, deployment.contract.version)?;
            }
        }
        let selected = &parsed_deployments[0];
        let rank = selected
            .ranks
            .iter()
            .find(|r| r.rank == 0)
            .ok_or_else(|| Error::Manifest("deployment signs no rank 0".into()))?;
        let selected_execution = rank
            .execution
            .as_ref()
            .ok_or_else(|| Error::Manifest("rank 0 has no execution block".into()))?;
        let rank_ids: Vec<u32> = selected.ranks.iter().map(|r| r.rank).collect();
        let signed_rank_count = signed_ranks.len();
        let execution_abi = selected_execution.abi_version;
        let contract_version = selected.contract.version;
        // Sized allocations are bounded by the serving contract's row/page
        // counts; `Sizing.maximum` is a capacity hint, not the allocation.
        let state_rows = selected.state_rows;
        let pages = selected.pages;

        // ---- plan the synthetic payload (no payload bytes are read) ----
        //
        // The layout is computed from the signed descriptors and the parsed
        // bodies only. Verification and materialization happen together in
        // [`Payload2::authenticate`], after every required Ed25519 body has
        // been checked and every stored-data commitment re-hashed.
        //
        // The package + selected deployment + selected rank catalog is the
        // only scope that authorizes a slice: a rank may not name a payload
        // another rank declared.
        let mut selected_descriptors: BTreeMap<Vec<u8>, u64> = BTreeMap::new();
        for d in body.msgs(8)? {
            add_descriptor(&mut selected_descriptors, d.0)?;
        }
        for d in Msg::new(&deployments[0].body).msgs(8)? {
            add_descriptor(&mut selected_descriptors, d.0)?;
        }
        for signed in &signed_ranks {
            if signed.deployment != 0 || signed.rank != 0 {
                continue;
            }
            for d in Msg::new(&signed.body).msgs(7)? {
                add_descriptor(&mut selected_descriptors, d.0)?;
            }
        }
        // Engram partitions are owned by individual ranks of the selected
        // deployment. Their descriptors are signed by those rank bodies, so
        // validate every shard against the package + selected-deployment +
        // every-selected-rank catalog, while payload reads stay in the
        // selected-rank scope above.
        let mut engram_descriptors = selected_descriptors.clone();
        for signed in &signed_ranks {
            if signed.deployment != 0 {
                continue;
            }
            for d in Msg::new(&signed.body).msgs(7)? {
                add_descriptor(&mut engram_descriptors, d.0)?;
            }
        }
        let selected_derivations = match read_tensor(layout, primary, DERIVATIONS)? {
            Some(raw) => Some(parse_derivations(&raw)?),
            None => None,
        };
        let synthetic = temp_payload()?.0;
        let layout_world = selected.ranks.len().max(1);
        let mut files = Vec::new();
        let mut steps = Vec::new();
        let mut offset = 0u64;

        let mut directories: HashMap<&str, u64> = HashMap::with_capacity(rank.allocations.len());
        for allocation in &rank.allocations {
            if directories
                .insert(allocation.name.as_str(), allocation.nbytes)
                .is_some()
            {
                return Err(Error::Manifest(format!(
                    "duplicate allocation name {:?}",
                    allocation.name
                )));
            }
        }
        let mut initializers_by_alloc: HashMap<&str, Vec<&Initializer>> =
            HashMap::with_capacity(rank.allocations.len());
        for init in &rank.initializers {
            if !directories.contains_key(init.allocation.as_str()) {
                return Err(Error::Manifest(format!(
                    "initializer names allocation {:?} which the rank does not declare",
                    init.allocation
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
        for (index, allocation) in rank.allocations.iter().enumerate() {
            let Some(mut own) = initializers_by_alloc.remove(allocation.name.as_str()) else {
                continue;
            };
            own.sort_by_key(|i| i.destination_offset);
            let mut extents_here = Vec::with_capacity(own.len());
            let mut end = 0u64;
            let name = if layout_world > 1 {
                format!("rank-{}-alloc-{index}-{}", rank.rank, allocation.name)
            } else {
                format!("alloc-{index}-{}", allocation.name)
            };
            let start = offset;
            let limit = directories[allocation.name.as_str()];
            for init in own {
                let len = init.source.slice.nbytes;
                if len == 0 {
                    return Err(Error::Manifest(format!(
                        "allocation {}: initializer at {} carries no bytes",
                        allocation.name, init.destination_offset
                    )));
                }
                if init.destination_offset < end {
                    return Err(Error::Manifest(format!(
                        "allocation {}: initializer at {} overlaps the previous range \
                         (destinations must be disjoint)",
                        allocation.name, init.destination_offset
                    )));
                }
                let init_end = init.destination_offset.checked_add(len).ok_or_else(|| {
                    Error::Manifest(format!(
                        "allocation {}: initializer destination {} (+{len} B) overflows u64",
                        allocation.name, init.destination_offset
                    ))
                })?;
                if init_end > limit {
                    return Err(Error::Manifest(format!(
                        "allocation {}: initializer at {} (+{len} B) exceeds the {limit} B \
                         allocation",
                        allocation.name, init.destination_offset
                    )));
                }
                steps.push(MaterializeStep {
                    file: name.clone(),
                    offset,
                    size: len,
                    op: MaterializeOp::Slice(init.source.clone()),
                    scope: StepScope::Rank(rank.rank),
                });
                offset = offset.checked_add(len).ok_or_else(|| {
                    Error::Manifest(format!(
                        "materialized payload offset overflows u64 at allocation {}",
                        allocation.name
                    ))
                })?;
                extents_here.push(Extent {
                    dst_offset: init.destination_offset,
                    length: len,
                });
                end = init_end;
            }
            let size = offset - start;
            files.push(FileRow {
                name: name.clone(),
                offset: start,
                size,
            });
            extents.insert(allocation.name.as_str(), extents_here);
            storage.insert(allocation.name.as_str(), (name, size));
        }

        // Every executable resource's synthetic file range. Its bytes are
        // decompressed and chunk-authenticated before this range is written.
        let mut resource_files: Vec<(String, u64)> = Vec::new();
        for (index, resource) in rank.resources.iter().enumerate() {
            let name = format!("resource-{index}-{}", resource.resource_id);
            let start = offset;
            offset = offset.checked_add(resource.decoded_nbytes).ok_or_else(|| {
                Error::Manifest(format!(
                    "executable resource {} decoded length overflows the payload image",
                    resource.resource_id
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
        }

        // Frontend assets: planned from their signed uses, digest-checked when
        // the payload is authenticated.
        let mut assets = Vec::new();
        let mut asset_plans = Vec::new();
        for (index, asset) in body.msgs(9)?.into_iter().enumerate() {
            let name = asset.str_or(1, "")?;
            if name.is_empty() {
                return Err(Error::Manifest("frontend asset has an empty name".into()));
            }
            let use_msg = asset
                .msg(2)?
                .ok_or_else(|| Error::Manifest(format!("asset {name} has no payload use")))?;
            let source = parse_use(Message::decode(use_msg.0, &S_PAYLOAD_USE)?)?;
            if source.role != 6 {
                return Err(Error::Manifest(format!(
                    "frontend asset {name} uses payload role {}; frontend assets use role 6",
                    source.role
                )));
            }
            let described = descriptors
                .get(&source.slice.payload_id)
                .copied()
                .ok_or_else(|| {
                    Error::Manifest(format!(
                        "asset {name} names {} which no descriptor describes",
                        hex::encode(&source.slice.payload_id)
                    ))
                })?;
            if source.slice.offset != 0 || source.slice.nbytes != described {
                return Err(Error::Manifest(format!(
                    "frontend asset {name} must use its whole {described} B payload"
                )));
            }
            let expected = fixed_digest(
                asset.bytes(3)?.unwrap_or(&[]),
                &format!("asset {name} sha256"),
            )?;
            let start = offset;
            let size = source.slice.nbytes;
            offset = offset.checked_add(size).ok_or_else(|| {
                Error::Manifest(format!(
                    "frontend asset {name} length overflows the payload image"
                ))
            })?;
            let file = format!("asset-{index}-{name}");
            files.push(FileRow {
                name: file.clone(),
                offset: start,
                size,
            });
            asset_plans.push(AssetPlan {
                name: name.clone(),
                sha256: expected,
                source,
            });
            steps.push(MaterializeStep {
                file,
                offset: start,
                size,
                op: MaterializeOp::Asset(index),
                scope: StepScope::Package,
            });
            assets.push(Asset {
                name,
                offset: start,
                size,
                sha256: hex::encode(expected),
            });
        }
        // Module globals: plaintext initialized data the loader copies into a
        // module symbol after the cubin loads. They are authenticated state,
        // not executable resources, so they are copied byte for byte.
        let mut global_files: Vec<Vec<(String, u64)>> = Vec::new();
        for (module_index, module) in rank.modules.iter().enumerate() {
            let mut rows = Vec::new();
            for (global_index, global) in module.globals.iter().enumerate() {
                if global.contents.slice.nbytes != global.nbytes {
                    return Err(Error::Manifest(format!(
                        "module {} global {:?} declares {} B but its payload slice carries {} B",
                        module.name, global.symbol, global.nbytes, global.contents.slice.nbytes
                    )));
                }
                if global.nbytes == 0 {
                    return Err(Error::Manifest(format!(
                        "module {} global {:?} declares no bytes",
                        module.name, global.symbol
                    )));
                }
                let name = if layout_world > 1 {
                    format!(
                        "rank-{}-global-{module_index}-{global_index}-{}",
                        rank.rank, global.symbol
                    )
                } else {
                    format!("global-{module_index}-{global_index}-{}", global.symbol)
                };
                let start = offset;
                offset = offset.checked_add(global.nbytes).ok_or_else(|| {
                    Error::Manifest(format!(
                        "module {} global {:?} length overflows the payload image",
                        module.name, global.symbol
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
            }
            global_files.push(rows);
        }

        // Offloaded n-gram tables: plan the selected rank's planes exactly as
        // the signed `Engram` catalog names them. The slices are re-hashed by
        // authentication before this range is published.
        let engram = match selected.engram.as_ref() {
            Some(engram) => Some(plan_engram(
                engram,
                rank.rank,
                selected.ranks.len().max(1),
                rank.execution.as_ref(),
                &mut files,
                &mut steps,
                &mut offset,
            )?),
            None => None,
        };

        // ---- Directory ------------------------------------------------
        let mut devices = Vec::with_capacity(rank.allocations.len());
        for allocation in &rank.allocations {
            let file = storage
                .get(allocation.name.as_str())
                .map(|(file, _)| file.clone())
                .unwrap_or_default();
            // Runtime-sized allocations (the declared cache planes and the
            // continuation pool) keep size 0: ember's declared-plane mapper
            // sizes them from the scheduler's cache/state buffers. `Sizing` is
            // a capacity bound, not the mapping.
            let effective = allocation.nbytes;
            devices.push(Device {
                name: allocation.name.clone(),
                size: effective,
                // `size2` is the declared `nbytes`. A runtime-sized allocation
                // (`nbytes == 0`) keeps 0 here and carries its geometry in
                // `size`; every other allocation repeats its own length.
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
                        "module {} names resource {} but the rank has {}",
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
                        "function {} declares a {width} B parameter, wider than a catalog u32",
                        function.symbol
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

        let mut graphs = Vec::new();
        for graph in &rank.graphs {
            let file = resource_files
                .get(graph.resource as usize)
                .ok_or_else(|| {
                    Error::Manifest(format!(
                        "graph {} names resource {} but the rank has {}",
                        graph.name,
                        graph.resource,
                        rank.resources.len()
                    ))
                })?
                .0
                .clone();
            graphs.push(crate::manifest::GraphRow {
                name: graph.name.clone(),
                // `Graph.flags` is not a graph kind; nothing reads it for
                // dispatch and printing it as one would be nonsense.
                kind: 0,
                flags: Some(graph.flags),
                file,
                non_edge_records: graph.node_count,
                edge_records: graph.edge_count,
                kernel_ids: Vec::new(),
            });
        }

        let execution = rank.execution.as_ref().expect("gated above");
        let buffers = scheduler_buffers(execution);
        // `input_frame_bytes` is the host input frame, not the continuation
        // pool: ABI5 sizes the state pool with an allocation's
        // `Sizing{capacity: STATE_ROWS, unit_bytes, maximum}`.
        let scheduler = SchedulerLayout {
            abi_version: execution.abi_version as u64,
            concurrency: execution.max_active,
            state_pool_bytes: state_pool_bytes(execution, &rank.allocations, state_rows)?,
            buffers,
            graphs: execution
                .graphs
                .iter()
                .map(|g| ExecutionGraphRow {
                    name: g.name.clone(),
                    kind: g.kind.clone(),
                    sampling_mode: g.sampling_mode.clone(),
                    batch_capacity: g.batch_capacity,
                    token_capacity: g.token_capacity,
                    packed_token_capacity: g.packed_token_capacity,
                    prefill_capacity: g.prefill_capacity,
                    draft_tokens: g.draft_tokens,
                    verify_tokens: g.verify_tokens,
                    speculation_enabled: g.speculation_enabled,
                    draft_source: g.draft_source,
                    confidence_width: g.confidence_width,
                    estimated_duration_ns: g.estimated_duration_ns,
                    input_bindings: g.input_bindings.clone(),
                    tuned_bindings: g.tuned_bindings.clone(),
                })
                .collect(),
            tuning_graphs: execution
                .tuning_graphs
                .iter()
                .map(|g| TuningGraphRow {
                    name: g.name.clone(),
                    outputs: g.outputs.clone(),
                    status_buffer: g.status_buffer.clone(),
                })
                .collect(),
        };

        let mut magic = Vec::new();
        for a in &selected.architecture {
            magic.extend_from_slice(&a.to_le_bytes());
        }

        let mut directory = Directory {
            magic,
            reservations: rank.reservations.clone(),
            scheduler: Some(scheduler),
            // Payload format 2 declares no CUDA context settings in the rank
            // body fields this reader models, so the loader starts from the
            // default context the runtime has always used.
            context: CudaContext::default(),
            devices,
            modules,
            catalog,
            graphs,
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

        // Rank 0 keeps the historical layout above. Every other signed rank of
        // the selected deployment gets its own planned view, appended to the
        // same authenticated synthetic image. Building all views before
        // authentication is metadata-only: no stored byte has been read yet.
        let world = selected.ranks.len().max(1);
        let mut scratch_files = Vec::new();
        let mut scratch_offset = 0u64;
        let rank0 = plan_rank_view(
            rank,
            selected,
            world,
            selected_descriptors.clone(),
            selected.engram.as_ref(),
            state_rows,
            &mut scratch_files,
            &mut scratch_offset,
        )?;
        let rank0_steps: Vec<MaterializeStep> = steps
            .iter()
            .filter(|step| step.scope == StepScope::Rank(rank.rank))
            .cloned()
            .collect();
        let mut rank_views = vec![Payload2RankView {
            rank: rank.rank,
            deployment_id: rank.deployment_id.clone(),
            body_sha256: rank.body_sha256,
            directory: directory.clone(),
            engram: engram.clone(),
            tensors: rank0.tensors,
            graphs: rank0.graphs,
            speculation: rank0.speculation,
            ple: rank0.ple,
            allocations: rank0.allocations,
            reservations: rank0.reservations,
            storage_extents: rank0.storage_extents,
            descriptors: selected_descriptors.clone(),
            steps: rank0_steps,
            body: rank.clone(),
        }];
        let mut base_rank_descriptors = descriptors;
        for d in Msg::new(&deployments[0].body).msgs(8)? {
            add_descriptor(&mut base_rank_descriptors, d.0)?;
        }
        let other_ranks: Vec<(&Rank, &[u8])> = selected
            .ranks
            .iter()
            .filter(|other| other.rank != rank.rank)
            .map(|other| {
                let signed = signed_ranks
                    .iter()
                    .find(|signed| signed.deployment == 0 && signed.rank == other.rank)
                    .ok_or_else(|| {
                        Error::Manifest(format!(
                            "rank {} has no signed body in deployment 0",
                            other.rank
                        ))
                    })?;
                Ok((other, signed.body.as_slice()))
            })
            .collect::<Result<Vec<_>>>()?;
        let workers = std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1)
            .clamp(1, 8)
            .min(other_ranks.len());
        if workers > 1 {
            type PlannedRank = Result<(Payload2RankView, Vec<FileRow>, u64)>;
            let chunk = other_ranks.len().div_ceil(workers);
            let chunk_count = other_ranks.chunks(chunk).len();
            let base_ref = &base_rank_descriptors;
            let plan_one = |(other, signed_body): &(&Rank, &[u8])| -> PlannedRank {
                let mut rank_descriptors = base_ref.clone();
                for d in Msg::new(signed_body).msgs(7)? {
                    add_descriptor(&mut rank_descriptors, d.0)?;
                }
                let mut local_files = Vec::new();
                let mut local_offset = 0u64;
                let view = plan_rank_view(
                    other,
                    selected,
                    world,
                    rank_descriptors,
                    selected.engram.as_ref(),
                    state_rows,
                    &mut local_files,
                    &mut local_offset,
                )?;
                Ok((view, local_files, local_offset))
            };
            let planned: Vec<PlannedRank> = std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(chunk_count);
                let mut chunks: Vec<Option<Vec<PlannedRank>>> =
                    (0..chunk_count).map(|_| None).collect();
                for (worker, slice) in other_ranks.chunks(chunk).enumerate() {
                    let slice_len = slice.len();
                    match std::thread::Builder::new().spawn_scoped(scope, move || {
                        slice.iter().map(plan_one).collect::<Vec<_>>()
                    }) {
                        Ok(handle) => handles.push((worker, slice_len, handle)),
                        Err(_) => {
                            chunks[worker] = Some(slice.iter().map(plan_one).collect::<Vec<_>>());
                        }
                    }
                }
                for (worker, slice_len, handle) in handles {
                    let res = handle.join().unwrap_or_else(|_| {
                        (0..slice_len)
                            .map(|_| Err(Error::Manifest("rank planning worker panicked".into())))
                            .collect()
                    });
                    chunks[worker] = Some(res);
                }
                chunks.into_iter().flatten().flatten().collect()
            });
            for item in planned {
                let (mut view, mut local_files, local_size) = item?;
                let base = offset;
                offset = offset.checked_add(local_size).ok_or_else(|| {
                    Error::Manifest(format!(
                        "rank {} materialized payload offset overflows u64",
                        view.rank
                    ))
                })?;
                for file in &mut local_files {
                    file.offset += base;
                }
                for step in &mut view.steps {
                    step.offset += base;
                }
                if let Some(engram) = &mut view.engram {
                    for table in &mut engram.tables {
                        table.weights_offset += base;
                        table.scales_offset += base;
                    }
                }
                files.extend(local_files);
                steps.extend(view.steps.iter().cloned());
                rank_views.push(view);
            }
        } else {
            for (other, signed_body) in other_ranks {
                let mut rank_descriptors = base_rank_descriptors.clone();
                for d in Msg::new(signed_body).msgs(7)? {
                    add_descriptor(&mut rank_descriptors, d.0)?;
                }
                let view = plan_rank_view(
                    other,
                    selected,
                    world,
                    rank_descriptors,
                    selected.engram.as_ref(),
                    state_rows,
                    &mut files,
                    &mut offset,
                )?;
                steps.extend(view.steps.iter().cloned());
                rank_views.push(view);
            }
        }
        for view in &mut rank_views {
            view.directory.files = files.clone();
        }
        directory.files = files;
        let selected_rank_body = rank_views[0].body.clone();
        let input_frame_bytes = selected_rank_body
            .execution
            .as_ref()
            .map(|execution| execution.input_frame_bytes)
            .unwrap_or(0);
        let engram = rank_views[0].engram.clone();
        let world_size = rank_views.len();

        let max_active = selected.max_active.unwrap_or(execution.max_active);
        Ok(Payload2 {
            raw: manifest_raw,
            package_id,
            signer,
            package_signature,
            package_commitments,
            signed_deployments: deployments,
            signed_ranks,
            rank_ids,
            format_version,
            model_identity,
            hardware_identity,
            namespace,
            official_source,
            development,
            assets,
            deployments: parsed_deployments.len(),
            ranks: signed_rank_count,
            directory,
            world: world_size,
            cluster_world: selected.cluster_world,
            rank_views,
            contract: selected.contract.clone(),
            contract_raw: selected.contract_raw.clone(),
            contract_version,
            execution_abi,
            model_id: selected.model_id.clone(),
            serving_identity: selected.identity.clone(),
            max_sequence_tokens: selected.max_sequence_tokens,
            prefill_chunk_size: selected.prefill_chunk_size,
            pages,
            state_rows,
            snapshots: selected.snapshots,
            page_tokens: selected.page_tokens,
            served_names: selected.served_names.clone(),
            max_active,
            speculative_widths: selected.speculative_widths.clone(),
            speculative_fixed_width: selected.speculative_fixed_width,
            history_drafts: selected.history_drafts,
            speculative_proposal_source: selected.speculative_proposal_source.clone(),
            speculative_token_capacity: selected.speculative_token_capacity,
            completion_token_capacity: selected_execution.completion_token_capacity,
            engram,
            engram_wire: selected.engram.clone(),
            input_frame_bytes,
            deployment_id: selected.deployment_id.clone(),
            tensor_parallel: selected.tensor_parallel,
            payload_len: offset,
            synthetic,
            image: Mutex::new(ImageState {
                done: vec![false; steps.len()],
                writer: None,
                failure: None,
            }),
            direct_sources: Mutex::new(Vec::new()),
            payload_digests: Arc::new(PayloadDigests::default()),
            hash_workers: AtomicUsize::new(0),
            pacing: Arc::new(VerifyPacing::new()),
            has_derivations: selected_derivations.is_some(),
            primary: path.to_path_buf(),
            primary_layout: Arc::new(layout.clone()),
            selected_rank: selected_rank_body,
            descriptors: selected_descriptors,
            engram_descriptors,
            derivations: selected_derivations,
            locations,
            location_index,
            steps,
            asset_plans,
            authenticated: AtomicBool::new(false),
            fully_verified: AtomicBool::new(false),
            poisoned: AtomicBool::new(false),
            receipt_cached: AtomicBool::new(false),
            full_pass_bytes: AtomicU64::new(0),
            auth: Mutex::new(()),
            admission: Mutex::new(()),
            verification: Mutex::new(VerificationStatus::NotAdmitted),
            verification_ready: Condvar::new(),
            receipt_status: Mutex::new(ReceiptStatus::Disabled),
            deferred: Mutex::new(None),
            admission_stamps: Mutex::new(BTreeMap::new()),
            verified_ranks: Mutex::new(HashSet::new()),
            frontend_eos,
            frontend_image,
            frontend_placeholder,
            content,
            content_check: Mutex::new(None),
            derived_content: Mutex::new(None),
            sampling,
            tokens_eos,
        })
    }

    /// Number of Ed25519 bodies an envelope carries: the package body plus
    /// every signed deployment and every signed rank.
    pub fn signed_body_count(&self) -> usize {
        1 + self.signed_deployments.len() + self.signed_ranks.len()
    }

    /// Verify every Ed25519 body in the envelope under the trusted publisher
    /// key, and bind each body to its parent commitment.
    ///
    /// The domain is `flare-package-signature-v5`; the signature covers the
    /// exact serialized body bytes, so nothing is parsed and reserialized
    /// before verification. Parent commitments are SHA-256 digests of the exact
    /// child bodies, so a signature over a parent also authenticates the bytes
    /// its commitment names. There is no unsigned/accept-any fallback: a
    /// missing signature, a wrong key, a tampered body, a missing body and a
    /// duplicate body are all refusals.
    pub fn verify_signatures(&self, publisher_public_key: &[u8; 32]) -> Result<usize> {
        let fingerprint = sha256(publisher_public_key);
        if fingerprint != self.signer {
            return Err(Error::Crypto(format!(
                "publisher key fingerprint {} does not sign this package (signer {})",
                hex::encode(fingerprint),
                hex::encode(self.signer)
            )));
        }

        let envelope = Msg::new(&self.raw);
        let package_body = envelope
            .bytes(4)?
            .ok_or_else(|| Error::Manifest("payload envelope carries no package body".into()))?;
        if self.package_signature.len() != 64 {
            return Err(Error::Crypto(format!(
                "payload-format-2 signature for kind 1 (0/0) has the wrong length: {} B, \
                 expected 64",
                self.package_signature.len()
            )));
        }
        let vk = crate::crypto::parse_verifying_key(publisher_public_key)?;
        crate::crypto::verify_signature_v5_with_key(
            &self.package_id,
            &self.signer,
            1,
            0,
            0,
            package_body,
            &self.package_signature,
            &vk,
        )?;
        let body = Msg::new(package_body);
        if body.bytes(2)?.unwrap_or(&[]) != self.package_id {
            return Err(Error::Crypto(
                "payload envelope and package body disagree on the package identity".into(),
            ));
        }
        if self.package_commitments.len() != self.signed_deployments.len() {
            return Err(Error::Crypto(format!(
                "package body commits to {} deployment(s) but the envelope carries {}",
                self.package_commitments.len(),
                self.signed_deployments.len()
            )));
        }

        let mut seen_deployments = BTreeSet::new();
        let dep_dups: Vec<bool> = self
            .signed_deployments
            .iter()
            .map(|signed| !seen_deployments.insert(signed.index))
            .collect();
        let verify_dep = |signed: &SignedDeployment, is_dup: bool| -> Result<()> {
            if is_dup {
                return Err(Error::Crypto(format!(
                    "duplicate signed deployment body for index {}",
                    signed.index
                )));
            }
            let commitment = self.package_commitments.get(signed.index).ok_or_else(|| {
                Error::Crypto(format!(
                    "signed deployment {} has no commitment in the package body",
                    signed.index
                ))
            })?;
            if sha256(&signed.body) != commitment.digest {
                return Err(Error::Crypto(format!(
                    "deployment {} body differs from its commitment",
                    signed.index
                )));
            }
            let decoded = Msg::new(&signed.body);
            if decoded.str_or(1, "")? != commitment.deployment_id {
                return Err(Error::Crypto(format!(
                    "deployment {} body disagrees with its commitment",
                    signed.index
                )));
            }
            crate::crypto::verify_signature_v5_with_key(
                &self.package_id,
                &self.signer,
                2,
                signed.index as u32,
                0,
                &signed.body,
                &signed.signature,
                &vk,
            )
        };
        let dep_bytes: usize = self.signed_deployments.iter().map(|d| d.body.len()).sum();
        if self.signed_deployments.len() <= 1
            || dep_bytes < crate::crypto::PARALLEL_VERIFY_MIN_BYTES
        {
            for (signed, is_dup) in self.signed_deployments.iter().zip(dep_dups) {
                verify_dep(signed, is_dup)?;
            }
        } else {
            let results: Vec<Result<()>> = std::thread::scope(|scope| {
                let handles: Vec<_> = self
                    .signed_deployments
                    .iter()
                    .zip(&dep_dups)
                    .skip(1)
                    .map(|(signed, &is_dup)| scope.spawn(move || verify_dep(signed, is_dup)))
                    .collect();
                let mut out = Vec::with_capacity(self.signed_deployments.len());
                out.push(verify_dep(&self.signed_deployments[0], dep_dups[0]));
                for handle in handles {
                    out.push(handle.join().unwrap_or_else(|_| {
                        Err(Error::Crypto("deployment verifier panicked".into()))
                    }));
                }
                out
            });
            for res in results {
                res?;
            }
        }
        for index in 0..self.package_commitments.len() {
            if !seen_deployments.contains(&index) {
                return Err(Error::Crypto(format!(
                    "no signed deployment body covers commitment {index}"
                )));
            }
        }

        let mut seen_ranks = BTreeSet::new();
        let rank_dups: Vec<bool> = self
            .signed_ranks
            .iter()
            .map(|signed| !seen_ranks.insert((signed.deployment, signed.rank)))
            .collect();
        let verify_one_rank = |signed: &SignedRank, is_dup: bool| -> Result<()> {
            let deployment = self
                .signed_deployments
                .iter()
                .find(|d| d.index == signed.deployment)
                .ok_or_else(|| {
                    Error::Crypto(format!(
                        "signed rank {} names committed deployment {}",
                        signed.rank, signed.deployment
                    ))
                })?;
            let commitment = deployment
                .rank_commitments
                .iter()
                .find(|c| c.rank == signed.rank)
                .ok_or_else(|| {
                    Error::Crypto(format!(
                        "signed rank {} has no commitment in deployment {}",
                        signed.rank, signed.deployment
                    ))
                })?;
            if is_dup {
                return Err(Error::Crypto(format!(
                    "duplicate signed rank body for deployment {} rank {}",
                    signed.deployment, signed.rank
                )));
            }
            if sha256(&signed.body) != commitment.digest {
                return Err(Error::Crypto(format!(
                    "deployment {} rank {} body differs from its commitment",
                    signed.deployment, signed.rank
                )));
            }
            let decoded = Msg::new(&signed.body);
            if decoded.u64_or(1, 0)? as u32 != signed.rank {
                return Err(Error::Crypto(format!(
                    "signed rank {} carries body rank {}",
                    signed.rank,
                    decoded.u64_or(1, 0)?
                )));
            }
            let parent = self
                .package_commitments
                .get(signed.deployment)
                .ok_or_else(|| {
                    Error::Crypto(format!(
                        "signed rank {} names deployment {} which has no package commitment",
                        signed.rank, signed.deployment
                    ))
                })?;
            if decoded.str_or(2, "")? != parent.deployment_id {
                return Err(Error::Crypto(format!(
                    "rank {} body names a deployment other than {}",
                    signed.rank, parent.deployment_id
                )));
            }
            crate::crypto::verify_signature_v5_with_key(
                &self.package_id,
                &self.signer,
                3,
                signed.deployment as u32,
                signed.rank,
                &signed.body,
                &signed.signature,
                &vk,
            )
        };
        let rank_bytes: usize = self.signed_ranks.iter().map(|r| r.body.len()).sum();
        if self.signed_ranks.len() <= 1 || rank_bytes < crate::crypto::PARALLEL_VERIFY_MIN_BYTES {
            for (signed, is_dup) in self.signed_ranks.iter().zip(rank_dups) {
                verify_one_rank(signed, is_dup)?;
            }
        } else {
            let results: Vec<Result<()>> = std::thread::scope(|scope| {
                let handles: Vec<_> = self
                    .signed_ranks
                    .iter()
                    .zip(&rank_dups)
                    .skip(1)
                    .map(|(signed, &is_dup)| scope.spawn(move || verify_one_rank(signed, is_dup)))
                    .collect();
                let mut out = Vec::with_capacity(self.signed_ranks.len());
                out.push(verify_one_rank(&self.signed_ranks[0], rank_dups[0]));
                for handle in handles {
                    out.push(handle.join().unwrap_or_else(|_| {
                        Err(Error::Crypto("rank signature verifier panicked".into()))
                    }));
                }
                out
            });
            for res in results {
                res?;
            }
        }
        for deployment in &self.signed_deployments {
            for commitment in &deployment.rank_commitments {
                if !seen_ranks.contains(&(deployment.index, commitment.rank)) {
                    return Err(Error::Crypto(format!(
                        "no signed rank body covers deployment {} rank {}",
                        deployment.index, commitment.rank
                    )));
                }
            }
        }
        Ok(self.signed_body_count())
    }

    /// Verify the envelope and require that `rank` is one the selected
    /// deployment signs. This is the payload-2 arm of [`crate::rank::verify_rank`].
    pub fn verify_rank(&self, publisher_public_key: &[u8; 32], rank: u32) -> Result<()> {
        self.verify_signatures(publisher_public_key)?;
        if self.rank_ids.contains(&rank) {
            Ok(())
        } else {
            Err(Error::Crypto(format!(
                "no signed rank group covers rank {rank}; refusing to serve it"
            )))
        }
    }

    /// True when this package was admitted (fast or paranoid) and no deferred
    /// verification has poisoned it. Reads are refused until this is true.
    pub fn is_authenticated(&self) -> bool {
        self.authenticated.load(Ordering::Acquire) && !self.is_poisoned()
    }

    /// The signed content identity declaration, if this package carries one.
    pub fn content_identity(&self) -> Option<&crate::ContentIdentity> {
        self.content.as_ref()
    }

    /// The content comparison produced by authentication.
    ///
    /// After a full pass this is `Some`, including the truthful
    /// `declared: None` result for an unextended package. A fast admission
    /// reports the signed declaration immediately and `recomputed: None`
    /// until the background pass lands; `verified` is true only when this
    /// package's signed bodies verified **and** the recomputed digest matched.
    pub fn content_verification(&self) -> crate::ContentVerification {
        self.content_check
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
            .unwrap_or(crate::ContentVerification {
                declared: self.content.clone(),
                recomputed: None,
                verified: false,
            })
    }

    /// Number of signed rank bodies committed across every signed deployment.
    ///
    /// This is the envelope's complete committed set, not just the selected
    /// deployment's ranks: Content-id v1 commits only the selected deployment's
    /// rank-0 content, so a second rank committed by any deployment is outside
    /// the digest. A signed rank body that no deployment commits to is
    /// deliberately not counted; it is a malformed signature-group record and
    /// [`Payload2::verify_signatures`] refuses it by name during authentication.
    pub(super) fn committed_rank_count(&self) -> usize {
        let mut committed = BTreeSet::new();
        for deployment in &self.signed_deployments {
            for commitment in &deployment.rank_commitments {
                committed.insert((deployment.index, commitment.rank));
            }
        }
        committed.len()
    }

    /// The selected deployment's planned world size.
    pub fn world(&self) -> usize {
        self.world
    }

    /// The selected deployment's ordered rank ids.
    pub fn rank_set(&self) -> Vec<u32> {
        self.rank_views.iter().map(|view| view.rank).collect()
    }

    /// Every planned rank view, ordered by rank id.
    pub fn rank_views(&self) -> &[Payload2RankView] {
        &self.rank_views
    }

    /// One planned rank view. A rank outside the selected deployment is
    /// refused by id, never silently mapped to rank 0.
    pub fn rank_view(&self, rank: u32) -> Result<&Payload2RankView> {
        self.rank_views
            .iter()
            .find(|view| view.rank == rank)
            .ok_or_else(|| {
                Error::Manifest(format!(
                    "rank {rank} is outside 0..{} (the selected deployment plans {} rank(s))",
                    self.rank_views.len(),
                    self.rank_views.len()
                ))
            })
    }

    /// The selected rank's directory (absolute offsets into the one synthetic
    /// image). Rank 0 is [`Payload2::directory`]; every other rank has its own
    /// allocations, executables and graph rows.
    pub fn directory_for_rank(&self, rank: u32) -> Result<Directory> {
        Ok(self.rank_view(rank)?.directory.clone())
    }

    pub(super) fn rank_set_error(&self, detail: impl std::fmt::Display) -> Error {
        let ranks = self
            .committed_rank_count()
            .max(self.rank_views.len())
            .max(2);
        Error::Execution(format!("tensor-parallel package ({ranks} ranks): {detail}"))
    }

    /// Validate the complete ordered committed rank set of the selected
    /// deployment without verifying signatures or reading payload bytes.
    ///
    /// This is the structural half of authentication: a caller that already
    /// verified signatures can use it, and the read-only `inspect` path uses it
    /// to refuse an incoherent envelope before printing a manifest view. It
    /// checks the world-size declarations (`tensor_parallel` and
    /// `cluster.world`), ordered deployment rank commitments, ordered signed
    /// rank bodies, parsed rank bodies, rank ids and parent deployment ids.
    /// Duplicate/missing/extra/reordered ranks and a second signed deployment
    /// fail closed.
    pub fn validate_rank_set(&self) -> Result<()> {
        let committed = self.committed_rank_count();
        if committed == 0 {
            return Err(Error::Manifest("package has no rank record".into()));
        }
        let deployment = self
            .signed_deployments
            .first()
            .ok_or_else(|| Error::Manifest("payload envelope signs no deployment".into()))?;
        let world = deployment.rank_commitments.len();
        if world == 0 {
            return Err(self.rank_set_error("the selected deployment commits no rank"));
        }
        if committed != world {
            return Err(self.rank_set_error(format!(
                "the envelope commits {committed} signed rank(s) across {} deployment(s), but \
                 the selected deployment commits {world}",
                self.signed_deployments.len()
            )));
        }
        if world > 1 && (self.signed_deployments.len() != 1 || self.package_commitments.len() != 1)
        {
            return Err(self.rank_set_error(format!(
                "a rank set is one prepared deployment, but the envelope signs {} \
                 deployment(s); refusing to select one deployment's ranks as the whole world",
                self.signed_deployments.len()
            )));
        }
        let mut seen = BTreeSet::new();
        for (position, commitment) in deployment.rank_commitments.iter().enumerate() {
            if commitment.rank as usize != position {
                return Err(self.rank_set_error(format!(
                    "rank commitment {position} declares rank {}; the ordered set must be \
                     0..{world}",
                    commitment.rank
                )));
            }
            if !seen.insert(commitment.rank) {
                return Err(self.rank_set_error(format!(
                    "rank commitment {} occurs more than once",
                    commitment.rank
                )));
            }
        }
        let signed: Vec<&SignedRank> = self
            .signed_ranks
            .iter()
            .filter(|rank| rank.deployment == deployment.index)
            .collect();
        if signed.len() != world {
            return Err(self.rank_set_error(format!(
                "the deployment commits {world} rank(s) but the envelope signs {}",
                signed.len()
            )));
        }
        for (position, rank) in signed.iter().enumerate() {
            if rank.rank as usize != position {
                return Err(self.rank_set_error(format!(
                    "signed rank body {position} declares rank {}; signed bodies must be in \
                     rank order",
                    rank.rank
                )));
            }
            if rank.body.is_empty() {
                return Err(self
                    .rank_set_error(format!("signed rank body for rank {} is empty", rank.rank)));
            }
        }
        if self.rank_views.len() != world {
            return Err(self.rank_set_error(format!(
                "the deployment commits {world} rank(s) but {} rank view(s) were planned",
                self.rank_views.len()
            )));
        }
        for (position, view) in self.rank_views.iter().enumerate() {
            if view.rank as usize != position {
                return Err(self.rank_set_error(format!(
                    "rank view {position} declares rank {}; the planned set must be 0..{world}",
                    view.rank
                )));
            }
            if view.deployment_id != self.deployment_id {
                return Err(self.rank_set_error(format!(
                    "rank {} names deployment {:?}; its selected parent is {:?}",
                    view.rank, view.deployment_id, self.deployment_id
                )));
            }
        }
        let tensor_parallel = self.tensor_parallel as usize;
        if world > 1 {
            if tensor_parallel != world {
                return Err(self.rank_set_error(format!(
                    "the deployment declares tensor_parallel {tensor_parallel} but commits \
                     {world} ranks"
                )));
            }
            match self.cluster_world {
                Some(declared) if declared as usize == world => {}
                Some(declared) => {
                    return Err(self.rank_set_error(format!(
                        "the signed cluster declares world {declared} but the deployment commits \
                         {world} ranks"
                    )))
                }
                // A single-host tensor-parallel deployment need not carry a
                // cluster block: the signed tensor_parallel width and the
                // ordered rank commitments already prove its world size. A
                // present cluster block is always checked above.
                None => {}
            }
        } else {
            if tensor_parallel > 1 {
                return Err(self.rank_set_error(format!(
                    "the deployment declares tensor_parallel {tensor_parallel} but commits one rank"
                )));
            }
            if let Some(declared) = self.cluster_world {
                if declared != 1 {
                    return Err(self.rank_set_error(format!(
                        "the signed cluster declares world {declared} but the deployment commits \
                         one rank"
                    )));
                }
            }
        }
        Ok(())
    }

    /// Refuse a package that commits more than one signed rank.
    ///
    /// Content-id v1 commits only the selected deployment's rank-0 graphs,
    /// cubins, assets and capacities. A rank committed by any deployment other
    /// than the selected deployment's rank 0 therefore has content outside the
    /// digest, and reporting MATCH/VERIFIED over the whole package would
    /// overclaim what was authenticated. Until a rank-scoped digest is designed,
    /// every content-id and authentication consumer fails closed on this
    /// boundary **before** reading payload bytes or writing the synthetic
    /// image. Authenticated consumers call it after signature and parent
    /// commitment verification (`Payload2::authenticate`) so a malformed body keeps its
    /// named signature/commitment error; the read-only `inspect` path without
    /// a publisher calls it directly because it performs no signature check.
    pub fn refuse_multi_rank(&self) -> Result<()> {
        let ranks = self.committed_rank_count();
        if ranks == 0 {
            return Err(Error::Manifest("package has no rank record".into()));
        }
        if ranks > 1 {
            return Err(Error::Execution(format!(
                "tensor-parallel package ({ranks} ranks); content-id v1 commits only rank 0, so ember refuses before materializing a synthetic image rather than reporting a package-wide MATCH/VERIFIED"
            )));
        }
        Ok(())
    }

    /// The declared rank-local Engram shard spans from the signed catalog.
    ///
    /// This is plan evidence only: it reads no payload byte, checks no
    /// signature and never authenticates a shard. A multi-rank package still
    /// refuses authentication; its selected-rank plan and its declared shard
    /// geometry can be inspected without turning that into a verdict.
    pub fn engram_shard_spans(&self) -> Vec<Payload2EngramShard> {
        let Some(wire) = self.engram_wire.as_ref() else {
            return Vec::new();
        };
        let mut spans = Vec::new();
        for table in &wire.tables {
            for shard in &table.shards {
                spans.push(Payload2EngramShard {
                    layer: table.layer,
                    rank: shard.rank,
                    first_row: shard.first_row,
                    rows: shard.rows,
                });
            }
        }
        spans
    }

    /// Validate the signed Engram catalog geometry and bindings without
    /// authenticating the package.
    ///
    /// This is the non-authenticating plan path for rank-local shard evidence:
    /// it performs no Ed25519 check, reads no stored payload byte and
    /// materializes nothing. Success means the declared table/shard/buffer
    /// geometry is coherent; it is **not** an authentication or content-id
    /// verdict. [`Payload2::authenticate`] remains the only gate that hashes
    /// and publishes the selected rank's planes.
    pub fn validate_engram_geometry(&self) -> Result<()> {
        super::validation::validate_engram(self)?;
        for view in self.rank_views.iter().skip(1) {
            super::validation::validate_engram_for_view(self, view)?;
        }
        Ok(())
    }
}
