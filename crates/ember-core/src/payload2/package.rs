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
        let mut env_f1: Option<crate::pb::Field<'_>> = None;
        let mut env_f2: Option<crate::pb::Field<'_>> = None;
        let mut env_f3: Option<crate::pb::Field<'_>> = None;
        let mut env_f4: Option<crate::pb::Field<'_>> = None;
        let mut env_f5: Option<crate::pb::Field<'_>> = None;
        for field in crate::pb::iter_fields(&manifest_raw) {
            let field = field?;
            match field.num {
                1 if env_f1.is_none() => env_f1 = Some(field),
                2 if env_f2.is_none() => env_f2 = Some(field),
                3 if env_f3.is_none() => env_f3 = Some(field),
                4 if env_f4.is_none() => env_f4 = Some(field),
                5 if env_f5.is_none() => env_f5 = Some(field),
                _ => {}
            }
        }
        let envelope_version = env_f1.and_then(|f| f.as_u64()).unwrap_or(0);
        if envelope_version != u64::from(FORMAT_VERSION) {
            return Err(Error::Unsupported {
                feature: "payload-format",
                detail: format!(
                    "unsupported payload package format version {envelope_version}; \
                     this runtime requires {FORMAT_VERSION}"
                ),
            });
        }
        let package_id = fixed_digest(
            env_f2.and_then(|f| f.as_bytes()).unwrap_or(&[]),
            "package id",
        )?;
        let signer = fixed_digest(
            env_f3.and_then(|f| f.as_bytes()).unwrap_or(&[]),
            "signer fingerprint",
        )?;
        let package_body = env_f4
            .and_then(|f| f.as_bytes())
            .ok_or_else(|| Error::Manifest("payload envelope carries no package body".into()))?;
        let package_signature = env_f5.and_then(|f| f.as_bytes()).unwrap_or(&[]).to_vec();
        let body = Msg::new(package_body);
        let mut body_f1: Option<crate::pb::Field<'_>> = None;
        let mut body_f3: Option<crate::pb::Field<'_>> = None;
        let mut body_f4: Option<crate::pb::Field<'_>> = None;
        let mut body_f5: Option<crate::pb::Field<'_>> = None;
        let mut body_f6: Option<crate::pb::Field<'_>> = None;
        let mut body_f7: Option<crate::pb::Field<'_>> = None;
        let mut body_desc_raws: Vec<&[u8]> = Vec::new();
        let mut body_asset_raws: Vec<&[u8]> = Vec::new();
        let mut body_commit_raws: Vec<&[u8]> = Vec::new();
        for field in crate::pb::iter_fields(package_body) {
            let field = field?;
            match field.num {
                1 if body_f1.is_none() => body_f1 = Some(field),
                3 if body_f3.is_none() => body_f3 = Some(field),
                4 if body_f4.is_none() => body_f4 = Some(field),
                5 if body_f5.is_none() => body_f5 = Some(field),
                6 if body_f6.is_none() => body_f6 = Some(field),
                7 if body_f7.is_none() => body_f7 = Some(field),
                8 => {
                    if let Some(b) = field.as_bytes() {
                        body_desc_raws.push(b);
                    }
                }
                9 => {
                    if let Some(b) = field.as_bytes() {
                        body_asset_raws.push(b);
                    }
                }
                10 => {
                    if let Some(b) = field.as_bytes() {
                        body_commit_raws.push(b);
                    }
                }
                _ => {}
            }
        }
        let body_format_version = body_f1.and_then(|f| f.as_u64());
        let body_model_identity = body_f3.and_then(|f| f.as_bytes());
        let body_hardware_identity = body_f4.and_then(|f| f.as_bytes());
        let body_publisher = body_f5.and_then(|f| f.as_bytes());
        let body_frontend = body_f6.and_then(|f| f.as_bytes());
        let body_sampling = body_f7.and_then(|f| f.as_bytes());
        let mut package_commitments = Vec::with_capacity(body_commit_raws.len());
        for raw_c in body_commit_raws {
            let commitment = Msg::new(raw_c);
            package_commitments.push(BodyCommitment {
                deployment_id: commitment.str_or(1, "")?,
                digest: fixed_digest(
                    commitment.bytes(2)?.unwrap_or(&[]),
                    "deployment body digest",
                )?,
            });
        }
        let raw_format_version = body_format_version.unwrap_or(0);
        if raw_format_version != u64::from(FORMAT_VERSION) {
            return Err(Error::Unsupported {
                feature: "payload-format",
                detail: format!(
                    "unsupported package body format version {raw_format_version}; \
                     this runtime requires {FORMAT_VERSION}"
                ),
            });
        }
        let format_version = FORMAT_VERSION;
        let model_identity = body_model_identity
            .map(|b| String::from_utf8_lossy(b).into_owned())
            .unwrap_or_default();
        let hardware_identity = body_hardware_identity
            .map(|b| String::from_utf8_lossy(b).into_owned())
            .unwrap_or_default();
        let publisher = Msg::new(body_publisher.unwrap_or(&[]));
        let namespace = publisher.str_or(1, "")?;
        let official_source = publisher.str_or(2, "")?;
        let development = publisher.u64_or(3, 0)? != 0;
        // The declaration is inside the signed package body. Parse it before
        // any payload byte is read; `authenticate` validates and recomputes it
        // before materialization. A malformed or duplicate declaration fails
        // here, not after an executable has been mapped.
        let content = read_content_identity(&body)?;
        let frontend = body_frontend.map(Msg::new);
        let sampling_msg = body_sampling.map(Msg::new);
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

        type DescriptorEntry = ([u8; 32], u64);
        let mut descriptors: BTreeMap<Vec<u8>, u64> = BTreeMap::new();
        let mut package_descriptors: Vec<DescriptorEntry> =
            Vec::with_capacity(body_desc_raws.len());
        for raw_d in body_desc_raws {
            let (id, nbytes) = parse_descriptor_raw(raw_d)?;
            add_parsed_descriptor(&mut descriptors, &id, nbytes)?;
            package_descriptors.push((id, nbytes));
        }

        // ---- deployments and ranks ------------------------------------
        let (mut deployments, signed_ranks) = signed_bodies::read(envelope, layout, primary)?;

        let mut parsed_deployments = Vec::with_capacity(deployments.len());
        let mut global_resource_ids: FastSet<u64> = fast_set_with_capacity(4096);
        let mut first_deployment_descriptors: Vec<DescriptorEntry> = Vec::new();
        let mut parsed_rank_descriptors: Vec<Option<Vec<DescriptorEntry>>> =
            vec![None; signed_ranks.len()];
        for (dep_pos, deployment) in deployments.iter_mut().enumerate() {
            let index = deployment.index;
            let mut dep_f1: Option<crate::pb::Field<'_>> = None;
            let mut architecture_raw: Vec<u64> = Vec::new();
            let mut dep_f3: Option<crate::pb::Field<'_>> = None;
            let mut dep_f4: Option<crate::pb::Field<'_>> = None;
            let mut dep_f5: Option<crate::pb::Field<'_>> = None;
            let mut dep_f6: Option<crate::pb::Field<'_>> = None;
            let mut dep_f7: Option<crate::pb::Field<'_>> = None;
            let mut dep_desc_raws: Vec<&[u8]> = Vec::new();
            let mut dep_rank_commit_raws: Vec<&[u8]> = Vec::new();
            let mut dep_f10: Option<crate::pb::Field<'_>> = None;
            for field in crate::pb::iter_fields(&deployment.body) {
                let field = field?;
                match field.num {
                    1 if dep_f1.is_none() => dep_f1 = Some(field),
                    2 => match field.value {
                        crate::pb::Val::Bytes(b) => {
                            let mut pos = 0usize;
                            while pos < b.len() {
                                architecture_raw.push(crate::pb::read_varint(b, &mut pos)?);
                            }
                        }
                        crate::pb::Val::Varint(v) => architecture_raw.push(v),
                        _ => {}
                    },
                    3 if dep_f3.is_none() => dep_f3 = Some(field),
                    4 if dep_f4.is_none() => dep_f4 = Some(field),
                    5 if dep_f5.is_none() => dep_f5 = Some(field),
                    6 if dep_f6.is_none() => dep_f6 = Some(field),
                    7 if dep_f7.is_none() => dep_f7 = Some(field),
                    8 => {
                        if let Some(b) = field.as_bytes() {
                            dep_desc_raws.push(b);
                        }
                    }
                    9 => {
                        if let Some(b) = field.as_bytes() {
                            dep_rank_commit_raws.push(b);
                        }
                    }
                    10 if dep_f10.is_none() => dep_f10 = Some(field),
                    _ => {}
                }
            }
            let dep_id_bytes = dep_f1.and_then(|f| f.as_bytes());
            let architecture = architecture_raw
                .into_iter()
                .map(|value| {
                    i32::try_from(value).map_err(|_| {
                        let deployment_id = dep_id_bytes
                            .map(|b| String::from_utf8_lossy(b).into_owned())
                            .unwrap_or_default();
                        Error::Manifest(format!(
                            "deployment {deployment_id:?} architecture entry {value} is wider than i32"
                        ))
                    })
                })
                .collect::<Result<Vec<i32>>>()?;
            let dep_tp_raw = dep_f3.and_then(|f| f.as_u64());
            let dep_serving_bytes = dep_f4.and_then(|f| f.as_bytes());
            let dep_cluster_bytes = dep_f5.and_then(|f| f.as_bytes());
            let dep_rebuild_bytes = dep_f6.and_then(|f| f.as_bytes());
            let dep_engram_bytes = dep_f7.and_then(|f| f.as_bytes());
            let dep_prep_bytes = dep_f10.and_then(|f| f.as_bytes());
            let deployment_id = dep_id_bytes
                .map(|b| String::from_utf8_lossy(b).into_owned())
                .unwrap_or_default();
            let tensor_parallel =
                checked_u32(dep_tp_raw.unwrap_or(0), "deployment tensor_parallel")?;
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
            let cluster_world = match dep_cluster_bytes {
                Some(raw_c) => {
                    let world = Msg::new(raw_c).u64_or(1, 0)?;
                    if world == 0 {
                        return Err(Error::Manifest(format!(
                            "deployment {deployment_id:?} declares a zero world size"
                        )));
                    }
                    Some(checked_u32(world, "deployment cluster world")?)
                }
                None => None,
            };
            let serving = dep_serving_bytes
                .ok_or_else(|| Error::Manifest("deployment has no serving contract".into()))?;
            let info = parse_serving(serving)?;
            for raw_r in dep_desc_raws {
                let (id, nbytes) = parse_descriptor_raw(raw_r)?;
                add_parsed_descriptor(&mut descriptors, &id, nbytes)?;
                if dep_pos == 0 {
                    first_deployment_descriptors.push((id, nbytes));
                }
            }
            deployment
                .rank_commitments
                .reserve(dep_rank_commit_raws.len());
            for raw_c in dep_rank_commit_raws {
                let commitment = Msg::new(raw_c);
                deployment.rank_commitments.push(RankCommitment {
                    rank: checked_u32(commitment.u64_or(1, 0)?, "rank commitment rank")?,
                    digest: fixed_digest(commitment.bytes(2)?.unwrap_or(&[]), "rank body digest")?,
                });
            }
            let matching_ranks: Vec<(usize, &SignedRank)> = signed_ranks
                .iter()
                .enumerate()
                .filter(|(_, signed)| signed.deployment == index)
                .collect();
            let workers = std::thread::available_parallelism()
                .map(std::num::NonZeroUsize::get)
                .unwrap_or(1)
                .clamp(1, 8)
                .min(matching_ranks.len());
            let parsed_rank_results: Vec<Result<ParsedRank>> = if workers > 1 {
                let chunk = matching_ranks.len().div_ceil(workers);
                let chunk_count = matching_ranks.chunks(chunk).len();
                std::thread::scope(|scope| {
                    let mut handles = Vec::with_capacity(chunk_count);
                    let mut chunks: Vec<Option<Vec<Result<ParsedRank>>>> =
                        (0..chunk_count).map(|_| None).collect();
                    for (worker, slice) in matching_ranks.chunks(chunk).enumerate() {
                        let slice_len = slice.len();
                        match std::thread::Builder::new().spawn_scoped(scope, move || {
                            slice
                                .iter()
                                .map(|(_, signed)| parse_rank_with_descriptors(&signed.body))
                                .collect::<Vec<_>>()
                        }) {
                            Ok(handle) => handles.push((worker, slice_len, handle)),
                            Err(_) => {
                                chunks[worker] = Some(
                                    slice
                                        .iter()
                                        .map(|(_, signed)| {
                                            parse_rank_with_descriptors(&signed.body)
                                        })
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
                    .map(|(_, signed)| parse_rank_with_descriptors(&signed.body))
                    .collect()
            };
            let mut ranks = Vec::with_capacity(matching_ranks.len());
            for ((signed_idx, signed), parsed) in
                matching_ranks.into_iter().zip(parsed_rank_results)
            {
                let rank = signed.rank;
                let parsed = parsed?;
                let body = parsed.rank;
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
                for &(id, nbytes) in &parsed.descriptors {
                    add_parsed_descriptor(&mut descriptors, &id, nbytes)?;
                }
                if let Some(err) = parsed.descriptor_error {
                    return Err(err);
                }
                parsed_rank_descriptors[signed_idx] = Some(parsed.descriptors);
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
            if let Some((tp, source)) = crate::preparation::declared_tensor_parallel(
                dep_rebuild_bytes.map(Msg::new),
                dep_prep_bytes.map(Msg::new),
            )? {
                if tp != ranks.len() {
                    return Err(Error::Manifest(format!(
                        "deployment {deployment_id:?}: the {} declares tensor parallel {tp} \
                         but the deployment signs {} rank(s)",
                        source.manifest(),
                        ranks.len()
                    )));
                }
            }
            let parallelism = crate::preparation::declared_parallelism(
                dep_prep_bytes.map(Msg::new),
                ranks.len(),
            )?;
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
            let engram = match dep_engram_bytes {
                Some(raw) => Some(parse_engram(raw)?),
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
                parallelism,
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
        let deployment_count = parsed_deployments.len();
        let mut selected = parsed_deployments.swap_remove(0);
        let rank0_pos = selected
            .ranks
            .iter()
            .position(|r| r.rank == 0)
            .ok_or_else(|| Error::Manifest("deployment signs no rank 0".into()))?;
        let rank_ids: Vec<u32> = selected.ranks.iter().map(|r| r.rank).collect();
        let world = selected.ranks.len().max(1);
        let mut other_rank_bodies = std::mem::take(&mut selected.ranks);
        let rank0_body = other_rank_bodies.remove(rank0_pos);
        let (execution_abi, completion_token_capacity, execution_max_active) = {
            let selected_execution = rank0_body
                .execution
                .as_ref()
                .ok_or_else(|| Error::Manifest("rank 0 has no execution block".into()))?;
            (
                selected_execution.abi_version,
                selected_execution.completion_token_capacity,
                selected_execution.max_active,
            )
        };
        let signed_rank_count = signed_ranks.len();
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
        for &(id, nbytes) in &package_descriptors {
            add_parsed_descriptor(&mut selected_descriptors, &id, nbytes)?;
        }
        for &(id, nbytes) in &first_deployment_descriptors {
            add_parsed_descriptor(&mut selected_descriptors, &id, nbytes)?;
        }
        for (signed_idx, signed) in signed_ranks.iter().enumerate() {
            if signed.deployment != 0 || signed.rank != 0 {
                continue;
            }
            if let Some(descs) = parsed_rank_descriptors[signed_idx].as_deref() {
                for &(id, nbytes) in descs {
                    add_parsed_descriptor(&mut selected_descriptors, &id, nbytes)?;
                }
            } else {
                for d in Msg::new(&signed.body).msgs(7)? {
                    add_descriptor(&mut selected_descriptors, d.0)?;
                }
            }
        }
        // Engram partitions are owned by individual ranks of the selected
        // deployment. Their descriptors are signed by those rank bodies, so
        // validate every shard against the package + selected-deployment +
        // every-selected-rank catalog, while payload reads stay in the
        // selected-rank scope above.
        let mut engram_descriptors = selected_descriptors.clone();
        for (signed_idx, signed) in signed_ranks.iter().enumerate() {
            if signed.deployment != 0 {
                continue;
            }
            if let Some(descs) = parsed_rank_descriptors[signed_idx].as_deref() {
                for &(id, nbytes) in descs {
                    add_parsed_descriptor(&mut engram_descriptors, &id, nbytes)?;
                }
            } else {
                for d in Msg::new(&signed.body).msgs(7)? {
                    add_descriptor(&mut engram_descriptors, d.0)?;
                }
            }
        }
        let selected_derivations = match read_tensor(layout, primary, DERIVATIONS)? {
            Some(raw) => Some(parse_derivations(&raw)?),
            None => None,
        };
        let synthetic = temp_payload()?.0;
        let selected_ref = &selected;
        let descriptors_ref = &descriptors;
        let selected_descriptors_ref = &selected_descriptors;
        let parsed_rank_descriptors_ref = &parsed_rank_descriptors;
        let signed_ranks_ref = &signed_ranks;

        let body_asset_raws_ref = &body_asset_raws;

        type RankZeroPlan = (
            Directory,
            Vec<FileRow>,
            Vec<MaterializeStep>,
            u64,
            Vec<Asset>,
            Vec<AssetPlan>,
            Payload2RankView,
            Rank,
        );
        let plan_rank0 = |rank_owned: Rank| -> Result<RankZeroPlan> {
            let (
                directory,
                files,
                steps,
                offset,
                assets,
                asset_plans,
                engram,
                meta,
                storage_extents,
            ) = {
                let rank = &rank_owned;
                let execution = rank.execution.as_ref().expect("gated above");
                let total_globals: usize = rank.modules.iter().map(|m| m.globals.len()).sum();
                let mut files = Vec::with_capacity(
                    rank.allocations.len()
                        + rank.resources.len()
                        + body_asset_raws_ref.len()
                        + total_globals,
                );
                let mut steps = Vec::with_capacity(
                    rank.initializers.len()
                        + rank.resources.len()
                        + body_asset_raws_ref.len()
                        + total_globals,
                );
                let mut offset = 0u64;

                let mut alloc_index_by_name: FastMap<&str, usize> =
                    fast_map_with_capacity(rank.allocations.len());
                for (index, allocation) in rank.allocations.iter().enumerate() {
                    if alloc_index_by_name
                        .insert(allocation.name.as_str(), index)
                        .is_some()
                    {
                        return Err(Error::Manifest(format!(
                            "duplicate allocation name {:?}",
                            allocation.name
                        )));
                    }
                }
                let mut inits_by_alloc: Vec<Vec<&Initializer>> =
                    vec![Vec::new(); rank.allocations.len()];
                for init in &rank.initializers {
                    let Some(&alloc_idx) = alloc_index_by_name.get(init.allocation.as_str()) else {
                        return Err(Error::Manifest(format!(
                            "initializer names allocation {:?} which the rank does not declare",
                            init.allocation
                        )));
                    };
                    inits_by_alloc[alloc_idx].push(init);
                }
                let mut extents_by_alloc: Vec<Vec<Extent>> =
                    vec![Vec::new(); rank.allocations.len()];
                let mut storage_by_alloc: Vec<String> = vec![String::new(); rank.allocations.len()];
                let mut storage_extents: Vec<RankStorageExtent> = Vec::with_capacity(
                    rank.initializers.len() + rank.resources.len() + total_globals,
                );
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
                            sorted_inits.sort_by_key(|i| i.destination_offset);
                        }
                        &sorted_inits
                    } else {
                        raw_own.as_slice()
                    };
                    let mut extents_here = Vec::with_capacity(own.len());
                    let mut end = 0u64;
                    let name = fmt_rank_alloc_file(world, rank.rank, index, &allocation.name);
                    let init_source = fmt_prefixed_str("initializer:", &allocation.name);
                    let start = offset;
                    let limit = allocation.nbytes;
                    for &init in own {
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
                        let init_end =
                            init.destination_offset.checked_add(len).ok_or_else(|| {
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
                        storage_extents.push(RankStorageExtent {
                            name: fmt_rank_alloc_extent(
                                world,
                                rank.rank,
                                index,
                                &allocation.name,
                                init.destination_offset,
                            ),
                            bytes: len,
                            source: init_source.clone(),
                        });
                        end = init_end;
                    }
                    let size = offset - start;
                    files.push(FileRow {
                        name: name.clone(),
                        offset: start,
                        size,
                    });
                    extents_by_alloc[index] = extents_here;
                    storage_by_alloc[index] = name;
                }

                // Every executable resource's synthetic file range. Its bytes are
                // decompressed and chunk-authenticated before this range is written.
                let mut resource_files: Vec<String> = Vec::with_capacity(rank.resources.len());
                for (index, resource) in rank.resources.iter().enumerate() {
                    let name = fmt_rank_resource_file(1, 0, index, resource.resource_id);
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
                    let ext_name = if world > 1 {
                        fmt_rank_resource_file(world, rank.rank, index, resource.resource_id)
                    } else {
                        name.clone()
                    };
                    storage_extents.push(RankStorageExtent {
                        name: ext_name,
                        bytes: resource.decoded_nbytes,
                        source: fmt_prefixed_u64("resource:", resource.resource_id),
                    });
                    resource_files.push(name);
                }

                // Frontend assets: planned from their signed uses, digest-checked when
                // the payload is authenticated.
                let mut assets = Vec::with_capacity(body_asset_raws_ref.len());
                let mut asset_plans = Vec::with_capacity(body_asset_raws_ref.len());
                for (index, raw_asset) in body_asset_raws_ref.iter().enumerate() {
                    let asset = Msg::new(raw_asset);
                    let name = asset.str_or(1, "")?;
                    if name.is_empty() {
                        return Err(Error::Manifest("frontend asset has an empty name".into()));
                    }
                    let use_msg = asset.msg(2)?.ok_or_else(|| {
                        Error::Manifest(format!("asset {name} has no payload use"))
                    })?;
                    let source = parse_use(Message::decode(use_msg.0, &S_PAYLOAD_USE)?)?;
                    if source.role != 6 {
                        return Err(Error::Manifest(format!(
                        "frontend asset {name} uses payload role {}; frontend assets use role 6",
                        source.role
                    )));
                    }
                    let described = descriptors_ref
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
                let mut global_file_names: Vec<String> = Vec::with_capacity(total_globals);
                for (module_index, module) in rank.modules.iter().enumerate() {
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
                        let name = fmt_rank_global_file(
                            world,
                            rank.rank,
                            module_index,
                            global_index,
                            &global.symbol,
                        );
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
                        storage_extents.push(RankStorageExtent {
                            name: name.clone(),
                            bytes: global.nbytes,
                            source: fmt_global_source(&module.name, &global.symbol),
                        });
                        global_file_names.push(name);
                    }
                }

                // Offloaded n-gram tables: plan the selected rank's planes exactly as
                // the signed `Engram` catalog names them. The slices are re-hashed by
                // authentication before this range is published.
                let engram = match selected_ref.engram.as_ref() {
                    Some(engram) => Some(plan_engram(
                        engram,
                        rank.rank,
                        world,
                        rank.execution.as_ref(),
                        &mut files,
                        &mut steps,
                        &mut offset,
                    )?),
                    None => None,
                };

                // ---- Directory ------------------------------------------------
                let mut devices = Vec::with_capacity(rank.allocations.len());
                for (index, allocation) in rank.allocations.iter().enumerate() {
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
                        storage: std::mem::take(&mut storage_by_alloc[index]),
                        extents: std::mem::take(&mut extents_by_alloc[index]),
                        va: allocation.address.unwrap_or(0),
                        memory: allocation.memory,
                        relocations: allocation.relocations.len(),
                    });
                }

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
                            "module {} names resource {} but the rank has {}",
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

                let mut graphs = Vec::with_capacity(rank.graphs.len());
                for graph in &rank.graphs {
                    let res_idx = graph.resource as usize;
                    if res_idx >= resource_files.len() {
                        return Err(Error::Manifest(format!(
                            "graph {} names resource {} but the rank has {}",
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
                for a in &selected_ref.architecture {
                    magic.extend_from_slice(&a.to_le_bytes());
                }

                let directory = Directory {
                    magic,
                    reservations: rank.reservations.clone(),
                    scheduler: Some(scheduler),
                    // Carry the signed `RankBody.context` (field 3) through to the
                    // loader so context flags, cache config, and `CU_LIMIT_*`
                    // entries (including `CU_LIMIT_STACK_SIZE` for automatic ELF64
                    // stack sizing) match the official runtime.
                    context: rank.context.clone(),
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

                let mut alloc_extents: Vec<u64> = Vec::with_capacity(rank.allocations.len());
                for allocation in &rank.allocations {
                    alloc_extents.push(allocation_extent(allocation)?);
                }
                let meta = plan_rank_view_metadata(
                    rank,
                    selected_ref,
                    &alloc_index_by_name,
                    &alloc_extents,
                    &inits_by_alloc,
                    selected_ref.engram.as_ref(),
                    engram.as_ref(),
                    &mut storage_extents,
                )?;
                (
                    directory,
                    files,
                    steps,
                    offset,
                    assets,
                    asset_plans,
                    engram,
                    meta,
                    storage_extents,
                )
            };
            let rank0_scope = StepScope::Rank(rank_owned.rank);
            let build_rank0_steps = |steps_ref: &[MaterializeStep], asset_len: usize| {
                let mut out = Vec::with_capacity(steps_ref.len().saturating_sub(asset_len));
                for step in steps_ref {
                    if step.scope == rank0_scope {
                        out.push(step.clone());
                    }
                }
                out
            };
            let (selected_rank_body, view_directory, rank0_steps) =
                if rank_owned.modules.len() >= 256 {
                    std::thread::scope(|scope| {
                        let rank_ref = &rank_owned;
                        let dir_ref = &directory;
                        let steps_ref = steps.as_slice();
                        let asset_len = asset_plans.len();
                        let rank_handle = std::thread::Builder::new()
                            .spawn_scoped(scope, move || rank_ref.clone())
                            .ok();
                        let steps_handle = std::thread::Builder::new()
                            .spawn_scoped(scope, move || build_rank0_steps(steps_ref, asset_len))
                            .ok();
                        let dir_clone = dir_ref.clone();
                        let rank_clone = match rank_handle {
                            Some(h) => h.join().unwrap_or_else(|_| rank_owned.clone()),
                            None => rank_owned.clone(),
                        };
                        let r0_steps = match steps_handle {
                            Some(h) => h
                                .join()
                                .unwrap_or_else(|_| build_rank0_steps(&steps, asset_plans.len())),
                            None => build_rank0_steps(&steps, asset_plans.len()),
                        };
                        (rank_clone, dir_clone, r0_steps)
                    })
                } else {
                    (
                        rank_owned.clone(),
                        directory.clone(),
                        build_rank0_steps(&steps, asset_plans.len()),
                    )
                };
            let rank0_view = Payload2RankView {
                rank: rank_owned.rank,
                deployment_id: rank_owned.deployment_id.clone(),
                body_sha256: rank_owned.body_sha256,
                directory: view_directory,
                engram,
                tensors: meta.tensors,
                graphs: meta.graphs,
                speculation: meta.speculation,
                ple: meta.ple,
                allocations: meta.allocations,
                reservations: meta.reservations,
                storage_extents,
                descriptors: selected_descriptors_ref.clone(),
                steps: rank0_steps,
                body: rank_owned,
            };
            Ok((
                directory,
                files,
                steps,
                offset,
                assets,
                asset_plans,
                rank0_view,
                selected_rank_body,
            ))
        };

        // Rank 0 keeps the historical layout above. Every other signed rank of
        // the selected deployment gets its own planned view, appended to the
        // same authenticated synthetic image. Because ranks 1..W-1 plan into
        // zero-based local offsets and rebase onto rank 0's end offset after
        // join, all ranks plan concurrently inside one scoped pass while
        // preserving exact rank-0-first error precedence.
        type OtherRank = (Rank, Option<usize>);
        let other_ranks: Vec<OtherRank> = other_rank_bodies
            .into_iter()
            .map(|other| {
                let signed_idx = signed_ranks_ref
                    .iter()
                    .enumerate()
                    .find(|(_, signed)| signed.deployment == 0 && signed.rank == other.rank)
                    .map(|(idx, _)| idx);
                (other, signed_idx)
            })
            .collect();
        let other_rank_count = other_ranks.len();
        let max_threads = std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1)
            .clamp(1, 8);
        let (
            mut directory,
            files,
            steps,
            offset,
            assets,
            asset_plans,
            mut rank_views,
            selected_rank_body,
        ) = if !other_ranks.is_empty() && max_threads > 1 {
            type PlannedRank = Result<(Payload2RankView, Vec<FileRow>, Vec<MaterializeStep>, u64)>;
            let other_workers = (max_threads - 1).min(other_rank_count);
            let chunk_size = other_rank_count.div_ceil(other_workers);
            let mut work_chunks: Vec<(usize, Mutex<Option<Vec<OtherRank>>>)> =
                Vec::with_capacity(other_workers);
            let mut iter = other_ranks.into_iter();
            loop {
                let batch: Vec<OtherRank> = iter.by_ref().take(chunk_size).collect();
                if batch.is_empty() {
                    break;
                }
                work_chunks.push((batch.len(), Mutex::new(Some(batch))));
            }
            let chunk_count = work_chunks.len();
            let plan_one = |(other, signed_idx): OtherRank| -> PlannedRank {
                let signed_idx = signed_idx.ok_or_else(|| {
                    Error::Manifest(format!(
                        "rank {} has no signed body in deployment 0",
                        other.rank
                    ))
                })?;
                let mut rank_descriptors = descriptors_ref.clone();
                if parsed_rank_descriptors_ref[signed_idx].is_none() {
                    for d in Msg::new(&signed_ranks_ref[signed_idx].body).msgs(7)? {
                        add_descriptor(&mut rank_descriptors, d.0)?;
                    }
                }
                let mut local_files = Vec::new();
                let mut local_offset = 0u64;
                let view = plan_rank_view(
                    other,
                    selected_ref,
                    world,
                    rank_descriptors,
                    selected_ref.engram.as_ref(),
                    state_rows,
                    &mut local_files,
                    &mut local_offset,
                )?;
                // Clone this rank's steps on its worker thread in parallel with
                // rank 0's planning instead of cloning serially on the main thread.
                let local_steps = view.steps.clone();
                Ok((view, local_files, local_steps, local_offset))
            };
            let work_chunks_ref = &work_chunks;
            let (rank0_res, planned): (Result<RankZeroPlan>, Vec<PlannedRank>) =
                std::thread::scope(|scope| {
                    let mut handles = Vec::with_capacity(chunk_count);
                    let mut inline_workers: Vec<usize> = Vec::new();
                    let mut chunks: Vec<Option<Vec<PlannedRank>>> =
                        (0..chunk_count).map(|_| None).collect();
                    for (worker, (batch_len, batch_slot)) in work_chunks_ref.iter().enumerate() {
                        match std::thread::Builder::new().spawn_scoped(scope, move || {
                            let batch = batch_slot
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .take()
                                .unwrap_or_default();
                            batch.into_iter().map(plan_one).collect::<Vec<_>>()
                        }) {
                            Ok(handle) => handles.push((worker, *batch_len, handle)),
                            Err(_) => inline_workers.push(worker),
                        }
                    }
                    let rank0_res = plan_rank0(rank0_body);
                    for worker in inline_workers {
                        let batch = work_chunks_ref[worker]
                            .1
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .take()
                            .unwrap_or_default();
                        chunks[worker] = Some(batch.into_iter().map(plan_one).collect::<Vec<_>>());
                    }
                    for (worker, batch_len, handle) in handles {
                        let res = handle.join().unwrap_or_else(|_| {
                            (0..batch_len)
                                .map(|_| {
                                    Err(Error::Manifest("rank planning worker panicked".into()))
                                })
                                .collect()
                        });
                        chunks[worker] = Some(res);
                    }
                    (rank0_res, chunks.into_iter().flatten().flatten().collect())
                });
            let (
                directory,
                mut files,
                mut steps,
                mut offset,
                assets,
                asset_plans,
                rank0_view,
                selected_rank_body,
            ) = rank0_res?;
            let mut ok_planned: Vec<(Payload2RankView, Vec<FileRow>, Vec<MaterializeStep>, u64)> =
                Vec::with_capacity(planned.len());
            let mut extra_files = 0usize;
            let mut extra_steps = 0usize;
            for item in planned {
                let (view, local_files, local_steps, local_size) = item?;
                extra_files += local_files.len();
                extra_steps += local_steps.len();
                ok_planned.push((view, local_files, local_steps, local_size));
            }
            files.reserve(extra_files);
            steps.reserve(extra_steps);
            let mut rank_views = Vec::with_capacity(1 + other_rank_count);
            rank_views.push(rank0_view);
            for (mut view, mut local_files, mut local_steps, local_size) in ok_planned {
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
                for step in &mut local_steps {
                    step.offset += base;
                }
                if let Some(engram) = &mut view.engram {
                    for table in &mut engram.tables {
                        table.weights_offset += base;
                        table.scales_offset += base;
                    }
                }
                files.extend(local_files);
                steps.extend(local_steps);
                rank_views.push(view);
            }
            (
                directory,
                files,
                steps,
                offset,
                assets,
                asset_plans,
                rank_views,
                selected_rank_body,
            )
        } else {
            let (
                directory,
                mut files,
                mut steps,
                mut offset,
                assets,
                asset_plans,
                rank0_view,
                selected_rank_body,
            ) = plan_rank0(rank0_body)?;
            let mut rank_views = Vec::with_capacity(1 + other_rank_count);
            rank_views.push(rank0_view);
            for (other, signed_idx) in other_ranks {
                let signed_idx = signed_idx.ok_or_else(|| {
                    Error::Manifest(format!(
                        "rank {} has no signed body in deployment 0",
                        other.rank
                    ))
                })?;
                let mut rank_descriptors = descriptors_ref.clone();
                if parsed_rank_descriptors_ref[signed_idx].is_none() {
                    for d in Msg::new(&signed_ranks_ref[signed_idx].body).msgs(7)? {
                        add_descriptor(&mut rank_descriptors, d.0)?;
                    }
                }
                let view = plan_rank_view(
                    other,
                    selected_ref,
                    world,
                    rank_descriptors,
                    selected_ref.engram.as_ref(),
                    state_rows,
                    &mut files,
                    &mut offset,
                )?;
                steps.extend(view.steps.iter().cloned());
                rank_views.push(view);
            }
            (
                directory,
                files,
                steps,
                offset,
                assets,
                asset_plans,
                rank_views,
                selected_rank_body,
            )
        };
        if rank_views.len() > 1 && files.len() >= 1024 && max_threads > 1 {
            let files_ref = &files;
            let mut cloned: Vec<Vec<FileRow>> = std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(rank_views.len() - 1);
                for _ in 1..rank_views.len() {
                    handles.push(
                        std::thread::Builder::new()
                            .spawn_scoped(scope, move || files_ref.clone())
                            .ok(),
                    );
                }
                let mut out = Vec::with_capacity(rank_views.len());
                out.push(files_ref.clone());
                for handle in handles {
                    let copy = match handle {
                        Some(h) => h.join().unwrap_or_else(|_| files_ref.clone()),
                        None => files_ref.clone(),
                    };
                    out.push(copy);
                }
                out
            });
            for (view, copy) in rank_views.iter_mut().zip(cloned.drain(..)) {
                view.directory.files = copy;
            }
        } else {
            for view in &mut rank_views {
                view.directory.files = files.clone();
            }
        }
        directory.files = files;
        let input_frame_bytes = selected_rank_body
            .execution
            .as_ref()
            .map(|execution| execution.input_frame_bytes)
            .unwrap_or(0);
        let engram = rank_views[0].engram.clone();
        let world_size = rank_views.len();

        let max_active = selected.max_active.unwrap_or(execution_max_active);
        Ok(Payload2 {
            raw: manifest_raw,
            package_id,
            signer,
            package_signature,
            package_commitments,
            signed_deployments: deployments,
            signed_ranks,
            serving_envelope: Mutex::default(),
            rank_ids,
            format_version,
            model_identity,
            hardware_identity,
            namespace,
            official_source,
            development,
            assets,
            deployments: deployment_count,
            ranks: signed_rank_count,
            directory,
            world: world_size,
            cluster_world: selected.cluster_world,
            rank_views,
            contract: selected.contract,
            contract_raw: selected.contract_raw,
            contract_version,
            execution_abi,
            model_id: selected.model_id,
            serving_identity: selected.identity,
            max_sequence_tokens: selected.max_sequence_tokens,
            prefill_chunk_size: selected.prefill_chunk_size,
            pages,
            state_rows,
            snapshots: selected.snapshots,
            page_tokens: selected.page_tokens,
            served_names: selected.served_names,
            max_active,
            speculative_widths: selected.speculative_widths,
            speculative_fixed_width: selected.speculative_fixed_width,
            history_drafts: selected.history_drafts,
            speculative_proposal_source: selected.speculative_proposal_source,
            speculative_token_capacity: selected.speculative_token_capacity,
            completion_token_capacity,
            engram,
            engram_wire: selected.engram,
            parallelism: selected.parallelism,
            input_frame_bytes,
            deployment_id: selected.deployment_id,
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
            resource_cache: Arc::new(resource_cache::ResourceDecodeCache::default()),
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

    pub(crate) fn hold_serving_envelope(self: &Arc<Self>) -> Arc<ServingEnvelope> {
        let mut slot = self
            .serving_envelope
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(live) = slot.upgrade() {
            return live;
        }
        let live = Arc::new(ServingEnvelope {
            _view: Arc::clone(self),
            publisher: OnceLock::new(),
        });
        *slot = Arc::downgrade(&live);
        live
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
        let live = self
            .serving_envelope
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .upgrade();
        if let Some(proof) = &live {
            if proof.publisher.get() == Some(publisher_public_key) {
                return Ok(self.signed_body_count());
            }
        }
        let count = self.verify_envelope(publisher_public_key)?;
        if let Some(proof) = live {
            // Cold concurrent callers may verify twice; neither publishes a
            // result until the last signature and commitment has passed.
            let _ = proof.publisher.set(*publisher_public_key);
        }
        Ok(count)
    }

    fn verify_envelope(&self, publisher_public_key: &[u8; 32]) -> Result<usize> {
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

        let mut seen_deployments: FastSet<usize> =
            fast_set_with_capacity(self.signed_deployments.len());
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

        let mut seen_ranks: FastSet<(usize, u32)> = fast_set_with_capacity(self.signed_ranks.len());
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
            let check_hash_and_header = || -> Result<()> {
                if sha256(&signed.body) != commitment.digest {
                    return Err(Error::Crypto(format!(
                        "deployment {} rank {} body differs from its commitment",
                        signed.deployment, signed.rank
                    )));
                }
                let mut body_f1: Option<crate::pb::Field<'_>> = None;
                let mut body_f2: Option<crate::pb::Field<'_>> = None;
                for field in crate::pb::iter_fields(&signed.body) {
                    let field = field?;
                    match field.num {
                        1 if body_f1.is_none() => body_f1 = Some(field),
                        2 if body_f2.is_none() => body_f2 = Some(field),
                        _ => {}
                    }
                }
                let body_rank = body_f1.and_then(|f| f.as_u64()).unwrap_or(0);
                if body_rank != u64::from(signed.rank) {
                    return Err(Error::Crypto(format!(
                        "signed rank {} carries body rank {body_rank}",
                        signed.rank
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
                let body_dep_id = body_f2
                    .and_then(|f| f.as_bytes())
                    .map(String::from_utf8_lossy)
                    .unwrap_or_default();
                if body_dep_id != parent.deployment_id {
                    return Err(Error::Crypto(format!(
                        "rank {} body names a deployment other than {}",
                        signed.rank, parent.deployment_id
                    )));
                }
                Ok(())
            };
            let check_sig = || {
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
            if signed.body.len() >= 256 * 1024 {
                // Overlap Ed25519 (SHA-512) with SHA-256 commitment + single-pass
                // header scan, always checking results in exact commitment -> header ->
                // signature order so tamper error precedence is unchanged.
                let (hdr_res, sig_res) = std::thread::scope(|scope| {
                    let sig_handle = std::thread::Builder::new()
                        .spawn_scoped(scope, check_sig)
                        .ok();
                    let hdr_res = check_hash_and_header();
                    let sig_res = match sig_handle {
                        Some(h) => h.join().unwrap_or_else(|_| {
                            Err(Error::Crypto("rank signature verifier panicked".into()))
                        }),
                        None => {
                            if hdr_res.is_ok() {
                                check_sig()
                            } else {
                                Ok(())
                            }
                        }
                    };
                    (hdr_res, sig_res)
                });
                hdr_res?;
                sig_res
            } else {
                check_hash_and_header()?;
                check_sig()
            }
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
        if let Some(view) = self.rank_views.get(rank as usize) {
            if view.rank == rank {
                return Ok(view);
            }
        }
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

    /// Borrow the selected rank's directory (absolute offsets into the one
    /// synthetic image) without cloning it.
    pub fn rank_directory(&self, rank: u32) -> Result<&Directory> {
        Ok(&self.rank_view(rank)?.directory)
    }

    /// The selected rank's directory (absolute offsets into the one synthetic
    /// image). Rank 0 is [`Payload2::directory`]; every other rank has its own
    /// allocations, executables and graph rows.
    pub fn directory_for_rank(&self, rank: u32) -> Result<Directory> {
        Ok(self.rank_directory(rank)?.clone())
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
