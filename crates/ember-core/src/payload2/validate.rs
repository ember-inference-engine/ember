//! Portions derived from NVIDIA hyperflare-inference (Apache-2.0), Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES and Flare contributors; modified.
//!
//! Signed schema, Engram, stored-byte and tuning validation.

use super::*;

impl Payload2 {
    /// Validate the signed Engram catalog and cross-check every binding its
    /// consumers rely on. In [`Payload2::authenticate`] this runs after the
    /// Ed25519 bodies verify and before any stored payload is hashed or
    /// materialized; [`Payload2::validate_engram_geometry`] exposes the same
    /// geometry checks without authenticating anything.
    ///
    /// The rules are upstream's `package/schema.rs` and `runtime_package/engram.rs`
    /// rules plus the geometry that those layers leave to the staging code:
    /// exact row bytes, shard coverage in rank order, partition-local hash
    /// spans, one owner per buffer/event and a mapped-host mailbox when the
    /// table is GPU-indexed. Shards other than the selected rank are checked
    /// for signed descriptor/span/geometry coherence only; their bytes are not
    /// hashed or staged by this build.
    pub(super) fn validate_engram(&self) -> Result<()> {
        let Some(planned) = self.engram.as_ref() else {
            if let Some(graph) = self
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
        let wire = self
            .engram_wire
            .as_ref()
            .ok_or_else(|| Error::Manifest("Engram catalog has no signed body".into()))?;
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

        let execution = self
            .selected_rank
            .execution
            .as_ref()
            .ok_or_else(|| Error::Manifest("rank has no execution block".into()))?;
        let consumers: Vec<&GraphExecution> = execution
            .graphs
            .iter()
            .filter(|graph| {
                matches!(
                    graph.kind.as_str(),
                    "prefill" | "decode" | "speculative" | "mixed"
                )
            })
            .collect();
        let tokens = consumers
            .iter()
            .map(|graph| packed_tokens(graph))
            .max()
            .ok_or_else(|| {
                Error::Manifest(
                    "Engram catalog has no prefill/decode/speculative/mixed consumer".into(),
                )
            })?;
        if tokens == 0 {
            return Err(Error::Manifest(
                "Engram consumers declare zero packed tokens".into(),
            ));
        }

        let world = if self.tensor_parallel == 0 {
            self.rank_ids.len().max(1)
        } else {
            usize::try_from(self.tensor_parallel).unwrap_or(1)
        };
        let mut layers = BTreeSet::new();
        let mut buffer_owners = BTreeSet::new();
        let mut events = BTreeSet::new();
        let mut occupied: Vec<(Vec<u8>, u64, u64, String)> = Vec::new();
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
                    table.layer,
                    table.rows,
                    table.embedding_width,
                    table.scale_block,
                    table.encoding
                )));
            }
            if table.encoding == 2 && (!table.global_scale.is_finite() || table.global_scale <= 0.0)
            {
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
                )))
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
                    if shard.rank as usize != position || shard.first_row != end || shard.rows == 0
                    {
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
                        self.check_use_in(plane, &[1, 2], &self.engram_descriptors)?;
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
                        Error::Manifest(format!(
                            "Engram table {} has no {label} plane",
                            table.layer
                        ))
                    })?;
                    self.check_use_in(plane, &[1, 2], &self.engram_descriptors)?;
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
                if *multiplier == 0
                    || multiplier
                        .checked_mul(u64::from(planned.compressed_vocabulary))
                        .is_none_or(|value| value > i64::MAX as u64)
                    || *prime < 2
                    || offset
                        .checked_add(*prime)
                        .is_none_or(|end| end > min_rows || end > i64::MAX as u64)
                {
                    return Err(Error::Manifest(format!(
                        "Engram table {} hash geometry is out of the {} row partition",
                        table.layer, min_rows
                    )));
                }
            }

            // Buffer bindings for the selected rank. The tables are staged by
            // the host reader, so every buffer the reader writes and every
            // graph that consumes hashes must exist with the exact shape.
            let buffer = |name: &str| execution.buffers.iter().find(|buffer| buffer.name == name);
            let weight_buffer = buffer(&table.weight_buffer).ok_or_else(|| {
                Error::Manifest(format!(
                    "Engram table {} names weight buffer {} which rank {} does not declare",
                    table.layer, table.weight_buffer, table.selected_rank
                ))
            })?;
            let scale_buffer = buffer(&table.scale_buffer).ok_or_else(|| {
                Error::Manifest(format!(
                    "Engram table {} names scale buffer {} which rank {} does not declare",
                    table.layer, table.scale_buffer, table.selected_rank
                ))
            })?;
            let hash_buffer = buffer(&table.hash_buffer).ok_or_else(|| {
                Error::Manifest(format!(
                    "Engram table {} names hash buffer {} which rank {} does not declare",
                    table.layer, table.hash_buffer, table.selected_rank
                ))
            })?;
            validate_engram_buffer(
                weight_buffer,
                "uint8",
                &[tokens * heads as u64, weight_row],
                1,
                table.layer,
                "weights",
            )?;
            validate_engram_buffer(
                scale_buffer,
                "uint8",
                &[tokens * heads as u64, scale_row],
                1,
                table.layer,
                "scales",
            )?;
            validate_engram_buffer(
                hash_buffer,
                "int64",
                &[tokens, heads as u64],
                8,
                table.layer,
                "hashes",
            )?;
            if !table.ready_event.is_empty()
                && !self
                    .selected_rank
                    .events
                    .iter()
                    .any(|event| event == &table.ready_event)
            {
                return Err(Error::Manifest(format!(
                    "Engram table {} names readiness event {} which rank {} does not declare",
                    table.layer, table.ready_event, table.selected_rank
                )));
            }
            if !table.request_buffer.is_empty() {
                if !buffer_owners.insert(table.request_buffer.clone()) {
                    return Err(Error::Manifest(format!(
                        "Engram request buffer {} aliases another binding",
                        table.request_buffer
                    )));
                }
                let request = buffer(&table.request_buffer).ok_or_else(|| {
                    Error::Manifest(format!(
                        "Engram table {} names request buffer {} which rank {} does not declare",
                        table.layer, table.request_buffer, table.selected_rank
                    ))
                })?;
                validate_engram_buffer(
                    request,
                    "int64",
                    &[tokens * heads as u64 + 1],
                    8,
                    table.layer,
                    "requests",
                )?;
                if request.shape != vec![tokens * heads as u64 + 1] {
                    return Err(Error::Manifest(format!(
                        "Engram request buffer {} must hold exactly {} int64 row(s)",
                        table.request_buffer,
                        tokens * heads as u64 + 1
                    )));
                }
                let reference = request.reference.as_ref().ok_or_else(|| {
                    Error::Manifest(format!(
                        "Engram request buffer {} has no backing allocation",
                        table.request_buffer
                    ))
                })?;
                // A reference with no offset field is offset 0.
                let allocation = &reference.allocation;
                let offset = reference.offset.unwrap_or(0);
                let allocation = self
                    .selected_rank
                    .allocations
                    .iter()
                    .find(|candidate| &candidate.name == allocation)
                    .ok_or_else(|| {
                        Error::Manifest(format!(
                            "Engram request buffer {} names allocation {allocation} which \
                             rank {} does not declare",
                            table.request_buffer, table.selected_rank
                        ))
                    })?;
                if allocation.memory != Memory::MappedHost || offset % 8 != 0 {
                    return Err(Error::Manifest(format!(
                        "Engram request buffer {} must be mapped-host storage aligned to 8 B",
                        table.request_buffer
                    )));
                }
                let end = offset.checked_add(request.nbytes).ok_or_else(|| {
                    Error::Manifest(format!(
                        "Engram request buffer {} range overflows u64",
                        table.request_buffer
                    ))
                })?;
                if end > allocation.nbytes {
                    return Err(Error::Manifest(format!(
                        "Engram request buffer {} extends past its {}-B mapped-host allocation",
                        table.request_buffer, allocation.nbytes
                    )));
                }
            } else if planned.token_map.is_empty() {
                return Err(Error::Manifest(format!(
                    "Engram table {} has no request mailbox for its GPU hash source",
                    table.layer
                )));
            }
            if planned.token_map.is_empty() {
                for graph in &consumers {
                    let bytes = packed_tokens(graph) * heads as u64 * 8;
                    if !graph.input_bindings.iter().any(|binding| {
                        binding.buffer == table.hash_buffer && binding.nbytes >= bytes
                    }) {
                        return Err(Error::Manifest(format!(
                            "Engram table {} is consumed by {} but the graph binds no {} \
                             window of at least {bytes} B",
                            table.layer, graph.name, table.hash_buffer
                        )));
                    }
                }
            }
        }

        // A graph may only name a table the deployment actually stages.
        for graph in &self.contract.graphs {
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
        Ok(())
    }

    pub(super) fn validate_publisher(&self) -> Result<()> {
        let envelope = Msg::new(&self.raw);
        let package =
            Msg::new(envelope.bytes(4)?.ok_or_else(|| {
                Error::Manifest("payload envelope carries no package body".into())
            })?);
        let publisher = package
            .msg(5)?
            .ok_or_else(|| Error::Manifest("package has no publisher metadata".into()))?;
        let namespace = publisher.str_or(1, "")?;
        let source = publisher.str_or(2, "")?;
        let development = publisher.u64_or(3, 0)? != 0;
        if namespace.is_empty()
            || namespace.len() > 96
            || !namespace.as_bytes()[0].is_ascii_alphanumeric()
            || !namespace
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
        {
            return Err(Error::Manifest("invalid publisher namespace".into()));
        }
        if development {
            if namespace != "local-development" || source != "local-development" {
                return Err(Error::Manifest(
                    "invalid development publisher identity".into(),
                ));
            }
        } else {
            let prefix = format!("https://huggingface.co/{namespace}/");
            let Some(repository) = source.strip_prefix(&prefix) else {
                return Err(Error::Manifest(
                    "payload publisher official source is not under its namespace".into(),
                ));
            };
            if repository.is_empty()
                || repository.len() > 96
                || !repository.as_bytes()[0].is_ascii_alphanumeric()
                || !repository
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
            {
                return Err(Error::Manifest(
                    "invalid publisher official source repository".into(),
                ));
            }
        }
        if namespace != self.namespace
            || source != self.official_source
            || development != self.development
        {
            return Err(Error::Crypto(
                "parsed publisher metadata differs from the signed package body".into(),
            ));
        }
        Ok(())
    }

    pub(super) fn validate_authenticated(&self) -> Result<()> {
        self.validate_publisher()?;
        let envelope = Msg::new(&self.raw);
        let package =
            Msg::new(envelope.bytes(4)?.ok_or_else(|| {
                Error::Manifest("payload envelope carries no package body".into())
            })?);

        // Order matters: the envelope's commitments must be ordered from zero
        // and every child's id/body must already agree (verify_signatures).
        let mut deployment_ids = BTreeSet::new();
        for commitment in &self.package_commitments {
            if !deployment_ids.insert(commitment.deployment_id.clone()) {
                return Err(Error::Manifest(format!(
                    "duplicate deployment id {:?} in the signed package body",
                    commitment.deployment_id
                )));
            }
        }
        for (index, signed) in self.signed_deployments.iter().enumerate() {
            if signed.index != index {
                return Err(Error::Crypto(format!(
                    "signed deployment body index {} is not commitment position {index}",
                    signed.index
                )));
            }
        }
        let deployment_body = self
            .signed_deployments
            .first()
            .ok_or_else(|| Error::Manifest("payload envelope signs no deployment".into()))?;
        let deployment = Msg::new(&deployment_body.body);
        let architecture = deployment.packed_varints(2)?;
        if architecture.len() != 2
            || architecture[0] == 0
            || architecture[0] > 1024
            || architecture[1] > 1024
        {
            return Err(Error::Manifest(
                "deployment architecture must name a compute capability".into(),
            ));
        }
        let mut committed_ranks = BTreeSet::new();
        for (position, commitment) in deployment_body.rank_commitments.iter().enumerate() {
            if commitment.rank as usize != position {
                return Err(Error::Manifest(
                    "rank commitments must be ordered from zero".into(),
                ));
            }
            if !committed_ranks.insert(commitment.rank) {
                return Err(Error::Manifest("duplicate rank commitment".into()));
            }
        }
        if !committed_ranks.contains(&0) {
            return Err(Error::Manifest(
                "deployment signs no rank 0; this reader materializes rank 0".into(),
            ));
        }

        // Frontend assets: names are unique, every use is a frontend use, and
        // each use is the whole signed payload (upstream's exact rule).
        let mut asset_names = BTreeSet::new();
        let declared_assets = package.msgs(9)?.len();
        if declared_assets != self.asset_plans.len() {
            return Err(Error::Manifest(format!(
                "package body declares {declared_assets} asset(s) but {} were parsed",
                self.asset_plans.len()
            )));
        }
        for plan in &self.asset_plans {
            if !asset_names.insert(plan.name.clone()) {
                return Err(Error::Manifest(format!(
                    "duplicate frontend asset name {:?}",
                    plan.name
                )));
            }
            let length = self.check_use(&plan.source, &[6])?;
            if plan.source.slice.nbytes != length {
                return Err(Error::Manifest(format!(
                    "frontend asset {} must use its whole signed payload",
                    plan.name
                )));
            }
        }

        self.validate_engram()?;

        let rank = &self.selected_rank;
        if rank.allocations.is_empty() {
            return Err(Error::Manifest("rank has no allocations".into()));
        }
        if rank.graphs.is_empty() {
            return Err(Error::Manifest("rank has no graphs".into()));
        }
        let mut extents: BTreeMap<String, u64> = BTreeMap::new();
        for allocation in &rank.allocations {
            if allocation.name.is_empty() {
                return Err(Error::Manifest("allocation has an empty name".into()));
            }
            if !allocation.alignment.is_power_of_two() {
                return Err(Error::Manifest(format!(
                    "allocation {} alignment {} is not a power of two",
                    allocation.name, allocation.alignment
                )));
            }
            let extent = allocation_extent(allocation)?;
            if extent == 0 {
                return Err(Error::Manifest(format!(
                    "allocation {} has no extent",
                    allocation.name
                )));
            }
            if let Some(address) = allocation.address {
                if address == 0 || address % allocation.alignment != 0 {
                    return Err(Error::Manifest(format!(
                        "allocation {} address {address:#x} is unaligned for its {} B alignment",
                        allocation.name, allocation.alignment
                    )));
                }
            } else if allocation.memory == Memory::MappedHost {
                return Err(Error::Manifest(format!(
                    "mapped host allocation {} has no address",
                    allocation.name
                )));
            }
            if allocation.memory == Memory::Peer && allocation.address.is_none() {
                return Err(Error::Manifest(format!(
                    "peer allocation {} has no address",
                    allocation.name
                )));
            }
            if extents.insert(allocation.name.clone(), extent).is_some() {
                return Err(Error::Manifest(format!(
                    "duplicate allocation name {:?}",
                    allocation.name
                )));
            }
        }

        // Initializer spans per allocation: bounds, roles, disjointness.
        let mut spans: BTreeMap<&str, Vec<(u64, u64)>> = BTreeMap::new();
        for init in &rank.initializers {
            let extent = *extents.get(&init.allocation).ok_or_else(|| {
                Error::Manifest(format!(
                    "initializer names allocation {:?} which the rank does not declare",
                    init.allocation
                ))
            })?;
            self.check_use(&init.source, &[1, 2, 3])?;
            let end = init
                .destination_offset
                .checked_add(init.source.slice.nbytes)
                .ok_or_else(|| Error::Manifest("initializer destination overflow".into()))?;
            if end > extent || end == init.destination_offset {
                return Err(Error::Manifest(format!(
                    "initializer for allocation {} at {} (+{} B) is outside the {extent} B extent",
                    init.allocation, init.destination_offset, init.source.slice.nbytes
                )));
            }
            spans
                .entry(init.allocation.as_str())
                .or_default()
                .push((init.destination_offset, end));
        }
        for (name, runs) in &mut spans {
            runs.sort_unstable();
            if runs.windows(2).any(|pair| pair[1].0 < pair[0].1) {
                return Err(Error::Manifest(format!(
                    "initializers for allocation {name} overlap"
                )));
            }
        }

        // Executable resources and their consumers.
        let mut resource_ids = BTreeSet::new();
        for (index, resource) in rank.resources.iter().enumerate() {
            if resource.resource_id == 0 {
                return Err(Error::Manifest(format!(
                    "executable resource {index} has no assigned id"
                )));
            }
            if !resource_ids.insert(resource.resource_id) {
                return Err(Error::Manifest(format!(
                    "duplicate executable resource id {}",
                    resource.resource_id
                )));
            }
            if !matches!(resource.kind, 1 | 2) {
                return Err(Error::Manifest(format!(
                    "executable resource {} declares unknown kind {}",
                    resource.resource_id, resource.kind
                )));
            }
            self.check_slice(&resource.stored)?;
            let maximum = MAX_RESOURCE_IN_MEMORY;
            if resource.decoded_nbytes == 0
                || resource.decoded_nbytes > maximum
                || resource.stored.nbytes == 0
                || resource.stored.nbytes > maximum
            {
                return Err(Error::Manifest(format!(
                    "executable resource {} declares an invalid stored/decoded length",
                    resource.resource_id
                )));
            }
            if resource.chunk_nbytes as usize != MAX_CHUNK {
                return Err(Error::Manifest(format!(
                    "executable resource {} uses chunk size {} (this reader requires {MAX_CHUNK})",
                    resource.resource_id, resource.chunk_nbytes
                )));
            }
            let chunks = resource.stored.nbytes.div_ceil(MAX_CHUNK as u64);
            if resource.chunk_sha256.len() as u64 != chunks {
                return Err(Error::Manifest(format!(
                    "executable resource {} commits to {} chunk(s) but stores {chunks}",
                    resource.resource_id,
                    resource.chunk_sha256.len()
                )));
            }
        }
        let mut module_names = BTreeSet::new();
        for module in &rank.modules {
            if module.name.is_empty() || !module_names.insert(module.name.clone()) {
                return Err(Error::Manifest(format!(
                    "invalid or duplicate module name {:?}",
                    module.name
                )));
            }
            let resource = rank.resources.get(module.cubin as usize).ok_or_else(|| {
                Error::Manifest(format!(
                    "module {} names resource {} but the rank has {}",
                    module.name,
                    module.cubin,
                    rank.resources.len()
                ))
            })?;
            if resource.kind != 1 {
                return Err(Error::Manifest(format!(
                    "module {} cubin reference is not a cubin resource",
                    module.name
                )));
            }
            let mut symbols = BTreeSet::new();
            for global in &module.globals {
                if global.symbol.is_empty() || !symbols.insert(global.symbol.clone()) {
                    return Err(Error::Manifest(format!(
                        "invalid or duplicate module global symbol {:?}",
                        global.symbol
                    )));
                }
                self.check_use(&global.contents, &[3])?;
                if global.nbytes == 0 || global.contents.slice.nbytes != global.nbytes {
                    return Err(Error::Manifest(format!(
                        "module {} global {:?} declares {} B but its payload slice carries {} B",
                        module.name, global.symbol, global.nbytes, global.contents.slice.nbytes
                    )));
                }
                // A module global is itself stored bytes, so its tensor-map
                // descriptor (if any) is initialized by the whole global range.
                let global_span = vec![(0, global.nbytes)];
                self.validate_relocation_bounds(
                    &global.relocations,
                    global.nbytes,
                    &extents,
                    Some(&global_span),
                )
                .map_err(|error| match error {
                    Error::Manifest(message) => Error::Manifest(format!(
                        "module {} global {:?} relocation: {message}",
                        module.name, global.symbol
                    )),
                    other => other,
                })?;
            }
        }
        for function in &rank.functions {
            if !module_names.contains(&function.module) {
                return Err(Error::Manifest(format!(
                    "function {:?} names absent module {:?}",
                    function.symbol, function.module
                )));
            }
            if function.symbol.is_empty() {
                return Err(Error::Manifest("function has an empty symbol".into()));
            }
        }
        let mut graph_names = BTreeSet::new();
        for graph in &rank.graphs {
            if graph.name.is_empty() || !graph_names.insert(graph.name.clone()) {
                return Err(Error::Manifest(format!(
                    "invalid or duplicate graph name {:?}",
                    graph.name
                )));
            }
            let resource = rank.resources.get(graph.resource as usize).ok_or_else(|| {
                Error::Manifest(format!(
                    "graph {} names resource {} but the rank has {}",
                    graph.name,
                    graph.resource,
                    rank.resources.len()
                ))
            })?;
            if resource.kind != 2 {
                return Err(Error::Manifest(format!(
                    "graph {} resource reference is not a graph resource",
                    graph.name
                )));
            }
            if graph.node_count == 0 {
                return Err(Error::Manifest(format!(
                    "graph {} has no nodes",
                    graph.name
                )));
            }
        }

        // Allocations' relocation records: bounds plus tensor-map storage.
        for allocation in &rank.allocations {
            let extent = extents[&allocation.name];
            let own_spans = spans.get(allocation.name.as_str());
            self.validate_relocation_bounds(&allocation.relocations, extent, &extents, own_spans)
                .map_err(|error| match error {
                    Error::Manifest(message) => Error::Manifest(format!(
                        "payload-relocation for allocation {}: {message}",
                        allocation.name
                    )),
                    other => other,
                })?;
        }

        // Every planned slice must be authorized by the scope that produced
        // it: rank 0 against its own descriptors, assets against the package.
        for step in &self.steps {
            match step.scope {
                StepScope::Rank(scope) if scope == rank.rank => match &step.op {
                    MaterializeOp::Slice(source) => {
                        self.check_use(source, &[1, 2, 3])?;
                    }
                    MaterializeOp::Asset(index) => {
                        let plan = self.asset_plans.get(*index).ok_or_else(|| {
                            Error::Manifest("asset plan index is out of range".into())
                        })?;
                        self.check_use(&plan.source, &[6])?;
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
                        let plan = self.asset_plans.get(*index).ok_or_else(|| {
                            Error::Manifest("asset plan index is out of range".into())
                        })?;
                        self.check_use(&plan.source, &[6])?;
                    }
                }
                StepScope::Rank(_) => {}
            }
        }
        // Every additional rank has its own signed schema scope. Validate the
        // same invariants against that rank's descriptors and allocations; a
        // rank-0-only check would let rank 1 borrow rank 0's bytes.
        for view in self.rank_views.iter().skip(1) {
            self.validate_rank_view_record(view)?;
            self.validate_engram_for_view(view)?;
        }
        for (index, plan) in self.asset_plans.iter().enumerate() {
            if !self
                .steps
                .iter()
                .any(|step| matches!(step.op, MaterializeOp::Asset(seen) if seen == index))
            {
                return Err(Error::Manifest(format!(
                    "asset {} has no materialization step",
                    plan.name
                )));
            }
        }
        Ok(())
    }

    /// Validate one non-selected rank's signed schema against its own payload
    /// descriptor scope. This is the rank-local half of
    /// [`Payload2::validate_authenticated`]; rank 0 has its historical block
    /// above, and every other rank runs these same checks here.
    pub(super) fn validate_rank_view_record(&self, view: &Payload2RankView) -> Result<()> {
        let rank = &view.body;
        if rank.allocations.is_empty() {
            return Err(Error::Manifest(format!(
                "rank {} has no allocations",
                rank.rank
            )));
        }
        if rank.graphs.is_empty() {
            return Err(Error::Manifest(format!("rank {} has no graphs", rank.rank)));
        }
        let mut extents: BTreeMap<String, u64> = BTreeMap::new();
        for allocation in &rank.allocations {
            if allocation.name.is_empty() {
                return Err(Error::Manifest(format!(
                    "rank {} has an allocation with an empty name",
                    rank.rank
                )));
            }
            if !allocation.alignment.is_power_of_two() {
                return Err(Error::Manifest(format!(
                    "rank {} allocation {} alignment {} is not a power of two",
                    rank.rank, allocation.name, allocation.alignment
                )));
            }
            let extent = allocation_extent(allocation)?;
            if extent == 0 {
                return Err(Error::Manifest(format!(
                    "rank {} allocation {} has no extent",
                    rank.rank, allocation.name
                )));
            }
            if let Some(address) = allocation.address {
                if address == 0 || address % allocation.alignment != 0 {
                    return Err(Error::Manifest(format!(
                        "rank {} allocation {} address {address:#x} is unaligned for its {} B alignment",
                        rank.rank, allocation.name, allocation.alignment
                    )));
                }
            } else if allocation.memory == Memory::MappedHost {
                return Err(Error::Manifest(format!(
                    "rank {} mapped host allocation {} has no address",
                    rank.rank, allocation.name
                )));
            }
            if allocation.memory == Memory::Peer && allocation.address.is_none() {
                return Err(Error::Manifest(format!(
                    "rank {} peer allocation {} has no address",
                    rank.rank, allocation.name
                )));
            }
            if extents.insert(allocation.name.clone(), extent).is_some() {
                return Err(Error::Manifest(format!(
                    "rank {} repeats allocation name {:?}",
                    rank.rank, allocation.name
                )));
            }
        }

        let mut spans: BTreeMap<&str, Vec<(u64, u64)>> = BTreeMap::new();
        for init in &rank.initializers {
            let extent = *extents.get(&init.allocation).ok_or_else(|| {
                Error::Manifest(format!(
                    "rank {} initializer names allocation {:?} which the rank does not declare",
                    rank.rank, init.allocation
                ))
            })?;
            self.check_use_in(&init.source, &[1, 2, 3], &view.descriptors)?;
            let end = init
                .destination_offset
                .checked_add(init.source.slice.nbytes)
                .ok_or_else(|| {
                    Error::Manifest(format!(
                        "rank {} initializer destination overflows u64",
                        rank.rank
                    ))
                })?;
            if end > extent || end == init.destination_offset {
                return Err(Error::Manifest(format!(
                    "rank {} initializer for allocation {} at {} (+{} B) is outside the {extent} B extent",
                    rank.rank,
                    init.allocation,
                    init.destination_offset,
                    init.source.slice.nbytes
                )));
            }
            spans
                .entry(init.allocation.as_str())
                .or_default()
                .push((init.destination_offset, end));
        }
        for (name, runs) in &mut spans {
            runs.sort_unstable();
            if runs.windows(2).any(|pair| pair[1].0 < pair[0].1) {
                return Err(Error::Manifest(format!(
                    "rank {} initializers for allocation {name} overlap",
                    rank.rank
                )));
            }
        }

        let mut resource_ids = BTreeSet::new();
        for (index, resource) in rank.resources.iter().enumerate() {
            if resource.resource_id == 0 || !resource_ids.insert(resource.resource_id) {
                return Err(Error::Manifest(format!(
                    "rank {} executable resource {index} has no id or repeats one",
                    rank.rank
                )));
            }
            if !matches!(resource.kind, 1 | 2) {
                return Err(Error::Manifest(format!(
                    "rank {} executable resource {} declares unknown kind {}",
                    rank.rank, resource.resource_id, resource.kind
                )));
            }
            self.check_slice_in(&resource.stored, &view.descriptors)?;
            let maximum = MAX_RESOURCE_IN_MEMORY;
            if resource.decoded_nbytes == 0
                || resource.decoded_nbytes > maximum
                || resource.stored.nbytes == 0
                || resource.stored.nbytes > maximum
            {
                return Err(Error::Manifest(format!(
                    "rank {} executable resource {} declares an invalid stored/decoded length",
                    rank.rank, resource.resource_id
                )));
            }
            if resource.chunk_nbytes as usize != MAX_CHUNK {
                return Err(Error::Manifest(format!(
                    "rank {} executable resource {} uses chunk size {} (this reader requires {MAX_CHUNK})",
                    rank.rank, resource.resource_id, resource.chunk_nbytes
                )));
            }
            let chunks = resource.stored.nbytes.div_ceil(MAX_CHUNK as u64);
            if resource.chunk_sha256.len() as u64 != chunks {
                return Err(Error::Manifest(format!(
                    "rank {} executable resource {} commits to {} chunk(s) but stores {chunks}",
                    rank.rank,
                    resource.resource_id,
                    resource.chunk_sha256.len()
                )));
            }
        }

        let mut module_names = BTreeSet::new();
        for module in &rank.modules {
            if module.name.is_empty() || !module_names.insert(module.name.clone()) {
                return Err(Error::Manifest(format!(
                    "rank {} has an invalid or duplicate module name {:?}",
                    rank.rank, module.name
                )));
            }
            let resource = rank.resources.get(module.cubin as usize).ok_or_else(|| {
                Error::Manifest(format!(
                    "rank {} module {} names resource {} but the rank has {}",
                    rank.rank,
                    module.name,
                    module.cubin,
                    rank.resources.len()
                ))
            })?;
            if resource.kind != 1 {
                return Err(Error::Manifest(format!(
                    "rank {} module {} cubin reference is not a cubin resource",
                    rank.rank, module.name
                )));
            }
            let mut symbols = BTreeSet::new();
            for global in &module.globals {
                if global.symbol.is_empty() || !symbols.insert(global.symbol.clone()) {
                    return Err(Error::Manifest(format!(
                        "rank {} module {} has an invalid or duplicate global symbol {:?}",
                        rank.rank, module.name, global.symbol
                    )));
                }
                self.check_use_in(&global.contents, &[3], &view.descriptors)?;
                if global.nbytes == 0 || global.contents.slice.nbytes != global.nbytes {
                    return Err(Error::Manifest(format!(
                        "rank {} module {} global {:?} declares {} B but its payload slice carries {} B",
                        rank.rank,
                        module.name,
                        global.symbol,
                        global.nbytes,
                        global.contents.slice.nbytes
                    )));
                }
                let global_span = vec![(0, global.nbytes)];
                self.validate_relocation_bounds(
                    &global.relocations,
                    global.nbytes,
                    &extents,
                    Some(&global_span),
                )
                .map_err(|error| match error {
                    Error::Manifest(message) => Error::Manifest(format!(
                        "rank {} module {} global {:?} relocation: {message}",
                        rank.rank, module.name, global.symbol
                    )),
                    other => other,
                })?;
            }
        }
        for function in &rank.functions {
            if !module_names.contains(&function.module) {
                return Err(Error::Manifest(format!(
                    "rank {} function {:?} names absent module {:?}",
                    rank.rank, function.symbol, function.module
                )));
            }
            if function.symbol.is_empty() {
                return Err(Error::Manifest(format!(
                    "rank {} has a function with an empty symbol",
                    rank.rank
                )));
            }
        }
        let mut graph_names = BTreeSet::new();
        for graph in &rank.graphs {
            if graph.name.is_empty() || !graph_names.insert(graph.name.clone()) {
                return Err(Error::Manifest(format!(
                    "rank {} has an invalid or duplicate graph name {:?}",
                    rank.rank, graph.name
                )));
            }
            let resource = rank.resources.get(graph.resource as usize).ok_or_else(|| {
                Error::Manifest(format!(
                    "rank {} graph {} names resource {} but the rank has {}",
                    rank.rank,
                    graph.name,
                    graph.resource,
                    rank.resources.len()
                ))
            })?;
            if resource.kind != 2 {
                return Err(Error::Manifest(format!(
                    "rank {} graph {} resource reference is not a graph resource",
                    rank.rank, graph.name
                )));
            }
            if graph.node_count == 0 {
                return Err(Error::Manifest(format!(
                    "rank {} graph {} has no nodes",
                    rank.rank, graph.name
                )));
            }
        }

        for allocation in &rank.allocations {
            let extent = extents[&allocation.name];
            let own_spans = spans.get(allocation.name.as_str());
            self.validate_relocation_bounds(&allocation.relocations, extent, &extents, own_spans)
                .map_err(|error| match error {
                    Error::Manifest(message) => Error::Manifest(format!(
                        "rank {} payload-relocation for allocation {}: {message}",
                        rank.rank, allocation.name
                    )),
                    other => other,
                })?;
        }

        // A non-selected rank's execution rows are part of the package-wide
        // verdict: a signed rank-1 graph with inconsistent speculative
        // geometry must not authenticate just because rank 0 is well formed.
        let execution = rank
            .execution
            .as_ref()
            .ok_or_else(|| Error::Manifest(format!("rank {} has no execution block", rank.rank)))?;
        validate_execution_shape(&view.directory, &self.contract, execution.input_frame_bytes)?;
        validate_tuning(&view.directory, &self.contract)?;

        for step in &view.steps {
            if step.scope != StepScope::Rank(view.rank) {
                return Err(Error::Manifest(format!(
                    "rank {} view carries a materialization step scoped to {:?}",
                    view.rank, step.scope
                )));
            }
            match &step.op {
                MaterializeOp::Slice(source) => {
                    self.check_use_in(source, &[1, 2, 3], &view.descriptors)?;
                }
                MaterializeOp::Resource(index) => {
                    if *index >= rank.resources.len() {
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

    /// Validate the Engram bindings of a non-selected rank: the shard selected
    /// by [`plan_rank_view`] was already checked for table/shard coverage by
    /// rank 0's catalog validation; this checks that *this rank's* execution
    /// block actually declares the buffers, event and host mailbox the reader
    /// writes.
    pub(super) fn validate_engram_for_view(&self, view: &Payload2RankView) -> Result<()> {
        let Some(planned) = view.engram.as_ref() else {
            return Ok(());
        };
        let wire = self
            .engram_wire
            .as_ref()
            .ok_or_else(|| Error::Manifest("Engram catalog has no signed body".into()))?;
        let execution =
            view.body.execution.as_ref().ok_or_else(|| {
                Error::Manifest(format!("rank {} has no execution block", view.rank))
            })?;
        let consumers: Vec<&GraphExecution> = execution
            .graphs
            .iter()
            .filter(|graph| {
                matches!(
                    graph.kind.as_str(),
                    "prefill" | "decode" | "speculative" | "mixed"
                )
            })
            .collect();
        let tokens = consumers
            .iter()
            .map(|graph| packed_tokens(graph))
            .max()
            .ok_or_else(|| {
                Error::Manifest(format!(
                    "rank {} Engram catalog has no prefill/decode/speculative/mixed consumer",
                    view.rank
                ))
            })?;
        if tokens == 0 {
            return Err(Error::Manifest(format!(
                "rank {} Engram consumers declare zero packed tokens",
                view.rank
            )));
        }
        for (table, wire_table) in planned.tables.iter().zip(wire.tables.iter()) {
            let (width, _block, weight_row, scale_row) = engram_encoding_geometry(table.encoding)
                .ok_or_else(|| {
                Error::Manifest(format!(
                    "rank {} Engram table {} declares unsupported encoding {}",
                    view.rank, table.layer, table.encoding
                ))
            })?;
            let heads = wire_table.primes.len();
            if heads == 0 || table.embedding_width != width {
                return Err(Error::Manifest(format!(
                    "rank {} Engram table {} has inconsistent hash/geometry",
                    view.rank, table.layer
                )));
            }
            if table.selected_rows == 0
                || table.selected_rows * weight_row != table.weights_bytes
                || table.selected_rows * scale_row != table.scales_bytes
            {
                return Err(Error::Manifest(format!(
                    "rank {} Engram table {} selected plane geometry is incomplete",
                    view.rank, table.layer
                )));
            }
            let buffer = |name: &str| execution.buffers.iter().find(|buffer| buffer.name == name);
            let weight_buffer = buffer(&table.weight_buffer).ok_or_else(|| {
                Error::Manifest(format!(
                    "rank {} Engram table {} names weight buffer {} which the rank does not declare",
                    view.rank, table.layer, table.weight_buffer
                ))
            })?;
            let scale_buffer = buffer(&table.scale_buffer).ok_or_else(|| {
                Error::Manifest(format!(
                    "rank {} Engram table {} names scale buffer {} which the rank does not declare",
                    view.rank, table.layer, table.scale_buffer
                ))
            })?;
            let hash_buffer = buffer(&table.hash_buffer).ok_or_else(|| {
                Error::Manifest(format!(
                    "rank {} Engram table {} names hash buffer {} which the rank does not declare",
                    view.rank, table.layer, table.hash_buffer
                ))
            })?;
            validate_engram_buffer(
                weight_buffer,
                "uint8",
                &[tokens * heads as u64, weight_row],
                1,
                table.layer,
                "weights",
            )?;
            validate_engram_buffer(
                scale_buffer,
                "uint8",
                &[tokens * heads as u64, scale_row],
                1,
                table.layer,
                "scales",
            )?;
            validate_engram_buffer(
                hash_buffer,
                "int64",
                &[tokens, heads as u64],
                8,
                table.layer,
                "hashes",
            )?;
            if !table.ready_event.is_empty()
                && !view
                    .body
                    .events
                    .iter()
                    .any(|event| event == &table.ready_event)
            {
                return Err(Error::Manifest(format!(
                    "rank {} Engram table {} names readiness event {} which the rank does not declare",
                    view.rank, table.layer, table.ready_event
                )));
            }
            if !table.request_buffer.is_empty() {
                let request = buffer(&table.request_buffer).ok_or_else(|| {
                    Error::Manifest(format!(
                        "rank {} Engram table {} names request buffer {} which the rank does not declare",
                        view.rank, table.layer, table.request_buffer
                    ))
                })?;
                validate_engram_buffer(
                    request,
                    "int64",
                    &[tokens * heads as u64 + 1],
                    8,
                    table.layer,
                    "requests",
                )?;
                let reference = request.reference.as_ref().ok_or_else(|| {
                    Error::Manifest(format!(
                        "rank {} Engram request buffer {} has no backing allocation",
                        view.rank, table.request_buffer
                    ))
                })?;
                let allocation = &reference.allocation;
                let offset = reference.offset.unwrap_or(0);
                let allocation = view
                    .body
                    .allocations
                    .iter()
                    .find(|candidate| &candidate.name == allocation)
                    .ok_or_else(|| {
                        Error::Manifest(format!(
                            "rank {} Engram request buffer {} names allocation {allocation} which the rank does not declare",
                            view.rank, table.request_buffer
                        ))
                    })?;
                if allocation.memory != Memory::MappedHost || offset % 8 != 0 {
                    return Err(Error::Manifest(format!(
                        "rank {} Engram request buffer {} must be mapped-host storage aligned to 8 B",
                        view.rank, table.request_buffer
                    )));
                }
                let end = offset.checked_add(request.nbytes).ok_or_else(|| {
                    Error::Manifest(format!(
                        "rank {} Engram request buffer {} range overflows u64",
                        view.rank, table.request_buffer
                    ))
                })?;
                if end > allocation.nbytes {
                    return Err(Error::Manifest(format!(
                        "rank {} Engram request buffer {} extends past its {} B allocation",
                        view.rank, table.request_buffer, allocation.nbytes
                    )));
                }
            }
            if planned.token_map.is_empty() {
                for graph in &consumers {
                    let bytes = packed_tokens(graph) * heads as u64 * 8;
                    if !graph.input_bindings.iter().any(|binding| {
                        binding.buffer == table.hash_buffer && binding.nbytes >= bytes
                    }) {
                        return Err(Error::Manifest(format!(
                            "rank {} Engram table {} is consumed by {} but the graph binds no {} window of at least {bytes} B",
                            view.rank, table.layer, graph.name, table.hash_buffer
                        )));
                    }
                }
            }
        }
        Ok(())
    }

    /// Validate one relocation list against its owner's extent. `owner_spans`
    /// is the initializer coverage of the same allocation, required for
    /// tensor-map descriptors (their 128 bytes must be stored, not zero fill).
    pub(super) fn validate_relocation_bounds(
        &self,
        relocations: &[Relocation],
        extent: u64,
        allocations: &BTreeMap<String, u64>,
        owner_spans: Option<&Vec<(u64, u64)>>,
    ) -> Result<()> {
        for relocation in relocations {
            let (allocation, target_offset) = relocation
                .target
                .as_ref()
                .ok_or_else(|| Error::Manifest("relocation has no target".into()))?;
            let target_extent = *allocations.get(allocation).ok_or_else(|| {
                Error::Manifest(format!("relocation names absent allocation {allocation:?}"))
            })?;
            if *target_offset >= target_extent {
                return Err(Error::Manifest(format!(
                    "relocation target {allocation}+{target_offset} is outside its {target_extent} B allocation"
                )));
            }
            let width = relocation.width().ok_or_else(|| {
                Error::Manifest(format!(
                    "relocation at {} declares unknown kind {}",
                    relocation.offset, relocation.kind
                ))
            })?;
            let end = relocation
                .offset
                .checked_add(width)
                .ok_or_else(|| Error::Manifest("relocation offset overflow".into()))?;
            if end > extent {
                return Err(Error::Manifest(format!(
                    "relocation at {} (+{width} B) is outside its {extent} B owner",
                    relocation.offset
                )));
            }
            if relocation.kind == 1 {
                let covered = owner_spans.is_some_and(|spans| {
                    spans
                        .iter()
                        .any(|(start, stop)| *start <= relocation.offset && end <= *stop)
                });
                if !covered {
                    return Err(Error::Manifest(
                        "tensor-map descriptor bytes are not initialized by any source span".into(),
                    ));
                }
            }
        }
        Ok(())
    }

    pub(super) fn refuse_relocations(&self) -> Result<()> {
        let mut records = 0usize;
        for view in &self.rank_views {
            for allocation in &view.body.allocations {
                records += allocation.relocations.len();
            }
            for module in &view.body.modules {
                for global in &module.globals {
                    records += global.relocations.len();
                }
            }
        }
        if records == 0 {
            return Ok(());
        }
        Err(Error::Unsupported {
            feature: "payload-relocations",
            detail: format!(
                "{records} validated relocation record(s) are present; this build authenticates \
                 them but does not apply post-load pointer/TMA fixups"
            ),
        })
    }

    /// Expand, order and hash every `flare.derivations` target. This build
    /// verifies derivation inputs and outputs but does not install derived
    /// payloads, so a verified set is refused by name before materialization.
    pub(super) fn verify_derivations(&self, sources: &mut Sources) -> Result<()> {
        let Some(set) = &self.derivations else {
            return Ok(());
        };
        if set.version != 1 {
            return Err(Error::Manifest(format!(
                "payload-derivations: unsupported derivation set version {}",
                set.version
            )));
        }
        if set.derivations.len() > 1 << 16 {
            return Err(Error::Manifest(
                "payload-derivations: derivation set exceeds its entry limit".into(),
            ));
        }
        let mut by_target: BTreeMap<&[u8], usize> = BTreeMap::new();
        for (index, derivation) in set.derivations.iter().enumerate() {
            if derivation.target.len() != 32 {
                return Err(Error::Manifest(
                    "payload-derivations: target identity must be 32 bytes".into(),
                ));
            }
            if by_target
                .insert(derivation.target.as_slice(), index)
                .is_some()
            {
                return Err(Error::Manifest(
                    "payload-derivations: duplicate derivation target".into(),
                ));
            }
        }
        // Dependencies are copies whose source is another target in this set.
        let dependencies: Vec<Vec<usize>> = set
            .derivations
            .iter()
            .map(|derivation| {
                derivation
                    .operations
                    .iter()
                    .filter_map(|operation| match operation {
                        DerivationOp::Copy { source, .. } => {
                            by_target.get(source.as_slice()).copied()
                        }
                        DerivationOp::Fill { .. } => None,
                    })
                    .collect()
            })
            .collect();
        // Iterative post-order DFS with cycle/depth checks (upstream order()).
        let mut state = vec![0u8; set.derivations.len()];
        let mut depths = vec![0usize; set.derivations.len()];
        let mut order = Vec::with_capacity(set.derivations.len());
        for root in 0..set.derivations.len() {
            if state[root] == 2 {
                continue;
            }
            let mut stack = vec![(root, 0usize)];
            while let Some((node, next)) = stack.pop() {
                if next == 0 {
                    match state[node] {
                        2 => continue,
                        1 => {
                            return Err(Error::Manifest(
                                "payload-derivations: dependency cycle".into(),
                            ))
                        }
                        _ => state[node] = 1,
                    }
                }
                if next < dependencies[node].len() {
                    let child = dependencies[node][next];
                    stack.push((node, next + 1));
                    match state[child] {
                        1 => {
                            return Err(Error::Manifest(
                                "payload-derivations: dependency cycle".into(),
                            ))
                        }
                        2 => {}
                        _ => stack.push((child, 0)),
                    }
                } else {
                    state[node] = 2;
                    let mut depth = 0usize;
                    for dependency in &dependencies[node] {
                        depth = depth.max(depths[*dependency] + 1);
                    }
                    if depth > 8 {
                        return Err(Error::Manifest(
                            "payload-derivations: dependency depth exceeded".into(),
                        ));
                    }
                    depths[node] = depth;
                    order.push(node);
                }
            }
        }

        let mut materialized: BTreeMap<Vec<u8>, Vec<u8>> = BTreeMap::new();
        for index in order {
            let derivation = &set.derivations[index];
            let length = *self.descriptors.get(&derivation.target).ok_or_else(|| {
                Error::Manifest(format!(
                    "payload-derivations: target {} is not a signed payload descriptor",
                    hex::encode(&derivation.target)
                ))
            })?;
            if length == 0 {
                return Err(Error::Manifest(
                    "payload-derivations: target descriptor has zero length".into(),
                ));
            }
            if length > MAX_RESOURCE_IN_MEMORY {
                return Err(Error::Manifest(format!(
                    "payload-derivations: target {} declares {length} B; this build verifies \
                     derived outputs in memory and is limited to {MAX_RESOURCE_IN_MEMORY} B",
                    hex::encode(&derivation.target)
                )));
            }
            let runs = expand_derivation(derivation, length)?;
            let mut output = vec![
                0u8;
                usize::try_from(length).map_err(|_| {
                    Error::Manifest("payload-derivations: target is too large for this host".into())
                })?
            ];
            for (destination, count, source) in runs {
                let start = destination as usize;
                let count = count as usize;
                match source {
                    DerivationSource::Fill(offset) => {
                        let DerivationOp::Fill { pattern, .. } = &derivation.operations[offset]
                        else {
                            unreachable!("fill run names a fill operation");
                        };
                        for (position, byte) in output[start..start + count].iter_mut().enumerate()
                        {
                            *byte = pattern[position % pattern.len()];
                        }
                    }
                    DerivationSource::Copy {
                        operation,
                        source_offset,
                    } => {
                        let DerivationOp::Copy { source, .. } = &derivation.operations[operation]
                        else {
                            unreachable!("copy run names a copy operation");
                        };
                        let bytes = match materialized.get(source) {
                            Some(bytes) => bytes
                                .get(source_offset as usize..source_offset as usize + count)
                                .ok_or_else(|| {
                                    Error::Manifest(
                                        "payload-derivations: copy exceeds a derived source".into(),
                                    )
                                })?,
                            None => {
                                let slice = PayloadSlice {
                                    payload_id: source.clone(),
                                    offset: source_offset,
                                    nbytes: count as u64,
                                };
                                self.check_slice(&slice)?;
                                sources.verify_descriptor(
                                    &slice.payload_id,
                                    &self.descriptors,
                                    &self.locations,
                                )?;
                                let mut bytes = Vec::new();
                                sources.copy_slice_into(
                                    &slice,
                                    &self.descriptors,
                                    &self.locations,
                                    &mut bytes,
                                )?;
                                if bytes.len() != count {
                                    return Err(Error::Manifest(
                                        "payload-derivations: copy produced the wrong length"
                                            .into(),
                                    ));
                                }
                                output[start..start + count].copy_from_slice(&bytes);
                                continue;
                            }
                        };
                        output[start..start + count].copy_from_slice(bytes);
                    }
                }
            }
            let actual = sha256(&output);
            if actual.as_slice() != derivation.target.as_slice() {
                return Err(Error::Crypto(format!(
                    "payload-derivations: derivation target {} content verification failed: \
                     produced {}",
                    hex::encode(&derivation.target),
                    hex::encode(actual)
                )));
            }
            materialized.insert(derivation.target.clone(), output);
        }
        Err(Error::Unsupported {
            feature: "payload-derivations",
            detail: format!(
                "the package ships {} verified derivation(s); this build hashes every source \
                 and target but does not install derived payloads",
                set.derivations.len()
            ),
        })
    }

    /// Streaming authentication of every stored byte the package ships, for
    /// every rank of the selected deployment — before anything is written
    /// into the synthetic image:
    ///
    /// * every payload slice a consumer materializes (initializers, module
    ///   globals, Engram planes is re-hashed against its signed descriptor;
    /// * every executable resource's compressed chunk chain, signed payload
    ///   descriptor, single zstd frame and decoded length are verified;
    /// * every frontend asset is re-hashed against its second, independently
    ///   signed digest.
    ///
    /// All three loops read bounded chunks; no payload, resource or asset is
    /// held in memory, so authenticating a package whose image is far larger
    /// than RAM costs one streaming pass, not a full materialization. Errors
    /// name the rank, payload and asset so a tampered slice in any rank fails
    /// by name rather than as a bare digest mismatch.
    pub(super) fn verify_stored_payloads(&self, sources: &mut Sources) -> Result<()> {
        let derived: BTreeSet<&[u8]> = self
            .derivations
            .as_ref()
            .map(|set| {
                set.derivations
                    .iter()
                    .map(|d| d.target.as_slice())
                    .collect()
            })
            .unwrap_or_default();
        // One digest, one read. The same stored payload is routinely referenced
        // by several rank views (shared weights, module globals, Engram planes)
        // and every scope's `used` set used to hash it again: four rank views of
        // one package read the same bytes four times. A descriptor id is the
        // SHA-256 of exactly those bytes, so one successful check proves it for
        // every scope. Key on `(id, size)` so a package that declares two
        // different sizes for one id is still refused by the hashing pass rather
        // than silently reduced to one of them.
        let mut used: BTreeMap<(Vec<u8>, u64), StepScope> = BTreeMap::new();
        let mut resources: BTreeSet<(StepScope, usize)> = BTreeSet::new();
        for step in &self.steps {
            match &step.op {
                MaterializeOp::Slice(source) => {
                    if !derived.contains(source.slice.payload_id.as_slice()) {
                        let size = self
                            .descriptors_for_scope(step.scope)?
                            .get(source.slice.payload_id.as_slice())
                            .copied()
                            .unwrap_or(0);
                        used.entry((source.slice.payload_id.clone(), size))
                            .or_insert(step.scope);
                    }
                }
                MaterializeOp::Asset(_) => {
                    // Assets are verified by their own loop below so a missing
                    // asset location is named as the asset, not as a bare
                    // payload digest.
                }
                MaterializeOp::Resource(index) => {
                    resources.insert((step.scope, *index));
                }
            }
        }
        let jobs: Vec<(Vec<u8>, StepScope)> = used
            .into_iter()
            .map(|((id, _size), scope)| (id, scope))
            .collect();
        self.verify_stored_payload_jobs(sources, jobs)?;
        for (scope, index) in resources {
            let body = self.body_for_scope(scope)?;
            let resource = body
                .resources
                .get(index)
                .ok_or_else(|| Error::Manifest("resource plan index is out of range".into()))?;
            let descriptors = self.descriptors_for_scope(scope)?;
            sources
                .verify_resource(resource, descriptors, &self.locations)
                .map_err(|error| match error {
                    // Extent failures below the resource (a truncated tensor,
                    // a missing location) name the resource that owns them,
                    // exactly like the materializing reader did.
                    Error::Container(message) if !message.starts_with("executable resource") => {
                        Error::Container(format!(
                            "executable resource {}: {message}",
                            resource.resource_id
                        ))
                    }
                    other => other,
                })
                .map_err(|error| {
                    self.name_stored_error(scope, &resource.stored.payload_id, error)
                })?;
        }
        // Assets have a second, independently signed digest. The check streams
        // the asset bytes; only the digest is kept.
        for plan in &self.asset_plans {
            let mut hasher = Sha256::new();
            sources
                .for_each_slice_chunk(
                    &plan.source.slice,
                    &self.descriptors,
                    &self.locations,
                    |chunk| {
                        hasher.update(chunk);
                        Ok(())
                    },
                )
                .map_err(|error| match error {
                    Error::Container(message) => {
                        Error::Container(format!("frontend asset {}: {message}", plan.name))
                    }
                    Error::Manifest(message) => {
                        Error::Manifest(format!("frontend asset {}: {message}", plan.name))
                    }
                    other => other,
                })?;
            let actual: [u8; 32] = hasher.finalize().into();
            if actual != plan.sha256 {
                return Err(Error::Container(format!(
                    "asset {}: sha256 mismatch (expected {}, got {})",
                    plan.name,
                    hex::encode(plan.sha256),
                    hex::encode(actual)
                )));
            }
        }
        Ok(())
    }

    /// Hash every unique stored payload, one worker per core on a foreground
    /// pass.
    ///
    /// The payloads are independent: each is named by its own signed
    /// descriptor id and the package-wide memo
    /// ([`PayloadDigests`]) makes a duplicate key wait for one hash instead of
    /// reading it twice. A paced (deferred) pass stays single-reader so a boot
    /// or request never queues behind several background readers.
    fn verify_stored_payload_jobs(
        &self,
        sources: &mut Sources,
        jobs: Vec<(Vec<u8>, StepScope)>,
    ) -> Result<()> {
        if jobs.is_empty() {
            return Ok(());
        }
        let workers = if sources.pacing.is_none() {
            self.pass_workers(jobs.len())
        } else {
            1
        };
        if workers <= 1 {
            for (id, scope) in jobs {
                let descriptors = self.descriptors_for_scope(scope)?;
                sources
                    .verify_descriptor(&id, descriptors, &self.locations)
                    .map_err(|error| self.name_stored_error(scope, &id, error))?;
            }
            return Ok(());
        }
        let next = AtomicUsize::new(0);
        let failure: Mutex<Option<(usize, Error)>> = Mutex::new(None);
        let mut workers_done: Vec<Sources> = Vec::with_capacity(workers);
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..workers)
                .map(|_| {
                    scope.spawn(|| -> Option<Sources> {
                        let mut worker = match self.new_sources() {
                            Ok(sources) => sources,
                            Err(error) => {
                                let mut slot = failure
                                    .lock()
                                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                                if slot.is_none() {
                                    *slot = Some((0, error));
                                }
                                return None;
                            }
                        };
                        loop {
                            let index = next.fetch_add(1, Ordering::Relaxed);
                            let Some((id, job_scope)) = jobs.get(index) else {
                                break;
                            };
                            let descriptors = match self.descriptors_for_scope(*job_scope) {
                                Ok(descriptors) => descriptors,
                                Err(error) => {
                                    let error = self.name_stored_error(*job_scope, id, error);
                                    Self::record_parallel_failure(&failure, index, error);
                                    break;
                                }
                            };
                            if let Err(error) = worker
                                .verify_descriptor(id, descriptors, &self.locations)
                                .map_err(|error| self.name_stored_error(*job_scope, id, error))
                            {
                                Self::record_parallel_failure(&failure, index, error);
                                break;
                            }
                        }
                        Some(worker)
                    })
                })
                .collect();
            for handle in handles {
                if let Ok(Some(worker)) = handle.join() {
                    workers_done.push(worker);
                }
            }
        });
        for worker in &workers_done {
            sources.absorb(worker);
        }
        let failure = failure
            .into_inner()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some((_, error)) = failure {
            return Err(error);
        }
        Ok(())
    }

    /// Keep the lowest job index's refusal so a package with several damaged
    /// payloads names the same one a sequential pass would.
    pub(super) fn record_parallel_failure(
        failure: &Mutex<Option<(usize, Error)>>,
        index: usize,
        error: Error,
    ) {
        let mut slot = failure
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if slot.as_ref().is_none_or(|(seen, _)| index < *seen) {
            *slot = Some((index, error));
        }
    }

    /// `0` means auto: one worker per available CPU, never more than one per
    /// job. A test or a constrained host can pin the count.
    pub(super) fn pass_workers(&self, jobs: usize) -> usize {
        let configured = self.hash_workers.load(Ordering::Relaxed);
        let auto = std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1);
        let workers = if configured == 0 { auto } else { configured };
        workers.min(jobs).max(1)
    }

    /// Attribute one stored-data failure to the rank that owns the payload,
    /// preserving the refusal's own type. A rank-scoped slice or resource
    /// names its rank; package-scoped ones keep their original message.
    pub(super) fn name_stored_error(&self, scope: StepScope, id: &[u8], error: Error) -> Error {
        let StepScope::Rank(rank) = scope else {
            return error;
        };
        let prefix = format!("rank {rank} payload {}: ", hex::encode(id));
        match error {
            Error::Manifest(message) => Error::Manifest(format!("{prefix}{message}")),
            Error::Container(message) => Error::Container(format!("{prefix}{message}")),
            Error::Crypto(message) => Error::Crypto(format!("{prefix}{message}")),
            other => other,
        }
    }

    /// Write one planned step into the synthetic image at its planned offset.
    /// A resource range is decompressed here, so its compressed chunk chain,
    /// single zstd frame and decoded length are re-checked immediately before
    /// its bytes are published. Assets re-check their independently signed
    /// digest the same way.
    ///
    /// Only called by [`Payload2::ensure_range`], after authentication has
    /// already verified the same bytes; a step's completion bit is set only
    /// once its bytes are fully written, so a failure never leaves a
    /// half-written step readable.
    pub(super) fn write_step(&self, index: usize, sources: &mut Sources, out: &mut File) -> Result<()> {
        let step = &self.steps[index];
        out.seek(SeekFrom::Start(step.offset))?;
        let descriptors = self.descriptors_for_scope(step.scope)?;
        let written =
            match &step.op {
            MaterializeOp::Slice(source) => {
                sources.copy_slice(&source.slice, descriptors, &self.locations, out)?;
                step.size
            }
            MaterializeOp::Resource(resource_index) => {
                let body = self.body_for_scope(step.scope)?;
                let resource = body.resources.get(*resource_index).ok_or_else(|| {
                    Error::Manifest("resource plan index is out of range".into())
                })?;
                let plain = sources
                    .decompress_resource(resource, descriptors, &self.locations)
                    .map_err(|error| match error {
                        Error::Container(message)
                            if !message.starts_with("executable resource") =>
                        {
                            Error::Container(format!(
                                "executable resource {}: {message}",
                                resource.resource_id
                            ))
                        }
                        other => other,
                    })?;
                out.write_all(&plain)?;
                plain.len() as u64
            }
            MaterializeOp::Asset(asset_index) => {
                let plan = self.asset_plans.get(*asset_index).ok_or_else(|| {
                    Error::Manifest("asset plan index is out of range".into())
                })?;
                let mut bytes = Vec::new();
                sources.copy_slice_into(
                    &plan.source.slice,
                    &self.descriptors,
                    &self.locations,
                    &mut bytes,
                )?;
                let actual = sha256(&bytes);
                if actual != plan.sha256 {
                    return Err(Error::Container(format!(
                        "asset {}: sha256 mismatch (expected {}, got {})",
                        plan.name,
                        hex::encode(plan.sha256),
                        hex::encode(actual)
                    )));
                }
                out.write_all(&bytes)?;
                bytes.len() as u64
            }
        };
        if written != step.size {
            return Err(Error::Container(format!(
                "synthetic payload step {} wrote {written} B but the signed layout declares {} B",
                step.file, step.size
            )));
        }
        out.flush()?;
        Ok(())
    }
}

/// `GraphIndex.flags` validation: the official package validator accepts only
/// bits `0x1` (AUTO_FREE_ON_LAUNCH) and `0x8`
/// (`helios/src/runtime_package/format.rs:490-497`) and passes the word
/// verbatim to `cuGraphInstantiateWithFlags` (`mod.rs:1011-1014`).
pub(super) fn validate_graph_flags(name: &str, flags: u64) -> Result<()> {
    if flags & !9 != 0 {
        return Err(Error::Manifest(format!(
            "graph {name} declares instantiate flags {flags:#x}; the official format admits only \
             bits 0x1 and 0x8"
        )));
    }
    Ok(())
}


/// Occupied bytes of one prepared-weight view, using the same shape/stride rule
/// as the format-4/6 rank plan. A zero axis is not a tensor; a shape/stride
/// length mismatch or arithmetic overflow is refused.
pub(super) fn prepared_view_bytes(
    name: &str,
    shape: &[u64],
    stride: &[u64],
    element_bytes: u64,
) -> Result<u64> {
    if element_bytes == 0 || shape.is_empty() || shape.contains(&0) {
        return Err(Error::Manifest(format!(
            "prepared weight {name:?} has no representable extent (shape {shape:?}, \
             element_bytes {element_bytes})"
        )));
    }
    if !stride.is_empty() && stride.len() != shape.len() {
        return Err(Error::Manifest(format!(
            "prepared weight {name:?} has {} shape axes but {} strides",
            shape.len(),
            stride.len()
        )));
    }
    let overflow = || Error::Manifest(format!("prepared weight {name:?} extent overflows u64"));
    let elements = if stride.is_empty() {
        shape
            .iter()
            .try_fold(1u64, |acc, dim| acc.checked_mul(*dim))
            .ok_or_else(overflow)?
    } else {
        shape
            .iter()
            .zip(stride)
            .try_fold(1u64, |acc, (dim, step)| {
                let span = dim.saturating_sub(1).checked_mul(*step)?;
                acc.checked_add(span)
            })
            .ok_or_else(overflow)?
    };
    elements.checked_mul(element_bytes).ok_or_else(overflow)
}

pub(super) fn validate_prepared_catalog(rank: &Rank, extents: &BTreeMap<&str, u64>) -> Result<()> {
    let Some(catalog) = rank.prepared_weights.as_ref() else {
        return Ok(());
    };
    if catalog.version != 1 {
        return Err(Error::Manifest(format!(
            "rank {} prepared-weight catalog version {} is unsupported; expected 1",
            rank.rank, catalog.version
        )));
    }
    let mut names = BTreeSet::new();
    for (index, view) in catalog.views.iter().enumerate() {
        if view.name.is_empty() || !names.insert(view.name.as_str()) {
            return Err(Error::Manifest(format!(
                "rank {} prepared weight {index} has an empty or duplicate name",
                rank.rank
            )));
        }
        // `group`, `dtype` and `layout_type` are producer metadata strings;
        // upstream packages leave them empty when the catalog carries only
        // storage provenance. The binding is still complete because name,
        // element width, shape/stride extent, allocation index and byte range
        // are all signed and checked below.
        let _ = (&view.group, &view.dtype, &view.layout_type);
        if view.element_bytes == 0
            || view.element_bytes > 16
            || !u64::from(view.element_bytes).is_power_of_two()
        {
            return Err(Error::Manifest(format!(
                "rank {} prepared weight {:?} element_bytes {} is not a packed scalar width",
                rank.rank, view.name, view.element_bytes
            )));
        }
        let expected = prepared_view_bytes(
            &view.name,
            &view.shape,
            &view.stride,
            u64::from(view.element_bytes),
        )?;
        if view.nbytes != expected {
            return Err(Error::Manifest(format!(
                "rank {} prepared weight {:?} declares {} B but its shape/stride extent is {expected} B",
                rank.rank, view.name, view.nbytes
            )));
        }
        let allocation = rank.allocations.get(view.allocation).ok_or_else(|| {
            Error::Manifest(format!(
                "rank {} prepared weight {:?} names allocation index {} but the rank declares {}",
                rank.rank,
                view.name,
                view.allocation,
                rank.allocations.len()
            ))
        })?;
        let extent = *extents.get(allocation.name.as_str()).ok_or_else(|| {
            Error::Manifest(format!(
                "rank {} prepared weight {:?} names allocation {:?} with no extent",
                rank.rank, view.name, allocation.name
            ))
        })?;
        let end = view.offset.checked_add(view.nbytes).ok_or_else(|| {
            Error::Manifest(format!(
                "rank {} prepared weight {:?} offset overflows u64",
                rank.rank, view.name
            ))
        })?;
        if view.nbytes == 0 || end > extent {
            return Err(Error::Manifest(format!(
                "rank {} prepared weight {:?} range {}+{} B exceeds allocation {:?} ({extent} B)",
                rank.rank, view.name, view.offset, view.nbytes, allocation.name
            )));
        }
        for source in &view.sources {
            if source.ranges.is_empty() && source.pieces.is_empty() {
                return Err(Error::Manifest(format!(
                    "rank {} prepared weight {:?} has a source with neither ranges nor pieces",
                    rank.rank, view.name
                )));
            }
            for piece in &source.pieces {
                if (!piece.extents.is_empty()
                    && (piece.extents.len() != piece.source_strides.len()
                        || piece.extents.len() != piece.destination_strides.len()))
                    || piece.contiguous_bytes == 0
                {
                    return Err(Error::Manifest(format!(
                        "rank {} prepared weight {:?} source piece has inconsistent extents/strides",
                        rank.rank, view.name
                    )));
                }
                let cells = piece
                    .extents
                    .iter()
                    .try_fold(1u64, |acc, dim| acc.checked_mul(*dim))
                    .ok_or_else(|| {
                        Error::Manifest(format!(
                            "rank {} prepared weight {:?} source piece extent overflows u64",
                            rank.rank, view.name
                        ))
                    })?;
                let piece_bytes = cells.checked_mul(piece.contiguous_bytes).ok_or_else(|| {
                    Error::Manifest(format!(
                        "rank {} prepared weight {:?} source piece bytes overflow u64",
                        rank.rank, view.name
                    ))
                })?;
                let destination_end = piece
                    .destination_offset
                    .checked_add(piece_bytes)
                    .ok_or_else(|| {
                        Error::Manifest(format!(
                            "rank {} prepared weight {:?} source piece overflows u64",
                            rank.rank, view.name
                        ))
                    })?;
                let source_end = piece
                    .source_offset
                    .checked_add(piece_bytes)
                    .ok_or_else(|| {
                        Error::Manifest(format!(
                            "rank {} prepared weight {:?} source offset overflows u64",
                            rank.rank, view.name
                        ))
                    })?;
                if destination_end > view.nbytes {
                    return Err(Error::Manifest(format!(
                        "rank {} prepared weight {:?} source piece ends at {destination_end} B \
                         outside the {} B view",
                        rank.rank, view.name, view.nbytes
                    )));
                }
                if source_end < piece.source_offset {
                    return Err(Error::Manifest(format!(
                        "rank {} prepared weight {:?} source piece underflows u64",
                        rank.rank, view.name
                    )));
                }
            }
            let _ = source.concatenation_axis;
            let _ = &source.tensor;
        }
    }
    let mut unavailable = BTreeSet::new();
    for name in &catalog.unavailable {
        if name.is_empty() || !unavailable.insert(name.as_str()) {
            return Err(Error::Manifest(format!(
                "rank {} prepared-weight unavailable list repeats an empty or duplicate name",
                rank.rank
            )));
        }
    }
    Ok(())
}

/// Structural checks the official reader performs on a rank body before any
/// payload or device work. Ember's loader relies on these: an unaligned
/// allocation address, a cubin that names a graph, a graph that names a cubin,
/// a zero-node graph or a duplicated resource id would otherwise reach the
/// mapper or the graph decoder as untrusted placement data.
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
    let mut allocation_names = BTreeSet::new();
    let mut extents: BTreeMap<&str, u64> = BTreeMap::new();
    for allocation in &rank.allocations {
        if allocation.name.is_empty() || !allocation_names.insert(allocation.name.as_str()) {
            return Err(Error::Manifest(
                "allocation names must be nonempty and unique".into(),
            ));
        }
        if !allocation.alignment.is_power_of_two() {
            return Err(Error::Manifest(format!(
                "allocation {} alignment {} is not a power of two",
                allocation.name, allocation.alignment
            )));
        }
        let extent = match allocation.sizing {
            None => allocation.nbytes,
            Some(sizing) => {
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
                sizing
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
                    })?
            }
        };
        if extent == 0 {
            return Err(Error::Manifest(format!(
                "allocation {} has no extent",
                allocation.name
            )));
        }
        if let Some(address) = allocation.address {
            if address == 0 || address % allocation.alignment != 0 {
                return Err(Error::Manifest(format!(
                    "allocation {} address {address:#x} is not aligned to {}",
                    allocation.name, allocation.alignment
                )));
            }
            if allocation.memory == Memory::MappedHost
                && (extent % 4096 != 0 || address % 4096 != 0)
            {
                return Err(Error::Manifest(format!(
                    "allocation {} mapped-host span must cover complete pages",
                    allocation.name
                )));
            }
        } else if allocation.memory == Memory::MappedHost || allocation.memory == Memory::Peer {
            return Err(Error::Manifest(format!(
                "allocation {} has no recorded address for its memory kind",
                allocation.name
            )));
        }
        extents.insert(allocation.name.as_str(), extent);
    }
    validate_prepared_catalog(rank, &extents)?;

    let mut ranges: BTreeMap<&str, Vec<(u64, u64)>> = BTreeMap::new();
    for initializer in &rank.initializers {
        let extent = *extents
            .get(initializer.allocation.as_str())
            .ok_or_else(|| {
                Error::Manifest(format!(
                    "initializer names allocation {:?} which the rank does not declare",
                    initializer.allocation
                ))
            })?;
        if !matches!(initializer.source.role, 1..=3) {
            return Err(Error::Manifest(format!(
                "initializer in {:?} uses unknown payload role {} (weights, tuned weights or \
                 initial state)",
                initializer.allocation, initializer.source.role
            )));
        }
        let end = initializer
            .destination_offset
            .checked_add(initializer.source.slice.nbytes)
            .ok_or_else(|| {
                Error::Manifest(format!(
                    "initializer in {:?} destination overflows u64",
                    initializer.allocation
                ))
            })?;
        if end > extent || end == initializer.destination_offset {
            return Err(Error::Manifest(format!(
                "initializer in {:?} ends at {end} B, outside its {extent} B allocation",
                initializer.allocation
            )));
        }
        ranges
            .entry(initializer.allocation.as_str())
            .or_default()
            .push((initializer.destination_offset, end));
    }
    for (name, mut spans) in ranges {
        spans.sort_unstable();
        if spans.windows(2).any(|pair| pair[1].0 < pair[0].1) {
            return Err(Error::Manifest(format!("initializers for {name} overlap")));
        }
    }
    let mut resource_ids = BTreeSet::new();
    let mut kinds = Vec::with_capacity(rank.resources.len());
    for resource in &rank.resources {
        if resource.resource_id == 0 || !resource_ids.insert(resource.resource_id) {
            return Err(Error::Manifest(
                "executable resource ids must be nonzero and unique".into(),
            ));
        }
        if !matches!(resource.kind, 1 | 2) {
            return Err(Error::Manifest(format!(
                "executable resource {} declares unknown kind {}",
                resource.resource_id, resource.kind
            )));
        }
        kinds.push(resource.kind);
    }
    let mut module_names = BTreeSet::new();
    for module in &rank.modules {
        if module.name.is_empty() || !module_names.insert(module.name.as_str()) {
            return Err(Error::Manifest(
                "module names must be nonempty and unique".into(),
            ));
        }
        if kinds.get(module.cubin as usize) != Some(&1) {
            return Err(Error::Manifest(format!(
                "module {} cubin reference {} is not a cubin resource",
                module.name, module.cubin
            )));
        }
        let mut symbols = BTreeSet::new();
        for global in &module.globals {
            if global.symbol.is_empty() || !symbols.insert(global.symbol.as_str()) {
                return Err(Error::Manifest(format!(
                    "module {} global symbols must be nonempty and unique",
                    module.name
                )));
            }
            if global.contents.role != 3 {
                return Err(Error::Manifest(format!(
                    "module {} global {:?} must use the initial-state role",
                    module.name, global.symbol
                )));
            }
            if global.nbytes == 0 || global.contents.slice.nbytes != global.nbytes {
                return Err(Error::Manifest(format!(
                    "module {} global {:?} declares {} B but its payload slice carries {} B",
                    module.name, global.symbol, global.nbytes, global.contents.slice.nbytes
                )));
            }
        }
    }
    for function in &rank.functions {
        if !module_names.contains(function.module.as_str()) {
            return Err(Error::Manifest(format!(
                "function {:?} names an absent module {:?}",
                function.symbol, function.module
            )));
        }
        if function.symbol.is_empty() || function.parameter_sizes.len() > 128 {
            return Err(Error::Manifest(format!(
                "function {:?} has an invalid symbol or too many parameters",
                function.symbol
            )));
        }
    }
    let mut graph_names = BTreeSet::new();
    for graph in &rank.graphs {
        if graph.name.is_empty() || !graph_names.insert(graph.name.as_str()) {
            return Err(Error::Manifest(
                "graph names must be nonempty and unique".into(),
            ));
        }
        if kinds.get(graph.resource as usize) != Some(&2) {
            return Err(Error::Manifest(format!(
                "graph {} resource reference {} is not a graph resource",
                graph.name, graph.resource
            )));
        }
        if graph.node_count == 0 {
            return Err(Error::Manifest(format!(
                "graph {} has no nodes",
                graph.name
            )));
        }
    }
    if rank.graphs.is_empty() || rank.allocations.is_empty() {
        return Err(Error::Manifest("rank has no graphs or allocations".into()));
    }
    Ok(())
}
/// Bytes of the continuation/state pool.
///
/// `Execution.buffers` names it `state_pool` and its `nbytes` is the mapped
/// size the runtime uses (37 rows on the real E2B package even though the
/// serving contract declares 36). Only when no such buffer exists does the
/// state-row-sized allocation supply `unit_bytes * state_rows`.
/// The extent a validated `Allocation` reserves, applying upstream's
/// runtime-sized (`Sizing`) rules. `Sizing.maximum` is a capacity bound, so the
/// declared extent is `unit_bytes * maximum` rounded up to the alignment.
pub(super) fn allocation_extent(allocation: &Allocation) -> Result<u64> {
    match &allocation.sizing {
        Some(sizing) => {
            if allocation.nbytes != 0
                || allocation.address.is_none()
                || !allocation.relocations.is_empty()
                || allocation.memory != Memory::Device
                || !matches!(sizing.capacity, 0 | 1)
                || sizing.unit_bytes == 0
                || sizing.maximum == 0
            {
                return Err(Error::Manifest(format!(
                    "allocation {} declares an invalid runtime-sized allocation",
                    allocation.name
                )));
            }
            let bytes = sizing
                .unit_bytes
                .checked_mul(sizing.maximum)
                .ok_or_else(|| Error::Manifest("runtime-sized allocation overflow".into()))?;
            bytes
                .div_ceil(allocation.alignment)
                .checked_mul(allocation.alignment)
                .ok_or_else(|| Error::Manifest("runtime-sized allocation extent overflow".into()))
        }
        None => Ok(allocation.nbytes),
    }
}
/// One expanded derivation destination run.
pub(super) enum DerivationSource {
    Fill(usize),
    Copy {
        operation: usize,
        source_offset: u64,
    },
}
/// Expand one derivation into destination runs and require them to tile the
/// signed target exactly. Equivalent to upstream `derivation::prepare_runs`:
/// no gaps, no overlaps, at most two outer axes, bounded run count.
pub(super) fn expand_derivation(
    derivation: &Derivation,
    length: u64,
) -> Result<Vec<(u64, u64, DerivationSource)>> {
    const MAX_OPERATIONS: usize = 1 << 20;
    const MAX_RUNS: usize = 1 << 22;
    if derivation.operations.is_empty() {
        return Err(Error::Manifest(
            "payload-derivations: derivation has no operations".into(),
        ));
    }
    if derivation.operations.len() > MAX_OPERATIONS {
        return Err(Error::Manifest(
            "payload-derivations: derivation exceeds its operation limit".into(),
        ));
    }
    let mut runs: Vec<(u64, u64, DerivationSource)> = Vec::new();
    for (operation_index, operation) in derivation.operations.iter().enumerate() {
        match operation {
            DerivationOp::Fill {
                destination_offset,
                length: fill_length,
                pattern,
            } => {
                if *fill_length == 0 || pattern.is_empty() || pattern.len() > 4096 {
                    return Err(Error::Manifest(
                        "payload-derivations: invalid derivation fill".into(),
                    ));
                }
                let end = destination_offset
                    .checked_add(*fill_length)
                    .ok_or_else(|| {
                        Error::Manifest("payload-derivations: fill destination overflow".into())
                    })?;
                if end > length {
                    return Err(Error::Manifest(
                        "payload-derivations: derivation fill exceeds the target payload".into(),
                    ));
                }
                if runs.len() >= MAX_RUNS {
                    return Err(Error::Manifest(
                        "payload-derivations: derivation exceeds its run limit".into(),
                    ));
                }
                runs.push((
                    *destination_offset,
                    *fill_length,
                    DerivationSource::Fill(operation_index),
                ));
            }
            DerivationOp::Copy {
                source_offset,
                destination_offset,
                contiguous,
                extents,
                source_strides,
                destination_strides,
                ..
            } => {
                if *contiguous == 0
                    || extents.len() > 2
                    || source_strides.len() != extents.len()
                    || destination_strides.len() != extents.len()
                {
                    return Err(Error::Manifest(
                        "payload-derivations: invalid derivation copy".into(),
                    ));
                }
                let mut count = 1u64;
                for axis in extents {
                    if *axis == 0 {
                        return Err(Error::Manifest(
                            "payload-derivations: derivation copy axis must not be empty".into(),
                        ));
                    }
                    count = count.checked_mul(*axis).ok_or_else(|| {
                        Error::Manifest("payload-derivations: copy run count overflow".into())
                    })?;
                }
                if runs.len() as u64 + count > MAX_RUNS as u64 {
                    return Err(Error::Manifest(
                        "payload-derivations: derivation exceeds its run limit".into(),
                    ));
                }
                let mut indexes = vec![0u64; extents.len()];
                loop {
                    let mut source = *source_offset;
                    let mut destination = *destination_offset;
                    for (axis_index, index) in indexes.iter().enumerate() {
                        source = source
                            .checked_add(index.checked_mul(source_strides[axis_index]).ok_or_else(
                                || {
                                    Error::Manifest(
                                        "payload-derivations: copy source stride overflow".into(),
                                    )
                                },
                            )?)
                            .ok_or_else(|| {
                                Error::Manifest("payload-derivations: copy source overflow".into())
                            })?;
                        destination = destination
                            .checked_add(
                                index
                                    .checked_mul(destination_strides[axis_index])
                                    .ok_or_else(|| {
                                        Error::Manifest(
                                            "payload-derivations: copy destination stride overflow"
                                                .into(),
                                        )
                                    })?,
                            )
                            .ok_or_else(|| {
                                Error::Manifest(
                                    "payload-derivations: copy destination overflow".into(),
                                )
                            })?;
                    }
                    source.checked_add(*contiguous).ok_or_else(|| {
                        Error::Manifest("payload-derivations: copy source extent overflow".into())
                    })?;
                    let end = destination.checked_add(*contiguous).ok_or_else(|| {
                        Error::Manifest(
                            "payload-derivations: copy destination extent overflow".into(),
                        )
                    })?;
                    if end > length {
                        return Err(Error::Manifest(
                            "payload-derivations: derivation destination exceeds the target payload"
                                .into(),
                        ));
                    }
                    runs.push((
                        destination,
                        *contiguous,
                        DerivationSource::Copy {
                            operation: operation_index,
                            source_offset: source,
                        },
                    ));
                    let mut axis_index = 0;
                    while axis_index < extents.len() {
                        indexes[axis_index] += 1;
                        if indexes[axis_index] < extents[axis_index] {
                            break;
                        }
                        indexes[axis_index] = 0;
                        axis_index += 1;
                    }
                    if axis_index == extents.len() {
                        break;
                    }
                }
            }
        }
    }
    runs.sort_by_key(|run| run.0);
    let mut cursor = 0u64;
    for (destination, count, _) in &runs {
        if *destination != cursor {
            return Err(Error::Manifest(
                "payload-derivations: destination ranges overlap or leave a gap".into(),
            ));
        }
        cursor = cursor
            .checked_add(*count)
            .ok_or_else(|| Error::Manifest("payload-derivations: destination overflow".into()))?;
    }
    if cursor != length {
        return Err(Error::Manifest(
            "payload-derivations: derivation does not cover its target exactly".into(),
        ));
    }
    Ok(runs)
}
/// Adapt payload-2 execution rows into the scheduler layout every consumer
/// reads.
///
/// The row's own fields (name, byte capacity, dtype, shape, strides) cross
/// unchanged. The backing needs one rule:
///
/// * an explicit offset is a device address;
/// * an absent offset on a `kv-*` allocation is the runtime-sized plane
///   selector (`Backing::Kv`), which becomes `arena_selector`;
/// * every other absent offset stays `Backing::Device{offset: 0}`.
///
/// The last arm is deliberately not the format-6 reader's `Backing::Other`.
/// `RequestFrame::address` reports only `Device`; a payload-2 package whose
/// `frame_index`/`completion_records` row is at offset 0 worked because the
/// adapter defaulted the missing offset to zero. Format-6 packages carry
/// `Other` there and resolve it through `LoadPlan`, but switching payload-2 to
/// that shape would change `RequestFrame::address` for every offset-0 row.
/// `LoadPlan::build` gives both shapes the same `BufferBinding`.
///
/// Collapsing *all* absent offsets to `Device` is the defect this function
/// fixes: a `kv-*` allocation with `nbytes == 0` then has no capacity row, so
/// the declared-plane mapper sees zero bytes.
pub(super) fn scheduler_buffers(execution: &Execution) -> Vec<SchedulerBuffer> {
    execution
        .buffers
        .iter()
        .map(|buffer| SchedulerBuffer {
            name: buffer.name.clone(),
            capacity: buffer.nbytes,
            dtype: buffer.dtype.clone(),
            shape: buffer.shape.clone(),
            layout: buffer.strides.clone(),
            backing: match &buffer.reference {
                Some(reference) => match reference.offset {
                    Some(offset) => Backing::Device {
                        device: reference.allocation.clone(),
                        offset,
                    },
                    None if reference.allocation.starts_with("kv-") => Backing::Kv {
                        selector: reference.allocation.clone(),
                    },
                    None => Backing::Device {
                        device: reference.allocation.clone(),
                        offset: 0,
                    },
                },
                None => Backing::Other {
                    name: String::new(),
                    extra: Vec::new(),
                },
            },
        })
        .collect()
}
pub(super) fn state_pool_bytes(
    execution: &Execution,
    allocations: &[Allocation],
    state_rows: u64,
) -> Result<u64> {
    if let Some(buffer) = execution.buffers.iter().find(|b| b.name == "state_pool") {
        return Ok(buffer.nbytes);
    }
    let sized: Vec<&Allocation> = allocations
        .iter()
        .filter(|a| {
            a.sizing
                .is_some_and(|s| s.capacity == 0 && s.unit_bytes > 0)
        })
        .collect();
    let pick: Option<&Allocation> = sized
        .iter()
        .copied()
        .find(|a| matches!(a.name.as_str(), "state_pool" | "continuations"))
        .or_else(|| (sized.len() == 1).then(|| sized[0]));
    let Some(allocation) = pick else {
        return Ok(0);
    };
    let sizing = allocation.sizing.expect("filtered above");
    if state_rows == 0 {
        return Err(Error::Manifest(format!(
            "allocation {} is sized in state_rows but the serving contract declares \
             state_rows=0 (Sizing.maximum is {})",
            allocation.name, sizing.maximum
        )));
    }
    if state_rows > sizing.maximum {
        return Err(Error::Manifest(format!(
            "allocation {} needs {state_rows} state rows but its Sizing.maximum is {}",
            allocation.name, sizing.maximum
        )));
    }
    sizing.unit_bytes.checked_mul(state_rows).ok_or_else(|| {
        Error::Manifest(format!(
            "allocation {}: {} x {state_rows} overflows u64 (Sizing.maximum is {})",
            allocation.name, sizing.unit_bytes, sizing.maximum
        ))
    })
}
/// The ABI / prepared-contract gate. ABI 6 and ABI 5 pair with contract 3 and
/// ABI 4 pairs with contract 2; anything else names the offending version.
pub(super) fn check_versions(abi: u32, contract: u32) -> Result<()> {
    if matches!((abi, contract), (6, 3) | (5, 3) | (4, 2)) {
        return Ok(());
    }
    if !matches!(abi, 4..=6) {
        return Err(Error::Unsupported {
            feature: "execution-abi",
            detail: format!(
                "unsupported execution ABI {abi}; this runtime requires ABI 6 or 5 with prepared \
                 model contract 3 (or ABI 4 with contract 2); re-export the model package"
            ),
        });
    }
    if !matches!(contract, 2 | 3) {
        return Err(Error::Unsupported {
            feature: "model-contract",
            detail: format!(
                "unsupported prepared model contract version {contract}; this runtime requires 3"
            ),
        });
    }
    Err(Error::Unsupported {
        feature: "execution-contract-pair",
        detail: format!(
            "execution ABI {abi} requires prepared model contract {}; the package declares \
             contract {contract}",
            if abi == 4 { 2 } else { 3 }
        ),
    })
}
// ------------------------------------------------------------------ preflight
/// Reject an image profile the processor cannot run. The frontend processors
/// otherwise fall back to default bounds or silently clamp a zero axis, which
/// turns a malformed declaration into wrong pixels instead of a refusal.
pub(super) fn validate_frontend_image(image: Option<crate::contract::ImageSettings>) -> Result<()> {
    let Some(image) = image else {
        return Ok(());
    };
    // Presence, not a non-zero value, decides whether the arm is validated.
    if let Some(qwen) = image.qwen {
        qwen.validate().map_err(Error::Manifest)?;
    }
    if let Some(profile) = image.patch_merge {
        profile.validate().map_err(Error::Manifest)?;
    }
    if let Some(profile) = image.gemma4_v6 {
        profile.validate().map_err(Error::Manifest)?;
    }
    if let Some(profile) = image.gemma4 {
        if profile.patch == 0 || profile.pool == 0 || profile.max_soft_tokens == 0 {
            return Err(Error::Manifest(format!(
                "invalid Gemma 4 image settings: patch {}, pool {}, max_soft_tokens {}",
                profile.patch, profile.pool, profile.max_soft_tokens
            )));
        }
    }
    if let Some(profile) = image.siglip {
        if profile.image_size == 0 || profile.patch == 0 || profile.image_seq_length == 0 {
            return Err(Error::Manifest(format!(
                "invalid SigLIP image settings: image_size {}, patch {}, image_seq_length {}",
                profile.image_size, profile.patch, profile.image_seq_length
            )));
        }
    }
    if let Some(profile) = image.deepseek_row_major {
        profile.validate().map_err(Error::Manifest)?;
    }
    Ok(())
}
/// The execution and semantic catalogs must use operation names this build
/// knows. Upstream rejects an unknown `ExecutionGraph.kind`, a sampling mode
/// other than `general`, and every reserved `GraphOperation`; accepting them
/// would leave a package that boots but silently has no executable graph for
/// its declared operation.
pub(super) fn validate_execution_shape(
    directory: &Directory,
    contract: &SemanticContract,
    input_frame_bytes: u64,
) -> Result<()> {
    const KINDS: [&str; 10] = [
        "init",
        "restore",
        "snapshot",
        "prefill",
        "scored_prefill",
        "decode",
        "speculative",
        "mixed",
        "resume",
        "vision",
    ];
    if input_frame_bytes == 0 || !input_frame_bytes.is_multiple_of(8) {
        return Err(Error::Manifest(format!(
            "input frame is {input_frame_bytes} B; it must be a positive multiple of eight"
        )));
    }
    let scheduler = directory
        .scheduler
        .as_ref()
        .ok_or_else(|| Error::Manifest("execution manifest carries no scheduler layout".into()))?;
    let mut graph_names = BTreeSet::new();
    for graph in &scheduler.graphs {
        if graph.name.is_empty() || !graph_names.insert(graph.name.as_str()) {
            return Err(Error::Manifest(
                "execution graph names must be nonempty and unique".into(),
            ));
        }
        if !KINDS.contains(&graph.kind.as_str()) {
            return Err(Error::Manifest(format!(
                "execution graph {} declares unsupported kind {:?}",
                graph.name, graph.kind
            )));
        }
        if graph.sampling_mode != "general" {
            return Err(Error::Manifest(format!(
                "execution graph {} declares unsupported sampling mode {:?}",
                graph.name, graph.sampling_mode
            )));
        }
        // ABI 5/ABI 6 with contract 3 describes the complete speculative
        // operation in the execution row itself: the name is only a locator,
        // the descriptor is the signed geometry. Require them to agree so a
        // graph cannot be selected by a name the package did not prepare.
        if matches!(scheduler.abi_version, 5 | 6)
            && contract.version == 3
            && graph.kind == "speculative"
        {
            let spec = crate::mtp::SpecGraph::from_name(&graph.name).ok_or_else(|| {
                Error::Manifest(format!(
                    "speculative graph {} is not named speculative{{B}}x{{W}}[p{{P}}] or \
                     packed-speculative{{B}}x{{W}}-drafts{{D}}-tokens{{P}}",
                    graph.name
                ))
            })?;
            if graph.batch_capacity != spec.batch as u64
                || graph.token_capacity != spec.width as u64
                || graph.draft_tokens != Some(spec.drafts as u64)
                || graph.verify_tokens != Some(spec.width as u64)
                || graph.packed_token_capacity != spec.packed as u64
                || graph.speculation_enabled != Some(true)
                || graph.draft_source != 1
            {
                return Err(Error::Manifest(format!(
                    "speculative graph {} declares batch {} token {} drafts {:?} verify {:?} \
                     packed {} enabled {:?} source {}; the signed name requires batch {} token \
                     {} drafts {} verify {} packed {} enabled Some(true) source 1 (MTP)",
                    graph.name,
                    graph.batch_capacity,
                    graph.token_capacity,
                    graph.draft_tokens,
                    graph.verify_tokens,
                    graph.packed_token_capacity,
                    graph.speculation_enabled,
                    graph.draft_source,
                    spec.batch,
                    spec.width,
                    spec.drafts,
                    spec.width,
                    spec.packed
                )));
            }
            // Device prefix allocation is a property of the semantic binding,
            // not the name: a graph that stages `speculative_prefix_limits`
            // must declare exactly the confidence output it was captured with,
            // and one that stages exact `query_lengths` has none.
            let device_prefix = contract
                .graphs
                .iter()
                .find(|candidate| candidate.name == graph.name)
                .is_some_and(|candidate| {
                    candidate.inputs.iter().any(|input| {
                        input == crate::contract::SPECULATIVE_PREFIX_LIMIT_BUFFER
                    })
                });
            // Only a device-prefix binding makes the confidence output a
            // required part of the captured program. Host-allocated programs
            // keep whatever the producer declared; older ABI-5 packs may carry
            // a nonzero descriptor without binding the output.
            if device_prefix && graph.confidence_width != spec.drafts as u64 {
                return Err(Error::Manifest(format!(
                    "speculative graph {} binds speculative_prefix_limits and declares \
                     confidence_width {}; the captured {}-draft program requires {}",
                    graph.name, graph.confidence_width, spec.drafts, spec.drafts
                )));
            }
        }
    }
    let mut contract_names = BTreeSet::new();
    for graph in &contract.graphs {
        if graph.name.is_empty() || !contract_names.insert(graph.name.as_str()) {
            return Err(Error::Manifest(
                "prepared contract graph names must be nonempty and unique".into(),
            ));
        }
        if !matches!(graph.kind, 1..=9 | 12) {
            return Err(Error::Unsupported {
                feature: "graph-operation",
                detail: format!(
                    "graph {} declares GraphOperation {}; payload format 2 reserves 10, 11 \
                     and 13 (and 0 is unspecified)",
                    graph.name, graph.kind
                ),
            });
        }
        if contract.version == 3 && graph.kind == 8 && graph.draft_cursor.is_none() {
            return Err(Error::Manifest(format!(
                "speculative graph {} declares no draft completion cursor; an ABI 5/6 \
                 contract-3 complete operation must name the continuation state its commit reads",
                graph.name
            )));
        }
    }
    Ok(())
}
/// ABI 6 sizes its completion tables from `Execution.completion_token_capacity`
/// (field 7): a record row is `16 + T` words, `T` in `1..=8` (field 15's
/// verification width is also bounded by eight, and a row needs at least one
/// token slot). The row width is part of the signed geometry, so this validates
/// the optional completion buffers against the declared capacity and the lane
/// count rather than assuming the ABI-5 implicit `T = 8`.
///
/// ABI 4 and ABI 5 instead read a fixed-width completion row: the complete
/// 24-word record, or the legacy 8-word header-only row the dense reader also
/// accepts. Their declared row width is checked here as well, because a width
/// in `9..=23` would be read at the wrong stride -- the ABI-6 reader would
/// happily treat it as a shallow completion capacity -- so the boot refuses it
/// rather than misreading the table.
pub(super) fn validate_completion_geometry(
    directory: &Directory,
    completion_token_capacity: u64,
) -> Result<()> {
    let Some(scheduler) = directory.scheduler.as_ref() else {
        return Ok(());
    };
    let records = scheduler
        .buffers
        .iter()
        .find(|buffer| buffer.name == "completion_records");
    if scheduler.abi_version != 6 {
        let Some(records) = records else {
            return Ok(());
        };
        let width = records.shape.last().copied().unwrap_or(0);
        if width == 8 || width >= 24 {
            return Ok(());
        }
        return Err(Error::Manifest(format!(
            "completion_records declares dtype {:?} shape {:?}; ABI {} reads the completion table \
             as a 24-word record or an 8-word header-only row, not a {width}-word row",
            records.dtype, records.shape, scheduler.abi_version
        )));
    }
    let capacity = completion_token_capacity;
    if !(1..=8).contains(&capacity) {
        return Err(Error::Manifest(format!(
            "completion_token_capacity is {capacity}; an ABI 6 completion row is 16 + T words \
             for T in 1..=8"
        )));
    }
    let lanes = scheduler.concurrency.next_power_of_two();
    let Some(records) = records else {
        // Fixtures and ABI 6 packages that prepare no completion records are
        // not gated on their geometry.
        return Ok(());
    };
    // A speculative graph can only publish a round its table can hold: the
    // record's field 15 width is the graph's token capacity, and a `16 + T`
    // row has T slots. Refuse a wider captured program by name instead of
    // letting the first commit fail structurally.
    for graph in &scheduler.graphs {
        if graph.kind == "speculative" && graph.token_capacity > capacity {
            return Err(Error::Manifest(format!(
                "speculative graph {} verifies {} tokens; completion_token_capacity is {capacity}, \
                 so its completion row carries only {capacity} token slots",
                graph.name, graph.token_capacity
            )));
        }
    }
    let expected = [2, lanes, 16 + capacity];
    if records.dtype != "int64" || records.shape != expected {
        return Err(Error::Manifest(format!(
            "completion_records declares dtype {:?} shape {:?}; ABI 6 reads it as int64 shape \
             {:?}",
            records.dtype, records.shape, expected
        )));
    }
    if let Some(survival) = scheduler
        .buffers
        .iter()
        .find(|buffer| buffer.name == "completion_speculative_survival")
    {
        let expected = [2, lanes, capacity - 1];
        if !matches!(survival.dtype.as_str(), "float32" | "f32" | "float")
            || survival.shape != expected
        {
            return Err(Error::Manifest(format!(
                "completion_speculative_survival declares dtype {:?} shape {:?}; ABI 6 reads it \
                 as float32 shape {:?}",
                survival.dtype, survival.shape, expected
            )));
        }
    }
    if let Some(logprobs) = scheduler
        .buffers
        .iter()
        .find(|buffer| buffer.name == "completion_logprobs")
    {
        if logprobs.shape.len() != 4
            || logprobs.shape[0] != 2
            || logprobs.shape[1] != lanes
            || logprobs.shape[2] != capacity
            || logprobs.shape[3] == 0
        {
            return Err(Error::Manifest(format!(
                "completion_logprobs declares shape {:?}; ABI 6 reads it as four dimensions \
                 [2, {lanes}, {capacity}, fields] with a positive field count",
                logprobs.shape
            )));
        }
    }
    Ok(())
}
pub(super) fn referenced_tuning_graphs(directory: &Directory) -> Vec<String> {
    let Some(scheduler) = &directory.scheduler else {
        return Vec::new();
    };
    let referenced: HashSet<&str> = scheduler
        .graphs
        .iter()
        .flat_map(|g| g.tuned_bindings.iter().map(|b| b.tuning_graph.as_str()))
        .collect();
    scheduler
        .tuning_graphs
        .iter()
        .filter(|g| referenced.contains(g.name.as_str()))
        .map(|g| g.name.clone())
        .collect()
}
/// Port of Flare's `validate_tuning` and the contract-side tuning checks, then
/// the refusal to boot with a referenced startup producer.
pub(super) fn validate_tuning(directory: &Directory, contract: &SemanticContract) -> Result<()> {
    let scheduler = directory
        .scheduler
        .as_ref()
        .ok_or_else(|| Error::Manifest("execution manifest carries no scheduler layout".into()))?;
    let mut buffers: BTreeMap<&str, &SchedulerBuffer> = BTreeMap::new();
    for buffer in &scheduler.buffers {
        if buffer.name.is_empty() || buffers.insert(&buffer.name, buffer).is_some() {
            return Err(Error::Manifest(
                "buffer names must be nonempty and unique".into(),
            ));
        }
    }
    let buffer = |name: &str| -> Result<&SchedulerBuffer> {
        buffers
            .get(name)
            .copied()
            .ok_or_else(|| Error::Manifest(format!("tuning references unknown buffer {name}")))
    };
    let host_inputs: HashSet<&str> = scheduler
        .graphs
        .iter()
        .flat_map(|g| g.input_bindings.iter().map(|b| b.buffer.as_str()))
        .collect();
    let catalog: HashSet<&str> = directory.graphs.iter().map(|g| g.name.as_str()).collect();
    // Tuning producer names must be unique among serving graph names; the
    // catalog is checked separately because a producer is itself an executable
    // graph.
    let mut names: HashSet<&str> = scheduler.graphs.iter().map(|g| g.name.as_str()).collect();
    let mut producers: BTreeMap<&str, &str> = BTreeMap::new();
    let mut statuses: BTreeSet<&str> = BTreeSet::new();
    for graph in &scheduler.tuning_graphs {
        if graph.name.is_empty()
            || !names.insert(&graph.name)
            || graph.outputs.is_empty()
            || !catalog.contains(graph.name.as_str())
        {
            return Err(Error::Manifest(
                "tuning graphs require unique names and persistent outputs".into(),
            ));
        }
        let status = buffer(&graph.status_buffer)?;
        if status.dtype != "int32"
            || status.shape != [1]
            || status.layout != [1]
            || !statuses.insert(&graph.status_buffer)
        {
            return Err(Error::Manifest(
                "tuning status requires a unique int32[1] buffer".into(),
            ));
        }
        for output in &graph.outputs {
            buffer(output)?;
            if producers.insert(output, &graph.name).is_some() {
                return Err(Error::Manifest(
                    "tuning outputs require exactly one producer".into(),
                ));
            }
        }
    }
    for name in producers.keys().copied().chain(statuses.iter().copied()) {
        if host_inputs.contains(name) || RESERVED_TRANSPORT.contains(&name) {
            return Err(Error::Manifest(
                "tuning storage cannot overlap request transport storage".into(),
            ));
        }
    }
    if statuses.iter().any(|name| producers.contains_key(name)) {
        return Err(Error::Manifest(
            "tuning status cannot also be a tuning output".into(),
        ));
    }
    for graph in &scheduler.graphs {
        let mut bindings = HashSet::new();
        for binding in &graph.tuned_bindings {
            if !bindings.insert(&binding.buffer)
                || producers.get(binding.buffer.as_str()) != Some(&binding.tuning_graph.as_str())
            {
                return Err(Error::Manifest(
                    "tuned bindings must name their exact persistent output producer".into(),
                ));
            }
        }
    }
    // Contract side: tuning storage may not alias request inputs, cache views,
    // page tables, graph state or the pending/draft tokens.
    let protected: HashSet<&str> = producers
        .keys()
        .copied()
        .chain(statuses.iter().copied())
        .collect();
    let semantic: BTreeMap<&str, &SemanticGraph> = contract
        .graphs
        .iter()
        .map(|g| (g.name.as_str(), g))
        .collect();
    for name in &protected {
        if contract.cache_regions.iter().any(|r| r == name)
            || contract.page_tables.iter().any(|t| t == name)
            || contract.graphs.iter().any(|g| {
                g.inputs.iter().any(|i| i == name)
                    || g.state.iter().any(|s| s == name)
                    || g.pending_token.as_deref() == Some(*name)
                    || g.draft_cursor.as_deref() == Some(*name)
            })
        {
            return Err(Error::Manifest(
                "startup tuning storage overlaps request inputs or state".into(),
            ));
        }
    }
    // Semantic and physical tuned-binding maps must be exactly equal.
    for graph in &scheduler.graphs {
        let physical: BTreeMap<&str, &str> = graph
            .tuned_bindings
            .iter()
            .map(|b| (b.buffer.as_str(), b.tuning_graph.as_str()))
            .collect();
        let semantic_map: BTreeMap<&str, &str> = semantic
            .get(graph.name.as_str())
            .map(|g| {
                g.tuned_bindings
                    .iter()
                    .map(|b| (b.buffer.as_str(), b.tuning_graph.as_str()))
                    .collect()
            })
            .unwrap_or_default();
        if physical.len() != graph.tuned_bindings.len()
            || semantic_map.len()
                != semantic
                    .get(graph.name.as_str())
                    .map(|g| g.tuned_bindings.len())
                    .unwrap_or(0)
            || physical != semantic_map
        {
            return Err(Error::Manifest(
                "semantic tuned bindings differ from the execution catalog".into(),
            ));
        }
    }
    let referenced = referenced_tuning_graphs(directory);
    if !referenced.is_empty() {
        return Err(Error::Unsupported {
            feature: "tuning-graph",
            detail: format!(
                "startup tuning graphs are not executed by ember (found {} referenced: {}); \
                 re-export without runtime collective tuning",
                referenced.len(),
                referenced.join(", ")
            ),
        });
    }
    Ok(())
}
