//! Portions derived from NVIDIA hyperflare-inference (Apache-2.0), Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES and Flare contributors; modified.
//!
//! Parse the payload-2 protobuf bodies.

use super::*;

// ------------------------------------------------------------------- parsing

pub(super) fn fixed_digest(bytes: &[u8], what: &str) -> Result<[u8; 32]> {
    if bytes.len() != 32 {
        return Err(Error::Manifest(format!(
            "{what} must be 32 bytes, found {}",
            bytes.len()
        )));
    }
    let mut out = [0u8; 32];
    out.copy_from_slice(bytes);
    Ok(out)
}

pub(super) fn read_tensor(layout: &Layout, file: &mut File, name: &str) -> Result<Option<Vec<u8>>> {
    let Some((offset, len)) = layout.tensor_abs(name) else {
        return Ok(None);
    };
    if len > container::MAX_METADATA {
        return Err(Error::Container(format!(
            "{name} declares {len} B; this reader accepts at most {} B",
            container::MAX_METADATA
        )));
    }
    let file_len = file.metadata()?.len();
    let end = offset.checked_add(len).ok_or_else(|| {
        Error::Container(format!("{name} extent overflows the file address space"))
    })?;
    if end > file_len {
        return Err(Error::Container(format!(
            "{name} needs {len} B at offset {offset} but the file holds {file_len} B"
        )));
    }
    let len = usize::try_from(len)
        .map_err(|_| Error::Container(format!("{name} is wider than the host address space")))?;
    file.seek(SeekFrom::Start(offset))?;
    let mut out = Vec::new();
    out.try_reserve_exact(len)
        .map_err(|e| Error::Container(format!("cannot allocate {len} B for {name}: {e}")))?;
    out.resize(len, 0);
    file.read_exact(&mut out)?;
    Ok(Some(out))
}

pub(super) fn add_descriptor(map: &mut BTreeMap<Vec<u8>, u64>, msg: &Msg<'_>) -> Result<()> {
    let id = msg.bytes(1)?.unwrap_or(&[]).to_vec();
    if id.len() != 32 {
        return Err(Error::Manifest(format!(
            "payload descriptor id must be 32 bytes, found {}",
            id.len()
        )));
    }
    let nbytes = msg.u64_or(2, 0)?;
    if nbytes == 0 {
        return Err(Error::Manifest(format!(
            "payload descriptor {} has zero length",
            hex::encode(&id)
        )));
    }
    match map.get(&id) {
        Some(previous) if *previous != nbytes => Err(Error::Manifest(format!(
            "payload {} is described with both {previous} B and {nbytes} B",
            hex::encode(&id)
        ))),
        _ => {
            map.insert(id, nbytes);
            Ok(())
        }
    }
}

pub(super) fn strict_string(bytes: Option<&[u8]>, what: &str) -> Result<String> {
    let Some(bytes) = bytes else {
        return Ok(String::new());
    };
    std::str::from_utf8(bytes)
        .map(str::to_owned)
        .map_err(|e| Error::Manifest(format!("{what} is not UTF-8: {e}")))
}

/// A payload location is a package-relative path with plain components.
///
/// The empty path names the primary. This mirrors the official reader's
/// `location_path`: no absolute path, no backslash, no traversal, at most 16
/// plain `[A-Za-z0-9._-]` components, each at most 128 bytes.
pub(super) fn validate_location_file(file: &str) -> Result<()> {
    if file.is_empty() {
        return Ok(());
    }
    if file.len() > 512 || file.bytes().any(|b| b == b'\\' || b == 0) {
        return Err(Error::Manifest(format!(
            "payload location path {file:?} is invalid"
        )));
    }
    let mut components = 0usize;
    for component in file.split('/') {
        components += 1;
        if components > 16
            || component.is_empty()
            || component == "."
            || component == ".."
            || component.len() > 128
            || !component
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
        {
            return Err(Error::Manifest(format!(
                "payload location path {file:?} has an invalid component"
            )));
        }
    }
    Ok(())
}

pub(super) fn parse_locations(buf: &[u8]) -> Result<Vec<Location>> {
    let m = Msg::new(buf);
    let version = m.u64_or(1, 0)? as u32;
    if version != FORMAT_VERSION {
        return Err(Error::Unsupported {
            feature: "locations-format",
            detail: format!(
                "unsupported location set version {version}; this runtime requires {FORMAT_VERSION}"
            ),
        });
    }
    for deployment in m.all(3)? {
        let crate::pb::Val::Bytes(bytes) = deployment else {
            return Err(Error::Manifest(
                "location set deployment hint is not a string".into(),
            ));
        };
        let hint = std::str::from_utf8(bytes).map_err(|e| {
            Error::Manifest(format!("location set deployment hint is not UTF-8: {e}"))
        })?;
        if hint.is_empty() || hint.len() > 128 || hint.chars().any(char::is_control) {
            return Err(Error::Manifest(format!(
                "location set deployment hint {hint:?} is invalid"
            )));
        }
    }
    let mut out = Vec::new();
    let mut seen = BTreeSet::new();
    for location in m.msgs(2)? {
        let id = location.bytes(1)?.unwrap_or(&[]).to_vec();
        if id.len() != 32 {
            return Err(Error::Manifest(format!(
                "payload location id must be 32 bytes, found {}",
                id.len()
            )));
        }
        if !seen.insert(id.clone()) {
            return Err(Error::Manifest(format!(
                "payload {} resolves to more than one location",
                hex::encode(&id)
            )));
        }
        let file = strict_string(location.bytes(2)?, "payload location file")?;
        validate_location_file(&file)?;
        let tensor = strict_string(location.bytes(3)?, "payload location tensor")?;
        if tensor.is_empty() || tensor.len() > 512 || tensor.chars().any(char::is_control) {
            return Err(Error::Manifest(format!(
                "payload {} names an invalid tensor {:?}",
                hex::encode(&id),
                tensor
            )));
        }
        out.push(Location { id, file, tensor });
    }
    Ok(out)
}

pub(super) fn parse_slice(msg: &Msg<'_>) -> Result<PayloadSlice> {
    let id = msg.bytes(1)?.unwrap_or(&[]).to_vec();
    if id.len() != 32 {
        return Err(Error::Manifest(format!(
            "payload slice id must be 32 bytes, found {}",
            id.len()
        )));
    }
    let nbytes = msg.u64_or(3, 0)?;
    if nbytes == 0 {
        return Err(Error::Manifest(format!(
            "payload slice {} has zero length",
            hex::encode(&id)
        )));
    }
    Ok(PayloadSlice {
        payload_id: id,
        offset: msg.u64_or(2, 0)?,
        nbytes,
    })
}

pub(super) fn parse_use(msg: Msg<'_>) -> Result<PayloadUse> {
    let slice = msg
        .msg(1)?
        .ok_or_else(|| Error::Manifest("payload use has no slice".into()))?;
    Ok(PayloadUse {
        slice: parse_slice(&slice)?,
        role: msg.u64_or(2, 0)?,
    })
}

/// Encoding geometry from upstream `runtime_package/engram.rs`:
/// FP8_E4M3_E8M0 is 256 wide / 32 scale block / 256 B weights / 8 B scales;
/// NVFP4_E4M3_GLOBAL is 160 / 16 / 80 B / 10 B.
pub(crate) fn engram_encoding_geometry(encoding: u64) -> Option<(u32, u32, u64, u64)> {
    match encoding {
        1 => Some((256, 32, 256, 8)),
        2 => Some((160, 16, 80, 10)),
        _ => None,
    }
}

/// Physical target rows one execution graph covers. Upstream's
/// `GraphDescriptor::packed_tokens` is the signed source for this; a zero
/// `packed_token_capacity` means the rectangular `batch * token` shape.
pub(super) fn packed_tokens(graph: &GraphExecution) -> u64 {
    if graph.packed_token_capacity != 0 {
        return graph.packed_token_capacity;
    }
    if graph.kind == "mixed" {
        graph.prefill_capacity.saturating_add(
            graph
                .batch_capacity
                .saturating_sub(1)
                .saturating_mul(graph.token_capacity),
        )
    } else {
        graph.batch_capacity.saturating_mul(graph.token_capacity)
    }
}

/// One Engram input buffer must have the exact dtype, contiguous shape and
/// byte length the row reader and hash consumer use. A shape that is merely
/// "wide enough" would stage rows at the wrong stride, so it is refused.
pub(super) fn validate_engram_buffer(
    buffer: &Buffer,
    dtype: &str,
    shape: &[u64],
    element_size: u64,
    layer: u32,
    label: &str,
) -> Result<()> {
    let expected: u64 = shape
        .iter()
        .try_fold(1u64, |total, value| total.checked_mul(*value))
        .and_then(|count| count.checked_mul(element_size))
        .ok_or_else(|| {
            Error::Manifest(format!(
                "Engram table {layer} {label} buffer shape {shape:?} overflows u64"
            ))
        })?;
    let mut strides: Vec<u64> = Vec::with_capacity(shape.len());
    let mut stride = 1;
    for value in shape.iter().rev() {
        strides.push(stride);
        stride = stride.saturating_mul(*value);
    }
    strides.reverse();
    if buffer.dtype != dtype
        || buffer.shape != shape
        || buffer.strides != strides
        || buffer.nbytes != expected
    {
        return Err(Error::Manifest(format!(
            "Engram table {layer} {label} buffer {} is {} {:?} strides {:?} ({} B); \
             expected {dtype} {shape:?} strides {strides:?} ({expected} B)",
            buffer.name, buffer.dtype, buffer.shape, buffer.strides, buffer.nbytes
        )));
    }
    Ok(())
}

/// Record one staged plane and refuse a byte range another table already owns.
/// Shared planes are legal for one deployment; two tables silently reading the
/// same bytes as different geometry are not.
pub(super) fn push_engram_span(
    spans: &mut Vec<(Vec<u8>, u64, u64, String)>,
    plane: &PayloadUse,
    label: String,
) -> Result<()> {
    let start = plane.slice.offset;
    let end = start
        .checked_add(plane.slice.nbytes)
        .ok_or_else(|| Error::Manifest(format!("{label} span overflows u64")))?;
    if let Some((_, _, _, previous)) = spans.iter().find(|(id, old_start, old_end, _)| {
        *id == plane.slice.payload_id && start < *old_end && *old_start < end
    }) {
        return Err(Error::Manifest(format!(
            "{label} overlaps {previous} inside one payload"
        )));
    }
    spans.push((plane.slice.payload_id.clone(), start, end, label));
    Ok(())
}

/// Plan the selected rank's Engram planes into the synthetic image.
///
/// The selected planes are the whole table for a shared catalog and the
/// rank-local shard for a partitioned one. Every plane is a `MaterializeStep`
/// so [`Payload2::verify_stored_payloads`] re-hashes its signed payload before
/// the image is published; a missing or zero-length plane is refused here
/// rather than replaced by zeros.
pub(super) fn plan_engram(
    engram: &EngramWire,
    selected_rank: u32,
    world: usize,
    files: &mut Vec<FileRow>,
    steps: &mut Vec<MaterializeStep>,
    offset: &mut u64,
) -> Result<Payload2Engram> {
    let mut tables = Vec::with_capacity(engram.tables.len());
    for (index, table) in engram.tables.iter().enumerate() {
        let (weights, scales, selected_first_row, selected_rows) = if table.shards.is_empty() {
            (table.weights.clone(), table.scales.clone(), 0, table.rows)
        } else {
            let shard = table.shards.iter().find(|s| s.rank == selected_rank);
            match shard {
                Some(shard) => (
                    shard.weights.clone(),
                    shard.scales.clone(),
                    shard.first_row,
                    shard.rows,
                ),
                None => {
                    return Err(Error::Manifest(format!(
                        "Engram table {} names no partition for selected rank {selected_rank}",
                        table.layer
                    )))
                }
            }
        };
        let mut plane = |label: &str, use_: Option<&PayloadUse>| -> Result<(u64, u64)> {
            let use_ = use_.ok_or_else(|| {
                Error::Manifest(format!(
                    "Engram table {} has no {label} plane for selected rank {selected_rank}",
                    table.layer
                ))
            })?;
            let start = *offset;
            *offset = offset.checked_add(use_.slice.nbytes).ok_or_else(|| {
                Error::Manifest(format!(
                    "Engram table {} {label} plane overflows the payload image",
                    table.layer
                ))
            })?;
            let file = if world > 1 {
                format!("rank-{selected_rank}-engram-{index}-{label}")
            } else {
                format!("engram-{index}-{label}")
            };
            files.push(FileRow {
                name: file.clone(),
                offset: start,
                size: use_.slice.nbytes,
            });
            steps.push(MaterializeStep {
                file,
                offset: start,
                size: use_.slice.nbytes,
                op: MaterializeOp::Slice(use_.clone()),
                scope: StepScope::Rank(selected_rank),
            });
            Ok((start, use_.slice.nbytes))
        };
        let (weights_offset, weights_bytes) = plane("weights", weights.as_ref())?;
        let (scales_offset, scales_bytes) = plane("scales", scales.as_ref())?;
        tables.push(Payload2EngramTable {
            layer: table.layer,
            rows: table.rows,
            embedding_width: table.embedding_width,
            scale_block: table.scale_block,
            encoding: table.encoding,
            weight_buffer: table.weight_buffer.clone(),
            scale_buffer: table.scale_buffer.clone(),
            hash_buffer: table.hash_buffer.clone(),
            ready_event: table.ready_event.clone(),
            request_buffer: table.request_buffer.clone(),
            global_scale: table.global_scale,
            method: table.method,
            orders: table.orders.clone(),
            multipliers: table.multipliers.clone(),
            primes: table.primes.clone(),
            offsets: table.offsets.clone(),
            selected_rank,
            selected_first_row,
            selected_rows,
            weights_offset,
            scales_offset,
            weights_bytes,
            scales_bytes,
        });
    }
    Ok(Payload2Engram {
        token_map: engram.token_map.clone(),
        pad_token_id: engram.pad_token_id,
        compressed_vocabulary: engram.compressed_vocabulary,
        tables,
    })
}

/// `package.Engram`: token map 1, pad token 2, compressed vocabulary 3,
/// tables 4.
pub(crate) fn parse_engram(raw: &[u8]) -> Result<EngramWire> {
    let m = Msg::new(raw);
    let mut token_map = Vec::new();
    for token in m.packed_varints(1)? {
        token_map.push(u32::try_from(token).map_err(|_| {
            Error::Manifest(format!(
                "Engram token map entry {token} is wider than a token id"
            ))
        })?);
    }
    let mut tables = Vec::new();
    for table in m.msgs(4)? {
        let hash = table
            .msg(7)?
            .ok_or_else(|| Error::Manifest("Engram table has no hash geometry".into()))?;
        let mut orders = Vec::new();
        for order in hash.packed_varints(2)? {
            orders.push(u32::try_from(order).map_err(|_| {
                Error::Manifest(format!("Engram hash order {order} is wider than u32"))
            })?);
        }
        let mut shards = Vec::new();
        for shard in table.msgs(15)? {
            shards.push(EngramShardWire {
                rank: shard.u64_or(1, 0)? as u32,
                first_row: shard.u64_or(2, 0)?,
                rows: shard.u64_or(3, 0)?,
                weights: shard.msg(4)?.map(parse_use).transpose()?,
                scales: shard.msg(5)?.map(parse_use).transpose()?,
            });
        }
        tables.push(EngramTableWire {
            layer: table.u64_or(1, 0)? as u32,
            rows: table.u64_or(2, 0)?,
            embedding_width: table.u64_or(3, 0)? as u32,
            scale_block: table.u64_or(4, 0)? as u32,
            weights: table.msg(5)?.map(parse_use).transpose()?,
            scales: table.msg(6)?.map(parse_use).transpose()?,
            method: hash.u64_or(1, 0)?,
            orders,
            multipliers: hash.packed_varints(3)?,
            primes: hash.packed_varints(4)?,
            offsets: hash.packed_varints(5)?,
            weight_buffer: table.str_or(8, "")?,
            scale_buffer: table.str_or(9, "")?,
            hash_buffer: table.str_or(10, "")?,
            ready_event: table.str_or(11, "")?,
            encoding: table.u64_or(12, 0)?,
            request_buffer: table.str_or(13, "")?,
            global_scale: table.f32(14)?.unwrap_or(0.0),
            shards,
        });
    }
    Ok(EngramWire {
        token_map,
        pad_token_id: m.u64_or(2, 0)? as u32,
        compressed_vocabulary: m.u64_or(3, 0)? as u32,
        tables,
    })
}

/// `runtime.Relocation`: offset 1, target `Reference` 2, kind 3.
pub(super) fn parse_relocations(values: Vec<Msg<'_>>) -> Result<Vec<Relocation>> {
    let mut out = Vec::with_capacity(values.len());
    for value in values {
        let target = match value.msg(2)? {
            Some(reference) => Some((reference.str_or(1, "")?, reference.u64_or(2, 0)?)),
            None => None,
        };
        out.push(Relocation {
            offset: value.u64_or(1, 0)?,
            kind: value.u64_or(3, 0)?,
            target,
        });
    }
    Ok(out)
}

/// `DerivationSet` (field 1 version, field 2 entries).
pub(super) fn parse_derivations(raw: &[u8]) -> Result<DerivationSet> {
    let m = Msg::new(raw);
    let mut derivations = Vec::new();
    for entry in m.msgs(2)? {
        let target = entry.bytes(1)?.unwrap_or(&[]).to_vec();
        let mut operations = Vec::new();
        for operation in entry.msgs(2)? {
            if let Some(copy) = operation.msg(1)? {
                operations.push(DerivationOp::Copy {
                    source: copy.bytes(1)?.unwrap_or(&[]).to_vec(),
                    source_offset: copy.u64_or(2, 0)?,
                    destination_offset: copy.u64_or(3, 0)?,
                    contiguous: copy.u64_or(4, 0)?,
                    extents: copy.packed_varints(5)?,
                    source_strides: copy.packed_varints(6)?,
                    destination_strides: copy.packed_varints(7)?,
                });
            } else if let Some(fill) = operation.msg(2)? {
                operations.push(DerivationOp::Fill {
                    destination_offset: fill.u64_or(1, 0)?,
                    length: fill.u64_or(2, 0)?,
                    pattern: fill.bytes(3)?.unwrap_or(&[]).to_vec(),
                });
            } else {
                return Err(Error::Manifest(
                    "flare.derivations entry has an operation without a copy or fill body".into(),
                ));
            }
        }
        derivations.push(Derivation { target, operations });
    }
    Ok(DerivationSet {
        version: m.u64_or(1, 0)? as u32,
        derivations,
    })
}

/// Parse `RankBody.prepared_weights` (field 16).
///
/// The catalog is the ABI5 carrier for prepared weight provenance. This reader
/// binds every view to one allocation and validates its extent; the packing and
/// source records remain signed provenance and are checked for internal
/// consistency, not re-derived.
pub(super) fn parse_prepared_weights(m: Msg<'_>) -> Result<PreparedWeightCatalog> {
    let version = m.u64_or(1, 0)? as u32;
    let mut views = Vec::new();
    for view in m.msgs(2)? {
        let name = view.str_or(1, "")?;
        let group = view.str_or(2, "")?;
        let dtype = view.str_or(3, "")?;
        let element_bytes = view.u64_or(4, 0)? as u32;
        let shape = view.packed_varints(5)?;
        let stride = view.packed_varints(6)?;
        let layout_type = view.str_or(7, "")?;
        let allocation = view.u64_or(8, 0)? as usize;
        let offset = view.u64_or(9, 0)?;
        let nbytes = view.u64_or(10, 0)?;
        let mut sources = Vec::new();
        for source in view.msgs(12)? {
            let mut ranges = Vec::new();
            for range in source.msgs(2)? {
                let begin = range.u64_or(1, 0)?;
                let end = range.u64_or(2, 0)?;
                if end < begin {
                    return Err(Error::Manifest(format!(
                        "prepared weight {name:?} source {:?} has range {begin}..{end}",
                        source.str_or(1, "")?
                    )));
                }
                ranges.push((begin, end));
            }
            let mut pieces = Vec::new();
            for piece in source.msgs(4)? {
                pieces.push(PreparedWeightPiece {
                    source_offset: piece.u64_or(1, 0)?,
                    destination_offset: piece.u64_or(2, 0)?,
                    contiguous_bytes: piece.u64_or(3, 0)?,
                    extents: piece.packed_varints(4)?,
                    source_strides: piece.packed_varints(5)?,
                    destination_strides: piece.packed_varints(6)?,
                });
            }
            sources.push(PreparedWeightSource {
                tensor: source.str_or(1, "")?,
                ranges,
                concatenation_axis: source.u64_or(3, 0)?,
                pieces,
            });
        }
        views.push(PreparedWeightView {
            name,
            group,
            dtype,
            element_bytes,
            shape,
            stride,
            layout_type,
            allocation,
            offset,
            nbytes,
            sources,
        });
    }
    let mut unavailable = Vec::new();
    for value in m.all(3)? {
        if let crate::pb::Val::Bytes(bytes) = value {
            unavailable.push(String::from_utf8_lossy(bytes).into_owned());
        }
    }
    Ok(PreparedWeightCatalog {
        version,
        views,
        unavailable,
    })
}


pub(super) fn parse_rank(raw: &[u8]) -> Result<Rank> {
    let m = Msg::new(raw);
    let rank = m.u64_or(1, 0)? as u32;
    let deployment_id = m.str_or(2, "")?;
    let mut reservations = Vec::new();
    for r in m.msgs(4)? {
        reservations.push(Reservation {
            base: r.u64_or(1, 0)?,
            size: r.u64_or(2, 0)?,
        });
    }
    let mut allocations = Vec::new();
    for a in m.msgs(5)? {
        let sizing = match a.msg(6)? {
            Some(s) => Some(Sizing {
                capacity: s.u64_or(1, 0)?,
                unit_bytes: s.u64_or(2, 0)?,
                maximum: s.u64_or(3, 0)?,
            }),
            None => None,
        };
        allocations.push(Allocation {
            name: a.str_or(1, "")?,
            nbytes: a.u64_or(2, 0)?,
            alignment: a.u64_or(3, 0)?,
            address: a.u64(4)?,
            memory: match a.u64_or(5, 0)? {
                0 => Memory::Device,
                1 => Memory::MappedHost,
                2 => Memory::Peer,
                other => {
                    return Err(Error::Manifest(format!(
                        "allocation {} declares unknown memory kind {other}",
                        a.str_or(1, "")?
                    )))
                }
            },
            sizing,
            relocations: parse_relocations(a.msgs(7)?)?,
        });
    }
    let mut initializers = Vec::new();
    for i in m.msgs(6)? {
        let source = i
            .msg(3)?
            .ok_or_else(|| Error::Manifest("initializer has no payload use".into()))?;
        initializers.push(Initializer {
            allocation: i.str_or(1, "")?,
            destination_offset: i.u64_or(2, 0)?,
            source: parse_use(source)?,
        });
    }
    let mut resources = Vec::new();
    for r in m.msgs(8)? {
        let stored = r
            .msg(3)?
            .ok_or_else(|| Error::Manifest("executable resource has no stored slice".into()))?;
        let mut chunks = Vec::new();
        for digest in r.all(6)? {
            if let crate::pb::Val::Bytes(b) = digest {
                chunks.push(fixed_digest(b, "executable chunk digest")?);
            }
        }
        resources.push(Resource {
            resource_id: r.u64_or(1, 0)?,
            kind: r.u64_or(2, 0)?,
            stored: parse_slice(&stored)?,
            decoded_nbytes: r.u64_or(4, 0)?,
            chunk_nbytes: r.u64_or(5, 0)? as u32,
            chunk_sha256: chunks,
        });
        if !matches!(resources.last().map(|r| r.kind), Some(1 | 2)) {
            return Err(Error::Manifest(format!(
                "executable resource {} declares unknown kind {}",
                resources.last().map(|r| r.resource_id).unwrap_or(0),
                resources.last().map(|r| r.kind).unwrap_or(0)
            )));
        }
    }
    let mut modules = Vec::new();
    for module in m.msgs(9)? {
        let mut globals = Vec::new();
        let module_name = module.str_or(1, "")?;
        for g in module.msgs(3)? {
            let symbol = g.str_or(1, "")?;
            let contents = g.msg(3)?.ok_or_else(|| {
                Error::Manifest(format!(
                    "module {module_name} global {symbol:?} has no contents payload"
                ))
            })?;
            globals.push(ModuleGlobal {
                symbol,
                nbytes: g.u64_or(2, 0)?,
                contents: parse_use(contents)?,
                relocations: parse_relocations(g.msgs(4)?)?,
            });
        }
        modules.push(Module {
            name: module.str_or(1, "")?,
            cubin: module.u64_or(2, 0)?,
            globals,
        });
    }
    let mut functions = Vec::new();
    for f in m.msgs(10)? {
        let mut attributes = Vec::new();
        for a in f.msgs(4)? {
            let id = a.u64_or(1, 0)?;
            // `FunctionAttribute.value` is `int32`: a sign-extended varint.
            attributes.push((id as u32, a.u64_or(2, 0)? as i32));
        }
        functions.push(Function {
            module: f.str_or(1, "")?,
            symbol: f.str_or(2, "")?,
            parameter_sizes: f.packed_varints(3)?,
            attributes,
        });
    }
    let mut graphs = Vec::new();
    for g in m.msgs(11)? {
        let name = g.str_or(1, "")?;
        let flags = g.u64_or(2, 0)?;
        validate_graph_flags(&name, flags)?;
        graphs.push(Graph {
            name,
            // `Graph.flags` (field 2) is the per-graph instantiate flag word,
            // not a graph kind; validated above.
            flags,
            resource: g.u64_or(3, 0)?,
            node_count: g.u64_or(4, 0)?,
            edge_count: g.u64_or(5, 0)?,
        });
    }
    let execution = match m.msg(14)? {
        Some(e) => Some(parse_execution(e)?),
        None => None,
    };
    let prepared_weights = match m.msg(16)? {
        Some(catalog) => Some(parse_prepared_weights(catalog)?),
        None => None,
    };
    let mut events = Vec::new();
    for event in m.all(12)? {
        if let crate::pb::Val::Bytes(bytes) = event {
            events.push(String::from_utf8_lossy(bytes).into_owned());
        }
    }
    let rank = Rank {
        rank,
        deployment_id,
        reservations,
        allocations,
        initializers,
        resources,
        modules,
        functions,
        graphs,
        events,
        prepared_weights,
        execution,
        body_sha256: sha256(raw),
    };
    validate_rank(&rank)?;
    Ok(rank)
}


pub(super) fn parse_execution(m: Msg<'_>) -> Result<Execution> {
    let mut buffers = Vec::new();
    for b in m.msgs(4)? {
        let reference = match b.msg(6)? {
            Some(r) => Some(BufferReference {
                allocation: r.str_or(1, "")?,
                offset: r.u64(2)?,
            }),
            None => None,
        };
        buffers.push(Buffer {
            name: b.str_or(1, "")?,
            nbytes: b.u64_or(2, 0)?,
            dtype: b.str_or(3, "")?,
            shape: b.packed_varints(4)?,
            strides: b.packed_varints(5)?,
            reference,
        });
    }
    let mut graphs = Vec::new();
    for g in m.msgs(5)? {
        let mut input_bindings = Vec::new();
        for i in g.msgs(6)? {
            input_bindings.push(InputBindingRow {
                buffer: i.str_or(1, "")?,
                host_offset: i.u64_or(2, 0)?,
                nbytes: i.u64_or(3, 0)?,
            });
        }
        let mut tuned_bindings = Vec::new();
        for t in g.msgs(15)? {
            tuned_bindings.push(TunedBinding {
                buffer: t.str_or(1, "")?,
                tuning_graph: t.str_or(2, "")?,
            });
        }
        graphs.push(GraphExecution {
            name: g.str_or(1, "")?,
            kind: g.str_or(2, "")?,
            sampling_mode: g.str_or(3, "")?,
            batch_capacity: g.u64_or(4, 0)?,
            token_capacity: g.u64_or(5, 0)?,
            draft_tokens: g.u64(7)?,
            verify_tokens: g.u64(8)?,
            speculation_enabled: g.u64(10)?.map(|value| value != 0),
            draft_source: g.u64_or(9, 0)?,
            estimated_duration_ns: g.u64_or(11, 0)?,
            prefill_capacity: g.u64_or(12, 0)?,
            packed_token_capacity: g.u64_or(13, 0)?,
            confidence_width: g.u64_or(14, 0)?,
            input_bindings,
            tuned_bindings,
        });
    }
    let mut tuning_graphs = Vec::new();
    for t in m.msgs(6)? {
        let mut outputs = Vec::new();
        for o in t.all(2)? {
            if let crate::pb::Val::Bytes(b) = o {
                outputs.push(String::from_utf8_lossy(b).into_owned());
            }
        }
        tuning_graphs.push(TuningGraph {
            name: t.str_or(1, "")?,
            outputs,
            status_buffer: t.str_or(3, "")?,
        });
    }
    let completion_token_capacity = match m.get(7)? {
        None => 8,
        // ABI 5 has no field 7; an explicit zero is its implicit default.
        Some(crate::pb::Val::Varint(0)) => 8,
        Some(crate::pb::Val::Varint(v)) => v,
        Some(other) => {
            return Err(Error::Manifest(format!(
                "Execution.completion_token_capacity (field 7) must be a varint, found {other:?}"
            )))
        }
    };
    Ok(Execution {
        abi_version: m.u64_or(1, 0)? as u32,
        max_active: m.u64_or(2, 0)?,
        input_frame_bytes: m.u64_or(3, 0)?,
        buffers,
        graphs,
        tuning_graphs,
        completion_token_capacity,
    })
}

pub(super) struct ServingInfo {
    pub(super) model_id: String,
    pub(super) identity: String,
    pub(super) model_contract: Vec<u8>,
    pub(super) max_sequence_tokens: u64,
    pub(super) prefill_chunk_size: u64,
    pub(super) pages: u64,
    pub(super) state_rows: u64,
    pub(super) snapshots: u64,
    pub(super) page_tokens: u64,
    pub(super) served_names: Vec<String>,
    pub(super) max_active: Option<u64>,
    pub(super) speculative_widths: Vec<u64>,
    pub(super) speculative_fixed_width: Option<u64>,
    pub(super) history_drafts: bool,
    pub(super) speculative_proposal_source: String,
    pub(super) speculative_token_capacity: u64,
}

pub(super) fn parse_serving(raw: &[u8]) -> Result<ServingInfo> {
    let m = Msg::new(raw);
    let model_id = m.str_or(1, "")?;
    let identity = m.str_or(2, "")?;
    let model_contract = m
        .bytes(3)?
        .ok_or_else(|| Error::Manifest("serving contract has no model contract".into()))?
        .to_vec();
    let mut served_names = Vec::new();
    for name in m.all(17)? {
        if let crate::pb::Val::Bytes(b) = name {
            served_names.push(String::from_utf8_lossy(b).into_owned());
        }
    }
    Ok(ServingInfo {
        model_id,
        identity,
        model_contract,
        max_sequence_tokens: m.u64_or(4, 0)?,
        prefill_chunk_size: m.u64_or(5, 0)?,
        // `pages` (6) and `state_rows` (7) size the runtime's KV and
        // continuation allocations; `Sizing.maximum` only bounds them.
        pages: m.u64_or(6, 0)?,
        state_rows: m.u64_or(7, 0)?,
        snapshots: m.u64_or(8, 0)?,
        page_tokens: m.u64_or(9, 0)?,
        served_names,
        max_active: m.u64(16)?,
        speculative_widths: m.packed_varints(11)?,
        speculative_fixed_width: m.u64(12)?,
        history_drafts: m.u64_or(13, 0)? != 0,
        speculative_proposal_source: m.str_or(14, "")?,
        speculative_token_capacity: m.u64_or(24, 0)?,
    })
}

pub(super) fn parse_semantic_contract(raw: &[u8]) -> Result<SemanticContract> {
    let m = Msg::new(raw);
    let mut contract = SemanticContract {
        version: m.u64_or(1, 0)? as u32,
        vocab: m.u64_or(2, 0)?,
        ..Default::default()
    };
    if let Some(cache) = m.msg(5)? {
        contract.page_tokens = cache.u64_or(1, 0)?;
        for region in cache.msgs(2)? {
            if let Some(view) = region.msg(2)? {
                contract.cache_regions.push(view.str_or(1, "")?);
            }
        }
        for table in cache.msgs(3)? {
            contract.page_tables.push(table.str_or(1, "")?);
        }
    }
    for graph in m.msgs(6)? {
        let mut inputs = Vec::new();
        for input in graph.msgs(2)? {
            inputs.push(input.str_or(1, "")?);
        }
        let mut state = Vec::new();
        for access in graph.msgs(3)? {
            if let Some(view) = access.msg(1)? {
                state.push(view.str_or(1, "")?);
            }
        }
        let pending_token = match graph.msg(7)? {
            Some(view) => Some(view.str_or(1, "")?),
            None => None,
        };
        let draft_cursor = match graph.msg(5)? {
            Some(cursor) => match cursor.msg(1)? {
                Some(view) => Some(view.str_or(1, "")?),
                None => None,
            },
            None => None,
        };
        let mut tuned_bindings = Vec::new();
        for binding in graph.msgs(9)? {
            tuned_bindings.push(TunedBinding {
                buffer: binding.str_or(1, "")?,
                tuning_graph: binding.str_or(2, "")?,
            });
        }
        let embedding_tables = graph
            .packed_varints(6)?
            .into_iter()
            .map(|v| {
                u32::try_from(v).map_err(|_| {
                    Error::Manifest(format!(
                        "graph {} names embedding table {v}, wider than a u32 index",
                        graph.str_or(1, "").unwrap_or_default()
                    ))
                })
            })
            .collect::<Result<Vec<_>>>()?;
        contract.graphs.push(SemanticGraph {
            name: graph.str_or(1, "")?,
            kind: graph.u64_or(8, 0)?,
            inputs,
            state,
            pending_token,
            draft_cursor,
            embedding_tables,
            tuned_bindings,
        });
    }
    Ok(contract)
}
