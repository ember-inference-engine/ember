//! Read decrypted kernel and graph content out of a package, the same way a
//! serving boot does, without opening a device.
//!
//! Format 4 needs the publisher key and namespace because its executables are
//! AES-GCM resources. Format 6 decompresses a signed resource. Payload format 2
//! authenticates its signed bodies and reads the planned resource; that needs
//! the publisher key too.

use anyhow::{anyhow, bail, Context, Result};
use ember_core::{Graph, Metadata, Package};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;

/// Extract the named module's cubin bytes.
pub fn module_image(
    package: &Path,
    module: &str,
    rank: usize,
    publisher: Option<&Path>,
    namespace: Option<&str>,
) -> Result<Vec<u8>> {
    let mut pkg =
        Package::open(package).with_context(|| format!("opening package {}", package.display()))?;
    let raw = pkg.manifest_raw.clone();
    let metadata = pkg.metadata_of(&raw)?;
    if metadata.as_payload2().is_some() {
        let publisher = publisher.ok_or_else(|| {
            anyhow::anyhow!(
                "a payload-format-2 package must be authenticated before its module is read; \
                 pass --publisher <profile>"
            )
        })?;
        let key = publisher_key(publisher)?;
        // `fast()` leaves the body authentication deferred: a replay needs one
        // planned resource, not the complete streaming pass, and replaying is
        // not a serving lifetime that can absorb it.
        pkg.admit_payload2(&key, ember_core::payload2::AdmissionOptions::fast())
            .map_err(|error| anyhow::anyhow!("admitting {}: {error}", package.display()))?;
    }
    let dir = metadata.directory_for_rank(rank)?;
    let module_row = dir
        .modules
        .iter()
        .find(|candidate| candidate.name == module)
        .ok_or_else(|| {
            anyhow::anyhow!(
                "no module named {module} in {} (modules: {})",
                package.display(),
                dir.modules
                    .iter()
                    .map(|m| m.name.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        })?;
    let file = dir.file(&module_row.cubin).ok_or_else(|| {
        anyhow::anyhow!(
            "module {module} names a cubin {} not in the file table",
            module_row.cubin
        )
    })?;
    let image = match &metadata {
        Metadata::V4(manifest) => {
            let publisher = publisher.ok_or_else(|| {
                anyhow::anyhow!(
                    "a format-4 package's cubin is encrypted; pass --publisher <profile>"
                )
            })?;
            let key = publisher_key(publisher)?;
            let namespace = namespace_for(publisher, namespace);
            let row = dir
                .table3
                .iter()
                .find(|row| row.offset == file.offset)
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "no table-3 row at offset {} for module {module}",
                        file.offset
                    )
                })?;
            pkg.decrypt_resource(manifest, &key, &namespace, row)?
        }
        Metadata::V6(_) => pkg.read_resource(&metadata, file.offset, file.size)?,
        Metadata::P2(_) => pkg.read_payload2_resource(file.offset, file.size)?,
    };
    if image.is_empty() {
        bail!(
            "module {module} in {} decrypted to 0 bytes",
            package.display()
        );
    }
    Ok(image)
}

/// The publisher profile's public key, in the same shape every other CLI verb
/// accepts (an array of profiles, or one bare profile).
fn publisher_key(path: &Path) -> Result<[u8; 32]> {
    let value: serde_json::Value = serde_json::from_slice(
        &std::fs::read(path).with_context(|| format!("reading {}", path.display()))?,
    )
    .with_context(|| format!("parsing {}", path.display()))?;
    let entry = value.as_array().map(|a| a[0].clone()).unwrap_or(value);
    let array = entry
        .get("public_key")
        .and_then(|key| key.as_array())
        .with_context(|| format!("{} has no public_key array", path.display()))?;
    let mut key = [0u8; 32];
    for (index, value) in array.iter().enumerate().take(32) {
        key[index] = u8::try_from(value.as_u64().context("public_key entry")?)
            .context("public_key entry is wider than a byte")?;
    }
    Ok(key)
}

/// The namespace a publisher profile declares; the reference default otherwise.
fn namespace_for(path: &Path, explicit: Option<&str>) -> String {
    const DEFAULT: &str = "local-inference-lab";
    if let Some(value) = explicit.map(str::trim).filter(|value| !value.is_empty()) {
        return value.to_string();
    }
    let Ok(bytes) = std::fs::read(path) else {
        return DEFAULT.to_string();
    };
    let Ok(value) = serde_json::from_slice::<serde_json::Value>(&bytes) else {
        return DEFAULT.to_string();
    };
    let entry = value.as_array().map(|a| a[0].clone()).unwrap_or(value);
    entry
        .get("namespace")
        .and_then(|value| value.as_str())
        .filter(|value| !value.trim().is_empty())
        .unwrap_or(DEFAULT)
        .to_string()
}

/// One package's whole serving inventory, CPU-only, as one JSON document.
///
/// Every rank, every graph: the signed bytes (`plain_sha256`), the catalogue
/// rows it launches (`signature_sha256`, launch order) and the content of
/// every kernel it launches (`binding_sha256`, the same rows with each cubin's
/// SHA-256 folded in — so the same rows over a replaced cubin keep their
/// signature and change their binding). Per rank, `modules` carries the digest
/// of every cubin a graph launches.
///
/// The launched kernels are read where they live — each graph frame's own node
/// records — because a payload-2 directory row carries no `kernel_ids`: the
/// legacy field is a `Vec<u8>` that cannot name a ten-thousand-row catalogue,
/// and both payload-2 builders leave it empty. An out-of-range node is an
/// error, not a skip.
///
/// Cost: one admission per package, one cubin read per (rank, payload span),
/// and catalogue/module lookups are precomputed maps rather than per-node
/// searches. Weights, the Engram table and unreferenced modules are never
/// read. Refuses partial coverage: a module missing from the module table, a
/// cubin absent from the file table, a format-4 resource without a table-3
/// row, or an empty cubin is an error, never a silent gap.
pub fn rank_inventory(
    package: &Path,
    publisher: Option<&Path>,
    namespace: Option<&str>,
) -> Result<Value> {
    let publisher = publisher.ok_or_else(|| {
        anyhow!("graph bytes are read through the authenticated carrier; pass a publisher profile")
    })?;
    let key = publisher_key(publisher)?;
    let namespace = namespace_for(publisher, namespace);
    let mut pkg =
        Package::open(package).with_context(|| format!("opening {}", package.display()))?;
    let raw = pkg.manifest_raw.clone();
    let metadata = pkg.metadata_of(&raw)?;
    if metadata.as_payload2().is_some() {
        pkg.admit_payload2(&key, ember_core::payload2::AdmissionOptions::fast())
            .map_err(|error| anyhow!("admitting {}: {error}", package.display()))?;
    }
    let degree = metadata.ranks();
    if degree == 0 {
        bail!("{} carries no rank record", package.display());
    }

    let mut views = Vec::with_capacity(degree);
    for rank in 0..degree {
        let graphs = pkg
            .graphs_for_rank(&metadata, &key, &namespace, rank)
            .with_context(|| format!("reading {} rank {rank}", package.display()))?;
        if graphs.is_empty() {
            bail!("{} rank {rank} carries no graph", package.display());
        }
        let directory = metadata.directory_for_rank(rank)?;
        // Precomputed lookups: one catalog row and one module row per lookup,
        // never a scan per node.
        let modules: HashMap<&str, _> = directory
            .modules
            .iter()
            .map(|module| (module.name.as_str(), module))
            .collect();
        let file_of: HashMap<&str, _> = directory
            .files
            .iter()
            .map(|file| (file.name.as_str(), file))
            .collect();
        // (offset, size) → digest, so a cubin shared by catalogue rows or by
        // graphs is read and hashed once per rank.
        let mut spans = HashMap::new();
        let mut rank_modules = BTreeMap::new();
        let mut identities = vec![None; directory.catalog.len()];

        // Phase A: parse every graph frame and hash its plaintext in parallel
        // while keeping exact first-failing-graph error precedence.
        let graph_workers = if graphs.len() >= 2 {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
                .min(graphs.len())
        } else {
            1
        };
        let parsed_results: Vec<Result<(Graph, [u8; 32])>> = if graph_workers <= 1 {
            graphs
                .iter()
                .map(|graph| {
                    let parsed = Graph::parse(&graph.bytes)
                        .with_context(|| format!("parsing rank {rank} graph {}", graph.name))?;
                    let plain_sha: [u8; 32] = Sha256::digest(&graph.bytes).into();
                    Ok((parsed, plain_sha))
                })
                .collect()
        } else {
            let per_worker = graphs.len().div_ceil(graph_workers);
            let graphs_slice = graphs.as_slice();
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(graph_workers);
                for chunk in graphs_slice.chunks(per_worker) {
                    handles.push(scope.spawn(move || {
                        chunk
                            .iter()
                            .map(|graph| {
                                let parsed = Graph::parse(&graph.bytes).with_context(|| {
                                    format!("parsing rank {rank} graph {}", graph.name)
                                })?;
                                let plain_sha: [u8; 32] = Sha256::digest(&graph.bytes).into();
                                Ok((parsed, plain_sha))
                            })
                            .collect::<Vec<_>>()
                    }));
                }
                let mut all = Vec::with_capacity(graphs.len());
                for h in handles {
                    all.extend(h.join().expect("rank_inventory parse worker panicked"));
                }
                all
            })
        };
        let mut parsed_graphs = Vec::with_capacity(graphs.len());
        for res in parsed_results {
            parsed_graphs.push(res?);
        }

        // Phase B: resolve each unique catalog entry's cubin digest & ABI
        // identity once in exact graph/node order so errors and cubin reads
        // match the sequential walk identically.
        for (graph, (parsed, _)) in graphs.iter().zip(&parsed_graphs) {
            for node in parsed.nodes() {
                let id = usize::try_from(node.catalog)?;
                let row = directory.catalog.get(id).with_context(|| {
                    format!("rank {rank} graph {}: unknown kernel {id}", graph.name)
                })?;
                if identities[id].is_some() {
                    continue;
                }
                let module = modules
                    .get(row.module.as_str())
                    .with_context(|| format!("rank {rank}: unknown module {}", row.module))?;
                let file = file_of
                    .get(module.cubin.as_str())
                    .with_context(|| format!("rank {rank}: missing cubin {}", module.cubin))?;
                let span = (file.offset, file.size);
                let (size, digest) = match spans.entry(span) {
                    std::collections::hash_map::Entry::Occupied(entry) => *entry.get(),
                    std::collections::hash_map::Entry::Vacant(entry) => {
                        let bytes = cubin_plaintext(
                            &mut pkg, &metadata, &key, &namespace, &directory, span,
                        )
                        .with_context(|| format!("rank {rank} module {}", module.name))?;
                        if bytes.is_empty() {
                            bail!("rank {rank}: empty cubin {}", module.cubin);
                        }
                        *entry.insert((bytes.len(), <[u8; 32]>::from(Sha256::digest(&bytes))))
                    }
                };
                rank_modules
                    .entry(module.name.as_str())
                    .or_insert_with(|| json!({"bytes":size, "sha256":hex::encode(digest)}));
                let mut abi = Sha256::new();
                for field in [row.module.as_bytes(), row.function.as_bytes()] {
                    abi.update((field.len() as u64).to_le_bytes());
                    abi.update(field);
                }
                for width in &row.kinds {
                    abi.update(width.to_le_bytes());
                }
                let symbol: [u8; 32] = abi.finalize().into();
                let mut bound = Sha256::new();
                bound.update(symbol);
                bound.update(digest);
                identities[id] = Some((
                    symbol,
                    <[u8; 32]>::from(bound.finalize()),
                    module.name.as_str(),
                ));
            }
        }

        // Phase C: compute per-graph launch signatures & bindings in parallel
        // over the immutable `identities` table.
        let build_graph_row = |graph: &ember_core::rank::graph::RankGraph,
                               parsed: &Graph,
                               plain_sha: &[u8; 32]|
         -> Value {
            let mut signature = Sha256::new();
            for value in [
                graph.row.kind,
                graph.row.non_edge_records,
                graph.row.edge_records,
            ] {
                signature.update(value.to_le_bytes());
            }
            let mut binding = Sha256::new();
            let mut used: BTreeSet<&str> = BTreeSet::new();
            let mut launches = 0u64;
            for node in parsed.nodes() {
                let id = node.catalog as usize;
                let (symbol, bound, name) = identities[id].expect("resolved in phase B");
                signature.update(symbol);
                binding.update(bound);
                used.insert(name);
                launches += 1;
            }
            json!({
                "name": graph.name,
                "kind": graph.row.kind,
                "flags": graph.row.flags,
                "file": graph.row.file,
                "non_edge_records": graph.row.non_edge_records,
                "edge_records": graph.row.edge_records,
                "plain_bytes": graph.bytes.len(),
                "plain_sha256": hex::encode(plain_sha),
                "launches": launches,
                "modules": used,
                "signature_sha256": hex::encode(signature.finalize()),
                "binding_sha256": hex::encode(binding.finalize()),
            })
        };

        let rows: Vec<Value> = if graph_workers <= 1 {
            graphs
                .iter()
                .zip(&parsed_graphs)
                .map(|(graph, (parsed, plain_sha))| build_graph_row(graph, parsed, plain_sha))
                .collect()
        } else {
            let per_worker = graphs.len().div_ceil(graph_workers);
            let graphs_slice = graphs.as_slice();
            let parsed_slice = parsed_graphs.as_slice();
            let build_ref = &build_graph_row;
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(graph_workers);
                for (g_chunk, p_chunk) in graphs_slice
                    .chunks(per_worker)
                    .zip(parsed_slice.chunks(per_worker))
                {
                    handles.push(scope.spawn(move || {
                        g_chunk
                            .iter()
                            .zip(p_chunk)
                            .map(|(graph, (parsed, plain_sha))| build_ref(graph, parsed, plain_sha))
                            .collect::<Vec<_>>()
                    }));
                }
                let mut all = Vec::with_capacity(graphs.len());
                for h in handles {
                    all.extend(h.join().expect("rank_inventory hash worker panicked"));
                }
                all
            })
        };
        views.push(json!({
            "rank": rank,
            "graph_count": rows.len(),
            "catalog_count": directory.catalog.len(),
            "modules": rank_modules,
            "graphs": rows,
        }));
    }

    Ok(json!({
        "tool": "rank-inventory",
        "package": package.display().to_string(),
        "package_id": hex::encode(metadata.hash_a()),
        "ranks": degree,
        "namespace": namespace,
        "rank_views": views,
    }))
}

/// One module's cubin plaintext, by the format's own read path: format 4
/// decrypts its table-3 resource, format 6 reads the signed chunk-checked
/// resource, payload 2 reads the admitted planned resource.
fn cubin_plaintext(
    pkg: &mut Package,
    metadata: &Metadata<'_>,
    key: &[u8; 32],
    namespace: &str,
    directory: &ember_core::Directory,
    span: (u64, u64),
) -> Result<Vec<u8>> {
    let (offset, size) = span;
    match metadata {
        Metadata::V4(manifest) => {
            let row = directory
                .table3
                .iter()
                .find(|row| row.offset == offset)
                .with_context(|| format!("no table-3 row at +{offset:#x} for its cubin"))?;
            Ok(pkg.decrypt_resource(manifest, key, namespace, row)?)
        }
        Metadata::V6(_) => Ok(pkg.read_resource(metadata, offset, size)?),
        Metadata::P2(_) => Ok(pkg.read_payload2_resource(offset, size)?),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(name: &str) -> std::path::PathBuf {
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures")
            .join(name)
    }

    // This signed fixture intentionally carries text instead of execution frames.
    // In particular, its empty legacy kernel-ID list must not produce MATCH.
    #[test]
    fn placeholder_frame_is_not_an_empty_launch_sequence() {
        let err = rank_inventory(
            &fixture("abi5-ple-spec-tp2-prepared.safetensors"),
            Some(&fixture("publisher-abi5-fixture.json")),
            None,
        )
        .unwrap_err();
        assert!(format!("{err:#}").contains("parsing rank 0 graph decode1"));
    }

    #[test]
    fn a_missing_publisher_profile_is_refused() {
        let error = rank_inventory(
            &fixture("abi5-ple-spec-tp2-prepared.safetensors"),
            None,
            None,
        )
        .expect_err("a publisher is mandatory");
        assert!(error.to_string().contains("publisher"), "{error}");
    }
}
