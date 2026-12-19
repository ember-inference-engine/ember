//! Read-only package inspection: everything that answers a question about a
//! package without instantiating graphs or touching a GPU.
//!
//! These commands share the decoder and the catalog, and nothing else: they take
//! a path (and sometimes a manifest) and print. Keeping them here leaves `main`
//! as the dispatcher plus the two execution paths (`infer`, `serve`).

use anyhow::{Context, Result};
use ember_core::{Directory, Metadata, Package, PayloadIndex};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

use crate::publisher_key;

/// The records the signed census counts as meta, with their raw body.
///
/// An `EventWait` is one of those records; `--metas` must print it exactly as
/// the pre-change loader printed the `Meta` it decoded from, so the output
/// stays byte-identical in every Engram arm.
fn meta_records(graph: &ember_core::Graph) -> Vec<(usize, &[u8])> {
    graph
        .records
        .iter()
        .enumerate()
        .filter_map(|(index, record)| match record {
            ember_core::Record::Meta(raw) => Some((index, raw.as_slice())),
            ember_core::Record::EventWait(wait) => Some((index, wait.raw.as_slice())),
            _ => None,
        })
        .collect()
}

pub(crate) fn gaps(
    package: &Path,
    graph_name: &str,
    publisher: &Path,
    namespace: &str,
    find: Option<&str>,
    show_nodes: bool,
    show_args: bool,
    raw_args: bool,
    show_edges: bool,
    show_metas: bool,
    only: Option<usize>,
) -> Result<()> {
    let mut pkg = Package::open(package)?;
    let man_raw = pkg.manifest_raw.clone();
    let man = pkg.metadata_of(&man_raw)?;
    let dir = man.directory()?;
    let plan = ember_core::LoadPlan::build(&dir)?;
    let pk = publisher_key(publisher)?;
    let g = pkg.graph(&man, &pk, namespace, graph_name)?;

    // No lower bound on the value: the package's VAs are 0x8x_xxxxxxxx (ten
    // digits), not the 0x8000_0000_0000 I had assumed, and that assumption
    // silently dropped every reservation-3 address.
    let va_map = VaMap::new(&plan);

    // Two classes of reference: an argument that *is* a pointer, and a pointer
    // embedded in a struct (TMA descriptors carry addresses too). Both show up
    // as 8-byte aligned words inside a reservation.
    let mut hits: std::collections::BTreeMap<u64, usize> = std::collections::BTreeMap::new();
    for r in &g.records {
        let ember_core::Record::Node(n) = r else {
            continue;
        };
        for arg in &n.args {
            let mut i = 0;
            while i + 8 <= arg.len() {
                let v = u64::from_le_bytes(arg[i..i + 8].try_into().unwrap());
                if va_map.in_reservation(v) && va_map.find_allocation(v).is_none() {
                    *hits.entry(v).or_default() += 1;
                }
                i += 8;
            }
        }
    }

    if show_metas {
        for (i, raw) in meta_records(&g) {
            let hex: String = raw.iter().map(|b| format!("{b:02x}")).collect();
            println!("meta[{i}] len={} {hex}", raw.len());
        }
        return Ok(());
    }
    if show_edges {
        // Record indices are what edges point at; kernel ordinals are what
        // --only counts. Both are printed so the two can never be confused.
        let mut ordinal = std::collections::HashMap::new();
        let mut k = 0usize;
        for (i, r) in g.records.iter().enumerate() {
            if let ember_core::Record::Node(_) = r {
                ordinal.insert(i, k);
                k += 1;
            }
        }
        let label = |v: u64| -> String {
            let i = v as usize;
            match g.records.get(i) {
                Some(ember_core::Record::Node(n)) => {
                    format!("[{i}] #{}(cat[{}])", ordinal[&i], n.catalog)
                }
                Some(ember_core::Record::Bind(_)) => format!("[{i}] bind"),
                Some(ember_core::Record::Memset(m)) => {
                    format!(
                        "[{i}] memset {} + {} x {} B",
                        m.dst,
                        m.dst_offset,
                        m.bytes()
                    )
                }
                Some(ember_core::Record::EventWait(w)) => format!("[{i}] ewait {}", w.event),
                Some(ember_core::Record::Meta(_)) => format!("[{i}] meta"),
                Some(ember_core::Record::Edge(_)) => format!("[{i}] edge"),
                None => format!("[{i}] MISSING"),
            }
        };
        for e in g.edges() {
            println!(
                "edge {} -> {}  tag={:02x?}",
                label(e.from),
                label(e.to),
                e.tag
            );
        }
        return Ok(());
    }

    let mapped: u64 = plan.allocations.iter().map(|a| a.size).sum();
    println!(
        "graph {graph_name}: {} nodes; plan maps {} allocations ({} GiB)",
        g.counts().0,
        plan.allocations.len(),
        ember_core::LoadPlan::gib(mapped)
    );
    println!("unmapped addresses referenced: {}", hits.len());
    if let Some(f) = find {
        let want = u64::from_str_radix(f.trim_start_matches("0x"), 16)?;
        let mut count = 0usize;
        let mut nodes = Vec::new();
        for (i, r) in g.records.iter().enumerate() {
            let ember_core::Record::Node(n) = r else {
                continue;
            };
            for arg in &n.args {
                let mut k = 0;
                while k + 8 <= arg.len() {
                    if u64::from_le_bytes(arg[k..k + 8].try_into().unwrap()) == want {
                        count += 1;
                        if nodes.len() < 8 {
                            nodes.push((i, n.catalog, k));
                        }
                    }
                    k += 8;
                }
            }
        }
        println!(
            "{:#x} appears {}x in node args{}",
            want,
            count,
            if nodes.is_empty() {
                String::new()
            } else {
                format!(" (record/catalog/offset {nodes:?})")
            }
        );
    }
    for (v, n) in hits.iter().take(40) {
        println!("  {v:#014x}  referenced {n}x");
    }

    if show_nodes {
        println!("nodes:");
        let mut i = 0usize;
        for r in &g.records {
            let ember_core::Record::Node(n) = r else {
                continue;
            };
            if only.is_some_and(|o| o != i) {
                i += 1;
                continue;
            }
            let row = dir.catalog.get(n.catalog as usize);
            let (module, function) = match row {
                Some(row) => (row.module.as_str(), row.function.as_str()),
                None => ("?", "?"),
            };
            println!(
                "  [{i:3}] cat[{:<4}] {module:<10} {function:<8} grid={:?} block={:?} smem={} args={:?}",
                n.catalog,
                n.grid,
                n.block,
                n.shared,
                n.args.iter().map(|a| a.len()).collect::<Vec<_>>()
            );
            if raw_args {
                for (ai, arg) in n.args.iter().enumerate() {
                    let mut words: Vec<String> = arg
                        .chunks_exact(8)
                        .enumerate()
                        .map(|(k, c)| {
                            format!("w{k}=0x{:016x}", u64::from_le_bytes(c.try_into().unwrap()))
                        })
                        .collect();
                    // A trailing fraction of an 8-byte word is a scalar arg.
                    // Print it as both u32 and f32: a width/epsilon that reads
                    // as 0 or as a huge float is a different bug from one that
                    // reads as a plausible count.
                    let tail = &arg[arg.len() / 8 * 8..];
                    for (k, c) in tail.chunks_exact(4).enumerate() {
                        let v = u32::from_le_bytes(c.try_into().unwrap());
                        words.push(format!("v{k}=0x{v:08x}({v}u,{}f)", f32::from_bits(v)));
                    }
                    if !tail.is_empty() && tail.len() % 4 != 0 {
                        words.push(format!("tail={tail:02x?}"));
                    }
                    println!("        a{ai}: {}", words.join(" "));
                }
            } else if show_args {
                for (ai, arg) in n.args.iter().enumerate() {
                    let mut words = Vec::new();
                    for c in arg.chunks_exact(8) {
                        let v = u64::from_le_bytes(c.try_into().unwrap());
                        let resolved = va_map
                            .find_allocation(v)
                            .map(|a| format!("{}+{:#x}", a.name, v - a.va))
                            .or_else(|| {
                                va_map.find_reservation(v).map(|r| {
                                    format!("UNMAPPED-in-res{}(+{:#x})", r.base, v - r.base)
                                })
                            });
                        if let Some(name) = resolved {
                            words.push(format!(
                                "a{ai}[{}]={name}",
                                (c.as_ptr() as usize - arg.as_ptr() as usize) / 8
                            ));
                        }
                    }
                    if !words.is_empty() {
                        println!("        {}", words.join(" "));
                    }
                }
            }
            i += 1;
        }
    }

    // Binds are the other way a graph reads staging: a memcpy node from the
    // scheduler's execution arena into a model buffer.
    let mut binds: std::collections::BTreeMap<(String, u64, String, u64, u64), usize> =
        std::collections::BTreeMap::new();
    for r in &g.records {
        let ember_core::Record::Bind(b) = r else {
            continue;
        };
        *binds
            .entry((
                b.src.clone(),
                b.src_offset,
                b.dst.clone(),
                b.dst_offset,
                b.size,
            ))
            .or_default() += 1;
    }
    let mut rows: Vec<_> = binds.into_iter().collect();
    rows.sort_by_key(|(_, n)| std::cmp::Reverse(*n));
    println!("binds: {} distinct", rows.len());
    for ((src, so, dst, dof, size), n) in rows.iter().take(40) {
        println!("  {n:>3}x {size:>7} B  {src}+{so} -> {dst}+{dof}");
    }
    Ok(())
}

/// One row per signed group: format 4's four sections or format 6's three
/// shared groups plus one per rank. The id column is the group kind for
/// format 6 (1..3 shared, 4 per rank).
fn group_rows(metadata: &Metadata<'_>) -> Vec<(String, usize, bool)> {
    match metadata {
        Metadata::V4(m) => m
            .sections
            .iter()
            .map(|s| (s.id.to_string(), s.payload.len(), s.signature.is_some()))
            .collect(),
        Metadata::V6(f) => f
            .groups
            .iter()
            .map(|g| {
                (
                    match g.kind {
                        1 => "1 metadata".to_string(),
                        2 => "2 support".to_string(),
                        3 => "3 data".to_string(),
                        k => k.to_string(),
                    },
                    g.body.len(),
                    true,
                )
            })
            .chain(f.rank_groups.iter().map(|g| {
                (
                    format!("4 rank{}", {
                        let rank = ember_core::pb::Msg::new(g.body).u64_or(1, 0).unwrap_or(0);
                        if rank == 0 {
                            String::new()
                        } else {
                            rank.to_string()
                        }
                    }),
                    g.body.len(),
                    true,
                )
            }))
            .collect(),
        Metadata::P2(p) => vec![
            ("1 package".to_string(), p.raw.len(), false),
            ("2 deployments".to_string(), p.deployments, false),
            ("3 ranks".to_string(), p.ranks, false),
        ],
    }
}

/// The signed declaration of the packed native-tool mask.
///
/// `ember serve` needs both planes exactly once before it can mask a split
/// round: `packed_mask_contract::planes` treats none as the legacy ABI and
/// refuses a half declaration. A package that declares neither runs its native
/// tool lanes unmasked, so a package gate must tell "declared" from "absent"
/// before it reads a schema-validity delta as grammar. "declared" also requires
/// the plane layout and every split graph's geometry to pass the boot
/// attestation; the per-graph kernel binding check remains at boot.
fn packed_tool_mask_row(
    graphs: &[ember_core::manifest::ExecutionGraphRow],
    buffers: &[ember_core::manifest::SchedulerBuffer],
    vocabulary: Option<u64>,
) -> serde_json::Value {
    let plane = |name: &str| -> Vec<&ember_core::manifest::SchedulerBuffer> {
        buffers.iter().filter(|b| b.name == name).collect()
    };
    let drafts = plane("packed_grammar_drafts");
    let masks = plane("packed_grammar_mask");
    let sa_drafts = plane("sa_extension_drafts");
    let sa_lengths = plane("sa_extension_lengths");
    let sa_declared = matches!((sa_drafts.len(), sa_lengths.len()), (1, 1));
    let sa_ext_d = if sa_declared {
        sa_drafts[0].shape.get(1).copied().filter(|&d| d > 0)
    } else {
        None
    };
    let declared = matches!((drafts.len(), masks.len()), (1, 1));
    let layout_error = if declared {
        packed_mask_layout_error(drafts[0], masks[0], sa_ext_d.unwrap_or(0), vocabulary)
    } else {
        None
    };
    let mut geometries = std::collections::BTreeSet::new();
    let mut proposal_geometries = std::collections::BTreeSet::new();
    let mut verify_geometries = std::collections::BTreeSet::new();
    let mut max_split_batch = 0u64;
    let mut malformed = Vec::new();
    for graph in graphs {
        if !graph.name.starts_with("packed-proposal") && !graph.name.starts_with("packed-verify") {
            continue;
        }
        match ember_core::mtp::SplitSpecGraph::from_name(&graph.name) {
            Some(split) => {
                let pair = (split.graph.width, split.graph.drafts);
                geometries.insert(pair);
                match split.phase {
                    ember_core::mtp::SplitPhase::Proposal => {
                        proposal_geometries.insert(pair);
                    }
                    ember_core::mtp::SplitPhase::Verify => {
                        verify_geometries.insert(pair);
                    }
                }
                max_split_batch = max_split_batch.max(split.graph.batch as u64);
            }
            None => malformed.push(graph.name.as_str()),
        }
    }
    let mixed_geometry = if sa_ext_d.is_some() {
        proposal_geometries.len() > 1 || verify_geometries.len() > 1
    } else {
        geometries.len() > 1
    };
    let geometry_error = declared.then(|| {
        let batch = drafts[0].shape.first().copied().unwrap_or(0);
        let depth = drafts[0].shape.get(1).copied().unwrap_or(0);
        let width = masks[0].shape.get(1).copied().unwrap_or(0);
        if mixed_geometry {
            return "split graphs declare mixed verification geometries".to_string();
        }
        if proposal_geometries.iter().any(|&(w, d)| {
            u64::try_from(w).ok() != Some(depth + 1) || u64::try_from(d).ok() != Some(depth)
        }) || verify_geometries.iter().any(|&(w, d)| {
            u64::try_from(w).ok() != Some(width) || u64::try_from(d).ok() != Some(depth)
        }) {
            return "split graph geometry differs from the packed planes".to_string();
        }
        if max_split_batch > batch {
            return format!(
                "split graph batch {max_split_batch} exceeds the drafts plane batch {batch}"
            );
        }
        if !malformed.is_empty() {
            return format!("unparsable split graph name {:?}", malformed[0]);
        }
        String::new()
    });
    let geometry_error = geometry_error.filter(|error| !error.is_empty());
    let state = if !declared {
        if (drafts.is_empty() && masks.is_empty())
            || (drafts.len() == 1 && masks.is_empty() && sa_ext_d.is_some())
        {
            "absent"
        } else {
            "incomplete"
        }
    } else if layout_error.is_some() || geometry_error.is_some() {
        "incomplete"
    } else {
        "declared"
    };
    let dump = |planes: &[&ember_core::manifest::SchedulerBuffer]| {
        planes.first().map(|buffer| {
            serde_json::json!({
                "capacity": buffer.capacity,
                "dtype": buffer.dtype,
                "shape": buffer.shape,
            })
        })
    };
    let count = |prefix: &str| graphs.iter().filter(|g| g.name.starts_with(prefix)).count();
    serde_json::json!({
        "state": state,
        "layout_error": layout_error,
        "geometry_error": geometry_error,
        "split_geometry": {
            "mixed": mixed_geometry,
            "max_batch": max_split_batch,
            "geometries": geometries
                .iter()
                .map(|(width, drafts)| format!("{width}x{drafts}"))
                .collect::<Vec<_>>(),
        },
        "proposal_graphs": count("packed-proposal"),
        "verify_graphs": count("packed-verify"),
        "drafts": dump(&drafts),
        "mask": dump(&masks),
    })
}

fn packed_mask_layout_error(
    drafts: &ember_core::manifest::SchedulerBuffer,
    mask: &ember_core::manifest::SchedulerBuffer,
    sa_ext_d: u64,
    vocabulary: Option<u64>,
) -> Option<String> {
    let contiguous = |shape: &[u64], layout: &[u64], capacity: u64| {
        if shape.is_empty() || shape.len() != layout.len() {
            return false;
        }
        let mut words = 1u64;
        for (&len, &stride) in shape.iter().zip(layout).rev() {
            if len == 0 || stride != words {
                return false;
            }
            words = match words.checked_mul(len) {
                Some(words) => words,
                None => return false,
            };
        }
        words.checked_mul(4) == Some(capacity)
    };
    for buffer in [drafts, mask] {
        if buffer.dtype != "int32" {
            return Some(format!("{} is not int32", buffer.name));
        }
        if !contiguous(&buffer.shape, &buffer.layout, buffer.capacity) {
            return Some(format!("{} is not a contiguous int32 plane", buffer.name));
        }
    }
    let &[batch, depth] = drafts.shape.as_slice() else {
        return Some("packed_grammar_drafts is not [batch,depth]".to_string());
    };
    let &[mask_batch, width, words] = mask.shape.as_slice() else {
        return Some("packed_grammar_mask is not [batch,width,words]".to_string());
    };
    if batch == 0 || depth == 0 {
        return Some("packed grammar planes have an empty extent".to_string());
    }
    if mask_batch != batch || width != depth.saturating_add(1).saturating_add(sa_ext_d) {
        return Some("packed grammar plane shapes disagree".to_string());
    }
    if let Some(vocabulary) = vocabulary {
        if words != vocabulary.div_ceil(32) {
            return Some(format!(
                "packed_grammar_mask words {words} do not match vocabulary {vocabulary}"
            ));
        }
    }
    if width > ember_core::mtp::MAX_RECORD_TOKENS as u64 {
        return Some(format!(
            "packed grammar width {width} exceeds the record limit"
        ));
    }
    None
}

/// The `parallelism` row `inspect --json` prints for a DP-EP package.
///
/// `ParallelismContract::to_json` always carries the signed heterogeneous EP
/// receive budget, including a signed zero, so a pre-ladder gate can tell
/// "declared no overlap budget" from "this build never emitted the field". The
/// contract maximum is printed beside it so a gate can bound a proposal
/// without a second source.
fn parallelism_row(
    parallelism: &ember_core::ParallelismContract,
    per_rank_max_active: Option<usize>,
) -> serde_json::Value {
    let mut row = parallelism.to_json();
    if let Some(map) = row.as_object_mut() {
        map.insert(
            "ep_hetero_recv_tokens_max".into(),
            serde_json::json!(ember_core::parallelism::MAX_EP_HETERO_RECV_TOKENS),
        );
        if let Some(per_rank) = per_rank_max_active {
            map.insert(
                "max_concurrency_per_rank".into(),
                serde_json::json!(per_rank),
            );
            map.insert(
                "fleet_max_concurrency".into(),
                serde_json::json!(parallelism.fleet_concurrency(per_rank)),
            );
            map.insert(
                "concurrency_summary".into(),
                serde_json::json!(parallelism.concurrency_summary(per_rank)),
            );
        }
    }
    row
}

/// The payload-2 execution facts `inspect` prints: ABI, prepared contract
/// version, the tuning catalog and every referenced binding.
fn execution_rows(metadata: &Metadata<'_>) -> Option<serde_json::Value> {
    let p = metadata.as_payload2()?;
    let scheduler = p.directory.scheduler.as_ref();
    let tuning = scheduler.map(|s| s.tuning_graphs.as_slice()).unwrap_or(&[]);
    let referenced = p.referenced_tuning_graphs();
    let parsed_contract = p.model_contract();
    let contract_graphs: Vec<String> = parsed_contract
        .as_ref()
        .map(|c| c.graphs.iter().map(|g| g.name.clone()).collect())
        .unwrap_or_default();
    let vocabulary = parsed_contract.as_ref().ok().map(|c| c.vocabulary);
    Some(serde_json::json!({
        "execution_abi": p.execution_abi,
        "abi_version": p.execution_abi,
        "prepared_contract_version": p.contract_version,
        "tuning_graph_count": tuning.len(),
        "model_id": p.model_id,
        "max_sequence_tokens": p.max_sequence_tokens,
        "max_active": p.max_active,
        "tuning_graphs": tuning.iter().map(|g| serde_json::json!({
            "name": g.name,
            "outputs": g.outputs,
            "status_buffer": g.status_buffer,
        })).collect::<Vec<_>>(),
        "referenced_tuning_bindings": referenced,
        "contract_graph_count_parsed": parsed_contract.as_ref().map(|c| c.graphs.len()).ok(),
        "contract_version_parsed": parsed_contract.as_ref().map(|c| c.version).ok(),
        "contract_graph_names": contract_graphs,
        "contract_error": parsed_contract.err().map(|e| e.to_string()),
        "graphs": scheduler.map(|s| s.graphs.iter().map(|g| serde_json::json!({
            "name": g.name,
            "kind": g.kind,
            "sampling_mode": g.sampling_mode,
            "batch_capacity": g.batch_capacity,
            "token_capacity": g.token_capacity,
            "packed_token_capacity": g.packed_token_capacity,
            "prefill_capacity": g.prefill_capacity,
            "draft_tokens": g.draft_tokens,
            "confidence_width": g.confidence_width,
            "tuned_bindings": g.tuned_bindings.iter().map(|b| serde_json::json!({
                "buffer": b.buffer, "tuning_graph": b.tuning_graph})).collect::<Vec<_>>(),
        })).collect::<Vec<_>>()).unwrap_or_default(),
        "packed_tool_mask": scheduler.map(|s| packed_tool_mask_row(
            &s.graphs,
            &s.buffers,
            vocabulary,
        )),
    }))
}

pub(crate) fn one_lane_rule(path: &Path, publisher: &Path, card: &str, tp: usize) -> Result<()> {
    let package = Package::open(path)?;
    let manifest = package
        .payload2_shared()
        .context("one-lane-rule requires a signed payload-2 package")?;
    let key = publisher_key(publisher)?;
    manifest.verify_signatures(&key)?;
    manifest.validate_rank_set()?;
    anyhow::ensure!(
        tp == manifest.tensor_parallel as usize && tp == manifest.rank_views().len(),
        "requested TP{tp} does not match the signed deployment"
    );
    if let Some(p) = crate::mtp_serve::one_lane_calibration(&manifest, card, tp, &key)? {
        println!("one-lane rule=calibrated packed={p}");
    } else {
        println!("one-lane rule=estimator");
    }
    Ok(())
}

/// Inspect a package: graph list, catalog rows, allocation map and facts.
pub(crate) fn inspect(
    path: &Path,
    json: bool,
    all_graphs: bool,
    publisher: Option<&Path>,
    require_content_id: bool,
    receipt_cache: Option<&Path>,
    paranoid: bool,
) -> Result<()> {
    let path = Package::primary_path(path);
    // A container is opened so payload-2 packages work; a bare manifest blob
    // keeps the old raw path. `raw` is owned here, so metadata may borrow it.
    let mut pkg = None;
    let raw = {
        let mut f =
            std::fs::File::open(&path).with_context(|| format!("open {}", path.display()))?;
        let mut first = [0u8; 8];
        let n = std::io::Read::read(&mut f, &mut first)?;
        let looks_container =
            n == 8 && u64::from_le_bytes(first) > 0 && u64::from_le_bytes(first) < 1 << 24;
        if looks_container {
            let p = Package::open(&path)?;
            let raw = p.manifest_raw.clone();
            pkg = Some(p);
            raw
        } else {
            std::fs::read(&path)?
        }
    };
    let man = match &pkg {
        Some(p) => p.metadata_of(&raw)?,
        None => Metadata::parse(&raw, u64::MAX)?,
    };
    let facts = man.facts()?;
    let dir = man.directory()?;
    // The read-only path without a publisher performs no signature check, but
    // it still validates the complete ordered rank set. An incoherent set
    // (missing/duplicate/reordered/extra rank or wrong world size) is refused
    // before any manifest view prints. A coherent multi-rank package prints
    // only the selected rank's view and never a MATCH/VERIFIED verdict.
    if publisher.is_none() {
        if let Some(p2) = man.as_payload2() {
            p2.validate_rank_set()?;
        }
    }
    let content = ember_core::content::read(&man)?;
    if let Some(id) = &content {
        id.validate()?;
    }
    if require_content_id && content.is_none() {
        anyhow::bail!(
            "manifest has no content_id and --require-content-id was requested \
             (legacy package; re-cut it to obtain a content identity)"
        );
    }
    // A payload-2 declaration is checked before this read-only view is printed.
    // With a publisher profile the full authentication gate always runs, even
    // when the package declares no content id: signatures and stored data are
    // authenticated, then a present declaration is compared. Without a
    // publisher the digest is still recomputed against the signed declaration,
    // and the output says so rather than claiming a signature check that did
    // not happen.
    let mut content_recomputed: Option<[u8; 32]> = None;
    let mut content_verified = false;
    if let Some(package) = pkg.as_mut() {
        if let Some(profile) = publisher {
            // Payload-2 authenticates the whole declared package even when it
            // has no content id; for formats 4/6 this compares a declaration
            // when one is present.
            let key = publisher_key(profile)?;
            crate::readonly::admit_readonly(
                package,
                &key,
                &path,
                profile,
                receipt_cache,
                paranoid,
            )?;
            let check = package.verify_content(&key)?;
            content_recomputed = check.recomputed;
            content_verified = check.verified;
        } else if content.is_some() {
            if let Some(p2) = man.as_payload2() {
                let recomputed = p2.recompute_content_id()?;
                if Some(recomputed) != content.as_ref().map(|id| id.digest) {
                    anyhow::bail!(
                        "content_id mismatch: the signed declaration is {} but the packaged \
                         content hashes to {}",
                        content
                            .as_ref()
                            .map(ember_core::ContentIdentity::hex)
                            .unwrap_or_default(),
                        hex::encode(recomputed)
                    );
                }
                content_recomputed = Some(recomputed);
            }
        }
    }
    let execution = execution_rows(&man);
    let parallelism = man.parallelism()?;
    let narrow_catalog = if let Some(sched) = dir.scheduler.as_ref() {
        let has_narrow_graphs = sched
            .graphs
            .iter()
            .any(|g| ember_core::is_narrow_graph_name(&g.name));
        if parallelism.supports_narrow_mode() || has_narrow_graphs {
            Some(
                crate::dual_mode::NarrowCatalogPartition::from_execution_graphs(
                    &sched.graphs,
                    &parallelism,
                )
                .with_context(|| format!("{} carries an invalid narrow catalog", path.display()))?,
            )
        } else {
            None
        }
    } else if parallelism.supports_narrow_mode() {
        anyhow::bail!(
            "{} declares narrow_mode but carries no scheduler execution graph table",
            path.display()
        );
    } else {
        None
    };
    if json {
        let mut doc = serde_json::json!({
            "version": man.version(),
            "package_id": hex::encode(man.hash_a()),
            "content_id": content.as_ref().map(ember_core::ContentIdentity::hex),
            "content_version": content.as_ref().map(|c| c.version),
            "content_algorithm": content.as_ref().map(|c| c.algorithm.clone()),
            "content_sections": content.as_ref().map(|c| c.sections.clone()),
            "content_recomputed_id": content_recomputed.map(hex::encode),
            "content_verified": content_verified,
            "key_fingerprint": hex::encode(man.hash_b()),
            "groups": group_rows(&man).iter().map(|(id, len, signed)| serde_json::json!({
                "id": id, "payload_len": len, "signed": signed})).collect::<Vec<_>>(),
            "namespace": facts.namespace,
            "source": facts.source,
            "blobs": facts.info.blobs,
            "sampling": facts.info.sampling,
            "tokens": facts.info.tokens,
            "base_model": facts.info.base,
            "engram": facts.info.engram,
            "payload2_engram": man.as_payload2().and_then(|package| package.engram.as_ref()),
            "directory": {
                "context": dir.context,
                "magic": hex::encode(&dir.magic),
                "devices": dir.devices.len(),
                "modules": dir.modules.len(),
                "catalog": dir.catalog.len(),
                "graphs": dir.graphs.len(),
                "files": dir.files.len(),
                "table3": dir.table3.len(),
                "table4": dir.table4.len(),
                "footer": dir.footer,
            }
        });
        if let (Some(execution), Some(object)) = (execution, doc.as_object_mut()) {
            object.insert("execution".into(), execution);
        }
        if parallelism.is_dp_ep() {
            if let Some(object) = doc.as_object_mut() {
                let per_rank = man
                    .as_payload2()
                    .map(|p| p.max_active as usize)
                    .filter(|&n| n > 0);
                object.insert(
                    "parallelism".into(),
                    parallelism_row(&parallelism, per_rank),
                );
            }
        }
        if let (Some(catalog), Some(object)) = (&narrow_catalog, doc.as_object_mut()) {
            object.insert("narrow_catalog".into(), catalog.to_json());
        }
        // The two halves of the frontend declaration. `verify-package` diffs
        // them against the base package: only the vision arm may differ.
        //
        // Read them the way the engine does (`PackageContracts::load_signed`):
        // payload format 2 keeps the frontend contract in its signed
        // deployment body and the settings in the package body's field 6, so
        // a tail scan finds neither. A signed declaration that fails to parse
        // is an error, never a cue to scan for a guessed frontend.
        let contract =
            match man.as_payload2() {
                Some(package) => Some(package.model_contract().with_context(|| {
                    format!("{} carries no signed model contract", path.display())
                })?),
                None => ember_core::parse_model_contract(&raw),
            };
        if let Some(contract) = contract {
            if let Some(object) = doc.as_object_mut() {
                object.insert(
                    "frontend".into(),
                    crate::commands::frontend_contract_json(&contract.frontend),
                );
            }
        }
        let settings = man
            .frontend_settings()
            .with_context(|| format!("{} carries malformed frontend settings", path.display()))?;
        if let Some(object) = doc.as_object_mut() {
            object.insert(
                "frontend_settings".into(),
                crate::commands::frontend_settings_json(&settings),
            );
        }
        println!("{}", serde_json::to_string_pretty(&doc)?);
        return Ok(());
    }
    println!("container: {}", path.display());
    println!("manifest version {}", man.version());
    println!("package id      {}", hex::encode(man.hash_a()));
    match &content {
        Some(id) => {
            println!(
                "content id      {} (v{} {}, sections {})",
                id.hex(),
                id.version,
                id.algorithm,
                id.sections.join(",")
            );
            match content_recomputed {
                Some(_) if content_verified => {
                    println!("content         VERIFIED  digest matches; signed bodies verified")
                }
                Some(recomputed) => println!(
                    "content         MATCH  recomputed {}; signature not checked \
                     (pass --publisher to authenticate)",
                    hex::encode(recomputed)
                ),
                None => println!(
                    "content         declared; this format needs --publisher to recompute it"
                ),
            }
        }
        None => println!("content id      absent (legacy package_id only)"),
    }
    println!("key fingerprint {}", hex::encode(man.hash_b()));
    println!("cuda context    {}", dir.context.summary());
    for (id, len, signed) in group_rows(&man) {
        // Format 4 printed `section N` for fifteen releases; format 6 prints
        // `group N` the way the upstream reader names its signature groups.
        match &man {
            Metadata::V4(_) => println!(
                "  section {}  {:>9} B  {}",
                id,
                len,
                if signed { "signed" } else { "UNSIGNED" }
            ),
            Metadata::V6(_) => println!(
                "  group {:<12} {:>9} B  {}",
                id,
                len,
                if signed { "signed" } else { "UNSIGNED" }
            ),
            Metadata::P2(_) => println!(
                "  group {:<12} {:>9} B  {}",
                id,
                len,
                if signed { "signed" } else { "UNSIGNED" }
            ),
        }
    }
    if let Some(p) = man.as_payload2() {
        println!("execution ABI   {}", p.execution_abi);
        println!("prepared contract {}", p.contract_version);
        println!("model id        {}", p.model_id);
        if parallelism.is_dp_ep() {
            println!("parallelism     {}", parallelism.summary());
            println!(
                "concurrency     {} (DP{}-EP{})",
                parallelism.concurrency_summary(p.max_active as usize),
                parallelism.dp_world_size,
                parallelism.ep_world_size,
            );
        }
        if let Some(catalog) = &narrow_catalog {
            println!("narrow catalog  {}", catalog.summary());
        }
        if let Some(engram) = &p.engram {
            println!(
                "engram          {} table(s), compressed vocabulary {}, pad id {}",
                engram.tables.len(),
                engram.compressed_vocabulary,
                engram.pad_token_id
            );
            for table in &engram.tables {
                let (weight_row, scale_row) = table.row_geometry();
                println!(
                    "  layer {:<4} rows {:>12} rank {} span {}..{}  {} B/row weights + {} B/row scales  {}  global_scale {:e}",
                    table.layer,
                    table.rows,
                    table.selected_rank,
                    table.selected_first_row,
                    table.selected_first_row + table.selected_rows,
                    weight_row,
                    scale_row,
                    table.encoding_label(),
                    table.global_scale
                );
            }
        } else {
            println!("engram          none");
        }
        let scheduler = p.directory.scheduler.as_ref();
        let tuning = scheduler.map(|s| s.tuning_graphs.len()).unwrap_or(0);
        println!("tuning graphs   {tuning}");
        let referenced = p.referenced_tuning_graphs();
        println!(
            "referenced tuning bindings {}",
            if referenced.is_empty() {
                "(none)".to_string()
            } else {
                referenced.join(", ")
            }
        );
        if let Some(scheduler) = scheduler {
            for graph in &scheduler.graphs {
                if graph.tuned_bindings.is_empty() {
                    continue;
                }
                let bindings: Vec<String> = graph
                    .tuned_bindings
                    .iter()
                    .map(|b| format!("{}<-{}", b.buffer, b.tuning_graph))
                    .collect();
                println!("  {}  {}", graph.name, bindings.join(", "));
            }
        }
    }
    println!("namespace       {}", facts.namespace);
    println!("source          {}", facts.source);
    if let Some(b) = &facts.info.base {
        println!(
            "base model      {} @ {}",
            b.id,
            &b.commit[..16.min(b.commit.len())]
        );
        println!(
            "  pages {}  hidden {:?}  vocab {}  context {}  spec {}  arch {}",
            b.pages,
            b.plan.geom.first().copied(),
            b.plan.vocab,
            b.max_context,
            b.spec,
            b.arch
        );
        println!(
            "  tp {}  buffers {}  plan geom {:?}",
            b.plan.tp,
            b.plan.buffers.len(),
            b.plan.geom
        );
    }
    if let Some(e) = &facts.info.engram {
        println!(
            "engram           vocab {} planes {:?}  scale_block {}  global_scale {:e}",
            e.vocab, e.plane_weights, e.scale_block, e.global_scale
        );
    }
    if let Some(sm) = &facts.info.sampling {
        println!(
            "sampling         temperature {} top_p {} top_k {} min_p {} repeat {} seed {}",
            sm.temperature, sm.top_p, sm.top_k, sm.min_p, sm.repeat_penalty, sm.seed
        );
    }
    if let Some(t) = &facts.info.tokens {
        println!(
            "tokens           eos {:?} ids {:?} eot {:?} special {:?}",
            t.eos, t.eos_ids, t.eot, t.special
        );
    }
    // Tensor-parallel packages carry one directory per rank; single-GPU ones
    // carry exactly one. Format 4 also lists the payload's companion files.
    println!("ranks             {}", man.ranks());
    if let Some(m) = man.as_manifest() {
        if m.ranks() > 1 {
            let idx: Vec<String> = m
                .directories()
                .iter()
                .map(|(r, _)| r.unwrap_or(0).to_string())
                .collect();
            println!("  (directory rank indices {})", idx.join(","));
        }
    }
    if let Ok(ext) = man.external() {
        if !ext.shards.is_empty() {
            let total: u64 = ext.shards.iter().map(|s| s.size).sum();
            println!(
                "payload          {} B primary + {} companion file(s), declared total {} B",
                ext.size,
                ext.shards.len(),
                total
            );
            println!("  payload sha256  {}", hex::encode(&ext.sha256));
            for sh in &ext.shards {
                println!("  shard {:>13} B  {}", sh.size, sh.name);
            }
        }
    }
    if let Some(m) = man.as_manifest() {
        if m.ranks() > 1 {
            println!("per-rank directories");
            for (i, (rank, payload)) in m.directories().iter().enumerate() {
                match Directory::parse(payload) {
                    Ok(d) => println!(
                        "  rank {:<2} devices {:<4} modules {:<5} catalog {:<5} graphs {:<4} files {}",
                        rank.unwrap_or(0),
                        d.devices.len(),
                        d.modules.len(),
                        d.catalog.len(),
                        d.graphs.len(),
                        d.files.len()
                    ),
                    Err(e) => println!("  rank {} (index {i}) unreadable: {e}", rank.unwrap_or(0)),
                }
            }
        }
    }
    if let Some(f6) = man.as_format6() {
        let executables: usize = f6.ranks.iter().map(|r| r.executables.len()).sum();
        let support: usize = f6
            .resources
            .values()
            .filter(|(compressed, _)| !*compressed)
            .count();
        let rank_bytes: u64 = f6.data.iter().skip(1).map(|d| d.nbytes).sum();
        println!(
            "catalog          {executables} executable(s) · {support} plaintext support resource(s)"
        );
        println!(
            "stored data       {} B across {} range(s)",
            f6.data.iter().map(|d| d.nbytes).sum::<u64>(),
            f6.data.len()
        );
        if rank_bytes > 0 {
            println!(
                "  weights         {} B ({:.2} GiB), digest verified at load",
                rank_bytes,
                rank_bytes as f64 / (1u64 << 30) as f64
            );
        }
        if let Some(sched) = &dir.scheduler {
            println!("concurrency       {}", sched.concurrency);
        }
        println!("development       {}", f6.development);
    }
    println!("directory");
    println!("  magic           {}", hex::encode(&dir.magic));
    println!(
        "  devices {}  modules {}  catalog {}  graphs {}  files {}",
        dir.devices.len(),
        dir.modules.len(),
        dir.catalog.len(),
        dir.graphs.len(),
        dir.files.len()
    );
    if man.as_manifest().is_some() {
        println!(
            "  table3 {} rows  table4 {} rows",
            dir.table3.len(),
            dir.table4.len()
        );
        println!(
            "  footer total {}  external {}",
            dir.footer.total, dir.footer.external
        );
    }
    let index = PayloadIndex::from_directory(&dir);
    println!("  stored bytes    {}", index.stored_bytes());
    println!("graphs            {}", dir.graphs.len());
    let shown = if all_graphs { dir.graphs.len() } else { 6 };
    for g in dir.graphs.iter().take(shown) {
        println!(
            "  {:<20} {:<12} records {}/{}  kernels {}",
            g.name,
            g.file,
            g.non_edge_records,
            g.edge_records,
            g.kernel_ids.len()
        );
    }
    Ok(())
}

/// The catalogue + plaintext-digest document `tools/verify-package` consumes.
///
/// Every graph's `signature_sha256` covers the declared row (kind, record
/// counts, ordered kernel catalogue entries and their argument widths) and
/// `plain_sha256` covers the bytes the runtime instantiates. A graph that did
/// not change must keep both; a changed `signature_sha256` with an unchanged
/// `plain_sha256` means the catalogue was rewritten around identical graph
/// bytes.
fn graph_signature(directory: &Directory, row: &ember_core::GraphRow) -> String {
    let mut text = format!(
        "kind={}\nrecords={}/{}\n",
        row.kind, row.non_edge_records, row.edge_records
    );
    for id in &row.kernel_ids {
        match directory.catalog.get(*id as usize) {
            Some(catalog) => {
                let kinds: Vec<String> = catalog.kinds.iter().map(u32::to_string).collect();
                text.push_str(&format!(
                    "{}.{}({})\n",
                    catalog.module,
                    catalog.function,
                    kinds.join(",")
                ));
            }
            // A row that names a catalog entry the directory does not carry is
            // a broken package, not a silent skip: encode the miss so two
            // packages cannot share a signature across it.
            None => text.push_str(&format!("missing-catalog-entry({id})\n")),
        }
    }
    text
}

fn selected_ranks(spec: &str, degree: usize) -> Result<Vec<usize>> {
    let spec = spec.trim();
    if spec == "all" {
        return Ok((0..degree).collect());
    }
    let mut ranks = Vec::new();
    for part in spec.split(',') {
        let part = part.trim();
        let rank: usize = part
            .parse()
            .with_context(|| format!("--ranks entry {part:?} is not a rank id or `all`"))?;
        if rank >= degree {
            anyhow::bail!("--ranks names rank {rank} but the package carries {degree} rank(s)");
        }
        if ranks.contains(&rank) {
            anyhow::bail!("--ranks names rank {rank} twice");
        }
        ranks.push(rank);
    }
    if ranks.is_empty() {
        anyhow::bail!("--ranks is empty; pass `all` or at least one rank id");
    }
    Ok(ranks)
}

fn graphs_document(
    pkg: &mut Package,
    man: &Metadata<'_>,
    key: &[u8; 32],
    namespace: &str,
    selected: &[usize],
    path: &Path,
) -> Result<serde_json::Value> {
    let mut views = Vec::with_capacity(selected.len());
    for &rank in selected {
        let directory = man.directory_for_rank(rank)?;
        // The authenticated carrier returns the rank's own signed rows; rank
        // `r > 0` never falls back to rank 0's catalogue.
        let graphs = pkg.graphs_for_rank(man, key, namespace, rank)?;
        let catalog: Vec<serde_json::Value> = directory
            .catalog
            .iter()
            .enumerate()
            .map(|(index, row)| {
                serde_json::json!({
                    "index": index,
                    "module": row.module,
                    "function": row.function,
                    "kinds": row.kinds,
                })
            })
            .collect();
        let rows: Vec<serde_json::Value> = graphs
            .iter()
            .map(|graph| {
                let signature = graph_signature(&directory, &graph.row);
                serde_json::json!({
                    "name": graph.name,
                    "kind": graph.row.kind,
                    "file": graph.row.file,
                    "non_edge_records": graph.row.non_edge_records,
                    "edge_records": graph.row.edge_records,
                    "kernel_ids": graph.row.kernel_ids,
                    "kernel_count": graph.row.kernel_ids.len(),
                    "signature_sha256": hex::encode(Sha256::digest(signature.as_bytes())),
                    "plain_bytes": graph.bytes.len(),
                    "plain_sha256": hex::encode(Sha256::digest(&graph.bytes)),
                })
            })
            .collect();
        views.push(serde_json::json!({
            "rank": rank,
            "catalog_count": catalog.len(),
            "catalog": catalog,
            "graph_count": rows.len(),
            "graphs": rows,
        }));
    }
    Ok(serde_json::json!({
        "package": path.display().to_string(),
        "package_id": hex::encode(man.hash_a()),
        "version": man.version(),
        "ranks": man.ranks(),
        "namespace": namespace,
        "authenticated": true,
        "rank_views": views,
    }))
}

/// `ember graphs`: the machine-readable graph catalogue, with the digest of
/// every graph's stored bytes.
pub(crate) fn graphs_cmd(
    package: &Path,
    json: bool,
    publisher: &Path,
    namespace: Option<&str>,
    ranks: &str,
    receipt_cache: Option<&Path>,
    paranoid: bool,
) -> Result<()> {
    let path = Package::primary_path(package);
    // A bare `flare.metadata` blob has no payload, so it carries none of the
    // graph bytes this command digests. Refuse by name instead of letting the
    // container reader report an implausible header length.
    {
        let mut f =
            std::fs::File::open(&path).with_context(|| format!("open {}", path.display()))?;
        let mut first = [0u8; 8];
        let n = std::io::Read::read(&mut f, &mut first)?;
        let looks_container =
            n == 8 && u64::from_le_bytes(first) > 0 && u64::from_le_bytes(first) < 1 << 24;
        if !looks_container {
            anyhow::bail!(
                "{} is not a package container; `graphs` digests the payload, so a bare \
                 manifest blob cannot be checked",
                path.display()
            );
        }
    }
    let mut pkg = Package::open(&path)?;
    let raw = pkg.manifest_raw.clone();
    let man = pkg.metadata_of(&raw)?;
    let degree = man.ranks();
    if degree == 0 {
        anyhow::bail!("{} carries no rank record", path.display());
    }
    let selected = selected_ranks(ranks, degree)?;
    let key = publisher_key(publisher)?;
    let namespace = crate::namespace_for(publisher, namespace);
    // Admission runs before any graph byte is read: payload-2 materializes its
    // synthetic image only after the signed bodies and stored-data commitments
    // verify. A warm receipt makes this the cheap path.
    crate::readonly::admit_readonly(&pkg, &key, &path, publisher, receipt_cache, paranoid)?;
    let doc = graphs_document(&mut pkg, &man, &key, &namespace, &selected, &path)?;
    if json {
        println!("{}", serde_json::to_string_pretty(&doc)?);
        return Ok(());
    }
    println!("package         {}", path.display());
    println!("package id      {}", hex::encode(man.hash_a()));
    println!("version         {}", man.version());
    println!("ranks           {degree}");
    println!("namespace       {namespace}");
    for view in doc["rank_views"].as_array().expect("built above") {
        println!(
            "rank {}          {} kernel(s), {} graph(s)",
            view["rank"], view["catalog_count"], view["graph_count"]
        );
        for graph in view["graphs"].as_array().expect("built above") {
            println!(
                "  {:<20} {:<16} records {}/{}  kernels {}  bytes {}  sha256 {}",
                graph["name"].as_str().unwrap_or(""),
                graph["file"].as_str().unwrap_or(""),
                graph["non_edge_records"],
                graph["edge_records"],
                graph["kernel_count"],
                graph["plain_bytes"],
                graph["plain_sha256"].as_str().unwrap_or(""),
            );
        }
    }
    Ok(())
}

/// Open a package and, for payload format 2, authenticate it before any
/// frontend asset can be read. The tokenizer and chat template are signed
/// assets; [`ember_core::Package::read_blob`] refuses them until every signed
/// body and stored-data commitment has verified.
pub(crate) fn open_authenticated_for_assets(
    package: &Path,
    publisher: Option<&Path>,
    require_content_id: bool,
    receipt_cache: Option<&Path>,
    paranoid: bool,
) -> Result<Package> {
    let pkg = Package::open(package)?;
    // The presence requirement is read from the signed envelope before
    // payload-2 authentication. A present declaration is then recomputed by
    // authentication, before any tokenizer asset is materialized.
    if require_content_id {
        let raw = pkg.manifest_raw.clone();
        let man = pkg.metadata_of(&raw)?;
        if ember_core::content::read(&man)?.is_none() {
            anyhow::bail!(
                "manifest has no content_id and --require-content-id was requested \
                 (legacy package; re-cut it to obtain a content identity)"
            );
        }
    }
    if pkg.payload2_shared().is_some() {
        let publisher = publisher.ok_or_else(|| {
            anyhow::anyhow!(
                "payload-format-2 packages must be authenticated before their frontend \
                 assets are read; pass --publisher"
            )
        })?;
        let key = publisher_key(publisher)?;
        crate::readonly::admit_readonly(&pkg, &key, package, publisher, receipt_cache, paranoid)?;
    }
    Ok(pkg)
}

pub(crate) fn tokens(
    package: &Path,
    text: Option<String>,
    text_file: Option<PathBuf>,
    ids: Option<String>,
    info: bool,
    dump: Option<PathBuf>,
    chat: Option<String>,
    chat_file: Option<PathBuf>,
    render_text: bool,
    publisher: Option<&Path>,
    require_content_id: bool,
    json: bool,
    receipt_cache: Option<&Path>,
    paranoid: bool,
) -> Result<()> {
    // Authenticate before the first asset read: a payload-2 tokenizer is
    // available only through the verified synthetic image. Legacy formats have
    // no payload-2 view and keep working without a publisher profile.
    let mut pkg = open_authenticated_for_assets(
        package,
        publisher,
        require_content_id,
        receipt_cache,
        paranoid,
    )?;
    let blob = pkg.read_blob("tokenizer")?;
    // The template decides the turn markers, so a render made without it is a
    // different prompt from the one the package declares.
    let style = pkg
        .read_blob("chat_template")
        .ok()
        .and_then(|b| String::from_utf8(b).ok())
        .map(|t| ember_core::chat::TemplateStyle::of(&t))
        .unwrap_or_default();
    if let Some(dir) = dump {
        std::fs::create_dir_all(&dir)?;
        std::fs::write(dir.join("tokenizer.json"), &blob)?;
        // The chat template is a separate blob: raw Jinja, no JSON wrapper.
        let tmpl = pkg.read_blob("chat_template")?;
        std::fs::write(dir.join("chat_template.txt"), &tmpl)?;
        println!(
            "wrote {} ({} B) and chat_template.txt ({} B) to {}",
            dir.join("tokenizer.json").display(),
            blob.len(),
            tmpl.len(),
            dir.display()
        );
        return Ok(());
    }
    let tok = ember_core::Tokenizer::from_json(&blob)?;
    if info {
        let doc = serde_json::json!({
            "blob_bytes": blob.len(),
            "vocab": tok.vocab_len(),
            "merges": tok.merges_len(),
            "added_tokens": tok.added_tokens().len(),
        });
        if json {
            println!("{}", serde_json::to_string_pretty(&doc)?);
        } else {
            println!(
                "Tokeniser.  {} B, {} vocab, {} merges, {} added",
                blob.len(),
                tok.vocab_len(),
                tok.merges_len(),
                tok.added_tokens().len()
            );
            for a in tok.added_tokens() {
                println!(
                    "  id {:6}  {}{}",
                    a.id,
                    a.content,
                    if a.special { "  (special)" } else { "" }
                );
            }
        }
        return Ok(());
    }
    let chat = match (chat, chat_file) {
        (Some(_), Some(_)) => anyhow::bail!("give --chat or --chat-file, not both"),
        (Some(msg), None) => Some(msg),
        (None, Some(path)) => Some(
            std::fs::read_to_string(&path)
                .with_context(|| format!("reading the chat message from {}", path.display()))?,
        ),
        (None, None) => None,
    };
    if let Some(msg) = chat {
        let opts = ember_core::RenderOptions {
            style,
            ..ember_core::RenderOptions::default()
        };
        let rendered = ember_core::render_chat(&[ember_core::Message::user(msg)], &opts)?;
        if render_text {
            print!("{rendered}");
            return Ok(());
        }
        let out = tok.encode(&rendered)?;
        if json {
            println!("{}", serde_json::to_string(&out)?);
        } else {
            println!(
                "{} token(s) from a {} byte prompt: {}",
                out.len(),
                rendered.len(),
                out.iter()
                    .map(|i| i.to_string())
                    .collect::<Vec<_>>()
                    .join(",")
            );
        }
        return Ok(());
    }
    // A full-context prompt is larger than the 128 KiB argv limit, so the recipe
    // measures it through a file. `--text` and `--text-file` are one input.
    let text = match (text, text_file) {
        (Some(_), Some(_)) => anyhow::bail!("give --text or --text-file, not both"),
        (Some(text), None) => Some(text),
        (None, Some(path)) => Some(std::fs::read_to_string(&path)?),
        (None, None) => None,
    };
    if let Some(text) = text {
        let out = tok.encode(&text)?;
        if json {
            println!("{}", serde_json::to_string(&out)?);
        } else {
            println!(
                "{} token(s): {}",
                out.len(),
                out.iter()
                    .map(|i| i.to_string())
                    .collect::<Vec<_>>()
                    .join(",")
            );
        }
        return Ok(());
    }
    if let Some(ids) = ids {
        let parsed: Vec<u32> = ids
            .split(',')
            .filter(|s| !s.trim().is_empty())
            .map(|s| {
                s.trim()
                    .parse::<u32>()
                    .map_err(|e| anyhow::anyhow!("bad id {s:?}: {e}"))
            })
            .collect::<Result<_>>()?;
        println!("{}", tok.decode(&parsed)?);
        return Ok(());
    }
    anyhow::bail!("give --text, --ids or --info");
}

pub(crate) fn plan_cmd(
    manifest: &Path,
    boot: bool,
    json: bool,
    rank: Option<usize>,
    publisher: Option<&Path>,
    require_content_id: bool,
    defer_byte_proof: bool,
    receipt_cache: Option<&Path>,
    paranoid: bool,
) -> Result<()> {
    let manifest = Package::primary_path(manifest);
    // A container is opened so a payload-2 package can authenticate before its
    // contract is planned; a bare manifest blob keeps the raw path.
    let mut pkg = None;
    let raw = {
        let mut f = std::fs::File::open(&manifest)
            .with_context(|| format!("open {}", manifest.display()))?;
        let mut first = [0u8; 8];
        let n = std::io::Read::read(&mut f, &mut first)?;
        let looks_container =
            n == 8 && u64::from_le_bytes(first) > 0 && u64::from_le_bytes(first) < 1 << 24;
        if looks_container {
            let p = Package::open(&manifest)?;
            let raw = p.manifest_raw.clone();
            pkg = Some(p);
            raw
        } else {
            std::fs::read(&manifest)?
        }
    };
    let man = match &pkg {
        Some(p) => p.metadata_of(&raw)?,
        None => Metadata::parse(&raw, u64::MAX)?,
    };
    // The presence requirement is checked from the signed envelope before any
    // payload-2 authentication or materialization; a present id is then
    // recomputed by authentication.
    if require_content_id && ember_core::content::read(&man)?.is_none() {
        anyhow::bail!(
            "manifest has no content_id and --require-content-id was requested \
             (legacy package; re-cut it to obtain a content identity)"
        );
    }
    // A payload-2 plan consumes the signed contract and page geometry. Those
    // are trusted only after admission; a diagnostic plan therefore needs the
    // publisher profile explicitly, exactly like `serve`/`load`.
    // `--defer-byte-proof`: the deferred pass is held off for the whole
    // command and dies with the process, so nothing hashes the payloads.
    let mut _byte_pass_held = None;
    if man.as_payload2().is_some() {
        let publisher = publisher.ok_or_else(|| {
            anyhow::anyhow!(
                "payload-format-2 packages must be authenticated before their contract or \
                 page geometry is planned; pass --publisher"
            )
        })?;
        let key = publisher_key(publisher)?;
        let pkg = pkg.as_ref().expect("opened above");
        if defer_byte_proof {
            let payload2 = pkg.payload2_shared().expect("a payload-2 package");
            _byte_pass_held = Some(payload2.foreground_hold());
            payload2.admit(&key, ember_core::payload2::AdmissionOptions::fast())?;
            eprintln!(
                "[  warn  ] --defer-byte-proof: signatures and structure verified; stored \
                 payload bytes were NOT verified"
            );
        } else {
            crate::readonly::admit_readonly(
                pkg,
                &key,
                &manifest,
                publisher,
                receipt_cache,
                paranoid,
            )?;
        }
    }
    // Fail closed on the tuning preflight before any plan is printed. ABI5
    // checks the selected rank's own directory; formats 4/6 keep rank 0.
    let view =
        ember_core::rank::plan_rank(&man, rank).map_err(|error| anyhow::anyhow!("{error}"))?;
    if let Some(p2) = man.as_payload2() {
        p2.preflight_for_rank(view.selection.rank as u32)?;
    } else {
        man.preflight()?;
    }
    let plan = &view.load.plan;
    let kv_planes = crate::session::kv_plane_ledger(plan);
    let p2_modules = man
        .as_payload2()
        .and_then(|p2| p2.rank_view(view.selection.rank as u32).ok())
        .map(ember_core::payload2::Payload2RankView::module_summaries);
    let memory_inventory = crate::vram_ledger::compute_memory_inventory(
        plan,
        &view.load.directory,
        p2_modules.as_deref(),
    );
    if json {
        let mut doc = serde_json::to_value(plan)?;
        if let Some(object) = doc.as_object_mut() {
            object.insert(
                "kv_planes".into(),
                serde_json::json!({
                    "count": kv_planes.count,
                    "page_bytes": kv_planes.page_bytes,
                    "declared_pages": kv_planes.declared_pages,
                    "state_rows": kv_planes.state_rows,
                    "state_row_bytes": kv_planes.state_row_bytes,
                    "shadowed": kv_planes.shadowed,
                }),
            );
            object.insert(
                "memory_inventory".into(),
                serde_json::to_value(&memory_inventory)?,
            );
        }
        println!("{}", serde_json::to_string_pretty(&doc)?);
        return Ok(());
    }
    if boot {
        println!(
            "[    OK    ] Verify package.  {} signature group(s)",
            group_rows(&man).len()
        );
        println!(
            "[    OK    ] Prepare model.  rank {}/{}",
            view.selection.rank, view.selection.degree
        );
        println!(
            "[    OK    ] Allocate model memory.  {:.1} GiB GPU",
            ember_core::LoadPlan::gib(plan.model_bytes)
        );
        println!(
            "[    OK    ] Load weights.  {:.1} GiB",
            ember_core::LoadPlan::gib(plan.stored_bytes)
        );
        println!(
            "[    OK    ] Prepare kernels.  {} catalog rows, {} modules",
            plan.kernels, plan.modules
        );
        println!(
            "[    OK    ] Prepare execution.  concurrency {}",
            plan.concurrency
        );
        println!(
            "[    OK    ] Prepare staging.  {} scheduler buffers, state pool {} B",
            plan.scheduler_buffers, plan.state_pool_bytes
        );
        println!("[    OK    ] Start server.  (dry run: no GPU)");
        println!();
    }
    println!("reservations:");
    for (i, r) in plan.reservations.iter().enumerate() {
        println!(
            "  [{}] base {:#014x}  size {:>13} B  ({:.1} GiB)",
            i,
            r.base,
            r.size,
            ember_core::LoadPlan::gib(r.size)
        );
    }
    println!(
        "allocations: {}  model {:.2} GiB  stored {:.2} GiB  payload-bearing {}",
        plan.allocations.len(),
        ember_core::LoadPlan::gib(plan.model_bytes),
        ember_core::LoadPlan::gib(plan.stored_bytes),
        plan.storage_allocations().count()
    );
    println!(
        "modules {}  catalog {}  graphs {}  concurrency {}  scheduler buffers {}  state pool {} B",
        plan.modules,
        plan.kernels,
        plan.graphs,
        plan.concurrency,
        plan.scheduler_buffers,
        plan.state_pool_bytes
    );
    let per_arena: std::collections::BTreeMap<usize, (usize, u64)> =
        plan.allocations
            .iter()
            .fold(Default::default(), |mut m, a| {
                let e = m.entry(a.arena).or_default();
                e.0 += 1;
                e.1 += a.size;
                m
            });
    println!("by arena:");
    for (arena, (n, bytes)) in per_arena {
        println!(
            "  arena {}  {:4} allocations  {:.2} GiB",
            if arena == usize::MAX {
                "none".to_string()
            } else {
                arena.to_string()
            },
            n,
            ember_core::LoadPlan::gib(bytes)
        );
    }
    println!("scheduler buffers (first 12):");
    for b in plan.buffers.iter().take(12) {
        println!(
            "  {:<28} cap {:>12}  {:<9} {}",
            b.name,
            b.capacity,
            b.dtype,
            match (&b.device, b.offset, &b.arena_selector) {
                (Some(d), Some(o), _) => format!("{d}+{o}"),
                (_, _, Some(s)) => s.clone(),
                (Some(d), None, _) => d.clone(),
                _ => "?".into(),
            }
        );
    }
    if !plan.violations.is_empty() {
        println!("violations ({}):", plan.violations.len());
        for v in plan.violations.iter().take(20) {
            println!("  - {v}");
        }
    } else {
        println!("violations: none");
    }
    if !plan.notes.is_empty() {
        println!("notes ({}):", plan.notes.len());
        for v in plan.notes.iter().take(6) {
            println!("  - {v}");
        }
    }
    println!(
        "kv_planes {}  page_bytes {}  declared_pages {}  state_rows {}  state_row_bytes {}",
        kv_planes.count,
        kv_planes.page_bytes,
        kv_planes.declared_pages,
        kv_planes.state_rows,
        kv_planes.state_row_bytes
    );
    println!(
        "{}",
        crate::vram_ledger::format_plan_summary_line(&memory_inventory)
    );
    if !kv_planes.shadowed.is_empty() {
        println!(
            "shadowed declared planes: {}",
            kv_planes.shadowed.join(", ")
        );
    }
    Ok(())
}
// (the documentation comments that followed these functions stay with their items
// in `main`.)

struct VaMap<'a> {
    plan: &'a ember_core::LoadPlan,
    allocs: Vec<(u64, u64, usize)>,
    allocs_disjoint: bool,
    res: Vec<(u64, u64, usize)>,
    res_disjoint: bool,
}

impl<'a> VaMap<'a> {
    fn new(plan: &'a ember_core::LoadPlan) -> Self {
        let mut allocs: Vec<(u64, u64, usize)> = plan
            .allocations
            .iter()
            .enumerate()
            .filter(|(_, a)| a.size != 0)
            .map(|(i, a)| (a.va, a.va.saturating_add(a.size), i))
            .collect();
        allocs.sort_unstable_by_key(|&(va, _, i)| (va, i));
        let allocs_disjoint = allocs.windows(2).all(|w| w[0].1 <= w[1].0);

        let mut res: Vec<(u64, u64, usize)> = plan
            .reservations
            .iter()
            .enumerate()
            .filter(|(_, r)| r.size != 0)
            .map(|(i, r)| (r.base, r.base.saturating_add(r.size), i))
            .collect();
        res.sort_unstable_by_key(|&(base, _, i)| (base, i));
        let res_disjoint = res.windows(2).all(|w| w[0].1 <= w[1].0);

        Self {
            plan,
            allocs,
            allocs_disjoint,
            res,
            res_disjoint,
        }
    }

    #[inline]
    fn find_allocation(&self, v: u64) -> Option<&'a ember_core::plan::Allocation> {
        if self.allocs_disjoint {
            let idx = self.allocs.partition_point(|&(va, _, _)| va <= v);
            if idx == 0 {
                return None;
            }
            let &(va, end, orig) = &self.allocs[idx - 1];
            return (v >= va && v < end).then(|| &self.plan.allocations[orig]);
        }
        self.plan
            .allocations
            .iter()
            .find(|a| a.va <= v && v < a.va + a.size)
    }

    #[inline]
    fn find_reservation(&self, v: u64) -> Option<&'a ember_core::manifest::Reservation> {
        if self.res_disjoint {
            let idx = self.res.partition_point(|&(base, _, _)| base <= v);
            if idx == 0 {
                return None;
            }
            let &(base, end, orig) = &self.res[idx - 1];
            return (v >= base && v < end).then(|| &self.plan.reservations[orig]);
        }
        self.plan
            .reservations
            .iter()
            .find(|r| r.base <= v && v < r.base + r.size)
    }

    #[inline]
    fn in_reservation(&self, v: u64) -> bool {
        self.find_reservation(v).is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::{inspect, meta_records, plan_cmd, tokens};
    use std::path::PathBuf;

    fn fixture(name: &str) -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures")
            .join(name)
    }

    #[test]
    fn inspect_reports_a_signed_zero_hetero_receive_budget() {
        // The C64 DP4-EP4 package signs `ep_hetero_recv_tokens = 0`. The row
        // must carry that signed zero beside the contract maximum, or a
        // pre-ladder gate cannot tell a homogeneous package from an extract
        // that never carried the field.
        let p = ember_core::ParallelismContract::dp_ep(
            4,
            ember_core::EpCodec::Mxfp8,
            ember_core::EpCodec::Mxfp8,
            ember_core::EpExpertLayout::Interleaved,
            false,
        )
        .unwrap();
        let row = super::parallelism_row(&p, Some(128));
        assert_eq!(row["ep_hetero_recv_tokens"], 0);
        assert_eq!(
            row["ep_hetero_recv_tokens_max"],
            ember_core::parallelism::MAX_EP_HETERO_RECV_TOKENS
        );
        assert_eq!(row["max_concurrency_per_rank"], 128);
        assert_eq!(row["fleet_max_concurrency"], 512);
        assert_eq!(row["concurrency_summary"], "128/rank · C512 fleet");
        let declared = p.with_ep_hetero_recv_tokens(8192).unwrap();
        let declared_row = super::parallelism_row(&declared, Some(64));
        assert_eq!(declared_row["ep_hetero_recv_tokens"], 8192);
        assert_eq!(declared_row["max_concurrency_per_rank"], 64);
        assert_eq!(declared_row["fleet_max_concurrency"], 256);
        assert_eq!(declared_row["concurrency_summary"], "64/rank · C256 fleet");
    }

    #[test]
    fn inspect_names_the_packed_tool_mask_declaration() {
        // A ladder gate reads the JSON before it boots: "absent" means the
        // package's native tool frames run unmasked (the packed tool grammar is
        // only in a split package), "declared" means the boot attests the
        // per-graph binding, and a half declaration is a refused boot.
        use ember_core::manifest::{Backing, SchedulerBuffer};

        fn plane(name: &str, shape: &[u64]) -> SchedulerBuffer {
            let mut layout = vec![0u64; shape.len()];
            let mut stride = 1u64;
            for (slot, len) in layout.iter_mut().zip(shape.iter()).rev() {
                *slot = stride;
                stride *= len;
            }
            SchedulerBuffer {
                name: name.to_string(),
                capacity: stride * 4,
                dtype: "int32".to_string(),
                shape: shape.to_vec(),
                layout,
                backing: Backing::Device {
                    device: "device-0".to_string(),
                    offset: 0,
                },
            }
        }
        fn graph(name: &str) -> ember_core::manifest::ExecutionGraphRow {
            ember_core::manifest::ExecutionGraphRow {
                name: name.to_string(),
                kind: "speculative".to_string(),
                sampling_mode: "general".to_string(),
                batch_capacity: 8,
                token_capacity: 64,
                packed_token_capacity: 64,
                prefill_capacity: 0,
                draft_tokens: Some(7),
                verify_tokens: None,
                speculation_enabled: Some(true),
                draft_source: 0,
                confidence_width: 8,
                estimated_duration_ns: 0,
                input_bindings: Vec::new(),
                tuned_bindings: Vec::new(),
            }
        }

        let split = [
            plane("packed_grammar_drafts", &[8, 7]),
            plane("packed_grammar_mask", &[8, 8, 4]),
        ];
        let row = super::packed_tool_mask_row(&[], &split, Some(128));
        assert_eq!(row["state"], "declared");
        assert_eq!(row["layout_error"], serde_json::Value::Null);
        assert_eq!(row["geometry_error"], serde_json::Value::Null);
        assert_eq!(row["proposal_graphs"], 0);
        assert_eq!(row["drafts"]["capacity"], 224);
        assert_eq!(row["drafts"]["shape"], serde_json::json!([8, 7]));
        assert_eq!(row["mask"]["dtype"], "int32");
        assert_eq!(row["mask"]["shape"], serde_json::json!([8, 8, 4]));

        // A split catalogue with one plane geometry is boot-ready. A mixed
        // width/draft set or a batch larger than the drafts plane is refused by
        // `packed_mask_contract::detect`; the gate must not call it declared.
        let split_graphs = [
            graph("packed-proposal8x8-drafts7"),
            graph("packed-verify8x8-drafts7-tokens64"),
        ];
        let row = super::packed_tool_mask_row(&split_graphs, &split, Some(128));
        assert_eq!(row["state"], "declared");
        assert_eq!(row["proposal_graphs"], 1);
        assert_eq!(row["verify_graphs"], 1);
        assert_eq!(row["split_geometry"]["mixed"], false);
        assert_eq!(
            row["split_geometry"]["geometries"],
            serde_json::json!(["8x7"])
        );
        let mixed = [
            split_graphs[0].clone(),
            split_graphs[1].clone(),
            graph("packed-verify8x8-drafts3-tokens24"),
        ];
        let row = super::packed_tool_mask_row(&mixed, &split, Some(128));
        assert_eq!(row["state"], "incomplete");
        assert_eq!(row["split_geometry"]["mixed"], true);
        assert!(row["geometry_error"].as_str().unwrap().contains("mixed"));
        let over = [graph("packed-verify16x8-drafts7-tokens64")];
        let row = super::packed_tool_mask_row(&over, &split, Some(128));
        assert_eq!(row["state"], "incomplete");
        assert!(row["geometry_error"].as_str().unwrap().contains("exceeds"));

        // The gate mirrors the boot attestation's dtype/shape/extent checks.
        let mut wrong_dtype = split.clone();
        wrong_dtype[1].dtype = "uint32".to_string();
        let row = super::packed_tool_mask_row(&split_graphs, &wrong_dtype, Some(128));
        assert_eq!(row["state"], "incomplete");
        assert!(row["layout_error"].as_str().unwrap().contains("int32"));
        let wrong_width = [
            plane("packed_grammar_drafts", &[8, 7]),
            plane("packed_grammar_mask", &[8, 9, 4]),
        ];
        let row = super::packed_tool_mask_row(&split_graphs, &wrong_width, Some(128));
        assert_eq!(row["state"], "incomplete");
        assert!(row["layout_error"].as_str().unwrap().contains("disagree"));
        let padded_words = [
            plane("packed_grammar_drafts", &[8, 7]),
            plane("packed_grammar_mask", &[8, 8, 5]),
        ];
        let row = super::packed_tool_mask_row(&split_graphs, &padded_words, Some(128));
        assert_eq!(row["state"], "incomplete");
        assert!(row["layout_error"].as_str().unwrap().contains("vocabulary"));

        // `packed_mask_contract::planes` refuses either half instead of
        // treating it as the unmasked legacy ABI.
        let row = super::packed_tool_mask_row(&[], &split[..1], Some(128));
        assert_eq!(row["state"], "incomplete");
        let row = super::packed_tool_mask_row(&[], &split[1..], Some(128));
        assert_eq!(row["state"], "incomplete");
        let row = super::packed_tool_mask_row(&[], &[], None);
        assert_eq!(row["state"], "absent");
        assert_eq!(row["mask"], serde_json::Value::Null);

        // Unmasked SA-extended package declares `packed_grammar_drafts` +
        // `sa_extension_*` without `packed_grammar_mask`: tool mask is "absent".
        let sa_unmasked = [
            plane("packed_grammar_drafts", &[8, 5]),
            plane("sa_extension_drafts", &[8, 10]),
            plane("sa_extension_lengths", &[8]),
        ];
        let sa_graphs = [
            graph("packed-proposal8x6-drafts5"),
            graph("packed-verify8x16-drafts5-tokens128"),
        ];
        let row = super::packed_tool_mask_row(&sa_graphs, &sa_unmasked, Some(128));
        assert_eq!(row["state"], "absent");

        // Masked SA-extended package declares `packed_grammar_mask` at width
        // `depth + 1 + sa_ext_d = 16`: tool mask is "declared".
        let sa_masked = [
            plane("packed_grammar_drafts", &[8, 5]),
            plane("packed_grammar_mask", &[8, 16, 4]),
            plane("sa_extension_drafts", &[8, 10]),
            plane("sa_extension_lengths", &[8]),
        ];
        let row = super::packed_tool_mask_row(&sa_graphs, &sa_masked, Some(128));
        assert_eq!(row["state"], "declared");
        assert_eq!(row["layout_error"], serde_json::Value::Null);
        assert_eq!(row["geometry_error"], serde_json::Value::Null);
    }

    #[test]
    fn metas_list_event_waits_and_plain_meta_records() {
        // `EventWait` is a meta-count record. `--metas` must list it with the
        // same raw body the pre-change loader printed as `Meta`; a non-meta
        // record must not appear.
        let graph = ember_core::Graph {
            records: vec![
                ember_core::Record::Meta(vec![0xaa]),
                ember_core::Record::EventWait(ember_core::graph::EventWait {
                    event: "engram_1_ready".to_string(),
                    raw: vec![0x08, 0x01],
                }),
                ember_core::Record::Edge(ember_core::Edge {
                    from: 0,
                    to: 1,
                    tag: [0u8; 8],
                }),
            ],
        };
        assert_eq!(
            meta_records(&graph),
            vec![(0, &[0xaa][..]), (1, &[0x08, 0x01][..])]
        );
    }

    #[test]
    fn graph_catalogue_doc_digests_every_rank_and_refuses_a_bad_rank() {
        // `tools/verify-package` reads this document instead of parsing human
        // output. Every rank's own catalogue must appear, each graph must carry
        // both digests, and a rank selection outside the package must refuse
        // rather than silently print rank 0.
        let package = fixture("abi5-ple-spec-tp2.safetensors");
        let publisher = fixture("publisher-abi5-fixture.json");
        let mut pkg = ember_core::Package::open(&package).unwrap();
        let raw = pkg.manifest_raw.clone();
        let man = pkg.metadata_of(&raw).unwrap();
        let key = crate::publisher_key(&publisher).unwrap();
        pkg.admit_payload2(&key, ember_core::payload2::AdmissionOptions::paranoid())
            .unwrap();
        let doc = super::graphs_document(&mut pkg, &man, &key, "abi5-fixture", &[0, 1], &package)
            .unwrap();
        assert_eq!(doc["ranks"], 2);
        assert_eq!(doc["version"], 2);
        let views = doc["rank_views"].as_array().unwrap();
        assert_eq!(views.len(), 2);
        assert_eq!(views[0]["rank"], 0);
        assert_eq!(views[1]["rank"], 1);
        for view in views {
            let graphs = view["graphs"].as_array().unwrap();
            assert_eq!(graphs.len(), 2);
            for graph in graphs {
                assert_eq!(graph["plain_sha256"].as_str().unwrap().len(), 64);
                assert_eq!(graph["signature_sha256"].as_str().unwrap().len(), 64);
                assert!(!graph["file"].as_str().unwrap().is_empty());
            }
        }

        assert_eq!(super::selected_ranks("all", 2).unwrap(), vec![0, 1]);
        assert_eq!(super::selected_ranks("1", 2).unwrap(), vec![1]);
        assert!(super::selected_ranks("2", 2).is_err());
        assert!(super::selected_ranks("0,0", 2).is_err());
    }

    #[test]
    fn inspect_authenticates_an_unextended_control_with_the_supplied_publisher() {
        // Review 2140 B3: `inspect` gated the publisher gate on a declared
        // content id, so an unextended ABI5 package ignored `--publisher` and
        // accepted a flipped stored byte or a foreign key. A supplied publisher
        // must always authenticate, even when there is no declaration to print.
        let package = fixture("abi5-payload2-control.safetensors");
        let foreign = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../docs/history/receipts/abi5-auth/publisher-foreign.json");
        let error = inspect(&package, true, false, Some(&foreign), false, None, false)
            .expect_err("a wrong publisher must refuse even when no content id is declared")
            .to_string();
        assert!(error.contains("does not sign this package"), "{error}");

        // The correct publisher authenticates the unextended package. Its
        // placeholder contract declares no graph run, so `inspect` now refuses
        // the signed contract instead of printing a frontend guessed from the
        // raw scan; the refusal is not a signature failure, which proves the
        // publisher gate ran first.
        let publisher = fixture("publisher-abi5-fixture.json");
        let error = inspect(&package, true, false, Some(&publisher), false, None, false)
            .expect_err("the control's placeholder contract is not a graph run")
            .to_string();
        assert!(
            error.contains("carries no signed model contract"),
            "{error}"
        );
        assert!(!error.contains("does not sign"), "{error}");

        // A coherent payload-2 package with the same publisher still prints:
        // the refusal above is the contract, not the publisher gate.
        let coherent = fixture("abi5-ple-spec-tp2.safetensors");
        inspect(&coherent, true, false, Some(&publisher), false, None, false)
            .expect("a coherent payload-2 package authenticates and prints");
    }

    #[test]
    fn inspect_plan_and_tokens_refuse_an_unextended_two_rank_envelope() {
        // Review 2139 residual: the no-publisher inspect path skipped the
        // content-id guard when no declaration was present. The rank boundary
        // is independent of the declaration, so all four identity consumers
        // refuse the same signed envelope; only `inspect` without a publisher
        // takes the direct read-only guard, which still runs before rows print.
        let package = fixture("abi5-payload2-two-rank-unextended.safetensors");
        let publisher = fixture("publisher-abi5-fixture.json");
        let refusal = "tensor-parallel package (2 ranks)";

        for profile in [None, Some(publisher.as_path())] {
            let error = inspect(&package, false, false, profile, false, None, false)
                .expect_err("inspect must refuse a two-rank envelope")
                .to_string();
            assert!(error.contains(refusal), "{error}");
        }

        let error = plan_cmd(
            &package,
            false,
            false,
            None,
            Some(&publisher),
            false,
            false,
            None,
            false,
        )
        .expect_err("plan must refuse a two-rank envelope")
        .to_string();
        assert!(error.contains(refusal), "{error}");

        let error = tokens(
            &package,
            Some("hi".to_string()),
            None,
            None,
            false,
            None,
            None,
            None,
            false,
            Some(&publisher),
            false,
            false,
            None,
            false,
        )
        .expect_err("tokens must refuse a two-rank envelope")
        .to_string();
        assert!(error.contains(refusal), "{error}");
    }

    #[test]
    fn inspect_and_plan_accept_a_coherent_abi5_two_rank_package_per_rank() {
        let package = fixture("abi5-ple-spec-tp2.safetensors");
        let publisher = fixture("publisher-abi5-fixture.json");
        // The read-only view validates the ordered rank set but makes no
        // signature/MATCH claim; the authenticated inspect verifies both ranks.
        inspect(&package, false, false, None, false, None, false).unwrap();
        inspect(&package, false, false, Some(&publisher), false, None, false).unwrap();
        for rank in [0usize, 1] {
            plan_cmd(
                &package,
                false,
                false,
                Some(rank),
                Some(&publisher),
                false,
                false,
                None,
                false,
            )
            .unwrap_or_else(|error| panic!("rank {rank} plan: {error}"));
        }
        let error = plan_cmd(
            &package,
            false,
            false,
            Some(2),
            Some(&publisher),
            false,
            false,
            None,
            false,
        )
        .expect_err("rank 2 is outside the world");
        assert!(error.to_string().contains("outside 0..2"), "{error}");

        // The prepared handoff fixture has per-rank prepared weights and
        // disjoint rank-1 VAs; both ranks plan independently.
        let prepared = fixture("abi5-ple-spec-tp2-prepared.safetensors");
        for rank in [0usize, 1] {
            plan_cmd(
                &prepared,
                false,
                false,
                Some(rank),
                Some(&publisher),
                false,
                false,
                None,
                false,
            )
            .unwrap_or_else(|error| panic!("prepared rank {rank} plan: {error}"));
        }
    }

    #[test]
    fn va_map_matches_linear_scan_for_disjoint_and_overlapping_spans() {
        let make_alloc = |name: &str, va: u64, size: u64| ember_core::plan::Allocation {
            name: name.to_string(),
            va,
            size,
            declared: size,
            storage: String::new(),
            extents: 0,
            stored: 0,
            arena: 0,
            memory: ember_core::manifest::Memory::Device,
        };
        let make_res = |base: u64, size: u64| ember_core::manifest::Reservation { base, size };
        let make_plan = |allocations, reservations| ember_core::LoadPlan {
            reservations,
            allocations,
            model_bytes: 0,
            stored_bytes: 0,
            modules: 0,
            kernels: 0,
            graphs: 0,
            concurrency: 1,
            state_pool_bytes: 0,
            scheduler_buffers: 0,
            buffers: Vec::new(),
            violations: Vec::new(),
            notes: Vec::new(),
        };

        // Disjoint fast path (includes zero-size spans and adjacent boundaries).
        let disjoint = make_plan(
            vec![
                make_alloc("a_high", 0x4000, 0x1000),
                make_alloc("a_zero", 0x2000, 0),
                make_alloc("a_low", 0x1000, 0x1000),
                make_alloc("a_adj", 0x2000, 0x500),
            ],
            vec![
                make_res(0x8000, 0x1000),
                make_res(0x1000, 0x2000),
                make_res(0x3000, 0),
            ],
        );
        let map = super::VaMap::new(&disjoint);
        assert!(map.allocs_disjoint);
        assert!(map.res_disjoint);
        for probe in [
            0x0, 0x0fff, 0x1000, 0x1fff, 0x2000, 0x24ff, 0x2500, 0x3fff, 0x4000, 0x4fff, 0x5000,
            0x7fff, 0x8000, 0x8fff, 0x9000,
        ] {
            let want_a = disjoint
                .allocations
                .iter()
                .find(|a| a.va <= probe && probe < a.va + a.size)
                .map(|a| a.name.as_str());
            let got_a = map.find_allocation(probe).map(|a| a.name.as_str());
            assert_eq!(got_a, want_a, "disjoint alloc probe={probe:#x}");

            let want_r = disjoint
                .reservations
                .iter()
                .find(|r| r.base <= probe && probe < r.base + r.size)
                .map(|r| (r.base, r.size));
            let got_r = map.find_reservation(probe).map(|r| (r.base, r.size));
            assert_eq!(got_r, want_r, "disjoint res probe={probe:#x}");
            assert_eq!(map.in_reservation(probe), want_r.is_some());
        }

        // Overlapping fallback must preserve first-match order in declaration order.
        let overlapping = make_plan(
            vec![
                make_alloc("first_wide", 0x2000, 0x2000),
                make_alloc("second_narrow", 0x2500, 0x500),
            ],
            vec![make_res(0x5000, 0x2000), make_res(0x5500, 0x1000)],
        );
        let map = super::VaMap::new(&overlapping);
        assert!(!map.allocs_disjoint);
        assert!(!map.res_disjoint);
        for probe in [
            0x1fff, 0x2000, 0x2500, 0x29ff, 0x3fff, 0x4000, 0x5500, 0x6fff, 0x7000,
        ] {
            let want_a = overlapping
                .allocations
                .iter()
                .find(|a| a.va <= probe && probe < a.va + a.size)
                .map(|a| a.name.as_str());
            assert_eq!(
                map.find_allocation(probe).map(|a| a.name.as_str()),
                want_a,
                "overlapping alloc probe={probe:#x}"
            );
            let want_r = overlapping
                .reservations
                .iter()
                .find(|r| r.base <= probe && probe < r.base + r.size)
                .map(|r| (r.base, r.size));
            assert_eq!(
                map.find_reservation(probe).map(|r| (r.base, r.size)),
                want_r,
                "overlapping res probe={probe:#x}"
            );
        }
    }
}
