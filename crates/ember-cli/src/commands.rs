//! The remaining subcommands: everything the dispatcher can call that is not a
//! replay, a server or a read-only package question.
//!
//! Each one is a self-contained body over `ember-core` and `ember-ir`; they were
//! living in `main` only because that is where the dispatcher is. Moving them here
//! leaves `main` as the command enum, the dispatcher and the session type.

use anyhow::{bail, Context, Result};
use ember_core::{crypto, Manifest, Package};
use std::path::Path;

use crate::*;

/// Resolve `--rank` and the `EMBER_RANK` fallback into one explicit request.
///
/// The environment is read here, not in `ember-core`, so every CLI entry point
/// shares one parse and one typed refusal.
pub(crate) fn rank_flag(flag: Option<usize>) -> Result<Option<usize>> {
    let env = std::env::var("EMBER_RANK").ok();
    Ok(ember_core::rank::requested_rank(flag, env.as_deref())?)
}

/// The declared degree `rank-check` can prove.
///
/// A single rank has no peer to reduce with, and the serving boot implements at
/// most [`ember_core::rank::MAX_BOOT_DEGREE`] ranks; any other degree is a
/// typed refusal before any signature work or listener bind.
fn rank_check_degree_gate(degree: usize) -> Result<()> {
    let max = ember_core::rank::MAX_BOOT_DEGREE;
    if (2..=max).contains(&degree) {
        return Ok(());
    }
    bail!(
        "multi-rank package rank-check supports degrees 2..={max} (MAX_BOOT_DEGREE); \
         this package carries {degree} rank(s)"
    )
}

/// CPU multi-rank preflight: verify every rank, derive all rank schedules from
/// the signed bundle, rendezvous over loopback, and run one all-reduce.
///
/// This is the execution contract the serving path needs, without a claim that
/// a GPU graph ran: the executor moves CPU tensors only. The command exists so
/// the rank table, collective and per-rank memory can be proved before the
/// rank-aware graph lowering (packager TP-5) lands.
pub(crate) fn rank_check_cmd(
    package: &Path,
    publisher: &Path,
    timeout_ms: u64,
    same_process: bool,
) -> Result<()> {
    if timeout_ms == 0 {
        bail!("--timeout-ms must be non-zero");
    }
    let t0 = std::time::Instant::now();
    let mut pkg = Package::open(package)?;
    let man_raw = pkg.manifest_raw.clone();
    // Payload format 2 is not a bare manifest; `metadata_of` selects its
    // already-planned rank views. Formats 4/6 keep the signed rank table.
    let meta = pkg.metadata_of(&man_raw)?;
    let declared_degree = match meta.as_payload2() {
        // Authentication below validates the complete ordered rank set; read
        // the planned world here only to reject an out-of-range package early.
        Some(p2) => p2.world(),
        None => ember_core::rank::RankSet::from_metadata(&meta)?.degree(),
    };
    rank_check_degree_gate(declared_degree)?;
    let pk = publisher_key(publisher)?;
    let degree = pkg.verify_serving_all_ranks(&pk)?;
    let spans = ember_core::rank::stored_spans(&meta)?;
    println!(
        "[    OK    ] Verify rank records.  {degree}/{degree} rank records,          {} signed weight span(s)  {:.1}s",
        spans.len(),
        t0.elapsed().as_secs_f32()
    );
    let payload2 = meta.as_payload2().is_some();
    if let Some(p2) = meta.as_payload2() {
        for view in p2.rank_views() {
            let ple = view
                .ple
                .iter()
                .map(|plane| {
                    format!(
                        "layer {} rows {}..{}",
                        plane.layer,
                        plane.first_row,
                        plane.first_row + plane.rows
                    )
                })
                .collect::<Vec<_>>()
                .join(", ");
            let prepared = view
                .tensors
                .iter()
                .filter(|tensor| {
                    tensor.group.starts_with("engram") || tensor.name.starts_with("engram")
                })
                .count();
            println!(
                "[    OK    ] Rank {}/{} plan.  {} graph(s) · {} tensor view(s) · {} Engram plane(s) [{}] · rank-local plan  {} B staged storage",
                view.rank + 1,
                degree,
                view.graphs.len(),
                view.tensors.len(),
                prepared,
                ple,
                view.storage_bytes()
            );
        }
    }
    let schedules = if let Some(p2) = meta.as_payload2() {
        let views = p2.rank_views();
        ember_core::rank::schedule::RankSchedule::for_payload2_world(views)?
    } else {
        let table = ember_core::rank::plan::RankTable::parse(&man_raw)?;
        if table.declared_tp != degree {
            bail!(
                "the rank-table parser sees tp={} but the envelope declares {degree}",
                table.declared_tp
            );
        }
        ember_core::rank::schedule::RankSchedule::for_world_n(&table)?
    };
    if schedules.len() != degree {
        bail!(
            "rank-check derived {} schedules for the {degree}-rank world",
            schedules.len()
        );
    }
    // Ownership, before any device: each rank maps exactly its own allocations,
    // every PEER range resolves to exactly one other rank's matching allocation
    // at the owner's VA, and no two ranks own overlapping VA ranges. A rank that
    // declares a PEER range nobody owns is refused here rather than at map time.
    if same_process {
        let mapping = ember_core::rank::WorldMapping::from_schedules(&schedules)
            .map_err(|error| anyhow::anyhow!("{error}"))?;
        mapping
            .validate()
            .map_err(|error| anyhow::anyhow!("{error}"))?;
        for rank in &mapping.ranks {
            println!(
                "[    OK    ] Rank {}/{}.  owns {} allocation(s), {:.2} GiB of declared VA \
                 (model + runtime-sized cache planes); {} PEER view(s), {:.2} GiB read at their \
                 owners' VAs",
                rank.rank + 1,
                degree,
                rank.owned.len(),
                rank.owned_bytes() as f64 / (1u64 << 30) as f64,
                rank.peers.len(),
                rank.peer_bytes() as f64 / (1u64 << 30) as f64,
            );
        }
        println!(
            "[    OK    ] Rank mapping.  {degree} disjoint VA sets, {} PEER view(s) resolved to \
             an owner, no PEER allocation mapped locally",
            mapping.peer_views().count()
        );
    } else {
        println!(
            "[    OK    ] Rank mapping.  separate-process ranks; PEER views are per-process \
             mappings (pass --same-process to prove the shared-VA world)"
        );
    }
    let model_id = hex::encode(ember_core::crypto::sha256(&man_raw));
    let timeout = std::time::Duration::from_millis(timeout_ms);
    let probe = if payload2 {
        ember_core::rank::run_rank_probe_shared_va
    } else {
        ember_core::rank::run_rank_probe
    };
    let probes =
        probe(schedules, &model_id, timeout).map_err(|error| anyhow::anyhow!("{error}"))?;
    if probes.len() != degree {
        bail!("the rank probe reported {} of {degree} ranks", probes.len());
    }

    for probe in &probes {
        match spans.get(probe.rank) {
            Some(span) => println!(
                "[    OK    ] Rank {}/{}.  {} weight views · {:.2} GiB owned VA ·              {} B signed weights · group verified",
                probe.rank,
                degree,
                probe.views,
                probe.owned_bytes as f64 / (1u64 << 30) as f64,
                span.bytes
            ),
            None => println!(
                "[    OK    ] Rank {}/{}.  {} weight views · {:.2} GiB owned VA · group verified",
                probe.rank,
                degree,
                probe.views,
                probe.owned_bytes as f64 / (1u64 << 30) as f64
            ),
        }
    }
    // The names are per-rank; only the ranks' common dtype/shape must agree.
    // Printing every name is the honest rank-local record.
    let views = probes
        .iter()
        .map(|probe| probe.view.as_str())
        .collect::<Vec<_>>()
        .join(" / ");
    println!("[    OK    ] Collective.  all-reduce over rank-local views {views}");
    // Rank `r` contributes `r + 1`, so every rank must observe the sum
    // `degree * (degree + 1) / 2`: 3 for two ranks, 10 for four.
    let expected = (degree * (degree + 1) / 2) as f64;
    for probe in &probes {
        if probe.reduced.iter().any(|value| *value != expected) {
            bail!(
                "the {degree}-rank all-reduce did not converge: rank {} reduced {:?}, \
                 expected {expected} on every rank",
                probe.rank,
                probe.reduced
            );
        }
    }
    let first = &probes[0];
    if probes.iter().any(|probe| probe.reduced != first.reduced) {
        bail!(
            "the {degree}-rank all-reduce disagrees across ranks: {:?}",
            probes
                .iter()
                .map(|probe| (probe.rank, probe.reduced.clone()))
                .collect::<Vec<_>>()
        );
    }
    println!(
        "[    OK    ] All {degree} ranks participated.  rank r sent r+1,          every rank reduced {:?}",
        first.reduced
    );
    println!(
        "[    OK    ] Host-only preflight.  no CUDA context, no graph launch;          \n         pass --same-process to prove the shared-VA world the GPU launcher maps"
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn load_cmd(
    package: &Path,
    publisher: &Path,
    namespace: &str,
    gpu: i32,
    rank: Option<usize>,
    skip_upload: bool,
    limit: usize,
    kernels: bool,
    kernel_limit: usize,
) -> Result<()> {
    let t0 = std::time::Instant::now();
    let mut pkg = Package::open(package)?;
    let man_raw = pkg.manifest_raw.clone();
    let meta = pkg.metadata_of(&man_raw)?;
    // `load` must not be weaker than `serve`: select the local rank explicitly
    // (never rank 0 by position), then verify every signed group, the selected
    // rank's record, every stored-data range, resource digest and declared
    // content id before the plan or device. A payload-2 package exposes its
    // single materialized deployment as the rank set; a TP payload-2 package is
    // refused here rather than served as rank 0.
    let selection = ember_core::rank::select_package_rank(&meta, rank)
        .map_err(|error| anyhow::anyhow!("{error}"))?;
    let pk = publisher_key(publisher)?;

    let total = match &meta {
        ember_core::Metadata::V4(m) => m.sections.len(),
        ember_core::Metadata::V6(f6) => f6.groups.len() + f6.rank_groups.len(),
        // One package body, one signed body per prepared deployment, and one
        // per rank. `verify_serving` verifies every one of them below.
        ember_core::Metadata::P2(p2) => p2.signed_body_count(),
    };
    pkg.verify_serving_rank(&pk, selection.rank)?;
    let n_ok = total;
    println!(
        "[    OK    ] Verify package.  {n_ok}/{total} signatures  {:.1}s",
        t0.elapsed().as_secs_f32()
    );
    if n_ok != total {
        bail!("signature verification failed");
    }
    if selection.degree > 1 {
        return Err(multi_rank_execution_refusal(&meta, selection));
    }
    let rank_view = ember_core::rank::plan_rank(&meta, Some(selection.rank))
        .map_err(|error| anyhow::anyhow!("{error}"))?;
    let ember_core::rank::LoadRankPlan {
        directory: dir,
        plan,
        schedule,
        ..
    } = rank_view.load;
    if !plan.violations.is_empty() {
        for v in &plan.violations {
            eprintln!("  violation: {v}");
        }
        bail!("load plan has violations");
    }
    println!(
        "[    OK    ] Prepare model.  rank {}/{}",
        selection.rank, selection.degree
    );

    let cuda = crate::session::open_session_device(gpu, &dir.context)?;
    let info = cuda.info()?;
    println!(
        "[    OK    ] Initialize GPU.  {} · SM{}{} · {:.1} GiB  {:.1}s",
        info.name,
        info.cc_major,
        info.cc_minor,
        info.total_memory as f64 / ember_cuda::GIB as f64,
        t0.elapsed().as_secs_f32()
    );

    let t = std::time::Instant::now();
    let mut mapped = 0usize;
    for r in &plan.reservations {
        let got = cuda.reserve(r.size, r.base)?;
        if got != r.base {
            bail!("reservation at {:#x} landed at {:#x}", r.base, got);
        }
    }
    let mut registered_host = 0usize;
    for a in &plan.allocations {
        if a.va == 0 {
            continue;
        }
        if a.size == 0 {
            continue;
        }
        if a.is_mapped_host() {
            // Host memory is not a VMM allocation: `cuMemMap` rejects it. The
            // publisher registers an existing host range at the plan's address
            // instead, and kernels then address it directly (device pointer ==
            // host pointer), so the replay must do the same.
            cuda.map_host_at(a.va, a.size).map_err(|e| {
                anyhow::anyhow!("registering {} va={:#x} size={}: {e}", a.name, a.va, a.size)
            })?;
            registered_host += 1;
            continue;
        }
        cuda.map_at(a.va, a.size).map_err(|e| {
            anyhow::anyhow!("mapping {} va={:#x} size={}: {e}", a.name, a.va, a.size)
        })?;
        mapped += 1;
        if mapped <= 8 {
            let (free, _t) = cuda.mem_info()?;
            eprintln!("  -> {} {} B, free {} GiB", a.name, a.size, free >> 30);
        }
        if mapped.is_multiple_of(64) {
            let (free, total) = cuda.mem_info()?;
            eprintln!(
                "  mapped {mapped} allocations, {} GiB free of {} GiB",
                free >> 30,
                total >> 30
            );
        }
    }
    println!(
        "[    OK    ] Allocate model memory.  {:.1} GiB GPU · {} mappings · {} host registered  {:.1}s",
        ember_core::LoadPlan::gib(plan.model_bytes),
        mapped,
        registered_host,
        t.elapsed().as_secs_f32()
    );

    if !skip_upload {
        let t = std::time::Instant::now();
        let mut up = ember_cuda::UploadPipeline::new(&cuda, 64 << 20)?;
        let mut done = 0u64;
        let mut n = 0usize;
        let mut load_io = ember_core::LoadIoStats::default();
        if limit == 0 {
            if let Some(mut reader) = pkg.payload2_reader()? {
                let payload = pkg
                    .payload2_shared()
                    .expect("payload2_reader implies a payload-2 package");
                let read_plan = payload.stored_read_plan(&schedule)?;
                let uploaded =
                    ember_cuda::upload_stored_plan(&cuda, &read_plan, &mut reader, &mut up)?;
                if uploaded != read_plan.stored_bytes {
                    bail!(
                        "stored upload moved {uploaded} B but the plan covers {} B",
                        read_plan.stored_bytes
                    );
                }
                done = read_plan.logical_bytes;
                n = plan.storage_allocations().count();
                load_io.logical_bytes = read_plan.logical_bytes;
                load_io.stored_bytes = read_plan.stored_bytes;
                load_io.runs = read_plan.runs.len();
                load_io.pieces = read_plan.pieces();
                let stats = reader.io_stats();
                load_io.requested_bytes = stats.requested_bytes;
                load_io.fetched_bytes = stats.fetched_bytes;
            } else {
                for a in plan.storage_allocations() {
                    done += ember_cuda::upload_allocation(
                        &cuda, &mut pkg, &dir, &plan, &schedule, &a.name, &mut up,
                    )?;
                    n += 1;
                    if n.is_multiple_of(32) {
                        eprintln!(
                            "  uploaded {n} allocations, {:.1} GiB",
                            done as f64 / ember_cuda::GIB as f64
                        );
                    }
                }
                up.finish(&cuda)?;
            }
        } else {
            for a in plan.storage_allocations() {
                if limit > 0 && n >= limit {
                    break;
                }
                done += ember_cuda::upload_allocation(
                    &cuda, &mut pkg, &dir, &plan, &schedule, &a.name, &mut up,
                )?;
                n += 1;
                if n.is_multiple_of(32) {
                    eprintln!(
                        "  uploaded {n} allocations, {:.1} GiB",
                        done as f64 / ember_cuda::GIB as f64
                    );
                }
            }
            up.finish(&cuda)?;
        }
        if limit > 0 && n < plan.storage_allocations().count() {
            println!(
                "[    OK    ] Load weights.  {:.1} GiB (limited to {n} allocations)",
                done as f64 / ember_cuda::GIB as f64
            );
        } else {
            println!(
                "[    OK    ] Load weights.  {:.1} GiB  {:.1}s",
                done as f64 / ember_cuda::GIB as f64,
                t.elapsed().as_secs_f32()
            );
            if done != schedule.bytes {
                bail!("uploaded {done} B, schedule says {} B", schedule.bytes);
            }
        }
        if let Some(line) = crate::session::load_io_line(&load_io) {
            println!("{line}");
        }
    }

    if kernels {
        let t = std::time::Instant::now();
        // file name -> table-3 row index (rows are keyed by payload offset, and
        // the file table names the same cubin files).
        let mut module_handle: std::collections::HashMap<&str, ember_cuda::Module> =
            std::collections::HashMap::new();
        let mut loaded = 0usize;
        let mut missing_files = 0usize;
        for m in &dir.modules {
            if kernel_limit > 0 && loaded >= kernel_limit {
                break;
            }
            let Some(f) = dir.file(&m.cubin) else {
                missing_files += 1;
                continue;
            };
            let pt = match &meta {
                ember_core::Metadata::V4(man) => {
                    let Some(idx) = dir.table3.iter().position(|r| r.offset == f.offset) else {
                        missing_files += 1;
                        continue;
                    };
                    pkg.decrypt_resource(man, &pk, namespace, &dir.table3[idx])?
                }
                ember_core::Metadata::V6(_) | ember_core::Metadata::P2(_) => {
                    pkg.read_resource(&meta, f.offset, f.size)?
                }
            };
            if !pt.starts_with(b"\x7fELF") {
                continue;
            }
            let h = cuda.load_module(&pt)?;
            module_handle.insert(m.name.as_str(), h);
            loaded += 1;
        }
        // Every catalog row must resolve to a loaded module and a real function.
        let mut resolved = 0usize;
        let mut unresolved = 0usize;
        for row in &dir.catalog {
            match module_handle.get(row.module.as_str()) {
                Some(h) => match cuda.function(h, &row.function) {
                    Ok(_) => resolved += 1,
                    Err(_) => unresolved += 1,
                },
                None => unresolved += 1,
            }
        }
        println!(
            "[    OK    ] Prepare kernels.  {loaded} modules, {resolved}/{} catalog symbols \
             resolved ({unresolved} missing, {missing_files} files absent)  {:.1}s",
            dir.catalog.len(),
            t.elapsed().as_secs_f32()
        );
    }

    println!(
        "[    OK    ] Load complete.  {:.1}s total",
        t0.elapsed().as_secs_f32()
    );
    Ok(())
}

pub(crate) fn frame_cmd(log: &Path, manifest: &Path, verbose: bool, json: bool) -> Result<()> {
    let raw = std::fs::read(manifest)?;
    let dir = ember_core::Metadata::parse(&raw, u64::MAX)?.directory()?;
    let plan = ember_core::LoadPlan::build(&dir)?;
    let text = std::fs::read_to_string(log)?;
    let frame = ember_core::parse_frame(&text, &plan, &dir)?;

    if json {
        let blocks: Vec<serde_json::Value> = (0..=frame.launches)
            .map(|l| {
                serde_json::json!({
                    "launch": l,
                    "writes": frame.block(l).iter().map(|w| serde_json::json!({
                        "buffer": w.buffer,
                        "offset": w.offset,
                        "len": w.len,
                        "addr": format!("{:#x}", w.addr),
                        "async": !w.synchronous,
                    })).collect::<Vec<_>>(),
                })
            })
            .collect();
        println!("{}", serde_json::to_string_pretty(&blocks)?);
        return Ok(());
    }

    println!(
        "capture: {} writes in {} blocks{}",
        frame.writes.len(),
        frame.launches + 1,
        if frame.unresolved.is_empty() {
            ", every address resolved".to_string()
        } else {
            format!(
                ", {} UNRESOLVED {:?}",
                frame.unresolved.len(),
                frame.unresolved
            )
        }
    );
    for l in 0..=frame.launches {
        let block = frame.block(l);
        if block.is_empty() {
            continue;
        }
        let block_bytes: usize = block.iter().map(|w| w.len).sum();
        println!(
            "block {l} ({} writes, {} B){}",
            block.len(),
            block_bytes,
            if l == 0 {
                " — admission"
            } else {
                " — after launch"
            }
        );
        for w in block.iter().copied() {
            let note = if w.buffer == "admission_parameters" {
                match w.f32s() {
                    Some(v) => format!("{v:?}"),
                    None => String::new(),
                }
            } else if let Some(v) = w.int64s() {
                if w.len <= 64 && v.len() <= 8 {
                    format!("{v:?}")
                } else {
                    format!("int64[{}]", v.len())
                }
            } else if let Some(v) = w.int32s() {
                format!("{v:?}")
            } else {
                String::new()
            };
            if verbose || w.len <= 64 {
                println!(
                    "  {:<28} +{:<6} len={:<6} {}",
                    w.buffer, w.offset, w.len, note
                );
            }
        }
        if !verbose {
            let mut lens: Vec<String> = block
                .iter()
                .filter(|w| w.len > 64)
                .map(|w| format!("{}({})", w.buffer, w.len))
                .collect();
            lens.dedup();
            if !lens.is_empty() {
                println!("  large: {}", lens.join(", "));
            }
        }
    }
    Ok(())
}

pub(crate) fn ple(
    package: &Path,
    tokens: Option<String>,
    pad: Option<i64>,
    layer: Option<u32>,
    rows_out: Option<PathBuf>,
    publisher: Option<&Path>,
    json: bool,
    receipt_cache: Option<&Path>,
    paranoid: bool,
) -> Result<()> {
    let mut pkg = ember_core::Package::open(package)?;
    let man_raw = pkg.manifest_raw.clone();
    let meta = pkg.metadata_of(&man_raw)?;
    // Three families reach this diagnostic: a token-mapped payload-2 catalog
    // (the DSV41 shape — any table count, host-hashed), a GPU-indexed
    // payload-2 mailbox table (Qwen; one table) and the format-4 manifest.
    enum EngramView {
        Catalog(ember_core::engram::EngramCatalog, usize),
        Mailbox(ember_core::PleTable),
    }
    let view =
        match &meta {
            ember_core::Metadata::P2(p2) => {
                if let Some(publisher) = publisher {
                    let key = crate::publisher_key(publisher)?;
                    crate::readonly::admit_readonly(
                        &pkg,
                        &key,
                        package,
                        publisher,
                        receipt_cache,
                        paranoid,
                    )?;
                }
                let catalog = ember_core::engram::EngramCatalog::from_payload2(p2)?;
                if catalog.token_map.is_empty() {
                    EngramView::Mailbox(ember_core::PleTable::from_payload2(p2, layer)?)
                } else {
                    let index =
                        match layer {
                            Some(layer) => catalog
                                .tables
                                .iter()
                                .position(|table| table.layer == layer)
                                .ok_or_else(|| {
                                    anyhow::anyhow!(
                                "the catalog has no Engram table for layer {layer}; declared \
                                 layers {:?}",
                                catalog.tables.iter().map(|table| table.layer).collect::<Vec<_>>()
                            )
                                })?,
                            None if catalog.tables.len() == 1 => 0,
                            None => {
                                anyhow::bail!(
                        "the catalog declares {} Engram tables (layers {:?}); select one \
                         with --layer",
                        catalog.tables.len(),
                        catalog.tables.iter().map(|table| table.layer).collect::<Vec<_>>()
                    )
                            }
                        };
                    EngramView::Catalog(catalog, index)
                }
            }
            _ => {
                let table = ember_core::PleTable::from_metadata(&meta)?;
                if let Some(layer) = layer {
                    if layer != table.layer {
                        anyhow::bail!(
                            "the package's only Engram table is layer {}, not {layer}",
                            table.layer
                        );
                    }
                }
                EngramView::Mailbox(table)
            }
        };
    let ids: Vec<i64> = match tokens {
        Some(t) => t
            .split(',')
            .filter(|s| !s.trim().is_empty())
            .map(|s| {
                s.trim()
                    .parse::<i64>()
                    .map_err(|e| anyhow::anyhow!("bad token {s:?}: {e}"))
            })
            .collect::<Result<_>>()?,
        None => vec![248_045, 8678, 198, 24_342],
    };
    match view {
        EngramView::Catalog(catalog, index) => {
            let table = &catalog.tables[index];
            let hasher = table.hasher(&catalog)?;
            let rows = hasher.row_ids(&ids)?;
            let heads = table.heads();
            if let Some(path) = rows_out {
                let (weights, _scales) =
                    ember_core::engram::fetch_rows_via_package(&mut pkg, table, &rows)?;
                std::fs::write(&path, &weights)?;
                println!(
                    "wrote {} ({} B of compact weights, {} rows x {} B)",
                    path.display(),
                    weights.len(),
                    rows.len(),
                    table.row_geometry().0
                );
                return Ok(());
            }
            if json {
                let doc = serde_json::json!({
                    "layer": table.layer,
                    "encoding": format!("{:?}", table.encoding),
                    "orders": table.hash.orders,
                    "primes": table.hash.primes,
                    "offsets": table.hash.offsets,
                    "multipliers": table.hash.multipliers,
                    "pad_token": catalog.pad_token_id,
                    "pad_compressed": hasher.pad(),
                    "rows": table.rows,
                    "embedding_width": table.width,
                    "scale_block": table.scale_block,
                    "row_bytes": {
                        "weights": table.row_geometry().0,
                        "scales": table.row_geometry().1
                    },
                    "token_map": catalog.token_map.len(),
                    "tokens": ids,
                    "rows_per_token": rows.chunks(heads).map(<[u64]>::to_vec).collect::<Vec<_>>(),
                });
                println!("{}", serde_json::to_string_pretty(&doc)?);
                return Ok(());
            }
            println!(
                "Engram table layer {}.  {} heads (orders {:?}), {} rows, width {} x scale \
                 block {}, token map {} entries, pad {} -> compressed {}",
                table.layer,
                heads,
                table.hash.orders,
                table.rows,
                table.width,
                table.scale_block,
                catalog.token_map.len(),
                catalog.pad_token_id,
                hasher.pad()
            );
            println!(
                "  primes {:?}\n  offsets {:?}\n  multipliers {:?} (as signed, never \
                 regenerated)",
                table.hash.primes, table.hash.offsets, table.hash.multipliers
            );
            for (tok, row) in ids.iter().zip(rows.chunks(heads)) {
                println!("  token {tok:>7} -> {row:?}");
            }
        }
        EngramView::Mailbox(table) => {
            let pad = pad.unwrap_or(table.pad_token as i64);
            let rows = table.rows_for_padded(&ids, pad);
            if let Some(path) = rows_out {
                let (weights, scales) = table.fetch_rows(&mut pkg, &rows)?;
                std::fs::write(&path, &weights)?;
                println!(
                    "wrote {} ({} B of weights; {} B of scales not written)",
                    path.display(),
                    weights.len(),
                    scales.len()
                );
                return Ok(());
            }
            let (wb, sb) = table.row_geometry();
            if json {
                let doc = serde_json::json!({
                    "orders": table.orders,
                    "primes": table.primes,
                    "offsets": table.offsets,
                    "multipliers": table.multipliers,
                    "multipliers_checked": table.multipliers_checked,
                    "pad_token": table.pad_token,
                    "rows": table.rows,
                    "embedding_width": table.embedding_width,
                    "scale_block": table.scale_block,
                    "row_bytes": { "weights": wb, "scales": sb },
                    "tokens": ids,
                    "rows_per_token": rows,
                });
                println!("{}", serde_json::to_string_pretty(&doc)?);
                return Ok(());
            }
            println!(
                "PLE table.  {} heads (orders {:?}), {} rows, width {} x scale block {}",
                table.heads(),
                table.orders,
                table.rows,
                table.embedding_width,
                table.scale_block
            );
            println!(
                "  primes {:?}\n  offsets {:?}\n  multipliers {:?} ({})",
                table.primes,
                table.offsets,
                table.multipliers,
                if table.multipliers_checked {
                    "reproduced from splitmix64(1234)"
                } else {
                    "as stored"
                }
            );
            println!(
                "  {} rows/token, {} B weights + {} B scales per row",
                table.heads(),
                wb,
                sb
            );
            for (tok, r) in ids.iter().zip(rows.iter()) {
                println!("  token {tok:>7} -> {r:?}");
            }
        }
    }
    Ok(())
}

/// Parse a capture into staging blocks and check every address against the
/// manifest. This is the dry run of a replay: no GPU, no package, just the
/// question "do we know where each of these writes lands?".
pub(crate) fn vision_cmd(
    rgb: &Path,
    width: usize,
    height: usize,
    min_pixels: u64,
    max_pixels: u64,
    pixels_out: Option<PathBuf>,
    json: bool,
) -> Result<()> {
    let bytes = std::fs::read(rgb)?;
    let v = ember_core::preprocess_image(&bytes, width, height, min_pixels, max_pixels)?;
    if let Some(out) = pixels_out {
        let mut buf = Vec::with_capacity(v.pixel_values.len() * 4);
        for f in &v.pixel_values {
            buf.extend_from_slice(&f.to_le_bytes());
        }
        std::fs::write(&out, &buf)?;
        println!("wrote {} ({} B)", out.display(), buf.len());
        // Sibling dumps, so a whole staging block can be diffed against a capture.
        let sib = |suffix: &str, data: Vec<u8>| {
            let p = out.with_extension(suffix);
            let _ = std::fs::write(&p, data);
            p
        };
        let mut ids = Vec::new();
        for v in &v.position_ids {
            ids.extend_from_slice(&v.to_le_bytes());
        }
        sib("posids.bin", ids);
        let mut idx = Vec::new();
        for v in &v.interpolation_indices {
            idx.extend_from_slice(&v.to_le_bytes());
        }
        sib("indices.bin", idx);
        let mut wts = Vec::new();
        for v in &v.interpolation_weights {
            wts.extend_from_slice(&v.to_le_bytes());
        }
        sib("weights.bin", wts);
    }
    if json {
        println!(
            "{}",
            serde_json::json!({
                "source": {"width": width, "height": height},
                "resized": {"width": v.width, "height": v.height},
                "num_patches": v.num_patches,
                "cu_seqlens": v.cu_seqlens,
                "pixel_values": v.pixel_values.len(),
                "position_ids": v.position_ids.len(),
                "interpolation_indices": v.interpolation_indices.len(),
                "interpolation_weights": v.interpolation_weights.len(),
                "first_position_ids": &v.position_ids[..16.min(v.position_ids.len())],
                "first_interpolation_indices": &v.interpolation_indices[..12.min(v.interpolation_indices.len())],
            })
        );
    } else {
        println!(
            "resized {}x{}  patches {}  cu_seqlens {:?}  pixel floats {}",
            v.width,
            v.height,
            v.num_patches,
            v.cu_seqlens,
            v.pixel_values.len()
        );
        println!(
            "position ids (first 8): {:?}",
            &v.position_ids[..8.min(v.position_ids.len())]
        );
        println!(
            "interp indices (first 8): {:?}",
            &v.interpolation_indices[..8.min(v.interpolation_indices.len())]
        );
        println!(
            "interp weights (first 8): {:?}",
            &v.interpolation_weights[..8.min(v.interpolation_weights.len())]
        );
    }
    Ok(())
}

pub(crate) fn graph_cmd(
    path: &Path,
    catalog_path: Option<&Path>,
    limit: usize,
    json: bool,
) -> Result<()> {
    let blob = std::fs::read(path)?;
    let g = Graph::parse(&blob)?;
    let dir = match catalog_path {
        Some(p) => Some(read_catalog(p)?.1),
        None => None,
    };
    let a = analysis::analyze(&g, dir.as_ref());
    if json {
        println!("{}", serde_json::to_string_pretty(&a)?);
        return Ok(());
    }
    println!(
        "records: {} nodes, {} edges, {} binds, {} meta",
        a.nodes, a.edges, a.binds, a.meta
    );
    if let Some(seg) = &a.layers {
        let mut lens = seg.segment_lengths.clone();
        lens.sort_unstable();
        println!(
            "layers: {} recurring prologues (prefix {:?}); block length {}-{} (median {})",
            seg.count(),
            seg.prefix,
            lens.first().copied().unwrap_or(0),
            lens.last().copied().unwrap_or(0),
            lens.get(lens.len() / 2).copied().unwrap_or(0)
        );
    } else if let Some(p) = a.period {
        println!(
            "repeating block: {} nodes x {} repeats (match {:.1}%), starting at node {}",
            p.period,
            p.repeats,
            p.match_ratio * 100.0,
            p.start
        );
    }
    println!(
        "arguments: {} u64 ({} in allocations, {} arena pointers, {} scalars), {} descriptors",
        a.args.u64_args,
        a.args.in_allocation,
        a.args.unmapped_high,
        a.args.scalar,
        a.args.descriptor_args
    );
    println!("staging copies:");
    for b in a.bind_shapes.iter().take(6) {
        println!(
            "  {:>6} B  {} + -> {} +   x{}   ({} -> {})",
            b.size, b.src, b.dst, b.count, b.src, b.dst
        );
    }
    println!("kernels ({} distinct):", a.histogram.len());
    for k in a.histogram.iter().take(limit) {
        println!(
            "  {:5}x cat[{:4}] {:<10} {:<8} kinds{:?} grid {:?} block {:?} smem {}",
            k.count,
            k.catalog,
            k.module,
            k.function,
            k.kinds,
            k.sample_grid,
            k.sample_block,
            k.sample_smem
        );
    }
    println!(
        "showing {} of {} distinct kernels",
        limit.min(a.histogram.len()),
        a.histogram.len()
    );
    Ok(())
}

pub(crate) fn decrypt(
    package: &Path,
    publisher: &Path,
    mut index: usize,
    name: Option<&str>,
    namespace: &str,
    out: Option<&Path>,
    receipt_cache: Option<&Path>,
    paranoid: bool,
) -> Result<()> {
    let mut pkg = Package::open(package)?;
    let man_raw = pkg.manifest_raw.clone();
    let meta = pkg.metadata_of(&man_raw)?;
    let dir = meta.directory()?;
    // Payload 2: the file rows address the signed synthetic image, so admit
    // the package before the first resource byte is read. A matching receipt
    // skips the full streaming pass; `--paranoid` always runs it.
    if meta.as_payload2().is_some() {
        let key = publisher_key(publisher)?;
        crate::readonly::admit_readonly(&pkg, &key, package, publisher, receipt_cache, paranoid)?;
        if let Some(name) = name {
            dir.file(name)
                .with_context(|| format!("no file named {name}"))?;
            index = dir
                .files
                .iter()
                .position(|row| row.name == name)
                .with_context(|| format!("{name} is not a file row"))?;
            println!("{name} is file row {index}");
        }
        let row = dir
            .files
            .get(index)
            .with_context(|| format!("the package holds {} file row(s)", dir.files.len()))?;
        println!(
            "resource {}: offset {} size {}",
            index, row.offset, row.size
        );
        let plain = pkg.read_resource(&meta, row.offset, row.size)?;
        let elf = plain.starts_with(b"\x7fELF");
        println!("plaintext {} B  ELF={elf}", plain.len());
        match out {
            Some(path) => std::fs::write(path, &plain)?,
            None => {
                use sha2::Digest;
                println!("sha256 {}", hex::encode(sha2::Sha256::digest(&plain)));
            }
        }
        return Ok(());
    }
    let pk = publisher_key(publisher)?;
    // Format 6: the resources are the signed catalog, read through the chunk
    // digests and the zstd decoder; `--name` resolves through the file table.
    if let Some(f6) = meta.as_format6() {
        if let Some(name) = name {
            let file = dir
                .file(name)
                .with_context(|| format!("no file named {name}"))?;
            index = f6
                .resources
                .keys()
                .position(|off| *off == file.offset)
                .with_context(|| format!("{name} is not a catalogued resource"))?;
            println!("{name} is catalog row {index}");
        }
        let (offset, (compressed, entry)) = f6
            .resources
            .iter()
            .nth(index)
            .with_context(|| format!("the catalog holds {} resource(s)", f6.resources.len()))?;
        println!(
            "resource {}: offset {} stored {} plain {} digests {}",
            index,
            offset,
            entry.stored_bytes,
            entry.plain_bytes,
            entry.sha256.len()
        );
        let plain = pkg.read_resource(&meta, *offset, entry.stored_bytes)?;
        let _ = compressed;
        let elf = plain.starts_with(b"\x7fELF");
        println!("plaintext {} B  ELF={elf}", plain.len());
        match out {
            Some(o) => std::fs::write(o, &plain)?,
            None => {
                use sha2::Digest;
                println!("sha256 {}", hex::encode(sha2::Sha256::digest(&plain)));
            }
        }
        return Ok(());
    }
    let man = meta
        .as_manifest()
        .ok_or_else(|| anyhow::anyhow!("not a format-4 package"))?;
    if let Some(name) = name {
        // A graph or module is a file; its bytes live in the table-3 row whose
        // offset the file row names. Resolving here keeps graph inspection from
        // needing an index hunt.
        let file = dir
            .file(name)
            .with_context(|| format!("no file named {name}"))?;
        index = dir
            .table3
            .iter()
            .position(|r| r.offset == file.offset)
            .with_context(|| format!("{name} is not a table-3 resource"))?;
        println!("{name} is table-3 row {index}");
    }
    let row = dir
        .table3
        .get(index)
        .with_context(|| format!("table3 has {} rows", dir.table3.len()))?;
    println!(
        "resource {}: offset {} stored {} plain {} chunks {}",
        index,
        row.offset,
        row.size,
        row.plain,
        row.chunks()
    );
    let plain = pkg.decrypt_resource(man, &pk, namespace, row)?;
    let elf = plain.starts_with(b"\x7fELF");
    println!("plaintext {} B  ELF={elf}", plain.len());
    match out {
        Some(o) => std::fs::write(o, &plain)?,
        None => {
            use sha2::Digest;
            println!("sha256 {}", hex::encode(sha2::Sha256::digest(&plain)));
        }
    }
    Ok(())
}

pub(crate) fn region(
    manifest: &Path,
    region: &Path,
    publisher: &Path,
    namespace: &str,
    limit: usize,
) -> Result<()> {
    let raw = load_manifest(manifest)?;
    let meta = ember_core::Metadata::parse(&raw, u64::MAX)?;
    if meta.as_format6().is_some() {
        bail!(
            "region is the format-4 offline verifier; a format-6 package's \
             resources are zstd frames verified by the reader \
             (`ember verify <pkg> --publisher <profile>`)"
        );
    }
    let man = meta
        .as_manifest()
        .ok_or_else(|| anyhow::anyhow!("not a format-4 package"))?;
    let dir = man.directory()?;
    let pk = publisher_key(publisher)?;
    let bytes = std::fs::read(region)?;
    let base = dir.table3.first().context("empty table 3")?.offset;
    println!(
        "region {} B, base offset {}, {} rows",
        bytes.len(),
        base,
        dir.table3.len()
    );
    let n = if limit == 0 {
        dir.table3.len()
    } else {
        limit.min(dir.table3.len())
    };
    let (mut ok, mut elves, mut graphs) = (0usize, 0usize, 0usize);
    for (i, row) in dir.table3.iter().take(n).enumerate() {
        let start =
            row.offset
                .checked_sub(base)
                .with_context(|| format!("row {i} starts before the region"))? as usize;
        let end = start + row.size as usize;
        if end > bytes.len() {
            bail!("row {i} runs past the region: {end} > {}", bytes.len());
        }
        let ct = &bytes[start..end];
        let key = crypto::derive_resource_key(&pk, &man.hash_a, namespace, row.offset);
        let pt = crypto::decrypt_resource(ct, &key, &man.hash_a, row.offset, row.plain)
            .with_context(|| format!("row {i} decrypt (offset {})", row.offset))?;
        let again = crypto::encrypt_resource(&pt, &key, &man.hash_a, row.offset)?;
        if again != ct {
            bail!("row {i} re-encryption differs from the stored ciphertext");
        }
        if pt.starts_with(b"\x7fELF") {
            elves += 1;
        } else {
            graphs += 1;
        }
        ok += 1;
        if i % 500 == 0 {
            eprintln!("  {i}/{n}...");
        }
    }
    println!("{ok}/{n} rows: decrypt ok, re-encrypt byte-identical");
    println!("  {elves} ELF cubins, {graphs} other resources");
    Ok(())
}

pub(crate) fn exec_graph(
    package: &Path,
    graph_name: &str,
    publisher: &Path,
    namespace: &str,
    gpu: i32,
    rank: Option<usize>,
    skip_upload: bool,
    launch: bool,
) -> Result<()> {
    let t0 = std::time::Instant::now();
    let mut s = prepare_session(package, publisher, namespace, gpu, skip_upload, rank)?;
    println!(
        "[    OK    ] Load.  {:.1} GiB · {} modules · {:.1}s",
        ember_core::LoadPlan::gib(s.plan.stored_bytes),
        s.modules.len(),
        t0.elapsed().as_secs_f32()
    );

    let meta = s.pkg.metadata_of(&s.man_raw)?;
    let g = s.pkg.graph(&meta, &s.pk, namespace, graph_name)?;
    let (nn, ne, nb, nm) = g.counts();
    println!("graph {graph_name}: {nn} nodes, {ne} edges, {nb} binds, {nm} meta");

    let t = std::time::Instant::now();
    let exec = build_graph(&mut s, &g, graph_name)?;
    println!(
        "[    OK    ] Instantiate.  {exec:?}  {:.1}s",
        t.elapsed().as_secs_f32()
    );

    if launch {
        let stream = s.cuda.stream_create()?;
        let t = std::time::Instant::now();
        s.cuda.graph_launch(exec, stream)?;
        match s.cuda.stream_sync(stream) {
            Ok(()) => println!(
                "[    OK    ] Launch.  completed in {:.3}s",
                t.elapsed().as_secs_f32()
            ),
            Err(e) => println!("[ FAILED ] Launch.  {e}"),
        }
    }
    Ok(())
}

pub(crate) fn selftest() -> Result<()> {
    let base = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures");
    let man_raw = std::fs::read(base.join("gb202-manifest.bin"))?;
    let man = Manifest::parse(&man_raw)?;
    let dir = man.directory()?;
    println!("manifest     ok  {} sections", man.sections.len());
    println!(
        "directory    ok  {} catalog rows, {} graphs",
        dir.catalog.len(),
        dir.graphs.len()
    );
    for (name, file) in [
        ("vision16384", "graph-0-vision16384.bin"),
        ("decode1", "graph-28-decode1.bin"),
    ] {
        let blob = std::fs::read(base.join(file))?;
        let g = Graph::parse(&blob)?;
        let roundtrip = g.encode() == blob;
        let a = analysis::analyze(&g, Some(&dir));
        println!(
            "{:<12} ok  {} nodes  roundtrip={}  period={:?}",
            name,
            a.nodes,
            if roundtrip { "exact" } else { "MISMATCH" },
            a.period.map(|p| p.period)
        );
        if !roundtrip {
            bail!("{name} did not re-encode byte-identically");
        }
    }
    let ir = lower(
        &Graph::parse(&std::fs::read(base.join("graph-28-decode1.bin"))?)?,
        &dir,
        96,
    );
    let fill = ir
        .nodes
        .iter()
        .filter(|n| n.op.as_deref() == Some("glue.fill_u32"))
        .count();
    let verified = ir
        .nodes
        .iter()
        .filter(|n| n.confidence == Confidence::Verified)
        .count();
    println!("ir           ok  {fill} fills, {verified} verified nodes");
    Ok(())
}

/// Decrypt every module, resolve every catalog symbol, and compare the
/// catalog's declared argument widths with the cubin's own parameter table.
///
/// This is the check the runtime performs at Prepare (`loaded kernel parameter
/// layout differs from package`), run from the outside, on the publisher's own
/// code — and it is the experiment that decides whether the catalog's two
/// quirks (omitted 1-byte flags, struct-collapsed groups) are representable in
/// our arg model.
pub(crate) fn param_check(
    package: &Path,
    publisher: &Path,
    namespace: &str,
    gpu: i32,
    graph: Option<&str>,
) -> Result<()> {
    let mut pkg = Package::open(package)?;
    let man_raw = pkg.manifest_raw.clone();
    let meta = pkg.metadata_of(&man_raw)?;
    let dir = meta.directory()?;
    let pk = publisher_key(publisher)?;

    // Optional filter: catalog ids used by one graph.
    let wanted: Option<std::collections::BTreeSet<u64>> = match graph {
        Some(name) => {
            let row = dir.graph(name).context("no such graph")?;
            let f = dir.file(&row.file).context("graph file row")?;
            let pt = match &meta {
                ember_core::Metadata::V4(man) => {
                    let t3 = dir
                        .table3
                        .iter()
                        .find(|r| r.offset == f.offset)
                        .context("table3 row")?;
                    pkg.decrypt_resource(man, &pk, namespace, t3)?
                }
                ember_core::Metadata::V6(_) | ember_core::Metadata::P2(_) => {
                    pkg.read_resource(&meta, f.offset, f.size)?
                }
            };
            let g = Graph::parse(&pt)?;
            Some(g.nodes().map(|n| n.catalog).collect())
        }
        None => None,
    };

    let cuda = crate::session::open_session_device(gpu, &dir.context)?;
    let info = cuda.info()?;
    println!("GPU {} · SM{}{}", info.name, info.cc_major, info.cc_minor);

    // Load every module once.
    let mut handles: std::collections::HashMap<&str, ember_cuda::Module> = Default::default();
    for m in &dir.modules {
        let Some(f) = dir.file(&m.cubin) else {
            continue;
        };
        let mut pt = match &meta {
            ember_core::Metadata::V4(man) => {
                let Some(idx) = dir.table3.iter().position(|r| r.offset == f.offset) else {
                    continue;
                };
                pkg.decrypt_resource(man, &pk, namespace, &dir.table3[idx])?
            }
            ember_core::Metadata::V6(_) | ember_core::Metadata::P2(_) => {
                pkg.read_resource(&meta, f.offset, f.size)?
            }
        };
        // EMBER_MODULE_OVERRIDE="module-3=/path[,name=/path]" replaces a
        // decrypted module with a patched image. Diagnostic only: it exists to
        // separate "the kernel's work is wrong" from "the kernel's ordering
        // wait never completes" by editing the SASS of one function.
        if let Some(spec) = std::env::var_os("EMBER_MODULE_OVERRIDE") {
            for part in spec.to_string_lossy().split(',') {
                if let Some((name, path)) = part.split_once('=') {
                    if name == m.name {
                        pt = std::fs::read(path)?;
                        eprintln!("[override] {} <- {}", name, path);
                    }
                }
            }
        }
        if !pt.starts_with(b"\x7fELF") {
            continue;
        }
        handles.insert(m.name.as_str(), cuda.load_module(&pt)?);
    }
    println!("{} modules loaded", handles.len());

    let (mut exact, mut dropped, mut collapsed, mut mismatch) = (0usize, 0usize, 0usize, 0usize);
    let mut examples: Vec<String> = Vec::new();
    for (i, row) in dir.catalog.iter().enumerate() {
        if let Some(w) = &wanted {
            if !w.contains(&(i as u64)) {
                continue;
            }
        }
        let Some(h) = handles.get(row.module.as_str()) else {
            continue;
        };
        let Ok(f) = cuda.function(h, &row.function) else {
            continue;
        };
        let n = cuda.param_count(&f)?;
        let mut widths: Vec<u32> = Vec::with_capacity(n);
        for k in 0..n {
            widths.push(cuda.param_info(&f, k)?.1 as u32);
        }
        if widths == row.kinds {
            exact += 1;
        } else {
            let no_ones: Vec<u32> = row.kinds.iter().copied().filter(|k| *k != 1).collect();
            if widths == no_ones {
                dropped += 1;
            } else if widths.len() < row.kinds.len() {
                collapsed += 1;
                if examples.len() < 8 {
                    examples.push(format!(
                        "cat[{i}] {} {}: catalog {:?} -> cubin {:?}",
                        row.module, row.function, row.kinds, widths
                    ));
                }
            } else {
                mismatch += 1;
                if examples.len() < 8 {
                    examples.push(format!(
                        "cat[{i}] {} {}: catalog {:?} vs cubin {:?}",
                        row.module, row.function, row.kinds, widths
                    ));
                }
            }
        }
    }
    println!(
        "catalog rows: {exact} exact, {dropped} drop-1s, {collapsed} collapsed, {mismatch} unexplained"
    );
    for e in examples {
        println!("  {e}");
    }
    Ok(())
}

/// Print the graph contracts a package carries: one line per graph, then its
/// inputs as `buffer <- Source(index)`.
///
/// The contracts sit in plaintext near the end of the file, after the tokenizer
/// blob; there is no length prefix for the block, so the parser scans the tail and
/// keeps the longest run of valid records. 8 MiB is generous - a 69-graph package
/// uses about 60 KiB - and bounded so a 72 GiB package does not cost a full read.
/// Open a payload container when the file is one. A bare manifest blob (the
/// fixture form the tail-scanning decoders use) returns `None`.
fn open_container(package: &Path) -> Result<Option<Package>> {
    use std::io::Read as _;
    let mut f =
        std::fs::File::open(package).with_context(|| format!("opening {}", package.display()))?;
    let mut first = [0u8; 8];
    let n = f.read(&mut first)?;
    if n == 8 && u64::from_le_bytes(first) > 0 && u64::from_le_bytes(first) < 1 << 24 {
        Ok(Some(Package::open(package)?))
    } else {
        Ok(None)
    }
}

pub(crate) fn contract_cmd(
    package: &Path,
    only: Option<&str>,
    json: bool,
    model: bool,
    publisher: Option<&Path>,
    receipt_cache: Option<&Path>,
    paranoid: bool,
) -> Result<()> {
    // A container's declarations live in its signed bodies, not necessarily in
    // the tail: payload format 2 keeps the model contract in the deployment
    // body and the settings in package body field 6. Read those the way the
    // engine does; a bare manifest keeps the tail scan.
    let pkg = open_container(package)?;
    let manifest_raw = pkg.as_ref().map(|pkg| pkg.manifest_raw.clone());
    let meta = match (&pkg, manifest_raw.as_deref()) {
        (Some(pkg), Some(raw)) => Some(pkg.metadata_of(raw)?),
        _ => None,
    };
    let signed_contract = match &meta {
        Some(meta) if model => Some(meta.model_contract()?),
        _ => None,
    };
    // Without a publisher profile there is no key to admit under, so the
    // container read above is all this command needs; receipt flags have no
    // effect.
    if let Some(publisher) = publisher {
        let pkg = pkg.as_ref().ok_or_else(|| {
            anyhow::anyhow!(
                "{} is a bare manifest; --publisher needs a package container",
                package.display()
            )
        })?;
        let key = publisher_key(publisher)?;
        crate::readonly::admit_readonly(pkg, &key, package, publisher, receipt_cache, paranoid)?;
    }
    let mut f =
        std::fs::File::open(package).with_context(|| format!("opening {}", package.display()))?;
    let size = f.metadata()?.len();
    let tail = size.min(8 << 20);
    use std::io::{Read, Seek, SeekFrom};
    f.seek(SeekFrom::Start(size - tail))?;
    let mut buf = vec![0u8; tail as usize];
    f.read_exact(&mut buf)?;
    let settings = if model {
        match &meta {
            Some(meta) => Some(meta.frontend_settings()?),
            None => ember_core::parse_frontend_settings(&buf),
        }
    } else {
        None
    };
    if model {
        let mc = match signed_contract.as_ref() {
            Some(mc) => mc.clone(),
            None => ember_core::parse_model_contract(&buf).with_context(|| {
                format!(
                    "no model contract in the last {} MiB of {}",
                    tail >> 20,
                    package.display()
                )
            })?,
        };
        if json {
            println!(
                "{}",
                serde_json::json!({
                    "version": mc.version,
                    "vocabulary": mc.vocabulary,
                    "graphs": mc.graphs.len(),
                    "cache": {
                        "page_tokens": mc.cache.page_tokens,
                        "regions": mc.cache.regions,
                        "page_tables": mc.cache.page_tables.iter().map(|t| serde_json::json!({
                            "buffer": t.buffer, "page_offset": t.page_offset,
                        })).collect::<Vec<_>>(),
                    },
                    "vision": {
                        "features_per_request": mc.vision.features_per_request,
                        "max_images": mc.vision.max_images,
                        "patches_per_feature": mc.vision.patches_per_feature,
                        "patch_capacities": mc.vision.patch_capacities,
                        "feature_slots": mc.vision.feature_slots,
                    },
                    "frontend": frontend_contract_json(&mc.frontend),
                    // The other half of the frontend declaration, read through
                    // the signed accessor the engine uses. Payload format 2
                    // keeps it in package body field 6, which the tail scan
                    // cannot see.
                    "frontend_settings": settings.as_ref().map(frontend_settings_json),
                    "audio": mc.audio.as_ref().map(|a| serde_json::json!({
                        "version": a.version,
                        "feature_slots": a.feature_slots,
                        "soft_tokens_per_request": a.soft_tokens_per_request,
                        "mel_frames_per_request": a.mel_frames_per_request,
                        "mel_bins": a.mel_bins,
                        "samples_per_request": a.samples_per_request,
                        "sample_rate": a.sample_rate,
                        "soft_token_buckets": a.soft_token_buckets,
                        "audio_token": a.audio_token,
                        "boa_token": a.boa_token,
                        "eoa_token": a.eoa_token,
                    })),
                })
            );
            return Ok(());
        }
        println!(
            "model contract v{}  vocabulary {}  {} graph(s)",
            mc.version,
            mc.vocabulary,
            mc.graphs.len()
        );
        println!(
            "  cache    page_tokens {}  {} region(s)  page table(s): {}",
            mc.cache.page_tokens,
            mc.cache.regions,
            mc.cache
                .page_tables
                .iter()
                .map(|t| format!("{}@{}", t.buffer, t.page_offset))
                .collect::<Vec<_>>()
                .join(", ")
        );
        println!(
            "  vision   {}..{} patches ({:?})  {} per feature  {} features/request  {} image(s)  {} slot(s)",
            mc.vision.patch_capacities.first().copied().unwrap_or(0),
            mc.vision.patch_capacities.last().copied().unwrap_or(0),
            mc.vision.patch_capacities,
            mc.vision.patches_per_feature,
            mc.vision.features_per_request,
            mc.vision.max_images,
            mc.vision.feature_slots
        );
        if let Some(sv) = ember_core::ServingContract::parse(&buf) {
            println!(
                "  serving  max {} tokens  prefill chunk {}  pages {}  page_tokens {}  state rows {}  snapshots {}  specs {:?}",
                sv.max_sequence_tokens,
                sv.prefill_chunk_size,
                sv.pages,
                sv.page_tokens,
                sv.state_rows,
                sv.snapshots,
                sv.speculative_widths
            );
        }
        println!(
            "  frontend layout {} ({})  prep {:?}  mRoPE axes {}  image token {:?}",
            mc.frontend.image_layout.unwrap_or(0),
            mc.frontend
                .image_layout
                .map(ember_core::contract::image_layout_name)
                .unwrap_or("?"),
            mc.frontend.image_preparation,
            mc.frontend.position_dimensions,
            mc.frontend.image_token
        );
        match &mc.audio {
            Some(a) => println!(
                "  audio    v{}  {} token cap  {} frames x {} bins  {} samples @ {} Hz  buckets {:?}  {} slot(s)",
                a.version,
                a.soft_tokens_per_request,
                a.mel_frames_per_request,
                a.mel_bins,
                a.samples_per_request,
                a.sample_rate,
                a.soft_token_buckets,
                a.feature_slots
            ),
            None => println!("  audio    absent"),
        }
        return Ok(());
    }
    let graphs = match signed_contract.as_ref() {
        Some(mc) => mc.graphs.clone(),
        None => ember_core::parse_contract(&buf),
    };
    if graphs.is_empty() {
        bail!(
            "no graph contracts in the last {} MiB of {}",
            tail >> 20,
            package.display()
        );
    }
    let selected: Vec<_> = graphs
        .iter()
        .filter(|g| only.is_none_or(|n| g.name == n))
        .collect();
    if selected.is_empty() {
        bail!(
            "no graph named {only:?}; the package declares {}",
            graphs
                .iter()
                .map(|g| g.name.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        );
    }
    if json {
        let doc: Vec<_> = selected
            .iter()
            .map(|g| {
                serde_json::json!({
                    "name": g.name,
                    "kind": g.kind,
                    "kind_name": ember_core::contract::kind_name(g.kind),
                    "pending_token": g.pending_token,
                    "inputs": g.inputs.iter().map(|i| serde_json::json!({
                        "buffer": i.name,
                        "source": i.source,
                        "source_name": i.source_name(),
                        "indexing": i.indexing,
                        "indexing_name": ember_core::contract::indexing_name(i.indexing),
                        "value_offset": i.value_offset,
                        "padding": i.padding,
                        "tensor": i.tensor,
                    })).collect::<Vec<_>>(),
                })
            })
            .collect();
        println!("{}", serde_json::to_string_pretty(&doc)?);
        return Ok(());
    }
    println!(
        "{} graph contract(s) in the last {} MiB",
        graphs.len(),
        tail >> 20
    );
    for g in &selected {
        println!(
            "\n{}\n  {} input(s)  kind={}  rows/request={}",
            g.name,
            g.inputs.len(),
            ember_core::contract::kind_name(g.kind),
            g.state_rows_per_request
        );
        if let Some(pending) = &g.pending_token {
            println!("  pending token <- {pending}");
        }
        for i in &g.inputs {
            println!(
                "    {:<28} <- {:<22} {:<14} pad={}",
                i.name,
                i.source_name(),
                ember_core::contract::indexing_name(i.indexing),
                i.padding
            );
        }
    }
    Ok(())
}

/// Everything `ember stage` needs beyond the package and the graph name.
pub(crate) struct StageCmdArgs<'a> {
    pub tokens: Vec<u32>,
    /// The whole prompt, which the histogram counts; `tokens` is the chunk.
    pub prompt: Vec<u32>,
    /// The token a decode step consumes.
    pub pending: i64,
    pub positions_start: usize,
    pub consumed: i64,
    pub pages: Vec<i32>,
    pub slot: i64,
    pub generation: i64,
    pub state: &'a str,
    pub state_source: i64,
    pub state_destination: i64,
    pub expected_consumed: i64,
    pub max_new_tokens: u32,
    pub eos: Vec<u32>,
    pub data: bool,
    pub json: bool,
}

/// Stage one graph from the package's contract, with no capture involved.
///
/// The output is the interesting part: it is the whole request, as bytes, in the
/// order the runtime stages them. A foreign package's capture cannot show this -
/// its host writes into mapped memory and copies device-to-device - so this table
/// is the only place the staging is visible at all.
pub(crate) fn stage_cmd(package: &Path, graph: &str, args: &StageCmdArgs) -> Result<()> {
    let pkg = ember_core::Package::open(package)?;
    let man_raw = pkg.manifest_raw.clone();
    let man = pkg.metadata_of(&man_raw)?;
    let dir = man.directory()?;
    let plan = ember_core::LoadPlan::build(&dir)?;
    // The contract sits in the tail; read it the same way `contract` does.
    let tail_len = 8usize << 20;
    let mut f = std::fs::File::open(package)?;
    use std::io::{Read, Seek, SeekFrom};
    let size = f.metadata()?.len();
    let tail_len = size.min(tail_len as u64);
    f.seek(SeekFrom::Start(size - tail_len))?;
    let mut tail = vec![0u8; tail_len as usize];
    f.read_exact(&mut tail)?;
    let contracts = ember_core::parse_contract(&tail);
    let contract = contracts
        .iter()
        .find(|c| c.name == graph)
        .with_context(|| {
            format!(
                "no graph named {graph}; the package declares {}",
                contracts
                    .iter()
                    .map(|c| c.name.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        })?;
    let prompt: Vec<u32> = if args.prompt.is_empty() {
        args.tokens.clone()
    } else {
        args.prompt.clone()
    };
    if !matches!(args.state, "snapshot" | "restore" | "init" | "none") {
        bail!(
            "--state must be snapshot, restore, init or none, not {:?}",
            args.state
        );
    }
    let sampling = ember_core::stage::Sampling::default();
    let ctx = ember_core::StageCtx {
        lanes: &[],
        compact_request_rows: false,
        padded_submission_rows: false,
        slot: args.slot,
        generation: args.generation,
        seq: 1,
        tokens: &args.tokens,
        prompt: &prompt,
        positions_start: args.positions_start,
        consumed: args.consumed,
        snapshot_consumed: args.expected_consumed.max(args.consumed),
        pending: args.pending,
        pages: &args.pages,
        state_slot: args.state_source,
        execution_rows: 1,
        snapshot_slot: args.state_destination,
        prefix_slot: args.state_source,
        concurrency: 16,
        cache: None,
        image: None,
        images: &[],
        feature_slot: -1,
        feature_offset: 0,
        image_token: ember_core::stage::IMAGE_TOKEN,
        audio: None,
        audio_feature_slot: -1,
        audio_feature_offset: 0,
        audio_token: 0,
        sampling: &sampling,
        max_new_tokens: args.max_new_tokens,
        eos_ids: &args.eos,
        eos_count: args.eos.len(),
        sample: true,
        grammar: None,
    };
    let planned = ember_core::plan_graph(contract, &plan, &ctx, 0);
    if args.json {
        let mut out = Vec::new();
        out.push(format!(
            "{{\n \"graph\": {},\n \"inputs\": {},\n \"bytes\": {},\n \"writes\": [",
            serde_json::to_string(graph)?,
            contract.inputs.len(),
            planned.total_bytes()
        ));
        for (i, w) in planned.writes.iter().enumerate() {
            let data: Vec<String> = w
                .data
                .as_deref()
                .unwrap_or_default()
                .iter()
                .take(if args.data { 32 } else { 0 })
                .map(|b| format!("{b:02x}"))
                .collect();
            out.push(format!(
                "{}{{\"name\": {},\"offset\": {}, \"len\": {}, \"addr\": \"{:#x}\", \"data\": \"{}\"}}",
                if i == 0 { "\n  " } else { ",\n  " },
                serde_json::to_string(&w.buffer)?,
                w.offset,
                w.len,
                w.addr,
                data.join("")
            ));
        }
        out.push("\n ]\n}".to_string());
        println!("{}", out.join(""));
        let _ = pkg;
        return Ok(());
    }
    println!(
        "{}: {} input(s), {} write(s), {} B",
        graph,
        contract.inputs.len(),
        planned.writes.len(),
        planned.total_bytes()
    );
    for w in &planned.writes {
        print!(
            "  {:26} off={:<7} len={:<7} addr={:#x}",
            w.buffer, w.offset, w.len, w.addr
        );
        if args.data {
            let bytes = w.data.as_deref().unwrap_or_default();
            let shown = bytes.len().min(16);
            print!(
                "  {}",
                bytes[..shown]
                    .iter()
                    .map(|b| format!("{b:02x}"))
                    .collect::<String>()
            );
            if shown < bytes.len() {
                print!("..");
            }
        }
        println!();
    }
    if !planned.skipped.is_empty() {
        println!(
            "skipped (no value this build can derive): {}",
            planned.skipped.join(", ")
        );
    }
    Ok(())
}

/// One JSON object for a package's `FrontendContract`, shared by `contract`
/// and `inspect` so the export gate and the operator read the same shape.
pub(crate) fn frontend_contract_json(
    f: &ember_core::contract::FrontendContract,
) -> serde_json::Value {
    serde_json::json!({
        "tools": f.tools.as_ref().map(|tools| serde_json::json!({
            "kind": tools.kind,
            "wrapping_newlines": tools.wrapping_newlines,
            "tag_separator": tools.tag_separator,
        })),
        "reasoning": f.reasoning.as_ref().map(|r| serde_json::json!({
            "kind": r.kind,
            "open": r.open,
            "close": r.close,
            "wrapping_newlines": r.wrapping_newlines,
            "terminal_markers": r.terminal_markers,
        })),
        "rejected_tokens": &f.rejected_tokens,
        "message_end_markers": &f.message_end_markers,
        "prefix_boundary": f.prefix_boundary.as_ref().map(|p| serde_json::json!({
            "roles": p.roles,
            "append_role": p.append_role,
            "continue_final_message": p.continue_final_message,
            "minimum_messages": p.minimum_messages,
            "required_start": p.required_start,
            "required_end": p.required_end,
            "required_marker": p.required_marker,
        })),
        "image_preparation": f.image_preparation,
        "image_layout": f.image_layout,
        "image_layout_name": f.image_layout.map(ember_core::contract::image_layout_name),
        "position_dimensions": f.position_dimensions,
        "image_token": f.image_token,
        "image_span": f.image_span.as_ref().map(|span| serde_json::json!({
            "start_token": span.start_token,
            "end_token": span.end_token,
            "max_tokens": span.max_tokens,
            "interior_tokens": span.interior_tokens,
            "unscoped_tokens": span.unscoped_tokens,
        })),
        "image_patch": f.image_patch,
        "image_pool": f.image_pool,
        "image_soft_tokens": f.image_soft_tokens,
        "boi_token": f.boi_token,
        "eoi_token": f.eoi_token,
        "assistant_marker": &f.assistant_marker,
    })
}

/// One JSON object for a package's `FrontendSettings`, shared by `inspect`
/// and the dedicated frontend command so the export gate and the operator
/// read the same shape.
pub(crate) fn frontend_settings_json(
    fe: &ember_core::contract::FrontendSettings,
) -> serde_json::Value {
    let image = fe.image.map(|i| {
        let qwen = i.qwen;
        let deepseek = i.deepseek_row_major;
        let gemma4 = i.gemma4;
        let patch_merge = i.patch_merge;
        let gemma4_v6 = i.gemma4_v6;
        let siglip = i.siglip;
        serde_json::json!({
            "profile": if qwen.is_some() {
                "qwen"
            } else if deepseek.is_some() {
                "deepseek_row_major"
            } else if gemma4.is_some() {
                "gemma4"
            } else if patch_merge.is_some() {
                "patch_merge"
            } else if gemma4_v6.is_some() {
                "gemma4_v6"
            } else if siglip.is_some() {
                "siglip"
            } else {
                "non-qwen"
            },
            "min_pixels": qwen.map_or(0, |q| q.min_pixels),
            "max_pixels": qwen.map_or(0, |q| q.max_pixels),
            "position_side": qwen.map_or(0, |q| q.position_side),
            "image_token_id": i.image_token_id,
            "video_token_id": qwen.map(|q| q.video_token_id),
            "deepseek_row_major": deepseek.map(|d| serde_json::json!({
                "min_pixels": d.min_pixels,
                "max_tokens": d.max_tokens,
                "max_width_height_ratio": d.max_width_height_ratio,
            })),
            "gemma4": gemma4.map(|g| serde_json::json!({
                "patch": g.patch,
                "pool": g.pool,
                "max_soft_tokens": g.max_soft_tokens,
                "image_token_id": g.image_token_id,
                "boi_token_id": g.boi_token_id,
                "eoi_token_id": g.eoi_token_id,
            })),
            "patch_merge": patch_merge.map(|p| serde_json::json!({
                "patch_size": p.patch_size,
                "min_pixels": p.min_pixels,
                "max_pixels": p.max_pixels,
                "mean_is_finite": p.mean_is_finite,
                "std_is_positive": p.std_is_positive,
                "tokens_are_distinct": p.tokens_are_distinct,
            })),
            "gemma4_v6": gemma4_v6.map(|g| serde_json::json!({
                "patch_size": g.patch_size,
                "max_patches": g.max_patches,
                "tokens_are_distinct": g.tokens_are_distinct,
            })),
            "siglip": siglip.map(|s| serde_json::json!({
                "image_size": s.image_size,
                "patch": s.patch,
                "image_token_id": s.image_token_id,
                "image_seq_length": s.image_seq_length,
            })),
        })
    });
    serde_json::json!({
        "prompt_encoder": fe.prompt_encoder,
        "template_encoding": fe.template_encoding,
        "tokenizer": {
            "bos_token": &fe.tokenizer.bos_token,
            "eos_token": &fe.tokenizer.eos_token,
            "unk_token": &fe.tokenizer.unk_token,
            "sep_token": &fe.tokenizer.sep_token,
            "pad_token": &fe.tokenizer.pad_token,
            "cls_token": &fe.tokenizer.cls_token,
            "mask_token": &fe.tokenizer.mask_token,
            "additional_special_tokens": &fe.tokenizer.additional_special_tokens,
        },
        "eos_token_ids": &fe.eos_token_ids,
        "image_placeholder_token": fe.image_placeholder_token,
        "image": image,
    })
}

/// Print the frontend settings the package declares.
///
/// These were guesses: the resize bounds decide how many patches an image becomes,
/// and the stop ids decide when a request ends.
pub(crate) fn frontend_cmd(package: &Path, json: bool) -> Result<()> {
    // Payload format 2 keeps the settings in the signed package body, not the
    // file tail; a container is read through the same accessor the engine uses.
    let pkg = open_container(package)?;
    let manifest_raw = pkg.as_ref().map(|pkg| pkg.manifest_raw.clone());
    let fe = match (&pkg, manifest_raw.as_deref()) {
        (Some(pkg), Some(raw)) => pkg.metadata_of(raw)?.frontend_settings()?,
        _ => {
            use std::io::{Read, Seek, SeekFrom};
            let mut f = std::fs::File::open(package)
                .with_context(|| format!("opening {}", package.display()))?;
            let size = f.metadata()?.len();
            let tail = size.min(8 << 20);
            f.seek(SeekFrom::Start(size - tail))?;
            let mut buf = vec![0u8; tail as usize];
            f.read_exact(&mut buf)?;
            ember_core::parse_frontend_settings(&buf).context("no frontend settings")?
        }
    };
    if json {
        println!("{}", frontend_settings_json(&fe));
        return Ok(());
    }
    println!("eos_token_ids      {:?}", fe.eos_token_ids);
    println!("image placeholder  {:?}", fe.image_placeholder_token);
    match fe.image.and_then(|i| i.qwen) {
        Some(q) => println!(
            "image pixels       {}..{}  position side {}  image token {:?}  video token {:?}",
            q.min_pixels, q.max_pixels, q.position_side, q.image_token_id, q.video_token_id
        ),
        None => println!("image              (no Qwen profile declared)"),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{rank_check_cmd, rank_check_degree_gate};
    use std::path::PathBuf;

    /// `frontend_settings_json` is the export gate's view of the settings
    /// half. It serialised only the Qwen and DeepSeek row-major arms, so a
    /// Gemma/SigLIP package printed an image object with no profile at all.
    #[test]
    fn frontend_settings_json_prints_every_image_arm() {
        use ember_core::contract::{
            FrontendSettings, Gemma4Image, ImageSettings, PatchMergeGemma4V6, PatchMergeImage,
            SiglipImage,
        };
        let fe = FrontendSettings {
            image: Some(ImageSettings {
                gemma4: Some(Gemma4Image {
                    patch: 16,
                    pool: 3,
                    max_soft_tokens: 280,
                    image_token_id: Some(1),
                    boi_token_id: Some(2),
                    eoi_token_id: Some(3),
                }),
                patch_merge: Some(PatchMergeImage {
                    patch_size: 14,
                    min_pixels: 1,
                    max_pixels: 2,
                    mean_is_finite: true,
                    std_is_positive: true,
                    tokens_are_distinct: true,
                }),
                gemma4_v6: Some(PatchMergeGemma4V6 {
                    patch_size: 16,
                    max_patches: 10,
                    tokens_are_distinct: true,
                }),
                siglip: Some(SiglipImage {
                    image_size: 448,
                    patch: 14,
                    image_token_id: Some(4),
                    image_seq_length: 64,
                }),
                ..Default::default()
            }),
            ..Default::default()
        };
        let doc = super::frontend_settings_json(&fe);
        for key in ["gemma4", "patch_merge", "gemma4_v6", "siglip"] {
            assert!(doc["image"][key].is_object(), "{key}: {doc}");
        }
        assert_eq!(doc["image"]["gemma4"]["patch"], 16);
        assert_eq!(doc["image"]["siglip"]["image_seq_length"], 64);
        assert_eq!(doc["image"]["profile"], "gemma4");

        // The live/v5b DeepSeek shape the gate compares: the row-major profile
        // and the placeholder id.
        let fe = FrontendSettings {
            eos_token_ids: vec![1],
            image_placeholder_token: Some(129_264),
            image: Some(ImageSettings {
                deepseek_row_major: Some(ember_core::contract::DeepseekRowMajorImage {
                    min_pixels: 295_936,
                    max_tokens: 1024,
                    max_width_height_ratio: None,
                }),
                ..Default::default()
            }),
            ..Default::default()
        };
        let doc = super::frontend_settings_json(&fe);
        assert_eq!(doc["image"]["profile"], "deepseek_row_major");
        assert_eq!(doc["image"]["deepseek_row_major"]["min_pixels"], 295_936);
        assert_eq!(doc["image"]["deepseek_row_major"]["max_tokens"], 1024);
        assert_eq!(doc["image_placeholder_token"], 129_264);
        assert_eq!(doc["eos_token_ids"], serde_json::json!([1]));
    }

    fn fixture(name: &str) -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures")
            .join(name)
    }

    #[test]
    fn rank_check_boots_a_genuine_abi5_two_rank_world() {
        let publisher = fixture("publisher-abi5-fixture.json");
        rank_check_cmd(
            &fixture("abi5-ple-spec-tp2.safetensors"),
            &publisher,
            5_000,
            false,
        )
        .expect("the genuine ABI5 TP2 package must boot both ranks");
        rank_check_cmd(
            &fixture("abi5-ple-spec-tp2-prepared.safetensors"),
            &publisher,
            5_000,
            false,
        )
        .expect("the prepared ABI5 TP2 handoff must boot both ranks");
    }

    #[test]
    fn rank_check_refuses_an_incoherent_rank_set() {
        let publisher = fixture("publisher-abi5-fixture.json");
        let error = rank_check_cmd(
            &fixture("tp2-mutants/world-3.safetensors"),
            &publisher,
            5_000,
            false,
        )
        .expect_err("a wrong world size must refuse");
        assert!(
            error
                .to_string()
                .contains("signed cluster declares world 3"),
            "{error}"
        );
        let error = rank_check_cmd(
            &fixture("abi5-ple-spec.safetensors"),
            &publisher,
            5_000,
            false,
        )
        .expect_err("rank-check needs at least two ranks");
        let text = error.to_string();
        assert!(
            text.contains("multi-rank package rank-check supports degrees 2..=16")
                && text.contains("carries 1 rank(s)"),
            "{text}"
        );
    }

    #[test]
    fn rank_check_degree_gate_accepts_two_through_max_boot_degree() {
        let max = ember_core::rank::MAX_BOOT_DEGREE;
        assert_eq!(max, 16);
        for degree in 2..=max {
            rank_check_degree_gate(degree)
                .unwrap_or_else(|error| panic!("degree {degree} must pass the gate: {error}"));
        }
        for degree in [0usize, 1, max + 1] {
            let error = rank_check_degree_gate(degree).unwrap_err();
            let text = error.to_string();
            assert!(
                text.contains(&format!("supports degrees 2..={max}"))
                    && text.contains(&format!("carries {degree} rank(s)")),
                "degree {degree} must refuse by name: {text}"
            );
        }
    }
}
