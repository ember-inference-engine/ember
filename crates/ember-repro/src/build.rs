//! Deterministic assembly of a signed format-4 package from a recipe.
//!
//! The writer is the "equivalent" of `flarepack pack --recipe` for the
//! reproducibility milestone: it produces a real `flare.metadata` container
//! with four signed sections, a table-3 resource region, a content id over the
//! plan/graphs/kernels/assets/capacities, and a payload directory. It is
//! **not** a tensor planner; the checkpoint is copied as one storage
//! allocation exactly as pinned, and the graph/kernels are the recipe's
//! inputs. The two historical model packages in the milestone are marked
//! unreproducible because their flarepack plan/walks are not in this cell.

use ed25519_dalek::{Signer, SigningKey};
use ember_core::crypto;
use ember_core::graph::Graph;
use ember_core::pb::{put_bytes, put_msg, put_str, put_u64, put_varint};
use ember_core::Package;
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::io::Write;
use std::path::Path;

use crate::recipe::canonical_value;
use crate::{Error, Recipe};

/// Domain separator for the package id. The recipe body is signed separately.
const PACKAGE_DOMAIN: &[u8] = b"flare.repro.package.v1\0";
/// Format-4 package version written by this assembler.
const MANIFEST_VERSION: u64 = 4;
/// The only plan schema version a format-4 package accepts.
const PLAN_VERSION: u64 = 1;
/// The execution ABI `rank::verify_rank` requires for format 4.
const EXECUTION_ABI: u64 = 3;
/// 4 KiB resource alignment, as every other format-4 writer uses.
const RESOURCE_ALIGN: u64 = 4096;
/// A VA far above any real allocation, used by the single weight allocation.
const WEIGHT_VA: u64 = 0x0000_0100_0000_0000;

#[derive(Debug, Clone)]
pub struct PackOptions<'a> {
    /// Root every recipe-relative input path is resolved against.
    pub root: &'a Path,
    pub seed: [u8; 32],
    /// Actual binary SHA-256 supplied by the CLI; compared with the recipe's.
    pub tool_sha256: Option<String>,
    /// Refuse a binary mismatch instead of recording it.
    pub strict_tools: bool,
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct BuildInfo {
    pub sha256: String,
    pub bytes: u64,
    pub package_id: String,
    pub content_id: String,
    pub payload_bytes: u64,
    pub manifest_bytes: u64,
    pub publisher_fingerprint: String,
    pub tool_sha256: Option<String>,
    /// True when the recipe pins a different binary than the one that ran.
    pub tool_mismatch: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct ReproOutcome {
    pub built: BuildInfo,
    pub expected_sha256: String,
    pub matched: bool,
}

/// Build the package named by `recipe` into `out`.
///
/// The output is hashed while it is written, then re-opened and passed through
/// `Package::verify_serving` (rank shape, section signatures, payload bounds
/// and the declared content id) before a successful return. A partial file is
/// left on failure so the error is diagnosable, never reported as a package.
pub fn build(recipe: &Recipe, options: &PackOptions<'_>, out: &Path) -> Result<BuildInfo, Error> {
    recipe.validate_shape()?;
    recipe.verify_signature()?;
    if recipe.plan.include.vision || recipe.plan.include.audio {
        return Err(Error::Package(
            "include.vision/include.audio require flarepack graph planning; this format-level \
             assembler carries supplied graphs and refuses flags it cannot honor"
                .into(),
        ));
    }
    let inputs = recipe.read_inputs(options.root)?;
    if inputs.checkpoint.is_empty() {
        return Err(Error::Package(
            "checkpoint is empty; a package needs a non-empty storage allocation".into(),
        ));
    }
    let stamp = recipe.recompute_kernel_stamp()?;
    if stamp != recipe.kernel_stamp {
        return Err(Error::Recipe(format!(
            "kernel_stamp {} does not match the pinned kernels ({}); the recipe and its list \
             disagree",
            recipe.kernel_stamp, stamp
        )));
    }

    let tool_mismatch = match (&recipe.tools.ember_sha256, &options.tool_sha256) {
        (pinned, Some(actual)) if pinned != actual => {
            if options.strict_tools {
                return Err(Error::Package(format!(
                    "tool mismatch: recipe pins {} but this binary is {}",
                    pinned, actual
                )));
            }
            true
        }
        _ => false,
    };

    let signing = SigningKey::from_bytes(&options.seed);
    let publisher_key = signing.verifying_key().to_bytes();
    let declared_key = recipe.public_key()?;
    if publisher_key != declared_key {
        return Err(Error::Recipe(format!(
            "seed derives public key {} but the recipe declares {}",
            hex::encode(publisher_key),
            hex::encode(declared_key)
        )));
    }
    let publisher_fingerprint = hex::encode(Sha256::digest(publisher_key));
    let package_id = package_id(recipe, &inputs)?;

    // --- payload geometry -------------------------------------------------
    let checkpoint_len = inputs.checkpoint.len() as u64;
    let mut cursor = align_up(checkpoint_len, 8);
    let mut assets = Vec::with_capacity(inputs.assets.len());
    for (name, bytes) in &inputs.assets {
        let offset = align_up(cursor, 8);
        cursor = offset + bytes.len() as u64;
        assets.push(AssetRecord {
            name: name.as_str(),
            offset,
            bytes: bytes.as_slice(),
            digest: Sha256::digest(bytes).into(),
        });
    }
    let resource_base = align_up(cursor, RESOURCE_ALIGN);

    let graph_file = format!("{}.bin", recipe.graph.name);
    // Resource order is part of the bytes, so it must not depend on the order
    // the recipe lists its kernels in: the package identity sorts them and the
    // content id sorts them, so the writer sorts them too.
    let mut kernel_order: Vec<usize> = (0..inputs.kernels.len()).collect();
    kernel_order.sort_by(|&a, &b| inputs.kernels[a].0.cmp(&inputs.kernels[b].0));
    let mut kernel_files = Vec::with_capacity(inputs.kernels.len());
    for &i in &kernel_order {
        let (name, _) = &inputs.kernels[i];
        kernel_files.push((name.clone(), format!("{name}.cubin")));
    }
    let mut resources: Vec<(&str, &[u8])> = Vec::with_capacity(1 + inputs.kernels.len());
    resources.push((graph_file.as_str(), inputs.graph.as_slice()));
    for (&i, (_, file)) in kernel_order.iter().zip(kernel_files.iter()) {
        resources.push((file.as_str(), inputs.kernels[i].1.as_slice()));
    }
    let (region, rows, files) = ember_export::pack_region_borrowed(
        &resources,
        resource_base,
        &package_id,
        &publisher_key,
        &recipe.publisher.namespace,
    );
    let payload_len = resource_base + region.len() as u64;

    // --- content id and signed bodies ------------------------------------
    let plan = plan_message(recipe);
    let capacities: [(&str, u64); 5] = [
        ("concurrency", recipe.plan.concurrency),
        ("max_context", recipe.plan.context),
        ("page_tokens", recipe.plan.page_size),
        ("prefill_chunk", recipe.plan.prefill_chunk),
        ("vocab", recipe.plan.vocab),
    ];
    let graph_ref = [(recipe.graph.name.as_str(), inputs.graph.as_slice())];
    let kernel_refs: Vec<(&str, &[u8])> = inputs
        .kernels
        .iter()
        .map(|(name, bytes)| (name.as_str(), bytes.as_slice()))
        .collect();
    let asset_refs: Vec<(&str, &[u8])> = inputs
        .assets
        .iter()
        .map(|(name, bytes)| (name.as_str(), bytes.as_slice()))
        .collect();
    let content_id = ember_core::content::content_id_borrowed(
        &plan,
        &graph_ref,
        &kernel_refs,
        &asset_refs,
        &capacities,
    );
    let content_identity = content_identity_message(content_id);
    let section2 = asset_rows(&assets);
    let section3 = external_message();
    let facts = facts_message(
        recipe,
        &plan,
        &assets,
        &content_identity,
        &section2,
        &section3,
    );
    let directory = directory_message(
        recipe,
        &inputs,
        &graph_file,
        &kernel_files,
        &files,
        &rows,
        checkpoint_len,
        &package_id,
    )?;

    let hash_a = package_id;
    let hash_b: [u8; 32] = Sha256::digest(publisher_key).into();
    let signatures = [
        sign_section(&signing, &hash_a, &hash_b, 1, &facts),
        sign_section(&signing, &hash_a, &hash_b, 2, &section2),
        sign_section(&signing, &hash_a, &hash_b, 3, &section3),
        sign_section(&signing, &hash_a, &hash_b, 4, &directory),
    ];
    let mut manifest = Vec::new();
    put_u64(&mut manifest, 1, MANIFEST_VERSION);
    put_bytes(&mut manifest, 2, &hash_a);
    put_bytes(&mut manifest, 3, &hash_b);
    for (i, (payload, signature)) in [&facts, &section2, &section3]
        .into_iter()
        .zip(signatures.iter().take(3))
        .enumerate()
    {
        let _ = i;
        put_msg(
            &mut manifest,
            4,
            &section_record(i as u64 + 1, payload, signature),
        );
    }
    put_msg(
        &mut manifest,
        5,
        &section_record(4, &directory, &signatures[3]),
    );

    let header = serde_json::json!({
        "__metadata__": {"format": "flare"},
        "flare.payload": {
            "dtype": "U8", "shape": [payload_len],
            "data_offsets": [0, payload_len],
        },
        "flare.metadata": {
            "dtype": "U8", "shape": [manifest.len()],
            "data_offsets": [payload_len, payload_len + manifest.len() as u64],
        },
    });
    let header = serde_json::to_vec(&header)?;

    if let Some(parent) = out.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let file = std::fs::File::create(out)?;
    let mut writer = std::io::BufWriter::with_capacity(256 * 1024, file);
    let mut hasher = Sha256::new();
    let mut written = 0u64;
    let mut write = |bytes: &[u8]| -> Result<(), Error> {
        hasher.update(bytes);
        writer.write_all(bytes)?;
        written += bytes.len() as u64;
        Ok(())
    };
    write(&(header.len() as u64).to_le_bytes())?;
    write(&header)?;
    // The payload is assembled in the same order the directory declares:
    // weights, assets, aligned resource region — streamed straight into the
    // output writer and hasher without allocating a second copy of the
    // checkpoint in RAM.
    let mut payload_pos = 0u64;
    write(&inputs.checkpoint)?;
    payload_pos += checkpoint_len;
    write_zero_pad(&mut write, &mut payload_pos, align_up(checkpoint_len, 8))?;
    for asset in &assets {
        write_zero_pad(&mut write, &mut payload_pos, asset.offset)?;
        write(asset.bytes)?;
        payload_pos += asset.bytes.len() as u64;
    }
    write_zero_pad(&mut write, &mut payload_pos, resource_base)?;
    write(&region)?;
    payload_pos += region.len() as u64;
    if payload_pos != payload_len {
        return Err(Error::Package(format!(
            "internal payload length {payload_pos} != declared {payload_len}"
        )));
    }
    write(&manifest)?;
    writer.flush()?;
    let file = writer.into_inner().map_err(|err| err.into_error())?;
    file.sync_all()?;
    drop(file);

    let info = BuildInfo {
        sha256: hex::encode(hasher.finalize()),
        bytes: written,
        package_id: hex::encode(package_id),
        content_id: hex::encode(content_id),
        payload_bytes: payload_len,
        manifest_bytes: manifest.len() as u64,
        publisher_fingerprint,
        tool_sha256: options.tool_sha256.clone(),
        tool_mismatch,
    };
    verify_written(out, &publisher_key, &info)?;
    Ok(info)
}

/// Rebuild into `out` and compare against the recipe's pin (or `expect`).
pub fn repro_check(
    recipe: &Recipe,
    options: &PackOptions<'_>,
    out: &Path,
    expect: Option<&str>,
) -> Result<ReproOutcome, Error> {
    if let (Some(pin), Some(requested)) = (&recipe.expected, expect) {
        if pin.package_sha256 != requested {
            return Err(Error::Package(format!(
                "--expect {requested} disagrees with the recipe's signed \
                 expected.package_sha256 {}; a signed pin cannot be overridden",
                pin.package_sha256
            )));
        }
    }
    let expected = recipe
        .expected
        .as_ref()
        .map(|e| e.package_sha256.clone())
        .or_else(|| expect.map(str::to_string))
        .ok_or_else(|| {
            Error::Package(
                "no expected package sha: pin one in the recipe's `expected` block or pass \
                 --expect"
                    .into(),
            )
        })?;
    if expected.len() != 64 || !expected.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(Error::Package(format!(
            "expected package sha {expected:?} is not 64 hex characters"
        )));
    }
    let built = build(recipe, options, out)?;
    if let Some(pin) = &recipe.expected {
        if pin.bytes != built.bytes {
            return Err(Error::Package(format!(
                "repro-check: recipe pins {} B but the rebuild is {} B",
                pin.bytes, built.bytes
            )));
        }
        if pin.content_id != built.content_id {
            return Err(Error::Package(format!(
                "repro-check: recipe pins content id {} but the rebuild declares {}",
                pin.content_id, built.content_id
            )));
        }
    }
    let matched = built.sha256 == expected;
    if !matched {
        return Err(Error::Package(format!(
            "repro-check FAILED: expected {expected}, rebuilt {}",
            built.sha256
        )));
    }
    Ok(ReproOutcome {
        built,
        expected_sha256: expected,
        matched,
    })
}

fn verify_written(out: &Path, publisher_key: &[u8; 32], info: &BuildInfo) -> Result<(), Error> {
    let mut pkg = Package::open(out)?;
    pkg.verify_serving(publisher_key)?;
    let content = pkg.verify_content(publisher_key)?;
    let declared = content
        .declared_hex()
        .ok_or_else(|| Error::Package("built package has no content id".into()))?;
    if declared != info.content_id {
        return Err(Error::Package(format!(
            "built content id {declared} != computed {}",
            info.content_id
        )));
    }
    Ok(())
}

#[derive(Debug, Clone)]
struct AssetRecord<'a> {
    name: &'a str,
    offset: u64,
    bytes: &'a [u8],
    digest: [u8; 32],
}

fn write_zero_pad(
    write: &mut impl FnMut(&[u8]) -> Result<(), Error>,
    cursor: &mut u64,
    target: u64,
) -> Result<(), Error> {
    const ZEROS: [u8; 4096] = [0u8; 4096];
    if target < *cursor {
        return Err(Error::Package(format!(
            "internal payload cursor {} moved past target {target}",
            *cursor
        )));
    }
    let mut remaining = target - *cursor;
    while remaining > 0 {
        let chunk = remaining.min(ZEROS.len() as u64) as usize;
        write(&ZEROS[..chunk])?;
        remaining -= chunk as u64;
    }
    *cursor = target;
    Ok(())
}

fn package_id(recipe: &Recipe, inputs: &crate::recipe::Inputs) -> Result<[u8; 32], Error> {
    let mut kernels: Vec<(&str, &str)> = recipe
        .kernels
        .iter()
        .map(|k| (k.name.as_str(), k.sha256.as_str()))
        .collect();
    kernels.sort_unstable();
    let mut assets = vec![
        ("chat_template", recipe.assets.chat_template.sha256.as_str()),
        ("tokenizer", recipe.assets.tokenizer.sha256.as_str()),
    ];
    if let Some(encoder) = &recipe.assets.deepseek_encoder {
        assets.push(("deepseek_encoder", encoder.sha256.as_str()));
    }
    assets.sort_unstable();
    let identity = serde_json::json!({
        "schema": "flare.repro.package-identity.v1",
        "name": recipe.name,
        "model": {
            "id": recipe.model.id,
            "commit": recipe.model.commit,
            "config_sha256": recipe.model.config.sha256,
            "config_bytes": recipe.model.config.bytes,
        },
        "checkpoint": {
            "sha256": recipe.checkpoint.sha256,
            "bytes": recipe.checkpoint.bytes,
            "actual_bytes": inputs.checkpoint.len() as u64,
        },
        "plan": recipe.plan,
        "kernel_stamp": recipe.kernel_stamp,
        "kernels": kernels,
        "graph": {
            "name": recipe.graph.name,
            "sha256": recipe.graph.sha256,
            "bytes": recipe.graph.bytes,
        },
        "assets": assets,
        "publisher_namespace": recipe.publisher.namespace,
        "pack_format": recipe.tools.pack_format,
    });
    let canonical = serde_json::to_vec(&canonical_value(identity))?;
    let mut hasher = Sha256::new();
    hasher.update(PACKAGE_DOMAIN);
    hasher.update(&canonical);
    Ok(hasher.finalize().into())
}

fn plan_message(recipe: &Recipe) -> Vec<u8> {
    let mut plan = Vec::new();
    put_u64(&mut plan, 1, PLAN_VERSION);
    put_u64(&mut plan, 2, recipe.plan.vocab);
    if !recipe.plan.geometry.is_empty() {
        let mut geometry = Vec::new();
        for value in &recipe.plan.geometry {
            put_varint(&mut geometry, *value);
        }
        // Field 4 carries the packed geometry tail in the reader; the scalar
        // fields are omitted because this assembler declares no tensor shape.
        let mut geom = Vec::new();
        put_bytes(&mut geom, 4, &geometry);
        put_msg(&mut plan, 4, &geom);
    }
    let mut f5 = Vec::new();
    put_u64(&mut f5, 1, recipe.plan.page_size);
    put_msg(&mut plan, 5, &f5);
    plan
}

fn facts_message(
    recipe: &Recipe,
    plan: &[u8],
    assets: &[AssetRecord<'_>],
    content_identity: &[u8],
    section2: &[u8],
    section3: &[u8],
) -> Vec<u8> {
    let mut info = Vec::new();
    put_u64(&mut info, 1, 1);
    for asset in assets {
        let mut record = Vec::new();
        put_str(&mut record, 1, asset.name);
        let mut span = Vec::new();
        put_u64(&mut span, 1, asset.offset);
        put_u64(&mut span, 2, asset.bytes.len() as u64);
        put_msg(&mut record, 2, &span);
        put_str(&mut record, 3, &hex::encode(asset.digest));
        put_msg(&mut info, 5, &record);
    }
    if !recipe.plan.stop_ids.is_empty() {
        let mut packed = Vec::new();
        for id in &recipe.plan.stop_ids {
            put_varint(&mut packed, *id);
        }
        let mut tokens = Vec::new();
        put_bytes(&mut tokens, 3, &packed);
        put_msg(&mut info, 8, &tokens);
    }
    let mut base = Vec::new();
    put_str(&mut base, 1, &recipe.model.id);
    if !recipe.model.commit.is_empty() {
        put_str(&mut base, 2, &recipe.model.commit);
    }
    put_msg(&mut base, 3, plan);
    put_u64(&mut base, 4, recipe.plan.context);
    put_u64(&mut base, 5, recipe.plan.prefill_chunk);
    put_u64(
        &mut base,
        6,
        recipe.plan.context.div_ceil(recipe.plan.page_size),
    );
    put_str(&mut base, 14, &plan_descriptor(recipe));
    put_msg(&mut info, 10, &base);

    let mut facts = Vec::new();
    put_msg(&mut facts, 1, &info);
    put_str(&mut facts, 2, &recipe.publisher.namespace);
    put_str(&mut facts, 3, &recipe.name);
    put_bytes(&mut facts, 4, &Sha256::digest(section2));
    put_bytes(&mut facts, 4, &Sha256::digest(section3));
    put_msg(&mut facts, 13, content_identity);
    facts
}

/// The complete flag set, in signed facts, so changing a flag changes bytes.
fn plan_descriptor(recipe: &Recipe) -> String {
    let image_sizes = recipe
        .plan
        .image_sizes
        .iter()
        .map(u64::to_string)
        .collect::<Vec<_>>()
        .join(",");
    format!(
        "repro;pack={};page={};ctx={};concurrency={};prefill={};vocab={};vision={};audio={};image_sizes={};graph={};kernels={}",
        recipe.tools.pack_format,
        recipe.plan.page_size,
        recipe.plan.context,
        recipe.plan.concurrency,
        recipe.plan.prefill_chunk,
        recipe.plan.vocab,
        recipe.plan.include.vision as u8,
        recipe.plan.include.audio as u8,
        image_sizes,
        recipe.graph.name,
        recipe.kernels.len(),
    )
}

fn content_identity_message(digest: [u8; 32]) -> Vec<u8> {
    let mut out = Vec::new();
    put_u64(&mut out, 1, 1);
    put_str(&mut out, 2, "sha256");
    put_bytes(&mut out, 3, &digest);
    for name in ember_core::content::SECTIONS {
        put_str(&mut out, 4, name);
    }
    out
}

fn asset_rows(assets: &[AssetRecord<'_>]) -> Vec<u8> {
    let mut section = Vec::new();
    for asset in assets {
        let mut row = Vec::new();
        put_u64(&mut row, 1, asset.offset);
        put_u64(&mut row, 2, asset.bytes.len() as u64);
        put_u64(&mut row, 3, asset.bytes.len() as u64);
        put_bytes(&mut row, 4, &asset.digest);
        put_msg(&mut section, 1, &row);
    }
    section
}

fn external_message() -> Vec<u8> {
    let mut external = Vec::new();
    put_u64(&mut external, 1, 0);
    let empty: [u8; 32] = Sha256::digest([]).into();
    put_bytes(&mut external, 2, &empty);
    external
}

#[allow(clippy::too_many_arguments)]
fn directory_message(
    recipe: &Recipe,
    inputs: &crate::recipe::Inputs,
    graph_file: &str,
    kernel_files: &[(String, String)],
    resource_files: &[(String, u64, u64)],
    rows: &[ember_core::manifest::Row],
    checkpoint_len: u64,
    package_id: &[u8; 32],
) -> Result<Vec<u8>, Error> {
    let mut bundle = Vec::new();
    put_bytes(&mut bundle, 1, b"\x0c\x00");

    let mut device = Vec::new();
    put_str(&mut device, 1, "device-000");
    put_u64(&mut device, 2, checkpoint_len);
    put_u64(&mut device, 3, checkpoint_len);
    put_str(&mut device, 4, "storage-0.bin");
    let mut extent = Vec::new();
    put_u64(&mut extent, 1, 0);
    put_u64(&mut extent, 2, checkpoint_len);
    put_msg(&mut device, 5, &extent);
    put_u64(&mut device, 7, WEIGHT_VA);
    put_msg(&mut bundle, 2, &device);

    for (name, cubin) in kernel_files {
        let mut module = Vec::new();
        put_str(&mut module, 1, name);
        put_str(&mut module, 2, cubin);
        put_msg(&mut bundle, 3, &module);
    }

    let graph = Graph::parse(&inputs.graph)
        .map_err(|e| Error::Package(format!("graph {}: {e}", recipe.graph.name)))?;
    let (nodes, edges, binds, meta) = graph.counts();
    let mut graph_row = Vec::new();
    put_str(&mut graph_row, 1, &recipe.graph.name);
    put_u64(&mut graph_row, 2, 0);
    put_str(&mut graph_row, 3, graph_file);
    put_u64(&mut graph_row, 4, (nodes + binds + meta) as u64);
    put_u64(&mut graph_row, 5, edges as u64);
    put_msg(&mut bundle, 5, &graph_row);

    // The format-4 execution block doubles as the scheduler layout; the rank
    // gate requires ABI 3 and content identity hashes its concurrency.
    let mut scheduler = Vec::new();
    put_u64(&mut scheduler, 1, EXECUTION_ABI);
    put_u64(&mut scheduler, 2, recipe.plan.concurrency);
    put_msg(&mut bundle, 7, &scheduler);

    // Bundle field 8: the CUDA context configuration. The reader requires it;
    // zero flags, the default cache mode and no limit overrides reproduce the
    // neutral context every producer writes.
    let mut context = Vec::new();
    put_u64(&mut context, 1, 0);
    put_u64(&mut context, 2, 0);
    put_msg(&mut bundle, 8, &context);

    let mut file = Vec::new();
    put_str(&mut file, 1, "storage-0.bin");
    let mut location = Vec::new();
    put_u64(&mut location, 1, 0);
    put_u64(&mut location, 2, checkpoint_len);
    put_msg(&mut file, 2, &location);
    put_msg(&mut bundle, 9, &file);
    for (name, offset, size) in resource_files {
        let mut file = Vec::new();
        put_str(&mut file, 1, name);
        let mut location = Vec::new();
        put_u64(&mut location, 1, *offset);
        put_u64(&mut location, 2, *size);
        put_msg(&mut file, 2, &location);
        put_msg(&mut bundle, 9, &file);
    }

    let mut directory = Vec::new();
    put_msg(&mut directory, 2, &bundle);
    let mut table3 = Vec::new();
    for row in rows {
        let mut record = Vec::new();
        put_u64(&mut record, 1, row.offset);
        put_u64(&mut record, 2, row.size);
        put_u64(&mut record, 3, row.plain);
        put_bytes(&mut record, 4, &row.sha256);
        put_msg(&mut table3, 1, &record);
    }
    put_msg(&mut directory, 3, &table3);
    let mut footer = Vec::new();
    put_u64(&mut footer, 1, checkpoint_len);
    let mut footer_hasher = Sha256::new();
    footer_hasher.update(b"flare.repro.footer.v1\0");
    footer_hasher.update(package_id);
    put_bytes(&mut footer, 2, &footer_hasher.finalize());
    put_u64(&mut footer, 3, 0);
    put_msg(&mut directory, 5, &footer);
    Ok(directory)
}

fn section_record(id: u64, payload: &[u8], signature: &[u8; 64]) -> Vec<u8> {
    let mut out = Vec::new();
    put_u64(&mut out, 1, id);
    put_bytes(&mut out, 2, payload);
    put_bytes(&mut out, 3, signature);
    out
}

fn sign_section(
    key: &SigningKey,
    hash_a: &[u8; 32],
    hash_b: &[u8; 32],
    id: u64,
    payload: &[u8],
) -> [u8; 64] {
    let mut message = Vec::with_capacity(payload.len() + 128);
    crypto::frame(&mut message, b"flare-package-signature-v4");
    crypto::frame(&mut message, &4u32.to_le_bytes());
    crypto::frame(&mut message, hash_a);
    crypto::frame(&mut message, hash_b);
    crypto::frame(&mut message, &(id as u32).to_le_bytes());
    crypto::frame(&mut message, payload);
    key.sign(&message).to_bytes()
}

fn align_up(value: u64, align: u64) -> u64 {
    debug_assert!(align.is_power_of_two());
    (value + align - 1) & !(align - 1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::recipe::SCHEMA;
    use ed25519_dalek::SigningKey;

    fn write(path: &Path, bytes: &[u8]) {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, bytes).unwrap();
    }

    fn sha(bytes: &[u8]) -> String {
        hex::encode(Sha256::digest(bytes))
    }

    fn pin(path: &str, bytes: &[u8]) -> crate::FilePin {
        crate::FilePin {
            path: path.into(),
            sha256: sha(bytes),
            bytes: bytes.len() as u64,
        }
    }

    fn named(name: &str, path: &str, bytes: &[u8]) -> crate::NamedFilePin {
        crate::NamedFilePin {
            name: name.into(),
            path: path.into(),
            sha256: sha(bytes),
            bytes: bytes.len() as u64,
        }
    }

    fn graph_bytes() -> Vec<u8> {
        let mut b = ember_export::GraphBuilder::new();
        let a = b.node(
            7,
            [1, 1, 1],
            [128, 1, 1],
            0,
            vec![1u64.to_le_bytes().to_vec()],
        );
        let c = b.node(9, [2, 1, 1], [128, 1, 1], 16, vec![]);
        b.edge(a, c);
        b.encode()
    }

    struct Fixture {
        dir: std::path::PathBuf,
        recipe: Recipe,
        seed: [u8; 32],
    }

    fn fixture() -> Fixture {
        let dir = std::env::temp_dir().join(format!(
            "ember-repro-build-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let seed = [11u8; 32];
        let pk = SigningKey::from_bytes(&seed).verifying_key().to_bytes();
        let config = br#"{"model_type":"repro-demo","vocab":1024}"#;
        let checkpoint = (0..4096u32)
            .flat_map(|i| (i % 251).to_le_bytes())
            .collect::<Vec<_>>();
        let graph = graph_bytes();
        let cubin = b"\x7fELFrepro-demo-kernel".repeat(64);
        let tokenizer = br#"{"model":{"type":"BPE","vocab":{}}}"#;
        let template = b"{{ messages }}";
        write(&dir.join("config.json"), config);
        write(&dir.join("checkpoint.bin"), &checkpoint);
        write(&dir.join("graph.bin"), &graph);
        write(&dir.join("kernels/demo.cubin"), &cubin);
        write(&dir.join("tokenizer.json"), tokenizer);
        write(&dir.join("chat_template.jinja"), template);
        let kernels = vec![named("demo_kernel", "kernels/demo.cubin", &cubin)];
        let mut recipe = Recipe {
            schema: SCHEMA.into(),
            name: "build-test".into(),
            created: "2026-10-29".into(),
            model: crate::Model {
                id: "repro/demo".into(),
                commit: "abc".into(),
                config: pin("config.json", config),
            },
            checkpoint: pin("checkpoint.bin", &checkpoint),
            plan: crate::PlanFlags {
                page_size: 16,
                context: 4096,
                concurrency: 4,
                prefill_chunk: 128,
                vocab: 1024,
                stop_ids: vec![1, 2],
                image_sizes: vec![256, 512],
                include: crate::IncludeFlags::default(),
                geometry: vec![4096, 4],
            },
            kernel_stamp: String::new(),
            kernels,
            graph: named("decode1", "graph.bin", &graph),
            assets: crate::Assets {
                tokenizer: pin("tokenizer.json", tokenizer),
                chat_template: pin("chat_template.jinja", template),
                deepseek_encoder: None,
            },
            publisher: crate::Publisher {
                name: "repro-test".into(),
                namespace: "repro-test".into(),
                public_key: hex::encode(pk),
                seed_ref: "repro-test".into(),
            },
            tools: crate::Tools {
                pack_format: crate::PACK_FORMAT,
                source_commit: "b".repeat(40),
                ember_version: "0.1.0".into(),
                ember_sha256: sha(b"binary"),
            },
            expected: None,
            signature: None,
        };
        recipe.kernel_stamp = recipe.recompute_kernel_stamp().unwrap();
        recipe.sign(&seed).unwrap();
        Fixture { dir, recipe, seed }
    }

    #[test]
    fn builds_and_verifies_a_signed_content_addressed_package() {
        let f = fixture();
        let info1 = build(
            &f.recipe,
            &PackOptions {
                root: &f.dir,
                seed: f.seed,
                tool_sha256: Some(sha(b"binary")),
                strict_tools: true,
            },
            &f.dir.join("a.safetensors"),
        )
        .unwrap();
        assert_eq!(
            info1.bytes,
            std::fs::metadata(f.dir.join("a.safetensors"))
                .unwrap()
                .len()
        );
        assert!(!info1.tool_mismatch);
        assert_eq!(info1.content_id.len(), 64);

        let info2 = build(
            &f.recipe,
            &PackOptions {
                root: &f.dir,
                seed: f.seed,
                tool_sha256: Some(sha(b"binary")),
                strict_tools: true,
            },
            &f.dir.join("b.safetensors"),
        )
        .unwrap();
        assert_eq!(info1.sha256, info2.sha256);
        assert_eq!(info1.package_id, info2.package_id);
        assert_eq!(info1.content_id, info2.content_id);

        let mut pkg = Package::open(f.dir.join("a.safetensors")).unwrap();
        assert_eq!(
            pkg.verify_signatures(&f.recipe.public_key().unwrap())
                .unwrap(),
            4
        );
        assert!(
            pkg.verify_content(&f.recipe.public_key().unwrap())
                .unwrap()
                .verified
        );
        std::fs::remove_dir_all(f.dir).unwrap();
    }

    #[test]
    fn repro_check_passes_on_pin_and_fails_on_a_different_pin() {
        let f = fixture();
        let out = f.dir.join("pkg.safetensors");
        let info = build(
            &f.recipe,
            &PackOptions {
                root: &f.dir,
                seed: f.seed,
                tool_sha256: None,
                strict_tools: false,
            },
            &out,
        )
        .unwrap();
        let outcome = repro_check(
            &f.recipe,
            &PackOptions {
                root: &f.dir,
                seed: f.seed,
                tool_sha256: None,
                strict_tools: false,
            },
            &f.dir.join("repro.safetensors"),
            Some(&info.sha256),
        )
        .unwrap();
        assert!(outcome.matched);
        assert_eq!(outcome.built.sha256, info.sha256);
        let err = repro_check(
            &f.recipe,
            &PackOptions {
                root: &f.dir,
                seed: f.seed,
                tool_sha256: None,
                strict_tools: false,
            },
            &f.dir.join("repro2.safetensors"),
            Some(&"0".repeat(64)),
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("repro-check FAILED"), "{err}");
        std::fs::remove_dir_all(f.dir).unwrap();
    }

    #[test]
    fn repro_check_cannot_override_a_signed_pin() {
        let f = fixture();
        let mut pinned = f.recipe.clone();
        pinned.expected = Some(crate::Expected {
            package_sha256: "a".repeat(64),
            bytes: 1,
            content_id: "b".repeat(64),
        });
        pinned.sign(&f.seed).unwrap();
        let err = repro_check(
            &pinned,
            &PackOptions {
                root: &f.dir,
                seed: f.seed,
                tool_sha256: None,
                strict_tools: false,
            },
            &f.dir.join("override.safetensors"),
            Some(&"c".repeat(64)),
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("disagrees"), "{err}");
        assert!(!f.dir.join("override.safetensors").exists());
        std::fs::remove_dir_all(f.dir).unwrap();
    }

    #[test]
    fn a_changed_flag_changes_the_package_id() {
        let f = fixture();
        let out = f.dir.join("one.safetensors");
        let one = build(
            &f.recipe,
            &PackOptions {
                root: &f.dir,
                seed: f.seed,
                tool_sha256: None,
                strict_tools: false,
            },
            &out,
        )
        .unwrap();
        let mut changed = f.recipe.clone();
        changed.plan.page_size = 32;
        changed.sign(&f.seed).unwrap();
        let two = build(
            &changed,
            &PackOptions {
                root: &f.dir,
                seed: f.seed,
                tool_sha256: None,
                strict_tools: false,
            },
            &f.dir.join("two.safetensors"),
        )
        .unwrap();
        assert_ne!(one.package_id, two.package_id);
        assert_ne!(one.sha256, two.sha256);
        std::fs::remove_dir_all(f.dir).unwrap();
    }

    #[test]
    fn include_flags_that_need_flarepack_planning_are_refused() {
        let f = fixture();
        let mut changed = f.recipe.clone();
        changed.plan.include.vision = true;
        changed.sign(&f.seed).unwrap();
        let err = build(
            &changed,
            &PackOptions {
                root: &f.dir,
                seed: f.seed,
                tool_sha256: None,
                strict_tools: false,
            },
            &f.dir.join("vision.safetensors"),
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("include.vision"), "{err}");
        std::fs::remove_dir_all(f.dir).unwrap();
    }

    #[test]
    fn a_changed_kernel_stamp_is_refused() {
        let f = fixture();
        let mut changed = f.recipe.clone();
        changed.kernel_stamp = "c".repeat(64);
        changed.sign(&f.seed).unwrap();
        let err = build(
            &changed,
            &PackOptions {
                root: &f.dir,
                seed: f.seed,
                tool_sha256: None,
                strict_tools: false,
            },
            &f.dir.join("bad.safetensors"),
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("kernel_stamp"), "{err}");
        std::fs::remove_dir_all(f.dir).unwrap();
    }

    #[test]
    fn kernel_order_does_not_change_package_bytes() {
        let f = fixture();
        let extra = b"\x7fELFsecond-kernel".repeat(32);
        write(&f.dir.join("kernels/second.cubin"), &extra);
        let mut with_two = f.recipe.clone();
        with_two
            .kernels
            .push(named("second_kernel", "kernels/second.cubin", &extra));
        with_two.kernel_stamp = with_two.recompute_kernel_stamp().unwrap();
        with_two.sign(&f.seed).unwrap();
        let one = build(
            &with_two,
            &PackOptions {
                root: &f.dir,
                seed: f.seed,
                tool_sha256: None,
                strict_tools: false,
            },
            &f.dir.join("order-a.safetensors"),
        )
        .unwrap();

        let mut reversed = with_two.clone();
        reversed.kernels.reverse();
        reversed.kernel_stamp = reversed.recompute_kernel_stamp().unwrap();
        reversed.sign(&f.seed).unwrap();
        let two = build(
            &reversed,
            &PackOptions {
                root: &f.dir,
                seed: f.seed,
                tool_sha256: None,
                strict_tools: false,
            },
            &f.dir.join("order-b.safetensors"),
        )
        .unwrap();
        assert_eq!(one.package_id, two.package_id);
        assert_eq!(one.sha256, two.sha256);
        std::fs::remove_dir_all(f.dir).unwrap();
    }

    #[test]
    fn tool_mismatch_is_recorded_or_refused() {
        let f = fixture();
        let opts = |strict| PackOptions {
            root: &f.dir,
            seed: f.seed,
            tool_sha256: Some(sha(b"other-binary")),
            strict_tools: strict,
        };
        let info = build(&f.recipe, &opts(false), &f.dir.join("loose.safetensors")).unwrap();
        assert!(info.tool_mismatch);
        let err = build(&f.recipe, &opts(true), &f.dir.join("strict.safetensors"))
            .unwrap_err()
            .to_string();
        assert!(err.contains("tool mismatch"), "{err}");
        std::fs::remove_dir_all(f.dir).unwrap();
    }
}
