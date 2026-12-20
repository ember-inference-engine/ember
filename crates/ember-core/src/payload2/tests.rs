//! Payload-2 unit tests: fixture builders shared by the subject files.
use super::*;
use crate::pb::{fields, put_bytes, put_msg, put_str, put_u64, Field, Val};

// ---------------------------------------------------------- pb builders

fn digest(seed: u8) -> [u8; 32] {
    [seed; 32]
}

fn signing_key() -> ed25519_dalek::SigningKey {
    ed25519_dalek::SigningKey::from_bytes(&[21u8; 32])
}

fn signer_fingerprint() -> [u8; 32] {
    sha256(&signing_key().verifying_key().to_bytes())
}

fn sign_body(
    package_id: &[u8; 32],
    signer: &[u8; 32],
    kind: u32,
    first: u32,
    second: u32,
    body: &[u8],
) -> Vec<u8> {
    use ed25519_dalek::Signer;
    signing_key()
        .sign(&crate::crypto::signature_message_v5(
            package_id, signer, kind, first, second, body,
        ))
        .to_bytes()
        .to_vec()
}

fn slice(id: &[u8], offset: u64, nbytes: u64) -> Vec<u8> {
    let mut out = Vec::new();
    put_bytes(&mut out, 1, id);
    put_u64(&mut out, 2, offset);
    put_u64(&mut out, 3, nbytes);
    out
}

fn payload_use_role(id: &[u8], offset: u64, nbytes: u64, role: u64) -> Vec<u8> {
    let mut out = Vec::new();
    put_msg(&mut out, 1, &slice(id, offset, nbytes));
    put_u64(&mut out, 2, role);
    out
}

fn descriptor(id: &[u8], nbytes: u64) -> Vec<u8> {
    let mut out = Vec::new();
    put_bytes(&mut out, 1, id);
    put_u64(&mut out, 2, nbytes);
    out
}

#[derive(Clone, Default)]
struct Opts {
    envelope_version: u32,
    body_version: u32,
    locations_version: u32,
    abi: u32,
    contract: u32,
    corrupt_chunk: bool,
    decoded_extra: u64,
    tuning: bool,
    producer_mismatch: bool,
    semantic_mismatch: bool,
    global_size_mismatch: bool,
    overflow_init: bool,
    omit_package_signature: bool,
    derivations: bool,
    relocation: bool,
    bad_alignment: bool,
    bad_arch: bool,
    /// Override `DeploymentBody.architecture` entries. `Some` writes these raw
    /// varints instead of the default SM 12.0 pair.
    architecture: Option<Vec<u64>>,
    /// Write `DeploymentBody.architecture` as unpacked repeated varints.
    architecture_unpacked: bool,
    /// `DeploymentBody.preparation` (field 10) with a `tensor_parallel`
    /// parameter of this `uint_value`; `None` omits the record.
    preparation_tp: Option<u64>,
    graph_nodes_zero: bool,
    graph_named_cubin: bool,
    module_cubin_graph: bool,
    duplicate_resource_id: bool,
    init_role: Option<u64>,
    asset_role: Option<u64>,
    exec_kind: Option<&'static str>,
    contract_kind: Option<u64>,
    /// `GraphContract.terminal_prefill_min_tokens` (field 10) on the graph.
    contract_min_tokens: Option<u64>,
    zero_descriptor: bool,
    eos: Option<Vec<u64>>,
    bad_image: bool,
    /// Write a valid DeepSeek row-major image profile and its placeholder
    /// so the engine settings accessor's image arm is exercised.
    deepseek_image: bool,
    /// ABI 6 `Execution.completion_token_capacity` (field 7). `Some(0)` is
    /// written explicitly; `None` omits the field.
    completion_capacity: Option<u64>,
    /// Write field 7 as length-delimited bytes instead of a varint.
    completion_capacity_malformed: bool,
    /// `completion_records`: dtype and shape; nbytes is derived.
    completion_records: Option<(&'static str, Vec<u64>)>,
    /// `completion_speculative_survival` shape (float32).
    completion_survival: Option<Vec<u64>>,
    /// `completion_logprobs` shape (int32).
    completion_logprobs: Option<Vec<u64>>,
    /// Weight payload size for the on-demand boot-timing bench. Zero keeps
    /// the 16-byte fixture every other test uses.
    weights_bytes: usize,
    /// Independent weight payloads (`weights.0..N-1`), one initializer each.
    /// `0`/`1` keeps the single-payload fixture every other test uses; a
    /// larger value is the many-payload shape the real export has, so a
    /// whole-payload hash phase can be exercised on several readers.
    weight_payloads: usize,
    /// Add the runtime-sized `kv-0-key` allocation and its
    /// `cache.0.main_k_cache` scheduler row, with no `cache.kv-*` alias.
    kv_plane: bool,
    /// Replace the executable payload descriptor id (and every signed
    /// use) with `[seed; 32]`. The stored bytes stay the same, so the
    /// mutant is only meaningful to a reader that trusts signed digests;
    /// it exists to prove a payload-digest flip changes the derived
    /// identity.
    resource_descriptor_seed: Option<u8>,
    /// Replace the weights/Engram payload descriptor id (and every signed
    /// use) with `[seed; 32]`, keeping the stored bytes unchanged. Proves
    /// a weight storage digest changes the derived v2 identity.
    weights_descriptor_seed: Option<u8>,
    /// Replace the graph executable's signed chunk digest.
    graph_chunk_seed: Option<u8>,
    /// Replace the kernel executable's signed chunk digest.
    kernel_chunk_seed: Option<u8>,
    /// Replace the asset's independently signed SHA-256.
    asset_sha_seed: Option<u8>,
    /// Override `ServingContract.page_tokens` (field 9).
    page_tokens: Option<u64>,
    /// Number of module resources that each cover a PARTIAL span of one
    /// shared payload descriptor. Real packages ship thousands of modules
    /// over a single `kernels` payload, so every span used to re-hash the
    /// whole payload; `0` (or `1`) keeps the one-module fixture every
    /// other test uses.
    shared_module_spans: usize,
    /// Optional decoded byte length per module in `shared_module_spans` mode.
    module_bytes: usize,
    /// Optional explicit per-payload byte lengths for skewed stored-payload
    /// scheduling tests.
    skewed_weight_sizes: Vec<usize>,
    /// Extra distinct graph resources (`graph-0..N-1`) packed in one shared
    /// graphs payload, for multi-graph read / parallel decode tests.
    extra_graphs: usize,
    /// Decoded byte length per extra graph when `extra_graphs > 0`.
    graph_bytes: usize,
    /// Optional byte length for the `"tokenizer"` asset (`0` keeps the tiny
    /// default JSON fixture).
    asset_bytes: usize,
    /// Optional encoded `flare.runtime.Context` message for `RankBody` field 3.
    rank_context: Option<Vec<u8>>,
}

impl Opts {
    fn good() -> Self {
        Opts {
            envelope_version: 2,
            body_version: 2,
            locations_version: 2,
            abi: 5,
            contract: 3,
            ..Default::default()
        }
    }
}

struct Fixture {
    bytes: Vec<u8>,
    plaintext: Vec<u8>,
    /// One decoded module cubin per module resource. The default fixture
    /// has a single module; the span fixture has one per shared span.
    module_plaintexts: Vec<Vec<u8>>,
    /// `(offset, stored length)` of every compressed frame in the shared
    /// `payloads.1` tensor. One entry for the default fixture.
    module_frames: Vec<(usize, usize)>,
}

fn fixture(opts: &Opts) -> Fixture {
    // Payload tensor layout: initializer bytes, compressed resource, asset.
    // Each extra weight payload gets a distinct first byte so its descriptor
    // id (and therefore its hash job) is unique, not a memo hit.
    let weight_payloads = if !opts.skewed_weight_sizes.is_empty() {
        opts.skewed_weight_sizes.len()
    } else {
        opts.weight_payloads.max(1)
    };
    let weights: Vec<Vec<u8>> = if !opts.skewed_weight_sizes.is_empty() {
        opts.skewed_weight_sizes
            .iter()
            .enumerate()
            .map(|(index, &size)| {
                let mut bytes = vec![0x5A; size.max(16)];
                bytes[0] = index as u8;
                bytes[1] = (index >> 8) as u8;
                bytes
            })
            .collect()
    } else if opts.weights_bytes == 0 {
        (0..weight_payloads)
            .map(|index| {
                let mut bytes = b"AAAABBBBCCCCDDDD".to_vec();
                if weight_payloads > 1 {
                    bytes[0] = index as u8;
                }
                bytes
            })
            .collect()
    } else {
        (0..weight_payloads)
            .map(|index| {
                let mut bytes = vec![0x5A; opts.weights_bytes];
                if weight_payloads > 1 {
                    bytes[0] = index as u8;
                }
                bytes
            })
            .collect()
    };
    let weights_ids: Vec<Vec<u8>> = opts.weights_descriptor_seed.map_or_else(
        || weights.iter().map(|bytes| sha256(bytes).to_vec()).collect(),
        |seed| {
            (0..weight_payloads)
                .map(|_| digest(seed).to_vec())
                .collect()
        },
    );
    let weights_id = weights_ids[0].clone();
    let plaintext = b"\x7fELFember-graph".to_vec();
    let compressed = zstd::encode_all(&plaintext[..], 1).unwrap();
    let chunk = sha256(&compressed);
    let asset = if opts.asset_bytes > 0 {
        let mut buf = vec![b' '; opts.asset_bytes];
        let mut x = 0x1234_5678_9abc_def0u64;
        for chunk in buf.chunks_exact_mut(8) {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let ascii = x.to_le_bytes().map(|b| b'a' + (b % 26));
            chunk.copy_from_slice(&ascii);
        }
        buf
    } else {
        b"{\"tokenizer\":true}".to_vec()
    };
    // A span fixture binds every module to one payload descriptor and
    // stores each compressed cubin as a partial slice of it.
    let sharing = opts.shared_module_spans > 1;
    let mut module_plaintexts: Vec<Vec<u8>> = Vec::new();
    let mut module_frames: Vec<(usize, usize)> = Vec::new();
    let mut shared_descriptor: Option<(Vec<u8>, u64)> = None;
    let mut graph_descriptor: Option<(Vec<u8>, u64)> = None;
    let mut shared_tensor: Option<Vec<u8>> = None;
    let mut extra_graph_descriptor: Option<(Vec<u8>, u64)> = None;
    let mut extra_graph_tensor: Option<Vec<u8>> = None;
    let mut extra_graph_entries: Vec<(String, u64)> = Vec::new();

    let mut payload = weights[0].clone();
    let resource_offset = payload.len() as u64;
    payload.extend_from_slice(&compressed);
    let asset_offset = payload.len() as u64;
    payload.extend_from_slice(&asset);

    // Payload descriptors identify the exact stored bytes by SHA-256. A
    // seeded id is an unsigned-metadata mutant used only by the derived
    // identity's signed-digest sensitivity test.
    let resource_id = opts
        .resource_descriptor_seed
        .map(digest)
        .unwrap_or_else(|| sha256(&compressed));
    let asset_id = sha256(&asset);

    // ---- rank body ------------------------------------------------
    // A nonzero `weights_bytes` is the budget bench: the weight tensor is
    // one initializer covering the whole allocation, so the loader (not
    // just the hasher) actually reads it.
    let bench_weights = opts.weights_bytes as u64;
    let bench = bench_weights != 0 || !opts.skewed_weight_sizes.is_empty();
    let weight_total = if !opts.skewed_weight_sizes.is_empty() {
        weights.iter().map(|w| w.len() as u64).sum::<u64>()
    } else if bench {
        bench_weights * weight_payloads as u64
    } else {
        16 * weight_payloads as u64
    };
    let mut allocations = Vec::new();
    // dst order on the wire deliberately reversed (8, 0, 4).
    let mut alloc = Vec::new();
    put_str(&mut alloc, 1, "device-0");
    put_u64(&mut alloc, 2, weight_total);
    put_u64(&mut alloc, 3, if opts.bad_alignment { 3 } else { 4096 });
    put_u64(&mut alloc, 4, 0x1000);
    if opts.relocation {
        let mut relocation = Vec::new();
        put_u64(&mut relocation, 1, 0);
        let mut target = Vec::new();
        put_str(&mut target, 1, "device-0");
        put_u64(&mut target, 2, 0);
        put_msg(&mut relocation, 2, &target);
        put_u64(&mut relocation, 3, 0);
        put_msg(&mut alloc, 7, &relocation);
    }
    allocations.push(alloc);
    let mut heap = Vec::new();
    put_str(&mut heap, 1, "continuations");
    put_u64(&mut heap, 2, 0); // nbytes == 0: a declared cache plane
    put_u64(&mut heap, 3, 4096);
    put_u64(&mut heap, 4, 0x2000);
    let mut sizing = Vec::new();
    put_u64(&mut sizing, 1, 0); // STATE_ROWS
    put_u64(&mut sizing, 2, 64);
    put_u64(&mut sizing, 3, 40); // maximum: a hint, NOT the mapping
    put_msg(&mut heap, 6, &sizing);
    allocations.push(heap);
    let mut plane = Vec::new();
    put_str(&mut plane, 1, "kv-0");
    put_u64(&mut plane, 2, 0);
    put_u64(&mut plane, 3, 4096);
    put_u64(&mut plane, 4, 0x3000);
    let mut sizing = Vec::new();
    put_u64(&mut sizing, 1, 1); // KV_PAGES
    put_u64(&mut sizing, 2, 32);
    put_u64(&mut sizing, 3, 100); // maximum, not the mapped size
    put_msg(&mut plane, 6, &sizing);
    allocations.push(plane);

    let mut initializers = Vec::new();
    if bench || weight_payloads > 1 {
        let mut dst = 0u64;
        for (index, id) in weights_ids.iter().enumerate() {
            let per_payload = if !opts.skewed_weight_sizes.is_empty() {
                weights[index].len() as u64
            } else if bench {
                bench_weights
            } else {
                4
            };
            let mut init = Vec::new();
            put_str(&mut init, 1, "device-0");
            put_u64(&mut init, 2, dst);
            put_msg(
                &mut init,
                3,
                &payload_use_role(id, 0, per_payload, opts.init_role.unwrap_or(1)),
            );
            initializers.push(init);
            dst += per_payload;
        }
    } else {
    for (index, (dst, offset)) in [(8u64, 12u64), (0, 0), (4, 4)].into_iter().enumerate() {
        let dst = if opts.overflow_init && index == 0 {
            u64::MAX
        } else {
            dst
        };
        let mut init = Vec::new();
        put_str(&mut init, 1, "device-0");
        put_u64(&mut init, 2, dst);
        put_msg(
            &mut init,
            3,
            &payload_use_role(&weights_id, offset, 4, opts.init_role.unwrap_or(1)),
        );
        initializers.push(init);
    }
    }

    let mut resources = Vec::new();
    let mut resource = Vec::new();
    put_u64(&mut resource, 1, 7);
    put_u64(&mut resource, 2, 1); // cubin
    put_msg(
        &mut resource,
        3,
        &slice(&resource_id, 0, compressed.len() as u64),
    );
    put_u64(
        &mut resource,
        4,
        plaintext.len() as u64 + opts.decoded_extra,
    );
    put_u64(&mut resource, 5, MAX_CHUNK as u64);
    let bad = if opts.corrupt_chunk {
        digest(9)
    } else {
        opts.kernel_chunk_seed.map(digest).unwrap_or(chunk)
    };
    put_bytes(&mut resource, 6, &bad);
    resources.push(resource);
    // A graph resource is a separate executable even when it shares the
    // stored slice, so the module's cubin and the graph's resource are
    // classified correctly.
    let mut graph_resource = Vec::new();
    put_u64(
        &mut graph_resource,
        1,
        if opts.duplicate_resource_id { 7 } else { 8 },
    );
    put_u64(&mut graph_resource, 2, 2); // graph
    put_msg(
        &mut graph_resource,
        3,
        &slice(&resource_id, 0, compressed.len() as u64),
    );
    put_u64(
        &mut graph_resource,
        4,
        plaintext.len() as u64 + opts.decoded_extra,
    );
    put_u64(&mut graph_resource, 5, MAX_CHUNK as u64);
    let graph_chunk = opts.graph_chunk_seed.map(digest).unwrap_or(chunk);
    put_bytes(&mut graph_resource, 6, &graph_chunk);
    resources.push(graph_resource);

    if sharing {
        // N module resources over ONE payload descriptor: the compressed
        // frames are concatenated into `payloads.1` and each resource
        // stores only its own frame, a partial span of the descriptor.
        // `verify_resource_stored` therefore consults the whole-payload
        // digest for every span; the package-wide memo must turn that
        // into a single hash however many modules read it.
        resources.clear();
        let n = opts.shared_module_spans;
        let mut frames = Vec::with_capacity(n);
        for index in 0..n {
            let plaintext_i = if opts.module_bytes > 0 {
                let mut buf = vec![0u8; opts.module_bytes];
                let mut x = (index as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                for chunk in buf.chunks_exact_mut(8) {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    chunk.copy_from_slice(&x.to_le_bytes());
                }
                // Mix repeated instruction-like motifs so zstd gets realistic ~2x compression.
                for pos in (0..buf.len()).step_by(32) {
                    if pos + 16 <= buf.len() {
                        buf[pos..pos + 16].copy_from_slice(b"\x7fELFcubin_inst__");
                    }
                }
                buf
            } else {
                format!("\x7fELFmodule-{index}").into_bytes()
            };
            frames.push(zstd::encode_all(&plaintext_i[..], 1).unwrap());
            module_plaintexts.push(plaintext_i);
        }
        let shared: Vec<u8> = frames.concat();
        let shared_id = sha256(&shared);
        let mut offset = 0u64;
        for (index, frame) in frames.iter().enumerate() {
            let mut span = Vec::new();
            put_u64(&mut span, 1, 7 + index as u64);
            put_u64(&mut span, 2, 1); // cubin
            put_msg(&mut span, 3, &slice(&shared_id, offset, frame.len() as u64));
            put_u64(&mut span, 4, module_plaintexts[index].len() as u64);
            put_u64(&mut span, 5, MAX_CHUNK as u64);
            put_bytes(&mut span, 6, &sha256(frame));
            resources.push(span);
            module_frames.push((offset as usize, frame.len()));
            offset += frame.len() as u64;
        }
        shared_descriptor = Some((shared_id.to_vec(), shared.len() as u64));
        shared_tensor = Some(shared);

        // The graph keeps its own payload so no module span aliases it.
        let graph_id = sha256(&compressed);
        let mut graph_resource = Vec::new();
        put_u64(&mut graph_resource, 1, 200);
        put_u64(&mut graph_resource, 2, 2); // graph
        put_msg(
            &mut graph_resource,
            3,
            &slice(&graph_id, 0, compressed.len() as u64),
        );
        put_u64(
            &mut graph_resource,
            4,
            plaintext.len() as u64 + opts.decoded_extra,
        );
        put_u64(&mut graph_resource, 5, MAX_CHUNK as u64);
        let graph_chunk = opts.graph_chunk_seed.map(digest).unwrap_or(chunk);
        put_bytes(&mut graph_resource, 6, &graph_chunk);
        resources.push(graph_resource);
        graph_descriptor = Some((graph_id.to_vec(), compressed.len() as u64));
    }

    if opts.extra_graphs > 0 {
        let gsize = opts.graph_bytes.max(64);
        let mut gframes = Vec::with_capacity(opts.extra_graphs);
        let mut gplains = Vec::with_capacity(opts.extra_graphs);
        for index in 0..opts.extra_graphs {
            let mut buf = vec![0u8; gsize];
            let mut x = (index as u64 + 17).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            for chunk in buf.chunks_exact_mut(8) {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                chunk.copy_from_slice(&x.to_le_bytes());
            }
            for pos in (0..buf.len()).step_by(32) {
                if pos + 16 <= buf.len() {
                    buf[pos..pos + 16].copy_from_slice(b"ember_graph_node");
                }
            }
            gframes.push(zstd::encode_all(&buf[..], 1).unwrap());
            gplains.push(buf);
        }
        let gblob: Vec<u8> = gframes.concat();
        let gblob_id = sha256(&gblob);
        let mut goff = 0u64;
        for (index, frame) in gframes.iter().enumerate() {
            let res_idx = resources.len() as u64;
            let mut res = Vec::new();
            put_u64(&mut res, 1, 10_000 + index as u64);
            put_u64(&mut res, 2, 2); // graph
            put_msg(&mut res, 3, &slice(&gblob_id, goff, frame.len() as u64));
            put_u64(&mut res, 4, gplains[index].len() as u64);
            put_u64(&mut res, 5, MAX_CHUNK as u64);
            put_bytes(&mut res, 6, &sha256(frame));
            resources.push(res);
            extra_graph_entries.push((format!("graph-{index}"), res_idx));
            goff += frame.len() as u64;
        }
        extra_graph_descriptor = Some((gblob_id.to_vec(), gblob.len() as u64));
        extra_graph_tensor = Some(gblob);
    }

    let global = |symbol: &str, nbytes: u64, offset: u64, carried: u64| {
        let mut out = Vec::new();
        put_str(&mut out, 1, symbol);
        put_u64(&mut out, 2, nbytes);
        put_msg(
            &mut out,
            3,
            &payload_use_role(&weights_id, offset, carried, 3),
        );
        out
    };
    let mut modules = Vec::new();
    for index in 0..if sharing {
        opts.shared_module_spans
    } else {
        1
    } {
        let mut module = Vec::new();
        let name = if index == 0 {
            "ember".to_string()
        } else {
            format!("ember-{index}")
        };
        put_str(&mut module, 1, &name);
        put_u64(
            &mut module,
            2,
            if opts.module_cubin_graph {
                1
            } else {
                index as u64
            },
        );
        if index == 0 {
            put_msg(&mut module, 3, &global("_$_str", 11, 0, 11));
            let ptr_nbytes = if opts.global_size_mismatch { 9 } else { 8 };
            put_msg(&mut module, 3, &global("_$_ptr", ptr_nbytes, 8, 8));
        }
        modules.push(module);
    }
    let mut function = Vec::new();
    put_str(&mut function, 1, "ember");
    put_str(&mut function, 2, "main_kernel");
    // A 440 B TMA-descriptor parameter is real; widths are uint64 on the
    // wire and must survive into the catalog.
    let mut params = Vec::new();
    for width in [8u64, 8, 440, 4] {
        crate::pb::put_varint(&mut params, width);
    }
    put_bytes(&mut function, 3, &params);
    let mut attribute = Vec::new();
    put_u64(&mut attribute, 1, 1);
    put_u64(&mut attribute, 2, 1024);
    put_msg(&mut function, 4, &attribute);

    let mut graph = Vec::new();
    put_str(&mut graph, 1, "decode");
    put_u64(&mut graph, 2, 1);
    let graph_resource_index = if sharing {
        opts.shared_module_spans as u64
    } else {
        1
    };
    put_u64(
        &mut graph,
        3,
        if opts.graph_named_cubin {
            0
        } else {
            graph_resource_index
        },
    );
    put_u64(&mut graph, 4, if opts.graph_nodes_zero { 0 } else { 3 });
    put_u64(&mut graph, 5, 2);

    // ---- execution -------------------------------------------------
    let mut execution = Vec::new();
    put_u64(&mut execution, 1, opts.abi as u64);
    put_u64(&mut execution, 2, 4);
    put_u64(&mut execution, 3, 4096);

    // `offset: None` omits Reference field 2 entirely, which is how a
    // producer encodes offset 0. That absence is what a `kv-*` selector
    // needs: writing an explicit zero turns it into a device reference.
    let buffer = |name: &str,
                  nbytes: u64,
                  dtype: &str,
                  shape: &[u64],
                  strides: &[u64],
                  alloc: Option<(&str, Option<u64>)>| {
        let mut out = Vec::new();
        put_str(&mut out, 1, name);
        put_u64(&mut out, 2, nbytes);
        put_str(&mut out, 3, dtype);
        let mut packed = Vec::new();
        for v in shape {
            crate::pb::put_varint(&mut packed, *v);
        }
        put_bytes(&mut out, 4, &packed);
        let mut packed = Vec::new();
        for v in strides {
            crate::pb::put_varint(&mut packed, *v);
        }
        put_bytes(&mut out, 5, &packed);
        if let Some((a, o)) = alloc {
            let mut reference = Vec::new();
            put_str(&mut reference, 1, a);
            if let Some(o) = o {
                put_u64(&mut reference, 2, o);
            }
            put_msg(&mut out, 6, &reference);
        }
        out
    };
    let frame = buffer(
        "frame_index",
        4,
        "int32",
        &[1],
        &[1],
        Some(("device-0", None)),
    );
    let tuned = buffer(
        "tuned0",
        4,
        "int32",
        &[1],
        &[1],
        Some(("device-0", Some(0))),
    );
    let status = buffer(
        "tune_status",
        4,
        "int32",
        &[1],
        &[1],
        Some(("device-0", Some(12))),
    );
    // The runtime sizes the continuation pool from this buffer, not from
    // Sizing and not from the contract's state_rows.
    let pool = buffer(
        "state_pool",
        64 * 5,
        "int8",
        &[64 * 5],
        &[1],
        Some(("continuations", Some(0))),
    );
    for b in [&frame, &tuned, &status, &pool] {
        put_msg(&mut execution, 4, b);
    }
    if opts.kv_plane {
        // The payload-2 shape of a flarepack KV row: the allocation is
        // runtime-sized (`nbytes == 0`, geometry in Sizing), the scheduler
        // row carries the pool capacity and a four-axis page shape, and
        // its reference has no offset field. No `cache.kv-*` alias row is
        // emitted; the selector must bind the plane.
        let mut plane = Vec::new();
        put_str(&mut plane, 1, "kv-0-key");
        put_u64(&mut plane, 2, 0);
        put_u64(&mut plane, 3, 4096);
        put_u64(&mut plane, 4, 0x4000);
        let mut sizing = Vec::new();
        put_u64(&mut sizing, 1, 1); // KV_PAGES
        put_u64(&mut sizing, 2, 128);
        put_u64(&mut sizing, 3, 32);
        put_msg(&mut plane, 6, &sizing);
        allocations.push(plane);
        put_msg(
            &mut execution,
            4,
            &buffer(
                "cache.0.main_k_cache",
                4096,
                "bfloat16",
                &[32, 128],
                &[128, 1],
                Some(("kv-0-key", None)),
            ),
        );
    }
    if let Some((dtype, shape)) = &opts.completion_records {
        let width = match *dtype {
            "int64" | "float64" => 8u64,
            _ => 4,
        };
        let nbytes = shape.iter().product::<u64>() * width;
        put_msg(
            &mut execution,
            4,
            &buffer("completion_records", nbytes, dtype, shape, &[1], None),
        );
    }
    if let Some(shape) = &opts.completion_survival {
        let nbytes = shape.iter().product::<u64>() * 4;
        put_msg(
            &mut execution,
            4,
            &buffer(
                "completion_speculative_survival",
                nbytes,
                "float32",
                shape,
                &[1],
                None,
            ),
        );
    }
    if let Some(shape) = &opts.completion_logprobs {
        let nbytes = shape.iter().product::<u64>() * 4;
        put_msg(
            &mut execution,
            4,
            &buffer("completion_logprobs", nbytes, "int32", shape, &[1], None),
        );
    }

    let mut serving = Vec::new();
    put_str(&mut serving, 1, "decode");
    put_str(&mut serving, 2, opts.exec_kind.unwrap_or("decode"));
    put_str(&mut serving, 3, "general");
    put_u64(&mut serving, 4, 1);
    put_u64(&mut serving, 5, 16);
    let mut binding = Vec::new();
    put_str(&mut binding, 1, "frame_index");
    put_u64(&mut binding, 2, 0);
    put_u64(&mut binding, 3, 4);
    put_msg(&mut serving, 6, &binding);
    if opts.tuning {
        let mut tuned_binding = Vec::new();
        put_str(&mut tuned_binding, 1, "tuned0");
        put_str(
            &mut tuned_binding,
            2,
            if opts.producer_mismatch {
                "tune-other"
            } else {
                "tune0"
            },
        );
        put_msg(&mut serving, 15, &tuned_binding);
    }
    put_msg(&mut execution, 5, &serving);

    let mut tune_graph = Vec::new();
    put_str(&mut tune_graph, 1, "tune0");
    put_bytes(&mut tune_graph, 2, b"tuned0");
    put_str(&mut tune_graph, 3, "tune_status");
    if opts.tuning {
        put_msg(&mut execution, 6, &tune_graph);
    }
    if opts.completion_capacity_malformed {
        put_bytes(&mut execution, 7, b"eight");
    } else if let Some(capacity) = opts.completion_capacity {
        put_u64(&mut execution, 7, capacity);
    }

    let mut rank = Vec::new();
    put_u64(&mut rank, 1, 0);
    put_str(&mut rank, 2, "dep-0");
    if let Some(ctx) = &opts.rank_context {
        put_msg(&mut rank, 3, ctx);
    }
    let mut reservation = Vec::new();
    put_u64(&mut reservation, 1, 0x1000);
    put_u64(&mut reservation, 2, weight_total + 0x10000);
    put_msg(&mut rank, 4, &reservation);
    for a in &allocations {
        put_msg(&mut rank, 5, a);
    }
    for i in &initializers {
        put_msg(&mut rank, 6, i);
    }
    for (id, bytes) in weights_ids.iter().zip(&weights) {
        put_msg(&mut rank, 7, &descriptor(id, bytes.len() as u64));
    }
    if let Some((id, size)) = &shared_descriptor {
        put_msg(&mut rank, 7, &descriptor(id, *size));
    }
    if let Some((id, size)) = &graph_descriptor {
        put_msg(&mut rank, 7, &descriptor(id, *size));
    }
    if let Some((id, size)) = &extra_graph_descriptor {
        put_msg(&mut rank, 7, &descriptor(id, *size));
    }
    for resource in &resources {
        put_msg(&mut rank, 8, resource);
    }
    for module in &modules {
        put_msg(&mut rank, 9, module);
    }
    put_msg(&mut rank, 10, &function);
    put_msg(&mut rank, 11, &graph);
    for (gname, res_idx) in &extra_graph_entries {
        let mut extra_g = Vec::new();
        put_str(&mut extra_g, 1, gname);
        put_u64(&mut extra_g, 2, 1);
        put_u64(&mut extra_g, 3, *res_idx);
        put_u64(&mut extra_g, 4, 3);
        put_u64(&mut extra_g, 5, 2);
        put_msg(&mut rank, 11, &extra_g);
    }
    if opts.tuning {
        // A tuning graph is itself an executable graph in the catalog.
        let mut tune_catalog = Vec::new();
        put_str(&mut tune_catalog, 1, "tune0");
        put_u64(&mut tune_catalog, 2, 0);
        put_u64(&mut tune_catalog, 3, 1);
        put_u64(&mut tune_catalog, 4, 1);
        put_msg(&mut rank, 11, &tune_catalog);
    }
    put_msg(&mut rank, 14, &execution);

    // ---- model contract (field 3 of ServingContract) ---------------
    let mut model_contract = Vec::new();
    put_u64(&mut model_contract, 1, opts.contract as u64);
    put_u64(&mut model_contract, 2, 262144);
    let page_tokens = opts.page_tokens.unwrap_or(128);
    let mut cache = Vec::new();
    put_u64(&mut cache, 1, page_tokens);
    put_msg(&mut model_contract, 5, &cache);
    let mut contract_graph = Vec::new();
    put_str(&mut contract_graph, 1, "decode");
    let mut contract_input = Vec::new();
    put_str(&mut contract_input, 1, "frame_index");
    put_u64(&mut contract_input, 2, 2);
    put_msg(&mut contract_graph, 2, &contract_input);
    put_u64(&mut contract_graph, 4, 1);
    put_u64(&mut contract_graph, 8, opts.contract_kind.unwrap_or(5));
    if let Some(minimum) = opts.contract_min_tokens {
        put_u64(&mut contract_graph, 10, minimum);
    }
    if opts.tuning && !opts.semantic_mismatch {
        let mut tuned_binding = Vec::new();
        put_str(&mut tuned_binding, 1, "tuned0");
        put_str(&mut tuned_binding, 2, "tune0");
        put_msg(&mut contract_graph, 9, &tuned_binding);
    }
    put_msg(&mut model_contract, 6, &contract_graph);

    let mut serving_contract = Vec::new();
    put_str(&mut serving_contract, 1, "test/model");
    put_str(&mut serving_contract, 2, "identity");
    put_msg(&mut serving_contract, 3, &model_contract);
    put_u64(&mut serving_contract, 5, 4096); // prefill_chunk_size
    put_u64(&mut serving_contract, 6, 8); // pages
    put_u64(&mut serving_contract, 7, 3); // state_rows
    put_u64(&mut serving_contract, 8, 1); // snapshots
    put_u64(&mut serving_contract, 9, page_tokens); // page_tokens

    // ---- deployment body -------------------------------------------
    let mut deployment = Vec::new();
    put_str(&mut deployment, 1, "dep-0");
    match &opts.architecture {
        Some(values) if opts.architecture_unpacked => {
            for value in values {
                put_u64(&mut deployment, 2, *value);
            }
        }
        Some(values) => {
            let mut packed = Vec::new();
            for value in values {
                crate::pb::put_varint(&mut packed, *value);
            }
            put_bytes(&mut deployment, 2, &packed);
        }
        None => put_bytes(
            &mut deployment,
            2,
            if opts.bad_arch { &[12] } else { &[12, 0] },
        ),
    }
    put_u64(&mut deployment, 3, 1);
    put_msg(&mut deployment, 4, &serving_contract);
    if let Some(tp) = opts.preparation_tp {
        let mut oneof = Vec::new();
        put_u64(&mut oneof, 3, tp);
        let mut parameter = Vec::new();
        put_str(&mut parameter, 1, "tensor_parallel");
        put_u64(&mut parameter, 2, 1);
        put_msg(&mut parameter, 3, &oneof);
        let mut preparation = Vec::new();
        put_u64(&mut preparation, 1, 1);
        put_msg(&mut preparation, 8, &parameter);
        put_msg(&mut deployment, 10, &preparation);
    }
    for (id, bytes) in weights_ids.iter().zip(&weights) {
        put_msg(
            &mut deployment,
            8,
            &descriptor(
                id,
                if opts.zero_descriptor {
                    0
                } else {
                    bytes.len() as u64
                },
            ),
        );
    }
    let mut rank_commitment = Vec::new();
    put_u64(&mut rank_commitment, 1, 0);
    put_bytes(&mut rank_commitment, 2, &sha256(&rank));
    put_msg(&mut deployment, 9, &rank_commitment);

    // ---- package body ----------------------------------------------
    let mut package = Vec::new();
    put_u64(&mut package, 1, opts.body_version as u64);
    put_bytes(&mut package, 2, &digest(4));
    put_str(&mut package, 3, "test/model");
    put_str(&mut package, 4, "gb10");
    let mut publisher = Vec::new();
    put_str(&mut publisher, 1, "tester");
    put_str(&mut publisher, 2, "https://huggingface.co/tester/model");
    put_msg(&mut package, 5, &publisher);
    let mut frontend = Vec::new();
    let mut tokenizer = Vec::new();
    put_str(&mut tokenizer, 2, "</s>");
    put_msg(&mut frontend, 1, &tokenizer);
    let mut eos = Vec::new();
    for id in opts.eos.clone().unwrap_or_else(|| vec![1, 2]) {
        crate::pb::put_varint(&mut eos, id);
    }
    put_bytes(&mut frontend, 3, &eos);
    if opts.bad_image {
        let mut qwen = Vec::new();
        put_u64(&mut qwen, 1, 0);
        put_u64(&mut qwen, 2, 1024);
        put_u64(&mut qwen, 3, 48);
        let mut image = Vec::new();
        put_msg(&mut image, 1, &qwen);
        put_msg(&mut frontend, 2, &image);
    }
    if opts.deepseek_image {
        let mut row_major = Vec::new();
        put_u64(&mut row_major, 1, 295_936);
        put_u64(&mut row_major, 2, 1024);
        let mut image = Vec::new();
        put_msg(&mut image, 7, &row_major);
        put_msg(&mut frontend, 2, &image);
        put_u64(&mut frontend, 6, 129_264);
    }
    put_msg(&mut package, 6, &frontend); // frontend settings
    put_msg(&mut package, 7, &Vec::new()); // sampling defaults
    for (id, bytes) in weights_ids.iter().zip(&weights) {
        put_msg(
            &mut package,
            8,
            &descriptor(
                id,
                if opts.zero_descriptor {
                    0
                } else {
                    bytes.len() as u64
                },
            ),
        );
    }
    if !sharing {
        put_msg(
            &mut package,
            8,
            &descriptor(&resource_id, compressed.len() as u64),
        );
    }
    if let Some((id, size)) = &shared_descriptor {
        put_msg(&mut package, 8, &descriptor(id, *size));
    }
    if let Some((id, size)) = &graph_descriptor {
        put_msg(&mut package, 8, &descriptor(id, *size));
    }
    if let Some((id, size)) = &extra_graph_descriptor {
        put_msg(&mut package, 8, &descriptor(id, *size));
    }
    put_msg(&mut package, 8, &descriptor(&asset_id, asset.len() as u64));
    let mut asset_msg = Vec::new();
    put_str(&mut asset_msg, 1, "tokenizer");
    put_msg(
        &mut asset_msg,
        2,
        &payload_use_role(
            &asset_id,
            0,
            asset.len() as u64,
            opts.asset_role.unwrap_or(6),
        ),
    );
    let asset_sha = opts
        .asset_sha_seed
        .map(digest)
        .unwrap_or_else(|| sha256(&asset));
    put_bytes(&mut asset_msg, 3, &asset_sha);
    put_msg(&mut package, 9, &asset_msg);
    let mut commitment = Vec::new();
    put_str(&mut commitment, 1, "dep-0");
    put_bytes(&mut commitment, 2, &sha256(&deployment));
    put_msg(&mut package, 10, &commitment);

    // ---- envelope ---------------------------------------------------
    let package_id = digest(4);
    let signer = signer_fingerprint();
    let mut envelope = Vec::new();
    put_u64(&mut envelope, 1, opts.envelope_version as u64);
    put_bytes(&mut envelope, 2, &package_id);
    put_bytes(&mut envelope, 3, &signer);
    put_msg(&mut envelope, 4, &package);
    if !opts.omit_package_signature {
        put_bytes(
            &mut envelope,
            5,
            &sign_body(&package_id, &signer, 1, 0, 0, &package),
        );
    }
    let mut signed_deployment = Vec::new();
    put_u64(&mut signed_deployment, 1, 0);
    put_msg(&mut signed_deployment, 2, &deployment);
    put_bytes(
        &mut signed_deployment,
        3,
        &sign_body(&package_id, &signer, 2, 0, 0, &deployment),
    );
    put_msg(&mut envelope, 6, &signed_deployment);
    let mut signed_rank = Vec::new();
    put_u64(&mut signed_rank, 1, 0);
    put_u64(&mut signed_rank, 2, 0);
    put_msg(&mut signed_rank, 3, &rank);
    put_bytes(
        &mut signed_rank,
        4,
        &sign_body(&package_id, &signer, 3, 0, 0, &rank),
    );
    put_msg(&mut envelope, 7, &signed_rank);

    // ---- locations --------------------------------------------------
    let mut locations = Vec::new();
    put_u64(&mut locations, 1, opts.locations_version as u64);
    let mut location_rows: Vec<(&[u8], String)> = weights_ids
        .iter()
        .enumerate()
        .map(|(index, id)| (id.as_slice(), format!("weights.{index}")))
        .collect();
    if !sharing {
        location_rows.push((&resource_id[..], "payloads.0".to_string()));
    } else {
        if let Some((id, _)) = &shared_descriptor {
            location_rows.push((id.as_slice(), "payloads.1".to_string()));
        }
        if let Some((id, _)) = &graph_descriptor {
            location_rows.push((id.as_slice(), "payloads.0".to_string()));
        }
    }
    if let Some((id, _)) = &extra_graph_descriptor {
        location_rows.push((id.as_slice(), "payloads.2".to_string()));
    }
    location_rows.push((&asset_id[..], "frontend.0".to_string()));
    for (id, tensor) in location_rows {
        let mut location = Vec::new();
        put_bytes(&mut location, 1, id);
        put_str(&mut location, 3, &tensor);
        put_msg(&mut locations, 2, &location);
    }

    let derivations_tensor = if opts.derivations {
        let mut set = Vec::new();
        put_u64(&mut set, 1, 1);
        Some(set)
    } else {
        None
    };
    let compressed_len = compressed.len();
    let mut payload_tensors: Vec<(String, Vec<u8>)> = weights
        .into_iter()
        .enumerate()
        .map(|(index, bytes)| (format!("weights.{index}"), bytes))
        .collect();
    if let Some(shared) = shared_tensor {
        payload_tensors.push(("payloads.0".into(), compressed));
        payload_tensors.push(("payloads.1".into(), shared));
    } else {
        payload_tensors.push((
            "payloads.0".into(),
            payload[resource_offset as usize..asset_offset as usize].to_vec(),
        ));
    }
    if let Some(extra) = extra_graph_tensor {
        payload_tensors.push(("payloads.2".into(), extra));
    }
    payload_tensors.push(("frontend.0".into(), asset));
    let plaintext = if sharing {
        module_plaintexts[0].clone()
    } else {
        plaintext
    };
    let module_plaintexts = if sharing {
        module_plaintexts
    } else {
        vec![plaintext.clone()]
    };
    let module_frames = if sharing {
        module_frames
    } else {
        vec![(0, compressed_len)]
    };
    Fixture {
        bytes: build_container(
            &envelope,
            &locations,
            derivations_tensor.as_deref(),
            &payload_tensors,
        ),
        plaintext,
        module_plaintexts,
        module_frames,
    }
}

fn write(bytes: &[u8]) -> (PathBuf, PathBuf) {
    let n = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
    let dir =
        std::env::temp_dir().join(format!("ember-payload2-test-{}-{}", std::process::id(), n));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("model.safetensors");
    std::fs::write(&path, bytes).unwrap();
    (dir, path)
}

fn open(opts: &Opts) -> Result<(PathBuf, crate::Package)> {
    let fixture = fixture(opts);
    let (dir, path) = write(&fixture.bytes);
    let pkg = crate::Package::open(&path)?;
    Ok((dir, pkg))
}

fn error(opts: &Opts) -> Error {
    match open(opts) {
        Ok(_) => panic!("fixture opened but should have been refused"),
        Err(e) => e,
    }
}

fn authenticate(pkg: &mut crate::Package) {
    pkg.authenticate_payload2(&signing_key().verifying_key().to_bytes())
        .unwrap();
}

fn auth_error(opts: &Opts) -> Error {
    match open(opts) {
        Ok((_dir, mut pkg)) => pkg
            .verify_serving(&signing_key().verifying_key().to_bytes())
            .unwrap_err(),
        Err(error) => error,
    }
}

/// The real `flare.manifest` tensor from the exported Gemma 4 E2B ABI5
/// package. Only metadata is committed: the 9.3 GB payload is not.
fn exported_manifest() -> Vec<u8> {
    std::fs::read(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../fixtures/abi5-gemma4-e2b-manifest.bin"
    ))
    .expect("exported ABI5 manifest fixture")
}

/// The development publisher's public key recorded with the export; its
/// SHA-256 is the envelope signer (`c9600033…`).
const EXPORTED_PUBLISHER: [u8; 32] = [
    44, 16, 154, 93, 147, 47, 30, 246, 252, 202, 132, 158, 234, 196, 174, 68, 85, 159, 59, 57,
    155, 40, 119, 114, 243, 162, 38, 14, 157, 39, 137, 19,
];

/// Flip one byte of a tensor in a package already on disk. Used to prove
/// the fast path does not hash weights at admission and that the deferred
/// pass does catch a later change.
fn flip_tensor_byte(path: &Path, tensor: &str, index: u64) {
    let mut file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
        .unwrap();
    let old_mtime = file.metadata().unwrap().modified().unwrap();
    let layout = container::read_header(&mut file).unwrap();
    let (offset, len) = layout.tensor_abs(tensor).unwrap();
    assert!(index < len, "byte {index} outside {tensor} ({len} B)");
    file.seek(SeekFrom::Start(offset + index)).unwrap();
    let mut byte = [0u8; 1];
    file.read_exact(&mut byte).unwrap();
    byte[0] ^= 0xFF;
    file.seek(SeekFrom::Start(offset + index)).unwrap();
    file.write_all(&byte).unwrap();
    // A same-size edit must invalidate a cached stamp even on a filesystem
    // where both writes land in one timestamp tick.
    file.set_modified(old_mtime + Duration::from_secs(4)).unwrap();
    file.sync_all().unwrap();
}

fn assert_poisoned(status: VerificationStatus) -> String {
    match status {
        VerificationStatus::Poisoned { error } => error,
        other => panic!("expected a poisoned world, got {other:?}"),
    }
}

fn preflight_error(opts: &Opts) -> Error {
    let (_dir, mut pkg) = open(opts).unwrap();
    authenticate(&mut pkg);
    pkg.metadata().unwrap().preflight().unwrap_err()
}

const AUTH_FIXTURE_KEY: &str =
    "ea4a6c63e29c520abef5507b132ec5f9954776aebebe7b92421eea691446d22c";

fn authenticity_key() -> [u8; 32] {
    let bytes = hex::decode(AUTH_FIXTURE_KEY).unwrap();
    let mut out = [0u8; 32];
    out.copy_from_slice(&bytes);
    out
}

fn fixture_package(name: &str) -> Vec<u8> {
    std::fs::read(format!(
        "{}/../../fixtures/abi5-payload2-{name}.safetensors",
        env!("CARGO_MANIFEST_DIR")
    ))
    .unwrap_or_else(|error| panic!("fixture {name}: {error}"))
}

fn open_fixture_package(name: &str) -> (PathBuf, crate::Package) {
    let bytes = fixture_package(name);
    let (dir, path) = write(&bytes);
    let pkg = crate::Package::open(&path).expect("fixture parses");
    (dir, pkg)
}

fn fixture_error(name: &str) -> Error {
    let bytes = fixture_package(name);
    let (_dir, path) = write(&bytes);
    match crate::Package::open(&path) {
        Ok(pkg) => pkg.authenticate_payload2(&authenticity_key()).unwrap_err(),
        Err(error) => error,
    }
}

/// Read every tensor out of a packed package. The tests rebuild a mutant
/// from these bytes with `build_container`, never touching the fixture.
fn tensors(bytes: &[u8]) -> Vec<(String, Vec<u8>)> {
    let mut cursor = std::io::Cursor::new(bytes);
    let layout = container::read_header(&mut cursor).unwrap();
    let mut out = Vec::new();
    for name in layout.header.tensors.keys() {
        let (offset, len) = layout.tensor_abs(name).unwrap();
        cursor.seek(SeekFrom::Start(offset)).unwrap();
        let mut data = vec![0u8; len as usize];
        cursor.read_exact(&mut data).unwrap();
        out.push((name.clone(), data));
    }
    out
}

/// Rebuild a package from tensors, keeping manifest/locations/derivations
/// in the positions `build_container` expects.
fn repack(mut tensors: Vec<(String, Vec<u8>)>) -> Vec<u8> {
    let take = |tensors: &mut Vec<(String, Vec<u8>)>, name: &str| {
        tensors
            .iter()
            .position(|(key, _)| key == name)
            .map(|index| tensors.remove(index).1)
    };
    let manifest = take(&mut tensors, MANIFEST).expect("manifest tensor");
    let locations = take(&mut tensors, LOCATIONS).expect("locations tensor");
    let derivations = take(&mut tensors, DERIVATIONS);
    build_container(&manifest, &locations, derivations.as_deref(), &tensors)
}

fn mutate_tensor(
    mut tensors: Vec<(String, Vec<u8>)>,
    name: &str,
    mutate: impl FnOnce(&mut Vec<u8>),
) -> Vec<u8> {
    let (_, data) = tensors
        .iter_mut()
        .find(|(key, _)| key == name)
        .unwrap_or_else(|| panic!("no tensor {name}"));
    mutate(data);
    repack(tensors)
}

fn authenticate_bytes(bytes: &[u8]) -> (PathBuf, crate::Package, Result<usize>) {
    let (dir, path) = write(bytes);
    let pkg = crate::Package::open(&path).expect("mutant parses");
    let result = pkg.authenticate_payload2(&authenticity_key());
    (dir, pkg, result)
}

/// The authentic content-id fixture's declared digest (and the control's
/// recomputed digest: adding a declaration does not change the content).
const AUTH_CONTENT_ID: &str =
    "e61c7577ca0e6e14082d299dde3b95942a57b46d8a56a2c2c5e221f0552d5be1";

fn authenticity_signing_key() -> ed25519_dalek::SigningKey {
    ed25519_dalek::SigningKey::from_bytes(&[7u8; 32])
}

fn sign_authentic(package_id: &[u8; 32], signer: &[u8; 32], body: &[u8]) -> Vec<u8> {
    use ed25519_dalek::Signer;
    authenticity_signing_key()
        .sign(&crate::crypto::signature_message_v5(
            package_id, signer, 1, 0, 0, body,
        ))
        .to_bytes()
        .to_vec()
}

fn put_raw_field(out: &mut Vec<u8>, field: &Field<'_>) {
    crate::pb::put_tag(out, field.num, field.wire);
    match field.value {
        Val::Varint(v) => crate::pb::put_varint(out, v),
        Val::Fixed64(v) => out.extend_from_slice(&v.to_le_bytes()),
        Val::Fixed32(v) => out.extend_from_slice(&v.to_le_bytes()),
        Val::Bytes(b) => {
            crate::pb::put_varint(out, b.len() as u64);
            out.extend_from_slice(b);
        }
    }
}

fn replace_message(raw: &[u8], number: u32, value: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    for field in fields(raw).unwrap() {
        if field.num == number {
            put_bytes(&mut out, number, value);
        } else {
            put_raw_field(&mut out, &field);
        }
    }
    out
}

fn content_declaration(
    version: u64,
    algorithm: &str,
    digest: &[u8],
    sections: &[&str],
) -> Vec<u8> {
    let mut out = Vec::new();
    put_u64(&mut out, 1, version);
    put_str(&mut out, 2, algorithm);
    put_bytes(&mut out, 3, digest);
    for section in sections {
        put_str(&mut out, 4, section);
    }
    out
}

/// Rewrite the authentic control's signed package body and re-sign it with
/// the fixture seed. `edit` receives the publisher metadata message.
fn declaration_mutant(edit: impl FnOnce(&mut Vec<u8>, &[u8; 32]), resign: bool) -> Vec<u8> {
    let tensors = tensors(&fixture_package("control"));
    let manifest = tensors
        .iter()
        .find(|(name, _)| name == MANIFEST)
        .unwrap()
        .1
        .clone();
    let envelope = Msg::new(&manifest);
    let package = envelope.bytes(4).unwrap().unwrap().to_vec();
    let package_id: [u8; 32] = envelope.bytes(2).unwrap().unwrap().try_into().unwrap();
    let signer: [u8; 32] = envelope.bytes(3).unwrap().unwrap().try_into().unwrap();
    let mut publisher = fields(&package)
        .unwrap()
        .into_iter()
        .find(|field| field.num == 5)
        .unwrap()
        .as_bytes()
        .unwrap()
        .to_vec();
    let digest: [u8; 32] = hex::decode(AUTH_CONTENT_ID).unwrap().try_into().unwrap();
    edit(&mut publisher, &digest);
    let package = replace_message(&package, 5, &publisher);
    let signature = sign_authentic(&package_id, &signer, &package);
    let manifest = replace_message(&manifest, 4, &package);
    let manifest = if resign {
        replace_message(&manifest, 5, &signature)
    } else {
        manifest
    };
    repack(
        tensors
            .into_iter()
            .map(|(name, data)| {
                if name == MANIFEST {
                    (name, manifest.clone())
                } else {
                    (name, data)
                }
            })
            .collect(),
    )
}

/// Rebuild a package with its publisher metadata edited by `edit`, and
/// re-sign the package body with the fixture seed.
fn resign_publisher(bytes: &[u8], edit: impl FnOnce(&mut Vec<u8>)) -> Vec<u8> {
    resign_publisher_with(bytes, edit, sign_authentic)
}

type SignFn = fn(&[u8; 32], &[u8; 32], &[u8]) -> Vec<u8>;

fn resign_publisher_with(
    bytes: &[u8],
    edit: impl FnOnce(&mut Vec<u8>),
    sign: SignFn,
) -> Vec<u8> {
    let tensors = tensors(bytes);
    let manifest = tensors
        .iter()
        .find(|(name, _)| name == MANIFEST)
        .unwrap()
        .1
        .clone();
    let envelope = Msg::new(&manifest);
    let package = envelope.bytes(4).unwrap().unwrap().to_vec();
    let package_id: [u8; 32] = envelope.bytes(2).unwrap().unwrap().try_into().unwrap();
    let signer: [u8; 32] = envelope.bytes(3).unwrap().unwrap().try_into().unwrap();
    let mut publisher = fields(&package)
        .unwrap()
        .into_iter()
        .find(|field| field.num == 5)
        .unwrap()
        .as_bytes()
        .unwrap()
        .to_vec();
    edit(&mut publisher);
    let package = replace_message(&package, 5, &publisher);
    let signature = sign(&package_id, &signer, &package);
    let manifest = replace_message(&manifest, 4, &package);
    let manifest = replace_message(&manifest, 5, &signature);
    repack(
        tensors
            .into_iter()
            .map(|(name, data)| {
                if name == MANIFEST {
                    (name, manifest.clone())
                } else {
                    (name, data)
                }
            })
            .collect(),
    )
}

/// Encode a parsed declaration back to its `PublisherMetadata.f14` message.
fn encode_declaration(declaration: &crate::ContentIdentity) -> Vec<u8> {
    let mut out = Vec::new();
    put_u64(&mut out, 1, declaration.version);
    put_str(&mut out, 2, &declaration.algorithm);
    put_bytes(&mut out, 3, &declaration.digest);
    for section in &declaration.sections {
        put_str(&mut out, 4, section);
    }
    for item in &declaration.items {
        put_bytes(&mut out, 5, &item.encode());
    }
    out
}

/// Sign a package body with the builder fixture's own key.
fn sign_builder(package_id: &[u8; 32], signer: &[u8; 32], body: &[u8]) -> Vec<u8> {
    use ed25519_dalek::Signer;
    signing_key()
        .sign(&crate::crypto::signature_message_v5(
            package_id, signer, 1, 0, 0, body,
        ))
        .to_bytes()
        .to_vec()
}

fn builder_publisher_key() -> [u8; 32] {
    signing_key().verifying_key().to_bytes()
}

/// Add a v2.1 declaration to an undeclared builder fixture. The digest and
/// table are composed by this reader from the package's own bytes, then
/// signed into field 14 with the builder fixture's key.
fn declare_v21(bytes: &[u8]) -> Vec<u8> {
    let (dir, path) = write(bytes);
    let pkg = crate::Package::open(&path).expect("base fixture parses");
    let p2 = pkg.payload2_shared().expect("payload-2");
    let mut sources = p2.new_sources().unwrap();
    let (digest, items) = p2
        .content_id_v21_over_sources(&mut sources, None)
        .expect("compose the v2.1 table");
    drop(sources);
    let mut items = items;
    crate::content::sort_identity_items(&mut items);
    let declaration = crate::ContentIdentity {
        version: crate::content::VERSION_V21,
        algorithm: crate::content::ALGORITHM.to_string(),
        digest,
        sections: crate::content::SECTIONS_V2
            .iter()
            .map(|name| (*name).to_string())
            .collect(),
        items,
        raw: Vec::new(),
    };
    let raw = encode_declaration(&declaration);
    let out = resign_publisher_with(
        bytes,
        |publisher| {
            // The base fixture carries no declaration: append field 14.
            put_bytes(publisher, 14, &raw);
        },
        sign_builder,
    );
    std::fs::remove_dir_all(dir).ok();
    out
}

/// A direct v2.1 composition that does not call `stream_named_section`:
/// duplicate storage/asset names are grouped and framed with their slice
/// length, exactly as the producer's `emit_digest_section` does. This is
/// the oracle for the duplicate-name framing test.
fn reference_v21_digest(p2: &Payload2) -> Result<[u8; 32]> {
    let mut sources = Sources::new(&p2.primary)?;
    let plan = crate::content::canonical_plan_bytes(&p2.contract_raw)?;
    let mut ranks: Vec<(String, Vec<u8>)> = Vec::new();
    for view in &p2.rank_views {
        let body = &view.body;
        let mut graphs = Vec::new();
        for graph in &body.graphs {
            let resource = body.resources.get(graph.resource as usize).ok_or_else(|| {
                Error::Manifest(format!("missing graph resource {}", graph.resource))
            })?;
            graphs.push((
                graph.name.clone(),
                sources.decompress_resource(resource, &view.descriptors, &p2.locations)?,
            ));
        }
        let mut kernels = Vec::new();
        for module in &body.modules {
            let resource = body.resources.get(module.cubin as usize).ok_or_else(|| {
                Error::Manifest(format!("missing kernel resource {}", module.cubin))
            })?;
            kernels.push((
                module.name.clone(),
                sources.decompress_resource(resource, &view.descriptors, &p2.locations)?,
            ));
        }
        let mut storage: Vec<(String, u64, [u8; 32])> = Vec::new();
        for step in &view.steps {
            let MaterializeOp::Slice(source) = &step.op else {
                continue;
            };
            let mut bytes = Vec::new();
            sources.copy_slice_into(
                &source.slice,
                &view.descriptors,
                &p2.locations,
                &mut bytes,
            )?;
            storage.push((step.file.clone(), source.slice.nbytes, sha256(&bytes)));
        }
        storage.sort_by(|a, b| {
            a.0.as_bytes()
                .cmp(b.0.as_bytes())
                .then_with(|| a.2.cmp(&b.2))
        });
        let rank_items = vec![
            ("body".to_string(), view.body_sha256.to_vec()),
            (
                "deployment".to_string(),
                view.deployment_id.as_bytes().to_vec(),
            ),
            ("id".to_string(), (view.rank as u64).to_le_bytes().to_vec()),
            (
                "world".to_string(),
                (p2.rank_views.len() as u64).to_le_bytes().to_vec(),
            ),
        ];
        let mut stream = crate::content::ContentIdStream::new_rank_v21();
        stream.put_items("rank", rank_items);
        stream.put_items("graphs", graphs);
        stream.put_items("kernels", kernels);
        stream.begin_section("storage", storage.len());
        for (name, len, digest) in &storage {
            stream.begin_item(name, *len);
            stream.update(digest);
        }
        ranks.push((format!("rank-{:08}", view.rank), stream.finish().to_vec()));
    }
    let mut assets: Vec<(String, u64, [u8; 32])> = Vec::new();
    for asset in &p2.asset_plans {
        let mut bytes = Vec::new();
        sources.copy_slice_into(
            &asset.source.slice,
            &p2.descriptors,
            &p2.locations,
            &mut bytes,
        )?;
        assets.push((
            asset.name.clone(),
            asset.source.slice.nbytes,
            sha256(&bytes),
        ));
    }
    assets.sort_by(|a, b| {
        a.0.as_bytes()
            .cmp(b.0.as_bytes())
            .then_with(|| a.2.cmp(&b.2))
    });
    let capacities = p2.content_capacities();
    let mut stream = crate::content::ContentIdStream::new_v21();
    stream.put_items("plan", vec![("plan".to_string(), plan)]);
    stream.put_items("ranks", ranks);
    stream.begin_section("assets", assets.len());
    for (name, len, digest) in &assets {
        stream.begin_item(name, *len);
        stream.update(digest);
    }
    stream.put_capacities(&capacities);
    Ok(stream.finish())
}

/// Rewrite the committed v2.1 fixture's declaration and re-sign it.
fn v21_declaration_mutant(edit: impl FnOnce(&mut crate::ContentIdentity)) -> Vec<u8> {
    let bytes = fixture_package("content-id-v21");
    resign_publisher(&bytes, |publisher| {
        let raw = fields(publisher)
            .unwrap()
            .into_iter()
            .find(|field| field.num == 14)
            .expect("v2.1 fixture carries field 14")
            .as_bytes()
            .unwrap()
            .to_vec();
        let mut declaration = crate::ContentIdentity::parse(&raw).unwrap();
        edit(&mut declaration);
        let updated = encode_declaration(&declaration);
        let encoded = replace_message(publisher, 14, &updated);
        *publisher = encoded;
    })
}

const AUTH_CONTENT_ID_V21: &str =
    "1ba8ad1a5e017d425f82dd5f37faf8877847b8c9d0974bcecaba6f11dabd12cf";

const AUTH_CONTENT_ID_V2: &str =
    "0d7f70959907df754c89f7fe78557264d303838e523bd2ef83d94c1489912891";

fn fixture_file(name: &str) -> Vec<u8> {
    std::fs::read(format!(
        "{}/../../fixtures/{name}",
        env!("CARGO_MANIFEST_DIR")
    ))
        .unwrap_or_else(|error| panic!("fixture {name}: {error}"))
}

fn write_fixture_file(name: &str) -> (PathBuf, crate::Package) {
    let (dir, path) = write(&fixture_file(name));
    let pkg = crate::Package::open(&path).expect("fixture parses");
    (dir, pkg)
}

/// The digest computation this module used before authentication went
/// streaming: materialize every section item in memory, then call the
/// vector-shaped `crate::content` functions. The streaming path must
/// reproduce these digests bit for bit.
fn in_memory_content_id(p2: &Payload2) -> Result<[u8; 32]> {
    let mut sources = Sources::new(&p2.primary)?;
    let plan = crate::content::canonical_plan_bytes(&p2.contract_raw)?;
    let capacities = crate::content::capacity_items(
        p2.directory.max_active(),
        p2.max_sequence_tokens,
        p2.contract.page_tokens,
        p2.prefill_chunk_size,
        p2.contract.vocab,
    );
    let mut assets = Vec::new();
    for asset in &p2.asset_plans {
        let mut bytes = Vec::new();
        sources.copy_slice_into(
            &asset.source.slice,
            &p2.descriptors,
            &p2.locations,
            &mut bytes,
        )?;
        assets.push((asset.name.clone(), bytes));
    }
    if p2
        .content
        .as_ref()
        .is_some_and(|content| content.version == crate::content::VERSION_V2)
    {
        let mut ranks = Vec::new();
        for view in &p2.rank_views {
            let body = &view.body;
            let mut graphs = Vec::new();
            for graph in &body.graphs {
                let resource = &body.resources[graph.resource as usize];
                graphs.push((
                    graph.name.clone(),
                    sources.decompress_resource(resource, &view.descriptors, &p2.locations)?,
                ));
            }
            let mut kernels = Vec::new();
            for module in &body.modules {
                let resource = &body.resources[module.cubin as usize];
                kernels.push((
                    module.name.clone(),
                    sources.decompress_resource(resource, &view.descriptors, &p2.locations)?,
                ));
            }
            let mut storage = Vec::new();
            for step in &view.steps {
                let MaterializeOp::Slice(slice) = &step.op else {
                    continue;
                };
                let mut bytes = Vec::new();
                sources.copy_slice_into(
                    &slice.slice,
                    &view.descriptors,
                    &p2.locations,
                    &mut bytes,
                )?;
                storage.push((step.file.clone(), bytes));
            }
            let digest = crate::content::rank_content_id_v2(
                p2.rank_views.len(),
                view.rank,
                &view.deployment_id,
                view.body_sha256,
                graphs,
                kernels,
                storage,
            );
            ranks.push((format!("rank-{:08}", view.rank), digest.to_vec()));
        }
        return Ok(crate::content::content_id_v2(
            &plan, ranks, assets, capacities,
        ));
    }
    let mut graphs = Vec::new();
    for graph in &p2.selected_rank.graphs {
        let resource = &p2.selected_rank.resources[graph.resource as usize];
        graphs.push((
            graph.name.clone(),
            sources.decompress_resource(resource, &p2.descriptors, &p2.locations)?,
        ));
    }
    let mut kernels = Vec::new();
    for module in &p2.selected_rank.modules {
        let resource = &p2.selected_rank.resources[module.cubin as usize];
        kernels.push((
            module.name.clone(),
            sources.decompress_resource(resource, &p2.descriptors, &p2.locations)?,
        ));
    }
    Ok(crate::content::content_id(
        &plan, graphs, kernels, assets, capacities,
    ))
}

/// Derive from one builder fixture, keeping the temp directory alive for
/// the package's file handles.
fn derived_fixture(opts: &Opts) -> (PathBuf, crate::DerivedContentIdentity) {
    let built = fixture(opts);
    let (dir, path) = write(&built.bytes);
    let pkg = crate::Package::open(&path).expect("fixture parses");
    let derived = pkg
        .payload2_shared()
        .expect("payload-2")
        .derive_content_id()
        .expect("derivation");
    (dir, derived)
}

/// Mutate the first signed chunk digest of the second signed rank's first
/// executable resource, leaving every signature stale. The package still
/// parses; derivation must read the changed signed digest.
fn mutate_second_rank_chunk(manifest: &[u8]) -> Vec<u8> {
    let replace_nth = |raw: &[u8], number: u32, nth: usize, value: &[u8]| {
        let mut out = Vec::new();
        let mut seen = 0usize;
        for field in fields(raw).unwrap() {
            if field.num == number {
                seen += 1;
                if seen == nth {
                    put_bytes(&mut out, number, value);
                    continue;
                }
            }
            put_raw_field(&mut out, &field);
        }
        out
    };
    let mutate_resource = |resource: &[u8]| {
        let mut out = Vec::new();
        let mut mutated = false;
        for field in fields(resource).unwrap() {
            if field.num == 6 && !mutated {
                let mut digest = field.as_bytes().unwrap().to_vec();
                digest[0] ^= 0x80;
                put_bytes(&mut out, 6, &digest);
                mutated = true;
                continue;
            }
            put_raw_field(&mut out, &field);
        }
        assert!(mutated, "rank resource has no chunk digest");
        out
    };
    let second = fields(manifest).unwrap().into_iter().filter(|f| f.num == 7).nth(1).unwrap();
    let signed_rank = second.as_bytes().unwrap();
    let body = Msg::new(signed_rank).bytes(3).unwrap().unwrap();
    let mut new_body = Vec::new();
    let mut mutated = false;
    for field in fields(body).unwrap() {
        if field.num == 8 && !mutated {
            put_bytes(&mut new_body, 8, &mutate_resource(field.as_bytes().unwrap()));
            mutated = true;
            continue;
        }
        put_raw_field(&mut new_body, &field);
    }
    assert!(mutated, "rank body has no executable resource");
    let new_signed = replace_message(signed_rank, 3, &new_body);
    replace_nth(manifest, 7, 2, &new_signed)
}

fn tp2_key() -> [u8; 32] {
    let raw = std::fs::read(format!(
        "{}/../../fixtures/publisher-abi5-fixture.json",
        env!("CARGO_MANIFEST_DIR")
    ))
    .unwrap();
    let value: serde_json::Value = serde_json::from_slice(&raw).unwrap();
    let entry = value.as_array().map(|a| a[0].clone()).unwrap_or(value);
    let key = entry["public_key"].as_array().unwrap();
    let mut out = [0u8; 32];
    for (index, byte) in key.iter().enumerate() {
        out[index] = u8::try_from(byte.as_u64().unwrap()).unwrap();
    }
    out
}

/// Wave-6 Engram table 14 as its signed catalog declares it (`ember inspect
/// --json`, `.payload2_engram`): 24 hash heads over 384,016,682 rows, head `h`
/// owned by partition `h % 4` and packed in head order.
const WAVE6_T14_PRIMES: [u64; 24] = [
    16000477, 16000487, 16000499, 16000507, 16000511, 16000573, 16000609, 16000627, 16000667,
    16000669, 16000693, 16000697, 16000711, 16000729, 16000759, 16000769, 16000781, 16000799,
    16000813, 16000819, 16000841, 16000877, 16000879, 16000889,
];
const WAVE6_T14_OFFSETS: [u64; 24] = [
    0, 96003988, 192008122, 288012374, 16000477, 112004475, 208008621, 304012881, 32000988,
    128005048, 224009230, 320013508, 48001655, 144005717, 240009923, 336014205, 64002366,
    160006446, 256010682, 352014974, 80003147, 176007245, 272011495, 368015793,
];

/// The Wave-6 table-14 staging `rank` plans: its own head partition, with its
/// planes at the front of the payload image.
///
/// **Fixture fidelity.** The table geometry is checkpoint-exact — 24 hash
/// heads, these primes, this head-order packing, 384,016,682 rows — and is the
/// same for any DSV41 package that signs table 14 this way, including
/// `1a828e72`. The surrounding package (signatures, payload descriptors, plane
/// bytes and buffer shapes) is synthetic test scaffolding; no byte of a real
/// Engram plane is used. `staged_heads` is `None` for the full 24-head layout
/// and `Some(6)` for the rank-local compact layout, which is the only
/// difference between the two fixtures.
fn wave6_table14(rank: u32) -> Payload2EngramTable {
    wave6_table14_with(rank, None)
}

/// The signed table-14 head packing: per-canonical-column offsets and the
/// four rank spans `(first_row, rows)` in head order (rank `r` owns heads
/// `r, r+4, …`).
fn wave6_t14_layout() -> ([u64; 24], Vec<(u64, u64)>) {
    let mut offsets = [0u64; 24];
    let mut spans = Vec::new();
    let mut first_row = 0u64;
    for partition in 0..4 {
        let mut rows = 0;
        for head in (partition..offsets.len()).step_by(4) {
            offsets[head] = first_row + rows;
            rows += WAVE6_T14_PRIMES[head];
        }
        spans.push((first_row, rows));
        first_row += rows;
    }
    assert_eq!(
        offsets, WAVE6_T14_OFFSETS,
        "head-order packing is the signed layout"
    );
    (offsets, spans)
}

/// [`wave6_table14`] with the rank's graph-declared compact staging width.
fn wave6_table14_with(rank: u32, staged_heads: Option<usize>) -> Payload2EngramTable {
    let (offsets, spans) = wave6_t14_layout();
    let first_row: u64 = spans.iter().map(|span| span.1).sum();
    let (selected_first_row, selected_rows) = spans[rank as usize];
    Payload2EngramTable {
        layer: 14,
        rows: first_row,
        embedding_width: 256,
        scale_block: 32,
        encoding: 1,
        weight_buffer: "engram_14_weights".into(),
        scale_buffer: "engram_14_scales".into(),
        hash_buffer: "engram_14_hashes".into(),
        ready_event: "engram_14_ready".into(),
        request_buffer: "engram_14_requests".into(),
        global_scale: 0.0,
        method: 1,
        orders: [[2; 8], [3; 8], [4; 8]].concat(),
        multipliers: vec![
            67716810739261,
            51510806800915,
            30921347202721,
            82619226485591,
        ],
        row_layout: EngramRowLayout::classify(
            spans.iter().map(|span| span.1),
            &WAVE6_T14_PRIMES,
            &offsets,
        ),
        primes: WAVE6_T14_PRIMES.to_vec(),
        offsets: offsets.to_vec(),
        selected_rank: rank,
        selected_first_row,
        selected_rows,
        weights_offset: 0,
        scales_offset: selected_rows * 256,
        weights_bytes: selected_rows * 256,
        scales_bytes: selected_rows * 8,
        staged_heads,
    }
}
#[rustfmt::skip]
mod head_partition;
#[rustfmt::skip]
mod rank_bounds;

#[rustfmt::skip]
mod admission;
#[rustfmt::skip]
mod compact_engram;
#[rustfmt::skip]
mod family;
#[rustfmt::skip]
mod authenticity;
#[rustfmt::skip]
mod multirank;
#[rustfmt::skip]
mod schema_census;
#[rustfmt::skip]
mod temp_dirs;
#[rustfmt::skip]
mod unserved;

#[test]
fn direct_graph_and_resource_reads_skip_synthetic_image_and_match_image_bytes() {
    let key = signing_key().verifying_key().to_bytes();
    let f = fixture(&Opts {
        shared_module_spans: 8,
        extra_graphs: 8,
        graph_bytes: 32 << 10,
        ..Opts::good()
    });
    let (_dir, path) = write(&f.bytes);
    let mut pkg = crate::Package::open(&path).unwrap();
    let _ = pkg
        .admit_payload2(
            &key,
            AdmissionOptions {
                mode: AdmissionMode::Fast,
                receipts: None,
                defer: false,
            },
        )
        .unwrap();
    let p2 = pkg.payload2_shared().unwrap();
    let raw = pkg.manifest_raw.clone();
    let meta = pkg.metadata_of(&raw).unwrap();

    let all = pkg.graphs_for_rank(&meta, &key, "ns", 0).unwrap();
    assert_eq!(all.len(), 9);
    assert_eq!(
        std::fs::metadata(p2.synthetic_path()).unwrap().len(),
        0,
        "parallel graphs_for_rank must not materialize the synthetic image"
    );

    let single = pkg.graph_for_rank(&meta, &key, "ns", 0, "graph-5").unwrap();
    assert_eq!(single.bytes, all[6].bytes);
    assert_eq!(
        std::fs::metadata(p2.synthetic_path()).unwrap().len(),
        0,
        "graph_for_rank must not materialize the synthetic image"
    );

    let dir0 = p2.rank_view(0).unwrap();
    let file5 = dir0.directory.file(&single.row.file).unwrap().clone();
    let via_resource = pkg.read_resource(&meta, file5.offset, file5.size).unwrap();
    assert_eq!(via_resource, single.bytes);
    assert_eq!(
        std::fs::metadata(p2.synthetic_path()).unwrap().len(),
        0,
        "Package::read_resource on payload-2 must not materialize the synthetic image"
    );

    // Compare against the legacy synthetic-image payload read for bit-exact parity.
    let via_image = pkg.read_payload(file5.offset, file5.size).unwrap();
    assert_eq!(via_image, single.bytes);
}

#[test]
fn rank_verification_memo_refuses_wrong_key_and_poisoned_package() {
    let key = signing_key().verifying_key().to_bytes();
    let f = fixture(&Opts {
        extra_graphs: 2,
        graph_bytes: 4096,
        ..Opts::good()
    });
    let (_dir, path) = write(&f.bytes);
    let mut pkg = crate::Package::open(&path).unwrap();
    let _ = pkg
        .admit_payload2(
            &key,
            AdmissionOptions {
                mode: AdmissionMode::Fast,
                receipts: None,
                defer: false,
            },
        )
        .unwrap();
    let raw = pkg.manifest_raw.clone();
    let meta = pkg.metadata_of(&raw).unwrap();

    // First call verifies and memoizes (rank 0, key); second call hits the memo.
    let g0 = pkg.graph_for_rank(&meta, &key, "ns", 0, "graph-0").unwrap();
    let g1 = pkg.graph_for_rank(&meta, &key, "ns", 0, "graph-1").unwrap();
    assert_eq!(g0.bytes.len(), 4096);
    assert_eq!(g1.bytes.len(), 4096);

    // A different publisher key must NOT inherit the memoized verification.
    let wrong_key = [0xAAu8; 32];
    assert!(
        pkg.graph_for_rank(&meta, &wrong_key, "ns", 0, "graph-0")
            .is_err(),
        "memoized rank verification must be keyed by publisher public key"
    );

    // Mutating the primary file after admission must poison via stamp check,
    // and the memoized rank path must refuse immediately on the next call.
    let mut mutated = std::fs::read(&path).unwrap();
    mutated.push(0);
    std::fs::write(&path, &mutated).unwrap();
    let err = pkg
        .graph_for_rank(&meta, &key, "ns", 0, "graph-0")
        .unwrap_err()
        .to_string();
    assert!(err.contains("poisoned"), "expected poison refusal, got: {err}");
    let err2 = pkg
        .graph_for_rank(&meta, &key, "ns", 0, "graph-1")
        .unwrap_err()
        .to_string();
    assert!(
        err2.contains("poisoned"),
        "subsequent call must fail closed once poisoned, got: {err2}"
    );
}

#[test]
fn read_asset_materializes_once_and_matches_repeated_read() {
    let key = signing_key().verifying_key().to_bytes();
    let f = fixture(&Opts {
        asset_bytes: 64 << 10,
        ..Opts::good()
    });
    let (_dir, path) = write(&f.bytes);
    let mut pkg = crate::Package::open(&path).unwrap();
    let _ = pkg
        .admit_payload2(
            &key,
            AdmissionOptions {
                mode: AdmissionMode::Fast,
                receipts: None,
                defer: false,
            },
        )
        .unwrap();
    let p2 = pkg.payload2_shared().unwrap();
    let asset_meta = p2.assets[0].clone();

    let first = pkg.read_asset("tokenizer").unwrap();
    assert_eq!(first.len(), 64 << 10);
    assert_eq!(
        std::fs::metadata(p2.synthetic_path()).unwrap().len(),
        asset_meta.offset + asset_meta.size,
        "first asset read must still materialize the asset range in synthetic_path"
    );

    // Second read goes through the already-materialized synthetic image path.
    let second = pkg.read_asset("tokenizer").unwrap();
    assert_eq!(first, second);
}

#[test]
fn read_asset_verified_concurrent_matches_package_read_asset() {
    let key = signing_key().verifying_key().to_bytes();
    let f = fixture(&Opts {
        asset_bytes: 64 << 10,
        ..Opts::good()
    });
    let (_dir, path) = write(&f.bytes);
    let mut pkg = crate::Package::open(&path).unwrap();
    let _ = pkg
        .admit_payload2(
            &key,
            AdmissionOptions {
                mode: AdmissionMode::Fast,
                receipts: None,
                defer: false,
            },
        )
        .unwrap();
    let p2 = pkg.payload2_shared().unwrap();

    // First verified read runs on a background thread without `&mut Package`.
    let bg_p2 = std::sync::Arc::clone(&p2);
    let bg_bytes = std::thread::spawn(move || bg_p2.read_asset_verified("tokenizer").unwrap())
        .join()
        .unwrap();
    assert_eq!(bg_bytes.len(), 64 << 10);

    // Subsequent reads via both `Payload2::read_asset_verified` and
    // `Package::read_asset` return the exact same verified bytes.
    assert_eq!(p2.read_asset_verified("tokenizer").unwrap(), bg_bytes);
    assert_eq!(pkg.read_asset("tokenizer").unwrap(), bg_bytes);
    assert!(p2.read_asset_verified("no_such_asset").is_err());
}

#[test]
fn batch_graph_reads_match_single_reads_isolate_missing_and_keep_synthetic_empty() {
    let key = signing_key().verifying_key().to_bytes();
    let f = fixture(&Opts {
        extra_graphs: 8,
        graph_bytes: 32 << 10,
        ..Opts::good()
    });
    let (_dir, path) = write(&f.bytes);
    let mut pkg = crate::Package::open(&path).unwrap();
    let _ = pkg
        .admit_payload2(
            &key,
            AdmissionOptions {
                mode: AdmissionMode::Fast,
                receipts: None,
                defer: false,
            },
        )
        .unwrap();
    let p2 = pkg.payload2_shared().unwrap();
    let raw = pkg.manifest_raw.clone();
    let meta = pkg.metadata_of(&raw).unwrap();

    let names = [
        "graph-0",
        "graph-3",
        "graph-3", // duplicate alias
        "no-such-graph",
        "graph-7",
    ];
    let rank_batch = pkg
        .graphs_for_rank_batch(&meta, &key, "ns", 0, &names)
        .unwrap();
    assert_eq!(rank_batch.len(), 5);
    assert!(rank_batch[3].is_err(), "missing graph error stays isolated");
    for &(idx, name) in &[(0, "graph-0"), (1, "graph-3"), (2, "graph-3"), (4, "graph-7")] {
        let single = pkg.graph_for_rank(&meta, &key, "ns", 0, name).unwrap();
        let got = rank_batch[idx].as_ref().unwrap();
        assert_eq!(got.name, single.name);
        assert_eq!(got.row.file, single.row.file);
        assert_eq!(got.bytes, single.bytes);
    }

    let blob_batch = pkg
        .graph_blobs_batch(&meta, &key, "ns", &names)
        .unwrap();
    assert_eq!(blob_batch.len(), 5);
    assert!(blob_batch[3].is_err());
    for &(idx, name) in &[(0, "graph-0"), (1, "graph-3"), (2, "graph-3"), (4, "graph-7")] {
        let single = pkg.graph_for_rank(&meta, &key, "ns", 0, name).unwrap();
        assert_eq!(blob_batch[idx].as_ref().unwrap(), &single.bytes);
    }
    assert_eq!(
        std::fs::metadata(p2.synthetic_path()).unwrap().len(),
        0,
        "batch graph reads must not materialize the synthetic image"
    );
}
