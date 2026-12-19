//! Recorded wire census for the payload-2 schema tables.
//!
//! The expected values below were read from the shipped reader over the
//! committed upstream export (`fixtures/abi5-gemma4-e2b-manifest.bin`) and the
//! committed payload-2 fixtures before the schema rewrite. They are the
//! rewrite's oracle: a field number or wire shape that moved is a different
//! allocation, graph, buffer or Engram plane and fails here.

use super::*;

fn read_fixture_tensor(name: &str, tensor: &str) -> (PathBuf, Vec<u8>) {
    let (dir, path) = write(&fixture_file(name));
    let mut file = File::open(&path).unwrap();
    let layout = container::read_header(&mut file).unwrap();
    let raw = read_tensor(&layout, &mut file, tensor).unwrap().unwrap();
    (dir, raw)
}

#[test]
fn the_exported_abi5_manifest_decodes_to_the_recorded_census() {
    let raw = exported_manifest();
    let env = Msg::new(&raw);
    let deployment = env.msgs(6).unwrap().remove(0);
    let deployment_body = deployment.bytes(2).unwrap().unwrap();
    let body = Msg::new(deployment_body);
    let rank_body = env.msgs(7).unwrap().remove(0).bytes(3).unwrap().unwrap();

    let info = parse_serving(body.bytes(4).unwrap().unwrap()).unwrap();
    assert_eq!(info.model_id, "google/gemma-4-E2B-it");
    assert_eq!(
        info.identity,
        "f0328b07c180053d0a7fdbc1f69e235e69c764f43a6808aaa74f2ef54ea08967"
    );
    assert_eq!(info.max_sequence_tokens, 131_072);
    assert_eq!(info.prefill_chunk_size, 4_096);
    assert_eq!(info.pages, 256);
    assert_eq!(info.state_rows, 36);
    assert_eq!(info.snapshots, 32);
    assert_eq!(info.page_tokens, 128);
    assert_eq!(info.max_active, None);
    assert_eq!(info.speculative_widths, Vec::<u64>::new());
    assert_eq!(info.speculative_fixed_width, None);
    assert!(!info.history_drafts);
    assert_eq!(info.speculative_proposal_source, "mtp");
    assert_eq!(info.speculative_token_capacity, 0);
    assert_eq!(info.served_names, ["Gemma-4"]);
    assert_eq!(info.model_contract.len(), 10_658);

    let contract = parse_semantic_contract(&info.model_contract).unwrap();
    assert_eq!(contract.version, 3);
    assert_eq!(contract.vocab, 262_144);
    assert_eq!(contract.page_tokens, 128);
    assert_eq!(contract.cache_regions.len(), 34);
    assert_eq!(contract.cache_regions[0], "state_pool");
    assert_eq!(contract.cache_regions[33], "cache.layer14.value_hi");
    assert_eq!(contract.page_tables, ["page_tables"]);
    assert_eq!(contract.graphs.len(), 25);
    let graph = &contract.graphs[0];
    assert_eq!(graph.name, "prefill4096");
    assert_eq!(graph.kind, 4);
    assert_eq!(graph.inputs.len(), 9);
    assert_eq!(graph.state, ["state_pool", "request_pending_token"]);
    assert_eq!(graph.pending_token.as_deref(), Some("request_pending_token"));
    assert_eq!(graph.draft_cursor, None);
    assert!(graph.embedding_tables.is_empty());
    assert!(graph.tuned_bindings.is_empty());
    assert_eq!(graph.terminal_prefill_min_tokens, 0);

    let rank = parse_rank(rank_body).unwrap();
    assert_eq!(rank.rank, 0);
    assert_eq!(rank.deployment_id, "gb202-tp1");
    assert_eq!(rank.context.flags, 24);
    assert_eq!(rank.context.cache, 0);
    assert_eq!(
        rank.context.limits,
        vec![
            crate::manifest::CudaLimit { id: 0, value: 1024 },
            crate::manifest::CudaLimit {
                id: 1,
                value: 9_240_576,
            },
            crate::manifest::CudaLimit {
                id: 2,
                value: 8_388_608,
            },
            crate::manifest::CudaLimit { id: 4, value: 2048 },
            crate::manifest::CudaLimit { id: 5, value: 64 },
            crate::manifest::CudaLimit {
                id: 6,
                value: 25_165_824,
            },
        ]
    );
    assert_eq!(
        crate::stack_limit::recorded_stack_limit(&rank.context.limits),
        Some(1024)
    );
    assert_eq!(rank.reservations.len(), 2);
    assert_eq!(rank.reservations[0].base, 8_796_093_022_208);
    assert_eq!(rank.reservations[0].size, 11_811_160_064);
    assert_eq!(rank.allocations.len(), 268);
    assert_eq!(rank.initializers.len(), 5_064);
    assert_eq!(rank.resources.len(), 1_525);
    assert_eq!(rank.modules.len(), 1_500);
    assert_eq!(rank.functions.len(), 1_523);
    assert_eq!(rank.graphs.len(), 25);
    assert!(rank.events.is_empty());
    assert!(rank.prepared_weights.is_some());

    let first = &rank.allocations[0];
    assert_eq!(first.name, "device-8");
    assert_eq!(first.nbytes, 2_097_152);
    assert_eq!(first.alignment, 2_097_152);
    assert_eq!(first.address, Some(8_801_705_000_960));
    assert_eq!(first.memory, Memory::Device);
    assert!(first.sizing.is_none());
    assert!(first.relocations.is_empty());
    assert_eq!(rank.allocations[267].name, "device-233");

    let continuations = rank
        .allocations
        .iter()
        .find(|a| a.name == "continuations")
        .unwrap();
    assert_eq!(continuations.nbytes, 0);
    assert_eq!(continuations.address, Some(9_345_848_836_096));
    let sizing = continuations.sizing.unwrap();
    assert_eq!(
        (sizing.capacity, sizing.unit_bytes, sizing.maximum),
        (0, 1_182_976, 86_281)
    );

    let init = &rank.initializers[0];
    assert_eq!(init.allocation, "device-7");
    assert_eq!(init.destination_offset, 0);
    assert_eq!(init.source.slice.offset, 0);
    assert_eq!(init.source.slice.nbytes, 18_874_368);
    assert_eq!(init.source.role, 1);
    let last_init = &rank.initializers[5_063];
    assert_eq!(last_init.allocation, "device-205");
    assert_eq!(last_init.destination_offset, 1_048_576);
    assert_eq!(last_init.source.slice.offset, 7_365_763);
    assert_eq!(last_init.source.slice.nbytes, 65_536);
    assert_eq!(last_init.source.role, 3);

    let resource = &rank.resources[0];
    assert_eq!(resource.resource_id, 1);
    assert_eq!(resource.kind, 1);
    assert_eq!(resource.stored.offset, 0);
    assert_eq!(resource.stored.nbytes, 1_827);
    assert_eq!(resource.decoded_nbytes, 10_920);
    assert_eq!(resource.chunk_nbytes, 4_194_304);
    assert_eq!(resource.chunk_sha256.len(), 1);
    assert_eq!(resource.chunk_sha256[0][0..4], [28, 15, 244, 15]);
    assert_eq!(rank.resources[1_524].resource_id, 1_525);
    assert_eq!(rank.resources[1_524].kind, 2);

    assert_eq!(rank.modules[0].name, "module-0");
    assert_eq!(rank.modules[0].cubin, 0);
    assert_eq!(rank.modules[1_499].name, "module-999");
    assert_eq!(rank.modules[1_499].cubin, 1_499);

    let function = &rank.functions[0];
    assert_eq!(function.module, "module-0");
    assert_eq!(
        function.symbol,
        "triton_poi_fused__to_copy_bitwise_and_clamp_eq_ge_index_lt_slice_storage_call_0"
    );
    assert_eq!(function.parameter_sizes, [8, 8, 8, 8, 8, 8]);
    assert_eq!(
        function.attributes,
        [(8, 49_152), (9, -1), (14, 0), (15, 0)]
    );
    assert_eq!(rank.functions[1_522].module, "module-1499");
    assert_eq!(rank.functions[1_522].symbol, "_stage");
    assert_eq!(rank.functions[1_522].parameter_sizes, [8; 16]);

    assert_eq!(rank.graphs[0].name, "prefill4096");
    assert_eq!(rank.graphs[0].flags, 1);
    assert_eq!(rank.graphs[0].resource, 1_500);
    assert_eq!(rank.graphs[0].node_count, 2_220);
    assert_eq!(rank.graphs[0].edge_count, 2_219);
    assert_eq!(rank.graphs[24].name, "snapshot1");

    let weights = rank.prepared_weights.as_ref().unwrap();
    assert_eq!(weights.version, 1);
    assert_eq!(weights.views.len(), 541);
    assert!(weights.unavailable.is_empty());
    let view = &weights.views[0];
    assert_eq!(view.name, "weights.embedding");
    assert_eq!(view.group, "misc");
    assert_eq!(view.dtype, "bfloat16");
    assert_eq!(view.element_bytes, 2);
    assert_eq!(view.shape, [262_144, 1_536]);
    assert_eq!(view.stride, [1_536, 1]);
    assert_eq!(view.layout_type, "");
    assert_eq!(view.allocation, 42);
    assert_eq!(view.offset, 0);
    assert_eq!(view.nbytes, 805_306_368);
    assert_eq!(view.sources.len(), 1);
    assert_eq!(
        view.sources[0].tensor,
        "model.language_model.embed_tokens.weight"
    );
    assert_eq!(view.sources[0].ranges, [(0, 262_144), (0, 1_536)]);
    assert_eq!(view.sources[0].concatenation_axis, 0);
    assert!(view.sources[0].pieces.is_empty());

    let execution = rank.execution.as_ref().unwrap();
    assert_eq!(execution.abi_version, 5);
    assert_eq!(execution.max_active, 4);
    assert_eq!(execution.input_frame_bytes, 4_508_712);
    assert_eq!(execution.buffers.len(), 71);
    assert_eq!(execution.graphs.len(), 25);
    assert!(execution.tuning_graphs.is_empty());
    assert_eq!(execution.completion_token_capacity, 8);

    let buffer = execution
        .buffers
        .iter()
        .find(|b| b.name == "request_state_rows")
        .unwrap();
    assert_eq!(buffer.nbytes, 256);
    assert_eq!(buffer.dtype, "int64");
    assert_eq!(buffer.shape, [4, 8]);
    assert_eq!(buffer.strides, [8, 1]);
    let reference = buffer.reference.as_ref().unwrap();
    assert_eq!(reference.allocation, "device-8");
    assert_eq!(reference.offset, Some(1_777_152));

    let records = execution
        .buffers
        .iter()
        .find(|b| b.name == "completion_records")
        .unwrap();
    assert_eq!(records.nbytes, 1_536);
    assert_eq!(records.shape, [2, 4, 24]);
    assert_eq!(records.strides, [96, 24, 1]);
    let survival = execution
        .buffers
        .iter()
        .find(|b| b.name == "completion_speculative_survival")
        .unwrap();
    assert_eq!(survival.dtype, "float32");
    assert_eq!(survival.shape, [2, 4, 7]);
    let kv = execution
        .buffers
        .iter()
        .find(|b| b.name == "cache.layer0.key")
        .unwrap();
    assert_eq!(kv.nbytes, 2_835_251_200);
    assert_eq!(kv.shape, [86_525, 32_768]);
    assert_eq!(kv.reference.as_ref().unwrap().offset, None);

    let prefill = &execution.graphs[0];
    assert_eq!(prefill.name, "prefill4096");
    assert_eq!(prefill.kind, "prefill");
    assert_eq!(prefill.sampling_mode, "general");
    assert_eq!(prefill.batch_capacity, 1);
    assert_eq!(prefill.token_capacity, 4_096);
    assert_eq!(prefill.prefill_capacity, 0);
    assert_eq!(prefill.packed_token_capacity, 0);
    assert_eq!(prefill.draft_tokens, None);
    assert_eq!(prefill.speculation_enabled, Some(false));
    assert_eq!(prefill.input_bindings.len(), 14);
    assert_eq!(prefill.input_bindings[0].buffer, "frame_index");
    assert_eq!(prefill.input_bindings[0].host_offset, 4_506_616);
    assert_eq!(prefill.input_bindings[13].buffer, "sampling_grammar_mask");
    assert_eq!(execution.graphs[10].name, "decode4");
    assert_eq!(execution.graphs[10].batch_capacity, 4);
    assert_eq!(execution.graphs[13].kind, "resume");
}

#[test]
fn the_real_payload2_fixtures_decode_locations_engram_and_derivations() {
    let (_dir, locations_raw) = read_fixture_tensor("abi5-payload2-control.safetensors", LOCATIONS);
    let locations = parse_locations(&locations_raw).unwrap();
    assert_eq!(locations.len(), 5);
    assert_eq!(locations[0].file, "");
    assert_eq!(locations[0].tensor, "tokenizer");
    assert_eq!(locations[4].tensor, "global");
    assert_eq!(locations[1].tensor, "deployments.sm120-tp1.rank-0.kernels");

    let (_dir, manifest) =
        read_fixture_tensor("abi5-ple-spec-tp2-prepared.safetensors", MANIFEST);
    let env = Msg::new(&manifest);
    let deployment_body = env.msgs(6).unwrap().remove(0).bytes(2).unwrap().unwrap();
    let engram_raw = Msg::new(deployment_body).msg(7).unwrap().unwrap();
    let engram = parse_engram(engram_raw.0).unwrap();
    assert!(engram.token_map.is_empty());
    assert_eq!(engram.pad_token_id, 2);
    assert_eq!(engram.compressed_vocabulary, 32);
    assert_eq!(engram.tables.len(), 1);
    let table = &engram.tables[0];
    assert_eq!(table.layer, 1);
    assert_eq!(table.rows, 48);
    assert_eq!(table.embedding_width, 256);
    assert_eq!(table.scale_block, 32);
    assert!(table.weights.is_none());
    assert!(table.scales.is_none());
    assert_eq!(table.method, 2);
    assert_eq!(table.orders, [2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3]);
    assert_eq!(table.multipliers, [1, 3, 5]);
    assert_eq!(table.primes, [2; 16]);
    assert_eq!(
        table.offsets,
        [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 0, 2, 4, 6]
    );
    assert_eq!(table.weight_buffer, "ple_weights");
    assert_eq!(table.scale_buffer, "ple_scales");
    assert_eq!(table.hash_buffer, "ple_hashes");
    assert_eq!(table.ready_event, "ple_ready");
    assert_eq!(table.encoding, 1);
    assert_eq!(table.request_buffer, "ple_requests");
    assert_eq!(table.global_scale, 0.0);
    assert_eq!(table.shards.len(), 2);
    assert_eq!(table.shards[0].rank, 0);
    assert_eq!(table.shards[0].first_row, 0);
    assert_eq!(table.shards[0].rows, 24);
    let weights = table.shards[0].weights.as_ref().unwrap();
    assert_eq!(weights.slice.offset, 0);
    assert_eq!(weights.slice.nbytes, 6_144);
    assert_eq!(weights.role, 1);
    assert_eq!(table.shards[1].rank, 1);
    assert_eq!(table.shards[1].first_row, 24);
    assert_eq!(table.shards[1].rows, 24);

    let (_dir, derivations_raw) =
        read_fixture_tensor("abi5-payload2-derivation-valid.safetensors", DERIVATIONS);
    let derivations = parse_derivations(&derivations_raw).unwrap();
    assert_eq!(derivations.version, 1);
    assert_eq!(derivations.derivations.len(), 1);
    let entry = &derivations.derivations[0];
    assert_eq!(entry.target.len(), 32);
    assert_eq!(entry.operations.len(), 3);
    match &entry.operations[0] {
        DerivationOp::Copy {
            source_offset,
            destination_offset,
            contiguous,
            extents,
            ..
        } => {
            assert_eq!((*source_offset, *destination_offset, *contiguous), (0, 0, 32));
            assert!(extents.is_empty());
        }
        other => panic!("first operation is {other:?}"),
    }
    match &entry.operations[1] {
        DerivationOp::Fill {
            destination_offset,
            length,
            pattern,
        } => {
            assert_eq!((*destination_offset, *length), (32, 32));
            assert_eq!(pattern, &(0u8..32).collect::<Vec<u8>>());
        }
        other => panic!("second operation is {other:?}"),
    }
    match &entry.operations[2] {
        DerivationOp::Copy {
            source_offset,
            destination_offset,
            contiguous,
            ..
        } => assert_eq!((*source_offset, *destination_offset, *contiguous), (32, 64, 28)),
        other => panic!("third operation is {other:?}"),
    }
}

#[test]
fn streaming_parsers_preserve_first_wins_and_wire_validation() {
    use crate::pb::{put_bytes, put_str, put_tag, put_u64, put_varint};

    // LocationSet: repeated singular version (first-wins: 2 wins over 99)
    let mut loc = Vec::new();
    let pid = [0x33u8; 32];
    put_bytes(&mut loc, 1, &pid);
    put_bytes(&mut loc, 1, &[0x44u8; 32]); // second id ignored (first-wins)
    put_str(&mut loc, 2, "");
    put_str(&mut loc, 2, "ignored.bin");
    put_str(&mut loc, 3, "weights");
    put_str(&mut loc, 3, "ignored_tensor");
    let mut loc_set = Vec::new();
    put_u64(&mut loc_set, 1, 2);
    put_u64(&mut loc_set, 1, 99);
    put_bytes(&mut loc_set, 2, &loc);
    let parsed_locs = parse_locations(&loc_set).unwrap();
    assert_eq!(parsed_locs.len(), 1);
    assert_eq!(parsed_locs[0].id, pid);
    assert_eq!(parsed_locs[0].file, "");
    assert_eq!(parsed_locs[0].tensor, "weights");

    // ServingContract: first-wins scalar/string fields + repeated served_names + unpacked varints
    let mut serving = Vec::new();
    put_str(&mut serving, 1, "first-model");
    put_str(&mut serving, 1, "second-model");
    put_bytes(&mut serving, 3, b"contract-a");
    put_bytes(&mut serving, 3, b"contract-b");
    put_u64(&mut serving, 4, 8192);
    put_u64(&mut serving, 4, 16384);
    put_u64(&mut serving, 11, 2);
    put_u64(&mut serving, 11, 4);
    put_str(&mut serving, 17, "alias-1");
    put_str(&mut serving, 17, "alias-2");
    let info = parse_serving(&serving).unwrap();
    assert_eq!(info.model_id, "first-model");
    assert_eq!(info.model_contract, b"contract-a");
    assert_eq!(info.max_sequence_tokens, 8192);
    assert_eq!(info.speculative_widths, [2, 4]);
    assert_eq!(info.served_names, ["alias-1", "alias-2"]);

    // Engram: both packed and unpacked token_map varints + first-wins scalars
    let mut engram = Vec::new();
    let mut packed_map = Vec::new();
    put_varint(&mut packed_map, 10);
    put_varint(&mut packed_map, 20);
    put_bytes(&mut engram, 1, &packed_map);
    put_u64(&mut engram, 1, 30);
    put_u64(&mut engram, 2, 7);
    put_u64(&mut engram, 2, 99);
    put_u64(&mut engram, 3, 64);
    let parsed_engram = parse_engram(&engram).unwrap();
    assert_eq!(parsed_engram.token_map, [10, 20, 30]);
    assert_eq!(parsed_engram.pad_token_id, 7);
    assert_eq!(parsed_engram.compressed_vocabulary, 64);

    // Schema wire-type contradiction is still refused by the streaming reader.
    let mut bad_serving = Vec::new();
    put_tag(&mut bad_serving, 1, 0); // model_id is bytes (wire 2), not varint (wire 0)
    put_varint(&mut bad_serving, 1);
    let err = parse_serving(&bad_serving).err().unwrap().to_string();
    assert!(err.contains("ServingContract"), "{err}");
    assert!(err.contains("model_id"), "{err}");
}
