//! Recorded wire census for the payload-2 schema tables.
//!

use super::*;

fn read_fixture_tensor(name: &str, tensor: &str) -> (PathBuf, Vec<u8>) {
    let (dir, path) = write(&fixture_file(name));
    let mut file = File::open(&path).unwrap();
    let layout = container::read_header(&mut file).unwrap();
    let raw = read_tensor(&layout, &mut file, tensor).unwrap().unwrap();
    (dir, raw)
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
