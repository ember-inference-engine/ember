//! The v4 manifest reader, pinned against a recorded view of one manifest that
//! populates every declared field.
//!
//! `manifest_wire_golden.json` was recorded from the reader at upstream
//! `e78e713e`, with one correction: the unpacked fourth stop ID is present
//! on the wire and belongs in the decoded list.
//! The reader then used hand-probed field tables rather than a wire schema.
//! The manifest bytes below are rebuilt by this test, so the comparison is a
//! property of the reader (field selection, defaults, lossy strings, raw
//! captures and validation), not an echo of a fixture file.

use ember_core::manifest::Manifest;
use ember_core::pb::{put_bytes, put_f32, put_msg, put_str, put_u64};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

fn sha_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn span(offset: u64, size: u64) -> Vec<u8> {
    let mut out = Vec::new();
    put_u64(&mut out, 1, offset);
    put_u64(&mut out, 2, size);
    out
}

fn asset(name: &str, offset: u64, size: u64, digest: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    put_str(&mut out, 1, name);
    put_msg(&mut out, 2, &span(offset, size));
    put_bytes(&mut out, 3, hex::encode(digest).as_bytes());
    out
}

fn digest_row(offset: u64, size: u64, plain: u64, digest: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    put_u64(&mut out, 1, offset);
    put_u64(&mut out, 2, size);
    put_u64(&mut out, 3, plain);
    put_bytes(&mut out, 4, digest);
    out
}

fn section(id: u64, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    put_u64(&mut out, 1, id);
    put_bytes(&mut out, 2, payload);
    put_bytes(&mut out, 3, &[0x5a; 64]);
    out
}

fn scalar_range(min: f32, max: f32) -> Vec<u8> {
    let mut out = Vec::new();
    put_f32(&mut out, 1, min);
    put_f32(&mut out, 2, max);
    out
}

fn int_range(min: i32, max: i32) -> Vec<u8> {
    let mut out = Vec::new();
    put_u64(&mut out, 1, min as u32 as u64);
    put_u64(&mut out, 2, max as u32 as u64);
    out
}

fn sampling() -> Vec<u8> {
    let mut out = Vec::new();
    put_u64(&mut out, 1, 9); // seed
    put_f32(&mut out, 2, 1.0); // temperature
    put_u64(&mut out, 3, u64::MAX); // int32 top_k = -1
    put_f32(&mut out, 4, 0.95);
    put_f32(&mut out, 5, 0.0);
    put_f32(&mut out, 6, 1.0);
    put_f32(&mut out, 7, 0.0);
    put_f32(&mut out, 8, 0.0);
    let mut ranges = Vec::new();
    put_msg(&mut ranges, 1, &scalar_range(0.5, 1.5));
    put_msg(&mut ranges, 2, &int_range(-1, 50));
    put_msg(&mut ranges, 3, &scalar_range(0.5, 1.0));
    put_msg(&mut ranges, 4, &scalar_range(0.0, 0.5));
    put_msg(&mut ranges, 5, &scalar_range(1.0, 1.2));
    put_msg(&mut ranges, 6, &scalar_range(0.0, 0.1));
    put_msg(&mut ranges, 7, &scalar_range(0.0, 0.1));
    put_msg(&mut out, 9, &ranges);
    out
}

fn tokens() -> Vec<u8> {
    let mut out = Vec::new();
    let mut special = Vec::new();
    put_str(&mut special, 2, "<eos>");
    put_str(&mut special, 2, "<pad>");
    put_msg(&mut out, 1, &special);
    put_bytes(&mut out, 2, &[0x10, 0x20]); // image settings, not ids
    let mut ids = Vec::new();
    for id in [1u64, 2, 3] {
        ember_core::pb::put_varint(&mut ids, id);
    }
    put_bytes(&mut out, 3, &ids);
    put_u64(&mut out, 3, 4); // unpacked continuation of the stop list
    put_str(&mut out, 5, "<eot>");
    out
}

fn plan() -> Vec<u8> {
    let mut geom = Vec::new();
    put_u64(&mut geom, 1, 4096);
    put_u64(&mut geom, 2, 32);
    put_u64(&mut geom, 3, 8);
    put_bytes(&mut geom, 4, &[16, 4]);
    put_u64(&mut geom, 5, 2);

    let mut plan = Vec::new();
    put_u64(&mut plan, 1, 2);
    put_u64(&mut plan, 2, 32_000);
    put_msg(&mut plan, 4, &geom);
    let mut naming = Vec::new();
    put_u64(&mut naming, 1, 1); // id
    let mut name = Vec::new();
    put_str(&mut name, 1, "weights");
    put_u64(&mut name, 3, 0);
    put_u64(&mut name, 4, 99);
    put_msg(&mut naming, 2, &name);
    put_u64(&mut naming, 3, 1); // flags
    let mut buffers = Vec::new();
    put_u64(&mut buffers, 1, 16); // page tokens
    put_msg(&mut buffers, 2, &naming);
    put_msg(&mut plan, 5, &buffers);
    plan
}

fn base_model() -> Vec<u8> {
    let mut out = Vec::new();
    put_str(&mut out, 1, "model-id");
    put_str(&mut out, 2, "commit-id");
    put_msg(&mut out, 3, &plan());
    put_u64(&mut out, 4, 8192);
    put_u64(&mut out, 5, 512);
    put_u64(&mut out, 6, 96);
    put_str(&mut out, 14, "spec-name");
    put_str(&mut out, 17, "arch-name");
    put_u64(&mut out, 20, 7); // undeclared scalar, kept in `extra`
    out
}

fn facts(digests: [&[u8]; 2]) -> Vec<u8> {
    let mut info = Vec::new();
    put_u64(&mut info, 1, 1);
    put_msg(&mut info, 5, &asset("tokenizer", 2, 5, digests[0]));
    put_msg(&mut info, 5, &asset("chat_template", 7, 4, digests[1]));
    let mut engram_plan = Vec::new();
    put_u64(&mut engram_plan, 1, 4);
    put_u64(&mut engram_plan, 2, 1600);
    put_u64(&mut engram_plan, 3, 40);
    put_u64(&mut engram_plan, 4, 32);
    let mut plane = Vec::new();
    put_u64(&mut plane, 1, 0);
    put_u64(&mut plane, 2, 64);
    put_msg(&mut engram_plan, 5, &plane);
    put_u64(&mut plane, 1, 1);
    put_u64(&mut plane, 2, 32);
    put_msg(&mut engram_plan, 6, &plane);
    put_str(&mut engram_plan, 8, "alpha");
    put_str(&mut engram_plan, 8, "beta");
    put_u64(&mut engram_plan, 12, 1);
    put_str(&mut engram_plan, 13, "request-buffer");
    put_f32(&mut engram_plan, 14, 0.5);
    let mut engram = Vec::new();
    put_u64(&mut engram, 2, 100);
    put_u64(&mut engram, 3, 200);
    put_msg(&mut engram, 4, &engram_plan);
    put_msg(&mut info, 6, &engram);
    put_msg(&mut info, 7, &sampling());
    put_msg(&mut info, 8, &tokens());
    put_msg(&mut info, 10, &base_model());
    put_u64(&mut info, 99, 1234); // unknown scalar

    let mut out = Vec::new();
    put_msg(&mut out, 1, &info);
    put_str(&mut out, 2, "namespace");
    put_str(&mut out, 3, "source");
    put_bytes(&mut out, 4, &[0xaa; 32]);
    put_u64(&mut out, 6, 1);
    let mut grammar = Vec::new();
    put_u64(&mut grammar, 1, 1);
    put_u64(&mut grammar, 2, 1);
    put_u64(&mut grammar, 3, 7_760);
    put_u64(&mut grammar, 4, 1);
    put_bytes(&mut grammar, 5, &[0x33; 32]);
    put_msg(&mut out, 12, &grammar);
    out
}

fn bundle(second_rank: bool) -> Vec<u8> {
    let mut out = Vec::new();
    put_bytes(&mut out, 1, b"\x0c\x00");
    if !second_rank {
        let mut device = Vec::new();
        put_str(&mut device, 1, "device-0");
        put_u64(&mut device, 2, 4096);
        put_u64(&mut device, 3, 4096);
        put_str(&mut device, 4, "storage-0.bin");
        let mut extent = Vec::new();
        put_u64(&mut extent, 1, 128);
        put_u64(&mut extent, 2, 512);
        put_msg(&mut device, 5, &extent);
        put_u64(&mut device, 7, 0x1000);
        put_msg(&mut out, 2, &device);

        let mut module = Vec::new();
        put_str(&mut module, 1, "module-0");
        put_str(&mut module, 2, "module-0.cubin");
        let mut global = Vec::new();
        put_str(&mut global, 1, "symbol");
        put_str(&mut global, 2, "module-0.cubin");
        put_u64(&mut global, 3, 64);
        put_msg(&mut module, 3, &global);
        put_msg(&mut out, 3, &module);

        let mut catalog = Vec::new();
        put_str(&mut catalog, 1, "module-0");
        put_str(&mut catalog, 2, "kernel");
        put_bytes(&mut catalog, 3, &[4, 8]);
        let mut attribute = Vec::new();
        put_u64(&mut attribute, 1, 2);
        put_u64(&mut attribute, 2, u64::MAX); // int32 -1
        put_msg(&mut catalog, 4, &attribute);
        put_msg(&mut out, 4, &catalog);

        let mut graph = Vec::new();
        put_str(&mut graph, 1, "decode8");
        put_u64(&mut graph, 2, 1);
        put_str(&mut graph, 3, "graph-0.bin");
        put_u64(&mut graph, 4, 10);
        put_u64(&mut graph, 5, 20);
        put_bytes(&mut graph, 6, &[1, 2, 3]);
        put_msg(&mut out, 5, &graph);

        let mut reservation = Vec::new();
        put_u64(&mut reservation, 1, 0x2000);
        put_u64(&mut reservation, 2, 0x3000);
        put_msg(&mut out, 6, &reservation);

        let mut scheduler = Vec::new();
        put_u64(&mut scheduler, 1, 4);
        put_u64(&mut scheduler, 2, 8);
        put_u64(&mut scheduler, 3, 1024);
        for (name, capacity, dtype, backing) in [
            ("weights", 4096u64, "U8", {
                let mut b = Vec::new();
                put_str(&mut b, 1, "device-0");
                put_u64(&mut b, 2, 0x100);
                b
            }),
            ("kv-4-selector", 0, "F16", {
                let mut b = Vec::new();
                put_str(&mut b, 1, "kv-4-selector");
                b
            }),
            ("mystery", 16, "U32", {
                let mut b = Vec::new();
                put_str(&mut b, 1, "mystery");
                put_bytes(&mut b, 3, &[9, 9]);
                b
            }),
        ] {
            let mut buffer = Vec::new();
            put_str(&mut buffer, 1, name);
            put_u64(&mut buffer, 2, capacity);
            put_str(&mut buffer, 3, dtype);
            put_bytes(&mut buffer, 4, &[2, 3]);
            put_bytes(&mut buffer, 5, &[4, 5]);
            put_msg(&mut buffer, 6, &backing);
            put_msg(&mut scheduler, 4, &buffer);
        }
        put_msg(&mut out, 7, &scheduler);

        let mut context = Vec::new();
        put_u64(&mut context, 1, 24);
        put_u64(&mut context, 2, 2);
        let mut limit = Vec::new();
        put_u64(&mut limit, 1, 0);
        put_u64(&mut limit, 2, 1024);
        put_msg(&mut context, 3, &limit);
        let mut limit = Vec::new();
        put_u64(&mut limit, 1, 6);
        put_u64(&mut limit, 2, 25_165_824);
        put_msg(&mut context, 3, &limit);
        put_msg(&mut out, 8, &context);

        let mut file = Vec::new();
        put_str(&mut file, 1, "graph-0.bin");
        put_msg(&mut file, 2, &span(0, 128));
        put_msg(&mut out, 9, &file);
        put_u64(&mut out, 10, 1); // Execution.f10
    } else {
        put_msg(&mut out, 8, &[]);
    }
    out
}

fn directory(payload: &[u8], table3: &[Vec<u8>], table4: &[Vec<u8>]) -> Vec<u8> {
    let mut out = Vec::new();
    put_msg(&mut out, 2, payload);
    let mut t3 = Vec::new();
    for row in table3 {
        put_msg(&mut t3, 1, row);
    }
    put_msg(&mut out, 3, &t3);
    let mut t4 = Vec::new();
    for row in table4 {
        put_msg(&mut t4, 1, row);
    }
    put_msg(&mut out, 4, &t4);
    let mut footer = Vec::new();
    put_u64(&mut footer, 1, 2_048);
    put_bytes(&mut footer, 2, &[0x77; 32]);
    put_u64(&mut footer, 3, 1_600);
    put_msg(&mut out, 5, &footer);
    out
}

fn kitchen_sink() -> Vec<u8> {
    let a = Sha256::digest(b"first asset bytes");
    let b = Sha256::digest(b"other asset contents");
    let mut external = Vec::new();
    put_u64(&mut external, 1, 202_758_034_112);
    put_bytes(&mut external, 2, &[0x44; 32]);
    let mut shard = Vec::new();
    put_u64(&mut shard, 2, 98_305_579_008);
    put_str(&mut shard, 3, "pkg-data-01-of-02.safetensors");
    put_msg(&mut external, 4, &shard);

    let mut section4b = Vec::new();
    put_u64(&mut section4b, 1, 1); // rank 1
    put_msg(&mut section4b, 2, &bundle(true));

    let row = digest_row(2, 5, 5, &a);
    let mut raw = Vec::new();
    put_u64(&mut raw, 1, 4);
    put_bytes(&mut raw, 2, &[0x11; 32]);
    put_bytes(&mut raw, 3, &[0x22; 32]);
    put_bytes(&mut raw, 99, b"unknown-top-level");
    put_msg(&mut raw, 4, &section(1, &facts([&a, &b])));
    let mut sec2 = Vec::new();
    put_msg(&mut sec2, 1, &row);
    put_msg(&mut sec2, 1, &digest_row(7, 4, 4, &b));
    put_msg(&mut raw, 4, &section(2, &sec2));
    put_msg(&mut raw, 4, &section(3, &external));
    put_msg(
        &mut raw,
        4,
        &section(
            4,
            &directory(
                &bundle(false),
                std::slice::from_ref(&row),
                &[digest_row(0, 4, 4, &b)],
            ),
        ),
    );
    put_msg(&mut raw, 5, &section(4, &section4b));
    raw
}

fn view(man: &Manifest<'_>) -> Value {
    let sections: Vec<Value> = man
        .sections
        .iter()
        .map(|section| {
            json!({
                "id": section.id,
                "rank": section.rank,
                "payload_len": section.payload.len(),
                "payload_sha256": sha_hex(section.payload),
                "signature": section.signature.map(|_| true),
            })
        })
        .collect();
    let directory = man.directory().expect("directory parses");
    json!({
        "version": man.version,
        "hash_a": hex::encode(man.hash_a),
        "hash_b": hex::encode(man.hash_b),
        "ranks": man.ranks(),
        "directories": man.directories(),
        "sections": sections,
        "facts": man.facts().expect("facts parse"),
        "external": man.external().expect("external parses"),
        "rows": man.verify_rows().expect("rows parse"),
        "assets": man.assets().expect("assets parse"),
        "directory": {
            "magic": hex::encode(&directory.magic),
            "reservations": directory.reservations,
            "scheduler": directory.scheduler,
            "context": directory.context,
            "devices": directory.devices,
            "modules": directory.modules,
            "catalog": directory.catalog,
            "graphs": directory.graphs,
            "files": directory.files,
            "table3": directory.table3,
            "table4": directory.table4,
            "footer": directory.footer,
            "reservations_sha": directory.reservations_sha,
        },
    })
}

#[test]
fn the_kitchen_sink_manifest_matches_the_recorded_view() {
    let raw = kitchen_sink();
    let man = Manifest::parse(&raw).expect("synthetic manifest parses");
    let actual = view(&man);
    let golden: Value = serde_json::from_str(include_str!("manifest_wire_golden.json"))
        .expect("golden is valid JSON");
    assert_eq!(actual, golden);
}

fn facts_with_tokens(tokens: &[u8]) -> Vec<u8> {
    let mut info = Vec::new();
    put_msg(&mut info, 8, tokens);
    let mut facts = Vec::new();
    put_msg(&mut facts, 1, &info);
    facts
}

#[test]
fn eos_ids_preserve_order_and_duplicates_across_wire_spellings() {
    // Packed, unpacked, then mixed with image settings and an empty segment.
    for wire in [
        &b"\x1a\x06\xac\x02\x07\xac\x02\x00"[..],
        &b"\x18\xac\x02\x18\x07\x18\xac\x02\x18\x00"[..],
        &b"\x1a\x02\xac\x02\x18\x07\x12\x02\x08\x63\x1a\x00\x1a\x03\xac\x02\x00"[..],
    ] {
        let facts = ember_core::manifest::Facts::parse(&facts_with_tokens(wire)).unwrap();
        assert_eq!(facts.info.tokens.unwrap().eos_ids, [300, 7, 300, 0]);
    }
}

#[test]
fn eos_ids_reject_a_truncated_varint_in_a_later_packed_segment() {
    // A varint cannot continue into the next length-delimited segment.
    let facts = facts_with_tokens(b"\x1a\x01\x07\x1a\x01\x80\x1a\x01\x01");
    assert!(ember_core::manifest::Facts::parse(&facts).is_err());
}

#[test]
fn a_declared_scalar_with_a_length_delimited_wire_is_refused_by_name() {
    let mut info = Vec::new();
    put_bytes(&mut info, 1, b"not a version");
    let mut facts = Vec::new();
    put_msg(&mut facts, 1, &info);
    let error = ember_core::manifest::Facts::parse(&facts)
        .expect_err("version is declared as a scalar")
        .to_string();
    assert!(error.contains("Info field 1 (version)"), "{error}");
}

#[test]
fn a_declared_message_with_a_varint_wire_is_refused_by_name() {
    let mut facts = Vec::new();
    put_u64(&mut facts, 1, 7);
    let error = ember_core::manifest::Facts::parse(&facts)
        .expect_err("info is declared as a message")
        .to_string();
    assert!(error.contains("Facts field 1 (info)"), "{error}");
}

#[test]
fn an_unknown_field_is_ignored_whatever_its_wire() {
    let mut facts = Vec::new();
    put_u64(&mut facts, 99, 5);
    put_bytes(&mut facts, 100, b"unknown");
    let parsed = ember_core::manifest::Facts::parse(&facts).expect("unknown fields tolerated");
    assert_eq!(parsed.namespace, "");
}

#[test]
fn the_first_occurrence_of_a_singular_field_wins() {
    let mut facts = Vec::new();
    put_str(&mut facts, 2, "first");
    put_str(&mut facts, 2, "second");
    let parsed = ember_core::manifest::Facts::parse(&facts).expect("repeat tolerated");
    assert_eq!(parsed.namespace, "first");
}

#[test]
fn a_truncated_message_is_refused_at_decode() {
    let error = ember_core::manifest::Facts::parse(&[0x0a, 0x05, 0x01])
        .expect_err("truncated nested length")
        .to_string();
    assert!(error.contains("truncated"), "{error}");
}
