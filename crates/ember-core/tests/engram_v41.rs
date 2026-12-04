//! Engram V4.1 catalog tests against the authentic ABI-5 PLE fixture.
//!
//! `fixtures/packages/abi5-ple-spec.safetensors` carries one GPU-indexed (EOS-XOR
//! mailbox) FP8 table — the Qwen-family shape the catalog must keep serving
//! through the same interface it uses for two-table token-mapped catalogs.

use ember_core::engram::{EngramCatalog, EngramTable};
use ember_core::{Package, PleTable};
use std::path::{Path, PathBuf};

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/packages")
}

fn publisher_key(path: &Path) -> [u8; 32] {
    let raw = std::fs::read(path).expect("publisher profile");
    let value: serde_json::Value = serde_json::from_slice(&raw).expect("publisher JSON");
    let entry = value.as_array().map(|a| a[0].clone()).unwrap_or(value);
    let key = entry["public_key"].as_array().expect("public_key array");
    let mut out = [0u8; 32];
    for (index, byte) in key.iter().enumerate() {
        out[index] = u8::try_from(byte.as_u64().expect("key byte")).expect("key byte range");
    }
    out
}

fn authenticated() -> Package {
    let mut pkg =
        Package::open(fixtures().join("abi5-ple-spec.safetensors")).expect("fixture opens");
    pkg.verify_serving(&publisher_key(
        &fixtures().join("publisher-abi5-fixture.json"),
    ))
    .expect("fixture authenticates");
    pkg
}

#[test]
fn a_signed_single_table_mailbox_catalog_parses_through_the_new_module() {
    let pkg = authenticated();
    let raw = pkg.manifest_raw.clone();
    let meta = pkg.metadata_of(&raw).expect("metadata");
    let p2 = meta.as_payload2().expect("payload-2");
    let catalog = EngramCatalog::from_payload2(p2, 0).expect("catalog");
    assert_eq!(catalog.tables.len(), 1);
    let table = &catalog.tables[0];
    assert_eq!(table.layer, 1);
    assert_eq!(table.encoding, ember_core::engram::Encoding::Fp8E4m3E8m0);
    assert_eq!(table.row_geometry(), (256, 8));
    assert_eq!(table.rows, 48);
    assert_eq!(table.heads(), 16, "the fixture's 2x8+3x8 orders");
    // GPU-indexed: no token map, no host hash — and the mailbox reader
    // still serves it exactly as before.
    assert!(catalog.token_map.is_empty());
    let error = catalog
        .hashers()
        .expect_err("mailbox catalog has no host hash");
    assert!(error.to_string().contains("GPU-indexed"), "{error}");
    let ple = PleTable::from_payload2(p2, None).expect("mailbox reader");
    assert_eq!(ple.heads(), 16);
    assert_eq!(ple.row_geometry(), (256, 8));
}

#[test]
fn multi_table_is_no_longer_refused_by_the_serving_reader() {
    // The boot-time refusal this replaces "declares N Engram table(s)...
    // but this boot stages exactly one") is gone: a catalog parses every
    // declared table. The fixture declares one; a second is added on top of
    // the same staged bytes to prove the count no longer gates anything.
    let pkg = authenticated();
    let raw = pkg.manifest_raw.clone();
    let meta = pkg.metadata_of(&raw).expect("metadata");
    let p2 = meta.as_payload2().expect("payload-2");
    let staged = p2.engram.as_ref().expect("Engram catalog");
    let mut second = staged.tables[0].clone();
    second.layer = 14;
    second.weights_offset = staged.tables[0].scales_offset + staged.tables[0].scales_bytes;
    second.scales_offset = second.weights_offset + second.weights_bytes;
    second.weight_buffer = "ple_weights_14".into();
    second.scale_buffer = "ple_scales_14".into();
    second.hash_buffer = "ple_hashes_14".into();
    second.ready_event = "ple_ready_14".into();
    let mut two = staged.clone();
    two.tables.push(second);
    let payload_len = two
        .tables
        .iter()
        .map(|table| table.weights_bytes + table.scales_bytes)
        .sum::<u64>()
        + 4096;
    let catalog = EngramCatalog::from_staged_payload2(&two, payload_len).expect("two tables parse");
    assert_eq!(catalog.tables.len(), 2);
    assert!(catalog.layer(1).is_some() && catalog.layer(14).is_some());
    // Both tables carry the full geometry a consumer binds.
    for table in &catalog.tables {
        assert_eq!(table.heads(), 16);
        assert_eq!(table.row_geometry(), (256, 8));
        assert!(matches!(
            table.hash.method,
            ember_core::engram::HashMethod::EosXorModulo
        ));
    }
}

/// The staged-payload-2 conversion, public so this test (and any caller
/// holding staged bytes rather than a package) can reach the same path
/// [`EngramCatalog::from_payload2`] takes.
#[test]
fn fetch_rows_through_the_package_reader_is_compact_and_ordered() {
    let mut pkg = authenticated();
    let raw = pkg.manifest_raw.clone();
    let meta = pkg.metadata_of(&raw).expect("metadata");
    let p2 = meta.as_payload2().expect("payload-2");
    let catalog = EngramCatalog::from_payload2(p2, 0).expect("catalog");
    let table: &EngramTable = &catalog.tables[0];
    let (weights, scales) =
        ember_core::engram::fetch_rows_via_package(&mut pkg, table, &[3, 5, 3, 47]).expect("rows");
    for (position, row) in [3u64, 5, 3, 47].iter().enumerate() {
        let weight_row = pkg
            .read_payload(table.weights.offset + row * 256, 256)
            .expect("plane row");
        assert_eq!(
            &weights[position * 256..(position + 1) * 256],
            weight_row.as_slice()
        );
        let scale_row = pkg
            .read_payload(table.scales.offset + row * 8, 8)
            .expect("plane row");
        assert_eq!(
            &scales[position * 8..(position + 1) * 8],
            scale_row.as_slice()
        );
    }
}
