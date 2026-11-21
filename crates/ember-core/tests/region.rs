//! End-to-end check of the crypto layer against a real executable region.
//!
//! Point `EMBER_REGION` at the publisher's executable region (the bytes starting
//! at `table3[0].offset`, 428 201 064 B for gb202) and run:
//!
//! ```text
//! EMBER_REGION=/path/to/exe_region.bin cargo test -p ember-core --test region -- --nocapture
//! ```
//!
//! Every row must decrypt and then re-encrypt to exactly the stored ciphertext.
//! That single property pins the HKDF arguments, the chunk AAD, the 4 MiB
//! framing, the tag placement and the table-3 offsets all at once.

use ember_core::{crypto, Manifest};

#[test]
fn region_rows_decrypt_and_reencrypt_exactly() {
    let Ok(path) = std::env::var("EMBER_REGION") else {
        eprintln!("EMBER_REGION not set; skipping");
        return;
    };
    let base_dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures");
    let man_raw = std::fs::read(format!("{base_dir}/gb202-manifest.bin")).unwrap();
    let pub_raw = std::fs::read(format!("{base_dir}/publisher.json")).unwrap();
    let man = Manifest::parse(&man_raw).unwrap();
    let dir = man.directory().unwrap();
    let bytes = std::fs::read(&path).unwrap();

    let v: serde_json::Value = serde_json::from_slice(&pub_raw).unwrap();
    let entry = v.as_array().map(|a| a[0].clone()).unwrap_or(v);
    let key_arr = entry["public_key"].as_array().unwrap();
    let mut pk = [0u8; 32];
    for (i, x) in key_arr.iter().enumerate() {
        pk[i] = x.as_u64().unwrap() as u8;
    }

    let base = dir.table3[0].offset;
    let (mut elves, mut graphs) = (0usize, 0usize);
    for (i, row) in dir.table3.iter().enumerate() {
        let start = (row.offset - base) as usize;
        let ct = &bytes[start..start + row.size as usize];
        let key = crypto::derive_resource_key(&pk, &man.hash_a, "local-inference-lab", row.offset);
        let pt = crypto::decrypt_resource(ct, &key, &man.hash_a, row.offset, row.plain)
            .unwrap_or_else(|e| panic!("row {i} (offset {}): {e}", row.offset));
        let again = crypto::encrypt_resource(&pt, &key, &man.hash_a, row.offset).unwrap();
        assert_eq!(
            again, ct,
            "row {i} (offset {}) re-encrypts differently",
            row.offset
        );
        if pt.starts_with(b"\x7fELF") {
            elves += 1;
        } else {
            graphs += 1;
        }
    }
    println!("{} rows: {elves} cubins, {graphs} graphs", dir.table3.len());
    assert_eq!(dir.table3.len(), 2746);
    assert_eq!(elves, 2658);
    assert_eq!(graphs, 88);
}
