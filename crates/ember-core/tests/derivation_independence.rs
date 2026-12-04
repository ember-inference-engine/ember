//! Recorded outcomes for the signed payload-derivation corpus.
//!
//! The three packages are upstream `export::publish` + `conversion::pack`
//! outputs at `3444332267d36cfb76c403b0d545272e03b88777`; `-valid` proves a
//! correct derivation set and is then refused as uninstallable, `-base` has no
//! derivations, and `-wrong-output` names the target whose bytes do not hash to
//! the signed identity. The errors are the reader's, pinned here so the
//! expansion/order rewrite cannot change which check speaks.

use ember_core::Package;
use std::path::{Path, PathBuf};

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/packages")
}

fn publisher_key() -> [u8; 32] {
    let raw =
        std::fs::read(fixtures().join("publisher-abi5-fixture.json")).expect("publisher profile");
    let value: serde_json::Value = serde_json::from_slice(&raw).expect("publisher JSON");
    let entry = value.as_array().map(|a| a[0].clone()).unwrap_or(value);
    let key = entry["public_key"].as_array().expect("public_key array");
    let mut out = [0u8; 32];
    for (index, byte) in key.iter().enumerate() {
        out[index] = u8::try_from(byte.as_u64().expect("key byte")).expect("key byte range");
    }
    out
}

fn verify(name: &str) -> Result<(), ember_core::Error> {
    let mut package = Package::open(fixtures().join(name)).expect("fixture opens");
    package.verify_serving(&publisher_key())
}

#[test]
fn the_derivation_corpus_keeps_its_named_outcomes() {
    // `-base` exists to document the pre-derivation body but is refused by an
    // unrelated graph-sampling gate, so it is not a positive control here.
    let valid = verify("abi5-payload2-derivation-valid.safetensors")
        .expect_err("a verified derivation set is still refused");
    let text = valid.to_string();
    assert!(text.contains("payload-derivations"), "{text}");
    assert!(text.contains("1 verified derivation"), "{text}");

    let wrong = verify("abi5-payload2-derivation-wrong-output.safetensors")
        .expect_err("a wrong derived output is a content failure");
    let text = wrong.to_string();
    assert!(text.contains("payload-derivations"), "{text}");
    assert!(text.contains("content verification failed"), "{text}");
}
