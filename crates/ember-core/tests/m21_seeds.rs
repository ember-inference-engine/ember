//! M21 non-regression: the committed ABI4 and ABI5 seeds must still verify,
//! preflight, plan and build an upload schedule after the hostile-input work.
//!
//! The seeds are synthetic but structurally real: the ABI5 package is a signed
//! payload-format-2 envelope with allocations, initializers, a cubin, a graph,
//! module globals, execution buffers and a frontend asset; the ABI4 package is
//! a signed four-section manifest with a rank directory.

use ember_core::{LoadPlan, LoadSchedule, Package};
use std::path::{Path, PathBuf};

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/packages/m21")
}

fn publisher_key(path: &Path) -> [u8; 32] {
    let raw = std::fs::read(path).expect("publisher profile");
    let value: serde_json::Value = serde_json::from_slice(&raw).expect("publisher JSON");
    let entry = value.as_array().map(|a| a[0].clone()).unwrap_or(value);
    let key = entry["public_key"].as_array().expect("public_key array");
    let mut out = [0u8; 32];
    for (i, byte) in key.iter().enumerate() {
        out[i] = u8::try_from(byte.as_u64().expect("key byte")).expect("key byte range");
    }
    out
}

fn verify_and_plan(
    package: &Path,
    publisher: &Path,
) -> (u64, Option<u32>, Option<u32>, usize, LoadPlan) {
    let mut pkg = Package::open(package).expect("seed opens");
    let raw = pkg.manifest_raw.clone();
    let meta = pkg.metadata_of(&raw).expect("seed metadata");
    let version = meta.version();
    let abi = meta.abi_version();
    let contract = meta.contract_version();
    let ranks = meta.ranks();
    let key = publisher_key(publisher);
    pkg.verify_serving(&key)
        .expect("signatures, payload and preflight");
    let dir = meta.directory().expect("directory");
    let plan = LoadPlan::build(&dir).expect("load plan");
    assert!(plan.violations.is_empty(), "{:?}", plan.violations);
    let schedule = LoadSchedule::build(&dir, &plan).expect("upload schedule");
    assert_eq!(schedule.bytes, plan.stored_bytes);
    (version, abi, contract, ranks, plan)
}

#[test]
fn the_abi5_payload2_seed_still_verifies_and_plans() {
    let dir = fixtures();
    let (version, abi, contract, ranks, plan) = verify_and_plan(
        &dir.join("payload2-abi5.safetensors"),
        &dir.join("payload2-publisher.json"),
    );
    assert_eq!(version, 2);
    assert_eq!(abi, Some(5));
    assert_eq!(contract, Some(3));
    assert_eq!(ranks, 1);
    assert_eq!(plan.modules, 1);
    assert_eq!(plan.graphs, 1);
}

#[test]
fn the_abi4_format4_seed_still_verifies_and_plans() {
    let dir = fixtures();
    let (version, _abi, _contract, ranks, plan) = verify_and_plan(
        &dir.join("format4-abi4.safetensors"),
        &dir.join("format4-publisher.json"),
    );
    assert_eq!(version, 4);
    assert_eq!(ranks, 1);
    assert_eq!(plan.graphs, 0);
    assert_eq!(plan.model_bytes, 0);
}
