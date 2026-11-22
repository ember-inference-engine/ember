//! The export gate's two frontend halves on a real payload-2 package.
//!
//! `verify-package` compares `inspect --json`'s `frontend` and
//! `frontend_settings` against the base package. Payload format 2 keeps the
//! model contract in a signed deployment body and the settings in the package
//! body's field 6, neither of which is in the file tail. Before this test the
//! fixture printed no `frontend_settings`, so the settings half silently
//! passed as "not comparable"; `contract --model` could not read the fixture
//! at all.
//!
//! The fixture is a real signed payload-2 container, not a canned JSON
//! document, so the assertions run through the same `Package`/`Metadata`
//! readers the engine uses.

use std::path::PathBuf;
use std::process::Command;

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/packages")
        .join(name)
}

fn json_of(args: &[&std::ffi::OsStr]) -> serde_json::Value {
    let output = Command::new(env!("CARGO_BIN_EXE_ember"))
        .args(args)
        .output()
        .expect("spawn the ember binary");
    assert!(
        output.status.success(),
        "ember {:?} failed: {}",
        args,
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).expect("the command prints one JSON document")
}

#[test]
fn inspect_prints_the_engine_frontend_settings_for_payload2() {
    let package = fixture("abi5-ple-spec-tp2.safetensors");

    // What the engine stages: `PackageContracts::load_signed` calls exactly
    // this accessor, so the document must agree with it byte for value.
    let pkg = ember_core::Package::open(&package).expect("open the fixture");
    let raw = pkg.manifest_raw.clone();
    let metadata = pkg.metadata_of(&raw).expect("parse the fixture");
    let expected = metadata.frontend_settings().expect("signed settings");
    assert_eq!(expected.eos_token_ids, vec![2], "fixture body field 6 EOS");

    let document = json_of(&[
        std::ffi::OsStr::new("inspect"),
        package.as_os_str(),
        std::ffi::OsStr::new("--json"),
    ]);
    assert_eq!(document["version"], 2);
    let settings = document
        .get("frontend_settings")
        .expect("payload-2 inspect prints the engine-used settings half");
    assert_eq!(
        settings["eos_token_ids"],
        serde_json::json!(expected.eos_token_ids),
        "inspect and the engine accessor disagree"
    );
    assert_eq!(settings["eos_token_ids"], serde_json::json!([2]));
    assert!(
        document.get("frontend").is_some(),
        "the contract half must still print"
    );
}

#[test]
fn contract_model_prints_the_engine_frontend_settings_for_payload2() {
    let package = fixture("abi5-ple-spec-tp2.safetensors");
    let document = json_of(&[
        std::ffi::OsStr::new("contract"),
        package.as_os_str(),
        std::ffi::OsStr::new("--model"),
        std::ffi::OsStr::new("--json"),
    ]);
    assert_eq!(
        document["frontend_settings"]["eos_token_ids"],
        serde_json::json!([2])
    );
}
