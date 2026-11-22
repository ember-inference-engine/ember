use super::*;

#[test]
fn parses_a_single_window() {
    assert_eq!(parse_window("0x81185fffe00:8").unwrap(), (0x81185fffe00, 8));
    assert_eq!(parse_window(" 0x1000 : 4 ").unwrap(), (0x1000, 4));
}

#[test]
fn parses_a_window_list() {
    let w = parse_windows("0x10:4,0x20:8").unwrap();
    assert_eq!(w, vec![(0x10, 4), (0x20, 8)]);
    assert!(parse_windows("").unwrap().is_empty());
}

#[test]
fn rejects_malformed_specs() {
    assert!(parse_window("0x10").is_err());
    assert!(parse_window("zz:4").is_err());
    assert!(parse_window("0x10:notanumber").is_err());
}

#[test]
fn seal_writes_a_sealed_receipt_for_the_signed_fixture() {
    let base = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures/packages");
    let out = std::env::temp_dir().join(format!(
        "ember-seal-{}-{}.json",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    seal(
        Path::new(&format!("{base}/abi5-payload2-control.safetensors")),
        Path::new(&format!("{base}/publisher-abi5-fixture.json")),
        Some(&out),
    )
    .expect("the signed fixture seals");
    let book: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&out).unwrap()).unwrap();
    let entry = book["packages"].as_object().unwrap().values().next().unwrap();
    assert_eq!(entry["sealed"], true);
    assert!(entry["verified_at"].as_u64().unwrap() > 0);
    assert!(!entry["spans"].as_object().unwrap().is_empty());
    std::fs::remove_file(&out).ok();
}

#[test]
fn seal_parses_with_an_optional_receipt_cache() {
    let cli = parse_cli_from([
        "ember",
        "seal",
        "package.safetensors",
        "--publisher",
        "publisher.json",
        "--receipt-cache",
        "/tmp/receipts.json",
    ])
    .expect("seal parses");
    let Cmd::Seal {
        manifest,
        publisher,
        receipt_cache,
    } = cli.cmd
    else {
        panic!("the seal subcommand must parse");
    };
    assert_eq!(manifest, PathBuf::from("package.safetensors"));
    assert_eq!(publisher, PathBuf::from("publisher.json"));
    assert_eq!(receipt_cache, Some(PathBuf::from("/tmp/receipts.json")));

    let cli = parse_cli_from([
        "ember",
        "seal",
        "package.safetensors",
        "--publisher",
        "publisher.json",
    ])
    .expect("seal defaults the cache path");
    let Cmd::Seal { receipt_cache, .. } = cli.cmd else {
        panic!("the seal subcommand must parse");
    };
    assert_eq!(receipt_cache, None);
}

#[test]
fn ldump_line_matches_the_hook_format() {
    // the layout diff tool and the publisher's FRAME_LAUNCHDUMP both key on this
    // shape, so a change here breaks the comparison silently.
    let line = ldump_line(3, 0x81185fffe00, &[0xc6, 0, 0, 0, 0, 0, 0, 0]);
    assert_eq!(
        line,
        "LDump[3] addr=0x81185fffe00 len=8 data=c600000000000000"
    );
}
