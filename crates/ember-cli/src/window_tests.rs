use super::*;

/// A scheduler write lands at the buffer's own offset inside its allocation.
/// Dropping that offset (as one refactor did) stages every buffer at the
/// allocation base, the replay still reports success, and the request is
/// silently zero - so the assertion that matters is the negative one.
#[test]
fn a_scheduler_write_keeps_its_buffer_offset() {
    let base = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures");
    let raw = std::fs::read(format!("{base}/gb202-manifest.bin")).unwrap();
    let man = ember_core::Manifest::parse(&raw).unwrap();
    let dir = man.directory().unwrap();
    let plan = ember_core::LoadPlan::build(&dir).unwrap();
    let buf = plan
        .buffers
        .iter()
        .find(|b| b.offset.unwrap_or(0) != 0 && b.device.is_some())
        .expect("a buffer with a nonzero offset");
    let alloc = plan
        .allocations
        .iter()
        .find(|a| Some(&a.name) == buf.device.as_ref())
        .unwrap();
    let w = ember_core::FrameWrite {
        launch: 1,
        buffer: buf.name.clone(),
        alloc: None,
        offset: 8,
        data: None,
        len: 8,
        addr: 0,
        synchronous: true,
        stream: None,
    };
    let va = staging_va(&w, &plan, &dir).unwrap();
    assert_eq!(va, alloc.va + buf.offset.unwrap() + 8);
    assert_ne!(va, alloc.va + 8, "the buffer's offset must not be dropped");
}

/// A manual scheduler write whose offset/length passes the declared
/// capacity is refused before the address is computed. The grammar mask is
/// one such write: a lane past the row count must not spill into the next
/// buffer.
#[test]
fn a_write_past_the_scheduler_buffer_capacity_is_refused() {
    let base = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures");
    let raw = std::fs::read(format!("{base}/gb202-manifest.bin")).unwrap();
    let man = ember_core::Manifest::parse(&raw).unwrap();
    let dir = man.directory().unwrap();
    let plan = ember_core::LoadPlan::build(&dir).unwrap();
    let buf = plan
        .buffers
        .iter()
        .find(|b| b.capacity > 0 && b.device.is_some())
        .expect("a scheduler buffer with a capacity");
    let w = ember_core::FrameWrite {
        launch: 0,
        buffer: buf.name.clone(),
        alloc: None,
        offset: buf.capacity,
        data: None,
        len: 4,
        addr: 0,
        synchronous: true,
        stream: None,
    };
    let err = staging_va(&w, &plan, &dir).unwrap_err().to_string();
    assert!(err.contains("exceeds"), "{err}");
    assert!(err.contains("capacity"), "{err}");
}

/// A write that carries its allocation (boot cache patches) is staged by
/// allocation VA and needs no manifest lookup.
#[test]
fn an_allocation_write_uses_the_allocation_va() {
    let base = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures");
    let raw = std::fs::read(format!("{base}/gb202-manifest.bin")).unwrap();
    let man = ember_core::Manifest::parse(&raw).unwrap();
    let dir = man.directory().unwrap();
    let plan = ember_core::LoadPlan::build(&dir).unwrap();
    let alloc = &plan.allocations[7];
    let w = ember_core::FrameWrite {
        launch: 0,
        buffer: format!("<{}@0>", alloc.name),
        alloc: Some(alloc.name.clone()),
        offset: 0x40,
        data: None,
        len: 4,
        addr: 0,
        synchronous: true,
        stream: None,
    };
    assert_eq!(staging_va(&w, &plan, &dir).unwrap(), alloc.va + 0x40);
}

/// An allocation-backed write is bounded by the allocation's declared size,
/// not only the scheduler buffer table.
#[test]
fn a_write_past_the_allocation_size_is_refused() {
    let base = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures");
    let raw = std::fs::read(format!("{base}/gb202-manifest.bin")).unwrap();
    let man = ember_core::Manifest::parse(&raw).unwrap();
    let dir = man.directory().unwrap();
    let plan = ember_core::LoadPlan::build(&dir).unwrap();
    let alloc = plan
        .allocations
        .iter()
        .find(|a| a.size > 0)
        .expect("an allocation with a size");
    let w = ember_core::FrameWrite {
        launch: 0,
        buffer: format!("<{}@0>", alloc.name),
        alloc: Some(alloc.name.clone()),
        offset: alloc.size,
        data: None,
        len: 4,
        addr: 0,
        synchronous: true,
        stream: None,
    };
    let err = staging_va(&w, &plan, &dir).unwrap_err().to_string();
    assert!(err.contains("exceeds"), "{err}");
    assert!(err.contains("size"), "{err}");
}

/// The PLE scale staging is provisional: the runtime rewrites that buffer
/// each launch, so a replay must not apply the host's copy. The rule is
/// name-based and defaults to that one buffer.
#[test]
fn staging_is_skipped_for_recomputed_buffers() {
    let base = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures");
    let raw = std::fs::read(format!("{base}/gb202-manifest.bin")).unwrap();
    let man = ember_core::Manifest::parse(&raw).unwrap();
    let dir = man.directory().unwrap();
    let _plan = ember_core::LoadPlan::build(&dir).unwrap();
    let mk = |name: &str| ember_core::FrameWrite {
        launch: 5,
        buffer: name.to_string(),
        alloc: None,
        offset: 0,
        data: None,
        len: 160,
        addr: 0x81197ab4000,
        synchronous: false,
        stream: None,
    };
    // Nothing is skipped by default any more: a block's PLE rows come from
    // the hash mailbox, which is the same rule the publisher's own
    // `Requests::Device` handshake applies, so the earlier ple_scales skip
    // (a workaround for stale template rows) is gone.
    assert!(
        !skip_staging(&mk("ple_scales"), &dir),
        "nothing skipped by default"
    );
    assert!(!skip_staging(&mk("row_slot_ids"), &dir));
    // An explicit address matches too.
    std::env::set_var("EMBER_SKIP_STAGING", "0x81197ab4000");
    assert!(skip_staging(&mk("anything"), &dir));
    std::env::set_var("EMBER_SKIP_STAGING", "ple_scales");
}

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
    let base = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures");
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
