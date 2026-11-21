//! Grammar rows in the built ladder. Moved out of `contract_stage.rs` unchanged.
use super::{capacity_of, kind, ladder, ladder_with_grammar, PackageContracts, Placement};
use ember_core::{Frame, FrameWrite, LoadPlan, Metadata, Package};
use std::path::Path;

fn plan_of(package: &Path) -> LoadPlan {
    let pkg = Package::open(package).expect("package opens");
    let meta = Metadata::parse(
        &pkg.manifest_raw,
        pkg.payload_len().expect("payload length"),
    )
    .expect("manifest parses");
    let dir = meta.directory().expect("directory parses");
    LoadPlan::build(&dir).expect("plan builds")
}

/// The package's own ladder names: its first init, its smallest prefill bucket
/// and its first decode. Store families differ (`init1` vs `init1-no-mtp`, and
/// the Qwen3.0 package ships only the no-MTP walk), so the test names what the
/// package declares rather than assuming one walk.
fn graph_names(contracts: &PackageContracts) -> Vec<String> {
    let model = &contracts.model;
    let init = model
        .graphs
        .iter()
        .find(|g| g.kind == kind::INIT)
        .expect("an init graph")
        .name
        .clone();
    let prefill = model
        .graphs
        .iter()
        .filter(|g| g.kind == kind::PREFILL)
        .min_by_key(|g| capacity_of(&g.name).unwrap_or(usize::MAX))
        .expect("a prefill graph")
        .name
        .clone();
    let decode = model
        .graphs
        .iter()
        .find(|g| g.kind == kind::DECODE)
        .expect("a decode graph")
        .name
        .clone();
    vec![init, prefill, decode]
}

/// The grammar buffers this test expects to change, matched exactly. A
/// suffix match would also catch the speculative `copy_grammar_*` buffers,
/// which are a different path.
fn is_grammar_buffer(name: &str) -> bool {
    matches!(
        name,
        "admission_grammar_mask" | "sampling_grammar_mask" | "admission_grammar_enabled"
    )
}

fn same_write(a: &FrameWrite, b: &FrameWrite) -> bool {
    a.launch == b.launch
        && a.buffer == b.buffer
        && a.offset == b.offset
        && a.alloc == b.alloc
        && a.len == b.len
        && a.data == b.data
        && a.addr == b.addr
        && a.synchronous == b.synchronous
        && a.stream == b.stream
}

fn assert_same_frame(a: &Frame, b: &Frame, why: &str) {
    assert_eq!(a.writes.len(), b.writes.len(), "{why}: write count");
    for (left, right) in a.writes.iter().zip(b.writes.iter()) {
        assert!(same_write(left, right), "{why}: {} differs", left.buffer);
    }
}

/// The direct frame contract of the slice-2 staging seam, on a real store
/// package: `grammar=None` is byte-identical to `ladder()`, and an enabled
/// grammar changes only the mask and flag writes - every other launch,
/// offset and byte stays put. The mask rows carry the request's words at the
/// declared width and the flag carries 1. `EMBER_STORE_PACKAGE` points at a
/// package with `init1`/`prefill64`/`decode1` every latest text
/// package).
#[test]
#[ignore]
fn grammar_frames_change_only_the_grammar_buffers() {
    let path = std::env::var("EMBER_STORE_PACKAGE")
        .expect("set EMBER_STORE_PACKAGE to a package path for this check");
    let package = Path::new(&path);
    let contracts = PackageContracts::load_tail_for_test(package).expect("contract");
    let plan = plan_of(package);
    let names = graph_names(&contracts);
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
    let ids = [248045u32, 846, 198];
    let sampling = ember_core::stage::Sampling::default();
    let windows = [None, None, None];
    let base = ladder(
        &contracts,
        &plan,
        &names,
        &ids,
        None,
        1,
        &sampling,
        &[],
        &windows,
        Placement::default(),
    )
    .expect("the unconstrained ladder builds");
    let none = ladder_with_grammar(
        &contracts,
        &plan,
        &names,
        &ids,
        None,
        1,
        &sampling,
        &[],
        &windows,
        Placement::default(),
        None,
    )
    .expect("grammar=None builds");
    assert_same_frame(&base.0, &none.0, "grammar=None");

    let declared = plan
        .buffers
        .iter()
        .find(|b| b.name == "sampling_grammar_mask")
        .and_then(|b| b.shape.get(1).copied())
        .expect("the plan declares sampling_grammar_mask") as usize;
    let words = vec![0xA5A5_0001u32; declared];
    let on = ladder_with_grammar(
        &contracts,
        &plan,
        &names,
        &ids,
        None,
        1,
        &sampling,
        &[],
        &windows,
        Placement::default(),
        Some((&words, true)),
    )
    .expect("the grammar ladder builds");
    assert_eq!(
        base.0.writes.len(),
        on.0.writes.len(),
        "the grammar adds no launches and drops none"
    );
    let mut changed = Vec::new();
    for (plain, grammared) in base.0.writes.iter().zip(on.0.writes.iter()) {
        assert_eq!(
            plain.buffer, grammared.buffer,
            "write order is the contract's"
        );
        if is_grammar_buffer(&grammared.buffer) {
            changed.push(grammared.buffer.clone());
            assert_eq!(plain.len, grammared.len, "{}: same row width", plain.buffer);
            assert_ne!(
                plain.data, grammared.data,
                "{}: constrained bytes",
                plain.buffer
            );
        } else {
            assert!(
                same_write(plain, grammared),
                "{} must not change under a grammar",
                plain.buffer
            );
        }
    }
    // init1 binds the admission mask + flag, prefill64 and decode1 the sampling mask.
    assert!(
        changed.iter().any(|n| n == "admission_grammar_mask"),
        "{changed:?}"
    );
    assert!(
        changed.iter().any(|n| n == "admission_grammar_enabled"),
        "{changed:?}"
    );
    assert_eq!(
        changed
            .iter()
            .filter(|n| *n == "sampling_grammar_mask")
            .count(),
        2,
        "prefill and decode both carry the sampling mask: {changed:?}"
    );
    for write in on.0.writes.iter().filter(|w| {
        matches!(
            w.buffer.as_str(),
            "admission_grammar_mask" | "sampling_grammar_mask"
        )
    }) {
        let data = write.data.as_deref().expect("mask bytes");
        assert_eq!(
            data.len(),
            declared * 4,
            "{}: declared row width",
            write.buffer
        );
        assert_eq!(
            &data[..4],
            &words[0].to_le_bytes(),
            "{}: request words",
            write.buffer
        );
    }
    let flag =
        on.0.writes
            .iter()
            .find(|w| w.buffer == "admission_grammar_enabled")
            .expect("the flag is staged with the admission mask");
    assert_eq!(flag.data.as_deref(), Some(&1i32.to_le_bytes()[..]));

    // A mask of the wrong width is refused before the launch: running it
    // would enable a slot whose mask carries another width (or the previous
    // launch's bytes), which samples against the wrong constraint.
    let too_wide = vec![0u32; declared + 1];
    let err = ladder_with_grammar(
        &contracts,
        &plan,
        &names,
        &ids,
        None,
        1,
        &sampling,
        &[],
        &windows,
        Placement::default(),
        Some((&too_wide, true)),
    )
    .expect_err("a wrong-width mask refuses the ladder");
    let message = format!("{err:#}");
    assert!(
        message.contains("grammar") && message.contains("refused"),
        "the refusal names the grammar launch: {message}"
    );
}
