//! Prefill chunk width and buckets. Moved out of `contract_stage.rs` unchanged.
use super::publisher::default_ladder_publisher_resume;
use super::{
    capacity_of, default_ladder_publisher, default_ladder_split, joiner_prefill_rungs, kind,
    mtp_prefill_ladder, prefill_chunk, prefill_graph_capacity, with_prefill_chunk_cap,
    PackageContracts, MAX_SEEDED_PREFILL_CHUNK,
};
use ember_core::{GraphContract, Metadata, ModelContract};

pub(super) fn graph(name: &str, kind: u64) -> GraphContract {
    GraphContract {
        pending_token: None,
        name: name.to_string(),
        kind,
        state_rows_per_request: 1,
        draft_cursor_lag: None,
        inputs: Vec::new(),
    }
}

pub(super) fn package(graphs: Vec<GraphContract>, declared: u64) -> PackageContracts {
    PackageContracts {
        path: "synthetic-prefill-chunk.safetensors".into(),
        model: ModelContract {
            version: 1,
            vocabulary: 128,
            vision: Default::default(),
            cache: Default::default(),
            frontend: Default::default(),
            audio: None,
            graphs,
        },
        frontend: Default::default(),
        max_sequence_tokens: 32768,
        serving_page_tokens: 128,
        serving_concurrency: 32,
        serving_model_id: String::new(),
        serving_snapshots: 32,
        prefill_chunk_size: declared,
    }
}

/// The reference package binds one shared set of scheduler buffers, so
/// every prefill graph's signed buffer bound is 4096 tokens while its name
/// declares 128…4096. The joiner seed must take the ladder's identity (the
/// name), or at a 1024 cap it seeds nothing — the 193 ms term it
/// exists to remove survives.
///
/// The seeded set must also be *exactly* the rungs a capped ladder launches,
/// not a superset: a rung outside the ladder is a boot build with no reader,
/// and a ladder rung outside the seed pays its first build in a join tail.
#[test]
fn the_joiner_seed_is_exactly_the_1024_caps_ladder_rungs_on_gb202() {
    let (model, plan) = gb202();
    let prefill128 = model
        .graphs
        .iter()
        .find(|c| c.kind == kind::PREFILL && c.name == "prefill128")
        .expect("the reference package declares prefill128");
    assert_eq!(
        prefill_graph_capacity(prefill128, &plan),
        Some(4096),
        "the trap this test guards: the signed buffer bound is 4096 for every rung"
    );
    let seeded = joiner_prefill_rungs(&model, 1024);
    assert_eq!(
        seeded,
        vec![
            (128, "prefill128".to_string()),
            (256, "prefill256".to_string()),
            (512, "prefill512".to_string()),
            (1024, "prefill1024".to_string()),
        ],
        "a 1024 cap must seed a non-empty set, the rungs the capped ladder names"
    );
    // A suffix just over each bucket names the next one: 110 -> 128,
    // 200 -> 256, 300 -> 512, and 600/1024 -> 1024. The union of what those
    // ladders launch is the seed, so the seed is neither missing a rung nor
    // carrying one the ladder cannot name.
    let launched = capped_ladder_rungs(&model, &[110, 200, 300, 600, 1024], 1024);
    assert_eq!(
        launched, seeded,
        "the seed must equal the rungs a 1024-capped ladder launches"
    );
}

/// A raised `--admission-prefill-chunk` must not turn the boot into a
/// pre-listener instantiation pass. The capped ladder can name the
/// reference package's wide rungs, but the seed stops at
/// [`MAX_SEEDED_PREFILL_CHUNK`]: no `-no-mtp` twin enters it while plain
/// rungs exist, and the 2,048-and-wider rungs stay on the lazy first-use
/// path. On this package `docs/492` §1.1 prices a cold `prefill4096` at
/// ≈0.4 s and a cold `prefill1024` at ≈0.18 s, so the bound is a deliberate
/// trade (keep the wide rungs off the boot's critical path) rather than a
/// claim that they cannot instantiate.
#[test]
fn the_joiner_seed_leaves_twins_and_the_wide_rungs_lazy_on_gb202() {
    let (model, _plan) = gb202();
    let wide = joiner_prefill_rungs(&model, 4096);
    assert_eq!(
        wide,
        joiner_prefill_rungs(&model, MAX_SEEDED_PREFILL_CHUNK),
        "a cap above the seed bound must not widen the seeded set"
    );
    assert!(
        wide.iter().all(|(_, name)| !name.ends_with("-no-mtp")),
        "a twin is seeded only when the package ships no plain rung: {wide:?}"
    );
    assert!(
        wide.iter().all(|(capacity, _)| *capacity < 2048),
        "the seed bound deliberately withholds the 2,048-and-wider rungs: {wide:?}"
    );
    for name in ["prefill2048", "prefill2048-no-mtp", "prefill4096"] {
        assert!(
            model
                .graphs
                .iter()
                .any(|graph| graph.kind == kind::PREFILL && graph.name == name),
            "the bound withholds {name} even though the package declares it"
        );
    }
    // The withheld rungs are real ladder launches at this cap, so the test
    // proves the seed deliberately leaves them lazy rather than that the
    // bucket rule cannot name them.
    assert_eq!(
        capped_ladder_rungs(&model, &[2048], 4096),
        vec![(2048, "prefill2048".to_string())],
        "a 2048-token suffix names prefill2048 at a 4096 cap"
    );
    assert_eq!(
        capped_ladder_rungs(&model, &[4096], 4096),
        vec![(4096, "prefill4096".to_string())],
        "a 4096-token suffix names prefill4096 at a 4096 cap"
    );
    assert_eq!(
        capped_ladder_rungs(&model, &[810], 4096),
        vec![(1024, "prefill1024".to_string())],
        "the measured 810-token suffix still launches a seeded rung at this cap"
    );
}

/// The gb202 reference package's model and load plan, both parsed from the
/// repo fixture.
pub(super) fn gb202() -> (ModelContract, ember_core::LoadPlan) {
    let raw: &'static [u8] = include_bytes!("../../../../fixtures/gb202-manifest.bin");
    let meta = Metadata::parse(raw, u64::MAX).expect("gb202 manifest");
    let model = meta.model_contract().expect("model contract");
    let dir = meta.directory().expect("directory");
    let plan = ember_core::LoadPlan::build(&dir).expect("load plan");
    (model, plan)
}

/// The distinct plain prefill rungs a capped split ladder names for each
/// suffix, ascending and deduplicated.
fn capped_ladder_rungs(
    model: &ModelContract,
    suffixes: &[usize],
    cap: usize,
) -> Vec<(usize, String)> {
    let pkg = package(model.graphs.clone(), 0);
    let mut rungs: Vec<(usize, String)> = Vec::new();
    for suffix in suffixes {
        let (names, _) =
            with_prefill_chunk_cap(Some(cap), || default_ladder_split(&pkg, *suffix, 1, 0))
                .expect("a capped ladder");
        for name in names {
            if name.starts_with("prefill") {
                let capacity = capacity_of(&name).expect("a prefill rung names its width");
                rungs.push((capacity, name));
            }
        }
    }
    rungs.sort();
    rungs.dedup();
    rungs
}

/// The seeded rung names are exactly the ones a capped ladder launches: the
/// #564 turn-2 shape (an 810-token suffix split at a session boundary) under
/// a 1024 cap names `prefill1024` and `prefill128`, both seeded.
/// This is the agreement the seed's whole value rests on; a rung outside the
/// seeded set would still be built inside the restore launch's tail.
#[test]
fn the_capped_ladder_names_only_seeded_rungs_on_the_reference_package() {
    let raw: &'static [u8] = include_bytes!("../../../../fixtures/gb202-manifest.bin");
    let meta = Metadata::parse(raw, u64::MAX).expect("gb202 manifest");
    let model = meta.model_contract().expect("model contract");
    let pkg = package(model.graphs.clone(), 0);
    let seeded: Vec<String> = joiner_prefill_rungs(&model, 1024)
        .into_iter()
        .map(|(_, name)| name)
        .collect();
    for (suffix, split) in [(810usize, 682usize), (4096, 2048), (110, 0)] {
        let (names, _) =
            with_prefill_chunk_cap(Some(1024), || default_ladder_split(&pkg, suffix, 1, split))
                .expect("a capped split ladder");
        for name in names.iter().filter(|name| name.starts_with("prefill")) {
            assert!(
                seeded.contains(name),
                "a 1024-capped {suffix}-token ladder names {name}, which the boot did not seed \
                 (seeded: {seeded:?})"
            );
        }
    }
}

/// The declared serving chunk is the reference runtime's own sizing: use
/// it, but never a width the package declares no bucket for.
#[test]
fn a_declared_prefill_chunk_is_used_and_clamped_to_the_widest_bucket() {
    let graphs = || {
        vec![
            graph("init1", kind::INIT),
            graph("prefill2048", kind::PREFILL),
            graph("prefill4096", kind::PREFILL),
            graph("snapshot1", kind::SNAPSHOT),
            graph("decode1", kind::DECODE),
        ]
    };
    assert_eq!(package(graphs(), 4096).default_prefill_chunk(false), 4096);
    assert_eq!(package(graphs(), 8192).default_prefill_chunk(false), 4096);
    assert_eq!(package(graphs(), 1024).default_prefill_chunk(false), 1024);
    assert_eq!(package(graphs(), 0).default_prefill_chunk(false), 2048);
    assert_eq!(
        package(graphs(), 4096).default_prefill_chunk(true),
        128,
        "the reference layout keeps its measured narrow default"
    );

    let narrow = vec![
        graph("init1", kind::INIT),
        graph("prefill2048", kind::PREFILL),
        graph("decode1", kind::DECODE),
    ];
    assert_eq!(
        package(narrow, 4096).default_prefill_chunk(false),
        2048,
        "a chunk wider than every declared bucket cannot be staged"
    );
}

/// The prefill launches of a split ladder: `(graph, start, end)` for each
/// windowed entry, in launch order. `default_ladder_split` reads
/// `prefill_chunk()` itself, which is what the scoped cap changes.
fn prefill_windows(pkg: &PackageContracts, prompt_len: usize) -> Vec<(String, usize, usize)> {
    let (names, windows) =
        default_ladder_split(pkg, prompt_len, 1, 0).expect("the synthetic package splits");
    names
        .into_iter()
        .zip(windows)
        .filter_map(|(name, window)| window.map(|(start, end)| (name, start, end)))
        .collect()
}

/// The launches tile `0..prompt_len` in order, exactly once.
fn assert_tiles(launches: &[(String, usize, usize)], prompt_len: usize) {
    let mut at = 0;
    for (name, start, end) in launches {
        assert_eq!(*start, at, "{name} starts where the previous launch ended");
        assert!(end > start, "{name} stages at least one token");
        at = *end;
    }
    assert_eq!(at, prompt_len, "the ladder covers the whole prompt");
}

/// A joiner's scoped cap sizes only the ladder built inside the scope; the
/// boot chunk comes back when it ends.
#[test]
fn a_scoped_joiner_cap_changes_only_the_scoped_ladder() {
    let pkg = package(
        vec![
            graph("init1", kind::INIT),
            graph("prefill32", kind::PREFILL),
            graph("prefill64", kind::PREFILL),
            graph("prefill128", kind::PREFILL),
            graph("prefill1024", kind::PREFILL),
            graph("snapshot1", kind::SNAPSHOT),
            graph("decode1", kind::DECODE),
        ],
        0,
    );
    // No test pins the process-wide chunk, so the boot default is 128.
    assert_eq!(
        prefill_chunk(),
        128,
        "the suite must not pin the process-wide prefill chunk"
    );
    let unscoped = prefill_windows(&pkg, 200);
    assert_eq!(
        unscoped
            .iter()
            .map(|(name, _, _)| name.as_str())
            .collect::<Vec<_>>(),
        ["prefill128", "prefill128"],
        "outside the scope the boot chunk (128) sizes the ladder"
    );
    assert_tiles(&unscoped, 200);

    let scoped = with_prefill_chunk_cap(Some(64), || prefill_windows(&pkg, 200));
    assert!(
        scoped.iter().all(|(_, start, end)| end - start <= 64),
        "no scoped launch exceeds the joiner cap: {scoped:?}"
    );
    assert_eq!(
        scoped
            .iter()
            .map(|(name, _, _)| name.as_str())
            .collect::<Vec<_>>(),
        ["prefill64", "prefill64", "prefill64", "prefill32"],
        "the scoped selector takes the widest rung at or under 64"
    );
    assert_tiles(&scoped, 200);

    assert_eq!(
        prefill_chunk(),
        128,
        "the scoped cap must not leak into the process-wide chunk"
    );
    assert_eq!(
        prefill_windows(&pkg, 200),
        unscoped,
        "a fresh ladder after the scope is the boot ladder again"
    );
}

/// A joiner with a wide cap uses the package's own final rung directly.
#[test]
fn a_joiner_cap_uses_the_package_final_rung() {
    let pkg = package(
        vec![
            graph("init1", kind::INIT),
            graph("prefill128", kind::PREFILL),
            graph("prefill256", kind::PREFILL),
            graph("prefill1024", kind::PREFILL),
            graph("snapshot1", kind::SNAPSHOT),
            graph("decode1", kind::DECODE),
        ],
        0,
    );
    let launches = with_prefill_chunk_cap(Some(1024), || prefill_windows(&pkg, 200));
    assert_eq!(
        launches
            .iter()
            .map(|(name, _, _)| name.as_str())
            .collect::<Vec<_>>(),
        ["prefill256"],
        "the package's own final rung is the default: {launches:?}"
    );
    assert_eq!(
        launches.last().map(|(_, _, end)| *end),
        Some(200),
        "the final window covers the prompt end"
    );
    assert_tiles(&launches, 200);
}

/// The publisher ladder (the MTP prefill) chooses each chunk by name, so
/// its 129..256-token final chunk uses the package's `prefill256`.
#[test]
fn a_publisher_ladder_uses_prefill256() {
    let pkg = package(
        vec![
            graph("init1", kind::INIT),
            graph("prefill128", kind::PREFILL),
            graph("prefill256", kind::PREFILL),
            graph("prefill1024", kind::PREFILL),
            graph("snapshot1", kind::SNAPSHOT),
            graph("speculative1x1", kind::SPECULATIVE),
            graph("decode1", kind::DECODE),
        ],
        0,
    );
    let collect_prefills = |names: Vec<String>, windows: Vec<Option<(usize, usize)>>| {
        let prefills: Vec<(String, usize, usize)> = names
            .into_iter()
            .zip(windows)
            .filter_map(|(name, window)| {
                window
                    .map(|(start, end)| (name, start, end))
                    .filter(|(name, _, _)| name.starts_with("prefill"))
            })
            .collect();
        prefills
    };
    let (names, windows) =
        with_prefill_chunk_cap(Some(1024), || default_ladder_publisher(&pkg, 200, 2, 0))
            .expect("the synthetic publisher ladder builds");
    let prefills = collect_prefills(names, windows);
    assert_eq!(
        prefills
            .iter()
            .map(|(name, _, _)| name.as_str())
            .collect::<Vec<_>>(),
        ["prefill256"],
        "a 200-token final window uses the package's own rung: {prefills:?}"
    );
    assert_eq!(
        prefills.last().map(|(_, _, end)| *end),
        Some(200),
        "the final window covers the prompt end"
    );
    assert_tiles(&prefills, 200);

    // A remainder that already takes a measured-working rung is left alone.
    let (names, windows) =
        with_prefill_chunk_cap(Some(1024), || default_ladder_publisher(&pkg, 300, 2, 0))
            .expect("the publisher ladder builds");
    let prefills: Vec<(String, usize, usize)> = names
        .into_iter()
        .zip(windows)
        .filter_map(|(name, window)| {
            window
                .map(|(start, end)| (name, start, end))
                .filter(|(name, _, _)| name.starts_with("prefill"))
        })
        .collect();
    assert_eq!(
        prefills
            .iter()
            .map(|(name, _, _)| name.as_str())
            .collect::<Vec<_>>(),
        ["prefill1024"],
        "a 300-token remainder keeps its pre-change bucket"
    );
}

/// A publisher ladder for a cached prefix restores at the entry and leaves
/// exactly one checkpoint: the page boundary the finalizer will advertise.
/// The prompt-end snapshot is dropped, so the row that survives is the one
/// `prefix_store` names.
#[test]
fn a_publisher_resume_ladder_restores_at_the_store_boundary() {
    let pkg = package(
        vec![
            graph("init1", kind::INIT),
            graph("restore1", kind::RESTORE),
            graph("prefill128", kind::PREFILL),
            graph("snapshot1", kind::SNAPSHOT),
            graph("speculative1x1", kind::SPECULATIVE),
            graph("decode1", kind::DECODE),
        ],
        0,
    );
    let (names, windows) = with_prefill_chunk_cap(Some(1024), || {
        default_ladder_publisher_resume(&pkg, 64, 192, 1, 128)
    })
    .expect("the publisher resume ladder builds");
    assert_eq!(
        names[0], "restore1",
        "the init rung is the restore: {names:?}"
    );
    let prefills: Vec<(&str, Option<(usize, usize)>)> = names
        .iter()
        .zip(windows.iter().copied())
        .filter(|(name, _)| name.starts_with("prefill"))
        .map(|(name, window)| (name.as_str(), window))
        .collect();
    assert_eq!(
        prefills,
        [
            ("prefill128", Some((64, 128))),
            ("prefill128", Some((128, 192)))
        ],
        "every window is shifted by the prefix and covers the suffix: {names:?} {windows:?}"
    );
    let spec_at = names
        .iter()
        .position(|name| name.starts_with("speculative"))
        .expect("a speculative rung");
    let snapshots: Vec<usize> = names[..spec_at]
        .iter()
        .enumerate()
        .filter(|(_, name)| *name == "snapshot1")
        .map(|(at, _)| at)
        .collect();
    assert_eq!(
        snapshots.len(),
        1,
        "only the store checkpoint remains before the rounds: {names:?}"
    );
    assert_eq!(
        snapshots[0], 2,
        "the snapshot sits at the page boundary, after the first prefill: {names:?}"
    );

    // A fresh request with a store boundary has nothing to restore: it
    // stages `init` and keeps the single snapshot at the boundary.
    let (names, windows) = with_prefill_chunk_cap(Some(1024), || {
        default_ladder_publisher_resume(&pkg, 0, 192, 1, 128)
    })
    .expect("a fresh-store publisher ladder builds");
    assert_eq!(
        names[0], "init1",
        "a fresh request stages init rather than a restore: {names:?}"
    );
    assert!(
        names.iter().all(|name| !name.starts_with("restore")),
        "a fresh request has no state to restore: {names:?}"
    );
    let prefills: Vec<(&str, Option<(usize, usize)>)> = names
        .iter()
        .zip(windows.iter().copied())
        .filter(|(name, _)| name.starts_with("prefill"))
        .map(|(name, window)| (name.as_str(), window))
        .collect();
    assert_eq!(
        prefills,
        [
            ("prefill128", Some((0, 128))),
            ("prefill128", Some((128, 192)))
        ],
        "the fresh windows are unshifted and cover the prompt: {names:?} {windows:?}"
    );
    let spec_at = names
        .iter()
        .position(|name| name.starts_with("speculative"))
        .expect("a speculative rung");
    let snapshots: Vec<usize> = names[..spec_at]
        .iter()
        .enumerate()
        .filter(|(_, name)| *name == "snapshot1")
        .map(|(at, _)| at)
        .collect();
    assert_eq!(
        snapshots,
        vec![2],
        "a single snapshot sits at the store boundary, after the first prefill: {names:?}"
    );

    // A hit whose suffix leaves no new page takes no snapshot at all.
    let (names, windows) = with_prefill_chunk_cap(Some(1024), || {
        default_ladder_publisher_resume(&pkg, 64, 192, 1, 0)
    })
    .expect("a no-store resume ladder builds");
    assert_eq!(names[0], "restore1");
    assert!(
        names[..names
            .iter()
            .position(|name| name.starts_with("speculative"))
            .expect("a speculative rung")]
            .iter()
            .all(|name| name != "snapshot1"),
        "a short suffix may not advertise a checkpoint: {names:?}"
    );
    assert_eq!(
        windows[1],
        Some((64, 192)),
        "the suffix prefill still starts at the restored prefix"
    );
}

/// A fresh MTP lane with no reproducible page has nothing a snapshot row
/// could restore, so its prefill stages no snapshot: the dense session
/// ladder drops the same launch at split 0. Before this rule the reference
/// ladder was `init, prefill128, prefill128, prefill128, snapshot1`, and
/// the first speculative request of every boot instantiated that snapshot
/// on its own first-token path (`david/ember#603` c31660).
#[test]
fn a_fresh_mtp_lane_with_nothing_to_store_launches_no_snapshot() {
    let pkg = package(
        vec![
            graph("init1", kind::INIT),
            graph("prefill128", kind::PREFILL),
            graph("prefill256", kind::PREFILL),
            graph("prefill512", kind::PREFILL),
            graph("snapshot1", kind::SNAPSHOT),
            graph("restore1", kind::RESTORE),
            graph("decode1", kind::DECODE),
            graph("speculative1x1", kind::SPECULATIVE),
        ],
        0,
    );
    let (names, windows) =
        with_prefill_chunk_cap(Some(1024), || mtp_prefill_ladder(&pkg, 284, 0, 0, 0))
            .expect("a fresh non-storing ladder builds");
    assert!(
        names.iter().all(|name| !name.starts_with("snapshot")),
        "nothing can restore a prompt-end row on this lane: {names:?}"
    );
    assert_eq!(
        names,
        vec!["init1", "prefill512"],
        "the ladder keeps its admission and one prefill rung"
    );
    assert_eq!(windows.len(), names.len());

    // A boot that splits its prefill at --prefill-split keeps the
    // mid-prompt checkpoint (it is a page-whole store boundary); only the
    // closing snapshot, the one nothing can restore, is dropped.
    let (split, _) = with_prefill_chunk_cap(Some(1024), || mtp_prefill_ladder(&pkg, 284, 0, 0, 64))
        .expect("a split fresh ladder builds");
    assert_eq!(
        split.iter().filter(|name| *name == "snapshot1").count(),
        1,
        "the store-boundary checkpoint stays: {split:?}"
    );
    assert!(
        split
            .last()
            .is_some_and(|name| !name.starts_with("snapshot")),
        "the closing snapshot is dropped: {split:?}"
    );

    // A fresh lane that may store keeps the page-whole checkpoint the
    // resume builder left for it.
    let (names, _) =
        with_prefill_chunk_cap(Some(1024), || mtp_prefill_ladder(&pkg, 284, 0, 128, 0))
            .expect("a storing fresh ladder builds");
    assert_eq!(
        names.iter().filter(|name| *name == "snapshot1").count(),
        1,
        "the store boundary is the one checkpoint: {names:?}"
    );

    // A hit has already had its prompt-end snapshot dropped by the resume
    // builder; the rule leaves that shape alone.
    let (names, _) =
        with_prefill_chunk_cap(Some(1024), || mtp_prefill_ladder(&pkg, 284, 128, 0, 0))
            .expect("a hit ladder builds");
    assert_eq!(names[0], "restore1");
    assert!(
        names.iter().all(|name| !name.starts_with("snapshot")),
        "a short suffix takes no checkpoint: {names:?}"
    );
}

/// The prefill cut keeps the publisher's speculative eligibility rule. A
/// catalogue whose only kind-8 graph is the packed family was refused even
/// though `is_speculative_name` accepts that spelling: the cut needs a rung
/// beginning `speculative`. A `copy-speculative…` catalogue has no admitted
/// spec graph at all and keeps the builder's own refusal.
#[test]
fn mtp_prefill_ladder_refuses_catalogues_the_publisher_cut_cannot_name() {
    let packed = package(
        vec![
            graph("init1", kind::INIT),
            graph("prefill128", kind::PREFILL),
            graph("snapshot1", kind::SNAPSHOT),
            graph("packed-speculative1x8-drafts7-tokens8", kind::SPECULATIVE),
        ],
        0,
    );
    let err = with_prefill_chunk_cap(Some(1024), || mtp_prefill_ladder(&packed, 64, 0, 0, 0))
        .expect_err("a packed-only catalogue has no plain speculative rung");
    assert!(err.to_string().contains("no speculative launch"), "{err}");

    let copy = package(
        vec![
            graph("init1", kind::INIT),
            graph("prefill128", kind::PREFILL),
            graph("snapshot1", kind::SNAPSHOT),
            graph("copy-speculative1x8-drafts7-tokens8", kind::SPECULATIVE),
        ],
        0,
    );
    let err = with_prefill_chunk_cap(Some(1024), || mtp_prefill_ladder(&copy, 64, 0, 0, 0))
        .expect_err("copy-speculative is not an admitted speculative graph");
    assert!(err.to_string().contains("no speculative graph"), "{err}");
}
