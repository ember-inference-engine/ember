//! The prefill ladder of a package that declares `TERMINAL_PREFILL` graphs.
use super::prefill_chunk_tests::{graph, package};
use super::{
    capacity_of, default_ladder_split, fit_prefill_windows, is_ladder_prefill,
    is_narrow_ladder_prefill, kind, prefill_buckets, terminal_39dbfb93_contract,
    with_prefill_chunk_cap, with_prefill_chunk_caps, CompiledContractCache, PackageContracts,
    TERMINAL_PREFILL_MIN_TOKENS,
};
use ember_core::{GraphContract, LoadPlan};

const WIDTHS: [usize; 7] = [256, 512, 1024, 2048, 4096, 6144, 8192];

/// An upstream terminal export: `prefill128` has no twin (the catalog's
/// terminal window is 128), every wider rung is an encoder-only `prefill<cap>`
/// with a full `terminal_prefill<cap>` twin, and the piped 8,192 rung is
/// encoder-only too.
fn terminal_export(suffix: &str) -> Vec<GraphContract> {
    let mut graphs = vec![
        graph("init1", kind::INIT),
        graph(&format!("prefill128{suffix}"), kind::PREFILL),
    ];
    for width in WIDTHS {
        graphs.push(graph(&format!("prefill{width}{suffix}"), kind::PREFILL));
        graphs.push(graph(
            &format!("terminal_prefill{width}{suffix}"),
            kind::TERMINAL_PREFILL,
        ));
    }
    graphs.push(graph(&format!("prefill8192-pipe{suffix}"), kind::PREFILL));
    graphs.push(graph("snapshot1", kind::SNAPSHOT));
    graphs.push(graph("decode1", kind::DECODE));
    graphs
}

fn rungs(prefix: &str, suffix: &str) -> Vec<(usize, String)> {
    std::iter::once((128, format!("prefill128{suffix}")))
        .chain(WIDTHS.map(|width| (width, format!("{prefix}{width}{suffix}"))))
        .collect()
}

#[test]
fn a_terminal_prefill_name_declares_its_capacity() {
    assert_eq!(capacity_of("terminal_prefill8192"), Some(8192));
    assert_eq!(capacity_of("terminal_prefill256-no-mtp"), Some(256));
    assert_eq!(capacity_of("prefill1024"), Some(1024));
    assert_eq!(capacity_of("terminal_decode1"), None);
}

#[test]
fn cp4_terminals_alone_do_not_enable_serial_deferral_or_displace_a_piped_rung() {
    let pkg = package(
        vec![
            graph("prefill128", kind::PREFILL),
            graph("prefill8192-pipe", kind::PREFILL),
            graph("cp4_terminal_prefill2048", kind::TERMINAL_PREFILL),
            graph("cp4_terminal_prefill4096-no-mtp", kind::TERMINAL_PREFILL),
        ],
        8192,
    );
    let graphs = &pkg.model.graphs;
    let mut cache = CompiledContractCache::default();
    cache.ensure_ready(&pkg, &named_plan());
    assert!(!cache.has_terminals());
    assert!(is_ladder_prefill(graphs, &graphs[1]));
    let expected = [
        (128, "prefill128".to_owned()),
        (8192, "prefill8192-pipe".to_owned()),
    ];
    assert_eq!(prefill_buckets(graphs), expected);
    assert_eq!(cache.buckets(false), expected);
    for (idx, capacity) in [(2, 2048), (3, 4096)] {
        assert_eq!(cache.prefill_capacity_by_idx(idx), Some(capacity));
        assert!(!is_ladder_prefill(graphs, &graphs[idx]));
        assert!(super::is_sampling_prefill(graphs, &graphs[idx]));
    }
}

/// Every bucket wider than 128 is the terminal twin; the encoder-only graphs
/// and the piped rung are never a rung, with or without MTP twins.
#[test]
fn a_terminal_export_ladders_on_its_terminal_twins() {
    for suffix in ["", "-no-mtp"] {
        let graphs = terminal_export(suffix);
        assert_eq!(prefill_buckets(&graphs), rungs("terminal_prefill", suffix));
        for graph in &graphs {
            let rung =
                graph.kind == kind::TERMINAL_PREFILL || graph.name == format!("prefill128{suffix}");
            assert_eq!(is_ladder_prefill(&graphs, graph), rung, "{}", graph.name);
        }
    }
}

/// A plan with no buffers: every graph stages the width its name declares.
fn named_plan() -> LoadPlan {
    LoadPlan {
        reservations: Vec::new(),
        allocations: Vec::new(),
        model_bytes: 0,
        stored_bytes: 0,
        modules: 0,
        kernels: 0,
        graphs: 0,
        concurrency: 1,
        state_pool_bytes: 0,
        scheduler_buffers: 0,
        buffers: Vec::new(),
        violations: Vec::new(),
        notes: Vec::new(),
    }
}

/// The `39dbfb93` export's signed graph contracts.
fn real_export() -> PackageContracts {
    let mut pkg = package(Vec::new(), 8192);
    pkg.model = terminal_39dbfb93_contract();
    pkg
}

type Ladder = (Vec<String>, Vec<Option<(usize, usize)>>);

/// The production ladder of one request: the dense split ladder, then the
/// staging pass every ladder goes through (`fit_prefill_windows`).
fn staged(
    pkg: &PackageContracts,
    prompt_len: usize,
    split: usize,
    cap: usize,
    media: bool,
) -> Ladder {
    with_prefill_chunk_cap(Some(cap), || {
        let (names, windows) =
            default_ladder_split(pkg, prompt_len, 1, split).expect("the export ladders");
        let names: Vec<&str> = names.iter().map(String::as_str).collect();
        let fitted =
            fit_prefill_windows(pkg, &named_plan(), &names, &windows, prompt_len, 0, media)
                .expect("the ladder fits");
        (fitted.names, fitted.windows)
    })
}

fn launches((names, windows): &Ladder) -> Vec<(&str, usize, usize)> {
    names
        .iter()
        .zip(windows)
        .filter_map(|(name, window)| window.map(|(start, end)| (name.as_str(), start, end)))
        .collect()
}

fn contract<'a>(pkg: &'a PackageContracts, name: &str) -> &'a GraphContract {
    pkg.model
        .graphs
        .iter()
        .find(|graph| graph.name == name)
        .expect("a declared graph")
}

/// Review 5185 BLOCKER 3: the chunk cap is raised to the export's 8,192, so
/// the wide rungs are actually selected. On the real `39dbfb93` contract a
/// prompt that fits one rung is one terminal launch; a longer one runs
/// encoder-only `prefill<cap>` chunks and closes with a terminal chunk of at
/// least 129 rows, the upstream schedule.
#[test]
fn the_real_terminal_export_defers_to_one_terminal_chunk() {
    let pkg = real_export();
    let cases: [(usize, &[(&str, usize, usize)]); 5] = [
        (100, &[("prefill128", 0, 100)]),
        (200, &[("terminal_prefill256", 0, 200)]),
        (5000, &[("terminal_prefill5120", 0, 5000)]),
        (
            8300,
            &[
                ("prefill8192", 0, 8171),
                ("terminal_prefill256", 8171, 8300),
            ],
        ),
        (
            20_000,
            &[
                ("prefill8192", 0, 8192),
                ("prefill8192", 8192, 16_384),
                ("terminal_prefill4096", 16_384, 20_000),
            ],
        ),
    ];
    for (prompt_len, expected) in cases {
        let ladder = staged(&pkg, prompt_len, 0, 8192, false);
        assert_eq!(launches(&ladder), expected, "{prompt_len}");
        // Only prefill launches change: init, the prompt-end snapshot and the
        // closing snapshot (the budget-1 ladder has no decode).
        let others: Vec<&str> = ladder
            .0
            .iter()
            .zip(&ladder.1)
            .filter(|(_, window)| window.is_none())
            .map(|(name, _)| name.as_str())
            .collect();
        assert_eq!(others, ["init1", "snapshot1", "snapshot1"], "{prompt_len}");
        let (last, start, end) = *launches(&ladder).last().unwrap();
        assert_eq!(end, prompt_len);
        assert!(is_ladder_prefill(&pkg.model.graphs, contract(&pkg, last)));
        if launches(&ladder).len() > 1 {
            assert!(end - start >= TERMINAL_PREFILL_MIN_TOKENS, "{prompt_len}");
        }
    }
}

/// The cap is the widest window the ladder chose. At 256 a 300-token prompt
/// is `prefill256` for 171 rows, then `terminal_prefill256` for 129; at the
/// default 128 no window reaches the 129-row minimum, so every launch stays
/// the complete `prefill128`.
#[test]
fn the_chunk_cap_bounds_every_deferred_chunk() {
    let pkg = real_export();
    let ladder = staged(&pkg, 300, 0, 256, false);
    assert_eq!(
        launches(&ladder),
        [("prefill256", 0, 171), ("terminal_prefill256", 171, 300)]
    );
    let ladder = staged(&pkg, 20_000, 0, 128, false);
    let at_128 = launches(&ladder);
    assert_eq!(at_128.len(), 157);
    assert!(at_128.iter().all(|(name, _, _)| *name == "prefill128"));
    // 4,100 at 1,024: the fifth chunk stops 129 rows short of the end.
    let ladder = staged(&pkg, 4100, 0, 1024, false);
    assert_eq!(
        launches(&ladder),
        [
            ("prefill1024", 0, 1024),
            ("prefill1024", 1024, 2048),
            ("prefill1024", 2048, 3072),
            ("prefill1024", 3072, 3971),
            ("terminal_prefill256", 3971, 4100),
        ]
    );
}

/// A snapshot ends a segment: the state it checkpoints must be complete, so
/// the chunk before it is terminal and the deferral restarts after it.
#[test]
fn a_snapshot_closes_a_deferred_segment() {
    let pkg = real_export();
    let ladder = staged(&pkg, 9000, 8300, 8192, false);
    assert_eq!(
        launches(&ladder),
        [
            ("prefill8192", 0, 8171),
            ("terminal_prefill256", 8171, 8300),
            ("terminal_prefill1024", 8300, 9000),
        ]
    );
    let snapshot = ladder
        .0
        .iter()
        .position(|name| name == "snapshot1")
        .unwrap();
    assert_eq!(ladder.0[snapshot - 1], "terminal_prefill256");
    assert_eq!(ladder.0[snapshot + 1], "terminal_prefill1024");
}

/// A package that ships only the `-no-mtp` variant defers within it.
#[test]
fn a_no_mtp_export_defers_within_its_variant() {
    let mut pkg = real_export();
    pkg.model
        .graphs
        .retain(|graph| !kind::is_prefill(graph.kind) || graph.name.ends_with("-no-mtp"));
    let ladder = staged(&pkg, 8300, 0, 8192, false);
    assert_eq!(
        launches(&ladder),
        [
            ("prefill8192-no-mtp", 0, 8171),
            ("terminal_prefill256-no-mtp", 8171, 8300),
        ]
    );
}

/// Custom ladders need not use maximal chunks. Re-cutting four windows into
/// two must move the untouched snapshot, mixed-variant and discontinuous
/// segments along with their windows, then still re-cut the final segment.
#[test]
fn a_shortened_segment_preserves_every_following_segment() {
    let pkg = real_export();
    let input = [
        ("restore1", None),
        ("terminal_prefill512", Some((100, 612))),
        ("prefill128", Some((612, 620))),
        ("prefill128", Some((620, 630))),
        ("prefill128", Some((630, 640))),
        ("snapshot1", None),
        ("terminal_prefill256", Some((640, 800))),
        ("terminal_prefill256-no-mtp", Some((800, 960))),
        ("snapshot1", None),
        ("terminal_prefill256", Some((960, 1120))),
        ("terminal_prefill256", Some((1121, 1280))),
        ("snapshot1", None),
        ("terminal_prefill256", Some((1280, 1536))),
        ("prefill128", Some((1536, 1580))),
        ("decode1", None),
    ];
    let (names, windows): (Vec<_>, Vec<_>) = input.into_iter().unzip();
    let fitted =
        fit_prefill_windows(&pkg, &named_plan(), &names, &windows, 1580, 100, false).unwrap();
    let expected = [
        ("restore1", None),
        ("prefill512", Some((100, 511))),
        ("terminal_prefill256", Some((511, 640))),
        ("snapshot1", None),
        ("terminal_prefill256", Some((640, 800))),
        ("terminal_prefill256-no-mtp", Some((800, 960))),
        ("snapshot1", None),
        ("terminal_prefill256", Some((960, 1120))),
        ("terminal_prefill256", Some((1121, 1280))),
        ("snapshot1", None),
        ("prefill256", Some((1280, 1451))),
        ("terminal_prefill256", Some((1451, 1580))),
        ("decode1", None),
    ];
    let (expected_names, expected_windows): (Vec<_>, Vec<_>) = expected.into_iter().unzip();
    assert_eq!(fitted.names, expected_names);
    assert_eq!(fitted.windows, expected_windows);
}

/// Media ladders keep every launch complete; so does a package with no
/// terminal graph, whose fitted ladder is unchanged.
#[test]
fn the_deferral_leaves_other_ladders_unchanged() {
    let pkg = real_export();
    let media = staged(&pkg, 20_000, 0, 8192, true);
    assert!(launches(&media)
        .iter()
        .all(|(name, _, _)| is_ladder_prefill(&pkg.model.graphs, contract(&pkg, name))));

    let graphs: Vec<GraphContract> = terminal_export("")
        .into_iter()
        .filter(|graph| graph.kind != kind::TERMINAL_PREFILL)
        .collect();
    let plain = package(graphs, 8192);
    for prompt_len in [100, 300, 8300, 20_000] {
        let (names, windows) = with_prefill_chunk_cap(Some(8192), || {
            default_ladder_split(&plain, prompt_len, 1, 0).unwrap()
        });
        assert_eq!(
            staged(&plain, prompt_len, 0, 8192, false),
            (names, windows),
            "{prompt_len}"
        );
    }
}

/// A package with no terminal graph keeps every ordinary rung, the piped one
/// included.
#[test]
fn a_package_without_terminal_graphs_keeps_its_buckets() {
    let graphs: Vec<GraphContract> = terminal_export("")
        .into_iter()
        .filter(|graph| graph.kind != kind::TERMINAL_PREFILL)
        .collect();
    let mut expected = rungs("prefill", "");
    expected.push((8192, "prefill8192-pipe".to_string()));
    expected.sort();
    assert_eq!(prefill_buckets(&graphs), expected);
    assert!(graphs
        .iter()
        .filter(|graph| graph.kind == kind::PREFILL)
        .all(|graph| is_ladder_prefill(&graphs, graph)));
}

/// Multi-request packed prefill graphs (`packed_prefill*`,
/// `terminal_packed_prefill*`) have a tighter per-request query ceiling (e.g.
/// 1,024 on `32x4096`) and sort lexicographically before `terminal_prefill*`
/// of the same total capacity. Single-lane fallback bucketing
/// (`fit_prefill_windows`) and `is_ladder_prefill` must never select them
/// (Ember #998 c94987).
#[test]
fn single_lane_fallback_buckets_never_pick_packed_prefill_graphs() {
    let mut graphs = terminal_export("");
    // Insert packed cohort graphs whose total token buffer is 4096 (same as
    // `terminal_prefill4096`), plus a narrow 512-token single-lane graph that
    // forces `fit_prefill_windows` to search `build_buckets()` for a 2048-row
    // single-request window.
    graphs.push(graph("packed_prefill32x4096", kind::PREFILL));
    graphs.push(graph(
        "terminal_packed_prefill32x4096",
        kind::TERMINAL_PREFILL,
    ));
    graphs.push(graph("packed_prefill8x1024-no-mtp", kind::PREFILL));
    graphs.push(graph(
        "terminal_packed_prefill8x1024-no-mtp",
        kind::TERMINAL_PREFILL,
    ));

    for packed in [
        "packed_prefill32x4096",
        "terminal_packed_prefill32x4096",
        "packed_prefill8x1024-no-mtp",
        "terminal_packed_prefill8x1024-no-mtp",
    ] {
        let g = graphs
            .iter()
            .find(|g| g.name == packed)
            .expect("packed graph present");
        assert!(
            !is_ladder_prefill(&graphs, g),
            "{packed} must not qualify as a single-lane ladder rung"
        );
    }
    assert!(
        prefill_buckets(&graphs)
            .iter()
            .all(|(_, name)| !crate::prefill_policy::is_packed_prefill(name)),
        "prefill_buckets must exclude multi-request packed graphs"
    );

    // Build a package where `terminal_prefill4096` and
    // `terminal_packed_prefill32x4096` both bind the shared 4096-token buffer,
    // and force fallback by requesting a 2048-token window on `prefill128`
    // (bound to a 128-token buffer). Without the `is_packed_prefill` guard,
    // `terminal_packed_prefill32x4096` sorts before `terminal_prefill4096` at
    // capacity 4096 and gets selected for a 2048-row single-request window.
    let mut pkg_narrow = package(
        vec![
            graph("init1", kind::INIT),
            graph("prefill128", kind::PREFILL),
            graph("prefill4096", kind::PREFILL),
            graph("terminal_prefill4096", kind::TERMINAL_PREFILL),
            graph("packed_prefill32x4096", kind::PREFILL),
            graph("terminal_packed_prefill32x4096", kind::TERMINAL_PREFILL),
            graph("decode1", kind::DECODE),
        ],
        4096,
    );
    for g in &mut pkg_narrow.model.graphs {
        if !kind::is_prefill(g.kind) {
            continue;
        }
        let buf = if g.name == "prefill128" {
            "narrow_tokens"
        } else {
            "token_ids"
        };
        g.inputs.push(ember_core::ContractInput {
            name: buf.to_string(),
            source: 7,
            indexing: ember_core::stage_contract::indexing::PACKED_TOKEN,
            value_offset: 0,
            padding: 0,
            tensor: None,
        });
    }
    let mut plan_narrow = named_plan();
    plan_narrow.buffers.push(ember_core::plan::BufferBinding {
        name: "token_ids".to_string(),
        capacity: 4096 * 8,
        dtype: "int64".to_string(),
        shape: vec![4096],
        device: None,
        offset: None,
        arena_selector: None,
    });
    plan_narrow.buffers.push(ember_core::plan::BufferBinding {
        name: "narrow_tokens".to_string(),
        capacity: 128 * 8,
        dtype: "int64".to_string(),
        shape: vec![128],
        device: None,
        offset: None,
        arena_selector: None,
    });
    let fitted = fit_prefill_windows(
        &pkg_narrow,
        &plan_narrow,
        &["prefill128"],
        &[Some((0, 2048))],
        2048,
        0,
        false,
    )
    .expect("fit_prefill_windows succeeds");
    assert_eq!(fitted.names.len(), 1);
    assert!(
        !crate::prefill_policy::is_packed_prefill(&fitted.names[0]),
        "fallback selected packed graph {} instead of single-lane rung",
        fitted.names[0]
    );
    assert_eq!(fitted.names[0], "terminal_prefill4096");
}

/// Neither co-execution family can replace ordinary single-lane captures in
/// the ladder, fallback or deferral, including the sampling terminal family.
#[test]
fn coexec_prefill_graphs_are_excluded_from_ladder_and_terminal_selection() {
    let mut pkg = package(
        vec![
            graph("init1", kind::INIT),
            graph("prefill128", kind::PREFILL),
            graph("coexec_prefill512", kind::PREFILL),
            graph("coexec_prefill2048", kind::PREFILL),
            graph("coexec_prefill2048-no-mtp", kind::PREFILL),
            graph("coexec_terminal_prefill512", kind::TERMINAL_PREFILL),
            graph("coexec_terminal_prefill1024-no-mtp", kind::TERMINAL_PREFILL),
            graph("cp4_prefill4096", kind::PREFILL),
            graph("cp4_prefill16384", kind::PREFILL),
            graph("cp4_terminal_prefill2048", kind::TERMINAL_PREFILL),
            graph("cp4_terminal_prefill4096-no-mtp", kind::TERMINAL_PREFILL),
            graph("cp2_prefill8192", kind::PREFILL),
            graph("cp2_prefill8192-no-mtp", kind::PREFILL),
            graph("coexec_cp2_prefill2048", kind::PREFILL),
            graph("coexec_cp2_prefill2048-no-mtp", kind::PREFILL),
            graph("narrow-coexec_cp2_prefill2048", kind::PREFILL),
            graph("prefill512", kind::PREFILL),
            graph("terminal_prefill512", kind::TERMINAL_PREFILL),
            graph("prefill2048", kind::PREFILL),
            graph("terminal_prefill2048", kind::TERMINAL_PREFILL),
            graph("decode1", kind::DECODE),
        ],
        2048,
    );
    for g in &mut pkg.model.graphs {
        if !kind::is_prefill(g.kind) {
            continue;
        }
        let buf = if g.name == "prefill128" {
            "narrow_tokens"
        } else {
            "token_ids"
        };
        g.inputs.push(ember_core::ContractInput {
            name: buf.to_string(),
            source: 7,
            indexing: ember_core::stage_contract::indexing::PACKED_TOKEN,
            value_offset: 0,
            padding: 0,
            tensor: None,
        });
    }
    let graphs = &pkg.model.graphs;
    for coexec in [
        "coexec_prefill512",
        "coexec_prefill2048",
        "coexec_prefill2048-no-mtp",
        "coexec_terminal_prefill512",
        "coexec_terminal_prefill1024-no-mtp",
        "cp4_prefill4096",
        "cp4_prefill16384",
        "cp4_terminal_prefill2048",
        "cp4_terminal_prefill4096-no-mtp",
        "cp2_prefill8192",
        "cp2_prefill8192-no-mtp",
        "coexec_cp2_prefill2048",
        "coexec_cp2_prefill2048-no-mtp",
        "narrow-coexec_cp2_prefill2048",
    ] {
        let g = graphs.iter().find(|g| g.name == coexec).unwrap();
        assert!(
            !is_ladder_prefill(graphs, g),
            "{coexec} must never qualify as is_ladder_prefill"
        );
        assert!(!is_narrow_ladder_prefill(graphs, g), "{coexec}");
    }
    let buckets = prefill_buckets(graphs);
    assert!(
        buckets.iter().all(|(_, name)| {
            !crate::prefill_policy::is_coexec_prefill(name)
                && !crate::prefill_policy::is_cp_prefill(name)
        }),
        "prefill_buckets must exclude coexec_prefill* and cp*_prefill*: {buckets:?}"
    );
    let mut plan = named_plan();
    plan.buffers.push(ember_core::plan::BufferBinding {
        name: "token_ids".to_string(),
        capacity: 2048 * 8,
        dtype: "int64".to_string(),
        shape: vec![2048],
        device: None,
        offset: None,
        arena_selector: None,
    });
    plan.buffers.push(ember_core::plan::BufferBinding {
        name: "narrow_tokens".to_string(),
        capacity: 128 * 8,
        dtype: "int64".to_string(),
        shape: vec![128],
        device: None,
        offset: None,
        arena_selector: None,
    });
    // Force fallback by requesting a 512-token window on `prefill128` (bound to
    // the 128-token buffer). All remaining graphs share the 2048-token buffer,
    // so without excluding `coexec_prefill*` from `is_ladder_prefill`,
    // `coexec_prefill2048` would sort alphabetically ahead of
    // `terminal_prefill2048` at capacity 2048.
    let fitted = fit_prefill_windows(
        &pkg,
        &plan,
        &["prefill128"],
        &[Some((0, 512))],
        512,
        0,
        false,
    )
    .expect("fit_prefill_windows succeeds");
    assert_eq!(
        fitted.names,
        vec!["terminal_prefill2048"],
        "coexec_prefill* must never outrank terminal_prefill* in fallback selection"
    );
}

#[test]
fn coexec_terminal_prefill_alone_does_not_make_legacy_piped_rungs_encoder_only() {
    let pkg = package(
        vec![
            graph("prefill8192-pipe", kind::PREFILL),
            graph("coexec_terminal_prefill512", kind::TERMINAL_PREFILL),
        ],
        8192,
    );
    let graphs = &pkg.model.graphs;
    assert!(is_ladder_prefill(graphs, &graphs[0]));
    let mut cache = CompiledContractCache::default();
    cache.ensure_ready(&pkg, &named_plan());
    assert!(!cache.has_terminals());
    assert_eq!(
        cache.named_prefill_buckets(),
        &[(8192, "prefill8192-pipe".to_string())]
    );
}

/// Dual-cap deferral (`terminal_cap = 2048`, `encoder_cap = 4096`) upgrades
/// non-terminal `EncoderOnly` chunks to `prefill4096` while keeping every
/// closing terminal chunk `<= 2048` (preserving `HeteroSplit` overlap) and
/// avoiding over-padding `2049..=4096` tails into `prefill4096`.
#[test]
fn dual_cap_encoder_widening_keeps_terminal_capped_and_matches_cached_path() {
    let pkg = real_export();
    let plan = named_plan();
    let mut cache = CompiledContractCache::default();
    cache.ensure_ready(&pkg, &plan);

    let staged_dual = |prompt_len: usize, split: usize| -> (Ladder, Ladder) {
        with_prefill_chunk_caps(Some(2048), Some(4096), || {
            let (names, windows) =
                default_ladder_split(&pkg, prompt_len, 1, split).expect("the export ladders");
            let name_refs: Vec<&str> = names.iter().map(String::as_str).collect();
            let fitted_indexed =
                fit_prefill_windows(&pkg, &plan, &name_refs, &windows, prompt_len, 0, false)
                    .expect("indexed fit");
            let mut cached_names = names.clone();
            let mut cached_windows = windows.clone();
            super::terminal::defer_to_terminal_cached(
                &pkg,
                &cache,
                &mut cached_names,
                &mut cached_windows,
                false,
            );
            (
                (fitted_indexed.names, fitted_indexed.windows),
                (cached_names, cached_windows),
            )
        })
    };

    // 1. 17,792-token shared head: 4 x prefill4096 + 1 x terminal_prefill2048 (5 vs 9 launches).
    let (idx_17792, cache_17792) = staged_dual(17_792, 0);
    assert_eq!(
        launches(&idx_17792),
        [
            ("prefill4096", 0, 4096),
            ("prefill4096", 4096, 8192),
            ("prefill4096", 8192, 12_288),
            ("prefill4096", 12_288, 16_384),
            ("terminal_prefill2048", 16_384, 17_792),
        ]
    );
    assert_eq!(idx_17792, cache_17792, "indexed vs cached parity (17792)");

    // 2. 19,200-token cold prompt: 4 x prefill4096 + prefill2048 + terminal_prefill1024 (6 vs 10).
    let (idx_19200, cache_19200) = staged_dual(19_200, 0);
    assert_eq!(
        launches(&idx_19200),
        [
            ("prefill4096", 0, 4096),
            ("prefill4096", 4096, 8192),
            ("prefill4096", 8192, 12_288),
            ("prefill4096", 12_288, 16_384),
            ("prefill2048", 16_384, 18_432),
            ("terminal_prefill1024", 18_432, 19_200),
        ]
    );
    assert_eq!(idx_19200, cache_19200, "indexed vs cached parity (19200)");

    // 3. 2,816-token prompt (2049..=4096): stays prefill2048 + terminal_prefill1024 (no 4096 pad).
    let (idx_2816, cache_2816) = staged_dual(2_816, 0);
    assert_eq!(
        launches(&idx_2816),
        [
            ("prefill2048", 0, 2048),
            ("terminal_prefill1024", 2048, 2816),
        ]
    );
    assert_eq!(idx_2816, cache_2816, "indexed vs cached parity (2816)");

    // 4. 4,096-token boundary: prefill2048 + terminal_prefill2048 (closing chunk <= 2048).
    let (idx_4096, cache_4096) = staged_dual(4_096, 0);
    assert_eq!(
        launches(&idx_4096),
        [
            ("prefill2048", 0, 2048),
            ("terminal_prefill2048", 2048, 4096),
        ]
    );
    assert_eq!(idx_4096, cache_4096, "indexed vs cached parity (4096)");

    // 5. 4,200-token boundary (> 2 * cap): prefill4096 (0..4071) + terminal_prefill256 (4071..4200).
    let (idx_4200, cache_4200) = staged_dual(4_200, 0);
    assert_eq!(
        launches(&idx_4200),
        [
            ("prefill4096", 0, 4071),
            ("terminal_prefill256", 4071, 4200),
        ]
    );
    assert_eq!(idx_4200, cache_4200, "indexed vs cached parity (4200)");

    // 6. <= 2,048 tokens: single terminal launch unchanged.
    let (idx_1500, cache_1500) = staged_dual(1_500, 0);
    assert_eq!(launches(&idx_1500), [("terminal_prefill2048", 0, 1500)]);
    assert_eq!(idx_1500, cache_1500, "indexed vs cached parity (1500)");

    // 7. Split-snapshot boundary at 17,792 inside a 19,200 prompt: snapshot1
    // still lands immediately after a complete terminal_prefill2048.
    let (idx_split, cache_split) = staged_dual(19_200, 17_792);
    assert_eq!(
        launches(&idx_split),
        [
            ("prefill4096", 0, 4096),
            ("prefill4096", 4096, 8192),
            ("prefill4096", 8192, 12_288),
            ("prefill4096", 12_288, 16_384),
            ("terminal_prefill2048", 16_384, 17_792),
            ("terminal_prefill2048", 17_792, 19_200),
        ]
    );
    let snap = idx_split
        .0
        .iter()
        .position(|name| name == "snapshot1")
        .expect("split snapshot");
    assert_eq!(idx_split.0[snap - 1], "terminal_prefill2048");
    assert_eq!(idx_split.0[snap + 1], "terminal_prefill2048");
    assert_eq!(idx_split, cache_split, "indexed vs cached parity (split)");
}

/// Nested `with_prefill_chunk_cap` clears any outer encoder cap override (so
/// media ladders or inner scoped builders never inherit a wider encoder cap),
/// and restores both caps on scope exit.
#[test]
fn nested_with_prefill_chunk_cap_clears_encoder_override_and_restores_on_exit() {
    let pkg = real_export();
    with_prefill_chunk_caps(Some(2048), Some(4096), || {
        // Inner `with_prefill_chunk_cap` must stay capped at 2048 for encoder chunks too.
        let inner = staged(&pkg, 10_000, 0, 2048, false);
        assert!(
            launches(&inner)
                .iter()
                .all(|(name, start, end)| end - start <= 2048 && *name != "prefill4096"),
            "inner scope leaked encoder cap: {:?}",
            launches(&inner)
        );
        // After inner exits, outer encoder cap (4096) is restored.
        let (names, windows) = default_ladder_split(&pkg, 10_000, 1, 0).expect("outer ladder");
        let name_refs: Vec<&str> = names.iter().map(String::as_str).collect();
        let outer =
            fit_prefill_windows(&pkg, &named_plan(), &name_refs, &windows, 10_000, 0, false)
                .expect("outer fit");
        let outer_ladder = (outer.names, outer.windows);
        let outer_launches = launches(&outer_ladder);
        assert_eq!(outer_launches[0], ("prefill4096", 0, 4096));
        assert_eq!(outer_launches[1], ("prefill4096", 4096, 8192));
        assert_eq!(outer_launches[2], ("terminal_prefill2048", 8192, 10_000));
    });
}

/// A terminal export whose widest declared `EncoderOnly` graph is smaller than
/// `encoder_cap` clamps safely to the widest declared encoder graph rather than
/// failing lookup.
#[test]
fn dual_cap_clamps_to_widest_declared_encoder_graph() {
    let mut graphs = terminal_export("");
    graphs.retain(|g| !kind::is_prefill(g.kind) || capacity_of(&g.name).is_some_and(|c| c <= 2048));
    let pkg = package(graphs, 4096);
    let plan = named_plan();
    let mut cache = CompiledContractCache::default();
    cache.ensure_ready(&pkg, &plan);

    with_prefill_chunk_caps(Some(1024), Some(4096), || {
        let (names, windows) = default_ladder_split(&pkg, 6_000, 1, 0).expect("ladder");
        let name_refs: Vec<&str> = names.iter().map(String::as_str).collect();
        let fitted = fit_prefill_windows(&pkg, &plan, &name_refs, &windows, 6_000, 0, false)
            .expect("clamped fit");
        let mut cached_names = names.clone();
        let mut cached_windows = windows.clone();
        super::terminal::defer_to_terminal_cached(
            &pkg,
            &cache,
            &mut cached_names,
            &mut cached_windows,
            false,
        );
        // Widest declared encoder graph is prefill2048, so 6,000 clamps to 2048
        // encoder chunks + <=1024 closing terminal launch.
        let fitted_ladder = (fitted.names.clone(), fitted.windows.clone());
        let got = launches(&fitted_ladder);
        assert_eq!(
            got,
            [
                ("prefill2048", 0, 2048),
                ("prefill2048", 2048, 4096),
                ("prefill1024", 4096, 5120),
                ("terminal_prefill1024", 5120, 6000),
            ]
        );
        assert_eq!(
            (fitted.names, fitted.windows),
            (cached_names, cached_windows)
        );
    });
}
