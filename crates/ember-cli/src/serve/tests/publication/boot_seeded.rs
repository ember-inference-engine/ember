//! The `publication` boot_seeded tests; split out of `publication.rs` unchanged.
use super::*;

/// A boot-seeded ladder must make `ensure_built` a pure cache hit for every
/// width a valid first wave can launch. `replay_serving` has no CUDA session,
/// so a key miss would panic in `SessionSlot::deref`; reaching the seeded
/// executable proves the builder was never entered.
#[test]
fn every_captured_width_hits_the_boot_seeded_cache_without_building() {
    let mut serving = replay_serving(false, &[], false);
    for width in [2usize, 4, 8, 16, 32] {
        serving
            .contracts
            .model
            .graphs
            .push(ember_core::GraphContract {
                pending_token: None,
                name: format!("decode{width}"),
                kind: 5,
                state_rows_per_request: 1,
                draft_cursor_lag: None,
                inputs: Vec::new(),
            });
    }
    let rungs = crate::decode_ladder::rungs(&serving.contracts.model, 32, DecodeWave::Batched);
    assert_eq!(
        rungs.iter().map(|rung| rung.width).collect::<Vec<_>>(),
        vec![1, 2, 4, 8, 16, 32]
    );
    let buckets = crate::decode_ladder::boot_buckets(serving.contracts.max_sequence_tokens);
    // These graphs have no split/combine nodes, so every bucket has the
    // same empty plan and the boot seeds all of them.
    let plans = vec![crate::decode_ladder::BucketPlan::Empty; buckets.len()];
    let (build_index, seeded_buckets) =
        crate::decode_ladder::boot_plan(&buckets, &plans).expect("empty plans");
    assert_eq!(build_index, buckets.len() - 1);
    assert_eq!(seeded_buckets, buckets);
    let boot_pos = buckets[build_index];
    for rung in &rungs {
        let exec = 1_000 + rung.width as u64;
        // Use the production helper so the test and the boot cannot drift
        // on which live-row and bucket keys one executable covers.
        let boot = crate::decode_attn::Request::new(boot_pos, rung.live_rows[0]);
        for key in crate::decode_ladder::rung_keys(
            &rung.name,
            Some(boot),
            &rung.live_rows,
            &seeded_buckets,
        ) {
            serving.built.insert(key, exec);
        }
    }
    for lanes in 1..=32usize {
        // A wide wave launches as the package's exact widths, not as one
        // wider graph. Drive the same groups the serving path selects.
        for group in dense_graph_groups(&serving.contracts.model, lanes) {
            let name = decode_graph_for(&serving.contracts.model, group).expect("a decode graph");
            let width: usize = name
                .trim_start_matches("decode")
                .parse()
                .expect("numeric width");
            for bucket in &seeded_buckets {
                let request = crate::decode_attn::Request::new(*bucket, group);
                let exec = serving
                    .ensure_built(&name, false, Some(request), None)
                    .expect("a boot-seeded ladder hit");
                assert_eq!(
                    exec,
                    1_000 + width as u64,
                    "no cold build for {name} at {group} lanes in bucket {bucket}"
                );
            }
        }
    }
}

/// The restore pre-build seeds exactly the key the resume ladder's first
/// launch reads. `replay_serving` has no CUDA session, so a key miss in
/// `ensure_built` would panic in `SessionSlot::deref` when the builder
/// ran; returning the seeded executable proves the request path never
/// rebuilds what the boot instantiated.
#[test]
fn the_restore_prebuild_key_is_the_one_the_resume_launch_reads() {
    let mut serving = replay_serving(false, &[], false);
    serving.prefix_cache = true;
    serving
        .contracts
        .model
        .graphs
        .push(ember_core::GraphContract {
            pending_token: None,
            name: "restore1".to_string(),
            kind: crate::contract_stage::kind::RESTORE,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            inputs: Vec::new(),
        });
    let name = serving
        .restore_prebuild_target()
        .expect("a prefix-cache boot names its restore graph");
    assert_eq!(name, "restore1");
    // Seed the key exactly as the boot does, then read it back through the
    // production lookup the first resume takes: the restore launch reaches
    // `ensure_built` with no lane attention, no decode plan and no owned
    // rows (`prefill_launch`).
    let key = serving.restore_launch_key(&name);
    assert_eq!(key, "restore1");
    serving.built.insert(key, 7_001);
    let exec = serving
        .ensure_built(&name, false, None, None)
        .expect("the boot-seeded restore graph");
    assert_eq!(exec, 7_001, "the resume launch rebuilt the restore graph");
    // An MTP boot restores through `mtp_prefill_launch`, which reaches the
    // same graph with the same lane-less lookup; the seed key must agree
    // there too, or that boot pays the build inside its first cached turn.
    serving.mtp = true;
    assert_eq!(serving.restore_launch_key(&name), "restore1");
    serving.built.insert("restore1".to_string(), 7_002);
    let exec = serving
        .ensure_built(&name, false, None, None)
        .expect("the boot-seeded MTP restore graph");
    assert_eq!(
        exec, 7_002,
        "the MTP resume launch rebuilt the restore graph"
    );
}

/// The pre-build only exists where restores do: `--prefix-cache` (which
/// `--session-cache` implies), a contract boot, and a package that declares
/// a restore graph. `--mtp` is not a refusal: an MTP lane stores and
/// restores its publisher-resume row (`storable_span`, `prefix_store`) and
/// its resume ladder stages the same restore graph. Every other boot keeps
/// the lazy first-use build, exactly as before.
#[test]
fn the_restore_prebuild_targets_only_restoring_boots() {
    let mut serving = replay_serving(false, &[], false);
    // No restore graph: nothing to pre-instantiate even with the cache on.
    serving.prefix_cache = true;
    assert_eq!(serving.restore_prebuild_target(), None);
    serving
        .contracts
        .model
        .graphs
        .push(ember_core::GraphContract {
            pending_token: None,
            name: "restore1".to_string(),
            kind: crate::contract_stage::kind::RESTORE,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            inputs: Vec::new(),
        });
    assert_eq!(
        serving.restore_prebuild_target(),
        Some("restore1".to_string())
    );
    // An MTP boot stores and restores through the same rung, so it seeds.
    serving.mtp = true;
    assert_eq!(
        serving.restore_prebuild_target(),
        Some("restore1".to_string())
    );
    // A boot without any prefix cache cannot hit at all.
    serving.mtp = false;
    serving.prefix_cache = false;
    assert_eq!(serving.restore_prebuild_target(), None);
    // Only a contract boot runs the resume ladder that reads the seed.
    serving.prefix_cache = true;
    serving.contract = false;
    assert_eq!(serving.restore_prebuild_target(), None);
}

/// The joiner ladder's rungs are exactly the package's plain PREFILL
/// buckets whose own name is at or under the admission cap, and only a
/// continuous boot has any: the wave path keeps the boot chunk everywhere,
/// so there is no capped ladder to pre-instantiate. The `-no-mtp` twins are
/// not the capped ladder's names while plain rungs exist, so they are not
/// seeded (doubling the boot's resident graphs for nothing), and a cap above
/// `MAX_SEEDED_PREFILL_CHUNK` does not widen the set: the reference
/// package's wide rungs are the ones `docs/28` records as never finishing
/// instantiation, so they stay on the lazy first-use path.
#[test]
fn the_joiner_ladder_names_the_capped_prefill_buckets_of_continuous_boots() {
    let mut serving = replay_serving(false, &[], false);
    let prefill = |name: &str| ember_core::GraphContract {
        pending_token: None,
        name: name.to_string(),
        kind: crate::contract_stage::kind::PREFILL,
        state_rows_per_request: 1,
        draft_cursor_lag: None,
        inputs: Vec::new(),
    };
    for name in [
        "prefill128",
        "prefill512",
        "prefill1024",
        "prefill4096",
        "prefill128-no-mtp",
        "prefill1024-no-mtp",
    ] {
        serving.contracts.model.graphs.push(prefill(name));
    }
    // The replay package's own prefill64 sits under every cap here.
    // A wave boot names nothing: no lane of it runs under the cap.
    serving.admission_mode = crate::continuous::AdmissionMode::Wave;
    assert!(serving.joiner_prefill_ladder().is_empty());
    serving.admission_mode = crate::continuous::AdmissionMode::Continuous;
    serving.admission_prefill_chunk = 1024;
    assert_eq!(
        serving.joiner_prefill_ladder(),
        vec![
            (64, "prefill64".to_string()),
            (128, "prefill128".to_string()),
            (512, "prefill512".to_string()),
            (1024, "prefill1024".to_string()),
        ],
        "the capped ladder's rungs are the plain prefill buckets at or under the cap"
    );
    serving.admission_prefill_chunk = 128;
    assert_eq!(
        serving.joiner_prefill_ladder(),
        vec![
            (64, "prefill64".to_string()),
            (128, "prefill128".to_string()),
        ]
    );
    serving.admission_prefill_chunk = 4096;
    assert_eq!(
        serving
            .joiner_prefill_ladder()
            .iter()
            .map(|(_, name)| name.as_str())
            .collect::<Vec<_>>(),
        vec!["prefill64", "prefill128", "prefill512", "prefill1024"],
        "a cap above the seed bound must not widen the set: the twins and the \
             2,048-and-wider rungs stay lazy"
    );
}

/// The speculative ladder's target set, pinned against the measured gb202
/// catalog: the one-lane family a serving round can launch, under the
/// resolved policy's width ceiling and verification budget.
#[test]
fn the_speculative_ladder_targets_the_one_lane_family_of_an_mtp_boot() {
    let mut serving = replay_serving(false, &[], false);
    // A --no-mtp boot (or a package whose preflight refused) holds no
    // catalog and must keep every speculative graph lazy.
    assert!(
        serving.speculative_ladder().is_empty(),
        "a boot without an MTP catalog seeds nothing"
    );
    // With no CUDA session, this also proves an empty family never probes VRAM.
    serving.preinstantiate_speculative_ladder();
    serving.mtp = true;
    let catalog = mtp_seam_catalog();
    serving.mtp_policy = mtp_seam_policy(&catalog);
    serving.mtp_catalog = Some(catalog.clone());
    // The default policy's ceiling is the catalog's own max width, so the
    // family is every graph at the narrowest batch — exactly the shapes a
    // one-lane wave can launch — and nothing from a wider, padded batch.
    let narrowest = catalog
        .graphs()
        .iter()
        .map(|named| named.graph.batch)
        .min()
        .expect("the fixture declares speculative graphs");
    let expected: Vec<String> = catalog
        .graphs()
        .iter()
        .filter(|named| named.graph.batch == narrowest)
        .map(|named| named.name.clone())
        .collect();
    assert_eq!(serving.speculative_ladder(), expected);
    // A lower draft ceiling keeps exactly the shapes under it.
    serving.mtp_policy.draft_tokens = 2;
    assert_eq!(
        serving.speculative_ladder(),
        vec![
            "speculative1x1".to_string(),
            "speculative1x2".to_string(),
            "speculative1x3".to_string()
        ],
        "the width ceiling keeps the shapes above it lazy"
    );
    // A verification budget is a load-time catalog filter here too: an
    // over-budget shape stays lazy even under the full draft ceiling.
    serving.mtp_policy.draft_tokens = catalog.max_drafts();
    serving.mtp_policy.max_verification_tokens = 3;
    assert_eq!(
        serving.speculative_ladder(),
        vec![
            "speculative1x1".to_string(),
            "speculative1x2".to_string(),
            "speculative1x3".to_string()
        ],
        "an over-budget packed capacity stays lazy"
    );
    // A zero draft limit pins the boot to the width-one continuation.
    serving.mtp_policy.max_verification_tokens = 0;
    serving.mtp_policy.draft_tokens = 0;
    assert_eq!(
        serving.speculative_ladder(),
        vec!["speculative1x1".to_string()],
        "a zero draft limit seeds only the width-one continuation"
    );
}

/// The speculative seed's key is exactly the key the first speculative
/// round's `ensure_built` asks for, so that round never instantiates.
///
/// Before the seed, `built` held no speculative key on any boot: the
/// first speculative request after an `--mtp` boot entered the builder
/// inside its own round, the +0.419–0.891 s one-time term over its
/// steady-round model (`david/ember#603` c25905). `replay_serving` has no
/// CUDA session, so a key miss in `ensure_built` would panic in
/// `SessionSlot::deref` when the builder ran; every graph returning its
/// seeded executable proves the round finds the boot's graph and never
/// rebuilds it.
#[test]
fn the_first_speculative_round_hits_the_boot_seeded_cache_without_building() {
    let mut serving = replay_serving(false, &[], false);
    serving.mtp = true;
    let catalog = mtp_seam_catalog();
    serving.mtp_policy = mtp_seam_policy(&catalog);
    serving.mtp_catalog = Some(catalog);
    // Seed exactly as the boot does: every family graph under the launch
    // key the request path reads.
    let family = serving.speculative_ladder();
    assert!(
        family.contains(&"speculative1x6".to_string()),
        "the fixture's widest one-lane shape is in the seeded family"
    );
    for (index, name) in family.iter().enumerate() {
        let key = serving.speculative_launch_key(name);
        assert_eq!(key, *name, "a speculative launch reads the bare name");
        serving
            .built
            .insert(key, 7_100 + u64::try_from(index).expect("index"));
    }
    // Both spec launch sites (`run_mtp` and `stage_spec_wave`) reach
    // `ensure_built` with no lane attention, no decode plan and no owned
    // rows; this lookup is the first speculative round's.
    for (index, name) in family.iter().enumerate() {
        let exec = serving
            .ensure_built(name, false, None, None)
            .unwrap_or_else(|error| panic!("{name} left the boot-seeded cache: {error:#}"));
        assert_eq!(
            exec,
            7_100 + u64::try_from(index).expect("index"),
            "{name}: the first speculative round rebuilt the graph"
        );
    }
}

/// The joiner seed's key is exactly the key the capped launch's
/// `ensure_built` asks for, in both shapes the lane selector produces.
/// `replay_serving` has no CUDA session, so a key miss in `ensure_built`
/// would panic in `SessionSlot::deref` when the builder ran; returning the
/// seeded executable proves the first capped join never rebuilds what the
/// boot instantiated.
#[test]
fn the_joiner_ladder_seeds_the_keys_the_capped_launch_reads() {
    let mut serving = replay_serving(false, &[], false);
    serving.admission_mode = crate::continuous::AdmissionMode::Continuous;
    serving.admission_prefill_chunk = 64;
    let name = "prefill64";
    // The production selector the joiner's `prefill_launch` runs: lane
    // attention for a package that declares it, the plain form without.
    for lane_attn_available in [false, true] {
        serving.lane_attn_available = lane_attn_available;
        let lane = lane_prefill_selected(serving.lane_attn_available, true, name);
        let key = serving.joiner_prefill_launch_key(name);
        assert_eq!(
            key,
            if lane {
                format!("{name}#lane")
            } else {
                name.to_string()
            },
            "the seed key must spell the launch's key"
        );
        serving.built.insert(key, 9_001);
        let exec = serving
            .ensure_built(name, lane, None, None)
            .expect("the boot-seeded joiner rung");
        assert_eq!(
            exec, 9_001,
            "the capped launch rebuilt a rung the boot seeded (lane={lane})"
        );
    }
}

/// A package that ships no plain prefill rung (the Qwen3-0.6B dense shape)
/// seeds its `-no-mtp` twins: `prefill_buckets`' fallback is the capped
/// ladder's own bucket list, and the launch reads the same names and keys.
#[test]
fn a_twins_only_package_seeds_the_rungs_its_capped_ladder_launches() {
    let mut serving = replay_serving(false, &[], false);
    serving
        .contracts
        .model
        .graphs
        .retain(|graph| graph.kind != crate::contract_stage::kind::PREFILL);
    for name in ["prefill64-no-mtp", "prefill128-no-mtp"] {
        serving
            .contracts
            .model
            .graphs
            .push(ember_core::GraphContract {
                pending_token: None,
                name: name.to_string(),
                kind: crate::contract_stage::kind::PREFILL,
                state_rows_per_request: 1,
                draft_cursor_lag: None,
                inputs: Vec::new(),
            });
    }
    serving.admission_mode = crate::continuous::AdmissionMode::Continuous;
    serving.admission_prefill_chunk = 1024;
    assert_eq!(
        serving.joiner_prefill_ladder(),
        vec![
            (64, "prefill64-no-mtp".to_string()),
            (128, "prefill128-no-mtp".to_string()),
        ],
        "with no plain rung the twin is the ladder's bucket, so it is seeded"
    );
    for lane_attn_available in [false, true] {
        serving.lane_attn_available = lane_attn_available;
        let name = "prefill64-no-mtp";
        let lane = lane_prefill_selected(serving.lane_attn_available, true, name);
        let key = serving.joiner_prefill_launch_key(name);
        serving.built.insert(key, 9_002);
        let exec = serving
            .ensure_built(name, lane, None, None)
            .expect("the boot-seeded twins-only rung");
        assert_eq!(
            exec, 9_002,
            "the capped launch rebuilt a twins-only rung the boot seeded (lane={lane})"
        );
    }
}

/// A rung can serve several live-row counts: on a package with no narrower
/// width, `decode4` is selected for one, two and three lanes as well as
/// four. Every one of those keys must be a boot hit; seeding only the first
/// row leaves a sparse package's short first waves on the lazy builder.
#[test]
fn every_live_row_of_a_sparse_rung_hits_the_boot_seeded_cache_without_building() {
    let mut serving = replay_serving(false, &[], false);
    serving
        .contracts
        .model
        .graphs
        .retain(|graph| !graph.name.starts_with("decode"));
    serving
        .contracts
        .model
        .graphs
        .push(ember_core::GraphContract {
            pending_token: None,
            name: "decode4".to_string(),
            kind: 5,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            inputs: Vec::new(),
        });
    serving.max_batch = 4;
    serving.decode_graph = Some("decode4".to_string());

    let rungs = crate::decode_ladder::rungs(
        &serving.contracts.model,
        serving.max_batch,
        serving.decode_wave,
    );
    assert_eq!(rungs.len(), 1);
    assert_eq!(rungs[0].name, "decode4");
    assert_eq!(rungs[0].live_rows, vec![1, 2, 3, 4]);

    let buckets = crate::decode_ladder::boot_buckets(serving.contracts.max_sequence_tokens);
    // These graphs have no split/combine nodes, so every bucket has the
    // same empty plan and the boot seeds all of them.
    let plans = vec![crate::decode_ladder::BucketPlan::Empty; buckets.len()];
    let (build_index, seeded_buckets) =
        crate::decode_ladder::boot_plan(&buckets, &plans).expect("empty plans");
    let boot_pos = buckets[build_index];
    let boot = crate::decode_attn::Request::new(boot_pos, rungs[0].live_rows[0]);
    for key in crate::decode_ladder::rung_keys(
        &rungs[0].name,
        Some(boot),
        &rungs[0].live_rows,
        &seeded_buckets,
    ) {
        serving.built.insert(key, 1_004);
    }

    for lanes in 1..=serving.max_batch {
        for group in dense_graph_groups(&serving.contracts.model, lanes) {
            assert_eq!(group, lanes, "a lone decode4 keeps its live row count");
            for bucket in &seeded_buckets {
                let request = crate::decode_attn::Request::new(*bucket, group);
                let exec = serving
                    .ensure_built("decode4", false, Some(request), None)
                    .expect("a boot-seeded sparse-rung hit");
                assert_eq!(
                    exec, 1_004,
                    "no cold build for decode4 at {group} lanes in bucket {bucket}"
                );
            }
        }
    }
}

#[test]
fn split_speculative_ladder_seeds_proposal_and_verifiers_while_fused_default_unchanged() {
    let mut serving = replay_serving(false, &[], false);
    serving.mtp = true;
    serving.mtp_confidence = true;

    // 1. Fused-only catalog keeps `mtp_split_enabled == false`, leaves
    //    `speculative_ladder()` identical, and `split_round_graphs()` returns None.
    let fused = mtp_seam_catalog();
    let fused_policy = mtp_seam_policy(&fused);
    serving.mtp_policy = fused_policy;
    serving.mtp_catalog = Some(fused.clone());
    let fused_ladder = serving.speculative_ladder();
    assert!(!serving.mtp_split_enabled);
    assert!(!fused_ladder
        .iter()
        .any(|name| name.starts_with("packed-proposal")));
    let dummy_plan = crate::mtp_serve::RoundPlan {
        named: fused.graphs()[0].clone(),
        lengths: vec![Some(fused.graphs()[0].graph.width)],
        submitted: vec![0],
        total_rows: fused.graphs()[0].graph.width,
        width_reason: None,
        probe: false,
        ledger_decision: None,
    };
    assert!(serving.split_round_graphs(&fused, &dummy_plan).is_none());

    // 2. A/B split catalog seeds the narrowest split proposal + verify rungs
    //    plus width-1 continuation when `mtp_split_enabled == true`, and falls
    //    back to the fused ladder when `mtp_split_enabled == false`.
    let make_abi6 = |name: &str, device_prefix: bool| {
        let mut inputs: Vec<ember_core::ContractInput> = crate::mtp_serve::REQUIRED_INPUTS
            .iter()
            .filter(|required| {
                matches!(required.source, 15 | 2 | 3 | 4 | 6 | 29)
                    || (required.source == 14 && required.buffer == "page_tables")
            })
            .map(|required| ember_core::ContractInput {
                name: required.buffer.to_string(),
                source: required.source,
                indexing: required.indexing,
                value_offset: 0,
                padding: required.padding,
                tensor: None,
            })
            .collect();
        if device_prefix {
            inputs.push(ember_core::ContractInput {
                name: ember_core::contract::SPECULATIVE_PREFIX_LIMIT_BUFFER.to_string(),
                source: ember_core::contract::SPECULATIVE_PREFIX_LIMIT,
                indexing: 2,
                value_offset: 0,
                padding: 0,
                tensor: None,
            });
        } else {
            inputs.push(ember_core::ContractInput {
                name: "query_lengths".to_string(),
                source: 5,
                indexing: 2,
                value_offset: 0,
                padding: 0,
                tensor: None,
            });
        }
        ember_core::GraphContract {
            pending_token: None,
            name: name.to_string(),
            kind: crate::contract_stage::kind::SPECULATIVE,
            state_rows_per_request: 8,
            draft_cursor_lag: Some(0),
            inputs,
        }
    };
    let ab_model = ember_core::ModelContract {
        version: 4,
        vocabulary: 129_280,
        vision: Default::default(),
        cache: ember_core::CacheContract {
            page_tokens: 128,
            page_tables: vec![ember_core::PageTableView {
                buffer: "page_tables".to_string(),
                page_offset: 0,
            }],
            regions: 1,
        },
        frontend: Default::default(),
        audio: None,
        graphs: vec![
            make_abi6("speculative1x1", false),
            make_abi6("packed-speculative1x8-drafts7-tokens8", true),
            make_abi6("packed-speculative1x8-drafts3-tokens4", true),
            make_abi6("packed-proposal1x8-drafts7", true),
            make_abi6("packed-verify1x8-drafts7-tokens8", true),
            make_abi6("packed-verify1x8-drafts7-tokens4", true),
            make_abi6("packed-verify1x8-drafts7-tokens2", true),
        ],
    };
    let crate::mtp_serve::PackageEligibility::Eligible(ab_cat) =
        crate::mtp_serve::SpeculativeCatalog::classify(&ab_model)
    else {
        panic!("A/B split model must classify as eligible");
    };
    serving.mtp_policy = crate::mtp_serve::VerificationPolicy {
        draft_tokens: 7,
        max_verification_tokens: 0,
        adaptive: true,
        alpha: 1.0,
    };
    serving.mtp_catalog = Some(ab_cat.clone());
    serving.mtp_split_enabled = true;
    serving.contracts.model = ab_model;
    let seed_keys = |serving: &Serving| {
        serving
            .catalogue_seed_plan()
            .into_iter()
            .map(|seed| {
                assert!(seed.deferred);
                seed.key
            })
            .collect::<std::collections::BTreeSet<_>>()
    };
    let expected: std::collections::BTreeSet<_> = serving
        .contracts
        .model
        .graphs
        .iter()
        .map(|g| serving.speculative_launch_key(&g.name))
        .collect();
    assert_eq!(seed_keys(&serving), expected);

    let split_ladder = serving.speculative_ladder();
    assert_eq!(
        split_ladder,
        vec![
            "packed-proposal1x8-drafts7".to_string(),
            "packed-verify1x8-drafts7-tokens2".to_string(),
            "packed-verify1x8-drafts7-tokens4".to_string(),
            "packed-verify1x8-drafts7-tokens8".to_string(),
            "speculative1x1".to_string(),
        ]
    );
    let fused_anchor = ab_cat
        .graphs()
        .iter()
        .find(|g| g.name == "packed-speculative1x8-drafts7-tokens8")
        .expect("fused anchor")
        .clone();
    let ab_plan = crate::mtp_serve::RoundPlan {
        named: fused_anchor,
        lengths: vec![Some(8)],
        submitted: vec![0],
        total_rows: 8,
        width_reason: None,
        probe: false,
        ledger_decision: None,
    };
    let (proposal, verifiers) = serving
        .split_round_graphs(&ab_cat, &ab_plan)
        .expect("split_round_graphs resolves paired proposal + verifiers");
    assert_eq!(proposal.name, "packed-proposal1x8-drafts7");
    let packed: Vec<usize> = verifiers.iter().map(|v| v.graph.packed).collect();
    assert_eq!(packed, vec![2, 4, 8]);

    // Disabling split (as `EMBER_MTP_SPLIT=0` does) restores the fused ladder
    // and returns `None` from `split_round_graphs`.
    serving.mtp_split_enabled = false;
    let expected = ab_cat
        .graphs()
        .iter()
        .map(|g| serving.speculative_launch_key(&g.name))
        .collect();
    assert_eq!(seed_keys(&serving), expected);
    assert!(serving.split_round_graphs(&ab_cat, &ab_plan).is_none());
    assert!(serving
        .speculative_ladder()
        .iter()
        .all(|name| !name.starts_with("packed-proposal") && !name.starts_with("packed-verify")));
}

/// Regression for david/ember#998 (c91874): `Serving::wave_frame` (called by
/// `stage_split_spec_wave` on wave 1 of `serve --contract --max-batch 1` and
/// `--max-batch 4`) must compile and stage `packed-proposal{1,4}x8-drafts7`
/// through `CompiledSpecCache` and produce the exact same bytes as
/// `contract_stage::speculative_batch`.
#[test]
fn split_wave_frame_stages_c1_and_c4_proposals_via_compiled_cache() {
    let split_names = [
        "packed-speculative1x8-drafts7-tokens8",
        "packed-proposal1x8-drafts7",
        "packed-verify1x8-drafts7-tokens2",
        "packed-verify1x8-drafts7-tokens3",
        "packed-verify1x8-drafts7-tokens4",
        "packed-verify1x8-drafts7-tokens6",
        "packed-verify1x8-drafts7-tokens8",
        "packed-speculative4x8-drafts7-tokens32",
        "packed-proposal4x8-drafts7",
        "packed-verify4x8-drafts7-tokens5",
        "packed-verify4x8-drafts7-tokens8",
        "packed-verify4x8-drafts7-tokens13",
        "packed-verify4x8-drafts7-tokens20",
        "packed-verify4x8-drafts7-tokens32",
    ];
    let (mut pkg, plan) = crate::contract_spec::measured_packed_gb202(&split_names);
    pkg.model
        .graphs
        .retain(|g| split_names.contains(&g.name.as_str()));
    let crate::mtp_serve::PackageEligibility::Eligible(catalog) =
        crate::mtp_serve::SpeculativeCatalog::classify(&pkg.model)
    else {
        panic!("measured split package must classify as eligible");
    };

    let mut serving = replay_serving(false, &[], false);
    serving.contracts = pkg;
    serving.plan_override = Some(plan);
    serving.mtp = true;
    serving.mtp_confidence = true;
    serving.mtp_split_enabled = true;
    serving.mtp_policy = crate::mtp_serve::VerificationPolicy {
        draft_tokens: 7,
        max_verification_tokens: 0,
        adaptive: true,
        alpha: 1.0,
    };
    serving.mtp_catalog = Some(catalog.clone());

    // C1 wave 1 (`--contract --max-batch 1`): resolve split pair, build
    // `proposal_plan` (`packed-proposal1x8-drafts7`), and stage via `wave_frame`.
    let (mut c1_live, _, _) = mtp_advanced_live(41, 7, 512, &[]);
    c1_live.slot = 0;
    c1_live.pages = vec![3, 4];
    let c1_lane = c1_live.mtp.clone().unwrap();
    let fused_c1 = catalog
        .graphs()
        .iter()
        .find(|g| g.name == "packed-speculative1x8-drafts7-tokens8")
        .unwrap()
        .clone();
    let seed_c1 = crate::mtp_serve::RoundPlan {
        named: fused_c1,
        lengths: vec![Some(8)],
        submitted: vec![0],
        total_rows: 8,
        width_reason: None,
        probe: false,
        ledger_decision: None,
    };
    let (proposal_c1, verifiers_c1) = serving
        .split_round_graphs(&catalog, &seed_c1)
        .expect("C1 split pair resolves");
    assert_eq!(proposal_c1.name, "packed-proposal1x8-drafts7");
    assert_eq!(
        verifiers_c1
            .iter()
            .map(|v| v.graph.packed)
            .collect::<Vec<_>>(),
        vec![2, 3, 4, 6, 8]
    );
    let proposal_plan_c1 =
        Serving::split_proposal_plan(&proposal_c1, &seed_c1, std::slice::from_ref(&c1_lane));
    let exec_rows = catalog.execution_rows_for(&proposal_c1);
    let seq = serving.wave_sequence(std::slice::from_ref(&c1_lane));
    let (c1_frame, c1_report, c1_slot, _) = serving
        .wave_frame(
            &proposal_plan_c1,
            std::slice::from_ref(&c1_lane),
            std::slice::from_ref(&c1_live),
            exec_rows,
            seq,
        )
        .expect("C1 split wave_frame must stage packed-proposal1x8-drafts7 without aborting");
    assert_eq!(c1_report.graph, "packed-proposal1x8-drafts7");
    assert_eq!(c1_slot, crate::serve::mtp::wave_upload::PackedSlot::None);
    // CompiledSpecCache must have compiled & cached the split proposal (not
    // missed and fallen through to uncompiled staging).
    assert!(
        serving
            .wide_stage
            .has_compiled_spec("packed-proposal1x8-drafts7"),
        "CompiledSpecCache must compile and cache packed-proposal1x8-drafts7"
    );
    let plan_ref = serving.plan_override.as_ref().unwrap();
    let (ref_c1_frame, ref_c1_report) = crate::contract_stage::speculative_batch(
        &serving.contracts,
        plan_ref,
        "packed-proposal1x8-drafts7",
        &[crate::contract_stage::SpecStageLane {
            row: 0,
            slot: c1_live.slot,
            state_slot: crate::contract_stage::speculative_state_slot(c1_live.slot, exec_rows),
            generation: c1_lane.lane.generation,
            consumed: c1_lane.lane.consumed as i64,
            length: proposal_plan_c1.lengths[0].unwrap(),
            pending: c1_lane.lane.pending.map(i64::from).unwrap_or(-1),
            pages: &c1_live.pages,
            seed: c1_live.sampling.seed,
            top_k: c1_live.sampling.top_k,
            eos_count: c1_lane.device_eos_count(),
        }],
        seq,
        c1_live.budget,
        &c1_live.sampling,
        &serving.eos,
        exec_rows,
    )
    .expect("uncompiled speculative_batch stages packed-proposal1x8-drafts7");
    assert_eq!(c1_report.bytes, ref_c1_report.bytes);
    assert_eq!(c1_report.frame, ref_c1_report.frame);
    assert_eq!(c1_frame.writes, ref_c1_frame.writes);

    // C4 wave (`--contract --max-batch 4`): `packed-proposal4x8-drafts7`.
    let c4_lives: Vec<Live> = (0..4usize)
        .map(|slot| {
            let (mut l, _, _) = mtp_advanced_live(41 + slot, 7, 512, &[]);
            l.slot = slot as i64;
            l.pages = vec![10 + slot as i32, 20 + slot as i32];
            l
        })
        .collect();
    let c4_lanes: Vec<_> = c4_lives.iter().map(|l| l.mtp.clone().unwrap()).collect();
    let fused_c4 = catalog
        .graphs()
        .iter()
        .find(|g| g.name == "packed-speculative4x8-drafts7-tokens32")
        .unwrap()
        .clone();
    let seed_c4 = crate::mtp_serve::RoundPlan {
        named: fused_c4,
        lengths: vec![Some(8); 4],
        submitted: vec![0, 1, 2, 3],
        total_rows: 32,
        width_reason: None,
        probe: false,
        ledger_decision: None,
    };
    let (proposal_c4, verifiers_c4) = serving
        .split_round_graphs(&catalog, &seed_c4)
        .expect("C4 split pair resolves");
    assert_eq!(proposal_c4.name, "packed-proposal4x8-drafts7");
    assert_eq!(
        verifiers_c4
            .iter()
            .map(|v| v.graph.packed)
            .collect::<Vec<_>>(),
        vec![5, 8, 13, 20, 32]
    );
    let proposal_plan_c4 = Serving::split_proposal_plan(&proposal_c4, &seed_c4, &c4_lanes);
    let seq_c4 = serving.wave_sequence(&c4_lanes);
    let (_c4_frame, c4_report, _, _) = serving
        .wave_frame(&proposal_plan_c4, &c4_lanes, &c4_lives, exec_rows, seq_c4)
        .expect("C4 split wave_frame must stage packed-proposal4x8-drafts7 without aborting");
    assert_eq!(c4_report.graph, "packed-proposal4x8-drafts7");
    assert!(
        serving
            .wide_stage
            .has_compiled_spec("packed-proposal4x8-drafts7"),
        "CompiledSpecCache must compile and cache packed-proposal4x8-drafts7"
    );
}

#[test]
fn split_only_default_resolves_signed_target_rungs_before_and_after_a_row_cap() {
    use crate::mtp_serve::split_depth::SplitLaneInput;
    use crate::mtp_serve::{RoundCosts, VerificationPolicy};

    // Reshape the signed gb202 fixture as for the wave-frame staging test.
    // Width-one continuations are real launches, but are not the packing limit.
    let names = [
        "speculative1x1",
        "speculative4x1",
        "packed-proposal1x8-drafts7",
        "packed-verify1x8-drafts7-tokens2",
        "packed-verify1x8-drafts7-tokens8",
        "packed-proposal4x8-drafts7",
        "packed-verify4x8-drafts7-tokens8",
        "packed-verify4x8-drafts7-tokens16",
        "packed-speculative1x8-drafts7-tokens8",
    ];
    let (mut pkg, _) = crate::contract_spec::measured_packed_gb202(&names);
    // The original continuations share names with the reshaped contracts
    // but use the older binding layout. Keep only the reshaped rows.
    let original = pkg.model.graphs.len() - names.len();
    pkg.model.graphs.drain(..original);
    let classify = |model: &ember_core::ModelContract| {
        let crate::mtp_serve::PackageEligibility::Eligible(catalog) =
            crate::mtp_serve::SpeculativeCatalog::classify(model)
        else {
            panic!("expected an eligible ABI-6 catalog")
        };
        catalog
    };
    let both = classify(&pkg.model);
    // The unmatched B4 split family must not inflate a mixed package's policy,
    // including on a split-disabled boot.
    assert_eq!(
        VerificationPolicy::for_catalog(&both).max_verification_tokens,
        8
    );
    pkg.model
        .graphs
        .retain(|g| !g.name.starts_with("packed-speculative"));
    let catalog = classify(&pkg.model);
    let default = VerificationPolicy::for_catalog(&catalog);
    assert_eq!(default.max_verification_tokens, 16);
    let mut serving = replay_serving(false, &[], false);
    serving.mtp_split_enabled = true;
    serving.mtp_confidence = true;
    for (n, cap, target_rungs) in [
        (1, 16, &[2, 8][..]),
        (4, 16, &[8, 16][..]),
        (4, 8, &[8][..]),
    ] {
        serving.mtp_policy = VerificationPolicy {
            max_verification_tokens: cap,
            ..default
        };
        let lanes: Vec<_> = (0..n)
            .map(|slot| {
                let (mut lane, _) = mtp_seam_lane(slot as i64 + 1, 41, 7, 512, 4096);
                lane.skipped = crate::mtp_cohort::MAX_COHORT_SKIP_ROUNDS;
                lane
            })
            .collect();
        let plan = catalog
            .plan_with_costs(&lanes, &serving.mtp_policy, &RoundCosts::default())
            .expect("every lane has a legal draft-bearing anchor");
        assert_eq!(plan.submitted.len(), n);
        let (proposal, verifiers) = serving.split_round_graph_refs(&catalog, &plan).unwrap();
        assert_eq!(proposal.name, format!("packed-proposal{n}x8-drafts7"));
        assert_eq!(
            verifiers.iter().map(|v| v.graph.packed).collect::<Vec<_>>(),
            target_rungs
        );
        let inputs: Vec<_> = lanes
            .iter()
            .enumerate()
            .map(|(slot, lane)| SplitLaneInput {
                slot,
                generation: lane.lane.generation,
                ceiling: 8,
                confidence: &[0.9; 7],
            })
            .collect();
        let choice = serving
            .mtp_split_depth
            .choose_verify_graph(n, &inputs, &verifiers);
        assert_eq!(
            verifiers[choice.index].name,
            format!(
                "packed-verify{n}x8-drafts7-tokens{}",
                target_rungs.last().copied().unwrap()
            )
        );
    }
}
