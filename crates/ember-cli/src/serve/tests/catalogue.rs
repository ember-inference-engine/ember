//! The catalogue seed's planning and ready-flag tests: the real gb202 catalogue
//! and the shared replay serving live here so `serve.rs` stays under the
//! file-size guard's ceiling.

use super::*;

/// The signed gb202 catalogue: the reference package's graph set (init,
/// snapshot and restore twins, every prefill rung and its `-no-mtp` twin,
/// the decode widths, the speculative shapes and the vision buckets). The
/// seed is a property of this list, so the test reads the real one.
fn catalogue_contracts() -> crate::contract_stage::PackageContracts {
    const RAW: &[u8] = include_bytes!("../../../../../fixtures/gb202-manifest.bin");
    let meta = ember_core::Metadata::parse(RAW, u64::MAX).expect("gb202 manifest");
    crate::contract_stage::PackageContracts {
        path: std::path::PathBuf::from("/test/gb202"),
        model: meta.model_contract().expect("gb202 model contract"),
        frontend: Default::default(),
        max_sequence_tokens: 248_320,
        serving_page_tokens: 128,
        serving_concurrency: 32,
        serving_model_id: "gb202-replay".to_string(),
        serving_snapshots: 32,
        prefill_chunk_size: 4096,
    }
}

/// A replay serving on the real signed catalogue, with the boot's own
/// prefill chunk (4096) and wave width (32) so the ladders it plans are the
/// measured boot's.
pub(super) fn catalogue_serving(mtp: bool) -> Serving {
    let mut serving = replay_serving(false, &[], false);
    serving.contracts = catalogue_contracts();
    serving.max_tokens = serving.contracts.max_sequence_tokens;
    serving.page_tokens = 128;
    serving.prefill_chunk = 4096;
    // The reference boot leaves `--prefill-split` at its 0 default, so its
    // MTP ladder has one prompt-end checkpoint, not a mid-prompt one.
    serving.prefill_split = 0;
    serving.max_batch = 32;
    serving.decode_wave = DecodeWave::Batched;
    // The reference package exports no `attn_prefill_kernel`; the boot
    // line says so and the selector takes the paged kernel.
    serving.lane_attn_available = false;
    serving.mtp = mtp;
    if mtp {
        let catalog = mtp_seam_catalog();
        serving.mtp_policy = mtp_seam_policy(&catalog);
        serving.mtp_catalog = Some(catalog);
    }
    serving
}

/// The budget order is the ticket's: the one-lane speculative family the
/// controller opens with, then `resume*`, then the state widths, then
/// `prefill4096` (the 21k prompt's opening rung) and the other prefill rungs,
/// then the wider speculative shapes, then vision/audio.
#[test]
fn the_catalogue_seed_prioritises_state_then_prefill_4096() {
    use crate::serve::ladder::SeedPriority;
    let serving = catalogue_serving(true);
    let plan = serving.catalogue_seed_plan();
    assert!(plan.len() > 10, "the gb202 catalogue is not tiny");
    assert!(
        plan.windows(2)
            .all(|pair| pair[0].priority <= pair[1].priority),
        "the plan is in one band order: {:?}",
        plan.iter()
            .map(|seed| (seed.priority, seed.name.as_str()))
            .collect::<Vec<_>>()
    );
    let first_prefill = plan
        .iter()
        .position(|seed| seed.priority == SeedPriority::Prefill)
        .expect("the catalogue declares prefill rungs");
    assert_eq!(
        plan[first_prefill].name, "prefill4096",
        "the 4k rung a 21k first prompt names leads the prefill family"
    );
    let first_state = plan
        .iter()
        .position(|seed| seed.priority == SeedPriority::State)
        .expect("the catalogue declares state rungs");
    assert!(
        plan[..first_state].iter().all(|seed| {
            matches!(
                seed.priority,
                SeedPriority::SpecStart | SeedPriority::Resume
            )
        }),
        "only the one-lane speculative family and resume* precede the state widths"
    );
    assert!(
        plan[first_state..first_prefill]
            .iter()
            .all(|seed| seed.priority == SeedPriority::State),
        "every state width sits between resume* and the prefill rungs"
    );
    assert!(
        plan.iter()
            .find(|seed| seed.priority == SeedPriority::Media)
            .is_some_and(|seed| seed.name.starts_with("vision") || seed.name.starts_with("audio")),
        "a vision/audio graph opens the media band"
    );
}

/// A budget that cannot hold the whole catalogue still seeds every state
/// graph and `prefill4096`; the rest is counted lazy rather than refused as
/// one batch. The ledger is the production fit rule; the prices are
/// synthetic so the test does not need a device.
#[test]
fn a_small_catalogue_budget_seeds_state_and_prefill_4096_then_stops() {
    use crate::serve::ladder::{catalogue_graph_bytes, SeedLedger, SeedPriority};
    let serving = catalogue_serving(true);
    let plan = serving.catalogue_seed_plan();
    // The tier-one pass walks only its own tier, exactly as `seed_catalogue`
    // filters the plan.
    let tier: Vec<&crate::serve::ladder::CatalogueSeed> =
        plan.iter().filter(|seed| !seed.deferred).collect();
    let margin = 2u64 << 30;
    let state_count = tier
        .iter()
        .filter(|seed| seed.priority == SeedPriority::State)
        .count() as u64;
    // A state graph is 1 MiB, `prefill4096` is 16 MiB, and every other
    // graph is a wide 8 MiB rung. The budget holds the state family, the
    // 4k rung, and 4 MiB spare, so no other prefill or rest graph fits.
    let price = |seed: &crate::serve::ladder::CatalogueSeed| match seed.priority {
        SeedPriority::Resume | SeedPriority::State => 1 << 20,
        SeedPriority::Prefill if seed.prefill_width == Some(4096) => 16 << 20,
        _ => 8 << 20,
    };
    let free = margin + state_count * (1 << 20) + (16 << 20) + (4 << 20);
    let mut ledger = SeedLedger::new(free, margin);
    let mut fitted: Vec<&crate::serve::ladder::CatalogueSeed> = Vec::new();
    let mut lazy = 0usize;
    for seed in &tier {
        if ledger.spend(price(seed)) {
            fitted.push(seed);
        } else {
            lazy += 1;
        }
    }
    assert_eq!(
        fitted
            .iter()
            .filter(|seed| seed.priority == SeedPriority::State)
            .count(),
        state_count as usize,
        "every state graph fits first"
    );
    assert!(
        fitted.iter().any(|seed| seed.name == "prefill4096"),
        "the 4k rung fits after the state family"
    );
    assert!(
        fitted
            .iter()
            .all(|seed| matches!(seed.priority, SeedPriority::State | SeedPriority::Prefill)),
        "no rest, media or resume graph is in the tier-one budget: {:?}",
        fitted
            .iter()
            .map(|seed| (seed.priority, seed.name.as_str()))
            .collect::<Vec<_>>()
    );
    assert!(lazy > 0, "the synthetic budget leaves a partial catalogue");
    // The real estimator prices the 15-node state graphs far below the old
    // flat 64 MiB floor that refused every graph on the card.
    assert_eq!(catalogue_graph_bytes(15), 60 << 10);
    assert!(catalogue_graph_bytes(4_024) < 1 << 24);
    // The status renders the partial seed honestly: not ready, with the
    // counts and the memory reason a client needs.
    let status = GraphSeedStatus::new(plan.len() as u64);
    status.set(fitted.len() as u64, lazy as u64, SeedRefusal::Memory);
    let report = status.report();
    assert!(!report.ready);
    assert_eq!(report.seeded, fitted.len() as u64);
    assert_eq!(report.lazy, lazy as u64);
    assert_eq!(report.reason, "memory");
}

/// `graphs_ready` is true only when the lazy count is zero. The health body
/// always carries the counts and the reason: a world front merges the rank
/// bodies, and a body that dropped them when ready could not be merged.
#[test]
fn graphs_ready_is_true_only_when_the_lazy_set_is_empty() {
    let status = GraphSeedStatus::new(3);
    let report = status.report();
    assert!(!report.ready);
    assert_eq!(
        (report.seeded, report.lazy, report.reason),
        (0, 3, "deferred")
    );
    let body: serde_json::Value = serde_json::from_str(&health_ok_body_with(
        EngramResidentCounters::default(),
        report,
    ))
    .expect("the route writes JSON");
    assert_eq!(body["graphs_ready"], serde_json::json!(false));
    assert_eq!(body["graphs_seeded"], serde_json::json!(0));
    assert_eq!(body["graphs_lazy"], serde_json::json!(3));
    assert_eq!(body["graphs_lazy_reason"], serde_json::json!("deferred"));

    status.set(2, 1, SeedRefusal::Memory);
    let partial = status.report();
    assert!(!partial.ready);
    assert_eq!((partial.seeded, partial.lazy), (2, 1));
    assert_eq!(partial.reason, "memory");

    status.set(3, 0, SeedRefusal::Memory);
    let complete = status.report();
    assert!(complete.ready, "no catalogue graph is left lazy");
    assert_eq!(complete.reason, "none");
    let body: serde_json::Value = serde_json::from_str(&health_ok_body_with(
        EngramResidentCounters::default(),
        complete,
    ))
    .expect("the route writes JSON");
    assert_eq!(body["graphs_ready"], serde_json::json!(true));
    assert_eq!(body["graphs_seeded"], serde_json::json!(3));
    assert_eq!(body["graphs_lazy"], serde_json::json!(0));
    assert_eq!(body["graphs_lazy_reason"], serde_json::json!("none"));
}

/// One `/health` probe must see one `set`'s `(seeded, lazy)` pair, so that
/// `seeded + lazy` is the catalogue plan total the world front compares
/// exactly. The writer stores `seeded` then `lazy`; `report` used to load
/// `lazy` then `seeded`, so a report landing between the two stores carried
/// the new seeded count beside the old lazy count and the sum could be off by
/// one. This spins one writer through every `k` while the reader checks every
/// report; before the counts were packed into one word, the reader saw a torn
/// pair (e.g. `seeded 15 + lazy 986 != 1000`). Two counts per `set` now share
/// one atomic load, so the loop is bounded by reports, not by luck.
#[test]
fn a_seed_report_is_one_sets_pair() {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;

    const TOTAL: u64 = 1_000;
    const REPORTS: u64 = 1_000_000;
    let status = Arc::new(GraphSeedStatus::new(TOTAL));
    let stop = Arc::new(AtomicBool::new(false));
    let (ready, written) = std::sync::mpsc::sync_channel(0);
    let writer = {
        let status = Arc::clone(&status);
        let stop = Arc::clone(&stop);
        std::thread::spawn(move || {
            status.set(0, TOTAL, SeedRefusal::Deferred);
            ready.send(()).expect("reader waiting for first write");
            let mut k = 1;
            while !stop.load(Ordering::Relaxed) {
                status.set(k, TOTAL - k, SeedRefusal::Deferred);
                k = if k == TOTAL { 0 } else { k + 1 };
            }
        })
    };
    written.recv().expect("first write");
    let mut observed = 0u64;
    let mut torn = None;
    while observed < REPORTS {
        let report = status.report();
        if report.seeded + report.lazy != TOTAL || report.ready != (report.lazy == 0) {
            torn = Some(report);
            break;
        }
        observed += 1;
    }
    stop.store(true, Ordering::Relaxed);
    writer.join().expect("the writer stops");
    if let Some(report) = torn {
        panic!(
            "report {observed} saw a torn pair: seeded {} + lazy {} != {TOTAL}",
            report.seeded, report.lazy
        );
    }
    assert_eq!(observed, REPORTS);
    let end = status.report();
    assert_eq!(end.seeded + end.lazy, TOTAL, "the last set's pair is whole");
    assert_eq!(end.ready, end.lazy == 0);
}

/// The pre-`/health` tier is the state rungs a first turn names (the init
/// choices, one snapshot, the prebuilt restore) and the 4k rung: the boot
/// budget moved rank-local alternatives, `resume*`, the other prefill rungs,
/// vision/audio and every speculative shape behind `/health`.
#[test]
fn the_pre_health_tier_is_the_first_turn_state_and_prefill_4096() {
    use crate::contract_stage::kind;
    let serving = catalogue_serving(true);
    let graphs = &serving.contracts.model.graphs;
    let plan = serving.catalogue_seed_plan();
    let first: Vec<&str> = plan
        .iter()
        .filter(|seed| !seed.deferred)
        .map(|seed| seed.name.as_str())
        .collect();
    assert!(!first.is_empty(), "the first tier is not empty");
    assert!(
        first.len() <= 10,
        "the pre-`/health` tier stays inside the boot budget: {first:?}"
    );
    for name in &first {
        let state = graphs.iter().any(|graph| {
            graph.name == *name && matches!(graph.kind, kind::INIT | kind::SNAPSHOT | kind::RESTORE)
        });
        assert!(
            state || name.starts_with("prefill4096"),
            "only the first-turn state rungs and the 4k rung stay before /health: {name}"
        );
    }
    assert!(
        first.contains(&"init1"),
        "the publisher's init rung: {first:?}"
    );
    assert!(
        first.iter().any(|name| name.starts_with("snapshot")),
        "the ladder's one snapshot stays before /health: {first:?}"
    );
    assert!(
        first.iter().any(|name| name.starts_with("restore")),
        "the resume ladder's restore stays before /health: {first:?}"
    );
    assert!(
        first.iter().any(|name| name.starts_with("prefill4096")),
        "the 21k prompt's opening rung stays before /health: {first:?}"
    );

    let deferred: Vec<&str> = plan
        .iter()
        .filter(|seed| seed.deferred)
        .map(|seed| seed.name.as_str())
        .collect();
    assert!(
        !deferred.iter().any(|name| name.starts_with("init")),
        "the reference rank-local INIT is already in tier one: {deferred:?}"
    );
    assert!(
        deferred.iter().any(|name| name.starts_with("resume")),
        "resume graphs seed after /health: {deferred:?}"
    );
    assert!(
        deferred
            .iter()
            .any(|name| name.starts_with("prefill") && !name.starts_with("prefill4096")),
        "the other prefill rungs seed after /health: {deferred:?}"
    );
    assert!(
        deferred.iter().any(|name| name.starts_with("speculative")),
        "every speculative shape seeds after /health: {deferred:?}"
    );
    let vision: Vec<&str> = graphs
        .iter()
        .filter(|graph| graph.kind == kind::VISION)
        .map(|graph| graph.name.as_str())
        .collect();
    assert!(
        !vision.is_empty(),
        "the reference catalogue declares vision"
    );
    assert!(
        vision.iter().all(|name| deferred.contains(name)),
        "the vision tower seeds after /health: {deferred:?}"
    );
}

/// The boot line repeats the same counts `/health` serves; the GPU ticket
/// compares the two without translating. The tier's own new-graph count is
/// named separately so `73 new` cannot be read as the catalogue total.
#[test]
fn the_boot_line_repeats_the_health_counts() {
    let partial = GraphsReady {
        ready: false,
        seeded: 19,
        lazy: 124,
        reason: "deferred",
    };
    let line = catalogue_seed_line("tier 1", 6, partial, "; 1.0 MiB resident", 1.2);
    for needle in [
        "tier 1",
        "6 new graph(s)",
        "graphs_seeded 19",
        "graphs_lazy 124",
        "graphs_lazy_reason deferred",
    ] {
        assert!(line.contains(needle), "the line omits {needle:?}: {line}");
    }
    let complete = GraphsReady {
        ready: true,
        seeded: 143,
        lazy: 0,
        reason: "none",
    };
    let line = catalogue_seed_line("tier 2", 124, complete, "", 25.0);
    for needle in [
        "graphs_seeded 143",
        "graphs_lazy 0",
        "graphs_lazy_reason none",
    ] {
        assert!(line.contains(needle), "the line omits {needle:?}: {line}");
    }
}

#[test]
fn catalogue_keeps_distinct_state_selectors_and_encoder_only_prefill() {
    use crate::contract_stage::kind;
    let mut serving = replay_serving(false, &[], false);
    serving.contracts.model.graphs = vec![
        transfer_graph("init8-no-mtp", kind::INIT),
        transfer_graph("init1", kind::INIT),
        transfer_graph("init", kind::INIT),
        transfer_graph("init4", kind::INIT),
        transfer_graph("snapshot2-no-mtp", kind::SNAPSHOT),
        transfer_graph("snapshot16-no-mtp", kind::SNAPSHOT),
        transfer_graph("snapshot8-no-mtp", kind::SNAPSHOT),
        transfer_graph("restore1x8", kind::RESTORE),
        transfer_graph("restore1x2", kind::RESTORE),
        transfer_graph("restore1-no-mtp", kind::RESTORE),
        transfer_graph("prefill4096", kind::PREFILL),
        transfer_graph("terminal_prefill4096", kind::TERMINAL_PREFILL),
    ];
    let plan = serving.catalogue_seed_plan();
    let tier = |name: &str| plan.iter().find(|s| s.name == name).map(|s| s.deferred);
    for name in ["init8-no-mtp", "init1", "snapshot2-no-mtp", "restore1x2"] {
        assert_eq!(tier(name), Some(false), "{name}");
    }
    for name in ["init", "snapshot16-no-mtp"] {
        assert_eq!(tier(name), Some(true), "{name}");
    }
    for name in ["init4", "snapshot8-no-mtp", "restore1x8", "restore1-no-mtp"] {
        assert_eq!(tier(name), None, "{name}");
    }
    for name in ["prefill4096", "terminal_prefill4096"] {
        assert!(tier(name).is_some(), "text deferral needs {name}");
    }
}

/// The deferred pass orders the graphs a first request is most likely to
/// name first: the one-lane speculative family the controller opens with,
/// `resume*`, the remaining state widths, the prefill rungs by size, the
/// wider speculative shapes, then everything else, and vision/audio last.
#[test]
fn the_deferred_tier_is_ordered_by_likely_first_use() {
    use crate::contract_stage::kind;
    use crate::serve::ladder::SeedPriority;
    let mut serving = catalogue_serving(true);
    // A distinct rank-local INIT exercises the deferred state band.
    serving
        .contracts
        .model
        .graphs
        .push(transfer_graph("init", kind::INIT));
    let plan = serving.catalogue_seed_plan();
    let deferred: Vec<&crate::serve::ladder::CatalogueSeed> =
        plan.iter().filter(|seed| seed.deferred).collect();
    assert!(!deferred.is_empty(), "the deferred tier is the rest");
    assert!(
        deferred
            .windows(2)
            .all(|pair| pair[0].priority <= pair[1].priority),
        "the deferred tier is in one band order: {:?}",
        deferred
            .iter()
            .map(|seed| (seed.priority, seed.name.as_str()))
            .collect::<Vec<_>>()
    );
    assert_eq!(
        deferred[0].priority,
        SeedPriority::SpecStart,
        "the one-lane family the controller opens with leads the pass"
    );
    let family = serving.speculative_ladder();
    assert!(!family.is_empty(), "the boot has a one-lane family");
    for name in &family {
        let seed = plan
            .iter()
            .find(|seed| seed.name == *name)
            .unwrap_or_else(|| panic!("{name} is not in the catalogue plan"));
        assert_eq!(
            seed.priority,
            SeedPriority::SpecStart,
            "{name} is a rung the controller starts on"
        );
    }
    let position = |priority: SeedPriority| {
        deferred
            .iter()
            .position(|seed| seed.priority == priority)
            .unwrap_or_else(|| panic!("the deferred tier has no {priority:?} band"))
    };
    let last = |priority: SeedPriority| {
        deferred
            .iter()
            .rposition(|seed| seed.priority == priority)
            .unwrap_or_else(|| panic!("the deferred tier has no {priority:?} band"))
    };
    assert!(
        last(SeedPriority::Resume) < position(SeedPriority::State),
        "resume* seeds before the other state widths"
    );
    assert!(
        last(SeedPriority::State) < position(SeedPriority::Prefill),
        "the state widths seed before the prefill rungs"
    );
    assert!(
        last(SeedPriority::Prefill) < position(SeedPriority::Speculative),
        "the prefill rungs seed before the wider speculative shapes"
    );
    assert!(
        last(SeedPriority::Speculative) < position(SeedPriority::Media),
        "the wider speculative shapes seed before vision/audio"
    );
    // Every vision and audio graph is in the last band, in any package shape.
    let graphs = &serving.contracts.model.graphs;
    let media: Vec<&str> = graphs
        .iter()
        .filter(|graph| matches!(graph.kind, kind::VISION | kind::AUDIO))
        .map(|graph| graph.name.as_str())
        .collect();
    assert!(!media.is_empty(), "the reference catalogue declares media");
    for name in media {
        let seed = plan
            .iter()
            .find(|seed| seed.name == name)
            .unwrap_or_else(|| panic!("{name} is not in the catalogue plan"));
        assert_eq!(seed.priority, SeedPriority::Media, "{name} is last");
        assert!(seed.deferred, "{name} seeds after /health");
    }
}

/// Put every key the boot seeds into `built`, with a fake executable: the
/// catalogue plan's keys plus the decode ladder's position-bucket keys (the
/// one family [`Serving::catalogue_seed_plan`] leaves to
/// `preinstantiate_decode_ladder`).
fn seed_boot_catalogue(serving: &mut Serving) -> usize {
    let plan = serving.catalogue_seed_plan();
    for (index, seed) in plan.iter().enumerate() {
        serving.built.insert(seed.key.clone(), 9_000 + index as u64);
    }
    let rungs = crate::decode_ladder::rungs(
        &serving.contracts.model,
        serving.max_batch,
        serving.decode_wave,
    );
    assert!(
        !rungs.is_empty(),
        "the catalogue declares captured decode widths"
    );
    let buckets = crate::decode_ladder::boot_buckets(serving.contracts.max_sequence_tokens);
    // These graphs have no split/combine nodes, so every bucket has the
    // same empty plan and the boot seeds all of them.
    let plans = vec![crate::decode_ladder::BucketPlan::Empty; buckets.len()];
    let (build_index, seeded_buckets) =
        crate::decode_ladder::boot_plan(&buckets, &plans).expect("empty plans");
    let boot_pos = buckets[build_index];
    for rung in &rungs {
        let boot = crate::decode_attn::Request::new(boot_pos, rung.live_rows[0]);
        let exec = 8_000 + rung.width as u64;
        for key in crate::decode_ladder::rung_keys(
            &rung.name,
            Some(boot),
            &rung.live_rows,
            &seeded_buckets,
        ) {
            serving.built.insert(key, exec);
        }
    }
    plan.len()
}

/// Every launch in `names` is a `built` hit at the shape the request path
/// selects. A miss panics in `SessionSlot::deref` (the replay has no CUDA
/// context), which is the "never built" proof; the lazy counter must also
/// stay empty.
fn assert_ladder_seeded(
    serving: &mut Serving,
    names: &[String],
    decode: Option<crate::decode_attn::Request>,
    text_only: bool,
) {
    serving.request_ready = true;
    for name in names {
        let lane = lane_prefill_selected(serving.lane_attn_available, text_only, name);
        let request = if name.starts_with("decode") {
            decode
        } else {
            None
        };
        let builds = serving.graph_builds;
        serving
            .ensure_built(name, lane, request, None)
            .unwrap_or_else(|error| panic!("{name} was not a boot hit: {error:#}"));
        assert_eq!(
            serving.graph_builds, builds,
            "{name} built on the request path"
        );
    }
    assert!(
        serving.metrics.lazy_instantiations.is_empty(),
        "a graph built lazily: {:?}",
        serving.metrics.lazy_instantiations
    );
}

/// The plan classification behind the boot upload: every distinct prefill
/// rung the 164k ladder names is in the `Prefill` seed family, and a state
/// rung is not. This cannot observe the upload call itself — a CPU replay
/// cannot build a graph — so the end-to-end check is the GPU ticket, which
/// measured the upload move at 0.05–0.06 s/rank (c37446).
#[test]
fn the_164k_ladders_prefill_rungs_are_in_the_boot_upload_family() {
    use crate::serve::ladder::{uploads_at_boot, SeedPriority};
    let fresh = crate::contract_stage::Resume {
        prefix_len: 0,
        prefix_slot: 0,
        snapshot_slot: 0,
        generation: 1,
        page_base: 0,
    };
    let serving = catalogue_serving(false);
    let (names, _) = serving
        .plan_ladder(
            163_395,
            16,
            &fresh,
            &[],
            None,
            false,
            true,
            0,
            false,
            false,
            false,
            true,
        )
        .expect("the 164k cold ladder");
    let mut rungs: Vec<&str> = names
        .iter()
        .map(String::as_str)
        .filter(|name| name.starts_with("prefill"))
        .collect();
    rungs.sort_unstable();
    rungs.dedup();
    assert!(
        !rungs.is_empty(),
        "a 164k ladder names a prefill rung: {names:?}"
    );
    let plan = serving.catalogue_seed_plan();
    for name in rungs {
        let seed = plan
            .iter()
            .find(|seed| seed.name.as_str() == name)
            .unwrap_or_else(|| panic!("{name} is not in the catalogue seed plan"));
        assert!(
            uploads_at_boot(seed.priority),
            "{name} is not in the boot upload family"
        );
    }
    let state = plan
        .iter()
        .find(|seed| seed.priority == SeedPriority::State)
        .expect("the catalogue declares a state rung");
    assert!(
        !uploads_at_boot(state.priority),
        "a state rung must not pay the prefill family's boot upload"
    );
}

#[test]
fn uploads_at_boot_covers_prefill_and_speculative_families_only() {
    use crate::serve::ladder::{uploads_at_boot, SeedPriority};
    assert!(uploads_at_boot(SeedPriority::Prefill));
    assert!(uploads_at_boot(SeedPriority::SpecStart));
    assert!(uploads_at_boot(SeedPriority::Speculative));
    assert!(!uploads_at_boot(SeedPriority::State));
    assert!(!uploads_at_boot(SeedPriority::Resume));
    assert!(!uploads_at_boot(SeedPriority::Rest));
    assert!(!uploads_at_boot(SeedPriority::Media));
}

/// The boot's seeded key set covers every graph name the ladders produce
/// for the four request shapes the ticket names: a 284-token first turn on
/// both arms, a 21k cold prompt, a cached turn and an image prompt.
#[test]
fn the_boot_catalogue_covers_every_name_the_ladders_produce() {
    let budget = 16u32;
    let fresh = crate::contract_stage::Resume {
        prefix_len: 0,
        prefix_slot: 0,
        snapshot_slot: 0,
        generation: 1,
        page_base: 0,
    };

    // (a) 284-token first turn, dense arm.
    let mut serving = catalogue_serving(false);
    assert!(seed_boot_catalogue(&mut serving) > 0);
    let decode = serving.dense_lone_request(284, budget);
    let (names, _) = serving
        .plan_ladder(
            284,
            budget,
            &fresh,
            &[],
            None,
            false,
            true,
            0,
            false,
            false,
            false,
            true,
        )
        .expect("the dense first-turn ladder");
    assert!(names.iter().any(|name| name.starts_with("prefill")));
    assert_ladder_seeded(&mut serving, &names, Some(decode), true);

    // (a) 284-token first turn, speculative arm. A fresh lane with no
    // store boundary launches no snapshot (the c31660 item), and every
    // rung the publisher ladder keeps is a boot hit. The round itself walks
    // the one-lane catalog family, so every candidate is seeded too.
    let mut serving = catalogue_serving(true);
    let plan = serving.catalogue_seed_plan();
    let deferred: Vec<&str> = plan
        .iter()
        .filter(|seed| seed.deferred)
        .map(|seed| seed.name.as_str())
        .collect();
    assert!(
        !deferred.is_empty(),
        "the rest of the catalogue is the deferred tier"
    );
    assert!(
        deferred.iter().any(|name| name.starts_with("speculative")),
        "the speculative shapes seed after /health: {deferred:?}"
    );
    assert!(seed_boot_catalogue(&mut serving) > 0);
    let (names, windows) = crate::contract_stage::mtp_prefill_ladder(
        &serving.contracts,
        284,
        0,
        0,
        serving.prefill_split,
    )
    .expect("the MTP first-turn ladder");
    assert!(
        !names.iter().any(|name| name.starts_with("snapshot")),
        "a fresh lane with nothing restorable launches no snapshot: {names:?}"
    );
    assert_eq!(windows.len(), names.len());
    let decode = serving.dense_lone_request(284, budget);
    assert_ladder_seeded(&mut serving, &names, Some(decode), true);
    let family = serving.speculative_ladder();
    assert!(!family.is_empty());
    assert_ladder_seeded(&mut serving, &family, None, true);

    // (b) 21k cold prompt: the wide rungs (the receipt's prefill1536..4096
    // family) and the 32k decode bucket.
    let mut serving = catalogue_serving(false);
    assert!(seed_boot_catalogue(&mut serving) > 0);
    let decode = serving.dense_lone_request(21_000, budget);
    let (names, _) = crate::contract_stage::with_prefill_chunk_cap(Some(4096), || {
        serving.plan_ladder(
            21_000,
            budget,
            &fresh,
            &[],
            None,
            false,
            true,
            0,
            false,
            false,
            false,
            true,
        )
    })
    .expect("the 21k cold ladder");
    assert!(
        names.iter().any(|name| name == "prefill4096"),
        "the 21k prompt names a wide rung: {names:?}"
    );
    assert_ladder_seeded(&mut serving, &names, Some(decode), true);

    // (c) a cached turn: the resume ladder's restore rung and suffix.
    let mut serving = catalogue_serving(false);
    assert!(seed_boot_catalogue(&mut serving) > 0);
    let cached = crate::contract_stage::Resume {
        prefix_len: 4096,
        prefix_slot: 0,
        snapshot_slot: 1,
        generation: 2,
        page_base: 1,
    };
    let decode = serving.dense_lone_request(6_144, budget);
    let (names, _) = serving
        .plan_ladder(
            6_144,
            budget,
            &cached,
            &[],
            None,
            false,
            true,
            0,
            false,
            false,
            false,
            true,
        )
        .expect("the cached-turn ladder");
    assert!(
        names.iter().any(|name| name.starts_with("restore")),
        "a cached turn restores before it prefills: {names:?}"
    );
    assert_ladder_seeded(&mut serving, &names, Some(decode), true);
}

/// An image request stages its prefill with the lane kernel off, which is a
/// second key shape for the same rung: the boot must seed both.
#[test]
fn the_boot_catalogue_covers_an_image_prompt() {
    let budget = 8u32;
    let fresh = crate::contract_stage::Resume {
        prefix_len: 0,
        prefix_slot: 0,
        snapshot_slot: 0,
        generation: 1,
        page_base: 0,
    };
    let mut serving = replay_dsv41_serving(&[], false);
    serving.lane_attn_available = true;
    serving.prefill_chunk = 4096;
    serving.max_batch = 4;
    assert!(seed_boot_catalogue(&mut serving) > 0);
    let images = [vision_image(576, 144)];
    let decode = serving.dense_lone_request(2_000, budget);
    let (names, _) = serving
        .plan_ladder(
            2_000, budget, &fresh, &images, None, false, true, 0, false, false, false, true,
        )
        .expect("the image ladder");
    assert!(
        names.iter().any(|name| name.starts_with("vision")),
        "the image ladder names its tower: {names:?}"
    );
    assert!(
        names.iter().any(|name| name.starts_with("prefill")),
        "the image ladder prefills after the tower: {names:?}"
    );
    let text = catalogue_prefill_key(&serving, "prefill64", true);
    let image = catalogue_prefill_key(&serving, "prefill64", false);
    assert_ne!(text, image, "the two prefill shapes are distinct keys");
    // Image prefill takes the bare key; text prefill takes `#lane`.
    assert!(serving.built.contains_key(&text), "text shape not seeded");
    assert!(serving.built.contains_key(&image), "image shape not seeded");
    assert_ladder_seeded(&mut serving, &names, Some(decode), false);
}

/// The production key for one prefill launch shape, so the image test can
/// name both shapes without duplicating `ensure_built`'s decoration.
fn catalogue_prefill_key(serving: &Serving, name: &str, text_only: bool) -> String {
    let lane = lane_prefill_selected(serving.lane_attn_available, text_only, name);
    let (key, _) = serving.graph_key(name, lane, None, None);
    key
}

/// A lazy instantiation after ready is counted by graph and named, both in
/// the log line and in `/metrics`; a healthy boot renders the flat zero.
#[test]
fn a_lazy_instantiation_after_ready_is_counted_and_rendered() {
    let mut serving = catalogue_serving(false);
    let empty = metrics_body(&serving.metrics);
    assert!(
        empty.contains("\nember_lazy_instantiations_total 0\n"),
        "a healthy boot names the counter at zero: {empty}"
    );
    serving.request_ready = true;
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = serving.ensure_built("init1", false, None, None);
    }));
    assert!(outcome.is_err(), "the replay has no graph to build");
    assert_eq!(serving.metrics.lazy_instantiations.get("init1"), Some(&1));
    let text = metrics_body(&serving.metrics);
    assert!(
        text.contains("\nember_lazy_instantiations_total{graph=\"init1\"} 1\n"),
        "the counter names the graph: {text}"
    );
    let json = metrics_json_serving(
        &serving.metrics,
        None,
        None,
        HygieneCounters {
            active: false,
            pages_cleared_on_reuse: 0,
            alias_pages_cleared: 0,
            reserved_pages: 0,
        },
        crate::engram_resident::EngramResidentCounters::default(),
    );
    assert_eq!(
        json["ember_lazy_instantiations_total{graph=\"init1\"}"],
        serde_json::json!(1),
        "the JSON document carries the same series"
    );
}
