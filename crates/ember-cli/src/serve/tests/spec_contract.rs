//! The staged successor's contract and catalogue lookups.
//!
//! The host-boundary path stages round N+1 while N is on the device, and every
//! lookup that can name a graph or an extent must answer from the package the
//! serial round already uses. The rows here are the real gb202 manifest's
//! (`fixtures/gb202-manifest.bin`), not a hand-written contract: its captured
//! speculative rows bind no `PACKED_TOKEN` input, which is the live fact the
//! first GPU run exposed when the successor asked the contract for one.
use super::*;

/// The measured package's contracts, load plan and catalogue.
fn measured_package() -> (
    crate::contract_stage::PackageContracts,
    ember_core::LoadPlan,
    crate::mtp_serve::SpeculativeCatalog,
) {
    let (contracts, plan) = crate::contract_spec::measured_gb202();
    let catalog = mtp_seam_catalog();
    (contracts, plan, catalog)
}

/// The package's page-table row, the smallest window that stages every input.
fn page_row(plan: &ember_core::LoadPlan) -> usize {
    plan.buffers
        .iter()
        .find(|buffer| buffer.name == "page_tables")
        .and_then(|buffer| buffer.shape.get(1).copied())
        .unwrap_or(1)
        .max(1) as usize
}

fn stage_lane<'a>(pages: &'a [i32], width: usize) -> crate::contract_stage::SpecStageLane<'a> {
    crate::contract_stage::SpecStageLane {
        row: 0,
        slot: 0,
        state_slot: 1,
        generation: 1,
        consumed: 8,
        length: width,
        pending: 700,
        pages,
        seed: 0,
        top_k: 1,
        eos_count: 0,
    }
}

/// The successor's Engram arm takes the packed extent its captured graph
/// hashes, exactly as the serial and packed-wave paths do.
///
/// A captured speculative contract binds no `PACKED_TOKEN` input: its token
/// value rides the request state and its `_hash` node writes one position per
/// packed target row, which the graph's own name declares. Asking the contract
/// for a packed input therefore refused the launch — the live gb202 failure at
/// wave 2 — while the plan's captured extent is available. This is the
/// failing-before call: on the pre-fix helper it returns the quoted
/// `PACKED_TOKEN` error for the first graph.
#[test]
fn the_staged_successors_engram_extent_is_the_captured_packed_rows() {
    let (contracts, plan, catalog) = measured_package();
    let mut probed = 0usize;
    for named in catalog.graphs() {
        let contract = contracts
            .model
            .graphs
            .iter()
            .find(|contract| contract.name == named.name)
            .unwrap_or_else(|| panic!("{} has a contract row", named.name));
        let spec = ember_core::mtp::SpecGraph::from_name(&named.name)
            .unwrap_or_else(|| panic!("{} is a captured speculative name", named.name));
        assert_eq!(
            ember_core::stage_contract::packed_token_capacity(contract, &plan),
            None,
            "{}: the real contract row declares no PACKED_TOKEN input",
            named.name
        );
        assert_eq!(named.graph.packed, spec.packed);
        assert_eq!(
            engram_tokens_for(&contracts, &plan, &named.name)
                .unwrap_or_else(|error| panic!("{}: {error:#}", named.name)),
            spec.packed,
            "{}: the successor's arm must use the plan's packed extent",
            named.name
        );
        probed += 1;
    }
    assert!(probed > 0, "gb202 declares speculative graphs");

    // The live package's two C1 rungs. The measured row supplies the inputs
    // and the live name replaces its own; `engram_tokens_for` reads the
    // contract kind and the graph name, and both live rows lack a
    // `PACKED_TOKEN` input exactly as this row does.
    let row = contracts
        .model
        .graphs
        .iter()
        .find(|contract| contract.kind == crate::contract_stage::kind::SPECULATIVE)
        .expect("a measured speculative row")
        .clone();
    let with_graph = |graph: ember_core::GraphContract| crate::contract_stage::PackageContracts {
        path: contracts.path.clone(),
        model: ember_core::ModelContract {
            graphs: vec![graph],
            ..contracts.model.clone()
        },
        frontend: contracts.frontend.clone(),
        max_sequence_tokens: contracts.max_sequence_tokens,
        serving_page_tokens: contracts.serving_page_tokens,
        serving_concurrency: contracts.serving_concurrency,
        serving_model_id: contracts.serving_model_id.clone(),
        serving_snapshots: contracts.serving_snapshots,
        prefill_chunk_size: contracts.prefill_chunk_size,
    };
    for (name, packed) in [
        ("packed-speculative1x8-drafts7-tokens3", 3usize),
        ("packed-speculative1x8-drafts7-tokens8", 8),
        ("packed-verify1x8-drafts7-tokens2", 2),
        ("packed-verify1x8-drafts7-tokens8", 8),
        ("packed-verify4x8-drafts7-tokens20", 20),
    ] {
        let mut graph = row.clone();
        graph.name = name.to_string();
        assert_eq!(
            ember_core::stage_contract::packed_token_capacity(&graph, &plan),
            None,
            "{name}: the live rung binds no PACKED_TOKEN input"
        );
        assert_eq!(
            engram_tokens_for(&with_graph(graph), &plan, name)
                .unwrap_or_else(|error| panic!("{name}: {error:#}")),
            packed,
            "{name}: the live rung hashes its packed extent"
        );
    }

    // Phase-1 `packed-proposal*` graphs do not run target layers or Engram
    // hashing (`serve/run.rs` excludes them from `engram_ready_graphs`);
    // `engram_tokens_for` must refuse them rather than guessing a row count.
    let mut prop = row.clone();
    prop.name = "packed-proposal1x8-drafts7".to_string();
    assert!(
        engram_tokens_for(&with_graph(prop), &plan, "packed-proposal1x8-drafts7").is_err(),
        "packed-proposal has no target Engram hash node"
    );
}

/// Every graph, extent and input the staged successor's path can ask the
/// contract or the catalogue for, checked against the measured package.
///
/// The sweep is deliberately exhaustive over the candidate set: every captured
/// speculative width and packed rung, the boot's three-build probe, the boot
/// seed key, the planner's selected graph at each draft ceiling, and every
/// dense `decodeN` rung the boundary's prefetch decision can name.
#[test]
fn the_staged_successors_contract_and_catalogue_lookups_hold_on_the_measured_package() {
    let (contracts, plan, catalog) = measured_package();
    let pages = vec![1i32; page_row(&plan)];
    let sampling = ember_core::stage::Sampling::default();
    println!("lookup\tgraph\twidth\tpacked\tresult");

    // Contract rows: the frame build and the arm for every captured rung.
    for named in catalog.graphs() {
        let contract = contracts
            .model
            .graphs
            .iter()
            .find(|contract| contract.name == named.name)
            .unwrap_or_else(|| panic!("{} has a contract row", named.name));
        assert_eq!(
            contract.kind,
            crate::contract_stage::kind::SPECULATIVE,
            "{}: the catalogue names a speculative contract",
            named.name
        );
        let spec = ember_core::mtp::SpecGraph::from_name(&named.name)
            .unwrap_or_else(|| panic!("{} is a captured speculative name", named.name));
        assert_eq!(
            (named.graph.batch, named.graph.drafts, named.graph.width),
            (spec.batch, spec.drafts, spec.width),
            "{}: catalogue and contract name the same shape",
            named.name
        );
        let execution_rows = catalog.execution_rows_for(named);
        assert!(execution_rows > 0);
        let (frame, report) = crate::contract_stage::speculative_round(
            &contracts,
            &plan,
            &named.name,
            stage_lane(&pages, spec.width),
            1,
            16,
            &sampling,
            &[248044],
            execution_rows,
        )
        .unwrap_or_else(|error| panic!("{}: {error:#}", named.name));
        assert!(
            report.skipped.is_empty(),
            "{}: every input stages with a full page window: {:?}",
            named.name,
            report.skipped
        );
        assert!(!frame.writes.is_empty(), "{}: the frame stages", named.name);
        let outcome = crate::contract_spec::speculative_frame_outcome_independence(
            &contracts,
            &plan,
            &named.name,
            stage_lane(&pages, spec.width),
            1,
            16,
            &sampling,
            &[248044],
            execution_rows,
        )
        .unwrap_or_else(|error| panic!("{}: {error:#}", named.name));
        assert_eq!(
            outcome,
            crate::contract_spec::SpecFrameOutcome::Independent,
            "{}: the boot keeps the staged order",
            named.name
        );
        assert_eq!(
            engram_tokens_for(&contracts, &plan, &named.name)
                .unwrap_or_else(|error| panic!("{}: {error:#}", named.name)),
            spec.packed
        );
        println!(
            "spec\t{}\t{}\t{}\tinputs stage, probe Independent, execution_rows {execution_rows}, engram {}",
            named.name, spec.width, spec.packed, spec.packed
        );
    }

    // Catalogue names: the planner and the boot seed agree on every rung the
    // staged path can launch, and the launch key is the bare graph name.
    let mut serving = replay_serving(false, &[], false);
    serving.mtp = true;
    serving.mtp_catalog = Some(catalog.clone());
    serving.mtp_policy = mtp_seam_policy(&catalog);
    for named in catalog.graphs() {
        assert_eq!(
            serving.speculative_launch_key(&named.name),
            named.name,
            "{}: both spec launch sites read the bare name",
            named.name
        );
    }
    let family = serving.speculative_ladder();
    let (lane, _) = mtp_seam_lane(1, 8, 700, 16, 64);
    for draft_tokens in 0..=catalog.max_drafts() {
        let mut policy = serving.mtp_policy;
        policy.draft_tokens = draft_tokens;
        let round = catalog
            .plan_with_costs(
                std::slice::from_ref(&lane),
                &policy,
                &crate::mtp_serve::RoundCosts::new(),
            )
            .unwrap_or_else(|error| panic!("draft ceiling {draft_tokens}: {error:#}"));
        assert!(
            contracts
                .model
                .graphs
                .iter()
                .any(|contract| contract.name == round.named.name),
            "draft ceiling {draft_tokens}: the plan names a package graph"
        );
        if round.named.graph.width > 1 {
            assert!(
                family.contains(&round.named.name),
                "draft ceiling {draft_tokens}: {} is seeded",
                round.named.name
            );
        }
        println!(
            "plan\tdraft_tokens={draft_tokens}\t{}\t{}\tselected {}",
            round.named.graph.width, round.named.graph.packed, round.named.name
        );
    }

    // Dense-probe rungs: the boundary's prefetch decision reads `decodeN`
    // names at every wave width, and a dense launch still needs its Engram
    // extent from the contract's own width fallback.
    let mut dense = 0usize;
    for graph in contracts
        .model
        .graphs
        .iter()
        .filter(|graph| graph.kind == crate::contract_stage::kind::DECODE)
    {
        let width =
            crate::decode_batch::graph_width(&graph.name).expect("a dense decode name is decodeN");
        assert_eq!(
            engram_tokens_for(&contracts, &plan, &graph.name)
                .unwrap_or_else(|error| panic!("{}: {error:#}", graph.name)),
            usize::try_from(width).expect("a small width"),
            "{}: a dense launch hashes its launched width",
            graph.name
        );
        assert_eq!(
            decode_graph_for(
                &contracts.model,
                usize::try_from(width).expect("a small width")
            ),
            Some(graph.name.clone()),
            "{}: the exact-lane lookup finds the declared width",
            graph.name
        );
        dense += 1;
        println!("dense\t{}\t{}\t-\tengram {width}", graph.name, width);
    }
    assert!(dense > 0, "gb202 declares dense decode rungs");

    // The same dense lookup the staged successor's `prepare_step_plan` runs
    // while the round is in flight, for every wave policy and cohort width.
    serving.contracts = contracts;
    for wave in [
        DecodeWave::Cover,
        DecodeWave::Serial,
        DecodeWave::Batched,
        DecodeWave::PerLane,
        DecodeWave::Padded,
    ] {
        serving.decode_wave = wave;
        for lanes in 1..=32 {
            let Some(graph) = serving.dense_prelaunch_graph(lanes) else {
                continue;
            };
            let contract = serving
                .contracts
                .model
                .graphs
                .iter()
                .find(|contract| contract.name == graph)
                .unwrap_or_else(|| panic!("{}: the plan named a missing graph", graph));
            assert_eq!(
                contract.kind,
                crate::contract_stage::kind::DECODE,
                "{}: the prefetch names a dense rung",
                graph
            );
            let width = crate::decode_batch::graph_width(&graph)
                .unwrap_or_else(|| panic!("{}: the prefetch names a decodeN", graph));
            assert!(width >= 1);
            println!("prefetch\t{wave:?} lanes={lanes}\t{graph}\t{width}");
        }
    }
}
