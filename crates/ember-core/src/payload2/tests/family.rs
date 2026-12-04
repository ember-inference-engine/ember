//! One-lane family matching: carry-over, clipping and refusal tests.

use super::*;
use crate::mtp::SpecGraph;
use std::sync::Arc;

fn ladder_names() -> Vec<String> {
    (2..=8)
        .map(|packed| format!("packed-speculative1x8-drafts7-tokens{packed}"))
        .collect()
}

/// An owned `Payload2` from the existing good fixture. The family facts are
/// borrowed signed structs, so mutating them is the same input the parser
/// produces; no second package is written.
fn payload2() -> (PathBuf, Payload2) {
    let (dir, package) = open(&Opts::good()).expect("good fixture opens");
    let shared = package.payload2_shared().expect("payload-2 fixture");
    drop(package);
    let payload2 = Arc::try_unwrap(shared).expect("sole payload-2 owner");
    (dir, payload2)
}

/// Add the signed P2..P8 packed ladder to the fixture's one rank. Resource 1
/// is the fixture's graph executable; the scalar fixture's one function is the
/// measured prefix.
fn with_ladder(mut payload2: Payload2) -> Payload2 {
    let Payload2 {
        contract,
        rank_views,
        ..
    } = &mut payload2;
    let rank = &mut rank_views[0];
    for name in ladder_names() {
        let extents = SpecGraph::from_name(&name).expect("ladder graph name");
        contract.graphs.push(SemanticGraph {
            name: name.clone(),
            kind: 8,
            inputs: vec!["frame_index".into()],
            state: Vec::new(),
            pending_token: Some("pending_token".into()),
            draft_cursor: Some("draft_cursor".into()),
            embedding_tables: Vec::new(),
            tuned_bindings: Vec::new(),
            terminal_prefill_min_tokens: 0,
        });
        rank.body.graphs.push(Graph {
            name: name.clone(),
            flags: 1,
            resource: 1,
            node_count: 3,
            edge_count: 2,
        });
        rank.body
            .execution
            .as_mut()
            .expect("execution")
            .graphs
            .push(GraphExecution {
                name: name.clone(),
                kind: "speculative".into(),
                sampling_mode: "general".into(),
                batch_capacity: 1,
                token_capacity: 8,
                packed_token_capacity: extents.packed as u64,
                prefill_capacity: 0,
                draft_tokens: Some(7),
                verify_tokens: Some(extents.packed as u64),
                speculation_enabled: Some(true),
                draft_source: 1,
                confidence_width: 7,
                estimated_duration_ns: 0,
                input_bindings: Vec::new(),
                tuned_bindings: Vec::new(),
            });
    }
    payload2
}

fn ladder_reference() -> (PathBuf, Payload2) {
    let (dir, payload2) = payload2();
    (dir, with_ladder(payload2))
}

fn ladder_candidate() -> (PathBuf, Payload2) {
    ladder_reference()
}

fn function(module: &str, symbol: &str) -> Function {
    Function {
        module: module.into(),
        symbol: symbol.into(),
        parameter_sizes: vec![8],
        attributes: Vec::new(),
    }
}

fn add_second_rank(mut payload2: Payload2) -> Payload2 {
    let mut second = payload2.rank_views[0].clone();
    second.rank = 1;
    second.body.rank = 1;
    payload2.rank_views.push(second);
    payload2
}

#[test]
fn an_incomplete_reference_is_none() {
    let (_dir, payload2) = payload2();
    assert_eq!(payload2.matches_one_lane_family(&payload2), None);

    let (_dir2, mut payload2) = ladder_reference();
    payload2.rank_views[0]
        .body
        .graphs
        .retain(|graph| graph.name != ONE_LANE_CALIBRATED_GRAPH);
    assert_eq!(payload2.matches_one_lane_family(&payload2), None);
}

#[test]
fn ids_and_unmeasured_package_facts_do_not_break_carry_over() {
    let (_dir, reference) = ladder_reference();
    let (_dir2, mut candidate) = ladder_candidate();
    candidate.package_id = digest(9);
    candidate.rank_views[0].body.resources[0].resource_id = 10_001;
    candidate.rank_views[0].body.resources[1].resource_id = 10_002;
    assert_eq!(reference.matches_one_lane_family(&candidate), Some(true));
}

#[test]
fn an_appended_scorer_function_or_module_is_ignored() {
    let (_dir, reference) = ladder_reference();

    let (_dir2, mut candidate) = ladder_candidate();
    candidate.rank_views[0]
        .body
        .functions
        .push(function("ember", "scorer_kernel"));
    assert_eq!(reference.matches_one_lane_family(&candidate), Some(true));

    let (_dir3, mut candidate) = ladder_candidate();
    candidate.package_id = digest(10);
    let rank = &mut candidate.rank_views[0].body;
    let mut scorer = rank.graphs.last().unwrap().clone();
    scorer.name = "scorer".into();
    rank.graphs.push(scorer);
    let exec = rank.execution.as_mut().unwrap();
    let mut scorer = exec.graphs.last().unwrap().clone();
    scorer.name = "scorer".into();
    scorer.kind = "score".into();
    exec.graphs.push(scorer);
    candidate.contract.graphs.push(SemanticGraph {
        name: "scorer".into(),
        ..Default::default()
    });
    candidate.rank_views[0].body.modules.push(Module {
        name: "scorer".into(),
        cubin: 0,
        globals: Vec::new(),
    });
    candidate.rank_views[0]
        .body
        .functions
        .push(function("scorer", "score_kernel"));
    assert_eq!(reference.matches_one_lane_family(&candidate), Some(true));
}

#[test]
fn rebinding_an_existing_prefix_function_is_a_mismatch() {
    let mutators: [fn(&mut Payload2); 2] = [
        |payload2| payload2.rank_views[0].body.functions[0].symbol = "another_kernel".into(),
        |payload2| payload2.rank_views[0].body.functions[0].parameter_sizes[0] = 4,
    ];
    for mutate in mutators {
        let (_dir, reference) = ladder_reference();
        let (_dir2, mut candidate) = ladder_candidate();
        mutate(&mut candidate);
        assert_eq!(reference.matches_one_lane_family(&candidate), Some(false));
    }
}

#[test]
fn changed_kernel_or_graph_executable_bytes_are_mismatches() {
    let (_dir, reference) = ladder_reference();

    let (_dir2, mut candidate) = ladder_candidate();
    candidate.rank_views[0].body.resources[0].chunk_sha256[0][0] ^= 0xFF;
    assert_eq!(reference.matches_one_lane_family(&candidate), Some(false));

    let (_dir3, mut candidate) = ladder_candidate();
    candidate.rank_views[0].body.resources[1].chunk_sha256[0][0] ^= 0xFF;
    assert_eq!(reference.matches_one_lane_family(&candidate), Some(false));
}

#[test]
fn changed_verify_geometry_is_a_mismatch() {
    let (_dir, reference) = ladder_reference();
    let (_dir2, mut candidate) = ladder_candidate();
    candidate.rank_views[0]
        .body
        .execution
        .as_mut()
        .expect("execution")
        .graphs
        .iter_mut()
        .find(|graph| graph.name == ONE_LANE_CALIBRATED_GRAPH)
        .expect("P7 graph")
        .verify_tokens = Some(6);
    assert_eq!(reference.matches_one_lane_family(&candidate), Some(false));
}

#[test]
fn a_missing_candidate_p7_is_a_mismatch() {
    let (_dir, reference) = ladder_reference();
    let (_dir2, mut candidate) = ladder_candidate();
    candidate.rank_views[0]
        .body
        .graphs
        .retain(|graph| graph.name != ONE_LANE_CALIBRATED_GRAPH);
    assert_eq!(reference.matches_one_lane_family(&candidate), Some(false));
}

#[test]
fn a_removed_function_cannot_match_the_reference_prefix() {
    let (_dir, reference) = ladder_reference();
    let (_dir2, mut candidate) = ladder_candidate();
    candidate.rank_views[0].body.functions.clear();
    assert_eq!(reference.matches_one_lane_family(&candidate), Some(false));
}

#[test]
fn a_wider_world_must_match_and_carry_p7_on_every_rank() {
    let (_dir, reference) = ladder_reference();
    let (_dir2, candidate) = ladder_candidate();
    let candidate = add_second_rank(candidate);
    assert_eq!(reference.matches_one_lane_family(&candidate), Some(false));

    let (_dir3, reference) = {
        let (dir, payload2) = ladder_reference();
        (dir, add_second_rank(payload2))
    };
    let (_dir4, mut candidate) = {
        let (dir, payload2) = ladder_candidate();
        (dir, add_second_rank(payload2))
    };
    assert_eq!(reference.matches_one_lane_family(&candidate), Some(true));
    candidate.rank_views[1]
        .body
        .graphs
        .retain(|graph| graph.name != ONE_LANE_CALIBRATED_GRAPH);
    assert_eq!(reference.matches_one_lane_family(&candidate), Some(false));
}

#[test]
fn model_checkpoint_signer_and_abi_are_measured_facts() {
    let mutators: [fn(&mut Payload2); 4] = [
        |payload2| payload2.model_identity = "test/other-model".into(),
        |payload2| payload2.serving_identity = "other-checkpoint".into(),
        |payload2| payload2.signer[0] ^= 0xFF,
        |payload2| payload2.execution_abi = 4,
    ];
    for mutate in mutators {
        let (_dir, reference) = ladder_reference();
        let (_dir2, mut candidate) = ladder_candidate();
        mutate(&mut candidate);
        assert_eq!(reference.matches_one_lane_family(&candidate), Some(false));
    }
}
