//! Grammar indexing and writes. Moved out of `contract_stage.rs` unchanged.
use super::{check_grammar_indexing, check_grammar_writes};
use ember_core::contract::{ContractInput, GraphContract, ModelContract};
use ember_core::stage_contract::indexing;

fn input(name: &str, source: u64, indexing: u64) -> ContractInput {
    ContractInput {
        name: name.to_string(),
        source,
        indexing,
        value_offset: 0,
        padding: 0,
        tensor: None,
    }
}

fn model(kind: u64, inputs: Vec<ContractInput>) -> ModelContract {
    ModelContract {
        version: 0,
        vocabulary: 0,
        vision: Default::default(),
        cache: Default::default(),
        frontend: Default::default(),
        audio: None,
        graphs: vec![GraphContract {
            pending_token: None,
            name: "init1".to_string(),
            kind,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            inputs,
        }],
    }
}

/// Sources 29/30 are GrammarMask/GrammarEnabled; the tests name them so a
/// renamed buffer is still classified.
const MASK: u64 = 29;
const ENABLED: u64 = 30;

/// The store packages' declared indexing is what the stager writes:
/// admission mask/flag ActiveRow, sampling mask RequestRow.
#[test]
fn the_declared_indexing_is_accepted() {
    check_grammar_indexing(&model(
        1,
        vec![
            input("admission_grammar_mask", MASK, indexing::ACTIVE_ROW),
            input("admission_grammar_enabled", ENABLED, indexing::ACTIVE_ROW),
        ],
    ))
    .expect("the store contracts declare exactly this");
    check_grammar_indexing(&model(
        4,
        vec![input("sampling_grammar_mask", MASK, indexing::REQUEST_ROW)],
    ))
    .expect("a sampling graph indexes the mask by request slot");
}

/// A renamed buffer reaches the same stager: classification is by source and
/// graph operation, so a name the canonical table does not know is still
/// checked (and a sampling graph still expects RequestRow).
#[test]
fn a_renamed_mask_is_classified_by_source() {
    check_grammar_indexing(&model(
        4,
        vec![input("renamed_mask", MASK, indexing::REQUEST_ROW)],
    ))
    .expect("RequestRow is correct for a sampling graph");
    let err = check_grammar_indexing(&model(
        4,
        vec![input("renamed_mask", MASK, indexing::ACTIVE_ROW)],
    ))
    .expect_err("a sampling mask at ActiveRow is refused");
    let message = format!("{err:#}");
    assert!(message.contains("renamed_mask"), "{message}");
    assert!(message.contains("RequestRow"), "{message}");
}

/// The store shape: admission stages both halves, prefill/decode reuse the
/// mask (and never re-stage the flag alone). Sampling launches all carry the
/// mask.
#[test]
fn the_store_write_shape_is_accepted() {
    check_grammar_writes(&[
        ("init1", false, true, true),
        ("prefill64", true, true, false),
        ("decode1", true, true, false),
    ])
    .expect("both halves present, flag only where the mask is");
}

/// A package that binds the flag but no mask would turn the sampler on
/// against whatever mask bytes the previous request left: refused, naming
/// the launch.
#[test]
fn a_flag_without_a_mask_is_refused() {
    let err = check_grammar_writes(&[
        ("init1", false, false, true),
        ("prefill64", true, true, false),
    ])
    .expect_err("flag-only launch");
    let message = format!("{err:#}");
    assert!(message.contains("init1"), "{message}");
    assert!(message.contains("without a mask"), "{message}");
}

/// A sampling launch that stages no mask would sample from the previous
/// launch's bytes even when a mask exists elsewhere in the ladder: refused.
#[test]
fn a_sampling_launch_without_a_mask_is_refused() {
    let err = check_grammar_writes(&[
        ("init1", false, true, true),
        ("decode1", true, false, false),
    ])
    .expect_err("sampling launch without a mask");
    let message = format!("{err:#}");
    assert!(message.contains("decode1"), "{message}");
    assert!(message.contains("samples without"), "{message}");
}

/// A ladder with no mask anywhere constrains nothing; one with no flag
/// anywhere stages a mask the sampler ignores. Both are refused.
#[test]
fn a_ladder_missing_either_half_is_refused() {
    let no_mask = check_grammar_writes(&[("init1", false, false, false)]).expect_err("no mask");
    assert!(
        format!("{no_mask:#}").contains("stages no mask"),
        "{no_mask:#}"
    );
    let no_flag = check_grammar_writes(&[("init1", false, true, false)]).expect_err("no flag");
    assert!(
        format!("{no_flag:#}").contains("no enable flag"),
        "{no_flag:#}"
    );
}

/// Any other indexing would land on another lane's or slot's row: refused
/// with the graph, buffer and both names, not staged.
#[test]
fn a_mask_bound_at_another_indexing_is_refused() {
    for (kind, source, name, wrong, want) in [
        (
            1,
            MASK,
            "admission_grammar_mask",
            indexing::REQUEST_ROW,
            "ActiveRow",
        ),
        (
            1,
            ENABLED,
            "admission_grammar_enabled",
            indexing::SCALAR,
            "ActiveRow",
        ),
        (
            4,
            MASK,
            "sampling_grammar_mask",
            indexing::ACTIVE_ROW,
            "RequestRow",
        ),
    ] {
        let err = check_grammar_indexing(&model(kind, vec![input(name, source, wrong)]))
            .err()
            .unwrap_or_else(|| panic!("{name} at {wrong} must be refused"));
        let message = format!("{err:#}");
        assert!(message.contains("init1"), "{message}");
        assert!(message.contains(name), "{message}");
        assert!(message.contains(want), "{message}");
    }
}
