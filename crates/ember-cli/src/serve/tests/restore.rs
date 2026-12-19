//! The `restore` serve tests; moved out of `serve.rs` unchanged (wave 3).
use super::*;
mod mtp_admission;
#[rustfmt::skip]
mod mtp_state;
#[rustfmt::skip]
mod session_store;
#[rustfmt::skip]
mod world_refusal;

/// The `Record` a cold prefill and a restored suffix prefill publish for
/// the same lane. `draft_cursor` is the endpoint's cursor in both.
pub(crate) fn mtp_seam_record(
    generation: i64,
    prompt: usize,
    first: u32,
    sequence: i64,
    cursor: i64,
) -> ember_core::mtp::Record {
    ember_core::mtp::Record {
        generation,
        sequence,
        consumed: prompt as i64,
        generated: 1,
        sampled: first as i64,
        status: 1,
        error: 0,
        emitted: 1,
        offered: 0,
        accepted: 0,
        copy_mask: 0,
        draft_cursor: cursor,
        width: 1,
        tokens: ember_core::mtp::padded_tokens(
            ember_core::mtp::ABI4_RECORD_TOKENS,
            &[first as i64],
        ),
    }
}

pub(crate) fn mtp_seam_lane_from_record(
    record: &ember_core::mtp::Record,
) -> (crate::mtp_serve::ServingLane, ember_core::mtp::DeviceLane) {
    let lane = crate::mtp_serve::ServingLane::from_admission_record(
        record,
        record.generation,
        record.consumed as usize,
        record.sampled as u32,
        8,
        512,
        vec![248044],
        EosPolicy::default(),
        248320,
        false,
        false,
    )
    .expect("a valid admission");
    let device = ember_core::mtp::DeviceLane::new(
        record.generation,
        record.sequence,
        record.consumed as usize,
        record.sampled as u32,
        &lane.limits,
    );
    (lane, device)
}

pub(crate) fn text_tokens(tokenizer: &ember_core::Tokenizer, text: &str) -> Vec<u32> {
    tokenizer.encode(text).expect("replay text encodes")
}

pub(crate) fn transfer_report(
    graph: &str,
    sequence: i64,
    boundary: Option<usize>,
) -> crate::contract_stage::Report {
    crate::contract_stage::Report {
        graph: graph.to_string(),
        bytes: 0,
        skipped: Vec::new(),
        sample: false,
        pending_input: false,
        prompt_start: 0,
        prompt_end: 0,
        frame: 0,
        sequence,
        boundary,
    }
}

pub(crate) fn transfer_graph(name: &str, kind: u64) -> ember_core::GraphContract {
    ember_core::GraphContract {
        name: name.to_string(),
        kind,
        state_rows_per_request: 1,
        draft_cursor_lag: None,
        pending_token: None,
        inputs: Vec::new(),
    }
}

pub(crate) fn transfer_resume(prefix_len: usize, generation: i64) -> crate::contract_stage::Resume {
    crate::contract_stage::Resume {
        prefix_len,
        prefix_slot: 3,
        snapshot_slot: 5,
        generation,
        page_base: 0,
    }
}
