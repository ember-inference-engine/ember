//! The serve unit tests, split by subject; moved out of `serve.rs` unchanged
//! (wave 3). The hub re-exports the parent scope and the helpers shared
//! across subject files.
pub(super) use super::*;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::time::Duration;
mod admission;
mod arm_calibration;
mod catalogue;
mod cohort_fuzz;
mod cohort_fuzz_caps;
mod cohort_fuzz_degrade;
mod cohort_fuzz_lane_cap;
mod cohort_fuzz_wide;
mod cohort_step;
mod completion;
mod gate_degrade;
mod identity_preflight;
mod join;
mod join_slice;
mod lookahead;
mod mtp;
mod native;
mod online_wide;
mod prefill_staging;
mod prefix_cache;
mod protocol;
mod publication;
mod publish_apply_cost;
mod queued_join;
mod queued_launch;
mod restore;
mod sampling;
mod session_cache;
mod spec_contract;
mod test_requests;
mod wide_profile;
mod world_boundary;
mod world_fuzz;
pub(super) use self::admission::{
    armed_successor, armed_successor_blocking, armed_successor_blocking_staged, backed_pages,
    model2_without_numeric,
};
pub(super) use self::completion::{
    completion_test_group, completion_test_inputs, completion_test_lane, data_frames,
    declare_restore_graph, mtp_chunked_ladder, mtp_report, mtp_staged_ladder, serving_facts,
    session_store_serving, session_store_serving_with, FakeCompletionOps,
};
pub(super) use self::join::{
    join_boundary, join_prompt, join_restore_serving, pending_prefill_ladder, store_join_prefix,
};
pub(super) use self::lookahead::{
    engram_test_inflight, lookahead_model, pooled_session_lane, prefetch_facts, FakeDenseBackend,
    FakeDenseClock,
};
pub(super) use self::mtp::{
    mtp_advanced_live, mtp_seam_catalog, mtp_seam_lane, mtp_seam_policy, mtp_seam_record_table,
    wire_resume, wire_tokenizer,
};
pub(super) use self::native::{
    audible_pcm, audio_capacity, audio_part, audio_request, audio_wav, audio_wav_pcm,
};
pub(super) use self::prefix_cache::{
    cached, cached_for, identity_for, insert_prefix_legacy, synthetic_span, tag_probe_inflight,
    test_boot, test_render,
};
pub(super) use self::protocol::{
    assert_no_bytes, char_tokenizer, chat_input_of, deferred_pair, dsv41_package_sampling,
    dsv41_package_sampling_with_temperature_range, json_body, mtp_test_sidecar,
    native_qwen_frontend, native_tool_request, pair, qwen_one_call, read_available, read_reply,
    test_live, vision_image,
};
pub(super) use self::publication::{
    handle_buffered_and_stream, has_cors_grant, incremental_text_tokenizer, named_sse_events,
    replay_contracts, replay_dsv41_live_serving, replay_dsv41_serving, replay_plan, replay_serving,
    replay_tokenizer, response_body, response_headers, run_handle_request, run_handle_request_raw,
    run_handle_request_with_headers, sse_completion_text,
};
pub(super) use self::restore::{text_tokens, transfer_graph, transfer_report, transfer_resume};
pub(super) use self::session_cache::{
    continuation_hit_serving, pooled_hit_serving, store_pooled_entry,
};

/// One loopback connection shared by a rank's lane sinks.
///
/// The fuzzers build a four-rank world with up to 32 lanes per rank and never
/// write a lane: a sink only records the plan facts the reports read. One
/// connected pair per rank, cloned once per lane, is therefore enough, and a
/// lane costs one descriptor instead of two.
struct RankConn {
    _server: NetConn,
    client: TcpStream,
}

impl RankConn {
    fn new() -> Self {
        let (server, client) = pair();
        Self {
            _server: server,
            client,
        }
    }

    fn lane(&self) -> NetConn {
        NetConn::new(self.client.try_clone().expect("clone the rank's loopback"))
    }
}

/// Serialise the gate fuzzers: each opens a four-rank world of up to 32 lane
/// descriptors per rank, and running them in parallel is what exhausted the
/// test job's descriptors (`Too many open files`). One world at a time bounds
/// the fuzz suite to the 136 descriptors of a single world: four rank
/// connections plus one lane clone each.
fn fuzz_gate_serial() -> std::sync::MutexGuard<'static, ()> {
    static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());
    SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}
