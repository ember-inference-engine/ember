//! The serve unit tests, split by subject; moved out of `serve.rs` unchanged
//! (wave 3). The hub re-exports the parent scope and the helpers shared
//! across subject files.
pub(super) use super::*;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::time::Duration;
mod admission;
mod admission_spans;
mod alloc_probe;
pub(super) use self::alloc_probe::count_allocations;
mod arm_calibration;
mod batch_prep_cost;
mod budget;
mod catalogue;
mod census;
mod cohort_fuzz;
mod cohort_fuzz_caps;
mod cohort_fuzz_degrade;
mod cohort_fuzz_lane_cap;
mod cohort_step;
mod cold_start_burst;
mod completion;
mod cpu_step_bench;
mod dense_pending_page;
mod digest;
mod dogfood_multiturn;
mod dp_ep_lockstep;
mod dp_ep_prep;
mod dual_mode_live;
mod exact_continue;
mod exact_continue_ladder;
mod exact_resume;
mod gate_degrade;
mod holdback;
mod host_stop;
mod identity_preflight;
mod join;
mod join_promotion;
mod join_slice;
mod lane_agreement;
mod lookahead;
mod loopback;
mod mtp;
mod native;
mod native_passthrough;
mod no_dense;
mod no_join_word;
mod prefill_staging;
mod prefix_cache;
mod premerge_invariants;
mod protocol;
mod publication;
mod publish_after_launch;
mod publish_apply_cost;
mod queued_join;
mod queued_launch;
mod reasoning;
mod reply_continue;
mod reply_divergence;
mod restore;
mod round_account;
mod round_rate;
mod round_wait;
mod sampling;
mod scan_eviction_ladder;
mod session_cache;
mod snapshot_overflow;
mod snapshot_overflow_demotion;
mod snapshot_overflow_ladder;
mod spec_contract;
mod spec_reject;
mod spec_wave_frame;
mod staged_round;
mod survive_wave;
mod test_requests;
mod virtual_snapshot_ring;
mod wave57_readback;
mod wide_partition;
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
pub(super) use self::dp_ep_lockstep::assert_dp_ep_round_named;
pub(super) use self::join::{
    join_boundary, join_prompt, join_restore_serving, pending_prefill_ladder, store_join_prefix,
};
pub(super) use self::lookahead::{
    engram_test_inflight, lookahead_model, pooled_session_lane, prefetch_facts, FakeDenseBackend,
};
pub(super) use self::loopback::{
    assert_no_bytes, close_client, pair, read_available, read_reply, read_until_contains,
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
    char_tokenizer, chat_input_of, deferred_pair, dsv41_package_sampling,
    dsv41_package_sampling_with_temperature_range, json_body, mtp_test_sidecar,
    native_glm_frontend, native_qwen_frontend, native_tool_request, qwen_one_call, test_live,
    vision_image,
};
pub(super) use self::publication::{
    handle_buffered_and_stream, has_cors_grant, incremental_text_tokenizer, named_sse_events,
    replay_contracts, replay_dsv41_live_serving, replay_dsv41_serving, replay_plan, replay_serving,
    replay_tokenizer, response_body, response_headers, run_handle_request, run_handle_request_raw,
    run_handle_request_with_headers, sse_completion_text, sse_finish, sse_frames,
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

/// Observe a causal milestone before advancing another rank. The bound only
/// diagnoses a missing milestone; it never selects a simulated outcome.
fn wait_for_state(description: &str, mut ready: impl FnMut() -> bool) {
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    while !ready() {
        assert!(
            std::time::Instant::now() < deadline,
            "waiting for {description}"
        );
        std::thread::yield_now();
    }
}

/// Let a deliberately late rank enter the board only after every peer has
/// received its failure. No peer is left at a barrier if the late rank panics.
#[derive(Default)]
struct LatePlanRank(std::sync::atomic::AtomicUsize);

impl LatePlanRank {
    fn expire(&self, world: &crate::rank_group::RankWorld, key: u64, rank: usize) {
        world
            .test_step_board()
            .wait_for_arrivals(key, world.degree() - 1);
        assert_eq!(world.plan_pending(), Some((key, vec![rank])));
        world.expire_plan_deadline_at(key);
        wait_for_state("peers to discard the expired board", || {
            self.0.load(std::sync::atomic::Ordering::Acquire) == world.degree() - 1
        });
    }

    fn peer_returned(&self) {
        self.0.fetch_add(1, std::sync::atomic::Ordering::Release);
    }
}

/// Run this test alone in a child process, so exact reads of a process-wide
/// counter are not moved by sibling tests. The child is this binary with
/// exactly `--exact <this test's libtest thread name>`.
pub(crate) fn run_isolated_test() -> bool {
    let name = std::thread::current()
        .name()
        .expect("the libtest thread names its test")
        .to_string();
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() == 2 && args[0] == "--exact" && args[1] == name {
        return true;
    }
    let output = std::process::Command::new(std::env::current_exe().expect("the test binary path"))
        .args(["--exact", &name])
        .output()
        .expect("run the isolated test child");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success() && stdout.contains("1 passed;"),
        "the isolated test {name} did not run once in its child process: {}\nstdout:\n{stdout}\nstderr:\n{stderr}",
        output.status
    );
    false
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
mod host_tier;
