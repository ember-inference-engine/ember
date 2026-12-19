//! Wave 57 recovery: one rank's completion-header readback exhaustion on an
//! MTP restore row fails only that request; the world keeps serving.
//!
//! The incident was a continuous world where rank 2 read `restore1`'s
//! completion header after a successfully fenced MTP restore and the device
//! copy never settled (`readback at completion-header never settled: 9 copies,
//! 144 unlanded word(s), 0 disagreements`). The rank-local `anyhow` error then
//! propagated as a generic wave failure, so every rank aborted and the front
//! answered the rest of the window with 6,729 client failures.
//!
//! This cell drives the public world front, not `handle_batch` directly:
//!
//! * four real ranks, the real step board, the real launch gate and the real
//!   publisher MTP restore ladder;
//! * rank 2's restore row read is the one typed `readback::Unsettled` (the CPU
//!   replay has no device, so the hook stands where `read_record_header_at`
//!   would fail);
//! * rank 0's public SSE stream must publish no content from that failed
//!   restore and must show the request's failure;
//! * the same front then answers a clean dense request `200`;
//! * the world did not abort, no rank failure was left, and every rank's page
//!   pool, prefix tickets and snapshot rows are clean between the requests.
//!
//! The test accepts either lawful answer to the failed request: a typed
//! service/refusal status, or an SSE terminal error frame after a started
//! stream. Both mean "no content from the unvalidated restore". A `200` with
//! generated content is the incident's leak and fails.

use super::*;
use crate::serve::sim4::sim::{run_replay, SimConfig};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::{Condvar, Mutex};
use std::time::Duration;

const PAGE: usize = 16;

/// One probe request's observable answer.
#[derive(Clone, Debug, Default)]
struct ProbeAnswer {
    status: u16,
    raw: String,
    error: Option<String>,
}

/// The two answers the probe takes, in order: the failed restore, then the
/// clean dense request. The front's single probe entry point is a function
/// pointer, so the answers reach the assertions through this cell-local sink.
static PROBE_ANSWERS: Mutex<Vec<ProbeAnswer>> = Mutex::new(Vec::new());

/// The two same-wave answers for the C>1 case: the faulted restored lane and
/// its healthy sibling. Both requests are released together so the world front
/// forms one cohort.
static PAIR_ANSWERS: Mutex<(Option<ProbeAnswer>, Option<ProbeAnswer>)> = Mutex::new((None, None));

/// These cells share the simulator's hook/answer sinks. `run_replay` already
/// serialises worlds, but the assertions and the sink clears happen outside
/// that lock; hold this across each test so a parallel sibling cannot append
/// its ranks or reset the hook between the clear and the assertion.
static TEST_LOCK: Mutex<()> = Mutex::new(());

/// One rank's serving state after its dispatch loop ends.
#[derive(Debug, Default)]
struct FinalRank {
    rank: usize,
    pages_in_use: usize,
    pages_free: usize,
    pool_frozen: bool,
    open_tickets: u64,
    live_entries: u64,
    cached_in_use: usize,
    cached_shared_readers: u32,
    reserved_snapshots: usize,
}

static FINAL_RANKS: Mutex<Vec<FinalRank>> = Mutex::new(Vec::new());

// Reset under TEST_LOCK. The recovery request starts only after every rank
// has left the failed restore's wave, not merely after the front sent EOF.
static RETIRED: Mutex<[bool; 4]> = Mutex::new([false; 4]);
static RETIRED_CHANGED: Condvar = Condvar::new();

fn note_retirement(rank: usize) {
    RETIRED.lock().unwrap()[rank] = true;
    RETIRED_CHANGED.notify_all();
}

/// The first request: the exact seeded body, sampled unfiltered so the MTP
/// catalog's vocabulary-parallel arm accepts it. `stream: true` is rank 0's
/// public SSE path.
fn first_body() -> Vec<u8> {
    let (body, _) = join_prompt(PAGE);
    let mut value: serde_json::Value =
        serde_json::from_slice(&body).expect("the join fixture body is JSON");
    // The gb202 catalog's captured sampler can run only the unfiltered
    // distribution. The seed body and the request must be the same words, so
    // the sampling fields go in before both the cache seed and the request.
    value["temperature"] = serde_json::json!(0.7);
    value["top_k"] = serde_json::json!(-1);
    value["top_p"] = serde_json::json!(1.0);
    value["min_p"] = serde_json::json!(0.0);
    serde_json::to_vec(&value).expect("first request JSON")
}

/// The clean follow-up: one ordinary dense request through the same front.
/// `ember_test.mtp=false` is a request-level arm choice, not a new wave.
fn clean_body() -> Vec<u8> {
    serde_json::to_vec(&serde_json::json!({
        "messages": [{"role": "user", "content": "hello world"}],
        "max_tokens": 4,
        "stream": false,
        "ember_test": {"mtp": false, "session_cache": false},
    }))
    .expect("clean request JSON")
}

/// The C>1 sibling: a cold, batchable lane whose filtered sampling makes it
/// ineligible for the speculative arm on the vocabulary-parallel catalog. It
/// must run its own dense ladder and answer normally while the restored
/// sibling fails.
fn sibling_body() -> Vec<u8> {
    serde_json::to_vec(&serde_json::json!({
        "messages": [{"role": "user", "content": "hello brave world"}],
        "max_tokens": 4,
        "stream": true,
        "top_k": 1,
        "top_p": 1.0,
        "min_p": 0.0,
    }))
    .expect("sibling request JSON")
}

fn post(port: u16, body: &[u8]) -> ProbeAnswer {
    let timeout = Duration::from_secs(30);
    let mut answer = ProbeAnswer::default();
    let result = (|| -> anyhow::Result<(u16, String)> {
        let mut stream = TcpStream::connect(("127.0.0.1", port))?;
        stream.set_read_timeout(Some(timeout))?;
        stream.set_write_timeout(Some(timeout))?;
        let head = format!(
            "POST /v1/chat/completions HTTP/1.1\r\n\
             Host: 127.0.0.1\r\n\
             Content-Type: application/json\r\n\
             Content-Length: {}\r\n\
             Connection: close\r\n\r\n",
            body.len()
        );
        stream.write_all(head.as_bytes())?;
        stream.write_all(body)?;
        stream.flush()?;
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw)?;
        let text = String::from_utf8_lossy(&raw).into_owned();
        let status = text
            .split_whitespace()
            .nth(1)
            .and_then(|code| code.parse().ok())
            .ok_or_else(|| anyhow::anyhow!("the front answered no status line: {text:?}"))?;
        Ok((status, text))
    })();
    match result {
        Ok((status, raw)) => {
            answer.status = status;
            answer.raw = raw;
        }
        Err(error) => answer.error = Some(format!("{error:#}")),
    }
    answer
}

/// The front does not start collecting until both requests are queued.
/// Keep their answers by role, independent of arrival or completion order.
fn probe_pair(port: u16) -> anyhow::Result<()> {
    *PAIR_ANSWERS.lock().expect("pair answers") = (None, None);
    let (restore_body, sibling_body) = (first_body(), sibling_body());
    std::thread::scope(|scope| {
        let restore = scope.spawn(move || post(port, &restore_body));
        // Rank 0's first lane is the restored request. Observe its real
        // enqueue before issuing the sibling; collection still waits for both.
        crate::world_proxy::initial_cohort(port)
            .expect("two-lane front gate")
            .wait_for_queued_lanes(1);
        let sibling = scope.spawn(move || post(port, &sibling_body));
        let restore = restore.join().expect("the restore probe thread");
        let sibling = sibling.join().expect("the sibling probe thread");
        *PAIR_ANSWERS.lock().expect("pair answers") = (Some(restore), Some(sibling));
    });
    Ok(())
}

/// Send a clean request on the same front after the failed wave retires.
fn probe_recovery(port: u16) -> anyhow::Result<()> {
    PROBE_ANSWERS.lock().expect("probe answers").clear();
    let first = post(port, &first_body());
    let (retired, _) = RETIRED_CHANGED
        .wait_timeout_while(RETIRED.lock().unwrap(), Duration::from_secs(30), |ranks| {
            !ranks.iter().all(|rank| *rank)
        })
        .unwrap();
    anyhow::ensure!(
        retired.iter().all(|rank| *rank),
        "stuck retiring failed wave: {retired:?}"
    );
    drop(retired);
    let second = post(port, &clean_body());
    let mut answers = PROBE_ANSWERS.lock().expect("probe answers");
    answers.push(first);
    answers.push(second);
    Ok(())
}

/// Capture the ownership state the next wave would inherit. The rank thread
/// calls this after its dispatch loop (including a failed wave's abandon),
/// before the replay's teardown stop.
fn record_final(rank: usize, serving: &Serving) {
    let (pages_in_use, pages_free, pool_frozen) =
        serving.kv_pool.as_ref().map_or((0, 0, false), |pool| {
            let stats = pool.stats();
            (stats.in_use, pool.free_pages(), pool.frozen())
        });
    let lease = serving.prefix_hook.metrics();
    FINAL_RANKS.lock().expect("final ranks").push(FinalRank {
        rank,
        pages_in_use,
        pages_free,
        pool_frozen,
        open_tickets: lease.open_tickets,
        live_entries: lease.live_entries,
        cached_in_use: serving.cached.iter().filter(|entry| entry.in_use).count(),
        cached_shared_readers: serving
            .cached
            .iter()
            .map(|entry| entry.shared_readers)
            .sum(),
        reserved_snapshots: serving.reserved_snapshots.len(),
    });
}

/// The content an answer actually published. A buffered answer is the chat
/// JSON body; a streamed answer is its `choices[0].delta.content` frames. An
/// error frame is not content.
fn published_content(raw: &str) -> String {
    let body = raw.split_once("\r\n\r\n").map_or(raw, |(_, body)| body);
    if let Ok(value) = serde_json::from_str::<serde_json::Value>(body) {
        return value
            .pointer("/choices/0/message/content")
            .and_then(serde_json::Value::as_str)
            .unwrap_or_default()
            .to_string();
    }
    let mut content = String::new();
    for line in body.lines() {
        let Some(payload) = line.strip_prefix("data: ") else {
            continue;
        };
        if payload.trim() == "[DONE]" {
            continue;
        }
        let Ok(value) = serde_json::from_str::<serde_json::Value>(payload) else {
            continue;
        };
        if let Some(delta) = value
            .pointer("/choices/0/delta/content")
            .and_then(serde_json::Value::as_str)
        {
            content.push_str(delta);
        }
    }
    content
}

/// Whether an answer carries a failure, either as its status or as a terminal
/// error the stream surfaced after a started 200.
fn shows_failure(answer: &ProbeAnswer) -> bool {
    answer.status != 200
        || answer.raw.contains("\"error\"")
        || answer.raw.contains("\"response.failed\"")
}

#[test]
fn a_rank_completion_header_exhaustion_does_not_leak_restore_content_or_stop_the_world() {
    let _serial = TEST_LOCK
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    FINAL_RANKS.lock().expect("final ranks").clear();
    *RETIRED.lock().unwrap() = [false; 4];
    let first = first_body();
    let config = SimConfig {
        sessions: 0,
        window_secs: 0,
        turns: 0,
        continuous: true,
        // Boot the real publisher MTP ladder and seed the exact request's
        // checkpoint on every rank, so the first request is a restore hit.
        mtp: true,
        seed_restore_body: Some(first),
        // Rank 2's `restore1` completion row is the one typed failed read.
        completion_read_fault: Some((2, "restore1".to_string())),
        allow_test_requests: true,
        probe_front: Some(probe_recovery),
        rank_finish: Some(record_final),
        wave_finished: Some(note_retirement),
        max_batch: 8,
        max_queue: 32,
        gather_ms: 20,
        speed: 120,
        gate_timeout_ms: 5_000,
        replay_timeout_secs: 30,
        ..SimConfig::default()
    };
    let outcome = run_replay(&config, &[]).expect("the four-rank recovery world boots");

    assert!(
        crate::serve::sim4::completion_fault_fired(),
        "rank 2 never reached the restore1 completion-header read; the seeded request did not \
         stage the MTP restore ladder"
    );
    assert!(
        outcome.abort_reason.is_none(),
        "a rank-local completion-header exhaustion aborted the world: {:?}",
        outcome.abort_reason
    );
    for (rank, failure) in outcome.rank_failures.iter().enumerate() {
        assert!(
            failure.is_none(),
            "rank {rank} left its dispatch loop: {failure:?}"
        );
    }

    let answers = PROBE_ANSWERS.lock().expect("probe answers").clone();
    assert_eq!(answers.len(), 2, "both probe requests ran");
    let failed = &answers[0];
    let clean = &answers[1];
    assert!(
        failed.error.is_none(),
        "the front did not answer the failed restore: {:?}",
        failed.error
    );
    assert_eq!(
        published_content(&failed.raw),
        "",
        "rank 0 streamed content from the failed restore: {:?}",
        failed.raw
    );
    assert!(
        shows_failure(failed),
        "the failed restore was answered as a success: status {} body {:?}",
        failed.status,
        failed.raw
    );

    assert!(
        clean.error.is_none(),
        "the front did not answer the next request: {:?}",
        clean.error
    );
    assert_eq!(
        clean.status, 200,
        "the next clean request did not succeed: {:?}",
        clean.raw
    );
    assert!(
        !published_content(&clean.raw).is_empty(),
        "the next clean request answered no content: {:?}",
        clean.raw
    );

    // The world stayed in lockstep: the failed restore did not make one rank
    // launch a graph another rank skipped, and the next wave's launches are
    // identical. The restore-refusal answer itself is lane-local, so the
    // first request's gate entries carry no extra barrier label.
    let reference = outcome.launches.first().expect("rank 0");
    for (rank, launches) in outcome.launches.iter().enumerate() {
        assert_eq!(
            launches, reference,
            "rank {rank} executed a different ordered launch sequence"
        );
    }

    let finals = FINAL_RANKS.lock().expect("final ranks");
    assert_eq!(finals.len(), 4, "one final state per rank");
    for final_rank in finals.iter() {
        assert!(
            !final_rank.pool_frozen,
            "rank {} froze its page pool",
            final_rank.rank
        );
        assert_eq!(
            final_rank.pages_in_use, 0,
            "rank {} leaked {} page lease(s) ({} free)",
            final_rank.rank, final_rank.pages_in_use, final_rank.pages_free
        );
        assert_eq!(
            final_rank.open_tickets, 0,
            "rank {} left {} prefix ticket(s) open",
            final_rank.rank, final_rank.open_tickets
        );
        assert_eq!(
            final_rank.reserved_snapshots, 0,
            "rank {} reserved {} snapshot row(s) across the failed wave",
            final_rank.rank, final_rank.reserved_snapshots
        );
        assert_eq!(
            final_rank.cached_in_use, 0,
            "rank {} left a cached prefix in use",
            final_rank.rank
        );
        assert_eq!(
            final_rank.cached_shared_readers, 0,
            "rank {} left a cached prefix with a shared reader",
            final_rank.rank
        );
        assert!(
            final_rank.live_entries <= 1,
            "rank {} left {} live prefix entries (the one seeded checkpoint is resident)",
            final_rank.rank,
            final_rank.live_entries
        );
    }
}

/// C>1: the fault belongs to one restored lane, not to its healthy sibling in
/// the same cohort. A whole-wave abort or a manufactured gate-label mismatch
/// that ends the sibling is rejected here even though the server would stay up.
#[test]
fn a_healthy_sibling_in_the_faulted_cohort_still_serves() {
    let _serial = TEST_LOCK
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    FINAL_RANKS.lock().expect("final ranks").clear();
    let config = SimConfig {
        sessions: 0,
        window_secs: 0,
        turns: 0,
        continuous: true,
        mtp: true,
        seed_restore_body: Some(first_body()),
        completion_read_fault: Some((2, "restore1".to_string())),
        probe_front: Some(probe_pair),
        rank_finish: Some(record_final),
        max_batch: 8,
        max_queue: 32,
        // Hold both arrivals for one cohort: the restored lane and its
        // filtered-sampling sibling are admitted together.
        initial_cohort: 2,
        speed: 120,
        gate_timeout_ms: 5_000,
        replay_timeout_secs: 30,
        ..SimConfig::default()
    };
    let outcome = run_replay(&config, &[]).expect("the two-lane recovery world boots");
    assert!(
        crate::serve::sim4::completion_fault_fired(),
        "rank 2 never reached the restore1 completion-header read"
    );
    assert!(
        outcome.abort_reason.is_none(),
        "a one-lane completion-header exhaustion aborted the world: {:?}",
        outcome.abort_reason
    );
    for (rank, failure) in outcome.rank_failures.iter().enumerate() {
        assert!(
            failure.is_none(),
            "rank {rank} left its dispatch loop: {failure:?}"
        );
    }

    let (restored, sibling) = PAIR_ANSWERS.lock().expect("pair answers").clone();
    let restored = restored.expect("the restore lane was answered");
    let sibling = sibling.expect("the sibling lane was answered");
    assert!(
        restored.error.is_none(),
        "the front did not answer the restored lane: {:?}",
        restored.error
    );
    assert_eq!(
        published_content(&restored.raw),
        "",
        "the failed restored lane published content: {:?}",
        restored.raw
    );
    assert!(
        shows_failure(&restored),
        "the restored lane was answered as a success: status {} body {:?}",
        restored.status,
        restored.raw
    );

    assert!(
        sibling.error.is_none(),
        "the healthy sibling was not answered: {:?}",
        sibling.error
    );
    assert_eq!(
        sibling.status, 200,
        "the healthy sibling in the same wave did not succeed: {:?}",
        sibling.raw
    );
    assert!(
        !published_content(&sibling.raw).is_empty(),
        "the healthy sibling published no content: {:?}",
        sibling.raw
    );

    // Same-wave proof: the two lanes must share one wave/gate generation. A
    // whole-wave abort or a next-wave promotion leaves the sibling in a later
    // generation even when its own 200 eventually arrives.
    for (rank, launches) in outcome.launches.iter().enumerate() {
        let generations: std::collections::BTreeSet<u64> = launches
            .iter()
            .map(|(generation, _, _)| *generation)
            .collect();
        assert_eq!(
            generations.len(),
            1,
            "rank {rank}: the sibling and the restored lane did not run in one wave: \
             generations {generations:?}, entries {launches:?}"
        );
    }

    let finals = FINAL_RANKS.lock().expect("final ranks");
    assert_eq!(finals.len(), 4, "one final state per rank");
    for final_rank in finals.iter() {
        assert!(
            !final_rank.pool_frozen,
            "rank {} froze its page pool",
            final_rank.rank
        );
        assert_eq!(
            final_rank.open_tickets, 0,
            "rank {} left {} prefix ticket(s) open",
            final_rank.rank, final_rank.open_tickets
        );
        assert_eq!(
            final_rank.reserved_snapshots, 0,
            "rank {} reserved {} snapshot row(s)",
            final_rank.rank, final_rank.reserved_snapshots
        );
        assert_eq!(
            final_rank.cached_in_use, 0,
            "rank {} left a cached prefix in use",
            final_rank.rank
        );
        assert_eq!(
            final_rank.cached_shared_readers, 0,
            "rank {} left a cached prefix with a shared reader",
            final_rank.rank
        );
    }
}

/// The same typed completion-header exhaustion stays terminal on a caller with
/// no planner to vote it: `mtp_state_transfer_refusal` (the `Fatal` policy) is
/// the single-request/unplanned path. This pins the separate terminal arm so a
/// later recovery change cannot widen the conversion to every MTP ladder read.
#[test]
fn an_unplanned_mtp_restore_read_fault_stays_terminal() {
    let _serial = TEST_LOCK
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    let mut serving = join_restore_serving(PAGE);
    declare_restore_graph(&mut serving);
    let mut state = mtp_staged_ladder(96, 64, 1, 2, 64, 96);
    state.reports.insert(0, mtp_report("restore1", 2, None));
    state.last_prefill += 1;
    state.next = 0;

    crate::serve::sim4::arm_completion_unsettled("restore1");
    let error = serving
        .mtp_state_transfer_refusal(&state, 0)
        .expect_err("the unplanned ladder has no gate vote and must not recover");
    assert!(
        format!("{error:#}").contains(
            "readback at completion-header never settled: 9 copies, 144 unlanded word(s), \
             0 disagreement(s)"
        ),
        "the terminal path lost the typed readback fault: {error:#}"
    );
}
