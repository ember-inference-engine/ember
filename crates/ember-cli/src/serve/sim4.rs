//! SIM4: the four-rank CPU replay simulator.
//!
//! The simulator boots four real [`crate::serve::Serving`] ranks in one test
//! process on the CPU replay seam (no `Session`, scripted publications), gives
//! them one real [`crate::rank_group::RankWorld`] — the real step board, the
//! real launch gate and the real continuous admission protocol — and drives
//! them with real HTTP traffic through the production world front.
//!
//! # What is real
//!
//! * the HTTP front of every rank (`serve::front::run_front`) and the world
//!   front (`world_proxy::run`) over loopback TCP;
//! * request decoding, chat rendering, admission (pages, state rows, snapshot
//!   rows), prefix/session cache bookkeeping and the one ordered step plan;
//! * the launch gate. The CPU build has no device launch, so the gate is the
//!   only execution: every gated entry (a vote or a graph) calls
//!   [`ember_cuda::LaunchGate::wait`] with the production identity
//!   `(generation, ordinal, graph)`.
//!
//! # What is scripted
//!
//! * tokenization is the replay vocabulary (one printable id per character);
//! * the prefill ladder publishes one deterministic token per sampling launch
//!   and the decode step publishes `sim_token(slot, step)`; every later stage
//!   (hold-back, stop, usage, `stream_delta`, lane finishing) is the production
//!   tail (`commit_dense_publications`);
//! * the per-launch wall-clock cost is injected: a prefill chunk is
//!   `prefill_ms`, a decode launch is `decode_ms(width)`, both divided by the
//!   replay speed.
//!
//! # Assertions
//!
//! * every rank executes the identical ordered gate sequence (the gate fails
//!   typed on the first divergence, and the transcript is compared again at
//!   the end);
//! * no launch-gate timeout, no world abort, and every measured request
//!   answered (the world front compares rank bodies and aborts on a content
//!   difference; a per-lane 503/500 fails the assertion);
//! * the session cache records hits (the acceptance trace's prefix reads are
//!   part of the replay's shape).

#[cfg(test)]
mod self_test_tests;
#[cfg(test)]
mod wide;
#[cfg(test)]
pub(crate) use wide::{decode_spec_replay, replay_width_one_cover, SimWideSpec};

#[cfg(test)]
mod hooks;

#[cfg(test)]
pub(super) use hooks::*;

#[cfg(test)]
#[rustfmt::skip]
pub(super) mod sim;

#[cfg(test)]
mod tests {
    use super::sim::{
        assert_replay, assert_replay_allowing, csv_trace, run_replay, synthetic_trace, Exchange,
        Session, SimConfig, SimOutcome, Turn,
    };

    /// One small four-rank continuous replay: two sessions, two turns each, no
    /// injected failures. It proves the whole chain (world front → four real
    /// rank fronts → one step board → one launch gate → scripted publications)
    /// before the acceptance-shaped run pays for it.
    #[test]
    fn sim4_replays_a_small_continuous_window() {
        let config = SimConfig {
            sessions: 2,
            window_secs: 12,
            turns: 2,
            output_tokens: 6,
            first_prompt: 512,
            final_prompt: 1_024,
            speed: 60,
            hang_ups: 0,
            refusals: 0,
            ..SimConfig::default()
        };
        let trace = synthetic_trace(&config);
        assert_eq!(trace.len(), 2, "two sessions start inside the window");
        let outcome = run_replay(&config, &trace).expect("the replay boots");
        assert_replay(&outcome);
        assert!(
            outcome.launches[0].len() > 8,
            "the replay executed only {} gated entries",
            outcome.launches[0].len()
        );
    }

    /// A terminal-prefill export over the real four-rank front. Every rank
    /// drives the same prefill ladder, and each request's ladder closes on a
    /// complete `terminal_prefill<cap>` after encoder-only `prefill<cap>`
    /// chunks, so the request's first token comes from the terminal chunk.
    #[test]
    fn sim4_rehearses_a_terminal_prefill_request() {
        let config = SimConfig {
            sessions: 2,
            speed: 60,
            hang_ups: 0,
            refusals: 0,
            terminal_prefill: true,
            // Enqueue both cold turns before the wave collector starts, so
            // both lanes stage their own ladder rather than joining mid-wave.
            continuous: false,
            initial_cohort: 2,
            ..SimConfig::default()
        };
        // Both cold turns are released at the window's open.
        let trace: Vec<Session> = (0..config.sessions)
            .map(|id| Session {
                id,
                turns: vec![Turn {
                    at: 0.0,
                    prompt_tokens: 5_000 + id * 4_000,
                    output: 6,
                }],
            })
            .collect();
        let outcome = run_replay(&config, &trace).expect("the replay boots");
        assert_replay(&outcome);
        let first = &outcome.prefills[0];
        for (rank, prefills) in outcome.prefills.iter().enumerate() {
            assert_eq!(
                prefills, first,
                "rank {rank} drove a different prefill ladder"
            );
        }
        eprintln!("[ sim4 ] terminal prefill ladder (every rank): {first:?}");
        // Each lane's ladder is cut by its state launches (`init1`,
        // `snapshot1`) into segments of prefill rungs. A segment is
        // encoder-only `prefill<cap>` chunks closed by one complete
        // `terminal_prefill<cap>`, so the state is complete wherever a
        // snapshot or the first decode reads it.
        let mut deferred = 0;
        let slots: std::collections::BTreeSet<i64> = first.iter().map(|(slot, _)| *slot).collect();
        assert_eq!(slots.len(), 2, "both sessions prefilled: {first:?}");
        for slot in slots {
            let ladder: Vec<&str> = first
                .iter()
                .filter(|(at, _)| *at == slot)
                .map(|(_, graph)| graph.as_str())
                .collect();
            for segment in ladder
                .split(|graph| !graph.contains("prefill"))
                .filter(|segment| !segment.is_empty())
            {
                let (last, encoder_only) = segment.split_last().expect("a non-empty segment");
                assert!(
                    last.starts_with("terminal_prefill"),
                    "slot {slot} segment {segment:?} does not close on a terminal chunk"
                );
                assert!(
                    encoder_only
                        .iter()
                        .all(|graph| graph.starts_with("prefill")),
                    "slot {slot} segment {segment:?} launches a terminal chunk early"
                );
                deferred += usize::from(!encoder_only.is_empty());
            }
        }
        assert!(
            deferred > 0,
            "no segment deferred to a terminal chunk: {first:?}"
        );
    }

    /// The official package `2f5e650a`
    /// (`local-inference-lab/DeepSeek-V4.1-Flash-1017-FLARE`, gb202) ships a
    /// signed `ModelContract` byte-identical to the tree's `39dbfb93` fixture.
    /// This replay installs those 171 real graph records and the package's
    /// 8,192-token default chunk, then drives two sessions whose prompts cross
    /// that chunk. Every rank must drive the same ladder: encoder-only
    /// `prefill*` chunks closed by a real `terminal_prefill*` record, with
    /// `prefill8192` at least once, and decode launches after every answered
    /// turn's terminal chunk.
    #[test]
    fn sim4_serves_the_official_2f5e650a_ladder() {
        let config = SimConfig {
            sessions: 2,
            speed: 60,
            hang_ups: 0,
            refusals: 0,
            official_contract: true,
            // The wave front, as above: both first turns form one wave, so the
            // real four-rank prefill path runs for both lanes, and every later
            // turn is its own wave with its own ladder.
            continuous: false,
            initial_cohort: 2,
            ..SimConfig::default()
        };
        // Every prompt crosses the package's 8,192-token chunk; the second
        // turn is one more full conversation (the replay is uncached), so it
        // crosses it again.
        let prompt = |id: usize, turn: usize| 12_000 + id * 2_000 + turn * 8_000;
        let trace: Vec<Session> = (0..config.sessions)
            .map(|id| Session {
                id,
                turns: vec![
                    Turn {
                        at: 0.0,
                        prompt_tokens: prompt(id, 0),
                        output: 6,
                    },
                    Turn {
                        at: 10.0,
                        prompt_tokens: prompt(id, 1),
                        output: 6,
                    },
                ],
            })
            .collect();
        let outcome = run_replay(&config, &trace).expect("the replay boots");
        assert_replay(&outcome);
        let official = crate::contract_stage::terminal_39dbfb93_contract();
        let real: std::collections::BTreeSet<String> = official
            .graphs
            .iter()
            .map(|graph| graph.name.clone())
            .collect();
        assert_eq!(real.len(), 171, "the official export's graph records");
        let first = &outcome.prefills[0];
        for (rank, prefills) in outcome.prefills.iter().enumerate() {
            assert_eq!(
                prefills, first,
                "rank {rank} drove a different prefill ladder"
            );
        }
        eprintln!("[ sim4 ] official 2f5e650a prefill ladder (every rank): {first:?}");

        // Each slot's transcript is cut at its non-prefill launches (`init1`,
        // `restore1`, `snapshot1`) into segments of prefill rungs. A segment
        // is encoder-only `prefill<cap>` chunks closed by one complete
        // `terminal_prefill<cap>`, and every launch must be a record the
        // official contract really declares.
        let mut deferred = 0;
        let mut segments = 0;
        let mut saw_8192 = false;
        let slots: std::collections::BTreeSet<i64> = first.iter().map(|(slot, _)| *slot).collect();
        assert!(!slots.is_empty(), "nothing prefilled: {first:?}");
        for slot in slots {
            let ladder: Vec<&str> = first
                .iter()
                .filter(|(at, _)| *at == slot)
                .map(|(_, graph)| graph.as_str())
                .collect();
            let mut slot_segments = 0;
            for segment in ladder
                .split(|graph| !graph.contains("prefill"))
                .filter(|segment| !segment.is_empty())
            {
                let (last, encoder_only) = segment.split_last().expect("a non-empty segment");
                assert!(
                    last.starts_with("terminal_prefill"),
                    "slot {slot} segment {segment:?} does not close on a terminal chunk"
                );
                assert!(
                    encoder_only
                        .iter()
                        .all(|graph| graph.starts_with("prefill")),
                    "slot {slot} segment {segment:?} launches a terminal chunk early"
                );
                for graph in segment {
                    assert!(
                        real.contains(*graph),
                        "slot {slot} names {graph}, which the official contract does not declare"
                    );
                    saw_8192 |= *graph == "prefill8192";
                }
                deferred += usize::from(!encoder_only.is_empty());
                slot_segments += 1;
            }
            assert!(
                slot_segments > 0,
                "slot {slot} prefilled no segment: {ladder:?}"
            );
            segments += slot_segments;
        }
        // Each session's cold turn is a full ladder above 8,192 tokens, so a
        // run in which both initial lanes really prefilled has at least two
        // deferred segments; one is not enough.
        assert!(
            segments >= 2 && deferred >= 2,
            "both initial lanes must defer a terminal chunk ({segments} segments, \
             {deferred} deferred): {first:?}"
        );
        assert!(saw_8192, "no segment crossed 8,192 tokens: {first:?}");

        // Decode follows each terminal chunk. The gate transcript records the
        // decode launches but not the slot they serve, so the per-session
        // proof is the answered turn: a 200 whose content is longer than the
        // terminal chunk's single token came from decode launches after it.
        let decodes = outcome.launches[0]
            .iter()
            .filter(|(_, _, graph)| graph.starts_with("decode"))
            .count();
        assert!(
            decodes > 0,
            "no decode launch followed the prefills: {:?}",
            outcome.launches[0]
        );
        for session in 0..2 {
            for turn in 0..2 {
                let exchange = outcome
                    .exchanges
                    .iter()
                    .find(|exchange| exchange.session == session && exchange.turn == turn)
                    .unwrap_or_else(|| {
                        panic!(
                            "session {session} turn {turn} never ran: {:?}",
                            outcome.exchanges
                        )
                    });
                assert_eq!(
                    exchange.status,
                    Some(200),
                    "session {session} turn {turn}: {:?}",
                    outcome.exchanges
                );
                assert!(
                    exchange.prompt_tokens > 8_192,
                    "session {session} turn {turn} prompted only {} tokens",
                    exchange.prompt_tokens
                );
                assert!(
                    exchange.answer_len > 1,
                    "session {session} turn {turn} read {} content bytes: the terminal \
                     chunk's one token and no decode",
                    exchange.answer_len
                );
            }
        }
        eprintln!(
            "[ sim4 ] official 2f5e650a: {decodes} decode launches; \
             exchanges (session, turn, status, prompt, content): {:?}",
            outcome
                .exchanges
                .iter()
                .map(|exchange| (
                    exchange.session,
                    exchange.turn,
                    exchange.status,
                    exchange.prompt_tokens,
                    exchange.answer_len
                ))
                .collect::<Vec<_>>()
        );
    }

    /// A streamed Messages row over the real four-rank front. The front relays
    /// rank 0's SSE blocks and publishes the `message_stop` commit only after
    /// the world agreed, so the answer is the Messages lifecycle, not a buffered
    /// JSON body.
    #[test]
    fn sim4_streams_a_messages_row_through_the_world_front() {
        let config = SimConfig {
            sessions: 0,
            turns: 0,
            hang_ups: 0,
            refusals: 0,
            untagged_rows: 0,
            probe_messages: true,
            ..SimConfig::default()
        };
        let trace = Vec::new();
        let outcome = run_replay(&config, &trace).expect("the replay boots");
        let probe = |call: &str| {
            outcome
                .probes
                .iter()
                .find(|probe| probe.call == call)
                .unwrap_or_else(|| panic!("no {call} probe row: {:?}", outcome.probes))
        };
        let stream = probe("messages.stream");
        assert_eq!(stream.status, 200, "{}", stream.body);
        assert!(
            stream.content_type.contains("text/event-stream"),
            "the front answered the Messages stream buffered ({}): {}",
            stream.content_type,
            stream.body
        );
        let body = stream
            .body
            .split_once("\r\n\r\n")
            .map(|(_, body)| body)
            .expect("the raw reply has a header terminator");
        let events: Vec<&str> = body
            .split("\n\n")
            .filter_map(|block| {
                block
                    .lines()
                    .find_map(|line| line.strip_prefix("event: ").map(str::trim))
            })
            .collect();
        assert!(
            events.starts_with(&["message_start", "content_block_start"]),
            "the stream does not open with the message lifecycle: {events:?}"
        );
        assert!(
            events.ends_with(&["content_block_stop", "message_delta", "message_stop"]),
            "the stream does not end with the closing lifecycle: {events:?}"
        );
        let middle = &events[2..events.len() - 3];
        assert!(
            !middle.is_empty(),
            "the stream carries no delta: {events:?}"
        );
        assert!(
            middle.iter().all(|name| *name == "content_block_delta"),
            "the deltas are not the only middle events: {events:?}"
        );
        assert_eq!(
            events
                .iter()
                .filter(|name| **name == "message_stop")
                .count(),
            1,
            "the stream does not commit exactly once: {events:?}"
        );
        assert!(!body.contains("[DONE]"), "{}", stream.body);
        assert!(!body.contains("event: error"), "{}", stream.body);
        for call in ["messages.plain", "messages.document"] {
            let row = probe(call);
            assert_eq!(row.status, 200, "{call} was not answered: {}", row.body);
        }
    }

    /// A Messages row whose `document` block names a file uploaded through the
    /// same front. The batch seam resolves the block into the file's text, so
    /// the row answers and its prompt carries the document; a stale id is still
    /// refused, so acceptance cannot come from dropping the block.
    #[test]
    fn sim4_resolves_a_document_block_from_an_uploaded_file() {
        let config = SimConfig {
            sessions: 0,
            turns: 0,
            hang_ups: 0,
            refusals: 0,
            untagged_rows: 0,
            probe_messages: true,
            ..SimConfig::default()
        };
        let trace = Vec::new();
        let outcome = run_replay(&config, &trace).expect("the replay boots");
        let probe = |call: &str| {
            outcome
                .probes
                .iter()
                .find(|probe| probe.call == call)
                .unwrap_or_else(|| panic!("no {call} probe row: {:?}", outcome.probes))
        };
        let upload = probe("files.upload");
        assert_eq!(upload.status, 200, "{}", upload.body);
        let file_id = serde_json::from_str::<serde_json::Value>(&upload.body)
            .expect("the upload row is JSON")
            .get("id")
            .and_then(serde_json::Value::as_str)
            .expect("the upload row names a file id")
            .to_string();
        assert!(file_id.starts_with("file-api-"), "{file_id}");
        for call in ["messages.plain", "messages.document"] {
            let row = probe(call);
            assert_eq!(row.status, 200, "{call} was not answered: {}", row.body);
        }
        let tokens = |call: &str| {
            serde_json::from_str::<serde_json::Value>(&probe(call).body)
                .expect("the buffered row is JSON")
                .get("usage")
                .and_then(|usage| usage.get("input_tokens"))
                .and_then(serde_json::Value::as_u64)
                .unwrap_or_else(|| panic!("{call} reports no usage.input_tokens"))
        };
        let plain = tokens("messages.plain");
        let document = tokens("messages.document");
        assert!(
            document > plain + 20,
            "the document row's prompt grew by only {} tokens ({plain} -> {document}): the \
             file's text never reached the prompt",
            document.saturating_sub(plain)
        );
        let stale = probe("messages.stale");
        assert_eq!(
            stale.status, 400,
            "a stale file id was not refused: {}",
            stale.body
        );
        assert!(
            stale.body.contains("file_ids do not exist"),
            "the stale row's refusal does not name the missing file: {}",
            stale.body
        );
    }

    /// The CI shape: the trace's 21 concurrent sessions, joined/retired lanes,
    /// cache hits and the injected per-launch costs, at an accelerated clock.
    /// The client has no read deadline and the test has no total wall bound: a
    /// loaded debug host can exceed both without a result change, and the
    /// replay watchdog is the liveness bound that names the stuck ranks.
    #[test]
    fn sim4_replays_the_synthetic_fleet_window() {
        let config = SimConfig::ci();
        let trace = synthetic_trace(&config);
        assert_eq!(trace.len(), 21, "21 sessions start inside the window");
        let outcome = run_replay(&config, &trace).expect("the replay boots");
        assert_replay(&outcome);
        assert!(
            outcome.hits > 0,
            "the replay's turns never restored a cached prefix: {} hits / {} misses",
            outcome.hits,
            outcome.misses
        );
    }

    /// The acceptance trace, when a cell places it: `SIM4_TRACE` names the CSV.
    /// Never committed: the file carries internal cell and session names.
    #[test]
    #[ignore = "needs the internal fleet-usage.csv export: set SIM4_TRACE"]
    fn sim4_replays_the_acceptance_trace() {
        let path = std::env::var("SIM4_TRACE").expect("SIM4_TRACE names fleet-usage.csv");
        // The acceptance window is a clean run by default: the fault
        // injections have their own tests. `SIM4_FAULTS=1` restores the
        // default four hang-ups and two refusals for a stress replay.
        let mut config = SimConfig {
            hang_ups: 0,
            refusals: 0,
            skew_ms: 0,
            ..SimConfig::default()
        };
        if std::env::var("SIM4_FAULTS").is_ok() {
            config.hang_ups = SimConfig::default().hang_ups;
            config.refusals = SimConfig::default().refusals;
            config.skew_ms = SimConfig::default().skew_ms;
        }
        if let Ok(speed) = std::env::var("SIM4_SPEED") {
            config.speed = speed.parse().unwrap_or(config.speed);
        }
        if let Ok(cap) = std::env::var("SIM4_CAP") {
            config.output_cap = cap.parse().unwrap_or(config.output_cap);
        }
        let window: u64 = std::env::var("SIM4_WINDOW")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(360);
        let sessions = std::env::var("SIM4_SESSIONS")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(21usize);
        let trace = csv_trace(std::path::Path::new(&path), window, sessions)
            .expect("the acceptance trace parses");
        assert_eq!(
            trace.len(),
            sessions.min(21),
            "the busiest window holds the requested sessions"
        );
        let outcome = run_replay(&config, &trace).expect("the replay boots");
        assert_replay(&outcome);
        if config.hang_ups == 0 {
            assert_eq!(
                outcome.exchanges.len(),
                trace
                    .iter()
                    .map(|session| session.turns.len())
                    .sum::<usize>(),
                "the clean replay must finish every recorded turn"
            );
        }
    }

    /// Every measured request must be answered: a client exchange with no
    /// status is a failure of the replay, not an implicit success. The
    /// hang-up arm passes an explicit allowance; a clean arm allows none.
    #[test]
    #[should_panic(expected = "requests were not answered")]
    fn sim4_rejects_a_replay_with_an_unanswered_exchange() {
        let exchange = |session: usize, status: Option<u16>| Exchange {
            session,
            turn: 0,
            status,
            body_len: 0,
            answer_len: 0,
            prompt_tokens: 0,
            cached_tokens: 0,
            at: 0.0,
            stale_join: false,
        };
        let outcome = SimOutcome {
            launches: vec![vec![(1, 1, "vote".to_string())]; 4],
            drop_launch_lens: None,
            exchanges: vec![exchange(0, Some(200)), exchange(1, None)],
            untagged: Vec::new(),
            probes: Vec::new(),
            abort_reason: None,
            stuck: None,
            load_answers: Vec::new(),
            prefills: vec![Vec::new(); 4],
            injected: false,
            hits: 0,
            misses: 0,
            restores: 0,
            extensions: 0,
            wall: std::time::Duration::ZERO,
            rank_failures: vec![None; 4],
        };
        assert_replay_allowing(&outcome, 0);
    }
}

#[cfg(test)]
mod issue464 {
    use super::sim::{assert_replay, run_replay, synthetic_trace, SimConfig};

    /// The replay-6 shape on CPU: four ranks, continuous admission, one long
    /// wave, and a cohort that reaches two ranks' own ports without the world
    /// front's tag (`UNTAGGED_WAVE`, `u64::MAX`). Before #466 the untagged
    /// cohort voted at the world launch gate with an identity no tagged wave
    /// could pair; the gate parked until its deadline and poisoned the world
    /// (#464). With #466 the cohort is refused before any gate entry and the
    /// world stays up.
    ///
    /// This is the acceptance regression. It failed on the pre-#466 base with
    /// `rank 0 waiting at wave 18446744073709551615 entry 51 'vote'; rank 1/2/3
    /// at wave 2 entry 50 'decode1'`, the exact dump replay 6 printed, and
    /// passes on #466's merge (`7f7d8ae3`). It runs in CI now that the fix is
    /// on main.
    #[test]
    fn an_untagged_cohort_does_not_split_the_world() {
        let config = SimConfig {
            sessions: 6,
            window_secs: 60,
            turns: 8,
            output_tokens: 16,
            output_cap: 16,
            speed: 40,
            first_prompt: 4_096,
            final_prompt: 8_192,
            hang_ups: 0,
            refusals: 0,
            untagged_rows: 4,
            skew_ms: 0,
            ..SimConfig::default()
        };
        let trace = synthetic_trace(&config);
        assert_eq!(trace.len(), 6, "six sessions run through the window");
        let outcome = run_replay(&config, &trace).expect("the replay boots");
        assert!(
            outcome.abort_reason.is_none(),
            "the untagged cohort poisoned the world: {:?}",
            outcome.abort_reason
        );
        assert_replay(&outcome);
        assert_eq!(
            outcome.untagged.len(),
            config.untagged_rows.max(2) * 2,
            "the injector did not land on both ranks: {:?}",
            outcome.untagged
        );
        assert!(
            outcome.untagged.iter().all(|status| *status == 400),
            "an untagged row was not refused with 400: {:?}",
            outcome.untagged
        );
    }
}

#[cfg(test)]
mod modes {
    use super::sim::{
        assert_replay, assert_replay_allowing, run_replay, synthetic_trace, Session, SimConfig,
        Turn,
    };

    /// Eight streams of 2,048 tokens, each read to 200 tokens and dropped —
    /// the public tool's cell ending. The front must close every rank's lane
    /// socket when the client goes away, or the ranks keep the eight lanes
    /// packed to `max_tokens`; the launch logs after the drop count exactly
    /// those rounds. Count through retirement, not through a fixed window
    /// that might truncate the regression before it reaches max_tokens.
    #[test]
    fn sim4_retires_eight_streams_when_the_client_goes_away() {
        let config = SimConfig {
            sessions: 8,
            window_secs: 0,
            turns: 1,
            output_tokens: 2_048,
            output_cap: 2_048,
            speed: 60,
            // Preserve the default 10 ms width-8 decode cadence at `speed: 60`
            // (~166 us/step) instead of `Duration::from_millis(10 / 60) == 0`,
            // which otherwise spins zero-sleep decode steps in release builds
            // faster than loopback TCP FIN propagation.
            decode_us_by_width: Some(std::sync::Arc::new(vec![10_000; 8])),
            first_prompt: 128,
            final_prompt: 128,
            continuous: true,
            max_batch: 8,
            max_queue: 8,
            gather_ms: 20,
            hang_ups: 0,
            drop_after_tokens: Some(200),
            initial_cohort: 8,
            refusals: 0,
            untagged_rows: 0,
            skew_ms: 0,
            read_timeout_secs: 10,
            replay_timeout_secs: 30,
            ..SimConfig::default()
        };
        let trace: Vec<Session> = (0..8)
            .map(|id| Session {
                id,
                turns: vec![Turn {
                    at: 0.0,
                    prompt_tokens: 128,
                    output: 2_048,
                }],
            })
            .collect();
        let outcome = run_replay(&config, &trace).expect("the drop replay boots");
        assert!(
            outcome.abort_reason.is_none(),
            "the world aborted when the clients left: {:?}",
            outcome.abort_reason
        );
        assert_eq!(
            outcome
                .exchanges
                .iter()
                .filter(|exchange| exchange.status.is_none())
                .count(),
            8,
            "every stream must end at the client's drop: {:?}",
            outcome.exchanges
        );
        for (rank, launches) in outcome.launches.iter().enumerate() {
            assert_eq!(
                launches, &outcome.launches[0],
                "rank {rank} executed a different ordered launch sequence"
            );
        }
        let lens = outcome
            .drop_launch_lens
            .as_ref()
            .expect("every client dropped mid-stream");
        let mut packed = Vec::new();
        for (rank, launches) in outcome.launches.iter().enumerate() {
            let after = &launches[lens[rank]..];
            let decode = after
                .iter()
                .filter(|(_, _, graph)| graph.starts_with("decode"))
                .count();
            packed.push(decode);
        }
        eprintln!("[ sim4 ] client drop: {packed:?} decode launches after the close (rank order)");
        assert!(
            packed.iter().all(|decode| *decode <= 16),
            "the dropped lanes stayed packed for {packed:?} decode launches after the clients \
             closed (rank order; the unfixed front ran to max_tokens)"
        );
    }

    /// The wave arm: the world front collects one cohort at a time and every
    /// rank runs `handle_batch` with no admission context. The plan board, the
    /// launch gate and the session cache are the same ones the continuous arm
    /// uses; only the front's cohort loop differs.
    #[test]
    fn sim4_replays_a_wave_window() {
        let config = SimConfig {
            sessions: 3,
            window_secs: 60,
            turns: 3,
            output_tokens: 5,
            output_cap: 5,
            speed: 60,
            first_prompt: 512,
            final_prompt: 1_024,
            continuous: false,
            hang_ups: 0,
            refusals: 0,
            untagged_rows: 0,
            skew_ms: 0,
            ..SimConfig::default()
        };
        let trace = synthetic_trace(&config);
        assert_eq!(trace.len(), 3);
        let outcome = run_replay(&config, &trace).expect("the wave replay boots");
        assert_replay(&outcome);
        assert!(
            outcome.launches[0].len() > 4,
            "the wave arm executed {} gated entries",
            outcome.launches[0].len()
        );
    }

    /// A client that hangs up mid-turn is a lane event, not a world event: the
    /// ranks retire it through the plan, the sibling turns still answer, and no
    /// rank leaves the launch stream.
    ///
    /// Ignored: it is a timing-sensitive reproducer, not a gate. It passed 5/5
    /// at `6e114e1d`; at `9d074b89` and `15eb954e` it failed two or three of
    /// five serial runs. A lane of an announced two-lane wave does not reach
    /// that rank's queue: all four ranks log `Lost { present: 1 }`, the ranks
    /// bail, and the world front reads the closed rank port as `response has no
    /// header terminator`. `send_wave_continuous` already re-checks
    /// `admission.is_canceled` after both a parse failure and a read failure,
    /// so this is not the cancel/delivery race the first draft claimed; the
    /// front-side loss itself is unexplained, and no `world_proxy` fix is
    /// claimed. Run it serially with `tools/sim4 --ignored`; the seeded CI trace
    /// and the #464 regression are the gates.
    #[test]
    #[ignore = "timing-sensitive front lane loss; run serially as a reproducer"]
    fn sim4_replays_a_window_with_client_hang_ups() {
        let config = SimConfig {
            sessions: 4,
            window_secs: 90,
            turns: 6,
            output_tokens: 6,
            output_cap: 6,
            speed: 60,
            first_prompt: 1_024,
            final_prompt: 2_048,
            continuous: true,
            hang_ups: 2,
            refusals: 0,
            untagged_rows: 0,
            skew_ms: 0,
            ..SimConfig::default()
        };
        let trace = synthetic_trace(&config);
        let outcome = run_replay(&config, &trace).expect("the hang-up replay boots");
        // The configured `None` hang-ups count as failures now, plus the one
        // extra non-200 allowance the arm previously gave unexpected refusals.
        assert_replay_allowing(&outcome, config.hang_ups * 2 + 1);
        assert_eq!(
            outcome
                .exchanges
                .iter()
                .filter(|e| e.status.is_none())
                .count(),
            config.hang_ups,
            "not every scheduled client hung up after its cohort was formed"
        );
        assert!(
            outcome.exchanges.iter().any(|e| e.status == Some(200)),
            "the siblings did not answer"
        );
    }
}

#[cfg(test)]
mod faults {
    use super::sim::{
        assert_replay, assert_replay_allowing, poll_health_while_a_rank_builds, run_replay,
        synthetic_trace, SimConfig,
    };

    /// One rank reads a restore row that is not this request's endpoint. The
    /// refusal is a world decision: the next plan retires the lane on every
    /// rank, the siblings keep decoding, and the world does not abort. The
    /// client may receive the typed world refusal, so up to two non-200
    /// answers are allowed.
    ///
    /// Wave admission, so every hit runs its prefill ladder and rank 2 reads
    /// the armed restore row. The continuous replay admits a lane that joins a
    /// running wave decode-ready, with no ladder (`serve/continuous.rs`); a hit
    /// there reads no restore row, so whether the refusal fired depended on a
    /// wave draining between turns, and under a loaded runner none did.
    #[test]
    fn sim4_replays_a_window_with_one_rank_refusing_a_restore() {
        let config = SimConfig {
            sessions: 4,
            window_secs: 90,
            turns: 1,
            output_tokens: 8,
            output_cap: 8,
            speed: 60,
            first_prompt: 1_024,
            final_prompt: 2_048,
            continuous: false,
            hang_ups: 0,
            refusals: 1,
            untagged_rows: 0,
            skew_ms: 0,
            ..SimConfig::default()
        };
        let trace = synthetic_trace(&config);
        let outcome = run_replay(&config, &trace).expect("the refusal replay boots");
        assert!(
            outcome.abort_reason.is_none(),
            "a rank-local refusal aborted the world: {:?}",
            outcome.abort_reason
        );
        assert_replay_allowing(&outcome, 2);
        assert!(
            outcome.restores > 0,
            "the refusal never hit a restore ({} exchanges, {} hits)",
            outcome.exchanges.len(),
            outcome.hits
        );
    }

    /// The baseline assertions still hold when the injection is off.
    #[test]
    fn sim4_refusal_control_is_clean() {
        let config = SimConfig {
            sessions: 3,
            window_secs: 60,
            turns: 3,
            output_tokens: 6,
            output_cap: 6,
            speed: 60,
            first_prompt: 512,
            final_prompt: 1_024,
            continuous: true,
            hang_ups: 0,
            refusals: 0,
            untagged_rows: 0,
            skew_ms: 0,
            ..SimConfig::default()
        };
        let trace = synthetic_trace(&config);
        let outcome = run_replay(&config, &trace).expect("the control replay boots");
        assert_replay(&outcome);
        assert_eq!(outcome.restores, 0, "the control injected a refusal");
    }

    /// `/health` is a liveness probe: the deferred catalogue seed runs on each
    /// rank's dispatch thread for 91-104 s (GPU 4) and must never hold the
    /// answer. The rank fronts answer from the last published seed counts, so
    /// a rank parked inside a build still answers each poll with the graph
    /// status it published before the build.
    ///
    /// The build cannot return until the client finishes its polls. This is not
    /// evidence for the mapping-walk fix, because a sim boot installs no Engram
    /// warm and `counters()` would have returned the default either way; the
    /// mapping-walk half is covered by
    /// `engram_resident::tests::the_health_view_reads_the_published_sample_without_walking_the_mappings`.
    #[test]
    fn sim4_answers_health_while_a_rank_is_inside_a_build() {
        if !super::sim::isolated_health_cell() {
            return;
        }
        let config = SimConfig::ci();
        let answers = poll_health_while_a_rank_builds(&config, 40)
            .expect("the four-rank boot answers /health while rank 0 builds");
        assert_eq!(answers.len(), 40, "a poll went unanswered");
        for (index, body) in answers.iter().enumerate() {
            assert_eq!(body["status"], "ok", "poll {index}: {body}");
            assert_eq!(body["graphs_ready"], false, "poll {index}");
            assert_eq!(body["graphs_seeded"], 18, "poll {index}");
            assert_eq!(body["graphs_lazy"], 125, "poll {index}");
            assert_eq!(body["graphs_lazy_reason"], "deferred", "poll {index}");
        }
    }
}

/// A fuzzer for the rank-local inputs the vote-barrier class abuses: one
/// rank, one named input, one seam invocation. The simulator, the step plan,
/// the launch gate and the world front stay production.
#[cfg(test)]
mod fuzz {
    use super::sim::{
        c32_trace, restore_pair_trace, run_replay, Exchange, Session, SimConfig, SimOutcome,
    };
    use super::{Perturbation, RankLocalInput};

    /// What one injected replay did. `Typed503` is the acceptable rank-local
    /// failure: the world stayed up and the lane was answered with a typed
    /// service-unavailable shape. `WrongAnswer` is a 200 answer that does not
    /// match the control's content length, i.e. the divergence reached the
    /// client without aborting the world.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum OutcomeClass {
        Clean,
        /// A world-agreed retirement or early end: every rank answered 200 and
        /// the plan named the end (the page-growth `PoolExhausted` class).
        TypedFinish,
        Typed503,
        WrongAnswer,
        Abort,
        Hang,
        Error500,
        OtherStatus(u16),
        NotFired,
    }

    impl OutcomeClass {
        fn name(self) -> String {
            match self {
                Self::OtherStatus(status) => format!("other-{status}"),
                other => format!("{other:?}").to_ascii_lowercase(),
            }
        }
    }

    fn control_index(
        control: &[Exchange],
    ) -> std::collections::BTreeMap<(usize, usize), (Option<u16>, usize)> {
        control
            .iter()
            .map(|exchange| {
                (
                    (exchange.session, exchange.turn),
                    (exchange.status, exchange.answer_len),
                )
            })
            .collect()
    }

    fn status_summary(outcome: &SimOutcome) -> String {
        let mut counts: std::collections::BTreeMap<String, usize> = Default::default();
        for exchange in &outcome.exchanges {
            let key = match exchange.status {
                None => "none".to_string(),
                Some(500) if exchange.stale_join => "500-stale-join".to_string(),
                Some(status) => status.to_string(),
            };
            *counts.entry(key).or_default() += 1;
        }
        format!("{counts:?}")
    }

    fn classify(input: RankLocalInput, outcome: &SimOutcome, control: &[Exchange]) -> OutcomeClass {
        if !outcome.injected {
            return OutcomeClass::NotFired;
        }
        // The watchdog and the unanswered-exchange snapshot are the explicit
        // hang verdict; their abort reason names the stuck ranks.
        if outcome.stuck.is_some() {
            return OutcomeClass::Hang;
        }
        if let Some(reason) = outcome.abort_reason.as_deref() {
            let lower = reason.to_ascii_lowercase();
            let hang = lower.contains("timed out")
                || lower.contains("timeout")
                || lower.contains("deadline");
            return if hang {
                OutcomeClass::Hang
            } else {
                OutcomeClass::Abort
            };
        }
        let mut statuses = Vec::new();
        for exchange in &outcome.exchanges {
            match exchange.status {
                None | Some(0) => return OutcomeClass::Hang,
                Some(status) => statuses.push(status),
            }
        }
        if statuses.contains(&502) {
            return OutcomeClass::Abort;
        }
        // A failed wave refuses an announced join cohort it cannot promote
        // (partially adopted) with 500 `admission_boundary_stale`. Whether a
        // turn-0 request reached the initial cohort or arrived as a join is
        // client timing, so that refusal belongs to the failed wave's typed
        // answer; any other 500 is untyped.
        let untyped_500 = outcome
            .exchanges
            .iter()
            .any(|exchange| exchange.status == Some(500) && !exchange.stale_join);
        if untyped_500 {
            return OutcomeClass::Error500;
        }
        // The failed wave's typed answer is a 503 on the lanes it failed, or
        // the 500 `admission_boundary_stale` on an announced join cohort it
        // could not promote (partially adopted). Both belong to the typed-503
        // class; any other 500 was rejected as untyped above.
        let typed_failed_wave = statuses.contains(&503)
            || outcome
                .exchanges
                .iter()
                .any(|exchange| exchange.status == Some(500) && exchange.stale_join);
        if typed_failed_wave {
            return OutcomeClass::Typed503;
        }
        if let Some(status) = statuses.iter().find(|status| **status != 200) {
            return OutcomeClass::OtherStatus(*status);
        }
        // Every request answered 200. A length that differs from the control
        // is this replay's wrong answer: the scripted token source is the same
        // per step, so only a lost or duplicated token changes the length.
        let control = control_index(control);
        for exchange in &outcome.exchanges {
            let Some((control_status, control_len)) =
                control.get(&(exchange.session, exchange.turn))
            else {
                continue;
            };
            if *control_status != Some(200) {
                return OutcomeClass::WrongAnswer;
            }
            if exchange.answer_len != *control_len {
                // The page-growth injection is a plan fact: `PoolExhausted`
                // retires the lane on every rank, so the shorter 200 answer is
                // the world's decision, not a silent divergence.
                return if input == RankLocalInput::PageGrowth {
                    OutcomeClass::TypedFinish
                } else {
                    OutcomeClass::WrongAnswer
                };
            }
        }
        OutcomeClass::Clean
    }

    fn outcome_with(exchanges: Vec<Exchange>, injected: bool) -> SimOutcome {
        SimOutcome {
            launches: vec![Vec::new(); 4],
            drop_launch_lens: None,
            exchanges,
            untagged: Vec::new(),
            probes: Vec::new(),
            abort_reason: None,
            stuck: None,
            load_answers: Vec::new(),
            prefills: vec![Vec::new(); 4],
            injected,
            hits: 0,
            misses: 0,
            restores: 0,
            extensions: 0,
            wall: std::time::Duration::ZERO,
            rank_failures: vec![None; 4],
        }
    }

    fn exchange(status: Option<u16>, stale_join: bool) -> Exchange {
        Exchange {
            session: 0,
            turn: 0,
            status,
            body_len: 0,
            answer_len: 0,
            prompt_tokens: 0,
            cached_tokens: 0,
            at: 0.0,
            stale_join,
        }
    }

    /// A failed wave's refused join (`500 admission_boundary_stale`) is the
    /// wave's typed answer, even when no lane of that outcome carries a 503.
    /// An untyped 500 remains `error500`.
    #[test]
    fn a_stale_join_500_is_a_typed_failed_wave_answer() {
        let stale = outcome_with(
            vec![exchange(Some(200), false), exchange(Some(500), true)],
            true,
        );
        assert_eq!(
            classify(RankLocalInput::ClockDeadline, &stale, &[]),
            OutcomeClass::Typed503,
            "500 admission_boundary_stale join must count as the failed wave's typed answer"
        );
        let untyped = outcome_with(vec![exchange(Some(500), false)], true);
        assert_eq!(
            classify(RankLocalInput::ClockDeadline, &untyped, &[]),
            OutcomeClass::Error500,
            "a 500 that is not admission_boundary_stale stays an untyped error"
        );
    }

    /// The fuzzer's schedule: a seed and an input name choose one rank and one
    /// seam invocation. Deterministic and independent of the replay's own
    /// scheduling.
    fn schedule(input: RankLocalInput, seed: u64) -> (usize, u64) {
        let mut mixed = seed
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add((input as u64).wrapping_mul(0xD1B5_4A32_D192_ED03));
        let mut next = || {
            mixed = mixed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = mixed;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        let rank = (next() % 4) as usize;
        let at = 1 + next() % 4;
        (rank, at)
    }

    fn shape_configs() -> [(&'static str, SimConfig, fn(&SimConfig) -> Vec<Session>); 2] {
        [
            (
                "c32",
                SimConfig {
                    gate_timeout_ms: 5_000,
                    // 512-token answers take ~5 s in debug; 15 s bounds a
                    // stranded wave without masking it as a slow answer.
                    read_timeout_secs: 15,
                    // The sweep's own bound: a deeper hang that outlives the
                    // client read timeout fails here instead of parking the
                    // test process for the default 900 s.
                    replay_timeout_secs: 30,
                    ..SimConfig::c32()
                },
                c32_trace as fn(&SimConfig) -> Vec<Session>,
            ),
            (
                "restore",
                SimConfig {
                    gate_timeout_ms: 5_000,
                    read_timeout_secs: 15,
                    replay_timeout_secs: 30,
                    // The arm's pages are 128 tokens and admission reserves
                    // one page of answer, so its CPU cap never grows a page.
                    // The fuzzer needs the growth seam reachable repeatedly
                    // inside the cap: 32-token pages and a 96-token answer
                    // give growth calls at steps 32, 64 and 96.
                    page_tokens: 32,
                    output_tokens: 96,
                    output_cap: 96,
                    ..SimConfig::restore_pairs()
                },
                restore_pair_trace as fn(&SimConfig) -> Vec<Session>,
            ),
        ]
    }

    /// The fuzz gate's shapes: the two default-boot shapes, shrunk so one cell
    /// runs in about a second in debug while every seam stays reachable.
    fn fast_shape_configs() -> [(&'static str, SimConfig, fn(&SimConfig) -> Vec<Session>); 2] {
        [
            (
                "c32",
                SimConfig {
                    gate_timeout_ms: 5_000,
                    ..SimConfig::fast_c32()
                },
                c32_trace as fn(&SimConfig) -> Vec<Session>,
            ),
            (
                "restore",
                SimConfig {
                    gate_timeout_ms: 5_000,
                    ..SimConfig::fast_restore()
                },
                restore_pair_trace as fn(&SimConfig) -> Vec<Session>,
            ),
        ]
    }

    /// The class each named input must produce on both shapes. The first two
    /// fail their wave typed with the world up: a rank-local sampled read that
    /// leaves the plan settles the lane on that rank alone, its reduced-cohort
    /// vote meets its peers' launch at the same gate entry, and that
    /// pre-launch disagreement is wave-scoped (`#998`); a rank-local
    /// publication miss is retired by the boundary plan on every rank. Neither
    /// is a wrong answer. `page-growth` is a plan-owned early end;
    /// `pending-joins` and `cache-lookup` are plan-agreed clean runs; the clock
    /// check must fail the wave typed, not hang.
    fn expected_class(input: RankLocalInput) -> OutcomeClass {
        match input {
            RankLocalInput::SampledToken | RankLocalInput::DecodeReadback => OutcomeClass::Typed503,
            RankLocalInput::PendingJoins | RankLocalInput::CacheLookup => OutcomeClass::Clean,
            RankLocalInput::PageGrowth => OutcomeClass::TypedFinish,
            RankLocalInput::ClockDeadline => OutcomeClass::Typed503,
        }
    }

    /// The config for one fast cell: seed 0 for every cell. The 32-lane C32
    /// clock cell runs one turn instead of two: the failed wave is then the
    /// only cohort, so the seam's typed-503 verdict cannot be masked by the
    /// #508 join-cohort hang. The join cohort stays covered by the other five
    /// C32 cells and by the ignored full sweep, which fails on the hang.
    fn fast_config(shape: &str, base: &SimConfig, input: RankLocalInput) -> SimConfig {
        let mut config = SimConfig {
            seed: base.seed,
            ..base.clone()
        };
        if shape == "c32" && input == RankLocalInput::ClockDeadline {
            config.turns = 1;
        }
        config
    }

    /// The PR gate: one seed per (shape, input) cell on the fast shapes. It
    /// runs one control per (shape, seed) and the twelve injections; a cell
    /// whose injection never fired, whose verdict changed, or which hangs
    /// fails with the watchdog's stuck-ranks snapshot. The cell count is the
    /// bound: a wall-clock budget measures the CI host's load, not the code,
    /// and failed at 69 s with every cell at its expected verdict. The full
    /// seed band stays behind `SIM4_FUZZ_SEEDS` in the ignored sweep.
    #[test]
    fn sim4_fuzz_fast_profile() {
        let started = std::time::Instant::now();
        let expected_cells = fast_shape_configs().len() * RankLocalInput::ALL.len();
        let mut cells = 0usize;
        let mut controls: std::collections::BTreeMap<(&'static str, usize), Vec<Exchange>> =
            Default::default();
        for (shape, base, trace_of) in fast_shape_configs() {
            for input in RankLocalInput::ALL {
                let config = fast_config(shape, &base, input);
                let trace = trace_of(&config);
                let control_key = (shape, config.turns);
                if let std::collections::btree_map::Entry::Vacant(entry) =
                    controls.entry(control_key)
                {
                    let control = run_replay(&config, &trace).unwrap_or_else(|error| {
                        panic!("{shape} fast control turns {}: {error:#}", config.turns)
                    });
                    assert!(
                        control.abort_reason.is_none() && control.stuck.is_none(),
                        "{shape} fast control turns {} aborted: {:?}",
                        config.turns,
                        control.abort_reason
                    );
                    assert!(
                        control
                            .exchanges
                            .iter()
                            .all(|exchange| exchange.status == Some(200)),
                        "{shape} fast control turns {} was not clean: {:?}",
                        config.turns,
                        control
                            .exchanges
                            .iter()
                            .map(|exchange| (exchange.session, exchange.turn, exchange.status))
                            .collect::<Vec<_>>()
                    );
                    entry.insert(control.exchanges);
                }
                let control_exchanges = controls
                    .get(&control_key)
                    .expect("the control for this shape and turn count");
                let (rank, at) = schedule(input, 0);
                let injected = SimConfig {
                    perturbation: Some(Perturbation { input, rank, at }),
                    ..config.clone()
                };
                let outcome = run_replay(&injected, &trace)
                    .unwrap_or_else(|error| panic!("{shape} fast {}: {error:#}", input.name()));
                let class = classify(input, &outcome, control_exchanges);
                let answered = outcome
                    .exchanges
                    .iter()
                    .filter(|exchange| exchange.status == Some(200))
                    .count();
                eprintln!(
                    "[ sim4 fuzz fast ] {shape} {:<14} turns {} rank {rank} at {at} -> \
                     {:<12} answered {}/{} statuses {} abort {:?}",
                    input.name(),
                    config.turns,
                    class.name(),
                    answered,
                    outcome.exchanges.len(),
                    status_summary(&outcome),
                    outcome.abort_reason,
                );
                assert!(
                    outcome.injected,
                    "{shape} {} did not fire at rank {rank} ordinal {at}; the fast shape no \
                     longer reaches that seam",
                    input.name()
                );
                if let Some(stuck) = &outcome.stuck {
                    panic!("{shape} {} hung: {stuck}", input.name());
                }
                assert_eq!(
                    class,
                    expected_class(input),
                    "{shape} {}: abort {:?} stuck {:?} statuses {}",
                    input.name(),
                    outcome.abort_reason,
                    outcome.stuck,
                    status_summary(&outcome)
                );
                cells += 1;
            }
        }
        let elapsed = started.elapsed();
        eprintln!("[ sim4 fuzz fast ] {cells} cells in {elapsed:?}");
        assert_eq!(
            cells, expected_cells,
            "the fast profile skipped a cell: {cells} of {expected_cells} ran in {elapsed:?}"
        );
    }

    /// The known #508 hang, pinned as the bounded diagnostic: seed 0 on the
    /// 32-lane C32 shape fails the wave typed, then leaves the joining cohort
    /// unanswered. The watchdog snapshot must name every rank. This is
    /// ignored until #508 fixes the hang and the verdict stops being `hang`.
    #[test]
    #[ignore = "#508: the C32 clock seed 0 join-cohort hang; pins the bounded stuck-ranks failure"]
    fn the_known_clock_hang_fails_bounded_with_stuck_ranks() {
        let base = SimConfig {
            gate_timeout_ms: 5_000,
            ..SimConfig::fast_c32()
        };
        let config = SimConfig {
            seed: base.seed,
            ..base
        };
        let trace = c32_trace(&config);
        let (rank, at) = schedule(RankLocalInput::ClockDeadline, 0);
        let injected = SimConfig {
            perturbation: Some(Perturbation {
                input: RankLocalInput::ClockDeadline,
                rank,
                at,
            }),
            ..config
        };
        let started = std::time::Instant::now();
        let outcome = run_replay(&injected, &trace).expect("the seeded hang replay boots");
        let elapsed = started.elapsed();
        let class = classify(RankLocalInput::ClockDeadline, &outcome, &[]);
        let stuck = outcome
            .stuck
            .as_deref()
            .unwrap_or_else(|| panic!("the hang produced no snapshot: {:?}", outcome.abort_reason));
        eprintln!("[ sim4 hang ] {elapsed:?}: {stuck}");
        assert_eq!(class, OutcomeClass::Hang, "{stuck}");
        for peer in 0..4 {
            assert!(
                stuck.contains(&format!("rank {peer}")),
                "the snapshot does not name rank {peer}: {stuck}"
            );
        }
        assert!(
            stuck.contains("initial cohort"),
            "the snapshot does not name the front's held cohort: {stuck}"
        );
    }

    /// The table: each named rank-local input, both default-boot shapes, over
    /// a seed band. A row is `(shape, seed, input, rank, at, class, abort)`.
    ///
    /// Ignored: it is an exploration sweep, not the PR gate. Set
    /// `SIM4_FUZZ_SEEDS` (default 4) for the band and run
    /// `tools/sim4 --ignored sim4_fuzzes_rank_local_inputs --nocapture`.
    #[test]
    #[ignore = "the rank-local fuzzer: set SIM4_FUZZ_SEEDS and run --nocapture"]
    fn sim4_fuzzes_rank_local_inputs() {
        let seeds: u64 = std::env::var("SIM4_FUZZ_SEEDS")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(4);
        let mut table: Vec<(
            &str,
            u64,
            RankLocalInput,
            usize,
            u64,
            OutcomeClass,
            Option<String>,
        )> = Vec::new();
        let mut controls = 0usize;
        for (shape, base, trace_of) in shape_configs() {
            for seed in 0..seeds {
                let config = SimConfig {
                    seed: base.seed ^ seed,
                    ..base.clone()
                };
                let trace = trace_of(&config);
                let control = run_replay(&config, &trace)
                    .unwrap_or_else(|error| panic!("{shape} seed {seed} control: {error:#}"));
                assert!(
                    control.abort_reason.is_none(),
                    "{shape} seed {seed}: the control aborted: {:?}",
                    control.abort_reason
                );
                assert!(
                    control
                        .exchanges
                        .iter()
                        .all(|exchange| exchange.status == Some(200)),
                    "{shape} seed {seed}: the control was not clean: {:?}",
                    control
                        .exchanges
                        .iter()
                        .map(|exchange| (exchange.session, exchange.turn, exchange.status))
                        .collect::<Vec<_>>()
                );
                controls += 1;
                for input in RankLocalInput::ALL {
                    let (rank, at) = schedule(input, seed);
                    let injected = SimConfig {
                        perturbation: Some(Perturbation { input, rank, at }),
                        ..config.clone()
                    };
                    let outcome = run_replay(&injected, &trace).unwrap_or_else(|error| {
                        panic!("{shape} seed {seed} {}: {error:#}", input.name())
                    });
                    let class = classify(input, &outcome, &control.exchanges);
                    let answered = outcome
                        .exchanges
                        .iter()
                        .filter(|e| e.status == Some(200))
                        .count();
                    eprintln!(
                        "[ sim4 fuzz ] {shape} seed {seed} {:<14} rank {rank} at {at} -> \
                         {:<12} answered {}/{} statuses {} abort {:?}",
                        input.name(),
                        class.name(),
                        answered,
                        outcome.exchanges.len(),
                        status_summary(&outcome),
                        outcome.abort_reason,
                    );
                    table.push((shape, seed, input, rank, at, class, outcome.abort_reason));
                }
            }
        }
        eprintln!(
            "[ sim4 fuzz ] {controls} clean controls, {} injections",
            table.len()
        );
        // The matrix is the deliverable; no finding is asserted away. A
        // `not-fired` row is real data too: the seed's seam invocation was
        // never reached on that shape.
        let mut matrix: std::collections::BTreeMap<
            (&str, &str),
            std::collections::BTreeMap<String, usize>,
        > = Default::default();
        for (shape, _, input, _, _, class, _) in &table {
            *matrix
                .entry((*shape, input.name()))
                .or_default()
                .entry(class.name())
                .or_default() += 1;
        }
        eprintln!("[ sim4 fuzz matrix ] shape input outcomes");
        for ((shape, input), outcomes) in matrix {
            eprintln!("[ sim4 fuzz matrix ] {shape:<7} {input:<15} {outcomes:?}");
        }
        // A hang is the one finding the sweep must not absorb into the table:
        // it fails after the matrix is printed, naming every stuck rank and
        // entry the watchdog captured. Aborts and wrong answers stay rows.
        let hangs: Vec<&(
            &str,
            u64,
            RankLocalInput,
            usize,
            u64,
            OutcomeClass,
            Option<String>,
        )> = table
            .iter()
            .filter(|row| row.5 == OutcomeClass::Hang)
            .collect();
        assert!(
            hangs.is_empty(),
            "{} hang row(s); each abort names the stuck ranks/entries:\n{}",
            hangs.len(),
            hangs
                .iter()
                .map(|(shape, seed, input, rank, at, _, abort)| format!(
                    "- {shape} seed {seed} {} rank {rank} at {at}: {abort:?}",
                    input.name()
                ))
                .collect::<Vec<_>>()
                .join("\n")
        );
    }

    /// A fixed seed and input always choose the same rank and seam invocation,
    /// so a table row is reproducible.
    #[test]
    fn the_fuzzer_schedule_is_seeded() {
        for seed in 0..16 {
            for input in RankLocalInput::ALL {
                let (rank, at) = schedule(input, seed);
                assert!(rank < 4, "rank {rank} is outside the four-rank world");
                assert!((1..=4).contains(&at), "at {at} is outside the seam band");
                assert_eq!((rank, at), schedule(input, seed));
            }
        }
    }

    /// The acceptable failure: a pooled lane this rank reports unfundable is
    /// retired on every rank as a world-agreed finish, and the world stays up.
    /// This is the fuzzer's `TypedFinish` control on the real C32 shape.
    #[test]
    fn a_page_growth_injection_is_a_world_agreed_finish() {
        let base = SimConfig {
            gate_timeout_ms: 5_000,
            ..SimConfig::c32()
        };
        let trace = c32_trace(&base);
        let control = run_replay(&base, &trace).expect("the C32 control boots");
        let config = SimConfig {
            perturbation: Some(Perturbation {
                input: RankLocalInput::PageGrowth,
                rank: 3,
                at: 2,
            }),
            ..base
        };
        let outcome = run_replay(&config, &trace).expect("the page-growth replay boots");
        assert!(outcome.injected, "the page-growth seam never fired");
        let class = classify(RankLocalInput::PageGrowth, &outcome, &control.exchanges);
        assert_eq!(
            class,
            OutcomeClass::TypedFinish,
            "not a world-agreed finish: abort {:?} statuses {:?}",
            outcome.abort_reason,
            outcome
                .exchanges
                .iter()
                .map(|e| e.status)
                .collect::<Vec<_>>()
        );
    }
}

#[cfg(test)]
mod trace_tests {
    use super::sim::{csv_trace, run_replay, synthetic_trace, SimConfig};

    /// The seeded synthetic trace is a function of its seed: two runs produce
    /// the same sessions, and a different seed moves them.
    #[test]
    fn the_synthetic_trace_is_seeded() {
        let config = SimConfig::ci();
        let a = synthetic_trace(&config);
        let b = synthetic_trace(&config);
        assert_eq!(a, b, "the same seed produced two different schedules");
        let mut other = config.clone();
        other.seed ^= 1;
        assert_ne!(
            a,
            synthetic_trace(&other),
            "the seed did not move the trace"
        );
        assert!(!a.is_empty());
        assert!(
            a.iter().all(|session| !session.turns.is_empty()),
            "a session with no measured turn"
        );
        assert!(
            a.iter().any(|session| session.turns.len() > 1),
            "no session has a continuation"
        );
    }

    /// The trace sends each session's turns at increasing simulated times.
    /// Every redrawn gap must add to the previous turn's time, not multiply
    /// by the turn index.
    #[test]
    fn the_synthetic_trace_schedules_turns_in_order() {
        for config in [SimConfig::ci(), SimConfig::default()] {
            let trace = synthetic_trace(&config);
            assert!(!trace.is_empty(), "the synthetic trace is empty");
            for session in &trace {
                for pair in session.turns.windows(2) {
                    assert!(
                        pair[0].at < pair[1].at,
                        "session {} scheduled turn at {} s then {} s",
                        session.id,
                        pair[0].at,
                        pair[1].at
                    );
                }
            }
        }
    }

    /// The fleet export reader picks the busiest window, groups sessions, and
    /// maps `prompt = input + cache_read`; cell and session names are internal
    /// keys only.
    #[test]
    fn the_export_reader_rebuilds_sessions() {
        let path = std::env::temp_dir().join(format!("sim4-trace-{}.csv", std::process::id()));
        let text = "cell,session,timestamp,input,cache_read,cache_write,output,reasoning\n\
                    internal-a,2026-11-12T07-22-38-935Z,2026-11-12T07:22:40.577Z,100,400,0,10,0\n\
                    internal-a,2026-11-12T07-22-38-935Z,2026-11-12T07:22:50.577Z,50,500,0,10,0\n\
                    internal-b,2026-11-12T07-23-00-000Z,2026-11-12T07:22:41.577Z,200,300,0,10,0\n\
                    internal-b,2026-11-12T07-23-00-000Z,2026-11-12T07:22:52.577Z,100,400,0,10,0\n";
        std::fs::write(&path, text).expect("write trace fixture");
        let sessions = csv_trace(&path, 60, 2).expect("the export parses");
        let _ = std::fs::remove_file(&path);
        assert_eq!(sessions.len(), 2, "two sessions in the window");
        assert_eq!(sessions[0].turns.len(), 2);
        assert_eq!(sessions[1].turns.len(), 2);
        let mut prompts: Vec<usize> = sessions
            .iter()
            .flat_map(|session| session.turns.iter().map(|turn| turn.prompt_tokens))
            .collect();
        prompts.sort_unstable();
        assert_eq!(prompts, vec![500, 500, 500, 550]);
        assert!(
            sessions[0].turns[1].at > sessions[0].turns[0].at,
            "the continuation kept its timestamp"
        );
    }

    /// Keep the rehearsal front alive until its stop file appears. The test
    /// binary is started by `tools/gpu-run --rehearse`; the runner owns the
    /// lifetime and sends SIGINT after the cells, so a missing stop file is
    /// not a hang the card queue can inherit.
    fn rehearsal_front_wait(_port: u16) -> anyhow::Result<()> {
        let stop = std::env::var_os("SIM4_REHEARSE_STOP")
            .map(std::path::PathBuf::from)
            .ok_or_else(|| anyhow::anyhow!("SIM4_REHEARSE_STOP is not set"))?;
        while !stop.exists() {
            std::thread::sleep(std::time::Duration::from_millis(25));
        }
        Ok(())
    }

    /// The CPU front `tools/gpu-run --rehearse` starts instead of an `ember
    /// serve` boot on cards: four production replay ranks, the production
    /// world front, no device launch, bound to the port the run file rendered.
    #[test]
    #[ignore = "CPU rehearsal front for tools/gpu-run --rehearse"]
    fn sim4_rehearsal_front() {
        let raw =
            std::env::var("SIM4_REHEARSE_PORT").expect("SIM4_REHEARSE_PORT names the front port");
        let port: u16 = raw.parse().expect("SIM4_REHEARSE_PORT is a port");
        // The dedicated F1 C32 runfile sets this switch only for its own
        // rehearsal cell. Stock `--rehearse` runs stay on the dense front.
        let f1 = std::env::var_os("SIM4_REHEARSE_F1").is_some();
        let wide_spec = f1.then(|| std::sync::Arc::new(super::wide::SimWideSpec::rehearsal()));
        let config = SimConfig {
            sessions: 0,
            turns: 0,
            speed: 1,
            prefill_ms: 0,
            decode_ms_min: 0,
            decode_ms_max: 0,
            skew_ms: 0,
            hang_ups: 0,
            refusals: 0,
            untagged_rows: 0,
            allow_ignore_eos: true,
            native_tools: true,
            read_timeout_secs: 0,
            gate_timeout_ms: 60_000,
            replay_timeout_secs: 86_400,
            front_port: Some(port),
            complete_graphs: true,
            probe_front: Some(rehearsal_front_wait),
            wide_spec,
            // The F1 cell is one initial 32-lane cohort: continuous admission
            // keeps the runner probes on the single path, and a long initial
            // gather holds the 32 cell bodies until they form one Initial
            // cohort. Stock rehearsal runs keep the existing defaults.
            gather_ms: if f1 { 5_000 } else { 2 },
            ..SimConfig::default()
        };
        let outcome = run_replay(&config, &[]).expect("the rehearsal front boots");
        assert!(
            outcome.abort_reason.is_none(),
            "the rehearsal world aborted: {:?}",
            outcome.abort_reason
        );
    }

    /// An export with no measured turn is an input error, not an index panic.
    #[test]
    fn an_export_without_a_measured_turn_is_an_error() {
        let path =
            std::env::temp_dir().join(format!("sim4-empty-trace-{}.csv", std::process::id()));
        let text = "cell,session,timestamp,input,cache_read,cache_write,output,reasoning\n\
                    internal-a,2026-11-12T07-22-38-935Z,2026-11-12T07:22:40.577Z,100,400,0,0,0\n";
        std::fs::write(&path, text).expect("write trace fixture");
        let error = csv_trace(&path, 60, 2).expect_err("a zero-output row is not a measured turn");
        let _ = std::fs::remove_file(&path);
        assert!(
            format!("{error:#}").contains("no measured turn"),
            "{error:#}"
        );
    }

    /// A continuation turn's content budget must subtract the assistant reply
    /// appended after the previous turn, not only a fixed marker overhang.
    /// The replay tokenizer counts one id per character, so an uncounted
    /// 256-character answer overfills the next turn by 256 prompt tokens.
    #[test]
    fn sim4_continuation_prompt_counts_the_assistant_reply() {
        use super::sim::{assert_replay, Session, Turn};

        let config = SimConfig {
            sessions: 1,
            window_secs: 60,
            turns: 2,
            output_tokens: 256,
            output_cap: 256,
            first_prompt: 256,
            final_prompt: 512,
            speed: 60,
            hang_ups: 0,
            refusals: 0,
            read_timeout_secs: 15,
            replay_timeout_secs: 60,
            ..SimConfig::default()
        };
        let trace = vec![Session {
            id: 0,
            turns: vec![
                Turn {
                    at: 0.0,
                    prompt_tokens: 256,
                    output: 256,
                },
                Turn {
                    at: 1.0,
                    prompt_tokens: 512,
                    output: 1,
                },
            ],
        }];
        let outcome = run_replay(&config, &trace).expect("the replay boots");
        assert_replay(&outcome);
        let mut session_turns = outcome
            .exchanges
            .iter()
            .filter(|exchange| exchange.session == 0)
            .map(|exchange| (exchange.turn, exchange.prompt_tokens, exchange.answer_len));
        let first = session_turns.next().expect("session 0 turn 0");
        let second = session_turns.next().expect("session 0 turn 1");
        assert!(
            first.2 >= 200,
            "the first turn answered only {} characters",
            first.2
        );
        assert!(
            second.1 <= 512 + 192,
            "turn 1 sent {} prompt tokens for a 512-token target; the first answer's {} \
             characters were not counted in the continuation prompt",
            second.1,
            first.2
        );
    }
}
