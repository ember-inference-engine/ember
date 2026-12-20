use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use super::{Hooks, Perturbation};
use crate::serve::front;
use crate::serve::Job;
use crate::serve::Serving;
use crate::world_proxy::GatherPolicy;

/// The replay's inputs. Defaults are the acceptance trace's shape.
#[derive(Clone, Debug)]
pub(crate) struct SimConfig {
    /// Concurrent sessions in the window.
    pub sessions: usize,
    /// The measured window in simulated seconds.
    pub window_secs: u64,
    /// Simulated seconds per wall-clock second.
    pub speed: u64,
    pub seed: u64,
    /// A 415k-token conversation must fit.
    pub context_tokens: u64,
    pub max_batch: usize,
    pub max_queue: usize,
    pub page_tokens: usize,
    /// The prefix cache's snapshot rows.
    pub snapshots: usize,
    /// Injected prefill chunk time, before the speed division.
    pub prefill_ms: u64,
    /// Injected decode time by launch width, before the speed division.
    pub decode_ms_min: u64,
    pub decode_ms_max: u64,
    /// Launches at or above this width take `decode_ms_max`.
    pub decode_width_max: usize,
    /// Exact per-width decode cost in microseconds, indexed by
    /// `width - 1`. A front-load cell uses this to stub the device at the
    /// round times the scoreboard receipts measured; `None` keeps the
    /// linear `decode_ms_min..decode_ms_max` shape.
    pub decode_us_by_width: Option<Arc<Vec<u64>>>,
    /// When set, the replay sends exactly these recorded requests instead
    /// of the synthetic session schedule. One thread per request, all
    /// released through one barrier, so the cohort reaches the front
    /// together.
    pub recorded: Option<Arc<Vec<RecordedRequest>>>,
    /// Test-only: called once with the public world-front port after it
    /// binds. The ignored SPIN POWER proof uses it to run the kit client.
    pub probe_front: Option<fn(u16) -> anyhow::Result<()>>,
    /// Bind the public world front to this port instead of an ephemeral
    /// one. The rehearsal front (tools/gpu-run --rehearse) needs the port
    /// the run file rendered, so its client can be pointed at it.
    pub front_port: Option<u16>,
    /// Publish `graphs_ready: true` before the first `/health`. A real
    /// boot seeds its catalogue before serving; the rehearsal front has no
    /// catalogue to seed and must not hold an engine-compare cell in its
    /// settle wait.
    pub complete_graphs: bool,
    pub allow_ignore_eos: bool,
    /// Install the Qwen tool-capable chat template on every rank. The
    /// default replay template has no tool block, so a recorded agent
    /// request that declares tools is refused before the protocol path.
    pub native_tools: bool,
    /// The world front's fixed gather window. A front-load cell raises it
    /// so the 32 recorded bodies that arrive together are gathered on
    /// their arrival rather than split by body-read time. The collector
    /// still forms a cohort per route; continuous admission coalesces the
    /// two route cohorts into one decode width.
    pub gather_ms: u64,
    /// Wait for this many real front enqueues before collecting the first wave.
    pub initial_cohort: usize,
    /// The first prompt of a synthetic session.
    pub first_prompt: usize,
    /// The largest prompt of a synthetic session.
    pub final_prompt: usize,
    /// Every session sends this many measured turns.
    pub turns: usize,
    /// Completion budget per measured turn.
    pub output_tokens: u64,
    /// The most tokens one measured turn may generate. The trace's real
    /// outputs are 100-600; a cap keeps the CPU replay inside its five
    /// minute budget while every step still carries the injected launch
    /// cost and the full plan/gate sequence.
    pub output_cap: u64,
    /// The window's admission mode.
    pub continuous: bool,
    /// The late-rank delay base. `maybe_skew` injects
    /// `(skew_ms - 200) * (1 + wave % 3) / speed` on both odd ranks on
    /// one wave in five, so the wall delay is not `skew_ms`.
    pub skew_ms: u64,
    /// How many client requests hang up without reading (0 = none).
    pub hang_ups: usize,
    /// When set, every measured turn opens an SSE stream, reads this many
    /// content tokens, and drops the connection. The capture counts the
    /// gated launches after the drop, so a lane that outlives its client
    /// shows up as decode entries the client can no longer be reading for.
    pub drop_after_tokens: Option<usize>,
    /// How many state transfers one rank refuses (0 = none).
    pub refusals: usize,
    /// How many direct, untagged chat rows to send to each of ranks 0 and
    /// 2 while the world is running, at least two per rank (0 = none). A
    /// multi-rank world must refuse them: an untagged cohort's gate entry
    /// can never pair, and on main it parks the gate until the deadline
    /// (issue #464).
    pub untagged_rows: usize,
    /// Repeat each session's first user content on later turns, so a turn
    /// restores the same prompt (the restore arm's cold/restored pair)
    /// instead of growing the conversation.
    pub repeat_prompt: bool,
    /// Client threads that drive the trace. 0 = one thread per session,
    /// the trace's own concurrency.
    pub client_threads: usize,
    /// Give the system message a per-session nonce, so a cold turn cannot
    /// hit another session's first page.
    pub session_nonce: bool,
    /// Per-turn client read timeout; 0 = no client deadline (the replay
    /// watchdog owns liveness).
    pub read_timeout_secs: u64,
    /// The launch-gate and plan-board deadline.
    pub gate_timeout_ms: u64,
    /// The wall-clock deadline for the whole replay. A replay that has not
    /// finished by then is a hang: the watchdog aborts the world and
    /// records every rank's last gate entry, so the test fails bounded
    /// instead of parking the runner. The acceptance arms run for minutes,
    /// so the default is generous; the fuzz cells set seconds.
    pub replay_timeout_secs: u64,
    /// Drive the probe rows (a Files upload, two buffered Messages rows and
    /// one streamed Messages row) through the world front while it is alive,
    /// before the sessions start. `false` leaves the replay byte-identical.
    pub probe_messages: bool,
    /// The fuzzer's one rank-local perturbation. `None` for a normal
    /// replay.
    pub perturbation: Option<Perturbation>,
    /// Install the package-shaped MTP planner in the dedicated C32 rehearsal.
    pub wide_spec: Option<Arc<super::wide::SimWideSpec>>,
    /// Boot a one-lane MTP-capable serving without the F1 wide family.
    /// This installs the measured gb202 catalog and routes a batch lane
    /// through its real publisher MTP ladder. `false` keeps every existing
    /// replay byte-identical.
    pub mtp: bool,
    /// Seed every rank's prefix cache from this exact chat body before the
    /// front starts, so the first request is a restore hit. `None` is off.
    pub seed_restore_body: Option<Vec<u8>>,
    /// Inject the typed completion-header readback exhaustion on exactly
    /// one rank, once, at this graph's state-transfer row. `None` is off.
    pub completion_read_fault: Option<(usize, String)>,
    /// Called on each rank after its dispatch loop ends, with the serving
    /// state the next wave would inherit. `None` is off.
    pub rank_finish: Option<fn(usize, &Serving)>,
    /// Observe the completed leave on each rank before sending a recovery wave.
    pub wave_finished: Option<fn(usize)>,
    /// Accept `ember_test` request controls. The recovery cell uses the
    /// dense-arm control for its clean follow-up request.
    pub allow_test_requests: bool,
    /// Add a complete `terminal_prefill<cap>` twin (kind 14) for every
    /// `prefill<cap>`, as a terminal export does, so the ladder defers
    /// to one terminal chunk.
    pub terminal_prefill: bool,
    /// Install the official terminal export's real signed graph records
    /// (`crate::contract_stage::terminal_39dbfb93_contract`, whose bytes
    /// the HF package `2f5e650a` also ships) instead of the synthetic
    /// catalogue, and serve at that package's 8,192-token default prefill
    /// chunk. `false` keeps every replay byte-identical.
    pub official_contract: bool,
    /// Run the production boot self-test through the world front before
    /// the first session. `false` keeps every existing replay unchanged.
    pub self_test: bool,
    /// A test's own handle on the boot state, so it can arm the driver's
    /// hold/failure hooks before the world starts. `None` lets the world
    /// create one when `self_test` is set.
    pub self_test_state: Option<Arc<crate::serve::self_test::SelfTest>>,
    /// What the single path's scripted model answers; the boot self-test's
    /// requests take that path.
    pub scripted_reply: ScriptedReply,
    /// The boot's accepted bearer tokens (`--token-hashes`), parsed once
    /// and shared by every rank, as a production boot shares them.
    pub api_keys: Option<Arc<crate::serve::api_keys::ApiKeys>>,
}

/// The single path's scripted answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ScriptedReply {
    /// 512 letters, never stopped: every existing replay.
    Letters,
    /// The letters under a template whose prompt opens thinking.
    ReasoningOnly,
    /// The turn ends on its first token: empty content, finish `stop`.
    Empty,
}

/// One recorded request the front-load cell replays exactly as it was
/// recorded (path, headers and body).
#[derive(Clone, Debug)]
pub(crate) struct RecordedRequest {
    /// The client lane this request represents. Each lane starts once.
    pub lane: usize,
    pub path: String,
    pub headers: String,
    pub body: Vec<u8>,
}

/// One recorded request's whole answer, kept for the exact-stream check.
#[derive(Clone, Debug)]
pub(crate) struct LoadAnswer {
    pub lane: usize,
    pub status: u16,
    pub raw: Vec<u8>,
    pub elapsed_us: u64,
}

impl Default for SimConfig {
    fn default() -> Self {
        Self {
            sessions: 21,
            window_secs: 360,
            speed: 40,
            seed: 0x5151_4d34,
            context_tokens: 524_288,
            max_batch: 32,
            max_queue: 64,
            page_tokens: 16,
            snapshots: 40,
            prefill_ms: 270,
            decode_ms_min: 6,
            decode_ms_max: 23,
            decode_width_max: 32,
            decode_us_by_width: None,
            recorded: None,
            probe_front: None,
            front_port: None,
            complete_graphs: false,
            allow_ignore_eos: false,
            native_tools: false,
            gather_ms: 2,
            initial_cohort: 0,
            first_prompt: 164_000,
            final_prompt: 450_000,
            turns: 12,
            output_tokens: 96,
            output_cap: 32,
            continuous: true,
            skew_ms: 2_500,
            hang_ups: 4,
            drop_after_tokens: None,
            refusals: 2,
            untagged_rows: 0,
            repeat_prompt: false,
            client_threads: 0,
            session_nonce: false,
            read_timeout_secs: 15,
            gate_timeout_ms: 60_000,
            replay_timeout_secs: 900,
            probe_messages: false,
            perturbation: None,
            wide_spec: None,
            mtp: false,
            seed_restore_body: None,
            completion_read_fault: None,
            rank_finish: None,
            wave_finished: None,
            allow_test_requests: false,
            terminal_prefill: false,
            official_contract: false,
            self_test: false,
            self_test_state: None,
            scripted_reply: ScriptedReply::Letters,
            api_keys: None,
        }
    }
}

impl SimConfig {
    /// The synthetic catalogue's widest prefill rung (`sim_contracts`).
    const SYNTHETIC_PREFILL_CHUNK: usize = 4_096;
    /// The official `39dbfb93` export's package-default prefill chunk
    /// (serving contract field 5), a property of the package
    /// `2f5e650a` also ships.
    const OFFICIAL_PREFILL_CHUNK: usize = 8_192;

    /// The widest prefill chunk this replay's ladders may use: the
    /// official package's default when its records are installed, else
    /// the synthetic catalogue's widest rung. Every chunk gate in the
    /// replay reads this, so the default stays the previous 4,096.
    pub(crate) fn prefill_chunk(&self) -> usize {
        if self.official_contract {
            Self::OFFICIAL_PREFILL_CHUNK
        } else {
            Self::SYNTHETIC_PREFILL_CHUNK
        }
    }

    /// A smaller shape for the CI gate: same 21 sessions and growing
    /// prompts, 60 simulated seconds and a 164k first prompt.
    pub(crate) fn ci() -> Self {
        Self {
            window_secs: 60,
            turns: 4,
            output_tokens: 32,
            output_cap: 32,
            speed: 120,
            first_prompt: 24_000,
            final_prompt: 64_000,
            hang_ups: 0,
            refusals: 0,
            untagged_rows: 0,
            skew_ms: 1_200,
            // No per-client deadline: a loaded debug host can take a wave
            // past any short wall-clock bound. The replay watchdog is the
            // liveness bound and names the stuck ranks when it fires.
            read_timeout_secs: 0,
            ..Self::default()
        }
    }

    /// The GAP497 C32 cell's shape: 32 closed-loop clients start
    /// together (one 32-lane initial cohort), and a second turn joins the
    /// running wave mid-window. Prompts are the row corpus's small ones
    /// (51/85/220 tokens); the 512-token answers are the cell's own
    /// budget, so the replay reaches the same launch depth.
    pub(crate) fn c32() -> Self {
        Self {
            sessions: 32,
            window_secs: 30,
            speed: 60,
            seed: 0x4332_3530,
            turns: 2,
            output_tokens: 512,
            output_cap: 512,
            read_timeout_secs: 120,
            max_batch: 32,
            max_queue: 64,
            first_prompt: 51,
            final_prompt: 220,
            hang_ups: 0,
            refusals: 0,
            untagged_rows: 0,
            skew_ms: 0,
            context_tokens: 65_536,
            ..Self::default()
        }
    }

    /// The restore-accuracy arm's shape: 58 cold/restored pairs driven by
    /// 8 workers under continuous admission with the session cache on.
    /// The prompt is the fixed preamble plus one problem (the arm's
    /// measured prompt is ≥161 tokens and its pages are 128); the cap is
    /// the CPU control.
    pub(crate) fn restore_pairs() -> Self {
        Self {
            sessions: 58,
            window_secs: 360,
            speed: 60,
            seed: 0x5253_5438,
            turns: 2,
            output_tokens: 48,
            output_cap: 48,
            max_batch: 8,
            max_queue: 64,
            page_tokens: 128,
            snapshots: 40,
            first_prompt: 320,
            final_prompt: 320,
            hang_ups: 0,
            refusals: 0,
            untagged_rows: 0,
            skew_ms: 0,
            context_tokens: 65_536,
            repeat_prompt: true,
            client_threads: 8,
            session_nonce: true,
            ..Self::default()
        }
    }

    /// The fuzz gate's C32 shape: the cell's 32-lane initial cohort,
    /// 51/85/220-token prompts and mid-window joins, with 64-token answers
    /// and a 12 s window so one cell runs in seconds in debug. Every seam
    /// is reachable: decode steps (sampled token, readback), a join
    /// boundary (pending joins), page growth at 16/32/48/64 tokens, cache
    /// lookups on the extension turn, and plan rounds for the clock check.
    pub(crate) fn fast_c32() -> Self {
        Self {
            sessions: 32,
            window_secs: 12,
            speed: 120,
            seed: 0x4332_3530,
            turns: 2,
            output_tokens: 64,
            output_cap: 64,
            max_batch: 32,
            max_queue: 64,
            first_prompt: 51,
            final_prompt: 220,
            hang_ups: 0,
            refusals: 0,
            untagged_rows: 0,
            skew_ms: 0,
            context_tokens: 65_536,
            gate_timeout_ms: 5_000,
            // No client deadline: a fast cell still runs on a loaded
            // runner beside a build, and only the watchdog can tell that
            // apart from a hang. A stranded world fails through
            // replay_timeout_secs and the stuck-ranks snapshot.
            read_timeout_secs: 0,
            replay_timeout_secs: 20,
            ..Self::default()
        }
    }

    /// The fuzz gate's restore shape: sixteen cold/restored pairs on eight
    /// workers. Sixteen-token pages and a 48-token answer reach page growth
    /// at 16, 32 and 48 tokens (the full arm's 128-token pages and
    /// 48-token cap cannot), and the restored turn is a real cache lookup.
    pub(crate) fn fast_restore() -> Self {
        Self {
            sessions: 16,
            window_secs: 20,
            speed: 120,
            seed: 0x5253_5438,
            turns: 2,
            output_tokens: 48,
            output_cap: 48,
            max_batch: 8,
            max_queue: 64,
            page_tokens: 16,
            snapshots: 40,
            first_prompt: 320,
            final_prompt: 320,
            hang_ups: 0,
            refusals: 0,
            untagged_rows: 0,
            skew_ms: 0,
            context_tokens: 65_536,
            repeat_prompt: true,
            client_threads: 8,
            session_nonce: true,
            gate_timeout_ms: 5_000,
            // No client deadline; see `fast_c32`. The watchdog is the
            // liveness bound for a stranded wave.
            read_timeout_secs: 0,
            replay_timeout_secs: 20,
            ..Self::default()
        }
    }

    /// The CI fault gate's shape: one armed refusal, so the trace is one cold
    /// turn and one restore of that checkpoint. A multi-refusal stress replay
    /// keeps the configured trace.
    pub(crate) fn one_refusal_replay(&self) -> bool {
        self.refusals == 1
    }
}

/// One measured turn of one session.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Turn {
    /// Seconds after the window start.
    pub at: f64,
    /// The prompt's total tokens at this turn.
    pub prompt_tokens: usize,
    /// Completion budget.
    pub output: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Session {
    pub id: usize,
    pub turns: Vec<Turn>,
}

/// A deterministic splitmix64 stream.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn range(&mut self, low: u64, high: u64) -> u64 {
        if high <= low {
            return low;
        }
        low + self.next() % (high - low + 1)
    }
}

/// The synthetic trace: 21 sessions that start over the first third of the
/// window, grow from `first_prompt` toward `final_prompt`, and send
/// `turns` measured requests at session-dependent gaps.
pub(crate) fn synthetic_trace(config: &SimConfig) -> Vec<Session> {
    let mut rng = Rng(config.seed);
    let mut sessions = Vec::with_capacity(config.sessions);
    for id in 0..config.sessions {
        let start = (rng.range(0, config.window_secs / 3) as f64) + (id as f64) * 0.05;
        let span = config.window_secs.saturating_sub(5).max(1);
        // A fault replay is one cold turn plus one restore: the refused
        // restore poisons the checkpoint it read, so no later turn may use
        // that checkpoint or its cached count would differ by rank.
        let turns_wanted = if config.one_refusal_replay() {
            1
        } else {
            config.turns.max(1)
        };
        // A refusal replay needs one checkpoint that every later session
        // can restore. The same first prompt is that checkpoint; a growing
        // trace only extends each live session, and whether any turn
        // becomes a restore launch then depends on the rank order.
        let first = if config.one_refusal_replay() {
            config.first_prompt
        } else {
            config.first_prompt + rng.range(0, 12_000) as usize
        };
        let mut turns = Vec::with_capacity(turns_wanted);
        let mut previous_prompt = first;
        let mut at = start;
        for index in 0..turns_wanted {
            // The first turn is the full cold prompt; later ones grow by a
            // cached suffix so the prefix cache does real work.
            let prompt = if index == 0 {
                first
            } else {
                let gap = 6.0 + rng.range(0, 14) as f64;
                at += gap;
                let growth = 800 + rng.range(0, 4_000) as usize;
                (previous_prompt + growth).min(config.final_prompt)
            };
            if at >= span as f64 {
                break;
            }
            previous_prompt = prompt;
            let output = config.output_tokens + rng.range(0, config.output_tokens.min(64));
            turns.push(Turn {
                at,
                prompt_tokens: prompt,
                output,
            });
        }
        if !turns.is_empty() {
            sessions.push(Session { id, turns });
        }
    }
    sessions
}

/// The GAP497 C32 cell as a trace: every client starts at the window's
/// open (one 32-lane cohort), and its next request joins the running wave
/// after a gap, so the window has continuous joins at the cell's widths.
/// Prompts cycle through the row corpus's sizes; the seed only jitters the
/// join times.
pub(crate) fn c32_trace(config: &SimConfig) -> Vec<Session> {
    const PROMPTS: [usize; 3] = [51, 85, 220];
    let mut rng = Rng(config.seed);
    let span = config.window_secs.saturating_sub(5).max(1) as f64;
    let mut sessions = Vec::with_capacity(config.sessions);
    for id in 0..config.sessions {
        let mut turns = Vec::new();
        for index in 0..config.turns.max(1) {
            let at = if index == 0 {
                0.0
            } else {
                // Joins land over the middle two thirds of the window,
                // after the initial cohort has been decoding for a while.
                span * (0.3 + 0.6 * rng.range(0, 1_000) as f64 / 1_000.0) + id as f64 * 0.01
            };
            if at >= span {
                break;
            }
            let prompt = if index == 0 {
                PROMPTS[id % PROMPTS.len()]
            } else {
                // A join extends the same conversation, so the session
                // cache has a real span to grow.
                PROMPTS[(id + index) % PROMPTS.len()] + index * 200
            };
            turns.push(Turn {
                at,
                prompt_tokens: prompt,
                output: config.output_tokens,
            });
        }
        if !turns.is_empty() {
            sessions.push(Session { id, turns });
        }
    }
    sessions
}

/// The restore-accuracy arm: every session is one cold turn and one
/// restored turn of the same prompt (`repeat_prompt` re-sends the first
/// user content), driven by `client_threads` workers. The trace's turn
/// times are the workers' earliest starts; the client sends the restored
/// turn only after the cold answer, exactly like the arm's pair loop.
pub(crate) fn restore_pair_trace(config: &SimConfig) -> Vec<Session> {
    (0..config.sessions)
        .map(|id| Session {
            id,
            turns: vec![
                Turn {
                    at: 0.0,
                    prompt_tokens: config.first_prompt,
                    output: config.output_tokens,
                },
                Turn {
                    at: 0.0,
                    prompt_tokens: config.first_prompt,
                    output: config.output_tokens,
                },
            ],
        })
        .collect()
}

/// Read a `fleet-usage.csv` export, pick the busiest 360 s window, and
/// rebuild each session's measured turns (prompt = input + cache_read,
/// suffix = prompt - previous prompt - previous output).
///
/// Cell and session names are never printed; the trace is an internal
/// usage log and only its aggregate shape is used.
pub(crate) fn csv_trace(
    path: &std::path::Path,
    window_secs: u64,
    max_sessions: usize,
) -> anyhow::Result<Vec<Session>> {
    #[derive(Clone)]
    struct Row {
        key: String,
        at: f64,
        prompt: usize,
        output: u64,
    }
    let text = std::fs::read_to_string(path)?;
    let mut rows = Vec::new();
    for line in text.lines().skip(1) {
        let fields: Vec<&str> = line.split(',').collect();
        if fields.len() < 7 {
            continue;
        }
        let input: usize = fields[3].parse().unwrap_or(0);
        let cache_read: usize = fields[4].parse().unwrap_or(0);
        let output: u64 = fields[6].parse().unwrap_or(0);
        if output == 0 {
            continue;
        }
        let at = parse_utc(fields[2])?;
        rows.push(Row {
            key: format!("{}\u{1}{}", fields[0], fields[1]),
            at,
            prompt: input + cache_read,
            output,
        });
    }
    rows.sort_by(|a, b| a.at.total_cmp(&b.at));
    // The window with the most distinct sessions, then the most prompt
    // work. Two pointers over the timestamp-sorted rows keep this linear
    // (the export is ~38k rows); the count map is the active session set.
    let mut best = (0usize, 0u64, 0usize);
    let mut counts: std::collections::HashMap<&str, usize> = Default::default();
    let mut work = 0u64;
    let mut end_index = 0usize;
    for index in 0..rows.len() {
        let window_end = rows[index].at + window_secs as f64;
        while end_index < rows.len() && rows[end_index].at < window_end {
            *counts.entry(rows[end_index].key.as_str()).or_default() += 1;
            work = work.saturating_add(rows[end_index].prompt as u64);
            end_index += 1;
        }
        let score = (counts.len(), work, index);
        if score > best {
            best = score;
        }
        let key = rows[index].key.as_str();
        if let Some(count) = counts.get_mut(key) {
            *count -= 1;
            work = work.saturating_sub(rows[index].prompt as u64);
            if *count == 0 {
                counts.remove(key);
            }
        }
    }
    let Some(best_row) = rows.get(best.2) else {
        anyhow::bail!(
            "the export has no measured turn in a {window_secs} s window (no row with output)"
        );
    };
    let start = best_row.at;
    let end = start + window_secs as f64;
    let mut grouped: std::collections::BTreeMap<String, Vec<Row>> = Default::default();
    for row in &rows {
        if row.at >= start && row.at < end {
            grouped
                .entry(row.key.clone())
                .or_default()
                .push(row.clone());
        }
    }
    let mut chosen: Vec<Vec<Row>> = grouped.into_values().collect();
    chosen.sort_by(|a, b| {
        let work = |rows: &[Row]| rows.iter().map(|r| r.prompt as u64).sum::<u64>();
        work(b).cmp(&work(a))
    });
    chosen.truncate(max_sessions.max(1));
    let mut sessions = Vec::with_capacity(chosen.len());
    for (id, rows) in chosen.into_iter().enumerate() {
        let mut turns = Vec::new();
        for row in rows {
            turns.push(Turn {
                at: row.at - start,
                prompt_tokens: row.prompt,
                output: row.output,
            });
        }
        if !turns.is_empty() {
            sessions.push(Session { id, turns });
        }
    }
    Ok(sessions)
}

fn parse_utc(text: &str) -> anyhow::Result<f64> {
    // `2026-11-12T07:22:40.577Z`
    let text = text.trim_end_matches('Z');
    let (date, time) = text
        .split_once('T')
        .ok_or_else(|| anyhow::anyhow!("timestamp without T"))?;
    let mut d = date.split('-');
    let year: i64 = d.next().unwrap_or("0").parse().unwrap_or(0);
    let month: i64 = d.next().unwrap_or("0").parse().unwrap_or(0);
    let day: i64 = d.next().unwrap_or("0").parse().unwrap_or(0);
    let mut t = time.split(':');
    let hour: f64 = t.next().unwrap_or("0").parse().unwrap_or(0.0);
    let minute: f64 = t.next().unwrap_or("0").parse().unwrap_or(0.0);
    let second: f64 = t.next().unwrap_or("0").parse().unwrap_or(0.0);
    // Days since the epoch (proleptic Gregorian), enough for ordering.
    let y = year - i64::from(month <= 2);
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let mp = (month + 9) % 12;
    let doy = (153 * mp + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + doe - 719_468;
    Ok(days as f64 * 86_400.0 + hour * 3_600.0 + minute * 60.0 + second)
}

/// One measured client request.
#[derive(Clone, Debug)]
pub(crate) struct Exchange {
    pub session: usize,
    pub turn: usize,
    /// `None` when the client hung up without reading.
    pub status: Option<u16>,
    pub body_len: usize,
    /// Bytes of the answer's `content`, not the framed body. A wrong answer
    /// is an answered turn whose content length differs from the control.
    pub answer_len: usize,
    pub prompt_tokens: u64,
    pub cached_tokens: u64,
    pub at: f64,
    /// A 500 `admission_boundary_stale`: a join of a failed wave that
    /// `promote_pending_joins` could not promote (partially adopted).
    pub stale_join: bool,
}

#[derive(Clone, Copy, Default)]
struct RankStats {
    hits: u64,
    misses: u64,
    restores: u64,
    extensions: u64,
}

/// One probe row's answer, sent through the world front before the
/// sessions start. `call` names the row (`files.upload`,
/// `messages.plain`, `messages.document`, `messages.stream`,
/// `messages.stale`); `content_type` is the reply's `Content-Type` value
/// lowercased, or empty when the reply carried none. A buffered row's
/// `body` is the reply body; the streaming row keeps the whole raw answer
/// (status line, headers and SSE body) so a test can read both.
#[derive(Clone, Debug)]
pub(crate) struct ProbeReply {
    pub call: String,
    pub status: u16,
    pub content_type: String,
    pub body: String,
}

pub(crate) struct SimOutcome {
    pub launches: Vec<Vec<super::hooks::LaunchRecord>>,
    /// The launch-log length on every rank at the last
    /// [`SimConfig::drop_after_tokens`] disconnect, in rank order. `None`
    /// when the replay had no dropping client.
    pub drop_launch_lens: Option<Vec<usize>>,
    pub exchanges: Vec<Exchange>,
    /// The status of every direct untagged row: 400 when the fixed tree
    /// refuses it, 0 when the row was closed without a reply.
    pub untagged: Vec<u16>,
    /// The probe rows' answers in call order; empty unless
    /// [`SimConfig::probe_messages`] was set.
    pub probes: Vec<ProbeReply>,
    pub abort_reason: Option<String>,
    /// The hang watchdog's snapshot when it fired: unanswered exchanges,
    /// every rank's last gate entries, the pending plan round and the
    /// front's join counters. `None` for a replay that finished.
    pub stuck: Option<String>,
    /// The recorded front-load requests' whole answers; empty unless
    /// [`SimConfig::recorded`] was set.
    pub load_answers: Vec<LoadAnswer>,
    /// Every rank's replayed prefill launches, `(slot, graph)` in order.
    pub prefills: Vec<Vec<(i64, String)>>,
    /// Whether the configured perturbation fired at all.
    pub injected: bool,
    pub hits: u64,
    pub misses: u64,
    pub restores: u64,
    pub extensions: u64,
    pub wall: Duration,
    /// One entry per rank: the error its dispatch loop returned, when it
    /// failed. A boot self-test failure is a typed `ConfigRefusal`
    /// (`exit_code` 2); a world that stops cleanly leaves every entry
    /// `None`.
    #[allow(dead_code)] // read by the boot self-test's sim4 cells
    pub rank_failures: Vec<Option<RankFailure>>,
}

/// Why one rank's `run_rank` returned `Err`.
#[allow(dead_code)] // read by the boot self-test's sim4 cells
#[derive(Clone, Debug)]
pub(crate) struct RankFailure {
    /// `crate::serve::ConfigRefusal` was in the chain (the marker `main`
    /// maps to exit 2).
    pub typed_config_refusal: bool,
    /// `crate::exit_status`'s status for the error.
    pub exit_code: u8,
    pub message: String,
}

/// What the hang watchdog prints when the replay deadline expires: the
/// unanswered exchanges, each rank's last gate entries, the plan round that
/// is waiting and the front's join counters. A bounded failure must name
/// where every rank sits, not only that the test timed out.
fn stuck_snapshot(
    live: &[Arc<Mutex<Vec<super::hooks::LaunchRecord>>>],
    world: &crate::rank_group::RankWorld,
    exchanges: &Mutex<Vec<Exchange>>,
) -> String {
    let (total, unanswered) = exchanges
        .lock()
        .map(|exchanges| {
            let unanswered: Vec<(usize, usize)> = exchanges
                .iter()
                .filter(|exchange| matches!(exchange.status, None | Some(0)))
                .map(|exchange| (exchange.session, exchange.turn))
                .collect();
            (exchanges.len(), unanswered)
        })
        .unwrap_or((0, Vec::new()));
    let mut text = format!(
        "{}/{} exchanges unanswered (session, turn) {:?}",
        unanswered.len(),
        total,
        &unanswered[..unanswered.len().min(8)]
    );
    for (rank, log) in live.iter().enumerate() {
        let (entries, tail) = log
            .lock()
            .map(|entries| {
                let tail = entries
                    .iter()
                    .rev()
                    .take(3)
                    .rev()
                    .map(|(generation, ordinal, graph)| {
                        format!("{generation}#{ordinal} '{graph}'")
                    })
                    .collect::<Vec<_>>()
                    .join(", ");
                (entries.len(), tail)
            })
            .unwrap_or((0, String::new()));
        if entries == 0 {
            text.push_str(&format!("; rank {rank} has not entered the gate"));
        } else {
            text.push_str(&format!("; rank {rank} {entries} entries, last [{tail}]"));
        }
    }
    match world.plan_pending() {
        Some((key, missing)) => {
            text.push_str(&format!("; plan round {key} missing ranks {missing:?}"));
        }
        None => text.push_str("; no plan round is waiting"),
    }
    text.push_str(&format!(
        "; pending joins {}, initial cohort {:?}",
        world.admission().pending_joins(),
        world.admission().outstanding_initial()
    ));
    text
}

fn sim_contracts(config: &SimConfig) -> crate::contract_stage::PackageContracts {
    let graph = |name: &str, kind: u64| ember_core::GraphContract {
        pending_token: None,
        name: name.to_string(),
        kind,
        state_rows_per_request: 1,
        draft_cursor_lag: None,
        inputs: Vec::new(),
    };
    let mut contracts = crate::serve::tests::replay_contracts(false);
    contracts.max_sequence_tokens = config.context_tokens;
    contracts.serving_page_tokens = config.page_tokens as u64;
    contracts.serving_concurrency = config.max_batch as u64;
    contracts.serving_snapshots = config.snapshots as u64;
    contracts.model.cache.page_tokens = config.page_tokens as u64;
    if config.official_contract {
        // The records the official package really declares, kept verbatim:
        // the ladder may only name a graph the package ships. Their
        // `inputs` stay as signed; the replay plan carries none of the
        // token buffers, so those writes are skipped exactly like a
        // diagnostic boot with a placeholder payload would skip them, and
        // the scripted publication, not a device row, answers the launch.
        contracts.model.graphs = crate::contract_stage::terminal_39dbfb93_contract().graphs;
    } else {
        contracts.model.graphs = vec![
            graph("init1", 1),
            graph("restore1", 2),
            graph("snapshot1", 3),
            graph("prefill256", 4),
            graph("prefill1024", 4),
            graph("prefill4096", 4),
            graph("decode1", 5),
            graph("decode2", 5),
            graph("decode4", 5),
            graph("decode8", 5),
            graph("decode16", 5),
            graph("decode32", 5),
        ];
        if config.terminal_prefill {
            for cap in [256, 1024, 4096] {
                contracts
                    .model
                    .graphs
                    .push(graph(&format!("terminal_prefill{cap}"), 14));
            }
        }
    }
    if config.wide_spec.is_some() {
        contracts.model.vocabulary = 248_320;
        // `mtp_prefill_ladder` needs one publisher speculative twin in the
        // package contract; the wide rehearsal's catalogue is the real
        // package set, so name the same C32 shape here. The scripted MTP
        // ladder never stages this graph's device frame.
        let mut spec = graph("speculative32x1", 8);
        spec.state_rows_per_request = 8;
        spec.draft_cursor_lag = Some(0);
        contracts.model.graphs.push(spec);
    } else if config.mtp {
        contracts.model.vocabulary = 248_320;
        // The recovery cell's MTP boot installs the measured catalog for
        // routing, while the publisher ladder takes its rung names from
        // this contract. A one-lane speculative twin is the only entry the
        // ladder needs; the failing restore happens before any decode.
        let mut spec = graph("speculative1x1", 8);
        spec.state_rows_per_request = 1;
        spec.draft_cursor_lag = Some(0);
        contracts.model.graphs.push(spec);
    }
    contracts
}

fn sim_boot(config: &SimConfig) -> crate::serve::PrefixBoot {
    let mut boot = crate::serve::tests::test_boot(0x11, config.page_tokens as u32);
    boot.namespace = "sim4".to_string();
    boot.context = crate::serve::ContextGeometry {
        context_tokens: u32::try_from(config.context_tokens).unwrap_or(u32::MAX),
        page_tokens: config.page_tokens as u32,
    };
    boot.capacity_pages = Some(1 << 21);
    boot.page_bytes = 1_024;
    boot.engram = crate::serve::EngramIdentity::Off;
    boot
}

pub(crate) fn sim_serving(
    config: &SimConfig,
    rank: usize,
    world: &Arc<crate::rank_group::RankWorld>,
) -> Serving {
    // The single-path scripted publisher reads this list; the batch lanes
    // read `sim4`'s hook token source. A boot self-test request takes the
    // cacheless single path, so the default list must not be empty or its
    // steps would answer zero tokens; `ScriptedReply::Empty` does that on
    // purpose, ending the turn at once.
    let (single_path_tokens, stopped) = match config.scripted_reply {
        ScriptedReply::Empty => (Vec::new(), true),
        ScriptedReply::Letters | ScriptedReply::ReasoningOnly => (
            (0..512).map(|step| 66 + step % 26).collect::<Vec<u32>>(),
            false,
        ),
    };
    let mut serving = crate::serve::tests::replay_serving(false, &single_path_tokens, stopped);
    serving.allow_ignore_eos = config.allow_ignore_eos;
    serving.contracts = sim_contracts(config);
    if config.complete_graphs {
        serving.graphs_ready = Arc::new(crate::serve::GraphSeedStatus::complete());
    }
    if config.native_tools
        && config.front_port.is_some()
        && std::env::var_os("SIM4_REHEARSE_DSV41").is_some()
    {
        // Rehearse the original agent request, including both system rows,
        // rather than rewriting it to satisfy the Qwen test template.
        crate::serve::agent_conformance::install_recipe_frontend(&mut serving);
    } else if config.native_tools {
        // The recorded sessions declare omp's tools; the replay's legacy
        // template has no tool block. The Qwen fixture is a tool-capable
        // rendered template whose markers the replay vocabulary already
        // carries. Its one constraint is a single leading system row,
        // which the front-load body normaliser satisfies.
        let chat = crate::serve::tests::native_qwen_frontend();
        serving.render.style = chat.style;
        serving.chat = chat;
    }
    if config.scripted_reply == ScriptedReply::ReasoningOnly {
        // GLM-5.3's prompt always opens thinking, and the letters never
        // close it: every token streams as `reasoning_content`, even on a
        // request that asks for thinking off.
        let chat = crate::serve::tests::native_glm_frontend();
        serving.render.style = chat.style;
        serving.chat = chat;
    }
    serving.max_tokens = config.context_tokens;
    serving.page_table_reach = 0;
    serving.page_tokens = config.page_tokens;
    serving.prefill_chunk = config.prefill_chunk() as u64;
    serving.max_batch = config.max_batch;
    serving.slot_lo = 1;
    serving.slot_hi = config.snapshots as i64 + config.max_batch as i64 + 8;
    serving.next_slot = 1;
    serving.snapshot_row_lo = 1;
    // The official export's `prefill128` is its one complete rung without a
    // terminal twin. A page-rounded cache checkpoint leaves a sub-page
    // suffix, and the real package must prefill that suffix with the
    // complete `prefill128` rather than a terminal chunk. The official
    // ladder cell runs uncached so every measured turn is one full ladder
    // and every prefill segment closes on a `terminal_prefill*` record;
    // every other replay keeps both caches on, byte-identically.
    serving.prefix_cache = !config.official_contract;
    serving.session_cache = !config.official_contract;
    serving.prefix_boot = Some(sim_boot(config));
    serving.backed = Some(crate::serve::BackedPages {
        pages: 1 << 21,
        page_bytes: 1_024,
    });
    // The session cache's grow-in-place extension is pooled-only
    // (`prefix_finish_hit_session` refuses `not_pooled`), and the
    // acceptance boot runs with a KV pool. One million 16-token pages is
    // 16M tokens, enough for the window's 21 x 450k lanes.
    serving.kv_pool = Some(ember_core::page_pool::PagePool::new(1 << 20));
    serving.world_pages = Some(1 << 20);
    serving.decode_wave = crate::serve::DecodeWave::Batched;
    serving.world = true;
    serving.rank = rank;
    serving.planner_summary = crate::serve::PlannerSummary::for_rank(rank);
    serving.test_world = Some(Arc::clone(world));
    serving.sse_keepalive = Duration::ZERO;
    // The front and the rank dispatch read the same `continuous` flag;
    // `run_replay` normalizes a one-refusal replay to wave so every hit
    // runs its prefill ladder. Every other replay keeps the configured mode.
    serving.admission_mode = if config.continuous {
        crate::continuous::AdmissionMode::Continuous
    } else {
        crate::continuous::AdmissionMode::Wave
    };
    // The scripted replay has no staged ladder to prepare and its refusal
    // control compares lane order; keep the synchronous boundary there.
    // The prepared-join commit and its fallback are driven by the
    // four-rank CPU tests; this simulator still owns the world plan,
    // admission board and gate the proposal commits into.
    serving.join_preadmit = false;
    // One join rung, not one per decode boundary: the acceptance's 4096
    // cap makes a 415k joiner cross ~100 boundaries, and each boundary is a
    // world plan round. The replay keeps the prefill ladder honest (a real
    // chunk per launch) and removes only the per-boundary cut.
    serving.admission_prefill_chunk =
        usize::try_from(config.context_tokens).unwrap_or(usize::MAX);
    if let Some(wide) = config.wide_spec.as_ref() {
        wide.install(&mut serving);
        serving.round_trace = crate::serve::round_trace::WorldRoundTrace::from_env();
    }
    // The synthetic contract has no vision or tool surface, so the boot
    // self-test's optional steps skip exactly as they do on a text-only
    // production package.
    serving.self_test = world.self_test().cloned();
    serving.allow_test_requests = config.allow_test_requests;
    // One `Arc` for every rank, as the production boot shares its set.
    serving.api_keys = config.api_keys.clone();
    if config.mtp {
        // The measured gb202 catalog is the serving seam's fixture; it
        // makes every batch lane eligible for the publisher MTP ladder.
        // The synthetic contract still owns the prefill graph names, so
        // the ladder is the production one against the replay catalogue.
        let catalog = crate::serve::tests::mtp_seam_catalog()
            .with_sampler(crate::mtp_serve::SpecSampler::VocabularyUnfiltered);
        serving.mtp_policy = crate::serve::tests::mtp_seam_policy(&catalog);
        serving.mtp_catalog = Some(catalog);
        serving.mtp = true;
        serving.mtp_costs.cohort_mask_limit = usize::MAX;
        serving.mtp_acceptance = crate::mtp_serve::AcceptanceEstimate::official_prior();
    }
    if let Some(body) = config.seed_restore_body.as_ref() {
        // A restore-hit cell needs the checkpoint before the front has a
        // client: seed this rank's own prefix cache from the exact body
        // the test will send, through the same admission renderer the
        // request takes. The entry owns the whole pages below the suffix;
        // the leftover lease page is returned here, exactly as a stored
        // request's suffix would be.
        let request: serde_json::Value =
            serde_json::from_slice(body).expect("the seeded request is JSON");
        let input = crate::serve::chat::chat_input(
            &serving,
            serving.tokenizer.as_ref(),
            &request,
            "/v1/chat/completions",
        )
        .expect("the seeded request admits");
        let page = serving.page_tokens.max(1);
        let span = input.ids.len().saturating_sub(1) / page * page;
        assert!(
            span > 0 && span < input.ids.len(),
            "the seeded prompt must leave a suffix"
        );
        let page_count = span.div_ceil(page) + 1;
        let (page_ids, mut lease) = match serving.kv_pool.as_ref() {
            Some(pool) => {
                let lease = pool.lease(page_count).expect("the seed's page window");
                let ids: Vec<i32> = lease
                    .pages()
                    .iter()
                    .take(span / page)
                    .map(|id| *id as i32)
                    .collect();
                (ids, Some(lease))
            }
            None => (Vec::new(), None),
        };
        let session_cache = serving.session_cache;
        serving.session_cache = false;
        let stored = serving.prefix_store(
            &input.ids,
            span,
            span,
            false,
            2,
            0,
            &page_ids,
            lease.as_mut(),
            page_count,
            crate::prefix_cache::StateArm::staged(serving.mtp),
            &[],
            false,
        );
        serving.session_cache = session_cache;
        assert!(
            stored,
            "the seeded restore checkpoint stores: {:?}",
            serving.metrics.session_store_suppressed
        );
    }
    let discovery = crate::serve::ollama_discovery(&serving);
    crate::serve::self_test::report_capabilities(
        serving.self_test.as_deref(),
        discovery.vision,
        discovery.tools,
    );
    serving
}

/// The world a replay boots: four ranks, one step board, one launch gate.
pub(crate) fn sim_world(config: &SimConfig) -> Arc<crate::rank_group::RankWorld> {
    // A CI box runs the whole test suite beside the four rank threads. A
    // starved rank must not turn a legitimate wave into a gate timeout, so
    // the replay's detector is 60 s by default; a fuzzer boot can shorten
    // it so a one-rank divergence fails typed quickly instead of parking
    // the test for a minute. A real divergence still fails typed.
    let gate = Duration::from_millis(config.gate_timeout_ms.max(1_000));
    let world = crate::rank_group::RankWorld::with_gate_timeout(vec![0, 1, 2, 3], gate)
        .expect("a four-rank replay world");
    // Production installs the same boot policy in the public front and ranks.
    world.install_request_auth(config.api_keys.clone());
    if config.self_test {
        let state = config
            .self_test_state
            .clone()
            .unwrap_or_else(crate::serve::self_test::SelfTest::new);
        world.install_self_test(state);
    }
    world
}

/// The injected prefill-chunk cost, identical on every rank. The per-rank
/// skew is injected at the wave seam ([`maybe_skew`]) instead, so a normal
/// plan round is not stretched by a permanently slow peer.
fn prefill_delay(config: &SimConfig, _rank: usize) -> Duration {
    Duration::from_millis(config.prefill_ms / config.speed.max(1))
}

fn decode_delay(
    config: &SimConfig,
    rank: usize,
) -> Arc<dyn Fn(usize) -> Duration + Send + Sync> {
    if let Some(table) = config.decode_us_by_width.as_ref().map(Arc::clone) {
        let speed = config.speed.max(1);
        return Arc::new(move |width| {
            let at = width.saturating_sub(1).min(table.len().saturating_sub(1));
            let us = table.get(at).copied().unwrap_or(0);
            Duration::from_micros(us / speed)
        });
    }
    let base = config.decode_ms_min;
    let span = config.decode_ms_max.saturating_sub(config.decode_ms_min);
    let max_width = config.decode_width_max.max(1);
    let _rank = rank;
    let speed = config.speed.max(1);
    Arc::new(move |width| {
        // `decode_width_max` is the launch width at which the linear shape
        // reaches `decode_ms_max`; wider launches must not overshoot it.
        let width = width.min(max_width) as u64;
        let by_width = base + span.saturating_mul(width) / max_width as u64;
        Duration::from_millis(by_width / speed)
    })
}

/// Whether session `index` of `total` hangs up without reading when exactly
/// `hang_ups` sessions should. Spreads the hang-ups evenly and, unlike
/// `index % (total / hang_ups) == 0`, selects exactly `hang_ups` (capped at
/// `total`) even when `hang_ups` does not divide `total`.
fn is_hang_up(index: usize, total: usize, hang_ups: usize) -> bool {
    if total == 0 || index >= total || hang_ups == 0 {
        return false;
    }
    let wanted = hang_ups.min(total);
    (index * wanted) % total < wanted
}

enum RankProbe {
    Build {
        entered: std::sync::mpsc::Sender<()>,
        release: std::sync::mpsc::Receiver<()>,
    },
    DirectRows { port: u16, inject: std::sync::mpsc::Sender<u16> },
}

/// Serve one rank: the production front, then the production wave dispatch
/// sequence (`enter_wave` → `begin_wave` → `handle_batch` → `leave_wave`).
fn run_rank(
    config: &SimConfig,
    rank: usize,
    serving: &mut Serving,
    listener: TcpListener,
    world: Arc<crate::rank_group::RankWorld>,
    stop: Arc<AtomicBool>,
    probe: Option<RankProbe>,
) -> anyhow::Result<()> {
    let (jobs, work) = std::sync::mpsc::sync_channel::<Job>(config.max_queue.max(1));
    let wave_delivery = Arc::new(crate::serve::WaveDelivery::default());
    let front_config = front::FrontConfig {
        world: Some(Arc::clone(&world)),
        lane_witness: serving.lane_witness.clone(),
        drain: &crate::serve::drain::GLOBAL,
        limit: Arc::new(
            crate::accept::Limit::bounded(config.max_queue + config.max_batch + 16)
                .map_err(|error| anyhow::anyhow!(error))?,
        ),
        read_timeout: Duration::from_secs(5),
        pending_limit: config.max_queue.max(1) * 4,
        pending: &crate::serve::PENDING_JOBS,
        malformed_reads: serving.metrics.malformed_reads.clone(),
        wave_delivery: Arc::clone(&wave_delivery),
        context_dead: Arc::new(AtomicBool::new(false)),
        // The real dispatch-thread status, so a boot cell can publish a
        // non-terminal catalogue and poll it while the rank builds.
        graphs_ready: Arc::clone(&serving.graphs_ready),
        metrics_snapshot: Arc::new(front::MetricsSnapshot::default()),
        // A replay boot serves the same browser surface; keep the
        // configured allow-list so its probes grant like dispatch does.
        cors_origins: serving.cors_origins.clone(),
        self_test: world.self_test().cloned(),
        dp_ep_pre_prep: None,
        discovery: Some(Arc::new(front::DiscoverySnapshot::from_serving(serving))),
    };
    if std::env::var_os("SIM4_TRACE_RANK").is_some() {
        eprintln!(
            "[ sim4 rank ] rank {rank} listening on {}",
            listener.local_addr().map(|a| a.port()).unwrap_or(0)
        );
    }
    let epoch = Instant::now();
    std::thread::spawn(move || {
        if let Err(error) = front::run_front(listener, jobs, front_config, epoch) {
            crate::serve_log::log_request_rejected(format_args!("sim4 front: {error}"));
        }
    });
    // The production boot seeds the deferred catalogue on this thread
    // before it pulls its first job (`serve/run.rs`
    // `preinstantiate_catalogue_deferred`); the boot-liveness cell parks
    // here to hold that shape while it polls the world front.
    let mut direct_rows = match probe {
        Some(RankProbe::Build { entered, release }) => {
            entered.send(())?;
            // The observer drops its sender after the last poll (also on error).
            let _ = release.recv();
            None
        }
        Some(RankProbe::DirectRows { port, inject }) => Some((port, inject)),
        None => None,
    };
    let admission = world.admission();
    let mut queue = crate::admission::Queue::new();
    let mut refusals_armed = 0usize;
    loop {
        if stop.load(Ordering::SeqCst) || world.abort_reason().is_some() {
            break;
        }
        // The same window the production dispatch loop runs: snapshot
        // before the driver's first request, restore on its ack, and fail
        // the rank typed when it named a step.
        crate::serve::self_test::dispatch_step(serving)?;
        for job in work.try_iter() {
            crate::serve::ingest_job(&mut queue, &mut serving.metrics, job);
        }
        // Mirror the production dispatch loop: a promoted join cohort is
        // the coordinator's next initial wave, and every rank must start
        // it before any older tagged group.
        let preferred_initial = if config.continuous {
            admission.next_initial()
        } else {
            None
        };
        if let Some(wave) =
            crate::serve::take_queued_wave_preferred(&mut queue, preferred_initial)
        {
            let tag = match &wave {
                crate::serve::QueuedWave::Complete { tag, .. }
                | crate::serve::QueuedWave::Short { tag, .. } => *tag,
            };
            if std::env::var_os("SIM4_TRACE_RANK").is_some() {
                eprintln!("[ sim4 rank ] rank {rank} tagged wave {}", tag.id);
            }
            let jobs = match wave {
                crate::serve::QueuedWave::Complete { jobs, .. } => jobs,
                crate::serve::QueuedWave::Short { .. } => {
                    match crate::serve::await_announced_wave(
                        &mut queue,
                        &work,
                        &mut serving.metrics,
                        &wave_delivery,
                        tag,
                        Duration::from_secs(10),
                    ) {
                        crate::serve::WaveWait::Ready => continue,
                        other => anyhow::bail!(
                            "rank {rank}: wave {} was not delivered: {other:?}",
                            tag.id
                        ),
                    }
                }
            };
            let mut batch = Vec::with_capacity(jobs.len());
            for job in jobs {
                let Job {
                    stream,
                    request,
                    enqueued_at,
                    wave,
                    wave_checked: _,
                    permit: _,
                } = job;
                if config.continuous {
                    if let Some(tag) = wave {
                        if admission
                            .is_canceled(crate::continuous::LaneKey::new(tag.id, tag.lane))
                        {
                            drop(stream);
                            continue;
                        }
                    }
                }
                let Some((method, path, body, headers)) = request else {
                    serving.metrics.errors += 1;
                    drop(stream);
                    continue;
                };
                batch.push(crate::serve::BatchRow {
                    stream,
                    method,
                    path,
                    body,
                    headers,
                    enqueued_at,
                });
            }
            if batch.is_empty() {
                if config.continuous && admission.is_initial_pending(tag.id) {
                    let _ = admission.enter_wave(rank, tag.id);
                    let _ = admission.leave_wave(rank, tag.id);
                }
                continue;
            }
            if config.continuous {
                admission.enter_wave(rank, tag.id)?;
            }
            if let Some((port, inject)) = direct_rows.take() {
                // The direct requests land in a running tagged wave, before
                // its ranks can decode past the test's injection point.
                inject.send(port)?;
                let mut remaining = config.untagged_rows.max(2);
                while remaining > 0 {
                    let job = work.recv_timeout(Duration::from_secs(15))?;
                    if job.wave.is_none()
                        && job.request.as_ref().is_some_and(|(_, path, _, _)| {
                            path == "/v1/chat/completions"
                        })
                    {
                        remaining -= 1;
                    }
                    crate::serve::ingest_job(&mut queue, &mut serving.metrics, job);
                }
            }
            // The replay's late rank: the peer group reaches the plan and
            // the gate first, exactly like a slow NVMe read on one host.
            maybe_skew(config, rank, tag.id);
            if config.refusals > 0 && rank == 2 && refusals_armed < config.refusals {
                // One arm per configured refusal. The flag stays armed across
                // a full-prefill wave until the next restore actually reads a
                // row, so a refusal cannot be lost to a cache miss.
                super::arm_refusal();
                refusals_armed += 1;
            }
            serving.begin_wave(tag.id);
            let ctx = crate::serve::WaveAdmissionContext {
                admission: &admission,
                rank,
                wave: tag.id,
            };
            let outcome = if config.continuous {
                serving.handle_batch(batch, &work, &mut queue, Some(&ctx))
            } else {
                serving.handle_batch(batch, &work, &mut queue, None)
            };
            if let Err(failure) = outcome {
                let abort = crate::serve::wave_failure_aborts_world(&failure);
                // The pre-launch symmetric causes are recorded for the
                // front; a terminal cause is never recorded (abort wins).
                let record = crate::serve::wave_failure_record(&failure);
                let e = match failure {
                    crate::serve::BatchFailure::Lane(e)
                    | crate::serve::BatchFailure::Wave(e) => e,
                };
                crate::serve_log::log_request_rejected(format_args!(
                    "rank {rank} wave {}: {e:#}",
                    tag.id
                ));
                if abort {
                    world.abort_in_wave(rank, tag.id, format!("wave {} failed: {e:#}", tag.id));
                    break;
                }
                if let Some(reason) = record {
                    world.fail_wave(tag.id, reason);
                }
                if config.continuous {
                    admission.promote_pending_joins(crate::serve::WAVE_ENDED_JOIN_REASON);
                }
            }
            if config.continuous {
                admission.leave_wave(rank, tag.id)?;
            }
            if let Some(finished) = config.wave_finished {
                finished(rank);
            }
            continue;
        }
        // No tagged wave is queued: collect the untagged rows (health,
        // metrics, a direct client) the front handed this rank. The
        // production dispatch batches them exactly like this: a single row
        // takes the serial path, two or more take `handle_batch` with no
        // wave context (the untagged generation).
        let mut untagged: Vec<Job> = Vec::new();
        let settle = Instant::now() + Duration::from_millis(10);
        while untagged.len() < config.max_batch {
            if let Some((_, job)) = queue.pop_front() {
                untagged.push(job);
                continue;
            }
            let now = Instant::now();
            if now >= settle {
                break;
            }
            match work.recv_timeout(settle - now) {
                Ok(job) => {
                    let _ = crate::serve::ingest_job(&mut queue, &mut serving.metrics, job);
                }
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => break,
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }
        if untagged.is_empty() {
            match work.recv_timeout(Duration::from_millis(50)) {
                Ok(job) => {
                    let _ = crate::serve::ingest_job(&mut queue, &mut serving.metrics, job);
                }
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
            }
            continue;
        }
        if std::env::var_os("SIM4_TRACE_RANK").is_some() {
            eprintln!(
                "[ sim4 rank ] rank {rank} untagged waves {:?}",
                untagged.iter().map(|job| job.wave).collect::<Vec<_>>()
            );
        }
        // A tagged job that arrived after `take_queued_wave` ran belongs to
        // a wave, not to this untagged row set: put it back so the wave
        // path takes it with its siblings. `hand_off` re-parses the tag
        // from the request's own header block (`front.rs` `let tag =
        // super::WaveTag::parse(&request.3)`), so a tagged row always
        // reaches this branch with `wave: Some`.
        let tagged = untagged.iter().any(|job| job.wave.is_some());
        if tagged {
            for job in untagged {
                queue.push(job.enqueued_at, job);
            }
            continue;
        }
        if std::env::var_os("SIM4_TRACE_RANK").is_some() {
            for job in &untagged {
                if let Some((method, path, _, headers)) = &job.request {
                    let tags: Vec<&str> = headers
                        .lines()
                        .filter(|line| line.to_ascii_lowercase().contains("x-ember"))
                        .collect();
                    eprintln!(
                        "[ sim4 rank ] rank {rank} untagged job {method} {path} tags {tags:?}"
                    );
                }
            }
        }
        let mut batch = Vec::with_capacity(untagged.len());
        for job in untagged {
            let Job {
                stream,
                request,
                enqueued_at,
                wave: _,
                wave_checked: _,
                permit: _,
            } = job;
            let Some((method, path, body, headers)) = request else {
                serving.metrics.errors += 1;
                drop(stream);
                continue;
            };
            batch.push(crate::serve::BatchRow {
                stream,
                method,
                path,
                body,
                headers,
                enqueued_at,
            });
        }
        if std::env::var_os("SIM4_TRACE_RANK").is_some() {
            eprintln!("[ sim4 rank ] rank {rank} untagged rows {}", batch.len());
        }
        if batch.is_empty() {
            continue;
        }
        // The same refusal the production dispatch loop applies: a
        // multi-rank world answers an untagged generation row with the
        // typed 400 before admission; a diagnostic row is served here.
        if crate::serve::serve_untagged_dispatch(serving, &mut batch) {
            continue;
        }
        if batch.len() == 1 {
            let row = batch.pop().expect("one untagged row");
            let (stream, method, path, body, headers, enqueued_at) = (
                row.stream,
                row.method,
                row.path,
                row.body,
                row.headers,
                row.enqueued_at,
            );
            if std::env::var_os("SIM4_TRACE_RANK").is_some() {
                eprintln!("[ sim4 rank ] rank {rank} untagged single {method} {path}");
            }
            // One untagged row's error is that row's answer, not the
            // rank's: the production loop logs and continues.
            let (method_label, path_label) = (method.clone(), path.clone());
            if let Err(error) =
                serving.handle(stream, method, path, body, headers, Some(enqueued_at))
            {
                crate::serve_log::log_request_rejected(format_args!(
                    "rank {rank} untagged {method_label} {path_label}: {error:#}"
                ));
            }
            if std::env::var_os("SIM4_TRACE_RANK").is_some() {
                eprintln!("[ sim4 rank ] rank {rank} untagged single done");
            }
        } else {
            // An untagged cohort in a multi-rank world is the #464 shape.
            // On main it votes at the shared gate with `u64::MAX` and no
            // peer can pair; the fixed tree refuses it as a request, not a
            // world abort.
            serving.begin_wave(crate::serve::UNTAGGED_WAVE);
            let outcome = serving.handle_batch(batch, &work, &mut queue, None);
            if std::env::var_os("SIM4_TRACE_RANK").is_some() {
                eprintln!("[ sim4 rank ] rank {rank} untagged batch done");
            }
            if let Err(failure) = outcome {
                let abort = crate::serve::wave_failure_aborts_world(&failure);
                let e = match failure {
                    crate::serve::BatchFailure::Lane(e)
                    | crate::serve::BatchFailure::Wave(e) => e,
                };
                crate::serve_log::log_request_rejected(format_args!(
                    "rank {rank} untagged cohort: {e:#}"
                ));
                if abort {
                    world.abort(rank, format!("untagged cohort: {e:#}"));
                    break;
                }
            }
        }
    }
    if let Some(finish) = config.rank_finish {
        finish(rank, serving);
    }
    Ok(())
}

fn maybe_skew(config: &SimConfig, rank: usize, wave: u64) {
    // Both odd ranks are late on one wave in five by
    // `(skew_ms - 200) * (1 + wave % 3) / speed`: 58-173 ms of wall time
    // at the defaults (2,500 ms, speed 40), i.e. 2.3-6.9 s simulated. It is
    // part of the trace shape, not a liveness test: the gate's deadline is
    // 60 s.
    let late = (wave.wrapping_mul(0x9E37_79B9) >> 7).is_multiple_of(5);
    if late && rank % 2 == 1 {
        let delay = Duration::from_millis(
            config.skew_ms.saturating_sub(200) * (1 + (wave % 3)) / config.speed.max(1),
        );
        if !delay.is_zero() {
            std::thread::sleep(delay);
        }
    }
}

/// The production chat request body a measured turn sends.
fn request_body(turn: Turn, messages: &[(String, String)], stream: bool) -> Vec<u8> {
    let payload = serde_json::json!({
        "messages": messages.iter().map(|(role, content)| {
            serde_json::json!({"role": role, "content": content})
        }).collect::<Vec<_>>(),
        "max_tokens": turn.output,
        "stream": stream,
    });
    serde_json::to_vec(&payload).expect("sim4 request json")
}

/// The user text that grows a conversation to `prompt` characters. The
/// replay tokenizer is one id per character, so this is a token count; the
/// template's own markers are the small overhang.
fn filler(seed: usize, count: usize) -> String {
    const WORDS: [&str; 12] = [
        "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india",
        "juliet", "kilo", "lima",
    ];
    let mut text = String::with_capacity(count + 32);
    let mut state = seed as u64 | 1;
    while text.len() < count {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let word = WORDS[(state >> 33) as usize % WORDS.len()];
        text.push_str(word);
        text.push(' ');
    }
    text.truncate(count);
    text
}

/// Drive one session against the world front.
#[allow(clippy::too_many_arguments)]
fn drive_session(
    config: &SimConfig,
    session: &Session,
    port: u16,
    exchanges: Arc<Mutex<Vec<Exchange>>>,
    stop: Arc<AtomicBool>,
    hang_up_at: Option<usize>,
    launch_logs: Vec<Arc<Mutex<Vec<super::hooks::LaunchRecord>>>>,
    drop_launch_lens: Arc<Mutex<Option<Vec<usize>>>>,
) {
    let system = if config.session_nonce {
        format!(
            "You are a helpful assistant. Answer item {} briefly.",
            session.id
        )
    } else {
        "You are a helpful assistant. Answer briefly.".to_string()
    };
    let mut messages: Vec<(String, String)> = vec![("system".to_string(), system)];
    let mut prompt_chars = messages[0].1.len() + 4;
    // The restore arm's cold turn repeats verbatim on the restored turn.
    let mut first_user: Option<String> = None;
    // A fault replay pairs session 1 with session 0's checkpoint; every
    // other session keeps its own prompt so a refusal cannot change a
    // sibling's cached count.
    let restore_pair = config.one_refusal_replay() && session.id == 1;
    if restore_pair {
        // A barrier, not a delay: the restore arm must not add its lane
        // before the cold turn publishes the checkpoint. Waiting for the
        // exchange (not only a 200) means a failed cold turn fails the
        // restore instead of parking until the replay watchdog.
        while !stop.load(Ordering::SeqCst)
            && !exchanges
                .lock()
                .expect("sim4 exchanges")
                .iter()
                .any(|exchange| exchange.session == 0 && exchange.turn == 0)
        {
            std::thread::sleep(Duration::from_millis(2));
        }
        if stop.load(Ordering::SeqCst) {
            return;
        }
    }
    let wall_start = Instant::now();
    for (index, turn) in session.turns.iter().enumerate() {
        if stop.load(Ordering::SeqCst) {
            return;
        }
        // The server is allowed to fall behind: the client does not send
        // the next turn until the previous answer arrived.
        let due = Duration::from_secs_f64(turn.at / config.speed.max(1) as f64);
        let elapsed = wall_start.elapsed();
        if due > elapsed {
            std::thread::sleep(due - elapsed);
        }
        let wanted = turn.prompt_tokens.saturating_sub(prompt_chars).max(1);
        let repeat = config.repeat_prompt && index > 0;
        let seed = if restore_pair {
            index
        } else {
            session.id * 131 + index
        };
        let content = if repeat {
            first_user.clone().unwrap_or_else(|| filler(seed, wanted))
        } else {
            filler(seed, wanted)
        };
        if !repeat {
            prompt_chars = prompt_chars.saturating_add(wanted);
            if index == 0 {
                first_user = Some(content.clone());
            }
        }
        messages.push(("user".to_string(), content));
        let mut turn = *turn;
        turn.output = turn.output.min(config.output_cap.max(1));
        let drop = config.drop_after_tokens.map(|after_tokens| ClientDrop {
            after_tokens,
            logs: &launch_logs,
            lens: &drop_launch_lens,
        });
        let hang_up = hang_up_at == Some(index);
        let body = request_body(turn, &messages, drop.is_some());
        let started = wall_start.elapsed().as_secs_f64() * config.speed.max(1) as f64;
        match http_post(
            port,
            &body,
            hang_up,
            config.read_timeout_secs,
            drop.as_ref(),
        ) {
            Ok(Some((status, answer))) => {
                if status != 200 && std::env::var_os("SIM4_FUZZ_DEBUG").is_some() {
                    eprintln!(
                        "[ sim4 fuzz debug ] session {} turn {index} status {status}: {}",
                        session.id,
                        answer.chars().take(600).collect::<String>()
                    );
                }
                let (content, prompt_tokens, cached_tokens) =
                    extract_answer(&answer).unwrap_or_default();
                let answer_len = content.len();
                let stale_join = status == 500
                    && error_code(&answer).as_deref() == Some("admission_boundary_stale");
                exchanges.lock().expect("sim4 exchanges").push(Exchange {
                    session: session.id,
                    turn: index,
                    status: Some(status),
                    body_len: answer.len(),
                    answer_len,
                    prompt_tokens,
                    cached_tokens,
                    at: started,
                    stale_join,
                });
                messages.push(("assistant".to_string(), content));
                prompt_chars = prompt_chars
                    .saturating_add(answer_len)
                    .saturating_add(4);
            }
            Ok(None) => {
                exchanges.lock().expect("sim4 exchanges").push(Exchange {
                    session: session.id,
                    turn: index,
                    status: None,
                    body_len: 0,
                    answer_len: 0,
                    prompt_tokens: 0,
                    cached_tokens: 0,
                    at: started,
                    stale_join: false,
                });
                return;
            }
            Err(error) => {
                exchanges.lock().expect("sim4 exchanges").push(Exchange {
                    session: session.id,
                    turn: index,
                    status: Some(0),
                    body_len: format!("{error:#}").len(),
                    answer_len: 0,
                    prompt_tokens: 0,
                    cached_tokens: 0,
                    at: started,
                    stale_join: false,
                });
                return;
            }
        }
    }
}

/// The client-side drop probe for [`SimConfig::drop_after_tokens`]: the
/// number of content tokens to read and the launch logs to stamp at close.
struct ClientDrop<'a> {
    after_tokens: usize,
    logs: &'a [Arc<Mutex<Vec<super::hooks::LaunchRecord>>>],
    lens: &'a Arc<Mutex<Option<Vec<usize>>>>,
}

fn http_post(
    port: u16,
    body: &[u8],
    hang_up: bool,
    read_timeout_secs: u64,
    probe: Option<&ClientDrop<'_>>,
) -> anyhow::Result<Option<(u16, String)>> {
    let mut stream = TcpStream::connect(("127.0.0.1", port))?;
    // A zero `read_timeout_secs` means no client deadline. The CI fleet
    // shape uses it: a loaded debug host can take a wave past any short
    // wall-clock bound, and the replay watchdog aborts a stuck world.
    // A positive value is the fuzzer's short bound, which must fail a
    // stranded wave quickly.
    if read_timeout_secs > 0 {
        let timeout = Duration::from_secs(read_timeout_secs);
        stream.set_read_timeout(Some(timeout))?;
        stream.set_write_timeout(Some(timeout))?;
    }
    let head = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n\
         Content-Type: application/json\r\nContent-Length: {}\r\n\
         Connection: close\r\n\r\n",
        body.len()
    );
    let send = |stream: &mut TcpStream| {
        stream.write_all(head.as_bytes())?;
        stream.write_all(body)?;
        stream.flush()
    };
    if hang_up && probe.is_none() {
        crate::world_proxy::initial_cohort(port)
            .expect("hang-up replay gate")
            .hang_up_at_dispatch(stream, send)?;
        return Ok(None);
    }
    send(&mut stream)?;
    if let Some(probe) = probe {
        return http_drop_after_tokens(stream, probe);
    }
    let mut response = Vec::new();
    stream.read_to_end(&mut response)?;
    let text = String::from_utf8_lossy(&response);
    let status = text
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|code| code.parse().ok())
        .unwrap_or(0);
    Ok(Some((status, text.to_string())))
}

/// Read a streamed chat answer until `probe.after_tokens` content deltas
/// have arrived, then close the socket and stamp each rank's launch log.
///
/// This is the public tool's cell ending: it reads the measured window,
/// stops reading, and closes the response. A server that keeps decoding
/// after that close is measured by the decode entries the logs receive
/// after this stamp.
fn http_drop_after_tokens(
    mut stream: TcpStream,
    probe: &ClientDrop<'_>,
) -> anyhow::Result<Option<(u16, String)>> {
    let mut raw = Vec::new();
    let mut chunk = [0u8; 8192];
    let mut header_done = false;
    let mut pending: Vec<u8> = Vec::new();
    let mut tokens = 0usize;
    loop {
        let n = stream.read(&mut chunk)?;
        if n == 0 {
            anyhow::bail!("stream ended after {tokens} content tokens");
        }
        raw.extend_from_slice(&chunk[..n]);
        if !header_done {
            let Some(end) = find_header_end(&raw) else {
                continue;
            };
            let head = String::from_utf8_lossy(&raw[..end]);
            if !head.starts_with("HTTP/1.1 200") {
                anyhow::bail!("stream answered {head}");
            }
            header_done = true;
            pending.extend_from_slice(&raw[end + 4..]);
        } else {
            pending.extend_from_slice(&chunk[..n]);
        }
        while let Some(end) = find_double_newline(&pending) {
            let block: Vec<u8> = pending.drain(..end + 2).collect();
            let text = String::from_utf8_lossy(&block);
            for line in text.lines() {
                let Some(data) = line.strip_prefix("data: ") else {
                    continue;
                };
                let Ok(value) = serde_json::from_str::<serde_json::Value>(data) else {
                    continue;
                };
                let delta = value
                    .get("choices")
                    .and_then(|choices| choices.get(0))
                    .and_then(|choice| choice.get("delta"));
                let Some(delta) = delta else {
                    continue;
                };
                let has_text =
                    ["content", "reasoning_content", "reasoning"]
                        .iter()
                        .any(|field| {
                            delta
                                .get(field)
                                .and_then(|value| value.as_str())
                                .is_some_and(|value| !value.is_empty())
                        });
                if has_text {
                    tokens += 1;
                }
            }
            if tokens >= probe.after_tokens {
                let lens: Vec<usize> = probe
                    .logs
                    .iter()
                    .map(|log| log.lock().expect("sim4 rank launches").len())
                    .collect();
                let mut slot = probe.lens.lock().expect("sim4 drop launch lens");
                match slot.as_mut() {
                    Some(current) => {
                        for (current, lens) in current.iter_mut().zip(&lens) {
                            *current = (*current).max(*lens);
                        }
                    }
                    None => *slot = Some(lens),
                }
                drop(slot);
                drop(stream);
                return Ok(None);
            }
        }
    }
}

fn find_header_end(raw: &[u8]) -> Option<usize> {
    raw.windows(4).position(|window| window == b"\r\n\r\n")
}

fn find_double_newline(raw: &[u8]) -> Option<usize> {
    raw.windows(2).position(|window| window == b"\n\n")
}

/// The answer text and the usage cache fields of one buffered chat reply.
fn extract_answer(response: &str) -> Option<(String, u64, u64)> {
    let body = response.split_once("\r\n\r\n")?.1;
    let value: serde_json::Value = serde_json::from_str(body).ok()?;
    let content = value
        .get("choices")?
        .get(0)?
        .get("message")?
        .get("content")?
        .as_str()?
        .to_string();
    let usage = value.get("usage")?;
    let prompt = usage
        .get("prompt_tokens")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(0);
    let cached = usage
        .get("prompt_tokens_details")
        .and_then(|details| details.get("cached_tokens"))
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(0);
    Some((content, prompt, cached))
}

/// The `error.code` of a JSON error response, if it has one.
fn error_code(response: &str) -> Option<String> {
    let body = response.split_once("\r\n\r\n")?.1;
    let value: serde_json::Value = serde_json::from_str(body).ok()?;
    Some(value.get("error")?.get("code")?.as_str()?.to_string())
}

/// Send `rows` (at least two) untagged chat requests to each of ranks 0
/// and 2 while the world is running. This is the only producer of
/// `UNTAGGED_WAVE` gate entries: the world front tags every cohort it
/// forms, so only a client that reaches a rank's own port produces the
/// #464 identity.
fn inject_untagged(ports: std::sync::mpsc::Receiver<u16>, model_turns: usize) -> Vec<u16> {
    let mut threads = Vec::new();
    for port in ports {
        if std::env::var_os("SIM4_TRACE_RANK").is_some() {
            eprintln!("[ sim4 inject ] direct rows to rank port {port}");
        }
        for _ in 0..model_turns.max(2) {
            threads.push(std::thread::spawn(move || {
                let body = serde_json::to_vec(&serde_json::json!({
                    "messages": [{"role": "user", "content": "untagged direct row"}],
                    "max_tokens": 4,
                    "stream": false,
                }))
                .expect("untagged json");
                match http_post(port, &body, false, 15, None) {
                    Ok(Some((status, _))) => status,
                    Ok(None) => 0,
                    Err(_) => 0,
                }
            }));
        }
    }
    threads
        .into_iter()
        .map(|thread| thread.join().expect("direct row"))
        .collect()
}

/// A free loopback port for the world front. The listener is dropped before
/// `world_proxy::run` binds it; the simulator's own worlds are serialised by
/// [`SIM_LOCK`], and the kernel does not hand the same ephemeral port to two
/// live sockets, so the window is negligible.
fn free_port() -> std::io::Result<u16> {
    let listener = TcpListener::bind(("127.0.0.1", 0))?;
    let port = listener.local_addr()?.port();
    drop(listener);
    Ok(port)
}

/// Wait until every rank front answers `GET /health`.
fn wait_for_ranks(ports: &[u16], world: &crate::rank_group::RankWorld) -> anyhow::Result<()> {
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        if let Some(reason) = world.abort_reason() {
            anyhow::bail!("the world aborted before every rank served: {reason}");
        }
        if ports.iter().all(|port| probe_health(*port)) {
            return Ok(());
        }
        if Instant::now() >= deadline {
            anyhow::bail!("a rank front did not answer /health within 10 s");
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// Wait until the world front accepts a connection. The probe opens and
/// closes a socket without sending a request, which the front reads as a
/// malformed empty row and drops.
fn wait_for_front(port: u16) -> anyhow::Result<()> {
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        if TcpStream::connect(("127.0.0.1", port)).is_ok() {
            return Ok(());
        }
        if Instant::now() >= deadline {
            anyhow::bail!("the world front did not listen within 10 s");
        }
        std::thread::sleep(Duration::from_millis(10));
    }
}

fn probe_health(port: u16) -> bool {
    let Ok(mut stream) = TcpStream::connect(("127.0.0.1", port)) else {
        return false;
    };
    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
    let _ = stream
        .write_all(b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
    let mut byte = [0u8; 1];
    matches!(stream.read(&mut byte), Ok(n) if n > 0)
}

/// One whole raw answer read by [`http_probe`]: the status, the reply's
/// `Content-Type` value lowercased (empty when absent), the raw response and
/// its body.
struct ProbeAnswer {
    status: u16,
    content_type: String,
    raw: String,
    body: String,
}

/// Send one raw POST through the world front and read the whole answer,
/// with the same timeout discipline as [`http_post`]. The chat lane keeps
/// its own fixed request; this sibling carries a caller-supplied path and
/// headers so the probe rows can name the Files and Messages routes.
fn http_probe(
    port: u16,
    path: &str,
    headers: &str,
    body: &[u8],
    read_timeout_secs: u64,
) -> anyhow::Result<ProbeAnswer> {
    let mut stream = TcpStream::connect(("127.0.0.1", port))?;
    let timeout = Duration::from_secs(read_timeout_secs.max(1));
    stream.set_read_timeout(Some(timeout))?;
    stream.set_write_timeout(Some(timeout))?;
    let head = format!(
        "POST {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n{headers}\
         Content-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(head.as_bytes())?;
    stream.write_all(body)?;
    stream.flush()?;
    let mut response = Vec::new();
    stream.read_to_end(&mut response)?;
    let raw = String::from_utf8_lossy(&response).to_string();
    let (head, body) = match raw.split_once("\r\n\r\n") {
        Some((head, body)) => (head.to_string(), body.to_string()),
        None => (raw.clone(), String::new()),
    };
    let status = head
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|code| code.parse().ok())
        .unwrap_or(0);
    let content_type = head
        .lines()
        .find_map(|line| {
            let (name, value) = line.split_once(':')?;
            name.trim()
                .eq_ignore_ascii_case("content-type")
                .then(|| value.trim().to_ascii_lowercase())
        })
        .unwrap_or_default();
    Ok(ProbeAnswer {
        status,
        content_type,
        raw,
        body,
    })
}

/// Fold one probe call's result into the outcome row the tests read. A
/// transport failure keeps its text in `body` with status 0, so a probe
/// that never reached the front fails the assertion with the reason.
fn probe_reply(call: &str, result: anyhow::Result<ProbeAnswer>, raw_body: bool) -> ProbeReply {
    match result {
        Ok(answer) => ProbeReply {
            call: call.to_string(),
            status: answer.status,
            content_type: answer.content_type,
            body: if raw_body { answer.raw } else { answer.body },
        },
        Err(error) => ProbeReply {
            call: call.to_string(),
            status: 0,
            content_type: String::new(),
            body: format!("{error:#}"),
        },
    }
}

/// The `id` of an uploaded file, as the probe's upload row reported it.
fn probe_file_id(reply: &ProbeReply) -> Option<String> {
    serde_json::from_str::<serde_json::Value>(&reply.body)
        .ok()?
        .get("id")?
        .as_str()
        .map(str::to_string)
}

/// The probe rows, driven through the world front while it is alive and no
/// session is running: the front handles each request as its own cohort, so
/// the upload lands in every rank's store before the document row names it.
/// The rows answer in this order: `files.upload`, `messages.plain`,
/// `messages.document`, `messages.stream`, `messages.stale`.
fn probe_messages(port: u16) -> Vec<ProbeReply> {
    const BOUNDARY: &str = "sim4probe";
    const FILE_BODY: &str = "# Notes\n\nfixture body for the document probe.\n";
    let upload = format!(
        "--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"purpose\"\r\n\r\n\
         user_data\r\n\
         --{BOUNDARY}\r\nContent-Disposition: form-data; name=\"file\"; \
         filename=\"notes.md\"\r\nContent-Type: text/markdown\r\n\r\n\
         {FILE_BODY}\r\n--{BOUNDARY}--\r\n"
    );
    let api_key = "x-api-key: sk-sim4\r\n";
    let upload_headers =
        format!("Content-Type: multipart/form-data; boundary={BOUNDARY}\r\n{api_key}");
    let json_headers = format!("Content-Type: application/json\r\n{api_key}");
    let mut probes = Vec::with_capacity(5);
    let uploaded = probe_reply(
        "files.upload",
        http_probe(
            port,
            "/anthropic/v1/files",
            &upload_headers,
            upload.as_bytes(),
            15,
        ),
        false,
    );
    let file_id = probe_file_id(&uploaded).unwrap_or_default();
    probes.push(uploaded);

    // A plain buffered row: the token count every document row is measured
    // against.
    let plain = serde_json::json!({
        "model": "replay-model",
        "max_tokens": 8,
        "stream": false,
        "messages": [{"role": "user", "content": "x"}],
    });
    probes.push(probe_reply(
        "messages.plain",
        http_probe(
            port,
            "/anthropic/v1/messages",
            &json_headers,
            &serde_json::to_vec(&plain).expect("plain messages json"),
            15,
        ),
        false,
    ));

    // The same row with the uploaded file as a `document` block. Before
    // the batch seam resolved blocks this row is a 400
    // `unsupported content block type document`.
    let document = serde_json::json!({
        "model": "replay-model",
        "max_tokens": 8,
        "stream": false,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": "x"},
            {"type": "document", "source": {"type": "file", "file_id": file_id}},
        ]}],
    });
    probes.push(probe_reply(
        "messages.document",
        http_probe(
            port,
            "/anthropic/v1/messages",
            &json_headers,
            &serde_json::to_vec(&document).expect("document messages json"),
            15,
        ),
        false,
    ));

    // The streamed row: the front relays rank 0's SSE blocks and publishes
    // the held `message_stop` commit only after the world agrees.
    let stream = serde_json::json!({
        "model": "replay-model",
        "max_tokens": 4,
        "stream": true,
        "messages": [{"role": "user", "content": "stream me"}],
    });
    probes.push(probe_reply(
        "messages.stream",
        http_probe(
            port,
            "/anthropic/v1/messages",
            &format!("Accept: text/event-stream\r\n{json_headers}"),
            &serde_json::to_vec(&stream).expect("stream messages json"),
            15,
        ),
        true,
    ));

    // A stale id must be refused, so acceptance of the row above cannot
    // come from silently dropping the block.
    let stale = serde_json::json!({
        "model": "replay-model",
        "max_tokens": 8,
        "stream": false,
        "messages": [{"role": "user", "content": [
            {"type": "document", "source": {"type": "file", "file_id": "file-api-0000"}},
        ]}],
    });
    probes.push(probe_reply(
        "messages.stale",
        http_probe(
            port,
            "/anthropic/v1/messages",
            &json_headers,
            &serde_json::to_vec(&stale).expect("stale messages json"),
            15,
        ),
        false,
    ));
    probes
}

/// Boot four ranks, run the world front on an ephemeral port, replay
/// `sessions`, and return what every rank executed.
/// One simulator world at a time. Each replay is four rank threads, a
/// front and up to 21 client threads; several in parallel oversubscribe the
/// CI box and a starved rank fills its front queue, which the world treats
/// as a lost lane. The lock serialises only the simulator's own worlds.
static SIM_LOCK: Mutex<()> = Mutex::new(());

/// Give a health cell its own process-wide drain. Reserve the parent's
/// simulator slot while the child runs; the child has its own `SIM_LOCK`,
/// released here before it enters any replay.
pub(super) fn isolated_health_cell() -> bool {
    let _serial = SIM_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    crate::serve::run_isolated_test()
}

/// Boot the four-rank world, park rank 0 inside a stand-in graph build,
/// and poll the world front's `/health` before releasing it.
///
/// The parked rank stands where the production boot runs
/// `preinstantiate_catalogue_deferred` on its dispatch thread: the fronts
/// are up and the dispatch thread publishes nothing until the build
/// returns. Every poll must be answered from the last published state.
pub(crate) fn poll_health_while_a_rank_builds(
    config: &SimConfig,
    polls: usize,
) -> anyhow::Result<Vec<serde_json::Value>> {
    let _serial = SIM_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    let (entered, building) = std::sync::mpsc::channel();
    let (release, parked) = std::sync::mpsc::channel();
    let mut build = Some(RankProbe::Build { entered, release: parked });
    let world = sim_world(config);
    let stop = Arc::new(AtomicBool::new(false));
    let listeners: Vec<TcpListener> = (0..4)
        .map(|_| TcpListener::bind(("127.0.0.1", 0)))
        .collect::<std::io::Result<_>>()?;
    let ports: Vec<u16> = listeners
        .iter()
        .map(|listener| listener.local_addr().map(|addr| addr.port()))
        .collect::<std::io::Result<_>>()?;
    let mut rank_threads = Vec::with_capacity(4);
    for (rank, listener) in listeners.into_iter().enumerate() {
        let config = config.clone();
        let world = Arc::clone(&world);
        let stop = Arc::clone(&stop);
        let probe = build.take(); // Only the first rank parks.
        rank_threads.push(std::thread::spawn(move || {
            let mut serving = sim_serving(&config, rank, &world);
            // The counts a boot publishes before its deferred pass: the
            // poll asserts they are what every answer carries.
            serving
                .graphs_ready
                .set(18, 125, crate::serve::SeedRefusal::Deferred);
            let hooks = Hooks {
                world: Arc::clone(&world),
                rank,
                ordinal: 0,
                launches: Arc::new(Mutex::new(Vec::new())),
                prefill_delay: Duration::ZERO,
                decode_delay: Arc::new(|_| Duration::ZERO),
                refuse_next_state: std::cell::Cell::new(false),
                perturbation: None,
                perturb_calls: std::cell::Cell::new(0),
                perturb_fired: Arc::new(AtomicBool::new(false)),
            };
            let result = super::with_hooks(hooks, || {
                crate::contract_stage::with_prefill_chunk_cap(
                    Some(config.prefill_chunk()),
                    || run_rank(&config, rank, &mut serving, listener, world, stop, probe),
                )
            });
            if let Err(error) = result {
                crate::serve_log::log_request_rejected(format_args!(
                    "sim4 boot health rank {rank}: {error:#}"
                ));
            }
        }));
    }
    wait_for_ranks(&ports, &world)?;
    let front_port = free_port()?;
    let front_world = Arc::clone(&world);
    let front_ports = ports.clone();
    let front_config = config.clone();
    let gather = GatherPolicy {
        settle: Duration::from_millis(config.gather_ms.max(1)),
        mode: crate::admission::SettleMode::Fixed,
        quiet_gap: Duration::ZERO,
        cap: Duration::ZERO,
    };
    let front = std::thread::spawn(move || {
        crate::world_proxy::run(
            "127.0.0.1",
            front_port,
            &front_ports,
            front_world,
            front_config.max_batch,
            front_config.max_batch,
            gather,
            if front_config.continuous {
                crate::continuous::AdmissionMode::Continuous
            } else {
                crate::continuous::AdmissionMode::Wave
            },
            front_config.max_queue,
            None,
        )
    });
    wait_for_front(front_port)?;
    building.recv_timeout(Duration::from_secs(10))?;
    let answers = (0..polls).map(|_| http_health(front_port)).collect();
    drop(release);
    stop.store(true, Ordering::SeqCst);
    world.abort(0, "sim4 boot health probe finished");
    let _ = front.join();
    for thread in rank_threads {
        let _ = thread.join();
    }
    answers
}

/// One `/health` response. Socket timeouts only guard a stuck front.
fn http_health(port: u16) -> anyhow::Result<serde_json::Value> {
    let mut stream = TcpStream::connect(("127.0.0.1", port))?;
    stream.set_read_timeout(Some(Duration::from_secs(2)))?;
    stream.set_write_timeout(Some(Duration::from_secs(2)))?;
    stream
        .write_all(b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")?;
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw)?;
    let text = String::from_utf8_lossy(&raw);
    let (head, body) = text
        .split_once("\r\n\r\n")
        .ok_or_else(|| anyhow::anyhow!("/health answer has no body: {text:?}"))?;
    if !head.starts_with("HTTP/1.1 200 ") {
        anyhow::bail!("/health answered {head}");
    }
    Ok(serde_json::from_str(body)?)
}

pub(crate) fn run_replay(
    config: &SimConfig,
    sessions: &[Session],
) -> anyhow::Result<SimOutcome> {
    let _serial = SIM_LOCK.lock().unwrap_or_else(|poison| poison.into_inner());
    // A refusal arm fires when a rank reads a restore row, and only a wave
    // prefill ladder reads one. Normalize the whole replay, not only the
    // rank's serving mode: the front's admission mode and the rank
    // dispatch both read `continuous`, and a continuous front still joined
    // the restore lane decode-ready while the rank expected a ladder.
    let mut config = config.clone();
    if config.one_refusal_replay() {
        config.continuous = false;
    }
    let config = &config;
    let started = Instant::now();
    let world = sim_world(config);
    let stop = Arc::new(AtomicBool::new(false));
    let exchanges = Arc::new(Mutex::new(Vec::new()));
    let load_answers = Arc::new(Mutex::new(Vec::new()));
    let live_launch_logs: Vec<Arc<Mutex<Vec<super::hooks::LaunchRecord>>>> =
        (0..4).map(|_| Arc::new(Mutex::new(Vec::new()))).collect();
    let drop_launch_lens: Arc<Mutex<Option<Vec<usize>>>> = Arc::new(Mutex::new(None));
    let stats = Arc::new(Mutex::new(vec![RankStats::default(); 4]));
    let rank_failures: Arc<Mutex<Vec<Option<RankFailure>>>> =
        Arc::new(Mutex::new(vec![None; 4]));
    let prefill_logs = Arc::new(Mutex::new(vec![Vec::new(); 4]));
    let perturbed = Arc::new(AtomicBool::new(false));
    if let Some(case) = config
        .perturbation
        .filter(|case| case.input == super::RankLocalInput::ClockDeadline)
    {
        world
            .test_step_board()
            .expire_progress_deadline_at(case.at, Some((case.rank, Arc::clone(&perturbed))));
    }
    let listeners: Vec<TcpListener> = (0..4)
        .map(|_| TcpListener::bind(("127.0.0.1", 0)))
        .collect::<std::io::Result<_>>()?;
    let ports: Vec<u16> = listeners
        .iter()
        .map(|listener| listener.local_addr().map(|addr| addr.port()))
        .collect::<std::io::Result<_>>()?;
    let mut rank_threads = Vec::with_capacity(4);
    let (inject, ready_ports) = std::sync::mpsc::channel();
    for (rank, rank_launch_log) in live_launch_logs.iter().enumerate() {
        let world = Arc::clone(&world);
        let config = config.clone();
        let rank_launch_log = Arc::clone(rank_launch_log);
        let stats = Arc::clone(&stats);
        let rank_failures = Arc::clone(&rank_failures);
        let prefill_logs = Arc::clone(&prefill_logs);
        let stop = Arc::clone(&stop);
        let perturbed = Arc::clone(&perturbed);
        let probe = (config.untagged_rows > 0 && matches!(rank, 0 | 2)).then(|| {
            RankProbe::DirectRows { port: ports[rank], inject: inject.clone() }
        });
        let listener = listeners
            .get(rank)
            .expect("one listener per rank")
            .try_clone()?;
        rank_threads.push(std::thread::spawn(move || {
            let mut serving = sim_serving(&config, rank, &world);
            let hooks = Hooks {
                world: Arc::clone(&world),
                rank,
                ordinal: 0,
                launches: Arc::clone(&rank_launch_log),
                prefill_delay: prefill_delay(&config, rank),
                decode_delay: decode_delay(&config, rank),
                refuse_next_state: std::cell::Cell::new(false),
                perturbation: config.perturbation.filter(|case| case.rank == rank),
                perturb_calls: std::cell::Cell::new(0),
                perturb_fired: perturbed,
            };
            if config
                .completion_read_fault
                .as_ref()
                .is_some_and(|(fault_rank, _)| *fault_rank == rank)
            {
                let graph = config
                    .completion_read_fault
                    .as_ref()
                    .map(|(_, graph)| graph.as_str())
                    .unwrap_or_default();
                super::arm_completion_unsettled(graph);
            }
            let result = super::with_hooks(hooks, || {
                crate::contract_stage::with_prefill_chunk_cap(
                    Some(config.prefill_chunk()),
                    || run_rank(&config, rank, &mut serving, listener, world, stop, probe),
                )
            });
            prefill_logs.lock().expect("sim4 prefill logs")[rank] = super::take_prefill_log();
            if let Err(error) = result {
                crate::serve_log::log_request_rejected(format_args!(
                    "sim4 rank {rank}: {error:#}"
                ));
                rank_failures.lock().expect("sim4 rank failures")[rank] = Some(RankFailure {
                    typed_config_refusal: error
                        .downcast_ref::<crate::serve::ConfigRefusal>()
                        .is_some(),
                    exit_code: crate::exit_status(&error),
                    message: format!("{error:#}"),
                });
            }
            stats.lock().expect("sim4 stats")[rank] = RankStats {
                hits: serving.metrics.session_admission_hits,
                misses: serving.metrics.session_admission_misses,
                restores: serving.metrics.prefix_refused_restores,
                extensions: serving.metrics.session_extensions,
            };
        }));
    }
    drop(inject);
    wait_for_ranks(&ports, &world)?;
    let front_port = match config.front_port {
        Some(port) => port,
        None => free_port()?,
    };
    let _cohort = (config.initial_cohort > 0 || config.hang_ups > 0)
        .then(|| crate::world_proxy::hold_initial_cohort(front_port, config.initial_cohort));
    let front_world = Arc::clone(&world);
    let front_ports = ports.clone();
    let front_config = config.clone();
    let gather = GatherPolicy {
        settle: Duration::from_millis(config.gather_ms.max(1)),
        mode: crate::admission::SettleMode::Fixed,
        quiet_gap: Duration::ZERO,
        cap: Duration::ZERO,
    };
    let front = std::thread::spawn(move || {
        crate::world_proxy::run(
            "127.0.0.1",
            front_port,
            &front_ports,
            front_world,
            front_config.max_batch,
            front_config.max_batch,
            gather,
            if front_config.continuous {
                crate::continuous::AdmissionMode::Continuous
            } else {
                crate::continuous::AdmissionMode::Wave
            },
            front_config.max_queue,
            None,
        )
    });
    // The front binds in its own thread. A trace whose first turn is due
    // at t = 0 races that bind; wait for the listener before the clients.
    wait_for_front(front_port)?;
    let probe_result = config.probe_front.map(|probe| probe(front_port));
    // The probe rows ride the same front, before any session starts. The
    // front handles each request as its own cohort, so the upload is in
    // every rank's store before the document row names it. A disabled probe
    // leaves the replay untouched.
    let probes = if config.probe_messages {
        probe_messages(front_port)
    } else {
        Vec::new()
    };
    // A replay that outlives its deadline is a hang. The watchdog aborts
    // the world and records the stuck ranks before the test asserts, so a
    // lost rendezvous fails the cell with its gate entries instead of
    // parking the runner on a client read or a rank join.
    let deadline = Duration::from_secs(config.replay_timeout_secs.max(1));
    let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
    let watchdog_world = Arc::clone(&world);
    let watchdog_logs = live_launch_logs.clone();
    let watchdog_exchanges = Arc::clone(&exchanges);
    let watchdog_stop = Arc::clone(&stop);
    let watchdog = std::thread::spawn(move || match done_rx.recv_timeout(deadline) {
        Ok(()) | Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => None,
        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
            let stuck = stuck_snapshot(&watchdog_logs, &watchdog_world, &watchdog_exchanges);
            watchdog_stop.store(true, Ordering::SeqCst);
            watchdog_world.abort(
                0,
                format!("SIM4 replay exceeded its {deadline:?} deadline: {stuck}"),
            );
            Some(stuck)
        }
    });
    // Replay the sessions: one thread each, exactly like the trace client,
    // or a bounded worker pool when the arm runs fewer clients than the
    // trace's items (the restore arm's 58 pairs on 8 workers).
    let mut drivers = Vec::new();
    let total = sessions.len();
    if let Some(recorded) = config.recorded.as_ref().map(Arc::clone) {
        // The recorded front-load cell: every lane is one exact request
        // body, released together so the world front forms one cohort.
        let barrier = Arc::new(std::sync::Barrier::new(recorded.len() + 1));
        for request in recorded.iter().cloned() {
            let answers = Arc::clone(&load_answers);
            let barrier = Arc::clone(&barrier);
            let timeout = config.read_timeout_secs.max(1);
            drivers.push(std::thread::spawn(move || {
                barrier.wait();
                let started = Instant::now();
                let answer = match http_probe(
                    front_port,
                    &request.path,
                    &request.headers,
                    &request.body,
                    timeout,
                ) {
                    Ok(answer) => LoadAnswer {
                        lane: request.lane,
                        status: answer.status,
                        raw: answer.raw.into_bytes(),
                        elapsed_us: u64::try_from(started.elapsed().as_micros())
                            .unwrap_or(u64::MAX),
                    },
                    Err(error) => LoadAnswer {
                        lane: request.lane,
                        status: 0,
                        raw: format!("{error:#}").into_bytes(),
                        elapsed_us: u64::try_from(started.elapsed().as_micros())
                            .unwrap_or(u64::MAX),
                    },
                };
                answers.lock().expect("sim4 load answers").push(answer);
            }));
        }
        barrier.wait();
    } else if config.client_threads > 0 && config.client_threads < total {
        let queue = Arc::new(Mutex::new(
            sessions
                .iter()
                .cloned()
                .enumerate()
                .collect::<std::collections::VecDeque<_>>(),
        ));
        for _ in 0..config.client_threads {
            let config = config.clone();
            let exchanges = Arc::clone(&exchanges);
            let stop = Arc::clone(&stop);
            let queue = Arc::clone(&queue);
            let launch_logs = live_launch_logs.clone();
            let drop_launch_lens = Arc::clone(&drop_launch_lens);
            drivers.push(std::thread::spawn(move || loop {
                let next = queue.lock().expect("sim4 session queue").pop_front();
                let Some((index, session)) = next else {
                    break;
                };
                let hang = is_hang_up(index, total, config.hang_ups).then_some(1usize);
                drive_session(
                    &config,
                    &session,
                    front_port,
                    Arc::clone(&exchanges),
                    Arc::clone(&stop),
                    hang,
                    launch_logs.clone(),
                    Arc::clone(&drop_launch_lens),
                );
            }));
        }
    } else {
        for (index, session) in sessions.iter().enumerate() {
            let config = config.clone();
            let exchanges = Arc::clone(&exchanges);
            let stop = Arc::clone(&stop);
            let session = session.clone();
            let launch_logs = live_launch_logs.clone();
            let drop_launch_lens = Arc::clone(&drop_launch_lens);
            let hang = is_hang_up(index, sessions.len(), config.hang_ups).then_some(1usize);
            drivers.push(std::thread::spawn(move || {
                drive_session(
                    &config,
                    &session,
                    front_port,
                    exchanges,
                    stop,
                    hang,
                    launch_logs,
                    drop_launch_lens,
                );
            }));
        }
    }
    let injector = (config.untagged_rows > 0).then(|| {
        let rows = config.untagged_rows;
        std::thread::spawn(move || inject_untagged(ready_ports, rows))
    });
    for driver in drivers {
        let _ = driver.join();
    }
    // The injector's statuses are part of the outcome. Join it before the
    // teardown so the #464 assertion cannot race a detached thread.
    let untagged_statuses = injector
        .map(|thread| thread.join().expect("direct injector"))
        .unwrap_or_default();
    // The last HTTP response can precede leave_wave on another rank.
    // Final-state probes need that wave to retire before teardown aborts
    // the world. Keep the watchdog armed while the ranks finish.
    let failed_boot =
        crate::serve::self_test::failed_error(world.self_test().map(Arc::as_ref)).is_some();
    if config.rank_finish.is_some() || config.drop_after_tokens.is_some() || failed_boot {
        // A drop test needs the complete launch log through retirement.
        // Failed boots leave dispatch themselves, with the typed refusal.
        if !failed_boot {
            stop.store(true, Ordering::SeqCst);
        }
        for thread in rank_threads.drain(..) {
            thread.join().expect("sim4 final-state rank panicked");
        }
    }
    // The window is over: stop the watchdog before the abort and teardown.
    let _ = done_tx.send(());
    let mut stuck = watchdog.join().unwrap_or(None);
    // A fuzz injection that leaves client exchanges unanswered is a hang
    // even when the world never aborted: snapshot the ranks at the moment
    // the clients give up, so the cell fails with where each rank sat
    // rather than only with `status none`.
    let mut abort_reason = world.abort_reason();
    if stuck.is_none() && abort_reason.is_none() && config.perturbation.is_some() {
        let unanswered = exchanges
            .lock()
            .map(|exchanges| {
                exchanges
                    .iter()
                    .any(|exchange| matches!(exchange.status, None | Some(0)))
            })
            .unwrap_or(false);
        if unanswered {
            let snapshot = stuck_snapshot(&live_launch_logs, &world, &exchanges);
            world.abort(
                0,
                format!("SIM4 replay left client exchanges unanswered: {snapshot}"),
            );
            abort_reason = world.abort_reason();
            stuck = Some(snapshot);
        }
    }
    // The window is over: take the world's state before tearing it down.
    stop.store(true, Ordering::SeqCst);
    world.abort(0, "sim4 replay finished");
    let _ = front.join();
    for thread in rank_threads {
        let _ = thread.join();
    }
    probe_result.transpose()?;
    let launches = live_launch_logs
        .iter()
        .map(|log| log.lock().expect("sim4 rank launches").clone())
        .collect();
    let exchanges = exchanges.lock().expect("sim4 exchanges").clone();
    let stats = stats.lock().expect("sim4 stats").clone();
    let prefills = std::mem::take(&mut *prefill_logs.lock().expect("sim4 prefill logs"));
    let drop_launch_lens = drop_launch_lens
        .lock()
        .expect("sim4 drop launch lens")
        .clone();
    let sum = |field: fn(&RankStats) -> u64| stats.iter().map(field).sum();
    Ok(SimOutcome {
        launches,
        drop_launch_lens,
        exchanges,
        load_answers: load_answers
            .lock()
            .map(|answers| answers.clone())
            .unwrap_or_default(),
        prefills,
        untagged: untagged_statuses,
        probes,
        abort_reason,
        stuck,
        injected: perturbed.load(Ordering::SeqCst),
        hits: sum(|s| s.hits),
        misses: sum(|s| s.misses),
        restores: sum(|s| s.restores),
        extensions: sum(|s| s.extensions),
        wall: started.elapsed(),
        rank_failures: rank_failures
            .lock()
            .map(|failures| failures.clone())
            .unwrap_or_default(),
    })
}

/// The assertions every replay makes.
pub(crate) fn assert_replay(outcome: &SimOutcome) {
    assert_replay_allowing(outcome, 0);
}

/// The same assertions, but `allowed_failures` non-200 answers are the
/// replay's own injected refusals/hang-ups rather than a plan or gate
/// failure. The world must still stay up and every rank must still execute
/// the same launch stream.
pub(crate) fn assert_replay_allowing(outcome: &SimOutcome, allowed_failures: usize) {
    assert!(
        outcome.abort_reason.is_none(),
        "the world aborted: {:?}",
        outcome.abort_reason
    );
    let first = outcome.launches.first().expect("rank 0");
    assert!(!first.is_empty(), "rank 0 executed no gated entry");
    for (rank, launches) in outcome.launches.iter().enumerate() {
        assert_eq!(
            launches, first,
            "rank {rank} executed a different ordered launch sequence"
        );
    }
    let mut failures = Vec::new();
    for exchange in &outcome.exchanges {
        match exchange.status {
            None => failures.push(format!(
                "session {} turn {} -> unanswered",
                exchange.session, exchange.turn
            )),
            Some(200) => {}
            other => failures.push(format!(
                "session {} turn {} -> {other:?}",
                exchange.session, exchange.turn
            )),
        }
    }
    assert!(
        failures.len() <= allowed_failures,
        "requests were not answered ({} > allowed {allowed_failures}): {failures:?}",
        failures.len()
    );
    assert!(
        outcome.exchanges.iter().any(|e| e.status == Some(200)),
        "the replay answered nothing"
    );
    let body_bytes: usize = outcome.exchanges.iter().map(|e| e.body_len).sum();
    let measured_span = outcome
        .exchanges
        .iter()
        .map(|e| e.at)
        .fold(0.0_f64, f64::max);
    eprintln!(
        "[ sim4 ] exchanges {} ok {} gated entries {} hits {} misses {} refused restores {} \
         extensions {} body_bytes {body_bytes} measured_span {measured_span:.1}s wall {:?}\n\
         [ sim4 ] session 0 turns: {:?}",
        outcome.exchanges.len(),
        outcome
            .exchanges
            .iter()
            .filter(|exchange| exchange.status == Some(200))
            .count(),
        outcome.launches[0].len(),
        outcome.hits,
        outcome.misses,
        outcome.restores,
        outcome.extensions,
        outcome.wall,
        outcome
            .exchanges
            .iter()
            .filter(|e| e.session == 0)
            .map(|e| (e.turn, e.prompt_tokens, e.cached_tokens))
            .collect::<Vec<_>>()
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_delay_clamps_launches_above_decode_width_max_to_decode_ms_max() {
        let config = SimConfig {
            speed: 1,
            decode_ms_min: 6,
            decode_ms_max: 23,
            decode_width_max: 8,
            ..SimConfig::default()
        };
        let delay = decode_delay(&config, 0);
        assert_eq!(delay(1), Duration::from_millis(8));
        assert_eq!(delay(8), Duration::from_millis(23));
        assert_eq!(delay(9), Duration::from_millis(23));
        assert_eq!(delay(64), Duration::from_millis(23));
    }

    #[test]
    fn synthetic_trace_survives_a_window_shorter_than_five_seconds() {
        let config = SimConfig {
            sessions: 2,
            window_secs: 0,
            turns: 2,
            first_prompt: 128,
            final_prompt: 256,
            output_tokens: 4,
            ..SimConfig::default()
        };
        let trace = synthetic_trace(&config);
        assert_eq!(trace.len(), 2, "sessions at t=0 fit a zero-second window");
        assert!(trace.iter().all(|session| session.turns.len() == 1));
        for window_secs in 1..5 {
            let config = SimConfig {
                window_secs,
                ..config.clone()
            };
            let span = window_secs.saturating_sub(5).max(1) as f64;
            let trace = synthetic_trace(&config);
            assert!(
                trace
                    .iter()
                    .flat_map(|session| &session.turns)
                    .all(|turn| turn.at < span),
                "window {window_secs} scheduled a turn at or after its span {span}"
            );
        }
    }

    #[test]
    fn hang_up_selection_picks_exactly_the_configured_number() {
        for total in 0..=32 {
            for hang_ups in 0..=total + 3 {
                let selected = (0..total)
                    .filter(|&index| is_hang_up(index, total, hang_ups))
                    .count();
                assert_eq!(
                    selected,
                    hang_ups.min(total),
                    "total={total} hang_ups={hang_ups}"
                );
            }
        }
        let default_schedule: Vec<usize> = (0..21)
            .filter(|&index| is_hang_up(index, 21, 4))
            .collect();
        assert_eq!(default_schedule, vec![0, 6, 11, 16]);
    }
}
