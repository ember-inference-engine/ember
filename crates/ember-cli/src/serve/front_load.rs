//! CPU front-load cell: real recorded agent sessions through the production
//! front and protocol path, with the device stubbed at measured round times.
//!
//! This is the ticket's "front at 32" harness. It reuses SIM4's four real
//! [`crate::serve::Serving`] ranks, one real step board, one real launch gate
//! and the production world front. What changes is the workload: instead of
//! synthetic sessions it sends the recorded first turn of 32 sessions from
//! `tools/agent-replay/traces/`, half on `/v1/chat/completions` and half on
//! `/v1/messages`, and the decode stub sleeps for the round time the scoreboard
//! receipts measured at that width instead of a linear 6-23 ms guess.
//!
//! The host split comes from [`crate::serve::host_trace`]:
//!
//! * `admit_us`/`stage_us`/`prepare_us` once per wave (render, tokenize, prefix
//!   admission, staging, first plan);
//! * `gate_us`/`read_us`/`commit_us` per decode round, with `publication_us`
//!   (visible decode + frame render) and `sink_us` (writer handoff) as its
//!   subsets;
//! * `host_us` excludes `sync_us`, which is the injected device wait.
//!
//! Run it with `tools/front-load`. It is ignored by default: four boots and
//! 32 streaming lanes are a receipt, not a CI gate.

use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use super::sim4::sim::{LoadAnswer, RecordedRequest, SimConfig};
use super::{host_trace, RoundSample, TurnSample};

/// Output cap per recorded turn. The traces' own budgets are 60-600 tokens;
/// the front cell holds every lane at the same short answer so the round count
/// is the same at every width and the run stays CPU-bounded.
const OUTPUT_CAP: u64 = 16;

/// The measured dense round times from the 18 Nov scoreboard (`david/ember#603`
/// c33757): aggregate output tokens/s divided by the lane count. These are the
/// receipt's own C1/C4/C8/C16/C32 cells, not a fit.
///
/// The scoreboard round already contained its host's share. Installing it as
/// the injected device wait and then adding this cell's measured host reports
/// `host_share_pct` as a lower bound: the true share is `host / scoreboard`,
/// the printed one is `host / (scoreboard + host)`. The round time and the
/// per-lane host are unaffected.
const SCOREBOARD_ROUND_US: [(usize, u64); 5] = [
    (1, 4_766),   // 209.8 tok/s
    (4, 9_998),   // 400.1 tok/s
    (8, 13_736),  // 582.4 tok/s
    (16, 20_723), // 772.1 tok/s
    (32, 32_868), // 973.6 tok/s
];

#[derive(Default)]
struct RoundSampleTotals {
    host_us: u64,
    host_us_p95: u64,
    host_share_pct: f64,
    host_per_lane_us: f64,
    plan_us: u64,
    stage_us: u64,
    build_us: u64,
    gate_us: u64,
    read_us: u64,
    commit_us: u64,
    publication_us: u64,
    sink_us: u64,
    sync_us: u64,
    total_us: u64,
    /// Whole-process CPU per logical round over the steady full-width window:
    /// every rank, both fronts and every writer thread.
    cpu_us_per_round: u64,
    cpu_us_per_lane_round: u64,
}

#[derive(Default)]
struct TurnSampleTotals {
    /// The median cohort width the admission band was measured over. The
    /// front can form more than one cohort for one cell, so the band is
    /// reported per lane and the widths are listed beside it.
    lanes: u64,
    admit_us_per_lane: u64,
    stage_us_per_lane: u64,
    prepare_us_per_lane: u64,
    decode_us_per_lane: u64,
}

/// One measured cell of the load ladder.
struct Cell {
    lanes: usize,
    rounds: usize,
    turns: usize,
    answers: usize,
    widths: Vec<usize>,
    turn_widths: Vec<usize>,
    round: RoundSampleTotals,
    turn: TurnSampleTotals,
}

/// The largest number of full-width rounds any one rank recorded. Four equal
/// ranks would make this `rounds.len() / 4`; taking the maximum keeps a rank
/// that missed a round from inflating the per-round CPU and hides no count.
fn logical_rounds<T>(samples: &[T], rank: impl Fn(&T) -> usize) -> usize {
    let mut per_rank = std::collections::BTreeMap::new();
    for sample in samples {
        *per_rank.entry(rank(sample)).or_insert(0usize) += 1;
    }
    per_rank.values().copied().max().unwrap_or(0)
}

fn scoreboard_round_us(width: usize) -> u64 {
    if let Some((_, us)) = SCOREBOARD_ROUND_US
        .iter()
        .find(|(lanes, _)| *lanes == width)
    {
        return *us;
    }
    // Linear between the two measured neighbours. The launch ladder uses
    // 1/2/4/8/16/32 only; the interpolation is for a package whose graph set
    // names an intermediate width.
    let lower = SCOREBOARD_ROUND_US
        .iter()
        .copied()
        .take_while(|(lanes, _)| *lanes < width)
        .last()
        .unwrap_or(SCOREBOARD_ROUND_US[0]);
    let upper = SCOREBOARD_ROUND_US
        .iter()
        .copied()
        .find(|(lanes, _)| *lanes > width)
        .unwrap_or(SCOREBOARD_ROUND_US[SCOREBOARD_ROUND_US.len() - 1]);
    let span = upper.0 - lower.0;
    if span == 0 {
        return lower.1;
    }
    lower.1 + (upper.1 - lower.1) * (width - lower.0) as u64 / span as u64
}

fn measured_round_table() -> Vec<u64> {
    (1..=32).map(scoreboard_round_us).collect()
}

fn traces_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/agent-replay/traces")
}

/// One trace's first turn plus the trace-wide request controls.
struct TraceTurn {
    request: serde_json::Value,
    messages: serde_json::Value,
    max_tokens: u64,
}

fn load_first_turns(limit: usize) -> anyhow::Result<Vec<TraceTurn>> {
    let index_path = traces_dir().join("index.json");
    let index: serde_json::Value = serde_json::from_slice(&std::fs::read(&index_path)?)?;
    let mut entries: Vec<serde_json::Value> = index
        .get("traces")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| anyhow::anyhow!("{} has no traces array", index_path.display()))?
        .clone();
    // Real recorded sessions first, then the omp recordings; the real pool is
    // 26 traces and C32 needs 32 distinct sessions, so six omp sessions fill
    // the last lanes. The order is stable across arms.
    entries.sort_by_key(|entry| {
        let set = entry
            .get("set")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("");
        (
            set != "real",
            entry["file"].as_str().unwrap_or("").to_string(),
        )
    });
    let mut turns = Vec::new();
    for entry in entries {
        if turns.len() >= limit {
            break;
        }
        let file = entry
            .get("file")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| anyhow::anyhow!("trace entry has no file"))?;
        let path = traces_dir().join(file);
        let compressed = std::fs::read(&path)?;
        let mut decoder = flate2::read::GzDecoder::new(compressed.as_slice());
        let mut text = String::new();
        decoder.read_to_string(&mut text)?;
        let trace: serde_json::Value = serde_json::from_str(&text)?;
        let request = trace
            .get("request")
            .cloned()
            .unwrap_or_else(|| serde_json::json!({}));
        let first = trace
            .get("turns")
            .and_then(serde_json::Value::as_array)
            .and_then(|turns| turns.first())
            .ok_or_else(|| anyhow::anyhow!("{} has no first turn", path.display()))?;
        let messages = first
            .get("messages")
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("{} first turn has no messages", path.display()))?;
        let max_tokens = first
            .get("max_tokens")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(OUTPUT_CAP)
            .clamp(1, OUTPUT_CAP);
        turns.push(TraceTurn {
            request,
            messages,
            max_tokens,
        });
    }
    Ok(turns)
}

fn content_text(content: &serde_json::Value) -> String {
    match content {
        serde_json::Value::String(text) => text.clone(),
        serde_json::Value::Array(parts) => parts
            .iter()
            .filter_map(|part| {
                (part.get("type").and_then(serde_json::Value::as_str) == Some("text"))
                    .then(|| part.get("text").and_then(serde_json::Value::as_str))
                    .flatten()
            })
            .collect::<Vec<_>>()
            .join("\n"),
        serde_json::Value::Null => String::new(),
        other => other.to_string(),
    }
}

fn openai_body(turn: &TraceTurn) -> Vec<u8> {
    let mut body = turn.request.clone();
    let map = body
        .as_object_mut()
        .expect("a trace request is a JSON object");
    // The recorder kept omp's two leading system rows (the RFC preamble and
    // the workstation block). The tool-capable Qwen template admits one system
    // row, so the two recorded rows are joined in order; every other row is
    // byte-for-byte the recorded message.
    let mut systems = Vec::new();
    let mut rest = Vec::new();
    for message in turn.messages.as_array().cloned().unwrap_or_default() {
        if message.get("role").and_then(serde_json::Value::as_str) == Some("system") {
            systems.push(content_text(
                message.get("content").unwrap_or(&serde_json::Value::Null),
            ));
        } else {
            rest.push(message);
        }
    }
    let mut messages = Vec::with_capacity(rest.len() + 1);
    if !systems.is_empty() {
        messages.push(serde_json::json!({
            "role": "system",
            "content": systems.join("\n\n"),
        }));
    }
    messages.extend(rest);
    map.insert("messages".to_string(), serde_json::json!(messages));
    map.insert("max_tokens".to_string(), serde_json::json!(turn.max_tokens));
    map.insert("stream".to_string(), serde_json::json!(true));
    // Three recorder sessions carry `tools: []` (a subagent with no tool
    // surface). The protocol refuses an empty declaration; an absent one is
    // the same recorded conversation without a no-op control.
    if map
        .get("tools")
        .and_then(serde_json::Value::as_array)
        .is_some_and(Vec::is_empty)
    {
        map.remove("tools");
        map.remove("tool_choice");
    }
    serde_json::to_vec(&body).expect("openai body")
}

fn anthropic_body(turn: &TraceTurn) -> Vec<u8> {
    let messages = turn.messages.as_array().cloned().unwrap_or_default();
    let mut system = Vec::new();
    let mut chat = Vec::new();
    for message in messages {
        let role = message
            .get("role")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("user");
        let text = content_text(message.get("content").unwrap_or(&serde_json::Value::Null));
        if role == "system" {
            system.push(text);
        } else {
            chat.push(serde_json::json!({
                "role": if role == "assistant" { "assistant" } else { "user" },
                "content": text,
            }));
        }
    }
    // The Messages route does not execute tool calls; a `tools` declaration
    // is the typed 400 `tools are not supported`. The recorded conversation
    // is still the exact recorded system/user turn. OpenAI lanes keep the
    // declarations and exercise the native tool grammar.
    let mut body = serde_json::json!({
        "model": "replay-model",
        "messages": chat,
        "max_tokens": turn.max_tokens,
        "stream": true,
    });
    let map = body.as_object_mut().expect("object");
    if !system.is_empty() {
        map.insert("system".to_string(), serde_json::json!(system.join("\n\n")));
    }
    serde_json::to_vec(&body).expect("anthropic body")
}

fn recorded_requests(lanes: usize) -> anyhow::Result<Vec<RecordedRequest>> {
    let turns = load_first_turns(lanes)?;
    anyhow::ensure!(
        turns.len() >= lanes,
        "the trace pool has {} sessions, the cell needs {lanes}",
        turns.len()
    );
    let mut requests = Vec::with_capacity(lanes);
    for (lane, turn) in turns.into_iter().enumerate() {
        // Alternate the two public routes so each width exercises both the
        // OpenAI chat writer and the Anthropic Messages lifecycle.
        let anthropic = lane % 2 == 1;
        let (path, headers, body) = if anthropic {
            (
                "/v1/messages",
                "Content-Type: application/json\r\nanthropic-version: 2023-06-01\r\n",
                anthropic_body(&turn),
            )
        } else {
            (
                "/v1/chat/completions",
                "Content-Type: application/json\r\n",
                openai_body(&turn),
            )
        };
        requests.push(RecordedRequest {
            lane,
            path: path.to_string(),
            headers: headers.to_string(),
            body,
        });
    }
    Ok(requests)
}

fn percentile(values: &[u64], p: f64) -> u64 {
    if values.is_empty() {
        return 0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_unstable();
    let at = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[at.min(sorted.len() - 1)]
}

fn mean(values: &[u64]) -> u64 {
    if values.is_empty() {
        return 0;
    }
    values.iter().sum::<u64>() / values.len() as u64
}

fn round_totals(rounds: &[RoundSample]) -> RoundSampleTotals {
    let field =
        |get: fn(&RoundSample) -> u64| percentile(&rounds.iter().map(get).collect::<Vec<_>>(), 0.5);
    let host = rounds.iter().map(RoundSample::host_us).collect::<Vec<_>>();
    let host_per_lane: Vec<u64> = rounds
        .iter()
        .map(|sample| sample.host_per_lane_us().round() as u64)
        .collect();
    let mut cpus = rounds
        .iter()
        .map(|sample| sample.cpu_us)
        .collect::<Vec<_>>();
    cpus.sort_unstable();
    let cpu_span = cpus
        .last()
        .copied()
        .unwrap_or(0)
        .saturating_sub(cpus.first().copied().unwrap_or(0));
    let logical_rounds = logical_rounds(rounds, |sample| sample.rank).max(1);
    let cpu_us_per_round = cpu_span / logical_rounds.max(2) as u64;
    RoundSampleTotals {
        host_us: percentile(&host, 0.5),
        host_us_p95: percentile(&host, 0.95),
        host_share_pct: 100.0 * host.iter().sum::<u64>() as f64
            / rounds.iter().map(RoundSample::total_us).sum::<u64>().max(1) as f64,
        host_per_lane_us: percentile(&host_per_lane, 0.5) as f64,
        plan_us: field(|sample| sample.plan_us),
        stage_us: field(|sample| sample.stage_us),
        build_us: field(|sample| sample.build_us),
        gate_us: field(|sample| sample.gate_us),
        read_us: field(|sample| sample.read_us),
        commit_us: field(|sample| sample.commit_us),
        publication_us: field(|sample| sample.publication_us),
        sink_us: field(|sample| sample.sink_us),
        sync_us: field(|sample| sample.sync_us),
        total_us: field(RoundSample::total_us),
        cpu_us_per_round,
        cpu_us_per_lane_round: cpu_us_per_round
            / rounds.first().map_or(1, |s| s.lanes.max(1)) as u64,
    }
}

fn turn_totals(turns: &[TurnSample]) -> TurnSampleTotals {
    let per_lane = |get: fn(&TurnSample) -> u64| {
        mean(
            &turns
                .iter()
                .map(|turn| get(turn) / turn.lanes.max(1) as u64)
                .collect::<Vec<_>>(),
        )
    };
    let widths: Vec<u64> = turns.iter().map(|turn| turn.lanes as u64).collect();
    TurnSampleTotals {
        lanes: percentile(&widths, 0.5),
        admit_us_per_lane: per_lane(|turn| turn.admit_us),
        stage_us_per_lane: per_lane(|turn| turn.stage_us),
        prepare_us_per_lane: per_lane(|turn| turn.prepare_us),
        decode_us_per_lane: per_lane(|turn| turn.decode_us),
    }
}

fn assert_answers(answers: &[LoadAnswer], lanes: usize) {
    assert_eq!(
        answers.len(),
        lanes,
        "every recorded lane must answer: {} of {lanes}",
        answers.len()
    );
    for answer in answers {
        assert_eq!(
            answer.status,
            200,
            "lane {} answered {}: {}",
            answer.lane,
            answer.status,
            String::from_utf8_lossy(&answer.raw)
                .chars()
                .take(600)
                .collect::<String>()
        );
        assert!(
            !answer.raw.is_empty() && answer.raw.windows(2).any(|window| window == b"\n\n"),
            "lane {} wrote no framed stream",
            answer.lane
        );
    }
}

fn dump_answers(lanes: usize, answers: &[LoadAnswer]) -> anyhow::Result<()> {
    let Some(dir) = std::env::var_os("FRONT_LOAD_DUMP").map(PathBuf::from) else {
        return Ok(());
    };
    std::fs::create_dir_all(&dir)?;
    let answers: Vec<serde_json::Value> = answers
        .iter()
        .map(|answer| {
            serde_json::json!({
                "lane": answer.lane,
                "status": answer.status,
                "elapsed_us": answer.elapsed_us,
                "raw": String::from_utf8_lossy(&answer.raw),
            })
        })
        .collect();
    let path = dir.join(format!("lanes-{lanes}.json"));
    std::fs::write(path, serde_json::to_vec_pretty(&answers)?)?;
    Ok(())
}

fn run_cell(lanes: usize) -> anyhow::Result<Cell> {
    let requests = recorded_requests(lanes)?;
    let config = SimConfig {
        sessions: 0,
        turns: 0,
        speed: 1,
        prefill_ms: 0,
        decode_us_by_width: Some(Arc::new(measured_round_table())),
        recorded: Some(Arc::new(requests)),
        native_tools: true,
        initial_cohort: lanes,
        max_batch: 32,
        max_queue: 64,
        context_tokens: 524_288,
        page_tokens: 16,
        snapshots: 40,
        read_timeout_secs: 120,
        gate_timeout_ms: 60_000,
        replay_timeout_secs: 240,
        continuous: true,
        skew_ms: 0,
        hang_ups: 0,
        refusals: 0,
        untagged_rows: 0,
        ..SimConfig::default()
    };
    host_trace::start_capture();
    let outcome = super::sim4::sim::run_replay(&config, &[])?;
    let (rounds, turns) = host_trace::take_capture();
    // A lane set that finishes early is re-launched at a narrower width, and
    // the world may split a cohort. The ladder row is the full-width round:
    // filter to the cell's own lane count so a 32-lane row is not the p50 of
    // its own retirement rounds at width 2.
    let full_rounds: Vec<RoundSample> = rounds
        .iter()
        .filter(|sample| sample.lanes == lanes)
        .cloned()
        .collect();
    let mut widths: Vec<usize> = rounds.iter().map(|sample| sample.lanes).collect();
    widths.sort_unstable();
    widths.dedup();
    let mut turn_widths: Vec<usize> = turns.iter().map(|sample| sample.lanes).collect();
    turn_widths.sort_unstable();
    turn_widths.dedup();
    assert!(
        outcome.abort_reason.is_none(),
        "the world aborted: {:?}",
        outcome.abort_reason
    );
    assert_answers(&outcome.load_answers, lanes);
    dump_answers(lanes, &outcome.load_answers)?;
    assert!(!rounds.is_empty(), "the cell recorded no decode round");
    assert!(
        !turns.is_empty(),
        "the cell recorded no wave-admission band"
    );
    assert!(
        !full_rounds.is_empty(),
        "the cell recorded no full-width {lanes}-lane round (widths {widths:?})"
    );
    Ok(Cell {
        lanes,
        rounds: logical_rounds(&full_rounds, |sample| sample.rank),
        turns: logical_rounds(&turns, |sample| sample.rank),
        answers: outcome.load_answers.len(),
        widths,
        turn_widths,
        round: round_totals(&full_rounds),
        turn: turn_totals(&turns),
    })
}

#[test]
#[ignore = "front-load receipt: four boots, 32 recorded sessions, both routes"]
fn front_at_32() {
    let lanes: Vec<usize> = std::env::var("FRONT_LOAD_LANES")
        .ok()
        .map(|value| {
            value
                .split(',')
                .filter_map(|piece| piece.trim().parse().ok())
                .collect()
        })
        .filter(|lanes: &Vec<usize>| !lanes.is_empty())
        .unwrap_or_else(|| vec![4, 8, 16, 32]);
    let cells: Vec<Cell> = lanes
        .into_iter()
        .map(|lanes| run_cell(lanes).unwrap_or_else(|error| panic!("lanes {lanes}: {error:#}")))
        .collect();
    println!(
        "\n| lanes | rounds | turns | answers | admit/lane | stage/lane | prepare/lane | \
         gate/round | commit/round | publish/round | sink/round | host/round | host/lane | \
         cpu/round | cpu/lane | device/round |"
    );
    println!("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
    for cell in &cells {
        println!(
            "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {:.1} | {} | {} |",
            cell.lanes,
            cell.rounds,
            cell.turns,
            cell.answers,
            cell.turn.admit_us_per_lane,
            cell.turn.stage_us_per_lane,
            cell.turn.prepare_us_per_lane,
            cell.round.gate_us,
            cell.round.commit_us,
            cell.round.publication_us,
            cell.round.sink_us,
            cell.round.host_us,
            cell.round.host_per_lane_us,
            cell.round.cpu_us_per_round,
            cell.round.cpu_us_per_lane_round,
            cell.round.sync_us,
        );
    }
    println!();
    for cell in &cells {
        println!(
            "front-load {}",
            serde_json::json!({
                "lanes": cell.lanes,
                "rounds": cell.rounds,
                "turns": cell.turns,
                "answers": cell.answers,
                "widths": cell.widths,
                "turn_widths": cell.turn_widths,
                "turn_lanes": cell.turn.lanes,
                "admit_us_per_lane": cell.turn.admit_us_per_lane,
                "stage_us_per_lane": cell.turn.stage_us_per_lane,
                "prepare_us_per_lane": cell.turn.prepare_us_per_lane,
                "decode_us_per_lane": cell.turn.decode_us_per_lane,
                "gate_us": cell.round.gate_us,
                "read_us": cell.round.read_us,
                "commit_us": cell.round.commit_us,
                "publication_us": cell.round.publication_us,
                "sink_us": cell.round.sink_us,
                "host_us": cell.round.host_us,
                "host_per_lane_us": cell.round.host_per_lane_us,
                "sync_us": cell.round.sync_us,
                "total_us": cell.round.total_us,
                "host_us_p95": cell.round.host_us_p95,
                "cpu_us_per_round": cell.round.cpu_us_per_round,
                "cpu_us_per_lane_round": cell.round.cpu_us_per_lane_round,
                "host_share_pct": cell.round.host_share_pct,
                "build_us": cell.round.build_us,
                "plan_us": cell.round.plan_us,
                "stage_us": cell.round.stage_us,
                "read_us": cell.round.read_us,
            })
        );
    }
}

/// Run the kit's own CPU client once against the public world-front port.
fn spin_power_front_client(port: u16) -> anyhow::Result<()> {
    let out = std::env::var_os("SPIN_POWER_PROOF_OUT")
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join(format!("spin-power-{}", std::process::id())));
    let client = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tools/perf/profile/spin-power-cpu-client.sh");
    let url = format!("http://127.0.0.1:{port}");
    let status = std::process::Command::new("timeout")
        .args(["-k", "5", "170", "bash"])
        .arg(client)
        .env("URL", &url)
        .env("OUT", &out)
        .env("NO_PROXY", "127.0.0.1")
        .status()?;
    anyhow::ensure!(status.success(), "SPIN POWER client failed: {status}");
    println!("Production world front: {url}; receipts: {}", out.display());
    Ok(())
}

/// CPU proof: the window's shared request sequence through SIM4's real
/// four-rank world front and production rank fronts. The device launch is the
/// only scripted part; the client gets exactly the public front URL.
#[test]
#[ignore = "CPU proof: the SPIN POWER window's production requests through SIM4's world front"]
fn spin_power_window_front() {
    let config = SimConfig {
        prefill_ms: 0,
        decode_ms_min: 0,
        decode_ms_max: 0,
        context_tokens: 4_096,
        skew_ms: 0,
        hang_ups: 0,
        refusals: 0,
        probe_front: Some(spin_power_front_client),
        allow_ignore_eos: true,
        ..SimConfig::default()
    };
    let outcome = super::sim4::sim::run_replay(&config, &[]).expect("the CPU replay boots");
    assert!(outcome.abort_reason.is_none(), "{:?}", outcome.abort_reason);
}
