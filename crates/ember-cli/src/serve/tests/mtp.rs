use super::protocol::status_line;
use super::*;
#[rustfmt::skip]
mod cohort;
#[rustfmt::skip]
mod lifecycle;
#[rustfmt::skip]
mod spec_rounds;

/// Run one `#[ignore]` child of this test binary in its own process, with
/// SIGINT inherited as `SIG_IGN` and the production handler installed by
/// the child itself.
///
/// The scenarios need the process-global stop flag set by a *real*
/// signal, and a child keeps that from leaking into every later test. Each
/// child raises its own SIGINT at the point its scenario needs, so this
/// helper only collects the transcript and enforces the drain bound: a
/// child that never exits is a rank stuck in a device wait, which is the
/// failure these tests are for.
pub(crate) fn run_sigint_child(
    child_test: &str,
    env: &str,
    bound: std::time::Duration,
) -> (Vec<String>, std::process::ExitStatus) {
    use std::io::{BufRead, Read};
    use std::process::{Command, Stdio};

    let exe = std::env::current_exe().expect("the test binary path");
    let mut command = Command::new(exe);
    command
        .args(["--ignored", child_test, "--nocapture"])
        .env(env, "1")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    // SAFETY: `pre_exec` runs in the forked child before exec; the only
    // operation is `signal(2)`, which is async-signal-safe. It reproduces
    // the inherited SIG_IGN a background job of a non-interactive shell
    // receives, the launch condition.
    unsafe {
        use std::os::unix::process::CommandExt;
        command.pre_exec(|| {
            libc::signal(libc::SIGINT, libc::SIG_IGN);
            Ok(())
        });
    }
    let mut child = command.spawn().expect("spawn the sigint child");
    let stdout = child.stdout.take().expect("child stdout");
    let stderr = child.stderr.take().expect("child stderr");
    let (line_tx, line_rx) = std::sync::mpsc::channel::<String>();
    for stream in [
        Box::new(stdout) as Box<dyn Read + Send>,
        Box::new(stderr) as Box<dyn Read + Send>,
    ] {
        let line_tx = line_tx.clone();
        std::thread::spawn(move || {
            for line in std::io::BufReader::new(stream)
                .lines()
                .map_while(Result::ok)
            {
                if line_tx.send(line).is_err() {
                    return;
                }
            }
        });
    }
    // Both readers drop their clone at EOF; with this original gone, a
    // disconnected receiver is the proof that every line has been forwarded.
    drop(line_tx);
    let deadline = std::time::Instant::now() + bound;
    let status = loop {
        match child.try_wait().expect("try_wait") {
            Some(status) => break status,
            None if std::time::Instant::now() < deadline => {
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            None => {
                let _ = child.kill();
                let _ = child.wait();
                let mut lines = Vec::new();
                while let Ok(line) = line_rx.try_recv() {
                    lines.push(line);
                }
                panic!(
                    "the sigint child {child_test} did not exit within {bound:?}: a rank is \
                         still inside a wait the stop cannot wake; lines: {lines:#?}"
                );
            }
        }
    };
    let mut lines = Vec::new();
    collect_child_lines(child_test, line_rx, &mut lines);
    (lines, status)
}

// The child has exited. Require both readers to forward every line and
// drop their senders; a quiet pipe is not EOF.
fn collect_child_lines(
    child_test: &str,
    line_rx: std::sync::mpsc::Receiver<String>,
    lines: &mut Vec<String>,
) {
    let eof = std::time::Duration::from_secs(2);
    let closed = std::time::Instant::now() + eof;
    loop {
        let left = closed.saturating_duration_since(std::time::Instant::now());
        match line_rx.recv_timeout(left) {
            Ok(line) => lines.push(line),
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => panic!(
                "the sigint child {child_test} exited but its pipe readers did not reach \
                 EOF within {eof:?}; lines: {lines:#?}"
            ),
        }
    }
}

/// One child observation line, by key.
pub(crate) fn child_value<'a>(lines: &'a [String], key: &str) -> &'a str {
    lines
        .iter()
        .find_map(|line| line.strip_prefix(key))
        .map(str::trim)
        .unwrap_or_else(|| panic!("the child printed no {key:?}; lines: {lines:#?}"))
}

/// Print what a stop-abandoned launch left behind. The child half of the
/// two H1-fence regressions: `retired` is the retained launch count,
/// `staged` whether its host staging frame is still owned, `frozen` the
/// pool disposition and `before`/`after` the pool's free-page count.
pub(crate) fn print_stop_disposition(serving: &Serving, before: usize) {
    let pool = serving.kv_pool.as_ref().expect("the pooled boot");
    println!("RETAINED {}", serving.retired_launches.len());
    println!(
        "STAGED {}",
        serving
            .retired_launches
            .first()
            .is_some_and(|next| next.staged.is_some())
    );
    println!("FROZEN {}", pool.frozen());
    println!("POOL before={before} after={}", pool.free_pages());
}

pub(crate) fn wire_tokenizer() -> ember_core::Tokenizer {
    ember_core::Tokenizer::from_json(
            br#"{
              "version":"1.0",
              "added_tokens":[],
              "model":{"vocab":{"hi":1," there":2,"STOP":3,"hello":4,"world":5,"?":6},"merges":[],"byte_fallback":true},
              "normalizer":{"pattern":{"String":" "},"content":"\u2581"}
            }"#,
        )
        .expect("tokenizer fixture")
}

pub(crate) fn wire_resume(prefix_len: usize) -> crate::contract_stage::Resume {
    crate::contract_stage::Resume {
        prefix_len,
        prefix_slot: 0,
        snapshot_slot: 2,
        generation: 1,
        page_base: 0,
    }
}

pub(crate) fn mtp_seam_catalog() -> crate::mtp_serve::SpeculativeCatalog {
    seam_catalog().clone()
}

fn seam_catalog() -> &'static crate::mtp_serve::SpeculativeCatalog {
    static CATALOG: std::sync::LazyLock<crate::mtp_serve::SpeculativeCatalog> =
        std::sync::LazyLock::new(load_seam_catalog);
    &CATALOG
}

fn load_seam_catalog() -> crate::mtp_serve::SpeculativeCatalog {
    use crate::mtp_serve::{NamedSpecGraph, SpeculativeCatalog};
    use ember_core::mtp::SpecGraph;

    const NAMES: [&str; 19] = [
        "speculative4x4",
        "speculative8x2",
        "speculative16x1",
        "speculative2x6",
        "speculative4x3",
        "speculative2x5",
        "speculative2x4",
        "speculative4x2",
        "speculative8x1",
        "speculative1x6",
        "speculative2x3",
        "speculative1x5",
        "speculative1x4",
        "speculative2x2",
        "speculative4x1",
        "speculative1x3",
        "speculative1x2",
        "speculative2x1",
        "speculative1x1",
    ];
    let mut graphs: Vec<NamedSpecGraph> = NAMES
        .into_iter()
        .map(|name| NamedSpecGraph {
            name: name.to_string(),
            graph: SpecGraph::from_name(name).expect("a captured speculative name"),
            device_prefix: false,
            draft_bindings: true,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
        })
        .collect();
    graphs.sort_by_key(|named| (named.graph.batch, named.graph.width));
    SpeculativeCatalog::for_tests(graphs)
}

pub(crate) fn mtp_seam_policy(
    catalog: &crate::mtp_serve::SpeculativeCatalog,
) -> crate::mtp_serve::VerificationPolicy {
    crate::mtp_serve::VerificationPolicy {
        draft_tokens: catalog.max_drafts(),
        adaptive: false,
        max_verification_tokens: 0,
        alpha: 1.0,
    }
}

pub(crate) fn mtp_seam_lane(
    generation: i64,
    prompt: usize,
    first: u32,
    budget: usize,
    context: usize,
) -> (crate::mtp_serve::ServingLane, ember_core::mtp::DeviceLane) {
    mtp_seam_lane_with_eos(
        generation,
        prompt,
        first,
        budget,
        context,
        EosPolicy::default(),
    )
}

pub(crate) fn mtp_seam_lane_with_eos(
    generation: i64,
    prompt: usize,
    first: u32,
    budget: usize,
    context: usize,
    eos: EosPolicy,
) -> (crate::mtp_serve::ServingLane, ember_core::mtp::DeviceLane) {
    let record = ember_core::mtp::Record {
        generation,
        sequence: 5,
        consumed: prompt as i64,
        generated: 1,
        sampled: first as i64,
        status: 1,
        error: 0,
        emitted: 1,
        offered: 0,
        accepted: 0,
        copy_mask: 0,
        draft_cursor: prompt as i64 - 1,
        width: 1,
        tokens: ember_core::mtp::padded_tokens(
            ember_core::mtp::ABI4_RECORD_TOKENS,
            &[first as i64],
        ),
    };
    let lane = crate::mtp_serve::ServingLane::from_admission_record(
        &record,
        generation,
        prompt,
        first,
        budget,
        context,
        vec![248044],
        eos,
        248320,
        false,
        false,
    )
    .expect("a valid admission");
    let device = ember_core::mtp::DeviceLane::new(generation, 5, prompt, first, &lane.limits);
    (lane, device)
}

/// A live lane carrying an installed sidecar after `rounds` committed
/// speculative rounds.
///
/// The rounds run the production `ServingLane::commit` and
/// `apply_mtp_outcome`, so `steps` counts rounds, `out` is the sidecar's
/// text and `generated` is its device counter. The returned device is at
/// the same position, so a regression that re-promotes the lane can run
/// another round from the stale sidecar.
pub(crate) fn mtp_advanced_live(
    prompt: usize,
    first: u32,
    budget: usize,
    rounds: &[(Vec<u32>, usize, u32)],
) -> (
    Live,
    ember_core::mtp::DeviceLane,
    crate::mtp_serve::RoundPlan,
) {
    let catalog = seam_catalog();
    let (host, mut device) = mtp_seam_lane(7, prompt, first, budget, 512);
    let plan = catalog
        .plan(std::slice::from_ref(&host), catalog.max_width())
        .expect("the measured catalog plans one lane");
    let limits = host.limits.clone();
    let mut live = test_live(pair().0);
    live.ids = vec![1; prompt];
    live.budget = budget as u32;
    live.out = host.lane.text.clone();
    live.pending = host.lane.pending.map(i64::from).unwrap_or(-1);
    live.generated = host.lane.generated;
    live.steps = 0;
    live.streaming = false;
    live.mtp = Some(host);
    live.state_arm = StateArm::Speculative;
    let tokenizer = wire_tokenizer();
    let mut metrics = Metrics::default();
    for (step, (drafts, accepted, sample)) in rounds.iter().enumerate() {
        let graph = plan.named.graph;
        let record = device.round(&graph, &limits, drafts, *accepted, *sample);
        let outcome = live
            .mtp
            .as_mut()
            .expect("the fixture installs a sidecar")
            .commit(&graph, graph.width, &record, i64::from(*sample))
            .expect("the round commits");
        apply_mtp_outcome(
            &mut live,
            &outcome,
            &tokenizer,
            &mut metrics,
            step as i64,
            &plan.named.name,
        )
        .expect("the committed round publishes");
    }
    (live, device, plan)
}

pub(crate) fn mtp_seam_record_table(
    layout: ember_core::completion::RecordLayout,
    rows: &[(usize, usize, ember_core::mtp::Record)],
) -> Vec<u8> {
    let mut table = vec![0u8; layout.table_bytes()];
    for (frame, slot, record) in rows {
        let offset = layout
            .row_offset(*frame, *slot)
            .expect("test slot is inside the table");
        let mut words = [0i64; 24];
        words[0] = record.generation;
        words[1] = record.sequence;
        words[2] = record.consumed;
        words[3] = record.generated;
        words[4] = record.sampled;
        words[5] = record.status;
        words[6] = record.error;
        words[8] = record.emitted as i64;
        words[9] = record.offered as i64;
        words[10] = record.accepted as i64;
        words[11] = record.copy_mask as i64;
        words[12] = -1;
        words[13] = record.draft_cursor;
        words[15] = record.width as i64;
        words[16..24].fill(-1);
        let copy_len = record.tokens.len().min(8);
        words[16..16 + copy_len].copy_from_slice(&record.tokens[..copy_len]);
        for (index, word) in words.iter().enumerate() {
            let start = offset + index * 8;
            table[start..start + 8].copy_from_slice(&word.to_le_bytes());
        }
    }
    table
}

pub(crate) fn host_b_lane_text(lane: &crate::mtp_serve::ServingLane) -> Vec<u32> {
    lane.lane.text.clone()
}

/// A tiny two-role catalog for the MTP Engram staging rules: one table with
/// the V4.1 head count, two-value primes and RAM row planes.
pub(crate) fn engram_staging_fixture() -> (
    ember_core::engram::EngramCatalog,
    Vec<ember_core::engram::RowSource>,
) {
    use ember_core::engram::{
        Encoding, EngramCatalog, EngramTable, HashGeometry, HashMethod, PlaneRef, RowSource,
        SelectedSpan,
    };
    let rows = 96u64;
    let weights: Vec<u8> = (0..rows)
        .flat_map(|row| std::iter::repeat_n((row % 251) as u8, 256))
        .collect();
    let scales: Vec<u8> = (0..rows)
        .flat_map(|row| std::iter::repeat_n(row as u8, 8))
        .collect();
    let primes = vec![2u64; 24];
    let offsets: Vec<u64> = (0..24).map(|head| head * 2).collect();
    let table = EngramTable {
        layer: 1,
        rows,
        width: 256,
        scale_block: 32,
        encoding: Encoding::Fp8E4m3E8m0,
        weights: PlaneRef {
            offset: 0,
            bytes: rows * 256,
        },
        scales: PlaneRef {
            offset: rows * 256,
            bytes: rows * 8,
        },
        hash: HashGeometry {
            method: HashMethod::XorModulo,
            orders: [2u32, 3, 4]
                .iter()
                .flat_map(|order| std::iter::repeat_n(*order, 8))
                .collect(),
            multipliers: vec![1, 3, 5, 7],
            primes,
            offsets,
        },
        buffers: Default::default(),
        selected: SelectedSpan {
            rank: 0,
            first_row: 0,
            rows,
        },
        global_scale: 0.0,
        row_layout: Default::default(),
        staged: None,
    };
    let token_map: Vec<u32> = (0..96).map(|token| token / 3).collect();
    let catalog = EngramCatalog {
        token_map,
        pad_token_id: 2,
        compressed_vocabulary: 32,
        tables: vec![table],
    };
    let sources = vec![RowSource::ram(1, rows, 256, 8, weights, scales).expect("ram source")];
    (catalog, sources)
}
