//! Production-path four-rank one-package dual-mode live HTTP/SSE integration tests
//! (`TP4-Attention + EP4-MoE` narrow <-> `DP4-Attention + EP4-MoE` wide; `david/ember#998`).
//!
//! Boots four real [`Serving`] ranks, four real internal HTTP fronts, four real
//! rank dispatch loops (`handle_batch` -> `handle_dp_ep_wave` -> `dual_mode_step_turn`),
//! one real [`crate::rank_group::RankWorld`] with
//! [`crate::dual_mode::runtime::DualModeWorldState`] and
//! [`crate::dual_mode::transfer::test_vram::MockVramPeerBackend`], real `LaunchGate`
//! transcripts, and one real [`crate::world_proxy::run_listener`] public front.

use super::*;
use crate::dual_mode::transfer::test_vram::MockVramPeerBackend;
use crate::dual_mode::transfer::{PeerMemoryTable, PeerRankMemory, PeerRowPool};
use crate::serve::sim4::{self, sim::SimConfig, Hooks, LaunchRecord};
use crate::session::KvPlane;
use crate::session_cache::BlockChain;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[derive(Clone, Copy)]
struct DualModeHarnessOpts {
    /// `Some(cap)` boots dual-mode (`dp_ep_narrow_lanes = cap`); `None` boots wide-only DP4-EP4.
    narrow_lanes: Option<usize>,
    /// Whether to include `narrow-prefill*` / `narrow-terminal_prefill*` graphs (false tests the
    /// minimal first-graph fallback: wide prefill -> P2P mirror -> narrow decode).
    include_narrow_prefill: bool,
    /// Whether to include embedded `narrow-*` graphs in the contract even on wide-only boots.
    embed_narrow_graphs: bool,
    max_batch: usize,
    continuous: bool,
    mtp: bool,
    decode_ms: u64,
    page_tokens: usize,
}

struct DualModeHarness {
    world: Arc<crate::rank_group::RankWorld>,
    front_port: u16,
    launches: Vec<Arc<Mutex<Vec<LaunchRecord>>>>,
    peer_table: Option<Arc<PeerMemoryTable>>,
    mock_vram: Option<Arc<MockVramPeerBackend>>,
    stop: Arc<AtomicBool>,
    front_thread: Option<std::thread::JoinHandle<anyhow::Result<()>>>,
    rank_threads: Vec<std::thread::JoinHandle<()>>,
}

fn synthetic_graph(name: &str, kind: u64, state_rows: u64) -> ember_core::GraphContract {
    ember_core::GraphContract {
        name: name.to_string(),
        kind,
        state_rows_per_request: state_rows,
        draft_cursor_lag: None,
        pending_token: None,
        inputs: Vec::new(),
    }
}

fn narrow_abi6_inputs() -> Vec<ember_core::ContractInput> {
    let mut inputs: Vec<ember_core::ContractInput> = crate::mtp_serve::REQUIRED_INPUTS
        .iter()
        .filter(|required| {
            matches!(required.source, 15 | 2 | 3 | 4 | 6 | 29) || required.buffer == "page_tables"
        })
        .map(|required| ember_core::ContractInput {
            name: required.buffer.to_string(),
            source: required.source,
            indexing: required.indexing,
            value_offset: 0,
            padding: required.padding,
            tensor: None,
        })
        .collect();
    inputs.push(ember_core::ContractInput {
        name: ember_core::contract::SPECULATIVE_PREFIX_LIMIT_BUFFER.to_string(),
        source: ember_core::contract::SPECULATIVE_PREFIX_LIMIT,
        indexing: 2,
        value_offset: 0,
        padding: 0,
        tensor: None,
    });
    inputs
}

fn install_narrow_graphs_on(serving: &mut Serving, include_narrow_prefill: bool, mtp: bool) {
    install_narrow_graphs_with_rungs(serving, include_narrow_prefill, mtp, false);
}

fn install_narrow_graphs_with_rungs(
    serving: &mut Serving,
    include_narrow_prefill: bool,
    mtp: bool,
    multi_rung: bool,
) {
    if include_narrow_prefill {
        for name in [
            "narrow-prefill128",
            "narrow-prefill256",
            "narrow-terminal_prefill256",
        ] {
            let kind = if name.contains("terminal_") {
                crate::contract_stage::kind::TERMINAL_PREFILL
            } else {
                crate::contract_stage::kind::PREFILL
            };
            serving
                .contracts
                .model
                .graphs
                .push(synthetic_graph(name, kind, 2));
        }
        serving.contracts.model.graphs.push(synthetic_graph(
            "narrow-packed_prefill4x512",
            crate::contract_stage::kind::PREFILL,
            2,
        ));
        for name in [
            "narrow-decode1",
            "narrow-decode2",
            "narrow-decode4",
            "narrow-decode8",
        ] {
            serving.contracts.model.graphs.push(synthetic_graph(
                name,
                crate::contract_stage::kind::DECODE,
                2,
            ));
        }
    }
    if mtp {
        let mut narrow_spec_contracts = Vec::new();
        let names: &[&str] = if include_narrow_prefill && multi_rung {
            &[
                "narrow-packed-proposal1x8-drafts7",
                "narrow-packed-verify1x8-drafts7-tokens2",
                "narrow-packed-verify1x8-drafts7-tokens4",
                "narrow-packed-verify1x8-drafts7-tokens8",
                "narrow-packed-proposal4x8-drafts7",
                "narrow-packed-verify4x8-drafts7-tokens8",
                "narrow-packed-verify4x8-drafts7-tokens16",
                "narrow-packed-verify4x8-drafts7-tokens32",
                "narrow-speculative1x1",
                "narrow-speculative4x1",
            ]
        } else if include_narrow_prefill {
            &[
                "narrow-packed-proposal1x8-drafts7",
                "narrow-packed-verify1x8-drafts7-tokens8",
                "narrow-packed-proposal4x8-drafts7",
                "narrow-packed-verify4x8-drafts7-tokens8",
                "narrow-packed-proposal8x8-drafts7",
                "narrow-packed-verify8x8-drafts7-tokens8",
                "narrow-speculative1x1",
                "narrow-speculative4x1",
                "narrow-speculative8x1",
            ]
        } else {
            // Minimal 2-graph smoke export: ONLY proposal1x8 + verify1x8 (no narrow-prefill, no narrow-decode)!
            &[
                "narrow-packed-proposal1x8-drafts7",
                "narrow-packed-verify1x8-drafts7-tokens8",
            ]
        };
        for &name in names {
            let mut g = synthetic_graph(name, crate::contract_stage::kind::SPECULATIVE, 2);
            g.draft_cursor_lag = Some(0);
            g.inputs = narrow_abi6_inputs();
            narrow_spec_contracts.push(g.clone());
            serving.contracts.model.graphs.push(g);
        }
        let mut narrow_model = serving.contracts.model.clone();
        narrow_model.version = 6;
        narrow_model.cache = ember_core::CacheContract {
            page_tokens: serving.page_tokens.max(1) as u64,
            page_tables: vec![ember_core::PageTableView {
                buffer: "page_tables".to_string(),
                page_offset: 0,
            }],
            regions: 1,
        };
        narrow_model.graphs = narrow_spec_contracts;
        match crate::mtp_serve::SpeculativeCatalog::classify_narrow(&narrow_model) {
            crate::mtp_serve::PackageEligibility::Eligible(cat) => {
                serving.narrow_mtp_catalog =
                    Some(cat.with_sampler(crate::mtp_serve::SpecSampler::VocabularyUnfiltered));
            }
            other => panic!(
                "expected synthetic narrow speculative catalog to be Eligible, got {other:?}"
            ),
        }
    }
}

fn build_mock_peer_table(
    world_size: usize,
    pages: u64,
    page_bytes: u64,
    state_rows: usize,
    state_row_bytes: u64,
    state_block_rows: usize,
) -> (Arc<PeerMemoryTable>, Arc<MockVramPeerBackend>) {
    let mut rank_mems = Vec::with_capacity(world_size);
    for r in 0..world_size {
        let base = ((r as u64) + 1) << 32;
        let kv_planes = vec![
            KvPlane {
                va: base + 0x0010_0000,
                pages,
                page_bytes,
                ..Default::default()
            },
            KvPlane {
                va: base + 0x0020_0000,
                pages,
                page_bytes,
                ..Default::default()
            },
        ];
        rank_mems.push(PeerRankMemory {
            rank: r,
            context: 0x1000 + r as u64,
            kv_planes,
            state_pool: PeerRowPool {
                base_va: base + 0x0100_0000,
                row_stride: state_row_bytes,
                rows: state_rows,
            },
            state_block_rows,
            histogram_pool: Some(PeerRowPool {
                base_va: base + 0x0200_0000,
                row_stride: 64,
                rows: 32,
            }),
        });
    }
    let table = Arc::new(PeerMemoryTable::new(rank_mems).expect("valid mock PeerMemoryTable"));
    let vram = Arc::new(MockVramPeerBackend::from_memory(&table));
    // Stamp sentinel byte 0x55 into `state_pool[0]` on every rank so every test can assert
    // that live slot copies (`live_state_row_va = 1 + slot * state_block_rows`) never touch row 0.
    for r in 0..world_size {
        let (va, ctx, len) = table.state_row_va(r, 0).expect("sentinel row 0");
        vram.write_bytes(ctx, va, &vec![0x55u8; len]);
    }
    (table, vram)
}

impl DualModeHarness {
    fn boot(opts: DualModeHarnessOpts) -> Self {
        Self::boot_with_rank_setup(opts, false, |_, _| {})
    }

    fn boot_with_rank_setup(
        opts: DualModeHarnessOpts,
        multi_rung_narrow: bool,
        setup_rank: impl Fn(usize, &mut Serving) + Send + Sync + 'static,
    ) -> Self {
        let setup_rank = Arc::new(setup_rank);
        let wide_spec = opts.mtp.then(|| Arc::new(sim4::SimWideSpec::rehearsal()));
        let default_cfg = SimConfig::default();
        let config = SimConfig {
            max_batch: opts.max_batch,
            max_queue: 64,
            page_tokens: opts.page_tokens,
            continuous: opts.continuous,
            complete_graphs: true,
            prefill_ms: 0,
            decode_ms_min: 0,
            decode_ms_max: 0,
            speed: 1,
            gather_ms: 0,
            gate_timeout_ms: 15_000,
            wide_spec,
            ..default_cfg
        };

        let world = crate::rank_group::RankWorld::with_gate_timeout(
            vec![0, 1, 2, 3],
            Duration::from_millis(config.gate_timeout_ms),
        )
        .expect("four-rank dual-mode world");
        let base_contract = ember_core::ParallelismContract::dp_ep(
            4,
            ember_core::EpCodec::Mxfp8,
            ember_core::EpCodec::Mxfp8,
            ember_core::EpExpertLayout::Interleaved,
            false,
        )
        .expect("valid DP4-EP4 contract");
        let contract = match opts.narrow_lanes {
            Some(cap) => base_contract
                .with_dp_ep_narrow_lanes(cap)
                .expect("valid narrow cap"),
            None => base_contract,
        };
        world
            .install_parallelism(contract)
            .expect("install parallelism");

        let (peer_table, mock_vram) = if let Some(dm) = world.dual_mode() {
            let (table, vram) = build_mock_peer_table(4, 128, 64, 64, 128, 2);
            dm.install_test_backend(Arc::clone(&vram));
            for r in 0..4 {
                let mem = table.rank_memory(r).expect("rank memory").clone();
                let _ = dm.register_peer_memory(mem).expect("register peer memory");
            }
            (Some(table), Some(vram))
        } else {
            (None, None)
        };

        let stop = Arc::new(AtomicBool::new(false));
        let mut rank_ports = Vec::with_capacity(4);
        let mut listeners = Vec::with_capacity(4);
        for _ in 0..4 {
            let listener = TcpListener::bind("127.0.0.1:0").expect("bind internal rank port");
            rank_ports.push(listener.local_addr().expect("rank addr").port());
            listeners.push(listener);
        }

        let launches: Vec<Arc<Mutex<Vec<LaunchRecord>>>> =
            (0..4).map(|_| Arc::new(Mutex::new(Vec::new()))).collect();
        let mut rank_threads = Vec::with_capacity(4);

        for (rank, listener) in listeners.into_iter().enumerate() {
            let cfg = config.clone();
            let world_r = Arc::clone(&world);
            let stop_r = Arc::clone(&stop);
            let launches_r = Arc::clone(&launches[rank]);
            let setup_r = Arc::clone(&setup_rank);
            rank_threads.push(std::thread::spawn(move || {
                let mut serving = sim4::sim::sim_serving(&cfg, rank, &world_r);
                serving.state_block_rows = 2;
                // Match production `snapshot_ring_for_boot`: keep parked snapshots
                // strictly above live state rows `[1..live_end)` so a follower
                // hydrating from its own parked row never collides with `state_slot`.
                let live_end = serving.live_state_slot(opts.max_batch as i64);
                serving.slot_lo = live_end;
                serving.next_slot = live_end;
                serving.snapshot_row_lo = live_end;
                serving.kv_pool = Some(ember_core::page_pool::PagePool::new(128));
                serving.world_pages = Some(128);
                if opts.mtp {
                    serving
                        .contracts
                        .model
                        .graphs
                        .retain(|g| g.kind != crate::contract_stage::kind::DECODE);
                    serving.dense_decode = false;
                }
                if opts.embed_narrow_graphs || opts.narrow_lanes.is_some() {
                    install_narrow_graphs_with_rungs(
                        &mut serving,
                        opts.include_narrow_prefill,
                        opts.mtp && opts.narrow_lanes.is_some(),
                        multi_rung_narrow,
                    );
                }
                setup_r(rank, &mut serving);
                let decode_delay_ms = opts.decode_ms;
                let hooks = Hooks {
                    world: Arc::clone(&world_r),
                    rank,
                    ordinal: 0,
                    launches: launches_r,
                    prefill_delay: Duration::ZERO,
                    decode_delay: Arc::new(move |_| Duration::from_millis(decode_delay_ms)),
                    refuse_next_state: std::cell::Cell::new(false),
                    perturbation: None,
                    perturb_calls: std::cell::Cell::new(0),
                    perturb_fired: Arc::new(AtomicBool::new(false)),
                };
                sim4::with_hooks(hooks, || {
                    run_dual_mode_rank(rank, &mut serving, listener, world_r, stop_r);
                });
            }));
        }

        wait_until("all four ranks ready", || {
            rank_ports.iter().all(|&port| health_ready(port))
        });

        let front_listener = TcpListener::bind("127.0.0.1:0").expect("bind front listener");
        let front_port = front_listener.local_addr().expect("front addr").port();
        let front_world = Arc::clone(&world);
        let front_ports = rank_ports.clone();
        let gather = crate::world_proxy::GatherPolicy {
            settle: Duration::ZERO,
            mode: crate::admission::SettleMode::Fixed,
            quiet_gap: Duration::ZERO,
            cap: Duration::ZERO,
        };
        let admission_mode = if opts.continuous {
            crate::continuous::AdmissionMode::Continuous
        } else {
            crate::continuous::AdmissionMode::Wave
        };
        let front_thread = std::thread::spawn(move || {
            crate::world_proxy::run_listener(
                front_listener,
                &front_ports,
                front_world,
                opts.max_batch,
                64,
                gather,
                admission_mode,
                64,
            )
        });

        wait_until("public dual-mode front ready", || health_ready(front_port));

        Self {
            world,
            front_port,
            launches,
            peer_table,
            mock_vram,
            stop,
            front_thread: Some(front_thread),
            rank_threads,
        }
    }

    fn snapshot_launches(&self) -> Vec<Vec<LaunchRecord>> {
        self.launches
            .iter()
            .map(|log| log.lock().expect("launch log").clone())
            .collect()
    }

    fn health_json(&self) -> serde_json::Value {
        let raw = http_get(self.front_port, "/health");
        assert!(
            raw.starts_with("HTTP/1.1 200 OK\r\n"),
            "unexpected /health response: {raw}"
        );
        let (_, body) = raw.split_once("\r\n\r\n").expect("health body");
        serde_json::from_str(body).expect("valid /health JSON")
    }

    fn assert_sentinel_row0_intact(&self) {
        if let (Some(table), Some(vram)) = (self.peer_table.as_ref(), self.mock_vram.as_ref()) {
            for r in 0..4 {
                let (va, ctx, len) = table.state_row_va(r, 0).expect("sentinel row 0");
                let bytes = vram.read_bytes(ctx, va, len);
                assert!(
                    bytes.iter().all(|&b| b == 0x55),
                    "rank {r} sentinel state_pool[0] was corrupted!"
                );
            }
        }
    }

    fn shutdown(mut self) {
        self.stop.store(true, Ordering::SeqCst);
        self.world.abort(0, "dual_mode_live test complete");
        if let Some(handle) = self.front_thread.take() {
            let _ = handle.join();
        }
        for handle in self.rank_threads.drain(..) {
            let _ = handle.join();
        }
    }
}

fn run_dual_mode_rank(
    rank: usize,
    serving: &mut Serving,
    listener: TcpListener,
    world: Arc<crate::rank_group::RankWorld>,
    stop: Arc<AtomicBool>,
) {
    let (jobs, work) = std::sync::mpsc::sync_channel::<Job>(64);
    let wave_delivery = Arc::new(crate::serve::WaveDelivery::default());
    let metrics_snapshot = Arc::new(front::MetricsSnapshot::default());
    serving.metrics_snapshot = Some(Arc::clone(&metrics_snapshot));
    serving.publish_metrics_snapshot();
    let front_config = front::FrontConfig {
        world: Some(Arc::clone(&world)),
        lane_witness: serving.lane_witness.clone(),
        drain: &crate::serve::drain::GLOBAL,
        limit: Arc::new(crate::accept::Limit::bounded(128).expect("limit")),
        read_timeout: Duration::from_secs(5),
        pending_limit: 256,
        pending: &crate::serve::PENDING_JOBS,
        malformed_reads: serving.metrics.malformed_reads.clone(),
        wave_delivery: Arc::clone(&wave_delivery),
        context_dead: Arc::new(AtomicBool::new(false)),
        graphs_ready: Arc::clone(&serving.graphs_ready),
        metrics_snapshot,
        cors_origins: serving.cors_origins.clone(),
        self_test: None,
        dp_ep_pre_prep: None,
        discovery: Some(Arc::new(front::DiscoverySnapshot::from_serving(serving))),
    };
    let epoch = Instant::now();
    serving.wave_delivery = Some(Arc::clone(&wave_delivery));
    std::thread::spawn(move || {
        let _ = front::run_front(listener, jobs, front_config, epoch);
    });

    let mut queue = crate::admission::Queue::new();
    while !stop.load(Ordering::SeqCst) && world.abort_reason().is_none() {
        for job in work.try_iter() {
            crate::serve::ingest_job(&mut queue, &mut serving.metrics, job);
        }
        if let Some(wave) = crate::serve::take_queued_wave_for(&mut queue, None, true) {
            let tag = match &wave {
                crate::serve::QueuedWave::Complete { tag, .. }
                | crate::serve::QueuedWave::Short { tag, .. } => *tag,
            };
            let jobs = match wave {
                crate::serve::QueuedWave::Complete { jobs, .. } => {
                    wave_delivery.forget(tag.id);
                    jobs
                }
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
                        other => {
                            world.abort(
                                rank,
                                format!("rank {rank} wave {} short: {other:?}", tag.id),
                            );
                            break;
                        }
                    }
                }
            };
            let mut batch = Vec::with_capacity(jobs.len());
            for job in jobs {
                if let Some((method, path, body, headers)) = job.request {
                    batch.push(crate::serve::BatchRow {
                        stream: job.stream,
                        method,
                        path,
                        body,
                        headers,
                        enqueued_at: job.enqueued_at,
                    });
                }
            }
            if batch.is_empty() {
                continue;
            }
            serving.begin_wave(tag.id);
            if let Err(failure) = serving.handle_batch(batch, &work, &mut queue, None) {
                if crate::serve::wave_failure_aborts_world(&failure) {
                    let e = match failure {
                        crate::serve::BatchFailure::Lane(e)
                        | crate::serve::BatchFailure::Wave(e) => e,
                    };
                    world.abort_in_wave(rank, tag.id, format!("wave {} failed: {e:#}", tag.id));
                    break;
                }
            }
            continue;
        }
        let purged = crate::serve::dp_ep_wave::purge_stale_dp_ep_joins(
            &mut queue,
            &mut serving.metrics,
            Some(wave_delivery.as_ref()),
            Some(world.as_ref()),
            rank,
            world.dp_ep_active_epoch(),
            Instant::now(),
        );
        if purged > 0 {
            continue;
        }
        match work.recv_timeout(Duration::from_millis(5)) {
            Ok(job) => {
                crate::serve::ingest_job(&mut queue, &mut serving.metrics, job);
            }
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }
}

fn wait_until(what: &str, mut ready: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while !ready() {
        assert!(Instant::now() < deadline, "timed out waiting for {what}");
        std::thread::sleep(Duration::from_millis(10));
    }
}

fn health_ready(port: u16) -> bool {
    http_get(port, "/health").starts_with("HTTP/1.1 200 OK\r\n")
}

fn http_get(port: u16, path: &str) -> String {
    let Ok(mut stream) = TcpStream::connect(("127.0.0.1", port)) else {
        return String::new();
    };
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let req = format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n");
    if stream.write_all(req.as_bytes()).is_err() {
        return String::new();
    }
    let mut raw = String::new();
    let _ = stream.read_to_string(&mut raw);
    raw
}

fn http_post(port: u16, path: &str, body: &str) -> (u16, String, String) {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).expect("connect for POST");
    stream
        .set_read_timeout(Some(Duration::from_secs(20)))
        .expect("set read timeout");
    let req = format!(
        "POST {path} HTTP/1.1\r\n\
         Host: 127.0.0.1:{port}\r\n\
         Content-Type: application/json\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\r\n\
         {body}",
        body.len()
    );
    stream.write_all(req.as_bytes()).expect("write POST");
    let mut raw = String::new();
    stream.read_to_string(&mut raw).expect("read POST response");
    let (head, resp_body) = raw.split_once("\r\n\r\n").unwrap_or((raw.as_str(), ""));
    let status = head
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|code| code.parse::<u16>().ok())
        .unwrap_or(0);
    (status, head.to_string(), resp_body.to_string())
}

fn chat_body(prompt: &str, max_tokens: usize, stream: bool) -> String {
    serde_json::json!({
        "model": "deepseek-v4.1-flash",
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "max_tokens": max_tokens,
        "temperature": 1.0,
        "top_p": 1.0,
        "top_k": -1,
        "min_p": 0.0,
        "stream": stream
    })
    .to_string()
}

fn assert_all_four_ranks_identical(logs: &[Vec<LaunchRecord>], label: &str) {
    assert_eq!(logs.len(), 4, "{label}: expected 4 rank transcripts");
    assert!(!logs[0].is_empty(), "{label}: rank 0 launched zero graphs");
    for r in 1..4 {
        assert_eq!(
            logs[r], logs[0],
            "{label}: rank {r} LaunchGate transcript diverged from rank 0"
        );
    }
}

#[test]
fn dual_mode_c1_and_c4_live_narrow_http_and_sse_requests_run_narrow_graphs_in_lockstep() {
    let _serial = fuzz_gate_serial();
    let harness = DualModeHarness::boot(DualModeHarnessOpts {
        narrow_lanes: Some(4),
        include_narrow_prefill: true,
        embed_narrow_graphs: true,
        max_batch: 8,
        continuous: true,
        mtp: true,
        decode_ms: 2,
        page_tokens: 16,
    });

    // 1. Live C1 buffered HTTP request in Narrow mode.
    let (status, _, body) = http_post(
        harness.front_port,
        "/v1/chat/completions",
        &chat_body("Explain MLA KV page sharing in one sentence.", 6, false),
    );
    assert_eq!(status, 200, "C1 buffered narrow POST failed: {body}");
    let doc: serde_json::Value = serde_json::from_str(&body).expect("valid JSON completion");
    assert_eq!(doc["usage"]["completion_tokens"], 6, "body={body}");

    // 2. Live C1 SSE streaming request in Narrow mode.
    let (sse_status, sse_head, sse_body) = http_post(
        harness.front_port,
        "/v1/chat/completions",
        &chat_body("Stream a narrow SSE reply.", 6, true),
    );
    assert_eq!(sse_status, 200, "C1 SSE narrow POST failed: {sse_body}");
    assert!(
        sse_head.to_ascii_lowercase().contains("text/event-stream"),
        "expected SSE content-type: {sse_head}"
    );
    assert!(
        sse_body.contains("data: [DONE]"),
        "SSE stream missing [DONE]: {sse_body}"
    );

    // 3. Live C4 concurrent SSE requests in Narrow mode (<= narrow cap 4).
    let port = harness.front_port;
    let handles: Vec<_> = (0..4)
        .map(|i| {
            std::thread::spawn(move || {
                http_post(
                    port,
                    "/v1/chat/completions",
                    &chat_body(&format!("Concurrent narrow lane {i} prompt."), 6, true),
                )
            })
        })
        .collect();
    for (i, h) in handles.into_iter().enumerate() {
        let (st, _, resp) = h.join().expect("C4 thread");
        assert_eq!(st, 200, "C4 narrow lane {i} failed: {resp}");
        assert!(
            resp.contains("data: [DONE]"),
            "C4 narrow lane {i} missing [DONE]: {resp}"
        );
    }

    assert!(
        harness.world.abort_reason().is_none(),
        "world aborted unexpectedly: {:?}",
        harness.world.abort_reason()
    );
    let logs = harness.snapshot_launches();
    assert_all_four_ranks_identical(&logs, "dual_mode_c1_and_c4");
    assert!(
        logs[0]
            .iter()
            .all(|(_, _, g)| ember_core::is_narrow_graph_name(g)),
        "expected ONLY narrow-* graphs at C1..C4, got {:?}",
        logs[0]
    );
    assert!(
        logs[0]
            .iter()
            .any(|(_, _, g)| g.starts_with("narrow-packed-verify")),
        "expected narrow-packed-verify* launches, got {:?}",
        logs[0]
    );

    let health = harness.health_json();
    assert_eq!(health["dual_mode"]["active_mode"], "narrow");
    assert_eq!(health["dual_mode"]["stats"]["narrow_to_wide"], 0);
    assert!(
        health["dual_mode"]["stats"]["narrow_rounds"]
            .as_u64()
            .unwrap_or(0)
            > 0,
        "expected narrow_rounds > 0 in /health: {health}"
    );
    harness.assert_sentinel_row0_intact();
    harness.shutdown();
}

#[test]
fn dual_mode_minimal_first_graph_package_without_narrow_prefill_serves_live_narrow_decode() {
    let _serial = fuzz_gate_serial();
    // Minimal first-graph smoke package: NO narrow-prefill* graphs, ONLY narrow spec decode!
    let harness = DualModeHarness::boot(DualModeHarnessOpts {
        narrow_lanes: Some(4),
        include_narrow_prefill: false,
        embed_narrow_graphs: true,
        max_batch: 4,
        continuous: true,
        mtp: true,
        decode_ms: 0,
        page_tokens: 16,
    });

    // Stamp recognizable payload into every rank's live slot 0 state block (`1 + 0 * 2`)
    // so we verify P2P mirror copied the real live state block while leaving sentinel row 0 alone.
    if let (Some(table), Some(vram)) = (harness.peer_table.as_ref(), harness.mock_vram.as_ref()) {
        for r in 0..4 {
            let (va, ctx, len) = table.live_state_row_va(r, 0).expect("live slot 0");
            vram.write_bytes(ctx, va, &vec![(0xA0 + r) as u8; len]);
        }
    }

    let (status, _, body) = http_post(
        harness.front_port,
        "/v1/chat/completions",
        &chat_body(
            "Minimal two-graph smoke test without narrow-prefill graphs.",
            6,
            true,
        ),
    );
    assert_eq!(status, 200, "minimal first-graph POST failed: {body}");
    assert!(body.contains("data: [DONE]"), "missing [DONE]: {body}");
    assert!(
        harness.world.abort_reason().is_none(),
        "world aborted: {:?}",
        harness.world.abort_reason()
    );

    let logs = harness.snapshot_launches();
    assert_all_four_ranks_identical(&logs, "minimal_first_graph");
    assert!(
        logs[0]
            .iter()
            .any(|(_, _, g)| !ember_core::is_narrow_graph_name(g) && g.contains("prefill")),
        "expected wide prefill fallback before P2P mirror, got {:?}",
        logs[0]
    );
    assert!(
        logs[0]
            .iter()
            .any(|(_, _, g)| g.starts_with("narrow-packed-verify")),
        "expected narrow-packed-verify* decode after P2P mirror, got {:?}",
        logs[0]
    );

    let health = harness.health_json();
    assert_eq!(health["dual_mode"]["active_mode"], "narrow");
    assert!(
        health["dual_mode"]["p2p_bytes_transferred"]
            .as_u64()
            .unwrap_or(0)
            > 0,
        "expected P2P mirror bytes > 0 after minimal wide-prefill fallback: {health}"
    );
    // Verify the snapshot-sealed 1-row transfer schedule: every rank received the
    // owner's stamped byte (`0xA0..=0xA3`) in a snapshot-ring transfer row `>= live_end`
    // (strictly disjoint from live execution rows and sentinel row 0).
    if let (Some(table), Some(vram)) = (harness.peer_table.as_ref(), harness.mock_vram.as_ref()) {
        let live_end = 1 + 4 * 2; // sentinel + max_batch(4) * state_block_rows(2)
        for r in 0..4 {
            let ring_has_sealed = (live_end..64).any(|row| {
                let (va, ctx, len) = table.state_row_va(r, row).expect("snapshot ring row");
                let bytes = vram.read_bytes(ctx, va, len);
                bytes
                    .first()
                    .is_some_and(|&b| (0xA0..=0xA3).contains(&b) && bytes.iter().all(|&x| x == b))
            });
            assert!(
                ring_has_sealed,
                "rank {r} did not receive snapshot-sealed owner state in snapshot ring >= {live_end}"
            );
        }
    }
    harness.assert_sentinel_row0_intact();
    harness.shutdown();
}

#[test]
fn dual_mode_live_burst_and_return_widens_zero_copy_narrows_with_p2p_and_keeps_streams_intact() {
    let _serial = fuzz_gate_serial();
    // Tight narrow cap = 2: C1..C2 runs Narrow; bursting to C6 immediately widens to Wide
    // (0 B, 0 ms); when the 4 short burst requests finish and the 2 long SSE streams remain
    // active, 3 wide dwell rounds trigger Phase-1 + Phase-2a/2b/2c Wide -> Narrow return!
    let harness = DualModeHarness::boot(DualModeHarnessOpts {
        narrow_lanes: Some(2),
        include_narrow_prefill: true,
        embed_narrow_graphs: true,
        max_batch: 8,
        continuous: true,
        mtp: true,
        decode_ms: 15,
        page_tokens: 16,
    });

    let port = harness.front_port;
    // Start 2 long-running SSE requests in Narrow mode.
    let long_handles: Vec<_> = (0..2)
        .map(|i| {
            std::thread::spawn(move || {
                http_post(
                    port,
                    "/v1/chat/completions",
                    &chat_body(
                        &format!("Long-running SSE agent session {i} across burst-and-return."),
                        64,
                        true,
                    ),
                )
            })
        })
        .collect();

    // Wait briefly so the 2 long sessions enter Narrow decode, then launch 4 short burst requests.
    std::thread::sleep(Duration::from_millis(25));
    let burst_handles: Vec<_> = (0..4)
        .map(|i| {
            std::thread::spawn(move || {
                http_post(
                    port,
                    "/v1/chat/completions",
                    &chat_body(&format!("Burst wave request {i}."), 2, false),
                )
            })
        })
        .collect();

    for (i, h) in burst_handles.into_iter().enumerate() {
        let (st, _, resp) = h.join().expect("burst thread");
        assert_eq!(st, 200, "burst request {i} failed: {resp}");
    }
    for (i, h) in long_handles.into_iter().enumerate() {
        let (st, _, resp) = h.join().expect("long SSE thread");
        assert_eq!(st, 200, "long SSE request {i} failed: {resp}");
        assert!(
            resp.contains("data: [DONE]"),
            "long SSE request {i} dropped stream before [DONE]: {resp}"
        );
    }

    assert!(
        harness.world.abort_reason().is_none(),
        "world aborted during burst-and-return: {:?}",
        harness.world.abort_reason()
    );
    let logs = harness.snapshot_launches();
    assert_all_four_ranks_identical(&logs, "burst_and_return");
    assert!(
        logs[0]
            .iter()
            .any(|(_, _, g)| ember_core::is_narrow_graph_name(g)),
        "expected narrow-* graphs during low-load phases, got {:?}",
        logs[0]
    );
    assert!(
        logs[0]
            .iter()
            .any(|(_, _, g)| !ember_core::is_narrow_graph_name(g)),
        "expected wide graphs during C6 burst phase, got {:?}",
        logs[0]
    );

    let health = harness.health_json();
    assert!(
        health["dual_mode"]["stats"]["narrow_to_wide"]
            .as_u64()
            .unwrap_or(0)
            >= 1,
        "expected Narrow -> Wide transition in /health: {health}"
    );
    assert!(
        health["dual_mode"]["stats"]["wide_to_narrow"]
            .as_u64()
            .unwrap_or(0)
            >= 1,
        "expected Wide -> Narrow return transition in /health: {health}"
    );
    assert!(
        health["dual_mode"]["p2p_bytes_transferred"]
            .as_u64()
            .unwrap_or(0)
            > 0,
        "expected P2P transfer bytes > 0 on Wide -> Narrow return: {health}"
    );
    harness.assert_sentinel_row0_intact();
    harness.shutdown();
}

fn make_test_cached_prefix(
    slot: i64,
    tokens: Vec<u32>,
    pages: Vec<i32>,
    page_tokens: u32,
) -> crate::serve::CachedPrefix {
    let stored_pages = pages.len();
    crate::serve::CachedPrefix {
        key: crate::prefix_cache::PackageIdentity::new(crate::prefix_cache::PrefixIdentity {
            tokens: tokens.into(),
            render: crate::prefix_cache::RenderIdentity {
                style: 0,
                thinking: false,
            },
            images: Vec::new(),
            page_tokens,
        }),
        slot,
        page_base: 0,
        stored_pages,
        page_count: stored_pages,
        pages,
        lease: None,
        snapshot_pages: 0..0,
        in_use: false,
        shared_readers: 0,
        row_reuse_inflight: false,
        poisoned: false,
        last_used: 1,
        last_active_ms: 0,
        seq: 1,
        arm: crate::prefix_cache::StateArm::Speculative,
        writer: None,
        chain: None,
        link: None,
        host_origin: None,
    }
}

#[test]
fn digest_delta_resolves_live_indices_without_staging_the_resident_ring() {
    use crate::dual_mode::digest_cache::DualModeDigestCache;
    use std::collections::VecDeque;

    let entry = |slot: i64, token| {
        let mut e = make_test_cached_prefix(slot, vec![token; 16], vec![slot as i32], 16);
        e.seq = slot as u64;
        e
    };
    for filtered in [false, true] {
        let mut cached = VecDeque::from([entry(1, 10), entry(2, 20)]);
        let mut dc = DualModeDigestCache::default();
        let _ = dc.refresh_cached(&cached, 16);
        if filtered {
            let mut poisoned = entry(3, 30);
            poisoned.poisoned = true;
            cached.push_front(poisoned);
        }
        cached.push_back(entry(4, 20));
        if filtered {
            let mut busy = entry(5, 50);
            busy.row_reuse_inflight = true;
            cached.push_back(busy);
        }
        cached.push_back(entry(6, 10));

        // Prepare the delta outside the probe. Duplicate blocks need no
        // growth in either index and must not replace the earlier owners.
        assert!(dc.refresh_entries(&cached, 16));
        let (cost, blocks) =
            super::alloc_probe::count_allocations(|| dc.refresh_cached(&cached, 16));
        assert_eq!(cost.allocations, 0);
        assert_eq!(blocks.len(), 2);
        let digest =
            |token| crate::session_cache::BlockChain::new(16, [0; 32], &[token; 16]).hashes()[0];
        assert_eq!(
            dc.lookup_cached_block_page_and_slot(digest(20)),
            Some((2, 2))
        );
        assert_eq!(
            dc.lookup_cached_block_page_and_slot(digest(10)),
            Some((1, 1))
        );

        // Two nonconsecutive insertions exercise gaps in live coordinates.
        cached.insert(0, entry(7, 20));
        cached.insert(3, entry(8, 80));
        let updated = dc.refresh_cached(&cached, 16);
        assert_eq!(updated.len(), 3);
        assert_eq!(
            dc.lookup_cached_block_page_and_slot(digest(20)),
            Some((7, 7))
        );
        assert_eq!(
            dc.lookup_cached_block_page_and_slot(digest(80)),
            Some((8, 8))
        );
        assert_eq!(dc.incremental_index_updates(), 2);
    }
}

#[test]
fn dual_mode_burst_and_return_cross_rank_checkpoint_hydration_updates_health_and_vram() {
    let _serial = fuzz_gate_serial();
    // Build the exact rendered prompt tokens the returning request will produce so we can
    // park a matching whole-block checkpoint on Rank 3 (simulating a Wide-mode session
    // parked on Rank 3 before returning to Narrow mode!).
    let prompt_text = "Alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi \
                       omicron pi rho sigma tau upsilon phi chi psi omega follow up turn.";
    let body_str = chat_body(prompt_text, 4, false);
    let body_json: serde_json::Value = serde_json::from_str(&body_str).expect("JSON");
    let probe_world = crate::rank_group::RankWorld::new(vec![0, 1, 2, 3]).expect("probe world");
    let probe_serving = sim4::sim::sim_serving(
        &SimConfig {
            page_tokens: 16,
            ..SimConfig::default()
        },
        0,
        &probe_world,
    );
    let rendered = crate::serve::chat::chat_input(
        &probe_serving,
        probe_serving.tokenizer.as_ref(),
        &body_json,
        "/v1/chat/completions",
    )
    .expect("chat_input");
    let chain = BlockChain::new(16, [0u8; 32], &rendered.ids);
    let hit_blocks = chain.hashes().len().saturating_sub(1).max(1);
    assert!(
        hit_blocks >= 1,
        "returning prompt must cover at least 1 whole block"
    );
    let src_pages: Vec<u32> = (0..hit_blocks).map(|b| 20 + b as u32).collect();
    let snap_row = 40usize;
    let seed_tokens = rendered.ids[..hit_blocks * 16].to_vec();
    let seed_pages: Vec<i32> = src_pages.iter().map(|&p| p as i32).collect();

    let harness = DualModeHarness::boot_with_rank_setup(
        DualModeHarnessOpts {
            narrow_lanes: Some(4),
            include_narrow_prefill: true,
            embed_narrow_graphs: true,
            max_batch: 4,
            continuous: true,
            mtp: true,
            decode_ms: 0,
            page_tokens: 16,
        },
        false,
        move |rank, serving| {
            if rank == 3 {
                serving.cached.push_back(make_test_cached_prefix(
                    snap_row as i64,
                    seed_tokens.clone(),
                    seed_pages.clone(),
                    16,
                ));
            }
        },
    );

    let dm = harness.world.dual_mode().expect("dual_mode world state");
    let table = harness.peer_table.as_ref().expect("peer table");
    let vram = harness.mock_vram.as_ref().expect("mock vram");

    // Stamp distinctive KV page bytes and snapshot row bytes on Rank 3!
    for (b, &pid) in src_pages.iter().enumerate() {
        for plane in 0..table.plane_count() {
            let (va, ctx, bytes) = table.kv_run_va(3, plane, pid, 1).expect("rank 3 KV page");
            vram.write_bytes(ctx, va, &vec![(0xC0 + b * 4 + plane) as u8; bytes]);
        }
    }
    let (s_va, s_ctx, s_len) = table.state_row_va(3, snap_row).expect("rank 3 snap row");
    vram.write_bytes(s_ctx, s_va, &vec![0x7Du8; s_len]);

    dm.register_parked_checkpoint(
        3,
        hit_blocks * 16,
        chain.hashes()[..hit_blocks].to_vec(),
        Vec::new(),
        src_pages,
        Some(snap_row),
    );

    let (status, _, resp_body) = http_post(harness.front_port, "/v1/chat/completions", &body_str);
    assert_eq!(status, 200, "hydrated narrow POST failed: {resp_body}");
    assert!(
        harness.world.abort_reason().is_none(),
        "world aborted: {:?}",
        harness.world.abort_reason()
    );

    let health = harness.health_json();
    assert!(
        health["dual_mode"]["checkpoint_hydrations"]
            .as_u64()
            .unwrap_or(0)
            >= 1,
        "expected checkpoint_hydrations >= 1 in /health: {health}"
    );
    assert!(
        health["dual_mode"]["p2p_bytes_transferred"]
            .as_u64()
            .unwrap_or(0)
            > 0,
        "expected hydration P2P bytes > 0 in /health: {health}"
    );

    // Verify Ranks 0, 1, 2 received Rank 3's exact snapshot row bytes (`0x7D`) via a
    // conflict-free snapshot-ring transfer row (`row >= live_end = 9`, strictly `!= state_slot`)
    // AND restored them into `live_state_row_va(r, 0)`.
    let live_end = 1 + 4 * 2; // sentinel row 0 + max_batch(4) * state_block_rows(2)
    for r in 0..3 {
        let ring_hit = (live_end..64).any(|row| {
            let (va, ctx, len) = table.state_row_va(r, row).expect("snapshot ring row");
            vram.read_bytes(ctx, va, len).iter().all(|&b| b == 0x7D)
        });
        assert!(
            ring_hit,
            "rank {r} did not receive hydrated snapshot row bytes into a snapshot-ring transfer row >= {live_end}"
        );
        let (d_va, d_ctx, _) = table.live_state_row_va(r, 0).expect("live slot 0");
        let got = vram.read_bytes(d_ctx, d_va, s_len);
        assert!(
            got.iter().all(|&b| b == 0x7D),
            "rank {r} live_state_row_va(0) did not receive restored snapshot row bytes from rank 3"
        );
    }
    harness.assert_sentinel_row0_intact();
    harness.shutdown();
}

#[test]
fn class_a_wide_only_isolation_ignores_embedded_narrow_graphs_and_omits_dual_mode_health() {
    let _serial = fuzz_gate_serial();
    // Wide-only DP4-EP4 world (`narrow_lanes: None`) whose package STILL embeds `narrow-*`
    // graphs — verifying every wide selector and live boot remains 100% Class A isolated!
    let harness = DualModeHarness::boot(DualModeHarnessOpts {
        narrow_lanes: None,
        include_narrow_prefill: true,
        embed_narrow_graphs: true,
        max_batch: 4,
        continuous: false,
        mtp: false,
        decode_ms: 0,
        page_tokens: 16,
    });

    // Direct selector-level isolation regression checks on a wide-only Serving whose
    // model contract embeds all narrow-* graphs (prefill, spec, and decode).
    let mut probe = sim4::sim::sim_serving(&SimConfig::default(), 0, &harness.world);
    install_narrow_graphs_on(&mut probe, true, true);
    probe.narrow_mtp_catalog = None;
    let (full_main, encoder_only) = probe.dp_ep_zero_live_graphs();
    assert!(
        full_main
            .as_deref()
            .is_none_or(|g| !ember_core::is_narrow_graph_name(g)),
        "wide zero-live full_main leaked narrow graph: {full_main:?}"
    );
    assert!(
        encoder_only
            .as_deref()
            .is_none_or(|g| !ember_core::is_narrow_graph_name(g)),
        "wide zero-live encoder_only leaked narrow graph: {encoder_only:?}"
    );
    if let Ok(dg) = probe.dp_ep_decode_graph(1) {
        assert!(
            !ember_core::is_narrow_graph_name(&dg),
            "wide dp_ep_decode_graph leaked narrow graph: {dg}"
        );
    }
    let mut upcast_names = Vec::new();
    let refused = std::collections::BTreeSet::new();
    probe.dp_ep_upcast_targets("prefill128", 128, true, &refused, |name, _| {
        upcast_names.push(name.to_string());
    });
    assert!(
        upcast_names
            .iter()
            .all(|g| !ember_core::is_narrow_graph_name(g)),
        "wide dp_ep_upcast_targets leaked narrow graph: {upcast_names:?}"
    );
    let exec_rows = vec![
        ember_core::ExecutionGraphRow {
            name: "packed_prefill4x512".to_string(),
            kind: "prefill".to_string(),
            sampling_mode: String::new(),
            batch_capacity: 4,
            token_capacity: 512,
            packed_token_capacity: 512,
            prefill_capacity: 512,
            draft_tokens: None,
            verify_tokens: None,
            speculation_enabled: None,
            draft_source: 0,
            confidence_width: 0,
            estimated_duration_ns: 0,
            input_bindings: Vec::new(),
            tuned_bindings: Vec::new(),
        },
        ember_core::ExecutionGraphRow {
            name: "narrow-packed_prefill4x512".to_string(),
            kind: "prefill".to_string(),
            sampling_mode: String::new(),
            batch_capacity: 4,
            token_capacity: 512,
            packed_token_capacity: 512,
            prefill_capacity: 512,
            draft_tokens: None,
            verify_tokens: None,
            speculation_enabled: None,
            draft_source: 0,
            confidence_width: 0,
            estimated_duration_ns: 0,
            input_bindings: Vec::new(),
            tuned_bindings: Vec::new(),
        },
    ];
    let wide_batches = crate::prefill_batch::BatchGraph::from_execution(&exec_rows);
    assert_eq!(wide_batches.len(), 1);
    assert_eq!(wide_batches[0].name, "packed_prefill4x512");
    let narrow_batches = crate::prefill_batch::BatchGraph::from_execution_narrow(&exec_rows);
    assert_eq!(narrow_batches.len(), 1);
    assert_eq!(narrow_batches[0].name, "narrow-packed_prefill4x512");
    let wide_seed = probe.catalogue_seed_plan();
    assert!(
        wide_seed
            .iter()
            .all(|seed| !ember_core::is_narrow_graph_name(&seed.name)),
        "wide-only catalogue_seed_plan leaked narrow graph: {:?}",
        wide_seed.iter().map(|s| &s.name).collect::<Vec<_>>()
    );

    // Live HTTP request on the wide-only 4-rank world.
    let (status, _, resp_body) = http_post(
        harness.front_port,
        "/v1/chat/completions",
        &chat_body("Class A wide-only isolation request.", 4, false),
    );
    assert_eq!(status, 200, "wide-only POST failed: {resp_body}");
    assert!(
        harness.world.abort_reason().is_none(),
        "world aborted: {:?}",
        harness.world.abort_reason()
    );

    let logs = harness.snapshot_launches();
    assert_all_four_ranks_identical(&logs, "wide_only_isolation");
    assert!(
        logs[0]
            .iter()
            .all(|(_, _, g)| !ember_core::is_narrow_graph_name(g)),
        "wide-only boot launched a narrow-* graph: {:?}",
        logs[0]
    );
    let health = harness.health_json();
    assert!(
        health.get("dual_mode").is_none(),
        "wide-only /health must omit dual_mode key: {health}"
    );
    harness.shutdown();
}

#[test]
fn dual_mode_narrow_midpoint_confidence_narrows_verifier_in_four_rank_lockstep() {
    let _serial = fuzz_gate_serial();
    // Multi-rung U245-style narrow catalog (`1x8` with `P = 2/4/8`, `4x8` with
    // `P = 8/16/32`): Rank 0 carries low tail confidence (`D0..D2` strong,
    // `D3..D6` near zero), followers carry no confidence buffer, and all 4
    // ranks must calibrate and then elect narrowed `P < 8` verifiers in lockstep!
    let harness = DualModeHarness::boot_with_rank_setup(
        DualModeHarnessOpts {
            narrow_lanes: Some(4),
            include_narrow_prefill: true,
            embed_narrow_graphs: true,
            max_batch: 8,
            continuous: true,
            mtp: true,
            decode_ms: 0,
            page_tokens: 16,
        },
        true,
        |rank, serving| {
            serving.mtp_confidence = true;
            serving.mtp_policy.adaptive = true;
            if rank == 0 {
                // High D0..D2 confidence, steep cliff at D3..D6 so after probing
                // P=2/4/8 Dinkelbach prefers P=4 over P=8.
                serving
                    .wave_ahead
                    .set_test_confidence_row(&[0.96, 0.90, 0.85, 0.02, 0.01, 0.01, 0.01]);
            }
        },
    );

    let dm = harness.world.dual_mode().expect("dual_mode world state");
    assert_eq!(
        dm.with_narrow_split_depth_for_test(|c| c.measured_total_us(1, 4)),
        None,
        "narrow SplitDepthController must start unmeasured before live narrow waves"
    );

    // Send a C1 streaming SSE request long enough to execute calibration + Dinkelbach narrowing.
    let (status, _, resp_body) = http_post(
        harness.front_port,
        "/v1/chat/completions",
        &chat_body(
            "Verify narrow midpoint confidence depth selection across four ranks.",
            32,
            true,
        ),
    );
    assert_eq!(status, 200, "narrow midpoint SSE POST failed: {resp_body}");
    assert!(
        resp_body.contains("data: [DONE]"),
        "narrow midpoint SSE missed [DONE]: {resp_body}"
    );
    assert!(
        harness.world.abort_reason().is_none(),
        "world aborted during narrow midpoint wave: {:?}",
        harness.world.abort_reason()
    );

    let logs = harness.snapshot_launches();
    assert_all_four_ranks_identical(&logs, "narrow_midpoint_confidence");
    assert!(
        logs[0]
            .iter()
            .any(|(_, _, g)| g == "narrow-packed-proposal1x8-drafts7"),
        "expected narrow-packed-proposal1x8-drafts7 launches, got {:?}",
        logs[0]
    );
    assert!(
        logs[0]
            .iter()
            .any(|(_, _, g)| g == "narrow-packed-verify1x8-drafts7-tokens2"),
        "expected narrowed tokens2 verifier during calibration/selection, got {:?}",
        logs[0]
    );
    assert!(
        logs[0]
            .iter()
            .any(|(_, _, g)| g == "narrow-packed-verify1x8-drafts7-tokens4"),
        "expected narrowed tokens4 verifier selected from Rank 0 confidence, got {:?}",
        logs[0]
    );

    // Verify the live 4-rank narrow waves actually recorded steady timing samples
    // into `SplitDepthController` (`None -> Some(measured)`) and switched
    // `estimated_total_us(1, 4)` off its cold prior. Asserting `measured_total_us`
    // avoids wall-clock flakiness when CI host contention happens to land near
    // the cold prior (`6860.0 us`).
    let measured_after = dm
        .with_narrow_split_depth_for_test(|c| c.measured_total_us(1, 4))
        .expect("narrow SplitDepthController must record steady (1, 4) timing samples during live narrow waves");
    assert!(
        measured_after > 0.0 && measured_after.is_finite(),
        "expected finite positive measured narrow timing, got {measured_after}"
    );
    let after_est = dm.narrow_split_estimated_total_us(1, 4);
    assert!(
        (after_est - measured_after).abs() < 1e-6,
        "narrow SplitDepthController estimate ({after_est}) must match learned measured_total_us ({measured_after})"
    );
    // Deterministic prior-vs-learned check on a fixed injected sample (immune
    // to host scheduling contention).
    let mut det_ctrl = crate::mtp_serve::split_depth::SplitDepthController::new();
    let cold_prior = det_ctrl.estimated_total_us(1, 4);
    det_ctrl.observe_round(1, 4, 200, 10, 800, true, 4, &[]);
    let learned_fixed = det_ctrl.estimated_total_us(1, 4);
    assert!(
        (learned_fixed - 1_010.0).abs() < 1e-6 && (learned_fixed - cold_prior).abs() > 1_000.0,
        "SplitDepthController must learn deterministic round samples: prior={cold_prior}, learned={learned_fixed}"
    );

    // Verify `build_narrow_graph_menu` respects `max_verification_tokens`.
    let mut probe = sim4::sim::sim_serving(&SimConfig::default(), 0, &harness.world);
    install_narrow_graphs_with_rungs(&mut probe, true, true, true);
    probe.mtp_policy.max_verification_tokens = 16;
    let menu = probe.build_narrow_graph_menu();
    assert!(
        menu.split_pairs.iter().all(|e| e.packed <= 16),
        "narrow menu must honor max_verification_tokens=16: {:?}",
        menu.split_pairs
    );
    assert!(
        menu.split_pairs
            .iter()
            .any(|e| e.verify_graph == "narrow-packed-verify4x8-drafts7-tokens16"),
        "expected tokens16 retained under cap=16: {:?}",
        menu.split_pairs
    );
    assert!(
        !menu
            .split_pairs
            .iter()
            .any(|e| e.verify_graph == "narrow-packed-verify4x8-drafts7-tokens32"),
        "expected tokens32 filtered out under cap=16: {:?}",
        menu.split_pairs
    );

    harness.assert_sentinel_row0_intact();
    harness.shutdown();
}

#[test]
fn dual_mode_same_rank_multi_lane_c8_narrow_and_burst_return_has_zero_lane_id_collisions() {
    let _serial = fuzz_gate_serial();
    // P0-1 / P0-2 / P0-3 regression: 8 concurrent requests across 4 ranks force
    // multiple concurrent lanes onto the SAME rank (all starting at fresh per-slot
    // generation 1!). `Live.lane_uid` guarantees globally unique `dual_mode_lane_id`s,
    // unenrolled Narrow joins defer local `init*` until `NarrowJoin` assigns disjoint
    // narrow slots, and bursting to C12 -> Wide -> Narrow return stays collision-free.
    let harness = DualModeHarness::boot(DualModeHarnessOpts {
        narrow_lanes: Some(8),
        include_narrow_prefill: true,
        embed_narrow_graphs: true,
        max_batch: 8,
        continuous: true,
        mtp: true,
        decode_ms: 4,
        page_tokens: 16,
    });

    let port = harness.front_port;
    // Phase 1: C8 concurrent SSE requests (<= narrow cap 8, 2 lanes per rank!).
    let c8_handles: Vec<_> = (0..8)
        .map(|i| {
            std::thread::spawn(move || {
                http_post(
                    port,
                    "/v1/chat/completions",
                    &chat_body(
                        &format!("Same-rank multi-lane narrow request {i} across page boundaries."),
                        20,
                        true,
                    ),
                )
            })
        })
        .collect();
    for (i, h) in c8_handles.into_iter().enumerate() {
        let (st, _, resp) = h.join().expect("C8 narrow thread");
        assert_eq!(st, 200, "C8 narrow lane {i} failed: {resp}");
        assert!(
            resp.contains("data: [DONE]"),
            "C8 narrow lane {i} missing [DONE]: {resp}"
        );
    }

    assert!(
        harness.world.abort_reason().is_none(),
        "world aborted on C8 same-rank narrow wave: {:?}",
        harness.world.abort_reason()
    );
    let after_c8 = harness.snapshot_launches();
    assert_all_four_ranks_identical(&after_c8, "c8_same_rank_narrow");
    assert!(
        after_c8[0]
            .iter()
            .all(|(_, _, g)| ember_core::is_narrow_graph_name(g)),
        "expected ONLY narrow-* graphs during C8 <= narrow_cap=8, got {:?}",
        after_c8[0]
    );

    // Phase 2: Burst past cap=8 with 2 long streams + 10 short requests (C12 -> Wide -> Narrow).
    let long_handles: Vec<_> = (0..2)
        .map(|i| {
            std::thread::spawn(move || {
                http_post(
                    port,
                    "/v1/chat/completions",
                    &chat_body(&format!("Long stream {i} across C12 burst."), 48, true),
                )
            })
        })
        .collect();
    std::thread::sleep(Duration::from_millis(15));
    let burst_handles: Vec<_> = (0..10)
        .map(|i| {
            std::thread::spawn(move || {
                http_post(
                    port,
                    "/v1/chat/completions",
                    &chat_body(&format!("C12 burst short request {i}."), 2, false),
                )
            })
        })
        .collect();
    for (i, h) in burst_handles.into_iter().enumerate() {
        let (st, _, resp) = h.join().expect("C12 burst thread");
        assert_eq!(st, 200, "C12 burst lane {i} failed: {resp}");
    }
    for (i, h) in long_handles.into_iter().enumerate() {
        let (st, _, resp) = h.join().expect("C12 long thread");
        assert_eq!(st, 200, "C12 long lane {i} failed: {resp}");
        assert!(
            resp.contains("data: [DONE]"),
            "C12 long lane {i} dropped stream: {resp}"
        );
    }

    assert!(
        harness.world.abort_reason().is_none(),
        "world aborted on C12 burst-and-return: {:?}",
        harness.world.abort_reason()
    );
    let logs = harness.snapshot_launches();
    assert_all_four_ranks_identical(&logs, "c8_and_c12_burst_return");
    harness.assert_sentinel_row0_intact();
    harness.shutdown();
}

#[test]
fn dual_mode_narrow_mirror_prelaunch_kv_growth_and_pool_exhaustion_widens_cleanly() {
    use crate::dual_mode::live::{
        dual_mode_lane_id, DualModeLaneReport, DualModeRankReport, DualModeStepDecision,
        NarrowGraphMenu,
    };
    use crate::dual_mode::runtime::DualModeWorldState;
    use crate::dual_mode::{DualModePolicy, TransitionReason};
    use crate::serve::dp_ep_wave::dual_mode_step::{DualModeEpochState, LiveMirror};
    use std::collections::BTreeSet;

    let world = crate::rank_group::RankWorld::new(vec![0, 1, 2, 3]).expect("4-rank world");
    let contract = ember_core::ParallelismContract::dp_ep(
        4,
        ember_core::EpCodec::Mxfp8,
        ember_core::EpCodec::Mxfp8,
        ember_core::EpExpertLayout::Interleaved,
        false,
    )
    .expect("DP4-EP4 contract")
    .with_dp_ep_narrow_lanes(4)
    .expect("narrow cap");
    world
        .install_parallelism(contract)
        .expect("install parallelism");

    // 1. Pre-launch lookahead growth on an EXACT page boundary (`consumed = 16`,
    // `page_tokens = 16`, `draft_tokens = 7` -> `lookahead = 8`, `needed = ceil(24/16) = 2`).
    let mut serving = sim4::sim::sim_serving(
        &SimConfig {
            page_tokens: 16,
            ..SimConfig::default()
        },
        1,
        &world,
    );
    serving.page_tokens = 16;
    serving.mtp_policy.draft_tokens = 7;
    serving.kv_pool = Some(ember_core::page_pool::PagePool::new(1));

    let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
        4, 4,
    )));
    let mut epoch = DualModeEpochState::new(Arc::clone(&dm), NarrowGraphMenu::default());
    let lane_id = dual_mode_lane_id(0, 7);
    epoch.mirrors.insert(
        lane_id,
        LiveMirror {
            state_slot: 1,
            generation: 1,
            ids: Arc::new((0..16u32).collect()),
            sampling: ember_core::stage::Sampling::default(),
            budget: 32,
            eos_count: 0,
            consumed_tokens: 16,
            pending_token: 42,
            pages: vec![5],
            page_leases: vec![None],
            pinned_blocks: Vec::new(),
            prompt_blocks: Arc::from([]),
            block_digests: Vec::new(),
            grammar_mask: None,
        },
    );

    // Pool has 1 free page: grows `pages` from 1 -> 2 BEFORE launch!
    assert!(
        !serving.grow_narrow_mirror_pages(&mut epoch),
        "1 free page suffices to grow from 1 -> 2 pages before launch"
    );
    assert_eq!(epoch.mirrors[&lane_id].pages.len(), 2);
    assert_eq!(
        epoch.mirrors[&lane_id]
            .page_leases
            .iter()
            .filter(|l| l.is_some())
            .count(),
        1
    );

    // Advance mirror to next page boundary (`consumed = 32`, `needed = ceil(40/16) = 3`)
    // when pool has 0 free pages -> returns `mirror_kv_exhausted = true`!
    epoch.mirrors.get_mut(&lane_id).unwrap().consumed_tokens = 32;
    assert!(
        serving.grow_narrow_mirror_pages(&mut epoch),
        "exhausted PagePool must signal mirror_kv_exhausted instead of launching OOB"
    );
    assert_eq!(epoch.mirrors[&lane_id].pages.len(), 2);

    // 2. Feeding `mirror_kv_exhausted = true` from rank 1 into 4-rank `agree_step`
    // cleanly emits `WidenImmediate { reason: PeerHeadroomExhausted }` (0 B, 0 ms)!
    let empty_cached = Arc::new(BTreeSet::new());
    let menu = Arc::new(NarrowGraphMenu::default());
    let epoch_sync = world.dp_ep_epoch_sync();
    let decisions: Vec<_> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..4usize)
            .map(|r| {
                let dm = Arc::clone(&dm);
                let empty_cached = Arc::clone(&empty_cached);
                let menu = Arc::clone(&menu);
                let epoch_sync = Arc::clone(&epoch_sync);
                scope.spawn(move || {
                    let lanes = if r == 0 {
                        vec![DualModeLaneReport {
                            lane_id,
                            owner_rank: 0,
                            slot: 0,
                            narrow_slot: Some(0),
                            generation: 1,
                            consumed_tokens: 32,
                            pending_token: Some(42),
                            penalties_active: false,
                            block_digests: Arc::from([]),
                            page_ids: vec![1, 2],
                            is_prefill: false,
                            next_narrow_prefill: None,
                            next_narrow_resume: None,
                            next_wide_prefill_graph: None,
                            mirrored_on_peers: true,
                            is_spec_ready: true,
                            is_dense_ready: false,
                            spec_ceiling: 8,
                            width_one: false,
                            mask: None,
                            sampling: Some(ember_core::stage::Sampling::default()),
                            budget: 32,
                            eos_count: 0,
                            grammar_mask: None,
                        }]
                    } else {
                        Vec::new()
                    };
                    let report = DualModeRankReport {
                        rank: r,
                        generation: 1,
                        world_step: 1,
                        continuous: true,
                        pages_per_rank: 128,
                        free_pages: if r == 1 { 0 } else { 64 },
                        slot_capacity: 8,
                        page_tokens: 16,
                        active_pages: if r == 0 { 2 } else { 0 },
                        cached_blocks: empty_cached,
                        lanes,
                        narrow_menu: menu,
                        mirror_kv_exhausted: r == 1,
                        ..Default::default()
                    };
                    dm.agree_step(r, report, epoch_sync).expect("agree_step")
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("join"))
            .collect()
    });
    for dec in &decisions {
        assert!(
            matches!(
                dec.as_ref(),
                DualModeStepDecision::WidenImmediate {
                    reason: TransitionReason::PeerHeadroomExhausted,
                    ..
                }
            ),
            "expected WidenImmediate(PeerHeadroomExhausted), got {dec:?}"
        );
    }
}

#[test]
fn dual_mode_narrow_resume_and_twin_selectors_never_pick_narrow_and_classify_collective() {
    // P0-5 regression: even when `narrow-resume1` / `narrow-restore1` / `narrow-init1` /
    // `narrow-snapshot1` appear BEFORE their wide twins in `ModelContract.graphs`,
    // every wide twin selector MUST ignore `narrow-*` names, and DP-EP collective
    // classification MUST treat EVERY `narrow-*` graph (including `narrow-resume1`)
    // as a collective graph (never rank-local!).
    let world = crate::rank_group::RankWorld::new(vec![0, 1, 2, 3]).expect("4-rank world");
    let mut serving = sim4::sim::sim_serving(&SimConfig::default(), 0, &world);
    serving.contracts.model.graphs.clear();
    for (name, kind) in [
        ("narrow-init1", crate::contract_stage::kind::INIT),
        ("narrow-restore1", crate::contract_stage::kind::RESTORE),
        ("narrow-resume1", crate::contract_stage::kind::RESUME),
        ("narrow-snapshot1", crate::contract_stage::kind::SNAPSHOT),
        ("init1", crate::contract_stage::kind::INIT),
        ("restore1", crate::contract_stage::kind::RESTORE),
        ("resume1", crate::contract_stage::kind::RESUME),
        ("snapshot1", crate::contract_stage::kind::SNAPSHOT),
    ] {
        serving
            .contracts
            .model
            .graphs
            .push(synthetic_graph(name, kind, 2));
    }
    let model = &serving.contracts.model;

    assert_eq!(
        crate::contract_stage::restore_graph_name(model).as_deref(),
        Some("restore1")
    );
    assert_eq!(
        crate::contract_stage::resume_graph_name(model).as_deref(),
        Some("resume1")
    );
    assert_eq!(
        crate::contract_stage::smallest_twin(&model.graphs, crate::contract_stage::kind::INIT)
            .as_deref(),
        Some("init1")
    );
    assert_eq!(
        crate::contract_stage::smallest_twin(&model.graphs, crate::contract_stage::kind::RESTORE)
            .as_deref(),
        Some("restore1")
    );
    assert_eq!(
        crate::contract_stage::smallest_twin(&model.graphs, crate::contract_stage::kind::RESUME)
            .as_deref(),
        Some("resume1")
    );
    assert_eq!(
        crate::contract_stage::smallest_twin(&model.graphs, crate::contract_stage::kind::SNAPSHOT)
            .as_deref(),
        Some("snapshot1")
    );

    assert!(
        serving.is_dp_ep_collective_graph("narrow-resume1"),
        "narrow-resume1 must be collective (4-GPU TP-attention + EP-MoE), never rank-local"
    );
    assert!(serving.is_dp_ep_collective_graph("narrow-prefill128"));
    assert!(serving.is_dp_ep_collective_graph("narrow-packed-verify1x8-drafts7-tokens8"));
    assert!(!serving.is_dp_ep_collective_graph("resume1"));
    assert!(!serving.is_dp_ep_collective_graph("restore1"));
    assert!(!serving.is_dp_ep_collective_graph("init1"));
    assert!(!serving.is_dp_ep_collective_graph("snapshot1"));
}

#[test]
fn dual_mode_slot_epochs_strictly_monotonic_across_wide_narrow_widen_and_rejoin() {
    // P0-3 regression: device `_admission_validate` requires strictly increasing
    // `epoch > Generation[slot]` across Wide admissions, in-place `Wide -> Narrow`
    // Phase-2c `restore*`, `WidenImmediate` post-narrow Wide admissions on ANY rank,
    // and subsequent `NarrowJoin` epochs — while pure Wide worlds remain Class A isolated.
    let dm_world = crate::rank_group::RankWorld::new(vec![0, 1, 2, 3]).expect("4-rank world");
    let dm_contract = ember_core::ParallelismContract::dp_ep(
        4,
        ember_core::EpCodec::Mxfp8,
        ember_core::EpCodec::Mxfp8,
        ember_core::EpExpertLayout::Interleaved,
        false,
    )
    .expect("DP4-EP4")
    .with_dp_ep_narrow_lanes(4)
    .expect("narrow");
    dm_world
        .install_parallelism(dm_contract)
        .expect("install dual-mode");
    let dm = dm_world.dual_mode().expect("dual_mode");

    let mut s0 = sim4::sim::sim_serving(&SimConfig::default(), 0, &dm_world);
    let mut s1 = sim4::sim::sim_serving(&SimConfig::default(), 1, &dm_world);

    let g1 = s0.next_generation(0);
    assert_eq!(g1, 1);
    // In-place `Wide -> Narrow` `restore*` on slot 0 MUST strictly exceed `g1`.
    let g2 = dm.alloc_slot_epoch(0, g1);
    assert!(g2 > g1, "restore epoch {g2} must strictly exceed {g1}");
    s0.record_slot_epoch(0, g2);
    s1.record_slot_epoch(0, g2);
    // After `WidenImmediate`, rank 1 admits a new Wide request on slot 0: must exceed `g2`!
    let g3 = s1.next_generation(0);
    assert!(
        g3 > g2,
        "post-narrow Wide epoch {g3} must strictly exceed {g2}"
    );
    // Subsequent `NarrowJoin` on slot 0 must strictly exceed `g3`!
    let g4 = dm.alloc_slot_epoch(0, 0);
    assert!(
        g4 > g3,
        "subsequent NarrowJoin epoch {g4} must strictly exceed {g3}"
    );

    // Class A isolation: wide-only world keeps independent per-rank per-slot counters.
    let wide_world = crate::rank_group::RankWorld::new(vec![0, 1, 2, 3]).expect("wide world");
    let wide_contract = ember_core::ParallelismContract::dp_ep(
        4,
        ember_core::EpCodec::Mxfp8,
        ember_core::EpCodec::Mxfp8,
        ember_core::EpExpertLayout::Interleaved,
        false,
    )
    .expect("wide DP4-EP4");
    wide_world
        .install_parallelism(wide_contract)
        .expect("install wide");
    let mut w0 = sim4::sim::sim_serving(&SimConfig::default(), 0, &wide_world);
    let mut w1 = sim4::sim::sim_serving(&SimConfig::default(), 1, &wide_world);
    assert_eq!(w0.next_generation(0), 1);
    assert_eq!(w1.next_generation(0), 1);
    assert_eq!(w0.next_generation(0), 2);
}

#[test]
fn dual_mode_post_burst_idle_resets_to_narrow_for_immediate_c1_narrow_dispatch() {
    let _serial = fuzz_gate_serial();
    // Gap 3 regression: after a C4 burst widens to `Wide` (`narrow_lanes = 2`) and
    // drains completely to idle (`Done`), the controller MUST snap back to `Narrow`
    // (`0 B, 0 ms`) so the very next C1 request runs 100% in `Narrow` with zero Wide
    // prefill / dwell rounds!
    let harness = DualModeHarness::boot(DualModeHarnessOpts {
        narrow_lanes: Some(2),
        include_narrow_prefill: true,
        embed_narrow_graphs: true,
        max_batch: 8,
        continuous: true,
        mtp: true,
        decode_ms: 8,
        page_tokens: 16,
    });

    let port = harness.front_port;
    let burst: Vec<_> = (0..4)
        .map(|i| {
            std::thread::spawn(move || {
                http_post(
                    port,
                    "/v1/chat/completions",
                    &chat_body(&format!("Post-burst idle reset request {i}."), 4, false),
                )
            })
        })
        .collect();
    for (i, h) in burst.into_iter().enumerate() {
        let (st, _, resp) = h.join().expect("burst thread");
        assert_eq!(st, 200, "burst request {i} failed: {resp}");
    }

    // Wait for the epoch to reach idle (`Done`) and reset to `narrow`.
    wait_until("post-burst idle reset to narrow", || {
        harness.health_json()["dual_mode"]["active_mode"] == "narrow"
    });
    let health_idle = harness.health_json();
    assert!(
        health_idle["dual_mode"]["stats"]["narrow_to_wide"]
            .as_u64()
            .unwrap_or(0)
            >= 1,
        "burst must have widened first: {health_idle}"
    );
    let log_len_before_c1 = harness.snapshot_launches()[0].len();

    // Send a single follow-up C1 request: EVERY graph launched for it MUST be `narrow-*`!
    let (st, _, resp) = http_post(
        port,
        "/v1/chat/completions",
        &chat_body("Follow-up C1 request right after idle reset.", 6, false),
    );
    assert_eq!(st, 200, "follow-up C1 failed: {resp}");
    assert!(
        harness.world.abort_reason().is_none(),
        "world aborted: {:?}",
        harness.world.abort_reason()
    );
    let logs = harness.snapshot_launches();
    assert_all_four_ranks_identical(&logs, "post_burst_idle_c1");
    let c1_slice = &logs[0][log_len_before_c1..];
    assert!(!c1_slice.is_empty(), "expected launches for follow-up C1");
    assert!(
        c1_slice
            .iter()
            .all(|(_, _, g)| ember_core::is_narrow_graph_name(g)),
        "expected ONLY narrow-* graphs on post-idle C1, got {c1_slice:?}"
    );
    harness.assert_sentinel_row0_intact();
    harness.shutdown();
}

#[test]
fn dual_mode_delayed_shared_prefix_turn_after_idle_reset_hydrates_disjoint_snapshot_row() {
    let _serial = fuzz_gate_serial();
    // Regression for CI flake in `dual_mode_post_burst_idle_resets_to_narrow_*`
    // (run 7183): when 3 burst requests finish and reset to Narrow before a 4th
    // request with a shared whole-block prefix arrives, the parked snapshot row
    // on the source rank must lie above live state rows (`prefix_slot != state_slot`).
    let harness = DualModeHarness::boot(DualModeHarnessOpts {
        narrow_lanes: Some(2),
        include_narrow_prefill: true,
        embed_narrow_graphs: true,
        max_batch: 8,
        continuous: true,
        mtp: true,
        decode_ms: 8,
        page_tokens: 16,
    });

    let port = harness.front_port;
    let first_three: Vec<_> = (0..3)
        .map(|i| {
            std::thread::spawn(move || {
                http_post(
                    port,
                    "/v1/chat/completions",
                    &chat_body(&format!("Post-burst idle reset request {i}."), 4, false),
                )
            })
        })
        .collect();
    for (i, h) in first_three.into_iter().enumerate() {
        let (st, _, resp) = h.join().expect("burst thread");
        assert_eq!(st, 200, "burst request {i} failed: {resp}");
    }
    wait_until("post-burst idle reset to narrow", || {
        harness.health_json()["dual_mode"]["active_mode"] == "narrow"
    });
    harness.world.wait_for_dp_ep_leases_to_drain();

    // 4th request shares the leading 2 whole 16-token blocks with requests 0..3.
    let (st, _, resp) = http_post(
        port,
        "/v1/chat/completions",
        &chat_body("Post-burst idle reset request 3.", 4, false),
    );
    assert_eq!(
        st,
        200,
        "delayed shared-prefix request failed: {resp} (abort={:?})",
        harness.world.abort_reason()
    );
    assert!(
        harness.world.abort_reason().is_none(),
        "world aborted: {:?}",
        harness.world.abort_reason()
    );
    let health = harness.health_json();
    assert!(
        health["dual_mode"]["checkpoint_hydrations"]
            .as_u64()
            .unwrap_or(0)
            >= 1,
        "delayed shared-prefix request must exercise checkpoint hydration: {health}"
    );
    harness.assert_sentinel_row0_intact();
    harness.shutdown();
}

#[test]
fn dual_mode_cached_page_bind_pins_and_unpins_readers_and_exact_continue_sync_safety() {
    use crate::dual_mode::live::NarrowGraphMenu;
    use crate::dual_mode::runtime::DualModeWorldState;
    use crate::dual_mode::{
        plan_checkpoint_hydration, DualModePolicy, ParkedCheckpoint, TransferGeometry,
    };
    use crate::prefix_cache::{PackageIdentity, PrefixIdentity, RenderIdentity, StateArm};
    use crate::serve::cache::CachedPrefix;
    use crate::serve::dp_ep_wave::dual_mode_step::DualModeEpochState;
    use std::collections::BTreeSet;

    let world = crate::rank_group::RankWorld::new(vec![0, 1, 2, 3]).expect("4-rank world");
    let mut serving = sim4::sim::sim_serving(
        &SimConfig {
            page_tokens: 16,
            ..SimConfig::default()
        },
        0,
        &world,
    );
    serving.page_tokens = 16;

    let make_cached = |slot: i64, seq: u64, tokens: Vec<u32>, pages: Vec<i32>| CachedPrefix {
        key: PackageIdentity::new(PrefixIdentity {
            tokens: tokens.into(),
            render: RenderIdentity {
                style: 0,
                thinking: false,
            },
            images: Vec::new(),
            page_tokens: 16,
        }),
        slot,
        page_base: 0,
        stored_pages: pages.len(),
        page_count: pages.len(),
        pages,
        lease: None,
        snapshot_pages: 0..0,
        in_use: false,
        shared_readers: 0,
        row_reuse_inflight: false,
        poisoned: false,
        host_origin: None,
        writer: None,
        seq,
        last_used: seq,
        last_active_ms: 0,
        arm: StateArm::Speculative,
        chain: None,
        link: None,
    };

    let t_aligned: Vec<u32> = (0..32u32).map(|i| 100 + i).collect();
    let t_exact_continue: Vec<u32> = (0..37u32).map(|i| 400 + i).collect();
    let t_evicted: Vec<u32> = (0..32u32).map(|i| 700 + i).collect();

    serving
        .cached
        .push_back(make_cached(10, 1, t_aligned.clone(), vec![20, 21]));
    // Non-page-aligned `--exact-continue` entry (37 tokens, 2 whole pages): MUST be skipped!
    serving
        .cached
        .push_back(make_cached(11, 2, t_exact_continue, vec![30, 31]));
    serving
        .cached
        .push_back(make_cached(12, 3, t_evicted.clone(), vec![40, 41]));

    let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
        4, 4,
    )));
    let mut epoch = DualModeEpochState::new(Arc::clone(&dm), NarrowGraphMenu::default());
    serving.sync_parked_checkpoints_to_dual_mode(&mut epoch);

    // 1. Reader pinning via `pin_cached_block` / `release_cached_pins` protects `CachedPrefix`
    // against eviction while `PeerCachedPageBind` references it, and unpins symmetrically.
    let chain_aligned = BlockChain::new(16, [0u8; 32], &t_aligned);
    let d0 = chain_aligned.hashes()[0];
    let (pid0, slot0) = serving
        .pin_cached_block(&epoch, d0)
        .expect("block 0 must resolve and pin");
    assert_eq!((pid0, slot0), (20, 10));
    assert!(serving.cached[0].in_use);
    assert_eq!(serving.cached[0].shared_readers, 0);
    let (pid0_b, slot0_b) = serving
        .pin_cached_block(&epoch, d0)
        .expect("second reader pin");
    assert_eq!((pid0_b, slot0_b), (20, 10));
    assert!(serving.cached[0].in_use);
    assert_eq!(serving.cached[0].shared_readers, 1);
    serving.release_cached_pins(&[slot0]);
    assert!(serving.cached[0].in_use);
    assert_eq!(serving.cached[0].shared_readers, 0);
    serving.release_cached_pins(&[slot0_b]);
    assert!(!serving.cached[0].in_use);
    assert_eq!(serving.cached[0].shared_readers, 0);

    // 2. Evicting entry 12 and re-syncing prunes its parked checkpoint from `DualModeWorldState`!
    serving.cached.retain(|e| e.slot != 12);
    serving.sync_parked_checkpoints_to_dual_mode(&mut epoch);

    // Query hydration for `t_evicted` (32 tokens + 4 suffix) -> must NOT match evicted entry,
    // and skipped `--exact-continue` entry 11 must NEVER cause `InconsistentLanePages`!
    let mut query_evicted = t_evicted;
    query_evicted.extend(900..904);
    let q_evicted_chain = BlockChain::new(16, [0u8; 32], &query_evicted);
    let empty_peers = vec![BTreeSet::new(); 4];
    let geom = TransferGeometry {
        page_tokens: 16,
        ..Default::default()
    };
    let hit_evicted = dm
        .lookup_parked_hydration(
            q_evicted_chain.hashes(),
            query_evicted.len(),
            Some(&query_evicted),
            4,
            &empty_peers,
            &[64; 4],
            geom,
            false,
        )
        .expect(
            "exact-continue entry validates cleanly so lookup_parked_hydration never errors InconsistentLanePages",
        );
    assert!(hit_evicted.is_none());
    // Meanwhile, surviving aligned entry 10 still hydrates cleanly!
    let mut query_aligned = t_aligned.clone();
    query_aligned.extend(950..954);
    let q_aligned_chain = BlockChain::new(16, [0u8; 32], &query_aligned);
    let (hit_aligned, hit_row) = dm
        .lookup_parked_hydration(
            q_aligned_chain.hashes(),
            query_aligned.len(),
            Some(&query_aligned),
            4,
            &empty_peers,
            &[64; 4],
            geom,
            false,
        )
        .expect("lookup surviving entry")
        .expect("surviving aligned entry 10 must hydrate");
    assert_eq!(hit_aligned.hit_blocks, 2);
    assert_eq!(hit_row, Some(10));

    // 3. Sealed snapshot-row truncation guard: a 2-block checkpoint (`32` tokens,
    // `has_snapshot_row: true`) MUST NOT match a 1-block prefix divergence (`16` tokens),
    // and MUST match a full 2-block prefix (`36` tokens).
    let sealed_cp = ParkedCheckpoint {
        checkpoint_id: 1,
        owner_rank: 0,
        parked_tokens: 32,
        block_digests: chain_aligned.hashes().to_vec(),
        tail_tokens: Vec::new(),
        page_ids: vec![20, 21],
        has_snapshot_row: true,
    };
    let mut diverged_after_1 = t_aligned[..16].to_vec();
    diverged_after_1.extend(5000..5020);
    let div_chain = BlockChain::new(16, [0u8; 32], &diverged_after_1);
    let trunc_hit = plan_checkpoint_hydration(
        div_chain.hashes(),
        diverged_after_1.len(),
        std::slice::from_ref(&sealed_cp),
        4,
        &empty_peers,
        &[64; 4],
        geom,
    )
    .expect("no error");
    assert!(
        trunc_hit.is_none(),
        "must NEVER truncate a sealed SWA/DSpark snapshot_row to 1 block"
    );

    let mut full_match = t_aligned;
    full_match.extend(6000..6004);
    let full_chain = BlockChain::new(16, [0u8; 32], &full_match);
    let ok_hit = plan_checkpoint_hydration(
        full_chain.hashes(),
        full_match.len(),
        std::slice::from_ref(&sealed_cp),
        4,
        &empty_peers,
        &[64; 4],
        geom,
    )
    .expect("no error")
    .expect("exact 2-block match with suffix must hydrate");
    assert_eq!(ok_hit.hit_blocks, 2);
    assert_eq!(ok_hit.hit_tokens, 32);
}

#[test]
fn dual_mode_narrow_owner_local_prefix_hydration_and_exact_resume_routing() {
    use crate::dual_mode::live::{
        dual_mode_lane_id, DualModeRankReport, DualModeStepDecision, NarrowGraphMenu,
        NarrowJoinAnnouncement,
    };
    use crate::dual_mode::runtime::DualModeWorldState;
    use crate::dual_mode::DualModePolicy;
    use std::collections::BTreeSet;

    // P0-6 / P0-5 regression:
    // 1. When owner rank 0 hits an owner-local prefix (32 tokens, snapshot row 40,
    //    pages [10, 11]), `decide_dual_mode_step` plans owner-to-peer hydration onto
    //    ranks 1..3 (reusing any block already cached on a peer via `cached_page_binds`).
    // 2. When owner rank 0 hits an `owner_exact_resume` (100% prompt match),
    //    `NarrowJoin` skips hydration (`hydration: None`) so the owner runs `restore*`+`resume*`
    //    and then mirrors onto followers via `NarrowMirrorSingleLane`.
    let world = crate::rank_group::RankWorld::new(vec![0, 1, 2, 3]).expect("4-rank world");
    let epoch_sync = world.dp_ep_epoch_sync();
    let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
        4, 4,
    )));
    let prompt: Vec<u32> = (0..40u32).map(|i| 200 + i).collect();
    let chain = BlockChain::new(16, [0u8; 32], &prompt);
    let b0 = chain.hashes()[0];
    let lane_local = dual_mode_lane_id(0, 101);
    let lane_exact = dual_mode_lane_id(2, 202);
    let menu = Arc::new(NarrowGraphMenu::default());

    let decisions: Vec<_> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..4usize)
            .map(|r| {
                let dm = Arc::clone(&dm);
                let menu = Arc::clone(&menu);
                let epoch_sync = Arc::clone(&epoch_sync);
                let prompt = prompt.clone();
                let prompt_blocks: Arc<[_]> = Arc::from(chain.hashes().to_vec());
                scope.spawn(move || {
                    let mut cached = BTreeSet::new();
                    if r == 1 {
                        // Rank 1 already caches block 0 locally!
                        cached.insert(b0);
                    }
                    let mut new_joins = Vec::new();
                    if r == 0 {
                        new_joins.push(NarrowJoinAnnouncement {
                            lane_id: lane_local,
                            owner_rank: 0,
                            owner_local_slot: 0,
                            generation: 1,
                            prompt_tokens: Arc::new(prompt),
                            prompt_blocks,
                            sampling: ember_core::stage::Sampling::default(),
                            budget: 32,
                            eos_count: 0,
                            penalties_active: false,
                            is_mtp: true,
                            grammar_mask: None,
                            has_narrow_prefill: true,
                            owner_local_prefix_len: 32,
                            owner_local_snapshot_row: Some(40),
                            owner_local_prefix_pages: vec![10, 11],
                            owner_exact_resume: false,
                        });
                    } else if r == 2 {
                        new_joins.push(NarrowJoinAnnouncement {
                            lane_id: lane_exact,
                            owner_rank: 2,
                            owner_local_slot: 0,
                            generation: 1,
                            prompt_tokens: Arc::new(prompt),
                            prompt_blocks,
                            sampling: ember_core::stage::Sampling::default(),
                            budget: 32,
                            eos_count: 0,
                            penalties_active: false,
                            is_mtp: true,
                            grammar_mask: None,
                            has_narrow_prefill: true,
                            owner_local_prefix_len: 40,
                            owner_local_snapshot_row: Some(41),
                            owner_local_prefix_pages: vec![12, 13, 14],
                            owner_exact_resume: true,
                        });
                    }
                    let report = DualModeRankReport {
                        rank: r,
                        generation: 1,
                        world_step: 1,
                        continuous: true,
                        pages_per_rank: 128,
                        free_pages: 64,
                        slot_capacity: 8,
                        page_tokens: 16,
                        cached_blocks: Arc::new(cached),
                        new_joins,
                        narrow_menu: menu,
                        ..Default::default()
                    };
                    dm.agree_step(r, report, epoch_sync).expect("agree_step")
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("join"))
            .collect()
    });

    let DualModeStepDecision::NarrowJoin { assignments, .. } = decisions[0].as_ref() else {
        panic!("expected NarrowJoin, got {:?}", decisions[0]);
    };
    assert_eq!(assignments.len(), 2);
    let a_local = assignments
        .iter()
        .find(|a| a.announcement.lane_id == lane_local)
        .expect("local prefix assignment");
    let a_exact = assignments
        .iter()
        .find(|a| a.announcement.lane_id == lane_exact)
        .expect("exact resume assignment");
    assert_ne!(
        a_local.narrow_slot, a_exact.narrow_slot,
        "concurrent NarrowJoin assignments must get disjoint narrow slots"
    );
    assert!(a_local.narrow_generation >= 1);
    assert!(a_exact.narrow_generation >= 1);

    // Owner-local prefix hit planned owner(0) -> peers(1,2,3) hydration, with rank 1 binding b0!
    let hyd = a_local
        .hydration
        .as_ref()
        .expect("owner-local prefix hit must propagate hydration to peers");
    assert_eq!(hyd.source_rank, 0);
    assert_eq!(hyd.hit_tokens, 32);
    assert_eq!(hyd.hit_blocks, 2);
    assert_eq!(a_local.hydration_src_snapshot_row, Some(40));
    assert_eq!(hyd.prefix_reused_pages, 1);
    assert!(hyd
        .cached_page_binds
        .iter()
        .any(|b| b.dst_rank == 1 && b.block_index == 0 && b.block_digest == b0));
    assert_eq!(
        hyd.page_copies.len(),
        5,
        "ranks 1(b1), 2(b0,b1), 3(b0,b1) need 5 page copies"
    );
    assert_eq!(hyd.snapshot_copies, 3);

    // Exact-resume hit skips hydration so owner finishes `restore*`+`resume*` then mirrors.
    assert!(a_exact.hydration.is_none());
    assert!(a_exact.announcement.owner_exact_resume);
}

#[test]
fn dual_mode_narrow_packed_prefill_packs_multi_lane_arrivals_and_respects_shared_sampling() {
    let _serial = fuzz_gate_serial();
    // 1. Live 4-rank HTTP/SSE end-to-end test: install `narrow-terminal_packed_prefill4x512`
    //    (plus encoder twin `narrow-packed_prefill4x512`) into `serving.narrow_prefill_batches`
    //    and fire 4 concurrent requests; verify all 4 ranks launch the packed narrow prefill
    //    graph in lockstep instead of 4 serial single-lane narrow prefills!
    let harness = DualModeHarness::boot_with_rank_setup(
        DualModeHarnessOpts {
            narrow_lanes: Some(8),
            include_narrow_prefill: true,
            embed_narrow_graphs: true,
            max_batch: 8,
            continuous: true,
            mtp: true,
            decode_ms: 4,
            page_tokens: 16,
        },
        false,
        |_rank, serving| {
            serving.contracts.model.graphs.push(synthetic_graph(
                "narrow-terminal_packed_prefill4x512",
                crate::contract_stage::kind::TERMINAL_PREFILL,
                2,
            ));
            serving.narrow_prefill_batches = vec![crate::prefill_batch::BatchGraph {
                name: "narrow-terminal_packed_prefill4x512".to_string(),
                batch: 4,
                tokens: 512,
                max_query_tokens: 512,
                encoder_twin: Some("narrow-packed_prefill4x512".to_string()),
                speculation_enabled: Some(true),
            }];
            serving.prefill_batch = crate::prefill_batch::PrefillBatch::Auto;
        },
    );

    let port = harness.front_port;
    let barrier = Arc::new(std::sync::Barrier::new(4));
    let handles: Vec<_> = (0..4)
        .map(|i| {
            let b = Arc::clone(&barrier);
            std::thread::spawn(move || {
                b.wait();
                http_post(
                    port,
                    "/v1/chat/completions",
                    &chat_body(
                        &format!("Packed narrow prefill concurrent agent turn {i}."),
                        12,
                        true,
                    ),
                )
            })
        })
        .collect();
    for (i, h) in handles.into_iter().enumerate() {
        let (st, _, resp) = h.join().expect("packed prefill request thread");
        assert_eq!(st, 200, "packed narrow prefill lane {i} failed: {resp}");
        assert!(
            resp.contains("data: [DONE]"),
            "packed narrow prefill lane {i} missing [DONE]: {resp}"
        );
    }
    assert!(
        harness.world.abort_reason().is_none(),
        "world aborted on packed narrow prefill wave: {:?}",
        harness.world.abort_reason()
    );
    let logs = harness.snapshot_launches();
    assert_all_four_ranks_identical(&logs, "narrow_packed_prefill_c4");

    // 2. Deterministic multi-rank unit test verifying BOTH packed selection AND
    //    `prefill_shared_sampling` separation across differing temperatures/budgets.
    use crate::dual_mode::live::{
        dual_mode_lane_id, DualModeLaneReport, DualModeRankReport, DualModeStepDecision,
        NarrowGraphMenu, NarrowPrefillRungInfo,
    };
    use crate::dual_mode::runtime::DualModeWorldState;
    use crate::dual_mode::DualModePolicy;

    let world = crate::rank_group::RankWorld::new(vec![0, 1, 2, 3]).expect("world");
    let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
        4, 8,
    )));
    let menu = Arc::new(NarrowGraphMenu {
        prefill_batches: vec![crate::prefill_batch::BatchGraph {
            name: "narrow-terminal_packed_prefill4x512".to_string(),
            batch: 4,
            tokens: 512,
            max_query_tokens: 512,
            encoder_twin: Some("narrow-packed_prefill4x512".to_string()),
            speculation_enabled: Some(true),
        }],
        prefill_shared_sampling: true,
        has_narrow_prefill: true,
        ..Default::default()
    });
    let epoch_sync = world.dp_ep_epoch_sync();
    // Ranks 0 & 2 share default temp=0.7/budget=32; rank 1 has temp=0.3/budget=32; rank 3 has temp=0.7/budget=64.
    // Shared-sampling gate must pack ONLY ranks 0 & 2 together (not rank 1 or 3)!
    let decisions: Vec<_> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..4usize)
            .map(|r| {
                let dm = Arc::clone(&dm);
                let menu = Arc::clone(&menu);
                let epoch_sync = Arc::clone(&epoch_sync);
                scope.spawn(move || {
                    let mut sampling = ember_core::stage::Sampling::default();
                    if r == 1 {
                        sampling.temperature = 0.3;
                    }
                    let budget = if r == 3 { 64 } else { 32 };
                    let lane = DualModeLaneReport {
                        lane_id: dual_mode_lane_id(r, (r + 1) as u64),
                        owner_rank: r,
                        slot: r,
                        narrow_slot: Some(r),
                        generation: 1,
                        consumed_tokens: 1,
                        pending_token: None,
                        penalties_active: false,
                        sampling: Some(sampling),
                        budget,
                        eos_count: 1,
                        grammar_mask: None,
                        is_prefill: true,
                        next_narrow_prefill: Some(NarrowPrefillRungInfo {
                            graph: "narrow-terminal_prefill128".to_string(),
                            prompt_start: 0,
                            prompt_end: 64,
                            complete: true,
                            sample: true,
                            is_mtp: true,
                            packable: true,
                            chain_tail: Vec::new(),
                        }),
                        next_narrow_resume: None,
                        next_wide_prefill_graph: None,
                        mirrored_on_peers: true,
                        is_spec_ready: false,
                        is_dense_ready: false,
                        spec_ceiling: 1,
                        width_one: false,
                        mask: None,
                        block_digests: Arc::from([]),
                        page_ids: Vec::new(),
                    };
                    let report = DualModeRankReport {
                        rank: r,
                        generation: 1,
                        world_step: 1,
                        continuous: true,
                        pages_per_rank: 128,
                        free_pages: 64,
                        slot_capacity: 8,
                        page_tokens: 16,
                        lookahead_tokens: 8,
                        lanes: vec![lane],
                        narrow_menu: menu,
                        ..Default::default()
                    };
                    dm.agree_step(r, report, epoch_sync).expect("agree_step")
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("join"))
            .collect()
    });
    let DualModeStepDecision::NarrowPackedPrefill {
        graph,
        sample,
        is_mtp,
        lanes,
        ..
    } = decisions[0].as_ref()
    else {
        panic!("expected NarrowPackedPrefill, got {:?}", decisions[0]);
    };
    assert_eq!(graph, "narrow-terminal_packed_prefill4x512");
    assert!(*sample);
    assert!(*is_mtp);
    let packed_owners: Vec<usize> = lanes.iter().map(|l| l.owner_rank).collect();
    assert_eq!(
        packed_owners,
        vec![0, 2],
        "prefill_shared_sampling must pack only lanes with matching distribution & budget"
    );

    // 3. Deterministic 4-rank execution of `run_narrow_packed_prefill_step`:
    //    ranks 0 & 2 own the two packed lanes, ranks 1 & 3 hold `LiveMirror`s;
    //    all 4 ranks launch `narrow-terminal_packed_prefill4x512` in lockstep,
    //    advance owner prefill + follower mirror consumption, and sync `pending_token`.
    let DualModeStepDecision::NarrowPackedPrefill {
        graph: packed_graph,
        sample: packed_sample,
        lanes: packed_lanes,
        fingerprint: packed_fp,
        ..
    } = decisions[0].as_ref()
    else {
        unreachable!()
    };
    let (mirror_consumed_r1, owner_done_prefill_r0, r0_launches, r1_launches) =
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..4usize)
                .map(|r| {
                    let dm = Arc::clone(&dm);
                    let world = Arc::clone(&world);
                    let packed_graph = packed_graph.as_str();
                    let packed_lanes = packed_lanes.as_slice();
                    let packed_fp = *packed_fp;
                    scope.spawn(move || {
                        let mut s = sim4::sim::sim_serving(
                            &SimConfig {
                                page_tokens: 16,
                                ..SimConfig::default()
                            },
                            r,
                            &world,
                        );
                        s.generation = 1;
                        s.contracts.model.graphs.push(synthetic_graph(
                            "narrow-terminal_packed_prefill4x512",
                            crate::contract_stage::kind::TERMINAL_PREFILL,
                            2,
                        ));
                        let launches = Arc::new(Mutex::new(Vec::<LaunchRecord>::new()));
                        let hooks = Hooks {
                            world: Arc::clone(&world),
                            rank: r,
                            ordinal: 0,
                            launches: Arc::clone(&launches),
                            prefill_delay: Duration::ZERO,
                            decode_delay: Arc::new(|_| Duration::ZERO),
                            refuse_next_state: std::cell::Cell::new(false),
                            perturbation: None,
                            perturb_calls: std::cell::Cell::new(0),
                            perturb_fired: Arc::new(AtomicBool::new(false)),
                        };
                        let mut epoch =
                            crate::serve::dp_ep_wave::dual_mode_step::DualModeEpochState::new(
                                Arc::clone(&dm),
                                NarrowGraphMenu::default(),
                            );
                        let mut lives = Vec::new();
                        let mut _clients = Vec::new();
                        for pl in packed_lanes {
                            if pl.owner_rank == r {
                                let (conn, client) = crate::serve::tests::deferred_pair();
                                _clients.push(client);
                                let mut live = crate::serve::tests::test_live(conn);
                                live.lane_uid = (r + 1) as u64;
                                live.slot = pl.narrow_slot as i64;
                                live.state_slot = s.live_state_slot(live.slot);
                                live.ids = Arc::new((0..64u32).collect());
                                live.pages = vec![0, 1, 2, 3];
                                live.budget = 32;
                                let mut ladder = crate::serve::tests::pending_prefill_ladder(0, 64);
                                ladder.reports[0].graph = "narrow-terminal_prefill128".to_string();
                                ladder.reports[0].sample = *packed_sample;
                                live.prefill = Some(Box::new(ladder));
                                lives.push(live);
                            } else {
                                epoch.mirrors.insert(
                                    pl.lane_id,
                                    crate::serve::dp_ep_wave::dual_mode_step::LiveMirror {
                                        state_slot: s.live_state_slot(pl.narrow_slot as i64),
                                        generation: 1,
                                        ids: Arc::new((0..64u32).collect()),
                                        sampling: ember_core::stage::Sampling::default(),
                                        budget: 32,
                                        eos_count: 1,
                                        consumed_tokens: 0,
                                        pending_token: 0,
                                        pages: vec![0, 1, 2, 3],
                                        page_leases: vec![None, None, None, None],
                                        pinned_blocks: Vec::new(),
                                        prompt_blocks: Arc::from([]),
                                        block_digests: Vec::new(),
                                        grammar_mask: None,
                                    },
                                );
                            }
                        }
                        let mut first_err = None;
                        sim4::with_hooks(hooks, || {
                            s.run_narrow_packed_prefill_step(
                                &mut epoch,
                                &mut lives,
                                packed_graph,
                                *packed_sample,
                                false,
                                packed_lanes,
                                None,
                                packed_fp,
                                &mut first_err,
                            )
                            .expect("run_narrow_packed_prefill_step");
                        });
                        assert!(first_err.is_none(), "unexpected error: {first_err:?}");
                        let consumed = epoch
                            .mirrors
                            .get(&packed_lanes[0].lane_id)
                            .map(|m| m.consumed_tokens)
                            .unwrap_or(0);
                        let owner_done = lives.first().is_some_and(|l| l.prefill.is_none());
                        let launched: Vec<String> = launches
                            .lock()
                            .unwrap()
                            .iter()
                            .map(|rec| rec.2.clone())
                            .collect();
                        (consumed, owner_done, launched)
                    })
                })
                .collect();
            let results: Vec<(usize, bool, Vec<String>)> = handles
                .into_iter()
                .map(|h| h.join().expect("packed step thread"))
                .collect();
            (
                results[1].0,
                results[0].1,
                results[0].2.clone(),
                results[1].2.clone(),
            )
        });
    assert!(
        owner_done_prefill_r0,
        "owner rank 0 must finish its packed terminal prefill rung"
    );
    assert_eq!(
        mirror_consumed_r1, 64,
        "follower rank 1 LiveMirror must advance consumed_tokens by 64 after packed prefill"
    );
    assert_eq!(r0_launches, vec!["narrow-terminal_packed_prefill4x512"]);
    assert_eq!(
        r1_launches, r0_launches,
        "owner and follower must launch the identical packed narrow prefill graph"
    );

    harness.assert_sentinel_row0_intact();
    harness.shutdown();
}

#[test]
fn dual_mode_out_of_band_owner_retirement_prunes_orphaned_mirrors_leases_and_pins() {
    use crate::dual_mode::live::{
        dual_mode_lane_id, DualModeLaneReport, DualModeRankReport, NarrowGraphMenu,
    };
    use crate::dual_mode::runtime::DualModeWorldState;
    use crate::dual_mode::DualModePolicy;
    use crate::serve::dp_ep_wave::dual_mode_step::{DualModeEpochState, LiveMirror};

    let world = crate::rank_group::RankWorld::new(vec![0, 1, 2, 3]).expect("world");
    let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
        4, 8,
    )));
    let menu = Arc::new(NarrowGraphMenu::default());

    // Set up rank 1 holding a `LiveMirror` for rank 0's lane `dropped_lid` with
    // 2 leased KV pages AND a pinned `CachedPrefix` entry (`shared_readers == 1`).
    let mut s1 = sim4::sim::sim_serving(
        &SimConfig {
            page_tokens: 16,
            ..SimConfig::default()
        },
        1,
        &world,
    );
    let pool = ember_core::page_pool::PagePool::new(4);
    let lease = pool.lease(2).expect("lease 2 pages");
    s1.kv_pool = Some(pool);
    assert_eq!(s1.kv_pool.as_ref().unwrap().free_pages(), 2);

    let mut cached_entry = crate::serve::CachedPrefix {
        key: crate::prefix_cache::PackageIdentity::new(crate::prefix_cache::PrefixIdentity {
            tokens: (0..16u32).collect(),
            render: crate::prefix_cache::RenderIdentity {
                style: 0,
                thinking: false,
            },
            images: Vec::new(),
            page_tokens: 16,
        }),
        slot: 30,
        page_base: 0,
        stored_pages: 1,
        page_count: 1,
        pages: vec![0],
        lease: None,
        snapshot_pages: 0..0,
        in_use: false,
        shared_readers: 0,
        row_reuse_inflight: false,
        poisoned: false,
        last_used: 1,
        last_active_ms: 0,
        seq: 1,
        arm: crate::prefix_cache::StateArm::Speculative,
        writer: None,
        chain: None,
        link: None,
        host_origin: None,
    };
    cached_entry.claim_reader();
    assert!(cached_entry.in_use);
    assert_eq!(cached_entry.shared_readers, 0);
    s1.cached.push_back(cached_entry);

    let dropped_lid = dual_mode_lane_id(0, 55);
    let survivor_lid = dual_mode_lane_id(2, 66);
    let mut epoch1 = DualModeEpochState::new(Arc::clone(&dm), NarrowGraphMenu::default());
    epoch1.mirrors.insert(
        dropped_lid,
        LiveMirror {
            state_slot: 1,
            generation: 2,
            ids: Arc::new((0..32u32).collect()),
            sampling: ember_core::stage::Sampling::default(),
            budget: 32,
            eos_count: 0,
            consumed_tokens: 32,
            pending_token: 7,
            pages: vec![0, 1],
            page_leases: vec![None, Some(lease)],
            pinned_blocks: vec![
                crate::dual_mode::peer_block_cache::PinnedBlockSource::CacheSlot(30),
            ],
            prompt_blocks: Arc::from([]),
            block_digests: Vec::new(),
            grammar_mask: None,
        },
    );

    // Rank 0 reports `retired_lanes: vec![dropped_lid]` while rank 2 keeps `survivor_lid` alive.
    let epoch_sync = world.dp_ep_epoch_sync();
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..4usize)
            .map(|r| {
                let dm = Arc::clone(&dm);
                let menu = Arc::clone(&menu);
                let epoch_sync = Arc::clone(&epoch_sync);
                scope.spawn(move || {
                    let lanes = if r == 2 {
                        vec![DualModeLaneReport {
                            lane_id: survivor_lid,
                            owner_rank: 2,
                            slot: 1,
                            narrow_slot: Some(1),
                            generation: 3,
                            consumed_tokens: 20,
                            pending_token: Some(9),
                            penalties_active: false,
                            sampling: None,
                            budget: 32,
                            eos_count: 0,
                            grammar_mask: None,
                            is_prefill: false,
                            next_narrow_prefill: None,
                            next_narrow_resume: None,
                            next_wide_prefill_graph: None,
                            mirrored_on_peers: true,
                            is_spec_ready: true,
                            is_dense_ready: false,
                            spec_ceiling: 8,
                            width_one: false,
                            mask: None,
                            block_digests: Arc::from([]),
                            page_ids: Vec::new(),
                        }]
                    } else {
                        Vec::new()
                    };
                    let report = DualModeRankReport {
                        rank: r,
                        generation: 1,
                        world_step: 1,
                        continuous: true,
                        pages_per_rank: 128,
                        free_pages: 64,
                        slot_capacity: 8,
                        page_tokens: 16,
                        lookahead_tokens: 8,
                        lanes,
                        retired_lanes: if r == 0 {
                            vec![dropped_lid]
                        } else {
                            Vec::new()
                        },
                        narrow_menu: menu,
                        ..Default::default()
                    };
                    dm.agree_step(r, report, epoch_sync).expect("agree_step")
                })
            })
            .collect();
        for h in handles {
            let _ = h.join().expect("join");
        }
    });

    // Rank 1 runs `prune_retired_mirrors`: drops `dropped_lid`, returns 2 KV pages, releases pin!
    s1.prune_retired_mirrors(&mut epoch1);
    assert!(
        !epoch1.mirrors.contains_key(&dropped_lid),
        "orphaned LiveMirror must be pruned immediately"
    );
    assert_eq!(
        s1.kv_pool.as_ref().unwrap().free_pages(),
        4,
        "pruning orphaned LiveMirror must release its PageLease back to kv_pool"
    );
    assert!(
        !s1.cached[0].in_use && s1.cached[0].shared_readers == 0,
        "pruning orphaned LiveMirror must release its CachedPrefix reader pin"
    );
}

#[test]
fn dual_mode_narrow_join_charges_cumulative_follower_kv_headroom_and_widens_cleanly() {
    use crate::dual_mode::live::{
        dual_mode_lane_id, DualModeRankReport, DualModeStepDecision, NarrowGraphMenu,
        NarrowJoinAnnouncement,
    };
    use crate::dual_mode::runtime::DualModeWorldState;
    use crate::dual_mode::{DualModePolicy, TransitionReason};

    let world = crate::rank_group::RankWorld::new(vec![0, 1, 2, 3]).expect("world");
    let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
        4, 8,
    )));
    let menu = Arc::new(NarrowGraphMenu {
        has_narrow_prefill: true,
        ..Default::default()
    });
    let epoch_sync = world.dp_ep_epoch_sync();

    // Two concurrent joins (rank 0 and rank 2), each needing ceil((48 + 8) / 16) = 4 pages on
    // every follower. Rank 1 has ONLY 6 free pages: join 1 fits (4 <= 6, leaving 2), join 2
    // needs 4 > 2 -> MUST widen cleanly (`WidenImmediate { PeerHeadroomExhausted }`) instead of
    // committing `NarrowJoin` and aborting inside `apply_narrow_joins`!
    let decisions: Vec<_> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..4usize)
            .map(|r| {
                let dm = Arc::clone(&dm);
                let menu = Arc::clone(&menu);
                let epoch_sync = Arc::clone(&epoch_sync);
                scope.spawn(move || {
                    let mut new_joins = Vec::new();
                    if r == 0 || r == 2 {
                        new_joins.push(NarrowJoinAnnouncement {
                            lane_id: dual_mode_lane_id(r, (r + 10) as u64),
                            owner_rank: r,
                            owner_local_slot: 0,
                            generation: 1,
                            prompt_tokens: Arc::new((0..48u32).collect()),
                            prompt_blocks: Arc::from([]),
                            owner_local_prefix_len: 0,
                            owner_local_snapshot_row: None,
                            owner_local_prefix_pages: Vec::new(),
                            owner_exact_resume: false,
                            sampling: ember_core::stage::Sampling::default(),
                            budget: 32,
                            eos_count: 1,
                            penalties_active: false,
                            is_mtp: true,
                            has_narrow_prefill: true,
                            grammar_mask: None,
                        });
                    }
                    let report = DualModeRankReport {
                        rank: r,
                        generation: 1,
                        world_step: 1,
                        continuous: true,
                        pages_per_rank: 128,
                        free_pages: if r == 1 { 6 } else { 64 },
                        slot_capacity: 8,
                        page_tokens: 16,
                        lookahead_tokens: 8,
                        new_joins,
                        narrow_menu: menu,
                        ..Default::default()
                    };
                    dm.agree_step(r, report, epoch_sync).expect("agree_step")
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("join"))
            .collect()
    });
    for dec in &decisions {
        assert!(
            matches!(
                dec.as_ref(),
                DualModeStepDecision::WidenImmediate {
                    reason: TransitionReason::PeerHeadroomExhausted,
                    ..
                }
            ),
            "cumulative multi-join follower KV exhaustion must widen cleanly, got {dec:?}"
        );
    }
}

#[path = "dual_mode_live_hydration.rs"]
mod hydration;
