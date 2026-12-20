//! Production-path four-rank DP4-EP4 lockstep wave execution tests.
//!
//! Unlike mock-HTTP proxy unit tests, these boot four real [`Serving`] ranks
//! via [`crate::serve::sim4::sim::sim_serving`], four real internal rank HTTP
//! fronts (`serve::front::run_front`), four real rank dispatch loops, one real
//! [`crate::rank_group::RankWorld`] with [`ember_core::ParallelismContract::dp_ep`],
//! real [`crate::serve::sim4::with_hooks`] launch-gate recording, and the real
//! [`crate::world_proxy::run`] public front.

use super::*;
use crate::serve::sim4::{self, sim::SimConfig, Hooks, LaunchRecord};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Barrier, Mutex};
use std::time::{Duration, Instant};

struct DpEpHarness {
    world: Arc<crate::rank_group::RankWorld>,
    front_port: u16,
    rank_ports: Vec<u16>,
    launches: Vec<Arc<Mutex<Vec<LaunchRecord>>>>,
    stop: Arc<AtomicBool>,
    front_thread: Option<std::thread::JoinHandle<anyhow::Result<()>>>,
    rank_threads: Vec<std::thread::JoinHandle<()>>,
    _cohort_gate: Option<Box<dyn std::any::Any + Send + Sync>>,
}

#[derive(Clone, Copy)]
struct DpEpBootOpts {
    max_batch: usize,
    gather_ms: u64,
    initial_cohort: usize,
    continuous: bool,
    mtp_only: bool,
    packed_prefill: bool,
    decode_ms: u64,
    page_tokens: Option<usize>,
}

struct DpEpSpecFixture {
    wide: sim4::SimWideSpec,
    graphs: Vec<ember_core::GraphContract>,
}

impl DpEpSpecFixture {
    fn new(names: &[&str]) -> Self {
        let (mut pkg, _) = crate::contract_spec::measured_packed_gb202(names);
        // `speculative1x1` already exists in the base measured package. Keep
        // the helper's final ABI-6 clone, not that original ABI-4 graph after
        // the helper has removed its draft page-table view.
        let graphs = pkg.model.graphs.clone();
        pkg.model.graphs = names
            .iter()
            .map(|name| {
                graphs
                    .iter()
                    .rev()
                    .find(|graph| graph.name == *name)
                    .expect("requested speculation fixture graph")
                    .clone()
            })
            .collect();
        let catalogue = match crate::mtp_serve::SpeculativeCatalog::classify(&pkg.model) {
            crate::mtp_serve::PackageEligibility::Eligible(catalogue) => catalogue,
            other => panic!("expected eligible DP-EP speculation fixture, got {other:?}"),
        };
        let catalogue = catalogue.with_sampler(crate::mtp_serve::SpecSampler::VocabularyUnfiltered);
        let policy = crate::mtp_serve::VerificationPolicy {
            draft_tokens: 7,
            adaptive: false,
            max_verification_tokens: 0,
            alpha: 1.0,
        };
        let (costs, _) = crate::mtp_serve::seeded_dense_fallback(&policy, Some(&catalogue));
        Self {
            wide: sim4::SimWideSpec {
                catalogue,
                policy,
                costs,
            },
            graphs: pkg.model.graphs,
        }
    }
}

impl DpEpHarness {
    fn boot(max_batch: usize, gather_ms: u64, initial_cohort: usize) -> Self {
        Self::boot_with(DpEpBootOpts {
            max_batch,
            gather_ms,
            initial_cohort,
            continuous: false,
            mtp_only: false,
            packed_prefill: false,
            decode_ms: 0,
            page_tokens: None,
        })
    }

    fn boot_with(opts: DpEpBootOpts) -> Self {
        Self::boot_with_hetero(opts, 0)
    }

    fn boot_with_hetero(opts: DpEpBootOpts, ep_hetero_recv_tokens: usize) -> Self {
        Self::boot_observed(opts, ep_hetero_recv_tokens, None)
    }

    fn boot_observed(
        opts: DpEpBootOpts,
        ep_hetero_recv_tokens: usize,
        request_log: Option<&std::path::Path>,
    ) -> Self {
        Self::boot_observed_spec(opts, ep_hetero_recv_tokens, request_log, None, false)
    }

    fn boot_spec(names: &[&str], packed_masks: bool) -> Self {
        let fixture = DpEpSpecFixture::new(names);
        Self::boot_observed_spec(
            DpEpBootOpts {
                max_batch: 4,
                gather_ms: 0,
                initial_cohort: 0,
                continuous: false,
                mtp_only: true,
                packed_prefill: false,
                decode_ms: 0,
                page_tokens: None,
            },
            0,
            None,
            Some(fixture),
            packed_masks,
        )
    }

    fn boot_dsml_exact_continue(opts: DpEpBootOpts) -> Self {
        Self::boot_observed_spec_inner(opts, 0, None, None, false, true)
    }

    fn boot_observed_spec(
        opts: DpEpBootOpts,
        ep_hetero_recv_tokens: usize,
        request_log: Option<&std::path::Path>,
        spec: Option<DpEpSpecFixture>,
        packed_masks: bool,
    ) -> Self {
        Self::boot_observed_spec_inner(
            opts,
            ep_hetero_recv_tokens,
            request_log,
            spec,
            packed_masks,
            false,
        )
    }

    fn boot_observed_spec_inner(
        opts: DpEpBootOpts,
        ep_hetero_recv_tokens: usize,
        request_log: Option<&std::path::Path>,
        spec: Option<DpEpSpecFixture>,
        packed_masks: bool,
        dsml_exact_continue: bool,
    ) -> Self {
        let wide_spec = spec
            .as_ref()
            .map(|fixture| Arc::new(fixture.wide.clone()))
            .or_else(|| {
                opts.mtp_only
                    .then(|| Arc::new(sim4::SimWideSpec::rehearsal()))
            });
        let spec = spec.map(Arc::new);
        let default_cfg = SimConfig::default();
        let config = SimConfig {
            max_batch: opts.max_batch,
            max_queue: 64,
            page_tokens: opts.page_tokens.unwrap_or(default_cfg.page_tokens),
            continuous: opts.continuous,
            complete_graphs: true,
            prefill_ms: 0,
            decode_ms_min: 0,
            decode_ms_max: 0,
            speed: 1,
            gather_ms: opts.gather_ms,
            gate_timeout_ms: 15_000,
            wide_spec,
            ..default_cfg
        };

        let world = crate::rank_group::RankWorld::with_gate_timeout(
            vec![0, 1, 2, 3],
            Duration::from_millis(config.gate_timeout_ms),
        )
        .expect("four-rank DP-EP test world");
        world
            .install_parallelism(
                ember_core::ParallelismContract::dp_ep(
                    4,
                    ember_core::EpCodec::Mxfp8,
                    ember_core::EpCodec::Mxfp8,
                    ember_core::EpExpertLayout::Interleaved,
                    false,
                )
                .and_then(|c| c.with_ep_hetero_recv_tokens(ep_hetero_recv_tokens))
                .expect("valid DP4-EP4 contract"),
            )
            .expect("install DP4-EP4 parallelism");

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
        let pending: &'static std::sync::atomic::AtomicUsize =
            Box::leak(Box::new(std::sync::atomic::AtomicUsize::new(0)));
        let mut rank_threads = Vec::with_capacity(4);

        for (rank, listener) in listeners.into_iter().enumerate() {
            let cfg = config.clone();
            let world_r = Arc::clone(&world);
            let stop_r = Arc::clone(&stop);
            let launches_r = Arc::clone(&launches[rank]);
            let spec_r = spec.as_ref().map(Arc::clone);
            let collectors = world
                .rank_request_collectors(
                    rank,
                    request_log,
                    None,
                    crate::dogfood::CAPTURE_DEFAULT_BYTES,
                )
                .expect("open request collectors");
            rank_threads.push(std::thread::spawn(move || {
                let mut serving = sim4::sim::sim_serving(&cfg, rank, &world_r);
                if dsml_exact_continue {
                    crate::serve::agent_conformance::install_recipe_frontend(&mut serving);
                    crate::serve::tests::exact_resume::declare_resume_graph(&mut serving);
                    serving.exact_resume = true;
                    serving.exact_continue = true;
                }
                serving.metrics.request_log = collectors.log;
                serving.capture = collectors.capture;
                if opts.mtp_only {
                    serving
                        .contracts
                        .model
                        .graphs
                        .retain(|g| g.kind != crate::contract_stage::kind::DECODE);
                    serving.dense_decode = false;
                }
                if let Some(spec) = spec_r {
                    serving
                        .contracts
                        .model
                        .graphs
                        .extend(spec.graphs.iter().cloned());
                    if packed_masks {
                        crate::serve::dp_ep_wave::dp_ep_audit_tests::install_dsml_and_packed_masks(
                            &mut serving,
                        );
                    }
                }
                if opts.packed_prefill {
                    serving.prefill_batch = crate::prefill_batch::PrefillBatch::Auto;
                    serving.prefill_batches = vec![
                        crate::prefill_batch::BatchGraph {
                            name: "packed_prefill4x512".to_string(),
                            batch: 4,
                            tokens: 512,
                            max_query_tokens: 512,
                            encoder_twin: None,
                            speculation_enabled: None,
                        },
                        crate::prefill_batch::BatchGraph {
                            name: "packed_prefill4x1024".to_string(),
                            batch: 4,
                            tokens: 1024,
                            max_query_tokens: 1024,
                            encoder_twin: None,
                            speculation_enabled: None,
                        },
                    ];
                    for name in ["packed_prefill4x512", "packed_prefill4x1024"] {
                        serving
                            .contracts
                            .model
                            .graphs
                            .push(ember_core::GraphContract {
                                name: name.to_string(),
                                kind: crate::contract_stage::kind::PREFILL,
                                state_rows_per_request: 1,
                                draft_cursor_lag: None,
                                pending_token: None,
                                inputs: Vec::new(),
                            });
                    }
                }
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
                    run_dp_ep_rank(rank, &mut serving, listener, world_r, stop_r, pending);
                });
            }));
        }

        wait_until("all four DP-EP ranks ready", || {
            rank_ports.iter().all(|&port| health_ready(port, false))
        });

        let front_listener = TcpListener::bind("127.0.0.1:0").expect("bind front listener");
        let front_port = front_listener.local_addr().expect("front addr").port();
        let cohort_gate: Option<Box<dyn std::any::Any + Send + Sync>> = (opts.initial_cohort > 0)
            .then(|| {
                Box::new(crate::world_proxy::hold_initial_cohort(
                    front_port,
                    opts.initial_cohort,
                )) as Box<dyn std::any::Any + Send + Sync>
            });

        let front_world = Arc::clone(&world);
        let front_ports = rank_ports.clone();
        let gather = crate::world_proxy::GatherPolicy {
            settle: Duration::from_millis(opts.gather_ms),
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

        wait_until("public DP-EP world front ready", || {
            health_ready(front_port, true)
        });

        Self {
            world,
            front_port,
            rank_ports,
            launches,
            stop,
            front_thread: Some(front_thread),
            rank_threads,
            _cohort_gate: cohort_gate,
        }
    }

    fn snapshot_launches(&self) -> Vec<Vec<LaunchRecord>> {
        self.launches
            .iter()
            .map(|log| log.lock().expect("launch log").clone())
            .collect()
    }

    fn shutdown(mut self) {
        self.stop.store(true, Ordering::SeqCst);
        self.world.abort(0, "dp_ep_lockstep test complete");
        if let Some(handle) = self.front_thread.take() {
            let _ = handle.join();
        }
        for handle in self.rank_threads.drain(..) {
            let _ = handle.join();
        }
    }
}

/// Production rank front + dispatch loop for one DP4-EP4 rank.
fn run_dp_ep_rank(
    rank: usize,
    serving: &mut Serving,
    listener: TcpListener,
    world: Arc<crate::rank_group::RankWorld>,
    stop: Arc<AtomicBool>,
    pending: &'static std::sync::atomic::AtomicUsize,
) {
    let (jobs, work) = std::sync::mpsc::sync_channel::<Job>(64);
    let wave_delivery = Arc::new(crate::serve::WaveDelivery::default());
    let metrics_snapshot = Arc::new(front::MetricsSnapshot::default());
    serving.metrics_snapshot = Some(Arc::clone(&metrics_snapshot));
    serving.publish_metrics_snapshot();
    let context_dead = Arc::new(AtomicBool::new(false));
    let env = serving.batch_prep_env(Arc::clone(&context_dead));
    let dp_ep_pre_prep = crate::serve::dp_ep_prep::DpEpPrePrepHandle::spawn_with_workers(
        env,
        Arc::clone(&world),
        64,
        1,
    );
    serving.dp_ep_pre_prep_active = true;
    let front_config = front::FrontConfig {
        world: Some(Arc::clone(&world)),
        lane_witness: serving.lane_witness.clone(),
        drain: &crate::serve::drain::GLOBAL,
        limit: Arc::new(crate::accept::Limit::bounded(128).expect("limit")),
        read_timeout: Duration::from_secs(5),
        pending_limit: 256,
        pending,
        malformed_reads: serving.metrics.malformed_reads.clone(),
        wave_delivery: Arc::clone(&wave_delivery),
        context_dead,
        graphs_ready: Arc::clone(&serving.graphs_ready),
        metrics_snapshot,
        cors_origins: serving.cors_origins.clone(),
        self_test: None,
        dp_ep_pre_prep: Some(dp_ep_pre_prep),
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
        if queue
            .oldest_matching(|job| {
                job.wave
                    .filter(|_| crate::serve::dp_ep_wave::job_is_dp_ep_join(job))
            })
            .is_some()
        {
            match work.recv_timeout(Duration::from_millis(5)) {
                Ok(job) => {
                    let _ = crate::serve::ingest_job(&mut queue, &mut serving.metrics, job);
                }
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
            }
            continue;
        }
        let mut untagged = Vec::new();
        while untagged.len() < serving.max_batch.max(1) {
            if let Some((_, job)) = queue.pop_front() {
                untagged.push(job);
            } else {
                break;
            }
        }
        if untagged.is_empty() {
            match work.recv_timeout(Duration::from_millis(5)) {
                Ok(job) => {
                    let _ = crate::serve::ingest_job(&mut queue, &mut serving.metrics, job);
                }
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
            }
            continue;
        }
        if untagged.iter().any(|job| job.wave.is_some()) {
            for job in untagged {
                queue.push(job.enqueued_at, job);
            }
            match work.recv_timeout(Duration::from_millis(5)) {
                Ok(job) => {
                    let _ = crate::serve::ingest_job(&mut queue, &mut serving.metrics, job);
                }
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
            }
            continue;
        }
        let mut batch = Vec::with_capacity(untagged.len());
        for job in untagged {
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
        if crate::serve::serve_untagged_dispatch(serving, &mut batch) {
            continue;
        }
        for row in batch {
            let _ = serving.handle(
                row.stream,
                row.method,
                row.path,
                row.body,
                row.headers,
                Some(row.enqueued_at),
            );
        }
    }
}

/// Expected EP collective round signature for one launched DP-EP graph.
///
/// Mirrors the real DSV41 recipe invariants (`c96002`):
/// - Decoder-only prefill / dense decode / width-1 speculative run the 40-layer
///   main MoE EP collective pass (`draft_ep_rounds = 0`).
/// - Draft-bearing speculative graphs (`packed-speculative*`) run the main EP
///   pass PLUS `drafts` DSpark EP collective passes (`draft_ep_rounds = drafts`).
/// - Rank-local maintenance/resume graphs (`init*`/`restore*`/`snapshot*`/
///   `resume*`) carry `0` EP rounds and must NEVER appear on `LaunchGate`.
fn ep_round_signature(graph: &str) -> (&'static str, usize) {
    if let Some(spec) = ember_core::mtp::SpecGraph::from_name(graph) {
        if spec.width > 1 {
            return ("speculative_draft", spec.drafts);
        }
        return ("speculative_w1", 0);
    }
    if graph.starts_with("terminal_packed_prefill") || graph.starts_with("packed_prefill") {
        return ("packed_prefill", 0);
    }
    if graph.starts_with("terminal_prefill") || graph.starts_with("prefill") {
        return ("prefill", 0);
    }
    if graph.starts_with("decode") {
        return ("decode", 0);
    }
    ("other", 0)
}

/// Assert that all four DP-EP ranks executed the exact same ordered
/// `(generation, ordinal, graph, ep_round_signature)` sequence across every
/// LaunchGate entry with zero maintenance graphs leaking into the gate.
fn assert_matching_ep_round_sequences(logs: &[Vec<LaunchRecord>], context: &str) {
    assert_eq!(logs.len(), 4, "{context}: expected 4 rank transcripts");
    let expected_rounds: Vec<(u64, u64, &str, (&'static str, usize))> = logs[0]
        .iter()
        .map(|(gen, ord, g)| {
            assert!(
                crate::serve::dp_ep_wave::is_ep_collective_graph(g),
                "{context}: rank-local maintenance graph {g:?} leaked into LaunchGate"
            );
            (*gen, *ord, g.as_str(), ep_round_signature(g))
        })
        .collect();
    for rank in 1..4 {
        assert_eq!(
            logs[rank], logs[0],
            "{context}: rank {rank} LaunchGate transcript diverged from rank 0"
        );
        let rank_rounds: Vec<(u64, u64, &str, (&'static str, usize))> = logs[rank]
            .iter()
            .map(|(gen, ord, g)| (*gen, *ord, g.as_str(), ep_round_signature(g)))
            .collect();
        assert_eq!(
            rank_rounds, expected_rounds,
            "{context}: rank {rank} EP round sequence diverged from rank 0"
        );
    }
}

fn wait_until(what: &str, mut ready: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while !ready() {
        assert!(Instant::now() < deadline, "timed out waiting for {what}");
        std::thread::sleep(Duration::from_millis(10));
    }
}

fn health_ready(port: u16, public: bool) -> bool {
    let health = http_get(port, "/health");
    if !health.starts_with("HTTP/1.1 200 OK\r\n") {
        return false;
    }
    let (_, body) = health.split_once("\r\n\r\n").expect("health body");
    let doc: serde_json::Value = serde_json::from_str(body).expect("health JSON");
    for counter in ["active_requests", "oldest_request_age_ms"] {
        if public {
            assert!(
                doc[counter].is_u64(),
                "public health missing {counter}: {doc}"
            );
        } else {
            assert!(
                doc.get(counter).is_none(),
                "rank health includes {counter}: {doc}"
            );
        }
    }
    true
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
        .set_read_timeout(Some(Duration::from_secs(15)))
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

#[test]
fn dp_ep_c1_single_owner_locks_all_four_ranks_with_three_zero_live_participants() {
    let _serial = fuzz_gate_serial();
    let harness = DpEpHarness::boot(4, 0, 0);

    let body = serde_json::json!({
        "model": "deepseek-v4.1-flash",
        "messages": [
            {"role": "system", "content": "You are a helpful coding assistant."},
            {"role": "user", "content": "Summarize DP4-EP4 lockstep waves."}
        ],
        "max_tokens": 4,
        "temperature": 0.0,
        "stream": false
    })
    .to_string();

    let (status, _head, resp_body) = http_post(harness.front_port, "/v1/chat/completions", &body);
    assert_eq!(status, 200, "C1 DP-EP POST failed: {resp_body}");
    let doc: serde_json::Value = serde_json::from_str(&resp_body).expect("valid JSON completion");
    assert_eq!(doc["usage"]["completion_tokens"], 4, "body={resp_body}");
    assert!(
        !doc["choices"][0]["message"]["content"]
            .as_str()
            .unwrap_or("")
            .is_empty(),
        "empty completion content: {resp_body}"
    );
    assert!(
        harness.world.abort_reason().is_none(),
        "world aborted unexpectedly: {:?}",
        harness.world.abort_reason()
    );

    // Every rank must have executed the exact same ordered `(generation, ordinal, graph)` sequence:
    // with DP-EP rank-local prefix checkpointing enabled, the 94-token prompt splits across
    // `init1` (rank-local ungated) -> `prefill256` (page-aligned prefix) -> `snapshot1`
    // (rank-local ungated) -> `prefill256` (closing sampling rung, token 1) + 3 `decode1` steps
    // (tokens 2..4).
    let logs = harness.snapshot_launches();
    assert_eq!(
        logs[0].len(),
        5,
        "expected 2 prefill + 3 decode launches for checkpointed max_tokens=4, got {:?}",
        logs[0]
    );
    assert!(
        logs[0][..2]
            .iter()
            .all(|(_, _, g)| g.starts_with("prefill")),
        "expected first two launches to be EP-collective prefill rungs, got {:?}",
        logs[0]
    );
    assert!(
        logs[0][2..].iter().all(|(_, _, g)| g == "decode1"),
        "expected 3 decode1 launches after prefill, got {:?}",
        logs[0]
    );
    for rank in 1..4 {
        assert_eq!(
            logs[rank], logs[0],
            "rank {rank} launch sequence diverged from rank 0"
        );
    }

    // Telemetry must prove 1 active owner + 3 zero-live participants on every step,
    // plus 2 ungated rank-local maintenance launches (`init1` + `snapshot1`).
    let tel = harness.world.dp_ep_step_telemetry();
    assert_eq!(tel.prefill_steps, 2, "expected 2 prefill steps: {tel:?}");
    assert_eq!(tel.decode_steps, 3, "expected 3 decode steps: {tel:?}");
    assert!(
        harness
            .world
            .dp_ep_homog_graph_duration_us("decode1")
            .is_some(),
        "the active owner must train the decode baseline for coexec pacing"
    );
    assert_eq!(
        tel.recent_steps.len(),
        5,
        "expected 5 total lockstep steps: {tel:?}"
    );
    assert!(
        tel.recent_steps
            .iter()
            .all(|step| step.active_ranks == 1 && step.idle_ranks == 3),
        "expected 1 active + 3 zero-live participants on every C1 step, got {:?}",
        tel.recent_steps
    );
    assert_eq!(
        tel.rank_local_launches, 2,
        "expected 2 ungated rank-local maintenance launches (init1 + snapshot1): {tel:?}"
    );
    assert!(
        logs[0]
            .iter()
            .all(|(_, _, g)| crate::serve::dp_ep_wave::is_ep_collective_graph(g)),
        "LaunchGate must only observe EP-collective graphs, never rank-local maintenance rungs: {:?}",
        logs[0]
    );

    // `/health` must expose DP-EP lockstep telemetry and zero leaked lanes.
    harness.world.wait_for_dp_ep_leases_to_drain();
    let health = http_get(harness.front_port, "/health");
    let (_, health_body) = health.split_once("\r\n\r\n").expect("health body");
    let health_doc: serde_json::Value = serde_json::from_str(health_body).expect("health JSON");
    assert_eq!(health_doc["parallelism"]["attention_parallel"], "dp");
    assert_eq!(health_doc["parallelism"]["expert_parallel"], "ep");
    assert_eq!(
        health_doc["dp_ep_router"]["active_lanes"],
        serde_json::json!([0, 0, 0, 0])
    );
    assert_eq!(health_doc["dp_ep_router"]["prefill_steps"], 2);
    assert_eq!(health_doc["dp_ep_router"]["single_owner_prefill_steps"], 2);
    assert_eq!(
        health_doc["dp_ep_router"]["zero_live_prefill_participants"],
        6
    );
    assert_eq!(health_doc["dp_ep_router"]["decode_steps"], 3);
    assert_eq!(
        health_doc["dp_ep_router"]["zero_live_participants"], 15,
        "5 steps x 3 idle ranks must equal 15 zero-live participant steps: {health_doc}"
    );
    assert_eq!(
        health_doc["dp_ep_router"]["rank_local_launches"], 2,
        "expected /health to report ungated rank_local_launches == 2 (init1 + snapshot1): {health_doc}"
    );

    harness.shutdown();
}

#[test]
fn dp_ep_asymmetric_five_request_wave_upgrades_graph_width_and_mixed_prefill_rungs() {
    let _serial = fuzz_gate_serial();
    let harness = DpEpHarness::boot(4, 25, 5);
    let front_port = harness.front_port;

    // Five simultaneous requests across 4 ranks -> (2, 1, 1, 1) distribution.
    // Request 0 has a >256-token prompt (needs `prefill1024`), while requests 1..4
    // have short prompts (`prefill256`) and staggered completion budgets (2..=6).
    let long_prompt = "X".repeat(320);
    let specs: Vec<(String, u64)> = vec![
        (long_prompt, 6),
        ("short prompt one".to_string(), 2),
        ("short prompt two with extra tokens".to_string(), 3),
        (
            "short prompt three with even more distinct text".to_string(),
            4,
        ),
        (
            "short prompt four with yet another distinct length payload".to_string(),
            5,
        ),
    ];

    let start = Arc::new(Barrier::new(specs.len()));
    let mut handles = Vec::with_capacity(specs.len());
    for (idx, (prompt, budget)) in specs.into_iter().enumerate() {
        let barrier = Arc::clone(&start);
        let body = serde_json::json!({
            "model": "deepseek-v4.1-flash",
            "messages": [
                {"role": "system", "content": format!("Asym-Session-{idx:02}")},
                {"role": "user", "content": prompt}
            ],
            "max_tokens": budget,
            "temperature": 0.0,
            "stream": false
        })
        .to_string();
        handles.push(std::thread::spawn(move || {
            barrier.wait();
            let (status, _, resp) = http_post(front_port, "/v1/chat/completions", &body);
            (idx, budget, status, resp)
        }));
    }

    for handle in handles {
        let (idx, expected_budget, status, resp) = handle.join().expect("client thread");
        assert_eq!(status, 200, "client {idx} failed: {resp}");
        let doc: serde_json::Value = serde_json::from_str(&resp).expect("valid JSON");
        assert_eq!(
            doc["usage"]["completion_tokens"], expected_budget,
            "client {idx} budget mismatch: {doc}"
        );
    }

    assert!(
        harness.world.abort_reason().is_none(),
        "world aborted unexpectedly: {:?}",
        harness.world.abort_reason()
    );

    let logs = harness.snapshot_launches();
    assert!(
        logs[0].iter().any(|(_, _, g)| g == "prefill1024"),
        "expected widest-rung prefill1024 launch in transcript: {:?}",
        logs[0]
    );
    assert!(
        logs[0].iter().any(|(_, _, g)| g == "prefill256"),
        "expected companion prefill256 launch in transcript: {:?}",
        logs[0]
    );
    assert!(
        logs[0].iter().any(|(_, _, g)| g == "decode2"),
        "expected decode2 launch for 2-lane owner + padded 1-lane peers: {:?}",
        logs[0]
    );
    assert!(
        logs[0].iter().any(|(_, _, g)| g == "decode1"),
        "expected decode1 tail launch once busiest rank dropped to <=1 lane: {:?}",
        logs[0]
    );
    for rank in 1..4 {
        assert_eq!(
            logs[rank], logs[0],
            "rank {rank} launch sequence diverged from rank 0 on asymmetric wave"
        );
    }

    let tel = harness.world.dp_ep_step_telemetry();
    assert!(
        tel.recent_steps
            .iter()
            .any(|s| s.graph == "prefill1024" && s.active_ranks == 4 && s.idle_ranks == 0),
        "expected sibling ranks to up-cast smaller prefill256 rungs onto prefill1024 with all 4 ranks active: {:?}",
        tel.recent_steps
    );
    assert!(
        tel.recent_steps
            .iter()
            .any(|s| s.graph == "prefill256" && s.active_ranks == 1 && s.idle_ranks == 3),
        "expected trailing 2nd-lane prefill256 step with 1 active + 3 zero-live peers: {:?}",
        tel.recent_steps
    );
    assert!(
        tel.recent_steps
            .iter()
            .any(|s| s.graph == "decode2" && s.active_ranks == 4 && s.idle_ranks == 0),
        "expected decode2 step with all 4 ranks active: {:?}",
        tel.recent_steps
    );

    harness.shutdown();
}

#[test]
fn dp_ep_ragged_multi_owner_waves_sse_affinity_and_untagged_refusal() {
    let _serial = fuzz_gate_serial();
    let dir = std::env::temp_dir().join(format!("ember-dp-owner-log-{}", std::process::id()));
    let log = dir.join("requests.jsonl");
    let harness = DpEpHarness::boot_observed(
        DpEpBootOpts {
            max_batch: 4,
            gather_ms: 25,
            initial_cohort: 2,
            continuous: false,
            mtp_only: false,
            packed_prefill: false,
            decode_ms: 0,
            page_tokens: None,
        },
        0,
        Some(&log),
    );

    // Wave 1: Two simultaneous distinct requests with different prompt lengths
    // and different completion budgets (2 vs 5). `initial_cohort = 2` holds the
    // first wave until both real HTTP requests are queued in the DP-EP front.
    let prompt_a = "Alpha conversation short prompt";
    let prompt_b = "Beta conversation intentionally much longer prompt so prompt_tokens strictly differs across owners";
    let body_a = serde_json::json!({
        "model": "deepseek-v4.1-flash",
        "messages": [
            {"role": "system", "content": "Session-Alpha-System-001"},
            {"role": "user", "content": prompt_a}
        ],
        "max_tokens": 2,
        "temperature": 0.0,
        "stream": false
    })
    .to_string();
    let body_b = serde_json::json!({
        "model": "deepseek-v4.1-flash",
        "messages": [
            {"role": "system", "content": "Session-Beta-System-002"},
            {"role": "user", "content": prompt_b}
        ],
        "max_tokens": 5,
        "temperature": 0.0,
        "stream": false
    })
    .to_string();

    let front_port = harness.front_port;
    let start = Arc::new(Barrier::new(2));
    let start_a = Arc::clone(&start);
    let start_b = Arc::clone(&start);
    let t_a = std::thread::spawn(move || {
        start_a.wait();
        http_post(front_port, "/v1/chat/completions", &body_a)
    });
    let t_b = std::thread::spawn(move || {
        start_b.wait();
        http_post(front_port, "/v1/chat/completions", &body_b)
    });

    let (status_a, _, resp_a) = t_a.join().expect("client A thread");
    let (status_b, _, resp_b) = t_b.join().expect("client B thread");
    assert_eq!(status_a, 200, "client A failed: {resp_a}");
    assert_eq!(status_b, 200, "client B failed: {resp_b}");

    let doc_a: serde_json::Value = serde_json::from_str(&resp_a).expect("JSON A");
    let doc_b: serde_json::Value = serde_json::from_str(&resp_b).expect("JSON B");
    assert_eq!(doc_a["usage"]["completion_tokens"], 2, "doc_a={doc_a}");
    assert_eq!(doc_b["usage"]["completion_tokens"], 5, "doc_b={doc_b}");
    let pt_a = doc_a["usage"]["prompt_tokens"].as_u64().unwrap_or(0);
    let pt_b = doc_b["usage"]["prompt_tokens"].as_u64().unwrap_or(0);
    assert!(
        pt_b > pt_a + 20,
        "expected distinct per-owner prompt lengths (zero cross-owner leakage): pt_a={pt_a} pt_b={pt_b}"
    );

    // Telemetry must record the ragged transition: 2 active + 2 idle -> 1 active + 3 idle.
    let tel = harness.world.dp_ep_step_telemetry();
    let saw_two_active = tel
        .recent_steps
        .iter()
        .any(|s| s.active_ranks == 2 && s.idle_ranks == 2);
    let saw_ragged_tail = tel.recent_steps.iter().any(|s| {
        s.kind == crate::rank_group::DpEpStepKind::Decode
            && s.active_ranks == 1
            && s.idle_ranks == 3
    });
    assert!(
        saw_two_active && saw_ragged_tail,
        "expected 2-owner active steps followed by 1-owner ragged tail, got {:?}",
        tel.recent_steps
    );

    // Wave 2: Returning SSE turn extending Session-Alpha hits warm prefix affinity.
    let turn2_sse = serde_json::json!({
        "model": "deepseek-v4.1-flash",
        "messages": [
            {"role": "system", "content": "Session-Alpha-System-001"},
            {"role": "user", "content": prompt_a},
            {"role": "assistant", "content": doc_a["choices"][0]["message"]["content"].as_str().unwrap_or("ok")},
            {"role": "user", "content": "Follow-up turn on warm rank."}
        ],
        "max_tokens": 3,
        "temperature": 0.0,
        "stream": true
    })
    .to_string();
    let (status_sse, head_sse, body_sse) =
        http_post(front_port, "/v1/chat/completions", &turn2_sse);
    assert_eq!(status_sse, 200, "SSE turn failed: {body_sse}");
    assert!(
        head_sse.to_ascii_lowercase().contains("text/event-stream"),
        "expected SSE content-type: {head_sse}"
    );
    assert!(
        body_sse.contains("data: [DONE]"),
        "expected SSE [DONE] terminator: {body_sse}"
    );

    let health = http_get(front_port, "/health");
    let (_, health_body) = health.split_once("\r\n\r\n").expect("health body");
    let health_doc: serde_json::Value = serde_json::from_str(health_body).expect("health JSON");
    assert!(
        health_doc["dp_ep_router"]["affinity_hits"]
            .as_u64()
            .unwrap_or(0)
            >= 1,
        "expected warm prefix affinity hit on returning turn: {health_doc}"
    );

    // Direct untagged POST to an internal rank port must still fail closed with
    // HTTP 400 `untagged_cohort` (#464) without entering the launch gate.
    let launches_before_refusal = harness.snapshot_launches();
    let direct_chat = serde_json::json!({
        "model": "deepseek-v4.1-flash",
        "messages": [{"role": "user", "content": "bypass front"}],
        "max_tokens": 2
    })
    .to_string();
    let (refuse_chat_status, _, refuse_chat_body) =
        http_post(harness.rank_ports[0], "/v1/chat/completions", &direct_chat);
    assert_eq!(
        refuse_chat_status, 400,
        "direct chat must be refused: {refuse_chat_body}"
    );
    assert!(
        refuse_chat_body.contains("untagged_cohort"),
        "expected untagged_cohort error code: {refuse_chat_body}"
    );

    let (refuse_barrier_status, _, refuse_barrier_body) = http_post(
        harness.rank_ports[0],
        crate::serve::dp_ep_wave::DP_EP_BARRIER_PATH,
        "{}",
    );
    assert_eq!(
        refuse_barrier_status, 400,
        "direct untagged barrier must be refused: {refuse_barrier_body}"
    );
    assert!(
        refuse_barrier_body.contains("untagged_cohort"),
        "expected untagged_cohort on direct barrier: {refuse_barrier_body}"
    );
    assert_eq!(
        harness.snapshot_launches(),
        launches_before_refusal,
        "untagged direct POSTs must never reach the launch gate"
    );

    // After the refused direct POSTs, the world remains healthy and lockstep.
    let follow_body = serde_json::json!({
        "model": "deepseek-v4.1-flash",
        "messages": [{"role": "user", "content": "post-refusal health check"}],
        "max_tokens": 2,
        "temperature": 0.0,
        "stream": false
    })
    .to_string();
    let (post_status, _, post_body) = http_post(front_port, "/v1/chat/completions", &follow_body);
    assert_eq!(post_status, 200, "post-refusal wave failed: {post_body}");
    assert!(
        harness.world.abort_reason().is_none(),
        "world aborted unexpectedly: {:?}",
        harness.world.abort_reason()
    );

    let final_logs = harness.snapshot_launches();
    assert!(
        final_logs[0]
            .iter()
            .all(|(_, _, g)| crate::serve::dp_ep_wave::is_ep_collective_graph(g)),
        "LaunchGate must never contain rank-local maintenance rungs: {:?}",
        final_logs[0]
    );
    for rank in 1..4 {
        assert_eq!(
            final_logs[rank], final_logs[0],
            "rank {rank} launch transcript diverged from rank 0 across multi-wave DP-EP run"
        );
    }

    harness.shutdown();
    let rows: Vec<serde_json::Value> = std::fs::read_to_string(log)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    for reply in [&doc_a, &doc_b] {
        let matches: Vec<_> = rows
            .iter()
            .filter(|row| row["request_id"] == reply["id"])
            .collect();
        assert_eq!(matches.len(), 1, "missing or duplicate owner row: {rows:?}");
        assert_eq!(
            matches[0]["completion_tokens"],
            reply["usage"]["completion_tokens"]
        );
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn dp_ep_cached_prefix_hit_runs_restore_and_snapshot_ungated_and_rejects_spec_only_dense() {
    let _serial = fuzz_gate_serial();
    let harness = DpEpHarness::boot(4, 0, 0);

    // Turn 1 exceeds one KV page (>128 tokens) so the owner rank runs `init1` +
    // `prefill*` + `snapshot1`, caching the prefix in its rank-local pool.
    let long_sys = "You are a systems engineer optimizing DP4-EP4 inference. ".repeat(12);
    let turn1 = serde_json::json!({
        "model": "deepseek-v4.1-flash",
        "prompt_cache_key": "dp-ep-cache-session-1",
        "messages": [
            {"role": "system", "content": long_sys},
            {"role": "user", "content": "Explain why maintenance rungs stay rank-local under DP-EP."}
        ],
        "max_tokens": 2,
        "temperature": 0.0,
        "stream": false
    })
    .to_string();
    let (s1, _, r1) = http_post(harness.front_port, "/v1/chat/completions", &turn1);
    assert_eq!(s1, 200, "turn 1 failed: {r1}");
    let d1: serde_json::Value = serde_json::from_str(&r1).expect("JSON turn 1");
    let local_after_t1 = harness.world.dp_ep_step_telemetry().rank_local_launches;
    assert!(
        local_after_t1 >= 1,
        "turn 1 must record ungated init/snapshot launches, got {local_after_t1}"
    );

    // Turn 2 returns to the same warm DP rank and exercises `restore1` +
    // suffix prefill while the other 3 ranks stay zero-live without deadlocking.
    let turn2 = serde_json::json!({
        "model": "deepseek-v4.1-flash",
        "prompt_cache_key": "dp-ep-cache-session-1",
        "messages": [
            {"role": "system", "content": long_sys},
            {"role": "user", "content": "Explain why maintenance rungs stay rank-local under DP-EP."},
            {"role": "assistant", "content": d1["choices"][0]["message"]["content"].as_str().unwrap_or("ok")},
            {"role": "user", "content": "Now verify cache restore works without gate deadlock."}
        ],
        "max_tokens": 2,
        "temperature": 0.0,
        "stream": false
    })
    .to_string();
    let (s2, _, r2) = http_post(harness.front_port, "/v1/chat/completions", &turn2);
    assert_eq!(s2, 200, "turn 2 cached restore failed: {r2}");
    let d2: serde_json::Value = serde_json::from_str(&r2).expect("JSON turn 2");
    assert!(
        d2["usage"]["prompt_tokens_details"]["cached_tokens"]
            .as_u64()
            .unwrap_or(0)
            > 0,
        "expected warm rank-local prefix cache hit on returning turn 2: {d2}"
    );
    let local_after_t2 = harness.world.dp_ep_step_telemetry().rank_local_launches;
    assert!(
        local_after_t2 > local_after_t1,
        "turn 2 must record ungated restore launch(es): t1={local_after_t1} t2={local_after_t2}"
    );

    let logs = harness.snapshot_launches();
    assert!(
        logs[0]
            .iter()
            .all(|(_, _, g)| crate::serve::dp_ep_wave::is_ep_collective_graph(g)),
        "LaunchGate must exclude init/restore/snapshot rungs: {:?}",
        logs[0]
    );
    for rank in 1..4 {
        assert_eq!(logs[rank], logs[0], "rank {rank} diverged on cached turn 2");
    }

    // Speculative-only contract must NEVER select a `speculative*x1` graph for
    // the dense `launch_dense_step` path.
    let cfg = SimConfig {
        max_batch: 4,
        ..SimConfig::default()
    };
    let mut spec_only = sim4::sim::sim_serving(&cfg, 0, &harness.world);
    spec_only
        .contracts
        .model
        .graphs
        .retain(|g| g.kind != crate::contract_stage::kind::DECODE);
    spec_only
        .contracts
        .model
        .graphs
        .push(ember_core::GraphContract {
            pending_token: None,
            name: "speculative1x1".to_string(),
            kind: crate::contract_stage::kind::SPECULATIVE,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            inputs: Vec::new(),
        });
    assert!(
        spec_only.dp_ep_decode_graph(1).is_err(),
        "dp_ep_decode_graph must refuse speculative-only packages instead of passing speculative1x1 to launch_dense_step"
    );

    // Contract-kind fail-closed check: a graph whose name starts with `init`
    // but whose signed `GraphContract::kind` is `PREFILL` must still be treated
    // as an EP-collective gated graph (`is_dp_ep_collective_graph == true`).
    spec_only
        .contracts
        .model
        .graphs
        .push(ember_core::GraphContract {
            pending_token: None,
            name: "init_disguised_collective".to_string(),
            kind: crate::contract_stage::kind::PREFILL,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            inputs: Vec::new(),
        });
    assert!(
        spec_only.is_dp_ep_collective_graph("init_disguised_collective"),
        "signed non-maintenance GraphContract::kind must fail closed as gated even if named init*"
    );
    assert!(
        !spec_only.is_dp_ep_collective_graph("init1"),
        "signed kind::INIT graph must remain rank-local ungated"
    );
    assert!(
        spec_only.is_dp_ep_collective_graph("init_undeclared"),
        "undeclared graph name must fail closed as collective when signed contract table is non-empty"
    );

    harness.shutdown();
}

#[test]
fn dp_ep_continuous_rank_local_refill_overlaps_returning_turns_during_straggler_and_beats_wave() {
    let _serial = fuzz_gate_serial();

    let run_workload =
        |continuous: bool| -> (u64, u64, bool, Vec<Vec<LaunchRecord>>, serde_json::Value) {
            let harness = DpEpHarness::boot_with(DpEpBootOpts {
                max_batch: 4,
                gather_ms: 25,
                initial_cohort: 4,
                continuous,
                mtp_only: false,
                packed_prefill: false,
                decode_ms: 2,
                page_tokens: None,
            });
            let front_port = harness.front_port;
            let start = Arc::new(Barrier::new(4));
            let straggler_done = Arc::new(AtomicBool::new(false));
            let fast_overlapped = Arc::new(AtomicBool::new(false));

            // Agent 0: 20-token straggler (19 decode steps).
            let s0 = Arc::clone(&start);
            let sd0 = Arc::clone(&straggler_done);
            let h0 = std::thread::spawn(move || {
                let body = serde_json::json!({
                    "model": "deepseek-v4.1-flash",
                    "prompt_cache_key": "dp-ep-cont-straggler-0",
                    "messages": [
                        {"role": "system", "content": "Straggler agent zero."},
                        {"role": "user", "content": "Generate a long response across 20 tokens."}
                    ],
                    "max_tokens": 20,
                    "temperature": 0.0,
                    "stream": false
                })
                .to_string();
                s0.wait();
                let (status, _, resp) = http_post(front_port, "/v1/chat/completions", &body);
                sd0.store(true, Ordering::SeqCst);
                assert_eq!(status, 200, "straggler failed: {resp}");
                let doc: serde_json::Value = serde_json::from_str(&resp).expect("straggler JSON");
                assert_eq!(doc["usage"]["completion_tokens"], 20, "straggler doc={doc}");
            });

            // Agents 1..3: three fast 4-token turns each, firing turn 2 & turn 3 immediately.
            let mut fast_handles = Vec::new();
            for agent in 1..=3usize {
                let sa = Arc::clone(&start);
                let sd = Arc::clone(&straggler_done);
                let ov = Arc::clone(&fast_overlapped);
                fast_handles.push(std::thread::spawn(move || {
                let mut messages = vec![
                    serde_json::json!({"role": "system", "content": format!("Fast agent {agent}.")}),
                    serde_json::json!({"role": "user", "content": format!("Fast turn 1 for agent {agent}.")}),
                ];
                sa.wait();
                for turn in 1..=3usize {
                    let body = serde_json::json!({
                        "model": "deepseek-v4.1-flash",
                        "prompt_cache_key": format!("dp-ep-cont-fast-{agent}"),
                        "messages": messages,
                        "max_tokens": 4,
                        "temperature": 0.0,
                        "stream": false
                    })
                    .to_string();
                    let (status, _, resp) = http_post(front_port, "/v1/chat/completions", &body);
                    assert_eq!(status, 200, "fast agent {agent} turn {turn} failed: {resp}");
                    let doc: serde_json::Value =
                        serde_json::from_str(&resp).expect("fast turn JSON");
                    assert_eq!(
                        doc["usage"]["completion_tokens"], 4,
                        "fast agent {agent} turn {turn} doc={doc}"
                    );
                    if turn == 2 && !sd.load(Ordering::SeqCst) {
                        ov.store(true, Ordering::SeqCst);
                    }
                    let reply = doc["choices"][0]["message"]["content"]
                        .as_str()
                        .unwrap_or("ok");
                    messages.push(serde_json::json!({"role": "assistant", "content": reply}));
                    messages.push(serde_json::json!({
                        "role": "user",
                        "content": format!("Fast follow-up turn {} for agent {agent}.", turn + 1)
                    }));
                }
            }));
            }

            h0.join().expect("straggler thread");
            for h in fast_handles {
                h.join().expect("fast agent thread");
            }
            assert!(
                harness.world.abort_reason().is_none(),
                "world aborted unexpectedly (continuous={continuous}): {:?}",
                harness.world.abort_reason()
            );
            let logs = harness.snapshot_launches();
            for rank in 1..4 {
                assert_eq!(
                    logs[rank], logs[0],
                    "rank {rank} LaunchGate transcript diverged (continuous={continuous})"
                );
            }
            let tel = harness.world.dp_ep_step_telemetry();
            harness.world.wait_for_dp_ep_leases_to_drain();
            let health = http_get(front_port, "/health");
            let (_, health_body) = health.split_once("\r\n\r\n").expect("health body");
            let health_doc: serde_json::Value =
                serde_json::from_str(health_body).expect("health JSON");
            assert_eq!(
                health_doc["dp_ep_router"]["active_lanes"],
                serde_json::json!([0, 0, 0, 0])
            );
            harness.shutdown();
            (
                tel.decode_steps,
                tel.mid_wave_joins,
                fast_overlapped.load(Ordering::SeqCst),
                logs,
                health_doc,
            )
        };

    let (wave_decode_steps, wave_joins, _, _, _) = run_workload(false);
    let (cont_decode_steps, cont_joins, overlapped, cont_logs, cont_health) = run_workload(true);

    assert_eq!(
        wave_joins, 0,
        "closed-wave mode must record zero mid_wave_joins"
    );
    assert!(
        cont_joins >= 4,
        "continuous mode must admit returning fast turns mid-wave (got mid_wave_joins={cont_joins})"
    );
    assert!(
        overlapped,
        "at least one fast agent's turn 2 must complete BEFORE the 20-token straggler finishes"
    );
    assert!(
        cont_decode_steps < wave_decode_steps,
        "continuous refill must strictly reduce total decode steps vs closed-wave \
         (continuous={cont_decode_steps} vs wave={wave_decode_steps})"
    );
    assert!(
        cont_logs[0]
            .iter()
            .all(|(_, _, g)| crate::serve::dp_ep_wave::is_ep_collective_graph(g)),
        "LaunchGate must only observe EP-collective graphs: {:?}",
        cont_logs[0]
    );
    assert_eq!(
        cont_health["dp_ep_router"]["mid_wave_joins"].as_u64(),
        Some(cont_joins),
        "/health must report mid_wave_joins: {cont_health}"
    );
}

fn dp_ep_spec_request(max_tokens: usize, native_tools: bool) -> String {
    let mut request = serde_json::json!({
        "model": "deepseek-v4.1-flash",
        "messages": [{"role": "user", "content": "Advance this speculative decode turn."}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": 0,
        "min_p": 0.0,
        "stream": false
    });
    if native_tools {
        request["tools"] = serde_json::json!([{
            "type": "function",
            "function": {
                "name": "bash",
                "description": "Run a shell command.",
                "parameters": {
                    "type": "object",
                    "properties": {"cmd": {"type": "string"}},
                    "required": ["cmd"]
                }
            }
        }]);
        request["tool_choice"] = serde_json::Value::String("auto".into());
    }
    request.to_string()
}

#[test]
fn dp_ep_unmasked_split_only_elects_packed_verify_and_accepts_drafts() {
    let _serial = fuzz_gate_serial();
    const WIDTH_ONE: &str = "speculative1x1";
    const PROPOSAL: &str = "packed-proposal1x8-drafts7";
    const VERIFY: &str = "packed-verify1x8-drafts7-tokens8";
    let harness = DpEpHarness::boot_spec(&[WIDTH_ONE, PROPOSAL, VERIFY], true);

    let (status, _, body) = http_post(
        harness.front_port,
        "/v1/chat/completions",
        &dp_ep_spec_request(7, false),
    );
    assert_eq!(status, 200, "split-only request failed: {body}");
    let reply: serde_json::Value = serde_json::from_str(&body).expect("split-only JSON");
    assert_eq!(reply["usage"]["completion_tokens"], 7, "reply={reply}");
    let telemetry = harness.world.dp_ep_step_telemetry();
    assert_eq!(
        telemetry.spec_steps, 2,
        "six post-prefill tokens must use the replay table's two three-token commits: {telemetry:?}"
    );

    let logs = harness.snapshot_launches();
    for log in &logs {
        assert!(log.iter().any(|(_, _, graph)| graph == PROPOSAL));
        assert!(log.iter().any(|(_, _, graph)| graph == VERIFY));
        assert!(
            log.iter().all(|(_, _, graph)| graph != WIDTH_ONE),
            "split-only wave regressed to width-one speculation: {log:?}"
        );
    }
    assert_matching_ep_round_sequences(&logs, "unmasked split-only DP-EP run");
    harness.shutdown();
}

#[test]
fn dp_ep_ab_catalog_keeps_fused_unmasked_and_splits_masked() {
    let _serial = fuzz_gate_serial();
    const WIDTH_ONE: &str = "speculative1x1";
    const FUSED: &str = "packed-speculative1x8-drafts7-tokens8";
    const PROPOSAL: &str = "packed-proposal1x8-drafts7";
    const VERIFY: &str = "packed-verify1x8-drafts7-tokens8";
    let harness = DpEpHarness::boot_spec(&[WIDTH_ONE, FUSED, PROPOSAL, VERIFY], true);

    let (status, _, body) = http_post(
        harness.front_port,
        "/v1/chat/completions",
        &dp_ep_spec_request(4, false),
    );
    assert_eq!(status, 200, "unmasked A/B request failed: {body}");
    let fused_logs = harness.snapshot_launches();
    assert!(
        fused_logs
            .iter()
            .flatten()
            .any(|(_, _, graph)| graph == FUSED),
        "A/B catalog left its fused unmasked route: {fused_logs:?}"
    );
    assert!(
        fused_logs
            .iter()
            .flatten()
            .all(|(_, _, graph)| graph != PROPOSAL && graph != VERIFY),
        "unmasked A/B catalog unexpectedly elected split verification: {fused_logs:?}"
    );

    let (status, _, body) = http_post(
        harness.front_port,
        "/v1/chat/completions",
        &dp_ep_spec_request(4, true),
    );
    assert_eq!(status, 200, "masked A/B request failed: {body}");
    let all_logs = harness.snapshot_launches();
    let masked_logs: Vec<_> = all_logs
        .iter()
        .zip(&fused_logs)
        .flat_map(|(all, before)| all[before.len()..].iter())
        .collect();
    assert!(
        masked_logs.iter().any(|(_, _, graph)| *graph == PROPOSAL)
            && masked_logs.iter().any(|(_, _, graph)| *graph == VERIFY),
        "masked A/B request did not elect its signed split pair: {masked_logs:?}"
    );
    assert_matching_ep_round_sequences(&all_logs, "fused and masked A/B DP-EP runs");
    harness.shutdown();
}

#[test]
fn dp_ep_split_only_without_packed_masks_keeps_width_one_fallback() {
    let _serial = fuzz_gate_serial();
    const WIDTH_ONE: &str = "speculative1x1";
    const PROPOSAL: &str = "packed-proposal1x8-drafts7";
    const VERIFY: &str = "packed-verify1x8-drafts7-tokens8";
    let harness = DpEpHarness::boot_spec(&[WIDTH_ONE, PROPOSAL, VERIFY], false);

    let (status, _, body) = http_post(
        harness.front_port,
        "/v1/chat/completions",
        &dp_ep_spec_request(3, false),
    );
    assert_eq!(status, 200, "width-one fallback request failed: {body}");
    let telemetry = harness.world.dp_ep_step_telemetry();
    assert_eq!(
        telemetry.spec_steps, 2,
        "two post-prefill tokens require two width-one rounds: {telemetry:?}"
    );
    let logs = harness.snapshot_launches();
    assert!(logs
        .iter()
        .flatten()
        .any(|(_, _, graph)| graph == WIDTH_ONE));
    assert!(
        logs.iter()
            .flatten()
            .all(|(_, _, graph)| graph != PROPOSAL && graph != VERIFY),
        "split verifier elected without its packed-mask execution ceiling: {logs:?}"
    );
    assert_matching_ep_round_sequences(&logs, "split-unavailable DP-EP fallback");
    harness.shutdown();
}

#[test]
fn dp_ep_mtp_only_speculative_decode_accepts_drafts_and_restores_cached_prefix_lockstep() {
    let _serial = fuzz_gate_serial();
    let harness = DpEpHarness::boot_with(DpEpBootOpts {
        max_batch: 4,
        gather_ms: 25,
        initial_cohort: 2,
        continuous: true,
        mtp_only: true,
        packed_prefill: false,
        decode_ms: 0,
        page_tokens: None,
    });
    let front_port = harness.front_port;

    // Wave 1: Two simultaneous >128-token prompts on a package with ZERO dense
    // `decode*` graphs (pure `--mtp-only` speculative catalog), one JSON and one SSE.
    let long_sys = "You are verifying lockstep DP4-EP4 MTP speculative decode. ".repeat(12);
    let body_json = serde_json::json!({
        "model": "deepseek-v4.1-flash",
        "prompt_cache_key": "dp-ep-mtp-session-a",
        "messages": [
            {"role": "system", "content": long_sys},
            {"role": "user", "content": "Emit ten tokens using lockstep MTP drafts."}
        ],
        "max_tokens": 10,
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": 0,
        "min_p": 0.0,
        "stream": false
    })
    .to_string();
    let body_sse = serde_json::json!({
        "model": "deepseek-v4.1-flash",
        "prompt_cache_key": "dp-ep-mtp-session-b",
        "messages": [
            {"role": "system", "content": format!("{long_sys} Session B.")},
            {"role": "user", "content": "Stream ten tokens using lockstep MTP drafts."}
        ],
        "max_tokens": 10,
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": 0,
        "min_p": 0.0,
        "stream": true
    })
    .to_string();

    let start = Arc::new(Barrier::new(2));
    let s1 = Arc::clone(&start);
    let s2 = Arc::clone(&start);
    let t1 = std::thread::spawn(move || {
        s1.wait();
        http_post(front_port, "/v1/chat/completions", &body_json)
    });
    let t2 = std::thread::spawn(move || {
        s2.wait();
        http_post(front_port, "/v1/chat/completions", &body_sse)
    });

    let (st1, _, r1) = t1.join().expect("MTP JSON thread");
    let (st2, h2, r2) = t2.join().expect("MTP SSE thread");
    assert_eq!(st1, 200, "MTP JSON failed: {r1}");
    assert_eq!(st2, 200, "MTP SSE failed: {r2}");
    let d1: serde_json::Value = serde_json::from_str(&r1).expect("MTP JSON body");
    assert_eq!(d1["usage"]["completion_tokens"], 10, "d1={d1}");
    assert!(
        h2.to_ascii_lowercase().contains("text/event-stream") && r2.contains("data: [DONE]"),
        "expected valid SSE completion: head={h2} body={r2}"
    );

    let tel_w1 = harness.world.dp_ep_step_telemetry();
    assert_eq!(
        tel_w1.decode_steps, 0,
        "MTP-only package must execute zero dense decode steps: {tel_w1:?}"
    );
    assert!(
        tel_w1.spec_steps >= 2 && tel_w1.spec_steps <= 5,
        "10-token MTP turns with multi-token draft acceptance must finish in ~3-4 spec steps \
         (got spec_steps={}): {tel_w1:?}",
        tel_w1.spec_steps
    );
    let local_after_w1 = tel_w1.rank_local_launches;
    assert!(
        local_after_w1 >= 2,
        "expected ungated init/snapshot maintenance launches in wave 1: {tel_w1:?}"
    );

    // Turn 2: Returning turn hits cached prefix on warm rank -> runs `restore1`
    // ungated WITHOUT deadlocking TP4's `agree_restore_header`, then decodes 7
    // tokens speculatively.
    let turn2 = serde_json::json!({
        "model": "deepseek-v4.1-flash",
        "prompt_cache_key": "dp-ep-mtp-session-a",
        "messages": [
            {"role": "system", "content": long_sys},
            {"role": "user", "content": "Emit ten tokens using lockstep MTP drafts."},
            {"role": "assistant", "content": d1["choices"][0]["message"]["content"].as_str().unwrap_or("ok")},
            {"role": "user", "content": "Now verify cached MTP restore stays lockstep."}
        ],
        "max_tokens": 7,
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": 0,
        "min_p": 0.0,
        "stream": false
    })
    .to_string();
    let (st3, _, r3) = http_post(front_port, "/v1/chat/completions", &turn2);
    assert_eq!(st3, 200, "MTP cached turn 2 failed: {r3}");
    let d3: serde_json::Value = serde_json::from_str(&r3).expect("MTP turn 2 JSON");
    assert_eq!(d3["usage"]["completion_tokens"], 7, "d3={d3}");
    assert!(
        d3["usage"]["prompt_tokens_details"]["cached_tokens"]
            .as_u64()
            .unwrap_or(0)
            > 0,
        "expected cached prefix hit on returning MTP turn 2: {d3}"
    );
    assert!(
        harness.world.abort_reason().is_none(),
        "world aborted unexpectedly: {:?}",
        harness.world.abort_reason()
    );

    let tel_final = harness.world.dp_ep_step_telemetry();
    assert_eq!(tel_final.decode_steps, 0);
    assert!(tel_final.spec_steps > tel_w1.spec_steps);
    assert!(
        tel_final.rank_local_launches > local_after_w1,
        "returning cached MTP turn must execute ungated restore launch"
    );

    let logs = harness.snapshot_launches();
    assert!(
        logs[0]
            .iter()
            .any(|(_, _, g)| g.starts_with("packed-speculative")),
        "expected draft-bearing packed-speculative* launch in LaunchGate transcript: {:?}",
        logs[0]
    );
    assert!(
        logs[0].iter().all(|(_, _, g)| !g.starts_with("decode")),
        "MTP-only package must never launch dense decode*: {:?}",
        logs[0]
    );
    assert_matching_ep_round_sequences(&logs, "mtp-only DP-EP run");

    harness.world.wait_for_dp_ep_leases_to_drain();
    let health = http_get(front_port, "/health");
    let (_, health_body) = health.split_once("\r\n\r\n").expect("health body");
    let health_doc: serde_json::Value = serde_json::from_str(health_body).expect("health JSON");
    assert_eq!(
        health_doc["dp_ep_router"]["spec_steps"],
        tel_final.spec_steps
    );
    assert_eq!(health_doc["dp_ep_router"]["decode_steps"], 0);
    assert_eq!(
        health_doc["dp_ep_router"]["active_lanes"],
        serde_json::json!([0, 0, 0, 0])
    );

    harness.shutdown();
}

#[test]
fn dp_ep_packed_prefill_elected_cohort_matches_the_owner_vote() {
    const GRAPH: &str = "terminal_packed_prefill4x64";
    let mut serving = replay_serving(false, &[], false);
    serving.prefill_batch = crate::prefill_batch::PrefillBatch::Require;
    serving.prefill_batches = vec![crate::prefill_batch::BatchGraph {
        name: GRAPH.to_string(),
        batch: 4,
        tokens: 64,
        max_query_tokens: 64,
        encoder_twin: None,
        speculation_enabled: None,
    }];

    let conn = RankConn::new();
    let lane = |slot, tokens, is_mtp| {
        let mut lane = test_live(conn.lane());
        lane.slot = slot;
        lane.ids = vec![1; tokens].into();
        if is_mtp {
            lane.mtp_prefill = Some(Box::new(mtp_chunked_ladder(
                tokens, 0, slot, 1, 0, tokens, 1,
            )));
        } else {
            let mut ladder = pending_prefill_ladder(0, tokens);
            ladder.reports[0].sample = true;
            lane.prefill = Some(Box::new(ladder));
        }
        lane
    };
    // The first ready lane matches the graph but not the trigger's MTP mode.
    // It even prices higher as a piggyback (63 vs 48). The decode-ready lane
    // between the groups makes item ordinals differ from live lane indices.
    let triggers = [
        lane(1, 63, false),
        test_live(conn.lane()),
        lane(2, 24, true),
        lane(3, 24, true),
    ];
    // A piggyback advances the first compatible lane, not the mode with
    // the highest independent token count.
    let piggybacks = [lane(1, 8, false), lane(2, 24, true)];
    let allowed = Default::default();
    let refused = [GRAPH.to_string()].into_iter().collect();
    let world =
        crate::rank_group::RankWorld::with_gate_timeout(vec![0, 1, 2, 3], Duration::from_secs(5))
            .expect("world");
    world
        .install_parallelism(
            ember_core::ParallelismContract::dp_ep(
                4,
                ember_core::EpCodec::Mxfp8,
                ember_core::EpCodec::Mxfp8,
                ember_core::EpExpertLayout::Interleaved,
                false,
            )
            .expect("DP4-EP4 contract"),
        )
        .expect("install parallelism");
    for continuous in [false, true] {
        let owners = [
            serving.dp_ep_packed_prefill_report(&triggers, &allowed, continuous),
            serving.dp_ep_packed_prefill_report(&piggybacks, &allowed, continuous),
            serving.dp_ep_packed_prefill_report(&triggers, &refused, continuous),
            serving.dp_ep_packed_prefill_report(&[], &allowed, continuous),
        ];
        // Refilled MTP pairs must not indefinitely bypass an older dense
        // singleton. Both reports still participate in the same packed graph.
        let (tokens, indices): (_, [&[usize]; 2]) = if continuous {
            ([63, 8, 0, 0], [&[0], &[0]])
        } else {
            ([48, 8, 0, 0], [&[2, 3], &[0]])
        };
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for (rank, owner) in owners.iter().enumerate() {
                let mut report = crate::rank_group::DpEpRankStepReport::default();
                report.generation = 1;
                report.continuous = continuous;
                owner.write_report(&mut report);
                let world = &world;
                handles.push(scope.spawn(move || world.dp_ep_agree_step(rank, report).unwrap().0));
            }
            for (rank, handle) in handles.into_iter().enumerate() {
                let step = handle.join().unwrap();
                assert_eq!(step.kind, crate::rank_group::DpEpStepKind::PackedPrefill);
                assert_eq!(step.graph, GRAPH);
                assert_eq!(step.local_live_tokens, tokens, "continuous={continuous}");
                assert_eq!(step.active_ranks, [true, true, false, false]);
                let cohort = owners[rank].for_graph(&step.graph);
                if let Some(&expected) = indices.get(rank) {
                    let cohort = cohort.expect("active owner has a retained selection");
                    assert_eq!(cohort.lane_indices.as_slice(), expected);
                    assert_eq!(cohort.shape.tokens, step.local_live_tokens[rank]);
                    assert_eq!(cohort.is_mtp, rank == 0 && !continuous);
                    assert!(cohort.sample);
                } else {
                    assert!(cohort.is_none(), "refused and idle ranks stay zero-live");
                }
            }
        });
    }
}

#[test]
fn dp_ep_packed_prefill_sweeps_multi_lane_burst_and_widest_ready_aligns_votes() {
    let _serial = fuzz_gate_serial();

    // Part A: 6 simultaneous short requests across 4 ranks -> (2, 2, 1, 1).
    // Ranks with 2 packable lanes trigger `packed_prefill4x512`, and the 1-lane
    // sibling ranks piggyback in the exact same EP collective (sweeping all 6
    // prefills across all 4 ranks in 1 packed collective instead of 2 serial ones).
    let harness = DpEpHarness::boot_with(DpEpBootOpts {
        max_batch: 4,
        gather_ms: 25,
        initial_cohort: 6,
        continuous: false,
        mtp_only: false,
        packed_prefill: true,
        decode_ms: 0,
        page_tokens: Some(128),
    });
    let front_port = harness.front_port;
    let start = Arc::new(Barrier::new(6));
    let mut handles = Vec::with_capacity(6);
    for idx in 0..6usize {
        let b = Arc::clone(&start);
        let body = serde_json::json!({
            "model": "deepseek-v4.1-flash",
            "prompt_cache_key": format!("dp-ep-packed-burst-{idx:02}"),
            "messages": [
                {"role": "system", "content": format!("Burst-{idx:02}")},
                {"role": "user", "content": format!("Short prompt number {idx} for packed prefill.")}
            ],
            "max_tokens": 2,
            "temperature": 0.0,
            "stream": false
        })
        .to_string();
        handles.push(std::thread::spawn(move || {
            b.wait();
            let (status, _, resp) = http_post(front_port, "/v1/chat/completions", &body);
            (idx, status, resp)
        }));
    }
    for h in handles {
        let (idx, status, resp) = h.join().expect("burst client");
        assert_eq!(status, 200, "burst client {idx} failed: {resp}");
        let doc: serde_json::Value = serde_json::from_str(&resp).expect("burst JSON");
        assert_eq!(doc["usage"]["completion_tokens"], 2, "client {idx}: {doc}");
    }
    assert!(harness.world.abort_reason().is_none());

    let tel = harness.world.dp_ep_step_telemetry();
    assert_eq!(
        tel.packed_prefill_steps, 1,
        "all 6 short prompts across 4 ranks must sweep in 1 packed_prefill4x512 collective: {tel:?}"
    );
    assert_eq!(
        tel.prefill_steps, 0,
        "zero fallback serial prefill steps needed once packed_prefill4x512 swept all 4 ranks: {tel:?}"
    );
    assert_eq!(tel.single_owner_prefill_steps, 0);
    assert_eq!(tel.zero_live_prefill_participants, 0);
    assert!(
        tel.recent_steps.iter().any(|s| {
            s.kind == crate::rank_group::DpEpStepKind::PackedPrefill
                && s.graph == "packed_prefill4x512"
                && s.active_ranks == 4
                && s.idle_ranks == 0
        }),
        "expected 4-rank active packed_prefill4x512 step (2-lane triggers + 1-lane piggybacks): {:?}",
        tel.recent_steps
    );
    let logs = harness.snapshot_launches();
    for rank in 1..4 {
        assert_eq!(
            logs[rank], logs[0],
            "rank {rank} diverged on packed prefill burst"
        );
    }
    harness.shutdown();

    // Part B: Widest-ready multi-lane prefill co-scheduling (`#998 c95853`).
    // Rank 0 reports `[prefill256, prefill1024]` (short lane queued ahead of long lane)
    // and Rank 1 reports `[prefill1024]`: both ranks must co-schedule `prefill1024`
    // in a single EP collective instead of splitting into 2 serial collectives.
    let world =
        crate::rank_group::RankWorld::with_gate_timeout(vec![0, 1, 2, 3], Duration::from_secs(5))
            .expect("widest-ready vote world");
    world
        .install_parallelism(
            ember_core::ParallelismContract::dp_ep(
                4,
                ember_core::EpCodec::Mxfp8,
                ember_core::EpCodec::Mxfp8,
                ember_core::EpExpertLayout::Interleaved,
                false,
            )
            .expect("valid DP4-EP4 contract"),
        )
        .expect("install DP4-EP4 parallelism");
    let mut reports = vec![crate::rank_group::DpEpRankStepReport::default(); 4];
    for r in &mut reports {
        r.generation = 1;
    }
    reports[0].prefill_candidates = vec![
        crate::rank_group::DpEpPrefillCandidate {
            graph: "prefill256".to_string(),
            tokens: 120,
            capacity: 256,
            native: true,
            complete: true,
        },
        crate::rank_group::DpEpPrefillCandidate {
            graph: "prefill1024".to_string(),
            tokens: 640,
            capacity: 1024,
            native: true,
            complete: true,
        },
    ];
    reports[1].prefill_candidates = vec![crate::rank_group::DpEpPrefillCandidate {
        graph: "prefill1024".to_string(),
        tokens: 700,
        capacity: 1024,
        native: true,
        complete: true,
    }];
    let decisions: Vec<_> = std::thread::scope(|scope| {
        let handles: Vec<_> = reports
            .into_iter()
            .enumerate()
            .map(|(rank, report)| {
                let w = Arc::clone(&world);
                scope.spawn(move || w.dp_ep_agree_step(rank, report).expect("agree step").0)
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("join"))
            .collect()
    });
    assert_eq!(decisions[0].kind, crate::rank_group::DpEpStepKind::Prefill);
    assert_eq!(decisions[0].graph, "prefill1024");
    assert_eq!(
        decisions[0].active_ranks,
        vec![true, true, false, false],
        "rank 0 must co-schedule its second lane's prefill1024 alongside rank 1: {:?}",
        decisions[0]
    );
    for rank in 1..4 {
        assert_eq!(decisions[rank], decisions[0]);
    }
}

#[test]
fn dp_ep_combined_continuous_refill_mtp_only_and_cached_restore_overlaps_straggler() {
    let _serial = fuzz_gate_serial();
    let harness = DpEpHarness::boot_with(DpEpBootOpts {
        max_batch: 4,
        gather_ms: 25,
        initial_cohort: 4,
        continuous: true,
        mtp_only: true,
        packed_prefill: false,
        decode_ms: 0,
        page_tokens: None,
    });
    let front_port = harness.front_port;
    let start = Arc::new(Barrier::new(4));

    // Agent 0: 36-token MTP straggler (~12 speculative rounds at 3 tok/round) with
    // >128-token system prompt.
    let s0 = Arc::clone(&start);
    let straggler_sys = "Combined DP4-EP4 continuous + MTP straggler context. ".repeat(10);
    let h0 = std::thread::spawn(move || {
        let body = serde_json::json!({
            "model": "deepseek-v4.1-flash",
            "prompt_cache_key": "dp-ep-combo-straggler-0",
            "messages": [
                {"role": "system", "content": straggler_sys},
                {"role": "user", "content": "Emit thirty-six tokens via speculative decode."}
            ],
            "max_tokens": 36,
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 0,
            "min_p": 0.0,
            "stream": false
        })
        .to_string();
        s0.wait();
        let (status, _, resp) = http_post(front_port, "/v1/chat/completions", &body);
        assert_eq!(status, 200, "combo straggler failed: {resp}");
        let doc: serde_json::Value = serde_json::from_str(&resp).expect("combo straggler JSON");
        assert_eq!(doc["usage"]["completion_tokens"], 36, "doc={doc}");
    });

    // Agents 1..3: two 7-token MTP turns each with >128-token system prompts so
    // Turn 2 joins mid-epoch AND hits warm rank-local prefix cache (`restore1`).
    let mut fast_handles = Vec::new();
    for agent in 1..=3usize {
        let sa = Arc::clone(&start);
        fast_handles.push(std::thread::spawn(move || {
            let sys =
                format!("Combined DP4-EP4 continuous + MTP agent {agent} context. ").repeat(10);
            let mut messages = vec![
                serde_json::json!({"role": "system", "content": sys}),
                serde_json::json!({"role": "user", "content": format!("Agent {agent} turn 1.")}),
            ];
            sa.wait();
            let mut turn2_cached = 0u64;
            for turn in 1..=2usize {
                let body = serde_json::json!({
                    "model": "deepseek-v4.1-flash",
                    "prompt_cache_key": format!("dp-ep-combo-fast-{agent}"),
                    "messages": messages,
                    "max_tokens": 7,
                    "temperature": 0.0,
                    "top_p": 1.0,
                    "top_k": 0,
                    "min_p": 0.0,
                    "stream": false
                })
                .to_string();
                let (status, _, resp) = http_post(front_port, "/v1/chat/completions", &body);
                assert_eq!(
                    status, 200,
                    "combo agent {agent} turn {turn} failed: {resp}"
                );
                let doc: serde_json::Value = serde_json::from_str(&resp).expect("combo fast JSON");
                assert_eq!(doc["usage"]["completion_tokens"], 7, "doc={doc}");
                if turn == 2 {
                    turn2_cached = doc["usage"]["prompt_tokens_details"]["cached_tokens"]
                        .as_u64()
                        .unwrap_or(0);
                }
                let reply = doc["choices"][0]["message"]["content"]
                    .as_str()
                    .unwrap_or("ok");
                messages.push(serde_json::json!({"role": "assistant", "content": reply}));
                messages.push(serde_json::json!({
                    "role": "user",
                    "content": format!("Agent {agent} follow-up turn {}.", turn + 1)
                }));
            }
            turn2_cached
        }));
    }

    h0.join().expect("combo straggler thread");
    for (idx, h) in fast_handles.into_iter().enumerate() {
        let cached = h.join().expect("combo fast thread");
        assert!(
            cached > 0,
            "combo agent {} turn 2 must hit warm rank-local prefix cache (got cached={cached})",
            idx + 1
        );
    }
    assert!(
        harness.world.abort_reason().is_none(),
        "world aborted unexpectedly: {:?}",
        harness.world.abort_reason()
    );

    let tel = harness.world.dp_ep_step_telemetry();
    assert_eq!(
        tel.decode_steps, 0,
        "MTP-only combo must run 0 dense decode steps: {tel:?}"
    );
    assert!(
        tel.spec_steps >= 10,
        "expected speculative rounds for 36-token straggler: {tel:?}"
    );
    assert!(
        tel.rank_local_launches >= 7,
        "expected ungated init/snapshot/restore launches across all 7 turns: {tel:?}"
    );
    assert!(
        tel.recent_local_graphs
            .iter()
            .any(|g| g.starts_with("restore")),
        "returning cached turns must execute at least one ungated restore* launch: {:?}",
        tel.recent_local_graphs
    );
    let logs = harness.snapshot_launches();
    assert!(
        logs[0]
            .iter()
            .any(|(_, _, g)| g.starts_with("packed-speculative")),
        "expected packed-speculative* launches: {:?}",
        logs[0]
    );
    assert_matching_ep_round_sequences(&logs, "combined continuous+MTP DP-EP run");
    harness.shutdown();
}

#[test]
fn non_dp_ep_wave_take_ignores_dp_ep_join_header_and_stale_join_purge_unblocks_queue() {
    let mut queue = crate::admission::Queue::new();
    let (server, _client) = crate::serve::tests::pair();
    let headers = format!(
        "POST /v1/chat/completions HTTP/1.1\r\n\
         Host: 127.0.0.1\r\n\
         X-Ember-Wave-Id: 7\r\n\
         X-Ember-Wave-Lane: 0\r\n\
         X-Ember-Wave-Lanes: 1\r\n\
         {}: 0\r\n\r\n",
        crate::serve::dp_ep_wave::DP_EP_JOIN_HEADER
    );
    let job = crate::serve::Job {
        stream: server.stream,
        request: Some((
            "POST".to_string(),
            "/v1/chat/completions".to_string(),
            b"{}".to_vec(),
            headers.clone(),
        )),
        enqueued_at: Instant::now(),
        wave: Some(crate::serve::WaveTag {
            id: 7,
            lane: 0,
            lanes: 1,
        }),
        wave_checked: true,
        permit: None,
    };
    queue.push(job.enqueued_at, job);

    // Non-DP-EP dispatch (`take_queued_wave_preferred`) MUST take the wave even
    // if the header is present — never stall the TP4/single-rank dispatch loop.
    let taken = crate::serve::take_queued_wave_preferred(&mut queue, None);
    assert!(
        matches!(
            taken,
            Some(crate::serve::QueuedWave::Complete {
                tag: crate::serve::WaveTag {
                    id: 7,
                    lane: 0,
                    lanes: 1
                },
                ..
            })
        ),
        "non-DP-EP take_queued_wave_preferred must not skip X-Ember-Dp-Ep-Join jobs: {taken:?}"
    );
    assert!(queue.oldest_matching(|j| j.wave).is_none());

    // DP-EP dispatch (`skip_dp_ep_joins = true`) skips a mid-wave join for
    // outer-wave admission, and `purge_stale_dp_ep_joins` immediately evicts a
    // stale join whose epoch is no longer active, replies 503, forgets its
    // `WaveDelivery` entry, and leaves untagged admission unblocked.
    let (stale_srv, mut stale_cli) = crate::serve::tests::pair();
    let stale_enqueued = Instant::now();
    let delivery = crate::serve::WaveDelivery::default();
    delivery.announce(crate::serve::WaveTag {
        id: 42,
        lane: 0,
        lanes: 1,
    });
    assert!(delivery.announced(42).is_some());
    queue.push(
        stale_enqueued,
        crate::serve::Job {
            stream: stale_srv.stream,
            request: Some((
                "POST".to_string(),
                "/v1/chat/completions".to_string(),
                b"{}".to_vec(),
                format!(
                    "POST /v1/chat/completions HTTP/1.1\r\n\
                     {}: 11\r\n\r\n",
                    crate::serve::dp_ep_wave::DP_EP_JOIN_HEADER
                ),
            )),
            enqueued_at: stale_enqueued,
            wave: Some(crate::serve::WaveTag {
                id: 42,
                lane: 0,
                lanes: 1,
            }),
            wave_checked: true,
            permit: None,
        },
    );
    assert!(crate::serve::take_queued_wave_for(&mut queue, None, true).is_none());
    let mut metrics = crate::serve::Metrics::default();
    // Active epoch is `None` (epoch 11 cleared): purge immediately.
    let purged = crate::serve::dp_ep_wave::purge_stale_dp_ep_joins(
        &mut queue,
        &mut metrics,
        Some(&delivery),
        None,
        0,
        None,
        Instant::now(),
    );
    assert_eq!(purged, 1);
    assert!(queue.oldest_matching(|j| j.wave).is_none());
    assert!(
        delivery.announced(42).is_none(),
        "stale join purge must forget WaveDelivery entry 42"
    );
    let mut reply_buf = String::new();
    let _ = stale_cli.set_read_timeout(Some(Duration::from_secs(2)));
    let _ = std::io::Read::read_to_string(&mut stale_cli, &mut reply_buf);
    assert!(
        reply_buf.starts_with("HTTP/1.1 503") && reply_buf.contains("dp_ep_stale_join"),
        "expected typed 503 reply on purged stale join, got: {reply_buf}"
    );

    // Even if active_epoch == Some(11), exceeding DP_EP_ORPHAN_JOIN_DEADLINE
    // bounds the wait and answers 503 dp_ep_join_timeout.
    let (exp_srv, mut exp_cli) = crate::serve::tests::pair();
    let exp_time = Instant::now();
    queue.push(
        exp_time,
        crate::serve::Job {
            stream: exp_srv.stream,
            request: Some((
                "POST".to_string(),
                "/v1/chat/completions".to_string(),
                b"{}".to_vec(),
                format!(
                    "POST /v1/chat/completions HTTP/1.1\r\n\
                     {}: 11\r\n\r\n",
                    crate::serve::dp_ep_wave::DP_EP_JOIN_HEADER
                ),
            )),
            enqueued_at: exp_time,
            wave: Some(crate::serve::WaveTag {
                id: 43,
                lane: 0,
                lanes: 1,
            }),
            wave_checked: true,
            permit: None,
        },
    );
    assert_eq!(
        crate::serve::dp_ep_wave::purge_stale_dp_ep_joins(
            &mut queue,
            &mut metrics,
            Some(&delivery),
            None,
            0,
            Some(11),
            exp_time,
        ),
        0,
        "fresh orphan join for active epoch 11 must wait briefly"
    );
    assert_eq!(
        crate::serve::dp_ep_wave::purge_stale_dp_ep_joins(
            &mut queue,
            &mut metrics,
            Some(&delivery),
            None,
            0,
            Some(11),
            exp_time + crate::serve::dp_ep_wave::DP_EP_ORPHAN_JOIN_DEADLINE,
        ),
        1,
        "expired orphan join must be purged once DP_EP_ORPHAN_JOIN_DEADLINE elapses"
    );
    let mut exp_reply = String::new();
    let _ = exp_cli.set_read_timeout(Some(Duration::from_secs(2)));
    let _ = std::io::Read::read_to_string(&mut exp_cli, &mut exp_reply);
    assert!(
        exp_reply.starts_with("HTTP/1.1 503") && exp_reply.contains("dp_ep_join_timeout"),
        "expected typed 503 timeout reply, got: {exp_reply}"
    );
}

#[test]
fn dp_ep_join_header_strip_pending_tokens_deferred_done_guard_and_no_mtp_capacity() {
    // 1. Defense in depth: `dp_ep_join_epoch` takes the LAST matching header
    //    (proxy-appended) rather than an earlier client-forged value.
    let dup = format!(
        "POST /v1/chat/completions HTTP/1.1\r\n\
         {0}: 0\r\n\
         {0}: 99\r\n\r\n",
        crate::serve::dp_ep_wave::DP_EP_JOIN_HEADER
    );
    assert_eq!(crate::serve::dp_ep_wave::dp_ep_join_epoch(&dup), Some(99));

    // 2. `parse_prefill_capacity` strips `-no-mtp` so dense prefill graphs rank
    //    by true capacity instead of 0.
    assert_eq!(
        crate::serve::dp_ep_wave::parse_prefill_capacity("prefill2048-no-mtp"),
        2048
    );
    assert_eq!(
        crate::serve::dp_ep_wave::parse_prefill_capacity("terminal_prefill512-no-mtp"),
        512
    );
    assert_eq!(
        crate::serve::dp_ep_wave::parse_prefill_capacity("prefill128"),
        128
    );

    // 3. Token-keyed `pending_joins` is idempotent on double release and clears
    //    cleanly when a relay guard drops; `deferred_joins > 0` blocks `Done`.
    let world =
        crate::rank_group::RankWorld::with_gate_timeout(vec![0, 1, 2, 3], Duration::from_secs(5))
            .expect("join token world");
    world
        .install_parallelism(
            ember_core::ParallelismContract::dp_ep(
                4,
                ember_core::EpCodec::Mxfp8,
                ember_core::EpCodec::Mxfp8,
                ember_core::EpExpertLayout::Interleaved,
                false,
            )
            .expect("valid DP4-EP4 contract"),
        )
        .expect("install DP4-EP4 parallelism");
    let mut seq = 100u64;
    let mut next_id = || {
        let v = seq;
        seq += 1;
        v
    };
    let start = world.dp_ep_start_or_join_batch(&[0], &mut next_id);
    assert_eq!(
        start,
        crate::rank_group::DpEpDispatchBatch::StartWave { wave_id: 100 }
    );
    assert_eq!(world.dp_ep_active_epoch(), Some(100));

    let joined = world.dp_ep_start_or_join_batch(&[1, 1], &mut next_id);
    assert_eq!(
        joined,
        crate::rank_group::DpEpDispatchBatch::JoinEpoch {
            epoch_wave: 100,
            join_wave_ids: vec![101, 102],
        }
    );
    assert_eq!(world.dp_ep_pending_joins_for(1), 2);
    // Double-release of 101 must NOT consume 102.
    world.dp_ep_join_consumed(1, 101);
    world.dp_ep_join_consumed(1, 101);
    assert_eq!(world.dp_ep_pending_joins_for(1), 1);
    // Releasing 102 drains pending_joins to 0 cleanly.
    world.dp_ep_join_consumed(1, 102);
    assert_eq!(world.dp_ep_pending_joins_for(1), 0);

    // Deferred join on rank 2 blocks `Done` (returns `WaitJoin`), and once
    // cleared all 4 ranks agree `Done` and retire `active_epoch`.
    let agree_all = |deferred_rank2: usize| {
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..4usize)
                .map(|rank| {
                    let w = Arc::clone(&world);
                    scope.spawn(move || {
                        let mut report = crate::rank_group::DpEpRankStepReport::default();
                        report.generation = 100;
                        report.continuous = true;
                        if rank == 2 {
                            report.deferred_joins = deferred_rank2;
                        }
                        w.dp_ep_agree_step(rank, report).expect("agree").0
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().expect("join"))
                .collect::<Vec<_>>()
        })
    };
    let waiting = agree_all(1);
    assert_eq!(waiting[0].kind, crate::rank_group::DpEpStepKind::WaitJoin);
    assert_eq!(world.dp_ep_active_epoch(), Some(100));

    let done = agree_all(0);
    assert_eq!(done[0].kind, crate::rank_group::DpEpStepKind::Done);
    assert_eq!(world.dp_ep_active_epoch(), None);

    // 4. Without the signed mask ABI the older DP-EP package still serves
    // native DSML turns through the parser.
    let cfg = SimConfig {
        max_batch: 4,
        ..SimConfig::default()
    };
    let dp_serving = sim4::sim::sim_serving(&cfg, 0, &world);
    let dsml_cfg = ember_core::tool_parser::ParserConfig::new(
        ember_core::tool_parser::NativeToolFormat::Dsml {
            tag_separator: " ".into(),
        },
    );
    assert!(!dp_serving.masks_native_request(Some(&dsml_cfg)));

    // 5. World-proxy client request carrying a forged `X-Ember-Dp-Ep-Join`
    //    header gets stripped by the front and completes cleanly on a live DP-EP
    //    world (never stalling the dispatch loop).
    let _serial = fuzz_gate_serial();
    let harness = DpEpHarness::boot_with(DpEpBootOpts {
        max_batch: 4,
        gather_ms: 10,
        initial_cohort: 1,
        continuous: true,
        mtp_only: false,
        packed_prefill: false,
        decode_ms: 0,
        page_tokens: None,
    });
    let mut stream =
        std::net::TcpStream::connect(("127.0.0.1", harness.front_port)).expect("connect front");
    stream
        .set_read_timeout(Some(Duration::from_secs(10)))
        .expect("read timeout");
    let body = serde_json::json!({
        "model": "deepseek-v4.1-flash",
        "messages": [{"role": "user", "content": "Forged join header test."}],
        "max_tokens": 2,
        "temperature": 0.0,
        "stream": false
    })
    .to_string();
    let raw_req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\n\
         Host: 127.0.0.1\r\n\
         Content-Type: application/json\r\n\
         {}: 0\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\r\n{}",
        crate::serve::dp_ep_wave::DP_EP_JOIN_HEADER,
        body.len(),
        body
    );
    std::io::Write::write_all(&mut stream, raw_req.as_bytes()).expect("write forged req");
    let mut raw_resp = String::new();
    std::io::Read::read_to_string(&mut stream, &mut raw_resp).expect("read forged resp");
    assert!(
        raw_resp.starts_with("HTTP/1.1 200"),
        "world proxy must strip client X-Ember-Dp-Ep-Join and serve cleanly: {raw_resp}"
    );
    harness.shutdown();
}

#[test]
fn dp_ep_demand_preserves_draft_eligibility_across_catalog_replacement() {
    let mut catalog = mtp_seam_catalog();
    let template = catalog.graphs[0].clone();
    let row = |name: &str| crate::mtp_serve::NamedSpecGraph {
        name: name.into(),
        graph: ember_core::mtp::SpecGraph::from_name(name).unwrap(),
        ..template.clone()
    };
    let wide = row("packed-speculative2x8-drafts0-tokens16");
    let tied = row("packed-speculative2x8-drafts4-tokens16");
    let narrow = row("speculative1x2");
    catalog.graphs = vec![narrow.clone(), tied.clone(), wide.clone()].into();
    // Last widest wins even when it draws no drafts. A narrower graph can
    // still disprove a pending-only vote.
    assert_eq!(
        catalog.dp_ep_demand_graphs(),
        Some((&wide.graph, Some(&narrow.graph)))
    );
    catalog.graphs = vec![wide, tied.clone()].into();
    assert_eq!(catalog.dp_ep_demand_graphs(), Some((&tied.graph, None)));
    catalog.graphs = Vec::new().into();
    assert_eq!(catalog.dp_ep_demand_graphs(), None);
}

#[test]
fn dp_ep_spec_graph_for_picks_narrowest_covering_batch_before_packed_capacity() {
    let world =
        crate::rank_group::RankWorld::with_gate_timeout(vec![0, 1, 2, 3], Duration::from_secs(5))
            .expect("world");
    world
        .install_parallelism(
            ember_core::ParallelismContract::dp_ep(
                4,
                ember_core::EpCodec::Mxfp4,
                ember_core::EpCodec::Mxfp8,
                ember_core::EpExpertLayout::Interleaved,
                false,
            )
            .expect("DP4-EP4 contract"),
        )
        .expect("install parallelism");
    let cfg = SimConfig {
        max_batch: 32,
        ..SimConfig::default()
    };
    let mut serving = sim4::sim::sim_serving(&cfg, 0, &world);
    // Exact dpep-export C_rank=32 speculative catalog (including both 32x8-t128 and 32x8-t256).
    let spec_names: &[&str] = &[
        "speculative1x1",
        "speculative2x1",
        "speculative4x1",
        "speculative8x1",
        "speculative16x1",
        "speculative32x1",
        "packed-speculative1x8-drafts7-tokens8",
        "packed-speculative2x8-drafts7-tokens16",
        "packed-speculative4x8-drafts7-tokens32",
        "packed-speculative8x8-drafts7-tokens64",
        "packed-speculative16x8-drafts7-tokens128",
        "packed-speculative32x8-drafts7-tokens128",
        "packed-speculative32x8-drafts7-tokens256",
    ];
    let mut catalog = mtp_seam_catalog();
    let template = catalog.graphs[0].clone();
    catalog.graphs = spec_names
        .iter()
        .map(|&name| {
            let graph = ember_core::mtp::SpecGraph::from_name(name).expect("valid spec graph");
            crate::mtp_serve::NamedSpecGraph {
                name: name.to_string(),
                device_prefix: graph.width > 1,
                graph,
                ..template.clone()
            }
        })
        .collect();
    serving.mtp_catalog = Some(catalog);

    // A pending-only vote is a per-lane fact, not a comparison between
    // aggregate demand and the number of lanes (a zero ceiling can mask a
    // two-row lane). Neither the sidecar pin nor a policy cap is optional.
    let lane = || super::mtp::mtp_advanced_live(41, 7, 8, &[]).0;
    let mut lanes = [lane(), lane()];
    lanes[0].mtp.as_mut().unwrap().limits.context_tokens = 0;
    serving.mtp_policy.draft_tokens = 1;
    let rank_lanes = crate::dp_ep_spec_policy::DpEpRankSpecLanes::default();
    let mut hazards = crate::dp_ep_spec_policy::DpEpLaneHazards::default();
    assert_eq!(
        serving.dp_ep_spec_demand(&lanes, Some((&rank_lanes, &mut hazards))),
        Some((2, false))
    );
    assert_eq!(hazards.len(), 1);
    assert_eq!(hazards.total_demand(8), 2);
    lanes[1].mtp.as_mut().unwrap().force_width_one = true;
    assert_eq!(serving.dp_ep_spec_demand(&lanes, None), Some((1, true)));
    lanes[1].mtp.as_mut().unwrap().force_width_one = false;
    serving.mtp_policy.draft_tokens = 0;
    assert_eq!(serving.dp_ep_spec_demand(&lanes, None), Some((1, true)));
    serving.mtp_policy.draft_tokens = 1;
    let sidecar = lanes[1].mtp.as_mut().unwrap();
    sidecar.limits.context_tokens = sidecar.lane.consumed + 1;
    assert_eq!(serving.dp_ep_spec_demand(&lanes, None), Some((1, true)));

    // Regression for #1609 bug where `packed` outranked `Reverse(batch)`, forcing
    // 16x8-tokens128 on C1..C64.
    assert_eq!(
        serving.dp_ep_spec_graph_for(1).unwrap().name,
        "packed-speculative1x8-drafts7-tokens8"
    );
    assert_eq!(
        serving.dp_ep_spec_graph_for(2).unwrap().name,
        "packed-speculative2x8-drafts7-tokens16"
    );
    assert_eq!(
        serving.dp_ep_spec_graph_for(3).unwrap().name,
        "packed-speculative4x8-drafts7-tokens32"
    );
    assert_eq!(
        serving.dp_ep_spec_graph_for(5).unwrap().name,
        "packed-speculative8x8-drafts7-tokens64"
    );
    assert_eq!(
        serving.dp_ep_spec_graph_for(9).unwrap().name,
        "packed-speculative16x8-drafts7-tokens128"
    );
    assert_eq!(
        serving.dp_ep_spec_graph_for(17).unwrap().name,
        "packed-speculative32x8-drafts7-tokens256"
    );
    // Tight packed selection when desired tokens fit 32x8-tokens128:
    assert_eq!(
        serving
            .dp_ep_spec_graph_for_tokens(17, Some(100))
            .unwrap()
            .name,
        "packed-speculative32x8-drafts7-tokens128"
    );
    assert_eq!(
        serving
            .dp_ep_spec_graph_for_tokens(17, Some(200))
            .unwrap()
            .name,
        "packed-speculative32x8-drafts7-tokens256"
    );

    // Multi-rank agreement: rank 0 (1 lane -> 1x8) + rank 1 (2 lanes -> 2x8)
    // + rank 2 (1 lane -> 1x8) must elect 2x8-tokens16, NOT 16x8-tokens128.
    let mut reports = vec![crate::rank_group::DpEpRankStepReport::default(); 4];
    for r in &mut reports {
        r.generation = 1;
    }
    reports[0].spec_lanes = 1;
    reports[0].spec_graph = Some("packed-speculative1x8-drafts7-tokens8".to_string());
    reports[0].spec_batch = 1;
    reports[0].spec_width = 8;
    reports[0].spec_packed = 8;
    reports[1].spec_lanes = 2;
    reports[1].spec_graph = Some("packed-speculative2x8-drafts7-tokens16".to_string());
    reports[1].spec_batch = 2;
    reports[1].spec_width = 8;
    reports[1].spec_packed = 16;
    reports[2].spec_lanes = 1;
    reports[2].spec_graph = Some("packed-speculative1x8-drafts7-tokens8".to_string());
    reports[2].spec_batch = 1;
    reports[2].spec_width = 8;
    reports[2].spec_packed = 8;
    let decisions: Vec<_> = std::thread::scope(|scope| {
        let handles: Vec<_> = reports
            .into_iter()
            .enumerate()
            .map(|(rank, report)| {
                let w = Arc::clone(&world);
                scope.spawn(move || w.dp_ep_agree_step(rank, report).expect("agree").0)
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    assert_eq!(
        decisions[0].kind,
        crate::rank_group::DpEpStepKind::Speculative
    );
    assert_eq!(decisions[0].graph, "packed-speculative2x8-drafts7-tokens16");
}

#[test]
fn dp_ep_prefill_upcast_co_schedules_smaller_compatible_rung_and_preserves_completeness() {
    let world =
        crate::rank_group::RankWorld::with_gate_timeout(vec![0, 1, 2, 3], Duration::from_secs(5))
            .expect("world");
    world
        .install_parallelism(
            ember_core::ParallelismContract::dp_ep(
                4,
                ember_core::EpCodec::Mxfp4,
                ember_core::EpCodec::Mxfp8,
                ember_core::EpExpertLayout::Interleaved,
                false,
            )
            .expect("DP4-EP4 contract"),
        )
        .expect("install parallelism");

    // 1. Homogeneous DP4-EP4 (ep_hetero_recv_tokens == 0):
    //    Rank 0 natively has `prefill128` (complete=true) + up-cast targets
    //    `terminal_prefill1024` and `terminal_prefill4096` (native=false).
    //    Rank 1 natively has `terminal_prefill1024` (complete=true) + up-cast target
    //    `terminal_prefill4096` (native=false).
    //    World MUST elect `terminal_prefill1024` (NEVER non-native `terminal_prefill4096`),
    //    and Rank 0 MUST join as active (`active_ranks = [true, true, false, false]`)!
    let mut reports = vec![crate::rank_group::DpEpRankStepReport::default(); 4];
    for r in &mut reports {
        r.generation = 1;
    }
    reports[0].prefill_candidates = vec![
        crate::rank_group::DpEpPrefillCandidate {
            graph: "prefill128".to_string(),
            tokens: 64,
            capacity: 128,
            native: true,
            complete: true,
        },
        crate::rank_group::DpEpPrefillCandidate {
            graph: "terminal_prefill1024".to_string(),
            tokens: 64,
            capacity: 1024,
            native: false,
            complete: true,
        },
        crate::rank_group::DpEpPrefillCandidate {
            graph: "terminal_prefill4096".to_string(),
            tokens: 64,
            capacity: 4096,
            native: false,
            complete: true,
        },
    ];
    reports[1].prefill_candidates = vec![
        crate::rank_group::DpEpPrefillCandidate {
            graph: "terminal_prefill1024".to_string(),
            tokens: 700,
            capacity: 1024,
            native: true,
            complete: true,
        },
        crate::rank_group::DpEpPrefillCandidate {
            graph: "terminal_prefill4096".to_string(),
            tokens: 700,
            capacity: 4096,
            native: false,
            complete: true,
        },
    ];
    let decisions: Vec<_> = std::thread::scope(|scope| {
        let handles: Vec<_> = reports
            .into_iter()
            .enumerate()
            .map(|(rank, report)| {
                let w = Arc::clone(&world);
                scope.spawn(move || w.dp_ep_agree_step(rank, report).expect("agree").0)
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    assert_eq!(decisions[0].kind, crate::rank_group::DpEpStepKind::Prefill);
    assert_eq!(decisions[0].graph, "terminal_prefill1024");
    assert_eq!(decisions[0].active_ranks, vec![true, true, false, false]);
    assert_eq!(decisions[0].local_live_tokens, vec![64, 700, 0, 0]);

    // 2. Completeness safety check in `Serving::dp_ep_upcast_targets`:
    //    On a terminal-prefill export, `prefill128` (complete) MUST up-cast to
    //    `terminal_prefill512`/`terminal_prefill1024` and NEVER to encoder-only
    //    `prefill512`/`prefill1024`.
    let cfg = SimConfig {
        max_batch: 4,
        ..SimConfig::default()
    };
    let mut serving = sim4::sim::sim_serving(&cfg, 0, &world);
    serving.contracts.model.graphs = vec![
        ember_core::GraphContract {
            name: "prefill128".to_string(),
            kind: crate::contract_stage::kind::PREFILL,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            pending_token: None,
            inputs: Vec::new(),
        },
        ember_core::GraphContract {
            name: "prefill512".to_string(),
            kind: crate::contract_stage::kind::PREFILL,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            pending_token: None,
            inputs: Vec::new(),
        },
        ember_core::GraphContract {
            name: "terminal_prefill512".to_string(),
            kind: crate::contract_stage::kind::TERMINAL_PREFILL,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            pending_token: None,
            inputs: Vec::new(),
        },
        ember_core::GraphContract {
            name: "prefill1024".to_string(),
            kind: crate::contract_stage::kind::PREFILL,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            pending_token: None,
            inputs: Vec::new(),
        },
        ember_core::GraphContract {
            name: "terminal_prefill1024".to_string(),
            kind: crate::contract_stage::kind::TERMINAL_PREFILL,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            pending_token: None,
            inputs: Vec::new(),
        },
    ];
    assert!(crate::contract_stage::is_ladder_prefill(
        &serving.contracts.model.graphs,
        &serving.contracts.model.graphs[0],
    ));
    assert!(!crate::contract_stage::is_ladder_prefill(
        &serving.contracts.model.graphs,
        &serving.contracts.model.graphs[1],
    ));
    assert!(crate::contract_stage::is_ladder_prefill(
        &serving.contracts.model.graphs,
        &serving.contracts.model.graphs[2],
    ));

    // 3. Fallback completeness parity when `graph` is absent from `contracts.model.graphs`:
    //    must mirror `is_ladder_prefill`'s twin rule rather than hardcoding `<= 256`.
    //    Declare `terminal_prefill128` (and omit `prefill128` itself): `prefill128` has a
    //    terminal twin so it MUST be classified encoder-only (`false`), whereas `prefill64`
    //    (no twin) is complete (`true`), and piped/packed graphs stay `false`.
    serving.contracts.model.graphs = vec![
        ember_core::GraphContract {
            name: "terminal_prefill128".to_string(),
            kind: crate::contract_stage::kind::TERMINAL_PREFILL,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            pending_token: None,
            inputs: Vec::new(),
        },
        ember_core::GraphContract {
            name: "terminal_prefill512".to_string(),
            kind: crate::contract_stage::kind::TERMINAL_PREFILL,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            pending_token: None,
            inputs: Vec::new(),
        },
    ];
    assert!(
        !serving.dp_ep_prefill_is_complete("prefill128"),
        "prefill128 with a terminal_prefill128 twin must be encoder-only even below 256"
    );
    assert!(!serving.dp_ep_prefill_is_complete("prefill512"));
    assert!(serving.dp_ep_prefill_is_complete("terminal_prefill128"));
    assert!(serving.dp_ep_prefill_is_complete("terminal_prefill1024"));
    assert!(serving.dp_ep_prefill_is_complete("prefill64"));
    assert!(!serving.dp_ep_prefill_is_complete("prefill8192-pipe"));
    assert!(!serving.dp_ep_prefill_is_complete("packed_prefill4x512"));

    // Non-terminal export: every non-packed single-lane prefill is complete.
    serving.contracts.model.graphs.clear();
    assert!(serving.dp_ep_prefill_is_complete("prefill1024"));
    assert!(!serving.dp_ep_prefill_is_complete("packed_prefill4x512"));
}

#[test]
fn dp_ep_hetero_recv_tokens_overlaps_full_main_and_isolates_encoder_and_draft_classes() {
    let world =
        crate::rank_group::RankWorld::with_gate_timeout(vec![0, 1, 2, 3], Duration::from_secs(5))
            .expect("world");
    world
        .install_parallelism(
            ember_core::ParallelismContract::dp_ep(
                4,
                ember_core::EpCodec::Mxfp4,
                ember_core::EpCodec::Mxfp8,
                ember_core::EpExpertLayout::Interleaved,
                false,
            )
            .and_then(|c| c.with_ep_hetero_recv_tokens(2048))
            .expect("DP4-EP4 hetero contract"),
        )
        .expect("install parallelism");

    let agree = |reports: Vec<crate::rank_group::DpEpRankStepReport>| {
        std::thread::scope(|scope| {
            let handles: Vec<_> = reports
                .into_iter()
                .enumerate()
                .map(|(rank, report)| {
                    let w = Arc::clone(&world);
                    scope.spawn(move || w.dp_ep_agree_step(rank, report).expect("agree").0)
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().unwrap())
                .collect::<Vec<_>>()
        })
    };

    // 1. FullMainOnly overlap: R0 terminal_prefill1024 (700) + R1 prefill128 (64)
    //    + R2 decode4 (4) + R3 speculative8x1 (8) -> all 4 ranks active, sum=776 <= 2048!
    let mut r1 = vec![crate::rank_group::DpEpRankStepReport::default(); 4];
    for r in &mut r1 {
        r.generation = 1;
        r.zero_live_full_main_graph = Some("decode1".into());
        r.zero_live_encoder_graph = Some("prefill512".into());
    }
    r1[0].prefill_candidates = vec![crate::rank_group::DpEpPrefillCandidate {
        graph: "terminal_prefill1024".to_string(),
        tokens: 700,
        capacity: 1024,
        native: true,
        complete: true,
    }];
    r1[1].prefill_candidates = vec![crate::rank_group::DpEpPrefillCandidate {
        graph: "prefill128".to_string(),
        tokens: 64,
        capacity: 128,
        native: true,
        complete: true,
    }];
    r1[2].decode_lanes = 4;
    r1[2].decode_graph = Some("decode4".to_string());
    r1[2].decode_tokens = 4;
    r1[3].spec_lanes = 8;
    r1[3].spec_graph = Some("packed-speculative8x8-drafts7-tokens64".to_string());
    r1[3].spec_batch = 8;
    r1[3].spec_width = 8;
    r1[3].spec_packed = 64;
    r1[3].spec_width_one_graph = Some("speculative8x1".to_string());
    let d1 = agree(r1);
    assert_eq!(d1[0].kind, crate::rank_group::DpEpStepKind::HeteroMain);
    assert_eq!(d1[0].active_ranks, vec![true, true, true, true]);
    assert_eq!(d1[0].local_live_tokens, vec![700, 64, 4, 8]);
    assert_eq!(
        d1[0].per_rank_actions,
        vec![
            crate::rank_group::DpEpRankAction::Prefill("terminal_prefill1024".to_string()),
            crate::rank_group::DpEpRankAction::Prefill("prefill128".to_string()),
            crate::rank_group::DpEpRankAction::Decode("decode4".to_string()),
            crate::rank_group::DpEpRankAction::SpecWidthOne("speculative8x1".to_string()),
        ]
    );
    assert_eq!(
        d1[0].graph,
        "hetero:terminal_prefill1024|prefill128|decode4|speculative8x1"
    );
    assert_eq!(
        d1[0].hetero_prefill_shape(),
        (true, true),
        "a FullMainOnly prefill must be able to carry a sibling decode/spec lane"
    );
    assert_eq!(
        d1[0].hetero_prefill_tokens(),
        (764, 764),
        "700 + 64 prefill tokens ride one decode/spec-bearing step"
    );
    let tel = world.dp_ep_step_telemetry();
    assert_eq!(
        (tel.hetero_prefill_steps, tel.hetero_prefill_decode_steps),
        (1, 1),
        "an achieved prefill+decode overlap must be counted: {tel:?}"
    );
    assert_eq!(
        (tel.hetero_prefill_tokens, tel.hetero_overlap_tokens),
        (764, 764),
        "an achieved overlap must count the hidden prefill tokens: {tel:?}"
    );

    // 2. EncoderOnly deadlock-class isolation: R0 prefill1024 (complete=false)
    //    + R1 prefill512 (complete=false) + R2 decode4 + R3 speculative8x1
    //    MUST NOT launch decode4/speculative8x1 against EncoderOnly prefills!
    let mut r2 = vec![crate::rank_group::DpEpRankStepReport::default(); 4];
    for r in &mut r2 {
        r.generation = 1;
        r.zero_live_full_main_graph = Some("decode1".into());
        r.zero_live_encoder_graph = Some("prefill512".into());
    }
    r2[0].prefill_candidates = vec![crate::rank_group::DpEpPrefillCandidate {
        graph: "prefill1024".to_string(),
        tokens: 900,
        capacity: 1024,
        native: true,
        complete: false,
    }];
    r2[1].prefill_candidates = vec![crate::rank_group::DpEpPrefillCandidate {
        graph: "prefill512".to_string(),
        tokens: 400,
        capacity: 512,
        native: true,
        complete: false,
    }];
    r2[2].decode_lanes = 4;
    r2[2].decode_graph = Some("decode4".to_string());
    r2[2].decode_tokens = 4;
    r2[3].spec_lanes = 8;
    r2[3].spec_width_one_graph = Some("speculative8x1".to_string());
    let d2 = agree(r2);
    assert_eq!(d2[0].kind, crate::rank_group::DpEpStepKind::HeteroMain);
    assert_eq!(d2[0].active_ranks, vec![true, true, false, false]);
    assert_eq!(
        d2[0].per_rank_actions,
        vec![
            crate::rank_group::DpEpRankAction::Prefill("prefill1024".to_string()),
            crate::rank_group::DpEpRankAction::Prefill("prefill512".to_string()),
            crate::rank_group::DpEpRankAction::ZeroLive("prefill512".to_string()),
            crate::rank_group::DpEpRankAction::ZeroLive("prefill512".to_string()),
        ]
    );
    assert_eq!(
        d2[0].hetero_prefill_shape(),
        (true, false),
        "an EncoderOnly prefill must never pair with a sibling decode/spec lane"
    );
    assert_eq!(
        d2[0].hetero_prefill_tokens(),
        (1_300, 0),
        "900 + 400 prefill tokens, none hidden behind decode"
    );
    let tel = world.dp_ep_step_telemetry();
    assert_eq!(
        (tel.hetero_prefill_steps, tel.hetero_prefill_decode_steps),
        (2, 1),
        "an EncoderOnly prefill step must count as a prefill but not as an overlap: {tel:?}"
    );
    assert_eq!(
        (tel.hetero_prefill_tokens, tel.hetero_overlap_tokens),
        (2_064, 764),
        "only the FullMainOnly step's tokens count as hidden: {tel:?}"
    );

    // 3. Budget cap enforcement: triggering prefill with 2500 tokens > hetero_cap (2048)
    //    must stay on homogeneous Prefill (default_max_ep = 4 * 4096 = 16384).
    let mut r3 = vec![crate::rank_group::DpEpRankStepReport::default(); 4];
    for r in &mut r3 {
        r.generation = 1;
    }
    r3[0].prefill_candidates = vec![crate::rank_group::DpEpPrefillCandidate {
        graph: "terminal_prefill4096".to_string(),
        tokens: 2500,
        capacity: 4096,
        native: true,
        complete: true,
    }];
    r3[1].decode_lanes = 4;
    r3[1].decode_graph = Some("decode4".to_string());
    r3[1].decode_tokens = 4;
    let d3 = agree(r3);
    assert_eq!(d3[0].kind, crate::rank_group::DpEpStepKind::Prefill);
    assert_eq!(d3[0].graph, "terminal_prefill4096");

    // 4. Fused draft isolation: when only speculative ranks exist, stay homogeneous
    //    `Speculative` (never mixing fused `draft_ep_collective` graphs in HeteroMain).
    let mut r4 = vec![crate::rank_group::DpEpRankStepReport::default(); 4];
    for r in &mut r4 {
        r.generation = 1;
    }
    r4[0].spec_lanes = 4;
    r4[0].spec_graph = Some("packed-speculative4x8-drafts7-tokens32".to_string());
    r4[0].spec_batch = 4;
    r4[0].spec_width = 8;
    r4[0].spec_packed = 32;
    r4[1].spec_lanes = 1;
    r4[1].spec_graph = Some("packed-speculative1x8-drafts7-tokens8".to_string());
    r4[1].spec_batch = 1;
    r4[1].spec_width = 8;
    r4[1].spec_packed = 8;
    let d4 = agree(r4);
    assert_eq!(d4[0].kind, crate::rank_group::DpEpStepKind::Speculative);
    assert_eq!(d4[0].graph, "packed-speculative4x8-drafts7-tokens32");

    // 5. Heterogeneous dense decode right-sizing: R0 decode16 + R1 decode1 + R2/R3 idle decode1.
    let mut r5 = vec![crate::rank_group::DpEpRankStepReport::default(); 4];
    for r in &mut r5 {
        r.generation = 1;
        r.zero_live_full_main_graph = Some("decode1".into());
    }
    r5[0].decode_lanes = 12;
    r5[0].decode_graph = Some("decode16".to_string());
    r5[0].decode_tokens = 12;
    r5[1].decode_lanes = 1;
    r5[1].decode_graph = Some("decode1".to_string());
    r5[1].decode_tokens = 1;
    let d5 = agree(r5);
    assert_eq!(d5[0].kind, crate::rank_group::DpEpStepKind::HeteroMain);
    assert_eq!(
        d5[0].per_rank_actions,
        vec![
            crate::rank_group::DpEpRankAction::Decode("decode16".to_string()),
            crate::rank_group::DpEpRankAction::Decode("decode1".to_string()),
            crate::rank_group::DpEpRankAction::ZeroLive("decode1".to_string()),
            crate::rank_group::DpEpRankAction::ZeroLive("decode1".to_string()),
        ]
    );
}

#[test]
fn dp_ep_hetero_overlap_telemetry_counts_riders_and_only_budget_parked_decode() {
    use crate::rank_group::{DpEpPrefillCandidate, DpEpRankStepReport, DpEpStepKind, RankWorld};

    let world =
        RankWorld::with_gate_timeout(vec![0, 1, 2, 3], Duration::from_secs(5)).expect("world");
    world
        .install_parallelism(
            ember_core::ParallelismContract::dp_ep(
                4,
                ember_core::EpCodec::Mxfp8,
                ember_core::EpCodec::Mxfp8,
                ember_core::EpExpertLayout::Interleaved,
                false,
            )
            .and_then(|c| c.with_ep_hetero_recv_tokens(2048))
            .expect("DP4-EP4 hetero contract"),
        )
        .expect("install parallelism");
    let agree = |reports: Vec<DpEpRankStepReport>| -> Arc<crate::rank_group::DpEpStepDecision> {
        std::thread::scope(|scope| {
            let handles: Vec<_> = reports
                .into_iter()
                .enumerate()
                .map(|(rank, report)| {
                    let w = Arc::clone(&world);
                    scope.spawn(move || w.dp_ep_agree_step(rank, report).expect("agree").0)
                })
                .collect();
            let decisions: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
            decisions[0].clone()
        })
    };
    let step = |reports: &mut [DpEpRankStepReport]| {
        for report in reports.iter_mut() {
            report.generation = 1;
        }
        agree(reports.to_vec())
    };
    // `epoch_sync` is private, so tests build a report by mutation, not by
    // struct update against `Default`.
    let owner = |graph: &str, capacity, tokens, complete| {
        let mut report = DpEpRankStepReport::default();
        report.prefill_candidates = vec![DpEpPrefillCandidate {
            graph: graph.to_string(),
            tokens,
            capacity,
            native: true,
            complete,
        }];
        report
    };
    let decode = |lanes, graph: &str| {
        let mut report = DpEpRankStepReport::default();
        report.decode_lanes = lanes;
        report.decode_graph = Some(graph.to_string());
        report.decode_tokens = lanes;
        report
    };

    // A complete owner of 2,000 rows leaves 48 rows of the 2,048 budget:
    // `decode4` rides beside it, and `decode64` fits the EP strip but not
    // what is left of the budget.
    let mixed = step(&mut [
        owner("terminal_prefill4096", 4096, 2000, true),
        decode(4, "decode4"),
        decode(64, "decode64"),
        DpEpRankStepReport::default(),
    ]);
    assert_eq!(mixed.kind, DpEpStepKind::HeteroMain);
    assert_eq!(mixed.local_live_tokens, vec![2000, 4, 0, 0]);
    assert_eq!(mixed.hetero_parked_decode, 1);
    let tel = world.dp_ep_step_telemetry();
    assert_eq!(tel.hetero_prefill_steps, 1);
    assert_eq!(tel.hetero_prefill_decode_steps, 1);
    assert_eq!(tel.hetero_decode_participants, 1);
    assert_eq!(tel.hetero_parked_decode_participants, 1);

    // Beside an encoder-only prefill nothing may mix. The waiting decode is
    // held by the collective class, not by the budget, so it is not parked.
    let encoder_idle = || {
        let mut report = DpEpRankStepReport::default();
        report.zero_live_encoder_graph = Some("prefill512".into());
        report
    };
    let mut waiting_decode = decode(4, "decode4");
    waiting_decode.zero_live_encoder_graph = Some("prefill512".into());
    let encoder_only = step(&mut [
        owner("prefill2048", 2048, 2000, false),
        waiting_decode,
        encoder_idle(),
        encoder_idle(),
    ]);
    assert_eq!(encoder_only.kind, DpEpStepKind::HeteroMain);
    assert_eq!(encoder_only.hetero_parked_decode, 0);

    // A decode-only heterogeneous step is not a prefill overlap.
    let full_main_idle = || {
        let mut report = DpEpRankStepReport::default();
        report.zero_live_full_main_graph = Some("decode1".into());
        report
    };
    let decode_only = step(&mut [
        decode(12, "decode16"),
        decode(1, "decode1"),
        full_main_idle(),
        full_main_idle(),
    ]);
    assert_eq!(decode_only.kind, DpEpStepKind::HeteroMain);
    let tel = world.dp_ep_step_telemetry();
    assert_eq!(tel.hetero_steps, 3);
    assert_eq!(tel.hetero_prefill_steps, 2);
    assert_eq!(tel.hetero_prefill_decode_steps, 1);
    assert_eq!(tel.hetero_decode_participants, 1);
    assert_eq!(tel.hetero_width_one_participants, 0);
    assert_eq!(tel.hetero_parked_decode_participants, 1);
}

#[test]
fn dp_ep_hetero_prefill_streak_yields_only_without_live_decode_overlap() {
    use crate::rank_group::{
        DpEpPrefillCandidate, DpEpRankAction as Action, DpEpRankStepReport as Report,
        DpEpStepKind as Kind, RankWorld,
    };

    let world = RankWorld::with_gate_timeout(vec![0, 1, 2, 3], Duration::from_secs(5)).unwrap();
    world
        .install_parallelism(
            ember_core::ParallelismContract::dp_ep(
                4,
                ember_core::EpCodec::Mxfp8,
                ember_core::EpCodec::Mxfp8,
                ember_core::EpExpertLayout::Interleaved,
                false,
            )
            .and_then(|c| c.with_ep_hetero_recv_tokens(8192))
            .unwrap(),
        )
        .unwrap();
    let agree = |reports: &[Report; 4], streak, continuous| {
        std::thread::scope(|scope| {
            let handles: Vec<_> = reports
                .iter()
                .cloned()
                .enumerate()
                .map(|(rank, mut report)| {
                    report.prefill_streak = streak;
                    report.continuous = continuous;
                    let world = &world;
                    scope.spawn(move || world.dp_ep_agree_step(rank, report).unwrap().0)
                })
                .collect();
            let mut decisions = handles.into_iter().map(|h| h.join().unwrap());
            let decision = decisions.next().unwrap();
            for peer in decisions {
                assert_eq!(peer, decision);
            }
            decision
        })
    };
    let prefill = |graph: &str, capacity, complete| DpEpPrefillCandidate {
        graph: graph.into(),
        tokens: capacity,
        capacity,
        native: true,
        complete,
    };
    let mut reports: [Report; 4] = Default::default();
    for r in &mut reports {
        r.generation = 1;
        r.zero_live_full_main_graph = Some("decode1".into());
        r.zero_live_encoder_graph = Some("prefill512".into());
    }
    reports[0]
        .prefill_candidates
        .push(prefill("prefill4096", 4096, false));
    reports[2].decode_lanes = 8;
    reports[2].decode_tokens = 8;
    reports[2].decode_graph = Some("decode8".into());

    // Both fit in the receive budget, but encoder-only prefill cannot mix with decode.
    // At streak zero and `prefill_waited == 0` with eight ready decode lanes,
    // prefill-only coalescing defers the 1-rank encoder prefill so decode runs
    // first; once the wait cap elapses, the 1-rank prefill runs and trips the
    // single-owner streak cap on the following round.
    let coalesced = agree(&reports, 0, true);
    assert_eq!(coalesced.kind, Kind::HeteroMain);
    assert_eq!(coalesced.local_live_tokens, [0, 0, 8, 0]);
    assert_eq!(
        coalesced.per_rank_actions[2],
        Action::Decode("decode8".into())
    );
    reports[0].prefill_waited = crate::dp_ep_schedule::DP_EP_COALESCE_MAX_DECODE_ROUNDS;
    let first = agree(&reports, 0, true);
    assert_eq!(first.kind, Kind::HeteroMain);
    assert_eq!(
        first.per_rank_actions,
        [
            Action::Prefill("prefill4096".into()),
            Action::ZeroLive("prefill512".into()),
            Action::ZeroLive("prefill512".into()),
            Action::ZeroLive("prefill512".into()),
        ]
    );
    assert_eq!(first.local_live_tokens, [4096, 0, 0, 0]);
    let streak = first.next_prefill_streak(0);
    assert_eq!(streak, 1);
    let decode = agree(&reports, streak, true);
    assert_eq!(decode.kind, Kind::HeteroMain);
    assert_eq!(decode.local_live_tokens, [0, 0, 8, 0]);
    assert_eq!(decode.per_rank_actions[2], Action::Decode("decode8".into()));
    let reset = decode.next_prefill_streak(streak);
    assert_eq!(reset, 0);
    assert_eq!(
        agree(&reports, reset, true).per_rank_actions,
        first.per_rank_actions
    );
    assert_eq!(
        agree(&reports, 1, false).per_rank_actions,
        first.per_rank_actions
    );

    let mut no_decode = reports.clone();
    no_decode[2].decode_lanes = 0;
    no_decode[2].decode_tokens = 0;
    no_decode[2].decode_graph = None;
    assert_eq!(
        agree(&no_decode, 1, true).per_rank_actions,
        first.per_rank_actions
    );

    // A terminal single-strip prefill can actually run alongside live decode:
    // never deferred or coalesced even at `prefill_waited == 0`.
    reports[0].prefill_waited = 0;
    reports[0].prefill_candidates[0] = prefill("terminal_prefill4096", 4096, true);
    let mixed = agree(&reports, 2, true);
    assert_eq!(mixed.kind, Kind::HeteroMain);
    assert_eq!(mixed.local_live_tokens, [4096, 0, 8, 0]);
    assert_eq!(
        mixed.per_rank_actions,
        [
            Action::Prefill("terminal_prefill4096".into()),
            Action::ZeroLive("decode1".into()),
            Action::Decode("decode8".into()),
            Action::ZeroLive("decode1".into()),
        ]
    );
    assert_eq!(mixed.next_prefill_streak(2), 0);

    let mut spec = no_decode;
    spec[0].prefill_waited = 0;
    spec[0]
        .prefill_candidates
        .clone_from(&reports[0].prefill_candidates);
    spec[2].spec_lanes = 8;
    spec[2].spec_graph = Some("packed-speculative8x8-drafts7-tokens64".into());
    spec[2].spec_batch = 8;
    spec[2].spec_width = 8;
    spec[2].spec_packed = 64;
    spec[2].spec_width_one_graph = Some("speculative8x1".into());
    // Downgrading multi-token speculation (`spec_width == 8`) to `SpecWidthOne`
    // coalesces behind W8 decode while `prefill_waited < 2` at `total_decode >= 8`,
    // then launches `HeteroMain` with `SpecWidthOne` once coalescing expires even
    // at `streak == 2` (streak interleaving applies only to prefill-only steps).
    let deferred_spec = agree(&spec, 2, true);
    assert_eq!(deferred_spec.kind, Kind::Speculative);
    assert_eq!(
        deferred_spec.graph,
        "packed-speculative8x8-drafts7-tokens64"
    );
    spec[0].prefill_waited = crate::dp_ep_schedule::DP_EP_COALESCE_SINGLE_OWNER_DECODE_ROUNDS;
    let mixed_spec = agree(&spec, 2, true);
    assert_eq!(mixed_spec.kind, Kind::HeteroMain);
    assert_eq!(mixed_spec.local_live_tokens, [4096, 0, 8, 0]);
    assert_eq!(
        mixed_spec.per_rank_actions[2],
        Action::SpecWidthOne("speculative8x1".into())
    );
    assert_eq!(mixed_spec.next_prefill_streak(2), 0);
    // Un-downgraded width-1 speculation (`spec_width == 1`) is never deferred.
    let mut w1_spec = spec.clone();
    w1_spec[0].prefill_waited = 0;
    w1_spec[2].spec_width = 1;
    w1_spec[2].spec_packed = 8;
    let w1_mixed = agree(&w1_spec, 2, true);
    assert_eq!(w1_mixed.kind, Kind::HeteroMain);
    assert_eq!(
        w1_mixed.per_rank_actions[2],
        Action::SpecWidthOne("speculative8x1".into())
    );
    spec[0].prefill_waited = 0;

    // Masked lanes cannot use the fused graph or its width-one alternate.
    // A signed verifier that exceeds the split budget is not runnable: retain
    // the ready prefill rather than failing the epoch or claiming mixed work.
    let verifier = "packed-verify8x4-drafts3-tokens32";
    spec[2].native_masked_spec = true;
    spec[2].masked_verifiers = Some(Arc::from([crate::mtp_serve::NamedSpecGraph {
        name: verifier.into(),
        graph: ember_core::mtp::SpecGraph {
            batch: 8,
            width: 4,
            drafts: 3,
            packed: 32,
        },
        device_prefix: true,
        draft_bindings: false,
        state_rows_per_request: 4,
        draft_cursor_lag: None,
    }]));
    spec[2].split_tokens = 32;
    spec[2].max_split_tokens = 16;
    let capped = agree(&spec, 1, true);
    assert_eq!(capped.kind, Kind::HeteroMain);
    assert_eq!(capped.local_live_tokens, [4096, 0, 0, 0]);
    assert_eq!(
        capped.per_rank_actions[2],
        Action::ZeroLive("decode1".into())
    );
    spec[2].max_split_tokens = 32;
    let verified = agree(&spec, capped.next_prefill_streak(1), true);
    assert_eq!(verified.kind, Kind::Speculative);
    assert_eq!(verified.graph, verifier);
    assert_eq!(verified.local_live_tokens, [0, 0, 32, 0]);
    assert_eq!(verified.next_prefill_streak(2), 0);

    // Two encoder owners on distinct native rungs: only one votes for the
    // homogeneous winner, but both actually progress in the heterogeneous plan.
    // Exhaust the coalescing wait to isolate the multi-owner streak allowance,
    // then verify it yields at `DP_EP_MAX_PREFILL_STREAK`.
    reports[0].prefill_waited = crate::dp_ep_schedule::DP_EP_COALESCE_MAX_DECODE_ROUNDS;
    reports[0].prefill_candidates[0] = prefill("prefill1024", 1024, false);
    reports[1]
        .prefill_candidates
        .push(prefill("prefill512", 512, false));
    let two = agree(&reports, 1, true);
    assert_eq!(two.kind, Kind::HeteroMain);
    assert_eq!(two.local_live_tokens, [1024, 512, 0, 0]);
    let streak = two.next_prefill_streak(1);
    assert_eq!(streak, 2);
    let due = agree(&reports, streak, true);
    assert_eq!(due.local_live_tokens, decode.local_live_tokens);
    assert_eq!(due.per_rank_actions, decode.per_rank_actions);
}

#[test]
fn dp_ep_sim4_hetero_wave_overlaps_prefill_and_decode_in_lockstep() {
    let _serial = fuzz_gate_serial();
    let harness = DpEpHarness::boot_with_hetero(
        DpEpBootOpts {
            max_batch: 4,
            gather_ms: 25,
            initial_cohort: 4,
            continuous: true,
            mtp_only: false,
            packed_prefill: false,
            decode_ms: 0,
            page_tokens: None,
        },
        2048,
    );

    // Issue 4 concurrent requests with ragged prompt lengths + output budgets so
    // some ranks finish prefill and enter decode while slower ranks still run
    // prefill chunks under `ep_hetero_recv_tokens = 2048`.
    let long_prompt = "alpha beta gamma delta ".repeat(60);
    let short_prompt = "short ping";
    let prompts = [
        (long_prompt.as_str(), 4usize),
        (short_prompt, 8usize),
        (long_prompt.as_str(), 3usize),
        (short_prompt, 6usize),
    ];
    let port = harness.front_port;
    let responses: Vec<String> = std::thread::scope(|scope| {
        let handles: Vec<_> = prompts
            .iter()
            .map(|&(content, max_tokens)| {
                scope.spawn(move || {
                    let body = serde_json::json!({
                        "model": "deepseek-v4.1-flash",
                        "messages": [{"role": "user", "content": content}],
                        "max_tokens": max_tokens,
                        "temperature": 0.0,
                        "stream": false
                    })
                    .to_string();
                    let raw_req = format!(
                        "POST /v1/chat/completions HTTP/1.1\r\n\
                         Host: 127.0.0.1\r\n\
                         Content-Type: application/json\r\n\
                         Content-Length: {}\r\n\
                         Connection: close\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    let mut stream =
                        TcpStream::connect(("127.0.0.1", port)).expect("connect front");
                    stream
                        .set_read_timeout(Some(Duration::from_secs(15)))
                        .expect("timeout");
                    stream.write_all(raw_req.as_bytes()).expect("write req");
                    let mut resp = String::new();
                    stream.read_to_string(&mut resp).expect("read resp");
                    resp
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    for (idx, resp) in responses.iter().enumerate() {
        assert!(
            resp.starts_with("HTTP/1.1 200"),
            "hetero request {idx} failed: {resp}"
        );
    }

    let tel = harness.world.dp_ep_step_telemetry();
    assert!(
        tel.hetero_steps > 0,
        "expected >= 1 heterogeneous prefill+decode overlap step, telemetry={tel:?}"
    );
    assert!(
        tel.hetero_prefill_steps > 0,
        "expected >= 1 prefill-anchored heterogeneous step, telemetry={tel:?}"
    );
    // EncoderOnly prefills never carry a decode/spec sibling, so this scenario
    // can show prefill tokens in hetero steps but no hidden ones; the exact
    // hidden-token count is pinned by the FullMainOnly class test above.
    assert!(
        tel.hetero_prefill_tokens > 0 && tel.hetero_overlap_tokens <= tel.hetero_prefill_tokens,
        "hetero prefill tokens must be counted and never exceed the carried total: {tel:?}"
    );
    let health = http_get(port, "/health");
    let (_, health_body) = health.split_once("\r\n\r\n").expect("health body");
    let health_doc: serde_json::Value = serde_json::from_str(health_body).expect("health JSON");
    assert_eq!(
        health_doc["dp_ep_router"]["hetero_steps"].as_u64(),
        Some(tel.hetero_steps),
        "/health must expose hetero_steps: {health_doc}"
    );
    // This scenario's admitted prefills are plain (EncoderOnly) rungs, so no
    // sibling decode rides them; the exact rider and hidden-token counts are
    // pinned by the two class tests above.
    assert!(
        tel.hetero_steps >= tel.hetero_prefill_steps
            && tel.hetero_prefill_steps >= tel.hetero_prefill_decode_steps
            && tel.hetero_overlap_tokens <= tel.hetero_prefill_tokens,
        "the hetero prefill funnel must be monotone: {tel:?}"
    );
    for (key, count) in [
        ("hetero_prefill_steps", tel.hetero_prefill_steps),
        (
            "hetero_prefill_decode_steps",
            tel.hetero_prefill_decode_steps,
        ),
        ("hetero_decode_participants", tel.hetero_decode_participants),
        (
            "hetero_width_one_participants",
            tel.hetero_width_one_participants,
        ),
        (
            "hetero_parked_decode_participants",
            tel.hetero_parked_decode_participants,
        ),
        ("hetero_prefill_tokens", tel.hetero_prefill_tokens),
        ("hetero_overlap_tokens", tel.hetero_overlap_tokens),
    ] {
        assert_eq!(
            health_doc["dp_ep_router"][key].as_u64(),
            Some(count),
            "/health must expose dp_ep_router.{key}: {health_doc}"
        );
    }
    assert_eq!(
        health_doc["dp_ep_router"]["upcast_prefill_steps"].as_u64(),
        Some(tel.upcast_prefill_steps),
        "/health must expose upcast_prefill_steps: {health_doc}"
    );
    assert_eq!(
        health_doc["dp_ep_router"]["upcast_refused_steps"].as_u64(),
        Some(tel.upcast_refused_steps),
        "/health must expose upcast_refused_steps: {health_doc}"
    );
    // Verify up-cast accepted & refused counters round-trip cleanly through `/health`.
    harness.world.note_dp_ep_upcast_prefill();
    harness.world.note_dp_ep_upcast_refused();
    let health_after = http_get(port, "/health");
    let (_, after_body) = health_after.split_once("\r\n\r\n").expect("health body");
    let after_doc: serde_json::Value = serde_json::from_str(after_body).expect("health JSON");
    assert_eq!(
        after_doc["dp_ep_router"]["upcast_prefill_steps"].as_u64(),
        Some(tel.upcast_prefill_steps + 1),
        "/health must reflect incremented upcast_prefill_steps: {after_doc}"
    );
    assert_eq!(
        after_doc["dp_ep_router"]["upcast_refused_steps"].as_u64(),
        Some(tel.upcast_refused_steps + 1),
        "/health must reflect incremented upcast_refused_steps: {after_doc}"
    );
    let logs = harness.snapshot_launches();
    for rank in 1..4 {
        assert_eq!(
            logs[rank], logs[0],
            "rank {rank} diverged from rank 0 at LaunchGate during hetero DP-EP wave"
        );
    }
    harness.shutdown();
}

#[test]
fn dp_ep_continuous_epoch_refreshes_metrics_snapshot_before_epoch_exits() {
    let _serial = fuzz_gate_serial();
    let harness = DpEpHarness::boot_with(DpEpBootOpts {
        max_batch: 4,
        gather_ms: 25,
        initial_cohort: 4,
        continuous: true,
        mtp_only: false,
        packed_prefill: false,
        decode_ms: 15,
        page_tokens: Some(128),
    });
    let front_port = harness.front_port;

    // Launch one long request (keeps the continuous DP-EP epoch running) and
    // four short requests spread across all 4 ranks (so rank 0 finishes a short
    // turn while the epoch is still active).
    let start = Arc::new(Barrier::new(5));
    let long_body = serde_json::json!({
        "model": "deepseek-v4.1-flash",
        "prompt_cache_key": "dp-ep-metrics-long",
        "messages": [{"role": "user", "content": "Hold the continuous epoch open."}],
        "max_tokens": 40,
        "temperature": 0.0,
        "stream": false
    })
    .to_string();
    let b_long = Arc::clone(&start);
    let long_handle = std::thread::spawn(move || {
        b_long.wait();
        http_post(front_port, "/v1/chat/completions", &long_body)
    });

    let mut short_handles = Vec::with_capacity(4);
    for idx in 0..4usize {
        let b = Arc::clone(&start);
        let body = serde_json::json!({
            "model": "deepseek-v4.1-flash",
            "prompt_cache_key": format!("dp-ep-metrics-short-{idx}"),
            "messages": [{"role": "user", "content": format!("Short turn {idx}.") }],
            "max_tokens": 2,
            "temperature": 0.0,
            "stream": false
        })
        .to_string();
        short_handles.push(std::thread::spawn(move || {
            b.wait();
            http_post(front_port, "/v1/chat/completions", &body)
        }));
    }

    for (idx, h) in short_handles.into_iter().enumerate() {
        let (status, _, body) = h.join().expect("short client");
        assert_eq!(status, 200, "short client {idx} failed: {body}");
    }

    // While the long request is still decoding inside the SAME continuous epoch
    // (before `handle_dp_ep_wave` returns), `/metrics` must already publish the
    // completed turn(s) instead of remaining frozen at 0.
    let epoch_still_active = harness.world.dp_ep_active_epoch().is_some();
    let metrics_resp = http_get(front_port, "/metrics");
    let (_, metrics_body) = metrics_resp
        .split_once("\r\n\r\n")
        .expect("metrics HTTP body");
    let req_total: u64 = metrics_body
        .lines()
        .find_map(|line| line.strip_prefix("ember_requests_total "))
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(0);
    let tok_total: u64 = metrics_body
        .lines()
        .find_map(|line| line.strip_prefix("ember_completion_tokens_total "))
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(0);

    let (long_status, _, long_resp) = long_handle.join().expect("long client");
    assert_eq!(long_status, 200, "long client failed: {long_resp}");
    assert!(
        epoch_still_active,
        "expected continuous epoch to still be running when short turns completed"
    );
    assert!(
        req_total >= 1 && tok_total >= 2,
        "expected live mid-epoch /metrics refresh (got requests={req_total}, tokens={tok_total}):\n{metrics_body}"
    );
    harness.shutdown();
}

#[test]
fn dp_ep_cross_batch_candidates_reach_b12_and_stop_at_two_wider_batches() {
    let world =
        crate::rank_group::RankWorld::with_gate_timeout(vec![0, 1, 2, 3], Duration::from_secs(5))
            .expect("world");
    let cfg = SimConfig::default();
    let mut serving = sim4::sim::sim_serving(&cfg, 0, &world);
    let mut catalog = mtp_seam_catalog();
    let template = catalog.graphs[0].clone();
    catalog.graphs = [
        "packed-speculative6x8-drafts7-tokens48",
        "packed-speculative6x8-drafts7-tokens18",
        "packed-speculative8x8-drafts7-tokens64",
        "packed-speculative8x8-drafts7-tokens24",
        "packed-speculative12x8-drafts7-tokens96",
        "packed-speculative12x8-drafts7-tokens58",
        "packed-speculative16x8-drafts7-tokens128",
    ]
    .iter()
    .map(|&name| {
        let graph = ember_core::mtp::SpecGraph::from_name(name).expect("valid spec graph");
        crate::mtp_serve::NamedSpecGraph {
            name: name.to_string(),
            device_prefix: graph.width > 1,
            graph,
            ..template.clone()
        }
    })
    .collect();
    serving.mtp_catalog = Some(catalog);

    let candidates = serving
        .dp_ep_spec_candidates_for_batch(6)
        .expect("native and two wider batches");
    let geometry: Vec<(usize, usize)> = candidates.iter().map(|c| (c.batch, c.packed)).collect();
    assert_eq!(
        geometry,
        vec![(6, 48), (6, 18), (8, 64), (8, 24), (12, 96), (12, 58)],
        "B6 must reach B12 directly without caching B16"
    );
}

#[test]
fn dp_ep_adaptive_spec_packed_explores_and_stays_lockstep_across_four_ranks() {
    let _serial = fuzz_gate_serial();
    let harness = DpEpHarness::boot_with(DpEpBootOpts {
        max_batch: 4,
        gather_ms: 25,
        initial_cohort: 4,
        continuous: true,
        mtp_only: true,
        packed_prefill: false,
        decode_ms: 0,
        page_tokens: Some(128),
    });
    let front_port = harness.front_port;

    // Submit 4 concurrent 120-token requests (1 per DP rank -> B=1, active_ranks=4,
    // fleet_tokens=32 >= 16). With `max_tokens = 120` and `width = 8`, every
    // lane still has `>= 23 >= 8` tokens remaining through the first 12 spec
    // rounds (`1 + 11 * 8 = 89`), so demand narrowing cannot fire there; any
    // tighter rung inside `spec_graphs[..12]` must come from adaptive
    // exploration while all 4 ranks still demand `tokens8`.
    let start = Arc::new(Barrier::new(4));
    let mut handles = Vec::with_capacity(4);
    for idx in 0..4usize {
        let b = Arc::clone(&start);
        let body = serde_json::json!({
            "model": "deepseek-v4.1-flash",
            "prompt_cache_key": format!("dp-ep-adaptive-p-{idx}"),
            "messages": [{"role": "user", "content": format!("Generate a detailed trace {idx}.") }],
            "max_tokens": 120,
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 0,
            "min_p": 0.0,
            "stream": false
        })
        .to_string();
        handles.push(std::thread::spawn(move || {
            b.wait();
            http_post(front_port, "/v1/chat/completions", &body)
        }));
    }

    for (idx, h) in handles.into_iter().enumerate() {
        let (status, _, body) = h.join().expect("client");
        assert_eq!(status, 200, "client {idx} failed: {body}");
    }

    let logs = harness.snapshot_launches();
    let spec_graphs: Vec<&str> = logs[0]
        .iter()
        .filter(|(_, _, g)| g.starts_with("packed-speculative"))
        .map(|(_, _, g)| g.as_str())
        .collect();
    assert!(
        spec_graphs.len() >= 12,
        "expected >= 12 speculative rounds for 120-token wave: {spec_graphs:?}"
    );
    let early = &spec_graphs[..12];
    assert!(
        early.contains(&"packed-speculative1x8-drafts7-tokens8"),
        "expected widest incumbent tokens8 in early full-demand rounds: {early:?}"
    );
    assert!(
        early.iter().any(|&g| {
            g.starts_with("packed-speculative1x8-drafts7-tokens")
                && g != "packed-speculative1x8-drafts7-tokens8"
        }),
        "expected adaptive controller to explore a tighter packed rung while all ranks still demand tokens8: {early:?}"
    );
    for rank in 1..4 {
        let r0: Vec<_> = logs[0]
            .iter()
            .filter(|(_, _, g)| g.starts_with("packed-speculative"))
            .collect();
        let rr: Vec<_> = logs[rank]
            .iter()
            .filter(|(_, _, g)| g.starts_with("packed-speculative"))
            .collect();
        assert_eq!(
            rr, r0,
            "rank {rank} diverged from rank 0 on adaptive speculative LaunchGate transcript"
        );
    }
    harness.shutdown();
}

#[test]
fn dp_ep_width_one_step_does_not_recount_stale_acceptance_estimate() {
    let world = crate::rank_group::RankWorld::with_gate_timeout(vec![0], Duration::from_secs(5))
        .expect("world");
    let cfg = SimConfig {
        max_batch: 4,
        ..SimConfig::default()
    };
    let mut serving = sim4::sim::sim_serving(&cfg, 0, &world);
    let mut catalog = mtp_seam_catalog();
    let template = catalog.graphs[0].clone();
    catalog.graphs = ["speculative1x1", "packed-speculative1x8-drafts7-tokens8"]
        .iter()
        .map(|&name| {
            let graph = ember_core::mtp::SpecGraph::from_name(name).expect("valid spec graph");
            crate::mtp_serve::NamedSpecGraph {
                name: name.to_string(),
                device_prefix: graph.width > 1,
                graph,
                ..template.clone()
            }
        })
        .collect();
    serving.mtp_catalog = Some(catalog);

    let (mut live, _dev, _plan) = super::mtp::mtp_advanced_live(41, 7, 16, &[]);
    let slot = live.slot;
    let generation = live.mtp.as_ref().expect("mtp").lane.generation;
    let prior_obs = crate::mtp_serve::AcceptanceEstimate::observed(7, 6);
    live.mtp.as_mut().expect("mtp").acceptance = prior_obs;
    serving.mtp_acceptance = prior_obs;
    let mut lives = vec![live];
    let mut rank_lanes = crate::dp_ep_spec_policy::DpEpRankSpecLanes::default();
    let mut first_error = None;

    let hooks = Hooks {
        world: Arc::clone(&world),
        rank: 0,
        ordinal: 0,
        launches: Arc::new(Mutex::new(Vec::new())),
        prefill_delay: Duration::ZERO,
        decode_delay: Arc::new(|_| Duration::ZERO),
        refuse_next_state: std::cell::Cell::new(false),
        perturbation: None,
        perturb_calls: std::cell::Cell::new(0),
        perturb_fired: Arc::new(AtomicBool::new(false)),
    };
    sim4::with_hooks(hooks, || {
        let (submitted, emitted, offered_trials, accepted_drafts) = serving
            .dp_ep_run_active_spec_step(
                &mut lives,
                "speculative1x1",
                1,
                &mut first_error,
                Some(&mut rank_lanes),
            )
            .expect("width-1 step succeeds");
        assert!(first_error.is_none(), "unexpected error: {first_error:?}");
        assert_eq!(submitted, 1);
        assert_eq!(emitted, 1);
        assert_eq!(
            (offered_trials, accepted_drafts),
            (0, 0),
            "width-1 step with offered == 0 must not recount stale acceptance"
        );
        assert_eq!(rank_lanes.get(slot, generation), (0.0, 0.0));
        assert_eq!(
            lives[0].mtp.as_ref().expect("mtp").acceptance,
            prior_obs,
            "width-1 step must preserve prior AcceptanceEstimate"
        );
        assert_eq!(
            serving.mtp_acceptance, prior_obs,
            "width-1 step must preserve leader Serving::mtp_acceptance"
        );

        // Follow with a real draft-bearing packed round and verify trials ARE recorded.
        let (submitted2, emitted2, offered_trials2, accepted_drafts2) = serving
            .dp_ep_run_active_spec_step(
                &mut lives,
                "packed-speculative1x8-drafts7-tokens8",
                2,
                &mut first_error,
                Some(&mut rank_lanes),
            )
            .expect("packed step succeeds");
        assert!(first_error.is_none(), "unexpected error: {first_error:?}");
        assert_eq!(submitted2, 1);
        assert!(emitted2 >= 2, "expected multi-token commit, got {emitted2}");
        assert!(offered_trials2 > 0);
        assert!(accepted_drafts2 > 0);
        assert!(rank_lanes.get(slot, generation).1 > 0.0);

        // Without a rank tracker the outer DP-EP wrapper does not restore
        // mtp_acceptance, so the packed replay round itself must publish the
        // leader's observed acceptance like the lone-lane and exact arms.
        let unset_prior = crate::mtp_serve::AcceptanceEstimate::default();
        serving.mtp_acceptance = unset_prior;
        lives[0].mtp.as_mut().expect("mtp").acceptance = unset_prior;
        let (submitted3, emitted3, offered3, accepted3) = serving
            .dp_ep_run_active_spec_step(
                &mut lives,
                "packed-speculative1x8-drafts7-tokens8",
                3,
                &mut first_error,
                None,
            )
            .expect("packed step without tracker succeeds");
        assert!(first_error.is_none(), "unexpected error: {first_error:?}");
        assert_eq!(submitted3, 1);
        assert!(emitted3 >= 2, "expected multi-token commit, got {emitted3}");
        assert_eq!((offered3, accepted3), (0, 0));
        let published = lives[0].mtp.as_ref().expect("mtp").acceptance;
        assert!(!published.prior, "packed round must observe acceptance");
        assert_eq!(
            serving.mtp_acceptance, published,
            "the packed DP-EP replay round must publish the leader's observed acceptance"
        );
    });
}

/// Assert one DP-EP wave decode step named its round: the leader's always-on
/// summary is keyed by the live-lane count (not the unset sentinel), a refused
/// plan adds no round, and the round key is cleared afterwards.
///
/// Called from inside a four-rank wave step, after the step returned, on the
/// rank that owns the leader summary.
pub(crate) fn assert_dp_ep_round_named(serving: &mut crate::serve::Serving, lanes: usize) {
    let key = format!("ember_planner_world_rounds_total{{lanes=\"{lanes}\"}} 1");
    let mut summary = String::new();
    serving
        .planner_summary
        .as_mut()
        .expect("leader planner summary")
        .render_prometheus(&mut summary);
    assert!(summary.contains(&key), "summary rounds:\n{summary}");
    assert!(
        !summary.contains("ember_planner_world_rounds_total{lanes=\"1\"}"),
        "a padded graph must key its own live lanes, not the unset sentinel:\n{summary}"
    );
    assert_eq!(serving.round_lanes, 0, "the round must close on success");

    // A refused plan (missing graph) must not become a counted round.
    let mut bad = vec![mtp_advanced_live(41, 7, 16, &[]).0];
    let refused = serving.dp_ep_run_active_spec_step(
        &mut bad,
        "packed-verify13x8-drafts7-tokens104",
        0,
        &mut None,
        None,
    );
    assert!(refused.is_err(), "a graph outside the catalog must refuse");
    assert_eq!(serving.round_lanes, 0, "the round must close on failure");
    let mut after = String::new();
    serving
        .planner_summary
        .as_mut()
        .expect("leader planner summary")
        .render_prometheus(&mut after);
    assert!(
        after.contains(&key),
        "a refused step must not add a round:\n{after}"
    );
    assert!(
        !after.contains("ember_planner_world_rounds_total{lanes=\"1\"}"),
        "the refused step's one bad lane must not become a counted round:\n{after}"
    );
}

#[test]
fn dp_ep_continuous_mid_wave_joins_consume_off_rank_pre_prep() {
    let _serial = fuzz_gate_serial();
    let harness = DpEpHarness::boot_with(DpEpBootOpts {
        max_batch: 4,
        gather_ms: 5,
        initial_cohort: 1,
        continuous: true,
        mtp_only: false,
        packed_prefill: false,
        decode_ms: 40,
        page_tokens: None,
    });
    let front_port = harness.front_port;

    let anchor_body = serde_json::json!({
        "model": "deepseek-v4.1-flash",
        "messages": [
            {"role": "system", "content": "Anchor decode lane keeping DP-EP epoch active."},
            {"role": "user", "content": "Emit twelve tokens steadily."}
        ],
        "max_tokens": 12,
        "temperature": 0.0,
        "stream": false
    })
    .to_string();
    let anchor =
        std::thread::spawn(move || http_post(front_port, "/v1/chat/completions", &anchor_body));

    wait_until("DP-EP continuous epoch active", || {
        harness.world.dp_ep_epoch_active()
    });
    // Give the anchor lane a moment to enter its 40ms simulated decode step so
    // arriving mid-wave joins sit in `work` while the background prep workers
    // finish JSON/template/BPE work off the rank thread.
    std::thread::sleep(Duration::from_millis(15));

    let mut joiners = Vec::new();
    for i in 0..4 {
        let body = serde_json::json!({
            "model": "deepseek-v4.1-flash",
            "messages": [
                {"role": "system", "content": format!("Mid-wave join session {i}.")},
                {"role": "user", "content": format!("Short reply for joiner {i}.")}
            ],
            "max_tokens": 4,
            "temperature": 0.0,
            "stream": i % 2 == 0
        })
        .to_string();
        joiners.push(std::thread::spawn(move || {
            http_post(front_port, "/v1/chat/completions", &body)
        }));
    }

    let (st_anchor, _, r_anchor) = anchor.join().expect("anchor thread");
    assert_eq!(st_anchor, 200, "anchor failed: {r_anchor}");
    for (i, handle) in joiners.into_iter().enumerate() {
        let (st, _, body) = handle.join().expect("joiner thread");
        assert_eq!(st, 200, "joiner {i} failed: {body}");
    }
    let hits = harness.world.batch_prep().dp_ep_hits();
    assert!(
        hits >= 2,
        "expected off-rank DP-EP pre-prep cache hits during 40ms decode shadow, got {hits}"
    );
    harness.shutdown();
}

#[test]
fn dp_ep_cold_shared_head_burst_reuses_pioneer_and_checkpoints_exact_ends() {
    let _serial = fuzz_gate_serial();
    let harness = DpEpHarness::boot_dsml_exact_continue(DpEpBootOpts {
        max_batch: 8,
        gather_ms: 25,
        initial_cohort: 16,
        continuous: true,
        mtp_only: true,
        packed_prefill: false,
        decode_ms: 0,
        page_tokens: Some(128),
    });
    let front_port = harness.front_port;

    let sys1 =
        "Shared system harness instructions for cold DP-EP burst pioneer gating. ".repeat(18);
    let sys2 = "Shared tool schema definitions across concurrent agent sessions. ".repeat(14);
    let bodies: Vec<String> = (0..16)
        .map(|i| {
            serde_json::json!({
                "model": "deepseek-v4.1-flash",
                "prompt_cache_key": format!("pioneer-burst-session-{i}"),
                "tools": [{
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "description": "Read a file",
                        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}
                    }
                }],
                "messages": [
                    {"role": "system", "content": sys1},
                    {"role": "system", "content": sys2},
                    {"role": "user", "content": format!("Unique task prompt number {i} for turn zero.")}
                ],
                "max_tokens": 4,
                "temperature": 0.0,
                "top_p": 1.0,
                "top_k": 0,
                "min_p": 0.0,
                "stream": false
            })
            .to_string()
        })
        .collect();

    // Wave 1 (cold): all 16 distinct sessions arrive concurrently with the same
    // shared system head. At most 1 per rank (<= 4 total) may run cold; all
    // remaining siblings must reuse the published shared head.
    let handles: Vec<_> = bodies
        .iter()
        .map(|body| {
            let body = body.clone();
            std::thread::spawn(move || http_post(front_port, "/v1/chat/completions", &body))
        })
        .collect();
    let mut cold_first = 0usize;
    let mut head_reused = 0usize;
    for (i, handle) in handles.into_iter().enumerate() {
        let (status, _, body) = handle.join().expect("wave 1 client");
        assert_eq!(status, 200, "wave 1 session {i} failed: {body}");
        let v: serde_json::Value = serde_json::from_str(&body).expect("wave 1 JSON");
        let cached = v["usage"]["prompt_tokens_details"]["cached_tokens"]
            .as_u64()
            .unwrap_or(0);
        if cached == 0 {
            cold_first += 1;
        } else {
            assert!(
                cached >= 128 && cached.is_multiple_of(128),
                "session {i} expected aligned shared-head hit, got cached={cached}"
            );
            head_reused += 1;
        }
    }
    assert!(
        cold_first <= 4,
        "at most one pioneer per rank should run cold (got cold_first={cold_first}, head_reused={head_reused})"
    );
    assert!(
        head_reused >= 12,
        "expected >= 12 simultaneous siblings to reuse pioneer's shared head (got {head_reused})"
    );

    // Wave 2 (re-opening same turn-0 prompts): siblings that admitted warm off
    // the shared head kept exact prompt-end checkpoints (`exact_end_ok == true`),
    // so they now hit `cached_tokens == prompt_tokens` (0 uncached tokens).
    let mut exact_hits = 0usize;
    for (i, body) in bodies.iter().enumerate() {
        let (status, _, resp) = http_post(front_port, "/v1/chat/completions", body);
        assert_eq!(status, 200, "wave 2 session {i} failed: {resp}");
        let v: serde_json::Value = serde_json::from_str(&resp).expect("wave 2 JSON");
        let prompt = v["usage"]["prompt_tokens"].as_u64().unwrap_or(0);
        let cached = v["usage"]["prompt_tokens_details"]["cached_tokens"]
            .as_u64()
            .unwrap_or(0);
        if prompt > 0 && cached == prompt {
            exact_hits += 1;
        }
    }
    assert!(
        exact_hits >= 12,
        "expected >= 12 exact full-prompt opening-turn hits in wave 2, got {exact_hits}"
    );
    let logs = harness.snapshot_launches();
    assert_matching_ep_round_sequences(&logs, "cold shared-head pioneer burst");
    harness.shutdown();
}

fn scrape_gauge_u64(port: u16, metric: &str) -> u64 {
    let resp = http_get(port, "/metrics");
    let (_, body) = resp.split_once("\r\n\r\n").unwrap_or(("", resp.as_str()));
    let prefix = format!("{metric} ");
    body.lines()
        .find_map(|line| line.strip_prefix(&prefix))
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(u64::MAX)
}

fn open_sse_stream_and_read_first_delta(port: u16, body: &str) -> TcpStream {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).expect("connect SSE client");
    stream
        .set_read_timeout(Some(Duration::from_secs(10)))
        .expect("set SSE read timeout");
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\n\
         Host: 127.0.0.1:{port}\r\n\
         Content-Type: application/json\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\r\n\
         {body}",
        body.len()
    );
    stream.write_all(req.as_bytes()).expect("write SSE POST");
    stream.flush().expect("flush SSE POST");

    let mut received = String::new();
    let mut buf = [0u8; 4096];
    let deadline = Instant::now() + Duration::from_secs(10);
    while Instant::now() < deadline {
        let n = stream.read(&mut buf).expect("read initial SSE delta");
        assert!(n > 0, "unexpected EOF before first SSE delta: {received}");
        received.push_str(&String::from_utf8_lossy(&buf[..n]));
        if received.contains("data: {") {
            assert!(
                received.starts_with("HTTP/1.1 200 OK"),
                "expected 200 SSE response: {received}"
            );
            return stream;
        }
    }
    panic!("timed out waiting for first SSE delta: {received}");
}

fn count_decode_launches(logs: &[Vec<LaunchRecord>]) -> usize {
    logs[0]
        .iter()
        .filter(|rec| {
            rec.2.starts_with("decode")
                || rec.2.contains("speculative")
                || rec.2.contains("packed-verify")
        })
        .count()
}

/// Reproduces the community bench duration-cut failure (`david/ember#2008`):
/// closing all active SSE client sockets mid-decode must stop GPU decode well
/// before `max_tokens`, drain `ember_active_requests` and
/// `ember_admission_queue_depth` to 0, and leave the 4-rank world healthy for
/// the next cell.
#[test]
fn dp_ep_streaming_cell_cut_stops_decoding_drains_active_requests_and_serves_next_cell() {
    let _serial = fuzz_gate_serial();
    let harness = DpEpHarness::boot_with(DpEpBootOpts {
        max_batch: 8,
        gather_ms: 15,
        initial_cohort: 8,
        continuous: true,
        mtp_only: false,
        packed_prefill: false,
        decode_ms: 5,
        page_tokens: Some(128),
    });
    let front_port = harness.front_port;

    let mut clients: Vec<TcpStream> = (0..8)
        .map(|i| {
            let body = serde_json::json!({
                "model": "deepseek-v4.1-flash",
                "prompt_cache_key": format!("cell-cut-session-{i}"),
                "messages": [{"role": "user", "content": format!("Generate a long story #{i}.") }],
                "max_tokens": 256,
                "temperature": 0.0,
                "stream": true
            })
            .to_string();
            std::thread::spawn(move || open_sse_stream_and_read_first_delta(front_port, &body))
        })
        .collect::<Vec<_>>()
        .into_iter()
        .map(|h| h.join().expect("SSE client opened"))
        .collect();

    // Cut the cell abruptly by closing every SSE socket simultaneously.
    clients.clear();

    wait_until("DP-EP world drains active and queued requests to 0", || {
        scrape_gauge_u64(front_port, "ember_active_requests") == 0
            && scrape_gauge_u64(front_port, "ember_admission_queue_depth") == 0
            && harness.world.dp_ep_active_epoch().is_none()
            && harness
                .world
                .dp_ep_router_snapshot()
                .is_some_and(|s| s.active_lanes.iter().all(|&n| n == 0))
    });

    let cut_logs = harness.snapshot_launches();
    assert_matching_ep_round_sequences(&cut_logs, "streaming cell cut");
    let decode_steps = count_decode_launches(&cut_logs);
    assert!(
        decode_steps > 0 && decode_steps < 80,
        "expected cancelled 256-token SSE cell to stop far before max_tokens (got {decode_steps} decode launches)"
    );
    assert!(
        harness.world.abort_reason().is_none(),
        "cell cut must not abort world: {:?}",
        harness.world.abort_reason()
    );

    // Follow-up cell runs cleanly on an idle world with zero leftover load.
    let follow_handles: Vec<_> = (0..4)
        .map(|i| {
            let body = serde_json::json!({
                "model": "deepseek-v4.1-flash",
                "prompt_cache_key": format!("next-cell-session-{i}"),
                "messages": [{"role": "user", "content": format!("Next cell prompt #{i}.") }],
                "max_tokens": 8,
                "temperature": 0.0,
                "stream": true
            })
            .to_string();
            std::thread::spawn(move || http_post(front_port, "/v1/chat/completions", &body))
        })
        .collect();
    for (i, h) in follow_handles.into_iter().enumerate() {
        let (status, _, resp) = h.join().expect("next cell client");
        assert_eq!(status, 200, "next cell request {i} failed: {resp}");
        assert!(
            resp.contains("data: [DONE]"),
            "next cell request {i} missing [DONE]: {resp}"
        );
    }
    wait_until("next cell drains cleanly", || {
        scrape_gauge_u64(front_port, "ember_active_requests") == 0
            && scrape_gauge_u64(front_port, "ember_admission_queue_depth") == 0
    });
    harness.shutdown();
}

/// Verifies both sibling isolation when only a subset of clients cancel AND
/// immediate cancellation of non-streaming (`stream: false`) requests that have
/// sent zero response bytes yet.
#[test]
fn dp_ep_partial_and_buffered_disconnects_stop_early_and_isolate_healthy_siblings() {
    let _serial = fuzz_gate_serial();
    let harness = DpEpHarness::boot_with(DpEpBootOpts {
        max_batch: 8,
        gather_ms: 20,
        initial_cohort: 5,
        continuous: true,
        mtp_only: false,
        packed_prefill: false,
        decode_ms: 5,
        page_tokens: Some(128),
    });
    let front_port = harness.front_port;

    let start = Arc::new(Barrier::new(5));
    // 2 healthy short streaming siblings that must complete normally.
    let healthy: Vec<_> = (0..2)
        .map(|i| {
            let b = Arc::clone(&start);
            let body = serde_json::json!({
                "model": "deepseek-v4.1-flash",
                "prompt_cache_key": format!("healthy-sibling-{i}"),
                "messages": [{"role": "user", "content": format!("Healthy request {i}.") }],
                "max_tokens": 12,
                "temperature": 0.0,
                "stream": true
            })
            .to_string();
            std::thread::spawn(move || {
                b.wait();
                http_post(front_port, "/v1/chat/completions", &body)
            })
        })
        .collect();

    // 2 long streaming clients that cancel after receiving their first delta.
    let cancel_sse: Vec<_> = (0..2)
        .map(|i| {
            let b = Arc::clone(&start);
            let body = serde_json::json!({
                "model": "deepseek-v4.1-flash",
                "prompt_cache_key": format!("cancel-sse-{i}"),
                "messages": [{"role": "user", "content": format!("Cancel streaming {i}.") }],
                "max_tokens": 256,
                "temperature": 0.0,
                "stream": true
            })
            .to_string();
            std::thread::spawn(move || {
                b.wait();
                let stream = open_sse_stream_and_read_first_delta(front_port, &body);
                drop(stream);
            })
        })
        .collect();

    // 1 long non-streaming buffered client (`stream: false`) that disconnects
    // before any response bytes are ever written by the server.
    let b_buf = Arc::clone(&start);
    let cancel_buffered = std::thread::spawn(move || {
        let body = serde_json::json!({
            "model": "deepseek-v4.1-flash",
            "prompt_cache_key": "cancel-buffered-0",
            "messages": [{"role": "user", "content": "Cancel buffered long decode."}],
            "max_tokens": 256,
            "temperature": 0.0,
            "stream": false
        })
        .to_string();
        b_buf.wait();
        let mut stream = TcpStream::connect(("127.0.0.1", front_port)).expect("connect buffered");
        let req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\n\
             Host: 127.0.0.1:{front_port}\r\n\
             Content-Type: application/json\r\n\
             Content-Length: {}\r\n\
             Connection: close\r\n\r\n\
             {body}",
            body.len()
        );
        stream.write_all(req.as_bytes()).expect("write buffered");
        stream.flush().expect("flush buffered");
        std::thread::sleep(Duration::from_millis(40));
        drop(stream);
    });

    for h in cancel_sse {
        h.join().expect("cancel SSE thread");
    }
    cancel_buffered.join().expect("cancel buffered thread");
    for (i, h) in healthy.into_iter().enumerate() {
        let (status, _, resp) = h.join().expect("healthy sibling");
        assert_eq!(status, 200, "healthy sibling {i} failed: {resp}");
        assert!(
            resp.contains("data: [DONE]"),
            "healthy sibling {i} missing [DONE]: {resp}"
        );
    }

    wait_until("partial & buffered cancels drain cleanly", || {
        scrape_gauge_u64(front_port, "ember_active_requests") == 0
            && scrape_gauge_u64(front_port, "ember_admission_queue_depth") == 0
            && harness.world.dp_ep_active_epoch().is_none()
    });
    let logs = harness.snapshot_launches();
    assert_matching_ep_round_sequences(&logs, "partial and buffered disconnects");
    let decode_steps = count_decode_launches(&logs);
    assert!(
        (10..80).contains(&decode_steps),
        "expected healthy 12-token siblings to finish while cancelled 256-token SSE and buffered lanes stopped early (got {decode_steps} decode launches)"
    );
    assert!(harness.world.abort_reason().is_none());
    harness.shutdown();
}

/// Same duration-cut check on a pure MTP speculative DP4-EP4 world
/// (`mtp_only: true`, zero dense `decode*` graphs) so the speculative deferred
/// publication and cancellation path is verified end-to-end.
#[test]
fn dp_ep_mtp_only_streaming_cell_cut_stops_speculative_decode_early() {
    let _serial = fuzz_gate_serial();
    let harness = DpEpHarness::boot_with(DpEpBootOpts {
        max_batch: 8,
        gather_ms: 15,
        initial_cohort: 8,
        continuous: true,
        mtp_only: true,
        packed_prefill: false,
        decode_ms: 5,
        page_tokens: Some(128),
    });
    let front_port = harness.front_port;

    let mut clients: Vec<TcpStream> = (0..8)
        .map(|i| {
            let body = serde_json::json!({
                "model": "deepseek-v4.1-flash",
                "prompt_cache_key": format!("mtp-cell-cut-{i}"),
                "messages": [{"role": "user", "content": format!("Speculative long output #{i}.") }],
                "max_tokens": 512,
                "temperature": 0.0,
                "top_p": 1.0,
                "top_k": 0,
                "min_p": 0.0,
                "stream": true
            })
            .to_string();
            std::thread::spawn(move || open_sse_stream_and_read_first_delta(front_port, &body))
        })
        .collect::<Vec<_>>()
        .into_iter()
        .map(|h| h.join().expect("MTP SSE opened"))
        .collect();

    clients.clear();

    wait_until("MTP-only DP-EP world drains to 0 after cell cut", || {
        scrape_gauge_u64(front_port, "ember_active_requests") == 0
            && scrape_gauge_u64(front_port, "ember_admission_queue_depth") == 0
            && harness.world.dp_ep_active_epoch().is_none()
            && harness
                .world
                .dp_ep_router_snapshot()
                .is_some_and(|s| s.active_lanes.iter().all(|&n| n == 0))
    });

    let logs = harness.snapshot_launches();
    assert_matching_ep_round_sequences(&logs, "MTP-only streaming cell cut");
    let spec_steps = count_decode_launches(&logs);
    assert!(
        spec_steps > 0 && spec_steps < 50,
        "expected cancelled 512-token MTP SSE cell to stop far before max_tokens (got {spec_steps} spec steps)"
    );
    assert!(harness.world.abort_reason().is_none());
    harness.shutdown();
}

/// End-to-end 4-rank DP4-EP4 lockstep verification of [`DpEpStepKind::HeteroSplit`]:
/// mid-wave cold arrivals execute `FullMainOnly` prefill on their owner rank while
/// sibling decoding ranks overlap full-width `packed-proposal` -> `packed-verify`
/// (`SplitVerify`) in strict lockstep across all four ranks with zero `SpecWidthOne`
/// downgrades.
#[test]
fn dp_ep_hetero_split_overlaps_prefill_and_full_width_split_verify_in_lockstep() {
    let _serial = fuzz_gate_serial();
    let fixture = DpEpSpecFixture::new(&[
        "speculative1x1",
        "speculative4x1",
        "packed-proposal4x8-drafts7",
        "packed-verify4x8-drafts7-tokens16",
        "packed-verify4x8-drafts7-tokens32",
    ]);
    let harness = DpEpHarness::boot_observed_spec(
        DpEpBootOpts {
            max_batch: 4,
            gather_ms: 5,
            initial_cohort: 0,
            continuous: true,
            mtp_only: true,
            packed_prefill: false,
            decode_ms: 15,
            page_tokens: Some(128),
        },
        8192,
        None,
        Some(fixture),
        true,
    );
    let front_port = harness.front_port;

    // Seed long-running decoding requests across ranks so decoding lanes stay live
    // throughout mid-wave cold arrivals regardless of host scheduling speed.
    let mut handles = Vec::new();
    for i in 0..3usize {
        let body = serde_json::json!({
            "model": "deepseek-v4.1-flash",
            "prompt_cache_key": format!("hetero-split-warm-{i}"),
            "messages": [{"role": "user", "content": format!("Warm decode anchor stream #{i} with steady output.")}],
            "max_tokens": 4096,
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 0,
            "min_p": 0.0,
            "stream": false
        })
        .to_string();
        handles.push(std::thread::spawn(move || {
            http_post(front_port, "/v1/chat/completions", &body)
        }));
    }

    // Wait until the initial warm epoch has entered active split-verify decode
    // (not merely its first prefill wave), then inject cold arrivals inside the
    // long warm decode window so `FullMainOnly` prefill deterministically
    // overlaps sibling `SplitVerify` ranks even under heavy `--test-threads=8` load.
    wait_until(
        "warm DP-EP epoch actively running split-verify decode before injecting cold arrivals",
        || {
            harness.world.dp_ep_active_epoch().is_some()
                && harness.snapshot_launches().iter().any(|rank_log| {
                    rank_log.iter().any(|(_, _, g)| {
                        g.starts_with("packed-proposal") || g.starts_with("packed-verify")
                    })
                })
        },
    );
    let spawn_cold = |j: usize| {
        let body = serde_json::json!({
            "model": "deepseek-v4.1-flash",
            "prompt_cache_key": format!("hetero-split-cold-{j}"),
            "messages": [{"role": "user", "content": format!("Cold arrival churn prompt #{j} overlapping active decode.")}],
            "max_tokens": 16,
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 0,
            "min_p": 0.0,
            "stream": false
        })
        .to_string();
        std::thread::spawn(move || http_post(front_port, "/v1/chat/completions", &body))
    };
    // Inject the first cold arrival alone and wait until it completes at least
    // one HeteroSplit overlap wave alongside the 3 live warm decode ranks.
    // Firing all 4 cold arrivals within 8ms (< decode_ms=15ms) can batch one
    // cold arrival onto every rank under heavy CI runner load, producing a
    // homogeneous all-prefill wave with 0 decode siblings.
    handles.push(spawn_cold(0));
    wait_until(
        "first cold arrival executes a HeteroSplit overlap wave alongside warm decode ranks",
        || {
            let tel = harness.world.dp_ep_step_telemetry();
            tel.hetero_split_steps >= 1 && tel.hetero_split_verify_participants >= 1
        },
    );
    for j in 1..4usize {
        std::thread::sleep(Duration::from_millis(2));
        handles.push(spawn_cold(j));
    }

    for (idx, h) in handles.into_iter().enumerate() {
        let (status, _, resp) = h.join().expect("hetero-split client thread");
        assert_eq!(status, 200, "hetero-split request {idx} failed: {resp}");
    }

    wait_until("HeteroSplit DP4-EP4 world drains cleanly", || {
        scrape_gauge_u64(front_port, "ember_active_requests") == 0
            && scrape_gauge_u64(front_port, "ember_admission_queue_depth") == 0
            && harness.world.dp_ep_active_epoch().is_none()
    });

    let logs = harness.snapshot_launches();
    assert_matching_ep_round_sequences(&logs, "DP4-EP4 HeteroSplit lockstep overlap");
    let tel = harness.world.dp_ep_step_telemetry();
    assert!(
        tel.hetero_split_steps >= 1 && tel.hetero_split_verify_participants >= 1,
        "expected cold arrivals during active decode to execute HeteroSplit waves, got {tel:?}"
    );
    assert_eq!(
        tel.hetero_width_one_participants, 0,
        "HeteroSplit must eliminate SpecWidthOne downgrades when split verifiers fit hetero_cap: {tel:?}"
    );
    assert!(
        logs[0]
            .iter()
            .any(|(_, _, g)| g.starts_with("hetero-split:")),
        "expected Phase-2 hetero-split LaunchGate entries in transcript: {:?}",
        logs[0]
    );
    assert!(harness.world.abort_reason().is_none());
    harness.shutdown();
}
