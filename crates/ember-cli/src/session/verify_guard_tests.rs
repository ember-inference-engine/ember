use super::*;
use crate::signed_fixture::{self, Opts, SECTION_BODIES};
use std::sync::atomic::{AtomicUsize, Ordering};

struct TempDir(std::path::PathBuf);

impl TempDir {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("ember-serve-verify-{}-{n}", std::process::id()));
        std::fs::create_dir_all(&path).unwrap();
        TempDir(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Write a package and its publisher profile, then run the exact loader
/// `serve`/`infer` share, catching a GPU-stage panic (see
/// `catch_gpu_panic`). Returns the loader's error text, or `None` when
/// the whole loader ran.
fn run_inner(
    dir: &TempDir,
    container: &[u8],
    publisher: &[u8],
) -> std::result::Result<Option<String>, String> {
    let pkg = dir.path().join("pkg.safetensors");
    std::fs::write(&pkg, container).unwrap();
    let profile = dir.path().join("publisher.json");
    std::fs::write(&profile, publisher).unwrap();
    match signed_fixture::catch_gpu_panic(|| {
        prepare_session_with(&pkg, &profile, "ns", 0, true, None, None)
    }) {
        // A refusal must be an error; on a no-driver cuda build the GPU
        // stage surfaces as a panic instead.
        Ok(Ok(_)) => Ok(None),
        Ok(Err(e)) => Ok(Some(e.to_string())),
        Err(panic) => Err(panic),
    }
}

/// Run the loader with a required-asset set (the `serve` path).
fn run_required(dir: &TempDir, container: &[u8], publisher: &[u8]) -> String {
    let pkg = dir.path().join("pkg.safetensors");
    std::fs::write(&pkg, container).unwrap();
    let profile = dir.path().join("publisher.json");
    std::fs::write(&profile, publisher).unwrap();
    match signed_fixture::catch_gpu_panic(|| {
        prepare_session_with_required(
            &pkg,
            &profile,
            "ns",
            0,
            true,
            None,
            &["tokenizer"],
            None,
            RankBootMode::Deferred,
        )
    }) {
        Ok(Ok(_)) => panic!("a package with no tokenizer must not load"),
        Ok(Err(e)) => e.to_string(),
        Err(panic) => panic!("a refusal must be an error, not a panic: {panic}"),
    }
}

/// As `run`, but with an explicit rank selection.
fn run_ranked(dir: &TempDir, container: &[u8], publisher: &[u8], rank: Option<usize>) -> String {
    let pkg = dir.path().join("pkg.safetensors");
    std::fs::write(&pkg, container).unwrap();
    let profile = dir.path().join("publisher.json");
    std::fs::write(&profile, publisher).unwrap();
    match signed_fixture::catch_gpu_panic(|| {
        prepare_session_with(&pkg, &profile, "ns", 0, true, None, rank)
    }) {
        Ok(Ok(_)) => panic!("prepare_session_with must not succeed on a test cell"),
        Ok(Err(e)) => e.to_string(),
        Err(panic) => panic!("a refusal must be an error, not a panic: {panic}"),
    }
}

/// The refusal shape: an error message, never a panic and never success.
fn run(dir: &TempDir, container: &[u8], publisher: &[u8]) -> String {
    match run_inner(dir, container, publisher) {
        Ok(None) => panic!("prepare_session_with must not succeed on a test cell"),
        Ok(Some(err)) => err,
        Err(panic) => panic!("a refusal must be an error, not a panic: {panic}"),
    }
}

/// The valid shape: `None` when the whole loader ran; otherwise whatever
/// stopped it past verification (an error, or the GPU-stage panic).
fn run_valid(dir: &TempDir, container: &[u8], publisher: &[u8]) -> Option<String> {
    match run_inner(dir, container, publisher) {
        Ok(None) => None,
        Ok(Some(err)) => Some(err),
        Err(panic) => Some(panic),
    }
}

/// Without the `cuda` feature `Cuda::new` bails with this exact message;
/// it is the marker for "execution moved past verification into the GPU
/// stage". A refusal that returns anything else proved it fired first.
#[cfg(not(feature = "cuda"))]
fn assert_reached_or_missed_the_gpu_stage(err: &str, reached: bool) {
    assert_eq!(
        err.contains("without the `cuda` feature"),
        reached,
        "unexpected GPU-stage state: {err}"
    );
}

#[cfg(feature = "cuda")]
fn assert_reached_or_missed_the_gpu_stage(err: &str, reached: bool) {
    // With the driver linked, reaching the GPU stage means cudarc tries
    // to load the driver library (a panic without one); a refusal that
    // never got there cannot mention it. The expected-error assertion in
    // each test is the primary ordering proof.
    assert_eq!(
        err.contains("dynamically load") || err.contains("cuInit") || err.contains("driver"),
        reached,
        "unexpected GPU-stage state: {err}"
    );
}

fn assert_refused_before_the_gpu_stage(err: &str) {
    assert_reached_or_missed_the_gpu_stage(err, false);
}

#[test]
fn a_valid_signed_package_passes_verification_and_reaches_the_gpu_stage() {
    let dir = TempDir::new();
    let f = signed_fixture::build(Opts::default());
    // The fixture is not trusted because the builder says so: the
    // product's own verifier must accept it before the seam is tested.
    let man = ember_core::Manifest::parse(&f.manifest).unwrap();
    crypto::verify_all(&man, &f.public_key()).unwrap();
    let out = run_valid(&dir, &f.container(), &f.publisher_profile());
    // `None` means the whole loader completed (a host with a working
    // driver and a visible device); that is proof past verification by
    // itself, so only a stopped loader has to name the GPU stage.
    if let Some(err) = &out {
        assert!(
            !err.contains("signature") && !err.contains("carries no"),
            "a valid signed package must not fail verification: {err}"
        );
        // And it must not have stopped before verification could pass:
        // the loader reaches the GPU stage (`Cuda::new`), which without
        // the cuda feature is exactly this bail, and with it is the
        // driver load (error or panic).
        assert_reached_or_missed_the_gpu_stage(err, true);
    }
}

#[test]
fn a_missing_required_asset_is_refused_before_the_gpu_stage() {
    let dir = TempDir::new();
    let f = signed_fixture::build(Opts::default());
    let err = run_required(&dir, &f.container(), &f.publisher_profile());
    assert!(
        err.contains("declares no required asset") && err.contains("tokenizer"),
        "a serve package without a tokenizer must be refused by name: {err}"
    );
    assert_refused_before_the_gpu_stage(&err);
}

#[test]
fn a_one_byte_tampered_group_body_is_refused() {
    let dir = TempDir::new();
    let f = signed_fixture::build(Opts::default());
    let mut manifest = f.manifest.clone();
    signed_fixture::flip_byte_inside(&mut manifest, SECTION_BODIES[1]);
    let err = run(
        &dir,
        &signed_fixture::container(&f.payload, &manifest),
        &f.publisher_profile(),
    );
    assert!(
        err.contains("group 2 signature invalid"),
        "unexpected error: {err}"
    );
    assert_refused_before_the_gpu_stage(&err);
}

#[test]
fn a_wrong_publisher_key_is_refused() {
    let dir = TempDir::new();
    let f = signed_fixture::build(Opts::default());
    let stranger = ed25519_dalek::SigningKey::from_bytes(&[77u8; 32])
        .verifying_key()
        .to_bytes();
    let err = run(
        &dir,
        &f.container(),
        &signed_fixture::publisher_profile(&stranger),
    );
    assert!(err.contains("signature invalid"), "unexpected error: {err}");
    assert_refused_before_the_gpu_stage(&err);
}

#[test]
fn a_section_without_a_signature_is_refused() {
    let dir = TempDir::new();
    let f = signed_fixture::build(Opts {
        unsigned_section: Some(2),
        ..Opts::default()
    });
    let err = run(&dir, &f.container(), &f.publisher_profile());
    assert!(
        err.contains("section 2 carries no signature"),
        "unexpected error: {err}"
    );
    assert_refused_before_the_gpu_stage(&err);
}

#[test]
fn a_missing_section_is_refused() {
    let dir = TempDir::new();
    let f = signed_fixture::build(Opts {
        missing_section: Some(3),
        ..Opts::default()
    });
    let err = run(&dir, &f.container(), &f.publisher_profile());
    assert!(
        err.contains("expected 4 sections, found 3"),
        "unexpected error: {err}"
    );
    assert_refused_before_the_gpu_stage(&err);
}

#[test]
fn a_truncated_package_is_refused() {
    let dir = TempDir::new();
    let f = signed_fixture::build(Opts::default());
    let mut bytes = f.container();
    bytes.truncate(bytes.len() - 16);
    let err = run(&dir, &bytes, &f.publisher_profile());
    assert!(err.contains("truncated package"), "unexpected error: {err}");
    assert_refused_before_the_gpu_stage(&err);
}

/// Run the serving loader with an explicit boot mode.
fn run_boot_loader(
    dir: &TempDir,
    container: &[u8],
    publisher: &[u8],
    rank: usize,
    boot: RankBootMode,
) -> String {
    let pkg = dir.path().join("pkg.safetensors");
    std::fs::write(&pkg, container).unwrap();
    let profile = dir.path().join("publisher.json");
    std::fs::write(&profile, publisher).unwrap();
    match signed_fixture::catch_gpu_panic(|| {
        prepare_session_with_required(&pkg, &profile, "ns", 0, true, None, &[], Some(rank), boot)
    }) {
        Ok(Ok(_)) => panic!("a multi-rank boot must end in the execution refusal"),
        Ok(Err(e)) => e.to_string(),
        Err(panic) => panic!("a refusal must be an error, not a panic: {panic}"),
    }
}

/// A fixed loopback address the loader can bind without racing the rest of
/// the test process: a live listener holds the ephemeral port on `127.0.0.1`,
/// while the loader binds the same port on the otherwise unused `127.77.0.1`
/// alias. A bind-close-reuse helper hands the port back to the kernel, so a
/// concurrent socket test can claim it before the boot binds it. Keep the
/// holder alive until the boot returns.
fn reserved_addr() -> (std::net::TcpListener, std::net::SocketAddr) {
    let holder = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = holder.local_addr().unwrap().port();
    (holder, std::net::SocketAddr::from(([127, 77, 0, 1], port)))
}

/// `count` distinct reserved addresses; see [`reserved_addr`].
fn reserved_addrs(count: usize) -> (Vec<std::net::TcpListener>, Vec<std::net::SocketAddr>) {
    let reserved: Vec<_> = (0..count).map(|_| reserved_addr()).collect();
    let mut holders = Vec::with_capacity(count);
    let mut addrs = Vec::with_capacity(count);
    for (holder, addr) in reserved {
        holders.push(holder);
        addrs.push(addr);
    }
    (holders, addrs)
}

#[test]
fn implicit_tp_uses_only_the_exact_visible_allocation_of_a_signed_world() {
    let dir = TempDir::new();
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures");
    let pkg = fixtures.join("abi5-payload2-content-id-v2.safetensors");
    let profile = fixtures.join("publisher-abi5-fixture.json");
    let legacy = signed_fixture::build(Opts {
        ranks: vec![None, Some(1)],
        ..Opts::default()
    });
    let discovered = implicit_tp_devices(&pkg, &profile, || Ok(2))
        .unwrap()
        .expect("the signed two-rank world is discovered");
    assert_eq!(discovered.devices, vec![0, 1]);
    // This signed TP fixture declares max_active = 16 per rank, hence C16 fleet.
    // TP must not acquire the DP-EP-only per-rank batch override.
    assert_eq!(discovered.declared_rank_slots, None);
    assert_eq!(discovered.declared_fleet_slots, Some(16));
    let wrong_degree = fixtures.join("abi5-payload2-content-id-two-rank.safetensors");
    let err = implicit_tp_devices(&wrong_degree, &profile, || panic!("incoherent degree queried CUDA"))
        .unwrap_err();
    assert!(err.to_string().contains("signed cluster declares world 1"));
    for visible in [0, 1, 4] {
        let err = implicit_tp_devices(&pkg, &profile, || Ok(visible)).unwrap_err();
        assert!(err.downcast_ref::<crate::serve::ConfigRefusal>().is_some());
        assert!(err.to_string().contains("--gpus"));
    }
    let foreign = dir.path().join("other-publisher.json");
    std::fs::write(&foreign, legacy.publisher_profile()).unwrap();
    assert!(
        implicit_tp_devices(&pkg, &foreign, || panic!("untrusted degree queried CUDA")).is_err()
    );
    let single = fixtures.join("abi5-payload2-content-id.safetensors");
    assert_eq!(
        implicit_tp_devices(&single, &profile, || panic!("single-rank queried CUDA")).unwrap(),
        None
    );
    let v4 = dir.path().join("v4.safetensors");
    std::fs::write(&v4, legacy.container()).unwrap();
    assert_eq!(
        implicit_tp_devices(&v4, &foreign, || panic!("format-4 queried CUDA")).unwrap(),
        None
    );
}

#[test]
fn a_two_rank_serve_without_a_peer_is_refused_by_name() {
    let dir = TempDir::new();
    let f = signed_fixture::build(Opts {
        ranks: vec![None, Some(1)],
        ..Opts::default()
    });
    let err = run_boot_loader(
        &dir,
        &f.container(),
        &f.publisher_profile(),
        0,
        RankBootMode::Required(None),
    );
    assert!(
        err.contains("needs its peer") && err.contains("--peer") && err.contains("rank-0-only"),
        "unexpected error: {err}"
    );
    assert_refused_before_the_gpu_stage(&err);
}

#[test]
fn a_two_rank_serve_boots_its_peer_then_refuses_execution() {
    if !crate::serve::run_isolated_test() {
        return;
    }
    let dir = TempDir::new();
    let f = signed_fixture::build(Opts {
        ranks: vec![None, Some(1)],
        ..Opts::default()
    });
    let pkg = dir.path().join("pkg.safetensors");
    std::fs::write(&pkg, f.container()).unwrap();
    let profile = dir.path().join("publisher.json");
    std::fs::write(&profile, f.publisher_profile()).unwrap();
    let raw = Package::open(&pkg).unwrap();
    let model_id = hex::encode(ember_core::crypto::sha256(&raw.manifest_raw));
    let timeout = std::time::Duration::from_secs(5);
    let (addrs, peers) = listening_peers(2, &model_id, timeout);
    let err = match signed_fixture::catch_gpu_panic(|| {
        prepare_session_with_required(
            &pkg,
            &profile,
            "ns",
            0,
            true,
            None,
            &[],
            Some(0),
            RankBootMode::Required(Some(ember_core::rank::RankBootOptions::two_rank(
                addrs[0], addrs[1], timeout,
            ))),
        )
    }) {
        Ok(Ok(_)) => panic!("a boot must still refuse graph execution"),
        Ok(Err(e)) => e.to_string(),
        Err(panic) => panic!("a refusal must be an error, not a panic: {panic}"),
    };
    let evidence = peers.into_iter().next().unwrap().join().unwrap();
    assert_eq!(evidence.rank, 1);
    assert_eq!(evidence.peers, [0]);
    assert_eq!(evidence.reduced, [3.0]);
    let self_evidence = take_last_boot_evidence(0, 2).expect("rank 0 boot evidence");
    assert_eq!(self_evidence.peers, [1]);
    assert_eq!(self_evidence.reduced, [3.0]);
    assert!(
        err.contains("rank 0 of 2") && err.contains("cannot execute a tensor-parallel rank"),
        "unexpected error: {err}"
    );
    assert_refused_before_the_gpu_stage(&err);
}

#[test]
fn a_two_rank_serve_with_an_absent_peer_times_out_typed() {
    let dir = TempDir::new();
    let f = signed_fixture::build(Opts {
        ranks: vec![None, Some(1)],
        ..Opts::default()
    });
    // The peer never answers. A deadline before connect is MissingPeer;
    // one during HELLO is HandshakeTimeout. Neither may fall through to execution.
    let silent = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = silent.local_addr().unwrap();
    let (_held, bind) = reserved_addr();
    let timeout = std::time::Duration::from_millis(200);
    let err = run_boot_loader(
        &dir,
        &f.container(),
        &f.publisher_profile(),
        0,
        RankBootMode::Required(Some(ember_core::rank::RankBootOptions::two_rank(
            bind, addr, timeout,
        ))),
    );
    use ember_core::rank::transport::{HandshakePhase, RendezvousError};
    let deadline_errors = [
        RendezvousError::MissingPeer { peer: 1, timeout },
        RendezvousError::HandshakeTimeout {
            addr,
            phase: HandshakePhase::WriteHello,
            timeout,
        },
        RendezvousError::HandshakeTimeout {
            addr,
            phase: HandshakePhase::ReadHello,
            timeout,
        },
    ];
    assert!(
        deadline_errors.iter().any(|error| err == error.to_string()),
        "unexpected error: {err}"
    );
    assert!(
        !err.contains("cannot execute a tensor-parallel rank"),
        "the absent peer must be refused before execution: {err}"
    );
}

/// Explicit ranked peers for every rank other than `rank`.
fn ranked_peers(
    rank: usize,
    addrs: &[std::net::SocketAddr],
) -> Vec<ember_core::rank::transport::RankEndpoint> {
    (0..addrs.len())
        .filter(|peer| *peer != rank)
        .map(|peer| ember_core::rank::transport::RankEndpoint::new(peer, addrs[peer]))
        .collect()
}

/// The lowest rank only dials. Bind every accepting rank before running the
/// loader: merely starting a thread does not make its listener ready.
fn listening_peers(
    degree: usize,
    model: &str,
    timeout: std::time::Duration,
) -> (
    Vec<std::net::SocketAddr>,
    Vec<std::thread::JoinHandle<ember_core::rank::RankBootEvidence>>,
) {
    use ember_core::rank::transport::{Rendezvous, RendezvousConfig, PROTOCOL_VERSION};
    let listeners: Vec<_> = (1..degree)
        .map(|rank| {
            let config = RendezvousConfig::loopback(rank, degree, PROTOCOL_VERSION, model);
            Rendezvous::bind(config.with_timeout(timeout)).unwrap()
        })
        .collect();
    // Use a distinct loopback address for the loader. The first listener
    // owns its port until every rank has arrived, so concurrent copies of
    // this fixture cannot claim the same rank-zero endpoint.
    let mut addrs = vec![std::net::SocketAddr::from((
        [127, 77, 0, 1],
        listeners[0].local_addr().port(),
    ))];
    addrs.extend(listeners.iter().map(Rendezvous::local_addr));
    let peers = listeners
        .into_iter()
        .enumerate()
        .map(|(index, listener)| {
            let endpoints = ranked_peers(index + 1, &addrs);
            std::thread::spawn(move || {
                ember_core::rank::boot::boot_listening_rank(listener, endpoints).unwrap()
            })
        })
        .collect();
    (addrs, peers)
}

/// A real four-rank serve: rank 0 goes through the loader's verified boot
/// while ranks 1..3 rendezvous on already-bound listeners.
/// Every rank must observe the rank+1 total (10.0), and the loader must
/// still end in the execution refusal naming rank 0 of 4.
#[test]
fn a_four_rank_serve_boots_all_peers_then_refuses_execution() {
    if !crate::serve::run_isolated_test() {
        return;
    }
    let dir = TempDir::new();
    let f = signed_fixture::build(Opts {
        ranks: vec![None, Some(1), Some(2), Some(3)],
        ..Opts::default()
    });
    let pkg = dir.path().join("pkg.safetensors");
    std::fs::write(&pkg, f.container()).unwrap();
    let profile = dir.path().join("publisher.json");
    std::fs::write(&profile, f.publisher_profile()).unwrap();
    let raw = Package::open(&pkg).unwrap();
    let model_id = hex::encode(ember_core::crypto::sha256(&raw.manifest_raw));
    let timeout = std::time::Duration::from_secs(10);
    let (addrs, peers) = listening_peers(4, &model_id, timeout);
    let err = match signed_fixture::catch_gpu_panic(|| {
        prepare_session_with_required(
            &pkg,
            &profile,
            "ns",
            0,
            true,
            None,
            &[],
            Some(0),
            RankBootMode::Required(Some(ember_core::rank::RankBootOptions {
                bind: addrs[0],
                peer: None,
                peers: ranked_peers(0, &addrs),
                timeout,
            })),
        )
    }) {
        Ok(Ok(_)) => panic!("a boot must still refuse graph execution"),
        Ok(Err(error)) => error.to_string(),
        Err(panic) => panic!("a refusal must be an error, not a panic: {panic}"),
    };
    for (index, handle) in peers.into_iter().enumerate() {
        let rank = index + 1;
        let evidence = handle
            .join()
            .unwrap_or_else(|_| panic!("rank {rank} thread panicked"));
        assert_eq!(evidence.rank, rank);
        let expected_peers: Vec<usize> = (0..4).filter(|peer| *peer != rank).collect();
        assert_eq!(evidence.peers, expected_peers);
        assert_eq!(evidence.reduced, [10.0]);
    }
    let rank0 = take_last_boot_evidence(0, 4).expect("rank 0 boot evidence");
    assert_eq!(rank0.peers, [1, 2, 3]);
    assert_eq!(rank0.reduced, [10.0]);
    assert_eq!(
        rank0
            .peer_addrs
            .iter()
            .map(|(rank, _)| *rank)
            .collect::<Vec<_>>(),
        [1, 2, 3]
    );
    assert!(
        err.contains("rank 0 of 4") && err.contains("cannot execute a tensor-parallel rank"),
        "unexpected error: {err}"
    );
    assert!(
        !err.contains("supports"),
        "a degree-4 boot must not be refused by degree support: {err}"
    );
    assert_refused_before_the_gpu_stage(&err);
}

#[test]
fn a_four_rank_serve_without_peers_is_refused_by_name() {
    let dir = TempDir::new();
    let f = signed_fixture::build(Opts {
        ranks: vec![None, Some(1), Some(2), Some(3)],
        ..Opts::default()
    });
    let err = run_boot_loader(
        &dir,
        &f.container(),
        &f.publisher_profile(),
        0,
        RankBootMode::Required(None),
    );
    assert!(
        err.contains("rank 0 of 4")
            && err.contains("needs its peer")
            && err.contains("--peer")
            && err.contains("rank-0-only"),
        "unexpected error: {err}"
    );
    assert_refused_before_the_gpu_stage(&err);
}

const DEGREE_FOUR_NO_PARTIAL_CHILD: &str = "EMBER_DEGREE_FOUR_NO_PARTIAL_CHILD";

/// A four-rank package must not emit rendezvous or collective evidence
/// without a full peer table. The child process runs the real loader so
/// this test can assert on its exact stdout: a `Required(None)` refusal and
/// a partial two-peer table both stop before any `[ OK ] Rendezvous.` or
/// `[ OK ] Collective.` line can appear.
#[test]
fn a_degree_four_boot_without_a_full_peer_table_never_emits_evidence() {
    let exe = std::env::current_exe().expect("test executable");
    let output = std::process::Command::new(exe)
        .args([
            "--exact",
            "session::verify_guard_tests::a_degree_four_partial_boot_child",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(DEGREE_FOUR_NO_PARTIAL_CHILD, "1")
        .output()
        .expect("run the degree-four child");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "degree-four child failed: stdout={stdout}\nstderr={stderr}"
    );
    let child_line = |prefix: &str| {
        stdout
            .lines()
            .find(|line| line.contains(prefix))
            .unwrap_or_else(|| panic!("missing {prefix} line: {stdout}\n{stderr}"))
    };
    let no_peer = child_line("CHILD-NO-PEER=");
    let partial = child_line("CHILD-PARTIAL=");
    assert!(
        no_peer.contains("rank 0 of 4") && no_peer.contains("--peer"),
        "Required(None) must name the degree and the peer flag: {no_peer}"
    );
    assert!(
        partial.contains("peer table needs exactly ranks 0..4")
            && partial.contains("missing [2, 3]"),
        "a partial table must name every missing peer: {partial}"
    );
    assert!(
        !stdout.contains("[    OK    ] Rendezvous.")
            && !stdout.contains("[    OK    ] Collective."),
        "a degree-4 package emitted boot evidence without a full peer table: {stdout}"
    );
}

#[test]
fn a_degree_four_partial_boot_child() {
    if std::env::var_os(DEGREE_FOUR_NO_PARTIAL_CHILD).is_none() {
        return;
    }
    let dir = TempDir::new();
    let f = signed_fixture::build(Opts {
        ranks: vec![None, Some(1), Some(2), Some(3)],
        ..Opts::default()
    });
    let no_peer = run_boot_loader(
        &dir,
        &f.container(),
        &f.publisher_profile(),
        0,
        RankBootMode::Required(None),
    );
    serve_out!("CHILD-NO-PEER={no_peer}");
    let (_held, addrs) = reserved_addrs(4);
    let partial = run_boot_loader(
        &dir,
        &f.container(),
        &f.publisher_profile(),
        0,
        RankBootMode::Required(Some(ember_core::rank::RankBootOptions {
            bind: addrs[0],
            peer: None,
            peers: vec![ember_core::rank::transport::RankEndpoint::new(1, addrs[1])],
            timeout: std::time::Duration::from_millis(500),
        })),
    );
    serve_out!("CHILD-PARTIAL={partial}");
}

#[test]
fn a_single_rank_package_never_enters_the_peer_boot() {
    // The boot options name a real free address with no peer. A single-rank
    // package must ignore them entirely and reach the plan/GPU stage. The
    // old 127.0.0.1:1 bind was vacuous: a permission/bind error was not a
    // boot error, so the assertion could pass even if the boot was entered.
    let dir = TempDir::new();
    let f = signed_fixture::build(Opts::default());
    let pkg = dir.path().join("pkg.safetensors");
    std::fs::write(&pkg, f.container()).unwrap();
    let profile = dir.path().join("publisher.json");
    std::fs::write(&profile, f.publisher_profile()).unwrap();
    let (_held, addrs) = reserved_addrs(2);
    let (bind, peer) = (addrs[0], addrs[1]);
    let outcome = match signed_fixture::catch_gpu_panic(|| {
        prepare_session_with_required(
            &pkg,
            &profile,
            "ns",
            0,
            true,
            None,
            &[],
            Some(0),
            RankBootMode::Required(Some(ember_core::rank::RankBootOptions::two_rank(
                bind,
                peer,
                std::time::Duration::from_millis(200),
            ))),
        )
    }) {
        Ok(Ok(_)) => None,
        Ok(Err(error)) => Some(error.to_string()),
        Err(panic) => Some(panic),
    };
    if let Some(error) = outcome {
        assert!(
            !error.contains("needs its peer")
                && !error.contains("timed out")
                && !error.contains("HELLO")
                && !error.contains("supports"),
            "a single-rank package entered the peer boot: {error}"
        );
        // And it must have run past the multi-rank seam to the device
        // stage, not stopped earlier for an unrelated reason.
        assert_reached_or_missed_the_gpu_stage(&error, true);
    }
}

#[test]
fn a_selected_rank_of_a_two_rank_package_is_refused_after_verification() {
    // A correctly signed two-rank package with an explicit rank must get
    // through selection and per-rank verification, then refuse execution
    // by name. If this fails, the loader either served rank 0 silently or
    // re-labelled the rank boundary as a signature failure.
    let dir = TempDir::new();
    let f = signed_fixture::build(Opts {
        ranks: vec![None, Some(1)],
        ..Opts::default()
    });
    let err = run_ranked(&dir, &f.container(), &f.publisher_profile(), Some(1));
    assert!(
        err.contains("rank 1 of 2") && err.contains("cannot execute a tensor-parallel rank"),
        "unexpected error: {err}"
    );
    assert_refused_before_the_gpu_stage(&err);
}

/// The loader must hand the package's signed CUDA context to the configured
/// constructor. Reverting its device open to `Cuda::new(gpu)` leaves the
/// seam's counter at its reset value, so this fails even though every
/// existing fixture (all-zero context) stays green.
#[test]
fn the_loader_applies_the_packages_configured_cuda_context() {
    let dir = TempDir::new();
    let f = signed_fixture::build(Opts {
        context: Some(ember_core::manifest::CudaContext {
            flags: 24,
            cache: 3,
            limits: vec![ember_core::manifest::CudaLimit {
                id: 6,
                value: 25_165_824,
            }],
        }),
        ..Opts::default()
    });
    // Cache mode 3 is used by no other fixture, and fetch_max keeps a
    // parallel default fixture (cache 0) from disturbing it.
    reset_configured_cache();
    let out = run_valid(&dir, &f.container(), &f.publisher_profile());
    assert_eq!(
        last_configured_cache(),
        3,
        "the loader must open the device through the configured constructor \
         with the package's context; stopped at: {out:?}"
    );
    assert!(
        last_deferred_stack_limit(),
        "prepare_session_admitted must defer CU_LIMIT_STACK_SIZE until pre-module ELF64 analysis"
    );
    // Verification must not have refused the package; stopping at the GPU
    // stage on this driverless cell is expected.
    if let Some(err) = &out {
        assert!(
            !err.contains("signature") && !err.contains("carries no"),
            "a valid signed package must not fail verification: {err}"
        );
    }
}
