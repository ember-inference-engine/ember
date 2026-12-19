//! The session: loading a package onto a device, building the publisher's graphs
//! from a frame, and reading the runtime's state back.
//!
//! These are the pieces `infer` and `serve` share and neither owns: the loader,
//! the graph builder with its per-graph diagnostic knobs, the completion-record
//! reader and the row locator.

use anyhow::{bail, Context, Result};
use ember_core::{KvHygiene, Metadata, Package};
use std::path::Path;

use crate::*;

/// One process-wide authentication at a time. Held only while a package is
/// opened/parsed or its stored image is verified; the GPU mapping below runs
/// concurrently on every rank.
static AUTH_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

pub(crate) fn auth_lock() -> std::sync::MutexGuard<'static, ()> {
    AUTH_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// One process-wide boot reporter. A same-process rank world has four sessions
/// loading at once; they share one progress thread rather than printing four
/// copies of the same process-wide counter.
static LOAD_ACTIVE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static LOAD_REPORTER: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static LOAD_TARGET: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// The coalesced plan's stored/logical ratio in basis points, so a periodic
/// line can say what read amplification the boot is aiming at.
static LOAD_PLAN_BP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(10_000);

/// Seconds between `Load.` progress lines.
const LOAD_PROGRESS_SECS: u64 = 8;

/// The process's `read_bytes` counter from `/proc/self/io` (Linux only).
///
/// This is the same number the orchestrator watches to tell a slow boot from a
/// hung one: block-layer bytes actually read, not bytes the loader asked for.
fn proc_io_read_bytes() -> Option<u64> {
    parse_read_bytes(&std::fs::read_to_string("/proc/self/io").ok()?)
}

/// Parse one `/proc/self/io` line block. Kept pure for a portable test.
fn parse_read_bytes(text: &str) -> Option<u64> {
    text.lines().find_map(|line| {
        line.strip_prefix("read_bytes:")
            .and_then(|value| value.trim().parse().ok())
    })
}

/// A periodic `Load.` line while weights stream, so a 30-minute boot is
/// distinguishable from a hang. The final `Load.` line is unchanged.
struct LoadProgress;

impl LoadProgress {
    /// Record the coalesced plan's stored/logical ratio for the periodic
    /// line. Called once per rank; keep the highest ratio in the process so a
    /// divergent rank is visible instead of being overwritten by the last one.
    fn plan(plan: &ember_core::StoredReadPlan) {
        let bp = if plan.logical_bytes == 0 {
            10_000
        } else {
            plan.stored_bytes.saturating_mul(10_000) / plan.logical_bytes
        };
        LOAD_PLAN_BP.fetch_max(bp, std::sync::atomic::Ordering::Relaxed);
    }

    fn start(target: u64) -> Self {
        use std::sync::atomic::Ordering;
        LOAD_TARGET.fetch_max(target, Ordering::Relaxed);
        LOAD_ACTIVE.fetch_add(1, Ordering::AcqRel);
        if proc_io_read_bytes().is_none() {
            return LoadProgress;
        }
        if LOAD_REPORTER.swap(true, Ordering::AcqRel) {
            return LoadProgress;
        }
        let spawned = std::thread::Builder::new()
            .name("ember-load-progress".into())
            .spawn(|| {
                use std::sync::atomic::Ordering;
                let start = std::time::Instant::now();
                let base = proc_io_read_bytes().unwrap_or(0);
                let mut last = base;
                let mut last_at = start;
                // Wake often enough to stop promptly, but print once per
                // configured interval. The default is 8 s.
                let ticks = LOAD_PROGRESS_SECS.saturating_mul(5).max(1);
                loop {
                    for _ in 0..ticks {
                        if LOAD_ACTIVE.load(Ordering::Acquire) == 0 {
                            LOAD_REPORTER.store(false, Ordering::Release);
                            return;
                        }
                        std::thread::sleep(std::time::Duration::from_millis(200));
                    }
                    if LOAD_ACTIVE.load(Ordering::Acquire) == 0 {
                        LOAD_REPORTER.store(false, Ordering::Release);
                        return;
                    }
                    let Some(total) = proc_io_read_bytes() else {
                        LOAD_REPORTER.store(false, Ordering::Release);
                        return;
                    };
                    let now = std::time::Instant::now();
                    let dt = now.duration_since(last_at).as_secs_f64().max(0.001);
                    let elapsed = now.duration_since(start).as_secs_f64().max(0.001);
                    let rate = total.saturating_sub(last) as f64 / dt / (1u64 << 30) as f64;
                    let average = total.saturating_sub(base) as f64 / elapsed / (1u64 << 30) as f64;
                    serve_out!(
                        "[    OK    ] Load.  {:.1} GiB read · {:.2} GiB/s now · {:.2} GiB/s avg · {:.0}s · {:.1} GiB/rank staged floor · plan {:.2}× stored",
                        total as f64 / (1u64 << 30) as f64,
                        rate,
                        average,
                        elapsed,
                        LOAD_TARGET.load(Ordering::Relaxed) as f64 / (1u64 << 30) as f64,
                        LOAD_PLAN_BP.load(Ordering::Relaxed) as f64 / 10_000.0
                    );
                    last = total;
                    last_at = now;
                }
            });
        if spawned.is_err() {
            LOAD_REPORTER.store(false, Ordering::Release);
        }
        LoadProgress
    }
}

impl Drop for LoadProgress {
    fn drop(&mut self) {
        LOAD_ACTIVE.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
    }
}

/// One `Load I/O.` receipt line: the scheduled logical bytes, the coalesced
/// stored bytes, the actual fetched bytes and the resulting amplification.
/// `None` when the boot uploaded nothing (formats 4/6, `--skip-upload`).
pub(crate) fn load_io_line(io: &ember_core::LoadIoStats) -> Option<String> {
    if io.logical_bytes == 0 {
        return None;
    }
    Some(format!(
        "[    OK    ] Load I/O.  {:.1} GiB stored / {:.1} GiB logical · {:.2}× amplification · {} coalesced run(s) over {} destination piece(s) · {:.1} GiB fetched",
        ember_core::LoadPlan::gib(io.stored_bytes),
        ember_core::LoadPlan::gib(io.logical_bytes),
        io.amplification(),
        io.runs,
        io.pieces,
        ember_core::LoadPlan::gib(io.fetched_bytes)
    ))
}

/// The shared typed refusal for a verified multi-rank rank.
///
/// It reads the selected rank's signed span only to name the weight bytes in
/// the error; it never builds a plan or touches a device.
pub(crate) fn multi_rank_execution_refusal(
    metadata: &Metadata<'_>,
    selection: ember_core::rank::RankSelection,
) -> anyhow::Error {
    match ember_core::rank::stored_spans(metadata) {
        Ok(spans) => {
            let weights = spans.get(selection.rank).map_or(0, |span| span.bytes);
            selection.execution_refusal(weights).into()
        }
        Err(error) => error.into(),
    }
}

/// What a multi-rank loader does after per-rank verification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum RankBootMode {
    /// Refuse execution without contacting a peer (a replay or non-serving
    /// loader). This is the pre-M13 behavior and still never serves rank 0.
    Deferred,
    /// A serving boot. `None` is the typed "no peer was named" refusal; `Some`
    /// binds, rendezvouses, and runs the collective before the same execution
    /// refusal.
    Required(Option<ember_core::rank::RankBootOptions>),
}

/// Resolve a serving boot against the package's declared degree.
///
/// The boot contract covers every degree `2..=`[`MAX_BOOT_DEGREE`]. A package
/// declaring a larger world is refused by name here, before a listener is
/// bound, so it can neither contact a peer nor print successful rendezvous
/// evidence for a subset of its declared world. The peer table itself is
/// validated by [`ember_core::rank::boot_rank`], which names every missing,
/// duplicate or out-of-world peer before it binds. A `Deferred` loader never
/// boots, so it keeps the plain execution refusal.
///
/// [`MAX_BOOT_DEGREE`]: ember_core::rank::boot::MAX_BOOT_DEGREE
fn multi_rank_boot_request(
    selection: ember_core::rank::RankSelection,
    boot: RankBootMode,
) -> Result<Option<ember_core::rank::RankBootOptions>> {
    if boot == RankBootMode::Deferred {
        return Ok(None);
    }
    if selection.degree > ember_core::rank::boot::MAX_BOOT_DEGREE {
        return Err(selection.unsupported_boot_degree().into());
    }
    match boot {
        RankBootMode::Deferred => Ok(None),
        RankBootMode::Required(None) => Err(ember_core::rank::RankExecutionError::PeerRequired {
            rank: selection.rank,
            degree: selection.degree,
        }
        .into()),
        RankBootMode::Required(Some(options)) => Ok(Some(options)),
    }
}

/// Run one N-rank serving boot and report the evidence that claim needs.
///
/// The rendezvous line names every other rank and its fixed address; the
/// collective line names the rank+1 contributions and the rank-major reduced
/// value. The memory line is host accounting from the signed package: the
/// rank's signed `StoredData` bytes, the allocations its bundle declares, and
/// the `LoadPlan` model bytes when that rank's plan is derivable. No device is
/// mapped and no number here is a GPU measurement. The schedule line prints
/// every rank schedule derived from the signed bundle, or the executor's exact
/// refusal when the bundle cannot produce one.
fn run_multi_rank_boot(
    manifest: &[u8],
    metadata: &Metadata<'_>,
    selection: ember_core::rank::RankSelection,
    model_id: &str,
    options: ember_core::rank::RankBootOptions,
) -> Result<()> {
    let evidence = ember_core::rank::boot_rank(selection.rank, selection.degree, model_id, options)
        .map_err(|error| anyhow::anyhow!("{error}"))?;
    #[cfg(test)]
    record_last_boot_evidence(&evidence);
    let short = &model_id[..model_id.len().min(12)];
    let peers = evidence
        .peers
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    let peer_addrs = evidence
        .peer_addrs
        .iter()
        .map(|(peer, addr)| format!("{peer}={addr}"))
        .collect::<Vec<_>>()
        .join(", ");
    serve_out!(
        "[    OK    ] Rendezvous.  rank {}/{} bound {} and completed HELLO with ranks [{peers}] \
         at [{peer_addrs}] (model {short}…) in {:.1}s",
        evidence.rank,
        selection.degree,
        evidence.local_addr,
        evidence.elapsed.as_secs_f32()
    );
    let last = selection.degree.saturating_sub(1);
    serve_out!(
        "[    OK    ] Collective.  all-reduce over the real frame plane: every rank r sent \
         r + 1 (rank 0 sent 1 … rank {last} sent {}); all {} ranks reduced {:?}",
        last + 1,
        selection.degree,
        evidence.reduced
    );

    let signed = ember_core::rank::stored_spans(metadata)
        .map(|spans| spans.get(selection.rank).map_or(0, |span| span.bytes));
    let declared = if let Some(p2) = metadata.as_payload2() {
        p2.rank_view(selection.rank as u32).map(|view| {
            view.allocations
                .iter()
                .filter(|allocation| allocation.memory != 2)
                .map(|allocation| allocation.extent)
                .sum::<u64>()
        })
    } else {
        ember_core::rank::plan::RankTable::parse(manifest).map(|table| {
            table.sections.get(selection.rank).map_or(0, |section| {
                section
                    .devices
                    .iter()
                    .filter(|device| device.memory != 2)
                    .map(|device| device.bytes)
                    .sum::<u64>()
            })
        })
    };
    let planned = ember_core::rank::plan_rank(metadata, Some(selection.rank));
    let signed_text = match &signed {
        Ok(bytes) => format!("{bytes} B"),
        Err(error) => format!("unavailable ({error})"),
    };
    let declared_text = match &declared {
        Ok(bytes) => format!("{bytes} B"),
        Err(error) => format!("unavailable ({error})"),
    };
    match &planned {
        Ok(view) => {
            serve_out!(
            "[    OK    ] Rank {}/{} memory.  signed weights {signed_text} · declared allocations \
             {declared_text} · planned model {} B (host accounting; no device mapped)",
            selection.rank, selection.degree, view.load.plan.model_bytes
        )
        }
        Err(error) => serve_out!(
            "[    OK    ] Rank {}/{} memory.  signed weights {signed_text} · declared allocations \
             {declared_text} · load plan unavailable: {error} (host accounting; no device mapped)",
            selection.rank,
            selection.degree
        ),
    }

    let schedules = if let Some(p2) = metadata.as_payload2() {
        ember_core::rank::schedule::RankSchedule::for_payload2_world(p2.rank_views())
            .map_err(|error| error.to_string())
    } else {
        ember_core::rank::plan::RankTable::parse(manifest)
            .map_err(|error| error.to_string())
            .and_then(|table| {
                ember_core::rank::schedule::RankSchedule::for_world_n(&table)
                    .map_err(|error| error.to_string())
            })
    };
    match schedules {
        Ok(schedules) if schedules.len() == selection.degree => {
            let summary = schedules
                .iter()
                .map(|schedule| format!("rank {} ({} steps)", schedule.rank, schedule.steps.len()))
                .collect::<Vec<_>>()
                .join(", ");
            serve_out!(
                "[    OK    ] Schedule.  {} rank schedules derived from the signed bundle: {summary}",
                schedules.len()
            );
        }
        Ok(schedules) => serve_out!(
            "[    BLOCK ] Schedule.  derived {} rank schedules for a {}-rank world",
            schedules.len(),
            selection.degree
        ),
        Err(error) => serve_out!("[    BLOCK ] Schedule.  {error}"),
    }
    Ok(())
}

/// Test-only observation of the last successful boot: `prepare_session_*`
/// always ends in the execution refusal, so a test that needs rank 0's
/// evidence (rather than the direct `boot_rank` evidence of a peer thread)
/// reads it here. Entries are keyed by rank and degree so concurrent fixtures
/// of different worlds cannot see each other.
#[cfg(test)]
static LAST_BOOT_EVIDENCE: std::sync::Mutex<Vec<ember_core::rank::RankBootEvidence>> =
    std::sync::Mutex::new(Vec::new());

#[cfg(test)]
fn record_last_boot_evidence(evidence: &ember_core::rank::RankBootEvidence) {
    let mut evidence_log = match LAST_BOOT_EVIDENCE.lock() {
        Ok(log) => log,
        Err(poisoned) => poisoned.into_inner(),
    };
    evidence_log.push(evidence.clone());
}

#[cfg(test)]
pub(crate) fn take_last_boot_evidence(
    rank: usize,
    degree: usize,
) -> Option<ember_core::rank::RankBootEvidence> {
    let mut evidence_log = match LAST_BOOT_EVIDENCE.lock() {
        Ok(log) => log,
        Err(poisoned) => poisoned.into_inner(),
    };
    let position = evidence_log
        .iter()
        .rposition(|evidence| evidence.rank == rank && evidence.peers.len() + 1 == degree)?;
    Some(evidence_log.swap_remove(position))
}

/// Open the serving package under the world's one authentication lock.
///
/// Every failure here is a package/configuration refusal (exit 2): a missing
/// or unreadable package, an unsupported format, a failed signature or a
/// receipt mismatch. It is deterministic for the same bytes, so a supervisor
/// must not retry it as a transient boot failure.
fn open_package_for_boot(package: &Path) -> Result<Package> {
    let auth = auth_lock();
    let pkg = match crate::contract_stage::cached_payload2(package) {
        Some(p2) => Package::from_payload2(package, p2),
        None => Package::open(package),
    }
    .map_err(package_open_refusal)?;
    if let Some(p2) = pkg.payload2_shared() {
        crate::contract_stage::remember_payload2(package, p2);
    }
    drop(auth);
    Ok(pkg)
}

/// Classify a package-open failure.
///
/// Missing, unreadable or malformed package bytes are configuration (exit 2):
/// the same path cannot start working on retry. A transient IO failure (EIO,
/// a short read from a flaky mount) is not: it keeps the plain error and exits
/// 1 so the supervisor retries the boot.
fn package_open_refusal(error: ember_core::Error) -> anyhow::Error {
    if let ember_core::Error::Io(io) = &error {
        if !matches!(
            io.kind(),
            std::io::ErrorKind::NotFound
                | std::io::ErrorKind::PermissionDenied
                | std::io::ErrorKind::InvalidData
                | std::io::ErrorKind::UnexpectedEof
        ) {
            return anyhow::Error::new(error);
        }
    }
    crate::serve::config_refusal(error)
}

#[cfg(test)]
mod boot_refusal_tests {
    use super::{open_package_for_boot, package_open_refusal};

    /// A transient IO failure while reading the package is not a
    /// configuration refusal: it must stay exit 1 so the boot is retried.
    #[test]
    fn a_transient_package_io_failure_is_not_a_config_refusal() {
        let transient = std::io::Error::other("EIO reading the package");
        let error = package_open_refusal(ember_core::Error::Io(transient));
        assert!(
            error
                .downcast_ref::<crate::serve::ConfigRefusal>()
                .is_none(),
            "{error:#}"
        );
        let missing = std::io::Error::from(std::io::ErrorKind::NotFound);
        let error = package_open_refusal(ember_core::Error::Io(missing));
        assert!(
            error
                .downcast_ref::<crate::serve::ConfigRefusal>()
                .is_some(),
            "{error:#}"
        );
    }

    /// A missing or malformed package is a boot-time configuration refusal
    /// (exit 2): the same path and bytes cannot start working on retry.
    #[test]
    fn a_bad_package_is_a_config_refusal() {
        let dir = std::env::temp_dir().join(format!("ember-bad-package-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        let garbage = dir.join("package.ember");
        std::fs::write(&garbage, b"not an ember package").expect("write garbage");
        for path in [garbage, dir.join("missing.ember")] {
            let error = open_package_for_boot(&path)
                .err()
                .expect("a bad package refuses the boot");
            assert!(
                error
                    .downcast_ref::<crate::serve::ConfigRefusal>()
                    .is_some(),
                "{}: {error:#}",
                path.display()
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// As [`prepare_session_with_required`], with an explicit payload-2 admission
/// policy. A fast boot verifies signatures and the signed structure, then
/// returns while the byte-level pass runs in the background; `Paranoid` is the
/// full streaming pass before any plan, CUDA context or mapping.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prepare_session_admitted(
    package: &Path,
    publisher: &Path,
    namespace: &str,
    gpu: i32,
    skip_upload: bool,
    vmm: Option<&ember_core::VmmPlan>,
    required_assets: &[&str],
    rank: Option<usize>,
    boot: RankBootMode,
    admission: ember_core::payload2::AdmissionOptions,
    kindle_mode: crate::kindle::Mode,
    overlay: Option<&crate::overlay::Overlay>,
    deterministic: Option<crate::deterministic::Level>,
) -> Result<Session> {
    // Reuse a payload-2 image the staging helpers already materialized; a
    // second `Package::open` would copy the whole payload again. The lock is
    // what makes a same-process world open and authenticate the 1.1 TB image
    // once: four rank threads start together, so without it each would hash
    // every stored byte of the package on its own.
    let mut pkg = open_package_for_boot(package)?;
    let man_raw = pkg.manifest_raw.clone();
    let meta = pkg
        .metadata_of(&man_raw)
        .map_err(crate::serve::config_refusal)?;
    // Select the rank before any device work. A multi-rank package without an
    // explicit `--rank`/`EMBER_RANK` is refused here; `Metadata::directory()`
    // would silently return rank 0, which this build no longer does. A
    // payload-2 package exposes its single materialized deployment as the rank
    // set and refuses TP>1 rather than serving rank 0.
    let selection = ember_core::rank::select_package_rank(&meta, rank)
        .map_err(|error| crate::serve::config_refusal(format!("{error}")))?;
    let pk = publisher_key(publisher).map_err(crate::serve::config_refusal)?;
    // B0.2 (docs/57 §3.7, docs/81): fail closed on package verification before
    // any plan, CUDA context, mapping or session exists. `serve`/`infer` used to
    // derive keys and trust AEAD alone; now they run the same fail-closed check
    // as `ember load`/`ember verify`. Payload format 2 follows the boot's
    // admission policy: fast admission proves every signed body and the signed
    // structure from kilobytes, then verifies stored bytes in the background;
    // `--paranoid` runs the full streaming pass here.
    // Serialize the first admission. The flag lives on the shared
    // `Arc<Payload2>`, so the remaining rank threads observe one admission.
    // The whole-package byte pass may start during admission. Hold it off until
    // this rank has finished its upload and module load: a first boot must not
    // share the disk with a verifier that reads every stored byte.
    let _boot_foreground = pkg
        .payload2_shared()
        .map(|payload| payload.foreground_hold());
    let auth = auth_lock();
    let report = pkg
        .admit_serving_rank(&pk, selection.rank, admission)
        .map_err(crate::serve::config_refusal)?;
    drop(auth);
    if report.mode == ember_core::payload2::AdmissionMode::Fast {
        serve_out!(
            "[    OK    ] Admit.  {} signed bodies · fast · receipts {} · {}",
            report.bodies,
            match &report.receipts {
                ember_core::payload2::ReceiptStatus::Disabled => "off".to_string(),
                ember_core::payload2::ReceiptStatus::Cold => "cold".to_string(),
                ember_core::payload2::ReceiptStatus::Warm => "warm".to_string(),
                ember_core::payload2::ReceiptStatus::Sealed => "sealed".to_string(),
                ember_core::payload2::ReceiptStatus::Written { .. } => "wrote".to_string(),
                ember_core::payload2::ReceiptStatus::Invalid(reason) => format!("cold ({reason})"),
            },
            if report.verified {
                "stored bytes already proven"
            } else {
                "byte verification running in the background"
            }
        );
    }
    // An explicitly selected experiment is bound to the exact signed
    // deployment and world this boot admitted. This runs before the rank
    // plan, the device and any mapping, so a mismatch costs no GPU work.
    if let Some(overlay) = overlay {
        let payload = pkg.payload2_shared().ok_or_else(|| {
            crate::serve::config_refusal_message(
                "--overlay needs a payload-2 package; this package carries no signed deployment",
            )
        })?;
        overlay
            .check_target(&payload.deployment_id, selection.degree)
            .map_err(|error| {
                crate::serve::config_refusal(format!(
                    "overlay does not target this package deployment: {error:#}"
                ))
            })?;
        if kindle_mode == crate::kindle::Mode::Require {
            return Err(crate::serve::config_refusal_message(
                "--overlay cannot be combined with --kindle require: the signed kindle plan would \
                 claim the same graph records the overlay replaces",
            ));
        }
    }
    // The payload-2 tuning preflight consumes the selected deployment's
    // contract; it runs only after authentication (a no-op for formats 4/6).
    meta.preflight().map_err(crate::serve::config_refusal)?;
    // Only a serving boot (`RankBootMode::Required`, `ember serve`) runs the
    // startup tuning producers before the first launch; every other loader
    // would replay tuned graphs against buffers no producer has written.
    if boot == RankBootMode::Deferred {
        meta.refuse_startup_tuning(selection.rank)
            .map_err(crate::serve::config_refusal)?;
    }
    if !required_assets.is_empty() {
        pkg.require_assets(required_assets)
            .map_err(crate::serve::config_refusal)?;
    }
    // The selected rank is verified. A same-process world (`serve --gpus`)
    // runs every rank as a thread with its own CUDA context; that world's
    // mapping, peer grants and launch gate are the execution path this build
    // supports. Any other multi-rank boot keeps the socket rendezvous and the
    // typed refusal: it must not serve a partial model.
    let world = crate::rank_group::installed();
    let same_process = match &world {
        Some(world) if selection.degree > 1 => {
            if world.degree() != selection.degree {
                return Err(crate::serve::config_refusal_message(format!(
                    "--gpus names {} device(s) but the package declares {} ranks; a same-process                      world must map exactly one device per rank",
                    world.degree(),
                    selection.degree
                )));
            }
            match world.gpu(selection.rank) {
                Some(declared) if declared == gpu => {}
                Some(declared) => {
                    return Err(crate::serve::config_refusal_message(format!(
                        "rank {} is bound to device {declared} by --gpus but this session was asked                      to open device {gpu}",
                        selection.rank
                    )));
                }
                None => {
                    return Err(crate::serve::config_refusal_message(format!(
                        "rank {} is outside the {}-rank --gpus world",
                        selection.rank,
                        world.degree()
                    )));
                }
            }
            true
        }
        _ => false,
    };
    if selection.degree > 1 && !same_process {
        if let Some(options) = multi_rank_boot_request(selection, boot)? {
            let model_id = hex::encode(ember_core::crypto::sha256(&man_raw));
            run_multi_rank_boot(&man_raw, &meta, selection, &model_id, options)?;
        }
        return Err(crate::serve::config_refusal(multi_rank_execution_refusal(
            &meta, selection,
        )));
    }
    let rank_view = ember_core::rank::plan_rank(&meta, Some(selection.rank))
        .map_err(|error| crate::serve::config_refusal(format!("{error}")))?;
    let ember_core::rank::LoadRankPlan {
        directory,
        plan,
        schedule,
        ..
    } = rank_view.load;
    let mut dir = directory;
    // A rank's own signed directory, its schedule (PEER substitutions) and rank
    // 0's capture address space are what graph lowering needs. Built here,
    // before the device, so a rank whose graph set cannot be lowered is refused
    // before it maps 80 GiB.
    let mut peer_owners: std::collections::HashMap<u64, usize> = std::collections::HashMap::new();
    let rank_ctx = if same_process {
        let ember_core::Metadata::P2(p2) = &meta else {
            return Err(crate::serve::config_refusal_message(
                "a same-process rank world needs a payload-2 package with per-rank graphs;                  this package has no signed rank bodies",
            ));
        };
        let view = p2
            .rank_view(selection.rank as u32)
            .map_err(crate::serve::config_refusal)?;
        let rank_zero = p2
            .directory_for_rank(0)
            .map_err(crate::serve::config_refusal)?;
        // World-level validation before any device work. The per-rank builder
        // below checks only this rank's internal extents; it never applies the
        // shared-VA rules. A hostile or broken peer row in *any* rank view (a
        // PEER range nobody owns, a PEER range that aliases the viewer's own
        // VA, two ranks owning one VA, two ranks reserving overlapping arenas)
        // must be refused here, before `Cuda::new` and before a byte is mapped,
        // not after the long 80 GiB boot or at the first graph launch. This is
        // the same world-level pass `rank-check` runs, over every rank view the
        // package carries, and the schedule it returns is the one lowered, so
        // the validated world and the mapped world cannot drift apart.
        let validated = self::world_audit::validated_payload2_world(p2).map_err(|error| {
            crate::serve::config_refusal(format!("same-process world refused: {error}"))
        })?;
        if validated.schedules.len() != selection.degree {
            return Err(crate::serve::config_refusal_message(format!(
                "world validation derived {} rank schedules for a {}-rank world",
                validated.schedules.len(),
                selection.degree
            )));
        }
        let schedule = validated.schedules[selection.rank].clone();
        let mapping = validated.mapping.rank(selection.rank).ok_or_else(|| {
            crate::serve::config_refusal_message(format!(
                "world validation has no mapping for rank {}",
                selection.rank
            ))
        })?;
        peer_owners.extend(mapping.peers.iter().map(|peer| (peer.va, peer.owner)));
        // This rank's signed arguments are used verbatim: the official
        // runtime's position under the same fixed-VA map, so no word is
        // scanned and none is rebased. The receipt names the position once.
        serve_out!(
            "[    OK    ] Rank graphs.  own (this rank's signed arguments verbatim; no scan, no rebase)"
        );
        self::world_audit::log_world_mapping(
            view,
            p2.rank_views(),
            selection.rank,
            selection.degree,
            mapping,
            &plan,
            validated.schedules.len(),
        );
        Some(crate::RankContext {
            rank: selection.rank,
            directory: dir.clone(),
            rank_zero,
            schedule,
            tensors: view.tensors.clone(),
            own_audits: std::collections::BTreeSet::new(),
        })
    } else {
        None
    };
    if !plan.violations.is_empty() {
        return Err(crate::serve::config_refusal_message(format!(
            "load plan has violations: {}",
            plan.violations.join("; ")
        )));
    }
    // Package-to-runtime declarations that can be checked without a device.
    // Both are signed; a disagreement is refused before `Cuda::new`. `serve`
    // passes a required asset, so it must carry parseable declarations; a
    // replay path may skip them.
    if !required_assets.is_empty() {
        let model = meta
            .model_contract()
            .map_err(crate::serve::config_refusal)?;
        let serving = meta
            .serving_contract()
            .map_err(crate::serve::config_refusal)?;
        let cache = model.cache.page_tokens;
        if cache == 0 {
            return Err(crate::serve::config_refusal_message(
                "the signed cache contract declares 0 tokens/page",
            ));
        }
        if serving.page_tokens != 0 && serving.page_tokens != cache {
            return Err(crate::serve::config_refusal_message(format!(
                "the cache contract says {cache} tokens/page but the serving contract says {}; \
                 page ids are physical, so neither may be chosen silently",
                serving.page_tokens
            )));
        }
        if serving.max_active != 0 && serving.max_active != dir.max_active() {
            return Err(crate::serve::config_refusal_message(format!(
                "the serving contract declares max_active {} but the execution block declares {}; \
                 a package must not be served at a concurrency it did not sign",
                serving.max_active,
                dir.max_active()
            )));
        }
    } else if let (Ok(model), Ok(serving)) = (meta.model_contract(), meta.serving_contract()) {
        let cache = model.cache.page_tokens;
        if cache == 0 {
            return Err(crate::serve::config_refusal_message(
                "the signed cache contract declares 0 tokens/page",
            ));
        }
        if serving.page_tokens != 0 && serving.page_tokens != cache {
            return Err(crate::serve::config_refusal_message(format!(
                "the cache contract says {cache} tokens/page but the serving contract says {}; \
                 page ids are physical, so neither may be chosen silently",
                serving.page_tokens
            )));
        }
        if serving.max_active != 0 && serving.max_active != dir.max_active() {
            return Err(crate::serve::config_refusal_message(format!(
                "the serving contract declares max_active {} but the execution block declares {}; \
                 a package must not be served at a concurrency it did not sign",
                serving.max_active,
                dir.max_active()
            )));
        }
    }
    let mut world_contexts: Vec<(usize, u64)> = Vec::new();
    let mut cuda = open_session_device_defer_stack_limit(gpu, &dir.context)?;
    if let Some(world) = &world {
        // This rank's context is one of N. Publish it, wait for every peer's,
        // and wire peer access before the first mapping: `set_access` grants the
        // whole mesh, and a peer's kernel needs the link enabled to dereference
        // the owner's VA.
        cuda.set_peer_devices(world.gpus().to_vec());
        cuda.set_launch_gate(world.gate(), selection.rank);
        let contexts = world
            .register_context(selection.rank, cuda.context_handle())
            .map_err(|error| anyhow::anyhow!("{error}"))?;
        world_contexts = contexts.iter().copied().enumerate().collect();
        let mut links = 0usize;
        for (peer_rank, peer_context) in contexts.iter().enumerate() {
            if peer_rank == selection.rank {
                continue;
            }
            cuda.enable_peer_access(*peer_context).with_context(|| {
                format!(
                    "enabling peer access from rank {} to rank {peer_rank}",
                    selection.rank
                )
            })?;
            links += 1;
        }
        for peer_gpu in world.gpus() {
            if *peer_gpu == gpu {
                continue;
            }
            if !cuda
                .can_access_peer(*peer_gpu)
                .with_context(|| format!("cuDeviceCanAccessPeer(device {gpu} -> {peer_gpu})"))?
            {
                bail!(
                    "cuDeviceCanAccessPeer refused device {gpu} -> {peer_gpu}; a same-process                      PEER world requires every ordered device pair to be accessible"
                );
            }
        }
        serve_out!(
            "[    OK    ] Peer mesh.  rank {}/{}, device {gpu}, {links} context link(s), {} peer \
             grant(s) per mapping",
            selection.rank + 1,
            selection.degree,
            world.gpus().len() - 1
        );
    }
    let world_gpus: &[i32] = world.as_ref().map_or(&[], |world| world.gpus());
    let capture = crate::capture::from_env(
        &pkg.path,
        &hex::encode(meta.hash_a()),
        meta.version(),
        selection.rank,
        gpu,
        world.is_some(),
        &plan,
        &peer_owners,
        world_gpus,
        &world_contexts,
    )?;
    if let Some(capture) = &capture {
        cuda.set_capture(Some(
            std::sync::Arc::clone(capture) as std::sync::Arc<dyn ember_cuda::CaptureSink>
        ));
    }
    for r in &plan.reservations {
        let got = cuda.reserve(r.size, r.base)?;
        if got != r.base {
            bail!("reservation at {:#x} landed at {:#x}", r.base, got);
        }
    }
    for a in &plan.allocations {
        // A PEER allocation is another rank's memory at that owner's address.
        // The owner maps and populates it; this rank only reads it through the
        // owner's VA, so mapping it here would allocate a second physical copy
        // and silently shadow the real one.
        if a.memory == ember_core::Memory::Peer {
            continue;
        }
        if a.va == 0 || a.size == 0 {
            continue;
        }
        if a.is_mapped_host() {
            // The plan calls this a host allocation, but the graphs use it as
            // device memory: `snapshot1` performs a system-scoped atomic there,
            // which registered anonymous host memory rejects
            // ("Invalid __global__ system-scoped atomic ... not allowed").
            // Nothing on the host side reads it in a replay (no copy ever leaves
            // that range), so a device mapping at the same VA is both sufficient
            // and atomic-capable; registration stays as the fallback because it
            // is what the publisher does.
            // Its VA lies outside the three declared reservations, and VMM
            // cannot be pinned to a requested address (cuMemAddressReserve treats
            // the hint as a hint). Registered host memory can, which is also what
            // the publisher does, so the pages are locked and registered instead.
            cuda.map_host_at(a.va, a.size).map_err(|e| {
                anyhow::anyhow!("registering {} va={:#x} size={}: {e}", a.name, a.va, a.size)
            })?;
            continue;
        }
        if vmm.is_some() {
            continue; // mapped below, from the trace
        }
        cuda.map_at(a.va, a.size)?;
    }
    // The KV cache and the continuation pool are the surfaces a package does not
    // carry: it declares them as allocations of size 0 at fixed addresses, with
    // their sizes in the scheduler table's `kv-*` selectors (and the plan's
    // `state_pool_bytes` for `continuations`). Without mapping them a foreign
    // package faults on its first `kv_write_kernel`, because the plane addresses
    // are baked into the graph's kernel arguments but nothing is mapped there.
    //
    // This is a declaration, not a guess: `kv-3-key` is an allocation at
    // 0x88000000000 with size 0 whose selector `cache.3.main_k_cache` carries
    // 64 MiB, and the graphs address exactly that VA.
    // Only when the caller is not taking the reference package's patched cache:
    // `--no-cache` is what a foreign package runs with, because the patch table
    // describes gb202's geometry. Mapping both would collide on the reference's
    // own plane addresses.
    if let Some(v) = vmm {
        let t = std::time::Instant::now();
        let mut missing = 0usize;
        for l in &v.allocs {
            let h = cuda
                .create(l.size)
                .with_context(|| format!("creating VMM allocation {} ({} B)", l.id, l.size))?;
            for m in &l.maps {
                cuda.map_handle(h, m.va, m.bytes, m.offset)
                    .with_context(|| format!("mapping VMM allocation {} at {:#x}", l.id, m.va))?;
                cuda.set_access(m.va, m.bytes)?;
            }
        }
        // Every allocation the plan says it uploads must exist in the trace,
        // otherwise the upload would write into a range the publisher never made.
        for a in plan.storage_allocations() {
            if !v.covers(a.va, a.size) {
                missing += 1;
                serve_err!(
                    "[  warn  ] plan allocation {} ({:#x}, {} B) is not in the VMM trace",
                    a.name,
                    a.va,
                    a.size
                );
            }
        }
        serve_out!(
            "[    OK    ] VMM.  {} allocations, {} mappings ({} aliased), {:.2} GiB physical / {:.2} GiB mapped, {} uncovered, {:.1}s",
            v.allocs.len(),
            v.map_count(),
            v.aliased(),
            ember_core::LoadPlan::gib(v.physical_bytes()),
            ember_core::LoadPlan::gib(v.mapped_bytes()),
            missing,
            t.elapsed().as_secs_f32()
        );
        if missing > 0 {
            bail!("{missing} plan allocation(s) that need weights are not mapped by the trace");
        }
    }
    let mut load_io = ember_core::LoadIoStats::default();
    // One reader set per rank. The upload and the boot's module/global reads
    // share it, and no other rank's reader can serialize these `pread`s.
    let mut boot_reader = pkg.payload2_reader()?;
    let _load_progress = LoadProgress::start(plan.stored_bytes);
    // Clear the bytes the package does not supply. `cuMemCreate` pages are not
    // guaranteed zeroed, so every byte a kernel may read before this boot writes
    // it must be cleared - and the official loader makes that pass
    // unconditional: every allocation with `stored_bytes < nbytes` is zeroed
    // before the payload is copied (`helios/src/runtime_package/mod.rs:616-628`).
    //
    // The placement is the official runtime's: a boot that uploads payload clears
    // each not-fully-covered allocation **in full before the upload**, so the
    // payload overwrites its own bytes and a stored byte can never be erased. A
    // clear placed after the upload is not that pass: it erases any boot write
    // that landed in a package-free range first (the measured 27 -> 18/64
    // regression on `david/ember#372`).
    //
    // A VMM trace boot maps the publisher's physical allocations (possibly
    // aliased, and possibly already holding payload) and a `--skip-upload` boot
    // does not write the payload at all; clearing either in full is not provably
    // payload-free, so those boots clear only the complement of the signed
    // extents: package-free by construction. Note that `package_free_ranges`
    // returns `(start, end)`; the clear length is `end - start`, never the second
    // element.
    {
        let t = std::time::Instant::now();
        let extents_by_name: std::collections::HashMap<&str, &[ember_core::manifest::Extent]> = dir
            .devices
            .iter()
            .map(|d| (d.name.as_str(), d.extents.as_slice()))
            .collect();
        let clear_in_full = !skip_upload && vmm.is_none();
        let (bytes, cleared) =
            clear_scratch(&cuda, &plan.allocations, &extents_by_name, clear_in_full)?;
        if clear_in_full {
            serve_out!(
                "[    OK    ] Zero scratch.  {cleared} allocation(s), {:.2} GiB cleared in full \
                 before payload, {:.1}s",
                bytes as f64 / (1u64 << 30) as f64,
                t.elapsed().as_secs_f32()
            );
        } else {
            serve_out!(
                "[    OK    ] Zero scratch.  {cleared} allocation(s), {:.2} GiB of package-free \
                 ranges cleared (payload already in place), {:.1}s",
                bytes as f64 / (1u64 << 30) as f64,
                t.elapsed().as_secs_f32()
            );
        }
    }
    let module_overrides = module_load::parse_module_overrides();
    let deterministic_full = deterministic.is_some_and(crate::deterministic::Level::is_full);
    let mut stack_plan =
        stack_limit::StackLimitPlan::new(&dir.context.limits, &dir.modules, &dir.catalog);
    let mut kindle_loaded = module_load::preload_auxiliary_cubins(
        &mut pkg,
        kindle_mode,
        overlay,
        selection.rank,
        &mut stack_plan,
    )?;
    let module_files = dir.files_by_name();
    let mut modules = std::collections::HashMap::new();
    let mut globals_uploader = module_load::AsyncGlobalUploader::new();
    let mut overlapped_modules_loaded = false;
    let mut applied_stack = None;
    if module_load::can_overlap_p2_boot_modules(
        skip_upload,
        boot_reader.is_some(),
        matches!(meta, Metadata::P2(_)),
        dir.modules.len(),
        !module_overrides.is_empty(),
        capture.is_some(),
    ) {
        const UPLOAD_CHUNK_MIB: usize = 64;
        let mut up = ember_cuda::UploadPipeline::new(&cuda, UPLOAD_CHUNK_MIB << 20)?;
        let reader = boot_reader
            .as_mut()
            .expect("can_overlap_p2_boot_modules checked boot_reader.is_some()");
        let payload = pkg
            .payload2_shared()
            .expect("payload2_reader implies a payload-2 package");
        let read_plan = payload.stored_read_plan(&schedule)?;
        LoadProgress::plan(&read_plan);
        let p2_items = module_load::collect_p2_module_items(&dir.modules, &module_files);
        let boot_ctx = cuda.boot_module_context();
        let before = reader.io_stats();
        // Time each leg of the overlap: `Load.` spans the whole session load,
        // these two legs included, and says nothing about which one is long.
        let overlap_started = std::time::Instant::now();
        let (weights_ms, modules_ms) = (
            std::sync::atomic::AtomicU64::new(0),
            std::sync::atomic::AtomicU64::new(0),
        );
        let (uploaded, overlap_out) = module_load::run_overlapped_weight_and_module_load(
            |_cancel| {
                module_load::timed(&weights_ms, || {
                    ember_cuda::upload_stored_plan(&cuda, &read_plan, reader, &mut up)
                })
            },
            |cancel| {
                module_load::timed(&modules_ms, || {
                    module_load::load_p2_modules_overlapped(
                        boot_ctx,
                        &payload,
                        &dir.modules,
                        &module_files,
                        &p2_items,
                        selection.degree,
                        cancel,
                        &mut stack_plan,
                        deterministic_full,
                    )
                })
            },
        )?;
        serve_out!(
            "{}",
            module_load::overlap_line(
                weights_ms.load(std::sync::atomic::Ordering::Relaxed),
                overlap_out.modules.len(),
                modules_ms.load(std::sync::atomic::Ordering::Relaxed),
                overlap_started.elapsed()
            )
        );
        if uploaded != read_plan.stored_bytes {
            bail!(
                "stored upload moved {uploaded} B but the plan covers {} B",
                read_plan.stored_bytes
            );
        }
        load_io.logical_bytes = read_plan.logical_bytes;
        load_io.stored_bytes = read_plan.stored_bytes;
        load_io.runs = read_plan.runs.len();
        load_io.pieces = read_plan.pieces();
        let after = reader.io_stats();
        load_io.requested_bytes = after.requested_bytes.saturating_sub(before.requested_bytes);
        load_io.fetched_bytes = after.fetched_bytes.saturating_sub(before.fetched_bytes);
        modules = overlap_out.modules;
        applied_stack = overlap_out.applied_stack;
        if let Err(err) = module_load::enqueue_pending_module_globals(
            &cuda,
            &mut pkg,
            &dir,
            &mut globals_uploader,
            overlap_out.pending_globals,
        ) {
            globals_uploader.abort(&cuda);
            return Err(err);
        }
        overlapped_modules_loaded = true;
    } else if !skip_upload {
        // One pipeline for the whole load: several pinned buffers alternating
        // with their streams, so a copy in flight overlaps the next read.
        // Each staged piece is 64 MiB. Bigger pieces hide more of the filesystem
        // read behind the copy; past a point the pinned buffer is just memory the
        // model could be using, so the size stays modest.
        const UPLOAD_CHUNK_MIB: usize = 64;
        let mut up = ember_cuda::UploadPipeline::new(&cuda, UPLOAD_CHUNK_MIB << 20)?;
        if let Some(reader) = boot_reader.as_mut() {
            let payload = pkg
                .payload2_shared()
                .expect("payload2_reader implies a payload-2 package");
            let read_plan = payload.stored_read_plan(&schedule)?;
            LoadProgress::plan(&read_plan);
            let before = reader.io_stats();
            let uploaded = ember_cuda::upload_stored_plan(&cuda, &read_plan, reader, &mut up)?;
            if uploaded != read_plan.stored_bytes {
                bail!(
                    "stored upload moved {uploaded} B but the plan covers {} B",
                    read_plan.stored_bytes
                );
            }
            load_io.logical_bytes = read_plan.logical_bytes;
            load_io.stored_bytes = read_plan.stored_bytes;
            load_io.runs = read_plan.runs.len();
            load_io.pieces = read_plan.pieces();
            let after = reader.io_stats();
            load_io.requested_bytes = after.requested_bytes.saturating_sub(before.requested_bytes);
            load_io.fetched_bytes = after.fetched_bytes.saturating_sub(before.fetched_bytes);
        } else {
            for a in plan.storage_allocations() {
                ember_cuda::upload_allocation(
                    &cuda, &mut pkg, &dir, &plan, &schedule, &a.name, &mut up,
                )?;
            }
            up.finish(&cuda)?;
        }
    }
    let mut row_by_offset = std::collections::HashMap::new();
    for (i, row) in dir.table3.iter().enumerate() {
        row_by_offset.insert(row.offset, i);
    }
    let load_decoded_module = |pkg: &mut Package,
                               boot_reader: &mut Option<ember_core::payload2::PayloadReader>,
                               modules: &mut std::collections::HashMap<
        String,
        ember_cuda::Module,
    >,
                               globals_uploader: &mut module_load::AsyncGlobalUploader,
                               m: &ember_core::manifest::ModuleResource,
                               pt: &[u8]|
     -> Result<()> {
        check_module_image(&m.name, pt)?;
        if let Some(capture) = &capture {
            capture.register_module(&m.name, pt);
        }
        let module = cuda.load_module(pt)?;
        // Initialized module globals are authenticated plaintext the graphs read
        // as constants/pointers; a zero-filled global is exactly the out-of-bounds
        // tiny-address read `snapshot1` produced.
        for global in &m.globals {
            if global.file.is_empty() {
                continue;
            }
            let bytes = (|| -> Result<Vec<u8>> {
                match (boot_reader.as_mut(), module_files.get(global.file.as_str())) {
                    (Some(reader), Some(file)) => {
                        match reader.try_read_slice(file.offset, file.size)? {
                            Some(bytes) => Ok(bytes),
                            // An asset or resource keeps the image/asset path
                            // that verifies its own digest.
                            None => Ok(pkg.read_file(&dir, &global.file)?),
                        }
                    }
                    _ => Ok(pkg.read_file(&dir, &global.file)?),
                }
            })()
            .with_context(|| {
                format!(
                    "module {} global {} ({})",
                    m.name, global.symbol, global.file
                )
            })?;
            if bytes.len() as u64 != global.size {
                bail!(
                    "module {} global {}: manifest declares {} B, payload row holds {} B",
                    m.name,
                    global.symbol,
                    global.size,
                    bytes.len()
                );
            }
            let (address, size) = cuda
                .module_global(&module, &global.symbol)
                .with_context(|| format!("module {} global {}", m.name, global.symbol))?;
            if size as u64 != global.size {
                bail!(
                    "module {} global {}: manifest declares {} B, cubin global holds {} B",
                    m.name,
                    global.symbol,
                    global.size,
                    size
                );
            }
            globals_uploader
                .enqueue(&cuda, address, &bytes)
                .with_context(|| format!("uploading module {} global {}", m.name, global.symbol))?;
        }
        modules.insert(m.name.clone(), module);
        Ok(())
    };
    let module_load_res: Result<()> = if overlapped_modules_loaded {
        Ok(())
    } else if matches!(meta, Metadata::P2(_)) && dir.modules.len() > 1 {
        let p2 = pkg
            .payload2_shared()
            .expect("Metadata::P2 implies a shared Payload2 handle");
        let p2_items = module_load::collect_p2_module_items(&dir.modules, &module_files);
        let never = std::sync::atomic::AtomicBool::new(false);
        let pre_analyze = stack_plan.needs_pre_load_analysis(deterministic_full);
        if !pre_analyze {
            applied_stack =
                stack_plan.resolve_and_apply(deterministic_full, |b| cuda.set_stack_limit(b))?;
        }
        let stack_symbols = pre_analyze
            .then(|| stack_plan.needed_by_mod_idx().cloned())
            .flatten();
        let mut buffered: Vec<(usize, stack_limit::BufferedCubin)> = if pre_analyze {
            Vec::with_capacity(p2_items.len())
        } else {
            Vec::new()
        };
        module_load::decode_p2_modules_pipelined_shared_with_stack(
            &p2,
            &p2_items,
            selection.degree,
            false,
            &never,
            stack_symbols.as_ref(),
            |mod_idx, pt, stack_need| {
                let m = &dir.modules[mod_idx];
                let overridden = stack_limit::read_module_override(&m.name, &module_overrides)?;
                if pre_analyze {
                    let buf = match overridden {
                        Some(bytes) => {
                            check_module_image(&m.name, &bytes)?;
                            stack_plan.observe_cubin(&m.name, &bytes);
                            stack_limit::BufferedCubin::Owned(bytes)
                        }
                        None => {
                            check_module_image(&m.name, &pt)?;
                            if let Some(res) = stack_need {
                                stack_plan.observe_summary(&m.name, res);
                            }
                            stack_limit::BufferedCubin::Shared(pt)
                        }
                    };
                    buffered.push((mod_idx, buf));
                    Ok(())
                } else {
                    let bytes = overridden.as_deref().unwrap_or(&pt);
                    load_decoded_module(
                        &mut pkg,
                        &mut boot_reader,
                        &mut modules,
                        &mut globals_uploader,
                        m,
                        bytes,
                    )
                }
            },
        )?;
        if pre_analyze {
            applied_stack =
                stack_plan.resolve_and_apply(deterministic_full, |b| cuda.set_stack_limit(b))?;
            for (mod_idx, buf) in buffered {
                load_decoded_module(
                    &mut pkg,
                    &mut boot_reader,
                    &mut modules,
                    &mut globals_uploader,
                    &dir.modules[mod_idx],
                    buf.as_slice(),
                )?;
            }
        }
        Ok(())
    } else {
        (|| -> Result<()> {
            let pre_analyze = stack_plan.needs_pre_load_analysis(deterministic_full);
            if !pre_analyze {
                applied_stack = stack_plan
                    .resolve_and_apply(deterministic_full, |b| cuda.set_stack_limit(b))?;
            }
            let mut buffered: Vec<(usize, Vec<u8>)> = if pre_analyze {
                Vec::with_capacity(dir.modules.len())
            } else {
                Vec::new()
            };
            for (mod_idx, m) in dir.modules.iter().enumerate() {
                let Some(f) = module_files.get(m.cubin.as_str()) else {
                    continue;
                };
                let pt = match &meta {
                    Metadata::V4(man) => {
                        let Some(&idx) = row_by_offset.get(&f.offset) else {
                            continue;
                        };
                        pkg.decrypt_resource(man, &pk, namespace, &dir.table3[idx])?
                    }
                    Metadata::V6(_) => pkg.read_resource(&meta, f.offset, f.size)?,
                    Metadata::P2(_) => match boot_reader.as_mut() {
                        Some(reader) => reader.read_resource(f.offset, f.size)?,
                        None => pkg.read_payload2_resource(f.offset, f.size)?,
                    },
                };
                let pt =
                    stack_limit::read_module_override(&m.name, &module_overrides)?.unwrap_or(pt);
                if pre_analyze {
                    check_module_image(&m.name, &pt)?;
                    stack_plan.observe_cubin(&m.name, &pt);
                    buffered.push((mod_idx, pt));
                } else {
                    load_decoded_module(
                        &mut pkg,
                        &mut boot_reader,
                        &mut modules,
                        &mut globals_uploader,
                        m,
                        &pt,
                    )?;
                }
            }
            if pre_analyze {
                applied_stack = stack_plan
                    .resolve_and_apply(deterministic_full, |b| cuda.set_stack_limit(b))?;
                for (mod_idx, pt) in buffered {
                    load_decoded_module(
                        &mut pkg,
                        &mut boot_reader,
                        &mut modules,
                        &mut globals_uploader,
                        &dir.modules[mod_idx],
                        &pt,
                    )?;
                }
            }
            Ok(())
        })()
    };
    if let Err(err) = module_load_res {
        globals_uploader.abort(&cuda);
        return Err(err);
    }
    globals_uploader
        .finish(&cuda)
        .context("synchronizing module global uploads")?;
    drop(module_files);
    stack_plan.log_outcome(applied_stack.as_ref(), deterministic_full);
    let stack_limit = stack_limit::SessionStackLimit::new(stack_plan.recorded(), applied_stack);
    let kindle = match kindle_loaded.take() {
        Some(loaded) => Some(module_load::install_preloaded_kindle(
            loaded,
            kindle_mode,
            &cuda,
            &mut dir,
            &mut modules,
        )?),
        None => None,
    };
    let mut overlay_session = match overlay {
        None => None,
        Some(overlay) => Some(OverlaySession::install(
            overlay,
            selection.rank,
            selection.degree,
            &cuda,
            &mut modules,
            &mut dir.catalog,
        )?),
    };
    // The fast logits gather needs one peer-visible buffer per rank. Every
    // rank maps its own and publishes the VA before the commit barrier, so a
    // graph built after commit can address all four. A rank that cannot map
    // one publishes `None`; then every rank keeps the package's gather. A
    // failure to publish is a hard boot error: one rank must never take a
    // path the others did not.
    let mut logits_gather_note = None;
    let mut logits_gather = None;
    let world_rank = match &world {
        Some(_) if selection.degree == crate::logits_gather::WORLD => Some(selection.rank),
        _ => None,
    };
    match crate::logits_gather::acquire(world_rank, |rank| {
        crate::logits_gather::allocate(
            &cuda,
            world
                .as_ref()
                .expect("a world rank is only set when a world is installed"),
            rank,
            crate::logits_gather::MAX_BYTES,
        )
    })? {
        crate::logits_gather::Boot::Fast(buffers) => {
            serve_out!(
                "[    OK    ] Logits gather. fast path: rank {}/{} target buffer {:#x}, {} rank VAs published, {} B/rank",
                selection.rank + 1,
                selection.degree,
                buffers.target.local,
                crate::logits_gather::WORLD,
                buffers.target.bytes
            );
            match buffers.draft {
                Some(draft) => serve_out!(
                    "[    OK    ] Logits gather. fast path: rank {}/{} draft buffer {:#x}, {} rank VAs published, {} B/rank",
                    selection.rank + 1,
                    selection.degree,
                    draft.local,
                    crate::logits_gather::WORLD,
                    draft.bytes
                ),
                None => serve_err!(
                    "[  warn  ] Logits gather. a rank did not publish its draft buffer; the draft site keeps the package's AllGatherHeads"
                ),
            }
            logits_gather = Some(buffers);
        }
        crate::logits_gather::Boot::Unpublished => {
            serve_err!(
                "[  warn  ] Logits gather. a rank did not publish its buffer; keeping the package's AllGatherHeads"
            );
            logits_gather_note = Some("a rank did not publish its peer buffer".to_string());
        }
        crate::logits_gather::Boot::NoWorld => {
            serve_err!(
                "[  warn  ] Logits gather. fast needs a {}-rank same-process world; keeping the package's AllGatherHeads",
                crate::logits_gather::WORLD
            );
            logits_gather_note = Some(format!(
                "fast needs a {}-rank same-process world",
                crate::logits_gather::WORLD
            ));
        }
    }
    // The D2 departure fence is one more peer-published buffer, and its
    // publication is the same boot rendezvous as the gather's: every rank maps
    // its own 64-bit counter and waits for all four. `full` refuses a world or
    // mapping that is not the four-rank one; a silent partial fence is exactly
    // the nondeterministic run the mode exists to rule out.
    let mut fence = None;
    if deterministic.is_some_and(crate::deterministic::Level::is_full) {
        let Some(world) = world.as_ref() else {
            anyhow::bail!(
                "Determinism. full needs the same-process {}-rank world (--gpus 0,1,2,3): \
                 the departure fence has no shape for one rank",
                crate::deterministic::WORLD
            );
        };
        if selection.degree != crate::deterministic::WORLD {
            anyhow::bail!(
                "Determinism. full needs a {}-rank world; this boot selected rank {} of {}",
                crate::deterministic::WORLD,
                selection.rank,
                selection.degree
            );
        }
        let buffer = crate::deterministic::allocate(&cuda, world, selection.rank)?;
        let module = crate::deterministic::load(&cuda)?;
        modules.insert(crate::deterministic::MODULE.to_string(), module);
        serve_out!(
            "[    OK    ] Determinism. departure fence: rank {}/{}, own counter {:#x}, {} peer VAs published",
            buffer.rank() + 1,
            selection.degree,
            buffer.local,
            crate::deterministic::WORLD
        );
        fence = Some(buffer);
    }
    // Function-level attributes (row 11). The official loader applies every
    // signed `Function.attributes` pair with `cuFuncSetAttribute` after the
    // cubin is loaded and before any graph
    // (`helios/src/runtime_package/mod.rs:744-749`). Ember parsed them and
    // never applied them, so a kernel that requires a cluster width or a larger
    // dynamic-smem ceiling launched with defaults. A function that does not
    // resolve here is not a boot failure: the graph builder reports it as an
    // unresolved node if a graph actually uses it.
    // One `cuModuleGetFunction` and one `cuFuncSetAttribute` walk per
    // catalog row: a package of 10,410 rows has ~4 attributes each, and
    // re-resolving the function per pair costs 4x the driver calls. Pre-seed
    // `kernel_meta` with every resolved handle and any applied
    // `MAX_DYNAMIC_SHARED_SIZE_BYTES` (id 8) ceiling so later graph builds
    // reuse both without duplicate `cuModuleGetFunction` or `cuFuncSetAttribute`
    // driver calls.
    let mut kernel_meta = crate::session::KernelMetaCache::new(dir.catalog.len());
    let applied = kernel_meta.seed_from_catalog_attributes(
        &dir.catalog,
        |row| {
            let module = modules.get(&row.module)?;
            cuda.function(module, &row.function).ok()
        },
        |row, function, attr_id, attr_value| {
            cuda.set_function_attribute(&function, attr_id, attr_value)
                .with_context(|| {
                    format!(
                        "function attribute {attr_id}={attr_value} on {}.{}",
                        row.module, row.function
                    )
                })
        },
    )?;
    if applied > 0 {
        serve_out!(
            "[    OK    ] Function attributes.  {applied} cuFuncSetAttribute call(s) on {} catalog row(s)",
            dir.catalog.iter().filter(|row| !row.attrs.is_empty()).count()
        );
    }
    if let Some(world) = &world {
        // Every rank has finished mapping before any request can reach a
        // server. The lockstep gate will hold each graph launch until all ranks
        // arrive, so this commit is the point of no return for the mapping.
        world
            .commit(selection.rank)
            .map_err(|error| anyhow::anyhow!("{error}"))?;
        serve_out!(
            "[    OK    ] Rank commit.  {}/{} ranks mapped {} allocation(s) on device {gpu}              ({:.2} GiB local, {:.2} GiB peer views excluded)",
            selection.degree,
            selection.degree,
            plan.allocations
                .iter()
                .filter(|a| a.memory != ember_core::Memory::Peer)
                .count(),
            plan.allocations
                .iter()
                .filter(|a| a.memory != ember_core::Memory::Peer)
                .map(|a| a.size)
                .sum::<u64>() as f64
                / (1u64 << 30) as f64,
            plan.allocations
                .iter()
                .filter(|a| a.memory == ember_core::Memory::Peer)
                .map(|a| a.size)
                .sum::<u64>() as f64
                / (1u64 << 30) as f64,
        );
    }
    // Prove every graph the overlay targets for this rank before the session
    // exists. The graphs are read exactly as a launch will read them, so a
    // missing record, a hash mismatch or an unlaunchable replacement shape is a
    // boot failure here instead of a request-time surprise in a lazily built
    // graph. This is CPU and package I/O only; no graph is instantiated.
    if let Some(overlay) = overlay_session.as_mut() {
        overlay.preflight(
            &mut pkg,
            &man_raw,
            &pk,
            namespace,
            rank_ctx.as_ref(),
            &dir.catalog,
        )?;
    }
    let staging = StagingIndex::new(&plan, &dir);
    Ok(Session {
        decode_heads_tried: false,
        prefill_batch_tried: false,
        decode_batch_tried: false,
        decode_band: None,
        logits_gather_tried: false,
        logits_gather,
        logits_gather_note,
        logits_gather_routes: std::collections::BTreeMap::new(),
        logits_gather_boot: Default::default(),
        deterministic,
        fence,
        shadow_probe: None,
        pkg,
        man_raw: std::sync::Arc::from(man_raw.into_boxed_slice()),
        dir,
        pk,
        cuda: std::rc::Rc::new(cuda),
        plan,
        staging,
        load_io,
        modules,
        stack_limit,
        rank_ctx,
        kindle,
        kindle_mode,
        overlay: overlay_session,
        capture,
        engram_ready_graphs: std::collections::HashSet::new(),
        engram_ready_events: std::collections::HashSet::new(),
        engram_ready_handles: std::collections::HashMap::new(),
        kernel_meta,
        readback: Default::default(),
        vmm_runtime: None,
        vmm_copy_stream: None,
    })
}

/// Read the first int64 of a scheduler buffer at its plan address.
pub(crate) fn read_i64(s: &Session, buffer: &str) -> Result<i64> {
    let va = s.staging.scheduler_va(buffer)?;
    let mut raw = [0u8; 8];
    s.readback()
        .read(readback::Site::SchedulerWords, &mut raw, va)?;
    Ok(i64::from_le_bytes(raw))
}

/// Read the first `n` int64 of a buffer, for the ones whose row is a block.
///
/// `request_state_rows` is eight int64 per lane - column 0 is the lane's own state
/// row and 1..7 are its speculative rows - so reading it with [`read_i64`] shows
/// column 0 and silently implies the array is one wide. That is the confusion that
/// hid a real lane-indexing bug on the packager's side.
pub(crate) fn read_i64s(s: &Session, buffer: &str, n: usize) -> Result<Vec<i64>> {
    let va = s.staging.scheduler_va(buffer)?;
    let mut raw = vec![0u8; n * 8];
    s.readback()
        .read(readback::Site::SchedulerWords, &mut raw, va)?;
    Ok(raw
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
        .collect())
}

/// Read raw bytes from a buffer's device address (the first `n` bytes it owns).
pub(crate) fn read_bytes(s: &Session, buffer: &str, n: usize) -> Result<Vec<u8>> {
    let va = s.staging.scheduler_va(buffer)?;
    let mut raw = vec![0u8; n];
    s.readback()
        .read(readback::Site::SchedulerBytes, &mut raw, va)?;
    Ok(raw)
}

/// Byte layout of the package's completion-record table. The checked
/// implementation lives beside the ABI-4 reader in `ember_core::completion`;
/// session code uses the same shape, strides and overflow refusals as pure
/// fixtures instead of maintaining a second, unchecked layout decoder.
pub(crate) use ember_core::completion::RecordLayout;

/// The completion table's layout, from the plan's declared buffers.
pub(crate) fn record_layout(plan: &ember_core::LoadPlan) -> Option<RecordLayout> {
    plan.buffers
        .iter()
        .find(|b| b.name == "completion_records")
        .and_then(|b| RecordLayout::from_shape(&b.shape))
}

/// A scheduler buffer's device and byte offset, as the signed plan resolves it.
///
/// `RequestFrame::address` only reports an explicit `Backing::Device`. Protobuf
/// omits a zero scalar, so a device buffer at offset 0 decodes as
/// `Backing::Other { name }`; `LoadPlan::build` resolves that back to the named
/// allocation at offset 0 (see the `Backing::Other` arm above). Execution reads
/// buffers through this plan resolution, so any proof or reader that must agree
/// with a launch has to use the same mapping rather than the raw directory one.
pub(crate) fn plan_buffer_address<'a>(
    plan: &'a ember_core::LoadPlan,
    name: &str,
) -> Option<(&'a str, u64)> {
    let b = plan.buffers.iter().find(|b| b.name == name)?;
    let device = b.device.as_deref()?;
    let offset = b.offset?;
    Some((device, offset))
}

/// The frame the next completion write targets, as the package declares it.
///
/// The runtime double-buffers completion rows and names the live frame in a one-word
/// `frame_index` buffer; the graph adds that frame's base to the row it addresses.
/// A package that does not declare the buffer has one frame, so 0 is its frame.
pub(crate) fn record_frame(s: &Session, layout: &RecordLayout) -> usize {
    if layout.frames() <= 1 {
        return 0;
    }
    let Some(va) = s.staging.frame_index_va else {
        return 0;
    };
    let mut raw = [0u8; 4];
    if s.readback()
        .read(readback::Site::FrameIndex, &mut raw, va)
        .is_err()
    {
        return 0;
    }
    let frame = i32::from_le_bytes(raw);
    usize::try_from(frame).unwrap_or(0).min(layout.frames() - 1)
}

/// The clamped frame and its byte offset in a `[frames, slots, depth]` FP32
/// sidecar. The host stages `sequence % 2` into the graph's `frame_index`
/// (`helios/src/execution/transport.rs:680,1055-1057`), so the completion row
/// and both sidecars must read the same frame half.
fn feedback_frame_byte_offset(
    frames: usize,
    lanes: usize,
    capacity: usize,
    frame: usize,
) -> Result<(usize, usize)> {
    let frames = frames.max(1);
    let frame = frame.min(frames - 1);
    let row_words = lanes
        .checked_mul(capacity)
        .ok_or_else(|| anyhow::anyhow!("feedback frame size overflows"))?;
    let at = frame
        .checked_mul(row_words)
        .and_then(|word| word.checked_mul(4))
        .ok_or_else(|| anyhow::anyhow!("feedback frame offset overflows"))?;
    Ok((frame, at))
}

/// Copy one FP32 feedback frame and decode every request row.
///
/// Both `proposal_confidence` and `completion_speculative_survival` are
/// `float32[2, request_slots, depth]` frames produced by the same launch and
/// read from the same `frame_index` the completion row used. The reference
/// copies the whole half-frame after the producing graph's event
/// (`helios/src/execution/transport.rs:775-790,970-987`) and decodes it with
/// native-endian f32 words (`transport.rs:976-985`). A package that does not
/// declare the buffer returns `None`, which the caller treats as "no
/// evidence", not as zeros.
///
/// `source` names the copy: [`FeedbackSource::Side`]'s stream is
/// [`readback::Device::read_on`]'s, which the caller orders behind the
/// producing launch; the frame axis keeps a later launch's writes out of the
/// half read here.
#[inline]
pub(crate) fn feedback_uses_mapped_host(source: &FeedbackSource<'_>, mapped_host: bool) -> bool {
    mapped_host
        && matches!(
            source,
            FeedbackSource::Ahead(None) | FeedbackSource::SideAhead { ahead: None, .. }
        )
}

fn read_feedback_frame_with<T>(
    s: &Session,
    name: &str,
    frame: usize,
    source: FeedbackSource<'_>,
    decode: impl FnOnce(usize, &[u8]) -> Result<T>,
) -> Result<Option<T>> {
    let Some((capacity, src, len, mapped_host)) = feedback_frame_span_and_mapped(s, name, frame)?
    else {
        return Ok(None);
    };
    let site = readback::Site::FeedbackFrame;
    if feedback_uses_mapped_host(&source, mapped_host) {
        // SAFETY: a live `Session` unconditionally mapped every
        // `is_mapped_host()` allocation via `map_host_at`,
        // `is_mapped_host_range` bounds-checked `src..src + len`, and both
        // `Ahead(None)` and `SideAhead { ahead: None, .. }` run only after
        // synchronizing the producing launch (for C=1 pipelined rounds,
        // `wait_spec_round(true)` syncs `readback_stream` behind
        // `copied_event` while any successor writes the sibling frame).
        let value = unsafe {
            s.readback()
                .read_mapped_host_with(site, len, src, |raw| decode(capacity, raw))?
        };
        return Ok(Some(value));
    }
    let value = match source {
        #[cfg(test)]
        FeedbackSource::Side(side) => s
            .readback()
            .read_on_with(site, side, len, src, |raw| decode(capacity, raw))?,
        FeedbackSource::Ahead(ahead) => {
            s.readback()
                .read_or_ahead_with(site, ahead, len, src, |raw| decode(capacity, raw))?
        }
        FeedbackSource::SideAhead { side, ahead } => {
            s.readback()
                .read_on_or_ahead_with(site, side, ahead, len, src, |raw| decode(capacity, raw))?
        }
    };
    Ok(Some(value))
}

/// Contiguous flat `[rows, cols]` f32 feedback frame matrix, reusable across
/// speculative decode rounds with zero per-slot `Vec<f32>` allocations.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct FeedbackMatrix {
    cols: usize,
    data: Vec<f32>,
}

impl FeedbackMatrix {
    #[inline]
    pub(crate) fn clear(&mut self) {
        self.cols = 0;
        self.data.clear();
    }

    #[cfg(test)]
    pub(crate) fn set_single_row(&mut self, row: &[f32]) {
        self.cols = row.len();
        self.data.clear();
        self.data.extend_from_slice(row);
    }

    #[cfg(test)]
    pub(crate) fn from_rows(rows: &[&[f32]]) -> Self {
        let cols = rows.first().map_or(0, |r| r.len());
        let mut data = Vec::with_capacity(rows.len() * cols);
        for row in rows {
            assert_eq!(row.len(), cols, "feedback matrix rows must share width");
            data.extend_from_slice(row);
        }
        Self { cols, data }
    }

    #[inline]
    pub(crate) fn row(&self, slot: usize) -> Option<&[f32]> {
        if self.cols == 0 {
            return None;
        }
        let start = slot.checked_mul(self.cols)?;
        let end = start.checked_add(self.cols)?;
        self.data.get(start..end)
    }

    /// Materialize nested `Vec<Vec<f32>>` rows only on cold diagnostic paths
    /// (such as the opt-in planner ledger).
    pub(crate) fn to_rows(&self) -> Vec<Vec<f32>> {
        if self.cols == 0 || self.data.is_empty() {
            return Vec::new();
        }
        self.data
            .chunks_exact(self.cols)
            .map(|row| row.to_vec())
            .collect()
    }
}

#[cold]
#[inline(never)]
fn invalid_confidence_error(drafts: usize, data: &[f32]) -> anyhow::Error {
    for (idx, &value) in data.iter().enumerate() {
        if !valid_confidence(value) {
            let slot = idx / drafts;
            let depth = idx % drafts;
            return anyhow::anyhow!(
                "proposal_confidence slot {slot} depth {depth} is {value}; the reference \
                 requires a finite probability in 0..=1"
            );
        }
    }
    anyhow::anyhow!("proposal_confidence contains an out-of-range value")
}

pub(crate) fn decode_proposal_confidence_into(
    capacity: usize,
    drafts: usize,
    raw: &[u8],
    out: &mut FeedbackMatrix,
) -> Result<()> {
    if drafts > capacity {
        out.clear();
        anyhow::bail!("proposal_confidence declares {capacity} depth(s); the graph reads {drafts}");
    }
    if capacity == 0 {
        out.clear();
        return Ok(());
    }
    let row_bytes = capacity * 4;
    let rows = raw.len() / row_bytes;
    let total = rows * drafts;
    // Reuse the existing initialized `Vec<f32>` length across steady-state
    // rounds without zero-filling it before overwriting every element.
    if out.data.len() != total {
        out.data.resize(total, 0.0);
    }
    // IEEE-754 `(0.0..=1.0).contains(&v)` is false for NaN and ±Inf, so it is
    // equivalent to `valid_confidence(v)` while allowing LLVM to auto-vectorize
    // the decode and bounds check in a single branchless pass.
    let mut bad = false;
    if drafts == capacity {
        let (chunks, _) = raw[..total * 4].as_chunks::<4>();
        for (dst, chunk) in out.data.iter_mut().zip(chunks) {
            let value = f32::from_ne_bytes(*chunk);
            bad |= !(0.0..=1.0).contains(&value);
            *dst = value;
        }
    } else if drafts > 0 {
        let prefix_bytes = drafts * 4;
        for (dst_row, row_raw) in out
            .data
            .chunks_exact_mut(drafts)
            .zip(raw.chunks_exact(row_bytes))
        {
            let (chunks, _) = row_raw[..prefix_bytes].as_chunks::<4>();
            for (dst, chunk) in dst_row.iter_mut().zip(chunks) {
                let value = f32::from_ne_bytes(*chunk);
                bad |= !(0.0..=1.0).contains(&value);
                *dst = value;
            }
        }
    }
    if bad {
        let err = invalid_confidence_error(drafts, &out.data);
        out.clear();
        return Err(err);
    }
    out.cols = drafts;
    Ok(())
}

pub(crate) fn decode_speculative_survival_into(
    capacity: usize,
    raw: &[u8],
    out: &mut FeedbackMatrix,
) {
    if capacity == 0 {
        out.clear();
        return;
    }
    let row_bytes = capacity * 4;
    let rows = raw.len() / row_bytes;
    let total_floats = rows * capacity;
    let used_bytes = total_floats * 4;
    if out.data.len() != total_floats {
        out.data.resize(total_floats, 0.0);
    }
    let (chunks, _) = raw[..used_bytes].as_chunks::<4>();
    for (dst, chunk) in out.data.iter_mut().zip(chunks) {
        *dst = f32::from_ne_bytes(*chunk);
    }
    out.cols = capacity;
}

/// How feedback frame readers copy a device frame.
pub(crate) enum FeedbackSource<'a> {
    /// A copy on this stream, waited for alone; `None` is the synchronous copy.
    #[cfg(test)]
    Side(Option<u64>),
    /// The copies [`readback::Device::enqueue_ahead`] put behind the launch,
    /// once its stream has passed them. A frame they do not cover is copied
    /// synchronously.
    Ahead(Option<(readback::Ahead, &'a mut Option<ember_cuda::Pinned>)>),
    /// Like [`FeedbackSource::Ahead`], but any fallback or recopy uses `side`
    /// (`Cuda::copy_dtoh_on(Some(stream), ...)`) so a pipelined readback never
    /// falls back to the default stream while a successor is running.
    SideAhead {
        side: Option<u64>,
        ahead: Option<(readback::Ahead, &'a mut Option<ember_cuda::Pinned>)>,
    },
}

/// One feedback frame's depth capacity, device address, byte length, and
/// whether it lies inside a mapped-host allocation (cached at boot in
/// [`StagingIndex`]); `None` when the package does not declare the buffer.
pub(crate) fn feedback_frame_span_and_mapped(
    s: &Session,
    name: &str,
    frame: usize,
) -> Result<Option<(usize, u64, usize, bool)>> {
    match s.staging.feedback_frame_span_cached(name, frame)? {
        Some((cap, va, len, Some(mapped))) => Ok(Some((cap, va, len, mapped))),
        Some((cap, va, len, None)) => {
            let mapped = s.plan.is_mapped_host_range(va, len as u64);
            Ok(Some((cap, va, len, mapped)))
        }
        None => Ok(None),
    }
}

/// The reference's confidence domain: finite and in `0..=1`
/// (`helios/src/scheduler.rs:223-227`).
pub(crate) fn valid_confidence(value: f32) -> bool {
    value.is_finite() && (0.0..=1.0).contains(&value)
}

/// Read one lane's `proposal_confidence` row from the launch's frame.
///
/// The ABI-6 packed program writes one FP32 marginal confidence per draft
/// position as `[2, request_slots, draft_capacity]`; the live frame is the
/// same `frame_index` the completion row used. The reference reads this
/// frame after every packed round and multiplies it into a cumulative prefix
/// forecast (`helios/src/scheduler/rounds.rs:206-224`). A package without the
/// buffer returns an empty row, which the planner treats as "no confidence
/// evidence" rather than as a zero. Every returned value is checked against
/// the reference's `0..=1` finite domain (`scheduler.rs:223-227`).
#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn read_proposal_confidence(
    s: &Session,
    frame: usize,
    slot: i64,
    drafts: usize,
) -> Result<Vec<f32>> {
    read_proposal_confidence_from(s, frame, slot, drafts, FeedbackSource::Side(None))
}

/// [`read_proposal_confidence`] from a caller-provided [`FeedbackSource`] (e.g.
/// pre-landed [`FeedbackSource::Ahead`] copies behind the launch), preserving
/// exact single-slot validation.
pub(crate) fn read_proposal_confidence_from(
    s: &Session,
    frame: usize,
    slot: i64,
    drafts: usize,
    source: FeedbackSource<'_>,
) -> Result<Vec<f32>> {
    let Some(confidence) =
        read_feedback_frame_with(s, "proposal_confidence", frame, source, |capacity, raw| {
            let slot = usize::try_from(slot)
                .with_context(|| format!("proposal_confidence slot {slot} is negative"))?;
            let row_bytes = capacity * 4;
            let row_count = raw.len() / row_bytes;
            if slot >= row_count || drafts > capacity {
                anyhow::bail!(
                    "proposal_confidence read slot {slot} / {drafts} draft(s); the frame has \
                     {row_count} row(s) of {capacity}"
                );
            }
            let row_raw = &raw[slot * row_bytes..slot * row_bytes + drafts * 4];
            let mut out = Vec::with_capacity(drafts);
            for (depth, chunk) in row_raw.chunks_exact(4).enumerate() {
                let value = f32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                if !valid_confidence(value) {
                    anyhow::bail!(
                        "proposal_confidence slot {slot} depth {depth} is {value}; the reference \
                         requires a finite probability in 0..=1"
                    );
                }
                out.push(value);
            }
            Ok(out)
        })?
    else {
        return Ok(Vec::new());
    };
    Ok(confidence)
}

/// Read and validate every slot's `proposal_confidence` row into a reusable
/// flat [`FeedbackMatrix`] (`Ok(true)` when populated, `Ok(false)` when the
/// package declares no `proposal_confidence` buffer).
pub(crate) fn read_proposal_confidence_into(
    s: &Session,
    frame: usize,
    drafts: usize,
    source: FeedbackSource<'_>,
    out: &mut FeedbackMatrix,
) -> Result<bool> {
    match read_feedback_frame_with(s, "proposal_confidence", frame, source, |capacity, raw| {
        decode_proposal_confidence_into(capacity, drafts, raw, out)
    }) {
        Ok(Some(())) => Ok(true),
        Ok(None) => {
            out.clear();
            Ok(false)
        }
        Err(err) => {
            out.clear();
            Err(err)
        }
    }
}

/// Read and validate every slot's `proposal_confidence` row for a packed wave.
///
/// The confidence frame is indexed by proposal row, not by physical request
/// slot (`helios/src/scheduler/rounds.rs:208-219`); the caller selects the row
/// that matches the step lane order. A package without the buffer returns an
/// empty vector. `source` is [`read_feedback_frame`]'s.
#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn read_proposal_confidence_rows(
    s: &Session,
    frame: usize,
    drafts: usize,
    source: FeedbackSource<'_>,
) -> Result<Vec<Vec<f32>>> {
    let mut matrix = FeedbackMatrix::default();
    if !read_proposal_confidence_into(s, frame, drafts, source, &mut matrix)? {
        return Ok(Vec::new());
    }
    Ok(matrix.to_rows())
}

/// Read every slot's `completion_speculative_survival` row into a reusable flat
/// [`FeedbackMatrix`] (`Ok(true)` when populated, `Ok(false)` when the package
/// declares no survival buffer).
pub(crate) fn read_speculative_survival_into(
    s: &Session,
    frame: usize,
    source: FeedbackSource<'_>,
    out: &mut FeedbackMatrix,
) -> Result<bool> {
    match read_feedback_frame_with(
        s,
        "completion_speculative_survival",
        frame,
        source,
        |capacity, raw| {
            decode_speculative_survival_into(capacity, raw, out);
            Ok(())
        },
    ) {
        Ok(Some(())) => Ok(true),
        Ok(None) => {
            out.clear();
            Ok(false)
        }
        Err(err) => {
            out.clear();
            Err(err)
        }
    }
}

/// Read every slot's `completion_speculative_survival` row for a packed wave.
///
/// The survival frame is indexed by physical request slot
/// (`helios/src/scheduler.rs:2529-2531`); each row is the full `T - 1` depth
/// surface for the caller's observed-extent validation. A package without the
/// buffer returns an empty vector. `source` is [`read_feedback_frame`]'s.
#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn read_speculative_survival_rows(
    s: &Session,
    frame: usize,
    source: FeedbackSource<'_>,
) -> Result<Vec<Vec<f32>>> {
    let mut matrix = FeedbackMatrix::default();
    if !read_speculative_survival_into(s, frame, source, &mut matrix)? {
        return Ok(Vec::new());
    }
    Ok(matrix.to_rows())
}

/// Read one lane's `completion_speculative_survival` row from the launch's
/// frame.
///
/// The row is cumulative survival through each draft depth, with `-1` after
/// the observed extent (`helios/src/execution/transport.rs:185-210`). A
/// package that does not declare the buffer returns an empty row. The caller
/// validates the observed extent with [`crate::mtp_serve::validate_survival`].
#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn read_speculative_survival(s: &Session, frame: usize, slot: i64) -> Result<Vec<f32>> {
    read_speculative_survival_from(s, frame, slot, FeedbackSource::Side(None))
}

/// [`read_speculative_survival`] from a caller-provided [`FeedbackSource`].
pub(crate) fn read_speculative_survival_from(
    s: &Session,
    frame: usize,
    slot: i64,
    source: FeedbackSource<'_>,
) -> Result<Vec<f32>> {
    let Some(row) = read_feedback_frame_with(
        s,
        "completion_speculative_survival",
        frame,
        source,
        |capacity, raw| {
            let slot = usize::try_from(slot).with_context(|| {
                format!("completion_speculative_survival slot {slot} is negative")
            })?;
            let row_bytes = capacity * 4;
            let row_count = raw.len() / row_bytes;
            if slot >= row_count {
                anyhow::bail!("completion_speculative_survival has no slot {slot}");
            }
            let row_raw = &raw[slot * row_bytes..(slot + 1) * row_bytes];
            Ok(row_raw
                .chunks_exact(4)
                .map(|chunk| f32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                .collect::<Vec<_>>())
        },
    )?
    else {
        return Ok(Vec::new());
    };
    Ok(row)
}

/// Refuse a declared completion-table byte capacity that cannot hold the
/// `[frames, lanes, words]` extent the plan derives. Every per-row read lies
/// inside this table, so a short allocation is malformed, not an empty row.
fn check_completion_table_capacity(declared: u64, layout: &RecordLayout) -> Result<()> {
    if declared < layout.table_bytes() as u64 {
        anyhow::bail!(
            "completion_records declares {} B but its shape needs {} B",
            declared,
            layout.table_bytes()
        );
    }
    Ok(())
}

fn require_completion_table_capacity(s: &Session, layout: &RecordLayout) -> Result<()> {
    let declared = s.staging.plan_buffer_capacity("completion_records");
    check_completion_table_capacity(declared, layout)
}

/// Copy the whole completion table once, with its layout and live frame.
///
/// A concurrent speculative wave reads one row per lane after a single launch.
/// Copying the table once keeps those rows from one device snapshot: reading
/// each row separately could straddle a later launch and mix two frames. The
/// returned frame is the one the launch wrote; every lane in the wave must bind
/// that frame, and `mtp_batch` refuses a mixed-frame wave.
pub(crate) fn read_completion_table(s: &Session) -> Result<(RecordLayout, usize, Vec<u8>)> {
    read_completion_table_at(s, None)
}

/// Copy the whole completion table and name the frame the caller staged.
///
/// `frame` is the selector a launch staged (`completion_frame(plan, seq)` at the
/// caller). `None` keeps the historical read of the device's own `frame_index`,
/// which is only safe for a package whose selector no launch advances.
pub(crate) fn read_completion_table_at(
    s: &Session,
    frame: Option<usize>,
) -> Result<(RecordLayout, usize, Vec<u8>)> {
    read_completion_table_from(s, frame, None)
}

/// [`read_completion_table_at`] from the copy [`readback::Device::enqueue_ahead`]
/// put behind the launch, when `ahead` holds this table's.
pub(crate) fn read_completion_table_from(
    s: &Session,
    frame: Option<usize>,
    ahead: Option<(readback::Ahead, &mut Option<ember_cuda::Pinned>)>,
) -> Result<(RecordLayout, usize, Vec<u8>)> {
    let mut raw = Vec::new();
    let (layout, frame) = read_completion_table_into(s, frame, ahead, &mut raw)?;
    Ok((layout, frame, raw))
}

/// [`read_completion_table_from`] writing into a caller-owned `raw` buffer so
/// steady-state decode rounds reuse one allocation across launches.
pub(crate) fn read_completion_table_into(
    s: &Session,
    frame: Option<usize>,
    ahead: Option<(readback::Ahead, &mut Option<ember_cuda::Pinned>)>,
    raw: &mut Vec<u8>,
) -> Result<(RecordLayout, usize)> {
    let (layout, src) = completion_table_span(s)?;
    if let Some(frame) = frame {
        if frame >= layout.frames() {
            anyhow::bail!(
                "completion table has {} frame(s); launch named frame {frame}",
                layout.frames()
            );
        }
    }
    let table_bytes = layout.table_bytes();
    if raw.len() != table_bytes {
        raw.resize(table_bytes, 0);
    }
    if let Some(f) = frame.filter(|_| {
        ahead
            .as_ref()
            .is_some_and(|(ahead, _)| ahead.len() == layout.frame_bytes())
    }) {
        let frame_len = layout.frame_bytes();
        let frame_off = f * frame_len;
        s.readback().read_or_ahead(
            readback::Site::CompletionTable,
            ahead,
            &mut raw[frame_off..frame_off + frame_len],
            src + frame_off as u64,
        )?;
        return Ok((layout, f));
    }
    s.readback()
        .read_or_ahead(readback::Site::CompletionTable, ahead, raw, src)?;
    let frame = match frame {
        Some(frame) => frame,
        None => record_frame(s, &layout),
    };
    Ok((layout, frame))
}

mod completion_rows;
pub(crate) use completion_rows::CompletionRows;

/// Read the requested rows of `frame` into their natural offsets in `raw`.
/// The fallback and any recopy use exactly the same interval as read-ahead.
pub(crate) fn read_completion_frame_into(
    s: &Session,
    frame: usize,
    rows: CompletionRows,
    ahead: Option<(readback::Ahead, &mut Option<ember_cuda::Pinned>)>,
    raw: &mut Vec<u8>,
) -> Result<(RecordLayout, usize)> {
    let (layout, src) = completion_table_span(s)?;
    let Some(range) = rows.range(layout, frame) else {
        anyhow::bail!(
            "completion table has {} frame(s); launch named frame {frame}",
            layout.frames()
        );
    };
    let table_bytes = layout.table_bytes();
    if raw.len() != table_bytes {
        raw.resize(table_bytes, 0);
    }
    let row_src = src + range.start as u64;
    s.readback().read_or_ahead(
        readback::Site::CompletionTable,
        ahead,
        &mut raw[range],
        row_src,
    )?;
    Ok((layout, frame))
}

/// The completion table's layout, device address, and whether it lies in a
/// mapped-host allocation.
pub(crate) fn completion_table_span_and_mapped(s: &Session) -> Result<(RecordLayout, u64, bool)> {
    if let Some((layout, va)) = s.staging.completion_table {
        return Ok((layout, va, s.staging.completion_table_mapped_host));
    }
    let (layout, va) = completion_table_span(s)?;
    let mapped = s.plan.is_mapped_host_range(va, layout.table_bytes() as u64);
    Ok((layout, va, mapped))
}

/// The completion table's layout and device address; its length is
/// `layout.table_bytes()`.
pub(crate) fn completion_table_span(s: &Session) -> Result<(RecordLayout, u64)> {
    if let Some(cached) = s.staging.completion_table {
        return Ok(cached);
    }
    let layout = s.staging.record_layout.ok_or_else(|| {
        anyhow::anyhow!("completion_records has no declared [frames, lanes, words] shape")
    })?;
    let va = s.staging.scheduler_va("completion_records")?;
    require_completion_table_capacity(s, &layout)?;
    Ok((layout, va))
}

/// Copy the whole completion table on `stream` after `event`, then wait for that
/// copy only.
///
/// The dense lookahead reads step N's rows while step N+1 is executing. A
/// default-stream copy would synchronize with the serving stream and therefore
/// with N+1; ordering this stream on N's event keeps the read on N's completion
/// and lets the host parse it during N+1's device time.
#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn read_completion_table_async(
    s: &Session,
    stream: u64,
    event: u64,
) -> Result<(RecordLayout, Vec<u8>)> {
    read_completion_table_async_frame(s, stream, event, None)
}

/// Copy one staged completion `frame` (or the whole table when `frame` is
/// `None`) on `stream` after `event`, placing the copied frame at its normal
/// offset inside a `layout.table_bytes()` buffer so callers keep identical
/// `(frame, slot)` indexing while halving DMA traffic and never touching the
/// sibling frame a successor launch may be writing.
pub(crate) fn read_completion_table_async_frame(
    s: &Session,
    stream: u64,
    event: u64,
    frame: Option<usize>,
) -> Result<(RecordLayout, Vec<u8>)> {
    let mut raw = Vec::new();
    let selection = frame.map(|f| (f, CompletionRows::All));
    let layout =
        read_completion_table_async_from_into(s, stream, event, selection, None, &mut raw)?;
    Ok((layout, raw))
}

/// Read the selected physical rows into their original offsets, or the whole
/// table when no frame is known. The event and read-ahead ordering are the
/// same for a single row and a full frame.
pub(crate) fn read_completion_table_async_from_into(
    s: &Session,
    stream: u64,
    event: u64,
    selection: Option<(usize, CompletionRows)>,
    ahead: Option<(readback::Ahead, &mut Option<ember_cuda::Pinned>)>,
    raw: &mut Vec<u8>,
) -> Result<RecordLayout> {
    let (layout, src) = completion_table_span(s)?;
    let range = match selection {
        Some((frame, rows)) => rows.range(layout, frame).ok_or_else(|| {
            anyhow::anyhow!(
                "completion table has {} frame(s); launch named frame {frame}",
                layout.frames()
            )
        })?,
        None => 0..layout.table_bytes(),
    };
    let table_bytes = layout.table_bytes();
    if raw.len() != table_bytes {
        raw.resize(table_bytes, 0);
    }
    let row_src = src + range.start as u64;
    // An ahead token is only handed back after its stream passed; otherwise
    // order the synchronous side-stream read behind the producer's event.
    if ahead.is_none() {
        s.cuda.stream_wait_event(stream, event)?;
    }
    s.readback().read_on_or_ahead(
        readback::Site::CompletionTableAsync,
        Some(stream),
        ahead,
        &mut raw[range],
        row_src,
    )?;
    Ok(layout)
}

/// The completion record's full header, in the order the runtime reads it
/// (`helios/src/execution/transport.rs`, `CompletionRecord::fields`):
/// generation, submission_sequence, consumed_tokens, generated_tokens,
/// token_id, status, error_code, reserved. `status >= 2` means the request is
/// finished and `status == 3` means it failed, which is how the publisher stops.
/// The allocation and byte offset of one slot's completion row.
///
/// Every stride comes from the shape the package declares (`[frames, lanes, words]`:
/// `pkg31` is `[2, 16, 24]`, so a lane row is 192 B, a frame 3,072 B and the table
/// 6,144 B). `frame` is the frame a launch staged; `None` reads the package's
/// own mutable `frame_index` word - a double-buffered table has two copies and
/// the graph writes the frame it was given. No step here is a fixed constant.
fn record_row_va_at(
    s: &Session,
    frame: Option<usize>,
    slot: i64,
) -> Result<(u64, usize, RecordLayout)> {
    let (layout, base_va) = match s.staging.completion_table {
        Some(cached) => cached,
        None => {
            let layout = s.staging.record_layout.ok_or_else(|| {
                anyhow::anyhow!("completion_records has no declared [frames, lanes, words] shape")
            })?;
            let base_va = s.staging.scheduler_va("completion_records")?;
            (layout, base_va)
        }
    };
    let slot = usize::try_from(slot)
        .ok()
        .filter(|&slot| slot < layout.lanes())
        .ok_or_else(|| {
            anyhow::anyhow!(
                "completion record slot {slot} is outside the package's {} lanes",
                layout.lanes()
            )
        })?;
    let frame = match frame {
        Some(frame) if frame < layout.frames() => frame,
        Some(frame) => anyhow::bail!(
            "completion table has {} frame(s); launch named frame {frame}",
            layout.frames()
        ),
        None => record_frame(s, &layout),
    };
    let row = layout.row_offset(frame, slot).ok_or_else(|| {
        anyhow::anyhow!("completion table has no row for frame {frame} slot {slot}")
    })?;
    Ok((base_va + row as u64, row, layout))
}

/// The completion table is per *physical slot*, so a caller that submitted a lane must
/// name it: reading the table's base for a lane at slot 1 reads lane 0's record - a row
/// the publisher may have cleared, or another live request's sample.
pub(crate) fn read_record_header(
    s: &Session,
    slot: i64,
) -> Result<ember_core::completion::RecordHeader> {
    read_record_header_in_frame(s, None, slot)
}

/// Device address, header byte length, and mapped-host flag for one staged
/// completion header row (`frame`, `slot`).
pub(crate) fn record_header_span_and_mapped(
    s: &Session,
    frame: usize,
    slot: i64,
) -> Result<(u64, usize, bool)> {
    let (layout, base_va, mapped) = completion_table_span_and_mapped(s)?;
    let slot = usize::try_from(slot)
        .ok()
        .filter(|&slot| slot < layout.lanes())
        .ok_or_else(|| {
            anyhow::anyhow!(
                "completion record slot {slot} is outside the package's {} lanes",
                layout.lanes()
            )
        })?;
    if frame >= layout.frames() {
        anyhow::bail!(
            "completion table has {} frame(s); launch named frame {frame}",
            layout.frames()
        );
    }
    let row = layout.row_offset(frame, slot).ok_or_else(|| {
        anyhow::anyhow!("completion table has no row for frame {frame} slot {slot}")
    })?;
    let want = record_header_bytes(layout.words(), row, layout.table_bytes());
    Ok((base_va + row as u64, want, mapped))
}

/// The same row, from the completion frame a launch staged.
///
/// The live `frame_index` word is mutable and a later launch may have advanced
/// it before the host reads back, so a caller that wants the row *this* launch
/// wrote must pass the `Report::frame` it staged. Reading the live frame can
/// return another frame's row, whose generation or consumed count belongs to a
/// different launch (the state-transfer predicate in `serve.rs`).
pub(crate) fn read_record_header_at(
    s: &Session,
    frame: usize,
    slot: i64,
) -> Result<ember_core::completion::RecordHeader> {
    read_record_header_in_frame(s, Some(frame), slot)
}

fn read_record_header_in_frame(
    s: &Session,
    frame: Option<usize>,
    slot: i64,
) -> Result<ember_core::completion::RecordHeader> {
    read_record_header_with(s, frame, slot, |va, dst| {
        let site = readback::Site::CompletionHeader;
        readback::read_completion_header(
            dst,
            |dst| s.readback().read(site, dst, va),
            |dst| {
                s.readback()
                    .read_in_context(site, s.cuda.context_handle(), dst, va)
            },
        )
    })
}

/// The planner-backed MTP restore may retry an exhausted copy once on its
/// producer stream. Reuse exactly the original row address and length, and
/// keep ordinary recopies stream-ordered on `stream` instead of legacy stream 0.
pub(crate) fn read_mtp_restore_header_at_or_ahead(
    s: &Session,
    frame: usize,
    slot: i64,
    rank: usize,
    stream: u64,
    allow_recovery: &std::cell::Cell<bool>,
    ahead: Option<(readback::Ahead, &mut Option<ember_cuda::Pinned>)>,
) -> Result<ember_core::completion::RecordHeader> {
    readback::read_record_header_on_stream_or_ahead(
        s,
        frame,
        slot,
        rank,
        stream,
        allow_recovery,
        ahead,
    )
}

pub(super) fn read_record_header_with(
    s: &Session,
    frame: Option<usize>,
    slot: i64,
    copy: impl FnOnce(u64, &mut [u8]) -> Result<()>,
) -> Result<ember_core::completion::RecordHeader> {
    let (va, row, layout) = record_row_va_at(s, frame, slot)?;
    let want = record_header_bytes(layout.words(), row, layout.table_bytes());
    let mut raw = [0u8; RECORD_HEADER_WORDS * 8];
    copy(va, &mut raw[..want])?;
    let one_row = RecordLayout::from_shape(&[layout.words() as u64]).ok_or_else(|| {
        anyhow::anyhow!("completion record row shape {} is invalid", layout.words())
    })?;
    Ok(ember_core::completion::read_header(
        &raw[..want],
        &one_row,
        0,
        0,
    )?)
}

/// Tuple compatibility for the older replay loops. New serving code reads the
/// typed header so it cannot confuse submission sequence (word 1) with status
/// (word 5).
pub(crate) fn read_record_full(
    s: &Session,
    slot: i64,
) -> Result<(i64, i64, i64, i64, i64, i64, i64, i64)> {
    let header = read_record_header(s, slot)?;
    Ok((
        header.generation,
        header.sequence,
        header.consumed,
        header.generated,
        header.sampled,
        header.status,
        header.error,
        header.reserved,
    ))
}

/// Read and validate one complete ABI-4 record, from the completion frame a
/// launch staged (`None` reads the live frame).
///
/// `record_row` has already checked the physical `(frame, slot)` against the
/// package's real table shape. The device copy contains exactly that one row,
/// so the pure reader can use the equivalent one-row layout without ever
/// crossing into a neighbour. Fields 8..15 and the padded token vector are
/// checked by the same `Record::check` used by the serving fixtures.
pub(crate) fn read_completion_record_at(
    s: &Session,
    frame: Option<usize>,
    slot: i64,
) -> Result<ember_core::mtp::Record> {
    let (raw, one_row) = read_completion_row_at(s, frame, slot)?;
    Ok(ember_core::completion::read_record(&raw, &one_row, 0, 0)?)
}

/// As [`read_completion_record_at`], settling a pre-enqueued physical row
/// directly in its pinned arena when one was available.
pub(crate) fn read_completion_record_from(
    s: &Session,
    frame: usize,
    slot: i64,
    ahead: Option<(readback::Ahead, &mut Option<ember_cuda::Pinned>)>,
) -> Result<ember_core::mtp::Record> {
    let Some(ahead) = ahead else {
        return read_completion_record_at(s, Some(frame), slot);
    };
    let (layout, base) = completion_table_span(s)?;
    let offset = usize::try_from(slot)
        .ok()
        .and_then(|slot| layout.row_offset(frame, slot))
        .ok_or_else(|| {
            anyhow::anyhow!("completion table has no row for frame {frame} slot {slot}")
        })?;
    let one_row = RecordLayout::from_shape(&[layout.words() as u64]).ok_or_else(|| {
        anyhow::anyhow!("completion record row shape {} is invalid", layout.words())
    })?;
    s.readback().read_or_ahead_with(
        readback::Site::CompletionTable,
        Some(ahead),
        layout.row_bytes(),
        base + offset as u64,
        |raw| Ok(ember_core::completion::read_record(raw, &one_row, 0, 0)?),
    )
}

/// One sampling launch's publication: its token vector, the row's request
/// generation and its status.
///
/// The generation is the attribution witness. A row whose generation is not the
/// lane's belongs to a previous request in the same physical slot; committing
/// its tokens is the cross-assignment this reader exists to prevent. A
/// header-only package publishes field 4, exactly as `read_record_tokens` does.
/// A copy in which no frame holds this launch's row, or whose row does not
/// decode, is copied again ([`settle_step_row`]) before the staged frame's row
/// is returned.
pub(crate) fn read_record_publication_at(
    s: &Session,
    frame: usize,
    slot: i64,
    generation: i64,
    sequence: i64,
) -> Result<Option<(Vec<u32>, i64, i64, i64)>> {
    let layout = s.staging.record_layout.ok_or_else(|| {
        anyhow::anyhow!("completion_records has no declared [frames, lanes, words] shape")
    })?;
    let row = |candidate| read_completion_row_at(s, Some(candidate), slot);
    settle_step_row(|| {
        scan_record_publication(layout.frames(), frame, slot, generation, sequence, row)
    })
}

/// One copy of the row [`read_record_publication_at`] reads from `frames`
/// frames, and whether a frame held this launch's row. `row` copies one
/// frame's row of the slot.
fn scan_record_publication(
    frames: usize,
    frame: usize,
    _slot: i64,
    generation: i64,
    sequence: i64,
    row: impl Fn(usize) -> Result<(Vec<u8>, RecordLayout)>,
) -> Result<(Option<(Vec<u32>, i64, i64, i64)>, bool)> {
    // The staged frame is the first candidate, but the attribution witness is
    // the row's generation and sequence, not the frame number. A package whose
    // completion kernel ignores `frame_index`, or a read that straddles a frame
    // advance, must still find this request's row in the other frame rather
    // than fall back to whatever row the staged frame happens to hold.
    let order = std::iter::once(frame).chain((0..frames).filter(|candidate| *candidate != frame));
    let mut fallback = None;
    for candidate in order {
        let Ok((raw, one_row)) = row(candidate) else {
            continue;
        };
        let header = match ember_core::completion::read_header(&raw, &one_row, 0, 0) {
            Ok(header) => header,
            Err(_) => continue,
        };
        let publication = (
            row_publication_tokens(&raw, &one_row, &header)?,
            header.generation,
            header.status,
            header.sequence,
        );
        if header.generation == generation && (header.sequence == sequence || header.sequence == 0)
        {
            return Ok((Some(publication), true));
        }
        if candidate == frame {
            fallback = Some(publication);
        }
    }
    Ok((fallback, false))
}

/// A sampling prefill's publication for one request generation.
///
/// A prefill has exactly one sampling launch per request, so the generation is
/// the complete attribution witness; the sequence is still preferred (the
/// highest published one) because a package may clear the row in a later
/// non-sampling launch. A decode step must use
/// [`read_record_publication_at`] instead: it has many launches under the same
/// generation and needs the per-step sequence. A copy in which no frame holds
/// this generation's row, or whose row does not decode, is copied again
/// ([`settle_prefill_row`]) before the staged frame's row is returned.
pub(crate) fn read_prefill_publication_at(
    s: &Session,
    frame: usize,
    slot: i64,
    generation: i64,
) -> Result<Option<(Vec<u32>, i64, i64, i64)>> {
    let layout = s.staging.record_layout.ok_or_else(|| {
        anyhow::anyhow!("completion_records has no declared [frames, lanes, words] shape")
    })?;
    let row = |candidate| read_completion_row_at(s, Some(candidate), slot);
    let chosen =
        settle_prefill_row(|| scan_prefill_publication(layout.frames(), frame, generation, row))?;
    if let Some((sequence, tokens, status)) = chosen {
        return Ok(Some((tokens, generation, status, sequence)));
    }
    // No frame holds a row for this generation. Return the staged frame's row
    // (whatever generation it names) so the caller sees the mismatch and falls
    // back to the sampler's pending write or fails closed.
    let Ok((raw, one_row)) = read_completion_row_at(s, Some(frame), slot) else {
        return Ok(None);
    };
    let Ok(header) = ember_core::completion::read_header(&raw, &one_row, 0, 0) else {
        return Ok(None);
    };
    Ok(Some((
        row_publication_tokens(&raw, &one_row, &header)?,
        header.generation,
        header.status,
        header.sequence,
    )))
}

/// One copy of this generation's rows from `frames` frames: the
/// highest-sequence row that publishes tokens, else the highest-sequence empty
/// one, as `(sequence, tokens, status)`. `row` copies one frame's row of the
/// slot.
fn scan_prefill_publication(
    frames: usize,
    frame: usize,
    generation: i64,
    row: impl Fn(usize) -> Result<(Vec<u8>, RecordLayout)>,
) -> Result<Option<(i64, Vec<u32>, i64)>> {
    let mut published: Option<(i64, Vec<u32>, i64)> = None;
    let mut empty: Option<(i64, Vec<u32>, i64)> = None;
    for candidate in
        std::iter::once(frame).chain((0..frames).filter(|candidate| *candidate != frame))
    {
        let Ok((raw, one_row)) = row(candidate) else {
            continue;
        };
        let Ok(header) = ember_core::completion::read_header(&raw, &one_row, 0, 0) else {
            continue;
        };
        if header.generation != generation {
            continue;
        }
        let tokens = row_publication_tokens(&raw, &one_row, &header)?;
        let at = (header.sequence, tokens, header.status);
        if at.1.is_empty() {
            if empty.as_ref().is_none_or(|current| at.0 > current.0) {
                empty = Some(at);
            }
        } else if published.as_ref().is_none_or(|current| at.0 > current.0) {
            published = Some(at);
        }
    }
    Ok(published.or(empty))
}

/// The token vector one completion row publishes, for either record width.
fn row_publication_tokens(
    raw: &[u8],
    one_row: &RecordLayout,
    header: &ember_core::completion::RecordHeader,
) -> Result<Vec<u32>> {
    if one_row.words() <= RECORD_HEADER_WORDS {
        return Ok(if header.sampled >= 0 && header.error == 0 {
            vec![header.sampled as u32]
        } else {
            Vec::new()
        });
    }
    Ok(
        ember_core::completion::read_record_or_no_sample(raw, one_row, 0, 0)?
            .as_ref()
            .map(|record| record.vector().iter().map(|token| *token as u32).collect())
            .unwrap_or_default(),
    )
}

/// Read one completion row, mapping the fail-closed sampler sentinel to
/// `Ok(None)`.
///
/// The runtime stages `request_pending_token` with `-1` before every sampling
/// launch; a sampler that publishes nothing leaves it there and the completion
/// kernel copies it into the record. `None` means this launch published no
/// token, which is grammar completion, not token 0 and not a malformed row.
pub(crate) fn read_completion_record_or_no_sample(
    s: &Session,
    slot: i64,
) -> Result<Option<ember_core::mtp::Record>> {
    read_completion_record_or_no_sample_at(s, None, slot)
}

/// The same no-sample mapping, from the frame a launch staged.
pub(crate) fn read_completion_record_or_no_sample_at(
    s: &Session,
    frame: Option<usize>,
    slot: i64,
) -> Result<Option<ember_core::mtp::Record>> {
    let (raw, one_row) = read_completion_row_at(s, frame, slot)?;
    Ok(ember_core::completion::read_record_or_no_sample(
        &raw, &one_row, 0, 0,
    )?)
}

/// The bytes and one-row layout of `(frame, slot)`'s completion record. The
/// device copy contains exactly that row, so the pure reader never crosses into
/// a neighbour.
/// The same row bytes from an explicitly staged completion frame.
fn read_completion_row_at(
    s: &Session,
    frame: Option<usize>,
    slot: i64,
) -> Result<(Vec<u8>, RecordLayout)> {
    let (va, _row, layout) = record_row_va_at(s, frame, slot)?;
    require_completion_table_capacity(s, &layout)?;
    let mut raw = vec![0u8; layout.row_bytes()];
    s.readback()
        .read(readback::Site::CompletionRow, &mut raw, va)?;
    let one_row = RecordLayout::from_shape(&[layout.words() as u64]).ok_or_else(|| {
        anyhow::anyhow!("completion record row shape {} is invalid", layout.words())
    })?;
    Ok((raw, one_row))
}

/// Words in a completion row's header: generation, submission_sequence,
/// consumed_tokens, generated_tokens, token_id, status, error_code, reserved
/// (`helios/src/execution/transport.rs`, `CompletionRecord::fields`).
const RECORD_HEADER_WORDS: usize = 8;

/// Bytes `read_record_full` may read from the row that starts at byte `row`.
///
/// The header is eight int64, but a package declares how wide a row is: the
/// reference-packed archive declares `[2, lanes, 8]` (64 B, exactly the header) and
/// a package could declare fewer words still. Reading a fixed 64 B from the row
/// start therefore runs into the next row's header - or, on the last row of the
/// table, past the mapping. Clamp to the declared row width and to the end of the
/// table, the way the token-vector reader already clamps its own read.
fn record_header_bytes(row_words: usize, row: usize, table_bytes: usize) -> usize {
    RECORD_HEADER_WORDS
        .saturating_mul(8)
        .min(row_words.saturating_mul(8))
        .min(table_bytes.saturating_sub(row))
}

/// The eight header words of a completion row, zero for any the table does not
/// declare. A narrow row carries no status or error word, and reading the next
/// row's instead is how a finished request reports another lane's state.
#[cfg(test)]
fn record_header(w: &[i64]) -> (i64, i64, i64, i64, i64, i64, i64, i64) {
    let at = |i: usize| w.get(i).copied().unwrap_or(0);
    (at(0), at(1), at(2), at(3), at(4), at(5), at(6), at(7))
}

/// Device address a frame write must be staged to.
///
/// Two shapes reach here. A scheduler write names a manifest buffer, whose own
/// offset inside its allocation is part of the address - dropping it stages
/// every buffer at the allocation base, which silently zeroes the request (the
/// replay then reports a 0,0,0,0 completion record while still "succeeding").
/// A write with `alloc` set names the allocation directly, for the publisher's
/// boot-time cache patches, which land outside every scheduler buffer.
/// The address of a scheduler buffer on the device, from the plan.
pub(crate) fn buffer_va(s: &Session, name: &str) -> Option<u64> {
    s.staging.buffer_va(name)
}

/// Minimum total encoded module bytes before spawning a persistent multi-core
/// decode worker pool. Smaller packages stay sequential on a single reader to
/// avoid thread-spawn overhead.
const PARALLEL_MODULE_MIN_BYTES: u64 = 512 << 10;

/// Execute `decode` across a persistent bounded worker pool (up to `workers`
/// threads, each owning its own `S` initialized once via `init_worker`) while
/// concurrently feeding decoded outputs in exact `items` order to `on_item`.
///
/// At most `window` decoded items are buffered at once. Exact `items` order and
/// exact lowest-index error precedence are preserved, and any consumer or
/// worker error cancels higher-index work immediately without deadlocking.
pub(crate) fn pipeline_in_order_with_state<I, S, T, Init, Decode, Consume>(
    items: &[I],
    workers: usize,
    init_worker: Init,
    decode: Decode,
    mut on_item: Consume,
) -> Result<()>
where
    I: Sync,
    T: Send,
    Init: Fn() -> Result<S> + Sync,
    Decode: Fn(&mut S, &I) -> Result<T> + Sync,
    Consume: FnMut(usize, T) -> Result<()>,
{
    let n = items.len();
    if n == 0 {
        return Ok(());
    }
    let n_threads = workers.clamp(1, 16).min(n);
    if n_threads <= 1 {
        let mut state = init_worker()?;
        for (idx, item) in items.iter().enumerate() {
            let val = decode(&mut state, item)?;
            on_item(idx, val)?;
        }
        return Ok(());
    }

    let window = (n_threads * 2).clamp(4, 32).min(n);
    struct Ring<T> {
        slots: Vec<Option<Result<T>>>,
        head: usize,
        claimed: usize,
        lowest_err: usize,
        cancelled: bool,
        live_workers: usize,
        init_err: Option<anyhow::Error>,
    }
    let shared = std::sync::Mutex::new(Ring {
        slots: (0..window).map(|_| None).collect(),
        head: 0,
        claimed: 0,
        lowest_err: usize::MAX,
        cancelled: false,
        live_workers: n_threads,
        init_err: None,
    });
    let can_produce = std::sync::Condvar::new();
    let can_consume = std::sync::Condvar::new();

    struct WorkerExit<'a, T> {
        shared: &'a std::sync::Mutex<Ring<T>>,
        can_consume: &'a std::sync::Condvar,
    }
    impl<T> Drop for WorkerExit<'_, T> {
        fn drop(&mut self) {
            let mut st = self
                .shared
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            st.live_workers = st.live_workers.saturating_sub(1);
            if st.live_workers == 0 {
                self.can_consume.notify_all();
            }
        }
    }

    let consumer_res: Result<()> = std::thread::scope(|scope| {
        for _ in 0..n_threads {
            let shared_ref = &shared;
            let prod_cv = &can_produce;
            let cons_cv = &can_consume;
            let init_ref = &init_worker;
            let decode_ref = &decode;
            scope.spawn(move || {
                let _exit_guard = WorkerExit {
                    shared: shared_ref,
                    can_consume: cons_cv,
                };
                let mut worker_state = match init_ref() {
                    Ok(s) => s,
                    Err(e) => {
                        let mut st = shared_ref
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        if st.init_err.is_none() {
                            st.init_err = Some(e);
                        }
                        cons_cv.notify_all();
                        return;
                    }
                };
                loop {
                    let pos = {
                        let mut st = shared_ref
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        loop {
                            if st.cancelled || st.claimed >= n || st.claimed >= st.lowest_err {
                                return;
                            }
                            if st.claimed - st.head < window {
                                let p = st.claimed;
                                st.claimed += 1;
                                break p;
                            }
                            st = prod_cv
                                .wait(st)
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                        }
                    };
                    let res = decode_ref(&mut worker_state, &items[pos]);
                    let mut st = shared_ref
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    if res.is_err() && pos < st.lowest_err {
                        st.lowest_err = pos;
                        prod_cv.notify_all();
                    }
                    st.slots[pos % window] = Some(res);
                    if pos == st.head {
                        cons_cv.notify_one();
                    }
                }
            });
        }

        let mut outcome: Result<()> = Ok(());
        for pos in 0..n {
            let res = {
                let mut st = shared
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                loop {
                    if let Some(val) = st.slots[pos % window].take() {
                        st.head = pos + 1;
                        can_produce.notify_one();
                        break val;
                    }
                    if st.live_workers == 0 {
                        let err = st.init_err.take().unwrap_or_else(|| {
                            anyhow::anyhow!("module decode worker exited before item {pos}")
                        });
                        break Err(err);
                    }
                    st = can_consume
                        .wait(st)
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                }
            };
            let step = match res {
                Ok(val) => on_item(pos, val),
                Err(e) => Err(e),
            };
            if let Err(e) = step {
                let mut st = shared
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                st.cancelled = true;
                can_produce.notify_all();
                outcome = Err(e);
                break;
            }
        }
        outcome
    });
    consumer_res
}

/// Decode Payload-2 executable module resources across a persistent bounded
/// worker pool (one private `PayloadReader` per worker) while concurrently
/// feeding decoded modules in exact `items` order to `on_module` (e.g.
/// `cuda.load_module` + global uploads).
#[cfg(test)]
pub(crate) fn decode_p2_modules_pipelined<F>(
    p2: &std::sync::Arc<ember_core::payload2::Payload2>,
    items: &[(usize, u64, u64)],
    mut on_module: F,
) -> Result<()>
where
    F: FnMut(usize, Vec<u8>) -> Result<()>,
{
    module_load::decode_p2_modules_pipelined_shared(p2, items, 1, |idx, pt| {
        on_module(idx, pt.to_vec())
    })
}

/// Group consecutive ascending row ids (`rows[j] == start_row + count`) into
/// maximal runs `(start_row, start_index, count)` so batched PLE uploads issue
/// one device copy per contiguous range rather than one per row.
pub(crate) fn for_each_contiguous_row_run(
    rows: &[u64],
    mut f: impl FnMut(u64, usize, usize) -> Result<()>,
) -> Result<()> {
    let mut i = 0usize;
    while i < rows.len() {
        let start_row = rows[i];
        let mut count = 1usize;
        while i + count < rows.len() && start_row.checked_add(count as u64) == Some(rows[i + count])
        {
            count += 1;
        }
        f(start_row, i, count)?;
        i += count;
    }
    Ok(())
}

/// Serve the Engram rows the previous launch asked for, the way the publisher's host
/// reader does: the graph's producer publishes row ids into `ple_hashes`, the reader
/// fetches those rows from the package's two planes and writes each one into the row
/// cache at its own offset (`row * 1280` weights, `row * 160` scales - the geometry
/// docs/13 measured: 4,096 rows, 1,280 B + 160 B, and `ple_weights`/`ple_scales` are
/// exactly those two planes' capacities).
///
/// A replayed capture does not need this - the frame carries the rows the publisher's
/// reader produced - but a staged request does: without it the row cache holds whatever
/// the last process left there.
///
/// Returns how many rows were written; zero means the mailbox was empty (nothing asked).
pub(crate) fn serve_ple_rows(
    s: &mut Session,
    table: &mut ember_core::PleTable,
    width: usize,
) -> Result<usize> {
    let trace = crate::serve_log::trace_ple_enabled();
    let Some(hash_va) = buffer_va(s, "ple_hashes") else {
        if trace {
            serve_out!("[    OK    ] Ple.     no ple_hashes buffer in this plan");
        }
        return Ok(0);
    };
    let (Some(w_va), Some(s_va)) = (buffer_va(s, "ple_weights"), buffer_va(s, "ple_scales")) else {
        return Ok(0);
    };
    // The mailbox width is the table's own head count (16 for the Qwen
    // family this was measured on; the catalog family declares 24).
    let heads = table.heads().max(1);
    let need = width.max(1) * heads * 8;
    let mut stack_hb = [0u8; 2048];
    let mut heap_hb = Vec::new();
    let hb: &mut [u8] = if need <= stack_hb.len() {
        &mut stack_hb[..need]
    } else {
        heap_hb.resize(need, 0);
        &mut heap_hb
    };
    if trace {
        serve_err!(
            "[trace] ple: reading mailbox at {hash_va:#x} ({} B)",
            hb.len()
        );
    }
    s.readback().read(readback::Site::PleHashes, hb, hash_va)?;
    if trace {
        serve_err!("[trace] ple: mailbox read");
    }
    let ids: Vec<u64> = hb
        .chunks_exact(8)
        .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
        .filter(|&v| v != 0)
        .collect();
    if ids.is_empty() {
        if trace {
            serve_out!("[    OK    ] Ple.     mailbox empty (nothing asked)");
        }
        return Ok(0);
    }
    let (wb, sb) = table.row_geometry();
    let wb_usize = usize::try_from(wb)
        .map_err(|_| anyhow::anyhow!("PLE weight row width exceeds host address space"))?;
    let sb_usize = usize::try_from(sb)
        .map_err(|_| anyhow::anyhow!("PLE scale row width exceeds host address space"))?;
    let rows = table.rows_for_keys(&ids);
    let (w, sc) = table.fetch_rows(&mut s.pkg, std::slice::from_ref(&rows))?;
    for_each_contiguous_row_run(&rows, |start_row, start_idx, count| {
        let w_start = start_idx * wb_usize;
        let w_end = w_start + count * wb_usize;
        let s_start = start_idx * sb_usize;
        let s_end = s_start + count * sb_usize;
        s.cuda
            .copy_htod(w_va + start_row * wb, &w[w_start..w_end])?;
        s.cuda
            .copy_htod(s_va + start_row * sb, &sc[s_start..s_end])?;
        Ok(())
    })?;
    Ok(rows.len())
}

/// One request's locked host staging for the speculative round's copies.
///
/// `cuMemcpyHtoDAsync` from pageable memory is staged by the driver and does
/// not overlap with CPU work; from locked memory it does. The round copies
/// every changed frame write and every staged Engram row into this arena
/// before enqueueing, so the whole round's HtoD traffic is one batch of real
/// asynchronous copies behind the launch. The arena is reset only after that
/// launch's stream sync, when no copy still reads the previous round's bytes.
pub(crate) struct RoundUploadArena {
    pinned: ember_cuda::Pinned,
    used: usize,
}

impl RoundUploadArena {
    /// Lock `capacity` bytes. A request that cannot lock falls back to the
    /// pageable copies; it never refuses to serve.
    pub(crate) fn new(capacity: usize) -> Result<Self> {
        Ok(Self {
            pinned: ember_cuda::Pinned::new(capacity)?,
            used: 0,
        })
    }

    /// Reset for a round that stages `bytes` total. Grows the allocation when
    /// the previous capacity is too small; this happens before the round has
    /// enqueued anything, so replacing the buffer cannot free memory a copy
    /// still reads.
    pub(crate) fn begin_round(&mut self, bytes: usize) -> Result<()> {
        if bytes > self.pinned.len() {
            let capacity = bytes
                .checked_next_power_of_two()
                .unwrap_or(bytes)
                .max(1 << 16);
            self.pinned = ember_cuda::Pinned::new(capacity)?;
        }
        self.used = 0;
        Ok(())
    }

    /// Copy one write into the arena and return its offset. The bytes stay
    /// locked until the next `begin_round`.
    pub(crate) fn put(&mut self, bytes: &[u8]) -> Result<usize> {
        let end = self
            .used
            .checked_add(bytes.len())
            .ok_or_else(|| anyhow::anyhow!("round upload arena offset overflows usize"))?;
        if end > self.pinned.len() {
            anyhow::bail!(
                "round upload arena is {} B but this round was not reserved for {end} B",
                self.pinned.len()
            );
        }
        let start = self.used;
        self.pinned.as_mut_slice()[start..end].copy_from_slice(bytes);
        self.used = end;
        Ok(start)
    }

    /// Reserve `len` bytes in the arena and populate them in place via `fill`,
    /// avoiding an intermediate heap allocation (e.g. page-table rows).
    pub(crate) fn put_with(&mut self, len: usize, fill: impl FnOnce(&mut [u8])) -> Result<usize> {
        let end = self
            .used
            .checked_add(len)
            .ok_or_else(|| anyhow::anyhow!("round upload arena offset overflows usize"))?;
        if end > self.pinned.len() {
            anyhow::bail!(
                "round upload arena is {} B but this round was not reserved for {end} B",
                self.pinned.len()
            );
        }
        let start = self.used;
        fill(&mut self.pinned.as_mut_slice()[start..end]);
        self.used = end;
        Ok(start)
    }

    /// Fill `len` bytes in the arena with `value` directly (avoiding an
    /// intermediate host buffer for zero-fill or all-ones grammar rows).
    pub(crate) fn put_filled(&mut self, len: usize, value: u8) -> Result<usize> {
        let end = self
            .used
            .checked_add(len)
            .ok_or_else(|| anyhow::anyhow!("round upload arena offset overflows usize"))?;
        if end > self.pinned.len() {
            anyhow::bail!(
                "round upload arena is {} B but this round was not reserved for {end} B",
                self.pinned.len()
            );
        }
        let start = self.used;
        self.pinned.as_mut_slice()[start..end].fill(value);
        self.used = end;
        Ok(start)
    }

    /// Write little-endian `u32` words directly into the arena without an
    /// intermediate byte `Vec`.
    pub(crate) fn put_u32_le(&mut self, words: &[u32]) -> Result<usize> {
        let byte_len = words
            .len()
            .checked_mul(4)
            .ok_or_else(|| anyhow::anyhow!("round upload arena word length overflows usize"))?;
        let end = self
            .used
            .checked_add(byte_len)
            .ok_or_else(|| anyhow::anyhow!("round upload arena offset overflows usize"))?;
        if end > self.pinned.len() {
            anyhow::bail!(
                "round upload arena is {} B but this round was not reserved for {end} B",
                self.pinned.len()
            );
        }
        let start = self.used;
        let dst = &mut self.pinned.as_mut_slice()[start..end];
        for (chunk, &word) in dst.chunks_exact_mut(4).zip(words) {
            chunk.copy_from_slice(&word.to_le_bytes());
        }
        self.used = end;
        Ok(start)
    }

    /// All bytes staged for the current round, indexed by offsets from `put`.
    pub(crate) fn staged_bytes(&self) -> &[u8] {
        &self.pinned.as_slice()[..self.used]
    }

    /// The locked bytes at `offset..offset+len`.
    pub(crate) fn get(&self, offset: usize, len: usize) -> &[u8] {
        &self.pinned.as_slice()[offset..offset + len]
    }
}

#[derive(Debug, Default, Clone, Copy)]
struct FnvBuildHasher;

struct FnvHasher(u64);

impl std::hash::BuildHasher for FnvBuildHasher {
    type Hasher = FnvHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        FnvHasher(0)
    }
}

impl std::hash::Hasher for FnvHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, mut bytes: &[u8]) {
        const K: u64 = 0x517c_c1b7_2722_0a95;
        let mut h = self.0;
        while bytes.len() >= 8 {
            let word = u64::from_ne_bytes(bytes[..8].try_into().expect("eight bytes"));
            h = (h.rotate_left(5) ^ word).wrapping_mul(K);
            bytes = &bytes[8..];
        }
        if bytes.len() >= 4 {
            let word = u64::from(u32::from_ne_bytes(
                bytes[..4].try_into().expect("four bytes"),
            ));
            h = (h.rotate_left(5) ^ word).wrapping_mul(K);
            bytes = &bytes[4..];
        }
        if bytes.len() >= 2 {
            let word = u64::from(u16::from_ne_bytes(
                bytes[..2].try_into().expect("two bytes"),
            ));
            h = (h.rotate_left(5) ^ word).wrapping_mul(K);
            bytes = &bytes[2..];
        }
        if let Some(&b) = bytes.first() {
            h = (h.rotate_left(5) ^ u64::from(b)).wrapping_mul(K);
        }
        self.0 = h;
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.0 = (self.0.rotate_left(5) ^ u64::from(i)).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

type FnvMap<K, V> = std::collections::HashMap<K, V, FnvBuildHasher>;

struct IndexedSchedulerBuffer {
    base_va: std::result::Result<u64, String>,
    capacity: Option<u64>,
}

struct IndexedPlanBuffer {
    base_va: Option<std::result::Result<u64, String>>,
    capacity: u64,
    shape: Vec<u64>,
}

/// Pre-indexed O(1) lookup table for a session's immutable `LoadPlan` and
/// `Directory`.
///
/// Replaces the 3× per-`FrameWrite` linear scans over `dir.scheduler.buffers`,
/// `plan.buffers`, and `plan.allocations` in [`staging_va`] and the repeated
/// per-step completion/feedback/pending span lookups with single hash-map or
/// cached-field reads while preserving exact error messages and first-match
/// semantics.
#[derive(Clone, Copy)]
struct CachedFeedbackBuffer {
    base_va: u64,
    frames: usize,
    capacity: usize,
    frame_bytes: usize,
    mapped_host: bool,
}

impl CachedFeedbackBuffer {
    #[inline]
    fn frame_span(self, frame: usize) -> (usize, u64, usize, bool) {
        let clamped = frame.min(self.frames - 1);
        (
            self.capacity,
            self.base_va + (clamped * self.frame_bytes) as u64,
            self.frame_bytes,
            self.mapped_host,
        )
    }
}

pub(crate) struct StagingIndex {
    allocs: FnvMap<String, (u64, u64)>,
    scheduler_buffers: FnvMap<String, IndexedSchedulerBuffer>,
    plan_buffers: FnvMap<String, IndexedPlanBuffer>,
    pub(crate) record_layout: Option<RecordLayout>,
    pub(crate) completion_table: Option<(RecordLayout, u64)>,
    pub(crate) completion_table_mapped_host: bool,
    pub(crate) pending_page: Option<(u64, usize)>,
    pub(crate) pending_page_mapped_host: bool,
    /// The signed draft plane, only if the whole plane is in one mapped host
    /// allocation of this session. The split midpoint checks rows against
    /// this interval instead of walking every allocation for every lane.
    packed_grammar_drafts: Option<std::ops::Range<u64>>,
    pub(crate) sa_extension: Option<sa_extension::SaExtensionBuffers>,
    proposal_confidence: Option<CachedFeedbackBuffer>,
    speculative_survival: Option<CachedFeedbackBuffer>,
    pub(crate) frame_index_va: Option<u64>,
    pub(crate) grammar_mask: Option<(u64, usize, u64)>,
}

impl StagingIndex {
    pub(crate) fn new(plan: &ember_core::LoadPlan, dir: &ember_core::Directory) -> Self {
        let mut allocs: FnvMap<String, (u64, u64)> =
            std::collections::HashMap::with_capacity_and_hasher(
                plan.allocations.len(),
                FnvBuildHasher,
            );
        for a in &plan.allocations {
            allocs.entry(a.name.clone()).or_insert((a.va, a.size));
        }

        let mut plan_buffers: FnvMap<String, IndexedPlanBuffer> =
            std::collections::HashMap::with_capacity_and_hasher(plan.buffers.len(), FnvBuildHasher);
        for b in &plan.buffers {
            plan_buffers.entry(b.name.clone()).or_insert_with(|| {
                let base_va = match (b.device.as_deref(), b.offset) {
                    (Some(dev), Some(off)) => Some(match allocs.get(dev) {
                        Some(&(va, _)) => Ok(va + off),
                        None => Err(dev.to_string()),
                    }),
                    _ => None,
                };
                IndexedPlanBuffer {
                    base_va,
                    capacity: b.capacity,
                    shape: b.shape.clone(),
                }
            });
        }

        let mut scheduler_buffers: FnvMap<String, IndexedSchedulerBuffer> =
            std::collections::HashMap::with_capacity_and_hasher(
                dir.scheduler.as_ref().map_or(0, |s| s.buffers.len()),
                FnvBuildHasher,
            );
        if let Some(sched) = dir.scheduler.as_ref() {
            let mut seen: std::collections::HashSet<&str, FnvBuildHasher> =
                std::collections::HashSet::with_capacity_and_hasher(
                    sched.buffers.len(),
                    FnvBuildHasher,
                );
            for b in &sched.buffers {
                // `RequestFrame::address_ref` returns the FIRST matching name
                // in `sched.buffers`, returning `None` if that first match is
                // not `Backing::Device`.
                if !seen.insert(b.name.as_str()) {
                    continue;
                }
                if let ember_core::manifest::Backing::Device { device, offset } = &b.backing {
                    let base_va = match allocs.get(device.as_str()) {
                        Some(&(va, _)) => Ok(va + *offset),
                        None => Err(device.clone()),
                    };
                    let capacity = plan_buffers.get(b.name.as_str()).map(|pb| pb.capacity);
                    scheduler_buffers
                        .insert(b.name.clone(), IndexedSchedulerBuffer { base_va, capacity });
                }
            }
        }

        let record_layout = plan_buffers
            .get("completion_records")
            .and_then(|b| RecordLayout::from_shape(&b.shape));
        let completion_table = record_layout.and_then(|layout| {
            let entry = scheduler_buffers.get("completion_records")?;
            let va = entry.base_va.as_ref().ok().copied()?;
            let declared = plan_buffers
                .get("completion_records")
                .map_or(0, |b| b.capacity);
            check_completion_table_capacity(declared, &layout).ok()?;
            Some((layout, va))
        });
        let pending_page = plan_buffers.get("request_pending_token").and_then(|b| {
            let slots = usize::try_from(b.shape.first().copied().unwrap_or(0)).ok()?;
            let bytes = slots.checked_mul(8).filter(|bytes| *bytes > 0)?;
            let va = scheduler_buffers
                .get("request_pending_token")
                .and_then(|entry| entry.base_va.as_ref().ok().copied())?;
            Some((va, bytes))
        });
        let frame_index_va = plan_buffers
            .get("frame_index")
            .and_then(|b| b.base_va.as_ref()?.as_ref().ok().copied());
        let grammar_mask = plan
            .buffers
            .iter()
            .find(|b| b.name == "sampling_grammar_mask")
            .and_then(|buffer| {
                let (device, offset) = (buffer.device.as_deref()?, buffer.offset?);
                let &(alloc_va, _) = allocs.get(device)?;
                let width = ember_core::plan::dtype_width(&buffer.dtype);
                if !matches!(width, 1 | 4 | 8) {
                    return None;
                }
                let row = buffer
                    .shape
                    .get(1..)
                    .map_or(1, |s| s.iter().product::<u64>())
                    .max(1);
                let row_bytes_u64 = row.checked_mul(width)?;
                let row_bytes = usize::try_from(row_bytes_u64).ok()?;
                if row_bytes == 0 || row_bytes_u64 > buffer.capacity {
                    return None;
                }
                Some((
                    alloc_va + offset,
                    row_bytes,
                    plan.concurrency
                        .min(ember_core::stage_contract::SlotMask::CAPACITY as u64),
                ))
            });

        let completion_table_mapped_host = completion_table
            .is_some_and(|(layout, va)| plan.is_mapped_host_range(va, layout.table_bytes() as u64));
        let pending_page_mapped_host =
            pending_page.is_some_and(|(va, bytes)| plan.is_mapped_host_range(va, bytes as u64));
        let packed_grammar_drafts = scheduler_buffers
            .get("packed_grammar_drafts")
            .and_then(|b| {
                let base = *b.base_va.as_ref().ok()?;
                // LoadPlan::build_with copies this capacity from the scheduler
                // binding; it bounds the draft buffer, not its backing allocation.
                let len = b.capacity?;
                let end = base.checked_add(len)?;
                (len != 0 && plan.is_mapped_host_range(base, len)).then_some(base..end)
            });
        let cache_feedback = |name: &str| -> Option<CachedFeedbackBuffer> {
            let buffer = plan_buffers.get(name)?;
            if buffer.shape.len() != 3 {
                return None;
            }
            let frames = usize::try_from(buffer.shape[0]).ok()?.max(1);
            let lanes = usize::try_from(buffer.shape[1]).ok()?;
            let capacity = usize::try_from(buffer.shape[2]).ok()?;
            if lanes == 0 || capacity == 0 {
                return None;
            }
            let row_words = lanes.checked_mul(capacity)?;
            let frame_bytes = row_words.checked_mul(4)?;
            let table_bytes = frames.checked_mul(frame_bytes)?;
            if buffer.capacity < table_bytes as u64 {
                return None;
            }
            let base_va = buffer.base_va.as_ref()?.as_ref().ok().copied()?;
            let mapped_host = plan.is_mapped_host_range(base_va, table_bytes as u64);
            Some(CachedFeedbackBuffer {
                base_va,
                frames,
                capacity,
                frame_bytes,
                mapped_host,
            })
        };
        let proposal_confidence = cache_feedback("proposal_confidence");
        let speculative_survival = cache_feedback("completion_speculative_survival");
        let sa_extension = sa_extension::index_sa_extension_buffers(
            plan,
            dir,
            packed_grammar_drafts.as_ref(),
            |name| {
                scheduler_buffers
                    .get(name)
                    .and_then(|entry| entry.base_va.as_ref().ok().copied())
            },
        );

        Self {
            allocs,
            scheduler_buffers,
            plan_buffers,
            record_layout,
            completion_table,
            completion_table_mapped_host,
            pending_page,
            pending_page_mapped_host,
            packed_grammar_drafts,
            sa_extension,
            proposal_confidence,
            speculative_survival,
            frame_index_va,
            grammar_mask,
        }
    }

    #[inline]
    pub(crate) fn covers_packed_drafts(&self, va: u64, len: u64) -> bool {
        self.packed_grammar_drafts.as_ref().is_some_and(|plane| {
            va >= plane.start && va.checked_add(len).is_some_and(|end| end <= plane.end)
        })
    }

    #[inline]
    pub(crate) fn buffer_va(&self, name: &str) -> Option<u64> {
        self.scheduler_buffers
            .get(name)
            .and_then(|entry| entry.base_va.as_ref().ok().copied())
    }

    #[inline]
    pub(crate) fn scheduler_va(&self, name: &str) -> Result<u64> {
        let entry = self
            .scheduler_buffers
            .get(name)
            .ok_or_else(|| anyhow::anyhow!("{name} has no device backing"))?;
        match &entry.base_va {
            Ok(va) => Ok(*va),
            Err(dev) => Err(anyhow::anyhow!("unknown allocation {dev}")),
        }
    }

    #[inline]
    pub(crate) fn allocation_va(&self, name: &str) -> Option<u64> {
        self.allocs.get(name).map(|&(va, _)| va)
    }

    #[inline]
    pub(crate) fn plan_buffer_capacity(&self, name: &str) -> u64 {
        self.plan_buffers.get(name).map_or(0, |b| b.capacity)
    }

    /// Resolve a scheduler buffer's device VA at `[offset, offset + len)`
    /// without constructing a temporary `FrameWrite`.
    #[inline]
    pub(crate) fn scheduler_staging_va(
        &self,
        buffer: &str,
        offset: u64,
        len: usize,
    ) -> Result<u64> {
        let Some(entry) = self.scheduler_buffers.get(buffer) else {
            bail!("{buffer} has no device backing");
        };
        if let Some(capacity) = entry.capacity {
            let end = offset
                .checked_add(len as u64)
                .ok_or_else(|| anyhow::anyhow!("{buffer} staging offset overflows"))?;
            if end > capacity {
                bail!("{buffer} staging write [{offset}, {end}) exceeds its {capacity} B capacity");
            }
        }
        match &entry.base_va {
            Ok(base_va) => Ok(*base_va + offset),
            Err(dev) => bail!("unknown allocation {dev}"),
        }
    }

    #[inline]
    pub(crate) fn staging_va(&self, w: &ember_core::FrameWrite) -> Result<u64> {
        self.staging_va_parts(w.alloc.as_deref(), &w.buffer, w.offset, w.len, w.addr)
    }

    #[inline]
    pub(crate) fn staging_va_parts(
        &self,
        alloc: Option<&str>,
        buffer: &str,
        offset: u64,
        len: usize,
        addr: u64,
    ) -> Result<u64> {
        match alloc {
            Some(name) => {
                let &(va, size) = self
                    .allocs
                    .get(name)
                    .ok_or_else(|| anyhow::anyhow!("unknown allocation {name}"))?;
                if size != 0 {
                    let end = offset
                        .checked_add(len as u64)
                        .ok_or_else(|| anyhow::anyhow!("{name} staging offset overflows"))?;
                    if end > size {
                        bail!("allocation {name} staging write [{offset}, {end}) exceeds its {size} B size");
                    }
                }
                Ok(va + offset)
            }
            None => {
                let Some(entry) = self.scheduler_buffers.get(buffer) else {
                    if addr != 0 {
                        return Ok(addr);
                    }
                    bail!("{buffer} has no device backing");
                };
                if let Some(capacity) = entry.capacity {
                    let end = offset
                        .checked_add(len as u64)
                        .ok_or_else(|| anyhow::anyhow!("{buffer} staging offset overflows"))?;
                    if end > capacity {
                        bail!("{buffer} staging write [{offset}, {end}) exceeds its {capacity} B capacity");
                    }
                }
                match &entry.base_va {
                    Ok(base_va) => Ok(*base_va + offset),
                    Err(dev) => bail!("unknown allocation {dev}"),
                }
            }
        }
    }

    pub(crate) fn feedback_frame_span_cached(
        &self,
        name: &str,
        frame: usize,
    ) -> Result<Option<(usize, u64, usize, Option<bool>)>> {
        if name == "proposal_confidence" {
            if let Some(cached) = self.proposal_confidence {
                let (cap, va, len, mapped) = cached.frame_span(frame);
                return Ok(Some((cap, va, len, Some(mapped))));
            }
        } else if name == "completion_speculative_survival" {
            if let Some(cached) = self.speculative_survival {
                let (cap, va, len, mapped) = cached.frame_span(frame);
                return Ok(Some((cap, va, len, Some(mapped))));
            }
        }
        Ok(self
            .feedback_frame_span_uncached(name, frame)?
            .map(|(cap, va, len)| (cap, va, len, None)))
    }

    #[cfg(test)]
    pub(crate) fn feedback_frame_span(
        &self,
        name: &str,
        frame: usize,
    ) -> Result<Option<(usize, u64, usize)>> {
        Ok(self
            .feedback_frame_span_cached(name, frame)?
            .map(|(cap, va, len, _)| (cap, va, len)))
    }

    fn feedback_frame_span_uncached(
        &self,
        name: &str,
        frame: usize,
    ) -> Result<Option<(usize, u64, usize)>> {
        let Some(buffer) = self.plan_buffers.get(name) else {
            return Ok(None);
        };
        if buffer.shape.len() != 3 {
            anyhow::bail!(
                "{name} has shape {:?}, not [frames, slots, depth]",
                buffer.shape
            );
        }
        let frames = usize::try_from(buffer.shape[0]).unwrap_or(0).max(1);
        let lanes = usize::try_from(buffer.shape[1]).unwrap_or(0);
        let capacity = usize::try_from(buffer.shape[2]).unwrap_or(0);
        if lanes == 0 || capacity == 0 {
            anyhow::bail!(
                "{name} has an empty slot or depth extent: {:?}",
                buffer.shape
            );
        }
        let row_words = lanes
            .checked_mul(capacity)
            .ok_or_else(|| anyhow::anyhow!("{name} frame size overflows"))?;
        let table_bytes = frames
            .checked_mul(row_words)
            .and_then(|words| words.checked_mul(4))
            .ok_or_else(|| anyhow::anyhow!("{name} table size overflows"))?;
        if buffer.capacity < table_bytes as u64 {
            anyhow::bail!(
                "{name} declares {} B but its [2, {lanes}, {capacity}] frames need {table_bytes} B",
                buffer.capacity
            );
        }
        let (_, at) = feedback_frame_byte_offset(frames, lanes, capacity, frame)
            .with_context(|| format!("{name} frame"))?;
        let base_va = match buffer.base_va.as_ref() {
            Some(Ok(va)) => *va,
            Some(Err(dev)) => anyhow::bail!("unknown allocation {dev}"),
            None => anyhow::bail!("{name} has no device backing"),
        };
        Ok(Some((capacity, base_va + at as u64, row_words * 4)))
    }
}

pub(crate) fn staging_va(
    w: &ember_core::FrameWrite,
    plan: &ember_core::LoadPlan,
    dir: &ember_core::Directory,
) -> Result<u64> {
    match &w.alloc {
        Some(name) => {
            let a = plan
                .allocations
                .iter()
                .find(|a| &a.name == name)
                .ok_or_else(|| anyhow::anyhow!("unknown allocation {name}"))?;
            if a.size != 0 {
                let end = w
                    .offset
                    .checked_add(w.len as u64)
                    .ok_or_else(|| anyhow::anyhow!("{name} staging offset overflows"))?;
                if end > a.size {
                    bail!(
                        "allocation {name} staging write [{}, {end}) exceeds its {} B size",
                        w.offset,
                        a.size
                    );
                }
            }
            Ok(a.va + w.offset)
        }
        None => {
            let Some((dev, off)) = ember_core::RequestFrame::address_ref(dir, &w.buffer) else {
                // Not a scheduler buffer (the vision tensors are plan buffers):
                // trust the address the frame builder resolved.
                if w.addr != 0 {
                    return Ok(w.addr);
                }
                bail!("{} has no device backing", w.buffer);
            };
            // The plan's declared capacity is the write's ceiling. A manual
            // row write (the grammar mask is one) computes its offset from a
            // slot/lane index; a slot past the row count must stop here, not
            // write into the next buffer.
            if let Some(buffer) = plan.buffers.iter().find(|b| b.name == w.buffer) {
                let end = w
                    .offset
                    .checked_add(w.len as u64)
                    .ok_or_else(|| anyhow::anyhow!("{} staging offset overflows", w.buffer))?;
                if end > buffer.capacity {
                    bail!(
                        "{} staging write [{}, {end}) exceeds its {} B capacity",
                        w.buffer,
                        w.offset,
                        buffer.capacity
                    );
                }
            }
            let a = plan
                .allocations
                .iter()
                .find(|a| a.name == dev)
                .ok_or_else(|| anyhow::anyhow!("unknown allocation {dev}"))?;
            Ok(a.va + off + w.offset)
        }
    }
}

pub(crate) fn ldump_line(n: usize, va: u64, bytes: &[u8]) -> String {
    let hex: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
    format!("LDump[{n}] addr={va:#x} len={} data={hex}", bytes.len())
}

/// The state slot the first request left at `consumed` tokens: a frame stages
/// one snapshot per prefill chunk, each with `state_destination_slots` and the
/// `state_expected_consumed` it establishes.
pub(crate) fn cached_slot(fr: &ember_core::Frame, consumed: usize) -> Option<i64> {
    for launch in 0..fr.launches {
        let block = fr.block(launch);
        let expected = block
            .iter()
            .find(|w| w.buffer == "state_expected_consumed")
            .and_then(|w| w.int64s())
            .map(|v| v[0]);
        if expected == Some(consumed as i64) {
            if let Some(dest) = block
                .iter()
                .find(|w| w.buffer == "state_destination_slots")
                .and_then(|w| w.int64s())
            {
                return Some(dest[0]);
            }
        }
    }
    None
}

/// Parse `0xVA:len,0xVA:len,...` into a window list.
pub(crate) fn parse_windows(spec: &str) -> Result<Vec<(u64, usize)>> {
    spec.split(',')
        .filter(|s| !s.trim().is_empty())
        .map(parse_window)
        .collect()
}

/// The token the runtime last sampled, or -1 when the package publishes none
/// through this row.
///
/// `request_pending_token` is the reference package's row and a *legacy* one: a
/// packager can declare it without making it a host-frame row (nothing stages it,
/// so a replay reads whatever sits beside it), and the row is one int64 in a
/// sixteen-slot package, so a sample into slot 1 would write past it. flarepack
/// is dropping it for exactly those reasons, which is why a missing row must not
/// fail a run: the completion record's token vector is the runtime's real
/// publication, and it is what a decode step should consume.
///
/// The array is one int64 *per physical slot* (`pkg31` declares `[16]`), so a batch
/// lane must read its own row: the base row is lane 0's, and a decode that consumes it
/// answers lane 0's token on every lane. `slot` is the row; an out-of-range slot reads
/// nothing rather than a neighbouring request's value.
pub(crate) fn read_pending(s: &Session, slot: i64) -> i64 {
    let mut raw = [0u8; 8];
    match pending_word_address(s, slot) {
        Some(at)
            if s.readback()
                .read(readback::Site::PendingWord, &mut raw, at)
                .is_ok() =>
        {
            i64::from_le_bytes(raw)
        }
        _ => -1,
    }
}

/// Device address of one slot's `request_pending_token` word, or `None` when
/// the package has no such row ([`read_pending`] then answers `-1`).
pub(crate) fn pending_word_address(s: &Session, slot: i64) -> Option<u64> {
    let (va, bytes) = s.staging.pending_page?;
    let off = u64::try_from(slot).ok()?.checked_mul(8)?;
    (off < bytes as u64).then_some(va + off)
}

/// Byte offset of one slot's word in a per-slot int64 array, or `None` when the slot is
/// outside the capacity the package declares. The array is `[slots]`, so the stride is
/// the element, and a slot the package does not have must read nothing - not row 0,
/// which belongs to a different request.
#[cfg(test)]
pub(crate) fn pending_row_offset(shape: &[u64], slot: i64) -> Option<u64> {
    let slots = shape.first().copied().unwrap_or(0);
    if slots == 0 || slot < 0 {
        return None;
    }
    let slot = slot as u64;
    if slot >= slots {
        return None;
    }
    Some(slot * 8)
}

/// Cached process-wide check for `EMBER_TRACE_TOKENS`, avoiding a per-step
/// `getenv` probe and UTF-8 allocation on the decode readback hot path.
#[inline]
pub(crate) fn trace_tokens_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("EMBER_TRACE_TOKENS").is_some())
}

/// Tokens this launch emitted, from the ABI3 record's vector: field 8 is the
/// emitted count and fields 16.. hold the ids, unused entries being -1
/// (`helios/manifest.md`). A speculative launch can publish several tokens; a
/// prefill or snapshot publishes at most one, which the scalar field already
/// carries.
pub(crate) fn read_record_tokens(s: &Session, slot: i64) -> Result<Vec<u32>> {
    // The record's width is the package's: a reference-packed package declares
    // `completion_records` as `[2, lanes, 8]` - the header only - while a flarepack
    // walk declares 24 words and an ABI-6 package declares `16 + T` for its own
    // `completion_token_capacity`, both appending a token vector. Reading the vector
    // fields out of a narrower record reads the next lane's header, so the answer
    // comes back empty with no error at all.
    let record_words = s
        .staging
        .record_layout
        .map(|layout| layout.words())
        .unwrap_or(24);
    if record_words <= 8 {
        // Header-only packages publish through field 4. Keep the legacy error
        // rule, but obtain the words through the checked header reader.
        let w = read_record_full(s, slot)?;
        return Ok(if w.4 >= 0 && w.6 == 0 {
            vec![w.4 as u32]
        } else {
            Vec::new()
        });
    }
    let Some(record) = read_completion_record_or_no_sample(s, slot)? else {
        if trace_tokens_enabled() {
            serve_err!(
                "[tok] slot={slot} record_words={record_words} no publication: the sampler \
                 fail-closed sentinel is still in the pending page"
            );
        }
        return Ok(Vec::new());
    };
    if trace_tokens_enabled() {
        serve_err!(
            "[tok] slot={slot} record_words={record_words} gen={} seq={} consumed={} generated={} token={} status={} err={} emitted={} offered={} accepted={} cursor={} width={} vector={:?}",
            record.generation, record.sequence, record.consumed, record.generated,
            record.sampled, record.status, record.error, record.emitted, record.offered,
            record.accepted, record.draft_cursor, record.width, record.vector()
        );
    }
    Ok(record.vector().iter().map(|t| *t as u32).collect())
}

/// One slot's dense decode readback: the tokens the launch published, the
/// record's status word and the slot's `request_pending_token` value.
#[derive(Clone, Debug, Default)]
pub(crate) struct BulkRow {
    /// The tokens the row published (empty for a no-publication row).
    pub tokens: Vec<u32>,
    /// The completion status word (1 running, 2 terminal, 3 refused).
    pub status: i64,
    /// The slot's `request_pending_token` value, the legacy fallback.
    pub pending: i64,
    /// The request generation the row was written for. A lane may only commit a
    /// row whose generation is its own: the same physical slot answers a
    /// different request after a reuse.
    pub generation: i64,
    /// The per-step `submission_sequence` the row was written with. A lane may
    /// only commit the row this launch wrote.
    pub sequence: i64,
}

/// Read a dense wave's completion rows and pending page with one device copy
/// each, indexed by **physical slot**.
///
/// A lane with neither a logprob nor a grammar request consumes only the token
/// vector, the status word and the pending fallback. Reading each of those per
/// lane costs two or three device-to-host copies per lane; copying the whole
/// completion table and the whole `request_pending_token` page once and parsing
/// the requested rows on the host costs one of each.
///
/// The returned vector is indexed by physical slot, so a sub-wave's slots 8,9
/// or a hole's 0,2 address their own rows - never the compact rows of this
/// launch. A slot the package does not declare, and every hole the wave did not
/// request, stays at the fail-closed default `(no tokens, status 1, pending -1)`.
///
/// Token and status parsing mirror the per-lane readers exactly
/// (`read_record_tokens` and the status word of `read_record_full`): a row that
/// fails its header check degrades to no token and status 1, a header-only row
/// publishes field 4 unless its error word is set, and a fail-closed sampler
/// sentinel in an ABI3 row publishes nothing. A copy that leaves a requested
/// row unattributed is copied again, table and page together
/// ([`settle_read`]), before that row falls back to the page.
pub(crate) fn read_bulk_records(
    s: &Session,
    frame: Option<usize>,
    slots: &[i64],
    expected: &[(i64, i64)],
) -> Result<Vec<BulkRow>> {
    let copy = || -> Result<_> {
        let (layout, staged, raw) = read_completion_table_at(s, frame)?;
        Ok((layout, staged, raw, read_pending_page(s)))
    };
    let unattributed = |(layout, _, raw, _): &(RecordLayout, usize, Vec<u8>, Vec<i64>)| {
        slots
            .iter()
            .zip(expected)
            .filter(|(slot, (generation, sequence))| {
                usize::try_from(**slot).is_ok_and(|at| {
                    at < layout.lanes() && !slot_attributed(raw, layout, at, *generation, *sequence)
                })
            })
            .count()
    };
    let (layout, staged, raw, pending) = settle_read("bulk", copy()?, unattributed, copy)?;
    let mut rows: Vec<BulkRow> = vec![BulkRow::default(); layout.lanes()];
    for row in &mut rows {
        row.status = 1;
        row.pending = -1;
    }
    for (&slot, &(generation, sequence)) in slots.iter().zip(expected) {
        let Ok(at) = usize::try_from(slot) else {
            continue;
        };
        if at >= layout.lanes() {
            continue;
        }
        let mut chosen = None;
        for candidate in std::iter::once(staged)
            .chain((0..layout.frames()).filter(|candidate| *candidate != staged))
        {
            let Ok(header) = ember_core::completion::read_header(&raw, &layout, candidate, at)
            else {
                continue;
            };
            if header.generation == generation
                && (header.sequence == sequence || header.sequence == 0)
            {
                let (tokens, status) = bulk_row_tokens(&raw, &layout, candidate, at);
                chosen = Some(BulkRow {
                    tokens,
                    status,
                    pending: pending.get(at).copied().unwrap_or(-1),
                    generation,
                    sequence: header.sequence,
                });
                break;
            }
        }
        // No frame holds this request's row: return the staged frame's row so
        // the caller sees the generation mismatch and fails closed (or falls
        // back to the sampler's pending write) instead of committing another
        // request's tokens.
        rows[at] = chosen.unwrap_or_else(|| {
            let (tokens, status) = bulk_row_tokens(&raw, &layout, staged, at);
            let header = ember_core::completion::read_header(&raw, &layout, staged, at).ok();
            BulkRow {
                tokens,
                status,
                pending: pending.get(at).copied().unwrap_or(-1),
                generation: header.as_ref().map_or(0, |header| header.generation),
                sequence: header.map_or(0, |header| header.sequence),
            }
        });
    }
    Ok(rows)
}

/// The device address and byte length of the whole `request_pending_token`
/// page, or `None` when the package doesn't declare one.
///
/// The page is one int64 per request slot (`[slots]`). A dense launch whose
/// lane has a non-default EOS policy copies it once through this span before
/// the next prefetched launch can overwrite it, because a status-2 row may
/// carry its terminal id only here.
pub(crate) fn pending_page_span(s: &Session) -> Option<(u64, usize)> {
    s.staging.pending_page
}

/// [`pending_page_span`] plus whether the page lies in a mapped-host
/// allocation (cached at boot in [`StagingIndex`]).
pub(crate) fn pending_page_span_and_mapped(s: &Session) -> Option<(u64, usize, bool)> {
    s.staging
        .pending_page
        .map(|(va, len)| (va, len, s.staging.pending_page_mapped_host))
}

/// The whole `request_pending_token` page, copied once.
///
/// A package that does not declare the buffer, or whose copy fails, yields no
/// page: every slot then reads the fail-closed `-1` that [`read_pending`]
/// returns for the same conditions. The dense drain normally reads its device
/// scratch instead; this read is the fallback when no snapshot was taken.
pub(crate) fn read_pending_page(s: &Session) -> Vec<i64> {
    let Some((address, bytes)) = pending_page_span(s) else {
        return Vec::new();
    };
    let mut raw = vec![0u8; bytes];
    if s.readback()
        .read(readback::Site::PendingPage, &mut raw, address)
        .is_err()
    {
        return Vec::new();
    }
    raw.chunks_exact(8)
        .map(|word| i64::from_le_bytes(word.try_into().expect("eight bytes")))
        .collect()
}

/// What a pinned pending word holds before its copy lands. No sampler writes
/// it: a token id is non-negative and the staged sentinel is -1.
pub(crate) const PENDING_UNLANDED: i64 = i64::MIN;

/// Whether [`read_pending_words`] allocates its pinned page (`cuMemHostAlloc`)
/// for a package page of `bytes`: on its first use, or when the size changed.
/// The serving loop's first speculative round meets it; a later one does not.
pub(crate) fn pending_page_allocates(current: Option<usize>, bytes: usize) -> bool {
    current != Some(bytes)
}

/// The words of `slots` in the `request_pending_token` page, read through
/// [`readback`] (site `pending-words`) and kept in `page`.
///
/// Every word starts as [`PENDING_UNLANDED`]. A read that never settles
/// leaves it there, the slot names a copy to take again, and the caller's
/// [`settle_read`] predicate takes it. A package without the page reads `-1`
/// for every slot, as [`read_pending`] does.
#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn read_pending_words(
    s: &Session,
    page: &mut Option<ember_cuda::Pinned>,
    slots: &[i64],
) -> Result<Vec<i64>> {
    read_pending_words_from(s, page, slots, None)
}

/// Single-slot zero-allocation form of [`read_pending_words_from`] for C=1
/// speculative rounds.
pub(crate) fn read_pending_word_from(
    s: &Session,
    page: &mut Option<ember_cuda::Pinned>,
    slot: i64,
    ahead: Option<(readback::Ahead, &mut Option<ember_cuda::Pinned>)>,
) -> Result<i64> {
    let Some((address, bytes)) = pending_page_span(s) else {
        return Ok(-1);
    };
    let range = CompletionRows::one(slot).pending_range(bytes);
    let src = address + range.start as u64;
    if ahead.is_some() {
        return match s.readback().read_or_ahead_with(
            readback::Site::PendingWords,
            ahead,
            range.len(),
            src,
            |slice| Ok(pending_slot_word(slice, range.start / 8, slot)),
        ) {
            Ok(word) => Ok(word),
            Err(error) if error.is::<readback::Unsettled>() => Ok(PENDING_UNLANDED),
            Err(error) => Err(error),
        };
    }
    if pending_page_allocates(page.as_ref().map(ember_cuda::Pinned::len), bytes) {
        *page = Some(ember_cuda::Pinned::new(bytes)?);
    }
    let Some(page) = page.as_mut() else {
        anyhow::bail!("the pending page was not allocated");
    };
    let slice = &mut page.as_mut_slice()[range.clone()];
    for word in slice.chunks_exact_mut(8) {
        word.copy_from_slice(&PENDING_UNLANDED.to_le_bytes());
    }
    if let Err(error) = s
        .readback()
        .read_or_ahead(readback::Site::PendingWords, None, slice, src)
    {
        if !error.is::<readback::Unsettled>() {
            return Err(error);
        }
    }
    Ok(pending_slot_word(slice, range.start / 8, slot))
}

#[inline]
fn pending_slot_word(page: &[u8], first_slot: usize, slot: impl TryInto<usize>) -> i64 {
    let at = slot
        .try_into()
        .ok()
        .and_then(|slot| slot.checked_sub(first_slot)?.checked_mul(8));
    at.and_then(|at| page.get(at..at.checked_add(8)?))
        .map_or(-1, |word| {
            i64::from_le_bytes(word.try_into().expect("eight bytes"))
        })
}

/// [`read_pending_words`] from the copies [`readback::Device::enqueue_ahead`]
/// put behind the launch, when `ahead` holds this page's.
pub(crate) fn read_pending_words_from(
    s: &Session,
    page: &mut Option<ember_cuda::Pinned>,
    slots: &[i64],
    ahead: Option<(readback::Ahead, &mut Option<ember_cuda::Pinned>)>,
) -> Result<Vec<i64>> {
    let mut out = Vec::with_capacity(slots.len());
    let rows = CompletionRows::covering(slots.iter().copied());
    read_pending_words_into(s, page, rows, slots, ahead, &mut out)?;
    Ok(out)
}

/// [`read_pending_words_from`] writing into a caller-owned `out` buffer so
/// steady-state waves reuse one allocation across launches.
pub(crate) fn read_pending_words_into(
    s: &Session,
    page: &mut Option<ember_cuda::Pinned>,
    rows: CompletionRows,
    slots: &[impl Copy + TryInto<usize>],
    ahead: Option<(readback::Ahead, &mut Option<ember_cuda::Pinned>)>,
    out: &mut Vec<i64>,
) -> Result<()> {
    out.clear();
    let Some((address, bytes)) = pending_page_span(s) else {
        out.resize(slots.len(), -1);
        return Ok(());
    };
    let range = rows.pending_range(bytes);
    let src = address + range.start as u64;
    if ahead.is_some() {
        return match s.readback().read_or_ahead_with(
            readback::Site::PendingWords,
            ahead,
            range.len(),
            src,
            |slice| {
                pending_slot_words_into(slice, range.start / 8, slots, out);
                Ok(())
            },
        ) {
            Ok(()) => Ok(()),
            Err(error) if error.is::<readback::Unsettled>() => {
                out.clear();
                out.resize(slots.len(), PENDING_UNLANDED);
                Ok(())
            }
            Err(error) => Err(error),
        };
    }
    if pending_page_allocates(page.as_ref().map(ember_cuda::Pinned::len), bytes) {
        *page = Some(ember_cuda::Pinned::new(bytes)?);
    }
    let Some(page) = page.as_mut() else {
        anyhow::bail!("the pending page was not allocated");
    };
    let slice = &mut page.as_mut_slice()[range.clone()];
    for word in slice.chunks_exact_mut(8) {
        word.copy_from_slice(&PENDING_UNLANDED.to_le_bytes());
    }
    // An unsettled read leaves the selected words pre-filled for `settle_read`.
    if let Err(error) = s
        .readback()
        .read_or_ahead(readback::Site::PendingWords, None, slice, src)
    {
        if !error.is::<readback::Unsettled>() {
            return Err(error);
        }
    }
    pending_slot_words_into(slice, range.start / 8, slots, out);
    Ok(())
}

/// Each slot's word in a copied pending page. A slot outside the page reads
/// `-1`, never a neighbouring request's word.
#[cfg(test)]
pub(crate) fn pending_slot_words(page: &[u8], slots: &[i64]) -> Vec<i64> {
    let mut out = Vec::with_capacity(slots.len());
    pending_slot_words_into(page, 0, slots, &mut out);
    out
}

/// In-place variant of [`pending_slot_words`] reusing `out`.
fn pending_slot_words_into(
    page: &[u8],
    first_slot: usize,
    slots: &[impl Copy + TryInto<usize>],
    out: &mut Vec<i64>,
) {
    out.clear();
    out.reserve(slots.len());
    for &slot in slots {
        out.push(pending_slot_word(page, first_slot, slot));
    }
}

/// Map a pending word that never landed after [`settle_read`] gave up to `-1`,
/// the word of a package without the page.
pub(crate) fn landed_or_unsampled(word: i64) -> i64 {
    if word == PENDING_UNLANDED {
        -1
    } else {
        word
    }
}

/// Token and status words of one completion row from a bulk table copy.
///
/// Kept separate from the device read so the width and sentinel rules have a CPU
/// test. The status half is `read_record_full`'s: a header that violates the
/// ABI-4 invariants is refused, and the call site's per-lane reader degraded
/// that to status 1, so this reader does too. The token half is
/// `read_record_tokens`'s: field 4 for a header-only row (suppressed by a set
/// error word), the ABI3 vector for a wider one, and nothing for the sampler's
/// fail-closed `-1` sentinel.
pub(crate) fn bulk_row_tokens(
    raw: &[u8],
    layout: &RecordLayout,
    frame: usize,
    slot: usize,
) -> (Vec<u32>, i64) {
    let Ok(header) = ember_core::completion::read_header(raw, layout, frame, slot) else {
        return (Vec::new(), 1);
    };
    if layout.words() <= 8 {
        let token = if header.sampled >= 0 && header.error == 0 {
            vec![header.sampled as u32]
        } else {
            Vec::new()
        };
        return (token, header.status);
    }
    let tokens = ember_core::completion::read_record(raw, layout, frame, slot)
        .map(|record| record.vector().iter().map(|token| *token as u32).collect())
        .unwrap_or_default();
    (tokens, header.status)
}

/// Interpret one completion row: the ABI3 token vector, or the scalar token a
/// header-only record publishes.
///
/// Kept separate from the device read so the width rule has a CPU test: a `words <= 8`
/// record has no vector (fields 8.. of it are the *next row's* header), so its token is
/// field 4 and the answer is empty when the error word (field 6) is set. Every other
/// record carries `emitted = words[8]` ids from `words[16..]`, and an id of -1 is an
/// unused entry.
#[cfg(test)]
pub(crate) fn record_tokens_from_words(w: &[i64], record_words: usize) -> Vec<u32> {
    if record_words <= 8 {
        // token_id is field 4; status 0 is "ok" (`CompletionRecord` in
        // helios/src/execution/transport.rs).
        let token = w.get(4).copied().unwrap_or(-1);
        // The sixth word is not an error code on every family: the Qwen3.5 package
        // writes 1 there on every launch of a request, including the good ones, and
        // keeps the error in the seventh word (`err=72` on the refused init). Gating
        // on `status == 0` therefore silenced a request that had sampled a token,
        // while the error word is zero on both families when the launch succeeded.
        let error = w.get(6).copied().unwrap_or(0);
        return if token >= 0 && error == 0 {
            vec![token as u32]
        } else {
            Vec::new()
        };
    }
    let emitted = w
        .get(8)
        .copied()
        .unwrap_or(0)
        .clamp(0, ember_core::mtp::MAX_RECORD_TOKENS as i64) as usize;
    w.get(16..16 + emitted)
        .unwrap_or(&[])
        .iter()
        .filter(|t| **t >= 0)
        .map(|t| *t as u32)
        .collect()
}

mod cache;
mod clear;
mod construction;
mod graph;
pub(crate) mod graph_batch;
pub(crate) mod graph_parallel;
pub(crate) mod host_transfer;
mod layout;
mod module_load;
mod mtp_admission;
mod overlay;
mod prefill;
pub(crate) mod readback;
pub(crate) mod sa_extension;
pub(crate) mod seed_profile;
mod settle;
pub(crate) mod stack_limit;
pub(crate) mod vmm_controller;
pub(crate) mod vmm_migrate;
pub(crate) mod vmm_tier;
pub(crate) mod world_audit;
pub(crate) use self::cache::*;
pub(crate) use self::clear::*;
pub(crate) use self::construction::*;
pub(crate) use self::graph::*;
pub(crate) use self::layout::*;
pub(crate) use self::mtp_admission::*;
pub(crate) use self::overlay::*;
pub(crate) use self::prefill::*;
pub(crate) use self::settle::*;

#[rustfmt::skip]
#[cfg(test)]
mod record_layout_tests;

#[rustfmt::skip]
#[cfg(test)]
mod page_table_tests;

#[rustfmt::skip]
#[cfg(test)]
mod cache_plane_tests;
// CLI-seam tests for the multi-rank guard (docs/65 §2.3 R10): removing the
// `refuse_multi_rank` call from `prepare_session_with` must fail these, while
// the green suites stay silent about it.
#[rustfmt::skip]
#[cfg(test)]
mod rank_guard_tests;

// CLI-seam tests for serving-path verification (B0.2, docs/57 §3.7, docs/81):
// removing the `verify_serving` call from `prepare_session_with` must fail
// these. The fixtures are disposable **signed** format-4 packages built by
// `crate::signed_fixture`; the format-6 half of the matrix (stored-data and
// resource digest tampering) is tested against the same `verify_serving`
// entry point in ember-core, where the signed format-6 fixture builder lives.
#[rustfmt::skip]
#[cfg(test)]
mod verify_guard_tests;

#[rustfmt::skip]
#[cfg(test)]
mod kv_clear_tests;

#[rustfmt::skip]
#[cfg(test)]
mod round_upload_arena_tests;

#[rustfmt::skip]
#[cfg(test)]
mod staging_index_tests;

#[cfg(test)]
mod conformance_row_tests {
    use super::*;

    /// Row 3: every signed memset field reaches the driver's parameter block
    /// unchanged. The values are the served DSV41 `vision2304` record decoded
    /// from the package: `pitch=0, value=0, element_size=1, width=864,
    /// height=1`. The pre-fix lowering read `element_size` as the value,
    /// `width` as the element size and `height` as a repeat count, so it wrote
    /// word `1` across 864 bytes instead of zeroing them.
    #[test]
    fn a_memset_record_lowers_to_its_signed_parameters() {
        let record = ember_core::Memset {
            dst: "device-409".into(),
            dst_offset: 0,
            pitch: 0,
            value: 0,
            element_size: 1,
            width: 864,
            height: 1,
            raw: Vec::new(),
        };
        assert_eq!(
            memset_params(&record),
            ember_cuda::MemsetParams {
                pitch: 0,
                value: 0,
                element_size: 1,
                width: 864,
                height: 1,
            }
        );
        let mut tall = record.clone();
        tall.pitch = 4096;
        tall.value = 0xdead_beef;
        tall.element_size = 4;
        tall.width = 128;
        tall.height = 7;
        assert_eq!(tall.bytes(), 6 * 4096 + 512);
        assert_eq!(
            memset_params(&tall),
            ember_cuda::MemsetParams {
                pitch: 4096,
                value: 0xdead_beef,
                element_size: 4,
                width: 128,
                height: 7,
            }
        );
    }

    fn catalog_row(module: &str, function: &str, attrs: &[(u32, i32)]) -> ember_core::CatalogRow {
        ember_core::CatalogRow {
            module: module.into(),
            function: function.into(),
            kinds: Vec::new(),
            attrs: attrs
                .iter()
                .map(|(id, value)| ember_core::manifest::Attribute {
                    id: *id,
                    value: *value,
                })
                .collect(),
        }
    }

    /// Row 11: the walk applies each signed pair once, with the signed int32
    /// value, in catalog order. The official loader issues exactly these
    /// `cuFuncSetAttribute` calls (`helios/src/runtime_package/mod.rs:744-749`).
    #[test]
    fn every_signed_function_attribute_is_applied_once() {
        let catalog = vec![
            catalog_row("module-7", "kernel_a", &[(8, 65_536), (9, -1)]),
            catalog_row("module-7", "kernel_b", &[]),
            catalog_row("module-9", "kernel_c", &[(14, 1), (15, 0)]),
        ];
        let mut seen = Vec::new();
        let mut rows = 0usize;
        let applied = apply_catalog_attributes(&catalog, |row, attrs| {
            rows += 1;
            for attribute in attrs {
                seen.push((row.function.clone(), attribute.id as i32, attribute.value));
            }
            Ok(attrs.len())
        })
        .unwrap();
        assert_eq!(applied, 4);
        assert_eq!(rows, 2, "one callback per row with attributes");
        assert_eq!(
            seen,
            vec![
                ("kernel_a".to_string(), 8, 65_536),
                ("kernel_a".to_string(), 9, -1),
                ("kernel_c".to_string(), 14, 1),
                ("kernel_c".to_string(), 15, 0),
            ]
        );
    }

    /// Row 12: the signed widths must equal the cubin's; a missing parameter,
    /// a wrong width and an extra parameter are typed refusals
    /// (`helios/src/runtime_package/mod.rs:717-741`).
    #[test]
    fn a_cubin_catalog_abi_mismatch_is_a_typed_refusal() {
        let signed = [8u32, 8, 128];
        let check = |widths: &[usize], extra: bool| {
            check_kernel_abi(&signed, widths, "module-1", "kernel_a", |index| {
                assert_eq!(index, signed.len());
                Ok(extra)
            })
        };
        check(&[8, 8, 128], false).unwrap();
        let error = check(&[8, 8, 64], false).unwrap_err();
        assert!(
            matches!(
                error.downcast_ref::<ember_core::Error>(),
                Some(ember_core::Error::Unsupported {
                    feature: "kernel-abi",
                    ..
                })
            ),
            "{error}"
        );
        assert!(error.to_string().contains("parameter 2"), "{error}");

        let error = check(&[8], false).unwrap_err();
        assert!(error.to_string().contains("no parameter 1"), "{error}");

        for error in [
            check(&[8, 8, 128, 8], false).unwrap_err(),
            check(&[8, 8, 128], true).unwrap_err(),
        ] {
            assert!(error.to_string().contains("more than"), "{error}");
        }
    }

    /// Row 43: a module image that is not an ELF cubin is a typed refusal, not
    /// a silently skipped module.
    #[test]
    fn a_non_elf_module_image_is_refused_by_name() {
        assert!(check_module_image("module-0", b"\x7fELF\x02\x01\x01\0").is_ok());
        let error = check_module_image("module-0", b"not a cubin").unwrap_err();
        assert!(error.to_string().contains("module-image"), "{error}");
        assert!(error.to_string().contains("module-0"), "{error}");
    }

    #[test]
    fn feedback_matrix_decoders_match_nested_rows_and_enforce_confidence_domain() {
        let mut conf_mat = FeedbackMatrix::default();
        let mut surv_mat = FeedbackMatrix::default();

        // Round 1: 8 slots x capacity 7, reading drafts = 5 (< capacity).
        let mut raw_conf = Vec::new();
        for s in 0..8usize {
            for d in 0..7usize {
                let v = if d < 5 {
                    (0.95f32 - s as f32 * 0.05 - d as f32 * 0.1).clamp(0.0, 1.0)
                } else {
                    f32::NAN // tail past `drafts` must be ignored
                };
                raw_conf.extend_from_slice(&v.to_ne_bytes());
            }
        }
        decode_proposal_confidence_into(7, 5, &raw_conf, &mut conf_mat).expect("valid drafts");
        let nested = conf_mat.to_rows();
        assert_eq!(nested.len(), 8);
        for (s, expected) in nested.iter().enumerate() {
            assert_eq!(conf_mat.row(s), Some(expected.as_slice()));
            assert_eq!(expected.len(), 5);
        }
        assert_eq!(conf_mat.row(8), None);

        // Round 2: reuse the same allocation with narrower shape (2 slots x 3 drafts).
        let small: Vec<u8> = [0.2f32, 0.4, 0.6, 0.8, 1.0, 0.0]
            .iter()
            .flat_map(|v| v.to_ne_bytes())
            .collect();
        decode_proposal_confidence_into(3, 3, &small, &mut conf_mat).expect("reuse smaller");
        assert_eq!(conf_mat.row(0), Some(&[0.2f32, 0.4, 0.6][..]));
        assert_eq!(conf_mat.row(1), Some(&[0.8f32, 1.0, 0.0][..]));
        assert_eq!(conf_mat.row(2), None);

        // Error cases: drafts > capacity and invalid confidence clear `out`.
        assert!(decode_proposal_confidence_into(3, 4, &small, &mut conf_mat).is_err());
        assert_eq!(conf_mat.row(0), None);
        let bad: Vec<u8> = [0.5f32, 1.5, 0.5]
            .iter()
            .flat_map(|v| v.to_ne_bytes())
            .collect();
        assert!(decode_proposal_confidence_into(3, 3, &bad, &mut conf_mat).is_err());
        assert_eq!(conf_mat.row(0), None);

        // Survival preserves NaN payloads and `-1.0` sentinels bit-for-bit.
        let nan_payload = f32::from_bits(0x7fc0_0042);
        let surv_vals = [0.9f32, 0.7, -1.0, nan_payload, 0.8, -1.0];
        let raw_surv: Vec<u8> = surv_vals.iter().flat_map(|v| v.to_ne_bytes()).collect();
        decode_speculative_survival_into(3, &raw_surv, &mut surv_mat);
        assert_eq!(surv_mat.row(0).unwrap().len(), 3);
        assert_eq!(surv_mat.row(1).unwrap()[0].to_bits(), nan_payload.to_bits());
        assert_eq!(surv_mat.row(1).unwrap()[2].to_bits(), (-1.0f32).to_bits());
        assert_eq!(surv_mat.to_rows().len(), 2);
    }

    #[test]
    fn pipeline_in_order_ple_runs_and_region_verify_preserve_order_and_error_precedence() {
        // 1. pipeline_in_order_with_state: exact order across 1/4/8 workers.
        let items: Vec<usize> = (0..64).collect();
        for workers in [1usize, 4, 8] {
            let mut got = Vec::new();
            pipeline_in_order_with_state(
                &items,
                workers,
                || Ok(10usize),
                |bias, &x| Ok(x * 3 + *bias),
                |idx, val| {
                    assert_eq!(idx, got.len());
                    got.push(val);
                    Ok(())
                },
            )
            .unwrap();
            let want: Vec<usize> = items.iter().map(|&x| x * 3 + 10).collect();
            assert_eq!(got, want);
        }

        // 2. Hold the lower-index error until the worker that published the
        // higher-index error exits. Both indices must fit in the reorder window.
        let (sender, exited) = std::sync::mpsc::channel::<()>();
        let sender = std::sync::Mutex::new(Some(sender));
        let exited = std::sync::Mutex::new(exited);
        let err = pipeline_in_order_with_state(
            &items,
            8,
            || Ok(None),
            |worker, &x| {
                if x == 3 {
                    anyhow::ensure!(
                        matches!(
                            exited
                                .lock()
                                .unwrap()
                                .recv_timeout(std::time::Duration::from_secs(10)),
                            Err(std::sync::mpsc::RecvTimeoutError::Disconnected)
                        ),
                        "the later failing worker did not exit"
                    );
                    anyhow::bail!("decode boom at 3");
                }
                if x == 4 {
                    *worker = sender.lock().unwrap().take();
                    anyhow::bail!("decode boom at 4");
                }
                Ok(x)
            },
            |_, _| Ok(()),
        )
        .unwrap_err();
        assert!(err.to_string().contains("decode boom at 3"), "{err}");

        // 3. Consumer error cancels producers without deadlocking.
        let cerr = pipeline_in_order_with_state(
            &items,
            8,
            || Ok(()),
            |(), &x| Ok(x),
            |idx, _| {
                if idx == 5 {
                    anyhow::bail!("consumer stop at 5");
                }
                Ok(())
            },
        )
        .unwrap_err();
        assert!(cerr.to_string().contains("consumer stop at 5"), "{cerr}");

        // 4. Worker init failure surfaces cleanly without deadlocking.
        let ierr = pipeline_in_order_with_state::<usize, (), usize, _, _, _>(
            &items,
            4,
            || anyhow::bail!("worker init failed"),
            |(), &x| Ok(x),
            |_, _| Ok(()),
        )
        .unwrap_err();
        assert!(ierr.to_string().contains("worker init failed"), "{ierr}");

        // 5. decode_p2_modules_pipelined matches sequential PayloadReader on real fixture.
        let fixtures = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures");
        let pub_raw = std::fs::read(fixtures.join("publisher-abi5-fixture.json")).unwrap();
        let pub_val: serde_json::Value = serde_json::from_slice(&pub_raw).unwrap();
        let entry = pub_val.as_array().map(|a| &a[0]).unwrap_or(&pub_val);
        let mut p2_key = [0u8; 32];
        for (i, b) in entry["public_key"].as_array().unwrap().iter().enumerate() {
            p2_key[i] = u8::try_from(b.as_u64().unwrap()).unwrap();
        }
        let mut pkg =
            ember_core::Package::open(fixtures.join("abi5-ple-spec.safetensors")).unwrap();
        pkg.verify_serving(&p2_key).unwrap();
        let p2 = pkg.payload2_shared().unwrap();
        let raw = pkg.manifest_raw.clone();
        let meta = pkg.metadata_of(&raw).unwrap();
        let dir = meta.directory().unwrap();
        let spans: Vec<(usize, u64, u64)> = dir
            .graphs
            .iter()
            .enumerate()
            .filter_map(|(i, g)| dir.file(&g.file).map(|f| (i, f.offset, f.size)))
            .collect();
        let mut seq_reader = pkg.payload2_reader().unwrap().unwrap();
        let seq_out: Vec<(usize, Vec<u8>)> = spans
            .iter()
            .map(|&(i, off, sz)| (i, seq_reader.read_resource(off, sz).unwrap()))
            .collect();
        let mut pipe_out = Vec::new();
        decode_p2_modules_pipelined(&p2, &spans, |i, pt| {
            pipe_out.push((i, pt));
            Ok(())
        })
        .unwrap();
        assert_eq!(pipe_out, seq_out);

        // 6. for_each_contiguous_row_run coalesces ascending spans and guards u64::MAX.
        let mut runs = Vec::new();
        for_each_contiguous_row_run(
            &[0, 1, 2, 5, 6, 6, 4, 3, u64::MAX - 1, u64::MAX, 0],
            |start, idx, len| {
                runs.push((start, idx, len));
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(
            runs,
            vec![
                (0, 0, 3),
                (5, 3, 2),
                (6, 5, 1),
                (4, 6, 1),
                (3, 7, 1),
                (u64::MAX - 1, 8, 2),
                (0, 10, 1),
            ]
        );

        // 7. Parallel verify_region_rows matches sequential counts and reports lowest bad row.
        let pk = [0x42u8; 32];
        let hash_a = [0x99u8; 32];
        let namespace = "test.region";
        let base = 4096u64;
        let mut region_bytes = Vec::new();
        let mut rows = Vec::new();
        for i in 0..64usize {
            let mut pt = vec![(i as u8).wrapping_mul(7); 512];
            if i % 4 == 0 {
                pt[..4].copy_from_slice(b"\x7fELF");
            }
            let offset = base + region_bytes.len() as u64;
            let key = ember_core::crypto::derive_resource_key(&pk, &hash_a, namespace, offset);
            let ct = ember_core::crypto::encrypt_resource(&pt, &key, &hash_a, offset).unwrap();
            rows.push(ember_core::manifest::Row {
                offset,
                size: ct.len() as u64,
                plain: pt.len() as u64,
                sha256: [0u8; 32],
            });
            region_bytes.extend_from_slice(&ct);
        }
        let got = crate::commands::verify_region_rows(
            &rows,
            &region_bytes,
            base,
            &pk,
            &hash_a,
            namespace,
            false,
        )
        .unwrap();
        assert_eq!(got, (64, 16, 48));

        // Corrupt both row 3 and row 55: lowest-index row 3 error must win.
        let mut bad_bytes = region_bytes;
        let r3_off = (rows[3].offset - base) as usize;
        let r55_off = (rows[55].offset - base) as usize;
        bad_bytes[r3_off] ^= 0xff;
        bad_bytes[r55_off] ^= 0xff;
        let rerr = crate::commands::verify_region_rows(
            &rows, &bad_bytes, base, &pk, &hash_a, namespace, false,
        )
        .unwrap_err()
        .to_string();
        assert!(rerr.contains("row 3 decrypt"), "{rerr}");
    }
}
