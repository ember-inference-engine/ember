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

/// Seconds between `Load.` progress lines. `EMBER_LOAD_PROGRESS_SECS` may
/// override the 8 s default; zero/empty/invalid values keep the default.
const DEFAULT_LOAD_PROGRESS_SECS: u64 = 8;

fn load_progress_secs() -> u64 {
    parse_load_progress_secs(std::env::var("EMBER_LOAD_PROGRESS_SECS").ok().as_deref())
}

fn parse_load_progress_secs(value: Option<&str>) -> u64 {
    value
        .and_then(|text| text.trim().parse::<u64>().ok())
        .filter(|secs| *secs > 0)
        .unwrap_or(DEFAULT_LOAD_PROGRESS_SECS)
}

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
                let ticks = load_progress_secs().saturating_mul(5).max(1);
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
    deterministic: Option<crate::deterministic::Level>,
) -> Result<Session> {
    // Reuse a payload-2 image the staging helpers already materialized; a
    // second `Package::open` would copy the whole payload again. The lock is
    // what makes a same-process world open and authenticate the 1.1 TB image
    // once: four rank threads start together, so without it each would hash
    // every stored byte of the package on its own.
    let auth = auth_lock();
    let mut pkg = match crate::contract_stage::cached_payload2(package) {
        Some(p2) => Package::from_payload2(package, p2)?,
        None => Package::open(package)?,
    };
    if let Some(p2) = pkg.payload2_shared() {
        crate::contract_stage::remember_payload2(package, p2);
    }
    drop(auth);
    let man_raw = pkg.manifest_raw.clone();
    let meta = pkg.metadata_of(&man_raw)?;
    // Select the rank before any device work. A multi-rank package without an
    // explicit `--rank`/`EMBER_RANK` is refused here; `Metadata::directory()`
    // would silently return rank 0, which this build no longer does. A
    // payload-2 package exposes its single materialized deployment as the rank
    // set and refuses TP>1 rather than serving rank 0.
    let selection = ember_core::rank::select_package_rank(&meta, rank)
        .map_err(|error| anyhow::anyhow!("{error}"))?;
    let pk = publisher_key(publisher)?;
    // B0.2: fail closed on package verification before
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
    let report = pkg.admit_serving_rank(&pk, selection.rank, admission)?;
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
    // The payload-2 tuning preflight consumes the selected deployment's
    // contract; it runs only after authentication (a no-op for formats 4/6).
    meta.preflight()?;
    if !required_assets.is_empty() {
        pkg.require_assets(required_assets)?;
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
                bail!(
                    "--gpus names {} device(s) but the package declares {} ranks; a same-process                      world must map exactly one device per rank",
                    world.degree(),
                    selection.degree
                );
            }
            match world.gpu(selection.rank) {
                Some(declared) if declared == gpu => {}
                Some(declared) => bail!(
                    "rank {} is bound to device {declared} by --gpus but this session was asked                      to open device {gpu}",
                    selection.rank
                ),
                None => bail!(
                    "rank {} is outside the {}-rank --gpus world",
                    selection.rank,
                    world.degree()
                ),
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
        return Err(multi_rank_execution_refusal(&meta, selection));
    }
    let rank_view = ember_core::rank::plan_rank(&meta, Some(selection.rank))
        .map_err(|error| anyhow::anyhow!("{error}"))?;
    let ember_core::rank::LoadRankPlan {
        directory,
        plan,
        schedule,
        ..
    } = rank_view.load;
    let dir = directory;
    // A rank's own signed directory, its schedule (PEER substitutions) and rank
    // 0's capture address space are what graph lowering needs. Built here,
    // before the device, so a rank whose graph set cannot be lowered is refused
    // before it maps 80 GiB.
    let mut peer_owners: std::collections::HashMap<u64, usize> = std::collections::HashMap::new();
    let rank_ctx = if same_process {
        let p2 = meta.as_payload2().ok_or_else(|| {
            anyhow::anyhow!(
                "a same-process rank world needs a payload-2 package with per-rank graphs;                  this package has no signed rank bodies"
            )
        })?;
        let view = p2.rank_view(selection.rank as u32)?;
        let rank_zero = p2.directory_for_rank(0)?;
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
        let validated = ember_core::rank::validate_payload2_world(p2.rank_views())
            .map_err(|error| anyhow::anyhow!("same-process world refused: {error}"))?;
        if validated.schedules.len() != selection.degree {
            bail!(
                "world validation derived {} rank schedules for a {}-rank world",
                validated.schedules.len(),
                selection.degree
            );
        }
        let schedule = validated.schedules[selection.rank].clone();
        let mapping = validated.mapping.rank(selection.rank).ok_or_else(|| {
            anyhow::anyhow!(
                "world validation has no mapping for rank {}",
                selection.rank
            )
        })?;
        peer_owners.extend(mapping.peers.iter().map(|peer| (peer.va, peer.owner)));
        // This rank's signed arguments are used verbatim: the official
        // runtime's position under the same fixed-VA map, so no word is
        // scanned and none is rebased. The receipt names the position once.
        serve_out!(
            "[    OK    ] Rank graphs.  own (this rank's signed arguments verbatim; no scan, no rebase)"
        );
        serve_out!(
            "[    OK    ] World mapping.  rank {}/{}, {} owned allocation(s) ({:.2} GiB), {} \
             reserved VA arena(s); {} PEER view(s) ({:.2} GiB) read at their owners' VAs; all {} \
             rank schedules validated before the device",
            selection.rank + 1,
            selection.degree,
            mapping.owned.len(),
            mapping.owned_bytes() as f64 / (1u64 << 30) as f64,
            mapping.reserved.len(),
            mapping.peers.len(),
            mapping.peer_bytes() as f64 / (1u64 << 30) as f64,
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
        bail!("load plan has violations: {}", plan.violations.join("; "));
    }
    // Package-to-runtime declarations that can be checked without a device.
    // Both are signed; a disagreement is refused before `Cuda::new`. `serve`
    // passes a required asset, so it must carry parseable declarations; a
    // replay path may skip them.
    if !required_assets.is_empty() {
        let model = meta.model_contract()?;
        let serving = meta.serving_contract()?;
        let cache = model.cache.page_tokens;
        if cache == 0 {
            bail!("the signed cache contract declares 0 tokens/page");
        }
        if serving.page_tokens != 0 && serving.page_tokens != cache {
            bail!(
                "the cache contract says {cache} tokens/page but the serving contract says {}; \
                 page ids are physical, so neither may be chosen silently",
                serving.page_tokens
            );
        }
        if serving.max_active != 0 && serving.max_active != dir.max_active() {
            bail!(
                "the serving contract declares max_active {} but the execution block declares {}; \
                 a package must not be served at a concurrency it did not sign",
                serving.max_active,
                dir.max_active()
            );
        }
    } else if let (Ok(model), Ok(serving)) = (meta.model_contract(), meta.serving_contract()) {
        let cache = model.cache.page_tokens;
        if cache == 0 {
            bail!("the signed cache contract declares 0 tokens/page");
        }
        if serving.page_tokens != 0 && serving.page_tokens != cache {
            bail!(
                "the cache contract says {cache} tokens/page but the serving contract says {}; \
                 page ids are physical, so neither may be chosen silently",
                serving.page_tokens
            );
        }
        if serving.max_active != 0 && serving.max_active != dir.max_active() {
            bail!(
                "the serving contract declares max_active {} but the execution block declares {}; \
                 a package must not be served at a concurrency it did not sign",
                serving.max_active,
                dir.max_active()
            );
        }
    }
    let mut world_contexts: Vec<(usize, u64)> = Vec::new();
    let mut cuda = open_session_device(gpu, &dir.context)?;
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
            // ("Invalid __global__ system-scoped atomic... not allowed").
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
        // EMBER_ZERO_CACHE=1: zero every mapped page of the third reservation
        // (the KV/snapshot pool) before anything runs. cuMemCreate memory is not
        // guaranteed zeroed, and a replay that inherits dirty physical pages can
        // read another process's garbage where the publisher read fresh zeros.
        if std::env::var("EMBER_ZERO_CACHE")
            .map(|v| !v.trim().is_empty() && v.trim() != "0")
            .unwrap_or(false)
        {
            // Reservation 3 is the snapshot pool, but the K/V planes live far
            // up inside reservation 1; zero both, and nothing else (weights are
            // in reservation 1 too, below the plane base).
            let pool_base = v.reservations.last().map(|r| r.0).unwrap_or(0);
            let plane_base: u64 = std::env::var("EMBER_ZERO_CACHE_VA")
                .ok()
                .and_then(|v| v.trim().parse::<u64>().ok())
                .unwrap_or(0x897c0000000);
            let t = std::time::Instant::now();
            let mut bytes = 0usize;
            for l in &v.allocs {
                for m in &l.maps {
                    if m.va >= pool_base || m.va >= plane_base {
                        cuda.memset_d8(m.va, 0, m.bytes as usize)
                            .with_context(|| format!("zeroing {:#x} ({} B)", m.va, m.bytes))?;
                        bytes += m.bytes as usize;
                    }
                }
            }
            serve_out!(
                "[    OK    ] Zero cache.  {:.2} GiB of pool and plane pages cleared, {:.1}s",
                bytes as f64 / (1u64 << 30) as f64,
                t.elapsed().as_secs_f32()
            );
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
    // Ember used to do it only under `--deterministic`/`EMBER_ZERO_SCRATCH`,
    // which left weight tails and runtime-sized planes holding a previous
    // process's bytes.
    //
    // The placement is the official runtime's: a boot that uploads payload clears
    // each not-fully-covered allocation **in full before the upload**, so the
    // payload overwrites its own bytes and a stored byte can never be erased. A
    // clear placed after the upload is not that pass: it erases any boot write
    // that landed in a package-free range first (the measured 27 -> 18/64
    // regression.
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
        // EMBER_ZERO_ONLY=<allocation name> narrows this diagnostic pass to one
        // allocation, which is where a single kernel's input scratch may live.
        // It only filters when the diagnostic switch is on; the default pass
        // always covers every not-fully-covered allocation.
        let forced = std::env::var("EMBER_ZERO_SCRATCH")
            .map(|v| !v.trim().is_empty() && v.trim() != "0")
            .unwrap_or(false);
        let only = zero_scope(
            forced,
            std::env::var("EMBER_ZERO_ONLY")
                .ok()
                .filter(|s| !s.trim().is_empty()),
        );
        let extents_by_name: std::collections::HashMap<&str, &[ember_core::manifest::Extent]> = dir
            .devices
            .iter()
            .map(|d| (d.name.as_str(), d.extents.as_slice()))
            .collect();
        let clear_in_full = !skip_upload && vmm.is_none();
        let (bytes, cleared) = clear_scratch(
            &cuda,
            &plan.allocations,
            &extents_by_name,
            only.as_deref(),
            clear_in_full,
        )?;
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
    if !skip_upload {
        // One pipeline for the whole load: several pinned buffers alternating
        // with their streams, so a copy in flight overlaps the next read.
        // EMBER_UPLOAD_CHUNK_MIB sizes each staged piece. Bigger pieces hide more
        // of the filesystem read behind the copy; past a point the pinned buffer
        // is just memory the model could be using, so the default stays modest.
        let chunk_mib: usize = std::env::var("EMBER_UPLOAD_CHUNK_MIB")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(64);
        let mut up = ember_cuda::UploadPipeline::new(&cuda, chunk_mib << 20)?;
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
    let mut modules = std::collections::HashMap::new();
    for m in &dir.modules {
        let Some(f) = dir.file(&m.cubin) else {
            continue;
        };
        let mut pt = match &meta {
            Metadata::V4(man) => {
                let Some(&idx) = row_by_offset.get(&f.offset) else {
                    continue;
                };
                pkg.decrypt_resource(man, &pk, namespace, &dir.table3[idx])?
            }
            Metadata::V6(_) => pkg.read_resource(&meta, f.offset, f.size)?,
            // Every resource is authenticated over its stored chunk chain
            // before decode, exactly as the official reader hashes each
            // compressed chunk before zstd consumes it
            // (`helios/src/package/protection.rs:1045-1066`). A tampered cubin
            // is a refusal here, not an image handed to the driver.
            Metadata::P2(_) => match boot_reader.as_mut() {
                Some(reader) => reader.read_resource(f.offset, f.size)?,
                None => pkg.read_payload2_resource(f.offset, f.size)?,
            },
        };
        // EMBER_MODULE_OVERRIDE="module-3=/path[,name=/path]" replaces a
        // decrypted module with a patched image. Diagnostic only: it exists to
        // separate "the kernel's work is wrong" from "the kernel's ordering
        // wait never completes" by editing the SASS of one function.
        if let Some(spec) = std::env::var_os("EMBER_MODULE_OVERRIDE") {
            for part in spec.to_string_lossy().split(',') {
                if let Some((name, path)) = part.split_once('=') {
                    if name == m.name {
                        pt = std::fs::read(path)?;
                        serve_err!("[override] {} <- {}", name, path);
                    }
                }
            }
        }
        check_module_image(&m.name, &pt)?;
        if let Some(capture) = &capture {
            capture.register_module(&m.name, &pt);
        }
        let module = cuda.load_module(&pt)?;
        // Initialized module globals are authenticated plaintext the graphs read
        // as constants/pointers; a zero-filled global is exactly the out-of-bounds
        // tiny-address read `snapshot1` produced.
        for global in &m.globals {
            if global.file.is_empty() {
                continue;
            }
            let bytes = (|| -> Result<Vec<u8>> {
                match (boot_reader.as_mut(), dir.file(&global.file)) {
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
            cuda.copy_htod(address, &bytes)
                .with_context(|| format!("uploading module {} global {}", m.name, global.symbol))?;
        }
        modules.insert(m.name.clone(), module);
    }
    // The fast logits gather needs one peer-visible buffer per rank. Every
    // rank maps its own and publishes the VA before the commit barrier, so a
    // graph built after commit can address all four. A rank that cannot map
    // one publishes `None`; then every rank keeps the package's gather. A
    // failure to publish is a hard boot error: one rank must never take a
    // path the others did not.
    let logits_gather_mode = crate::logits_gather::Mode::selected();
    let mut logits_gather_note = None;
    let mut logits_gather = None;
    let world_rank = match &world {
        Some(_) if selection.degree == crate::logits_gather::WORLD => Some(selection.rank),
        _ => None,
    };
    match crate::logits_gather::acquire(logits_gather_mode, world_rank, |rank| {
        let target_bytes =
            logits_gather_mode.target_capacity(dir.graphs.iter().map(|row| row.name.as_str()));
        crate::logits_gather::allocate(
            &cuda,
            world
                .as_ref()
                .expect("a world rank is only set when a world is installed"),
            rank,
            target_bytes,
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
        crate::logits_gather::Boot::Package => {
            logits_gather_note = Some("EMBER_LOGITS_GATHER=package".to_string());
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
    if matches!(
        ember_cuda::launch_flags()?,
        ember_cuda::LaunchFlags::Current
    ) {
        // One `cuModuleGetFunction` and one `cuFuncSetAttribute` walk per
        // catalog row: a package of 10,410 rows has ~4 attributes each, and
        // re-resolving the function per pair costs 4x the driver calls.
        let applied = apply_catalog_attributes(&dir.catalog, |row, attributes| {
            let Some(module) = modules.get(&row.module) else {
                return Ok(0);
            };
            let Ok(function) = cuda.function(module, &row.function) else {
                return Ok(0);
            };
            for attribute in attributes {
                cuda.set_function_attribute(&function, attribute.id as i32, attribute.value)
                    .with_context(|| {
                        format!(
                            "function attribute {}={} on {}.{}",
                            attribute.id, attribute.value, row.module, row.function
                        )
                    })?;
            }
            Ok(attributes.len())
        })?;
        if applied > 0 {
            serve_out!(
                "[    OK    ] Function attributes.  {applied} cuFuncSetAttribute call(s) on {} catalog row(s)",
                dir.catalog.iter().filter(|row| !row.attrs.is_empty()).count()
            );
        }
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
    Ok(Session {
        graph_args: Vec::new(),
        decode_heads_tried: false,
        prefill_batch_tried: false,
        decode_batch_tried: false,
        decode_band: None,
        logits_gather_tried: false,
        logits_gather,
        logits_gather_mode,
        logits_gather_note,
        logits_gather_routes: std::collections::BTreeMap::new(),
        logits_gather_boot: Default::default(),
        deterministic,
        fence,
        pkg,
        man_raw,
        dir,
        pk,
        cuda: std::rc::Rc::new(cuda),
        plan,
        load_io,
        modules,
        rank_ctx,
        capture,
        engram_ready_graphs: std::collections::HashSet::new(),
        engram_ready_events: std::collections::HashSet::new(),
        engram_ready_handles: std::collections::HashMap::new(),
        abi_checked: std::collections::HashSet::new(),
    })
}
pub(crate) fn row_arrays(s: &mut Session, namespace: &str, graph: &str) -> Option<Vec<u64>> {
    let va_of = |s: &Session, name: &str| -> Option<u64> {
        let (dev, off) = ember_core::RequestFrame::address(&s.dir, name)?;
        let a = s.plan.allocations.iter().find(|a| a.name == dev)?;
        Some(a.va + off)
    };
    let sources = va_of(s, "state_source_slots")?;
    let spans: Vec<(u64, u64)> = s
        .plan
        .allocations
        .iter()
        .map(|a| (a.va, a.va + a.size))
        .collect();
    // Only an argument whose value lands inside a device allocation is a
    // pointer. Scalars (capacities, modes) are small numbers and fail this, and
    // filtering them out is what makes the position meaningful: without it the
    // list shifts and arg 10 is a different parameter entirely.
    let is_pointer = |v: u64| spans.iter().any(|(lo, hi)| v >= *lo && v < *hi);
    let man_raw = s.man_raw.clone();
    let meta = s.pkg.metadata_of(&man_raw).ok()?;
    let g = s.pkg.graph(&meta, &s.pk, namespace, graph).ok()?;
    for rec in &g.records {
        let ember_core::Record::Node(n) = rec else {
            continue;
        };
        let words: Vec<u64> = n
            .args
            .iter()
            .filter(|a| a.len() == 8)
            .map(|a| u64::from_le_bytes(a[..8].try_into().unwrap()))
            .filter(|v| is_pointer(*v))
            .collect();
        if words.contains(&sources) {
            return Some(words);
        }
    }
    None
}

/// The runtime's request-row arrays, as the maintenance kernel sees them.
///
/// `Generation`, `Consumed`, `Status` and friends live in arena memory that no
/// frame stages, and their addresses differ per package. They cannot be guessed
/// from a kernel signature either - the released binary's maintenance kernel
/// takes 26 arguments where the published Python source shows 14 - so this finds
/// the node by its *first three* arguments instead: admission_slots,
/// admission_generations and admission_count are all named buffers, which pins
/// the kernel, and the rest of its arguments follow in order.
/// Apply the publisher's admission bootstrap to one request row.
///
/// `ignition/components/sampling.py::admit` writes seven fields per slot:
/// generation, `consumed_tokens` = cached prefix, `generated_tokens` = 0,
/// `pending_token` = -1, `status` = RUNNING, `error_code` = 0, `rng_counter` = 0.
/// A replay has to write the ones the runtime would otherwise carry over from the
/// previous request: `Status` (a11), `Consumed` (a12), `Generated` (the word
/// between Generation and pending in the same request-state array) and the named
/// `request_pending_token` buffer.
///
/// `Generation` itself is deliberately *not* written: the runtime advances it as
/// it admits, and writing it here makes admission reject the request (err 5).
pub(crate) fn reset_request_row(s: &mut Session, row: &[u64], consumed_tokens: i64) -> Result<()> {
    let (Some(status), Some(consumed)) = (row.get(11), row.get(12)) else {
        return Ok(());
    };
    s.cuda.copy_htod(*status, &1i32.to_le_bytes())?;
    s.cuda
        .copy_htod(*consumed, &consumed_tokens.to_le_bytes())?;
    if let Some(gen) = row.get(10) {
        s.cuda.copy_htod(gen + 0x200, &0i64.to_le_bytes())?;
    }
    if let Some((dev, off)) = ember_core::RequestFrame::address(&s.dir, "request_pending_token") {
        if let Some(alloc) = s.plan.allocations.iter().find(|x| x.name == dev) {
            s.cuda.copy_htod(alloc.va + off, &(-1i64).to_le_bytes())?;
        }
    }
    serve_out!(
        "[    OK    ] Row.     Status={status:#x}<-1 Generated<-0 Consumed={consumed:#x}<-{consumed_tokens} pending<-1"
    );
    Ok(())
}

/// Read the first int64 of a scheduler buffer at its plan address.
pub(crate) fn read_i64(s: &Session, buffer: &str) -> Result<i64> {
    let (dev, off) = ember_core::RequestFrame::address(&s.dir, buffer)
        .ok_or_else(|| anyhow::anyhow!("{buffer} has no device backing"))?;
    let alloc = s
        .plan
        .allocations
        .iter()
        .find(|a| a.name == dev)
        .ok_or_else(|| anyhow::anyhow!("unknown allocation {dev}"))?;
    let mut raw = [0u8; 8];
    s.cuda.copy_dtoh(&mut raw, alloc.va + off)?;
    Ok(i64::from_le_bytes(raw))
}

/// Read the first `n` int64 of a buffer, for the ones whose row is a block.
///
/// `request_state_rows` is eight int64 per lane - column 0 is the lane's own state
/// row and 1..7 are its speculative rows - so reading it with [`read_i64`] shows
/// column 0 and silently implies the array is one wide. That is the confusion that
/// hid a real lane-indexing bug on the packager's side.
pub(crate) fn read_i64s(s: &Session, buffer: &str, n: usize) -> Result<Vec<i64>> {
    let (dev, off) = ember_core::RequestFrame::address(&s.dir, buffer)
        .ok_or_else(|| anyhow::anyhow!("{buffer} has no device backing"))?;
    let alloc = s
        .plan
        .allocations
        .iter()
        .find(|a| a.name == dev)
        .ok_or_else(|| anyhow::anyhow!("unknown allocation {dev}"))?;
    let mut raw = vec![0u8; n * 8];
    s.cuda.copy_dtoh(&mut raw, alloc.va + off)?;
    Ok(raw
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
        .collect())
}

/// Read raw bytes from a buffer's device address (the first `n` bytes it owns).
pub(crate) fn read_bytes(s: &Session, buffer: &str, n: usize) -> Result<Vec<u8>> {
    let (dev, off) = ember_core::RequestFrame::address(&s.dir, buffer)
        .ok_or_else(|| anyhow::anyhow!("{buffer} has no device backing"))?;
    let alloc = s
        .plan
        .allocations
        .iter()
        .find(|a| a.name == dev)
        .ok_or_else(|| anyhow::anyhow!("unknown allocation {dev}"))?;
    let mut raw = vec![0u8; n];
    s.cuda.copy_dtoh(&mut raw, alloc.va + off)?;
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
    // The plan names it, not the frame's buffer directory: on pkg31 `frame_index`
    // is a declared scheduler buffer but `RequestFrame::address` has no entry for
    // it, so asking the directory (as the completion row reader below does) would
    // silently fall back to frame 0 for a package that double-buffers into frame 1.
    let Some((dev, off)) = plan_buffer_address(&s.plan, "frame_index") else {
        return 0;
    };
    let Some(alloc) = s.plan.allocations.iter().find(|a| a.name == dev) else {
        return 0;
    };
    let mut raw = [0u8; 4];
    if s.cuda.copy_dtoh(&mut raw, alloc.va + off).is_err() {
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
/// `side` is [`ember_cuda::Cuda::copy_dtoh_on`]'s stream: the caller orders
/// it behind the producing launch, and the frame axis keeps a later launch's
/// writes out of the half read here.
pub(crate) fn read_feedback_frame(
    s: &Session,
    name: &str,
    frame: usize,
    side: Option<u64>,
) -> Result<Option<(usize, Vec<Vec<f32>>)>> {
    let Some(buffer) = s.plan.buffers.iter().find(|buffer| buffer.name == name) else {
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
    let (dev, off) = plan_buffer_address(&s.plan, name)
        .ok_or_else(|| anyhow::anyhow!("{name} has no device backing"))?;
    let alloc = s
        .plan
        .allocations
        .iter()
        .find(|allocation| allocation.name == dev)
        .ok_or_else(|| anyhow::anyhow!("unknown allocation {dev}"))?;
    let mut raw = vec![0u8; row_words * 4];
    s.cuda
        .copy_dtoh_on(side, &mut raw, alloc.va + off + at as u64)?;
    let rows = raw
        .chunks_exact(capacity * 4)
        .map(|row| {
            row.chunks_exact(4)
                .map(|chunk| f32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    Ok(Some((capacity, rows)))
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
pub(crate) fn read_proposal_confidence(
    s: &Session,
    frame: usize,
    slot: i64,
    drafts: usize,
) -> Result<Vec<f32>> {
    let Some((capacity, rows)) = read_feedback_frame(s, "proposal_confidence", frame, None)? else {
        return Ok(Vec::new());
    };
    let slot = usize::try_from(slot)
        .with_context(|| format!("proposal_confidence slot {slot} is negative"))?;
    if slot >= rows.len() || drafts > capacity {
        anyhow::bail!(
            "proposal_confidence read slot {slot} / {drafts} draft(s); the frame has \
             {} row(s) of {capacity}",
            rows.len()
        );
    }
    let confidence = rows[slot][..drafts].to_vec();
    if let Some((depth, value)) = confidence
        .iter()
        .enumerate()
        .find(|(_, value)| !valid_confidence(**value))
    {
        anyhow::bail!(
            "proposal_confidence slot {slot} depth {depth} is {value}; the reference requires \
             a finite probability in 0..=1"
        );
    }
    Ok(confidence)
}

/// Read and validate every slot's `proposal_confidence` row for a packed wave.
///
/// The confidence frame is indexed by proposal row, not by physical request
/// slot (`helios/src/scheduler/rounds.rs:208-219`); the caller selects the row
/// that matches the step lane order. A package without the buffer returns an
/// empty vector. `side` is [`read_feedback_frame`]'s stream.
pub(crate) fn read_proposal_confidence_rows(
    s: &Session,
    frame: usize,
    drafts: usize,
    side: Option<u64>,
) -> Result<Vec<Vec<f32>>> {
    let Some((capacity, rows)) = read_feedback_frame(s, "proposal_confidence", frame, side)? else {
        return Ok(Vec::new());
    };
    if drafts > capacity {
        anyhow::bail!("proposal_confidence declares {capacity} depth(s); the graph reads {drafts}");
    }
    for (slot, row) in rows.iter().enumerate() {
        if let Some((depth, value)) = row[..drafts]
            .iter()
            .enumerate()
            .find(|(_, value)| !valid_confidence(**value))
        {
            anyhow::bail!(
                "proposal_confidence slot {slot} depth {depth} is {value}; the reference \
                 requires a finite probability in 0..=1"
            );
        }
    }
    Ok(rows.into_iter().map(|row| row[..drafts].to_vec()).collect())
}

/// Read every slot's `completion_speculative_survival` row for a packed wave.
///
/// The survival frame is indexed by physical request slot
/// (`helios/src/scheduler.rs:2529-2531`); each row is the full `T - 1` depth
/// surface for the caller's observed-extent validation. A package without the
/// buffer returns an empty vector. `side` is [`read_feedback_frame`]'s stream.
pub(crate) fn read_speculative_survival_rows(
    s: &Session,
    frame: usize,
    side: Option<u64>,
) -> Result<Vec<Vec<f32>>> {
    Ok(
        read_feedback_frame(s, "completion_speculative_survival", frame, side)?
            .map_or_else(Vec::new, |(_, rows)| rows),
    )
}

/// Read one lane's `completion_speculative_survival` row from the launch's
/// frame.
///
/// The row is cumulative survival through each draft depth, with `-1` after
/// the observed extent (`helios/src/execution/transport.rs:185-210`). A
/// package that does not declare the buffer returns an empty row. The caller
/// validates the observed extent with [`crate::mtp_serve::validate_survival`].
pub(crate) fn read_speculative_survival(s: &Session, frame: usize, slot: i64) -> Result<Vec<f32>> {
    let Some((_, rows)) = read_feedback_frame(s, "completion_speculative_survival", frame, None)?
    else {
        return Ok(Vec::new());
    };
    let slot = usize::try_from(slot)
        .with_context(|| format!("completion_speculative_survival slot {slot} is negative"))?;
    rows.get(slot)
        .cloned()
        .ok_or_else(|| anyhow::anyhow!("completion_speculative_survival has no slot {slot}"))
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
    let declared = s
        .plan
        .buffers
        .iter()
        .find(|b| b.name == "completion_records")
        .map_or(0, |b| b.capacity);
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
    let layout = record_layout(&s.plan).ok_or_else(|| {
        anyhow::anyhow!("completion_records has no declared [frames, lanes, words] shape")
    })?;
    let (dev, off) = ember_core::RequestFrame::address(&s.dir, "completion_records")
        .ok_or_else(|| anyhow::anyhow!("completion_records has no device backing"))?;
    let alloc = s
        .plan
        .allocations
        .iter()
        .find(|a| a.name == dev)
        .ok_or_else(|| anyhow::anyhow!("unknown allocation {dev}"))?;
    require_completion_table_capacity(s, &layout)?;
    let mut raw = vec![0u8; layout.table_bytes()];
    s.cuda.copy_dtoh(&mut raw, alloc.va + off)?;
    let frame = match frame {
        Some(frame) if frame < layout.frames() => frame,
        Some(frame) => anyhow::bail!(
            "completion table has {} frame(s); launch named frame {frame}",
            layout.frames()
        ),
        None => record_frame(s, &layout),
    };
    Ok((layout, frame, raw))
}

/// Copy the whole completion table on `stream` after `event`, then wait for that
/// copy only.
///
/// The dense lookahead reads step N's rows while step N+1 is executing. A
/// default-stream copy would synchronize with the serving stream and therefore
/// with N+1; ordering this stream on N's event keeps the read on N's completion
/// and lets the host parse it during N+1's device time.
pub(crate) fn read_completion_table_async(
    s: &Session,
    stream: u64,
    event: u64,
) -> Result<(RecordLayout, Vec<u8>)> {
    let layout = record_layout(&s.plan).ok_or_else(|| {
        anyhow::anyhow!("completion_records has no declared [frames, lanes, words] shape")
    })?;
    let (dev, off) = ember_core::RequestFrame::address(&s.dir, "completion_records")
        .ok_or_else(|| anyhow::anyhow!("completion_records has no device backing"))?;
    let alloc = s
        .plan
        .allocations
        .iter()
        .find(|a| a.name == dev)
        .ok_or_else(|| anyhow::anyhow!("unknown allocation {dev}"))?;
    require_completion_table_capacity(s, &layout)?;
    let mut raw = vec![0u8; layout.table_bytes()];
    s.cuda.stream_wait_event(stream, event)?;
    s.cuda.copy_dtoh_async(stream, &mut raw, alloc.va + off)?;
    s.cuda.stream_sync(stream)?;
    Ok((layout, raw))
}

/// How many of the schedule table\'s per-slot arrays `dump_records` samples.
///
/// The trace is a sample, not a dump: 16 rows is the reference package's lane count,
/// and printing a slot per row of a wide table turns one diagnostic into pages of
/// noise. `layout.lanes.min(RECORD_DUMP_ROWS)` is the loop bound.
const RECORD_DUMP_ROWS: usize = 16;

/// Print every non-zero completion row, plus the rows the graph was told about.
///
/// The diagnostic behind `EMBER_TRACE_RECORD`: which `(frame, slot)` rows the package
/// actually wrote, so a read of the wrong row is visible as data rather than inferred
/// from an answer. Costs one device-to-host copy of the whole table.
pub(crate) fn dump_records(s: &Session, label: &str) -> Result<()> {
    let Some(layout) = record_layout(&s.plan) else {
        serve_err!("[rec] {label}: no completion_records shape in the plan");
        return Ok(());
    };
    let (dev, off) = ember_core::RequestFrame::address(&s.dir, "completion_records")
        .ok_or_else(|| anyhow::anyhow!("completion_records has no device backing"))?;
    let alloc = s
        .plan
        .allocations
        .iter()
        .find(|a| a.name == dev)
        .ok_or_else(|| anyhow::anyhow!("unknown allocation {dev}"))?;
    let mut raw = vec![0u8; layout.table_bytes()];
    s.cuda.copy_dtoh(&mut raw, alloc.va + off)?;
    let words: Vec<i64> = raw
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let frame = record_frame(s, &layout);
    let live = read_i64(s, "live_rows").unwrap_or(-1);
    let sample = layout.lanes().min(RECORD_DUMP_ROWS);
    let slots = read_i64s(s, "row_slot_ids", sample).unwrap_or_default();
    let gens = read_i64s(s, "row_generations", sample).unwrap_or_default();
    serve_err!(
        "[rec] {label}: shape=[{}, {}, {}] frames={} lanes={} words={} frame_index={} live_rows={live} row_slot_ids={slots:?} row_generations={gens:?}",
        layout.frames(), layout.lanes(), layout.words(), layout.frames(), layout.lanes(), layout.words(), frame
    );
    for f in 0..layout.frames() {
        for lane in 0..layout.lanes() {
            let Some(at) = layout.row_offset(f, lane) else {
                continue;
            };
            let row = &words[at / 8..at / 8 + layout.words()];
            if row.iter().all(|&w| w == 0) {
                // A row the graph cleared looks the same as one it never wrote;
                // `EMBER_TRACE_RECORD_ALL` prints both so "it wrote nothing here"
                // and "it zeroed this row" stay distinguishable.
                if std::env::var("EMBER_TRACE_RECORD_ALL").is_ok() {
                    serve_err!("[rec]   frame={f} slot={lane} byte_offset={at} zeroed");
                }
                continue;
            }
            serve_err!(
                "[rec]   frame={f} slot={lane} byte_offset={at} gen={} seq={} consumed={} generated={} token={} status={} err={} words={row:?}",
                row[0], row[1], row[2], row[3], row.get(4).copied().unwrap_or(-1),
                row.get(5).copied().unwrap_or(0), row.get(6).copied().unwrap_or(0)
            );
        }
    }
    Ok(())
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
fn record_row_at(
    s: &Session,
    frame: Option<usize>,
    slot: i64,
) -> Result<(&ember_core::plan::Allocation, u64, usize)> {
    let layout = record_layout(&s.plan).ok_or_else(|| {
        anyhow::anyhow!("completion_records has no declared [frames, lanes, words] shape")
    })?;
    let (dev, off) = ember_core::RequestFrame::address(&s.dir, "completion_records")
        .ok_or_else(|| anyhow::anyhow!("completion_records has no device backing"))?;
    let alloc = s
        .plan
        .allocations
        .iter()
        .find(|a| a.name == dev)
        .ok_or_else(|| anyhow::anyhow!("unknown allocation {dev}"))?;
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
    Ok((alloc, off + row as u64, row))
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
    let (alloc, off, row) = record_row_at(s, frame, slot)?;
    if std::env::var("EMBER_TRACE_RECORD").is_ok() {
        let frame = frame.map_or_else(|| "live".to_string(), |frame| frame.to_string());
        dump_records(s, &format!("read_record_header slot={slot} frame={frame}"))?;
    }
    let layout = record_layout(&s.plan).ok_or_else(|| {
        anyhow::anyhow!("completion_records has no declared [frames, lanes, words] shape")
    })?;
    let want = record_header_bytes(layout.words(), row, layout.table_bytes());
    let mut raw = vec![0u8; want];
    s.cuda.copy_dtoh(&mut raw, alloc.va + off)?;
    let one_row = RecordLayout::from_shape(&[layout.words() as u64]).ok_or_else(|| {
        anyhow::anyhow!("completion record row shape {} is invalid", layout.words())
    })?;
    Ok(ember_core::completion::read_header(&raw, &one_row, 0, 0)?)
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
    let layout = record_layout(&s.plan).ok_or_else(|| {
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
    slot: i64,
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
            Err(error) => {
                if std::env::var("EMBER_TRACE_RECORD").is_ok() {
                    serve_err!("[rec] slot={slot} frame={candidate} header unreadable: {error}");
                }
                continue;
            }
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
    let layout = record_layout(&s.plan).ok_or_else(|| {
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
    let (alloc, off, _row) = record_row_at(s, frame, slot)?;
    let layout = record_layout(&s.plan).ok_or_else(|| {
        anyhow::anyhow!("completion_records has no declared [frames, lanes, words] shape")
    })?;
    require_completion_table_capacity(s, &layout)?;
    if std::env::var("EMBER_TRACE_RECORD").is_ok() {
        dump_records(s, &format!("read_completion_record slot={slot}"))?;
    }
    let mut raw = vec![0u8; layout.row_bytes()];
    s.cuda.copy_dtoh(&mut raw, alloc.va + off)?;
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
    let (dev, off) = ember_core::RequestFrame::address(&s.dir, name)?;
    let a = s.plan.allocations.iter().find(|a| a.name == dev)?;
    Some(a.va + off)
}

/// Serve the Engram rows the previous launch asked for, the way the publisher's host
/// reader does: the graph's producer publishes row ids into `ple_hashes`, the reader
/// fetches those rows from the package's two planes and writes each one into the row
/// cache at its own offset (`row * 1280` weights, `row * 160` scales - the geometry
///  measured: 4,096 rows, 1,280 B + 160 B, and `ple_weights`/`ple_scales` are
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
    let Some(hash_va) = buffer_va(s, "ple_hashes") else {
        if std::env::var("EMBER_TRACE_PLE").is_ok() {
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
    let mut hb = vec![0u8; width.max(1) * heads * 8];
    if std::env::var("EMBER_TRACE_PLE").is_ok() {
        serve_err!(
            "[trace] ple: reading mailbox at {hash_va:#x} ({} B)",
            hb.len()
        );
    }
    s.cuda.copy_dtoh(&mut hb, hash_va)?;
    if std::env::var("EMBER_TRACE_PLE").is_ok() {
        serve_err!("[trace] ple: mailbox read");
    }
    let ids: Vec<u64> = hb
        .chunks_exact(8)
        .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
        .filter(|&v| v != 0)
        .collect();
    if ids.is_empty() {
        if std::env::var("EMBER_TRACE_PLE").is_ok() {
            serve_out!("[    OK    ] Ple.     mailbox empty (nothing asked)");
        }
        return Ok(0);
    }
    let (wb, sb) = table.row_geometry();
    let rows = table.rows_for_keys(&ids);
    for id in &rows {
        let (w, sc) = table.fetch_rows(&mut s.pkg, &[vec![*id]])?;
        s.cuda.copy_htod(w_va + id * wb, &w)?;
        s.cuda.copy_htod(s_va + id * sb, &sc)?;
    }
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

    /// The locked bytes at `offset..offset+len`.
    pub(crate) fn get(&self, offset: usize, len: usize) -> &[u8] {
        &self.pinned.as_slice()[offset..offset + len]
    }
}

pub(crate) fn staging_va(
    w: &ember_core::FrameWrite,
    plan: &ember_core::LoadPlan,
    dir: &ember_core::Directory,
) -> Result<u64> {
    // The input-diff probe (`EMBER_DUMP_STAGE`) keeps the cumulative host image
    // of every buffer at the one seam every staging copy goes through. Off by
    // default; it never changes the address or the bytes written.
    if crate::stage_dump::enabled() {
        crate::stage_dump::record(plan, std::slice::from_ref(&w));
    }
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
            let Some((dev, off)) = ember_core::RequestFrame::address(dir, &w.buffer) else {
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
/// sixteen-slot package, so a sample into slot 1 would write past it. packager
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
        Some(at) if s.cuda.copy_dtoh(&mut raw, at).is_ok() => i64::from_le_bytes(raw),
        _ => -1,
    }
}

/// Device address of one slot's `request_pending_token` word, or `None` when
/// the package has no such row ([`read_pending`] then answers `-1`).
pub(crate) fn pending_word_address(s: &Session, slot: i64) -> Option<u64> {
    let name = "request_pending_token";
    let buffer = s.plan.buffers.iter().find(|b| b.name == name)?;
    let at = pending_row_offset(&buffer.shape, slot)?;
    Some(buffer_va(s, name)? + at)
}

/// Byte offset of one slot's word in a per-slot int64 array, or `None` when the slot is
/// outside the capacity the package declares. The array is `[slots]`, so the stride is
/// the element, and a slot the package does not have must read nothing - not row 0,
/// which belongs to a different request.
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

/// Tokens this launch emitted, from the ABI3 record's vector: field 8 is the
/// emitted count and fields 16.. hold the ids, unused entries being -1
/// (`helios/manifest.md`). A speculative launch can publish several tokens; a
/// prefill or snapshot publishes at most one, which the scalar field already
/// carries.
pub(crate) fn read_record_tokens(s: &Session, slot: i64) -> Result<Vec<u32>> {
    // The record's width is the package's: a reference-packed package declares
    // `completion_records` as `[2, lanes, 8]` - the header only - while a packager
    // walk declares 24 words and an ABI-6 package declares `16 + T` for its own
    // `completion_token_capacity`, both appending a token vector. Reading the vector
    // fields out of a narrower record reads the next lane's header, so the answer
    // comes back empty with no error at all.
    if std::env::var("EMBER_TRACE_RECORD").is_ok() {
        dump_records(s, &format!("read_record_tokens slot={slot}"))?;
    }
    let record_words = record_layout(&s.plan)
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
        if std::env::var("EMBER_TRACE_TOKENS").is_ok() {
            serve_err!(
                "[tok] slot={slot} record_words={record_words} no publication: the sampler \
                 fail-closed sentinel is still in the pending page"
            );
        }
        return Ok(Vec::new());
    };
    if std::env::var("EMBER_TRACE_TOKENS").is_ok() {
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

/// The whole `request_pending_token` page, copied once.
///
/// The page is one int64 per slot (`[slots]`). A package that does not declare
/// the buffer, or whose copy fails, yields no page: every slot then reads the
/// fail-closed `-1` that [`read_pending`] returns for the same conditions.
///
/// Serving's batched drain snapshots this page before it enqueues the next
/// prefetched step, because a status-2 row may carry its terminal id only here
/// and the prefetch can overwrite the page.
pub(crate) fn read_pending_page(s: &Session) -> Vec<i64> {
    let Some(buffer) = s
        .plan
        .buffers
        .iter()
        .find(|b| b.name == "request_pending_token")
    else {
        return Vec::new();
    };
    let Ok(slots) = usize::try_from(buffer.shape.first().copied().unwrap_or(0)) else {
        return Vec::new();
    };
    let Some(bytes) = slots.checked_mul(8).filter(|bytes| *bytes > 0) else {
        return Vec::new();
    };
    let Some((dev, off)) = ember_core::RequestFrame::address(&s.dir, "request_pending_token")
    else {
        return Vec::new();
    };
    let Some(alloc) = s.plan.allocations.iter().find(|a| a.name == dev) else {
        return Vec::new();
    };
    let mut raw = vec![0u8; bytes];
    if s.cuda.copy_dtoh(&mut raw, alloc.va + off).is_err() {
        return Vec::new();
    }
    raw.chunks_exact(8)
        .map(|word| i64::from_le_bytes(word.try_into().expect("eight bytes")))
        .collect()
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
    let emitted = w.get(8).copied().unwrap_or(0).clamp(0, 8) as usize;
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
mod layout;
mod mtp_admission;
mod prefill;
mod settle;
pub(crate) use self::cache::*;
pub(crate) use self::clear::*;
pub(crate) use self::construction::*;
pub(crate) use self::graph::*;
pub(crate) use self::layout::*;
pub(crate) use self::mtp_admission::*;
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
// CLI-seam tests for the multi-rank guard: removing the
// `refuse_multi_rank` call from `prepare_session_with` must fail these, while
// the green suites stay silent about it.
#[rustfmt::skip]
#[cfg(test)]
mod rank_guard_tests;

// CLI-seam tests for serving-path verification:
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
mod load_progress_tests;

#[rustfmt::skip]
#[cfg(test)]
mod kv_clear_tests;

#[rustfmt::skip]
#[cfg(test)]
mod round_upload_arena_tests;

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
        let exact = |index: usize| {
            Ok(match index {
                0 => Some((0, 8)),
                1 => Some((8, 8)),
                2 => Some((16, 128)),
                _ => None,
            })
        };
        assert!(check_kernel_abi(&signed, "module-1", "kernel_a", exact).is_ok());

        let short = |index: usize| {
            Ok(match index {
                0 => Some((0, 8)),
                1 => Some((8, 8)),
                2 => Some((16, 64)),
                _ => None,
            })
        };
        let error = check_kernel_abi(&signed, "module-1", "kernel_a", short).unwrap_err();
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

        let absent = |index: usize| {
            Ok(match index {
                0 => Some((0, 8)),
                _ => None,
            })
        };
        let error = check_kernel_abi(&signed, "module-1", "kernel_a", absent).unwrap_err();
        assert!(error.to_string().contains("no parameter 1"), "{error}");

        let extra = |index: usize| {
            Ok(match index {
                0 => Some((0, 8)),
                1 => Some((8, 8)),
                2 => Some((16, 128)),
                3 => Some((144, 8)),
                _ => None,
            })
        };
        let error = check_kernel_abi(&signed, "module-1", "kernel_a", extra).unwrap_err();
        assert!(error.to_string().contains("more than"), "{error}");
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

    /// Row 18: the unbacked-byte pass is unconditional. `EMBER_ZERO_ONLY` only
    /// narrows it when `EMBER_ZERO_SCRATCH` is on, so a stray value in the
    /// environment cannot silently skip the clear on a normal boot.
    #[test]
    fn the_unbacked_byte_pass_covers_every_allocation_by_default() {
        assert_eq!(zero_scope(false, None), None);
        assert_eq!(zero_scope(false, Some("weights".into())), None);
        assert_eq!(
            zero_scope(true, Some("weights".into())),
            Some("weights".into())
        );
        assert_eq!(zero_scope(true, None), None);
    }
}
