//! Boot-time residency for the Engram weight planes.
//!
//! `ember_core::engram::EngramBootSources::open` plans the boot's warm; the
//! boot installs it as soon as the row sources open, before the catalogue seed
//! and before the front accepts, and the pass is background work from then on.
//! This module is the one process-wide place the plan is turned into a thread,
//! and the one place `/metrics` and `/health` read the pass's counters from.
//!
//! **One pass per mapping, not one pass per call.** A process serves every
//! rank in it (`serve()` is re-entered per rank over the same package), and
//! each rank opens its own `mmap` of the same package shard. Page-table
//! entries belong to the mapping, so each rank's pass is real work even when
//! the page cache is shared. `start` therefore keeps the passes it launched
//! and skips only a repeated plan over the **same mapping**; a `--gpus` world
//! runs one pass per rank. The page lock is the exception: `mlock` pins the
//! page-cache pages, so when ranks map the same file extent only the first
//! rank's pass locks it and the others log `page lock shared` with its rank.
//!
//! The warm never gates a request (see `ember_core::engram::resident`):
//! `/health` 200 means the service is ready, and `engram_warm.state` names
//! `warming` until the pass finishes. Boot logs one line when the pass starts,
//! one per ~10 s of progress, and one with the result; a skipped warm logs why
//! it was skipped and no series exist for it beyond the state token.

use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use ember_core::engram::resident::{
    NodeMemory, PageLock, RehomeBudget, RehomeLedger, ResidentSnapshot, WarmState,
};
use ember_core::engram::{EngramResidentWarm, WarmPlan};

/// Where the warm runs under Engram NUMA placement: the cards' common NUMA
/// node and that node's CPUs this process may use (never empty).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct EngramTarget {
    /// The node every card sits on.
    pub(crate) node: u32,
    /// The node's CPUs ∩ the process's allowed CPUs, ascending.
    pub(crate) cpus: Vec<usize>,
}

/// The placement every pass of this process applies, set once at boot before
/// any rank calls [`start`]. Explicitly disabling placement or failing to
/// resolve a single node leaves the warm thread where it is.
static TARGET: OnceLock<Option<(EngramTarget, RehomeBudget)>> = OnceLock::new();

/// Record the boot's Engram placement. The first call wins: a `--gpus` world
/// resolves it once for every card, and the ranks' own boots must not
/// replace it with a one-card view.
pub(crate) fn set_placement(target: Option<(EngramTarget, RehomeBudget)>) {
    let _ = TARGET.set(target);
}

/// Whether Engram NUMA placement resolved a target. The overflow host rows pin
/// after the warm only then: with no target the warm reads pages wherever they
/// are, so deferring the pin would buy nothing.
pub(crate) fn placement_active() -> bool {
    TARGET.get().is_some_and(Option::is_some)
}

/// The node reading every pass's re-home draws one budget from, read by the
/// first pass to reach [`place`]. Passes run concurrently, one per rank; each
/// reading the node itself would claim the whole room. A failed read is kept
/// too, so every pass warns and skips the re-home instead of retrying.
static LEDGER: OnceLock<Result<RehomeLedger, String>> = OnceLock::new();

/// Signalled when a pass thread ends, so [`wait_warm_end`] wakes without a
/// polling loop. The mutex guards nothing but the hand-off: a waiter checks
/// the passes' states while holding it, and an ending pass takes it before
/// notifying, so an end between the check and the wait is never lost.
static PASS_END: (Mutex<()>, Condvar) = (Mutex::new(()), Condvar::new());

/// Notifies [`PASS_END`] when the pass thread ends, by return or by unwind,
/// so a waiter never sleeps out its timeout on a pass that already stopped.
struct PassEndSignal;

impl Drop for PassEndSignal {
    fn drop(&mut self) {
        let _guard = PASS_END
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        PASS_END.1.notify_all();
    }
}

/// Block until every installed pass reached a terminal state, or `timeout`.
///
/// Returns `true` at once when nothing is installed, when no pass was
/// planned (absent or skipped warm), or when every pass already ended;
/// `false` when `timeout` passed with a pass still running. A pass that was
/// installed but has not started yet counts as running. Call it after this
/// rank's own [`start`]: another rank may not have installed its pass yet, so
/// the wait covers the passes installed so far plus any installed while it
/// waits, not a sibling rank's pass installed after it returns.
pub(crate) fn wait_warm_end(timeout: Duration) -> bool {
    wait_passes_end(INSTALLED.get(), timeout)
}

/// [`wait_warm_end`] over an explicit install, so a test can wait on its own
/// passes rather than on whatever another test installed process-wide.
fn wait_passes_end(installed: Option<&Mutex<Installed>>, timeout: Duration) -> bool {
    let deadline = Instant::now() + timeout;
    let mut guard = PASS_END
        .0
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    loop {
        let running = installed.is_some_and(|installed| {
            installed
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .passes
                .iter()
                .any(|pass| pass.published_snapshot().state == WarmState::Running)
        });
        if !running {
            return true;
        }
        let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
            return false;
        };
        if remaining.is_zero() {
            return false;
        }
        guard = PASS_END
            .1
            .wait_timeout(guard, remaining)
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .0;
    }
}

/// The pass's numbers as `/metrics` and `/health` render them.
///
/// `Default` is the inactive view: a boot with no Engram row source, or one
/// whose `start` has not run yet, must emit no `ember_engram_resident_*`
/// series at all. `active` is true for a planned pass and for a skipped one
/// (`state` then names the skip), so a scrape can tell "not warming" from
/// "warming" without inventing a series for a boot that has no row source.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct EngramResidentCounters {
    /// Whether the boot has a residency series at all.
    pub active: bool,
    /// `running`, `done`, `unsettled`, `cancelled`, `failed`, or a
    /// `skipped-*` token.
    pub state: &'static str,
    /// Bytes the warm pass covers (zero unless planned).
    pub total_bytes: u64,
    /// Bytes the pass has read so far.
    pub warmed_bytes: u64,
    /// Bytes of the mapping the page cache holds now.
    pub resident_bytes: u64,
    /// Bytes `mlock` holds.
    pub locked_bytes: u64,
    /// Settle-gate rounds that re-populated an evicted window (the most any
    /// one pass needed).
    pub settle_rounds: u64,
    /// Bytes the settle gate re-populated before `done`.
    pub rewarmed_bytes: u64,
    /// Bytes of windows still holding an evicted page after the gate. Zero
    /// on a `done` view; nonzero on an `unsettled` one.
    pub unsettled_bytes: u64,
}

/// What every rank's `start` installed, for the process's lifetime.
///
/// `passes` holds one warm per distinct mapping: a tensor-parallel boot maps
/// one shard per rank, and each mapping needs its own page-table entries.
/// `skipped` names why an active boot does not warm, and is `None` when there
/// is nothing to warm. The fields and type are `pub(crate)` so the `/metrics`
/// test can render a skipped view without an environment.
#[derive(Default, Clone)]
pub(crate) struct Installed {
    pub(crate) passes: Vec<Arc<EngramResidentWarm>>,
    pub(crate) skipped: Option<&'static str>,
    pub(crate) active: bool,
}

/// The process-wide install. The mutex serializes the ranks' starts; a rank
/// whose extents are already covered adds nothing.
static INSTALLED: OnceLock<Mutex<Installed>> = OnceLock::new();

/// Install the boot's warm plan and launch the pass.
///
/// Called once per rank when the boot opens its row sources, before the
/// catalogue seed and the front thread, so the first `/health` 200 already
/// reports the pass. The install only spawns the worker; it does not delay the
/// boot. Each call logs its own mapping — the bytes differ per rank — and only
/// a repeated plan over the same mapping returns without launching anything.
pub(crate) fn start(plan: WarmPlan) {
    let installed = INSTALLED.get_or_init(|| Mutex::new(Installed::default()));
    let mut installed = installed
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    match plan {
        WarmPlan::Absent => {}
        WarmPlan::Skipped(reason) => {
            if !installed.active {
                serve_out!(
                    "[  NOTE  ] Engram resident.  warm skipped ({})",
                    skipped_sentence(reason)
                );
            }
            installed.active = true;
            installed.skipped.get_or_insert(reason);
        }
        WarmPlan::Planned(warm) => {
            if warm.shares_lock_owner_mapping() {
                // Another rank's `PageLock::On` pass already warms and locks
                // this exact `Arc<MappedPlane>`; skipping here avoids spawning
                // a duplicate pass and prevents a `Shared` pass that arrives
                // first from shadowing the owner under `covers()`.
                return;
            }
            installed.active = true;
            if installed.passes.iter().any(|pass| pass.covers(&warm)) {
                // This plan is the same mapping an installed pass already
                // warms; a second populate would install the same PTEs again.
                return;
            }
            let warm = Arc::new(warm);
            log_start(&warm);
            if !spawn_pass(&warm) {
                // The pass never runs, so reporting `running` would leave
                // `/health` at `warming` forever and the runbook's wait for
                // `done`/`off` would never end.
                installed.skipped.get_or_insert("spawn-failed");
                return;
            }
            installed.passes.push(warm);
        }
    }
}

/// The one line that says what this shard's pass will read.
fn log_start(warm: &EngramResidentWarm) {
    let policy = warm.policy();
    serve_out!(
        "[    OK    ] Engram resident.  warming {:.2} GiB over {} table(s) at {}",
        ember_core::LoadPlan::gib(warm.total_bytes()),
        warm.planes(),
        policy.budget_label()
    );
    match policy.page_lock {
        PageLock::Refused(reason) => serve_err!(
            "[  warn  ] Engram resident.  page lock refused ({}); the warm runs unlocked",
            reason
        ),
        PageLock::On => serve_out!(
            "[  NOTE  ] Engram resident.  page lock on; the pass pins each plane as it reads it"
        ),
        PageLock::Shared { rank } => serve_out!(
            "[  NOTE  ] Engram resident.  page lock shared: the same file pages are already \
             locked by rank {rank}'s pass; this pass locks nothing"
        ),
        PageLock::Off | PageLock::Requested => {}
    }
}

#[cfg(test)]
type PassGate = (std::sync::mpsc::Receiver<()>, std::sync::mpsc::Sender<()>);

#[cfg(test)]
thread_local! {
    static NEXT_PASS_GATE: std::cell::Cell<Option<PassGate>> = const { std::cell::Cell::new(None) };
}

/// Hold the next worker started by this test thread. Release it after the
/// health probe and wait for it to finish with the fixture's plane files.
#[cfg(test)]
pub(crate) fn hold_next_pass() -> impl FnOnce() {
    let (release, wait) = std::sync::mpsc::channel();
    let (done, finished) = std::sync::mpsc::channel();
    NEXT_PASS_GATE.with(|slot| assert!(slot.replace(Some((wait, done))).is_none()));
    move || {
        release
            .send(())
            .expect("warm worker waiting for health probe");
        finished
            .recv_timeout(std::time::Duration::from_secs(30))
            .expect("warm worker completed");
    }
}

/// Move the calling pass thread onto the cards' node and re-home the plane
/// windows cached off it, before `run` walks the planes.
///
/// The pin comes first and covers the walk's scoped workers too (they inherit
/// the mask), so every page the walk reads back from disk is first-touched on
/// `target.node`. Each step that fails is one warning and leaves the rest of
/// the pass as it is today: an unpinned thread skips the re-home, since a page
/// dropped and re-read off-node would land no closer.
fn place(worker: &EngramResidentWarm, target: &EngramTarget, budget: RehomeBudget) {
    let node = target.node;
    if let Err(error) = crate::serve::placement::set_affinity(0, &target.cpus) {
        serve_err!(
            "[  warn  ] Engram placement.  warm thread left unpinned: sched_setaffinity({}): \
             {error}; no re-home",
            crate::serve::placement::format_cpulist(&target.cpus)
        );
        return;
    }
    if let PageLock::Shared { rank } = worker.policy().page_lock {
        // The owner pass re-homes the shared file pages; this one never walks.
        serve_out!(
            "[  NOTE  ] Engram placement.  re-home left to rank {rank}'s pass (page lock shared)"
        );
        return;
    }
    let ledger =
        match LEDGER.get_or_init(|| NodeMemory::read(node).map(|m| RehomeLedger::new(m, budget))) {
            Ok(ledger) => ledger,
            Err(error) => {
                serve_err!("[  warn  ] Engram placement.  no re-home onto node {node}: {error}");
                return;
            }
        };
    match worker.rehome(ledger) {
        Ok(report) => {
            let gib = ember_core::LoadPlan::gib;
            serve_out!(
                "[    OK    ] Engram placement.  re-home onto node {node}: {:.2} GiB cached \
                 ({:.2} on node, {:.2} off); dropped {:.2} GiB in {}/{} window(s) holding \
                 {:.2} GiB off-node; {budget:?} pass allowance {:.2} GiB, {:.2} GiB \
                 charged over all passes (MemFree {:.2} GiB, zone_reclaim_mode {}); {:.1} s",
                gib(report.cached_bytes),
                gib(report.on_node_bytes),
                gib(report.off_node_bytes),
                gib(report.dropped_bytes),
                report.selected_windows,
                report.windows,
                gib(report.selected_off_node_bytes),
                gib(report.budget_bytes),
                gib(report.ledger_spent_bytes),
                gib(report.mem_free),
                report.zone_reclaim_mode,
                report.elapsed.as_secs_f64()
            );
        }
        Err(error) => {
            serve_err!("[  warn  ] Engram placement.  re-home onto node {node} failed: {error}");
        }
    }
}

/// Launch the pass on its own thread. A thread the OS refuses returns `false`;
/// the caller records `spawn-failed` so `/health` says `off` instead of
/// `warming` forever.
fn spawn_pass(warm: &Arc<EngramResidentWarm>) -> bool {
    let worker = Arc::clone(warm);
    #[cfg(test)]
    let gate = NEXT_PASS_GATE.with(std::cell::Cell::take);
    let spawned = std::thread::Builder::new()
        .name("ember-engram-warm".to_string())
        .spawn(move || {
            let _end = PassEndSignal;
            #[cfg(test)]
            if let Some((wait, _)) = &gate {
                if wait.recv().is_err() {
                    return; // The probing test unwound.
                }
            }
            if let Some((target, budget)) = TARGET.get().and_then(Option::as_ref) {
                place(&worker, target, *budget);
            }
            let report = worker.run(|snapshot| {
                if snapshot.state != WarmState::Running {
                    // `run`'s final call: the result line below is the one
                    // line for it, so the pass does not print it twice.
                    return;
                }
                serve_out!(
                    "[  note  ] Engram resident.  {:.2} of {:.2} GiB warmed; {:.2} GiB resident, \
                     {:.2} GiB locked",
                    ember_core::LoadPlan::gib(snapshot.warmed_bytes),
                    ember_core::LoadPlan::gib(snapshot.total_bytes),
                    ember_core::LoadPlan::gib(snapshot.resident_bytes),
                    ember_core::LoadPlan::gib(snapshot.locked_bytes)
                );
            });
            let seconds = report.elapsed.as_secs_f64();
            let mib_per_second = if seconds > 0.0 {
                report.snapshot.warmed_bytes as f64 / (1024.0 * 1024.0) / seconds
            } else {
                0.0
            };
            serve_out!(
                "[    OK    ] Engram resident.  warm {} in {:.1} s ({:.0} MiB/s mean); \
                 {:.2} GiB resident, {:.2} GiB locked; settle {} round(s), {:.2} GiB \
                 re-warmed, {:.2} GiB unsettled",
                report.snapshot.state.label(),
                seconds,
                mib_per_second,
                ember_core::LoadPlan::gib(report.snapshot.resident_bytes),
                ember_core::LoadPlan::gib(report.snapshot.locked_bytes),
                report.snapshot.settle_rounds,
                ember_core::LoadPlan::gib(report.snapshot.rewarmed_bytes),
                ember_core::LoadPlan::gib(report.snapshot.unsettled_bytes)
            );
            if report.snapshot.unsettled_bytes != 0 {
                serve_err!(
                    "[  warn  ] Engram resident.  {:.2} GiB still evicted after {} settle \
                     round(s); the first requests that hash to it take major faults",
                    ember_core::LoadPlan::gib(report.snapshot.unsettled_bytes),
                    report.snapshot.settle_rounds
                );
            }
            if let Some(error) = &report.lock_error {
                serve_err!("[  warn  ] Engram resident.  page lock stopped: {error}");
            }
            if let Some(error) = &report.error {
                serve_err!("[  warn  ] Engram resident.  warm failed: {error}");
            }
            #[cfg(test)]
            if let Some((_, done)) = gate {
                let _ = done.send(());
            }
        });
    if let Err(error) = spawned {
        serve_err!(
            "[  warn  ] Engram resident.  warm thread not started ({error}); the pass never runs"
        );
        return false;
    }
    true
}

/// The pass's counters for `/metrics`, with a live residency sample.
///
/// `Default` (inactive) before [`start`] runs, so a static or Engram-less boot
/// renders no residency series. A scrape may walk the mappings; `/health` must
/// not, and calls [`published_counters`] instead.
pub(crate) fn counters() -> EngramResidentCounters {
    INSTALLED
        .get()
        .map_or_else(EngramResidentCounters::default, |installed| {
            // Clone the pass handles under the lock and drop it before
            // `view_live` samples the mappings: `mincore` can take thousands
            // of probes, and a scrape must not block another rank's `start`.
            let installed = installed
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone();
            view_live(&installed)
        })
}

/// The pass's counters for `/health`, from the last published sample.
///
/// A liveness probe is answered on the poll front's own thread, so it must not
/// walk a mapped plane's page tables: the dispatch thread's catalogue seed
/// maps and instantiates graphs in the same process, and under that work the
/// walk stalled `/health` for 16.369 s during the deferred pass
/// (`MTPFIRSTTOK GPU 4`, david/ember#603 c33254). `state` stays live because
/// the pass stores it; only `resident_bytes` is as of the last report.
pub(crate) fn published_counters() -> EngramResidentCounters {
    INSTALLED
        .get()
        .map_or_else(EngramResidentCounters::default, |installed| {
            let installed = installed
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone();
            view(&installed)
        })
}

/// Ask every installed pass to stop at its next chunk boundary. Called on the
/// SIGINT path: the worker is detached, so without this a shutdown would leave
/// it reading a plane until the process exits.
pub(crate) fn cancel_all() {
    let Some(installed) = INSTALLED.get() else {
        return;
    };
    let passes = installed
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .passes
        .clone();
    for pass in passes {
        pass.cancel();
    }
}

/// The `/health` `engram_warm.state` token.
///
/// `/health` answers one of four states, not the metrics tokens: `warming`
/// while any installed pass is still reading, `done` once every pass finished
/// with every page resident, `unsettled` when every pass finished but one
/// still had evicted pages after its settle gate (the first requests that
/// hash to them take major faults; `unsettled_bytes` says how many), and
/// `off` when no pass is warming this boot (no Engram row source, a skipped
/// plan, a pass that stopped, or a warm thread the OS refused). The
/// distinction between a skipped and a stopped pass stays in `/metrics`,
/// where the exact reason has a series.
pub(crate) fn health_state(resident: EngramResidentCounters) -> &'static str {
    match resident.state {
        "running" => "warming",
        "done" => "done",
        "unsettled" => "unsettled",
        _ => "off",
    }
}

/// The `/health` `engram_warm` object.
///
/// `resident_bytes` is sampled from the mapping the request path reads, so a
/// warm that is still paging says so even before its own read counter
/// advances; `unsettled_bytes` is what the settle gates left evicted, so a
/// client can gate on it rather than on `state` alone.
pub(crate) fn health_object(resident: EngramResidentCounters) -> serde_json::Value {
    serde_json::json!({
        "state": health_state(resident),
        "resident_bytes": resident.resident_bytes,
        "total_bytes": resident.total_bytes,
        "unsettled_bytes": resident.unsettled_bytes,
    })
}

/// Append the residency series to a Prometheus `/metrics` document.
///
/// The pass is the one counter in this document that moves without a wave, so
/// the front appends this fragment to the snapshot it answers from instead of
/// serving the values the dispatch thread last rendered (`serve/front.rs`).
/// An inactive view appends nothing.
pub(crate) fn append_text(body: &mut String, resident: EngramResidentCounters) {
    if !resident.active {
        return;
    }
    use crate::protocols::{push_f64_fixed6_str, push_u64_str};
    body.reserve(1024);
    body.push_str(
        "# HELP ember_engram_resident_bytes Bytes of the mapped Engram weight planes the page cache holds.\n\
         # TYPE ember_engram_resident_bytes gauge\n\
         ember_engram_resident_bytes ",
    );
    push_u64_str(body, resident.resident_bytes);
    body.push_str(
        "\n# HELP ember_engram_resident_fraction Resident bytes over covered bytes, 0 when nothing is covered.\n\
         # TYPE ember_engram_resident_fraction gauge\n\
         ember_engram_resident_fraction ",
    );
    push_f64_fixed6_str(body, fraction(resident));
    body.push_str(
        "\n# HELP ember_engram_resident_total_bytes Bytes the boot's warm pass covers.\n\
         # TYPE ember_engram_resident_total_bytes gauge\n\
         ember_engram_resident_total_bytes ",
    );
    push_u64_str(body, resident.total_bytes);
    body.push_str(
        "\n# HELP ember_engram_resident_warmed_bytes_total Bytes the pass has read.\n\
         # TYPE ember_engram_resident_warmed_bytes_total counter\n\
         ember_engram_resident_warmed_bytes_total ",
    );
    push_u64_str(body, resident.warmed_bytes);
    body.push_str(
        "\n# HELP ember_engram_resident_locked_bytes Bytes `mlock` holds.\n\
         # TYPE ember_engram_resident_locked_bytes gauge\n\
         ember_engram_resident_locked_bytes ",
    );
    push_u64_str(body, resident.locked_bytes);
    body.push_str(
        "\n# HELP ember_engram_resident_settle_rounds Settle-gate rounds that re-populated an evicted window before done.\n\
         # TYPE ember_engram_resident_settle_rounds gauge\n\
         ember_engram_resident_settle_rounds ",
    );
    push_u64_str(body, resident.settle_rounds);
    body.push_str(
        "\n# HELP ember_engram_resident_rewarmed_bytes_total Bytes the settle gate re-populated before done.\n\
         # TYPE ember_engram_resident_rewarmed_bytes_total counter\n\
         ember_engram_resident_rewarmed_bytes_total ",
    );
    push_u64_str(body, resident.rewarmed_bytes);
    body.push_str(
        "\n# HELP ember_engram_resident_unsettled_bytes Bytes of plane windows still holding an evicted page after the settle gate.\n\
         # TYPE ember_engram_resident_unsettled_bytes gauge\n\
         ember_engram_resident_unsettled_bytes ",
    );
    push_u64_str(body, resident.unsettled_bytes);
    body.push_str(
        "\n# HELP ember_engram_resident_done Whether every pass finished with every page resident (1) or not (0).\n\
         # TYPE ember_engram_resident_done gauge\n\
         ember_engram_resident_done ",
    );
    body.push(if resident.state == "done" { '1' } else { '0' });
    body.push_str(
        "\n# HELP ember_engram_resident_state The pass's state, one series per state.\n\
         # TYPE ember_engram_resident_state gauge\n\
         ember_engram_resident_state{state=\"",
    );
    body.push_str(resident.state);
    body.push_str(
        "\"} 1\n# HELP ember_engram_warm The `/health` Engram warm state, one series per state.\n\
         # TYPE ember_engram_warm gauge\n\
         ember_engram_warm{state=\"",
    );
    body.push_str(health_state(resident));
    body.push_str("\"} 1\n");
}

/// Append the residency series directly onto a compact JSON object buffer
/// whose closing `}` has not yet been written (zero DOM re-parse).
///
/// The emitted keys, values, and order match [`insert_json`] byte-for-byte.
pub(crate) fn append_json_fields(
    out: &mut String,
    has_existing_fields: bool,
    resident: EngramResidentCounters,
) {
    if !resident.active {
        return;
    }
    use crate::protocols::{push_json_f64_str, push_json_str_body, push_u64_str};
    out.reserve(512);
    if has_existing_fields {
        out.push(',');
    }
    out.push_str("\"ember_engram_resident_bytes\":");
    push_u64_str(out, resident.resident_bytes);
    out.push_str(",\"ember_engram_resident_fraction\":");
    push_json_f64_str(out, fraction(resident));
    out.push_str(",\"ember_engram_resident_total_bytes\":");
    push_u64_str(out, resident.total_bytes);
    out.push_str(",\"ember_engram_resident_warmed_bytes_total\":");
    push_u64_str(out, resident.warmed_bytes);
    out.push_str(",\"ember_engram_resident_locked_bytes\":");
    push_u64_str(out, resident.locked_bytes);
    out.push_str(",\"ember_engram_resident_settle_rounds\":");
    push_u64_str(out, resident.settle_rounds);
    out.push_str(",\"ember_engram_resident_rewarmed_bytes_total\":");
    push_u64_str(out, resident.rewarmed_bytes);
    out.push_str(",\"ember_engram_resident_unsettled_bytes\":");
    push_u64_str(out, resident.unsettled_bytes);
    out.push_str(",\"ember_engram_resident_done\":");
    out.push(if resident.state == "done" { '1' } else { '0' });
    out.push_str(",\"ember_engram_resident_state{state=\\\"");
    push_json_str_body(out, resident.state);
    out.push_str("\\\"}\":1,\"ember_engram_warm{state=\\\"");
    push_json_str_body(out, health_state(resident));
    out.push_str("\\\"}\":1");
}

/// Insert the residency series into a JSON `/metrics` document.
pub(crate) fn insert_json(body: &mut serde_json::Value, resident: EngramResidentCounters) {
    if !resident.active {
        return;
    }
    body["ember_engram_resident_bytes"] = serde_json::json!(resident.resident_bytes);
    body["ember_engram_resident_fraction"] = serde_json::json!(fraction(resident));
    body["ember_engram_resident_total_bytes"] = serde_json::json!(resident.total_bytes);
    body["ember_engram_resident_warmed_bytes_total"] = serde_json::json!(resident.warmed_bytes);
    body["ember_engram_resident_locked_bytes"] = serde_json::json!(resident.locked_bytes);
    body["ember_engram_resident_settle_rounds"] = serde_json::json!(resident.settle_rounds);
    body["ember_engram_resident_rewarmed_bytes_total"] = serde_json::json!(resident.rewarmed_bytes);
    body["ember_engram_resident_unsettled_bytes"] = serde_json::json!(resident.unsettled_bytes);
    body["ember_engram_resident_done"] = serde_json::json!(u8::from(resident.state == "done"));
    body[format!(
        "ember_engram_resident_state{{state=\"{}\"}}",
        resident.state
    )] = serde_json::json!(1);
    body[format!("ember_engram_warm{{state=\"{}\"}}", health_state(resident))] =
        serde_json::json!(1);
}

/// Resident bytes over the bytes the pass covers, for the fraction gauge. A
/// boot with no plan renders no series; a skipped plan covers zero bytes, so
/// its fraction is zero rather than a division by zero.
fn fraction(resident: EngramResidentCounters) -> f64 {
    if resident.total_bytes == 0 {
        0.0
    } else {
        resident.resident_bytes as f64 / resident.total_bytes as f64
    }
}

/// Why a skipped warm was skipped, as the `/metrics` state token.
///
/// The reasons are `ember_core::engram::resident::plan`'s: `direct` (all
/// weight planes are on direct disk I/O, where page-cache pages cannot help),
/// `memory` (`MemAvailable` cannot hold the planes plus the reserve), or
/// `spawn-failed`. Anything else — including the `no-tables` token — means the
/// boot had nothing to warm.
fn skipped_state(reason: &'static str) -> &'static str {
    match reason {
        "direct" => "skipped-direct",
        "memory" => "skipped-memory",
        "spawn-failed" => "skipped-spawn-failed",
        _ => "skipped-no-tables",
    }
}

/// The boot-log sentence behind a skipped warm's reason.
fn skipped_sentence(reason: &'static str) -> &'static str {
    match reason {
        "direct" => {
            "weight planes are on the direct path, which bypasses the page cache \
                     (disk-placed or failed mapping)"
        }
        "memory" => "MemAvailable cannot hold the planes plus the warm's reserve",
        "spawn-failed" => "the warm thread could not be started",
        _ => "the boot opened no Engram tables to warm",
    }
}

/// The counters an installed plan reports from its published samples.
///
/// A boot that installed no plan (`Absent`) is inactive and renders nothing; a
/// skipped warm is active with its skip token and zero bytes; a planned pass
/// reads the sample it last stored, so an evicted page shows as a lower
/// resident number rather than a claim of progress, and answering the probe
/// costs no `mincore` walk.
pub(crate) fn view(installed: &Installed) -> EngramResidentCounters {
    view_with(installed, EngramResidentWarm::published_snapshot)
}

/// [`view`] with a live residency sample, for a `/metrics` scrape.
///
/// Every field the pass stores is read the same way; only the mapping walk
/// differs, and it is why this is not the `/health` path.
fn view_live(installed: &Installed) -> EngramResidentCounters {
    view_with(installed, EngramResidentWarm::snapshot)
}

fn view_with(
    installed: &Installed,
    snapshot: impl Fn(&EngramResidentWarm) -> ResidentSnapshot,
) -> EngramResidentCounters {
    if !installed.active {
        return EngramResidentCounters::default();
    }
    if installed.passes.is_empty() {
        return EngramResidentCounters {
            active: true,
            state: installed.skipped.map_or("skipped-no-tables", skipped_state),
            ..EngramResidentCounters::default()
        };
    }
    let mut counters = EngramResidentCounters {
        active: true,
        state: "done",
        ..EngramResidentCounters::default()
    };
    let mut world = WarmState::Done;
    for pass in &installed.passes {
        let snapshot = snapshot(pass);
        counters.total_bytes += snapshot.total_bytes;
        counters.warmed_bytes += snapshot.warmed_bytes;
        counters.resident_bytes += snapshot.resident_bytes;
        counters.locked_bytes += snapshot.locked_bytes;
        counters.settle_rounds = counters.settle_rounds.max(snapshot.settle_rounds);
        counters.rewarmed_bytes += snapshot.rewarmed_bytes;
        counters.unsettled_bytes += snapshot.unsettled_bytes;
        world = worse_state(world, snapshot.state);
    }
    counters.state = world.label();
    counters
}

/// The world's state token over two passes' states: a running pass keeps the
/// world `running`, then the worst terminal state wins (`failed`, then
/// `cancelled`, then `unsettled`), so the world is `done` only when every
/// pass is.
fn worse_state(a: WarmState, b: WarmState) -> WarmState {
    fn rank(state: WarmState) -> u8 {
        match state {
            WarmState::Done => 0,
            WarmState::Unsettled => 1,
            WarmState::Cancelled => 2,
            WarmState::Failed => 3,
            WarmState::Running => 4,
        }
    }
    if rank(b) > rank(a) {
        b
    } else {
        a
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The health tokens are a collapse of the metrics tokens, never a new
    /// state: warming is a running pass, done is a pass whose settle gate
    /// found every page resident, unsettled is one whose gate gave up with
    /// pages still evicted, and every boot that is not warming is off.
    #[test]
    fn health_states_collapse_the_metrics_tokens() {
        let running = EngramResidentCounters {
            active: true,
            state: "running",
            total_bytes: 2048,
            warmed_bytes: 1024,
            resident_bytes: 512,
            locked_bytes: 0,
            settle_rounds: 0,
            rewarmed_bytes: 0,
            unsettled_bytes: 0,
        };
        assert_eq!(health_state(running), "warming");
        assert_eq!(
            health_object(running),
            serde_json::json!({
                "state": "warming",
                "resident_bytes": 512,
                "total_bytes": 2048,
                "unsettled_bytes": 0,
            })
        );
        assert_eq!(
            health_state(EngramResidentCounters {
                active: true,
                state: "done",
                ..running
            }),
            "done"
        );
        let unsettled = EngramResidentCounters {
            state: "unsettled",
            warmed_bytes: 2048,
            resident_bytes: 1536,
            settle_rounds: 3,
            rewarmed_bytes: 1024,
            unsettled_bytes: 512,
            ..running
        };
        assert_eq!(
            health_object(unsettled),
            serde_json::json!({
                "state": "unsettled",
                "resident_bytes": 1536,
                "total_bytes": 2048,
                "unsettled_bytes": 512,
            })
        );
        let mut text = String::new();
        append_text(&mut text, unsettled);
        assert!(
            text.contains("\nember_engram_resident_done 0\n"),
            "an unsettled pass is not done: {text}"
        );
        assert!(text.contains("ember_engram_warm{state=\"unsettled\"} 1\n"));
        let mut json = serde_json::json!({});
        insert_json(&mut json, unsettled);
        assert_eq!(json["ember_engram_resident_done"], 0);
        assert_eq!(json["ember_engram_resident_unsettled_bytes"], 512);
        for state in [
            "failed",
            "cancelled",
            "skipped-off",
            "skipped-memory",
            "skipped-spawn-failed",
            "skipped-no-tables",
        ] {
            assert_eq!(
                health_state(EngramResidentCounters {
                    active: true,
                    state,
                    ..running
                }),
                "off",
                "{state}"
            );
        }
        assert_eq!(health_state(EngramResidentCounters::default()), "off");
    }

    /// A `--gpus` world is done only when every rank's pass is: one rank
    /// whose gate gave up makes the world unsettled, and a rank that is still
    /// reading, failed or was cancelled outranks that.
    #[test]
    fn the_world_state_is_its_worst_pass() {
        use WarmState::{Cancelled, Done, Failed, Running, Unsettled};
        let world = |states: &[WarmState]| {
            states
                .iter()
                .fold(Done, |world, &state| worse_state(world, state))
                .label()
        };
        assert_eq!(world(&[Done, Done, Done, Done]), "done");
        assert_eq!(world(&[Done, Unsettled, Done, Done]), "unsettled");
        assert_eq!(world(&[Unsettled, Cancelled, Done, Done]), "cancelled");
        assert_eq!(world(&[Cancelled, Failed, Unsettled, Done]), "failed");
        assert_eq!(world(&[Failed, Done, Running, Unsettled]), "running");
    }

    /// `/health` must answer from the pass's last published sample: a probe is
    /// a liveness check on the front thread, and the sample walks a page table
    /// per 1 MiB window of every mapped plane (up to 4,096 per plane). The
    /// dispatch thread's catalogue seed maps and instantiates graphs in the
    /// same process, which is exactly when that walk stalled GPU 4's `/health`
    /// for 16.369 s (`MTPFIRSTTOK GPU 4`, david/ember#603 c33254).
    ///
    /// The completed pass publishes zero for a sparse mapping. After filling
    /// the file, install a second pass over it that has never sampled: its
    /// first live scrape must walk the mapping regardless of the sample TTL,
    /// whereas the health view must still report zero.
    #[test]
    fn the_health_view_reads_the_published_sample_without_walking_the_mappings() {
        use ember_core::engram::resident::{EngramResidentWarm, PageLock, WarmPlane, WarmPolicy};
        use ember_core::engram::{PlaneRef, RowSource};
        use std::io::{Seek, SeekFrom, Write};

        const BYTES: u64 = 4 << 20;
        const WEIGHT_ROW: u64 = 16;
        const SCALE_ROW: u64 = 2;
        let dir = std::env::temp_dir().join(format!("engram-resident-view-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("test dir");
        let mapped_path = dir.join("mapped.bin");
        let rows = BYTES.div_ceil(WEIGHT_ROW);
        let mapped = std::fs::File::create(&mapped_path).expect("mapped plane");
        mapped
            .set_len(rows * (WEIGHT_ROW + SCALE_ROW))
            .expect("mapped plane length");
        drop(mapped);
        let source = RowSource::mapped(
            1,
            rows,
            WEIGHT_ROW,
            SCALE_ROW,
            PlaneRef {
                offset: 0,
                bytes: rows * WEIGHT_ROW,
            },
            PlaneRef {
                offset: rows * WEIGHT_ROW,
                bytes: rows * SCALE_ROW,
            },
            std::fs::File::open(&mapped_path).expect("open mapped plane"),
        )
        .expect("mapped source");
        let new_pass = || {
            EngramResidentWarm::new(
                vec![WarmPlane {
                    file: mapped_path.clone(),
                    offset: 0,
                    bytes: 0,
                    mapped: source.mapped_weights().expect("mapped weights"),
                }],
                WarmPolicy {
                    bytes_per_second: 0,
                    chunk_bytes: 4_096,
                    page_lock: PageLock::Off,
                },
            )
        };
        let warm = new_pass();
        // The pass covers no bytes, so the sample it publishes is the sparse
        // mapping's zero.
        let report = warm.run(|_| {});
        assert_eq!(report.snapshot.state, WarmState::Done, "{report:?}");
        assert_eq!(report.snapshot.resident_bytes, 0, "{report:?}");
        // Make a fresh sample see bytes the pass never published.
        let mut writer = std::fs::OpenOptions::new()
            .write(true)
            .open(&mapped_path)
            .expect("open mapped plane for writing");
        writer.seek(SeekFrom::Start(0)).expect("seek");
        writer
            .write_all(&vec![0x5Au8; BYTES as usize])
            .expect("write");
        writer.flush().expect("flush");
        drop(writer);
        let mut installed = Installed {
            passes: vec![Arc::new(warm)],
            skipped: None,
            active: true,
        };
        let published = view(&installed);
        assert_eq!(published.state, "done");
        assert_eq!(
            published.resident_bytes, 0,
            "the health view sampled the mapping instead of answering the last published value"
        );
        // A never-sampled pass has no cached sample to hide an accidental
        // mapping walk by `view`. Compare both paths on the very same pass.
        installed.passes[0] = Arc::new(new_pass());
        let published = view(&installed);
        assert_eq!(published.state, "running");
        assert_eq!(published.resident_bytes, 0);
        let fresh = view_live(&installed);
        assert_eq!(
            fresh.resident_bytes, BYTES,
            "the written mapping must be resident for the comparison to mean anything"
        );
        std::fs::remove_file(&mapped_path).ok();
    }

    #[test]
    fn append_json_fields_matches_insert_json_byte_for_byte() {
        let base_json = r#"{"ember_requests_total":7,"ember_decode_seconds":0.25}"#;
        for resident in [
            EngramResidentCounters::default(),
            EngramResidentCounters {
                active: true,
                state: "running",
                total_bytes: 2048,
                warmed_bytes: 1024,
                resident_bytes: 512,
                locked_bytes: 256,
                settle_rounds: 2,
                rewarmed_bytes: 128,
                unsettled_bytes: 64,
            },
            EngramResidentCounters {
                active: true,
                state: "done",
                total_bytes: 4096,
                warmed_bytes: 4096,
                resident_bytes: 4096,
                locked_bytes: 4096,
                settle_rounds: 0,
                rewarmed_bytes: 0,
                unsettled_bytes: 0,
            },
            EngramResidentCounters {
                active: true,
                state: "skipped-off",
                ..EngramResidentCounters::default()
            },
        ] {
            let mut val: serde_json::Value = serde_json::from_str(base_json).expect("parse");
            insert_json(&mut val, resident);
            let want = val.to_string();

            let mut got = base_json
                .strip_suffix('}')
                .expect("closing brace")
                .to_owned();
            append_json_fields(&mut got, true, resident);
            got.push('}');
            assert_eq!(got, want, "mismatch for resident={resident:?}");
        }
    }

    #[test]
    fn the_warm_end_wait_is_immediate_without_a_running_pass() {
        assert!(wait_passes_end(None, Duration::ZERO), "nothing installed");
        let skipped = Mutex::new(Installed {
            passes: Vec::new(),
            skipped: Some("memory"),
            active: true,
        });
        assert!(wait_passes_end(Some(&skipped), Duration::ZERO), "skipped");
    }

    /// A pass that has not started counts as running; its thread's end wakes
    /// the waiter well before the timeout.
    #[test]
    fn the_warm_end_wait_blocks_until_every_pass_ends() {
        use ember_core::engram::resident::{WarmPlane, WarmPolicy};
        use ember_core::engram::{PlaneRef, RowSource};

        let dir = std::env::temp_dir().join(format!("engram-warm-end-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("test dir");
        let path = dir.join("plane.bin");
        std::fs::write(&path, vec![0u8; 4_608]).expect("plane file");
        let source = RowSource::mapped(
            1,
            256,
            16,
            2,
            PlaneRef {
                offset: 0,
                bytes: 4_096,
            },
            PlaneRef {
                offset: 4_096,
                bytes: 512,
            },
            std::fs::File::open(&path).expect("open plane"),
        )
        .expect("mapped source");
        let warm = Arc::new(EngramResidentWarm::new(
            vec![WarmPlane {
                file: path.clone(),
                offset: 0,
                bytes: 0,
                mapped: source.mapped_weights().expect("mapped weights"),
            }],
            WarmPolicy {
                bytes_per_second: 0,
                chunk_bytes: 4_096,
                page_lock: PageLock::Off,
            },
        ));
        let installed = Mutex::new(Installed {
            passes: vec![Arc::clone(&warm)],
            skipped: None,
            active: true,
        });
        assert!(
            !wait_passes_end(Some(&installed), Duration::from_millis(20)),
            "a pass that has not run is still running"
        );
        let pass = std::thread::spawn(move || {
            let _end = PassEndSignal;
            std::thread::sleep(Duration::from_millis(50));
            warm.run(|_| {});
        });
        let started = Instant::now();
        assert!(wait_passes_end(Some(&installed), Duration::from_secs(30)));
        assert!(started.elapsed() < Duration::from_secs(10));
        pass.join().expect("pass thread");
        std::fs::remove_dir_all(&dir).ok();
    }
}
