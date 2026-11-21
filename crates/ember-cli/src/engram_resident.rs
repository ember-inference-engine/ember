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
//! runs one pass per rank.
//!
//! The warm never gates a request (see `ember_core::engram::resident`):
//! `/health` 200 means the service is ready, and `engram_warm.state` names
//! `warming` until the pass finishes. Boot logs one line when the pass starts,
//! one per ~10 s of progress, and one with the result; a skipped warm logs why
//! it was skipped and no series exist for it beyond the state token.

use std::sync::{Arc, Mutex, OnceLock};

use ember_core::engram::resident::{PageLock, ResidentSnapshot, WarmState};
use ember_core::engram::{EngramResidentWarm, WarmPlan};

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
    /// `running`, `done`, `cancelled`, `failed`, or a `skipped-*` token.
    pub state: &'static str,
    /// Bytes the warm pass covers (zero unless planned).
    pub total_bytes: u64,
    /// Bytes the pass has read so far.
    pub warmed_bytes: u64,
    /// Bytes of the mapping the page cache holds now.
    pub resident_bytes: u64,
    /// Bytes `mlock` holds.
    pub locked_bytes: u64,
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
        PageLock::Off | PageLock::Requested => {}
    }
}

/// Launch the pass on its own thread. A thread the OS refuses returns `false`;
/// the caller records `spawn-failed` so `/health` says `off` instead of
/// `warming` forever.
fn spawn_pass(warm: &Arc<EngramResidentWarm>) -> bool {
    let worker = Arc::clone(warm);
    let spawned = std::thread::Builder::new()
        .name("ember-engram-warm".to_string())
        .spawn(move || {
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
                 {:.2} GiB resident",
                report.snapshot.state.label(),
                seconds,
                mib_per_second,
                ember_core::LoadPlan::gib(report.snapshot.resident_bytes)
            );
            if let Some(error) = &report.lock_error {
                serve_err!("[  warn  ] Engram resident.  page lock stopped: {error}");
            }
            if let Some(error) = &report.error {
                serve_err!("[  warn  ] Engram resident.  warm failed: {error}");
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
/// . `state` stays live because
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
/// `/health` answers one of three states, not the metrics tokens: `warming`
/// while any installed pass is still reading, `done` once every pass finished,
/// and `off` when no pass is warming this boot (no Engram row source, a skipped
/// plan, a pass that stopped, or a warm thread the OS refused). The distinction
/// between a skipped and a stopped pass stays in `/metrics`, where the exact
/// reason has a series.
pub(crate) fn health_state(resident: EngramResidentCounters) -> &'static str {
    match resident.state {
        "running" => "warming",
        "done" => "done",
        _ => "off",
    }
}

/// The `/health` `engram_warm` object.
///
/// `resident_bytes` is sampled from the mapping the request path reads, so a
/// warm that is still paging says so even before its own read counter advances.
pub(crate) fn health_object(resident: EngramResidentCounters) -> serde_json::Value {
    serde_json::json!({
        "state": health_state(resident),
        "resident_bytes": resident.resident_bytes,
        "total_bytes": resident.total_bytes,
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
    let done = u8::from(resident.state == "done");
    body.push_str(&format!(
        "# HELP ember_engram_resident_bytes Bytes of the mapped Engram weight planes the page cache holds.\n\
         # TYPE ember_engram_resident_bytes gauge\n\
         ember_engram_resident_bytes {}\n\
         # HELP ember_engram_resident_fraction Resident bytes over covered bytes, 0 when nothing is covered.\n\
         # TYPE ember_engram_resident_fraction gauge\n\
         ember_engram_resident_fraction {:.6}\n\
         # HELP ember_engram_resident_total_bytes Bytes the boot's warm pass covers.\n\
         # TYPE ember_engram_resident_total_bytes gauge\n\
         ember_engram_resident_total_bytes {}\n\
         # HELP ember_engram_resident_warmed_bytes_total Bytes the pass has read.\n\
         # TYPE ember_engram_resident_warmed_bytes_total counter\n\
         ember_engram_resident_warmed_bytes_total {}\n\
         # HELP ember_engram_resident_locked_bytes Bytes `mlock` holds.\n\
         # TYPE ember_engram_resident_locked_bytes gauge\n\
         ember_engram_resident_locked_bytes {}\n\
         # HELP ember_engram_resident_done Whether the pass finished (1) or not (0).\n\
         # TYPE ember_engram_resident_done gauge\n\
         ember_engram_resident_done {}\n\
         # HELP ember_engram_resident_state The pass's state, one series per state.\n\
         # TYPE ember_engram_resident_state gauge\n\
         ember_engram_resident_state{{state=\"{}\"}} 1\n\
         # HELP ember_engram_warm The `/health` Engram warm state, one series per state.\n\
         # TYPE ember_engram_warm gauge\n\
         ember_engram_warm{{state=\"{}\"}} 1\n",
        resident.resident_bytes,
        fraction(resident),
        resident.total_bytes,
        resident.warmed_bytes,
        resident.locked_bytes,
        done,
        resident.state,
        health_state(resident)
    ));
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
/// The reasons are `ember_core::engram::resident::plan`'s: `off` (the
/// environment turned the warm off), `mbps` (`EMBER_ENGRAM_WARM_MBPS` is not
/// a usable MiB/s count), `direct` (a plane is read with `O_DIRECT`, where
/// page-cache pages cannot help), `memory` (`MemAvailable` cannot hold the
/// planes plus the reserve). Anything else — including the `no-tables` token —
/// means the boot had nothing to warm.
fn skipped_state(reason: &'static str) -> &'static str {
    match reason {
        "off" => "skipped-off",
        "mbps" => "skipped-mbps",
        "direct" => "skipped-direct",
        "memory" => "skipped-memory",
        "spawn-failed" => "skipped-spawn-failed",
        _ => "skipped-no-tables",
    }
}

/// The boot-log sentence behind a skipped warm's reason.
fn skipped_sentence(reason: &'static str) -> &'static str {
    match reason {
        "off" => "EMBER_ENGRAM_WARM is off",
        "mbps" => "EMBER_ENGRAM_WARM_MBPS is not a MiB/s value the pass can use",
        "direct" => {
            "a weight plane is on the direct path, which bypasses the page cache \
                     (an explicit switch or a failed mapping)"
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
    let (mut running, mut failed, mut cancelled) = (false, false, false);
    for pass in &installed.passes {
        let snapshot = snapshot(pass);
        counters.total_bytes += snapshot.total_bytes;
        counters.warmed_bytes += snapshot.warmed_bytes;
        counters.resident_bytes += snapshot.resident_bytes;
        counters.locked_bytes += snapshot.locked_bytes;
        match snapshot.state {
            WarmState::Running => running = true,
            WarmState::Failed => failed = true,
            WarmState::Cancelled => cancelled = true,
            WarmState::Done => {}
        }
    }
    counters.state = if running {
        "running"
    } else if failed {
        "failed"
    } else if cancelled {
        "cancelled"
    } else {
        "done"
    };
    counters
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The health tokens are a collapse of the metrics tokens, never a new
    /// state: warming is a running pass, done is a finished one, and every
    /// boot that is not warming is off.
    #[test]
    fn health_states_collapse_the_metrics_tokens() {
        let running = EngramResidentCounters {
            active: true,
            state: "running",
            total_bytes: 2048,
            warmed_bytes: 1024,
            resident_bytes: 512,
            locked_bytes: 0,
        };
        assert_eq!(health_state(running), "warming");
        assert_eq!(
            health_object(running),
            serde_json::json!({
                "state": "warming",
                "resident_bytes": 512,
                "total_bytes": 2048,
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

    /// `/health` must answer from the pass's last published sample: a probe is
    /// a liveness check on the front thread, and the sample walks a page table
    /// per 1 MiB window of every mapped plane (up to 4,096 per plane). The
    /// dispatch thread's catalogue seed maps and instantiates graphs in the
    /// same process, which is exactly when that walk stalled GPU 4's `/health`
    /// for 16.369 s.
    ///
    /// The warm covers no plane bytes (its mapping is sparse and its planned
    /// length is zero), so its published sample is zero while a *fresh* sample
    /// would see a page cache this test fills afterwards. `view` must return
    /// the published zero, not the fresh bytes: at the old head `view`
    /// sampled, returned the newly written bytes and failed this assertion.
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
        mapped.set_len(BYTES).expect("mapped plane length");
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
        let warm = EngramResidentWarm::new(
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
        );
        // The pass covers no bytes, so the sample it publishes is the sparse
        // mapping's zero.
        let report = warm.run(|_| {});
        assert_eq!(report.snapshot.state, WarmState::Done, "{report:?}");
        assert_eq!(report.snapshot.resident_bytes, 0, "{report:?}");
        // Make a fresh sample see bytes the pass never published: write the
        // mapped file's page cache, then outlive the 1 s sample window.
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
        std::thread::sleep(std::time::Duration::from_millis(1_100));
        let installed = Installed {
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
        // A fresh sample is what the probe must not pay for; prove the bytes
        // are there so the assertion above is about the view, not the file.
        let fresh = installed.passes[0].snapshot();
        assert_eq!(
            fresh.resident_bytes, BYTES,
            "the written mapping must be resident for the comparison to mean anything"
        );
        std::fs::remove_file(&mapped_path).ok();
    }
}
