//! Bounded fleet recording.
//!
//! The full planner ledger is a proof-quality, unbounded boot record. Fleet
//! mode is the same recorder under a duty cycle: whole admission waves are
//! sampled, each sampled wave is written as its own self-contained directory,
//! and a hard aggregate byte cap with oldest-first eviction keeps the ring
//! bounded. Nothing here changes the selector or the full ledger.
//!
//! One wave is one launch cohort from `Serving::begin_wave` to its end. A
//! multi-rank world uses the front's wave tag as the coordination key; an
//! untagged direct dispatch in a multi-rank world is ignored (the ranks do not
//! share a cohort there). A single-rank boot samples every wave, tagged or
//! not, so a local direct client is still visible.
//!
//! Each sampled wave lives in `<root>/wave-<boot>-<seq>/rank-<n>.jsonl` beside
//! a zero-byte `.complete` marker written only after every expected rank has
//! sealed a replayable stream. The existing strict reader is therefore pointed
//! at one sealed directory at a time; this module deliberately does not teach
//! the reader about the ring.
//!
//! Cost is bounded per sampled segment by bytes and by synchronous recording
//! CPU. Once either budget is reached, the segment is marked discarded and
//! every later payload closure is skipped without being evaluated. Every
//! record is serialized through a `Take`-style writer capped at the remaining
//! segment bytes, so one very large record cannot write past the reservation;
//! the partial segment is then deleted. Disk or serialization errors only
//! discard the sample: they never fail a serving round.
//!
//! The directory is dedicated to one writer. A `flock`-backed
//! `.fleet.lock` refuses a second live process before startup cleanup can
//! touch its files.

use anyhow::{bail, ensure, Context, Result};
use serde::Serialize;
use serde_json::{json, Value};
use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::io::{self, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock, Mutex, Weak};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

const LOCK_NAME: &str = ".fleet.lock";
const COMPLETE_NAME: &str = ".complete";
/// Per-rank segment byte ceiling before the ring's own quota split.
const MAX_SEGMENT_BYTES: u64 = 64 << 20;
/// Synchronous recording CPU per sampled segment. This is time inside the
/// writer and its payload closures, not client or device wall time.
const SEGMENT_CPU_NS: u64 = 250_000_000;
/// Stop building payloads this far before the byte ceiling so the last record
/// normally still fits. The hard ceiling is enforced by the writer itself.
const GATE_MARGIN_MAX: u64 = 64 << 10;

#[derive(Clone, Copy, Debug)]
pub(crate) enum Abort {
    Budget,
    Io,
    Format,
}

thread_local! {
    static LOCAL: RefCell<Option<Local>> = const { RefCell::new(None) };
    static GATE: Cell<Option<Gate>> = const { Cell::new(None) };
    static ABORT: Cell<Option<Abort>> = const { Cell::new(None) };
    /// Tagged-wave cadence, incremented only after an untagged multi-rank wave
    /// is ignored. Ranks in one world see the same tagged ordinals, so the
    /// sample decision needs no lock, allocation or metadata.
    static WAVE_SEQ: Cell<u64> = const { Cell::new(0) };
}

#[derive(Clone, Copy)]
struct Gate {
    limit: u64,
    written: u64,
    cpu_ns: u64,
    max_cpu_ns: u64,
}

/// The cheap pre-closure gate. A closed gate means the current sample is
/// already discarded; no payload is built for the event that observes it.
pub(crate) fn gate_closed() -> bool {
    GATE.with(Cell::get).is_some_and(|gate| {
        let margin = (gate.limit / 8).min(GATE_MARGIN_MAX);
        gate.written.saturating_add(margin) >= gate.limit || gate.cpu_ns >= gate.max_cpu_ns
    })
}

pub(crate) fn observe_event(bytes: u64, cpu_ns: u64) {
    GATE.with(|slot| {
        if let Some(mut gate) = slot.get() {
            gate.written = bytes;
            gate.cpu_ns = cpu_ns;
            slot.set(Some(gate));
        }
    });
}

fn clear_gate() {
    GATE.with(|slot| slot.set(None));
}

fn gate_for(limit: u64, max_cpu_ns: u64) {
    GATE.with(|slot| {
        slot.set(Some(Gate {
            limit,
            written: 0,
            cpu_ns: 0,
            max_cpu_ns,
        }))
    });
}

/// The current segment has crossed a bound or hit an I/O error. Drop its
/// payload path immediately; `end_wave`/`finish` removes the partial files.
pub(crate) fn abandon_active(reason: Abort) {
    if !super::is_fleet() {
        return;
    }
    ABORT.with(|slot| {
        if slot.get().is_none() {
            slot.set(Some(reason));
        }
    });
    super::deactivate_fleet_recording();
    clear_gate();
}

/// Cheap final counters. `considered` counts waves eligible for this rank;
/// `sampled` counts waves that reserved a slot. A sampled wave can still be
/// dropped after writing starts; the four drop counters separate the causes.
#[derive(Clone, Copy, Debug, Default, Serialize)]
pub(crate) struct FleetStats {
    pub(crate) rank: u32,
    pub(crate) considered: u64,
    pub(crate) sampled: u64,
    pub(crate) sealed: u64,
    pub(crate) published: u64,
    pub(crate) complete_segments: u64,
    pub(crate) skipped_cap: u64,
    pub(crate) dropped_oversize: u64,
    pub(crate) dropped_io: u64,
    pub(crate) dropped_incomplete: u64,
    pub(crate) ignored_untagged: u64,
    pub(crate) bytes_on_disk: u64,
}

#[derive(Clone, Copy, Debug, Default)]
struct LocalStats {
    considered: u64,
    sampled: u64,
    sealed: u64,
    skipped_cap: u64,
    dropped_oversize: u64,
    dropped_io: u64,
    dropped_incomplete: u64,
    ignored_untagged: u64,
}

struct Local {
    fleet: Arc<Fleet>,
    rank: u32,
    header: Value,
    binary_sha: String,
    budget: u64,
    active: Option<Active>,
    stats: LocalStats,
}

struct Active {
    name: String,
    sampled: bool,
}

/// A fleet writer held by one serving rank thread. Dropping it discards any
/// still-open segment (the normal stop path should call `end_wave(true)` for
/// the last completed wave first).
pub(crate) struct FleetRecording {
    _fleet: Arc<Fleet>,
    _rank: u32,
}

impl FleetRecording {
    /// Seal or discard the current wave, then return this rank's close counts.
    /// I/O problems at shutdown are part of the counts, never an error.
    pub(crate) fn finish(self) -> Result<FleetStats> {
        Ok(finish_local())
    }
}

impl Drop for FleetRecording {
    fn drop(&mut self) {
        let _ = finish_local();
    }
}

/// Open the fleet writer for one rank. `cap` is the aggregate byte cap for the
/// whole world; it is split into per-rank quotas. The directory must be
/// dedicated to this writer; a second live process is refused.
pub(crate) fn open(
    directory: &Path,
    rank: usize,
    mut header: Value,
    binary_sha: &str,
    cap: u64,
    sample: u32,
) -> Result<FleetRecording> {
    ensure!(sample > 0, "fleet sample rate must be positive");
    ensure!(
        !LOCAL.with(|slot| slot.borrow().is_some()),
        "fleet ledger already open on this rank thread"
    );
    std::fs::create_dir_all(directory)
        .with_context(|| format!("creating fleet ledger {}", directory.display()))?;
    let root = std::fs::canonicalize(directory)
        .with_context(|| format!("resolving fleet ledger {}", directory.display()))?;
    let world = header
        .get("world_size")
        .and_then(Value::as_u64)
        .unwrap_or(1);
    ensure!(world > 0, "fleet ledger world_size must be positive");
    ensure!(
        (rank as u64) < world,
        "fleet ledger rank {rank} is outside world_size {world}"
    );
    ensure!(
        header
            .get("catalogue")
            .and_then(Value::as_array)
            .is_some_and(|catalogue| !catalogue.is_empty()),
        "fleet ledger header needs a non-empty catalogue"
    );
    ensure!(
        header["package_content_id"]
            .as_str()
            .is_some_and(|id| !id.is_empty()),
        "fleet ledger header needs the package content identity"
    );
    super::identify_stream(&root, rank, &mut header, binary_sha)?;
    let fleet = acquire(&root, cap, u64::from(sample), world as usize)?;
    let local = Local {
        budget: fleet.segment_budget,
        fleet: Arc::clone(&fleet),
        rank: rank as u32,
        header,
        binary_sha: binary_sha.to_string(),
        active: None,
        stats: LocalStats::default(),
    };
    LOCAL.with(|slot| *slot.borrow_mut() = Some(local));
    WAVE_SEQ.with(|seq| seq.set(0));
    crate::planner_ledger::reset_identity_state();
    Ok(FleetRecording {
        _rank: rank as u32,
        _fleet: fleet,
    })
}

/// Start one admission wave as seen by this rank. A previous wave left open by
/// a missing end hook is sealed first when it is replayable, otherwise
/// discarded. Untagged waves in a multi-rank world are not recorded: the ranks
/// do not share a cohort, so they cannot form one replayable directory.
pub(crate) fn begin_wave(generation: u64) {
    LOCAL.with(|slot| {
        let mut local = slot.borrow_mut();
        let Some(local) = local.as_mut() else {
            return;
        };
        finish_active(local, true);
        super::reset_identity_state();
        if local.fleet.world > 1 && generation == crate::serve::UNTAGGED_WAVE {
            local.stats.ignored_untagged = local.stats.ignored_untagged.saturating_add(1);
            return;
        }
        let seq = WAVE_SEQ.with(|slot| {
            let seq = slot.get().saturating_add(1);
            slot.set(seq);
            seq
        });
        local.stats.considered = local.stats.considered.saturating_add(1);
        // Cadence is decided from the TLS ordinal alone: no ring lock, map,
        // metadata or file is touched for a skipped wave. Untagged multi-rank
        // dispatches returned above, so a local direct client cannot move the
        // tagged ordinal two ranks share.
        if !seq.saturating_sub(1).is_multiple_of(local.fleet.sample) {
            return;
        }
        let name = format!("wave-{}-{seq:020}", local.fleet.boot);
        let begin = local.fleet.begin(local.rank, generation, &name);
        if begin.skipped_cap {
            local.stats.skipped_cap = local.stats.skipped_cap.saturating_add(1);
        }
        if !begin.sampled {
            local.active = Some(Active {
                name: begin.name,
                sampled: false,
            });
            return;
        }
        local.stats.sampled = local.stats.sampled.saturating_add(1);
        match open_rank_segment(local, &begin.name, generation) {
            Ok(()) => {
                local.active = Some(Active {
                    name: begin.name,
                    sampled: true,
                });
            }
            Err(_) => {
                local.stats.dropped_io = local.stats.dropped_io.saturating_add(1);
                local.fleet.end(&begin.name, local.rank, RankEnd::Failed);
            }
        }
    });
}

/// Close this rank's current wave. `clean` is false on a failed/aborted wave.
/// A segment is published only when it is clean, has no open selector input,
/// round or launch, no staged successor, and at least one rank in the world
/// has a decision. Everything else is deleted.
pub(crate) fn end_wave(clean: bool) {
    LOCAL.with(|slot| {
        if let Some(local) = slot.borrow_mut().as_mut() {
            finish_active(local, clean);
        }
        super::reset_identity_state();
    });
}

fn finish_active(local: &mut Local, clean: bool) -> bool {
    let Some(active) = local.active.take() else {
        return false;
    };
    let abort = ABORT.with(|slot| slot.take());
    if !active.sampled {
        local.fleet.end(
            &active.name,
            local.rank,
            RankEnd::Sealed {
                bytes: 0,
                decisions: 0,
            },
        );
        super::reset_identity_state();
        clear_gate();
        return true;
    }
    let stream = super::take_fleet_stream();
    let pending = crate::serve::pending_planner_identity_count();
    let Some(stream) = stream else {
        local.stats.dropped_io = local.stats.dropped_io.saturating_add(1);
        local.fleet.end(&active.name, local.rank, RankEnd::Failed);
        super::reset_identity_state();
        clear_gate();
        return true;
    };
    let failure = stream.failure();
    let mut rank_end = RankEnd::Failed;
    if let Some(reason) = abort.or(failure) {
        match reason {
            Abort::Budget => {
                local.stats.dropped_oversize = local.stats.dropped_oversize.saturating_add(1)
            }
            Abort::Format => {
                local.stats.dropped_incomplete = local.stats.dropped_incomplete.saturating_add(1)
            }
            Abort::Io => local.stats.dropped_io = local.stats.dropped_io.saturating_add(1),
        }
    } else if !clean || pending > 0 || !stream.complete() {
        local.stats.dropped_incomplete = local.stats.dropped_incomplete.saturating_add(1);
    } else {
        match stream.finish_clean() {
            Ok(sealed) => {
                local.stats.sealed = local.stats.sealed.saturating_add(1);
                rank_end = RankEnd::Sealed {
                    bytes: sealed.bytes,
                    decisions: sealed.decisions,
                };
            }
            Err(_) => {
                local.stats.dropped_io = local.stats.dropped_io.saturating_add(1);
            }
        }
    }
    local.fleet.end(&active.name, local.rank, rank_end);
    super::reset_identity_state();
    clear_gate();
    true
}

fn open_rank_segment(local: &Local, name: &str, generation: u64) -> Result<()> {
    let dir = local.fleet.root.join(name);
    std::fs::create_dir_all(&dir)
        .with_context(|| format!("creating fleet segment {}", dir.display()))?;
    let path = dir.join(format!("rank-{}.jsonl", local.rank));
    let file = OpenOptions::new()
        .create_new(true)
        .write(true)
        .mode(0o600)
        .open(&path)
        .with_context(|| format!("creating fleet stream {}", path.display()))?;
    let mut stream = FleetStream::new(file, local.budget, local.fleet.max_cpu_ns);
    let mut header = local.header.clone();
    let segment_start = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos() as u64;
    header["schema"] = json!(1);
    header["rank"] = json!(local.rank);
    header["binary_sha256"] = json!(local.binary_sha);
    header["boot_id"] = json!(local.fleet.boot);
    header["start_unix_ns"] = json!(segment_start);
    header["fleet"] = json!({
        "wave": local.fleet.segment_seq(name),
        "generation": generation,
        "cap_bytes": local.fleet.cap,
        "sample": local.fleet.sample,
        "world_size": local.fleet.world,
        "rank": local.rank,
        "segment_budget": local.budget,
        "segment_cpu_ns": local.fleet.max_cpu_ns,
    });
    if stream.record("header", header).is_err() {
        return Err(anyhow::anyhow!("writing fleet segment header"));
    }
    let bytes = stream.bytes();
    let cpu_ns = stream.trace_ns();
    super::install_fleet_stream(stream);
    gate_for(local.budget, local.fleet.max_cpu_ns);
    observe_event(bytes, cpu_ns);
    Ok(())
}

fn finish_local() -> FleetStats {
    LOCAL.with(|slot| {
        let Some(mut local) = slot.borrow_mut().take() else {
            return FleetStats::default();
        };
        finish_active(&mut local, false);
        FleetStats {
            rank: local.rank,
            considered: local.stats.considered,
            sampled: local.stats.sampled,
            sealed: local.stats.sealed,
            published: local.fleet.published_segments(),
            complete_segments: local.fleet.complete_segments(),
            skipped_cap: local.stats.skipped_cap,
            dropped_oversize: local.stats.dropped_oversize,
            dropped_io: local.stats.dropped_io,
            dropped_incomplete: local.stats.dropped_incomplete,
            ignored_untagged: local.stats.ignored_untagged,
            bytes_on_disk: local.fleet.bytes_on_disk(),
        }
    })
}

pub(crate) struct Sealed {
    pub(crate) bytes: u64,
    pub(crate) decisions: u64,
}

#[derive(Serialize)]
struct Row<'a, T> {
    seq: u64,
    elapsed_ns: u64,
    kind: &'a str,
    data: T,
}

/// One rank's live segment. All limits are enforced here, before the root
/// recorder touches the file, so a discard never depends on the file system
/// reporting an error first.
pub(crate) struct FleetStream {
    output: std::io::BufWriter<File>,
    scratch: Vec<u8>,
    started: Instant,
    next: u64,
    trace_ns: u64,
    rounds: u64,
    bytes: u64,
    limit_bytes: u64,
    failure: Option<Abort>,
    pending_wave: bool,
    pending_mtp: bool,
    open_round: bool,
    launches: u64,
    closed: u64,
    decisions: u64,
}

impl FleetStream {
    pub(crate) fn new(file: File, limit_bytes: u64, _max_cpu_ns: u64) -> Self {
        Self {
            output: std::io::BufWriter::with_capacity(128 * 1024, file),
            scratch: Vec::with_capacity(64 * 1024),
            started: Instant::now(),
            next: 0,
            trace_ns: 0,
            rounds: 0,
            bytes: 0,
            limit_bytes,
            failure: None,
            pending_wave: false,
            pending_mtp: false,
            open_round: false,
            launches: 0,
            closed: 0,
            decisions: 0,
        }
    }

    pub(crate) fn bytes(&self) -> u64 {
        self.bytes
    }

    pub(crate) fn trace_ns(&self) -> u64 {
        self.trace_ns
    }

    pub(crate) fn add_trace_ns(&mut self, ns: u64) {
        self.trace_ns = self.trace_ns.saturating_add(ns);
    }

    pub(crate) fn failure(&self) -> Option<Abort> {
        self.failure
    }

    fn fail(&mut self, abort: Abort) -> Result<()> {
        self.failure = Some(abort);
        bail!("fleet segment discarded")
    }

    fn commit_scratch(
        &mut self,
        kind: &str,
        formatted: bool,
        used: u64,
        budget_hit: bool,
    ) -> Result<()> {
        self.bytes = self.bytes.saturating_add(used);
        if !formatted {
            return self.fail(if budget_hit { Abort::Budget } else { Abort::Io });
        }
        if self.output.write_all(&self.scratch).is_err() {
            return self.fail(Abort::Io);
        }
        self.next = self.next.saturating_add(1);
        self.note_kind(kind);
        if let Some(failure) = self.failure {
            return self.fail(failure);
        }
        Ok(())
    }

    /// Serialize one row through a hard byte allowance in a reusable scratch
    /// buffer, then flush the completed line to the underlying `BufWriter` in
    /// one call. An oversized payload stops at the first write that would
    /// cross the segment reservation without growing past `remaining`.
    pub(crate) fn record<T: Serialize>(&mut self, kind: &str, data: T) -> Result<()> {
        if let Some(failure) = self.failure {
            return self.fail(failure);
        }
        let remaining = self.limit_bytes.saturating_sub(self.bytes);
        let row = Row {
            seq: self.next,
            elapsed_ns: self.started.elapsed().as_nanos() as u64,
            kind,
            data,
        };
        let mut budget = super::json_wire::BudgetVecWriter::new(&mut self.scratch, remaining);
        let mut formatted = serde_json::to_writer(&mut budget, &row).is_ok();
        if formatted {
            formatted = budget.write_all(b"\n").is_ok();
        }
        let used = budget.used();
        let budget_hit = budget.exhausted();
        self.commit_scratch(kind, formatted, used, budget_hit)
    }

    /// Stream one row's JSON payload directly into the bounded scratch buffer
    /// without intermediate snapshot allocations or `serde_json::Value` trees.
    pub(crate) fn record_raw(
        &mut self,
        kind: &str,
        write_data: impl FnOnce(&mut super::json_wire::BudgetVecWriter<'_>) -> io::Result<()>,
    ) -> Result<()> {
        if let Some(failure) = self.failure {
            return self.fail(failure);
        }
        let remaining = self.limit_bytes.saturating_sub(self.bytes);
        let elapsed_ns = self.started.elapsed().as_nanos() as u64;
        let mut budget = super::json_wire::BudgetVecWriter::new(&mut self.scratch, remaining);
        let formatted = (|| -> io::Result<()> {
            budget.write_all(b"{\"seq\":")?;
            super::json_wire::write_u64(&mut budget, self.next)?;
            budget.write_all(b",\"elapsed_ns\":")?;
            super::json_wire::write_u64(&mut budget, elapsed_ns)?;
            budget.write_all(b",\"kind\":")?;
            super::json_wire::write_json_str(&mut budget, kind)?;
            budget.write_all(b",\"data\":")?;
            write_data(&mut budget)?;
            budget.write_all(b"}\n")
        })()
        .is_ok();
        let used = budget.used();
        let budget_hit = budget.exhausted();
        self.commit_scratch(kind, formatted, used, budget_hit)
    }

    fn note_kind(&mut self, kind: &str) {
        let malformed = match kind {
            "wave_input" => {
                let bad = self.pending_wave || self.pending_mtp;
                self.pending_wave = true;
                bad
            }
            "wave_choice" => {
                let bad = !self.pending_wave;
                self.pending_wave = false;
                self.decisions = self.decisions.saturating_add(1);
                bad
            }
            "mtp_input" => {
                let bad = self.pending_wave || self.pending_mtp;
                self.pending_mtp = true;
                bad
            }
            "mtp_select" => {
                let bad = !self.pending_mtp;
                self.pending_mtp = false;
                self.decisions = self.decisions.saturating_add(1);
                bad
            }
            "mtp_candidate" => !self.pending_mtp,
            "round_begin" => {
                let bad = self.open_round;
                self.open_round = true;
                bad
            }
            "round_finish" => {
                let bad = !self.open_round;
                self.open_round = false;
                if !bad {
                    self.rounds = self.rounds.saturating_add(1);
                }
                bad
            }
            "launch" => {
                self.launches = self.launches.saturating_add(1);
                false
            }
            "outcome" | "terminal" => {
                self.closed = self.closed.saturating_add(1);
                self.closed > self.launches
            }
            _ => false,
        };
        if malformed {
            self.failure = Some(Abort::Format);
        }
    }

    /// True when this rank's stream is a complete, closed ledger prefix.
    pub(crate) fn complete(&self) -> bool {
        self.failure.is_none()
            && !self.pending_wave
            && !self.pending_mtp
            && !self.open_round
            && self.launches == self.closed
    }

    pub(crate) fn finish_clean(mut self) -> Result<Sealed> {
        let records_before_end = self.next;
        let rounds = self.rounds;
        let event_ns = self.trace_ns;
        self.record(
            "end",
            json!({
                "records_before_end": records_before_end,
                "rounds": rounds,
                "event_ns": event_ns,
            }),
        )?;
        self.output.flush()?;
        Ok(Sealed {
            bytes: self.bytes,
            decisions: self.decisions,
        })
    }
}

struct Fleet {
    root: PathBuf,
    cap: u64,
    sample: u64,
    world: usize,
    segment_budget: u64,
    max_cpu_ns: u64,
    boot: String,
    _lock: File,
    state: Mutex<State>,
}

struct State {
    closed: BTreeMap<String, u64>,
    segments: BTreeMap<String, Segment>,
    cleanup_failed: bool,
    published: u64,
}

struct Segment {
    generation: u64,
    expected: usize,
    sampled: bool,
    skipped_cap: bool,
    reservation: u64,
    ranks: BTreeMap<u32, RankSlot>,
}

struct RankSlot {
    ended: bool,
    sealed: Option<(u64, u64)>,
}

impl Segment {
    fn all_ended(&self) -> bool {
        self.ranks.len() == self.expected && self.ranks.values().all(|slot| slot.ended)
    }

    fn all_recorded_ended(&self) -> bool {
        !self.ranks.is_empty() && self.ranks.values().all(|slot| slot.ended)
    }

    fn all_sealed(&self) -> bool {
        !self.ranks.is_empty() && self.ranks.values().all(|slot| slot.sealed.is_some())
    }

    fn decisions(&self) -> u64 {
        self.ranks
            .values()
            .filter_map(|slot| slot.sealed.map(|(_, decisions)| decisions))
            .sum()
    }

    fn sealed_bytes(&self) -> u64 {
        self.ranks
            .values()
            .filter_map(|slot| slot.sealed.map(|(bytes, _)| bytes))
            .sum()
    }
}

enum RankEnd {
    Sealed { bytes: u64, decisions: u64 },
    Failed,
}

struct Begin {
    name: String,
    sampled: bool,
    skipped_cap: bool,
}

impl Fleet {
    fn create(root: PathBuf, cap: u64, sample: u64, world: usize, max_cpu_ns: u64) -> Result<Self> {
        let lock_path = root.join(LOCK_NAME);
        let lock = OpenOptions::new()
            .create(true)
            .write(true)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW)
            .open(&lock_path)
            .with_context(|| format!("creating fleet lock {}", lock_path.display()))?;
        lock.try_lock().map_err(|error| {
            anyhow::anyhow!("another live fleet writer owns {}: {error}", root.display())
        })?;
        let start_unix_ns = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos() as u64;
        let boot = format!("{start_unix_ns:020x}-{:x}", std::process::id());
        let per_rank_quota = cap / u64::try_from(world).unwrap_or(u64::MAX).max(1);
        let segment_budget = per_rank_quota.saturating_div(2).min(MAX_SEGMENT_BYTES);
        let mut state = State {
            closed: BTreeMap::new(),
            segments: BTreeMap::new(),
            cleanup_failed: false,
            published: 0,
        };
        // A dedicated directory is the writer's own. Unmarked segments are
        // crash remnants, never replayable; marked ones join the ring. Any
        // scan, stat or delete error refuses the writer: silently charging 0
        // bytes for a directory that could not be removed would break the cap.
        for entry in std::fs::read_dir(&root)
            .with_context(|| format!("reading fleet ledger {}", root.display()))?
        {
            let entry =
                entry.with_context(|| format!("reading fleet ledger {}", root.display()))?;
            let path = entry.path();
            let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
                continue;
            };
            if !segment_name(name) || !entry.file_type()?.is_dir() {
                continue;
            }
            if !path.join(COMPLETE_NAME).is_file() {
                if !remove_tree(&path) {
                    bail!(
                        "could not remove abandoned fleet segment {}",
                        path.display()
                    );
                }
                continue;
            }
            state.closed.insert(name.to_string(), dir_size(&path)?);
        }
        let fleet = Self {
            root,
            cap,
            sample,
            world,
            segment_budget,
            max_cpu_ns,
            boot,
            _lock: lock,
            state: Mutex::new(state),
        };
        fleet
            .trim()
            .context("enforcing the fleet ledger byte cap at startup")?;
        Ok(fleet)
    }

    fn begin(&self, rank: u32, generation: u64, proposed: &str) -> Begin {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        // A new generation means the previous world wave is over on every rank
        // that participated. Segments from another generation whose recorded
        // ranks all ended are abandoned (a rank that never joined is why they
        // cannot be promoted); a rank still writing an old generation blocks
        // cleanup because its slot is not ended.
        let stale: Vec<String> = state
            .segments
            .iter()
            .filter(|(_, segment)| segment.generation != generation && segment.all_recorded_ended())
            .map(|(name, _)| name.clone())
            .collect();
        for name in stale {
            let path = self.root.join(&name);
            if !path.exists() {
                state.segments.remove(&name);
                continue;
            }
            if remove_tree(&path) {
                state.segments.remove(&name);
            } else {
                // Keep its reservation charged. A deletion failure is a
                // hard-cap failure: no new sample may reserve space until an
                // operator or a later restart can reclaim the bytes.
                state.cleanup_failed = true;
                return Begin {
                    name: proposed.to_string(),
                    sampled: false,
                    skipped_cap: true,
                };
            }
        }
        if state.cleanup_failed {
            return Begin {
                name: proposed.to_string(),
                sampled: false,
                skipped_cap: true,
            };
        }
        let name = match state
            .segments
            .iter()
            .find(|(_, segment)| segment.generation == generation)
            .map(|(name, _)| name.clone())
        {
            Some(name) => name,
            None => {
                let need = self
                    .segment_budget
                    .saturating_mul(u64::try_from(self.world).unwrap_or(1));
                let reservation = if need > 0 && self.make_room_locked(&mut state, need) {
                    need
                } else {
                    0
                };
                let sampled = reservation > 0;
                let name = proposed.to_string();
                state.segments.insert(
                    name.clone(),
                    Segment {
                        generation,
                        expected: self.world,
                        sampled,
                        skipped_cap: !sampled,
                        reservation,
                        ranks: BTreeMap::new(),
                    },
                );
                name
            }
        };
        let skipped_cap;
        let sampled;
        if let Some(segment) = state.segments.get_mut(&name) {
            segment.ranks.entry(rank).or_insert(RankSlot {
                ended: false,
                sealed: None,
            });
            skipped_cap = segment.skipped_cap;
            sampled = segment.sampled;
        } else {
            skipped_cap = true;
            sampled = false;
        }
        Begin {
            name,
            sampled,
            skipped_cap,
        }
    }

    fn end(&self, name: &str, rank: u32, end: RankEnd) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let Some(segment) = state.segments.get_mut(name) else {
            return;
        };
        let Some(slot) = segment.ranks.get_mut(&rank) else {
            return;
        };
        if slot.ended {
            return;
        }
        slot.ended = true;
        slot.sealed = match end {
            RankEnd::Sealed { bytes, decisions } => Some((bytes, decisions)),
            RankEnd::Failed => None,
        };
        if !segment.all_ended() {
            return;
        }
        let Some(segment) = state.segments.remove(name) else {
            return;
        };
        let path = self.root.join(name);
        let published = segment.sampled
            && !segment.skipped_cap
            && segment.all_sealed()
            && segment.decisions() > 0
            && path.is_dir()
            && std::fs::write(path.join(COMPLETE_NAME), b"").is_ok();
        if published {
            state.published = state.published.saturating_add(1);
            // The writer enforced the byte budget, so the sealed count is the
            // exact charged size; the empty marker adds no bytes and no
            // per-sample directory scan is needed.
            state
                .closed
                .insert(name.to_string(), segment.sealed_bytes());
            self.trim_locked(&mut state);
        } else {
            self.discard_segment_locked(&mut state, name, &path, segment.reservation);
        }
    }

    /// Remove a segment that must not be published. Deletion errors keep the
    /// residue charged at its full reservation and stop new reservations,
    /// rather than pretending unreclaimed bytes returned to the budget.
    fn discard_segment_locked(&self, state: &mut State, name: &str, path: &Path, reservation: u64) {
        if !path.exists() {
            return;
        }
        if remove_tree(path) {
            return;
        }
        let bytes = dir_size(path).unwrap_or(reservation);
        state.closed.insert(name.to_string(), bytes);
        state.cleanup_failed = true;
    }

    fn segment_seq(&self, name: &str) -> u64 {
        name.rsplit('-')
            .next()
            .and_then(|seq| seq.parse().ok())
            .unwrap_or(0)
    }

    fn make_room_locked(&self, state: &mut State, need: u64) -> bool {
        if state.cleanup_failed || need > self.cap {
            return false;
        }
        loop {
            let closed: u64 = state.closed.values().copied().sum();
            let reserved: u64 = state
                .segments
                .values()
                .filter(|segment| segment.sampled)
                .map(|segment| segment.reservation)
                .sum();
            if closed.saturating_add(reserved).saturating_add(need) <= self.cap {
                return true;
            }
            let Some(oldest) = state.closed.keys().next().cloned() else {
                return false;
            };
            let oldest_path = self.root.join(&oldest);
            if remove_tree(&oldest_path) {
                state.closed.remove(&oldest);
            } else {
                state.cleanup_failed = true;
                return false;
            }
        }
    }

    fn trim(&self) -> Result<()> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        if self.trim_locked(&mut state) {
            Ok(())
        } else {
            bail!(
                "fleet ledger {} could not evict enough old segments to enforce its byte cap",
                self.root.display()
            )
        }
    }

    /// Returns false when an old segment could not be deleted. Its bytes stay
    /// in `closed` and the ring refuses further reservations.
    fn trim_locked(&self, state: &mut State) -> bool {
        loop {
            let closed: u64 = state.closed.values().copied().sum();
            let reserved: u64 = state
                .segments
                .values()
                .filter(|segment| segment.sampled)
                .map(|segment| segment.reservation)
                .sum();
            if closed.saturating_add(reserved) <= self.cap {
                return true;
            }
            let Some(oldest) = state.closed.keys().next().cloned() else {
                return true;
            };
            let oldest_path = self.root.join(&oldest);
            if remove_tree(&oldest_path) {
                state.closed.remove(&oldest);
            } else {
                state.cleanup_failed = true;
                return false;
            }
        }
    }

    fn complete_segments(&self) -> u64 {
        let state = self
            .state
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        state.closed.len() as u64
    }

    fn published_segments(&self) -> u64 {
        let state = self
            .state
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        state.published
    }

    fn bytes_on_disk(&self) -> u64 {
        let state = self
            .state
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        state.closed.values().copied().sum()
    }
}

// Recognize only the writer's namespace, not arbitrary `wave-*` directories.
// The fixed-width time/ordinal fields sort in creation order within a boot.
fn segment_name(name: &str) -> bool {
    let Some(parts) = name.strip_prefix("wave-") else {
        return false;
    };
    let mut parts = parts.split('-');
    matches!((parts.next(), parts.next(), parts.next(), parts.next()),
        (Some(time), Some(pid), Some(seq), None)
        if time.len() == 20 && time.bytes().all(|b| b.is_ascii_hexdigit())
            && !pid.is_empty() && pid.len() <= 8 && pid.bytes().all(|b| b.is_ascii_hexdigit())
            && seq.len() == 20 && seq.bytes().all(|b| b.is_ascii_digit()))
}

fn dir_size(path: &Path) -> io::Result<u64> {
    let entries = std::fs::read_dir(path)?;
    let mut total = 0u64;
    for entry in entries {
        let entry = entry?;
        let meta = entry.metadata()?;
        if meta.is_file() {
            total = total.saturating_add(meta.len());
        }
    }
    Ok(total)
}

/// `true` when the tree is gone after this call. A path another actor already
/// removed counts as removed, not as a failed eviction.
fn remove_tree(path: &Path) -> bool {
    match std::fs::remove_dir_all(path) {
        Ok(()) => true,
        Err(error) => error.kind() == io::ErrorKind::NotFound,
    }
}

static REGISTRY: LazyLock<Mutex<BTreeMap<PathBuf, Weak<Fleet>>>> =
    LazyLock::new(|| Mutex::new(BTreeMap::new()));

fn acquire(root: &Path, cap: u64, sample: u64, world: usize) -> Result<Arc<Fleet>> {
    let registry = &*REGISTRY;
    let mut registry = registry.lock().unwrap_or_else(|poison| poison.into_inner());
    registry.retain(|_, weak| weak.strong_count() > 0);
    if let Some(existing) = registry.get(root).and_then(Weak::upgrade) {
        ensure!(
            existing.cap == cap && existing.sample == sample && existing.world == world,
            "fleet ledger {} is already open with different settings",
            root.display()
        );
        return Ok(existing);
    }
    let fleet = Arc::new(Fleet::create(
        root.to_path_buf(),
        cap,
        sample,
        world,
        SEGMENT_CPU_NS,
    )?);
    registry.insert(root.to_path_buf(), Arc::downgrade(&fleet));
    Ok(fleet)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::sync::mpsc::{channel, Receiver, Sender};
    use std::sync::{Arc, Barrier};
    use std::time::Duration;

    const SHA: &str = "1111111111111111111111111111111111111111111111111111111111111111";
    const MAIN: &str = "2222222222222222222222222222222222222222";
    const TREE: &str = "3333333333333333333333333333333333333333";

    fn fixture(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("ember-fleet-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("manifest.json"),
            json!({
                "main": {"sha": MAIN},
                "merged_tree": TREE,
                "build": {"sha256": SHA, "dirty": false, "skipped": false},
            })
            .to_string(),
        )
        .unwrap();
        dir
    }

    fn header(world: u64) -> Value {
        json!({
            "world_size": world,
            "package_content_id": "fleet-test",
            "main": MAIN,
            "tree": TREE,
            "catalogue": [{
                "name": "speculative1x1",
                "batch": 1,
                "width": 1,
                "packed": 1,
                "device_prefix": false,
            }],
        })
    }

    fn open_test(dir: &Path, rank: usize, world: u64, cap: u64, sample: u32) -> FleetRecording {
        open(dir, rank, header(world), SHA, cap, sample).unwrap()
    }

    fn decision() {
        crate::planner_ledger::event("mtp_input", || json!({"decision_id": 1}));
        crate::planner_ledger::event("mtp_select", || json!({"decision_id": 1}));
    }

    fn filler(bytes: usize) {
        crate::planner_ledger::event("selected", || json!({"pad": "x".repeat(bytes)}));
    }

    fn wave_dirs(root: &Path) -> Vec<PathBuf> {
        let mut dirs: Vec<PathBuf> = std::fs::read_dir(root)
            .unwrap()
            .filter_map(std::result::Result::ok)
            .map(|entry| entry.path())
            .filter(|path| {
                path.is_dir()
                    && path
                        .file_name()
                        .and_then(|name| name.to_str())
                        .is_some_and(segment_name)
            })
            .collect();
        dirs.sort();
        dirs
    }

    fn ring_bytes(root: &Path) -> u64 {
        wave_dirs(root)
            .into_iter()
            .map(|dir| dir_size(&dir).unwrap())
            .sum()
    }

    fn sealed(dir: &Path, rank: usize) -> bool {
        dir.join(COMPLETE_NAME).is_file() && dir.join(format!("rank-{rank}.jsonl")).is_file()
    }

    fn parse_lines(path: &Path) -> Vec<Value> {
        std::fs::read_to_string(path)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect()
    }

    #[test]
    fn a_clean_sampled_wave_is_one_replayable_directory() {
        let dir = fixture("clean");
        let writer = open_test(&dir, 0, 1, 256 * 1024, 1);
        begin_wave(11);
        decision();
        end_wave(true);
        let stats = writer.finish().unwrap();
        assert_eq!(stats.considered, 1);
        assert_eq!(stats.sampled, 1);
        assert_eq!(stats.sealed, 1);
        assert_eq!(stats.published, 1);
        assert_eq!(stats.complete_segments, 1);
        assert_eq!(stats.dropped_oversize, 0);
        assert_eq!(stats.dropped_io, 0);
        let dirs = wave_dirs(&dir);
        assert_eq!(dirs.len(), 1);
        assert!(sealed(&dirs[0], 0));
        let rows = parse_lines(&dirs[0].join("rank-0.jsonl"));
        assert_eq!(rows[0]["kind"], "header");
        assert_eq!(rows[0]["seq"], 0);
        assert!(rows[0]["data"]["start_unix_ns"].as_u64().unwrap() > 0);
        assert!(rows[0]["data"]["boot_id"]
            .as_str()
            .is_some_and(|boot| !boot.is_empty()));
        assert!(rows[0]["data"]["fleet"]["source_identity"].is_null());
        assert_eq!(rows.last().unwrap()["kind"], "end");
        for (seq, row) in rows.iter().enumerate() {
            assert_eq!(row["seq"], seq as u64);
        }
        assert_eq!(rows.last().unwrap()["data"]["records_before_end"], 3);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn cadence_samples_the_first_then_every_kth_tagged_wave() {
        let dir = fixture("cadence");
        let writer = open_test(&dir, 0, 1, 256 * 1024, 3);
        for generation in 1..=6 {
            begin_wave(generation);
            decision();
            end_wave(true);
        }
        let stats = writer.finish().unwrap();
        assert_eq!(stats.considered, 6);
        assert_eq!(stats.sampled, 2);
        assert_eq!(stats.sealed, 2);
        assert_eq!(stats.published, 2);
        assert_eq!(stats.complete_segments, 2);
        assert_eq!(wave_dirs(&dir).len(), 2);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_skipped_wave_clears_every_identity_and_does_not_create_a_segment() {
        let dir = fixture("skip");
        let writer = open_test(&dir, 0, 1, 256 * 1024, 3);
        begin_wave(1);
        crate::planner_ledger::wave::set_current_primary(Some(9));
        crate::planner_ledger::select::note_context(2, 3, 4, 5);
        end_wave(true);
        assert!(!crate::planner_ledger::enabled());
        assert!(crate::planner_ledger::wave::current_primary().is_none());
        assert_eq!(crate::planner_ledger::select::context().rank, 0);
        begin_wave(2);
        assert!(!crate::planner_ledger::enabled());
        assert!(crate::planner_ledger::wave::current_primary().is_none());
        assert_eq!(crate::serve::pending_planner_identity_count(), 0);
        end_wave(true);
        let stats = writer.finish().unwrap();
        assert_eq!(stats.considered, 2);
        assert_eq!(stats.sampled, 1);
        assert_eq!(wave_dirs(&dir).len(), 0);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn an_oversize_record_drops_the_wave_and_stops_later_payloads() {
        let dir = fixture("oversize");
        let writer = open_test(&dir, 0, 1, 16 * 1024, 1);
        begin_wave(1);
        decision();
        filler(64 * 1024);
        // The gate is closed and the stream discarded: this closure must not
        // be evaluated.
        crate::planner_ledger::event("launch", || -> Value {
            panic!("evaluated a payload after the fleet budget was exhausted")
        });
        end_wave(true);
        let stats = writer.finish().unwrap();
        assert_eq!(stats.considered, 1);
        assert_eq!(stats.sampled, 1);
        assert_eq!(stats.sealed, 0);
        assert_eq!(stats.published, 0);
        assert_eq!(stats.complete_segments, 0);
        assert_eq!(stats.dropped_oversize, 1);
        assert!(wave_dirs(&dir).is_empty());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_hard_cap_evicts_oldest_complete_waves_first() {
        let dir = fixture("cap");
        let writer = open_test(&dir, 0, 1, 8 * 1024, 1);
        for generation in 1..=6 {
            begin_wave(generation);
            decision();
            filler(1500);
            end_wave(true);
            assert!(
                ring_bytes(&dir) <= 8 * 1024,
                "{} bytes after wave {generation}",
                ring_bytes(&dir)
            );
        }
        let kept = wave_dirs(&dir);
        assert!(!kept.is_empty());
        assert!(kept.len() < 6, "all six waves were retained");
        let ordinals = kept.iter().map(|dir| {
            let name = dir.file_name().unwrap().to_str().unwrap();
            name.rsplit('-').next().unwrap().parse::<usize>().unwrap()
        });
        assert_eq!(
            ordinals.collect::<std::collections::BTreeSet<_>>(),
            (7 - kept.len()..=6).collect(),
            "eviction must retain the newest contiguous suffix"
        );
        let stats = writer.finish().unwrap();
        assert!(stats.bytes_on_disk <= 8 * 1024);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn finish_discards_the_wave_that_was_still_open() {
        let dir = fixture("finish-discard");
        let writer = open_test(&dir, 0, 1, 64 * 1024, 1);
        begin_wave(1);
        decision();
        // No end_wave: the stop path must not publish a wave whose close
        // condition was never observed.
        let stats = writer.finish().unwrap();
        assert_eq!(stats.sampled, 1);
        assert_eq!(stats.sealed, 0);
        assert_eq!(stats.published, 0);
        assert_eq!(stats.complete_segments, 0);
        assert_eq!(stats.dropped_incomplete, 1);
        assert!(wave_dirs(&dir).is_empty());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_multi_rank_untagged_dispatch_is_ignored_and_does_not_spend_a_sample() {
        let dir = fixture("untagged-multirank");
        let writer = open_test(&dir, 0, 2, 64 * 1024, 1);
        begin_wave(crate::serve::UNTAGGED_WAVE);
        decision();
        end_wave(true);
        let after_untagged = writer.finish().unwrap();
        assert_eq!(after_untagged.considered, 0);
        assert_eq!(after_untagged.sampled, 0);
        assert_eq!(after_untagged.ignored_untagged, 1);
        assert!(wave_dirs(&dir).is_empty());
        // The next tagged wave is still the first cadence slot, even though a
        // local direct dispatch happened in between.
        let writer = open_test(&dir, 0, 2, 64 * 1024, 1);
        begin_wave(5);
        decision();
        end_wave(true);
        let stats = writer.finish().unwrap();
        assert_eq!(stats.sampled, 1);
        assert_eq!(stats.sealed, 1);
        assert_eq!(wave_dirs(&dir).len(), 1);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn an_all_empty_wave_is_never_published() {
        let dir = fixture("empty");
        let writer = open_test(&dir, 0, 1, 64 * 1024, 1);
        begin_wave(1);
        end_wave(true);
        let stats = writer.finish().unwrap();
        assert_eq!(stats.published, 0);
        assert_eq!(stats.complete_segments, 0);
        assert!(wave_dirs(&dir).is_empty());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    fn rank_thread(
        dir: PathBuf,
        rank: usize,
        world: u64,
        cap: u64,
        sample: u32,
        barrier: Arc<Barrier>,
        start: Receiver<()>,
        done: Sender<()>,
        release: Receiver<()>,
        overflow: bool,
    ) -> std::thread::JoinHandle<FleetStats> {
        std::thread::spawn(move || {
            let writer = open_test(&dir, rank, world, cap, sample);
            barrier.wait();
            start.recv_timeout(Duration::from_secs(5)).unwrap();
            begin_wave(77);
            if overflow {
                filler(64 * 1024);
            } else {
                decision();
            }
            end_wave(true);
            done.send(()).unwrap();
            release.recv_timeout(Duration::from_secs(5)).unwrap();
            writer.finish().unwrap()
        })
    }

    #[test]
    fn a_multi_rank_segment_publishes_only_after_every_rank_seals() {
        let dir = fixture("multirank-promote");
        let barrier = Arc::new(Barrier::new(2));
        let (start0, wait0) = channel();
        let (start1, wait1) = channel();
        let (done0, is_done0) = channel();
        let (done1, is_done1) = channel();
        let (release0, held0) = channel();
        let (release1, held1) = channel();
        let zero = {
            let dir = dir.clone();
            let barrier = Arc::clone(&barrier);
            rank_thread(dir, 0, 2, 64 * 1024, 1, barrier, wait0, done0, held0, false)
        };
        let one = {
            let dir = dir.clone();
            rank_thread(dir, 1, 2, 64 * 1024, 1, barrier, wait1, done1, held1, false)
        };
        start0.send(()).unwrap();
        is_done0.recv_timeout(Duration::from_secs(5)).unwrap();
        let dirs = wave_dirs(&dir);
        assert_eq!(dirs.len(), 1);
        assert!(!dirs[0].join(COMPLETE_NAME).exists());
        start1.send(()).unwrap();
        is_done1.recv_timeout(Duration::from_secs(5)).unwrap();
        assert!(dirs[0].join(COMPLETE_NAME).is_file());
        assert!(sealed(&dirs[0], 0) && sealed(&dirs[0], 1));
        release0.send(()).unwrap();
        release1.send(()).unwrap();
        let stats0 = zero.join().unwrap();
        let stats1 = one.join().unwrap();
        assert_eq!(stats0.complete_segments, 1);
        assert_eq!(stats1.complete_segments, 1);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn one_rank_overflow_discards_the_whole_multi_rank_segment() {
        let dir = fixture("multirank-overflow");
        let barrier = Arc::new(Barrier::new(2));
        let (start0, wait0) = channel();
        let (start1, wait1) = channel();
        let (done0, _done0) = channel();
        let (done1, _done1) = channel();
        let (release0, held0) = channel();
        let (release1, held1) = channel();
        let zero = {
            let dir = dir.clone();
            let barrier = Arc::clone(&barrier);
            rank_thread(dir, 0, 2, 64 * 1024, 1, barrier, wait0, done0, held0, false)
        };
        let one = {
            let dir = dir.clone();
            rank_thread(dir, 1, 2, 64 * 1024, 1, barrier, wait1, done1, held1, true)
        };
        start0.send(()).unwrap();
        start1.send(()).unwrap();
        release0.send(()).unwrap();
        release1.send(()).unwrap();
        let stats0 = zero.join().unwrap();
        let stats1 = one.join().unwrap();
        assert_eq!(stats0.dropped_oversize, 0);
        assert_eq!(stats1.dropped_oversize, 1);
        assert!(wave_dirs(&dir).is_empty());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn restart_removes_abandoned_waves_and_evicts_the_oldest_complete_ring() {
        let dir = fixture("restart");
        let unrelated = dir.join("wave-notes");
        std::fs::create_dir(&unrelated).unwrap();
        let abandoned = dir.join("wave-00000000000000000001-1-00000000000000000001");
        std::fs::create_dir_all(&abandoned).unwrap();
        std::fs::write(abandoned.join("rank-0.jsonl"), b"incomplete").unwrap();
        for (index, bytes) in [12_000usize, 12_000].into_iter().enumerate() {
            let name = format!("wave-00000000000000000002-1-{:020}", index + 1);
            let complete = dir.join(name);
            std::fs::create_dir_all(&complete).unwrap();
            std::fs::write(complete.join("rank-0.jsonl"), vec![b'x'; bytes]).unwrap();
            std::fs::write(complete.join(COMPLETE_NAME), b"").unwrap();
        }
        let writer = open_test(&dir, 0, 1, 20_000, 1);
        assert!(!abandoned.exists());
        let kept = wave_dirs(&dir);
        assert_eq!(kept.len(), 1);
        assert_eq!(
            kept[0].file_name().unwrap(),
            "wave-00000000000000000002-1-00000000000000000002"
        );
        assert!(unrelated.is_dir());
        let stats = writer.finish().unwrap();
        assert!(stats.bytes_on_disk <= 20_000);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_second_live_writer_is_refused() {
        let dir = fixture("lock");
        let lock_path = dir.join(LOCK_NAME);
        let held = OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .mode(0o600)
            .open(&lock_path)
            .unwrap();
        held.try_lock().unwrap();
        let error = match open(&dir, 0, header(1), SHA, 64 * 1024, 1) {
            Ok(_) => panic!("a second live writer acquired the fleet directory"),
            Err(error) => error,
        };
        assert!(
            error.to_string().contains("another live fleet writer"),
            "{error:#}"
        );
        // A child forked by a parallel test can still hold this open file description.
        held.unlock().unwrap();
        // The failed open left no process-local writer behind.
        let writer = open_test(&dir, 0, 1, 64 * 1024, 1);
        writer.finish().unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
