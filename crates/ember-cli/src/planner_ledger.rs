//! Ordered MTP planner evidence. One synchronous writer per serving rank; no
//! mutex, global sequence race, or lossy queue. The disabled path is a TLS bit.
use anyhow::{bail, ensure, Context, Result};
use serde::Serialize;
use serde_json::{json, Value};
use std::cell::{Cell, RefCell};
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;
use std::sync::OnceLock;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

pub(crate) mod fleet;
pub(crate) mod json_wire;
pub(crate) mod select;
pub(crate) mod wave;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Off,
    Full,
    Fleet,
}

enum Output {
    Full(Stream),
    Fleet(fleet::FleetStream),
}

thread_local! {
    static MODE: Cell<Mode> = const { Cell::new(Mode::Off) };
    static DECISION: Cell<u64> = const { Cell::new(0) };
    static OUTPUT: RefCell<Option<Output>> = const { RefCell::new(None) };
}

pub(crate) fn enabled() -> bool {
    MODE.get() != Mode::Off
}

pub(crate) fn is_fleet() -> bool {
    MODE.get() == Mode::Fleet
}

/// The fleet writer installs one rank-local segment on this thread. The
/// segment is `FleetStream`; `enabled` is true only while that stream is
/// recordable, so all existing lazy payload guards do the right thing.
pub(crate) fn install_fleet_stream(stream: fleet::FleetStream) {
    debug_assert!(!enabled(), "a recorder is already active");
    OUTPUT.with_borrow_mut(|slot| *slot = Some(Output::Fleet(stream)));
    MODE.set(Mode::Fleet);
}

/// Take the fleet stream for sealing/discarding. Recording stops immediately,
/// including for a stream already discarded by `abandon_active` (which leaves
/// `Mode::Off` but keeps the open file until this call closes it).
pub(crate) fn take_fleet_stream() -> Option<fleet::FleetStream> {
    MODE.set(Mode::Off);
    OUTPUT.with_borrow_mut(|slot| match slot.take() {
        Some(Output::Fleet(stream)) => Some(stream),
        other => {
            *slot = other;
            None
        }
    })
}

/// A segment crossed a bound: keep its file for cleanup, but stop every
/// payload path and identity update now.
pub(crate) fn deactivate_fleet_recording() {
    if MODE.get() == Mode::Fleet {
        MODE.set(Mode::Off);
    }
    reset_identity_state();
}

/// Clear every per-wave identity cursor. Skipped and discarded waves must not
/// leave a decision, launch, stage or selector context that a later sampled
/// segment could inherit.
pub(crate) fn reset_identity_state() {
    wave::reset_segment_state();
    select::reset_segment_state();
    crate::serve::reset_planner_identity_state();
}

pub(crate) fn set_decision_origin(rank: u64) {
    DECISION.set(rank << 48);
}

/// A full or fleet recorder held by the serving rank thread.
pub(crate) enum Recorder {
    Full(Recording),
    Fleet(fleet::FleetRecording),
}

impl Recorder {
    pub(crate) fn finish(self) -> Result<Option<fleet::FleetStats>> {
        match self {
            Self::Full(recording) => {
                recording.finish()?;
                Ok(None)
            }
            Self::Fleet(recording) => recording.finish().map(Some),
        }
    }
}

/// High 16 bits name the pricing rank; a world vote retains its origin on
/// every executor. Low 48 bits order this rank's real decisions.
pub(crate) fn next_decision_id() -> u64 {
    debug_assert!(enabled());
    let next = DECISION.get() + 1;
    assert!(
        next & ((1 << 48) - 1) != 0,
        "planner ledger exhausted its decision namespace"
    );
    DECISION.set(next);
    next
}

pub(crate) fn catalogue(catalog: Option<&crate::mtp_serve::SpeculativeCatalog>) -> Vec<Value> {
    catalog.into_iter().flat_map(|c| c.planning_graphs()).map(|named| {
        let graph = named.graph;
        json!({"name":named.name, "batch":graph.batch, "drafts":graph.drafts,
            "width":graph.width, "packed":graph.packed, "device_prefix":named.device_prefix,
            "draft_bindings":named.draft_bindings, "state_rows_per_request":named.state_rows_per_request,
            "draft_cursor_lag":named.draft_cursor_lag})
    }).collect()
}

struct Stream {
    output: BufWriter<File>,
    scratch: Vec<u8>,
    started: Instant,
    next: u64,
    trace_ns: u64,
    rounds: u64,
}

#[derive(Serialize)]
struct Record<'a, T> {
    seq: u64,
    elapsed_ns: u64,
    kind: &'a str,
    data: T,
}

impl Stream {
    fn record(&mut self, kind: &str, data: impl Serialize) -> Result<()> {
        let row = Record {
            seq: self.next,
            elapsed_ns: self.started.elapsed().as_nanos() as u64,
            kind,
            data,
        };
        self.scratch.clear();
        serde_json::to_writer(&mut self.scratch, &row)?;
        self.scratch.push(b'\n');
        self.output.write_all(&self.scratch)?;
        self.next += 1;
        self.rounds += u64::from(kind == "round_finish");
        Ok(())
    }

    fn record_raw(
        &mut self,
        kind: &str,
        write_data: impl FnOnce(&mut json_wire::BudgetVecWriter<'_>) -> std::io::Result<()>,
    ) -> Result<()> {
        let elapsed_ns = self.started.elapsed().as_nanos() as u64;
        let mut writer = json_wire::BudgetVecWriter::new(&mut self.scratch, u64::MAX);
        writer.write_all(b"{\"seq\":")?;
        json_wire::write_u64(&mut writer, self.next)?;
        writer.write_all(b",\"elapsed_ns\":")?;
        json_wire::write_u64(&mut writer, elapsed_ns)?;
        writer.write_all(b",\"kind\":")?;
        json_wire::write_json_str(&mut writer, kind)?;
        writer.write_all(b",\"data\":")?;
        write_data(&mut writer)?;
        writer.write_all(b"}\n")?;
        self.output.write_all(&self.scratch)?;
        self.next += 1;
        self.rounds += u64::from(kind == "round_finish");
        Ok(())
    }
}

/// The directory must belong to a single boot. Never append to another boot
/// or certify a binary using the working directory's current git revision.
#[must_use]
pub(crate) struct Recording;

fn identify_stream(
    directory: &Path,
    rank: usize,
    header: &mut Value,
    binary_sha: &str,
) -> Result<()> {
    ensure!(
        u16::try_from(rank).is_ok(),
        "rank exceeds planner ledger namespace"
    );
    let manifest: Value = serde_json::from_reader(
        File::open(directory.join("manifest.json"))
            .context("opening integration-build manifest")?,
    )?;
    ensure!(
        manifest["build"]["sha256"].as_str() == Some(binary_sha)
            && manifest["build"]["dirty"] == false
            && manifest["build"]["skipped"] == false,
        "planner ledger requires the clean integration-build manifest for this executable"
    );
    for rev in [&manifest["main"]["sha"], &manifest["merged_tree"]] {
        ensure!(
            rev.as_str()
                .is_some_and(|s| s.len() == 40 && s.bytes().all(|b| b.is_ascii_hexdigit())),
            "missing source identity in integration-build manifest"
        );
    }
    header["schema"] = json!(1);
    header["rank"] = json!(rank);
    header["binary_sha256"] = json!(binary_sha);
    header["main"] = manifest["main"]["sha"].clone();
    header["tree"] = manifest["merged_tree"].clone();
    Ok(())
}

pub(crate) fn open_at(
    directory: &Path,
    rank: usize,
    mut header: Value,
    binary_sha: &str,
) -> Result<Recording> {
    ensure!(!enabled(), "planner ledger already open");
    identify_stream(directory, rank, &mut header, binary_sha)?;
    let path = directory.join(format!("rank-{rank}.jsonl"));
    let file = OpenOptions::new()
        .create_new(true)
        .write(true)
        .mode(0o600)
        .open(&path)
        .with_context(|| format!("creating planner ledger {}", path.display()))?;
    let start_ns = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos() as u64;
    // Supported multi-rank serving uses one process and one thread per rank.
    // Detect accidental mixing even across runs of the very same binary.
    static BOOT: OnceLock<String> = OnceLock::new();
    header["boot_id"] =
        json!(BOOT.get_or_init(|| format!("{start_ns:x}-{:x}", std::process::id())));
    header["start_unix_ns"] = json!(start_ns);
    let mut stream = Stream {
        output: BufWriter::with_capacity(128 * 1024, file),
        scratch: Vec::with_capacity(64 * 1024),
        started: Instant::now(),
        next: 0,
        trace_ns: 0,
        rounds: 0,
    };
    stream.record("header", header)?;
    OUTPUT.with_borrow_mut(|slot| *slot = Some(Output::Full(stream)));
    set_decision_origin(rank as u64);
    MODE.set(Mode::Full);
    Ok(Recording)
}

#[inline]
pub(crate) fn event<T: Serialize>(kind: &'static str, data: impl FnOnce() -> T) {
    if !enabled() {
        return;
    }
    if fleet::gate_closed() {
        fleet::abandon_active(fleet::Abort::Budget);
        return;
    }
    event_enabled(kind, data);
}

#[inline]
pub(crate) fn event_raw(
    kind: &'static str,
    write_data: impl FnOnce(&mut json_wire::BudgetVecWriter<'_>) -> std::io::Result<()>,
) {
    if !enabled() {
        return;
    }
    if fleet::gate_closed() {
        fleet::abandon_active(fleet::Abort::Budget);
        return;
    }
    event_raw_enabled(kind, write_data);
}

#[cold]
fn event_raw_enabled(
    kind: &str,
    write_data: impl FnOnce(&mut json_wire::BudgetVecWriter<'_>) -> std::io::Result<()>,
) {
    let start = Instant::now();
    let failed = OUTPUT.with_borrow_mut(|slot| {
        let stream = slot.as_mut().expect("active planner ledger");
        match stream {
            Output::Full(stream) => {
                stream
                    .record_raw(kind, write_data)
                    .expect("writing planner ledger");
                stream.trace_ns += start.elapsed().as_nanos() as u64;
                None
            }
            Output::Fleet(stream) => match stream.record_raw(kind, write_data) {
                Ok(()) => {
                    let elapsed = start.elapsed().as_nanos() as u64;
                    stream.add_trace_ns(elapsed);
                    fleet::observe_event(stream.bytes(), stream.trace_ns());
                    None
                }
                Err(_) => Some(stream.failure().unwrap_or(fleet::Abort::Io)),
            },
        }
    });
    if let Some(reason) = failed {
        fleet::abandon_active(reason);
    }
}

#[cold]
fn event_enabled<T: Serialize>(kind: &str, make: impl FnOnce() -> T) {
    let start = Instant::now();
    let data = make();
    let failed = OUTPUT.with_borrow_mut(|slot| {
        let stream = slot.as_mut().expect("active planner ledger");
        match stream {
            // Discarding even one event invalidates the proof. A write error
            // must stop this traced rank, not silently turn tracing off.
            Output::Full(stream) => {
                stream.record(kind, data).expect("writing planner ledger");
                stream.trace_ns += start.elapsed().as_nanos() as u64;
                None
            }
            // Fleet recording is a diagnostic sample: a write or budget
            // failure discards the sample and never fails the serving round.
            Output::Fleet(stream) => match stream.record(kind, data) {
                Ok(()) => {
                    let elapsed = start.elapsed().as_nanos() as u64;
                    stream.add_trace_ns(elapsed);
                    fleet::observe_event(stream.bytes(), stream.trace_ns());
                    None
                }
                Err(_) => Some(stream.failure().unwrap_or(fleet::Abort::Io)),
            },
        }
    });
    if let Some(reason) = failed {
        fleet::abandon_active(reason);
    }
}

impl Recording {
    /// Only the normal stop path seals a stream; panic/abort/kill cannot turn
    /// its surviving prefix into a successful exact-replay receipt.
    pub(crate) fn finish(self) -> Result<()> {
        OUTPUT.with_borrow_mut(|slot| {
            let stream = slot.take().expect("active planner ledger");
            let mut stream = match stream {
                Output::Full(stream) => stream,
                Output::Fleet(stream) => {
                    drop(stream);
                    bail!("fleet stream reached the full-ledger seal");
                }
            };
            stream.output.flush()?;
            stream.record("end", json!({"records_before_end":stream.next, "rounds":stream.rounds, "event_ns":stream.trace_ns}))?;
            stream.output.flush().context("sealing planner ledger")
        })?;
        MODE.set(Mode::Off);
        Ok(())
    }
}

impl Drop for Recording {
    fn drop(&mut self) {
        if MODE.get() == Mode::Full {
            MODE.set(Mode::Off);
        }
        OUTPUT.with_borrow_mut(|slot| {
            if matches!(slot, Some(Output::Full(_))) {
                *slot = None;
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disabled_ledger_does_not_evaluate_payload() {
        event::<()>("decision", || {
            panic!("collected a disabled planner snapshot")
        });
    }

    #[test]
    fn a_voted_decision_retains_its_origin_across_rank_streams() {
        let dir = std::env::temp_dir().join(format!("ember-ledger-origins-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let sha = "1".repeat(64);
        let manifest = json!({"main":{"sha":"1".repeat(40)}, "merged_tree":"2".repeat(40),
            "build":{"sha256":sha,"dirty":false,"skipped":false}});
        std::fs::write(dir.join("manifest.json"), manifest.to_string()).unwrap();
        let ((leader_boot, leader_id), (peer_boot, peer_id)) = std::thread::scope(|scope| {
            let record = |rank| {
                let writer = open_at(&dir, rank, json!({}), &sha).unwrap();
                let decision = next_decision_id();
                writer.finish().unwrap();
                let file = std::fs::read_to_string(dir.join(format!("rank-{rank}.jsonl"))).unwrap();
                let header: Value = serde_json::from_str(file.lines().next().unwrap()).unwrap();
                (header["data"]["boot_id"].clone(), decision)
            };
            let follower = scope.spawn(move || record(1));
            (record(0), follower.join().unwrap())
        });
        assert_eq!(leader_boot, peer_boot);
        assert_eq!((leader_id, peer_id), (1, (1 << 48) | 1));
        std::fs::remove_dir_all(dir).unwrap();
    }
}
