//! The default-on per-round generation journal (kind `round`).
//!
//! The request summary answers what a turn cost end to end. This record
//! answers the layer below it, per request and per decode round: which live
//! lanes ran together, how many tokens a round emitted, how deep the drafts
//! survived, and the graph's own device time. It exists because the exact
//! per-round ledger (`EMBER_PROFILE_STEPS`) is opt-in and a served fleet does
//! not run with a diagnostic switch on.
//!
//! One row is one lane's committed round. A row never owns its request id as
//! a string: `request` indexes the batch's `requests` table, which carries
//! each id once. A reader joins a row to the `request` event by
//! `(request id, generation, slot)`. Rows are buffered and submitted as a
//! batch; the journal's writer thread serialises them, so a 32-lane round pays
//! no disk I/O and no JSON on the serving thread.
//!
//! Device time is a batch-level property, not a lane property. One launch's
//! CUDA-event window covers every lane the graph carries, so the batch holds
//! [`RoundLaunch`] samples and a row only references the launch it committed
//! in (`launch`). Summing `device_us` over rows would multiply a shared graph
//! by its lane count; a reader must sum distinct `launch` indices instead.
//! The numbers are the always-on pair `device_perf.rs` already reads after the
//! completion wait: no event, sync, fence or query is added here. A missing
//! pair is absent, never a measured zero.
//!
//! Timing is occurrence, not envelope. `origin_unix_us` plus a
//! [`RoundMeta::at_us`] monotonic offset gives the round's wall position even
//! though the journal envelope is stamped when the writer thread receives the
//! batch. A residency park or stall record with its own occurrence time can
//! therefore be attributed to the round it delayed.
//!
//! The module is inert with no journal handle (a follower, a unit fixture, an
//! absent collector): the note methods are one `Option` check and allocate
//! nothing. The boot self-test window is skipped by the caller.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::io;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Serialize, Serializer};

use super::round_trace::RoundArm;
use crate::serve::active_lanes;
use crate::serve::device_perf::Shape;
use crate::serve::journal::wire::{
    push_envelope_head, push_i64, push_json_str, push_opt_u32, push_u16, push_u32, push_u64,
    push_usize,
};
use crate::serve::journal::{Journal, JournalWriter, Row, SCHEMA};

/// Buffered lane-round rows before a batch is moved to the writer thread.
const FLUSH_ROWS: usize = 1024;
/// Upper bound on recycled batch vector capacities so a single large flush
/// never pins oversized scratch allocations indefinitely.
const MAX_RECYCLED_BATCH_CAP: usize = FLUSH_ROWS * 4;
/// Longest a closed round's rows wait for company before a batch is submitted.
const FLUSH_INTERVAL: Duration = Duration::from_secs(1);
/// Maximum physical slot index cached in the direct per-batch intern hint table
/// (covers all 512 physical slots per rank at C2048).
const MAX_SLOT_HINTS: usize = 512;
/// Initial reservation for per-batch `rounds` and `launches` tables (a C=32
/// batch flushes at 1024 rows = 32 rounds).
const BATCH_META_RESERVE: usize = 36;

#[derive(Clone, Default)]
struct SlotHint {
    epoch: u32,
    serial: u32,
    generation: i64,
    id: Option<Arc<str>>,
}

/// Fast non-cryptographic hasher for the per-batch request-id intern table
/// (cleared every `FLUSH_ROWS` rows).
#[derive(Default)]
struct BatchIdHasher(u64);

impl Hasher for BatchIdHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = if self.0 == 0 {
            0xcbf29ce484222325u64
        } else {
            self.0
        };
        let mut chunks = bytes.chunks_exact(8);
        for chunk in &mut chunks {
            let word = u64::from_ne_bytes(chunk.try_into().expect("8-byte chunk"));
            h = (h ^ word).wrapping_mul(0x9e3779b97f4a7c15);
        }
        for &b in chunks.remainder() {
            h = (h ^ u64::from(b)).wrapping_mul(0x100000001b3);
        }
        self.0 = h;
    }

    #[inline]
    fn finish(&self) -> u64 {
        self.0 ^ (self.0 >> 33)
    }
}

type BatchIdMap = HashMap<Arc<str>, u32, BuildHasherDefault<BatchIdHasher>>;

fn unix_us() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_micros() as u64
}

/// One executed signed speculative graph. A dense graph has no shape.
///
/// `family` names the executed graph's phase: the signed `(B, W, P)` alone
/// cannot separate a split verifier from a fused graph that signs the same
/// extents.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub(crate) struct RoundShape {
    pub batch: u32,
    pub width: u32,
    pub packed: u32,
    pub family: &'static str,
}

impl RoundShape {
    fn of(shape: Shape) -> Option<Self> {
        match shape {
            Shape::Dense | Shape::Prefill => None,
            Shape::Spec(key) => Some(Self {
                batch: u32::try_from(key.batch).unwrap_or(u32::MAX),
                width: u32::try_from(key.width).unwrap_or(u32::MAX),
                packed: u32::try_from(key.packed).unwrap_or(u32::MAX),
                family: key.family.name(),
            }),
        }
    }
}

/// One world round (or one single-request round) in the batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub(crate) struct RoundMeta {
    /// Unique boot ordinal. The wave driver's own step counter resets at a
    /// wave boundary, so this is the joinable round identity.
    pub step: i64,
    /// End of the round, monotonic microseconds from `origin_unix_us`.
    pub at_us: u64,
    pub lanes: u16,
    pub active_requests: u16,
}

/// One measured launch in the batch. `device_us` covers the graph, not one
/// lane; `lanes` is the live-lane class the existing device account keys the
/// sample by.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub(crate) struct RoundLaunch {
    /// Index into the batch's `rounds` table.
    pub round: u32,
    pub lanes: u16,
    pub shape: Option<RoundShape>,
    pub device_us: u32,
    pub wait_us: u32,
    pub wall_us: u32,
}

/// One interned request id. `requests` serialises as an array of id strings;
/// a row's `request` is its position.
pub(crate) struct RoundName(Arc<str>);

impl Serialize for RoundName {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.0)
    }
}

/// One committed lane-round.
///
/// `offered` and `accepted` are drafts, not tokens; a dense row carries zero
/// for both. `accepted_mask` bit `d` is set when draft depth `d + 1` survived,
/// so `popcount == accepted` and a depth at or past `offered` was not tried.
/// `emitted` is the host-released round token count.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub(crate) struct RoundRow {
    /// Index into the batch's `rounds` table.
    pub round: u32,
    /// Index into the batch's `requests` table.
    pub request: u32,
    pub generation: i64,
    pub slot: i64,
    pub arm: RoundArm,
    pub offered: u16,
    pub accepted: u16,
    pub accepted_mask: u64,
    pub emitted: u32,
    /// Index into the batch's `launches` table, or `None` when the round's
    /// event pair was unreadable. Never a zero-time stand-in.
    pub launch: Option<u32>,
}

/// One writer-thread batch of round rows. The journal envelope supplies
/// `schema`, `ts_us` and `kind`.
#[derive(Serialize)]
pub(crate) struct RoundBatch {
    pub rank: usize,
    /// Unix microseconds the monotonic offsets below are relative to.
    pub origin_unix_us: u64,
    pub rounds: Vec<RoundMeta>,
    pub requests: Vec<RoundName>,
    pub launches: Vec<RoundLaunch>,
    pub rows: Vec<RoundRow>,
}

/// Reusable empty batch buffers returned by the writer thread after it
/// serializes a `RoundBatch`, eliminating repeated `Vec` alloc/free cycles on
/// steady-state C32+ waves.
struct RoundBatchBuffers {
    rounds: Vec<RoundMeta>,
    requests: Vec<RoundName>,
    launches: Vec<RoundLaunch>,
    rows: Vec<RoundRow>,
}

struct RoundBatchRow {
    ts_us: u64,
    batch: RoundBatch,
    recycle: Arc<Mutex<Option<RoundBatchBuffers>>>,
}

fn write_round_batch_line(buf: &mut Vec<u8>, ts_us: u64, batch: &RoundBatch) {
    // Pre-size for typical ~140 B per lane-round row so one batch formats with
    // zero reallocations.
    buf.reserve(batch.rows.len().saturating_mul(148) + 256);
    push_envelope_head(buf, SCHEMA, ts_us, "round");
    buf.extend_from_slice(b"{\"rank\":");
    push_usize(buf, batch.rank);
    buf.extend_from_slice(b",\"origin_unix_us\":");
    push_u64(buf, batch.origin_unix_us);
    buf.extend_from_slice(b",\"rounds\":[");
    for (idx, meta) in batch.rounds.iter().enumerate() {
        if idx > 0 {
            buf.push(b',');
        }
        buf.extend_from_slice(b"{\"step\":");
        push_i64(buf, meta.step);
        buf.extend_from_slice(b",\"at_us\":");
        push_u64(buf, meta.at_us);
        buf.extend_from_slice(b",\"lanes\":");
        push_u16(buf, meta.lanes);
        buf.extend_from_slice(b",\"active_requests\":");
        push_u16(buf, meta.active_requests);
        buf.push(b'}');
    }
    buf.extend_from_slice(b"],\"requests\":[");
    for (idx, name) in batch.requests.iter().enumerate() {
        if idx > 0 {
            buf.push(b',');
        }
        push_json_str(buf, &name.0);
    }
    buf.extend_from_slice(b"],\"launches\":[");
    for (idx, launch) in batch.launches.iter().enumerate() {
        if idx > 0 {
            buf.push(b',');
        }
        buf.extend_from_slice(b"{\"round\":");
        push_u32(buf, launch.round);
        buf.extend_from_slice(b",\"lanes\":");
        push_u16(buf, launch.lanes);
        buf.extend_from_slice(b",\"shape\":");
        match launch.shape {
            Some(shape) => {
                buf.extend_from_slice(b"{\"batch\":");
                push_u32(buf, shape.batch);
                buf.extend_from_slice(b",\"width\":");
                push_u32(buf, shape.width);
                buf.extend_from_slice(b",\"packed\":");
                push_u32(buf, shape.packed);
                buf.extend_from_slice(b",\"family\":");
                push_json_str(buf, shape.family);
                buf.push(b'}');
            }
            None => buf.extend_from_slice(b"null"),
        }
        buf.extend_from_slice(b",\"device_us\":");
        push_u32(buf, launch.device_us);
        buf.extend_from_slice(b",\"wait_us\":");
        push_u32(buf, launch.wait_us);
        buf.extend_from_slice(b",\"wall_us\":");
        push_u32(buf, launch.wall_us);
        buf.push(b'}');
    }
    buf.extend_from_slice(b"],\"rows\":[");
    for (idx, row) in batch.rows.iter().enumerate() {
        if idx > 0 {
            buf.push(b',');
        }
        buf.extend_from_slice(b"{\"round\":");
        push_u32(buf, row.round);
        buf.extend_from_slice(b",\"request\":");
        push_u32(buf, row.request);
        buf.extend_from_slice(b",\"generation\":");
        push_i64(buf, row.generation);
        buf.extend_from_slice(b",\"slot\":");
        push_i64(buf, row.slot);
        buf.extend_from_slice(match row.arm {
            RoundArm::Dense => b",\"arm\":\"dense\",\"offered\":",
            RoundArm::Spec => b",\"arm\":\"spec\",\"offered\":",
        });
        push_u16(buf, row.offered);
        buf.extend_from_slice(b",\"accepted\":");
        push_u16(buf, row.accepted);
        buf.extend_from_slice(b",\"accepted_mask\":");
        push_u64(buf, row.accepted_mask);
        buf.extend_from_slice(b",\"emitted\":");
        push_u32(buf, row.emitted);
        buf.extend_from_slice(b",\"launch\":");
        push_opt_u32(buf, row.launch);
        buf.push(b'}');
    }
    buf.extend_from_slice(b"]}}");
}

impl Row for RoundBatchRow {
    fn ts_us(&self) -> u64 {
        self.ts_us
    }

    fn write(mut self: Box<Self>, out: &mut JournalWriter) -> io::Result<()> {
        let res = out.write_line_with(|buf| {
            write_round_batch_line(buf, self.ts_us, &self.batch);
            Ok(())
        });
        let mut rounds = std::mem::take(&mut self.batch.rounds);
        let mut requests = std::mem::take(&mut self.batch.requests);
        let mut launches = std::mem::take(&mut self.batch.launches);
        let mut rows = std::mem::take(&mut self.batch.rows);
        rounds.clear();
        requests.clear();
        launches.clear();
        rows.clear();
        if rounds.capacity() <= MAX_RECYCLED_BATCH_CAP
            && requests.capacity() <= MAX_RECYCLED_BATCH_CAP
            && launches.capacity() <= MAX_RECYCLED_BATCH_CAP
            && rows.capacity() <= MAX_RECYCLED_BATCH_CAP
        {
            if let Ok(mut slot) = self.recycle.try_lock() {
                if slot.is_none() {
                    *slot = Some(RoundBatchBuffers {
                        rounds,
                        requests,
                        launches,
                        rows,
                    });
                }
            }
        }
        res
    }
}

/// The accumulator behind [`Serving`](crate::serve::Serving).
pub(crate) struct RoundJournal {
    sink: Option<Arc<Journal>>,
    rank: usize,
    /// Monotonic origin and the wall clock at that instant, so a batch can
    /// report occurrence instead of writer-enqueue time.
    origin: Instant,
    origin_unix_us: u64,
    /// Serial -> request id for the open batch. A request's string is
    /// allocated once per batch and every lane-round in it references the
    /// serial; the batch's `requests` table makes it self-contained.
    names: Vec<RoundName>,
    /// Keyed by id, not `(generation, slot)`: a reused physical slot or a
    /// synthetic generation can never fold two different ids into one serial.
    ids: BatchIdMap,
    /// Direct slot-indexed hint cache for the active batch epoch. Every hit
    /// still verifies `names[serial] == request_id` before returning, so the
    /// id-keyed invariant is preserved without per-row string hashing.
    slot_hints: Vec<SlotHint>,
    batch_epoch: u32,
    rounds: Vec<RoundMeta>,
    open_round: Option<u32>,
    rows: Vec<RoundRow>,
    launches: Vec<RoundLaunch>,
    recycle: Arc<Mutex<Option<RoundBatchBuffers>>>,
    /// First row not yet assigned the next launch sample.
    unassigned_from: usize,
    /// A launch sample recorded before its rows were committed (the dense
    /// path reads the window at the drain, then commits the rows).
    pending: Option<(u32, RoundArm)>,
    /// Unique boot ordinal for the next round.
    round_seq: i64,
    last_flush: Instant,
}

impl Default for RoundJournal {
    fn default() -> Self {
        Self {
            sink: None,
            rank: 0,
            origin: Instant::now(),
            origin_unix_us: unix_us(),
            names: Vec::new(),
            ids: BatchIdMap::default(),
            slot_hints: Vec::new(),
            batch_epoch: 1,
            rounds: Vec::new(),
            open_round: None,
            rows: Vec::new(),
            launches: Vec::new(),
            recycle: Arc::new(Mutex::new(None)),
            unassigned_from: 0,
            pending: None,
            round_seq: 0,
            last_flush: Instant::now(),
        }
    }
}

impl RoundJournal {
    pub(crate) fn new(sink: Option<Arc<Journal>>, rank: usize) -> Self {
        Self {
            sink,
            rank,
            ..Self::default()
        }
    }

    pub(crate) fn enabled(&self) -> bool {
        self.sink.is_some()
    }

    fn at_us(&self, now: Instant) -> u64 {
        u64::try_from(now.saturating_duration_since(self.origin).as_micros()).unwrap_or(u64::MAX)
    }

    /// Open one world round. A previous round that was not closed (a failed
    /// step) is sealed here so its rows cannot inherit this round's launch.
    pub(crate) fn begin_round(&mut self, lanes: usize, active: u16) {
        if !self.enabled() {
            return;
        }
        if self.open_round.is_some() {
            self.close_round_at(Instant::now());
        }
        self.seal_round();
        if self.rounds.is_empty() {
            self.rounds.reserve(BATCH_META_RESERVE);
        }
        let step = self.next_step();
        let meta = RoundMeta {
            step,
            at_us: 0,
            lanes: u16::try_from(lanes).unwrap_or(u16::MAX),
            active_requests: active.max(u16::try_from(lanes).unwrap_or(u16::MAX)),
        };
        self.open_round = Some(u32::try_from(self.rounds.len()).unwrap_or(u32::MAX));
        self.rounds.push(meta);
    }

    /// Close the world round and submit when the batch is due. Rows stay in
    /// the buffer on an unsuccessful round: a failed round's committed rows
    /// are still evidence of what ran.
    pub(crate) fn end_round(&mut self, now: Instant) {
        if !self.enabled() {
            return;
        }
        self.close_round_at(now);
        self.seal_round();
        self.maybe_flush(now);
    }

    fn close_round_at(&mut self, now: Instant) {
        if let Some(index) = self.open_round.take() {
            let at = self.at_us(now);
            if let Some(meta) = self.rounds.get_mut(index as usize) {
                meta.at_us = at;
            }
        }
    }

    fn next_step(&mut self) -> i64 {
        let step = self.round_seq;
        self.round_seq = self.round_seq.saturating_add(1);
        step
    }

    fn seal_round(&mut self) {
        self.pending = None;
        // A row left without a launch sample never inherits the next round's.
        self.unassigned_from = self.rows.len();
    }

    /// A launch submission, before its rows commit. It closes the previous
    /// row group so a graph whose timing could not be read cannot leave its
    /// rows attached to the previous graph's window.
    pub(crate) fn note_launch(&mut self, _arm: RoundArm) {
        if !self.enabled() {
            return;
        }
        self.pending = None;
        self.unassigned_from = self.rows.len();
    }

    /// Attach one measured launch to the open round. Rows committed before the
    /// sample (the speculative path) or after it (dense) both receive the
    /// launch index; the sample itself is stored once.
    pub(crate) fn note_perf(
        &mut self,
        shape: Shape,
        lanes: usize,
        device_us: u64,
        wait_us: u64,
        wall_us: u64,
    ) {
        if !self.enabled() || matches!(shape, Shape::Prefill) {
            return;
        }
        let arm = if matches!(shape, Shape::Dense) {
            RoundArm::Dense
        } else {
            RoundArm::Spec
        };
        let round = self.current_or_single_round(lanes);
        if self.launches.is_empty() {
            self.launches.reserve(BATCH_META_RESERVE);
        }
        let index = u32::try_from(self.launches.len()).unwrap_or(u32::MAX);
        self.launches.push(RoundLaunch {
            round,
            lanes: u16::try_from(lanes).unwrap_or(u16::MAX),
            shape: RoundShape::of(shape),
            device_us: u32::try_from(device_us).unwrap_or(u32::MAX),
            wait_us: u32::try_from(wait_us).unwrap_or(u32::MAX),
            wall_us: u32::try_from(wall_us).unwrap_or(u32::MAX),
        });
        if self.unassigned_from < self.rows.len() {
            for row in &mut self.rows[self.unassigned_from..] {
                if row.arm == arm {
                    row.launch = Some(index);
                }
            }
            self.unassigned_from = self.rows.len();
            self.pending = None;
        } else {
            self.pending = Some((index, arm));
        }
    }

    fn current_or_single_round(&mut self, lanes: usize) -> u32 {
        if let Some(round) = self.open_round {
            return round;
        }
        if self.rounds.is_empty() {
            self.rounds.reserve(BATCH_META_RESERVE);
        }
        let step = self.next_step();
        let lanes = u16::try_from(lanes).unwrap_or(u16::MAX);
        self.open_round = Some(u32::try_from(self.rounds.len()).unwrap_or(u32::MAX));
        self.rounds.push(RoundMeta {
            step,
            at_us: 0,
            lanes,
            active_requests: lanes,
        });
        self.open_round.expect("just installed")
    }

    /// Append one committed lane's round.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn note_row(
        &mut self,
        arm: RoundArm,
        request_id: &str,
        generation: i64,
        slot: i64,
        lanes: u16,
        active: u16,
        offered: usize,
        accepted: usize,
        emitted: usize,
    ) {
        if !self.enabled() {
            return;
        }
        let request = self.intern_for(request_id, generation, slot, lanes);
        let round = match self.open_round {
            Some(round) => round,
            None => {
                // A single-request runner has no world round; its row opens
                // one that `end_single_round` closes.
                if self.rounds.is_empty() {
                    self.rounds.reserve(BATCH_META_RESERVE);
                }
                let step = self.next_step();
                let index = u32::try_from(self.rounds.len()).unwrap_or(u32::MAX);
                self.rounds.push(RoundMeta {
                    step,
                    at_us: 0,
                    lanes,
                    active_requests: active.max(lanes),
                });
                self.open_round = Some(index);
                index
            }
        };
        if self.rows.is_empty() {
            let target = (usize::from(lanes).max(1) * 32).min(FLUSH_ROWS);
            self.rows.reserve(target);
        }
        let offered = u16::try_from(offered).unwrap_or(u16::MAX);
        let accepted = u16::try_from(accepted).unwrap_or(u16::MAX).min(offered);
        let accepted_mask = if accepted == 0 {
            0
        } else if accepted >= 64 {
            u64::MAX
        } else {
            (1u64 << accepted) - 1
        };
        let launch = match self.pending {
            Some((index, pending_arm)) if pending_arm == arm => Some(index),
            Some(_) => {
                // A row of the other arm is not part of that graph; the
                // pending sample must not leak into its next sibling row.
                self.pending = None;
                None
            }
            None => None,
        };
        self.rows.push(RoundRow {
            round,
            request,
            generation,
            slot,
            arm,
            offered,
            accepted,
            accepted_mask,
            emitted: u32::try_from(emitted).unwrap_or(u32::MAX),
            launch,
        });
        if launch.is_some() {
            self.unassigned_from = self.rows.len();
        }
    }

    /// Close a single-request round: flush as if a world round ended.
    pub(crate) fn end_single_round(&mut self, now: Instant) {
        if !self.enabled() {
            return;
        }
        self.close_round_at(now);
        self.seal_round();
        self.maybe_flush(now);
    }

    fn set_slot_hint(&mut self, idx: usize, serial: u32, generation: i64, id: Arc<str>) {
        if idx >= self.slot_hints.len() {
            self.slot_hints.resize_with(idx + 1, SlotHint::default);
        }
        self.slot_hints[idx] = SlotHint {
            epoch: self.batch_epoch,
            serial,
            generation,
            id: Some(id),
        };
    }

    fn intern_for(&mut self, request_id: &str, generation: i64, slot: i64, lanes: u16) -> u32 {
        let slot_idx = usize::try_from(slot)
            .ok()
            .filter(|&idx| idx < MAX_SLOT_HINTS);
        let mut reused_id: Option<Arc<str>> = None;
        if let Some(idx) = slot_idx {
            if let Some(hint) = self.slot_hints.get(idx) {
                if hint.generation == generation {
                    if let Some(cached) = hint.id.as_ref() {
                        if cached.as_ref() == request_id {
                            if hint.epoch == self.batch_epoch {
                                return hint.serial;
                            }
                            reused_id = Some(Arc::clone(cached));
                        }
                    }
                }
            }
        }
        if let Some(&serial) = self.ids.get(request_id) {
            if let Some(idx) = slot_idx {
                let id_for_hint =
                    reused_id.unwrap_or_else(|| Arc::clone(&self.names[serial as usize].0));
                self.set_slot_hint(idx, serial, generation, id_for_hint);
            }
            return serial;
        }
        if self.names.is_empty() {
            self.names.reserve(usize::from(lanes).clamp(4, 64));
        }
        let serial = u32::try_from(self.names.len()).unwrap_or(u32::MAX);
        let id = reused_id.unwrap_or_else(|| Arc::from(request_id));
        self.ids.insert(Arc::clone(&id), serial);
        if let Some(idx) = slot_idx {
            self.names.push(RoundName(Arc::clone(&id)));
            self.set_slot_hint(idx, serial, generation, id);
        } else {
            self.names.push(RoundName(id));
        }
        serial
    }

    fn advance_batch_epoch(&mut self) {
        self.batch_epoch = self.batch_epoch.wrapping_add(1);
        if self.batch_epoch == 0 {
            self.slot_hints.clear();
            self.batch_epoch = 1;
        }
    }

    fn maybe_flush(&mut self, now: Instant) {
        if self.rows.len() >= FLUSH_ROWS
            || self.launches.len() >= FLUSH_ROWS
            || self.rounds.len() >= FLUSH_ROWS
            || now.saturating_duration_since(self.last_flush) >= FLUSH_INTERVAL
        {
            self.flush_at(now);
        }
    }

    /// Move the buffered batch to the writer thread. Never drops rows when the
    /// batch is large: the queue applies backpressure and the batch moves.
    pub(crate) fn flush(&mut self) {
        self.flush_at(Instant::now());
    }

    fn flush_at(&mut self, now: Instant) {
        if self.rows.is_empty() && self.launches.is_empty() && self.rounds.is_empty() {
            self.last_flush = now;
            return;
        }
        let Some(sink) = self.sink.as_ref() else {
            self.clear_buffers();
            return;
        };
        // Any round still open at an explicit stop gets its end mark here.
        if let Some(index) = self.open_round.take() {
            let at = self.at_us(now);
            if let Some(meta) = self.rounds.get_mut(index as usize) {
                meta.at_us = at;
            }
        }
        // The serials are exactly the interned rows: names are appended only
        // immediately before their first row, so the table moves as-is and a
        // row's `request` is its position.
        let recycled = self
            .recycle
            .try_lock()
            .ok()
            .and_then(|mut slot| slot.take());
        let (next_rounds, next_names, next_launches, next_rows) = match recycled {
            Some(bufs) => (bufs.rounds, bufs.requests, bufs.launches, bufs.rows),
            None => (Vec::new(), Vec::new(), Vec::new(), Vec::new()),
        };
        let batch = RoundBatch {
            rank: self.rank,
            origin_unix_us: self.origin_unix_us,
            rounds: std::mem::replace(&mut self.rounds, next_rounds),
            requests: std::mem::replace(&mut self.names, next_names),
            launches: std::mem::replace(&mut self.launches, next_launches),
            rows: std::mem::replace(&mut self.rows, next_rows),
        };
        self.ids.clear();
        self.unassigned_from = 0;
        self.pending = None;
        sink.submit_row(Box::new(RoundBatchRow {
            ts_us: sink.submission_time_us(),
            batch,
            recycle: Arc::clone(&self.recycle),
        }));
        self.advance_batch_epoch();
        self.last_flush = now;
    }

    fn clear_buffers(&mut self) {
        self.rows.clear();
        self.launches.clear();
        self.rounds.clear();
        self.names.clear();
        self.ids.clear();
        self.advance_batch_epoch();
        self.open_round = None;
        self.unassigned_from = 0;
        self.pending = None;
    }
}

impl super::Serving {
    /// Whether this rank should record round rows now. The boot self-test
    /// window is deliberately invisible: it warms graphs, it is not client
    /// traffic, and its request summary is suppressed too.
    pub(crate) fn round_journal_recording(&self) -> bool {
        self.round_journal.enabled()
            && !crate::serve::self_test::window_active(self.self_test.as_deref())
    }

    /// Move the current batch to the writer thread. Called on a clean stop and
    /// by the periodic seam; never on a per-row path.
    pub(crate) fn flush_round_journal(&mut self) {
        self.round_journal.flush();
    }

    /// One committed lane of a world round. Dense lanes emit one token and
    /// offer no draft; a speculative lane carries its own draft counts. The
    /// arm is explicit: a dense fallback keeps its sidecar, so `mtp.is_some()`
    /// is not the arm this round ran.
    pub(crate) fn note_round_journal_lane(
        &mut self,
        lane: &super::Live,
        arm: RoundArm,
        offered: usize,
        accepted: usize,
        emitted: usize,
    ) {
        if !self.round_journal_recording() {
            return;
        }
        let (offered, accepted) = if arm == RoundArm::Spec {
            (offered, accepted)
        } else {
            (0, 0)
        };
        let generation = lane
            .mtp
            .as_ref()
            .map_or(lane.resume.generation, |sidecar| sidecar.lane.generation);
        let lanes = u16::try_from(self.round_lanes).unwrap_or(u16::MAX);
        let active = active_lanes(&self.metrics);
        self.round_journal.note_row(
            arm,
            lane.public_id(),
            generation,
            lane.slot,
            lanes,
            if active == 0 { lanes } else { active },
            offered,
            accepted,
            emitted,
        );
    }

    /// One dense single-request launch: `run_contract` has no world round.
    pub(crate) fn note_round_journal_dense_single(
        &mut self,
        request_id: &str,
        generation: i64,
        emitted: usize,
    ) {
        if !self.round_journal_recording() {
            return;
        }
        let active = active_lanes(&self.metrics).max(1);
        self.round_journal.note_row(
            RoundArm::Dense,
            request_id,
            generation,
            0,
            1,
            active,
            0,
            0,
            emitted,
        );
        self.round_journal
            .end_single_round(std::time::Instant::now());
    }

    /// One committed single-request speculative round (`run_mtp`).
    pub(crate) fn note_round_journal_mtp_single(
        &mut self,
        request_id: &str,
        generation: i64,
        offered: usize,
        accepted: usize,
        emitted: usize,
    ) {
        if !self.round_journal_recording() {
            return;
        }
        let active = active_lanes(&self.metrics).max(1);
        self.round_journal.note_row(
            RoundArm::Spec,
            request_id,
            generation,
            0,
            1,
            active,
            offered,
            accepted,
            emitted,
        );
        self.round_journal
            .end_single_round(std::time::Instant::now());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serve::device_perf::ShapeFamily;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Instant;

    struct Temp(PathBuf);

    impl Temp {
        fn new() -> Self {
            static ID: AtomicUsize = AtomicUsize::new(0);
            let dir = std::env::temp_dir().join(format!(
                "ember-round-journal-{}-{}-{}",
                std::process::id(),
                unix_us(),
                ID.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }

        fn records(&self) -> Vec<serde_json::Value> {
            let dir = self.0.join("ember-request-records");
            let mut lines = Vec::new();
            for entry in fs::read_dir(dir).unwrap() {
                let text = fs::read_to_string(entry.unwrap().path()).unwrap();
                lines.extend(text.lines().map(|line| serde_json::from_str(line).unwrap()));
            }
            lines
        }

        fn bytes(&self) -> u64 {
            let dir = self.0.join("ember-request-records");
            fs::read_dir(dir)
                .unwrap()
                .map(|entry| entry.unwrap().metadata().unwrap().len())
                .sum()
        }
    }

    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn row(
        journal: &mut RoundJournal,
        arm: RoundArm,
        id: &str,
        generation: i64,
        slot: i64,
        offered: usize,
        accepted: usize,
        emitted: usize,
    ) {
        journal.note_row(
            arm, id, generation, slot, 32, 40, offered, accepted, emitted,
        );
    }

    #[test]
    fn launch_samples_attach_by_reference_in_both_commit_orders() {
        let temp = Temp::new();
        let journal = Arc::new(Journal::open_in(&temp.0).unwrap());
        let mut acc = RoundJournal::new(Some(Arc::clone(&journal)), 3);
        let at = Instant::now();
        acc.begin_round(2, 4);

        // Speculative commit: rows first, the measured launch after them.
        acc.note_launch(RoundArm::Spec);
        row(&mut acc, RoundArm::Spec, "req-a", 11, 0, 7, 3, 4);
        row(&mut acc, RoundArm::Spec, "req-b", 12, 1, 7, 7, 8);
        acc.note_perf(Shape::spec(2, 8, 64), 2, 100, 10, 200);

        // Dense commit: the drain reads the window before the rows commit.
        acc.note_launch(RoundArm::Dense);
        acc.note_perf(Shape::Dense, 2, 50, 5, 70);
        row(&mut acc, RoundArm::Dense, "req-c", 13, 2, 0, 0, 1);
        // A launch that committed no row is still evidence of device time.
        acc.note_launch(RoundArm::Dense);
        acc.note_perf(Shape::Dense, 2, 40, 0, 60);
        // Prefill is not a decode round and starts no row group.
        acc.note_perf(Shape::Prefill, 1, 9_000, 9_000, 9_000);
        acc.end_round(at);
        acc.flush();
        drop(acc);
        drop(journal);

        let events = temp.records();
        assert_eq!(events.len(), 1);
        let data = &events[0]["data"];
        assert_eq!(events[0]["kind"], "round");
        assert_eq!(data["rank"], 3);
        assert!(data["origin_unix_us"].as_u64().unwrap() > 0);
        let launches = data["launches"].as_array().unwrap();
        assert_eq!(
            launches.len(),
            3,
            "prefill and no-row launches: {launches:?}"
        );
        assert_eq!(launches[0]["shape"]["batch"], 2);
        assert_eq!(launches[0]["round"], 0);
        assert_eq!(launches[1]["shape"], serde_json::Value::Null);
        assert_eq!(launches[2]["device_us"], 40);
        let rows = data["rows"].as_array().unwrap();
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[0]["launch"], 0);
        assert_eq!(rows[1]["launch"], 0);
        assert_eq!(rows[2]["launch"], 1);
        assert_eq!(rows[0]["accepted_mask"], 0b111);
        assert_eq!(rows[1]["accepted_mask"], 0b111_1111);
        assert_eq!(rows[2]["accepted_mask"], 0);
        assert_eq!(rows[2]["offered"], 0);
        assert_eq!(rows[0]["arm"], "spec");
        assert_eq!(rows[2]["arm"], "dense");
        assert_eq!(rows[0]["round"], 0);
        let rounds = data["rounds"].as_array().unwrap();
        assert_eq!(rounds.len(), 1);
        assert!(rounds[0]["step"].as_i64().unwrap() >= 0);
    }

    /// A split verifier can sign the fused graph's extents; the journal's
    /// per-launch shape carries the family so the two rows stay distinct.
    #[test]
    fn a_split_verifier_and_a_fused_graph_keep_their_family() {
        let temp = Temp::new();
        let journal = Arc::new(Journal::open_in(&temp.0).unwrap());
        let mut acc = RoundJournal::new(Some(Arc::clone(&journal)), 0);
        acc.begin_round(6, 8);
        acc.note_launch(RoundArm::Spec);
        row(&mut acc, RoundArm::Spec, "fused", 1, 0, 7, 3, 4);
        acc.note_perf(Shape::spec(6, 8, 48), 6, 100, 10, 200);
        acc.note_launch(RoundArm::Spec);
        row(&mut acc, RoundArm::Spec, "verify", 2, 0, 7, 3, 4);
        acc.note_perf(Shape::split(ShapeFamily::Verify, 6, 8, 48), 6, 110, 10, 210);
        acc.end_round(Instant::now());
        acc.flush();
        drop(acc);
        drop(journal);

        let events = temp.records();
        let launches = events[0]["data"]["launches"].as_array().unwrap();
        assert_eq!(launches.len(), 2);
        assert_eq!(launches[0]["shape"]["family"], "fused");
        assert_eq!(launches[0]["shape"]["batch"], 6);
        assert_eq!(launches[1]["shape"]["family"], "verify");
        assert_eq!(launches[1]["shape"]["batch"], 6);
        assert_eq!(launches[1]["shape"]["packed"], 48);
    }

    #[test]
    fn an_untimed_launch_never_inherits_the_previous_window() {
        let temp = Temp::new();
        let journal = Arc::new(Journal::open_in(&temp.0).unwrap());
        let mut acc = RoundJournal::new(Some(Arc::clone(&journal)), 0);
        acc.begin_round(2, 2);
        // Timed dense group, then an untimed one in the same round.
        acc.note_launch(RoundArm::Dense);
        acc.note_perf(Shape::Dense, 2, 50, 5, 70);
        row(&mut acc, RoundArm::Dense, "timed", 1, 0, 0, 0, 1);
        acc.note_launch(RoundArm::Dense);
        row(&mut acc, RoundArm::Dense, "untimed", 2, 1, 0, 0, 1);
        acc.end_round(Instant::now());
        // One untimed spec group followed by a timed one: only the second
        // group's rows may reference its launch.
        acc.begin_round(2, 2);
        acc.note_launch(RoundArm::Spec);
        row(&mut acc, RoundArm::Spec, "spec-untimed", 3, 0, 7, 2, 3);
        acc.note_launch(RoundArm::Spec);
        row(&mut acc, RoundArm::Spec, "spec-timed", 4, 1, 7, 5, 6);
        acc.note_perf(Shape::spec(2, 8, 64), 2, 90, 9, 120);
        acc.end_round(Instant::now());
        acc.flush();
        drop(acc);
        drop(journal);

        let events = temp.records();
        let rows: Vec<_> = events
            .iter()
            .flat_map(|event| event["data"]["rows"].as_array().unwrap().iter())
            .collect();
        assert_eq!(rows.len(), 4);
        assert_eq!(rows[0]["launch"], 0);
        assert_eq!(rows[1]["launch"], serde_json::Value::Null);
        assert_eq!(rows[2]["launch"], serde_json::Value::Null);
        assert_eq!(rows[3]["launch"], 1, "the timed spec group's own window");
    }

    #[test]
    fn a_reused_slot_cannot_fold_two_request_ids_into_one_serial() {
        let temp = Temp::new();
        let journal = Arc::new(Journal::open_in(&temp.0).unwrap());
        let mut acc = RoundJournal::new(Some(Arc::clone(&journal)), 0);
        acc.begin_round(2, 2);
        // Same physical identity, different request ids inside one batch.
        row(&mut acc, RoundArm::Spec, "first-id", 7, 1, 7, 3, 4);
        row(&mut acc, RoundArm::Spec, "second-id", 7, 1, 7, 3, 4);
        acc.end_round(Instant::now());
        acc.flush();
        drop(acc);
        drop(journal);

        let events = temp.records();
        let data = &events[0]["data"];
        assert_eq!(
            data["requests"],
            serde_json::json!(["first-id", "second-id"])
        );
        let rows = data["rows"].as_array().unwrap();
        assert_eq!(rows[0]["request"], 0);
        assert_eq!(rows[1]["request"], 1);
    }

    #[test]
    fn one_id_across_rounds_is_one_name_and_rounds_have_unique_steps() {
        let temp = Temp::new();
        let journal = Arc::new(Journal::open_in(&temp.0).unwrap());
        let mut acc = RoundJournal::new(Some(Arc::clone(&journal)), 0);
        for _ in 0..2 {
            acc.begin_round(1, 1);
            acc.note_launch(RoundArm::Spec);
            row(&mut acc, RoundArm::Spec, "same-request", 40, 5, 3, 9, 2);
            acc.note_perf(Shape::spec(1, 8, 32), 1, 10, 0, 20);
            acc.end_round(Instant::now());
        }
        acc.flush();
        drop(acc);
        drop(journal);

        let events = temp.records();
        let events: Vec<_> = events
            .iter()
            .filter(|event| event["kind"] == "round")
            .collect();
        let rows: Vec<_> = events
            .iter()
            .flat_map(|event| event["data"]["rows"].as_array().unwrap().iter())
            .collect();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0]["request"], rows[1]["request"]);
        let mut steps = Vec::new();
        let mut at = Vec::new();
        for event in &events {
            assert_eq!(
                event["data"]["requests"],
                serde_json::json!(["same-request"])
            );
            for round in event["data"]["rounds"].as_array().unwrap() {
                steps.push(round["step"].as_i64().unwrap());
                at.push(round["at_us"].as_u64().unwrap());
            }
        }
        assert_eq!(steps.len(), 2);
        assert_ne!(steps[0], steps[1], "round ordinals must not repeat");
        assert!(at[1] >= at[0], "monotonic round occurrence: {at:?}");
        // accepted is clamped to offered, so a malformed short offer cannot
        // claim nine accepted drafts.
        assert_eq!(rows[0]["accepted"], 3);
        assert_eq!(rows[0]["accepted_mask"], 0b111);
    }

    #[test]
    fn a_mismatched_arm_never_inherits_the_pending_launch() {
        let temp = Temp::new();
        let journal = Arc::new(Journal::open_in(&temp.0).unwrap());
        let mut acc = RoundJournal::new(Some(Arc::clone(&journal)), 0);
        acc.begin_round(1, 1);
        acc.note_launch(RoundArm::Dense);
        acc.note_perf(Shape::Dense, 1, 10, 0, 20);
        // A speculative row after a dense sample: it is not part of the dense
        // graph, so the pending window must not attach to it.
        row(&mut acc, RoundArm::Spec, "spec", 1, 0, 7, 1, 2);
        acc.note_perf(Shape::spec(1, 8, 32), 1, 30, 0, 40);
        acc.end_round(Instant::now());
        acc.flush();
        drop(acc);
        drop(journal);

        let events = temp.records();
        let rows = events[0]["data"]["rows"].as_array().unwrap();
        assert_eq!(rows.len(), 1);
        // The row links to its own speculative graph (index 1), never the
        // dense window that was pending when it arrived.
        assert_eq!(rows[0]["launch"], 1);
        let launches = events[0]["data"]["launches"].as_array().unwrap();
        assert_eq!(launches.len(), 2);
        assert_eq!(launches[0]["shape"], serde_json::Value::Null);
        assert_eq!(launches[1]["shape"]["batch"], 1);
    }

    #[test]
    fn a_disabled_accumulator_is_inert() {
        let mut acc = RoundJournal::default();
        assert!(!acc.enabled());
        acc.begin_round(32, 40);
        acc.note_launch(RoundArm::Spec);
        row(&mut acc, RoundArm::Spec, "request", 1, 0, 7, 3, 4);
        acc.note_perf(Shape::spec(32, 8, 128), 32, 1_000, 100, 2_000);
        acc.end_round(Instant::now());
        acc.flush();
        assert!(acc.rows.is_empty());
        assert!(acc.launches.is_empty());
        assert!(acc.names.is_empty());
        assert!(acc.rounds.is_empty());
        assert_eq!(acc.rows.capacity(), 0);
        assert_eq!(acc.launches.capacity(), 0);
        assert_eq!(acc.names.capacity(), 0);
        assert_eq!(acc.rounds.capacity(), 0);
        assert_eq!(acc.ids.capacity(), 0);
        assert_eq!(acc.slot_hints.capacity(), 0);
    }

    #[test]
    fn slot_hint_reuses_arc_across_batches_and_preserves_id_isolation() {
        let temp = Temp::new();
        let journal = Arc::new(Journal::open_in(&temp.0).unwrap());
        let mut acc = RoundJournal::new(Some(Arc::clone(&journal)), 0);

        // Batch 1: warm slot 0, then reuse (slot=0, gen=1) with a different id,
        // plus negative and >= MAX_SLOT_HINTS slots.
        acc.begin_round(4, 4);
        row(&mut acc, RoundArm::Spec, "req-alpha", 1, 0, 7, 3, 4);
        row(&mut acc, RoundArm::Spec, "req-alpha", 1, 0, 7, 4, 5);
        row(&mut acc, RoundArm::Spec, "req-beta", 1, 0, 7, 2, 3);
        row(&mut acc, RoundArm::Spec, "req-neg", 2, -1, 7, 1, 2);
        row(
            &mut acc,
            RoundArm::Spec,
            "req-high",
            3,
            MAX_SLOT_HINTS as i64,
            7,
            1,
            2,
        );
        row(
            &mut acc,
            RoundArm::Spec,
            "req-high",
            3,
            MAX_SLOT_HINTS as i64,
            7,
            1,
            2,
        );
        let beta_ptr_batch1 = Arc::as_ptr(&acc.names[1].0);
        assert_eq!(acc.names.len(), 4);
        assert_eq!(acc.slot_hints.len(), 1);
        acc.end_round(Instant::now());
        acc.flush();

        // Batch 2: req-beta continues on (slot=0, gen=1) and reuses its cached Arc<str>.
        acc.begin_round(1, 1);
        row(&mut acc, RoundArm::Spec, "req-beta", 1, 0, 7, 5, 6);
        assert_eq!(acc.names.len(), 1);
        assert_eq!(Arc::as_ptr(&acc.names[0].0), beta_ptr_batch1);
        // Simulate batch_epoch wraparound and verify stale hints cannot match.
        acc.end_round(Instant::now());
        acc.batch_epoch = u32::MAX;
        acc.flush();
        assert_eq!(acc.batch_epoch, 1);
        assert!(acc.slot_hints.is_empty());

        // Batch 3 after wraparound: fresh interning produces valid serial 0.
        acc.begin_round(1, 1);
        row(&mut acc, RoundArm::Spec, "req-gamma", 1, 0, 7, 2, 3);
        acc.end_round(Instant::now());
        acc.flush();
        drop(acc);
        drop(journal);

        let events = temp.records();
        assert_eq!(events.len(), 3);
        assert_eq!(
            events[0]["data"]["requests"],
            serde_json::json!(["req-alpha", "req-beta", "req-neg", "req-high"])
        );
        let b1_rows = events[0]["data"]["rows"].as_array().unwrap();
        assert_eq!(b1_rows[0]["request"], 0);
        assert_eq!(b1_rows[1]["request"], 0);
        assert_eq!(b1_rows[2]["request"], 1);
        assert_eq!(b1_rows[3]["request"], 2);
        assert_eq!(b1_rows[4]["request"], 3);
        assert_eq!(b1_rows[5]["request"], 3);
        assert_eq!(
            events[1]["data"]["requests"],
            serde_json::json!(["req-beta"])
        );
        assert_eq!(events[1]["data"]["rows"][0]["request"], 0);
        assert_eq!(
            events[2]["data"]["requests"],
            serde_json::json!(["req-gamma"])
        );
        assert_eq!(events[2]["data"]["rows"][0]["request"], 0);
    }

    #[test]
    fn round_batch_direct_wire_matches_serde_byte_for_byte() {
        #[derive(Serialize)]
        struct RefLine<'a> {
            schema: &'static str,
            ts_us: u64,
            kind: &'static str,
            data: &'a RoundBatch,
        }
        let batch = RoundBatch {
            rank: 0,
            origin_unix_us: 1_700_000_000_123_456,
            rounds: vec![
                RoundMeta {
                    step: 0,
                    at_us: 0,
                    lanes: 1,
                    active_requests: 1,
                },
                RoundMeta {
                    step: 42,
                    at_us: 18_500,
                    lanes: 32,
                    active_requests: 64,
                },
            ],
            requests: vec![
                RoundName(Arc::from("chatcmpl-c32-0")),
                RoundName(Arc::from("req\"with\\escapes\n")),
            ],
            launches: vec![
                RoundLaunch {
                    round: 0,
                    lanes: 1,
                    shape: None,
                    device_us: 2_100,
                    wait_us: 90,
                    wall_us: 2_300,
                },
                RoundLaunch {
                    round: 1,
                    lanes: 32,
                    shape: Some(RoundShape {
                        batch: 32,
                        width: 8,
                        packed: 128,
                        family: "packed",
                    }),
                    device_us: 18_000,
                    wait_us: 1_100,
                    wall_us: 22_000,
                },
            ],
            rows: vec![
                RoundRow {
                    round: 0,
                    request: 0,
                    generation: -1,
                    slot: 0,
                    arm: RoundArm::Dense,
                    offered: 0,
                    accepted: 0,
                    accepted_mask: 0,
                    emitted: 1,
                    launch: None,
                },
                RoundRow {
                    round: 1,
                    request: 1,
                    generation: 99,
                    slot: 31,
                    arm: RoundArm::Spec,
                    offered: 7,
                    accepted: 4,
                    accepted_mask: 0b1111,
                    emitted: 5,
                    launch: Some(1),
                },
            ],
        };
        let ts_us = 1_700_000_001_000_000;
        let expected = serde_json::to_vec(&RefLine {
            schema: SCHEMA,
            ts_us,
            kind: "round",
            data: &batch,
        })
        .unwrap();
        let mut got = Vec::new();
        write_round_batch_line(&mut got, ts_us, &batch);
        assert_eq!(got, expected);
    }

    /// C32 producer + writer cost, no CUDA. Ignored: run explicitly with
    /// `--ignored --nocapture`. Timing is reported, never asserted.
    #[test]
    #[ignore = "CPU cost receipt: run with --ignored --nocapture"]
    fn c32_round_journal_producer_and_writer_cost() {
        const LANES: usize = 32;
        const ROUNDS: u64 = 512;
        let temp = Temp::new();
        let journal = Arc::new(Journal::open_in(&temp.0).unwrap());
        let mut acc = RoundJournal::new(Some(Arc::clone(&journal)), 0);
        let ids: Vec<String> = (0..LANES)
            .map(|lane| format!("chatcmpl-c32-{lane}"))
            .collect();

        let begun = Instant::now();
        for _ in 0..ROUNDS {
            acc.begin_round(LANES, LANES as u16);
            acc.note_launch(RoundArm::Spec);
            for (lane, id) in ids.iter().enumerate() {
                // One request per lane, 7 offered / 4 accepted / 5 released.
                acc.note_row(
                    RoundArm::Spec,
                    id,
                    i64::try_from(lane).unwrap() + 1,
                    i64::try_from(lane).unwrap(),
                    LANES as u16,
                    LANES as u16,
                    7,
                    4,
                    5,
                );
            }
            acc.note_perf(Shape::spec(LANES, 8, 128), LANES, 18_000, 1_100, 22_000);
            acc.end_round(Instant::now());
        }
        acc.flush();
        let producer = begun.elapsed();
        drop(acc);
        let draining = Instant::now();
        drop(journal);
        let drain = draining.elapsed();
        let bytes = temp.bytes();

        let mut absent = RoundJournal::default();
        let begun = Instant::now();
        for _ in 0..ROUNDS {
            absent.begin_round(LANES, LANES as u16);
            absent.note_launch(RoundArm::Spec);
            for (lane, id) in ids.iter().enumerate() {
                absent.note_row(
                    RoundArm::Spec,
                    id,
                    i64::try_from(lane).unwrap() + 1,
                    i64::try_from(lane).unwrap(),
                    LANES as u16,
                    LANES as u16,
                    7,
                    4,
                    5,
                );
            }
            absent.note_perf(Shape::spec(LANES, 8, 128), LANES, 18_000, 1_100, 22_000);
            absent.end_round(Instant::now());
        }
        let absent_producer = begun.elapsed();

        println!(
            "round-journal c32: rounds={ROUNDS} lane_rows={} requests={} producer_us={} \
             drain_us={} file_bytes={bytes} bytes_per_lane_row={:.1} \
             absent_producer_us={}",
            ROUNDS as usize * LANES,
            ids.len(),
            producer.as_micros(),
            drain.as_micros(),
            bytes as f64 / (ROUNDS as f64 * LANES as f64),
            absent_producer.as_micros(),
        );
        assert_eq!(ROUNDS as usize * LANES, 16_384);
        assert!(bytes > 0);
    }

    #[test]
    fn dp_ep_decode_rounds_open_seal_and_flush_boundedly() {
        let temp = Temp::new();
        let journal = Arc::new(Journal::open_in(&temp.0).unwrap());
        let mut serving = crate::serve::tests::replay_serving(false, &[], false);
        serving.round_journal = RoundJournal::new(Some(Arc::clone(&journal)), 0);

        // 40 rounds × 32 lanes = 1,280 rows (> FLUSH_ROWS = 1,024): must flush
        // automatically mid-epoch without ever calling `flush_round_journal()`.
        for r in 0..40usize {
            serving.begin_dp_ep_decode_round(32, true);
            serving.round_journal.note_launch(RoundArm::Spec);
            for lane in 0..32usize {
                let id = format!("chatcmpl-dp-ep-{lane}");
                serving.round_journal.note_row(
                    RoundArm::Spec,
                    &id,
                    (r as i64) + 1,
                    lane as i64,
                    32,
                    32,
                    4,
                    2,
                    3,
                );
            }
            serving
                .round_journal
                .note_perf(Shape::spec(32, 4, 128), 32, 100, 10, 150);
            serving.finish_dp_ep_decode_round(true);
            assert!(
                serving.round_journal.rows.len() < FLUSH_ROWS,
                "round {r}: buffered rows must stay strictly below FLUSH_ROWS ({FLUSH_ROWS}), got {}",
                serving.round_journal.rows.len()
            );
        }
        // Only the post-flush remainder (40 - 32 = 8 rounds × 32 = 256 rows)
        // remains buffered in RAM before final flush.
        assert_eq!(serving.round_journal.rows.len(), 8 * 32);
        assert_eq!(serving.round_journal.rounds.len(), 8);
        assert_eq!(serving.round_journal.launches.len(), 8);
        assert!(serving.round_journal.open_round.is_none());

        serving.flush_round_journal();
        drop(serving);
        drop(journal);

        let events = temp.records();
        assert_eq!(
            events.len(),
            2,
            "expected 1 automatic mid-epoch flush + 1 final flush"
        );
        let first_rows = events[0]["data"]["rows"].as_array().unwrap().len();
        let second_rows = events[1]["data"]["rows"].as_array().unwrap().len();
        assert_eq!(first_rows, 32 * 32);
        assert_eq!(second_rows, 8 * 32);
        let mut steps = Vec::new();
        for ev in &events {
            for round in ev["data"]["rounds"].as_array().unwrap() {
                steps.push(round["step"].as_i64().unwrap());
            }
        }
        assert_eq!(steps.len(), 40);
        for pair in steps.windows(2) {
            assert!(pair[1] > pair[0], "round steps must strictly advance");
        }
    }

    #[test]
    fn zero_live_dp_ep_round_skips_empty_meta_but_flushes_overdue_batch() {
        let temp = Temp::new();
        let journal = Arc::new(Journal::open_in(&temp.0).unwrap());
        let mut serving = crate::serve::tests::replay_serving(false, &[], false);
        serving.round_journal = RoundJournal::new(Some(Arc::clone(&journal)), 0);

        // Idle barrier round on an empty journal appends zero metadata.
        serving.begin_dp_ep_decode_round(0, true);
        serving.finish_dp_ep_decode_round(true);
        assert!(serving.round_journal.rounds.is_empty());
        assert!(serving.round_journal.rows.is_empty());

        // One active round followed by an overdue zero-live barrier round must
        // flush the active round without inventing an extra zero-lane RoundMeta.
        serving.begin_dp_ep_decode_round(2, false);
        serving.round_journal.note_launch(RoundArm::Dense);
        serving.round_journal.note_perf(Shape::Dense, 2, 50, 5, 70);
        row(
            &mut serving.round_journal,
            RoundArm::Dense,
            "req-1",
            1,
            0,
            0,
            0,
            1,
        );
        serving.finish_dp_ep_decode_round(true);
        assert_eq!(serving.round_journal.rounds.len(), 1);

        serving.round_journal.last_flush =
            Instant::now() - FLUSH_INTERVAL - Duration::from_millis(10);
        serving.begin_dp_ep_decode_round(0, false);
        serving.finish_dp_ep_decode_round(true);
        assert!(serving.round_journal.rounds.is_empty());
        assert!(serving.round_journal.rows.is_empty());

        drop(serving);
        drop(journal);

        let events = temp.records();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0]["data"]["rounds"].as_array().unwrap().len(), 1);
        assert_eq!(events[0]["data"]["rows"].as_array().unwrap().len(), 1);
    }

    #[test]
    fn perf_only_rounds_flush_at_launch_ceiling() {
        let temp = Temp::new();
        let journal = Arc::new(Journal::open_in(&temp.0).unwrap());
        let mut acc = RoundJournal::new(Some(Arc::clone(&journal)), 0);
        let now = Instant::now();
        for _ in 0..(FLUSH_ROWS + 5) {
            acc.note_perf(Shape::spec(4, 8, 32), 4, 80, 5, 110);
            acc.end_round(now);
        }
        assert_eq!(acc.launches.len(), 5);
        assert_eq!(acc.rounds.len(), 5);
        acc.flush();
        drop(acc);
        drop(journal);

        let events = temp.records();
        assert_eq!(events.len(), 2);
        assert_eq!(
            events[0]["data"]["launches"].as_array().unwrap().len(),
            FLUSH_ROWS
        );
        assert_eq!(events[1]["data"]["launches"].as_array().unwrap().len(), 5);
    }
}
