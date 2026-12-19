//! The boot's first wave against a later one (#998, FIRST WAVE).
//!
//! Before #1100 a lone MTP lane whose budget prepares a successor it cannot
//! queue (`LengthOverCeiling`) stalled its step 0 for `MAILBOX_TIMEOUT` on the
//! boot's first wave, and took 7.3 ms on waves 4 and 5 of the same boot
//! (c56205). The successor S's ticket was armed at its stage, so the table's
//! worker was parked on S's ring sequence, and the transfer stream's head was
//! the `stream_wait_value32` on S's staging flag ([`enqueue_frame_copy`]).
//! Step 0 then settled the running round R on the serving thread
//! (`settle_spec_round` → `read_spec_round` → `copy_spec_round`, the
//! unqueued branch): the completion table through the readback arena, then
//! the pending page. On a boot's first speculative round both are first uses.
//! The arena grows from the prefill's 4 KiB to 16 KiB for the 6,144 B table
//! ([`arena_growth`]: `cuMemHostAlloc`, then `cuMemFreeHost` of the old
//! arena), and the pending page is allocated ([`pending_page_allocates`]). A
//! page-locked allocation is a device-wide synchronization, so the host waited
//! for the transfer stream. The stream waited for the worker, the worker
//! waited for S's graph, and the host launches S only after step 0. The
//! worker's timeout broke that cycle, and S's launch at step 1 read the
//! timeout. On a later wave both buffers are already sized, nothing
//! synchronizes, and the same refusal settles at once.
//!
//! The sizing rules are production's, and so are the worker, the delivery
//! and the ring handshake. Two things are stand-ins. The device-wide sync is
//! [`OneTable::implicit_sync`]: the CPU build's `Pinned` is plain memory, so
//! the harness models the sync. On an unpublished ring dependency it advances
//! the worker's deadline instead of waiting out `MAILBOX_TIMEOUT`.

use super::abort_fuzz::Launch;
use super::abort_lookahead::OneTable;
use super::*;
use crate::session::pending_page_allocates;
use crate::session::readback::arena_growth;

/// gb202's `completion_records`, `int64[2, 16, 24]`
/// (`docs/92-mtp-acceptance.md` §2.3).
const COMPLETION_TABLE_BYTES: usize = 2 * 16 * 24 * 8;
/// `request_pending_token`, `int64[16]` (`docs/10-inference-plan.md`).
const PENDING_PAGE_BYTES: usize = 16 * 8;
/// One completion row's eight header words: a prefill rung's state-transfer
/// read (`read_record_header`).
const HEADER_BYTES: usize = 8 * 8;

/// Which world a schedule starts from: a boot's first wave, or a wave after
/// one complete request has run every first-use path once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Start {
    Cold,
    Warm,
}

impl Start {
    pub(super) const BOTH: [Start; 2] = [Start::Cold, Start::Warm];

    /// The arm's name in a fuzz's `*_START` variable.
    pub(super) fn name(self) -> &'static str {
        match self {
            Start::Cold => "cold",
            Start::Warm => "warm",
        }
    }
}

/// The serving thread's lazily sized page-locked buffers on a round's read
/// path: the session's readback arena and `Serving::pending_page`.
#[derive(Default)]
pub(super) struct ReadPath {
    arena: Option<usize>,
    pending_page: Option<usize>,
    /// Each first-use allocation in order, and the unpublished ring sequence
    /// its sync waited out (if any).
    pub(super) allocations: Vec<(&'static str, Option<i64>)>,
}

impl ReadPath {
    /// A page-locked allocation: the device-wide sync, then the buffer.
    fn allocate(&mut self, table: &OneTable, what: &'static str) {
        self.allocations.push((what, table.implicit_sync()));
    }

    /// One synchronous readback of `len` bytes through the arena.
    fn read(&mut self, table: &OneTable, len: usize) {
        if let Some(grown) = arena_growth(self.arena, len) {
            self.allocate(table, "readback arena");
            self.arena = Some(grown);
        }
    }

    /// Whether [`Self::settle_round`] would allocate, i.e. synchronize.
    pub(super) fn first_use(&self) -> bool {
        arena_growth(self.arena, COMPLETION_TABLE_BYTES).is_some()
            || pending_page_allocates(self.pending_page, PENDING_PAGE_BYTES)
    }

    /// A prefill rung's completion-row header read.
    pub(super) fn prefill_row(&mut self, table: &OneTable) {
        self.read(table, HEADER_BYTES);
    }

    /// `copy_spec_round` with no queued copy: the whole completion table,
    /// then the pending words.
    pub(super) fn settle_round(&mut self, table: &OneTable) {
        self.read(table, COMPLETION_TABLE_BYTES);
        if pending_page_allocates(self.pending_page, PENDING_PAGE_BYTES) {
            self.allocate(table, "pending page");
            self.pending_page = Some(PENDING_PAGE_BYTES);
        }
    }
}

/// One serving loop on one table: the delivery, its read path and the
/// submission sequence.
struct Rank {
    table: OneTable,
    reads: ReadPath,
    sequence: i64,
}

/// What step 0 of the short-budget request did.
struct Step0 {
    /// The first-use allocations step 0 made and their ring dependencies.
    allocations: Vec<(&'static str, Option<i64>)>,
    /// S's drain at step 1.
    step1: Result<()>,
}

impl Rank {
    fn new() -> Self {
        Self {
            table: OneTable::new(),
            reads: ReadPath::default(),
            sequence: 0,
        }
    }

    /// Arm and launch the next round; its graph publishes the ring sequence.
    fn launch(&mut self) -> Launch {
        self.sequence += 1;
        let launch = self.table.arm_launch(self.sequence).expect("arm");
        self.table.publish(launch.sequence);
        launch
    }

    /// The serving-stream sync before a drain, then the drain.
    fn drain(&mut self, launch: Launch) -> Result<()> {
        self.table.await_signal(launch.frame, launch.generation);
        let drained = self.table.delivery.finish();
        drop(launch.guard);
        drained
    }

    /// A request that runs to its end: its last round has no successor, so
    /// nothing is parked when it settles. It sizes both buffers.
    fn complete_request(&mut self) {
        self.reads.prefill_row(&self.table);
        let round = self.launch();
        self.drain(round).expect("a round with no successor drains");
        self.reads.settle_round(&self.table);
    }

    /// The c56196 request: a lone lane whose budget prepares a successor S it
    /// cannot queue behind the running round R. `armed_at_stage` is the
    /// pre-#1100 order (`stage_spec_round(during_flight)` armed S's ticket);
    /// otherwise S's ticket is armed at its launch, as #1100 does.
    fn short_budget_request(&mut self, armed_at_stage: bool) -> Step0 {
        self.reads.prefill_row(&self.table);
        // Step 0: R launches with its ticket.
        let running = self.launch();
        // `finish_spec_round` stages S while R is on the device.
        let successor = self.sequence + 1;
        let staged = armed_at_stage.then(|| self.table.arm_launch(successor).expect("arm S"));
        // `queued_launch_refusal` refuses S behind R: S stays staged and
        // unlaunched. `settle_spec_round` syncs the serving stream, drains R
        // and reads what R wrote.
        self.drain(running).expect("R drains");
        let before = self.reads.allocations.len();
        self.reads.settle_round(&self.table);
        let allocations = self.reads.allocations[before..].to_vec();
        // Step 1: S launches and its graph publishes.
        self.sequence = successor;
        let successor =
            staged.unwrap_or_else(|| self.table.arm_launch(self.sequence).expect("arm S"));
        self.table.publish(self.sequence);
        let step1 = self.drain(successor);
        Step0 { allocations, step1 }
    }
}

fn rank(start: Start) -> Rank {
    let mut rank = Rank::new();
    if start == Start::Warm {
        rank.complete_request();
    }
    rank
}

#[cfg(not(feature = "cuda"))]
#[test]
fn the_first_wave_blocks_step_0_in_the_readback_arena_behind_an_armed_refused_successor() {
    let step = rank(Start::Cold).short_budget_request(true);
    // R's arena growth cannot finish until the worker times out waiting
    // for S (sequence 2). The pending page finds the transfer stream drained.
    assert_eq!(
        step.allocations,
        [("readback arena", Some(2)), ("pending page", None)]
    );
    let error = format!("{:#}", step.step1.expect_err("S read its worker's timeout"));
    assert!(
        error.contains("mailbox did not publish sequence 2 in time"),
        "{error}"
    );
}

#[cfg(not(feature = "cuda"))]
#[test]
fn a_later_wave_settles_the_same_refusal_at_once() {
    let step = rank(Start::Warm).short_budget_request(true);
    assert!(
        step.allocations.is_empty(),
        "a sized read path allocated again: {:?}",
        step.allocations
    );
    step.step1
        .expect("S's graph published before its worker timed out");
}

#[cfg(not(feature = "cuda"))]
#[test]
fn without_a_staged_ticket_the_first_wave_allocates_without_waiting() {
    let step = rank(Start::Cold).short_budget_request(false);
    assert_eq!(
        step.allocations,
        [("readback arena", None), ("pending page", None)]
    );
    step.step1.expect("#1100's order: S armed at its launch");
}
