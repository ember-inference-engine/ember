//! Seeded schedules of the abort class over one real Engram table (#998).
//!
//! #1064 was found by hand: one cancellation word was shared by a staged
//! successor's captured mailbox job and a joiner's deferred gather queued
//! behind it, so the successor's fence failed the joiner. This harness makes
//! that class searchable. Each seed draws one schedule of the orderings the
//! serving loop produces on a rank: captured launches armed behind a running
//! one (a staged successor), ring publications, drains, a successor's fence
//! (its launch guard's drop), a wave-scoped delivery abort with and without
//! the joiner's own abandonment, a joiner's deferred gather and its rung,
//! the joiner's client hanging up, and a stop. Every operation is the
//! production one on the real worker thread: `MailboxDelivery::abort` /
//! `abort_at_stop` are [`abort_action`] over this table's words,
//! `EngramTicketGuard`, `prefetch_prefill_rows_deferred`,
//! `complete_prefetch_with`, `finish`, and `PendingPrefetch::drop`.
//!
//! The invariant is the class's: **a request that was not itself cancelled
//! never observes a cancellation.** A joiner's rung whose own client is
//! connected, whose own wave did not abort and that saw no stop must complete
//! and drain `Ok`; a launch that was published and drained with no abort since
//! it was armed must drain `Ok`. A stop is terminal (the rank exits), and a
//! joiner caught by it may fail typed.
//!
//! The arming helper mirrors `MailboxDelivery::arm` without its CUDA copy;
//! the ordering rules the schedule obeys are the serving loop's (two frames,
//! one outstanding deferred gather per table, a joiner's rung only once no
//! launch is outstanding, a fence of a lone outstanding launch), so a failure
//! is a production ordering, not a harness artifact.
//!
//! One rule is a bound, not an ordering: at most [`PARKED_GATHERS`] deferred
//! gathers are sent while the newest captured job is armed and its graph is
//! unlaunched (the admission arm, then one `pre_admit_next_join` after the
//! first joiner dropped). The worker is parked on that job's ring wait and
//! abandoned gathers stay queued, so the job channel (`STAGING_FRAMES` deep)
//! holds exactly that many. With the bound lifted, seed 1004219 sends a third
//! gather: the serving thread blocks in `send` behind the ring wait it would
//! itself release by launching, and the launch fails `mailbox did not publish
//! sequence 2 in time` after `MAILBOX_TIMEOUT`.
//!
//! First-wave state is a dimension (#998, FIRST WAVE): every seed runs once
//! from a cold world (a fresh table, a worker that has run no job, and a read
//! path whose page-locked buffers are unallocated) and once from a warm one
//! (the same table after one complete request: a joiner's gather and rung,
//! then two launches drained and read). Both arms draw the same schedule and
//! keep the same invariants. A drain is followed by the settle's read path
//! ([`ReadPath`]); on the cold arm its first use is a device-wide sync, and
//! that sync must never wait on a parked worker.
//!
//! `abort_fuzz_smoke` runs in the PR gate (`cargo test`); the nightly sweep is
//! `tools/abort-fuzz START:END` (`ABORT_FUZZ_START=cold|warm` pins one arm).

use super::abort_lookahead::OneTable;
use super::first_wave::{ReadPath, Start};
use super::*;

/// The PR gate's seed count: about a second of debug-build wall time.
const SMOKE_SEEDS: u64 = 256;
/// Operations per schedule before the final settle.
const STEPS: usize = 32;
/// Deferred gathers the serving loop can send behind one parked captured job.
const PARKED_GATHERS: usize = 2;

/// SplitMix64: deterministic and dependency-free, so a seed replays exactly.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Op {
    /// Arm a captured launch: the running round's or a staged successor's.
    Arm,
    /// The graph publishes the newest armed launch's ring sequence.
    Publish,
    /// The oldest published launch's drain (`finish_engram_delivery`), then
    /// the settle's read path for what it wrote.
    Finish,
    /// A lone outstanding launch is fenced: its guard drops while armed.
    Fence,
    /// A wave-scoped seam aborts the delivery (`fence_queued_spec`,
    /// `release_completion_lanes`, `decode_step_and_fence`).
    Abort,
    /// The joiner's own wave is abandoned: the abort plus its pending dropped.
    WaveAbort,
    /// A joiner's deferred gather for its next rung.
    Defer,
    /// The joiner's client hangs up: its pending drops.
    HangUp,
    /// The joiner's rung completes its gather and drains its ticket.
    Rung,
    /// SIGINT: the stop-form abort. Terminal.
    Stop,
}

/// One armed captured launch. Dropped before the table (field order in
/// [`Schedule`]), so a guard never outlives its delivery.
pub(super) struct Launch {
    pub(super) guard: EngramTicketGuard,
    pub(super) generation: u32,
    pub(super) frame: usize,
    pub(super) sequence: i64,
    published: bool,
}

struct Schedule {
    launches: std::collections::VecDeque<Launch>,
    joiner: Option<PendingPrefetch>,
    table: OneTable,
    sequence: i64,
    token: u32,
    /// Deferred gathers sent since the newest launch was armed while it is
    /// still unpublished (the worker is parked on its ring wait).
    parked_gathers: usize,
    /// The settle's page-locked read buffers: unallocated on a cold world.
    reads: ReadPath,
    /// Whether a first-use sync ran while a launch was outstanding.
    synced_under_launch: bool,
    /// The world the schedule started from, for the replay line.
    start: Start,
    trace: Vec<Op>,
}

impl OneTable {
    /// `MailboxDelivery::arm` for one captured launch, without the CUDA copy:
    /// the ring handshake, the generation and frame cursor, the frame's error
    /// clear, the job stamped with the table's word, and the ticket and guard.
    pub(super) fn arm_launch(&mut self, sequence: i64) -> Result<Launch> {
        let previous = self.delivery.state.borrow().last_armed;
        if let Some(previous) = previous {
            self.delivery.wait_for_ring_consumed(previous)?;
        }
        let (generation, frame) = {
            let mut state = self.delivery.state.borrow_mut();
            state.generation = state.generation.wrapping_add(1);
            if state.generation == 0 {
                state.generation = 1;
            }
            let frame = state.next_frame;
            state.next_frame = (state.next_frame + 1) % STAGING_FRAMES;
            (state.generation, frame)
        };
        let table = &self.delivery.tables[0];
        table.error.clear(frame);
        // SAFETY: the ring is this table's `Vec<i64>` of `ring_words` words,
        // owned by the `OneTable` for the worker's whole life; the worker reads
        // the same word atomically.
        unsafe { AtomicI64::from_ptr(table.ring_flag()).store(0, Ordering::Release) };
        table
            .sender
            .as_ref()
            .expect("the worker is running")
            .send(Job {
                sequence,
                rows: DSV41_HEADS,
                generation,
                frame,
                cancel_generation: table.cancel_generation.load(Ordering::Acquire),
                ids: None,
                prefetch: None,
                coalesce: CoalesceHint::Auto,
            })
            .map_err(|_| anyhow::anyhow!("the mailbox worker is gone"))?;
        {
            let mut state = self.delivery.state.borrow_mut();
            state.last_armed = Some(generation);
            state.pending_frame = Some(frame);
            let graph = state.intern_graph("decode1");
            state.tickets.push_back(Ticket {
                generation,
                frame,
                graph,
                sequence,
                tokens: 1,
                live_tokens: 1,
                rows: DSV41_HEADS,
                launch_ns: 0,
                host_prefetch: false,
                _held_prefetches: Vec::new(),
            });
        }
        Ok(Launch {
            guard: self.delivery.guard(generation),
            generation,
            frame,
            sequence,
            published: false,
        })
    }

    /// The launched graph's ring publication.
    pub(super) fn publish(&self, sequence: i64) {
        // SAFETY: as in `arm_launch`.
        unsafe {
            AtomicI64::from_ptr(self.delivery.tables[0].ring_flag())
                .store(sequence, Ordering::Release)
        };
    }

    /// The model stream sync before a drain: the frame's HtoD waits on the
    /// worker's staging flag, so the drain runs after the worker signalled.
    pub(super) fn await_signal(&self, frame: usize, generation: u32) {
        let deadline = Instant::now() + MAILBOX_TIMEOUT;
        while self.flags[frame].load(Ordering::Acquire) != generation {
            assert!(Instant::now() < deadline, "frame {frame} never signalled");
            thread::yield_now();
        }
    }
}

impl Schedule {
    fn new(start: Start) -> Self {
        let mut schedule = Self {
            launches: std::collections::VecDeque::new(),
            joiner: None,
            table: OneTable::new(),
            sequence: 0,
            token: 0,
            parked_gathers: 0,
            reads: ReadPath::default(),
            synced_under_launch: false,
            start,
            trace: Vec::with_capacity(STEPS + 12),
        };
        if start == Start::Warm {
            schedule.warm_up();
        }
        schedule
    }

    /// One complete request before the schedule: a joiner's gather and rung,
    /// then a round and its successor, each launched, drained and read. It
    /// draws nothing from the seed and leaves the state [`Self::enabled`]
    /// reads as a cold table has it, so both arms take the same schedule.
    fn warm_up(&mut self) {
        use Op::*;
        for op in [Defer, Rung, Arm, Publish, Arm, Finish, Publish, Finish] {
            self.apply(u64::MAX, op);
        }
        assert!(self.launches.is_empty() && self.joiner.is_none() && !self.reads.first_use());
        self.synced_under_launch = false;
        self.trace.clear();
    }

    /// The operations the serving loop can take from this state.
    fn enabled(&self) -> Vec<Op> {
        let mut ops = Vec::with_capacity(10);
        // Two frames; a successor is armed only behind a launched round, so
        // the previous ring sequence is published (`arm` waits on it).
        if self.launches.len() < STAGING_FRAMES
            && self.launches.back().is_none_or(|launch| launch.published)
        {
            ops.push(Op::Arm);
        }
        if self.launches.back().is_some_and(|launch| !launch.published) {
            ops.push(Op::Publish);
        }
        if self.launches.front().is_some_and(|launch| launch.published) {
            ops.push(Op::Finish);
        }
        // `fence_staged_round` runs once the previous round settled.
        if self.launches.len() == 1 {
            ops.push(Op::Fence);
        }
        ops.push(Op::Abort);
        match self.joiner {
            None if self.parked_gathers < PARKED_GATHERS => ops.push(Op::Defer),
            None => {}
            Some(_) => {
                ops.push(Op::HangUp);
                ops.push(Op::WaveAbort);
                // A joiner's rung launches only at a boundary with no
                // outstanding launch (`step_prefetched`, `world_join_pending`).
                if self.launches.is_empty() {
                    ops.push(Op::Rung);
                }
            }
        }
        ops.push(Op::Stop);
        ops
    }

    fn fail(&self, seed: u64, what: String) -> ! {
        let start = self.start.name();
        panic!(
            "MISMATCH seed {seed} from {start}: {what}\n  trace: {:?}\n  replay: \
             ABORT_FUZZ_START={start} ABORT_FUZZ_SEEDS={seed}:{seed} tools/abort-fuzz",
            self.trace
        );
    }

    /// Apply one operation; `Ok(false)` ends the schedule (a stop).
    fn apply(&mut self, seed: u64, op: Op) -> bool {
        self.trace.push(op);
        match op {
            Op::Arm => {
                self.sequence += 1;
                match self.table.arm_launch(self.sequence) {
                    Ok(launch) => {
                        self.launches.push_back(launch);
                        self.parked_gathers = 0;
                    }
                    Err(error) => self.fail(seed, format!("arm failed: {error:#}")),
                }
            }
            Op::Publish => {
                let launch = self.launches.back_mut().expect("enabled");
                launch.published = true;
                self.parked_gathers = 0;
                let sequence = launch.sequence;
                self.table.publish(sequence);
            }
            Op::Finish => {
                let launch = self.launches.pop_front().expect("enabled");
                self.table.await_signal(launch.frame, launch.generation);
                // Nothing aborted this launch since it was armed: any abort
                // removes every outstanding launch from the schedule.
                if let Err(error) = self.table.delivery.finish() {
                    self.fail(
                        seed,
                        format!(
                            "launch {} was not cancelled but its drain failed: {error:#}",
                            launch.generation
                        ),
                    );
                }
                drop(launch.guard);
                self.read_round(seed);
            }
            Op::Fence => {
                let launch = self.launches.pop_back().expect("enabled");
                self.parked_gathers = 0;
                drop(launch.guard);
            }
            Op::Abort => self.abort_launches(),
            Op::WaveAbort => {
                self.abort_launches();
                self.joiner = None;
            }
            Op::Defer => {
                self.token = (self.token + 1) % 64;
                self.joiner = Some(self.table.defer_gather(self.token));
                if self.launches.back().is_some_and(|launch| !launch.published) {
                    self.parked_gathers += 1;
                }
            }
            Op::HangUp => self.joiner = None,
            Op::Rung => {
                let pending = self.joiner.take().expect("enabled");
                if let Err(error) = self.table.complete(pending) {
                    self.fail(
                        seed,
                        format!("a joiner nobody cancelled failed its rung: {error:#}"),
                    );
                }
                if let Err(error) = self.table.delivery.finish() {
                    self.fail(
                        seed,
                        format!("a joiner nobody cancelled failed its drain: {error:#}"),
                    );
                }
            }
            Op::Stop => {
                self.table.delivery.abort_at_stop();
                for launch in self.launches.drain(..) {
                    drop(launch.guard);
                }
                // The stop may cancel the joiner; it must then say so, typed.
                if let Some(pending) = self.joiner.take() {
                    if let Err(error) = self.table.complete(pending) {
                        let text = format!("{error:#}");
                        if !text.contains("mailbox delivery cancelled") {
                            self.fail(seed, format!("a stopped joiner failed untyped: {text}"));
                        }
                    }
                }
                return false;
            }
        }
        true
    }

    /// A delivery abort: every outstanding launch belongs to the aborting
    /// wave; the joiner does not.
    fn abort_launches(&mut self) {
        self.table.delivery.abort();
        self.parked_gathers = 0;
        for launch in self.launches.drain(..) {
            drop(launch.guard);
        }
    }

    /// Drain what is left the way a wave ends: publish and finish every
    /// launch, then the joiner's rung.
    fn settle(&mut self, seed: u64) {
        while let Some(launch) = self.launches.back() {
            let op = if launch.published {
                Op::Finish
            } else {
                Op::Publish
            };
            self.apply(seed, op);
        }
        if self.joiner.is_some() {
            self.apply(seed, Op::Rung);
        }
    }

    /// The settle's reads of the drained round. A first use is a device-wide
    /// sync: the device runs every launched graph, which publishes its ring
    /// sequence, and the host waits for each armed frame's worker signal. A
    /// ticket armed for a graph not yet launched would hold it for
    /// `MAILBOX_TIMEOUT`: the pre-#1100 first wave.
    fn read_round(&mut self, seed: u64) {
        if !self.reads.first_use() {
            self.reads.settle_round(&self.table);
            return;
        }
        for launch in self.launches.iter().filter(|launch| !launch.published) {
            self.table.publish(launch.sequence);
        }
        self.synced_under_launch |= !self.launches.is_empty();
        let before = self.reads.allocations.len();
        self.reads.settle_round(&self.table);
        if let Some((what, sequence)) = self.reads.allocations[before..]
            .iter()
            .find_map(|(what, parked)| parked.map(|sequence| (what, sequence)))
        {
            self.fail(
                seed,
                format!("the {what}'s first-use sync waited on unpublished sequence {sequence}"),
            );
        }
    }
}

/// What one schedule reached.
#[derive(Clone, Copy, Default)]
struct Reached {
    /// The #1064 ordering: a fence or abort while a joiner's gather was
    /// outstanding, then that joiner's rung.
    crossed: bool,
    /// A first-use sync with a launch outstanding.
    synced_under_launch: bool,
}

/// Run one seed's schedule from `start`.
fn run(seed: u64, start: Start) -> Reached {
    let mut rng = Rng(seed);
    let mut schedule = Schedule::new(start);
    let (mut aborted_under_joiner, mut crossed) = (false, false);
    let reached = |schedule: &Schedule, crossed| Reached {
        crossed,
        synced_under_launch: schedule.synced_under_launch,
    };
    for _ in 0..STEPS {
        let ops = schedule.enabled();
        let mut op = ops[rng.below(ops.len())];
        // A stop ends the schedule; keep most schedules long.
        if op == Op::Stop && rng.below(4) != 0 {
            op = ops[0];
        }
        match op {
            Op::Fence | Op::Abort if schedule.joiner.is_some() => aborted_under_joiner = true,
            Op::Defer => aborted_under_joiner = false,
            Op::Rung => crossed |= aborted_under_joiner,
            _ => {}
        }
        if !schedule.apply(seed, op) {
            return reached(&schedule, crossed);
        }
    }
    if schedule.joiner.is_some() {
        crossed |= aborted_under_joiner;
    }
    schedule.settle(seed);
    reached(&schedule, crossed)
}

/// The arms `ABORT_FUZZ_START` selects: `cold`, `warm`, or both (unset).
fn starts() -> Vec<Start> {
    match std::env::var("ABORT_FUZZ_START").as_deref() {
        Err(_) | Ok("both") => Start::BOTH.to_vec(),
        Ok("cold") => vec![Start::Cold],
        Ok("warm") => vec![Start::Warm],
        Ok(other) => panic!("ABORT_FUZZ_START must be cold, warm or both, got {other:?}"),
    }
}

/// One arm's counts over a band.
#[derive(Clone, Copy, Default)]
struct Counts {
    crossed: u64,
    synced_under_launch: u64,
}

/// Run `seeds` from each start in `starts`, print the rate the CI log quotes,
/// and return each arm's counts.
fn sweep(seeds: std::ops::RangeInclusive<u64>, starts: &[Start]) -> Vec<(Start, Counts)> {
    let count = seeds.end() - seeds.start() + 1;
    starts
        .iter()
        .map(|&start| {
            let started = Instant::now();
            let mut counts = Counts::default();
            for seed in seeds.clone() {
                let reached = run(seed, start);
                counts.crossed += u64::from(reached.crossed);
                counts.synced_under_launch += u64::from(reached.synced_under_launch);
            }
            let elapsed = started.elapsed().as_secs_f64();
            println!(
                "abort fuzz ({start:?}): {count} schedule(s) in {elapsed:.2} s ({:.0} \
                 schedules/s), {} crossed an abort under a live joiner, {} ran a first-use sync \
                 under a launch; no cancellation reached a request that was not cancelled",
                count as f64 / elapsed.max(1e-9),
                counts.crossed,
                counts.synced_under_launch,
            );
            (start, counts)
        })
        .collect()
}

/// The PR gate. It also requires the seeds to reach the ordering #1064 fixed,
/// so a schedule change that stops reaching it fails here rather than passing
/// vacuously.
#[cfg(not(feature = "cuda"))]
#[test]
fn abort_fuzz_smoke() {
    for (start, counts) in sweep(0..=SMOKE_SEEDS - 1, &Start::BOTH) {
        assert!(
            counts.crossed >= SMOKE_SEEDS / 16,
            "{start:?}: only {} of {SMOKE_SEEDS} smoke seeds abort under a live joiner and \
             then run its rung; the gate would not see #1064",
            counts.crossed
        );
        // The cold arm must reach the first wave's hazard; the warm arm's
        // read path is sized and never syncs.
        match start {
            Start::Cold => assert!(
                counts.synced_under_launch >= SMOKE_SEEDS / 16,
                "only {} cold smoke seeds run a first-use sync with a launch outstanding",
                counts.synced_under_launch
            ),
            Start::Warm => assert_eq!(counts.synced_under_launch, 0),
        }
    }
}

/// The nightly band: `ABORT_FUZZ_SEEDS=START:END` (inclusive).
#[cfg(not(feature = "cuda"))]
#[test]
#[ignore = "nightly sweep; run through tools/abort-fuzz"]
fn abort_fuzz_sweep() {
    let band = std::env::var("ABORT_FUZZ_SEEDS").unwrap_or_else(|_| "1000000:1009999".into());
    let (start, end) = band
        .split_once(':')
        .and_then(|(start, end)| Some((start.parse().ok()?, end.parse().ok()?)))
        .unwrap_or_else(|| panic!("ABORT_FUZZ_SEEDS must be START:END, got {band:?}"));
    assert!(start <= end, "ABORT_FUZZ_SEEDS {band} is empty");
    sweep(start..=end, &starts());
}
