//! The round account: one speculative round's host wall, from one `sync`
//! return to the next, partitioned into named spans (#998 "name the rest").
//!
//! A [`RoundClock`] lives on the opt-in step timeline
//! ([`crate::profile::StepLog`]) and is absent with it, so the shipped path
//! takes one `Option` branch and reads no clock. At any instant exactly one
//! span is current; [`Serving::acct`] charges the time since the last switch
//! to the span being left. Every instant between two cuts therefore lands in
//! exactly one span, and [`RoundSpan::Unaccounted`] is time spent outside an
//! instrumented region (a region ends with [`Serving::acct_leave`]), measured
//! the same way rather than computed as a residual. The wall is measured
//! independently, as the distance between the two cut instants.
//!
//! A barrier's own split (to the slowest peer's arrival, then the wake) is
//! known only after it returns, so it is *carved* out of the span that paid
//! it ([`Serving::acct_carve`]): the moved time leaves one field and enters
//! another, and the sum is unchanged.
//!
//! The cut is the round's completion wait (the watched `stream_sync` in
//! `stage_spec_wave` and in `run_mtp`; `wait_spec_round` in
//! `settle_spec_round`; the gated launch on the CPU replay, which has no
//! device). The account a round's step record carries is therefore the cycle
//! that *ends* at its sync: the previous round's readback, commit and
//! publication tail, the boundary between them, and this round's staging,
//! launch and wait.
//!
//! The one-lane pipeline (`decode_spec_pipeline` / `decode_queued_step`) keeps
//! one cut per completion wait but reorders the cycle: the successor is
//! staged *and* queued on the device during the round in front of it, so the
//! cycle that ends at round N's wait holds N-1's readback, commit, publication
//! and record, the boundary, and N+1's board, frame, H2D, build and launch.
//! `Sync` is then the residual after that host work, not N's device time, and
//! `Launch` is N+1's launch; the sum is still exactly the host wall between
//! the two completion returns. A boundary that drops a queued round refuses no
//! cut, so it taints the cycle instead and the next one is not steady.

use std::cell::Cell;
use std::time::Instant;

use super::Serving;

mod wait_census;
use wait_census::{watched, ThreadMark};
pub use wait_census::{Parks, RoundCensus, ThreadUse};

/// One named span of a round's host wall, in wall order from a sync return.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RoundSpan {
    /// The completion wait (the watched `stream_sync` and the stall shape it
    /// names, the readback-stream copy's wait on the one-lane pipeline): on a
    /// pipelined cycle, the residual after the host work this cycle overlapped
    /// with the round's device run.
    Sync,
    /// Consuming the launch's Engram delivery after the wait.
    EngramFinish,
    /// The `wake` event probe and timeline close: a profiling cost that
    /// exists only while the step timeline is on.
    WakeProbe,
    /// Completion-table, pending-word, confidence and survival readbacks.
    Read,
    /// Record validation and the per-lane `commit_validated` transaction.
    Commit,
    /// The sidecar and learner work in the per-lane loop (`observe_round`,
    /// forecast, pricing, round-trace rows).
    Learn,
    /// `apply_mtp_commit`: token publication to the lane's sink. A streaming
    /// lane that may defer keeps only the state update here; its frames move
    /// to [`RoundSpan::Render`].
    Publish,
    /// After the per-lane loop: pricing close, census, the serial-round
    /// record, the step record and the round's trace lines.
    Record,
    /// The world round line, the metric merge and `settle_decoded_lanes`.
    Settle,
    /// The boundary's local admission work (live/deferred publication, the
    /// held queue, joiner admission).
    Admission,
    /// The admission boundary and confirmation barriers: to the last rank's
    /// arrival, then this rank's wake.
    AdmitWait,
    AdmitWake,
    /// Page growth for the planned decode and the decode-time page grow.
    Pages,
    /// `submit_step_plan`'s local work, including the leader's pricing.
    Plan,
    /// The step-plan board: to the last rank's arrival, then the wake.
    PlanWait,
    PlanWake,
    /// Refusals, retirements, the done-lane sweep and the successor prefund.
    Retire,
    /// Joiner prefill turns.
    Prefill,
    /// The wave-end checks and `finish_wave`. On a wave's last boundary it
    /// also holds the time until the next wave's first round, in a cycle
    /// `begin_wave` marks not steady.
    FinishWave,
    /// The rest of the boundary loop: cohort trace, boundary bookkeeping and
    /// the per-step state hand-off around the decode call.
    Loop,
    /// `decode_step_and_fence` / `decode_step` / `decode_step_ready` before
    /// the stage agreement: world round open, settlements, fallback plans.
    Ready,
    /// The decode-stage agreement's local work.
    StageAgree,
    /// The stage agreement board: to the last rank's arrival, then the wake.
    StageWait,
    StageWake,
    /// The cohort vote and any settled-cohort vote.
    Vote,
    /// The cohort plan's dispatch and `decode_spec_group`'s prelude up to
    /// staging.
    Prelude,
    /// The PLE mailbox fetch.
    Ple,
    /// The wave sequence and the speculative frame build.
    Frame,
    /// The frame's async host-to-device enqueue.
    H2d,
    /// The graph lookup/build and the spec-step trace line.
    Build,
    /// Engram tokens, launch-event arming and the Engram delivery begin.
    EngramArm,
    /// The launch gate (and a vote's gate): to the last rank's arrival, then
    /// this rank's wake.
    GateWait,
    GateWake,
    /// The graph launch, less the gate. A pipelined one-lane cycle holds two:
    /// the boundary's round and the successor queued behind it.
    Launch,
    /// The previous round's deferred publications, rendered into one batch
    /// after this round's launch while the device computes (detokenize, stop
    /// cut, SSE framing; per lane).
    Render,
    /// The one channel send that gives the rendered batch to the publication
    /// thread, whatever the lane count. The per-lane writer wakes run on that
    /// thread.
    Handoff,
    /// The successor prepared after a launch: the wide window's plan and
    /// host frame, or the one-lane pipeline's queue decision and vote, its
    /// budget checks, and whatever of its preparation no narrower span names.
    Successor,
    /// Same-stream read-ahead submission, including any wait in the driver.
    /// Separate from launch arming and the explicit stream sync.
    ReadEnqueue,
    /// Outside every instrumented region.
    Unaccounted,
}

/// The number of spans, the length of [`RoundAccount::us`].
pub(crate) const SPANS: usize = RoundSpan::Unaccounted as usize + 1;

impl RoundSpan {
    /// Every span in wall order; `ALL[s as usize] == s`.
    pub(crate) const ALL: [RoundSpan; SPANS] = [
        Self::Sync,
        Self::EngramFinish,
        Self::WakeProbe,
        Self::Read,
        Self::Commit,
        Self::Learn,
        Self::Publish,
        Self::Record,
        Self::Settle,
        Self::Admission,
        Self::AdmitWait,
        Self::AdmitWake,
        Self::Pages,
        Self::Plan,
        Self::PlanWait,
        Self::PlanWake,
        Self::Retire,
        Self::Prefill,
        Self::FinishWave,
        Self::Loop,
        Self::Ready,
        Self::StageAgree,
        Self::StageWait,
        Self::StageWake,
        Self::Vote,
        Self::Prelude,
        Self::Ple,
        Self::Frame,
        Self::H2d,
        Self::Build,
        Self::EngramArm,
        Self::GateWait,
        Self::GateWake,
        Self::Launch,
        Self::Render,
        Self::Handoff,
        Self::Successor,
        Self::ReadEnqueue,
        Self::Unaccounted,
    ];

    /// The step-timeline key: `acct_<name>_us`.
    pub(crate) fn key(self) -> &'static str {
        match self {
            Self::Sync => "acct_sync_us",
            Self::EngramFinish => "acct_engram_finish_us",
            Self::WakeProbe => "acct_wake_probe_us",
            Self::Read => "acct_read_us",
            Self::Commit => "acct_commit_us",
            Self::Learn => "acct_learn_us",
            Self::Publish => "acct_publish_us",
            Self::Record => "acct_record_us",
            Self::Settle => "acct_settle_us",
            Self::Admission => "acct_admission_us",
            Self::AdmitWait => "acct_admit_wait_us",
            Self::AdmitWake => "acct_admit_wake_us",
            Self::Pages => "acct_pages_us",
            Self::Plan => "acct_plan_us",
            Self::PlanWait => "acct_plan_wait_us",
            Self::PlanWake => "acct_plan_wake_us",
            Self::Retire => "acct_retire_us",
            Self::Prefill => "acct_prefill_us",
            Self::FinishWave => "acct_finish_wave_us",
            Self::Loop => "acct_loop_us",
            Self::Ready => "acct_ready_us",
            Self::StageAgree => "acct_stage_agree_us",
            Self::StageWait => "acct_stage_wait_us",
            Self::StageWake => "acct_stage_wake_us",
            Self::Vote => "acct_vote_us",
            Self::Prelude => "acct_prelude_us",
            Self::Ple => "acct_ple_us",
            Self::Frame => "acct_frame_us",
            Self::H2d => "acct_h2d_us",
            Self::Build => "acct_build_us",
            Self::EngramArm => "acct_engram_arm_us",
            Self::GateWait => "acct_gate_wait_us",
            Self::GateWake => "acct_gate_wake_us",
            Self::Launch => "acct_launch_us",
            Self::Render => "acct_render_us",
            Self::Handoff => "acct_handoff_us",
            Self::Successor => "acct_successor_us",
            Self::ReadEnqueue => "acct_read_enqueue_us",
            Self::Unaccounted => "acct_unaccounted_us",
        }
    }
}

/// One closed cycle: every span in µs, the wall between the two cut
/// instants, and whether the cycle is a steady round (no wave start, dense or
/// queued step, and not the first cycle after the clock started).
///
/// The one-lane pipeline's steady round *is* the queued step — the successor
/// is already on the device when its lane's next boundary runs — so
/// `decode_queued_step` does not taint it: each pipelined cycle ends at its
/// own completion wait and holds one round's host work. Only a boundary that
/// drops a queued round (its lane ended, so nothing will be read) taints, and
/// a cycle the record did not take (a retried round) makes the next one not
/// steady.
///
/// The ns partition sums to the wall exactly (every switch and the cut read
/// one instant that ends one span and starts the next); `us` is rounded
/// cumulatively (`us[i] = round(Σns[..=i]) - round(Σns[..i])`) so
/// `Σ us == wall_us` holds in µs too.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RoundAccount {
    pub us: [u64; SPANS],
    pub wall_us: u64,
    pub steady: bool,
    /// This one-lane round's frame was prepared during the previous round's
    /// device window (device-queued or taken from a staged successor). `None`
    /// on a grouped/wide/dense record, which is not the one-request shape.
    pub queued: Option<bool>,
    /// Why the round staged its own frame, when `queued == Some(false)`;
    /// `Some("none")` when it did not, matching the round line's token.
    pub queue_reason: Option<&'static str>,
    /// The cycle's wait census: switches, CPU time and barrier parks.
    pub census: RoundCensus,
}

impl RoundAccount {
    /// This account as `acct_*` keys on a step-timeline line.
    pub fn write_json(&self, line: &mut serde_json::Map<String, serde_json::Value>) {
        for (span, us) in RoundSpan::ALL.iter().zip(self.us) {
            line.insert(span.key().to_string(), us.into());
        }
        line.insert("acct_wall_us".to_string(), self.wall_us.into());
        line.insert("acct_steady".to_string(), self.steady.into());
        if let Some(queued) = self.queued {
            line.insert("acct_queued".to_string(), queued.into());
        }
        if let Some(reason) = self.queue_reason {
            line.insert("acct_queue_reason".to_string(), reason.into());
        }
        self.census.write_json(line);
    }
}

/// The partition clock. Interior mutability: the launch and gate seams that
/// carve barrier waits hold `&Serving`.
pub struct RoundClock {
    current: Cell<RoundSpan>,
    since: Cell<Instant>,
    last_cut: Cell<Instant>,
    ns: [Cell<u64>; SPANS],
    steady: Cell<bool>,
    cycle: Cell<Option<RoundAccount>>,
    /// The one-lane split of the cycle in progress; `cut` snapshots and
    /// resets both, so a record never inherits an earlier round's answer.
    queued: Cell<Option<bool>>,
    queue_reason: Cell<Option<&'static str>>,
    /// The thread's counters at the last cut, and at entry to the watched
    /// span in progress (`wait_census::watched`).
    cut_mark: Cell<ThreadMark>,
    span_mark: Cell<ThreadMark>,
    /// This cycle's use inside `ReadEnqueue` and `Sync`.
    watched: [Cell<ThreadUse>; 2],
    /// The barriers' cumulative parks at the last cut.
    parks: Cell<Parks>,
    /// A fixed cost per accounting edge, only for tests that price a span.
    #[cfg(test)]
    test_tick: Cell<Option<std::time::Duration>>,
    #[cfg(test)]
    cuts: Cell<usize>,
}

impl Default for RoundClock {
    fn default() -> Self {
        let now = Instant::now();
        Self {
            current: Cell::new(RoundSpan::Unaccounted),
            since: Cell::new(now),
            last_cut: Cell::new(now),
            ns: std::array::from_fn(|_| Cell::new(0)),
            // The first cycle starts at the clock's creation, not at a sync.
            steady: Cell::new(false),
            cycle: Cell::new(None),
            queued: Cell::new(None),
            queue_reason: Cell::new(None),
            cut_mark: Cell::new(ThreadMark::now()),
            span_mark: Cell::new(ThreadMark::default()),
            watched: std::array::from_fn(|_| Cell::new(ThreadUse::default())),
            parks: Cell::new(Parks::default()),
            #[cfg(test)]
            test_tick: Cell::new(None),
            #[cfg(test)]
            cuts: Cell::new(0),
        }
    }
}

fn ns_between(from: Instant, to: Instant) -> u64 {
    u64::try_from(to.saturating_duration_since(from).as_nanos()).unwrap_or(u64::MAX)
}

impl RoundClock {
    #[cfg(test)]
    pub(crate) fn set_test_tick(&self, tick: std::time::Duration) {
        self.test_tick.set(Some(tick));
    }

    #[cfg(test)]
    pub(crate) fn cuts(&self) -> usize {
        self.cuts.get()
    }

    fn charge(&self, now: Instant) {
        #[cfg(test)]
        let now = self
            .test_tick
            .get()
            .map_or(now, |tick| self.since.get() + tick);
        let slot = &self.ns[self.current.get() as usize];
        slot.set(slot.get() + ns_between(self.since.get(), now));
        self.since.set(now);
    }

    /// Charge the watched span in progress, if any, its use since it began,
    /// and restart its mark at `mark`.
    fn charge_watched(&self, mark: ThreadMark) {
        if let Some(slot) = watched(self.current.get()) {
            let slot = &self.watched[slot];
            slot.set(slot.get().add(mark.since(self.span_mark.get())));
        }
        self.span_mark.set(mark);
    }

    /// Switch to `span` and return the span left.
    pub(crate) fn enter(&self, span: RoundSpan) -> RoundSpan {
        self.charge(Instant::now());
        if watched(self.current.get()).is_some() || watched(span).is_some() {
            self.charge_watched(ThreadMark::now());
        }
        self.current.replace(span)
    }

    /// Move up to `ns` from the current span into `into`.
    pub(crate) fn carve(&self, into: RoundSpan, ns: u64) {
        self.charge(Instant::now());
        let from = &self.ns[self.current.get() as usize];
        let moved = ns.min(from.get());
        from.set(from.get() - moved);
        let to = &self.ns[into as usize];
        to.set(to.get() + moved);
    }

    /// Close the cycle at this instant and start the next one in the
    /// current span. A cycle no record took (a retried round, a path that
    /// records nothing) makes the next one not steady. `parks` is this rank's
    /// cumulative barrier parks now; the cycle records the change since the
    /// last cut.
    pub(crate) fn cut(&self, parks: Parks) {
        let now = Instant::now();
        self.charge(now);
        let mark = ThreadMark::now();
        if watched(self.current.get()).is_some() {
            self.charge_watched(mark);
        }
        #[cfg(test)]
        self.cuts.set(self.cuts.get() + 1);
        #[cfg(test)]
        let now = self.since.get();
        let wall_ns = ns_between(self.last_cut.get(), now);
        let mut us = [0u64; SPANS];
        let mut sum = 0u64;
        for (slot, ns) in us.iter_mut().zip(&self.ns) {
            let before = (sum + 500) / 1_000;
            sum += ns.replace(0);
            *slot = (sum + 500) / 1_000 - before;
        }
        let census = RoundCensus {
            cycle: mark.since(self.cut_mark.replace(mark)),
            read_enqueue: self.watched[0].take(),
            sync: self.watched[1].take(),
            parks: parks.since(self.parks.replace(parks)),
        };
        let untaken = self.cycle.take().is_some();
        self.cycle.set(Some(RoundAccount {
            us,
            wall_us: (wall_ns + 500) / 1_000,
            steady: self.steady.replace(true) && !untaken,
            queued: self.queued.replace(None),
            queue_reason: self.queue_reason.replace(None),
            census,
        }));
        self.last_cut.set(now);
    }

    /// The cycle in progress is not a steady round.
    pub(crate) fn taint(&self) {
        self.steady.set(false);
    }

    /// Name the cycle's one-lane split. `cut` snapshots it into the record.
    fn queue(&self, queued: bool, reason: &'static str) {
        self.queued.set(Some(queued));
        self.queue_reason.set(Some(reason));
    }

    fn clear_queue(&self) {
        self.queued.set(None);
        self.queue_reason.set(None);
    }

    /// The last closed cycle, once.
    pub(crate) fn take_cycle(&self) -> Option<RoundAccount> {
        self.cycle.take()
    }
}

impl Serving {
    fn round_clock(&self) -> Option<&RoundClock> {
        self.step_log.as_ref().map(|log| &log.clock)
    }

    /// Enter `span`; returns the span left ([`RoundSpan::Unaccounted`] with no
    /// timeline), so a function-scoped region can restore it.
    pub(crate) fn acct(&self, span: RoundSpan) -> RoundSpan {
        self.round_clock()
            .map_or(RoundSpan::Unaccounted, |clock| clock.enter(span))
    }

    /// End an instrumented region: until the next [`Self::acct`] the time is
    /// unaccounted.
    pub(crate) fn acct_leave(&self) {
        self.acct(RoundSpan::Unaccounted);
    }

    /// Move up to `ns` of the current span into `into`.
    pub(crate) fn acct_carve(&self, into: RoundSpan, ns: u64) {
        if let Some(clock) = self.round_clock() {
            clock.carve(into, ns);
        }
    }

    /// Move a barrier's measured `(wait, wake)` ns out of the current span.
    pub(crate) fn acct_split(&self, wait: RoundSpan, wake: RoundSpan, split_ns: (u64, u64)) {
        if let Some(clock) = self.round_clock() {
            clock.carve(wait, split_ns.0);
            clock.carve(wake, split_ns.1);
        }
    }

    /// Carve this rank's last launch-gate wait (a launch's or a vote's).
    pub(crate) fn acct_gate(&self) {
        if self.round_clock().is_some() {
            if let Some(world) = self.rank_world() {
                let split = world.gate().last_wait_ns(self.rank);
                self.acct_split(RoundSpan::GateWait, RoundSpan::GateWake, split);
            }
        }
    }

    /// Carve this rank's last stage-agreement board wait.
    pub(crate) fn acct_stage_board(&self) {
        if self.round_clock().is_some() {
            if let Some(world) = self.rank_world() {
                let (wait, wake) = world.stage_wait_us(self.rank);
                let split = (wait.saturating_mul(1_000), wake.saturating_mul(1_000));
                self.acct_split(RoundSpan::StageWait, RoundSpan::StageWake, split);
            }
        }
    }

    /// This rank's cumulative barrier parks: the launch gate, the plan and
    /// stage boards, and this thread's admission waits.
    fn parks(&self) -> Parks {
        let (gate, board) = self.rank_world().map_or((0, 0), |world| {
            (world.gate().parks(self.rank), world.board_parks(self.rank))
        });
        Parks {
            gate,
            board,
            admit: crate::continuous::admit_parks(),
        }
    }

    /// Close the round cycle at the completion wait's return, then enter
    /// `next`.
    pub(crate) fn acct_cut(&self, next: RoundSpan) {
        if let Some(clock) = self.round_clock() {
            clock.cut(self.parks());
            clock.enter(next);
        }
    }

    /// Name whether this one-lane round's frame was prepared ahead, and why
    /// not when it was serial. Call before the round's `acct_cut`; `cut`
    /// snapshots the values into the record.
    pub(crate) fn acct_queue(&self, queued: bool, reason: &'static str) {
        if let Some(clock) = self.round_clock() {
            clock.queue(queued, reason);
        }
    }

    /// Drop a split no one-lane cut consumed, so a grouped or wide record
    /// cannot inherit it.
    pub(crate) fn acct_queue_clear(&self) {
        if let Some(clock) = self.round_clock() {
            clock.clear_queue();
        }
    }

    /// Mark the cycle in progress as not a steady speculative round.
    pub(crate) fn acct_taint(&self) {
        if let Some(clock) = self.round_clock() {
            clock.taint();
        }
    }

    /// The cycle the last cut closed, for the round's step record.
    pub(crate) fn acct_cycle(&self) -> Option<RoundAccount> {
        self.round_clock().and_then(RoundClock::take_cycle)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cycle_partitions_its_wall_and_a_carve_keeps_the_sum() {
        let clock = RoundClock::default();
        clock.set_test_tick(std::time::Duration::from_millis(1));
        clock.cut(Parks::default());
        assert!(!clock.take_cycle().expect("a first cycle").steady);
        clock.enter(RoundSpan::Plan);
        clock.carve(RoundSpan::PlanWait, 750_000);
        clock.enter(RoundSpan::Launch);
        clock.cut(Parks {
            gate: 2,
            board: 5,
            admit: 1,
        });
        let cycle = clock.take_cycle().expect("a cycle");
        assert!(cycle.steady);
        assert_eq!(cycle.us.iter().sum::<u64>(), cycle.wall_us);
        assert_eq!(cycle.wall_us, 4_000);
        assert_eq!(cycle.us[RoundSpan::PlanWait as usize], 750);
        assert_eq!(cycle.us[RoundSpan::Plan as usize], 1_250);
        assert_eq!(cycle.us[RoundSpan::Launch as usize], 1_000);
        assert_eq!(
            cycle.census.parks,
            Parks {
                gate: 2,
                board: 5,
                admit: 1
            }
        );
        assert!(clock.take_cycle().is_none(), "a cycle is taken once");
    }

    /// The census charges a sleep inside `Sync` and a busy loop inside
    /// `ReadEnqueue` to those spans, and both to the cycle; the parks are a
    /// difference against the previous cut. The busy loop runs until the
    /// thread's own CPU clock has advanced 1 ms, not for a stretch of wall: a
    /// loaded runner can preempt it for most of any fixed wall time.
    /// Linux only: elsewhere the thread counters read zero.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_cycle_census_names_where_the_thread_left_the_cpu() {
        let clock = RoundClock::default();
        clock.cut(Parks {
            gate: 4,
            board: 4,
            admit: 4,
        });
        clock.take_cycle();
        clock.enter(RoundSpan::ReadEnqueue);
        let start = ThreadMark::now();
        while ThreadMark::now().since(start).cpu_ns < 1_000_000 {
            std::hint::spin_loop();
        }
        clock.enter(RoundSpan::Launch);
        clock.enter(RoundSpan::Sync);
        std::thread::sleep(std::time::Duration::from_millis(2));
        clock.cut(Parks {
            gate: 5,
            board: 4,
            admit: 6,
        });
        let census = clock.take_cycle().expect("a cycle").census;
        assert!(census.sync.nvcsw >= 1, "{census:?}");
        assert!(census.read_enqueue.cpu_ns >= 1_000_000, "{census:?}");
        assert!(census.cycle.nvcsw >= census.sync.nvcsw, "{census:?}");
        assert!(
            census.cycle.cpu_ns >= census.read_enqueue.cpu_ns,
            "{census:?}"
        );
        assert_eq!(
            census.parks,
            Parks {
                gate: 1,
                board: 0,
                admit: 2
            }
        );
        let mut line = serde_json::Map::new();
        clock.cut(Parks::default());
        clock.take_cycle().expect("a cycle").write_json(&mut line);
        for key in [
            "acct_sync_nvcsw",
            "acct_read_enqueue_cpu_us",
            "acct_admit_parks",
        ] {
            assert!(line.contains_key(key), "{key}: {line:?}");
        }
    }
}
