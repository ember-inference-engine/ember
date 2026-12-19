//! The always-on device/wall account of one decode round or prefill launch.
//!
//! Every lane launch is bracketed by two CUDA events on the stream that runs
//! the graph: `begin` is recorded after the world launch gate releases and
//! before the graph is enqueued, `end` after the enqueue. The pair is read
//! only after the round's completion wait has returned, so reading it costs no
//! synchronisation. The sample has three intervals per rank:
//!
//! * `device_us` — `end - begin`: the graph's own execution, with the launch
//!   queue gap between the two event records. It excludes host work and every
//!   wait outside the stream.
//! * `device_wait_us` — this round's `begin - the previous returned graph's
//!   end`, both device timestamps: the device-side pre-graph span, including
//!   input copies on the stream, an Engram upload, a peer wait, or the
//!   previous round. `0` when no previous graph window was retained (a boot,
//!   or a failed/aborted launch); the counter cannot represent a missing
//!   observation, so that first sample contributes a zero to the wait sum and
//!   slightly dilutes the printed average.
//! * `wall_us` — the caller's host span for the round. The speculative arms
//!   pass the span their cost table already prices (staging through the
//!   completion wait); the dense arm passes the top of `launch_dense_step`
//!   (frame staging/build) through the completion wait; a prefill rung passes
//!   its launch through the drain wait.
//!
//! `outside = wall - device - device_wait` is therefore host-caused time:
//! nothing a host does can hide inside `device_us`, and a device-side wait is
//! not reported as graph execution. Hyperflare reports `device` as
//! `produced - started` (which includes its Engram readiness wait); its
//! `wall - device` is the comparison row the reducer prints, not this one.
//!
//! Rounds are keyed by the live-lane count at round start and by the same
//! signed shape [`ember_planner_launch_shapes_total`] uses: `dense`, the
//! executed graph's `b<B>w<W>p<P>` (suffixed `v` for a split verifier and `p`
//! for a split proposal, whose signed extents can equal a fused graph's), or
//! `prefill` for a prefill launch. Only
//! rank 0 renders the series. In a same-process world (`--gpus`) every rank
//! publishes its cumulative rows to [`RankWorld`](crate::rank_group::RankWorld),
//! and the leader folds each shape to the rank with the largest
//! `device + device_wait`: the slowest rank's graph, which is hyperflare's
//! max-over-ranks rule applied to a wait it keeps separate.
//! The separate `ember_rank0_round_*` series keep the leader's own counters
//! for same-boot interval deltas, even when the folded row changes rank.
//!
//! Cost: two event records and two elapsed queries per launch (device and
//! wait), plus one row update and (in a world) one uncontended mutex publish.
//! Dense and prefill launches create and destroy their pair; a speculative
//! launch leases its pair from [`TimelineEventPool`], so after the first two
//! completed rounds a steady state creates and destroys nothing. When the
//! minute census is on, the leader takes one extra fold read of that table for
//! the slowest rank's per-round sample. No extra sync, no extra wait, no
//! per-round `String` or format.

use super::*;
use std::cell::RefCell;

/// Reusable timing-event handles for the speculative launch bracket.
///
/// Every speculative launch arms a `(begin, end)` pair for the always-on
/// device/wall account. Only three handles are ever live: the pair being armed
/// or drained and the previous round's end, which is the next round's wait
/// endpoint. A completed round therefore reuses its begin and the end it
/// replaced; the current end stays retired for exactly one round. A handle
/// enters [`Self`] only through [`DenseEvent::recycle`], after the round's
/// completion wait has returned and every elapsed query on it has been issued.
/// A pair whose create, record, launch or wait failed is destroyed by its
/// owning [`DenseEvent`], never pooled.
pub(crate) struct TimelineEventPool {
    /// The context every handled event belongs to. `None` only for the CPU
    /// probe tests; a production pool always owns its context.
    cuda: Option<std::rc::Rc<ember_cuda::Cuda>>,
    /// Handles no live [`DenseEvent`] references. The ring has two slots: the
    /// freed begin and the previous retired end.
    free: RefCell<Vec<u64>>,
}

impl TimelineEventPool {
    pub(crate) fn new(cuda: std::rc::Rc<ember_cuda::Cuda>) -> std::rc::Rc<Self> {
        std::rc::Rc::new(Self {
            cuda: Some(cuda),
            free: RefCell::new(Vec::with_capacity(2)),
        })
    }

    /// Take a completed handle, if the ring has one.
    pub(crate) fn take(&self) -> Option<u64> {
        self.free.borrow_mut().pop()
    }

    /// Create one fresh timing event. Used only until the two free slots are
    /// filled; after that a completed round reuses both.
    pub(crate) fn create(&self) -> Result<u64> {
        let Some(cuda) = self.cuda.as_ref() else {
            anyhow::bail!("a CPU probe timing pool creates no events");
        };
        cuda.event_create()
    }

    /// Return a handle whose last record is complete and unobserved. `false`
    /// when both slots are already full; the caller destroys the handle.
    pub(crate) fn release(&self, event: u64) -> bool {
        let mut free = self.free.borrow_mut();
        debug_assert!(
            !free.contains(&event),
            "a timing event cannot enter the ring twice"
        );
        if free.len() >= 2 {
            return false;
        }
        free.push(event);
        true
    }

    /// Destroy a handle that cannot enter the ring: the driver call only runs
    /// while the context is alive.
    pub(crate) fn destroy(&self, event: u64) {
        if let Some(cuda) = &self.cuda {
            let _ = cuda.event_destroy(event);
        }
    }

    #[cfg(test)]
    pub(crate) fn probe() -> std::rc::Rc<Self> {
        std::rc::Rc::new(Self {
            cuda: None,
            free: RefCell::new(Vec::with_capacity(2)),
        })
    }

    #[cfg(test)]
    pub(crate) fn seed(&self, events: impl IntoIterator<Item = u64>) {
        self.free.borrow_mut().extend(events);
    }

    #[cfg(test)]
    pub(crate) fn free_handles(&self) -> Vec<u64> {
        self.free.borrow().clone()
    }
}

impl Drop for TimelineEventPool {
    fn drop(&mut self) {
        let Some(cuda) = self.cuda.as_ref() else {
            return;
        };
        for event in self.free.get_mut().drain(..) {
            let _ = cuda.event_destroy(event);
        }
    }
}

/// Which signed graph family executed a speculative round. A package can sign
/// a fused `packed-speculative6x8-drafts7-tokens48` beside a split
/// `packed-verify6x8-drafts7-tokens48`: the same signed `(B, W, P)`, but a
/// different per-round cost (the split arm adds a proposal launch and a
/// midpoint) and a different committed launch. The extents alone cannot name
/// the family, so the shape key carries it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum ShapeFamily {
    /// One fused graph drafts and verifies in one launch.
    #[default]
    Fused,
    /// A split proposal graph: it drafts and commits no target record.
    Proposal,
    /// A split verifier: the graph whose launch commits the round.
    Verify,
}

impl ShapeFamily {
    /// The family of an executed graph, from the name Ember already resolved.
    /// `narrow-` graphs name the same families behind their prefix.
    pub(crate) fn of_graph(name: &str) -> Self {
        let name = ember_core::strip_logical_decode_graph_prefix(name);
        if name.starts_with("packed-verify") {
            Self::Verify
        } else if name.starts_with("packed-proposal") {
            Self::Proposal
        } else {
            Self::Fused
        }
    }

    /// The shape token's family suffix. The fused key keeps its historical
    /// text, so every existing reader of `b<B>w<W>p<P>` still finds every fused
    /// launch, and a reader that groups by the token separates the split phase
    /// without knowing a new label.
    pub(crate) fn suffix(self) -> &'static str {
        match self {
            Self::Fused => "",
            Self::Proposal => "p",
            Self::Verify => "v",
        }
    }

    /// The family's stable name in the round journal's JSON, where the shape
    /// is an object rather than a rendered token.
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Fused => "fused",
            Self::Proposal => "proposal",
            Self::Verify => "verify",
        }
    }

    /// The rank-world seqlock's family code. `PERF_META` has no spare bit for
    /// the family, so the seqlock carries this in its own word.
    pub(crate) fn code(self) -> u64 {
        match self {
            Self::Fused => 0,
            Self::Proposal => 1,
            Self::Verify => 2,
        }
    }

    /// Decode [`ShapeFamily::code`]; `None` for a word no writer produced.
    pub(crate) fn from_code(code: u64) -> Option<Self> {
        match code {
            0 => Some(Self::Fused),
            1 => Some(Self::Proposal),
            2 => Some(Self::Verify),
            _ => None,
        }
    }
}

/// One signed speculative graph: captured batch, verification width, packed
/// row budget and the family that executed it. Dense and prefill launches have
/// no such graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct ShapeKey {
    pub(crate) batch: usize,
    pub(crate) width: usize,
    pub(crate) packed: usize,
    pub(crate) family: ShapeFamily,
}

/// The shape key of one measured launch, shared with the always-on planner
/// summary so the two `/metrics` families cannot label a round differently.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Shape {
    /// A true dense decode step: no signed speculative graph.
    #[default]
    Dense,
    /// An executed signed speculative graph.
    Spec(ShapeKey),
    /// One prefill launch. Prefill has no signed decode graph and its own key
    /// keeps it out of every decode shape's denominator.
    Prefill,
}

impl Shape {
    /// A fused speculative graph's key: the only family on a package that
    /// signs no split pair.
    pub(crate) fn spec(batch: usize, width: usize, packed: usize) -> Self {
        Self::Spec(ShapeKey {
            batch,
            width,
            packed,
            family: ShapeFamily::Fused,
        })
    }

    /// A split graph's key. `family` is the executed graph's phase, so a
    /// verifier that shares a fused graph's `(B, W, P)` keeps its own row.
    pub(crate) fn split(family: ShapeFamily, batch: usize, width: usize, packed: usize) -> Self {
        Self::Spec(ShapeKey {
            batch,
            width,
            packed,
            family,
        })
    }

    /// The same key for a graph named by the plan. A fused-only world pays one
    /// prefix test per call; the name is already in hand at every seam.
    pub(crate) fn named(name: &str, graph: ember_core::mtp::SpecGraph) -> Self {
        Self::split(
            ShapeFamily::of_graph(name),
            graph.batch,
            graph.width,
            graph.packed,
        )
    }

    /// The rendered token: `dense`, `prefill`, or the signed extents with the
    /// executed family's suffix (`b6w8p48` fused, `b6w8p48v` split verifier,
    /// `b6w8p48p` split proposal).
    pub(crate) fn label(self) -> String {
        match self {
            Self::Dense => "dense".to_string(),
            Self::Spec(key) => format!(
                "b{}w{}p{}{}",
                key.batch,
                key.width,
                key.packed,
                key.family.suffix()
            ),
            Self::Prefill => "prefill".to_string(),
        }
    }

    pub(crate) fn write_key(self, body: &mut String) {
        match self {
            Self::Dense => body.push_str("dense"),
            Self::Prefill => body.push_str("prefill"),
            Self::Spec(key) => {
                body.push('b');
                protocols::push_u64_str(body, key.batch as u64);
                body.push('w');
                protocols::push_u64_str(body, key.width as u64);
                body.push('p');
                protocols::push_u64_str(body, key.packed as u64);
                body.push_str(key.family.suffix());
            }
        }
    }
}

/// Write one `name{lanes,shape}` sample without allocating a shape label on
/// the render path. A split phase's shape token carries its suffix (`v` for a
/// verifier, `p` for a proposal), so two graphs that sign the same `(B, W, P)`
/// stay distinct series.
pub(crate) fn write_shape_metric(
    body: &mut String,
    name: &str,
    lanes: usize,
    shape: Shape,
    value: u64,
) {
    body.push_str(name);
    body.push_str("{lanes=\"");
    protocols::push_u64_str(body, lanes as u64);
    body.push_str("\",shape=\"");
    shape.write_key(body);
    body.push_str("\"} ");
    protocols::push_u64_str(body, value);
    body.push('\n');
}

/// One `(lanes, shape)` row's cumulative sample.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PerfRow {
    pub(crate) lanes: usize,
    pub(crate) shape: Shape,
    pub(crate) rounds: u64,
    pub(crate) device_us: u64,
    pub(crate) wait_us: u64,
    pub(crate) wall_us: u64,
}

impl PerfRow {
    fn key(self) -> (usize, Shape) {
        (self.lanes, self.shape)
    }

    /// The rank-selection score for the world fold: the device's occupied
    /// span, graph plus device-side wait. The whole row travels with the
    /// winning rank so `device + wait + outside == wall` stays exact.
    pub(crate) fn busy_us(self) -> u64 {
        self.device_us.saturating_add(self.wait_us)
    }
}

/// The rank-local cumulative rows. Insertion is a binary search into a vector
/// whose keys are the catalogue's shapes plus `dense`/`prefill`, so a steady
/// round updates an existing row and allocates nothing.
#[derive(Clone, Debug, Default)]
pub(crate) struct DevicePerf {
    rows: Vec<PerfRow>,
}

impl DevicePerf {
    /// Sum one rank's local CUDA-event device microseconds into `(prefill, decode)`.
    pub(crate) fn sum_phase_device_us(rows: &[PerfRow]) -> (u64, u64) {
        let mut prefill_us = 0u64;
        let mut decode_us = 0u64;
        for row in rows {
            match row.shape {
                Shape::Prefill => prefill_us = prefill_us.saturating_add(row.device_us),
                Shape::Dense | Shape::Spec(_) => {
                    decode_us = decode_us.saturating_add(row.device_us);
                }
            }
        }
        (prefill_us, decode_us)
    }

    /// Clamp one round's device and wait intervals to its host span. A long
    /// pre-graph wait (the first round after a prefill) is charged only for
    /// the part inside `wall`, so `device + wait + outside == wall` is exact.
    fn clamped(wall_us: u64, device_us: u64, wait_us: u64) -> (u64, u64) {
        let device_us = device_us.min(wall_us);
        let wait_us = wait_us.min(wall_us.saturating_sub(device_us));
        (device_us, wait_us)
    }

    /// Record one completed launch. Returns the updated row so a world rank
    /// can publish exactly the changed key.
    pub(crate) fn record(
        &mut self,
        lanes: usize,
        shape: Shape,
        wall_us: u64,
        device_us: u64,
        wait_us: u64,
    ) -> PerfRow {
        // Only the part of the device-side pre-graph span that falls inside
        // this round's host span is charged to it. The first round after a
        // prefill, for example, can have a device idle interval that starts
        // long before the round began; charging all of it would make
        // `device + wait` exceed `wall` and the outside remainder negative.
        // The device window is inside the host span by construction; a
        // sub-microsecond rounding overrun is clamped so the identity is exact.
        let (device_us, wait_us) = Self::clamped(wall_us, device_us, wait_us);
        let index = match self
            .rows
            .binary_search_by_key(&(lanes, shape), |row| row.key())
        {
            Ok(index) => index,
            Err(index) => {
                self.rows.insert(
                    index,
                    PerfRow {
                        lanes,
                        shape,
                        ..PerfRow::default()
                    },
                );
                index
            }
        };
        let row = &mut self.rows[index];
        row.rounds = row.rounds.saturating_add(1);
        row.device_us = row.device_us.saturating_add(device_us);
        row.wait_us = row.wait_us.saturating_add(wait_us);
        row.wall_us = row.wall_us.saturating_add(wall_us);
        *row
    }

    /// Fold another rank's row into this set, keeping the row with the larger
    /// device occupied span for that key.
    fn fold_row(&mut self, peer: PerfRow) {
        match self.rows.binary_search_by_key(&peer.key(), |row| row.key()) {
            Ok(index) => {
                if peer.busy_us() > self.rows[index].busy_us() {
                    self.rows[index] = peer;
                }
            }
            Err(index) => self.rows.insert(index, peer),
        }
    }

    /// The rows rank 0 publishes: local on a one-rank boot, else the max over
    /// every rank that has published a sample for each key. Phase device totals
    /// are summed per rank first and folded across ranks via `max`, so Wide
    /// DP4-EP4 ranks with distinct live-lane counts never sum disjoint rows
    /// across ranks.
    pub(crate) fn summary(
        &self,
        world: Option<&crate::rank_group::RankWorld>,
        rank: usize,
    ) -> DevicePerfSummary {
        let (local_prefill_us, local_decode_us) = Self::sum_phase_device_us(&self.rows);
        let Some(world) = world.filter(|world| world.degree() > 1) else {
            return DevicePerfSummary {
                rows: self.rows.clone(),
                rank0_rows: Vec::new(),
                phase_prefill_us: local_prefill_us,
                phase_decode_us: local_decode_us,
            };
        };
        let (peer_rows, peer_prefill_us, peer_decode_us) = world.fold_perf_with_phase(rank);
        let mut folded = self.clone();
        for row in peer_rows {
            folded.fold_row(row);
        }
        DevicePerfSummary {
            rows: folded.rows,
            rank0_rows: if rank == 0 {
                self.rows.clone()
            } else {
                Vec::new()
            },
            phase_prefill_us: local_prefill_us.max(peer_prefill_us),
            phase_decode_us: local_decode_us.max(peer_decode_us),
        }
    }
}

/// A closed device window waiting for the caller's host round span.
///
/// The speculative arms read the event pair at the completion wait but price
/// the round at the commit, where its host span is known. One field on
/// `Serving` carries the window between the two seams; a failed or retried
/// round overwrites it and never records the abandoned one.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PendingPerf {
    pub(crate) lanes: usize,
    pub(crate) shape: Shape,
    pub(crate) device_us: u64,
    pub(crate) wait_us: u64,
}

impl Serving {
    /// Read one launch's device window in nanoseconds. Both events were
    /// recorded on the stream; the caller has already observed completion, so
    /// neither query synchronises. `idle_ns` is `None` when no previous
    /// returned graph's end event is retained.
    pub(crate) fn read_device_window_ns(
        &self,
        begin: &DenseEvent,
        end: &DenseEvent,
    ) -> Option<(u64, Option<u64>)> {
        let device_ns = end.elapsed_since(begin)?;
        let idle_ns = self
            .retired_timeline_end
            .as_ref()
            .and_then(|previous| begin.elapsed_since(previous));
        Some((device_ns, idle_ns))
    }

    /// Read one launch's device window. Both events were recorded on the
    /// stream; the caller has already observed completion, so neither query
    /// synchronises. `wait_us` is this begin minus the previously returned
    /// graph's end, both device timestamps; a missing previous end is a
    /// missing observation, not a measured zero.
    pub(crate) fn read_device_window(
        &self,
        begin: &DenseEvent,
        end: &DenseEvent,
    ) -> Option<(u64, u64)> {
        let (device_ns, idle_ns) = self.read_device_window_ns(begin, end)?;
        Some((
            device_ns.saturating_add(500) / 1_000,
            idle_ns.unwrap_or(0).saturating_add(500) / 1_000,
        ))
    }

    /// Hold a closed speculative window until the commit prices its host span.
    pub(crate) fn note_pending_perf(
        &mut self,
        shape: Shape,
        lanes: usize,
        device_us: u64,
        wait_us: u64,
    ) {
        self.pending_perf = Some(PendingPerf {
            lanes,
            shape,
            device_us,
            wait_us,
        });
    }

    /// Price the last closed speculative window with the round's host span.
    /// Returns whether a window was waiting; a missing one is not a zero
    /// sample.
    pub(crate) fn record_pending_perf(&mut self, wall_us: u64) -> bool {
        let Some(pending) = self.pending_perf.take() else {
            return false;
        };
        self.record_round_perf(
            pending.lanes,
            pending.shape,
            wall_us,
            pending.device_us,
            pending.wait_us,
        );
        true
    }

    /// Record one completed launch's four numbers on this rank and publish
    /// the changed row to the world when there is more than one rank. The
    /// minute census gets the same slowest-rank sample `/metrics` folds to:
    /// the winner's per-round delta, not this rank's cumulative row.
    pub(crate) fn record_round_perf(
        &mut self,
        lanes: usize,
        shape: Shape,
        wall_us: u64,
        device_us: u64,
        wait_us: u64,
    ) {
        let (device_us, wait_us) = DevicePerf::clamped(wall_us, device_us, wait_us);
        let row = self.perf.record(lanes, shape, wall_us, device_us, wait_us);
        if !self.is_dp_ep_world() {
            let phase = match shape {
                Shape::Prefill => super::phase_metrics::PhaseKind::Prefill,
                Shape::Dense | Shape::Spec(_) => super::phase_metrics::PhaseKind::Decode,
            };
            self.metrics.phase.record_step(
                super::phase_metrics::PhaseExecMode::Wide,
                phase,
                wall_us,
            );
        }
        let mut sample = PerfRow {
            lanes,
            shape,
            rounds: 1,
            device_us,
            wait_us,
            wall_us,
        };
        if let Some(world) = self.rank_world().filter(|world| world.degree() > 1) {
            world.publish_perf_row(self.rank, row);
        }
        if self.census.is_some() {
            if let Some(world) = self.rank_world().filter(|world| world.degree() > 1) {
                if let Some(folded) = world.fold_perf_sample(lanes, shape) {
                    sample = folded;
                }
            }
            if let Some(census) = self.census.as_mut() {
                census.note_perf(lanes > 1, sample.device_us, sample.wait_us, sample.wall_us);
            }
        }
        // One launch sample, not one per lane: the journal's rows reference
        // it by index and a reader must sum distinct launches. The pair was
        // read after the completion wait, so this adds no sync or fence.
        if self.round_journal_recording() && !matches!(shape, Shape::Prefill) {
            self.round_journal
                .note_perf(shape, lanes, device_us, wait_us, wall_us);
        }
    }

    /// Remember when a dense launch's round began. The in-flight set is at
    /// most the current step and its prefetched successor; the bound is a
    /// leak guard for a launch that never drained.
    pub(crate) fn note_dense_launch_started(&mut self, sequence: i64, at: std::time::Instant) {
        const MAX: usize = 8;
        if self.dense_launch_started.len() == MAX {
            self.dense_launch_started.remove(0);
        }
        self.dense_launch_started.push((sequence, at));
    }

    /// Take the launch instant a drain is about to price.
    pub(crate) fn take_dense_launch_started(
        &mut self,
        sequence: i64,
    ) -> Option<std::time::Instant> {
        let index = self
            .dense_launch_started
            .iter()
            .position(|(seen, _)| *seen == sequence)?;
        Some(self.dense_launch_started.swap_remove(index).1)
    }

    /// The rows rank 0 renders, folded to the slowest rank in a world.
    pub(crate) fn perf_summary(&self) -> DevicePerfSummary {
        self.perf.summary(self.rank_world().as_deref(), self.rank)
    }
}

/// The rendered view of [`DevicePerf`] after the world fold.
#[derive(Clone, Debug, Default)]
pub(crate) struct DevicePerfSummary {
    rows: Vec<PerfRow>,
    rank0_rows: Vec<PerfRow>,
    phase_prefill_us: u64,
    phase_decode_us: u64,
}

impl DevicePerfSummary {
    fn sources(&self) -> [(&str, &[PerfRow]); 2] {
        [("ember_", &self.rows), ("ember_rank0_", &self.rank0_rows)]
    }

    fn write_family(
        body: &mut String,
        prefix: &str,
        rows: &[PerfRow],
        name: &str,
        help: &str,
        value: impl Fn(&PerfRow) -> u64,
    ) {
        body.push_str("# HELP ");
        body.push_str(prefix);
        body.push_str(name);
        body.push(' ');
        body.push_str(help);
        body.push_str("\n# TYPE ");
        body.push_str(prefix);
        body.push_str(name);
        body.push_str(" counter\n");
        for row in rows {
            body.push_str(prefix);
            write_shape_metric(body, name, row.lanes, row.shape, value(row));
        }
    }

    fn phase_device_seconds(&self) -> (f64, f64) {
        (
            self.phase_prefill_us as f64 / 1_000_000.0,
            self.phase_decode_us as f64 / 1_000_000.0,
        )
    }

    /// Append the four counters. A boot that has not completed a launch writes
    /// no family: an absent series is not a zero denominator.
    pub(crate) fn render_prometheus(&self, body: &mut String) {
        if !self.rows.is_empty() {
            let (prefill_s, decode_s) = self.phase_device_seconds();
            body.push_str(
                "# HELP ember_prefill_device_seconds_total Max over ranks of per-rank CUDA-event device seconds across all prefill launches.\n\
                 # TYPE ember_prefill_device_seconds_total counter\n\
                 ember_prefill_device_seconds_total ",
            );
            protocols::push_f64_fixed6_str(body, prefill_s);
            body.push_str(
                "\n# HELP ember_decode_device_seconds_total Max over ranks of per-rank CUDA-event device seconds across all decode and speculative launches.\n\
                 # TYPE ember_decode_device_seconds_total counter\n\
                 ember_decode_device_seconds_total ",
            );
            protocols::push_f64_fixed6_str(body, decode_s);
            body.push('\n');
        }
        for (prefix, rows) in self.sources() {
            if rows.is_empty() {
                continue;
            }
            Self::write_family(
                body,
                prefix,
                rows,
                "round_shape_rounds_total",
                "Decode rounds and prefill launches whose device window was measured, by live-lane count and signed shape.",
                |r| r.rounds,
            );
            Self::write_family(
                body,
                prefix,
                rows,
                "round_device_microseconds_total",
                "Sum of CUDA-event durations of the graph alone, read after the round's completion wait (no extra sync).",
                |r| r.device_us,
            );
            Self::write_family(
                body,
                prefix,
                rows,
                "round_device_wait_microseconds_total",
                "Sum of device-stream idle intervals between the previous graph's end and this round's begin event: waits for inputs, a peer, or the previous round. Not part of device time.",
                |r| r.wait_us,
            );
            Self::write_family(
                body,
                prefix,
                rows,
                "round_wall_microseconds_total",
                "Sum of host round spans (staging/launch through the completion wait) by shape. outside = wall - device - device_wait.",
                |r| r.wall_us,
            );
        }
    }

    /// Append the JSON snapshot's additive half directly into a compact JSON
    /// object buffer whose closing `}` has not yet been written (zero DOM and
    /// zero per-row `String` allocations).
    pub(crate) fn write_json_entries(&self, out: &mut String, has_existing_fields: bool) -> bool {
        let mut has_fields = has_existing_fields;
        if !self.rows.is_empty() {
            let (prefill_s, decode_s) = self.phase_device_seconds();
            if has_fields {
                out.push(',');
            }
            has_fields = true;
            out.push_str("\"ember_prefill_device_seconds_total\":");
            protocols::push_json_f64_str(out, prefill_s);
            out.push_str(",\"ember_decode_device_seconds_total\":");
            protocols::push_json_f64_str(out, decode_s);
        }
        for (prefix, rows) in self.sources() {
            for row in rows {
                let mut write_field = |name: &str, value: u64| {
                    if has_fields {
                        out.push(',');
                    }
                    has_fields = true;
                    out.push('"');
                    out.push_str(prefix);
                    out.push_str(name);
                    out.push_str("{lanes=\\\"");
                    protocols::push_u64_str(out, row.lanes as u64);
                    out.push_str("\\\",shape=\\\"");
                    row.shape.write_key(out);
                    out.push_str("\\\"}\":");
                    protocols::push_u64_str(out, value);
                };
                write_field("round_shape_rounds_total", row.rounds);
                write_field("round_device_microseconds_total", row.device_us);
                write_field("round_device_wait_microseconds_total", row.wait_us);
                write_field("round_wall_microseconds_total", row.wall_us);
            }
        }
        has_fields
    }

    /// The JSON snapshot's additive half.
    pub(crate) fn render_json(&self, body: &mut serde_json::Value) {
        let Some(map) = body.as_object_mut() else {
            return;
        };
        if !self.rows.is_empty() {
            let (prefill_s, decode_s) = self.phase_device_seconds();
            map.insert(
                "ember_prefill_device_seconds_total".into(),
                serde_json::Value::from(prefill_s),
            );
            map.insert(
                "ember_decode_device_seconds_total".into(),
                serde_json::Value::from(decode_s),
            );
        }
        for (prefix, rows) in self.sources() {
            for row in rows {
                let shape = row.shape.label();
                let mut insert = |name: &str, value: u64| {
                    map.insert(
                        format!(
                            "{prefix}{name}{{lanes=\"{}\",shape=\"{shape}\"}}",
                            row.lanes
                        ),
                        serde_json::Value::from(value),
                    );
                };
                insert("round_shape_rounds_total", row.rounds);
                insert("round_device_microseconds_total", row.device_us);
                insert("round_device_wait_microseconds_total", row.wait_us);
                insert("round_wall_microseconds_total", row.wall_us);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    /// The bracket needs exactly two reusable handles: the begin it frees and
    /// the end it replaced. A third insert is refused rather than growing.
    #[test]
    fn a_timing_pool_holds_at_most_the_two_freed_handles() {
        let pool = TimelineEventPool::probe();
        pool.seed([11, 12]);
        assert_eq!(pool.take(), Some(12));
        assert_eq!(pool.take(), Some(11));
        assert_eq!(pool.take(), None);
        assert!(pool.release(11));
        assert!(pool.release(12));
        assert!(!pool.release(13), "the ring has only two free slots");
        assert_eq!(pool.free_handles(), vec![11, 12]);
    }

    /// Recycling returns the handle without a destroy; any other drop is
    /// destroyed and never enters the pool. This is the fail-closed rule the
    /// speculative close depends on.
    #[test]
    fn only_an_explicit_recycle_returns_a_probe_event_to_the_pool() {
        let pool = TimelineEventPool::probe();
        let destroys = Arc::new(AtomicUsize::new(0));
        let mut recycled =
            DenseEvent::probe_pooled(21, Arc::clone(&destroys), pool.clone(), Some(1_000));
        recycled.recycle();
        assert_eq!(pool.free_handles(), vec![21]);
        assert_eq!(destroys.load(Ordering::SeqCst), 0);

        let mut destroyed = DenseEvent::probe_pooled(22, Arc::clone(&destroys), pool.clone(), None);
        destroyed.destroy();
        drop(destroyed);
        assert_eq!(destroys.load(Ordering::SeqCst), 1);
        assert_eq!(
            pool.free_handles(),
            vec![21],
            "a destroy path must not return its handle"
        );
    }

    fn row(device_us: u64, wait_us: u64, wall_us: u64) -> crate::serve::PerfRow {
        crate::serve::PerfRow {
            lanes: 4,
            shape: Shape::spec(4, 8, 32),
            rounds: 2,
            device_us,
            wait_us,
            wall_us,
        }
    }

    #[test]
    fn one_rank_rows_render_the_four_counters_and_the_shape_label() {
        let mut perf = DevicePerf::default();
        perf.record(1, Shape::Dense, 9_000, 8_000, 500);
        perf.record(4, Shape::spec(4, 8, 32), 12_000, 9_000, 1_500);
        perf.record(4, Shape::spec(4, 8, 32), 12_000, 9_000, 1_500);
        perf.record(4, Shape::Prefill, 30_000, 25_000, 2_000);
        let summary = perf.summary(None, 0);
        let mut body = String::new();
        summary.render_prometheus(&mut body);
        assert!(!body.contains("ember_rank0_"));
        assert!(body.contains("ember_round_shape_rounds_total{lanes=\"1\",shape=\"dense\"} 1"));
        assert!(body
            .contains("ember_round_device_microseconds_total{lanes=\"1\",shape=\"dense\"} 8000"));
        assert!(body.contains(
            "ember_round_device_wait_microseconds_total{lanes=\"1\",shape=\"dense\"} 500"
        ));
        assert!(
            body.contains("ember_round_wall_microseconds_total{lanes=\"1\",shape=\"dense\"} 9000")
        );
        assert!(body.contains("ember_round_shape_rounds_total{lanes=\"4\",shape=\"b4w8p32\"} 2"));
        assert!(body.contains(
            "ember_round_device_wait_microseconds_total{lanes=\"4\",shape=\"b4w8p32\"} 3000"
        ));
        assert!(body.contains(
            "ember_round_device_microseconds_total{lanes=\"4\",shape=\"prefill\"} 25000"
        ));
        // The truth identity is wall = device + wait + outside.
        let wall = 24_000u64;
        let device = 18_000u64;
        let wait = 3_000u64;
        assert_eq!(wall, device + wait + (wall - device - wait));

        let mut json = serde_json::json!({});
        summary.render_json(&mut json);
        assert_eq!(
            json["ember_round_device_microseconds_total{lanes=\"1\",shape=\"dense\"}"],
            serde_json::json!(8000)
        );
    }

    /// A split verifier may sign exactly the fused graph's `(B, W, P)`. The
    /// extents alone cannot name the round, so both rows must survive the key.
    #[test]
    fn a_fused_and_a_split_verifier_with_the_same_extents_render_separate_rows() {
        let graph = ember_core::mtp::SpecGraph {
            batch: 6,
            drafts: 7,
            width: 8,
            packed: 48,
        };
        let fused = Shape::named("packed-speculative6x8-drafts7-tokens48", graph);
        let verify = Shape::named("packed-verify6x8-drafts7-tokens48", graph);
        assert_eq!(fused.label(), "b6w8p48");
        assert_eq!(verify.label(), "b6w8p48v", "the split phase names its row");
        assert_ne!(fused, verify, "the family is part of the key");

        let mut perf = DevicePerf::default();
        perf.record(6, fused, 42_000, 40_000, 1_000);
        perf.record(6, verify, 63_000, 58_000, 4_000);
        let summary = perf.summary(None, 0);
        let mut body = String::new();
        summary.render_prometheus(&mut body);
        assert!(
            body.contains("ember_round_shape_rounds_total{lanes=\"6\",shape=\"b6w8p48\"} 1"),
            "{body}"
        );
        assert!(
            body.contains("ember_round_shape_rounds_total{lanes=\"6\",shape=\"b6w8p48v\"} 1"),
            "{body}"
        );
        assert!(
            body.contains(
                "ember_round_device_microseconds_total{lanes=\"6\",shape=\"b6w8p48v\"} 58000"
            ),
            "{body}"
        );
        let mut json = serde_json::json!({});
        summary.render_json(&mut json);
        assert_eq!(
            json["ember_round_device_microseconds_total{lanes=\"6\",shape=\"b6w8p48v\"}"],
            serde_json::json!(58000)
        );
    }

    /// The family comes from the executed graph's name, including the narrow
    /// prefix a dual-mode boot carries.
    #[test]
    fn the_shape_family_is_the_graph_phase_not_its_extents() {
        assert_eq!(
            ShapeFamily::of_graph("packed-speculative6x8-drafts7-tokens48"),
            ShapeFamily::Fused
        );
        assert_eq!(
            ShapeFamily::of_graph("packed-verify6x8-drafts7-tokens48"),
            ShapeFamily::Verify
        );
        assert_eq!(
            ShapeFamily::of_graph("packed-proposal6x8-drafts7"),
            ShapeFamily::Proposal
        );
        assert_eq!(
            ShapeFamily::of_graph("narrow-packed-verify1x8-drafts7-tokens8"),
            ShapeFamily::Verify
        );
        assert_eq!(
            ShapeFamily::of_graph("narrow-speculative1x1"),
            ShapeFamily::Fused
        );
        assert_eq!(ShapeFamily::Fused.suffix(), "");
        assert_eq!(ShapeFamily::Proposal.suffix(), "p");
        assert_eq!(ShapeFamily::Verify.suffix(), "v");
    }

    #[test]
    fn a_wait_longer_than_the_round_is_clamped_so_the_identity_holds() {
        let mut perf = DevicePerf::default();
        let row = perf.record(1, Shape::Dense, 10_000, 8_000, 50_000);
        assert_eq!(row.wait_us, 2_000);
        assert_eq!(row.device_us + row.wait_us, row.wall_us);
        assert_eq!(row.wall_us - row.device_us - row.wait_us, 0);

        let mut overrun = DevicePerf::default();
        let row = overrun.record(1, Shape::Dense, 10_000, 12_000, 5_000);
        assert_eq!((row.device_us, row.wait_us), (10_000, 0));
        assert_eq!(row.device_us + row.wait_us, row.wall_us);
    }

    #[test]
    fn a_world_folds_each_shape_to_the_slowest_rank_row() {
        let world = crate::rank_group::RankWorld::with_gate_timeout(
            vec![0, 1],
            std::time::Duration::from_millis(10),
        )
        .expect("a two-rank world is constructible without a device");
        // Rank 1's graph occupied the device longer than this rank's, so the
        // whole peer row wins and the identity stays exact.
        world.publish_perf_row(1, row(9_000, 100, 12_000));
        let mut local = DevicePerf::default();
        local.record(4, Shape::spec(4, 8, 32), 1_500, 1_000, 200);
        let summary = local.summary(Some(&world), 0);
        let mut body = String::new();
        summary.render_prometheus(&mut body);
        assert!(
            body.contains(
                "ember_round_device_microseconds_total{lanes=\"4\",shape=\"b4w8p32\"} 9000"
            ),
            "{body}"
        );
        assert!(
            body.contains(
                "ember_round_device_wait_microseconds_total{lanes=\"4\",shape=\"b4w8p32\"} 100"
            ),
            "{body}"
        );
        assert!(
            body.contains(
                "ember_round_wall_microseconds_total{lanes=\"4\",shape=\"b4w8p32\"} 12000"
            ),
            "{body}"
        );
        // The leader's cumulative row stays available even when it loses
        // the fold. A later leader win must not splice in the peer baseline.
        let local_key =
            "ember_rank0_round_device_microseconds_total{lanes=\"4\",shape=\"b4w8p32\"}";
        let folded_key = "ember_round_device_microseconds_total{lanes=\"4\",shape=\"b4w8p32\"}";
        assert!(body.contains(&format!("{local_key} 1000\n")));
        let mut before = serde_json::json!({});
        summary.render_json(&mut before);
        local.record(4, Shape::spec(4, 8, 32), 10_000, 9_000, 200);
        let mut after = serde_json::json!({});
        local.summary(Some(&world), 0).render_json(&mut after);
        assert_eq!(before[folded_key], 9_000);
        assert_eq!(after[folded_key], 10_000);
        assert_eq!(before[local_key], 1_000);
        assert_eq!(after[local_key], 10_000);
        assert_eq!(before["ember_decode_device_seconds_total"], 0.009);
        assert_eq!(after["ember_decode_device_seconds_total"], 0.01);
    }

    #[test]
    fn dp_ep_distinct_lane_counts_fold_phase_device_seconds_by_max_rank_not_sum() {
        // Reproduce Wide DP4-EP4 where ranks 0..3 hold distinct live-lane counts
        // (225/228/224/223): `(lanes, shape)` rows do not collide across ranks,
        // so `ember_{prefill,decode}_device_seconds_total` must take the max of
        // each rank's own local sum rather than summing all four ranks together.
        let world = crate::rank_group::RankWorld::with_gate_timeout(
            vec![0, 1, 2, 3],
            std::time::Duration::from_millis(10),
        )
        .expect("four-rank world");
        let verify = Shape::split(ShapeFamily::Verify, 256, 6, 1536);

        // Rank 0 local: 348.51s decode across two lane counts + 12.0s prefill.
        let mut rank0 = DevicePerf::default();
        rank0.record(225, verify, 250_000_000, 200_000_000, 20_000_000);
        rank0.record(224, verify, 170_000_000, 148_510_000, 10_000_000);
        rank0.record(16, Shape::Prefill, 15_000_000, 12_000_000, 1_000_000);
        for r in &rank0.rows {
            world.publish_perf_row(0, *r);
        }

        // Rank 1: 360.0s decode (slowest decode rank) + 18.5s prefill.
        world.publish_perf_row(
            1,
            PerfRow {
                lanes: 228,
                shape: verify,
                rounds: 100,
                device_us: 360_000_000,
                wait_us: 20_000_000,
                wall_us: 400_000_000,
            },
        );
        world.publish_perf_row(
            1,
            PerfRow {
                lanes: 20,
                shape: Shape::Prefill,
                rounds: 10,
                device_us: 18_500_000,
                wait_us: 1_000_000,
                wall_us: 22_000_000,
            },
        );

        // Rank 2: 330.0s decode (collides on lanes=224 with rank 0's partial row,
        // still below rank 1's 360.0s total) + 25.0s prefill (slowest prefill rank).
        world.publish_perf_row(
            2,
            PerfRow {
                lanes: 224,
                shape: verify,
                rounds: 90,
                device_us: 330_000_000,
                wait_us: 15_000_000,
                wall_us: 360_000_000,
            },
        );
        world.publish_perf_row(
            2,
            PerfRow {
                lanes: 24,
                shape: Shape::Prefill,
                rounds: 12,
                device_us: 25_000_000,
                wait_us: 1_000_000,
                wall_us: 28_000_000,
            },
        );

        // Rank 3: 310.0s decode (distinct lanes=223) + 10.0s prefill.
        world.publish_perf_row(
            3,
            PerfRow {
                lanes: 223,
                shape: verify,
                rounds: 85,
                device_us: 310_000_000,
                wait_us: 15_000_000,
                wall_us: 340_000_000,
            },
        );
        world.publish_perf_row(
            3,
            PerfRow {
                lanes: 8,
                shape: Shape::Prefill,
                rounds: 6,
                device_us: 10_000_000,
                wait_us: 500_000,
                wall_us: 12_000_000,
            },
        );

        let summary = rank0.summary(Some(&world), 0);
        // Folded `(lanes, shape)` table still keeps all four distinct lane buckets
        // (223, 224, 225, 228) — summing them naively would yield 1200.0s decode
        // and 65.5s prefill instead of the true slowest-rank totals (360.0s / 25.0s).
        let mut prom = String::new();
        summary.render_prometheus(&mut prom);
        assert!(
            prom.contains("ember_prefill_device_seconds_total 25.000000\n"),
            "{prom}"
        );
        assert!(
            prom.contains("ember_decode_device_seconds_total 360.000000\n"),
            "{prom}"
        );

        let mut json_buf = String::from("{");
        let _ = summary.write_json_entries(&mut json_buf, false);
        json_buf.push('}');
        let parsed_direct: serde_json::Value =
            serde_json::from_str(&json_buf).expect("valid direct json");
        assert_eq!(parsed_direct["ember_prefill_device_seconds_total"], 25.0);
        assert_eq!(parsed_direct["ember_decode_device_seconds_total"], 360.0);

        let mut json_val = serde_json::json!({});
        summary.render_json(&mut json_val);
        assert_eq!(json_val["ember_prefill_device_seconds_total"], 25.0);
        assert_eq!(json_val["ember_decode_device_seconds_total"], 360.0);
    }
}
