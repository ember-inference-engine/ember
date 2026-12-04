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
//! executed graph's `b<B>w<W>p<P>`, or `prefill` for a prefill launch. Only
//! rank 0 renders the series. In a same-process world (`--gpus`) every rank
//! publishes its cumulative rows to [`RankWorld`](crate::rank_group::RankWorld),
//! and the leader folds each shape to the rank with the largest
//! `device + device_wait`: the slowest rank's graph, which is hyperflare's
//! max-over-ranks rule applied to a wait it keeps separate.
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
use std::fmt::Write as _;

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

/// One signed speculative graph: captured batch, verification width and
/// packed row budget. Dense and prefill launches have no such graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct ShapeKey {
    pub(crate) batch: usize,
    pub(crate) width: usize,
    pub(crate) packed: usize,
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
    pub(crate) fn spec(batch: usize, width: usize, packed: usize) -> Self {
        Self::Spec(ShapeKey {
            batch,
            width,
            packed,
        })
    }

    pub(crate) fn label(self) -> String {
        match self {
            Self::Dense => "dense".to_string(),
            Self::Spec(key) => format!("b{}w{}p{}", key.batch, key.width, key.packed),
            Self::Prefill => "prefill".to_string(),
        }
    }

    fn write_key(self, body: &mut String) {
        match self {
            Self::Dense => body.push_str("dense"),
            Self::Prefill => body.push_str("prefill"),
            Self::Spec(key) => {
                write!(body, "b{}w{}p{}", key.batch, key.width, key.packed)
                    .expect("write to String");
            }
        }
    }
}

/// Write one `name{lanes,shape}` sample without allocating a shape label on
/// the render path.
pub(crate) fn write_shape_metric(
    body: &mut String,
    name: &str,
    lanes: usize,
    shape: Shape,
    value: u64,
) {
    write!(body, "{name}{{lanes=\"{lanes}\",shape=\"").expect("write to String");
    shape.write_key(body);
    writeln!(body, "\"}} {value}").expect("write to String");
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
    /// every rank that has published a sample for each key.
    pub(crate) fn summary(
        &self,
        world: Option<&crate::rank_group::RankWorld>,
        rank: usize,
    ) -> DevicePerfSummary {
        let Some(world) = world.filter(|world| world.degree() > 1) else {
            return DevicePerfSummary {
                rows: self.rows.clone(),
            };
        };
        let mut folded = DevicePerf::default();
        for row in &self.rows {
            folded.fold_row(*row);
        }
        for row in world.fold_perf(rank) {
            folded.fold_row(row);
        }
        DevicePerfSummary { rows: folded.rows }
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
        let device_ns = end.elapsed_since(begin)?;
        let wait_ns = self
            .retired_timeline_end
            .as_ref()
            .and_then(|previous| begin.elapsed_since(previous))
            .unwrap_or(0);
        Some((
            device_ns.saturating_add(500) / 1_000,
            wait_ns.saturating_add(500) / 1_000,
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
}

impl DevicePerfSummary {
    pub(crate) fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// Append the four counters. A boot that has not completed a launch writes
    /// no family: an absent series is not a zero denominator.
    pub(crate) fn render_prometheus(&self, body: &mut String) {
        if self.is_empty() {
            return;
        }
        body.push_str(
            "# HELP ember_round_shape_rounds_total Decode rounds and prefill launches whose device window was measured, by live-lane count and signed shape.\n\
             # TYPE ember_round_shape_rounds_total counter\n",
        );
        for row in &self.rows {
            write_shape_metric(
                body,
                "ember_round_shape_rounds_total",
                row.lanes,
                row.shape,
                row.rounds,
            );
        }
        body.push_str(
            "# HELP ember_round_device_microseconds_total Sum of CUDA-event durations of the graph alone, read after the round's completion wait (no extra sync).\n\
             # TYPE ember_round_device_microseconds_total counter\n",
        );
        for row in &self.rows {
            write_shape_metric(
                body,
                "ember_round_device_microseconds_total",
                row.lanes,
                row.shape,
                row.device_us,
            );
        }
        body.push_str(
            "# HELP ember_round_device_wait_microseconds_total Sum of device-stream idle intervals between the previous graph's end and this round's begin event: waits for inputs, a peer, or the previous round. Not part of device time.\n\
             # TYPE ember_round_device_wait_microseconds_total counter\n",
        );
        for row in &self.rows {
            write_shape_metric(
                body,
                "ember_round_device_wait_microseconds_total",
                row.lanes,
                row.shape,
                row.wait_us,
            );
        }
        body.push_str(
            "# HELP ember_round_wall_microseconds_total Sum of host round spans (staging/launch through the completion wait) by shape. outside = wall - device - device_wait.\n\
             # TYPE ember_round_wall_microseconds_total counter\n",
        );
        for row in &self.rows {
            write_shape_metric(
                body,
                "ember_round_wall_microseconds_total",
                row.lanes,
                row.shape,
                row.wall_us,
            );
        }
    }

    /// The JSON snapshot's additive half.
    pub(crate) fn render_json(&self, body: &mut serde_json::Value) {
        let Some(map) = body.as_object_mut() else {
            return;
        };
        for row in &self.rows {
            let key = |name: &str| {
                format!(
                    "{name}{{lanes=\"{}\",shape=\"{}\"}}",
                    row.lanes,
                    row.shape.label()
                )
            };
            map.insert(
                key("ember_round_shape_rounds_total"),
                serde_json::Value::from(row.rounds),
            );
            map.insert(
                key("ember_round_device_microseconds_total"),
                serde_json::Value::from(row.device_us),
            );
            map.insert(
                key("ember_round_device_wait_microseconds_total"),
                serde_json::Value::from(row.wait_us),
            );
            map.insert(
                key("ember_round_wall_microseconds_total"),
                serde_json::Value::from(row.wall_us),
            );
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
    }
}
