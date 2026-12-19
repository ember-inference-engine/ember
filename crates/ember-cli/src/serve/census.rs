//! The untraced decode census (always on on rank 0).
//!
//! The [`WorldRoundTrace`](super::WorldRoundTrace) is a trace: it costs a clock
//! per round and formats a line per round. This module is the cheap counter
//! beside it, so a builder's untraced A/B can still say **which shapes the
//! planner chose**, not only the rate. It writes one line per served minute:
//!
//! ```text
//! [ census ] rank 0 minute 3 uptime_s 180.402 interval_s 60.111 world_rounds 1734 failed 0 launches 1734 dense 0 b32w8p128=1200 t32w8p128=21600 b32w7p64=534 t32w7p64=4272 rounds_1 0 queued_1 0 serial_1 0 rounds_m 1734 queued_m 1700 serial_m 34 dev_us_1 0 wait_us_1 0 wall_us_1 0 out_us_1 0 dev_us_m 17800 wait_us_m 1200 wall_us_m 21500 out_us_m 2500
//! ```
//!
//! `dev_us_*`, `wait_us_*`, `wall_us_*` and `out_us_*` are per-timed-launch
//! averages for that lane class: the graph's own CUDA-event window, the
//! device-stream idle wait before it, the host round span and the host-caused
//! remainder (`wall - device - wait`). They are the same samples
//! `ember_round_*` exports per shape; a class with no timed launch prints
//! zeros rather than omitting the fields.
//!
//! A shape bucket is the executed graph's signed `B`/`W`/`P` plus its family,
//! because a split verifier can sign a fused graph's extents. The fused key is
//! `b<B>w<W>p<P>` (unchanged); a split verifier appends `v` and a split
//! proposal `p`, in both the launch and the `t` token bucket.
//!
//! * `world_rounds` counts successful world decode rounds: the steps bracketed
//!   by [`Serving::begin_world_round`] and a
//!   [`Serving::finish_world_round`] with `ok = true`. A failed round
//!   increments `failed` and contributes neither a world round nor a launch; a
//!   graph that never committed is not evidence of what served.
//! * `launches` counts the speculative launch groups executed in those
//!   successful rounds. One world round can run several groups (a wide
//!   partition, a dense complement), so `world_rounds` and `launches` are
//!   different numerators: a before/after comparison must use the same one.
//!   The `b<B>w<W>p<P>=<n>` buckets sum to `launches`.
//! * A bucket names a **signed speculative graph**, not the live lane count:
//!   `B` is the graph's captured batch (`graph.batch`; a padded shape keeps
//!   its signed `B` even when fewer lanes are submitted), `W` its verification
//!   width and `P` its packed row budget. Width-one graphs are included
//!   (`W = 1`). Each dense group in a successful round increments `dense`
//!   once, regardless of lane count; it has no `b…` bucket.
//! * `t<B>w<W>p<P>=<v>` is the committed token total for that shape's `n`
//!   launch groups: the sum of `CommitOutcome::round_tokens` over the lanes
//!   those groups committed. A padded row that committed nothing contributes
//!   nothing. Tokens per launch are `v/n`; tokens per packed row are
//!   `v/(n*P)`. A legacy line carries only the `b…` fields, so a reader
//!   reports its yield as unknown rather than zero. Dense tokens are not in a
//!   `t…` field.
//! * `rounds_1`/`rounds_m` partition the successful rounds by the live lane
//!   count at the round's start (one lane / more than one); `queued_1` and
//!   `queued_m` are the rounds whose frame was prepared during the previous
//!   round's device window, so the round itself paid no staging host time.
//!   `serial_1`/`serial_m` are the rest. `serial_1_<reason>=<n>` and
//!   `serial_m_<reason>=<n>` name why: the tokens are the stable
//!   `QueueRefusal` tokens, printed only when nonzero. An empty world round
//!   (no live lane) is not classified, so `rounds_1 + rounds_m` can be less
//!   than `world_rounds`; a failed round is in neither.
//! * Only rank 0 carries the counter. Every rank executes the same world
//!   rounds, so rank 1..n print no census and summing their logs cannot
//!   multiply either numerator. A follower's `Serving.census` is `None`.
//! * `interval_s` is the wall the line covers. The last line on a clean stop
//!   covers a partial minute and ends `final=1`.
//!
//! The cost is one key push and one token add per launch, one small vector
//! scan when a round closes, one clock read per world round (the round trace
//! reuses it), and one `String` per minute. There is no per-round output, no
//! `EMBER_TRACE_*` read on the decode seam, and no timer thread.

use super::*;
use std::fmt::Write;
use std::time::{Duration, Instant};

/// How much wall one census line covers.
pub(crate) const INTERVAL: Duration = Duration::from_secs(60);

/// One selected signed speculative graph: captured batch, verification width
/// and packed row budget. A dense step has no such graph and is a separate
/// count, never a key.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct CensusKey {
    batch: usize,
    width: usize,
    packed: usize,
    family: ShapeFamily,
}

/// One speculative launch recorded in the open world round: its signed graph
/// and the tokens its committed lanes published. `tokens` is this launch
/// group's own round count, never a lane's cumulative text length.
#[derive(Debug)]
struct PendingSpec {
    key: CensusKey,
    tokens: u64,
}

/// One shape's accumulated counts in the open interval. `launches` counts
/// launch groups; `tokens` sums the tokens their committed lanes published.
#[derive(Debug)]
struct CensusTally {
    launches: u64,
    tokens: u64,
}

/// One closed world round's split, as the census and `/metrics` count it.
///
/// `more_lanes` is the lane class; `queued` says the round's frame was
/// prepared during the previous round's device window (device-queued or
/// taken from a staged successor); `reason` names the serial reason when it
/// was not (`None` when `queued`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RoundSplit {
    pub(crate) more_lanes: bool,
    pub(crate) queued: bool,
    pub(crate) reason: Option<QueueRefusal>,
}

/// One rank-0 serving thread's untraced round counters.
#[derive(Debug)]
pub(crate) struct RoundCensus {
    started: Instant,
    emitted_at: Instant,
    minute: u64,
    /// Speculative launches recorded in the open world round. They join
    /// `buckets` only when that round finishes successfully.
    pending: Vec<PendingSpec>,
    /// Dense launches recorded in the open world round. They have no signed
    /// speculative graph, so they are a count, not a `b…` bucket.
    pending_dense: u64,
    /// Accumulated speculative buckets for the current, not-yet-emitted
    /// interval.
    buckets: Vec<(CensusKey, CensusTally)>,
    world_rounds: u64,
    launches: u64,
    dense: u64,
    failed: u64,
    /// Successful rounds by lane class (`0` one lane, `1` more).
    rounds: [u64; 2],
    /// Of `rounds`, those whose frame was prepared ahead.
    queued: [u64; 2],
    /// The rest, by serial reason.
    serial: [[u64; QueueRefusal::COUNT]; 2],
    /// Device/wall samples of the timed launches in this interval, by lane
    /// class: `[device_us, wait_us, wall_us, rounds]`. The three averages the
    /// line prints are `device`, `wall` and `outside = wall - device - wait`.
    perf: [[u64; 4]; 2],
}

impl RoundCensus {
    /// Construct the leader's per-minute census; followers return `None`.
    pub(crate) fn for_rank(rank: usize) -> Option<Self> {
        (rank == 0).then(Self::new)
    }

    fn new() -> Self {
        Self::new_at(Instant::now())
    }

    /// A leader's census from the test sampling clock, ignoring the boot environment.
    /// The world-round seam tests must not depend on the test runner's env.
    #[cfg(test)]
    pub(crate) fn test_new() -> Self {
        Self::new_at(sample_clock::stamp(Instant::now()))
    }

    fn new_at(now: Instant) -> Self {
        Self {
            started: now,
            emitted_at: now,
            minute: 0,
            pending: Vec::with_capacity(8),
            pending_dense: 0,
            buckets: Vec::with_capacity(8),
            world_rounds: 0,
            launches: 0,
            dense: 0,
            failed: 0,
            rounds: [0; 2],
            queued: [0; 2],
            serial: [[0; QueueRefusal::COUNT]; 2],
            perf: [[0; 4]; 2],
        }
    }

    /// Add one measured launch to the interval's device/wall averages. The
    /// caller (rank 0) has already folded the world's ranks, so these are the
    /// same samples `/metrics` exports.
    pub(crate) fn note_perf(
        &mut self,
        more_lanes: bool,
        device_us: u64,
        wait_us: u64,
        wall_us: u64,
    ) {
        let class = usize::from(more_lanes);
        self.perf[class][0] = self.perf[class][0].saturating_add(device_us);
        self.perf[class][1] = self.perf[class][1].saturating_add(wait_us);
        self.perf[class][2] = self.perf[class][2].saturating_add(wall_us);
        self.perf[class][3] = self.perf[class][3].saturating_add(1);
    }

    /// Start a world round: any key left over from a round that never finished
    /// (an abandoned step) is dropped, never folded into the next one.
    pub(crate) fn begin_round(&mut self) {
        self.pending.clear();
        self.pending_dense = 0;
    }

    /// Record one speculative launch in the open round from its **signed
    /// graph** extents: captured batch, verification width, packed row budget,
    /// and the tokens its committed lanes published. A graph wider than the
    /// cohort keeps its signed batch, so a padded `B8` launch with seven
    /// submitted lanes is still `b8…`. `tokens` is the group's sum of
    /// `CommitOutcome::round_tokens`; a padded row that committed nothing
    /// contributes nothing.
    pub(crate) fn note_spec(
        &mut self,
        batch: usize,
        width: usize,
        packed: usize,
        tokens: usize,
        family: ShapeFamily,
    ) {
        if batch == 0 || width == 0 {
            return;
        }
        self.pending.push(PendingSpec {
            key: CensusKey {
                batch,
                width,
                packed,
                family,
            },
            tokens: u64::try_from(tokens).unwrap_or(u64::MAX),
        });
    }

    /// Record one true dense decode step in the open round. It has no signed
    /// speculative graph, verification width or packed budget, so it is only a
    /// count; `w0p0` is not a signed shape.
    pub(crate) fn note_dense(&mut self) {
        self.pending_dense = self.pending_dense.saturating_add(1);
    }

    /// Close the open world round. A failed round's launches and tokens never
    /// enter the counters; it only raises `failed`. Returns the minute line
    /// when the interval is due.
    pub(crate) fn finish_round(
        &mut self,
        now: Instant,
        ok: bool,
        split: Option<RoundSplit>,
    ) -> Option<String> {
        if ok {
            if let Some(split) = split {
                let class = usize::from(split.more_lanes);
                self.rounds[class] = self.rounds[class].saturating_add(1);
                if split.queued {
                    self.queued[class] = self.queued[class].saturating_add(1);
                } else {
                    let reason = split.reason.unwrap_or(QueueRefusal::GroupedSerial);
                    let count = &mut self.serial[class][reason.index()];
                    *count = count.saturating_add(1);
                }
            }
            // `pop` ends each borrow of `pending` before `add` takes `&mut
            // self`; bucket order is normalised at emission, so the pop order
            // is not observable.
            while let Some(spec) = self.pending.pop() {
                self.add(spec.key, spec.tokens);
            }
            let dense = std::mem::take(&mut self.pending_dense);
            self.dense = self.dense.saturating_add(dense);
            self.world_rounds = self.world_rounds.saturating_add(1);
        } else {
            self.pending.clear();
            self.pending_dense = 0;
            self.failed = self.failed.saturating_add(1);
        }
        if now.saturating_duration_since(self.emitted_at) < INTERVAL {
            return None;
        }
        self.line(now, false)
    }

    /// Emit the remaining interval at a clean stop. The round the stop aborted
    /// is not counted; its pending launches and tokens are discarded. Returns
    /// `None` when this boot has produced no round since the previous line, so
    /// an idle boot writes no census (a missing census is not zero rounds).
    pub(crate) fn flush(&mut self, now: Instant) -> Option<String> {
        self.pending.clear();
        self.pending_dense = 0;
        self.line(now, true)
    }

    fn add(&mut self, key: CensusKey, tokens: u64) {
        self.launches = self.launches.saturating_add(1);
        if let Some((_, tally)) = self.buckets.iter_mut().find(|(seen, _)| *seen == key) {
            tally.launches = tally.launches.saturating_add(1);
            tally.tokens = tally.tokens.saturating_add(tokens);
        } else {
            self.buckets.push((
                key,
                CensusTally {
                    launches: 1,
                    tokens,
                },
            ));
        }
    }

    fn line(&mut self, now: Instant, last: bool) -> Option<String> {
        if self.world_rounds == 0 && self.failed == 0 && self.launches == 0 && self.dense == 0 {
            return None;
        }
        let interval_s = now.saturating_duration_since(self.emitted_at).as_secs_f64();
        let uptime_s = now.saturating_duration_since(self.started).as_secs_f64();
        self.buckets.sort_by_key(|(key, _)| *key);
        let mut line = format!(
            "[ census ] rank 0 minute {} uptime_s {uptime_s:.3} interval_s {interval_s:.3} \
             world_rounds {} failed {} launches {} dense {}",
            self.minute + 1,
            self.world_rounds,
            self.failed,
            self.launches,
            self.dense,
        );
        // Each bucket keeps its launch count in `b…` and adds the yield in a
        // paired `t…`; a legacy reader that only knows `b…` still sums the
        // launches and ignores the yield.
        for (key, tally) in &self.buckets {
            // A split phase's key carries its suffix (`v` for a verifier, `p`
            // for a proposal) so a verifier that signs the same B/W/P as a
            // fused graph keeps its own bucket. The fused key is unchanged.
            let suffix = key.family.suffix();
            write!(
                line,
                " b{}w{}p{}{}={} t{}w{}p{}{}={}",
                key.batch,
                key.width,
                key.packed,
                suffix,
                tally.launches,
                key.batch,
                key.width,
                key.packed,
                suffix,
                tally.tokens
            )
            .expect("write to String");
        }
        // The split follows the legacy counts so a reader of the prefix is
        // unchanged. Reasons are printed only when nonzero; the totals always
        // print so an interval with no serial round still shows the shape.
        let serial_1: u64 = self.serial[0].iter().sum();
        let serial_m: u64 = self.serial[1].iter().sum();
        write!(
            line,
            " rounds_1 {} queued_1 {} serial_1 {serial_1} rounds_m {} queued_m {} serial_m {serial_m}",
            self.rounds[0], self.queued[0], self.rounds[1], self.queued[1],
        )
        .expect("write to String");
        for (class, tag) in [(0usize, "1"), (1usize, "m")] {
            for (reason, count) in QueueRefusal::ALL.iter().zip(self.serial[class]) {
                if count > 0 {
                    write!(line, " serial_{tag}_{}={count}", reason.token())
                        .expect("write to String");
                }
            }
        }
        // The three numbers a host-time change is judged by, per lane class:
        // the graph's own device time, the host wall, and the host-caused
        // remainder. `wait_us` is printed beside them so `device + wait +
        // outside == wall` is checkable from the line; `/metrics` keeps the
        // same four per shape.
        for (class, tag) in [(0usize, "1"), (1usize, "m")] {
            let [device, wait, wall, rounds] = self.perf[class];
            let n = rounds.max(1);
            let outside = wall.saturating_sub(device).saturating_sub(wait);
            write!(
                line,
                " dev_us_{tag} {} wait_us_{tag} {} wall_us_{tag} {} out_us_{tag} {}",
                device / n,
                wait / n,
                wall / n,
                outside / n,
            )
            .expect("write to String");
        }
        if last {
            line.push_str(" final=1");
        }
        self.minute = self.minute.saturating_add(1);

        self.emitted_at = now;
        self.buckets.clear();
        self.world_rounds = 0;
        self.launches = 0;
        self.dense = 0;
        self.failed = 0;
        self.rounds = [0; 2];
        self.queued = [0; 2];
        self.serial = [[0; QueueRefusal::COUNT]; 2];
        self.perf = [[0; 4]; 2];
        Some(line)
    }
}

#[cfg(test)]
thread_local! {
    /// The last census line [`Serving::finish_census_round`] or
    /// [`Serving::flush_census`] produced on this thread. A seam test can
    /// assert the line without reading the process's stdout.
    static LAST_CENSUS_LINE: std::cell::RefCell<Option<String>> =
        const { std::cell::RefCell::new(None) };
}

/// Take the last census line this thread emitted, if any.
#[cfg(test)]
pub(crate) fn take_last_census_line() -> Option<String> {
    LAST_CENSUS_LINE.with(|line| line.borrow_mut().take())
}

impl Serving {
    /// Start the census's open world round. Called by the world-round seam
    /// beside the trace's `begin_at`, before a step can move or finish a lane.
    pub(super) fn begin_census_round(&mut self) {
        crate::planner_ledger::event_raw("round_begin", |out| {
            std::io::Write::write_all(out, b"{}")
        });
        if let Some(census) = self.census.as_mut() {
            census.begin_round();
        }
    }

    /// Record one speculative launch of the open world round from the executed
    /// graph's signed extents and the tokens its committed lanes published.
    /// The bucket uses the graph's captured batch, so a padded graph is
    /// reported as its signed `B`, never as the smaller cohort that submitted
    /// to it. `tokens` is this launch group's own round-token sum. `probe`
    /// names an exploration/probe plan for the always-on summary; it never
    /// changes the census line. `None`/opt-out is checked before any work.
    pub(crate) fn note_census_spec(
        &mut self,
        batch: usize,
        width: usize,
        packed: usize,
        tokens: usize,
        probe: bool,
        family: ShapeFamily,
    ) {
        // The summary is always on (rank 0) and independent of the optional
        // census line.
        self.note_planner_summary_spec(batch, width, packed, tokens, probe, family);
        if let Some(census) = self.census.as_mut() {
            census.note_spec(batch, width, packed, tokens, family);
        }
    }

    /// Record one true dense decode step of the open world round. It has no signed
    /// speculative graph to name; `tokens` is its committed round-token sum for
    /// the always-on summary.
    pub(crate) fn note_census_dense(&mut self, tokens: usize) {
        self.note_planner_summary_dense(tokens);
        if let Some(census) = self.census.as_mut() {
            census.note_dense();
        }
    }

    /// Close the census's world round with the step's outcome; a failed step
    /// contributes only `failed`. Emits a line when the minute is due.
    pub(super) fn finish_census_round(
        &mut self,
        now: Instant,
        ok: bool,
        split: Option<RoundSplit>,
    ) {
        #[cfg(test)]
        let now = self
            .census
            .as_ref()
            .map_or(now, |_| sample_clock::stamp(now));
        crate::planner_ledger::event_raw("round_finish", |out| {
            use crate::planner_ledger::json_wire::{write_bool, write_opt_u64};
            use std::io::Write;
            out.write_all(b"{\"census_minute\":")?;
            write_opt_u64(out, self.census.as_ref().map(|c| c.minute + 1))?;
            out.write_all(b",\"success\":")?;
            write_bool(out, ok)?;
            out.write_all(b"}")
        });
        let Some(line) = self
            .census
            .as_mut()
            .and_then(|c| c.finish_round(now, ok, split))
        else {
            return;
        };
        #[cfg(test)]
        LAST_CENSUS_LINE.with(|slot| *slot.borrow_mut() = Some(line.clone()));
        serve_out!("{line}");
    }

    /// Emit the partial interval before a clean stop.
    pub(crate) fn flush_census(&mut self) {
        let Some(line) = self
            .census
            .as_mut()
            .and_then(|c| c.flush(std::time::Instant::now()))
        else {
            return;
        };
        #[cfg(test)]
        LAST_CENSUS_LINE.with(|slot| *slot.borrow_mut() = Some(line.clone()));
        serve_out!("{line}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key_bucket(line: &str, key: &str) -> Option<u64> {
        line.split_whitespace()
            .find_map(|field| field.strip_prefix(key)?.strip_prefix('='))
            .and_then(|count| count.parse().ok())
    }

    fn field<'a>(line: &'a str, name: &str) -> &'a str {
        let mut words = line.split_whitespace();
        while let Some(word) = words.next() {
            if word == name {
                return words.next().expect("the key has a value");
            }
        }
        panic!("{name} is absent from {line}");
    }

    fn at(base: Instant, millis: u64) -> Instant {
        base + Duration::from_millis(millis)
    }

    /// A split verifier signs the fused graph's extents in the catalogues that
    /// carry both; its bucket must stay apart from the fused graph's.
    #[test]
    fn a_split_verifier_bucket_is_keyed_apart_from_a_fused_graph_with_the_same_extents() {
        let base = Instant::now();
        let mut census = RoundCensus::new_at(base);
        census.begin_round();
        census.note_spec(6, 8, 48, 7, ShapeFamily::Fused);
        census.note_spec(6, 8, 48, 9, ShapeFamily::Verify);
        assert_eq!(census.finish_round(at(base, 500), true, None), None);
        census.begin_round();
        let line = census
            .finish_round(at(base, 60_250), true, None)
            .expect("the first interval is due");
        assert_eq!(key_bucket(&line, "b6w8p48"), Some(1));
        assert_eq!(key_bucket(&line, "t6w8p48"), Some(7));
        assert_eq!(key_bucket(&line, "b6w8p48v"), Some(1));
        assert_eq!(key_bucket(&line, "t6w8p48v"), Some(9));
    }

    /// One successful round's keys fold into one interval line; a dense step is
    /// counted separately and never invents a `w0p0` signed shape.
    #[test]
    fn a_minute_line_counts_launches_by_signed_graph_batch_width_and_packed_budget() {
        let base = Instant::now();
        let mut census = RoundCensus::new_at(base);
        census.begin_round();
        census.note_spec(8, 8, 64, 12, ShapeFamily::Fused);
        census.note_spec(8, 8, 64, 11, ShapeFamily::Fused);
        census.note_spec(4, 8, 20, 5, ShapeFamily::Fused);
        census.note_dense();
        assert_eq!(census.finish_round(at(base, 500), true, None), None);
        census.begin_round();
        census.note_dense();
        let line = census
            .finish_round(at(base, 60_250), true, None)
            .expect("the first interval is due");
        assert!(line.starts_with("[ census ] rank 0 minute 1 "), "{line}");
        assert_eq!(field(&line, "world_rounds"), "2");
        assert_eq!(field(&line, "failed"), "0");
        assert_eq!(field(&line, "launches"), "3");
        assert_eq!(field(&line, "dense"), "2");
        assert_eq!(field(&line, "interval_s"), "60.250");
        assert_eq!(key_bucket(&line, "b4w8p20"), Some(1));
        assert_eq!(key_bucket(&line, "b8w8p64"), Some(2));
        assert_eq!(key_bucket(&line, "t4w8p20"), Some(5));
        assert_eq!(
            key_bucket(&line, "t8w8p64"),
            Some(23),
            "two launches of one shape add their own committed tokens: {line}"
        );
        assert_eq!(key_bucket(&line, "b2w0p0"), None);
        assert!(!line.contains("w0p0"));
        assert!(!line.contains("final=1"));

        // The next line starts a fresh interval: the previous counts are gone.
        census.begin_round();
        census.note_spec(1, 1, 1, 1, ShapeFamily::Fused);
        assert_eq!(census.finish_round(at(base, 60_400), true, None), None);
        let line = census
            .flush(at(base, 60_500))
            .expect("flush emits the counts since the last line");
        assert!(line.contains(" minute 2 "), "{line}");
        assert_eq!(field(&line, "world_rounds"), "1");
        assert_eq!(field(&line, "launches"), "1");
        assert_eq!(field(&line, "dense"), "0");
        assert_eq!(key_bucket(&line, "b1w1p1"), Some(1));
        assert_eq!(key_bucket(&line, "t1w1p1"), Some(1));
        assert!(line.ends_with(" final=1"), "{line}");
    }

    /// A named launch that published no tokens is still a shape decision and
    /// its yield is an explicit zero, never a missing `t…` field.
    #[test]
    fn a_zero_yield_launch_emits_an_explicit_zero() {
        let base = Instant::now();
        let mut census = RoundCensus::new_at(base);
        census.begin_round();
        census.note_spec(4, 8, 20, 0, ShapeFamily::Fused);
        let line = census
            .finish_round(at(base, 60_000), true, None)
            .expect("the interval is due");
        assert_eq!(key_bucket(&line, "b4w8p20"), Some(1));
        assert_eq!(key_bucket(&line, "t4w8p20"), Some(0));
    }

    /// A stop after a committed launch but during its successor reports
    /// only the completed shape, not an extra launch for the unfinished step.
    #[test]
    fn final_interval_excludes_the_incomplete_successor() {
        let base = Instant::now();
        let mut census = RoundCensus::new_at(base);
        census.begin_round();
        census.note_spec(4, 8, 20, 5, ShapeFamily::Fused);
        assert!(census.finish_round(at(base, 500), true, None).is_none());
        census.begin_round();
        census.note_spec(8, 8, 64, 9, ShapeFamily::Fused);
        let line = census
            .flush(at(base, 1_000))
            .expect("the partial interval has one launch");
        assert_eq!(key_bucket(&line, "b4w8p20"), Some(1));
        assert_eq!(key_bucket(&line, "t4w8p20"), Some(5));
        assert_eq!(key_bucket(&line, "b8w8p64"), None);
        assert_eq!(key_bucket(&line, "t8w8p64"), None);
    }

    /// A failed world round is not a shape decision: its launch keys never
    /// count, and the failure is named separately.
    #[test]
    fn a_failed_round_is_a_failure_not_a_bucket() {
        let base = Instant::now();
        let mut census = RoundCensus::new_at(base);
        census.begin_round();
        census.note_spec(8, 8, 128, 9, ShapeFamily::Fused);
        assert_eq!(census.finish_round(at(base, 100), false, None), None);
        census.begin_round();
        census.note_spec(4, 8, 64, 4, ShapeFamily::Fused);
        let line = census
            .finish_round(at(base, 61_000), true, None)
            .expect("the interval is due");
        assert_eq!(field(&line, "world_rounds"), "1");
        assert_eq!(field(&line, "launches"), "1");
        assert_eq!(field(&line, "failed"), "1");
        assert_eq!(key_bucket(&line, "b8w8p128"), None);
        assert_eq!(key_bucket(&line, "t8w8p128"), None);
        assert_eq!(key_bucket(&line, "b4w8p64"), Some(1));
        assert_eq!(key_bucket(&line, "t4w8p64"), Some(4));
    }

    /// Starting a new round abandons keys an unfinished step left behind.
    #[test]
    fn a_new_round_cannot_inherit_an_abandoned_launch() {
        let base = Instant::now();
        let mut census = RoundCensus::new_at(base);
        census.begin_round();
        census.note_spec(8, 8, 128, 9, ShapeFamily::Fused);
        census.begin_round();
        census.note_spec(4, 8, 64, 4, ShapeFamily::Fused);
        let line = census
            .finish_round(at(base, 60_000), true, None)
            .expect("the interval is due");
        assert_eq!(field(&line, "world_rounds"), "1");
        assert_eq!(field(&line, "launches"), "1");
        assert_eq!(key_bucket(&line, "b4w8p64"), Some(1));
        assert_eq!(key_bucket(&line, "t4w8p64"), Some(4));
        assert_eq!(key_bucket(&line, "b8w8p128"), None);
        assert_eq!(key_bucket(&line, "t8w8p128"), None);
    }

    /// A boot that never closes a world round has no census line: the absence
    /// of the line is missing evidence, not a zero-round claim.
    #[test]
    fn an_idle_boot_writes_nothing() {
        let base = Instant::now();
        let mut census = RoundCensus::new_at(base);
        assert_eq!(census.flush(at(base, 120_000)), None);
    }

    /// A successful world round is part of the world-round numerator even
    /// when its step carried no signed shape the census could name; the
    /// launch numerator stays zero.
    #[test]
    fn a_world_round_without_a_named_launch_still_counts() {
        let base = Instant::now();
        let mut census = RoundCensus::new_at(base);
        census.begin_round();
        let line = census
            .finish_round(at(base, 60_000), true, None)
            .expect("a successful world round is evidence");
        assert_eq!(field(&line, "world_rounds"), "1");
        assert_eq!(field(&line, "launches"), "0");
        assert_eq!(field(&line, "dense"), "0");
    }

    /// The per-launch device/wall samples print as class averages, with
    /// `outside = wall - device - wait` checkable from the line.
    #[test]
    fn the_census_prints_device_wait_wall_and_outside_averages() {
        let base = Instant::now();
        let mut census = RoundCensus::new_at(base);
        census.begin_round();
        census.note_perf(false, 8_000, 500, 10_000);
        census.note_perf(false, 12_000, 700, 14_000);
        census.note_perf(true, 18_000, 1_000, 21_000);
        let line = census
            .finish_round(at(base, 60_000), true, None)
            .expect("the interval is due");
        assert_eq!(field(&line, "dev_us_1"), "10000");
        assert_eq!(field(&line, "wait_us_1"), "600");
        assert_eq!(field(&line, "wall_us_1"), "12000");
        assert_eq!(field(&line, "out_us_1"), "1400");
        assert_eq!(field(&line, "dev_us_m"), "18000");
        assert_eq!(field(&line, "wait_us_m"), "1000");
        assert_eq!(field(&line, "wall_us_m"), "21000");
        assert_eq!(field(&line, "out_us_m"), "2000");
    }

    /// A failed round alone still produces the interval line so the failure is
    /// not silently swallowed.
    #[test]
    fn failures_alone_are_still_reported() {
        let base = Instant::now();
        let mut census = RoundCensus::new_at(base);
        census.begin_round();
        assert_eq!(census.finish_round(at(base, 100), false, None), None);
        let line = census
            .flush(at(base, 10_000))
            .expect("a failed round is evidence");
        assert_eq!(field(&line, "world_rounds"), "0");
        assert_eq!(field(&line, "launches"), "0");
        assert_eq!(field(&line, "failed"), "1");
        assert!(line.ends_with(" final=1"), "{line}");
    }

    /// Only rank 0 keeps the per-minute census counter.
    #[test]
    fn the_census_is_leader_only() {
        assert!(RoundCensus::for_rank(0).is_some());
        assert!(RoundCensus::for_rank(1).is_none());
        assert!(RoundCensus::for_rank(3).is_none());
    }
}
