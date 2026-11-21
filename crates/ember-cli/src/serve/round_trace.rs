//! The per-world-round decode trace (`EMBER_TRACE_BATCH=1`).
//!
//! A lane's decode rate has two factors: the tokens its round emits and how
//! often its rounds come. The existing lines answer the first (the committed
//! offers and accepts) but not the second's gap: a decode span also contains
//! the boundary between two rounds, and that is where a joiner's prefill or an
//! admission can sit. This module owns one line per **world round** — one
//! iteration of the wave driver's decode loop — with both factors and the gap
//! split:
//!
//! ```text
//! [ round ] rank 0 wave 7 step 3 lanes 2 arm spec graph packed-speculative2x8-tokens9 \
//!   us 8800 gap_us 5800 gap_cold=0 prefill_us 1200 admit_us 300 idle_us 4300 \
//!   events prefill:1x2,admit:1 ok=1 lane 0 7/3/3 lane 1 6/2/2
//! ```
//!
//! * `us` is this round's own span, from the step's entry to the return of
//!   `decode_step`. `gap_us` is the previous round's end to this round's
//!   entry, so `us + gap_us` is the interval between two consecutive rounds.
//! * `gap_cold=1` marks a wave's first round (or the first line after a
//!   wave change: it has no predecessor in the same wave, so its gap belongs
//!   to whatever ran before the wave and is not charged to decode.
//! * `prefill_us` and `admit_us` are the host-observed spans of a prefill
//!   launch and an admission recorded between the two rounds; `idle_us` is
//!   the rest of the gap (host boundary/plan work, or device idle). `events`
//!   names which lane each recorded event belonged to.
//! * `lane <slot> <offered>/<accepted>/<emitted>` is the round's per-lane
//!   token accounting. Dense lanes offer and accept one token per step; a
//!   speculative lane's row is its own `CommitOutcome`.
//!
//! The line is a trace, not a policy input: with `EMBER_TRACE_BATCH` unset the
//! `Serving` field is `None` and every seam below is one `if let` over it.

use super::*;

/// The decode arm this round actually ran.
///
/// `Spec` covers both speculative shapes: the packed round
/// (`packed-speculative{B}x{W}`) and the reference's width-one round
/// (`speculative{B}x1`). The graph names the shape; the per-lane rows carry the
/// tokens the round emitted. [`WorldRoundTrace::mark_spec`] is called by the
/// routes that run a speculative round (`decode_spec_wave`'s entry among them,
/// and the step that commits a queued round); `Dense` is the default.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RoundArm {
    Dense,
    Spec,
}

impl RoundArm {
    fn as_str(self) -> &'static str {
        match self {
            RoundArm::Dense => "dense",
            RoundArm::Spec => "spec",
        }
    }
}

/// A host event recorded between two world rounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GapKind {
    /// One launch of a lane's prefill ladder.
    Prefill,
    /// A lane admitted into the running wave.
    Admit,
}

impl GapKind {
    fn as_str(self) -> &'static str {
        match self {
            GapKind::Prefill => "prefill",
            GapKind::Admit => "admit",
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct GapEvent {
    kind: GapKind,
    slot: i64,
    us: u64,
}

/// One lane's tokens in a round. A lane can be committed twice in one step
/// (a drained round and a dense step in the same iteration); the counts add.
#[derive(Clone, Copy, Debug, Default)]
struct LaneRound {
    slot: i64,
    offered: usize,
    accepted: usize,
    emitted: usize,
}

/// The round whose line is being filled. `gap` is `None` on a wave's first
/// round; `events` is the compact pre-rendered event list for the line.
#[derive(Debug)]
struct RoundSpan {
    rank: usize,
    wave: u64,
    step: i64,
    began: std::time::Instant,
    lanes: usize,
    arm: RoundArm,
    /// Successful carried group sequence, including repeated and partial launches.
    groups: String,
    gap_us: Option<u64>,
    prefill_us: u64,
    admit_us: u64,
    events: String,
}

/// The per-round trace state. Only present when `EMBER_TRACE_BATCH` is set.
#[derive(Debug, Default)]
pub(crate) struct WorldRoundTrace {
    span: Option<RoundSpan>,
    /// The previous round's end, for this round's gap.
    last_end: Option<std::time::Instant>,
    /// The previous round's wave; a change makes the next gap cold.
    last_wave: Option<u64>,
    /// Events recorded since the previous round ended.
    events: Vec<GapEvent>,
    graphs: Vec<String>,
    lanes: Vec<LaneRound>,
}

impl WorldRoundTrace {
    /// The switch. Resolved at boot like every other serving trace: the run
    /// files set it in the server's environment, so no seam pays a lookup per
    /// round.
    pub(crate) fn from_env() -> Option<Self> {
        std::env::var_os("EMBER_TRACE_BATCH").map(|_| Self::default())
    }

    /// Whether a world round is currently being recorded. A launch outside
    /// one (the single-request completion path) has no round to name.
    pub(crate) fn active(&self) -> bool {
        self.span.is_some()
    }

    /// Name the open round's arm speculative; every other route keeps `Dense`.
    pub(crate) fn mark_spec(&mut self) {
        if let Some(span) = self.span.as_mut() {
            span.arm = RoundArm::Spec;
        }
    }

    /// Name the open round a wide dispatch: the leader-priced partition ran
    /// every planned group as carried. A fallback never sets it.
    fn mark_wide<'a>(&mut self, groups: impl Iterator<Item = (&'a str, usize)>) {
        use std::fmt::Write;
        if let Some(span) = self.span.as_mut() {
            for (graph, lanes) in groups {
                if !span.groups.is_empty() {
                    span.groups.push(',');
                }
                write!(span.groups, "{graph}:{lanes}").expect("write to String");
            }
        }
    }

    /// A wave boundary has no previous round to inherit a gap from.
    pub(crate) fn reset(&mut self) {
        self.span = None;
        self.last_end = None;
        self.last_wave = None;
        self.events.clear();
        self.graphs.clear();
        self.lanes.clear();
    }

    fn note(&mut self, kind: GapKind, slot: i64, us: u64) {
        // The gap is host-observed and the serving loop is single-threaded, so
        // a plain vector is the whole ledger.
        self.events.push(GapEvent { kind, slot, us });
    }

    fn note_graph(&mut self, graph: &str) {
        if self.span.is_none() || graph.is_empty() {
            return;
        }
        if self.graphs.iter().all(|seen| seen != graph) {
            self.graphs.push(graph.to_string());
        }
    }

    fn note_lane(&mut self, slot: i64, offered: usize, accepted: usize, emitted: usize) {
        if self.span.is_none() {
            return;
        }
        if let Some(lane) = self.lanes.iter_mut().find(|lane| lane.slot == slot) {
            lane.offered = lane.offered.saturating_add(offered);
            lane.accepted = lane.accepted.saturating_add(accepted);
            lane.emitted = lane.emitted.saturating_add(emitted);
        } else {
            self.lanes.push(LaneRound {
                slot,
                offered,
                accepted,
                emitted,
            });
        }
    }

    fn begin_at(
        &mut self,
        now: std::time::Instant,
        rank: usize,
        wave: u64,
        step: i64,
        slots: impl IntoIterator<Item = i64>,
        arm: RoundArm,
    ) {
        let (gap_us, prefill_us, admit_us, events) = match self.last_end.filter(|end| *end <= now) {
            Some(end) if self.last_wave == Some(wave) => {
                let gap = micros(end, now);
                let mut prefill_us = 0u64;
                let mut admit_us = 0u64;
                // The first 24 distinct (kind, slot) pairs are named on the
                // line; a pathological boundary's remaining events still
                // contribute to the spans and the idle remainder below.
                let mut compact: Vec<(GapKind, i64, usize)> = Vec::new();
                for event in self.events.drain(..) {
                    match event.kind {
                        GapKind::Prefill => prefill_us = prefill_us.saturating_add(event.us),
                        GapKind::Admit => admit_us = admit_us.saturating_add(event.us),
                    }
                    if let Some(entry) = compact
                        .iter_mut()
                        .find(|entry| entry.0 == event.kind && entry.1 == event.slot)
                    {
                        entry.2 += 1;
                    } else if compact.len() < 24 {
                        compact.push((event.kind, event.slot, 1));
                    }
                }
                let events = compact
                    .iter()
                    .map(|(kind, slot, count)| format!("{}:{slot}x{count}", kind.as_str()))
                    .collect::<Vec<_>>()
                    .join(",");
                (Some(gap), prefill_us, admit_us, events)
            }
            _ => {
                // A cold round: whatever happened between waves is not this
                // wave's decode gap, and its events are not charged to it.
                self.events.clear();
                (None, 0, 0, String::new())
            }
        };
        self.lanes.clear();
        self.graphs.clear();
        self.lanes.extend(slots.into_iter().map(|slot| LaneRound {
            slot,
            ..LaneRound::default()
        }));
        self.span = Some(RoundSpan {
            rank,
            wave,
            step,
            began: now,
            lanes: self.lanes.len(),
            arm,
            groups: String::new(),
            gap_us,
            prefill_us,
            admit_us,
            events,
        });
    }

    fn finish_at(&mut self, now: std::time::Instant, ok: bool) -> Option<String> {
        let span = self.span.take()?;
        let us = micros(span.began, now);
        let mut line = format!(
            "[ round ] rank {} wave {} step {} lanes {} arm {} graph {} us {us} gap_us {} \
             gap_cold={} prefill_us {} admit_us {} idle_us {} events {} ok={}",
            span.rank,
            span.wave,
            span.step,
            span.lanes,
            span.arm.as_str(),
            if self.graphs.is_empty() {
                "-".to_string()
            } else {
                self.graphs.join(",")
            },
            span.gap_us.unwrap_or(0),
            if span.gap_us.is_none() { 1 } else { 0 },
            span.prefill_us,
            span.admit_us,
            span.gap_us
                .unwrap_or(0)
                .saturating_sub(span.prefill_us.saturating_add(span.admit_us)),
            if span.events.is_empty() {
                "-".to_string()
            } else {
                span.events
            },
            if ok { 1 } else { 0 },
        );
        let mut lanes: Vec<LaneRound> = std::mem::take(&mut self.lanes);
        lanes.sort_by_key(|lane| lane.slot);
        for lane in lanes {
            line.push_str(&format!(
                " lane {} {}/{}/{}",
                lane.slot, lane.offered, lane.accepted, lane.emitted
            ));
        }
        // Keep dispatch=wide last for older consumers. Graph labels alone
        // cannot distinguish two launches of the same graph from one.
        if ok && !span.groups.is_empty() {
            line.push_str(" groups=");
            line.push_str(&span.groups);
            line.push_str(" dispatch=wide");
        }
        self.graphs.clear();
        self.last_end = Some(now);
        self.last_wave = Some(span.wave);
        Some(line)
    }
}

#[cfg(test)]
thread_local! {
    /// The last line [`Serving::finish_world_round`] produced on this thread.
    /// A wave test can assert the seam without reading the process's stdout.
    static LAST_ROUND_LINE: std::cell::RefCell<Option<String>> =
        const { std::cell::RefCell::new(None) };
}

/// Take the last world-round line this thread emitted, if any.
#[cfg(test)]
pub(crate) fn take_last_round_line() -> Option<String> {
    LAST_ROUND_LINE.with(|line| line.borrow_mut().take())
}

/// The host microseconds between two instants, saturating at `u64::MAX`.
pub(crate) fn micros(from: std::time::Instant, to: std::time::Instant) -> u64 {
    u64::try_from(to.saturating_duration_since(from).as_micros()).unwrap_or(u64::MAX)
}

impl Serving {
    /// Start one world round's record. Called at the wave driver's only decode
    /// seam, before the step can move or finish a lane. A route that runs a
    /// speculative round marks itself; every other route is dense.
    pub(crate) fn begin_world_round(&mut self, live: &[Live], step: i64) {
        let Some(trace) = self.round_trace.as_mut() else {
            return;
        };
        trace.begin_at(
            std::time::Instant::now(),
            self.rank,
            self.generation,
            step,
            live.iter().map(|lane| lane.slot),
            RoundArm::Dense,
        );
    }

    /// Close the round and write its line. `ok` is false when the step failed:
    /// the round still cost its device span and the line reports it.
    pub(crate) fn finish_world_round(&mut self, ok: bool) {
        let Some(trace) = self.round_trace.as_mut() else {
            return;
        };
        if let Some(line) = trace.finish_at(std::time::Instant::now(), ok) {
            #[cfg(test)]
            LAST_ROUND_LINE.with(|slot| *slot.borrow_mut() = Some(line.clone()));
            serve_out!("{line}");
        }
    }

    /// Attribute one prefill launch to the gap before the next round.
    pub(crate) fn note_gap_prefill(&mut self, slot: i64, us: u64) {
        if let Some(trace) = self.round_trace.as_mut() {
            trace.note(GapKind::Prefill, slot, us);
        }
    }

    /// Attribute one admission to the gap before the next round.
    pub(crate) fn note_gap_admit(&mut self, slot: i64, us: u64) {
        if let Some(trace) = self.round_trace.as_mut() {
            trace.note(GapKind::Admit, slot, us);
        }
    }

    /// Name the graph this round's commits came from.
    pub(crate) fn note_round_graph(&mut self, graph: &str) {
        if let Some(trace) = self.round_trace.as_mut() {
            trace.note_graph(graph);
        }
    }

    /// Mark this round as the executed wide dispatch, for the line's trailing
    /// `dispatch=wide` token. Called only after every planned group committed.
    pub(crate) fn note_wide_dispatch(&mut self, plan: &mtp::CohortPlan) {
        if let Some(trace) = self.round_trace.as_mut() {
            trace.mark_wide(plan.groups.iter().map(|group| {
                let graph = group
                    .spec
                    .as_ref()
                    .map_or("dense", |p| p.named.name.as_str());
                (graph, group.lanes.len())
            }));
        }
    }

    /// Add one lane's tokens for this round.
    pub(crate) fn note_round_lane(
        &mut self,
        slot: i64,
        offered: usize,
        accepted: usize,
        emitted: usize,
    ) {
        if let Some(trace) = self.round_trace.as_mut() {
            trace.note_lane(slot, offered, accepted, emitted);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    fn span_of(line: &str, key: &str) -> u64 {
        let at = line
            .split_whitespace()
            .position(|field| field == key)
            .expect("the key names a field");
        line.split_whitespace()
            .nth(at + 1)
            .and_then(|value| value.parse().ok())
            .expect("the field is a number")
    }

    /// The two factors and the gap split on one line, from fixed clocks so the
    /// arithmetic is exact: 8.8 ms round + 5.8 ms gap is 14.6 ms per round, of
    /// which 1.2 ms was a prefill, 0.3 ms an admission and 4.3 ms idle.
    #[test]
    fn a_round_line_reports_the_two_factors_and_the_gap_content() {
        let mut trace = WorldRoundTrace::default();
        let base = Instant::now();
        trace.note(GapKind::Prefill, 1, 1200);
        trace.note(GapKind::Prefill, 1, 0);
        trace.note(GapKind::Admit, 1, 300);
        trace.begin_at(base, 0, 7, 3, [0, 1], RoundArm::Spec);
        trace.note_graph("packed-speculative2x8-tokens9");
        trace.note_lane(0, 7, 3, 3);
        trace.note_lane(1, 7, 2, 2);
        trace.note_lane(1, 0, 0, 0);
        let line = trace
            .finish_at(base + Duration::from_micros(8_800), true)
            .expect("a begun round has a line");
        assert!(line.starts_with("[ round ] rank 0 wave 7 step 3 lanes 2 arm spec "));
        assert!(line.contains("graph packed-speculative2x8-tokens9"));
        assert_eq!(span_of(&line, "us"), 8_800);
        assert_eq!(span_of(&line, "gap_us"), 0);
        assert!(line.contains("gap_cold=1"));
        assert!(line.contains("lane 0 7/3/3"));
        assert!(line.contains("lane 1 7/2/2"));

        let next = base + Duration::from_micros(14_600);
        trace.note(GapKind::Prefill, 1, 1200);
        trace.note(GapKind::Admit, 1, 300);
        trace.begin_at(next, 0, 7, 4, [0, 1], RoundArm::Spec);
        trace.note_lane(0, 1, 1, 1);
        trace.note_lane(1, 1, 0, 0);
        let line = trace
            .finish_at(next + Duration::from_micros(8_800), true)
            .expect("the second round has a line");
        assert_eq!(span_of(&line, "gap_us"), 5_800);
        assert_eq!(span_of(&line, "prefill_us"), 1_200);
        assert_eq!(span_of(&line, "admit_us"), 300);
        assert_eq!(span_of(&line, "idle_us"), 4_300);
        assert!(line.contains("events prefill:1x1,admit:1"));
        assert!(line.contains("gap_cold=0"));
    }

    /// A wave change has no predecessor: the first round is cold and the
    /// previous wave's events are never charged to it.
    #[test]
    fn a_new_wave_starts_with_a_cold_gap() {
        let mut trace = WorldRoundTrace::default();
        let base = Instant::now();
        trace.begin_at(base, 0, 1, 1, [0], RoundArm::Dense);
        trace.finish_at(base + Duration::from_millis(1), true);
        trace.note(GapKind::Prefill, 0, 900);
        trace.begin_at(
            base + Duration::from_millis(10),
            0,
            2,
            1,
            [0],
            RoundArm::Dense,
        );
        let line = trace
            .finish_at(base + Duration::from_millis(12), true)
            .expect("the new wave's first round has a line");
        assert_eq!(span_of(&line, "gap_us"), 0);
        assert!(line.contains("gap_cold=1"));
        assert_eq!(span_of(&line, "prefill_us"), 0);
        assert!(line.contains("events -"));
    }

    /// Group multiplicity survives the trace; failed rounds and fallbacks
    /// cannot supply partition prices.
    #[test]
    fn only_a_successful_wide_round_names_the_dispatch() {
        let mut trace = WorldRoundTrace::default();
        let base = Instant::now();
        trace.begin_at(base, 0, 7, 3, [0, 1], RoundArm::Dense);
        trace.mark_wide([("speculative2x1", 1); 2].into_iter());
        trace.note_lane(0, 4, 2, 2);
        trace.note_lane(1, 1, 1, 1);
        let line = trace
            .finish_at(base + Duration::from_micros(8_800), true)
            .expect("a begun round has a line");
        assert!(line.ends_with(" dispatch=wide"), "{line}");
        assert!(
            line.contains(" groups=speculative2x1:1,speculative2x1:1 "),
            "{line}"
        );
        assert!(line.starts_with("[ round ] rank 0 wave 7 step 3 lanes 2 arm dense "));

        trace.begin_at(base, 0, 7, 4, [0], RoundArm::Dense);
        trace.mark_wide([("dense", 1)].into_iter());
        let failed = trace
            .finish_at(base + Duration::from_micros(1_000), false)
            .expect("the failed round has a line");
        assert!(!failed.contains("dispatch=wide"), "{failed}");

        trace.begin_at(base, 0, 7, 5, [0], RoundArm::Dense);
        let fallback = trace
            .finish_at(base + Duration::from_micros(1_000), true)
            .expect("the fallback round has a line");
        assert!(!fallback.contains("dispatch=wide"), "{fallback}");
    }

    /// Without the switch the seam is inert: no traced state is allocated and
    /// the constructors keep the field absent.
    #[test]
    fn the_trace_is_absent_without_the_switch() {
        assert!(WorldRoundTrace::from_env().is_none());
    }
}
