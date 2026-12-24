//! The per-world-round decode trace (`EMBER_TRACE_ROUND=1`, or
//! `EMBER_TRACE_BATCH=1` which also enables its older lines).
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
//! [ round ] rank 0 wave 7 step 3 lanes 2 arm dense graph decode2 \
//!   us 18800 gap_us 700 gap_cold=0 prefill_us 0 admit_us 0 idle_us 700 \
//!   events - ok=1 launches 1 launch_rows 2 pad_rows 0 drains 1 drained_rows 2 progress_rows 2 \
//!   launch seq=41 graph=decode2 rows=2 pad=0 drain seq=40 graph=decode2 rows=2 pad=0 progress=2
//! ```
//!
//! * `us` is this round's own span, from the step's entry to the return of
//!   `decode_step`; it includes the wait for the previous launch and the host
//!   staging of the next, so it is **not** the CUDA graph's elapsed time.
//!   `gap_us` is the previous round's end to this round's entry (host boundary
//!   work plus any idle). The interval between two consecutive round entries
//!   is therefore the previous line's `us` plus this line's `gap_us`; on a
//!   steady arm that is the same as this line's `us + gap_us`. Neither field
//!   substitutes for a CUDA-event/nsys span.
//! * `gap_cold=1` marks a wave's first round (or the first line after a
//!   wave change): it has no predecessor in the same wave, so its gap belongs
//!   to whatever ran before the wave and is not charged to decode.
//! * `prefill_us` and `admit_us` are the host-observed spans of a prefill
//!   launch and an admission recorded between the two rounds; `idle_us` is
//!   the rest of the gap (host boundary/plan work, or device idle). `events`
//!   names which lane each recorded event belonged to.
//! * `lane <slot> <offered>/<accepted>/<emitted> restored=<n> prefilled=<n>`
//!   is the full (`EMBER_TRACE_BATCH`) trace's per-lane token accounting; light
//!   mode omits these rows. Dense lanes offer and accept one token per step; a
//!   speculative lane's row is its own `CommitOutcome`. `restored` is the
//!   prefix the lane restored instead of prefilling (`resume.prefix_len`) and
//!   `prefilled` is the tokens its own prefill fed: the covariate a
//!   `--reply-continue` round needs, because the two admission paths differ
//!   only in that span (docs/1049-reply-continue.md §6.1).
//! * `conf <slot> <c1>,...,<cD>` is that lane's marginal
//!   `proposal_confidence` per draft position, read from the frame its
//!   completion used: all `D` declared drafts, including positions past the
//!   offered prefix, at 3 decimals. It is full-mode only and absent when the
//!   graph has no device-prefix confidence frame (host-allocated, width-one,
//!   dense). `tools/depth-by-confidence/replay.py` reads it.
//! * `launches`/`drains` count the dense decode launches submitted and
//!   drained in this round; a speculative group is not one of these and stays
//!   in the older `groups=` cover. `launch_rows`/`pad_rows` and
//!   `drained_rows`/`progress_rows` sum their real rows, dead/padded rows and
//!   progressing rows. The repeated `launch seq=<n> graph=<g> rows=<n>
//!   pad=<n>` and `drain seq=<n> graph=<g> rows=<n> pad=<n> progress=<n>`
//!   records keep every dispatch (a round can submit several). `progress` is
//!   the rows that committed at least one token; a launch with no drain record
//!   was fenced before it could commit. `graph` (the older field) still names
//!   the drained launches with duplicates removed, so it is not a launch
//!   count.
//! * `cover=<reason>` marks a round that ran the unpriced sidecar-preserving
//!   cover (every speculative lane at `speculative{B}x1`) instead of a priced
//!   wide round: `no_sidecar`, `graph_pin` (a grammar or suppressed-retry
//!   lane), `over_mask` (more lanes than the cohort mask), `lone`,
//!   `below_floor` (under the wide-planning floor), `dense_group` (a planned
//!   dense group on a package with no dense graph) or `unplanned` (a boundary
//!   that carried no wide plan: a join/retire fallback, pool exhaustion, a
//!   degraded agreement).
//!
//! The line is a trace, not a policy input: with both switches unset the
//! `Serving` field is `None` and every seam below is one `if let` over it.
//! `EMBER_TRACE_ROUND` alone enables this line and nothing else; the heavier
//! `[ batch ]`/`[ step ]` lines still require `EMBER_TRACE_BATCH`.

use super::*;
use crate::mtp_serve::MAX_SPECULATIVE_DRAFTS;

/// The decode arm this round actually ran.
///
/// `Spec` covers both speculative shapes: the packed round
/// (`packed-speculative{B}x{W}`) and the reference's width-one round
/// (`speculative{B}x1`). The graph names the shape; the per-lane rows carry the
/// tokens the round emitted. [`WorldRoundTrace::mark_spec`] is called by the
/// routes that run a speculative round (`decode_spec_wave`'s entry among them,
/// and the step that commits a queued round); `Dense` is the default.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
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

const INLINE_CONFIDENCE_DEPTHS: usize = 7;

#[derive(Clone, Debug)]
enum InlineConfidence {
    Inline {
        len: u8,
        buf: [f32; INLINE_CONFIDENCE_DEPTHS],
    },
    Heap(Vec<f32>),
}

impl Default for InlineConfidence {
    fn default() -> Self {
        Self::Inline {
            len: 0,
            buf: [0.0; INLINE_CONFIDENCE_DEPTHS],
        }
    }
}

impl InlineConfidence {
    fn set_from_slice(&mut self, values: &[f32]) {
        if values.len() <= INLINE_CONFIDENCE_DEPTHS {
            match self {
                Self::Inline { len, buf } => {
                    buf[..values.len()].copy_from_slice(values);
                    *len = values.len() as u8;
                }
                Self::Heap(_) => {
                    let mut buf = [0.0; INLINE_CONFIDENCE_DEPTHS];
                    buf[..values.len()].copy_from_slice(values);
                    *self = Self::Inline {
                        len: values.len() as u8,
                        buf,
                    };
                }
            }
        } else {
            match self {
                Self::Heap(vec) => {
                    vec.clear();
                    vec.extend_from_slice(values);
                }
                Self::Inline { .. } => *self = Self::Heap(values.to_vec()),
            }
        }
    }

    fn as_slice(&self) -> &[f32] {
        match self {
            Self::Inline { len, buf } => &buf[..usize::from(*len)],
            Self::Heap(vec) => vec.as_slice(),
        }
    }

    fn is_empty(&self) -> bool {
        self.as_slice().is_empty()
    }
}

/// One lane's tokens in a round. A lane can be committed twice in one step
/// (a drained round and a dense step in the same iteration); the counts add,
/// while a later confidence row replaces the earlier one.
#[derive(Clone, Debug, Default)]
struct LaneRound {
    slot: i64,
    offered: usize,
    accepted: usize,
    emitted: usize,
    /// The prefix the lane restored instead of prefilling (`resume.prefix_len`),
    /// and the tokens its own prefill fed (`ids.len() - restored`). Constant for
    /// the turn; the first row of a lane fixes them.
    restored: usize,
    prefilled: usize,
    /// The marginal `proposal_confidence` per draft position, from the frame
    /// the reported completion used; empty when the lane has no frame.
    confidence: InlineConfidence,
}

/// A dense decode launch, recorded by its submission sequence. The drain that
/// commits it can run in the next round; this is the metadata the line and the
/// drain's `progress` record need after the launch call returned.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DenseLaunchTrace {
    pub(crate) graph: String,
    pub(crate) rows: usize,
    pub(crate) pad: usize,
}

/// One dense launch submitted in the round.
#[derive(Clone, Debug)]
struct LaunchRound {
    sequence: i64,
    graph: String,
    rows: usize,
    pad: usize,
}

/// One dense launch drained (waited for, read and committed) in the round.
#[derive(Clone, Debug)]
struct DrainRound {
    sequence: i64,
    graph: String,
    rows: usize,
    pad: usize,
    progress: usize,
}

/// Host spans for a single speculative lane, not CUDA-event times. The
/// stage and planner can belong to an earlier device window when queued.
#[derive(Debug)]
pub(super) struct C1Phases {
    pub(super) plan_us: u64,
    pub(super) stage_us: u64,
    pub(super) read_us: u64,
    pub(super) commit_us: u64,
    pub(super) successor_queued: bool,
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
    pricing: Option<mtp::PricingTrace>,
    gap_us: Option<u64>,
    prefill_us: u64,
    admit_us: u64,
    events: String,
    boundary_plan_us: u64,
    publish_us: u64,
    sink_us: Option<u64>,
    c1: Option<C1Phases>,
    /// Why this one-lane round did not launch a successor behind it. `None`
    /// until the step decides; `Some("none")` when it did.
    queue_reason: Option<&'static str>,
    /// Why this round ran the unpriced sidecar-preserving cover instead of a
    /// priced wide round (`Serving::cover_reason`). `None` for every other
    /// round; the first reason a step records wins.
    cover: Option<&'static str>,
}

/// The per-round trace state. Only present when a round switch is set.
#[derive(Debug, Default)]
pub(crate) struct WorldRoundTrace {
    span: Option<RoundSpan>,
    /// The previous round's end, for this round's gap.
    last_end: Option<std::time::Instant>,
    /// Wall in the boundary's step-plan submission (full C1 trace only).
    boundary_plan_us: u64,
    /// The previous round's wave; a change makes the next gap cold.
    last_wave: Option<u64>,
    /// Events recorded since the previous round ended.
    events: Vec<GapEvent>,
    graphs: Vec<String>,
    lanes: Vec<LaneRound>,
    /// Dense launches submitted in this round.
    launches: Vec<LaunchRound>,
    /// Dense launches drained in this round.
    drains: Vec<DrainRound>,
    /// Rows committed by dense drains since the round began. A drain takes a
    /// difference around its commit, so each launch gets its own count even
    /// when one round drains several groups.
    progress: usize,
    /// True when only `EMBER_TRACE_ROUND` is set: keep the launch/drain and
    /// progress census, but skip the per-lane rows the heavier batch trace
    /// formats. Progress rows are then the row count.
    light: bool,
}

impl WorldRoundTrace {
    /// The switch. `EMBER_TRACE_ROUND` is the light mode (this line only);
    /// `EMBER_TRACE_BATCH` also enables the older batch lines and implies this
    /// one. Resolved at boot like every other serving trace, so no seam pays a
    /// lookup per round.
    pub(crate) fn from_env() -> Option<Self> {
        Self::from_flags(
            std::env::var_os("EMBER_TRACE_ROUND").is_some(),
            std::env::var_os("EMBER_TRACE_BATCH").is_some(),
        )
    }

    fn from_flags(round: bool, batch: bool) -> Option<Self> {
        if round || batch {
            Some(Self {
                light: round && !batch,
                ..Self::default()
            })
        } else {
            None
        }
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
        self.boundary_plan_us = 0;
        self.graphs.clear();
        self.lanes.clear();
        self.launches.clear();
        self.drains.clear();
        self.progress = 0;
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

    /// Add one lane's tokens, its admission span and (when the round read
    /// one) its confidence row to this round. `confidence` is the frame's full
    /// per-draft row, not trimmed to `offered`: the replay needs the positions
    /// past the offer.
    #[allow(clippy::too_many_arguments)]
    fn note_lane(
        &mut self,
        slot: i64,
        offered: usize,
        accepted: usize,
        emitted: usize,
        restored: usize,
        prefilled: usize,
        confidence: Option<&[f32]>,
    ) {
        if self.span.is_none() {
            return;
        }
        if emitted > 0 {
            // A row that committed no token is not a progressing row. The
            // dense drain takes `progress_rows` differences around its commit,
            // so this counter also attributes each row to its own launch.
            self.progress = self.progress.saturating_add(1);
        }
        if self.light {
            // The light line has no per-lane rows; their accumulation is the
            // expensive part of the full trace and `progress` already carries
            // the row count.
            return;
        }
        let lane = if let Some(index) = self.lanes.iter().position(|lane| lane.slot == slot) {
            &mut self.lanes[index]
        } else {
            self.lanes.push(LaneRound {
                slot,
                ..LaneRound::default()
            });
            self.lanes.last_mut().expect("the lane row was just pushed")
        };
        lane.offered = lane.offered.saturating_add(offered);
        lane.accepted = lane.accepted.saturating_add(accepted);
        lane.emitted = lane.emitted.saturating_add(emitted);
        // The round's slot list pre-creates the row without the lane's
        // window; the first commit names it. `prefilled` is non-zero for
        // every live lane, so zero is "not named yet".
        if lane.prefilled == 0 {
            lane.restored = restored;
            lane.prefilled = prefilled;
        }
        if let Some(values) = confidence {
            // A lane noted twice in one round commits two frames; the row on
            // the line is the latest round's, not a sum across them.
            let len = values.len().min(MAX_SPECULATIVE_DRAFTS);
            lane.confidence.set_from_slice(&values[..len]);
        }
    }

    /// Record one dense decode launch submitted in this round.
    fn note_launch(&mut self, sequence: i64, graph: &str, rows: usize, pad: usize) {
        if self.span.is_none() {
            return;
        }
        self.launches.push(LaunchRound {
            sequence,
            graph: graph.to_string(),
            rows,
            pad,
        });
    }

    /// Record one dense launch whose drain committed in this round.
    fn note_drain(&mut self, sequence: i64, launch: &DenseLaunchTrace, progress: usize) {
        if self.span.is_none() {
            return;
        }
        self.drains.push(DrainRound {
            sequence,
            graph: launch.graph.clone(),
            rows: launch.rows,
            pad: launch.pad,
            progress,
        });
    }

    /// Rows committed by dense drains so far in this round. A drain snapshots
    /// this before its commit and subtracts after, so a round that drains more
    /// than one launch attributes the rows to the right one.
    pub(crate) fn progress_rows(&self) -> usize {
        self.progress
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
        self.launches.clear();
        self.drains.clear();
        self.progress = 0;
        let mut lanes = 0usize;
        for slot in slots {
            lanes += 1;
            if !self.light {
                self.lanes.push(LaneRound {
                    slot,
                    ..LaneRound::default()
                });
            }
        }
        self.span = Some(RoundSpan {
            rank,
            wave,
            step,
            began: now,
            lanes,
            arm,
            groups: String::new(),
            pricing: None,
            gap_us,
            prefill_us,
            admit_us,
            events,
            boundary_plan_us: std::mem::take(&mut self.boundary_plan_us),
            publish_us: 0,
            sink_us: None,
            c1: None,
            queue_reason: None,
            cover: None,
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
        use std::fmt::Write;
        if !self.light {
            self.lanes.sort_by_key(|lane| lane.slot);
            for lane in &self.lanes {
                write!(
                    line,
                    " lane {} {}/{}/{} restored={} prefilled={}",
                    lane.slot,
                    lane.offered,
                    lane.accepted,
                    lane.emitted,
                    lane.restored,
                    lane.prefilled
                )
                .expect("write to String");
            }
            // Every `lane` row stays contiguous: tools parse that run as one
            // group, so the confidence rows follow all of them.
            for lane in &self.lanes {
                if lane.confidence.is_empty() {
                    continue;
                }
                write!(line, " conf {}", lane.slot).expect("write to String");
                for (index, value) in lane.confidence.as_slice().iter().enumerate() {
                    if index == 0 {
                        write!(line, " {value:.3}").expect("write to String");
                    } else {
                        write!(line, ",{value:.3}").expect("write to String");
                    }
                }
            }
        }
        write!(
            line,
            " launches {} launch_rows {} pad_rows {} drains {} drained_rows {} progress_rows {}",
            self.launches.len(),
            self.launches
                .iter()
                .map(|launch| launch.rows)
                .sum::<usize>(),
            self.launches.iter().map(|launch| launch.pad).sum::<usize>(),
            self.drains.len(),
            self.drains.iter().map(|drain| drain.rows).sum::<usize>(),
            self.drains
                .iter()
                .map(|drain| drain.progress)
                .sum::<usize>(),
        )
        .expect("write to String");
        for launch in &self.launches {
            write!(
                line,
                " launch seq={} graph={} rows={} pad={}",
                launch.sequence, launch.graph, launch.rows, launch.pad
            )
            .expect("write to String");
        }
        for drain in &self.drains {
            write!(
                line,
                " drain seq={} graph={} rows={} pad={} progress={}",
                drain.sequence, drain.graph, drain.rows, drain.pad, drain.progress
            )
            .expect("write to String");
        }
        if let Some(reason) = span.cover {
            write!(line, " cover={reason}").expect("write to String");
        }
        if let Some(p) = span.c1.as_ref() {
            write!(
                line,
                " boundary_plan_us={} spec_plan_us={} stage_us={} read_us={} \
                commit_us={} publish_us={} successor_queued={}",
                span.boundary_plan_us,
                p.plan_us,
                p.stage_us,
                p.read_us,
                p.commit_us,
                span.publish_us,
                u8::from(p.successor_queued)
            )
            .expect("write to String");
            if let Some(us) = span.sink_us {
                write!(line, " sink_us={us}").expect("write to String");
            }
        }
        if let Some(reason) = span.queue_reason {
            if span.c1.is_none() && span.lanes == 1 {
                line.push_str(" successor_queued=0");
            }
            write!(line, " queue_reason={reason}").expect("write to String");
        } else if span.arm == RoundArm::Dense && span.lanes == 1 {
            // A lone dense round has no successor to launch. It still enters
            // the card's per-round C1 census, so its zero is explicit rather
            // than an unattributed hole.
            line.push_str(" successor_queued=0 queue_reason=dense_lane");
        }
        let width_one = self
            .graphs
            .iter()
            .any(|name| ember_core::mtp::SpecGraph::from_name(name).is_some_and(|g| g.width == 1));
        write!(line, " width_one_round={}", u8::from(width_one)).expect("write to String");
        if let Some(p) = span.pricing {
            let [neutral, small, medium, large, high] = p.factor_bins;
            write!(
                line,
                " pricing_changed={} surplus_bins={neutral},{small},{medium},{large},{high} calibration_cap_hits={} calibration_factor_reads={}",
                u8::from(p.changed), p.calibration.hits, p.calibration.reads
            )
            .expect("write to String");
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

/// A lane's whole confidence row from the frame's rows, by submitted row:
/// positions past the offer are what the calibration replay scores.
#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn frame_confidence_row(
    rows: Option<&Vec<Vec<f32>>>,
    row: Option<usize>,
) -> Option<&[f32]> {
    rows?.get(row?).map(Vec::as_slice)
}

/// Zero-alloc [`frame_confidence_row`] counterpart over a flat
/// [`crate::session::FeedbackMatrix`].
pub(crate) fn frame_confidence_matrix_row(
    matrix: Option<&crate::session::FeedbackMatrix>,
    row: Option<usize>,
) -> Option<&[f32]> {
    matrix?.row(row?)
}

impl Serving {
    /// Extra clocks only on the leader's full C1 trace.
    pub(super) fn c1_trace_clock(&self, lanes: usize) -> Option<std::time::Instant> {
        (lanes == 1 && self.rank == 0 && self.round_trace.as_ref().is_some_and(|t| !t.light))
            .then(std::time::Instant::now)
    }

    pub(super) fn note_boundary_plan(&mut self, start: Option<std::time::Instant>) {
        if let (Some(start), Some(t)) = (start, self.round_trace.as_mut()) {
            t.boundary_plan_us = t
                .boundary_plan_us
                .saturating_add(micros(start, std::time::Instant::now()));
        }
    }

    pub(super) fn spec_publish_clock(&self) -> Option<std::time::Instant> {
        let lanes = self.round_trace.as_ref()?.span.as_ref()?.lanes;
        self.c1_trace_clock(lanes)
    }

    pub(super) fn note_spec_publish(&mut self, start: Option<std::time::Instant>) {
        if let (Some(start), Some(span)) = (
            start,
            self.round_trace.as_mut().and_then(|t| t.span.as_mut()),
        ) {
            span.publish_us += micros(start, std::time::Instant::now());
            if host_trace::armed() {
                span.sink_us = Some(host_trace::publication_totals().1);
            }
        }
    }

    pub(super) fn note_c1_phases(&mut self, phases: C1Phases) {
        if let Some(span) = self.round_trace.as_mut().and_then(|t| t.span.as_mut()) {
            if span.rank == 0 && span.lanes == 1 {
                span.c1 = Some(phases);
            }
        }
    }

    /// Name why this one-lane round did not launch its successor behind it.
    ///
    /// The token is stable and whitespace-free; `"none"` means a successor was
    /// launched before this round settled. Recorded on rank 0 only, with the
    /// same gate as [`Self::note_c1_phases`], so a receipt counts one decision
    /// per world round rather than one per rank.
    pub(super) fn note_round_prepared(&mut self, queued: bool, reason: Option<QueueRefusal>) {
        if self.round_lanes == 1 && self.round_spec {
            self.round_prepared = Some((queued, reason));
        }
    }

    /// The open round's split, for the census and `/metrics`. `None` when the
    /// step failed or the round held no lane (an empty wave step), so neither
    /// numerator claims a round it did not decode.
    fn round_split(&self, ok: bool) -> Option<RoundSplit> {
        if !ok || self.round_lanes == 0 {
            return None;
        }
        let more_lanes = self.round_lanes > 1;
        if !self.round_spec {
            return Some(RoundSplit {
                more_lanes,
                queued: false,
                reason: Some(QueueRefusal::DenseLane),
            });
        }
        let fallback = if more_lanes {
            QueueRefusal::NotSingle
        } else {
            QueueRefusal::GroupedSerial
        };
        let (queued, reason) = self.round_prepared.unwrap_or((false, None));
        Some(RoundSplit {
            more_lanes,
            queued,
            reason: (!queued).then(|| reason.unwrap_or(fallback)),
        })
    }

    pub(super) fn note_queue_reason(&mut self, reason: &'static str) {
        if let Some(span) = self.round_trace.as_mut().and_then(|t| t.span.as_mut()) {
            if span.rank == 0 && span.lanes == 1 {
                span.queue_reason = Some(reason);
            }
        }
    }

    /// Name why this round runs the unpriced cover (`cover=<reason>`). The
    /// first reason a step records wins: the dense-step entry names the wave's
    /// reason before the cover's own cohort executor would.
    pub(crate) fn note_cover_reason(&mut self, reason: &'static str) {
        if let Some(span) = self.round_trace.as_mut().and_then(|t| t.span.as_mut()) {
            span.cover.get_or_insert(reason);
        }
    }

    /// Start one world round's record. Called at the wave driver's only decode
    /// seam, before the step can move or finish a lane. A route that runs a
    /// speculative round marks itself; every other route is dense.
    pub(crate) fn begin_world_round(&mut self, live: &[Live], step: i64) {
        // The split inputs are always recorded: `/metrics` counts every round
        // even when the trace and the census line are both off.
        self.round_lanes = live.len();
        self.round_spec = live.iter().any(|lane| lane.mtp.is_some());
        self.round_prepared = None;
        // The journal's round context is opened here too: every live decode
        // path (wave, continuous, wide groups) enters through this seam, and a
        // failed step still seals its rows rather than dropping them.
        if self.round_journal.enabled() {
            let active = active_lanes(&self.metrics);
            self.round_journal.begin_round(live.len(), active);
        }
        // The always-on summary sees every world round even when the trace and
        // the optional census line are both off.
        self.begin_planner_summary_round(live.len());
        if self.round_trace.is_none() && self.census.is_none() {
            return;
        }
        // The census owns its own round boundary; it runs whether or not the
        // heavier trace is enabled.
        self.begin_census_round();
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

    /// Open one DP-EP wave decode round's record. The DP-EP driver runs its
    /// own lockstep loop instead of [`Self::decode_step_and_fence`], so it
    /// names the round here: the live-lane count keys the device-time rows and
    /// the always-on planner summary, and a speculative step marks itself.
    ///
    /// The fleet-agreed graph may be wider than this rank's lanes (the wave
    /// elects one shape for every owner), so the key is this rank's live count,
    /// not the signed `B` of the graph it pads into.
    pub(crate) fn begin_dp_ep_decode_round(&mut self, lanes: usize, spec: bool) {
        self.round_lanes = lanes;
        self.round_spec = spec;
        self.round_prepared = None;
        if lanes > 0 && self.round_journal_recording() {
            let active = active_lanes(&self.metrics);
            self.round_journal.begin_round(lanes, active);
        }
        self.begin_planner_summary_round(lanes);
    }

    /// Close the DP-EP decode round opened by
    /// [`Self::begin_dp_ep_decode_round`]. A failed step discards the summary
    /// round; a spec commit failure also drops its pending device window
    /// rather than charging it.
    pub(crate) fn finish_dp_ep_decode_round(&mut self, ok: bool) {
        self.finish_planner_summary_round(ok);
        if self.round_journal.enabled() {
            self.round_journal.end_round(std::time::Instant::now());
        }
        self.round_lanes = 0;
        self.round_spec = false;
    }

    /// Close the round and write its line. `ok` is false when the step failed:
    /// the round still cost its device span and the line reports it.
    pub(crate) fn finish_world_round(&mut self, ok: bool) {
        self.finish_planner_summary_round(ok);
        if self.round_journal.enabled() {
            self.round_journal.end_round(std::time::Instant::now());
        }
        let split = self.round_split(ok);
        // The counters are leader-only, like the census line: every rank
        // executes the same rounds, so a second rank would only repeat them.
        if let Some(split) = split {
            if self.is_leader() {
                record_round_split(&mut self.metrics, split);
            }
        }
        if self.round_trace.is_none() && self.census.is_none() {
            return;
        }
        // One clock read serves both records: the census's minute boundary and
        // the round line's own `us`.
        let now = std::time::Instant::now();
        self.finish_census_round(now, ok, split);
        let Some(trace) = self.round_trace.as_mut() else {
            return;
        };
        if let Some(line) = trace.finish_at(now, ok) {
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
    pub(crate) fn note_round_graph(&mut self, graph: &str, arm: RoundArm) {
        // A speculative graph's rows commit before its timing is priced at
        // the tail. The launch boundary keeps an earlier untimed group's rows
        // from being attached to this graph's window.
        if arm == RoundArm::Spec {
            self.round_journal.note_launch(RoundArm::Spec);
        }
        if let Some(trace) = self.round_trace.as_mut() {
            trace.note_graph(graph);
        }
    }

    /// Mark this round as the executed wide dispatch, for the line's trailing
    /// `dispatch=wide` token. Called only after every planned group committed.
    pub(crate) fn note_wide_dispatch(&mut self, plan: &mtp::CohortPlan) {
        if let Some(trace) = self.round_trace.as_mut() {
            if let Some(span) = &mut trace.span {
                span.pricing.clone_from(&plan.pricing_trace);
            }
            trace.mark_wide(plan.groups.iter().map(|group| {
                let graph = group
                    .spec
                    .as_ref()
                    .map_or("dense", |p| p.named.name.as_str());
                (graph, group.lanes.len())
            }));
        }
    }

    /// Add one lane's tokens for this round, with the admission span the row
    /// names, plus the frame's confidence row when the caller read one.
    pub(crate) fn note_round_lane(
        &mut self,
        lane: &crate::serve::Live,
        arm: RoundArm,
        offered: usize,
        accepted: usize,
        emitted: usize,
        confidence: Option<&[f32]>,
    ) {
        if let Some(trace) = self.round_trace.as_mut() {
            let restored = lane.resume.prefix_len;
            trace.note_lane(
                lane.slot,
                offered,
                accepted,
                emitted,
                restored,
                lane.ids.len().saturating_sub(restored),
                confidence,
            );
        }
        self.note_round_journal_lane(lane, arm, offered, accepted, emitted);
    }

    /// Record one dense decode launch submitted in this round. Called at the
    /// successful enqueue, after its sequence is known, so a launch fenced
    /// before the drain still appears as submitted with no progress record.
    pub(crate) fn note_round_launch(
        &mut self,
        sequence: i64,
        graph: &str,
        rows: usize,
        pad: usize,
    ) {
        // Every dense launch opens its row group, timed or not; a graph whose
        // event pair was unreadable must not inherit the previous window.
        self.round_journal.note_launch(RoundArm::Dense);
        if let Some(trace) = self.round_trace.as_mut() {
            trace.note_launch(sequence, graph, rows, pad);
        }
    }

    /// Record one dense launch whose wait and commit ran in this round.
    /// `progress` is the number of its rows that committed at least one token.
    pub(crate) fn note_round_drain(
        &mut self,
        sequence: i64,
        launch: &DenseLaunchTrace,
        progress: usize,
    ) {
        if let Some(trace) = self.round_trace.as_mut() {
            trace.note_drain(sequence, launch, progress);
        }
    }

    /// The rows dense drains have committed so far in this round; a drain
    /// snapshots this around its commit to count its own launch's progress.
    pub(crate) fn round_progress_rows(&self) -> usize {
        self.round_trace
            .as_ref()
            .map_or(0, WorldRoundTrace::progress_rows)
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
        // Lane 0 restored 795 tokens and prefilled 365 (a continued reply);
        // lane 1 is a fresh prompt. The pair is constant for the turn.
        trace.note_lane(0, 7, 3, 3, 795, 365, None);
        trace.note_lane(1, 7, 2, 2, 0, 1200, None);
        trace.note_lane(1, 0, 0, 0, 0, 1200, None);
        let line = trace
            .finish_at(base + Duration::from_micros(8_800), true)
            .expect("a begun round has a line");
        assert!(line.starts_with("[ round ] rank 0 wave 7 step 3 lanes 2 arm spec "));
        assert!(line.contains("graph packed-speculative2x8-tokens9"));
        assert_eq!(span_of(&line, "us"), 8_800);
        assert_eq!(span_of(&line, "gap_us"), 0);
        assert!(line.contains("gap_cold=1"));
        assert!(
            line.contains("lane 0 7/3/3 restored=795 prefilled=365"),
            "{line}"
        );
        assert!(line.contains("lane 1 7/2/2 restored=0 prefilled=1200"));

        let next = base + Duration::from_micros(14_600);
        trace.note(GapKind::Prefill, 1, 1200);
        trace.note(GapKind::Admit, 1, 300);
        trace.begin_at(next, 0, 7, 4, [0, 1], RoundArm::Spec);
        trace.note_lane(0, 1, 1, 1, 795, 365, None);
        trace.note_lane(1, 1, 0, 0, 0, 1200, None);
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
        trace.note_lane(0, 4, 2, 2, 0, 0, None);
        trace.note_lane(1, 1, 1, 1, 0, 0, None);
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

    /// Every submission is counted, including two launches of the same graph,
    /// and a drained launch reports the rows that actually committed.
    #[test]
    fn launch_records_count_calls_and_drains_report_progress() {
        let mut trace = WorldRoundTrace::default();
        let base = Instant::now();
        trace.begin_at(base, 0, 7, 3, [0, 1, 2], RoundArm::Dense);
        trace.note_launch(41, "decode4", 3, 1);
        trace.note_launch(42, "decode4", 3, 1);
        trace.note_launch(43, "decode4", 2, 2);
        // A non-prefetched dense step launches and drains in the same round;
        // both records land on this line. One row emitted no token; it is a
        // live row, not a progressing one.
        trace.note_lane(0, 1, 1, 1, 0, 0, None);
        trace.note_lane(1, 1, 1, 1, 0, 0, None);
        trace.note_lane(2, 0, 0, 0, 0, 0, None);
        let launch = DenseLaunchTrace {
            graph: "decode4".to_string(),
            rows: 3,
            pad: 1,
        };
        let progress = trace.progress_rows();
        trace.note_drain(41, &launch, progress);
        let line = trace
            .finish_at(base + Duration::from_micros(8_800), true)
            .expect("a begun round has a line");
        assert_eq!(span_of(&line, "launches"), 3);
        assert_eq!(span_of(&line, "launch_rows"), 8);
        assert_eq!(span_of(&line, "pad_rows"), 4);
        assert_eq!(span_of(&line, "drains"), 1);
        assert_eq!(span_of(&line, "drained_rows"), 3);
        assert_eq!(span_of(&line, "progress_rows"), 2);
        assert!(
            line.contains(" launch seq=43 graph=decode4 rows=2 pad=2"),
            "{line}"
        );
        assert!(
            line.contains(" drain seq=41 graph=decode4 rows=3 pad=1 progress=2"),
            "{line}"
        );
    }

    /// The light round switch is independent of the batch switch; only the
    /// batch switch keeps the older `[ batch ]`/`[ step ]` lines.
    #[test]
    fn the_round_switch_has_its_own_flag() {
        assert!(WorldRoundTrace::from_flags(false, false).is_none());
        assert!(WorldRoundTrace::from_flags(true, false).unwrap().light);
        assert!(!WorldRoundTrace::from_flags(false, true).unwrap().light);
        assert!(!WorldRoundTrace::from_flags(true, true).unwrap().light);
    }

    /// The light line stays cheap: it skips the per-lane rows and carries the
    /// same progressing-row count in the launch/drain records.
    #[test]
    fn the_light_line_omits_per_lane_rows_but_keeps_progress() {
        let mut trace = WorldRoundTrace::from_flags(true, false).expect("the light switch");
        let base = Instant::now();
        trace.begin_at(base, 0, 7, 3, [0, 1], RoundArm::Dense);
        trace.note_launch(9, "decode2", 2, 0);
        trace.note_lane(0, 1, 1, 1, 0, 0, None);
        trace.note_lane(1, 1, 1, 1, 0, 0, None);
        let launch = DenseLaunchTrace {
            graph: "decode2".to_string(),
            rows: 2,
            pad: 0,
        };
        let progress = trace.progress_rows();
        trace.note_drain(9, &launch, progress);
        let line = trace
            .finish_at(base + Duration::from_micros(18_800), true)
            .expect("a begun round has a line");
        assert!(!line.contains(" lane "), "{line}");
        assert_eq!(span_of(&line, "lanes"), 2);
        assert_eq!(span_of(&line, "progress_rows"), 2);
        assert!(
            line.contains(" drain seq=9 graph=decode2 rows=2 pad=0 progress=2"),
            "{line}"
        );
    }

    /// The confidence row follows every lane row, so a parser can take the
    /// `lane` run as one group; only the lanes whose frame was read carry one.
    #[test]
    fn a_confidence_row_follows_the_lane_rows() {
        let mut trace = WorldRoundTrace::default();
        let base = Instant::now();
        trace.begin_at(base, 0, 7, 3, [0, 1], RoundArm::Spec);
        trace.note_lane(0, 7, 3, 4, 0, 1200, Some(&[0.981, 0.5]));
        trace.note_lane(1, 7, 2, 2, 0, 1200, None);
        let line = trace
            .finish_at(base + Duration::from_micros(8_800), true)
            .expect("a begun round has a line");
        assert!(
            line.contains(" lane 0 7/3/4 restored=0 prefilled=1200 lane 1 "),
            "{line}"
        );
        assert!(
            line.contains("lane 1 7/2/2 restored=0 prefilled=1200 conf 0 0.981,0.500 launches "),
            "{line}"
        );
        assert!(!line.contains(" conf 1 "), "{line}");
    }

    /// A lane noted twice sums its counts but keeps the later confidence row:
    /// the line reports one frame, not a merge, and `None` leaves it alone.
    #[test]
    fn a_repeated_lane_replaces_its_confidence_row() {
        let mut trace = WorldRoundTrace::default();
        let base = Instant::now();
        trace.begin_at(base, 0, 7, 3, [0], RoundArm::Spec);
        trace.note_lane(0, 7, 3, 3, 0, 1200, Some(&[0.9, 0.4]));
        trace.note_lane(0, 1, 1, 1, 0, 1200, Some(&[0.7, 0.2]));
        trace.note_lane(0, 0, 0, 0, 0, 1200, None);
        let line = trace
            .finish_at(base + Duration::from_micros(8_800), true)
            .expect("a begun round has a line");
        assert!(
            line.contains(" lane 0 8/4/4 restored=0 prefilled=1200 conf 0 0.700,0.200 "),
            "{line}"
        );
    }

    /// The light switch keeps the confidence row out of the line even when a
    /// caller read one: its per-lane storage is skipped.
    #[test]
    fn the_light_line_omits_the_confidence_row() {
        let mut trace = WorldRoundTrace::from_flags(true, false).expect("the light switch");
        let base = Instant::now();
        trace.begin_at(base, 0, 7, 3, [0], RoundArm::Spec);
        trace.note_lane(0, 7, 3, 3, 0, 1200, Some(&[0.981, 0.5]));
        let line = trace
            .finish_at(base + Duration::from_micros(8_800), true)
            .expect("a begun round has a line");
        assert!(!line.contains(" conf "), "{line}");
    }

    /// Without the switch the seam is inert: no traced state is allocated and
    /// the constructors keep the field absent.
    #[test]
    fn the_trace_is_absent_without_the_switch() {
        assert!(WorldRoundTrace::from_env().is_none());
    }
}
