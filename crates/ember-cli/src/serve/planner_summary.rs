//! The always-on planner traffic summary (`ember_planner_*` on `/metrics`).
//!
//! This is the cheap half of the planner evidence: a leader-only counter set
//! that answers what real fleet traffic asked the decoder to run. The opt-in
//! `EMBER_MTP_PLANNER_LEDGER` records replayable decisions; this module keeps
//! the aggregate that a boot can afford to leave on, so a fleet session without
//! a capture still says:
//!
//! * the **live-lane distribution** (successful world rounds by the live-lane
//!   count at round start);
//! * the **shape mix** at each count (one dense key, or the executed signed
//!   graph's `B`/`W`/`P`, suffixed `v`/`p` for a split verifier/proposal
//!   because those can sign the same extents as a fused graph);
//! * committed **tokens per launch** and per **signed packed row**;
//! * the share of **probe rounds** and of rounds whose executed plan was
//!   priced in the previous round's **device window**.
//!
//! # Accounting
//!
//! The transaction is the world round: `begin` opens it, the existing launch
//! seams note committed launches, and `finish(true)` folds the round into its
//! live-lane row. A failed round contributes nothing — not its launches, not
//! its tokens, and not a probe or device-window count. A launch that committed
//! zero rows is not a shape observation and is not noted. There is no
//! per-minute reset and no inference from a missing observation: the counters
//! are cumulative since boot, and a series appears only after the first
//! observed round/launch for that lane count. Failed rounds are excluded from
//! every denominator below; a missing series is not zero traffic.
//!
//! * `lanes` is the live-lane count at [`Serving::begin_world_round`], before
//!   the round can settle or retire a lane. It is the round's population key,
//!   not the submitted row count of any one launch.
//! * A speculative shape is the executed graph's **signed** `B`/`W`/`P`: a
//!   padded `B8` launch of seven lanes is still `b8w8p…`. The dense key has no
//!   signed graph and no packed rows.
//! * `tokens` is the sum of the committed lanes' `round_tokens` for those
//!   launches, never a request's text length. `tokens/launch` divides by the
//!   committed speculative launches; `tokens/packed row` divides by the sum of
//!   the signed `P` budgets over those launches. Padded rows are counted in
//!   the denominator, because that is what the device graph allocated.
//! * A **probe round** is a successful round in which at least one committed
//!   speculative launch was selected as an exploration/probe shape: an
//!   unmeasured candidate at the frozen decision instant, the one-lane width
//!   controller's start/calibration/recensor mode, or the one-lane switch
//!   rule's probe target. Admission-arm calibration probes are a different
//!   decision and are not counted here.
//! * A **device-window round** is a successful round whose executed plan was
//!   decided while the previous round was on the device: the re-used prepared
//!   step plan (`spec_prepared_step_used`), or a wide partition priced by the
//!   `prepare_wide_successor` projection. A projection that was priced but
//!   never executed is not a round and is not counted.
//!
//! # Rank and cost
//!
//! Only rank 0 carries the summary. Every rank executes the same world rounds,
//! so summing four ranks would multiply every numerator and denominator; a
//! follower has `None` and emits no `ember_planner_*` series (not zeros). A
//! rank-local single-request `run_mtp` boot is also rank 0 and feeds the same
//! transaction one round at a time. On a DP-EP boot the wave elects one signed
//! graph for every owner but each rank submits its own lanes, so the leader's
//! row is keyed by its own live-lane count and its token totals are the
//! leader's committed share; the graph may be wider than that count (padded),
//! which `tokens/packed row` prices as the leader's utilisation of the rows it
//! allocated.
//!
//! The hot path is two `Cell`-sized flags per round, one bounded `Vec` scan per
//! launch, and no per-round allocation once the lane row's shape keys exist;
//! rendering happens when `/metrics` is published (which the default server
//! does at every wave end, not only on a scrape). Lane rows live in a lazily
//! grown vector, so widths above the 64-bit compact-mask bound keep their own
//! row; a row's shape list is bounded by the signed package catalogue (plus the
//! one dense key), because only executed catalogue shapes reach
//! [`PlannerSummary::note_spec`]. No request text, token ids, logits or
//! per-round records are kept or written.

use super::*;

// `Shape`, `ShapeKey` and `write_shape_metric` are shared with
// `device_perf`: the round-time and launch-count families must label a launch
// identically, and one definition keeps them from drifting.

/// One shape's accumulated launches and yield in a lane row.
#[derive(Clone, Copy, Debug, Default)]
struct ShapeTally {
    launches: u64,
    tokens: u64,
    packed_rows: u64,
}

/// One live-lane count's cumulative counters.
#[derive(Debug, Default)]
struct LaneTally {
    /// Successful world rounds that began at this live-lane count.
    rounds: u64,
    /// Of those, rounds with at least one committed probe launch.
    probe_rounds: u64,
    /// Of those, rounds whose executed plan was priced in the device window.
    device_window_rounds: u64,
    spec_launches: u64,
    spec_tokens: u64,
    /// Signed `P` summed over committed speculative launches.
    packed_rows: u64,
    dense_launches: u64,
    dense_tokens: u64,
    /// Sorted by [`Shape`] so rendering and JSON are deterministic. A shape is
    /// inserted once and then only incremented: hot launches do not allocate.
    shapes: Vec<(Shape, ShapeTally)>,
}

#[cfg(test)]
thread_local! {
    static LANE_TALLY_CLONES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
fn reset_lane_tally_clones() {
    LANE_TALLY_CLONES.with(|c| c.set(0));
}

#[cfg(test)]
fn lane_tally_clones() -> usize {
    LANE_TALLY_CLONES.with(std::cell::Cell::get)
}

#[inline]
fn note_lane_tally_clone() {
    #[cfg(test)]
    LANE_TALLY_CLONES.with(|c| c.set(c.get().saturating_add(1)));
}

impl Clone for LaneTally {
    fn clone(&self) -> Self {
        note_lane_tally_clone();
        Self {
            rounds: self.rounds,
            probe_rounds: self.probe_rounds,
            device_window_rounds: self.device_window_rounds,
            spec_launches: self.spec_launches,
            spec_tokens: self.spec_tokens,
            packed_rows: self.packed_rows,
            dense_launches: self.dense_launches,
            dense_tokens: self.dense_tokens,
            shapes: self.shapes.clone(),
        }
    }
}

impl LaneTally {
    fn add(&mut self, shape: Shape, tokens: u64) {
        let tally = match self.shapes.binary_search_by_key(&shape, |(key, _)| *key) {
            Ok(index) => &mut self.shapes[index].1,
            Err(index) => {
                self.shapes.insert(index, (shape, ShapeTally::default()));
                &mut self.shapes[index].1
            }
        };
        tally.launches = tally.launches.saturating_add(1);
        tally.tokens = tally.tokens.saturating_add(tokens);
        match shape {
            Shape::Dense => {
                self.dense_launches = self.dense_launches.saturating_add(1);
                self.dense_tokens = self.dense_tokens.saturating_add(tokens);
            }
            Shape::Spec(key) => {
                tally.packed_rows = tally
                    .packed_rows
                    .saturating_add(u64::try_from(key.packed).unwrap_or(u64::MAX));
                self.spec_launches = self.spec_launches.saturating_add(1);
                self.spec_tokens = self.spec_tokens.saturating_add(tokens);
                self.packed_rows = self
                    .packed_rows
                    .saturating_add(u64::try_from(key.packed).unwrap_or(u64::MAX));
            }
            // The planner summary notes decode launches only; `device_perf`
            // owns the prefill key and never passes it here.
            Shape::Prefill => {}
        }
    }
}

/// One launch noted in the open round. Joined only when that round finishes
/// successfully.
#[derive(Clone, Copy, Debug)]
struct PendingLaunch {
    shape: Shape,
    tokens: u64,
}

/// The leader's cumulative planner traffic summary.
#[derive(Debug, Default)]
pub(crate) struct PlannerSummary {
    /// Lazily grown to the widest observed live-lane count. Never sized by the
    /// compact-mask bound: widths above 64 keep their own row, and the vector
    /// grows only to a round that actually succeeded (the boot's live wave /
    /// admission limit), not to an advertised capacity.
    ///
    /// Two-level Copy-on-Write (`Arc<Vec<Option<Arc<LaneTally>>>>`): cloning
    /// for `/metrics` publication shares the outer pointer table with zero row
    /// clones, and a subsequent mutating round while a snapshot is still held
    /// splits only the compact 8-byte pointer table plus the single touched
    /// lane row.
    lanes: std::sync::Arc<Vec<Option<std::sync::Arc<LaneTally>>>>,
    /// Zero means no usable round is open; a round with no live lane is not a
    /// decode round and contributes no series.
    pending_lanes: usize,
    pending_probe: bool,
    pending_device_window: bool,
    pending: Vec<PendingLaunch>,
}

impl Clone for PlannerSummary {
    fn clone(&self) -> Self {
        Self {
            lanes: std::sync::Arc::clone(&self.lanes),
            pending_lanes: self.pending_lanes,
            pending_probe: self.pending_probe,
            pending_device_window: self.pending_device_window,
            pending: if self.pending.is_empty() {
                Vec::new()
            } else {
                self.pending.clone()
            },
        }
    }
}

impl PlannerSummary {
    /// A leader's summary; `None` on every follower. Resolved once at boot.
    pub(crate) fn for_rank(rank: usize) -> Option<Self> {
        (rank == 0).then(Self::default)
    }

    /// Open a world round at its start-of-round live-lane count. Any round
    /// left over from an abandoned step is dropped, never folded into this one.
    pub(crate) fn begin_round(&mut self, lanes: usize) {
        self.pending_lanes = lanes;
        self.pending_probe = false;
        self.pending_device_window = false;
        self.pending.clear();
    }

    /// Mark the open round's executed plan as priced in the previous round's
    /// device window. A projection that never executes never calls this.
    pub(crate) fn note_device_window(&mut self) {
        if self.pending_lanes != 0 {
            self.pending_device_window = true;
        }
    }

    /// Mark the open round's executed plan as an exploration/probe even when
    /// the launch commits no rows. The selector's frozen flag is the fact; a
    /// zero-commit probe is still a round real traffic paid for.
    pub(crate) fn note_probe_plan(&mut self) {
        if self.pending_lanes != 0 {
            self.pending_probe = true;
        }
    }

    /// Note one committed speculative launch of the open round from its signed
    /// graph extents, its committed round-token sum, and whether its plan was
    /// an exploration/probe choice.
    pub(crate) fn note_spec(
        &mut self,
        batch: usize,
        width: usize,
        packed: usize,
        tokens: usize,
        probe: bool,
        family: ShapeFamily,
    ) {
        if self.pending_lanes == 0 || batch == 0 || width == 0 {
            return;
        }
        self.pending.push(PendingLaunch {
            shape: Shape::split(family, batch, width, packed),
            tokens: u64::try_from(tokens).unwrap_or(u64::MAX),
        });
        self.pending_probe |= probe;
    }

    /// Note one committed dense launch of the open round. It has no signed
    /// speculative graph, so it is a count and a token total, never a packed
    /// row.
    pub(crate) fn note_dense(&mut self, tokens: usize) {
        if self.pending_lanes == 0 {
            return;
        }
        self.pending.push(PendingLaunch {
            shape: Shape::Dense,
            tokens: u64::try_from(tokens).unwrap_or(u64::MAX),
        });
    }

    /// Close the open round. Only a successful round enters the counters.
    pub(crate) fn finish_round(&mut self, ok: bool) {
        let lanes = std::mem::replace(&mut self.pending_lanes, 0);
        if !ok || lanes == 0 {
            self.pending.clear();
            return;
        }
        // Move the Vec out and back so the row borrow and the pending drain
        // have disjoint field borrows without a per-round allocation.
        let mut pending = std::mem::take(&mut self.pending);
        let probe = std::mem::replace(&mut self.pending_probe, false);
        let device_window = std::mem::replace(&mut self.pending_device_window, false);
        let lanes_vec = std::sync::Arc::make_mut(&mut self.lanes);
        if lanes_vec.len() <= lanes {
            lanes_vec.resize(lanes + 1, None);
        }
        let row =
            std::sync::Arc::make_mut(lanes_vec[lanes].get_or_insert_with(std::sync::Arc::default));
        row.rounds = row.rounds.saturating_add(1);
        if probe {
            row.probe_rounds = row.probe_rounds.saturating_add(1);
        }
        if device_window {
            row.device_window_rounds = row.device_window_rounds.saturating_add(1);
        }
        for launch in pending.drain(..) {
            row.add(launch.shape, launch.tokens);
        }
        self.pending = pending;
    }

    #[cfg(test)]
    fn lane_row(&self, lanes: usize) -> &LaneTally {
        self.lanes[lanes].as_deref().expect("populated lane row")
    }

    fn rows(&self) -> impl Iterator<Item = (usize, &LaneTally)> {
        self.lanes.iter().enumerate().filter_map(|(lanes, slot)| {
            let row = slot.as_deref()?;
            (row.rounds != 0 || row.spec_launches != 0 || row.dense_launches != 0)
                .then_some((lanes, row))
        })
    }

    fn any(&self) -> bool {
        self.rows().next().is_some()
    }

    fn shape_series(&self) -> impl Iterator<Item = (usize, Shape, &ShapeTally)> {
        self.rows().flat_map(|(lanes, row)| {
            row.shapes
                .iter()
                .filter(|(_, tally)| tally.launches != 0)
                .map(move |(shape, tally)| (lanes, *shape, tally))
        })
    }

    /// Append the Prometheus counter and gauge families. A boot with no
    /// successful round writes no comment or sample: an absent family is not a
    /// zero denominator.
    pub(crate) fn render_prometheus(&self, body: &mut String) {
        if !self.any() {
            return;
        }
        let write_lane_u64 = |body: &mut String, prefix: &str, lanes: usize, value: u64| {
            body.push_str(prefix);
            protocols::push_u64_str(body, lanes as u64);
            body.push_str("\"} ");
            protocols::push_u64_str(body, value);
            body.push('\n');
        };
        let write_lane_f64 = |body: &mut String, prefix: &str, lanes: usize, value: f64| {
            body.push_str(prefix);
            protocols::push_u64_str(body, lanes as u64);
            body.push_str("\"} ");
            protocols::push_f64_fixed6_str(body, value);
            body.push('\n');
        };
        body.push_str(
            "# HELP ember_planner_world_rounds_total Successful world decode rounds by the live-lane count at round start (rank 0 only; a failed round is excluded).\n\
             # TYPE ember_planner_world_rounds_total counter\n",
        );
        for (lanes, row) in self.rows() {
            write_lane_u64(
                body,
                "ember_planner_world_rounds_total{lanes=\"",
                lanes,
                row.rounds,
            );
        }
        body.push_str(
            "# HELP ember_planner_probe_rounds_total Successful rounds in which at least one committed speculative launch was an unmeasured/exploration probe.\n\
             # TYPE ember_planner_probe_rounds_total counter\n",
        );
        for (lanes, row) in self.rows() {
            write_lane_u64(
                body,
                "ember_planner_probe_rounds_total{lanes=\"",
                lanes,
                row.probe_rounds,
            );
        }
        body.push_str(
            "# HELP ember_planner_device_window_rounds_total Successful rounds whose executed plan was priced during the previous round's device window.\n\
             # TYPE ember_planner_device_window_rounds_total counter\n",
        );
        for (lanes, row) in self.rows() {
            write_lane_u64(
                body,
                "ember_planner_device_window_rounds_total{lanes=\"",
                lanes,
                row.device_window_rounds,
            );
        }
        body.push_str(
            "# HELP ember_planner_probe_round_share Probe rounds divided by successful world rounds at this live-lane count (a known zero when the denominator is non-zero).\n\
             # TYPE ember_planner_probe_round_share gauge\n",
        );
        for (lanes, row) in self.rows() {
            write_lane_f64(
                body,
                "ember_planner_probe_round_share{lanes=\"",
                lanes,
                row.probe_rounds as f64 / row.rounds as f64,
            );
        }
        body.push_str(
            "# HELP ember_planner_device_window_round_share Device-window rounds divided by successful world rounds at this live-lane count (a known zero when the denominator is non-zero).\n\
             # TYPE ember_planner_device_window_round_share gauge\n",
        );
        for (lanes, row) in self.rows() {
            write_lane_f64(
                body,
                "ember_planner_device_window_round_share{lanes=\"",
                lanes,
                row.device_window_rounds as f64 / row.rounds as f64,
            );
        }
        body.push_str(
            "# HELP ember_planner_launch_shapes_total Committed launch groups by live-lane count and signed shape: dense, or b<B>w<W>p<P> for an executed speculative graph (signed batch B, verification width W, packed row budget P). A split verifier appends v and a split proposal p, because either can sign a fused graph's extents.\n\
             # TYPE ember_planner_launch_shapes_total counter\n",
        );
        for (lanes, shape, tally) in self.shape_series() {
            write_shape_metric(
                body,
                "ember_planner_launch_shapes_total",
                lanes,
                shape,
                tally.launches,
            );
        }
        body.push_str(
            "# HELP ember_planner_launch_tokens_total Tokens committed by the lanes of those launch groups (one round-token sum per launch, not request text length).\n\
             # TYPE ember_planner_launch_tokens_total counter\n",
        );
        for (lanes, shape, tally) in self.shape_series() {
            write_shape_metric(
                body,
                "ember_planner_launch_tokens_total",
                lanes,
                shape,
                tally.tokens,
            );
        }
        body.push_str(
            "# HELP ember_planner_launch_packed_rows_total Signed packed row budgets (P) summed over committed speculative launches; a padded graph counts its signed P, not the submitted lane count. Dense has no series.\n\
             # TYPE ember_planner_launch_packed_rows_total counter\n",
        );
        for (lanes, shape, tally) in self.shape_series() {
            if tally.packed_rows != 0 {
                write_shape_metric(
                    body,
                    "ember_planner_launch_packed_rows_total",
                    lanes,
                    shape,
                    tally.packed_rows,
                );
            }
        }
        body.push_str(
            "# HELP ember_planner_tokens_per_spec_launch Committed speculative tokens divided by committed speculative launches at this live-lane count, cumulative since boot.\n\
             # TYPE ember_planner_tokens_per_spec_launch gauge\n",
        );
        for (lanes, row) in self.rows() {
            if row.spec_launches != 0 {
                write_lane_f64(
                    body,
                    "ember_planner_tokens_per_spec_launch{lanes=\"",
                    lanes,
                    row.spec_tokens as f64 / row.spec_launches as f64,
                );
            }
        }
        body.push_str(
            "# HELP ember_planner_tokens_per_packed_row Committed speculative tokens divided by the signed packed rows those launches allocated at this live-lane count, cumulative since boot.\n\
             # TYPE ember_planner_tokens_per_packed_row gauge\n",
        );
        for (lanes, row) in self.rows() {
            if row.packed_rows != 0 {
                write_lane_f64(
                    body,
                    "ember_planner_tokens_per_packed_row{lanes=\"",
                    lanes,
                    row.spec_tokens as f64 / row.packed_rows as f64,
                );
            }
        }
    }

    /// Append the same series directly into a compact JSON object buffer whose
    /// closing `}` has not yet been written (zero DOM and zero per-series
    /// `String` allocations).
    pub(crate) fn write_json_entries(&self, out: &mut String, has_existing_fields: bool) -> bool {
        let mut has_fields = has_existing_fields;
        let write_lane_u64 =
            |out: &mut String, has_fields: &mut bool, prefix: &str, lanes: usize, value: u64| {
                if *has_fields {
                    out.push(',');
                }
                *has_fields = true;
                out.push_str(prefix);
                protocols::push_u64_str(out, lanes as u64);
                out.push_str("\\\"}\":");
                protocols::push_u64_str(out, value);
            };
        let write_lane_f64 =
            |out: &mut String, has_fields: &mut bool, prefix: &str, lanes: usize, value: f64| {
                if *has_fields {
                    out.push(',');
                }
                *has_fields = true;
                out.push_str(prefix);
                protocols::push_u64_str(out, lanes as u64);
                out.push_str("\\\"}\":");
                protocols::push_json_f64_str(out, value);
            };
        for (lanes, row) in self.rows() {
            write_lane_u64(
                out,
                &mut has_fields,
                "\"ember_planner_world_rounds_total{lanes=\\\"",
                lanes,
                row.rounds,
            );
            write_lane_u64(
                out,
                &mut has_fields,
                "\"ember_planner_probe_rounds_total{lanes=\\\"",
                lanes,
                row.probe_rounds,
            );
            write_lane_u64(
                out,
                &mut has_fields,
                "\"ember_planner_device_window_rounds_total{lanes=\\\"",
                lanes,
                row.device_window_rounds,
            );
            write_lane_f64(
                out,
                &mut has_fields,
                "\"ember_planner_probe_round_share{lanes=\\\"",
                lanes,
                row.probe_rounds as f64 / row.rounds as f64,
            );
            write_lane_f64(
                out,
                &mut has_fields,
                "\"ember_planner_device_window_round_share{lanes=\\\"",
                lanes,
                row.device_window_rounds as f64 / row.rounds as f64,
            );
            if row.spec_launches != 0 {
                write_lane_f64(
                    out,
                    &mut has_fields,
                    "\"ember_planner_tokens_per_spec_launch{lanes=\\\"",
                    lanes,
                    row.spec_tokens as f64 / row.spec_launches as f64,
                );
            }
            if row.packed_rows != 0 {
                write_lane_f64(
                    out,
                    &mut has_fields,
                    "\"ember_planner_tokens_per_packed_row{lanes=\\\"",
                    lanes,
                    row.spec_tokens as f64 / row.packed_rows as f64,
                );
            }
        }
        let write_shape_u64 = |out: &mut String,
                               has_fields: &mut bool,
                               prefix: &str,
                               lanes: usize,
                               shape: Shape,
                               value: u64| {
            if *has_fields {
                out.push(',');
            }
            *has_fields = true;
            out.push_str(prefix);
            protocols::push_u64_str(out, lanes as u64);
            out.push_str("\\\",shape=\\\"");
            shape.write_key(out);
            out.push_str("\\\"}\":");
            protocols::push_u64_str(out, value);
        };
        for (lanes, shape, tally) in self.shape_series() {
            write_shape_u64(
                out,
                &mut has_fields,
                "\"ember_planner_launch_shapes_total{lanes=\\\"",
                lanes,
                shape,
                tally.launches,
            );
            write_shape_u64(
                out,
                &mut has_fields,
                "\"ember_planner_launch_tokens_total{lanes=\\\"",
                lanes,
                shape,
                tally.tokens,
            );
            if tally.packed_rows != 0 {
                write_shape_u64(
                    out,
                    &mut has_fields,
                    "\"ember_planner_launch_packed_rows_total{lanes=\\\"",
                    lanes,
                    shape,
                    tally.packed_rows,
                );
            }
        }
        has_fields
    }

    /// Add the same series to the JSON document. Keys use the labelled
    /// exposition form of the existing JSON renderer.
    pub(crate) fn render_json(&self, body: &mut serde_json::Value) {
        let Some(map) = body.as_object_mut() else {
            return;
        };
        for (lanes, row) in self.rows() {
            map.insert(
                format!("ember_planner_world_rounds_total{{lanes=\"{lanes}\"}}"),
                serde_json::Value::from(row.rounds),
            );
            map.insert(
                format!("ember_planner_probe_rounds_total{{lanes=\"{lanes}\"}}"),
                serde_json::Value::from(row.probe_rounds),
            );
            map.insert(
                format!("ember_planner_device_window_rounds_total{{lanes=\"{lanes}\"}}"),
                serde_json::Value::from(row.device_window_rounds),
            );
            map.insert(
                format!("ember_planner_probe_round_share{{lanes=\"{lanes}\"}}"),
                serde_json::Value::from(row.probe_rounds as f64 / row.rounds as f64),
            );
            map.insert(
                format!("ember_planner_device_window_round_share{{lanes=\"{lanes}\"}}"),
                serde_json::Value::from(row.device_window_rounds as f64 / row.rounds as f64),
            );
            if row.spec_launches != 0 {
                map.insert(
                    format!("ember_planner_tokens_per_spec_launch{{lanes=\"{lanes}\"}}"),
                    serde_json::Value::from(row.spec_tokens as f64 / row.spec_launches as f64),
                );
            }
            if row.packed_rows != 0 {
                map.insert(
                    format!("ember_planner_tokens_per_packed_row{{lanes=\"{lanes}\"}}"),
                    serde_json::Value::from(row.spec_tokens as f64 / row.packed_rows as f64),
                );
            }
        }
        for (lanes, shape, tally) in self.shape_series() {
            map.insert(
                format!(
                    "ember_planner_launch_shapes_total{{lanes=\"{lanes}\",shape=\"{}\"}}",
                    shape.label()
                ),
                serde_json::Value::from(tally.launches),
            );
            map.insert(
                format!(
                    "ember_planner_launch_tokens_total{{lanes=\"{lanes}\",shape=\"{}\"}}",
                    shape.label()
                ),
                serde_json::Value::from(tally.tokens),
            );
            if tally.packed_rows != 0 {
                map.insert(
                    format!(
                        "ember_planner_launch_packed_rows_total{{lanes=\"{lanes}\",shape=\"{}\"}}",
                        shape.label()
                    ),
                    serde_json::Value::from(tally.packed_rows),
                );
            }
        }
    }
}

/// Mark a wide successor projection as priced in the running round's device
/// window. The call site owns the projection; this helper keeps the marker
/// out of the executor's already-long module.
pub(crate) fn mark_device_window_plan(
    mut plan: crate::serve::mtp::CohortPlan,
) -> crate::serve::mtp::CohortPlan {
    plan.device_window = true;
    plan
}

impl Serving {
    /// Open the leader's always-on summary round even when the trace and the
    /// optional census line are both disabled.
    pub(crate) fn begin_planner_summary_round(&mut self, lanes: usize) {
        if let Some(summary) = self.planner_summary.as_mut() {
            summary.begin_round(lanes);
        }
    }

    /// Close the leader's summary round with the world step's outcome.
    pub(crate) fn finish_planner_summary_round(&mut self, ok: bool) {
        if let Some(summary) = self.planner_summary.as_mut() {
            summary.finish_round(ok);
        }
    }

    /// Note a plan that executed after being priced in the previous round's
    /// device window.
    pub(crate) fn note_planner_summary_device_window(&mut self) {
        if let Some(summary) = self.planner_summary.as_mut() {
            summary.note_device_window();
        }
    }

    /// Note the selector's factual probe flag on the open summary round.
    pub(crate) fn note_planner_summary_probe_plan(&mut self, probe: bool) {
        if !probe {
            return;
        }
        if let Some(summary) = self.planner_summary.as_mut() {
            summary.note_probe_plan();
        }
    }

    /// Note one committed speculative launch to the summary. The census and
    /// the rank-local single-request runner call this; the census line's own
    /// opt-out does not affect it.
    pub(crate) fn note_planner_summary_spec(
        &mut self,
        batch: usize,
        width: usize,
        packed: usize,
        tokens: usize,
        probe: bool,
        family: ShapeFamily,
    ) {
        if let Some(summary) = self.planner_summary.as_mut() {
            summary.note_spec(batch, width, packed, tokens, probe, family);
        }
    }

    /// Note one committed dense launch to the summary.
    pub(crate) fn note_planner_summary_dense(&mut self, tokens: usize) {
        if let Some(summary) = self.planner_summary.as_mut() {
            summary.note_dense(tokens);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn body(summary: &PlannerSummary) -> String {
        let mut body = String::new();
        summary.render_prometheus(&mut body);
        body
    }

    #[test]
    fn a_successful_round_is_grouped_by_live_lane_count_and_signed_shape() {
        let mut summary = PlannerSummary::default();
        summary.begin_round(4);
        summary.note_spec(4, 8, 32, 5, false, ShapeFamily::Fused);
        summary.note_spec(4, 1, 4, 1, false, ShapeFamily::Fused);
        summary.note_dense(4);
        summary.finish_round(true);
        let text = body(&summary);
        assert!(
            text.contains("ember_planner_world_rounds_total{lanes=\"4\"} 1"),
            "{text}"
        );
        assert!(
            text.contains("ember_planner_launch_shapes_total{lanes=\"4\",shape=\"b4w8p32\"} 1"),
            "{text}"
        );
        assert!(
            text.contains("ember_planner_launch_shapes_total{lanes=\"4\",shape=\"b4w1p4\"} 1"),
            "{text}"
        );
        assert!(
            text.contains("ember_planner_launch_shapes_total{lanes=\"4\",shape=\"dense\"} 1"),
            "{text}"
        );
        assert!(
            text.contains("ember_planner_launch_tokens_total{lanes=\"4\",shape=\"b4w8p32\"} 5"),
            "{text}"
        );
        assert!(
            text.contains(
                "ember_planner_launch_packed_rows_total{lanes=\"4\",shape=\"b4w8p32\"} 32"
            ),
            "{text}"
        );
        // 6 speculative tokens / 2 speculative launches and 6 / 36 signed rows.
        assert!(
            text.contains("ember_planner_tokens_per_spec_launch{lanes=\"4\"} 3.000000"),
            "{text}"
        );
        assert!(
            text.contains("ember_planner_tokens_per_packed_row{lanes=\"4\"} 0.166667"),
            "{text}"
        );
        assert!(
            text.contains("ember_planner_probe_rounds_total{lanes=\"4\"} 0"),
            "{text}"
        );
        assert!(
            text.contains("ember_planner_probe_round_share{lanes=\"4\"} 0.000000"),
            "{text}"
        );
        assert!(
            text.contains("ember_planner_device_window_round_share{lanes=\"4\"} 0.000000"),
            "{text}"
        );
        assert!(
            !text.contains("ember_planner_launch_packed_rows_total{lanes=\"4\",shape=\"dense\"")
        );
    }

    /// A package can sign a fused graph and a split verifier with the same
    /// `(B, W, P)`. The committed launches are different graphs, so their
    /// yield must not share a bucket.
    #[test]
    fn a_split_verifier_and_a_fused_graph_with_the_same_extents_keep_their_own_yield() {
        let mut summary = PlannerSummary::default();
        summary.begin_round(6);
        summary.note_spec(6, 8, 48, 7, false, ShapeFamily::Fused);
        summary.note_spec(6, 8, 48, 9, false, ShapeFamily::Verify);
        summary.finish_round(true);
        let text = body(&summary);
        assert!(
            text.contains("ember_planner_launch_shapes_total{lanes=\"6\",shape=\"b6w8p48\"} 1"),
            "{text}"
        );
        assert!(
            text.contains("ember_planner_launch_shapes_total{lanes=\"6\",shape=\"b6w8p48v\"} 1"),
            "{text}"
        );
        assert!(
            text.contains("ember_planner_launch_tokens_total{lanes=\"6\",shape=\"b6w8p48\"} 7"),
            "{text}"
        );
        assert!(
            text.contains("ember_planner_launch_tokens_total{lanes=\"6\",shape=\"b6w8p48v\"} 9"),
            "{text}"
        );
        // The lane row still prices both committed launches together.
        assert!(
            text.contains("ember_planner_tokens_per_spec_launch{lanes=\"6\"} 8.000000"),
            "{text}"
        );
    }

    #[test]
    fn a_failed_round_contributes_no_launch_token_or_share() {
        let mut summary = PlannerSummary::default();
        summary.begin_round(8);
        summary.note_spec(8, 8, 64, 9, true, ShapeFamily::Fused);
        summary.finish_round(false);
        assert!(
            body(&summary).is_empty(),
            "a failed round is not a zero row"
        );
        summary.begin_round(8);
        summary.note_spec(8, 8, 64, 9, false, ShapeFamily::Fused);
        summary.finish_round(true);
        let text = body(&summary);
        assert!(
            text.contains("ember_planner_world_rounds_total{lanes=\"8\"} 1"),
            "{text}"
        );
        assert!(
            text.contains("ember_planner_launch_shapes_total{lanes=\"8\",shape=\"b8w8p64\"} 1"),
            "{text}"
        );
        assert!(
            text.contains("ember_planner_probe_rounds_total{lanes=\"8\"} 0"),
            "a known successful round with no probe is an observed zero: {text}"
        );
    }

    #[test]
    fn probe_and_device_window_shares_use_successful_rounds_as_the_denominator() {
        let mut summary = PlannerSummary::default();
        summary.begin_round(8);
        summary.note_spec(8, 8, 64, 7, true, ShapeFamily::Fused);
        summary.finish_round(true);
        summary.begin_round(8);
        summary.note_spec(8, 8, 64, 8, false, ShapeFamily::Fused);
        summary.note_device_window();
        summary.finish_round(true);
        summary.begin_round(8);
        summary.note_spec(8, 8, 64, 9, false, ShapeFamily::Fused);
        summary.finish_round(false);
        let text = body(&summary);
        assert!(
            text.contains("ember_planner_world_rounds_total{lanes=\"8\"} 2"),
            "{text}"
        );
        assert!(
            text.contains("ember_planner_probe_rounds_total{lanes=\"8\"} 1"),
            "{text}"
        );
        assert!(
            text.contains("ember_planner_device_window_rounds_total{lanes=\"8\"} 1"),
            "{text}"
        );
        assert!(
            text.contains("ember_planner_probe_round_share{lanes=\"8\"} 0.500000"),
            "{text}"
        );
        assert!(
            text.contains("ember_planner_device_window_round_share{lanes=\"8\"} 0.500000"),
            "{text}"
        );
        assert!(
            text.contains("ember_planner_launch_shapes_total{lanes=\"8\",shape=\"b8w8p64\"} 2"),
            "the failed round's launch is absent: {text}"
        );
    }

    #[test]
    fn hot_shape_reuse_updates_one_row_and_the_json_form_matches() {
        let mut summary = PlannerSummary::default();
        for _ in 0..100 {
            summary.begin_round(16);
            summary.note_spec(16, 8, 128, 4, false, ShapeFamily::Fused);
            summary.finish_round(true);
        }
        assert_eq!(summary.lane_row(16).shapes.len(), 1);
        assert_eq!(summary.lane_row(16).spec_launches, 100);
        assert_eq!(summary.lane_row(16).spec_tokens, 400);
        let mut json = serde_json::json!({"ember_requests_total": 1});
        summary.render_json(&mut json);
        assert_eq!(
            json["ember_planner_launch_shapes_total{lanes=\"16\",shape=\"b16w8p128\"}"],
            serde_json::json!(100)
        );
        assert_eq!(
            json["ember_planner_tokens_per_packed_row{lanes=\"16\"}"],
            serde_json::json!(400.0 / 12_800.0)
        );
    }

    #[test]
    fn a_probe_round_counts_even_when_no_launch_commits() {
        let mut summary = PlannerSummary::default();
        summary.begin_round(4);
        summary.note_probe_plan();
        summary.finish_round(true);
        let text = body(&summary);
        assert!(
            text.contains("ember_planner_world_rounds_total{lanes=\"4\"} 1"),
            "{text}"
        );
        assert!(
            text.contains("ember_planner_probe_rounds_total{lanes=\"4\"} 1"),
            "{text}"
        );
        assert!(
            text.contains("ember_planner_probe_round_share{lanes=\"4\"} 1.000000"),
            "{text}"
        );
        assert!(
            !text.contains("ember_planner_launch_shapes_total{"),
            "a zero-commit probe observes no launch shape: {text}"
        );
    }

    #[test]
    fn only_the_leader_keeps_the_summary() {
        assert!(PlannerSummary::for_rank(0).is_some());
        assert!(PlannerSummary::for_rank(1).is_none());
        assert!(PlannerSummary::for_rank(3).is_none());
    }

    #[test]
    fn the_metrics_wrappers_add_the_series_only_when_a_leader_summary_exists() {
        let mut summary = PlannerSummary::default();
        summary.begin_round(4);
        summary.note_spec(4, 8, 32, 2, false, ShapeFamily::Fused);
        summary.finish_round(true);
        let text = metrics_body_serving_with_summary(
            &Metrics::default(),
            None,
            None,
            HygieneCounters::default(),
            EngramResidentCounters::default(),
            Some(&summary),
        );
        assert!(
            text.contains("ember_planner_world_rounds_total{lanes=\"4\"} 1"),
            "{text}"
        );
        let quiet = metrics_body_serving_with_summary(
            &Metrics::default(),
            None,
            None,
            HygieneCounters::default(),
            EngramResidentCounters::default(),
            None,
        );
        assert!(
            !quiet.contains("ember_planner_"),
            "a follower or a pre-traffic boot has no invented series"
        );
        let json = metrics_json_serving_with_summary(
            &Metrics::default(),
            None,
            None,
            HygieneCounters::default(),
            EngramResidentCounters::default(),
            Some(&summary),
        );
        assert_eq!(
            json["ember_planner_probe_round_share{lanes=\"4\"}"],
            serde_json::json!(0.0)
        );
    }

    #[test]
    fn a_live_width_above_the_compact_mask_keeps_its_own_row() {
        let mut summary = PlannerSummary::default();
        summary.begin_round(65);
        summary.note_spec(65, 1, 65, 3, false, ShapeFamily::Fused);
        summary.finish_round(true);
        let text = body(&summary);
        assert!(
            text.contains("ember_planner_world_rounds_total{lanes=\"65\"} 1"),
            "a 65-lane round must not be dropped: {text}"
        );
        assert!(
            text.contains("ember_planner_launch_shapes_total{lanes=\"65\",shape=\"b65w1p65\"} 1"),
            "{text}"
        );
        assert_eq!(summary.lanes.len(), 66);
        assert_eq!(summary.lane_row(65).spec_tokens, 3);
    }

    #[test]
    fn a_narrower_round_after_a_wide_one_does_not_truncate_the_wide_row() {
        let mut summary = PlannerSummary::default();
        summary.begin_round(65);
        summary.note_spec(65, 1, 65, 3, false, ShapeFamily::Fused);
        summary.finish_round(true);
        summary.begin_round(1);
        summary.note_spec(1, 8, 8, 2, false, ShapeFamily::Fused);
        summary.finish_round(true);
        summary.begin_round(65);
        summary.note_spec(65, 1, 65, 4, false, ShapeFamily::Fused);
        summary.finish_round(true);
        assert_eq!(summary.lanes.len(), 66, "the 65 row was retained");
        assert_eq!(summary.lane_row(65).rounds, 2);
        assert_eq!(summary.lane_row(65).spec_tokens, 7);
        assert_eq!(summary.lane_row(1).rounds, 1);
        let text = body(&summary);
        assert!(
            text.contains("ember_planner_world_rounds_total{lanes=\"65\"} 2"),
            "{text}"
        );
        assert!(
            text.contains("ember_planner_world_rounds_total{lanes=\"1\"} 1"),
            "{text}"
        );
    }

    /// Release timing seam for the always-on transaction. Not a correctness
    /// check and not part of the normal suite: run with `--ignored` and read
    /// the two printed ns/round figures. Both passes repeat the same bounded
    /// lane rows and shape keys, so the second round onward is the hot-key
    /// reuse path (no shape insertion, no launch-vector allocation).
    #[test]
    #[ignore = "release CPU timing seam; run with --ignored --nocapture"]
    fn planner_summary_transaction_timing() {
        const ROUNDS: u64 = 200_000;

        let mut one = PlannerSummary::default();
        for _ in 0..1_000 {
            one.begin_round(8);
            one.note_spec(8, 8, 64, 9, false, ShapeFamily::Fused);
            one.finish_round(true);
        }
        let started = Instant::now();
        for _ in 0..ROUNDS {
            one.begin_round(8);
            one.note_spec(8, 8, 64, 9, false, ShapeFamily::Fused);
            one.finish_round(true);
        }
        let one_ns = started.elapsed().as_secs_f64() * 1e9 / ROUNDS as f64;

        let mut several = PlannerSummary::default();
        for _ in 0..1_000 {
            several.begin_round(8);
            several.note_spec(8, 8, 64, 9, false, ShapeFamily::Fused);
            several.note_spec(4, 8, 32, 5, false, ShapeFamily::Fused);
            several.note_spec(2, 1, 2, 1, true, ShapeFamily::Fused);
            several.note_dense(2);
            several.note_device_window();
            several.finish_round(true);
        }
        let started = Instant::now();
        for _ in 0..ROUNDS {
            several.begin_round(8);
            several.note_spec(8, 8, 64, 9, false, ShapeFamily::Fused);
            several.note_spec(4, 8, 32, 5, false, ShapeFamily::Fused);
            several.note_spec(2, 1, 2, 1, true, ShapeFamily::Fused);
            several.note_dense(2);
            several.note_device_window();
            several.finish_round(true);
        }
        let several_ns = started.elapsed().as_secs_f64() * 1e9 / ROUNDS as f64;

        std::hint::black_box((&one, &several));
        assert_eq!(one.lane_row(8).rounds, ROUNDS + 1_000);
        assert_eq!(several.lane_row(8).rounds, ROUNDS + 1_000);
        eprintln!(
            "planner summary transaction: 1 shape {one_ns:.3} ns/round, \
             3 shapes+dense+device {several_ns:.3} ns/round \
             ({ROUNDS} hot-key rounds each)"
        );
    }

    #[test]
    fn snapshot_clone_and_unpopulated_slot_update_avoid_cloning_lane_tallies() {
        let mut summary = PlannerSummary::default();
        for lanes in (1..=64usize).chain(std::iter::once(256usize)) {
            summary.begin_round(lanes);
            summary.note_spec(64, 8, 512, lanes + 3, false, ShapeFamily::Verify);
            summary.finish_round(true);
        }
        assert_eq!(summary.lanes.len(), 257);

        // 1. Steady-state snapshot clone must perform 0 LaneTally clones (base clones 257).
        reset_lane_tally_clones();
        let snap1 = summary.clone();
        assert_eq!(
            lane_tally_clones(),
            0,
            "snapshot clone must not clone populated LaneTally rows"
        );
        let snap1_prom_before = body(&snap1);
        assert_eq!(snap1_prom_before, body(&summary));
        let mut snap1_json_before = String::from("{");
        let _ = snap1.write_json_entries(&mut snap1_json_before, false);
        snap1_json_before.push('}');

        // 2. Updating a previously unpopulated (`None`) slot (lane 65) while `snap1` is held
        //    must perform 0 LaneTally clones and leave `snap1` unchanged.
        reset_lane_tally_clones();
        summary.begin_round(65);
        summary.note_spec(64, 6, 384, 70, false, ShapeFamily::Verify);
        summary.finish_round(true);
        assert_eq!(
            lane_tally_clones(),
            0,
            "inserting into an unpopulated lane slot must not clone any existing LaneTally"
        );
        assert!(!body(&snap1).contains("lanes=\"65\""));
        assert!(body(&summary).contains("ember_planner_world_rounds_total{lanes=\"65\"} 1"));

        // 3. Updating populated lane 57 while `snap1` is held must clone only that 1 row.
        reset_lane_tally_clones();
        summary.begin_round(57);
        summary.note_spec(64, 6, 384, 99, false, ShapeFamily::Verify);
        summary.finish_round(true);
        assert_eq!(
            lane_tally_clones(),
            1,
            "CoW update of a populated lane must clone only the single touched LaneTally"
        );
        assert_eq!(body(&snap1), snap1_prom_before);
        let mut snap1_json_after = String::from("{");
        let _ = snap1.write_json_entries(&mut snap1_json_after, false);
        snap1_json_after.push('}');
        assert_eq!(snap1_json_after, snap1_json_before);
        assert!(body(&summary).contains("ember_planner_world_rounds_total{lanes=\"57\"} 2"));
        assert!(body(&snap1).contains("ember_planner_world_rounds_total{lanes=\"57\"} 1"));

        // 4. A failed round while `snap1` is held must perform 0 LaneTally clones.
        reset_lane_tally_clones();
        summary.begin_round(57);
        summary.note_spec(64, 6, 384, 55, false, ShapeFamily::Verify);
        summary.finish_round(false);
        assert_eq!(lane_tally_clones(), 0);

        // 5. After `snap1` drops, previously shared rows return to unique ownership
        //    and update in place with 0 LaneTally clones.
        drop(snap1);
        reset_lane_tally_clones();
        summary.begin_round(57);
        summary.note_spec(64, 6, 384, 42, false, ShapeFamily::Verify);
        summary.finish_round(true);
        summary.begin_round(58);
        summary.note_spec(64, 6, 384, 44, false, ShapeFamily::Verify);
        summary.finish_round(true);
        assert_eq!(lane_tally_clones(), 0);
        assert!(body(&summary).contains("ember_planner_world_rounds_total{lanes=\"57\"} 3"));
        assert!(body(&summary).contains("ember_planner_world_rounds_total{lanes=\"58\"} 2"));
    }

    #[test]
    fn cow_snapshot_shares_untouched_row_arcs_on_live_65x633_geometry() {
        assert_eq!(
            std::mem::size_of::<Option<std::sync::Arc<LaneTally>>>(),
            std::mem::size_of::<usize>(),
            "Option<Arc<LaneTally>> must stay pointer-sized via niche optimization"
        );

        // Live package geometry: 65 populated lane counts across 1..=257 holding 633 shapes.
        let mut summary = PlannerSummary::default();
        let mut reference = PlannerSummary::default();
        let populated_lanes: Vec<usize> = (0..65usize).map(|i| 1 + i * 4).collect();
        let mut total_shapes = 0usize;
        for (idx, &lanes) in populated_lanes.iter().enumerate() {
            let n_shapes = if idx < 48 { 10 } else { 9 }; // 48*10 + 17*9 = 633 shapes
            summary.begin_round(lanes);
            reference.begin_round(lanes);
            for s in 0..n_shapes {
                let batch = (s + 1) * 8;
                let width = 1 + (s % 6);
                let packed = batch * width;
                summary.note_spec(batch, width, packed, lanes + s, s == 0, ShapeFamily::Fused);
                reference.note_spec(batch, width, packed, lanes + s, s == 0, ShapeFamily::Fused);
                total_shapes += 1;
            }
            summary.note_device_window();
            reference.note_device_window();
            summary.finish_round(true);
            reference.finish_round(true);
        }
        assert_eq!(total_shapes, 633);
        assert_eq!(summary.lanes.len(), 258);

        reset_lane_tally_clones();
        let snap1 = summary.clone();
        assert_eq!(lane_tally_clones(), 0);
        assert!(std::sync::Arc::ptr_eq(&summary.lanes, &snap1.lanes));
        let snap1_prom_before = body(&snap1);

        // Mutate lane 57 while `snap1` is held: only lane 57 splits; 64/65 rows share Arcs.
        reset_lane_tally_clones();
        summary.begin_round(57);
        summary.note_spec(64, 6, 384, 99, false, ShapeFamily::Verify);
        summary.finish_round(true);
        reference.begin_round(57);
        reference.note_spec(64, 6, 384, 99, false, ShapeFamily::Verify);
        reference.finish_round(true);

        assert_eq!(lane_tally_clones(), 1);
        assert!(!std::sync::Arc::ptr_eq(&summary.lanes, &snap1.lanes));
        for &l in &populated_lanes {
            let cur = summary.lanes[l].as_ref().expect("populated");
            let prev = snap1.lanes[l].as_ref().expect("populated");
            if l == 57 {
                assert!(!std::sync::Arc::ptr_eq(cur, prev));
            } else {
                assert!(
                    std::sync::Arc::ptr_eq(cur, prev),
                    "untouched lane {l} must remain Arc-shared across CoW split"
                );
            }
        }
        assert_eq!(body(&snap1), snap1_prom_before);

        drop(snap1);
        reset_lane_tally_clones();
        summary.begin_round(61);
        summary.note_spec(64, 6, 384, 42, false, ShapeFamily::Verify);
        summary.finish_round(true);
        reference.begin_round(61);
        reference.note_spec(64, 6, 384, 42, false, ShapeFamily::Verify);
        reference.finish_round(true);
        assert_eq!(lane_tally_clones(), 0);

        // Bit-exact Prometheus, streaming JSON, and DOM JSON parity vs uncloned reference.
        assert_eq!(body(&summary), body(&reference));
        let mut got_json = String::from("{");
        let mut ref_json = String::from("{");
        let _ = summary.write_json_entries(&mut got_json, false);
        let _ = reference.write_json_entries(&mut ref_json, false);
        got_json.push('}');
        ref_json.push('}');
        assert_eq!(got_json, ref_json);
        let mut got_dom = serde_json::json!({});
        let mut ref_dom = serde_json::json!({});
        summary.render_json(&mut got_dom);
        reference.render_json(&mut ref_dom);
        assert_eq!(got_dom, ref_dom);
    }
}
