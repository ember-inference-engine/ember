//! Connection/batch caps, widths, the dense schedule policy and the lookahead verdict; moved out of `serve.rs` unchanged (wave 0).
use super::*;

/// Headroom the derived connection limit keeps above `--max-queue +
/// --max-batch`: readers that have not been admitted yet (health checks, a
/// streaming response's connection) must still find a permit.
pub(crate) const CONNECTION_HEADROOM: usize = 32;

/// The shipped floor for `--max-connections`; the historical default was 64
/// and a derived value below it would narrow the accept front for no reason.
pub(crate) const CONNECTION_FLOOR: usize = 64;

/// The derived `--max-connections` default.
///
/// Queue and batch already bound the work the server holds; the limit only
/// decides how many sockets may hold a reader permit at once. Keeping it above
/// `max_queue + max_batch` means a full queue still leaves headroom for
/// readers, so the boot warning (`--max-connections` below `--max-queue +
/// --max-batch`) cannot fire on a default boot. A GPU boot with `--max-queue
/// 64 --max-batch 32` derives the 128 that the DSV41 receipts pass explicitly.
#[must_use]
pub(crate) fn default_max_connections(max_queue: usize, max_batch: usize) -> usize {
    max_queue
        .saturating_add(max_batch)
        .saturating_add(CONNECTION_HEADROOM)
        .max(CONNECTION_FLOOR)
}

pub(crate) fn batch_cap(
    concurrency: usize,
    decode_width: Option<usize>,
    requested: usize,
) -> usize {
    requested
        .min(concurrency)
        .min(decode_width.unwrap_or(usize::MAX))
        .max(1)
}

/// The batch width when speculative serving is enabled.
///
/// A package may declare a narrow dense `decodeN` and a wide captured
/// `speculative{B}`; the speculative lanes do not use the dense graph, so the
/// dense width must not cap them. The cap is the ordinary one unless an MTP
/// catalog adds a wider captured batch, and it never exceeds the operator's
/// `--max-batch` or the package's request slots.
pub(crate) fn batch_cap_with_spec(
    concurrency: usize,
    decode_width: Option<usize>,
    spec_width: Option<usize>,
    requested: usize,
) -> usize {
    match spec_width {
        Some(spec) => requested
            .min(concurrency)
            .min(decode_width.unwrap_or(usize::MAX).max(spec))
            .max(1),
        None => batch_cap(concurrency, decode_width, requested),
    }
}

pub(crate) fn decode_width(model: &ember_core::ModelContract) -> Option<usize> {
    model
        .graphs
        .iter()
        .filter_map(|g| {
            g.name
                .strip_prefix("decode")
                .and_then(|n| n.parse::<usize>().ok())
        })
        .max()
}

/// The prefill-and-state prefix of a batch lane's ladder.
///
/// The full plan carries a decode launch for every remaining token so the
/// single-request path can run it end to end. The batch path never runs those
/// from here (`decode_batch` stages each step instead), and a 512-token budget
/// would otherwise build writes for 511 launches per lane that are dropped
/// before the first one is used. Keep only the launches this path executes.
///
/// With prefix reuse off nothing can read a snapshot row, so its launch is dead
/// too. Dropping it changes neither the prefill launch order nor its count.
pub(crate) fn batch_prefill_ladder(
    mut names: Vec<String>,
    mut windows: Vec<Option<(usize, usize)>>,
    prefix_cache: bool,
) -> (Vec<String>, Vec<Option<(usize, usize)>>) {
    let at = names
        .iter()
        .position(|name| name.starts_with("decode"))
        .unwrap_or(names.len());
    names.truncate(at);
    // `plan_ladder` leaves the windows empty for the ordinary dense ladder: the
    // stager then derives each prefill's range from the graph's own bucket. An
    // empty list is not a zero-length ladder, so only a non-empty one is cut.
    if windows.len() > names.len() {
        windows.truncate(names.len());
    }
    if prefix_cache {
        return (names, windows);
    }
    if windows.is_empty() {
        return (
            names
                .into_iter()
                .filter(|name| !name.starts_with("snapshot"))
                .collect(),
            windows,
        );
    }
    let mut kept = Vec::with_capacity(names.len());
    let mut kept_windows = Vec::with_capacity(windows.len());
    for (name, window) in names.into_iter().zip(windows) {
        if name.starts_with("snapshot") {
            continue;
        }
        kept.push(name);
        kept_windows.push(window);
    }
    (kept, kept_windows)
}

/// Split `lanes` live rows into launch widths the package actually declares.
///
/// A captured `decodeN` graph samples/validates all `N` rows; running it with a
/// smaller `live_rows` (6 lanes through `decode8`, measured on the gb202 DSV41
/// package) leaves every row unpublished at step 0, and the sampler's
/// fail-closed sentinel aborts the wave. Exact-width groups keep `live_rows`
/// equal to the graph the runtime selects: 31 lanes run as 16+8+4+2+1, while a
/// declared width launches unchanged. A package whose decode graphs are not
/// named `decodeN` keeps the old single-group behaviour.
#[cfg(test)]
pub(crate) fn dense_graph_groups(model: &ember_core::ModelContract, lanes: usize) -> Vec<usize> {
    dense_graph_groups_with(model, lanes, &DecodeExclusions::default())
}

/// `dense_graph_groups` with captured widths removed by
/// [`DecodeExclusions`]. Filtering the width set is exactly the ticket's
/// "excluded `W` runs as the next smaller widths": the greedy ladder then
/// composes `W` from the remaining widths.
pub(crate) fn dense_graph_groups_with(
    model: &ember_core::ModelContract,
    lanes: usize,
    excluded: &DecodeExclusions,
) -> Vec<usize> {
    if lanes == 0 {
        return Vec::new();
    }
    let declared = decode_widths(model);
    if declared.is_empty() {
        return vec![lanes];
    }
    let widths: Vec<usize> = declared
        .into_iter()
        .filter(|width| !excluded.contains(*width))
        .collect();
    if widths.is_empty() {
        // Every declared width is excluded: no group can honour the switch,
        // and `decode_graph_for` would select an excluded graph. Keep the
        // request serviceable; the boot warns about this configuration.
        return vec![lanes];
    }
    let mut groups = Vec::new();
    let mut remaining = lanes;
    while remaining > 0 {
        match widths.iter().copied().find(|width| *width <= remaining) {
            Some(width) => {
                groups.push(width);
                remaining -= width;
            }
            None => {
                // No declared width fits the remainder (e.g. decode4-only and
                // three lanes). Keep the request serviceable; `decode_graph_for`
                // names the covering graph and the launch either works or fails
                // closed on the package's own rows.
                groups.push(remaining);
                break;
            }
        }
    }
    groups
}

/// Declared numeric decode widths, widest first, deduplicated.
pub(crate) fn decode_widths(model: &ember_core::ModelContract) -> Vec<usize> {
    let mut widths: Vec<usize> = model
        .graphs
        .iter()
        .filter_map(|g| {
            g.name
                .strip_prefix("decode")
                .and_then(|n| n.parse::<usize>().ok())
                .filter(|n| *n > 0)
        })
        .collect();
    widths.sort_unstable_by(|a, b| b.cmp(a));
    widths.dedup();
    widths
}

/// The package's usable captured widths for a width-grouping policy: ascending,
/// nonzero, with `--decode-exclude-widths` removed.
///
/// The cover prices and launches only from this list, so an excluded width is
/// neither a padded candidate nor a decomposition coin.
pub(crate) fn usable_widths(
    model: &ember_core::ModelContract,
    excluded: &DecodeExclusions,
) -> Vec<usize> {
    let mut widths = decode_widths(model);
    widths.retain(|width| !excluded.contains(*width));
    widths.reverse();
    widths
}

/// The cover launches for `lanes` live rows, priced by `costs`.
///
/// A package whose decode graphs are not named `decodeN` has no width to price:
/// the cover keeps one lane-count group so `decode_graph_for` still reaches its
/// legacy `decode*` graph, exactly like the exact ladder's fallback. A package
/// with numeric widths and no legal cover returns an empty list; the launch
/// path refuses it with the package's own names.
pub(crate) fn cover_launches_with(
    model: &ember_core::ModelContract,
    lanes: usize,
    excluded: &DecodeExclusions,
    costs: &crate::decode_cover::CoverCosts,
) -> Vec<crate::decode_cover::CoverLaunch> {
    if decode_widths(model).is_empty() {
        return if lanes == 0 {
            Vec::new()
        } else {
            vec![crate::decode_cover::CoverLaunch {
                width: lanes,
                live: lanes,
            }]
        };
    }
    crate::decode_cover::cover(lanes, &usable_widths(model, excluded), costs).unwrap_or_default()
}

/// How many decode launches the configured policy stages for `lanes` rows.
///
/// The dense lookahead's "one graph per step" fact is about the
/// launches the boot actually runs, so it must be read from the policy, not from
/// the exact-width ladder. A `cover` boot prices 31 live rows as one padded
/// `decode32` launch (24,100 µs) against a `16+8+4+2+1` decomposition (52,560
/// µs) and stages one launch; a prefetched successor stages that same single
/// graph, so the per-token launch count is unchanged. Reading the exact ladder
/// here refused the prefetch on every lane count that is not itself a captured
/// width — which is continuous admission's steady state, where a joining lane
/// holds a row while it prefills (31 of 32 lanes) and where a padded cover is
/// one launch.
pub(crate) fn planned_decode_launches(
    wave: DecodeWave,
    model: &ember_core::ModelContract,
    lanes: usize,
    excluded: &DecodeExclusions,
    costs: &crate::decode_cover::CoverCosts,
) -> usize {
    if lanes == 0 {
        return 0;
    }
    if wave.per_lane() {
        return lanes;
    }
    if wave.cover() {
        // An empty cover means the package declares no width that covers the
        // cohort; the step refuses that shape by name, and a refusal is not a
        // lookahead hazard.
        return cover_launches_with(model, lanes, excluded, costs)
            .len()
            .max(1);
    }
    if wave.padded() {
        // `padded` always stages one covering launch, whatever the ladder says.
        return 1;
    }
    dense_graph_groups_with(model, lanes, excluded).len().max(1)
}

/// The dense decode launch groups for a wave of `lanes` live rows under the
/// configured scheduler with the full package ladder (no exclusion).
/// Test-facing shorthand for [`decode_graph_groups_with`]; the serving path
/// always passes the configured exclusions.
///
/// `padded` is the official Flare policy: one launch per scheduler step, the
/// smallest captured width that covers the live cohort, and the captured
/// buffer capacity's trailing rows staged as padding
/// (`/tmp/flare-18b16e17/helios/src/scheduler/policy.rs:1164-1184` iterates the
/// chosen cohort in ascending slot order; `policy.rs:1203-1205` records the
/// candidate's captured batch as `batch_capacity`). Every other mode keeps the
/// exact-width ladder.
#[cfg(test)]
pub(crate) fn decode_graph_groups(
    model: &ember_core::ModelContract,
    lanes: usize,
    wave: DecodeWave,
) -> Vec<usize> {
    decode_graph_groups_with(model, lanes, wave, &DecodeExclusions::default())
}

/// [`decode_graph_groups`] with the excluded captured widths removed from the
/// exact-width ladder. `padded` is one covering launch chosen from the whole
/// captured ladder, so the batched exclusion switch does not apply to it. A
/// package with no numeric `decodeN` graph has no width for the switch to
/// name; `padded` keeps the lane-count fallback that reaches the package's
/// legacy `decode*` graph.
pub(crate) fn decode_graph_groups_with(
    model: &ember_core::ModelContract,
    lanes: usize,
    wave: DecodeWave,
    excluded: &DecodeExclusions,
) -> Vec<usize> {
    if wave.cover() {
        // Test/receipt view of the boot table. The serving default uses the
        // same seed-only `CoverCosts`, so these are the widths the launch runs.
        return cover_launches_with(
            model,
            lanes,
            excluded,
            &crate::decode_cover::CoverCosts::new(),
        )
        .iter()
        .map(|launch| launch.width)
        .collect();
    }
    if !wave.padded() {
        return dense_graph_groups_with(model, lanes, excluded);
    }
    if lanes == 0 {
        return Vec::new();
    }
    let widths: Vec<usize> = model
        .graphs
        .iter()
        .filter_map(|g| {
            g.name
                .strip_prefix("decode")
                .and_then(|n| n.parse::<usize>().ok())
                .filter(|n| *n >= lanes)
        })
        .collect();
    match widths.iter().copied().min() {
        Some(width) => vec![width],
        // Keep the lane count so `decode_graph_for` refuses by name instead of
        // launching a narrower graph.
        None => vec![lanes],
    }
}

/// The single graph a padded dense step launches for `lanes` live rows. The
/// padded selection is the smallest captured width that covers the cohort and
/// it ignores `--decode-exclude-widths`; this helper keeps that selection in
/// one place for launch and prefetch.
pub(crate) fn padded_launch_graph(
    model: &ember_core::ModelContract,
    lanes: usize,
    wave: DecodeWave,
    excluded: &DecodeExclusions,
) -> Option<String> {
    let width = decode_graph_groups_with(model, lanes, wave, excluded)
        .first()
        .copied()?;
    decode_graph_for(model, width)
}

/// Launch order for the per-lane wave: one `decode1` per lane, highest
/// physical slot first, matching official Flare's dense arm (`slot 1` before
/// `slot 0`). The returned indices address the caller's lane vector.
pub(crate) fn fanout_order(slots: &[i64]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..slots.len()).collect();
    order.sort_by_key(|&index| std::cmp::Reverse(slots[index]));
    order
}

/// One action in a dense scheduler step's launch/drain order.
///
/// The low-load rule is a property of this order, not a wall-clock delay: the
/// successor step's launch must not sit behind this step's readback, and a
/// group must not sit behind the previous group's readback when the two are
/// independent lanes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DenseStepAction {
    /// Stage and enqueue one exact-width group.
    Launch(usize),
    /// Enqueue the successor step for the survivors ahead of this step's drain.
    Prefetch,
    /// Wait for a group's launch and commit its rows.
    Drain(usize),
}

/// The launch/drain order for one dense scheduler step.
///
/// `groups` is the exact-width partition of the live lanes. `prefetch` permits
/// the successor step to be enqueued before this step's drain; `pipeline` lets
/// every group be enqueued before the first drain. Either choice changes only
/// *when* a launch is issued: the graph, the group order and the staged bytes
/// stay exactly what the ladder already selected.
///
/// One active lane is `groups == 1, prefetch == true`:
/// `Launch(0), Prefetch, Drain(0)`. The successor is enqueued at the same
/// instant as this step's launch, so no wait separates the two; the only wait
/// is the drain, which the successor's device work overlaps. A split ladder is
/// `groups > 1, pipeline == true`: `Launch(0..n), Drain(0..n)`, so the second
/// group's launch does not wait for the first group's readback. The old order
/// was `Launch, Drain, Launch, Drain`, which left the device idle for every
/// group's readback and made a lone lane's step fully serial.
pub(crate) fn dense_step_schedule(
    groups: usize,
    prefetch: bool,
    pipeline: bool,
) -> Vec<DenseStepAction> {
    let groups = groups.max(1);
    let mut out = Vec::with_capacity(groups * 2 + usize::from(prefetch));
    if groups == 1 {
        out.push(DenseStepAction::Launch(0));
        if prefetch {
            out.push(DenseStepAction::Prefetch);
        }
        out.push(DenseStepAction::Drain(0));
        return out;
    }
    if pipeline {
        for group in 0..groups {
            out.push(DenseStepAction::Launch(group));
        }
        if prefetch {
            out.push(DenseStepAction::Prefetch);
        }
        for group in 0..groups {
            out.push(DenseStepAction::Drain(group));
        }
        return out;
    }
    for group in 0..groups {
        out.push(DenseStepAction::Launch(group));
        out.push(DenseStepAction::Drain(group));
    }
    if prefetch {
        out.push(DenseStepAction::Prefetch);
    }
    out
}

/// Whether a split ladder may enqueue every group before the first drain.
///
/// The double-buffered completion table is what makes the order safe: group
/// N+1 must write a frame no queued group has written. With fewer frames than
/// groups, a later group would overwrite rows that have not been read yet, so
/// that boot keeps the sequential order.
pub(crate) fn dense_pipeline_fits(frames: usize, groups: usize) -> bool {
    groups > 1 && frames >= groups
}

/// Frames a split ladder may use when full Engram delivery also cycles its
/// host staging frames.
///
/// The smaller bound wins. A group's failure slot, statistics and ticket frame
/// are per Engram frame, so more in-flight groups than frames would let a later
/// group clear an earlier, undrained group's failure. The consumer event orders
/// the device copy; it does not make the host frame accounting deeper.
pub(crate) fn dense_group_pipeline_frames(
    completion_frames: usize,
    engram_delivery: bool,
) -> usize {
    if engram_delivery {
        completion_frames.min(crate::engram_delivery::STAGING_FRAMES)
    } else {
        completion_frames
    }
}

/// Whether a split ladder may pipeline: the one-frame-per-group fit and the
/// boot's explicit opt-in must both hold.
///
/// The group pipeline has no GPU measurement yet, so it is off by
/// default. A boot that does not set `EMBER_DENSE_PREFETCH` keeps the base
/// `Launch, Drain, Launch, Drain` order exactly.
pub(crate) fn dense_group_pipeline_choice(
    opt_in: bool,
    sizes: usize,
    frames: Option<usize>,
) -> bool {
    sizes > 1 && opt_in && frames.is_some_and(|frames| dense_pipeline_fits(frames, sizes))
}

/// Whether the split-ladder group pipeline is enabled for this boot.
///
/// The group pipeline is opt-in until its GPU gate passes:
/// `EMBER_DENSE_PREFETCH=1` enables it and `EMBER_NO_DENSE_PREFETCH` (the
/// existing A/B control) disables every dense prefetch, including the
/// pre-existing multi-lane one. Neither variable means the base behaviour. The
/// one-lane and same-step prefetches no longer read this switch.
pub(crate) fn dense_prefetch_opt_in() -> bool {
    std::env::var_os("EMBER_NO_DENSE_PREFETCH").is_none()
        && std::env::var_os("EMBER_DENSE_PREFETCH").is_some()
}

/// One action in the steady-state dense drain's launch/wait order.
///
/// The successor launch and the current step's completion wait are independent
/// when the drain reads no device state first: the successor is enqueued on the
/// serving stream behind the current launch, and the wait is on the current
/// launch's event, which the successor cannot satisfy. Issuing the successor
/// first hides its staging behind the current step's device work; issuing it
/// after the wait puts that staging on the device-idle boundary. See
/// [`dense_drain_schedule`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DenseDrainAction {
    /// Stage and enqueue the successor step.
    Prefetch,
    /// Wait for the current step's completion event.
    Wait,
}

/// The drain's successor-launch and wait order.
///
/// `prefetch_first` is false only when the drain must expose device state after
/// the wait before a later launch can overwrite it: a lane with a non-default
/// EOS policy reads the device `request_pending_token` page there, and the
/// logits verifier reads its gather comparison at the same seam. The default
/// dense path has none of those and issues the successor before the wait.
/// Full Engram delivery no longer forces the wait-first order: the consumer
/// event orders the successor's copy, and the launch guard owns the ticket
/// regardless of the order.
pub(crate) fn dense_drain_schedule(prefetch_first: bool) -> [DenseDrainAction; 2] {
    if prefetch_first {
        [DenseDrainAction::Prefetch, DenseDrainAction::Wait]
    } else {
        [DenseDrainAction::Wait, DenseDrainAction::Prefetch]
    }
}

/// The package and lane facts that decide [`dense_drain_schedule`]'s order.
///
/// Kept separate from the `Serving` lookup so the pending-page and verifier
/// rules are testable without a CUDA context.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DenseDrainFacts {
    pub(crate) lanes: usize,
    /// A lane with a non-default EOS policy: the drain reads the device
    /// `request_pending_token` page after the wait to recover a terminal id.
    pub(crate) pending_page_lane: bool,
    /// `EMBER_LOGITS_VERIFY` reads the gather comparison after the wait.
    pub(crate) verify: bool,
    /// Every live lane has a row in the current launch. A new admission or a
    /// group split fails this, and no prefetch may cross that boundary.
    pub(crate) covers: bool,
}

/// Whether the successor launch may be issued before the current step's wait.
pub(crate) fn dense_prefetch_first(facts: &DenseDrainFacts) -> bool {
    facts.lanes > 0 && !facts.pending_page_lane && !facts.verify && facts.covers
}

/// Whether the prefetched successor would need a page the lane does not own.
///
/// `grow_planned_decode_pages` has already run for this boundary, so
/// `lane_pages_needed` is funded; that page covers the step this boundary
/// launches. The successor executes one token later (`lane_committed` is the
/// 0-based position it writes), so its page row is
/// `pages_through(page_tokens, ids + lane_committed + 2)`. The prefetched launch
/// is staged now, before the next boundary grows the table: a boundary where
/// those two counts differ would launch a shorter page row than the successor
/// writes. Exactly those boundaries keep the serial order. This is the growth
/// rule itself, not a heuristic — same position helper, same counters — so the
/// other `page_tokens - 1` steps may prefetch even under a KV pool.
pub(crate) fn pooled_lane_grows_page(live: &[&Live], page_tokens: usize) -> bool {
    let page = page_tokens.max(1);
    live.iter().any(|lane| {
        lane.pool_lease.is_some()
            && !lane.done
            && !lane.stopped
            && !lane.gone
            && lane.failure.is_none()
            && pages_through(
                page,
                lane.ids
                    .len()
                    .saturating_add(lane_committed(lane))
                    .saturating_add(2),
            ) > lane.pages.len()
    })
}

#[cfg(test)]
thread_local! {
    /// Set by the Engram abandon-path test so the successor prefetch fails on
    /// the first host step, after `drain_dense_inflight` has taken the current
    /// launch out of `dense_inflight`. Thread-local because the test harness
    /// gives each test its own thread.
    pub(crate) static FAIL_DENSE_PREFETCH: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// A backend for [`run_dense_schedule`].
///
/// Production drives one through `DenseStepRunner`; tests use a fake that
/// models launches, completion rows and commits. Keeping the order in one free
/// function means the fake executes the production loop rather than a copy of
/// it.
pub(crate) trait DenseScheduleBackend {
    type Launched;
    fn launch(&mut self, group: usize) -> Result<Self::Launched>;
    fn prefetch_successor(&mut self) -> Result<()>;
    fn drain(&mut self, launched: Self::Launched) -> Result<()>;
}

/// Execute one [`dense_step_schedule`] over a backend.
///
/// `groups` is at least one so the schedule's single-group arm is well formed.
pub(crate) fn run_dense_schedule<B: DenseScheduleBackend>(
    backend: &mut B,
    groups: usize,
    prefetch: bool,
    pipeline: bool,
) -> Result<()> {
    let schedule = dense_step_schedule(groups, prefetch, pipeline);
    let mut launched: Vec<Option<B::Launched>> = (0..groups.max(1)).map(|_| None).collect();
    for action in schedule {
        match action {
            DenseStepAction::Launch(group) => launched[group] = Some(backend.launch(group)?),
            DenseStepAction::Prefetch => backend.prefetch_successor()?,
            DenseStepAction::Drain(group) => {
                if let Some(launch) = launched[group].take() {
                    backend.drain(launch)?;
                }
            }
        }
    }
    Ok(())
}

/// Production backend for one dense scheduler step.
///
/// `decode_dense_step` owns a `DenseStepRunner` and calls
/// [`run_dense_schedule`], so the same loop the tests drive with a fake backend
/// is the one that issues production launches and drains.
pub(crate) struct DenseStepRunner<'a> {
    pub(crate) serving: &'a mut Serving,
    pub(crate) live: &'a mut Vec<Live>,
    pub(crate) graph: String,
    pub(crate) trace_step: i64,
    pub(crate) completion_event: bool,
    pub(crate) done: Vec<Live>,
}

impl DenseScheduleBackend for DenseStepRunner<'_> {
    type Launched = (DenseInflight, bool);

    fn launch(&mut self, _group: usize) -> Result<Self::Launched> {
        let sequence = self.serving.submission + 1;
        let refs: Vec<&Live> = self.live.iter().collect();
        self.serving.launch_dense_step(
            &refs,
            &self.graph,
            self.trace_step,
            0,
            sequence,
            false,
            self.completion_event,
        )
    }

    fn prefetch_successor(&mut self) -> Result<()> {
        self.serving
            .prefetch_dense_successors(self.live, self.trace_step + 1)
    }

    fn drain(&mut self, (inflight, pending_input): Self::Launched) -> Result<()> {
        let done =
            self.serving
                .drain_dense_group(inflight, pending_input, self.live, self.trace_step)?;
        self.done.extend(done);
        Ok(())
    }
}

/// One exact-width group whose launch is enqueued but whose rows are not read.
///
/// `lanes` holds the group's live lanes; `keyed` maps each lane's physical
/// request slot to its position in the caller's `slots` vector, so a survivor
/// can be put back by identity, never by position.
pub(crate) struct LaunchedDenseGroup {
    pub(crate) inflight: DenseInflight,
    pub(crate) pending_input: bool,
    pub(crate) lanes: Vec<Live>,
    pub(crate) keyed: Vec<(i64, usize)>,
}

/// Return every lane a split dense step still owns to its caller after an
/// error, and retain every launch it enqueued but never drained.
///
/// The current group may have committed no token, and earlier groups may have
/// launched but not drained; all of their lanes must reach `abandon_wave` so
/// their prefix leases, page leases and permits are released. Their *launches*,
/// however, cannot be proven complete: a pipelined group stages its bytes with
/// `copy_htod_async` and its `Frame` is the source of those queued copies
/// (`DenseInflight.staged`). Dropping the record here frees that frame while the
/// driver may still read it, and returns the group's rows to a graph that can
/// still write them — the rule, and the disposition /3642 names.
/// Each undrained record therefore takes [`Serving::abandon_unproven_launch`]:
/// retained in `retired_launches` for the final leak, its rows' pages withheld
/// by the frozen pool, its Engram ticket cleared without a stream wait.
///
/// The drain that failed already abandoned its own record; this owns the later
/// pipelined groups. The sequential schedule has none (its next group is not
/// launched until the previous drain returns), so the default path retains
/// nothing here.
pub(crate) fn restore_dense_groups(
    serving: &mut Serving,
    slots: &mut [Option<Live>],
    launched: &mut [Option<LaunchedDenseGroup>],
    lanes: Vec<Live>,
    keyed: Vec<(i64, usize)>,
) {
    for (lane, (_, index)) in lanes.into_iter().zip(keyed) {
        slots[index] = Some(lane);
    }
    for pending in launched.iter_mut().filter_map(Option::take) {
        let LaunchedDenseGroup {
            inflight,
            lanes,
            keyed,
            ..
        } = pending;
        serving
            .abandon_unproven_launch(inflight, "a pipelined group was abandoned before its drain");
        for (lane, (_, index)) in lanes.into_iter().zip(keyed) {
            slots[index] = Some(lane);
        }
    }
}

/// Package and boot facts the dense one-step lookahead needs.
///
/// Kept separate from [`Serving::dense_lookahead_refusal`] so the lane-count
/// rule that made a lone active sequence fully serial is testable without a
/// CUDA context. A one-lane wave is a legitimate prefetch: the successor's row
/// fits the same double-buffered completion frame, and its input token is the
/// device pending page, exactly as for a wider wave.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DenseLookaheadFacts {
    pub(crate) lanes: usize,
    pub(crate) has_session: bool,
    pub(crate) logits_dump: bool,
    /// Decode launches the configured policy stages for `lanes` rows. The
    /// successor launch must keep the per-token launch count, so this is the
    /// policy's count (`cover`/`padded` stage one; `batched` stages the
    /// exact-width ladder; `per-lane` stages one per lane).
    pub(crate) groups: usize,
    pub(crate) logprob_lane: bool,
    pub(crate) grammar_lane: bool,
    pub(crate) mtp_lane: bool,
    pub(crate) graph_contract: bool,
    pub(crate) frames: Option<usize>,
    pub(crate) frame_index: bool,
    pub(crate) pending_state_view: bool,
    pub(crate) consumes_pending_page: bool,
    pub(crate) hosts_pending_input: bool,
    /// A continuous join is pending or prefilling in this world. The join's
    /// prefill stages the same row/state inputs a prefetched decode step reads
    /// on the device, so the two must never overlap.
    pub(crate) join_active: bool,
}

/// The first fact that rules out a prefetched dense step, or `None` when the
/// step may enqueue its successor before it drains.
///
/// A lone lane is a legitimate prefetch: the successor's row fits the other
/// completion frame and its input token is the device pending page, so the
/// one-lane case has no companion-lane requirement. The
/// remaining requirements are the package facts the prefetch actually needs: a
/// device pending-token view whose graph kind consumes the pending page, a
/// double-buffered completion table and no lane state that is predicted
/// host-side.
pub(crate) fn dense_lookahead_verdict(facts: &DenseLookaheadFacts) -> Option<&'static str> {
    if facts.lanes == 0 {
        return Some("no live lane");
    }
    if facts.join_active {
        return Some("a continuous join is pending or prefilling");
    }
    // History: a boot-level `mtp` fact used to refuse here. It predates the
    // arm policy — the era when `--mtp` meant every step ran the speculative
    // runner. Under `mtp_serve::DenseFallbackPolicy` (`reason=multi-lane` /
    // `measured-dense`) an `--mtp` boot's dense wave is dense-prefilled lanes
    // with `lane.mtp == None` on the same `decodeN` graphs, so the boot flag
    // is not a fact the prefetch reads; the refusal killed the successor
    // prefetch on every step of an `--mtp` boot: 0/42216
    // `(prefetch)` step lines, C8-C32 -22.9..-31.8% steps). The per-lane
    // `mtp_lane` refusal below still refuses a lane with a sidecar, and
    // `decode_step_ready` drains any armed successor before a speculative
    // wave can launch over it.
    if !facts.has_session {
        return Some("no CUDA session");
    }
    if facts.logits_dump {
        return Some("the logits dump reads the stream");
    }
    if facts.groups > 1 {
        return Some("the decode policy stages more than one launch");
    }
    if facts.logprob_lane {
        return Some("a lane requests logprobs");
    }
    if facts.grammar_lane {
        return Some("a lane has a grammar");
    }
    if facts.mtp_lane {
        return Some("a lane has an MTP sidecar");
    }
    if !facts.graph_contract {
        return Some("the graph has no contract");
    }
    let Some(frames) = facts.frames else {
        return Some("no completion_records layout");
    };
    if frames < 2 {
        return Some("the completion table has one frame");
    }
    if !facts.frame_index {
        return Some("no frame_index buffer");
    }
    if !facts.pending_state_view {
        return Some("the decode graph has no pending-token state view");
    }
    if !facts.consumes_pending_page {
        return Some("the decode graph does not consume the pending page");
    }
    if facts.hosts_pending_input {
        return Some("the decode graph hosts the pending token as an input");
    }
    None
}

/// Whether the boundary may fence the armed successor before the join
/// rendezvous.
///
/// `join_active` is a rank-local sample: the wave loop reads this rank's
/// `joining` vector and the front's live `WorldAdmission::pending_joins()`
/// counter before the blocking boundary call, so the front's announcement can
/// land on one rank first. The fence it gates discards the armed successor,
/// and a launch discarded while a live lane reads it leaves the device pending
/// page naming the discarded step's token; the sibling seam
/// (`prefill_joiner_turns`) refuses exactly that and keeps the join waiting one
/// step instead. The live set is the plan's, so a boundary with a lane keeps
/// the launch on every rank; only an empty live set may drop it, and a rank
/// with no lane cannot launch the synchronous entry that would shift the
/// world's gate.
pub(crate) fn boundary_fences_join(join_active: bool, inflight: bool, lives: usize) -> bool {
    join_active && inflight && lives == 0
}

/// Decode steps a boundary runs after its prefill turns.
///
/// The plan carries the share's count. A boundary whose planned turn list the
/// prefetch guard deferred launched no rung, so the share has no rung to price:
/// it keeps the pre-change one step. A plan with no joining lane (no work) is
/// one step as well.
pub(crate) fn boundary_decode_steps(
    work: Option<&crate::launch_plan::StepWork>,
    prefill_deferred: bool,
) -> u64 {
    work.map_or(1, |work| {
        if prefill_deferred {
            1
        } else {
            work.decode_steps.max(1)
        }
    })
}

/// The lane's committed position past its prompt, in tokens.
///
/// A dense lane publishes at most one token per step, so `steps` is the
/// position. A speculative lane advances `steps` once per round and commits up
/// to the catalogue width per round, so its committed position is `generated`
/// a restored lane's first round has
/// neither yet.
pub(crate) fn lane_committed(lane: &Live) -> usize {
    if lane.mtp.is_some() {
        (lane.steps as usize).max(lane.generated)
    } else {
        lane.steps as usize
    }
}
