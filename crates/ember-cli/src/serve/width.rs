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
        names.retain(|name| !name.starts_with("snapshot"));
        return (names, windows);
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

/// Stack-backed buffer for declared numeric decode widths (almost every
/// package has <= 16 decode graphs), avoiding per-step `Vec` allocations.
pub(crate) enum DecodeWidthsBuf {
    Stack { data: [usize; 16], len: usize },
    Heap(Vec<usize>),
}

impl DecodeWidthsBuf {
    pub(crate) fn as_slice(&self) -> &[usize] {
        match self {
            Self::Stack { data, len } => &data[..*len],
            Self::Heap(vec) => vec.as_slice(),
        }
    }

    pub(crate) fn as_mut_slice(&mut self) -> &mut [usize] {
        match self {
            Self::Stack { data, len } => &mut data[..*len],
            Self::Heap(vec) => vec.as_mut_slice(),
        }
    }

    pub(crate) fn push(&mut self, value: usize) {
        match self {
            Self::Stack { data, len } if *len < data.len() => {
                data[*len] = value;
                *len += 1;
            }
            Self::Stack { data, len } => {
                let mut vec = Vec::with_capacity(*len + 4);
                vec.extend_from_slice(&data[..*len]);
                vec.push(value);
                *self = Self::Heap(vec);
            }
            Self::Heap(vec) => vec.push(value),
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.as_slice().is_empty()
    }

    pub(crate) fn clone_buf(&self) -> Self {
        match self {
            Self::Stack { data, len } => Self::Stack {
                data: *data,
                len: *len,
            },
            Self::Heap(vec) => Self::Heap(vec.clone()),
        }
    }

    fn sort_desc_dedup(&mut self) {
        match self {
            Self::Stack { data, len } => {
                data[..*len].sort_unstable_by(|a, b| b.cmp(a));
                let mut write = 0usize;
                for read in 0..*len {
                    if write == 0 || data[read] != data[write - 1] {
                        data[write] = data[read];
                        write += 1;
                    }
                }
                *len = write;
            }
            Self::Heap(vec) => {
                vec.sort_unstable_by(|a, b| b.cmp(a));
                vec.dedup();
            }
        }
    }

    pub(crate) fn retain_usable(&mut self, excluded: &DecodeExclusions) {
        match self {
            Self::Stack { data, len } => {
                let mut write = 0usize;
                for read in 0..*len {
                    if !excluded.contains(data[read]) {
                        data[write] = data[read];
                        write += 1;
                    }
                }
                *len = write;
            }
            Self::Heap(vec) => vec.retain(|width| !excluded.contains(*width)),
        }
    }

    pub(crate) fn reverse(&mut self) {
        self.as_mut_slice().reverse();
    }
}

pub(crate) fn collect_decode_widths_desc(model: &ember_core::ModelContract) -> DecodeWidthsBuf {
    let mut buf = DecodeWidthsBuf::Stack {
        data: [0; 16],
        len: 0,
    };
    for g in &model.graphs {
        if let Some(width) = g
            .name
            .strip_prefix("decode")
            .and_then(|n| n.parse::<usize>().ok())
            .filter(|n| *n > 0)
        {
            buf.push(width);
        }
    }
    buf.sort_desc_dedup();
    buf
}

/// Zero-allocation stack-first decomposition of `lanes` using a pre-collected
/// descending slice of usable numeric decode widths.
pub(crate) fn dense_graph_groups_from_usable_desc(
    usable_desc: &[usize],
    lanes: usize,
) -> DecodeWidthsBuf {
    let mut groups = DecodeWidthsBuf::Stack {
        data: [0; 16],
        len: 0,
    };
    if lanes == 0 {
        return groups;
    }
    if usable_desc.is_empty() {
        groups.push(lanes);
        return groups;
    }
    let mut remaining = lanes;
    while remaining > 0 {
        match usable_desc
            .iter()
            .copied()
            .find(|width| *width <= remaining)
        {
            Some(width) => {
                groups.push(width);
                remaining -= width;
            }
            None => {
                groups.push(remaining);
                break;
            }
        }
    }
    groups
}

/// Stack-first counterpart of [`decode_graph_groups_with`] avoiding heap
/// allocation for all standard ladders (`<= 16` launch groups).
pub(crate) fn decode_graph_groups_buf(
    model: &ember_core::ModelContract,
    lanes: usize,
    wave: DecodeWave,
    excluded: &DecodeExclusions,
) -> DecodeWidthsBuf {
    let mut out = DecodeWidthsBuf::Stack {
        data: [0; 16],
        len: 0,
    };
    if lanes == 0 {
        return out;
    }
    if wave.cover() {
        let plan = cover_plan_with(
            model,
            lanes,
            excluded,
            &crate::decode_cover::CoverCosts::new(),
        );
        for launch in plan.as_slice() {
            out.push(launch.width);
        }
        return out;
    }
    if wave.padded() {
        let min_width = model
            .graphs
            .iter()
            .filter_map(|g| {
                g.name
                    .strip_prefix("decode")
                    .and_then(|n| n.parse::<usize>().ok())
                    .filter(|n| *n >= lanes)
            })
            .min();
        out.push(min_width.unwrap_or(lanes));
        return out;
    }
    let mut widths = collect_decode_widths_desc(model);
    if widths.is_empty() {
        out.push(lanes);
        return out;
    }
    widths.retain_usable(excluded);
    dense_graph_groups_from_usable_desc(widths.as_slice(), lanes)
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
    let mut widths = collect_decode_widths_desc(model);
    if widths.is_empty() {
        return vec![lanes];
    }
    widths.retain_usable(excluded);
    let widths = widths.as_slice();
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

/// Allocation-free launch count of [`dense_graph_groups_with`].
fn dense_graph_groups_count_with(
    model: &ember_core::ModelContract,
    lanes: usize,
    excluded: &DecodeExclusions,
) -> usize {
    if lanes == 0 {
        return 0;
    }
    let mut widths = collect_decode_widths_desc(model);
    if widths.is_empty() {
        return 1;
    }
    widths.retain_usable(excluded);
    let widths = widths.as_slice();
    if widths.is_empty() {
        return 1;
    }
    let mut count = 0usize;
    let mut remaining = lanes;
    while remaining > 0 {
        match widths.iter().copied().find(|width| *width <= remaining) {
            Some(width) => {
                count += 1;
                remaining -= width;
            }
            None => {
                count += 1;
                break;
            }
        }
    }
    count
}

/// Zero-allocation stack-first cover plan for `lanes` live rows, priced by `costs`.
pub(crate) fn cover_plan_with(
    model: &ember_core::ModelContract,
    lanes: usize,
    excluded: &DecodeExclusions,
    costs: &crate::decode_cover::CoverCosts,
) -> crate::decode_cover::CoverPlan {
    let mut widths = collect_decode_widths_desc(model);
    if widths.is_empty() {
        return if lanes == 0 {
            crate::decode_cover::CoverPlan::Empty
        } else {
            crate::decode_cover::CoverPlan::Single(crate::decode_cover::CoverLaunch {
                width: lanes,
                live: lanes,
            })
        };
    }
    widths.retain_usable(excluded);
    widths.reverse();
    crate::decode_cover::cover_plan(lanes, widths.as_slice(), costs)
        .unwrap_or(crate::decode_cover::CoverPlan::Empty)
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
    cover_plan_with(model, lanes, excluded, costs).into_vec()
}

/// How many decode launches the configured policy stages for `lanes` rows.
///
/// The dense lookahead's "one graph per step" fact (docs/315 §3.1) is about the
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
        return cover_plan_with(model, lanes, excluded, costs).len().max(1);
    }
    if wave.padded() {
        // `padded` always stages one covering launch, whatever the ladder says.
        return 1;
    }
    dense_graph_groups_count_with(model, lanes, excluded).max(1)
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
    let min_width = model
        .graphs
        .iter()
        .filter_map(|g| {
            g.name
                .strip_prefix("decode")
                .and_then(|n| n.parse::<usize>().ok())
                .filter(|n| *n >= lanes)
        })
        .min();
    match min_width {
        Some(width) => vec![width],
        // Keep the lane count so `decode_graph_for` refuses by name instead of
        // launching a narrower graph.
        None => vec![lanes],
    }
}

/// Borrowed zero-allocation counterpart of [`padded_launch_graph`].
pub(crate) fn padded_launch_graph_name<'a>(
    model: &'a ember_core::ModelContract,
    lanes: usize,
    wave: DecodeWave,
    excluded: &DecodeExclusions,
) -> Option<&'a str> {
    if lanes == 0 {
        return None;
    }
    if wave.padded() {
        return decode_graph_name_for(model, lanes);
    }
    if wave.cover() {
        let plan = cover_plan_with(
            model,
            lanes,
            excluded,
            &crate::decode_cover::CoverCosts::new(),
        );
        let width = plan.as_slice().first()?.width;
        return decode_graph_name_for(model, width);
    }
    let groups = decode_graph_groups_buf(model, lanes, wave, excluded);
    let width = groups.as_slice().first().copied()?;
    decode_graph_name_for(model, width)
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
    padded_launch_graph_name(model, lanes, wave, excluded).map(str::to_owned)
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
/// successor step's launch must not sit behind this step's readback.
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
/// the successor step to be enqueued before this step's drain; it changes only
/// *when* a launch is issued: the graph, the group order and the staged bytes
/// are unchanged.
///
/// One active lane is `groups == 1, prefetch == true`:
/// `Launch(0), Prefetch, Drain(0)`. The successor is enqueued at the same
/// instant as this step's launch, so no wait separates the two; the only wait
/// is the drain, which the successor's device work overlaps. A split ladder is
/// `groups > 1`: `Launch, Drain, Launch, Drain`, so each group's readback
/// completes before the next group is staged.
pub(crate) fn dense_step_schedule(groups: usize, prefetch: bool) -> Vec<DenseStepAction> {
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
    for group in 0..groups {
        out.push(DenseStepAction::Launch(group));
        out.push(DenseStepAction::Drain(group));
    }
    if prefetch {
        out.push(DenseStepAction::Prefetch);
    }
    out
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
/// the wait before a later launch can overwrite it: a gated drain with no
/// `request_pending_token` snapshot reads that page there, and the logits
/// verifier reads its gather comparison at the same seam. A drain that
/// snapshotted the page, and the default dense path, issue the successor
/// before the wait. Full Engram delivery no longer forces the wait-first order:
/// the consumer event orders the successor's copy, and the launch guard owns
/// the ticket regardless of the order.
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
    /// A gated drain with no snapshot of the device `request_pending_token`
    /// page: it must read that page after the wait, before a successor can
    /// overwrite it.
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
#[inline]
pub(crate) fn lane_grows_page(lane: &Live, page: usize) -> bool {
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
}

#[cfg(test)]
pub(crate) fn pooled_lane_grows_page(live: &[&Live], page_tokens: usize) -> bool {
    let page = page_tokens.max(1);
    live.iter().any(|lane| lane_grows_page(lane, page))
}

impl Serving {
    /// R and its successor both write from the currently leased page table.
    /// The ordinary boundary can grow it for R, but not for an already
    /// staged successor. Use the allocator's exact two-step horizon.
    pub(crate) fn pooled_spec_refusal(&self, lane: &Live) -> Option<QueueRefusal> {
        if lane.pool_lease.is_none() {
            return self
                .kv_pool
                .is_some()
                .then_some(QueueRefusal::PooledNoLease);
        }
        if self.lane_pages_needed_for(lane, 2) > lane.pages.len() {
            return Some(QueueRefusal::PooledPage);
        }
        None
    }

    /// The pages a lone pipelined lane's successor still needs that the
    /// device window may fund, or `None` when there is no such deficit.
    ///
    /// The deficit is `lane_pages_needed_for(lane, 2)` over the leased row:
    /// the round in flight at its widest outcome plus the successor's
    /// reservation. Every input is the same on every rank (the row's length,
    /// the committed count, the catalogue width, the boot's hygiene and page
    /// reach), so every rank finds the same deficit. Whether the world can
    /// pay for it is the window board's free count
    /// ([`Self::fund_window_pages`]), never this rank's pool.
    ///
    /// A strict-hygiene boot keeps the serial page boundary: clearing a new
    /// lease fences the serving stream, which would wait out the round in
    /// flight. A row the package's page table cannot extend is the context
    /// end, not a deficit.
    pub(crate) fn window_page_deficit(&self, lane: &Live) -> Option<usize> {
        if self.kv_pool.is_none()
            || lane.pool_lease.is_none()
            || lane.done
            || lane.stopped
            || lane.failure.is_some()
            || self.hygiene == KvHygiene::Strict
        {
            return None;
        }
        let target = self.lane_pages_needed_for(lane, 2);
        if self.page_table_reach != 0 && target as u64 > self.page_table_reach {
            return None;
        }
        Some(target.saturating_sub(lane.pages.len())).filter(|&missing| missing > 0)
    }

    /// [`Self::pooled_spec_refusal`] for a gate whose successor is prepared
    /// in the device window: a page deficit the window can fund is not a
    /// refusal there. The successor's board decides the funding from the
    /// world's free count, and its launch still refuses a row short of the
    /// horizon ([`Self::queued_launch_refusal`]).
    pub(crate) fn pooled_window_refusal(&self, lane: &Live) -> Option<QueueRefusal> {
        match self.pooled_spec_refusal(lane) {
            Some(QueueRefusal::PooledPage) if self.window_page_deficit(lane).is_some() => None,
            refusal => refusal,
        }
    }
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
) -> Result<()> {
    let schedule = dense_step_schedule(groups, prefetch);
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
    pub(crate) graph: std::sync::Arc<str>,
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
/// error.
///
/// The current group may have committed no token; its lanes must reach
/// `abandon_wave` so their prefix leases, page leases and permits are released.
pub(crate) fn restore_dense_groups(
    slots: &mut [Option<Live>],
    lanes: Vec<Live>,
    keyed: Vec<(i64, usize)>,
) {
    for (lane, (_, index)) in lanes.into_iter().zip(keyed) {
        slots[index] = Some(lane);
    }
}

/// Package and boot facts the dense one-step lookahead needs.
///
/// Kept separate from [`Serving::dense_lookahead_refusal`] so the lane-count
/// rule that made a lone active sequence fully serial is testable without a
/// CUDA context. A one-lane wave is a legitimate prefetch: the successor's row
/// fits the same double-buffered completion frame, and its input token is the
/// device pending page, exactly as for a wider wave.
#[cfg(test)]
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
    /// on the device, so the two must never overlap (docs/324 §7).
    pub(crate) join_active: bool,
}

/// The first fact that rules out a prefetched dense step, or `None` when the
/// step may enqueue its successor before it drains.
///
/// A lone lane is a legitimate prefetch: the successor's row fits the other
/// completion frame and its input token is the device pending page, so the
/// one-lane case has no companion-lane requirement (docs/315 §2.1). The
/// remaining requirements are the package facts the prefetch actually needs: a
/// device pending-token view whose graph kind consumes the pending page, a
/// double-buffered completion table and no lane state that is predicted
/// host-side.
#[cfg(test)]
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
    // prefetch on every step of an `--mtp` boot (david/ember#603: 0/42216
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
/// world's gate (the #508 vote-barrier abort).
pub(crate) fn boundary_fences_join(join_active: bool, inflight: bool, lives: usize) -> bool {
    join_active && inflight && lives == 0
}

/// The lane's committed position past its prompt, in tokens.
///
/// A dense lane publishes at most one token per step, so `steps` is the
/// position. A speculative lane advances `steps` once per round and commits up
/// to the catalogue width per round, so its committed position is the maximum
/// of `steps`, `generated`, and `sidecar.lane.consumed - ids.len()` (never
/// just the round count, `docs/442` §4.3, and never regressed when Phase-2c
/// `restore*` resets the post-restore device `generated` counter to `0` while
/// preserving cumulative `consumed`).
pub(crate) fn lane_committed(lane: &Live) -> usize {
    if let Some(sidecar) = lane.mtp.as_ref() {
        (lane.steps as usize)
            .max(lane.generated)
            .max(sidecar.lane.consumed.saturating_sub(lane.ids.len()))
    } else {
        lane.steps as usize
    }
}
