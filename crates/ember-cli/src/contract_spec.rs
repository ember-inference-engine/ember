//! Whether a speculative graph's next host frame is fixed before the round
//! commits.
//!
//! The host-boundary redesign stages round N+1's frame while round N runs on
//! the device; this probe decides whether a package's frame is the same bytes
//! for every acceptance outcome, which is what makes that order sound.

use anyhow::Result;

use ember_core::{Frame, LoadPlan};

use crate::contract_stage::{
    speculative_batch, speculative_round, PackageContracts, Report, SpecStageLane,
};

/// Whether a speculative graph's next host frame depends on the accepted count
/// of the round before it.
///
/// The host-boundary redesign stages round N+1's frame while round N runs on
/// the device. That is only sound when every byte of that frame is fixed before
/// N commits: the lane's committed position (`consumed`) and pending token are
/// the two values the commit advances, so a graph that binds either of them
/// makes the staged frame stale before it launches. The check builds the frame
/// three times — the base outcome, the widest accepted count, and a different
/// pending token — and compares every staged write. A package that binds no
/// counter answers [`SpecFrameOutcome::Independent`]; the serving boot keeps
/// today's post-sync order for any other answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpecFrameOutcome {
    /// Every staged byte is the same for every acceptance outcome.
    Independent,
    /// The graph binds the committed position, so the frame moves with the
    /// accepted count.
    BindsConsumed,
    /// The graph binds the pending token, so the frame moves with the sample.
    BindsPending,
}

/// The staged bytes of one speculative frame in a stable order, with a
/// length-only write (which the enqueue path turns into a zero fill) compared
/// as the zero bytes it means. Retained under `#[cfg(test)]` as the reference
/// oracle for [`frames_writes_equal`].
#[cfg(test)]
fn canonical_spec_writes(frame: &Frame) -> Vec<(String, u64, usize, Vec<u8>)> {
    let mut writes: Vec<(String, u64, usize, Vec<u8>)> = frame
        .writes
        .iter()
        .map(|write| {
            let bytes = write.data.clone().unwrap_or_else(|| vec![0u8; write.len]);
            (write.buffer.clone(), write.offset, write.len, bytes)
        })
        .collect();
    writes.sort_by(|left, right| (&left.0, left.1, left.2).cmp(&(&right.0, right.1, right.2)));
    writes
}

/// Zero-copy payload equality for two [`ember_core::FrameWrite`] records,
/// treating a length-only (`data: None`) write as `len` zero bytes without
/// allocating a zero buffer or cloning `data`.
#[inline]
fn write_bytes_equal(a: &ember_core::FrameWrite, b: &ember_core::FrameWrite) -> bool {
    match (a.data.as_deref(), b.data.as_deref()) {
        (Some(x), Some(y)) => x == y,
        (None, None) => a.len == b.len,
        (Some(x), None) => x.len() == b.len && x.iter().all(|&byte| byte == 0),
        (None, Some(y)) => y.len() == a.len && y.iter().all(|&byte| byte == 0),
    }
}

/// Canonical sort key for a [`ember_core::FrameWrite`], matching the reference
/// order of `canonical_spec_writes`.
#[inline]
fn write_key(write: &ember_core::FrameWrite) -> (&str, u64, usize) {
    (write.buffer.as_str(), write.offset, write.len)
}

/// Compare two speculative frames' staged writes without cloning `buffer`,
/// cloning `data`, or materializing zero-fill buffers.
///
/// Exact semantic equivalence to `canonical_spec_writes(a) == canonical_spec_writes(b)`:
/// - Fast path: when both frames emit the exact same sequence of
///   `(buffer, offset, len)` keys (true whenever both come from the same
///   deterministic staging plan), any stable sort keyed solely on those keys
///   applies the identical permutation to both frames, so index-wise payload
///   comparison is both necessary and sufficient with zero allocations.
/// - Slow path: falls back to stably sorting index vectors by `(buffer, offset, len)`
///   and comparing payloads by reference.
pub(crate) fn frames_writes_equal(a: &Frame, b: &Frame) -> bool {
    let n = a.writes.len();
    if n != b.writes.len() {
        return false;
    }
    let keys_aligned = a
        .writes
        .iter()
        .zip(&b.writes)
        .all(|(wa, wb)| write_key(wa) == write_key(wb));
    if keys_aligned {
        return a
            .writes
            .iter()
            .zip(&b.writes)
            .all(|(wa, wb)| write_bytes_equal(wa, wb));
    }
    let mut idx_a: Vec<usize> = (0..n).collect();
    let mut idx_b: Vec<usize> = (0..n).collect();
    idx_a.sort_by(|&i, &j| write_key(&a.writes[i]).cmp(&write_key(&a.writes[j])));
    idx_b.sort_by(|&i, &j| write_key(&b.writes[i]).cmp(&write_key(&b.writes[j])));
    idx_a.into_iter().zip(idx_b).all(|(ia, ib)| {
        let wa = &a.writes[ia];
        let wb = &b.writes[ib];
        write_key(wa) == write_key(wb) && write_bytes_equal(wa, wb)
    })
}

/// Build one speculative frame three times and report whether the accepted
/// count or the pending token reaches a staged byte.
///
/// `lane.consumed` is the pre-round position and `lane.length` the widest
/// accepted count this plan reserved, so the three builds cover the outcome
/// envelope the device can report: base, `consumed + length`, and the pending
/// token one past the base. The graph, sequence, pages and reserved length are
/// identical across the builds; only the two counters move.
pub fn speculative_frame_outcome_independence(
    pkg: &PackageContracts,
    plan: &LoadPlan,
    graph: &str,
    lane: SpecStageLane<'_>,
    seq: i64,
    budget: u32,
    sampling: &ember_core::stage::Sampling,
    eos: &[u32],
    execution_rows: u64,
) -> Result<SpecFrameOutcome> {
    let build = |consumed: i64, pending: i64| -> Result<Frame> {
        let mut probe = lane;
        probe.consumed = consumed;
        probe.pending = pending;
        speculative_round(
            pkg,
            plan,
            graph,
            probe,
            seq,
            budget,
            sampling,
            eos,
            execution_rows,
        )
        .map(|(frame, _)| frame)
    };
    let base = build(lane.consumed, lane.pending)?;
    let same_widest = {
        let widest = build(widest_consumed(&lane), lane.pending)?;
        frames_writes_equal(&base, &widest)
    };
    let same_pending = {
        let pending = build(lane.consumed, next_pending(lane.pending))?;
        frames_writes_equal(&base, &pending)
    };
    Ok(verdict(same_widest, same_pending))
}

/// Probe a slice of `(graph_name, width, execution_rows)` boot-catalog specs
/// using up to `max_workers` scoped threads, returning verdicts in exact input
/// order.
pub(crate) fn probe_spec_graphs_parallel(
    pkg: &PackageContracts,
    plan: &LoadPlan,
    eos: &[u32],
    pages: &[i32],
    graphs: &[(&str, usize, u64)],
    max_workers: usize,
) -> Vec<Result<SpecFrameOutcome>> {
    if graphs.is_empty() {
        return Vec::new();
    }
    let sampling = ember_core::stage::Sampling::default();
    let probe_one = |(name, width, execution_rows): (&str, usize, u64)| {
        let lane = SpecStageLane {
            row: 0,
            slot: 0,
            state_slot: 1,
            generation: 1,
            consumed: 0,
            length: width.max(1),
            pending: 1,
            pages,
            seed: 0,
            top_k: 1,
            eos_count: 0,
        };
        speculative_frame_outcome_independence(
            pkg,
            plan,
            name,
            lane,
            1,
            16,
            &sampling,
            eos,
            execution_rows,
        )
    };
    let workers = max_workers.clamp(1, 8).min(graphs.len());
    if workers <= 1 {
        return graphs.iter().copied().map(probe_one).collect();
    }
    let next_idx = std::sync::atomic::AtomicUsize::new(0);
    let slots: Vec<std::sync::Mutex<Option<Result<SpecFrameOutcome>>>> = (0..graphs.len())
        .map(|_| std::sync::Mutex::new(None))
        .collect();
    std::thread::scope(|scope| {
        let run_worker = || loop {
            let idx = next_idx.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if idx >= graphs.len() {
                break;
            }
            let res = probe_one(graphs[idx]);
            *slots[idx]
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(res);
        };
        for _ in 1..workers {
            scope.spawn(run_worker);
        }
        run_worker();
    });
    slots
        .into_iter()
        .map(|slot| {
            slot.into_inner()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .expect("every spec probe slot completed")
        })
        .collect()
}

/// The committed position after the widest accepted count this plan reserved.
fn widest_consumed(lane: &SpecStageLane<'_>) -> i64 {
    lane.consumed
        .saturating_add(i64::try_from(lane.length.max(1)).unwrap_or(i64::MAX))
}

/// A pending token other than `pending`.
fn next_pending(pending: i64) -> i64 {
    if pending >= 0 {
        pending.saturating_add(1)
    } else {
        1
    }
}

fn verdict(same_widest: bool, same_pending: bool) -> SpecFrameOutcome {
    if !same_widest {
        SpecFrameOutcome::BindsConsumed
    } else if !same_pending {
        SpecFrameOutcome::BindsPending
    } else {
        SpecFrameOutcome::Independent
    }
}

/// Every argument of one speculative wave build that is not fixed for the
/// boot. The package, load plan and stop ids are; with them,
/// [`speculative_batch`] is a function of exactly these.
#[derive(Clone, Copy, Debug)]
pub struct SpecWaveInputs<'a> {
    pub graph: &'a str,
    pub lanes: &'a [SpecStageLane<'a>],
    pub seq: i64,
    pub budget: u32,
    pub sampling: &'a ember_core::stage::Sampling,
    pub execution_rows: u64,
}

impl SpecWaveInputs<'_> {
    /// Stage this wave with `lanes` in place of [`Self::lanes`].
    pub fn build_with(
        &self,
        pkg: &PackageContracts,
        plan: &LoadPlan,
        eos: &[u32],
        lanes: &[SpecStageLane<'_>],
    ) -> Result<(Frame, Report)> {
        speculative_batch(
            pkg,
            plan,
            self.graph,
            lanes,
            self.seq,
            self.budget,
            self.sampling,
            eos,
            self.execution_rows,
        )
    }

    #[cfg(test)]
    pub fn build(
        &self,
        pkg: &PackageContracts,
        plan: &LoadPlan,
        eos: &[u32],
    ) -> Result<(Frame, Report)> {
        self.build_with(pkg, plan, eos, self.lanes)
    }

    /// Stage this wave while skipping unconstrained `sampling_grammar_mask`
    /// rows for physical slots already confirmed resident (`skip_masks` bit
    /// `s` for slot `s < 512`). Passing `SlotMask::EMPTY` is byte-identical
    /// to [`Self::build`].
    pub(crate) fn build_with_resident_masks(
        &self,
        pkg: &PackageContracts,
        plan: &LoadPlan,
        eos: &[u32],
        skip_masks: ember_core::stage_contract::SlotMask,
    ) -> Result<(Frame, Report)> {
        crate::contract_stage::speculative_batch_with_resident_masks(
            pkg,
            plan,
            self.graph,
            self.lanes,
            self.seq,
            self.budget,
            self.sampling,
            eos,
            self.execution_rows,
            skip_masks,
        )
    }
}

/// [`speculative_frame_outcome_independence`] for a packed wave: the three
/// builds move every lane's counters together, to the widest accepted count
/// and to another pending token.
pub fn speculative_batch_outcome_independence(
    pkg: &PackageContracts,
    plan: &LoadPlan,
    eos: &[u32],
    wave: &SpecWaveInputs<'_>,
) -> Result<SpecFrameOutcome> {
    let (base, _) = wave.build_with(pkg, plan, eos, wave.lanes)?;
    let mut probe_lanes: Vec<SpecStageLane<'_>> = wave.lanes.to_vec();
    for lane in &mut probe_lanes {
        lane.consumed = widest_consumed(lane);
    }
    let same_widest = {
        let (widest, _) = wave.build_with(pkg, plan, eos, &probe_lanes)?;
        frames_writes_equal(&base, &widest)
    };
    for (dst, src) in probe_lanes.iter_mut().zip(wave.lanes) {
        dst.consumed = src.consumed;
        dst.pending = next_pending(src.pending);
    }
    let same_pending = {
        let (pending, _) = wave.build_with(pkg, plan, eos, &probe_lanes)?;
        frames_writes_equal(&base, &pending)
    };
    Ok(verdict(same_widest, same_pending))
}

/// The bytes-determining inputs of one speculative wave frame except the two
/// outcome counters (`consumed`, `pending`), owned.
///
/// [`SpecWaveInputs`] is everything a build reads beyond the boot, so two
/// waves with equal keys differ at most in the counters; for a graph whose
/// [`speculative_batch_outcome_independence`] is
/// [`SpecFrameOutcome::Independent`] they stage the same bytes. The row
/// destructuring is exhaustive: a new [`SpecStageLane`] field does not compile
/// until it is keyed or named as a counter.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SpecFrameKey {
    graph: String,
    seq: i64,
    budget: u32,
    sampling: ember_core::stage::Sampling,
    execution_rows: u64,
    rows: Vec<SpecKeyRow>,
    /// Flat contiguous page buffer shared by every row in [`Self::rows`],
    /// eliminating `lanes.len()` per-round heap `Vec<i32>` allocations and
    /// keeping key comparisons sequential in L1 cache.
    pages_flat: Vec<i32>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct SpecKeyRow {
    row: usize,
    slot: i64,
    state_slot: i64,
    generation: i64,
    length: usize,
    pages_start: usize,
    pages_len: usize,
    seed: u64,
    top_k: i32,
    eos_count: usize,
}

impl SpecKeyRow {
    #[inline]
    fn same(&self, lane: &SpecStageLane<'_>, pages_flat: &[i32]) -> bool {
        let SpecStageLane {
            row,
            slot,
            state_slot,
            generation,
            consumed: _,
            length,
            pending: _,
            pages,
            seed,
            top_k,
            eos_count,
        } = *lane;
        self.row == row
            && self.slot == slot
            && self.state_slot == state_slot
            && self.generation == generation
            && self.length == length
            && self.pages_len == pages.len()
            && self.seed == seed
            && self.top_k == top_k
            && self.eos_count == eos_count
            && &pages_flat[self.pages_start..self.pages_start + self.pages_len] == pages
    }
}

impl SpecFrameKey {
    #[cfg(test)]
    #[must_use]
    pub fn new(wave: &SpecWaveInputs<'_>) -> Self {
        let mut key = Self::default();
        key.update_from(wave);
        key
    }

    /// Overwrite this key in place from `wave`, reusing existing `graph`,
    /// `rows`, and `pages_flat` capacities with zero heap allocations on
    /// steady-state rounds.
    pub fn update_from(&mut self, wave: &SpecWaveInputs<'_>) {
        self.graph.clear();
        self.graph.push_str(wave.graph);
        self.seq = wave.seq;
        self.budget = wave.budget;
        self.sampling.clone_from(wave.sampling);
        self.execution_rows = wave.execution_rows;
        self.rows.clear();
        self.pages_flat.clear();
        let total_pages: usize = wave.lanes.iter().map(|l| l.pages.len()).sum();
        self.rows.reserve(wave.lanes.len());
        self.pages_flat.reserve(total_pages);
        for lane in wave.lanes {
            let SpecStageLane {
                row,
                slot,
                state_slot,
                generation,
                consumed: _,
                length,
                pending: _,
                pages,
                seed,
                top_k,
                eos_count,
            } = *lane;
            let pages_start = self.pages_flat.len();
            self.pages_flat.extend_from_slice(pages);
            self.rows.push(SpecKeyRow {
                row,
                slot,
                state_slot,
                generation,
                length,
                pages_start,
                pages_len: pages.len(),
                seed,
                top_k,
                eos_count,
            });
        }
    }

    /// Whether `wave` has this key, compared in place.
    #[must_use]
    pub fn matches(&self, wave: &SpecWaveInputs<'_>) -> bool {
        self.graph == wave.graph
            && self.seq == wave.seq
            && self.budget == wave.budget
            && self.execution_rows == wave.execution_rows
            && self.sampling == *wave.sampling
            && self.rows.len() == wave.lanes.len()
            && self
                .rows
                .iter()
                .zip(wave.lanes)
                .all(|(row, lane)| row.same(lane, &self.pages_flat))
    }
}

/// The measured gb202 contracts and load plan for crate-root tests.
///
/// This is the fixture the contract and serving seams use; it stays here so
/// `contract_stage`'s test helper keeps its own module's visibility.
#[cfg(test)]
pub(crate) fn measured_gb202() -> (PackageContracts, LoadPlan) {
    use ember_core::Metadata;

    let raw: &'static [u8] = include_bytes!("../../../fixtures/gb202-manifest.bin");
    let meta = Metadata::parse(raw, u64::MAX).expect("gb202 manifest");
    let model = meta.model_contract().expect("model contract");
    let dir = meta.directory().expect("directory");
    let plan = LoadPlan::build(&dir).expect("load plan");
    let pkg = PackageContracts {
        path: std::path::PathBuf::from("gb202"),
        model,
        frontend: Default::default(),
        max_sequence_tokens: 0,
        serving_page_tokens: 0,
        serving_concurrency: 0,
        serving_model_id: String::new(),
        serving_snapshots: 0,
        prefill_chunk_size: 0,
    };
    (pkg, plan)
}

/// [`measured_gb202`] with its measured four-row graph reshaped into the
/// ABI-6 packed family once per name in `names`: eight state rows per
/// request, a device prefix-limit input in place of `query_lengths`, and one
/// page-table region.
#[cfg(test)]
pub(crate) fn measured_packed_gb202(names: &[&str]) -> (PackageContracts, LoadPlan) {
    let (mut pkg, mut plan) = measured_gb202();
    let mut spec = pkg
        .model
        .graphs
        .iter()
        .find(|graph| graph.name == "speculative4x4")
        .expect("the measured four-row graph")
        .clone();
    spec.inputs.retain(|input| {
        matches!(input.source, 15 | 2 | 3 | 4 | 5 | 6 | 29)
            || (input.source == 14 && input.name == "page_tables")
    });
    let length = spec
        .inputs
        .iter_mut()
        .find(|input| input.name == "query_lengths")
        .expect("the measured shape carries query_lengths");
    length.name = ember_core::contract::SPECULATIVE_PREFIX_LIMIT_BUFFER.to_string();
    length.source = ember_core::contract::SPECULATIVE_PREFIX_LIMIT;
    spec.state_rows_per_request = 8;
    for name in names {
        let mut packed = spec.clone();
        packed.name = (*name).to_string();
        pkg.model.graphs.push(packed);
    }
    pkg.model
        .cache
        .page_tables
        .retain(|view| view.buffer == "page_tables");
    pkg.model.cache.regions = 1;
    let backing = plan
        .allocations
        .first()
        .map(|allocation| allocation.name.clone())
        .expect("the measured plan has a device allocation");
    let capacity = plan.concurrency.max(1);
    plan.buffers.push(ember_core::plan::BufferBinding {
        name: ember_core::contract::SPECULATIVE_PREFIX_LIMIT_BUFFER.to_string(),
        capacity: capacity * 4,
        dtype: "int32".to_string(),
        shape: vec![capacity],
        device: Some(backing),
        offset: Some(0),
        arena_selector: None,
    });
    (pkg, plan)
}

/// Add one host-staged counter binding, a submission row as wide as the
/// package's request capacity, to a measured speculative graph. The probe
/// must name the counter rather than call the frame outcome-independent.
#[cfg(test)]
pub(crate) fn bind_counter(
    pkg: &mut PackageContracts,
    plan: &mut LoadPlan,
    graph: &str,
    name: &str,
    source: u64,
) {
    let rows = plan.concurrency.max(8);
    let device = plan
        .allocations
        .first()
        .map(|allocation| allocation.name.clone())
        .expect("the measured plan maps a device allocation");
    plan.buffers.push(ember_core::plan::BufferBinding {
        name: name.to_string(),
        capacity: 8 * rows,
        dtype: "int64".to_string(),
        shape: vec![rows],
        device: Some(device),
        offset: Some(0),
        arena_selector: None,
    });
    let contract = pkg
        .model
        .graphs
        .iter_mut()
        .find(|contract| contract.name == graph)
        .expect("the probed graph exists");
    contract.inputs.push(ember_core::ContractInput {
        name: name.to_string(),
        source,
        indexing: ember_core::stage_contract::indexing::SUBMISSION_ROW,
        value_offset: 0,
        padding: -1,
        tensor: None,
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::contract_stage::kind;

    /// The widest speculative graph gb202 declares, used by the frame-outcome
    /// probe: the graph the one-lane C1 cell settles on after calibration.
    fn a_wide_speculative_graph(pkg: &PackageContracts) -> (String, usize) {
        let (name, width) = pkg
            .model
            .graphs
            .iter()
            .filter(|graph| graph.kind == kind::SPECULATIVE)
            .filter_map(|graph| {
                let spec = ember_core::mtp::SpecGraph::from_name(&graph.name)?;
                (spec.width > 1).then_some((graph.name.clone(), spec.width))
            })
            .max_by_key(|(_, width)| *width)
            .expect("gb202 declares a wide speculative graph");
        (name, width)
    }

    fn spec_probe_lane<'a>(pages: &'a [i32], width: usize) -> SpecStageLane<'a> {
        SpecStageLane {
            row: 0,
            slot: 0,
            state_slot: 1,
            generation: 3,
            consumed: 40,
            length: width,
            pending: 700,
            pages,
            seed: 0,
            top_k: 20,
            eos_count: 0,
        }
    }

    /// The three-build probe: the measured package's next speculative frame is
    /// the same bytes for every acceptance outcome, because its captured graph
    /// binds neither the committed position nor the pending token. This is what
    /// lets the host build round N+1 while round N is on the device.
    #[test]
    fn the_next_frame_is_outcome_independent() {
        let (pkg, plan) = measured_gb202();
        let (graph, width) = a_wide_speculative_graph(&pkg);
        let pages = [1i32, 2, 3];
        let outcome = speculative_frame_outcome_independence(
            &pkg,
            &plan,
            &graph,
            spec_probe_lane(&pages, width),
            9,
            16,
            &ember_core::stage::Sampling::default(),
            &[248044],
            8,
        )
        .expect("the probe stages the measured package");
        assert_eq!(
            outcome,
            SpecFrameOutcome::Independent,
            "{graph}: a staged next frame must not read the outcome counters"
        );
    }

    /// The serving boot probes every captured graph with a page window as wide
    /// as the package's page-table row. Every gb202 graph must stage (no
    /// skipped `page_tables`) and answer independent; an empty window would
    /// silently mark the whole catalogue unprobed and disable the redesign.
    #[test]
    fn the_boot_probe_enables_every_measured_speculative_graph() {
        let (pkg, plan) = measured_gb202();
        let page_row = plan
            .buffers
            .iter()
            .find(|buffer| buffer.name == "page_tables")
            .and_then(|buffer| buffer.shape.get(1).copied())
            .unwrap_or(1) as usize;
        let pages = vec![1i32; page_row.max(1)];
        let mut probed = 0usize;
        for graph in &pkg.model.graphs {
            let Some(spec) = ember_core::mtp::SpecGraph::from_name(&graph.name) else {
                continue;
            };
            let outcome = speculative_frame_outcome_independence(
                &pkg,
                &plan,
                &graph.name,
                spec_probe_lane(&pages, spec.width.max(1)),
                9,
                16,
                &ember_core::stage::Sampling::default(),
                &[248044],
                8,
            )
            .unwrap_or_else(|error| panic!("{}: {error:#}", graph.name));
            assert_eq!(
                outcome,
                SpecFrameOutcome::Independent,
                "{}: the boot would keep the post-sync order",
                graph.name
            );
            probed += 1;
        }
        assert!(probed > 0, "gb202 declares speculative graphs");
    }

    #[test]
    fn a_graph_that_binds_the_committed_position_is_not_outcome_independent() {
        let (mut pkg, mut plan) = measured_gb202();
        let (graph, width) = a_wide_speculative_graph(&pkg);
        bind_counter(&mut pkg, &mut plan, &graph, "consumed_tokens", 19);
        let pages = [1i32, 2, 3];
        let outcome = speculative_frame_outcome_independence(
            &pkg,
            &plan,
            &graph,
            spec_probe_lane(&pages, width),
            9,
            16,
            &ember_core::stage::Sampling::default(),
            &[248044],
            8,
        )
        .expect("the probe stages the added binding");
        assert_eq!(
            outcome,
            SpecFrameOutcome::BindsConsumed,
            "the consumed counter reaches a staged byte"
        );
    }

    #[test]
    fn a_graph_that_binds_the_pending_token_is_not_outcome_independent() {
        let (mut pkg, mut plan) = measured_gb202();
        let (graph, width) = a_wide_speculative_graph(&pkg);
        bind_counter(&mut pkg, &mut plan, &graph, "pending_token_ids", 8);
        let pages = [1i32, 2, 3];
        let outcome = speculative_frame_outcome_independence(
            &pkg,
            &plan,
            &graph,
            spec_probe_lane(&pages, width),
            9,
            16,
            &ember_core::stage::Sampling::default(),
            &[248044],
            8,
        )
        .expect("the probe stages the added binding");
        assert_eq!(
            outcome,
            SpecFrameOutcome::BindsPending,
            "the pending token reaches a staged byte"
        );
    }

    const PACKED: &str = "packed-speculative4x8-drafts7-tokens32";
    const OTHER_PACKED: &str = "packed-speculative4x8-drafts7-tokens25";

    /// A four-lane packed wave at permuted physical slots with distinct
    /// ceilings, seeds and top-k; only the outcome counters are arguments.
    fn packed_lanes(
        pages: &[Vec<i32>; 4],
        consumed: [i64; 4],
        pending: [i64; 4],
    ) -> Vec<SpecStageLane<'_>> {
        let slots = [2i64, 0, 3, 1];
        (0..4)
            .map(|index| SpecStageLane {
                row: index,
                slot: slots[index],
                state_slot: crate::contract_stage::speculative_state_slot(slots[index], 8),
                generation: 3 + index as i64,
                consumed: consumed[index],
                length: [8, 6, 4, 8][index],
                pending: pending[index],
                pages: &pages[index],
                seed: 11 * (index as u64 + 1),
                top_k: 20 + 10 * index as i32,
                eos_count: 1,
            })
            .collect()
    }

    fn packed_wave<'a>(
        lanes: &'a [SpecStageLane<'a>],
        sampling: &'a ember_core::stage::Sampling,
    ) -> SpecWaveInputs<'a> {
        SpecWaveInputs {
            graph: PACKED,
            lanes,
            seq: 9,
            budget: 64,
            sampling,
            execution_rows: 8,
        }
    }

    fn pages() -> [Vec<i32>; 4] {
        [vec![3, 4], vec![7], vec![5, 6], vec![8]]
    }

    const BEFORE_CONSUMED: [i64; 4] = [40, 51, 62, 73];
    const BEFORE_PENDING: [i64; 4] = [700, 701, 702, 703];

    /// The window builds round k+1's frame from round k's pre-commit lanes;
    /// the boundary's inputs are the committed lanes, every position and
    /// pending token moved by a different accepted count. Their keys are
    /// equal, and the window frame and report are the committed wave's.
    #[test]
    fn a_window_frame_with_the_committed_wave_s_key_is_its_frame() {
        let (pkg, plan) = measured_packed_gb202(&[PACKED]);
        let pages = pages();
        let sampling = ember_core::stage::Sampling::default();
        let before = packed_lanes(&pages, BEFORE_CONSUMED, BEFORE_PENDING);
        let committed = packed_lanes(&pages, [43, 59, 63, 78], [901, 17, 4402, -1]);
        let window = packed_wave(&before, &sampling);
        let boundary = packed_wave(&committed, &sampling);
        assert_eq!(
            speculative_batch_outcome_independence(&pkg, &plan, &[248044], &window)
                .expect("the probe stages the packed wave"),
            SpecFrameOutcome::Independent,
        );
        assert!(SpecFrameKey::new(&window).matches(&boundary));
        assert_eq!(SpecFrameKey::new(&window), SpecFrameKey::new(&boundary));
        let (window_frame, window_report) = window
            .build(&pkg, &plan, &[248044])
            .expect("the window stages");
        let (frame, report) = boundary
            .build(&pkg, &plan, &[248044])
            .expect("the boundary stages");
        assert!(!frame.writes.is_empty());
        assert_eq!(
            canonical_spec_writes(&window_frame),
            canonical_spec_writes(&frame)
        );
        assert_eq!(format!("{window_report:?}"), format!("{report:?}"));
    }

    /// Every input a build reads besides the counters is keyed: moving any
    /// one of them misses the window frame.
    #[test]
    fn a_moved_keyed_input_misses_the_window_frame() {
        let pages = pages();
        let sampling = ember_core::stage::Sampling::default();
        let before = packed_lanes(&pages, BEFORE_CONSUMED, BEFORE_PENDING);
        let key = SpecFrameKey::new(&packed_wave(&before, &sampling));
        let grown = vec![7, 9];
        let rows: [(&str, fn(&mut SpecStageLane<'_>)); 8] = [
            ("row", |lane| lane.row = 3),
            ("slot", |lane| lane.slot = 5),
            ("state_slot", |lane| lane.state_slot += 1),
            ("generation", |lane| lane.generation += 1),
            ("length", |lane| lane.length -= 1),
            ("seed", |lane| lane.seed += 1),
            ("top_k", |lane| lane.top_k += 1),
            ("eos_count", |lane| lane.eos_count = 0),
        ];
        for (field, change) in rows {
            let mut moved = before.clone();
            change(&mut moved[1]);
            assert!(!key.matches(&packed_wave(&moved, &sampling)), "{field}");
        }
        let mut moved = before.clone();
        moved[1].pages = &grown;
        assert!(!key.matches(&packed_wave(&moved, &sampling)), "pages");
        assert!(
            !key.matches(&packed_wave(&before[..3], &sampling)),
            "a lane fewer"
        );
        let hotter = ember_core::stage::Sampling {
            temperature: sampling.temperature + 0.25,
            ..sampling.clone()
        };
        assert!(!key.matches(&packed_wave(&before, &hotter)), "sampling");
        let wave = packed_wave(&before, &sampling);
        let waves = [
            (
                "graph",
                SpecWaveInputs {
                    graph: OTHER_PACKED,
                    ..wave
                },
            ),
            ("seq", SpecWaveInputs { seq: 10, ..wave }),
            ("budget", SpecWaveInputs { budget: 63, ..wave }),
            (
                "execution_rows",
                SpecWaveInputs {
                    execution_rows: 4,
                    ..wave
                },
            ),
        ];
        for (field, moved) in waves {
            assert!(!key.matches(&moved), "{field}");
        }
    }

    /// A packed graph that binds a counter as a submission row is never staged
    /// in the window: the batch probe names the counter.
    #[test]
    fn a_packed_wave_that_binds_a_counter_is_not_outcome_independent() {
        let pages = pages();
        let sampling = ember_core::stage::Sampling::default();
        let before = packed_lanes(&pages, BEFORE_CONSUMED, BEFORE_PENDING);
        for (name, source, outcome) in [
            ("consumed_tokens", 19, SpecFrameOutcome::BindsConsumed),
            ("pending_token_ids", 8, SpecFrameOutcome::BindsPending),
        ] {
            let (mut pkg, mut plan) = measured_packed_gb202(&[PACKED]);
            bind_counter(&mut pkg, &mut plan, PACKED, name, source);
            assert_eq!(
                speculative_batch_outcome_independence(
                    &pkg,
                    &plan,
                    &[248044],
                    &packed_wave(&before, &sampling),
                )
                .expect("the probe stages the added binding"),
                outcome,
                "{name}"
            );
        }
    }

    #[test]
    fn spec_frame_key_update_from_reuses_backing_and_matches_fresh_new() {
        let mut p = pages();
        let sampling = ember_core::stage::Sampling::default();
        let mut key = SpecFrameKey::default();

        let lanes_a = packed_lanes(&p, BEFORE_CONSUMED, BEFORE_PENDING);
        let wave_a = packed_wave(&lanes_a, &sampling);
        key.update_from(&wave_a);
        assert_eq!(key, SpecFrameKey::new(&wave_a));
        assert!(key.matches(&wave_a));

        // Advancing counters alone still matches.
        let lanes_moved_counters = packed_lanes(
            &p,
            BEFORE_CONSUMED.map(|v| v + 8),
            BEFORE_PENDING.map(|v| v + 1),
        );
        assert!(key.matches(&packed_wave(&lanes_moved_counters, &sampling)));

        // Appending one page on lane 2 mismatches until updated in place.
        let pages_cap_before = key.pages_flat.capacity();
        p[2].push(99);
        let lanes_b = packed_lanes(&p, BEFORE_CONSUMED, BEFORE_PENDING);
        let wave_b = packed_wave(&lanes_b, &sampling);
        assert!(!key.matches(&wave_b));
        key.update_from(&wave_b);
        assert_eq!(key, SpecFrameKey::new(&wave_b));
        assert!(key.matches(&wave_b));

        // Steady-size update reuses existing allocations without growing.
        let cap_after = key.pages_flat.capacity();
        assert!(cap_after >= pages_cap_before);
        let ptr_before = key.pages_flat.as_ptr();
        let rows_ptr_before = key.rows.as_ptr();
        p[1][0] = 777;
        let lanes_c = packed_lanes(&p, BEFORE_CONSUMED, BEFORE_PENDING);
        let wave_c = packed_wave(&lanes_c, &sampling);
        key.update_from(&wave_c);
        assert_eq!(key, SpecFrameKey::new(&wave_c));
        assert_eq!(key.pages_flat.as_ptr(), ptr_before);
        assert_eq!(key.rows.as_ptr(), rows_ptr_before);
    }

    #[test]
    fn frames_writes_equal_matches_canonical_spec_writes_oracle_across_edge_cases() {
        use ember_core::FrameWrite;

        let make_write =
            |buffer: &str, offset: u64, len: usize, data: Option<Vec<u8>>| FrameWrite {
                launch: 0,
                buffer: buffer.to_string(),
                offset,
                alloc: None,
                data,
                len,
                addr: 0,
                synchronous: false,
                stream: None,
            };
        let make_frame = |writes: Vec<FrameWrite>| Frame {
            writes,
            host: Vec::new(),
            launch_streams: Vec::new(),
            launches: 0,
            unresolved: Vec::new(),
        };

        let cases: Vec<(&str, Frame, Frame, bool)> = vec![
            (
                "aligned_identical_and_zero_fill_equivalence",
                make_frame(vec![
                    make_write("b", 16, 4, None),
                    make_write("a", 0, 3, Some(vec![1, 2, 3])),
                ]),
                make_frame(vec![
                    make_write("b", 16, 4, Some(vec![0, 0, 0, 0])),
                    make_write("a", 0, 3, Some(vec![1, 2, 3])),
                ]),
                true,
            ),
            (
                "permuted_order_same_multiset",
                make_frame(vec![
                    make_write("b", 16, 4, None),
                    make_write("a", 0, 3, Some(vec![1, 2, 3])),
                ]),
                make_frame(vec![
                    make_write("a", 0, 3, Some(vec![1, 2, 3])),
                    make_write("b", 16, 4, Some(vec![0, 0, 0, 0])),
                ]),
                true,
            ),
            (
                "none_vs_nonzero_data_differs",
                make_frame(vec![make_write("a", 0, 4, None)]),
                make_frame(vec![make_write("a", 0, 4, Some(vec![0, 0, 1, 0]))]),
                false,
            ),
            (
                "none_vs_short_zero_vec_differs",
                make_frame(vec![make_write("a", 0, 8, None)]),
                make_frame(vec![make_write("a", 0, 8, Some(vec![0; 4]))]),
                false,
            ),
            (
                "tied_keys_preserve_stable_sort_order",
                make_frame(vec![
                    make_write("z", 0, 2, Some(vec![1, 2])),
                    make_write("a", 0, 2, Some(vec![3, 4])),
                    make_write("a", 0, 2, Some(vec![5, 6])),
                ]),
                make_frame(vec![
                    make_write("a", 0, 2, Some(vec![5, 6])),
                    make_write("z", 0, 2, Some(vec![1, 2])),
                    make_write("a", 0, 2, Some(vec![3, 4])),
                ]),
                false,
            ),
            (
                "tied_keys_same_relative_order_permuted_with_other_keys",
                make_frame(vec![
                    make_write("z", 0, 2, Some(vec![1, 2])),
                    make_write("a", 0, 2, Some(vec![3, 4])),
                    make_write("a", 0, 2, Some(vec![5, 6])),
                ]),
                make_frame(vec![
                    make_write("a", 0, 2, Some(vec![3, 4])),
                    make_write("z", 0, 2, Some(vec![1, 2])),
                    make_write("a", 0, 2, Some(vec![5, 6])),
                ]),
                true,
            ),
            (
                "different_counts_differ",
                make_frame(vec![make_write("a", 0, 4, None)]),
                make_frame(vec![
                    make_write("a", 0, 4, None),
                    make_write("b", 0, 4, None),
                ]),
                false,
            ),
            (
                "different_offsets_differ",
                make_frame(vec![make_write("a", 0, 4, None)]),
                make_frame(vec![make_write("a", 4, 4, None)]),
                false,
            ),
        ];

        for (label, a, b, expected) in &cases {
            let oracle = canonical_spec_writes(a) == canonical_spec_writes(b);
            let fast = frames_writes_equal(a, b);
            assert_eq!(oracle, *expected, "oracle mismatch for {label}");
            assert_eq!(fast, oracle, "frames_writes_equal mismatch for {label}");
            assert_eq!(
                frames_writes_equal(b, a),
                oracle,
                "symmetry mismatch for {label}"
            );
        }
    }

    #[test]
    fn probe_spec_graphs_parallel_matches_serial_order_and_errors() {
        let (mut pkg, mut plan) = measured_gb202();
        let mut names: Vec<(String, usize)> = pkg
            .model
            .graphs
            .iter()
            .filter(|g| g.kind == crate::contract_stage::kind::SPECULATIVE)
            .filter_map(|g| {
                ember_core::mtp::SpecGraph::from_name(&g.name)
                    .map(|spec| (g.name.clone(), spec.width.max(1)))
            })
            .collect();
        assert!(
            names.len() >= 3,
            "gb202 fixture has >= 3 speculative graphs"
        );
        let consumed_graph = names[0].0.clone();
        let pending_graph = names[1].0.clone();
        bind_counter(&mut pkg, &mut plan, &consumed_graph, "consumed_tokens", 19);
        bind_counter(&mut pkg, &mut plan, &pending_graph, "pending_token_ids", 8);
        names.push(("missing-speculative-graph".to_string(), 4));

        let specs: Vec<(&str, usize, u64)> = names
            .iter()
            .map(|(name, width)| (name.as_str(), *width, (*width).max(1) as u64))
            .collect();
        let pages = vec![1i32; 64];
        let serial = probe_spec_graphs_parallel(&pkg, &plan, &[248044], &pages, &specs, 1);
        let parallel = probe_spec_graphs_parallel(&pkg, &plan, &[248044], &pages, &specs, 8);
        assert_eq!(serial.len(), parallel.len());
        assert_eq!(
            serial[0].as_ref().ok(),
            Some(&SpecFrameOutcome::BindsConsumed)
        );
        assert_eq!(
            serial[1].as_ref().ok(),
            Some(&SpecFrameOutcome::BindsPending)
        );
        assert_eq!(
            serial[2].as_ref().ok(),
            Some(&SpecFrameOutcome::Independent)
        );
        assert!(serial.last().expect("missing graph").is_err());

        for (i, (s, p)) in serial.iter().zip(&parallel).enumerate() {
            match (s, p) {
                (Ok(sv), Ok(pv)) => assert_eq!(sv, pv, "verdict mismatch at index {i}"),
                (Err(se), Err(pe)) => {
                    assert_eq!(
                        format!("{se:#}"),
                        format!("{pe:#}"),
                        "error mismatch at {i}"
                    )
                }
                _ => panic!("ok/err mismatch at index {i}: serial={s:?}, parallel={p:?}"),
            }
        }
    }
}
