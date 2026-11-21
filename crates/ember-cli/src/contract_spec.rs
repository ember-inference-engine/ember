//! Whether a speculative graph's next host frame is fixed before the round
//! commits.
//!
//! The host-boundary redesign stages round N+1's frame while round N runs on
//! the device; this probe decides whether a package's frame is the same bytes
//! for every acceptance outcome, which is what makes that order sound.

use anyhow::Result;

use ember_core::{Frame, LoadPlan};

use crate::contract_stage::{speculative_round, PackageContracts, SpecStageLane};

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
/// as the zero bytes it means.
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
    let build = |consumed: i64, pending: i64| -> Result<_> {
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
        .map(|(frame, _)| canonical_spec_writes(&frame))
    };
    let base = build(lane.consumed, lane.pending)?;
    let widest = build(
        lane.consumed
            .saturating_add(i64::try_from(lane.length.max(1)).unwrap_or(i64::MAX)),
        lane.pending,
    )?;
    let next_pending = if lane.pending >= 0 {
        lane.pending.saturating_add(1)
    } else {
        1
    };
    let pending = build(lane.consumed, next_pending)?;
    if base != widest {
        return Ok(SpecFrameOutcome::BindsConsumed);
    }
    if base != pending {
        return Ok(SpecFrameOutcome::BindsPending);
    }
    Ok(SpecFrameOutcome::Independent)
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

    /// Add one host-staged counter binding to a measured speculative graph.
    /// The probe must name the counter rather than call the frame
    /// outcome-independent.
    fn bind_counter(
        pkg: &mut PackageContracts,
        plan: &mut LoadPlan,
        graph: &str,
        name: &str,
        source: u64,
    ) {
        let dtype = "int64";
        let device = plan
            .allocations
            .first()
            .map(|allocation| allocation.name.clone())
            .expect("the measured plan maps a device allocation");
        plan.buffers.push(ember_core::plan::BufferBinding {
            name: name.to_string(),
            capacity: 64,
            dtype: dtype.to_string(),
            shape: vec![8],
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
}
