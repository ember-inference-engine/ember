//! Batched decode, prefill and speculative staging. Moved out of
//! `contract_stage.rs` unchanged.
use super::*;
use ember_core::stage_contract::SlotMask;
/// One lane of a batched launch: the request's own slot, state row, position, the
/// token it just sampled and the pages it owns.
///
/// Batching is one launch for every live request, so each of those values has to be
/// staged per row. The row is the lane's physical request slot (`slot`), not its
/// position in this slice: an exact-width sub-wave (8+2) has slots 8,9 and a wave
/// with a finished sibling has slots 0,2. Staging by position would publish into
/// the first sub-wave's rows and leave the real slots stale.
#[derive(Debug, Clone, PartialEq)]
pub struct BatchLane {
    pub slot: i64,
    pub state_slot: i64,
    pub generation: i64,
    pub consumed: i64,
    pub pending: i64,
    /// The token this step consumes: the one the previous step sampled.
    pub tokens: Vec<u32>,
    pub pages: Vec<i32>,
    /// The lane's own resolved sampling and token budget. A decode graph that
    /// binds no sampling input ignores them (the lane's own `init` admission is
    /// what carries its settings); one that binds a shared sampling input cannot
    /// stage them per lane, which `decode_batch` refuses for disagreeing lanes.
    pub sampling: ember_core::stage::Sampling,
    pub budget: u32,
}

/// Borrowed view of one batched decode lane, avoiding per-step clones of
/// `pages`, `tokens`, and `sampling` on the hot dense decode path.
#[derive(Clone, Copy, Debug)]
pub struct BatchLaneRef<'a> {
    pub slot: i64,
    pub state_slot: i64,
    pub generation: i64,
    pub consumed: i64,
    pub pending: i64,
    pub tokens: &'a [u32],
    pub pages: &'a [i32],
    pub sampling: &'a ember_core::stage::Sampling,
    pub budget: u32,
}

#[cfg(test)]
impl BatchLane {
    pub fn as_ref(&self) -> BatchLaneRef<'_> {
        BatchLaneRef {
            slot: self.slot,
            state_slot: self.state_slot,
            generation: self.generation,
            consumed: self.consumed,
            pending: self.pending,
            tokens: &self.tokens,
            pages: &self.pages,
            sampling: &self.sampling,
            budget: self.budget,
        }
    }
}

/// Where a decode launch stages each lane's per-request values.
///
/// A `decodeN` launch writes one row per lane at that lane's physical request
/// slot, so a sub-wave with holes does not overwrite a live sibling. A per-lane
/// `decode1` launch exposes exactly one compact row, which the graph addresses
/// at row 0; its lane's state-row block and page table must land there too, or
/// the graph reads whichever lane last wrote the physical slot it happens to
/// address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodeStaging {
    /// One row per lane at its physical request slot (`decodeN`).
    PhysicalSlot,
    /// The lane's own row at compact index 0 (`decode1` per-lane launch).
    /// Production now stages `PhysicalSlot`; this remains the control arm for
    /// the byte-identity diff and is exercised by the contrast test.
    #[allow(dead_code)]
    CompactRow0,
}

/// Stage one decode launch for several lanes at once.
///
/// `graph` is normally `decode1`: the package's decode graph binds no sampling
/// sources, so a batch's per-request parameters were already staged by each lane's
/// own prefill. Everything here is per lane, including `sample_enabled` and the page
/// table - a shared value on either of those makes every row decode lane 0.
/// A graph that *does* bind a sampling or budget input stages one value for every
/// row, so lanes that disagree on their settings are refused here rather than
/// silently decoded with lane 0's.
///
/// `staging` selects where the per-request blocks go: physical slots for a
/// multi-row `decodeN`, compact row 0 for a one-row per-lane `decode1`.
///
/// `padded_submission_rows` stages each `SUBMISSION_ROW` array at the plan's
/// whole request capacity, seeding the rows past the live lanes with the
/// package's `binding.padding` values. It is the `--decode-wave padded` arm:
/// one captured `decodeN` for the live cohort, dead rows staged exactly as the
/// official packer stages them (`packing.rs:468-475`, `:776-801`).
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub fn decode_batch(
    pkg: &PackageContracts,
    plan: &LoadPlan,
    graph: &str,
    lanes: &[BatchLane],
    sampling: &ember_core::stage::Sampling,
    budget: u32,
    eos: &[u32],
    seq: i64,
    staging: DecodeStaging,
    padded_submission_rows: bool,
) -> Result<(Frame, Report)> {
    let refs: Vec<BatchLaneRef<'_>> = lanes.iter().map(BatchLane::as_ref).collect();
    decode_batch_refs(
        pkg,
        plan,
        graph,
        &refs,
        sampling,
        budget,
        eos,
        seq,
        staging,
        padded_submission_rows,
    )
}

/// Zero-copy counterpart to [`decode_batch`] taking borrowed lane slices.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub fn decode_batch_refs(
    pkg: &PackageContracts,
    plan: &LoadPlan,
    graph: &str,
    lanes: &[BatchLaneRef<'_>],
    sampling: &ember_core::stage::Sampling,
    budget: u32,
    eos: &[u32],
    seq: i64,
    staging: DecodeStaging,
    padded_submission_rows: bool,
) -> Result<(Frame, Report)> {
    decode_batch_refs_skip_grammar(
        pkg,
        plan,
        graph,
        lanes,
        sampling,
        budget,
        eos,
        seq,
        staging,
        padded_submission_rows,
        SlotMask::EMPTY,
    )
}

/// Pre-compiled staging metadata for one dense batched decode graph.
///
/// Resolves graph contract index, buffer bindings, allocation addresses,
/// page-table offsets, `request_pending_token` capacity, and shared-sampling
/// presence once per boot so repeated batched dense steps eliminate per-step
/// linear scans over `model.graphs`, `plan.buffers`, `plan.allocations`, and
/// `cache.page_tables`.
#[derive(Debug)]
pub(crate) struct CompiledDenseGraph {
    contract_idx: usize,
    compiled: ember_core::stage_contract::CompiledGraphStage,
    pending_token_capacity: Option<u64>,
    has_shared_sampling: bool,
    image_token: u32,
}

impl CompiledDenseGraph {
    pub(crate) fn compile(pkg: &PackageContracts, plan: &LoadPlan, graph: &str) -> Result<Self> {
        let model = &pkg.model;
        let frontend = &pkg.frontend;
        let contract_idx = model
            .graphs
            .iter()
            .position(|c| c.name == graph)
            .with_context(|| format!("the package declares no graph named {graph}"))?;
        let contract = &model.graphs[contract_idx];
        let compiled = ember_core::stage_contract::CompiledGraphStage::compile(
            contract,
            plan,
            Some(&model.cache),
        );
        let pending_token_capacity = plan
            .buffers
            .iter()
            .find(|b| b.name == "request_pending_token")
            .map(|b| b.capacity);
        let has_shared_sampling = has_shared_sampling_input(contract);
        let image_token = frontend
            .image
            .and_then(|i| i.image_token_id)
            .or(model.frontend.image_token.map(|t| t as u32))
            .unwrap_or(ember_core::stage::IMAGE_TOKEN);
        Ok(Self {
            contract_idx,
            compiled,
            pending_token_capacity,
            has_shared_sampling,
            image_token,
        })
    }
}

/// [`decode_batch_refs_skip_grammar`] backed by a pre-compiled
/// [`CompiledDenseGraph`], producing a byte-identical [`Frame`] and [`Report`]
/// while avoiding per-step linear scans over contracts, buffers, allocations,
/// and page tables.
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_batch_compiled_refs_skip_grammar(
    compiled: &CompiledDenseGraph,
    pkg: &PackageContracts,
    plan: &LoadPlan,
    graph: &str,
    lanes: &[BatchLaneRef<'_>],
    sampling: &ember_core::stage::Sampling,
    budget: u32,
    eos: &[u32],
    seq: i64,
    staging: DecodeStaging,
    padded_submission_rows: bool,
    skip_grammar_slots: SlotMask,
) -> Result<(Frame, Report)> {
    let model = &pkg.model;
    let contract = &model.graphs[compiled.contract_idx];
    if compiled.has_shared_sampling {
        if let Some(message) = shared_sampling_conflict_refs(contract, lanes) {
            anyhow::bail!("{message}");
        }
    }
    if lanes.is_empty() {
        anyhow::bail!("a batched launch needs at least one lane");
    }
    if compiled.pending_token_capacity.is_some() {
        if let Some(lane) = lanes.iter().find(|lane| lane.pending < 0) {
            anyhow::bail!(
                "decode lane at slot {} has no published token (pending {}); the sampling prefill \
                 must settle a no-publication lane before decode",
                lane.slot,
                lane.pending
            );
        }
    }
    let empty: [u32; 0] = [];
    let empty_pages: [i32; 0] = [];
    fn core_lane_from_ref<'a>(
        l: &BatchLaneRef<'a>,
        eos_count: usize,
    ) -> ember_core::stage_contract::Lane<'a> {
        ember_core::stage_contract::Lane {
            slot: l.slot,
            generation: l.generation,
            consumed: l.consumed,
            pending: l.pending,
            tokens: l.tokens,
            pages: l.pages,
            state_slot: l.state_slot,
            seed: l.sampling.seed,
            top_k: l.sampling.top_k,
            sample: true,
            eos_count,
        }
    }
    let eos_count = eos.len();
    const INLINE_LANES: usize = 32;
    let mut stack_lanes = [ember_core::stage_contract::Lane {
        slot: 0,
        generation: 0,
        consumed: 0,
        pending: 0,
        tokens: &empty,
        pages: &empty_pages,
        state_slot: 0,
        seed: 0,
        top_k: 0,
        sample: true,
        eos_count: 0,
    }; INLINE_LANES];
    let heap_lanes: Vec<ember_core::stage_contract::Lane<'_>>;
    let core_lanes: &[ember_core::stage_contract::Lane<'_>] = if lanes.len() <= INLINE_LANES {
        for (dst, lane) in stack_lanes.iter_mut().zip(lanes) {
            *dst = core_lane_from_ref(lane, eos_count);
        }
        &stack_lanes[..lanes.len()]
    } else {
        heap_lanes = lanes
            .iter()
            .map(|lane| core_lane_from_ref(lane, eos_count))
            .collect();
        &heap_lanes
    };
    let ctx = StageCtx {
        lanes: core_lanes,
        compact_request_rows: matches!(staging, DecodeStaging::CompactRow0),
        padded_submission_rows,
        slot: 0,
        generation: 1,
        seq,
        tokens: &empty,
        prompt: &empty,
        positions_start: 0,
        consumed: 0,
        snapshot_consumed: 0,
        pending: -1,
        pages: &empty_pages,
        state_slot: 1,
        execution_rows: 1,
        snapshot_slot: 2,
        prefix_slot: 1,
        concurrency: plan.concurrency.max(1),
        cache: Some(&model.cache),
        image: None,
        images: &[],
        feature_slot: -1,
        feature_offset: 0,
        image_token: compiled.image_token,
        audio: None,
        audio_feature_slot: -1,
        audio_feature_offset: 0,
        audio_token: 0,
        sampling,
        max_new_tokens: budget,
        eos_ids: eos,
        eos_count,
        sample: true,
        grammar: None,
    };
    let planned = compiled.compiled.plan_graph_skip_resident_masks(
        contract,
        plan,
        &ctx,
        0,
        skip_grammar_slots,
    );
    if let Some(reason) = planned.capacity_refused() {
        anyhow::bail!("{graph}: {reason}");
    }
    if padded_submission_rows {
        if let Some(skipped) = planned.skipped.iter().find(|name| {
            contract.inputs.iter().any(|input| {
                &input.name == *name
                    && input.indexing == ember_core::stage_contract::indexing::SUBMISSION_ROW
            })
        }) {
            anyhow::bail!(
                "{graph}: submission row {skipped} does not fit its declared buffer; the padded \
                 launch would run with stale rows"
            );
        }
    }
    if !planned.skipped.is_empty() && crate::serve::trace_ladder_enabled() {
        serve_out!("[  warn  ] Batch.   {graph} skipped {:?}", planned.skipped);
    }
    let bytes = planned.total_bytes();
    let mut writes = planned.writes;
    for w in &mut writes {
        w.launch = 0;
    }
    let consumes_pending = compiled.compiled.consumes_pending();
    if !consumes_pending {
        if let Some(capacity) = compiled.pending_token_capacity {
            for lane in lanes {
                if let Some(write) = sampler_sentinel_write_for_capacity(capacity, 0, lane.slot) {
                    writes.push(write);
                }
            }
        }
    }
    Ok((
        Frame {
            writes,
            host: Vec::new(),
            launch_streams: vec![None, None],
            launches: 1,
            unresolved: Vec::new(),
        },
        Report {
            graph: graph.to_string(),
            bytes,
            skipped: planned.skipped,
            sample: true,
            pending_input: consumes_pending,
            prompt_start: 0,
            prompt_end: 0,
            frame: compiled.compiled.completion_frame(seq),
            sequence: seq,
            boundary: None,
        },
    ))
}

/// [`decode_batch_refs`] with a `skip_grammar_slots` bitmask forwarded to
/// `ember_core::stage_contract::plan_graph` so callers that stage
/// `sampling_grammar_mask` directly (such as batched dense decode) never
/// allocate and immediately discard 517–993 KiB/step of unconstrained `0xFF`
/// mask buffers.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub fn decode_batch_refs_skip_grammar(
    pkg: &PackageContracts,
    plan: &LoadPlan,
    graph: &str,
    lanes: &[BatchLaneRef<'_>],
    sampling: &ember_core::stage::Sampling,
    budget: u32,
    eos: &[u32],
    seq: i64,
    staging: DecodeStaging,
    padded_submission_rows: bool,
    skip_grammar_slots: SlotMask,
) -> Result<(Frame, Report)> {
    let model = &pkg.model;
    let frontend = &pkg.frontend;
    let contract = model
        .graphs
        .iter()
        .find(|c| c.name == graph)
        .with_context(|| format!("the package declares no graph named {graph}"))?;
    if let Some(message) = shared_sampling_conflict_refs(contract, lanes) {
        anyhow::bail!("{message}");
    }
    if lanes.is_empty() {
        anyhow::bail!("a batched launch needs at least one lane");
    }
    // The sampling prefill owns this decision: a lane that published no token
    // under an active grammar completes there, and a plain lane fails there by
    // name. Reaching a decode with the `-1` sentinel means that seam was
    // skipped; refuse before staging it into `token_ids` / `pending_token_ids`.
    // Real token ids are non-negative, including token 0. A package without the
    // `request_pending_token` page has no sentinel to observe; its legacy
    // readback is unchanged. Check the lanes first so steady-state decode steps
    // (all `pending >= 0`) skip scanning `plan.buffers`.
    if let Some(lane) = lanes.iter().find(|lane| lane.pending < 0) {
        if plan
            .buffers
            .iter()
            .any(|buffer| buffer.name == "request_pending_token")
        {
            anyhow::bail!(
                "decode lane at slot {} has no published token (pending {}); the sampling prefill \
                 must settle a no-publication lane before decode",
                lane.slot,
                lane.pending
            );
        }
    }
    let empty: [u32; 0] = [];
    let empty_pages: [i32; 0] = [];
    fn core_lane_from_ref<'a>(
        l: &BatchLaneRef<'a>,
        eos_count: usize,
    ) -> ember_core::stage_contract::Lane<'a> {
        ember_core::stage_contract::Lane {
            slot: l.slot,
            generation: l.generation,
            consumed: l.consumed,
            pending: l.pending,
            tokens: l.tokens,
            pages: l.pages,
            state_slot: l.state_slot,
            seed: l.sampling.seed,
            top_k: l.sampling.top_k,
            // A decode step samples every live lane; its sampling settings were
            // admitted with the lane.
            sample: true,
            eos_count,
        }
    }
    let eos_count = eos.len();
    const INLINE_LANES: usize = 32;
    let mut stack_lanes = [ember_core::stage_contract::Lane {
        slot: 0,
        generation: 0,
        consumed: 0,
        pending: 0,
        tokens: &empty,
        pages: &empty_pages,
        state_slot: 0,
        seed: 0,
        top_k: 0,
        sample: true,
        eos_count: 0,
    }; INLINE_LANES];
    let heap_lanes: Vec<ember_core::stage_contract::Lane<'_>>;
    let core_lanes: &[ember_core::stage_contract::Lane<'_>] = if lanes.len() <= INLINE_LANES {
        for (dst, lane) in stack_lanes.iter_mut().zip(lanes) {
            *dst = core_lane_from_ref(lane, eos_count);
        }
        &stack_lanes[..lanes.len()]
    } else {
        heap_lanes = lanes
            .iter()
            .map(|lane| core_lane_from_ref(lane, eos_count))
            .collect();
        &heap_lanes
    };
    let ctx = StageCtx {
        lanes: core_lanes,
        compact_request_rows: matches!(staging, DecodeStaging::CompactRow0),
        padded_submission_rows,
        slot: 0,
        generation: 1,
        seq,
        tokens: &empty,
        prompt: &empty,
        positions_start: 0,
        consumed: 0,
        snapshot_consumed: 0,
        pending: -1,
        pages: &empty_pages,
        state_slot: 1,
        execution_rows: 1,
        snapshot_slot: 2,
        prefix_slot: 1,
        concurrency: plan.concurrency.max(1),
        cache: Some(&model.cache),
        image: None,
        images: &[],
        feature_slot: -1,
        feature_offset: 0,
        image_token: frontend
            .image
            .and_then(|i| i.image_token_id)
            .or(model.frontend.image_token.map(|t| t as u32))
            .unwrap_or(ember_core::stage::IMAGE_TOKEN),
        audio: None,
        audio_feature_slot: -1,
        audio_feature_offset: 0,
        audio_token: 0,
        sampling,
        max_new_tokens: budget,
        eos_ids: eos,
        eos_count: eos.len(),
        sample: true,
        grammar: None,
    };
    let planned = ember_core::stage_contract::plan_graph_skip_resident_masks(
        contract,
        plan,
        &ctx,
        0,
        skip_grammar_slots,
    );
    if let Some(reason) = planned.capacity_refused() {
        anyhow::bail!("{graph}: {reason}");
    }
    // A padded wave stages every submission array at the whole request capacity.
    // If the package declared a narrower buffer, the stager skips the write; a
    // decode that proceeds would run on the previous launch's slots and
    // generations. Refuse before the launch instead of launching stale rows.
    if padded_submission_rows {
        if let Some(skipped) = planned.skipped.iter().find(|name| {
            contract.inputs.iter().any(|input| {
                &input.name == *name
                    && input.indexing == ember_core::stage_contract::indexing::SUBMISSION_ROW
            })
        }) {
            anyhow::bail!(
                "{graph}: submission row {skipped} does not fit its declared buffer; the padded \
                 launch would run with stale rows"
            );
        }
    }
    if !planned.skipped.is_empty() && crate::serve::trace_ladder_enabled() {
        serve_out!("[  warn  ] Batch.   {graph} skipped {:?}", planned.skipped);
    }
    let bytes = planned.total_bytes();
    let mut writes = planned.writes;
    for w in &mut writes {
        w.launch = 0;
    }
    // The decode sampler publishes into `request_pending_token`; stage the
    // fail-closed sentinel first, one page per lane at its physical request
    // slot. The lane's compact position in this launch is not that slot: a
    // sub-wave can carry slots 8,9 (an 8+2 split) or 0,2 (a hole left by a
    // finished sibling), so staging by position would leave the real pages
    // stale and overwrite the first sub-wave's rows. A graph that reads the
    // page as its next-token input owns that value instead: staging the
    // sentinel would replace the token with -1.
    if !consumes_pending_page(contract) {
        if let Some(capacity) = plan
            .buffers
            .iter()
            .find(|b| b.name == "request_pending_token")
            .map(|b| b.capacity)
        {
            for lane in lanes {
                if let Some(write) = sampler_sentinel_write_for_capacity(capacity, 0, lane.slot) {
                    writes.push(write);
                }
            }
        }
    }
    Ok((
        Frame {
            writes,
            host: Vec::new(),
            launch_streams: vec![None, None],
            launches: 1,
            unresolved: Vec::new(),
        },
        Report {
            graph: graph.to_string(),
            bytes,
            skipped: planned.skipped,
            sample: true,
            pending_input: consumes_pending_page(contract),
            prompt_start: 0,
            prompt_end: 0,
            frame: ember_core::stage_contract::completion_frame(plan, seq),
            sequence: seq,
            boundary: None,
        },
    ))
}

/// Borrowed view of one lane inside a multi-request packed prefill launch
/// (`packed_prefill{B}x{P}` encoder or `terminal_packed_prefill{B}x{P}`
/// sampling launch).
#[derive(Clone, Copy, Debug)]
pub struct PrefillBatchLaneRef<'a> {
    pub slot: i64,
    pub state_slot: i64,
    pub generation: i64,
    /// Prompt tokens already consumed before this chunk (`prompt_start`).
    pub consumed: i64,
    /// Prompt token slice for this chunk (`&ids[prompt_start..prompt_end]`).
    pub tokens: &'a [u32],
    /// Physical KV pages owned by this lane.
    pub pages: &'a [i32],
    /// Whether this lane samples on this launch (`sample_enabled` row).
    pub sample: bool,
    pub sampling: &'a ember_core::stage::Sampling,
    pub budget: u32,
    pub eos_count: usize,
}

/// Stage one multi-request packed prefill launch (`batch_capacity > 1`).
///
/// Every `REQUEST_ROW` input (page tables, state-row blocks, grammar masks) is
/// staged at each lane's physical `slot`; every `SUBMISSION_ROW` array is
/// staged at compact indices `0..lanes.len()` and padded out to request
/// capacity (`padded_submission_rows: true`) so dead rows never inherit stale
/// slot IDs or query lengths; `PACKED_TOKEN` inputs concatenate each lane's
/// chunk tokens and mRoPE positions back-to-back.
///
/// Refuses before launch if any required `SUBMISSION_ROW`, `PACKED_TOKEN`, or
/// `REQUEST_ROW` input cannot fit its declared buffer, or if sampling lanes
/// disagree on a graph-shared sampling/budget input.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub fn prefill_batch(
    pkg: &PackageContracts,
    plan: &LoadPlan,
    graph: &str,
    lanes: &[PrefillBatchLaneRef<'_>],
    eos: &[u32],
    seq: i64,
    execution_rows: u64,
    skip_grammar_slots: SlotMask,
) -> Result<(Frame, Report)> {
    let model = &pkg.model;
    let frontend = &pkg.frontend;
    let contract = model
        .graphs
        .iter()
        .find(|c| c.name == graph)
        .with_context(|| format!("the package declares no graph named {graph}"))?;
    anyhow::ensure!(
        kind::is_prefill(contract.kind),
        "{graph}: expected a prefill graph contract, got kind {}",
        contract.kind
    );
    if lanes.is_empty() {
        anyhow::bail!("a packed prefill launch needs at least one lane");
    }
    if let Some(bad) = lanes.iter().find(|l| l.tokens.is_empty()) {
        anyhow::bail!(
            "{graph}: packed prefill lane at slot {} carries zero tokens",
            bad.slot
        );
    }
    let any_sampling = lanes.iter().any(|l| l.sample);
    if any_sampling {
        let shared = shared_sampling_inputs(contract);
        if !shared.is_empty() {
            let first = lanes.iter().find(|l| l.sample).unwrap_or(&lanes[0]);
            if lanes
                .iter()
                .filter(|l| l.sample)
                .any(|l| !l.sampling.same_distribution(first.sampling) || l.budget != first.budget)
            {
                anyhow::bail!(
                    "{graph}: lanes disagree on sampling or budget while the graph shares \
                     {shared:?}"
                );
            }
        }
    }
    let empty: [u32; 0] = [];
    let empty_pages: [i32; 0] = [];
    let core_lanes: Vec<ember_core::stage_contract::Lane<'_>> = lanes
        .iter()
        .map(|l| ember_core::stage_contract::Lane {
            slot: l.slot,
            generation: l.generation,
            consumed: l.consumed,
            pending: -1,
            tokens: l.tokens,
            pages: l.pages,
            state_slot: l.state_slot,
            seed: l.sampling.seed,
            top_k: l.sampling.top_k,
            sample: l.sample,
            eos_count: l.eos_count,
        })
        .collect();
    let first_sampling = lanes.iter().find(|l| l.sample).unwrap_or(&lanes[0]);
    let ctx = StageCtx {
        lanes: &core_lanes,
        compact_request_rows: false,
        padded_submission_rows: true,
        slot: 0,
        generation: 1,
        seq,
        tokens: &empty,
        prompt: &empty,
        positions_start: 0,
        consumed: 0,
        snapshot_consumed: 0,
        pending: -1,
        pages: &empty_pages,
        state_slot: 1,
        execution_rows: execution_rows.max(1),
        snapshot_slot: 2,
        prefix_slot: 1,
        concurrency: plan.concurrency.max(1),
        cache: Some(&model.cache),
        image: None,
        images: &[],
        feature_slot: -1,
        feature_offset: 0,
        image_token: frontend
            .image
            .and_then(|i| i.image_token_id)
            .or(model.frontend.image_token.map(|t| t as u32))
            .unwrap_or(ember_core::stage::IMAGE_TOKEN),
        audio: None,
        audio_feature_slot: -1,
        audio_feature_offset: 0,
        audio_token: 0,
        sampling: first_sampling.sampling,
        max_new_tokens: first_sampling.budget,
        eos_ids: eos,
        eos_count: first_sampling.eos_count,
        sample: any_sampling,
        grammar: None,
    };
    let planned = ember_core::stage_contract::plan_graph_skip_resident_masks(
        contract,
        plan,
        &ctx,
        0,
        skip_grammar_slots,
    );
    if let Some(reason) = planned.capacity_refused() {
        anyhow::bail!("{graph}: {reason}");
    }
    if let Some(skipped) = planned.skipped.iter().find(|name| {
        contract.inputs.iter().any(|input| {
            &input.name == *name
                && matches!(
                    input.indexing,
                    ember_core::stage_contract::indexing::SUBMISSION_ROW
                        | ember_core::stage_contract::indexing::PACKED_TOKEN
                        | ember_core::stage_contract::indexing::REQUEST_ROW
                )
        })
    }) {
        anyhow::bail!("{graph}: required packed prefill input {skipped} could not be staged");
    }
    let bytes = planned.total_bytes();
    let mut writes = planned.writes;
    for w in &mut writes {
        w.launch = 0;
    }
    if any_sampling && !consumes_pending_page(contract) {
        if let Some(capacity) = plan
            .buffers
            .iter()
            .find(|b| b.name == "request_pending_token")
            .map(|b| b.capacity)
        {
            for lane in lanes.iter().filter(|l| l.sample) {
                if let Some(write) = sampler_sentinel_write_for_capacity(capacity, 0, lane.slot) {
                    writes.push(write);
                }
            }
        }
    }
    let total_tokens: usize = lanes.iter().map(|l| l.tokens.len()).sum();
    Ok((
        Frame {
            writes,
            host: Vec::new(),
            launch_streams: vec![None, None],
            launches: 1,
            unresolved: Vec::new(),
        },
        Report {
            graph: graph.to_string(),
            bytes,
            skipped: planned.skipped,
            sample: any_sampling,
            pending_input: consumes_pending_page(contract),
            prompt_start: 0,
            prompt_end: total_tokens,
            frame: ember_core::stage_contract::completion_frame(plan, seq),
            sequence: seq,
            boundary: None,
        },
    ))
}

/// One lane's contract inputs for a lockstep batched exact-resume launch
/// (`narrow-resume{B}`). Each lane already restored its full prompt and
/// saved normalized `last_hidden` via `restore*`, so the resume graph stages
/// zero prompt tokens and samples token 1 at `consumed`.
#[derive(Clone, Copy)]
pub struct ResumeBatchLaneRef<'a> {
    pub slot: i64,
    pub state_slot: i64,
    pub generation: i64,
    pub consumed: i64,
    pub pages: &'a [i32],
    pub sampling: &'a ember_core::stage::Sampling,
    pub budget: u32,
    pub eos_count: usize,
}

/// Stage a multi-lane lockstep exact-resume launch (`narrow-resume{B}`) across
/// `lanes` using `plan_graph_skip_resident_masks`.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub fn resume_batch(
    pkg: &PackageContracts,
    plan: &LoadPlan,
    graph: &str,
    lanes: &[ResumeBatchLaneRef<'_>],
    eos: &[u32],
    seq: i64,
    execution_rows: u64,
    skip_grammar_slots: SlotMask,
) -> Result<(Frame, Report)> {
    let model = &pkg.model;
    let frontend = &pkg.frontend;
    let contract = model
        .graphs
        .iter()
        .find(|c| c.name == graph)
        .with_context(|| format!("the package declares no graph named {graph}"))?;
    anyhow::ensure!(
        contract.kind == kind::RESUME,
        "{graph}: expected a resume graph contract (kind {}), got kind {}",
        kind::RESUME,
        contract.kind
    );
    if lanes.is_empty() {
        anyhow::bail!("a batched resume launch needs at least one lane");
    }
    let shared = shared_sampling_inputs(contract);
    if !shared.is_empty() && lanes.len() > 1 {
        let first = &lanes[0];
        if lanes[1..]
            .iter()
            .any(|l| !l.sampling.same_distribution(first.sampling) || l.budget != first.budget)
        {
            anyhow::bail!(
                "{graph}: lanes disagree on sampling or budget while the graph shares {shared:?}"
            );
        }
    }
    let empty: [u32; 0] = [];
    let core_lanes: Vec<ember_core::stage_contract::Lane<'_>> = lanes
        .iter()
        .map(|l| ember_core::stage_contract::Lane {
            slot: l.slot,
            generation: l.generation,
            consumed: l.consumed,
            pending: -1,
            tokens: &empty,
            pages: l.pages,
            state_slot: l.state_slot,
            seed: l.sampling.seed,
            top_k: l.sampling.top_k,
            sample: true,
            eos_count: l.eos_count,
        })
        .collect();
    let first = &lanes[0];
    let ctx = StageCtx {
        lanes: &core_lanes,
        compact_request_rows: false,
        padded_submission_rows: true,
        slot: first.slot,
        generation: first.generation,
        seq,
        tokens: &empty,
        prompt: &empty,
        positions_start: usize::try_from(first.consumed).unwrap_or(0),
        consumed: first.consumed,
        snapshot_consumed: first.consumed,
        pending: -1,
        pages: first.pages,
        state_slot: first.state_slot,
        execution_rows: execution_rows.max(1),
        snapshot_slot: first.state_slot,
        prefix_slot: -1,
        concurrency: plan.concurrency.max(1),
        cache: Some(&model.cache),
        image: None,
        images: &[],
        feature_slot: -1,
        feature_offset: 0,
        image_token: frontend
            .image
            .and_then(|i| i.image_token_id)
            .or(model.frontend.image_token.map(|t| t as u32))
            .unwrap_or(ember_core::stage::IMAGE_TOKEN),
        audio: None,
        audio_feature_slot: -1,
        audio_feature_offset: 0,
        audio_token: 0,
        sampling: first.sampling,
        max_new_tokens: first.budget,
        eos_ids: eos,
        eos_count: first.eos_count,
        sample: true,
        grammar: None,
    };
    let planned = ember_core::stage_contract::plan_graph_skip_resident_masks(
        contract,
        plan,
        &ctx,
        0,
        skip_grammar_slots,
    );
    if let Some(reason) = planned.capacity_refused() {
        anyhow::bail!("{graph}: {reason}");
    }
    if let Some(skipped) = planned.skipped.iter().find(|name| {
        contract.inputs.iter().any(|input| {
            &input.name == *name
                && matches!(
                    input.indexing,
                    ember_core::stage_contract::indexing::SUBMISSION_ROW
                        | ember_core::stage_contract::indexing::REQUEST_ROW
                )
        })
    }) {
        anyhow::bail!("{graph}: required batched resume input {skipped} could not be staged");
    }
    let bytes = planned.total_bytes();
    let mut writes = planned.writes;
    for w in &mut writes {
        w.launch = 0;
    }
    if !consumes_pending_page(contract) {
        if let Some(capacity) = plan
            .buffers
            .iter()
            .find(|b| b.name == "request_pending_token")
            .map(|b| b.capacity)
        {
            for lane in lanes {
                if let Some(write) = sampler_sentinel_write_for_capacity(capacity, 0, lane.slot) {
                    writes.push(write);
                }
            }
        }
    }
    Ok((
        Frame {
            writes,
            host: Vec::new(),
            launch_streams: vec![None, None],
            launches: 1,
            unresolved: Vec::new(),
        },
        Report {
            graph: graph.to_string(),
            bytes,
            skipped: planned.skipped,
            sample: true,
            pending_input: consumes_pending_page(contract),
            prompt_start: 0,
            prompt_end: 0,
            frame: ember_core::stage_contract::completion_frame(plan, seq),
            sequence: seq,
            boundary: None,
        },
    ))
}

/// Stage one single-lane prefill rung for an alternate compatible `graph`
/// (e.g. DP4-EP4 prefill rung up-casting from `prefill128` into a sibling
/// rank's elected `terminal_prefill1024`), matching [`super::plan`] single-lane
/// `StageCtx` staging verbatim (`lanes: &[]`).
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub fn prefill_single_rung(
    pkg: &PackageContracts,
    plan: &LoadPlan,
    graph: &str,
    lane: &PrefillBatchLaneRef<'_>,
    prompt: &[u32],
    eos: &[u32],
    seq: i64,
    execution_rows: u64,
) -> Result<(Frame, Report)> {
    let model = &pkg.model;
    let frontend = &pkg.frontend;
    let contract = model
        .graphs
        .iter()
        .find(|c| c.name == graph)
        .with_context(|| format!("the package declares no graph named {graph}"))?;
    anyhow::ensure!(
        kind::is_prefill(contract.kind),
        "{graph}: expected a prefill graph contract, got kind {}",
        contract.kind
    );
    if lane.tokens.is_empty() {
        anyhow::bail!(
            "{graph}: single-lane prefill rung at slot {} carries zero tokens",
            lane.slot
        );
    }
    let positions_start = usize::try_from(lane.consumed).unwrap_or(0);
    let ctx = StageCtx {
        lanes: &[],
        compact_request_rows: false,
        padded_submission_rows: false,
        slot: lane.slot,
        generation: lane.generation,
        seq,
        tokens: lane.tokens,
        prompt,
        positions_start,
        consumed: lane.consumed,
        snapshot_consumed: lane.consumed,
        pending: -1,
        pages: lane.pages,
        state_slot: lane.state_slot,
        execution_rows: execution_rows.max(1),
        snapshot_slot: 2,
        prefix_slot: 1,
        concurrency: plan.concurrency.max(1),
        cache: Some(&model.cache),
        image: None,
        images: &[],
        feature_slot: -1,
        feature_offset: 0,
        image_token: frontend
            .image
            .and_then(|i| i.image_token_id)
            .or(model.frontend.image_token.map(|t| t as u32))
            .unwrap_or(ember_core::stage::IMAGE_TOKEN),
        audio: None,
        audio_feature_slot: -1,
        audio_feature_offset: 0,
        audio_token: 0,
        sampling: lane.sampling,
        max_new_tokens: lane.budget,
        eos_ids: eos,
        eos_count: lane.eos_count,
        sample: lane.sample,
        grammar: None,
    };
    let planned = ember_core::stage_contract::plan_graph(contract, plan, &ctx, 0);
    if let Some(reason) = planned.capacity_refused() {
        anyhow::bail!("{graph}: {reason}");
    }
    if let Some(skipped) = planned.skipped.iter().find(|name| {
        contract.inputs.iter().any(|input| {
            &input.name == *name
                && matches!(
                    input.indexing,
                    ember_core::stage_contract::indexing::SUBMISSION_ROW
                        | ember_core::stage_contract::indexing::PACKED_TOKEN
                        | ember_core::stage_contract::indexing::REQUEST_ROW
                )
        })
    }) {
        anyhow::bail!("{graph}: required prefill input {skipped} could not be staged");
    }
    let bytes = planned.total_bytes();
    let mut writes = planned.writes;
    for w in &mut writes {
        w.launch = 0;
    }
    if lane.sample && !consumes_pending_page(contract) {
        if let Some(capacity) = plan
            .buffers
            .iter()
            .find(|b| b.name == "request_pending_token")
            .map(|b| b.capacity)
        {
            if let Some(write) = sampler_sentinel_write_for_capacity(capacity, 0, lane.slot) {
                writes.push(write);
            }
        }
    }
    Ok((
        Frame {
            writes,
            host: Vec::new(),
            launch_streams: vec![None, None],
            launches: 1,
            unresolved: Vec::new(),
        },
        Report {
            graph: graph.to_string(),
            bytes,
            skipped: planned.skipped,
            sample: lane.sample,
            pending_input: consumes_pending_page(contract),
            prompt_start: positions_start,
            prompt_end: positions_start.saturating_add(lane.tokens.len()),
            frame: ember_core::stage_contract::completion_frame(plan, seq),
            sequence: seq,
            boundary: None,
        },
    ))
}

/// Pre-compiled counterpart of [`prefill_batch`] backed by
/// [`CompiledContractCache`], eliminating per-cohort linear scans over
/// `model.graphs`, `plan.buffers`, `plan.allocations`, `cache.page_tables`,
/// `request_pending_token`, and `completion_records`, and avoiding heap
/// `Vec<Lane>` allocation for `<= 32` lanes.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prefill_batch_compiled(
    cache: &mut CompiledContractCache,
    pkg: &PackageContracts,
    plan: &LoadPlan,
    graph: &str,
    lanes: &[PrefillBatchLaneRef<'_>],
    eos: &[u32],
    seq: i64,
    execution_rows: u64,
    skip_grammar_slots: SlotMask,
) -> Result<(Frame, Report)> {
    let model = &pkg.model;
    let (image_token, pending_token_capacity, entry) =
        cache.get_or_compile_named_with_meta(pkg, plan, graph)?;
    let contract = &model.graphs[entry.contract_idx];
    let has_shared_sampling = entry.has_shared_sampling;
    let consumes_pending = entry.consumes_pending;
    let frame_idx = entry.compiled.completion_frame(seq);
    anyhow::ensure!(
        kind::is_prefill(contract.kind),
        "{graph}: expected a prefill graph contract, got kind {}",
        contract.kind
    );
    if lanes.is_empty() {
        anyhow::bail!("a packed prefill launch needs at least one lane");
    }
    if let Some(bad) = lanes.iter().find(|l| l.tokens.is_empty()) {
        anyhow::bail!(
            "{graph}: packed prefill lane at slot {} carries zero tokens",
            bad.slot
        );
    }
    let any_sampling = lanes.iter().any(|l| l.sample);
    if any_sampling && has_shared_sampling {
        let first = lanes.iter().find(|l| l.sample).unwrap_or(&lanes[0]);
        if lanes
            .iter()
            .filter(|l| l.sample)
            .any(|l| !l.sampling.same_distribution(first.sampling) || l.budget != first.budget)
        {
            let shared = shared_sampling_inputs(contract);
            anyhow::bail!(
                "{graph}: lanes disagree on sampling or budget while the graph shares \
                 {shared:?}"
            );
        }
    }
    let empty: [u32; 0] = [];
    let empty_pages: [i32; 0] = [];
    fn prefill_core_lane<'a>(l: &PrefillBatchLaneRef<'a>) -> ember_core::stage_contract::Lane<'a> {
        ember_core::stage_contract::Lane {
            slot: l.slot,
            generation: l.generation,
            consumed: l.consumed,
            pending: -1,
            tokens: l.tokens,
            pages: l.pages,
            state_slot: l.state_slot,
            seed: l.sampling.seed,
            top_k: l.sampling.top_k,
            sample: l.sample,
            eos_count: l.eos_count,
        }
    }
    const INLINE_LANES: usize = 32;
    let mut stack_lanes = [ember_core::stage_contract::Lane {
        slot: 0,
        generation: 0,
        consumed: 0,
        pending: -1,
        tokens: &empty,
        pages: &empty_pages,
        state_slot: 0,
        seed: 0,
        top_k: 0,
        sample: false,
        eos_count: 0,
    }; INLINE_LANES];
    let heap_lanes: Vec<ember_core::stage_contract::Lane<'_>>;
    let core_lanes: &[ember_core::stage_contract::Lane<'_>] = if lanes.len() <= INLINE_LANES {
        for (dst, lane) in stack_lanes.iter_mut().zip(lanes) {
            *dst = prefill_core_lane(lane);
        }
        &stack_lanes[..lanes.len()]
    } else {
        heap_lanes = lanes.iter().map(prefill_core_lane).collect();
        &heap_lanes
    };
    let first_sampling = lanes.iter().find(|l| l.sample).unwrap_or(&lanes[0]);
    let ctx = StageCtx {
        lanes: core_lanes,
        compact_request_rows: false,
        padded_submission_rows: true,
        slot: 0,
        generation: 1,
        seq,
        tokens: &empty,
        prompt: &empty,
        positions_start: 0,
        consumed: 0,
        snapshot_consumed: 0,
        pending: -1,
        pages: &empty_pages,
        state_slot: 1,
        execution_rows: execution_rows.max(1),
        snapshot_slot: 2,
        prefix_slot: 1,
        concurrency: plan.concurrency.max(1),
        cache: Some(&model.cache),
        image: None,
        images: &[],
        feature_slot: -1,
        feature_offset: 0,
        image_token,
        audio: None,
        audio_feature_slot: -1,
        audio_feature_offset: 0,
        audio_token: 0,
        sampling: first_sampling.sampling,
        max_new_tokens: first_sampling.budget,
        eos_ids: eos,
        eos_count: first_sampling.eos_count,
        sample: any_sampling,
        grammar: None,
    };
    let planned = entry.compiled.plan_graph_skip_resident_masks(
        contract,
        plan,
        &ctx,
        0,
        skip_grammar_slots,
    );
    if let Some(reason) = planned.capacity_refused() {
        anyhow::bail!("{graph}: {reason}");
    }
    if let Some(skipped) = planned.skipped.iter().find(|name| {
        contract.inputs.iter().any(|input| {
            &input.name == *name
                && matches!(
                    input.indexing,
                    ember_core::stage_contract::indexing::SUBMISSION_ROW
                        | ember_core::stage_contract::indexing::PACKED_TOKEN
                        | ember_core::stage_contract::indexing::REQUEST_ROW
                )
        })
    }) {
        anyhow::bail!("{graph}: required packed prefill input {skipped} could not be staged");
    }
    let bytes = planned.total_bytes();
    let mut writes = planned.writes;
    for w in &mut writes {
        w.launch = 0;
    }
    if any_sampling && !consumes_pending {
        if let Some(capacity) = pending_token_capacity {
            for lane in lanes.iter().filter(|l| l.sample) {
                if let Some(write) = sampler_sentinel_write_for_capacity(capacity, 0, lane.slot) {
                    writes.push(write);
                }
            }
        }
    }
    let total_tokens: usize = lanes.iter().map(|l| l.tokens.len()).sum();
    Ok((
        Frame {
            writes,
            host: Vec::new(),
            launch_streams: vec![None, None],
            launches: 1,
            unresolved: Vec::new(),
        },
        Report {
            graph: graph.to_string(),
            bytes,
            skipped: planned.skipped,
            sample: any_sampling,
            pending_input: consumes_pending,
            prompt_start: 0,
            prompt_end: total_tokens,
            frame: frame_idx,
            sequence: seq,
            boundary: None,
        },
    ))
}

/// Pre-compiled counterpart of [`resume_batch`] backed by
/// [`CompiledContractCache`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn resume_batch_compiled(
    cache: &mut CompiledContractCache,
    pkg: &PackageContracts,
    plan: &LoadPlan,
    graph: &str,
    lanes: &[ResumeBatchLaneRef<'_>],
    eos: &[u32],
    seq: i64,
    execution_rows: u64,
    skip_grammar_slots: SlotMask,
) -> Result<(Frame, Report)> {
    let model = &pkg.model;
    let (image_token, pending_token_capacity, entry) =
        cache.get_or_compile_named_with_meta(pkg, plan, graph)?;
    let contract = &model.graphs[entry.contract_idx];
    let has_shared_sampling = entry.has_shared_sampling;
    let consumes_pending = entry.consumes_pending;
    let frame_idx = entry.compiled.completion_frame(seq);
    anyhow::ensure!(
        contract.kind == kind::RESUME,
        "{graph}: expected a resume graph contract (kind {}), got kind {}",
        kind::RESUME,
        contract.kind
    );
    if lanes.is_empty() {
        anyhow::bail!("a batched resume launch needs at least one lane");
    }
    if has_shared_sampling && lanes.len() > 1 {
        let first = &lanes[0];
        if lanes[1..]
            .iter()
            .any(|l| !l.sampling.same_distribution(first.sampling) || l.budget != first.budget)
        {
            let shared = shared_sampling_inputs(contract);
            anyhow::bail!(
                "{graph}: lanes disagree on sampling or budget while the graph shares {shared:?}"
            );
        }
    }
    let empty: [u32; 0] = [];
    let empty_pages: [i32; 0] = [];
    fn resume_core_lane<'a>(
        l: &ResumeBatchLaneRef<'a>,
        empty: &'a [u32],
    ) -> ember_core::stage_contract::Lane<'a> {
        ember_core::stage_contract::Lane {
            slot: l.slot,
            generation: l.generation,
            consumed: l.consumed,
            pending: -1,
            tokens: empty,
            pages: l.pages,
            state_slot: l.state_slot,
            seed: l.sampling.seed,
            top_k: l.sampling.top_k,
            sample: true,
            eos_count: l.eos_count,
        }
    }
    const INLINE_LANES: usize = 32;
    let mut stack_lanes = [ember_core::stage_contract::Lane {
        slot: 0,
        generation: 0,
        consumed: 0,
        pending: -1,
        tokens: &empty,
        pages: &empty_pages,
        state_slot: 0,
        seed: 0,
        top_k: 0,
        sample: true,
        eos_count: 0,
    }; INLINE_LANES];
    let heap_lanes: Vec<ember_core::stage_contract::Lane<'_>>;
    let core_lanes: &[ember_core::stage_contract::Lane<'_>] = if lanes.len() <= INLINE_LANES {
        for (dst, lane) in stack_lanes.iter_mut().zip(lanes) {
            *dst = resume_core_lane(lane, &empty);
        }
        &stack_lanes[..lanes.len()]
    } else {
        heap_lanes = lanes
            .iter()
            .map(|lane| resume_core_lane(lane, &empty))
            .collect();
        &heap_lanes
    };
    let first = &lanes[0];
    let ctx = StageCtx {
        lanes: core_lanes,
        compact_request_rows: false,
        padded_submission_rows: true,
        slot: first.slot,
        generation: first.generation,
        seq,
        tokens: &empty,
        prompt: &empty,
        positions_start: usize::try_from(first.consumed).unwrap_or(0),
        consumed: first.consumed,
        snapshot_consumed: first.consumed,
        pending: -1,
        pages: first.pages,
        state_slot: first.state_slot,
        execution_rows: execution_rows.max(1),
        snapshot_slot: first.state_slot,
        prefix_slot: -1,
        concurrency: plan.concurrency.max(1),
        cache: Some(&model.cache),
        image: None,
        images: &[],
        feature_slot: -1,
        feature_offset: 0,
        image_token,
        audio: None,
        audio_feature_slot: -1,
        audio_feature_offset: 0,
        audio_token: 0,
        sampling: first.sampling,
        max_new_tokens: first.budget,
        eos_ids: eos,
        eos_count: first.eos_count,
        sample: true,
        grammar: None,
    };
    let planned = entry.compiled.plan_graph_skip_resident_masks(
        contract,
        plan,
        &ctx,
        0,
        skip_grammar_slots,
    );
    if let Some(reason) = planned.capacity_refused() {
        anyhow::bail!("{graph}: {reason}");
    }
    if let Some(skipped) = planned.skipped.iter().find(|name| {
        contract.inputs.iter().any(|input| {
            &input.name == *name
                && matches!(
                    input.indexing,
                    ember_core::stage_contract::indexing::SUBMISSION_ROW
                        | ember_core::stage_contract::indexing::REQUEST_ROW
                )
        })
    }) {
        anyhow::bail!("{graph}: required batched resume input {skipped} could not be staged");
    }
    let bytes = planned.total_bytes();
    let mut writes = planned.writes;
    for w in &mut writes {
        w.launch = 0;
    }
    if !consumes_pending {
        if let Some(capacity) = pending_token_capacity {
            for lane in lanes {
                if let Some(write) = sampler_sentinel_write_for_capacity(capacity, 0, lane.slot) {
                    writes.push(write);
                }
            }
        }
    }
    Ok((
        Frame {
            writes,
            host: Vec::new(),
            launch_streams: vec![None, None],
            launches: 1,
            unresolved: Vec::new(),
        },
        Report {
            graph: graph.to_string(),
            bytes,
            skipped: planned.skipped,
            sample: true,
            pending_input: consumes_pending,
            prompt_start: 0,
            prompt_end: 0,
            frame: frame_idx,
            sequence: seq,
            boundary: None,
        },
    ))
}

/// Pre-compiled counterpart of [`prefill_single_rung`] backed by
/// [`CompiledContractCache`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn prefill_single_rung_compiled(
    cache: &mut CompiledContractCache,
    pkg: &PackageContracts,
    plan: &LoadPlan,
    graph: &str,
    lane: &PrefillBatchLaneRef<'_>,
    prompt: &[u32],
    eos: &[u32],
    seq: i64,
    execution_rows: u64,
) -> Result<(Frame, Report)> {
    let model = &pkg.model;
    let (image_token, pending_token_capacity, entry) =
        cache.get_or_compile_named_with_meta(pkg, plan, graph)?;
    let contract = &model.graphs[entry.contract_idx];
    let consumes_pending = entry.consumes_pending;
    let frame_idx = entry.compiled.completion_frame(seq);
    anyhow::ensure!(
        kind::is_prefill(contract.kind),
        "{graph}: expected a prefill graph contract, got kind {}",
        contract.kind
    );
    if lane.tokens.is_empty() {
        anyhow::bail!(
            "{graph}: single-lane prefill rung at slot {} carries zero tokens",
            lane.slot
        );
    }
    let positions_start = usize::try_from(lane.consumed).unwrap_or(0);
    let ctx = StageCtx {
        lanes: &[],
        compact_request_rows: false,
        padded_submission_rows: false,
        slot: lane.slot,
        generation: lane.generation,
        seq,
        tokens: lane.tokens,
        prompt,
        positions_start,
        consumed: lane.consumed,
        snapshot_consumed: lane.consumed,
        pending: -1,
        pages: lane.pages,
        state_slot: lane.state_slot,
        execution_rows: execution_rows.max(1),
        snapshot_slot: 2,
        prefix_slot: 1,
        concurrency: plan.concurrency.max(1),
        cache: Some(&model.cache),
        image: None,
        images: &[],
        feature_slot: -1,
        feature_offset: 0,
        image_token,
        audio: None,
        audio_feature_slot: -1,
        audio_feature_offset: 0,
        audio_token: 0,
        sampling: lane.sampling,
        max_new_tokens: lane.budget,
        eos_ids: eos,
        eos_count: lane.eos_count,
        sample: lane.sample,
        grammar: None,
    };
    let planned =
        entry
            .compiled
            .plan_graph_skip_resident_masks(contract, plan, &ctx, 0, SlotMask::EMPTY);
    if let Some(reason) = planned.capacity_refused() {
        anyhow::bail!("{graph}: {reason}");
    }
    if let Some(skipped) = planned.skipped.iter().find(|name| {
        contract.inputs.iter().any(|input| {
            &input.name == *name
                && matches!(
                    input.indexing,
                    ember_core::stage_contract::indexing::SUBMISSION_ROW
                        | ember_core::stage_contract::indexing::PACKED_TOKEN
                        | ember_core::stage_contract::indexing::REQUEST_ROW
                )
        })
    }) {
        anyhow::bail!("{graph}: required prefill input {skipped} could not be staged");
    }
    let bytes = planned.total_bytes();
    let mut writes = planned.writes;
    for w in &mut writes {
        w.launch = 0;
    }
    if lane.sample && !consumes_pending {
        if let Some(capacity) = pending_token_capacity {
            if let Some(write) = sampler_sentinel_write_for_capacity(capacity, 0, lane.slot) {
                writes.push(write);
            }
        }
    }
    Ok((
        Frame {
            writes,
            host: Vec::new(),
            launch_streams: vec![None, None],
            launches: 1,
            unresolved: Vec::new(),
        },
        Report {
            graph: graph.to_string(),
            bytes,
            skipped: planned.skipped,
            sample: lane.sample,
            pending_input: consumes_pending,
            prompt_start: positions_start,
            prompt_end: positions_start.saturating_add(lane.tokens.len()),
            frame: frame_idx,
            sequence: seq,
            boundary: None,
        },
    ))
}

/// Validate a single-lane prefill rung in `O(1)` with zero `FrameWrite` heap
/// allocations whenever `graph` is `DirectPrefillPlan`-eligible, returning
/// `(Frame::default(), Report, /*deferred=*/ true)` with exact `report.bytes`.
///
/// Falls back cleanly to [`prefill_single_rung_compiled`] (returning
/// `(Frame, Report, false)` or propagating the staging refusal error) whenever
/// `direct_single_prefill_bytes_infallibly` returns `None`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn stage_single_prefill_rung_compiled_deferred(
    cache: &mut CompiledContractCache,
    pkg: &PackageContracts,
    plan: &LoadPlan,
    graph: &str,
    lane: &PrefillBatchLaneRef<'_>,
    prompt: &[u32],
    eos: &[u32],
    seq: i64,
    execution_rows: u64,
) -> Result<(Frame, Report, bool)> {
    let model = &pkg.model;
    let (image_token, pending_token_capacity, entry) =
        cache.get_or_compile_named_with_meta(pkg, plan, graph)?;
    let contract = &model.graphs[entry.contract_idx];
    let consumes_pending = entry.consumes_pending;
    anyhow::ensure!(
        kind::is_prefill(contract.kind),
        "{graph}: expected a prefill graph contract, got kind {}",
        contract.kind
    );
    if lane.tokens.is_empty() {
        anyhow::bail!(
            "{graph}: single-lane prefill rung at slot {} carries zero tokens",
            lane.slot
        );
    }
    let positions_start = usize::try_from(lane.consumed).unwrap_or(0);
    let ctx = StageCtx {
        lanes: &[],
        compact_request_rows: false,
        padded_submission_rows: false,
        slot: lane.slot,
        generation: lane.generation,
        seq,
        tokens: lane.tokens,
        prompt,
        positions_start,
        consumed: lane.consumed,
        snapshot_consumed: lane.consumed,
        pending: -1,
        pages: lane.pages,
        state_slot: lane.state_slot,
        execution_rows: execution_rows.max(1),
        snapshot_slot: 2,
        prefix_slot: 1,
        concurrency: plan.concurrency.max(1),
        cache: Some(&model.cache),
        image: None,
        images: &[],
        feature_slot: -1,
        feature_offset: 0,
        image_token,
        audio: None,
        audio_feature_slot: -1,
        audio_feature_offset: 0,
        audio_token: 0,
        sampling: lane.sampling,
        max_new_tokens: lane.budget,
        eos_ids: eos,
        eos_count: lane.eos_count,
        sample: lane.sample,
        grammar: None,
    };
    let emit_pending_sentinel =
        lane.sample && !consumes_pending && pending_token_capacity.is_some();
    let pages_ok = !lane.pages.is_empty() || !entry.compiled.direct_prefill_has_page_table();
    if pages_ok {
        if let Some(total_bytes) = entry
            .compiled
            .direct_single_prefill_bytes_infallibly(&ctx, emit_pending_sentinel)
        {
            let frame_idx = cache.completion_frame(seq);
            let report = Report {
                graph: graph.to_string(),
                bytes: total_bytes,
                skipped: Vec::new(),
                sample: lane.sample,
                pending_input: consumes_pending,
                prompt_start: positions_start,
                prompt_end: positions_start.saturating_add(lane.tokens.len()),
                frame: frame_idx,
                sequence: seq,
                boundary: None,
            };
            return Ok((Frame::default(), report, true));
        }
    }
    let (frame, report) = prefill_single_rung_compiled(
        cache,
        pkg,
        plan,
        graph,
        lane,
        prompt,
        eos,
        seq,
        execution_rows,
    )?;
    Ok((frame, report, false))
}

/// One lane's exact speculative submission: the completion row key, committed
/// position, pending token, reserved verification length and page window.
///
/// `row` is this lane's compact submission row in the launch (`0..lanes.len()`),
/// while `slot` is its **physical request slot**. The official packer writes
/// `row_slot_ids`, every `REQUEST_ROW` input (state rows, page tables, grammar
/// rows) and the completion record by physical slot (`helios/src/model/
/// packing.rs:542`, `:457-463`, `:637-643`); only `SUBMISSION_ROW` arrays
/// (`row_generations`, `sample_enabled`, prefix limits) are indexed by compact
/// row. A batch lane's stable serving slot is therefore not its submission row:
/// a hole left by a finished sibling makes the two differ, and staging by
/// position writes another request's state and completion row.
#[derive(Clone, Copy, Debug)]
pub struct SpecStageLane<'a> {
    /// Compact submission row (`0..lanes.len()`) this lane occupies.
    pub row: usize,
    /// Physical request slot: `row_slot_ids`, request-row placement, page-table
    /// row and completion row.
    pub slot: i64,
    /// Physical state row the graph reads through `request_state_rows`.
    pub state_slot: i64,
    pub generation: i64,
    pub consumed: i64,
    pub length: usize,
    pub pending: i64,
    pub pages: &'a [i32],
    pub seed: u64,
    pub top_k: i32,
    /// `admission_eos_count` for this lane's launch. Zero when the request
    /// policy makes a stop id ordinary (`mtp::device_eos_count`); the declared
    /// id list still stages from `speculative_round`'s `eos` argument.
    ///
    /// The stager writes one `EosCount` value, at row 0 (`StageCtx`'s
    /// `eos_count`); a multi-lane launch does not yet write this lane's value
    /// at its own row. The one-lane speculative policy never produces one.
    pub eos_count: usize,
}

/// The first physical state row of serving slot `slot` under Flare's layout.
///
/// A request owns `execution_rows` contiguous state rows and the scheduler
/// numbers the slot `1 + slot * execution_rows` (`helios/src/scheduler.rs`,
/// `helios/src/model.rs`). The dense and ABI-4 fifteen-input paths pass one and
/// keep `1 + slot`; an ABI-6 speculative launch passes the catalogue-wide block
/// (eight for DSV41's packed family).
#[must_use]
pub fn speculative_state_slot(slot: i64, execution_rows: u64) -> i64 {
    let rows = i64::try_from(execution_rows.max(1)).unwrap_or(i64::MAX);
    1i64.saturating_add(slot.saturating_mul(rows))
}

/// Static zero-token slice used to carry each speculative lane's verified
/// length without heap-allocating a `Vec<u32>` per lane on every decode round.
const SPECULATIVE_ZERO_TOKENS: [u32; 128] = [0u32; 128];

/// Stage one complete speculative launch for one request. The graph has no
/// token-id input: `query_lengths` is the length the host reserved, and the
/// pending token is already in the request's state row. Copy sources are
/// staged as "no proposals", exactly like the publisher's own first round;
/// native proposals are produced inside the captured operation.
pub fn speculative_round(
    pkg: &PackageContracts,
    plan: &LoadPlan,
    graph: &str,
    lane: SpecStageLane<'_>,
    seq: i64,
    budget: u32,
    sampling: &ember_core::stage::Sampling,
    eos: &[u32],
    execution_rows: u64,
) -> Result<(Frame, Report)> {
    speculative_round_skip_resident_masks(
        pkg,
        plan,
        graph,
        lane,
        seq,
        budget,
        sampling,
        eos,
        execution_rows,
        SlotMask::EMPTY,
    )
}

/// [`speculative_round`] that skips authoring unconstrained
/// `sampling_grammar_mask` rows for physical request slots whose bit is set in
/// `skip_unconstrained_grammar_slots` (slots `< 512`). Passing
/// [`SlotMask::EMPTY`] is byte-identical to [`speculative_round`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn speculative_round_skip_resident_masks(
    pkg: &PackageContracts,
    plan: &LoadPlan,
    graph: &str,
    lane: SpecStageLane<'_>,
    seq: i64,
    budget: u32,
    sampling: &ember_core::stage::Sampling,
    eos: &[u32],
    execution_rows: u64,
    skip_unconstrained_grammar_slots: SlotMask,
) -> Result<(Frame, Report)> {
    let model = &pkg.model;
    let contract = model
        .graphs
        .iter()
        .find(|c| c.name == graph)
        .with_context(|| format!("the package declares no graph named {graph}"))?;
    if contract.kind != kind::SPECULATIVE {
        anyhow::bail!(
            "{graph} has operation {}, not a complete speculative operation",
            contract.kind
        );
    }
    if lane.length == 0 {
        anyhow::bail!("a speculative round needs a positive reserved length");
    }
    let overflow_placeholders =
        (lane.length > SPECULATIVE_ZERO_TOKENS.len()).then(|| vec![0u32; lane.length]);
    let placeholders: &[u32] = SPECULATIVE_ZERO_TOKENS
        .get(..lane.length)
        .unwrap_or_else(|| overflow_placeholders.as_deref().expect("overflow"));
    let empty: [u32; 0] = [];
    let ctx = StageCtx {
        lanes: &[],
        compact_request_rows: false,
        padded_submission_rows: false,
        slot: lane.slot,
        generation: lane.generation,
        seq,
        // Only `query_lengths` reads this slice on a speculative graph; the
        // captured operation has no prompt-token input.
        tokens: placeholders,
        prompt: &empty,
        positions_start: lane.consumed as usize,
        consumed: lane.consumed,
        snapshot_consumed: lane.consumed,
        pending: lane.pending,
        pages: lane.pages,
        state_slot: lane.state_slot,
        execution_rows: execution_rows.max(1),
        snapshot_slot: 2,
        prefix_slot: 1,
        concurrency: plan.concurrency.max(1),
        cache: Some(&model.cache),
        image: None,
        images: &[],
        feature_slot: -1,
        feature_offset: 0,
        image_token: pkg
            .frontend
            .image
            .and_then(|i| i.image_token_id)
            .or(model.frontend.image_token.map(|t| t as u32))
            .unwrap_or(ember_core::stage::IMAGE_TOKEN),
        audio: None,
        audio_feature_slot: -1,
        audio_feature_offset: 0,
        audio_token: 0,
        sampling,
        max_new_tokens: budget,
        eos_ids: eos,
        eos_count: lane.eos_count,
        sample: true,
        grammar: None,
    };
    let planned = ember_core::stage_contract::plan_graph_skip_resident_masks(
        contract,
        plan,
        &ctx,
        0,
        skip_unconstrained_grammar_slots,
    );
    if let Some(reason) = planned.capacity_refused() {
        anyhow::bail!("{graph}: {reason}");
    }
    if !planned.skipped.is_empty() {
        anyhow::bail!(
            "{graph}: speculative inputs [{}] cannot be staged",
            planned.skipped.join(", ")
        );
    }
    let bytes = planned.total_bytes();
    let mut writes = planned.writes;
    for write in &mut writes {
        write.launch = 0;
    }
    Ok((
        Frame {
            writes,
            host: Vec::new(),
            launch_streams: vec![None, None],
            launches: 1,
            unresolved: Vec::new(),
        },
        Report {
            graph: graph.to_string(),
            bytes,
            skipped: planned.skipped,
            sample: true,
            pending_input: consumes_pending_page(contract),
            prompt_start: 0,
            prompt_end: 0,
            frame: ember_core::stage_contract::completion_frame(plan, seq),
            sequence: seq,
            boundary: None,
        },
    ))
}

/// Compiled equivalent of [`speculative_round_skip_resident_masks`] using
/// [`CompiledContractCache`] to eliminate per-round graph-table scans,
/// `PlanLookup` `HashMap` construction, and `completion_records` /
/// `consumes_pending_page` scans on single-request C=1 MTP rounds.
#[allow(clippy::too_many_arguments)]
pub(crate) fn speculative_round_compiled_skip_resident_masks(
    cache: &mut CompiledContractCache,
    pkg: &PackageContracts,
    plan: &LoadPlan,
    graph: &str,
    lane: SpecStageLane<'_>,
    seq: i64,
    budget: u32,
    sampling: &ember_core::stage::Sampling,
    eos: &[u32],
    execution_rows: u64,
    skip_unconstrained_grammar_slots: SlotMask,
) -> Result<(Frame, Report)> {
    let model = &pkg.model;
    let (image_token, _pending_cap, entry) =
        cache.get_or_compile_named_with_meta(pkg, plan, graph)?;
    let contract = &model.graphs[entry.contract_idx];
    let consumes_pending = entry.consumes_pending;
    let frame_idx = entry.compiled.completion_frame(seq);
    if contract.kind != kind::SPECULATIVE {
        anyhow::bail!(
            "{graph} has operation {}, not a complete speculative operation",
            contract.kind
        );
    }
    if lane.length == 0 {
        anyhow::bail!("a speculative round needs a positive reserved length");
    }
    let overflow_placeholders =
        (lane.length > SPECULATIVE_ZERO_TOKENS.len()).then(|| vec![0u32; lane.length]);
    let placeholders: &[u32] = SPECULATIVE_ZERO_TOKENS
        .get(..lane.length)
        .unwrap_or_else(|| overflow_placeholders.as_deref().expect("overflow"));
    let empty: [u32; 0] = [];
    let ctx = StageCtx {
        lanes: &[],
        compact_request_rows: false,
        padded_submission_rows: false,
        slot: lane.slot,
        generation: lane.generation,
        seq,
        tokens: placeholders,
        prompt: &empty,
        positions_start: lane.consumed as usize,
        consumed: lane.consumed,
        snapshot_consumed: lane.consumed,
        pending: lane.pending,
        pages: lane.pages,
        state_slot: lane.state_slot,
        execution_rows: execution_rows.max(1),
        snapshot_slot: 2,
        prefix_slot: 1,
        concurrency: plan.concurrency.max(1),
        cache: Some(&model.cache),
        image: None,
        images: &[],
        feature_slot: -1,
        feature_offset: 0,
        image_token,
        audio: None,
        audio_feature_slot: -1,
        audio_feature_offset: 0,
        audio_token: 0,
        sampling,
        max_new_tokens: budget,
        eos_ids: eos,
        eos_count: lane.eos_count,
        sample: true,
        grammar: None,
    };
    let planned = entry.compiled.plan_graph_skip_resident_masks(
        contract,
        plan,
        &ctx,
        0,
        skip_unconstrained_grammar_slots,
    );
    if let Some(reason) = planned.capacity_refused() {
        anyhow::bail!("{graph}: {reason}");
    }
    if !planned.skipped.is_empty() {
        anyhow::bail!(
            "{graph}: speculative inputs [{}] cannot be staged",
            planned.skipped.join(", ")
        );
    }
    let bytes = planned.total_bytes();
    let mut writes = planned.writes;
    for write in &mut writes {
        write.launch = 0;
    }
    Ok((
        Frame {
            writes,
            host: Vec::new(),
            launch_streams: vec![None, None],
            launches: 1,
            unresolved: Vec::new(),
        },
        Report {
            graph: graph.to_string(),
            bytes,
            skipped: planned.skipped,
            sample: true,
            pending_input: consumes_pending,
            prompt_start: 0,
            prompt_end: 0,
            frame: frame_idx,
            sequence: seq,
            boundary: None,
        },
    ))
}

/// Stage one complete speculative launch for several lanes.
///
/// One captured `speculative{B}x{W}` launch verifies every admitted lane: the
/// graph emits `row_slot_ids`, `request_state_rows`, `row_generations`,
/// `query_lengths`, both page tables and the copy/grammar rows per submission
/// row. `lanes` must therefore be in the order the host will read completion
/// rows and each `length` must be that lane's own reserved verification width,
/// not the graph's width. `row` is the compact submission position and `slot`
/// the physical request slot: the official packer writes `row_slot_ids` and
/// every `REQUEST_ROW` input (state block, page table, grammar row) by physical
/// slot (`helios/src/model/packing.rs:542,637-643`), while submission arrays
/// (`row_generations`, `sample_enabled`, prefix limits) are indexed by compact
/// row and padded to the request capacity with `binding.padding`
/// (`packing.rs:457-475`). A lane that is not part of the wave is omitted rather
/// than padded into row 0.
///
/// Copy drafting is not produced by this runtime: every lane's copy row is
/// staged as "no proposals" (`-1` ids, count 0) and its grammar mask as the
/// disabled `-1` row. A constrained lane is refused with `--mtp` before it can
/// reach this function.
#[cfg_attr(not(test), allow(dead_code))]
pub fn speculative_batch(
    pkg: &PackageContracts,
    plan: &LoadPlan,
    graph: &str,
    lanes: &[SpecStageLane<'_>],
    seq: i64,
    budget: u32,
    sampling: &ember_core::stage::Sampling,
    eos: &[u32],
    execution_rows: u64,
) -> Result<(Frame, Report)> {
    speculative_batch_with_resident_masks(
        pkg,
        plan,
        graph,
        lanes,
        seq,
        budget,
        sampling,
        eos,
        execution_rows,
        SlotMask::EMPTY,
    )
}

/// Validate `lanes` against `spec` and `device_prefix`, build the stack-backed
/// `StageCtx` (zero heap allocation for `lanes.len() <= 32`), and run `f`.
///
/// Shared by [`speculative_batch_with_resident_masks`],
/// [`speculative_batch_compiled_with_resident_masks`], and direct resident
/// wave packing so every speculative staging entry point enforces identical
/// lane, slot, ceiling, and packed-capacity invariants.
#[allow(clippy::too_many_arguments)]
pub(crate) fn with_validated_spec_stage_ctx<R>(
    pkg: &PackageContracts,
    plan: &LoadPlan,
    graph: &str,
    spec: ember_core::mtp::SpecGraph,
    device_prefix: bool,
    lanes: &[SpecStageLane<'_>],
    seq: i64,
    budget: u32,
    sampling: &ember_core::stage::Sampling,
    eos: &[u32],
    execution_rows: u64,
    f: impl FnOnce(&StageCtx<'_>) -> Result<R>,
) -> Result<R> {
    if lanes.is_empty() {
        anyhow::bail!("a speculative wave needs at least one lane");
    }
    if lanes.len() > spec.batch {
        anyhow::bail!(
            "{graph} captures {} request row(s), but the wave has {} lane(s)",
            spec.batch,
            lanes.len()
        );
    }
    let mut overflow_placeholders: Vec<Vec<u32>> = Vec::new();
    let mut total_rows = 0usize;
    let mut seen_slots_mask = SlotMask::EMPTY;
    let mut seen_high_slots: Option<std::collections::HashSet<i64>> = None;
    let is_split_verify = ember_core::mtp::SplitSpecGraph::from_name(
        ember_core::strip_logical_decode_graph_prefix(graph),
    )
    .is_some_and(|s| s.phase == ember_core::mtp::SplitPhase::Verify);
    let lane_limit = if is_split_verify && spec.width > spec.drafts.saturating_add(1) {
        spec.width
    } else {
        spec.lane_limit()
    };
    for (row, lane) in lanes.iter().enumerate() {
        if lane.length == 0 {
            anyhow::bail!("speculative lane {row} has no reserved inputs");
        }
        if lane.length > lane_limit {
            anyhow::bail!(
                "speculative lane {row} reserves {} input(s), past {graph}'s {lane_limit} lane limit",
                lane.length,
            );
        }
        if lane.row != row {
            anyhow::bail!(
                "speculative lane {row} must occupy compact submission row {row}, not {}",
                lane.row
            );
        }
        if lane.slot < 0 {
            anyhow::bail!(
                "speculative lane {row} has no physical request slot (slot {})",
                lane.slot
            );
        }
        let duplicate = if (lane.slot as u64) < SlotMask::CAPACITY as u64 {
            let slot = lane.slot as usize;
            let dup = seen_slots_mask.contains(slot);
            seen_slots_mask.set(slot);
            dup
        } else {
            !seen_high_slots
                .get_or_insert_with(std::collections::HashSet::new)
                .insert(lane.slot)
        };
        if duplicate {
            anyhow::bail!(
                "speculative lane {row} names physical slot {} a sibling already owns",
                lane.slot
            );
        }
        total_rows = total_rows
            .checked_add(lane.length)
            .ok_or_else(|| anyhow::anyhow!("speculative query length total overflowed"))?;
        if lane.length > SPECULATIVE_ZERO_TOKENS.len() {
            overflow_placeholders.push(vec![0u32; lane.length]);
        }
    }
    if !device_prefix && total_rows > spec.packed {
        anyhow::bail!(
            "the wave reserves {total_rows} row(s), past {graph}'s packed capacity {}",
            spec.packed
        );
    }
    let empty: [u32; 0] = [];
    let empty_pages: [i32; 0] = [];
    fn core_lane_from_spec<'a>(
        lane: &SpecStageLane<'a>,
        overflow: &mut std::slice::Iter<'a, Vec<u32>>,
    ) -> ember_core::stage_contract::Lane<'a> {
        let tokens: &'a [u32] = SPECULATIVE_ZERO_TOKENS
            .get(..lane.length)
            .unwrap_or_else(|| {
                overflow
                    .next()
                    .expect("overflow placeholder allocated for wide lane")
                    .as_slice()
            });
        ember_core::stage_contract::Lane {
            slot: lane.slot,
            generation: lane.generation,
            consumed: lane.consumed,
            pending: lane.pending,
            tokens,
            pages: lane.pages,
            state_slot: lane.state_slot,
            seed: lane.seed,
            top_k: lane.top_k,
            sample: true,
            eos_count: lane.eos_count,
        }
    }
    let mut overflow_iter = overflow_placeholders.iter();
    const INLINE_LANES: usize = 32;
    let mut stack_lanes = [ember_core::stage_contract::Lane {
        slot: 0,
        generation: 0,
        consumed: 0,
        pending: 0,
        tokens: &empty,
        pages: &empty_pages,
        state_slot: 0,
        seed: 0,
        top_k: 0,
        sample: true,
        eos_count: 0,
    }; INLINE_LANES];
    let heap_lanes: Vec<ember_core::stage_contract::Lane<'_>>;
    let core_lanes: &[ember_core::stage_contract::Lane<'_>] = if lanes.len() <= INLINE_LANES {
        for (dst, lane) in stack_lanes.iter_mut().zip(lanes) {
            *dst = core_lane_from_spec(lane, &mut overflow_iter);
        }
        &stack_lanes[..lanes.len()]
    } else {
        heap_lanes = lanes
            .iter()
            .map(|lane| core_lane_from_spec(lane, &mut overflow_iter))
            .collect();
        &heap_lanes
    };
    let model = &pkg.model;
    let ctx = StageCtx {
        lanes: core_lanes,
        compact_request_rows: false,
        padded_submission_rows: true,
        slot: 0,
        generation: 1,
        seq,
        tokens: &empty,
        prompt: &empty,
        positions_start: 0,
        consumed: 0,
        snapshot_consumed: 0,
        pending: -1,
        pages: &empty_pages,
        state_slot: 1,
        execution_rows: execution_rows.max(1),
        snapshot_slot: 2,
        prefix_slot: 1,
        concurrency: plan.concurrency.max(1),
        cache: Some(&model.cache),
        image: None,
        images: &[],
        feature_slot: -1,
        feature_offset: 0,
        image_token: pkg
            .frontend
            .image
            .and_then(|i| i.image_token_id)
            .or(model.frontend.image_token.map(|t| t as u32))
            .unwrap_or(ember_core::stage::IMAGE_TOKEN),
        audio: None,
        audio_feature_slot: -1,
        audio_feature_offset: 0,
        audio_token: 0,
        sampling,
        max_new_tokens: budget,
        eos_ids: eos,
        eos_count: eos.len(),
        sample: true,
        grammar: None,
    };
    f(&ctx)
}

/// [`speculative_batch_with_resident_masks`] backed by a pre-compiled
/// [`ember_core::stage_contract::CompiledGraphStage`], eliminating per-round
/// graph, buffer, allocation, and page-table scans while producing a
/// byte-identical [`Frame`] and [`Report`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn speculative_batch_compiled_with_resident_masks(
    compiled: &ember_core::stage_contract::CompiledGraphStage,
    contract: &ember_core::GraphContract,
    spec: ember_core::mtp::SpecGraph,
    pkg: &PackageContracts,
    plan: &LoadPlan,
    graph: &str,
    lanes: &[SpecStageLane<'_>],
    seq: i64,
    budget: u32,
    sampling: &ember_core::stage::Sampling,
    eos: &[u32],
    execution_rows: u64,
    skip_unconstrained_grammar_slots: SlotMask,
) -> Result<(Frame, Report)> {
    if compiled.graph_kind() != kind::SPECULATIVE {
        anyhow::bail!(
            "{graph} has operation {}, not a complete speculative operation",
            compiled.graph_kind()
        );
    }
    with_validated_spec_stage_ctx(
        pkg,
        plan,
        graph,
        spec,
        compiled.device_prefix(),
        lanes,
        seq,
        budget,
        sampling,
        eos,
        execution_rows,
        |ctx| {
            let planned = compiled.plan_graph_skip_resident_masks(
                contract,
                plan,
                ctx,
                0,
                skip_unconstrained_grammar_slots,
            );
            if let Some(reason) = planned.capacity_refused() {
                anyhow::bail!("{graph}: {reason}");
            }
            if !planned.skipped.is_empty() {
                anyhow::bail!(
                    "{graph}: speculative inputs [{}] cannot be staged per lane",
                    planned.skipped.join(", ")
                );
            }
            let bytes = planned.total_bytes();
            let mut writes = planned.writes;
            for write in &mut writes {
                write.launch = 0;
            }
            Ok((
                Frame {
                    writes,
                    host: Vec::new(),
                    launch_streams: vec![None, None],
                    launches: 1,
                    unresolved: Vec::new(),
                },
                Report {
                    graph: graph.to_string(),
                    bytes,
                    skipped: planned.skipped,
                    sample: true,
                    pending_input: compiled.consumes_pending(),
                    prompt_start: 0,
                    prompt_end: 0,
                    frame: compiled.completion_frame(seq),
                    sequence: seq,
                    boundary: None,
                },
            ))
        },
    )
}

/// [`speculative_batch`] that skips authoring unconstrained
/// `sampling_grammar_mask` rows for physical request slots whose bit is set in
/// `skip_unconstrained_grammar_slots` (slots `< 512`). Passing
/// [`SlotMask::EMPTY`] is byte-identical to [`speculative_batch`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn speculative_batch_with_resident_masks(
    pkg: &PackageContracts,
    plan: &LoadPlan,
    graph: &str,
    lanes: &[SpecStageLane<'_>],
    seq: i64,
    budget: u32,
    sampling: &ember_core::stage::Sampling,
    eos: &[u32],
    execution_rows: u64,
    skip_unconstrained_grammar_slots: SlotMask,
) -> Result<(Frame, Report)> {
    let model = &pkg.model;
    let contract = model
        .graphs
        .iter()
        .find(|c| c.name == graph)
        .with_context(|| format!("the package declares no graph named {graph}"))?;
    if contract.kind != kind::SPECULATIVE {
        anyhow::bail!(
            "{graph} has operation {}, not a complete speculative operation",
            contract.kind
        );
    }
    if lanes.is_empty() {
        anyhow::bail!("a speculative wave needs at least one lane");
    }
    let base_name = ember_core::strip_logical_decode_graph_prefix(graph);
    let spec = ember_core::mtp::SpecGraph::from_any_name(base_name)
        .map(|(_, spec)| spec)
        .with_context(|| format!("{graph} is not a captured speculative graph"))?;
    let device_prefix = contract
        .inputs
        .iter()
        .any(ember_core::ContractInput::is_speculative_prefix_limit);
    with_validated_spec_stage_ctx(
        pkg,
        plan,
        graph,
        spec,
        device_prefix,
        lanes,
        seq,
        budget,
        sampling,
        eos,
        execution_rows,
        |ctx| {
            let planned = ember_core::stage_contract::plan_graph_skip_resident_masks(
                contract,
                plan,
                ctx,
                0,
                skip_unconstrained_grammar_slots,
            );
            if let Some(reason) = planned.capacity_refused() {
                anyhow::bail!("{graph}: {reason}");
            }
            if !planned.skipped.is_empty() {
                anyhow::bail!(
                    "{graph}: speculative inputs [{}] cannot be staged per lane",
                    planned.skipped.join(", ")
                );
            }
            let bytes = planned.total_bytes();
            let mut writes = planned.writes;
            for write in &mut writes {
                write.launch = 0;
            }
            Ok((
                Frame {
                    writes,
                    host: Vec::new(),
                    launch_streams: vec![None, None],
                    launches: 1,
                    unresolved: Vec::new(),
                },
                Report {
                    graph: graph.to_string(),
                    bytes,
                    skipped: planned.skipped,
                    sample: true,
                    pending_input: consumes_pending_page(contract),
                    prompt_start: 0,
                    prompt_end: 0,
                    frame: ember_core::stage_contract::completion_frame(plan, seq),
                    sequence: seq,
                    boundary: None,
                },
            ))
        },
    )
}

/// The decode graph's inputs that stage one sampling or budget value for the whole
/// submission: `SamplingSeed` (22), `SamplingParameters` (23), `SamplingTopK` (24)
/// and `MaxNewTokens` (25).
///
/// `SamplingSeed` (22) and `SamplingTopK` (24) are per-lane in the official
/// packer (`helios/src/model/packing.rs:670-671`, commit `18b16e17`) and are
/// staged per active row by `stage_contract::batched_values`, so they are not
/// in this list. `SamplingParameters` (23) is the six-float block and
/// `MaxNewTokens` (25) is the budget: each is one staged value every row reads.
/// No package in the store binds them on a batched decode today
/// (`admission_parameters` and friends are written per lane by each lane's own
/// `init` launch); this is the tripwire for a package that does.
pub fn shared_sampling_inputs(contract: &ember_core::GraphContract) -> Vec<&str> {
    const SHARED: [u64; 2] = [23, 25];
    contract
        .inputs
        .iter()
        .filter(|i| SHARED.contains(&i.source))
        .map(|i| i.name.as_str())
        .collect()
}

/// Whether a batched decode launch can be staged correctly for these lanes.
///
/// `None` when the graph binds no shared sampling input (every lane already carries
/// its own settings through its init admission), or when every lane resolved the
/// same settings - the one shared write is then every lane's own value. `Some`
/// otherwise: the caller must refuse the batch rather than decode it all with
/// lane 0's values.
#[cfg(test)]
pub fn shared_sampling_conflict(
    contract: &ember_core::GraphContract,
    lanes: &[BatchLane],
) -> Option<String> {
    if lanes.len() < 2 {
        return None;
    }
    let refs: Vec<BatchLaneRef<'_>> = lanes.iter().map(BatchLane::as_ref).collect();
    shared_sampling_conflict_refs(contract, &refs)
}

pub(crate) fn has_shared_sampling_input(contract: &ember_core::GraphContract) -> bool {
    contract.inputs.iter().any(|i| matches!(i.source, 23 | 25))
}

pub fn shared_sampling_conflict_refs(
    contract: &ember_core::GraphContract,
    lanes: &[BatchLaneRef<'_>],
) -> Option<String> {
    if lanes.len() < 2 || !has_shared_sampling_input(contract) {
        return None;
    }
    let first = &lanes[0];
    if lanes[1..]
        .iter()
        .all(|l| l.sampling.same_distribution(first.sampling) && l.budget == first.budget)
    {
        return None;
    }
    let shared = shared_sampling_inputs(contract);
    Some(format!(
        "the decode graph {} binds [{}] as one value for the whole batch, so lanes \
         may not disagree on sampling settings or max_tokens",
        contract.name,
        shared.join(", ")
    ))
}

/// Whether the package's batched decode graphs bind a shared sampling input.
///
/// Computed once at boot so the HTTP admission seam can reject a request whose
/// settings disagree with the lanes already admitted (`docs/48-batch-mixed-settings.md`).
/// The batched decode graph is the narrowest text `decodeN`; a package exported
/// speculative-only declares none and batches every step on its speculative
/// graphs, so those answer instead (`docs/design/mtp-only-packages.md`). A
/// package with neither answers `true`: refusing mixed settings on a package
/// with nothing to stage is harmless, staging them shared is not.
pub fn decode_binds_shared_sampling(pkg: &PackageContracts) -> bool {
    let model = &pkg.model;
    if let Some(graph) =
        smallest_decode(model).and_then(|name| model.graphs.iter().find(|g| g.name == name))
    {
        return has_shared_sampling_input(graph);
    }
    // A kind-8 graph outside the served speculative name families is
    // present/not used, so it must not answer for the graphs a wave stages.
    let mut speculative = model
        .graphs
        .iter()
        .filter(|graph| {
            graph.kind == kind::SPECULATIVE && ember_core::mtp::is_any_speculative_name(&graph.name)
        })
        .peekable();
    speculative.peek().is_none() || speculative.any(has_shared_sampling_input)
}

#[cfg(test)]
mod batch_fastpath_tests {
    use super::*;

    #[test]
    fn shared_sampling_conflict_refs_fast_path_matches_input_presence_and_agreement() {
        let make_contract = |sources: &[u64]| ember_core::GraphContract {
            name: "decode4".into(),
            kind: 5,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            pending_token: None,
            inputs: sources
                .iter()
                .enumerate()
                .map(|(i, &source)| ember_core::ContractInput {
                    name: format!("in_{i}"),
                    source,
                    indexing: 2,
                    value_offset: 0,
                    padding: 0,
                    tensor: None,
                })
                .collect(),
        };
        let samp_a = ember_core::stage::Sampling::default();
        let samp_b = ember_core::stage::Sampling {
            temperature: samp_a.temperature + 0.5,
            ..Default::default()
        };
        let tok = [1u32];
        let pages = [0i32];
        fn make_lane<'a>(
            slot: i64,
            tokens: &'a [u32],
            pages: &'a [i32],
            sampling: &'a ember_core::stage::Sampling,
            budget: u32,
        ) -> BatchLaneRef<'a> {
            BatchLaneRef {
                slot,
                state_slot: slot + 1,
                generation: 1,
                consumed: 4,
                pending: 1,
                tokens,
                pages,
                sampling,
                budget,
            }
        }

        let no_shared = make_contract(&[1, 22, 24]);
        let disagree = [
            make_lane(0, &tok, &pages, &samp_a, 16),
            make_lane(1, &tok, &pages, &samp_b, 32),
        ];
        assert!(shared_sampling_conflict_refs(&no_shared, &disagree).is_none());

        let with_shared = make_contract(&[1, 23, 25]);
        let agree = [
            make_lane(0, &tok, &pages, &samp_a, 16),
            make_lane(1, &tok, &pages, &samp_a, 16),
        ];
        assert!(shared_sampling_conflict_refs(&with_shared, &agree).is_none());
        let conflict = shared_sampling_conflict_refs(&with_shared, &disagree).unwrap();
        assert!(conflict.contains("in_1, in_2"));
    }

    #[test]
    fn compiled_dense_batch_matches_uncompiled_frame_and_report_byte_for_byte() {
        let (pkg, plan) = crate::contract_spec::measured_gb202();
        let graph = pkg
            .model
            .graphs
            .iter()
            .find(|g| g.kind == kind::DECODE)
            .expect("gb202 decode graph")
            .name
            .clone();
        let compiled = CompiledDenseGraph::compile(&pkg, &plan, &graph).unwrap();
        let sampling = ember_core::stage::Sampling::default();
        let toks: Vec<[u32; 1]> = (0..4).map(|i| [100 + i]).collect();
        let pages: Vec<Vec<i32>> = (0..4i32)
            .map(|i| (0..8i32).map(|p| i * 16 + p).collect())
            .collect();
        let lanes: Vec<BatchLaneRef<'_>> = (0..4)
            .map(|i| BatchLaneRef {
                slot: i as i64,
                state_slot: 1 + i as i64,
                generation: 1,
                consumed: 32 + i as i64,
                pending: 100 + i as i64,
                tokens: &toks[i],
                pages: &pages[i],
                sampling: &sampling,
                budget: 128,
            })
            .collect();
        for padded in [false, true] {
            for skip_mask in [SlotMask::EMPTY, SlotMask::ALL] {
                let (ref_fr, ref_rep) = decode_batch_refs_skip_grammar(
                    &pkg,
                    &plan,
                    &graph,
                    &lanes,
                    &sampling,
                    128,
                    &[2],
                    42,
                    DecodeStaging::PhysicalSlot,
                    padded,
                    skip_mask,
                )
                .unwrap();
                let (got_fr, got_rep) = decode_batch_compiled_refs_skip_grammar(
                    &compiled,
                    &pkg,
                    &plan,
                    &graph,
                    &lanes,
                    &sampling,
                    128,
                    &[2],
                    42,
                    DecodeStaging::PhysicalSlot,
                    padded,
                    skip_mask,
                )
                .unwrap();
                assert_eq!(got_fr.writes, ref_fr.writes);
                assert_eq!(got_rep.graph, ref_rep.graph);
                assert_eq!(got_rep.bytes, ref_rep.bytes);
                assert_eq!(got_rep.skipped, ref_rep.skipped);
                assert_eq!(got_rep.pending_input, ref_rep.pending_input);
                assert_eq!(got_rep.frame, ref_rep.frame);
                assert_eq!(got_rep.sequence, ref_rep.sequence);
            }
        }
    }
}
