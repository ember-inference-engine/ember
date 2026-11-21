//! Batched decode, prefill and speculative staging. Moved out of
//! `contract_stage.rs` unchanged.
use super::*;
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
    let model = &pkg.model;
    let frontend = &pkg.frontend;
    let contract = model
        .graphs
        .iter()
        .find(|c| c.name == graph)
        .with_context(|| format!("the package declares no graph named {graph}"))?;
    if let Some(message) = shared_sampling_conflict(contract, lanes) {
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
    // readback is unchanged.
    if plan
        .buffers
        .iter()
        .any(|buffer| buffer.name == "request_pending_token")
    {
        if let Some(lane) = lanes.iter().find(|lane| lane.pending < 0) {
            anyhow::bail!(
                "decode lane at slot {} has no published token (pending {}); the sampling prefill \
                 must settle a no-publication lane before decode",
                lane.slot,
                lane.pending
            );
        }
    }
    let core_lanes: Vec<ember_core::stage_contract::Lane<'_>> = lanes
        .iter()
        .map(|l| ember_core::stage_contract::Lane {
            slot: l.slot,
            generation: l.generation,
            consumed: l.consumed,
            pending: l.pending,
            tokens: &l.tokens,
            pages: &l.pages,
            state_slot: l.state_slot,
            seed: l.sampling.seed,
            top_k: l.sampling.top_k,
            // A decode step samples every live lane; its sampling settings were
            // admitted with the lane.
            sample: true,
            eos_count: eos.len(),
        })
        .collect();
    let empty: [u32; 0] = [];
    let empty_pages: [i32; 0] = [];
    let ctx = StageCtx {
        lanes: &core_lanes,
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
    let planned = ember_core::stage_contract::plan_graph(contract, plan, &ctx, 0);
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
    if !planned.skipped.is_empty() && std::env::var("EMBER_TRACE_LADDER").is_ok() {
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
        for lane in lanes {
            if let Some(write) = sampler_sentinel_write(plan, 0, lane.slot) {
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

/// Stage one packed prefill launch for a whole cohort.
///
/// Each [`BatchLane::tokens`] is that lane's chunk for this launch, `consumed`
/// is its absolute offset at the chunk start, and `pages` is the lane's full
/// page list. `sample[k]` is true only for a lane whose final chunk is in this
/// launch: a packed prefill that samples a lane halfway through its prompt
/// publishes that partial record, and the lane then decodes from it.
///
/// This is the stager the latent `kind == 4` path in `StageCtx { lanes }` was
/// built for. It does not choose the graph: the serving gate must have checked
/// the graph's declared `batch_capacity` and packed-token capacity first. The
/// graph's own staged buffers are checked here (`capacity_refused`), so a
/// narrow capture is a named refusal rather than a write into the next
/// allocation.
#[allow(clippy::too_many_arguments)]
pub fn prefill_batch(
    pkg: &PackageContracts,
    plan: &LoadPlan,
    graph: &str,
    lanes: &[BatchLane],
    sample: &[bool],
    seq: i64,
) -> Result<(Frame, Report)> {
    if lanes.is_empty() {
        anyhow::bail!("a cohort prefill needs at least one lane");
    }
    if lanes.len() != sample.len() {
        anyhow::bail!(
            "a cohort prefill has {} lane(s) but {} sample flag(s)",
            lanes.len(),
            sample.len()
        );
    }
    let contract = pkg
        .model
        .graphs
        .iter()
        .find(|candidate| candidate.name == graph)
        .ok_or_else(|| anyhow::anyhow!("the package declares no graph {graph}"))?;
    if contract.kind != kind::PREFILL {
        anyhow::bail!("{graph} is operation {}, not a prefill", contract.kind);
    }
    let first = &lanes[0];
    if lanes.iter().any(|lane| {
        !lane.sampling.same_distribution(&first.sampling) || lane.budget != first.budget
    }) {
        anyhow::bail!(
            "{graph}: cohort lanes disagree on sampling or budget, which this graph stages \
             once for the launch"
        );
    }
    let total_tokens: usize = lanes.iter().map(|lane| lane.tokens.len()).sum();
    if total_tokens == 0 {
        anyhow::bail!("{graph}: a cohort prefill needs at least one token");
    }
    if let Some(capacity) = prefill_graph_capacity(contract, plan) {
        if total_tokens > capacity {
            anyhow::bail!(
                "{graph}: {total_tokens} packed token(s) exceed the graph's staged capacity \
                 {capacity}"
            );
        }
    }
    let core_lanes: Vec<ember_core::stage_contract::Lane<'_>> = lanes
        .iter()
        .zip(sample)
        .map(|(lane, sample)| ember_core::stage_contract::Lane {
            slot: lane.slot,
            generation: lane.generation,
            consumed: lane.consumed,
            pending: lane.pending,
            tokens: &lane.tokens,
            pages: &lane.pages,
            state_slot: lane.state_slot,
            seed: lane.sampling.seed,
            top_k: lane.sampling.top_k,
            sample: *sample,
            eos_count: pkg.frontend.eos_token_ids.len(),
        })
        .collect();
    let empty: [u32; 0] = [];
    let empty_pages: [i32; 0] = [];
    let ctx = StageCtx {
        lanes: &core_lanes,
        compact_request_rows: false,
        padded_submission_rows: false,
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
        cache: Some(&pkg.model.cache),
        image: None,
        images: &[],
        feature_slot: -1,
        feature_offset: 0,
        image_token: pkg
            .frontend
            .image
            .and_then(|i| i.image_token_id)
            .or(pkg.model.frontend.image_token.map(|t| t as u32))
            .unwrap_or(ember_core::stage::IMAGE_TOKEN),
        audio: None,
        audio_feature_slot: -1,
        audio_feature_offset: 0,
        audio_token: pkg.model.audio.as_ref().map_or(0, |a| a.audio_token),
        sampling: &first.sampling,
        max_new_tokens: first.budget,
        eos_ids: &pkg.frontend.eos_token_ids,
        eos_count: pkg.frontend.eos_token_ids.len(),
        sample: sample.iter().any(|flag| *flag),
        grammar: None,
    };
    let planned = ember_core::plan_graph(contract, plan, &ctx, 0);
    if let Some(reason) = planned.capacity_refused() {
        anyhow::bail!("{graph}: {reason}");
    }
    let prompt_start = lanes
        .iter()
        .map(|l| l.consumed.max(0) as usize)
        .min()
        .unwrap_or(0);
    let prompt_end = lanes
        .iter()
        .map(|l| l.consumed.max(0) as usize + l.tokens.len())
        .max()
        .unwrap_or(0);
    let bytes = planned.total_bytes();
    Ok((
        Frame {
            writes: planned.writes,
            host: Vec::new(),
            launch_streams: vec![None; 2],
            launches: 1,
            unresolved: Vec::new(),
        },
        Report {
            graph: graph.to_string(),
            bytes,
            skipped: planned.skipped,
            sample: sample.iter().any(|flag| *flag),
            pending_input: consumes_pending_page(contract),
            prompt_start,
            prompt_end,
            frame: ember_core::stage_contract::completion_frame(plan, seq),
            sequence: seq,
            boundary: None,
        },
    ))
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
    let placeholders = vec![0u32; lane.length];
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
        tokens: &placeholders,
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
    let planned = ember_core::stage_contract::plan_graph(contract, plan, &ctx, 0);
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
    let spec = ember_core::mtp::SpecGraph::from_name(graph)
        .with_context(|| format!("{graph} is not a captured speculative graph"))?;
    // Upstream ABI 6's packed graphs stage immutable per-lane ceilings and the
    // captured program allocates within its physical row budget. Ceilings may
    // therefore sum above `P`; only the exact `query_lengths` form must fit.
    let device_prefix = contract
        .inputs
        .iter()
        .any(ember_core::ContractInput::is_speculative_prefix_limit);
    if lanes.len() > spec.batch {
        anyhow::bail!(
            "{graph} captures {} request row(s), but the wave has {} lane(s)",
            spec.batch,
            lanes.len()
        );
    }
    let mut placeholders: Vec<Vec<u32>> = Vec::with_capacity(lanes.len());
    let mut total_rows = 0usize;
    let mut slots: Vec<i64> = Vec::with_capacity(lanes.len());
    for (row, lane) in lanes.iter().enumerate() {
        if lane.length == 0 {
            anyhow::bail!("speculative lane {row} has no reserved inputs");
        }
        if lane.length > spec.lane_limit() {
            anyhow::bail!(
                "speculative lane {row} reserves {} input(s), past {graph}'s {} lane limit",
                lane.length,
                spec.lane_limit()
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
        if slots.contains(&lane.slot) {
            anyhow::bail!(
                "speculative lane {row} names physical slot {} a sibling already owns",
                lane.slot
            );
        }
        slots.push(lane.slot);
        total_rows = total_rows
            .checked_add(lane.length)
            .ok_or_else(|| anyhow::anyhow!("speculative query length total overflowed"))?;
        // `query_lengths` and `speculative_prefix_limits` both read each lane's
        // token-slice length, so the reserved ceiling is carried by a
        // placeholder run of that length.
        placeholders.push(vec![0u32; lane.length]);
    }
    if !device_prefix && total_rows > spec.packed {
        anyhow::bail!(
            "the wave reserves {total_rows} row(s), past {graph}'s packed capacity {}",
            spec.packed
        );
    }
    let core_lanes: Vec<ember_core::stage_contract::Lane<'_>> = lanes
        .iter()
        .zip(placeholders.iter())
        .map(|(lane, tokens)| ember_core::stage_contract::Lane {
            slot: lane.slot,
            generation: lane.generation,
            consumed: lane.consumed,
            pending: lane.pending,
            tokens,
            pages: lane.pages,
            state_slot: lane.state_slot,
            seed: lane.seed,
            top_k: lane.top_k,
            // The verify launch samples each lane's accepted token.
            sample: true,
            eos_count: lane.eos_count,
        })
        .collect();
    let empty: [u32; 0] = [];
    let empty_pages: [i32; 0] = [];
    let ctx = StageCtx {
        lanes: &core_lanes,
        compact_request_rows: false,
        // The official packer sizes every submission array by
        // `limits.request_capacity()` and fills the dead tail with
        // `binding.padding` before overwriting one row per live lane
        // (`helios/src/model/packing.rs:457-475,784-787`). Staging only the live
        // rows leaves a previous launch's slots/generations in the tail.
        padded_submission_rows: true,
        slot: 0,
        generation: 1,
        seq,
        // The captured operation has no prompt-token input and
        // `speculative_batch` carries each lane's length in its placeholder.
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
    let planned = ember_core::stage_contract::plan_graph(contract, plan, &ctx, 0);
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
pub fn shared_sampling_conflict(
    contract: &ember_core::GraphContract,
    lanes: &[BatchLane],
) -> Option<String> {
    let shared = shared_sampling_inputs(contract);
    if shared.is_empty() || lanes.len() < 2 {
        return None;
    }
    let first = &lanes[0];
    if lanes[1..]
        .iter()
        .all(|l| l.sampling.same_distribution(&first.sampling) && l.budget == first.budget)
    {
        return None;
    }
    Some(format!(
        "the decode graph {} binds [{}] as one value for the whole batch, so lanes \
         may not disagree on sampling settings or max_tokens",
        contract.name,
        shared.join(", ")
    ))
}

/// Whether the package's narrowest text decode graph binds a shared sampling input.
///
/// Computed once at boot so the HTTP admission seam can reject a request whose
/// settings disagree with the lanes already admitted.
/// A package that declares no text decode graph answers `true`: refusing mixed
/// settings on a package with nothing to stage is harmless, staging them shared
/// is not.
pub fn decode_binds_shared_sampling(pkg: &PackageContracts) -> bool {
    let model = &pkg.model;
    smallest_decode(model)
        .and_then(|name| model.graphs.iter().find(|g| g.name == name))
        .map(|g| !shared_sampling_inputs(g).is_empty())
        .unwrap_or(true)
}

