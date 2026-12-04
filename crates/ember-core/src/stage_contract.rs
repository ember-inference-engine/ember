//! Staging a request from the package's own contract, not from a capture.
//!
//! `stage.rs` synthesizes a frame from a *capture* of the reference package: the
//! template decides which buffers a launch stages, in which order, and with which
//! byte lengths. That works only for the package the capture came from. A package
//! from another packager has its own chain (`init1 -> prefill128 -> snapshot1 ->
//! decode1`), its own buffer set per graph, and its own staging lengths, and no
//! interposer can see its host-side staging at all: it writes into mapped device
//! memory and copies device-to-device, so a copy capture is empty by construction
//! (one host-to-device write of 16 bytes in a whole request).
//!
//! Every package nonetheless *declares* what each graph wants: the contract
//! (`contract.rs`) lists, per graph, `buffer <- ValueSource(indexing)`. That is the
//! runtime's binding table, and it is enough to stage a request with no capture:
//!
//! * which buffers a graph stages - the contract's inputs, in the contract's order
//!   (the publisher's own `cuMemcpyBatchAsync_v2` calls arrive in exactly that
//!   order for every graph of a packager package;
//! * where each buffer lives - the plan's `device` + `offset` + allocation VA;
//! * how wide a staged row is - `shape[1..].product()` from the package's own
//!   buffer table, the same expression `packing.rs` uses for `input.width`;
//! * how many rows - the `InputIndexing`: one value for `Scalar`, one per token for
//!   `PackedToken`, one per page for `PageTable`, one per submitted request or
//!   active lane otherwise;
//! * the values - the request: tokens, positions, page table, slot, generations,
//!   consumed count, sampling parameters and budget;
//! * the fill for entries a request does not use - the binding's `padding`.
//!
//! What stays a *policy* rather than a derivation is which graphs to launch: a
//! ladder of `init -> prefill<bucket> -> snapshot -> decode...`, exactly what the
//! reference package needs too. That is the caller's `--graphs` list.

use crate::contract::{ContractInput, GraphContract};
use crate::frame::FrameWrite;
use crate::plan::{dtype_width, BufferBinding, LoadPlan};
use crate::stage::{admission_top_k, Sampling};

mod compiled;
pub use compiled::{
    CompiledGraphStage, DirectStageOutcome, DirectStageSummary, StagedPayload, StagedWrite,
};

/// One admitted request inside a batched launch.
///
/// A batch stages every lane's row into the same buffers: a `SUBMISSION_ROW` input
/// carries one row per admitted lane, and a prefill's tokens are the lanes' tokens
/// back to back (`PACKED_TOKEN`). The single-request path fills `StageCtx` directly,
/// so `lanes` is empty for it; a scheduler fills this instead and the two agree on
/// everything a lane does not own (sampling, cache geometry, images).
#[derive(Debug, Clone, Copy)]
pub struct Lane<'a> {
    pub slot: i64,
    pub generation: i64,
    pub consumed: i64,
    pub pending: i64,
    pub tokens: &'a [u32],
    pub pages: &'a [i32],
    pub state_slot: i64,
    /// This lane's effective sampling seed. The official packer writes
    /// `SamplingSeed` once per active row (`helios/src/model/packing.rs:670`,
    /// commit `18b16e17`), so the batch stager needs each lane's value here.
    pub seed: u64,
    /// This lane's resolved top-k count. The batch stager writes one value per
    /// active row for `SamplingTopK`.
    pub top_k: i32,
    /// Whether this lane's launch samples. A decode step samples every live lane;
    /// a packed prefill samples only the lanes whose final chunk is in this launch.
    /// The batched `sample_enabled` row is staged from this flag, not from the
    /// launch-wide `StageCtx::sample`: one flag for the whole batch makes the
    /// sampler publish a record for a lane that was only halfway through its
    /// prompt, which then decodes from that partial record.
    pub sample: bool,
    /// This lane's `admission_eos_count`: 0 keeps the graph from clipping at a
    /// stop id (`helios/src/model/packing.rs:670`); the declared id list is
    /// still staged from [`StageCtx::eos_ids`]. Dense and prefill launches pass
    /// the list's length.
    ///
    /// Staging is one value at row 0 today: the `EosCount` source has no
    /// per-lane arm in [`batched_values`], so a multi-row launch does not write
    /// this lane's value at its own row. The one-lane speculative policy never
    /// produces a multi-lane speculative batch, so this is latent; enabling
    /// one must wire the per-row write first.
    pub eos_count: usize,
}

/// A request's values, in the form the runtime's staging blocks want them.
#[derive(Debug, Clone)]
pub struct StageCtx<'a> {
    /// The live request row.
    pub slot: i64,
    /// The row's generation: a request advances it, and the maintenance kernel
    /// publishes a completion record only when the command's epoch matches it.
    pub generation: i64,
    /// `submission_sequence`, which the runtime requires positive and monotonic.
    pub seq: i64,
    /// The chunk's tokens: the whole prompt for a prefill, the sampled token for a
    /// decode step.
    pub tokens: &'a [u32],
    /// The whole prompt's tokens: the histogram counts these, not the chunk's.
    pub prompt: &'a [u32],
    /// The position of `tokens[0]` in the request.
    pub positions_start: usize,
    /// Tokens the request has already processed.
    pub consumed: i64,
    /// Tokens the request will have processed when a snapshot of it is valid.
    pub snapshot_consumed: i64,
    /// The token the previous step sampled, which a decode step consumes.
    pub pending: i64,
    /// The request's physical pages, in order.
    pub pages: &'a [i32],
    /// The state slot the request's row lives in.
    pub state_slot: i64,
    /// State rows one request of this launch occupies. Flare numbers a request's
    /// first state row `1 + slot * execution_rows` and stages the full
    /// `state_slot + column` block; the dense and ABI-4 fifteen-input paths keep
    /// one, and an ABI-6 speculative launch passes the catalogue-wide maximum
    /// (eight for the packed DSpark family). `request_state_rows` columns past
    /// this block are zero.
    pub execution_rows: u64,
    /// The state slot a snapshot of this request goes to.
    pub snapshot_slot: i64,
    /// The state slot a restore reads its prefix from.
    pub prefix_slot: i64,
    /// The plan's request capacity: a `SUBMISSION_ROW` input stages one entry per
    /// possible request, not one per live request.
    pub concurrency: u64,
    /// The lanes of a batched launch, in admission order. Empty means "the single
    /// request this context describes"; a scheduler fills it and the per-lane inputs
    /// below are staged from it instead.
    pub lanes: &'a [Lane<'a>],
    /// Stage every `REQUEST_ROW` input at compact row 0 instead of each lane's
    /// physical request slot. A per-lane `decode1` has one compact submission
    /// row, and the graph addresses it at row 0, so the lane's own state-row
    /// block and KV page table must be written there; values still come from
    /// the lane's own slot. `false` keeps the package's `slot * row` layout.
    pub compact_request_rows: bool,
    /// Stage every `SUBMISSION_ROW` array at the plan's whole request capacity,
    /// not at the live lane count.
    ///
    /// The official Flare packer sizes a submission array by
    /// `config.limits.request_capacity()` and seeds it with `binding.padding`
    /// before overwriting one row per live lane
    /// (`helios/src/model/packing.rs:468-475`,
    /// `:776-801`). A padded `decodeN` wave launches the live cohort through a
    /// wider captured graph, so its dead rows are exactly those trailing
    /// capacity rows; staging only the live rows would leave a previous
    /// launch's slot ids and generations in them.
    pub padded_submission_rows: bool,
    /// The package's cache contract, which says where the request's pages go: the
    /// draft table's view starts at page 1, not page 0.
    pub cache: Option<&'a crate::contract::CacheContract>,
    /// The image this request carries, if any. The vision graph stages its
    /// tensors and the prefill's positions carry the mRoPE triple for its run.
    /// The image a *vision* launch stages, if this launch is one.
    pub image: Option<&'a crate::vision::VisionInputs>,
    /// Every image the request carries, in prompt order: the layout uses all of
    /// them, because each run of image tokens takes its own geometry.
    pub images: &'a [crate::vision::VisionInputs],
    /// Which feature slot the image's features go to.
    pub feature_slot: i64,
    /// First feature index in that slot.
    pub feature_offset: i64,
    /// The token the package reserves for one merged image feature.
    pub image_token: u32,
    /// The request's staged mel and its exact valid soft-token count. Audio
    /// launches consume the tensors; prefill consumes the indices/slot/offset.
    pub audio: Option<&'a crate::audio::AudioInputs>,
    pub audio_feature_slot: i64,
    pub audio_feature_offset: i64,
    pub audio_token: u32,
    pub sampling: &'a Sampling,
    pub max_new_tokens: u32,
    pub eos_ids: &'a [u32],
    /// The `admission_eos_count` for a launch that has no per-lane list: 0
    /// keeps the graph from clipping at a stop id (`packing.rs:670`).
    /// Single-request callers stage this value. A batched launch does not yet
    /// read [`Lane::eos_count`] per row (the `EosCount` source has no
    /// per-lane `batched_values` arm), so it writes this shared value at row 0
    /// and the remaining rows keep the binding's fill. The one-lane
    /// speculative policy produces no multi-lane speculative batch, so the gap
    /// is latent; wire the per-row write before enabling one. Most callers
    /// pass `eos_ids.len()`.
    pub eos_count: usize,
    /// Whether this block should enable sampling: the last prefill chunk does, an
    /// intermediate one does not, and a decode step always does.
    pub sample: bool,
    /// The request's grammar mask, packed as the package reads it (one int32
    /// word per 32 vocab ids), and whether the sampler should apply it. `None`
    /// or `false` stages exactly what an unconstrained request stages today:
    /// an all-ones mask and a disabled flag.
    pub grammar: Option<(&'a [u32], bool)>,
}

/// What staging one graph produced.
#[derive(Debug, Default)]
pub struct Planned {
    pub writes: Vec<FrameWrite>,
    /// Declared inputs this build cannot stage yet, by name: a vision tensor, a
    /// speculative copy source. Reported rather than silently dropped.
    pub skipped: Vec<String>,
    /// At least one grammar input (classified by its declared source, not by a
    /// buffer-name match) could not be staged, so neither half of the mask/flag
    /// pair was written. The ladder refuses an enabled grammar on this.
    pub grammar_skipped: bool,
    /// The grammar mask was staged in this launch because the pair was whole.
    pub grammar_mask: bool,
    /// The grammar enable flag was staged in this launch because the pair was
    /// whole.
    pub grammar_flag: bool,
    /// A staged write would run past its buffer. The write is not in `writes`;
    /// the caller must refuse the launch. A partial staging silently corrupts
    /// the allocation next to the buffer, which is how a package whose
    /// prefill graph is narrower than its name answers "published no token".
    pub capacity_refused: Option<String>,
}

impl Planned {
    #[cfg(test)]
    #[must_use]
    fn total_bytes(&self) -> usize {
        self.writes.iter().map(|w| w.len).sum()
    }

    /// The capacity refusal, if this launch overflowed a buffer.
    #[must_use]
    pub fn capacity_refused(&self) -> Option<&str> {
        self.capacity_refused.as_deref()
    }

    /// Record a prompt-array write only when it fits its declared buffer.
    ///
    /// The check is limited to the prompt's own token, position, image-span
    /// and target arrays (`ValueSource` 7, 9, 10, 11, 12, 13, 39) staged as
    /// `PACKED_TOKEN`: those buffers declare their whole byte footprint, so
    /// `capacity / width / row` is the token capacity the graph was shaped
    /// for. An image array is only written on an image request, so a text
    /// prompt is not constrained by it. A per-row scheduler buffer
    /// (`REQUEST_ROW`, `ACTIVE_ROW`) declares one row and is staged at
    /// `slot * row` inside a larger allocation, and an audio mel tensor has
    /// its own extent, so neither is bounded here.
    fn push_write_with_buffer(
        &mut self,
        input: &ContractInput,
        write: FrameWrite,
        buffer: Option<&BufferBinding>,
    ) {
        if input.indexing == indexing::PACKED_TOKEN
            && matches!(input.source, 7 | 9 | 10 | 11 | 12 | 13 | 39)
        {
            if let Some(buffer) = buffer {
                // `FrameWrite::offset` is relative to the plan allocation —
                // `staging_va` adds it to the allocation's VA — while the
                // declared capacity bounds only this buffer's slice. A buffer
                // that does not start at allocation offset 0 is the normal
                // DSV41 scheduler layout; comparing the allocation offset to
                // the capacity refused every write in those buffers.
                let base = buffer.offset.unwrap_or(0);
                let at = write.offset.saturating_sub(base);
                let end = at.saturating_add(write.len as u64);
                if end > buffer.capacity {
                    self.capacity_refused.get_or_insert_with(|| {
                        format!(
                            "{} stages {} B at offset {} into a {}-B buffer; the write would run \
                             past it",
                            write.buffer, write.len, at, buffer.capacity
                        )
                    });
                    return;
                }
            }
        }
        self.writes.push(write);
    }
}

/// `InputIndexing`, from the contract's field 3.
/// `GraphOperation::speculative`: the only graph kind whose page-table row is
/// staged from the view's source slice at column 0. The dense and prefill
/// graphs keep the pre- rule (whole row, view offset inside it); their
/// device input is GPU-confirmed and must not change with the speculative
/// stager.
const SPECULATIVE_KIND: u64 = 8;

pub mod indexing {
    pub const SCALAR: u64 = 1;
    pub const SUBMISSION_ROW: u64 = 2;
    pub const REQUEST_ROW: u64 = 3;
    pub const PACKED_TOKEN: u64 = 4;
    pub const ACTIVE_ROW: u64 = 5;
}

/// The widest token chunk a graph can stage, from the plan's own buffer
/// geometry: the smallest `capacity / dtype width / row` over every
/// `PACKED_TOKEN` input it binds.
///
/// A graph's name is a package convention (`prefill256`), not a device shape.
/// The official DSV41 `prefill256` graph binds a token buffer sized for the
/// publisher's 133-token capture, so a 134-token chunk runs past it even
/// though the name says 256. The ladder uses this number so a chunk never
/// exceeds the buffer the graph will actually read.
///
/// `None` means the graph declares no packed input, or one names a buffer the
/// plan does not carry (the staging path reports that input as skipped); the
/// caller falls back to the name.
#[must_use]
pub fn packed_token_capacity(contract: &GraphContract, plan: &LoadPlan) -> Option<u64> {
    let mut capacity: Option<u64> = None;
    for input in &contract.inputs {
        if input.indexing != indexing::PACKED_TOKEN {
            continue;
        }
        // Only the prompt's token and position arrays bound the chunk. An
        // image/target array is request-specific (and may be sized by the
        // image, not the prompt), and an audio mel tensor has its own extent,
        // so none of them may make a text prompt look too wide. Their writes
        // are still bounded by `push_write` when they are actually staged.
        if !matches!(input.source, 7 | 9 | 10) {
            continue;
        }
        let buffer = plan.buffers.iter().find(|b| b.name == input.name)?;
        let width = crate::plan::dtype_width(&buffer.dtype);
        if width == 0 {
            return None;
        }
        let row = buffer
            .shape
            .get(1..)
            .map_or(1, |shape| shape.iter().product::<u64>())
            .max(1);
        let tokens = buffer.capacity / width / row;
        capacity = Some(capacity.map_or(tokens, |current: u64| current.min(tokens)));
    }
    capacity.filter(|tokens| *tokens > 0)
}

/// The completion-table frame one launch writes.
///
/// The official executor alternates its two host frames by submission sequence
/// (`next_sequence % 2`) and stages that index as the reserved `frame_index`
/// input with every launch (`helios/src/execution/transport.rs`). Ember reads
/// the completion row from the frame it staged; reading a mutable device word
/// can pick up a later launch's frame and commit another request's row.
pub fn completion_frame(plan: &LoadPlan, seq: i64) -> usize {
    // The shape's first axis is the frame count only for a three-axis
    // `[frames, lanes, words]` table; a two-axis `[lanes, words]` table is one
    // frame and its first axis is the lane count. Read the layout, not the raw
    // shape, so a single-frame package never stages frame `lanes`.
    let frames = plan
        .buffers
        .iter()
        .find(|buffer| buffer.name == "completion_records")
        .and_then(|buffer| crate::completion::RecordLayout::from_shape(&buffer.shape))
        .map_or(1, |layout| layout.frames())
        .max(1) as i64;
    seq.rem_euclid(frames) as usize
}

/// Stage one graph launch from its contract.
///
/// Buffers the contract names but the plan does not carry are skipped and
/// reported, so one unknown buffer does not cost a whole request.
#[must_use]
pub fn plan_graph(
    contract: &GraphContract,
    plan: &LoadPlan,
    ctx: &StageCtx,
    launch: usize,
) -> Planned {
    plan_graph_skip_resident_masks(contract, plan, ctx, launch, 0)
}

/// [`plan_graph`] that omits authoring unconstrained `REQUEST_ROW`
/// `sampling_grammar_mask` writes for physical request slots whose bit is set
/// in `skip_unconstrained_grammar_slots` (slots `< 64`).
///
/// Callers must set bit `s` only when device VRAM for physical slot `s` is
/// already confirmed to hold the all-ones unconstrained mask (and cleared on
/// any non-speculative write or failure). Passing `0` is byte-identical to
/// [`plan_graph`].
struct PlanLookup<'a> {
    plan: &'a LoadPlan,
    buffers: Option<std::collections::HashMap<&'a str, &'a BufferBinding>>,
    allocs: [Option<(&'a str, &'a crate::plan::Allocation)>; 4],
    alloc_next: usize,
}

impl<'a> PlanLookup<'a> {
    fn new(plan: &'a LoadPlan, expected_lookups: usize) -> Self {
        // Building a SipHash map over hundreds of KV/scheduler buffers costs
        // more than a few length-prefiltered linear scans when a graph binds
        // only ~15-25 inputs; only index when `buffers * lookups` exceeds the
        // crossover threshold.
        let buffers = if plan.buffers.len() >= 64
            && plan.buffers.len().saturating_mul(expected_lookups) > 16_384
        {
            let mut map = std::collections::HashMap::with_capacity(plan.buffers.len());
            for b in &plan.buffers {
                map.entry(b.name.as_str()).or_insert(b);
            }
            Some(map)
        } else {
            None
        };
        Self {
            plan,
            buffers,
            allocs: [None; 4],
            alloc_next: 0,
        }
    }

    #[inline]
    fn buffer(&self, name: &str) -> Option<&'a BufferBinding> {
        match &self.buffers {
            Some(map) => map.get(name).copied(),
            None => {
                let bytes = name.as_bytes();
                self.plan
                    .buffers
                    .iter()
                    .find(|b| b.name.len() == bytes.len() && b.name.as_bytes() == bytes)
            }
        }
    }

    #[inline]
    fn allocation(&mut self, name: &str) -> Option<&'a crate::plan::Allocation> {
        for entry in &self.allocs {
            if let Some((cached_name, alloc)) = *entry {
                if cached_name == name {
                    return Some(alloc);
                }
            }
        }
        let alloc = self.plan.allocations.iter().find(|a| a.name == name)?;
        self.allocs[self.alloc_next] = Some((alloc.name.as_str(), alloc));
        self.alloc_next = (self.alloc_next + 1) & 3;
        Some(alloc)
    }

    #[inline]
    fn completion_frame(&self, seq: i64) -> usize {
        let frames = self
            .buffer("completion_records")
            .and_then(|buffer| crate::completion::RecordLayout::from_shape(&buffer.shape))
            .map_or(1, |layout| layout.frames())
            .max(1) as i64;
        seq.rem_euclid(frames) as usize
    }
}

#[must_use]
pub fn plan_graph_skip_resident_masks(
    contract: &GraphContract,
    plan: &LoadPlan,
    ctx: &StageCtx,
    launch: usize,
    skip_unconstrained_grammar_slots: u64,
) -> Planned {
    let mut out = Planned::default();
    let est_writes =
        contract
            .inputs
            .len()
            .saturating_add(3)
            .saturating_add(if ctx.lanes.is_empty() {
                0
            } else {
                ctx.lanes.len().saturating_mul(
                    contract
                        .inputs
                        .iter()
                        .filter(|i| i.indexing == indexing::REQUEST_ROW)
                        .count(),
                )
            });
    out.writes.reserve(est_writes);
    let mut lookup = PlanLookup::new(plan, contract.inputs.len().saturating_add(4));
    // A grammar's mask and enable flag are one decision. If any grammar input in
    // this launch cannot be staged (a mask of another width, a missing buffer),
    // none of them are: enabling a slot whose mask stayed at the previous
    // launch's value would apply a stale constraint, and staging a mask whose
    // flag did not land would leave the sampler reading the old flag. Both are
    // reported as skipped, so the failure is visible rather than sampled.
    //
    // Resolve the grammar inputs first to learn whether the pair is whole, then
    // emit every write in contract order: the publisher's staging order is part
    // of the contract, and appending the grammar writes would reorder it.
    // A prefill graph asks for up to four layout products (positions, feature
    // indices, left and right span distances). Derive the request-wide window
    // lazily on the first input that falls back to `TokenLayout` (text-only
    // prefills stage directly without allocating `TokenLayout` at all).
    let mut cached_layout: Option<crate::stage::TokenLayout> = None;
    let grammar_on = ctx.grammar.is_some_and(|(_, on)| on);
    let is_grammar = |input: &ContractInput| {
        matches!(
            source_of(input.source),
            ValueSource::GrammarMask | ValueSource::GrammarEnabled
        )
    };
    let mut grammar_names: Vec<String> = Vec::new();
    let mut grammar_writes: Vec<Option<(FrameWrite, &BufferBinding)>> = Vec::new();
    let mut grammar_has_mask = false;
    let mut grammar_has_flag = false;
    if grammar_on {
        for input in &contract.inputs {
            if is_grammar(input) {
                grammar_names.push(input.name.clone());
                let resolved = resolve_write(
                    input,
                    &mut lookup,
                    contract,
                    ctx,
                    launch,
                    &mut cached_layout,
                );
                match source_of(input.source) {
                    ValueSource::GrammarMask if resolved.is_some() => grammar_has_mask = true,
                    ValueSource::GrammarEnabled if resolved.is_some() => grammar_has_flag = true,
                    _ => {}
                }
                grammar_writes.push(resolved);
            }
        }
    }
    let grammar_broken = grammar_on && grammar_writes.iter().any(Option::is_none);
    if grammar_broken {
        out.skipped.extend(grammar_names);
        out.grammar_skipped = true;
    } else if grammar_on {
        out.grammar_mask = grammar_has_mask;
        out.grammar_flag = grammar_has_flag;
    }
    let mut staged_grammar = grammar_writes.into_iter();
    for input in &contract.inputs {
        if grammar_on && is_grammar(input) {
            let write = staged_grammar.next().flatten();
            if !grammar_broken {
                if let Some((write, buffer)) = write {
                    out.push_write_with_buffer(input, write, Some(buffer));
                }
            }
            continue;
        }
        // Both are executor-reserved values, never model-contract inputs. A
        // contract that names them is describing the manifest binding; staging
        // it as a request value would overwrite the frame/sequence staged above.
        if input.name == "frame_index" || input.name == "submission_sequence" {
            continue;
        }
        // A REQUEST_ROW input is a block per physical request slot. The
        // official packer writes lane `l` at `l.slot * width`
        // (`helios/src/model/packing.rs:446`); a batch context has `slot = 0`,
        // so resolving it once would write every live lane's pages/state rows
        // at positions 0..N-1. In a sub-wave whose slots have holes (live
        // slots [0,2,3], or a replacement admitted into a freed slot) that
        // overwrites the block of a lane that is still live, and the
        // overwritten lane decodes the other request's KV under its own
        // completion row. Stage one write per lane, at that lane's slot.
        if !ctx.lanes.is_empty() && input.indexing == indexing::REQUEST_ROW {
            // Resolve the plan buffer and covering allocation once for all
            // lanes instead of repeating linear lookups and `StageCtx` clones
            // per lane.
            let resolved_target = lookup.buffer(&input.name).and_then(|buffer| {
                let device = buffer.device.as_ref()?;
                let offset = buffer.offset?;
                let allocation = lookup.allocation(device)?;
                Some((buffer, device, offset, allocation.va))
            });
            let Some((buffer, device, offset, alloc_va)) = resolved_target else {
                out.skipped.push(input.name.clone());
                continue;
            };
            let skip_resident_mask = skip_unconstrained_grammar_slots != 0
                && source_of(input.source) == ValueSource::GrammarMask
                && input.value_offset == 0
                && ctx.grammar.is_none()
                && !ctx.compact_request_rows;
            let mask_row_valid = if skip_resident_mask {
                let width = dtype_width(&buffer.dtype);
                let row = buffer
                    .shape
                    .get(1..)
                    .map_or(1, |s| s.iter().product::<u64>())
                    .max(1);
                matches!(width, 1 | 4 | 8)
                    && row.checked_mul(width).is_some_and(|n| n <= buffer.capacity)
            } else {
                false
            };
            let mut lane_ctx = ctx.clone();
            let saved_len = out.writes.len();
            let mut failed = false;
            for lane in ctx.lanes {
                if mask_row_valid
                    && u64::try_from(lane.slot).is_ok_and(|slot| {
                        slot < 64 && (skip_unconstrained_grammar_slots & (1u64 << slot)) != 0
                    })
                {
                    continue;
                }
                lane_ctx.lanes = std::slice::from_ref(lane);
                lane_ctx.slot = lane.slot;
                lane_ctx.generation = lane.generation;
                match stage_with_layout(input, buffer, contract, &lane_ctx, &mut cached_layout) {
                    Some((row_offset, data)) => {
                        let at = offset + row_offset;
                        out.writes.push(FrameWrite {
                            launch,
                            buffer: input.name.clone(),
                            offset: at,
                            alloc: Some(device.clone()),
                            len: data.len(),
                            data: Some(data),
                            addr: alloc_va + at,
                            synchronous: false,
                            stream: None,
                        });
                    }
                    None => {
                        failed = true;
                        break;
                    }
                }
            }
            if failed {
                out.writes.truncate(saved_len);
                out.skipped.push(input.name.clone());
            }
            continue;
        }
        if skip_unconstrained_grammar_slots != 0
            && input.indexing == indexing::REQUEST_ROW
            && source_of(input.source) == ValueSource::GrammarMask
            && input.value_offset == 0
            && ctx.grammar.is_none()
            && !ctx.compact_request_rows
            && u64::try_from(ctx.slot).is_ok_and(|slot| {
                slot < 64 && (skip_unconstrained_grammar_slots & (1u64 << slot)) != 0
            })
        {
            if let Some(buffer) = lookup.buffer(&input.name) {
                if let (Some(device), Some(_offset)) = (buffer.device.as_ref(), buffer.offset) {
                    if lookup.allocation(device).is_some() {
                        let width = dtype_width(&buffer.dtype);
                        let row = buffer
                            .shape
                            .get(1..)
                            .map_or(1, |s| s.iter().product::<u64>())
                            .max(1);
                        if matches!(width, 1 | 4 | 8)
                            && row.checked_mul(width).is_some_and(|n| n <= buffer.capacity)
                        {
                            continue;
                        }
                    }
                }
            }
        }
        match resolve_write(
            input,
            &mut lookup,
            contract,
            ctx,
            launch,
            &mut cached_layout,
        ) {
            Some((write, buffer)) => out.push_write_with_buffer(input, write, Some(buffer)),
            None => out.skipped.push(input.name.clone()),
        }
    }
    // A prefill launch also needs `prefill_row`: the number of rows prefilling, which
    // the maintenance kernel reads but no graph contract binds - the publisher's own
    // frame stages 1 for a one-request prefill. Without it a request is never admitted:
    // every launch reports `valid=0` and no token is sampled.
    if crate::contract::is_prefill_operation(contract.kind) || contract.kind == 12 {
        if let Some(buffer) = lookup.buffer("prefill_row") {
            if let (Some(device), Some(offset)) = (buffer.device.as_ref(), buffer.offset) {
                if let Some(allocation) = lookup.allocation(device) {
                    let data = (1i32).to_le_bytes().to_vec();
                    out.writes.push(FrameWrite {
                        launch,
                        buffer: "prefill_row".to_string(),
                        offset,
                        alloc: Some(device.clone()),
                        len: data.len(),
                        data: Some(data),
                        addr: allocation.va + offset,
                        synchronous: false,
                        stream: None,
                    });
                }
            }
        }
    }
    // The runtime stages its submission counter with every launch; it is not a
    // declared graph input, so it is added here rather than looked up.
    if let Some(buffer) = lookup.buffer("submission_sequence") {
        if let (Some(device), Some(offset)) = (buffer.device.as_ref(), buffer.offset) {
            if let Some(allocation) = lookup.allocation(device) {
                let data = i64s(&[ctx.seq]);
                out.writes.push(FrameWrite {
                    launch,
                    buffer: "submission_sequence".to_string(),
                    offset,
                    alloc: Some(device.clone()),
                    len: data.len(),
                    data: Some(data),
                    addr: allocation.va + offset,
                    synchronous: false,
                    stream: None,
                });
            }
        }
    }
    // The frame selector is reserved like the sequence: the official executor
    // stages both with every launch, and the host reads the frame it staged.
    // A device word that no launch writes leaves every record in frame 0; a
    // device word another launch advances makes the readback straddle frames.
    if let Some(buffer) = lookup.buffer("frame_index") {
        if let (Some(device), Some(offset)) = (buffer.device.as_ref(), buffer.offset) {
            if let Some(allocation) = lookup.allocation(device) {
                let data = (lookup.completion_frame(ctx.seq) as i32)
                    .to_le_bytes()
                    .to_vec();
                out.writes.push(FrameWrite {
                    launch,
                    buffer: "frame_index".to_string(),
                    offset,
                    alloc: Some(device.clone()),
                    len: data.len(),
                    data: Some(data),
                    addr: allocation.va + offset,
                    synchronous: false,
                    stream: None,
                });
            }
        }
    }
    out
}

/// Bind one contract input to the plan and stage its bytes, or `None` when this
/// launch cannot write it (no buffer, no device or offset, no covering
/// allocation, or no value rule). Kept separate from [`plan_graph`] so the
/// grammar pair can decide atomically whether *any* of its inputs failed.
fn resolve_write<'a>(
    input: &ContractInput,
    lookup: &mut PlanLookup<'a>,
    contract: &GraphContract,
    ctx: &StageCtx,
    launch: usize,
    cached_layout: &mut Option<crate::stage::TokenLayout>,
) -> Option<(FrameWrite, &'a BufferBinding)> {
    let buffer = lookup.buffer(&input.name)?;
    let device = buffer.device.as_ref()?;
    let offset = buffer.offset?;
    let allocation = lookup.allocation(device)?;
    let (row_offset, data) = stage_with_layout(input, buffer, contract, ctx, cached_layout)?;
    let at = offset + row_offset;
    Some((
        FrameWrite {
            launch,
            buffer: input.name.clone(),
            offset: at,
            alloc: Some(device.clone()),
            len: data.len(),
            data: Some(data),
            addr: allocation.va + at,
            synchronous: false,
            stream: None,
        },
        buffer,
    ))
}

/// Which half of the grammar pair a declared contract source is. The staging
/// path classifies grammar inputs by source; callers inspecting a contract (the
/// ladder's indexing guard) use this rather than matching buffer names, so a
/// renamed buffer cannot slip past either check.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GrammarInput {
    Mask,
    Enabled,
}

pub fn grammar_input(source: u64) -> Option<GrammarInput> {
    match source_of(source) {
        ValueSource::GrammarMask => Some(GrammarInput::Mask),
        ValueSource::GrammarEnabled => Some(GrammarInput::Enabled),
        _ => None,
    }
}

/// The row offset inside a buffer and the bytes staged there, or `None` when this
/// build has no value for the source.
///
/// The lib always stages through `stage_with_layout` (one request-wide layout
/// per launch); this convenience wrapper exists for the staging tests.
#[cfg(test)]
fn stage(
    input: &ContractInput,
    buffer: &BufferBinding,
    contract: &GraphContract,
    ctx: &StageCtx,
) -> Option<(u64, Vec<u8>)> {
    let mut cached = None;
    stage_with_layout(input, buffer, contract, ctx, &mut cached)
}

/// Stage one input with an optional request-wide layout lazily populated on
/// first use. The layout products are read by up to four separate inputs, so
/// one derivation per launch is enough; text-only launches handled by
/// [`stage_direct_bytes`] skip allocating `TokenLayout` altogether.
fn stage_with_layout(
    input: &ContractInput,
    buffer: &BufferBinding,
    contract: &GraphContract,
    ctx: &StageCtx,
    cached_layout: &mut Option<crate::stage::TokenLayout>,
) -> Option<(u64, Vec<u8>)> {
    let width = dtype_width(&buffer.dtype);
    let _ = &input.tensor;
    let elements = buffer.capacity / width;
    // `packing.rs`: a Scalar input spans the whole buffer; everything else has a
    // row width taken from the shape beyond the first axis.
    let row = if input.indexing == indexing::SCALAR {
        elements
    } else {
        buffer
            .shape
            .get(1..)
            .map_or(1, |s| s.iter().product::<u64>())
            .max(1)
    };
    let row = row.max(1);
    // How many rows this request fills.
    let batched = !ctx.lanes.is_empty();
    let count = match input.indexing {
        // A batched prefill packs every lane's tokens back to back.
        indexing::PACKED_TOKEN if batched => ctx.lanes.iter().map(|l| l.tokens.len() as u64).sum(),
        indexing::PACKED_TOKEN => ctx.tokens.len() as u64,
        // A batch stages one row per admitted lane; a single request stages the
        // whole request capacity, which is what `packing.rs` sized the buffer for.
        // A padded wave stages the whole capacity too: its captured graph is
        // wider than the live cohort, and Flare fills those trailing rows with
        // `binding.padding` (`packing.rs:468-475`).
        indexing::SUBMISSION_ROW if batched && ctx.padded_submission_rows => ctx.concurrency.max(1),
        indexing::SUBMISSION_ROW if batched => ctx.lanes.len() as u64,
        // `packing.rs` sizes a submission row by the configured request capacity,
        // so a package built for 16 concurrent requests stages 16 entries even
        // when this request is the only one.
        indexing::SUBMISSION_ROW => ctx.concurrency.max(1),
        // A page table is one row per lane in a batch: the count that matters is the
        // longest lane's list (each lane writes its own row), and a single request
        // keeps staging exactly its own pages.
        _ if input.source == 14 && batched => ctx
            .lanes
            .iter()
            .map(|l| l.pages.len() as u64)
            .max()
            .unwrap_or(0),
        _ if input.source == 14 => ctx.pages.len() as u64,
        _ => 1,
    };
    if count == 0 {
        // An audio tower contract may carry the prefill-scoped index row even
        // though the tower has no prompt tokens. The graph does not read it;
        // an explicit empty write clears the "skipped input" gate without
        // publishing another launch's rows.
        return input.is_audio_tensor().then(|| (0, Vec::new()));
    }
    // Where the row starts: a request row is indexed by the request's slot, a
    // submission row by its position in this submission (zero - one request).
    // A per-lane `decode1` exposes one compact row, which the graph addresses
    // at 0 whatever the lane's physical slot is, so its request blocks are
    // written at 0 while the values remain the lane's own.
    let start = match input.indexing {
        indexing::REQUEST_ROW if ctx.compact_request_rows => 0,
        indexing::REQUEST_ROW => ctx.slot.max(0) as u64 * row,
        _ => 0,
    };
    // An image tensor is not a request value: its bytes come from the prepared
    // image, and its extent from the image's patch count.
    if source_of(input.source) == ValueSource::ImageTensor {
        let img = ctx.image?;
        let bytes = vision_tensor(&input.name, img, ctx.feature_offset)?;
        return Some((0, bytes));
    }
    if input.is_audio_tensor() {
        let bytes = audio_tensor(input, ctx.audio, ctx)?;
        return (bytes.len() as u64 <= buffer.capacity).then_some((0, bytes));
    }
    // Upstream's advisory lookahead pair feeds only
    // the prefill graph's Engram prefetch mailbox, which Ember never reads: its
    // own delivery hashes the next chunk from the host prompt
    // (`engram_delivery.rs`). Stage the contract's "no following chunk" value,
    // zero lengths and zero tokens, so the advisory hash reads defined,
    // in-vocabulary bytes instead of whatever the arena held
    // (`EMBER_NO_ZERO_ARENAS`). The token buffer is sized by the export's
    // prefill chunk, so the packed write is clamped to it.
    if matches!(
        source_of(input.source),
        ValueSource::PromptLookaheadToken | ValueSource::PromptLookaheadLength
    ) {
        let entries = count.checked_mul(row)?.min(elements.saturating_sub(start));
        return Some((
            start * width,
            vec![0; usize::try_from(entries * width).ok()?],
        ));
    }
    // The sampling parameters are floats, not integers: six f32 values laid out
    // in the order the admission block reads them.
    if source_of(input.source) == ValueSource::SamplingParameters {
        let s = ctx.sampling;
        let mut bytes = Vec::with_capacity(24);
        // The field order of this block is the one the publisher's frame uses
        // ([temperature, top_p, min_p, repeat, presence, frequency]).
        let order = [
            s.temperature,
            s.top_p,
            s.min_p,
            s.repeat_penalty,
            s.presence_penalty,
            s.frequency_penalty,
        ];
        for v in order {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        return Some((0, bytes));
    }
    let fill = input.padding;
    if input.value_offset == 0 {
        if let Some(direct) =
            stage_direct_bytes(input, buffer, contract, ctx, width, row, count, start, fill)
        {
            return direct;
        }
    }
    // An `init` stages what its own contract declares, never a value this build
    // substitutes. The generic contract declares `state_source_slots` as a
    // CONSTANT with `value_offset = -1` for init
    // (`ignition/preparation/contract.py:51`), and the maintenance kernel
    // accepts a reset only when `source == -1`, `destination == the live row`
    // and `operation == 1` (`ignition/components/maintenance.py:42-43`,
    // `ignition/components/state_transfer.py:68`). A recipe that wants the
    // live row names the LIVE_STATE_ROW source instead (the qwen38 recipe
    // does), and that source still stages the row.
    // A per-lane source must never fall back to the single-request row when the
    // declared buffer is too small for the batch: that writes lane 0's value
    // into every row or leaves lanes 1..N holding a previous launch's bytes.
    // Return no write instead, so `plan_graph` reports the input as skipped and
    // a speculative batch refuses before a launch.
    let per_lane = batched
        && (input.is_speculative_prefix_limit()
            || matches!(
                source_of(input.source),
                ValueSource::PromptToken
                    | ValueSource::PromptAndPendingToken
                    | ValueSource::PageTable
                    | ValueSource::RequestSlot
                    | ValueSource::RequestGeneration
                    | ValueSource::LiveStateRow
                    | ValueSource::SampleEnabled
                    | ValueSource::ConsumedTokens
                    | ValueSource::SnapshotConsumedTokens
                    | ValueSource::PromptPosition
                    | ValueSource::QueryLength
                    | ValueSource::PendingToken
                    | ValueSource::LiveStateRows
                    | ValueSource::GrammarMask
                    | ValueSource::CopyTokenIds
                    | ValueSource::CopyConsumedTokens
                    | ValueSource::CopyTokenCount
                    | ValueSource::CopyGeneration
                    | ValueSource::CopyGrammarMask
                    | ValueSource::CopyGrammarCount
                    | ValueSource::SamplingSeed
                    | ValueSource::SamplingTopK
            ));
    let values = if batched {
        let live_rows = ctx.lanes.len() as u64;
        let mut values = match batched_values(input, contract, ctx, row, fill) {
            // A per-lane value only replaces the shared one when it fits: a source the
            // package declares as one slot (`query_lengths [1]`) must not be handed two
            // rows, or the copy would run past the buffer into its neighbour.
            Some(v) if (v.len() as u64) * width <= buffer.capacity => v,
            Some(_) if per_lane => return None,
            // A shared submission source covers one row per live lane on this
            // path, not the padded capacity: the trailing rows keep
            // `binding.padding`. A packed-token input keeps its packed extent.
            _ => row_values(
                input,
                contract,
                ctx,
                if input.indexing == indexing::SUBMISSION_ROW {
                    live_rows
                } else {
                    count
                },
                row,
                fill,
                cached_layout,
            )?,
        };
        // Flare seeds the whole submission array with `binding.padding` and
        // overwrites only the lane rows (`packing.rs:468-475`). Pad the live
        // values out to the capacity rows a padded wave declared in `count`.
        if input.indexing == indexing::SUBMISSION_ROW && count > live_rows {
            let live_values = live_rows * row;
            if values.len() as u64 == live_values {
                values.resize((count * row) as usize, fill);
            }
        }
        values
    } else {
        row_values(input, contract, ctx, count, row, fill, cached_layout)?
    };
    // `value_offset` belongs to the values this request stages, not to the
    // padding rows of a submission array. The reference packer fills those with
    // `binding.padding` verbatim (`packing.rs`: `integers` starts at `padding`,
    // then only the lane rows get `value + value_offset`). Applying the offset
    // to the whole array turns `state_operation`'s 0 padding into 1 and
    // `state_source_slots`' -1 padding into the live state row. The official
    // runtime stages `[1, 0,...]` and `[-1, -1,...]` for the same `init1`
    // launch; these bytes are part of the staged-input diff.
    // The padded submission arrays are the request capacity, not the live lane
    // count. A package that declared a smaller buffer would otherwise write
    // into the allocation next to it; refuse the staging instead (the caller
    // reports the input as skipped and a speculative batch refuses).
    if batched
        && ctx.padded_submission_rows
        && input.indexing == indexing::SUBMISSION_ROW
        && (values.len() as u64).checked_mul(width)? > buffer.capacity
    {
        return None;
    }
    let lane_values = if input.indexing == indexing::SUBMISSION_ROW {
        if batched {
            // A padded wave writes capacity rows but only the leading live rows
            // carry this request's values; the trailing rows keep `binding.padding`
            // without `value_offset` (Flare applies the offset per lane row only,
            // `packing.rs:776-786`).
            usize::try_from(ctx.lanes.len() as u64 * row).unwrap_or(values.len())
        } else {
            usize::try_from(row)
                .unwrap_or(values.len())
                .min(values.len())
        }
    } else {
        // Batched per-lane inputs are one row per lane already; packed-token
        // inputs keep their packed extent.
        values.len()
    };
    let mut bytes = Vec::with_capacity(values.len() * width as usize);
    for (index, v) in values.iter().enumerate() {
        let v = if index < lane_values {
            v.checked_add(input.value_offset)?
        } else {
            fill
        };
        match width {
            8 => bytes.extend_from_slice(&v.to_le_bytes()),
            4 => bytes.extend_from_slice(&(v as i32).to_le_bytes()),
            1 => bytes.push(v as u8),
            _ => return None,
        }
    }
    Some((start * width, bytes))
}

/// Direct byte-encoding fast paths for hot `REQUEST_ROW` / constant-fill
/// staging inputs when `input.value_offset == 0`. Avoids allocating an
/// intermediate `Vec<i64>` and running per-element `checked_add` loops (for
/// example, a 32-lane DSV4.1 `sampling_grammar_mask` is 517,120 bytes of
/// `0xFF`).
///
/// Returns `Some(result)` when the fast path fully decided the staging outcome
/// (including `Some(None)` on a capacity refusal), or `None` to fall back to
/// the generic `i64` path.
#[allow(clippy::too_many_arguments)]
fn stage_direct_bytes(
    input: &ContractInput,
    buffer: &BufferBinding,
    contract: &GraphContract,
    ctx: &StageCtx,
    width: u64,
    row: u64,
    count: u64,
    start: u64,
    fill: i64,
) -> Option<Option<(u64, Vec<u8>)>> {
    use ValueSource::*;
    if !matches!(width, 1 | 4 | 8) {
        return None;
    }
    let batched = !ctx.lanes.is_empty();
    let src = source_of(input.source);
    let byte_off = start.checked_mul(width)?;

    // Constant -1 byte fill (0xFF for int8/int32/int64).
    let is_const_all_ones = match src {
        GrammarMask => {
            input.indexing != indexing::SUBMISSION_ROW
                && (batched || !ctx.grammar.is_some_and(|(_, on)| on))
        }
        CopyTokenIds | CopyConsumedTokens | CopyGrammarMask => {
            input.indexing != indexing::SUBMISSION_ROW
        }
        _ => false,
    };
    if is_const_all_ones {
        let elems = if batched {
            row.checked_mul(ctx.lanes.len() as u64)?
        } else {
            count.checked_mul(row)?
        };
        let nbytes = elems.checked_mul(width)?;
        if batched && nbytes > buffer.capacity {
            return Some(None);
        }
        let len = usize::try_from(nbytes).ok()?;
        return Some(Some((byte_off, vec![0xFFu8; len])));
    }

    // Constant 0 (or -1) byte fill for copy counters / generations.
    if matches!(src, CopyTokenCount | CopyGeneration | CopyGrammarCount)
        && input.indexing != indexing::SUBMISSION_ROW
    {
        let byte_val = if batched {
            match fill {
                0 => Some(0x00u8),
                -1 => Some(0xFFu8),
                _ => None,
            }
        } else if fill == 0 {
            Some(0x00u8)
        } else {
            None
        };
        if let Some(fill_byte) = byte_val {
            let elems = if batched {
                row.checked_mul(ctx.lanes.len() as u64)?
            } else {
                count.checked_mul(row)?
            };
            let nbytes = elems.checked_mul(width)?;
            if batched && nbytes > buffer.capacity {
                return Some(None);
            }
            let len = usize::try_from(nbytes).ok()?;
            return Some(Some((byte_off, vec![fill_byte; len])));
        }
    }

    // Enabled `GrammarMask` (int32, single row): write `u32` words directly
    // without materializing an intermediate `Vec<i64>`.
    if src == GrammarMask
        && width == 4
        && !batched
        && count == 1
        && input.indexing != indexing::SUBMISSION_ROW
    {
        if let Some((words, true)) = ctx.grammar {
            let row_usize = usize::try_from(row).ok()?;
            if words.len() != row_usize || words.iter().all(|&w| w == 0) {
                return Some(None);
            }
            let bytes = words
                .iter()
                .map(|w| w.to_le_bytes())
                .collect::<Vec<[u8; 4]>>()
                .into_flattened();
            return Some(Some((byte_off, bytes)));
        }
    }

    // `PromptHistogram` (int32, single row): accumulate directly in `i32`
    // instead of allocating a `vocab`-wide `Vec<i64>`.
    if src == PromptHistogram
        && width == 4
        && !batched
        && count == 1
        && input.indexing != indexing::SUBMISSION_ROW
    {
        let row_usize = usize::try_from(row).ok()?;
        let mut counts = vec![fill as i32; row_usize];
        for &t in ctx.prompt {
            if let Some(v) = counts.get_mut(t as usize) {
                *v = v.wrapping_add(1);
            }
        }
        return Some(Some((byte_off, i32s(&counts))));
    }

    // Speculative page-table source slice (int32, non-submission-row).
    if src == PageTable
        && contract.kind == SPECULATIVE_KIND
        && input.indexing != indexing::SUBMISSION_ROW
        && width == 4
    {
        let page_offset = ctx
            .cache
            .and_then(|c| c.page_tables.iter().find(|t| t.buffer == input.name))
            .map_or(0, |t| t.page_offset) as usize;
        let pages = if batched {
            let lane = match ctx.lanes {
                [only] => only,
                _ => return None,
            };
            lane.pages
        } else {
            ctx.pages
        };
        let slice = pages.get(page_offset..).unwrap_or(&[]);
        let n = slice.len().min(row as usize);
        let nbytes = (n as u64).checked_mul(4)?;
        if batched && nbytes > buffer.capacity {
            return Some(None);
        }
        let mut bytes = vec![0u8; n * 4];
        for (dst, &p) in bytes.chunks_exact_mut(4).zip(&slice[..n]) {
            dst.copy_from_slice(&p.to_le_bytes());
        }
        return Some(Some((byte_off, bytes)));
    }

    // Non-speculative page table (prefill and dense decode, int32): write
    // padding and page ids directly into bytes without an intermediate `Vec<i64>`.
    if src == PageTable
        && contract.kind != SPECULATIVE_KIND
        && input.indexing != indexing::SUBMISSION_ROW
        && width == 4
    {
        let page_offset = ctx
            .cache
            .and_then(|c| c.page_tables.iter().find(|t| t.buffer == input.name))
            .map_or(0, |t| t.page_offset) as usize;
        if batched {
            let width_cols = usize::try_from(row.max(1)).ok()?;
            let total_elems = width_cols.checked_mul(ctx.lanes.len())?;
            let nbytes = total_elems.checked_mul(4)?;
            if (nbytes as u64) > buffer.capacity {
                return Some(None);
            }
            let mut bytes = match fill {
                0 => vec![0u8; nbytes],
                -1 => vec![0xFFu8; nbytes],
                _ => {
                    let pat = (fill as i32).to_le_bytes();
                    let mut v = Vec::with_capacity(nbytes);
                    for _ in 0..total_elems {
                        v.extend_from_slice(&pat);
                    }
                    v
                }
            };
            for (l, lane) in ctx.lanes.iter().enumerate() {
                let row_base = l * width_cols + page_offset;
                if row_base >= total_elems {
                    continue;
                }
                let copy_n = lane.pages.len().min(total_elems - row_base);
                let dst = &mut bytes[row_base * 4..(row_base + copy_n) * 4];
                for (slot, &p) in dst.chunks_exact_mut(4).zip(&lane.pages[..copy_n]) {
                    slot.copy_from_slice(&p.to_le_bytes());
                }
            }
            return Some(Some((byte_off, bytes)));
        } else {
            let slots = usize::try_from(count).ok()?.checked_add(page_offset)?;
            let nbytes = slots.checked_mul(4)?;
            let mut bytes = Vec::with_capacity(nbytes);
            let fill_le = (fill as i32).to_le_bytes();
            for _ in 0..page_offset {
                bytes.extend_from_slice(&fill_le);
            }
            for &p in ctx.pages {
                bytes.extend_from_slice(&p.to_le_bytes());
            }
            return Some(Some((byte_off, bytes)));
        }
    }

    // `PromptToken` / prefill `PromptAndPendingToken` (`PACKED_TOKEN`, `row == 1`):
    // encode token ids directly without an intermediate `Vec<i64>`.
    if input.indexing == indexing::PACKED_TOKEN
        && row == 1
        && matches!(width, 4 | 8)
        && (src == PromptToken
            || (src == PromptAndPendingToken
                && crate::contract::is_prefill_operation(contract.kind)))
    {
        if batched {
            if !crate::contract::is_prefill_operation(contract.kind) {
                return None;
            }
            let total_tokens = usize::try_from(count).ok()?;
            let nbytes = (count).checked_mul(width)?;
            if nbytes > buffer.capacity {
                return Some(None);
            }
            let mut bytes = Vec::with_capacity(total_tokens.checked_mul(width as usize)?);
            if width == 4 {
                for l in ctx.lanes {
                    for &t in l.tokens {
                        bytes.extend_from_slice(&(t as i32).to_le_bytes());
                    }
                }
            } else {
                for l in ctx.lanes {
                    for &t in l.tokens {
                        bytes.extend_from_slice(&i64::from(t).to_le_bytes());
                    }
                }
            }
            return Some(Some((byte_off, bytes)));
        } else {
            let n = ctx.tokens.len();
            if n as u64 == count {
                let bytes = if width == 4 {
                    ctx.tokens
                        .iter()
                        .map(|&t| (t as i32).to_le_bytes())
                        .collect::<Vec<[u8; 4]>>()
                        .into_flattened()
                } else {
                    ctx.tokens
                        .iter()
                        .map(|&t| i64::from(t).to_le_bytes())
                        .collect::<Vec<[u8; 8]>>()
                        .into_flattened()
                };
                return Some(Some((byte_off, bytes)));
            }
        }
    }

    // Text-only `PromptPosition` (`ctx.images.is_empty()`): write sequential
    // mRoPE triples directly without allocating `TokenLayout` or `Vec<i64>`.
    if src == PromptPosition
        && ctx.images.is_empty()
        && input.indexing == indexing::PACKED_TOKEN
        && matches!(width, 4 | 8)
    {
        if batched {
            let axes = usize::try_from(row.max(1)).ok()?;
            let total_elems = usize::try_from(count).ok()?.checked_mul(axes)?;
            let nbytes = (total_elems as u64).checked_mul(width)?;
            if nbytes > buffer.capacity {
                return Some(None);
            }
            let mut bytes = Vec::with_capacity(usize::try_from(nbytes).ok()?);
            if width == 8 {
                for l in ctx.lanes {
                    for k in 0..l.tokens.len() {
                        let le = (l.consumed + k as i64).to_le_bytes();
                        for _ in 0..axes {
                            bytes.extend_from_slice(&le);
                        }
                    }
                }
            } else {
                for l in ctx.lanes {
                    for k in 0..l.tokens.len() {
                        let le = ((l.consumed + k as i64) as i32).to_le_bytes();
                        for _ in 0..axes {
                            bytes.extend_from_slice(&le);
                        }
                    }
                }
            }
            return Some(Some((byte_off, bytes)));
        } else if row == 3 && ctx.tokens.len() as u64 == count {
            let n = ctx.tokens.len();
            let start_pos = ctx.positions_start as i64;
            let nbytes = n.checked_mul(3)?.checked_mul(width as usize)?;
            let mut bytes = Vec::with_capacity(nbytes);
            if width == 8 {
                for k in 0..n {
                    let le = (start_pos + k as i64).to_le_bytes();
                    bytes.extend_from_slice(&le);
                    bytes.extend_from_slice(&le);
                    bytes.extend_from_slice(&le);
                }
            } else {
                for k in 0..n {
                    let le = ((start_pos + k as i64) as i32).to_le_bytes();
                    bytes.extend_from_slice(&le);
                    bytes.extend_from_slice(&le);
                    bytes.extend_from_slice(&le);
                }
            }
            return Some(Some((byte_off, bytes)));
        }
    }

    // Text-only image-layout auxiliaries (`ctx.images.is_empty()`): constant
    // `-1` / `0` fills without allocating `TokenLayout` or `Vec<i64>`.
    if !batched
        && ctx.images.is_empty()
        && input.indexing == indexing::PACKED_TOKEN
        && row == 1
        && ctx.tokens.len() as u64 == count
    {
        match src {
            ImageFeatureIndex => {
                let len = usize::try_from(count.checked_mul(width)?).ok()?;
                return Some(Some((byte_off, vec![0xFFu8; len])));
            }
            ImageLeftContext | ImageRightContext => {
                let len = usize::try_from(count.checked_mul(width)?).ok()?;
                return Some(Some((byte_off, vec![0x00u8; len])));
            }
            _ => {}
        }
    }

    // Batched `SUBMISSION_ROW` per-lane scalar inputs (`row == 1`, `width` 4 or 8):
    // encode live lane rows and trailing `fill` directly into bytes.
    let is_spec_prefix_limit = input.is_speculative_prefix_limit();
    if batched
        && input.indexing == indexing::SUBMISSION_ROW
        && row == 1
        && matches!(width, 4 | 8)
        && (is_spec_prefix_limit
            || matches!(
                src,
                RequestSlot
                    | RequestGeneration
                    | LiveStateRow
                    | SampleEnabled
                    | ConsumedTokens
                    | SnapshotConsumedTokens
                    | QueryLength
                    | PendingToken
                    | SamplingSeed
                    | SamplingTopK
            ))
    {
        let live_n = ctx.lanes.len();
        if (live_n as u64).checked_mul(width)? > buffer.capacity {
            return Some(None);
        }
        let out_rows = if count > live_n as u64 {
            usize::try_from(count).ok()?
        } else {
            live_n
        };
        if ctx.padded_submission_rows && (out_rows as u64).checked_mul(width)? > buffer.capacity {
            return Some(None);
        }
        let nbytes = out_rows.checked_mul(width as usize)?;
        let mut bytes = Vec::with_capacity(nbytes);
        let write_val = |buf: &mut Vec<u8>, v: i64| {
            if width == 8 {
                buf.extend_from_slice(&v.to_le_bytes());
            } else {
                buf.extend_from_slice(&(v as i32).to_le_bytes());
            }
        };
        for l in ctx.lanes {
            let v = if is_spec_prefix_limit {
                l.tokens.len() as i64
            } else {
                match src {
                    RequestSlot => l.slot,
                    RequestGeneration => l.generation,
                    LiveStateRow => l.state_slot,
                    SampleEnabled => i64::from(l.sample),
                    ConsumedTokens | SnapshotConsumedTokens => l.consumed,
                    QueryLength => l.tokens.len() as i64,
                    PendingToken => l.pending,
                    SamplingSeed => l.seed as i64,
                    SamplingTopK => i64::from(admission_top_k(l.top_k)),
                    _ => unreachable!(),
                }
            };
            write_val(&mut bytes, v);
        }
        for _ in live_n..out_rows {
            write_val(&mut bytes, fill);
        }
        return Some(Some((byte_off, bytes)));
    }

    // Batched `LiveRows` (`SCALAR`, `width` 4 or 8): single integer count.
    if batched
        && src == LiveRows
        && input.indexing == indexing::SCALAR
        && matches!(width, 4 | 8)
        && width <= buffer.capacity
    {
        let v = ctx.lanes.len() as i64;
        let bytes = if width == 8 {
            v.to_le_bytes().to_vec()
        } else {
            (v as i32).to_le_bytes().to_vec()
        };
        return Some(Some((byte_off, bytes)));
    }

    // Unconstrained `GrammarEnabled` (`SUBMISSION_ROW` or `SCALAR`, `row == 1`
    // for submission row): write element 0 = 0 and remaining elements = `fill`.
    if src == GrammarEnabled
        && !ctx.grammar.is_some_and(|(_, on)| on)
        && ((input.indexing == indexing::SUBMISSION_ROW && row == 1)
            || input.indexing == indexing::SCALAR)
    {
        let total_elems = if batched && input.indexing == indexing::SUBMISSION_ROW {
            count.max(ctx.lanes.len() as u64)
        } else {
            count.checked_mul(row)?
        };
        let nbytes = total_elems.checked_mul(width)?;
        if batched
            && ctx.padded_submission_rows
            && input.indexing == indexing::SUBMISSION_ROW
            && nbytes > buffer.capacity
        {
            return Some(None);
        }
        let n = usize::try_from(total_elems).ok()?;
        let mut bytes = Vec::with_capacity(usize::try_from(nbytes).ok()?);
        for idx in 0..n {
            let v = if idx == 0 { 0 } else { fill };
            match width {
                8 => bytes.extend_from_slice(&v.to_le_bytes()),
                4 => bytes.extend_from_slice(&(v as i32).to_le_bytes()),
                1 => bytes.push(v as u8),
                _ => unreachable!(),
            }
        }
        return Some(Some((byte_off, bytes)));
    }

    // `request_state_rows` (int64, REQUEST_ROW).
    if src == LiveStateRows && input.indexing == indexing::REQUEST_ROW && width == 8 {
        let occupied = ctx
            .execution_rows
            .max(contract.state_rows_per_request)
            .max(1);
        let row_usize = usize::try_from(row).ok()?;
        if batched {
            let nbytes = row.checked_mul(ctx.lanes.len() as u64)?.checked_mul(8)?;
            if nbytes > buffer.capacity {
                return Some(None);
            }
            let mut bytes = vec![0u8; usize::try_from(nbytes).ok()?];
            let live_cols = (occupied as usize).min(row_usize);
            for (l_idx, lane) in ctx.lanes.iter().enumerate() {
                let base = l_idx * row_usize * 8;
                for c in 0..live_cols {
                    let v = lane.state_slot + c as i64;
                    bytes[base + c * 8..base + (c + 1) * 8].copy_from_slice(&v.to_le_bytes());
                }
            }
            return Some(Some((byte_off, bytes)));
        } else if count == 1 {
            let nbytes = row_usize.checked_mul(8)?;
            let mut bytes = vec![0u8; nbytes];
            let live_cols = (occupied as usize).min(row_usize);
            for c in 0..live_cols {
                let v = ctx.state_slot + c as i64;
                bytes[c * 8..(c + 1) * 8].copy_from_slice(&v.to_le_bytes());
            }
            return Some(Some((byte_off, bytes)));
        }
    }

    None
}

/// One input's values, `count * row` of them, filled with `fill` where the
/// request does not write.
/// The values a batched launch stages, one row per lane.
///
/// `None` means "this input is not per-lane" and the caller falls back to the
/// single-request path, which every lane shares. That is deliberate: a batched image
/// or a batched position layout is a different problem (each lane's run would need its
/// own span), and publishing sources as shared until they are really per-lane keeps a
/// batch from silently giving lane 1 lane 0's value.
fn batched_values(
    input: &ContractInput,
    contract: &GraphContract,
    ctx: &StageCtx,
    row: u64,
    fill: i64,
) -> Option<Vec<i64>> {
    use ValueSource::*;
    let lanes = ctx.lanes;
    // A packed speculative graph stages immutable per-lane ceilings, not the
    // host-selected query lengths. The stagers carry each lane's ceiling as
    // its placeholder token-slice length, so this is one row per submission.
    if input.is_speculative_prefix_limit() {
        return Some(lanes.iter().map(|l| l.tokens.len() as i64).collect());
    }
    match source_of(input.source) {
        // A prefill carries every lane's tokens back to back, which is what makes a
        // batch one launch: `packing.rs` walks the packed run lane by lane.
        PromptToken | PromptAndPendingToken
            if crate::contract::is_prefill_operation(contract.kind) =>
        {
            let mut v = Vec::new();
            for l in lanes {
                v.extend(l.tokens.iter().map(|t| i64::from(*t)));
            }
            Some(v)
        }
        // A prefill packs its tokens (the arm above); a decode carries exactly the
        // token the previous launch sampled, and that token is each lane's own. Staging
        // one shared pending value here is how a batch would answer lane 0's token on
        // every lane.
        PromptToken | PromptAndPendingToken => Some(lanes.iter().map(|l| l.pending).collect()),
        // A speculative page table is one row per request, and the official
        // packer writes only the view's source slice (`page_offset..` of the
        // request's page list) from column 0, leaving every other column
        // untouched (`helios/src/model/packing.rs:411-427`;
        // `helios/src/model/inputs.rs:96-124`). The `REQUEST_ROW` walk calls
        // this once per lane with a one-lane context, so the returned vector is
        // that lane's row and `stage_with_layout` adds the physical row start.
        // A dense page table keeps the old rule below: its whole row is staged
        // with `binding.padding`, because that device input is already
        // GPU-confirmed and `--mtp` must not change it.
        PageTable if contract.kind == SPECULATIVE_KIND => {
            let offset = ctx
                .cache
                .and_then(|c| c.page_tables.iter().find(|t| t.buffer == input.name))
                .map_or(0, |t| t.page_offset) as usize;
            let lane = lanes.first().filter(|_| lanes.len() == 1)?;
            let width = row.max(1) as usize;
            let source = lane.pages.get(offset..).unwrap_or(&[]);
            Some(
                source
                    .iter()
                    .take(width)
                    .map(|page| i64::from(*page))
                    .collect(),
            )
        }
        // Each dense lane's page table is its own row: lane i's pages start at
        // `i * row` plus the view's page offset and run for as long as that
        // lane's list. Sharing one list means every lane reads and writes lane
        // 0's pages - the KV of a whole batch in one row.
        PageTable => {
            let offset = ctx
                .cache
                .and_then(|c| c.page_tables.iter().find(|t| t.buffer == input.name))
                .map_or(0, |t| t.page_offset) as usize;
            let width = row.max(1) as usize;
            let mut v = vec![fill; width * lanes.len()];
            for (l, lane) in lanes.iter().enumerate() {
                for (k, p) in lane.pages.iter().enumerate() {
                    if let Some(slot) = v.get_mut(l * width + offset + k) {
                        *slot = i64::from(*p);
                    }
                }
            }
            Some(v)
        }
        RequestSlot => Some(lanes.iter().map(|l| l.slot).collect()),
        RequestGeneration => Some(lanes.iter().map(|l| l.generation).collect()),
        // `state_row` is one int64 per lane (the row each lane's state lives in), and
        // `sample_enabled` is one flag per lane: a batch that enables sampling for
        // lane 0 only decodes lane 0 and repeats its token on every other row.
        LiveStateRow => Some(lanes.iter().map(|l| l.state_slot).collect()),
        // One flag per lane: a packed prefill samples only the lanes whose final
        // chunk is in this launch, and a shared flag either skips a lane's sample
        // or samples a partial prompt.
        SampleEnabled => Some(lanes.iter().map(|l| i64::from(l.sample)).collect()),
        // A packed prefill's positions run from each lane's own absolute offset.
        // Text-only rows repeat the position on all axes (the mRoPE triple for
        // text is `[p, p, p]`); an image run has per-axis positions and is not
        // packed, which the cohort gate refuses.
        PromptPosition => {
            let axes = row.max(1);
            let mut v = Vec::with_capacity(
                lanes.iter().map(|l| l.tokens.len()).sum::<usize>() * axes as usize,
            );
            for l in lanes {
                for k in 0..l.tokens.len() {
                    let p = l.consumed + k as i64;
                    v.extend(std::iter::repeat_n(p, axes as usize));
                }
            }
            Some(v)
        }
        ConsumedTokens | SnapshotConsumedTokens => Some(lanes.iter().map(|l| l.consumed).collect()),
        QueryLength => Some(lanes.iter().map(|l| l.tokens.len() as i64).collect()),
        // The number of lanes in this submission. It is a scalar, not one value per
        // lane: the maintenance kernel walks this many rows.
        LiveRows => Some(vec![lanes.len() as i64]),
        PendingToken => Some(lanes.iter().map(|l| l.pending).collect()),
        // `request_state_rows` is a *block* per lane, `row` int64 wide: column 0 is
        // the lane's own state row and 1.. are its speculative rows. The launch's
        // execution block is `StageCtx::execution_rows`: one for the dense and
        // ABI-4 fifteen-input paths, the catalogue-wide maximum (eight) for
        // upstream ABI 6. Reading the width from the per-graph declaration is the
        // flat-index mistake the packager fixed; reading zero past the block is
        // what keeps a wide input harmless for a one-row graph.
        LiveStateRows => {
            let occupied = ctx
                .execution_rows
                .max(contract.state_rows_per_request)
                .max(1);
            let mut v = Vec::with_capacity(lanes.len() * row as usize);
            for l in lanes {
                for c in 0..row {
                    v.push(if c < occupied {
                        l.state_slot + c as i64
                    } else {
                        0
                    });
                }
            }
            Some(v)
        }
        // The seed and top-k sources are per active row in the official
        // packer (`packing.rs:670-671`). Staging the shared context value here
        // would give every lane lane 0's stream and cutoff.
        SamplingSeed => Some(lanes.iter().map(|l| l.seed as i64).collect()),
        SamplingTopK => Some(
            lanes
                .iter()
                .map(|l| i64::from(admission_top_k(l.top_k)))
                .collect(),
        ),
        // Copy drafting is not produced by this runtime: every lane stages "no
        // proposals" in its own request row. The single-request path fills one
        // row; in a batch that leaves lanes 1..N holding whatever a previous
        // launch left there - another request's draft ids/grammar mask - and the
        // speculative commit would validate them as this wave's offers.
        CopyTokenIds | CopyConsumedTokens | CopyGrammarMask => {
            Some(vec![-1; row as usize * lanes.len()])
        }
        CopyTokenCount | CopyGeneration | CopyGrammarCount => {
            Some(vec![fill; row as usize * lanes.len()])
        }
        // An unconstrained speculative batch stages the disabled mask for every
        // lane. A constrained lane is refused with `--mtp` before admission; the
        // grammar path's explicit per-row writes still override this if it ever
        // shares a batch.
        GrammarMask => Some(vec![-1; row as usize * lanes.len()]),
        _ => None,
    }
}

/// The request-wide layout, computed at most once per launch on the first
/// fallback input that asks for it.
fn layout_ref<'a>(
    ctx: &StageCtx,
    cached: &'a mut Option<crate::stage::TokenLayout>,
) -> &'a crate::stage::TokenLayout {
    cached.get_or_insert_with(|| layout(ctx))
}

fn row_values(
    input: &ContractInput,
    contract: &GraphContract,
    ctx: &StageCtx,
    count: u64,
    row: u64,
    fill: i64,
    cached_layout: &mut Option<crate::stage::TokenLayout>,
) -> Option<Vec<i64>> {
    use ValueSource::*;
    // The single-request speculative stager carries the lane's ceiling as the
    // placeholder token slice; one int32 submission row is enough.
    if input.is_speculative_prefix_limit() {
        let mut values = vec![fill; (count * row) as usize];
        if let Some(slot) = values.first_mut() {
            *slot = ctx.tokens.len() as i64;
        }
        return Some(values);
    }
    // A page table is the one source whose staged extent is its page count
    // rather than a whole row: `append_pages` writes `count` entries at
    // `slot * width`, leaving the rest of the row alone.
    let page_table = source_of(input.source) == PageTable;
    let page_offset = if page_table {
        ctx.cache
            .and_then(|c| c.page_tables.iter().find(|t| t.buffer == input.name))
            .map_or(0, |t| t.page_offset)
    } else {
        0
    };
    // The source-slice rule belongs to the speculative graph kind; a dense or
    // prefill page table keeps the pre- extent (`count + page_offset`) so
    // its GPU-confirmed bytes do not move with `--mtp`.
    let source_slice = page_table && contract.kind == SPECULATIVE_KIND;
    let slots = if source_slice {
        // Source slice only: `page_offset..` of the request's page list, at
        // destination column 0 (`helios/src/model/packing.rs:411-427`).
        ctx.pages
            .len()
            .saturating_sub(page_offset as usize)
            .min(row as usize) as u64
    } else if page_table {
        count + page_offset
    } else {
        count * row
    };
    let mut values = vec![fill; slots as usize];
    let mut put = |at: usize, v: i64| {
        if let Some(slot) = values.get_mut(at) {
            *slot = v;
        }
    };
    match source_of(input.source) {
        // A constant carries its value in `value_offset`, which the encoder
        // below adds to every live entry: the base value is 0, not the
        // binding's padding (`helios/src/model/packing.rs:435-436,770-783`).
        // Starting from `fill` made a constant with `offset = -1` and
        // `padding = -1` stage -2, which is why the init source used to be
        // overridden with the live state row instead.
        Constant => values.iter_mut().for_each(|v| *v = 0),
        RequestSlot => put(0, ctx.slot),
        RequestGeneration => put(0, ctx.generation),
        LiveRows => {
            // `packing.rs`: the number of lanes in this submission.
            values.iter_mut().for_each(|v| *v = 1);
        }
        QueryLength => put(0, ctx.tokens.len() as i64),
        SampleEnabled => put(0, i64::from(ctx.sample)),
        PromptToken => {
            for (k, t) in ctx.tokens.iter().enumerate() {
                put(k, i64::from(*t));
            }
        }
        PendingToken => put(0, ctx.pending),
        PromptAndPendingToken => {
            if crate::contract::is_prefill_operation(contract.kind) {
                // A prefill carries its tokens; a decode carries the one pending
                // token, which is the token at the request's consumed position.
                for (k, t) in ctx.tokens.iter().enumerate() {
                    put(k, i64::from(*t));
                }
            } else {
                put(0, ctx.pending);
            }
        }
        PromptPosition => {
            // Three mRoPE axes per token: equal for text, `(t, t+y, t+x)` inside an
            // image run. The same rule the template path uses.
            let l = layout_ref(ctx, cached_layout);
            for (k, p) in l.positions.iter().enumerate() {
                put(k, *p);
            }
        }
        ImageFeatureIndex => {
            let l = layout_ref(ctx, cached_layout);
            for (k, f) in l.features.iter().enumerate() {
                put(k, i64::from(*f));
            }
        }
        ImageLeftContext => {
            let l = layout_ref(ctx, cached_layout);
            for (k, v) in l.left.iter().enumerate() {
                put(k, *v);
            }
        }
        ImageRightContext => {
            // The SigLIP lane's control: with the span zeroed the tower still runs
            // and the answer goes wrong in a specific way (their forced-causal run
            // prints Red/Blue/Blue/Green). Keeping the control makes "the span is
            // doing the work" a measurement rather than a claim.
            static ZERO_RIGHT_CONTEXT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let zero = *ZERO_RIGHT_CONTEXT
                .get_or_init(|| std::env::var_os("EMBER_ZERO_RIGHT_CONTEXT").is_some());
            let l = layout_ref(ctx, cached_layout);
            for (k, v) in l.right.iter().enumerate() {
                put(k, if zero { 0 } else { *v });
            }
        }
        PageTable => {
            if source_slice {
                // `packing.rs` stages the request's pages from the view's own
                // page offset at column 0 of the row; trailing entries are
                // untouched.
                for (k, p) in ctx.pages.iter().skip(page_offset as usize).enumerate() {
                    put(k, i64::from(*p));
                }
            } else {
                // Dense/prefill keep the view's page offset inside the row, as
                // the GPU-confirmed path staged it before.
                for (k, p) in ctx.pages.iter().enumerate() {
                    put(page_offset as usize + k, i64::from(*p));
                }
            }
        }
        LiveStateRows => {
            // `packing.rs`: the request's state slot, then the next rows one each,
            // for as many rows as this launch's execution block occupies.
            let rows = ctx
                .execution_rows
                .max(contract.state_rows_per_request)
                .max(1);
            for c in 0..row {
                put(
                    c as usize,
                    if c < rows {
                        ctx.state_slot + c as i64
                    } else {
                        0
                    },
                );
            }
        }
        LiveStateRow => put(0, ctx.state_slot),
        PrefixStateRow => put(0, ctx.prefix_slot),
        SnapshotStateRow => put(0, ctx.snapshot_slot),
        ConsumedTokens => put(0, ctx.consumed),
        SnapshotConsumedTokens => put(0, ctx.snapshot_consumed),
        PrefillRow => put(0, 0),
        // A batch's per-lane path narrows `ctx.lanes` to one lane in
        // `for_lane`; use that lane's values when present, so a graph that
        // declares the seed/top-k source as REQUEST_ROW stages each request's
        // own value rather than lane 0's.
        SamplingSeed => put(
            0,
            ctx.lanes
                .first()
                .map_or(ctx.sampling.seed, |lane| lane.seed) as i64,
        ),
        SamplingTopK => put(
            0,
            i64::from(admission_top_k(
                ctx.lanes
                    .first()
                    .map_or(ctx.sampling.top_k, |lane| lane.top_k),
            )),
        ),
        MaxNewTokens => put(0, i64::from(ctx.max_new_tokens)),
        EosTokenIds => {
            for (k, e) in ctx.eos_ids.iter().enumerate() {
                put(k, i64::from(*e));
            }
            for k in ctx.eos_ids.len()..row as usize {
                put(k, -1);
            }
        }
        EosCount => put(
            0,
            ctx.lanes
                .first()
                .map_or(ctx.eos_count, |lane| lane.eos_count) as i64,
        ),
        // Handled before the integer path: six f32 values.
        SamplingParameters => return None,
        PromptTargetToken => {
            // Scored prefill's targets are the next token after each position; this
            // build has no scored-prefill request yet.
            return None;
        }
        PromptHistogram => {
            // One row per slot over the vocabulary: a count of the prompt's ids.
            for t in ctx.prompt {
                if let Some(v) = values.get_mut(*t as usize) {
                    *v += 1;
                }
            }
        }
        GrammarMask => {
            // A request with a grammar stages its own packed row; the word count
            // is the row width (vocab/32 words), so a mask of another width is
            // refused here rather than silently truncating the constraint.
            // An unconstrained request stages "no mask" - all ones - which is
            // byte-identical to what every request staged before grammars.
            match ctx.grammar {
                Some((words, true)) => {
                    if words.len() != values.len() {
                        return None;
                    }
                    // An enabled row with no allowed token cannot sample anything.
                    // A grammar that is complete reports `GrammarStep::Complete`
                    // instead of a zero row, so a zero row here is invalid and must
                    // not be staged as a constraint.
                    if words.iter().all(|w| *w == 0) {
                        return None;
                    }
                    for (v, w) in values.iter_mut().zip(words.iter()) {
                        *v = *w as i64;
                    }
                }
                _ => {
                    for v in values.iter_mut() {
                        *v = -1;
                    }
                }
            }
        }
        GrammarEnabled => put(0, ctx.grammar.is_some_and(|(_, on)| on) as i64),
        // The feature slot is a scalar: which of the vision slots this request's
        // features went to. -1 means the request carries no image.
        ImageFeatureSlot => put(0, ctx.feature_slot),
        // Handled before the integer path: the image's own bytes.
        ImageTensor => return None,
        AudioTensor => return None,
        // Handled before the integer path: the advisory lookahead is all zeros.
        PromptLookaheadToken | PromptLookaheadLength => return None,
        // A request with no drafts to verify says so rather than leaving the graph to
        // read whatever the previous launch left: token ids -1, count 0, expected
        // consumed -1, generation 0, and an all-ones mask with count 0. That is what
        // the publisher's own first speculative step stages.
        CopyTokenIds => {
            for v in values.iter_mut() {
                *v = -1;
            }
        }
        CopyConsumedTokens => {
            for v in values.iter_mut() {
                *v = -1;
            }
        }
        CopyTokenCount | CopyGeneration | CopyGrammarCount => put(0, 0),
        CopyGrammarMask => {
            for v in values.iter_mut() {
                *v = -1;
            }
        }
        Unspecified => return None,
    }
    Some(values)
}

/// The upstream `ValueSource` enum, as a Rust type, so a match cannot silently
/// fall through when a new source appears in a package.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)]
enum ValueSource {
    Unspecified,
    Constant,
    RequestSlot,
    RequestGeneration,
    LiveRows,
    QueryLength,
    SampleEnabled,
    PromptToken,
    PendingToken,
    PromptAndPendingToken,
    PromptPosition,
    ImageFeatureIndex,
    ImageLeftContext,
    ImageRightContext,
    PageTable,
    LiveStateRows,
    LiveStateRow,
    PrefixStateRow,
    SnapshotStateRow,
    ConsumedTokens,
    SnapshotConsumedTokens,
    PrefillRow,
    SamplingSeed,
    SamplingParameters,
    SamplingTopK,
    MaxNewTokens,
    EosTokenIds,
    EosCount,
    PromptHistogram,
    GrammarMask,
    GrammarEnabled,
    CopyTokenIds,
    CopyTokenCount,
    CopyConsumedTokens,
    CopyGeneration,
    CopyGrammarMask,
    CopyGrammarCount,
    ImageTensor,
    ImageFeatureSlot,
    PromptTargetToken,
    AudioTensor,
    PromptLookaheadToken,
    PromptLookaheadLength,
}

fn source_of(v: u64) -> ValueSource {
    use ValueSource::*;
    match v {
        1 => Constant,
        2 => RequestSlot,
        3 => RequestGeneration,
        4 => LiveRows,
        5 => QueryLength,
        6 => SampleEnabled,
        7 => PromptToken,
        8 => PendingToken,
        9 => PromptAndPendingToken,
        10 => PromptPosition,
        11 => ImageFeatureIndex,
        12 => ImageLeftContext,
        13 => ImageRightContext,
        14 => PageTable,
        15 => LiveStateRows,
        16 => LiveStateRow,
        17 => PrefixStateRow,
        18 => SnapshotStateRow,
        19 => ConsumedTokens,
        20 => SnapshotConsumedTokens,
        21 => PrefillRow,
        22 => SamplingSeed,
        23 => SamplingParameters,
        24 => SamplingTopK,
        25 => MaxNewTokens,
        26 => EosTokenIds,
        27 => EosCount,
        28 => PromptHistogram,
        29 => GrammarMask,
        30 => GrammarEnabled,
        31 => CopyTokenIds,
        32 => CopyTokenCount,
        33 => CopyConsumedTokens,
        34 => CopyGeneration,
        35 => CopyGrammarMask,
        36 => CopyGrammarCount,
        37 => ImageTensor,
        38 => ImageFeatureSlot,
        39 => PromptTargetToken,
        40 => AudioTensor,
        41 => PromptLookaheadToken,
        42 => PromptLookaheadLength,
        _ => Unspecified,
    }
}

/// The Qwen vision tensors, from the image the caller prepared.
///
/// The names and extents are the runtime's own (`frontend/images/packing.rs`,
/// `tensor_layout`), not this build's invention: 1536 floats per patch for the
/// pixels (R,G,B in 2x2 patches of 16x16), two int64 position ids, four int64
/// neighbours and four f32 weights per patch, and a two-entry `cu_seqlens`. The
/// layout kind is declared by the package (`frontend.image_layout`); only Qwen is
/// staged here, and the other layouts are reported rather than guessed.
fn vision_tensor(
    name: &str,
    img: &crate::vision::VisionInputs,
    feature_offset: i64,
) -> Option<Vec<u8>> {
    Some(match name {
        "vision_pixel_values" => f32s(&img.pixel_values),
        "vision_position_ids" => i64s(&img.position_ids),
        "vision_interpolation_indices" => i64s(&img.interpolation_indices),
        "vision_interpolation_weights" => f32s(&img.interpolation_weights),
        "vision_cu_seqlens" => i32s(&img.cu_seqlens),
        "vision_num_patches" => i32s(&[img.num_patches as i32]),
        "vision_num_features" => i32s(&[img.published_features as i32]),
        "vision_merge_indices" if !img.merge_indices.is_empty() => i32s(&img.merge_indices),
        "vision_feature_offset" => i32s(&[feature_offset as i32]),
        _ => return None,
    })
}

/// The audio staging buffers declared by `AudioTensor`. Unlike image tensors,
/// mel and mask writes cover the whole declared block: a short second request
/// therefore cannot expose frames left by the first. Token indices are local to
/// the request's audio span and advance correctly across chunked prefill.
fn audio_tensor(
    input: &ContractInput,
    audio: Option<&crate::audio::AudioInputs>,
    ctx: &StageCtx,
) -> Option<Vec<u8>> {
    let scalar_i32 = |v: i64| -> Option<Vec<u8>> {
        (input.indexing == indexing::SCALAR).then(|| i32s(&[v as i32]))
    };
    match input.name.as_str() {
        "audio_input_features" => Some(f32s(&audio?.features)),
        "audio_input_features_mask" => Some(i32s(&audio?.feature_mask)),
        "audio_num_frames" => scalar_i32(i64::from(audio?.num_frames)),
        "audio_num_tokens" => scalar_i32(i64::from(audio?.num_tokens)),
        "audio_feature_slot" => scalar_i32(if audio.is_some() {
            ctx.audio_feature_slot
        } else {
            -1
        }),
        "audio_feature_offset" => scalar_i32(ctx.audio_feature_offset),
        "audio_generation" => (input.indexing == indexing::SCALAR).then(|| i64s(&[ctx.generation])),
        "audio_token_indices" if audio.is_some() => {
            let mut next = ctx.prompt[..ctx.positions_start.min(ctx.prompt.len())]
                .iter()
                .filter(|t| **t == ctx.audio_token)
                .count() as i32;
            let indices: Vec<i32> = ctx
                .tokens
                .iter()
                .map(|t| {
                    if *t == ctx.audio_token {
                        let at = next;
                        next += 1;
                        at
                    } else {
                        0
                    }
                })
                .collect();
            Some(i32s(&indices))
        }
        "audio_token_indices" => ctx.tokens.len().checked_mul(4).map(|n| vec![0; n]),
        _ => None,
    }
}

/// The prompt's mRoPE positions and image indices, computed once per call site.
///
/// A prefill launch stages only its own chunk, but the layout is a property of
/// the whole prompt: image run `k` owns the feature rows the tower published
/// for image `k`, and an image token's left/right span distances are measured
/// to the full span. Laying out the chunk alone restarts the image index and
/// feature base at every chunk boundary, which silently fed the third image's
/// tokens rows belonging to the second (and the second image's tail rows 0..).
fn layout(ctx: &StageCtx) -> crate::stage::TokenLayout {
    windowed_layout(
        ctx.prompt,
        ctx.tokens,
        ctx.images,
        ctx.image_token,
        ctx.positions_start,
    )
}

/// Lay out the request's whole prompt, then return the launch's token window.
///
/// `positions_start` is the absolute token index where `tokens` begins (the
/// prefill ladder slices `ids[start..end]` and passes `start`). A request with
/// no images keeps the old chunk-local fast path: its layout is just sequential
/// positions and -1 feature rows.
fn windowed_layout(
    prompt: &[u32],
    tokens: &[u32],
    images: &[crate::vision::VisionInputs],
    image_token: u32,
    positions_start: usize,
) -> crate::stage::TokenLayout {
    if images.is_empty() {
        return crate::stage::token_layout(tokens, images, image_token, positions_start);
    }
    let end_wanted = positions_start.saturating_add(tokens.len());
    if prompt.is_empty() || prompt.len() < end_wanted {
        // No whole prompt to derive the window from (a synthetic frame or a
        // batch lane): keep the old chunk-local behaviour rather than stage
        // nothing.
        return crate::stage::token_layout(tokens, images, image_token, positions_start);
    }
    let start = positions_start.min(prompt.len());
    let end = end_wanted.min(prompt.len());
    crate::stage::token_layout_window(prompt, images, image_token, start, end)
}

fn f32s(v: &[f32]) -> Vec<u8> {
    v.iter()
        .map(|x| x.to_le_bytes())
        .collect::<Vec<[u8; 4]>>()
        .into_flattened()
}

fn i32s(v: &[i32]) -> Vec<u8> {
    v.iter()
        .map(|x| x.to_le_bytes())
        .collect::<Vec<[u8; 4]>>()
        .into_flattened()
}

fn i64s(v: &[i64]) -> Vec<u8> {
    v.iter()
        .map(|x| x.to_le_bytes())
        .collect::<Vec<[u8; 8]>>()
        .into_flattened()
}

#[cfg(test)]
#[rustfmt::skip]
mod tests;
#[cfg(test)]
#[rustfmt::skip]
mod chunked_image_layout_tests;

#[cfg(test)]
mod direct_stage_parity_tests {
    use super::*;
    use crate::contract::{CacheContract, PageTableView};
    use crate::plan::Allocation;

    fn mk_buf(name: &str, dtype: &str, shape: Vec<u64>, cap: u64, off: u64) -> BufferBinding {
        BufferBinding {
            name: name.into(),
            capacity: cap,
            dtype: dtype.into(),
            shape,
            device: Some("device-0".into()),
            offset: Some(off),
            arena_selector: None,
        }
    }

    fn mk_input(name: &str, source: u64, idx: u64, padding: i64, offset: i64) -> ContractInput {
        ContractInput {
            name: name.into(),
            tensor: None,
            source,
            indexing: idx,
            value_offset: offset,
            padding,
        }
    }

    #[test]
    fn direct_byte_staging_matches_generic_path_for_prefill_and_batched_decode() {
        let buffers = vec![
            mk_buf("prefill_tokens_i32", "int32", vec![16], 64, 0),
            mk_buf("prefill_tokens_i64", "int64", vec![16], 128, 64),
            mk_buf("prefill_positions_i64", "int64", vec![16, 3], 384, 192),
            mk_buf("prefill_positions_i32", "int32", vec![16, 3], 192, 576),
            mk_buf("image_feature_index", "int32", vec![16], 64, 768),
            mk_buf("image_left_context", "int64", vec![16], 128, 832),
            mk_buf("image_right_context", "int64", vec![16], 128, 960),
            mk_buf("page_tables", "int32", vec![4, 8], 128, 1088),
            mk_buf("draft_page_tables", "int32", vec![4, 8], 128, 1216),
            mk_buf("row_slot_ids", "int32", vec![4], 16, 1344),
            mk_buf("row_generations", "int64", vec![4], 32, 1360),
            mk_buf("sampling_top_k", "int32", vec![4], 16, 1392),
            mk_buf("sampling_seed", "int64", vec![4], 32, 1408),
        ];
        let cache = CacheContract {
            page_tokens: 16,
            page_tables: vec![
                PageTableView {
                    buffer: "page_tables".into(),
                    page_offset: 0,
                },
                PageTableView {
                    buffer: "draft_page_tables".into(),
                    page_offset: 2,
                },
            ],
            regions: 1,
        };
        let tokens = [11u32, 22, 33, 44, 55];
        let pages = [7i32, 8, 9];
        let sampling = Sampling::default();
        let prefill_contract = GraphContract {
            name: "prefill16".into(),
            kind: 2,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            pending_token: None,
            inputs: Vec::new(),
        };
        let ctx = StageCtx {
            slot: 2,
            generation: 5,
            seq: 9,
            tokens: &tokens,
            prompt: &tokens,
            positions_start: 10,
            consumed: 10,
            snapshot_consumed: 10,
            pending: 99,
            pages: &pages,
            state_slot: 3,
            execution_rows: 1,
            snapshot_slot: 0,
            prefix_slot: 0,
            concurrency: 4,
            lanes: &[],
            compact_request_rows: false,
            padded_submission_rows: false,
            cache: Some(&cache),
            image: None,
            images: &[],
            feature_slot: -1,
            feature_offset: 0,
            image_token: 0,
            audio: None,
            audio_feature_slot: -1,
            audio_feature_offset: 0,
            audio_token: 0,
            sampling: &sampling,
            max_new_tokens: 32,
            eos_ids: &[2],
            eos_count: 1,
            sample: true,
            grammar: None,
        };

        // Compare every direct-bytes single-request input against the generic
        // i64 path (which `value_offset = 1` vs adjusted values exercises, or
        // directly compare the staged bytes against explicit expected values).
        let check_single = |buf_idx: usize, source: u64, idx: u64, padding: i64| {
            let b = &buffers[buf_idx];
            let direct_in = mk_input(&b.name, source, idx, padding, 0);
            let direct = stage(&direct_in, b, &prefill_contract, &ctx).expect("direct stages");
            // Recompute via `row_values` directly to guarantee 100% parity.
            let width = dtype_width(&b.dtype);
            let row = b
                .shape
                .get(1..)
                .map_or(1, |s| s.iter().product::<u64>())
                .max(1);
            let count = match idx {
                indexing::PACKED_TOKEN => ctx.tokens.len() as u64,
                _ if source == 14 => ctx.pages.len() as u64,
                _ => 1,
            };
            let start = match idx {
                indexing::REQUEST_ROW => ctx.slot.max(0) as u64 * row,
                _ => 0,
            };
            let mut cached = None;
            let vals = row_values(
                &direct_in,
                &prefill_contract,
                &ctx,
                count,
                row,
                padding,
                &mut cached,
            )
            .expect("row_values");
            let mut expected = Vec::with_capacity(vals.len() * width as usize);
            for v in vals {
                match width {
                    8 => expected.extend_from_slice(&v.to_le_bytes()),
                    4 => expected.extend_from_slice(&(v as i32).to_le_bytes()),
                    1 => expected.push(v as u8),
                    _ => unreachable!(),
                }
            }
            assert_eq!(direct, (start * width, expected), "mismatch for {}", b.name);
        };

        check_single(0, 7, indexing::PACKED_TOKEN, 0);
        check_single(1, 9, indexing::PACKED_TOKEN, 0);
        check_single(2, 10, indexing::PACKED_TOKEN, 0);
        check_single(3, 10, indexing::PACKED_TOKEN, 0);
        check_single(4, 11, indexing::PACKED_TOKEN, -1);
        check_single(5, 12, indexing::PACKED_TOKEN, 0);
        check_single(6, 13, indexing::PACKED_TOKEN, 0);
        check_single(7, 14, indexing::REQUEST_ROW, 0);
        check_single(8, 14, indexing::REQUEST_ROW, -1);

        // Batched padded decode & batched prefill parity.
        let t0 = [1u32, 2, 3];
        let t1 = [4u32, 5];
        let p0 = [10i32, 11];
        let p1 = [20i32, 21, 22];
        let lanes = [
            Lane {
                slot: 0,
                generation: 100,
                consumed: 50,
                pending: 7,
                tokens: &t0,
                pages: &p0,
                state_slot: 1,
                seed: 42,
                top_k: 20,
                sample: true,
                eos_count: 1,
            },
            Lane {
                slot: 3,
                generation: 200,
                consumed: 80,
                pending: 8,
                tokens: &t1,
                pages: &p1,
                state_slot: 9,
                seed: 99,
                top_k: 0,
                sample: false,
                eos_count: 1,
            },
        ];
        let batch_ctx = StageCtx {
            lanes: &lanes,
            padded_submission_rows: true,
            ..ctx.clone()
        };
        for &(buf_idx, source, idx, padding) in &[
            (0usize, 7u64, indexing::PACKED_TOKEN, 0i64),
            (2, 10, indexing::PACKED_TOKEN, 0),
            (7, 14, indexing::ACTIVE_ROW, 0),
            (8, 14, indexing::ACTIVE_ROW, -1),
            (9, 2, indexing::SUBMISSION_ROW, -1),
            (10, 3, indexing::SUBMISSION_ROW, 0),
            (11, 24, indexing::SUBMISSION_ROW, 0),
            (12, 22, indexing::SUBMISSION_ROW, 0),
        ] {
            let b = &buffers[buf_idx];
            let inp = mk_input(&b.name, source, idx, padding, 0);
            let direct = stage(&inp, b, &prefill_contract, &batch_ctx).expect("batched direct");
            let width = dtype_width(&b.dtype);
            let row = b
                .shape
                .get(1..)
                .map_or(1, |s| s.iter().product::<u64>())
                .max(1);
            let mut vals = batched_values(&inp, &prefill_contract, &batch_ctx, row, padding)
                .expect("batched_values");
            if idx == indexing::SUBMISSION_ROW {
                vals.resize((batch_ctx.concurrency * row) as usize, padding);
            }
            let mut expected = Vec::with_capacity(vals.len() * width as usize);
            for v in vals {
                if width == 8 {
                    expected.extend_from_slice(&v.to_le_bytes());
                } else {
                    expected.extend_from_slice(&(v as i32).to_le_bytes());
                }
            }
            assert_eq!(direct, (0, expected), "batched mismatch for {}", b.name);
        }

        // PlanLookup linear vs HashMap path agrees on large plans.
        let mut many_bufs = buffers;
        for i in 0..80u64 {
            many_bufs.push(mk_buf(
                &format!("aux.{i}"),
                "int32",
                vec![1],
                4,
                2000 + i * 4,
            ));
        }
        let plan = LoadPlan {
            reservations: Vec::new(),
            allocations: vec![Allocation {
                name: "device-0".into(),
                va: 0x1_0000_0000,
                size: 4096,
                declared: 4096,
                storage: String::new(),
                extents: 0,
                stored: 0,
                arena: 0,
                memory: crate::manifest::Memory::Device,
            }],
            model_bytes: 0,
            stored_bytes: 0,
            modules: 1,
            kernels: 1,
            graphs: 1,
            concurrency: 4,
            state_pool_bytes: 0,
            scheduler_buffers: many_bufs.len(),
            buffers: many_bufs,
            violations: Vec::new(),
            notes: Vec::new(),
        };
        let lin = PlanLookup::new(&plan, 10);
        let map = PlanLookup::new(&plan, 500);
        assert!(lin.buffers.is_none());
        assert!(map.buffers.is_some());
        for b in &plan.buffers {
            assert_eq!(
                lin.buffer(&b.name).map(|x| x.offset),
                map.buffer(&b.name).map(|x| x.offset)
            );
        }
    }
}
