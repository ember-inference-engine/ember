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
    /// (`/tmp/flare-18b16e17/helios/src/model/packing.rs:468-475`,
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

impl<'a> StageCtx<'a> {
    /// The same launch context narrowed to one lane.
    ///
    /// A `REQUEST_ROW` input is one block per **request slot**; the official
    /// packer writes it at `slot * width` (`helios/src/model/packing.rs:446`),
    /// not at the lane's position in this launch. Staging a sub-wave at
    /// `0..N-1` overwrites a live sibling's page table or state-row block, so
    /// that sibling decodes another request's KV while its own completion row,
    /// generation and sequence still agree. Narrowing the context is what lets
    /// one `resolve_write` stage one lane's block at that lane's slot.
    fn for_lane(&self, lane: &'a Lane<'a>) -> StageCtx<'a> {
        let mut ctx = self.clone();
        ctx.lanes = std::slice::from_ref(lane);
        ctx.slot = lane.slot;
        ctx.generation = lane.generation;
        ctx
    }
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
    #[must_use]
    pub fn total_bytes(&self) -> usize {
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
    fn push_write(&mut self, input: &ContractInput, write: FrameWrite, plan: &LoadPlan) {
        if input.indexing == indexing::PACKED_TOKEN
            && matches!(input.source, 7 | 9 | 10 | 11 | 12 | 13 | 39)
        {
            if let Some(buffer) = plan.buffers.iter().find(|b| b.name == write.buffer) {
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
    let mut out = Planned::default();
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
    // A prefill graph asks for three layout products (feature indices, left and
    // right span distances). Derive the request-wide layout once per launch
    // rather than once per product: a chunked long prompt otherwise rebuilds
    // the whole-prompt layout three times for every chunk.
    let cached_layout = contract
        .inputs
        .iter()
        .any(|input| {
            matches!(
                source_of(input.source),
                ValueSource::ImageFeatureIndex
                    | ValueSource::ImageLeftContext
                    | ValueSource::ImageRightContext
            )
        })
        .then(|| layout(ctx));
    let grammar_on = ctx.grammar.is_some_and(|(_, on)| on);
    let is_grammar = |input: &ContractInput| {
        matches!(
            source_of(input.source),
            ValueSource::GrammarMask | ValueSource::GrammarEnabled
        )
    };
    let mut grammar_names: Vec<String> = Vec::new();
    let mut grammar_writes: Vec<Option<FrameWrite>> = Vec::new();
    let mut grammar_has_mask = false;
    let mut grammar_has_flag = false;
    if grammar_on {
        for input in &contract.inputs {
            if is_grammar(input) {
                grammar_names.push(input.name.clone());
                let resolved =
                    resolve_write(input, plan, contract, ctx, launch, cached_layout.as_ref());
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
                if let Some(write) = write {
                    out.push_write(input, write, plan);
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
            let mut writes = Vec::with_capacity(ctx.lanes.len());
            for lane in ctx.lanes {
                match resolve_write(
                    input,
                    plan,
                    contract,
                    &ctx.for_lane(lane),
                    launch,
                    cached_layout.as_ref(),
                ) {
                    Some(write) => writes.push(write),
                    None => {
                        writes.clear();
                        break;
                    }
                }
            }
            if writes.is_empty() {
                out.skipped.push(input.name.clone());
            } else {
                for write in writes {
                    out.push_write(input, write, plan);
                }
            }
            continue;
        }
        match resolve_write(input, plan, contract, ctx, launch, cached_layout.as_ref()) {
            Some(write) => out.push_write(input, write, plan),
            None => out.skipped.push(input.name.clone()),
        }
    }
    // A prefill launch also needs `prefill_row`: the number of rows prefilling, which
    // the maintenance kernel reads but no graph contract binds - the publisher's own
    // frame stages 1 for a one-request prefill. Without it a request is never admitted:
    // every launch reports `valid=0` and no token is sampled.
    if contract.kind == 4 || contract.kind == 12 {
        if let Some(buffer) = plan.buffers.iter().find(|b| b.name == "prefill_row") {
            if let (Some(device), Some(offset)) = (buffer.device.as_ref(), buffer.offset) {
                if let Some(allocation) = plan.allocations.iter().find(|a| &a.name == device) {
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
    if let Some(buffer) = plan
        .buffers
        .iter()
        .find(|b| b.name == "submission_sequence")
    {
        if let (Some(device), Some(offset)) = (buffer.device.as_ref(), buffer.offset) {
            if let Some(allocation) = plan.allocations.iter().find(|a| &a.name == device) {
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
    if let Some(buffer) = plan.buffers.iter().find(|b| b.name == "frame_index") {
        if let (Some(device), Some(offset)) = (buffer.device.as_ref(), buffer.offset) {
            if let Some(allocation) = plan.allocations.iter().find(|a| &a.name == device) {
                let data = (completion_frame(plan, ctx.seq) as i32)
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
fn resolve_write(
    input: &ContractInput,
    plan: &LoadPlan,
    contract: &GraphContract,
    ctx: &StageCtx,
    launch: usize,
    cached_layout: Option<&crate::stage::TokenLayout>,
) -> Option<FrameWrite> {
    let buffer = plan.buffers.iter().find(|b| b.name == input.name)?;
    let device = buffer.device.as_ref()?;
    let offset = buffer.offset?;
    let allocation = plan.allocations.iter().find(|a| &a.name == device)?;
    let (row_offset, data) = stage_with_layout(input, buffer, contract, ctx, cached_layout)?;
    let at = offset + row_offset;
    Some(FrameWrite {
        launch,
        buffer: input.name.clone(),
        offset: at,
        alloc: Some(device.clone()),
        len: data.len(),
        data: Some(data),
        addr: allocation.va + at,
        synchronous: false,
        stream: None,
    })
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
    stage_with_layout(input, buffer, contract, ctx, None)
}

/// Stage one input with an optional request-wide layout already computed by the
/// caller. The layout products are read by three separate inputs, so one
/// derivation per launch is enough; a direct `stage` call computes its own.
fn stage_with_layout(
    input: &ContractInput,
    buffer: &BufferBinding,
    contract: &GraphContract,
    ctx: &StageCtx,
    cached_layout: Option<&crate::stage::TokenLayout>,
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
    // The sampling parameters are floats, not integers: six f32 values laid out
    // in the order the admission block reads them.
    if source_of(input.source) == ValueSource::SamplingParameters {
        let s = ctx.sampling;
        let mut bytes = Vec::with_capacity(24);
        // Diagnostic: the field order of this block is the one the *publisher's* frame
        // uses ([temperature, top_p, min_p, repeat, presence, frequency]). A package
        // packed by another walk may order it differently, and a swapped pair looks
        // like "temperature does nothing" because the value lands in top_p.
        let swap = std::env::var_os("EMBER_SWAP_SAMPLING").is_some();
        let order = if swap {
            [
                s.top_p,
                s.temperature,
                s.min_p,
                s.repeat_penalty,
                s.presence_penalty,
                s.frequency_penalty,
            ]
        } else {
            [
                s.temperature,
                s.top_p,
                s.min_p,
                s.repeat_penalty,
                s.presence_penalty,
                s.frequency_penalty,
            ]
        };
        for v in order {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        return Some((0, bytes));
    }
    let fill = input.padding;
    // An `init` stages what its own contract declares, never a value this build
    // substitutes. The generic contract declares `state_source_slots` as a
    // CONSTANT with `value_offset = -1` for init
    // (`ignition/preparation/contract.py:51`), and the maintenance kernel
    // accepts a reset only when `source == -1`, `destination == the live row`
    // and `operation == 1` (`ignition/components/maintenance.py:42-43`,
    // `ignition/components/state_transfer.py:68`). A recipe that wants the
    // live row names the LIVE_STATE_ROW source instead (the qwen38 recipe
    // does), and that source still stages the row.
    if std::env::var("EMBER_TRACE_STATE").is_ok() && input.name.starts_with("state_") {
        crate::log::line(
            crate::log::Stream::Err,
            format_args!(
                "[ state ] {} kind={} source={} slot={} state_slot={} count={count}",
                input.name, contract.kind, input.source, ctx.slot, ctx.state_slot
            ),
        );
    }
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
        PromptToken | PromptAndPendingToken if contract.kind == 4 => {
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

/// The request-wide layout, borrowed when the launch already computed it and
/// derived only for the input that asks for it otherwise.
fn layout_cow<'a>(
    ctx: &'a StageCtx,
    cached: Option<&'a crate::stage::TokenLayout>,
) -> std::borrow::Cow<'a, crate::stage::TokenLayout> {
    match cached {
        Some(l) => std::borrow::Cow::Borrowed(l),
        None => std::borrow::Cow::Owned(layout(ctx)),
    }
}

fn row_values(
    input: &ContractInput,
    contract: &GraphContract,
    ctx: &StageCtx,
    count: u64,
    row: u64,
    fill: i64,
    cached_layout: Option<&crate::stage::TokenLayout>,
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
            if contract.kind == 4 {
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
            let l = layout_cow(ctx, cached_layout);
            for (k, p) in l.positions.iter().enumerate() {
                put(k, *p);
            }
        }
        ImageFeatureIndex => {
            let l = layout_cow(ctx, cached_layout);
            for (k, f) in l.features.iter().enumerate() {
                put(k, i64::from(*f));
            }
        }
        ImageLeftContext => {
            let l = layout_cow(ctx, cached_layout);
            for (k, v) in l.left.iter().enumerate() {
                put(k, *v);
            }
        }
        ImageRightContext => {
            // The SigLIP lane's control: with the span zeroed the tower still runs
            // and the answer goes wrong in a specific way (their forced-causal run
            // prints Red/Blue/Blue/Green). Keeping the control makes "the span is
            // doing the work" a measurement rather than a claim.
            let zero = std::env::var_os("EMBER_ZERO_RIGHT_CONTEXT").is_some();
            let l = layout_cow(ctx, cached_layout);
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
    let whole = crate::stage::token_layout(prompt, images, image_token, 0);
    let start = positions_start.min(whole.features.len());
    let end = end_wanted.min(whole.features.len());
    if start == 0 && end == whole.features.len() {
        return whole;
    }
    crate::stage::TokenLayout {
        positions: whole.positions[start * 3..end * 3].to_vec(),
        features: whole.features[start..end].to_vec(),
        left: whole.left[start..end].to_vec(),
        right: whole.right[start..end].to_vec(),
        next_position: end as i64,
    }
}

fn f32s(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn i32s(v: &[i32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn i64s(v: &[i64]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contract::ContractInput;

    fn sampling() -> Sampling {
        Sampling::default()
    }

    fn ctx<'a>(tokens: &'a [u32], pages: &'a [i32], sampling: &'a Sampling) -> StageCtx<'a> {
        StageCtx {
            slot: 0,
            generation: 1,
            seq: 3,
            tokens,
            prompt: tokens,
            positions_start: 0,
            consumed: 17,
            snapshot_consumed: 17,
            pending: -1,
            pages,
            state_slot: 1,
            execution_rows: 1,
            snapshot_slot: 2,
            prefix_slot: 1,
            concurrency: 16,
            lanes: &[],
            compact_request_rows: false,
            padded_submission_rows: false,
            cache: None,
            image: None,
            images: &[],
            feature_slot: -1,
            feature_offset: 0,
            image_token: crate::stage::IMAGE_TOKEN,
            audio: None,
            audio_feature_slot: -1,
            audio_feature_offset: 0,
            audio_token: 0,
            sampling,
            max_new_tokens: 8,
            eos_ids: &[248046],
            sample: true,
            eos_count: 1,
            grammar: None,
        }
    }

    fn input(name: &str, source: u64, indexing: u64) -> ContractInput {
        ContractInput {
            name: name.to_string(),
            source,
            indexing,
            value_offset: 0,
            padding: 0,
            tensor: None,
        }
    }

    fn buffer(name: &str, dtype: &str, capacity: u64, shape: &[u64]) -> BufferBinding {
        BufferBinding {
            name: name.to_string(),
            capacity,
            dtype: dtype.to_string(),
            shape: shape.to_vec(),
            device: Some("device-5".to_string()),
            offset: Some(0),
            arena_selector: None,
        }
    }

    fn graph(kind: u64) -> GraphContract {
        GraphContract {
            pending_token: None,
            name: "g".to_string(),
            kind,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            inputs: Vec::new(),
        }
    }

    /// A plan that carries these buffers on one allocation, so `plan_graph` can
    /// bind them. Mirrors the shapes the publisher's manifest produces.
    fn plan_with(buffers: Vec<BufferBinding>) -> LoadPlan {
        LoadPlan {
            reservations: Vec::new(),
            allocations: vec![crate::plan::Allocation {
                name: "device-5".to_string(),
                va: 0x1000_0000,
                size: 1 << 20,
                declared: 1 << 20,
                storage: String::new(),
                extents: 0,
                stored: 0,
                arena: 0,
                memory: crate::manifest::Memory::Device,
            }],
            model_bytes: 0,
            stored_bytes: 0,
            modules: 0,
            kernels: 0,
            graphs: 0,
            concurrency: 16,
            state_pool_bytes: 0,
            scheduler_buffers: 0,
            buffers,
            violations: Vec::new(),
            notes: Vec::new(),
        }
    }

    /// Reassemble the bytes a planned buffer received, by the writes' own
    /// offsets. A `REQUEST_ROW` input now emits one write per lane at that
    /// lane's slot, so a test that reads only the first write sees one row.
    fn staged_bytes(planned: &Planned, name: &str) -> Vec<u8> {
        let mut out = Vec::new();
        for write in planned.writes.iter().filter(|write| write.buffer == name) {
            let at = usize::try_from(write.offset).expect("a staging offset fits usize");
            let data = write
                .data
                .as_deref()
                .expect("a staging write carries its bytes");
            if out.len() < at + data.len() {
                out.resize(at + data.len(), 0);
            }
            out[at..at + data.len()].copy_from_slice(data);
        }
        out
    }

    /// The same bytes, padded to a declared capacity so an unwritten row is
    /// observable as zeros instead of being truncated away.
    fn staged_bytes_of(planned: &Planned, name: &str, capacity: usize) -> Vec<u8> {
        let mut out = vec![0u8; capacity];
        for write in planned.writes.iter().filter(|write| write.buffer == name) {
            let at = usize::try_from(write.offset).expect("a staging offset fits usize");
            let data = write
                .data
                .as_deref()
                .expect("a staging write carries its bytes");
            out[at..at + data.len()].copy_from_slice(data);
        }
        out
    }

    fn staged_i64s(planned: &Planned, name: &str) -> Vec<i64> {
        staged_bytes(planned, name)
            .as_chunks::<8>()
            .0
            .iter()
            .map(|bytes| i64::from_le_bytes(*bytes))
            .collect()
    }

    fn staged_i32s(planned: &Planned, name: &str) -> Vec<i32> {
        staged_bytes(planned, name)
            .as_chunks::<4>()
            .0
            .iter()
            .map(|bytes| i32::from_le_bytes(*bytes))
            .collect()
    }

    #[test]
    fn the_completion_frame_is_the_layout_frame_not_the_lane_axis() {
        let three = plan_with(vec![buffer(
            "completion_records",
            "int64",
            2 * 16 * 24 * 8,
            &[2, 16, 24],
        )]);
        assert_eq!(completion_frame(&three, 1), 1);
        assert_eq!(completion_frame(&three, 2), 0);
        assert_eq!(completion_frame(&three, 9), 1);

        // A two-axis `[lanes, words]` table is one frame; the first axis is
        // the lane count, not a frame count. Staging `seq % lanes` would name
        // a frame the table does not have.
        let two = plan_with(vec![buffer(
            "completion_records",
            "int64",
            16 * 24 * 8,
            &[16, 24],
        )]);
        assert_eq!(completion_frame(&two, 7), 0);
        let header_only = plan_with(vec![buffer(
            "completion_records",
            "int64",
            16 * 8 * 8,
            &[16, 8],
        )]);
        assert_eq!(completion_frame(&header_only, 7), 0);
    }

    #[test]
    fn a_prompt_token_stages_one_eight_byte_id_per_token() {
        let tokens = [248045u32, 846, 198];
        let pages = [0i32, 1];
        let s = sampling();
        let c = ctx(&tokens, &pages, &s);
        let g = graph(4);
        let (_, bytes) = stage(
            &input("token_ids", 7, indexing::PACKED_TOKEN),
            &buffer("token_ids", "int64", 32_768, &[4096]),
            &g,
            &c,
        )
        .unwrap();
        assert_eq!(bytes.len(), 24, "three ids, eight bytes each");
        assert_eq!(&bytes[..8], &248045i64.to_le_bytes());
    }

    /// Three mRoPE axes per token, which is why a 17-token prompt carries 408
    /// bytes of positions rather than 136: the width comes from the shape.
    #[test]
    fn positions_stage_three_axes_per_token() {
        let tokens = [1u32, 2, 3];
        let pages = [];
        let s = sampling();
        let c = ctx(&tokens, &pages, &s);
        let (_, bytes) = stage(
            &input("prefill_positions", 10, indexing::PACKED_TOKEN),
            &buffer("prefill_positions", "int64", 98_304, &[4096, 3]),
            &graph(4),
            &c,
        )
        .unwrap();
        assert_eq!(bytes.len(), 3 * 3 * 8);
    }

    /// The admission grammar buffers are declared `ActiveRow` (index 5): one row
    /// per active lane, so the first lane's row starts at offset 0 whatever the
    /// request's slot. The sampling mask on prefills and decodes is `RequestRow`
    /// (index 3), which *is* shifted by the request's slot. Measured from the
    /// store qwen3.5-0.8b contract (`ember contract --json`): init/restore bind
    /// `admission_grammar_mask`/`_enabled` at ActiveRow, while
    /// prefill/decode/snapshot/resume bind `sampling_grammar_mask` at RequestRow.
    #[test]
    fn grammar_masks_stage_at_the_declared_indexing_and_off_by_default() {
        let tokens = [1u32];
        let pages = [0i32];
        let s = sampling();
        let g = graph(1);
        let admission_mask = &input("admission_grammar_mask", 29, indexing::ACTIVE_ROW);
        let admission_flag = &input("admission_grammar_enabled", 30, indexing::ACTIVE_ROW);
        // Four active lanes x two int32 words (a 64-token vocabulary).
        let mask_buf = &buffer("admission_grammar_mask", "int32", 32, &[4, 2]);
        let flag_buf = &buffer("admission_grammar_enabled", "int32", 16, &[4]);

        // Unconstrained: all ones, disabled - the pre-grammar bytes.
        let mut c = ctx(&tokens, &pages, &s);
        c.slot = 2; // an ActiveRow is not shifted by the request slot
        let (at, bytes) = stage(admission_mask, mask_buf, &g, &c).unwrap();
        assert_eq!(
            at, 0,
            "an ActiveRow stages lane 0 at offset 0, whatever the slot"
        );
        assert_eq!(
            bytes,
            [-1i32, -1]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>()
        );
        let (at, bytes) = stage(admission_flag, flag_buf, &g, &c).unwrap();
        assert_eq!(at, 0);
        assert_eq!(bytes, 0i32.to_le_bytes().to_vec());

        // Constrained: the request's own words, flag on.
        let words = [0xF00D_0001u32, 0x0000_0042];
        c.grammar = Some((&words, true));
        let (at, bytes) = stage(admission_mask, mask_buf, &g, &c).unwrap();
        assert_eq!(
            (at, bytes),
            (
                0,
                words
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<u8>>()
            )
        );
        let (at, bytes) = stage(admission_flag, flag_buf, &g, &c).unwrap();
        assert_eq!((at, bytes), (0, 1i32.to_le_bytes().to_vec()));

        // The sampling mask is a RequestRow: slot 2 starts at row 2.
        let sampling_mask = &input("sampling_grammar_mask", 29, indexing::REQUEST_ROW);
        let (at, bytes) = stage(sampling_mask, mask_buf, &g, &c).unwrap();
        assert_eq!(at, 2 * 2 * 4, "slot * row * word width");
        assert_eq!(
            bytes,
            words
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>()
        );

        // A mask of the wrong width is refused, not truncated: the constraint
        // would silently allow or forbid tokens it was never told about.
        let wrong = [0u32; 3];
        c.grammar = Some((&wrong, true));
        assert!(stage(admission_mask, mask_buf, &g, &c).is_none());
    }

    /// The mask and the enable flag are one decision: if either grammar input
    /// cannot be staged, neither is written. An enabled flag whose mask stayed at
    /// the previous launch's value applies a stale constraint, and a fresh mask
    /// behind a stale flag is silently ignored. Both are reported skipped.
    #[test]
    fn a_broken_grammar_pair_is_skipped_together() {
        let plan = plan_with(vec![
            buffer("admission_grammar_mask", "int32", 32, &[4, 2]),
            buffer("admission_grammar_enabled", "int32", 16, &[4]),
        ]);
        let g = GraphContract {
            pending_token: None,
            name: "init1".to_string(),
            kind: 1,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            inputs: vec![
                input("admission_grammar_mask", 29, indexing::ACTIVE_ROW),
                input("admission_grammar_enabled", 30, indexing::ACTIVE_ROW),
            ],
        };
        let tokens = [1u32];
        let pages = [0i32];
        let s = sampling();
        let mut c = ctx(&tokens, &pages, &s);

        // A wrong-width mask fails the pair: the flag must not land alone.
        let wrong = [0u32; 3];
        c.grammar = Some((&wrong, true));
        let planned = plan_graph(&g, &plan, &c, 0);
        assert!(
            planned.writes.iter().all(|w| !w.buffer.contains("grammar")),
            "no grammar write when the pair is broken: {:?}",
            planned
                .writes
                .iter()
                .map(|w| w.buffer.as_str())
                .collect::<Vec<_>>()
        );
        let mut skipped = planned.skipped.clone();
        skipped.sort();
        assert_eq!(
            skipped,
            vec!["admission_grammar_enabled", "admission_grammar_mask"],
            "both halves of the pair are reported"
        );
        assert!(planned.grammar_skipped, "classified by source, not by name");
        assert!(!planned.grammar_mask && !planned.grammar_flag);

        // The declared width stages both halves, in contract order.
        let words = [0xA5A5_0001u32, 0x0000_0002];
        c.grammar = Some((&words, true));
        let planned = plan_graph(&g, &plan, &c, 0);
        let names: Vec<&str> = planned.writes.iter().map(|w| w.buffer.as_str()).collect();
        assert_eq!(
            names,
            vec!["admission_grammar_mask", "admission_grammar_enabled"]
        );
        assert!(planned.skipped.is_empty());
        assert!(!planned.grammar_skipped);
        assert!(planned.grammar_mask && planned.grammar_flag);

        // A full-width row that allows nothing cannot sample; it is refused like
        // a wrong width rather than staged as an enabled constraint.
        let zero = [0u32; 2];
        c.grammar = Some((&zero, true));
        assert!(
            stage(
                &input("admission_grammar_mask", 29, indexing::ACTIVE_ROW),
                &buffer("admission_grammar_mask", "int32", 32, &[4, 2]),
                &g,
                &c
            )
            .is_none(),
            "an all-zero enabled mask is not a constraint"
        );
        let planned = plan_graph(&g, &plan, &c, 0);
        assert!(planned.grammar_skipped, "the zero row fails the pair");
        assert!(
            planned.writes.iter().all(|w| !w.buffer.contains("grammar")),
            "neither half lands for an all-zero mask"
        );
    }

    /// The admission block carries *this request's* six floats: two lanes that
    /// resolved different sampling stage different bytes at the same shared
    /// offset, which is what makes per-lane sampling work through each lane's
    /// own init launch.
    #[test]
    fn admission_parameters_carry_the_requests_own_sampling() {
        let tokens = [1u32];
        let pages = [0i32];
        let hot = Sampling {
            seed: 0,
            temperature: 0.9,
            top_p: 0.9,
            min_p: 0.02,
            repeat_penalty: 1.2,
            presence_penalty: 0.4,
            frequency_penalty: -0.4,
            top_k: 7,
        };
        let cold = Sampling {
            temperature: 0.1,
            ..hot
        };
        let g = graph(1);
        let admission = &input("admission_parameters", 23, indexing::SCALAR);
        let buf = &buffer("admission_parameters", "float32", 96, &[4, 6]);

        let (_, hot_bytes) = stage(admission, buf, &g, &ctx(&tokens, &pages, &hot)).unwrap();
        let (_, cold_bytes) = stage(admission, buf, &g, &ctx(&tokens, &pages, &cold)).unwrap();

        assert_eq!(hot_bytes.len(), 24, "six f32 values");
        assert_eq!(&hot_bytes[..4], &0.9f32.to_le_bytes());
        assert_eq!(&hot_bytes[4..8], &0.9f32.to_le_bytes());
        assert_eq!(&hot_bytes[8..12], &0.02f32.to_le_bytes());
        assert_eq!(&hot_bytes[12..16], &1.2f32.to_le_bytes());
        assert_eq!(&hot_bytes[16..20], &0.4f32.to_le_bytes());
        assert_eq!(&hot_bytes[20..], &(-0.4f32).to_le_bytes());
        assert_ne!(
            hot_bytes, cold_bytes,
            "a lane with a different temperature must stage different bytes"
        );
    }

    /// A client `temperature: 0` lane and a `0.5` lane each stage their own
    /// per-request row: the 0 lane applies the greedy triple after resolution,
    /// so its six floats and `admission_top_k` differ from the 0.5 lane's.
    #[test]
    fn a_zero_temperature_lane_and_a_half_lane_stage_different_bytes() {
        let defaults = crate::manifest::Sampling {
            temperature: 1.0,
            top_k: -1,
            top_p: 1.0,
            ranges: crate::manifest::SamplingRanges {
                temperature: Some(crate::manifest::SamplingRange {
                    min: 0.01,
                    max: 2.0,
                }),
                ..crate::manifest::SamplingRanges::default()
            },
            ..crate::manifest::Sampling::default()
        };
        let policy = crate::sampling::SamplingPolicy::package(defaults);
        let zero_request = crate::sampling::SamplingRequest {
            temperature: Some(0.0),
            ..crate::sampling::SamplingRequest::default()
        };
        let half_request = crate::sampling::SamplingRequest {
            temperature: Some(0.5),
            ..crate::sampling::SamplingRequest::default()
        };
        assert!(policy.zero_is_greedy(&zero_request));
        assert!(!policy.zero_is_greedy(&half_request));
        let mut zero_sampling = policy.resolve(&zero_request).unwrap().sampling;
        zero_sampling.make_greedy();
        let half_sampling = policy.resolve(&half_request).unwrap().sampling;

        let tokens = [1u32];
        let pages = [0i32];
        let g = graph(1);
        let admission = &input("admission_parameters", 23, indexing::SCALAR);
        let admission_buffer = &buffer("admission_parameters", "float32", 96, &[4, 6]);
        let top_k = &input("admission_top_k", 24, indexing::SCALAR);
        let top_k_buffer = &buffer("admission_top_k", "int32", 4, &[1]);

        let (_, zero_params) = stage(
            admission,
            admission_buffer,
            &g,
            &ctx(&tokens, &pages, &zero_sampling),
        )
        .unwrap();
        let (_, half_params) = stage(
            admission,
            admission_buffer,
            &g,
            &ctx(&tokens, &pages, &half_sampling),
        )
        .unwrap();
        assert_eq!(&zero_params[..4], &0.01f32.to_le_bytes());
        assert_eq!(&zero_params[4..8], &1.0f32.to_le_bytes());
        assert_eq!(&zero_params[8..12], &0.0f32.to_le_bytes());
        assert_ne!(
            zero_params, half_params,
            "the 0 lane and the 0.5 lane must stage different six-float rows"
        );

        let (_, zero_k) = stage(
            top_k,
            top_k_buffer,
            &g,
            &ctx(&tokens, &pages, &zero_sampling),
        )
        .unwrap();
        let (_, half_k) = stage(
            top_k,
            top_k_buffer,
            &g,
            &ctx(&tokens, &pages, &half_sampling),
        )
        .unwrap();
        assert_eq!(zero_k, 1i32.to_le_bytes());
        assert_eq!(half_k, (-1i32).to_le_bytes());
        assert_ne!(zero_k, half_k);
    }

    /// `SamplingSeed` (22) and `SamplingTopK` (24) are one value per active
    /// row in the official packer (`helios/src/model/packing.rs:670-671`,
    /// commit `18b16e17`). A batch must stage each lane's own seed and cutoff;
    /// one shared value gives every lane lane 0's stream.
    #[test]
    fn sampling_seed_and_top_k_are_staged_per_lane() {
        let tokens = [1u32];
        let pages = [0i32];
        let s = sampling();
        let base = ctx(&tokens, &pages, &s);
        let lanes = [
            Lane {
                slot: 0,
                generation: 1,
                consumed: 1,
                pending: 2,
                tokens: &tokens,
                pages: &pages,
                state_slot: 1,
                seed: 11,
                top_k: -1,
                sample: true,
                eos_count: 1,
            },
            Lane {
                slot: 1,
                generation: 1,
                consumed: 1,
                pending: 3,
                tokens: &tokens,
                pages: &pages,
                state_slot: 2,
                seed: 22,
                top_k: 5,
                sample: true,
                eos_count: 1,
            },
        ];
        let batched = StageCtx {
            lanes: &lanes,
            ..base
        };
        let g = graph(5);

        let seed_input = input("sampling_seed", 22, indexing::ACTIVE_ROW);
        let seed_buf = buffer("sampling_seed", "int64", 16, &[2]);
        let (_, seed_bytes) = stage(&seed_input, &seed_buf, &g, &batched).expect("seed stages");
        assert_eq!(seed_bytes, i64s(&[11, 22]));

        let top_k_input = input("sampling_top_k", 24, indexing::ACTIVE_ROW);
        let top_k_buf = buffer("sampling_top_k", "int32", 8, &[2]);
        let (_, top_k_bytes) = stage(&top_k_input, &top_k_buf, &g, &batched).expect("top_k stages");
        assert_eq!(top_k_bytes, i32s(&[-1, 5]));
    }

    /// The contract path writes the same signed `int32` admission field. The
    /// package sentinel is `-1`, not `i32::MAX`: the sampler keeps the whole
    /// vocabulary for `k <= 0` (`ignition/components/sampling.py:280`), and the
    /// package admission accepts `-1..=V` (`sampling.py:600`).
    #[test]
    fn admission_top_k_contract_write_stages_the_keep_all_sentinel() {
        let tokens = [1u32];
        let pages = [0i32];
        let mut s = sampling();
        s.top_k = -1;
        let c = ctx(&tokens, &pages, &s);
        let g = graph(1);
        let admission = &input("admission_top_k", 24, indexing::SCALAR);
        let buf = &buffer("admission_top_k", "int32", 4, &[1]);

        let (_, bytes) = stage(admission, buf, &g, &c).expect("admission_top_k stages");
        assert_eq!(bytes, (-1i32).to_le_bytes());
    }

    /// A submission row is one entry per live request, and — unlike a request row —
    /// it is not indexed by the slot.
    #[test]
    fn submission_rows_do_not_move_with_the_slot() {
        let tokens = [1u32];
        let pages = [];
        let s = sampling();
        let mut c = ctx(&tokens, &pages, &s);
        c.slot = 3;
        let b = buffer("row_slot_ids", "int32", 64, &[16]);
        let (at, bytes) = stage(
            &input("row_slot_ids", 2, indexing::SUBMISSION_ROW),
            &b,
            &graph(5),
            &c,
        )
        .unwrap();
        assert_eq!(at, 0, "a submission row starts at zero, not at the slot");
        assert_eq!(bytes.len(), 64, "sixteen request slots, four bytes each");
        assert_eq!(&bytes[..4], &3i32.to_le_bytes());
    }

    /// A request row *is* indexed by the slot: the page table belongs to the
    /// request's own pool row, and a table staged at offset 0 describes slot 0.
    #[test]
    fn request_rows_move_with_the_slot() {
        let tokens = [1u32];
        let pages = [0i32, 1];
        let s = sampling();
        let mut c = ctx(&tokens, &pages, &s);
        c.slot = 2;
        let b = buffer("page_tables", "int32", 262_144, &[16, 4096]);
        let (at, bytes) = stage(
            &input("page_tables", 14, indexing::REQUEST_ROW),
            &b,
            &graph(4),
            &c,
        )
        .unwrap();
        assert_eq!(at, 2 * 4096 * 4, "slot 2 of a 4096-wide table");
        assert_eq!(bytes.len(), 2 * 4, "two pages, four bytes each");
        assert_eq!(&bytes[..4], &0i32.to_le_bytes());
    }

    /// The slot-major pair is one row per slot: a 496,640-byte mask row is 31,040
    /// bytes, and the histogram is one vocabulary row of counts.
    #[test]
    fn slot_major_buffers_stage_one_row() {
        let tokens = [1u32, 1, 2];
        let pages = [];
        let s = sampling();
        let c = ctx(&tokens, &pages, &s);
        let (_, mask) = stage(
            &input("sampling_grammar_mask", 29, indexing::REQUEST_ROW),
            &buffer("sampling_grammar_mask", "int32", 496_640, &[16, 7760]),
            &graph(4),
            &c,
        )
        .unwrap();
        assert_eq!(mask.len(), 31_040);
        assert!(mask.iter().all(|b| *b == 0xff), "no mask is all ones");
        let (_, hist) = stage(
            &input("admission_histogram", 28, indexing::ACTIVE_ROW),
            &buffer("admission_histogram", "int32", 15_892_480, &[16, 248_320]),
            &graph(1),
            &c,
        )
        .unwrap();
        assert_eq!(hist.len(), 993_280);
        assert_eq!(&hist[4..8], &2i32.to_le_bytes(), "token 1 appears twice");
    }

    /// The padding a binding declares is what unused entries hold, and it is the
    /// package's own number, not a convention.
    #[test]
    fn the_declared_padding_fills_unused_entries() {
        let tokens = [1u32];
        let pages = [];
        let s = sampling();
        let c = ctx(&tokens, &pages, &s);
        let mut i = input("row_slot_ids", 2, indexing::SUBMISSION_ROW);
        i.padding = -1;
        let (_, bytes) = stage(
            &i,
            &buffer("row_slot_ids", "int32", 64, &[16]),
            &graph(5),
            &c,
        )
        .unwrap();
        assert_eq!(bytes.len(), 64);
        assert_eq!(&bytes[4..8], &(-1i32).to_le_bytes());
    }

    /// `value_offset` shifts the request's own row, never the padding rows.
    ///
    /// The official packer writes `binding.padding` into unused submission
    /// rows and adds `value_offset` only to the request's own row. Ember used
    /// to add the offset to every row, so `state_operation`'s zero padding
    /// became 1 and `state_source_slots`' -1 padding became the live state row.
    #[test]
    fn a_submission_rows_value_offset_does_not_shift_its_padding() {
        let tokens = [1u32];
        let pages = [];
        let s = sampling();
        let mut c = ctx(&tokens, &pages, &s);
        c.slot = 1;
        c.state_slot = 2;

        let mut operation = input("state_operation", 1, indexing::SUBMISSION_ROW);
        operation.value_offset = 1;
        let (_, bytes) = stage(
            &operation,
            &buffer("state_operation", "int32", 128, &[32, 1]),
            &graph(1),
            &c,
        )
        .unwrap();
        let words: Vec<i32> = bytes
            .chunks_exact(4)
            .map(|w| i32::from_le_bytes(w.try_into().unwrap()))
            .collect();
        assert_eq!(words[0], 1, "the request's own operation");
        assert!(
            words[1..].iter().all(|&word| word == 0),
            "padding operations must stay 0: {words:?}"
        );

        let mut source = input("state_source_slots", 1, indexing::SUBMISSION_ROW);
        source.value_offset = -1;
        source.padding = -1;
        let (_, bytes) = stage(
            &source,
            &buffer("state_source_slots", "int64", 256, &[32, 1]),
            &graph(1),
            &c,
        )
        .unwrap();
        let words: Vec<i64> = bytes
            .chunks_exact(8)
            .map(|w| i64::from_le_bytes(w.try_into().unwrap()))
            .collect();
        assert_eq!(
            words[0], -1,
            "a CONSTANT source stages its value_offset, not the live row"
        );
        assert!(
            words[1..].iter().all(|&word| word == -1),
            "padding sources must stay -1: {words:?}"
        );
    }

    /// The served DSV41 `init` contract, field for field: the six-word command
    /// block the maintenance kernel reads (decoded from the package's signed
    /// contract; see the census. `state_source_slots` is CONSTANT with
    /// `value_offset = -1` and `padding = -1`; `state_destination_slots`,
    /// `state_request_slots` and `state_expected_consumed` are per-lane sources
    /// with `-1` padding; `state_operation` is CONSTANT with
    /// `value_offset = 1`; `state_num_ops` is a LIVE_ROWS scalar.
    ///
    /// The official packer pads the submission array with `binding.padding`
    /// and writes `0 + value_offset` into each live row
    /// (`helios/src/model/packing.rs:435-436,458-463,770-783`), so the reset
    /// row carries `source = -1`, `destination = the live row`,
    /// `request_slot = the lane's slot`, `operation = 1`,
    /// `expected_consumed = 0` and `num_ops = 1` - the whole set the
    /// maintenance kernel validates (`ignition/components/maintenance.py:26-43`).
    /// No post-staging override writes these words.
    #[test]
    fn an_init_stages_the_contracts_six_word_command() {
        let tokens = [1u32];
        let pages = [];
        let s = sampling();
        let mut c = ctx(&tokens, &pages, &s);
        c.slot = 1;
        c.state_slot = 2;
        // A fresh init has consumed nothing; the contract's CONSUMED_TOKENS
        // source stages this value.
        c.consumed = 0;

        let mut source = input("state_source_slots", 1, indexing::SUBMISSION_ROW);
        source.value_offset = -1;
        source.padding = -1;
        let mut operation = input("state_operation", 1, indexing::SUBMISSION_ROW);
        operation.value_offset = 1;
        let mut destination = input("state_destination_slots", 16, indexing::SUBMISSION_ROW);
        destination.padding = -1;
        let mut request = input("state_request_slots", 2, indexing::SUBMISSION_ROW);
        request.padding = -1;
        let mut expected = input("state_expected_consumed", 19, indexing::SUBMISSION_ROW);
        expected.padding = -1;
        let num_ops = input("state_num_ops", 4, indexing::SCALAR);

        let plan = plan_with(vec![
            buffer("state_source_slots", "int64", 256, &[32, 1]),
            buffer("state_operation", "int32", 128, &[32, 1]),
            buffer("state_destination_slots", "int64", 256, &[32, 1]),
            buffer("state_request_slots", "int64", 256, &[32, 1]),
            buffer("state_expected_consumed", "int64", 256, &[32, 1]),
            buffer("state_num_ops", "int32", 4, &[1]),
        ]);
        let mut contract = graph(1);
        contract.inputs = vec![source, operation, destination, request, expected, num_ops];
        let planned = plan_graph(&contract, &plan, &c, 0);

        let sources = staged_i64s(&planned, "state_source_slots");
        assert_eq!(sources[0], -1, "the reset source is the contract constant");
        assert!(
            sources[1..].iter().all(|&word| word == -1),
            "the unused submission rows keep the declared -1 padding: {sources:?}"
        );
        let operations = staged_i32s(&planned, "state_operation");
        assert_eq!(operations[0], 1, "the reset operation");
        assert!(
            operations[1..].iter().all(|&word| word == 0),
            "unused operation rows keep the declared 0 padding: {operations:?}"
        );
        let destinations = staged_i64s(&planned, "state_destination_slots");
        assert_eq!(destinations[0], 2, "the destination is the live row");
        assert!(
            destinations[1..].iter().all(|&word| word == -1),
            "unused destination rows keep the declared -1 padding: {destinations:?}"
        );
        let requests = staged_i64s(&planned, "state_request_slots");
        assert_eq!(requests[0], 1, "the lane's request slot");
        assert!(
            requests[1..].iter().all(|&word| word == -1),
            "unused request rows keep the declared -1 padding: {requests:?}"
        );
        let consumed = staged_i64s(&planned, "state_expected_consumed");
        assert_eq!(consumed[0], 0, "init expects nothing consumed");
        assert!(
            consumed[1..].iter().all(|&word| word == -1),
            "unused expected rows keep the declared -1 padding: {consumed:?}"
        );
        assert_eq!(
            staged_i32s(&planned, "state_num_ops"),
            vec![1],
            "one lane in the submission"
        );
    }

    /// A recipe that names the live row as the init source (the qwen38 recipe
    /// does) still stages the row: the fix is to stop overriding the contract,
    /// not to force one convention for every package.
    #[test]
    fn a_recipe_declared_live_row_source_still_stages_the_row() {
        let tokens = [1u32];
        let pages = [];
        let s = sampling();
        let mut c = ctx(&tokens, &pages, &s);
        c.slot = 1;
        c.state_slot = 2;
        let mut source = input("state_source_slots", 16, indexing::SUBMISSION_ROW);
        source.padding = -1;
        let plan = plan_with(vec![buffer("state_source_slots", "int64", 256, &[32, 1])]);
        let mut contract = graph(1);
        contract.inputs = vec![source];
        let planned = plan_graph(&contract, &plan, &c, 0);
        let words = staged_i64s(&planned, "state_source_slots");
        assert_eq!(words[0], 2, "LIVE_STATE_ROW stages the request's row");
        assert!(words[1..].iter().all(|&word| word == -1), "{words:?}");
    }

    /// A restore and a snapshot read the same buffer names through different
    /// sources: the destination is a snapshot slot, the source a live one.
    #[test]
    fn state_commands_name_their_own_slots() {
        let tokens = [1u32];
        let pages = [];
        let s = sampling();
        let c = ctx(&tokens, &pages, &s);
        let b = buffer("state_source_slots", "int64", 128, &[1, 16]);
        let (_, src) = stage(
            &input("state_source_slots", 16, indexing::SUBMISSION_ROW),
            &b,
            &graph(3),
            &c,
        )
        .unwrap();
        assert_eq!(&src[..8], &1i64.to_le_bytes());
        let b = buffer("state_destination_slots", "int64", 128, &[1, 16]);
        let (_, dst) = stage(
            &input("state_destination_slots", 18, indexing::SUBMISSION_ROW),
            &b,
            &graph(3),
            &c,
        )
        .unwrap();
        assert_eq!(&dst[..8], &2i64.to_le_bytes());
    }

    /// A source with no value this build can derive is reported, not guessed - but the
    /// speculative copy sources *are* derivable: a request with no drafts says "no
    /// proposals" the way the publisher's own first speculative step does (-1 ids,
    /// count 0, expected consumed -1, generation 0, an all-ones mask).
    #[test]
    fn undeclared_values_are_skipped_not_invented() {
        let tokens = [1u32];
        let pages = [];
        let s = sampling();
        let c = ctx(&tokens, &pages, &s);
        let g = graph(4);
        assert!(stage(
            &input("vision_pixel_values", 37, indexing::SCALAR),
            &buffer("vision_pixel_values", "float32", 1 << 20, &[262_144]),
            &g,
            &c
        )
        .is_none());
        let (_, copy) = stage(
            &input("copy_token_ids", 31, indexing::PACKED_TOKEN),
            &buffer("copy_token_ids", "int64", 64, &[8]),
            &g,
            &c,
        )
        .expect("the copy sources say \"no proposals\" rather than nothing");
        // One row per packed token, and every id -1: the graph is told there is
        // nothing to verify rather than being left to read the previous launch.
        assert_eq!(copy.len(), 8, "one int64 proposal id");
        assert!(copy.iter().all(|&b| b == 0xff), "no proposals: {copy:?}");
        assert!(stage(
            &input("mystery", 0, indexing::SCALAR),
            &buffer("mystery", "int64", 64, &[8]),
            &g,
            &c
        )
        .is_none());
    }

    #[test]
    fn the_eos_list_is_padded_to_its_row() {
        let tokens = [1u32];
        let pages = [];
        let s = sampling();
        let c = ctx(&tokens, &pages, &s);
        let (_, bytes) = stage(
            &input("admission_eos_token_ids", 26, indexing::ACTIVE_ROW),
            &buffer("admission_eos_token_ids", "int64", 1024, &[16, 8]),
            &graph(1),
            &c,
        )
        .unwrap();
        assert_eq!(bytes.len(), 64);
        assert_eq!(&bytes[..8], &248046i64.to_le_bytes());
        assert_eq!(&bytes[8..16], &(-1i64).to_le_bytes());
    }

    /// Staging writes never name a buffer the contract does not declare.
    ///
    /// This is the invariant that keeps a *model output* out of the staging set: a
    /// buffer no graph binds (the legacy `request_pending_token` is one) is written
    /// by the runtime, and staging it by name would overwrite the model's own
    /// publication with whatever the request happened to hold.
    #[test]
    fn only_declared_inputs_are_staged() {
        let plan = LoadPlan {
            reservations: Vec::new(),
            allocations: vec![crate::plan::Allocation {
                name: "device-5".to_string(),
                va: 0x1000_0000,
                size: 1 << 20,
                declared: 1 << 20,
                storage: String::new(),
                extents: 0,
                stored: 0,
                arena: 0,
                memory: crate::manifest::Memory::Device,
            }],
            model_bytes: 0,
            stored_bytes: 0,
            modules: 0,
            kernels: 0,
            graphs: 0,
            concurrency: 16,
            state_pool_bytes: 0,
            scheduler_buffers: 0,
            buffers: vec![
                buffer("token_ids", "int64", 4096, &[512]),
                buffer("live_rows", "int32", 4, &[1]),
                buffer("submission_sequence", "int64", 8, &[1]),
            ],
            violations: Vec::new(),
            notes: Vec::new(),
        };
        let g = GraphContract {
            pending_token: None,
            name: "prefill".to_string(),
            kind: 4,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            inputs: vec![
                input("token_ids", 7, indexing::PACKED_TOKEN),
                input("live_rows", 4, indexing::SCALAR),
            ],
        };
        let tokens = [11u32, 12, 13];
        let pages = [];
        let s = Sampling::default();
        let c = ctx(&tokens, &pages, &s);
        let planned = plan_graph(&g, &plan, &c, 0);
        let names: Vec<&str> = planned.writes.iter().map(|w| w.buffer.as_str()).collect();
        assert_eq!(
            names,
            vec!["token_ids", "live_rows", "submission_sequence"],
            "the contract's inputs in order, then the runtime's counter"
        );
        assert!(
            !names.contains(&"request_pending_token"),
            "a buffer no graph binds is an output, not an input"
        );
    }

    /// The packager's row bug, pinned from this side. `request_state_rows` is eight
    /// int64 per lane: column 0 is the lane's own state row and 1..7 are its
    /// speculative rows. A binding that fills it as one int64 per lane gives lane 1
    /// lane 0's column 1 - the null row - and the symptom is a resumed lane that
    /// answers from another lane's continuation (their token-0 restore). Eight int64
    /// per row is the only shape that passes.
    #[test]
    fn request_state_rows_is_a_block_of_eight_per_lane() {
        let plan = LoadPlan {
            reservations: Vec::new(),
            allocations: vec![crate::plan::Allocation {
                name: "device-5".to_string(),
                va: 0x1000_0000,
                size: 1 << 20,
                declared: 1 << 20,
                storage: String::new(),
                extents: 0,
                stored: 0,
                arena: 0,
                memory: crate::manifest::Memory::Device,
            }],
            model_bytes: 0,
            stored_bytes: 0,
            modules: 0,
            kernels: 0,
            graphs: 0,
            concurrency: 8,
            state_pool_bytes: 0,
            scheduler_buffers: 0,
            buffers: vec![buffer("request_state_rows", "int64", 512, &[8, 8])],
            violations: Vec::new(),
            notes: Vec::new(),
        };
        let g = GraphContract {
            pending_token: None,
            name: "prefill".to_string(),
            kind: 4,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            inputs: vec![input("request_state_rows", 15, indexing::REQUEST_ROW)],
        };
        let tokens = [11u32, 12, 13];
        let pages = [];
        let s = Sampling::default();
        let c = ctx(&tokens, &pages, &s);
        let planned = plan_graph(&g, &plan, &c, 0);
        let w = planned
            .writes
            .iter()
            .find(|w| w.buffer == "request_state_rows")
            .expect("the declared input is staged");
        assert_eq!(w.len, 64, "eight int64 for one lane's row, not one");
        let row: Vec<i64> = w
            .data
            .as_ref()
            .expect("a staging write carries its bytes")
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| i64::from_le_bytes(*c))
            .collect();
        assert_eq!(
            row,
            vec![1, 0, 0, 0, 0, 0, 0, 0],
            "column 0 is the lane's row"
        );
    }

    /// Two lanes in one prefill launch: each row carries its own slot, generation,
    /// consumption and query length, the packed token run is both lanes' tokens back
    /// to back, and `live_rows` says how many lanes the maintenance kernel must walk.
    /// This is the staging half of batching - the ladder and admission half is not
    /// claimed by this test.
    #[test]
    fn a_batched_decode_stages_each_lanes_token_pages_and_flags() {
        // The store qwen3.5-4b decode1 contract, input for input: eleven bindings, of
        // which five carry something per lane. A batch that stages lane 0's value into
        // every row decodes lane 0 four times and prints its token on all four answers.
        let plan = LoadPlan {
            reservations: Vec::new(),
            allocations: vec![crate::plan::Allocation {
                name: "device-5".to_string(),
                va: 0x1000_0000,
                size: 1 << 22,
                declared: 1 << 22,
                storage: String::new(),
                extents: 0,
                stored: 0,
                arena: 0,
                memory: crate::manifest::Memory::Device,
            }],
            model_bytes: 0,
            stored_bytes: 0,
            modules: 0,
            kernels: 0,
            graphs: 0,
            concurrency: 4,
            state_pool_bytes: 0,
            scheduler_buffers: 0,
            buffers: vec![
                buffer("request_state_rows", "int64", 4 * 8 * 8, &[4, 8]),
                buffer("state_row", "int64", 4 * 8, &[4]),
                buffer("row_slot_ids", "int32", 4 * 4, &[4]),
                buffer("row_generations", "int64", 4 * 8, &[4]),
                buffer("live_rows", "int32", 4, &[1]),
                buffer("query_lengths", "int64", 4 * 8, &[4]),
                buffer("page_tables", "int32", 4 * 16 * 4, &[4, 16]),
                buffer("sample_enabled", "int32", 4 * 4, &[4]),
                buffer("consumed_tokens", "int64", 4 * 8, &[4]),
                buffer("pending_token_ids", "int64", 4 * 8, &[4]),
            ],
            violations: Vec::new(),
            notes: Vec::new(),
        };
        let g = GraphContract {
            pending_token: None,
            name: "decode1".to_string(),
            kind: 5,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            inputs: vec![
                input("request_state_rows", 15, indexing::REQUEST_ROW),
                input("state_row", 16, indexing::SUBMISSION_ROW),
                input("row_slot_ids", 2, indexing::SUBMISSION_ROW),
                input("row_generations", 3, indexing::SUBMISSION_ROW),
                input("live_rows", 4, indexing::SCALAR),
                input("query_lengths", 5, indexing::SUBMISSION_ROW),
                input("page_tables", 14, indexing::REQUEST_ROW),
                input("sample_enabled", 6, indexing::SUBMISSION_ROW),
                input("consumed_tokens", 19, indexing::SUBMISSION_ROW),
                input("pending_token_ids", 9, indexing::PACKED_TOKEN),
            ],
        };
        let a = [700u32];
        let b = [901u32];
        let pa = [0i32, 1, 2];
        let pb = [4i32, 5];
        let lanes = [
            Lane {
                slot: 0,
                generation: 3,
                consumed: 40,
                pending: 700,
                tokens: &a,
                pages: &pa,
                state_slot: 1,
                seed: 0,
                top_k: 20,
                sample: true,
                eos_count: 1,
            },
            Lane {
                slot: 1,
                generation: 7,
                consumed: 12,
                pending: 901,
                tokens: &b,
                pages: &pb,
                state_slot: 5,
                seed: 0,
                top_k: 20,
                sample: true,
                eos_count: 1,
            },
        ];
        let empty: [u32; 0] = [];
        let pages: [i32; 0] = [];
        let s = Sampling::default();
        let mut c = ctx(&empty, &pages, &s);
        c.lanes = &lanes;
        c.sample = true;
        let planned = plan_graph(&g, &plan, &c, 0);
        let i64s_of = |name: &str| -> Vec<i64> { staged_i64s(&planned, name) };
        let i32s_of = |name: &str| -> Vec<i32> { staged_i32s(&planned, name) };
        assert_eq!(
            i64s_of("pending_token_ids"),
            vec![700, 901],
            "one token per lane"
        );
        assert_eq!(
            i64s_of("consumed_tokens"),
            vec![40, 12],
            "each lane's own position"
        );
        assert_eq!(
            i64s_of("state_row"),
            vec![1, 5],
            "each lane's own state row"
        );
        assert_eq!(i32s_of("row_slot_ids"), vec![0, 1], "each lane's own slot");
        assert_eq!(
            i64s_of("row_generations"),
            vec![3, 7],
            "each lane's own epoch"
        );
        assert_eq!(i32s_of("live_rows"), vec![2], "the batch is two rows");
        assert_eq!(i64s_of("query_lengths"), vec![1, 1], "one token each");
        assert_eq!(i32s_of("sample_enabled"), vec![1, 1], "both lanes sample");
        assert_eq!(
            i64s_of("request_state_rows")[..16],
            [1, 0, 0, 0, 0, 0, 0, 0, 5, 0, 0, 0, 0, 0, 0, 0],
            "lane 0 owns state row 1, lane 1 owns row 5"
        );
        // Page tables are int32 rows of 16 here; lane 0 owns row 0 and lane 1 row 1.
        let tables = i32s_of("page_tables");
        assert_eq!(&tables[..3], &[0, 1, 2], "lane 0's pages in its own row");
        assert_eq!(&tables[16..18], &[4, 5], "lane 1's pages in row 1");
    }

    /// A sub-wave whose live slots have holes must stage each RequestRow block
    /// at its own physical slot. The official packer's destination is
    /// `slot * width` (`helios/src/model/packing.rs:446`); staging lane 1 of a
    /// two-lane sub-wave at position 1 writes slot 3's pages into slot 1's row.
    /// Slot 1 then decodes slot 3's KV while its own completion row, generation
    /// and sequence still agree — the whole-answer cross-assignment the C32
    /// GSM8K wave showed. On the pre-fix tree this test stages rows 0 and 1 and
    /// leaves rows 1/3 holding the wrong lanes.
    #[test]
    fn a_request_row_is_staged_at_the_lane_s_physical_slot() {
        let plan = LoadPlan {
            reservations: Vec::new(),
            allocations: vec![crate::plan::Allocation {
                name: "device-5".to_string(),
                va: 0x1000_0000,
                size: 1 << 20,
                declared: 1 << 20,
                storage: String::new(),
                extents: 0,
                stored: 0,
                arena: 0,
                memory: crate::manifest::Memory::Device,
            }],
            model_bytes: 0,
            stored_bytes: 0,
            modules: 0,
            kernels: 0,
            graphs: 0,
            concurrency: 4,
            state_pool_bytes: 0,
            scheduler_buffers: 0,
            buffers: vec![
                buffer("request_state_rows", "int64", 4 * 8 * 8, &[4, 8]),
                buffer("page_tables", "int32", 4 * 16 * 4, &[4, 16]),
                buffer("row_slot_ids", "int32", 4 * 4, &[4]),
                buffer("row_generations", "int64", 4 * 8, &[4]),
                buffer("live_rows", "int32", 4, &[1]),
            ],
            violations: Vec::new(),
            notes: Vec::new(),
        };
        let g = GraphContract {
            pending_token: None,
            name: "decode4".to_string(),
            kind: 5,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            inputs: vec![
                input("request_state_rows", 15, indexing::REQUEST_ROW),
                input("page_tables", 14, indexing::REQUEST_ROW),
                input("row_slot_ids", 2, indexing::SUBMISSION_ROW),
                input("row_generations", 3, indexing::SUBMISSION_ROW),
                input("live_rows", 4, indexing::SCALAR),
            ],
        };
        let a = [1u32];
        let b = [2u32];
        let pa = [4i32, 5];
        let pb = [8i32, 9];
        let lanes = [
            Lane {
                slot: 1,
                generation: 11,
                consumed: 2,
                pending: 1,
                tokens: &a,
                pages: &pa,
                state_slot: 5,
                seed: 0,
                top_k: 20,
                sample: true,
                eos_count: 1,
            },
            Lane {
                slot: 3,
                generation: 13,
                consumed: 2,
                pending: 2,
                tokens: &b,
                pages: &pb,
                state_slot: 9,
                seed: 0,
                top_k: 20,
                sample: true,
                eos_count: 1,
            },
        ];
        let empty: [u32; 0] = [];
        let empty_pages: [i32; 0] = [];
        let s = Sampling::default();
        let mut c = ctx(&empty, &empty_pages, &s);
        c.lanes = &lanes;
        c.sample = true;
        let planned = plan_graph(&g, &plan, &c, 0);
        assert!(
            planned.skipped.is_empty(),
            "the physical-slot staging stages every input: {:?}",
            planned.skipped
        );

        let tables: Vec<i32> = staged_bytes_of(&planned, "page_tables", 4 * 16 * 4)
            .as_chunks::<4>()
            .0
            .iter()
            .map(|bytes| i32::from_le_bytes(*bytes))
            .collect();
        assert_eq!(
            &tables[..16],
            &[0; 16],
            "slot 0 is not live and must keep its own row"
        );
        assert_eq!(&tables[16..18], &[4, 5], "slot 1's pages at row 1");
        assert_eq!(&tables[32..48], &[0; 16], "slot 2 is a hole");
        assert_eq!(&tables[48..50], &[8, 9], "slot 3's pages at row 3");

        let states: Vec<i64> = staged_bytes_of(&planned, "request_state_rows", 4 * 8 * 8)
            .as_chunks::<8>()
            .0
            .iter()
            .map(|bytes| i64::from_le_bytes(*bytes))
            .collect();
        assert_eq!(&states[..8], &[0; 8], "slot 0's state block is untouched");
        assert_eq!(states[8], 5, "slot 1 owns state row 5");
        assert_eq!(&states[16..24], &[0; 8], "slot 2's state block is a hole");
        assert_eq!(states[24], 9, "slot 3 owns state row 9");

        // The submission rows stay compact: `row_slot_ids` is how the runtime
        // maps position 0..N-1 to the physical slots above.
        assert_eq!(staged_i32s(&planned, "row_slot_ids"), vec![1, 3]);
        assert_eq!(staged_i64s(&planned, "row_generations"), vec![11, 13]);
        assert_eq!(staged_i32s(&planned, "live_rows"), vec![2]);

        let offsets: Vec<u64> = planned
            .writes
            .iter()
            .filter(|write| write.buffer == "page_tables")
            .map(|write| write.offset)
            .collect();
        assert_eq!(
            offsets,
            vec![16 * 4, 3 * 16 * 4],
            "one write per lane at slot * row"
        );
    }

    #[test]
    fn a_batched_speculative_launch_stages_every_input_per_lane() {
        // The measured gb202 operation's fifteen inputs, with three lanes of
        // different reserved lengths. The single-request `row_values` fallback
        // wrote only row 0 for grammar/copy sources; a wave that does that
        // hands lanes 1..N another request's drafts or a stale grammar mask.
        let plan = LoadPlan {
            reservations: Vec::new(),
            allocations: vec![crate::plan::Allocation {
                name: "device-5".to_string(),
                va: 0x1000_0000,
                size: 1 << 22,
                declared: 1 << 22,
                storage: String::new(),
                extents: 0,
                stored: 0,
                arena: 0,
                memory: crate::manifest::Memory::Device,
            }],
            model_bytes: 0,
            stored_bytes: 0,
            modules: 0,
            kernels: 0,
            graphs: 0,
            concurrency: 4,
            state_pool_bytes: 0,
            scheduler_buffers: 0,
            buffers: vec![
                buffer("request_state_rows", "int64", 4 * 8 * 8, &[4, 8]),
                buffer("row_slot_ids", "int32", 4 * 4, &[4]),
                buffer("row_generations", "int64", 4 * 8, &[4]),
                buffer("live_rows", "int32", 4, &[1]),
                buffer("query_lengths", "int64", 4 * 8, &[4]),
                buffer("page_tables", "int32", 4 * 16 * 4, &[4, 16]),
                buffer("draft_page_tables", "int32", 4 * 16 * 4, &[4, 16]),
                buffer("sample_enabled", "int32", 4 * 4, &[4]),
                buffer("sampling_grammar_mask", "int64", 4 * 8 * 8, &[4, 8]),
                buffer("copy_token_ids", "int64", 4 * 8 * 8, &[4, 8]),
                buffer("copy_token_count", "int64", 4 * 8, &[4]),
                buffer("copy_expected_consumed", "int64", 4 * 8 * 8, &[4, 8]),
                buffer("copy_generation", "int64", 4 * 8, &[4]),
                buffer("copy_grammar_mask", "int64", 4 * 8 * 8, &[4, 8]),
                buffer("copy_grammar_mask_count", "int64", 4 * 8, &[4]),
            ],
            violations: Vec::new(),
            notes: Vec::new(),
        };
        let g = GraphContract {
            pending_token: None,
            name: "speculative4x4".to_string(),
            kind: 8,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            inputs: vec![
                input("request_state_rows", 15, indexing::REQUEST_ROW),
                input("row_slot_ids", 2, indexing::SUBMISSION_ROW),
                input("row_generations", 3, indexing::SUBMISSION_ROW),
                input("live_rows", 4, indexing::SCALAR),
                input("query_lengths", 5, indexing::SUBMISSION_ROW),
                input("page_tables", 14, indexing::REQUEST_ROW),
                input("sample_enabled", 6, indexing::SUBMISSION_ROW),
                input("sampling_grammar_mask", 29, indexing::REQUEST_ROW),
                input("draft_page_tables", 14, indexing::REQUEST_ROW),
                input("copy_token_ids", 31, indexing::REQUEST_ROW),
                input("copy_token_count", 32, indexing::REQUEST_ROW),
                input("copy_expected_consumed", 33, indexing::REQUEST_ROW),
                input("copy_generation", 34, indexing::REQUEST_ROW),
                input("copy_grammar_mask", 35, indexing::REQUEST_ROW),
                input("copy_grammar_mask_count", 36, indexing::REQUEST_ROW),
            ],
        };
        let cache = crate::contract::CacheContract {
            page_tokens: 128,
            page_tables: vec![
                crate::contract::PageTableView {
                    buffer: "page_tables".to_string(),
                    page_offset: 0,
                },
                crate::contract::PageTableView {
                    buffer: "draft_page_tables".to_string(),
                    page_offset: 1,
                },
            ],
            regions: 2,
        };
        let len_a = [0u32; 3];
        let len_b = [0u32; 1];
        let len_c = [0u32; 2];
        let pa = [0i32, 1, 2];
        let pb = [4i32];
        let pc = [8i32, 9];
        let lanes = [
            Lane {
                slot: 0,
                generation: 3,
                consumed: 40,
                pending: 700,
                tokens: &len_a,
                pages: &pa,
                state_slot: 1,
                seed: 0,
                top_k: 20,
                sample: true,
                eos_count: 1,
            },
            Lane {
                slot: 1,
                generation: 7,
                consumed: 12,
                pending: 901,
                tokens: &len_b,
                pages: &pb,
                state_slot: 5,
                seed: 0,
                top_k: 20,
                sample: true,
                eos_count: 1,
            },
            Lane {
                slot: 2,
                generation: 8,
                consumed: 20,
                pending: 555,
                tokens: &len_c,
                pages: &pc,
                state_slot: 9,
                seed: 0,
                top_k: 20,
                sample: true,
                eos_count: 1,
            },
        ];
        let empty: [u32; 0] = [];
        let empty_pages: [i32; 0] = [];
        let s = sampling();
        let mut c = ctx(&empty, &empty_pages, &s);
        c.lanes = &lanes;
        c.cache = Some(&cache);
        c.sample = true;
        let planned = plan_graph(&g, &plan, &c, 0);
        assert!(
            planned.skipped.is_empty(),
            "every speculative input is staged: {:?}",
            planned.skipped
        );
        let i64s_of = |name: &str| -> Vec<i64> { staged_i64s(&planned, name) };
        let i32s_of = |name: &str| -> Vec<i32> { staged_i32s(&planned, name) };
        assert_eq!(i64s_of("query_lengths"), vec![3, 1, 2]);
        assert_eq!(i32s_of("row_slot_ids"), vec![0, 1, 2]);
        assert_eq!(i64s_of("row_generations"), vec![3, 7, 8]);
        assert_eq!(i32s_of("live_rows"), vec![3]);
        assert_eq!(i32s_of("sample_enabled"), vec![1, 1, 1]);
        // The single-request fallback wrote only row 0; a three-lane wave must
        // stage three rows of every RequestRow source.
        assert_eq!(
            i64s_of("copy_token_ids").len(),
            8 * 3,
            "copy ids stage one row per lane"
        );
        assert_eq!(i64s_of("copy_expected_consumed").len(), 8 * 3);
        assert_eq!(i64s_of("copy_grammar_mask").len(), 8 * 3);
        assert_eq!(i64s_of("sampling_grammar_mask").len(), 8 * 3);
        assert_eq!(i64s_of("copy_token_count").len(), 3);
        assert_eq!(i64s_of("copy_generation").len(), 3);
        assert_eq!(i64s_of("copy_grammar_mask_count").len(), 3);
        assert_eq!(
            i64s_of("request_state_rows")[..24],
            [1, 0, 0, 0, 0, 0, 0, 0, 5, 0, 0, 0, 0, 0, 0, 0, 9, 0, 0, 0, 0, 0, 0, 0,]
        );
        let tables = i32s_of("page_tables");
        assert_eq!(&tables[..3], &[0, 1, 2]);
        assert_eq!(&tables[16..17], &[4], "lane 1 owns page-table row 1");
        assert_eq!(&tables[32..34], &[8, 9], "lane 2 owns page-table row 2");
        let drafts = i32s_of("draft_page_tables");
        // The view's page_offset is a source skip: pages[1..] land at column 0.
        assert_eq!(&drafts[..2], &[1, 2], "draft view skips source page 0");
        assert_eq!(drafts[16], 0, "lane 1 has no page after the offset");
        assert_eq!(drafts[32], 9, "lane 2's remaining page starts its row");
        assert!(
            i64s_of("copy_token_ids").iter().all(|v| *v == -1),
            "every lane stages no copy proposals"
        );
        assert!(i64s_of("copy_expected_consumed").iter().all(|v| *v == -1));
        assert!(i64s_of("copy_grammar_mask").iter().all(|v| *v == -1));
        assert!(i64s_of("sampling_grammar_mask").iter().all(|v| *v == -1));
        assert!(i64s_of("copy_token_count").iter().all(|v| *v == 0));
        assert!(i64s_of("copy_generation").iter().all(|v| *v == 0));
        assert!(i64s_of("copy_grammar_mask_count").iter().all(|v| *v == 0));
    }

    fn audio_plan() -> LoadPlan {
        plan_with(vec![
            buffer("audio_input_features", "float32", 32, &[8]),
            buffer("audio_input_features_mask", "int32", 8, &[2]),
            buffer("audio_num_frames", "int32", 4, &[1]),
            buffer("audio_num_tokens", "int32", 4, &[1]),
            buffer("audio_feature_slot", "int32", 4, &[1]),
            buffer("audio_feature_offset", "int32", 4, &[1]),
            buffer("audio_generation", "int64", 8, &[1]),
            buffer("audio_token_indices", "int32", 16, &[4]),
        ])
    }

    fn audio_graph() -> GraphContract {
        GraphContract {
            pending_token: None,
            name: "audio64".to_string(),
            kind: 13,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            inputs: [
                "audio_input_features",
                "audio_input_features_mask",
                "audio_num_frames",
                "audio_token_indices",
                "audio_feature_slot",
                "audio_feature_offset",
                "audio_num_tokens",
                "audio_generation",
            ]
            .into_iter()
            .map(|name| input(name, 40, indexing::SCALAR))
            .collect(),
        }
    }

    fn staged_i32(planned: &Planned, name: &str) -> Vec<i32> {
        planned
            .writes
            .iter()
            .find(|w| w.buffer == name)
            .unwrap_or_else(|| panic!("{name} staged"))
            .data
            .as_deref()
            .unwrap()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| i32::from_le_bytes(*b))
            .collect()
    }

    /// Audio staging is request-owned: slot, generation, token indices and the
    /// full mel arena all come from this request, and the indexed run starts
    /// after the audio tokens an earlier prefill chunk consumed.
    #[test]
    fn audio_staging_is_request_scoped_and_chunk_relative() {
        let audio = crate::audio::AudioInputs {
            features: vec![0.5, -0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            feature_mask: vec![1, 0],
            num_frames: 2,
            num_tokens: 2,
        };
        let prompt = [258_881u32, 258_881, 9];
        let tokens = &prompt[1..];
        let pages = [0i32];
        let s = Sampling::default();
        let mut c = ctx(tokens, &pages, &s);
        c.prompt = &prompt;
        c.positions_start = 1;
        c.generation = 7;
        c.audio = Some(&audio);
        c.audio_feature_slot = 2;
        c.audio_feature_offset = 0;
        c.audio_token = 258_881;
        let planned = plan_graph(&audio_graph(), &audio_plan(), &c, 0);
        assert!(planned.skipped.is_empty(), "{:?}", planned.skipped);
        assert_eq!(staged_i32(&planned, "audio_feature_slot"), [2]);
        assert_eq!(staged_i32(&planned, "audio_feature_offset"), [0]);
        assert_eq!(staged_i32(&planned, "audio_num_frames"), [2]);
        assert_eq!(staged_i32(&planned, "audio_num_tokens"), [2]);
        assert_eq!(
            staged_i32(&planned, "audio_token_indices"),
            [1, 0],
            "the run continues after the first chunk's audio row"
        );
        let generation = planned
            .writes
            .iter()
            .find(|w| w.buffer == "audio_generation")
            .unwrap()
            .data
            .as_deref()
            .unwrap();
        assert_eq!(i64::from_le_bytes(generation.try_into().unwrap()), 7);
        let features = planned
            .writes
            .iter()
            .find(|w| w.buffer == "audio_input_features")
            .unwrap()
            .data
            .as_deref()
            .unwrap();
        assert_eq!(features.len(), 32, "the whole padded arena is overwritten");
        assert_eq!(features[8..], [0; 24]);
        assert_eq!(staged_i32(&planned, "audio_input_features_mask"), [1, 0]);
    }

    #[test]
    fn a_text_request_stages_neutral_audio_bindings() {
        let tokens = [7u32];
        let prompt = [7u32];
        let pages = [];
        let s = Sampling::default();
        let mut c = ctx(&tokens, &pages, &s);
        c.prompt = &prompt;
        c.audio_token = 258_881;
        let mut graph = audio_graph();
        graph.kind = 4;
        graph.inputs.retain(|input| {
            matches!(
                input.name.as_str(),
                "audio_token_indices" | "audio_feature_slot" | "audio_feature_offset"
            )
        });
        let planned = plan_graph(&graph, &audio_plan(), &c, 0);
        assert_eq!(staged_i32(&planned, "audio_feature_slot"), [-1]);
        assert_eq!(staged_i32(&planned, "audio_token_indices"), [0]);
        assert!(planned.skipped.is_empty(), "{:?}", planned.skipped);
    }

    #[test]
    fn a_batched_prefill_stages_each_lane_its_own_row() {
        let plan = LoadPlan {
            reservations: Vec::new(),
            allocations: vec![crate::plan::Allocation {
                name: "device-5".to_string(),
                va: 0x1000_0000,
                size: 1 << 20,
                declared: 1 << 20,
                storage: String::new(),
                extents: 0,
                stored: 0,
                arena: 0,
                memory: crate::manifest::Memory::Device,
            }],
            model_bytes: 0,
            stored_bytes: 0,
            modules: 0,
            kernels: 0,
            graphs: 0,
            concurrency: 8,
            state_pool_bytes: 0,
            scheduler_buffers: 0,
            buffers: vec![
                buffer("token_ids", "int64", 64, &[8]),
                buffer("request_state_rows", "int64", 512, &[8, 8]),
                buffer("live_rows", "int32", 4, &[1]),
                buffer("query_lengths", "int64", 64, &[8]),
                buffer("consumed_tokens", "int64", 64, &[8]),
                buffer("request_state_rows", "int64", 512, &[8, 8]),
                buffer("prefill_positions", "int64", 8 * 3 * 8, &[8, 3]),
                buffer("sample_enabled", "int32", 8 * 4, &[8]),
            ],
            violations: Vec::new(),
            notes: Vec::new(),
        };
        let g = GraphContract {
            pending_token: None,
            name: "prefill".to_string(),
            kind: 4,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            inputs: vec![
                input("token_ids", 7, indexing::PACKED_TOKEN),
                input("live_rows", 4, indexing::SUBMISSION_ROW),
                input("query_lengths", 5, indexing::SUBMISSION_ROW),
                input("consumed_tokens", 19, indexing::SUBMISSION_ROW),
                input("request_state_rows", 15, indexing::SUBMISSION_ROW),
                input("prefill_positions", 10, indexing::PACKED_TOKEN),
                input("sample_enabled", 6, indexing::SUBMISSION_ROW),
            ],
        };
        let a = [11u32, 12, 13];
        let b = [21u32, 22];
        let lanes = [
            Lane {
                slot: 0,
                generation: 1,
                consumed: 5,
                pending: -1,
                tokens: &a,
                pages: &[],
                state_slot: 1,
                seed: 0,
                top_k: 20,
                sample: true,
                eos_count: 1,
            },
            Lane {
                slot: 1,
                generation: 1,
                consumed: 7,
                pending: -1,
                tokens: &b,
                pages: &[],
                state_slot: 4,
                seed: 0,
                top_k: 20,
                sample: false,
                eos_count: 1,
            },
        ];
        let empty: [u32; 0] = [];
        let pages: [i32; 0] = [];
        let s = Sampling::default();
        let mut c = ctx(&empty, &pages, &s);
        c.lanes = &lanes;
        let planned = plan_graph(&g, &plan, &c, 0);
        let i64s_of = |name: &str| -> Vec<i64> {
            let w = planned
                .writes
                .iter()
                .find(|w| w.buffer == name)
                .unwrap_or_else(|| panic!("{name} is staged"));
            w.data
                .as_ref()
                .unwrap()
                .as_chunks::<8>()
                .0
                .iter()
                .map(|c| i64::from_le_bytes(*c))
                .collect()
        };
        assert_eq!(
            i64s_of("token_ids"),
            vec![11, 12, 13, 21, 22],
            "lanes packed in order"
        );
        // Only the live lanes' rows are written, not the whole capacity: the
        // maintenance kernel walks `live_rows` of them, so rows past that are not
        // this launch's business (and writing them would clobber another batch).
        assert_eq!(
            i64s_of("query_lengths"),
            vec![3, 2],
            "one query length per lane"
        );
        assert_eq!(
            i64s_of("consumed_tokens"),
            vec![5, 7],
            "each lane's own consumption"
        );
        assert_eq!(
            i64s_of("request_state_rows")[..16],
            [1, 0, 0, 0, 0, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0],
            "lane 0 owns state row 1, lane 1 owns row 4, eight int64 each"
        );
        assert_eq!(
            i64s_of("prefill_positions"),
            vec![5, 5, 5, 6, 6, 6, 7, 7, 7, 7, 7, 7, 8, 8, 8],
            "positions are each lane's own absolute run, three axes per token"
        );
        assert_eq!(
            staged_i32(&planned, "sample_enabled"),
            vec![1, 0],
            "a lane whose final chunk is not in this launch does not sample"
        );
        let live = planned
            .writes
            .iter()
            .find(|w| w.buffer == "live_rows")
            .unwrap()
            .data
            .clone()
            .unwrap();
        assert_eq!(
            i32::from_le_bytes(live[..4].try_into().unwrap()),
            2,
            "two lanes in this submission"
        );
    }

    /// The DSV41 `prefill256` graph names a 256-token bucket but its captured
    /// position buffer holds 133 rows. The capacity is the smallest packed
    /// buffer, not the name.
    #[test]
    fn a_packed_graphs_capacity_is_the_smallest_staged_token_buffer() {
        let mut g = graph(4);
        g.name = "prefill256".to_string();
        g.inputs = vec![
            input("token_ids", 7, indexing::PACKED_TOKEN),
            input("prefill_positions", 10, indexing::PACKED_TOKEN),
        ];
        let plan = plan_with(vec![
            buffer("token_ids", "int64", 4_096 * 8, &[4_096]),
            buffer("prefill_positions", "int64", 133 * 3 * 8, &[133, 3]),
        ]);
        assert_eq!(packed_token_capacity(&g, &plan), Some(133));
        assert_eq!(
            packed_token_capacity(&graph(1), &plan),
            None,
            "a graph with no packed input has no token capacity"
        );
    }

    /// A chunk one token wider than the captured buffer must be refused before
    /// the copy, not written past the allocation. The 134th row is exactly the
    /// boundary the full-run receipt shows all 58 failures are >=134
    /// prompt tokens; all 1261 completions are <=133).
    #[test]
    fn a_packed_write_past_its_buffer_is_refused() {
        let tokens: Vec<u32> = (0..134).collect();
        let pages = [0i32];
        let s = sampling();
        let c = ctx(&tokens, &pages, &s);
        let mut g = graph(4);
        g.name = "prefill256".to_string();
        g.inputs = vec![
            input("token_ids", 7, indexing::PACKED_TOKEN),
            input("prefill_positions", 10, indexing::PACKED_TOKEN),
        ];
        let plan = plan_with(vec![
            buffer("token_ids", "int64", 4_096 * 8, &[4_096]),
            buffer("prefill_positions", "int64", 133 * 3 * 8, &[133, 3]),
        ]);
        let planned = plan_graph(&g, &plan, &c, 0);
        let reason = planned
            .capacity_refused()
            .expect("the 134th position row runs past a 133-row buffer");
        assert!(reason.contains("prefill_positions"), "{reason}");
        assert!(
            reason.contains("3192"),
            "the buffer size is named: {reason}"
        );
        assert!(
            planned
                .writes
                .iter()
                .all(|write| write.buffer != "prefill_positions"),
            "the overflowing write is not staged"
        );
        assert!(
            planned
                .writes
                .iter()
                .any(|write| write.buffer == "token_ids"),
            "the inputs that fit are still staged"
        );

        // The same rows fit a buffer shaped for 134 tokens, so the check is the
        // write extent, not a hard-coded 133.
        let plan = plan_with(vec![
            buffer("token_ids", "int64", 4_096 * 8, &[4_096]),
            buffer("prefill_positions", "int64", 134 * 3 * 8, &[134, 3]),
        ]);
        let planned = plan_graph(&g, &plan, &c, 0);
        assert_eq!(planned.capacity_refused(), None);
    }

    /// The DSV41 plan places buffers at nonzero offsets inside one allocation,
    /// and `FrameWrite::offset` is allocation-relative. The capacity check
    /// must bound the write inside the buffer's own slice; comparing the
    /// allocation offset to the buffer's capacity refuses every prefill write
    /// in the real plan (the GPU 500 this test would have caught).
    #[test]
    fn a_packed_write_is_bounded_inside_its_buffer_slice() {
        let pages = [0i32];
        let s = sampling();
        let tokens: Vec<u32> = (0..4).collect();
        let c = ctx(&tokens, &pages, &s);
        let mut g = graph(4);
        g.name = "prefill128".to_string();
        g.inputs = vec![
            input("token_ids", 7, indexing::PACKED_TOKEN),
            input("prefill_positions", 10, indexing::PACKED_TOKEN),
        ];
        let mut token_ids = buffer("token_ids", "int64", 4_096 * 8, &[4_096]);
        token_ids.offset = Some(40_000);
        let mut positions = buffer("prefill_positions", "int64", 133 * 3 * 8, &[133, 3]);
        positions.offset = Some(40_000 + 4_096 * 8);
        let plan = plan_with(vec![token_ids, positions]);

        let planned = plan_graph(&g, &plan, &c, 0);
        assert_eq!(
            planned.capacity_refused(),
            None,
            "a buffer at allocation offset 40,000 still has its own 32,768 B"
        );
        assert!(planned
            .writes
            .iter()
            .any(|write| write.buffer == "token_ids"));
        assert!(planned
            .writes
            .iter()
            .any(|write| write.buffer == "prefill_positions"));

        // The same nonzero-offset plan still refuses the 134th row.
        let tokens: Vec<u32> = (0..134).collect();
        let c = ctx(&tokens, &pages, &s);
        let planned = plan_graph(&g, &plan, &c, 0);
        let reason = planned
            .capacity_refused()
            .expect("the 134th position row runs past the 133-row slice");
        assert!(reason.contains("prefill_positions"), "{reason}");
        assert!(
            reason.contains("3216"),
            "the offset is buffer-relative: {reason}"
        );
    }

    /// A row-major image stages its padded patch matrix, merge indices and
    /// feature count. These three are the inputs the DeepSeek vision graph
    /// reads; leaving them skipped would run the tower with no patch mapping.
    #[test]
    fn row_major_vision_tensors_are_staged_from_the_prepared_image() {
        let img = crate::vision::preprocess_row_major(
            &vec![90u8; 64 * 64 * 3],
            64,
            64,
            &crate::contract::DeepseekRowMajorImage {
                min_pixels: 3_136,
                max_tokens: 1024,
                max_width_height_ratio: None,
            },
            crate::vision::RowMajorTokens {
                start_token: 129_280,
                end_token: 129_283,
                interior_token: 129_282,
            },
        )
        .expect("row-major image");
        let tokens = [];
        let pages = [];
        let s = sampling();
        let mut c = ctx(&tokens, &pages, &s);
        c.image = Some(&img);
        let g = graph(7);
        let (_, merge) = stage(
            &input("vision_merge_indices", 37, indexing::SCALAR),
            &buffer("vision_merge_indices", "int32", 36 * 4, &[36]),
            &g,
            &c,
        )
        .expect("merge indices stage");
        assert_eq!(merge, i32s(&img.merge_indices));
        let (_, features) = stage(
            &input("vision_num_features", 37, indexing::SCALAR),
            &buffer("vision_num_features", "int32", 4, &[1]),
            &g,
            &c,
        )
        .expect("feature count stages");
        assert_eq!(&features, &4i32.to_le_bytes());
        let (_, pixels) = stage(
            &input("vision_pixel_values", 37, indexing::SCALAR),
            &buffer("vision_pixel_values", "float32", 36 * 588 * 4, &[36 * 588]),
            &g,
            &c,
        )
        .expect("padded patches stage");
        assert_eq!(pixels.len(), 36 * 588 * 4);
        assert_eq!(pixels, f32s(&img.pixel_values));
    }
}

#[cfg(test)]
mod chunked_image_layout_tests {
    use super::*;
    use crate::vision::{ImagePositions, VisionInputs};

    fn image(tokens: u32, side: usize) -> VisionInputs {
        image_with(tokens, side, ImagePositions::Linear)
    }

    fn mrope_image(tokens: u32, side: usize) -> VisionInputs {
        image_with(tokens, side, ImagePositions::MRoPE)
    }

    fn image_with(tokens: u32, side: usize, positions: ImagePositions) -> VisionInputs {
        VisionInputs {
            width: side,
            height: side,
            num_patches: tokens * 9,
            positions,
            image_tokens: tokens,
            published_features: tokens,
            cu_seqlens: [0, (tokens * 9) as i32],
            pixel_values: vec![0.0; 8],
            position_ids: vec![0; 8],
            interpolation_indices: vec![0; 8],
            interpolation_weights: vec![0.0; 8],
            merge_indices: Vec::new(),
        }
    }

    /// A prefill chunk that starts inside the second image must keep the
    /// request-wide feature rows and the full span's right distances. Laying
    /// out the chunk alone restarted both at zero, so the second image's tail
    /// read image 0's rows and the third image read image 1's.
    #[test]
    fn a_chunk_inside_an_image_keeps_global_rows_and_span_distances() {
        let images = [image(4, 64), image(4, 128)];
        // text(2) image0(4) sep(1) image1(4) text(1)
        let prompt = [
            7u32, 8, 1000, 1000, 1000, 1000, 9, 1000, 1000, 1000, 1000, 10,
        ];
        let chunk = &prompt[7..10];
        let layout = windowed_layout(&prompt, chunk, &images, 1000, 7);
        assert_eq!(layout.features, vec![4, 5, 6], "image 1's rows");
        assert_eq!(layout.left, vec![0, 1, 2]);
        assert_eq!(
            layout.right,
            vec![3, 2, 1],
            "distance to the full span end, not this chunk's end"
        );
        assert_eq!(layout.positions, vec![7, 7, 7, 8, 8, 8, 9, 9, 9]);
        assert_eq!(layout.next_position, 10);
    }

    /// A chunk whose first token lies inside a long image run must still take
    /// the whole prompt's feature rows and span distances: two 256-token images
    /// place the 2x768 boundary at token 512, so a 7-token window from 512 is
    /// deep inside image 1.
    #[test]
    fn a_chunk_starting_inside_an_image_run_keeps_global_rows() {
        let images = [image(256, 32), image(256, 32)];
        // text(5) image0(256) separators(2) image1(256) text(1)
        let mut prompt = vec![7u32, 8, 9, 10, 11];
        prompt.extend_from_slice(&[1000u32; 256]);
        prompt.push(12);
        prompt.push(13);
        prompt.extend_from_slice(&[1000u32; 256]);
        prompt.push(14);
        assert_eq!(prompt.len(), 520);
        let chunk = &prompt[512..519];
        assert!(chunk.iter().all(|t| *t == 1000), "7 tokens inside image 1");
        let layout = windowed_layout(&prompt, chunk, &images, 1000, 512);
        assert_eq!(layout.features, (505..512).collect::<Vec<i32>>());
        assert_eq!(layout.left, (249..256).collect::<Vec<i64>>());
        assert_eq!(layout.right, (0..7).rev().collect::<Vec<i64>>());
        let positions: Vec<i64> = (512..519).flat_map(|p| [p, p, p]).collect();
        assert_eq!(layout.positions, positions);
        assert_eq!(layout.next_position, 519);
    }

    /// The mRoPE path must keep the whole-prompt cursor and the image's own
    /// grid axes across a chunk boundary, not restart at the chunk.
    #[test]
    fn a_mrope_chunk_uses_the_global_cursor_and_grid() {
        let images = [mrope_image(4, 64), mrope_image(4, 128)];
        let prompt = [
            7u32, 8, 1000, 1000, 1000, 1000, 9, 1000, 1000, 1000, 1000, 10,
        ];
        let layout = windowed_layout(&prompt, &prompt[7..10], &images, 1000, 7);
        // image 0 (2x2) advances the cursor by 2, the separator by one, and
        // image 1 (4x4) starts at 5: (5,5,5), (5,5,6), (5,5,7).
        assert_eq!(layout.positions, vec![5, 5, 5, 5, 5, 6, 5, 5, 7]);
        assert_eq!(layout.features, vec![4, 5, 6]);
        assert_eq!(layout.right, vec![3, 2, 1]);
    }

    /// A chunk after the images keeps the sequential position cursor when it
    /// has no image tokens of its own.
    #[test]
    fn a_text_chunk_after_images_keeps_the_position_cursor() {
        let images = [image(4, 64), image(4, 128)];
        let prompt = [
            7u32, 8, 1000, 1000, 1000, 1000, 9, 1000, 1000, 1000, 1000, 10,
        ];
        let layout = windowed_layout(&prompt, &prompt[11..12], &images, 1000, 11);
        assert_eq!(layout.features, vec![-1]);
        assert_eq!(layout.left, vec![0]);
        assert_eq!(layout.right, vec![0]);
        assert_eq!(layout.positions, vec![11, 11, 11]);
    }

    /// The no-image fast path still lays out its own chunk (no whole prompt
    /// scan for a text-only request).
    #[test]
    fn a_text_only_chunk_uses_the_chunk_local_layout() {
        let prompt = [1u32, 2, 3, 4];
        let layout = windowed_layout(&prompt, &prompt[2..4], &[], 1000, 2);
        assert_eq!(layout.features, vec![-1, -1]);
        assert_eq!(layout.positions, vec![2, 2, 2, 3, 3, 3]);
        assert_eq!(layout.next_position, 4);
    }
}
