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
//!   order for every graph of a flarepack package);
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

use std::mem::MaybeUninit;

use crate::contract::{ContractInput, GraphContract};
use crate::frame::FrameWrite;
use crate::plan::{dtype_width, BufferBinding, LoadPlan};
use crate::stage::{admission_top_k, Sampling};

mod compiled;
mod compiled_prefill_direct;
mod compiled_single;
mod compiled_spec_direct;
mod compiled_zero_live_direct;
pub use compiled::{
    CompiledGraphStage, DirectStageOutcome, DirectStageSummary, LocalPlanned, LocalStageWrite,
    LocalWritePayload, StagedPayload, StagedWrite,
};
pub use compiled_prefill_direct::{
    DirectGrammarOverride, DirectGrammarReportBytes, DirectGrammarRow,
};
pub use compiled_spec_direct::{DirectSpecOverrides, DirectSpecSink};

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
    /// an all-ones mask and a disabled flag (docs/50 slice 2).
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
/// graphs keep the pre-#367 rule (whole row, view offset inside it); their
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
    plan_graph_skip_resident_masks(contract, plan, ctx, launch, SlotMask::EMPTY)
}

/// Compact 512-slot bitmask (`[u64; 8]`) naming physical request slots whose
/// unconstrained `sampling_grammar_mask` rows are already resident in VRAM (or
/// staged directly by the caller), or tracking duplicate physical slots in a
/// wave without per-wave `HashSet` allocation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct SlotMask([u64; Self::WORDS]);

impl SlotMask {
    /// Maximum number of physical request slots representable by [`SlotMask`].
    pub const CAPACITY: usize = 512;
    /// Number of 64-bit words backing [`SlotMask`].
    pub const WORDS: usize = Self::CAPACITY / 64;
    /// Empty mask (no slots set).
    pub const EMPTY: Self = Self([0; Self::WORDS]);
    /// Full mask (all 512 slots `0..512` set).
    pub const ALL: Self = Self([u64::MAX; Self::WORDS]);

    /// Construct a mask from the low 64 slot bits (`0..64`).
    #[inline]
    #[must_use]
    pub const fn from_u64(low: u64) -> Self {
        let mut words = [0u64; Self::WORDS];
        words[0] = low;
        Self(words)
    }

    /// Mask containing a single slot bit (`EMPTY` if `slot >= CAPACITY`).
    #[inline]
    #[must_use]
    pub const fn bit(slot: usize) -> Self {
        let mut words = [0u64; Self::WORDS];
        let word = slot >> 6;
        if word < Self::WORDS {
            words[word] = 1u64 << (slot & 63);
        }
        Self(words)
    }

    /// Mask with slots `0..count.min(CAPACITY)` set.
    #[inline]
    #[must_use]
    pub fn all(count: usize) -> Self {
        let count = count.min(Self::CAPACITY);
        if count == 0 {
            return Self::EMPTY;
        }
        if count <= 64 {
            let low = if count == 64 {
                u64::MAX
            } else {
                (1u64 << count) - 1
            };
            return Self::from_u64(low);
        }
        let mut words = [0u64; Self::WORDS];
        let full = count >> 6;
        let rem = count & 63;
        for slot in &mut words[..full] {
            *slot = u64::MAX;
        }
        if rem > 0 {
            words[full] = (1u64 << rem) - 1;
        }
        Self(words)
    }

    /// Set bit `slot` (no-op if `slot >= CAPACITY`).
    #[inline]
    pub fn set(&mut self, slot: usize) {
        let word = slot >> 6;
        if word < Self::WORDS {
            self.0[word] |= 1u64 << (slot & 63);
        }
    }

    /// Clear bit `slot` (no-op if `slot >= CAPACITY`).
    #[inline]
    pub fn clear(&mut self, slot: usize) {
        let word = slot >> 6;
        if word < Self::WORDS {
            self.0[word] &= !(1u64 << (slot & 63));
        }
    }

    /// Whether bit `slot` is set.
    #[inline]
    #[must_use]
    pub const fn contains(self, slot: usize) -> bool {
        let word = slot >> 6;
        word < Self::WORDS && ((self.0[word] >> (slot & 63)) & 1) != 0
    }

    /// Whether non-negative signed physical slot `slot` is set.
    #[inline]
    #[must_use]
    pub const fn contains_i64(self, slot: i64) -> bool {
        if slot < 0 {
            return false;
        }
        let s = slot as u64;
        if s >= Self::CAPACITY as u64 {
            return false;
        }
        self.contains(s as usize)
    }

    /// Whether zero slot bits are set.
    #[inline]
    #[must_use]
    pub const fn is_empty(self) -> bool {
        (self.0[0]
            | self.0[1]
            | self.0[2]
            | self.0[3]
            | self.0[4]
            | self.0[5]
            | self.0[6]
            | self.0[7])
            == 0
    }

    /// Whether at least one slot bit is set.
    #[inline]
    #[must_use]
    pub const fn any(self) -> bool {
        !self.is_empty()
    }

    /// Whether every bit set in `self` is also set in `other`.
    #[inline]
    #[must_use]
    pub const fn is_subset_of(self, other: Self) -> bool {
        ((self.0[0] & !other.0[0])
            | (self.0[1] & !other.0[1])
            | (self.0[2] & !other.0[2])
            | (self.0[3] & !other.0[3])
            | (self.0[4] & !other.0[4])
            | (self.0[5] & !other.0[5])
            | (self.0[6] & !other.0[6])
            | (self.0[7] & !other.0[7]))
            == 0
    }

    /// Return `self` with all bits at index `>= slots` cleared in `O(1)`
    /// word-level bit operations.
    #[inline]
    #[must_use]
    pub const fn truncate(self, slots: usize) -> Self {
        if slots >= Self::CAPACITY {
            return self;
        }
        let mut words = [0u64; Self::WORDS];
        let full = slots >> 6;
        let rem = slots & 63;
        let mut i = 0;
        while i < full {
            words[i] = self.0[i];
            i += 1;
        }
        if rem > 0 {
            words[full] = self.0[full] & ((1u64 << rem) - 1);
        }
        Self(words)
    }
}

impl From<u64> for SlotMask {
    #[inline]
    fn from(low: u64) -> Self {
        Self::from_u64(low)
    }
}

impl std::ops::BitOr for SlotMask {
    type Output = Self;

    #[inline]
    fn bitor(self, rhs: Self) -> Self {
        Self([
            self.0[0] | rhs.0[0],
            self.0[1] | rhs.0[1],
            self.0[2] | rhs.0[2],
            self.0[3] | rhs.0[3],
            self.0[4] | rhs.0[4],
            self.0[5] | rhs.0[5],
            self.0[6] | rhs.0[6],
            self.0[7] | rhs.0[7],
        ])
    }
}

impl std::ops::BitOrAssign for SlotMask {
    #[inline]
    fn bitor_assign(&mut self, rhs: Self) {
        for (dst, src) in self.0.iter_mut().zip(rhs.0) {
            *dst |= src;
        }
    }
}

/// [`plan_graph`] that omits authoring unconstrained `REQUEST_ROW`
/// `sampling_grammar_mask` writes for physical request slots whose bit is set
/// in `skip_unconstrained_grammar_slots` (slots `< 512`).
///
/// Callers must set bit `s` only when device VRAM for physical slot `s` is
/// already confirmed to hold the all-ones unconstrained mask (and cleared on
/// any non-speculative write or failure). Passing [`SlotMask::EMPTY`] is
/// byte-identical to [`plan_graph`].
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
    skip_unconstrained_grammar_slots: SlotMask,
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
        if (!ctx.lanes.is_empty() || is_zero_live_batch(ctx))
            && input.indexing == indexing::REQUEST_ROW
        {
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
            if ctx.lanes.is_empty() {
                continue;
            }
            let src = source_of(input.source);
            let width = dtype_width(&buffer.dtype);
            let row = buffer
                .shape
                .get(1..)
                .map_or(1, |s| s.iter().product::<u64>())
                .max(1);
            let row_bytes = row.checked_mul(width);
            let skip_resident_mask = skip_unconstrained_grammar_slots.any()
                && src == ValueSource::GrammarMask
                && input.value_offset == 0
                && ctx.grammar.is_none()
                && !ctx.compact_request_rows;
            let mask_row_valid = skip_resident_mask
                && matches!(width, 1 | 4 | 8)
                && row_bytes.is_some_and(|n| n <= buffer.capacity);
            let saved_len = out.writes.len();
            let mut failed = false;
            if input.value_offset == 0 && matches!(width, 1 | 4 | 8) {
                let page_offset = if src == ValueSource::PageTable {
                    ctx.cache
                        .and_then(|c| c.page_tables.iter().find(|t| t.buffer == input.name))
                        .map_or(0, |t| t.page_offset as usize)
                } else {
                    0
                };
                if try_stage_batched_request_row_direct(
                    src,
                    input.padding,
                    &input.name,
                    device,
                    offset,
                    alloc_va,
                    buffer.capacity,
                    width,
                    row,
                    row_bytes,
                    page_offset,
                    contract,
                    ctx,
                    launch,
                    mask_row_valid,
                    skip_unconstrained_grammar_slots,
                    &mut out.writes,
                    &mut failed,
                ) {
                    if failed {
                        out.writes.truncate(saved_len);
                        out.skipped.push(input.name.clone());
                    }
                    continue;
                }
            }
            let mut lane_ctx = ctx.clone();
            for lane in ctx.lanes {
                if mask_row_valid && skip_unconstrained_grammar_slots.contains_i64(lane.slot) {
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
        if skip_unconstrained_grammar_slots.any()
            && input.indexing == indexing::REQUEST_ROW
            && source_of(input.source) == ValueSource::GrammarMask
            && input.value_offset == 0
            && ctx.grammar.is_none()
            && !ctx.compact_request_rows
            && skip_unconstrained_grammar_slots.contains_i64(ctx.slot)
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
/// Whether contract input source code `source` stages `LiveRows`.
pub fn is_live_rows_source(source: u64) -> bool {
    source_of(source) == ValueSource::LiveRows
}

/// Explicit zero-live DP-EP participant submission (`lanes == []`,
/// `padded_submission_rows == true`, `slot < 0`). Stages `live_rows = 0` and
/// `binding.padding` across all `concurrency` submission rows while leaving
/// every `REQUEST_ROW` buffer (resident slots `0..N`) untouched.
fn is_zero_live_batch(ctx: &StageCtx) -> bool {
    ctx.lanes.is_empty() && ctx.padded_submission_rows && ctx.slot < 0
}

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
    let zero_live = is_zero_live_batch(ctx);
    let batched = !ctx.lanes.is_empty() || zero_live;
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
        // though the tower has no prompt tokens; a zero-live DP-EP participant
        // likewise carries zero packed tokens. An explicit empty write clears
        // the "skipped input" gate without publishing another launch's rows.
        return (input.is_audio_tensor() || zero_live).then(|| (0, Vec::new()));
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
    // Upstream's advisory lookahead pair (hyperflare-inference #566) feeds only
    // the prefill graph's Engram prefetch mailbox, which Ember never reads: its
    // own delivery hashes the next chunk from the host prompt
    // (`engram_delivery.rs`). Stage the contract's "no following chunk" value,
    // zero lengths and zero tokens, so the advisory hash reads defined,
    // in-vocabulary bytes instead of stale arena bytes. The token buffer is
    // sized by the export's prefill chunk, so the packed write is clamped to it.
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
        return Some((0, encode_sampling_parameters_bytes(ctx.sampling)));
    }
    let fill = input.padding;
    if let Some(direct) =
        stage_direct_bytes(input, buffer, contract, ctx, width, row, count, start, fill)
    {
        return direct;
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
                    | ValueSource::ImageFeatureSlot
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
    // runtime stages `[1, 0, ...]` and `[-1, -1, ...]` for the same `init1`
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

/// Direct byte-encoding fast paths for hot single-lane and batched staging
/// inputs. Avoids allocating an intermediate `Vec<i64>` and running per-element
/// `checked_add` loops (for example, DSV4.1's 517 KiB histogram, 16 KiB/517 KiB
/// grammar masks, packed tokens/positions, and single-lane `SUBMISSION_ROW` /
/// `ACTIVE_ROW` / `SCALAR` inputs including `value_offset != 0`).
///
/// Returns `Some(result)` when the fast path fully decided the staging outcome
/// (including `Some(None)` on a capacity refusal or integer overflow), or
/// `None` to fall back to the generic `i64` path.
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
    let batched = !ctx.lanes.is_empty() || is_zero_live_batch(ctx);
    let src = source_of(input.source);
    let byte_off = start.checked_mul(width)?;
    let is_spec_prefix_limit = input.is_speculative_prefix_limit();

    // Single-lane scalar / `Constant` / `LiveRows` inputs on `SUBMISSION_ROW`
    // (`row == 1`) or `SCALAR | ACTIVE_ROW | REQUEST_ROW` (`count == 1`),
    // including `value_offset != 0` (`init1`'s `state_source_slots` /
    // `state_operation`). Encodes directly into little-endian bytes without an
    // intermediate `Vec<i64>`.
    if !batched
        && ((input.indexing == indexing::SUBMISSION_ROW && row == 1)
            || matches!(
                input.indexing,
                indexing::SCALAR | indexing::ACTIVE_ROW | indexing::REQUEST_ROW
            ))
    {
        let is_prefill = crate::contract::is_prefill_operation(contract.kind);
        let total_elems_u64 = if input.indexing == indexing::SUBMISSION_ROW {
            count
        } else {
            row
        };
        if let Ok(total_elems) = usize::try_from(total_elems_u64) {
            if matches!(src, Constant | LiveRows) {
                let base = i64::from(src == LiveRows);
                let Some(v_eff) = base.checked_add(input.value_offset) else {
                    return Some(None);
                };
                let bytes = if input.indexing == indexing::SUBMISSION_ROW {
                    encode_single_row_scalar_bytes(width, total_elems, v_eff, fill)?
                } else {
                    encode_uniform_value_bytes(width, total_elems, v_eff)?
                };
                return Some(Some((byte_off, bytes)));
            }
            if let Some(v0) = single_lane_scalar_value(src, is_spec_prefix_limit, is_prefill, ctx) {
                let Some(v0_eff) = v0.checked_add(input.value_offset) else {
                    return Some(None);
                };
                let tail_eff = if input.indexing == indexing::SUBMISSION_ROW || total_elems <= 1 {
                    fill
                } else {
                    let Some(t) = fill.checked_add(input.value_offset) else {
                        return Some(None);
                    };
                    t
                };
                let bytes = encode_single_row_scalar_bytes(width, total_elems, v0_eff, tail_eff)?;
                return Some(Some((byte_off, bytes)));
            }
        }
    }

    // All remaining direct encoders below assume `input.value_offset == 0`.
    if input.value_offset != 0 {
        return None;
    }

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
            if words.len() != row_usize || words_all_zero(words) {
                return Some(None);
            }
            let bytes = encode_u32s_le_bytes(words);
            return Some(Some((byte_off, bytes)));
        }
    }

    // Single-lane `EosTokenIds` (`ACTIVE_ROW | SCALAR | REQUEST_ROW`): encode
    // stop ids followed by `-1` (`0xFF`) directly into bytes.
    if src == EosTokenIds
        && matches!(width, 4 | 8)
        && !batched
        && count == 1
        && input.indexing != indexing::SUBMISSION_ROW
    {
        let row_usize = usize::try_from(row).ok()?;
        let bytes = encode_eos_token_ids_bytes(width, row_usize, ctx.eos_ids)?;
        return Some(Some((byte_off, bytes)));
    }

    // Count into the final little-endian words. Init and restore each stage
    // a whole vocabulary row, even when only a short suffix needs prefill.
    if src == PromptHistogram
        && width == 4
        && !batched
        && count == 1
        && input.indexing != indexing::SUBMISSION_ROW
    {
        let row_usize = usize::try_from(row).ok()?;
        let bytes = encode_prompt_histogram_bytes(row_usize, fill, ctx.prompt)?;
        return Some(Some((byte_off, bytes)));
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
        let bytes = encode_i32s_le_bytes(&slice[..n]);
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
                _ => vec![(fill as i32).to_le_bytes(); total_elems].into_flattened(),
            };
            for (l, lane) in ctx.lanes.iter().enumerate() {
                let row_base = l * width_cols + page_offset;
                if row_base >= total_elems {
                    continue;
                }
                let copy_n = lane.pages.len().min(total_elems - row_base);
                let dst = &mut bytes[row_base * 4..(row_base + copy_n) * 4];
                write_i32s_le_slice(dst, &lane.pages[..copy_n]);
            }
            return Some(Some((byte_off, bytes)));
        } else {
            let bytes = encode_single_dense_page_table_bytes(ctx.pages, page_offset, fill)?;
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
            let nbytes = count.checked_mul(width)?;
            if nbytes > buffer.capacity {
                return Some(None);
            }
            let bytes = encode_batched_prompt_tokens_bytes(ctx.lanes, total_tokens, width)?;
            return Some(Some((byte_off, bytes)));
        } else if ctx.tokens.len() as u64 == count {
            let bytes = encode_single_prompt_tokens_bytes(ctx.tokens, width);
            return Some(Some((byte_off, bytes)));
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
            let total_tokens = usize::try_from(count).ok()?;
            let total_elems = total_tokens.checked_mul(axes)?;
            let nbytes = (total_elems as u64).checked_mul(width)?;
            if nbytes > buffer.capacity {
                return Some(None);
            }
            let bytes =
                encode_batched_prompt_positions_bytes(ctx.lanes, total_tokens, axes, width)?;
            return Some(Some((byte_off, bytes)));
        } else if row == 3 && ctx.tokens.len() as u64 == count {
            let bytes = encode_single_prompt_positions_3axis_bytes(
                ctx.tokens.len(),
                ctx.positions_start as i64,
                width,
            )?;
            return Some(Some((byte_off, bytes)));
        }
    }

    // Text-only image-layout auxiliaries (`ctx.images.is_empty()`): constant
    // `-1` / `0` fills without allocating `TokenLayout` or `Vec<i64>`. Both
    // single-request and multi-request packed text prefills stage `count`
    // packed-token entries here.
    if ctx.images.is_empty()
        && input.indexing == indexing::PACKED_TOKEN
        && row == 1
        && (batched || ctx.tokens.len() as u64 == count)
    {
        match src {
            ImageFeatureIndex => {
                let nbytes = count.checked_mul(width)?;
                if nbytes > buffer.capacity {
                    return Some(None);
                }
                let len = usize::try_from(nbytes).ok()?;
                return Some(Some((byte_off, vec![0xFFu8; len])));
            }
            ImageLeftContext | ImageRightContext => {
                let nbytes = count.checked_mul(width)?;
                if nbytes > buffer.capacity {
                    return Some(None);
                }
                let len = usize::try_from(nbytes).ok()?;
                return Some(Some((byte_off, vec![0x00u8; len])));
            }
            _ => {}
        }
    }

    // Batched `SUBMISSION_ROW` per-lane scalar inputs (`row == 1`, `width` 4 or 8):
    // encode live lane rows and trailing `fill` directly into bytes.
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
        let bytes = encode_submission_scalar_bytes(width, ctx.lanes, out_rows, fill, |l| {
            if is_spec_prefix_limit {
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
            }
        })?;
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

    // Batched `ImageFeatureSlot` (`SCALAR`): per-lane constant `ctx.feature_slot`
    // (skip when `lanes.len() * width > buffer.capacity`).
    if batched && src == ImageFeatureSlot && input.indexing == indexing::SCALAR {
        let live_n = ctx.lanes.len();
        let nbytes = (live_n as u64).checked_mul(width)?;
        if nbytes > buffer.capacity {
            return Some(None);
        }
        let bytes = encode_uniform_value_bytes(width, live_n, ctx.feature_slot)?;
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
        let bytes = encode_unconstrained_grammar_enabled_bytes(width, n, fill)?;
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
            let bytes = encode_single_live_state_rows_bytes(row_usize, occupied, ctx.state_slot)?;
            return Some(Some((byte_off, bytes)));
        }
    }

    None
}

/// Shared hoisted per-lane encoder for batched `REQUEST_ROW` inputs with
/// `value_offset == 0` and `width` in `1 | 4 | 8`, avoiding per-lane
/// `StageCtx::clone()`, `dtype_width` parsing, shape product recomputation,
/// and `cache.page_tables` linear scans.
#[allow(clippy::too_many_arguments)]
fn try_stage_batched_request_row_direct(
    src: ValueSource,
    padding: i64,
    input_name: &str,
    device: &str,
    target_offset: u64,
    alloc_va: u64,
    capacity: u64,
    width: u64,
    row: u64,
    row_bytes: Option<u64>,
    page_offset: usize,
    contract: &GraphContract,
    ctx: &StageCtx,
    launch: usize,
    skip_resident_mask: bool,
    skip_unconstrained_grammar_slots: SlotMask,
    out_writes: &mut Vec<FrameWrite>,
    failed: &mut bool,
) -> bool {
    use ValueSource::*;
    let Some(row_bytes) = row_bytes else {
        return false;
    };
    let lane_row_offset = |slot: i64| -> Option<u64> {
        if ctx.compact_request_rows {
            Some(0)
        } else {
            (slot.max(0) as u64).checked_mul(row_bytes)
        }
    };
    match src {
        GrammarMask | CopyTokenIds | CopyConsumedTokens | CopyGrammarMask
            if !(src == GrammarMask && ctx.grammar.is_some_and(|(_, on)| on)) =>
        {
            if row_bytes > capacity {
                *failed = true;
                return true;
            }
            let Ok(len) = usize::try_from(row_bytes) else {
                *failed = true;
                return true;
            };
            for lane in ctx.lanes {
                if skip_resident_mask && skip_unconstrained_grammar_slots.contains_i64(lane.slot) {
                    continue;
                }
                let Some(row_offset) = lane_row_offset(lane.slot) else {
                    *failed = true;
                    return true;
                };
                let at = target_offset + row_offset;
                out_writes.push(FrameWrite {
                    launch,
                    buffer: input_name.to_string(),
                    offset: at,
                    alloc: Some(device.to_string()),
                    len,
                    data: Some(vec![0xFFu8; len]),
                    addr: alloc_va + at,
                    synchronous: false,
                    stream: None,
                });
            }
            true
        }
        CopyTokenCount | CopyGeneration | CopyGrammarCount if matches!(padding, 0 | -1) => {
            if row_bytes > capacity {
                *failed = true;
                return true;
            }
            let Ok(len) = usize::try_from(row_bytes) else {
                *failed = true;
                return true;
            };
            let fill_byte = if padding == 0 { 0x00u8 } else { 0xFFu8 };
            for lane in ctx.lanes {
                let Some(row_offset) = lane_row_offset(lane.slot) else {
                    *failed = true;
                    return true;
                };
                let at = target_offset + row_offset;
                out_writes.push(FrameWrite {
                    launch,
                    buffer: input_name.to_string(),
                    offset: at,
                    alloc: Some(device.to_string()),
                    len,
                    data: Some(vec![fill_byte; len]),
                    addr: alloc_va + at,
                    synchronous: false,
                    stream: None,
                });
            }
            true
        }
        LiveStateRows if width == 8 => {
            if row_bytes > capacity {
                *failed = true;
                return true;
            }
            let Ok(len) = usize::try_from(row_bytes) else {
                *failed = true;
                return true;
            };
            let Ok(row_usize) = usize::try_from(row) else {
                *failed = true;
                return true;
            };
            let occupied = ctx
                .execution_rows
                .max(contract.state_rows_per_request)
                .max(1);
            let live_cols = (occupied as usize).min(row_usize);
            for lane in ctx.lanes {
                let Some(row_offset) = lane_row_offset(lane.slot) else {
                    *failed = true;
                    return true;
                };
                let mut bytes = vec![0u8; len];
                for c in 0..live_cols {
                    let v = lane.state_slot + c as i64;
                    bytes[c * 8..(c + 1) * 8].copy_from_slice(&v.to_le_bytes());
                }
                let at = target_offset + row_offset;
                out_writes.push(FrameWrite {
                    launch,
                    buffer: input_name.to_string(),
                    offset: at,
                    alloc: Some(device.to_string()),
                    len,
                    data: Some(bytes),
                    addr: alloc_va + at,
                    synchronous: false,
                    stream: None,
                });
            }
            true
        }
        PageTable if contract.kind == SPECULATIVE_KIND && width == 4 => {
            let row_usize = row as usize;
            for lane in ctx.lanes {
                if lane.pages.is_empty() {
                    *failed = true;
                    return true;
                }
                let Some(row_offset) = lane_row_offset(lane.slot) else {
                    *failed = true;
                    return true;
                };
                let slice = lane.pages.get(page_offset..).unwrap_or(&[]);
                let n = slice.len().min(row_usize);
                let Some(nbytes) = (n as u64).checked_mul(4) else {
                    *failed = true;
                    return true;
                };
                if nbytes > capacity {
                    *failed = true;
                    return true;
                }
                let bytes = encode_i32s_le_bytes(&slice[..n]);
                let at = target_offset + row_offset;
                out_writes.push(FrameWrite {
                    launch,
                    buffer: input_name.to_string(),
                    offset: at,
                    alloc: Some(device.to_string()),
                    len: bytes.len(),
                    data: Some(bytes),
                    addr: alloc_va + at,
                    synchronous: false,
                    stream: None,
                });
            }
            true
        }
        PageTable if width == 4 => {
            if row_bytes > capacity {
                *failed = true;
                return true;
            }
            let Ok(nbytes) = usize::try_from(row_bytes) else {
                *failed = true;
                return true;
            };
            let Ok(width_cols) = usize::try_from(row) else {
                *failed = true;
                return true;
            };
            for lane in ctx.lanes {
                if lane.pages.is_empty() {
                    *failed = true;
                    return true;
                }
                let Some(row_offset) = lane_row_offset(lane.slot) else {
                    *failed = true;
                    return true;
                };
                let mut bytes = match padding {
                    0 => vec![0u8; nbytes],
                    -1 => vec![0xFFu8; nbytes],
                    pad => vec![(pad as i32).to_le_bytes(); width_cols].into_flattened(),
                };
                if page_offset < width_cols {
                    let copy_n = lane.pages.len().min(width_cols - page_offset);
                    let dst = &mut bytes[page_offset * 4..(page_offset + copy_n) * 4];
                    write_i32s_le_slice(dst, &lane.pages[..copy_n]);
                }
                let at = target_offset + row_offset;
                out_writes.push(FrameWrite {
                    launch,
                    buffer: input_name.to_string(),
                    offset: at,
                    alloc: Some(device.to_string()),
                    len: nbytes,
                    data: Some(bytes),
                    addr: alloc_va + at,
                    synchronous: false,
                    stream: None,
                });
            }
            true
        }
        _ => false,
    }
}

#[inline]
fn single_lane_scalar_value(
    src: ValueSource,
    is_spec_prefix_limit: bool,
    is_prefill: bool,
    ctx: &StageCtx,
) -> Option<i64> {
    use ValueSource::*;
    if is_spec_prefix_limit {
        return Some(ctx.tokens.len() as i64);
    }
    Some(match src {
        RequestSlot => ctx.slot,
        RequestGeneration => ctx.generation,
        QueryLength => ctx.tokens.len() as i64,
        SampleEnabled => i64::from(ctx.sample),
        PendingToken => ctx.pending,
        PromptAndPendingToken if !is_prefill => ctx.pending,
        LiveStateRow => ctx.state_slot,
        PrefixStateRow => ctx.prefix_slot,
        SnapshotStateRow => ctx.snapshot_slot,
        ConsumedTokens => ctx.consumed,
        SnapshotConsumedTokens => ctx.snapshot_consumed,
        PrefillRow => 0,
        SamplingSeed => ctx.sampling.seed as i64,
        SamplingTopK => i64::from(admission_top_k(ctx.sampling.top_k)),
        MaxNewTokens => i64::from(ctx.max_new_tokens),
        EosCount => ctx.eos_count as i64,
        GrammarEnabled => i64::from(ctx.grammar.is_some_and(|(_, on)| on)),
        ImageFeatureSlot => ctx.feature_slot,
        CopyTokenCount | CopyGeneration | CopyGrammarCount => 0,
        _ => return None,
    })
}

#[inline]
pub(super) fn encode_sampling_parameters_array(s: &Sampling) -> [u8; 24] {
    // The field order of this block is the one the publisher's frame uses
    // ([temperature, top_p, min_p, repeat, presence, frequency]).
    let mut buf = [0u8; 24];
    buf[0..4].copy_from_slice(&s.temperature.to_le_bytes());
    buf[4..8].copy_from_slice(&s.top_p.to_le_bytes());
    buf[8..12].copy_from_slice(&s.min_p.to_le_bytes());
    buf[12..16].copy_from_slice(&s.repeat_penalty.to_le_bytes());
    buf[16..20].copy_from_slice(&s.presence_penalty.to_le_bytes());
    buf[20..24].copy_from_slice(&s.frequency_penalty.to_le_bytes());
    buf
}

#[inline]
fn encode_sampling_parameters_bytes(s: &Sampling) -> Vec<u8> {
    encode_sampling_parameters_array(s).to_vec()
}

/// Encode `total_elems` elements of width `1 | 4 | 8` where element 0 is `v0`
/// and elements `1..total_elems` are `tail`.
#[inline]
fn encode_single_row_scalar_bytes(
    width: u64,
    total_elems: usize,
    v0: i64,
    tail: i64,
) -> Option<Vec<u8>> {
    if total_elems == 0 {
        return Some(Vec::new());
    }
    if total_elems == 1 {
        return Some(match width {
            8 => v0.to_le_bytes().to_vec(),
            4 => (v0 as i32).to_le_bytes().to_vec(),
            1 => vec![v0 as u8],
            _ => return None,
        });
    }
    let w = width as usize;
    let nbytes = total_elems.checked_mul(w)?;
    if tail == 0 || tail == -1 {
        let mut bytes = if tail == 0 {
            vec![0x00u8; nbytes]
        } else {
            vec![0xFFu8; nbytes]
        };
        match width {
            8 => bytes[..8].copy_from_slice(&v0.to_le_bytes()),
            4 => bytes[..4].copy_from_slice(&(v0 as i32).to_le_bytes()),
            1 => bytes[0] = v0 as u8,
            _ => return None,
        }
        return Some(bytes);
    }
    Some(match width {
        8 => {
            let mut out = vec![tail.to_le_bytes(); total_elems];
            out[0] = v0.to_le_bytes();
            out.into_flattened()
        }
        4 => {
            let mut out = vec![(tail as i32).to_le_bytes(); total_elems];
            out[0] = (v0 as i32).to_le_bytes();
            out.into_flattened()
        }
        1 => {
            let mut out = vec![tail as u8; total_elems];
            out[0] = v0 as u8;
            out
        }
        _ => return None,
    })
}

/// Encode `total_elems` identical elements of value `val` and width `1 | 4 | 8`.
#[inline]
fn encode_uniform_value_bytes(width: u64, total_elems: usize, val: i64) -> Option<Vec<u8>> {
    if total_elems == 0 {
        return Some(Vec::new());
    }
    let nbytes = total_elems.checked_mul(width as usize)?;
    if val == 0 {
        return Some(vec![0x00u8; nbytes]);
    }
    if val == -1 {
        return Some(vec![0xFFu8; nbytes]);
    }
    Some(match width {
        8 => vec![val.to_le_bytes(); total_elems].into_flattened(),
        4 => vec![(val as i32).to_le_bytes(); total_elems].into_flattened(),
        1 => vec![val as u8; total_elems],
        _ => return None,
    })
}

#[inline]
fn encode_eos_token_ids_bytes(width: u64, row_usize: usize, eos_ids: &[u32]) -> Option<Vec<u8>> {
    let w = width as usize;
    let nbytes = row_usize.checked_mul(w)?;
    let mut bytes = vec![0xFFu8; nbytes];
    let n = eos_ids.len().min(row_usize);
    if width == 4 {
        for (dst, &e) in bytes[..n * 4].chunks_exact_mut(4).zip(&eos_ids[..n]) {
            dst.copy_from_slice(&(e as i32).to_le_bytes());
        }
    } else if width == 8 {
        for (dst, &e) in bytes[..n * 8].chunks_exact_mut(8).zip(&eos_ids[..n]) {
            dst.copy_from_slice(&i64::from(e).to_le_bytes());
        }
    } else {
        return None;
    }
    Some(bytes)
}

#[inline]
fn encode_prompt_histogram_bytes(row_usize: usize, fill: i64, prompt: &[u32]) -> Option<Vec<u8>> {
    let nbytes = row_usize.checked_mul(4)?;
    let fill_i32 = fill as i32;
    if fill_i32 == 0 || fill_i32 == -1 {
        // `vec![0u8; nbytes]` lowers directly to `alloc_zeroed` (`calloc`),
        // avoiding 126 minor page faults on DSV4.1's 517 KiB vocabulary row
        // when `prompt` is empty or sparse; `vec![0xFFu8; nbytes]` lowers
        // directly to SIMD `memset`.
        let mut bytes = if fill_i32 == 0 {
            vec![0u8; nbytes]
        } else {
            vec![0xFFu8; nbytes]
        };
        let (chunks, _) = bytes.as_chunks_mut::<4>();
        for &t in prompt {
            if let Some(slot) = chunks.get_mut(t as usize) {
                *slot = i32::from_le_bytes(*slot).wrapping_add(1).to_le_bytes();
            }
        }
        return Some(bytes);
    }
    let mut counts = vec![fill_i32.to_le_bytes(); row_usize];
    for &t in prompt {
        if let Some(v) = counts.get_mut(t as usize) {
            *v = i32::from_le_bytes(*v).wrapping_add(1).to_le_bytes();
        }
    }
    Some(counts.into_flattened())
}

#[inline]
fn encode_single_live_state_rows_bytes(
    row_usize: usize,
    occupied: u64,
    state_slot: i64,
) -> Option<Vec<u8>> {
    let nbytes = row_usize.checked_mul(8)?;
    let mut bytes = vec![0u8; nbytes];
    let live_cols = (occupied as usize).min(row_usize);
    for (c, dst) in bytes[..live_cols * 8].chunks_exact_mut(8).enumerate() {
        let v = state_slot + c as i64;
        dst.copy_from_slice(&v.to_le_bytes());
    }
    Some(bytes)
}

/// Cached runtime detection of x86_64 AVX2 (Zen 3+ safe, no AVX-512).
#[cfg(target_arch = "x86_64")]
#[inline]
fn has_avx2_stage() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering};
    // 0 = uninitialized, 1 = absent, 2 = present
    static AVX2_STATE: AtomicU8 = AtomicU8::new(0);
    match AVX2_STATE.load(Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => {
            let detected = std::is_x86_feature_detected!("avx2");
            AVX2_STATE.store(if detected { 2 } else { 1 }, Ordering::Relaxed);
            detected
        }
    }
}

/// Returns `true` iff every word in `words` is zero, using 128 B/iter 4×-unrolled
/// runtime-dispatched AVX2 (`_mm256_or_si256` + `_mm256_testz_si256`) on x86_64.
#[inline]
pub(super) fn words_all_zero(words: &[u32]) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if words.len() >= 8 && has_avx2_stage() {
            // SAFETY: `has_avx2_stage()` confirmed AVX2 support at runtime; the
            // helper only reads within `words`.
            return unsafe { words_all_zero_avx2(words) };
        }
    }
    words.iter().all(|&w| w == 0)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn words_all_zero_avx2(words: &[u32]) -> bool {
    use std::arch::x86_64::{__m256i, _mm256_loadu_si256, _mm256_or_si256, _mm256_testz_si256};

    let mut ptr = words.as_ptr();
    let mut rem = words.len();
    while rem >= 32 {
        // SAFETY: `rem >= 32`, so `ptr..ptr+32` (128 bytes) is valid for unaligned loads.
        let (v0, v1, v2, v3) = unsafe {
            (
                _mm256_loadu_si256(ptr.cast::<__m256i>()),
                _mm256_loadu_si256(ptr.add(8).cast::<__m256i>()),
                _mm256_loadu_si256(ptr.add(16).cast::<__m256i>()),
                _mm256_loadu_si256(ptr.add(24).cast::<__m256i>()),
            )
        };
        let acc = _mm256_or_si256(_mm256_or_si256(v0, v1), _mm256_or_si256(v2, v3));
        if _mm256_testz_si256(acc, acc) == 0 {
            return false;
        }
        // SAFETY: Advancing by 32 stays within or one-past `words`.
        ptr = unsafe { ptr.add(32) };
        rem -= 32;
    }
    while rem >= 8 {
        // SAFETY: `rem >= 8`, so `ptr..ptr+8` (32 bytes) is valid for an unaligned load.
        let v = unsafe { _mm256_loadu_si256(ptr.cast::<__m256i>()) };
        if _mm256_testz_si256(v, v) == 0 {
            return false;
        }
        // SAFETY: Advancing by 8 stays within or one-past `words`.
        ptr = unsafe { ptr.add(8) };
        rem -= 8;
    }
    words[words.len() - rem..].iter().all(|&w| w == 0)
}

#[inline]
fn write_u32s_le_uninit(dst: &mut [MaybeUninit<u8>], src: &[u32]) {
    debug_assert_eq!(dst.len(), src.len() * 4);
    if src.is_empty() {
        return;
    }
    #[cfg(target_endian = "little")]
    {
        // SAFETY: On little-endian targets `u32` has identical byte order to LE
        // bytes; `dst.len() == src.len() * 4` and `MaybeUninit<u8>` matches `u8`.
        unsafe {
            std::ptr::copy_nonoverlapping(
                src.as_ptr().cast::<u8>(),
                dst.as_mut_ptr().cast::<u8>(),
                dst.len(),
            );
        }
    }
    #[cfg(not(target_endian = "little"))]
    {
        for (slot, &w) in dst.chunks_exact_mut(4).zip(src) {
            let b = w.to_le_bytes();
            // SAFETY: `slot.len() == 4` and `MaybeUninit<u8>` matches `u8`.
            unsafe {
                std::ptr::copy_nonoverlapping(b.as_ptr(), slot.as_mut_ptr().cast::<u8>(), 4);
            }
        }
    }
}

#[inline]
fn write_i32s_le_uninit(dst: &mut [MaybeUninit<u8>], src: &[i32]) {
    debug_assert_eq!(dst.len(), src.len() * 4);
    if src.is_empty() {
        return;
    }
    #[cfg(target_endian = "little")]
    {
        // SAFETY: On little-endian targets `i32` has identical byte order to LE
        // bytes; `dst.len() == src.len() * 4` and `MaybeUninit<u8>` matches `u8`.
        unsafe {
            std::ptr::copy_nonoverlapping(
                src.as_ptr().cast::<u8>(),
                dst.as_mut_ptr().cast::<u8>(),
                dst.len(),
            );
        }
    }
    #[cfg(not(target_endian = "little"))]
    {
        for (slot, &v) in dst.chunks_exact_mut(4).zip(src) {
            let b = v.to_le_bytes();
            // SAFETY: `slot.len() == 4` and `MaybeUninit<u8>` matches `u8`.
            unsafe {
                std::ptr::copy_nonoverlapping(b.as_ptr(), slot.as_mut_ptr().cast::<u8>(), 4);
            }
        }
    }
}

#[inline]
fn write_i32s_le_slice(dst: &mut [u8], src: &[i32]) {
    debug_assert_eq!(dst.len(), src.len() * 4);
    if src.is_empty() {
        return;
    }
    #[cfg(target_endian = "little")]
    {
        // SAFETY: On little-endian targets `i32` matches LE byte order and
        // `dst.len() == src.len() * 4`.
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr().cast::<u8>(), dst.as_mut_ptr(), dst.len());
        }
    }
    #[cfg(not(target_endian = "little"))]
    {
        for (slot, &v) in dst.chunks_exact_mut(4).zip(src) {
            slot.copy_from_slice(&v.to_le_bytes());
        }
    }
}

#[inline]
pub(super) fn encode_u32s_le_bytes(words: &[u32]) -> Vec<u8> {
    let nbytes = words.len() * 4;
    let mut out = Vec::with_capacity(nbytes);
    write_u32s_le_uninit(&mut out.spare_capacity_mut()[..nbytes], words);
    // SAFETY: `write_u32s_le_uninit` initialized all `nbytes` bytes.
    unsafe {
        out.set_len(nbytes);
    }
    out
}

#[inline]
pub(super) fn encode_i32s_le_bytes(vals: &[i32]) -> Vec<u8> {
    let nbytes = vals.len() * 4;
    let mut out = Vec::with_capacity(nbytes);
    write_i32s_le_uninit(&mut out.spare_capacity_mut()[..nbytes], vals);
    // SAFETY: `write_i32s_le_uninit` initialized all `nbytes` bytes.
    unsafe {
        out.set_len(nbytes);
    }
    out
}

#[inline]
fn write_le_i64_uninit(dst: &mut [MaybeUninit<u8>], val: i64) {
    let bytes = val.to_le_bytes();
    // SAFETY: `dst.len() >= 8` is guaranteed by `chunks_exact_mut(8)`.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst.as_mut_ptr().cast::<u8>(), 8);
    }
}

#[inline]
fn write_le_i32_uninit(dst: &mut [MaybeUninit<u8>], val: i32) {
    let bytes = val.to_le_bytes();
    // SAFETY: `dst.len() >= 4` is guaranteed by `chunks_exact_mut(4)`.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst.as_mut_ptr().cast::<u8>(), 4);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn widen_u32_to_i64_le_avx2(dst: &mut [MaybeUninit<u8>], tokens: &[u32]) {
    use std::arch::x86_64::{
        __m128i, __m256i, _mm256_cvtepu32_epi64, _mm256_storeu_si256, _mm_loadu_si128,
    };

    debug_assert_eq!(dst.len(), tokens.len() * 8);
    let mut src = tokens.as_ptr();
    let mut out = dst.as_mut_ptr().cast::<u8>();
    let mut rem = tokens.len();
    while rem >= 8 {
        // SAFETY: `rem >= 8` guarantees 32 bytes readable from `src` and 64 bytes
        // writable at `out`. `_mm256_cvtepu32_epi64` zero-extends each `u32`
        // identically to `i64::from(u32)`.
        unsafe {
            let lo = _mm_loadu_si128(src.cast::<__m128i>());
            let hi = _mm_loadu_si128(src.add(4).cast::<__m128i>());
            let w0 = _mm256_cvtepu32_epi64(lo);
            let w1 = _mm256_cvtepu32_epi64(hi);
            _mm256_storeu_si256(out.cast::<__m256i>(), w0);
            _mm256_storeu_si256(out.add(32).cast::<__m256i>(), w1);
            src = src.add(8);
            out = out.add(64);
        }
        rem -= 8;
    }
    if rem >= 4 {
        // SAFETY: `rem >= 4` guarantees 16 bytes readable from `src` and 32 bytes writable at `out`.
        unsafe {
            let lo = _mm_loadu_si128(src.cast::<__m128i>());
            let w0 = _mm256_cvtepu32_epi64(lo);
            _mm256_storeu_si256(out.cast::<__m256i>(), w0);
        }
        rem -= 4;
    }
    let done = tokens.len() - rem;
    for (slot, &t) in dst[done * 8..].chunks_exact_mut(8).zip(&tokens[done..]) {
        write_le_i64_uninit(slot, i64::from(t));
    }
}

#[inline]
fn write_u32s_as_i64_le_uninit(dst: &mut [MaybeUninit<u8>], tokens: &[u32]) {
    debug_assert_eq!(dst.len(), tokens.len() * 8);
    #[cfg(target_arch = "x86_64")]
    {
        if tokens.len() >= 4 && has_avx2_stage() {
            // SAFETY: `has_avx2_stage()` confirmed AVX2 support at runtime;
            // `dst.len() == tokens.len() * 8`.
            unsafe {
                widen_u32_to_i64_le_avx2(dst, tokens);
            }
            return;
        }
    }
    for (slot, &t) in dst.chunks_exact_mut(8).zip(tokens) {
        write_le_i64_uninit(slot, i64::from(t));
    }
}

#[inline]
fn fill_ramp_i64_scalar(dst: &mut [MaybeUninit<u8>], base: i64, count: usize, axes: usize) {
    debug_assert_eq!(dst.len(), count * axes * 8);
    if axes == 1 {
        for (k, chunk) in dst.chunks_exact_mut(8).enumerate() {
            write_le_i64_uninit(chunk, base.wrapping_add(k as i64));
        }
    } else if axes == 3 {
        for (k, chunk) in dst.chunks_exact_mut(24).enumerate() {
            let le = base.wrapping_add(k as i64).to_le_bytes();
            let mut triple = [0u8; 24];
            triple[0..8].copy_from_slice(&le);
            triple[8..16].copy_from_slice(&le);
            triple[16..24].copy_from_slice(&le);
            // SAFETY: `chunk.len() == 24` and `MaybeUninit<u8>` matches `u8`.
            unsafe {
                std::ptr::copy_nonoverlapping(triple.as_ptr(), chunk.as_mut_ptr().cast::<u8>(), 24);
            }
        }
    } else {
        let stride = axes * 8;
        for (k, token_slice) in dst.chunks_exact_mut(stride).enumerate() {
            let v = base.wrapping_add(k as i64);
            for axis_slot in token_slice.chunks_exact_mut(8) {
                write_le_i64_uninit(axis_slot, v);
            }
        }
    }
}

#[inline]
fn fill_ramp_i32_scalar(dst: &mut [MaybeUninit<u8>], base: i32, count: usize, axes: usize) {
    debug_assert_eq!(dst.len(), count * axes * 4);
    if axes == 1 {
        for (k, chunk) in dst.chunks_exact_mut(4).enumerate() {
            write_le_i32_uninit(chunk, base.wrapping_add(k as i32));
        }
    } else if axes == 3 {
        for (k, chunk) in dst.chunks_exact_mut(12).enumerate() {
            let le = base.wrapping_add(k as i32).to_le_bytes();
            let mut triple = [0u8; 12];
            triple[0..4].copy_from_slice(&le);
            triple[4..8].copy_from_slice(&le);
            triple[8..12].copy_from_slice(&le);
            // SAFETY: `chunk.len() == 12` and `MaybeUninit<u8>` matches `u8`.
            unsafe {
                std::ptr::copy_nonoverlapping(triple.as_ptr(), chunk.as_mut_ptr().cast::<u8>(), 12);
            }
        }
    } else {
        let stride = axes * 4;
        for (k, token_slice) in dst.chunks_exact_mut(stride).enumerate() {
            let v = base.wrapping_add(k as i32);
            for axis_slot in token_slice.chunks_exact_mut(4) {
                write_le_i32_uninit(axis_slot, v);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fill_ramp_i64_axis1_avx2(dst: &mut [MaybeUninit<u8>], base: i64, count: usize) {
    use std::arch::x86_64::{
        __m256i, _mm256_add_epi64, _mm256_set1_epi64x, _mm256_setr_epi64x, _mm256_storeu_si256,
    };

    debug_assert_eq!(dst.len(), count * 8);
    let vecs = count / 4;
    let mut cur = _mm256_setr_epi64x(
        base,
        base.wrapping_add(1),
        base.wrapping_add(2),
        base.wrapping_add(3),
    );
    let step = _mm256_set1_epi64x(4);
    let mut out = dst.as_mut_ptr().cast::<u8>();
    for _ in 0..vecs {
        // SAFETY: `vecs * 32 <= dst.len()`, so `out` is valid for an unaligned 32B store.
        unsafe {
            _mm256_storeu_si256(out.cast::<__m256i>(), cur);
            out = out.add(32);
        }
        cur = _mm256_add_epi64(cur, step);
    }
    let done = vecs * 4;
    if done < count {
        fill_ramp_i64_scalar(
            &mut dst[done * 8..],
            base.wrapping_add(done as i64),
            count - done,
            1,
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fill_ramp_i64_axis3_avx2(dst: &mut [MaybeUninit<u8>], base: i64, count: usize) {
    use std::arch::x86_64::{
        __m256i, _mm256_add_epi64, _mm256_permute4x64_epi64, _mm256_set1_epi64x,
        _mm256_setr_epi64x, _mm256_storeu_si256,
    };

    debug_assert_eq!(dst.len(), count * 24);
    let quads = count / 4;
    let mut cur = _mm256_setr_epi64x(
        base,
        base.wrapping_add(1),
        base.wrapping_add(2),
        base.wrapping_add(3),
    );
    let step = _mm256_set1_epi64x(4);
    let mut out = dst.as_mut_ptr().cast::<u8>();
    for _ in 0..quads {
        // Expand [a, b, c, d] -> [a,a,a,b], [b,b,c,c], [c,d,d,d] (96 bytes = 12 x i64).
        let v0 = _mm256_permute4x64_epi64::<0x40>(cur);
        let v1 = _mm256_permute4x64_epi64::<0xA5>(cur);
        let v2 = _mm256_permute4x64_epi64::<0xFE>(cur);
        // SAFETY: `quads * 96 <= dst.len()`, so `out..out+96` is valid for three unaligned 32B stores.
        unsafe {
            _mm256_storeu_si256(out.cast::<__m256i>(), v0);
            _mm256_storeu_si256(out.add(32).cast::<__m256i>(), v1);
            _mm256_storeu_si256(out.add(64).cast::<__m256i>(), v2);
            out = out.add(96);
        }
        cur = _mm256_add_epi64(cur, step);
    }
    let done = quads * 4;
    if done < count {
        fill_ramp_i64_scalar(
            &mut dst[done * 24..],
            base.wrapping_add(done as i64),
            count - done,
            3,
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fill_ramp_i32_axis1_avx2(dst: &mut [MaybeUninit<u8>], base: i32, count: usize) {
    use std::arch::x86_64::{
        __m256i, _mm256_add_epi32, _mm256_set1_epi32, _mm256_setr_epi32, _mm256_storeu_si256,
    };

    debug_assert_eq!(dst.len(), count * 4);
    let vecs = count / 8;
    let mut cur = _mm256_setr_epi32(
        base,
        base.wrapping_add(1),
        base.wrapping_add(2),
        base.wrapping_add(3),
        base.wrapping_add(4),
        base.wrapping_add(5),
        base.wrapping_add(6),
        base.wrapping_add(7),
    );
    let step = _mm256_set1_epi32(8);
    let mut out = dst.as_mut_ptr().cast::<u8>();
    for _ in 0..vecs {
        // SAFETY: `vecs * 32 <= dst.len()`, so `out` is valid for an unaligned 32B store.
        unsafe {
            _mm256_storeu_si256(out.cast::<__m256i>(), cur);
            out = out.add(32);
        }
        cur = _mm256_add_epi32(cur, step);
    }
    let done = vecs * 8;
    if done < count {
        fill_ramp_i32_scalar(
            &mut dst[done * 4..],
            base.wrapping_add(done as i32),
            count - done,
            1,
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fill_ramp_i32_axis3_avx2(dst: &mut [MaybeUninit<u8>], base: i32, count: usize) {
    use std::arch::x86_64::{
        __m256i, _mm256_add_epi32, _mm256_permutevar8x32_epi32, _mm256_set1_epi32,
        _mm256_setr_epi32, _mm256_storeu_si256,
    };

    debug_assert_eq!(dst.len(), count * 12);
    let octs = count / 8;
    let mut cur = _mm256_setr_epi32(
        base,
        base.wrapping_add(1),
        base.wrapping_add(2),
        base.wrapping_add(3),
        base.wrapping_add(4),
        base.wrapping_add(5),
        base.wrapping_add(6),
        base.wrapping_add(7),
    );
    let step = _mm256_set1_epi32(8);
    let idx0 = _mm256_setr_epi32(0, 0, 0, 1, 1, 1, 2, 2);
    let idx1 = _mm256_setr_epi32(2, 3, 3, 3, 4, 4, 4, 5);
    let idx2 = _mm256_setr_epi32(5, 5, 6, 6, 6, 7, 7, 7);
    let mut out = dst.as_mut_ptr().cast::<u8>();
    for _ in 0..octs {
        // Expand 8 x i32 -> 24 x i32 (96 bytes) via three cross-lane VPERMD permutes.
        let v0 = _mm256_permutevar8x32_epi32(cur, idx0);
        let v1 = _mm256_permutevar8x32_epi32(cur, idx1);
        let v2 = _mm256_permutevar8x32_epi32(cur, idx2);
        // SAFETY: `octs * 96 <= dst.len()`, so `out..out+96` is valid for three unaligned 32B stores.
        unsafe {
            _mm256_storeu_si256(out.cast::<__m256i>(), v0);
            _mm256_storeu_si256(out.add(32).cast::<__m256i>(), v1);
            _mm256_storeu_si256(out.add(64).cast::<__m256i>(), v2);
            out = out.add(96);
        }
        cur = _mm256_add_epi32(cur, step);
    }
    let done = octs * 8;
    if done < count {
        fill_ramp_i32_scalar(
            &mut dst[done * 12..],
            base.wrapping_add(done as i32),
            count - done,
            3,
        );
    }
}

#[inline]
fn fill_ramp_uninit(
    dst: &mut [MaybeUninit<u8>],
    base: i64,
    count: usize,
    axes: usize,
    width: u64,
    use_avx2: bool,
) {
    if count == 0 {
        return;
    }
    if width == 8 {
        #[cfg(target_arch = "x86_64")]
        if use_avx2 && count >= 4 {
            if axes == 3 {
                // SAFETY: `use_avx2` verified AVX2 support at runtime; `dst.len() == count * 24`.
                unsafe { fill_ramp_i64_axis3_avx2(dst, base, count) };
                return;
            }
            if axes == 1 {
                // SAFETY: `use_avx2` verified AVX2 support at runtime; `dst.len() == count * 8`.
                unsafe { fill_ramp_i64_axis1_avx2(dst, base, count) };
                return;
            }
        }
        let _ = use_avx2;
        fill_ramp_i64_scalar(dst, base, count, axes);
    } else {
        let base32 = base as i32;
        #[cfg(target_arch = "x86_64")]
        if use_avx2 && count >= 8 {
            if axes == 3 {
                // SAFETY: `use_avx2` verified AVX2 support at runtime; `dst.len() == count * 12`.
                unsafe { fill_ramp_i32_axis3_avx2(dst, base32, count) };
                return;
            }
            if axes == 1 {
                // SAFETY: `use_avx2` verified AVX2 support at runtime; `dst.len() == count * 4`.
                unsafe { fill_ramp_i32_axis1_avx2(dst, base32, count) };
                return;
            }
        }
        let _ = use_avx2;
        fill_ramp_i32_scalar(dst, base32, count, axes);
    }
}

#[inline]
fn encode_single_dense_page_table_bytes(
    pages: &[i32],
    page_offset: usize,
    fill: i64,
) -> Option<Vec<u8>> {
    if page_offset == 0 {
        let _ = pages.len().checked_mul(4)?;
        return Some(encode_i32s_le_bytes(pages));
    }
    let slots = pages.len().checked_add(page_offset)?;
    let nbytes = slots.checked_mul(4)?;
    let prefix_bytes = page_offset * 4;
    let mut out = Vec::with_capacity(nbytes);
    {
        let spare = &mut out.spare_capacity_mut()[..nbytes];
        let (prefix, tail) = spare.split_at_mut(prefix_bytes);
        if fill == 0 {
            // SAFETY: `prefix` is valid for writes of `prefix_bytes` bytes.
            unsafe { std::ptr::write_bytes(prefix.as_mut_ptr(), 0x00, prefix_bytes) };
        } else if fill == -1 {
            // SAFETY: `prefix` is valid for writes of `prefix_bytes` bytes.
            unsafe { std::ptr::write_bytes(prefix.as_mut_ptr(), 0xFF, prefix_bytes) };
        } else {
            let pat = fill as i32;
            for slot in prefix.chunks_exact_mut(4) {
                write_le_i32_uninit(slot, pat);
            }
        }
        write_i32s_le_uninit(tail, pages);
    }
    // SAFETY: Both `prefix` and `tail` (covering `0..nbytes`) are fully initialized.
    unsafe {
        out.set_len(nbytes);
    }
    Some(out)
}

#[inline]
fn encode_single_prompt_tokens_bytes(tokens: &[u32], width: u64) -> Vec<u8> {
    if width == 4 {
        encode_u32s_le_bytes(tokens)
    } else {
        let nbytes = tokens.len() * 8;
        let mut out = Vec::with_capacity(nbytes);
        write_u32s_as_i64_le_uninit(&mut out.spare_capacity_mut()[..nbytes], tokens);
        // SAFETY: `write_u32s_as_i64_le_uninit` initialized all `nbytes` bytes.
        unsafe {
            out.set_len(nbytes);
        }
        out
    }
}

#[inline]
fn encode_batched_prompt_tokens_bytes(
    lanes: &[Lane<'_>],
    total_tokens: usize,
    width: u64,
) -> Option<Vec<u8>> {
    let nbytes = total_tokens.checked_mul(width as usize)?;
    let mut out = Vec::with_capacity(nbytes);
    {
        let spare = &mut out.spare_capacity_mut()[..nbytes];
        let mut off = 0usize;
        if width == 4 {
            for l in lanes {
                let len = l.tokens.len() * 4;
                write_u32s_le_uninit(&mut spare[off..off + len], l.tokens);
                off += len;
            }
        } else {
            for l in lanes {
                let len = l.tokens.len() * 8;
                write_u32s_as_i64_le_uninit(&mut spare[off..off + len], l.tokens);
                off += len;
            }
        }
        debug_assert_eq!(off, nbytes);
    }
    // SAFETY: Every lane's slice in `0..nbytes` was initialized (`sum(tokens.len()) == total_tokens`).
    unsafe {
        out.set_len(nbytes);
    }
    Some(out)
}

#[inline]
fn encode_single_prompt_positions_3axis_bytes(
    n: usize,
    start_pos: i64,
    width: u64,
) -> Option<Vec<u8>> {
    let nbytes = n.checked_mul(3)?.checked_mul(width as usize)?;
    let mut out = Vec::with_capacity(nbytes);
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = has_avx2_stage();
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2 = false;
    fill_ramp_uninit(
        &mut out.spare_capacity_mut()[..nbytes],
        start_pos,
        n,
        3,
        width,
        use_avx2,
    );
    // SAFETY: `fill_ramp_uninit` initialized all `nbytes` bytes.
    unsafe {
        out.set_len(nbytes);
    }
    Some(out)
}

#[inline]
fn encode_batched_prompt_positions_bytes(
    lanes: &[Lane<'_>],
    total_tokens: usize,
    axes: usize,
    width: u64,
) -> Option<Vec<u8>> {
    let total_elems = total_tokens.checked_mul(axes)?;
    let nbytes = total_elems.checked_mul(width as usize)?;
    let token_bytes = axes * (width as usize);
    let mut out = Vec::with_capacity(nbytes);
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = (axes == 1 || axes == 3) && has_avx2_stage();
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2 = false;
    {
        let spare = &mut out.spare_capacity_mut()[..nbytes];
        let mut off = 0usize;
        for l in lanes {
            let count = l.tokens.len();
            let len = count * token_bytes;
            fill_ramp_uninit(
                &mut spare[off..off + len],
                l.consumed,
                count,
                axes,
                width,
                use_avx2,
            );
            off += len;
        }
        debug_assert_eq!(off, nbytes);
    }
    // SAFETY: Every lane's slice in `0..nbytes` was initialized (`sum(tokens.len()) == total_tokens`).
    unsafe {
        out.set_len(nbytes);
    }
    Some(out)
}

/// Encode `lanes.len()` per-lane scalar values (width 4 or 8) followed by
/// `out_rows - lanes.len()` padding entries directly into little-endian bytes.
/// Uses bulk uniform fills (`0x00` / `0xFF`) for zero-live and padded tails.
#[inline]
fn encode_submission_scalar_bytes(
    width: u64,
    lanes: &[Lane<'_>],
    out_rows: usize,
    padding: i64,
    mut value_of: impl FnMut(&Lane<'_>) -> i64,
) -> Option<Vec<u8>> {
    let w = width as usize;
    let nbytes = out_rows.checked_mul(w)?;
    let live_n = lanes.len();
    if live_n == 0 {
        return Some(match padding {
            0 => vec![0x00u8; nbytes],
            -1 => vec![0xFFu8; nbytes],
            _ => {
                let mut bytes = Vec::with_capacity(nbytes);
                if width == 8 {
                    let pat = padding.to_le_bytes();
                    for _ in 0..out_rows {
                        bytes.extend_from_slice(&pat);
                    }
                } else {
                    let pat = (padding as i32).to_le_bytes();
                    for _ in 0..out_rows {
                        bytes.extend_from_slice(&pat);
                    }
                }
                bytes
            }
        });
    }
    let mut bytes = if live_n < out_rows && padding == -1 {
        vec![0xFFu8; nbytes]
    } else {
        vec![0x00u8; nbytes]
    };
    let (live_dst, pad_dst) = bytes.split_at_mut(live_n * w);
    if width == 8 {
        for (slot, lane) in live_dst.chunks_exact_mut(8).zip(lanes) {
            slot.copy_from_slice(&value_of(lane).to_le_bytes());
        }
        if !pad_dst.is_empty() && !matches!(padding, 0 | -1) {
            let pat = padding.to_le_bytes();
            for slot in pad_dst.chunks_exact_mut(8) {
                slot.copy_from_slice(&pat);
            }
        }
    } else {
        for (slot, lane) in live_dst.chunks_exact_mut(4).zip(lanes) {
            slot.copy_from_slice(&(value_of(lane) as i32).to_le_bytes());
        }
        if !pad_dst.is_empty() && !matches!(padding, 0 | -1) {
            let pat = (padding as i32).to_le_bytes();
            for slot in pad_dst.chunks_exact_mut(4) {
                slot.copy_from_slice(&pat);
            }
        }
    }
    Some(bytes)
}

/// Encode an unconstrained `GrammarEnabled` buffer (`width` 1, 4, or 8):
/// element 0 is `0`, remaining elements `1..total_elems` are `padding`.
#[inline]
fn encode_unconstrained_grammar_enabled_bytes(
    width: u64,
    total_elems: usize,
    padding: i64,
) -> Option<Vec<u8>> {
    let w = width as usize;
    let nbytes = total_elems.checked_mul(w)?;
    if padding == 0 {
        return Some(vec![0x00u8; nbytes]);
    }
    if padding == -1 {
        let mut bytes = vec![0xFFu8; nbytes];
        if bytes.len() >= w {
            bytes[..w].fill(0);
        }
        return Some(bytes);
    }
    let mut bytes = Vec::with_capacity(nbytes);
    for idx in 0..total_elems {
        let v = if idx == 0 { 0 } else { padding };
        match width {
            8 => bytes.extend_from_slice(&v.to_le_bytes()),
            4 => bytes.extend_from_slice(&(v as i32).to_le_bytes()),
            1 => bytes.push(v as u8),
            _ => return None,
        }
    }
    Some(bytes)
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
        // Text-only packed prefill carries no images; stage the sentinel
        // `ctx.feature_slot` (`-1`) for every active submission row instead of
        // leaving lanes `1..N` at the buffer's padding value.
        ImageFeatureSlot => Some(vec![ctx.feature_slot; lanes.len()]),
        EosCount => Some(lanes.iter().map(|l| l.eos_count as i64).collect()),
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
    // prefill page table keeps the pre-#367 extent (`count + page_offset`) so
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
            let l = layout_ref(ctx, cached_layout);
            for (k, v) in l.right.iter().enumerate() {
                put(k, *v);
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
                // the GPU-confirmed path staged it before #367.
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

    #[test]
    fn zero_live_dp_ep_submission_stages_zero_live_rows_padded_slots_and_preserves_request_rows() {
        let mk_buf = |name: &str, dtype: &str, shape: Vec<u64>, cap: u64, off: u64| BufferBinding {
            name: name.to_string(),
            device: Some("device-0".to_string()),
            offset: Some(off),
            capacity: cap,
            dtype: dtype.to_string(),
            shape,
            arena_selector: None,
        };
        let plan = LoadPlan {
            reservations: Vec::new(),
            allocations: vec![Allocation {
                name: "device-0".into(),
                va: 0x2_0000_0000,
                size: 8192,
                declared: 8192,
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
            scheduler_buffers: 8,
            buffers: vec![
                mk_buf("live_rows", "int32", vec![1], 4, 0),
                mk_buf("row_slot_ids", "int32", vec![4], 16, 64),
                mk_buf("sample_enabled", "int32", vec![4], 16, 128),
                mk_buf("query_lengths", "int32", vec![4], 16, 192),
                mk_buf("speculative_prefix_limits", "int32", vec![4], 16, 256),
                mk_buf("token_ids", "int32", vec![1024], 4096, 512),
                mk_buf("request_state_rows", "int64", vec![4, 8], 256, 4608),
                mk_buf("submission_sequence", "int64", vec![1], 8, 5120),
            ],
            violations: Vec::new(),
            notes: Vec::new(),
        };
        let contract = GraphContract {
            name: "packed-speculative4x8-drafts7-tokens8".to_string(),
            kind: SPECULATIVE_KIND,
            pending_token: None,
            state_rows_per_request: 8,
            draft_cursor_lag: None,
            inputs: vec![
                ContractInput {
                    name: "live_rows".into(),
                    tensor: None,
                    source: ValueSource::LiveRows as u64,
                    indexing: indexing::SCALAR,
                    padding: 0,
                    value_offset: 0,
                },
                ContractInput {
                    name: "row_slot_ids".into(),
                    tensor: None,
                    source: ValueSource::RequestSlot as u64,
                    indexing: indexing::SUBMISSION_ROW,
                    padding: -1,
                    value_offset: 0,
                },
                ContractInput {
                    name: "sample_enabled".into(),
                    tensor: None,
                    source: ValueSource::SampleEnabled as u64,
                    indexing: indexing::SUBMISSION_ROW,
                    padding: 0,
                    value_offset: 0,
                },
                ContractInput {
                    name: "query_lengths".into(),
                    tensor: None,
                    source: ValueSource::QueryLength as u64,
                    indexing: indexing::SUBMISSION_ROW,
                    padding: 0,
                    value_offset: 0,
                },
                ContractInput {
                    name: "speculative_prefix_limits".into(),
                    tensor: None,
                    source: ValueSource::PromptToken as u64,
                    indexing: indexing::SUBMISSION_ROW,
                    padding: 0,
                    value_offset: 0,
                },
                ContractInput {
                    name: "token_ids".into(),
                    tensor: None,
                    source: ValueSource::PromptToken as u64,
                    indexing: indexing::PACKED_TOKEN,
                    padding: 0,
                    value_offset: 0,
                },
                ContractInput {
                    name: "request_state_rows".into(),
                    tensor: None,
                    source: ValueSource::LiveStateRows as u64,
                    indexing: indexing::REQUEST_ROW,
                    padding: 0,
                    value_offset: 0,
                },
                ContractInput {
                    name: "submission_sequence".into(),
                    tensor: None,
                    source: ValueSource::Constant as u64,
                    indexing: indexing::SCALAR,
                    padding: 0,
                    value_offset: 0,
                },
            ],
        };
        let sampling = crate::stage::Sampling::default();
        let ctx = StageCtx {
            slot: -1,
            generation: 0,
            seq: 42,
            tokens: &[],
            prompt: &[],
            positions_start: 0,
            consumed: 0,
            snapshot_consumed: 0,
            pending: 0,
            pages: &[],
            state_slot: 0,
            execution_rows: 8,
            snapshot_slot: 0,
            prefix_slot: 0,
            concurrency: 4,
            lanes: &[],
            compact_request_rows: false,
            padded_submission_rows: true,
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
            sampling: &sampling,
            max_new_tokens: 1,
            eos_ids: &[],
            eos_count: 0,
            sample: false,
            grammar: None,
        };
        let planned = plan_graph(&contract, &plan, &ctx, 0);
        assert!(
            planned.skipped.is_empty(),
            "zero-live DP-EP staging must not skip inputs: {:?}",
            planned.skipped
        );
        let find_i32s = |name: &str| -> Vec<i32> {
            let w = planned
                .writes
                .iter()
                .find(|w| w.buffer == name)
                .unwrap_or_else(|| panic!("missing write for {name}"));
            w.data
                .as_ref()
                .unwrap()
                .chunks_exact(4)
                .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
                .collect()
        };
        assert_eq!(find_i32s("live_rows"), vec![0]);
        assert_eq!(find_i32s("row_slot_ids"), vec![-1, -1, -1, -1]);
        assert_eq!(find_i32s("sample_enabled"), vec![0, 0, 0, 0]);
        assert_eq!(find_i32s("query_lengths"), vec![0, 0, 0, 0]);
        assert_eq!(find_i32s("speculative_prefix_limits"), vec![0, 0, 0, 0]);
        assert!(
            !planned
                .writes
                .iter()
                .any(|w| w.buffer == "request_state_rows"),
            "zero-live submission must never overwrite active REQUEST_ROW slots"
        );
    }

    #[test]
    fn avx2_stage_encoders_and_zero_mask_match_scalar_across_edge_lengths() {
        // 1) words_all_zero across 0..=137 words with single non-zero bit at every offset.
        for len in [0usize, 1, 7, 8, 9, 15, 16, 31, 32, 33, 63, 64, 65, 137] {
            let mut buf = vec![0u32; len];
            assert!(words_all_zero(&buf), "all-zero len={len}");
            for pos in 0..len {
                for bit in [1u32, 1u32 << 15, 1u32 << 31] {
                    buf[pos] = bit;
                    assert!(!words_all_zero(&buf), "len={len} pos={pos} bit={bit:#x}");
                }
                buf[pos] = 0;
            }
        }

        // 2) Single & batched prompt token encoders (width 4 & 8), including high-bit u32 values.
        for len in [0usize, 1, 3, 4, 5, 7, 8, 9, 15, 16, 33, 129] {
            let tokens: Vec<u32> = (0..len)
                .map(|i| {
                    if i % 5 == 0 {
                        0x8000_0000u32.wrapping_add(i as u32 * 997)
                    } else {
                        (i as u32).wrapping_mul(131_542_391) ^ 0x55AA_1234
                    }
                })
                .collect();
            let want4: Vec<u8> = tokens
                .iter()
                .flat_map(|&t| (t as i32).to_le_bytes())
                .collect();
            let want8: Vec<u8> = tokens
                .iter()
                .flat_map(|&t| i64::from(t).to_le_bytes())
                .collect();
            assert_eq!(encode_single_prompt_tokens_bytes(&tokens, 4), want4);
            assert_eq!(encode_single_prompt_tokens_bytes(&tokens, 8), want8);
        }

        // 3) Single 3-axis mRoPE positions (width 4 & 8) across lengths & negative start_pos.
        for len in [0usize, 1, 3, 4, 5, 7, 8, 9, 15, 16, 31, 32, 33, 65] {
            for start_pos in [-7i64, 0, 127, 65_535] {
                let want8: Vec<u8> = (0..len)
                    .flat_map(|k| {
                        let le = start_pos.wrapping_add(k as i64).to_le_bytes();
                        [le, le, le].into_iter().flatten()
                    })
                    .collect();
                let want4: Vec<u8> = (0..len)
                    .flat_map(|k| {
                        let le = (start_pos.wrapping_add(k as i64) as i32).to_le_bytes();
                        [le, le, le].into_iter().flatten()
                    })
                    .collect();
                assert_eq!(
                    encode_single_prompt_positions_3axis_bytes(len, start_pos, 8).unwrap(),
                    want8
                );
                assert_eq!(
                    encode_single_prompt_positions_3axis_bytes(len, start_pos, 4).unwrap(),
                    want4
                );
            }
        }

        // 4) Batched prompt tokens + batched prompt positions (axes 1, 2, 3; width 4 & 8).
        let t0: Vec<u32> = (0..13).map(|i| 100 + i).collect();
        let t1: Vec<u32> = (0..37).map(|i| 0xFFFF_FF00 + i).collect();
        let t2: Vec<u32> = vec![42];
        let pages = [1i32, 2];
        fn mk_lane<'a>(slot: i64, consumed: i64, tokens: &'a [u32], pages: &'a [i32]) -> Lane<'a> {
            Lane {
                slot,
                generation: 1,
                consumed,
                pending: 0,
                tokens,
                pages,
                state_slot: slot,
                seed: 0,
                top_k: 0,
                sample: false,
                eos_count: 0,
            }
        }
        let lanes = [
            mk_lane(0, 5, &t0, &pages),
            mk_lane(1, 1024, &t1, &pages),
            mk_lane(2, -3, &t2, &pages),
        ];
        let total = t0.len() + t1.len() + t2.len();
        for width in [4u64, 8] {
            let want_toks: Vec<u8> = lanes
                .iter()
                .flat_map(|l| l.tokens.iter())
                .flat_map(|&t| {
                    if width == 4 {
                        (t as i32).to_le_bytes().to_vec()
                    } else {
                        i64::from(t).to_le_bytes().to_vec()
                    }
                })
                .collect();
            assert_eq!(
                encode_batched_prompt_tokens_bytes(&lanes, total, width).unwrap(),
                want_toks
            );
            for axes in [1usize, 2, 3] {
                let want_pos: Vec<u8> = lanes
                    .iter()
                    .flat_map(|l| {
                        (0..l.tokens.len()).flat_map(move |k| {
                            let v = l.consumed.wrapping_add(k as i64);
                            let bytes = if width == 4 {
                                (v as i32).to_le_bytes().to_vec()
                            } else {
                                v.to_le_bytes().to_vec()
                            };
                            std::iter::repeat_n(bytes, axes).flatten()
                        })
                    })
                    .collect();
                assert_eq!(
                    encode_batched_prompt_positions_bytes(&lanes, total, axes, width).unwrap(),
                    want_pos,
                    "axes={axes} width={width}"
                );
            }
        }

        // 5) Dense page table encoding with page_offset 0 and > 0 and fills 0, -1, 77.
        let pg = [10i32, -1, 4096, 7, 99];
        for page_offset in [0usize, 3] {
            for fill in [0i64, -1, 77] {
                let mut want = Vec::new();
                for _ in 0..page_offset {
                    want.extend_from_slice(&(fill as i32).to_le_bytes());
                }
                for &p in &pg {
                    want.extend_from_slice(&p.to_le_bytes());
                }
                assert_eq!(
                    encode_single_dense_page_table_bytes(&pg, page_offset, fill).unwrap(),
                    want
                );
            }
        }
    }

    #[test]
    #[ignore = "CPU A/B microbenchmark for stage_contract AVX2 positions, token widening, and zero-mask scan"]
    fn bench_stage_contract_avx2_encoders() {
        // 4,096-token chunked prefill (96 KiB 3-axis i64 positions, 32 KiB i64 tokens)
        // stays below glibc's 128 KiB mmap threshold so allocator page faults don't
        // swamp CPU encoding time; also measure the 993 KiB grammar zero-mask scan.
        let n_pos = 4_096usize;
        let tokens: Vec<u32> = (0..n_pos as u32).map(|i| i.wrapping_mul(37) ^ 17).collect();
        // 248,320-bit grammar mask = 7,760 u32 words (31,040 B) and 993 KiB (254,208 words).
        let zero_mask = vec![0u32; 254_208];

        let pos_iters = 4_000u32;
        let tok_iters = 8_000u32;
        let mask_iters = 2_000u32;

        // 1) 3-axis i64 mRoPE positions (4K tokens = 96 KiB): AVX2 vs scalar triple collect.
        let mut last_new = Vec::new();
        let mut last_old = Vec::new();
        for _ in 0..100 {
            last_new =
                encode_single_prompt_positions_3axis_bytes(std::hint::black_box(n_pos), 128, 8)
                    .unwrap();
        }
        let mut pos_new_ns = 0.0f64;
        let mut pos_old_ns = 0.0f64;
        for _ in 0..pos_iters {
            let t0 = std::time::Instant::now();
            last_new =
                encode_single_prompt_positions_3axis_bytes(std::hint::black_box(n_pos), 128, 8)
                    .unwrap();
            std::hint::black_box(last_new.as_ptr());
            pos_new_ns += t0.elapsed().as_secs_f64() * 1e9;

            let t1 = std::time::Instant::now();
            let n = std::hint::black_box(n_pos);
            last_old = (0..n)
                .map(|k| {
                    let le = (128i64 + k as i64).to_le_bytes();
                    let mut triple = [0u8; 24];
                    triple[0..8].copy_from_slice(&le);
                    triple[8..16].copy_from_slice(&le);
                    triple[16..24].copy_from_slice(&le);
                    triple
                })
                .collect::<Vec<[u8; 24]>>()
                .into_flattened();
            std::hint::black_box(last_old.as_ptr());
            pos_old_ns += t1.elapsed().as_secs_f64() * 1e9;
        }
        let pos_new_us = pos_new_ns / (1e3 * f64::from(pos_iters));
        let pos_old_us = pos_old_ns / (1e3 * f64::from(pos_iters));
        assert_eq!(last_new, last_old);

        // 2) u32 -> i64 token widening (4K tokens = 32 KiB): AVX2 vs scalar collect.
        for _ in 0..100 {
            last_new = encode_single_prompt_tokens_bytes(std::hint::black_box(&tokens), 8);
        }
        let mut tok_new_ns = 0.0f64;
        let mut tok_old_ns = 0.0f64;
        for _ in 0..tok_iters {
            let t2 = std::time::Instant::now();
            last_new = encode_single_prompt_tokens_bytes(std::hint::black_box(&tokens), 8);
            std::hint::black_box(last_new.as_ptr());
            tok_new_ns += t2.elapsed().as_secs_f64() * 1e9;

            let t3 = std::time::Instant::now();
            last_old = std::hint::black_box(&tokens)
                .iter()
                .map(|&t| i64::from(t).to_le_bytes())
                .collect::<Vec<[u8; 8]>>()
                .into_flattened();
            std::hint::black_box(last_old.as_ptr());
            tok_old_ns += t3.elapsed().as_secs_f64() * 1e9;
        }
        let tok_new_us = tok_new_ns / (1e3 * f64::from(tok_iters));
        let tok_old_us = tok_old_ns / (1e3 * f64::from(tok_iters));
        assert_eq!(last_new, last_old);

        // 3) All-zero grammar mask scan (993 KiB): 128 B/iter AVX2 vs scalar iter().all().
        let t4 = std::time::Instant::now();
        for _ in 0..mask_iters {
            assert!(words_all_zero(std::hint::black_box(&zero_mask)));
        }
        let mask_new_us = t4.elapsed().as_secs_f64() * 1e6 / f64::from(mask_iters);

        let t5 = std::time::Instant::now();
        for _ in 0..mask_iters {
            assert!(std::hint::black_box(&zero_mask).iter().all(|&w| w == 0));
        }
        let mask_old_us = t5.elapsed().as_secs_f64() * 1e6 / f64::from(mask_iters);

        eprintln!(
            "BENCH_STAGE_CONTRACT pos4k_old_us={pos_old_us:.2} pos4k_new_us={pos_new_us:.2} pos_speedup={:.2}x | tok4k_old_us={tok_old_us:.2} tok4k_new_us={tok_new_us:.2} tok_speedup={:.2}x | mask993k_old_us={mask_old_us:.1} mask993k_new_us={mask_new_us:.1} mask_speedup={:.2}x",
            pos_old_us / pos_new_us,
            tok_old_us / tok_new_us,
            mask_old_us / mask_new_us
        );
    }
}
