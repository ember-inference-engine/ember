//! The typed refusals and bind diagnostics the logits-gather selection returns;
//! moved out of `logits_gather.rs` unchanged.
use super::*;
/// Why a site keeps the package's gather. A typed refusal is logged, never
/// fatal: the old path is always the fallback, and a refusal on one site does
/// not stop the other site from claiming. A graph this switch does not cover
/// (a non-`decodeN` name, or a speculative graph whose target rows exceed the
/// published region and whose draft site does not claim) returns `Ok(None)`
/// instead and is still named in the boot line.
///
/// A refusal names the record that caused it. The boot line is the only
/// evidence a package's foreign shape leaves, so the detail is printed rather
/// than summarized: the next boot either claims the site or reports the one
/// argument that still differs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Refusal {
    /// The target site's row count is outside the target region: a dense
    /// `decodeN` width above [`MAX_ROWS`], or a speculative `P` above the
    /// published capacity (whose draft site is decided on its own).
    NoRows,
    /// More than one node at one site has that site's hot output shape. The
    /// other site is still decided on its own.
    Ambiguous(usize),
    /// A candidate's ABI, batch or shard shape is not the frozen one.
    BadAbi(usize),
    /// No candidate has the frozen shard layout; the first such node is
    /// described, including any later node that has the layout but too few
    /// consumers to be the hot gather.
    ForeignLayout(ForeignLayout),
    /// A record other than a whole 8-byte row/shard slice argument, a bind
    /// side inside the gathered tensor or a covering destination references
    /// the old gathered buffer. Rewriting only those would leave a stale
    /// reader or writer, so the graph keeps the package node.
    StaleReference(StaleRef),
    /// A bind that overlaps the old gathered tensor cannot move by one offset:
    /// it starts before the tensor, only a destination may cover it, or the
    /// destination's tail would reach past the fast buffer.
    BindOutside(BindOutside),
    /// A record left in place names bytes past the gathered tensor that a
    /// covering bind's destination writes. The bind moves whole to the fast
    /// buffer, so those package bytes are no longer written and the record
    /// would read memory the fast path never touches.
    BindTail(BindTail),
    /// A bind side lies inside both sites' old gathered tensors, so two plans
    /// would relocate it to different fast buffers. The graph keeps both
    /// package nodes.
    SplitBind(SplitBind),
    /// A `Record::Edge` precedes a non-edge record, so `graph.records` indexes
    /// and the builder's non-edge ordinals differ. Every [`Plan`] entry names a
    /// record, so no plan built on this graph would be applied to the record it
    /// names.
    InterleavedEdges,
}

/// The first gather node whose shard is not the frozen layout, with the `i32`
/// arguments the ABI parsed and the later node that *does* have the layout, if
/// any. A later node is only reported when its consumer set was too small to
/// claim, because a claimable one would have won the selection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ForeignLayout {
    pub(crate) index: usize,
    pub(crate) batch: u32,
    pub(crate) local_heads: u32,
    pub(crate) packs_per_head: u32,
    pub(crate) slot_delta: u32,
    /// The shard width this site's kernel writes (8,080 target, 4,040 draft).
    pub(crate) expected_packs: u32,
    /// One gathered row of the expected layout, in bytes.
    pub(crate) expected_row_bytes: u64,
    /// `(record index, whole-word consumer count)` of the first later
    /// `AllGatherHeadsLaunch` at this row count with the frozen shard layout.
    pub(crate) later: Option<(usize, usize)>,
    /// Sorted, deduplicated batches of the graph's other
    /// `AllGatherHeadsLaunch` nodes. A row-count mismatch skips a node without
    /// a refusal, so this census is the only way the boot line can say whether
    /// the graph carries a full-width gather at some other launch width.
    pub(crate) other_batches: Vec<u32>,
}

impl ForeignLayout {
    fn describe(&self) -> String {
        let packs = u64::from(self.local_heads) * u64::from(self.packs_per_head);
        let shard = packs * 16;
        let later = match self.later {
            Some((index, consumers)) => {
                format!("a later node {index} has it but only {consumers} whole-word consumer(s)")
            }
            None => "no later claimable AllGatherHeads node at this row count has it".to_string(),
        };
        let census = if self.other_batches.is_empty() {
            "it is the graph's only AllGatherHeadsLaunch".to_string()
        } else {
            format!(
                "the graph's other AllGatherHeadsLaunch nodes are at batch {:?}",
                self.other_batches
            )
        };
        format!(
            "gather node {} is (batch {}, local_heads {}, packs_per_head {}, slot_delta {}) = \
             {packs} uint4/row = {shard} B per rank, {} B across {} ranks, not the \
             {}-pack four-rank shard layout this site's kernel writes ({} B/row); {later}; \
             {census}",
            self.index,
            self.batch,
            self.local_heads,
            self.packs_per_head,
            self.slot_delta,
            shard * WORLD as u64,
            WORLD,
            self.expected_packs,
            self.expected_row_bytes
        )
    }
}

/// A bind that overlaps the old gathered tensor but cannot move by one offset.
///
/// A contained range relocates by one delta (see [`BindRelocation`]), and so
/// does a destination that covers the tensor: the fast region holds the whole
/// range. A range that starts before the tensor, a destination whose tail
/// would pass the fast region's end, and a source that runs past the gathered
/// end have no mirrored bytes, so the graph keeps the package node for that
/// site.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct BindOutside {
    /// Record index of the bind.
    pub(crate) index: usize,
    /// `bind src` or `bind dst`.
    pub(crate) kind: &'static str,
    /// `start - out` when the range starts inside the gathered tensor, `None`
    /// when it starts before it.
    pub(crate) offset: Option<u64>,
    /// The record's `size`, in bytes.
    pub(crate) size: u64,
    /// The gathered tensor's byte length.
    pub(crate) gathered: u64,
    /// The fast region's capacity: the session's target capacity for a target
    /// plan, [`DRAFT_BYTES`] for a draft one.
    pub(crate) capacity: u64,
    /// Why the range cannot move by one offset.
    pub(crate) cause: BindOutsideCause,
}

/// Why a bind range that overlaps the gathered tensor does not relocate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BindOutsideCause {
    /// The range starts before the gathered tensor: the bytes before `out`
    /// have no home in the fast buffer.
    StartsBefore,
    /// A destination covers the gathered tensor, but its tail would reach
    /// past the site's fast-region capacity.
    PastFastBuffer,
    /// Only a destination may cover the gathered tensor: a source range that
    /// runs past its end would read bytes the fast buffer does not mirror.
    SourcePastEnd,
}

impl BindOutside {
    fn describe(&self) -> String {
        let at = match self.offset {
            Some(offset) => format!("at out+{offset} B"),
            None => "starting before the gathered tensor".to_string(),
        };
        let why = match self.cause {
            BindOutsideCause::StartsBefore => {
                "a single-offset relocation would need bytes before the fast buffer".to_string()
            }
            BindOutsideCause::PastFastBuffer => format!(
                "its relocated range would end at out+{} B, past the fast buffer's {} B",
                self.offset.unwrap_or(0).saturating_add(self.size),
                self.capacity
            ),
            BindOutsideCause::SourcePastEnd => {
                "only a destination may cover the gathered tensor; a source range past its end \
                 would read package bytes the fast buffer does not mirror"
                    .to_string()
            }
        };
        format!(
            "record {} ({} {at}, {} B) overlaps the old gathered tensor ({} B) but is not \
             relocatable: {why}",
            self.index, self.kind, self.size, self.gathered
        )
    }
}

/// A record that names bytes past the gathered tensor that a covering bind's
/// destination writes.
///
/// The covering bind moves whole to the fast buffer, so the package addresses
/// in `[out + gathered, start + size)` are no longer written. A record left in
/// place that names one of them would read stale package memory, so the graph
/// keeps the package node.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct BindTail {
    /// Record index of the covering bind.
    pub(crate) bind: usize,
    /// The bind destination's start, as an offset from `out`.
    pub(crate) offset: u64,
    /// The bind destination's `size`, in bytes.
    pub(crate) size: u64,
    /// The gathered tensor's byte length.
    pub(crate) gathered: u64,
    /// The record that names the tail.
    pub(crate) reference: StaleRef,
}

impl BindTail {
    fn describe(&self) -> String {
        format!(
            "record {} (bind dst at out+{} B, {} B) covers the old gathered tensor ({} B), but \
             record {} ({}) names bytes past the gathered end; relocating the bind would leave \
             that record on package memory the fast path never writes",
            self.bind,
            self.offset,
            self.size,
            self.gathered,
            self.reference.index,
            self.reference.describe()
        )
    }
}

/// A record that references the old gathered buffer in a form the builder
/// cannot rewrite, with the detail that identifies it: the record kind, and
/// for a node its catalogue function, argument index and byte offset from the
/// old output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct StaleRef {
    pub(crate) index: usize,
    /// `node`, `node slot`, `memset`, `meta`, `event wait`, `bind src` or
    /// `bind dst`. A bind overlapping the gathered tensor itself relocates or
    /// refuses [`Refusal::BindOutside`], never this; a bind kind appears only
    /// as the record that names a covering bind's tail ([`BindTail`]).
    pub(crate) kind: &'static str,
    /// The node's catalogue function, when the record is a node.
    pub(crate) function: Option<String>,
    /// The argument index, when the reference is one node argument.
    pub(crate) arg: Option<usize>,
    /// `value - out` when the reference resolves to an address at or after
    /// `out`: inside the old gathered buffer, or in a covering bind's tail.
    pub(crate) offset: Option<u64>,
}

impl StaleRef {
    fn describe(&self) -> String {
        let mut detail = match &self.function {
            Some(function) => format!("{} \"{function}\"", self.kind),
            None => self.kind.to_string(),
        };
        if let Some(arg) = self.arg {
            detail.push_str(&format!(" arg {arg}"));
        }
        if let Some(offset) = self.offset {
            detail.push_str(&format!(" at out+{offset} B"));
        }
        detail
    }
}

impl Refusal {
    /// Whether this refusal outweighs an earlier skip.
    ///
    /// A record met while scanning a candidate that passed every structural
    /// gate is the blocker that matters; a `ForeignLayout` or `BadAbi` from a
    /// node that was skipped describes a node that is not the hot gather, and
    /// must not mask it.
    pub(super) fn overrides_skip(&self) -> bool {
        match self {
            Refusal::StaleReference(_) | Refusal::BindOutside(_) | Refusal::BindTail(_) => true,
            Refusal::NoRows
            | Refusal::Ambiguous(_)
            | Refusal::BadAbi(_)
            | Refusal::ForeignLayout(_)
            | Refusal::SplitBind(_)
            | Refusal::InterleavedEdges => false,
        }
    }

    pub(crate) fn reason(&self) -> String {
        match self {
            Refusal::NoRows => format!(
                "the graph's target row count is outside the fast buffer (a dense decode width \
                 above {MAX_ROWS}, or a speculative packed width above the published capacity \
                 or the kernel's {MAX_TARGET_ROWS}-row limit)"
            ),
            Refusal::Ambiguous(n) => {
                format!("{n} gather nodes have a multi-consumer output; refusing to guess")
            }
            Refusal::BadAbi(node) => format!(
                "gather node {node} is not the 38-argument 4-rank logits ABI or exceeds the buffer"
            ),
            Refusal::ForeignLayout(layout) => layout.describe(),
            Refusal::StaleReference(stale) => format!(
                "record {} ({}) references the old gathered buffer outside a whole 8-byte row or \
                 shard slice argument and outside a relocatable bind range; refusing a \
                 half-converted graph",
                stale.index,
                stale.describe()
            ),
            Refusal::BindOutside(bind) => bind.describe(),
            Refusal::BindTail(tail) => tail.describe(),
            Refusal::SplitBind(bind) => format!(
                "record {} ({}) lies inside both sites' old gathered tensors; each plan would \
                 relocate it to a different fast buffer, so both sites keep the package node",
                bind.index, bind.kind
            ),
            Refusal::InterleavedEdges => {
                "the graph's edge records are not trailing, so a record's index in the graph is \
                 not the builder's record ordinal; refusing a plan whose entries could name the \
                 wrong record"
                    .into()
            }
        }
    }
}
