//! A faster logits all-gather for a vocabulary-sharded LM head.
//!
//! The DSV41 `decodeN` graphs end with a b12x `AllGatherHeadsLaunch` (node
//! 1582 in `decode32`) that gathers four `[rows, 32320]` FP32 shards into the
//! `[rows, 129280]` logits buffer the sampler reads. On the measured host that
//! call is 8.74 ms at 32 rows while the link moves the same 24.82 MB at
//! 28 GB/s. The kernel is a pure copy: each rank's shard is written at a fixed
//! column range, so the gathered tensor is a byte concatenation and no
//! arithmetic can change.
//!
//! This module replaces that node with four one-destination copy launches and
//! one cross-rank rendezvous. The split matters: a single kernel that stores
//! into several distinct peer devices at once collapses to ~1.3 GB/s on this
//! platform, while one destination per launch reaches ~22 GB/s. Four launches
//! plus the rendezvous move the same bytes in ~1.07 ms at 32 rows
//! (`tools/logits-gather/check.cu` is the standalone bit-exact check).
//!
//! Ordinary stores into a peer's buffer at the owner's VA are used, not a
//! second mapping: `Cuda::map_at` creates the physical allocation and
//! `Cuda::set_access` grants every rank's device, so a kernel on rank `r` can
//! write rank `s`'s buffer at rank `s`'s VA. Each region's four output buffers
//! are allocated once at boot, one per rank, and published through the
//! same-process `RankWorld`; the 128-B tail past each region holds its
//! rendezvous counters and its verification mismatch word.
//!
//! A site uses the fast chain only when one node has the 38-argument gather
//! ABI, its batch equals that site's declared row count,
//! its shard is the site's frozen four-rank layout, and its output is read by
//! the nodes that consume the hot gather. For a dense `decodeN` graph the
//! target row count is the width in its name; for a
//! `speculative{B}x{W}`/`packed-speculative{B}x{W}-drafts{D}-tokens{P}` graph
//! it is the aggregate target-row capacity `P`. A speculative graph has a
//! second site as well: the DSpark proposal head at batch `D` (the name's
//! `-drafts{D}`, or `W - 1` for the rectangular form) whose shard is the
//! 4,040-pack half layout. The target verification head (`P` rows, 8,080
//! packs, FP32) and the draft proposal head (`D` rows, 4,040 packs) differ in
//! batch, shard layout and output tensor, so each is selected on its own and
//! each has its own peer-visible region. The 1-row sampling broadcast has one
//! consumer and keeps its own kernel.
//!
//! A consumer may name a row or a rank shard of the old output rather than its
//! base (`out + k * 517,120`, `out + k * 129,280`); the fast region mirrors the
//! gathered tensor byte for byte, so such a whole 8-byte argument is relocated
//! at the same offset, not treated as a stale reference. A `Record::Bind` is
//! addressed by device name, so it cannot be rewritten as an argument: instead
//! a bind whose resolved destination range starts inside a site's gathered
//! tensor is re-pointed at the same offset in that site's fast region (the
//! plan carries the absolute addresses) and its whole range moves with it. The
//! measured `tokens2..7` target bind does cover the target tensor:
//! 4,136,960 B = 8 x 517,120 B at `out+0` — the whole 8-row logits capacity —
//! while the width's gathered tensor is only its own rows. The fast region
//! holds that whole range, so a relocated consumer that reads past the gathered
//! rows still sees the package bytes; because those bytes are no longer written
//! at the package address, a record that names them refuses as
//! [`Refusal::BindTail`]. A bind that starts before the tensor refuses as
//! [`Refusal::BindOutside`], as does a destination whose relocated range would
//! pass the site's capacity and a source that runs past the gathered end (the
//! fast region has no reason to mirror a source's tail). A bind's two sides can
//! land in the two sites' old gathered tensors (its destination in one, its
//! source in the other): each side is relocated by the plan whose tensor
//! contains it, and the builder applies both sides of the record. A side that
//! lies inside both old outputs means they overlap in the package, where no
//! single relocation is exact; that graph refuses as [`Refusal::SplitBind`] and
//! both sites keep the package node. A second
//! `AllGatherHeadsLaunch` at a site's batch whose shard is a different layout
//! is skipped while the scan continues for that site's hot gather, so a decoy
//! cannot veto it; it is reported only when no node has the site's frozen
//! layout, and the report names every other launch width the graph carries.
//!
//! The two regions never alias. The shared target region holds the dense
//! capacity, [`MAX_ROWS`] gathered rows. Each rank publishes its logical
//! capacity, not the rounded mapping, so ranks that disagree fall back. The
//! draft site writes into a second 2,068,480-B
//! region; a rank that cannot map it publishes `None` and only the draft site
//! keeps the package node.
//! `EMBER_LOGITS_VERIFY=1` adds the package gather and a compare kernel after
//! each claimed chain, so both sites are checked against their own package
//! gathers and the summed mismatch word covers both.
//!
//! These are capabilities, not outcomes. The SPEC-GATHER-5 receipt measured
//! the covering target bind (4,136,960 B at `out+0` in `tokens2..7`), and
//! tokens7's record 184 is the draft site's measured shape: batch 7, 505
//! local heads x 8 packs = 4,040 uint4/row = 64,640 B per rank = 258,560 B
//! across four ranks, exactly half the 517,120-B FP32 target row. The next
//! boot's claim lines count the sites independently: one target line and one
//! draft line per packed graph, or a refusal naming the record that blocked
//! that site.
//!
//! Everything the chain does not cover — a foreign head layout, a row count
//! outside the region, a speculative graph whose target rows exceed the
//! region's published capacity (only its target site), an unaligned pointer
//! into the old output, a bind that
//! starts before the gathered tensor or would pass the region's end, a bind
//! side inside both sites' old outputs, a record that names a covering bind's
//! tail, a graph whose edge records are not trailing, a missing fast module —
//! keeps the package node **for that site**. One boot line names each declared
//! `decodeN`/speculative graph and the path it took; each claimed site prints
//! its own claim line, each refused site prints the record that caused it
//! (kind, catalogue function, argument, offset, or a bind's extent), and a
//! peer-buffer publication failure of the target region is a boot error, never
//! a per-rank fallback.

use std::collections::HashMap;

use ember_core::graph::{CompactGraph, CompactNode, CompactRecord, EventWait};
use ember_core::{Bind, CatalogRow, Graph, Memset, Node, Record};

mod refusal;
/// `EMBER_TRACE_REPEAT_LOGITS`: the default-off per-token target-row receipt.
pub(crate) mod repeat_logits;
pub(crate) use refusal::*;

/// Reserved module name in the session's module table.
pub(crate) const MODULE: &str = "ember-logits-gather";
/// One-destination copy entry point.
pub(crate) const DST_KERNEL: &str = "ember_logits_gather_dst";
/// Cross-rank rendezvous entry point.
pub(crate) const RENDEZVOUS_KERNEL: &str = "ember_logits_gather_rendezvous";
/// Verification-only comparison against the package gather's old output.
pub(crate) const COMPARE_KERNEL: &str = "ember_logits_gather_compare";

/// PTX image, regenerated by `tools/logits-gather/build-ptx.sh`.
const PTX: &str = include_str!("logits_gather.ptx");

/// The kernel image as a NUL-terminated C string for `cuModuleLoadData`.
pub(crate) fn image() -> Vec<u8> {
    let mut bytes = PTX.as_bytes().to_vec();
    bytes.push(0);
    bytes
}

/// Widest dense `decodeN` graph the target site claims: `decode32`, four
/// ranks, 32320 FP32 per shard.
pub(crate) const MAX_ROWS: u32 = 32;
/// Widest target-row count the copy and compare kernels can address.
///
/// Both kernels walk a `uint32` index in a grid-stride loop, so the gathered
/// `uint4` count plus one full grid step must fit. [`select`] never scans or
/// launches a graph above it, and [`MAX_BYTES`] never sizes a region for one.
pub(crate) const MAX_TARGET_ROWS: u32 = ((u32::MAX as u64 - DST_GRID[0] * DST_BLOCK[0])
    / (WORLD as u64 * EXPECTED_LOCAL_PACKS as u64)) as u32;
/// World size the kernel ABI is fixed to.
pub(crate) const WORLD: usize = 4;
/// One `decode32` gathered row in bytes: 129280 FP32.
pub(crate) const WORLD_ROW_BYTES: u64 = 517_120;
/// The frozen per-rank shard layout the kernel's destination slot arithmetic
/// assumes: 1,010 local heads x 8 packs of `uint4` per row = 32,320 FP32. A
/// package whose gather names a different `local_heads * packs_per_head` lays
/// its shards out differently and must keep the package kernel.
pub(crate) const EXPECTED_LOCAL_PACKS: u32 = 8_080;
/// The target region's capacity, and the offset of its counter area:
/// [`MAX_ROWS`] gathered rows. A wider target graph keeps the package gather.
pub(crate) const MAX_BYTES: u64 = MAX_ROWS as u64 * WORLD_ROW_BYTES;
/// Four 32-bit rendezvous counters live at the end of each rank's buffer.
pub(crate) const SIGNAL_BYTES: u64 = 64;
/// Bytes reserved past a gathered region: the four counters, the 32-bit
/// verification mismatch word after them, and slack for the boot zeroing. The
/// mapped extent must cover all of it: [`map_region`] clears this whole tail.
pub(crate) const TAIL_BYTES: u64 = SIGNAL_BYTES + 64;
/// The draft site's per-rank shard: 505 local heads x 8 packs = 4,040
/// `uint4` = 64,640 B, exactly half the target head layout. The DSpark
/// proposal head gathers `drafts` such rows into a second, independent region.
pub(crate) const DRAFT_LOCAL_PACKS: u32 = 4_040;
/// One draft row's per-rank shard in bytes (4,040 `uint4` = 64,640 B).
pub(crate) const DRAFT_ROW_BYTES: u64 = DRAFT_LOCAL_PACKS as u64 * 16;
/// One gathered draft row across four ranks: 4 x 64,640 B = 258,560 B,
/// exactly half the target's 517,120-B row.
pub(crate) const DRAFT_WORLD_ROW_BYTES: u64 = WORLD as u64 * DRAFT_ROW_BYTES;
/// The largest draft row count the custom gather kernel replaces (`D <= 8`).
/// Wider packed graphs (`drafts > DRAFT_MAX_ROWS`) safely fall back to the
/// package's `AllGatherHeadsLaunch`, avoiding extra peer VRAM on `D = 7`
/// packages.
pub(crate) const DRAFT_MAX_ROWS: u32 = 8;
/// Largest draft gathered tensor, and the offset of its counter area:
/// 8 rows x 258,560 B = 2,068,480 B (under 2 MiB).
pub(crate) const DRAFT_BYTES: u64 = DRAFT_MAX_ROWS as u64 * DRAFT_WORLD_ROW_BYTES;

/// Which of a graph's head gathers a plan replaces.
///
/// A packed speculative graph carries two `AllGatherHeadsLaunch` nodes: the
/// target verification head (`P` rows of the 8,080-pack FP32 logits shard,
/// the tensor the sampler reads) and the DSpark proposal head (`D` rows of the
/// 4,040-pack draft shard). They differ in batch, shard layout and dtype, so
/// each is a separate candidate with its own buffer and chain.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Site {
    /// The verification head, `P` target rows.
    Target,
    /// The DSpark proposal head, `D` drafted rows.
    Draft,
}

impl Site {
    /// The word the boot claim line and refusal lines carry.
    pub(crate) fn label(self) -> &'static str {
        match self {
            Site::Target => "target",
            Site::Draft => "draft",
        }
    }

    /// The frozen per-rank shard width this site's kernel writes.
    fn local_packs(self) -> u32 {
        match self {
            Site::Target => EXPECTED_LOCAL_PACKS,
            Site::Draft => DRAFT_LOCAL_PACKS,
        }
    }

    /// One gathered row across four ranks, in bytes.
    fn row_bytes(self) -> u64 {
        match self {
            Site::Target => WORLD_ROW_BYTES,
            Site::Draft => DRAFT_WORLD_ROW_BYTES,
        }
    }

    /// How many whole-word readers make a candidate the hot gather.
    ///
    /// A dense hot gather has four sampler-tail readers and the 1-row
    /// broadcast has one; at `decode1` the consumer count is the only
    /// discriminator. Above one row the batch already separates them, and a
    /// speculative verification tail may read the hot gather from one node.
    /// The draft head is separated by its own shard width, so one reader is
    /// enough; a zero-reader gather is never claimed.
    fn min_consumers(self, rows: u32, speculative: bool) -> usize {
        match self {
            Site::Draft => 1,
            Site::Target if speculative && rows > 1 => 1,
            Site::Target => 3,
        }
    }
}
/// The single-destination copy's grid and block. A launch per destination is
/// what avoids the concurrent-peer-store cliff; the grid only bounds the copy.
pub(crate) const DST_GRID: [u64; 3] = [64, 1, 1];
pub(crate) const DST_BLOCK: [u64; 3] = [256, 1, 1];
/// The rendezvous is one CTA because a launch contributes one counter.
pub(crate) const RENDEZVOUS_GRID: [u64; 3] = [1, 1, 1];
pub(crate) const RENDEZVOUS_BLOCK: [u64; 3] = [1, 1, 1];

/// Verification arm switch. An empty assignment (`EMBER_LOGITS_VERIFY=`) is
/// off; a boot script that always exports the name must not silently turn the
/// package gather back on.
#[inline]
pub(crate) fn verify_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("EMBER_LOGITS_VERIFY")
            .map(|value| {
                let value = value.trim();
                !value.is_empty() && value != "0"
            })
            .unwrap_or(false)
    })
}

/// One rank's peer-visible gathered buffer plus the world's VA table.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Buffer {
    /// This rank's buffer (equal to `peers[rank]`).
    pub(crate) local: u64,
    /// Every rank's buffer at its owner's VA, indexed by rank.
    pub(crate) peers: [u64; WORLD],
    pub(crate) rank: usize,
    /// The gathered region's capacity in bytes: [`MAX_BYTES`] for the target
    /// layout, [`DRAFT_BYTES`] for the draft one. The counters start past it
    /// at [`TAIL_BYTES`].
    pub(crate) bytes: u64,
}

impl Buffer {
    pub(crate) fn new(peers: [u64; WORLD], rank: usize, bytes: u64) -> Self {
        Self {
            local: peers[rank],
            peers,
            rank,
            bytes,
        }
    }

    /// The rendezvous counter of rank `rank`.
    fn signal(&self, rank: usize) -> u64 {
        self.peers[rank] + self.bytes
    }

    /// This rank's verification mismatch word, past the counters.
    fn verify(&self) -> u64 {
        self.local + self.bytes + SIGNAL_BYTES
    }
}

/// Both peer-visible regions a four-rank fast session publishes at boot.
///
/// The target region is the shared gathered-logits buffer, sized to the dense
/// capacity ([`MAX_BYTES`]). The draft region is
/// a second, independent 2,068,480 B allocation plus the 64 B counter area: it
/// must never alias the target region, or the two chains' rendezvous counters
/// and gathered rows would race. A rank that did not publish the draft region
/// leaves `draft` `None` and only the draft site keeps the package node; the
/// target site is unaffected.
///
/// `repeat` is the rank-0 `EMBER_TRACE_REPEAT_LOGITS` snapshot region. It is
/// `None` on every other rank and whenever the switch is off, so the default
/// boot carries no state and no extra device copy here.
#[derive(Debug)]
pub(crate) struct Buffers {
    pub(crate) target: Buffer,
    pub(crate) draft: Option<Buffer>,
    pub(crate) repeat: Option<repeat_logits::Trace>,
}

/// The node and consumer edits the builder applies.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Plan {
    /// Which head gather this plan replaces.
    pub(crate) site: Site,
    /// Record index of the gather node.
    pub(crate) index: usize,
    pub(crate) src: u64,
    pub(crate) local: u64,
    pub(crate) rows: u32,
    pub(crate) local_packs: u32,
    pub(crate) rank: u32,
    /// This site's `EMBER_LOGITS_VERIFY` mismatch word (past its counters).
    pub(crate) verify: u64,
    destinations: [u64; WORLD],
    signals: [u64; WORLD],
    /// `(record index, patched argument list)` for every node that read the
    /// old gathered buffer.
    pub(crate) consumers: Vec<(usize, Vec<Vec<u8>>)>,
    /// Every [`Record::Bind`] that reads or writes the old gathered buffer,
    /// with the side(s) re-pointed at the same offset in the fast buffer. A
    /// destination may cover the tensor and run past its end: its whole range
    /// moves, and [`Refusal::BindTail`] has already proved no record left in
    /// place names the bytes past the gathered end.
    pub(crate) binds: Vec<BindRelocation>,
}

/// The plans a covered graph takes, plus every site that kept the package
/// node.
///
/// Each site is decided independently: a packed graph may claim its target
/// gather, its draft gather, both, or neither. A site that does not claim
/// contributes one refusal, which the boot log prints with the site's name;
/// the other site's plan still applies.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Selection {
    /// Plans in site order (target first). At most one per site.
    pub(crate) plans: Vec<Plan>,
    /// Sites that kept the package node, in site order.
    pub(crate) refusals: Vec<(Site, Refusal)>,
}

impl Selection {
    /// Whether no site claimed.
    pub(crate) fn is_empty(&self) -> bool {
        self.plans.is_empty()
    }
}

/// One [`Record::Bind`] the builder re-points instead of lowering verbatim.
///
/// A bind addresses a device by name plus byte offset, and the fast buffer has
/// no name: the only way to relocate one is a resolved address. The addresses
/// below are absolute and already include the record's offset, so the builder
/// uses them in place of `va_named(name) + offset`; the record's own `size`
/// moves with the address, so a covering destination's tail rides along.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BindRelocation {
    /// Record index of the bind.
    pub(crate) index: usize,
    /// The relocated destination, when the bind writes the gathered buffer
    /// (or covers it and runs past its end).
    pub(crate) dst: Option<u64>,
    /// The relocated source, when the bind reads the gathered buffer. A
    /// source range must lie wholly inside it: the fast buffer mirrors the
    /// tensor, not the memory past it.
    pub(crate) src: Option<u64>,
}

impl Plan {
    /// Arguments of `ember_logits_gather_dst` for destination `destination`.
    pub(crate) fn dst_args(&self, destination: usize) -> Vec<Vec<u8>> {
        vec![
            self.src.to_le_bytes().to_vec(),
            self.destinations[destination].to_le_bytes().to_vec(),
            self.rows.to_le_bytes().to_vec(),
            self.local_packs.to_le_bytes().to_vec(),
            self.rank.to_le_bytes().to_vec(),
        ]
    }

    /// Arguments of `ember_logits_gather_rendezvous`.
    pub(crate) fn rendezvous_args(&self) -> Vec<Vec<u8>> {
        vec![
            self.signals[0].to_le_bytes().to_vec(),
            self.signals[1].to_le_bytes().to_vec(),
            self.signals[2].to_le_bytes().to_vec(),
            self.signals[3].to_le_bytes().to_vec(),
            self.rank.to_le_bytes().to_vec(),
        ]
    }
}

/// A bind side that lies inside both sites' old gathered tensors.
///
/// Each site's selector relocates a bind side that lies inside its own old
/// gathered output, so a side inside both means the two outputs overlap in the
/// package. The two plans would move it to different fast buffers and no
/// single relocation is exact, so the graph keeps both package nodes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SplitBind {
    /// Record index of the bind.
    pub(crate) index: usize,
    /// `bind dst` or `bind src`.
    pub(crate) kind: &'static str,
}

/// The complete relocation of bind record `index`, from every plan that moved
/// one of its sides.
///
/// [`relocated_references`] visits each plan's records independently, so a
/// bind whose destination lies inside one site's old gathered tensor and whose
/// source lies inside the other's is recorded by two plans, one side each. The
/// old outputs are different tensors, so each side belongs to one plan; the
/// builder applies both sides, or the unrelocated side keeps copying the
/// package address the claimed chain no longer writes.
pub(crate) fn relocated(plans: &[Plan], index: usize) -> BindRelocation {
    let mut relocation = BindRelocation {
        index,
        dst: None,
        src: None,
    };
    for plan in plans {
        let Some(entry) = plan.binds.iter().find(|entry| entry.index == index) else {
            continue;
        };
        relocation.dst = relocation.dst.or(entry.dst);
        relocation.src = relocation.src.or(entry.src);
    }
    relocation
}

/// A device allocation a [`Record::Bind`]/[`Record::Memset`] can name, resolved
/// to its base VA in this rank's directory. The selector only needs the base:
/// the builder adds the record's byte offset directly.
#[derive(Debug, Clone, Copy)]
pub(crate) struct DeviceRange<'a> {
    pub(crate) name: &'a str,
    pub(crate) va: u64,
}

/// The aggregate number of logits rows a graph's hot gather produces.
///
/// A dense `decodeN` graph names its row count directly. A speculative graph's
/// captured program verifies `P` target rows (`SpecGraph::packed`), not the
/// `B * W` token capacity: a packed program may reserve fewer rows than its
/// width. A name that is neither form declares no row count this chain can
/// claim.
fn gather_width(name: &str) -> Option<u32> {
    gather_widths(name).map(|(rows, _)| rows)
}

/// Both row counts a graph name declares: the target rows `P` and, for a
/// speculative name, the draft rows `D` (`None` when `D` is zero or the name
/// is dense). One `SpecGraph` parse serves both sites.
fn gather_widths(name: &str) -> Option<(u32, Option<u32>)> {
    if let Some(rows) = crate::decode_batch::graph_width(name) {
        return Some((rows, None));
    }
    if !ember_core::mtp::is_speculative_name(name) {
        return None;
    }
    let graph = ember_core::mtp::SpecGraph::from_name(name)?;
    let rows = u32::try_from(graph.packed).ok()?;
    let drafts = u32::try_from(graph.drafts)
        .ok()
        .filter(|drafts| *drafts > 0);
    Some((rows, drafts))
}

/// One site's selection inputs: its row count, frozen shard width, minimum
/// whole-word reader count and peer-visible buffer.
#[derive(Clone, Copy)]
struct Gate {
    site: Site,
    rows: u32,
    min_consumers: usize,
    buffer: Buffer,
}

/// One site's claim and refusal state while the graph's records are scanned.
struct Scan {
    gate: Gate,
    claims: Vec<Plan>,
    refusal: Option<Refusal>,
    /// The row count exceeds the fast region or [`MAX_TARGET_ROWS`]: no record
    /// is scanned for this site, and it reports [`Refusal::NoRows`] when the
    /// other site claims.
    capped: bool,
}

impl Scan {
    fn new(gate: Gate) -> Self {
        Self {
            gate,
            claims: Vec::new(),
            refusal: None,
            capped: false,
        }
    }

    /// Record a structural skip (a malformed ABI, a foreign shard layout).
    /// The first skip wins unless a specific refusal already outranks it.
    fn skip(&mut self, refusal: Refusal) {
        if !self.refusal.as_ref().is_some_and(Refusal::overrides_skip) {
            self.refusal.get_or_insert(refusal);
        }
    }

    /// Record a refusal from a candidate that passed every structural gate
    /// (a stale reference, a bind that cannot move, a covering bind's tail).
    /// The first specific refusal wins; a structural skip never masks it.
    fn specific(&mut self, refusal: Refusal) {
        if !self.refusal.as_ref().is_some_and(Refusal::overrides_skip) {
            self.refusal = Some(refusal);
        }
    }
}

/// Find each site's hot logits gather in `graph` and build its replacement
/// plan.
///
/// Returns `Ok(None)` for a graph the fast chain does not cover (a non-`decodeN`
/// graph, or a speculative graph whose target rows exceed the published target
/// region and whose draft site does not claim). A covered graph returns
/// `Ok(Some(Selection))`: the plans that claimed, plus one refusal per site
/// that kept the package node. `Err` is reserved for a graph-level refusal
/// that forbids every site (an interleaved edge, a bind side inside both
/// sites' old outputs, a dense row count outside the buffer) and for a covered
/// graph with no plan at all, where it names the first site's refusal.
///
/// A candidate that fails a structural gate is skipped rather than returned at
/// once, so a second `AllGatherHeadsLaunch` at the same batch with a foreign
/// shard layout cannot veto the hot gather that follows it; the first such
/// refusal is reported only if no candidate for that site survives.
/// Zero-allocation node view shared across [`Graph`] and [`CompactGraph`].
#[derive(Clone, Copy)]
enum NodeRef<'a> {
    Full(&'a Node),
    Compact(&'a CompactGraph, &'a CompactNode),
}

impl<'a> NodeRef<'a> {
    #[inline(always)]
    fn catalog(self) -> u64 {
        match self {
            Self::Full(n) => n.catalog,
            Self::Compact(_, n) => n.catalog,
        }
    }

    #[inline(always)]
    fn arg_count(self) -> usize {
        match self {
            Self::Full(n) => n.args.len(),
            Self::Compact(_, n) => n.arg_count as usize,
        }
    }

    #[inline(always)]
    fn arg(self, idx: usize) -> Option<&'a [u8]> {
        match self {
            Self::Full(n) => n.args.get(idx).map(Vec::as_slice),
            Self::Compact(g, n) => g.node_arg(n, idx),
        }
    }

    #[inline]
    fn find_arg_map<T>(self, mut f: impl FnMut(usize, &'a [u8]) -> Option<T>) -> Option<T> {
        match self {
            Self::Full(n) => n
                .args
                .iter()
                .enumerate()
                .find_map(|(i, a)| f(i, a.as_slice())),
            Self::Compact(g, n) => g.node_args(n).enumerate().find_map(|(i, a)| f(i, a)),
        }
    }

    #[inline]
    fn find_slot_blob_map<T>(self, mut f: impl FnMut(&'a [u8]) -> Option<T>) -> Option<T> {
        match self {
            Self::Full(n) => n.slots.iter().find_map(|s| f(&s.blob)),
            Self::Compact(g, n) => g.node_slots(n).find_map(|(_, b)| f(b)),
        }
    }

    fn patch_args(
        self,
        first_i: usize,
        first_delta: u64,
        replacement: u64,
        delta: impl Fn(&[u8]) -> Option<u64>,
    ) -> Vec<Vec<u8>> {
        match self {
            Self::Full(n) => {
                let mut args = n.args.clone();
                args[first_i].copy_from_slice(&replacement.wrapping_add(first_delta).to_le_bytes());
                for (i, arg) in n.args.iter().enumerate().skip(first_i + 1) {
                    if let Some(d) = delta(arg) {
                        args[i].copy_from_slice(&replacement.wrapping_add(d).to_le_bytes());
                    }
                }
                args
            }
            Self::Compact(g, n) => {
                let mut args = Vec::with_capacity(n.arg_count as usize);
                for (i, arg) in g.node_args(n).enumerate() {
                    if i == first_i {
                        args.push(replacement.wrapping_add(first_delta).to_le_bytes().to_vec());
                    } else if i > first_i {
                        if let Some(d) = delta(arg) {
                            args.push(replacement.wrapping_add(d).to_le_bytes().to_vec());
                        } else {
                            args.push(arg.to_vec());
                        }
                    } else {
                        args.push(arg.to_vec());
                    }
                }
                args
            }
        }
    }
}

enum GraphRecordRef<'a> {
    Node(NodeRef<'a>),
    Bind(&'a Bind),
    Memset(&'a Memset),
    Meta(&'a [u8]),
    EventWait(&'a EventWait),
    Edge,
}

trait GraphView {
    fn record_len(&self) -> usize;
    fn record_at(&self, index: usize) -> GraphRecordRef<'_>;
    fn edges_are_trailing(&self) -> bool;
}

impl GraphView for Graph {
    #[inline(always)]
    fn record_len(&self) -> usize {
        self.records.len()
    }

    #[inline(always)]
    fn record_at(&self, index: usize) -> GraphRecordRef<'_> {
        match &self.records[index] {
            Record::Node(n) => GraphRecordRef::Node(NodeRef::Full(n)),
            Record::Bind(b) => GraphRecordRef::Bind(b),
            Record::Memset(m) => GraphRecordRef::Memset(m),
            Record::Meta(blob) => GraphRecordRef::Meta(blob.as_slice()),
            Record::EventWait(w) => GraphRecordRef::EventWait(w),
            Record::Edge(_) => GraphRecordRef::Edge,
        }
    }

    fn edges_are_trailing(&self) -> bool {
        let first_edge = self
            .records
            .iter()
            .position(|record| matches!(record, Record::Edge(_)));
        let last_other = self
            .records
            .iter()
            .rposition(|record| !matches!(record, Record::Edge(_)));
        match (first_edge, last_other) {
            (Some(edge), Some(other)) => edge > other,
            _ => true,
        }
    }
}

impl GraphView for CompactGraph {
    #[inline(always)]
    fn record_len(&self) -> usize {
        self.records.len()
    }

    #[inline(always)]
    fn record_at(&self, index: usize) -> GraphRecordRef<'_> {
        match self.records[index] {
            CompactRecord::Node(idx) => {
                GraphRecordRef::Node(NodeRef::Compact(self, &self.nodes[idx as usize]))
            }
            CompactRecord::Bind(idx) => GraphRecordRef::Bind(&self.binds[idx as usize]),
            CompactRecord::Memset(idx) => GraphRecordRef::Memset(&self.memsets[idx as usize]),
            CompactRecord::Meta(idx) => GraphRecordRef::Meta(self.meta_bytes(idx)),
            CompactRecord::EventWait(idx) => {
                GraphRecordRef::EventWait(&self.event_waits[idx as usize])
            }
            CompactRecord::Edge(_) => GraphRecordRef::Edge,
        }
    }

    fn edges_are_trailing(&self) -> bool {
        let first_edge = self
            .records
            .iter()
            .position(|record| matches!(record, CompactRecord::Edge(_)));
        let last_other = self
            .records
            .iter()
            .rposition(|record| !matches!(record, CompactRecord::Edge(_)));
        match (first_edge, last_other) {
            (Some(edge), Some(other)) => edge > other,
            _ => true,
        }
    }
}

pub(crate) fn select(
    graph: &Graph,
    catalog: &[CatalogRow],
    devices: &[DeviceRange<'_>],
    name: &str,
    buffers: &Buffers,
) -> Result<Option<Selection>, Refusal> {
    select_view(graph, catalog, devices, name, buffers)
}

/// Flat-arena counterpart to [`select`] operating directly on a
/// [`CompactGraph`] without materializing a heap [`Graph`]. Produces
/// bit-identical `Selection` plans and `Refusal` diagnostics.
pub(crate) fn select_compact(
    graph: &CompactGraph,
    catalog: &[CatalogRow],
    devices: &[DeviceRange<'_>],
    name: &str,
    buffers: &Buffers,
) -> Result<Option<Selection>, Refusal> {
    select_view(graph, catalog, devices, name, buffers)
}

fn select_view<G: GraphView>(
    graph: &G,
    catalog: &[CatalogRow],
    devices: &[DeviceRange<'_>],
    name: &str,
    buffers: &Buffers,
) -> Result<Option<Selection>, Refusal> {
    let speculative = ember_core::mtp::is_speculative_name(name);
    // A dense name fixes the target row count. A speculative name also fixes
    // the draft row count: `D` is the name's `-drafts{D}` (or `W - 1` for the
    // rectangular form), and `P` is its packed target-row capacity.
    let Some((rows, draft_rows)) = gather_widths(name) else {
        return Ok(None);
    };
    // The row cap is per site. A dense graph above `MAX_ROWS` is a typed
    // refusal the boot line names. A speculative graph wider than the target
    // region or the kernel bound keeps only its target site on the package
    // gather and still scans for the draft gather, whose own 2,068,480-B
    // region fits `D` rows.
    if rows == 0 {
        return if speculative {
            Ok(None)
        } else {
            Err(Refusal::NoRows)
        };
    }
    if !speculative && rows > MAX_ROWS {
        return Err(Refusal::NoRows);
    }
    // `Plan` names records by their index in `graph.records`, while the
    // builder keys its record arrays by position among non-edge records: the
    // two agree only when every `Record::Edge` is trailing (the layout every
    // DSV41 package uses). An interleaved edge would map a plan entry onto a
    // different record, so such a graph keeps the package gather.
    if !graph.edges_are_trailing() {
        return Err(Refusal::InterleavedEdges);
    }
    // One scan per site, each with its own row count, frozen shard width and
    // buffer. The target site is the hot verification gather this chain has
    // always claimed; the draft site is the DSpark proposal head of a packed
    // graph, whose batch is `D` and whose shard is the 4,040-pack half
    // layout. They are different launches (different batch, shard and output),
    // so each is decided on its own: a refusal on one must not veto the other.
    let mut target = Scan::new(Gate {
        site: Site::Target,
        rows,
        min_consumers: Site::Target.min_consumers(rows, speculative),
        buffer: buffers.target,
    });
    // A `P` above the kernel's index bound can never launch, whatever the
    // region holds; otherwise the published capacity, sized from every
    // declared graph, decides. A dense graph was already refused above
    // `MAX_ROWS`.
    let target_capped =
        rows > MAX_TARGET_ROWS || u64::from(rows) * WORLD_ROW_BYTES > buffers.target.bytes;
    target.capped = target_capped;
    let draft = draft_rows
        .filter(|drafts| *drafts > 0 && *drafts <= DRAFT_MAX_ROWS)
        .and_then(|drafts| {
            buffers.draft.map(|buffer| Gate {
                site: Site::Draft,
                rows: drafts,
                min_consumers: Site::Draft.min_consumers(drafts, speculative),
                buffer,
            })
        });
    let mut scans = vec![target];
    if let Some(draft) = draft {
        scans.push(Scan::new(draft));
    }
    // A malformed gather is not attributable to a site, so the graph-level
    // skip follows the first scanned site: the target on a dense graph, the
    // draft on a multi-lane graph whose target site is capped.
    let fallback = scans.iter().position(|scan| !scan.capped).unwrap_or(0);
    // Precompute which catalog entries name `AllGatherHeadsLaunch` once per
    // graph instead of substring-scanning every node record (~1,600+ nodes).
    let gather_catalog: Vec<bool> = catalog
        .iter()
        .map(|row| row.function.contains("AllGatherHeadsLaunch"))
        .collect();
    let mut device_vas: Option<HashMap<&str, u64>> = None;
    if gather_catalog.iter().any(|&is_gather| is_gather) {
        for index in 0..graph.record_len() {
            let GraphRecordRef::Node(node) = graph.record_at(index) else {
                continue;
            };
            if !gather_catalog
                .get(node.catalog() as usize)
                .copied()
                .unwrap_or(false)
            {
                continue;
            }
            let Some(abi) = gather_abi_ref(node) else {
                scans[fallback].skip(Refusal::BadAbi(index));
                continue;
            };
            for scan in &mut scans {
                if scan.capped {
                    continue;
                }
                if abi.batch != scan.gate.rows {
                    // Not this site's launch width. The 1-row sampling broadcast
                    // has batch 1 in every dense decodeN and speculative graph.
                    continue;
                }
                let row_bytes = u64::from(abi.local_packs) * 16;
                let need = u64::from(scan.gate.rows) * u64::from(WORLD as u32) * row_bytes;
                if abi.local_packs == 0 || need > scan.gate.buffer.bytes {
                    scan.skip(Refusal::BadAbi(index));
                    continue;
                }
                let consumers = output_consumers(
                    graph,
                    index,
                    abi.out,
                    need,
                    row_bytes,
                    scan.gate.buffer.local,
                );
                // The dense hot gathered logits are read by `_scores`,
                // `_statistics`, `_candidates` and `_finish`; the 1-row broadcast
                // has exactly one consumer (`_broadcast_unpack`). At decode1 both
                // nodes have batch 1, the same grid and the same catalog, so the
                // consumer count is the only discriminator that still separates
                // them. Check it before the shard shape so an unrelated 1-row
                // broadcast can never veto the hot gather. A zero-consumer gather
                // is never claimed. The broadcast keeps this package kernel; under
                // `--deterministic=full` it gets a departure fence in place.
                if consumers.len() < scan.gate.min_consumers {
                    continue;
                }
                if abi.local_packs != scan.gate.site.local_packs() {
                    // The copy kernel writes rank `r`'s shard at slot `row*4 + r`
                    // of `local_packs` words. A different head layout would put it
                    // at a different column, so this node is not the gather this
                    // site's kernel writes. It may be the other site's gather or a
                    // decoy before the hot one, so keep scanning.
                    let expected = scan.gate.site;
                    scan.skip(Refusal::ForeignLayout(ForeignLayout {
                        index,
                        batch: abi.scalars[0],
                        local_heads: abi.scalars[1],
                        packs_per_head: abi.scalars[2],
                        slot_delta: abi.scalars[3],
                        expected_packs: expected.local_packs(),
                        expected_row_bytes: expected.row_bytes(),
                        later: later_frozen_gather(
                            graph,
                            &gather_catalog,
                            index,
                            scan.gate.rows,
                            scan.gate.min_consumers,
                            scan.gate.buffer.local,
                            expected.local_packs(),
                        ),
                        other_batches: other_gather_batches(graph, &gather_catalog, index),
                    }));
                    continue;
                }
                let device_vas = device_vas.get_or_insert_with(|| {
                    let mut map = HashMap::with_capacity(devices.len());
                    for device in devices {
                        // Preserve first-match parity with `devices.iter().find(...)`.
                        map.entry(device.name).or_insert(device.va);
                    }
                    map
                });
                let binds = match relocated_references(
                    graph,
                    index,
                    abi.out,
                    need,
                    row_bytes,
                    scan.gate.buffer.bytes,
                    catalog,
                    device_vas,
                    scan.gate.buffer.local,
                ) {
                    Ok(binds) => binds,
                    Err(specific) => {
                        // A record in a candidate's own graph is the blocker that
                        // matters: an earlier foreign layout recorded for a
                        // skipped decoy must not mask it (nor a bind that cannot
                        // move, nor a record that names a covering bind's tail).
                        scan.specific(specific);
                        continue;
                    }
                };
                let buffer = scan.gate.buffer;
                scan.claims.push(Plan {
                    site: scan.gate.site,
                    index,
                    src: abi.src,
                    local: buffer.local,
                    rows: scan.gate.rows,
                    local_packs: abi.local_packs,
                    rank: buffer.rank as u32,
                    verify: buffer.verify(),
                    destinations: buffer.peers,
                    signals: [
                        buffer.signal(0),
                        buffer.signal(1),
                        buffer.signal(2),
                        buffer.signal(3),
                    ],
                    consumers,
                    binds,
                });
            }
        }
    }
    let mut plans = Vec::new();
    let mut refusals = Vec::new();
    let mut first: Option<Refusal> = None;
    for mut scan in scans {
        let refusal = match scan.claims.len() {
            0 if scan.capped => Some(Refusal::NoRows),
            0 => scan.refusal.take(),
            1 => {
                plans.push(scan.claims.pop().expect("one claim"));
                None
            }
            n => Some(Refusal::Ambiguous(n)),
        };
        if let Some(refusal) = refusal {
            if first.is_none() {
                first = Some(refusal.clone());
            }
            refusals.push((scan.gate.site, refusal));
        }
    }
    if plans.is_empty() {
        if target_capped {
            // A capped target site is a graph wider than the region this boot
            // published, not a malformed ABI. With no draft claim there is
            // nothing to claim and the boot line already names the graph under
            // `package`; a draft site that did scan reports its own typed
            // refusal.
            return match refusals.iter().find(|(site, _)| *site == Site::Draft) {
                Some((_, refusal)) => Err(refusal.clone()),
                None => Ok(None),
            };
        }
        // Preserve the single-site contract: a covered graph with no plan is
        // an `Err` naming the first site's refusal, so a dense refusal reads
        // exactly as it did before the draft site existed.
        return match first {
            Some(refusal) => Err(refusal),
            None => Ok(None),
        };
    }
    if let Some(conflict) = split_bind(&plans) {
        // Each side of a bind was relocated by one plan, which is exact. The
        // same side in two plans means the old outputs overlap in the package
        // and the two chains would copy it to different fast buffers.
        return Err(Refusal::SplitBind(conflict));
    }
    Ok(Some(Selection { plans, refusals }))
}

/// The first bind side that two plans relocate.
///
/// A side is relocated by the plan whose old gathered tensor contains it. Two
/// plans relocating one side means the side lies inside both sites' outputs
/// (they overlap in the package), where no single relocation is exact.
fn split_bind(plans: &[Plan]) -> Option<SplitBind> {
    for (position, plan) in plans.iter().enumerate() {
        for entry in &plan.binds {
            for other in &plans[position + 1..] {
                let Some(theirs) = other.binds.iter().find(|seen| seen.index == entry.index) else {
                    continue;
                };
                for (kind, mine, theirs) in [
                    ("bind dst", entry.dst, theirs.dst),
                    ("bind src", entry.src, theirs.src),
                ] {
                    if mine.is_some() && theirs.is_some() {
                        return Some(SplitBind {
                            index: entry.index,
                            kind,
                        });
                    }
                }
            }
        }
    }
    None
}

/// A bind destination that starts inside the gathered tensor and runs past its
/// end, with the bytes past the end that the relocation stops writing at the
/// package address.
#[derive(Debug, Clone, Copy)]
struct CoveringBind {
    /// Record index of the bind.
    index: usize,
    /// Destination start, as an offset from `out`.
    offset: u64,
    /// Destination size, in bytes.
    size: u64,
    /// Absolute end of the destination range.
    stop: u64,
}

/// Prove that replacing the gather node leaves no other user of its output,
/// and return the bind records that move with it.
///
/// The builder rewrites a node argument when it is a whole 8-byte word that
/// names the old gathered buffer at a row or shard boundary: the output itself
/// (`out`) or an aligned slice (`out + k * stride`, one rank's shard or a whole
/// row of the gathered tensor). The fast buffer mirrors the gathered tensor
/// byte for byte, so both are relocated at the same offset.
///
/// A [`Record::Bind`] addresses a device by name, so it cannot be rewritten by
/// argument: instead its resolved destination range is relocated by the same
/// delta when it starts inside `[out, out + bytes)`. That range may cover the
/// gathered tensor and run past its end — the measured `tokens2..7` bind sends
/// eight rows at `out+0` while the graph gathers two to seven — because the
/// fast buffer holds the whole range and the record's `size` moves with the
/// address. Its bytes past the gathered end are then no longer written at the
/// package address, so [`covering_tails`] refuses a graph in which a record
/// left in place names them. A source range must lie wholly inside the
/// gathered tensor: the fast buffer mirrors the tensor, not the memory past it.
/// A destination that starts before the tensor, or whose range would pass the
/// fast buffer's end, refuses as [`Refusal::BindOutside`].
///
/// Every other record is scanned for a reference to `[out, out + bytes)`: an
/// unaligned pointer (`out + n`), a pointer embedded in a packed argument or
/// attribute blob, a memset destination, or an unidentified meta record. Any
/// such reference makes the graph keep the package node; rewriting only the
/// whole aligned arguments would leave it reading stale bytes. A refusal names
/// the record so the boot line reports the shape instead of only its index.
/// Byte-anchored SWAR scanner for any little-endian `u64` in `[lo, hi)`.
///
/// Any byte index `k` whose bit range lies above the highest differing bit of
/// `lo ^ (hi - 1)` is identical across every address in `[lo, hi)`. Preferring
/// a non-zero constant byte skips zero-padded TMA descriptors and slot blobs 8
/// bytes per iteration while preserving exact first-match offset semantics.
struct RangeScanner {
    lo: u64,
    span: u64,
    anchor: Option<(usize, u8, u64)>,
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn gather_has_avx2() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering};
    static STATE: AtomicU8 = AtomicU8::new(0);
    match STATE.load(Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => {
            let yes = std::arch::is_x86_feature_detected!("avx2");
            STATE.store(if yes { 1 } else { 2 }, Ordering::Relaxed);
            yes
        }
    }
}

/// # Safety
/// Caller must verify `is_x86_feature_detected!("avx2")`, `anchor_pos < 8`,
/// and `blob.len() >= 8`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn find_first_range_avx2(
    blob: &[u8],
    lo: u64,
    span: u64,
    anchor_pos: usize,
    anchor_byte: u8,
) -> (usize, Option<u64>) {
    use std::arch::x86_64::*;
    let hay_len = blob.len() - 7;
    let ptr = blob.as_ptr();
    let v_anchor = _mm256_set1_epi8(anchor_byte as i8);
    let mut j = 0usize;
    while j + 32 <= hay_len {
        // SAFETY: `j + 32 <= blob.len() - 7` and `anchor_pos <= 7`, so
        // `j + anchor_pos + 32 <= blob.len()`.
        let v = unsafe { _mm256_loadu_si256(ptr.add(j + anchor_pos).cast::<__m256i>()) };
        let mut mask = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, v_anchor)) as u32;
        while mask != 0 {
            let lane = mask.trailing_zeros() as usize;
            let i = j + lane;
            let val = u64::from_le_bytes(blob[i..i + 8].try_into().expect("eight bytes"));
            if val.wrapping_sub(lo) < span {
                return (i, Some(val));
            }
            mask &= mask - 1;
        }
        j += 32;
    }
    (j, None)
}

impl RangeScanner {
    fn new(lo: u64, hi: u64) -> Self {
        let span = hi.saturating_sub(lo);
        if span == 0 {
            return Self {
                lo,
                span: 0,
                anchor: None,
            };
        }
        let last = hi - 1;
        let diff = lo ^ last;
        let mut fallback: Option<(usize, u8)> = None;
        let mut chosen: Option<(usize, u8)> = None;
        for k in 0..8usize {
            if (diff >> (k * 8)) == 0 {
                let byte = ((lo >> (k * 8)) & 0xff) as u8;
                if fallback.is_none() {
                    fallback = Some((k, byte));
                }
                if byte != 0 {
                    chosen = Some((k, byte));
                    break;
                }
            }
        }
        let anchor = chosen
            .or(fallback)
            .map(|(k, b)| (k, b, u64::from(b).wrapping_mul(0x0101_0101_0101_0101)));
        Self { lo, span, anchor }
    }

    #[inline]
    fn find_first(&self, blob: &[u8]) -> Option<u64> {
        if self.span == 0 || blob.len() < 8 {
            return None;
        }
        let Some((anchor_pos, anchor_byte, anchor_splat)) = self.anchor else {
            return blob.windows(8).find_map(|word| {
                let val = u64::from_le_bytes(word.try_into().expect("eight bytes"));
                (val.wrapping_sub(self.lo) < self.span).then_some(val)
            });
        };
        let hay_len = blob.len() - 7;
        let mut j = 0usize;
        #[cfg(target_arch = "x86_64")]
        if hay_len >= 32 && gather_has_avx2() {
            // SAFETY: `gather_has_avx2()` confirmed AVX2 support, `anchor_pos < 8`,
            // and `blob.len() >= 39 >= 8`.
            let (next_j, hit) =
                unsafe { find_first_range_avx2(blob, self.lo, self.span, anchor_pos, anchor_byte) };
            if hit.is_some() {
                return hit;
            }
            j = next_j;
        }
        while j + 8 <= hay_len {
            let word = u64::from_le_bytes(
                blob[j + anchor_pos..j + anchor_pos + 8]
                    .try_into()
                    .expect("eight bytes"),
            );
            let x = word ^ anchor_splat;
            let has_zero = x.wrapping_sub(0x0101_0101_0101_0101) & !x & 0x8080_8080_8080_8080;
            if has_zero != 0 {
                let mut mask = has_zero;
                while mask != 0 {
                    let lane = (mask.trailing_zeros() as usize) / 8;
                    let i = j + lane;
                    let val = u64::from_le_bytes(blob[i..i + 8].try_into().expect("eight bytes"));
                    if val.wrapping_sub(self.lo) < self.span {
                        return Some(val);
                    }
                    mask &= mask - 1;
                }
            }
            j += 8;
        }
        while j < hay_len {
            if blob[j + anchor_pos] == anchor_byte {
                let val = u64::from_le_bytes(blob[j..j + 8].try_into().expect("eight bytes"));
                if val.wrapping_sub(self.lo) < self.span {
                    return Some(val);
                }
            }
            j += 1;
        }
        None
    }
}

#[allow(clippy::too_many_arguments)]
fn relocated_references<G: GraphView>(
    graph: &G,
    gather: usize,
    out: u64,
    bytes: u64,
    stride: u64,
    capacity: u64,
    catalog: &[CatalogRow],
    device_vas: &HashMap<&str, u64>,
    replacement: u64,
) -> Result<Vec<BindRelocation>, Refusal> {
    let end = out.saturating_add(bytes);
    let scanner = RangeScanner::new(out, end);
    // The offset of `value` in the old gathered buffer, if any.
    let offset = |value: u64| (value >= out && value < end).then(|| value - out);
    // The first in-range word of a blob, for the record detail.
    let contains = |blob: &[u8]| -> Option<u64> { scanner.find_first(blob).map(|v| v - out) };
    let node_function = |catalog_index: u64| {
        catalog
            .get(catalog_index as usize)
            .map(|row| row.function.clone())
    };
    let stale = |index: usize,
                 kind: &'static str,
                 function: Option<String>,
                 arg: Option<usize>,
                 offset: Option<u64>| {
        Refusal::StaleReference(StaleRef {
            index,
            kind,
            function,
            arg,
            offset,
        })
    };
    let mut binds = Vec::new();
    let mut covers: Vec<CoveringBind> = Vec::new();
    for index in 0..graph.record_len() {
        if index == gather {
            continue;
        }
        match graph.record_at(index) {
            GraphRecordRef::Node(node) => {
                if let Some((arg_index, delta)) = node.find_arg_map(|arg_index, arg| {
                    let len = arg.len();
                    if len < 8 {
                        return None;
                    }
                    if len == 8 {
                        let value = u64::from_le_bytes(arg.try_into().expect("eight bytes"));
                        if let Some(delta) = offset(value) {
                            if stride > 0 && delta % stride == 0 {
                                return None;
                            }
                            return Some((arg_index, delta));
                        }
                        return None;
                    }
                    contains(arg).map(|delta| (arg_index, delta))
                }) {
                    return Err(stale(
                        index,
                        "node",
                        node_function(node.catalog()),
                        Some(arg_index),
                        Some(delta),
                    ));
                }
                if let Some(delta) = node.find_slot_blob_map(contains) {
                    return Err(stale(
                        index,
                        "node slot",
                        node_function(node.catalog()),
                        None,
                        Some(delta),
                    ));
                }
            }
            GraphRecordRef::Bind(bind) => {
                let mut relocation = BindRelocation {
                    index,
                    dst: None,
                    src: None,
                };
                for (kind, name, at, side) in [
                    ("bind src", &bind.src, bind.src_offset, false),
                    ("bind dst", &bind.dst, bind.dst_offset, true),
                ] {
                    let Some(start) = device_vas
                        .get(name.as_str())
                        .map(|va| va.saturating_add(at))
                    else {
                        // The builder resolves every bind name at build; a name
                        // missing here is not this selector's to judge.
                        continue;
                    };
                    let stop = start.saturating_add(bind.size);
                    if bind.size == 0 || start >= end || stop <= out {
                        continue;
                    }
                    if start < out {
                        return Err(Refusal::BindOutside(BindOutside {
                            index,
                            kind,
                            offset: None,
                            size: bind.size,
                            gathered: bytes,
                            capacity,
                            cause: BindOutsideCause::StartsBefore,
                        }));
                    }
                    let offset = start - out;
                    if stop > end {
                        // A destination may cover the gathered tensor: the
                        // fast buffer holds its whole range, so the bytes past
                        // the gathered end still mirror the package's. A source
                        // may not: the fast buffer has no reason to mirror the
                        // memory past the tensor it gathers.
                        if !side {
                            return Err(Refusal::BindOutside(BindOutside {
                                index,
                                kind,
                                offset: Some(offset),
                                size: bind.size,
                                gathered: bytes,
                                capacity,
                                cause: BindOutsideCause::SourcePastEnd,
                            }));
                        }
                        if offset.saturating_add(bind.size) > capacity {
                            return Err(Refusal::BindOutside(BindOutside {
                                index,
                                kind,
                                offset: Some(offset),
                                size: bind.size,
                                gathered: bytes,
                                capacity,
                                cause: BindOutsideCause::PastFastBuffer,
                            }));
                        }
                        covers.push(CoveringBind {
                            index,
                            offset,
                            size: bind.size,
                            stop,
                        });
                    }
                    if side {
                        relocation.dst = Some(replacement + offset);
                    } else {
                        relocation.src = Some(replacement + offset);
                    }
                }
                if relocation.dst.is_some() || relocation.src.is_some() {
                    binds.push(relocation);
                }
            }
            GraphRecordRef::Memset(memset) => {
                let size = memset.bytes();
                if size != 0 {
                    if let Some(&va) = device_vas.get(memset.dst.as_str()) {
                        let start = va.saturating_add(memset.dst_offset);
                        if start < end && out < start.saturating_add(size) {
                            return Err(stale(index, "memset", None, None, offset(start)));
                        }
                    }
                }
            }
            GraphRecordRef::Meta(blob) => {
                if let Some(delta) = contains(blob) {
                    return Err(stale(index, "meta", None, None, Some(delta)));
                }
            }
            GraphRecordRef::EventWait(wait) => {
                if let Some(delta) = contains(&wait.raw) {
                    return Err(stale(index, "event wait", None, None, Some(delta)));
                }
            }
            GraphRecordRef::Edge => {}
        }
    }
    if !covers.is_empty() {
        covering_tails(
            graph, gather, out, end, &covers, &binds, catalog, device_vas,
        )?;
    }
    Ok(binds)
}

/// Prove that no record the plan leaves in place names the bytes a covering
/// bind writes past the gathered tensor.
///
/// A covering destination moves whole to the fast buffer, so the package
/// addresses in `[out + gathered, start + size)` are no longer written. A
/// record that still names one of them — a node argument or attribute blob, a
/// memset destination, a meta or event-wait blob, or a bind side the plan does
/// not relocate — would read or write package memory the fast path never
/// touches, so the graph keeps the package node.
#[allow(clippy::too_many_arguments)]
fn covering_tails<G: GraphView>(
    graph: &G,
    gather: usize,
    out: u64,
    end: u64,
    covers: &[CoveringBind],
    binds: &[BindRelocation],
    catalog: &[CatalogRow],
    device_vas: &HashMap<&str, u64>,
) -> Result<(), Refusal> {
    // Compress `covers` to its strictly-increasing prefix-maxima subsequence:
    // a later entry whose `stop <= max_seen` can never be the first match for
    // `value < cover.stop`, so binary search preserves exact first-match order.
    let mut mono_covers: Vec<CoveringBind> = Vec::with_capacity(covers.len());
    let mut max_stop = 0u64;
    for &cover in covers {
        if cover.stop > max_stop {
            max_stop = cover.stop;
            mono_covers.push(cover);
        }
    }
    let tail_scanner = RangeScanner::new(end, max_stop);
    let first_cover = |value: u64| -> Option<CoveringBind> {
        let pos = mono_covers.partition_point(|cover| cover.stop <= value);
        mono_covers.get(pos).copied()
    };
    let tail = |value: u64| {
        if value < end || value >= max_stop {
            return None;
        }
        first_cover(value)
    };
    let named = |blob: &[u8]| -> Option<(CoveringBind, u64)> {
        let len = blob.len();
        if len < 8 {
            return None;
        }
        if len == 8 {
            let value = u64::from_le_bytes(blob.try_into().expect("eight bytes"));
            return tail(value).map(|cover| (cover, value - out));
        }
        tail_scanner
            .find_first(blob)
            .and_then(|value| first_cover(value).map(|cover| (cover, value - out)))
    };
    let node_function = |catalog_index: u64| {
        catalog
            .get(catalog_index as usize)
            .map(|row| row.function.clone())
    };
    let stale = |index: usize,
                 kind: &'static str,
                 function: Option<String>,
                 arg: Option<usize>,
                 offset: Option<u64>| StaleRef {
        index,
        kind,
        function,
        arg,
        offset,
    };
    let refuse = |cover: CoveringBind, reference: StaleRef| {
        Refusal::BindTail(BindTail {
            bind: cover.index,
            offset: cover.offset,
            size: cover.size,
            gathered: end - out,
            reference,
        })
    };
    let mut bind_cursor = 0usize;
    for index in 0..graph.record_len() {
        if index == gather {
            continue;
        }
        match graph.record_at(index) {
            GraphRecordRef::Node(node) => {
                if let Some((arg_index, (cover, offset))) =
                    node.find_arg_map(|arg_index, arg| named(arg).map(|hit| (arg_index, hit)))
                {
                    return Err(refuse(
                        cover,
                        stale(
                            index,
                            "node",
                            node_function(node.catalog()),
                            Some(arg_index),
                            Some(offset),
                        ),
                    ));
                }
                if let Some((cover, offset)) = node.find_slot_blob_map(named) {
                    return Err(refuse(
                        cover,
                        stale(
                            index,
                            "node slot",
                            node_function(node.catalog()),
                            None,
                            Some(offset),
                        ),
                    ));
                }
            }
            GraphRecordRef::Bind(bind) => {
                while bind_cursor < binds.len() && binds[bind_cursor].index < index {
                    bind_cursor += 1;
                }
                let relocation = binds.get(bind_cursor).filter(|entry| entry.index == index);
                for (kind, name, at, side) in [
                    ("bind src", &bind.src, bind.src_offset, false),
                    ("bind dst", &bind.dst, bind.dst_offset, true),
                ] {
                    // A side this plan relocates is not a reference to the
                    // package tail: its whole range moves with the bind.
                    let moved = if side {
                        relocation.and_then(|entry| entry.dst)
                    } else {
                        relocation.and_then(|entry| entry.src)
                    };
                    if moved.is_some() {
                        continue;
                    }
                    let Some(start) = device_vas
                        .get(name.as_str())
                        .map(|va| va.saturating_add(at))
                    else {
                        continue;
                    };
                    let stop = start.saturating_add(bind.size);
                    if bind.size == 0 || start >= max_stop || stop <= end {
                        continue;
                    }
                    if let Some(cover) = first_cover(start) {
                        return Err(refuse(
                            cover,
                            stale(index, kind, None, None, (start >= out).then(|| start - out)),
                        ));
                    }
                }
            }
            GraphRecordRef::Memset(memset) => {
                let size = memset.bytes();
                if size == 0 {
                    continue;
                }
                let Some(start) = device_vas
                    .get(memset.dst.as_str())
                    .map(|va| va.saturating_add(memset.dst_offset))
                else {
                    continue;
                };
                if start >= max_stop || start.saturating_add(size) <= end {
                    continue;
                }
                if let Some(cover) = first_cover(start) {
                    return Err(refuse(
                        cover,
                        stale(
                            index,
                            "memset",
                            None,
                            None,
                            (start >= out).then(|| start - out),
                        ),
                    ));
                }
            }
            GraphRecordRef::Meta(blob) => {
                if let Some((cover, offset)) = named(blob) {
                    return Err(refuse(
                        cover,
                        stale(index, "meta", None, None, Some(offset)),
                    ));
                }
            }
            GraphRecordRef::EventWait(wait) => {
                if let Some((cover, offset)) = named(&wait.raw) {
                    return Err(refuse(
                        cover,
                        stale(index, "event wait", None, None, Some(offset)),
                    ));
                }
            }
            GraphRecordRef::Edge => {}
        }
    }
    Ok(())
}

/// Every batch of the graph's `AllGatherHeadsLaunch` nodes other than
/// `except`, sorted and deduplicated.
fn other_gather_batches<G: GraphView>(
    graph: &G,
    gather_catalog: &[bool],
    except: usize,
) -> Vec<u32> {
    let mut batches = Vec::new();
    for index in 0..graph.record_len() {
        if index == except {
            continue;
        }
        let GraphRecordRef::Node(node) = graph.record_at(index) else {
            continue;
        };
        if !gather_catalog
            .get(node.catalog() as usize)
            .copied()
            .unwrap_or(false)
        {
            continue;
        }
        let Some(abi) = gather_abi_ref(node) else {
            continue;
        };
        if !batches.contains(&abi.batch) {
            batches.push(abi.batch);
        }
    }
    batches.sort_unstable();
    batches
}

/// The first `AllGatherHeadsLaunch` after `after` whose batch is this graph's
/// row count and whose shard is the frozen layout, with its whole-word
/// consumer count. A foreign-layout node is only reported when a later node
/// with the layout still had too few consumers to be the hot gather.
fn later_frozen_gather<G: GraphView>(
    graph: &G,
    gather_catalog: &[bool],
    after: usize,
    rows: u32,
    min_consumers: usize,
    local: u64,
    expected_packs: u32,
) -> Option<(usize, usize)> {
    for index in (after + 1)..graph.record_len() {
        let GraphRecordRef::Node(node) = graph.record_at(index) else {
            continue;
        };
        if !gather_catalog
            .get(node.catalog() as usize)
            .copied()
            .unwrap_or(false)
        {
            continue;
        }
        let Some(abi) = gather_abi_ref(node) else {
            continue;
        };
        if abi.batch != rows || abi.local_packs != expected_packs {
            continue;
        }
        let stride = u64::from(abi.local_packs) * 16;
        let bytes = u64::from(rows) * u64::from(WORLD as u32) * stride;
        let consumers = output_consumers(graph, index, abi.out, bytes, stride, local);
        if consumers.len() < min_consumers {
            return Some((index, consumers.len()));
        }
    }
    None
}

/// Plan the fast chain only when the rank world published its target buffer.
pub(crate) fn plan_for(
    buffers: Option<&Buffers>,
    graph: &Graph,
    catalog: &[CatalogRow],
    devices: &[DeviceRange<'_>],
    name: &str,
) -> Result<Option<Selection>, Refusal> {
    match buffers {
        Some(buffers) => select(graph, catalog, devices, name, buffers),
        None => Ok(None),
    }
}

/// Flat-arena counterpart to [`plan_for`] operating directly on a
/// [`CompactGraph`] without heap materialization.
pub(crate) fn plan_for_compact(
    buffers: Option<&Buffers>,
    graph: &CompactGraph,
    catalog: &[CatalogRow],
    devices: &[DeviceRange<'_>],
    name: &str,
) -> Result<Option<Selection>, Refusal> {
    match buffers {
        Some(buffers) => select_compact(graph, catalog, devices, name, buffers),
        None => Ok(None),
    }
}

/// The path a built graph's logits gather took.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Route {
    /// The four one-destination launches replaced the signed node.
    Fast,
    /// The signed `AllGatherHeadsLaunch` node is still in the graph.
    Package,
}

/// Record one graph's path for the boot summary.
pub(crate) fn record(s: &mut crate::Session, name: &str, route: Route) {
    s.logits_gather_routes.insert(name.to_string(), route);
}

/// The per-site claim line: one per claimed gather, so a receipt can count
/// the target and draft sites independently.
pub(crate) fn claim_line(name: &str, plan: &Plan) -> String {
    format!(
        "[    OK    ] Logits gather. {name}: {} record {} on the fast gather for {} row(s), \
         shard {} B, {} consumer node(s), {} relocated bind(s)",
        plan.site.label(),
        plan.index,
        plan.rows,
        u64::from(plan.local_packs) * 16,
        plan.consumers.len(),
        plan.binds.len()
    )
}

/// Whether the target site can claim this name with the published region.
/// A dense width above [`MAX_ROWS`] or a `P` above [`MAX_TARGET_ROWS`] never
/// claims; a speculative `P` must also fit the fixed [`MAX_BYTES`] region.
pub(crate) fn covers(name: &str, buffers: Option<&Buffers>) -> bool {
    let Some(buffers) = buffers else {
        return false;
    };
    let Some(rows) = gather_width(name) else {
        return false;
    };
    if rows == 0
        || rows > MAX_TARGET_ROWS
        || (!ember_core::mtp::is_speculative_name(name) && rows > MAX_ROWS)
    {
        return false;
    }
    u64::from(rows) * WORLD_ROW_BYTES <= buffers.target.bytes
}

/// Whether the boot line says anything about this graph.
fn relevant(name: &str) -> bool {
    name.starts_with("decode")
        || name.starts_with("speculative")
        || name.starts_with("packed-speculative")
}

/// The one summary line that names every relevant graph's gather path. The
/// builder emits a separate claim line per claimed site ([`claim_line`]) and a
/// refusal line per site that kept the package node.
///
/// `first build` lists a declared graph whose target fits the published region
/// but that was not instantiated before this line; a graph the chain cannot
/// cover is listed under `package`. A recorded route wins once the graph is
/// built, so a multi-lane graph whose draft site claims appears under `fast`.
pub(crate) fn boot_line(
    buffers: Option<&Buffers>,
    note: Option<&str>,
    declared: &[String],
    routes: &std::collections::BTreeMap<String, Route>,
) -> String {
    let mut fast: Vec<&str> = Vec::new();
    let mut package: Vec<&str> = Vec::new();
    let mut first_build: Vec<&str> = Vec::new();
    for name in declared {
        if !relevant(name) {
            continue;
        }
        match routes.get(name) {
            Some(Route::Fast) => fast.push(name),
            Some(Route::Package) => package.push(name),
            None if covers(name, buffers) => first_build.push(name),
            None => package.push(name),
        }
    }
    let group = |label: &str, names: &[&str]| -> Option<String> {
        (!names.is_empty()).then(|| format!("{label} [{}]", names.join(",")))
    };
    let groups: Vec<String> = [
        group("fast", &fast),
        group("package", &package),
        group("first build", &first_build),
    ]
    .into_iter()
    .flatten()
    .collect();
    let head = match buffers {
        Some(_) => "Logits gather. fast".to_string(),
        None => format!(
            "Logits gather. package (fast gather unavailable: {})",
            note.unwrap_or("no peer-visible buffer on this session")
        ),
    };
    if groups.is_empty() {
        format!("{head}: no decodeN or speculative graph is declared")
    } else {
        let count = fast.len() + package.len() + first_build.len();
        format!("{head}: {} ({count} graph(s))", groups.join("; "))
    }
}

/// Whether boot published the buffers for the fast chain. [`boot_line`] names
/// the per-graph routes, including signed nodes kept on structural refusals.
pub(crate) fn effective_label(s: &crate::Session) -> &'static str {
    if s.logits_gather.is_some() {
        "fast"
    } else {
        "package"
    }
}

/// Emit [`boot_line`] once per session.
pub(crate) fn log_boot_line(s: &mut crate::Session) {
    if !s.logits_gather_boot.take() {
        return;
    }
    let declared: Vec<String> = s.dir.graphs.iter().map(|row| row.name.clone()).collect();
    let line = boot_line(
        s.logits_gather.as_ref(),
        s.logits_gather_note.as_deref(),
        &declared,
        &s.logits_gather_routes,
    );
    if s.logits_gather.is_none() {
        serve_err!("[  warn  ] {line}");
    } else {
        serve_out!("[    OK    ] {line}");
    }
}

/// One-shot latch for the boot line. The line is a boot fact, not a
/// per-request diagnostic: the first caller writes it, every later one is a
/// no-op even if a lazy graph adds a route.
#[derive(Debug, Default)]
pub(crate) struct BootLatch(bool);

impl BootLatch {
    /// `true` exactly once per session.
    pub(crate) fn take(&mut self) -> bool {
        !std::mem::replace(&mut self.0, true)
    }
}

/// The frozen gather ABI: thirty-four 8-byte words (source, output, sixteen
/// staging and sixteen signal pointers) followed by four `i32`s
/// `(batch, local_heads, packs_per_head, slot_delta_256b)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct GatherAbi {
    src: u64,
    out: u64,
    batch: u32,
    /// `local_heads * packs_per_head`: the rank's shard width in `uint4`.
    local_packs: u32,
    /// The four trailing `i32`s as captured, for the refusal detail.
    scalars: [u32; 4],
}

fn gather_abi_ref(node: NodeRef<'_>) -> Option<GatherAbi> {
    if node.arg_count() != 38 {
        return None;
    }
    for i in 0..34 {
        if node.arg(i)?.len() != 8 {
            return None;
        }
    }
    for i in 34..38 {
        if node.arg(i)?.len() != 4 {
            return None;
        }
    }
    let word =
        |i: usize| -> Option<u64> { Some(u64::from_le_bytes(node.arg(i)?.try_into().ok()?)) };
    let scalar =
        |i: usize| -> Option<u32> { Some(u32::from_le_bytes(node.arg(i)?.try_into().ok()?)) };
    let scalars = [scalar(34)?, scalar(35)?, scalar(36)?, scalar(37)?];
    Some(GatherAbi {
        src: word(0)?,
        out: word(1)?,
        batch: scalars[0],
        local_packs: scalars[1].checked_mul(scalars[2])?,
        scalars,
    })
}

/// Every node whose argument list names the old gathered tensor, with the
/// argument indices rewritten to the same offset in `replacement`. A whole
/// eight-byte argument is relocated when it is the output itself or an aligned
/// row/shard slice of it: the fast buffer mirrors the gathered tensor byte for
/// byte, so `out + k * stride` maps to `replacement + k * stride`. A pointer
/// that is not on a slice boundary is left for `stale_reference` to refuse.
fn output_consumers<G: GraphView>(
    graph: &G,
    gather: usize,
    out: u64,
    bytes: u64,
    stride: u64,
    replacement: u64,
) -> Vec<(usize, Vec<Vec<u8>>)> {
    let delta = |arg: &[u8]| -> Option<u64> {
        if arg.len() != 8 {
            return None;
        }
        let value = u64::from_le_bytes(arg.try_into().expect("eight bytes"));
        let delta = value.checked_sub(out).filter(|delta| *delta < bytes)?;
        (stride > 0 && delta % stride == 0).then_some(delta)
    };
    let mut consumers = Vec::new();
    for index in 0..graph.record_len() {
        if index == gather {
            continue;
        }
        let GraphRecordRef::Node(node) = graph.record_at(index) else {
            continue;
        };
        let Some((first_i, first_delta)) = node.find_arg_map(|i, arg| delta(arg).map(|d| (i, d)))
        else {
            continue;
        };
        let args = node.patch_args(first_i, first_delta, replacement, delta);
        consumers.push((index, args));
    }
    consumers
}

/// The mapped extent of one gathered region: its rows plus the whole
/// [`TAIL_BYTES`], rounded up to the driver's granularity.
///
/// `None` on a zero granularity or an arithmetic overflow. The tail is
/// `SIGNAL_BYTES + 64` because [`map_region`] clears that whole suffix, not
/// only the four counters: rounding only `bytes + SIGNAL_BYTES` can map
/// exactly 64 B past the rows and let the zeroing write outside the mapping
/// whenever the rounded end lands on the granularity boundary.
fn mapped_region_bytes(bytes: u64, gran: u64) -> Option<u64> {
    if gran == 0 {
        return None;
    }
    bytes
        .checked_add(TAIL_BYTES)?
        .div_ceil(gran)
        .checked_mul(gran)
}

/// Map and zero one peer-visible gathered region.
///
/// The rows occupy `[va, va + bytes)`; the counters and the verification word
/// follow. The mapping covers the whole cleared tail.
fn map_region(cuda: &ember_cuda::Cuda, gran: u64, bytes: u64) -> anyhow::Result<u64> {
    let size = mapped_region_bytes(bytes, gran).ok_or_else(|| {
        anyhow::anyhow!(
            "a {bytes}-byte gathered region plus its {TAIL_BYTES}-byte tail does not \
             fit the driver granularity {gran}"
        )
    })?;
    let va = cuda.reserve(size, 0)?;
    cuda.map_at(va, size)?;
    cuda.memset_d8(va + bytes, 0, TAIL_BYTES as usize)?;
    Ok(va)
}

/// Build this rank's [`Buffer`] from a completed peer table.
///
/// The published size is the region's **logical capacity**, not the rounded
/// mapping. Peers must agree on it: the rendezvous counters and the
/// verification word sit at `va + capacity`, so two ranks with different
/// capacities would spin on different words. A table whose entries disagree
/// leaves every rank on the package gather.
fn buffer_from_table(table: &[(u64, u64)], rank: usize, bytes: u64) -> Option<Buffer> {
    if table.len() != WORLD || table.iter().any(|(_, size)| *size != bytes) {
        return None;
    }
    let mut peers = [0u64; WORLD];
    for (slot, (peer_va, _)) in peers.iter_mut().zip(table.iter()) {
        *slot = *peer_va;
    }
    Some(Buffer::new(peers, rank, bytes))
}

/// Return `true` when any signed catalog row in `catalog` names
/// `AllGatherHeadsLaunch`. Packages without such a kernel (e.g., replicated LM
/// heads) do not need the 18 MiB/rank peer gather buffers.
pub(crate) fn catalog_has_gather(catalog: &[ember_core::CatalogRow]) -> bool {
    catalog
        .iter()
        .any(|row| row.function.contains("AllGatherHeadsLaunch"))
}

/// Allocate this rank's two gathered regions and publish their capacities.
///
/// `capacity` is the target region's logical size ([`MAX_BYTES`]). A target
/// mapping failure publishes `None` and every rank keeps the package gather; a
/// draft failure publishes `None` only into the draft table, so the target
/// still claims. Every rank publishes into both tables, or its peers wait
/// forever. A publication error is returned: a rank cannot pick a path the
/// others did not.
pub(crate) fn allocate(
    cuda: &ember_cuda::Cuda,
    world: &crate::rank_group::RankWorld,
    rank: usize,
    capacity: u64,
) -> anyhow::Result<Option<Buffers>> {
    let gran = cuda.granularity()? as u64;
    let target = match map_region(cuda, gran, capacity) {
        Ok(va) => Some(va),
        Err(error) => {
            serve_err!(
                "[  warn  ] Logits gather. rank {rank} could not map its target buffer \
                 ({error:#}); publishing no target buffer so every rank keeps the package's \
                 AllGatherHeads"
            );
            None
        }
    };
    let target_table = world.publish_peer_buffer(rank, target.map(|va| (va, capacity)))?;
    let target_ok = target.is_some() && target_table.is_some();
    let draft = if target_ok {
        match map_region(cuda, gran, DRAFT_BYTES) {
            Ok(va) => Some(va),
            Err(error) => {
                serve_err!(
                    "[  warn  ] Logits gather. rank {rank} could not map its draft buffer \
                     ({error:#}); the draft site keeps the package's AllGatherHeads"
                );
                None
            }
        }
    } else {
        None
    };
    let draft_table = world.publish_gather_draft_buffer(rank, draft.map(|va| (va, DRAFT_BYTES)))?;
    let Some(target_table) = target_table.filter(|_| target_ok) else {
        return Ok(None);
    };
    let Some(target) = buffer_from_table(&target_table, rank, capacity) else {
        return Ok(None);
    };
    let draft = draft_table.and_then(|table| buffer_from_table(&table, rank, DRAFT_BYTES));
    // The repeat-logits diagnostic snapshots the target rows inside the graph
    // on rank 0 only, into a private bounded allocation. A failure to map it
    // disables the receipt; it must not veto the serving boot.
    let repeat = if rank == 0 && repeat_logits::enabled() {
        match repeat_logits::Trace::allocate(cuda) {
            Ok(trace) => {
                serve_out!(
                    "[    OK    ] Repeat logits. snapshot buffer {:#x}, {} target row(s), \
                     rank 0 only",
                    trace.snapshot_va(),
                    repeat_logits::SNAPSHOT_ROWS
                );
                Some(trace)
            }
            Err(error) => {
                serve_err!(
                    "[  warn  ] Repeat logits. snapshot allocation failed ({error:#}); \
                     EMBER_TRACE_REPEAT_LOGITS emits no lines"
                );
                None
            }
        }
    } else {
        None
    };
    Ok(Some(Buffers {
        target,
        draft,
        repeat,
    }))
}

/// The coordinated boot decision for the fast gather regions.
#[derive(Debug)]
pub(crate) enum Boot {
    /// The world published; this rank has its peer-visible regions.
    Fast(Buffers),
    /// The session is not a four-rank same-process world.
    NoWorld,
    /// A rank did not publish a buffer, so every rank keeps the package node.
    Unpublished,
}

/// Resolve the boot buffer with allocation injected for tests.
///
/// A rank that cannot publish is a hard boot error, never a per-rank mixed
/// path: one rank on the fast chain and three on the package kernel would
/// deadlock or read stale bytes. The error names the rank and degree so the
/// boot log says which rank failed.
pub(crate) fn acquire(
    world_rank: Option<usize>,
    allocate: impl FnOnce(usize) -> anyhow::Result<Option<Buffers>>,
) -> anyhow::Result<Boot> {
    let Some(rank) = world_rank else {
        return Ok(Boot::NoWorld);
    };
    let buffer = allocate(rank).map_err(|error| {
        error.context(format!(
            "logits gather: rank {}/{} peer-buffer publication failed",
            rank + 1,
            WORLD
        ))
    })?;
    Ok(match buffer {
        Some(buffer) => Boot::Fast(buffer),
        None => Boot::Unpublished,
    })
}

/// Read the verification counters (`EMBER_LOGITS_VERIFY=1`). `None` when the
/// fast path is off; the value is the number of 16-byte words that differed
/// from the package gathers' outputs since boot, summed over every claimed
/// site (target and draft have separate compare kernels and separate words).
pub(crate) fn verify_mismatches(s: &crate::Session) -> Option<u32> {
    let Some(buffers) = s.logits_gather.as_ref() else {
        serve_err!("[ verify ] no fast logits buffer on this session");
        return None;
    };
    let regions = [
        (Site::Target, Some(&buffers.target)),
        (Site::Draft, buffers.draft.as_ref()),
    ];
    let mut total = 0u32;
    for (site, buffer) in regions
        .into_iter()
        .filter_map(|(site, buffer)| buffer.map(|b| (site, b)))
    {
        let mut word = [0u8; 4];
        match s.readback().read(
            crate::session::readback::Site::VerifyMismatches,
            &mut word,
            buffer.verify(),
        ) {
            Ok(()) => total = total.saturating_add(u32::from_le_bytes(word)),
            Err(error) => {
                serve_err!(
                    "[ verify ] reading the {} mismatch word failed: {error}",
                    site.label()
                );
                return None;
            }
        }
    }
    Some(total)
}

/// Emit the `EMBER_TRACE_REPEAT_LOGITS` receipts for one committed round.
///
/// The caller has already validated the committed token vector and is on the
/// single-lane speculative path; this finds the rank-0 trace state and lets it
/// read the round's post-rendezvous snapshot. The default boot has no trace
/// state, so this is one `Option` chain and returns.
#[allow(clippy::too_many_arguments)]
pub(crate) fn trace_repeat_round(
    s: &mut crate::Session,
    request_id: &str,
    graph: &str,
    path: &'static str,
    sequence: i64,
    offered: usize,
    accepted: usize,
    generated_before: u64,
    committed: &[u32],
) {
    let Some(buffers) = s.logits_gather.as_mut() else {
        return;
    };
    let Some(trace) = buffers.repeat.as_mut() else {
        return;
    };
    trace.emit_round(
        crate::session::readback::Device::new(&s.cuda, &s.readback),
        request_id,
        graph,
        path,
        sequence,
        offered,
        accepted,
        generated_before,
        committed,
    );
}

/// The two entry points, loaded at most once per session.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Kernels {
    pub(crate) dst: ember_cuda::Function,
    pub(crate) rendezvous: ember_cuda::Function,
    pub(crate) compare: Option<ember_cuda::Function>,
}

/// Load the fast-gather module, or leave the graph on the package's kernel.
pub(crate) fn kernels(s: &mut crate::Session) -> Option<Kernels> {
    let cuda = &s.cuda;
    let (dst, rendezvous, compare) = resolve_kernels(
        &mut s.logits_gather_tried,
        &mut s.modules,
        |image| cuda.load_module(image),
        |module, name| cuda.function(module, name),
    )?;
    // `logits_gather.ptx` is verified leaf-only (zero `call` instructions), so
    // `CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES` bounds each entry's per-thread stack.
    let local_bound = (|| -> anyhow::Result<u32> {
        let mut max_local = cuda.function_local_bytes(&dst)?;
        max_local = max_local.max(cuda.function_local_bytes(&rendezvous)?);
        if let Some(cmp) = compare.as_ref() {
            max_local = max_local.max(cuda.function_local_bytes(cmp)?);
        }
        Ok(max_local)
    })();
    let stack_ok = match local_bound {
        Ok(max_local) => s.stack_limit.ensure_for_leaf_ptx(cuda, MODULE, max_local),
        Err(_) => s.stack_limit.ensure_for_unverified_ptx(cuda, MODULE),
    };
    if let Err(error) = stack_ok {
        serve_err!(
            "[  warn  ] Logits gather. stack-limit check failed, keeping the package's AllGatherHeads: {error}"
        );
        return None;
    }
    Some(Kernels {
        dst,
        rendezvous,
        compare,
    })
}

/// Load the module once and resolve its entry points.
///
/// The loader and function lookup are injected so a rejected image can be
/// tested without a CUDA context: a rejected image must leave the module
/// cache empty, and every later call must return `None` instead of retrying.
fn resolve_kernels<M, F>(
    tried: &mut bool,
    modules: &mut std::collections::HashMap<String, M>,
    load: impl FnOnce(&[u8]) -> anyhow::Result<M>,
    function: impl Fn(&M, &str) -> anyhow::Result<F>,
) -> Option<(F, F, Option<F>)> {
    if !*tried {
        *tried = true;
        match load(&image()) {
            Ok(module) => {
                modules.insert(MODULE.to_string(), module);
                serve_out!(
                    "[    OK    ] Logits gather. fast gather module loaded (driver PTX JIT)"
                );
            }
            Err(error) => {
                serve_err!(
                    "[  warn  ] Logits gather. fast gather module unavailable, keeping the \
                     package's AllGatherHeads: {error}"
                );
            }
        }
    }
    let module = modules.get(MODULE)?;
    let dst = function(module, DST_KERNEL).ok()?;
    let rendezvous = function(module, RENDEZVOUS_KERNEL).ok()?;
    let compare = match function(module, COMPARE_KERNEL) {
        Ok(function) => Some(function),
        Err(error) => {
            if verify_enabled() {
                serve_err!("[ verify ] compare kernel did not resolve: {error}");
            }
            None
        }
    };
    Some((dst, rendezvous, compare))
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod compact_tests {
    use super::*;
    use ember_core::{Edge, Slot};

    fn test_buffers() -> Buffers {
        Buffers {
            target: Buffer::new(
                [
                    0x10_0000_0000,
                    0x20_0000_0000,
                    0x30_0000_0000,
                    0x40_0000_0000,
                ],
                1,
                MAX_BYTES,
            ),
            draft: Some(Buffer::new(
                [
                    0x50_0000_0000,
                    0x60_0000_0000,
                    0x70_0000_0000,
                    0x80_0000_0000,
                ],
                1,
                DRAFT_BYTES,
            )),
            repeat: None,
        }
    }

    fn gather_node(cat: u64, src: u64, out: u64, batch: u32, heads: u32, packs: u32) -> Record {
        let mut args = Vec::with_capacity(38);
        args.push(src.to_le_bytes().to_vec());
        args.push(out.to_le_bytes().to_vec());
        for k in 0..32u64 {
            args.push((0x9000_0000u64 + k * 64).to_le_bytes().to_vec());
        }
        args.push(batch.to_le_bytes().to_vec());
        args.push(heads.to_le_bytes().to_vec());
        args.push(packs.to_le_bytes().to_vec());
        args.push(16u32.to_le_bytes().to_vec());
        Record::Node(Node {
            catalog: cat,
            grid: [16, 1, 1],
            block: [256, 1, 1],
            shared: 0,
            args,
            slots: Vec::new(),
        })
    }

    fn consumer_node(cat: u64, ptrs: &[u64]) -> Record {
        Record::Node(Node {
            catalog: cat,
            grid: [1, 1, 1],
            block: [128, 1, 1],
            shared: 0,
            args: ptrs.iter().map(|p| p.to_le_bytes().to_vec()).collect(),
            slots: Vec::new(),
        })
    }

    fn assert_select_parity(
        graph: &Graph,
        catalog: &[CatalogRow],
        devices: &[DeviceRange<'_>],
        name: &str,
        buffers: &Buffers,
    ) {
        let blob = graph.encode();
        let compact = CompactGraph::parse(&blob).expect("compact parse");
        let expected = select(graph, catalog, devices, name, buffers);
        let actual = select_compact(&compact, catalog, devices, name, buffers);
        assert_eq!(actual, expected, "select_compact mismatch on {name}");
    }

    #[test]
    fn select_compact_matches_select_across_claims_dual_site_and_refusals() {
        let catalog = vec![
            CatalogRow {
                module: "m".into(),
                function: "AllGatherHeadsLaunch".into(),
                attrs: Vec::new(),
                kinds: Vec::new(),
            },
            CatalogRow {
                module: "m".into(),
                function: "sampler_consume".into(),
                attrs: Vec::new(),
                kinds: Vec::new(),
            },
        ];
        let target_out = 0x0001_0000_0000u64;
        let draft_out = 0x0002_0000_0000u64;
        let devices = vec![
            DeviceRange {
                name: "logits_dev",
                va: target_out,
            },
            DeviceRange {
                name: "draft_dev",
                va: draft_out,
            },
            DeviceRange {
                name: "other_dev",
                va: 0x0003_0000_0000,
            },
        ];
        let bufs = test_buffers();

        // 1. Dense decode4 fast-gather claim with 3 consumers (including shard offset),
        //    covering bind, and trailing edges.
        let shard = u64::from(EXPECTED_LOCAL_PACKS) * 16;
        let dense = Graph {
            records: vec![
                gather_node(0, 0x0005_0000_0000, target_out, 4, 1010, 8),
                consumer_node(1, &[target_out, target_out + shard]),
                consumer_node(1, &[target_out + 2 * WORLD_ROW_BYTES]),
                consumer_node(1, &[target_out + 3 * WORLD_ROW_BYTES]),
                Record::Bind(Bind {
                    dst: "logits_dev".into(),
                    dst_offset: 0,
                    src: "other_dev".into(),
                    src_offset: 0,
                    size: 6 * WORLD_ROW_BYTES,
                }),
                Record::Edge(Edge {
                    from: 0,
                    to: 1,
                    tag: [0; 8],
                }),
            ],
        };
        let dense_sel = select(&dense, &catalog, &devices, "decode4", &bufs)
            .expect("dense ok")
            .expect("dense claimed");
        assert_eq!(dense_sel.plans.len(), 1);
        assert_eq!(dense_sel.plans[0].consumers.len(), 3);
        assert_eq!(dense_sel.plans[0].binds.len(), 1);
        assert_select_parity(&dense, &catalog, &devices, "decode4", &bufs);

        // 2. Dual-site packed speculative graph (target + draft both claimed,
        //    plus a consumer reading both tensors and a cross-site bind).
        let spec_name = "packed-speculative1x8-drafts7-tokens8";
        let spec = Graph {
            records: vec![
                gather_node(0, 0x0005_1000_0000, target_out, 8, 1010, 8),
                gather_node(0, 0x0005_2000_0000, draft_out, 7, 505, 8),
                consumer_node(1, &[target_out, draft_out + DRAFT_ROW_BYTES]),
                Record::Bind(Bind {
                    dst: "logits_dev".into(),
                    dst_offset: 0,
                    src: "draft_dev".into(),
                    src_offset: 0,
                    size: DRAFT_WORLD_ROW_BYTES,
                }),
                Record::Edge(Edge {
                    from: 0,
                    to: 2,
                    tag: [0; 8],
                }),
            ],
        };
        let spec_sel = select(&spec, &catalog, &devices, spec_name, &bufs)
            .expect("spec ok")
            .expect("spec claimed");
        assert_eq!(spec_sel.plans.len(), 2);
        assert_select_parity(&spec, &catalog, &devices, spec_name, &bufs);

        // 3. StaleReference via >64B TMA slot blob (exercises AVX2 RangeScanner).
        let mut tma_blob = vec![0u8; 128];
        tma_blob[73..81].copy_from_slice(&(target_out + 123).to_le_bytes());
        let mut stale_slot = dense.clone();
        stale_slot.records.insert(
            4,
            Record::Node(Node {
                catalog: 1,
                grid: [1, 1, 1],
                block: [32, 1, 1],
                shared: 0,
                args: Vec::new(),
                slots: vec![Slot {
                    index: 1,
                    blob: tma_blob,
                }],
            }),
        );
        assert!(matches!(
            select(&stale_slot, &catalog, &devices, "decode4", &bufs),
            Err(Refusal::StaleReference(_))
        ));
        assert_select_parity(&stale_slot, &catalog, &devices, "decode4", &bufs);

        // 4. BindTail refusal (reference into covering bind's tail).
        let mut tail_ref = dense.clone();
        tail_ref.records.insert(
            4,
            consumer_node(1, &[target_out + 4 * WORLD_ROW_BYTES + 64]),
        );
        assert!(matches!(
            select(&tail_ref, &catalog, &devices, "decode4", &bufs),
            Err(Refusal::BindTail(_))
        ));
        assert_select_parity(&tail_ref, &catalog, &devices, "decode4", &bufs);

        // 5. ForeignLayout, InterleavedEdges, and SplitBind refusals.
        let foreign = Graph {
            records: vec![
                gather_node(0, 0x0005_0000_0000, target_out, 4, 999, 8),
                consumer_node(1, &[target_out]),
                consumer_node(1, &[target_out]),
                consumer_node(1, &[target_out]),
            ],
        };
        assert!(matches!(
            select(&foreign, &catalog, &devices, "decode4", &bufs),
            Err(Refusal::ForeignLayout(_))
        ));
        assert_select_parity(&foreign, &catalog, &devices, "decode4", &bufs);

        let mut interleaved = dense.clone();
        interleaved.records.insert(
            1,
            Record::Edge(Edge {
                from: 0,
                to: 2,
                tag: [0; 8],
            }),
        );
        assert!(matches!(
            select(&interleaved, &catalog, &devices, "decode4", &bufs),
            Err(Refusal::InterleavedEdges)
        ));
        assert_select_parity(&interleaved, &catalog, &devices, "decode4", &bufs);

        // 6. Real decode1 fixture parity.
        let fixture_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/graph-28-decode1.bin");
        let fixture_blob = std::fs::read(fixture_path).expect("graph-28-decode1.bin");
        let full_fix = Graph::parse(&fixture_blob).expect("parse fixture");
        let compact_fix = CompactGraph::parse(&fixture_blob).expect("compact fixture");
        assert_eq!(
            select_compact(&compact_fix, &catalog, &devices, "decode1", &bufs),
            select(&full_fix, &catalog, &devices, "decode1", &bufs),
        );
    }

    #[test]
    fn range_scanner_avx2_matches_scalar_across_offsets_and_decoys() {
        let lo = 0x7f12_3400_0000u64;
        let hi = lo + 0x0000_0020_0000u64;
        let scanner = RangeScanner::new(lo, hi);
        let scalar = |blob: &[u8]| -> Option<u64> {
            blob.windows(8).find_map(|w| {
                let v = u64::from_le_bytes(w.try_into().unwrap());
                (v >= lo && v < hi).then_some(v)
            })
        };
        for len in [8usize, 15, 31, 32, 38, 39, 40, 64, 95, 96, 128, 160] {
            // Fill with decoy anchor byte (0x7f) everywhere so every lane triggers
            // the AVX2/SWAR check without matching `[lo, hi)`.
            let base = vec![0x7fu8; len];
            assert_eq!(scanner.find_first(&base), None);
            for pos in 0..=len - 8 {
                let mut blob = base.clone();
                let target = lo + ((pos as u64 * 17) % (hi - lo));
                blob[pos..pos + 8].copy_from_slice(&target.to_le_bytes());
                assert_eq!(
                    scanner.find_first(&blob),
                    scalar(&blob),
                    "mismatch at len={len}, pos={pos}"
                );
            }
        }
    }
}
