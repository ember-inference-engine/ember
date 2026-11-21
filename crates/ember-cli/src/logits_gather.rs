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
//! (the standalone bit-exact check is the standalone bit-exact check).
//!
//! Ordinary stores into a peer's buffer at the owner's VA are used, not a
//! second mapping: `Cuda::map_at` creates the physical allocation and
//! `Cuda::set_access` grants every rank's device, so a kernel on rank `r` can
//! write rank `s`'s buffer at rank `s`'s VA. Each region's four output buffers
//! are allocated once at boot, one per rank, and published through the
//! same-process `RankWorld`; the 128-B tail past each region holds its
//! rendezvous counters and its verification mismatch word.
//!
//! The fast chain is the default on the dense `decodeN` graphs it was
//! validated on; `EMBER_LOGITS_GATHER=package` restores the signed
//! `AllGatherHeadsLaunch`. A site is patched only when one node has the
//! 38-argument gather ABI, its batch equals that site's declared row count,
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
//! The two regions never alias. The shared target region defaults to the dense
//! capacity. `EMBER_LOGITS_GATHER=wide` sizes it from every eligible graph in
//! the directory, including lazy graphs, before publishing peer addresses. Each
//! rank publishes its logical capacity, not the rounded mapping, so ranks
//! that disagree fall back. The draft site writes into a second 2,068,480-B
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

use ember_core::{CatalogRow, Graph, Node, Record};

/// `EMBER_TRACE_REPEAT_LOGITS`: the default-off per-token target-row receipt.
pub(crate) mod repeat_logits;

/// Reserved module name in the session's module table.
pub(crate) const MODULE: &str = "ember-logits-gather";
/// One-destination copy entry point.
pub(crate) const DST_KERNEL: &str = "ember_logits_gather_dst";
/// Cross-rank rendezvous entry point.
pub(crate) const RENDEZVOUS_KERNEL: &str = "ember_logits_gather_rendezvous";
/// Verification-only comparison against the package gather's old output.
pub(crate) const COMPARE_KERNEL: &str = "ember_logits_gather_compare";

/// PTX image, regenerated by the PTX build script.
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
/// `uint4` count plus one full grid step must fit. [`target_bytes`] never
/// sizes the region for a graph above it, and [`select`] never scans or
/// launches one.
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
/// Smallest target region, and the offset of the counter area for a session
/// that declares no wider graph: [`MAX_ROWS`] gathered rows. [`target_bytes`]
/// enlarges the region to the widest target graph the directory declares.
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
/// The largest draft row count a graph name can reach: `SpecGraph` bounds
/// `drafts <= width <= 8`.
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

/// Which gather a graph build may use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    /// Four one-destination copy launches plus the rendezvous (the default).
    Fast,
    /// The same chain, with capacity for wide speculative targets.
    Wide,
    /// The signed package's `AllGatherHeadsLaunch`.
    Package,
}

impl Mode {
    /// Unset or empty is [`Mode::Fast`]. Only `wide` enables larger targets.
    /// An unrecognized value is reported and resolves to the package gather.
    pub(crate) fn parse(value: Option<&str>) -> Result<Self, String> {
        let Some(raw) = value.map(str::trim).filter(|raw| !raw.is_empty()) else {
            return Ok(Self::Fast);
        };
        match raw.to_ascii_lowercase().as_str() {
            "fast" | "1" | "true" | "on" => Ok(Self::Fast),
            "wide" => Ok(Self::Wide),
            "package" | "0" | "false" | "off" => Ok(Self::Package),
            _ => Err(raw.to_string()),
        }
    }

    /// Resolve the operator switch once per session.
    pub(crate) fn selected() -> Self {
        Self::resolve(std::env::var("EMBER_LOGITS_GATHER").ok())
    }

    /// Resolve one environment value. `selected` reads the process
    /// environment; this split keeps every branch (unset, empty, explicit
    /// package, unrecognised value) testable without mutating the process.
    fn resolve(raw: Option<String>) -> Self {
        match Self::parse(raw.as_deref()) {
            Ok(mode) => mode,
            Err(value) => {
                serve_err!(
                    "[  warn  ] Logits gather. EMBER_LOGITS_GATHER={value} is not \
                     fast|wide|package; keeping the signed AllGatherHeadsLaunch"
                );
                Self::Package
            }
        }
    }

    /// Whether this mode may build the fast chain.
    pub(crate) fn fast(self) -> bool {
        self != Self::Package
    }

    /// Size once at boot, before any peer publishes the target buffer's address.
    pub(crate) fn target_capacity<'a>(self, declared: impl IntoIterator<Item = &'a str>) -> u64 {
        if self == Self::Wide {
            target_bytes(declared)
        } else {
            MAX_BYTES
        }
    }
}

/// Verification arm switch. An empty assignment (`EMBER_LOGITS_VERIFY=`) is
/// off; a boot script that always exports the name must not silently turn the
/// package gather back on.
pub(crate) fn verify_enabled() -> bool {
    std::env::var("EMBER_LOGITS_VERIFY")
        .map(|value| {
            let value = value.trim();
            !value.is_empty() && value != "0"
        })
        .unwrap_or(false)
}

/// One rank's peer-visible gathered buffer plus the world's VA table.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Buffer {
    /// This rank's buffer (equal to `peers[rank]`).
    pub(crate) local: u64,
    /// Every rank's buffer at its owner's VA, indexed by rank.
    pub(crate) peers: [u64; WORLD],
    pub(crate) rank: usize,
    /// The gathered region's capacity in bytes: the session's target capacity
    /// ([`target_bytes`]) for the target layout, [`DRAFT_BYTES`] for the draft
    /// one. The counters start past it at [`TAIL_BYTES`].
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
/// The target region is the shared gathered-logits buffer, enlarged for declared
/// graphs only in wide mode. The draft region is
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
/// in `[out + gathered, start + size` are no longer written. A record left in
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
    fn overrides_skip(&self) -> bool {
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

/// The per-rank target region for a session declaring `declared`: the widest
/// claimable graph in the directory (lazy ones included), never below
/// [`MAX_BYTES`], because one record may cover the whole shared tensor. Names
/// above [`MAX_ROWS`] (dense) or [`MAX_TARGET_ROWS`] cannot claim and are
/// skipped.
fn target_bytes<'a>(declared: impl IntoIterator<Item = &'a str>) -> u64 {
    declared
        .into_iter()
        .filter_map(ember_core::mtp::SpecGraph::from_name)
        .filter_map(|graph| u32::try_from(graph.packed).ok())
        .filter(|&rows| rows <= MAX_TARGET_ROWS)
        .fold(MAX_BYTES, |bytes, rows| {
            bytes.max(u64::from(rows) * WORLD_ROW_BYTES)
        })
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
/// Returns `Ok(None)` for a graph this switch does not cover (a non-`decodeN`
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
pub(crate) fn select(
    graph: &Graph,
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
    if !edges_are_trailing(graph) {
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
    for (index, record) in graph.records.iter().enumerate() {
        let Record::Node(node) = record else {
            continue;
        };
        let Some(row) = catalog.get(node.catalog as usize) else {
            continue;
        };
        if !row.function.contains("AllGatherHeadsLaunch") {
            continue;
        }
        let Some(abi) = gather_abi(node) else {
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
                        catalog,
                        index,
                        scan.gate.rows,
                        scan.gate.min_consumers,
                        scan.gate.buffer.local,
                        expected.local_packs(),
                    ),
                    other_batches: other_gather_batches(graph, catalog, index),
                }));
                continue;
            }
            let binds = match relocated_references(
                graph,
                index,
                abi.out,
                need,
                row_bytes,
                scan.gate.buffer.bytes,
                catalog,
                devices,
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
/// delta when it starts inside `[out, out + bytes`. That range may cover the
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
/// Every other record is scanned for a reference to `[out, out + bytes`: an
/// unaligned pointer (`out + n`), a pointer embedded in a packed argument or
/// attribute blob, a memset destination, or an unidentified meta record. Any
/// such reference makes the graph keep the package node; rewriting only the
/// whole aligned arguments would leave it reading stale bytes. A refusal names
/// the record so the boot line reports the shape instead of only its index.
fn relocated_references(
    graph: &Graph,
    gather: usize,
    out: u64,
    bytes: u64,
    stride: u64,
    capacity: u64,
    catalog: &[CatalogRow],
    devices: &[DeviceRange<'_>],
    replacement: u64,
) -> Result<Vec<BindRelocation>, Refusal> {
    let end = out.saturating_add(bytes);
    // The offset of `value` in the old gathered buffer, if any.
    let offset = |value: u64| (value >= out && value < end).then(|| value - out);
    // A whole 8-byte argument the builder relocates: the output or an aligned
    // row/shard slice of it.
    let rewritten = |arg: &[u8]| -> bool {
        arg.len() == 8
            && offset(u64::from_le_bytes(arg.try_into().expect("eight bytes")))
                .is_some_and(|delta| stride > 0 && delta % stride == 0)
    };
    // The first in-range word of a blob, for the record detail.
    let contains = |blob: &[u8]| -> Option<u64> {
        blob.windows(8)
            .find_map(|word| offset(u64::from_le_bytes(word.try_into().expect("eight bytes"))))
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
    for (index, record) in graph.records.iter().enumerate() {
        if index == gather {
            continue;
        }
        match record {
            Record::Node(node) => {
                let function = catalog
                    .get(node.catalog as usize)
                    .map(|row| row.function.clone());
                for (arg_index, arg) in node.args.iter().enumerate() {
                    if rewritten(arg) {
                        continue;
                    }
                    if let Some(delta) = contains(arg) {
                        return Err(stale(index, "node", function, Some(arg_index), Some(delta)));
                    }
                }
                if let Some(delta) = node.slots.iter().find_map(|slot| contains(&slot.blob)) {
                    return Err(stale(index, "node slot", function, None, Some(delta)));
                }
            }
            Record::Bind(bind) => {
                let mut relocation = BindRelocation {
                    index,
                    dst: None,
                    src: None,
                };
                for (kind, name, at, side) in [
                    ("bind src", &bind.src, bind.src_offset, false),
                    ("bind dst", &bind.dst, bind.dst_offset, true),
                ] {
                    let Some(start) = devices
                        .iter()
                        .find(|device| device.name == name)
                        .map(|device| device.va.saturating_add(at))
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
            Record::Memset(memset) => {
                let bytes = memset.bytes();
                if overlaps(devices, &memset.dst, memset.dst_offset, bytes, out, end) {
                    let start = devices
                        .iter()
                        .find(|device| device.name == memset.dst)
                        .map(|device| device.va.saturating_add(memset.dst_offset));
                    return Err(stale(index, "memset", None, None, start.and_then(offset)));
                }
            }
            Record::Meta(blob) => {
                if let Some(delta) = contains(blob) {
                    return Err(stale(index, "meta", None, None, Some(delta)));
                }
            }
            Record::EventWait(wait) => {
                if let Some(delta) = contains(&wait.raw) {
                    return Err(stale(index, "event wait", None, None, Some(delta)));
                }
            }
            Record::Edge(_) => {}
        }
    }
    if !covers.is_empty() {
        covering_tails(graph, gather, out, end, &covers, &binds, catalog, devices)?;
    }
    Ok(binds)
}

/// Prove that no record the plan leaves in place names the bytes a covering
/// bind writes past the gathered tensor.
///
/// A covering destination moves whole to the fast buffer, so the package
/// addresses in `[out + gathered, start + size` are no longer written. A
/// record that still names one of them — a node argument or attribute blob, a
/// memset destination, a meta or event-wait blob, or a bind side the plan does
/// not relocate — would read or write package memory the fast path never
/// touches, so the graph keeps the package node.
fn covering_tails(
    graph: &Graph,
    gather: usize,
    out: u64,
    end: u64,
    covers: &[CoveringBind],
    binds: &[BindRelocation],
    catalog: &[CatalogRow],
    devices: &[DeviceRange<'_>],
) -> Result<(), Refusal> {
    let tail = |value: u64| {
        covers
            .iter()
            .find(|cover| value >= end && value < cover.stop)
            .copied()
    };
    let named = |blob: &[u8]| -> Option<(CoveringBind, u64)> {
        blob.windows(8).find_map(|word| {
            let value = u64::from_le_bytes(word.try_into().expect("eight bytes"));
            tail(value).map(|cover| (cover, value - out))
        })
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
    for (index, record) in graph.records.iter().enumerate() {
        if index == gather {
            continue;
        }
        match record {
            Record::Node(node) => {
                let function = catalog
                    .get(node.catalog as usize)
                    .map(|row| row.function.clone());
                for (arg_index, arg) in node.args.iter().enumerate() {
                    if let Some((cover, offset)) = named(arg) {
                        return Err(refuse(
                            cover,
                            stale(index, "node", function, Some(arg_index), Some(offset)),
                        ));
                    }
                }
                if let Some((cover, offset)) = node.slots.iter().find_map(|slot| named(&slot.blob))
                {
                    return Err(refuse(
                        cover,
                        stale(index, "node slot", function, None, Some(offset)),
                    ));
                }
            }
            Record::Bind(bind) => {
                let relocation = binds.iter().find(|entry| entry.index == index);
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
                    let Some(start) = devices
                        .iter()
                        .find(|device| device.name == name)
                        .map(|device| device.va.saturating_add(at))
                    else {
                        continue;
                    };
                    let stop = start.saturating_add(bind.size);
                    if bind.size == 0 {
                        continue;
                    }
                    if let Some(cover) =
                        covers.iter().find(|cover| start < cover.stop && end < stop)
                    {
                        return Err(refuse(
                            *cover,
                            stale(index, kind, None, None, (start >= out).then(|| start - out)),
                        ));
                    }
                }
            }
            Record::Memset(memset) => {
                let size = memset.bytes();
                if size == 0 {
                    continue;
                }
                let start = devices
                    .iter()
                    .find(|device| device.name == memset.dst)
                    .map(|device| device.va.saturating_add(memset.dst_offset));
                if let Some(cover) = covers.iter().find(|cover| {
                    start
                        .is_some_and(|start| start < cover.stop && end < start.saturating_add(size))
                }) {
                    return Err(refuse(
                        *cover,
                        stale(
                            index,
                            "memset",
                            None,
                            None,
                            start.and_then(|start| (start >= out).then(|| start - out)),
                        ),
                    ));
                }
            }
            Record::Meta(blob) => {
                if let Some((cover, offset)) = named(blob) {
                    return Err(refuse(
                        cover,
                        stale(index, "meta", None, None, Some(offset)),
                    ));
                }
            }
            Record::EventWait(wait) => {
                if let Some((cover, offset)) = named(&wait.raw) {
                    return Err(refuse(
                        cover,
                        stale(index, "event wait", None, None, Some(offset)),
                    ));
                }
            }
            Record::Edge(_) => {}
        }
    }
    Ok(())
}

/// Whether every `Record::Edge` follows every other record.
///
/// The builder pushes one entry per non-edge record and resolves edges by
/// record index (`session.rs`), so the two index spaces coincide only for this
/// layout. A [`Plan`] names records by `graph.records` index, which is why
/// [`select`] refuses a graph that interleaves an edge.
fn edges_are_trailing(graph: &Graph) -> bool {
    let first_edge = graph
        .records
        .iter()
        .position(|record| matches!(record, Record::Edge(_)));
    let last_other = graph
        .records
        .iter()
        .rposition(|record| !matches!(record, Record::Edge(_)));
    match (first_edge, last_other) {
        (Some(edge), Some(other)) => edge > other,
        _ => true,
    }
}

/// Every batch of the graph's `AllGatherHeadsLaunch` nodes other than
/// `except`, sorted and deduplicated.
fn other_gather_batches(graph: &Graph, catalog: &[CatalogRow], except: usize) -> Vec<u32> {
    let mut batches = Vec::new();
    for (index, record) in graph.records.iter().enumerate() {
        if index == except {
            continue;
        }
        let Record::Node(node) = record else {
            continue;
        };
        let Some(row) = catalog.get(node.catalog as usize) else {
            continue;
        };
        if !row.function.contains("AllGatherHeadsLaunch") {
            continue;
        }
        let Some(abi) = gather_abi(node) else {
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
fn later_frozen_gather(
    graph: &Graph,
    catalog: &[CatalogRow],
    after: usize,
    rows: u32,
    min_consumers: usize,
    local: u64,
    expected_packs: u32,
) -> Option<(usize, usize)> {
    graph
        .records
        .iter()
        .enumerate()
        .skip(after + 1)
        .find_map(|(index, record)| {
            let Record::Node(node) = record else {
                return None;
            };
            let row = catalog.get(node.catalog as usize)?;
            if !row.function.contains("AllGatherHeadsLaunch") {
                return None;
            }
            let abi = gather_abi(node)?;
            if abi.batch != rows || abi.local_packs != expected_packs {
                return None;
            }
            let stride = u64::from(abi.local_packs) * 16;
            let bytes = u64::from(rows) * u64::from(WORLD as u32) * stride;
            let consumers = output_consumers(graph, index, abi.out, bytes, stride, local);
            (consumers.len() < min_consumers).then_some((index, consumers.len()))
        })
}

/// Whether `name + offset` for `size` bytes overlaps `[out, end`.
fn overlaps(
    devices: &[DeviceRange<'_>],
    name: &str,
    offset: u64,
    size: u64,
    out: u64,
    end: u64,
) -> bool {
    if size == 0 {
        return false;
    }
    let Some(device) = devices.iter().find(|device| device.name == name) else {
        return false;
    };
    let start = device.va.saturating_add(offset);
    start < end && out < start.saturating_add(size)
}

/// Apply the operator switch to [`select`]: `package` never claims a node,
/// and a fast mode with no mapped buffer has nothing to write into.
pub(crate) fn plan_for(
    mode: Mode,
    buffers: Option<&Buffers>,
    graph: &Graph,
    catalog: &[CatalogRow],
    devices: &[DeviceRange<'_>],
    name: &str,
) -> Result<Option<Selection>, Refusal> {
    match (mode, buffers) {
        (Mode::Package, _) | (_, None) => Ok(None),
        (_, Some(buffers)) => select(graph, catalog, devices, name, buffers),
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
/// claims; a speculative `P` must also fit the region [`target_bytes`] sized.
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
/// built, so a wide graph whose draft site claims appears under `fast`.
pub(crate) fn boot_line(
    mode: Mode,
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
            None if mode.fast() && covers(name, buffers) => first_build.push(name),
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
    let head = match (mode, buffers) {
        (Mode::Fast | Mode::Wide, Some(_)) => "Logits gather. fast".to_string(),
        (Mode::Fast | Mode::Wide, None) => format!(
            "Logits gather. package (fast gather unavailable: {})",
            note.unwrap_or("no peer-visible buffer on this session")
        ),
        (Mode::Package, _) => "Logits gather. package (EMBER_LOGITS_GATHER=package)".to_string(),
    };
    if groups.is_empty() {
        format!("{head}: no decodeN or speculative graph is declared")
    } else {
        let count = fast.len() + package.len() + first_build.len();
        format!("{head}: {} ({count} graph(s))", groups.join("; "))
    }
}

/// One word for the consolidated serving receipt: what the gather actually
/// does on this boot. `fast` is the four-launch chain; `package` is the signed
/// node, whether the operator asked for it or the fast buffer (or a covered
/// graph's shape) was unavailable. [`boot_line`] names the per-graph detail.
pub(crate) fn effective_label(s: &crate::Session) -> &'static str {
    match (s.logits_gather_mode, s.logits_gather.as_ref()) {
        (Mode::Fast | Mode::Wide, Some(_)) => "fast",
        _ => "package",
    }
}

/// Emit [`boot_line`] once per session.
pub(crate) fn log_boot_line(s: &mut crate::Session) {
    if !s.logits_gather_boot.take() {
        return;
    }
    let declared: Vec<String> = s.dir.graphs.iter().map(|row| row.name.clone()).collect();
    let line = boot_line(
        s.logits_gather_mode,
        s.logits_gather.as_ref(),
        s.logits_gather_note.as_deref(),
        &declared,
        &s.logits_gather_routes,
    );
    if s.logits_gather_mode.fast() && s.logits_gather.is_none() {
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

fn gather_abi(node: &Node) -> Option<GatherAbi> {
    if node.args.len() != 38 {
        return None;
    }
    if !node.args[..34].iter().all(|arg| arg.len() == 8) {
        return None;
    }
    if !node.args[34..].iter().all(|arg| arg.len() == 4) {
        return None;
    }
    let word = |i: usize| -> Option<u64> {
        Some(u64::from_le_bytes(node.args[i].as_slice().try_into().ok()?))
    };
    let scalar = |i: usize| -> Option<u32> {
        Some(u32::from_le_bytes(node.args[i].as_slice().try_into().ok()?))
    };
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
fn output_consumers(
    graph: &Graph,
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
    for (index, record) in graph.records.iter().enumerate() {
        if index == gather {
            continue;
        }
        let Record::Node(node) = record else {
            continue;
        };
        let hits: Vec<(usize, u64)> = node
            .args
            .iter()
            .enumerate()
            .filter_map(|(i, arg)| delta(arg).map(|delta| (i, delta)))
            .collect();
        if hits.is_empty() {
            continue;
        }
        let mut args = node.args.clone();
        for (i, delta) in hits {
            args[i] = replacement.wrapping_add(delta).to_le_bytes().to_vec();
        }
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
/// The rows occupy `[va, va + bytes`; the counters and the verification word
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

/// Allocate this rank's two gathered regions and publish their capacities.
///
/// `target_bytes` is the capacity [`target_bytes`] computed from the declared
/// graphs. A target mapping failure publishes `None` and every rank keeps the
/// package gather; a draft failure publishes `None` only into the draft table,
/// so the target still claims. Every rank publishes into both tables, or its
/// peers wait forever. A publication error is returned: a rank cannot pick a
/// path the others did not.
pub(crate) fn allocate(
    cuda: &ember_cuda::Cuda,
    world: &crate::rank_group::RankWorld,
    rank: usize,
    target_bytes: u64,
) -> anyhow::Result<Option<Buffers>> {
    let gran = cuda.granularity()? as u64;
    let target = match map_region(cuda, gran, target_bytes) {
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
    let target_table = world.publish_peer_buffer(rank, target.map(|va| (va, target_bytes)))?;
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
    let Some(target) = buffer_from_table(&target_table, rank, target_bytes) else {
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
    /// `EMBER_LOGITS_GATHER=package`, or an unrecognised value.
    Package,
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
    mode: Mode,
    world_rank: Option<usize>,
    allocate: impl FnOnce(usize) -> anyhow::Result<Option<Buffers>>,
) -> anyhow::Result<Boot> {
    if !mode.fast() {
        return Ok(Boot::Package);
    }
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
        match s.cuda.copy_dtoh(&mut word, buffer.verify()) {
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
        &s.cuda,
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
    let force_bad = std::env::var_os("EMBER_LOGITS_GATHER_BAD_IMAGE").is_some();
    let cuda = &s.cuda;
    let (dst, rendezvous, compare) = resolve_kernels(
        &mut s.logits_gather_tried,
        &mut s.modules,
        force_bad,
        |image| cuda.load_module(image),
        |module, name| cuda.function(module, name),
    )?;
    Some(Kernels {
        dst,
        rendezvous,
        compare,
    })
}

/// Load the module once and resolve its entry points.
///
/// The loader and function lookup are injected so the forced-failure seam can
/// be tested without a CUDA context: a rejected image must leave the module
/// cache empty, and every later call must return `None` instead of retrying.
fn resolve_kernels<M, F>(
    tried: &mut bool,
    modules: &mut std::collections::HashMap<String, M>,
    force_bad: bool,
    load: impl FnOnce(&[u8]) -> anyhow::Result<M>,
    function: impl Fn(&M, &str) -> anyhow::Result<F>,
) -> Option<(F, F, Option<F>)> {
    if !*tried {
        *tried = true;
        // Forced-failure seam for the integration test: every matched graph
        // must keep the package's kernel when the image is rejected.
        let image = if force_bad {
            b"not a PTX image\0".to_vec()
        } else {
            image()
        };
        match load(&image) {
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
