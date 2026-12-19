//! The dense/joiner/speculative launch ladders and `plan_ladder`; moved out of `serve.rs` unchanged (wave 0).
use super::*;
mod catalogue;
pub(crate) use catalogue::effective_boot_seed_margin;
#[cfg(test)]
pub(crate) use catalogue::narrow_graph_batch_capacity;

enum PrefetchedLadderGraph<'a> {
    Prebuilt(crate::session::graph_parallel::ReadyPrebuiltGraph<'a>),
    Loaded(crate::session::graph_batch::LoadedGraph),
}

/// The catalogue's seed priority. The first short request names the state
/// family; a cold long prompt names `prefill4096`; everything else seats behind
/// them, so a memory shortfall inside a tier keeps the first-request rungs.
///
/// Tier two uses the same order to put the graphs a request is most likely to
/// name first: the one-lane speculative family the controller opens with, then
/// `resume*` (the cached-turn path), then the other state widths, then the
/// prefill rungs, then the wider speculative shapes, and vision/audio last.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum SeedPriority {
    SpecStart = 0,
    Resume = 1,
    State = 2,
    Prefill = 3,
    Speculative = 4,
    Rest = 5,
    Media = 6,
}

/// Whether the boot uploads this graph family's executable to the device.
///
/// The upload runs asynchronously on `self.stream` during the seed pass so GPU
/// DMA overlaps with CPU graph construction and instantiation: the 4k prefill
/// rung uploads before `/health`, and every other prefill rung plus the
/// tier-two speculative families (`SpecStart` and `Speculative`) upload in the
/// tier-two pass after `/health` and before the first dispatch job.
/// `cuGraphLaunch` would otherwise pay a blocking lazy upload on the first
/// launch of each speculative rung (50-300 ms spikes on decode batch-size
/// transitions); state, resume, media, and rest graphs are tiny or rarely
/// touched and remain lazy.
pub(crate) fn uploads_at_boot(priority: SeedPriority) -> bool {
    matches!(
        priority,
        SeedPriority::Prefill | SeedPriority::SpecStart | SeedPriority::Speculative
    )
}

impl SeedPriority {
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::SpecStart => "spec-start",
            Self::Resume => "resume",
            Self::State => "state",
            Self::Prefill => "prefill",
            Self::Speculative => "speculative",
            Self::Media => "media",
            Self::Rest => "rest",
        }
    }
}

/// One graph the boot instantiates for the catalogue, under the `built` key a
/// request launch reads.
#[derive(Clone)]
pub(crate) struct CatalogueSeed {
    pub(crate) name: String,
    /// The launch selects the lane prefill-attention kernels (`prefill*#lane`).
    pub(crate) lane_attn: bool,
    /// The launch patches the cohort GEMV (`#gemv`).
    pub(crate) patch_gemv: bool,
    /// The exact `built` key this launch reads.
    pub(crate) key: String,
    /// Tier two: seeded after `/health` answers, before the first job is served.
    pub(crate) deferred: bool,
    /// Where this graph sits in the budget order.
    pub(crate) priority: SeedPriority,
    /// The token width of a prefill rung, parsed from its name. `4096` sorts
    /// first, then the smaller rungs descending, then the wider rungs.
    pub(crate) prefill_width: Option<u32>,
    /// The speculative catalog's `(batch, width)` position, so the one-lane
    /// family keeps the planner's own order inside its band.
    pub(crate) catalog_rank: Option<u32>,
}

impl CatalogueSeed {
    /// The budget-order key. State names sort by their width (`init1` before
    /// `init32`); a prefill rung sorts `4096` first, then the smaller rungs
    /// nearest 4096 first, then the wider rungs ascending. The speculative
    /// bands keep the catalog's `(batch, width)` order; media and the remaining
    /// rest sort by name.
    pub(crate) fn order_key(&self) -> (u8, u8, u64, &str) {
        let priority = self.priority as u8;
        match self.priority {
            SeedPriority::SpecStart | SeedPriority::Speculative => {
                (priority, 0, u64::from(self.catalog_rank.unwrap_or(0)), "")
            }
            SeedPriority::Resume | SeedPriority::State => (
                priority,
                0,
                name_width(&self.name).unwrap_or(0) as u64,
                &self.name,
            ),
            SeedPriority::Prefill => {
                let width = self.prefill_width.unwrap_or(0);
                let (band, distance) = if width == 4096 {
                    (0, 0)
                } else if width < 4096 {
                    (1, u64::from(4096 - width))
                } else {
                    (2, u64::from(width))
                };
                (priority, band, distance, &self.name)
            }
            SeedPriority::Media | SeedPriority::Rest => (priority, 0, 0, &self.name),
        }
    }
}

/// The first decimal width in a graph name (`init32` -> 32,
/// `prefill4096-no-mtp` -> 4096).
fn name_width(name: &str) -> Option<u32> {
    let bytes = name.as_bytes();
    let start = bytes.iter().position(u8::is_ascii_digit)?;
    let mut value = 0u32;
    for &b in &bytes[start..] {
        if !b.is_ascii_digit() {
            break;
        }
        value = value.checked_mul(10)?.checked_add(u32::from(b - b'0'))?;
    }
    Some(value)
}

/// Fixed-capacity stack UTF-8 formatter for hot graph-cache key lookups,
/// avoiding both `core::fmt` overhead and heap `String` allocation on every
/// decode/prefill launch hit.
struct StackKeyBuf {
    buf: [u8; 128],
    len: usize,
}

impl StackKeyBuf {
    #[inline]
    fn new() -> Self {
        Self {
            buf: [0u8; 128],
            len: 0,
        }
    }

    #[inline]
    fn push_str(&mut self, s: &str) -> bool {
        let bytes = s.as_bytes();
        let next = self.len + bytes.len();
        if next > self.buf.len() {
            return false;
        }
        self.buf[self.len..next].copy_from_slice(bytes);
        self.len = next;
        true
    }

    #[inline]
    fn push_u64(&mut self, mut n: u64) -> bool {
        let mut digits = [0u8; 20];
        let mut pos = digits.len();
        loop {
            pos -= 1;
            digits[pos] = b'0' + (n % 10) as u8;
            n /= 10;
            if n == 0 {
                break;
            }
        }
        let slice = &digits[pos..];
        let next = self.len + slice.len();
        if next > self.buf.len() {
            return false;
        }
        self.buf[self.len..next].copy_from_slice(slice);
        self.len = next;
        true
    }

    #[inline]
    fn as_str(&self) -> &str {
        // Every `push_str` copies valid UTF-8 and `push_u64` writes ASCII digits.
        std::str::from_utf8(&self.buf[..self.len]).expect("StackKeyBuf holds valid UTF-8")
    }
}

/// Pass the formatted graph cache key as a `&str` to `f`, using `name` directly
/// when undecorated and a 128-byte stack buffer for decorated keys, falling
/// back to a heap `String` only when the formatted key exceeds 128 bytes.
fn with_formatted_graph_key<R>(
    name: &str,
    lane_attn: bool,
    decode: Option<crate::decode_attn::Request>,
    owned_decode: Option<&[crate::decode_batch::Row]>,
    patch_gemv: bool,
    f: impl FnOnce(&str) -> R,
) -> R {
    match (lane_attn, decode, owned_decode) {
        (false, None, None) if !patch_gemv => f(name),
        (_, _, Some(rows)) => {
            let mut buf = StackKeyBuf::new();
            if buf.push_str(name) && buf.push_str("#step") && buf.push_u64(rows.len() as u64) {
                f(buf.as_str())
            } else {
                let owned = format!("{name}#step{}", rows.len());
                f(&owned)
            }
        }
        (true, _, None) => {
            let suffix = if patch_gemv { "#lane#gemv" } else { "#lane" };
            let mut buf = StackKeyBuf::new();
            if buf.push_str(name) && buf.push_str(suffix) {
                f(buf.as_str())
            } else {
                let owned = format!("{name}{suffix}");
                f(&owned)
            }
        }
        (false, Some(request), None) => {
            let mut buf = StackKeyBuf::new();
            let packed = if request.packed_rows() { "-1" } else { "-0" };
            if buf.push_str(name)
                && buf.push_str("#m22p")
                && buf.push_u64(crate::decode_attn::position_bucket(request.final_pos()))
                && buf.push_str("-n")
                && buf.push_u64(u64::from(request.live_rows()))
                && buf.push_str(packed)
            {
                f(buf.as_str())
            } else {
                let owned = crate::decode_ladder::cache_key(name, Some(request));
                f(&owned)
            }
        }
        (false, None, None) => {
            let mut buf = StackKeyBuf::new();
            if buf.push_str(name) && buf.push_str("#gemv") {
                f(buf.as_str())
            } else {
                let owned = format!("{name}#gemv");
                f(&owned)
            }
        }
    }
}

/// The priority a catalogue graph takes. The package declares the state
/// family as `init*`, `snapshot*`, `restore*` and `resume*`; the prefill ladder
/// is `prefill*`. The one-lane speculative family is `SpecStart`; every other
/// speculative shape is `Speculative`; vision and audio are `Media`.
fn seed_priority(name: &str, kind: u64, spec_start: bool) -> SeedPriority {
    use crate::contract_stage::kind;
    if kind == kind::VISION || kind == kind::AUDIO {
        SeedPriority::Media
    } else if kind == kind::SPECULATIVE {
        if spec_start {
            SeedPriority::SpecStart
        } else {
            SeedPriority::Speculative
        }
    } else if name.starts_with("resume") {
        SeedPriority::Resume
    } else if matches!(kind, kind::INIT | kind::SNAPSHOT | kind::RESTORE)
        || ["init", "snapshot", "restore"]
            .iter()
            .any(|prefix| name.starts_with(prefix))
    {
        SeedPriority::State
    } else if crate::prefill_policy::prefill_rung_tail(name).is_some() || kind::is_prefill(kind) {
        SeedPriority::Prefill
    } else {
        SeedPriority::Rest
    }
}

/// The smallest non-narrow twin of one kind: the plain name when the package
/// declares one, otherwise the smallest `-no-mtp` twin. This mirrors
/// `contract_stage::smallest_twin`'s choice for the rung a request ladder
/// names, so the tier-one set cannot drift from the first request's ladder.
pub(in crate::serve) fn smallest_twin_name(
    graphs: &[ember_core::GraphContract],
    kind: u64,
) -> Option<String> {
    let pick = |plain: bool| {
        graphs
            .iter()
            .filter(|graph| {
                graph.kind == kind
                    && !ember_core::is_narrow_graph_name(&graph.name)
                    && graph.name.ends_with("-no-mtp") != plain
            })
            .min_by_key(|graph| name_width(&graph.name).unwrap_or(u32::MAX))
            .map(|graph| graph.name.clone())
    };
    pick(true).or_else(|| pick(false))
}

/// The INIT rungs a first turn can name: `default_ladder`'s `init1` (or the
/// first declared INIT when a package has no `init1`), `default_ladder_split`'s
/// first declared INIT, and the publisher ladder's smallest twin. Other init
/// widths are batch twins no first-turn ladder names; they seed after
/// `/health`.
fn first_turn_inits(graphs: &[ember_core::GraphContract]) -> std::collections::BTreeSet<String> {
    use crate::contract_stage::kind;
    let mut names = std::collections::BTreeSet::new();
    if graphs
        .iter()
        .any(|graph| graph.kind == kind::INIT && graph.name == "init1")
    {
        names.insert("init1".to_string());
    }
    if let Some(first) = graphs
        .iter()
        .find(|graph| graph.kind == kind::INIT && !ember_core::is_narrow_graph_name(&graph.name))
    {
        names.insert(first.name.clone());
    }
    if let Some(smallest) = smallest_twin_name(graphs, kind::INIT) {
        names.insert(smallest);
    }
    names
}

/// Bytes one instantiated graph is expected to hold.
///
/// The anchor is the boot ladders' measured resident deltas on the reference
/// package (`receipts-609/ab-arms-B-mtp-server.log.gz`): six decode graphs
/// (1,464–1,627 nodes) hold 28 MiB, four joiner prefill rungs (2,837–3,503
/// nodes) hold 46 MiB, and eight speculative graphs (1,748–1,828 nodes) hold
/// 40 MiB — 2.9–3.5 KiB per node. 4 KiB is the ceiling of those ratios, so the
/// gate over-prices a graph rather than under-prices it; the
/// `cuMemGetInfo` check after every build is the backstop.
pub(crate) const GRAPH_BYTES_PER_NODE: u64 = 4 << 10;

/// The estimated resident cost of a graph with `nodes` kernel nodes.
///
/// A graph executable is driver metadata for its nodes, not a private copy of
/// the package's buffers: every launch reads the same mapped weights, KV pool
/// and state pool. The reference package's 11–15-node state graphs therefore
/// cost about 40–60 KiB, not the 64 MiB a flat per-graph floor charged.
pub(crate) fn catalogue_graph_bytes(nodes: usize) -> u64 {
    (nodes as u64).saturating_mul(GRAPH_BYTES_PER_NODE)
}

/// Maximum number of seeded graphs between `cuMemGetInfo` probes while free
/// memory remains well above `PLANE_FREE_MARGIN`.
pub(crate) const SEED_PROBE_INTERVAL: usize = 16;

/// Minimum free-memory cushion above `PLANE_FREE_MARGIN` required to defer a
/// per-graph `cuMemGetInfo` probe; inside this band every graph probes.
pub(crate) const SEED_PROBE_MIN_BAND: u64 = 256 << 20;

/// The free-memory ledger a catalogue pass spends against. One rule decides
/// whether a graph fits; the pass charges conservatively between probes and
/// rebases `free` from `cuMemGetInfo` at family anchors, every
/// [`SEED_PROBE_INTERVAL`] graphs, and on every graph once estimated headroom
/// enters the safety band above `margin`.
pub(crate) struct SeedLedger {
    free: u64,
    last_probed_free: u64,
    margin: u64,
    max_observed_cost: u64,
    unprobed_count: usize,
    unprobed_bytes: u64,
}

impl SeedLedger {
    pub(crate) fn new(free: u64, margin: u64) -> Self {
        Self {
            free,
            last_probed_free: free,
            margin,
            max_observed_cost: 0,
            unprobed_count: 0,
            unprobed_bytes: 0,
        }
    }

    /// Whether a graph costing `cost` bytes fits above the allocator margin.
    pub(crate) fn fits(&self, cost: u64) -> bool {
        self.free.saturating_sub(self.margin) >= cost
    }

    /// Charge `cost` to the ledger; false leaves it unchanged. The budget test
    /// drives this; the boot path charges conservatively between probes and
    /// rebases from `cuMemGetInfo` on every probe.
    #[cfg(test)]
    pub(crate) fn spend(&mut self, cost: u64) -> bool {
        if self.fits(cost) {
            self.free -= cost;
            true
        } else {
            false
        }
    }

    /// Conservatively charge a freshly instantiated graph against the last
    /// real probe until the next `cuMemGetInfo` rebase.
    pub(crate) fn charge_unprobed(&mut self, estimate: u64) {
        let charge = estimate.max(self.max_observed_cost);
        self.unprobed_count = self.unprobed_count.saturating_add(1);
        self.unprobed_bytes = self.unprobed_bytes.saturating_add(charge);
        self.free = self.last_probed_free.saturating_sub(self.unprobed_bytes);
    }

    /// Whether a real `cuMemGetInfo` probe is required now. Always probes on
    /// family anchors (`force_measure`), every [`SEED_PROBE_INTERVAL`] graphs,
    /// and whenever estimated remaining headroom above `margin` enters the
    /// safety band `max(256 MiB, 4 * max(estimate, max_observed_cost))`.
    pub(crate) fn needs_probe(&self, estimate: u64, force_measure: bool) -> bool {
        if force_measure || self.unprobed_count >= SEED_PROBE_INTERVAL {
            return true;
        }
        let worst = estimate.max(self.max_observed_cost);
        let band = worst.saturating_mul(4).max(SEED_PROBE_MIN_BAND);
        self.free <= self.margin.saturating_add(band)
    }

    /// Number of seeded graphs accumulated since the last real `cuMemGetInfo`.
    pub(crate) fn unprobed_count(&self) -> usize {
        self.unprobed_count
    }

    /// Most recent live free memory reported by `cuMemGetInfo`.
    pub(crate) fn last_probed_free(&self) -> u64 {
        self.last_probed_free
    }

    /// Replace the estimate with the device's live free memory and update the
    /// single-graph high-water mark from the measured drop.
    pub(crate) fn rebase(&mut self, free: u64) {
        let delta = self.last_probed_free.saturating_sub(free);
        let per_graph = if self.unprobed_count <= 1 {
            delta
        } else {
            delta.div_ceil(self.unprobed_count as u64)
        };
        self.max_observed_cost = self.max_observed_cost.max(per_graph);
        self.free = free;
        self.last_probed_free = free;
        self.unprobed_count = 0;
        self.unprobed_bytes = 0;
    }
}

/// Failure from a [`LadderBudget`] pre-build, mid-ladder, or final VRAM check.
#[derive(Debug)]
pub(crate) enum LadderProbeErr<E> {
    Probe(E),
    Refusal(crate::decode_ladder::FitRefusal),
}

/// VRAM headroom tracker for all-or-nothing boot ladders (`decode`, `joiner`,
/// `speculative`, and `build_speculative_twins`), batching `cuMemGetInfo`
/// probes through [`SeedLedger`] when headroom is ample while dropping back to
/// per-graph probing inside the safety band and always probing at completion
/// before committing.
pub(crate) struct LadderBudget {
    free_before: u64,
    margin: u64,
    per_graph: u64,
    ledger: SeedLedger,
}

impl LadderBudget {
    pub(crate) fn new(free_before: u64, margin: u64) -> Self {
        Self {
            free_before,
            margin,
            per_graph: crate::decode_ladder::FIRST_GRAPH_FLOOR,
            ledger: SeedLedger::new(free_before, margin),
        }
    }

    /// Estimated remaining free VRAM (exact after any live `cuMemGetInfo`
    /// probe, conservatively decremented between probes).
    #[inline]
    pub(crate) fn estimated_free(&self) -> u64 {
        self.ledger.free
    }

    /// Pre-build headroom gate before instantiating the next graph.
    ///
    /// If conservative unprobed charges trigger a refusal while
    /// `unprobed_count > 0`, refreshes live free VRAM once through `probe`
    /// before refusing so conservative estimation never falsely rolls back a
    /// ladder that fits.
    pub(crate) fn check_before<E>(
        &mut self,
        built_count: usize,
        index_1based: usize,
        remaining: usize,
        probe: impl FnOnce() -> std::result::Result<u64, E>,
    ) -> std::result::Result<(), LadderProbeErr<E>> {
        if let Err(refusal) = crate::decode_ladder::fits(
            self.estimated_free(),
            self.margin,
            self.per_graph,
            index_1based,
            remaining,
        ) {
            if self.ledger.unprobed_count() == 0 {
                return Err(LadderProbeErr::Refusal(refusal));
            }
            let live_free = probe().map_err(LadderProbeErr::Probe)?;
            self.ledger.rebase(live_free);
            if built_count > 0 {
                let spent = self.free_before.saturating_sub(live_free);
                self.per_graph = crate::decode_ladder::per_graph(spent, built_count);
            }
            crate::decode_ladder::fits(
                live_free,
                self.margin,
                self.per_graph,
                index_1based,
                remaining,
            )
            .map_err(LadderProbeErr::Refusal)?;
        }
        Ok(())
    }

    /// Account for one freshly instantiated graph (`built_count` newly built in
    /// this ladder). Probes live free VRAM on the first built graph (measuring
    /// true `per_graph`), every `SEED_PROBE_INTERVAL` graphs, and whenever
    /// estimated headroom enters the safety band.
    pub(crate) fn record_and_maybe_probe<E>(
        &mut self,
        built_count: usize,
        index_1based: usize,
        probe: impl FnOnce() -> std::result::Result<u64, E>,
    ) -> std::result::Result<(), LadderProbeErr<E>> {
        self.ledger.charge_unprobed(self.per_graph);
        if self.ledger.needs_probe(self.per_graph, built_count == 1) {
            let free_after = probe().map_err(LadderProbeErr::Probe)?;
            crate::decode_ladder::fits_after(free_after, self.margin, index_1based)
                .map_err(LadderProbeErr::Refusal)?;
            self.ledger.rebase(free_after);
            let spent = self.free_before.saturating_sub(free_after);
            self.per_graph = crate::decode_ladder::per_graph(spent, built_count);
        }
        Ok(())
    }

    /// Verify live free VRAM after the loop completes (probing once if any
    /// trailing graphs were not probed yet) and return the measured `free_after`.
    pub(crate) fn finish_probe<E>(
        &mut self,
        total_rungs: usize,
        probe: impl FnOnce() -> std::result::Result<u64, E>,
    ) -> std::result::Result<u64, LadderProbeErr<E>> {
        if self.ledger.unprobed_count() > 0 {
            let free_after = probe().map_err(LadderProbeErr::Probe)?;
            self.ledger.rebase(free_after);
        }
        let free_after = self.ledger.last_probed_free();
        crate::decode_ladder::fits_after(free_after, self.margin, total_rungs)
            .map_err(LadderProbeErr::Refusal)?;
        Ok(free_after)
    }
}

/// Tracks asynchronous `cuGraphUpload` calls enqueued during one boot ladder
/// pass, overlapping GPU DMA upload of graph `i` with CPU `cuGraphInstantiate`
/// of graph `i + 1` and draining `self.stream` only at live `mem_info` probe
/// boundaries, rollback destruction, or ladder commit.
#[derive(Debug, Default)]
pub(crate) struct LadderUploadBatch {
    uploaded: usize,
    pending_sync: bool,
}

impl LadderUploadBatch {
    pub(crate) const fn new() -> Self {
        Self {
            uploaded: 0,
            pending_sync: false,
        }
    }

    /// Enqueue an asynchronous `cuGraphUpload` for `exec`. Upload failures are
    /// non-fatal (mirroring `catalogue.rs`): the instantiated executable stays
    /// cached and its first launch pays the lazy driver upload.
    pub(crate) fn enqueue(
        &mut self,
        name: &str,
        exec: u64,
        upload_async: impl FnOnce(u64) -> Result<()>,
    ) -> bool {
        match crate::session::seed_profile::measure("upload_enqueue", Some(name), || {
            upload_async(exec)
        }) {
            Ok(()) => {
                self.uploaded += 1;
                self.pending_sync = true;
                true
            }
            Err(error) => {
                serve_err!(
                    "[  warn  ] Graph upload.  {name} could not be uploaded ({error:#}); its \
                     first launch pays the lazy upload"
                );
                false
            }
        }
    }

    /// Synchronize any enqueued async uploads before a live `cuMemGetInfo`
    /// probe or before destroying executables on rollback. No-op when nothing
    /// is pending.
    pub(crate) fn sync_pending(&mut self, stream_sync: impl FnOnce() -> Result<()>) {
        if !self.pending_sync {
            return;
        }
        if let Err(error) = crate::session::seed_profile::measure("upload_sync", None, stream_sync)
        {
            serve_err!(
                "[  warn  ] Graph upload.  stream sync after async upload failed ({error:#}); \
                 affected launches fall back to lazy upload"
            );
        }
        self.pending_sync = false;
    }

    /// Drain any pending uploads and credit `graph_uploads` on a committed
    /// ladder pass. Returns the count uploaded in this pass.
    pub(crate) fn commit(
        &mut self,
        stream_sync: impl FnOnce() -> Result<()>,
        graph_uploads: &mut u64,
    ) -> usize {
        self.sync_pending(stream_sync);
        let count = self.uploaded;
        *graph_uploads = graph_uploads.saturating_add(count as u64);
        self.uploaded = 0;
        count
    }

    /// Drain any pending uploads before rolling back and destroying the
    /// ladder's executables, leaving `graph_uploads` unchanged.
    pub(crate) fn rollback(&mut self, stream_sync: impl FnOnce() -> Result<()>) {
        self.sync_pending(stream_sync);
        self.uploaded = 0;
    }

    #[cfg(test)]
    pub(crate) const fn uploaded(&self) -> usize {
        self.uploaded
    }

    #[cfg(test)]
    pub(crate) const fn has_pending_sync(&self) -> bool {
        self.pending_sync
    }
}

impl Serving {
    /// The attention plan request for a **dense** decode launch.
    ///
    /// A dense launch puts one lane on each row, so it is never a packed-row
    /// request: the `decodeN` graph it launches is the same graph a default
    /// boot plans, and the boot ladder seeds the keys the dense path looks up.
    /// [`crate::decode_attn::Request::new`] has no packed parameter, so none of
    /// the three dense sites can express the boot flag — the pre-fix
    /// `Request::new(..., self.mtp)` call is a build error. The packed bit is
    /// the captured-speculative shape, and those launches reach
    /// [`Self::ensure_built`] with no decode request at all.
    pub(crate) fn dense_decode_request(
        &self,
        final_pos: u64,
        live_rows: usize,
    ) -> crate::decode_attn::Request {
        crate::decode_attn::Request::new(final_pos, live_rows)
    }

    /// The lone-request path's dense request: prompt plus budget bounds every
    /// position the single-row graph will attend.
    pub(crate) fn dense_lone_request(
        &self,
        prompt: usize,
        budget: u32,
    ) -> crate::decode_attn::Request {
        self.dense_decode_request((prompt as u64).saturating_add(u64::from(budget)), 1)
    }

    /// The attention plan request the dense wave's launch builds: the widest
    /// prompt-plus-budget bound in the cohort, one lane per row. This is the
    /// wave site's own expression, kept in one place so the request a test
    /// drives and the request the launch sends cannot drift.
    pub(crate) fn dense_wave_request(&self, live: &[&Live]) -> crate::decode_attn::Request {
        self.dense_decode_request(
            live.iter()
                .map(|l| l.ids.len().saturating_add(l.budget as usize) as u64)
                .max()
                .unwrap_or(0),
            live.len(),
        )
    }

    /// Instantiate one graph the first time a request needs it. The boot ladder
    /// seeds the captured widths it can prove position-independent (or the
    /// bucket whose plan it built); any key it did not seed still falls through
    /// here, so a request never depends on the ladder being present.
    pub(crate) fn ensure_built(
        &mut self,
        name: &str,
        lane_attn: bool,
        decode: Option<crate::decode_attn::Request>,
        owned_decode: Option<&[crate::decode_batch::Row]>,
    ) -> Result<u64> {
        let patch_gemv = self.patch_gemv_for(name);
        if let Some(exec) =
            with_formatted_graph_key(name, lane_attn, decode, owned_decode, patch_gemv, |key| {
                self.built.get(key).copied()
            })
        {
            return Ok(exec);
        }
        let key = with_formatted_graph_key(
            name,
            lane_attn,
            decode,
            owned_decode,
            patch_gemv,
            str::to_owned,
        );
        // The boot seeds every graph a request can name before the loop
        // serves, so a miss here is the violation this counter exists for. The
        // count moves before the build so a failed instantiation is still
        // named (a request that cannot get its graph is not a healthy boot).
        if self.request_ready {
            self.note_lazy_instantiation(name, &key);
        }
        let exec = if owned_decode.is_some() || lane_attn || decode.is_some() || patch_gemv {
            crate::build_graph_named(
                &mut self.s,
                name,
                self.namespace,
                lane_attn,
                decode,
                patch_gemv,
                owned_decode,
            )?
        } else {
            build_graphs(&mut self.s, &[name], self.namespace)?
                .get(name)
                .copied()
                .ok_or_else(|| anyhow::anyhow!("graph {name} was not instantiated"))?
        };
        self.built.insert(key, exec);
        self.graph_builds = self.graph_builds.saturating_add(1);
        Ok(exec)
    }

    fn patch_gemv_for(&self, name: &str) -> bool {
        self.prefill_batch == PrefillBatch::Require
            && !self.prefill_batches.is_empty()
            && self.contracts.is_prefill(name)
    }

    /// The `built` key a launch reads, plus the GEMV build decoration the caller
    /// must pass to [`crate::build_graph_named`].
    ///
    /// One function for the request lookup and the boot catalogue seed: a seed
    /// that spells a key differently is a lazy build in the first request, and
    /// the two used to be separate expressions that had to agree by hand.
    ///
    /// The key uses a bounded position bucket plus the actual live-row count
    /// and packed-row bit. The old exact `prompt + budget` key built one graph
    /// per request length for the life of the process. A patched prefill graph
    /// is a different kernel mix, so the key names it.
    pub(super) fn graph_key(
        &self,
        name: &str,
        lane_attn: bool,
        decode: Option<crate::decode_attn::Request>,
        owned_decode: Option<&[crate::decode_batch::Row]>,
    ) -> (String, bool) {
        let patch_gemv = self.patch_gemv_for(name);
        let key = with_formatted_graph_key(
            name,
            lane_attn,
            decode,
            owned_decode,
            patch_gemv,
            str::to_owned,
        );
        (key, patch_gemv)
    }

    /// Count and name a graph the request path instantiated after the boot
    /// finished seeding.
    fn note_lazy_instantiation(&mut self, name: &str, key: &str) {
        let count = {
            let count = self
                .metrics
                .lazy_instantiations
                .entry(name.to_string())
                .or_insert(0);
            *count = count.saturating_add(1);
            *count
        };
        serve_err!(
            "[  warn  ] Graph.  {name} was instantiated lazily after /health (key {key}); \
             ember_lazy_instantiations_total{{graph=\"{name}\"}} {count}"
        );
    }

    /// Instantiate one graph for every captured dense decode width at boot.
    ///
    /// `ensure_built` used to build the first graph of a width inside the first
    /// decode step: measured `build_us` 262,266 µs on a 32-lane wave (docs/150).
    /// The ladder is now seeded into `built` for the buckets whose M22 plan the
    /// boot executable matches, so the first wave of a reachable width is a
    /// cache hit and the builder never runs on the request path.
    ///
    /// The cache mapping has already run, so the gate below sees the device's
    /// remaining free memory. It keeps the existing [`crate::session::
    /// PLANE_FREE_MARGIN`] free before every build, checks the same margin after
    /// every build, and refuses the whole ladder (destroying every rung it
    /// built) when either check fails. A refusal is not a boot failure: every
    /// rung stays lazy, which is the old behavior.
    pub(crate) fn preinstantiate_decode_ladder(&mut self) {
        let _ =
            self.preinstantiate_decode_ladder_with_margin(crate::session::PLANE_FREE_MARGIN, true);
    }

    /// [`Self::preinstantiate_decode_ladder`] with an explicit free-memory
    /// margin (`margin`). Returns `true` iff no reachable captured decode rung
    /// was left lazy.
    pub(crate) fn preinstantiate_decode_ladder_with_margin(
        &mut self,
        margin: u64,
        allow_clamped_floor: bool,
    ) -> bool {
        if self.decode_step.ember() {
            serve_out!(
                "[    OK    ] Decode ladder.  --decode-step ember builds each owned \
                 decodeN on first use; the M22 package ladder is not pre-instantiated"
            );
            return false;
        }
        let rungs = crate::decode_ladder::rungs_with(
            &self.contracts.model,
            self.max_batch,
            self.decode_wave,
            &self.decode_exclude,
        );
        if rungs.is_empty() {
            serve_out!(
                "[    OK    ] Decode ladder.  no captured decodeN width; keeping lazy graph builds"
            );
            return true;
        }
        // `Package` decode attention builds no position-dependent plan, and the
        // runtime passes no request for it; `Auto` does, and its cache key names
        // the position bucket. Prebuild the same form the request path uses.
        let positioned = self.decode_attn.ember();
        let buckets = crate::decode_ladder::boot_buckets(self.contracts.max_sequence_tokens);
        // Read each graph once: the bucket plans need its split/combine nodes,
        // and the build below must use the same lowered graph. A read failure
        // before the first build leaves every rung lazy and has nothing to roll
        // back.
        //
        // One rung's build bucket and seed set come from `boot_plan`: the
        // largest bucket whose own plan is stable across its position range,
        // plus every stable bucket that shares its geometry. A bucket whose
        // plan varies inside its range stays lazy; seeding it with one
        // executable would make part of the range run a plan it did not build.
        let mut planned: Vec<(
            crate::decode_ladder::Rung,
            std::sync::Arc<ember_core::Graph>,
            usize,
            Vec<u64>,
        )> = Vec::with_capacity(rungs.len());
        let mut skipped_unstable = false;
        let rung_names: Vec<&str> = rungs.iter().map(|r| r.name.as_str()).collect();
        let loaded_rungs = crate::session::graph_batch::load_graphs_for_launch_batch(
            &mut self.s,
            &rung_names,
            self.namespace,
        );
        for (rung, graph_res) in rungs.into_iter().zip(loaded_rungs) {
            match graph_res {
                Ok(loaded_graph) => {
                    crate::session::graph_batch::record_session_audit(
                        &mut self.s,
                        &rung.name,
                        loaded_graph.audit.as_ref(),
                    );
                    let graph = loaded_graph.graph;
                    let (build_index, seed_buckets) = if positioned {
                        let plans =
                            crate::session::decode_plan_geometries(&mut self.s, &graph, &buckets);
                        match crate::decode_ladder::boot_plan(&buckets, &plans) {
                            Some(plan) => plan,
                            None => {
                                serve_out!(
                                    "[    OK    ] Decode ladder.  {} has no position-stable M22 \
                                     plan; keeping it lazy",
                                    rung.name
                                );
                                skipped_unstable = true;
                                continue;
                            }
                        }
                    } else {
                        (buckets.len() - 1, Vec::new())
                    };
                    planned.push((rung, graph, build_index, seed_buckets));
                }
                Err(error) => {
                    serve_err!(
                        "[  warn  ] Decode ladder.  {} could not be read ({error:#}); \
                         keeping every rung lazy",
                        rung.name
                    );
                    return false;
                }
            }
        }
        if planned.is_empty() {
            serve_out!(
                "[    OK    ] Decode ladder.  no rung has a position-stable M22 plan; \
                 keeping lazy graph builds"
            );
            return false;
        }
        let free_before = match self.s.cuda.mem_info() {
            Ok((free, _total)) => free,
            Err(error) => {
                serve_err!(
                    "[  warn  ] Decode ladder.  CUDA free-memory probe failed ({error}); \
                     keeping every rung lazy"
                );
                return false;
            }
        };
        let margin = effective_boot_seed_margin(free_before, margin, allow_clamped_floor);
        let mut inserted: Vec<String> = Vec::new();
        let mut execs: Vec<u64> = Vec::new();
        let mut budget = LadderBudget::new(free_before, margin);
        let mut uploads = LadderUploadBatch::new();
        let started = std::time::Instant::now();
        for (index, (rung, graph, build_index, seed_buckets)) in planned.iter().enumerate() {
            let remaining = planned.len() - index;
            // A graph's live-row count is part of the cache key but not of the
            // executable, except for `decode1`'s row-0 variant (only selected
            // for one lane). Build once from a reachable row count and seed
            // every row count that reaches this graph: a lone `decode4` serves
            // one to three lanes, and a key missing its row count would fall
            // through to the builder on that first wave.
            let representative = rung.live_rows.first().copied().unwrap_or(rung.width);
            let build_pos = buckets[*build_index];
            let request = positioned.then(|| self.dense_decode_request(build_pos, representative));
            let seed_keys =
                crate::decode_ladder::rung_keys(&rung.name, request, &rung.live_rows, seed_buckets);
            // A non-contract boot already built this graph under its bare name
            // when no decode-attention key is used. Reusing it is free.
            if request.is_none() && seed_keys.iter().all(|key| self.built.contains_key(key)) {
                continue;
            }
            match budget.check_before(execs.len(), index + 1, remaining, || {
                uploads.sync_pending(|| self.s.cuda.stream_sync(self.stream));
                self.s.cuda.mem_info().map(|(free, _total)| free)
            }) {
                Ok(()) => {}
                Err(LadderProbeErr::Refusal(refusal)) => {
                    serve_err!(
                        "[  warn  ] Decode ladder.  {}; rolling back {} pre-instantiated rung(s)",
                        refusal.reason(margin),
                        execs.len()
                    );
                    uploads.rollback(|| self.s.cuda.stream_sync(self.stream));
                    self.rollback_decode_ladder(&inserted, &execs);
                    return false;
                }
                Err(LadderProbeErr::Probe(error)) => {
                    serve_err!(
                        "[  warn  ] Decode ladder.  free-memory probe failed before {} ({error}); \
                         rolling back {} pre-instantiated rung(s)",
                        rung.name,
                        execs.len()
                    );
                    uploads.rollback(|| self.s.cuda.stream_sync(self.stream));
                    self.rollback_decode_ladder(&inserted, &execs);
                    return false;
                }
            }
            let exec = match crate::build_loaded_graph_named(
                &mut self.s,
                graph,
                &rung.name,
                false,
                request,
                false,
                None,
            ) {
                Ok(exec) => exec,
                Err(error) => {
                    serve_err!(
                        "[  warn  ] Decode ladder.  {} could not be instantiated ({error:#}); \
                         rolling back {} pre-instantiated rung(s)",
                        rung.name,
                        execs.len()
                    );
                    uploads.rollback(|| self.s.cuda.stream_sync(self.stream));
                    self.rollback_decode_ladder(&inserted, &execs);
                    return false;
                }
            };
            uploads.enqueue(&rung.name, exec, |e| {
                self.s.cuda.graph_upload_async(e, self.stream)
            });
            execs.push(exec);
            for key in seed_keys {
                if self.built.insert(key.clone(), exec).is_none() {
                    inserted.push(key);
                }
            }
            match budget.record_and_maybe_probe(execs.len(), index + 1, || {
                uploads.sync_pending(|| self.s.cuda.stream_sync(self.stream));
                self.s.cuda.mem_info().map(|(free, _total)| free)
            }) {
                Ok(()) => {}
                Err(LadderProbeErr::Probe(error)) => {
                    serve_err!(
                        "[  warn  ] Decode ladder.  free-memory probe failed after {} ({error}); \
                         rolling back {} pre-instantiated rung(s)",
                        rung.name,
                        execs.len()
                    );
                    uploads.rollback(|| self.s.cuda.stream_sync(self.stream));
                    self.rollback_decode_ladder(&inserted, &execs);
                    return false;
                }
                Err(LadderProbeErr::Refusal(refusal)) => {
                    serve_err!(
                        "[  warn  ] Decode ladder.  {}; rolling back {} pre-instantiated rung(s)",
                        refusal.reason(margin),
                        execs.len()
                    );
                    uploads.rollback(|| self.s.cuda.stream_sync(self.stream));
                    self.rollback_decode_ladder(&inserted, &execs);
                    return false;
                }
            }
        }
        let free_after = match budget.finish_probe(planned.len(), || {
            uploads.sync_pending(|| self.s.cuda.stream_sync(self.stream));
            self.s.cuda.mem_info().map(|(free, _total)| free)
        }) {
            Ok(free_after) => free_after,
            Err(LadderProbeErr::Probe(error)) => {
                serve_err!(
                    "[  warn  ] Decode ladder.  final free-memory probe failed ({error}); \
                     rolling back {} pre-instantiated rung(s)",
                    execs.len()
                );
                uploads.rollback(|| self.s.cuda.stream_sync(self.stream));
                self.rollback_decode_ladder(&inserted, &execs);
                return false;
            }
            Err(LadderProbeErr::Refusal(refusal)) => {
                serve_err!(
                    "[  warn  ] Decode ladder.  {}; rolling back {} pre-instantiated rung(s)",
                    refusal.reason(margin),
                    execs.len()
                );
                uploads.rollback(|| self.s.cuda.stream_sync(self.stream));
                self.rollback_decode_ladder(&inserted, &execs);
                return false;
            }
        };
        let uploaded = uploads.commit(
            || self.s.cuda.stream_sync(self.stream),
            &mut self.graph_uploads,
        );
        let resident = free_before.saturating_sub(free_after);
        let widths: Vec<String> = planned
            .iter()
            .map(|(rung, _, _, _)| rung.width.to_string())
            .collect();
        serve_out!(
            "[    OK    ] Decode ladder.  {} graph(s) [{}] pre-instantiated ({} uploaded) in \
             {:.1}s; {:.1} MiB resident (free {:.2} -> {:.2} GiB, {:.1} GiB allocator margin held)",
            execs.len(),
            widths.join(","),
            uploaded,
            started.elapsed().as_secs_f32(),
            resident as f64 / (1024.0 * 1024.0),
            free_before as f64 / (1024.0 * 1024.0 * 1024.0),
            free_after as f64 / (1024.0 * 1024.0 * 1024.0),
            margin as f64 / (1024.0 * 1024.0 * 1024.0),
        );
        !skipped_unstable
    }

    /// Undo a partial ladder: drop every key it seeded and release every graph
    /// executable it instantiated. The request path then builds lazily, exactly
    /// as it did before the ladder existed.
    pub(crate) fn rollback_decode_ladder(&mut self, inserted: &[String], execs: &[u64]) {
        for key in inserted {
            self.built.remove(key);
        }
        for &exec in execs {
            if let Err(error) = self.s.cuda.graph_exec_destroy(exec) {
                serve_err!(
                    "[  warn  ] Decode ladder.  graph_exec_destroy failed during rollback: {error}"
                );
            }
        }
    }

    /// Instantiate the package's restore graph at boot, before the listener
    /// accepts a request.
    ///
    /// A contract boot's `built` map starts empty (only the explicit `--graphs`
    /// list is instantiated up front, `build_graphs` at boot) and the decode
    /// widths are pre-instantiated above, but the restore graph is reached only
    /// by a resume: its [`Self::ensure_built`] ran inside the first cached turn
    /// of every boot, and that turn paid the whole graph build there. Measured
    /// on a boot's first restored join (#360 c18090): 166.7 ms of graph build
    /// inside a 432.5 ms first restore (`docs/610-ttft-tail.md` §2), and the
    /// cached-turn protocol with no warm-up lands that turn in the measured
    /// column (0.430 s at 41,446 tokens, `david/ember#564` c22453). The decode
    /// ladder's seeding removed the same class for decode (262,266 µs on a
    /// 32-lane wave, `docs/150`); this is the restore's twin of it.
    ///
    /// The gates mirror the store side ([`storable_span`]): restores exist only
    /// under `--prefix-cache` (which `--session-cache` implies), on a boot whose
    /// package declares a restore graph, and on the contract boot whose resume
    /// ladders read the seed. `--mtp` is not a gate — an MTP lane stores and
    /// restores through its publisher-resume ladder, which stages the same
    /// [`crate::contract_stage::restore_graph_name`]. A refusal — no restore
    /// graph, a failed free-memory probe, or the
    /// [`crate::session::PLANE_FREE_MARGIN`] gate — is not a boot failure: the
    /// graph stays lazy, exactly as before this existed.
    pub(crate) fn preinstantiate_restore_graph(&mut self) {
        let _ =
            self.preinstantiate_restore_graph_with_margin(crate::session::PLANE_FREE_MARGIN, true);
    }

    /// [`Self::preinstantiate_restore_graph`] with an explicit free-memory
    /// margin (`margin`). Returns `true` iff no reachable restore graph was
    /// left lazy.
    pub(crate) fn preinstantiate_restore_graph_with_margin(
        &mut self,
        margin: u64,
        allow_clamped_floor: bool,
    ) -> bool {
        let Some(name) = self.restore_prebuild_target() else {
            serve_out!("[    OK    ] Restore graph.  no prefix restore on this boot; keeping lazy");
            return true;
        };
        // Defence in depth: a contract boot's `built` map starts empty and the
        // ladders above fill only decode keys, so this cannot fire on today's
        // boots. A future early build of the same name would otherwise be
        // orphaned by the insert below — nothing else holds its handle.
        let key = self.restore_launch_key(&name);
        if self.built.contains_key(&key) {
            serve_out!(
                "[    OK    ] Restore graph.  {name} was already instantiated at boot; nothing to seed"
            );
            return true;
        }
        let free_before = match self.s.cuda.mem_info() {
            Ok((free, _total)) => free,
            Err(error) => {
                serve_err!(
                    "[  warn  ] Restore graph.  CUDA free-memory probe failed ({error}); \
                     keeping it lazy"
                );
                return false;
            }
        };
        let margin = effective_boot_seed_margin(free_before, margin, allow_clamped_floor);
        if let Err(refusal) = crate::decode_ladder::fits(
            free_before,
            margin,
            crate::decode_ladder::FIRST_GRAPH_FLOOR,
            1,
            1,
        ) {
            serve_err!(
                "[  warn  ] Restore graph.  {}; keeping it lazy",
                refusal.reason(margin)
            );
            return false;
        }
        let started = std::time::Instant::now();
        let exec = match build_graphs(&mut self.s, &[name.as_str()], self.namespace) {
            Ok(built) => built
                .get(&name)
                .copied()
                .ok_or_else(|| anyhow::anyhow!("graph {name} was not instantiated")),
            Err(error) => Err(error),
        };
        let exec = match exec {
            Ok(exec) => exec,
            Err(error) => {
                serve_err!(
                    "[  warn  ] Restore graph.  {name} could not be instantiated ({error:#}); \
                     keeping it lazy"
                );
                return false;
            }
        };
        let mut uploads = LadderUploadBatch::new();
        uploads.enqueue(&name, exec, |e| {
            self.s.cuda.graph_upload_async(e, self.stream)
        });
        uploads.sync_pending(|| self.s.cuda.stream_sync(self.stream));
        let free_after = match self.s.cuda.mem_info() {
            Ok((free, _total)) => free,
            Err(error) => {
                serve_err!(
                    "[  warn  ] Restore graph.  free-memory probe failed after {name} ({error}); \
                     destroying it"
                );
                uploads.rollback(|| self.s.cuda.stream_sync(self.stream));
                if let Err(error) = self.s.cuda.graph_exec_destroy(exec) {
                    serve_err!(
                        "[  warn  ] Restore graph.  graph_exec_destroy failed during rollback: \
                         {error}"
                    );
                }
                return false;
            }
        };
        if let Err(refusal) = crate::decode_ladder::fits_after(free_after, margin, 1) {
            serve_err!(
                "[  warn  ] Restore graph.  {}; destroying it",
                refusal.reason(margin)
            );
            uploads.rollback(|| self.s.cuda.stream_sync(self.stream));
            if let Err(error) = self.s.cuda.graph_exec_destroy(exec) {
                serve_err!(
                    "[  warn  ] Restore graph.  graph_exec_destroy failed during rollback: \
                     {error}"
                );
            }
            return false;
        }
        let uploaded = uploads.commit(
            || self.s.cuda.stream_sync(self.stream),
            &mut self.graph_uploads,
        );
        self.built.insert(key, exec);
        let resident = free_before.saturating_sub(free_after);
        serve_out!(
            "[    OK    ] Restore graph.  {name} pre-instantiated ({uploaded} uploaded) in \
             {:.1}s; {:.1} MiB resident (free {:.2} -> {:.2} GiB, {:.1} GiB allocator margin held)",
            started.elapsed().as_secs_f32(),
            resident as f64 / (1024.0 * 1024.0),
            free_before as f64 / (1024.0 * 1024.0 * 1024.0),
            free_after as f64 / (1024.0 * 1024.0 * 1024.0),
            margin as f64 / (1024.0 * 1024.0 * 1024.0),
        );
        true
    }

    /// Whether this boot restores cached prefixes, and the graph it launches
    /// first when it does.
    ///
    /// Pure, so a CPU test can pin the gates: [`storable_span`] stores nothing
    /// without `--prefix-cache` (which `--session-cache` implies), a package
    /// with no restore graph has nothing to seed, and only a contract boot runs
    /// the resume ladder that reads the seeded key;
    /// [`crate::contract_stage::restore_graph_name`] is the one choice both
    /// resume ladder builders stage. `--mtp` is not a gate: an MTP lane stores
    /// and restores its publisher-resume row ([`storable_span`],
    /// [`Self::prefix_store`], [`Self::prefix_admit`]) and its resume ladder
    /// stages the same restore graph, which `mtp_prefill_launch` reaches
    /// through the same plain `ensure_built(&graph, lane=false, None, None)`
    /// key this seed writes.
    pub(crate) fn restore_prebuild_target(&self) -> Option<String> {
        if !self.contract || !self.prefix_cache {
            return None;
        }
        crate::contract_stage::restore_graph_name(&self.contracts.model)
    }

    /// The `built` key the resume ladder's restore launch reads.
    ///
    /// The restore launch reaches [`Self::ensure_built`] with no lane attention
    /// (`lane_prefill_selected` names only `prefill*` graphs), no decode plan
    /// and no owned rows, and `patch_gemv` cannot fire (`is_prefill` is false
    /// for a RESTORE graph), so the key is the plain name. A package that named
    /// its restore graph `prefill*` would make the request path read a lane key
    /// instead and simply miss this seed (the launch then builds lazily, the
    /// pre-#150 behaviour); the agreement test pins the realistic name.
    pub(crate) fn restore_launch_key(&self, name: &str) -> String {
        crate::decode_ladder::cache_key(name, None)
    }

    /// The prefill rungs a join-boundary ladder can name, and whether this
    /// boot runs one.
    ///
    /// A continuous boot caps only the lanes it admits from a join boundary at
    /// `--admission-prefill-chunk` ([`Self::prefill_begin_with_cap`]); the
    /// boot's own cold ladder keeps the package chunk (the boot line
    /// `Admission. continuous: joiner prefill chunk …, boot chunk …`). On the
    /// reference DSV41 layout that is the default 2048-token cap against a
    /// 128-token boot chunk, so a capped join names `prefill1024`- and
    /// `prefill2048`-class rungs no launch
    /// of the cold ladder instantiates. On an `--mtp` boot the lanes run the
    /// publisher ladder, which names a bucket by `capacity_of` over both the
    /// plain and `-no-mtp` forms and breaks a capacity tie by declaration
    /// order; a package that declares the twin first would get a seed its MTP
    /// lanes never launch (the plain-form seed still serves the dense lanes).
    /// gb202 declares the plain rungs first. Pure, so a CPU test can pin the
    /// gate.
    pub(crate) fn joiner_prefill_ladder(&self) -> Vec<(usize, String)> {
        if !self.admission_mode.is_continuous() {
            return Vec::new();
        }
        crate::contract_stage::joiner_prefill_rungs(
            &self.contracts.model,
            self.admission_prefill_chunk,
        )
    }

    /// The `built` key a joiner-capped prefill launch reads for `name`.
    ///
    /// `prefill_launch` reaches [`Self::ensure_built`] for a `prefill*` rung
    /// with the text-only lane selector and no decode plan or owned rows, so
    /// the key is the lane-decorated form when this boot selects the lane
    /// kernel and the plain name otherwise, with the gemv marker when
    /// `--prefill-batch require` decorated one. An agreement test pins both
    /// shapes against the production lookup, the same guard the restore seed
    /// uses.
    pub(crate) fn joiner_prefill_launch_key(&self, name: &str) -> String {
        let lane = lane_prefill_selected(self.lane_attn_available, true, name);
        let patch_gemv = self.prefill_batch == PrefillBatch::Require
            && self.contracts.is_prefill(name)
            && !self.prefill_batches.is_empty();
        match (lane, patch_gemv) {
            (true, _) => format!("{name}#lane{}", if patch_gemv { "#gemv" } else { "" }),
            (false, true) => format!("{name}#gemv"),
            (false, false) => crate::decode_ladder::cache_key(name, None),
        }
    }

    /// Instantiate the prefill rungs a join boundary's capped ladder names,
    /// at boot.
    ///
    /// The restore-prebuild A/B on the #564 cached-turn shape (`david/ember`
    /// #564 c23339) removed the restore graph's own build (132 ms → 2 µs) but
    /// left the boot's first cached turn paying 192.7 / 205.8 / 213.5 ms of
    /// what its per-launch line reports as `stage_us − build_us` on the
    /// `restore1` launch (A / B / C; 186.6 / 205.4 / 187.7 once the
    /// measured 6.1 / 0.4 / 25.8 ms of `exec_us` is removed) — arm-independent
    /// (all three arms paid it), one-time
    /// (turn 3's whole restore launch is 0.7–1.2 ms), and *not* per-restore
    /// staging: a restore stages scalars, one page-table row and one
    /// completion-row read (the 164k receipt priced the whole frame+copy at
    /// 0.3 ms, `docs/610` §2), a RESTORE graph is not an Engram consumer (the
    /// consumer set is prefill/decode/speculative/mixed/scored-prefill), and
    /// the copies go through the raw synchronous `cuMemcpyHtoD` with no pinned
    /// arena to first-touch.
    ///
    /// The term is the **next rung's first `ensure_built`**: `prefill_launch`
    /// runs the successor's build in its tail, between its own launch and the
    /// stream sync (`run_prefill_tail`'s `ensure_next`), so the joiner
    /// ladder's first prefill rung — a graph the boot's cold ladder never
    /// names, because only joiner lanes run under the admission cap — is
    /// instantiated inside the restore launch's measured span while
    /// `build_us` times only the current rung and `exec_us` only the launch
    /// and the sync. The next restore finds it warm, which is exactly the
    /// one-time signature the A/B measured.
    ///
    /// This seeds those rungs at boot: every plain PREFILL bucket whose name
    /// declares at or under the joiner cap (the ladder's own bucket identity,
    /// [`crate::contract_stage::joiner_prefill_rungs`]), bounded at
    /// `contract_stage::MAX_SEEDED_PREFILL_CHUNK` so a raised cap does not
    /// instantiate the reference package's 2,048-and-wider rungs before the
    /// listener, under the exact key the capped launch reads. The gates mirror
    /// the other boot ladders: continuous admission only, the
    /// [`crate::session::PLANE_FREE_MARGIN`] fit before and after every build,
    /// and rollback to the lazy path on any refusal or build error. A rung already in `built`
    /// (a cold ladder that ran the same narrow bucket, or another boot
    /// ladder's seed) is reused, not rebuilt.
    ///
    /// There is no time bound on this pass: only the memory margin gates it. A
    /// package whose at-or-under-1,024 rung is slow would stall the boot before
    /// the listener (no `/health` behind it); the chunk cap bounds rung sizes,
    /// not build time.
    pub(crate) fn preinstantiate_joiner_prefill_ladder(&mut self) {
        let _ = self.preinstantiate_joiner_prefill_ladder_with_margin(
            crate::session::PLANE_FREE_MARGIN,
            true,
        );
    }

    /// [`Self::preinstantiate_joiner_prefill_ladder`] with an explicit
    /// free-memory margin (`margin`). Returns `true` iff no joiner prefill
    /// rung was left lazy.
    pub(crate) fn preinstantiate_joiner_prefill_ladder_with_margin(
        &mut self,
        margin: u64,
        allow_clamped_floor: bool,
    ) -> bool {
        if !self.admission_mode.is_continuous() {
            serve_out!(
                "[    OK    ] Joiner ladder.  wave admission keeps the boot chunk everywhere; \
                 keeping lazy"
            );
            return true;
        }
        let rungs = self.joiner_prefill_ladder();
        if rungs.is_empty() {
            serve_out!(
                "[    OK    ] Joiner ladder.  no prefill rung at or under the joiner chunk; \
                 keeping lazy"
            );
            return true;
        }
        let free_before = match self.s.cuda.mem_info() {
            Ok((free, _total)) => free,
            Err(error) => {
                serve_err!(
                    "[  warn  ] Joiner ladder.  CUDA free-memory probe failed ({error}); \
                     keeping every rung lazy"
                );
                return false;
            }
        };
        let margin = effective_boot_seed_margin(free_before, margin, allow_clamped_floor);
        let mut inserted: Vec<String> = Vec::new();
        let mut execs: Vec<u64> = Vec::new();
        let mut budget = LadderBudget::new(free_before, margin);
        let mut uploads = LadderUploadBatch::new();
        let started = std::time::Instant::now();
        let lane_attn_available = self.lane_attn_available;
        let require_gemv_patch =
            self.prefill_batch == PrefillBatch::Require && !self.prefill_batches.is_empty();
        let pending: Vec<(usize, String, Option<bool>)> = rungs
            .iter()
            .enumerate()
            .filter_map(|(index, (_capacity, name))| {
                let key = self.joiner_prefill_launch_key(name);
                (!self.built.contains_key(&key)).then(|| {
                    let patch_gemv = require_gemv_patch && self.contracts.is_prefill(name);
                    let prebuild_lane = (!patch_gemv)
                        .then(|| lane_prefill_selected(lane_attn_available, true, name));
                    (index, name.clone(), prebuild_lane)
                })
            })
            .collect();
        if let Some(&(first_index, _, _)) = pending.first() {
            if let Err(LadderProbeErr::Refusal(refusal)) =
                budget.check_before(0, first_index + 1, rungs.len() - first_index, || {
                    Ok::<_, anyhow::Error>(free_before)
                })
            {
                serve_err!(
                    "[  warn  ] Joiner ladder.  {}; rolling back 0 pre-instantiated rung(s)",
                    refusal.reason(margin),
                );
                return false;
            }
        }
        let mut aborted = false;
        self.walk_prefetched_graphs_prebuilt(
            &pending,
            |(_, name, _)| name.as_str(),
            |(_, _, prebuild_lane)| *prebuild_lane,
            |this, &(index, ref name, _), item_res, destroyer| {
                let key = this.joiner_prefill_launch_key(name);
                let remaining = rungs.len() - index;
                match budget.check_before(execs.len(), index + 1, remaining, || {
                    uploads.sync_pending(|| this.s.cuda.stream_sync(this.stream));
                    this.s.cuda.mem_info().map(|(free, _total)| free)
                }) {
                    Ok(()) => {}
                    Err(LadderProbeErr::Refusal(refusal)) => {
                        serve_err!(
                            "[  warn  ] Joiner ladder.  {}; rolling back {} pre-instantiated rung(s)",
                            refusal.reason(margin),
                            execs.len()
                        );
                        uploads.rollback(|| this.s.cuda.stream_sync(this.stream));
                        this.rollback_joiner_ladder(&inserted, &execs);
                        aborted = true;
                        return false;
                    }
                    Err(LadderProbeErr::Probe(error)) => {
                        serve_err!(
                            "[  warn  ] Joiner ladder.  free-memory probe failed before {name} \
                             ({error}); rolling back {} pre-instantiated rung(s)",
                            execs.len()
                        );
                        uploads.rollback(|| this.s.cuda.stream_sync(this.stream));
                        this.rollback_joiner_ladder(&inserted, &execs);
                        aborted = true;
                        return false;
                    }
                }
                let lane = lane_prefill_selected(this.lane_attn_available, true, name);
                let patch_gemv = this.prefill_batch == PrefillBatch::Require
                    && this.contracts.is_prefill(name)
                    && !this.prefill_batches.is_empty();
                let built = item_res.and_then(|item| match item {
                    PrefetchedLadderGraph::Prebuilt(ready) => {
                        crate::session::graph_parallel::finalize_prebuilt_graph(
                            &mut this.s,
                            ready.result,
                            false,
                            destroyer,
                        )
                        .map(|(exec, _)| exec)
                    }
                    PrefetchedLadderGraph::Loaded(loaded) => crate::build_loaded_graph_named(
                        &mut this.s,
                        &loaded.graph,
                        name,
                        lane,
                        None,
                        patch_gemv,
                        None,
                    ),
                });
                let exec = match built {
                    Ok(exec) => exec,
                    Err(error) => {
                        serve_err!(
                            "[  warn  ] Joiner ladder.  {name} could not be instantiated \
                             ({error:#}); rolling back {} pre-instantiated rung(s)",
                            execs.len()
                        );
                        uploads.rollback(|| this.s.cuda.stream_sync(this.stream));
                        this.rollback_joiner_ladder(&inserted, &execs);
                        aborted = true;
                        return false;
                    }
                };
                uploads.enqueue(name, exec, |e| {
                    this.s.cuda.graph_upload_async(e, this.stream)
                });
                execs.push(exec);
                inserted.push(key.clone());
                this.built.insert(key, exec);
                match budget.record_and_maybe_probe(execs.len(), index + 1, || {
                    uploads.sync_pending(|| this.s.cuda.stream_sync(this.stream));
                    this.s.cuda.mem_info().map(|(free, _total)| free)
                }) {
                    Ok(()) => true,
                    Err(LadderProbeErr::Probe(error)) => {
                        serve_err!(
                            "[  warn  ] Joiner ladder.  free-memory probe failed after {name} \
                             ({error}); rolling back {} pre-instantiated rung(s)",
                            execs.len()
                        );
                        uploads.rollback(|| this.s.cuda.stream_sync(this.stream));
                        this.rollback_joiner_ladder(&inserted, &execs);
                        aborted = true;
                        false
                    }
                    Err(LadderProbeErr::Refusal(refusal)) => {
                        serve_err!(
                            "[  warn  ] Joiner ladder.  {}; rolling back {} pre-instantiated rung(s)",
                            refusal.reason(margin),
                            execs.len()
                        );
                        uploads.rollback(|| this.s.cuda.stream_sync(this.stream));
                        this.rollback_joiner_ladder(&inserted, &execs);
                        aborted = true;
                        false
                    }
                }
            },
        );
        if aborted {
            return false;
        }
        if execs.is_empty() {
            serve_out!(
                "[    OK    ] Joiner ladder.  {} rung(s) [{}] already built; nothing to seed",
                rungs.len(),
                rungs
                    .iter()
                    .map(|(capacity, _)| capacity.to_string())
                    .collect::<Vec<_>>()
                    .join(",")
            );
            return true;
        }
        let free_after = match budget.finish_probe(rungs.len(), || {
            uploads.sync_pending(|| self.s.cuda.stream_sync(self.stream));
            self.s.cuda.mem_info().map(|(free, _total)| free)
        }) {
            Ok(free_after) => free_after,
            Err(LadderProbeErr::Probe(error)) => {
                serve_err!(
                    "[  warn  ] Joiner ladder.  final free-memory probe failed ({error}); \
                     rolling back {} pre-instantiated rung(s)",
                    execs.len()
                );
                uploads.rollback(|| self.s.cuda.stream_sync(self.stream));
                self.rollback_joiner_ladder(&inserted, &execs);
                return false;
            }
            Err(LadderProbeErr::Refusal(refusal)) => {
                serve_err!(
                    "[  warn  ] Joiner ladder.  {}; rolling back {} pre-instantiated rung(s)",
                    refusal.reason(margin),
                    execs.len()
                );
                uploads.rollback(|| self.s.cuda.stream_sync(self.stream));
                self.rollback_joiner_ladder(&inserted, &execs);
                return false;
            }
        };
        let uploaded = uploads.commit(
            || self.s.cuda.stream_sync(self.stream),
            &mut self.graph_uploads,
        );
        let resident = free_before.saturating_sub(free_after);
        serve_out!(
            "[    OK    ] Joiner ladder.  {} of {} graph(s) [{}] pre-instantiated ({} uploaded) \
             in {:.1}s; {:.1} MiB resident (free {:.2} -> {:.2} GiB, {:.1} GiB allocator margin \
             held)",
            execs.len(),
            rungs.len(),
            rungs
                .iter()
                .map(|(capacity, _)| capacity.to_string())
                .collect::<Vec<_>>()
                .join(","),
            uploaded,
            started.elapsed().as_secs_f32(),
            resident as f64 / (1024.0 * 1024.0),
            free_before as f64 / (1024.0 * 1024.0 * 1024.0),
            free_after as f64 / (1024.0 * 1024.0 * 1024.0),
            margin as f64 / (1024.0 * 1024.0 * 1024.0),
        );
        true
    }

    /// Undo a partial joiner ladder: drop every key it seeded and release
    /// every executable it instantiated, exactly the decode ladder's rollback.
    pub(crate) fn rollback_joiner_ladder(&mut self, inserted: &[String], execs: &[u64]) {
        for key in inserted {
            self.built.remove(key);
        }
        for &exec in execs {
            if let Err(error) = self.s.cuda.graph_exec_destroy(exec) {
                serve_err!(
                    "[  warn  ] Joiner ladder.  graph_exec_destroy failed during rollback: {error}"
                );
            }
        }
    }

    /// The packed-speculative graphs a one-lane serving round can launch on
    /// this boot, in catalog order.
    ///
    /// This boot ladder seeds the **one-lane** family of
    /// [`crate::mtp_serve::SpeculativeCatalog`]; a multi-lane cohort under the
    /// cohort mask is priced at its decode boundary, not here. The one-lane
    /// candidate set is the narrowest batch: the planner walks the catalog in
    /// `(batch, width)` order and the first batch
    /// that yields a candidate ends the walk — every wider batch is a padded
    /// capture a one-lane wave must not run — under the resolved policy's
    /// width ceiling (`draft_tokens + 1`, capped at `mtp_serve`'s
    /// `MAX_SPECULATIVE_WIDTH`) and verification budget. A pinned lane (a
    /// grammar or host-stop request, or a suppressed round's width-one retry)
    /// plans width-one graphs only, and the same padded break makes that the
    /// first width-one graph in catalog order, which the family already holds
    /// whenever the narrowest batch declares one. On the reference DSV41
    /// package the family is `packed-speculative1x8-drafts7` at its captured
    /// capacities (`tokens2`, `tokens4`, `tokens8`) plus the width-one
    /// continuation — the shapes the one-lane cost walk probes once each
    /// before its medians settle.
    ///
    /// Pure, so a CPU test can pin the gates: no catalog (a `--no-mtp` boot,
    /// or a package whose preflight refused) seeds nothing, and the
    /// policy filters keep an unreachable width or an over-budget shape lazy.
    pub(crate) fn speculative_ladder(&self) -> Vec<String> {
        let Some(catalog) = &self.mtp_catalog else {
            return Vec::new();
        };
        let policy = self.mtp_policy;
        // `plan_inner`'s one-lane width ceiling: width one at a zero draft
        // limit, else `draft_tokens + 1` capped at `mtp_serve`'s
        // `MAX_SPECULATIVE_WIDTH` (128).
        let max_width = if policy.draft_tokens == 0 {
            1
        } else {
            policy
                .draft_tokens
                .saturating_add(1)
                .min(crate::mtp_serve::MAX_SPECULATIVE_WIDTH)
        };
        let under_budget = |named: &crate::mtp_serve::NamedSpecGraph| {
            policy.max_verification_tokens == 0
                || named.graph.packed <= policy.max_verification_tokens
        };
        let graphs = catalog.graphs();
        let mut narrowest: Option<usize> = None;
        let mut family: Vec<String> = Vec::new();
        if self.mtp_split_enabled && catalog.has_split() {
            // Seed the narrowest split batch's proposal graph and every legal
            // verify rung under the boot policy so one-lane split rounds pay
            // zero lazy graph builds on the first agent turn.
            let mut split_batch: Option<usize> = None;
            for prop in catalog.split_proposals() {
                if prop.graph.width > max_width {
                    continue;
                }
                let batch = *split_batch.get_or_insert(prop.graph.batch);
                if prop.graph.batch != batch {
                    break;
                }
                let verifiers =
                    catalog.split_verifiers_for(prop, 1, policy.max_verification_tokens);
                if verifiers.is_empty() {
                    continue;
                }
                family.push(prop.name.clone());
                for verify in verifiers {
                    if !family.contains(&verify.name) {
                        family.push(verify.name.clone());
                    }
                }
            }
        } else {
            for named in graphs {
                if named.graph.width > max_width || !under_budget(named) {
                    continue;
                }
                // The catalog is `(batch, width)`-sorted, so the first graph that
                // passes the filters names the only batch a one-lane wave can run;
                // every later batch is padded and the planner breaks there.
                let batch = *narrowest.get_or_insert(named.graph.batch);
                if named.graph.batch == batch {
                    family.push(named.name.clone());
                }
            }
        }
        // A pinned lane's width-one continuation ignores the width ceiling, so
        // it can sit at a batch the family above never reaches; add the first
        // width-one graph in catalog order only when it is not already seeded.
        if let Some(named) = graphs
            .iter()
            .find(|named| named.graph.width == 1 && under_budget(named))
        {
            if !family.contains(&named.name) {
                family.push(named.name.clone());
            }
        }
        family
    }

    /// The `built` key a speculative launch reads.
    ///
    /// Both spec launch sites (`run_mtp` and `stage_spec_wave`) reach
    /// [`Self::ensure_built`] with no lane attention, no decode plan and no
    /// owned rows, and `patch_gemv` cannot fire (`is_prefill` is false for a
    /// SPECULATIVE graph), so the key is the plain name. An agreement test pins
    /// the shape against the production lookup.
    pub(crate) fn speculative_launch_key(&self, name: &str) -> String {
        crate::decode_ladder::cache_key(name, None)
    }

    /// Instantiate the packed-speculative graphs a one-lane round can launch,
    /// at boot.
    ///
    /// The ladders above seed the dense decode widths, the restore graph and
    /// the joiner-capped prefill rungs; no cold turn ever names a speculative
    /// graph, so on an `--mtp` boot the first speculative request pays every
    /// captured width's one-time build inside its own round. Measured on the
    /// #564 C1 shape (`david/ember#603` c25905): the first speculative request
    /// sits 0.419 s (LADDER) to 0.891 s (scoreboard) above its own
    /// steady-round model, and the one-lane cost walk's probe rounds — it
    /// tries every captured shape once before a measured median exists
    /// (`RoundCosts` sorts unmeasured shapes first) — cost 185–201 ms each of
    /// capture/instantiation
    /// (`docs/frontier/speculation-offer-width.md`). Under `--mtp` that is the
    /// first agent turn after boot.
    ///
    /// This seeds that one-lane family ([`Self::speculative_ladder`]) under
    /// the exact bare-name key both spec launch sites read. The gates mirror
    /// the other boot ladders: the [`crate::session::PLANE_FREE_MARGIN`] fit
    /// before and after every build, rollback to the lazy path on any refusal
    /// or build error, and reuse of a graph already in `built`. The build
    /// observes no round cost, so the arm policy still probes each shape
    /// honestly; only the builder is gone from the round.
    pub(crate) fn preinstantiate_speculative_ladder(&mut self) {
        let _ = self
            .preinstantiate_speculative_ladder_with_margin(crate::session::PLANE_FREE_MARGIN, true);
    }

    /// [`Self::preinstantiate_speculative_ladder`] with an explicit free-memory
    /// margin (`margin`). Returns `true` iff no one-lane speculative graph was
    /// left lazy.
    pub(crate) fn preinstantiate_speculative_ladder_with_margin(
        &mut self,
        margin: u64,
        allow_clamped_floor: bool,
    ) -> bool {
        let graphs = self.speculative_ladder();
        if graphs.is_empty() {
            serve_out!(
                "[    OK    ] Speculative ladder.  no one-lane speculative graph on this \
                 boot; keeping lazy graph builds"
            );
            return true;
        }
        let free_before = match self.s.cuda.mem_info() {
            Ok((free, _total)) => free,
            Err(error) => {
                serve_err!(
                    "[  warn  ] Speculative ladder.  CUDA free-memory probe failed \
                     ({error}); keeping every graph lazy"
                );
                return false;
            }
        };
        let margin = effective_boot_seed_margin(free_before, margin, allow_clamped_floor);
        let mut inserted: Vec<String> = Vec::new();
        let mut execs: Vec<u64> = Vec::new();
        let mut budget = LadderBudget::new(free_before, margin);
        let mut uploads = LadderUploadBatch::new();
        let started = std::time::Instant::now();
        self.spec_queue.seed_templates.clear();
        let retain_templates = super::queued::should_build_speculative_twins(
            true,
            self.deterministic,
            self.is_dp_ep_world(),
        );
        let pending: Vec<(usize, String)> = graphs
            .iter()
            .enumerate()
            .filter_map(|(index, name)| {
                let key = self.speculative_launch_key(name);
                (!self.built.contains_key(&key)).then(|| (index, name.clone()))
            })
            .collect();
        if let Some(&(first_index, _)) = pending.first() {
            if let Err(LadderProbeErr::Refusal(refusal)) =
                budget.check_before(0, first_index + 1, graphs.len() - first_index, || {
                    Ok::<_, anyhow::Error>(free_before)
                })
            {
                serve_err!(
                    "[  warn  ] Speculative ladder.  {}; rolling back 0 pre-instantiated \
                     graph(s)",
                    refusal.reason(margin),
                );
                return false;
            }
        }
        let mut aborted = false;
        self.walk_prefetched_graphs_prebuilt(
            &pending,
            |(_, name)| name.as_str(),
            |_| Some(false),
            |this, &(index, ref name), item_res, destroyer| {
                let key = this.speculative_launch_key(name);
                let remaining = graphs.len() - index;
                match budget.check_before(execs.len(), index + 1, remaining, || {
                    uploads.sync_pending(|| this.s.cuda.stream_sync(this.stream));
                    this.s.cuda.mem_info().map(|(free, _total)| free)
                }) {
                    Ok(()) => {}
                    Err(LadderProbeErr::Refusal(refusal)) => {
                        serve_err!(
                            "[  warn  ] Speculative ladder.  {}; rolling back {} pre-instantiated \
                             graph(s)",
                            refusal.reason(margin),
                            execs.len()
                        );
                        uploads.rollback(|| this.s.cuda.stream_sync(this.stream));
                        this.rollback_speculative_ladder(&inserted, &execs);
                        aborted = true;
                        return false;
                    }
                    Err(LadderProbeErr::Probe(error)) => {
                        serve_err!(
                            "[  warn  ] Speculative ladder.  free-memory probe failed before \
                             {name} ({error}); rolling back {} pre-instantiated graph(s)",
                            execs.len()
                        );
                        uploads.rollback(|| this.s.cuda.stream_sync(this.stream));
                        this.rollback_speculative_ladder(&inserted, &execs);
                        aborted = true;
                        return false;
                    }
                }
                // A speculative graph launches with no lane, decode or gemv
                // decoration on any boot (the key above is the bare name), so
                // the plain builder is the one the request path falls through to.
                // Retaining its `CUgraph` template lets `preinstantiate_speculative_twins`
                // instantiate the twin directly without re-reading or re-building.
                let built = item_res.and_then(|item| match item {
                    PrefetchedLadderGraph::Prebuilt(ready) => {
                        crate::session::graph_parallel::finalize_prebuilt_graph(
                            &mut this.s,
                            ready.result,
                            retain_templates,
                            destroyer,
                        )
                    }
                    PrefetchedLadderGraph::Loaded(loaded) => {
                        crate::build_loaded_graph_with_template(
                            &mut this.s,
                            &loaded.graph,
                            name,
                            retain_templates,
                        )
                    }
                });
                let (exec, template) = match built {
                    Ok(pair) => pair,
                    Err(error) => {
                        serve_err!(
                            "[  warn  ] Speculative ladder.  {name} could not be instantiated \
                             ({error:#}); rolling back {} pre-instantiated graph(s)",
                            execs.len()
                        );
                        uploads.rollback(|| this.s.cuda.stream_sync(this.stream));
                        this.rollback_speculative_ladder(&inserted, &execs);
                        aborted = true;
                        return false;
                    }
                };
                if let Some(template) = template {
                    this.spec_queue
                        .seed_templates
                        .insert(&this.s.cuda, name.clone(), template);
                }
                uploads.enqueue(name, exec, |e| {
                    this.s.cuda.graph_upload_async(e, this.stream)
                });
                execs.push(exec);
                inserted.push(key.clone());
                this.built.insert(key, exec);
                match budget.record_and_maybe_probe(execs.len(), index + 1, || {
                    uploads.sync_pending(|| this.s.cuda.stream_sync(this.stream));
                    this.s.cuda.mem_info().map(|(free, _total)| free)
                }) {
                    Ok(()) => true,
                    Err(LadderProbeErr::Probe(error)) => {
                        serve_err!(
                            "[  warn  ] Speculative ladder.  free-memory probe failed after \
                             {name} ({error}); rolling back {} pre-instantiated graph(s)",
                            execs.len()
                        );
                        uploads.rollback(|| this.s.cuda.stream_sync(this.stream));
                        this.rollback_speculative_ladder(&inserted, &execs);
                        aborted = true;
                        false
                    }
                    Err(LadderProbeErr::Refusal(refusal)) => {
                        serve_err!(
                            "[  warn  ] Speculative ladder.  {}; rolling back {} pre-instantiated \
                             graph(s)",
                            refusal.reason(margin),
                            execs.len()
                        );
                        uploads.rollback(|| this.s.cuda.stream_sync(this.stream));
                        this.rollback_speculative_ladder(&inserted, &execs);
                        aborted = true;
                        false
                    }
                }
            },
        );
        if aborted {
            return false;
        }
        if execs.is_empty() {
            serve_out!(
                "[    OK    ] Speculative ladder.  {} graph(s) already built; nothing to seed",
                graphs.len()
            );
            return true;
        }
        let free_after = match budget.finish_probe(graphs.len(), || {
            uploads.sync_pending(|| self.s.cuda.stream_sync(self.stream));
            self.s.cuda.mem_info().map(|(free, _total)| free)
        }) {
            Ok(free_after) => free_after,
            Err(LadderProbeErr::Probe(error)) => {
                serve_err!(
                    "[  warn  ] Speculative ladder.  final free-memory probe failed ({error}); \
                     rolling back {} pre-instantiated graph(s)",
                    execs.len()
                );
                uploads.rollback(|| self.s.cuda.stream_sync(self.stream));
                self.rollback_speculative_ladder(&inserted, &execs);
                return false;
            }
            Err(LadderProbeErr::Refusal(refusal)) => {
                serve_err!(
                    "[  warn  ] Speculative ladder.  {}; rolling back {} pre-instantiated \
                     graph(s)",
                    refusal.reason(margin),
                    execs.len()
                );
                uploads.rollback(|| self.s.cuda.stream_sync(self.stream));
                self.rollback_speculative_ladder(&inserted, &execs);
                return false;
            }
        };
        let uploaded = uploads.commit(
            || self.s.cuda.stream_sync(self.stream),
            &mut self.graph_uploads,
        );
        let resident = free_before.saturating_sub(free_after);
        serve_out!(
            "[    OK    ] Speculative ladder.  {} of {} graph(s) [{}] pre-instantiated ({} \
             uploaded) in {:.1}s; {:.1} MiB resident (free {:.2} -> {:.2} GiB, {:.1} GiB \
             allocator margin held)",
            execs.len(),
            graphs.len(),
            graphs.join(","),
            uploaded,
            started.elapsed().as_secs_f32(),
            resident as f64 / (1024.0 * 1024.0),
            free_before as f64 / (1024.0 * 1024.0 * 1024.0),
            free_after as f64 / (1024.0 * 1024.0 * 1024.0),
            margin as f64 / (1024.0 * 1024.0 * 1024.0),
        );
        true
    }

    /// Undo a partial speculative ladder: drop every key it seeded and release
    /// every executable it instantiated, exactly the decode ladder's rollback.
    pub(crate) fn rollback_speculative_ladder(&mut self, inserted: &[String], execs: &[u64]) {
        self.spec_queue.seed_templates.clear();
        for key in inserted {
            self.built.remove(key);
        }
        for &exec in execs {
            if let Err(error) = self.s.cuda.graph_exec_destroy(exec) {
                serve_err!(
                    "[  warn  ] Speculative ladder.  graph_exec_destroy failed during \
                     rollback: {error}"
                );
            }
        }
    }

    /// Stream `items` in exact order through bounded-window parallel graph
    /// loading (`SEED_PREFETCH_WINDOW`). On Payload-2 packages without an
    /// overlay, worker threads decompress, parse, rank-lower, and construct
    /// uninstantiated `CUgraph` templates ahead of `visit` (for every item
    /// where `prebuild_of` returns `Some(lane_attn)`), while an asynchronous
    /// template destroyer frees discarded templates off the main thread.
    ///
    /// Returning `false` from `visit` cancels any in-flight background prefetch
    /// immediately and stops iteration.
    fn walk_prefetched_graphs_prebuilt<T>(
        &mut self,
        items: &[T],
        name_of: impl Fn(&T) -> &str,
        prebuild_of: impl Fn(&T) -> Option<bool>,
        mut visit: impl FnMut(
            &mut Self,
            &T,
            Result<PrefetchedLadderGraph<'_>>,
            Option<&crate::session::graph_parallel::AsyncGraphDestroyer>,
        ) -> bool,
    ) {
        use crate::session::graph_batch::{
            emit_rank_audit, plan_seed_runs, plan_seed_windows, prefetch_worker_budget,
            stream_payload2_graphs_prebuilt, LoadedGraph, PrefetchedSeedGraph, RunPrebuildPlan,
            SEED_GRAPH_BUILD_INFLIGHT, SEED_PREFETCH_WINDOW, SEED_STREAM_INFLIGHT,
        };
        use crate::session::graph_parallel::{
            with_async_graph_destroyer, ParallelGraphBuildContext,
        };
        use std::sync::atomic::{AtomicBool, Ordering};

        if items.is_empty() {
            return;
        }
        let man_raw = std::sync::Arc::clone(&self.s.man_raw);
        let meta = match self.s.pkg.metadata_of(&man_raw) {
            Ok(meta) => meta,
            Err(error) => {
                let msg = error.to_string();
                for item in items {
                    if !visit(self, item, Err(anyhow::anyhow!("{msg}")), None) {
                        break;
                    }
                }
                return;
            }
        };

        let p2_for_prefetch = if self.s.overlay.is_none() {
            self.s.pkg.payload2_shared()
        } else {
            None
        };
        if let Some(p2) = p2_for_prefetch {
            let pk = self.s.pk;
            let mut rank_ctx = self.s.rank_ctx.take();
            let rank_u32 = match rank_ctx.as_ref() {
                Some(ctx) => match u32::try_from(ctx.rank) {
                    Ok(r) if self.s.pkg.prepare_rank_read(&meta, &pk, ctx.rank).is_ok() => Some(r),
                    _ => {
                        self.s.rank_ctx = rank_ctx;
                        let windows = plan_seed_windows(items, &name_of, SEED_PREFETCH_WINDOW);
                        self.walk_batched_graphs(&meta, items, &windows, &mut |this, item, res| {
                            visit(this, item, res.map(PrefetchedLadderGraph::Loaded), None)
                        });
                        return;
                    }
                },
                None => None,
            };
            let mut own_audits = rank_ctx
                .as_mut()
                .map(|ctx| std::mem::take(&mut ctx.own_audits))
                .unwrap_or_default();
            let lower_plan = match rank_ctx.as_ref() {
                Some(ctx) => {
                    let lower_ctx = ember_core::rank::LowerContext::new(
                        ctx.rank,
                        &ctx.directory,
                        &ctx.rank_zero,
                        &ctx.schedule,
                        &ctx.tensors,
                    );
                    match ember_core::rank::LowerPlan::new(&lower_ctx) {
                        Ok(plan) => Some(plan),
                        Err(_) => {
                            if let Some(mut ctx) = rank_ctx {
                                ctx.own_audits = own_audits;
                                self.s.rank_ctx = Some(ctx);
                            }
                            let windows = plan_seed_windows(items, &name_of, SEED_PREFETCH_WINDOW);
                            self.walk_batched_graphs(
                                &meta,
                                items,
                                &windows,
                                &mut |this, item, res| {
                                    visit(this, item, res.map(PrefetchedLadderGraph::Loaded), None)
                                },
                            );
                            return;
                        }
                    }
                }
                None => None,
            };
            let runs = plan_seed_runs(items, &name_of);
            let run_names: Vec<&str> = runs.iter().map(|r| r.name.as_str()).collect();
            let run_plans: Vec<RunPrebuildPlan> = runs
                .iter()
                .map(|r| {
                    if r.end - r.start == 1 {
                        match prebuild_of(&items[r.start]) {
                            Some(lane_attn) => RunPrebuildPlan::Single {
                                lane_attn,
                                allow_instantiate: false,
                            },
                            None => RunPrebuildPlan::Skip,
                        }
                    } else {
                        let mut variants = Vec::with_capacity(r.end - r.start);
                        for item in &items[r.start..r.end] {
                            match prebuild_of(item) {
                                Some(lane_attn) => variants.push((lane_attn, false)),
                                None => return RunPrebuildPlan::Skip,
                            }
                        }
                        RunPrebuildPlan::Multi(variants)
                    }
                })
                .collect();
            let any_prebuild = run_plans.iter().any(RunPrebuildPlan::is_enabled);
            let cuda_owner = std::rc::Rc::clone(&self.s.cuda);
            let graph_ctx = if any_prebuild {
                cuda_owner.boot_graph_context()
            } else {
                None
            };
            let parallel_ctx = if graph_ctx.is_some() {
                ParallelGraphBuildContext::try_new(&mut self.s, &run_names)
            } else {
                None
            };
            let prebuilt = graph_ctx.zip(parallel_ctx.as_ref());
            let max_inflight = if prebuilt.is_some() {
                SEED_GRAPH_BUILD_INFLIGHT
            } else {
                SEED_STREAM_INFLIGHT
            };
            let workers = prefetch_worker_budget();
            let cancel = AtomicBool::new(false);
            let destroyer_ctx = if prebuilt.is_some() { graph_ctx } else { None };
            with_async_graph_destroyer(destroyer_ctx, |destroyer| {
                stream_payload2_graphs_prebuilt(
                    p2.as_ref(),
                    rank_u32,
                    lower_plan.as_ref(),
                    &run_names,
                    &run_plans,
                    prebuilt,
                    None,
                    &cancel,
                    workers,
                    max_inflight,
                    |run_idx, prefetched, _wait| {
                        let run = &runs[run_idx];
                        match prefetched {
                            PrefetchedSeedGraph::Prebuilt(ready) => {
                                let item = &items[run.start];
                                let name = name_of(item);
                                emit_rank_audit(&mut own_audits, name, ready.audit.as_ref());
                                if !visit(
                                    self,
                                    item,
                                    Ok(PrefetchedLadderGraph::Prebuilt(ready)),
                                    destroyer,
                                ) {
                                    cancel.store(true, Ordering::Release);
                                    return false;
                                }
                            }
                            PrefetchedSeedGraph::PrebuiltBatch {
                                audit,
                                items: batch,
                            } => {
                                for (item, ready) in items[run.start..run.end].iter().zip(batch) {
                                    let name = name_of(item);
                                    emit_rank_audit(&mut own_audits, name, audit.as_ref());
                                    if !visit(
                                        self,
                                        item,
                                        Ok(PrefetchedLadderGraph::Prebuilt(ready)),
                                        destroyer,
                                    ) {
                                        cancel.store(true, Ordering::Release);
                                        return false;
                                    }
                                }
                            }
                            PrefetchedSeedGraph::Ready(loaded) => {
                                for item in &items[run.start..run.end] {
                                    let name = name_of(item);
                                    emit_rank_audit(&mut own_audits, name, loaded.audit.as_ref());
                                    let res = Ok(PrefetchedLadderGraph::Loaded(LoadedGraph {
                                        graph: std::sync::Arc::clone(&loaded.graph),
                                        audit: loaded.audit.clone(),
                                    }));
                                    if !visit(self, item, res, destroyer) {
                                        cancel.store(true, Ordering::Release);
                                        return false;
                                    }
                                }
                            }
                            PrefetchedSeedGraph::NeedsFallback => {
                                let loaded = match (rank_u32, lower_plan.as_ref()) {
                                    (Some(r), Some(plan)) => self
                                        .s
                                        .pkg
                                        .graph_for_rank(
                                            &meta,
                                            &pk,
                                            self.namespace,
                                            r as usize,
                                            &run.name,
                                        )
                                        .map_err(|e| e.to_string())
                                        .and_then(|rg| plan.lower(&rg).map_err(|e| e.to_string()))
                                        .map(|lg| LoadedGraph {
                                            graph: std::sync::Arc::new(lg.graph),
                                            audit: Some(lg.own_audit),
                                        }),
                                    _ => self
                                        .s
                                        .pkg
                                        .graph(&meta, &pk, self.namespace, &run.name)
                                        .map(|g| LoadedGraph {
                                            graph: std::sync::Arc::new(g),
                                            audit: None,
                                        })
                                        .map_err(|e| e.to_string()),
                                };
                                for item in &items[run.start..run.end] {
                                    let name = name_of(item);
                                    let res = match &loaded {
                                        Ok(ok) => {
                                            emit_rank_audit(
                                                &mut own_audits,
                                                name,
                                                ok.audit.as_ref(),
                                            );
                                            Ok(PrefetchedLadderGraph::Loaded(LoadedGraph {
                                                graph: std::sync::Arc::clone(&ok.graph),
                                                audit: ok.audit.clone(),
                                            }))
                                        }
                                        Err(msg) => Err(anyhow::anyhow!("{msg}")),
                                    };
                                    if !visit(self, item, res, destroyer) {
                                        cancel.store(true, Ordering::Release);
                                        return false;
                                    }
                                }
                            }
                            PrefetchedSeedGraph::Err(error) => {
                                let msg = format!("{error:#}");
                                for item in &items[run.start..run.end] {
                                    if !visit(self, item, Err(anyhow::anyhow!("{msg}")), destroyer)
                                    {
                                        cancel.store(true, Ordering::Release);
                                        return false;
                                    }
                                }
                            }
                        }
                        true
                    },
                );
            });
            if let Some(pctx) = parallel_ctx {
                pctx.merge_into_session(&mut self.s);
            }
            drop(lower_plan);
            if let Some(mut ctx) = rank_ctx {
                ctx.own_audits = own_audits;
                self.s.rank_ctx = Some(ctx);
            }
            return;
        }
        let windows = plan_seed_windows(items, &name_of, SEED_PREFETCH_WINDOW);
        self.walk_batched_graphs(&meta, items, &windows, &mut |this, item, res| {
            visit(this, item, res.map(PrefetchedLadderGraph::Loaded), None)
        });
    }

    fn walk_batched_graphs<T>(
        &mut self,
        meta: &ember_core::Metadata<'_>,
        items: &[T],
        windows: &[crate::session::graph_batch::SeedWindow],
        visit: &mut impl FnMut(&mut Self, &T, Result<crate::session::graph_batch::LoadedGraph>) -> bool,
    ) {
        use crate::session::graph_batch::{
            load_graphs_for_launch_batch_with_meta, record_session_audit, LoadedGraph,
        };
        for win in windows {
            let name_refs: Vec<&str> = win.unique_names.iter().map(String::as_str).collect();
            let loaded = load_graphs_for_launch_batch_with_meta(
                &mut self.s,
                meta,
                &name_refs,
                self.namespace,
            );
            for (local_idx, item) in items[win.start..win.end].iter().enumerate() {
                let u = win.seed_to_unique[local_idx];
                let res = match &loaded[u] {
                    Ok(ok) => {
                        record_session_audit(&mut self.s, &win.unique_names[u], ok.audit.as_ref());
                        Ok(LoadedGraph {
                            graph: std::sync::Arc::clone(&ok.graph),
                            audit: ok.audit.clone(),
                        })
                    }
                    Err(e) => Err(anyhow::anyhow!("{e:#}")),
                };
                if !visit(self, item, res) {
                    return;
                }
            }
        }
    }

    /// Every image needs a vision graph. Checked before a streaming response
    /// starts, so an image a text-only package cannot serve is a 422 instead of
    /// an empty completion or a broken SSE stream.
    pub(crate) fn ensure_images_servable(&self, images: &[ember_core::VisionInputs]) -> Result<()> {
        let strict = images.len() > 1;
        match image_support_error(images, VisionLimits::of(&self.contracts), |patches| {
            crate::contract_stage::vision_coverage(&self.contracts, patches, strict)
        }) {
            Some(message) => anyhow::bail!("{message}"),
            None => Ok(()),
        }
    }

    /// One request, staged entirely from the package's contracts and launched
    /// one graph per ladder step. No capture, no template, no resume: each
    /// request is a full prefill, which is what a contract-only package can
    /// promise until the prefix path is ported.
    #[allow(clippy::too_many_arguments)]
    /// The graph schedule for one request, and the chunk windows the publisher's
    /// ladder uses. The batch path and the single path both come through here so a
    /// package can only fail to plan in one place.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn plan_ladder_cached(
        &mut self,
        ids_len: usize,
        budget: u32,
        resume: &crate::contract_stage::Resume,
        images: &[ember_core::VisionInputs],
        audio: Option<&ember_core::audio::AudioInputs>,
        allow_mtp: bool,
        allow_checkpoint: bool,
        session_boundary: usize,
        exact_end_ok: bool,
        cold_shared_head: bool,
        bypass_cache: bool,
        decode_launches: bool,
    ) -> Result<(Vec<String>, Vec<Option<(usize, usize)>>)> {
        self.ensure_contract_cache_ready();
        self.plan_ladder_with_cache(
            Some(self.dense_resident.contract_cache()),
            ids_len,
            budget,
            resume,
            images,
            audio,
            allow_mtp,
            allow_checkpoint,
            session_boundary,
            exact_end_ok,
            cold_shared_head,
            bypass_cache,
            decode_launches,
        )
    }

    #[cfg_attr(not(test), allow(dead_code))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn plan_ladder(
        &self,
        ids_len: usize,
        budget: u32,
        resume: &crate::contract_stage::Resume,
        images: &[ember_core::VisionInputs],
        audio: Option<&ember_core::audio::AudioInputs>,
        allow_mtp: bool,
        allow_checkpoint: bool,
        session_boundary: usize,
        exact_end_ok: bool,
        cold_shared_head: bool,
        bypass_cache: bool,
        decode_launches: bool,
    ) -> Result<(Vec<String>, Vec<Option<(usize, usize)>>)> {
        self.plan_ladder_with_cache(
            None,
            ids_len,
            budget,
            resume,
            images,
            audio,
            allow_mtp,
            allow_checkpoint,
            session_boundary,
            exact_end_ok,
            cold_shared_head,
            bypass_cache,
            decode_launches,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn plan_ladder_with_cache(
        &self,
        cache: Option<&crate::contract_stage::CompiledContractCache>,
        ids_len: usize,
        budget: u32,
        resume: &crate::contract_stage::Resume,
        images: &[ember_core::VisionInputs],
        audio: Option<&ember_core::audio::AudioInputs>,
        allow_mtp: bool,
        // Whether the ladder may schedule a session/prefix checkpoint launch.
        // `--session-cache` takes its only checkpoint at a page-whole boundary
        // strictly inside the prompt (`default_ladder_session`), i.e. in this
        // prefill ladder and before any decode launch; there is no in-decode
        // snapshot. The single request path of a world has no plan, so it
        // stages no checkpoint: the rank-local snapshot row would otherwise be
        // a gated launch every rank decides for itself.
        allow_checkpoint: bool,
        session_boundary: usize,
        // The request's `--exact-continue` render evidence
        // (`ChatInput::exact_end_ok`). With it, the session ladder takes its
        // one checkpoint at the prompt's exact end instead of the split.
        exact_end_ok: bool,
        // True when the request carries a cold shared head below
        // `session_boundary`, so `budget == 1` still checkpoints
        // `session_boundary` instead of private prompt end.
        cold_shared_head: bool,
        // The request-level `ember_test.session_cache: false` bypass. It makes
        // this one request's ladder the one a boot with both caches off plans:
        // the session and legacy-split branches are skipped, while
        // `allow_checkpoint` still decides whether the package's ordinary
        // closing snapshots stay. Folding the two into one flag would change
        // the launch list the `--session-cache off` reference boot plans.
        bypass_cache: bool,
        // Whether the caller runs the planned decode launches. The batch path
        // stages its decode steps from `decode_batch` and cuts this list at the
        // first decode, so building one name per budget token there is pure
        // cost: an omitted limit can be the whole declared window.
        decode_launches: bool,
    ) -> Result<(Vec<String>, Vec<Option<(usize, usize)>>)> {
        // Every image needs a vision graph. A text-only package still accepts and
        // tokenises an image, so without this the model answers about a picture it never
        // saw: the store's gemma-4-12b-it has no vision graph and answered "Black" for a
        // solid red image. The HTTP seam checks this before replying, too.
        self.ensure_images_servable(images)?;
        // Media owns its pages and never restores a text prefix; a caller that
        // bypassed that rule would stage one tower for N images through the resume
        // ladder. Fail closed instead of silently dropping the surplus images.
        if !images.is_empty() && resume.prefix_len > 0 {
            anyhow::bail!(
                "image requests cannot resume a text prefix; the media path must start fresh"
            );
        }
        // A full hit (`--exact-resume`): admission granted an entry whose span
        // is the whole prompt, so there is nothing to prefill. Restore it and
        // sample the first token with the resume graph, on either arm.
        if resume.prefix_len > 0 && resume.prefix_len == ids_len {
            return match cache {
                Some(c) => crate::contract_stage::default_ladder_full_hit_cached(
                    c,
                    budget,
                    decode_launches,
                ),
                None => crate::contract_stage::default_ladder_full_hit(
                    &self.contracts,
                    budget,
                    decode_launches,
                ),
            };
        }
        // A batch lane never runs the planned decode launches, so plan the
        // prefill prefix only: one name per budget token would otherwise be
        // built for a budget that can be the whole declared window.
        let dense_budget = if decode_launches { budget } else { 1 };
        let mut windows: Vec<Option<(usize, usize)>> = Vec::new();
        let names = if allow_mtp
            && self.mtp
            && resume.prefix_len == 0
            && images.is_empty()
            && audio.is_none()
        {
            // A package without a speculative graph has no MTP ladder - but that is a
            // property of the package, not a failure of the request. Say so and use the
            // ordinary ladder, because answering an empty completion and a warning is
            // how a whole package looked broken (measured on the store's qwen3-0.6b,
            // whose 27 graphs are all dense).
            let pub_res = match cache {
                Some(c) => crate::contract_stage::default_ladder_publisher_cached(
                    c,
                    &self.contracts,
                    ids_len,
                    budget,
                    self.prefill_split,
                ),
                None => crate::contract_stage::default_ladder_publisher(
                    &self.contracts,
                    ids_len,
                    budget,
                    self.prefill_split,
                ),
            };
            match pub_res {
                Ok((l, w)) => {
                    windows = w;
                    l
                }
                Err(e) if e.to_string().contains("no speculative graph") => {
                    serve_err!(
                        "[   warn   ] MTP.      {e}; using the dense ladder for this request"
                    );
                    crate::contract_stage::default_ladder(&self.contracts, ids_len, dense_budget)?
                }
                Err(e) => return Err(e),
            }
        } else if self.session_cache
            && !bypass_cache
            && self.contract
            && allow_checkpoint
            && images.is_empty()
            && audio.is_none()
        {
            // `--session-cache` grows one resident entry per conversation. The
            // ladder leaves a page-whole checkpoint at the prompt split — the
            // last page every replay of this conversation reproduces — and
            // nowhere else, so a finished turn can extend its entry only
            // through the prompt.
            let exact = self.prefix_exact_for_budget(exact_end_ok, budget, cold_shared_head);
            let (names, w) = match cache {
                Some(c) => crate::contract_stage::default_ladder_session_cached(
                    c,
                    &self.contracts,
                    ids_len,
                    dense_budget,
                    resume.prefix_len,
                    self.page_tokens,
                    session_boundary,
                    exact,
                )?,
                None => crate::contract_stage::default_ladder_session(
                    &self.contracts,
                    ids_len,
                    dense_budget,
                    resume.prefix_len,
                    self.page_tokens,
                    session_boundary,
                    exact,
                )?,
            };
            windows = w;
            names
        } else if resume.prefix_len > 0 {
            crate::contract_stage::default_ladder_resume(
                &self.contracts,
                resume.prefix_len,
                ids_len,
                dense_budget,
                images.first(),
            )?
        } else if self.prefix_cache
            && !bypass_cache
            && allow_checkpoint
            && images.is_empty()
            && audio.is_none()
        {
            // A fresh request under `--prefix-cache` splits at a whole page so the
            // snapshot it leaves is a prefix this server can actually restore: the
            // entry `prefix_store` stores is page-rounded, and a snapshot taken at
            // the prompt's end would be *ahead* of that prefix.
            let page = self.page_tokens.max(1);
            let mut split = ids_len / page * page;
            if split >= ids_len {
                split = split.saturating_sub(page);
            }
            if split == 0 {
                crate::contract_stage::default_ladder_with_images(
                    &self.contracts,
                    ids_len,
                    dense_budget,
                    images,
                    audio,
                )?
            } else {
                let (names, w) = match cache {
                    Some(c) => crate::contract_stage::default_ladder_split_cached(
                        c,
                        ids_len,
                        dense_budget,
                        split,
                    )?,
                    None => crate::contract_stage::default_ladder_split(
                        &self.contracts,
                        ids_len,
                        dense_budget,
                        split,
                    )?,
                };
                windows = w;
                names
            }
        } else {
            crate::contract_stage::default_ladder_with_images(
                &self.contracts,
                ids_len,
                dense_budget,
                images,
                audio,
            )?
        };
        if !allow_checkpoint || (!self.prefix_cache && resume.snapshot_slot == 0) {
            // Keep the request's own launch order but drop every maintenance
            // snapshot. `default_ladder` closes the request with the package's
            // snapshot graph even without the session cache; that launch writes
            // this rank's row and is not planned, so a world single request
            // must not stage it.
            let aligned = windows.len() == names.len();
            let mut kept_names = Vec::with_capacity(names.len());
            let mut kept_windows = Vec::with_capacity(windows.len());
            for (index, name) in names.into_iter().enumerate() {
                let is_snap = match cache {
                    Some(c) => c.is_graph_kind(
                        &self.contracts,
                        &name,
                        crate::contract_stage::kind::SNAPSHOT,
                    ),
                    None => crate::contract_stage::is_snapshot_graph(&self.contracts, &name),
                };
                if is_snap {
                    continue;
                }
                kept_names.push(name);
                if aligned {
                    kept_windows.push(windows[index]);
                }
            }
            return Ok((kept_names, if aligned { kept_windows } else { windows }));
        }
        Ok((names, windows))
    }
}

#[cfg(test)]
mod ladder_fastpath_tests {
    use super::*;

    fn reference_graph_key(
        name: &str,
        lane_attn: bool,
        decode: Option<crate::decode_attn::Request>,
        owned_decode: Option<&[crate::decode_batch::Row]>,
        patch_gemv: bool,
    ) -> String {
        match (lane_attn, decode, owned_decode) {
            (_, _, Some(rows)) => format!("{name}#step{}", rows.len()),
            (true, _, None) => format!("{name}#lane{}", if patch_gemv { "#gemv" } else { "" }),
            (false, Some(request), None) => crate::decode_ladder::cache_key(name, Some(request)),
            (false, None, None) if patch_gemv => format!("{name}#gemv"),
            (false, None, None) => crate::decode_ladder::cache_key(name, None),
        }
    }

    #[test]
    fn with_formatted_graph_key_matches_reference_across_all_modes_and_overflow() {
        let long_name = "g".repeat(140);
        let owned = vec![
            crate::decode_batch::Row {
                slot: 0,
                position: 10,
            };
            8
        ];
        let dense_req = crate::decode_attn::Request::new(131_033, 8);
        let packed_req = crate::decode_attn::Request::packed_for_test(4_096, 1);
        for name in [
            "decode8",
            "prefill4096",
            "packed-speculative8x8",
            &long_name,
        ] {
            for lane_attn in [false, true] {
                for patch_gemv in [false, true] {
                    for decode in [None, Some(dense_req), Some(packed_req)] {
                        for owned_decode in [None, Some(owned.as_slice())] {
                            let expected = reference_graph_key(
                                name,
                                lane_attn,
                                decode,
                                owned_decode,
                                patch_gemv,
                            );
                            let got = with_formatted_graph_key(
                                name,
                                lane_attn,
                                decode,
                                owned_decode,
                                patch_gemv,
                                str::to_owned,
                            );
                            assert_eq!(got, expected);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn name_width_fast_scan_matches_reference_and_edges() {
        fn ref_name_width(name: &str) -> Option<u32> {
            let digits: String = name
                .chars()
                .skip_while(|c| !c.is_ascii_digit())
                .take_while(char::is_ascii_digit)
                .collect();
            digits.parse().ok()
        }
        for name in [
            "",
            "abc",
            "init0",
            "init007",
            "init32",
            "prefill4096-no-mtp",
            "packed-speculative8x8",
            "decode4294967295",
            "decode4294967296",
            "x999999999999999999999",
            "λ42tail",
        ] {
            assert_eq!(name_width(name), ref_name_width(name), "name={name:?}");
        }
    }

    #[test]
    fn ladder_budget_batches_mem_info_on_ample_vram_and_matches_exact_final_free() {
        let gib = 1u64 << 30;
        let mib = 1u64 << 20;
        let margin = gib;
        let free_before = 32 * gib;
        let cost_per_graph = 16 * mib;

        for &(graphs, max_probes) in &[(8usize, 2usize), (16usize, 3usize)] {
            let mut live_free = free_before;
            let mut probes = 0usize;
            let mut budget = LadderBudget::new(free_before, margin);
            for i in 0..graphs {
                budget
                    .check_before(i, i + 1, graphs - i, || -> Result<u64> {
                        probes += 1;
                        Ok(live_free)
                    })
                    .expect("ample VRAM fits");
                live_free -= cost_per_graph;
                budget
                    .record_and_maybe_probe(i + 1, i + 1, || -> Result<u64> {
                        probes += 1;
                        Ok(live_free)
                    })
                    .expect("ample VRAM fits_after");
            }
            let free_after = budget
                .finish_probe(graphs, || -> Result<u64> {
                    probes += 1;
                    Ok(live_free)
                })
                .expect("final probe passes");
            assert_eq!(free_after, free_before - (graphs as u64) * cost_per_graph);
            assert!(
                probes <= max_probes,
                "graphs={graphs}: expected <= {max_probes} probes (excluding entry), got {probes}"
            );
        }
    }

    #[test]
    fn ladder_budget_refreshes_on_conservative_overestimate_and_catches_margin_breach() {
        let gib = 1u64 << 30;
        let mib = 1u64 << 20;
        let floor = crate::decode_ladder::FIRST_GRAPH_FLOOR;
        let margin = gib;

        // Scenario A: live VRAM fits 10 x 8 MiB graphs above `margin + 10 * floor`,
        // but conservative unprobed `floor` charges exceed remaining headroom mid-way.
        // `check_before` must refresh live VRAM instead of falsely rolling back.
        let free_before = margin + 10 * floor;
        let mut live_free = free_before;
        let mut budget = LadderBudget::new(free_before, margin);
        for i in 0..10 {
            budget
                .check_before(i, i + 1, 10 - i, || -> Result<u64> { Ok(live_free) })
                .expect("live refresh must prevent false rollback");
            live_free -= 8 * mib;
            budget
                .record_and_maybe_probe(i + 1, i + 1, || -> Result<u64> { Ok(live_free) })
                .expect("fits_after passes");
        }
        let free_after = budget
            .finish_probe(10, || -> Result<u64> { Ok(live_free) })
            .expect("final check passes");
        assert_eq!(free_after, free_before - 80 * mib);

        // Scenario B: a real VRAM breach during an unprobed window is caught
        // before commit (either at the next periodic probe or `finish_probe`).
        let mut live_free = margin + 4 * gib;
        let mut budget = LadderBudget::new(live_free, margin);
        let mut refused = false;
        for i in 0..6 {
            budget
                .check_before(i, i + 1, 6 - i, || -> Result<u64> { Ok(live_free) })
                .expect("pre-check passes");
            if i == 4 {
                live_free = margin - 64 * mib;
            } else {
                live_free = live_free.saturating_sub(16 * mib);
            }
            if matches!(
                budget.record_and_maybe_probe(i + 1, i + 1, || -> Result<u64> { Ok(live_free) }),
                Err(LadderProbeErr::Refusal(_))
            ) {
                refused = true;
                break;
            }
        }
        if !refused {
            assert!(matches!(
                budget.finish_probe(6, || -> Result<u64> { Ok(live_free) }),
                Err(LadderProbeErr::Refusal(_))
            ));
        }
    }

    #[test]
    fn ladder_budget_propagates_probe_errors_at_mid_and_final_gates() {
        let gib = 1u64 << 30;
        let margin = gib;
        let free_before = 16 * gib;

        // Mid-ladder probe error on graph 0 (forced initial measurement).
        let mut budget = LadderBudget::new(free_before, margin);
        let err = budget.record_and_maybe_probe(1, 1, || -> Result<u64> {
            anyhow::bail!("injected mid probe failure")
        });
        assert!(matches!(err, Err(LadderProbeErr::Probe(_))));

        // Final probe error after unprobed trailing graphs.
        let mut budget = LadderBudget::new(free_before, margin);
        budget
            .record_and_maybe_probe(1, 1, || -> Result<u64> { Ok(free_before - (16 << 20)) })
            .unwrap();
        budget
            .record_and_maybe_probe(2, 2, || -> Result<u64> {
                panic!("graph 2 should not probe under ample VRAM")
            })
            .unwrap();
        let err = budget.finish_probe(2, || -> Result<u64> {
            anyhow::bail!("injected final probe failure")
        });
        assert!(matches!(err, Err(LadderProbeErr::Probe(_))));
    }

    #[test]
    fn ladder_upload_batch_overlaps_async_uploads_and_syncs_only_at_probe_and_commit() {
        let gib = 1u64 << 30;
        let mib = 1u64 << 20;
        let margin = gib;
        let mut live_free = 32 * gib;
        let mut graph_uploads = 0u64;
        let mut total_syncs = 0usize;
        let mut total_uploaded_calls = 0usize;

        // Simulate the 5 hot pre-/health boot ladders on a typical DSV41 boot:
        // 6 decode + 1 restore + 4 joiner prefill + 8 speculative + 8 twins = 27 graphs.
        for &(ladder_name, count) in &[
            ("decode", 6usize),
            ("restore", 1),
            ("joiner_prefill", 4),
            ("speculative", 8),
            ("speculative_twins", 8),
        ] {
            let mut log: Vec<&'static str> = Vec::new();
            let mut budget = LadderBudget::new(live_free, margin);
            let mut uploads = LadderUploadBatch::new();
            let mut in_flight_uploads = 0usize;
            for i in 0..count {
                budget
                    .check_before(i, i + 1, count - i, || -> Result<u64> {
                        uploads.sync_pending(|| {
                            log.push("sync");
                            in_flight_uploads = 0;
                            total_syncs += 1;
                            Ok(())
                        });
                        assert_eq!(
                            in_flight_uploads, 0,
                            "{ladder_name}: mem_info must follow sync"
                        );
                        log.push("mem_info");
                        Ok(live_free)
                    })
                    .expect("ample VRAM fits");
                live_free -= 16 * mib;
                assert!(uploads.enqueue(ladder_name, (i + 1) as u64, |_exec| {
                    log.push("upload_async");
                    in_flight_uploads += 1;
                    total_uploaded_calls += 1;
                    Ok(())
                }));
                budget
                    .record_and_maybe_probe(i + 1, i + 1, || -> Result<u64> {
                        uploads.sync_pending(|| {
                            log.push("sync");
                            in_flight_uploads = 0;
                            total_syncs += 1;
                            Ok(())
                        });
                        assert_eq!(
                            in_flight_uploads, 0,
                            "{ladder_name}: mem_info must follow sync"
                        );
                        log.push("mem_info");
                        Ok(live_free)
                    })
                    .expect("fits_after passes");
            }
            let _free_after = budget
                .finish_probe(count, || -> Result<u64> {
                    uploads.sync_pending(|| {
                        log.push("sync");
                        in_flight_uploads = 0;
                        total_syncs += 1;
                        Ok(())
                    });
                    assert_eq!(in_flight_uploads, 0);
                    log.push("mem_info");
                    Ok(live_free)
                })
                .expect("finish_probe passes");
            let committed = uploads.commit(
                || {
                    log.push("sync");
                    in_flight_uploads = 0;
                    total_syncs += 1;
                    Ok(())
                },
                &mut graph_uploads,
            );
            assert_eq!(committed, count);
            assert_eq!(in_flight_uploads, 0);
            assert!(!uploads.has_pending_sync());
            assert_eq!(uploads.uploaded(), 0);
            // Multi-rung ladders must overlap interior uploads with CPU builds
            // (strictly fewer syncs than uploaded graphs).
            let ladder_syncs = log.iter().filter(|&&op| op == "sync").count();
            if count > 1 {
                assert!(
                    ladder_syncs < count,
                    "{ladder_name}: expected overlapped uploads (< {count} syncs), got {ladder_syncs} ({log:?})"
                );
            } else {
                assert_eq!(ladder_syncs, 1, "single-graph restore syncs exactly once");
            }
        }
        assert_eq!(total_uploaded_calls, 27);
        assert_eq!(graph_uploads, 27);
        // 6 decode (2) + 1 restore (1) + 4 joiner (2) + 8 spec (2) + 8 twins (2) = 9 syncs vs 27 lazy uploads.
        assert_eq!(total_syncs, 9);
    }

    #[test]
    fn ladder_upload_batch_syncs_before_rollback_destroy_and_keeps_upload_errors_non_fatal() {
        let mut graph_uploads = 5u64;
        let mut events: Vec<&'static str> = Vec::new();
        let mut uploads = LadderUploadBatch::new();

        // 1. Non-fatal single-graph upload error does not increment uploaded count
        //    or arm pending_sync, while valid graphs still upload.
        assert!(uploads.enqueue("g0", 10, |_| {
            events.push("upload_10");
            Ok(())
        }));
        assert!(!uploads.enqueue("g1", 11, |_| {
            events.push("upload_11_err");
            anyhow::bail!("simulated driver upload refusal")
        }));
        assert!(uploads.enqueue("g2", 12, |_| {
            events.push("upload_12");
            Ok(())
        }));
        assert_eq!(uploads.uploaded(), 2);
        assert!(uploads.has_pending_sync());

        // 2. Rollback drains the stream strictly before any `graph_exec_destroy`
        //    and leaves `graph_uploads` unchanged.
        uploads.rollback(|| {
            events.push("sync_before_destroy");
            Ok(())
        });
        events.push("destroy_execs");
        assert_eq!(uploads.uploaded(), 0);
        assert!(!uploads.has_pending_sync());
        assert_eq!(graph_uploads, 5);
        assert_eq!(
            events,
            vec![
                "upload_10",
                "upload_11_err",
                "upload_12",
                "sync_before_destroy",
                "destroy_execs",
            ]
        );

        // 3. Stream sync error clears pending_sync cleanly without panicking.
        assert!(uploads.enqueue("g3", 13, |_| Ok(())));
        uploads.sync_pending(|| anyhow::bail!("simulated stream sync failure"));
        assert!(!uploads.has_pending_sync());
        let committed = uploads.commit(
            || panic!("commit must not re-sync when pending_sync is already false"),
            &mut graph_uploads,
        );
        assert_eq!(committed, 1);
        assert_eq!(graph_uploads, 6);
    }
}
