//!
//! Pure std-only: no CUDA, no `Session`, no package. Everything here models a
//! decision the server makes in `serve.rs` and cites the line it mirrors, so
//! the model cannot drift silently from the code it constrains. The two
//! policies are:
//!
//!
//! [`Sim`] is the ground truth both are judged against: it tracks which
//! request last wrote each KV page and what each snapshot row really holds,
//! and audits every admission. A policy is sound in a scenario exactly when
//! `Sim` accepts every admission it made; a stale or aliased resume is an
//! admission the audit rejects.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};

mod key;
pub(crate) use key::*;

/// A prompt as the cache sees it: tokens, render, images, page geometry.
#[derive(Debug, Clone)]
pub struct Prompt {
    pub tokens: Vec<u32>,
    pub render: RenderIdentity,
    /// Identified images, in prompt order. Empty when the request has none.
    pub images: Vec<ImageSpan>,
    pub images_unknown: bool,
    /// The package's validated number of tokens per cache page.
    pub page_tokens: u32,
}

/// What a request's ladder actually left in a snapshot row.
///
/// The distinction matters because every snapshot of one request writes the
/// *same* row (`snapshot_slot`, `StageCtx::snapshot_slot`): the last snapshot to
/// execute is the row's state, and `remember_prefix` cannot see which one ran.
/// The split ladder (`default_ladder_split`) writes a snapshot at the
/// page-aligned split and no trailing close, so its planned endpoint is the one
/// a store may advertise. The dense ladder writes a closing snapshot at the
/// prompt's end (and another after the decodes). If a closing snapshot ever
/// executes after a split — an old plan, a regression, or a caller that builds
/// its own ladder — it writes the prompt's end, not prompt + decoded tokens:
/// `staged` advances only in the prefill arm and a snapshot stages
/// `staged.max(0)`. The endpoint is therefore a property of the *execution*,
/// which is why `Endpoint` records what ran instead of what was planned.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
pub enum Endpoint {
    /// A snapshot at a page-aligned split: the only endpoint a cache entry may
    /// advertise. `consumed` is the token count it captured
    /// (`snapshot_consumed`, the `SNAPSHOT` arm, 389).
    Split { consumed: usize },
    /// A snapshot at the prompt's end (`ConsumedTokens` = the last prefill's
    /// end, the prefill and snapshot arms) — sound for the request that wrote it,
    /// unsound to advertise at any other length. This is what an image
    /// request and the dense ladder leave.
    Closing { consumed: usize },
    /// The request never snapshotted (broke before the snapshot launch, or a
    /// ladder with none). The row still holds whatever wrote it last.
    Unwritten,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
pub enum RowAliasing {
    /// Writing row R invalidates only entries naming R.
    PerSlot,
    /// Any snapshot write invalidates every entry (measured today).
    NewestSnapshotOnly,
}

/// Capabilities the runtime has actually demonstrated. Defaults are all
/// false: the sound table refuses what has not been measured, which is the
/// whole difference between this model and optimism.
#[derive(Debug, Clone, Copy, Default)]
pub struct Capabilities {
    pub batch_restore_rebinds_pages: bool,
    /// The package carries a partial tail page (`partial_prefix_state`, b12x
    /// upstream candidate 0004), so a checkpoint may end inside a page
    /// (`hit_is_whole(.., partial = true)`, ember-core/src/stage.rs:559-562).
    /// With it the store advertises the endpoint the split snapshot captured
    /// instead of the page-rounded span, and admission accepts it.
    pub partial_pages: bool,
}

/// Which serving path admitted the request.
///
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
pub enum Path {
    Single,
    Batch { lane: usize },
}

impl Path {
    /// The live state row this path's request owns.
    pub fn state_slot(self) -> i64 {
        match self {
            Path::Single => 1,
            Path::Batch { lane } => 1 + lane as i64,
        }
    }
}

/// Which continuation mode produced an entry's state row.
///
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ContinuationMode {
    /// Ordinary execution: the dense ladder wrote the row.
    #[default]
    Ordinary,
    /// Learned speculation: the publisher's absorbing prefill wrote the row.
    Mtp,
}

impl ContinuationMode {
    /// The stable label for the entry's namespace and the metrics.
    pub fn code(self) -> &'static str {
        match self {
            ContinuationMode::Ordinary => "ordinary",
            ContinuationMode::Mtp => "continuation",
        }
    }
}

/// The execution arm whose prefill staged a checkpoint's state row.
///
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StateArm {
    /// The dense ladder wrote the row (ordinary execution).
    Dense,
    /// The speculative publisher ladder wrote the row (catalog block + draft
    /// state).
    Speculative,
}

impl StateArm {
    /// The arm a lane's prefill staged, from its `SpecArm` choice.
    pub fn staged(speculative: bool) -> Self {
        if speculative {
            Self::Speculative
        } else {
            Self::Dense
        }
    }
}

/// Request facts that decide whether its snapshot may become an entry.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Request {
    pub resumed: bool,
    /// The continuation mode this request ran and may read. An entry of the
    /// other mode is not a candidate: its checkpoint holds a different state.
    pub mode: ContinuationMode,
}

/// The two row roles a boot assigns, in the one index space they share.
///
/// * **live** state rows — one per concurrent path: `1` single, `1 + lane`
///   batch (`Live::state_slot = 1 + i`, `Placement::default`'s `state_slot`);
/// * the **snapshot** ring — `2..=slot_hi` as `serve` builds the package's
///   declared ring.
///
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rows {
    /// Live state rows, `[lo, hi]` inclusive.
    pub live: (i64, i64),
    /// Snapshot rows, `[lo, hi]` inclusive.
    pub snapshot: (i64, i64),
}

#[allow(dead_code)]
impl Rows {
    pub fn serve_today(max_batch: usize, snapshots: i64) -> Self {
        Self {
            live: (1, max_batch.max(1) as i64),
            snapshot: (2, snapshots.max(2)),
        }
    }

    /// The numbering the contract requires: the ring starts **above** the live
    /// rows, so no row carries two roles. `max_batch = 1` reproduces today's
    /// `2..=snapshots`; every larger batch trades that many snapshot rows for
    /// live ones.
    ///
    pub fn reserved(max_batch: usize, snapshots: i64) -> Result<Self, RowRoleError> {
        let live_hi = max_batch.max(1) as i64;
        let rows = Self {
            live: (1, live_hi),
            snapshot: (live_hi + 1, snapshots),
        };
        // `snapshots` is the *declared* ring end, so a value at or below the
        // ring start is an inverted range — illegal, not "empty" — and `check`
        // names it rather than pretending no ring was requested.
        rows.check()?;
        if rows.snapshot.1 <= rows.snapshot.0 {
            return Err(RowRoleError::NoRoom {
                live_hi,
                snapshot_hi: rows.snapshot.1,
            });
        }
        Ok(rows)
    }

    /// Whether no row carries both roles.
    pub fn is_disjoint(&self) -> bool {
        self.live.1 < self.snapshot.0 || self.snapshot.1 < self.live.0
    }

    /// Fail closed on a boot whose row roles overlap: nothing downstream can
    /// tell a live write from a snapshot write, so the pool would lose state
    /// the cache still names.
    ///
    /// An inverted range is checked first. In an inclusive row index space
    /// `lo > hi` names no rows, so it cannot be read as "no ring"; treating it
    /// as disjoint let a boot reserve rows it could never address.
    pub fn check(&self) -> Result<(), RowRoleError> {
        if self.live.0 > self.live.1 || self.snapshot.0 > self.snapshot.1 {
            return Err(RowRoleError::Inverted { rows: *self });
        }
        if self.is_disjoint() {
            Ok(())
        } else {
            Err(RowRoleError::Overlap { rows: *self })
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowRoleError {
    /// `lo > hi` in one of the ranges. An inclusive row range has no "empty"
    /// spelling, so this is an illegal boot, not a ring of zero rows.
    Inverted { rows: Rows },
    Overlap { rows: Rows },
    NoRoom { live_hi: i64, snapshot_hi: i64 },
}

impl std::fmt::Display for RowRoleError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RowRoleError::Inverted { rows } => write!(
                f,
                "row range is inverted: live state rows {:?}, snapshot ring {:?}; an inclusive \
                 range with start > end names no rows, so the boot cannot reserve row roles",
                rows.live, rows.snapshot
            ),
            RowRoleError::Overlap { rows } => write!(
                f,
                "live state rows {:?} overlap the snapshot ring {:?}: a lane's state write would \
                 destroy a cached snapshot in the same pool",
                rows.live, rows.snapshot
            ),
            RowRoleError::NoRoom {
                live_hi,
                snapshot_hi,
            } => write!(
                f,
                "live state rows 1..={live_hi} leave no two-row snapshot ring below {snapshot_hi}: \
                 lower --max-batch or declare more snapshot rows"
            ),
        }
    }
}

impl std::error::Error for RowRoleError {}

/// Everything a boot fixes before the first request: the page geometry, the two
/// row ranges, how many lanes may run, and the page window.
///
/// Built from what `serve`/`session` already know at boot — no new parser:
///
///
/// Two rules make it a valid geometry, and both are checked here rather than
/// discovered per request: the live rows and the snapshot ring must be disjoint
///, and the ring must keep at least two rows above the live rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Geometry {
    pub page_tokens: u32,
    /// Where the snapshot ring starts and ends; `live` is `1..=max_batch`.
    pub rows: Rows,
    pub max_batch: usize,
    /// The default page slice one request owns (`Serving::pages_per_request`).
    /// Admission may place a larger demand-based window in the whole backing;
    /// this value is the static hint, not a per-request ceiling.
    pub pages_per_request: i64,
    /// Pages this boot mapped, `None` when it mapped no plane of its own.
    pub backed_pages: Option<u64>,
}

/// Why a boot cannot form a [`Geometry`]: it has no room for the row roles, or
/// the two page-size declarations disagree.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
pub enum GeometryFault {
    Rows(RowRoleError),
    PageTokens {
        cache: u32,
        serving: u32,
    },
}

impl std::fmt::Display for GeometryFault {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GeometryFault::Rows(e) => write!(f, "{e}"),
            GeometryFault::PageTokens { cache, serving } => write!(
                f,
                "page size disagrees: cache contract says {cache} tokens/page, serving contract \
                 says {serving}; page ids are physical, so the boot cannot pick one silently"
            ),
        }
    }
}

impl std::error::Error for GeometryFault {}

#[allow(dead_code)]
impl Geometry {
    /// Derive the geometry from a boot's declared pool.
    ///
    /// Both page-size declarations are inputs because a boot has both
    /// (`ModelContract.cache.page_tokens` and `ServingContract.page_tokens`),
    /// and they must agree — see [`GeometryFault::PageTokens`].
    ///
    pub fn build(
        cache_page_tokens: u32,
        serving_page_tokens: u32,
        snapshot_rows: i64,
        max_batch: usize,
        pages_per_request: i64,
        backed_pages: Option<u64>,
    ) -> Result<Self, GeometryFault> {
        if cache_page_tokens != serving_page_tokens {
            return Err(GeometryFault::PageTokens {
                cache: cache_page_tokens,
                serving: serving_page_tokens,
            });
        }
        Self::new(
            cache_page_tokens,
            snapshot_rows,
            max_batch,
            pages_per_request,
            backed_pages,
        )
        .map_err(GeometryFault::Rows)
    }

    /// Derive the geometry when the page size is already decided (one source,
    /// or the sources agree).
    pub fn new(
        page_tokens: u32,
        snapshot_rows: i64,
        max_batch: usize,
        pages_per_request: i64,
        backed_pages: Option<u64>,
    ) -> Result<Self, RowRoleError> {
        let max_batch = max_batch.max(1);
        let rows = Rows::reserved(max_batch, snapshot_rows)?;
        Ok(Self {
            page_tokens: page_tokens.max(1),
            rows,
            max_batch,
            pages_per_request: pages_per_request.max(1),
            backed_pages,
        })
    }

    pub fn span(&self, prompt_len: usize) -> usize {
        prompt_len.saturating_sub(1) / self.page_tokens.max(1) as usize
            * self.page_tokens.max(1) as usize
    }

    pub fn window_pages(&self, prompt_len: usize, budget: u32) -> u64 {
        (prompt_len as u64)
            .saturating_add(budget as u64)
            .div_ceil(self.page_tokens.max(1) as u64)
    }
}

/// Why a request was not resumed. Every refusal is a full prefill that still
/// advances the generation and the snapshot ring (the single-request admission site); a
/// refusal is therefore never a correctness problem, only a lost hit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Refusal {
    /// Identity mismatch over the cached span: tokens, render, or an image
    /// the span touches. Also the cold-cache answer.
    Identity,
    Mode,
    Arm,
    ContextLimit,
    StaleRow { slot: i64 },
    /// The KV pages under the prefix were rewritten after the snapshot (a
    /// batch lane, or a later request at page base 0).
    AliasedPages,
    BatchRestoreUnsupported,
    /// The lane is outside the live-row range this boot reserved.
    NoSuchLane { lane: usize, max_batch: usize },
    /// The request carries images whose spans/digests the caller could not
    /// supply (`Prompt::images_unknown`): the token ids alone cannot tell two
    /// pictures apart (`ember-core::chat::insert_image`), so no hit is safe.
    ImageIdentity,
}

impl Refusal {
    pub fn code(self) -> &'static str {
        match self {
            Refusal::Identity => "identity",
            Refusal::Mode => "mode",
            Refusal::Arm => "arm",
            Refusal::ContextLimit => "context_limit",
            Refusal::StaleRow { .. } => "stale_row",
            Refusal::AliasedPages => "aliased_pages",
            Refusal::BatchRestoreUnsupported => "batch_restore",
            Refusal::NoSuchLane { .. } => "no_such_lane",
            Refusal::ImageIdentity => "image_identity",
        }
    }
}

/// A granted resume (`contract_stage::Resume`, `Resume`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Hit {
    /// Tokens the cached state holds; the prefill starts after them.
    pub prefix_len: usize,
    /// The snapshot row the restore reads.
    pub prefix_slot: i64,
    /// Insertion sequence of the source entry. `restore` requires it, so a row
    /// reused by a different prefix of the same length cannot masquerade as
    /// this hit.
    pub prefix_seq: u64,
    /// The snapshot row this request's own snapshots write — the split one the
    /// cache keeps, not the closing one a dense ladder appends.
    pub snapshot_slot: i64,
    /// The live state row this request owns (`Resume`'s `LiveStateRow`): the
    /// restore's destination and every snapshot's source (the three state-row atoms).
    pub state_slot: i64,
    /// The request-row generation this request claims.
    pub generation: i64,
    pub page_tokens: u32,
}

/// Pages a span of `consumed` tokens covers at `page_tokens` per page.
fn prefix_pages(consumed: usize, page_tokens: u32) -> u64 {
    (consumed as u64).div_ceil(page_tokens.max(1) as u64)
}

/// One cached prefix: its identity, the row its snapshot lives in, the
/// generation that request ran at, and the sim time the snapshot was taken
/// (the page audit's reference point).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Entry {
    pub identity: PrefixIdentity,
    /// The continuation mode that wrote this checkpoint (`ContinuationMode`).
    pub mode: ContinuationMode,
    /// The arm whose prefill staged the row (`StateArm`): a continuation-mode
    /// request restores only a row the speculative arm wrote.
    pub arm: StateArm,
    /// The snapshot row (`Resume.snapshot_slot`).
    pub slot: i64,
    /// The request-row generation the snapshot was written under.
    pub generation: i64,
    /// What the last snapshot into `slot` captured.
    pub endpoint: Endpoint,
    /// Sim tick of the snapshot: any page write after this tick aliases.
    pub tick: u64,
    /// Last admission hit (0 = never); victim order is `(last_used, seq)`.
    pub last_used: u64,
    /// Monotonic insertion sequence: the deterministic tie-break.
    pub seq: u64,
}

impl Entry {
    /// Whole KV pages this checkpoint occupies: the page count of the span it
    /// advertises at its own boot's page width. This is the capacity unit.
    pub fn pages(&self) -> u64 {
        prefix_pages(self.identity.tokens.len(), self.identity.page_tokens)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StoreOutcome {
    /// The row audited true and the entry is in the table.
    Stored,
    Resumed,
    NotSplit,
    NotAWholeSpan,
    /// The span is zero: a hit that consumes the whole prompt has no suffix.
    EmptySpan,
    RowMismatch,
    UnidentifiedImage,
    /// Capacity admission refused the store: one entry alone is larger than the
    /// cache (`EntryTooLarge`), or pinned entries left no victim to make room
    /// (`PinDuringEviction`). The snapshot itself executed; only the entry is
    /// absent.
    Rejected(CacheError),
}

impl StoreOutcome {
    /// Stable low-cardinality label for
    /// `ember_session_store_suppressed_total{reason=...}`. `Stored` is not a
    /// suppression and the caller must not emit it; every other outcome names
    /// why the store was suppressed.
    pub fn code(self) -> &'static str {
        match self {
            StoreOutcome::Stored => "stored",
            StoreOutcome::Resumed => "resumed",
            StoreOutcome::NotSplit => "not_split",
            StoreOutcome::NotAWholeSpan => "not_whole_span",
            StoreOutcome::EmptySpan => "empty_span",
            StoreOutcome::RowMismatch => "row_mismatch",
            StoreOutcome::UnidentifiedImage => "unidentified_image",
            StoreOutcome::Rejected(error) => error.code(),
        }
    }
}

/// Capacity in the pool's own units: **whole KV pages** across resident entries.
/// An entry costs the whole pages of the span it advertises ([`Entry::pages`]);
/// there is no separate entry cap because an entry always costs at least one
/// page. `page_bytes` is the boot's page width, for byte reporting only.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Capacity {
    pub pages: u64,
    pub page_bytes: u64,
}

#[allow(dead_code)]
impl Capacity {
    pub const fn new(pages: u64, page_bytes: u64) -> Self {
        Self { pages, page_bytes }
    }

    pub const fn bytes(self) -> u64 {
        self.pages.saturating_mul(self.page_bytes)
    }
}

/// Why an entry left by policy. Invalidation (snapshot write, reused snapshot
/// row, `forget`) is an ownership rule, not an eviction, and is not counted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvictionReason {
    Capacity,
    Explicit,
}

#[allow(dead_code)]
impl EvictionReason {
    pub fn code(self) -> &'static str {
        match self {
            EvictionReason::Capacity => "capacity",
            EvictionReason::Explicit => "explicit",
        }
    }
}

/// One entry removed by policy, with the facts needed to account for it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Eviction {
    pub slot: i64,
    pub reason: EvictionReason,
    pub pages: u64,
    pub bytes: u64,
}

/// The typed cache refusals; a refusal means the caller runs a fresh prefill.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheError {
    /// The named prefix is no longer resident (explicit or capacity eviction).
    EvictedPrefix { slot: i64 },
    /// An eviction needed this row but a pin held it. Release the pin and retry.
    PinDuringEviction { slot: i64 },
    /// One entry alone costs more than the whole capacity; no victim can fit it.
    EntryTooLarge { pages: u64, capacity_pages: u64 },
    /// The request's page lease is shorter than the stored prefix it would hand
    /// to the cache. A pooled store moves ids, never copies bytes, so a short
    /// lease cannot be made whole and the store is refused.
    LeaseTooShort { wanted: usize, got: usize },
    /// The page ids are not the lease's leading ids: the entry would name pages
    /// it does not own, so a later restore or eviction cannot preserve them.
    LeaseMismatch { pages: usize },
    /// A chain parent cannot carry this store: missing, poisoned, not a prefix, or unaddressable.
    ChainLink,
}

#[allow(dead_code)]
impl CacheError {
    /// Stable label for `prefix_store_suppressed{reason}` / restore refusals.
    pub fn code(self) -> &'static str {
        match self {
            CacheError::EvictedPrefix { .. } => "evicted_prefix",
            CacheError::PinDuringEviction { .. } => "pin_during_eviction",
            CacheError::EntryTooLarge { .. } => "entry_too_large",
            CacheError::LeaseTooShort { .. } => "lease_too_short",
            CacheError::LeaseMismatch { .. } => "lease_mismatch",
            CacheError::ChainLink => "chain_link",
        }
    }
}

/// The cache's counters. `pages`/`bytes` are re-derived from the resident
/// entries, so the accounting identity is a measurement, not a second gauge.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheMetrics {
    pub entries: u64,
    pub pages: u64,
    pub bytes: u64,
    /// `None` when the table is unbounded (the snapshot ring is its only bound).
    pub capacity_pages: Option<u64>,
    pub capacity_bytes: Option<u64>,
    pub hits: u64,
    pub misses: u64,
    pub evictions_capacity: u64,
    pub evictions_explicit: u64,
    /// Times victim selection passed over a pinned entry.
    pub pinned_avoided: u64,
}

#[allow(dead_code)]
impl CacheMetrics {
    pub fn evictions(self) -> u64 {
        self.evictions_capacity + self.evictions_explicit
    }
}

/// The proposed cache: identity-keyed, endpoint-verified, ownership-audited.
///
///
///
#[derive(Debug, Clone, Copy)]
struct SlotMeta {
    pages: u64,
    last_used: u64,
    seq: u64,
    token_len: usize,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct SoundTable {
    entries: VecDeque<Entry>,
    /// Per-slot metadata for O(1) pin/restore/evict/touch lookups.
    slot_meta: HashMap<i64, SlotMeta>,
    /// Unpinned resident entries ordered by `(last_used, seq, slot)` for O(log E)
    /// deterministic LRU victim selection.
    unpinned_lru: BTreeSet<(u64, u64, i64)>,
    /// Ring of snapshot rows the package declares: `[lo, hi]` inclusive.
    slot_lo: i64,
    slot_hi: i64,
    /// Highest live state row (1 single path, `max_batch` when batching).
    live_hi: i64,
    max_batch: usize,
    next_slot: i64,
    generation: i64,
    row_aliasing: RowAliasing,
    /// Page capacity; `None` = unbounded (the ring remains the only limit).
    capacity: Option<Capacity>,
    /// Restore pins by snapshot row. Never a capacity victim; explicit evict
    /// refuses.
    pinned: BTreeMap<i64, u32>,
    /// Resident pages held by currently pinned entries (O(1) reserve precheck).
    pinned_pages: u64,
    /// Victim selected by [`SoundTable::select_victim`] and not yet committed.
    /// Pinning it is the `PinDuringEviction` refusal.
    pending_victim: Option<i64>,
    /// Monotonic use clock, bumped on insert and on every admission hit.
    usage: u64,
    /// Monotonic insertion sequence, the deterministic tie-break.
    next_seq: u64,
    /// Resident pages maintained incrementally; `metrics` debug-asserts it
    /// agrees with the sum of resident entries.
    pages_used: u64,
    hits: u64,
    misses: u64,
    evictions_capacity: u64,
    evictions_explicit: u64,
    pinned_avoided: u64,
}

impl Hit {
    /// The exact staging struct `serve` passes into `contract_stage::ladder`
    /// (`Resume`, `Resume`). The live state row is not part of
    /// `Resume`: it is the lane's placement (`Placement::state_slot`), which
    /// must be `state_slot` here.
    pub fn resume(self) -> crate::contract_stage::Resume {
        crate::contract_stage::Resume {
            prefix_len: self.prefix_len,
            prefix_slot: self.prefix_slot,
            snapshot_slot: self.snapshot_slot,
            generation: self.generation,
            // The pure cache model tracks rows, not physical KV pages; the serving
            // integration adds its page lease before calling the ladder.
            page_base: 0,
        }
    }
}

#[allow(dead_code)]
impl SoundTable {
    /// A single-path table over a package's snapshot rows `[lo, hi]`, as
    /// `serve` builds it from the package's declared ring.
    pub fn new(slot_lo: i64, slot_hi: i64, row_aliasing: RowAliasing) -> Self {
        debug_assert!(slot_lo > 1, "live row 1 must sit below the ring");
        debug_assert!(slot_hi - slot_lo >= 1, "the ring needs two rows");
        Self {
            entries: VecDeque::new(),
            slot_meta: HashMap::new(),
            unpinned_lru: BTreeSet::new(),
            slot_lo,
            slot_hi,
            live_hi: 1,
            max_batch: 1,
            next_slot: slot_lo,
            generation: 0,
            row_aliasing,
            capacity: None,
            pinned: BTreeMap::new(),
            pinned_pages: 0,
            pending_victim: None,
            usage: 0,
            next_seq: 0,
            pages_used: 0,
            hits: 0,
            misses: 0,
            evictions_capacity: 0,
            evictions_explicit: 0,
            pinned_avoided: 0,
        }
    }

    pub fn with_capacity(mut self, capacity: Capacity) -> Self {
        self.capacity = Some(capacity);
        self
    }

    /// Counters; `pages`/`bytes` are maintained incrementally in O(1) and
    /// debug-asserted against the resident entries, so a missed charge is a
    /// test failure.
    pub fn metrics(&self) -> CacheMetrics {
        let pages = self.pages_used;
        debug_assert_eq!(
            pages,
            self.entries.iter().map(Entry::pages).sum::<u64>(),
            "capacity accounting drifted"
        );
        let page_bytes = self.capacity.map_or(0, |c| c.page_bytes);
        CacheMetrics {
            entries: self.entries.len() as u64,
            pages,
            bytes: pages.saturating_mul(page_bytes),
            capacity_pages: self.capacity.map(|c| c.pages),
            capacity_bytes: self.capacity.map(Capacity::bytes),
            hits: self.hits,
            misses: self.misses,
            evictions_capacity: self.evictions_capacity,
            evictions_explicit: self.evictions_explicit,
            pinned_avoided: self.pinned_avoided,
        }
    }

    /// Pin a resident entry for its restore. Pinning the row already selected
    /// as victim is refused: pin before eviction starts, not during it.
    pub fn pin(&mut self, slot: i64) -> Result<(), CacheError> {
        if self.pending_victim == Some(slot) {
            return Err(CacheError::PinDuringEviction { slot });
        }
        let Some(&meta) = self.slot_meta.get(&slot) else {
            return Err(CacheError::EvictedPrefix { slot });
        };
        let count = self.pinned.entry(slot).or_insert(0);
        if *count == 0 {
            self.unpinned_lru.remove(&(meta.last_used, meta.seq, slot));
            self.pinned_pages += meta.pages;
        }
        *count += 1;
        Ok(())
    }

    /// Release one pin, idempotently: the release path must not fail after an
    /// error.
    pub fn unpin(&mut self, slot: i64) {
        if let Some(count) = self.pinned.get_mut(&slot) {
            *count = count.saturating_sub(1);
            if *count == 0 {
                self.pinned.remove(&slot);
                if let Some(&meta) = self.slot_meta.get(&slot) {
                    self.pinned_pages -= meta.pages;
                    self.unpinned_lru.insert((meta.last_used, meta.seq, slot));
                }
            }
        }
    }

    pub fn restore(&self, hit: &Hit) -> Result<(), CacheError> {
        let resident = self
            .slot_meta
            .get(&hit.prefix_slot)
            .is_some_and(|meta| meta.seq == hit.prefix_seq && meta.token_len == hit.prefix_len);
        if resident {
            Ok(())
        } else {
            Err(CacheError::EvictedPrefix {
                slot: hit.prefix_slot,
            })
        }
    }

    /// Phase one: select and mark the victim without removing it. The marked
    /// row cannot be pinned. Deterministic order: smallest `(last_used, seq)`
    /// among unpinned entries; skipped pins count in `pinned_avoided`.
    pub fn select_victim(&mut self) -> Option<i64> {
        if let Some(pending) = self.pending_victim {
            return Some(pending);
        }
        self.pinned_avoided += self.pinned.len() as u64;
        self.pending_victim = self.unpinned_lru.first().map(|&(_, _, slot)| slot);
        self.pending_victim
    }

    /// Phase two: remove the selected victim and count it under `reason`.
    pub fn commit_eviction(&mut self, reason: EvictionReason) -> Option<Eviction> {
        let slot = self.pending_victim.take()?;
        let entry = self.take_entry(slot)?;
        match reason {
            EvictionReason::Capacity => self.evictions_capacity += 1,
            EvictionReason::Explicit => self.evictions_explicit += 1,
        }
        Some(Eviction {
            slot,
            reason,
            pages: entry.pages(),
            bytes: entry
                .pages()
                .saturating_mul(self.capacity.map_or(0, |c| c.page_bytes)),
        })
    }

    /// Evict one resident, unpinned entry. A pinned entry or an unknown slot is
    /// refused.
    pub fn evict(&mut self, slot: i64) -> Result<Eviction, CacheError> {
        if !self.slot_meta.contains_key(&slot) {
            return Err(CacheError::EvictedPrefix { slot });
        }
        if self.pinned.contains_key(&slot) {
            return Err(CacheError::PinDuringEviction { slot });
        }
        let entry = self.take_entry(slot).expect("resident");
        self.evictions_explicit += 1;
        Ok(Eviction {
            slot,
            reason: EvictionReason::Explicit,
            pages: entry.pages(),
            bytes: entry
                .pages()
                .saturating_mul(self.capacity.map_or(0, |c| c.page_bytes)),
        })
    }

    /// Remove one entry and its accounting; every removal path goes through
    /// here so the page gauge cannot disagree with the entries.
    fn take_entry(&mut self, slot: i64) -> Option<Entry> {
        let meta = self.slot_meta.remove(&slot)?;
        let pos = self
            .entries
            .iter()
            .position(|e| e.slot == slot)
            .expect("slot_meta matches entries");
        let entry = self.entries.remove(pos)?;
        self.pages_used -= meta.pages;
        if self.pinned.remove(&slot).is_some() {
            self.pinned_pages -= meta.pages;
        } else {
            self.unpinned_lru.remove(&(meta.last_used, meta.seq, slot));
        }
        if self.pending_victim == Some(slot) {
            self.pending_victim = None;
        }
        debug_assert_eq!(
            self.pages_used,
            self.entries.iter().map(Entry::pages).sum::<u64>(),
            "capacity accounting drifted"
        );
        Some(entry)
    }

    /// Evict unpinned LRU entries until `pages` more fit. An oversized single
    /// entry is `EntryTooLarge`; only-pinned candidates are `PinDuringEviction`.
    fn reserve(&mut self, pages: u64) -> Result<(), CacheError> {
        let Some(capacity) = self.capacity else {
            return Ok(());
        };
        if pages > capacity.pages {
            return Err(CacheError::EntryTooLarge {
                pages,
                capacity_pages: capacity.pages,
            });
        }
        // Refuse before evicting: if even every unpinned page removed leaves no
        // room, removing them first would thrash the cache for a store that must
        // fail anyway.
        if self.pinned_pages.saturating_add(pages) > capacity.pages {
            let slot = self.pinned.keys().next().copied().unwrap_or(-1);
            return Err(CacheError::PinDuringEviction { slot });
        }
        while self.pages_used.saturating_add(pages) > capacity.pages {
            if self.select_victim().is_none() {
                let slot = self.pinned.keys().next().copied().unwrap_or(-1);
                return Err(CacheError::PinDuringEviction { slot });
            }
            self.commit_eviction(EvictionReason::Capacity);
        }
        Ok(())
    }

    fn touch(&mut self, slot: i64) {
        self.usage += 1;
        if let Some(meta) = self.slot_meta.get_mut(&slot) {
            let old_last = meta.last_used;
            meta.last_used = self.usage;
            if !self.pinned.contains_key(&slot) {
                self.unpinned_lru.remove(&(old_last, meta.seq, slot));
                self.unpinned_lru.insert((meta.last_used, meta.seq, slot));
            }
        }
    }

    /// A table for `max_batch` concurrent paths whose row roles must not
    /// overlap. Returns [`RowRoleError`] for the numbering `serve` uses
    /// today as soon as `max_batch >= 2`, for an inverted ring, and for a ring
    /// with fewer than two rows; `Rows::reserved` is the fixed numbering and is
    /// fallible for the same reasons.
    pub fn with_batch(
        max_batch: usize,
        slot_lo: i64,
        slot_hi: i64,
        row_aliasing: RowAliasing,
    ) -> Result<Self, RowRoleError> {
        let rows = Rows {
            live: (1, max_batch.max(1) as i64),
            snapshot: (slot_lo, slot_hi),
        };
        rows.check()?;
        if slot_hi <= slot_lo {
            return Err(RowRoleError::NoRoom {
                live_hi: rows.live.1,
                snapshot_hi: slot_hi,
            });
        }
        let mut table = Self::new(slot_lo, slot_hi, row_aliasing);
        table.max_batch = max_batch.max(1);
        table.live_hi = max_batch.max(1) as i64;
        Ok(table)
    }

    pub fn from_geometry(
        geometry: &Geometry,
        row_aliasing: RowAliasing,
    ) -> Result<Self, RowRoleError> {
        // `Geometry`'s fields are public, so validate the roles the geometry
        // actually declares instead of trusting a rebuilt `(1, max_batch)` pair.
        // A hand-built live range overlapping the ring must not become a table:
        // `with_batch` would only see the derived live rows and accept it.
        geometry.rows.check()?;
        Self::with_batch(
            geometry.max_batch,
            geometry.rows.snapshot.0,
            geometry.rows.snapshot.1,
            row_aliasing,
        )
    }

    /// The row roles this table assumes.
    pub fn rows(&self) -> Rows {
        Rows {
            live: (1, self.live_hi),
            snapshot: (self.slot_lo, self.slot_hi),
        }
    }

    /// The generation the next request claims (`Serving::next_generation`):
    /// monotonic from 1, because the maintenance kernel publishes a
    /// completion record only when the command's epoch matches the row's.
    pub fn next_generation(&mut self) -> i64 {
        self.generation += 1;
        self.generation
    }

    /// The row the next closing snapshot writes. Reuse eagerly evicts the
    /// entry that owns the row (`Serving::alloc_slot`): that row is about to be
    /// overwritten by this request's own snapshot.
    pub fn alloc_slot(&mut self) -> i64 {
        let slot = self.next_slot;
        self.take_entry(slot);
        self.advance();
        slot
    }

    fn advance(&mut self) {
        self.next_slot = if self.next_slot >= self.slot_hi {
            self.slot_lo
        } else {
            self.next_slot + 1
        };
    }

    fn ring_len(&self) -> i64 {
        self.slot_hi - self.slot_lo + 1
    }

    ///
    /// Not a correctness rule — the restore's destination is the live state row
    /// (`LiveStateRow`, `LiveStateRow`) and its source is `prefix_slot`
    /// (660), so a snapshot into `prefix_slot` writes a *destination* that no
    /// command read, and the restore has already run by then. It is worth doing
    /// because `alloc_slot` evicts the entry that owns the row it returns
    /// (`take_entry`): spending the restored row drops the entry the hit
    /// just used, so a two-row ring thrills on every other request instead of
    /// every request. See `a_two_row_ring_keeps_the_entry_it_restored`.
    fn alloc_slot_avoiding(&mut self, avoid: i64) -> i64 {
        debug_assert!(
            self.ring_len() > 1,
            "the serve ring is 2..=slot_hi, at least two rows"
        );
        if self.next_slot == avoid {
            self.advance();
        }
        self.alloc_slot()
    }

    /// Admit one request of the given path: the longest cached identity this
    /// prompt continues, verified against the pool's ground truth, or a
    /// refusal. `sim` carries the pages this boot mapped and the pool ledger.
    ///
    /// A granted hit pins nothing by itself: the caller pins the source before
    /// the restore ([`SoundTable::pin`]) and verifies it with
    /// [`SoundTable::restore`]. Counting happens here, so every refusal —
    /// including the cold-cache `Identity` — is one miss.
    pub fn admit(
        &mut self,
        prompt: &Prompt,
        budget: u32,
        path: Path,
        req: Request,
        caps: &Capabilities,
        pool: &dyn Pool,
    ) -> Result<Hit, Refusal> {
        let outcome = self.admit_inner(prompt, budget, path, req, caps, pool);
        match outcome {
            Ok(_) => self.hits += 1,
            Err(_) => self.misses += 1,
        }
        outcome
    }

    fn admit_inner(
        &mut self,
        prompt: &Prompt,
        budget: u32,
        path: Path,
        req: Request,
        caps: &Capabilities,
        pool: &dyn Pool,
    ) -> Result<Hit, Refusal> {
        if prompt.images_unknown {
            return Err(Refusal::ImageIdentity);
        }
        let state_slot = match path {
            Path::Single => 1,
            Path::Batch { lane } => {
                if lane >= self.max_batch {
                    return Err(Refusal::NoSuchLane {
                        lane,
                        max_batch: self.max_batch,
                    });
                }
                if !caps.batch_restore_rebinds_pages {
                    return Err(Refusal::BatchRestoreUnsupported);
                }
                1 + lane as i64
            }
        };
        //
        // It cannot fire on a client request: `lane < self.max_batch` was
        // refused just above, so `state_slot = 1 + lane <= self.max_batch`;
        // `max_batch` was stored as `max(self.live_hi, 1)` by `with_batch`, and
        // that constructor's `rows.check()` refuses a snapshot ring whose
        // `slot_lo` is at or below the live rows, i.e. it proves
        // `self.live_hi < self.slot_lo`. Inversion and a one-row ring are
        // refused there too, so both sides of this assertion are boot
        // invariants independent of request data.
        assert!(
            state_slot <= self.live_hi && state_slot < self.slot_lo,
            "live row {state_slot} overlaps the snapshot ring {}..={}",
            self.slot_lo,
            self.slot_hi
        );
        let mut best: Option<(usize, &Entry)> = None;
        let mut other_mode = false;
        let mut other_arm = false;
        for entry in &self.entries {
            let len = entry.identity.tokens.len();
            if len == 0 || prompt.tokens.len() <= len {
                continue;
            }
            // Once a candidate hit exists, neither shorter/equal entries nor
            // wrong-mode/wrong-arm entries can win or influence the refusal.
            if best.is_some_and(|(longest, _)| len <= longest) {
                continue;
            }
            let wrong_mode = entry.mode != req.mode;
            if wrong_mode && (best.is_some() || other_mode) {
                continue;
            }
            let wrong_arm = !wrong_mode
                && req.mode == ContinuationMode::Mtp
                && entry.arm != StateArm::Speculative;
            if wrong_arm && (best.is_some() || other_mode || other_arm) {
                continue;
            }
            let per = entry.identity.page_tokens.max(1);
            if !ember_core::stage::hit_is_whole(
                len as u64,
                prompt.tokens.len(),
                per as u64,
                caps.partial_pages,
            ) {
                continue;
            }
            if !entry.identity.continues(prompt) {
                continue;
            }
            if wrong_mode {
                other_mode = true;
                continue;
            }
            if wrong_arm {
                other_arm = true;
                continue;
            }
            best = Some((len, entry));
        }
        let Some((_len, entry)) = best else {
            return Err(if other_mode {
                Refusal::Mode
            } else if other_arm {
                Refusal::Arm
            } else {
                Refusal::Identity
            });
        };
        // Copy the entry's facts out before the ring and generation are
        // advanced (both take &mut self while `entry` borrows the deque).
        let prefix_len = entry.identity.tokens.len();
        let prefix_slot = entry.slot;
        let prefix_seq = entry.seq;
        let page_tokens = entry.identity.page_tokens;
        audit_row(pool, prefix_slot, prefix_len, entry.generation)?;
        audit_pages(pool, prefix_len, page_tokens, entry.tick)?;
        crate::contract_stage::check_page_window(
            page_tokens,
            prompt.tokens.len(),
            budget,
            0,
            pool.backed_pages(),
        )
        .map_err(|_| Refusal::ContextLimit)?;
        self.touch(prefix_slot);
        let snapshot_slot = self.alloc_slot_avoiding(prefix_slot);
        debug_assert!(
            snapshot_slot >= self.slot_lo,
            "the ring must start above the live rows"
        );
        debug_assert_ne!(snapshot_slot, state_slot);
        Ok(Hit {
            prefix_len,
            prefix_slot,
            prefix_seq,
            snapshot_slot,
            state_slot,
            generation: self.next_generation(),
            page_tokens,
        })
    }

    ///
    #[allow(clippy::too_many_arguments)]
    pub fn record(
        &mut self,
        prompt: &Prompt,
        slot: i64,
        generation: i64,
        endpoint: Endpoint,
        req: Request,
        arm: StateArm,
        caps: &Capabilities,
        pool: &dyn Pool,
    ) -> StoreOutcome {
        let tick = pool.clock();
        // Only a speculation-capable boot stages the speculative arm, and its
        // entries are keyed under the continuation namespace: an ordinary-mode
        // entry cannot name a speculative-staged row.
        debug_assert!(
            req.mode == ContinuationMode::Mtp || arm == StateArm::Dense,
            "an ordinary-mode checkpoint was staged by the speculative arm"
        );
        if !matches!(endpoint, Endpoint::Unwritten) {
            self.note_snapshot_write(slot);
        }
        if req.resumed {
            return StoreOutcome::Resumed;
        }
        if prompt.images_unknown {
            return StoreOutcome::UnidentifiedImage;
        }
        let per = prompt.page_tokens.max(1) as usize;
        let rounded = prompt.tokens.len().saturating_sub(1) / per * per;
        let Endpoint::Split { consumed } = endpoint else {
            return StoreOutcome::NotSplit;
        };
        let advertised = if caps.partial_pages {
            if consumed == 0 || consumed >= prompt.tokens.len() {
                return StoreOutcome::EmptySpan;
            }
            consumed
        } else if consumed == rounded && rounded > 0 {
            rounded
        } else {
            return StoreOutcome::NotAWholeSpan;
        };
        if audit_row(pool, slot, advertised, generation).is_err() {
            return StoreOutcome::RowMismatch;
        }
        // Capacity admission runs only for an entry that would otherwise be
        // stored, after the snapshot's invalidation (the row is already written).
        let pages = prefix_pages(advertised, prompt.page_tokens);
        if let Err(error) = self.reserve(pages) {
            return StoreOutcome::Rejected(error);
        }
        self.usage += 1;
        self.next_seq += 1;
        self.pages_used += pages;
        debug_assert_eq!(
            self.pages_used,
            self.entries.iter().map(Entry::pages).sum::<u64>() + pages,
            "capacity accounting drifted"
        );
        self.entries.push_front(Entry {
            identity: PrefixIdentity {
                tokens: prompt.tokens[..advertised].to_vec(),
                render: prompt.render,
                images: prompt.images.clone(),
                page_tokens: prompt.page_tokens,
            },
            mode: req.mode,
            arm,
            slot,
            generation,
            endpoint,
            tick,
            last_used: self.usage,
            seq: self.next_seq,
        });
        let prev = self.slot_meta.insert(
            slot,
            SlotMeta {
                pages,
                last_used: self.usage,
                seq: self.next_seq,
                token_len: advertised,
            },
        );
        debug_assert!(prev.is_none(), "slot already invalidated before record");
        self.unpinned_lru.insert((self.usage, self.next_seq, slot));
        StoreOutcome::Stored
    }

    /// Forget whatever lives in `slot`: the runtime reports the row is no
    /// longer a checkpoint (an explicit cache eviction, or a row handed back to
    /// the pool). Unlike [`SoundTable::note_snapshot_write`] this is targeted, so
    /// it does not depend on the pool's aliasing rule.
    ///
    #[allow(dead_code)]
    pub fn forget(&mut self, slot: i64) {
        self.take_entry(slot);
    }

    pub fn note_snapshot_write(&mut self, slot: i64) {
        match self.row_aliasing {
            RowAliasing::PerSlot => {
                self.take_entry(slot);
            }
            RowAliasing::NewestSnapshotOnly => {
                self.entries.clear();
                self.slot_meta.clear();
                self.pinned.clear();
                self.unpinned_lru.clear();
                self.pending_victim = None;
                self.pages_used = 0;
                self.pinned_pages = 0;
                debug_assert_eq!(
                    self.pages_used,
                    self.entries.iter().map(Entry::pages).sum::<u64>()
                );
            }
        }
    }

    /// Entries visible, newest first (for tests and the startup line).
    pub fn entries(&self) -> &VecDeque<Entry> {
        &self.entries
    }
}

// ---------------------------------------------------------------------------
// Ground truth: what the pool really holds.
// ---------------------------------------------------------------------------

/// One snapshot row's actual contents, as the runtime wrote them.
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RowState {
    consumed: i64,
    generation: i64,
}

/// What the cache asks the pool, and nothing else.
///
///
/// The model only ever reads, so a boot can hand it an immutable view of the
/// ledger it maintains. Ticks are the pool's own clock: monotonic, opaque, and
/// the only ordering the page audit needs.
pub trait Pool {
    fn page_tokens(&self) -> u32;
    fn backed_pages(&self) -> Option<u64>;
    /// What snapshot `row` holds: `(consumed, generation)`, if anything.
    fn snapshot_row(&self, row: i64) -> Option<(i64, i64)>;
    /// Tick of the last write to `page`, if it was ever written.
    fn page_last_write(&self, page: u64) -> Option<u64>;
    /// The pool's clock, i.e. the tick a snapshot taken now would carry.
    fn clock(&self) -> u64;
}

pub fn audit_row(
    pool: &dyn Pool,
    slot: i64,
    consumed: usize,
    generation: i64,
) -> Result<(), Refusal> {
    match pool.snapshot_row(slot) {
        Some((at, epoch)) if at == consumed as i64 && epoch == generation => Ok(()),
        _ => Err(Refusal::StaleRow { slot }),
    }
}

///
/// The entry's page geometry is also checked against the pool's: a package
/// whose page size changed (a different pack, or a re-cut) makes every stored
/// page id name a different span, and page ids are physical.
pub fn audit_pages(
    pool: &dyn Pool,
    consumed: usize,
    page_tokens: u32,
    tick: u64,
) -> Result<(), Refusal> {
    if page_tokens != pool.page_tokens() {
        return Err(Refusal::AliasedPages);
    }
    for p in 0..prefix_pages(consumed, page_tokens) {
        match pool.page_last_write(p) {
            Some(at) if at <= tick => {}
            _ => return Err(Refusal::AliasedPages),
        }
    }
    Ok(())
}

/// The pool ledger **production** keeps, beside the pool it describes.
///
///
/// This is deliberately a *record*, not a source of truth: it cannot tell the
/// cache anything the runtime did not stage, which is why the audit at admission
/// is what makes reuse safe rather than the bookkeeping alone.
///
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct Ledger {
    page_tokens: u32,
    backed: Option<u64>,
    /// Last-write tick per page id. Absent = never written.
    pages: BTreeMap<u64, u64>,
    rows: BTreeMap<i64, (i64, i64)>,
    tick: u64,
}

#[allow(dead_code)]
impl Ledger {
    pub fn new(page_tokens: u32, backed_pages: Option<u64>) -> Self {
        Self {
            page_tokens: page_tokens.max(1),
            backed: backed_pages,
            pages: BTreeMap::new(),
            rows: BTreeMap::new(),
            tick: 0,
        }
    }

    /// Start a request: every write from here on carries a fresh tick, so two
    /// requests' writes are ordered (`admit` compares an entry's tick).
    pub fn begin_request(&mut self) -> u64 {
        self.tick += 1;
        self.tick
    }

    ///
    /// Pages past the backed count are not recorded: `check_page_window` already
    /// refused such a request, and recording them would claim memory nobody mapped.
    /// With no bound (`None`) every staged page is recorded.
    pub fn wrote_pages(&mut self, first_page: u64, last_page: u64) {
        let last_page = match self.backed {
            Some(backed) => last_page.min(backed.saturating_sub(1)),
            None => last_page,
        };
        if first_page > last_page {
            return;
        }
        let tick = self.tick;
        for page in first_page..=last_page {
            self.pages.insert(page, tick);
        }
    }

    /// A snapshot wrote `row` at `consumed` tokens under `generation`, now.
    pub fn snapshot(&mut self, row: i64, consumed: i64, generation: i64) {
        self.rows.insert(row, (consumed, generation));
    }
}

impl Pool for Ledger {
    fn page_tokens(&self) -> u32 {
        self.page_tokens
    }
    fn backed_pages(&self) -> Option<u64> {
        self.backed
    }
    fn snapshot_row(&self, row: i64) -> Option<(i64, i64)> {
        self.rows.get(&row).copied()
    }
    fn page_last_write(&self, page: u64) -> Option<u64> {
        self.pages.get(&page).copied()
    }
    fn clock(&self) -> u64 {
        self.tick
    }
}

#[cfg(test)]
pub struct Sim {
    page_tokens: u32,
    backed: Option<u64>,
    /// Last write tick per page id.
    pages: BTreeMap<u64, u64>,
    rows: BTreeMap<i64, RowState>,
    live: BTreeMap<i64, (usize, u64)>,
    tick: u64,
}

#[cfg(test)]
impl Sim {
    /// A pool with `backed` pages per plane (`None` = no runtime-mapped
    /// planes, so no page bound applies).
    pub fn new(page_tokens: u32, backed: Option<u64>) -> Self {
        Self {
            page_tokens,
            backed,
            pages: BTreeMap::new(),
            rows: BTreeMap::new(),
            live: BTreeMap::new(),
            tick: 0,
        }
    }

    /// A prefill wrote the window `base..base+count` at a new tick.
    pub fn prefill(&mut self, base: i64, count: u64) {
        self.tick += 1;
        let at = self.tick;
        for p in base.max(0) as u64..(base.max(0) as u64 + count) {
            self.pages.insert(p, at);
        }
    }

    /// A snapshot wrote `row` at `consumed` tokens under `generation`, now.
    pub fn snapshot(&mut self, row: i64, consumed: i64, generation: i64) {
        self.tick += 1;
        self.rows.insert(
            row,
            RowState {
                consumed,
                generation,
            },
        );
    }

    pub fn live_state(&mut self, row: i64, lane: usize) {
        self.tick += 1;
        self.rows.remove(&row);
        self.live.insert(row, (lane, self.tick));
    }

    /// Which lane last wrote `row` as live state, if any.
    pub fn live_owner(&self, row: i64) -> Option<usize> {
        self.live.get(&row).map(|(lane, _)| *lane)
    }

    /// The current tick (an entry records the tick of its snapshot).
    pub fn tick(&self) -> u64 {
        self.tick
    }

    /// What row `slot` really holds, if anything (tests assert on this).
    pub fn row(&self, slot: i64) -> Option<(i64, i64)> {
        self.rows.get(&slot).map(|r| (r.consumed, r.generation))
    }

    fn audit_row(&self, slot: i64, consumed: usize, generation: i64) -> Result<(), Refusal> {
        audit_row(self, slot, consumed, generation)
    }

    fn audit_pages(&self, consumed: usize, page_tokens: u32, tick: u64) -> Result<(), Refusal> {
        audit_pages(self, consumed, page_tokens, tick)
    }
}

#[cfg(test)]
impl Pool for Sim {
    fn page_tokens(&self) -> u32 {
        self.page_tokens
    }
    fn backed_pages(&self) -> Option<u64> {
        self.backed
    }
    fn snapshot_row(&self, row: i64) -> Option<(i64, i64)> {
        self.rows.get(&row).map(|r| (r.consumed, r.generation))
    }
    fn page_last_write(&self, page: u64) -> Option<u64> {
        self.pages.get(&page).copied()
    }
    fn clock(&self) -> u64 {
        self.tick
    }
}

// ---------------------------------------------------------------------------
// Today's behaviour, reproduced so its defects stay executable.
// ---------------------------------------------------------------------------

/// `serve.rs`'s cache as it stands: byte-token identity, stored after every
/// successfully answered request whose `resumed` flag is false, cleared on
/// every request, never invalidated by a batch, and admitting hits in any lane.
///
/// The field is a `VecDeque<CachedPrefix>` with LRU promotion and a per-row
/// `alloc_slot` (`Serving::cached`, 3040-3122) because the code was written to hold
/// several entries; `remember_prefix`'s clear (`remember_prefix`'s clear) means it holds
/// at most the newest one, which is what this model tracks. If Phase 2 lifts
/// the clear, `LegacyTable` is no longer a faithful model and the sound table's
/// ownership audits are the thing to compare against.
///
/// Each method cites its source; the fixtures assert the unsound outcomes,
/// so a change in `serve.rs` that fixes one shows up here as a test to
/// update.
#[derive(Debug, Clone)]
#[cfg(test)]
pub struct LegacyTable {
    /// `Serving.cached` (`Serving::cached`): at most one entry after the clear in
    /// `remember_prefix` (`remember_prefix`'s clear), stamped with the mode
    /// that wrote it.
    pub entry: Option<(Vec<u32>, i64, ContinuationMode)>,
    /// `next_slot` ring (`Serving::next_slot`, 3097-3122).
    next_slot: i64,
    slot_lo: i64,
    slot_hi: i64,
    /// Monotonic generation (`Serving::generation`, 3087-3093).
    generation: i64,
    /// The server's `prefix_cache` flag (`Serving::prefix_cache`).
    pub enabled: bool,
    /// The continuation mode this serving request runs (the boot's state mode,
    /// `serve::cache::cache_namespace`). A stored entry of the other mode is not
    /// a candidate: the checkpoint holds a different state.
    pub mode: ContinuationMode,
    page_tokens: u32,
}

#[cfg(test)]
impl LegacyTable {
    /// `serve()`'s constructor values (the package's declared ring, 1778-1782).
    pub fn new(
        slot_lo: i64,
        slot_hi: i64,
        enabled: bool,
        mode: ContinuationMode,
        page_tokens: u32,
    ) -> Self {
        Self {
            entry: None,
            next_slot: slot_lo,
            slot_lo,
            slot_hi,
            generation: 0,
            enabled,
            mode,
            page_tokens,
        }
    }

    /// `cache_hit` (`cache_hit`): byte tokens only, `hit_is_whole`
    /// (ember-core/src/stage.rs:559-562), no image or render identity, no row
    /// or page audit, any lane, and only an entry of this request's
    /// continuation mode.
    pub fn admit(&mut self, ids: &[u32]) -> Option<(usize, i64, i64, i64)> {
        if !self.enabled {
            return None;
        }
        let (tokens, slot, mode) = self.entry.as_ref()?;
        if *mode != self.mode {
            return None;
        }
        let len = tokens.len();
        if len == 0
            || ids[..len.min(ids.len())] != tokens[..]
            || !ember_core::stage::hit_is_whole(
                len as u64,
                ids.len(),
                self.page_tokens as u64,
                false,
            )
        {
            return None;
        }
        Some((len, *slot, self.alloc_slot(), self.next_generation()))
    }

    /// `alloc_slot` (`Serving::alloc_slot`): evicts the entry only when the
    /// ring lands exactly on its row.
    pub fn alloc_slot(&mut self) -> i64 {
        let slot = self.next_slot;
        if self.entry.as_ref().is_some_and(|(_, s, _)| *s == slot) {
            self.entry = None;
        }
        self.next_slot = if self.next_slot >= self.slot_hi {
            self.slot_lo
        } else {
            self.next_slot + 1
        };
        slot
    }

    /// `next_generation` (`Serving::next_generation`).
    pub fn next_generation(&mut self) -> i64 {
        self.generation += 1;
        self.generation
    }

    /// `remember_prefix` (`remember_prefix`): clears (3145), then stores
    /// after any request that was not itself resumed — no endpoint check and
    /// no image identity. Batch requests never call it (there is no
    /// `remember_prefix` in `handle_batch`, `handle_batch`); the fixtures
    /// drive that gap explicitly.
    pub fn remember(&mut self, ids: &[u32], snapshot_slot: i64, resumed: bool) {
        let page = self.page_tokens.max(1) as usize;
        let usable = ids.len().saturating_sub(1) / page * page;
        self.entry = None;
        if resumed || usable == 0 {
            return;
        }
        self.entry = Some((ids[..usable].to_vec(), snapshot_slot, self.mode));
    }
}

/// What a split request's last *executed* snapshot captures.
///
/// `usable` is the page-rounded split the ladder is planned at (the split
/// arithmetic in `plan_ladder` computes it the same way `remember_prefix`
/// does). `ran_trailing` models a caller/ladder that reached a closing
/// snapshot after the split — the old planned shape, or a regression. The
/// current `default_ladder_split` no longer plans one, but the model must still
/// refuse a closing endpoint if one is reported, so the helper keeps the
/// unhealthy execution representable and the fixtures cannot quietly assume
/// the good case.
///
/// The trailing snapshot declares the **prompt's end**, not prompt + decoded
/// tokens: `staged` advances only in the prefill arm (the prefill arm's `staged`),
/// and a snapshot stages `staged.max(0)` (247) — the decode arm's own
/// consumption (248-251) is never read back by a snapshot. So the row a
/// full-ladder split request leaves holds `prompt_len`, which is not the split
/// and must not be advertised.
#[cfg(test)]
fn split_ladder_end(usable: usize, prompt_len: usize, ran_trailing: bool) -> Endpoint {
    if ran_trailing {
        Endpoint::Closing {
            consumed: prompt_len,
        }
    } else {
        Endpoint::Split { consumed: usable }
    }
}

#[rustfmt::skip]
#[cfg(test)]
mod tests;

#[rustfmt::skip]
#[cfg(test)]
mod eviction_tests;
