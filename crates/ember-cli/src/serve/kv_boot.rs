//! The boot-time KV geometry and pool decisions.
//!
//! Everything here runs before the listener binds: how many pages a lane may
//! own, which state rows the mapper is asked for, the snapshot ring the boot may
//! use, and whether `--kv-pool-pages` / the session cache may page this
//! package at all. The functions are pure over the package's declared numbers so
//! the refusals are executable without a package or a CUDA session; the callers
//! that read a device live in `super` (`serve.rs`). Moved out of `serve.rs`
//! unchanged (SPLIT1, first moves).

use anyhow::Result;
use ember_core::page_pool::{KvPoolExhausted, PageLease, PagePool};

use super::{reply_capacity_error, Metrics, NetConn};
use crate::protocols::WireProtocol;
use crate::session::BackedPages;

/// Page ids one lane may own. The table is `[requests, width]` per request row,
/// but the boot may back a different number of pages than the declared row
/// width; slicing the *declared* width gives lane 3 a base of 12,288 while only
/// 8,208 pages are mapped (4-lane `context_limit`). The mapped backing is the
/// pool, so the default slice is `backed / concurrency`: a 32-lane boot that
/// maps the 8 GiB budget gets 2,048 pages per lane instead of the table row's
/// static 8,192/32 = 256. Demand-based placement may give a lane more than this
/// slice; it is a starting point, not a ceiling.
pub(crate) fn pages_per_request_for(width: i64, concurrency: i64, backed: Option<u64>) -> i64 {
    let concurrency = concurrency.max(1);
    let span = if width > 0 { width / concurrency } else { 512 };
    let span = match backed {
        Some(backed) => (backed / concurrency as u64).max(1) as i64,
        None => span,
    };
    span.max(1)
}

/// Minimum per-rank `batch_cap` that activates automatic dedicated GPU
/// snapshot-row capping when `SnapshotOverflow` spills idle checkpoints into
/// pinned host DRAM (covers C256 `64/rank`, C512 `128/rank`, C1024 `256/rank`,
/// and C2048 `512/rank`, while leaving single-rank / low-C boots uncapped).
pub(crate) const AUTO_SNAPSHOT_CAP_MIN_BATCH: usize = 64;

/// Minimum extra hot GPU snapshot rows retained above `batch_cap` under
/// legacy physical-only automatic capping (`batch_cap + (batch_cap / 2).max(32)`
/// -> `96` at C256, `192` at C512, `384` at C1024, `768` at C2048) when
/// host-backed virtual snapshot destinations are unavailable.
pub(crate) const AUTO_SNAPSHOT_MIN_HOT_HEADROOM: u64 = 32;

/// Physical GPU snapshot ring size (32 hot rows + 1 carved transfer row = 33
/// total rows = `95.8 MiB` on DSV41) on wide ABI-6 boots backed by pinned
/// host-DRAM virtual snapshot rows (`host_overflow_rows >=
/// min_virtual_snapshot_host_rows(batch_cap)`).
///
/// Keeping 32 physical hot rows (`2 * 16`) guarantees 100% of C1–C16 chained
/// Narrow TP4 traffic (each lane pinning a physical `prefix_slot` + reserving a
/// fresh physical `snapshot_slot`) stays strictly physical on-GPU even under
/// worst-case single-rank skew, while reclaiming `351` GPU snapshot rows
/// (`1,018.9 MiB/GPU` = `~9,378` KV pages/GPU = `+4.80 M` fleet KV tokens) at
/// C1024 and `735` rows (`2,134 MiB/GPU`) at C2048.
pub(crate) const AUTO_VIRTUAL_SNAPSHOT_RING_ROWS: u64 = 33;

/// Minimum pinned host-overflow headroom above `2 * batch_cap` required before
/// shrinking the physical GPU snapshot ring to
/// [`AUTO_VIRTUAL_SNAPSHOT_RING_ROWS`] (`33`) and routing excess concurrent
/// snapshot destinations to virtual host rows.
pub(crate) const AUTO_VIRTUAL_SNAPSHOT_HOST_HEADROOM: u64 = 64;

/// Minimum pinned host-overflow rows required for the 33-row virtual snapshot
/// ring at `batch_cap`: `2 * batch_cap` simultaneous rows (covering every
/// active lane holding both a pinned `prefix_slot` source and a fresh
/// `snapshot_slot` destination on a cold Turn-1 burst, avoiding `#2479 c140468`'s
/// `384 < 2 * 256` `503 snapshot_capacity` cliff) plus
/// [`AUTO_VIRTUAL_SNAPSHOT_HOST_HEADROOM`] (`64`) cached-root headroom rows.
#[must_use]
pub(crate) const fn min_virtual_snapshot_host_rows(batch_cap: usize) -> u64 {
    (batch_cap as u64)
        .saturating_mul(2)
        .saturating_add(AUTO_VIRTUAL_SNAPSHOT_HOST_HEADROOM)
}

/// Whether this boot's exact/reply-continue facts allow carving the
/// `SnapshotOverflow` tier (`reply_rows == true` in
/// `cache_boot::finalize_boot_cache_state`).
///
/// Shared across `serve/run.rs` (before shrinking the physical GPU snapshot
/// ring), `serve/cache_boot.rs` (when carving `SnapshotOverflow`), and
/// `plan_memory.rs` so non-MTP, deterministic, `--no-reply-continue`, or
/// `--no-exact-continue` boots can never shrink the GPU snapshot ring while
/// leaving `SnapshotOverflow` disabled.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub(crate) fn virtual_ring_reply_rows_allowed(
    deterministic: bool,
    prefix_cache: bool,
    session_cache: bool,
    kv_pool: bool,
    restore_graph: bool,
    resume_graph: bool,
    mtp_serving: bool,
    reply_continue_enabled: bool,
    exact_continue_enabled: bool,
) -> bool {
    let exact_capable = prefix_cache && session_cache && kv_pool && restore_graph && resume_graph;
    let exact_resume = !deterministic && exact_capable;
    let exact_continue = exact_resume && exact_continue_enabled;
    let reply_continue = exact_continue && mtp_serving && reply_continue_enabled;
    super::plan::ExactCacheFacts {
        exact_resume,
        exact_continue,
        prefix_cache,
        session_cache,
        kv_pool,
        restore_graph,
        resume_graph,
    }
    .reply_continue_allowed(reply_continue, mtp_serving)
}

/// Host-memory clamp matching [`super::snapshot_overflow::host_overflow_rows`]
/// for offline planners (`plan_memory.rs`) modeling a host RAM budget.
#[must_use]
pub(crate) fn plan_host_overflow_rows(
    declared: u64,
    row_bytes: u64,
    available: Option<u64>,
    degree: usize,
) -> u64 {
    super::snapshot_overflow::host_overflow_rows(declared, row_bytes, available, degree)
}

/// Dedicated GPU device overflow rows retained when pinned host-DRAM overflow
/// is active (`host_rows > 0`). With boot-seed host rows pinned synchronously
/// at `t = 0`, two device overflow rows (`5.8 MiB` on DSV41) preserve the
/// `SnapshotOverflow::new` `device_rows >= 1` invariant and an on-device fast
/// path while returning `40.6 MiB/GPU` beyond the earlier `16`-row reserve
/// (`736.5 MiB/GPU` vs `256` rows) directly to the KV pool.
pub(crate) const HOST_BACKED_DEVICE_OVERFLOW_ROWS: u64 = 2;

/// Synchronous boot-seed host overflow rows pinned at `t = 0` when
/// `EMBER_ENGRAM_PLACEMENT=cards` defers pinning the full host-overflow tier
/// until after the Engram warm.
///
/// Returns `0` for low-concurrency boots (`batch_cap < AUTO_SNAPSHOT_CAP_MIN_BATCH`)
/// whose physical GPU ring already exceeds `batch_cap`. For wide boots
/// (`batch_cap >= 64`), rounds [`min_virtual_snapshot_host_rows`]
/// (`2 * batch_cap + 64`) up to an exact multiple of the uniform host slab
/// stride (`rows_per_slab`, clamped to `total_host_rows`), guaranteeing cold
/// Turn-1 C1024/C2048 bursts have `> 2 * batch_cap` live virtual snapshot rows
/// at `t = 0` (`594` rows = `1.68 GiB/rank` at C1024) while leaving the
/// remaining `3,502` rows deferred until after Engram warm on the exact same
/// uniform slab stride.
#[must_use]
pub(crate) fn boot_seed_host_overflow_rows(
    total_host_rows: u64,
    batch_cap: usize,
    row_bytes: u64,
    slab_target_bytes: u64,
) -> u64 {
    if total_host_rows == 0 || batch_cap < AUTO_SNAPSHOT_CAP_MIN_BATCH {
        return 0;
    }
    let rows_per_slab = (slab_target_bytes / row_bytes.max(1))
        .max(1)
        .min(total_host_rows);
    let min_seed = min_virtual_snapshot_host_rows(batch_cap);
    min_seed
        .div_ceil(rows_per_slab)
        .saturating_mul(rows_per_slab)
        .min(total_host_rows)
}

/// KV-preserving automatic snapshot-row cap for wide ABI-6 paged boots when
/// the operator left `--snapshot-rows 0` (unspecified) and no host-backed
/// virtual snapshot ring is available.
#[cfg(test)]
#[must_use]
pub(crate) fn auto_snapshot_rows_cap(
    declared: u64,
    explicit_cap: u64,
    batch_cap: usize,
    execution_block: Option<u64>,
    paged_prefix_cache: bool,
) -> u64 {
    auto_snapshot_rows_cap_with_host_overflow(
        declared,
        explicit_cap,
        batch_cap,
        execution_block,
        paged_prefix_cache,
        0,
    )
}

/// KV-preserving automatic snapshot-row cap for wide ABI-6 paged boots when
/// the operator left `--snapshot-rows 0` (unspecified).
///
/// - Any explicit `--snapshot-rows N` (`N > 0`) always wins untouched.
/// - Legacy/dense/static-slice boots (`!paged_prefix_cache` or
///   `execution_block.is_none()`) and low-concurrency boots
///   (`batch_cap < AUTO_SNAPSHOT_CAP_MIN_BATCH`) return `0` (unchanged).
/// - Wide paged ABI-6 boots (`batch_cap >= 64`) backed by enough pinned
///   host-overflow rows (`host_overflow_rows >= min_virtual_snapshot_host_rows(batch_cap)`
///   = `2 * batch_cap + 64`) cap the physical GPU ring to
///   [`AUTO_VIRTUAL_SNAPSHOT_RING_ROWS`] (`33` = `32` hot + `1` transfer row)
///   because excess concurrent snapshot destinations spill to virtual host rows
///   staged through the carved transfer row.
/// - Without sufficient host-overflow rows, fails closed to the legacy physical
///   ring target `batch_cap + (batch_cap / 2).max(AUTO_SNAPSHOT_MIN_HOT_HEADROOM)`
///   (`96` at C256, `192` at C512, `384` at C1024, `768` at C2048), never
///   widening past `declared`.
#[must_use]
pub(crate) fn auto_snapshot_rows_cap_with_host_overflow(
    declared: u64,
    explicit_cap: u64,
    batch_cap: usize,
    execution_block: Option<u64>,
    paged_prefix_cache: bool,
    host_overflow_rows: u64,
) -> u64 {
    if explicit_cap > 0 {
        return explicit_cap;
    }
    if !paged_prefix_cache || execution_block.is_none() || batch_cap < AUTO_SNAPSHOT_CAP_MIN_BATCH {
        return 0;
    }
    let batch = batch_cap as u64;
    let min_host_rows = min_virtual_snapshot_host_rows(batch_cap);
    let target = if host_overflow_rows >= min_host_rows {
        AUTO_VIRTUAL_SNAPSHOT_RING_ROWS
    } else {
        let headroom = (batch / 2).max(AUTO_SNAPSHOT_MIN_HOT_HEADROOM);
        batch.saturating_add(headroom)
    };
    if declared > target {
        target
    } else {
        0
    }
}

/// Target dedicated GPU device overflow rows for `SnapshotOverflow`, shrinking
/// to [`HOST_BACKED_DEVICE_OVERFLOW_ROWS`] (`2`) whenever pinned host-DRAM
/// overflow rows are available (`host_rows > 0`) and failing closed to the full
/// `snapshot_overflow` (`256`) when host-DRAM overflow is unavailable.
#[must_use]
pub(crate) fn device_overflow_rows_for_boot(snapshot_overflow: u64, host_rows: u64) -> u64 {
    if snapshot_overflow == 0 {
        return 0;
    }
    if host_rows > 0 {
        snapshot_overflow.min(HOST_BACKED_DEVICE_OVERFLOW_ROWS)
    } else {
        snapshot_overflow
    }
}

/// Device VRAM held back during auto-clamped KV-plane mapping for
/// `SnapshotOverflow`, honoring [`device_overflow_rows_for_boot`] so boots with
/// pinned host-DRAM overflow (`host_rows > 0`) reserve only `2` GPU overflow
/// rows (`~5.8 MiB`) instead of `256` (`~743 MiB`), returning the remaining
/// `~737 MiB/GPU` directly to the KV pool.
#[must_use]
pub(crate) fn device_overflow_reserve_bytes_for_boot(
    want_overflow: bool,
    row_bytes: Option<u64>,
    free_vram: Option<u64>,
    base_margin: u64,
    host_rows: u64,
) -> u64 {
    if !want_overflow {
        return 0;
    }
    let Some(stride) = row_bytes.filter(|&b| b > 0) else {
        return 0;
    };
    let Some(free) = free_vram else {
        return 0;
    };
    let available = free.saturating_sub(base_margin);
    let cap = available / 10;
    let target_rows = device_overflow_rows_for_boot(
        super::snapshot_overflow::DEFAULT_SNAPSHOT_OVERFLOW_ROWS,
        host_rows,
    );
    target_rows.saturating_mul(stride).min(cap)
}

/// Effective snapshot declaration after applying an optional operator cap
/// (`--snapshot-rows`).
///
/// `cap == 0` keeps the package's signed declaration unchanged. A positive cap
/// bounds the snapshot ring to at most `cap` snapshot rows without ever
/// widening past the package's signed `declared` value: on ABI-6 (`Some(_)`),
/// `declared` is already a snapshot count above the execution block; on the
/// dense/ABI-4 arm (`None`), `declared` is the inclusive ring end above
/// `2 * batch_cap` live/scratch rows.
pub(crate) fn configured_snapshots_for(
    declared: u64,
    cap: u64,
    batch_cap: usize,
    execution_block: Option<u64>,
) -> u64 {
    if cap == 0 {
        return declared;
    }
    if execution_block.is_some() {
        declared.min(cap)
    } else {
        let live_end = 2u64.saturating_mul(batch_cap.max(1) as u64);
        declared.min(live_end.saturating_add(cap))
    }
}

/// State geometry requested from the mapper: execution rows, the ring end, and
/// whether the snapshot rows alias KV pages.
///
/// A legacy boot (%prefix cache, static slices) keeps the shared, KV-aliased
/// ring. A paged boot also needs a ring for reuse, but a page lease is an exact
/// non-contiguous id set: aliasing a row into KV pages would let a lease and a
/// snapshot share bytes. Those boots mint dedicated rows instead (sized to
/// `min(pool_rows, execution + configured_snapshots)` by `map_declared_planes`),
/// which is the `aliased = false` geometry.
pub(crate) fn cache_state_rows_for(
    contract_mode: bool,
    batch_cap: usize,
    snapshots: u64,
    kv_pool_pages: usize,
    prefix_cache: bool,
    execution_block: Option<u64>,
) -> Result<Option<crate::session::StateRows>, String> {
    if !contract_mode || snapshots == 0 {
        return Ok(None);
    }
    // The dense and ABI-4 arms reserve two rows per request (the live row and
    // the snapshot scratch row). An ABI-6 speculative boot owns its catalogue's
    // execution block, exactly Flare's `max_active * execution_rows + 1`
    // snapshot base; a legal ABI-6 catalogue whose graphs all declare one row
    // still uses one row per request, not the dense two-row shape.
    let per_request = execution_block.unwrap_or(2);
    let execution = 1 + per_request * batch_cap.max(1) as u64;
    if kv_pool_pages != 0 && !prefix_cache {
        // The paged path without reuse needs no snapshot ring: request only the
        // dedicated execution rows so `map_declared_planes` does not map the
        // unused snapshot tail of `continuations`.
        return Ok(Some(crate::session::StateRows {
            execution,
            rows: execution,
            aliased: false,
        }));
    }
    // The ring is the package's declaration, not a runtime constant. An ABI-6
    // boot counts `snapshots` rows above its live block; the dense arm reads
    // the same declaration as an absolute ring end, so its row capacity is
    // `snapshots + 1` (row 0 is the null row). The mapper clips either value to
    // the state pool and to what the KV aliases can back, and the boot log
    // states the clip; nothing here invents a row.
    let rows = if execution_block.is_some() {
        execution.saturating_add(snapshots)
    } else {
        snapshots
            .checked_add(1)
            .ok_or_else(|| "declared snapshot row capacity overflows".to_string())?
            .max(execution)
    };
    Ok(Some(crate::session::StateRows {
        execution,
        rows,
        aliased: kv_pool_pages == 0,
    }))
}

pub(crate) fn reference_snapshot_pool_covers(
    reference_layout: bool,
    has_vmm: bool,
    cache_enabled: bool,
    va: u64,
    bytes: u64,
    pool_bytes: u64,
) -> bool {
    let base = ember_core::cache::SNAPSHOT_BASE;
    reference_layout
        && !has_vmm
        && cache_enabled
        && va == base
        && va
            .checked_add(bytes)
            .is_some_and(|end| end <= base.saturating_add(pool_bytes))
}

/// The page-id ceiling a demand-placed lane is checked against: the whole
/// backing, not the end of a static slice. Admission chooses a free window
/// before this check, so two lanes cannot be handed overlapping pages; the
/// bound only refuses a page id the mapping does not have.
pub(crate) fn lane_page_ceiling_for(
    backed: Option<u64>,
    _stride: i64,
    _lane: usize,
) -> Option<u64> {
    backed
}

/// The snapshot ring a boot may use, or the reason it may not.
///
/// Two row roles share one pool index space: live state rows `1..=batch_cap`
/// and the snapshot ring. They must be disjoint even when `--prefix-cache` is
/// off: `prefix_admit` allocates a snapshot destination for every request, and a
/// lane's closing snapshot into row `2` would otherwise overwrite lane 1's live
/// state row (I9/D11). The ring therefore always starts above the live rows.
///
/// `declared_snapshots` is the package's declared ring end (`ServingContract.
/// snapshots`, docs/68 H0). With reuse on, the boot must not invent a row or
/// widen the declared pool: the ring ends at the package's declaration and must
/// keep two rows above the live rows (I8). With reuse off the legacy small-ring
/// fallback remains for packages that do not declare enough rows, but the ring
/// still has to start above the live rows.
pub(crate) fn snapshot_ring_for_boot(
    prefix_cache: bool,
    declared_snapshots: u64,
    batch_cap: usize,
    execution_block: Option<u64>,
) -> Result<(i64, i64), String> {
    let batch = i64::try_from(batch_cap.max(1)).unwrap_or(i64::MAX);
    let declared = i64::try_from(declared_snapshots).map_err(|_| {
        "the package declares more snapshot rows than this boot can address".to_string()
    })?;
    // Flare numbers a request's first state row `1 + slot * execution_rows`.
    // An ABI-6 boot owns eight rows per request, so its live block ends at
    // `batch * execution_rows` and the ring begins at the next row. The dense
    // arm keeps its historical two rows per request. A sketch-shaped package
    // (`snapshots = 256`, `state_rows = 513`) counts the ring rows after that
    // base; the dense historical declaration is the ring's absolute end.
    let per_request = execution_block.unwrap_or(2);
    let slot_lo = batch
        .saturating_mul(i64::try_from(per_request).unwrap_or(i64::MAX))
        .saturating_add(1);
    let declared = if execution_block.is_some() {
        slot_lo.saturating_add(declared).saturating_sub(1)
    } else {
        declared
    };
    if prefix_cache {
        // The declared pool must provide the rows: a package that declares none
        // cannot be rescued, or the fabricated-row defect D12 would be back.
        if declared < slot_lo.saturating_add(1) {
            return Err(format!(
                "resident prefix cache needs two snapshot rows above the {batch} live state rows; \
                 this package declares rows only through {declared}"
            ));
        }
        // The ring ends at the package's declaration. The mapper clips it to
        // the rows the state pool and KV aliases can back and the boot prints
        // the clip; a constant here would silently discard declared rows.
        Ok((slot_lo, declared))
    } else {
        let slot_hi = if declared >= 1 { declared } else { 3 };
        if slot_hi < slot_lo {
            return Err(format!(
                "--max-batch {batch} needs a snapshot row above the live state rows; this \
                 package declares rows only through {declared}"
            ));
        }
        Ok((slot_lo, slot_hi))
    }
}

/// The ring end a boot may advertise after the mapper reports how many snapshot
/// rows it actually backed. `backed = None` means the boot did not map a shared
/// ring at all (the range is whatever the boot decision was); `Some(0)` means it
/// mapped none and the ring is empty; a positive count clips the declared end.
pub(crate) fn backed_snapshot_hi(slot_lo: i64, declared_hi: i64, backed: Option<i64>) -> i64 {
    match backed {
        Some(0) => slot_lo.saturating_sub(1),
        Some(rows) => declared_hi.min(slot_lo.saturating_add(rows - 1)),
        None => declared_hi,
    }
}

/// The cache facts a boot fixes before it binds the listener.
///
/// This is the seam the serving boot is tested through: a package whose page
/// declarations disagree, or whose snapshot rows cannot be laid out above the
/// live state rows, is refused here rather than after the port is open.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BootCache {
    pub(crate) slot_lo: i64,
    pub(crate) slot_hi: i64,
}

/// Validate the two page-size declarations and the snapshot ring as one boot
/// decision. Kept separate from `serve()` so both refusals are executable
/// without a package or a CUDA session.
pub(crate) fn boot_cache(
    prefix_cache: bool,
    cache_page_tokens: usize,
    serving_page_tokens: u64,
    declared_snapshots: u64,
    batch_cap: usize,
    execution_block: Option<u64>,
) -> Result<BootCache, String> {
    // docs/68 H0.1: a cache hit names physical page ids, so the cache contract's
    // page size and the serving sizing must agree. A package that declares both
    // and disagrees is a packager defect; with reuse on, refuse rather than pick
    // one silently. A zero serving value means the declaration is absent, and
    // the cache value is used (the same rule docs/68 §9.1 states).
    if prefix_cache && serving_page_tokens != 0 && serving_page_tokens != cache_page_tokens as u64 {
        return Err(format!(
            "resident prefix cache page size disagrees: the cache contract says {cache_page_tokens} \
             tokens/page, the serving contract says {serving_page_tokens}"
        ));
    }
    let (slot_lo, slot_hi) =
        snapshot_ring_for_boot(prefix_cache, declared_snapshots, batch_cap, execution_block)?;
    Ok(BootCache { slot_lo, slot_hi })
}

/// The paged path's boot facts, validated before a listener exists.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct KvPoolBoot {
    pub(crate) capacity_pages: usize,
    pub(crate) page_tokens: usize,
    pub(crate) page_table_reach: u64,
}

/// Whether the session cache should lease through the fixed KV pool when the
/// operator did not name `--kv-pool-pages`.
///
/// Session growth adopts a request's suffix pages into the resident entry, and
/// that move needs an owning lease. Without a pool the entry is a bare page
/// range: a later restore can read it, but the finalizer cannot move suffix
/// pages into it, so the hit never grows. The auto arm is therefore the shipped
/// default for the session cache, and it is only taken when the package has
/// everything the paged path needs. A package that lacks one of these facts
/// keeps the legacy static slices and prints the fallback; the boot line names
/// which arm ran. `requested != 0` is always the operator's explicit capacity.
pub(crate) fn session_cache_auto_pool(
    requested: usize,
    session_cache: bool,
    contract_mode: bool,
    cache_page_tokens: u64,
    serving_page_tokens: u64,
    declares_page_table: bool,
) -> bool {
    requested == 0
        && session_cache
        && session_cache_auto_pool_blocker(
            contract_mode,
            cache_page_tokens,
            serving_page_tokens,
            declares_page_table,
        )
        .is_none()
}

/// The first package fact that keeps an auto-paged session cache on the legacy
/// static slices, named for the boot line. `None` means every paged
/// prerequisite holds. Callers only ask when the session cache is on and with no
/// explicit `--kv-pool-pages`, so an explicit capacity is not a fallback here.
///
/// Speculation is not a prerequisite: an `--mtp` boot's lanes take leases like
/// every other lane (`mtp_lane_eligible` / `prepare_mtp_lane`), and its entries
/// live in the continuation-mode namespace instead of the ordinary one
/// (`cache_namespace`).
pub(crate) fn session_cache_auto_pool_blocker(
    contract_mode: bool,
    cache_page_tokens: u64,
    serving_page_tokens: u64,
    declares_page_table: bool,
) -> Option<&'static str> {
    if !contract_mode {
        return Some("the boot is not a contract boot");
    }
    if cache_page_tokens == 0 {
        return Some("the package declares no cache page width");
    }
    if serving_page_tokens != 0 && serving_page_tokens != cache_page_tokens {
        return Some("the serving page width disagrees with the cache page width");
    }
    if !declares_page_table {
        return Some("the plan declares no page_tables buffer");
    }
    None
}

/// The line `serve` prints when the session cache cannot take the auto pool:
/// it names the missing fact and the static path the boot keeps.
pub(crate) fn session_cache_auto_pool_note(missing: &str) -> String {
    format!(
        "[  NOTE  ] KV pool. the session cache cannot auto-page this package \
         ({missing}); it stays on the legacy static slices and its hits \
         will restore but not grow"
    )
}

/// The page ids every rank can lease: the smaller of this boot's mapped pages
/// and the world minimum.
///
/// A page id must name a page on every rank. A rank that maps more pages than a
/// peer would otherwise size its pool larger, grow a lane past the world window
/// and end it while its peers still hold it; every rank sizes from this number
/// so identical capacity is a construction property, not a hope.
pub(crate) fn session_auto_pool_capacity(
    backed: Option<BackedPages>,
    world_pages: Option<u64>,
) -> usize {
    let local = backed.map_or(0, |backed| backed.pages);
    let pages = world_pages.map_or(local, |world| local.min(world));
    usize::try_from(pages).unwrap_or(usize::MAX)
}

/// Clamp this rank's mapped backing to the world minimum.
///
/// Placement (`backed_pages`, page windows, snapshot decisions) reads the
/// backing directly, and so do the auto pool and the `--kv-pool-pages` bound.
/// Clamping once at boot makes every page decision and both pool arms use the
/// same world-minimum count. `None` stays `None`: a rank that mapped no plane
/// has nothing to clamp (and its world minimum is zero).
pub(crate) fn world_clamped_backing(
    backed: Option<BackedPages>,
    world_pages: Option<u64>,
) -> Option<BackedPages> {
    let (Some(local), Some(world)) = (backed, world_pages) else {
        return backed;
    };
    if world < local.pages {
        Some(BackedPages {
            pages: world,
            page_bytes: local.page_bytes,
        })
    } else {
        backed
    }
}

/// Decide whether `--kv-pool-pages N` may serve this package, and with what
/// capacity. Every refusal names the flag and the package fact it lacks; there is
/// no silent fallback to the legacy static slices.
///
/// Kept pure so the boot seams are executable without a package or a CUDA
/// session. `requested == 0` is the opt-out (the flag's default).
pub(crate) fn kv_pool_boot(
    requested: usize,
    contract_mode: bool,
    _prefix_cache: bool,
    cache_page_tokens: u64,
    serving_page_tokens: u64,
    declares_page_table: bool,
    page_table_reach: u64,
    declared_context: u64,
    backed: Option<BackedPages>,
) -> Result<Option<KvPoolBoot>, String> {
    if requested == 0 {
        return Ok(None);
    }
    if !contract_mode {
        return Err(
            "--kv-pool-pages requires --contract: the paged path stages from the package's \
             declared page tables, and a template replay has no declared page table"
                .to_string(),
        );
    }
    if cache_page_tokens == 0 {
        return Err(
            "--kv-pool-pages needs the package's declared cache.page_tokens; this package \
             declares none, so page ids cannot be placed"
                .to_string(),
        );
    }
    if serving_page_tokens != 0 && serving_page_tokens != cache_page_tokens {
        return Err(format!(
            "--kv-pool-pages page size disagrees: the cache contract says {cache_page_tokens} \
             tokens/page, the serving contract says {serving_page_tokens}"
        ));
    }
    if !declares_page_table {
        return Err(
            "--kv-pool-pages needs a package that declares page_tables; this plan has no \
             such buffer, so a lease could not name its pages to the graph"
                .to_string(),
        );
    }
    let Some(backed) = backed else {
        return Err(
            "--kv-pool-pages needs mapped KV planes to lease; this boot mapped none \
             (use a package with a declared cache)"
                .to_string(),
        );
    };
    if requested as u64 > backed.pages {
        return Err(format!(
            "--kv-pool-pages {requested} exceeds the {} page(s) this boot mapped in each KV \
             plane; raise --cache-gib or lower the pool capacity",
            backed.pages
        ));
    }
    // Page-table entries are int32: a page id at or past i32::MAX + 1 cannot be
    // named. The CLI validates before building the pool, so the allocator never
    // returns an id the table cannot hold.
    if requested as u64 > i32::MAX as u64 + 1 {
        return Err(format!(
            "--kv-pool-pages {requested} exceeds the int32 page-table address space \
             ({} entries)",
            i32::MAX as u64 + 1
        ));
    }
    // One request's row must hold the whole declared context, or the longest
    // legal request would be truncated when its table is staged.
    if declared_context > 0 {
        let needed = declared_context.div_ceil(cache_page_tokens);
        if needed > page_table_reach {
            return Err(format!(
                "--kv-pool-pages: the page_tables row holds {page_table_reach} entries, but \
                 the declared {declared_context}-token context needs {needed} pages of \
                 {cache_page_tokens} tokens; the package cannot name a full request"
            ));
        }
    }
    Ok(Some(KvPoolBoot {
        capacity_pages: requested,
        page_tokens: cache_page_tokens as usize,
        page_table_reach,
    }))
}

/// Lease the pages one request's prompt + answer needs, naming a shortfall
/// instead of taking a partial slice. The returned ids are int32 because the
/// package's page table is; `kv_pool_boot` bounded the capacity to that space.
#[cfg(test)]
pub(crate) fn kv_pool_lease_request(
    pool: &PagePool,
    page_tokens: usize,
    prompt_len: usize,
    budget: u32,
) -> Result<KvPoolAdmission, KvPoolExhausted> {
    kv_pool_lease_full_request_for(pool, page_tokens, prompt_len, budget, 0)
}

/// Lease only the pages this request has to own: the whole window on a miss,
/// or `total - restored` on a hit, because the entry already holds the prefix
/// ids. Used by the single-request paths whose page table is written once
/// before `run_contract` and is never restaged: they reserve the whole window
/// so a long answer can never outgrow its table.
pub(crate) fn kv_pool_lease_full_request_for(
    pool: &PagePool,
    page_tokens: usize,
    prompt_len: usize,
    budget: u32,
    restored: usize,
) -> Result<KvPoolAdmission, KvPoolExhausted> {
    let total = page_count_for(page_tokens, prompt_len, budget);
    let pages = total.saturating_sub(restored);
    let lease = pool.lease(pages)?;
    let ids = lease.pages().iter().map(|p| *p as i32).collect();
    Ok(KvPoolAdmission { ids, lease })
}

/// Lease only the pages this growable request has to own at admission: the
/// quantum reservation (prompt plus one page of answer) minus `restored`,
/// because the entry already holds the prefix ids. A hit must not reserve a
/// second copy of pages the cache owns.
///
/// The reservation is growable, so a request asks for the one-page quantum and
/// `grow_decode_pages` extends its page table at page boundaries. When the pool
/// has fewer than that many free pages but the prompt floor fits, the floor is
/// leased instead; only a prompt that cannot be backed is refused.
pub(crate) fn kv_pool_lease_growable_request_for(
    pool: &PagePool,
    page_tokens: usize,
    prompt_len: usize,
    budget: u32,
    restored: usize,
) -> Result<KvPoolAdmission, KvPoolExhausted> {
    let want = pooled_admission_pages(page_tokens, prompt_len, budget, restored, true);
    let floor = pooled_admission_pages(page_tokens, prompt_len, budget, restored, false);
    // Never probe with a doomed `lease`: a refused lease moves the pool's
    // refusals counter and takes nothing.
    let pages = if want <= pool.free_pages() {
        want
    } else {
        floor
    };
    let lease = pool.lease(pages)?;
    let ids = lease.pages().iter().map(|p| *p as i32).collect();
    Ok(KvPoolAdmission { ids, lease })
}

/// One admitted request's pool lease and the page ids its table stages.
#[derive(Debug)]
pub(crate) struct KvPoolAdmission {
    pub(crate) ids: Vec<i32>,
    pub(crate) lease: PageLease,
}

/// Answer a pool refusal before any SSE header or device work.
pub(crate) fn reject_kv_pool_exhausted(
    conn: &mut NetConn,
    metrics: &mut Metrics,
    protocol: WireProtocol,
    err: &KvPoolExhausted,
) -> bool {
    reply_capacity_error(
        conn,
        metrics,
        protocol,
        &err.to_string(),
        "kv_pool_exhausted",
    );
    true
}

/// Pages one request owns for its prompt plus answer. Kept in one place so the
/// cache lease and `page_window` cannot disagree about the range's length.
pub(crate) fn page_count_for(page_tokens: usize, prompt_len: usize, budget: u32) -> usize {
    let page_tokens = page_tokens.max(1);
    prompt_len
        .saturating_add(budget as usize)
        .div_ceil(page_tokens)
}

/// Pages a growable pooled request reserves at admission.
///
/// The official rule (`helios/src/scheduler.rs::admission_pages`) reserves the
/// prompt plus one page of answer, so decoding grows in whole pages at page
/// boundaries instead of reserving the whole `max_tokens` window up front.
/// `quantum = true` is that reservation; `quantum = false` is the floor of
/// prompt pages only, taken when the pool cannot fund the quantum but can back
/// the prompt. `restored` is the hit's prefix pages, which the cache entry
/// already owns.
pub(crate) fn pooled_admission_pages(
    page_tokens: usize,
    prompt_len: usize,
    budget: u32,
    restored: usize,
    quantum: bool,
) -> usize {
    let page_tokens = page_tokens.max(1);
    let limit = if quantum {
        budget.max(1).min(page_tokens as u32).max(1)
    } else {
        0
    };
    page_count_for(page_tokens, prompt_len, limit).saturating_sub(restored)
}

/// Whole pages a token count occupies: `ceil(tokens / page_tokens)`.
pub(crate) fn pages_through(page_tokens: usize, tokens: usize) -> usize {
    tokens.div_ceil(page_tokens.max(1))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_snapshot_rows_cap_reclaims_wide_vram_while_keeping_low_batch_and_explicit_caps() {
        // Low-batch (<64), non-ABI-6, and unpaged boots stay uncapped.
        assert_eq!(auto_snapshot_rows_cap(512, 0, 1, Some(1), true), 0);
        assert_eq!(auto_snapshot_rows_cap(512, 0, 32, Some(1), true), 0);
        assert_eq!(auto_snapshot_rows_cap(1_024, 0, 128, None, true), 0);
        assert_eq!(auto_snapshot_rows_cap(1_024, 0, 128, Some(1), false), 0);

        // Wide ABI-6 boots cap to batch_cap + (batch_cap / 2).max(32) (never widening past declared).
        assert_eq!(auto_snapshot_rows_cap(512, 0, 64, Some(1), true), 96);
        assert_eq!(auto_snapshot_rows_cap(1_024, 0, 128, Some(1), true), 192);
        assert_eq!(auto_snapshot_rows_cap(2_048, 0, 256, Some(1), true), 384);
        assert_eq!(auto_snapshot_rows_cap(1_826, 0, 512, Some(1), true), 768);
        assert_eq!(auto_snapshot_rows_cap(128, 0, 128, Some(1), true), 0);

        // Explicit --snapshot-rows always wins untouched.
        assert_eq!(auto_snapshot_rows_cap(2_048, 64, 256, Some(1), true), 64);
        assert_eq!(auto_snapshot_rows_cap(1_024, 512, 128, Some(1), true), 512);

        // With sufficient host overflow rows (`>= 2 * batch_cap + 64`), wide ABI-6
        // boots cap the physical GPU ring to 33 rows (32 hot + 1 transfer).
        assert_eq!(
            auto_snapshot_rows_cap_with_host_overflow(512, 0, 64, Some(1), true, 2_560),
            33
        );
        assert_eq!(
            auto_snapshot_rows_cap_with_host_overflow(1_024, 0, 128, Some(1), true, 2_560),
            33
        );
        assert_eq!(
            auto_snapshot_rows_cap_with_host_overflow(2_048, 0, 256, Some(1), true, 4_096),
            33
        );
        assert_eq!(
            auto_snapshot_rows_cap_with_host_overflow(1_826, 0, 512, Some(1), true, 8_192),
            33
        );
        // Short host overflow (`< 2 * batch_cap + 64`) fails closed to legacy `batch + batch/2`.
        assert_eq!(
            auto_snapshot_rows_cap_with_host_overflow(2_048, 0, 256, Some(1), true, 575),
            384
        );
        assert_eq!(
            auto_snapshot_rows_cap_with_host_overflow(2_048, 0, 256, Some(1), true, 576),
            33
        );
        // Low-batch (<64), non-ABI-6, unpaged, and explicit overrides remain untouched.
        assert_eq!(
            auto_snapshot_rows_cap_with_host_overflow(512, 0, 32, Some(1), true, 2_560),
            0
        );
        assert_eq!(
            auto_snapshot_rows_cap_with_host_overflow(2_048, 64, 256, Some(1), true, 4_096),
            64
        );
    }

    #[test]
    fn export2_declared_32_snapshot_ring_is_neither_widened_nor_capped() {
        // A signed snapshots=32 count above an ABI-6 eight-row execution block
        // (batch 32 -> live rows 1..=256) maps exactly rows 257..=288. The
        // automatic 33-row virtual target does not widen it (physical backing
        // has only 32 rows) and does not cap it away (it is already 32).
        assert_eq!(
            auto_snapshot_rows_cap_with_host_overflow(32, 0, 32, Some(8), true, 2_560),
            0
        );
        let (lo, hi) = snapshot_ring_for_boot(true, 32, 32, Some(8)).unwrap();
        assert_eq!((lo, hi), (257, 288));
        assert_eq!(hi - lo + 1, 32);
    }

    #[test]
    fn virtual_ring_reply_rows_allowed_fails_closed_when_reply_continue_is_disabled() {
        assert!(virtual_ring_reply_rows_allowed(
            false, true, true, true, true, true, true, true, true
        ));
        // Any missing prerequisite (deterministic, non-MTP, !reply_continue, !exact_continue,
        // no restore/resume graph, no KV pool, no prefix/session cache) must fail closed so
        // the boot never shrinks the physical GPU ring while disabling `SnapshotOverflow`.
        assert!(!virtual_ring_reply_rows_allowed(
            true, true, true, true, true, true, true, true, true
        ));
        assert!(!virtual_ring_reply_rows_allowed(
            false, false, true, true, true, true, true, true, true
        ));
        assert!(!virtual_ring_reply_rows_allowed(
            false, true, false, true, true, true, true, true, true
        ));
        assert!(!virtual_ring_reply_rows_allowed(
            false, true, true, false, true, true, true, true, true
        ));
        assert!(!virtual_ring_reply_rows_allowed(
            false, true, true, true, false, true, true, true, true
        ));
        assert!(!virtual_ring_reply_rows_allowed(
            false, true, true, true, true, false, true, true, true
        ));
        assert!(!virtual_ring_reply_rows_allowed(
            false, true, true, true, true, true, false, true, true
        ));
        assert!(!virtual_ring_reply_rows_allowed(
            false, true, true, true, true, true, true, false, true
        ));
        assert!(!virtual_ring_reply_rows_allowed(
            false, true, true, true, true, true, true, true, false
        ));
    }

    #[test]
    fn boot_seed_host_overflow_rows_aligns_to_uniform_slab_stride_and_skips_low_batch() {
        const ROW: u64 = 3_043_840;
        const SLAB: u64 = 64 << 20; // 22 rows/slab on DSV41

        // Low-batch (<64) and zero host rows need no eager boot-seed slice.
        assert_eq!(boot_seed_host_overflow_rows(4_096, 32, ROW, SLAB), 0);
        assert_eq!(boot_seed_host_overflow_rows(0, 256, ROW, SLAB), 0);

        // C1024 (256/rank): min 2*256+64 = 576 -> ceil(576/22)*22 = 27*22 = 594 rows.
        assert_eq!(boot_seed_host_overflow_rows(4_096, 256, ROW, SLAB), 594);
        assert_eq!(594 % 22, 0);

        // C2048 (512/rank): min 2*512+64 = 1088 -> ceil(1088/22)*22 = 50*22 = 1100 rows.
        assert_eq!(boot_seed_host_overflow_rows(8_192, 512, ROW, SLAB), 1_100);
        assert_eq!(1_100 % 22, 0);

        // C256 (64/rank): min 2*64+64 = 192 -> ceil(192/22)*22 = 9*22 = 198 rows.
        assert_eq!(boot_seed_host_overflow_rows(2_560, 64, ROW, SLAB), 198);

        // Clamps cleanly when total host rows is below the aligned target.
        assert_eq!(boot_seed_host_overflow_rows(300, 256, ROW, SLAB), 300);
    }

    #[test]
    fn host_backed_device_overflow_sizing_shrinks_vram_and_fails_closed_without_host_rows() {
        const ROW: u64 = 3_043_840;
        const PAGE: u64 = 113_920;
        const GIB: u64 = 1 << 30;
        const MARGIN: u64 = 68 << 20;

        // Without host rows: fail closed to full 256 device overflow rows.
        assert_eq!(device_overflow_rows_for_boot(256, 0), 256);
        assert_eq!(
            device_overflow_reserve_bytes_for_boot(true, Some(ROW), Some(10 * GIB), MARGIN, 0),
            256 * ROW
        );

        // With pinned host rows active: shrink GPU overflow target to 2 rows (~5.8 MiB).
        assert_eq!(
            device_overflow_rows_for_boot(256, 2_560),
            HOST_BACKED_DEVICE_OVERFLOW_ROWS
        );
        assert_eq!(device_overflow_rows_for_boot(1, 2_560), 1);
        assert_eq!(device_overflow_rows_for_boot(0, 2_560), 0);
        let host_backed_reserve =
            device_overflow_reserve_bytes_for_boot(true, Some(ROW), Some(10 * GIB), MARGIN, 2_560);
        assert_eq!(host_backed_reserve, HOST_BACKED_DEVICE_OVERFLOW_ROWS * ROW);
        assert_eq!(
            device_overflow_reserve_bytes_for_boot(false, Some(ROW), Some(10 * GIB), MARGIN, 2_560),
            0
        );

        // Exact DSV41 C1024 incremental per-GPU KV reclaim vs previous 384-hot/16-ovf/96M baseline:
        // hot 384->33 (-351 rows) + dev_ovf 16->2 (-14 rows) + margin 96->64 MiB (-32 MiB)
        let c1024_host_rows = crate::serve::cache_boot::default_host_overflow_rows_for_batch(256);
        assert_eq!(c1024_host_rows, 4_096);
        assert_eq!(
            auto_snapshot_rows_cap_with_host_overflow(
                2_048,
                0,
                256,
                Some(1),
                true,
                c1024_host_rows
            ),
            33
        );
        assert_eq!(
            device_overflow_rows_for_boot(256, c1024_host_rows),
            HOST_BACKED_DEVICE_OVERFLOW_ROWS
        );
        let c1024_incremental_bytes = (351 + 14) * ROW + (32 << 20);
        let c1024_incremental_pages = c1024_incremental_bytes / PAGE;
        assert!(
            c1024_incremental_pages >= 10_000,
            "expected >=10.0k incremental C1024 KV pages/GPU reclaimed (+5.1M fleet KV), got {c1024_incremental_pages}"
        );
    }
}
