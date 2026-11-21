//! The boot-time KV geometry and pool decisions.
//!
//! Everything here runs before the listener binds: how many pages a lane may
//! own, which state rows the mapper is asked for, the snapshot ring the boot may
//! use, and whether `--kv-pool-pages` / `--session-cache on` may page this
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

/// The ABI-6 execution block `EMBER_STATE_BLOCK_ROWS=1` asks a dense boot to
/// use, or `None` to keep the legacy `1 + slot` numbering.
///
/// The switch names a layout, not a graph: it applies only when the verified
/// package has an eligible ABI-6 speculative catalogue, and takes the same
/// catalogue-wide `execution_rows` the `--mtp` boot takes. ABI-4 (and a package
/// whose speculative declarations are unusable) has no ABI-6 block; the boot
/// keeps its old number and discloses the no-op.
pub(crate) fn state_block_rows_opt_in(
    environment: Option<&str>,
    model: &ember_core::contract::ModelContract,
) -> Option<u64> {
    if environment != Some("1") {
        return None;
    }
    match crate::mtp_serve::SpeculativeCatalog::classify(model) {
        crate::mtp_serve::PackageEligibility::Eligible(catalog) if catalog.abi6() => {
            Some(catalog.execution_rows())
        }
        _ => None,
    }
}

/// State geometry requested from the mapper: execution rows, the ring end, and
/// whether the snapshot rows alias KV pages.
///
/// A legacy boot (%prefix cache, static slices) keeps the shared, KV-aliased
/// ring. A paged boot also needs a ring for reuse, but a page lease is an exact
/// non-contiguous id set: aliasing a row into KV pages would let a lease and a
/// snapshot share bytes. Those boots mint dedicated rows instead (the state pool
/// is already mapped in full), which is the `aliased = false` geometry.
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
    if kv_pool_pages != 0 && !prefix_cache {
        // The paged path without reuse needs no snapshot ring; keeping the
        // dedicated single-row geometry is the unchanged single-flag behaviour.
        return Ok(None);
    }
    // The dense and ABI-4 arms reserve two rows per request (the live row and
    // the snapshot scratch row). An ABI-6 speculative boot owns its catalogue's
    // execution block, exactly Flare's `max_active * execution_rows + 1`
    // snapshot base; a legal ABI-6 catalogue whose graphs all declare one row
    // still uses one row per request, not the dense two-row shape.
    let per_request = execution_block.unwrap_or(2);
    let execution = 1 + per_request * batch_cap.max(1) as u64;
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
/// snapshots`, H0. With reuse on, the boot must not invent a row or
/// widen the declared pool: an `EMBER_CACHE_SLOTS` end may only narrow the
/// declared end and never extend it, and the ring must keep two rows above the
/// live rows (I8). The serving boot does not pass an override here: when
/// `EMBER_CACHE_SLOTS` is set it selects the dedicated state-pool geometry
/// instead (no shared ring), so this helper's shrink arm is defensive. With
/// reuse off the legacy small-ring fallback remains for packages that do not
/// declare enough rows, but the ring still has to start above the live rows.
pub(crate) fn snapshot_ring_for_boot(
    prefix_cache: bool,
    declared_snapshots: u64,
    slots_override: Option<i64>,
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
    // `EMBER_CACHE_SLOTS=N` names N rows from row 2; the usable ring starts
    // above the live rows, so a requested end below that is refused, not
    // silently shrunk to a one-row or inverted ring.
    let override_end = match slots_override {
        Some(n) if n >= 2 => Some(n.saturating_add(1)),
        _ => None,
    };
    if let Some(end) = override_end {
        if end > declared {
            return Err(if declared == 0 {
                format!(
                    "EMBER_CACHE_SLOTS asks for a ring through row {end}, but the package \
                     declares no snapshot rows"
                )
            } else {
                format!(
                    "EMBER_CACHE_SLOTS asks for a ring through row {end}, but the package \
                     declares snapshot rows only through {declared}"
                )
            });
        }
    }
    if prefix_cache {
        // The declared pool, not an override, must provide the rows: otherwise
        // `EMBER_CACHE_SLOTS` could rescue a package that declares none and the
        // fabricated-row defect D12 would be back.
        if declared < slot_lo.saturating_add(1) {
            return Err(format!(
                "--prefix-cache needs two snapshot rows above the {batch} live state rows; \
                 this package declares rows only through {declared}"
            ));
        }
        // The ring ends at the package's declaration. The mapper clips it to
        // the rows the state pool and KV aliases can back and the boot prints
        // the clip; a constant here would silently discard declared rows.
        let slot_hi = override_end.unwrap_or(declared);
        if slot_hi < slot_lo.saturating_add(1) {
            return Err(format!(
                "EMBER_CACHE_SLOTS through row {slot_hi} leaves fewer than two snapshot rows \
                 above the {batch} live state rows"
            ));
        }
        Ok((slot_lo, slot_hi))
    } else {
        let slot_hi = override_end.unwrap_or(if declared >= 1 { declared } else { 3 });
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
    slots_override: Option<i64>,
    batch_cap: usize,
    execution_block: Option<u64>,
) -> Result<BootCache, String> {
    //  H0.1: a cache hit names physical page ids, so the cache contract's
    // page size and the serving sizing must agree. A package that declares both
    // and disagrees is a packager defect; with reuse on, refuse rather than pick
    // one silently. A zero serving value means the declaration is absent, and
    // the cache value is used.
    if prefix_cache && serving_page_tokens != 0 && serving_page_tokens != cache_page_tokens as u64 {
        return Err(format!(
            "--prefix-cache page size disagrees: the cache contract says {cache_page_tokens} \
             tokens/page, the serving contract says {serving_page_tokens}"
        ));
    }
    let (slot_lo, slot_hi) = snapshot_ring_for_boot(
        prefix_cache,
        declared_snapshots,
        slots_override,
        batch_cap,
        execution_block,
    )?;
    Ok(BootCache { slot_lo, slot_hi })
}

/// The paged path's boot facts, validated before a listener exists.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct KvPoolBoot {
    pub(crate) capacity_pages: usize,
    pub(crate) page_tokens: usize,
    pub(crate) page_table_reach: u64,
}

/// Whether `--session-cache on` should lease through the fixed KV pool when the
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
/// prerequisite holds. Callers only ask after `--session-cache on` and with no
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

/// The line `serve` prints when `--session-cache on` cannot take the auto pool:
/// it names the missing fact and the static path the boot keeps.
pub(crate) fn session_cache_auto_pool_note(missing: &str) -> String {
    format!(
        "[  NOTE  ] KV pool. --session-cache on cannot auto-page this package \
         ({missing}); the session cache stays on the legacy static slices and its hits \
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
             (drop --no-cache, or use a package with a declared cache)"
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
