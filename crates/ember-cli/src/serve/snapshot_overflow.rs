//! The automatic overflow tier of snapshot rows beside the package's ring
//!
//!
//! The package's ring is the signed `snapshots` declaration (`state_rows`,
//! `state_pool [513, 3,043,840]` on DSV41) enforced end to end by the boot,
//! the mapper clip and the package kernel's own `memory_capacity` slot-range
//! check — no flag can widen it. But a checkpoint's state row is
//! position-independent bytes (the warm-restart tier already parks a row and
//! writes it back into a different row, `warm_restart.rs`), and its restore is
//! a package graph over a pool row. So the package ring becomes the **hot
//! tier** and an allocation of Ember's own the **overflow tier**:
//!
//! - an **exact checkpoint** the full package ring would have to evict or
//!   merge is **demoted** instead: one stream-ordered `cuMemcpyDtoD` moves its
//!   row into a free overflow row and the entry is re-keyed onto that row's
//!   virtual id. Its KV pages stay leased in the package pool (the row holds
//!   only the continuation state and the partial tail page), so only the row
//!   moves;
//! - a **reply leaf** (the reply-continuation arm) is stored straight into the
//!   tier: its snapshot graph writes the carved transfer row and the copy
//!   moves the bytes in. A reply never takes a package row; in the tier it takes the
//!   LRU reply leaf or never-hit demoted exact leaf, never a hit checkpoint;
//! - a **restore** of either kind copies the overflow row into the turn's own
//!   destination row and stages the ladder with `prefix_slot` pointing there
//!   ([`Serving::stage_overflow_restore`]), the source-is-destination shape a
//!   row-reuse hit already uses.
//!
//! Two id spaces keep the cache bookkeeping untouched: the package ring
//! `[slot_lo, slot_hi]` (minus the carved transfer row when replies are kept)
//! and the **virtual row ids** `base+1 ..= base+rows` (`base` = the declared
//! `slot_hi` before any carve, so no virtual id names a package row). Chain
//! links, pins and the release funnel are keyed by slot and work unchanged on
//! either space; every device-facing use of a virtual id translates here.
//!
//! The virtual rows have two homes: the first
//! `device_rows` ids live in the device buffer, the ids above them in one
//! pinned host allocation. The device has no memory left past the KV mapping
//! and the 256-row buffer, and an idle checkpoint's row is all that binds
//! (its KV pages stay leased on the device either way), so a host row keeps a
//! checkpoint resident that a full device tier would have evicted with its
//! pages. A demotion or reply store into a host row is one `cuMemcpyDtoHAsync`
//! and its restore one `cuMemcpyHtoDAsync`, both on the serving stream.
//!
//! With `EMBER_ENGRAM_PLACEMENT=cards` the host rows are pinned after the
//! Engram warm instead of at boot: pinned pages cannot move, so
//! pinning them first would take the cards' node's room the warm re-homes the
//! weight planes into. The boot sizes and registers the rows
//! ([`DeferredHostRows`]), a helper thread pins them with the rank's context
//! bound once the world's warm ended, and the rank adopts them at its next
//! safe point between waves ([`Serving::adopt_deferred_host_rows`]). Until
//! then the tier serves on its device rows alone, as a boot that could not
//! pin does.
use super::*;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError, TryLockError};
use std::time::{Duration, Instant};

/// How many package ring rows the boot carves off the top as transfer scratch
/// when reply rows live in the tier, for **stores only**:
/// a reply store's snapshot graph must write a pool row before the copy into
/// the overflow row, and the stores run sequentially on the scheduler thread,
/// so one row covers them (the replay measured zero store refusals at every
/// C). A restore stages through the turn's own destination row and a demotion
/// copies a row that already holds settled bytes, so neither needs a carve.
pub(crate) const TRANSFER_ROWS: i64 = 1;

/// The promoted fleet arm the boot allocates when it can keep reply rows and
/// has a hot ring row to carve.
pub(crate) const DEFAULT_SNAPSHOT_OVERFLOW_ROWS: u64 = 256;

/// The tier a boot allocates automatically: the promoted 256-row
/// arm applies only when this boot will keep reply rows **and** its hot ring
/// can carve the one transfer row a reply store writes. A package or boot
/// outside that predicate keeps the ordinary exact/page path and allocates no
/// tier.
pub(crate) fn snapshot_overflow_rows(reply_rows: bool, hot_rows: i64) -> u64 {
    if reply_rows && hot_rows > TRANSFER_ROWS {
        DEFAULT_SNAPSHOT_OVERFLOW_ROWS
    } else {
        0
    }
}

/// Pinned host rows above the device tier:
/// the smallest count the replay's sweep measured with no lost returning
/// turn up to 512 open sessions and at 128 sessions plus 32 one-shots per
/// wave (2,304 loses 165 turns at 512; pages stay above 73k free).
/// 7.26 GiB pinned per rank at the DSV41 row stride.
pub(crate) const DEFAULT_HOST_OVERFLOW_ROWS: u64 = 2560;

/// The host rows a rank pins: the automatic count, clamped so the world's
/// rows take at most a quarter of `available` host memory (the host session
/// tier later budgets half of what is left). With no reading the boot pins
/// none: an unbounded pin is not a fallback.
pub(crate) fn host_overflow_rows(
    declared: u64,
    row_bytes: u64,
    available: Option<u64>,
    degree: usize,
) -> u64 {
    let Some(available) = available else {
        return 0;
    };
    let room = available / 4 / degree.max(1) as u64;
    declared.min(room / row_bytes.max(1))
}

/// [`host_overflow_rows`] for this boot, decided once per process: the rank
/// threads of one world boot concurrently and each pins its rows, so a
/// per-rank reading would see the earlier ranks' pins and size the later
/// ranks smaller. The first rank's reading sizes every rank.
pub(crate) fn boot_host_overflow_rows(row_bytes: u64, degree: usize) -> u64 {
    static ROWS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *ROWS.get_or_init(|| {
        host_overflow_rows(
            DEFAULT_HOST_OVERFLOW_ROWS,
            row_bytes,
            super::host_tier::usable_host_bytes(),
            degree,
        )
    })
}

/// How long a deferred host-row pin waits for the world's Engram warm before
/// it pins anyway. A warm that runs this long is stalled, and a tier that
/// never gets its host rows would lose returning sessions for the rest of the
/// boot.
pub(crate) const HOST_PIN_WARM_WAIT: Duration = Duration::from_secs(30 * 60);

/// Bytes of overflow host rows the process's ranks registered for a pin
/// after the Engram warm and have neither pinned nor abandoned yet. The host
/// session tier subtracts them from its budget reading
/// (`host_tier::usable_host_bytes`): until the pin lands the memory reads
/// free.
static PENDING_HOST_PIN_BYTES: AtomicU64 = AtomicU64::new(0);

/// The bytes of deferred overflow host rows still waiting for their pin,
/// summed over the process's ranks.
pub(crate) fn pending_host_pin_bytes() -> u64 {
    PENDING_HOST_PIN_BYTES.load(Ordering::Acquire)
}

/// One rank's share of [`PENDING_HOST_PIN_BYTES`]. Dropping it withdraws the
/// share, so every way a deferral ends — the pin landed or failed, the boot
/// failed, the rank shut down first — leaves the sum exact.
struct PendingPinBytes(u64);

impl PendingPinBytes {
    /// Add `bytes` to the pending sum until the returned share drops.
    fn register(bytes: u64) -> Self {
        PENDING_HOST_PIN_BYTES.fetch_add(bytes, Ordering::AcqRel);
        Self(bytes)
    }
}

impl Drop for PendingPinBytes {
    fn drop(&mut self) {
        PENDING_HOST_PIN_BYTES.fetch_sub(self.0, Ordering::AcqRel);
    }
}

/// How many ranks of this process handed their Engram pass to
/// `engram_resident::start` (or had none to hand), with the condvar a
/// deferred pin waits on. `wait_warm_end` covers only the passes installed
/// when it looks, so a rank that finished booting first must not take the
/// warm as ended before its siblings installed theirs.
static ENGRAM_STARTED: (Mutex<usize>, Condvar) = (Mutex::new(0), Condvar::new());

/// Note that this rank passed its Engram `start` point. Every rank calls it
/// once per boot, placement or not; it only feeds the deferred pin's wait.
pub(crate) fn note_engram_started() {
    let (count, started) = &ENGRAM_STARTED;
    *count.lock().unwrap_or_else(PoisonError::into_inner) += 1;
    started.notify_all();
}

/// Block until `ranks` ranks noted their start, or `deadline`; `false` when
/// the deadline passed first.
fn wait_ranks_started(ranks: usize, deadline: Instant) -> bool {
    let (count, started) = &ENGRAM_STARTED;
    let mut count = count.lock().unwrap_or_else(PoisonError::into_inner);
    while *count < ranks {
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return false;
        }
        count = started
            .wait_timeout(count, left)
            .unwrap_or_else(PoisonError::into_inner)
            .0;
    }
    true
}

/// Whether the world's Engram warm ended within `timeout`: every one of the
/// world's `degree` ranks passed its `start`, then every installed pass
/// ended (or none was planned).
fn world_warm_ended(degree: usize, timeout: Duration) -> bool {
    let deadline = Instant::now() + timeout;
    wait_ranks_started(degree, deadline)
        && crate::engram_resident::wait_warm_end(deadline.saturating_duration_since(Instant::now()))
}

/// Host rows a rank sized at boot and pins after the Engram warm
/// (`EMBER_ENGRAM_PLACEMENT=cards`). The overflow boot registers them before
/// the `Serving` exists; [`Serving::spawn_deferred_host_pin`] starts the pin.
/// Dropping it unspawned withdraws the registration.
pub(crate) struct DeferredHostRows {
    /// The rows to pin above the device rows.
    rows: i64,
    /// `rows * row_bytes`: the pinned allocation's size.
    bytes: usize,
    /// The rows' share of the pending sum, held until the pin ends.
    pending: PendingPinBytes,
}

impl DeferredHostRows {
    /// Register `host_rows` host rows of `tier` for a pin after the warm.
    /// Refused, as an immediate pin's [`SnapshotOverflow::with_host_rows`]
    /// is, when their bytes or the top virtual id overflow, so the boot
    /// fails where it would have failed without the deferral.
    pub(crate) fn register(tier: &SnapshotOverflow, host_rows: i64) -> Result<Self> {
        let (_, bytes) = tier.host_extent(host_rows)?;
        Ok(Self {
            rows: host_rows.max(0),
            // `host_extent` checked that the bytes fit `usize`.
            bytes: usize::try_from(bytes).unwrap_or(usize::MAX),
            pending: PendingPinBytes::register(bytes),
        })
    }

    /// The registered host rows.
    pub(crate) fn rows(&self) -> i64 {
        self.rows
    }

    /// The registered rows' bytes.
    pub(crate) fn bytes(&self) -> u64 {
        self.bytes as u64
    }
}

/// The hand-off between a rank and its pin helper. One mutex orders the
/// helper's driver calls against the rank's teardown: the helper binds the
/// rank's context only while it holds the lock with `alive` set, and
/// [`HostPinGuard`] clears `alive` under the same lock before the context can
/// be destroyed.
struct PinSlot {
    /// Whether the rank's context is still alive.
    alive: bool,
    /// The rows' share of the pending sum: withdrawn once the allocation is
    /// made (or failed), when its bytes are no longer free, or at teardown.
    pending: Option<PendingPinBytes>,
    /// The helper's result, waiting for the rank's next safe point.
    landed: Option<LandedPin>,
}

/// A finished pin attempt.
struct LandedPin {
    /// The mapped allocation, or why the driver refused it.
    pinned: Result<ember_cuda::Pinned>,
    /// How long the allocation took, without the warm wait.
    took: Duration,
    /// Whether the warm wait ran out and the rows were pinned anyway.
    warm_timed_out: bool,
}

/// A tier's pin in flight: the rows the boot registered and the slot the
/// helper lands its result in.
struct DeferredHostPin {
    /// The registered host rows.
    rows: i64,
    /// Shared with the helper and the rank's [`HostPinGuard`].
    slot: Arc<Mutex<PinSlot>>,
}

impl DeferredHostPin {
    /// Run `f` on the slot without blocking: `None` while the helper holds
    /// it, which it does only during the allocation. A helper that panicked
    /// holding it leaves whatever it landed to the rank, to adopt or free.
    fn try_slot<R>(&self, f: impl FnOnce(&mut PinSlot) -> R) -> Option<R> {
        match self.slot.try_lock() {
            Ok(mut slot) => Some(f(&mut slot)),
            Err(TryLockError::Poisoned(poisoned)) => Some(f(&mut poisoned.into_inner())),
            Err(TryLockError::WouldBlock) => None,
        }
    }
}

/// Ends a rank's deferred pin before its CUDA context is destroyed. It must
/// drop before the `Serving` that owns the context (`serve/run.rs` keeps it
/// as a local declared after the `Serving`): the drop takes the slot's lock,
/// so it waits out a pin in progress, then clears `alive` so the helper never
/// binds the context again. An allocation that landed but was never adopted
/// is freed here, on the rank's thread with its context still current,
/// except after a stop request: the stop leaks it, as `Serving::drop` leaks
/// the device-touching frees under `stop_disposition`.
pub(crate) struct HostPinGuard(Arc<Mutex<PinSlot>>);

impl Drop for HostPinGuard {
    fn drop(&mut self) {
        let mut slot = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        slot.alive = false;
        slot.pending = None;
        if let Some(LandedPin {
            pinned: Ok(pinned), ..
        }) = slot.landed.take()
        {
            if super::shutdown::requested() {
                std::mem::forget(pinned);
            }
        }
    }
}

/// Whether host memory still holds a deferred pin of `bytes` above the
/// warm's reserve (`ember_core::engram::resident::warm_reserve`), read when
/// the pin starts: the boot sized the rows before the warm locked the
/// planes, so a host the warm left short gets the handled refusal (the tier
/// keeps its device rows) instead of a pin that pushes it into the OOM
/// killer. `MemAvailable` is capped by a limited cgroup's headroom; no
/// reading refuses, as the boot sizing does.
pub(crate) fn host_pin_room(
    bytes: u64,
    host: ember_core::engram::resident::HostMemory,
) -> Result<()> {
    use ember_core::engram::resident::{warm_reserve, CgroupHeadroom};
    let available = match host.cgroup {
        CgroupHeadroom::Limited(headroom) => {
            host.available.map(|available| available.min(headroom))
        }
        CgroupHeadroom::Unlimited | CgroupHeadroom::Unknown => host.available,
    };
    let Some(available) = available else {
        anyhow::bail!("no MemAvailable reading");
    };
    let reserve = warm_reserve(available);
    let gib = |bytes: u64| bytes as f64 / (1024.0 * 1024.0 * 1024.0);
    anyhow::ensure!(
        available >= bytes.saturating_add(reserve),
        "{:.2} GiB available, short of the rows' {:.2} GiB + the {:.2} GiB reserve",
        gib(available),
        gib(bytes),
        gib(reserve)
    );
    Ok(())
}

/// A rank's deferred pin, ready to run on its helper thread. Only
/// [`Serving::defer_host_pin`] makes one, whose caller drops the paired
/// [`HostPinGuard`] before the rank's context is destroyed.
pub(crate) struct HostPinJob {
    /// Shared with the rank's tier and its guard.
    slot: Arc<Mutex<PinSlot>>,
    /// The rows' bytes.
    bytes: usize,
    /// The rank's `CUcontext`, bound on this thread for the allocation.
    context: u64,
}

impl HostPinJob {
    /// Wait for the world's Engram warm (`warm_ended` returns `false` on its
    /// timeout), then, under the slot's lock and only while the rank's
    /// context is alive and no stop was requested, pin the rows with that
    /// context bound on this thread and land the result for the rank's next
    /// safe point. A host the warm left without room for them (`host`, read
    /// once the warm ended; [`host_pin_room`]) lands a refusal instead. The
    /// pages are first-touched by this thread, which inherits the rank
    /// thread's CPU mask, so they come from the node the rank runs on, out
    /// of what the warm left there.
    pub(crate) fn run(
        self,
        warm_ended: impl FnOnce() -> bool,
        host: impl FnOnce() -> ember_core::engram::resident::HostMemory,
    ) {
        let warm_timed_out = !warm_ended();
        let mut slot = self.slot.lock().unwrap_or_else(PoisonError::into_inner);
        // A stop cancels the warm, which ends the wait above; pinning GiB
        // now would only stretch the stop the rank's guard waits out.
        if !slot.alive || super::shutdown::requested() {
            return;
        }
        let started = Instant::now();
        let bytes = self.bytes;
        let pinned = host_pin_room(bytes as u64, host()).and_then(|()| {
            // SAFETY: `context` is the rank's own context, read from its
            // live `Cuda`. `defer_host_pin`'s caller drops the guard before
            // that `Cuda`; the guard's drop takes this lock and clears
            // `alive`, which is set and locked here until this returns, so
            // the context outlives the call.
            unsafe {
                ember_cuda::with_context_on_this_thread(self.context, || {
                    ember_cuda::Pinned::new_mapped(bytes)
                })
            }
            .and_then(|pinned| pinned)
        });
        slot.pending = None;
        slot.landed = Some(LandedPin {
            pinned,
            took: started.elapsed(),
            warm_timed_out,
        });
    }
}

/// One end of an overflow row copy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RowAt {
    /// A package state-pool row.
    Pool(i64),
    /// A virtual row of the overflow tier.
    Overflow(i64),
}

/// A CPU test's stand-in for the serving stream's row copies: a host model of
/// the state pool and the overflow buffer, so the battery can check the bytes
/// a restore stages ([`Serving::row_copy_probe`]).
#[cfg(test)]
pub(crate) trait RowCopyProbe {
    /// The fake state pool's base address.
    fn pool_base(&self) -> u64;
    /// Copy `bytes` bytes from `src` to `dst`.
    fn copy_row(&self, dst: u64, src: u64, bytes: usize) -> Result<()>;
}

/// The row count the boot sizes the tier with: the automatic 256-row count,
/// clamped to `room` (free device bytes after
/// the plane margin) when the boot could read it. A count whose bytes
/// overflow `u64` is oversize like any other and clamps the same way, so no
/// wrapped product can pass the room check. With no room reading the
/// declared count stands, and [`SnapshotOverflow::new`] refuses one whose
/// bytes or ids overflow.
pub(crate) fn overflow_rows(declared: u64, row_bytes: u64, room: Option<u64>) -> u64 {
    match room {
        Some(room)
            if declared
                .checked_mul(row_bytes)
                .is_none_or(|wanted| wanted > room) =>
        {
            (room / row_bytes.max(1)).max(1)
        }
        _ => declared,
    }
}

/// The overflow tier: `rows` virtual ids, the carved transfer rows, (on a
/// device boot) one `DeviceBuffer` of `device_rows * row_bytes` bytes
/// allocated beside the package mapping, and one pinned host allocation of
/// `host_rows * row_bytes` bytes for the ids above the device rows.
///
/// The tier keeps no free set: a virtual row is held exactly while a cache
/// entry keys on it or an in-flight store reserved it
/// ([`Serving::free_overflow_row`]), as the package ring's free rows are
/// derived. No removal path — the release funnel, an invalidation's
/// `take_with_descendants`, a poisoned retirement, an in-place re-key — and
/// no failed store can strand one. The lowest free id is taken first, so the
/// device rows fill before any host row.
pub(crate) struct SnapshotOverflow {
    /// The flag's requested row count, for the clamp note.
    declared: i64,
    /// Rows the tier holds: `device_rows + host_rows`.
    rows: i64,
    /// Device rows after any free-memory clamp: at least one. Virtual ids
    /// `base+1 ..= base+device_rows`.
    device_rows: i64,
    /// Pinned host rows, ids `base+device_rows+1 ..= base+rows`. Zero when
    /// the boot pins none.
    host_rows: i64,
    /// Virtual row ids are `base+1 ..= base+rows`; `base` is the package
    /// ring's declared top **before** any carve, so a virtual id never names
    /// a package row (the carved scratch included).
    base: i64,
    /// The carved transfer rows, and which of them are free. Empty when the
    /// boot keeps no reply rows.
    scratch: Vec<i64>,
    scratch_free: Vec<i64>,
    /// The state pool's row stride: one virtual row's bytes.
    row_bytes: u64,
    /// `device_rows * row_bytes`, checked at construction: the device
    /// buffer's size.
    bytes: u64,
    /// `host_rows * row_bytes`, checked at construction: the pinned size.
    host_bytes: u64,
    /// The tier's device allocation, `device_rows * row_bytes` bytes. `None`
    /// on a CPU replay, where the copies are skipped as
    /// `launch_reply_snapshot` skips its device writes.
    buf: Option<ember_cuda::DeviceBuffer>,
    /// The address of virtual row `base+1`: the buffer's, or a CPU test's
    /// host model.
    va: Option<u64>,
    /// The host rows' pinned allocation (`PORTABLE | DEVICEMAP`).
    host: Option<ember_cuda::Pinned>,
    /// The host address of the first host row: the copies' host end.
    host_va: Option<u64>,
    /// The device alias of the first host row: the address the park paths
    /// (`CudaParkIo::row_va`, the host session tier) read a row at.
    host_alias: Option<u64>,
    /// The host rows' pin waiting on the Engram warm
    /// (`EMBER_ENGRAM_PLACEMENT=cards`); `None` once adopted or failed, and
    /// on every boot that pins at boot or not at all.
    deferred: Option<DeferredHostPin>,
    /// Reply stores skipped because the transfer row was held.
    pub(crate) no_scratch_stores: u64,
    /// Exact checkpoints moved out of the package ring instead of evicted.
    pub(crate) demotions: u64,
    /// Of `demotions`, those whose row went to a host row.
    pub(crate) host_demotions: u64,
    /// Restores staged from an overflow row, by kind.
    pub(crate) restores_exact: u64,
    pub(crate) restores_reply: u64,
    /// Of the restores, those staged from a host row.
    pub(crate) host_restores: u64,
    /// Demoted exact checkpoints the full tier evicted for a newer demotion.
    pub(crate) evicted_exact: u64,
    /// Fresh admissions that found every hot-tier row reserved or pinned and
    /// ran on their lane's scratch row instead of a 503.
    pub(crate) scratch_admissions: u64,
}

/// One end of a row copy, resolved: a device address or a host one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RowEnd {
    Device(u64),
    Host(u64),
}

impl RowEnd {
    #[cfg(test)]
    fn addr(self) -> u64 {
        match self {
            Self::Device(va) | Self::Host(va) => va,
        }
    }
}

impl SnapshotOverflow {
    /// A tier of `rows` virtual ids above `base` whose transfer rows are the
    /// already-carved `scratch`. The caller has reserved the scratch rows in
    /// `Serving::reserved_snapshots`; the tier only tracks their busy state.
    /// A tier whose bytes (`rows * row_bytes`) overflow `u64` or `usize`, or
    /// whose top virtual id overflows `i64`, is refused: every later product
    /// and id sum is then in range by construction.
    pub(crate) fn new(
        declared: i64,
        rows: i64,
        base: i64,
        scratch: &[i64],
        row_bytes: u64,
    ) -> Result<Self> {
        let rows = rows.max(1);
        let bytes = (rows as u64)
            .checked_mul(row_bytes)
            .filter(|&bytes| usize::try_from(bytes).is_ok())
            .with_context(|| {
                format!(
                    "the automatic overflow tier: {rows} row(s) of {row_bytes} B overflow the device size"
                )
            })?;
        anyhow::ensure!(
            base.checked_add(rows).is_some(),
            "the automatic overflow tier: {rows} virtual row(s) above row {base} overflow the row ids"
        );
        Ok(Self {
            declared,
            rows,
            device_rows: rows,
            host_rows: 0,
            base,
            scratch: scratch.to_vec(),
            scratch_free: scratch.to_vec(),
            row_bytes,
            bytes,
            host_bytes: 0,
            buf: None,
            va: None,
            host: None,
            host_va: None,
            host_alias: None,
            deferred: None,
            no_scratch_stores: 0,
            demotions: 0,
            host_demotions: 0,
            restores_exact: 0,
            restores_reply: 0,
            host_restores: 0,
            evicted_exact: 0,
            scratch_admissions: 0,
        })
    }

    /// Extend the tier with `host_rows` pinned host rows above its device
    /// rows. Refused like [`Self::new`] when their bytes or the top virtual
    /// id overflow.
    pub(crate) fn with_host_rows(mut self, host_rows: i64) -> Result<Self> {
        (self.rows, self.host_bytes) = self.host_extent(host_rows)?;
        self.host_rows = host_rows.max(0);
        Ok(self)
    }

    /// The tier's row count and host bytes with `host_rows` (at least zero)
    /// host rows above its device rows: refused when their bytes overflow
    /// `u64` or `usize`, or the top virtual id overflows `i64`.
    fn host_extent(&self, host_rows: i64) -> Result<(i64, u64)> {
        let host_rows = host_rows.max(0);
        let row_bytes = self.row_bytes;
        let host_bytes = (host_rows as u64)
            .checked_mul(row_bytes)
            .filter(|&bytes| usize::try_from(bytes).is_ok())
            .with_context(|| {
                format!("the overflow tier: {host_rows} host row(s) of {row_bytes} B overflow the host size")
            })?;
        let rows = self
            .device_rows
            .checked_add(host_rows)
            .filter(|rows| self.base.checked_add(*rows).is_some())
            .with_context(|| {
                format!(
                    "the overflow tier: {host_rows} host row(s) above row {} overflow the row ids",
                    self.base
                )
            })?;
        Ok((rows, host_bytes))
    }

    /// Grow a tier that has served on its device rows alone by `host_rows`
    /// pinned host rows in `pinned`: the deferred pin of
    /// `EMBER_ENGRAM_PLACEMENT=cards`. Safe between waves because no id above
    /// the device rows existed until now: every virtual id a cache entry,
    /// reservation or copy holds came from `free_overflow_row`, which grants
    /// only ids up to `base + rows`. Refused, leaving the tier as it was, when
    /// the tier already has host rows, when their bytes or ids overflow, or
    /// when `pinned` is short of them or has no device alias.
    pub(crate) fn adopt_host_rows(
        &mut self,
        host_rows: i64,
        pinned: ember_cuda::Pinned,
    ) -> Result<()> {
        anyhow::ensure!(
            self.host_rows == 0 && self.host.is_none(),
            "the overflow tier already has {} host row(s)",
            self.host_rows
        );
        let kept = (self.rows, self.host_bytes);
        (self.rows, self.host_bytes) = self.host_extent(host_rows)?;
        self.host_rows = host_rows.max(0);
        if let Err(error) = self.attach_host(pinned) {
            (self.rows, self.host_bytes) = kept;
            self.host_rows = 0;
            return Err(error);
        }
        Ok(())
    }

    /// Whether `slot` names one of this tier's virtual rows.
    pub(crate) fn is_virtual(&self, slot: i64) -> bool {
        slot > self.base && slot <= self.base + self.rows
    }

    /// Whether `slot` names one of this tier's pinned host rows.
    pub(crate) fn is_host(&self, slot: i64) -> bool {
        slot > self.base + self.device_rows && slot <= self.base + self.rows
    }

    /// The tier's effective row count after any clamp, both homes.
    pub(crate) fn rows(&self) -> i64 {
        self.rows
    }

    /// The tier's pinned host rows.
    pub(crate) fn host_rows(&self) -> i64 {
        self.host_rows
    }

    /// The flag's requested row count, for the clamp note.
    pub(crate) fn declared(&self) -> i64 {
        self.declared
    }

    /// The tier's device bytes: device rows times the state pool's row
    /// stride.
    pub(crate) fn bytes(&self) -> u64 {
        self.bytes
    }

    /// The tier's pinned host bytes.
    pub(crate) fn host_bytes(&self) -> u64 {
        self.host_bytes
    }

    /// Take a transfer row for a reply store's snapshot destination.
    pub(crate) fn take_scratch(&mut self) -> Option<i64> {
        self.scratch_free.pop()
    }

    /// Return a transfer row a store finished with.
    pub(crate) fn release_scratch(&mut self, row: i64) {
        if self.scratch.contains(&row) && !self.scratch_free.contains(&row) {
            self.scratch_free.push(row);
        }
    }

    /// Attach the device allocation the boot carved out of free memory. The
    /// buffer covers exactly `device_rows` rows; with no session (a CPU
    /// replay) the tier stays host-only and every copy is skipped.
    pub(crate) fn attach(&mut self, buf: ember_cuda::DeviceBuffer) {
        self.va = Some(buf.as_ptr());
        self.buf = Some(buf);
    }

    /// Attach the pinned host allocation of the host rows. It must be mapped
    /// (`Pinned::new_mapped`): the park paths read a row at its device alias.
    pub(crate) fn attach_host(&mut self, mut pinned: ember_cuda::Pinned) -> Result<()> {
        anyhow::ensure!(
            pinned.len() as u64 >= self.host_bytes,
            "the overflow tier's pinned rows hold {} B, short of {} B",
            pinned.len(),
            self.host_bytes
        );
        self.host_alias = Some(pinned.device_ptr()?);
        self.host_va = Some(pinned.as_mut_ptr() as u64);
        self.host = Some(pinned);
        Ok(())
    }

    /// A CPU test's host model of the buffer, at `va`.
    #[cfg(test)]
    pub(crate) fn attach_va(&mut self, va: u64) {
        self.va = Some(va);
    }

    /// A CPU test's host model of the host rows, at `va` (its own alias).
    #[cfg(test)]
    pub(crate) fn attach_host_va(&mut self, va: u64) {
        self.host_va = Some(va);
        self.host_alias = Some(va);
    }

    /// Where virtual row `slot` lives: `(true, index)` for the `index`th host
    /// row, `(false, index)` for a device row. `None` outside the tier.
    fn home(&self, slot: i64) -> Option<(bool, u64)> {
        let at = u64::try_from(slot.checked_sub(self.base)?.checked_sub(1)?).ok()?;
        let device = self.device_rows as u64;
        if at < device {
            Some((false, at))
        } else {
            (at < self.rows as u64).then(|| (true, at - device))
        }
    }

    /// The device address of row `index` of one home: inside the device
    /// buffer, or the host rows' device alias. On a device boot the whole
    /// row must lie inside its allocation, so a short allocation yields
    /// `None`, never a write past it.
    fn home_va(&self, host: bool, index: u64, base: Option<u64>) -> Option<u64> {
        let offset = index.checked_mul(self.row_bytes)?;
        let end = offset.checked_add(self.row_bytes)?;
        let fits = if host {
            self.host
                .as_ref()
                .is_none_or(|pinned| end <= pinned.len() as u64)
        } else {
            self.buf
                .as_ref()
                .is_none_or(|buf| end <= buf.byte_len() as u64)
        };
        fits.then(|| base?.checked_add(offset)).flatten()
    }

    /// The device address of virtual row `slot`: inside the tier's device
    /// buffer, or a host row's device alias.
    pub(crate) fn row_va(&self, slot: i64) -> Option<u64> {
        let (host, index) = self.home(slot)?;
        let base = if host { self.host_alias } else { self.va };
        self.home_va(host, index, base)
    }

    /// One end of a copy: a package row against the state pool at
    /// `pool_base`, a device row inside the tier's buffer, or a host row's
    /// host address.
    fn end_of(&self, at: RowAt, pool_base: u64) -> Result<RowEnd> {
        match at {
            RowAt::Pool(row) => {
                let row = u64::try_from(row)
                    .map_err(|_| anyhow::anyhow!("negative package row {row}"))?;
                row.checked_mul(self.row_bytes)
                    .and_then(|offset| pool_base.checked_add(offset))
                    .map(RowEnd::Device)
                    .with_context(|| format!("package row {row} overflows the state pool"))
            }
            RowAt::Overflow(slot) => {
                let (host, index) = self
                    .home(slot)
                    .with_context(|| format!("virtual row {slot} is outside the tier"))?;
                let end = if host {
                    self.home_va(true, index, self.host_va).map(RowEnd::Host)
                } else {
                    self.home_va(false, index, self.va).map(RowEnd::Device)
                };
                end.with_context(|| format!("virtual row {slot} has no overflow row"))
            }
        }
    }
}

/// Inline word capacity for the virtual overflow bitset: 48 × 64 = 3,072 bits
/// (384 B on the stack), covering the default 256 device + 2,560 host = 2,816
/// rows with zero heap allocations.
const INLINE_OVERFLOW_WORDS: usize = 48;

/// Inline word capacity for the package hot-ring bitset: 16 × 64 = 1,024 bits
/// (128 B on the stack), covering the DSV41 512-row ring with zero heap
/// allocations.
const INLINE_HOT_WORDS: usize = 16;

/// Compact stack-backed row bitset with heap fallback for wider tiers.
/// Only the active prefix `words[..len]` (`rows.div_ceil(64)`) is scanned.
enum RowBitset<const INLINE_WORDS: usize> {
    Inline {
        words: [u64; INLINE_WORDS],
        len: usize,
    },
    Heap(Vec<u64>),
}

type OverflowBitset = RowBitset<INLINE_OVERFLOW_WORDS>;
type HotBitset = RowBitset<INLINE_HOT_WORDS>;

#[inline(always)]
fn bit_set(words: &mut [u64], idx: usize) {
    words[idx >> 6] |= 1u64 << (idx & 63);
}

#[inline(always)]
fn bit_test_and_set(words: &mut [u64], idx: usize) -> bool {
    let word = &mut words[idx >> 6];
    let bit = 1u64 << (idx & 63);
    let was_set = (*word & bit) != 0;
    *word |= bit;
    was_set
}

#[inline(always)]
fn bit_contains(words: &[u64], idx: usize) -> bool {
    (words[idx >> 6] & (1u64 << (idx & 63))) != 0
}

impl<const INLINE_WORDS: usize> RowBitset<INLINE_WORDS> {
    #[inline]
    fn new(rows: usize) -> Self {
        let len = rows.div_ceil(64);
        if len <= INLINE_WORDS {
            Self::Inline {
                words: [0; INLINE_WORDS],
                len,
            }
        } else {
            Self::Heap(vec![0; len])
        }
    }

    #[inline]
    fn words(&self) -> &[u64] {
        match self {
            Self::Inline { words, len } => &words[..*len],
            Self::Heap(words) => words,
        }
    }

    #[inline]
    fn words_mut(&mut self) -> &mut [u64] {
        match self {
            Self::Inline { words, len } => &mut words[..*len],
            Self::Heap(words) => words,
        }
    }

    #[inline]
    #[cfg(test)]
    fn count(&self) -> i64 {
        self.words().iter().map(|w| i64::from(w.count_ones())).sum()
    }

    #[inline]
    fn first_clear(&self, rows: usize) -> Option<usize> {
        for (wi, &w) in self.words().iter().enumerate() {
            let inv = !w;
            if inv != 0 {
                let idx = (wi << 6) + inv.trailing_zeros() as usize;
                return (idx < rows).then_some(idx);
            }
        }
        None
    }
}

impl Serving {
    /// Whether `slot` names a virtual row of this boot's overflow tier.
    pub(crate) fn overflow_virtual(&self, slot: i64) -> bool {
        self.overflow
            .as_ref()
            .is_some_and(|tier| tier.is_virtual(slot))
    }

    /// Copy one state row between the package pool and the overflow tier,
    /// stream-ordered on the serving stream: behind the snapshot that wrote
    /// the source, ahead of any later launch that reads or rewrites either
    /// row. A device row moves with `cuMemcpyDtoDAsync`, a host row with
    /// `cuMemcpyDtoHAsync`/`cuMemcpyHtoDAsync` against the pinned rows. A CPU
    /// replay has no session and copies nothing; the CPU battery's host model
    /// (`row_copy_probe`) sees every copy.
    pub(crate) fn overflow_copy(&self, dst: RowAt, src: RowAt) -> Result<()> {
        let tier = self
            .overflow
            .as_ref()
            .context("an overflow copy needs the automatic overflow tier")?;
        let bytes = usize::try_from(tier.row_bytes).context("the row stride does not fit usize")?;
        #[cfg(test)]
        if let Some(probe) = self.row_copy_probe.clone() {
            let base = probe.pool_base();
            return probe.copy_row(
                tier.end_of(dst, base)?.addr(),
                tier.end_of(src, base)?.addr(),
                bytes,
            );
        }
        if self.s.session.is_none() {
            return Ok(());
        }
        let pool = crate::warm_restart::state_pool(&self.s.plan)
            .context("the overflow tier needs the package's state pool")?;
        let cuda = &self.s.cuda;
        match (tier.end_of(dst, pool.base)?, tier.end_of(src, pool.base)?) {
            (RowEnd::Device(dst_va), RowEnd::Device(src_va)) => {
                cuda.copy_dtod_async(self.stream, dst_va, src_va, bytes)
            }
            // SAFETY: a host end is a row inside the tier's pinned allocation
            // (`end_of` checked `index * row_bytes + row_bytes` against its
            // length), which the tier owns for the serving loop's life, past
            // every stream-ordered copy into or out of it. No CPU code reads
            // or writes those bytes; only these copies touch them.
            (RowEnd::Host(dst_host), RowEnd::Device(src_va)) => unsafe {
                cuda.copy_dtoh_async_raw(self.stream, dst_host as *mut u8, src_va, bytes)
            },
            // SAFETY: as above, for the source end.
            (RowEnd::Device(dst_va), RowEnd::Host(src_host)) => unsafe {
                cuda.copy_htod_async_raw(self.stream, dst_va, src_host as *const u8, bytes)
            },
            (RowEnd::Host(_), RowEnd::Host(_)) => Err(anyhow::anyhow!(
                "an overflow copy always has a package-row end"
            )),
        }
        .with_context(|| format!("copying state row {src:?} into {dst:?}"))
    }

    /// Populate `words` with virtual overflow row occupancy from `self.cached`
    /// and (when `include_reserved`) `self.reserved_snapshots`.
    #[inline]
    fn fill_overflow_bitset(
        &self,
        words: &mut [u64],
        first: i64,
        rows_u64: u64,
        include_reserved: bool,
    ) {
        let limit = rows_u64.min((words.len() as u64).saturating_mul(64));
        let (front, back) = self.cached.as_slices();
        for slice in [front, back] {
            for entry in slice {
                let rel = entry.slot.wrapping_sub(first) as u64;
                if rel < limit {
                    bit_set(words, rel as usize);
                }
            }
        }
        if include_reserved && !self.reserved_snapshots.is_empty() {
            for &slot in &self.reserved_snapshots {
                let rel = slot.wrapping_sub(first) as u64;
                if rel < limit {
                    bit_set(words, rel as usize);
                }
            }
        }
    }

    /// Virtual rows resident: held by cache entries.
    #[cfg(test)]
    pub(crate) fn overflow_resident(&self) -> i64 {
        let Some(tier) = self.overflow.as_ref() else {
            return 0;
        };
        let Ok(rows) = usize::try_from(tier.rows) else {
            return 0;
        };
        let mut bits = OverflowBitset::new(rows);
        self.fill_overflow_bitset(bits.words_mut(), tier.base + 1, tier.rows as u64, false);
        bits.count()
    }

    /// The lowest virtual row no cache entry holds and no in-flight store
    /// reserved, or `None` when every row is held. The free set is derived
    /// from the cache, as `free_ring_row` derives the package ring's: a row
    /// is free again the moment its entry leaves `cached` or is re-keyed off
    /// it, whatever did so, and a store or demotion that took a row and kept
    /// nothing in it holds nothing.
    pub(crate) fn free_overflow_row(&self) -> Option<i64> {
        let tier = self.overflow.as_ref()?;
        let rows = usize::try_from(tier.rows).ok()?;
        let first = tier.base + 1;
        let mut bits = OverflowBitset::new(rows);
        self.fill_overflow_bitset(bits.words_mut(), first, tier.rows as u64, true);
        bits.first_clear(rows).map(|idx| first + idx as i64)
    }

    /// Fallback forward scan selecting the LRU virtual victim using a complete
    /// `parents` bitset. Only reached when a child precedes its parent in
    /// `self.cached` (causing the single reverse pass to flag `need_rescan`).
    fn find_overflow_victim(
        &self,
        parents: &[u64],
        rows_u64: u64,
        first: i64,
        allow_hit_exact: bool,
        prefer_non_hit: bool,
    ) -> Option<usize> {
        let (front, back) = self.cached.as_slices();
        let front_len = front.len();
        if !allow_hit_exact || !prefer_non_hit {
            let mut best: Option<(usize, (u64, u64, i64))> = None;
            let mut visit = |index: usize, entry: &CachedPrefix| {
                let rel = entry.slot.wrapping_sub(first) as u64;
                if rel >= rows_u64 || entry.in_use {
                    return;
                }
                let key = (entry.last_used, entry.seq, entry.slot);
                if let Some((_, best_key)) = best {
                    if key >= best_key {
                        return;
                    }
                }
                if bit_contains(parents, rel as usize) {
                    return;
                }
                let eligible = if allow_hit_exact {
                    entry.is_reply() || entry.shared_readers == 0
                } else {
                    entry.is_reply() || (entry.shared_readers == 0 && !entry.was_hit())
                };
                if eligible {
                    best = Some((index, key));
                }
            };
            for (i, entry) in front.iter().enumerate() {
                visit(i, entry);
            }
            for (i, entry) in back.iter().enumerate() {
                visit(front_len + i, entry);
            }
            best.map(|(index, _)| index)
        } else {
            let mut best_primary: Option<(usize, (u64, u64, i64))> = None;
            let mut best_hit_exact: Option<(usize, (u64, u64, i64))> = None;
            let mut visit = |index: usize, entry: &CachedPrefix| {
                let rel = entry.slot.wrapping_sub(first) as u64;
                if rel >= rows_u64 || entry.in_use {
                    return;
                }
                let key = (entry.last_used, entry.seq, entry.slot);
                if let Some((_, best_key)) = best_primary {
                    if key >= best_key {
                        return;
                    }
                    if bit_contains(parents, rel as usize) {
                        return;
                    }
                    if entry.is_reply() || (entry.shared_readers == 0 && !entry.was_hit()) {
                        best_primary = Some((index, key));
                    }
                    return;
                }
                if bit_contains(parents, rel as usize) {
                    return;
                }
                if entry.is_reply() || (entry.shared_readers == 0 && !entry.was_hit()) {
                    best_primary = Some((index, key));
                } else if entry.shared_readers == 0
                    && best_hit_exact.is_none_or(|(_, best_key)| key < best_key)
                {
                    best_hit_exact = Some((index, key));
                }
            };
            for (i, entry) in front.iter().enumerate() {
                visit(i, entry);
            }
            for (i, entry) in back.iter().enumerate() {
                visit(front_len + i, entry);
            }
            best_primary.or(best_hit_exact).map(|(index, _)| index)
        }
    }

    /// Retire the chosen virtual `victim` entry and return
    /// `(freed_virtual_row, removed_cached_idx)`. Because the caller proved
    /// every virtual row was occupied beforehand, removing a unique unreserved
    /// victim directly frees `victim_slot` without a second occupancy scan.
    fn retire_overflow_victim(
        &mut self,
        victim: usize,
        has_duplicate_ovf: bool,
    ) -> Option<(i64, Option<usize>)> {
        let victim_slot = self.cached[victim].slot;
        let removed_idx = if self.cached[victim].is_reply() {
            if has_duplicate_ovf {
                self.retire_reply_slots(&[victim_slot], "ring");
                None
            } else {
                let mut released = vec![self
                    .cached
                    .remove(victim)
                    .expect("the victim index is live")];
                self.prefix_hook.evicted();
                self.prefix_hook.reply_evicted("ring");
                self.note_row_releases(&released);
                self.park_policy_victims(&mut released);
                self.clear_released_entries_caused(released, "reply_replaced");
                Some(victim)
            }
        } else {
            let mut released = vec![self
                .cached
                .remove(victim)
                .expect("the victim index is live")];
            self.note_row_releases(&released);
            self.park_policy_victims(&mut released);
            self.clear_released_entries_caused(released, "overflow");
            self.prefix_hook.invalidated(1);
            self.overflow.as_mut()?.evicted_exact += 1;
            Some(victim)
        };

        if !has_duplicate_ovf && !self.reserved_snapshots.contains(&victim_slot) {
            Some((victim_slot, removed_idx))
        } else {
            self.free_overflow_row().map(|slot| (slot, removed_idx))
        }
    }

    /// A virtual row for a reply leaf: a free one, else the least-recently
    /// used row the tier may give a reply (a reply leaf or a never-hit demoted
    /// exact leaf). A reply never takes a package row and never displaces an
    /// exact checkpoint that has been hit; a demoted exact leaf
    /// no restore ever came back for is dead weight the reply may take.
    ///
    /// Iterates `self.cached` once in reverse: because chain children follow
    /// their parents in insertion order, every virtual parent bit is already
    /// set when its parent is visited, selecting the exact victim in a single
    /// pass (with an exact forward fallback if any child precedes its parent).
    pub(crate) fn overflow_reply_row(&mut self) -> Option<i64> {
        let tier = self.overflow.as_ref()?;
        let rows = usize::try_from(tier.rows).ok()?;
        let rows_u64 = tier.rows as u64;
        let first = tier.base + 1;

        let mut occupied = OverflowBitset::new(rows);
        let mut parents = OverflowBitset::new(rows);
        let mut has_duplicate_ovf = false;
        let mut need_rescan = false;
        let mut best: Option<(usize, (u64, u64, i64))> = None;

        {
            let occ_words = occupied.words_mut();
            let par_words = parents.words_mut();
            let (front, back) = self.cached.as_slices();
            let front_len = front.len();
            let mut visit = |index: usize, entry: &CachedPrefix| {
                let (parent, is_reply) = match entry.link {
                    Some(link) => (link.parent, link.reply),
                    None => (None, false),
                };
                if let Some(parent) = parent {
                    let prel = parent.wrapping_sub(first) as u64;
                    if prel < rows_u64 {
                        let pi = prel as usize;
                        bit_set(par_words, pi);
                        if bit_contains(occ_words, pi) {
                            need_rescan = true;
                        }
                    }
                }
                let rel = entry.slot.wrapping_sub(first) as u64;
                if rel < rows_u64 {
                    let oi = rel as usize;
                    if bit_test_and_set(occ_words, oi) {
                        has_duplicate_ovf = true;
                    }
                    if !entry.in_use {
                        let key = (entry.last_used, entry.seq, entry.slot);
                        if best.is_none_or(|(_, best_key)| key <= best_key)
                            && (is_reply || (entry.shared_readers == 0 && !entry.was_hit()))
                            && !bit_contains(par_words, oi)
                        {
                            best = Some((index, key));
                        }
                    }
                }
            };
            for (i, entry) in back.iter().enumerate().rev() {
                visit(front_len + i, entry);
            }
            for (i, entry) in front.iter().enumerate().rev() {
                visit(i, entry);
            }
            if !self.reserved_snapshots.is_empty() {
                for &slot in &self.reserved_snapshots {
                    let rel = slot.wrapping_sub(first) as u64;
                    if rel < rows_u64 {
                        bit_set(occ_words, rel as usize);
                    }
                }
            }
        }

        if let Some(idx) = occupied.first_clear(rows) {
            return Some(first + idx as i64);
        }
        let victim = if !need_rescan {
            best.map(|(index, _)| index)?
        } else {
            self.find_overflow_victim(parents.words(), rows_u64, first, false, false)?
        };
        self.retire_overflow_victim(victim, has_duplicate_ovf)
            .map(|(slot, _)| slot)
    }

    /// Make room in a full package ring by demoting its least-recently used
    /// movable exact checkpoint into the overflow tier, before an allocator
    /// would evict or merge one. Called at the top of every exact allocation
    /// (`fresh_snapshot_slot`, `alloc_slot_for`); a no-op while a package row
    /// is free, with the tier off, or when nothing can move — the allocator's
    /// own reclamation then runs exactly as without the flag.
    ///
    /// A checkpoint moves only when nothing can observe its package row: not
    /// pinned by a restore (`in_use`, `shared_readers`), not the destination
    /// of a row-reuse hit, not poisoned, not reserved, and not aliased onto
    /// KV pages (a dedicated row; an aliased row *is* KV bytes). The hot tier
    /// therefore never loses a row a restore pinned.
    pub(crate) fn demote_for_room(&mut self) {
        if self.overflow.is_none() || !self.has_snapshot_ring() || self.free_ring_row().is_some() {
            return;
        }
        let Some(tier) = self.overflow.as_ref() else {
            return;
        };
        let Ok(ovf_rows) = usize::try_from(tier.rows) else {
            return;
        };
        let Some(hot_span) = self
            .slot_hi
            .checked_sub(self.slot_lo)
            .and_then(|d| d.checked_add(1))
            .and_then(|s| usize::try_from(s).ok())
        else {
            return;
        };
        let hot_lo = self.slot_lo;
        let hot_span_u64 = hot_span as u64;
        let ovf_first = tier.base + 1;
        let ovf_rows_u64 = tier.rows as u64;

        let mut hot_reserved = HotBitset::new(hot_span);
        if !self.reserved_snapshots.is_empty() {
            let hot_res_words = hot_reserved.words_mut();
            for &slot in &self.reserved_snapshots {
                let hrel = slot.wrapping_sub(hot_lo) as u64;
                if hrel < hot_span_u64 {
                    bit_set(hot_res_words, hrel as usize);
                }
            }
        }

        let mut hot_seen = HotBitset::new(hot_span);
        let mut hot_parents = HotBitset::new(hot_span);
        let mut ovf_occupied = OverflowBitset::new(ovf_rows);
        let mut ovf_parents = OverflowBitset::new(ovf_rows);
        let mut has_duplicate_hot = false;
        let mut has_duplicate_ovf = false;
        let mut saw_reply = false;
        let mut need_rescan = false;
        let mut hot_victim: Option<(usize, (u64, u64, i64), i64)> = None;
        let mut best_primary: Option<(usize, (u64, u64, i64))> = None;
        let mut best_hit_exact: Option<(usize, (u64, u64, i64))> = None;

        {
            let hot_res_words = hot_reserved.words();
            let hot_seen_words = hot_seen.words_mut();
            let hot_par_words = hot_parents.words_mut();
            let ovf_occ_words = ovf_occupied.words_mut();
            let ovf_par_words = ovf_parents.words_mut();
            let (front, back) = self.cached.as_slices();
            let front_len = front.len();
            let mut visit = |index: usize, entry: &CachedPrefix| {
                let (parent, is_reply) = match entry.link {
                    Some(link) => (link.parent, link.reply),
                    None => (None, false),
                };
                if let Some(parent) = parent {
                    let ph = parent.wrapping_sub(hot_lo) as u64;
                    if ph < hot_span_u64 {
                        bit_set(hot_par_words, ph as usize);
                    } else {
                        let po = parent.wrapping_sub(ovf_first) as u64;
                        if po < ovf_rows_u64 {
                            let pi = po as usize;
                            bit_set(ovf_par_words, pi);
                            if bit_contains(ovf_occ_words, pi) {
                                need_rescan = true;
                            }
                        }
                    }
                }
                let hrel = entry.slot.wrapping_sub(hot_lo) as u64;
                if hrel < hot_span_u64 {
                    let hi = hrel as usize;
                    if bit_test_and_set(hot_seen_words, hi) {
                        has_duplicate_hot = true;
                    }
                    if !entry.in_use
                        && entry.shared_readers == 0
                        && !entry.row_reuse_inflight
                        && !entry.poisoned
                    {
                        let key = (entry.last_used, entry.seq, entry.slot);
                        if hot_victim.is_none_or(|(_, best_key, _)| key <= best_key)
                            && !is_reply
                            && entry.snapshot_pages.is_empty()
                            && !bit_contains(hot_res_words, hi)
                        {
                            hot_victim = Some((index, key, entry.slot));
                        }
                    }
                } else {
                    let orel = entry.slot.wrapping_sub(ovf_first) as u64;
                    if orel < ovf_rows_u64 {
                        let oi = orel as usize;
                        if bit_test_and_set(ovf_occ_words, oi) {
                            has_duplicate_ovf = true;
                        }
                        if is_reply {
                            saw_reply = true;
                        }
                        if !entry.in_use {
                            let key = (entry.last_used, entry.seq, entry.slot);
                            if saw_reply {
                                if let Some((_, best_key)) = best_primary {
                                    if key <= best_key
                                        && (is_reply
                                            || (entry.shared_readers == 0 && !entry.was_hit()))
                                        && !bit_contains(ovf_par_words, oi)
                                    {
                                        best_primary = Some((index, key));
                                    }
                                } else if is_reply
                                    || (entry.shared_readers == 0 && !entry.was_hit())
                                {
                                    if !bit_contains(ovf_par_words, oi) {
                                        best_primary = Some((index, key));
                                    }
                                } else if entry.shared_readers == 0
                                    && best_hit_exact.is_none_or(|(_, best_key)| key <= best_key)
                                    && !bit_contains(ovf_par_words, oi)
                                {
                                    best_hit_exact = Some((index, key));
                                }
                            } else if entry.shared_readers == 0 {
                                if !entry.was_hit() {
                                    if best_primary.is_none_or(|(_, best_key)| key <= best_key)
                                        && !bit_contains(ovf_par_words, oi)
                                    {
                                        best_primary = Some((index, key));
                                    }
                                } else if best_hit_exact.is_none_or(|(_, best_key)| key <= best_key)
                                    && !bit_contains(ovf_par_words, oi)
                                {
                                    best_hit_exact = Some((index, key));
                                }
                            }
                        }
                    }
                }
            };
            for (i, entry) in back.iter().enumerate().rev() {
                visit(front_len + i, entry);
            }
            for (i, entry) in front.iter().enumerate().rev() {
                visit(i, entry);
            }
            if !self.reserved_snapshots.is_empty() {
                for &slot in &self.reserved_snapshots {
                    let orel = slot.wrapping_sub(ovf_first) as u64;
                    if orel < ovf_rows_u64 {
                        bit_set(ovf_occ_words, orel as usize);
                    }
                }
            }
        }

        let Some((mut hot_idx, _, row)) = hot_victim else {
            return;
        };

        let (slot, evicted, removed_idx) = if let Some(idx) = ovf_occupied.first_clear(ovf_rows) {
            (ovf_first + idx as i64, false, None)
        } else {
            let victim = if !need_rescan {
                if saw_reply {
                    best_primary.or(best_hit_exact).map(|(index, _)| index)
                } else {
                    match (best_primary, best_hit_exact) {
                        (Some(a), Some(b)) => {
                            if (b.1, b.0) < (a.1, a.0) {
                                Some(b.0)
                            } else {
                                Some(a.0)
                            }
                        }
                        (Some(a), None) => Some(a.0),
                        (None, Some(b)) => Some(b.0),
                        (None, None) => None,
                    }
                }
            } else {
                self.find_overflow_victim(
                    ovf_parents.words(),
                    ovf_rows_u64,
                    ovf_first,
                    true,
                    saw_reply,
                )
            };
            let Some(victim) = victim else {
                return;
            };
            let Some((slot, removed_idx)) = self.retire_overflow_victim(victim, has_duplicate_ovf)
            else {
                return;
            };
            (slot, true, removed_idx)
        };

        // The tier's own eviction above may have released entries, never the
        // victim: it only takes virtual rows. A failed copy keys nothing on
        // `slot`, so the row stays free.
        if let Err(error) = self.overflow_copy(RowAt::Overflow(slot), RowAt::Pool(row)) {
            serve_err!(
                "[  warn  ] Overflow. could not demote row {row} into virtual row {slot}: \
                 {error:#}; the package ring reclaims as without the tier"
            );
            return;
        }
        let mut fast_rekeyed = false;
        if !has_duplicate_hot
            && !bit_contains(hot_parents.words(), (row - hot_lo) as usize)
            && (!evicted || removed_idx.is_some())
        {
            if let Some(rm) = removed_idx {
                if rm < hot_idx {
                    hot_idx -= 1;
                }
            }
            if let Some(entry) = self.cached.get_mut(hot_idx) {
                if entry.slot == row {
                    entry.slot = slot;
                    fast_rekeyed = true;
                }
            }
        }
        if !fast_rekeyed {
            let (front, back) = self.cached.as_mut_slices();
            for slice in [front, back] {
                for entry in slice {
                    if entry.slot == row {
                        entry.slot = slot;
                    }
                    if let Some(link) = entry.link.as_mut() {
                        if link.parent == Some(row) {
                            link.parent = Some(slot);
                        }
                    }
                }
            }
        }
        if let Some(tier) = self.overflow.as_mut() {
            tier.demotions += 1;
            if tier.is_host(slot) {
                tier.host_demotions += 1;
            }
        }
    }

    /// The `/metrics` facts of the overflow tier.
    pub(crate) fn overflow_gauge(&self) -> Option<OverflowMetrics> {
        self.overflow.as_ref().map(|tier| {
            let rows = usize::try_from(tier.rows).unwrap_or(0);
            let rows_u64 = tier.rows as u64;
            let device_rows_u64 = tier.device_rows as u64;
            let first = tier.base + 1;
            let mut held = OverflowBitset::new(rows);
            let words = held.words_mut();
            let limit = rows_u64.min((words.len() as u64).saturating_mul(64));
            let mut total = 0i64;
            let mut replies = 0i64;
            let mut on_host = 0i64;
            let (front, back) = self.cached.as_slices();
            for slice in [front, back] {
                for entry in slice {
                    let rel = entry.slot.wrapping_sub(first) as u64;
                    if rel < limit {
                        if !bit_test_and_set(words, rel as usize) {
                            total += 1;
                            if rel >= device_rows_u64 {
                                on_host += 1;
                            }
                        }
                        if entry.is_reply() {
                            replies += 1;
                        }
                    }
                }
            }
            OverflowMetrics {
                resident_exact: total - replies,
                resident_reply: replies,
                resident_host: on_host,
                rows: tier.rows(),
                host_rows: tier.host_rows(),
                declared: tier.declared(),
                no_scratch_stores: tier.no_scratch_stores,
                demotions: tier.demotions,
                host_demotions: tier.host_demotions,
                restores_exact: tier.restores_exact,
                restores_reply: tier.restores_reply,
                host_restores: tier.host_restores,
                evicted_exact: tier.evicted_exact,
                scratch_admissions: tier.scratch_admissions,
            }
        })
    }

    /// A transfer row for a virtual-row reply store's snapshot destination.
    /// `None` means either the row needs none (a package row, the flag off)
    /// or every transfer row was held — the caller tells the two apart with
    /// [`Self::overflow_virtual`] and skips the store as `no_scratch`.
    pub(crate) fn overflow_scratch_for_store(&mut self, row: i64) -> Option<i64> {
        if !self.overflow_virtual(row) {
            return None;
        }
        let tier = self
            .overflow
            .as_mut()
            .expect("a virtual row implies the tier");
        let scratch = tier.take_scratch();
        if scratch.is_none() {
            tier.no_scratch_stores += 1;
        }
        scratch
    }

    /// Return a transfer row a store finished with.
    pub(crate) fn overflow_release_scratch(&mut self, row: i64) {
        if let Some(tier) = self.overflow.as_mut() {
            tier.release_scratch(row);
        }
    }

    /// Stage a restore whose source entry holds a virtual row: copy the
    /// overflow row into the admission's own destination row
    /// (`resume.snapshot_slot`) and point the ladder at it — the
    /// source-is-destination shape a row-reuse hit already uses. The
    /// destination is not written until the turn's end-of-prefill snapshot,
    /// which the serving stream orders after the restore rung's read, so no
    /// transfer row is held and nothing is returned at settle. The request
    /// keeps the entry's virtual slot for its finalizer; a copy failure
    /// degrades the turn to a full prefill rather than staging a restore
    /// whose source bytes were never written.
    pub(crate) fn stage_overflow_restore(&mut self, resume: &mut crate::contract_stage::Resume) {
        if resume.prefix_len == 0 || !self.overflow_virtual(resume.prefix_slot) {
            return;
        }
        let slot = resume.prefix_slot;
        let destination = resume.snapshot_slot;
        // The copy writes `pool_base + destination × row_bytes`: only a
        // package row is a legal target. An admission without one (no
        // snapshot row granted) or one that named a virtual row runs the
        // full prefill instead of writing outside the mapped pool.
        if destination < 0 || self.overflow_virtual(destination) {
            resume.prefix_len = 0;
            return;
        }
        if let Err(error) = self.overflow_copy(RowAt::Pool(destination), RowAt::Overflow(slot)) {
            serve_err!(
                "[  warn  ] Overflow. the restore of virtual row {slot} into destination \
                 row {destination} failed: {error:#}; the turn runs a full prefill"
            );
            resume.prefix_len = 0;
            return;
        }
        let reply = self
            .cached
            .iter()
            .any(|entry| entry.slot == slot && entry.is_reply());
        if let Some(tier) = self.overflow.as_mut() {
            if reply {
                tier.restores_reply += 1;
            } else {
                tier.restores_exact += 1;
            }
            if tier.is_host(slot) {
                tier.host_restores += 1;
            }
        }
        resume.prefix_slot = destination;
    }

    /// Install this rank's deferred host-row pin on its tier: the guard that
    /// ends it and the job that pins the rows ([`HostPinJob::run`]), whose
    /// result [`Self::adopt_deferred_host_rows`] takes at a safe point.
    /// `None` when the boot kept no tier; the registration is then withdrawn.
    ///
    /// # Safety
    ///
    /// The returned [`HostPinGuard`] must drop before this `Serving`'s
    /// session, whose `Cuda` destroys the context the job binds.
    pub(crate) unsafe fn defer_host_pin(
        &mut self,
        deferred: DeferredHostRows,
    ) -> Option<(HostPinGuard, HostPinJob)> {
        let DeferredHostRows {
            rows,
            bytes,
            pending,
        } = deferred;
        let tier = self.overflow.as_mut()?;
        // A CPU replay has no session and so no context; the stub pin needs
        // none.
        let context = self
            .s
            .session
            .as_ref()
            .map_or(0, |session| session.cuda.context_handle());
        let slot = Arc::new(Mutex::new(PinSlot {
            alive: true,
            pending: Some(pending),
            landed: None,
        }));
        tier.deferred = Some(DeferredHostPin {
            rows,
            slot: Arc::clone(&slot),
        });
        let job = HostPinJob {
            slot: Arc::clone(&slot),
            bytes,
            context,
        };
        Some((HostPinGuard(slot), job))
    }

    /// [`Self::defer_host_pin`] with its job on a helper thread that waits
    /// for the world's Engram warm, at most [`HOST_PIN_WARM_WAIT`]. `None`
    /// when the boot kept no tier or the thread could not start: the tier
    /// keeps its device rows alone and the registration is withdrawn.
    ///
    /// # Safety
    ///
    /// As [`Self::defer_host_pin`]: the guard drops before this `Serving`.
    pub(crate) unsafe fn spawn_deferred_host_pin(
        &mut self,
        deferred: DeferredHostRows,
    ) -> Option<HostPinGuard> {
        let rows = deferred.rows;
        let degree = crate::rank_group::installed().map_or(1, |world| world.degree());
        // SAFETY: this function's caller keeps the guard's drop order.
        let (guard, job) = unsafe { self.defer_host_pin(deferred) }?;
        // Spawned from the rank thread, the helper inherits its CPU mask, so
        // the pinned pages come from the node the rank runs on.
        let spawned = std::thread::Builder::new()
            .name(format!("ember-overflow-pin-{}", self.rank))
            .spawn(move || {
                job.run(
                    || world_warm_ended(degree, HOST_PIN_WARM_WAIT),
                    ember_core::engram::resident::HostMemory::read,
                )
            });
        if let Err(error) = spawned {
            // The job dropped with the closure, so nothing will land: take
            // the deferral off the tier; the guard's drop withdraws the
            // registration.
            if let Some(tier) = self.overflow.as_mut() {
                tier.deferred = None;
            }
            serve_err!(
                "[  warn  ] Overflow. could not start the pin of {rows} host row(s) after the \
                 Engram warm: {error}; the tier keeps its device rows alone"
            );
            return None;
        }
        Some(guard)
    }

    /// Whether this rank's deferred host-row pin landed and waits for
    /// [`Self::adopt_deferred_host_rows`]. An idle dispatch loop wakes on it,
    /// so the rows do not wait for the next request.
    pub(crate) fn deferred_host_rows_landed(&self) -> bool {
        self.overflow
            .as_ref()
            .and_then(|tier| tier.deferred.as_ref())
            .and_then(|deferred| deferred.try_slot(|slot| slot.landed.is_some()))
            .unwrap_or(false)
    }

    /// The rank's safe point for a deferred host-row pin, called by the
    /// dispatch loop between waves and at each boundary of a continuous wave.
    /// It never blocks: a pin still running (the helper holds the slot) is
    /// taken at a later call. A landed pin grows the tier
    /// ([`SnapshotOverflow::adopt_host_rows`]); a failed one leaves it on its
    /// device rows alone, as a boot that could not pin. Each rank adopts at
    /// its own boundary, so for a while one rank's tier can keep a checkpoint
    /// a sibling's evicted. The world admission plan already outvotes a
    /// rank-local hit (`cache_admit.rs`), as it does when one rank's boot pin
    /// fails, so the divergence costs at most that hit.
    pub(crate) fn adopt_deferred_host_rows(&mut self) {
        let Some(tier) = self.overflow.as_mut() else {
            return;
        };
        let Some(deferred) = tier.deferred.as_ref() else {
            return;
        };
        let rows = deferred.rows;
        let Some(landed) = deferred.try_slot(|slot| slot.landed.take()).flatten() else {
            return;
        };
        tier.deferred = None;
        match landed
            .pinned
            .and_then(|pinned| tier.adopt_host_rows(rows, pinned))
        {
            Ok(()) => serve_out!(
                "[    OK    ] Overflow. {rows} host row(s) ({:.2} GiB/rank) pinned {} in {:.1} s",
                tier.host_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
                if landed.warm_timed_out {
                    format!(
                        "when the {}-minute wait for the Engram warm ran out",
                        HOST_PIN_WARM_WAIT.as_secs() / 60
                    )
                } else {
                    "after the Engram warm".to_owned()
                },
                landed.took.as_secs_f64()
            ),
            Err(error) => serve_err!(
                "[  warn  ] Overflow. could not pin {rows} host row(s) after the Engram warm: \
                 {error:#}; the tier keeps its device rows alone"
            ),
        }
    }
}
