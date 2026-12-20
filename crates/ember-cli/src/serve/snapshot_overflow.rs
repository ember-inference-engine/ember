//! The automatic overflow tier of snapshot rows beside the package's ring
//! (david/ember#998, docs/1112-snapshot-overflow.md).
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
//! The virtual rows have two homes (#998 "the snapshot-row cliff"): the first
//! `device_rows` ids live in the device buffer, the ids above them in one
//! pinned host allocation. The device has no memory left past the KV mapping
//! and the 256-row buffer, and an idle checkpoint's row is all that binds
//! (its KV pages stay leased on the device either way), so a host row keeps a
//! checkpoint resident that a full device tier would have evicted with its
//! pages. A demotion or reply store into a host row is one `cuMemcpyDtoHAsync`
//! and its restore one `cuMemcpyHtoDAsync`, both on the serving stream.
//!
//! With `EMBER_ENGRAM_PLACEMENT=cards` the host rows are pinned after the
//! Engram warm instead of at boot (#998 R2, L1): pinned pages cannot move, so
//! pinning them first would take the cards' node's room the warm re-homes the
//! weight planes into. The boot sizes and registers the rows
//! ([`DeferredHostRows`]), a helper thread pins them with the rank's context
//! bound once the world's warm ended, and the rank adopts them at its next
//! safe point between waves ([`Serving::adopt_deferred_host_rows`]). Until
//! then the tier serves on its device rows alone, as a boot that could not
//! pin does.
mod sync_cache;
use sync_cache::*;
mod virtual_ring;
pub(crate) use virtual_ring::VirtualTransferPlan;

use super::*;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, PoisonError, TryLockError};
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
/// has a hot ring row to carve (docs/1112).
pub(crate) const DEFAULT_SNAPSHOT_OVERFLOW_ROWS: u64 = 256;

/// The tier a boot allocates automatically (docs/1112): the promoted 256-row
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

/// Pinned host rows above the device tier (#998 "the snapshot-row cliff"):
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
    /// Register `host_rows` additional host rows of `tier` for a pin after the
    /// warm. Refused, as an immediate pin's [`SnapshotOverflow::with_host_rows`]
    /// is, when their bytes or the top virtual id overflow, so the boot fails
    /// where it would have failed without the deferral.
    pub(crate) fn register(tier: &SnapshotOverflow, host_rows: i64) -> Result<Self> {
        let (_, bytes) = tier.additional_host_extent(host_rows)?;
        Ok(Self {
            rows: host_rows.max(0),
            // `additional_host_extent` checked that the bytes fit `usize`.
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

/// Serializes per-slab `cuMemHostRegister_v2` calls across ranks so four rank
/// pin helpers do not pile onto the CUDA driver and IOMMU mapping locks at the
/// same instant while serving lockstep narrow waves right after boot.
///
/// Lock order: always acquired as a leaf lock strictly inside a rank's
/// `PinSlot` mutex, never invoking back into any `PinSlot`.
static HOST_PIN_REGISTER_LOCK: Mutex<()> = Mutex::new(());

/// Continuous idle quiescence required after the last active DP-EP wave exits
/// before un-urgent background overflow host-row pinning resumes. Bridges
/// closed-loop inter-turn RTT, phase-boundary `/metrics` scrapes, and
/// inter-cell drain checks (typically 2–3.5 s) so an un-urgent THP slab prep
/// or `cuMemHostRegister_v2` call never lands right before the next burst.
const HOST_PIN_IDLE_GRACE: Duration = Duration::from_secs(5);

/// Grace period after boot self-test settles before slab 0 begins pinning on
/// an un-pressured server, bridging 1 Hz `/health` readiness polls and initial
/// client startup so opening narrow bursts are not stalled behind 7.26 GiB/rank
/// pinning.
const HOST_PIN_POST_SELFTEST_GRACE: Duration = Duration::from_secs(5);

/// Local lane count (active + deferred joins on one rank) above which deferred
/// host-row pinning enters [`HostPinPressure::Paced`] once distinct resident
/// snapshot rows cross a quarter of total hot + device-overflow capacity
/// (`device_used * 4 >= device_capacity`). Keeping Turn-1 wide bursts under
/// 25% device fill (e.g. ~225 / 1,274 rows on 4×225 aider) in `Idle` prevents
/// `4 × 11.61 GiB` background `MADV_COLLAPSE` + `cuMemHostRegister_v2` calls
/// from colliding with active Turn-1 prefill/decode waves while still leaving
/// `75%` (~955 rows/rank) of device snapshot headroom ahead of host overflow.
const HOST_PIN_PACED_LOCAL_LANES: usize = 16;

/// Inter-slab breathing cooldown enforced between single-rank serialized slabs
/// when [`HostPinPressure::Paced`] runs concurrently with active serving waves,
/// yielding `mmap_lock` and CUDA driver registration locks back to live waves.
const HOST_PIN_PACED_COOLDOWN: Duration = Duration::from_millis(25);

const HOST_PIN_GATE_POLL: Duration = Duration::from_millis(50);

/// Three-tier urgency state for deferred background host-overflow pinning.
///
/// Escalates monotonically (`Idle < Paced < Critical`) as device snapshot
/// occupancy grows:
/// - [`Self::Idle`]: `< 25%` device fill (or `< 50%` at `<= 16` local lanes).
///   Strictly paused while any rank is actively serving (`active_ranks > 0`) or
///   within [`HOST_PIN_IDLE_GRACE`]; single-slab serialized when idle.
/// - [`Self::Paced`]: `25%..75%` under wide concurrency (`> 16` local lanes) or
///   `50%..75%` under any concurrency. Makes forward progress while serving is
///   active, but keeps world-wide single-slab serialization (`slab_in_flight`)
///   and [`HOST_PIN_PACED_COOLDOWN`] between slabs to prevent a 4-rank
///   `MADV_COLLAPSE` / `cuMemHostRegister_v2` stampede on top of live waves.
/// - [`Self::Critical`]: `>= 75%` device fill, zero device capacity, or after
///   an exact overflow eviction. Bypasses single-slab serialization and cooldown
///   so host overflow lands at full throughput before device rows exhaust.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
enum HostPinPressure {
    Idle = 0,
    Paced = 1,
    Critical = 2,
}

struct HostPinPaceState {
    active_ranks: usize,
    grace_until: Option<Instant>,
    paced_until: Option<Instant>,
    pressure: HostPinPressure,
    /// True while one `Idle` or `Paced` slab prep or CUDA registration holds
    /// the world-wide single background pin permit. Serializes slab work across
    /// all ranks *inside* the gate so sibling ranks cannot pass
    /// `wait_until_permitted` together and convoy 4-deep behind
    /// `HOST_PIN_REGISTER_LOCK` or contend on `mmap_lock` with concurrent
    /// `MADV_COLLAPSE` slabs during active serving waves.
    slab_in_flight: bool,
}

/// RAII permit for one `Idle` or `Paced` background host-row slab prep or
/// registration. [`HostPinPressure::Critical`] slabs bypass single-slot
/// serialization so workloads nearing device-row exhaustion pin at full
/// throughput across ranks.
struct HostPinSlabPermit<'a> {
    gate: &'a HostPinPaceGate,
    claimed_slot: bool,
}

impl Drop for HostPinSlabPermit<'_> {
    fn drop(&mut self) {
        if self.claimed_slot {
            let mut state = self.gate.mu.lock().unwrap_or_else(PoisonError::into_inner);
            state.slab_in_flight = false;
            if state.pressure == HostPinPressure::Paced
                && state.active_ranks > 0
                && !self.gate.paced_cooldown.is_zero()
            {
                let until = Instant::now() + self.gate.paced_cooldown;
                state.paced_until = Some(state.paced_until.map_or(until, |prev| prev.max(until)));
            }
            self.gate.changed.notify_all();
        }
    }
}

/// Leaf-locked pacing gate throttling deferred overflow host-row slab
/// preparation and `cuMemHostRegister_v2` while serving is active.
///
/// Lock invariant: `mu` is never held while invoking caller-supplied `cancel`
/// predicates or while holding any `PinSlot` mutex or `HOST_PIN_REGISTER_LOCK`.
struct HostPinPaceGate {
    mu: Mutex<HostPinPaceState>,
    changed: Condvar,
    pressure_hint: std::sync::atomic::AtomicU8,
    paced_cooldown: Duration,
}

impl HostPinPaceGate {
    fn new() -> Self {
        Self::with_paced_cooldown(HOST_PIN_PACED_COOLDOWN)
    }

    fn with_paced_cooldown(paced_cooldown: Duration) -> Self {
        Self {
            mu: Mutex::new(HostPinPaceState {
                active_ranks: 0,
                grace_until: None,
                paced_until: None,
                pressure: HostPinPressure::Idle,
                slab_in_flight: false,
            }),
            changed: Condvar::new(),
            pressure_hint: std::sync::atomic::AtomicU8::new(HostPinPressure::Idle as u8),
            paced_cooldown,
        }
    }

    fn enter_active(&self) {
        let mut state = self.mu.lock().unwrap_or_else(PoisonError::into_inner);
        state.active_ranks = state.active_ranks.saturating_add(1);
    }

    fn leave_active(&self, idle_grace: Duration) {
        let mut state = self.mu.lock().unwrap_or_else(PoisonError::into_inner);
        state.active_ranks = state.active_ranks.saturating_sub(1);
        if state.active_ranks == 0 {
            state.paced_until = None;
            let until = Instant::now() + idle_grace;
            state.grace_until = Some(state.grace_until.map_or(until, |prev| prev.max(until)));
            self.changed.notify_all();
        }
    }

    fn extend_grace(&self, grace: Duration) {
        let mut state = self.mu.lock().unwrap_or_else(PoisonError::into_inner);
        let until = Instant::now() + grace;
        state.grace_until = Some(state.grace_until.map_or(until, |prev| prev.max(until)));
    }

    fn raise_pressure(&self, level: HostPinPressure) {
        let target = level as u8;
        if target <= self.pressure_hint.load(Ordering::Relaxed) {
            return;
        }
        let mut state = self.mu.lock().unwrap_or_else(PoisonError::into_inner);
        if level > state.pressure {
            state.pressure = level;
            if level == HostPinPressure::Critical {
                state.paced_until = None;
            }
            self.pressure_hint.store(target, Ordering::Release);
            self.changed.notify_all();
        }
    }

    #[cfg(test)]
    fn mark_urgent(&self) {
        self.raise_pressure(HostPinPressure::Critical);
    }

    fn notify_all(&self) {
        let _state = self.mu.lock().unwrap_or_else(PoisonError::into_inner);
        self.changed.notify_all();
    }

    fn wait_until_permitted(&self, cancel: impl Fn() -> bool) -> bool {
        loop {
            if cancel() {
                return false;
            }
            let state = self.mu.lock().unwrap_or_else(PoisonError::into_inner);
            if state.pressure != HostPinPressure::Idle {
                return true;
            }
            let wait = if state.active_ranks > 0 {
                HOST_PIN_GATE_POLL
            } else if let Some(until) = state.grace_until {
                let now = Instant::now();
                if now >= until {
                    return true;
                }
                (until - now).min(HOST_PIN_GATE_POLL)
            } else {
                return true;
            };
            let _ = self
                .changed
                .wait_timeout(state, wait)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// Acquire a world-wide permit for one slab preparation or CUDA
    /// registration:
    /// - [`HostPinPressure::Idle`]: only when `active_ranks == 0` past
    ///   `grace_until`, serialized to one slab at a time across ranks.
    /// - [`HostPinPressure::Paced`]: permitted while `active_ranks > 0`, still
    ///   serialized to one slab at a time across ranks with
    ///   `self.paced_cooldown` between slabs (zero cooldown when idle).
    /// - [`HostPinPressure::Critical`]: immediate unthrottled progress across
    ///   all ranks.
    fn acquire_slab_permit(&self, cancel: impl Fn() -> bool) -> Option<HostPinSlabPermit<'_>> {
        loop {
            if cancel() {
                return None;
            }
            let mut state = self.mu.lock().unwrap_or_else(PoisonError::into_inner);
            let wait = match state.pressure {
                HostPinPressure::Critical => {
                    return Some(HostPinSlabPermit {
                        gate: self,
                        claimed_slot: false,
                    });
                }
                HostPinPressure::Paced => {
                    if state.slab_in_flight {
                        HOST_PIN_GATE_POLL
                    } else if state.active_ranks > 0 {
                        if let Some(until) = state.paced_until {
                            let now = Instant::now();
                            if now < until {
                                (until - now).min(HOST_PIN_GATE_POLL)
                            } else {
                                state.slab_in_flight = true;
                                state.paced_until = None;
                                return Some(HostPinSlabPermit {
                                    gate: self,
                                    claimed_slot: true,
                                });
                            }
                        } else {
                            state.slab_in_flight = true;
                            return Some(HostPinSlabPermit {
                                gate: self,
                                claimed_slot: true,
                            });
                        }
                    } else {
                        state.slab_in_flight = true;
                        state.paced_until = None;
                        return Some(HostPinSlabPermit {
                            gate: self,
                            claimed_slot: true,
                        });
                    }
                }
                HostPinPressure::Idle => {
                    if state.active_ranks > 0 || state.slab_in_flight {
                        HOST_PIN_GATE_POLL
                    } else if let Some(until) = state.grace_until {
                        let now = Instant::now();
                        if now >= until {
                            state.slab_in_flight = true;
                            return Some(HostPinSlabPermit {
                                gate: self,
                                claimed_slot: true,
                            });
                        }
                        (until - now).min(HOST_PIN_GATE_POLL)
                    } else {
                        state.slab_in_flight = true;
                        return Some(HostPinSlabPermit {
                            gate: self,
                            claimed_slot: true,
                        });
                    }
                }
            };
            let _ = self
                .changed
                .wait_timeout(state, wait)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }
}

fn global_host_pin_pace_gate() -> &'static HostPinPaceGate {
    static GATE: OnceLock<HostPinPaceGate> = OnceLock::new();
    GATE.get_or_init(HostPinPaceGate::new)
}

/// RAII guard marking one rank active inside a serving wave so un-urgent
/// deferred host-row slab prep and registration pause until the fleet settles.
pub(crate) struct HostPinServeGuard {
    gate: &'static HostPinPaceGate,
    idle_grace: Duration,
}

impl Drop for HostPinServeGuard {
    fn drop(&mut self) {
        self.gate.leave_active(self.idle_grace);
    }
}

fn enter_host_pin_serve_pause() -> HostPinServeGuard {
    let gate = global_host_pin_pace_gate();
    gate.enter_active();
    HostPinServeGuard {
        gate,
        idle_grace: HOST_PIN_IDLE_GRACE,
    }
}

fn raise_host_pin_pressure(level: HostPinPressure) {
    if level != HostPinPressure::Idle {
        global_host_pin_pace_gate().raise_pressure(level);
    }
}

fn host_pin_pressure(
    local_lanes: usize,
    device_used: usize,
    device_capacity: usize,
) -> HostPinPressure {
    if device_capacity == 0 || device_used.saturating_mul(4) >= device_capacity.saturating_mul(3) {
        HostPinPressure::Critical
    } else if device_used.saturating_mul(2) >= device_capacity
        || (local_lanes > HOST_PIN_PACED_LOCAL_LANES
            && device_used.saturating_mul(4) >= device_capacity)
    {
        HostPinPressure::Paced
    } else {
        HostPinPressure::Idle
    }
}

fn wait_warm_and_self_test(
    warm_ended: impl FnOnce(Duration) -> bool,
    self_test: Option<&super::self_test::SelfTest>,
    timeout: Duration,
    cancel: impl Fn() -> bool,
) -> super::self_test::WaitOutcome {
    let deadline = Instant::now() + timeout;
    if !warm_ended(timeout) {
        return if cancel() {
            super::self_test::WaitOutcome::Abort
        } else {
            super::self_test::WaitOutcome::TimedOut
        };
    }
    if cancel() {
        return super::self_test::WaitOutcome::Abort;
    }
    match self_test {
        Some(state) => {
            state.wait_until_settled(deadline.saturating_duration_since(Instant::now()), cancel)
        }
        None => super::self_test::WaitOutcome::Proceed,
    }
}

/// Target byte size per pinned host slab for deferred overflow pinning.
///
/// Chunking the 7.26 GiB/rank host overflow tier into ~64 MiB slabs (32× 2 MiB
/// THP pages) lets [`HostPinJob::run`] allocate and NUMA-first-touch each THP
/// slab outside the `PinSlot` mutex and outside `with_context_on_this_thread`,
/// bounding any single `cuMemHostRegister_v2` / `MADV_COLLAPSE` critical
/// section to ~25–35 ms even if a fresh burst arrives mid-slab.
pub(crate) const HOST_SLAB_TARGET_BYTES: u64 = 64 << 20;

/// Partition `host_rows` rows of `row_bytes` bytes each into uniform-width
/// slabs of at most `target_slab_bytes` (with a possible shorter final slab).
///
/// Returns `(rows_per_slab, slab_row_counts)` where every non-final entry
/// equals `rows_per_slab` and the sum equals `host_rows.max(0)`. Keeping a
/// constant stride across non-final slabs lets [`SnapshotOverflow`] map any
/// host row index to `(slab_idx, row_in_slab)` in O(1) division/modulo.
pub(crate) fn host_slab_plan(
    host_rows: i64,
    row_bytes: u64,
    target_slab_bytes: u64,
) -> (u64, Vec<u64>) {
    host_slab_plan_with_stride(host_rows, row_bytes, target_slab_bytes, None)
}

/// Like [`host_slab_plan`], optionally forcing a pre-existing uniform slab
/// stride (`fixed_stride`) so deferred slabs appended onto boot-seed host slabs
/// keep exact O(1) `(slab_idx, in_slab)` indexing even when the remaining tail
/// has fewer than `fixed_stride` rows.
pub(crate) fn host_slab_plan_with_stride(
    host_rows: i64,
    row_bytes: u64,
    target_slab_bytes: u64,
    fixed_stride: Option<u64>,
) -> (u64, Vec<u64>) {
    let total = host_rows.max(0) as u64;
    if total == 0 {
        return (fixed_stride.unwrap_or(0), Vec::new());
    }
    let rows_per_slab = match fixed_stride.filter(|&s| s > 0) {
        Some(stride) => stride,
        None => (target_slab_bytes / row_bytes.max(1)).max(1).min(total),
    };
    let full = total / rows_per_slab;
    let rem = total % rows_per_slab;
    let mut counts = Vec::with_capacity(full as usize + usize::from(rem > 0));
    for _ in 0..full {
        counts.push(rows_per_slab);
    }
    if rem > 0 {
        counts.push(rem);
    }
    (rows_per_slab, counts)
}

/// One pinned host slab belonging to [`SnapshotOverflow`].
struct HostSlab {
    pinned: ember_cuda::Pinned,
    rows: u64,
    host_va: u64,
    host_alias: u64,
}

/// Completed slab set handed off from [`HostPinJob::run`] to
/// [`Serving::adopt_deferred_host_rows`].
struct LandedHostSlabs {
    rows_per_slab: u64,
    slabs: Vec<(u64, ember_cuda::Pinned)>,
    #[cfg(test)]
    _leak_witness: Option<Arc<()>>,
}

/// The hand-off between a rank and its pin helper. One mutex orders the
/// helper's driver calls against the rank's teardown: the helper binds the
/// rank's context only while it holds the lock with `alive` set, and
/// [`HostPinGuard`] clears `alive` under the same lock before the context can
/// be destroyed. Already-registered slabs live in `in_progress` under this
/// lock so [`HostPinGuard::drop`] always releases or forgets them while the
/// rank's CUDA context is still alive.
struct PinSlot {
    /// Whether the rank's context is still alive.
    alive: bool,
    /// The rows' share of the pending sum: withdrawn once the allocation is
    /// made (or failed), when its bytes are no longer free, or at teardown.
    pending: Option<PendingPinBytes>,
    /// Slabs already registered with the CUDA driver during an in-flight
    /// chunked pin, owned here so teardown disposes of them before context
    /// destruction.
    in_progress: Vec<(u64, ember_cuda::Pinned)>,
    /// The helper's result, waiting for the rank's next safe point.
    landed: Option<LandedPin>,
}

/// A finished pin attempt.
struct LandedPin {
    /// The mapped slab set, or why the driver refused it.
    pinned: Result<LandedHostSlabs>,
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
    /// it, which it does only during a single slab's registration. A helper
    /// that panicked holding it leaves whatever it landed to the rank, to
    /// adopt or free.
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
/// so it waits out at most one slab's registration, then clears `alive` so the
/// helper never binds the context again. Any slabs already registered (in
/// progress or landed) are freed here, on the rank's thread with its context
/// still current, except after a stop request: the stop leaks them, as
/// `Serving::drop` leaks the device-touching frees under `stop_disposition`
/// (#563).
pub(crate) struct HostPinGuard(Arc<Mutex<PinSlot>>);

impl Drop for HostPinGuard {
    fn drop(&mut self) {
        let mut slot = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        slot.alive = false;
        slot.pending = None;
        let stop_or_abort = super::shutdown::stop_or_world_aborted();
        let in_progress = std::mem::take(&mut slot.in_progress);
        if stop_or_abort {
            std::mem::forget(in_progress);
        }
        if let Some(LandedPin {
            pinned: Ok(landed), ..
        }) = slot.landed.take()
        {
            if stop_or_abort {
                std::mem::forget(landed);
            }
        }
        drop(slot);
        global_host_pin_pace_gate().notify_all();
    }
}

#[cfg(test)]
impl HostPinGuard {
    /// Construct a `HostPinGuard` holding a witnessed landed-slab entry so
    /// subprocess shutdown tests can assert whether `HostPinGuard::drop`
    /// leaked or freed its registered slabs under runtime world abort vs
    /// `ConfigRefusal`.
    pub(crate) fn witnessed_for_test(witness: Arc<()>) -> Self {
        let slot = Arc::new(Mutex::new(PinSlot {
            alive: true,
            pending: None,
            in_progress: Vec::new(),
            landed: Some(LandedPin {
                pinned: Ok(LandedHostSlabs {
                    rows_per_slab: 1,
                    slabs: Vec::new(),
                    _leak_witness: Some(witness),
                }),
                took: Duration::ZERO,
                warm_timed_out: false,
            }),
        }));
        Self(slot)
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
    /// The registered host row count.
    rows: i64,
    /// Bytes per state row.
    row_bytes: u64,
    /// The rows' total bytes (`rows * row_bytes`).
    bytes: usize,
    /// Existing boot-seed host slab stride, when deferred slabs will be
    /// appended onto already-attached seed slabs.
    slab_stride: Option<u64>,
    /// The rank's `CUcontext`, bound on this thread for each slab registration.
    context: u64,
    rank: usize,
}

impl HostPinJob {
    /// Wait for the world's Engram warm (`warm_ended` returns `false` on its
    /// timeout), then pin the host rows in bounded ~256 MiB THP slabs and land
    /// the result for the rank's next safe point. Each slab's anonymous `mmap`,
    /// `MADV_HUGEPAGE`, and NUMA first-touch run **outside** the slot mutex
    /// and outside `with_context_on_this_thread`; the rank's CUDA context is
    /// bound only for the brief `cuMemHostRegister_v2` of one slab at a time.
    ///
    /// A host the warm left without room for them (`host`, read once the warm
    /// ended; [`host_pin_room`]) lands a refusal instead. The pages are
    /// first-touched by this thread, which inherits the rank thread's CPU
    /// mask, so they come from the node the rank runs on, out of what the warm
    /// left there.
    #[cfg(test)]
    pub(crate) fn run(
        self,
        warm_ended: impl FnOnce() -> bool,
        host: impl FnOnce() -> ember_core::engram::resident::HostMemory,
    ) {
        self.run_with_slab_target(warm_ended, host, HOST_SLAB_TARGET_BYTES);
    }

    fn run_gated(
        self,
        warm_ended: impl FnOnce(Duration) -> super::self_test::WaitOutcome,
        host: impl FnOnce() -> ember_core::engram::resident::HostMemory,
        has_self_test: bool,
        gate: &HostPinPaceGate,
    ) {
        let outcome = warm_ended(HOST_PIN_WARM_WAIT);
        if outcome == super::self_test::WaitOutcome::Abort {
            let mut slot = self.slot.lock().unwrap_or_else(PoisonError::into_inner);
            slot.pending = None;
            return;
        }
        if has_self_test && outcome == super::self_test::WaitOutcome::Proceed {
            gate.extend_grace(HOST_PIN_POST_SELFTEST_GRACE);
        }
        let warm_ok = outcome == super::self_test::WaitOutcome::Proceed;
        let context = self.context;
        self.run_with_slab_target_and_register_gated(
            || warm_ok,
            host,
            HOST_SLAB_TARGET_BYTES,
            Some(gate),
            |prepared| {
                let _reg_guard = HOST_PIN_REGISTER_LOCK
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                // SAFETY: `run_with_slab_target_and_register_gated` invokes
                // this callback exclusively while holding `self.slot` with
                // `slot.alive == true`. `context` is the rank's own context,
                // read from its live `Cuda`; `defer_host_pin`'s caller drops
                // the guard before that `Cuda`, and the guard's drop takes
                // `self.slot` and clears `alive`, so the context outlives this
                // single slab's registration.
                unsafe {
                    ember_cuda::with_context_on_this_thread(context, || prepared.register_mapped())
                }
                .and_then(|pinned| pinned)
            },
        );
    }

    #[cfg(test)]
    fn run_with_slab_target(
        self,
        warm_ended: impl FnOnce() -> bool,
        host: impl FnOnce() -> ember_core::engram::resident::HostMemory,
        slab_target_bytes: u64,
    ) {
        let context = self.context;
        self.run_with_slab_target_and_register_gated(
            warm_ended,
            host,
            slab_target_bytes,
            None,
            |prepared| {
                let _reg_guard = HOST_PIN_REGISTER_LOCK
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                // SAFETY: `run_with_slab_target_and_register_gated` invokes
                // this callback exclusively while holding `self.slot` with
                // `slot.alive == true`. `context` is the rank's own context,
                // read from its live `Cuda`; `defer_host_pin`'s caller drops
                // the guard before that `Cuda`, and the guard's drop takes
                // `self.slot` and clears `alive`, so the context outlives this
                // single slab's registration.
                unsafe {
                    ember_cuda::with_context_on_this_thread(context, || prepared.register_mapped())
                }
                .and_then(|pinned| pinned)
            },
        );
    }

    #[cfg(test)]
    fn run_with_slab_target_and_register<F>(
        self,
        warm_ended: impl FnOnce() -> bool,
        host: impl FnOnce() -> ember_core::engram::resident::HostMemory,
        slab_target_bytes: u64,
        register: F,
    ) where
        F: FnMut(ember_cuda::PreparedHostSlab) -> Result<ember_cuda::Pinned>,
    {
        self.run_with_slab_target_and_register_gated(
            warm_ended,
            host,
            slab_target_bytes,
            None,
            register,
        );
    }

    fn run_with_slab_target_and_register_gated<F>(
        self,
        warm_ended: impl FnOnce() -> bool,
        host: impl FnOnce() -> ember_core::engram::resident::HostMemory,
        slab_target_bytes: u64,
        gate: Option<&HostPinPaceGate>,
        mut register: F,
    ) where
        F: FnMut(ember_cuda::PreparedHostSlab) -> Result<ember_cuda::Pinned>,
    {
        let warm_timed_out = !warm_ended();
        let slot_cancelled = || {
            !self
                .slot
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .alive
                || super::shutdown::requested()
        };
        if slot_cancelled() || gate.is_some_and(|g| !g.wait_until_permitted(slot_cancelled)) {
            let mut slot = self.slot.lock().unwrap_or_else(PoisonError::into_inner);
            if slot.alive && !super::shutdown::requested() {
                slot.in_progress.clear();
                slot.pending = None;
            }
            return;
        }
        let profile_epoch = crate::session::seed_profile::epoch_if_enabled();
        let started = Instant::now();
        let bytes = self.bytes;
        if let Err(err) = host_pin_room(bytes as u64, host()) {
            let took = started.elapsed();
            let mut slot = self.slot.lock().unwrap_or_else(PoisonError::into_inner);
            if !slot.alive || super::shutdown::requested() {
                return;
            }
            slot.pending = None;
            slot.landed = Some(LandedPin {
                pinned: Err(err),
                took,
                warm_timed_out,
            });
            drop(slot);
            if let Some(epoch) = profile_epoch {
                serve_out!(
                    "[ graph-seed-peer ] rank={} stage=pin_job bytes={bytes} ok=false start_us={} wall_us={}",
                    self.rank, (started - epoch).as_micros(), took.as_micros()
                );
            }
            return;
        }

        let (rows_per_slab, slab_counts) = host_slab_plan_with_stride(
            self.rows,
            self.row_bytes,
            slab_target_bytes,
            self.slab_stride,
        );
        let mut planned_slabs = Vec::with_capacity(slab_counts.len());
        let mut overflow_err: Option<anyhow::Error> = None;
        for slab_rows in slab_counts {
            match slab_rows
                .checked_mul(self.row_bytes)
                .and_then(|n| usize::try_from(n).ok())
            {
                Some(slab_bytes) => planned_slabs.push((slab_rows, slab_bytes)),
                None => {
                    overflow_err = Some(anyhow::anyhow!(
                        "overflow host slab {slab_rows} x {} B overflows usize",
                        self.row_bytes
                    ));
                    break;
                }
            }
        }

        let mut failure: Option<anyhow::Error> = None;
        let mut aborted = false;
        let mut registered_count = 0usize;

        let mut register_one =
            |slab_rows: u64, prepared: ember_cuda::PreparedHostSlab| -> Result<bool> {
                let _reg_permit = match gate {
                    Some(g) => match g.acquire_slab_permit(slot_cancelled) {
                        Some(permit) => Some(permit),
                        None => {
                            drop(prepared);
                            return Ok(false);
                        }
                    },
                    None => None,
                };
                let mut slot = self.slot.lock().unwrap_or_else(PoisonError::into_inner);
                if !slot.alive || super::shutdown::requested() {
                    drop(slot);
                    drop(prepared);
                    return Ok(false);
                }
                match register(prepared) {
                    Ok(pinned) => {
                        slot.in_progress.push((slab_rows, pinned));
                        registered_count += 1;
                        Ok(true)
                    }
                    Err(err) => {
                        // Drop any earlier slabs while `slot.alive` holds the rank
                        // context alive so no CUDA unregister runs after teardown.
                        slot.in_progress.clear();
                        Err(err)
                    }
                }
            };

        if planned_slabs.len() <= 1 {
            for &(slab_rows, slab_bytes) in &planned_slabs {
                // Allocate + NUMA-first-touch outside the slot mutex and outside
                // the CUDA context lock. Hold any un-urgent slab permit only
                // around slab allocation so registration re-checks the gate.
                let prepared = {
                    let _prep_permit = match gate {
                        Some(g) => match g.acquire_slab_permit(slot_cancelled) {
                            Some(permit) => Some(permit),
                            None => {
                                aborted = true;
                                break;
                            }
                        },
                        None => None,
                    };
                    match ember_cuda::PreparedHostSlab::allocate_thp(slab_bytes) {
                        Ok(prepared) => prepared,
                        Err(err) => {
                            failure = Some(err);
                            break;
                        }
                    }
                };
                match register_one(slab_rows, prepared) {
                    Ok(true) => {}
                    Ok(false) => {
                        aborted = true;
                        break;
                    }
                    Err(err) => {
                        failure = Some(err);
                        break;
                    }
                }
            }
        } else {
            let slab_lens: Vec<usize> = planned_slabs.iter().map(|&(_, len)| len).collect();
            let cancel = AtomicBool::new(false);
            let rank = self.rank;
            let slot_for_prod = Arc::clone(&self.slot);
            std::thread::scope(|scope| {
                // Declare `(tx, rx)` inside `scope` so `rx` always drops before
                // `scope` joins the producer thread (including on early break or
                // unwind), unblocking any in-flight `tx.send` immediately.
                let (tx, rx) =
                    std::sync::mpsc::sync_channel::<Result<(u64, ember_cuda::PreparedHostSlab)>>(0);
                let cancel_ref = &cancel;
                let planned_ref = &planned_slabs;
                let spawned = std::thread::Builder::new()
                    .name(format!("ember-overflow-prep-{rank}"))
                    .spawn_scoped(scope, move || {
                        let prod_cancelled = || {
                            cancel_ref.load(Ordering::Acquire)
                                || super::shutdown::requested()
                                || !slot_for_prod
                                    .lock()
                                    .unwrap_or_else(PoisonError::into_inner)
                                    .alive
                        };
                        if gate.is_some_and(|g| !g.wait_until_permitted(prod_cancelled)) {
                            return;
                        }
                        let mut batch = ember_cuda::ReservedThpBatch::new(&slab_lens);
                        for &(slab_rows, _) in planned_ref {
                            // Release `_prep_permit` before blocking in
                            // `tx.send` so consumer `register_one` can never
                            // wait on a permit held across the rendezvous.
                            let prepared = {
                                let _prep_permit = match gate {
                                    Some(g) => match g.acquire_slab_permit(prod_cancelled) {
                                        Some(permit) => Some(permit),
                                        None => return,
                                    },
                                    None => None,
                                };
                                if prod_cancelled() {
                                    return;
                                }
                                batch.prepare_next()
                            };
                            let Some(prepared) = prepared else {
                                return;
                            };
                            let msg = prepared.map(|slab| (slab_rows, slab));
                            let is_err = msg.is_err();
                            if tx.send(msg).is_err() || is_err {
                                return;
                            }
                        }
                    });
                if spawned.is_ok() {
                    for item in &rx {
                        let (slab_rows, prepared) = match item {
                            Ok(pair) => pair,
                            Err(err) => {
                                failure = Some(err);
                                cancel.store(true, Ordering::Release);
                                if let Some(g) = gate {
                                    g.notify_all();
                                }
                                break;
                            }
                        };
                        match register_one(slab_rows, prepared) {
                            Ok(true) => {}
                            Ok(false) => {
                                aborted = true;
                                cancel.store(true, Ordering::Release);
                                if let Some(g) = gate {
                                    g.notify_all();
                                }
                                break;
                            }
                            Err(err) => {
                                failure = Some(err);
                                cancel.store(true, Ordering::Release);
                                if let Some(g) = gate {
                                    g.notify_all();
                                }
                                break;
                            }
                        }
                    }
                } else {
                    // Thread-limit fallback: run the single-reservation THP batch
                    // synchronously on the current thread instead of panicking.
                    drop(rx);
                    if gate.is_some_and(|g| !g.wait_until_permitted(slot_cancelled)) {
                        aborted = true;
                    } else {
                        let mut batch = ember_cuda::ReservedThpBatch::new(
                            &planned_slabs
                                .iter()
                                .map(|&(_, len)| len)
                                .collect::<Vec<_>>(),
                        );
                        for &(slab_rows, _) in &planned_slabs {
                            let prepared = {
                                let _prep_permit = match gate {
                                    Some(g) => match g.acquire_slab_permit(slot_cancelled) {
                                        Some(permit) => Some(permit),
                                        None => {
                                            aborted = true;
                                            break;
                                        }
                                    },
                                    None => None,
                                };
                                batch.prepare_next()
                            };
                            let Some(prepared) = prepared else {
                                break;
                            };
                            let prepared = match prepared {
                                Ok(prepared) => prepared,
                                Err(err) => {
                                    failure = Some(err);
                                    break;
                                }
                            };
                            match register_one(slab_rows, prepared) {
                                Ok(true) => {}
                                Ok(false) => {
                                    aborted = true;
                                    break;
                                }
                                Err(err) => {
                                    failure = Some(err);
                                    break;
                                }
                            }
                        }
                    }
                }
            });
        }

        if aborted {
            let mut slot = self.slot.lock().unwrap_or_else(PoisonError::into_inner);
            if slot.alive && !super::shutdown::requested() {
                slot.in_progress.clear();
                slot.pending = None;
            }
            return;
        }
        if failure.is_none() {
            failure = overflow_err;
        }
        if failure.is_none() && registered_count != planned_slabs.len() {
            return;
        }

        let took = started.elapsed();
        let mut slot = self.slot.lock().unwrap_or_else(PoisonError::into_inner);
        if !slot.alive || super::shutdown::requested() {
            return;
        }
        let result = match failure {
            Some(err) => {
                slot.in_progress.clear();
                Err(err)
            }
            None => {
                let slabs = std::mem::take(&mut slot.in_progress);
                Ok(LandedHostSlabs {
                    rows_per_slab: rows_per_slab.max(1),
                    slabs,
                    #[cfg(test)]
                    _leak_witness: None,
                })
            }
        };
        let ok = result.is_ok();
        slot.pending = None;
        slot.landed = Some(LandedPin {
            pinned: result,
            took,
            warm_timed_out,
        });
        drop(slot);
        if let Some(epoch) = profile_epoch {
            // The worker interval, not its later adoption on the dispatch thread.
            serve_out!(
                "[ graph-seed-peer ] rank={} stage=pin_job bytes={bytes} ok={ok} start_us={} wall_us={}",
                self.rank, (started - epoch).as_micros(), took.as_micros()
            );
        }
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

/// Device VRAM held back during auto-clamped KV-plane mapping so the automatic
/// [`SnapshotOverflow`] device buffer is not starved to a single row when
/// `map_boot_cache_planes` and `finalize_boot_cache_state` apply the same free
/// margin.
///
/// Bounded to at most 10% of post-margin free VRAM (`(free - base_margin) / 10`)
/// so tight-VRAM cards always preserve >=90% of free VRAM for KV pages while
/// roomy cards reserve all `DEFAULT_SNAPSHOT_OVERFLOW_ROWS` (~742 MiB on DSV41).
pub(crate) fn overflow_device_reserve_bytes(
    want_overflow: bool,
    row_bytes: Option<u64>,
    free_vram: Option<u64>,
    base_margin: u64,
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
    let wanted = DEFAULT_SNAPSHOT_OVERFLOW_ROWS.saturating_mul(stride);
    wanted.min(cap)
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
    /// The host rows' pinned slab allocations (`PORTABLE | DEVICEMAP`).
    /// Single-buffer boots store one slab; chunked deferred pins store uniform
    /// slabs of `host_slab_rows` rows (with a possible shorter final slab).
    host_slabs: Vec<HostSlab>,
    /// Row stride per non-final host slab for O(1) `(slab_idx, in_slab)` lookup.
    host_slab_rows: u64,
    /// CPU test model base address when `attach_host_va` is used without
    /// real pinned slabs.
    host_va_model: Option<u64>,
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
    /// `(virtual_prefix_slot, physical_snapshot_slot)` already materialized
    /// into the state pool and stream-synced before `agree_step` during a
    /// dual-mode narrow join so `restage_owner_lane_for_narrow` rewrites
    /// `staged.prefix_slot` without issuing a second async H2D write while
    /// peer ranks are concurrently P2P-reading `physical_snapshot_slot`.
    materialized_restore: Option<(i64, i64)>,
    /// Reusable full-tier scan bitsets avoiding per-call heap allocations at
    /// C1024 (`10,256` rows) and C2048 (`20,496` rows).
    scan_scratch: OverflowScratch,
    /// Mutation-epoch-synced overflow occupancy and hot-ring summary over
    /// `Serving::cached`.
    sync_cache: OverflowSyncCache,
    /// Non-blocking completion tracker for asynchronous overflow writes
    /// (`RowAt::Overflow(slot) <- RowAt::Pool(...)`) so cross-rank Wide P2P
    /// hydration never reads an in-flight write before the owner's stream lands
    /// the bytes.
    write_tracker: std::cell::RefCell<OverflowWriteTracker>,
    #[cfg(test)]
    pub(in crate::serve) leak_witness: Option<std::rc::Rc<()>>,
}

/// Non-blocking stream-completion tracker for asynchronous overflow writes.
#[derive(Default)]
struct OverflowWriteTracker {
    /// Timing-disabled CUDA event pre-created at boot (`None` on CPU tests or
    /// if event creation failed).
    write_event: Option<u64>,
    /// True iff `write_event` was successfully recorded on the owner's serving
    /// stream AFTER the most recent async overflow write.
    event_armed: bool,
    /// Virtual slots whose asynchronous overflow write is not yet proven
    /// complete. Suppressed from cross-rank publication until cleared.
    unsettled: std::collections::HashSet<i64>,
    /// Monotonic epoch bumped whenever unsettled writes settle (or deferred
    /// host slabs are adopted), invalidating `WideParkedSyncSig` without
    /// rehashing `DualModeDigestCache`.
    settled_epoch: u64,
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
            host_slabs: Vec::new(),
            host_slab_rows: 0,
            host_va_model: None,
            deferred: None,
            no_scratch_stores: 0,
            demotions: 0,
            host_demotions: 0,
            restores_exact: 0,
            restores_reply: 0,
            host_restores: 0,
            evicted_exact: 0,
            scratch_admissions: 0,
            materialized_restore: None,
            scan_scratch: OverflowScratch::default(),
            sync_cache: OverflowSyncCache::default(),
            write_tracker: std::cell::RefCell::new(OverflowWriteTracker::default()),
            #[cfg(test)]
            leak_witness: None,
        })
    }

    /// Extend the tier with `host_rows` pinned host rows above its device
    /// rows. Refused like [`Self::new`] when their bytes or the top virtual
    /// id overflow.
    pub(crate) fn with_host_rows(mut self, host_rows: i64) -> Result<Self> {
        (self.rows, self.host_bytes) = self.host_extent(host_rows)?;
        self.host_rows = host_rows.max(0);
        self.sync_cache.invalidate();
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

    /// Validate adding `additional_rows` pinned host rows above the tier's
    /// current `device_rows + host_rows`, returning `(new_total_rows,
    /// additional_host_bytes)`.
    fn additional_host_extent(&self, additional_rows: i64) -> Result<(i64, u64)> {
        let add = additional_rows.max(0);
        let row_bytes = self.row_bytes;
        let add_bytes = (add as u64)
            .checked_mul(row_bytes)
            .filter(|&bytes| usize::try_from(bytes).is_ok())
            .with_context(|| {
                format!(
                    "the overflow tier: {add} additional host row(s) of {row_bytes} B overflow the host size"
                )
            })?;
        let new_host_rows = self
            .host_rows
            .checked_add(add)
            .context("the overflow tier's total host rows overflow i64")?;
        let (rows, _) = self.host_extent(new_host_rows)?;
        Ok((rows, add_bytes))
    }

    /// Grow a tier that has served on its device rows alone by `host_rows`
    /// pinned host rows in `pinned`: the deferred pin of
    /// `EMBER_ENGRAM_PLACEMENT=cards`. Safe between waves because no id above
    /// the device rows existed until now: every virtual id a cache entry,
    /// reservation or copy holds came from `free_overflow_row`, which grants
    /// only ids up to `base + rows`. Refused, leaving the tier as it was, when
    /// the tier already has host rows, when their bytes or ids overflow, or
    /// when `pinned` is short of them or has no device alias.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn adopt_host_rows(
        &mut self,
        host_rows: i64,
        pinned: ember_cuda::Pinned,
    ) -> Result<()> {
        anyhow::ensure!(
            self.host_rows == 0 && self.host_slabs.is_empty(),
            "the overflow tier already has {} host row(s)",
            self.host_rows
        );
        let rows_u64 = u64::try_from(host_rows.max(0)).unwrap_or(0);
        self.adopt_host_slabs(host_rows, rows_u64.max(1), vec![(rows_u64, pinned)])
    }

    /// Grow a tier by `host_rows` pinned host rows partitioned across `slabs`
    /// (each carrying up to `rows_per_slab` rows).
    ///
    /// Supports both initial attachment (`self.host_rows == 0`) and appending
    /// deferred post-Engram slabs onto uniform-stride boot-seed host slabs
    /// (`self.host_rows > 0`, where every existing slab carries exactly
    /// `self.host_slab_rows` rows and `rows_per_slab == self.host_slab_rows`).
    /// Leaves the tier unchanged on any validation error.
    pub(crate) fn adopt_host_slabs(
        &mut self,
        host_rows: i64,
        rows_per_slab: u64,
        slabs: Vec<(u64, ember_cuda::Pinned)>,
    ) -> Result<()> {
        let add_rows = host_rows.max(0);
        if self.host_rows == 0 && self.host_slabs.is_empty() {
            let kept = (self.rows, self.host_bytes);
            (self.rows, self.host_bytes) = self.host_extent(add_rows)?;
            self.host_rows = add_rows;
            if let Err(error) = self.attach_host_slabs(rows_per_slab, slabs) {
                (self.rows, self.host_bytes) = kept;
                self.host_rows = 0;
                return Err(error);
            }
            self.sync_cache.invalidate();
            let tracker = self.write_tracker.get_mut();
            tracker.settled_epoch = tracker.settled_epoch.wrapping_add(1);
            return Ok(());
        }
        anyhow::ensure!(
            self.host_va_model.is_none() && !self.host_slabs.is_empty() && self.host_slab_rows > 0,
            "the overflow tier already has {} host row(s) without appendable slabs",
            self.host_rows
        );
        anyhow::ensure!(
            rows_per_slab == self.host_slab_rows
                || (slabs.len() == 1 && slabs[0].0 <= self.host_slab_rows),
            "appended host slabs stride {rows_per_slab} disagrees with existing stride {}",
            self.host_slab_rows
        );
        anyhow::ensure!(
            self.host_slabs
                .iter()
                .all(|slab| slab.rows == self.host_slab_rows),
            "cannot append host slabs after a non-full trailing slab (stride {})",
            self.host_slab_rows
        );
        let new_host_rows = self
            .host_rows
            .checked_add(add_rows)
            .context("the overflow tier's total host rows overflow i64")?;
        let (new_total_rows, new_host_bytes) = self.host_extent(new_host_rows)?;
        let built = self.validate_host_slabs(
            u64::try_from(add_rows).unwrap_or(0),
            self.host_slab_rows,
            slabs,
        )?;
        self.host_slabs.extend(built);
        self.host_rows = new_host_rows;
        self.rows = new_total_rows;
        self.host_bytes = new_host_bytes;
        self.sync_cache.invalidate();
        let tracker = self.write_tracker.get_mut();
        tracker.settled_epoch = tracker.settled_epoch.wrapping_add(1);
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

    /// Return the carved physical transfer row (`slot_hi + 1`) used to stage
    /// stream-ordered `HtoD` / `DtoH` transfers for virtual overflow rows.
    pub(crate) fn transfer_row(&self) -> Option<i64> {
        self.scratch.first().copied()
    }

    /// Whether every carved transfer row is currently idle (not held by an
    /// active reply-continue store).
    pub(crate) fn scratch_available(&self) -> bool {
        self.scratch_free.len() == self.scratch.len()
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

    /// Attach the pre-created timing-disabled CUDA event used to track when
    /// asynchronous writes into virtual overflow rows have landed.
    pub(crate) fn attach_write_event(&mut self, event: u64) {
        self.write_tracker.get_mut().write_event = Some(event);
    }

    /// Detach the pre-created write-completion event for destruction on clean
    /// drop (returns `None` on CPU tests or after `forget_for_stop`).
    pub(crate) fn take_write_event(&mut self) -> Option<u64> {
        let tracker = self.write_tracker.get_mut();
        tracker.event_armed = false;
        tracker.write_event.take()
    }

    /// Leak device/pinned-host backing allocations and deferred host-pin
    /// handles on fast process stop or runtime world abort so an in-flight
    /// peer `cuMemcpyHtoDAsync` or BAR1 P2P copy can never read freed memory
    /// before `_exit`.
    pub(crate) fn forget_for_stop(mut self) {
        if let Some(buf) = self.buf.take() {
            // `DeviceBuffer` only implements `Drop` when `--features cuda` is enabled.
            #[allow(clippy::forget_non_drop)]
            std::mem::forget(buf);
        }
        let slabs = std::mem::take(&mut self.host_slabs);
        std::mem::forget(slabs);
        let tracker = self.write_tracker.get_mut();
        tracker.event_armed = false;
        tracker.write_event = None;
        std::mem::forget(self);
    }

    /// Mark virtual `slot` unsettled immediately after enqueueing an
    /// asynchronous device/host overflow write on `stream`, and re-record the
    /// shared timing-disabled completion event behind it. Fails closed
    /// (`event_armed = false`) if no event was attached or `event_record` fails.
    fn record_async_write(&self, slot: i64, cuda: &ember_cuda::Cuda, stream: u64) {
        let mut tracker = self.write_tracker.borrow_mut();
        tracker.unsettled.insert(slot);
        tracker.event_armed = tracker
            .write_event
            .is_some_and(|ev| cuda.event_record(ev, stream).is_ok());
    }

    /// Non-blocking poll of the write-completion event; clears all unsettled
    /// virtual slots and bumps `settled_epoch` once the event has completed.
    /// ~1 ns fast path when `unsettled` is empty.
    pub(crate) fn poll_settled_writes(&self, cuda: Option<&ember_cuda::Cuda>) -> u64 {
        let mut tracker = self.write_tracker.borrow_mut();
        if tracker.unsettled.is_empty() {
            return tracker.settled_epoch;
        }
        if tracker.event_armed {
            if let (Some(cuda), Some(ev)) = (cuda, tracker.write_event) {
                if cuda.event_query(ev).unwrap_or(false) {
                    tracker.unsettled.clear();
                    tracker.event_armed = false;
                    tracker.settled_epoch = tracker.settled_epoch.wrapping_add(1);
                }
            }
        }
        tracker.settled_epoch
    }

    /// Called immediately after `cuStreamSynchronize(self.stream)` succeeds on
    /// the owner rank (before any newer async overflow write is enqueued),
    /// proving all prior asynchronous writes on `self.stream` have landed.
    pub(crate) fn note_stream_synced(&self) {
        let mut tracker = self.write_tracker.borrow_mut();
        if !tracker.unsettled.is_empty() {
            tracker.unsettled.clear();
            tracker.event_armed = false;
            tracker.settled_epoch = tracker.settled_epoch.wrapping_add(1);
        }
    }

    /// Whether any virtual overflow row currently awaits write completion.
    #[inline]
    pub(crate) fn has_unsettled_writes(&self) -> bool {
        !self.write_tracker.borrow().unsettled.is_empty()
    }

    /// Resolve the cross-rank Wide P2P source address for virtual overflow row
    /// `slot`, returning `None` (fail-closed) when `slot` is outside the tier,
    /// has no backing device buffer / pinned host slab (or CPU test VA model),
    /// or still has an unsettled asynchronous write in flight.
    pub(crate) fn peer_state_row_source(
        &self,
        slot: i64,
    ) -> Option<crate::dual_mode::p2p_transfer::PeerStateRowSource> {
        let (is_host, index) = self.home(slot)?;
        if self.write_tracker.borrow().unsettled.contains(&slot) {
            return None;
        }
        if is_host {
            let (host_va, _) = self.host_row_addrs(index)?;
            Some(crate::dual_mode::p2p_transfer::PeerStateRowSource::HostOverflowVa(host_va))
        } else {
            let dev_va = self.device_row_va(index)?;
            Some(crate::dual_mode::p2p_transfer::PeerStateRowSource::DeviceOverflowVa(dev_va))
        }
    }

    #[cfg(test)]
    pub(crate) fn mark_slot_unsettled_for_test(&self, slot: i64) {
        let mut tracker = self.write_tracker.borrow_mut();
        tracker.unsettled.insert(slot);
        tracker.event_armed = false;
    }

    #[cfg(test)]
    pub(crate) fn settle_writes_for_test(&self) {
        self.note_stream_synced();
    }

    /// Attach the pinned host allocation of the host rows. It must be mapped
    /// (`Pinned::new_mapped`): the park paths read a row at its device alias.
    pub(crate) fn attach_host(&mut self, pinned: ember_cuda::Pinned) -> Result<()> {
        let rows_u64 = u64::try_from(self.host_rows.max(0)).unwrap_or(0);
        self.attach_host_slabs(rows_u64.max(1), vec![(rows_u64, pinned)])
    }

    /// Validate and convert `(rows, Pinned)` slab tuples covering `want_rows`
    /// rows at uniform stride `rows_per_slab` into [`HostSlab`] descriptors.
    fn validate_host_slabs(
        &self,
        want_rows: u64,
        rows_per_slab: u64,
        slabs: Vec<(u64, ember_cuda::Pinned)>,
    ) -> Result<Vec<HostSlab>> {
        if want_rows == 0 {
            return Ok(Vec::new());
        }
        anyhow::ensure!(
            rows_per_slab > 0,
            "the overflow tier's host slab stride must be positive"
        );
        let mut built = Vec::with_capacity(slabs.len());
        let mut total_rows = 0u64;
        let last_idx = slabs.len().saturating_sub(1);
        for (idx, (rows, mut pinned)) in slabs.into_iter().enumerate() {
            let expected_ok = if idx < last_idx {
                rows == rows_per_slab
            } else {
                rows > 0 && rows <= rows_per_slab
            };
            anyhow::ensure!(
                expected_ok,
                "the overflow tier's host slab {idx} carries {rows} row(s), incompatible with stride {rows_per_slab}"
            );
            let need_bytes = rows
                .checked_mul(self.row_bytes)
                .with_context(|| format!("host slab {idx} byte length overflows u64"))?;
            anyhow::ensure!(
                pinned.len() as u64 >= need_bytes,
                "the overflow tier's pinned rows hold {} B, short of {} B",
                pinned.len(),
                need_bytes
            );
            let host_alias = pinned.device_ptr()?;
            let host_va = pinned.as_mut_ptr() as u64;
            total_rows = total_rows
                .checked_add(rows)
                .context("overflow host slab row count overflows u64")?;
            built.push(HostSlab {
                pinned,
                rows,
                host_va,
                host_alias,
            });
        }
        anyhow::ensure!(
            total_rows == want_rows,
            "the overflow tier's host slabs cover {total_rows} row(s), expected {want_rows}"
        );
        Ok(built)
    }

    /// Attach a uniform-stride set of mapped pinned host slabs covering all
    /// `self.host_rows` rows. Leaves `self` unchanged if any slab is short,
    /// lacks a device alias, or breaks the uniform stride invariant.
    pub(crate) fn attach_host_slabs(
        &mut self,
        rows_per_slab: u64,
        slabs: Vec<(u64, ember_cuda::Pinned)>,
    ) -> Result<()> {
        let want_rows = u64::try_from(self.host_rows.max(0)).unwrap_or(0);
        if want_rows == 0 {
            self.host_slabs.clear();
            self.host_slab_rows = 0;
            self.host_va_model = None;
            return Ok(());
        }
        let built = self.validate_host_slabs(want_rows, rows_per_slab, slabs)?;
        self.host_slabs = built;
        self.host_slab_rows = rows_per_slab;
        self.host_va_model = None;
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
        self.host_slabs.clear();
        self.host_slab_rows = 0;
        self.host_va_model = Some(va);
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

    /// The device address of device-tier row `index`, checked against the
    /// backing `DeviceBuffer` when attached.
    fn device_row_va(&self, index: u64) -> Option<u64> {
        let offset = index.checked_mul(self.row_bytes)?;
        let end = offset.checked_add(self.row_bytes)?;
        let fits = self
            .buf
            .as_ref()
            .is_none_or(|buf| end <= buf.byte_len() as u64);
        fits.then(|| self.va?.checked_add(offset)).flatten()
    }

    /// `(host_va, device_alias)` of host-tier row `index`, resolved in O(1)
    /// across the uniform-stride slab table (or the CPU test model when
    /// `attach_host_va` was used).
    fn host_row_addrs(&self, index: u64) -> Option<(u64, u64)> {
        if !self.host_slabs.is_empty() {
            let stride = self.host_slab_rows;
            if stride == 0 {
                return None;
            }
            let slab_idx = usize::try_from(index / stride).ok()?;
            let in_slab = index % stride;
            let slab = self.host_slabs.get(slab_idx)?;
            if in_slab >= slab.rows {
                return None;
            }
            let offset = in_slab.checked_mul(self.row_bytes)?;
            let end = offset.checked_add(self.row_bytes)?;
            if end > slab.pinned.len() as u64 {
                return None;
            }
            return Some((
                slab.host_va.checked_add(offset)?,
                slab.host_alias.checked_add(offset)?,
            ));
        }
        let base = self.host_va_model?;
        let offset = index.checked_mul(self.row_bytes)?;
        let _end = offset.checked_add(self.row_bytes)?;
        let addr = base.checked_add(offset)?;
        Some((addr, addr))
    }

    /// The device address of virtual row `slot`: inside the tier's device
    /// buffer, or a host row's device alias.
    pub(crate) fn row_va(&self, slot: i64) -> Option<u64> {
        let (host, index) = self.home(slot)?;
        if host {
            self.host_row_addrs(index).map(|(_, alias)| alias)
        } else {
            self.device_row_va(index)
        }
    }

    /// Direct read-only host byte slice for virtual host row `slot` when it is
    /// backed by this tier's pinned host slabs (`self.host_slabs`).
    ///
    /// Returns `None` for device rows, out-of-range slots, or synthetic test
    /// models that only attached a host VA without backing slabs. Callers MUST
    /// ensure any asynchronous device-to-host copy writing `slot` on the
    /// serving stream has completed on the host (e.g. via `cuEventSynchronize`)
    /// before reading the returned bytes.
    pub(crate) fn host_row_slice(&self, slot: i64) -> Option<&[u8]> {
        let (true, index) = self.home(slot)? else {
            return None;
        };
        if self.host_slabs.is_empty() || self.host_slab_rows == 0 {
            return None;
        }
        let slab_idx = usize::try_from(index / self.host_slab_rows).ok()?;
        let in_slab = index % self.host_slab_rows;
        let slab = self.host_slabs.get(slab_idx)?;
        if in_slab >= slab.rows {
            return None;
        }
        let offset = usize::try_from(in_slab.checked_mul(self.row_bytes)?).ok()?;
        let len = usize::try_from(self.row_bytes).ok()?;
        let end = offset.checked_add(len)?;
        slab.pinned.as_slice().get(offset..end)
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
                    self.host_row_addrs(index).map(|(va, _)| RowEnd::Host(va))
                } else {
                    self.device_row_va(index).map(RowEnd::Device)
                };
                end.with_context(|| format!("virtual row {slot} has no overflow row"))
            }
        }
    }
}

impl SnapshotOverflow {
    pub(super) fn reconcile_sync_before_store(
        &mut self,
        cached: &crate::serve::cache::CachedRing,
        hot_lo: i64,
        hot_hi: i64,
    ) -> Option<u64> {
        let ovf_first = self.base + 1;
        self.sync_cache
            .reconcile_promotes(
                cached,
                hot_lo,
                hot_hi,
                ovf_first,
                self.rows,
                self.device_rows,
            )
            .then(|| cached.structural_epoch())
    }

    pub(super) fn notify_push_front(
        &mut self,
        cached: &crate::serve::cache::CachedRing,
        hot_lo: i64,
        hot_hi: i64,
        pre_epoch: u64,
        parent_was_reply: Option<(i64, Option<i64>)>,
    ) {
        let ovf_first = self.base + 1;
        self.sync_cache.on_push_front(
            cached,
            hot_lo,
            hot_hi,
            ovf_first,
            self.rows,
            self.device_rows,
            pre_epoch,
            parent_was_reply,
        );
    }
}

#[cfg(test)]
thread_local! {
    pub(super) static OVERFLOW_VICTIM_RESCANS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

impl Serving {
    #[cfg(test)]
    pub(crate) fn invalidate_overflow_sync_cache(&mut self) {
        if let Some(tier) = self.overflow.as_mut() {
            tier.sync_cache.invalidate();
        }
    }

    #[cfg(test)]
    pub(crate) fn overflow_sync_is_occupancy_synced(&self) -> bool {
        let Some(tier) = self.overflow.as_ref() else {
            return false;
        };
        tier.sync_cache.is_occupancy_synced(
            &self.cached,
            self.slot_lo,
            self.slot_hi,
            tier.base + 1,
            tier.rows,
            tier.device_rows,
        )
    }

    #[cfg(test)]
    pub(crate) fn overflow_sync_hot_parent_bitsets(&self) -> Option<(Vec<u64>, Vec<u64>)> {
        let tier = self.overflow.as_ref()?;
        Some((
            tier.sync_cache.hot_parents.clone(),
            tier.sync_cache.hot_exact_parents.clone(),
        ))
    }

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
        .with_context(|| format!("copying state row {src:?} into {dst:?}"))?;
        if let RowAt::Overflow(slot) = dst {
            tier.record_async_write(slot, cuda, self.stream);
        }
        Ok(())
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
        if tier.sync_cache.is_occupancy_synced(
            &self.cached,
            self.slot_lo,
            self.slot_hi,
            first,
            tier.rows,
            tier.device_rows,
        ) {
            return first_clear_excluding_reserved(
                &tier.sync_cache.ovf_occupied,
                0,
                rows,
                first,
                &self.reserved_snapshots,
            )
            .map(|idx| first + idx as i64);
        }
        let mut bits = OverflowBitset::new(rows);
        self.fill_overflow_bitset(bits.words_mut(), first, tier.rows as u64, true);
        bits.first_clear(rows).map(|idx| first + idx as i64)
    }

    /// Late parent bits can only remove candidates. If the reverse-pass
    /// winner is still a leaf in the completed bitmap, no other candidate
    /// can beat it. Only a disqualified winner requires a second pass.
    fn find_overflow_victim_in(
        cached: &crate::serve::cache::CachedRing,
        parents: &[u64],
        rows_u64: u64,
        first: i64,
        allow_hit_exact: bool,
        prefer_non_hit: bool,
        provisional: Option<usize>,
    ) -> Option<usize> {
        let index = provisional?;
        if !bit_contains(parents, (cached[index].slot - first) as usize) {
            return Some(index);
        }
        #[cfg(test)]
        OVERFLOW_VICTIM_RESCANS.with(|n| n.set(n.get() + 1));
        let (front, back) = cached.as_slices();
        let front_len = front.len();
        if !allow_hit_exact || !prefer_non_hit {
            let mut best: Option<(usize, (bool, u64, u64, i64))> = None;
            let mut visit = |index: usize, entry: &CachedPrefix| {
                let rel = entry.slot.wrapping_sub(first) as u64;
                if rel >= rows_u64 || entry.in_use {
                    return;
                }
                let key = (
                    entry.is_shared_or_forked(),
                    entry.last_used,
                    entry.seq,
                    entry.slot,
                );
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
                    // Intentional policy for `reply_row`: skip storing a decode-end
                    // reply snapshot (`no_free_row`) rather than displacing a hot
                    // hit, reused, or shared/forked exact checkpoint.
                    entry.is_reply()
                        || (entry.shared_readers == 0
                            && !entry.was_hit()
                            && !entry.is_reused()
                            && !entry.is_shared_or_forked())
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
            let mut best_unhit_exact: Option<(usize, (u64, u64, i64))> = None;
            let mut best_reply: Option<(usize, (u64, u64, i64))> = None;
            let mut best_hit_exact: Option<(usize, (bool, u64, u64, i64))> = None;
            let mut visit = |index: usize, entry: &CachedPrefix| {
                let rel = entry.slot.wrapping_sub(first) as u64;
                if rel >= rows_u64 || entry.in_use {
                    return;
                }
                let key = (entry.last_used, entry.seq, entry.slot);
                if bit_contains(parents, rel as usize) {
                    return;
                }
                if !entry.is_reply()
                    && entry.shared_readers == 0
                    && !entry.was_hit()
                    && !entry.is_reused()
                    && !entry.is_shared_or_forked()
                {
                    if best_unhit_exact.is_none_or(|(_, best_key)| key < best_key) {
                        best_unhit_exact = Some((index, key));
                    }
                } else if entry.is_reply() {
                    if best_reply.is_none_or(|(_, best_key)| key < best_key) {
                        best_reply = Some((index, key));
                    }
                } else if entry.shared_readers == 0 {
                    let hit_key = (
                        entry.is_shared_or_forked(),
                        entry.last_used,
                        entry.seq,
                        entry.slot,
                    );
                    if best_hit_exact.is_none_or(|(_, best_key)| hit_key < best_key) {
                        best_hit_exact = Some((index, hit_key));
                    }
                }
            };
            for (i, entry) in front.iter().enumerate() {
                visit(i, entry);
            }
            for (i, entry) in back.iter().enumerate() {
                visit(front_len + i, entry);
            }
            best_unhit_exact
                .map(|(index, _)| index)
                .or_else(|| best_reply.map(|(index, _)| index))
                .or_else(|| best_hit_exact.map(|(index, _)| index))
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
            if self
                .overflow
                .as_ref()
                .is_some_and(|tier| tier.deferred.is_some())
            {
                raise_host_pin_pressure(HostPinPressure::Critical);
            }
            Some(victim)
        };

        if !has_duplicate_ovf && !self.reserved_snapshots.contains(&victim_slot) {
            Some((victim_slot, removed_idx))
        } else {
            self.free_overflow_row().map(|slot| (slot, removed_idx))
        }
    }

    /// Merge one idle linear interior checkpoint in `[lo..=hi]` into its sole
    /// exact child, keeping every page and every leaf intact with zero device
    /// or host copy. Returns the freed slot when no duplicate entry still holds
    /// it.
    fn merge_interior_for_room(
        &mut self,
        lo: i64,
        hi: i64,
        mut usable: impl FnMut(i64) -> bool,
        options: crate::serve::cache::InteriorReclaimOptions,
        cause: &'static str,
    ) -> Option<i64> {
        let mut released = Vec::new();
        let freed = crate::serve::cache::reclaim_interior_row_with(
            &mut self.cached,
            lo,
            hi,
            &self.reserved_snapshots,
            &mut usable,
            options,
            &mut released,
        )?;
        self.note_row_releases(&released);
        self.clear_released_entries_caused(released, cause);
        self.prefix_hook.invalidated(1);
        (!self.reserved_snapshots.contains(&freed)
            && !self.cached.iter().any(|entry| entry.slot == freed))
        .then_some(freed)
    }

    /// A virtual row for a reply leaf: a free one, else a merged never-hit
    /// private non-root interior in the tier, else the least-recently used row
    /// the tier may give a reply (a reply leaf or a never-hit, un-reused,
    /// private demoted exact leaf). A reply never takes a package row and never
    /// displaces an exact checkpoint that has been hit (docs/1049 §3), reused,
    /// shared/forked, a chain head, or a branch root; a demoted private exact
    /// leaf or never-hit private interior with no reuse is dead weight the
    /// reply may reclaim.
    ///
    /// A reverse pass selects a provisional leaf; a forward pass is needed
    /// only when a later child marks that winner as a parent.
    #[cfg(test)]
    pub(crate) fn overflow_reply_row(&mut self, parent: Option<i64>) -> Option<i64> {
        self.overflow_reply_row_with_pending(parent, 0)
    }

    pub(crate) fn overflow_reply_row_with_pending(
        &mut self,
        parent: Option<i64>,
        pending: u64,
    ) -> Option<i64> {
        let prefer_host = !self.deterministic
            && self
                .reply_continue_gate
                .prefers_host_overflow_with_pending(pending);
        let (rows, device_rows, has_host_rows, rows_u64, device_rows_u64, first, synced) = {
            let tier = self.overflow.as_ref()?;
            let rows = usize::try_from(tier.rows).ok()?;
            let device_rows = usize::try_from(tier.device_rows).ok()?;
            let first = tier.base + 1;
            let synced = tier.sync_cache.is_occupancy_synced(
                &self.cached,
                self.slot_lo,
                self.slot_hi,
                first,
                tier.rows,
                tier.device_rows,
            );
            (
                rows,
                device_rows,
                tier.host_rows > 0,
                tier.rows as u64,
                tier.device_rows as u64,
                first,
                synced,
            )
        };

        // O(words) fast path when the epoch-synced occupancy bitset already
        // proves a free virtual row exists: skips the full `self.cached` scan
        // and all 4 victim-selection bitset builds.
        if synced {
            let tier = self.overflow.as_ref()?;
            let free_idx = if has_host_rows && prefer_host {
                first_clear_excluding_reserved(
                    &tier.sync_cache.ovf_occupied,
                    device_rows,
                    rows,
                    first,
                    &self.reserved_snapshots,
                )
                .or_else(|| {
                    first_clear_excluding_reserved(
                        &tier.sync_cache.ovf_occupied,
                        0,
                        device_rows,
                        first,
                        &self.reserved_snapshots,
                    )
                })
            } else {
                first_clear_excluding_reserved(
                    &tier.sync_cache.ovf_occupied,
                    0,
                    rows,
                    first,
                    &self.reserved_snapshots,
                )
            };
            if let Some(idx) = free_idx {
                return Some(first + idx as i64);
            }
        }

        let hot_lo = self.slot_lo;
        let hot_hi = self.slot_hi;
        let hot_span = hot_hi
            .checked_sub(hot_lo)
            .and_then(|d| d.checked_add(1))
            .and_then(|s| usize::try_from(s).ok())
            .unwrap_or(0);
        let hot_span_u64 = hot_span as u64;
        let ovf_words = rows.div_ceil(64);
        let hot_words = hot_span.div_ceil(64);

        let (free_idx, has_unhit_interior, has_duplicate_ovf, victim) = {
            let cached = &self.cached;
            let reserved = &self.reserved_snapshots;
            let tier = self.overflow.as_mut()?;
            let tier_rows = tier.rows;
            let tier_device_rows = tier.device_rows;
            tier.scan_scratch.prepare_reply(ovf_words);

            // The prospective parent already backs the new child's pages. If
            // it was demoted while this lane decoded, it must not fund its own
            // child as a never-hit leaf, even before the link is installed.
            if let Some(rel) = parent
                .map(|slot| slot.wrapping_sub(first) as u64)
                .filter(|&rel| rel < rows_u64)
            {
                bit_set(&mut tier.scan_scratch.parents, rel as usize);
            }
            let mut has_duplicate_ovf = synced && tier.sync_cache.has_duplicate_ovf;
            let mut best: Option<(usize, (bool, u64, u64, i64))> = None;

            {
                let (front, back) = cached.as_slices();
                let front_len = front.len();
                if synced {
                    let par_words = tier.scan_scratch.parents.as_mut_slice();
                    let ex_par_words = tier.scan_scratch.exact_parents.as_mut_slice();
                    let unhit_words = tier.scan_scratch.unhit_mergeable_exact.as_mut_slice();
                    let mut visit_full = |index: usize, entry: &CachedPrefix| {
                        let (entry_parent, is_reply) = match entry.link {
                            Some(link) => (link.parent, link.reply),
                            None => (None, false),
                        };
                        if let Some(entry_parent) = entry_parent {
                            let prel = entry_parent.wrapping_sub(first) as u64;
                            if prel < rows_u64 {
                                let pi = prel as usize;
                                bit_set(par_words, pi);
                                if !is_reply {
                                    bit_set(ex_par_words, pi);
                                }
                            }
                        }
                        let rel = entry.slot.wrapping_sub(first) as u64;
                        if rel < rows_u64 {
                            let oi = rel as usize;
                            if !entry.in_use {
                                if !is_reply
                                    && entry_parent.is_some()
                                    && entry.shared_readers == 0
                                    && !entry.row_reuse_inflight
                                    && !entry.poisoned
                                    && entry.lease.is_some()
                                    && !entry.was_hit()
                                    && !entry.is_shared_or_forked()
                                    && Some(entry.slot) != parent
                                {
                                    bit_set(unhit_words, oi);
                                }
                                let key = (
                                    entry.is_shared_or_forked(),
                                    entry.last_used,
                                    entry.seq,
                                    entry.slot,
                                );
                                if best.is_none_or(|(_, best_key)| key <= best_key)
                                    && (is_reply
                                        || (entry.shared_readers == 0
                                            && !entry.was_hit()
                                            && !entry.is_reused()
                                            && !entry.is_shared_or_forked()))
                                    && !bit_contains(par_words, oi)
                                {
                                    best = Some((index, key));
                                }
                            }
                        }
                    };
                    for (i, entry) in back.iter().enumerate().rev() {
                        visit_full(front_len + i, entry);
                    }
                    for (i, entry) in front.iter().enumerate().rev() {
                        visit_full(i, entry);
                    }
                } else {
                    tier.sync_cache
                        .prepare_rebuild(ovf_words, hot_words, cached.len());
                    let par_words = tier.scan_scratch.parents.as_mut_slice();
                    let ex_par_words = tier.scan_scratch.exact_parents.as_mut_slice();
                    let unhit_words = tier.scan_scratch.unhit_mergeable_exact.as_mut_slice();
                    let sync_cache = &mut tier.sync_cache;
                    let mut visit = |index: usize, entry: &CachedPrefix| {
                        let (entry_parent, is_reply) = match entry.link {
                            Some(link) => (link.parent, link.reply),
                            None => (None, false),
                        };
                        if entry_parent.is_none()
                            && entry.is_head()
                            && sync_cache.known_head_len < sync_cache.known_heads.len()
                        {
                            sync_cache.known_heads[sync_cache.known_head_len] = entry.slot;
                            sync_cache.known_head_len += 1;
                        }
                        if let Some(entry_parent) = entry_parent {
                            let prel = entry_parent.wrapping_sub(first) as u64;
                            if prel < rows_u64 {
                                let pi = prel as usize;
                                bit_set(par_words, pi);
                                if !is_reply {
                                    bit_set(ex_par_words, pi);
                                }
                            } else {
                                let ph = entry_parent.wrapping_sub(hot_lo) as u64;
                                if ph < hot_span_u64 {
                                    let pi = ph as usize;
                                    bit_set(&mut sync_cache.hot_parents, pi);
                                    if !is_reply {
                                        bit_set(&mut sync_cache.hot_exact_parents, pi);
                                    }
                                }
                            }
                        }
                        let rel = entry.slot.wrapping_sub(first) as u64;
                        if rel < rows_u64 {
                            let oi = rel as usize;
                            if bit_test_and_set(&mut sync_cache.ovf_occupied, oi) {
                                has_duplicate_ovf = true;
                                sync_cache.has_duplicate_ovf = true;
                            } else {
                                sync_cache.ovf_resident_total += 1;
                                if rel >= device_rows_u64 {
                                    sync_cache.ovf_resident_host += 1;
                                }
                            }
                            if is_reply {
                                sync_cache.ovf_resident_replies += 1;
                            }
                            if !entry.in_use {
                                if !is_reply
                                    && entry_parent.is_some()
                                    && entry.shared_readers == 0
                                    && !entry.row_reuse_inflight
                                    && !entry.poisoned
                                    && entry.lease.is_some()
                                    && !entry.was_hit()
                                    && !entry.is_shared_or_forked()
                                    && Some(entry.slot) != parent
                                {
                                    bit_set(unhit_words, oi);
                                }
                                let key = (
                                    entry.is_shared_or_forked(),
                                    entry.last_used,
                                    entry.seq,
                                    entry.slot,
                                );
                                // Same policy as `find_overflow_victim_in(!allow_hit_exact)`:
                                // prefer skipping a reply snapshot (`no_free_row`) over
                                // evicting a hit, reused, or shared/forked exact leaf.
                                if best.is_none_or(|(_, best_key)| key <= best_key)
                                    && (is_reply
                                        || (entry.shared_readers == 0
                                            && !entry.was_hit()
                                            && !entry.is_reused()
                                            && !entry.is_shared_or_forked()))
                                    && !bit_contains(par_words, oi)
                                {
                                    best = Some((index, key));
                                }
                            }
                        } else {
                            let hrel = entry.slot.wrapping_sub(hot_lo) as u64;
                            if hrel < hot_span_u64 {
                                let hi = hrel as usize;
                                if bit_test_and_set(&mut sync_cache.hot_occupied, hi) {
                                    sync_cache.has_duplicate_hot = true;
                                }
                                sync_cache.push_hot_rebuild(index);
                            }
                        }
                    };
                    for (i, entry) in back.iter().enumerate().rev() {
                        visit(front_len + i, entry);
                    }
                    for (i, entry) in front.iter().enumerate().rev() {
                        visit(i, entry);
                    }
                    sync_cache.finish_rebuild(
                        cached,
                        hot_lo,
                        hot_hi,
                        first,
                        tier_rows,
                        tier_device_rows,
                    );
                }
            }

            let free_idx = if synced {
                None
            } else if has_host_rows && prefer_host {
                first_clear_excluding_reserved(
                    &tier.sync_cache.ovf_occupied,
                    device_rows,
                    rows,
                    first,
                    reserved,
                )
                .or_else(|| {
                    first_clear_excluding_reserved(
                        &tier.sync_cache.ovf_occupied,
                        0,
                        device_rows,
                        first,
                        reserved,
                    )
                })
            } else {
                first_clear_excluding_reserved(
                    &tier.sync_cache.ovf_occupied,
                    0,
                    rows,
                    first,
                    reserved,
                )
            };
            let has_unhit_interior = words_intersect(
                &tier.scan_scratch.exact_parents,
                &tier.scan_scratch.unhit_mergeable_exact,
            );
            let victim = if free_idx.is_some() {
                None
            } else {
                Self::find_overflow_victim_in(
                    cached,
                    &tier.scan_scratch.parents,
                    rows_u64,
                    first,
                    false,
                    false,
                    best.map(|(index, _)| index),
                )
            };
            (free_idx, has_unhit_interior, has_duplicate_ovf, victim)
        };

        if let Some(idx) = free_idx {
            return Some(first + idx as i64);
        }
        // Before evicting a live reply or exact leaf (or refusing `no_free_row`
        // when every virtual row is a parent), fold the LRU never-hit private
        // non-root interior into its sole exact child: zero hit displacement,
        // zero lost pages, head and branch roots stay untouched.
        if has_unhit_interior {
            let last = first + rows as i64 - 1;
            if let Some(freed) = self.merge_interior_for_room(
                first,
                last,
                |slot| Some(slot) != parent,
                crate::serve::cache::InteriorReclaimOptions {
                    only_unhit_private: true,
                    allow_private_branch_root: false,
                },
                "overflow",
            ) {
                return Some(freed);
            }
        }
        let victim = victim?;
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
        let Some(tier) = self.overflow.as_ref() else {
            return;
        };
        if !self.has_snapshot_ring() {
            return;
        }
        // Only existence matters here: the allocator still selects a row
        // from its cursor. Avoid rebuilding occupancy from every virtual
        // checkpoint when demotion already has a current hot-ring bitmap.
        if tier.sync_cache.is_occupancy_synced(
            &self.cached,
            self.slot_lo,
            self.slot_hi,
            tier.base + 1,
            tier.rows,
            tier.device_rows,
        ) {
            let rows = self.slot_hi.abs_diff(self.slot_lo) as usize + 1;
            let mut start = 0;
            while let Some(idx) = first_clear_excluding_reserved(
                &tier.sync_cache.hot_occupied,
                start,
                rows,
                self.slot_lo,
                &self.reserved_snapshots,
            ) {
                if self.snapshot_alias(self.slot_lo + idx as i64).is_none() {
                    return;
                }
                start = idx + 1;
            }
        } else if self.free_ring_row().is_some() {
            return;
        }
        let _ = self.demote_for_room_in(self.slot_lo, self.slot_hi, |_| true);
    }

    /// Demote the least-recently used movable exact checkpoint residing in
    /// `[ring_lo..=ring_hi]` (satisfying `usable`) into the overflow tier and
    /// rekey every child's `link.parent` to its new virtual slot.
    ///
    /// Unlike [`Self::demote_for_room`], this does not early-return on free
    /// ring rows outside `[ring_lo..=ring_hi]`, so callers with a tighter
    /// conflict-free window (such as dual-mode transfer snapshot allocation)
    /// always demote a row inside their own usable range. Returns the freed
    /// physical hot-tier row on success.
    pub(crate) fn demote_for_room_in(
        &mut self,
        ring_lo: i64,
        ring_hi: i64,
        mut usable: impl FnMut(i64) -> bool,
    ) -> Option<i64> {
        let dm = self.rank_world_ref().and_then(|w| w.dual_mode_arc());
        let rank = self.rank;
        let mut p2p_busy: Vec<i64> = Vec::new();
        loop {
            let mut retry_row = None;
            let freed = self.demote_for_room_in_inner(
                ring_lo,
                ring_hi,
                |slot| {
                    if p2p_busy.contains(&slot) {
                        return false;
                    }
                    if let Some(dm) = dm.as_ref() {
                        if let Ok(row) = usize::try_from(slot) {
                            if dm.is_parked_slot_p2p_pinned(rank, row) {
                                return false;
                            }
                        }
                    }
                    usable(slot)
                },
                &mut retry_row,
            );
            if let Some(row) = freed {
                return Some(row);
            }
            match retry_row {
                Some(busy_row) if !p2p_busy.contains(&busy_row) => p2p_busy.push(busy_row),
                _ => return None,
            }
        }
    }

    fn demote_for_room_in_inner(
        &mut self,
        ring_lo: i64,
        ring_hi: i64,
        mut usable: impl FnMut(i64) -> bool,
        p2p_retry: &mut Option<i64>,
    ) -> Option<i64> {
        if self.overflow.is_none() || !self.has_snapshot_ring() || ring_lo > ring_hi {
            return None;
        }
        let hot_lo = self.slot_lo;
        let hot_hi = self.slot_hi;
        let hot_span = hot_hi
            .checked_sub(hot_lo)
            .and_then(|d| d.checked_add(1))
            .and_then(|s| usize::try_from(s).ok())?;
        let hot_span_u64 = hot_span as u64;
        let (
            ovf_rows,
            device_rows,
            has_host_rows,
            ovf_first,
            ovf_rows_u64,
            device_rows_u64,
            synced,
        ) = {
            let tier = self.overflow.as_mut()?;
            let ovf_rows = usize::try_from(tier.rows).ok()?;
            let device_rows = usize::try_from(tier.device_rows).ok()?;
            let ovf_first = tier.base + 1;
            let synced = tier.sync_cache.reconcile_promotes(
                &self.cached,
                hot_lo,
                hot_hi,
                ovf_first,
                tier.rows,
                tier.device_rows,
            );
            (
                ovf_rows,
                device_rows,
                tier.host_rows > 0,
                ovf_first,
                tier.rows as u64,
                tier.device_rows as u64,
                synced,
            )
        };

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

        // Fast O(hot_ring) path when `sync_cache` is synchronized and at least
        // one free virtual overflow row exists: avoids touching the `10,240+`
        // overflow entries in `self.cached` altogether.
        if synced {
            let first_free = {
                let tier = self.overflow.as_ref()?;
                first_clear_excluding_reserved(
                    &tier.sync_cache.ovf_occupied,
                    0,
                    ovf_rows,
                    ovf_first,
                    &self.reserved_snapshots,
                )
            };
            if let Some(first_free) = first_free {
                let mut hot_unhit_exact = HotBitset::new(hot_span);
                let mut hot_victim: Option<(usize, (bool, u64, u64, i64), i64)> = None;
                let (hot_has_unhit_interior, has_duplicate_hot, has_duplicate_ovf) = {
                    let cached = &self.cached;
                    let tier = self.overflow.as_ref()?;
                    let sync_cache = &tier.sync_cache;
                    let hot_res_words = hot_reserved.words();
                    let hot_unhit_words = hot_unhit_exact.words_mut();
                    let heads = &sync_cache.known_heads[..sync_cache.known_head_len];
                    for &coord in &sync_cache.hot_coords {
                        let index = sync_cache.deque_index(coord);
                        let entry = &cached[index];
                        let (parent, is_reply) = match entry.link {
                            Some(link) => (link.parent, link.reply),
                            None => (None, false),
                        };
                        let hrel = entry.slot.wrapping_sub(hot_lo) as u64;
                        if hrel < hot_span_u64
                            && !entry.in_use
                            && entry.shared_readers == 0
                            && !entry.row_reuse_inflight
                            && !entry.poisoned
                            && entry.slot >= ring_lo
                            && entry.slot <= ring_hi
                        {
                            let hi = hrel as usize;
                            if !is_reply
                                && entry.lease.is_some()
                                && entry.snapshot_pages.is_empty()
                                && !entry.was_hit()
                                && !entry.is_shared_or_forked()
                                && parent.is_some_and(|p| !heads.contains(&p))
                                && !bit_contains(hot_res_words, hi)
                            {
                                bit_set(hot_unhit_words, hi);
                            }
                            let key = (
                                entry.is_shared_or_forked(),
                                entry.last_used,
                                entry.seq,
                                entry.slot,
                            );
                            if hot_victim.is_none_or(|(_, best_key, _)| key <= best_key)
                                && !is_reply
                                && entry.snapshot_pages.is_empty()
                                && !bit_contains(hot_res_words, hi)
                                && usable(entry.slot)
                            {
                                hot_victim = Some((index, key, entry.slot));
                            }
                        }
                    }
                    (
                        words_intersect(&sync_cache.hot_exact_parents, hot_unhit_exact.words()),
                        sync_cache.has_duplicate_hot,
                        sync_cache.has_duplicate_ovf,
                    )
                };

                if self.reply_continue_allowed()
                    && (hot_has_unhit_interior || has_duplicate_hot || has_duplicate_ovf)
                {
                    if let Some(freed) = self.merge_interior_for_room(
                        ring_lo,
                        ring_hi,
                        &mut usable,
                        crate::serve::cache::InteriorReclaimOptions {
                            only_unhit_private: true,
                            allow_private_branch_root: false,
                        },
                        "ring",
                    ) {
                        return Some(freed);
                    }
                }

                let (hot_idx, _, row) = hot_victim?;
                let (hot_is_parent, dev_used, deferred_pending) = {
                    let tier = self.overflow.as_ref()?;
                    (
                        bit_contains(&tier.sync_cache.hot_parents, (row - hot_lo) as usize),
                        count_first_including_reserved(
                            &tier.sync_cache.ovf_occupied,
                            device_rows,
                            ovf_first,
                            &self.reserved_snapshots,
                        ),
                        tier.deferred.is_some(),
                    )
                };
                let (hot_is_unhit_private_parent, hot_is_unhit_cold_root) = {
                    let entry = &self.cached[hot_idx];
                    let unhit_unshared =
                        !entry.is_shared_or_forked() && !entry.was_hit() && !entry.is_reused();
                    let private_parent = hot_is_parent && !entry.is_head() && unhit_unshared;
                    let cold_root = !hot_is_parent
                        && unhit_unshared
                        && entry.parent_slot().is_none()
                        && !entry.link.is_some_and(|l| l.had_child);
                    (private_parent, cold_root)
                };
                if deferred_pending {
                    raise_host_pin_pressure(host_pin_pressure(
                        0,
                        dev_used.saturating_add(1),
                        device_rows,
                    ));
                }
                let steer_host = has_host_rows
                    && (hot_is_unhit_private_parent
                        || (!self.deterministic && hot_is_unhit_cold_root));
                let chosen = if steer_host {
                    let tier = self.overflow.as_ref()?;
                    first_clear_excluding_reserved(
                        &tier.sync_cache.ovf_occupied,
                        device_rows,
                        ovf_rows,
                        ovf_first,
                        &self.reserved_snapshots,
                    )
                    .unwrap_or(first_free)
                } else {
                    first_free
                };
                let slot = ovf_first + chosen as i64;
                if !self.try_retire_parked_slot_for_mutation(row) {
                    *p2p_retry = Some(row);
                    return None;
                }
                if let Err(error) = self.overflow_copy(RowAt::Overflow(slot), RowAt::Pool(row)) {
                    self.resync_wide_parked_checkpoints();
                    serve_err!(
                        "[  warn  ] Overflow. could not demote row {row} into virtual row {slot}: \
                         {error:#}; the package ring reclaims as without the tier"
                    );
                    return None;
                }
                if !has_duplicate_hot && !hot_is_parent {
                    if !self.cached.rekey_slot_in_place(
                        hot_idx,
                        row,
                        slot,
                        &mut self.resident_chain_index,
                    ) {
                        self.cached.rekey_slot_and_children_in_place(
                            row,
                            slot,
                            &mut self.resident_chain_index,
                        );
                    }
                } else {
                    self.cached.rekey_slot_and_children_in_place(
                        row,
                        slot,
                        &mut self.resident_chain_index,
                    );
                }
                self.rekey_vmm_unsettled_slot(row, slot);
                if let Some(tier) = self.overflow.as_mut() {
                    tier.sync_cache.on_demote_hot_to_overflow(
                        &self.cached,
                        hot_idx,
                        row,
                        slot,
                        hot_lo,
                        ovf_first,
                        device_rows_u64,
                        ovf_rows_u64,
                    );
                    tier.demotions += 1;
                    if tier.is_host(slot) {
                        tier.host_demotions += 1;
                    }
                }
                return Some(row);
            }
        }

        // Unsynced or full-overflow path: single zero-alloc reverse pass using
        // `tier.scan_scratch` bitsets, simultaneously populating `sync_cache`
        // when unsynced so consecutive demotions enter the fast path above.
        let mut hot_seen = HotBitset::new(hot_span);
        let mut hot_parents = HotBitset::new(hot_span);
        let mut hot_exact_parents = HotBitset::new(hot_span);
        let mut hot_unhit_exact = HotBitset::new(hot_span);
        let mut known_heads = [0i64; 8];
        let mut known_head_len = 0usize;
        let mut has_duplicate_hot = false;
        let mut has_duplicate_ovf = false;
        let mut saw_reply = false;
        let mut hot_victim: Option<(usize, (bool, u64, u64, i64), i64)> = None;
        let mut best_unhit_exact: Option<(usize, (u64, u64, i64))> = None;
        let mut best_reply: Option<(usize, (u64, u64, i64))> = None;
        let mut best_hit_exact: Option<(usize, (bool, u64, u64, i64))> = None;
        let ovf_words = ovf_rows.div_ceil(64);
        let hot_words = hot_span.div_ceil(64);

        let (first_free, dev_used, ovf_has_interior, ovf_has_unhit_interior, victim) = {
            let cached = &self.cached;
            let reserved = &self.reserved_snapshots;
            let tier = self.overflow.as_mut()?;
            let tier_rows = tier.rows;
            let tier_device_rows = tier.device_rows;
            tier.scan_scratch.prepare_demote(ovf_words);
            // Always rebuild `sync_cache` in place during this full-tier pass
            // (zero extra scratch vector whether `synced` was false or overflow
            // was full and needed eviction/merge scanning).
            tier.sync_cache
                .prepare_rebuild(ovf_words, hot_words, cached.len());

            {
                let hot_res_words = hot_reserved.words();
                let hot_seen_words = hot_seen.words_mut();
                let hot_par_words = hot_parents.words_mut();
                let hot_ex_par_words = hot_exact_parents.words_mut();
                let hot_unhit_words = hot_unhit_exact.words_mut();
                let ovf_occ_words = tier.sync_cache.ovf_occupied.as_mut_slice();
                let ovf_par_words = tier.scan_scratch.parents.as_mut_slice();
                let ovf_ex_par_words = tier.scan_scratch.exact_parents.as_mut_slice();
                let ovf_merge_words = tier.scan_scratch.mergeable_exact.as_mut_slice();
                let ovf_unhit_merge_words = tier.scan_scratch.unhit_mergeable_exact.as_mut_slice();
                let sync_head_offset = tier.sync_cache.head_offset;
                let sync_hot_coords = &mut tier.sync_cache.hot_coords;
                let mut ovf_res_total = 0i64;
                let mut ovf_res_replies = 0i64;
                let mut ovf_res_host = 0i64;
                let (front, back) = cached.as_slices();
                let front_len = front.len();
                let mut visit = |index: usize, entry: &CachedPrefix| {
                    let (parent, is_reply) = match entry.link {
                        Some(link) => (link.parent, link.reply),
                        None => (None, false),
                    };
                    if parent.is_none() && entry.is_head() && known_head_len < known_heads.len() {
                        known_heads[known_head_len] = entry.slot;
                        known_head_len += 1;
                    }
                    if let Some(parent) = parent {
                        let ph = parent.wrapping_sub(hot_lo) as u64;
                        if ph < hot_span_u64 {
                            let pi = ph as usize;
                            bit_set(hot_par_words, pi);
                            if !is_reply {
                                bit_set(hot_ex_par_words, pi);
                            }
                        } else {
                            let po = parent.wrapping_sub(ovf_first) as u64;
                            if po < ovf_rows_u64 {
                                let pi = po as usize;
                                bit_set(ovf_par_words, pi);
                                if !is_reply {
                                    bit_set(ovf_ex_par_words, pi);
                                }
                            }
                        }
                    }
                    let hrel = entry.slot.wrapping_sub(hot_lo) as u64;
                    if hrel < hot_span_u64 {
                        let hi = hrel as usize;
                        sync_hot_coords.push(sync_head_offset.wrapping_sub(index as u64));
                        if bit_test_and_set(hot_seen_words, hi) {
                            has_duplicate_hot = true;
                        }
                        if !entry.in_use
                            && entry.shared_readers == 0
                            && !entry.row_reuse_inflight
                            && !entry.poisoned
                            && entry.slot >= ring_lo
                            && entry.slot <= ring_hi
                        {
                            if !is_reply
                                && entry.lease.is_some()
                                && entry.snapshot_pages.is_empty()
                                && !entry.was_hit()
                                && !entry.is_shared_or_forked()
                                && parent
                                    .is_some_and(|p| !known_heads[..known_head_len].contains(&p))
                                && !bit_contains(hot_res_words, hi)
                            {
                                bit_set(hot_unhit_words, hi);
                            }
                            let key = (
                                entry.is_shared_or_forked(),
                                entry.last_used,
                                entry.seq,
                                entry.slot,
                            );
                            if hot_victim.is_none_or(|(_, best_key, _)| key <= best_key)
                                && !is_reply
                                && entry.snapshot_pages.is_empty()
                                && !bit_contains(hot_res_words, hi)
                                && usable(entry.slot)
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
                            } else {
                                ovf_res_total += 1;
                                if orel >= device_rows_u64 {
                                    ovf_res_host += 1;
                                }
                            }
                            if is_reply {
                                saw_reply = true;
                                ovf_res_replies += 1;
                            }
                            if !entry.in_use {
                                if !is_reply
                                    && parent.is_some()
                                    && entry.shared_readers == 0
                                    && !entry.row_reuse_inflight
                                    && !entry.poisoned
                                    && entry.lease.is_some()
                                {
                                    bit_set(ovf_merge_words, oi);
                                    if !entry.was_hit() && !entry.is_shared_or_forked() {
                                        bit_set(ovf_unhit_merge_words, oi);
                                    }
                                }
                                let key = (entry.last_used, entry.seq, entry.slot);
                                if !bit_contains(ovf_par_words, oi) {
                                    if is_reply {
                                        if best_reply.is_none_or(|(_, best_key)| key <= best_key) {
                                            best_reply = Some((index, key));
                                        }
                                    } else if entry.shared_readers == 0 {
                                        if !entry.was_hit()
                                            && !entry.is_reused()
                                            && !entry.is_shared_or_forked()
                                        {
                                            if best_unhit_exact
                                                .is_none_or(|(_, best_key)| key <= best_key)
                                            {
                                                best_unhit_exact = Some((index, key));
                                            }
                                        } else {
                                            let hit_key = (
                                                entry.is_shared_or_forked(),
                                                entry.last_used,
                                                entry.seq,
                                                entry.slot,
                                            );
                                            if best_hit_exact
                                                .is_none_or(|(_, best_key)| hit_key <= best_key)
                                            {
                                                best_hit_exact = Some((index, hit_key));
                                            }
                                        }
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
                tier.sync_cache.ovf_resident_total = ovf_res_total;
                tier.sync_cache.ovf_resident_replies = ovf_res_replies;
                tier.sync_cache.ovf_resident_host = ovf_res_host;
                tier.sync_cache.has_duplicate_hot = has_duplicate_hot;
                tier.sync_cache.has_duplicate_ovf = has_duplicate_ovf;
                tier.sync_cache
                    .hot_occupied
                    .copy_from_slice(hot_seen.words());
                tier.sync_cache
                    .hot_parents
                    .copy_from_slice(hot_parents.words());
                tier.sync_cache
                    .hot_exact_parents
                    .copy_from_slice(hot_exact_parents.words());
                tier.sync_cache.known_heads = known_heads;
                tier.sync_cache.known_head_len = known_head_len;
                tier.sync_cache.finish_rebuild(
                    cached,
                    hot_lo,
                    hot_hi,
                    ovf_first,
                    tier_rows,
                    tier_device_rows,
                );
            }

            let first_free = first_clear_excluding_reserved(
                &tier.sync_cache.ovf_occupied,
                0,
                ovf_rows,
                ovf_first,
                reserved,
            );
            let dev_used = count_first_including_reserved(
                &tier.sync_cache.ovf_occupied,
                device_rows,
                ovf_first,
                reserved,
            );
            let ovf_has_interior = words_intersect(
                &tier.scan_scratch.exact_parents,
                &tier.scan_scratch.mergeable_exact,
            );
            let ovf_has_unhit_interior = words_intersect(
                &tier.scan_scratch.exact_parents,
                &tier.scan_scratch.unhit_mergeable_exact,
            );
            let victim = if first_free.is_none() {
                Self::find_overflow_victim_in(
                    cached,
                    &tier.scan_scratch.parents,
                    ovf_rows_u64,
                    ovf_first,
                    true,
                    saw_reply,
                    virtual_ring::preferred_overflow_victim(
                        saw_reply,
                        best_unhit_exact,
                        best_reply,
                        best_hit_exact,
                    ),
                )
            } else {
                None
            };
            (
                first_free,
                dev_used,
                ovf_has_interior,
                ovf_has_unhit_interior,
                victim,
            )
        };

        // Fold an idle, never-hit, private non-root interior inside the full
        // hot ring directly into its sole exact child before spending an
        // overflow copy/row on it. Active only on `reply_continue` boots, where
        // own-replies turns advance via reply leaves and leave intermediate
        // prompts never-hit; keeps shared heads, branch roots, forks, every
        // previously-hit checkpoint (matched ladders), and every reply-guarded
        // prompt boundary untouched.
        if self.reply_continue_allowed()
            && (hot_exact_parents.intersects(&hot_unhit_exact)
                || has_duplicate_hot
                || has_duplicate_ovf)
        {
            if let Some(freed) = self.merge_interior_for_room(
                ring_lo,
                ring_hi,
                &mut usable,
                crate::serve::cache::InteriorReclaimOptions {
                    only_unhit_private: true,
                    allow_private_branch_root: false,
                },
                "ring",
            ) {
                return Some(freed);
            }
        }

        let (mut hot_idx, _, row) = hot_victim?;
        if !self.try_retire_parked_slot_for_mutation(row) {
            *p2p_retry = Some(row);
            return None;
        }
        let hot_is_parent = bit_contains(hot_parents.words(), (row - hot_lo) as usize);
        let (hot_is_unhit_private_parent, hot_is_unhit_cold_root) = {
            let entry = &self.cached[hot_idx];
            let unhit_unshared =
                !entry.is_shared_or_forked() && !entry.was_hit() && !entry.is_reused();
            let private_parent = hot_is_parent && !entry.is_head() && unhit_unshared;
            let cold_root = !hot_is_parent
                && unhit_unshared
                && entry.parent_slot().is_none()
                && !entry.link.is_some_and(|l| l.had_child);
            (private_parent, cold_root)
        };

        // Once device overflow crosses the 50% / 75% watermarks during hot-ring
        // demotion, step pending deferred host-row pinning up to Paced or
        // Critical while remaining device overflow rows absorb traffic, keeping
        // low-occupancy waves completely paused.
        if self
            .overflow
            .as_ref()
            .is_some_and(|tier| tier.deferred.is_some())
        {
            raise_host_pin_pressure(host_pin_pressure(
                0,
                dev_used.saturating_add(1),
                device_rows,
            ));
        }

        let (slot, evicted, removed_idx) = if let Some(first_free) = first_free {
            // Keep fast device overflow rows available for hot reply leaves,
            // returning multi-turn exact leaves, shared/forked heads, and hit
            // boundaries by steering never-hit private parents and unproven
            // one-shot cold roots to host overflow when free.
            let steer_host = has_host_rows
                && (hot_is_unhit_private_parent || (!self.deterministic && hot_is_unhit_cold_root));
            let chosen = if steer_host {
                let tier = self.overflow.as_ref()?;
                first_clear_excluding_reserved(
                    &tier.sync_cache.ovf_occupied,
                    device_rows,
                    ovf_rows,
                    ovf_first,
                    &self.reserved_snapshots,
                )
                .unwrap_or(first_free)
            } else {
                first_free
            };
            (ovf_first + chosen as i64, false, None)
        } else {
            let ovf_last = ovf_first + ovf_rows as i64 - 1;
            // 1. Fold an idle, never-hit private non-root interior before
            //    retiring any leaf (reply or exact). Previously-hit exact
            //    interiors stay intact ahead of dead/stale reply leaves so
            //    full-overflow matched replay (`--replicate`) and forks do
            //    not discard live prompt boundaries to retain reply leaves.
            if let Some(freed) = ovf_has_unhit_interior
                .then(|| {
                    self.merge_interior_for_room(
                        ovf_first,
                        ovf_last,
                        |_| true,
                        crate::serve::cache::InteriorReclaimOptions {
                            only_unhit_private: true,
                            allow_private_branch_root: false,
                        },
                        "overflow",
                    )
                })
                .flatten()
            {
                (freed, true, None)
            } else {
                // 2. Before retiring a reply leaf, fold only a never-hit
                //    private branch root (keeping hit exact interiors intact
                //    ahead of dead reply leaves).
                // 3. Before evicting an exact leaf (or refusing when the
                //    tier is full of parents), fold any non-root interior
                //    first, then any private branch root.
                let reply_victim = victim.is_some_and(|idx| self.cached[idx].is_reply());
                let folded = if reply_victim {
                    ovf_has_unhit_interior
                        .then(|| {
                            self.merge_interior_for_room(
                                ovf_first,
                                ovf_last,
                                |_| true,
                                crate::serve::cache::InteriorReclaimOptions {
                                    only_unhit_private: true,
                                    allow_private_branch_root: true,
                                },
                                "overflow",
                            )
                        })
                        .flatten()
                } else if ovf_has_interior {
                    self.merge_interior_for_room(
                        ovf_first,
                        ovf_last,
                        |_| true,
                        crate::serve::cache::InteriorReclaimOptions {
                            only_unhit_private: false,
                            allow_private_branch_root: false,
                        },
                        "overflow",
                    )
                    .or_else(|| {
                        self.merge_interior_for_room(
                            ovf_first,
                            ovf_last,
                            |_| true,
                            crate::serve::cache::InteriorReclaimOptions {
                                only_unhit_private: false,
                                allow_private_branch_root: true,
                            },
                            "overflow",
                        )
                    })
                } else {
                    None
                };
                if let Some(freed) = folded {
                    (freed, true, None)
                } else {
                    let Some(victim) = victim else {
                        self.resync_wide_parked_checkpoints();
                        return None;
                    };
                    let Some((slot, removed_idx)) =
                        self.retire_overflow_victim(victim, has_duplicate_ovf)
                    else {
                        self.resync_wide_parked_checkpoints();
                        return None;
                    };
                    (slot, true, removed_idx)
                }
            }
        };

        // The tier's own eviction above may have released entries, never the
        // victim: it only takes virtual rows. A failed copy keys nothing on
        // `slot`, so the row stays free.
        if let Err(error) = self.overflow_copy(RowAt::Overflow(slot), RowAt::Pool(row)) {
            self.resync_wide_parked_checkpoints();
            serve_err!(
                "[  warn  ] Overflow. could not demote row {row} into virtual row {slot}: \
                 {error:#}; the package ring reclaims as without the tier"
            );
            return None;
        }
        let mut fast_rekeyed = false;
        if !has_duplicate_hot && !hot_is_parent && (!evicted || removed_idx.is_some()) {
            if let Some(rm) = removed_idx {
                if rm < hot_idx {
                    hot_idx -= 1;
                }
            }
            if self
                .cached
                .rekey_slot_in_place(hot_idx, row, slot, &mut self.resident_chain_index)
            {
                fast_rekeyed = true;
            }
        }
        if !fast_rekeyed {
            self.cached
                .rekey_slot_and_children_in_place(row, slot, &mut self.resident_chain_index);
        }
        self.rekey_vmm_unsettled_slot(row, slot);
        if let Some(tier) = self.overflow.as_mut() {
            if !evicted {
                tier.sync_cache.on_demote_hot_to_overflow(
                    &self.cached,
                    hot_idx,
                    row,
                    slot,
                    hot_lo,
                    ovf_first,
                    device_rows_u64,
                    ovf_rows_u64,
                );
            } else {
                tier.sync_cache.invalidate();
            }
            tier.demotions += 1;
            if tier.is_host(slot) {
                tier.host_demotions += 1;
            }
        }
        Some(row)
    }

    /// The `/metrics` facts of the overflow tier.
    pub(crate) fn overflow_gauge(&self) -> Option<OverflowMetrics> {
        self.overflow.as_ref().map(|tier| {
            let first = tier.base + 1;
            let (total, replies, on_host) = if tier.sync_cache.is_occupancy_synced(
                &self.cached,
                self.slot_lo,
                self.slot_hi,
                first,
                tier.rows,
                tier.device_rows,
            ) {
                (
                    tier.sync_cache.ovf_resident_total,
                    tier.sync_cache.ovf_resident_replies,
                    tier.sync_cache.ovf_resident_host,
                )
            } else {
                let rows = usize::try_from(tier.rows).unwrap_or(0);
                let rows_u64 = tier.rows as u64;
                let device_rows_u64 = tier.device_rows as u64;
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
                (total, replies, on_host)
            };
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
        let mut scratch = self
            .overflow
            .as_mut()
            .expect("a virtual row implies the tier")
            .take_scratch();
        if scratch.is_none() && self.has_pending_async_reply_snapshots() {
            self.drain_async_reply_snapshots_blocking();
            scratch = self
                .overflow
                .as_mut()
                .expect("a virtual row implies the tier")
                .take_scratch();
        }
        if scratch.is_none() {
            self.overflow
                .as_mut()
                .expect("a virtual row implies the tier")
                .no_scratch_stores += 1;
        }
        scratch
    }

    /// Return a transfer row a store finished with.
    pub(crate) fn overflow_release_scratch(&mut self, row: i64) {
        if let Some(tier) = self.overflow.as_mut() {
            tier.release_scratch(row);
        }
    }

    /// Record (or clear) a `(virtual_prefix_slot, physical_destination_slot)`
    /// pair that dual-mode narrow-join reporting already copied into the
    /// physical state pool and synced on `self.stream`, so the owner's
    /// concurrent `restage_owner_lane_for_narrow` translates `prefix_slot`
    /// without rewriting `destination` while peer ranks P2P-read it.
    pub(crate) fn set_overflow_materialized_restore(&mut self, pair: Option<(i64, i64)>) {
        if let Some(tier) = self.overflow.as_mut() {
            tier.materialized_restore = pair;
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
        if self
            .overflow
            .as_ref()
            .is_some_and(|tier| tier.materialized_restore == Some((slot, destination)))
        {
            resume.prefix_slot = destination;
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
        let reply = match self
            .resident_chain_index
            .try_find_slot_deque_index(&self.cached, slot)
        {
            Some(Some(idx)) => self.cached[idx].is_reply(),
            Some(None) => false,
            None => self
                .cached
                .iter()
                .any(|entry| entry.slot == slot && entry.is_reply()),
        };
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
            in_progress: Vec::new(),
            landed: None,
        }));
        let row_bytes = tier.row_bytes;
        let slab_stride = (tier.host_slab_rows > 0).then_some(tier.host_slab_rows);
        tier.deferred = Some(DeferredHostPin {
            rows,
            slot: Arc::clone(&slot),
        });
        let job = HostPinJob {
            slot: Arc::clone(&slot),
            rows,
            row_bytes,
            bytes,
            slab_stride,
            context,
            rank: self.rank,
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
        let self_test = self.self_test.clone();
        // SAFETY: this function's caller keeps the guard's drop order.
        let (guard, job) = unsafe { self.defer_host_pin(deferred) }?;
        let slot_for_wait = Arc::clone(&guard.0);
        // Spawned from the rank thread, the helper inherits its CPU mask, so
        // the pinned pages come from the node the rank runs on.
        let spawned = std::thread::Builder::new()
            .name(format!("ember-overflow-pin-{}", self.rank))
            .spawn(move || {
                let has_self_test = self_test.is_some();
                job.run_gated(
                    |budget| {
                        wait_warm_and_self_test(
                            |warm_budget| world_warm_ended(degree, warm_budget),
                            self_test.as_deref(),
                            budget,
                            || {
                                !slot_for_wait
                                    .lock()
                                    .unwrap_or_else(PoisonError::into_inner)
                                    .alive
                                    || super::shutdown::requested()
                            },
                        )
                    },
                    ember_core::engram::resident::HostMemory::read,
                    has_self_test,
                    global_host_pin_pace_gate(),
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

    /// Acquire a [`HostPinServeGuard`] only while this rank still has an
    /// unadopted deferred overflow host-row pin in flight, avoiding global gate
    /// mutex traffic when no overflow tier exists or after pinning has landed.
    pub(crate) fn enter_host_pin_serve_pause_if_pending(&self) -> Option<HostPinServeGuard> {
        self.overflow
            .as_ref()
            .is_some_and(|tier| tier.deferred.is_some())
            .then(enter_host_pin_serve_pause)
    }

    /// Latch deferred host-row pinning urgent when this rank crosses wide-tier
    /// lane concurrency or half of its hot + device-overflow snapshot capacity
    /// while host slabs are still waiting to pin.
    pub(crate) fn update_host_pin_pressure(&self, local_lanes: usize) {
        let Some(tier) = self.overflow.as_ref() else {
            return;
        };
        if tier.deferred.is_none() {
            return;
        }
        let hot_cap = self
            .slot_hi
            .checked_sub(self.slot_lo)
            .and_then(|span| span.checked_add(1))
            .and_then(|n| usize::try_from(n).ok())
            .unwrap_or(0);
        let live_ovf_cap = usize::try_from(tier.rows().max(0)).unwrap_or(0);
        let dev_cap = hot_cap.saturating_add(live_ovf_cap);
        let dev_used = self
            .cached
            .len()
            .saturating_add(self.reserved_snapshots.len());
        raise_host_pin_pressure(host_pin_pressure(local_lanes, dev_used, dev_cap));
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
        // Wave-boundary Two-Tier VMM maintenance (1-branch no-op on pure-VRAM
        // boots). Runs before the overflow early return so two-tier VMM
        // demotion/promotion and retirement polling stay active even when
        // snapshot overflow is disabled.
        self.step_vmm_tier_maintenance();
        self.adopt_deferred_host_rows_overflow_only();
    }

    /// Pre-admission wave-boundary variant for continuous DP-EP waves: runs
    /// non-blocking `poll_vmm_retirements()` (retiring any completed async D2H
    /// demotions and H2D promotions from the previous GPU step) and adopts
    /// deferred overflow host rows WITHOUT queuing new cold demotions ahead of
    /// `settle_and_grow_dp_ep_lanes` / `admit_deferred_dp_ep_joins_with_fleet`.
    /// Callers follow admission with [`Self::step_vmm_tier_maintenance`] so
    /// freshly-finished lanes demote asynchronously in parallel with the next
    /// GPU step.
    pub(crate) fn adopt_deferred_host_rows_pre_admit(&mut self) {
        self.poll_vmm_retirements();
        self.adopt_deferred_host_rows_overflow_only();
    }

    fn adopt_deferred_host_rows_overflow_only(&mut self) {
        // Publish any virtual overflow rows whose async `overflow_copy` writes
        // have finished settling on `self.stream` (~1 ns no-op when empty).
        if self
            .overflow
            .as_ref()
            .is_some_and(SnapshotOverflow::has_unsettled_writes)
        {
            self.sync_wide_parked_checkpoints_if_dirty();
        }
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
        let adopted = match landed
            .pinned
            .and_then(|slabs| tier.adopt_host_slabs(rows, slabs.rows_per_slab, slabs.slabs))
        {
            Ok(()) => {
                serve_out!(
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
                );
                true
            }
            Err(error) => {
                serve_err!(
                    "[  warn  ] Overflow. could not pin {rows} host row(s) after the Engram warm: \
                     {error:#}; the tier keeps its device rows alone"
                );
                false
            }
        };
        if adopted {
            self.sync_wide_parked_checkpoints_if_dirty();
        }
    }
}

#[cfg(test)]
mod host_slab_tests {
    use super::*;

    #[test]
    fn host_slab_plan_partitions_dsv41_rows_into_uniform_slabs_and_exact_tail() {
        // DSV41 shape: 2,560 rows x 3,043,840 B at 64 MiB target = 116 x 22 + 1 x 8.
        let (stride, counts) = host_slab_plan(2_560, 3_043_840, HOST_SLAB_TARGET_BYTES);
        assert_eq!(stride, 22);
        assert_eq!(counts.len(), 117);
        assert!(counts[..116].iter().all(|&c| c == 22));
        assert_eq!(counts[116], 8);
        assert_eq!(counts.iter().sum::<u64>(), 2_560);

        // Exact multiple leaves no short tail slab.
        let (stride_exact, counts_exact) = host_slab_plan(44, 3_043_840, HOST_SLAB_TARGET_BYTES);
        assert_eq!(stride_exact, 22);
        assert_eq!(counts_exact, vec![22, 22]);

        // Zero rows produces an empty plan.
        assert_eq!(
            host_slab_plan(0, 3_043_840, HOST_SLAB_TARGET_BYTES),
            (0, vec![])
        );

        // Row wider than target still yields 1 row per slab.
        assert_eq!(
            host_slab_plan(3, 512 << 20, HOST_SLAB_TARGET_BYTES),
            (1, vec![1, 1, 1])
        );
    }

    #[test]
    fn multi_slab_adopt_resolves_exact_addresses_and_rolls_back_atomically_on_bad_slab() {
        const ROW: u64 = 4096;
        let base = 512;
        let mut tier = SnapshotOverflow::new(4, 4, base, &[], ROW).expect("tier");
        let mk_slab = |rows: u64| {
            ember_cuda::PreparedHostSlab::allocate_thp((rows * ROW) as usize)
                .expect("alloc slab")
                .register_mapped()
                .expect("register slab")
        };

        // Short tail slab must be refused without mutating tier metadata.
        let short_err = tier.adopt_host_slabs(
            5,
            2,
            vec![
                (2, mk_slab(2)),
                (2, mk_slab(2)),
                (1, ember_cuda::Pinned::new_mapped(128).unwrap()),
            ],
        );
        assert!(short_err.is_err());
        assert_eq!(
            (tier.rows(), tier.host_rows(), tier.host_bytes()),
            (4, 0, 0)
        );

        // Non-uniform interior slab must be refused atomically.
        let stride_err = tier.adopt_host_slabs(5, 2, vec![(1, mk_slab(1)), (4, mk_slab(4))]);
        assert!(stride_err.is_err());
        assert_eq!(
            (tier.rows(), tier.host_rows(), tier.host_bytes()),
            (4, 0, 0)
        );

        // Valid 3-slab layout (2 + 2 + 1 = 5 rows).
        let s0 = mk_slab(2);
        let s1 = mk_slab(2);
        let s2 = mk_slab(1);
        let a0 = s0.as_ptr() as u64;
        let a1 = s1.as_ptr() as u64;
        let a2 = s2.as_ptr() as u64;
        tier.adopt_host_slabs(5, 2, vec![(2, s0), (2, s1), (1, s2)])
            .expect("adopt 3 slabs");
        assert_eq!(
            (tier.rows(), tier.host_rows(), tier.host_bytes()),
            (9, 5, 5 * ROW)
        );
        assert_eq!(tier.row_va(base + 5), Some(a0));
        assert_eq!(tier.row_va(base + 6), Some(a0 + ROW));
        assert_eq!(tier.row_va(base + 7), Some(a1));
        assert_eq!(tier.row_va(base + 8), Some(a1 + ROW));
        assert_eq!(tier.row_va(base + 9), Some(a2));
        assert_eq!(tier.row_va(base + 10), None);
        assert_eq!(
            tier.end_of(RowAt::Overflow(base + 8), 0).unwrap(),
            RowEnd::Host(a1 + ROW)
        );
    }

    #[test]
    fn deferred_host_pin_runs_multi_slab_and_guard_drop_clears_in_progress() {
        const ROW: u64 = 4096;
        let slot = Arc::new(Mutex::new(PinSlot {
            alive: true,
            pending: None,
            in_progress: Vec::new(),
            landed: None,
        }));
        let job = HostPinJob {
            slot: Arc::clone(&slot),
            rows: 5,
            row_bytes: ROW,
            bytes: (5 * ROW) as usize,
            slab_stride: None,
            context: 0,
            rank: 0,
        };
        let roomy = || ember_core::engram::resident::HostMemory {
            available: Some(1 << 40),
            cgroup: ember_core::engram::resident::CgroupHeadroom::Unlimited,
            lock_limit: None,
            locked_vm: None,
        };
        // Force 2-row slabs (2 + 2 + 1 = 3 slabs).
        job.run_with_slab_target(|| true, roomy, 2 * ROW);
        let landed = slot
            .lock()
            .unwrap()
            .landed
            .take()
            .expect("landed")
            .pinned
            .expect("multi-slab pin succeeded");
        assert_eq!(landed.rows_per_slab, 2);
        assert_eq!(landed.slabs.len(), 3);
        assert_eq!(landed.slabs[0].0, 2);
        assert_eq!(landed.slabs[1].0, 2);
        assert_eq!(landed.slabs[2].0, 1);

        // Guard drop clears any in_progress slabs safely while alive transitions false.
        let guard_slot = Arc::new(Mutex::new(PinSlot {
            alive: true,
            pending: None,
            in_progress: vec![(
                1,
                ember_cuda::PreparedHostSlab::allocate_thp(ROW as usize)
                    .unwrap()
                    .register_mapped()
                    .unwrap(),
            )],
            landed: None,
        }));
        let guard = HostPinGuard(Arc::clone(&guard_slot));
        drop(guard);
        let locked = guard_slot.lock().unwrap();
        assert!(!locked.alive);
        assert!(locked.in_progress.is_empty());
    }

    #[test]
    fn host_row_slice_resolves_multi_slab_bytes_and_skips_device_or_synthetic_rows() {
        const ROW: u64 = 1024;
        let base = 512;
        let mut tier = SnapshotOverflow::new(4, 4, base, &[], ROW).unwrap();
        let mut s0 = ember_cuda::Pinned::new_mapped((2 * ROW) as usize).unwrap();
        let mut s1 = ember_cuda::Pinned::new_mapped((2 * ROW) as usize).unwrap();
        let mut s2 = ember_cuda::Pinned::new_mapped(ROW as usize).unwrap();
        s0.as_mut_slice()[..ROW as usize].fill(0x11);
        s0.as_mut_slice()[ROW as usize..].fill(0x22);
        s1.as_mut_slice()[..ROW as usize].fill(0x33);
        s1.as_mut_slice()[ROW as usize..].fill(0x44);
        s2.as_mut_slice().fill(0x55);
        tier.adopt_host_slabs(5, 2, vec![(2, s0), (2, s1), (1, s2)])
            .expect("adopt slabs");

        // Device rows (base+1..=base+4) and out-of-range slots return None.
        assert_eq!(tier.host_row_slice(base), None);
        assert_eq!(tier.host_row_slice(base + 1), None);
        assert_eq!(tier.host_row_slice(base + 4), None);
        assert_eq!(tier.host_row_slice(base + 10), None);

        // Host rows across all three slabs return exact backing bytes.
        for (offset, byte) in [(5, 0x11u8), (6, 0x22), (7, 0x33), (8, 0x44), (9, 0x55)] {
            let slice = tier
                .host_row_slice(base + offset)
                .expect("host slab row slice");
            assert_eq!(slice.len(), ROW as usize);
            assert!(slice.iter().all(|&b| b == byte));
        }

        // Synthetic VA model (`attach_host_va`) has no real host slabs -> None.
        tier.attach_host_va(0xdead_beef_0000);
        assert_eq!(tier.host_row_slice(base + 5), None);
    }

    #[test]
    fn pipelined_deferred_host_pin_uses_thp_batch_and_aborts_or_rolls_back_promptly() {
        const ROW: u64 = 1024 * 1024; // 1 MiB rows -> 4 MiB slabs (>= 2 MiB THP threshold).
        let roomy = || ember_core::engram::resident::HostMemory {
            available: Some(1 << 40),
            cgroup: ember_core::engram::resident::CgroupHeadroom::Unlimited,
            lock_limit: None,
            locked_vm: None,
        };

        // 1. Multi-slab THP batch (4 slabs x 4 MiB = 16 MiB) lands in order,
        // 2 MiB-aligned, zero-initialized, and contiguous on Linux.
        let slot = Arc::new(Mutex::new(PinSlot {
            alive: true,
            pending: None,
            in_progress: Vec::new(),
            landed: None,
        }));
        let job = HostPinJob {
            slot: Arc::clone(&slot),
            rows: 16,
            row_bytes: ROW,
            bytes: (16 * ROW) as usize,
            slab_stride: None,
            context: 0,
            rank: 0,
        };
        let mut seen_ptrs = Vec::new();
        job.run_with_slab_target_and_register(
            || true,
            roomy,
            4 * ROW,
            |prepared| {
                #[cfg(target_os = "linux")]
                assert_eq!(prepared.as_ptr() as usize % ember_cuda::HUGE_PAGE_BYTES, 0);
                seen_ptrs.push((prepared.as_ptr() as usize, prepared.map_len()));
                prepared.register_mapped()
            },
        );
        let landed = slot
            .lock()
            .unwrap()
            .landed
            .take()
            .expect("landed")
            .pinned
            .expect("4-slab THP pin succeeded");
        assert_eq!(landed.rows_per_slab, 4);
        assert_eq!(landed.slabs.len(), 4);
        assert_eq!(seen_ptrs.len(), 4);
        for &(rows, ref pinned) in &landed.slabs {
            assert_eq!(rows, 4);
            assert_eq!(pinned.len(), (4 * ROW) as usize);
            assert_eq!(pinned.as_slice()[0], 0);
            assert_eq!(pinned.as_slice()[pinned.len() - 1], 0);
        }
        #[cfg(target_os = "linux")]
        for pair in seen_ptrs.windows(2) {
            assert_eq!(
                pair[1].0,
                pair[0].0 + pair[0].1,
                "single-reservation THP batch hands out contiguous aligned slabs"
            );
        }

        // 2. Guard drop before slabs begin aborts immediately with 0 registrations
        // and no `landed` publication.
        let abort_slot = Arc::new(Mutex::new(PinSlot {
            alive: true,
            pending: None,
            in_progress: Vec::new(),
            landed: None,
        }));
        let abort_guard = HostPinGuard(Arc::clone(&abort_slot));
        let abort_job = HostPinJob {
            slot: Arc::clone(&abort_slot),
            rows: 24,
            row_bytes: ROW,
            bytes: (24 * ROW) as usize,
            slab_stride: None,
            context: 0,
            rank: 1,
        };
        let mut abort_calls = 0usize;
        abort_job.run_with_slab_target_and_register(
            move || {
                drop(abort_guard);
                true
            },
            roomy,
            4 * ROW,
            |prepared| {
                abort_calls += 1;
                prepared.register_mapped()
            },
        );
        assert_eq!(abort_calls, 0);
        assert!(abort_slot.lock().unwrap().landed.is_none());

        // 3. Registration error on slab 2 clears earlier `in_progress` slabs
        // under the slot lock and lands `Err(...)` without registering slabs 3..5.
        let err_slot = Arc::new(Mutex::new(PinSlot {
            alive: true,
            pending: None,
            in_progress: Vec::new(),
            landed: None,
        }));
        let err_job = HostPinJob {
            slot: Arc::clone(&err_slot),
            rows: 20,
            row_bytes: ROW,
            bytes: (20 * ROW) as usize,
            slab_stride: None,
            context: 0,
            rank: 2,
        };
        let mut err_calls = 0usize;
        err_job.run_with_slab_target_and_register(
            || true,
            roomy,
            4 * ROW,
            |prepared| {
                err_calls += 1;
                if err_calls == 2 {
                    anyhow::bail!("simulated cuMemHostRegister OOM");
                }
                prepared.register_mapped()
            },
        );
        assert_eq!(err_calls, 2);
        let locked = err_slot.lock().unwrap();
        assert!(locked.in_progress.is_empty());
        assert!(locked.landed.as_ref().expect("landed").pinned.is_err());
    }

    #[test]
    fn overflow_device_reserve_sizes_full_tier_on_roomy_cards_and_caps_on_tight_vram() {
        const ROW: u64 = 3_041_280; // ~2.90 MiB (DSV41 state row)
        const GIB: u64 = 1 << 30;
        const BASE_MARGIN: u64 = 320 << 20;

        // Disabled or missing geometry -> zero reserve.
        assert_eq!(
            overflow_device_reserve_bytes(false, Some(ROW), Some(40 * GIB), BASE_MARGIN),
            0
        );
        assert_eq!(
            overflow_device_reserve_bytes(true, None, Some(40 * GIB), BASE_MARGIN),
            0
        );
        assert_eq!(
            overflow_device_reserve_bytes(true, Some(ROW), None, BASE_MARGIN),
            0
        );

        // Roomy 96 GiB card (40 GiB free after weights/graphs): reserves all 256 rows (~742 MiB),
        // so `overflow_rows(256, ROW, Some(reserve))` keeps all 256 device rows unclamped.
        let roomy_reserve =
            overflow_device_reserve_bytes(true, Some(ROW), Some(40 * GIB), BASE_MARGIN);
        assert_eq!(roomy_reserve, DEFAULT_SNAPSHOT_OVERFLOW_ROWS * ROW);
        assert_eq!(
            overflow_rows(DEFAULT_SNAPSHOT_OVERFLOW_ROWS, ROW, Some(roomy_reserve)),
            DEFAULT_SNAPSHOT_OVERFLOW_ROWS
        );

        // Tight card (2 GiB free after weights/graphs): capped at 10% of post-margin free VRAM
        // so >=90% remains for KV pages.
        let tight_free = 2 * GIB;
        let tight_reserve =
            overflow_device_reserve_bytes(true, Some(ROW), Some(tight_free), BASE_MARGIN);
        assert_eq!(tight_reserve, (tight_free - BASE_MARGIN) / 10);
        let tight_rows = overflow_rows(DEFAULT_SNAPSHOT_OVERFLOW_ROWS, ROW, Some(tight_reserve));
        assert!(tight_rows > 1 && tight_rows < DEFAULT_SNAPSHOT_OVERFLOW_ROWS);

        // Free VRAM at or below base margin -> zero reserve (safe fallback to 1 row).
        assert_eq!(
            overflow_device_reserve_bytes(true, Some(ROW), Some(BASE_MARGIN), BASE_MARGIN),
            0
        );
    }

    #[test]
    fn deferred_host_pin_wait_blocks_until_self_test_settles_and_aborts_on_failure() {
        use super::super::self_test::{BootMode, Handle, SelfTest, WaitOutcome};

        // Disabled / skipped self-tests proceed immediately.
        assert_eq!(
            wait_warm_and_self_test(|_| true, None, Duration::from_secs(1), || false),
            WaitOutcome::Proceed
        );
        let skipped = Handle::new(BootMode::SkippedTokens).unwrap().into_state();
        assert_eq!(
            wait_warm_and_self_test(
                |_| true,
                skipped.as_deref(),
                Duration::from_secs(1),
                || false
            ),
            WaitOutcome::Proceed
        );

        // Armed self-test holds the deferred pin until `Ok` is published.
        let ok_state = SelfTest::new();
        let bg = Arc::clone(&ok_state);
        let released = Arc::new(AtomicBool::new(false));
        let released_bg = Arc::clone(&released);
        let worker = std::thread::spawn(move || {
            let out =
                wait_warm_and_self_test(|_| true, Some(&bg), Duration::from_secs(5), || false);
            released_bg.store(true, Ordering::Release);
            out
        });
        std::thread::sleep(Duration::from_millis(40));
        assert!(
            !released.load(Ordering::Acquire),
            "pin wait must not proceed while boot self-test is still pending"
        );
        ok_state.test_settle(true);
        assert_eq!(worker.join().unwrap(), WaitOutcome::Proceed);

        // Failed self-test aborts the deferred pin so doomed boots skip pinning.
        let fail_state = SelfTest::new();
        fail_state.test_settle(false);
        assert_eq!(
            wait_warm_and_self_test(
                |_| true,
                Some(&fail_state),
                Duration::from_secs(1),
                || false
            ),
            WaitOutcome::Abort
        );

        // Caller cancellation exits while self-test is still running.
        let cancel_state = SelfTest::new();
        let cancelled = Arc::new(AtomicBool::new(false));
        let cancelled_bg = Arc::clone(&cancelled);
        let bg_cancel = Arc::clone(&cancel_state);
        let cancel_worker = std::thread::spawn(move || {
            wait_warm_and_self_test(
                |_| true,
                Some(&bg_cancel),
                Duration::from_secs(5),
                || cancelled_bg.load(Ordering::Acquire),
            )
        });
        std::thread::sleep(Duration::from_millis(20));
        cancelled.store(true, Ordering::Release);
        assert_eq!(cancel_worker.join().unwrap(), WaitOutcome::Abort);
    }

    #[test]
    fn host_pin_urgency_thresholds() {
        assert_eq!(host_pin_pressure(1, 0, 1274), HostPinPressure::Idle);
        assert_eq!(host_pin_pressure(8, 341, 1274), HostPinPressure::Idle);
        assert_eq!(
            host_pin_pressure(HOST_PIN_PACED_LOCAL_LANES, 636, 1274),
            HostPinPressure::Idle
        );
        // Wide bursts under 25% of device snapshot capacity (e.g. Turn-1 4x225
        // aider holding ~225 / 1,274 rows/rank) stay Idle so background 4x11.6 GiB
        // host pinning does not collide with active Turn-1 prefill/decode waves.
        assert_eq!(
            host_pin_pressure(HOST_PIN_PACED_LOCAL_LANES + 1, 225, 1274),
            HostPinPressure::Idle
        );
        assert_eq!(
            host_pin_pressure(HOST_PIN_PACED_LOCAL_LANES + 1, 318, 1274),
            HostPinPressure::Idle
        );
        // Crossing 25% under wide concurrency (319 / 1,274) or 50% at any lane
        // count (637 / 1,274) steps up to Paced (single-slab serialized + yield).
        assert_eq!(
            host_pin_pressure(HOST_PIN_PACED_LOCAL_LANES + 1, 319, 1274),
            HostPinPressure::Paced
        );
        assert_eq!(host_pin_pressure(1, 637, 1274), HostPinPressure::Paced);
        assert_eq!(
            host_pin_pressure(HOST_PIN_PACED_LOCAL_LANES + 1, 955, 1274),
            HostPinPressure::Paced
        );
        // Crossing 75% (956 / 1,274) or zero device capacity escalates to Critical.
        assert_eq!(host_pin_pressure(1, 956, 1274), HostPinPressure::Critical);
        assert_eq!(host_pin_pressure(1, 0, 0), HostPinPressure::Critical);

        // Scoped hot->overflow demotion uses `OverflowBitset::count_first(device_rows)`
        // so early demotions keep Idle, >=50% enters Paced, and >=75% enters Critical.
        let mut bits = OverflowBitset::new(200);
        for i in 0..63usize {
            bit_set(bits.words_mut(), i);
        }
        // Host-row bits beyond `device_rows` must not count toward device-overflow fill.
        for i in 128..190usize {
            bit_set(bits.words_mut(), i);
        }
        assert_eq!(bits.count_first(128), 63);
        assert_eq!(
            host_pin_pressure(0, bits.count_first(128), 128),
            HostPinPressure::Idle,
            "63/128 (<50%) device overflow rows stays Idle"
        );
        assert_eq!(
            host_pin_pressure(0, bits.count_first(128).saturating_add(1), 128),
            HostPinPressure::Paced,
            "demoting the 64th row (50% of 128 device overflow rows) enters Paced"
        );
        assert_eq!(
            host_pin_pressure(0, 96, 128),
            HostPinPressure::Critical,
            "96/128 (75%) device overflow rows escalates to Critical"
        );
        assert_eq!(bits.count_first(70), 63);
        assert_eq!(
            host_pin_pressure(0, bits.count_first(0).saturating_add(1), 0),
            HostPinPressure::Critical
        );
    }

    #[test]
    fn host_pin_pace_gate_pauses_active_honors_grace_wakes_urgent_and_cancels() {
        // Fresh gate proceeds immediately without delay.
        let idle_gate = HostPinPaceGate::new();
        assert!(idle_gate.wait_until_permitted(|| false));

        // Active serving blocks until leave_active + idle_grace expires.
        let grace_gate = Arc::new(HostPinPaceGate::new());
        grace_gate.enter_active();
        let entered = Arc::new(AtomicBool::new(false));
        let finished = Arc::new(AtomicBool::new(false));
        let g1 = Arc::clone(&grace_gate);
        let e1 = Arc::clone(&entered);
        let f1 = Arc::clone(&finished);
        let t1 = std::thread::spawn(move || {
            e1.store(true, Ordering::Release);
            let ok = g1.wait_until_permitted(|| false);
            f1.store(true, Ordering::Release);
            ok
        });
        while !entered.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
        std::thread::sleep(Duration::from_millis(30));
        assert!(!finished.load(Ordering::Acquire));
        let released = Instant::now();
        grace_gate.leave_active(Duration::from_millis(60));
        assert!(t1.join().unwrap());
        assert!(released.elapsed() >= Duration::from_millis(45));

        // mark_urgent wakes immediately even while an active rank remains.
        let urgent_gate = Arc::new(HostPinPaceGate::new());
        urgent_gate.enter_active();
        urgent_gate.extend_grace(Duration::from_secs(30));
        let g2 = Arc::clone(&urgent_gate);
        let t2 = std::thread::spawn(move || g2.wait_until_permitted(|| false));
        std::thread::sleep(Duration::from_millis(20));
        urgent_gate.mark_urgent();
        assert!(t2.join().unwrap());

        // Cancellation returns false while paused without waiting for idle.
        let cancel_gate = Arc::new(HostPinPaceGate::new());
        cancel_gate.enter_active();
        let cancelled = Arc::new(AtomicBool::new(false));
        let g3 = Arc::clone(&cancel_gate);
        let c3 = Arc::clone(&cancelled);
        let t3 = std::thread::spawn(move || g3.wait_until_permitted(|| c3.load(Ordering::Acquire)));
        std::thread::sleep(Duration::from_millis(20));
        cancelled.store(true, Ordering::Release);
        cancel_gate.notify_all();
        assert!(!t3.join().unwrap());

        // HostPinJob pauses across slabs while active and completes on mark_urgent.
        const ROW: u64 = 4096;
        let job_gate = Arc::new(HostPinPaceGate::new());
        job_gate.enter_active();
        let slot = Arc::new(Mutex::new(PinSlot {
            alive: true,
            pending: None,
            in_progress: Vec::new(),
            landed: None,
        }));
        let job = HostPinJob {
            slot: Arc::clone(&slot),
            rows: 8,
            row_bytes: ROW,
            bytes: (8 * ROW) as usize,
            slab_stride: None,
            context: 0,
            rank: 0,
        };
        let regs = Arc::new(AtomicU64::new(0));
        let g4 = Arc::clone(&job_gate);
        let r4 = Arc::clone(&regs);
        let t4 = std::thread::spawn(move || {
            let roomy = || ember_core::engram::resident::HostMemory {
                available: Some(64 << 30),
                cgroup: ember_core::engram::resident::CgroupHeadroom::Unlimited,
                lock_limit: None,
                locked_vm: None,
            };
            job.run_with_slab_target_and_register_gated(
                || true,
                roomy,
                4 * ROW,
                Some(&g4),
                |prepared| {
                    r4.fetch_add(1, Ordering::AcqRel);
                    prepared.register_mapped()
                },
            );
        });
        std::thread::sleep(Duration::from_millis(40));
        assert_eq!(regs.load(Ordering::Acquire), 0);
        job_gate.mark_urgent();
        t4.join().unwrap();
        assert_eq!(regs.load(Ordering::Acquire), 2);
        let landed = slot.lock().unwrap().landed.take().expect("landed");
        assert!(landed.pinned.is_ok());
    }

    #[test]
    fn host_pin_pace_gate_serializes_unurgent_slabs_and_prevents_multi_rank_convoy() {
        const ROW: u64 = 4096;
        let gate = Arc::new(HostPinPaceGate::new());
        let regs = Arc::new(AtomicU64::new(0));
        let concurrent_regs = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let max_unurgent_concurrent = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let first_entered = Arc::new((Mutex::new(false), Condvar::new()));
        let release_first = Arc::new((Mutex::new(false), Condvar::new()));
        let mut slots = Vec::new();
        let mut handles = Vec::new();

        for rank in 0..4usize {
            let slot = Arc::new(Mutex::new(PinSlot {
                alive: true,
                pending: None,
                in_progress: Vec::new(),
                landed: None,
            }));
            slots.push(Arc::clone(&slot));
            let job = HostPinJob {
                slot,
                rows: 8,
                row_bytes: ROW,
                bytes: (8 * ROW) as usize,
                slab_stride: None,
                context: 0,
                rank,
            };
            let g = Arc::clone(&gate);
            let regs_c = Arc::clone(&regs);
            let conc_c = Arc::clone(&concurrent_regs);
            let max_c = Arc::clone(&max_unurgent_concurrent);
            let fe = Arc::clone(&first_entered);
            let rf = Arc::clone(&release_first);
            handles.push(std::thread::spawn(move || {
                let roomy = || ember_core::engram::resident::HostMemory {
                    available: Some(64 << 30),
                    cgroup: ember_core::engram::resident::CgroupHeadroom::Unlimited,
                    lock_limit: None,
                    locked_vm: None,
                };
                job.run_with_slab_target_and_register_gated(
                    || true,
                    roomy,
                    4 * ROW,
                    Some(&g),
                    |prepared| {
                        let cur = conc_c.fetch_add(1, Ordering::AcqRel) + 1;
                        max_c.fetch_max(cur, Ordering::AcqRel);
                        let n = regs_c.fetch_add(1, Ordering::AcqRel) + 1;
                        if n == 1 {
                            {
                                let (mu, cv) = &*fe;
                                *mu.lock().unwrap() = true;
                                cv.notify_all();
                            }
                            let (mu, cv) = &*rf;
                            let mut released = mu.lock().unwrap();
                            while !*released {
                                released = cv.wait(released).unwrap();
                            }
                        }
                        let res = prepared.register_mapped();
                        conc_c.fetch_sub(1, Ordering::AcqRel);
                        res
                    },
                );
            }));
        }

        // Wait until exactly one rank enters registration.
        {
            let (mu, cv) = &*first_entered;
            let mut started = mu.lock().unwrap();
            while !*started {
                started = cv.wait(started).unwrap();
            }
        }
        // Give sibling ranks plenty of time to race the gate while rank 0 is mid-slab.
        std::thread::sleep(Duration::from_millis(40));
        assert_eq!(
            regs.load(Ordering::Acquire),
            1,
            "sibling ranks must not enter registration while one un-urgent slab is in flight"
        );
        assert_eq!(max_unurgent_concurrent.load(Ordering::Acquire), 1);

        // A serving burst arrives while the single in-flight slab finishes.
        gate.enter_active();
        {
            let (mu, cv) = &*release_first;
            *mu.lock().unwrap() = true;
            cv.notify_all();
        }
        std::thread::sleep(Duration::from_millis(80));
        assert_eq!(
            regs.load(Ordering::Acquire),
            1,
            "no sibling rank may convoy into registration after enter_active() fires"
        );

        // Marking urgent unblocks all 4 ranks to finish all 8 slabs cleanly.
        gate.mark_urgent();
        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(regs.load(Ordering::Acquire), 8);
        for slot in slots {
            let landed = slot.lock().unwrap().landed.take().expect("landed");
            assert!(landed.pinned.is_ok());
        }
    }

    #[test]
    fn host_pin_paced_mode_makes_serialized_yielded_progress_during_active_serving() {
        const ROW: u64 = 4096;
        let gate = Arc::new(HostPinPaceGate::with_paced_cooldown(Duration::from_millis(
            20,
        )));
        gate.enter_active();

        let regs = Arc::new(AtomicU64::new(0));
        let concurrent_regs = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let max_concurrent = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut slots = Vec::new();
        let mut handles = Vec::new();

        for rank in 0..4usize {
            let slot = Arc::new(Mutex::new(PinSlot {
                alive: true,
                pending: None,
                in_progress: Vec::new(),
                landed: None,
            }));
            slots.push(Arc::clone(&slot));
            let job = HostPinJob {
                slot,
                rows: 4,
                row_bytes: ROW,
                bytes: (4 * ROW) as usize,
                slab_stride: None,
                context: 0,
                rank,
            };
            let g = Arc::clone(&gate);
            let regs_c = Arc::clone(&regs);
            let conc_c = Arc::clone(&concurrent_regs);
            let max_c = Arc::clone(&max_concurrent);
            handles.push(std::thread::spawn(move || {
                let roomy = || ember_core::engram::resident::HostMemory {
                    available: Some(64 << 30),
                    cgroup: ember_core::engram::resident::CgroupHeadroom::Unlimited,
                    lock_limit: None,
                    locked_vm: None,
                };
                job.run_with_slab_target_and_register_gated(
                    || true,
                    roomy,
                    4 * ROW,
                    Some(&g),
                    |prepared| {
                        let cur = conc_c.fetch_add(1, Ordering::AcqRel) + 1;
                        max_c.fetch_max(cur, Ordering::AcqRel);
                        std::thread::sleep(Duration::from_millis(5));
                        regs_c.fetch_add(1, Ordering::AcqRel);
                        let res = prepared.register_mapped();
                        conc_c.fetch_sub(1, Ordering::AcqRel);
                        res
                    },
                );
            }));
        }

        // While Idle + active serving, zero slabs may prepare or register.
        std::thread::sleep(Duration::from_millis(35));
        assert_eq!(regs.load(Ordering::Acquire), 0);

        // Escalating to Paced unblocks forward progress during active serving
        // while strictly serializing to 1 slab across all 4 ranks with cooldown.
        let started = Instant::now();
        gate.raise_pressure(HostPinPressure::Paced);
        for h in handles {
            h.join().unwrap();
        }
        let elapsed = started.elapsed();
        assert_eq!(regs.load(Ordering::Acquire), 4);
        assert_eq!(
            max_concurrent.load(Ordering::Acquire),
            1,
            "Paced mode must serialize slab prep/register to 1 rank at a time"
        );
        // 4 ranks x (prep + reg) = 8 serialized permits with >= 7 inter-permit
        // 20 ms cooldown intervals (at least 100 ms total, zero 4-rank burst).
        assert!(
            elapsed >= Duration::from_millis(100),
            "Paced mode must pace inter-slab cooldown while active (took {elapsed:?})"
        );
        for slot in slots {
            let landed = slot.lock().unwrap().landed.take().expect("landed");
            assert!(landed.pinned.is_ok());
        }
    }
}
