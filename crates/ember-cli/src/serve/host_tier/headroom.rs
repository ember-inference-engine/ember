//! Live host-RAM headroom enforcement and OS-reserve sizing for
//! [`super::HostTier`] (`Refs #2641`).
//!
//! Coordinates `HostTier` with sibling host-RAM consumers (Engram weight
//! residency, `SnapshotOverflow`, Two-Tier Host-NUMA VMM, and host token/prefix
//! caches) by:
//! 1. Subtracting unwarmed (unlocked) Engram bytes and preserving an OS safety
//!    floor (`min(host_total_limit / 4, 32 GiB)`, matching
//!    [`crate::session::vmm_tier::AUTO_HOST_VMM_OS_HEADROOM_BYTES`] on
//!    `>= 128 GiB` servers) when sizing the initial per-rank ceiling.
//! 2. Re-probing live usable host memory on a bounded cadence (`250 ms` on
//!    active park/pre-park/restore paths, `1 s` at wave boundaries) so
//!    `HostTier` halts growth at the OS reserve floor and proactively sheds
//!    spares, idle pinned slabs, shadow pre-parks, and oldest unreferenced
//!    records whenever another subsystem pushes `MemAvailable` or cgroup v2
//!    headroom below the reserve.

use super::*;
#[cfg(target_os = "linux")]
use std::sync::OnceLock;

/// The process's usable host memory: `MemAvailable` capped by the cgroup v2
/// hierarchy's reclaimable headroom (which already counts the inactive page
/// cache), less the snapshot-overflow host rows a rank registered but has not
/// pinned yet ([`usable_after_pending`]). `None` when unreadable or under a
/// cgroup v1 limit, which is invisible in `MemAvailable`: a cgroup OOM kill
/// is not a recoverable allocation failure, so callers fail closed, exactly
/// as the warm lock does.
pub(crate) fn usable_host_bytes() -> Option<u64> {
    let host = ember_core::engram::resident::HostMemory::read();
    let reading = match host.cgroup {
        ember_core::engram::resident::CgroupHeadroom::Unlimited => host.available,
        ember_core::engram::resident::CgroupHeadroom::Limited(headroom) => {
            host.available.map(|available| available.min(headroom))
        }
        ember_core::engram::resident::CgroupHeadroom::Unknown => None,
    };
    usable_after_pending(
        reading,
        super::super::snapshot_overflow::pending_host_pin_bytes(),
    )
}

/// A usable-memory `reading` less the `pending` bytes of overflow host rows
/// whose pin waits on the Engram warm (`EMBER_ENGRAM_PLACEMENT=cards`). The
/// memory still reads free until the pin lands, so a host session tier that
/// sized itself first would budget the same bytes twice. The boot's own
/// sizing read ([`super::super::snapshot_overflow::boot_host_overflow_rows`]) runs
/// before any rank registers its rows, so it sees `pending == 0`. Saturates
/// at zero; no reading stays no reading.
pub(crate) fn usable_after_pending(reading: Option<u64>, pending: u64) -> Option<u64> {
    reading.map(|reading| reading.saturating_sub(pending))
}

/// Live usable host memory available to `HostTier`, subtracting unlocked
/// (unwarmed) Engram bytes that `/proc/meminfo`'s `MemAvailable` and cgroup v2
/// headroom count as reclaimable file cache.
pub(super) fn usable_host_bytes_for_host_tier() -> Option<u64> {
    let usable = usable_host_bytes()?;
    let unwarmed_engram = crate::session::vmm_tier::unwarmed_engram_host_bytes(
        crate::engram_resident::published_counters(),
        0,
    );
    Some(usable.saturating_sub(unwarmed_engram))
}

/// Parse `MemTotal:` in bytes from `/proc/meminfo` contents.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn parse_memtotal_bytes(meminfo: &str) -> Option<u64> {
    meminfo
        .lines()
        .find_map(|line| line.strip_prefix("MemTotal:"))
        .and_then(|rest| rest.split_whitespace().next())
        .and_then(|kib| kib.parse::<u64>().ok())
        .and_then(|kib| kib.checked_mul(1024))
}

/// Extract the unified cgroup v2 relative path (`0::/path`) from
/// `/proc/self/cgroup` contents.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn parse_cgroup_v2_path(self_cgroup: &str) -> Option<&str> {
    self_cgroup
        .lines()
        .find_map(|line| line.strip_prefix("0::"))
}

/// Parse a finite byte limit from a cgroup v2 `memory.max` file (`"max"`
/// returns `None`).
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn parse_cgroup_memory_max(contents: &str) -> Option<u64> {
    let trimmed = contents.trim();
    if trimmed.is_empty() || trimmed == "max" {
        return None;
    }
    trimmed.parse::<u64>().ok()
}

/// Static physical `MemTotal` cached once per process; returns `None` when
/// unreadable.
#[cfg(target_os = "linux")]
fn read_memtotal_bytes() -> Option<u64> {
    static MEMTOTAL: OnceLock<Option<u64>> = OnceLock::new();
    *MEMTOTAL.get_or_init(|| {
        let meminfo = std::fs::read_to_string("/proc/meminfo").ok()?;
        parse_memtotal_bytes(&meminfo)
    })
}

/// Cap `memtotal` by the tightest finite cgroup v2 `memory.max` along
/// `cgroup_rel_path` rooted at `cgroup_root`. Re-reads `memory.max` live so
/// runtime cgroup limit adjustments take effect immediately.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn cap_limit_by_cgroup_v2_max(
    mut limit: u64,
    cgroup_root: &std::path::Path,
    cgroup_rel_path: &str,
) -> u64 {
    if !cgroup_root.join("cgroup.controllers").is_file() {
        return limit;
    }
    let mut dir = cgroup_root.join(cgroup_rel_path.trim_start_matches('/'));
    if !dir.is_dir() {
        dir = cgroup_root.to_path_buf();
    }
    loop {
        if let Ok(raw) = std::fs::read_to_string(dir.join("memory.max")) {
            if let Some(cg_max) = parse_cgroup_memory_max(&raw) {
                limit = limit.min(cg_max);
            }
        }
        if dir == cgroup_root {
            break;
        }
        match dir.parent() {
            Some(parent) if parent.starts_with(cgroup_root) => dir = parent.to_path_buf(),
            _ => break,
        }
    }
    limit
}

/// Effective total host memory limit for this process: cached physical
/// `MemTotal` capped by the live tightest finite cgroup v2 `memory.max` along
/// the process's hierarchy. Returns `None` when unreadable so callers fall
/// back conservatively to [`HOST_TIER_OS_RESERVE_BYTES`].
#[cfg(target_os = "linux")]
pub(super) fn read_host_total_limit_bytes() -> Option<u64> {
    let limit = read_memtotal_bytes()?;
    let Ok(own) = std::fs::read_to_string("/proc/self/cgroup") else {
        return Some(limit);
    };
    let Some(path) = parse_cgroup_v2_path(&own) else {
        return Some(limit);
    };
    Some(cap_limit_by_cgroup_v2_max(
        limit,
        std::path::Path::new("/sys/fs/cgroup"),
        path,
    ))
}

#[cfg(not(target_os = "linux"))]
pub(super) fn read_host_total_limit_bytes() -> Option<u64> {
    None
}

impl HostTier {
    pub(super) fn charged_bytes(&self) -> u64 {
        let staging = self
            .transfer
            .as_ref()
            .map_or(0, |transfer| transfer.bounded_pinned_bytes() as u64);
        let unleased_pinned = self
            .transfer
            .as_ref()
            .map_or(0, |transfer| transfer.pinned_pool_unleased_bytes() as u64);
        self.record_bytes()
            .saturating_add(self.preparked_bytes_checked())
            .saturating_add(self.active_prepark_bytes)
            .saturating_add(self.spares_bytes)
            .saturating_add(staging)
            .saturating_add(unleased_pinned)
            .saturating_add(self.inflight_bytes)
    }

    /// Reclaim up to `target_bytes` of completely idle pinned slabs back to the
    /// OS when host-tier budget pressure requires shrinking `total_pinned_bytes()`.
    pub(super) fn trim_idle_pinned(&self, target_bytes: u64) -> u64 {
        if target_bytes == 0 {
            return 0;
        }
        let target = usize::try_from(target_bytes).unwrap_or(usize::MAX);
        let freed = self
            .transfer
            .as_ref()
            .map_or(0, |transfer| transfer.trim_idle_pinned_slabs(target) as u64);
        if freed > 0 {
            self.sync_metrics();
        }
        freed
    }

    /// Non-mutating feasibility check mirroring [`Self::ensure_room_preserving`]'s
    /// fixed-floor check so `park_one_victim` does not register a doomed
    /// in-flight `SharedHostTier` claim for an image that can never fit `bound`.
    pub(super) fn can_fit_park(&self, payload: u64, meta: u64) -> bool {
        let Some(bound) = self.active_bound() else {
            return false;
        };
        let staging = self
            .transfer
            .as_ref()
            .map_or(0, |transfer| transfer.bounded_pinned_bytes() as u64);
        let unleased_pinned = self
            .transfer
            .as_ref()
            .map_or(0, |transfer| transfer.pinned_pool_unleased_bytes() as u64);
        let reclaimable_pinned = self.transfer.as_ref().map_or(0, |transfer| {
            transfer.pinned_pool_reclaimable_bytes() as u64
        });
        let fixed = self
            .inflight_bytes
            .saturating_add(staging)
            .saturating_add(unleased_pinned.saturating_sub(reclaimable_pinned));
        fixed.saturating_add(payload).saturating_add(meta) <= bound
    }

    /// Keep a dropped image's payload for a later park when it fits the spare
    /// limits and the tier's bound; otherwise free it.
    pub(super) fn recycle_payload(&mut self, payload: Vec<u8>) {
        let capacity = payload.capacity() as u64;
        let keep = capacity > 0
            && self.spares.len() < MAX_SPARE_BUFFERS
            && self.spares_bytes.saturating_add(capacity) <= MAX_SPARE_BYTES
            && self
                .active_bound()
                .is_some_and(|bound| self.charged_bytes().saturating_add(capacity) <= bound);
        if keep {
            self.spares_bytes = self.spares_bytes.saturating_add(capacity);
            self.spares.push(payload);
            self.sync_metrics();
        }
    }

    /// Drop a record that is no longer charged, unregistering it from the
    /// shared DP-EP directory first so single-owner `Arc::try_unwrap` can keep
    /// its payload as a warm spare when it fits.
    pub(super) fn recycle_record(&mut self, record: HostRecord) {
        self.unregister_shared_if_absent(&record);
        if let Some(payload) = record.try_into_payload() {
            self.recycle_payload(payload);
        }
    }

    /// Take the smallest spare that may carry a `need`-byte image under
    /// [`spare_fits`]. The returned buffer is no longer charged.
    pub(super) fn take_spare(&mut self, need: usize) -> Option<Vec<u8>> {
        let index = self
            .spares
            .iter()
            .enumerate()
            .filter(|(_, spare)| spare_fits(spare.capacity(), need))
            .min_by_key(|(_, spare)| spare.capacity())
            .map(|(index, _)| index)?;
        let spare = self.spares.swap_remove(index);
        self.spares_bytes = self.spares_bytes.saturating_sub(spare.capacity() as u64);
        self.sync_metrics();
        Some(spare)
    }

    /// Free the largest spare. Returns whether one was freed.
    pub(super) fn free_spare(&mut self) -> bool {
        let Some(index) = self
            .spares
            .iter()
            .enumerate()
            .max_by_key(|(_, spare)| spare.capacity())
            .map(|(index, _)| index)
        else {
            return false;
        };
        let spare = self.spares.swap_remove(index);
        self.spares_bytes = self.spares_bytes.saturating_sub(spare.capacity() as u64);
        self.sync_metrics();
        true
    }

    /// Clone the lock-free `/metrics` telemetry handle for this rank's host tier.
    pub(crate) fn metrics_handle(&self) -> Arc<HostTierMetrics> {
        Arc::clone(&self.metrics)
    }

    /// Publish this rank's live gauges and cumulative counters into the
    /// lock-free `/metrics` handle.
    pub(super) fn sync_metrics(&self) {
        self.metrics.store(HostTierMetricsSnapshot {
            records: self.records.len() as u64,
            bytes: self.charged_bytes(),
            records_bytes: self.records_bytes,
            preparked_records: self.preparked.len() as u64,
            preparked_bytes: self
                .preparked_bytes
                .saturating_add(self.active_prepark_bytes),
            bound_bytes: self.active_bound().unwrap_or(0),
            configured_bound_bytes: self.bound.unwrap_or(0),
            parks_total: self.parked,
            parked_bytes_total: self.parked_bytes_total,
            restores_total: self.restored,
            restored_bytes_total: self.restored_bytes_total,
            evictions_total: self.dropped,
            headroom_trims_total: self.headroom_trims,
            headroom_declines_total: self.headroom_declines,
        });
    }

    /// Current enforced per-rank byte budget (`effective_bound` after live
    /// headroom tightening, falling back to static `bound` before live
    /// sampling or in synthetic CPU fixtures).
    #[inline]
    pub(super) fn active_bound(&self) -> Option<u64> {
        self.effective_bound.or(self.bound)
    }

    /// True when the live OS headroom guard has tightened this rank's budget
    /// below its initial probed ceiling.
    #[inline]
    pub(super) fn is_headroom_constrained(&self) -> bool {
        self.live_headroom
            && match (self.effective_bound, self.bound) {
                (Some(eff), Some(cfg)) => eff < cfg,
                (Some(0), None) => true,
                _ => false,
            }
    }

    /// True when initial host-tier activation is currently deferred because
    /// readable host memory was at or below the OS safety reserve.
    #[inline]
    pub(super) fn is_activation_headroom_deferred(&self) -> bool {
        !self.probed && self.last_probe_retry.is_some()
    }

    #[inline]
    pub(super) fn record_headroom_decline(&mut self) {
        self.headroom_declines = self.headroom_declines.saturating_add(1);
        self.sync_metrics();
    }

    #[inline]
    pub(super) fn has_reclaimable_bytes(&self) -> bool {
        self.records_bytes > 0
            || self.preparked_bytes > 0
            || self.active_prepark_bytes > 0
            || self.spares_bytes > 0
            || self
                .transfer
                .as_ref()
                .is_some_and(|t| t.pinned_pool_reclaimable_bytes() > 0)
    }

    /// Resolve the per-rank static ceiling and initial live bound from usable
    /// host memory above the OS safety floor.
    ///
    /// Unreadable host memory / cgroup v1 (`None`) fails closed permanently.
    /// Readable memory temporarily below the OS safety reserve defers
    /// activation cleanly (retried at most once per
    /// [`LOW_MEMORY_PROBE_RETRY_INTERVAL`]) instead of eating into the OS
    /// reserve or permanently stranding the tier after memory frees up.
    pub(super) fn resolve_bound(&mut self, degree: usize) -> Option<u64> {
        if self.probed {
            return self.bound;
        }
        let now = Instant::now();
        if self.last_probe_retry.is_some_and(|last| {
            now.saturating_duration_since(last) < LOW_MEMORY_PROBE_RETRY_INTERVAL
        }) {
            return None;
        }
        let usable = usable_host_bytes_for_host_tier();
        let reserve = host_tier_os_reserve_bytes(read_host_total_limit_bytes());
        self.resolve_bound_with(degree, now, usable, reserve)
    }

    /// Deterministic core of [`Self::resolve_bound`]: commits static/live
    /// bounds on sufficient headroom, fails closed permanently on `None`, and
    /// defers activation without incrementing `headroom_declines` when
    /// readable host memory is temporarily at or below `reserve`.
    pub(super) fn resolve_bound_with(
        &mut self,
        degree: usize,
        now: Instant,
        usable: Option<u64>,
        reserve: u64,
    ) -> Option<u64> {
        if self.probed {
            return self.bound;
        }
        if self.last_probe_retry.is_some_and(|last| {
            now.saturating_duration_since(last) < LOW_MEMORY_PROBE_RETRY_INTERVAL
        }) {
            return None;
        }
        let Some(usable) = usable else {
            self.probed = true;
            self.bound = None;
            self.effective_bound = None;
            self.last_probe_retry = None;
            self.sync_metrics();
            return None;
        };
        let Some(per_rank) =
            resolve_per_rank_tier_bound_with_reserve(Some(usable), reserve, degree)
        else {
            self.last_probe_retry = Some(now);
            self.sync_metrics();
            return None;
        };
        self.probed = true;
        self.live_headroom = true;
        self.live_reserve_bytes = reserve;
        self.live_degree = degree.max(1);
        self.bound = Some(per_rank);
        self.effective_bound = Some(per_rank);
        self.headroom_sampled_at = Some(now);
        self.last_probe_retry = None;
        self.sync_metrics();
        Some(per_rank)
    }

    /// Re-sample live usable host memory if at least `min_interval` elapsed
    /// since the previous sample, updating `effective_bound` and proactively
    /// trimming reclaimable host-tier storage when OS headroom drops below
    /// `live_reserve_bytes`. Returns the number of records/pre-parks trimmed.
    pub(super) fn refresh_live_headroom(
        &mut self,
        min_interval: Duration,
        protected_base: Option<[u8; 32]>,
    ) -> u64 {
        if !self.live_headroom {
            return 0;
        }
        let now = Instant::now();
        if self
            .headroom_sampled_at
            .is_some_and(|last| now.saturating_duration_since(last) < min_interval)
        {
            return 0;
        }
        self.headroom_sampled_at = Some(now);
        let usable = usable_host_bytes_for_host_tier();
        let reserve = host_tier_os_reserve_bytes(read_host_total_limit_bytes());
        self.live_reserve_bytes = reserve;
        let degree = self.live_degree;
        self.refresh_live_bound_with(usable, reserve, degree, protected_base)
    }

    /// Deterministic core of [`Self::refresh_live_headroom`]: applies an
    /// explicit `(usable, reserve_bytes, degree)` reading against `self.bound`
    /// and trims excess spares, idle pinned slabs, pre-parks, and cold records
    /// back to the OS immediately.
    pub(super) fn refresh_live_bound_with(
        &mut self,
        usable: Option<u64>,
        reserve_bytes: u64,
        degree: usize,
        protected_base: Option<[u8; 32]>,
    ) -> u64 {
        let Some(static_bound) = self.bound else {
            return 0;
        };
        let current_charged = self.charged_bytes();
        let next_bound = compute_live_per_rank_bound(
            static_bound,
            current_charged,
            usable,
            reserve_bytes,
            degree,
        );
        self.effective_bound = Some(next_bound);
        let trimmed = self.trim_to_effective_bound(protected_base);
        self.sync_metrics();
        trimmed
    }

    /// Shed spares, idle pinned slabs, shadow pre-parks, and oldest
    /// unreferenced parked records until `charged_bytes() <= active_bound()`
    /// (or only fixed `staging` + active `inflight_bytes` remain). Never
    /// recycles evicted payloads back into `spares` so direct-`mmap` `Vec<u8>`
    /// pages return to the OS immediately.
    pub(super) fn trim_to_effective_bound(&mut self, protected_base: Option<[u8; 32]>) -> u64 {
        let Some(limit) = self.active_bound() else {
            return 0;
        };
        let mut trimmed = 0u64;
        while self.charged_bytes() > limit {
            if self.free_spare() {
                continue;
            }
            let deficit = self.charged_bytes().saturating_sub(limit);
            if self.trim_idle_pinned(deficit) > 0 {
                continue;
            }
            if let Some(removed) = self.free_one_preparked(protected_base) {
                drop(removed);
                trimmed = trimmed.saturating_add(1);
                continue;
            }
            if self.active_prepark.is_some() {
                let _ = self.abort_active_prepark(false);
                trimmed = trimmed.saturating_add(1);
                continue;
            }
            let Some(dropped) = self.pop_evictable_record(protected_base) else {
                break;
            };
            self.dropped = self.dropped.saturating_add(1);
            trimmed = trimmed.saturating_add(1);
            self.unregister_shared_if_absent(&dropped);
            drop(dropped);
        }
        if trimmed > 0 {
            self.headroom_trims = self.headroom_trims.saturating_add(trimmed);
        }
        trimmed
    }
}

impl Serving {
    /// Periodic wave-boundary host-tier headroom guard: a 1-branch no-op when
    /// `HostTier` is unprobed or empty; otherwise probes live host headroom at
    /// most once per [`BACKGROUND_HEADROOM_REFRESH_INTERVAL`] (`1 s`) and
    /// proactively sheds cold host-tier storage whenever sibling consumers
    /// push host memory below the OS safety reserve floor.
    pub(crate) fn maintain_host_tier_headroom(&mut self) {
        if !self.host_tier.live_headroom || !self.host_tier.has_reclaimable_bytes() {
            return;
        }
        let trimmed = self
            .host_tier
            .refresh_live_headroom(BACKGROUND_HEADROOM_REFRESH_INTERVAL, None);
        if trimmed > 0 {
            self.host_tier.prune_orphaned_deltas(&self.cached);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::session::host_transfer::HostImage;

    fn test_meta(seed: u8, span: usize) -> CachedPrefix {
        let tokens: Vec<u32> = (0..span as u32)
            .map(|i| i.wrapping_add(u32::from(seed) * 1_000))
            .collect();
        let key = PackageIdentity::new(crate::prefix_cache::PrefixIdentity {
            tokens: tokens.into(),
            render: crate::prefix_cache::RenderIdentity {
                style: 0,
                thinking: false,
            },
            images: Vec::new(),
            page_tokens: 16,
        });
        CachedPrefix {
            key,
            slot: 0,
            page_base: 0,
            pages: Vec::new(),
            lease: None,
            stored_pages: span / 16,
            page_count: span / 16,
            snapshot_pages: 0..0,
            in_use: false,
            shared_readers: 0,
            row_reuse_inflight: false,
            poisoned: false,
            host_origin: Some([seed; 32]),
            seq: u64::from(seed),
            last_used: u64::from(seed),
            last_active_ms: 0,
            arm: StateArm::Dense,
            chain: None,
            link: Some(ChainLink {
                parent: None,
                reply: false,
                stored_alloc: 0,
                stored_turns: 0,
                had_child: false,
                shared_or_forked: false,
                reused: false,
            }),
            writer: Some((1, 1)),
        }
    }

    fn test_record(seed: u8, payload_len: usize) -> HostRecord {
        let image = HostImage::test_payload(vec![seed; payload_len], vec![2048], 16, 1)
            .expect("valid test image");
        HostRecord {
            id: 0,
            origin: [seed; 32],
            meta: test_meta(seed, 32),
            image: Arc::new(image),
            pages_kind: RecordPages::Full,
            backing_key: None,
            peer_sourced: false,
            session: None,
        }
    }

    #[test]
    fn parsers_read_memtotal_and_cgroup_v2_limits_cleanly() {
        let meminfo = "MemTotal:       528188416 kB\nMemFree:         4561920 kB\n";
        assert_eq!(parse_memtotal_bytes(meminfo), Some(528_188_416 * 1024));
        assert_eq!(parse_memtotal_bytes("MemFree: 100 kB\n"), None);

        assert_eq!(
            parse_cgroup_v2_path("12:memory:/legacy\n0::/system.slice/ember.scope\n"),
            Some("/system.slice/ember.scope")
        );
        assert_eq!(parse_cgroup_v2_path("12:memory:/legacy\n"), None);

        assert_eq!(parse_cgroup_memory_max("max\n"), None);
        assert_eq!(parse_cgroup_memory_max("  \n"), None);
        assert_eq!(
            parse_cgroup_memory_max("481036337152\n"),
            Some(481_036_337_152)
        );
    }

    #[test]
    fn os_reserve_and_initial_bound_protect_32_gib_floor_on_large_hosts() {
        let gib = 1u64 << 30;
        // Scales to 25% on smaller hosts, capped at 32 GiB on >= 128 GiB servers.
        assert_eq!(host_tier_os_reserve_bytes(Some(16 * gib)), 4 * gib);
        assert_eq!(host_tier_os_reserve_bytes(Some(32 * gib)), 8 * gib);
        assert_eq!(host_tier_os_reserve_bytes(Some(64 * gib)), 16 * gib);
        assert_eq!(host_tier_os_reserve_bytes(Some(128 * gib)), 32 * gib);
        assert_eq!(host_tier_os_reserve_bytes(Some(448 * gib)), 32 * gib);
        assert_eq!(host_tier_os_reserve_bytes(None), 32 * gib);

        // Super soak scenario (c149626): 46 GiB free above 32 GiB floor leaves
        // only 14 GiB across 4 ranks (3.5 GiB/rank), not 23 GiB.
        assert_eq!(
            resolve_per_rank_tier_bound_with_reserve(Some(46 * gib), 32 * gib, 4),
            Some((14 * gib) / 4)
        );
        // At or below the 32 GiB floor: fail closed instead of eating reserve.
        assert_eq!(
            resolve_per_rank_tier_bound_with_reserve(Some(32 * gib), 32 * gib, 4),
            None
        );
        assert_eq!(
            resolve_per_rank_tier_bound_with_reserve(Some(26 * gib), 32 * gib, 4),
            None
        );
        // 82 GiB free -> min(41 GiB, 50 GiB) = 41 GiB across 4 ranks.
        assert_eq!(
            resolve_per_rank_tier_bound_with_reserve(Some(82 * gib), 32 * gib, 4),
            Some((41 * gib) / 4)
        );
    }

    #[test]
    fn live_per_rank_bound_converges_cleanly_at_reserve_floor() {
        let gib = 1u64 << 30;
        let static_bound = 16 * gib;
        let reserve = 32 * gib;

        // Surplus above reserve allows growth up to static_bound.
        assert_eq!(
            compute_live_per_rank_bound(static_bound, 4 * gib, Some(40 * gib), reserve, 4),
            6 * gib
        );
        assert_eq!(
            compute_live_per_rank_bound(static_bound, 4 * gib, Some(120 * gib), reserve, 4),
            static_bound
        );
        // Exact reserve floor halts net growth (steady-state LRU replacement).
        assert_eq!(
            compute_live_per_rank_bound(static_bound, 6 * gib, Some(32 * gib), reserve, 4),
            6 * gib
        );
        // 4 GiB below reserve across 4 ranks sheds 1 GiB/rank.
        assert_eq!(
            compute_live_per_rank_bound(static_bound, 6 * gib, Some(28 * gib), reserve, 4),
            5 * gib
        );
        // Deep deficit saturates at 0 (shed all reclaimable storage, decline parks).
        assert_eq!(
            compute_live_per_rank_bound(static_bound, 2 * gib, Some(20 * gib), reserve, 4),
            0
        );
        // Unreadable host memory fails closed to 0.
        assert_eq!(
            compute_live_per_rank_bound(static_bound, 6 * gib, None, reserve, 4),
            0
        );
    }

    #[test]
    fn live_headroom_tightening_sheds_spares_and_records_and_updates_metrics() {
        let mut tier = HostTier::test_with_bound(64 * 1024);
        tier.live_headroom = true;
        tier.live_reserve_bytes = 100 * 1024;
        tier.live_degree = 4;

        for seed in 1u8..=4 {
            assert!(tier.insert_record(test_record(seed, 4 * 1024 + 1)));
        }
        // Keep one warm spare too so we prove spares shed before live records.
        tier.recycle_payload(Vec::with_capacity(2 * 1024));
        let metrics = tier.metrics_handle();
        let before = metrics.snapshot();
        assert_eq!(before.records, 4);
        assert_eq!(before.parks_total, 4);
        assert_eq!(before.parked_bytes_total, 4 * (4 * 1024 + 1) as u64);
        assert_eq!(before.bound_bytes, 64 * 1024);
        assert_eq!(before.configured_bound_bytes, 64 * 1024);
        assert_eq!(before.headroom_trims_total, 0);
        let initial_charged = tier.charged_bytes();
        assert!(initial_charged > 16 * 1024);

        // Drop usable 40 KiB below reserve across 4 ranks -> 10 KiB deficit/rank:
        // must free the 2 KiB spare first and evict oldest records without
        // recycling their payloads into spares.
        let trimmed = tier.refresh_live_bound_with(Some(60 * 1024), 100 * 1024, 4, None);
        assert!(
            trimmed >= 2,
            "expected oldest records trimmed, got {trimmed}"
        );
        assert_eq!(tier.spares.len(), 0, "spares must shed before records");
        let after_trim = metrics.snapshot();
        assert_eq!(after_trim.records, 4 - trimmed);
        assert_eq!(after_trim.headroom_trims_total, trimmed);
        assert_eq!(after_trim.evictions_total, trimmed);
        assert!(after_trim.bytes <= after_trim.bound_bytes);
        assert!(after_trim.bound_bytes < after_trim.configured_bound_bytes);

        // Deep deficit pushes effective_bound to 0: sheds every remaining record
        // and declines new parks cleanly.
        let trimmed_rest = tier.refresh_live_bound_with(Some(10 * 1024), 100 * 1024, 4, None);
        assert_eq!(trimmed + trimmed_rest, 4);
        assert_eq!(tier.records.len(), 0);
        assert_eq!(tier.charged_bytes(), 0);
        assert!(!tier.can_fit_park(4 * 1024, 256));
        assert!(!tier.insert_record(test_record(9, 4 * 1024 + 1)));
        let drained = metrics.snapshot();
        assert_eq!(drained.records, 0);
        assert_eq!(drained.bytes, 0);
        assert_eq!(drained.bound_bytes, 0);
        assert_eq!(drained.configured_bound_bytes, 64 * 1024);
        assert_eq!(drained.headroom_trims_total, 4);
        assert_eq!(
            drained.evictions_total, 4,
            "declining an insert on an empty tier must not overcount evictions_total"
        );
        assert_eq!(drained.headroom_declines_total, 1);
        tier.record_headroom_decline();
        assert_eq!(metrics.snapshot().headroom_declines_total, 2);

        // Headroom recovery restores capacity up to static_bound and accepts parks again.
        let _ = tier.refresh_live_bound_with(Some(200 * 1024), 100 * 1024, 4, None);
        assert!(tier.active_bound().unwrap_or(0) >= 25 * 1024);
        assert!(tier.insert_record(test_record(10, 4 * 1024 + 1)));
        let recovered = metrics.snapshot();
        assert_eq!(recovered.records, 1);
        assert_eq!(recovered.parks_total, 5);
        assert_eq!(recovered.evictions_total, 4);
    }

    #[test]
    fn cap_limit_by_cgroup_v2_max_tracks_runtime_memory_max_updates() {
        let dir =
            std::env::temp_dir().join(format!("ember_host_tier_cg_max_{}", std::process::id()));
        let child = dir.join("work").join("cell");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&child).expect("create temp cgroup hierarchy");
        std::fs::write(dir.join("cgroup.controllers"), "memory\n").expect("write controllers");
        let memtotal = 512u64 << 30;
        let parent_limit = 256u64 << 30;
        let child_limit = 64u64 << 30;
        std::fs::write(
            dir.join("work").join("memory.max"),
            format!("{parent_limit}\n"),
        )
        .expect("write parent memory.max");
        std::fs::write(child.join("memory.max"), "max\n").expect("write initial child memory.max");

        assert_eq!(
            cap_limit_by_cgroup_v2_max(memtotal, &dir, "/work/cell"),
            parent_limit
        );
        // Tightening child memory.max at runtime must take effect immediately.
        std::fs::write(child.join("memory.max"), format!("{child_limit}\n"))
            .expect("tighten child memory.max");
        assert_eq!(
            cap_limit_by_cgroup_v2_max(memtotal, &dir, "/work/cell"),
            child_limit
        );
        // Raising child back to "max" immediately relaxes back to the parent cap.
        std::fs::write(child.join("memory.max"), "max\n").expect("relax child memory.max");
        assert_eq!(
            cap_limit_by_cgroup_v2_max(memtotal, &dir, "/work/cell"),
            parent_limit
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn trim_to_effective_bound_counts_shared_arc_prepark_without_extra_record_eviction() {
        let mut tier = HostTier::test_with_bound(64 * 1024);
        tier.live_headroom = true;
        tier.live_reserve_bytes = 100 * 1024;
        tier.live_degree = 1;

        let committed = test_record(1, 4 * 1024 + 1);
        let committed_bytes = committed.bytes();
        assert!(tier.insert_record(committed));

        let prepark = test_record(2, 4 * 1024 + 1);
        // Hold an extra Arc reference so `try_into_payload()` would return `None`.
        let shared_image = Arc::clone(&prepark.image);
        tier.preparked_bytes = tier.preparked_bytes.saturating_add(prepark.bytes());
        tier.preparked.push_back(PreparkedEntry {
            seq: 2,
            record: prepark,
        });
        tier.sync_metrics();
        assert_eq!(tier.records.len(), 1);
        assert_eq!(tier.preparked.len(), 1);

        // Tighten the effective bound to exactly `committed_bytes`: removing the
        // shared-Arc pre-park alone brings `charged_bytes() == committed_bytes`,
        // so the committed parked record must survive untouched.
        tier.effective_bound = Some(committed_bytes);
        let trimmed = tier.trim_to_effective_bound(None);
        tier.sync_metrics();
        assert_eq!(trimmed, 1);
        assert_eq!(tier.preparked.len(), 0);
        assert_eq!(
            tier.records.len(),
            1,
            "committed record must not be evicted after removing shared-Arc pre-park satisfied bound"
        );
        let snap = tier.metrics_handle().snapshot();
        assert_eq!(snap.headroom_trims_total, 1);
        assert_eq!(snap.evictions_total, 0);
        assert_eq!(snap.preparked_records, 0);
        assert_eq!(snap.records, 1);
        drop(shared_image);
    }

    #[test]
    fn resolve_bound_low_memory_deferral_does_not_increment_park_declines() {
        let mut tier = HostTier::new(true);
        let t0 = Instant::now();
        let reserve = 32u64 << 30;
        // Readable memory below reserve defers activation cleanly without
        // conflating activation deferrals with park declines.
        assert_eq!(
            tier.resolve_bound_with(4, t0, Some(20u64 << 30), reserve),
            None
        );
        assert!(tier.is_activation_headroom_deferred());
        assert_eq!(tier.metrics_handle().snapshot().headroom_declines_total, 0);

        // Retry within cooldown stays deferred with 0 declines.
        assert_eq!(
            tier.resolve_bound_with(4, t0 + Duration::from_secs(1), Some(64u64 << 30), reserve),
            None
        );
        assert!(tier.is_activation_headroom_deferred());
        assert_eq!(tier.metrics_handle().snapshot().headroom_declines_total, 0);

        // Once cooldown elapses and memory recovers above reserve, activation succeeds.
        let activated = tier.resolve_bound_with(
            4,
            t0 + LOW_MEMORY_PROBE_RETRY_INTERVAL,
            Some(96u64 << 30),
            reserve,
        );
        assert_eq!(activated, Some(12u64 << 30));
        assert!(!tier.is_activation_headroom_deferred());
        assert_eq!(tier.metrics_handle().snapshot().bound_bytes, 12u64 << 30);
        assert_eq!(tier.metrics_handle().snapshot().headroom_declines_total, 0);
    }
}
