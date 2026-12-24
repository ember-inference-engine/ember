//! Lock-free live `/metrics` telemetry for [`super::HostTier`] (`Refs #2641`).
//!
//! Mirrors [`crate::session::vmm_controller::VmmTierMetrics`] and
//! [`crate::serve::host_cache_metrics::HostCacheMetricsHandles`]: updated in
//! O(1) on host-tier state transitions (never on the decode hot path) and
//! read lock-free by `serve/front.rs::render_for_scrape` without entering the
//! dispatch loop, so `/metrics` reflects live parked/pre-parked/budgeted host
//! DRAM even during multi-hour continuous DP-EP epochs.

use std::fmt::Write as _;
use std::sync::atomic::{fence, AtomicU64, Ordering};

/// Fast spin retries before yielding on [`HostTierMetrics::snapshot`].
const SEQLOCK_SPIN_RETRIES: usize = 64;

/// Lock-free per-rank atomic telemetry backing `ember_host_tier_*` gauges and
/// counters on `/metrics`.
///
/// Uses a single-writer seqlock generation counter (`seq`: even = quiescent,
/// odd = update in progress) over atomic fields so concurrent `/metrics`
/// scrapes observe a consistent point-in-time cross-field snapshot without
/// taking any lock.
#[derive(Debug, Default)]
pub(crate) struct HostTierMetrics {
    seq: AtomicU64,
    records: AtomicU64,
    bytes: AtomicU64,
    records_bytes: AtomicU64,
    preparked_records: AtomicU64,
    preparked_bytes: AtomicU64,
    bound_bytes: AtomicU64,
    configured_bound_bytes: AtomicU64,
    parks_total: AtomicU64,
    parked_bytes_total: AtomicU64,
    restores_total: AtomicU64,
    restored_bytes_total: AtomicU64,
    evictions_total: AtomicU64,
    headroom_trims_total: AtomicU64,
    headroom_declines_total: AtomicU64,
}

/// Consistent point-in-time snapshot of [`HostTierMetrics`] for `/metrics` and
/// unit tests.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct HostTierMetricsSnapshot {
    pub(crate) records: u64,
    pub(crate) bytes: u64,
    pub(crate) records_bytes: u64,
    pub(crate) preparked_records: u64,
    pub(crate) preparked_bytes: u64,
    pub(crate) bound_bytes: u64,
    pub(crate) configured_bound_bytes: u64,
    pub(crate) parks_total: u64,
    pub(crate) parked_bytes_total: u64,
    pub(crate) restores_total: u64,
    pub(crate) restored_bytes_total: u64,
    pub(crate) evictions_total: u64,
    pub(crate) headroom_trims_total: u64,
    pub(crate) headroom_declines_total: u64,
}

impl HostTierMetrics {
    /// Publish a fresh rank-local snapshot from [`super::HostTier`] state.
    ///
    /// Single writer: called only from the rank thread owning `&mut HostTier`.
    pub(super) fn store(&self, snap: HostTierMetricsSnapshot) {
        let seq = self.seq.load(Ordering::Relaxed);
        self.seq.store(seq.wrapping_add(1), Ordering::Relaxed);
        fence(Ordering::Release);
        self.records.store(snap.records, Ordering::Relaxed);
        self.bytes.store(snap.bytes, Ordering::Relaxed);
        self.records_bytes
            .store(snap.records_bytes, Ordering::Relaxed);
        self.preparked_records
            .store(snap.preparked_records, Ordering::Relaxed);
        self.preparked_bytes
            .store(snap.preparked_bytes, Ordering::Relaxed);
        self.bound_bytes.store(snap.bound_bytes, Ordering::Relaxed);
        self.configured_bound_bytes
            .store(snap.configured_bound_bytes, Ordering::Relaxed);
        self.parks_total.store(snap.parks_total, Ordering::Relaxed);
        self.parked_bytes_total
            .store(snap.parked_bytes_total, Ordering::Relaxed);
        self.restores_total
            .store(snap.restores_total, Ordering::Relaxed);
        self.restored_bytes_total
            .store(snap.restored_bytes_total, Ordering::Relaxed);
        self.evictions_total
            .store(snap.evictions_total, Ordering::Relaxed);
        self.headroom_trims_total
            .store(snap.headroom_trims_total, Ordering::Relaxed);
        self.headroom_declines_total
            .store(snap.headroom_declines_total, Ordering::Relaxed);
        self.seq.store(seq.wrapping_add(2), Ordering::Release);
    }

    #[inline]
    fn load_relaxed(&self) -> HostTierMetricsSnapshot {
        HostTierMetricsSnapshot {
            records: self.records.load(Ordering::Relaxed),
            bytes: self.bytes.load(Ordering::Relaxed),
            records_bytes: self.records_bytes.load(Ordering::Relaxed),
            preparked_records: self.preparked_records.load(Ordering::Relaxed),
            preparked_bytes: self.preparked_bytes.load(Ordering::Relaxed),
            bound_bytes: self.bound_bytes.load(Ordering::Relaxed),
            configured_bound_bytes: self.configured_bound_bytes.load(Ordering::Relaxed),
            parks_total: self.parks_total.load(Ordering::Relaxed),
            parked_bytes_total: self.parked_bytes_total.load(Ordering::Relaxed),
            restores_total: self.restores_total.load(Ordering::Relaxed),
            restored_bytes_total: self.restored_bytes_total.load(Ordering::Relaxed),
            evictions_total: self.evictions_total.load(Ordering::Relaxed),
            headroom_trims_total: self.headroom_trims_total.load(Ordering::Relaxed),
            headroom_declines_total: self.headroom_declines_total.load(Ordering::Relaxed),
        }
    }

    /// Take one lock-free consistent snapshot for a `/metrics` scrape.
    ///
    /// Loops until a quiescent even generation matches before and after the
    /// payload loads (`store` performs only 14 infallible atomic stores, so
    /// every write completes in bounded O(1) time without blocking).
    #[must_use]
    pub(crate) fn snapshot(&self) -> HostTierMetricsSnapshot {
        let mut attempt = 0usize;
        loop {
            let s1 = self.seq.load(Ordering::Acquire);
            if s1 & 1 != 0 {
                if attempt < SEQLOCK_SPIN_RETRIES {
                    std::hint::spin_loop();
                } else {
                    std::thread::yield_now();
                }
                attempt = attempt.saturating_add(1);
                continue;
            }
            let snap = self.load_relaxed();
            fence(Ordering::Acquire);
            let s2 = self.seq.load(Ordering::Relaxed);
            if s1 == s2 {
                return snap;
            }
            if attempt < SEQLOCK_SPIN_RETRIES {
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
            attempt = attempt.saturating_add(1);
        }
    }
}

/// Append live `ember_host_tier_*` Prometheus metrics onto `out`.
pub(crate) fn append_host_tier_metrics_text(out: &mut String, snap: HostTierMetricsSnapshot) {
    let _ = write!(
        out,
        "\n# HELP ember_host_tier_records Live parked checkpoint records stored in the host session tier.\n\
         # TYPE ember_host_tier_records gauge\n\
         ember_host_tier_records {}\n\
         # HELP ember_host_tier_bytes Total live host bytes charged to the host session tier (records, pre-parked, spares, staging, pinned pool, and in-flight restores).\n\
         # TYPE ember_host_tier_bytes gauge\n\
         ember_host_tier_bytes {}\n\
         # HELP ember_host_tier_records_bytes Live host bytes occupied by committed parked records in the host session tier.\n\
         # TYPE ember_host_tier_records_bytes gauge\n\
         ember_host_tier_records_bytes {}\n\
         # HELP ember_host_tier_preparked_records Completed shadow-preparked checkpoint records waiting in the host session tier.\n\
         # TYPE ember_host_tier_preparked_records gauge\n\
         ember_host_tier_preparked_records {}\n\
         # HELP ember_host_tier_preparked_bytes Live host bytes occupied by shadow-preparked and in-progress pre-park images in the host session tier.\n\
         # TYPE ember_host_tier_preparked_bytes gauge\n\
         ember_host_tier_preparked_bytes {}\n\
         # HELP ember_host_tier_bound_bytes Current effective byte ceiling of the host session tier after live host-RAM headroom enforcement.\n\
         # TYPE ember_host_tier_bound_bytes gauge\n\
         ember_host_tier_bound_bytes {}\n\
         # HELP ember_host_tier_configured_bound_bytes Initial probed static byte ceiling of the host session tier before live headroom tightening.\n\
         # TYPE ember_host_tier_configured_bound_bytes gauge\n\
         ember_host_tier_configured_bound_bytes {}\n\
         # HELP ember_host_tier_parks_total Total checkpoints committed into the host session tier.\n\
         # TYPE ember_host_tier_parks_total counter\n\
         ember_host_tier_parks_total {}\n\
         # HELP ember_host_tier_parked_bytes_total Cumulative packed image bytes parked into the host session tier.\n\
         # TYPE ember_host_tier_parked_bytes_total counter\n\
         ember_host_tier_parked_bytes_total {}\n\
         # HELP ember_host_tier_restores_total Total completed restores served from the host session tier.\n\
         # TYPE ember_host_tier_restores_total counter\n\
         ember_host_tier_restores_total {}\n\
         # HELP ember_host_tier_restored_bytes_total Cumulative packed image bytes restored from the host session tier.\n\
         # TYPE ember_host_tier_restored_bytes_total counter\n\
         ember_host_tier_restored_bytes_total {}\n\
         # HELP ember_host_tier_evictions_total Total parked records dropped or evicted from the host session tier.\n\
         # TYPE ember_host_tier_evictions_total counter\n\
         ember_host_tier_evictions_total {}\n\
         # HELP ember_host_tier_headroom_trims_total Total host-tier records or pre-parked images proactively shed by the live host-RAM headroom guard.\n\
         # TYPE ember_host_tier_headroom_trims_total counter\n\
         ember_host_tier_headroom_trims_total {}\n\
         # HELP ember_host_tier_headroom_declines_total Total host-tier park attempts declined because live host RAM was at or below the OS reserve floor.\n\
         # TYPE ember_host_tier_headroom_declines_total counter\n\
         ember_host_tier_headroom_declines_total {}\n",
        snap.records,
        snap.bytes,
        snap.records_bytes,
        snap.preparked_records,
        snap.preparked_bytes,
        snap.bound_bytes,
        snap.configured_bound_bytes,
        snap.parks_total,
        snap.parked_bytes_total,
        snap.restores_total,
        snap.restored_bytes_total,
        snap.evictions_total,
        snap.headroom_trims_total,
        snap.headroom_declines_total,
    );
}

/// Append live `ember_host_tier_*` JSON fields onto an open JSON object buffer
/// (before the closing `}`).
pub(crate) fn append_host_tier_metrics_json_fields(
    out: &mut String,
    has_existing: bool,
    snap: HostTierMetricsSnapshot,
) {
    let prefix = if has_existing { "," } else { "" };
    let _ = write!(
        out,
        "{prefix}\"ember_host_tier_records\":{},\
         \"ember_host_tier_bytes\":{},\
         \"ember_host_tier_records_bytes\":{},\
         \"ember_host_tier_preparked_records\":{},\
         \"ember_host_tier_preparked_bytes\":{},\
         \"ember_host_tier_bound_bytes\":{},\
         \"ember_host_tier_configured_bound_bytes\":{},\
         \"ember_host_tier_parks_total\":{},\
         \"ember_host_tier_parked_bytes_total\":{},\
         \"ember_host_tier_restores_total\":{},\
         \"ember_host_tier_restored_bytes_total\":{},\
         \"ember_host_tier_evictions_total\":{},\
         \"ember_host_tier_headroom_trims_total\":{},\
         \"ember_host_tier_headroom_declines_total\":{}",
        snap.records,
        snap.bytes,
        snap.records_bytes,
        snap.preparked_records,
        snap.preparked_bytes,
        snap.bound_bytes,
        snap.configured_bound_bytes,
        snap.parks_total,
        snap.parked_bytes_total,
        snap.restores_total,
        snap.restored_bytes_total,
        snap.evictions_total,
        snap.headroom_trims_total,
        snap.headroom_declines_total,
    );
}

/// Insert live `ember_host_tier_*` fields into a parsed JSON metrics object.
pub(crate) fn insert_host_tier_metrics_json(
    value: &mut serde_json::Value,
    snap: HostTierMetricsSnapshot,
) {
    let Some(map) = value.as_object_mut() else {
        return;
    };
    map.insert("ember_host_tier_records".to_owned(), snap.records.into());
    map.insert("ember_host_tier_bytes".to_owned(), snap.bytes.into());
    map.insert(
        "ember_host_tier_records_bytes".to_owned(),
        snap.records_bytes.into(),
    );
    map.insert(
        "ember_host_tier_preparked_records".to_owned(),
        snap.preparked_records.into(),
    );
    map.insert(
        "ember_host_tier_preparked_bytes".to_owned(),
        snap.preparked_bytes.into(),
    );
    map.insert(
        "ember_host_tier_bound_bytes".to_owned(),
        snap.bound_bytes.into(),
    );
    map.insert(
        "ember_host_tier_configured_bound_bytes".to_owned(),
        snap.configured_bound_bytes.into(),
    );
    map.insert(
        "ember_host_tier_parks_total".to_owned(),
        snap.parks_total.into(),
    );
    map.insert(
        "ember_host_tier_parked_bytes_total".to_owned(),
        snap.parked_bytes_total.into(),
    );
    map.insert(
        "ember_host_tier_restores_total".to_owned(),
        snap.restores_total.into(),
    );
    map.insert(
        "ember_host_tier_restored_bytes_total".to_owned(),
        snap.restored_bytes_total.into(),
    );
    map.insert(
        "ember_host_tier_evictions_total".to_owned(),
        snap.evictions_total.into(),
    );
    map.insert(
        "ember_host_tier_headroom_trims_total".to_owned(),
        snap.headroom_trims_total.into(),
    );
    map.insert(
        "ember_host_tier_headroom_declines_total".to_owned(),
        snap.headroom_declines_total.into(),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_json_append_and_insert_preserve_all_host_tier_fields() {
        let metrics = HostTierMetrics::default();
        assert_eq!(metrics.snapshot(), HostTierMetricsSnapshot::default());

        let expected = HostTierMetricsSnapshot {
            records: 12,
            bytes: 3_221_225_472,
            records_bytes: 3_000_000_000,
            preparked_records: 2,
            preparked_bytes: 150_000_000,
            bound_bytes: 4_000_000_000,
            configured_bound_bytes: 8_000_000_000,
            parks_total: 181,
            parked_bytes_total: 15_100_000_000,
            restores_total: 92,
            restored_bytes_total: 14_300_000_000,
            evictions_total: 40,
            headroom_trims_total: 7,
            headroom_declines_total: 3,
        };
        metrics.store(expected);
        let snap = metrics.snapshot();
        assert_eq!(snap, expected);

        let mut text = String::from("ember_connection_keep_alive_total 1\n");
        append_host_tier_metrics_text(&mut text, snap);
        assert!(text.contains("ember_host_tier_records 12\n"));
        assert!(text.contains("ember_host_tier_bytes 3221225472\n"));
        assert!(text.contains("ember_host_tier_records_bytes 3000000000\n"));
        assert!(text.contains("ember_host_tier_preparked_records 2\n"));
        assert!(text.contains("ember_host_tier_preparked_bytes 150000000\n"));
        assert!(text.contains("ember_host_tier_bound_bytes 4000000000\n"));
        assert!(text.contains("ember_host_tier_configured_bound_bytes 8000000000\n"));
        assert!(text.contains("ember_host_tier_parks_total 181\n"));
        assert!(text.contains("ember_host_tier_parked_bytes_total 15100000000\n"));
        assert!(text.contains("ember_host_tier_restores_total 92\n"));
        assert!(text.contains("ember_host_tier_restored_bytes_total 14300000000\n"));
        assert!(text.contains("ember_host_tier_evictions_total 40\n"));
        assert!(text.contains("ember_host_tier_headroom_trims_total 7\n"));
        assert!(text.contains("ember_host_tier_headroom_declines_total 3\n"));

        let mut json = String::from("{");
        append_host_tier_metrics_json_fields(&mut json, false, snap);
        json.push('}');
        let appended: serde_json::Value = serde_json::from_str(&json).unwrap();

        let mut inserted = serde_json::json!({});
        insert_host_tier_metrics_json(&mut inserted, snap);
        assert_eq!(appended, inserted);
        assert_eq!(appended["ember_host_tier_records"], 12);
        assert_eq!(appended["ember_host_tier_bytes"], 3_221_225_472u64);
        assert_eq!(appended["ember_host_tier_bound_bytes"], 4_000_000_000u64);
        assert_eq!(
            appended["ember_host_tier_configured_bound_bytes"],
            8_000_000_000u64
        );
        assert_eq!(appended["ember_host_tier_headroom_trims_total"], 7);
        assert_eq!(appended["ember_host_tier_headroom_declines_total"], 3);
    }

    #[test]
    fn seqlock_snapshot_stays_cross_field_consistent_under_concurrent_writes() {
        use std::sync::atomic::AtomicBool;
        use std::sync::Arc;

        let metrics = Arc::new(HostTierMetrics::default());
        let done = Arc::new(AtomicBool::new(false));
        let writer_metrics = Arc::clone(&metrics);
        let writer_done = Arc::clone(&done);
        let writer = std::thread::spawn(move || {
            for epoch in 1u64..=20_000 {
                writer_metrics.store(HostTierMetricsSnapshot {
                    records: epoch,
                    bytes: epoch * 10,
                    records_bytes: epoch * 9,
                    preparked_records: epoch * 2,
                    preparked_bytes: epoch * 3,
                    bound_bytes: epoch * 100,
                    configured_bound_bytes: epoch * 200,
                    parks_total: epoch + 1,
                    parked_bytes_total: epoch * 11,
                    restores_total: epoch + 2,
                    restored_bytes_total: epoch * 12,
                    evictions_total: epoch + 3,
                    headroom_trims_total: epoch + 4,
                    headroom_declines_total: epoch + 5,
                });
            }
            writer_done.store(true, Ordering::Release);
        });

        let mut samples = 0usize;
        while !done.load(Ordering::Acquire) {
            let s = metrics.snapshot();
            if s.records == 0 {
                assert_eq!(s, HostTierMetricsSnapshot::default());
            } else {
                let g = s.records;
                assert_eq!(s.bytes, g * 10);
                assert_eq!(s.records_bytes, g * 9);
                assert_eq!(s.preparked_records, g * 2);
                assert_eq!(s.preparked_bytes, g * 3);
                assert_eq!(s.bound_bytes, g * 100);
                assert_eq!(s.configured_bound_bytes, g * 200);
                assert_eq!(s.parks_total, g + 1);
                assert_eq!(s.parked_bytes_total, g * 11);
                assert_eq!(s.restores_total, g + 2);
                assert_eq!(s.restored_bytes_total, g * 12);
                assert_eq!(s.evictions_total, g + 3);
                assert_eq!(s.headroom_trims_total, g + 4);
                assert_eq!(s.headroom_declines_total, g + 5);
            }
            samples += 1;
        }
        writer.join().expect("writer thread");
        let final_snap = metrics.snapshot();
        assert_eq!(final_snap.records, 20_000);
        assert_eq!(final_snap.headroom_declines_total, 20_005);
        assert!(samples > 0);
    }
}
