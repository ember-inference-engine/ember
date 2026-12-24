//! World-authoritative monotonic clock and CRUD serialization for multi-rank
//! `/v1/continuations` and `"continuation_id"` delta turns.
//!
//! Each rank owns its own `ContinuationStore` (and rank-local KV pin evaluation)
//! so continuation CRUD stays off the GPU launch gate. Without a shared clock
//! and total CRUD order, per-rank arrival jitter or offset `cache_epoch`
//! origins let ranks disagree across a TTL boundary (`200` vs `404`, or
//! differing `GET /v1/continuations` lists) or commit simultaneous alias/delete
//! mutations in opposite orders, which `world_proxy` classifies as rank
//! divergence and aborts the world.
//!
//! `world_proxy` therefore strips any client-supplied
//! [`CONTINUATION_CLOCK_HEADER`] at public ingress, serializes
//! `/v1/continuations*` fan-out behind [`WorldContinuationClock::lock_crud`],
//! and stamps one monotonic [`WorldContinuationClock::now_ms`] millisecond
//! reading onto every forwarded continuation CRUD request and
//! `/v1/chat/completions` request. Ranks running inside a world (`world ==
//! true`) evaluate continuation TTLs against that stamped clock; standalone
//! single-rank servers (`world == false`) always ignore the header so untrusted
//! public callers cannot forge timestamps.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::Instant;

/// Internal world-front header carrying the authoritative monotonic millisecond
/// timestamp for continuation TTL evaluation across all ranks.
pub(crate) const CONTINUATION_CLOCK_HEADER: &str = "X-Ember-Continuation-Clock-Ms";

#[cfg(test)]
const LIVE_CLOCK_SENTINEL: u64 = u64::MAX;

/// Per-world monotonic clock and CRUD serialization lock owned by `RankWorld`.
#[derive(Debug)]
pub(crate) struct WorldContinuationClock {
    epoch: Instant,
    last_ms: AtomicU64,
    crud_lock: Mutex<()>,
    pub(crate) reads: crate::serve::continuations::dispatch::Reads,
    #[cfg(test)]
    override_ms: AtomicU64,
}

impl WorldContinuationClock {
    pub(crate) fn new() -> Self {
        Self {
            epoch: Instant::now(),
            last_ms: AtomicU64::new(0),
            crud_lock: Mutex::new(()),
            reads: Default::default(),
            #[cfg(test)]
            override_ms: AtomicU64::new(LIVE_CLOCK_SENTINEL),
        }
    }

    /// Monotonically non-decreasing millisecond reading from this world's
    /// continuation clock (or the controlled test override).
    pub(crate) fn now_ms(&self) -> u64 {
        #[cfg(test)]
        {
            let pinned = self.override_ms.load(Ordering::Acquire);
            if pinned != LIVE_CLOCK_SENTINEL {
                return pinned;
            }
        }
        let elapsed = u64::try_from(self.epoch.elapsed().as_millis()).unwrap_or(u64::MAX);
        let prev = self.last_ms.fetch_max(elapsed, Ordering::AcqRel);
        prev.max(elapsed)
    }

    /// Serialize multi-rank `/v1/continuations*` fan-out so every rank observes
    /// and commits concurrent mutations (alias rebinds, appends, deletes, full
    /// store checks) in the same total order with non-decreasing timestamps.
    pub(crate) fn lock_crud(&self) -> MutexGuard<'_, ()> {
        self.crud_lock
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    #[cfg(test)]
    pub(crate) fn set_clock_ms(&self, now_ms: u64) {
        assert_ne!(
            now_ms, LIVE_CLOCK_SENTINEL,
            "u64::MAX is reserved as the live-clock sentinel"
        );
        self.override_ms.store(now_ms, Ordering::Release);
    }

    #[cfg(test)]
    pub(crate) fn clear_clock_override(&self) {
        self.override_ms
            .store(LIVE_CLOCK_SENTINEL, Ordering::Release);
    }
}

/// Extract the world-stamped `X-Ember-Continuation-Clock-Ms` millisecond value
/// from a raw HTTP header block. Rejects empty, signed, non-decimal, or
/// overflowing values by returning `None`.
pub(crate) fn parse_continuation_clock_header(headers: &str) -> Option<u64> {
    for line in headers.lines() {
        let line = line.trim_end_matches('\r');
        let Some((name, value)) = line.split_once(':') else {
            continue;
        };
        if name.trim().eq_ignore_ascii_case(CONTINUATION_CLOCK_HEADER) {
            let trimmed = value.trim();
            if !trimmed.is_empty() && trimmed.bytes().all(|b| b.is_ascii_digit()) {
                return trimmed.parse::<u64>().ok();
            }
            return None;
        }
    }
    None
}

/// Resolve the effective continuation clock for one request.
///
/// Only world-backed rank servers (`world == true`, reachable exclusively via
/// the loopback `world_proxy` that strips untrusted public copies of the
/// header) honor `X-Ember-Continuation-Clock-Ms`. Standalone single-rank
/// servers (`world == false`) always use `fallback_now_ms`.
pub(crate) fn effective_continuation_now_ms(
    world: bool,
    headers: &str,
    fallback_now_ms: u64,
) -> u64 {
    if world {
        parse_continuation_clock_header(headers).unwrap_or(fallback_now_ms)
    } else {
        fallback_now_ms
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serve::continuations::{ContinuationStore, PinBasis};
    use serde_json::json;

    #[test]
    fn parse_clock_header_handles_case_whitespace_and_rejects_malformed() {
        assert_eq!(
            parse_continuation_clock_header(
                "Host: 127.0.0.1\r\nx-ember-continuation-clock-ms:  42000 \r\n"
            ),
            Some(42_000)
        );
        assert_eq!(
            parse_continuation_clock_header("X-Ember-Continuation-Clock-Ms: 0\n"),
            Some(0)
        );
        assert_eq!(
            parse_continuation_clock_header("Authorization: Bearer x\r\n"),
            None
        );
        for bad in [
            "X-Ember-Continuation-Clock-Ms:\r\n",
            "X-Ember-Continuation-Clock-Ms: -1\r\n",
            "X-Ember-Continuation-Clock-Ms: +10\r\n",
            "X-Ember-Continuation-Clock-Ms: 12.5\r\n",
            "X-Ember-Continuation-Clock-Ms: 0x10\r\n",
            "X-Ember-Continuation-Clock-Ms: 999999999999999999999999\r\n",
        ] {
            assert_eq!(parse_continuation_clock_header(bad), None, "bad={bad:?}");
        }
    }

    #[test]
    fn effective_clock_honors_world_stamp_and_rejects_standalone_forgery() {
        let stamped = "X-Ember-Continuation-Clock-Ms: 1000\r\n";
        assert_eq!(effective_continuation_now_ms(true, stamped, 99_999), 1_000);
        assert_eq!(effective_continuation_now_ms(true, "", 99_999), 99_999);
        assert_eq!(
            effective_continuation_now_ms(false, stamped, 99_999),
            99_999,
            "standalone single-rank server must ignore forged clock header"
        );
    }

    #[test]
    fn world_continuation_clock_override_and_monotonic_live_reads() {
        let clock = WorldContinuationClock::new();
        let t0 = clock.now_ms();
        let t1 = clock.now_ms();
        assert!(t1 >= t0, "live clock must be monotonically non-decreasing");
        clock.set_clock_ms(12_345);
        assert_eq!(clock.now_ms(), 12_345);
        clock.set_clock_ms(67_890);
        assert_eq!(clock.now_ms(), 67_890);
        clock.clear_clock_override();
        assert!(clock.now_ms() >= t1);
    }

    #[test]
    fn skewed_rank_stores_agree_on_ttl_boundary_with_world_clock() {
        let rank0 = ContinuationStore::default();
        let rank1 = ContinuationStore::default();
        let rank0_local_ms = 1_000_u64;
        let rank1_local_ms = 50_000_u64; // 49 s rank-local clock skew

        let create_body = json!({
            "name": "repo-root",
            "ttl_secs": 5,
            "messages": [
                {"role": "system", "content": "canonical system"},
                {"role": "user", "content": "canonical repo snapshot"}
            ]
        });
        let basis = |_: &[serde_json::Value],
                     _: Option<&[serde_json::Value]>,
                     _: Option<crate::prefix_cache::CacheSalt>,
                     _: bool,
                     _: Option<&[u32]>| PinBasis {
            token_count: 128,
            pin_keys: Vec::new(),
        };

        // World stamps t = 1_000 on create -> expires_at_ms = 6_000 on both ranks.
        let create_hdr = format!("{CONTINUATION_CLOCK_HEADER}: 1000\r\n");
        let t0 = effective_continuation_now_ms(true, &create_hdr, rank0_local_ms);
        let t1 = effective_continuation_now_ms(true, &create_hdr, rank1_local_ms);
        let m0 = rank0
            .create_or_append(&create_body, None, "tenant-a", &create_hdr, t0, basis)
            .unwrap();
        let m1 = rank1
            .create_or_append(&create_body, None, "tenant-a", &create_hdr, t1, basis)
            .unwrap();
        assert_eq!(m0, m1);

        // At t = 5_999 (1 ms before expiry), both ranks return 200 & identical list/expansion.
        let live_hdr = format!("{CONTINUATION_CLOCK_HEADER}: 5999\r\n");
        let g0 = rank0
            .get(
                "repo-root",
                "tenant-a",
                effective_continuation_now_ms(true, &live_hdr, rank0_local_ms + 9_000),
            )
            .unwrap();
        let g1 = rank1
            .get(
                "repo-root",
                "tenant-a",
                effective_continuation_now_ms(true, &live_hdr, rank1_local_ms + 9_000),
            )
            .unwrap();
        assert_eq!(g0, g1);

        let mut req0 = json!({
            "continuation_id": "repo-root",
            "messages": [{"role": "user", "content": "delta"}]
        });
        let mut req1 = req0.clone();
        assert!(rank0
            .expand_chat_request(
                &mut req0,
                "tenant-a",
                &live_hdr,
                effective_continuation_now_ms(true, &live_hdr, rank0_local_ms + 9_000)
            )
            .unwrap());
        assert!(rank1
            .expand_chat_request(
                &mut req1,
                "tenant-a",
                &live_hdr,
                effective_continuation_now_ms(true, &live_hdr, rank1_local_ms + 9_000)
            )
            .unwrap());
        assert_eq!(req0, req1);

        // Background KV eviction reading a live clock at t = 6_000 unpins
        // expired anchors without destructively purging records needed by an
        // in-flight request stamped t = 5_999.
        let mut pinned_body = create_body.clone();
        pinned_body["name"] = json!("pinned-root");
        pinned_body["pinned"] = json!(true);
        let pin_basis = |_: &[serde_json::Value],
                         _: Option<&[serde_json::Value]>,
                         _: Option<crate::prefix_cache::CacheSalt>,
                         _: bool,
                         _: Option<&[u32]>| PinBasis {
            token_count: 128,
            pin_keys: vec![([1u8; 32], [2u8; 16])],
        };
        rank0
            .create_or_append(&pinned_body, None, "tenant-a", &create_hdr, t0, pin_basis)
            .unwrap();
        rank1
            .create_or_append(&pinned_body, None, "tenant-a", &create_hdr, t1, pin_basis)
            .unwrap();
        assert!(rank0.snapshot_pinned_anchors(5_999).is_some());
        assert!(rank0.snapshot_pinned_anchors(6_000).is_none());
        assert_eq!(
            rank0
                .get(
                    "pinned-root",
                    "tenant-a",
                    effective_continuation_now_ms(true, &live_hdr, rank0_local_ms + 9_000),
                )
                .unwrap(),
            rank1
                .get(
                    "pinned-root",
                    "tenant-a",
                    effective_continuation_now_ms(true, &live_hdr, rank1_local_ms + 9_000),
                )
                .unwrap()
        );

        // One rank processes a newer chat before the other rank's delayed
        // GET. Neither a hit on a different root nor an expired lookup may
        // erase an earlier request's still-live continuation.
        let mut other = create_body.clone();
        other["name"] = json!("other");
        other["ttl_secs"] = json!(10);
        for store in [&rank0, &rank1] {
            store
                .create_or_append(&other, None, "tenant-a", &create_hdr, t0, basis)
                .unwrap();
        }
        let early = rank0.get("repo-root", "tenant-a", 5_999).unwrap();
        let mut chat = json!({"continuation_id":"other"});
        assert!(rank1
            .expand_chat_request(&mut chat, "tenant-a", "", 6_001)
            .unwrap());
        let mut expired = json!({"continuation_id":"repo-root"});
        assert_eq!(
            rank1
                .expand_chat_request(&mut expired, "tenant-a", "", 6_000)
                .unwrap_err()
                .status,
            404
        );
        assert_eq!(rank1.get("repo-root", "tenant-a", 5_999).unwrap(), early);
        for store in [&rank0, &rank1] {
            store.delete("other", "tenant-a", 5_999).unwrap();
        }

        // At t = 6_000 (exact expiry), both ranks unanimously return 404 and empty list.
        let exp_hdr = format!("{CONTINUATION_CLOCK_HEADER}: 6000\r\n");
        let e0 = rank0
            .get(
                "repo-root",
                "tenant-a",
                effective_continuation_now_ms(true, &exp_hdr, rank0_local_ms),
            )
            .unwrap_err();
        let e1 = rank1
            .get(
                "repo-root",
                "tenant-a",
                effective_continuation_now_ms(true, &exp_hdr, rank1_local_ms),
            )
            .unwrap_err();
        assert_eq!(e0.status, 404);
        assert_eq!(e1.status, 404);
        assert_eq!(
            rank0.list(
                "tenant-a",
                effective_continuation_now_ms(true, &exp_hdr, rank0_local_ms)
            ),
            rank1.list(
                "tenant-a",
                effective_continuation_now_ms(true, &exp_hdr, rank1_local_ms)
            )
        );
        assert_eq!(
            rank0.list("tenant-a", 6_000)["data"]
                .as_array()
                .unwrap()
                .len(),
            0
        );

        // Standalone server (world == false) refuses a forged clock attempting to resurrect.
        let standalone = ContinuationStore::default();
        standalone
            .create_or_append(&create_body, None, "tenant-a", "", 1_000, basis)
            .unwrap();
        let forged = format!("{CONTINUATION_CLOCK_HEADER}: 0\r\n");
        let err = standalone
            .get(
                "repo-root",
                "tenant-a",
                effective_continuation_now_ms(false, &forged, 6_000),
            )
            .unwrap_err();
        assert_eq!(err.status, 404);
    }
}
