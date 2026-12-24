//! Lock-free live prefill and decode token counters plus trailing rolling-window
//! throughput gauges (`david/ember#2334`).
//!
//! Ember's finished-request counters (`ember_prompt_tokens_total`,
//! `ember_completion_tokens_total`, `ember_cached_tokens_total`,
//! `ember_uncached_prompt_tokens_total`) move only when a request completes so
//! they match `[ request ]` logs one-for-one. For live 1 s benchmarking scrapes
//! (matching Hyperflare's `flare_prefill_tokens_total` and
//! `flare_generated_tokens_total`), this module maintains lock-free per-step
//! monotonic counters and a trailing 2-second rolling rate ring:
//!
//! - `ember_prefill_tokens_total` (counter, `Scope::Sum`) — uncached prompt
//!   tokens executed by completed prefill rungs/cohorts.
//! - `ember_decode_tokens_total` (counter, `Scope::Sum`) — output tokens
//!   committed across prefill first-token, dense decode, and speculative rounds.
//! - `ember_prefill_cached_tokens_total` (counter, `Scope::Sum`) — KV-cached
//!   prompt tokens reused by settled prefills.
//! - `ember_live_prefill_tokens_per_second` (gauge, `Scope::Sum`) — trailing
//!   2-second live uncached prefill tok/s, decaying cleanly to `0.0` when idle.
//! - `ember_live_decode_tokens_per_second` (gauge, `Scope::Sum`) — trailing
//!   2-second live committed decode tok/s, decaying cleanly to `0.0` when idle.
//!
//! Every update is lock-free (`AtomicU64` with `Ordering::Relaxed`), performs
//! zero heap allocation, and uses zero `unsafe`. In DP-EP Narrow (TP/CP) mode,
//! only each lane's `owner_rank` records tokens so `world_proxy`'s `Scope::Sum`
//! across ranks yields the exact 1× fleet total.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use crate::protocols::{push_f64_fixed6_str, push_json_f64_str, push_u64_str};

const WINDOW_BUCKETS: usize = 8;
const TICK_NANOS: u128 = 250_000_000;
const TICK_SECS: f64 = 0.25;

/// Fixed-size lock-free sliding-window rate accumulator (`8 × 250 ms = 2.0 s`).
///
/// Each bucket packs `(slot_tick: u32) << 32 | (tokens: u32)`, where
/// `slot_tick = tick + 1` so `0` unambiguously marks an unwritten bucket.
#[derive(Debug)]
struct RollingRateRing {
    buckets: [AtomicU64; WINDOW_BUCKETS],
}

impl Default for RollingRateRing {
    fn default() -> Self {
        Self {
            buckets: std::array::from_fn(|_| AtomicU64::new(0)),
        }
    }
}

impl RollingRateRing {
    #[inline]
    fn tick_and_frac(origin: Instant, now: Instant) -> (u32, f64, f64) {
        let elapsed_ns = now.saturating_duration_since(origin).as_nanos();
        let tick = (elapsed_ns / TICK_NANOS).min(u32::MAX as u128) as u32;
        let frac_secs = (elapsed_ns % TICK_NANOS) as f64 / 1_000_000_000.0;
        let elapsed_secs = elapsed_ns as f64 / 1_000_000_000.0;
        (tick, frac_secs, elapsed_secs)
    }

    #[inline]
    fn record_at(&self, origin: Instant, now: Instant, delta: u64) {
        if delta == 0 {
            return;
        }
        let (tick, _, _) = Self::tick_and_frac(origin, now);
        let slot_tick = tick.saturating_add(1);
        let idx = (tick as usize) % WINDOW_BUCKETS;
        let delta_u32 = u32::try_from(delta).unwrap_or(u32::MAX);
        let cell = &self.buckets[idx];
        let mut cur = cell.load(Ordering::Relaxed);
        loop {
            let cur_tick = (cur >> 32) as u32;
            let next = if cur_tick == slot_tick {
                let summed = (cur as u32).saturating_add(delta_u32);
                ((slot_tick as u64) << 32) | u64::from(summed)
            } else if cur_tick < slot_tick {
                ((slot_tick as u64) << 32) | u64::from(delta_u32)
            } else {
                // Another update already stamped a newer tick in this slot.
                return;
            };
            match cell.compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => return,
                Err(observed) => cur = observed,
            }
        }
    }

    fn sum_active_at(&self, origin: Instant, now: Instant) -> (u64, f64, f64, u32) {
        let (tick, frac_secs, elapsed_secs) = Self::tick_and_frac(origin, now);
        let cur_slot_tick = tick.saturating_add(1);
        let mut total = 0u64;
        for cell in &self.buckets {
            let raw = cell.load(Ordering::Relaxed);
            let b_tick = (raw >> 32) as u32;
            if b_tick != 0
                && b_tick <= cur_slot_tick
                && cur_slot_tick - b_tick < WINDOW_BUCKETS as u32
            {
                total = total.saturating_add(u64::from(raw as u32));
            }
        }
        (total, frac_secs, elapsed_secs, tick)
    }

    fn rate_at(&self, origin: Instant, now: Instant) -> f64 {
        let (total, frac_secs, elapsed_secs, _) = self.sum_active_at(origin, now);
        if total == 0 {
            return 0.0;
        }
        // `WINDOW_BUCKETS - 1` complete past buckets plus the elapsed fraction
        // of the current bucket yields an unbiased, jitter-free rate across
        // tick rollovers, clamped below at one tick right after boot.
        let full_window_secs = ((WINDOW_BUCKETS - 1) as f64 * TICK_SECS) + frac_secs;
        let denom = elapsed_secs.min(full_window_secs).max(TICK_SECS);
        total as f64 / denom
    }

    fn has_active_at(&self, origin: Instant, now: Instant) -> bool {
        self.sum_active_at(origin, now).0 > 0
    }
}

/// Lock-free live per-step token counters embedded in `PhaseCounters`.
#[derive(Debug)]
pub(crate) struct LiveTokenCounters {
    origin: Instant,
    prefill_tokens: AtomicU64,
    decode_tokens: AtomicU64,
    cached_prompt_tokens: AtomicU64,
    prefill_rate: RollingRateRing,
    decode_rate: RollingRateRing,
}

impl Default for LiveTokenCounters {
    fn default() -> Self {
        Self::new_at(Instant::now())
    }
}

impl LiveTokenCounters {
    pub(crate) fn new_at(origin: Instant) -> Self {
        Self {
            origin,
            prefill_tokens: AtomicU64::new(0),
            decode_tokens: AtomicU64::new(0),
            cached_prompt_tokens: AtomicU64::new(0),
            prefill_rate: RollingRateRing::default(),
            decode_rate: RollingRateRing::default(),
        }
    }

    /// Record uncached prompt tokens executed by a completed prefill rung or cohort.
    #[inline]
    pub(crate) fn record_prefill(&self, tokens: u64) {
        if tokens == 0 {
            return;
        }
        self.record_prefill_at(Instant::now(), tokens);
    }

    #[inline]
    pub(crate) fn record_prefill_at(&self, now: Instant, tokens: u64) {
        if tokens == 0 {
            return;
        }
        self.prefill_tokens.fetch_add(tokens, Ordering::Relaxed);
        self.prefill_rate.record_at(self.origin, now, tokens);
    }

    /// Record output tokens committed by a prefill sample, dense step, or MTP round.
    #[inline]
    pub(crate) fn record_decode(&self, tokens: u64) {
        if tokens == 0 {
            return;
        }
        self.record_decode_at(Instant::now(), tokens);
    }

    #[inline]
    pub(crate) fn record_decode_at(&self, now: Instant, tokens: u64) {
        if tokens == 0 {
            return;
        }
        self.decode_tokens.fetch_add(tokens, Ordering::Relaxed);
        self.decode_rate.record_at(self.origin, now, tokens);
    }

    /// Record KV-cached prompt tokens reused once a lane's prefill settles without
    /// a refused restore.
    #[inline]
    pub(crate) fn record_cached_prompt(&self, tokens: u64) {
        if tokens == 0 {
            return;
        }
        self.cached_prompt_tokens
            .fetch_add(tokens, Ordering::Relaxed);
    }

    /// Capture a consistent point-in-time snapshot of all live token metrics.
    pub(crate) fn snapshot(&self) -> LiveTokenSnapshot {
        self.snapshot_at(Instant::now())
    }

    pub(crate) fn snapshot_at(&self, now: Instant) -> LiveTokenSnapshot {
        LiveTokenSnapshot {
            prefill_tokens: self.prefill_tokens.load(Ordering::Relaxed),
            decode_tokens: self.decode_tokens.load(Ordering::Relaxed),
            cached_prompt_tokens: self.cached_prompt_tokens.load(Ordering::Relaxed),
            prefill_tokens_per_second: self.prefill_rate.rate_at(self.origin, now),
            decode_tokens_per_second: self.decode_rate.rate_at(self.origin, now),
        }
    }

    /// Compact cache-invalidation fingerprint for `/metrics` scrapes.
    ///
    /// Changes immediately whenever any live token counter increments, and every
    /// 250 ms while either rolling rate window is still non-zero (so live rates
    /// decay smoothly to `0.0` without re-rendering once idle).
    pub(crate) fn scrape_sig(&self) -> u64 {
        self.scrape_sig_at(Instant::now())
    }

    pub(crate) fn scrape_sig_at(&self, now: Instant) -> u64 {
        let p = self.prefill_tokens.load(Ordering::Relaxed);
        let d = self.decode_tokens.load(Ordering::Relaxed);
        let c = self.cached_prompt_tokens.load(Ordering::Relaxed);
        let active_tick = if self.prefill_rate.has_active_at(self.origin, now)
            || self.decode_rate.has_active_at(self.origin, now)
        {
            u64::from(
                RollingRateRing::tick_and_frac(self.origin, now)
                    .0
                    .saturating_add(1),
            )
        } else {
            0
        };
        mix_sig([p, d, c, active_tick])
    }
}

#[inline]
pub(crate) fn mix_sig(words: [u64; 4]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for w in words {
        h ^= w;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// Pure-value snapshot of [`LiveTokenCounters`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct LiveTokenSnapshot {
    pub(crate) prefill_tokens: u64,
    pub(crate) decode_tokens: u64,
    pub(crate) cached_prompt_tokens: u64,
    pub(crate) prefill_tokens_per_second: f64,
    pub(crate) decode_tokens_per_second: f64,
}

/// Append live prefill/decode token counters and rolling throughput gauges to
/// Prometheus exposition text.
pub(crate) fn render_prometheus(body: &mut String, live: LiveTokenSnapshot) {
    body.push_str(
        "# HELP ember_prefill_tokens_total Live cumulative uncached prompt tokens executed by completed prefill launches (updates per rung/cohort, not on request finish).\n\
         # TYPE ember_prefill_tokens_total counter\n\
         ember_prefill_tokens_total ",
    );
    push_u64_str(body, live.prefill_tokens);
    body.push_str(
        "\n# HELP ember_decode_tokens_total Live cumulative output tokens committed across prefill first-token, dense decode, and speculative rounds (updates per step/round, not on request finish).\n\
         # TYPE ember_decode_tokens_total counter\n\
         ember_decode_tokens_total ",
    );
    push_u64_str(body, live.decode_tokens);
    body.push_str(
        "\n# HELP ember_prefill_cached_tokens_total Live cumulative KV-cached prompt tokens reused by settled prefills (updates at prefill completion, not on request finish).\n\
         # TYPE ember_prefill_cached_tokens_total counter\n\
         ember_prefill_cached_tokens_total ",
    );
    push_u64_str(body, live.cached_prompt_tokens);
    body.push_str(
        "\n# HELP ember_live_prefill_tokens_per_second Live trailing 2-second prefill throughput in uncached prompt tokens per second.\n\
         # TYPE ember_live_prefill_tokens_per_second gauge\n\
         ember_live_prefill_tokens_per_second ",
    );
    push_f64_fixed6_str(body, live.prefill_tokens_per_second);
    body.push_str(
        "\n# HELP ember_live_decode_tokens_per_second Live trailing 2-second decode throughput in committed output tokens per second.\n\
         # TYPE ember_live_decode_tokens_per_second gauge\n\
         ember_live_decode_tokens_per_second ",
    );
    push_f64_fixed6_str(body, live.decode_tokens_per_second);
    body.push('\n');
}

/// Zero-DOM JSON string writer matching [`render_json`] key-for-key.
pub(crate) fn write_json_fields(out: &mut String, live: LiveTokenSnapshot) {
    out.push_str(",\"ember_prefill_tokens_total\":");
    push_u64_str(out, live.prefill_tokens);
    out.push_str(",\"ember_decode_tokens_total\":");
    push_u64_str(out, live.decode_tokens);
    out.push_str(",\"ember_prefill_cached_tokens_total\":");
    push_u64_str(out, live.cached_prompt_tokens);
    out.push_str(",\"ember_live_prefill_tokens_per_second\":");
    push_json_f64_str(out, live.prefill_tokens_per_second);
    out.push_str(",\"ember_live_decode_tokens_per_second\":");
    push_json_f64_str(out, live.decode_tokens_per_second);
}

/// DOM JSON builder matching [`write_json_fields`] identically.
pub(crate) fn render_json(
    map: &mut serde_json::Map<String, serde_json::Value>,
    live: LiveTokenSnapshot,
) {
    map.insert(
        "ember_prefill_tokens_total".into(),
        live.prefill_tokens.into(),
    );
    map.insert(
        "ember_decode_tokens_total".into(),
        live.decode_tokens.into(),
    );
    map.insert(
        "ember_prefill_cached_tokens_total".into(),
        live.cached_prompt_tokens.into(),
    );
    map.insert(
        "ember_live_prefill_tokens_per_second".into(),
        live.prefill_tokens_per_second.into(),
    );
    map.insert(
        "ember_live_decode_tokens_per_second".into(),
        live.decode_tokens_per_second.into(),
    );
}

impl super::MetricsSnapshotInput {
    /// Live cache-invalidation fingerprint covering step-level phase and live
    /// token counters so `/metrics` reflects mid-wave prefill chunks and decode
    /// rounds immediately without waiting for wave completion.
    pub(super) fn live_phase_sig(&self) -> u64 {
        let keep_alive = crate::world_proxy::keep_alive::keep_alive_metrics_snapshot();
        let mut sig = self.metrics.phase.live_scrape_sig();
        sig = mix_sig([
            sig,
            keep_alive.reused_total,
            keep_alive.connections_closed_total,
            self.metrics.prefix_guard_rejects.load(Ordering::Relaxed),
        ]);
        sig = mix_sig([
            sig,
            self.metrics.anchors_active.load(Ordering::Relaxed),
            self.metrics
                .continuations_delta_tokens_saved
                .load(Ordering::Relaxed),
            self.metrics
                .continuations_stored_count
                .load(Ordering::Relaxed),
        ]);
        mix_sig([
            sig,
            self.metrics
                .continuations_stored_bytes
                .load(Ordering::Relaxed),
            self.metrics.continuations_evictions.load(Ordering::Relaxed),
            self.metrics
                .continuations_budget_rejects
                .load(Ordering::Relaxed)
                ^ self
                    .metrics
                    .quarantined_unmapped_graphs
                    .load(Ordering::Relaxed)
                    .rotate_left(17),
        ])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn rolling_rate_is_unbiased_across_tick_rollovers_and_decays_to_zero_when_idle() {
        let origin = Instant::now();
        let counters = LiveTokenCounters::new_at(origin);
        assert_eq!(counters.snapshot_at(origin), LiveTokenSnapshot::default());

        // Steady stream: 1,000 prefill tokens and 250 decode tokens every 250 ms
        // => exact rates 4,000 tok/s prefill and 1,000 tok/s decode.
        for tick in 0..40u64 {
            let t = origin + Duration::from_millis(tick * 250 + 10);
            counters.record_prefill_at(t, 1_000);
            counters.record_decode_at(t, 250);
        }
        counters.record_cached_prompt(8_192);

        // Right at tick 40 start (t = 10.000 s): 7 complete buckets (ticks 33..=39)
        // over denominator 1.75 s => 7,000 / 1.75 = 4,000.0 tok/s.
        let t_edge = origin + Duration::from_millis(10_000);
        let s_edge = counters.snapshot_at(t_edge);
        assert_eq!(s_edge.prefill_tokens, 40_000);
        assert_eq!(s_edge.decode_tokens, 10_000);
        assert_eq!(s_edge.cached_prompt_tokens, 8_192);
        assert!(
            (s_edge.prefill_tokens_per_second - 4_000.0).abs() < 1e-6,
            "expected 4000.0 tok/s at rollover, got {}",
            s_edge.prefill_tokens_per_second
        );
        assert!(
            (s_edge.decode_tokens_per_second - 1_000.0).abs() < 1e-6,
            "expected 1000.0 tok/s at rollover, got {}",
            s_edge.decode_tokens_per_second
        );

        // Mid-tick with proportional arrivals in tick 40 (40% into tick 40 => +400 prefill).
        let t_mid = origin + Duration::from_millis(10_100);
        counters.record_prefill_at(t_mid, 400);
        counters.record_decode_at(t_mid, 100);
        let s_mid = counters.snapshot_at(t_mid);
        assert!(
            (s_mid.prefill_tokens_per_second - 4_000.0).abs() < 1e-6,
            "expected 4000.0 tok/s mid-tick, got {}",
            s_mid.prefill_tokens_per_second
        );
        assert!(
            (s_mid.decode_tokens_per_second - 1_000.0).abs() < 1e-6,
            "expected 1000.0 tok/s mid-tick, got {}",
            s_mid.decode_tokens_per_second
        );

        // After >= 2.0 s idle (tick 48+), rolling rates decay cleanly to 0.0
        // while cumulative counters preserve exact lifetime totals.
        let t_idle = origin + Duration::from_millis(12_500);
        let s_idle = counters.snapshot_at(t_idle);
        assert_eq!(s_idle.prefill_tokens, 40_400);
        assert_eq!(s_idle.decode_tokens, 10_100);
        assert_eq!(s_idle.cached_prompt_tokens, 8_192);
        assert_eq!(s_idle.prefill_tokens_per_second, 0.0);
        assert_eq!(s_idle.decode_tokens_per_second, 0.0);

        // Scrape signature stays constant once idle so front caching stays hot.
        let sig_idle_1 = counters.scrape_sig_at(t_idle);
        let sig_idle_2 = counters.scrape_sig_at(t_idle + Duration::from_secs(5));
        assert_eq!(sig_idle_1, sig_idle_2);
    }

    #[test]
    fn scrape_signature_invalidates_immediately_on_token_advance() {
        let origin = Instant::now();
        let counters = LiveTokenCounters::new_at(origin);
        let sig0 = counters.scrape_sig_at(origin + Duration::from_millis(100));
        counters.record_prefill_at(origin + Duration::from_millis(100), 4_096);
        let sig1 = counters.scrape_sig_at(origin + Duration::from_millis(100));
        assert_ne!(sig0, sig1);
        counters.record_decode_at(origin + Duration::from_millis(100), 16);
        let sig2 = counters.scrape_sig_at(origin + Duration::from_millis(100));
        assert_ne!(sig1, sig2);
        counters.record_cached_prompt(512);
        let sig3 = counters.scrape_sig_at(origin + Duration::from_millis(100));
        assert_ne!(sig2, sig3);
    }

    #[test]
    fn prometheus_and_json_renderers_agree_key_for_key() {
        let snap = LiveTokenSnapshot {
            prefill_tokens: 16_384,
            decode_tokens: 512,
            cached_prompt_tokens: 4_096,
            prefill_tokens_per_second: 12_345.5,
            decode_tokens_per_second: 678.25,
        };
        let mut prom = String::new();
        render_prometheus(&mut prom, snap);
        assert!(
            prom.contains("ember_prefill_tokens_total 16384\n"),
            "{prom}"
        );
        assert!(prom.contains("ember_decode_tokens_total 512\n"), "{prom}");
        assert!(
            prom.contains("ember_prefill_cached_tokens_total 4096\n"),
            "{prom}"
        );
        assert!(
            prom.contains("ember_live_prefill_tokens_per_second 12345.500000\n"),
            "{prom}"
        );
        assert!(
            prom.contains("ember_live_decode_tokens_per_second 678.250000\n"),
            "{prom}"
        );

        let mut json_str = String::from("{\"seed\":1");
        write_json_fields(&mut json_str, snap);
        json_str.push('}');
        let parsed_stream: serde_json::Value = serde_json::from_str(&json_str).unwrap();

        let mut map = serde_json::Map::new();
        map.insert("seed".into(), 1.into());
        render_json(&mut map, snap);
        let parsed_dom = serde_json::Value::Object(map);
        assert_eq!(parsed_stream, parsed_dom);
    }

    #[test]
    fn metrics_snapshot_reflects_live_prefill_and_decode_tokens_mid_wave_without_republish() {
        let snapshot = std::sync::Arc::new(crate::serve::front::MetricsSnapshot::default());
        let mut serving = crate::serve::tests::replay_dsv41_serving(&[], false);
        serving.metrics_snapshot = Some(std::sync::Arc::clone(&snapshot));
        serving.publish_metrics_snapshot();

        let initial = snapshot.load().expect("initial snapshot");
        assert!(initial.text.contains("ember_prefill_tokens_total 0\n"));
        assert!(initial.text.contains("ember_decode_tokens_total 0\n"));
        assert!(initial
            .text
            .contains("ember_prefill_cached_tokens_total 0\n"));
        assert!(initial.text.contains("ember_completion_tokens_total 0\n"));

        // Advance live prefill/decode/cached counters mid-wave WITHOUT finishing
        // any request and WITHOUT republishing `MetricsSnapshot`.
        serving.metrics.phase.live_tokens().record_prefill(4_096);
        serving.metrics.phase.live_tokens().record_decode(12);
        serving
            .metrics
            .phase
            .live_tokens()
            .record_cached_prompt(2_048);
        // Finished-request counters remain 0 until request completion, and
        // non-live snapshot fields (`requests`, `active_requests`) stay isolated.
        serving.metrics.requests = 777;
        serving
            .metrics
            .active_requests
            .store(99, std::sync::atomic::Ordering::Relaxed);

        let mid = snapshot.load().expect("mid-wave snapshot");
        assert!(
            mid.text.contains("ember_prefill_tokens_total 4096\n"),
            "expected live prefill tokens mid-wave: {}",
            mid.text
        );
        assert!(
            mid.text.contains("ember_decode_tokens_total 12\n"),
            "expected live decode tokens mid-wave: {}",
            mid.text
        );
        assert!(
            mid.text
                .contains("ember_prefill_cached_tokens_total 2048\n"),
            "expected live cached prompt tokens mid-wave: {}",
            mid.text
        );
        assert!(mid.text.contains("ember_completion_tokens_total 0\n"));
        assert!(mid.text.contains("ember_requests_total 0\n"));
        assert!(mid.text.contains("ember_active_requests 0\n"));

        let mid_json: serde_json::Value =
            serde_json::from_str(&mid.json).expect("valid mid-wave JSON");
        assert_eq!(mid_json["ember_prefill_tokens_total"], 4096);
        assert_eq!(mid_json["ember_decode_tokens_total"], 12);
        assert_eq!(mid_json["ember_prefill_cached_tokens_total"], 2048);
        assert!(
            mid_json["ember_live_prefill_tokens_per_second"]
                .as_f64()
                .unwrap_or(0.0)
                > 0.0,
            "expected positive live prefill tok/s gauge: {mid_json}"
        );
        assert!(
            mid_json["ember_live_decode_tokens_per_second"]
                .as_f64()
                .unwrap_or(0.0)
                > 0.0,
            "expected positive live decode tok/s gauge: {mid_json}"
        );
        assert_eq!(mid_json["ember_completion_tokens_total"], 0);
        assert_eq!(mid_json["ember_requests_total"], 0);
    }
}
