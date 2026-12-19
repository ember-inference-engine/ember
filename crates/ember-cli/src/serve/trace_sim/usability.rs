//! Rolling usability time-series (`ember-usability-timeseries/1`) and
//! continuous cold-arrival churn scheduling for `ember trace-sim`.
//!
//! Mirrors `tools/agent-replay/ladder_usability.py` (`david/ember#2172`) so
//! off-card CPU simulations across `C1..C2048` report the exact same 60 s
//! rolling metrics and continuous cold-churn mix as live card runs.

use std::collections::BTreeMap;
use std::sync::Arc;

use anyhow::{bail, Result};
use clap::ValueEnum;
use serde::Serialize;

use super::input::{fill_tokens, session_affinity_hash, tag_seed, PreparedTrace};
use super::metrics::{percentile, FleetCountersSnapshot, TurnRecord};

/// Schema identifier aligned with `tools/agent-replay/ladder_usability.py`.
pub(crate) const USABILITY_SCHEMA: &str = "ember-usability-timeseries/1";
pub(crate) const DEFAULT_USABILITY_WINDOW_S: f64 = 60.0;
pub(crate) const DEFAULT_USABILITY_STEP_S: f64 = 60.0;
pub(crate) const DEFAULT_COLD_CHURN_PERIOD_S: f64 = 60.0;
pub(crate) const DEFAULT_COLD_CHURN_SALT: &str = "sim-churn";
const KV_POLL_INTERVAL_US: u64 = 5_000_000;

/// Exact uncached-prompt TTFT bucket edges matching `ladder_usability.py`.
pub(crate) const DEFAULT_BUCKET_EDGES: &[usize] = &[128, 512, 2048, 4096, 32768];

/// Exact uncached-prompt TTFT bucket labels matching `ladder_usability.py` (`#2183`).
pub(crate) const TTFT_BUCKET_KEYS: &[&str] = &[
    "all",
    "fully_cold",
    "cold_churn_turn0",
    "<=128",
    "129-512",
    "513-2048",
    "2049-4096",
    "4097-32768",
    ">32768",
];

/// Where a continuous cold-churn session salts its opening turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, ValueEnum, Serialize)]
#[serde(rename_all = "kebab-case")]
pub(crate) enum ColdChurnScope {
    /// Salt token 0 so turn 0 is completely cold (`cached_tokens == 0`) while
    /// turns `1..K` chain off turn 0's newly cached KV prefix.
    #[default]
    Full,
    /// Keep the shared system+tools preamble intact and salt immediately after
    /// it so turn 0 hits only the shared head and misses the user prompt.
    AfterSystem,
}

impl ColdChurnScope {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::AfterSystem => "after-system",
        }
    }
}

/// Rolling usability window geometry.
#[derive(Debug, Clone, Copy)]
pub(crate) struct UsabilityConfig {
    pub(crate) window_s: f64,
    pub(crate) step_s: f64,
}

impl Default for UsabilityConfig {
    fn default() -> Self {
        Self {
            window_s: DEFAULT_USABILITY_WINDOW_S,
            step_s: DEFAULT_USABILITY_STEP_S,
        }
    }
}

impl UsabilityConfig {
    pub(crate) fn validate(self) -> Result<()> {
        if !self.window_s.is_finite() || self.window_s <= 0.0 {
            bail!(
                "--usability-window-s must be finite and > 0 (got {})",
                self.window_s
            );
        }
        if !self.step_s.is_finite() || self.step_s <= 0.0 {
            bail!(
                "--usability-step-s must be finite and > 0 (got {})",
                self.step_s
            );
        }
        Ok(())
    }
}

/// Continuous cold-arrival churn settings for the warm steady-state window.
#[derive(Debug, Clone)]
pub(crate) struct ColdChurnConfig {
    pub(crate) rate: f64,
    pub(crate) scope: ColdChurnScope,
    pub(crate) period_s: f64,
    pub(crate) salt_prefix: String,
}

impl Default for ColdChurnConfig {
    fn default() -> Self {
        Self {
            rate: 0.0,
            scope: ColdChurnScope::Full,
            period_s: DEFAULT_COLD_CHURN_PERIOD_S,
            salt_prefix: DEFAULT_COLD_CHURN_SALT.to_string(),
        }
    }
}

impl ColdChurnConfig {
    pub(crate) fn validate(&self) -> Result<()> {
        if !self.rate.is_finite() || !(0.0..=1.0).contains(&self.rate) {
            bail!(
                "--cold-churn-rate must be finite in [0.0, 1.0] (got {})",
                self.rate
            );
        }
        if !self.period_s.is_finite() || self.period_s <= 0.0 {
            bail!(
                "--cold-churn-period-s must be finite and > 0 (got {})",
                self.period_s
            );
        }
        if self.salt_prefix.trim().is_empty() || self.salt_prefix.chars().any(char::is_whitespace) {
            bail!(
                "--cold-churn-salt must be non-empty without whitespace (got {:?})",
                self.salt_prefix
            );
        }
        Ok(())
    }
}

/// Deterministic continuous cold-arrival scheduler mirroring
/// `tools/agent-replay/ladder_usability.py::ColdChurnController`.
#[derive(Debug, Clone)]
pub(crate) struct ColdChurnController {
    rate: f64,
    scope: ColdChurnScope,
    period_s: f64,
    salt_prefix: String,
    timed: bool,
    rate_per_s: f64,
    cold_starts: usize,
    warm_starts: usize,
    natural_draws: usize,
    cold_ordinal: usize,
    rotations_granted: usize,
}

impl ColdChurnController {
    pub(crate) fn new(cfg: &ColdChurnConfig, concurrency: usize, timed: bool) -> Self {
        let c = concurrency.max(1) as f64;
        let rate_per_s = if timed && cfg.rate > 0.0 && cfg.period_s > 0.0 {
            (cfg.rate * c) / cfg.period_s
        } else {
            0.0
        };
        Self {
            rate: cfg.rate,
            scope: cfg.scope,
            period_s: cfg.period_s,
            salt_prefix: cfg.salt_prefix.clone(),
            timed,
            rate_per_s,
            cold_starts: 0,
            warm_starts: 0,
            natural_draws: 0,
            cold_ordinal: 0,
            rotations_granted: 0,
        }
    }

    pub(crate) fn enabled(&self) -> bool {
        self.rate > 0.0
    }

    pub(crate) fn scope(&self) -> ColdChurnScope {
        self.scope
    }

    fn target_cold_starts(&self, elapsed_s: f64) -> usize {
        if self.rate_per_s <= 0.0 || elapsed_s <= 0.0 {
            return 0;
        }
        (elapsed_s * self.rate_per_s + 0.5).floor().max(0.0) as usize
    }

    /// Whether a warm lane completing a turn should rotate to a fresh cold session.
    pub(crate) fn should_rotate_warm_lane(&mut self, elapsed_s: f64) -> bool {
        if !self.timed || self.rate <= 0.0 {
            return false;
        }
        if self.cold_starts < self.target_cold_starts(elapsed_s) {
            self.cold_starts += 1;
            self.rotations_granted += 1;
            true
        } else {
            false
        }
    }

    /// Return a fresh unique cold-session salt tag, or `None` for a warm session.
    pub(crate) fn next_session_salt(
        &mut self,
        source_session_id: &str,
        session_index: usize,
        elapsed_s: f64,
        forced_cold: bool,
    ) -> Option<String> {
        if self.rate <= 0.0 {
            self.warm_starts += 1;
            return None;
        }
        if forced_cold {
            let seq = self.cold_ordinal;
            self.cold_ordinal += 1;
            return Some(format!("{}-c{seq}-{source_session_id}", self.salt_prefix));
        }
        if session_index == 0 {
            // Keep the t=0 launch warm so cold arrivals trickle continuously
            // rather than bursting at window open.
            self.warm_starts += 1;
            return None;
        }
        self.natural_draws += 1;
        let d = self.natural_draws as f64;
        let natural_trigger = (d * self.rate).floor() > ((d - 1.0) * self.rate).floor();
        let paced_trigger = self.timed && self.cold_starts < self.target_cold_starts(elapsed_s);
        if natural_trigger || paced_trigger {
            self.cold_starts += 1;
            let seq = self.cold_ordinal;
            self.cold_ordinal += 1;
            return Some(format!("{}-c{seq}-{source_session_id}", self.salt_prefix));
        }
        self.warm_starts += 1;
        None
    }
}

/// Materialize a brand-new cold session cloned from `base` with a unique
/// `affinity_hash` and freshly salted token sequence.
pub(crate) fn materialize_cold_churn_trace(
    base: &PreparedTrace,
    salt_tag: &str,
    scope: ColdChurnScope,
    page_tokens: usize,
    next_trace_idx: usize,
) -> PreparedTrace {
    let page = page_tokens.max(1);
    let new_id = format!("{}~cold-{salt_tag}", base.id);
    let new_source = format!("{}~cold-{salt_tag}", base.source_session);
    let max_prompt = base.full_tokens.len();
    let mut tokens = vec![0u32; max_prompt];
    let mut turns = base.turns.clone();

    let (shared_head, session_boundary) = match scope {
        ColdChurnScope::Full => {
            let seed = tag_seed(&format!("cold-full:{new_id}"));
            fill_tokens(&mut tokens, 0, max_prompt, seed);
            for t in &mut turns {
                let own_aligned = (t.prompt_tokens / page) * page;
                t.effective_shared_head = false;
                t.effective_session_boundary = own_aligned;
            }
            (false, 0)
        }
        ColdChurnScope::AfterSystem => {
            let keep_len = if base.shared_head {
                base.session_boundary.min(max_prompt)
            } else {
                0
            };
            if keep_len > 0 {
                tokens[..keep_len].copy_from_slice(&base.full_tokens[..keep_len]);
            }
            if keep_len < max_prompt {
                let seed = tag_seed(&format!("cold-after-sys:{new_id}"));
                fill_tokens(&mut tokens, keep_len, max_prompt, seed);
            }
            (base.shared_head, base.session_boundary)
        }
    };

    PreparedTrace {
        trace_idx: next_trace_idx,
        id: new_id.clone(),
        source_session: new_source,
        affinity_hash: session_affinity_hash(&new_id),
        shared_head,
        session_boundary,
        has_tools: base.has_tools,
        turns,
        full_tokens: Arc::new(tokens),
    }
}

/// Summary percentiles for latency series (ms).
#[derive(Debug, Clone, Default, Serialize)]
pub(crate) struct LatencyPercentiles {
    pub(crate) n: usize,
    pub(crate) p50: Option<f64>,
    pub(crate) p95: Option<f64>,
    pub(crate) p99: Option<f64>,
    pub(crate) max: Option<f64>,
}

/// Time-weighted mean and peak lane count in a rolling window.
#[derive(Debug, Clone, Default, Serialize)]
pub(crate) struct LaneOccupancy {
    pub(crate) mean: f64,
    pub(crate) peak: u32,
}

/// Free KV page summary over a rolling window.
#[derive(Debug, Clone, Default, Serialize)]
pub(crate) struct KvFreeStats {
    pub(crate) min: Option<usize>,
    pub(crate) mean: Option<f64>,
    pub(crate) last: Option<usize>,
}

/// Cached / snapshot backing KV page summary over a rolling window.
#[derive(Debug, Clone, Default, Serialize)]
pub(crate) struct KvGaugeStats {
    pub(crate) mean: Option<f64>,
    pub(crate) max: Option<u64>,
    pub(crate) last: Option<u64>,
}

/// One rolling window row in `ember-usability-timeseries/1` (parity with
/// `tools/agent-replay/ladder_usability.py::_compute_window_row`).
#[derive(Debug, Clone, Serialize)]
pub(crate) struct UsabilityWindowRow {
    pub(crate) t_start_s: f64,
    pub(crate) t_end_s: f64,
    pub(crate) window_s: f64,
    pub(crate) turns_started: usize,
    pub(crate) turns_first_output: usize,
    pub(crate) turns_completed: usize,
    pub(crate) turns_failed: usize,
    pub(crate) cold_churn_turns: usize,
    pub(crate) prompt_tokens: u64,
    pub(crate) cached_tokens: u64,
    pub(crate) prefill_tokens: u64,
    pub(crate) prefill_tok_s: f64,
    pub(crate) gen_tokens: u64,
    pub(crate) gen_tok_s: f64,
    pub(crate) server_prefill_tok_s: Option<f64>,
    pub(crate) server_gen_tok_s: Option<f64>,
    pub(crate) cached_pct: Option<f64>,
    pub(crate) ttft_ms_by_bucket: BTreeMap<String, LatencyPercentiles>,
    pub(crate) itl_ms: LatencyPercentiles,
    pub(crate) tpot_ms: LatencyPercentiles,
    pub(crate) active_decode_lanes: LaneOccupancy,
    pub(crate) queued_prefill_lanes: LaneOccupancy,
    pub(crate) free_kv_pages: KvFreeStats,
    pub(crate) free_kv_pct: Option<f64>,
    pub(crate) cached_kv_pages: KvGaugeStats,
    pub(crate) snapshot_backing_pages: KvGaugeStats,
    pub(crate) dedicated_snapshot_rows: KvGaugeStats,
    pub(crate) peer_block_cache_pages: KvGaugeStats,
    pub(crate) peer_block_cache_reclaimable_pages: KvGaugeStats,
    pub(crate) host_cache_rows: KvGaugeStats,
    pub(crate) host_cache_memory_records: KvGaugeStats,
    pub(crate) host_cache_disk_records: KvGaugeStats,
    pub(crate) host_cache_parked_records: KvGaugeStats,
    pub(crate) host_cache_memory_bytes: KvGaugeStats,
    pub(crate) host_cache_disk_bytes: KvGaugeStats,
    pub(crate) host_cache_bytes_in_mb_s: Option<f64>,
    pub(crate) host_cache_bytes_out_mb_s: Option<f64>,
    pub(crate) snapshot_overflow_host_rows: KvGaugeStats,
    pub(crate) snapshot_overflow_host_rows_capacity: KvGaugeStats,
    pub(crate) host_restores_per_min: Option<f64>,
    pub(crate) host_restores_delta: Option<f64>,
    pub(crate) host_dram_restores_per_min: Option<f64>,
    pub(crate) host_dram_restores_delta: Option<f64>,
    pub(crate) overflow_restores_delta: Option<f64>,
    pub(crate) evictions_per_min: f64,
    pub(crate) evictions_delta: Option<f64>,
}

/// Roll-up summary across all rolling windows of a phase (parity with
/// `tools/agent-replay/ladder_usability.py::_build_timeseries`).
///
/// Note on JSON report schema (`ember-usability-timeseries/1`, `#2192`):
/// `window_count` serializes as `"windows"`, `max_evictions_per_min` serializes
/// as `"peak_evictions_per_min"`, and `itl_ms.n` counts per-lane decode step
/// intervals (matching `ladder_usability.py`), so post-`#2192` reports match
/// live `ladder.py` JSON rather than legacy pre-`#2192` `trace-sim` field names.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct UsabilitySummary {
    #[serde(rename = "windows")]
    pub(crate) window_count: usize,
    pub(crate) prefill_tok_s: Option<f64>,
    pub(crate) gen_tok_s: Option<f64>,
    pub(crate) server_prefill_tok_s: Option<f64>,
    pub(crate) server_gen_tok_s: Option<f64>,
    pub(crate) cached_pct: Option<f64>,
    pub(crate) peak_prefill_tok_s: f64,
    pub(crate) peak_gen_tok_s: f64,
    pub(crate) worst_ttft_p95_ms: Option<f64>,
    pub(crate) worst_ttft_p99_ms: Option<f64>,
    pub(crate) worst_itl_p95_ms: Option<f64>,
    pub(crate) peak_active_decode_lanes: u32,
    pub(crate) peak_queued_prefill_lanes: u32,
    pub(crate) min_free_kv_pages: Option<usize>,
    pub(crate) max_cached_kv_pages: Option<u64>,
    pub(crate) max_snapshot_backing_pages: Option<u64>,
    pub(crate) max_dedicated_snapshot_rows: Option<u64>,
    pub(crate) max_peer_block_cache_pages: Option<u64>,
    pub(crate) max_peer_block_cache_reclaimable_pages: Option<u64>,
    pub(crate) max_host_cache_rows: Option<u64>,
    pub(crate) max_host_cache_memory_records: Option<u64>,
    pub(crate) max_host_cache_disk_records: Option<u64>,
    pub(crate) max_host_cache_parked_records: Option<u64>,
    pub(crate) max_host_cache_memory_bytes: Option<u64>,
    pub(crate) max_host_cache_disk_bytes: Option<u64>,
    /// Peak of rolling-window average host-cache ingest rates (MiB/s); reflects
    /// window-averaged peaks rather than sub-window bursts (parity with
    /// `ladder_usability.py` `#2193 rev=8505` Note 3).
    pub(crate) max_host_cache_bytes_in_mb_s: Option<f64>,
    /// Peak of rolling-window average host-cache egress rates (MiB/s); reflects
    /// window-averaged peaks rather than sub-window bursts (parity with
    /// `ladder_usability.py` `#2193 rev=8505` Note 3).
    pub(crate) max_host_cache_bytes_out_mb_s: Option<f64>,
    pub(crate) total_host_restores: Option<f64>,
    pub(crate) total_host_dram_restores: Option<f64>,
    pub(crate) peak_host_restores_per_min: Option<f64>,
    #[serde(rename = "peak_evictions_per_min")]
    pub(crate) max_evictions_per_min: f64,
    pub(crate) ttft_ms_by_bucket: BTreeMap<String, LatencyPercentiles>,
    pub(crate) itl_ms: LatencyPercentiles,
    pub(crate) tpot_ms: LatencyPercentiles,
}

/// Complete rolling usability time-series for one phase (`warm` or `measured`).
#[derive(Debug, Clone, Serialize)]
pub(crate) struct UsabilityTimeSeries {
    pub(crate) schema: &'static str,
    pub(crate) pass: &'static str,
    pub(crate) concurrency: usize,
    pub(crate) runtime: &'static str,
    /// `"dedicated"` on paged Ember boots (non-aliased GPU state rows, so
    /// `snapshot_backing_pages == 0` while `dedicated_snapshot_rows` tracks live
    /// rows) or `"aliased"` when VMM KV-page snapshot aliasing is enabled.
    pub(crate) snapshot_backing_mode: &'static str,
    pub(crate) window_s: f64,
    pub(crate) step_s: f64,
    pub(crate) duration_s: f64,
    pub(crate) bucket_edges: Vec<usize>,
    pub(crate) windows: Vec<UsabilityWindowRow>,
    pub(crate) summary: UsabilitySummary,
}

/// Realized cold-churn vs warm-lane summary for a measured window (parity with
/// `tools/agent-replay/ladder_usability.py::summarize_cold_churn`).
///
/// Note on JSON report schema (`#2192`): `cold_turns_completed` serializes as
/// `"turns_completed"` to match `ladder_usability.py` identically.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct ColdChurnSummary {
    pub(crate) rate: f64,
    pub(crate) scope: &'static str,
    pub(crate) period_s: f64,
    pub(crate) salt_prefix: String,
    pub(crate) cold_sessions_started: usize,
    pub(crate) warm_sessions_started: usize,
    pub(crate) rotations_granted: usize,
    #[serde(rename = "turns_completed")]
    pub(crate) cold_turns_completed: usize,
    pub(crate) cold_churn_turn0_turns_completed: usize,
    pub(crate) warm_turns_completed: usize,
    pub(crate) cold_turn_share_pct: Option<f64>,
    pub(crate) realized_cached_pct: Option<f64>,
    pub(crate) cold_churn_cached_pct: Option<f64>,
    pub(crate) cold_churn_turn0_cached_pct: Option<f64>,
    pub(crate) warm_cached_pct: Option<f64>,
    pub(crate) cold_churn_ttft_ms: LatencyPercentiles,
    pub(crate) cold_churn_turn0_ttft_ms: LatencyPercentiles,
    pub(crate) warm_ttft_ms: LatencyPercentiles,
}

/// Active turn lifecycle interval for exact sweep-line occupancy (`[started_s,
/// first_output_s)` queued/prefill and `[first_output_s, end_s)` active decode),
/// matching `tools/agent-replay/ladder_usability.py::_interval_occupancy`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct TurnLifecycleInterval {
    pub(crate) started_s: f64,
    pub(crate) first_output_s: Option<f64>,
    pub(crate) finished_s: Option<f64>,
}

/// Run-length compressed per-lane post-TTFT decode step inter-token-latency
/// intervals (each lane advancing on a decode step contributes `sample_count += 1`,
/// matching `ladder_usability.py` ITL interval counting, NOT generated token counts).
#[derive(Debug, Clone, Copy)]
struct ItlStepSample {
    rel_us: u64,
    delta_us: u32,
    sample_count: u32,
}

#[derive(Debug, Clone, Copy)]
struct KvSample {
    rel_us: u64,
    kv_capacity_pages: usize,
    free_kv_pages: usize,
    cached_kv_pages: u64,
    snapshot_backing_pages: u64,
    dedicated_snapshot_rows: u64,
    peer_block_cache_pages: u64,
    peer_block_cache_reclaimable_pages: u64,
    host_cache_rows: u64,
    host_cache_memory_records: u64,
    host_cache_memory_bytes: u64,
    host_cache_bytes_in_cum: u64,
    host_cache_bytes_out_cum: u64,
    snapshot_overflow_host_rows: u64,
    snapshot_overflow_host_rows_capacity: u64,
    host_restores_cum: u64,
    host_dram_restores_cum: u64,
    overflow_restores_cum: u64,
    evictions_cum: u64,
}

/// Metadata passed into [`PhaseUsabilityRecorder::finalize`] to emit exact
/// `ember-usability-timeseries/1` top-level metadata.
#[derive(Debug, Clone, Copy)]
pub(crate) struct UsabilityPassMeta {
    pub(crate) pass: &'static str,
    pub(crate) concurrency: usize,
    pub(crate) aliased_snapshots: bool,
}

/// Lightweight per-phase collector fed directly from `engine::run_phase`.
#[derive(Debug, Default)]
pub(crate) struct PhaseUsabilityRecorder {
    phase_start_us: u64,
    max_rel_us: Option<u64>,
    next_kv_poll_rel_us: u64,
    prefill_events: Vec<(u64, u64)>,
    gen_events: Vec<(u64, u64)>,
    itl_samples: Vec<ItlStepSample>,
    in_flight_intervals: Vec<TurnLifecycleInterval>,
    kv_samples: Vec<KvSample>,
}

impl PhaseUsabilityRecorder {
    pub(crate) fn new(
        phase_start_us: u64,
        max_rel_us: Option<u64>,
        initial: &FleetCountersSnapshot,
    ) -> Self {
        let mut rec = Self {
            phase_start_us,
            max_rel_us,
            next_kv_poll_rel_us: KV_POLL_INTERVAL_US,
            prefill_events: Vec::new(),
            gen_events: Vec::new(),
            itl_samples: Vec::new(),
            in_flight_intervals: Vec::new(),
            kv_samples: Vec::new(),
        };
        rec.push_kv_sample(0, initial);
        rec
    }

    #[inline]
    fn rel_us(&self, abs_us: u64) -> u64 {
        abs_us.saturating_sub(self.phase_start_us)
    }

    #[inline]
    fn in_scope(&self, rel_us: u64) -> bool {
        self.max_rel_us.is_none_or(|lim| rel_us <= lim)
    }

    pub(crate) fn record_prefill_tokens(&mut self, abs_us: u64, tokens: u64) {
        if tokens == 0 {
            return;
        }
        let rel = self.rel_us(abs_us);
        if self.in_scope(rel) {
            self.prefill_events.push((rel, tokens));
        }
    }

    pub(crate) fn record_gen_tokens(&mut self, abs_us: u64, tokens: u64) {
        if tokens == 0 {
            return;
        }
        let rel = self.rel_us(abs_us);
        if self.in_scope(rel) {
            self.gen_events.push((rel, tokens));
        }
    }

    pub(crate) fn record_itl_step(&mut self, abs_us: u64, deltas: &[(u32, u32)]) {
        if deltas.is_empty() {
            return;
        }
        let rel = self.rel_us(abs_us);
        if !self.in_scope(rel) {
            return;
        }
        for &(delta_us, sample_count) in deltas {
            if sample_count > 0 {
                self.itl_samples.push(ItlStepSample {
                    rel_us: rel,
                    delta_us,
                    sample_count,
                });
            }
        }
    }

    /// Record any turns still queued or in-flight when the phase closes so exact
    /// `[started_s, first_output_s)` and `[first_output_s, duration_s)` occupancy
    /// intervals include active turns that had not yet completed at phase end.
    pub(crate) fn record_in_flight_turn(
        &mut self,
        started_abs_us: u64,
        first_output_abs_us: Option<u64>,
    ) {
        let started_s = (self.rel_us(started_abs_us) as f64) / 1e6;
        let first_output_s = first_output_abs_us.map(|fo| (self.rel_us(fo) as f64) / 1e6);
        self.in_flight_intervals.push(TurnLifecycleInterval {
            started_s,
            first_output_s,
            finished_s: None,
        });
    }

    pub(crate) fn maybe_poll_kv<F>(&mut self, abs_us: u64, snapshot_fn: F)
    where
        F: FnOnce() -> FleetCountersSnapshot,
    {
        let rel = self.rel_us(abs_us);
        if !self.in_scope(rel) || rel < self.next_kv_poll_rel_us {
            return;
        }
        let snap = snapshot_fn();
        self.push_kv_sample(rel, &snap);
        while self.next_kv_poll_rel_us <= rel {
            self.next_kv_poll_rel_us += KV_POLL_INTERVAL_US;
        }
    }

    pub(crate) fn record_final_kv(&mut self, duration_us: u64, final_snap: &FleetCountersSnapshot) {
        let rel = match self.max_rel_us {
            Some(lim) => duration_us.min(lim),
            None => duration_us,
        };
        if self.kv_samples.last().is_some_and(|s| s.rel_us == rel) {
            return;
        }
        self.push_kv_sample(rel, final_snap);
    }

    fn push_kv_sample(&mut self, rel_us: u64, snap: &FleetCountersSnapshot) {
        // `trace-sim` models host-DRAM tiers only (pinned `SnapshotOverflow`
        // host rows + `SimHostKvTier` DRAM KV-page entries); it does not model
        // an NVMe/disk tier or a separate parked-record tier. Therefore:
        // - `host_cache_rows` = `overflow_host_rows_in_use + host_kv_entries_live`
        //   (combined DRAM occupancy, while `snapshot_overflow_host_rows` and
        //   `host_cache_memory_records` expose each DRAM tier separately),
        // - `host_dram_restores_cum` == `host_restores_cum` (matching
        //   `ladder_usability.py:403-407`'s DRAM-only fallback when tier-split
        //   counters are absent), and
        // - unmodeled `host_cache_disk_*` and `host_cache_parked_records` emit
        //   `None` gauges instead of synthetic `0` or duplicated DRAM counts.
        let host_restores = snap
            .overflow_host_restores
            .saturating_add(snap.host_kv_restores);
        self.kv_samples.push(KvSample {
            rel_us,
            kv_capacity_pages: snap.kv_capacity_pages,
            free_kv_pages: snap.kv_free_pages,
            cached_kv_pages: snap.prefix_pages_live,
            snapshot_backing_pages: snap.snapshot_backing_pages,
            dedicated_snapshot_rows: snap.dedicated_snapshot_rows_in_use as u64,
            peer_block_cache_pages: snap.peer_mirrored_pages as u64,
            peer_block_cache_reclaimable_pages: snap.peer_block_cache_reclaimable_pages as u64,
            host_cache_rows: (snap.overflow_host_rows_in_use as u64)
                .saturating_add(snap.host_kv_entries_live as u64),
            host_cache_memory_records: snap.host_kv_entries_live as u64,
            host_cache_memory_bytes: snap.host_kv_bytes_live,
            host_cache_bytes_in_cum: snap.host_kv_bytes_in_total,
            host_cache_bytes_out_cum: snap.host_kv_bytes_out_total,
            snapshot_overflow_host_rows: snap.overflow_host_rows_in_use as u64,
            snapshot_overflow_host_rows_capacity: snap.overflow_host_capacity.max(0) as u64,
            host_restores_cum: host_restores,
            host_dram_restores_cum: host_restores,
            overflow_restores_cum: snap
                .overflow_restores_exact
                .saturating_add(snap.overflow_restores_reply),
            evictions_cum: snap
                .prefix_evictions
                .saturating_add(snap.overflow_evicted_exact),
        });
    }

    pub(crate) fn finalize(
        &self,
        duration_s: f64,
        records: &[TurnRecord],
        cfg: &UsabilityConfig,
        meta: UsabilityPassMeta,
    ) -> UsabilityTimeSeries {
        let windows_spec = build_windows(duration_s, cfg.window_s, cfg.step_s);
        let scoped_records: Vec<&TurnRecord> = match self.max_rel_us {
            Some(lim) => {
                let lim_s = (lim as f64) / 1e6;
                records
                    .iter()
                    .filter(|r| !r.over_window || r.first_output_s <= lim_s)
                    .collect()
            }
            None => records.iter().collect(),
        };

        // Build exact per-turn lifecycle intervals `[started_s, first_output_s)`
        // (queued/prefill) and `[first_output_s, finished_s)` (active decode),
        // matching `ladder_usability.py::_build_timeseries` lines 1532-1544.
        let mut prefill_intervals: Vec<(f64, f64)> =
            Vec::with_capacity(records.len() + self.in_flight_intervals.len());
        let mut decode_intervals: Vec<(f64, f64)> =
            Vec::with_capacity(records.len() + self.in_flight_intervals.len());
        for rec in records {
            if rec.first_output_s > rec.started_s {
                prefill_intervals.push((rec.started_s, rec.first_output_s));
            }
            if rec.finished_s > rec.first_output_s {
                decode_intervals.push((rec.first_output_s, rec.finished_s));
            }
        }
        for iv in &self.in_flight_intervals {
            let end_t = iv.finished_s.unwrap_or(duration_s);
            match iv.first_output_s {
                Some(fo) => {
                    if fo > iv.started_s {
                        prefill_intervals.push((iv.started_s, fo));
                    }
                    if end_t > fo {
                        decode_intervals.push((fo, end_t));
                    }
                }
                None => {
                    if end_t > iv.started_s {
                        prefill_intervals.push((iv.started_s, end_t));
                    }
                }
            }
        }

        let mut rows = Vec::with_capacity(windows_spec.len());
        for &(t_start_s, t_end_s) in &windows_spec {
            let win_dur = (t_end_s - t_start_s).max(1e-9);
            let start_us = (t_start_s * 1e6).round() as u64;
            let end_us = (t_end_s * 1e6).round() as u64;
            let first_window = t_start_s <= 0.0;

            let in_win = |t_s: f64| -> bool {
                if first_window {
                    t_s >= t_start_s && t_s <= t_end_s + 1e-9
                } else {
                    t_s > t_start_s && t_s <= t_end_s + 1e-9
                }
            };

            let mut turns_started = 0usize;
            let mut turns_first_output = 0usize;
            let mut turns_completed = 0usize;
            let mut cold_churn_turns = 0usize;
            let mut prompt_sum = 0u64;
            let mut cached_sum = 0u64;
            let mut ttft_buckets: BTreeMap<&'static str, Vec<f64>> =
                TTFT_BUCKET_KEYS.iter().map(|&k| (k, Vec::new())).collect();
            let mut tpot_vals: Vec<f64> = Vec::new();

            for &rec in &scoped_records {
                if in_win(rec.started_s) {
                    turns_started += 1;
                }
                if in_win(rec.first_output_s) {
                    turns_first_output += 1;
                    prompt_sum += rec.prompt_tokens as u64;
                    cached_sum += rec.cached_tokens as u64;
                    if rec.cold_churn {
                        cold_churn_turns += 1;
                    }
                    ttft_buckets.get_mut("all").unwrap().push(rec.ttft_ms);
                    if rec.cached_tokens == 0 && rec.prompt_tokens > 0 {
                        ttft_buckets
                            .get_mut("fully_cold")
                            .unwrap()
                            .push(rec.ttft_ms);
                    }
                    if rec.cold_churn && rec.turn_index == 0 {
                        ttft_buckets
                            .get_mut("cold_churn_turn0")
                            .unwrap()
                            .push(rec.ttft_ms);
                    }
                    let bucket = classify_uncached_bucket(rec.uncached_tokens);
                    ttft_buckets.get_mut(bucket).unwrap().push(rec.ttft_ms);
                }
                if !rec.over_window && in_win(rec.finished_s) {
                    turns_completed += 1;
                    if let Some(tpot) = record_tpot_ms(rec) {
                        tpot_vals.push(tpot);
                    }
                }
            }

            let prefill_toks: u64 = self
                .prefill_events
                .iter()
                .filter(|&&(t, _)| {
                    if first_window {
                        t >= start_us && t <= end_us
                    } else {
                        t > start_us && t <= end_us
                    }
                })
                .map(|&(_, n)| n)
                .sum();
            let gen_toks: u64 = self
                .gen_events
                .iter()
                .filter(|&&(t, _)| {
                    if first_window {
                        t >= start_us && t <= end_us
                    } else {
                        t > start_us && t <= end_us
                    }
                })
                .map(|&(_, n)| n)
                .sum();

            let prefill_tok_s = round3((prefill_toks as f64) / win_dur);
            let gen_tok_s = round3((gen_toks as f64) / win_dur);
            let cached_pct =
                (prompt_sum > 0).then(|| round3(100.0 * (cached_sum as f64) / (prompt_sum as f64)));

            let ttft_ms_by_bucket: BTreeMap<String, LatencyPercentiles> = TTFT_BUCKET_KEYS
                .iter()
                .map(|&k| {
                    let mut vals = ttft_buckets.remove(k).unwrap_or_default();
                    (k.to_string(), latency_percentiles(&mut vals))
                })
                .collect();

            let mut itl_win: Vec<(u32, u32)> = self
                .itl_samples
                .iter()
                .filter(|s| {
                    if first_window {
                        s.rel_us >= start_us && s.rel_us <= end_us
                    } else {
                        s.rel_us > start_us && s.rel_us <= end_us
                    }
                })
                .map(|s| (s.delta_us, s.sample_count))
                .collect();
            let itl_ms = itl_step_percentiles(&mut itl_win);
            let tpot_ms = latency_percentiles(&mut tpot_vals);

            let active_decode_lanes =
                compute_interval_occupancy(&decode_intervals, t_start_s, t_end_s);
            let queued_prefill_lanes =
                compute_interval_occupancy(&prefill_intervals, t_start_s, t_end_s);
            let kv = compute_window_kv(&self.kv_samples, start_us, end_us, win_dur);

            rows.push(UsabilityWindowRow {
                t_start_s,
                t_end_s,
                window_s: round3(win_dur),
                turns_started,
                turns_first_output,
                turns_completed,
                turns_failed: 0,
                cold_churn_turns,
                prompt_tokens: prompt_sum,
                cached_tokens: cached_sum,
                prefill_tokens: prefill_toks,
                prefill_tok_s,
                gen_tokens: gen_toks,
                gen_tok_s,
                server_prefill_tok_s: Some(prefill_tok_s),
                server_gen_tok_s: Some(gen_tok_s),
                cached_pct,
                ttft_ms_by_bucket,
                itl_ms,
                tpot_ms,
                active_decode_lanes,
                queued_prefill_lanes,
                free_kv_pages: kv.free_kv_pages,
                free_kv_pct: kv.free_kv_pct,
                cached_kv_pages: kv.cached_kv_pages,
                snapshot_backing_pages: kv.snapshot_backing_pages,
                dedicated_snapshot_rows: kv.dedicated_snapshot_rows,
                peer_block_cache_pages: kv.peer_block_cache_pages,
                peer_block_cache_reclaimable_pages: kv.peer_block_cache_reclaimable_pages,
                host_cache_rows: kv.host_cache_rows,
                host_cache_memory_records: kv.host_cache_memory_records,
                host_cache_disk_records: kv.host_cache_disk_records,
                host_cache_parked_records: kv.host_cache_parked_records,
                host_cache_memory_bytes: kv.host_cache_memory_bytes,
                host_cache_disk_bytes: kv.host_cache_disk_bytes,
                host_cache_bytes_in_mb_s: kv.host_cache_bytes_in_mb_s,
                host_cache_bytes_out_mb_s: kv.host_cache_bytes_out_mb_s,
                snapshot_overflow_host_rows: kv.snapshot_overflow_host_rows,
                snapshot_overflow_host_rows_capacity: kv.snapshot_overflow_host_rows_capacity,
                host_restores_per_min: kv.host_restores_per_min,
                host_restores_delta: kv.host_restores_delta,
                host_dram_restores_per_min: kv.host_dram_restores_per_min,
                host_dram_restores_delta: kv.host_dram_restores_delta,
                overflow_restores_delta: kv.overflow_restores_delta,
                evictions_per_min: kv.evictions_per_min,
                evictions_delta: kv.evictions_delta,
            });
        }

        let total_prefill: u64 = self.prefill_events.iter().map(|&(_, n)| n).sum();
        let total_gen: u64 = self.gen_events.iter().map(|&(_, n)| n).sum();
        let summary = build_usability_summary(
            duration_s,
            total_prefill,
            total_gen,
            &rows,
            &scoped_records,
            &self.itl_samples,
            &self.kv_samples,
        );
        UsabilityTimeSeries {
            schema: USABILITY_SCHEMA,
            pass: meta.pass,
            concurrency: meta.concurrency,
            runtime: "ember-trace-sim",
            snapshot_backing_mode: if meta.aliased_snapshots {
                "aliased"
            } else {
                "dedicated"
            },
            window_s: cfg.window_s,
            step_s: cfg.step_s,
            duration_s: round3(duration_s),
            bucket_edges: DEFAULT_BUCKET_EDGES.to_vec(),
            windows: rows,
            summary,
        }
    }
}

/// Build rolling `(t_start_s, t_end_s)` windows covering `[0, duration_s]`,
/// matching `tools/agent-replay/ladder_usability.py::build_windows`.
pub(crate) fn build_windows(duration_s: f64, window_s: f64, step_s: f64) -> Vec<(f64, f64)> {
    if !duration_s.is_finite() || duration_s <= 0.0 {
        return Vec::new();
    }
    if duration_s <= step_s + 1e-6 {
        return vec![(0.0, round3(duration_s))];
    }
    let mut windows = Vec::new();
    let mut t_end = step_s;
    while t_end <= duration_s + 1e-6 {
        let end_clamped = duration_s.min(t_end);
        let start = (end_clamped - window_s).max(0.0);
        windows.push((round3(start), round3(end_clamped)));
        t_end += step_s;
    }
    let last_end = windows.last().map_or(0.0, |w| w.1);
    if duration_s - last_end >= 1.0 {
        let start = (duration_s - window_s).max(0.0);
        windows.push((round3(start), round3(duration_s)));
    }
    windows
}

/// Classify `uncached_tokens` into the exact refined buckets from `c118005`.
pub(crate) fn classify_uncached_bucket(uncached: usize) -> &'static str {
    match uncached {
        0..=128 => "<=128",
        129..=512 => "129-512",
        513..=2048 => "513-2048",
        2049..=4096 => "2049-4096",
        4097..=32768 => "4097-32768",
        _ => ">32768",
    }
}

/// Summarize realized cold-churn vs warm-lane usability in a measured pass.
pub(crate) fn summarize_cold_churn(
    records: &[TurnRecord],
    ctrl: &ColdChurnController,
) -> ColdChurnSummary {
    let measured: Vec<&TurnRecord> = records.iter().filter(|r| !r.over_window).collect();
    let cold_recs: Vec<&TurnRecord> = measured.iter().copied().filter(|r| r.cold_churn).collect();
    let cold_turn0_recs: Vec<&TurnRecord> = cold_recs
        .iter()
        .copied()
        .filter(|r| r.turn_index == 0)
        .collect();
    let warm_recs: Vec<&TurnRecord> = measured.iter().copied().filter(|r| !r.cold_churn).collect();

    let cache_pct = |recs: &[&TurnRecord]| -> Option<f64> {
        let prompt: u64 = recs.iter().map(|r| r.prompt_tokens as u64).sum();
        if prompt == 0 {
            return None;
        }
        let cached: u64 = recs.iter().map(|r| r.cached_tokens as u64).sum();
        Some(round3(100.0 * (cached as f64) / (prompt as f64)))
    };

    let ttft_block = |recs: &[&TurnRecord]| -> LatencyPercentiles {
        let mut vals: Vec<f64> = recs.iter().map(|r| r.ttft_ms).collect();
        latency_percentiles(&mut vals)
    };

    let total_turns = measured.len();
    ColdChurnSummary {
        rate: round4(ctrl.rate),
        scope: ctrl.scope.as_str(),
        period_s: round3(ctrl.period_s),
        salt_prefix: ctrl.salt_prefix.clone(),
        cold_sessions_started: ctrl.cold_starts,
        warm_sessions_started: ctrl.warm_starts,
        rotations_granted: ctrl.rotations_granted,
        cold_turns_completed: cold_recs.len(),
        cold_churn_turn0_turns_completed: cold_turn0_recs.len(),
        warm_turns_completed: warm_recs.len(),
        cold_turn_share_pct: (total_turns > 0)
            .then(|| round3(100.0 * (cold_recs.len() as f64) / (total_turns as f64))),
        realized_cached_pct: cache_pct(&measured),
        cold_churn_cached_pct: cache_pct(&cold_recs),
        cold_churn_turn0_cached_pct: cache_pct(&cold_turn0_recs),
        warm_cached_pct: cache_pct(&warm_recs),
        cold_churn_ttft_ms: ttft_block(&cold_recs),
        cold_churn_turn0_ttft_ms: ttft_block(&cold_turn0_recs),
        warm_ttft_ms: ttft_block(&warm_recs),
    }
}

fn record_tpot_ms(rec: &TurnRecord) -> Option<f64> {
    if rec.output_tokens <= 1 {
        return None;
    }
    let dec_ms = rec.end_to_end_ms - rec.ttft_ms;
    if dec_ms <= 0.0 {
        return None;
    }
    Some(dec_ms / ((rec.output_tokens - 1) as f64))
}

fn latency_percentiles(values: &mut [f64]) -> LatencyPercentiles {
    if values.is_empty() {
        return LatencyPercentiles::default();
    }
    let p50 = round3(percentile(values, 50.0));
    let p95 = round3(percentile(values, 95.0));
    let p99 = round3(percentile(values, 99.0));
    let max = round3(values.last().copied().unwrap_or(0.0));
    LatencyPercentiles {
        n: values.len(),
        p50: Some(p50),
        p95: Some(p95),
        p99: Some(p99),
        max: Some(max),
    }
}

/// Compute exact percentiles over run-length compressed `(delta_us, sample_count)`
/// per-lane decode step ITL intervals, returning `n == total_interval_samples`.
pub(crate) fn itl_step_percentiles(samples: &mut [(u32, u32)]) -> LatencyPercentiles {
    let total: u64 = samples.iter().map(|&(_, c)| u64::from(c)).sum();
    if total == 0 {
        return LatencyPercentiles::default();
    }
    samples.sort_unstable_by_key(|&(d, _)| d);
    let max_us = samples.last().map_or(0, |&(d, _)| d);
    let at_rank = |rank: u64| -> f64 {
        let mut seen = 0u64;
        for &(delta_us, c) in samples.iter() {
            seen += u64::from(c);
            if seen > rank {
                return (f64::from(delta_us)) / 1_000.0;
            }
        }
        (f64::from(max_us)) / 1_000.0
    };
    let interp = |q: f64| -> f64 {
        if total == 1 {
            return at_rank(0);
        }
        let pos = ((total - 1) as f64) * (q.clamp(0.0, 100.0) / 100.0);
        let lo = pos.floor() as u64;
        let hi = pos.ceil() as u64;
        let frac = pos - (lo as f64);
        let v_lo = at_rank(lo);
        let v_hi = at_rank(hi);
        round3(v_lo + frac * (v_hi - v_lo))
    };
    LatencyPercentiles {
        n: total as usize,
        p50: Some(interp(50.0)),
        p95: Some(interp(95.0)),
        p99: Some(interp(99.0)),
        max: Some(round3((f64::from(max_us)) / 1_000.0)),
    }
}

/// Exact sweep-line time-weighted mean and peak active count over `[t_start, t_end]`,
/// matching `tools/agent-replay/ladder_usability.py::_interval_occupancy`.
pub(crate) fn compute_interval_occupancy(
    intervals: &[(f64, f64)],
    t_start: f64,
    t_end: f64,
) -> LaneOccupancy {
    let dt = t_end - t_start;
    if dt <= 0.0 {
        return LaneOccupancy::default();
    }
    let mut events: Vec<(f64, i32)> = Vec::new();
    for &(lo, hi) in intervals {
        if hi <= t_start || lo >= t_end {
            continue;
        }
        let c_lo = lo.max(t_start);
        let c_hi = hi.min(t_end);
        if c_hi <= c_lo {
            continue;
        }
        events.push((c_lo, 1));
        events.push((c_hi, -1));
    }
    if events.is_empty() {
        return LaneOccupancy::default();
    }
    // Sort ends (-1) before starts (+1) at equal timestamps so a back-to-back
    // turn transition on one lane does not double-count peak concurrency.
    events.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let mut cur: i64 = 0;
    let mut peak: i64 = 0;
    let mut area: f64 = 0.0;
    let mut prev_t = t_start;
    for (t, delta) in events {
        if t > prev_t && cur > 0 {
            area += (cur as f64) * (t - prev_t);
        }
        cur += i64::from(delta);
        if cur > peak {
            peak = cur;
        }
        prev_t = t;
    }
    if t_end > prev_t && cur > 0 {
        area += (cur as f64) * (t_end - prev_t);
    }
    LaneOccupancy {
        mean: round3(area / dt),
        peak: peak.max(0).min(i64::from(u32::MAX)) as u32,
    }
}

struct WindowKvSummary {
    free_kv_pages: KvFreeStats,
    free_kv_pct: Option<f64>,
    cached_kv_pages: KvGaugeStats,
    snapshot_backing_pages: KvGaugeStats,
    dedicated_snapshot_rows: KvGaugeStats,
    peer_block_cache_pages: KvGaugeStats,
    peer_block_cache_reclaimable_pages: KvGaugeStats,
    host_cache_rows: KvGaugeStats,
    host_cache_memory_records: KvGaugeStats,
    host_cache_disk_records: KvGaugeStats,
    host_cache_parked_records: KvGaugeStats,
    host_cache_memory_bytes: KvGaugeStats,
    host_cache_disk_bytes: KvGaugeStats,
    host_cache_bytes_in_mb_s: Option<f64>,
    host_cache_bytes_out_mb_s: Option<f64>,
    snapshot_overflow_host_rows: KvGaugeStats,
    snapshot_overflow_host_rows_capacity: KvGaugeStats,
    host_restores_per_min: Option<f64>,
    host_restores_delta: Option<f64>,
    host_dram_restores_per_min: Option<f64>,
    host_dram_restores_delta: Option<f64>,
    overflow_restores_delta: Option<f64>,
    evictions_per_min: f64,
    evictions_delta: Option<f64>,
}

fn gauge_stats_u64(
    in_win: &[&KvSample],
    last: Option<&KvSample>,
    get: impl Fn(&KvSample) -> u64,
) -> KvGaugeStats {
    if in_win.is_empty() {
        return KvGaugeStats::default();
    }
    let max = in_win.iter().map(|s| get(s)).max();
    let mean = Some(round3(
        in_win.iter().map(|s| get(s) as f64).sum::<f64>() / (in_win.len() as f64),
    ));
    let last_v = last.map(&get);
    KvGaugeStats {
        mean,
        max,
        last: last_v,
    }
}

fn counter_delta_and_rate(
    anchor: Option<&KvSample>,
    last: Option<&KvSample>,
    win_dur_s: f64,
    get: impl Fn(&KvSample) -> u64,
) -> (Option<f64>, Option<f64>) {
    match (anchor, last) {
        (Some(a), Some(b)) if get(b) >= get(a) => {
            let delta = (get(b) - get(a)) as f64;
            let dt_s = ((b.rel_us.saturating_sub(a.rel_us)) as f64) / 1e6;
            let denom = if dt_s >= 1.0 { dt_s } else { win_dur_s };
            (
                Some(round3(delta)),
                Some(round3(delta * 60.0 / denom.max(1e-9))),
            )
        }
        _ => (None, None),
    }
}

fn compute_window_kv(
    samples: &[KvSample],
    start_us: u64,
    end_us: u64,
    win_dur_s: f64,
) -> WindowKvSummary {
    if samples.is_empty() {
        return WindowKvSummary {
            free_kv_pages: KvFreeStats::default(),
            free_kv_pct: None,
            cached_kv_pages: KvGaugeStats::default(),
            snapshot_backing_pages: KvGaugeStats::default(),
            dedicated_snapshot_rows: KvGaugeStats::default(),
            peer_block_cache_pages: KvGaugeStats::default(),
            peer_block_cache_reclaimable_pages: KvGaugeStats::default(),
            host_cache_rows: KvGaugeStats::default(),
            host_cache_memory_records: KvGaugeStats::default(),
            host_cache_disk_records: KvGaugeStats::default(),
            host_cache_parked_records: KvGaugeStats::default(),
            host_cache_memory_bytes: KvGaugeStats::default(),
            host_cache_disk_bytes: KvGaugeStats::default(),
            host_cache_bytes_in_mb_s: None,
            host_cache_bytes_out_mb_s: None,
            snapshot_overflow_host_rows: KvGaugeStats::default(),
            snapshot_overflow_host_rows_capacity: KvGaugeStats::default(),
            host_restores_per_min: None,
            host_restores_delta: None,
            host_dram_restores_per_min: None,
            host_dram_restores_delta: None,
            overflow_restores_delta: None,
            evictions_per_min: 0.0,
            evictions_delta: None,
        };
    }
    let mut in_win: Vec<&KvSample> = samples
        .iter()
        .filter(|s| s.rel_us >= start_us && s.rel_us <= end_us)
        .collect();
    // Anchor counter deltas with the last sample at or before `start_us`.
    let anchor_before = samples
        .iter()
        .rev()
        .find(|s| s.rel_us <= start_us)
        .or_else(|| in_win.first().copied());
    if in_win.is_empty() {
        if let Some(a) = anchor_before {
            in_win.push(a);
        }
    }
    let last_sample = in_win.last().copied().or(anchor_before);

    let free_min = in_win.iter().map(|s| s.free_kv_pages).min();
    let free_mean = (!in_win.is_empty()).then(|| {
        round3((in_win.iter().map(|s| s.free_kv_pages as f64).sum::<f64>()) / (in_win.len() as f64))
    });
    let free_last = last_sample.map(|s| s.free_kv_pages);
    let free_kv_pct = last_sample.and_then(|s| {
        (s.kv_capacity_pages > 0)
            .then(|| round3(100.0 * (s.free_kv_pages as f64) / (s.kv_capacity_pages as f64)))
    });

    let (evictions_delta, evictions_rate) =
        counter_delta_and_rate(anchor_before, last_sample, win_dur_s, |s| s.evictions_cum);
    let (host_restores_delta, host_restores_per_min) =
        counter_delta_and_rate(anchor_before, last_sample, win_dur_s, |s| {
            s.host_restores_cum
        });
    let (host_dram_restores_delta, host_dram_restores_per_min) =
        counter_delta_and_rate(anchor_before, last_sample, win_dur_s, |s| {
            s.host_dram_restores_cum
        });
    let (overflow_restores_delta, _) =
        counter_delta_and_rate(anchor_before, last_sample, win_dur_s, |s| {
            s.overflow_restores_cum
        });
    let bytes_mb_s = |get: fn(&KvSample) -> u64| match (anchor_before, last_sample) {
        (Some(a), Some(b)) if get(b) >= get(a) => {
            let delta = (get(b) - get(a)) as f64;
            let dt_s = ((b.rel_us.saturating_sub(a.rel_us)) as f64) / 1e6;
            let denom = if dt_s >= 1.0 { dt_s } else { win_dur_s };
            Some(round3((delta / 1_048_576.0) / denom.max(1e-9)))
        }
        _ => None,
    };
    let host_cache_bytes_in_mb_s = bytes_mb_s(|s| s.host_cache_bytes_in_cum);
    let host_cache_bytes_out_mb_s = bytes_mb_s(|s| s.host_cache_bytes_out_cum);
    let host_mem_recs = gauge_stats_u64(&in_win, last_sample, |s| s.host_cache_memory_records);
    // Unmodeled NVMe/disk and separate parked-record tiers remain `None` rather
    // than synthetic zeros or duplicated memory-record counts (`#2192 rev=8488` Note 5).
    let unmodeled_tier = KvGaugeStats::default();

    WindowKvSummary {
        free_kv_pages: KvFreeStats {
            min: free_min,
            mean: free_mean,
            last: free_last,
        },
        free_kv_pct,
        cached_kv_pages: gauge_stats_u64(&in_win, last_sample, |s| s.cached_kv_pages),
        snapshot_backing_pages: gauge_stats_u64(&in_win, last_sample, |s| s.snapshot_backing_pages),
        dedicated_snapshot_rows: gauge_stats_u64(&in_win, last_sample, |s| {
            s.dedicated_snapshot_rows
        }),
        peer_block_cache_pages: gauge_stats_u64(&in_win, last_sample, |s| s.peer_block_cache_pages),
        peer_block_cache_reclaimable_pages: gauge_stats_u64(&in_win, last_sample, |s| {
            s.peer_block_cache_reclaimable_pages
        }),
        host_cache_rows: gauge_stats_u64(&in_win, last_sample, |s| s.host_cache_rows),
        host_cache_memory_records: host_mem_recs,
        host_cache_disk_records: unmodeled_tier.clone(),
        host_cache_parked_records: unmodeled_tier.clone(),
        host_cache_memory_bytes: gauge_stats_u64(&in_win, last_sample, |s| {
            s.host_cache_memory_bytes
        }),
        host_cache_disk_bytes: unmodeled_tier,
        host_cache_bytes_in_mb_s,
        host_cache_bytes_out_mb_s,
        snapshot_overflow_host_rows: gauge_stats_u64(&in_win, last_sample, |s| {
            s.snapshot_overflow_host_rows
        }),
        snapshot_overflow_host_rows_capacity: gauge_stats_u64(&in_win, last_sample, |s| {
            s.snapshot_overflow_host_rows_capacity
        }),
        host_restores_per_min,
        host_restores_delta,
        host_dram_restores_per_min,
        host_dram_restores_delta,
        overflow_restores_delta,
        evictions_per_min: evictions_rate.unwrap_or(0.0),
        evictions_delta,
    }
}

fn build_usability_summary(
    duration_s: f64,
    total_prefill: u64,
    total_gen: u64,
    rows: &[UsabilityWindowRow],
    records: &[&TurnRecord],
    itl_samples: &[ItlStepSample],
    kv_samples: &[KvSample],
) -> UsabilitySummary {
    let mut ttft_buckets: BTreeMap<&'static str, Vec<f64>> =
        TTFT_BUCKET_KEYS.iter().map(|&k| (k, Vec::new())).collect();
    let mut tpot_vals = Vec::new();
    let mut prompt_total = 0u64;
    let mut cached_total = 0u64;
    for &rec in records {
        prompt_total += rec.prompt_tokens as u64;
        cached_total += rec.cached_tokens as u64;
        ttft_buckets.get_mut("all").unwrap().push(rec.ttft_ms);
        if rec.cached_tokens == 0 && rec.prompt_tokens > 0 {
            ttft_buckets
                .get_mut("fully_cold")
                .unwrap()
                .push(rec.ttft_ms);
        }
        if rec.cold_churn && rec.turn_index == 0 {
            ttft_buckets
                .get_mut("cold_churn_turn0")
                .unwrap()
                .push(rec.ttft_ms);
        }
        ttft_buckets
            .get_mut(classify_uncached_bucket(rec.uncached_tokens))
            .unwrap()
            .push(rec.ttft_ms);
        if !rec.over_window {
            if let Some(tpot) = record_tpot_ms(rec) {
                tpot_vals.push(tpot);
            }
        }
    }
    let ttft_ms_by_bucket: BTreeMap<String, LatencyPercentiles> = TTFT_BUCKET_KEYS
        .iter()
        .map(|&k| {
            let mut vals = ttft_buckets.remove(k).unwrap_or_default();
            (k.to_string(), latency_percentiles(&mut vals))
        })
        .collect();
    let mut all_itl: Vec<(u32, u32)> = itl_samples
        .iter()
        .map(|s| (s.delta_us, s.sample_count))
        .collect();

    let prefill_tok_s = (duration_s > 0.0).then(|| round3((total_prefill as f64) / duration_s));
    let gen_tok_s = (duration_s > 0.0).then(|| round3((total_gen as f64) / duration_s));
    let cached_pct =
        (prompt_total > 0).then(|| round3(100.0 * (cached_total as f64) / (prompt_total as f64)));

    let (total_host_restores, total_host_dram_restores) =
        match (kv_samples.first(), kv_samples.last()) {
            (Some(a), Some(b)) => (
                Some(round3(
                    b.host_restores_cum.saturating_sub(a.host_restores_cum) as f64,
                )),
                Some(round3(
                    b.host_dram_restores_cum
                        .saturating_sub(a.host_dram_restores_cum) as f64,
                )),
            ),
            _ => (None, None),
        };

    UsabilitySummary {
        window_count: rows.len(),
        prefill_tok_s,
        gen_tok_s,
        server_prefill_tok_s: prefill_tok_s,
        server_gen_tok_s: gen_tok_s,
        cached_pct,
        peak_prefill_tok_s: rows.iter().map(|r| r.prefill_tok_s).fold(0.0f64, f64::max),
        peak_gen_tok_s: rows.iter().map(|r| r.gen_tok_s).fold(0.0f64, f64::max),
        worst_ttft_p95_ms: rows
            .iter()
            .filter_map(|r| r.ttft_ms_by_bucket.get("all").and_then(|b| b.p95))
            .reduce(f64::max),
        worst_ttft_p99_ms: rows
            .iter()
            .filter_map(|r| r.ttft_ms_by_bucket.get("all").and_then(|b| b.p99))
            .reduce(f64::max),
        worst_itl_p95_ms: rows.iter().filter_map(|r| r.itl_ms.p95).reduce(f64::max),
        peak_active_decode_lanes: rows
            .iter()
            .map(|r| r.active_decode_lanes.peak)
            .max()
            .unwrap_or(0),
        peak_queued_prefill_lanes: rows
            .iter()
            .map(|r| r.queued_prefill_lanes.peak)
            .max()
            .unwrap_or(0),
        min_free_kv_pages: rows.iter().filter_map(|r| r.free_kv_pages.min).min(),
        max_cached_kv_pages: rows.iter().filter_map(|r| r.cached_kv_pages.max).max(),
        max_snapshot_backing_pages: rows
            .iter()
            .filter_map(|r| r.snapshot_backing_pages.max)
            .max(),
        max_dedicated_snapshot_rows: rows
            .iter()
            .filter_map(|r| r.dedicated_snapshot_rows.max)
            .max(),
        max_peer_block_cache_pages: rows
            .iter()
            .filter_map(|r| r.peer_block_cache_pages.max)
            .max(),
        max_peer_block_cache_reclaimable_pages: rows
            .iter()
            .filter_map(|r| r.peer_block_cache_reclaimable_pages.max)
            .max(),
        max_host_cache_rows: rows.iter().filter_map(|r| r.host_cache_rows.max).max(),
        max_host_cache_memory_records: rows
            .iter()
            .filter_map(|r| r.host_cache_memory_records.max)
            .max(),
        max_host_cache_disk_records: rows
            .iter()
            .filter_map(|r| r.host_cache_disk_records.max)
            .max(),
        max_host_cache_parked_records: rows
            .iter()
            .filter_map(|r| r.host_cache_parked_records.max)
            .max(),
        max_host_cache_memory_bytes: rows
            .iter()
            .filter_map(|r| r.host_cache_memory_bytes.max)
            .max(),
        max_host_cache_disk_bytes: rows
            .iter()
            .filter_map(|r| r.host_cache_disk_bytes.max)
            .max(),
        max_host_cache_bytes_in_mb_s: rows
            .iter()
            .filter_map(|r| r.host_cache_bytes_in_mb_s)
            .reduce(f64::max),
        max_host_cache_bytes_out_mb_s: rows
            .iter()
            .filter_map(|r| r.host_cache_bytes_out_mb_s)
            .reduce(f64::max),
        total_host_restores,
        total_host_dram_restores,
        peak_host_restores_per_min: rows
            .iter()
            .filter_map(|r| r.host_restores_per_min)
            .reduce(f64::max),
        max_evictions_per_min: rows
            .iter()
            .map(|r| r.evictions_per_min)
            .fold(0.0f64, f64::max),
        ttft_ms_by_bucket,
        itl_ms: itl_step_percentiles(&mut all_itl),
        tpot_ms: latency_percentiles(&mut tpot_vals),
    }
}

#[inline]
fn round3(v: f64) -> f64 {
    (v * 1_000.0).round() / 1_000.0
}

#[inline]
fn round4(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}
