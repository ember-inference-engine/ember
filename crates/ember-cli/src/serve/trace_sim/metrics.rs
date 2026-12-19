//! Metrics aggregation and report formatting for `ember trace-sim`.
//!
//! Computes the exact metrics reported on Ember card receipts (`c112814`,
//! `c114937`, `c115117`, `c114648`) using the same definitions as
//! `tools/agent-replay/ladder.py`, `warmstats.py`, and `ember_mdelta.py`.

use std::collections::BTreeMap;

use serde::Serialize;

use super::usability::{ColdChurnSummary, UsabilityTimeSeries};

/// Per-turn record emitted by the simulator (mirrors `ladder.py` records).
#[derive(Debug, Clone, Serialize)]
pub(crate) struct TurnRecord {
    pub(crate) lane: usize,
    pub(crate) trace_id: String,
    pub(crate) turn_index: usize,
    pub(crate) rank: usize,
    pub(crate) prompt_tokens: usize,
    pub(crate) cached_tokens: usize,
    pub(crate) uncached_tokens: usize,
    pub(crate) output_tokens: usize,
    pub(crate) started_s: f64,
    pub(crate) first_output_s: f64,
    pub(crate) finished_s: f64,
    pub(crate) ttft_ms: f64,
    pub(crate) end_to_end_ms: f64,
    pub(crate) over_window: bool,
    pub(crate) is_opening_turn: bool,
    pub(crate) cold_churn: bool,
    pub(crate) window_output_tokens: usize,
}

/// Snapshot of fleet-wide KV, prefix-cache, overflow, and reply counters at a
/// phase boundary (`boot`, `before`, `deadline`).
#[derive(Debug, Clone, Default, Serialize)]
pub(crate) struct FleetCountersSnapshot {
    pub(crate) kv_capacity_pages: usize,
    pub(crate) kv_used_pages: usize,
    pub(crate) kv_free_pages: usize,
    pub(crate) kv_exhaustions: u64,
    pub(crate) prefix_live_entries: usize,
    pub(crate) prefix_pages_live: u64,
    pub(crate) snapshot_backing_pages: u64,
    pub(crate) dedicated_snapshot_rows_in_use: usize,
    pub(crate) dedicated_snapshot_rows_capacity: u64,
    pub(crate) peer_mirrored_pages: usize,
    pub(crate) peer_block_cache_reclaimable_pages: usize,
    pub(crate) prefix_evictions: u64,
    pub(crate) reply_rows_stored: u64,
    pub(crate) reply_rows_skipped_unused_backoff: u64,
    pub(crate) reply_rows_skipped_no_render: u64,
    pub(crate) reply_evictions_superseded: u64,
    pub(crate) reply_evictions_budget: u64,
    pub(crate) reply_snapshot_us: u64,
    pub(crate) overflow_device_capacity: i64,
    pub(crate) overflow_host_capacity: i64,
    pub(crate) overflow_rows_in_use: usize,
    pub(crate) overflow_host_rows_in_use: usize,
    pub(crate) overflow_demotions: u64,
    pub(crate) overflow_host_demotions: u64,
    pub(crate) overflow_restores_exact: u64,
    pub(crate) overflow_restores_reply: u64,
    pub(crate) overflow_host_restores: u64,
    pub(crate) overflow_evicted_exact: u64,
    pub(crate) host_kv_pages_live: u64,
    pub(crate) host_kv_bytes_live: u64,
    pub(crate) host_kv_entries_live: usize,
    pub(crate) host_kv_parks: u64,
    pub(crate) host_kv_bytes_in_total: u64,
    pub(crate) host_kv_restores: u64,
    pub(crate) host_kv_pages_restored: u64,
    pub(crate) host_kv_bytes_out_total: u64,
    pub(crate) host_kv_evictions: u64,
}

/// Round-level device/wall accumulators for one phase (warm or window).
#[derive(Debug, Clone, Default, Serialize)]
pub(crate) struct PhaseRoundStats {
    pub(crate) prefill_launches: u64,
    pub(crate) prefill_device_us: u64,
    pub(crate) prefill_wall_us: u64,
    pub(crate) spec_rounds: u64,
    pub(crate) spec_device_us: u64,
    pub(crate) spec_wall_us: u64,
    pub(crate) narrow_rounds: u64,
    pub(crate) narrow_wall_us: u64,
    pub(crate) hetero_steps: u64,
    pub(crate) hetero_w1_participants: u64,
    pub(crate) hetero_split_steps: u64,
    pub(crate) hetero_split_participants: u64,
    pub(crate) split_chain_elisions: u64,
    pub(crate) encoder_4096_launches: u64,
    pub(crate) wide_packed_prefill_launches: u64,
    pub(crate) fleet_committed_tokens: u64,
    pub(crate) fleet_decode_lane_rounds: u64,
    pub(crate) shape_counts: BTreeMap<String, u64>,
    pub(crate) shape_device_us: BTreeMap<String, u64>,
}

/// Complete warm-pass summary.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct WarmSummary {
    pub(crate) wall_s: f64,
    pub(crate) turns: usize,
    pub(crate) prompt_tokens: u64,
    pub(crate) cached_tokens: u64,
    pub(crate) uncached_tokens: u64,
    pub(crate) cached_pct: f64,
    pub(crate) output_tokens: u64,
    pub(crate) cold_first_turns: usize,
    pub(crate) total_first_turns: usize,
    pub(crate) first_turn_ttft_p50_s: f64,
    pub(crate) first_turn_ttft_p95_s: f64,
    pub(crate) first_turn_ttft_max_s: f64,
    pub(crate) ttft_p50_s: f64,
    pub(crate) ttft_p95_s: f64,
    pub(crate) ttft_p99_s: f64,
    pub(crate) prefill_device_s: f64,
    pub(crate) spec_device_s: f64,
    pub(crate) spec_rounds: u64,
    pub(crate) device_busy_s: f64,
    pub(crate) device_busy_pct: f64,
    pub(crate) narrow_rounds: u64,
    pub(crate) narrow_wall_s: f64,
    pub(crate) shape_counts: BTreeMap<String, u64>,
    pub(crate) kv_capacity_pages: usize,
    pub(crate) kv_free_at_open: usize,
    pub(crate) kv_used_at_open: usize,
    pub(crate) prefix_live_entries_at_open: usize,
    pub(crate) prefix_pages_live_at_open: u64,
    pub(crate) peer_mirrored_pages_at_open: usize,
    pub(crate) kv_exhaustions: u64,
    pub(crate) prefix_evictions: u64,
    pub(crate) reply_rows_stored: u64,
    pub(crate) reply_rows_skipped_unused_backoff: u64,
    pub(crate) reply_evictions_superseded: u64,
    pub(crate) reply_evictions_budget: u64,
    pub(crate) overflow_device_capacity: i64,
    pub(crate) overflow_host_capacity: i64,
    pub(crate) overflow_host_rows_at_open: usize,
    pub(crate) overflow_demotions: u64,
    pub(crate) overflow_host_demotions: u64,
    pub(crate) overflow_host_restores: u64,
    pub(crate) dedicated_snapshot_rows_at_open: usize,
    pub(crate) encoder_4096_launches: u64,
    pub(crate) wide_packed_prefill_launches: u64,
    pub(crate) host_kv_pages_at_open: u64,
    pub(crate) host_kv_parks: u64,
    pub(crate) host_kv_restores: u64,
    pub(crate) host_kv_pages_restored: u64,
    pub(crate) host_kv_evictions: u64,
    pub(crate) usability: UsabilityTimeSeries,
}

/// Complete measured-window summary.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct WindowSummary {
    pub(crate) seconds: f64,
    pub(crate) output_tok_s: f64,
    pub(crate) window_output_tokens: u64,
    pub(crate) turns_completed: usize,
    pub(crate) turns_late: usize,
    pub(crate) e2e_p50_s: f64,
    pub(crate) e2e_p95_s: f64,
    pub(crate) ttft_p50_ms: f64,
    pub(crate) ttft_p95_ms: f64,
    pub(crate) lane_decode_p50_tok_s: f64,
    pub(crate) prompt_tokens: u64,
    pub(crate) cached_tokens: u64,
    pub(crate) cached_pct: f64,
    pub(crate) uncached_tokens: u64,
    pub(crate) uncached_tokens_per_turn: f64,
    pub(crate) opening_turn_uncached_tokens: u64,
    pub(crate) continuation_uncached_tokens: u64,
    pub(crate) prefill_launches: u64,
    pub(crate) prefill_device_s: f64,
    pub(crate) spec_rounds: u64,
    pub(crate) spec_device_s: f64,
    pub(crate) prefill_share_pct: f64,
    pub(crate) device_busy_s: f64,
    pub(crate) device_busy_pct: f64,
    pub(crate) outside_round_gap_s: f64,
    pub(crate) tokens_per_lane_round: f64,
    pub(crate) hetero_steps: u64,
    pub(crate) hetero_w1_participants: u64,
    pub(crate) hetero_split_steps: u64,
    pub(crate) hetero_split_participants: u64,
    pub(crate) split_chain_elisions: u64,
    pub(crate) encoder_4096_launches: u64,
    pub(crate) wide_packed_prefill_launches: u64,
    pub(crate) shape_counts: BTreeMap<String, u64>,
    pub(crate) kv_capacity_pages: usize,
    pub(crate) kv_free_at_open: usize,
    pub(crate) kv_free_at_deadline: usize,
    pub(crate) kv_exhaustions: u64,
    pub(crate) prefix_evictions: u64,
    pub(crate) reply_rows_stored: u64,
    pub(crate) reply_rows_skipped_unused_backoff: u64,
    pub(crate) reply_evictions_superseded: u64,
    pub(crate) reply_evictions_budget: u64,
    pub(crate) overflow_rows_at_deadline: usize,
    pub(crate) overflow_host_rows_at_deadline: usize,
    pub(crate) overflow_demotions: u64,
    pub(crate) overflow_host_demotions: u64,
    pub(crate) overflow_host_restores: u64,
    pub(crate) dedicated_snapshot_rows_at_deadline: usize,
    pub(crate) host_kv_pages_at_deadline: u64,
    pub(crate) host_kv_parks: u64,
    pub(crate) host_kv_restores: u64,
    pub(crate) host_kv_pages_restored: u64,
    pub(crate) host_kv_evictions: u64,
    pub(crate) usability: UsabilityTimeSeries,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) cold_churn: Option<ColdChurnSummary>,
}

/// Router telemetry snapshot.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct RouterSummary {
    pub(crate) total_assignments: u64,
    pub(crate) affinity_hits: u64,
    pub(crate) secondary_affinity_hits: u64,
    pub(crate) home_rebalances: u64,
    pub(crate) skew_overrides: u64,
    pub(crate) load_balanced: u64,
    pub(crate) refusals: u64,
}

/// Top-level JSON report emitted by `ember trace-sim`.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct SimReport {
    pub(crate) schema: &'static str,
    pub(crate) profile: String,
    pub(crate) concurrency: usize,
    pub(crate) window_seconds: f64,
    pub(crate) output_scale: f64,
    pub(crate) sim_wall_ms: f64,
    pub(crate) policy_flags: BTreeMap<String, bool>,
    pub(crate) warm: Option<WarmSummary>,
    pub(crate) window: WindowSummary,
    pub(crate) router: RouterSummary,
}

/// Linear-interpolated percentile matching `ladder.py::percentile`.
pub(crate) fn percentile(values: &mut [f64], q: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(f64::total_cmp);
    if values.len() == 1 {
        return values[0];
    }
    let pos = ((values.len() - 1) as f64) * (q.clamp(0.0, 100.0) / 100.0);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - (lo as f64);
    values[lo] + frac * (values[hi] - values[lo])
}

pub(crate) fn build_warm_summary(
    wall_s: f64,
    records: &[TurnRecord],
    rounds: &PhaseRoundStats,
    before: &FleetCountersSnapshot,
    usability: UsabilityTimeSeries,
) -> WarmSummary {
    let prompt_tokens: u64 = records.iter().map(|r| r.prompt_tokens as u64).sum();
    let cached_tokens: u64 = records.iter().map(|r| r.cached_tokens as u64).sum();
    let uncached_tokens: u64 = records.iter().map(|r| r.uncached_tokens as u64).sum();
    let output_tokens: u64 = records.iter().map(|r| r.output_tokens as u64).sum();
    let cached_pct = if prompt_tokens > 0 {
        100.0 * (cached_tokens as f64) / (prompt_tokens as f64)
    } else {
        0.0
    };

    let mut first_ttfts: Vec<f64> = records
        .iter()
        .filter(|r| r.turn_index == 0)
        .map(|r| r.ttft_ms / 1_000.0)
        .collect();
    let total_first_turns = first_ttfts.len();
    let cold_first_turns = records
        .iter()
        .filter(|r| r.turn_index == 0 && r.cached_tokens == 0)
        .count();
    let first_turn_ttft_max_s = first_ttfts.iter().copied().fold(0.0f64, f64::max);
    let first_turn_ttft_p50_s = percentile(&mut first_ttfts, 50.0);
    let first_turn_ttft_p95_s = percentile(&mut first_ttfts, 95.0);

    let mut all_ttfts: Vec<f64> = records.iter().map(|r| r.ttft_ms / 1_000.0).collect();
    let ttft_p50_s = percentile(&mut all_ttfts, 50.0);
    let ttft_p95_s = percentile(&mut all_ttfts, 95.0);
    let ttft_p99_s = percentile(&mut all_ttfts, 99.0);

    let prefill_device_s = (rounds.prefill_device_us as f64) / 1e6;
    let spec_device_s = (rounds.spec_device_us as f64) / 1e6;
    let device_busy_s = prefill_device_s + spec_device_s;
    let device_busy_pct = if wall_s > 0.0 {
        100.0 * device_busy_s / wall_s
    } else {
        0.0
    };

    WarmSummary {
        wall_s,
        turns: records.len(),
        prompt_tokens,
        cached_tokens,
        uncached_tokens,
        cached_pct,
        output_tokens,
        cold_first_turns,
        total_first_turns,
        first_turn_ttft_p50_s,
        first_turn_ttft_p95_s,
        first_turn_ttft_max_s,
        ttft_p50_s,
        ttft_p95_s,
        ttft_p99_s,
        prefill_device_s,
        spec_device_s,
        spec_rounds: rounds.spec_rounds,
        device_busy_s,
        device_busy_pct,
        narrow_rounds: rounds.narrow_rounds,
        narrow_wall_s: (rounds.narrow_wall_us as f64) / 1e6,
        shape_counts: rounds.shape_counts.clone(),
        kv_capacity_pages: before.kv_capacity_pages,
        kv_free_at_open: before.kv_free_pages,
        kv_used_at_open: before.kv_used_pages,
        prefix_live_entries_at_open: before.prefix_live_entries,
        prefix_pages_live_at_open: before.prefix_pages_live,
        peer_mirrored_pages_at_open: before.peer_mirrored_pages,
        kv_exhaustions: before.kv_exhaustions,
        prefix_evictions: before.prefix_evictions,
        reply_rows_stored: before.reply_rows_stored,
        reply_rows_skipped_unused_backoff: before.reply_rows_skipped_unused_backoff,
        reply_evictions_superseded: before.reply_evictions_superseded,
        reply_evictions_budget: before.reply_evictions_budget,
        overflow_device_capacity: before.overflow_device_capacity,
        overflow_host_capacity: before.overflow_host_capacity,
        overflow_host_rows_at_open: before.overflow_host_rows_in_use,
        overflow_demotions: before.overflow_demotions,
        overflow_host_demotions: before.overflow_host_demotions,
        overflow_host_restores: before.overflow_host_restores,
        dedicated_snapshot_rows_at_open: before.dedicated_snapshot_rows_in_use,
        encoder_4096_launches: rounds.encoder_4096_launches,
        wide_packed_prefill_launches: rounds.wide_packed_prefill_launches,
        host_kv_pages_at_open: before.host_kv_pages_live,
        host_kv_parks: before.host_kv_parks,
        host_kv_restores: before.host_kv_restores,
        host_kv_pages_restored: before.host_kv_pages_restored,
        host_kv_evictions: before.host_kv_evictions,
        usability,
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_window_summary(
    seconds: f64,
    records: &[TurnRecord],
    window_output_tokens: u64,
    last_usage_s: f64,
    rounds: &PhaseRoundStats,
    before: &FleetCountersSnapshot,
    deadline: &FleetCountersSnapshot,
    usability: UsabilityTimeSeries,
    cold_churn: Option<ColdChurnSummary>,
) -> WindowSummary {
    let in_win: Vec<&TurnRecord> = records.iter().filter(|r| !r.over_window).collect();
    let turns_completed = in_win.len();
    let turns_late = records.len().saturating_sub(turns_completed);

    let span_s = if last_usage_s > 0.0 {
        last_usage_s.min(seconds)
    } else {
        seconds
    };
    let output_tok_s = if span_s > 0.0 {
        (window_output_tokens as f64) / span_s
    } else {
        0.0
    };

    let mut ttfts: Vec<f64> = in_win.iter().map(|r| r.ttft_ms).collect();
    let mut e2es: Vec<f64> = in_win.iter().map(|r| r.end_to_end_ms / 1_000.0).collect();
    // Per-lane decode rate matching `ladder.py`: sum(output_tokens - 1) / sum(decode_s) per lane.
    let mut lane_totals: BTreeMap<usize, (u64, f64)> = BTreeMap::new();
    for r in &in_win {
        let dec_s = (r.end_to_end_ms - r.ttft_ms) / 1_000.0;
        if r.output_tokens > 1 && dec_s > 0.0 {
            let e = lane_totals.entry(r.lane).or_insert((0, 0.0));
            e.0 += (r.output_tokens - 1) as u64;
            e.1 += dec_s;
        }
    }
    let mut decode_rates: Vec<f64> = lane_totals
        .values()
        .filter(|&&(_, secs)| secs > 0.0)
        .map(|&(toks, secs)| (toks as f64) / secs)
        .collect();

    let ttft_p50_ms = percentile(&mut ttfts, 50.0);
    let ttft_p95_ms = percentile(&mut ttfts, 95.0);
    let e2e_p50_s = percentile(&mut e2es, 50.0);
    let e2e_p95_s = percentile(&mut e2es, 95.0);
    let lane_decode_p50_tok_s = percentile(&mut decode_rates, 50.0);

    let prompt_tokens: u64 = in_win.iter().map(|r| r.prompt_tokens as u64).sum();
    let cached_tokens: u64 = in_win.iter().map(|r| r.cached_tokens as u64).sum();
    let uncached_tokens: u64 = in_win.iter().map(|r| r.uncached_tokens as u64).sum();
    let cached_pct = if prompt_tokens > 0 {
        100.0 * (cached_tokens as f64) / (prompt_tokens as f64)
    } else {
        0.0
    };
    let uncached_tokens_per_turn = if turns_completed > 0 {
        (uncached_tokens as f64) / (turns_completed as f64)
    } else {
        0.0
    };

    let opening_turn_uncached_tokens: u64 = records
        .iter()
        .filter(|r| r.is_opening_turn)
        .map(|r| r.uncached_tokens as u64)
        .sum();
    let continuation_uncached_tokens: u64 = in_win
        .iter()
        .filter(|r| r.turn_index > 0)
        .map(|r| r.uncached_tokens as u64)
        .sum();

    let prefill_device_s = (rounds.prefill_device_us as f64) / 1e6;
    let spec_device_s = (rounds.spec_device_us as f64) / 1e6;
    let device_busy_s = prefill_device_s + spec_device_s;
    let prefill_share_pct = if device_busy_s > 0.0 {
        100.0 * prefill_device_s / device_busy_s
    } else {
        0.0
    };
    let device_busy_pct = if seconds > 0.0 {
        100.0 * device_busy_s / seconds
    } else {
        0.0
    };
    let round_wall_s =
        ((rounds.prefill_wall_us + rounds.spec_wall_us + rounds.narrow_wall_us) as f64) / 1e6;
    let outside_round_gap_s = (seconds - round_wall_s).max(0.0);
    let tokens_per_lane_round = if rounds.fleet_decode_lane_rounds > 0 {
        (rounds.fleet_committed_tokens as f64) / (rounds.fleet_decode_lane_rounds as f64)
    } else {
        0.0
    };

    WindowSummary {
        seconds,
        output_tok_s,
        window_output_tokens,
        turns_completed,
        turns_late,
        e2e_p50_s,
        e2e_p95_s,
        ttft_p50_ms,
        ttft_p95_ms,
        lane_decode_p50_tok_s,
        prompt_tokens,
        cached_tokens,
        cached_pct,
        uncached_tokens,
        uncached_tokens_per_turn,
        opening_turn_uncached_tokens,
        continuation_uncached_tokens,
        prefill_launches: rounds.prefill_launches,
        prefill_device_s,
        spec_rounds: rounds.spec_rounds,
        spec_device_s,
        prefill_share_pct,
        device_busy_s,
        device_busy_pct,
        outside_round_gap_s,
        tokens_per_lane_round,
        hetero_steps: rounds.hetero_steps,
        hetero_w1_participants: rounds.hetero_w1_participants,
        hetero_split_steps: rounds.hetero_split_steps,
        hetero_split_participants: rounds.hetero_split_participants,
        split_chain_elisions: rounds.split_chain_elisions,
        encoder_4096_launches: rounds.encoder_4096_launches,
        wide_packed_prefill_launches: rounds.wide_packed_prefill_launches,
        shape_counts: rounds.shape_counts.clone(),
        kv_capacity_pages: deadline.kv_capacity_pages,
        kv_free_at_open: before.kv_free_pages,
        kv_free_at_deadline: deadline.kv_free_pages,
        kv_exhaustions: deadline
            .kv_exhaustions
            .saturating_sub(before.kv_exhaustions),
        prefix_evictions: deadline
            .prefix_evictions
            .saturating_sub(before.prefix_evictions),
        reply_rows_stored: deadline
            .reply_rows_stored
            .saturating_sub(before.reply_rows_stored),
        reply_rows_skipped_unused_backoff: deadline
            .reply_rows_skipped_unused_backoff
            .saturating_sub(before.reply_rows_skipped_unused_backoff),
        reply_evictions_superseded: deadline
            .reply_evictions_superseded
            .saturating_sub(before.reply_evictions_superseded),
        reply_evictions_budget: deadline
            .reply_evictions_budget
            .saturating_sub(before.reply_evictions_budget),
        overflow_rows_at_deadline: deadline.overflow_rows_in_use,
        overflow_host_rows_at_deadline: deadline.overflow_host_rows_in_use,
        overflow_demotions: deadline
            .overflow_demotions
            .saturating_sub(before.overflow_demotions),
        overflow_host_demotions: deadline
            .overflow_host_demotions
            .saturating_sub(before.overflow_host_demotions),
        overflow_host_restores: deadline
            .overflow_host_restores
            .saturating_sub(before.overflow_host_restores),
        dedicated_snapshot_rows_at_deadline: deadline.dedicated_snapshot_rows_in_use,
        host_kv_pages_at_deadline: deadline.host_kv_pages_live,
        host_kv_parks: deadline.host_kv_parks.saturating_sub(before.host_kv_parks),
        host_kv_restores: deadline
            .host_kv_restores
            .saturating_sub(before.host_kv_restores),
        host_kv_pages_restored: deadline
            .host_kv_pages_restored
            .saturating_sub(before.host_kv_pages_restored),
        host_kv_evictions: deadline
            .host_kv_evictions
            .saturating_sub(before.host_kv_evictions),
        usability,
        cold_churn,
    }
}
