//! Cumulative phase-active timing counters and dual-mode Narrow/Wide Prometheus
//! & JSON metrics (`david/ember#2334`).
//!
//! Keeps `serve/metrics.rs` cleanly below the repository file-size limit while
//! providing:
//! 1. **Always-on cumulative phase counters** (`ember_uncached_prompt_tokens_total`,
//!    `ember_prefill_active_seconds_total`, `ember_decode_active_seconds_total`,
//!    `ember_hetero_overlap_seconds_total`, `ember_phase_steps_total{phase=...}`)
//!    so callers can derive exact `in-prefill tok/s` and hetero overlap share
//!    from interval scrapes instead of dividing by mixed wall clock.
//! 2. **Class-A isolated dual-mode metrics** (`ember_dual_mode_narrow_active`,
//!    `ember_dual_mode_mirror_in_flight`, `ember_dual_mode_transitions_total`,
//!    `ember_dual_mode_widen_by_reason_total`, `ember_dual_mode_steps_total`,
//!    `ember_dual_mode_p2p_bytes_total`, `ember_dual_mode_checkpoint_hydrations_total`),
//!    emitted **only** when `DualModeWorldState` is attached to the boot.

use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

use super::Metrics;
use crate::dual_mode::rebalance::WIDE_REBALANCE_REASON_LABELS;
use crate::dual_mode::runtime::{
    DualModeWorldState, WidePeerHydrationDeclineReason, WidePeerHydrationStatsSnapshot,
};
use crate::dual_mode::shadow_eplb::ratio_bps;
use crate::dual_mode::ExecutionMode;
use crate::protocols::{push_f64_fixed6_str, push_json_f64_str, push_u64_str};
use crate::serve::dp_ep_wave::{WideRebalanceStats, WideRebalanceWorld};

/// Execution phase of one completed step/wave.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PhaseKind {
    Prefill = 0,
    Decode = 1,
    Hetero = 2,
}

impl PhaseKind {
    pub(crate) const ALL: [Self; 3] = [Self::Prefill, Self::Decode, Self::Hetero];

    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::Prefill => "prefill",
            Self::Decode => "decode",
            Self::Hetero => "hetero",
        }
    }
}

/// Execution mode bucket for dual-mode step accounting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PhaseExecMode {
    Wide = 0,
    Narrow = 1,
}

impl PhaseExecMode {
    pub(crate) const ALL: [Self; 2] = [Self::Wide, Self::Narrow];

    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::Wide => "wide",
            Self::Narrow => "narrow",
        }
    }
}

/// Whether a rank's boot configuration enables Prompt+Self SA tail extension
/// (mapped `sa_extension_*` staging buffers plus `sa_extension_depth > 0` on at
/// least one active speculative catalog). Identical across all ranks of a world
/// so boot-time arming keeps `WorldProxy` `Scope::Sum` consistent from `t = 0`
/// while preserving Class A isolation on non-SA packages.
#[inline]
pub(crate) fn sa_tail_boot_supported(
    has_sa_staging: bool,
    wide_depth: usize,
    narrow_depth: usize,
    cp_decode_depth: usize,
) -> bool {
    has_sa_staging && (wide_depth > 0 || narrow_depth > 0 || cp_decode_depth > 0)
}

/// Lock-free cumulative step-phase counters shared via `Arc` on [`Metrics`].
///
/// Using atomics behind `Arc` guarantees zero mutex contention on the serving
/// hot path and preserves increments even when continuous steps temporarily
/// move `Serving.metrics` out.
#[derive(Debug, Default)]
pub(crate) struct PhaseCounters {
    prefill_active_us: AtomicU64,
    decode_active_us: AtomicU64,
    hetero_overlap_us: AtomicU64,
    phase_steps: [AtomicU64; 3],
    mode_phase_steps: [[AtomicU64; 3]; 2],
    sa_tail_armed: AtomicBool,
    sa_tail_rounds: AtomicU64,
    sa_tail_triggered_lanes: AtomicU64,
    sa_tail_draft_tokens: AtomicU64,
    sa_tail_accepted_tokens: AtomicU64,
    sa_tail_h2d_bytes: AtomicU64,
    sa_tail_prefix_cache_bytes: AtomicU64,
    sa_tail_slot_table_bytes: AtomicU64,
    shadow_armed: AtomicBool,
    shadow_mode: AtomicU64,
    shadow_slots_per_rank: AtomicU64,
    shadow_vram_bytes_per_rank: AtomicU64,
    shadow_populated_slots: AtomicU64,
    shadow_total_slots: AtomicU64,
    shadow_oracle_topk_bps: AtomicU64,
    shadow_oracle_uniform_bps: [AtomicU64; 5],
    shadow_oracle_elastic_bps: [AtomicU64; 4],
    shadow_refresh_epochs: AtomicU64,
    shadow_swaps_applied: AtomicU64,
    shadow_swap_p2p_bytes: AtomicU64,
    shadow_refresh_elapsed_us_total: AtomicU64,
    shadow_last_refresh_elapsed_us: AtomicU64,
    shadow_probe_graphs_patched: AtomicU64,
    shadow_probe_nodes_patched: AtomicU64,
    shadow_route_launches: AtomicU64,
    shadow_routed_tokens: AtomicU64,
    shadow_native_local_tokens: AtomicU64,
    shadow_remote_routed_tokens: AtomicU64,
    shadow_hit_tokens: AtomicU64,
    shadow_baseline_remote_sends: AtomicU64,
    shadow_actual_remote_sends: AtomicU64,
    shadow_eliminated_remote_sends: AtomicU64,
    live_tokens: super::live_tokens::LiveTokenCounters,
}

/// Fold an arbitrary group of live counter values into one running signature.
/// Three values ride with the accumulator per `mix_sig` call so no two fields
/// are XOR-folded together before hashing.
#[inline]
fn mix_scrape_words(mut acc: u64, words: &[u64]) -> u64 {
    for chunk in words.chunks(3) {
        let mut buf = [0u64; 3];
        buf[..chunk.len()].copy_from_slice(chunk);
        acc = super::live_tokens::mix_sig([acc, buf[0], buf[1], buf[2]]);
    }
    acc
}

impl PhaseCounters {
    /// Lock-free live per-step prefill/decode token counters and rolling rates.
    #[inline]
    pub(crate) fn live_tokens(&self) -> &super::live_tokens::LiveTokenCounters {
        &self.live_tokens
    }

    /// Cache-invalidation signature covering every live step-phase, SA-tail,
    /// shadow, and token field a deferred `/metrics` render reads, so a scrape
    /// reflects mid-wave progress without waiting for wave end.
    pub(crate) fn live_scrape_sig(&self) -> u64 {
        let mut sig = super::live_tokens::mix_sig([
            self.live_tokens.scrape_sig(),
            self.prefill_active_us.load(Ordering::Relaxed),
            self.decode_active_us.load(Ordering::Relaxed),
            self.hetero_overlap_us.load(Ordering::Relaxed),
        ]);
        sig = mix_scrape_words(
            sig,
            &[
                self.phase_steps[0].load(Ordering::Relaxed),
                self.phase_steps[1].load(Ordering::Relaxed),
                self.phase_steps[2].load(Ordering::Relaxed),
                self.mode_phase_steps[0][0].load(Ordering::Relaxed),
                self.mode_phase_steps[0][1].load(Ordering::Relaxed),
                self.mode_phase_steps[0][2].load(Ordering::Relaxed),
                self.mode_phase_steps[1][0].load(Ordering::Relaxed),
                self.mode_phase_steps[1][1].load(Ordering::Relaxed),
                self.mode_phase_steps[1][2].load(Ordering::Relaxed),
            ],
        );
        sig = mix_scrape_words(
            sig,
            &[
                u64::from(self.sa_tail_armed.load(Ordering::Relaxed)),
                self.sa_tail_rounds.load(Ordering::Relaxed),
                self.sa_tail_triggered_lanes.load(Ordering::Relaxed),
                self.sa_tail_draft_tokens.load(Ordering::Relaxed),
                self.sa_tail_accepted_tokens.load(Ordering::Relaxed),
                self.sa_tail_h2d_bytes.load(Ordering::Relaxed),
                self.sa_tail_prefix_cache_bytes.load(Ordering::Relaxed),
                self.sa_tail_slot_table_bytes.load(Ordering::Relaxed),
            ],
        );
        if self.shadow_armed.load(Ordering::Acquire) {
            let uniform: [u64; 5] =
                std::array::from_fn(|i| self.shadow_oracle_uniform_bps[i].load(Ordering::Relaxed));
            let elastic: [u64; 4] =
                std::array::from_fn(|i| self.shadow_oracle_elastic_bps[i].load(Ordering::Relaxed));
            sig = mix_scrape_words(
                sig,
                &[
                    self.shadow_mode.load(Ordering::Relaxed),
                    self.shadow_slots_per_rank.load(Ordering::Relaxed),
                    self.shadow_vram_bytes_per_rank.load(Ordering::Relaxed),
                    self.shadow_populated_slots.load(Ordering::Relaxed),
                    self.shadow_total_slots.load(Ordering::Relaxed),
                    self.shadow_oracle_topk_bps.load(Ordering::Relaxed),
                    uniform[0],
                    uniform[1],
                    uniform[2],
                    uniform[3],
                    uniform[4],
                    elastic[0],
                    elastic[1],
                    elastic[2],
                    elastic[3],
                    self.shadow_refresh_epochs.load(Ordering::Relaxed),
                    self.shadow_swaps_applied.load(Ordering::Relaxed),
                    self.shadow_swap_p2p_bytes.load(Ordering::Relaxed),
                    self.shadow_refresh_elapsed_us_total.load(Ordering::Relaxed),
                    self.shadow_last_refresh_elapsed_us.load(Ordering::Relaxed),
                    self.shadow_probe_graphs_patched.load(Ordering::Relaxed),
                    self.shadow_probe_nodes_patched.load(Ordering::Relaxed),
                    self.shadow_route_launches.load(Ordering::Relaxed),
                    self.shadow_routed_tokens.load(Ordering::Relaxed),
                    self.shadow_native_local_tokens.load(Ordering::Relaxed),
                    self.shadow_remote_routed_tokens.load(Ordering::Relaxed),
                    self.shadow_hit_tokens.load(Ordering::Relaxed),
                    self.shadow_baseline_remote_sends.load(Ordering::Relaxed),
                    self.shadow_actual_remote_sends.load(Ordering::Relaxed),
                    self.shadow_eliminated_remote_sends.load(Ordering::Relaxed),
                ],
            );
        }
        sig
    }
    /// Record one completed execution step's mode, phase, and duration in µs.
    #[inline]
    pub(crate) fn record_step(&self, mode: PhaseExecMode, phase: PhaseKind, elapsed_us: u64) {
        match phase {
            PhaseKind::Prefill => {
                self.prefill_active_us
                    .fetch_add(elapsed_us, Ordering::Relaxed);
            }
            PhaseKind::Decode => {
                self.decode_active_us
                    .fetch_add(elapsed_us, Ordering::Relaxed);
            }
            PhaseKind::Hetero => {
                // Hetero waves run prefill on at least one rank while decoding
                // on at least one other rank. Charge both active-phase
                // denominators and the overlap subset so
                // `Δ uncached_prompt_tokens / Δ prefill_active_seconds`
                // stays exact on mixed workloads while pure-phase and union
                // active durations remain losslessly recoverable.
                self.prefill_active_us
                    .fetch_add(elapsed_us, Ordering::Relaxed);
                self.decode_active_us
                    .fetch_add(elapsed_us, Ordering::Relaxed);
                self.hetero_overlap_us
                    .fetch_add(elapsed_us, Ordering::Relaxed);
            }
        }
        self.phase_steps[phase as usize].fetch_add(1, Ordering::Relaxed);
        self.mode_phase_steps[mode as usize][phase as usize].fetch_add(1, Ordering::Relaxed);
    }

    /// Arm Prometheus/JSON emission of `ember_sa_tail_*` series from boot on
    /// SA-extended packages (`sa_extension_depth > 0`) so every rank emits the
    /// exact same metric set before follower ranks accept an SA token (Class A
    /// isolated: never called on non-SA packages).
    #[inline]
    pub(crate) fn arm_sa_tail(&self) {
        self.sa_tail_armed.store(true, Ordering::Relaxed);
    }

    /// True once `ember_sa_tail_*` telemetry is armed for this boot.
    #[inline]
    pub(crate) fn is_sa_tail_armed(&self) -> bool {
        self.sa_tail_armed.load(Ordering::Relaxed)
    }

    /// Publish live per-rank SA-tail host memory gauges without arming SA
    /// telemetry on non-SA boots (Class A isolated).
    #[inline]
    pub(crate) fn set_sa_tail_memory_bytes(&self, prefix_cache_bytes: u64, slot_table_bytes: u64) {
        if !self.sa_tail_armed.load(Ordering::Relaxed) {
            return;
        }
        self.sa_tail_prefix_cache_bytes
            .store(prefix_cache_bytes, Ordering::Relaxed);
        self.sa_tail_slot_table_bytes
            .store(slot_table_bytes, Ordering::Relaxed);
    }

    /// Record one completed SA-extended split speculative round's telemetry.
    /// Arms Prometheus/JSON emission of `ember_sa_tail_*` series (Class A
    /// isolated: never emitted on non-SA packages).
    #[inline]
    pub(crate) fn record_sa_tail(&self, stats: crate::mtp_serve::sa_tail::SaCommitStats) {
        self.sa_tail_armed.store(true, Ordering::Relaxed);
        self.sa_tail_rounds
            .fetch_add(stats.rounds, Ordering::Relaxed);
        self.sa_tail_triggered_lanes
            .fetch_add(stats.triggered_lanes, Ordering::Relaxed);
        self.sa_tail_draft_tokens
            .fetch_add(stats.draft_tokens, Ordering::Relaxed);
        self.sa_tail_accepted_tokens
            .fetch_add(stats.accepted_tokens, Ordering::Relaxed);
        self.sa_tail_h2d_bytes
            .fetch_add(stats.h2d_bytes, Ordering::Relaxed);
    }

    /// Arm Class-A isolated `ember_shadow_*` series uniformly on every rank at
    /// boot when the loaded package declares `ep_shadow`. Never called on
    /// non-shadow packages.
    pub(crate) fn arm_shadow_metrics(
        &self,
        mode: crate::dual_mode::shadow_eplb::EpShadowMode,
        slots_per_rank: usize,
        vram_bytes_per_rank: u64,
        populated_slots: usize,
        total_slots: usize,
    ) {
        self.shadow_mode
            .store(mode.as_metric_code(), Ordering::Relaxed);
        self.shadow_slots_per_rank
            .store(slots_per_rank as u64, Ordering::Relaxed);
        self.shadow_vram_bytes_per_rank
            .store(vram_bytes_per_rank, Ordering::Relaxed);
        self.shadow_populated_slots
            .store(populated_slots as u64, Ordering::Relaxed);
        self.shadow_total_slots
            .store(total_slots as u64, Ordering::Relaxed);
        self.shadow_armed.store(true, Ordering::Release);
    }

    /// Update world-scoped shadow gauges after boot discovery or online adaptive
    /// P2P refreshes (e.g., exact `populated_slots`, `oracle_topk_bps`, and
    /// cumulative refresh epochs / swaps / P2P bytes).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn update_shadow_world_gauges(
        &self,
        vram_bytes_per_rank: u64,
        populated_slots: usize,
        total_slots: usize,
        oracle_topk_bps: u32,
        oracle_curve: crate::dual_mode::shadow_oracle::ShadowOracleCurve,
        refresh_epochs: u64,
        swaps_applied: u64,
        swap_p2p_bytes: u64,
    ) {
        self.shadow_vram_bytes_per_rank
            .store(vram_bytes_per_rank, Ordering::Relaxed);
        self.shadow_populated_slots
            .store(populated_slots as u64, Ordering::Relaxed);
        self.shadow_total_slots
            .store(total_slots as u64, Ordering::Relaxed);
        self.shadow_oracle_topk_bps
            .store(u64::from(oracle_topk_bps), Ordering::Relaxed);
        for (dst, &val) in self
            .shadow_oracle_uniform_bps
            .iter()
            .zip(oracle_curve.uniform_bps.iter())
        {
            dst.store(u64::from(val), Ordering::Relaxed);
        }
        for (dst, &val) in self
            .shadow_oracle_elastic_bps
            .iter()
            .zip(oracle_curve.elastic_bps.iter())
        {
            dst.store(u64::from(val), Ordering::Relaxed);
        }
        self.shadow_refresh_epochs
            .store(refresh_epochs, Ordering::Relaxed);
        self.shadow_swaps_applied
            .store(swaps_applied, Ordering::Relaxed);
        self.shadow_swap_p2p_bytes
            .store(swap_p2p_bytes, Ordering::Relaxed);
    }

    /// Record the wall-clock duration of one completed (committed or safely
    /// rolled back) shadow EPLB refresh epoch, in microseconds. Skip epochs
    /// (`elapsed_us == 0`) are ignored so the cumulative denominator only
    /// counts time spent attempting refresh, including quiesce and rollback.
    #[inline]
    pub(crate) fn record_shadow_refresh_timing(&self, elapsed_us: u64) {
        if elapsed_us > 0 {
            self.shadow_last_refresh_elapsed_us
                .store(elapsed_us, Ordering::Relaxed);
            self.shadow_refresh_elapsed_us_total
                .fetch_add(elapsed_us, Ordering::Relaxed);
        }
    }

    /// Record one rank-local CUDA graph patched with `nodes` shadow probe sites.
    #[inline]
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn record_shadow_probe_graph_patched(&self, nodes: u64) {
        if nodes > 0 {
            self.shadow_probe_graphs_patched
                .fetch_add(1, Ordering::Relaxed);
            self.shadow_probe_nodes_patched
                .fetch_add(nodes, Ordering::Relaxed);
        }
    }

    /// Idempotently publish this rank's exact cumulative patched graph/node counts
    /// from [`crate::dual_mode::shadow_probe::ShadowProbeDeviceState`].
    #[inline]
    pub(crate) fn set_shadow_probe_patched(&self, graphs: u64, nodes: u64) {
        self.shadow_probe_graphs_patched
            .store(graphs, Ordering::Relaxed);
        self.shadow_probe_nodes_patched
            .store(nodes, Ordering::Relaxed);
    }

    /// Record one rank-local shadow probe drain delta (`--ep-shadow=probe`).
    #[inline]
    pub(crate) fn record_shadow_probe_drain(
        &self,
        drain: &crate::dual_mode::shadow_probe::ShadowProbeDrain,
        oracle_update: Option<(u32, crate::dual_mode::shadow_oracle::ShadowOracleCurve)>,
    ) {
        self.shadow_route_launches
            .fetch_add(drain.route_launches, Ordering::Relaxed);
        self.shadow_routed_tokens
            .fetch_add(drain.total_routed_tokens, Ordering::Relaxed);
        self.shadow_native_local_tokens
            .fetch_add(drain.native_local_tokens, Ordering::Relaxed);
        self.shadow_remote_routed_tokens
            .fetch_add(drain.remote_routed_tokens, Ordering::Relaxed);
        self.shadow_hit_tokens
            .fetch_add(drain.shadow_hit_tokens, Ordering::Relaxed);
        self.shadow_baseline_remote_sends
            .fetch_add(drain.baseline_remote_sends, Ordering::Relaxed);
        self.shadow_actual_remote_sends
            .fetch_add(drain.actual_remote_sends, Ordering::Relaxed);
        self.shadow_eliminated_remote_sends
            .fetch_add(drain.eliminated_remote_sends, Ordering::Relaxed);
        if let Some((bps, curve)) = oracle_update {
            self.shadow_oracle_topk_bps
                .store(u64::from(bps), Ordering::Relaxed);
            for (dst, &val) in self
                .shadow_oracle_uniform_bps
                .iter()
                .zip(curve.uniform_bps.iter())
            {
                dst.store(u64::from(val), Ordering::Relaxed);
            }
            for (dst, &val) in self
                .shadow_oracle_elastic_bps
                .iter()
                .zip(curve.elastic_bps.iter())
            {
                dst.store(u64::from(val), Ordering::Relaxed);
            }
        }
    }

    /// Capture a consistent point-in-time value copy for lazy `/metrics` renders.
    pub(crate) fn snapshot(&self) -> PhaseMetricsSnapshot {
        let sa_tail = self
            .sa_tail_armed
            .load(Ordering::Relaxed)
            .then(|| SaTailMetricsSnapshot {
                rounds: self.sa_tail_rounds.load(Ordering::Relaxed),
                triggered_lanes: self.sa_tail_triggered_lanes.load(Ordering::Relaxed),
                draft_tokens: self.sa_tail_draft_tokens.load(Ordering::Relaxed),
                accepted_tokens: self.sa_tail_accepted_tokens.load(Ordering::Relaxed),
                h2d_bytes: self.sa_tail_h2d_bytes.load(Ordering::Relaxed),
                prefix_cache_bytes: self.sa_tail_prefix_cache_bytes.load(Ordering::Relaxed),
                slot_table_bytes: self.sa_tail_slot_table_bytes.load(Ordering::Relaxed),
            });
        let shadow = if self.shadow_armed.load(Ordering::Acquire) {
            let remote_routed_tokens = self.shadow_remote_routed_tokens.load(Ordering::Relaxed);
            let hit_tokens = self.shadow_hit_tokens.load(Ordering::Relaxed);
            let baseline_remote_sends = self.shadow_baseline_remote_sends.load(Ordering::Relaxed);
            let eliminated_remote_sends =
                self.shadow_eliminated_remote_sends.load(Ordering::Relaxed);
            Some(ShadowMetricsSnapshot {
                mode: self.shadow_mode.load(Ordering::Relaxed),
                slots_per_rank: self.shadow_slots_per_rank.load(Ordering::Relaxed),
                vram_bytes_per_rank: self.shadow_vram_bytes_per_rank.load(Ordering::Relaxed),
                populated_slots: self.shadow_populated_slots.load(Ordering::Relaxed),
                total_slots: self.shadow_total_slots.load(Ordering::Relaxed),
                oracle_topk_remote_deflected_bps: self
                    .shadow_oracle_topk_bps
                    .load(Ordering::Relaxed),
                oracle_uniform_bps: std::array::from_fn(|i| {
                    self.shadow_oracle_uniform_bps[i].load(Ordering::Relaxed)
                }),
                oracle_elastic_bps: std::array::from_fn(|i| {
                    self.shadow_oracle_elastic_bps[i].load(Ordering::Relaxed)
                }),
                refresh_epochs: self.shadow_refresh_epochs.load(Ordering::Relaxed),
                swaps_applied: self.shadow_swaps_applied.load(Ordering::Relaxed),
                swap_p2p_bytes: self.shadow_swap_p2p_bytes.load(Ordering::Relaxed),
                remote_deflected_bps: u64::from(ratio_bps(hit_tokens, remote_routed_tokens)),
                wire_sends_eliminated_bps: u64::from(ratio_bps(
                    eliminated_remote_sends,
                    baseline_remote_sends,
                )),
                refresh_elapsed_us_total: self
                    .shadow_refresh_elapsed_us_total
                    .load(Ordering::Relaxed),
                last_refresh_elapsed_us: self
                    .shadow_last_refresh_elapsed_us
                    .load(Ordering::Relaxed),
                probe_graphs_patched: self.shadow_probe_graphs_patched.load(Ordering::Relaxed),
                probe_nodes_patched: self.shadow_probe_nodes_patched.load(Ordering::Relaxed),
                route_launches: self.shadow_route_launches.load(Ordering::Relaxed),
                routed_tokens: self.shadow_routed_tokens.load(Ordering::Relaxed),
                native_local_tokens: self.shadow_native_local_tokens.load(Ordering::Relaxed),
                remote_routed_tokens,
                hit_tokens,
                baseline_remote_sends,
                actual_remote_sends: self.shadow_actual_remote_sends.load(Ordering::Relaxed),
                eliminated_remote_sends,
            })
        } else {
            None
        };
        PhaseMetricsSnapshot {
            prefill_active_us: self.prefill_active_us.load(Ordering::Relaxed),
            decode_active_us: self.decode_active_us.load(Ordering::Relaxed),
            hetero_overlap_us: self.hetero_overlap_us.load(Ordering::Relaxed),
            phase_steps: [
                self.phase_steps[0].load(Ordering::Relaxed),
                self.phase_steps[1].load(Ordering::Relaxed),
                self.phase_steps[2].load(Ordering::Relaxed),
            ],
            mode_phase_steps: [
                [
                    self.mode_phase_steps[0][0].load(Ordering::Relaxed),
                    self.mode_phase_steps[0][1].load(Ordering::Relaxed),
                    self.mode_phase_steps[0][2].load(Ordering::Relaxed),
                ],
                [
                    self.mode_phase_steps[1][0].load(Ordering::Relaxed),
                    self.mode_phase_steps[1][1].load(Ordering::Relaxed),
                    self.mode_phase_steps[1][2].load(Ordering::Relaxed),
                ],
            ],
            sa_tail,
            shadow,
            live_tokens: self.live_tokens.snapshot(),
        }
    }
}

/// Pure-value snapshot of Prompt+Self SA tail counters (Class A isolated:
/// `None` on every non-SA boot).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SaTailMetricsSnapshot {
    pub(crate) rounds: u64,
    pub(crate) triggered_lanes: u64,
    pub(crate) draft_tokens: u64,
    pub(crate) accepted_tokens: u64,
    pub(crate) h2d_bytes: u64,
    pub(crate) prefix_cache_bytes: u64,
    pub(crate) slot_table_bytes: u64,
}

/// Pure-value snapshot of EP shadow-expert gauges and probe counters (Class A
/// isolated: `None` on every non-shadow package).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ShadowMetricsSnapshot {
    pub(crate) mode: u64,
    pub(crate) slots_per_rank: u64,
    pub(crate) vram_bytes_per_rank: u64,
    pub(crate) populated_slots: u64,
    pub(crate) total_slots: u64,
    pub(crate) oracle_topk_remote_deflected_bps: u64,
    pub(crate) oracle_uniform_bps: [u64; 5],
    pub(crate) oracle_elastic_bps: [u64; 4],
    pub(crate) refresh_epochs: u64,
    pub(crate) swaps_applied: u64,
    pub(crate) swap_p2p_bytes: u64,
    pub(crate) remote_deflected_bps: u64,
    pub(crate) wire_sends_eliminated_bps: u64,
    pub(crate) refresh_elapsed_us_total: u64,
    pub(crate) last_refresh_elapsed_us: u64,
    pub(crate) probe_graphs_patched: u64,
    pub(crate) probe_nodes_patched: u64,
    pub(crate) route_launches: u64,
    pub(crate) routed_tokens: u64,
    pub(crate) native_local_tokens: u64,
    pub(crate) remote_routed_tokens: u64,
    pub(crate) hit_tokens: u64,
    pub(crate) baseline_remote_sends: u64,
    pub(crate) actual_remote_sends: u64,
    pub(crate) eliminated_remote_sends: u64,
}

impl ShadowMetricsSnapshot {
    /// Wall-clock seconds of the most recent completed shadow EPLB refresh
    /// epoch on this rank (`0` before the first epoch).
    #[inline]
    pub(crate) fn refresh_epoch_latency_seconds(&self) -> f64 {
        self.last_refresh_elapsed_us as f64 / 1_000_000.0
    }

    /// Cumulative wall-clock seconds spent in completed shadow EPLB refresh
    /// epochs on this rank.
    #[inline]
    pub(crate) fn refresh_elapsed_seconds_total(&self) -> f64 {
        self.refresh_elapsed_us_total as f64 / 1_000_000.0
    }

    /// Committed payload per second of refresh attempts, not link bandwidth.
    #[inline]
    pub(crate) fn swap_p2p_mib_per_second(&self) -> f64 {
        if self.refresh_elapsed_us_total == 0 {
            0.0
        } else {
            (self.swap_p2p_bytes as f64 / (1u64 << 20) as f64)
                / (self.refresh_elapsed_us_total as f64 / 1_000_000.0)
        }
    }
}

/// Pure-value snapshot of [`PhaseCounters`] captured into `MetricsLiveReadings`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct PhaseMetricsSnapshot {
    pub(crate) prefill_active_us: u64,
    pub(crate) decode_active_us: u64,
    pub(crate) hetero_overlap_us: u64,
    pub(crate) phase_steps: [u64; 3],
    pub(crate) mode_phase_steps: [[u64; 3]; 2],
    pub(crate) sa_tail: Option<SaTailMetricsSnapshot>,
    pub(crate) shadow: Option<ShadowMetricsSnapshot>,
    pub(crate) live_tokens: super::live_tokens::LiveTokenSnapshot,
}

impl PhaseMetricsSnapshot {
    #[inline]
    pub(crate) fn prefill_active_seconds(&self) -> f64 {
        self.prefill_active_us as f64 / 1_000_000.0
    }

    #[inline]
    pub(crate) fn decode_active_seconds(&self) -> f64 {
        self.decode_active_us as f64 / 1_000_000.0
    }

    #[inline]
    pub(crate) fn hetero_overlap_seconds(&self) -> f64 {
        self.hetero_overlap_us as f64 / 1_000_000.0
    }
}

/// `Debug + Clone` wrapper around `Arc<DualModeWorldState>` so [`Metrics`]
/// keeps `#[derive(Debug, Default, Clone)]` cleanly.
#[derive(Clone)]
pub(crate) struct DualModeMetricsHandle(Arc<DualModeWorldState>);

impl DualModeMetricsHandle {
    pub(crate) fn new(world: Arc<DualModeWorldState>) -> Self {
        Self(world)
    }

    pub(crate) fn snapshot(&self) -> DualModeMetricsSnapshot {
        DualModeMetricsSnapshot::from_world(&self.0)
    }
}

impl fmt::Debug for DualModeMetricsHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("DualModeMetricsHandle(..)")
    }
}

/// `Debug + Clone` wrapper around `Arc<WideRebalanceWorld>` so [`Metrics`]
/// keeps `#[derive(Debug, Default, Clone)]` cleanly and exports
/// `ember_wide_rebalance_*` series uniformly across all DP-EP ranks from boot
/// (Class A isolated: `None` on non-DP-EP boots).
#[derive(Clone)]
pub(crate) struct WideRebalanceMetricsHandle(Arc<WideRebalanceWorld>);

impl WideRebalanceMetricsHandle {
    pub(crate) fn new(world: Arc<WideRebalanceWorld>) -> Self {
        Self(world)
    }

    pub(crate) fn snapshot(&self) -> WideRebalanceStats {
        self.0.stats()
    }
}

impl fmt::Debug for WideRebalanceMetricsHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("WideRebalanceMetricsHandle(..)")
    }
}

fn render_wide_rebalance_prometheus(body: &mut String, rb: WideRebalanceStats) {
    body.push_str(
        "# HELP ember_wide_rebalance_checks_total Cross-rank Wide live lane rebalance evaluations completed.\n\
         # TYPE ember_wide_rebalance_checks_total counter\n\
         ember_wide_rebalance_checks_total ",
    );
    push_u64_str(body, rb.checks_total);
    body.push_str(
        "\n# HELP ember_wide_rebalance_plans_total Wide live lane rebalance plans emitted.\n\
         # TYPE ember_wide_rebalance_plans_total counter\n\
         ember_wide_rebalance_plans_total ",
    );
    push_u64_str(body, rb.plans_total);
    body.push_str(
        "\n# HELP ember_wide_rebalance_plans_by_reason_total Wide live lane rebalance plans emitted by trigger reason.\n\
         # TYPE ember_wide_rebalance_plans_by_reason_total counter\n",
    );
    for (reason, &count) in WIDE_REBALANCE_REASON_LABELS.iter().zip(&rb.plans_by_reason) {
        body.push_str("ember_wide_rebalance_plans_by_reason_total{reason=\"");
        body.push_str(reason);
        body.push_str("\"} ");
        push_u64_str(body, count);
        body.push('\n');
    }
    body.push_str(
        "# HELP ember_wide_rebalance_migrations_total Committed live decoding lane migrations across Wide DP-EP ranks.\n\
         # TYPE ember_wide_rebalance_migrations_total counter\n\
         ember_wide_rebalance_migrations_total ",
    );
    push_u64_str(body, rb.migrations_total);
    body.push_str(
        "\n# HELP ember_wide_rebalance_migrations_by_reason_total Committed live decoding lane migrations across Wide DP-EP ranks by trigger reason.\n\
         # TYPE ember_wide_rebalance_migrations_by_reason_total counter\n",
    );
    for (reason, &count) in WIDE_REBALANCE_REASON_LABELS
        .iter()
        .zip(&rb.migrations_by_reason)
    {
        body.push_str("ember_wide_rebalance_migrations_by_reason_total{reason=\"");
        body.push_str(reason);
        body.push_str("\"} ");
        push_u64_str(body, count);
        body.push('\n');
    }
    body.push_str(
        "# HELP ember_wide_rebalance_aborts_total Fail-closed Wide live lane rebalance aborts before Stage 3 handoff.\n\
         # TYPE ember_wide_rebalance_aborts_total counter\n\
         ember_wide_rebalance_aborts_total ",
    );
    push_u64_str(body, rb.aborts_total);
    body.push_str(
        "\n# HELP ember_wide_rebalance_p2p_bytes_total Cumulative BAR1 P2P bytes copied by Wide live lane migrations.\n\
         # TYPE ember_wide_rebalance_p2p_bytes_total counter\n\
         ember_wide_rebalance_p2p_bytes_total ",
    );
    push_u64_str(body, rb.p2p_bytes_total);
    body.push_str(
        "\n# HELP ember_wide_rebalance_local_d2d_bytes_total Cumulative local GDDR7 D2D bytes copied for digest-deduped blocks during Wide live lane migrations.\n\
         # TYPE ember_wide_rebalance_local_d2d_bytes_total counter\n\
         ember_wide_rebalance_local_d2d_bytes_total ",
    );
    push_u64_str(body, rb.local_d2d_bytes_total);
    body.push_str(
        "\n# HELP ember_wide_rebalance_dedup_saved_p2p_bytes_total Cumulative PCIe P2P bytes avoided via destination block-digest dedup during Wide live lane migrations.\n\
         # TYPE ember_wide_rebalance_dedup_saved_p2p_bytes_total counter\n\
         ember_wide_rebalance_dedup_saved_p2p_bytes_total ",
    );
    push_u64_str(body, rb.dedup_saved_p2p_bytes_total);
    body.push_str(
        "\n# HELP ember_wide_rebalance_histogram_elided_bytes_total Cumulative sampling-histogram bytes elided on penalty-free Wide live lane migrations.\n\
         # TYPE ember_wide_rebalance_histogram_elided_bytes_total counter\n\
         ember_wide_rebalance_histogram_elided_bytes_total ",
    );
    push_u64_str(body, rb.histogram_elided_bytes_total);
    body.push('\n');
}

fn write_wide_rebalance_json_fields(out: &mut String, rb: WideRebalanceStats) {
    out.push_str(",\"ember_wide_rebalance_checks_total\":");
    push_u64_str(out, rb.checks_total);
    out.push_str(",\"ember_wide_rebalance_plans_total\":");
    push_u64_str(out, rb.plans_total);
    for (reason, &count) in WIDE_REBALANCE_REASON_LABELS.iter().zip(&rb.plans_by_reason) {
        out.push_str(",\"ember_wide_rebalance_plans_by_reason_total{reason=\\\"");
        out.push_str(reason);
        out.push_str("\\\"}\":");
        push_u64_str(out, count);
    }
    out.push_str(",\"ember_wide_rebalance_migrations_total\":");
    push_u64_str(out, rb.migrations_total);
    for (reason, &count) in WIDE_REBALANCE_REASON_LABELS
        .iter()
        .zip(&rb.migrations_by_reason)
    {
        out.push_str(",\"ember_wide_rebalance_migrations_by_reason_total{reason=\\\"");
        out.push_str(reason);
        out.push_str("\\\"}\":");
        push_u64_str(out, count);
    }
    out.push_str(",\"ember_wide_rebalance_aborts_total\":");
    push_u64_str(out, rb.aborts_total);
    out.push_str(",\"ember_wide_rebalance_p2p_bytes_total\":");
    push_u64_str(out, rb.p2p_bytes_total);
    out.push_str(",\"ember_wide_rebalance_local_d2d_bytes_total\":");
    push_u64_str(out, rb.local_d2d_bytes_total);
    out.push_str(",\"ember_wide_rebalance_dedup_saved_p2p_bytes_total\":");
    push_u64_str(out, rb.dedup_saved_p2p_bytes_total);
    out.push_str(",\"ember_wide_rebalance_histogram_elided_bytes_total\":");
    push_u64_str(out, rb.histogram_elided_bytes_total);
}

fn render_wide_rebalance_json(
    map: &mut serde_json::Map<String, serde_json::Value>,
    rb: WideRebalanceStats,
) {
    map.insert(
        "ember_wide_rebalance_checks_total".into(),
        rb.checks_total.into(),
    );
    map.insert(
        "ember_wide_rebalance_plans_total".into(),
        rb.plans_total.into(),
    );
    for (reason, &count) in WIDE_REBALANCE_REASON_LABELS.iter().zip(&rb.plans_by_reason) {
        map.insert(
            format!("ember_wide_rebalance_plans_by_reason_total{{reason=\"{reason}\"}}"),
            count.into(),
        );
    }
    map.insert(
        "ember_wide_rebalance_migrations_total".into(),
        rb.migrations_total.into(),
    );
    for (reason, &count) in WIDE_REBALANCE_REASON_LABELS
        .iter()
        .zip(&rb.migrations_by_reason)
    {
        map.insert(
            format!("ember_wide_rebalance_migrations_by_reason_total{{reason=\"{reason}\"}}"),
            count.into(),
        );
    }
    map.insert(
        "ember_wide_rebalance_aborts_total".into(),
        rb.aborts_total.into(),
    );
    map.insert(
        "ember_wide_rebalance_p2p_bytes_total".into(),
        rb.p2p_bytes_total.into(),
    );
    map.insert(
        "ember_wide_rebalance_local_d2d_bytes_total".into(),
        rb.local_d2d_bytes_total.into(),
    );
    map.insert(
        "ember_wide_rebalance_dedup_saved_p2p_bytes_total".into(),
        rb.dedup_saved_p2p_bytes_total.into(),
    );
    map.insert(
        "ember_wide_rebalance_histogram_elided_bytes_total".into(),
        rb.histogram_elided_bytes_total.into(),
    );
}

pub(crate) const DUAL_MODE_WIDEN_REASONS: [&str; 7] = [
    "lane_count",
    "kv_budget",
    "tool_mask",
    "peer_headroom",
    "host_return",
    "narrow_graph_class_missing",
    "unclassified",
];

/// World-level shadow gauges pulled from [`DualModeWorldState`] so rank 0's
/// `/metrics` scrape always reflects cross-rank shadow state even if a peer
/// rank completed the most recent probe drain.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct DualModeShadowWorldGauges {
    pub(crate) mode: u64,
    pub(crate) slots_per_rank: u64,
    pub(crate) vram_bytes_per_rank: u64,
    pub(crate) populated_slots: u64,
    pub(crate) total_slots: u64,
    pub(crate) oracle_topk_remote_deflected_bps: u64,
    pub(crate) oracle_uniform_bps: [u64; 5],
    pub(crate) oracle_elastic_bps: [u64; 4],
    pub(crate) refresh_epochs: u64,
    pub(crate) swaps_applied: u64,
    pub(crate) swap_p2p_bytes: u64,
    pub(crate) remote_deflected_bps: u64,
    pub(crate) wire_sends_eliminated_bps: u64,
}

/// Pure-value snapshot of [`DualModeWorldState`] captured at `/metrics` time.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct DualModeMetricsSnapshot {
    pub(crate) narrow_active: bool,
    pub(crate) mirror_in_flight: bool,
    pub(crate) narrow_to_wide: u64,
    pub(crate) wide_to_narrow: u64,
    pub(crate) widen_by_reason: [u64; 7],
    pub(crate) p2p_bytes_transferred: u64,
    pub(crate) checkpoint_hydrations: u64,
    pub(crate) wide_peer_hydration: WidePeerHydrationStatsSnapshot,
    pub(crate) shadow_world: Option<DualModeShadowWorldGauges>,
}

impl DualModeMetricsSnapshot {
    pub(crate) fn from_world(world: &DualModeWorldState) -> Self {
        let h = world.health_snapshot();
        let shadow_world = h.shadow_eplb.map(|s| DualModeShadowWorldGauges {
            mode: s.mode.as_metric_code(),
            slots_per_rank: s.shadow_slots_per_rank as u64,
            vram_bytes_per_rank: s.shadow_vram_bytes_per_rank,
            populated_slots: s.populated_slots as u64,
            total_slots: s.total_slots as u64,
            oracle_topk_remote_deflected_bps: u64::from(s.routing.oracle_topk_remote_deflected_bps),
            oracle_uniform_bps: std::array::from_fn(|i| {
                u64::from(s.routing.oracle_curve.uniform_bps[i])
            }),
            oracle_elastic_bps: std::array::from_fn(|i| {
                u64::from(s.routing.oracle_curve.elastic_bps[i])
            }),
            refresh_epochs: s.refresh_epoch,
            swaps_applied: s.total_swaps_applied,
            swap_p2p_bytes: s.total_swap_p2p_bytes,
            remote_deflected_bps: u64::from(s.routing.remote_deflected_bps()),
            wire_sends_eliminated_bps: u64::from(s.routing.wire_sends_eliminated_bps()),
        });
        Self {
            narrow_active: matches!(h.active_mode, ExecutionMode::Narrow),
            mirror_in_flight: h.mirror_in_flight,
            narrow_to_wide: h.stats.narrow_to_wide,
            wide_to_narrow: h.stats.wide_to_narrow,
            widen_by_reason: [
                h.stats.widen_lane_count,
                h.stats.widen_kv_budget,
                h.stats.widen_tool_mask,
                h.stats.widen_peer_headroom,
                h.stats.widen_host_return,
                h.stats.widen_graph_class,
                h.stats.widen_unclassified,
            ],
            p2p_bytes_transferred: h.p2p_bytes_transferred,
            checkpoint_hydrations: h.checkpoint_hydrations,
            wide_peer_hydration: h.wide_peer_hydration,
            shadow_world,
        }
    }
}

/// Overlay live world-scoped shadow gauges from `DualModeMetricsSnapshot` when
/// available, while preserving rank-local probe counters (`Scope::Sum`).
#[inline]
fn resolve_shadow_metrics(
    phase: PhaseMetricsSnapshot,
    dual_mode: Option<DualModeMetricsSnapshot>,
) -> Option<ShadowMetricsSnapshot> {
    let mut s = phase.shadow?;
    if let Some(w) = dual_mode.and_then(|dm| dm.shadow_world) {
        s.mode = w.mode;
        s.slots_per_rank = w.slots_per_rank;
        s.vram_bytes_per_rank = w.vram_bytes_per_rank;
        s.populated_slots = w.populated_slots;
        s.total_slots = w.total_slots;
        s.oracle_topk_remote_deflected_bps = w.oracle_topk_remote_deflected_bps;
        s.oracle_uniform_bps = w.oracle_uniform_bps;
        s.oracle_elastic_bps = w.oracle_elastic_bps;
        s.refresh_epochs = w.refresh_epochs;
        s.swaps_applied = w.swaps_applied;
        s.swap_p2p_bytes = w.swap_p2p_bytes;
        s.remote_deflected_bps = w.remote_deflected_bps;
        s.wire_sends_eliminated_bps = w.wire_sends_eliminated_bps;
    }
    Some(s)
}

/// Append phase-active and (when attached) dual-mode series to a Prometheus
/// exposition document. Called right after the core request/token counters so
/// every scrape carries cumulative active-phase denominators.
pub(crate) fn render_prometheus(
    body: &mut String,
    m: &Metrics,
    phase: PhaseMetricsSnapshot,
    dual_mode: Option<DualModeMetricsSnapshot>,
    wide_rebalance: Option<WideRebalanceStats>,
) {
    let uncached = m.prompt_tokens.saturating_sub(m.cached_tokens);
    body.push_str(
        "# HELP ember_uncached_prompt_tokens_total Uncached prompt tokens prefilled since boot (prompt_tokens - cached_tokens).\n\
         # TYPE ember_uncached_prompt_tokens_total counter\n\
         ember_uncached_prompt_tokens_total ",
    );
    push_u64_str(body, uncached);
    body.push('\n');
    super::live_tokens::render_prometheus(body, phase.live_tokens);
    body.push_str(
        "# HELP ember_prefill_active_seconds_total Cumulative active seconds during which prefill was executing (pure prefill + hetero overlap).\n\
         # TYPE ember_prefill_active_seconds_total counter\n\
         ember_prefill_active_seconds_total ",
    );
    push_f64_fixed6_str(body, phase.prefill_active_seconds());
    body.push_str(
        "\n# HELP ember_decode_active_seconds_total Cumulative active seconds during which decode or speculation was executing (pure decode + hetero overlap).\n\
         # TYPE ember_decode_active_seconds_total counter\n\
         ember_decode_active_seconds_total ",
    );
    push_f64_fixed6_str(body, phase.decode_active_seconds());
    body.push_str(
        "\n# HELP ember_hetero_overlap_seconds_total Cumulative active seconds during which prefill and decode overlapped in the same wave (subset of both prefill_active and decode_active).\n\
         # TYPE ember_hetero_overlap_seconds_total counter\n\
         ember_hetero_overlap_seconds_total ",
    );
    push_f64_fixed6_str(body, phase.hetero_overlap_seconds());
    body.push_str(
        "\n# HELP ember_phase_steps_total Completed execution steps by phase (prefill, decode, hetero).\n\
         # TYPE ember_phase_steps_total counter\n",
    );
    for kind in PhaseKind::ALL {
        body.push_str("ember_phase_steps_total{phase=\"");
        body.push_str(kind.label());
        body.push_str("\"} ");
        push_u64_str(body, phase.phase_steps[kind as usize]);
        body.push('\n');
    }
    if let Some(rb) = wide_rebalance {
        render_wide_rebalance_prometheus(body, rb);
    }
    if let Some(sa) = phase.sa_tail {
        body.push_str(
            "# HELP ember_sa_tail_rounds_total Completed split speculative rounds with SA tail extension enabled.\n\
             # TYPE ember_sa_tail_rounds_total counter\n\
             ember_sa_tail_rounds_total ",
        );
        push_u64_str(body, sa.rounds);
        body.push_str(
            "\n# HELP ember_sa_tail_triggered_lanes_total Submitted lanes that received at least one host-staged SA tail draft token.\n\
             # TYPE ember_sa_tail_triggered_lanes_total counter\n\
             ember_sa_tail_triggered_lanes_total ",
        );
        push_u64_str(body, sa.triggered_lanes);
        body.push_str(
            "\n# HELP ember_sa_tail_draft_tokens_total Host-staged Prompt+Self SA tail draft tokens offered to Phase-2 verification.\n\
             # TYPE ember_sa_tail_draft_tokens_total counter\n\
             ember_sa_tail_draft_tokens_total ",
        );
        push_u64_str(body, sa.draft_tokens);
        body.push_str(
            "\n# HELP ember_sa_tail_accepted_tokens_total Prompt+Self SA tail draft tokens accepted beyond the DSpark chain.\n\
             # TYPE ember_sa_tail_accepted_tokens_total counter\n\
             ember_sa_tail_accepted_tokens_total ",
        );
        push_u64_str(body, sa.accepted_tokens);
        body.push_str(
            "\n# HELP ember_sa_tail_h2d_bytes_total Cumulative H2D bytes staged for SA tail extension payloads.\n\
             # TYPE ember_sa_tail_h2d_bytes_total counter\n\
             ember_sa_tail_h2d_bytes_total ",
        );
        push_u64_str(body, sa.h2d_bytes);
        body.push_str(
            "\n# HELP ember_sa_tail_prefix_cache_bytes Tracked live host bytes in per-rank SharedPrefixSaCache.\n\
             # TYPE ember_sa_tail_prefix_cache_bytes gauge\n\
             ember_sa_tail_prefix_cache_bytes ",
        );
        push_u64_str(body, sa.prefix_cache_bytes);
        body.push_str(
            "\n# HELP ember_sa_tail_slot_table_bytes Live heap bytes in mutable per-slot PromptSelfSuffixAutomaton buffers.\n\
             # TYPE ember_sa_tail_slot_table_bytes gauge\n\
             ember_sa_tail_slot_table_bytes ",
        );
        push_u64_str(body, sa.slot_table_bytes);
        body.push('\n');
    }

    if let Some(sh) = resolve_shadow_metrics(phase, dual_mode) {
        body.push_str(
            "# HELP ember_shadow_mode Active runtime EP shadow-expert mode (0 = off, 1 = auto, 2 = probe, 3 = static).\n\
             # TYPE ember_shadow_mode gauge\n\
             ember_shadow_mode ",
        );
        push_u64_str(body, sh.mode);
        body.push_str(
            "\n# HELP ember_shadow_slots_per_rank Declared per-rank shadow slot cap for a MoE layer.\n\
             # TYPE ember_shadow_slots_per_rank gauge\n\
             ember_shadow_slots_per_rank ",
        );
        push_u64_str(body, sh.slots_per_rank);
        body.push_str(
            "\n# HELP ember_shadow_vram_bytes_per_rank Resident per-rank VRAM bytes consumed by shadow expert slots and lookup tables.\n\
             # TYPE ember_shadow_vram_bytes_per_rank gauge\n\
             ember_shadow_vram_bytes_per_rank ",
        );
        push_u64_str(body, sh.vram_bytes_per_rank);
        body.push_str(
            "\n# HELP ember_shadow_populated_slots Fleet-wide active shadow slots populated in device lookup tables (0 under --ep-shadow=off).\n\
             # TYPE ember_shadow_populated_slots gauge\n\
             ember_shadow_populated_slots ",
        );
        push_u64_str(body, sh.populated_slots);
        body.push_str(
            "\n# HELP ember_shadow_total_slots Fleet-wide shadow slots (world size times the sum of per-layer slots).\n\
             # TYPE ember_shadow_total_slots gauge\n\
             ember_shadow_total_slots ",
        );
        push_u64_str(body, sh.total_slots);
        body.push_str(
            "\n# HELP ember_shadow_oracle_topk_remote_deflected_bps Hindsight oracle upper bound (0..10000 bps) on remote token deflection achievable with the same K slots per rank.\n\
             # TYPE ember_shadow_oracle_topk_remote_deflected_bps gauge\n\
             ember_shadow_oracle_topk_remote_deflected_bps ",
        );
        push_u64_str(body, sh.oracle_topk_remote_deflected_bps);
        for (i, k) in crate::dual_mode::shadow_oracle::SHADOW_ORACLE_UNIFORM_KS
            .iter()
            .enumerate()
        {
            body.push_str("\n# HELP ember_shadow_oracle_uniform_k");
            push_u64_str(body, *k as u64);
            body.push_str(
                "_bps Hindsight oracle remote token deflection (0..10000 bps) for uniform K=",
            );
            push_u64_str(body, *k as u64);
            body.push_str(
                " shadow slots per rank per layer.\n# TYPE ember_shadow_oracle_uniform_k",
            );
            push_u64_str(body, *k as u64);
            body.push_str("_bps gauge\nember_shadow_oracle_uniform_k");
            push_u64_str(body, *k as u64);
            body.push_str("_bps ");
            push_u64_str(body, sh.oracle_uniform_bps[i]);
        }
        for (i, k_avg) in crate::dual_mode::shadow_oracle::SHADOW_ORACLE_ELASTIC_K_AVGS
            .iter()
            .enumerate()
        {
            body.push_str("\n# HELP ember_shadow_oracle_elastic_k");
            push_u64_str(body, *k_avg as u64);
            body.push_str("_bps Hindsight oracle remote token deflection (0..10000 bps) for elastic per-layer waterfill K_l in [0,16] at average K=");
            push_u64_str(body, *k_avg as u64);
            body.push_str(".\n# TYPE ember_shadow_oracle_elastic_k");
            push_u64_str(body, *k_avg as u64);
            body.push_str("_bps gauge\nember_shadow_oracle_elastic_k");
            push_u64_str(body, *k_avg as u64);
            body.push_str("_bps ");
            push_u64_str(body, sh.oracle_elastic_bps[i]);
        }
        body.push_str(
            "\n# HELP ember_shadow_remote_deflected_bps Live remote routed token deflection rate in basis points (0..10000) for online adaptive shadow-expert EPLB.\n\
             # TYPE ember_shadow_remote_deflected_bps gauge\n\
             ember_shadow_remote_deflected_bps ",
        );
        push_u64_str(body, sh.remote_deflected_bps);
        body.push_str(
            "\n# HELP ember_shadow_wire_sends_eliminated_bps Live deduplicated remote PCIe Dispatch+Combine sends eliminated rate in basis points (0..10000) for online adaptive shadow-expert EPLB.\n\
             # TYPE ember_shadow_wire_sends_eliminated_bps gauge\n\
             ember_shadow_wire_sends_eliminated_bps ",
        );
        push_u64_str(body, sh.wire_sends_eliminated_bps);
        body.push_str(
            "\n# HELP ember_shadow_refresh_epochs_total Completed online adaptive multi-rank shadow-expert EPLB refresh waves.\n\
             # TYPE ember_shadow_refresh_epochs_total counter\n\
             ember_shadow_refresh_epochs_total ",
        );
        push_u64_str(body, sh.refresh_epochs);
        body.push_str(
            "\n# HELP ember_shadow_swaps_applied_total Cumulative shadow-expert slot swaps applied online over PCIe P2P.\n\
             # TYPE ember_shadow_swaps_applied_total counter\n\
             ember_shadow_swaps_applied_total ",
        );
        push_u64_str(body, sh.swaps_applied);
        body.push_str(
            "\n# HELP ember_shadow_swap_p2p_bytes_total Cumulative PCIe BAR1 P2P weight/scale bytes copied by online adaptive shadow-expert swaps.\n\
             # TYPE ember_shadow_swap_p2p_bytes_total counter\n\
             ember_shadow_swap_p2p_bytes_total ",
        );
        push_u64_str(body, sh.swap_p2p_bytes);
        body.push_str(
            "\n# HELP ember_shadow_refresh_epoch_latency_seconds Wall-clock seconds of the most recent completed online adaptive shadow-expert EPLB refresh epoch on this rank.\n\
             # TYPE ember_shadow_refresh_epoch_latency_seconds gauge\n\
             ember_shadow_refresh_epoch_latency_seconds ",
        );
        push_f64_fixed6_str(body, sh.refresh_epoch_latency_seconds());
        body.push_str(
            "\n# HELP ember_shadow_refresh_elapsed_seconds_total Cumulative wall-clock seconds spent in completed online adaptive shadow-expert EPLB refresh epochs on this rank.\n\
             # TYPE ember_shadow_refresh_elapsed_seconds_total counter\n\
             ember_shadow_refresh_elapsed_seconds_total ",
        );
        push_f64_fixed6_str(body, sh.refresh_elapsed_seconds_total());
        body.push_str(
            "\n# HELP ember_shadow_swap_p2p_mib_per_second Committed world swap payload in MiB per second spent in refresh attempts on this rank, including rollback.\n\
             # TYPE ember_shadow_swap_p2p_mib_per_second gauge\n\
             ember_shadow_swap_p2p_mib_per_second ",
        );
        push_f64_fixed6_str(body, sh.swap_p2p_mib_per_second());
        body.push_str(
            "\n# HELP ember_shadow_probe_graphs_patched Total CUDA graph instances patched with in-graph shadow routing probes across all ranks.\n\
             # TYPE ember_shadow_probe_graphs_patched gauge\n\
             ember_shadow_probe_graphs_patched ",
        );
        push_u64_str(body, sh.probe_graphs_patched);
        body.push_str(
            "\n# HELP ember_shadow_probe_nodes_patched Total _EpShadowRoutePlanLaunch nodes patched with shadow routing probes across all ranks.\n\
             # TYPE ember_shadow_probe_nodes_patched gauge\n\
             ember_shadow_probe_nodes_patched ",
        );
        push_u64_str(body, sh.probe_nodes_patched);
        body.push_str(
            "\n# HELP ember_shadow_route_launches_total Cumulative _EpShadowRoutePlanLaunch executions observed by --ep-shadow=probe.\n\
             # TYPE ember_shadow_route_launches_total counter\n\
             ember_shadow_route_launches_total ",
        );
        push_u64_str(body, sh.route_launches);
        body.push_str(
            "\n# HELP ember_shadow_routed_tokens_total Cumulative valid (token, k) expert routing assignments observed by --ep-shadow=probe.\n\
             # TYPE ember_shadow_routed_tokens_total counter\n\
             ember_shadow_routed_tokens_total ",
        );
        push_u64_str(body, sh.routed_tokens);
        body.push_str(
            "\n# HELP ember_shadow_native_local_tokens_total Cumulative (token, k) assignments natively owned by the local EP rank.\n\
             # TYPE ember_shadow_native_local_tokens_total counter\n\
             ember_shadow_native_local_tokens_total ",
        );
        push_u64_str(body, sh.native_local_tokens);
        body.push_str(
            "\n# HELP ember_shadow_remote_routed_tokens_total Cumulative (token, k) assignments natively owned by a remote EP peer.\n\
             # TYPE ember_shadow_remote_routed_tokens_total counter\n\
             ember_shadow_remote_routed_tokens_total ",
        );
        push_u64_str(body, sh.remote_routed_tokens);
        body.push_str(
            "\n# HELP ember_shadow_hit_tokens_total Cumulative remote (token, k) assignments deflected onto local shadow expert slots.\n\
             # TYPE ember_shadow_hit_tokens_total counter\n\
             ember_shadow_hit_tokens_total ",
        );
        push_u64_str(body, sh.hit_tokens);
        body.push_str(
            "\n# HELP ember_shadow_baseline_remote_sends_total Cumulative deduplicated (token, peer) remote PCIe Dispatch+Combine sends required without shadows.\n\
             # TYPE ember_shadow_baseline_remote_sends_total counter\n\
             ember_shadow_baseline_remote_sends_total ",
        );
        push_u64_str(body, sh.baseline_remote_sends);
        body.push_str(
            "\n# HELP ember_shadow_actual_remote_sends_total Cumulative deduplicated (token, peer) remote PCIe Dispatch+Combine sends actually sent with shadows.\n\
             # TYPE ember_shadow_actual_remote_sends_total counter\n\
             ember_shadow_actual_remote_sends_total ",
        );
        push_u64_str(body, sh.actual_remote_sends);
        body.push_str(
            "\n# HELP ember_shadow_eliminated_remote_sends_total Cumulative deduplicated (token, peer) remote PCIe Dispatch+Combine sends completely eliminated by shadow slots.\n\
             # TYPE ember_shadow_eliminated_remote_sends_total counter\n\
             ember_shadow_eliminated_remote_sends_total ",
        );
        push_u64_str(body, sh.eliminated_remote_sends);
        body.push('\n');
    }

    let Some(dm) = dual_mode else {
        return;
    };
    body.push_str(
        "# HELP ember_dual_mode_narrow_active Active dual-mode execution state (1 = narrow TP-attention, 0 = wide DP-attention).\n\
         # TYPE ember_dual_mode_narrow_active gauge\n\
         ember_dual_mode_narrow_active ",
    );
    push_u64_str(body, u64::from(dm.narrow_active));
    body.push_str(
        "\n# HELP ember_dual_mode_mirror_in_flight Whether a Phase-1 Wide-to-Narrow P2P mirror transfer is currently in flight (1 = active, 0 = idle).\n\
         # TYPE ember_dual_mode_mirror_in_flight gauge\n\
         ember_dual_mode_mirror_in_flight ",
    );
    push_u64_str(body, u64::from(dm.mirror_in_flight));
    body.push_str(
        "\n# HELP ember_dual_mode_transitions_total Completed dual-mode transitions by direction.\n\
         # TYPE ember_dual_mode_transitions_total counter\n\
         ember_dual_mode_transitions_total{direction=\"narrow_to_wide\"} ",
    );
    push_u64_str(body, dm.narrow_to_wide);
    body.push_str("\nember_dual_mode_transitions_total{direction=\"wide_to_narrow\"} ");
    push_u64_str(body, dm.wide_to_narrow);
    body.push_str(
        "\n# HELP ember_dual_mode_widen_by_reason_total Narrow-to-Wide transitions attributed by trigger reason.\n\
         # TYPE ember_dual_mode_widen_by_reason_total counter\n",
    );
    for (reason, &count) in DUAL_MODE_WIDEN_REASONS.iter().zip(&dm.widen_by_reason) {
        body.push_str("ember_dual_mode_widen_by_reason_total{reason=\"");
        body.push_str(reason);
        body.push_str("\"} ");
        push_u64_str(body, count);
        body.push('\n');
    }
    body.push_str(
        "# HELP ember_dual_mode_steps_total Completed dual-mode steps by execution mode and phase.\n\
         # TYPE ember_dual_mode_steps_total counter\n",
    );
    for mode in PhaseExecMode::ALL {
        for kind in PhaseKind::ALL {
            body.push_str("ember_dual_mode_steps_total{mode=\"");
            body.push_str(mode.label());
            body.push_str("\",phase=\"");
            body.push_str(kind.label());
            body.push_str("\"} ");
            push_u64_str(body, phase.mode_phase_steps[mode as usize][kind as usize]);
            body.push('\n');
        }
    }
    body.push_str(
        "# HELP ember_dual_mode_p2p_bytes_total Cumulative peer-to-peer KV and continuation bytes copied by dual-mode transitions and hydrations.\n\
         # TYPE ember_dual_mode_p2p_bytes_total counter\n\
         ember_dual_mode_p2p_bytes_total ",
    );
    push_u64_str(body, dm.p2p_bytes_transferred);
    body.push_str(
        "\n# HELP ember_dual_mode_checkpoint_hydrations_total Cross-rank checkpoint hydrations completed into Narrow mode.\n\
         # TYPE ember_dual_mode_checkpoint_hydrations_total counter\n\
         ember_dual_mode_checkpoint_hydrations_total ",
    );
    push_u64_str(body, dm.checkpoint_hydrations);
    let wh = dm.wide_peer_hydration;
    body.push_str(
        "\n# HELP ember_wide_peer_hydration_attempts_total Attempted Wide cross-rank BAR1 P2P prefix hydration lookups.\n\
         # TYPE ember_wide_peer_hydration_attempts_total counter\n\
         ember_wide_peer_hydration_attempts_total ",
    );
    push_u64_str(body, wh.attempts);
    body.push_str(
        "\n# HELP ember_wide_peer_hydration_hits_total Completed Wide cross-rank BAR1 P2P prefix hydrations.\n\
         # TYPE ember_wide_peer_hydration_hits_total counter\n\
         ember_wide_peer_hydration_hits_total ",
    );
    push_u64_str(body, wh.hits);
    body.push_str(
        "\n# HELP ember_wide_peer_hydration_declines_total Declined Wide cross-rank BAR1 P2P prefix hydration attempts.\n\
         # TYPE ember_wide_peer_hydration_declines_total counter\n\
         ember_wide_peer_hydration_declines_total ",
    );
    push_u64_str(body, wh.declines);
    body.push_str(
        "\n# HELP ember_wide_peer_hydration_declines_by_reason_total Declined Wide cross-rank BAR1 P2P prefix hydration attempts by reason.\n\
         # TYPE ember_wide_peer_hydration_declines_by_reason_total counter\n",
    );
    for reason in WidePeerHydrationDeclineReason::ALL {
        body.push_str("ember_wide_peer_hydration_declines_by_reason_total{reason=\"");
        body.push_str(reason.label());
        body.push_str("\"} ");
        push_u64_str(body, wh.decline_count(reason));
        body.push('\n');
    }
    body.push_str(
        "# HELP ember_wide_peer_hydration_hydrated_tokens_total Cumulative prompt prefix tokens hydrated from peer DP ranks.\n\
         # TYPE ember_wide_peer_hydration_hydrated_tokens_total counter\n\
         ember_wide_peer_hydration_hydrated_tokens_total ",
    );
    push_u64_str(body, wh.hydrated_tokens);
    body.push_str(
        "\n# HELP ember_wide_peer_hydration_recompute_avoided_tokens_total Cumulative prefill tokens avoided via Wide cross-rank BAR1 P2P prefix hydration.\n\
         # TYPE ember_wide_peer_hydration_recompute_avoided_tokens_total counter\n\
         ember_wide_peer_hydration_recompute_avoided_tokens_total ",
    );
    push_u64_str(body, wh.recompute_avoided_tokens);
    body.push_str(
        "\n# HELP ember_wide_peer_hydration_bytes_total Cumulative BAR1 P2P bytes copied by Wide cross-rank prefix hydrations.\n\
         # TYPE ember_wide_peer_hydration_bytes_total counter\n\
         ember_wide_peer_hydration_bytes_total ",
    );
    push_u64_str(body, wh.bytes_copied);
    body.push_str(
        "\n# HELP ember_wide_peer_hydration_evictions_deferred_total Owner-rank cache evictions deferred by active Wide P2P hydration reader pins.\n\
         # TYPE ember_wide_peer_hydration_evictions_deferred_total counter\n\
         ember_wide_peer_hydration_evictions_deferred_total ",
    );
    push_u64_str(body, wh.evictions_deferred_by_pin);
    body.push_str(
        "\n# HELP ember_wide_peer_hydration_rollbacks_total Rolled-back Wide cross-rank P2P prefix hydrations.\n\
         # TYPE ember_wide_peer_hydration_rollbacks_total counter\n\
         ember_wide_peer_hydration_rollbacks_total ",
    );
    push_u64_str(body, wh.rollbacks);
    body.push('\n');
}

/// Zero-DOM JSON string writer matching [`render_json`] key-for-key and
/// value-for-value.
pub(crate) fn write_json_fields(
    out: &mut String,
    m: &Metrics,
    phase: PhaseMetricsSnapshot,
    dual_mode: Option<DualModeMetricsSnapshot>,
    wide_rebalance: Option<WideRebalanceStats>,
) {
    let uncached = m.prompt_tokens.saturating_sub(m.cached_tokens);
    out.push_str(",\"ember_uncached_prompt_tokens_total\":");
    push_u64_str(out, uncached);
    super::live_tokens::write_json_fields(out, phase.live_tokens);
    out.push_str(",\"ember_prefill_active_seconds_total\":");
    push_json_f64_str(out, phase.prefill_active_seconds());
    out.push_str(",\"ember_decode_active_seconds_total\":");
    push_json_f64_str(out, phase.decode_active_seconds());
    out.push_str(",\"ember_hetero_overlap_seconds_total\":");
    push_json_f64_str(out, phase.hetero_overlap_seconds());
    for kind in PhaseKind::ALL {
        out.push_str(",\"ember_phase_steps_total{phase=\\\"");
        out.push_str(kind.label());
        out.push_str("\\\"}\":");
        push_u64_str(out, phase.phase_steps[kind as usize]);
    }
    if let Some(rb) = wide_rebalance {
        write_wide_rebalance_json_fields(out, rb);
    }
    if let Some(sa) = phase.sa_tail {
        out.push_str(",\"ember_sa_tail_rounds_total\":");
        push_u64_str(out, sa.rounds);
        out.push_str(",\"ember_sa_tail_triggered_lanes_total\":");
        push_u64_str(out, sa.triggered_lanes);
        out.push_str(",\"ember_sa_tail_draft_tokens_total\":");
        push_u64_str(out, sa.draft_tokens);
        out.push_str(",\"ember_sa_tail_accepted_tokens_total\":");
        push_u64_str(out, sa.accepted_tokens);
        out.push_str(",\"ember_sa_tail_h2d_bytes_total\":");
        push_u64_str(out, sa.h2d_bytes);
        out.push_str(",\"ember_sa_tail_prefix_cache_bytes\":");
        push_u64_str(out, sa.prefix_cache_bytes);
        out.push_str(",\"ember_sa_tail_slot_table_bytes\":");
        push_u64_str(out, sa.slot_table_bytes);
    }

    if let Some(sh) = resolve_shadow_metrics(phase, dual_mode) {
        out.push_str(",\"ember_shadow_mode\":");
        push_u64_str(out, sh.mode);
        out.push_str(",\"ember_shadow_slots_per_rank\":");
        push_u64_str(out, sh.slots_per_rank);
        out.push_str(",\"ember_shadow_vram_bytes_per_rank\":");
        push_u64_str(out, sh.vram_bytes_per_rank);
        out.push_str(",\"ember_shadow_populated_slots\":");
        push_u64_str(out, sh.populated_slots);
        out.push_str(",\"ember_shadow_total_slots\":");
        push_u64_str(out, sh.total_slots);
        out.push_str(",\"ember_shadow_oracle_topk_remote_deflected_bps\":");
        push_u64_str(out, sh.oracle_topk_remote_deflected_bps);
        for (i, k) in crate::dual_mode::shadow_oracle::SHADOW_ORACLE_UNIFORM_KS
            .iter()
            .enumerate()
        {
            out.push_str(",\"ember_shadow_oracle_uniform_k");
            push_u64_str(out, *k as u64);
            out.push_str("_bps\":");
            push_u64_str(out, sh.oracle_uniform_bps[i]);
        }
        for (i, k_avg) in crate::dual_mode::shadow_oracle::SHADOW_ORACLE_ELASTIC_K_AVGS
            .iter()
            .enumerate()
        {
            out.push_str(",\"ember_shadow_oracle_elastic_k");
            push_u64_str(out, *k_avg as u64);
            out.push_str("_bps\":");
            push_u64_str(out, sh.oracle_elastic_bps[i]);
        }
        out.push_str(",\"ember_shadow_refresh_epochs_total\":");
        push_u64_str(out, sh.refresh_epochs);
        out.push_str(",\"ember_shadow_swaps_applied_total\":");
        push_u64_str(out, sh.swaps_applied);
        out.push_str(",\"ember_shadow_swap_p2p_bytes_total\":");
        push_u64_str(out, sh.swap_p2p_bytes);
        out.push_str(",\"ember_shadow_remote_deflected_bps\":");
        push_u64_str(out, sh.remote_deflected_bps);
        out.push_str(",\"ember_shadow_wire_sends_eliminated_bps\":");
        push_u64_str(out, sh.wire_sends_eliminated_bps);
        out.push_str(",\"ember_shadow_refresh_epoch_latency_seconds\":");
        push_json_f64_str(out, sh.refresh_epoch_latency_seconds());
        out.push_str(",\"ember_shadow_refresh_elapsed_seconds_total\":");
        push_json_f64_str(out, sh.refresh_elapsed_seconds_total());
        out.push_str(",\"ember_shadow_swap_p2p_mib_per_second\":");
        push_json_f64_str(out, sh.swap_p2p_mib_per_second());
        out.push_str(",\"ember_shadow_probe_graphs_patched\":");
        push_u64_str(out, sh.probe_graphs_patched);
        out.push_str(",\"ember_shadow_probe_nodes_patched\":");
        push_u64_str(out, sh.probe_nodes_patched);
        out.push_str(",\"ember_shadow_route_launches_total\":");
        push_u64_str(out, sh.route_launches);
        out.push_str(",\"ember_shadow_routed_tokens_total\":");
        push_u64_str(out, sh.routed_tokens);
        out.push_str(",\"ember_shadow_native_local_tokens_total\":");
        push_u64_str(out, sh.native_local_tokens);
        out.push_str(",\"ember_shadow_remote_routed_tokens_total\":");
        push_u64_str(out, sh.remote_routed_tokens);
        out.push_str(",\"ember_shadow_hit_tokens_total\":");
        push_u64_str(out, sh.hit_tokens);
        out.push_str(",\"ember_shadow_baseline_remote_sends_total\":");
        push_u64_str(out, sh.baseline_remote_sends);
        out.push_str(",\"ember_shadow_actual_remote_sends_total\":");
        push_u64_str(out, sh.actual_remote_sends);
        out.push_str(",\"ember_shadow_eliminated_remote_sends_total\":");
        push_u64_str(out, sh.eliminated_remote_sends);
    }

    let Some(dm) = dual_mode else {
        return;
    };
    out.push_str(",\"ember_dual_mode_narrow_active\":");
    push_u64_str(out, u64::from(dm.narrow_active));
    out.push_str(",\"ember_dual_mode_mirror_in_flight\":");
    push_u64_str(out, u64::from(dm.mirror_in_flight));
    out.push_str(",\"ember_dual_mode_transitions_total{direction=\\\"narrow_to_wide\\\"}\":");
    push_u64_str(out, dm.narrow_to_wide);
    out.push_str(",\"ember_dual_mode_transitions_total{direction=\\\"wide_to_narrow\\\"}\":");
    push_u64_str(out, dm.wide_to_narrow);
    for (reason, &count) in DUAL_MODE_WIDEN_REASONS.iter().zip(&dm.widen_by_reason) {
        out.push_str(",\"ember_dual_mode_widen_by_reason_total{reason=\\\"");
        out.push_str(reason);
        out.push_str("\\\"}\":");
        push_u64_str(out, count);
    }
    for mode in PhaseExecMode::ALL {
        for kind in PhaseKind::ALL {
            out.push_str(",\"ember_dual_mode_steps_total{mode=\\\"");
            out.push_str(mode.label());
            out.push_str("\\\",phase=\\\"");
            out.push_str(kind.label());
            out.push_str("\\\"}\":");
            push_u64_str(out, phase.mode_phase_steps[mode as usize][kind as usize]);
        }
    }
    out.push_str(",\"ember_dual_mode_p2p_bytes_total\":");
    push_u64_str(out, dm.p2p_bytes_transferred);
    out.push_str(",\"ember_dual_mode_checkpoint_hydrations_total\":");
    push_u64_str(out, dm.checkpoint_hydrations);
    let wh = dm.wide_peer_hydration;
    out.push_str(",\"ember_wide_peer_hydration_attempts_total\":");
    push_u64_str(out, wh.attempts);
    out.push_str(",\"ember_wide_peer_hydration_hits_total\":");
    push_u64_str(out, wh.hits);
    out.push_str(",\"ember_wide_peer_hydration_declines_total\":");
    push_u64_str(out, wh.declines);
    for reason in WidePeerHydrationDeclineReason::ALL {
        out.push_str(",\"ember_wide_peer_hydration_declines_by_reason_total{reason=\\\"");
        out.push_str(reason.label());
        out.push_str("\\\"}\":");
        push_u64_str(out, wh.decline_count(reason));
    }
    out.push_str(",\"ember_wide_peer_hydration_hydrated_tokens_total\":");
    push_u64_str(out, wh.hydrated_tokens);
    out.push_str(",\"ember_wide_peer_hydration_recompute_avoided_tokens_total\":");
    push_u64_str(out, wh.recompute_avoided_tokens);
    out.push_str(",\"ember_wide_peer_hydration_bytes_total\":");
    push_u64_str(out, wh.bytes_copied);
    out.push_str(",\"ember_wide_peer_hydration_evictions_deferred_total\":");
    push_u64_str(out, wh.evictions_deferred_by_pin);
    out.push_str(",\"ember_wide_peer_hydration_rollbacks_total\":");
    push_u64_str(out, wh.rollbacks);
}

/// DOM JSON builder matching [`write_json_fields`] identically.
pub(crate) fn render_json(
    map: &mut serde_json::Map<String, serde_json::Value>,
    m: &Metrics,
    phase: PhaseMetricsSnapshot,
    dual_mode: Option<DualModeMetricsSnapshot>,
    wide_rebalance: Option<WideRebalanceStats>,
) {
    let uncached = m.prompt_tokens.saturating_sub(m.cached_tokens);
    map.insert("ember_uncached_prompt_tokens_total".into(), uncached.into());
    super::live_tokens::render_json(map, phase.live_tokens);
    map.insert(
        "ember_prefill_active_seconds_total".into(),
        phase.prefill_active_seconds().into(),
    );
    map.insert(
        "ember_decode_active_seconds_total".into(),
        phase.decode_active_seconds().into(),
    );
    map.insert(
        "ember_hetero_overlap_seconds_total".into(),
        phase.hetero_overlap_seconds().into(),
    );
    for kind in PhaseKind::ALL {
        map.insert(
            format!("ember_phase_steps_total{{phase=\"{}\"}}", kind.label()),
            phase.phase_steps[kind as usize].into(),
        );
    }
    if let Some(rb) = wide_rebalance {
        render_wide_rebalance_json(map, rb);
    }
    if let Some(sa) = phase.sa_tail {
        map.insert("ember_sa_tail_rounds_total".into(), sa.rounds.into());
        map.insert(
            "ember_sa_tail_triggered_lanes_total".into(),
            sa.triggered_lanes.into(),
        );
        map.insert(
            "ember_sa_tail_draft_tokens_total".into(),
            sa.draft_tokens.into(),
        );
        map.insert(
            "ember_sa_tail_accepted_tokens_total".into(),
            sa.accepted_tokens.into(),
        );
        map.insert("ember_sa_tail_h2d_bytes_total".into(), sa.h2d_bytes.into());
        map.insert(
            "ember_sa_tail_prefix_cache_bytes".into(),
            sa.prefix_cache_bytes.into(),
        );
        map.insert(
            "ember_sa_tail_slot_table_bytes".into(),
            sa.slot_table_bytes.into(),
        );
    }

    if let Some(sh) = resolve_shadow_metrics(phase, dual_mode) {
        map.insert("ember_shadow_mode".into(), sh.mode.into());
        map.insert(
            "ember_shadow_slots_per_rank".into(),
            sh.slots_per_rank.into(),
        );
        map.insert(
            "ember_shadow_vram_bytes_per_rank".into(),
            sh.vram_bytes_per_rank.into(),
        );
        map.insert(
            "ember_shadow_populated_slots".into(),
            sh.populated_slots.into(),
        );
        map.insert("ember_shadow_total_slots".into(), sh.total_slots.into());
        map.insert(
            "ember_shadow_oracle_topk_remote_deflected_bps".into(),
            sh.oracle_topk_remote_deflected_bps.into(),
        );
        for (i, k) in crate::dual_mode::shadow_oracle::SHADOW_ORACLE_UNIFORM_KS
            .iter()
            .enumerate()
        {
            map.insert(
                format!("ember_shadow_oracle_uniform_k{k}_bps"),
                sh.oracle_uniform_bps[i].into(),
            );
        }
        for (i, k_avg) in crate::dual_mode::shadow_oracle::SHADOW_ORACLE_ELASTIC_K_AVGS
            .iter()
            .enumerate()
        {
            map.insert(
                format!("ember_shadow_oracle_elastic_k{k_avg}_bps"),
                sh.oracle_elastic_bps[i].into(),
            );
        }
        map.insert(
            "ember_shadow_refresh_epochs_total".into(),
            sh.refresh_epochs.into(),
        );
        map.insert(
            "ember_shadow_swaps_applied_total".into(),
            sh.swaps_applied.into(),
        );
        map.insert(
            "ember_shadow_swap_p2p_bytes_total".into(),
            sh.swap_p2p_bytes.into(),
        );
        map.insert(
            "ember_shadow_remote_deflected_bps".into(),
            sh.remote_deflected_bps.into(),
        );
        map.insert(
            "ember_shadow_wire_sends_eliminated_bps".into(),
            sh.wire_sends_eliminated_bps.into(),
        );
        map.insert(
            "ember_shadow_refresh_epoch_latency_seconds".into(),
            sh.refresh_epoch_latency_seconds().into(),
        );
        map.insert(
            "ember_shadow_refresh_elapsed_seconds_total".into(),
            sh.refresh_elapsed_seconds_total().into(),
        );
        map.insert(
            "ember_shadow_swap_p2p_mib_per_second".into(),
            sh.swap_p2p_mib_per_second().into(),
        );
        map.insert(
            "ember_shadow_probe_graphs_patched".into(),
            sh.probe_graphs_patched.into(),
        );
        map.insert(
            "ember_shadow_probe_nodes_patched".into(),
            sh.probe_nodes_patched.into(),
        );
        map.insert(
            "ember_shadow_route_launches_total".into(),
            sh.route_launches.into(),
        );
        map.insert(
            "ember_shadow_routed_tokens_total".into(),
            sh.routed_tokens.into(),
        );
        map.insert(
            "ember_shadow_native_local_tokens_total".into(),
            sh.native_local_tokens.into(),
        );
        map.insert(
            "ember_shadow_remote_routed_tokens_total".into(),
            sh.remote_routed_tokens.into(),
        );
        map.insert("ember_shadow_hit_tokens_total".into(), sh.hit_tokens.into());
        map.insert(
            "ember_shadow_baseline_remote_sends_total".into(),
            sh.baseline_remote_sends.into(),
        );
        map.insert(
            "ember_shadow_actual_remote_sends_total".into(),
            sh.actual_remote_sends.into(),
        );
        map.insert(
            "ember_shadow_eliminated_remote_sends_total".into(),
            sh.eliminated_remote_sends.into(),
        );
    }

    let Some(dm) = dual_mode else {
        return;
    };
    map.insert(
        "ember_dual_mode_narrow_active".into(),
        u64::from(dm.narrow_active).into(),
    );
    map.insert(
        "ember_dual_mode_mirror_in_flight".into(),
        u64::from(dm.mirror_in_flight).into(),
    );
    map.insert(
        "ember_dual_mode_transitions_total{direction=\"narrow_to_wide\"}".into(),
        dm.narrow_to_wide.into(),
    );
    map.insert(
        "ember_dual_mode_transitions_total{direction=\"wide_to_narrow\"}".into(),
        dm.wide_to_narrow.into(),
    );
    for (reason, &count) in DUAL_MODE_WIDEN_REASONS.iter().zip(&dm.widen_by_reason) {
        map.insert(
            format!("ember_dual_mode_widen_by_reason_total{{reason=\"{reason}\"}}"),
            count.into(),
        );
    }
    for mode in PhaseExecMode::ALL {
        for kind in PhaseKind::ALL {
            map.insert(
                format!(
                    "ember_dual_mode_steps_total{{mode=\"{}\",phase=\"{}\"}}",
                    mode.label(),
                    kind.label()
                ),
                phase.mode_phase_steps[mode as usize][kind as usize].into(),
            );
        }
    }
    map.insert(
        "ember_dual_mode_p2p_bytes_total".into(),
        dm.p2p_bytes_transferred.into(),
    );
    map.insert(
        "ember_dual_mode_checkpoint_hydrations_total".into(),
        dm.checkpoint_hydrations.into(),
    );
    let wh = dm.wide_peer_hydration;
    map.insert(
        "ember_wide_peer_hydration_attempts_total".into(),
        wh.attempts.into(),
    );
    map.insert(
        "ember_wide_peer_hydration_hits_total".into(),
        wh.hits.into(),
    );
    map.insert(
        "ember_wide_peer_hydration_declines_total".into(),
        wh.declines.into(),
    );
    for reason in WidePeerHydrationDeclineReason::ALL {
        map.insert(
            format!(
                "ember_wide_peer_hydration_declines_by_reason_total{{reason=\"{}\"}}",
                reason.label()
            ),
            wh.decline_count(reason).into(),
        );
    }
    map.insert(
        "ember_wide_peer_hydration_hydrated_tokens_total".into(),
        wh.hydrated_tokens.into(),
    );
    map.insert(
        "ember_wide_peer_hydration_recompute_avoided_tokens_total".into(),
        wh.recompute_avoided_tokens.into(),
    );
    map.insert(
        "ember_wide_peer_hydration_bytes_total".into(),
        wh.bytes_copied.into(),
    );
    map.insert(
        "ember_wide_peer_hydration_evictions_deferred_total".into(),
        wh.evictions_deferred_by_pin.into(),
    );
    map.insert(
        "ember_wide_peer_hydration_rollbacks_total".into(),
        wh.rollbacks.into(),
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dual_mode::{DualModePolicy, TransitionReason};
    use crate::serve::device_perf::{DevicePerf, Shape};
    use crate::serve::metrics::{
        metrics_body, metrics_body_serving_with_summaries, metrics_json,
        render_metrics_json_parity_pair, MetricsSnapshotInput,
    };
    use crate::serve::HygieneCounters;

    #[test]
    fn phase_counters_accumulate_and_render_identically_in_prometheus_and_json() {
        let m = Metrics {
            prompt_tokens: 10_000,
            cached_tokens: 2_000,
            ..Metrics::default()
        };
        m.phase
            .record_step(PhaseExecMode::Wide, PhaseKind::Prefill, 50_000);
        m.phase
            .record_step(PhaseExecMode::Wide, PhaseKind::Decode, 12_500);
        m.phase
            .record_step(PhaseExecMode::Wide, PhaseKind::Hetero, 25_000);
        m.phase
            .record_step(PhaseExecMode::Narrow, PhaseKind::Decode, 5_000);

        let prom = metrics_body(&m);
        assert!(prom.contains("ember_uncached_prompt_tokens_total 8000\n"));
        assert!(prom.contains("ember_prefill_active_seconds_total 0.075000\n"));
        assert!(prom.contains("ember_decode_active_seconds_total 0.042500\n"));
        assert!(prom.contains("ember_hetero_overlap_seconds_total 0.025000\n"));
        assert!(prom.contains("ember_phase_steps_total{phase=\"prefill\"} 1\n"));
        assert!(prom.contains("ember_phase_steps_total{phase=\"decode\"} 2\n"));
        assert!(prom.contains("ember_phase_steps_total{phase=\"hetero\"} 1\n"));
        // Class A isolation: without DualModeWorldState, zero dual-mode series appear.
        assert!(!prom.contains("ember_dual_mode_narrow_active"));
        assert!(!prom.contains("ember_dual_mode_steps_total"));
        assert!(!prom.contains("ember_wide_peer_hydration_recompute_avoided_tokens_total"));

        let dom = metrics_json(&m, None);
        assert_eq!(dom["ember_uncached_prompt_tokens_total"], 8000);
        assert_eq!(dom["ember_prefill_active_seconds_total"], 0.075);
        assert_eq!(dom["ember_decode_active_seconds_total"], 0.0425);
        assert_eq!(dom["ember_hetero_overlap_seconds_total"], 0.025);
        assert_eq!(dom["ember_phase_steps_total{phase=\"decode\"}"], 2);
        assert!(dom.get("ember_dual_mode_narrow_active").is_none());

        // Verify zero-DOM JSON string and lazy snapshot agree identically with DOM JSON.
        let (direct_str, dom_full) = render_metrics_json_parity_pair(
            &m,
            None,
            None,
            HygieneCounters::default(),
            Default::default(),
            None,
            None,
        );
        let direct_parsed: serde_json::Value =
            serde_json::from_str(&direct_str).expect("valid direct JSON");
        assert_eq!(direct_parsed, dom_full);

        let snap =
            MetricsSnapshotInput::capture(&m, None, None, HygieneCounters::default(), None, None);
        let lazy_parsed: serde_json::Value =
            serde_json::from_str(&snap.render_json_string_with_pending(0))
                .expect("valid lazy JSON");
        assert_eq!(lazy_parsed, snap.render_dom_json_with_pending(0));
    }

    #[test]
    fn dual_mode_metrics_render_narrow_active_transitions_and_mode_phase_steps() {
        let world = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
            4, 16,
        )));
        world.force_widen_because(TransitionReason::LaneCountExceedsNarrowCap);
        world.record_p2p_bytes(16_384);
        world.record_checkpoint_hydration(0);
        world.record_wide_peer_hydration_commit(
            &crate::dual_mode::p2p_transfer::PointToPointTransferReceipt {
                transfer_id: 1,
                src_rank: 0,
                dst_rank: 1,
                dst_page_table: vec![1, 2],
                pinned_blocks: vec![],
                allocated_pages: vec![(0, None, 1), (1, None, 2)],
                kv_dma_ops: 1,
                kv_dma_bytes: 2_048,
                state_dma_bytes: 1_024,
                histogram_dma_bytes: 0,
                total_dma_ops: 2,
                total_dma_bytes: 3_072,
                sync: crate::dual_mode::p2p_transfer::PeerTransferSync::StreamSync,
            },
            4_096,
            3_072,
        );
        world.record_wide_peer_hydration_rollback();

        let m = Metrics {
            dual_mode: Some(DualModeMetricsHandle::new(Arc::clone(&world))),
            ..Metrics::default()
        };
        m.phase
            .record_step(PhaseExecMode::Narrow, PhaseKind::Prefill, 40_000);
        m.phase
            .record_step(PhaseExecMode::Narrow, PhaseKind::Decode, 8_000);
        m.phase
            .record_step(PhaseExecMode::Wide, PhaseKind::Hetero, 20_000);

        let prom = metrics_body(&m);
        assert!(prom.contains("ember_dual_mode_narrow_active 0\n"));
        assert!(prom.contains("ember_dual_mode_mirror_in_flight 0\n"));
        assert!(
            prom.contains("ember_dual_mode_transitions_total{direction=\"narrow_to_wide\"} 1\n")
        );
        assert!(
            prom.contains("ember_dual_mode_transitions_total{direction=\"wide_to_narrow\"} 0\n")
        );
        assert!(prom.contains("ember_dual_mode_widen_by_reason_total{reason=\"lane_count\"} 1\n"));
        assert!(prom.contains("ember_dual_mode_steps_total{mode=\"narrow\",phase=\"prefill\"} 1\n"));
        assert!(prom.contains("ember_dual_mode_steps_total{mode=\"narrow\",phase=\"decode\"} 1\n"));
        assert!(prom.contains("ember_dual_mode_steps_total{mode=\"wide\",phase=\"hetero\"} 1\n"));
        assert!(prom.contains("ember_dual_mode_p2p_bytes_total 19456\n"));
        assert!(prom.contains("ember_dual_mode_checkpoint_hydrations_total 2\n"));
        assert!(prom.contains("ember_wide_peer_hydration_hits_total 1\n"));
        assert!(prom.contains("ember_wide_peer_hydration_hydrated_tokens_total 4096\n"));
        assert!(prom.contains("ember_wide_peer_hydration_recompute_avoided_tokens_total 3072\n"));
        assert!(prom.contains("ember_wide_peer_hydration_bytes_total 3072\n"));
        assert!(prom.contains("ember_wide_peer_hydration_evictions_deferred_total 0\n"));
        assert!(prom.contains("ember_wide_peer_hydration_rollbacks_total 1\n"));

        let (direct_str, dom_full) = render_metrics_json_parity_pair(
            &m,
            None,
            None,
            HygieneCounters::default(),
            Default::default(),
            None,
            None,
        );
        let direct_parsed: serde_json::Value =
            serde_json::from_str(&direct_str).expect("valid dual-mode direct JSON");
        assert_eq!(direct_parsed, dom_full);
        assert_eq!(direct_parsed["ember_dual_mode_narrow_active"], 0);
        assert_eq!(
            direct_parsed["ember_dual_mode_steps_total{mode=\"narrow\",phase=\"prefill\"}"],
            1
        );
        assert_eq!(direct_parsed["ember_wide_peer_hydration_hits_total"], 1);
        assert_eq!(
            direct_parsed["ember_wide_peer_hydration_recompute_avoided_tokens_total"],
            3_072
        );
        assert_eq!(
            direct_parsed["ember_wide_peer_hydration_rollbacks_total"],
            1
        );
    }

    #[test]
    fn device_perf_summary_emits_folded_prefill_and_decode_device_seconds() {
        let mut perf = DevicePerf::default();
        perf.record(1, Shape::Prefill, 45_000, 40_000, 2_000);
        perf.record(4, Shape::Prefill, 35_000, 30_000, 1_000);
        perf.record(8, Shape::Dense, 12_000, 10_000, 500);
        perf.record(8, Shape::spec(8, 6, 32), 20_000, 15_000, 1_000);
        let summary = perf.summary(None, 0);

        let m = Metrics::default();
        let prom = metrics_body_serving_with_summaries(
            &m,
            None,
            None,
            HygieneCounters::default(),
            Default::default(),
            None,
            Some(&summary),
        );
        assert!(prom.contains("ember_prefill_device_seconds_total 0.070000\n"));
        assert!(prom.contains("ember_decode_device_seconds_total 0.025000\n"));

        let (direct_str, dom) = render_metrics_json_parity_pair(
            &m,
            None,
            None,
            HygieneCounters::default(),
            Default::default(),
            None,
            Some(&summary),
        );
        let direct_parsed: serde_json::Value =
            serde_json::from_str(&direct_str).expect("valid perf direct JSON");
        assert_eq!(direct_parsed, dom);
        assert_eq!(direct_parsed["ember_prefill_device_seconds_total"], 0.07);
        assert_eq!(direct_parsed["ember_decode_device_seconds_total"], 0.025);
    }

    #[test]
    fn sa_tail_metrics_are_class_a_isolated_and_render_identically_in_prometheus_and_json() {
        let m = Metrics::default();
        // Class A isolation: unarmed boot emits zero `ember_sa_tail_*` series,
        // even if memory bytes are synced on a non-SA boot.
        m.phase.set_sa_tail_memory_bytes(12_345, 6_789);
        let prom_unarmed = metrics_body(&m);
        assert!(!prom_unarmed.contains("ember_sa_tail_"));
        assert!(metrics_json(&m, None)
            .get("ember_sa_tail_rounds_total")
            .is_none());
        assert!(metrics_json(&m, None)
            .get("ember_sa_tail_prefix_cache_bytes")
            .is_none());

        m.phase
            .record_sa_tail(crate::mtp_serve::sa_tail::SaCommitStats {
                rounds: 2,
                triggered_lanes: 5,
                draft_tokens: 34,
                accepted_tokens: 21,
                h2d_bytes: 4096,
            });
        let sig_before_mem = m.phase.live_scrape_sig();
        m.phase.set_sa_tail_memory_bytes(16_777_216, 524_288);
        assert_ne!(
            m.phase.live_scrape_sig(),
            sig_before_mem,
            "updating SA memory gauges must invalidate cached /metrics renders"
        );
        let prom = metrics_body(&m);
        assert!(prom.contains("ember_sa_tail_rounds_total 2\n"));
        assert!(prom.contains("ember_sa_tail_triggered_lanes_total 5\n"));
        assert!(prom.contains("ember_sa_tail_draft_tokens_total 34\n"));
        assert!(prom.contains("ember_sa_tail_accepted_tokens_total 21\n"));
        assert!(prom.contains("ember_sa_tail_h2d_bytes_total 4096\n"));
        assert!(prom.contains("ember_sa_tail_prefix_cache_bytes 16777216\n"));
        assert!(prom.contains("ember_sa_tail_slot_table_bytes 524288\n"));

        let (direct_str, dom_full) = render_metrics_json_parity_pair(
            &m,
            None,
            None,
            HygieneCounters::default(),
            Default::default(),
            None,
            None,
        );
        let direct_parsed: serde_json::Value =
            serde_json::from_str(&direct_str).expect("valid SA direct JSON");
        assert_eq!(direct_parsed, dom_full);
        assert_eq!(direct_parsed["ember_sa_tail_rounds_total"], 2);
        assert_eq!(direct_parsed["ember_sa_tail_triggered_lanes_total"], 5);
        assert_eq!(direct_parsed["ember_sa_tail_draft_tokens_total"], 34);
        assert_eq!(direct_parsed["ember_sa_tail_accepted_tokens_total"], 21);
        assert_eq!(direct_parsed["ember_sa_tail_h2d_bytes_total"], 4096);
        assert_eq!(
            direct_parsed["ember_sa_tail_prefix_cache_bytes"],
            16_777_216
        );
        assert_eq!(direct_parsed["ember_sa_tail_slot_table_bytes"], 524_288);

        let snap =
            MetricsSnapshotInput::capture(&m, None, None, HygieneCounters::default(), None, None);
        let lazy_parsed: serde_json::Value =
            serde_json::from_str(&snap.render_json_string_with_pending(0))
                .expect("valid SA lazy JSON");
        assert_eq!(lazy_parsed, dom_full);
    }

    #[test]
    fn wide_rebalance_and_hydration_reason_metrics_are_class_a_isolated_and_render_identically() {
        // 1. Class A isolation: default single-rank boot emits zero Row 5 series.
        let single = Metrics::default();
        let single_prom = metrics_body(&single);
        assert!(!single_prom.contains("ember_wide_rebalance_"));
        assert!(!single_prom.contains("ember_wide_peer_hydration_"));
        let single_json = metrics_json(&single, None);
        assert!(single_json
            .get("ember_wide_rebalance_checks_total")
            .is_none());
        assert!(single_json
            .get("ember_wide_peer_hydration_attempts_total")
            .is_none());

        // 2. Pure Wide DP-EP (`wide_rebalance` attached, `dual_mode == None`) emits
        //    every `ember_wide_rebalance_*` series without any `ember_dual_mode_*`.
        let rb_world = Arc::new(WideRebalanceWorld::new(
            4,
            std::time::Duration::from_secs(1),
        ));
        rb_world.record_commit(
            0,
            1,
            24,
            crate::dual_mode::rebalance::WideRebalanceReason::BucketDrop {
                bucket_before: 16,
                bucket_after: 8,
            },
            3,
        );
        rb_world.record_commit(
            0,
            1,
            32,
            crate::dual_mode::rebalance::WideRebalanceReason::BucketDropProgress {
                bucket_before: 128,
                target_bucket: 64,
            },
            5,
        );
        let wide_only = Metrics {
            wide_rebalance: Some(WideRebalanceMetricsHandle::new(Arc::clone(&rb_world))),
            ..Metrics::default()
        };
        let wide_prom = metrics_body(&wide_only);
        assert!(!wide_prom.contains("ember_dual_mode_"));
        assert!(!wide_prom.contains("ember_wide_peer_hydration_"));
        assert!(wide_prom.contains("ember_wide_rebalance_migrations_total 8\n"));
        assert!(wide_prom.contains(
            "ember_wide_rebalance_migrations_by_reason_total{reason=\"bucket_drop\"} 3\n"
        ));
        assert!(wide_prom.contains(
            "ember_wide_rebalance_migrations_by_reason_total{reason=\"bucket_drop_progress\"} 5\n"
        ));
        assert!(wide_prom.contains(
            "ember_wide_rebalance_migrations_by_reason_total{reason=\"prefill_evacuation\"} 0\n"
        ));
        assert!(wide_prom.contains(
            "ember_wide_rebalance_migrations_by_reason_total{reason=\"kv_pressure\"} 0\n"
        ));

        // 3. Full Dual-Mode + Wide Rebalance: Prometheus, zero-DOM JSON, DOM JSON,
        //    and lazy `MetricsSnapshotInput` all agree identically across all new
        //    `ember_wide_peer_hydration_*` and `ember_wide_rebalance_*` series.
        let dm_world = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
            4, 16,
        )));
        dm_world.record_wide_peer_hydration_decline(WidePeerHydrationDeclineReason::NoCandidate);
        dm_world.record_wide_peer_hydration_decline(
            WidePeerHydrationDeclineReason::InsufficientHeadroom,
        );
        dm_world
            .record_wide_peer_hydration_decline(WidePeerHydrationDeclineReason::SnapshotRingFull);

        let full = Metrics {
            dual_mode: Some(DualModeMetricsHandle::new(Arc::clone(&dm_world))),
            wide_rebalance: Some(WideRebalanceMetricsHandle::new(Arc::clone(&rb_world))),
            ..Metrics::default()
        };
        let prom = metrics_body(&full);
        assert!(prom.contains("ember_wide_peer_hydration_attempts_total 0\n"));
        assert!(prom.contains("ember_wide_peer_hydration_declines_total 3\n"));
        assert!(prom.contains(
            "ember_wide_peer_hydration_declines_by_reason_total{reason=\"no_candidate\"} 1\n"
        ));
        assert!(prom.contains(
            "ember_wide_peer_hydration_declines_by_reason_total{reason=\"insufficient_headroom\"} 1\n"
        ));
        assert!(prom.contains(
            "ember_wide_peer_hydration_declines_by_reason_total{reason=\"snapshot_ring_full\"} 1\n"
        ));
        assert!(prom.contains(
            "ember_wide_peer_hydration_declines_by_reason_total{reason=\"not_profitable_vs_prefill\"} 0\n"
        ));

        let (direct_str, dom_full) = render_metrics_json_parity_pair(
            &full,
            None,
            None,
            HygieneCounters::default(),
            Default::default(),
            None,
            None,
        );
        let direct_parsed: serde_json::Value =
            serde_json::from_str(&direct_str).expect("valid Row 5 direct JSON");
        assert_eq!(direct_parsed, dom_full);
        assert_eq!(direct_parsed["ember_wide_peer_hydration_declines_total"], 3);
        assert_eq!(
            direct_parsed
                ["ember_wide_peer_hydration_declines_by_reason_total{reason=\"no_candidate\"}"],
            1
        );
        assert_eq!(direct_parsed["ember_wide_rebalance_migrations_total"], 8);
        assert_eq!(
            direct_parsed
                ["ember_wide_rebalance_migrations_by_reason_total{reason=\"bucket_drop\"}"],
            3
        );
        assert_eq!(
            direct_parsed["ember_wide_rebalance_migrations_by_reason_total{reason=\"bucket_drop_progress\"}"],
            5
        );

        let snap = MetricsSnapshotInput::capture(
            &full,
            None,
            None,
            HygieneCounters::default(),
            None,
            None,
        );
        let lazy_parsed: serde_json::Value =
            serde_json::from_str(&snap.render_json_string_with_pending(0))
                .expect("valid Row 5 lazy JSON");
        assert_eq!(lazy_parsed, dom_full);
    }

    #[test]
    fn arm_sa_tail_emits_zero_series_and_invalidates_scrape_sig_while_preserving_class_a_isolation()
    {
        let unarmed = Metrics::default();
        assert!(!metrics_body(&unarmed).contains("ember_sa_tail_"));
        assert!(metrics_json(&unarmed, None)
            .get("ember_sa_tail_rounds_total")
            .is_none());

        let armed = Metrics::default();
        let sig_before = armed.phase.live_scrape_sig();
        armed.phase.arm_sa_tail();
        assert_ne!(
            armed.phase.live_scrape_sig(),
            sig_before,
            "arming SA tail metrics must invalidate cached /metrics renders"
        );
        let prom = metrics_body(&armed);
        for metric in [
            "ember_sa_tail_rounds_total 0\n",
            "ember_sa_tail_triggered_lanes_total 0\n",
            "ember_sa_tail_draft_tokens_total 0\n",
            "ember_sa_tail_accepted_tokens_total 0\n",
            "ember_sa_tail_h2d_bytes_total 0\n",
            "ember_sa_tail_prefix_cache_bytes 0\n",
            "ember_sa_tail_slot_table_bytes 0\n",
        ] {
            assert!(prom.contains(metric), "missing zero SA series: {metric}");
        }
        let json = metrics_json(&armed, None);
        assert_eq!(json["ember_sa_tail_rounds_total"], 0);
        assert_eq!(json["ember_sa_tail_triggered_lanes_total"], 0);
        assert_eq!(json["ember_sa_tail_draft_tokens_total"], 0);
        assert_eq!(json["ember_sa_tail_accepted_tokens_total"], 0);
        assert_eq!(json["ember_sa_tail_h2d_bytes_total"], 0);
        assert_eq!(json["ember_sa_tail_prefix_cache_bytes"], 0);
        assert_eq!(json["ember_sa_tail_slot_table_bytes"], 0);

        assert!(!sa_tail_boot_supported(false, 10, 10, 10));
        assert!(!sa_tail_boot_supported(true, 0, 0, 0));
        assert!(sa_tail_boot_supported(true, 10, 0, 0));
        assert!(sa_tail_boot_supported(true, 0, 10, 0));
        assert!(sa_tail_boot_supported(true, 0, 0, 10));
    }

    #[test]
    fn shadow_metrics_are_class_a_isolated_and_render_identically_in_prometheus_and_json() {
        let unarmed = Metrics::default();
        assert!(!metrics_body(&unarmed).contains("ember_shadow_"));
        assert!(metrics_json(&unarmed, None)
            .get("ember_shadow_mode")
            .is_none());

        let m = Metrics::default();
        let sig0 = m.phase.live_scrape_sig();
        m.phase.arm_shadow_metrics(
            crate::dual_mode::shadow_eplb::EpShadowMode::Probe,
            2,
            1_504_113_920,
            320,
            320,
        );
        assert_ne!(m.phase.live_scrape_sig(), sig0);
        m.phase.record_shadow_probe_graph_patched(40);
        let sig1 = m.phase.live_scrape_sig();
        let curve = crate::dual_mode::shadow_oracle::ShadowOracleCurve {
            uniform_bps: [1800, 3120, 4800, 6700, 8400],
            elastic_bps: [2400, 3950, 5600, 7350],
        };
        m.phase.record_shadow_probe_drain(
            &crate::dual_mode::shadow_probe::ShadowProbeDrain {
                route_launches: 40,
                total_routed_tokens: 600,
                native_local_tokens: 150,
                remote_routed_tokens: 450,
                shadow_hit_tokens: 90,
                baseline_remote_sends: 250,
                actual_remote_sends: 215,
                eliminated_remote_sends: 35,
                layer_hist_deltas: Vec::new(),
            },
            Some((3120, curve)),
        );
        m.phase.update_shadow_world_gauges(
            1_504_113_920,
            320,
            320,
            3120,
            curve,
            3,
            96,
            96 * 17_694_720,
        );
        assert_ne!(m.phase.live_scrape_sig(), sig1);
        let sig_before_timing = m.phase.live_scrape_sig();
        // Skip epochs (`0` us) do not advance latency or the cumulative timer.
        m.phase.record_shadow_refresh_timing(0);
        assert_eq!(m.phase.live_scrape_sig(), sig_before_timing);
        m.phase.record_shadow_refresh_timing(5_000);
        m.phase.record_shadow_refresh_timing(15_000);
        assert_ne!(m.phase.live_scrape_sig(), sig_before_timing);

        let prom = metrics_body(&m);
        for line in [
            "ember_shadow_mode 2\n",
            "ember_shadow_slots_per_rank 2\n",
            "ember_shadow_vram_bytes_per_rank 1504113920\n",
            "ember_shadow_populated_slots 320\n",
            "ember_shadow_total_slots 320\n",
            "ember_shadow_oracle_topk_remote_deflected_bps 3120\n",
            "ember_shadow_oracle_uniform_k1_bps 1800\n",
            "ember_shadow_oracle_uniform_k2_bps 3120\n",
            "ember_shadow_oracle_uniform_k4_bps 4800\n",
            "ember_shadow_oracle_uniform_k8_bps 6700\n",
            "ember_shadow_oracle_uniform_k16_bps 8400\n",
            "ember_shadow_oracle_elastic_k1_bps 2400\n",
            "ember_shadow_oracle_elastic_k2_bps 3950\n",
            "ember_shadow_oracle_elastic_k4_bps 5600\n",
            "ember_shadow_oracle_elastic_k8_bps 7350\n",
            "ember_shadow_remote_deflected_bps 2000\n",
            "ember_shadow_wire_sends_eliminated_bps 1400\n",
            "ember_shadow_refresh_epochs_total 3\n",
            "ember_shadow_swaps_applied_total 96\n",
            "ember_shadow_swap_p2p_bytes_total 1698693120\n",
            "ember_shadow_refresh_epoch_latency_seconds 0.015000\n",
            "ember_shadow_refresh_elapsed_seconds_total 0.020000\n",
            "ember_shadow_swap_p2p_mib_per_second 81000.000000\n",
            "ember_shadow_probe_graphs_patched 1\n",
            "ember_shadow_probe_nodes_patched 40\n",
            "ember_shadow_route_launches_total 40\n",
            "ember_shadow_routed_tokens_total 600\n",
            "ember_shadow_native_local_tokens_total 150\n",
            "ember_shadow_remote_routed_tokens_total 450\n",
            "ember_shadow_hit_tokens_total 90\n",
            "ember_shadow_baseline_remote_sends_total 250\n",
            "ember_shadow_actual_remote_sends_total 215\n",
            "ember_shadow_eliminated_remote_sends_total 35\n",
        ] {
            assert!(prom.contains(line), "missing prometheus line: {line}");
        }

        let (direct_str, dom_full) = render_metrics_json_parity_pair(
            &m,
            None,
            None,
            HygieneCounters::default(),
            Default::default(),
            None,
            None,
        );
        let direct_parsed: serde_json::Value =
            serde_json::from_str(&direct_str).expect("valid shadow direct JSON");
        assert_eq!(direct_parsed, dom_full);
        assert_eq!(direct_parsed["ember_shadow_mode"], 2);
        assert_eq!(
            direct_parsed["ember_shadow_eliminated_remote_sends_total"],
            35
        );
        assert_eq!(
            direct_parsed["ember_shadow_oracle_topk_remote_deflected_bps"],
            3120
        );
        assert_eq!(direct_parsed["ember_shadow_oracle_uniform_k1_bps"], 1800);
        assert_eq!(direct_parsed["ember_shadow_oracle_uniform_k16_bps"], 8400);
        assert_eq!(direct_parsed["ember_shadow_oracle_elastic_k2_bps"], 3950);
        assert_eq!(direct_parsed["ember_shadow_oracle_elastic_k8_bps"], 7350);
        assert_eq!(direct_parsed["ember_shadow_refresh_epochs_total"], 3);
        assert_eq!(direct_parsed["ember_shadow_swaps_applied_total"], 96);
        assert_eq!(
            direct_parsed["ember_shadow_swap_p2p_bytes_total"],
            1_698_693_120
        );
        assert_eq!(direct_parsed["ember_shadow_remote_deflected_bps"], 2000);
        assert_eq!(
            direct_parsed["ember_shadow_wire_sends_eliminated_bps"],
            1400
        );
        assert_eq!(
            direct_parsed["ember_shadow_refresh_epoch_latency_seconds"],
            0.015
        );
        assert_eq!(
            direct_parsed["ember_shadow_refresh_elapsed_seconds_total"],
            0.02
        );
        assert_eq!(
            direct_parsed["ember_shadow_swap_p2p_mib_per_second"],
            81_000.0
        );
    }

    #[test]
    fn shadow_world_routing_bps_overlay_uses_world_summary_and_keeps_local_latency() {
        let m = Metrics::default();
        m.phase.arm_shadow_metrics(
            crate::dual_mode::shadow_eplb::EpShadowMode::Auto,
            2,
            1_504_113_920,
            320,
            320,
        );
        // Local fallback counters would read 20%/14%; the world overlay must win.
        m.phase.record_shadow_probe_drain(
            &crate::dual_mode::shadow_probe::ShadowProbeDrain {
                route_launches: 1,
                total_routed_tokens: 10,
                native_local_tokens: 5,
                remote_routed_tokens: 5,
                shadow_hit_tokens: 1,
                baseline_remote_sends: 50,
                actual_remote_sends: 43,
                eliminated_remote_sends: 7,
                layer_hist_deltas: Vec::new(),
            },
            None,
        );
        m.phase.record_shadow_refresh_timing(25_000);
        m.phase.update_shadow_world_gauges(
            1_504_113_920,
            320,
            320,
            3120,
            crate::dual_mode::shadow_oracle::ShadowOracleCurve::default(),
            14,
            385,
            6_875_677_270,
        );
        let dm = DualModeMetricsSnapshot {
            shadow_world: Some(DualModeShadowWorldGauges {
                mode: 1,
                slots_per_rank: 2,
                vram_bytes_per_rank: 1_504_113_920,
                populated_slots: 320,
                total_slots: 320,
                oracle_topk_remote_deflected_bps: 3120,
                oracle_uniform_bps: [0; 5],
                oracle_elastic_bps: [0; 4],
                refresh_epochs: 14,
                swaps_applied: 385,
                swap_p2p_bytes: 6_875_677_270,
                remote_deflected_bps: 460,
                wire_sends_eliminated_bps: 215,
            }),
            ..Default::default()
        };
        let phase = m.phase.snapshot();
        let resolved = resolve_shadow_metrics(phase, Some(dm)).expect("armed shadow snapshot");
        assert_eq!(resolved.remote_deflected_bps, 460);
        assert_eq!(resolved.wire_sends_eliminated_bps, 215);
        assert_eq!(resolved.refresh_epoch_latency_seconds(), 0.025);
        assert_eq!(resolved.refresh_elapsed_seconds_total(), 0.025);
        assert_eq!(resolved.refresh_epochs, 14);
        assert_eq!(resolved.swaps_applied, 385);

        let mut prom = String::new();
        render_prometheus(&mut prom, &m, phase, Some(dm), None);
        assert!(prom.contains("ember_shadow_remote_deflected_bps 460\n"));
        assert!(prom.contains("ember_shadow_wire_sends_eliminated_bps 215\n"));
        assert!(prom.contains("ember_shadow_refresh_epoch_latency_seconds 0.025000\n"));
        assert!(prom.contains("ember_shadow_refresh_elapsed_seconds_total 0.025000\n"));
        let expected_mibs = 6_875_677_270.0 / (1u64 << 20) as f64 / 0.025;
        let parsed = prom
            .lines()
            .find_map(|line| line.strip_prefix("ember_shadow_swap_p2p_mib_per_second "))
            .expect("swap MiB/s gauge")
            .parse::<f64>()
            .expect("valid float");
        assert!(
            (parsed - expected_mibs).abs() < 0.001,
            "{parsed} vs {expected_mibs}"
        );
    }

    #[test]
    fn live_scrape_sig_covers_every_rendered_sa_and_shadow_field() {
        let sa = Metrics::default();
        sa.phase.arm_sa_tail();
        let mut sig = sa.phase.live_scrape_sig();
        sa.phase
            .record_sa_tail(crate::mtp_serve::sa_tail::SaCommitStats {
                rounds: 0,
                triggered_lanes: 2,
                draft_tokens: 0,
                accepted_tokens: 0,
                h2d_bytes: 64,
            });
        let next = sa.phase.live_scrape_sig();
        assert_ne!(
            next, sig,
            "triggered lanes and H2D bytes alone must invalidate the cached scrape"
        );
        sig = next;
        sa.phase
            .record_sa_tail(crate::mtp_serve::sa_tail::SaCommitStats {
                rounds: 0,
                triggered_lanes: 0,
                draft_tokens: 0,
                accepted_tokens: 0,
                h2d_bytes: 128,
            });
        assert_ne!(
            sa.phase.live_scrape_sig(),
            sig,
            "an H2D-only delta must invalidate the cached scrape"
        );

        let m = Metrics::default();
        m.phase.arm_shadow_metrics(
            crate::dual_mode::shadow_eplb::EpShadowMode::Probe,
            2,
            100,
            10,
            20,
        );
        let mut sig = m.phase.live_scrape_sig();
        let base_uniform = [1000u32; 5];
        let base_elastic = [2000u32; 4];
        m.phase.update_shadow_world_gauges(
            100,
            10,
            20,
            1000,
            crate::dual_mode::shadow_oracle::ShadowOracleCurve {
                uniform_bps: [
                    1001,
                    base_uniform[1],
                    base_uniform[2],
                    base_uniform[3],
                    base_uniform[4],
                ],
                elastic_bps: base_elastic,
            },
            0,
            0,
            0,
        );
        let next = m.phase.live_scrape_sig();
        assert_ne!(next, sig, "uniform K=1 change must invalidate");
        sig = next;
        m.phase.update_shadow_world_gauges(
            100,
            10,
            20,
            1000,
            crate::dual_mode::shadow_oracle::ShadowOracleCurve {
                uniform_bps: [
                    1001,
                    base_uniform[1],
                    base_uniform[2],
                    base_uniform[3],
                    base_uniform[4],
                ],
                elastic_bps: [2001, base_elastic[1], base_elastic[2], base_elastic[3]],
            },
            0,
            0,
            0,
        );
        let next = m.phase.live_scrape_sig();
        assert_ne!(next, sig, "elastic K=1 change must invalidate");
        sig = next;
        m.phase.update_shadow_world_gauges(
            100,
            10,
            21,
            1000,
            crate::dual_mode::shadow_oracle::ShadowOracleCurve {
                uniform_bps: [
                    1001,
                    base_uniform[1],
                    base_uniform[2],
                    base_uniform[3],
                    base_uniform[4],
                ],
                elastic_bps: [2001, base_elastic[1], base_elastic[2], base_elastic[3]],
            },
            0,
            0,
            0,
        );
        let next = m.phase.live_scrape_sig();
        assert_ne!(next, sig, "total slot count change must invalidate");
        sig = next;
        m.phase.update_shadow_world_gauges(
            101,
            10,
            21,
            1000,
            crate::dual_mode::shadow_oracle::ShadowOracleCurve {
                uniform_bps: [
                    1001,
                    base_uniform[1],
                    base_uniform[2],
                    base_uniform[3],
                    base_uniform[4],
                ],
                elastic_bps: [2001, base_elastic[1], base_elastic[2], base_elastic[3]],
            },
            0,
            0,
            0,
        );
        let next = m.phase.live_scrape_sig();
        assert_ne!(next, sig, "per-rank VRAM change must invalidate");
        sig = next;
        m.phase.set_shadow_probe_patched(1, 5);
        let next = m.phase.live_scrape_sig();
        assert_ne!(next, sig, "setting patched probe counts must invalidate");
        sig = next;
        m.phase.set_shadow_probe_patched(2, 5);
        let next = m.phase.live_scrape_sig();
        assert_ne!(
            next, sig,
            "a patched-graph count change with fixed nodes must invalidate"
        );
        sig = next;
        m.phase.record_shadow_probe_drain(
            &crate::dual_mode::shadow_probe::ShadowProbeDrain {
                route_launches: 0,
                total_routed_tokens: 7,
                native_local_tokens: 3,
                remote_routed_tokens: 4,
                shadow_hit_tokens: 0,
                baseline_remote_sends: 9,
                actual_remote_sends: 2,
                eliminated_remote_sends: 0,
                layer_hist_deltas: Vec::new(),
            },
            None,
        );
        assert_ne!(
            m.phase.live_scrape_sig(),
            sig,
            "routed/native/remote/send counters without a launch delta must invalidate"
        );
    }
}
