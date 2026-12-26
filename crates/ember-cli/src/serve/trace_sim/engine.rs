//! Deterministic virtual-clock discrete-event engine for `ember trace-sim`.
//!
//! Orchestrates 4 [`SimRank`]s (each wrapping a live CPU [`Serving`]), Ember's
//! real [`DpRankAssigner`], real [`DualModeController`], real
//! [`decide_dp_ep_step`], and real [`DpEpSplitWorldController`] across the
//! exact `ladder.py` full-pool warm pass and timed 90 s measured window.

use std::collections::{BTreeMap, HashSet, VecDeque};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::Result;

use super::input::{expand_working_set_traces, PreparedTrace};
use super::metrics::{
    build_warm_summary, build_window_summary, FleetCountersSnapshot, PhaseRoundStats,
    RouterSummary, SimReport, TurnRecord,
};
use super::rank::{
    rank_action_prefill_budget, SimDeferredJoin, SimFidelityOpts, SimPolicyOpts, SimRank,
};
use super::timing::{
    allocate_hybrid_sa_rows, allocate_waterfill_rows, hybrid_causal_rung_matrix,
    hybrid_sa_host_overhead_us, sample_committed_tokens, sample_hybrid_committed_tokens,
    sample_lane_confidences, sample_narrow_tree_committed_tokens, HardwareProfile, SimRng,
    SPLIT_MIDPOINT_ELISION_US,
};
use super::usability::{
    materialize_cold_churn_trace, summarize_cold_churn, ColdChurnConfig, ColdChurnController,
    ColdChurnSummary, PhaseUsabilityRecorder, UsabilityConfig, UsabilityPassMeta,
    UsabilityTimeSeries,
};
use crate::dp_ep_router::{DpLaneBid, DpRankAssigner};
use crate::dual_mode::{
    DualModeController, DualModeObservation, DualModePolicy, ExecutionMode, ModeAction,
};
use crate::mtp_serve::dp_ep_split_depth::{
    DpEpSplitMidpointBid, DpEpSplitRankOutcome, DpEpSplitWorldController,
};
use crate::mtp_serve::split_depth::SplitLaneInput;
use crate::rank_group::{
    decide_dp_ep_step, DpEpGraphDurationTracker, DpEpRankAction, DpEpStepKind,
};
use crate::session_cache::BlockDigest;

/// Exact port of `tools/agent-replay/ladder.py::TracePool`.
struct SimTracePool {
    base_len: usize,
    cursor: usize,
    held_sessions: HashSet<String>,
    used_traces: HashSet<usize>,
    no_repeat: bool,
    allow_siblings: bool,
}

impl SimTracePool {
    fn new(base_len: usize, no_repeat: bool, allow_siblings: bool) -> Self {
        Self {
            base_len,
            cursor: 0,
            held_sessions: HashSet::new(),
            used_traces: HashSet::new(),
            no_repeat,
            allow_siblings,
        }
    }

    fn take(&mut self, traces: &[PreparedTrace]) -> Option<usize> {
        let n = self.base_len.min(traces.len());
        if n == 0 {
            return None;
        }
        for _ in 0..n {
            let idx = self.cursor % n;
            self.cursor += 1;
            let tr = &traces[idx];
            if !self.allow_siblings && self.held_sessions.contains(&tr.source_session) {
                continue;
            }
            if self.no_repeat && self.used_traces.contains(&idx) {
                continue;
            }
            self.held_sessions.insert(tr.source_session.clone());
            if self.no_repeat {
                self.used_traces.insert(idx);
            }
            return Some(idx);
        }
        None
    }

    fn give(&mut self, traces: &[PreparedTrace], trace_idx: usize) {
        if let Some(tr) = traces.get(trace_idx) {
            self.held_sessions.remove(&tr.source_session);
        }
    }
}

#[derive(Debug, Clone)]
enum ClientState {
    Thinking {
        send_us: u64,
        ready_us: u64,
        trace_idx: usize,
        turn_index: usize,
        is_opening_turn: bool,
        cold_churn: bool,
    },
    QueuedFront {
        arrived_us: u64,
        trace_idx: usize,
        turn_index: usize,
        is_opening_turn: bool,
        cold_churn: bool,
    },
    InFlight {
        #[allow(dead_code)]
        rank: usize,
        trace_idx: usize,
        turn_index: usize,
        cold_churn: bool,
    },
    Done,
}

#[derive(Debug, Clone)]
struct PhaseSpec {
    pass_kind: &'static str,
    concurrency: usize,
    duration_us: Option<u64>,
    no_repeat: bool,
    allow_siblings: bool,
    usability: UsabilityConfig,
    cold_churn: ColdChurnConfig,
}

/// Optional fidelity and returning-user / host-KV offload extensions kept
/// separate from [`SimRunConfig`] so legacy golden tests compile untouched.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SimExtraConfig {
    pub(crate) fidelity: SimFidelityOpts,
    /// Optional returning-user working-set session pool size (`--working-set-sessions N`).
    pub(crate) working_set_sessions: Option<usize>,
}

#[cfg(test)]
impl SimExtraConfig {
    pub(crate) const fn legacy_pinned() -> Self {
        Self {
            fidelity: SimFidelityOpts::legacy_pinned(),
            working_set_sessions: None,
        }
    }

    pub(crate) const fn main_default() -> Self {
        Self {
            fidelity: SimFidelityOpts::main_default(),
            working_set_sessions: None,
        }
    }
}

struct PhaseOutcome {
    wall_us: u64,
    records: Vec<TurnRecord>,
    window_output_tokens: u64,
    last_usage_us: u64,
    rounds: PhaseRoundStats,
    deadline_snapshot: FleetCountersSnapshot,
    usability: UsabilityTimeSeries,
    cold_churn: Option<ColdChurnSummary>,
}

/// Top-level simulation configuration.
#[derive(Debug, Clone)]
pub(crate) struct SimRunConfig {
    pub(crate) concurrency: usize,
    pub(crate) window_seconds: f64,
    pub(crate) run_warm: bool,
    pub(crate) output_scale: f64,
    pub(crate) seed: u64,
    pub(crate) policy: SimPolicyOpts,
    pub(crate) usability: UsabilityConfig,
    pub(crate) cold_churn: ColdChurnConfig,
}

/// Run the complete CPU replay using the legacy pre-`#2179` pinned configuration
/// (preserving backwards compatibility with existing callers and golden tests).
#[cfg(test)]
pub(crate) fn run_simulation(
    traces: &[PreparedTrace],
    profile: &HardwareProfile,
    cfg: &SimRunConfig,
) -> Result<SimReport> {
    run_simulation_with_extra(traces, profile, cfg, &SimExtraConfig::legacy_pinned())
}

/// Run the complete CPU replay (optional full-pool warm pass + timed measured
/// window) with explicit fidelity / offload / returning-user extensions.
pub(crate) fn run_simulation_with_extra(
    traces: &[PreparedTrace],
    profile: &HardwareProfile,
    cfg: &SimRunConfig,
    extra: &SimExtraConfig,
) -> Result<SimReport> {
    cfg.usability.validate()?;
    cfg.cold_churn.validate()?;
    super::validate_working_set_sessions(extra.working_set_sessions, cfg.concurrency)?;
    extra
        .fidelity
        .validate_for_policy(cfg.policy.ep_hetero_recv_tokens)?;
    if extra.fidelity.sa_extension_depth > 0 {
        if cfg.policy.split_drafts == 0 {
            anyhow::bail!("--sa-extension-depth requires --split-speculative-drafts > 0");
        }
        if cfg.policy.split_drafts + extra.fidelity.sa_extension_depth > 15 {
            anyhow::bail!(
                "--split-speculative-drafts ({}) + --sa-extension-depth ({}) exceeds maximum verify drafts 15 (width 16)",
                cfg.policy.split_drafts,
                extra.fidelity.sa_extension_depth
            );
        }
    }
    if !extra.fidelity.host_kv_gib.is_finite() || extra.fidelity.host_kv_gib < 0.0 {
        anyhow::bail!(
            "--host-kv-gib must be finite and >= 0 (got {})",
            extra.fidelity.host_kv_gib
        );
    }
    let effective_traces: Vec<PreparedTrace> = match extra.working_set_sessions {
        Some(n) => expand_working_set_traces(traces, n),
        None => traces.to_vec(),
    };
    let wall_started = Instant::now();
    let world = profile.world_size;

    let mut ranks: Vec<SimRank> = (0..world)
        .map(|r| SimRank::new(r, profile, &cfg.policy, &extra.fidelity))
        .collect::<Result<Vec<_>>>()?;

    let graph_durations = Arc::new(Mutex::new(DpEpGraphDurationTracker::default()));
    if extra.fidelity.hetero_split || extra.fidelity.dp_ep_coexec_prefill {
        if let Ok(mut tracker) = graph_durations.lock() {
            for &cap in &[128usize, 256, 512, 1024, 2048, 4096] {
                let (d_term, _) = profile.prefill_step_us_for_kind(1, cap, 16_384, false);
                tracker.record(&format!("terminal_prefill{cap}"), d_term, true);
                if cap >= 512 {
                    tracker.record(&format!("coexec_prefill{cap}"), d_term, true);
                }
                let (d_enc, _) = profile.prefill_step_us_for_kind(1, cap, 16_384, true);
                tracker.record(&format!("prefill{cap}"), d_enc, true);
            }
            for b in profile.wide_batch_buckets(cfg.policy.max_batch) {
                let (d_w1, _) = profile.wide_width_one_floor_us(b);
                tracker.record(&format!("speculative{b}x1"), d_w1, true);
            }
            for bg in &ranks[0].packed_batch_graphs {
                let (d_p, _) = profile.prefill_step_us_for_kind(
                    bg.batch as usize,
                    bg.tokens as usize,
                    16_384,
                    false,
                );
                tracker.record(&bg.name, d_p, true);
            }
            let drafts = cfg.policy.split_drafts;
            let verify_drafts = extra.fidelity.effective_verify_drafts(drafts);
            let width = verify_drafts + 1;
            if drafts > 0 {
                for b in profile.wide_batch_buckets(cfg.policy.max_batch) {
                    for p in profile.wide_verify_packeds_for(
                        b,
                        cfg.policy.spec_token_capacity,
                        verify_drafts,
                    ) {
                        let (dev_us, _) = profile.wide_split_step_us_for(
                            b,
                            p,
                            drafts,
                            cfg.policy.draft_head_mxfp8,
                        );
                        tracker.record(
                            &format!("packed-verify{b}x{width}-drafts{drafts}-tokens{p}"),
                            dev_us,
                            true,
                        );
                    }
                }
            }
        }
    }

    // Initialize Ember's real `DpRankAssigner` using `RankWorld::init_dp_ep_router`
    // formulas (with `#2139` ablation support).
    let max_lanes_per_rank = cfg.policy.max_batch;
    let (max_skew, affinity_slack) = if cfg.policy.affinity_slack {
        crate::rank_group::RankWorld::dp_ep_router_tuning(max_lanes_per_rank)
    } else {
        // Pre-#2139 router defaults (`a4201d93`).
        ((max_lanes_per_rank / 8).clamp(2, 16), 0)
    };
    let directory_cap =
        crate::rank_group::RankWorld::dp_ep_router_directory_capacity(world, max_lanes_per_rank);
    let mut router = DpRankAssigner::new(
        world,
        max_lanes_per_rank,
        ranks[0].live_kv_capacity_pages(),
        max_skew,
        directory_cap,
    );
    router.set_affinity_slack(affinity_slack);
    router.set_wide_batch_buckets(profile.wide_batch_buckets(max_lanes_per_rank));
    router.set_cp2_pair_spread(extra.fidelity.dp_ep_cp_prefill);
    let mut kv_headroom_buckets = vec![u64::MAX; world];
    for (r, sim_rank) in ranks.iter().enumerate() {
        let reclaimable = sim_rank.reclaimable_kv_pages();
        let live_cap = sim_rank.live_kv_capacity_pages();
        router.update_free_pages(r, reclaimable);
        if extra.fidelity.kv_headroom_gating {
            router.set_kv_capacity(r, live_cap);
            publish_router_kv_headroom(
                &mut router,
                &mut kv_headroom_buckets,
                r,
                reclaimable,
                live_cap,
            );
        }
    }

    let dm_policy =
        DualModePolicy::for_narrow_lanes(world, if cfg.policy.dual_mode { 32 } else { 0 });
    let mut dual_mode = DualModeController::new(dm_policy);
    let mut split_ctrl = DpEpSplitWorldController::new(world);
    let mut rng = SimRng::new(cfg.seed);
    let mut now_us: u64 = 1_000;
    let mut world_step: u64 = 0;

    // 1. Optional full-pool warm pass (matches builder's warmrec `ladder.py`).
    let warm_summary = if cfg.run_warm {
        let warm_out = run_phase(
            &effective_traces,
            &mut ranks,
            &mut router,
            &mut kv_headroom_buckets,
            &mut dual_mode,
            &mut split_ctrl,
            &graph_durations,
            profile,
            &cfg.policy,
            &extra.fidelity,
            &mut rng,
            &mut now_us,
            &mut world_step,
            PhaseSpec {
                pass_kind: "warm",
                concurrency: cfg.concurrency,
                duration_us: None,
                no_repeat: true,
                allow_siblings: true,
                usability: cfg.usability,
                cold_churn: ColdChurnConfig::default(),
            },
        );
        let before_snap = aggregate_fleet_counters(&ranks);
        Some(build_warm_summary(
            (warm_out.wall_us as f64) / 1e6,
            &warm_out.records,
            &warm_out.rounds,
            &before_snap,
            warm_out.usability,
        ))
    } else {
        None
    };

    let before_snap = aggregate_fleet_counters(&ranks);

    // 2. Measured timed window (90 s default) + in-flight drain.
    let window_us = (cfg.window_seconds * 1e6).round() as u64;
    let win_out = run_phase(
        &effective_traces,
        &mut ranks,
        &mut router,
        &mut kv_headroom_buckets,
        &mut dual_mode,
        &mut split_ctrl,
        &graph_durations,
        profile,
        &cfg.policy,
        &extra.fidelity,
        &mut rng,
        &mut now_us,
        &mut world_step,
        PhaseSpec {
            pass_kind: "measured",
            concurrency: cfg.concurrency,
            duration_us: Some(window_us),
            no_repeat: false,
            allow_siblings: false,
            usability: cfg.usability,
            cold_churn: cfg.cold_churn.clone(),
        },
    );

    let window_summary = build_window_summary(
        cfg.window_seconds,
        &win_out.records,
        win_out.window_output_tokens,
        (win_out.last_usage_us as f64) / 1e6,
        &win_out.rounds,
        &before_snap,
        &win_out.deadline_snapshot,
        win_out.usability,
        win_out.cold_churn,
    );

    let rs = router.stats();
    let router_summary = RouterSummary {
        total_assignments: rs.total_assignments,
        affinity_hits: rs.affinity_hits,
        secondary_affinity_hits: rs.secondary_affinity_hits,
        home_rebalances: rs.home_rebalances,
        skew_overrides: rs.skew_overrides,
        load_balanced: rs.load_balanced,
        refusals: rs.refusals,
    };

    let mut policy_flags = BTreeMap::new();
    policy_flags.insert("pioneer_gating".to_string(), cfg.policy.pioneer_gating);
    policy_flags.insert("reply_backoff".to_string(), cfg.policy.reply_backoff);
    policy_flags.insert("overflow_reserve".to_string(), cfg.policy.overflow_reserve);
    policy_flags.insert("affinity_slack".to_string(), cfg.policy.affinity_slack);
    policy_flags.insert("steady_wide_fast".to_string(), cfg.policy.steady_wide_fast);
    policy_flags.insert("dual_mode".to_string(), cfg.policy.dual_mode);
    policy_flags.insert("split_spec".to_string(), cfg.policy.split_spec);
    policy_flags.insert("own_replies".to_string(), cfg.policy.own_replies);
    policy_flags.insert("hetero_split".to_string(), extra.fidelity.hetero_split);
    policy_flags.insert("prefill_srpt".to_string(), extra.fidelity.prefill_srpt);
    policy_flags.insert("split_chain".to_string(), extra.fidelity.split_chain);
    policy_flags.insert(
        "encoder_prefill4096".to_string(),
        extra.fidelity.encoder_prefill4096,
    );
    policy_flags.insert(
        "vram_reclaim_2184".to_string(),
        extra.fidelity.vram_reclaim_2184,
    );
    policy_flags.insert(
        "kv_headroom_gating".to_string(),
        extra.fidelity.kv_headroom_gating,
    );
    policy_flags.insert(
        "wide_packed_prefill".to_string(),
        extra.fidelity.wide_packed_prefill,
    );
    policy_flags.insert(
        "aliased_snapshots".to_string(),
        extra.fidelity.aliased_snapshots,
    );
    policy_flags.insert(
        "host_kv_offload".to_string(),
        extra.fidelity.host_kv_gib > 0.0,
    );

    Ok(SimReport {
        schema: "ember-trace-sim/1",
        profile: profile.name.to_string(),
        concurrency: cfg.concurrency,
        window_seconds: cfg.window_seconds,
        output_scale: cfg.output_scale,
        sim_wall_ms: wall_started.elapsed().as_secs_f64() * 1_000.0,
        policy_flags,
        warm: warm_summary,
        window: window_summary,
        router: router_summary,
    })
}

fn aggregate_fleet_counters(ranks: &[SimRank]) -> FleetCountersSnapshot {
    let mut agg = FleetCountersSnapshot::default();
    for r in ranks {
        let s = r.snapshot_counters();
        agg.kv_capacity_pages += s.kv_capacity_pages;
        agg.kv_used_pages += s.kv_used_pages;
        agg.kv_free_pages += s.kv_free_pages;
        agg.kv_exhaustions += s.kv_exhaustions;
        agg.prefix_live_entries += s.prefix_live_entries;
        agg.prefix_pages_live += s.prefix_pages_live;
        agg.snapshot_backing_pages += s.snapshot_backing_pages;
        agg.dedicated_snapshot_rows_in_use += s.dedicated_snapshot_rows_in_use;
        agg.dedicated_snapshot_rows_capacity += s.dedicated_snapshot_rows_capacity;
        agg.peer_mirrored_pages += s.peer_mirrored_pages;
        agg.peer_block_cache_reclaimable_pages += s.peer_block_cache_reclaimable_pages;
        agg.prefix_evictions += s.prefix_evictions;
        agg.reply_rows_stored += s.reply_rows_stored;
        agg.reply_rows_skipped_unused_backoff += s.reply_rows_skipped_unused_backoff;
        agg.reply_rows_skipped_no_render += s.reply_rows_skipped_no_render;
        agg.reply_evictions_superseded += s.reply_evictions_superseded;
        agg.reply_evictions_budget += s.reply_evictions_budget;
        agg.reply_snapshot_us += s.reply_snapshot_us;
        agg.overflow_device_capacity += s.overflow_device_capacity;
        agg.overflow_host_capacity += s.overflow_host_capacity;
        agg.overflow_rows_in_use += s.overflow_rows_in_use;
        agg.overflow_host_rows_in_use += s.overflow_host_rows_in_use;
        agg.overflow_demotions += s.overflow_demotions;
        agg.overflow_host_demotions += s.overflow_host_demotions;
        agg.overflow_restores_exact += s.overflow_restores_exact;
        agg.overflow_restores_reply += s.overflow_restores_reply;
        agg.overflow_host_restores += s.overflow_host_restores;
        agg.overflow_evicted_exact += s.overflow_evicted_exact;
        agg.host_kv_pages_live += s.host_kv_pages_live;
        agg.host_kv_bytes_live += s.host_kv_bytes_live;
        agg.host_kv_entries_live += s.host_kv_entries_live;
        agg.host_kv_parks += s.host_kv_parks;
        agg.host_kv_bytes_in_total += s.host_kv_bytes_in_total;
        agg.host_kv_restores += s.host_kv_restores;
        agg.host_kv_pages_restored += s.host_kv_pages_restored;
        agg.host_kv_bytes_out_total += s.host_kv_bytes_out_total;
        agg.host_kv_evictions += s.host_kv_evictions;
    }
    agg
}

#[inline]
fn push_itl_delta(counts: &mut Vec<(u32, u32)>, delta_us: u64) {
    let d = delta_us.min(u64::from(u32::MAX)) as u32;
    for entry in counts.iter_mut() {
        if entry.0 == d {
            entry.1 = entry.1.saturating_add(1);
            return;
        }
    }
    counts.push((d, 1));
}

/// Quantize and publish one rank's live GPU KV headroom into `DpRankAssigner`,
/// matching production `RankWorld::dp_ep_publish_kv_headroom` while preserving
/// exact `10%` (`is_kv_tight`) and `20%` (`is_kv_pressured`) threshold
/// boundaries even on small synthetic pools (`capacity < 2,560`).
pub(crate) fn publish_router_kv_headroom(
    router: &mut DpRankAssigner,
    buckets: &mut [u64],
    rank: usize,
    headroom_pages: usize,
    capacity_pages: usize,
) {
    if capacity_pages == 0 {
        return;
    }
    let Some(slot) = buckets.get_mut(rank) else {
        return;
    };
    let quantum = crate::dp_ep_router::KV_HEADROOM_QUANTUM_PAGES;
    let divisor = crate::dp_ep_router::KV_WATERMARK_FREE_DIVISOR;
    let pressure_pct = crate::dp_ep_router::KV_PRESSURE_FREE_PCT;
    let clamped = headroom_pages.min(capacity_pages);
    let tight = clamped.saturating_mul(divisor) < capacity_pages;
    let pressured = clamped.saturating_mul(100) < capacity_pages.saturating_mul(pressure_pct);
    let raw_quantized = (clamped / quantum) * quantum;
    let quantized = if tight {
        raw_quantized
    } else if pressured {
        raw_quantized.max(capacity_pages.div_ceil(divisor))
    } else {
        raw_quantized.max(capacity_pages.saturating_mul(pressure_pct).div_ceil(100))
    };
    let bucket = ((capacity_pages as u64 & 0xFFFF_FFFF) << 32)
        | (((quantized / quantum) as u64 & 0x3FFF_FFFF) << 2)
        | (u64::from(pressured) << 1)
        | u64::from(tight);
    if *slot == bucket {
        return;
    }
    *slot = bucket;
    router.update_kv_headroom(rank, quantized, capacity_pages);
}

#[allow(clippy::too_many_arguments)]
fn run_phase(
    base_traces: &[PreparedTrace],
    ranks: &mut [SimRank],
    router: &mut DpRankAssigner,
    kv_headroom_buckets: &mut [u64],
    dual_mode: &mut DualModeController,
    split_ctrl: &mut DpEpSplitWorldController,
    graph_durations: &Arc<Mutex<DpEpGraphDurationTracker>>,
    profile: &HardwareProfile,
    opts: &SimPolicyOpts,
    fidelity: &SimFidelityOpts,
    rng: &mut SimRng,
    now_us: &mut u64,
    world_step: &mut u64,
    spec: PhaseSpec,
) -> PhaseOutcome {
    let phase_start_us = *now_us;
    let deadline_us = spec.duration_us.map(|d| phase_start_us + d);
    let base_len = base_traces.len();
    let mut traces: Vec<PreparedTrace> = base_traces.to_vec();
    let mut pool = SimTracePool::new(base_len, spec.no_repeat, spec.allow_siblings);
    // Client HTTP + front JSON-render/tokenize round-trip latency (~20 ms steady state).
    const CLIENT_SUBMIT_RTT_US: u64 = 20_000;
    let is_timed_window = spec.duration_us.is_some();
    let mut churn_ctrl =
        ColdChurnController::new(&spec.cold_churn, spec.concurrency, is_timed_window);
    let mut client_session_idx = vec![0usize; spec.concurrency];
    let mut cold_template_cursor: usize = 0;

    let initial_snap = aggregate_fleet_counters(ranks);
    let mut usability_rec =
        PhaseUsabilityRecorder::new(phase_start_us, spec.duration_us, &initial_snap);
    let mut itl_scratch: Vec<(u32, u32)> = Vec::with_capacity(8);

    let mut clients: Vec<ClientState> = Vec::with_capacity(spec.concurrency);
    for cid in 0..spec.concurrency {
        if let Some(trace_idx) = pool.take(&traces) {
            if churn_ctrl.enabled() {
                let _ =
                    churn_ctrl.next_session_salt(&traces[trace_idx].source_session, 0, 0.0, false);
            }
            // In a timed measured window, `ladder.py` ramps its N client threads over ~0.45 ms/lane
            // (0..230 ms at C512, 0..115 ms at C256), and simultaneous N-way JSON parse/tokenize
            // on the front adds ~20..215 ms burst latency.
            let (send_us, ready_us) = if is_timed_window {
                let ramp = (cid as u64) * 450;
                let front_burst = CLIENT_SUBMIT_RTT_US + (cid as u64) * 380;
                (phase_start_us + ramp, phase_start_us + ramp + front_burst)
            } else {
                (phase_start_us, phase_start_us)
            };
            clients.push(ClientState::Thinking {
                send_us,
                ready_us,
                trace_idx,
                turn_index: 0,
                is_opening_turn: true,
                cold_churn: false,
            });
        } else {
            clients.push(ClientState::Done);
        }
    }

    let mut front_queue: VecDeque<usize> = VecDeque::new();
    let mut records: Vec<TurnRecord> = Vec::new();
    let mut rounds = PhaseRoundStats::default();
    let mut window_output_tokens: u64 = 0;
    let mut last_usage_us: u64 = 0;
    let mut deadline_snapshot: Option<FleetCountersSnapshot> = None;

    let mut generation: u64 = 1;
    let mut prefill_streak: usize = 0;
    let mut masked_prefill_streak: usize = 0;
    let mut coexec_prefill_streaks = vec![0usize; ranks.len()];
    let mut local_prefill_streaks = vec![0usize; ranks.len()];
    let cp_relay = crate::rank_group::cp_prefill::CpWorldRelay::new(
        ranks.len(),
        std::time::Duration::from_secs(1),
    );
    let mut cp_helper_owner: Vec<Option<usize>> = vec![None; ranks.len()];
    let mut prefill_epoch_step: u64 = 0;
    let mut prefill_waited = vec![0usize; ranks.len()];
    let mut prefill_bypassed = vec![0usize; ranks.len()];
    let mut prev_spec_shape: Option<(usize, usize)> = None;
    let mut prev_wide_fleet_lanes: usize = 0;
    let mut epoch_active = false;
    let world = ranks.len();

    loop {
        // Capture metrics snapshot as soon as virtual clock reaches/crosses window deadline.
        if let Some(dl) = deadline_us {
            if deadline_snapshot.is_none() && *now_us >= dl {
                deadline_snapshot = Some(aggregate_fleet_counters(ranks));
            }
        }

        // 1. Move any client whose think pause + submit RTT elapsed into the world front queue
        //    (unless window deadline has passed).
        for (cid, state) in clients.iter_mut().enumerate() {
            if let ClientState::Thinking {
                send_us,
                ready_us,
                trace_idx,
                turn_index,
                is_opening_turn,
                cold_churn,
            } = *state
            {
                if ready_us <= *now_us {
                    if deadline_us.is_some_and(|dl| send_us >= dl) {
                        if !cold_churn {
                            pool.give(&traces, trace_idx);
                        }
                        *state = ClientState::Done;
                    } else {
                        *state = ClientState::QueuedFront {
                            arrived_us: send_us,
                            trace_idx,
                            turn_index,
                            is_opening_turn,
                            cold_churn,
                        };
                        front_queue.push_back(cid);
                    }
                }
            }
        }

        // 2. Route queued front arrivals through Ember's real `DpRankAssigner`.
        if !front_queue.is_empty() {
            let narrow_active = opts.dual_mode && dual_mode.mode() == ExecutionMode::Narrow;
            let allow_slack = !narrow_active && epoch_active && opts.affinity_slack;
            let mut batch_cids = Vec::new();
            let mut bids = Vec::new();
            while let Some(cid) = front_queue.pop_front() {
                if let ClientState::QueuedFront {
                    trace_idx,
                    turn_index,
                    ..
                } = clients[cid]
                {
                    let tr = &traces[trace_idx];
                    let est_pages = tr.turns[turn_index]
                        .prompt_tokens
                        .div_ceil(profile.page_tokens)
                        .max(1);
                    batch_cids.push(cid);
                    bids.push(DpLaneBid {
                        prefix_hash: Some(tr.affinity_hash),
                        content_prefixes: crate::dp_ep_router::ContentPrefixes::EMPTY,
                        estimated_pages: est_pages,
                        interactive: false,
                        owner: None,
                    });
                }
            }
            if !bids.is_empty() {
                if narrow_active {
                    for bid in &mut bids {
                        bid.owner =
                            router.assign_narrow_balanced(bid.prefix_hash, bid.estimated_pages);
                    }
                } else {
                    router.assign_batch_with_slack(&mut bids, allow_slack);
                }
                for (cid, bid) in batch_cids.into_iter().zip(bids) {
                    if let Some(owner_rank) = bid.owner {
                        if let ClientState::QueuedFront {
                            arrived_us,
                            trace_idx,
                            turn_index,
                            is_opening_turn,
                            cold_churn,
                        } = clients[cid]
                        {
                            ranks[owner_rank].deferred_joins.push_back(SimDeferredJoin {
                                client_lane: cid,
                                trace_idx,
                                turn_index,
                                is_opening_turn,
                                cold_churn,
                                arrived_us,
                                head_key: None,
                            });
                            clients[cid] = ClientState::InFlight {
                                rank: owner_rank,
                                trace_idx,
                                turn_index,
                                cold_churn,
                            };
                        }
                    } else {
                        // Router at full capacity; re-queue in front order.
                        front_queue.push_back(cid);
                    }
                }
            }
        }

        // 3. Admit deferred joins on every rank (pioneer gating + real prefix cache + host-KV offload).
        let mut admit_host_copies: u64 = 0;
        let mut admit_host_kv_pages: usize = 0;
        for r in ranks.iter_mut() {
            let (admitted, h_res, h_dem, h_kv_pages) = r.admit_deferred(&traces, *now_us, opts);
            if admitted > 0 && cp_helper_owner[r.rank].take().is_some() {
                cp_relay.clear_all_for_rank(r.rank);
            }
            admit_host_copies += h_res + h_dem;
            admit_host_kv_pages += h_kv_pages;
            let reclaimable = r.reclaimable_kv_pages();
            router.update_free_pages(r.rank, reclaimable);
            if fidelity.kv_headroom_gating {
                publish_router_kv_headroom(
                    router,
                    kv_headroom_buckets,
                    r.rank,
                    reclaimable,
                    r.live_kv_capacity_pages(),
                );
            }
        }
        if admit_host_copies > 0 {
            // Host-overflow restores happen on the owning rank in parallel across ranks;
            // charge per-rank share.
            let per_rank = admit_host_copies.div_ceil(world as u64);
            *now_us += per_rank * profile.host_overflow_copy_us;
        }
        if admit_host_kv_pages > 0 {
            let per_rank_pages = admit_host_kv_pages.div_ceil(world);
            *now_us += profile.host_kv_restore_us(per_rank_pages);
        }

        let total_live: usize = ranks.iter().map(|r| r.lanes.len()).sum();
        let total_deferred: usize = ranks.iter().map(|r| r.deferred_joins.len()).sum();
        if total_live == 0 && total_deferred == 0 {
            epoch_active = false;
            prev_wide_fleet_lanes = 0;
            prev_spec_shape = None;
            coexec_prefill_streaks.fill(0);
            local_prefill_streaks.fill(0);
            for (rank_idx, owner_slot) in cp_helper_owner.iter_mut().enumerate() {
                if owner_slot.take().is_some() {
                    cp_relay.clear_all_for_rank(rank_idx);
                }
            }
            if opts.dual_mode {
                dual_mode.reset_to_narrow_on_idle();
            }
            // Fast-forward virtual clock to the next thinking client arrival, or finish!
            let next_ready = clients
                .iter()
                .filter_map(|c| match *c {
                    ClientState::Thinking { ready_us, .. } => Some(ready_us),
                    _ => None,
                })
                .min();
            match next_ready {
                Some(t) => {
                    if let Some(dl) = deadline_us {
                        if t >= dl {
                            let target = (*now_us).max(dl);
                            *now_us = target;
                            usability_rec
                                .maybe_poll_kv(*now_us, || aggregate_fleet_counters(ranks));
                            if deadline_snapshot.is_none() {
                                deadline_snapshot = Some(aggregate_fleet_counters(ranks));
                            }
                            break;
                        }
                    }
                    let target = (*now_us).max(t);
                    *now_us = target;
                    usability_rec.maybe_poll_kv(*now_us, || aggregate_fleet_counters(ranks));
                    continue;
                }
                None => break,
            }
        }
        epoch_active = true;

        // 4. Dual-mode observation (`Wide <-> Narrow` transitions, plus `#2141`/`#2145`
        //    steady-wide skip via the shared production predicate).
        let steady_wide_skip = opts.steady_wide_fast
            && super::super::dp_ep_wave::dual_mode_step::can_skip_steady_wide_dual_mode(
                dual_mode.mode(),
                dual_mode.mirror_in_flight(),
                dual_mode.policy().enter_max_lanes,
                prev_wide_fleet_lanes,
            );
        if opts.dual_mode && !steady_wide_skip {
            let fleet_lanes = total_live + total_deferred;
            let active_fleet_pages: usize = ranks
                .iter()
                .flat_map(|r| r.lanes.iter())
                .map(|l| l.pages.len())
                .sum();
            let pages_per_rank = ranks
                .iter()
                .map(SimRank::live_kv_capacity_pages)
                .min()
                .unwrap_or(65_181);
            let min_peer_free = ranks.iter().map(SimRank::free_kv_pages).min().unwrap_or(0);
            let action = dual_mode.observe(DualModeObservation {
                active_lanes: fleet_lanes,
                active_fleet_pages,
                pages_per_rank,
                min_peer_free_pages: min_peer_free,
                pending_mirror_pages: 0,
            });
            if matches!(action, ModeAction::BeginNarrowMirror { .. }) {
                // Complete mirror immediately into Narrow mode (and mirror active pages
                // to follower ranks' real `peer_block_cache`).
                let _ = dual_mode.observe(DualModeObservation {
                    active_lanes: fleet_lanes,
                    active_fleet_pages,
                    pages_per_rank,
                    min_peer_free_pages: min_peer_free,
                    pending_mirror_pages: 0,
                });
            }
        }

        // 5. Execute rank-local exact-hit `resume` launches (`cached == prompt`).
        let mut any_resumed = false;
        let mut rank0_resumed = false;
        for r in ranks.iter_mut() {
            let n = r.run_local_exact_resumes(&traces, *now_us);
            if n > 0 {
                any_resumed = true;
                if r.rank == 0 {
                    rank0_resumed = true;
                }
            }
        }
        if any_resumed {
            let (r_dev, r_wall) = profile.prefill_step_us(0, 0, 0);
            *now_us += r_wall;
            if deadline_us.is_none_or(|dl| *now_us <= dl) && rank0_resumed {
                rounds.prefill_launches += 1;
                rounds.prefill_device_us += r_dev;
                rounds.prefill_wall_us += r_wall;
                *rounds
                    .shape_counts
                    .entry("prefill".to_string())
                    .or_insert(0) += 1;
                *rounds
                    .shape_device_us
                    .entry("prefill".to_string())
                    .or_insert(0) += r_dev;
            }
        }

        // 6. Execute either Narrow TP4-EP4 or Wide DP4-EP4 lockstep step!
        let mut step_reply_stores: u64 = 0;
        let mut step_host_dems: u64 = 0;
        let mut step_cached_changed = false;
        let mut step_had_completion = false;

        if opts.dual_mode && dual_mode.mode() == ExecutionMode::Narrow {
            // Mirror any newly materialized whole pages of active lanes into the
            // 3 follower ranks' real `DualModePeerBlockCache` (reproducing the
            // ~20-25k mirrored pages observed at warm-pass tail / window open!).
            mirror_active_lanes_to_peers(ranks, &traces, profile.page_tokens);

            let (n_wall, n_dems) = execute_narrow_step(
                ranks,
                &traces,
                profile,
                opts,
                fidelity,
                rng,
                now_us,
                deadline_us,
                phase_start_us,
                &mut window_output_tokens,
                &mut last_usage_us,
                &mut rounds,
                &mut usability_rec,
                &mut itl_scratch,
            );
            step_host_dems += n_dems;
            prev_wide_fleet_lanes = 0;
            coexec_prefill_streaks.fill(0);
            local_prefill_streaks.fill(0);
            for (rank_idx, owner_slot) in cp_helper_owner.iter_mut().enumerate() {
                if owner_slot.take().is_some() {
                    cp_relay.clear_all_for_rank(rank_idx);
                }
            }
            if n_wall > 0 {
                *world_step += 1;
            }
        } else {
            // Wide DP4-EP4 lockstep step through Ember's real `decide_dp_ep_step`!
            *world_step += 1;
            let dur_handle =
                (fidelity.hetero_split || fidelity.dp_ep_coexec_prefill).then_some(graph_durations);
            let cp_relay_opt = fidelity.dp_ep_cp_prefill.then_some(&cp_relay);
            let reports: Vec<_> = ranks
                .iter()
                .enumerate()
                .map(|(idx, r)| {
                    let mut rep = r.build_step_report_with_cp_relay(
                        generation,
                        *world_step,
                        profile,
                        opts,
                        fidelity,
                        masked_prefill_streak,
                        prefill_streak,
                        prefill_waited[idx],
                        prefill_epoch_step,
                        prefill_bypassed[idx],
                        dur_handle,
                        cp_relay_opt,
                    );
                    rep.coexec_prefill_streak = coexec_prefill_streaks[idx];
                    rep.local_prefill_streak = local_prefill_streaks[idx];
                    rep
                })
                .collect();
            if fidelity.kv_headroom_gating {
                for (idx, rep) in reports.iter().enumerate() {
                    if rep.kv_capacity_pages > 0 {
                        publish_router_kv_headroom(
                            router,
                            kv_headroom_buckets,
                            idx,
                            rep.kv_free_pages,
                            rep.kv_capacity_pages,
                        );
                    }
                }
            }
            let decision = decide_dp_ep_step(&reports);
            for (idx, rep) in reports.iter().enumerate() {
                let has_local_decode = rep.decode_lanes > 0 || rep.spec_lanes > 0;
                coexec_prefill_streaks[idx] = decision.next_coexec_prefill_streak(
                    idx,
                    coexec_prefill_streaks[idx],
                    has_local_decode,
                );
                local_prefill_streaks[idx] = decision.next_local_prefill_streak(
                    idx,
                    local_prefill_streaks[idx],
                    has_local_decode,
                );
            }
            if decision.cp_prefill.is_none() {
                // Only clear helper mirrors on ranks that actually own live
                // lanes or participate actively in this non-CP step. Completely
                // idle zero-live helper ranks retain valid mirrors for paused
                // CP owners across interleaved decode/terminal steps on the
                // other pair, and drop them as soon as the owner advances
                // outside CP or retires via `invalidate_owner_lane`.
                for (rank_idx, owner_slot) in cp_helper_owner.iter_mut().enumerate() {
                    let rank_active = decision
                        .active_ranks
                        .get(rank_idx)
                        .copied()
                        .unwrap_or(false);
                    if (!ranks[rank_idx].lanes.is_empty() || rank_active)
                        && owner_slot.take().is_some()
                    {
                        cp_relay.clear_all_for_rank(rank_idx);
                    }
                }
            }

            let in_window_now = deadline_us.is_none_or(|dl| *now_us < dl);
            match decision.kind {
                DpEpStepKind::PackedPrefill | DpEpStepKind::Prefill => {
                    prefill_streak += 1;
                    masked_prefill_streak += 1;
                    prefill_epoch_step += 1;
                    prev_spec_shape = None;
                    let packed_cap = (decision.kind == DpEpStepKind::PackedPrefill)
                        .then(|| super::rank::parse_packed_prefill_tokens(&decision.graph));
                    let mut max_dev_us = 0u64;
                    let mut max_wall_us = 0u64;
                    let mut r0_toks = 0usize;
                    let mut r0_dev_us = 0u64;
                    let mut r0_wall_us = 0u64;
                    let mut step_prefill_toks = 0u64;
                    let mut step_first_toks = 0u64;
                    let mut any_enc_4096 = false;
                    let mut any_wide_packed = false;
                    let cp_plan = decision.cp_prefill.as_deref();
                    if let Some(cp) = cp_plan {
                        for (rank_idx, owner_slot) in cp_helper_owner.iter_mut().enumerate() {
                            let assigned_owner = cp.per_rank_owner.get(rank_idx).copied().flatten();
                            let new_helper_owner = assigned_owner.filter(|&o| o != rank_idx);
                            if *owner_slot != new_helper_owner {
                                if owner_slot.is_some() {
                                    cp_relay.clear_all_for_rank(rank_idx);
                                }
                                *owner_slot = new_helper_owner;
                            }
                        }
                    }
                    for r in ranks.iter_mut() {
                        if let Some(cp) = cp_plan {
                            if cp.per_rank_owner.get(r.rank).copied().flatten() != Some(r.rank) {
                                continue;
                            }
                        }
                        let had_pending = r
                            .lanes
                            .iter()
                            .any(|l| !l.decode_ready && l.remaining_prefill() > 0);
                        let pre_ready = r.lanes.iter().filter(|l| l.decode_ready).count();
                        let pre_cp_progress: Vec<(u64, i64, usize)> = if fidelity.dp_ep_cp_prefill {
                            r.lanes
                                .iter()
                                .map(|l| {
                                    (
                                        super::rank::sim_cp_lane_uid(l),
                                        l.resume.generation,
                                        l.prefill_done,
                                    )
                                })
                                .collect()
                        } else {
                            Vec::new()
                        };
                        let (
                            lanes_ran,
                            toks,
                            avg_ctx,
                            h_dems,
                            is_enc,
                            used_enc_4096,
                            used_wide_packed,
                        ) = r.execute_prefill_with_fidelity_and_cp_relay(
                            &traces,
                            Some(&decision.graph),
                            packed_cap,
                            *now_us,
                            opts,
                            fidelity,
                            cp_relay_opt,
                        );
                        if fidelity.dp_ep_cp_prefill && toks > 0 {
                            for (before, lane) in pre_cp_progress.iter().zip(r.lanes.iter()) {
                                let uid = super::rank::sim_cp_lane_uid(lane);
                                if uid == before.0
                                    && lane.resume.generation == before.1
                                    && lane.prefill_done > before.2
                                {
                                    if let Some(cp) = cp_plan {
                                        cp_relay.record_committed_group(
                                            r.rank,
                                            uid,
                                            lane.resume.generation,
                                            lane.prefill_done,
                                            cp.cp_group_size,
                                        );
                                    } else {
                                        cp_relay.invalidate_owner_lane(r.rank, uid);
                                    }
                                }
                            }
                        }
                        let post_ready = r.lanes.iter().filter(|l| l.decode_ready).count();
                        step_first_toks += post_ready.saturating_sub(pre_ready) as u64;
                        step_prefill_toks += toks as u64;
                        step_host_dems += h_dems;
                        any_enc_4096 |= used_enc_4096;
                        any_wide_packed |= used_wide_packed;
                        if toks > 0 {
                            prefill_waited[r.rank] = 0;
                            prefill_bypassed[r.rank] = 0;
                            step_cached_changed = true;
                            let (d, w) = if let Some(cp) = cp_plan {
                                let local_toks = toks.div_ceil(cp.cp_group_size).max(1);
                                let (base_d, base_w) =
                                    profile.prefill_step_us_for_kind(1, local_toks, avg_ctx, true);
                                let kv_gather_us =
                                    crate::rank_group::cp_prefill::cp_prefill_kv_gather_us(
                                        toks,
                                        cp.cp_group_size,
                                        crate::rank_group::cp_prefill::SUPER_PCIE_GEN4_PEER_GB_S,
                                        false,
                                    )
                                    .round() as u64;
                                (base_d + kv_gather_us, base_w + kv_gather_us)
                            } else {
                                profile.prefill_step_us_for_kind(lanes_ran, toks, avg_ctx, is_enc)
                            };
                            max_dev_us = max_dev_us.max(d);
                            max_wall_us = max_wall_us.max(w);
                            if r.rank == 0 || cp_plan.is_some() {
                                r0_toks = r0_toks.max(toks);
                                r0_dev_us = r0_dev_us.max(d);
                                r0_wall_us = r0_wall_us.max(w);
                            }
                        } else if had_pending {
                            prefill_bypassed[r.rank] = prefill_bypassed[r.rank].saturating_add(1);
                        }
                    }
                    if max_wall_us == 0 {
                        max_wall_us = profile.resume_only_dev_us + 100;
                    }
                    if fidelity.hetero_split && max_dev_us > 0 {
                        if let Ok(mut tracker) = graph_durations.lock() {
                            tracker.record(&decision.graph, max_dev_us, true);
                        }
                    }
                    *now_us += max_wall_us;
                    usability_rec.record_prefill_tokens(*now_us, step_prefill_toks);
                    usability_rec.record_gen_tokens(*now_us, step_first_toks);
                    credit_first_prefill_tokens(
                        ranks,
                        *now_us,
                        phase_start_us,
                        deadline_us,
                        &mut window_output_tokens,
                        &mut last_usage_us,
                    );
                    if in_window_now {
                        rounds.prefill_wall_us += r0_wall_us.max(max_wall_us);
                        if any_enc_4096 {
                            rounds.encoder_4096_launches += 1;
                        }
                        if any_wide_packed {
                            rounds.wide_packed_prefill_launches += 1;
                        }
                        if r0_toks > 0 {
                            rounds.prefill_launches += 1;
                            rounds.prefill_device_us += r0_dev_us;
                            let shape_key = match decision.cp_prefill.as_deref().map(|c| c.topology)
                            {
                                Some(
                                    crate::rank_group::cp_prefill::CpPrefillTopology::Cp4AllRanks,
                                ) => "cp4_prefill",
                                Some(
                                    crate::rank_group::cp_prefill::CpPrefillTopology::Dp2Cp2Pairs,
                                ) => "cp2_prefill",
                                None => "prefill",
                            };
                            *rounds
                                .shape_counts
                                .entry(shape_key.to_string())
                                .or_insert(0) += 1;
                            *rounds
                                .shape_device_us
                                .entry(shape_key.to_string())
                                .or_insert(0) += r0_dev_us;
                        }
                    }
                    prev_wide_fleet_lanes = 0;
                }
                DpEpStepKind::HeteroMain | DpEpStepKind::HeteroSplit => {
                    prefill_streak = 0;
                    masked_prefill_streak += 1;
                    prefill_epoch_step += 1;
                    prev_spec_shape = None;
                    let is_hetero_split = decision.kind == DpEpStepKind::HeteroSplit;
                    let mut max_phase1_prop_us = 0u64;
                    let mut max_dev_us = 0u64;
                    let mut max_wall_us = 0u64;
                    let mut r0_is_w1 = false;
                    let mut r0_w1_batch = 0usize;
                    let mut r0_split_label: Option<String> = None;
                    let mut r0_is_prefill = false;
                    let mut r0_pf_dev_us = 0u64;
                    let mut w1_participants = 0u64;
                    let mut split_participants = 0u64;
                    let mut step_prefill_toks = 0u64;
                    let mut step_first_toks = 0u64;
                    let mut step_decode_gen_toks = 0u64;
                    let mut any_enc_4096 = false;
                    let mut any_wide_packed = false;
                    let mut split_emitted_ranks: Vec<usize> = Vec::new();
                    let mut rank_split_emitted: Vec<u64> = vec![0; world];

                    let split_drafts = opts.split_drafts;
                    let split_width = fidelity.effective_verify_drafts(split_drafts) + 1;
                    for (rank_idx, action) in decision.per_rank_actions.iter().enumerate() {
                        let grow = if matches!(action, DpEpRankAction::SplitVerify { .. }) {
                            split_width
                        } else {
                            1
                        };
                        ranks[rank_idx].grow_decode_leases(grow);
                    }

                    let round_bias = if is_hetero_split {
                        (rng.next_f64() - 0.5) * 0.08
                    } else {
                        0.0
                    };
                    for (rank_idx, action) in decision.per_rank_actions.iter().enumerate() {
                        if let Some((pf_graph, budget)) = rank_action_prefill_budget(action) {
                            let pre_cp_progress: Vec<(u64, i64, usize)> =
                                if fidelity.dp_ep_cp_prefill {
                                    ranks[rank_idx]
                                        .lanes
                                        .iter()
                                        .map(|l| {
                                            (
                                                super::rank::sim_cp_lane_uid(l),
                                                l.resume.generation,
                                                l.prefill_done,
                                            )
                                        })
                                        .collect()
                                } else {
                                    Vec::new()
                                };
                            let pre_ready = ranks[rank_idx]
                                .lanes
                                .iter()
                                .filter(|l| l.decode_ready)
                                .count();
                            let (
                                lanes_ran,
                                toks,
                                avg_ctx,
                                h_dems,
                                is_enc,
                                used_enc_4096,
                                used_wide_packed,
                            ) = ranks[rank_idx].execute_prefill_with_fidelity(
                                &traces,
                                Some(pf_graph),
                                budget,
                                *now_us,
                                opts,
                                fidelity,
                            );
                            if fidelity.dp_ep_cp_prefill && toks > 0 {
                                for (before, lane) in
                                    pre_cp_progress.iter().zip(ranks[rank_idx].lanes.iter())
                                {
                                    let uid = super::rank::sim_cp_lane_uid(lane);
                                    if uid == before.0
                                        && lane.resume.generation == before.1
                                        && lane.prefill_done > before.2
                                    {
                                        cp_relay.invalidate_owner_lane(rank_idx, uid);
                                    }
                                }
                            }
                            let post_ready = ranks[rank_idx]
                                .lanes
                                .iter()
                                .filter(|l| l.decode_ready)
                                .count();
                            step_first_toks += post_ready.saturating_sub(pre_ready) as u64;
                            step_prefill_toks += toks as u64;
                            step_host_dems += h_dems;
                            any_enc_4096 |= used_enc_4096;
                            any_wide_packed |= used_wide_packed;
                            if toks > 0 {
                                prefill_waited[rank_idx] = 0;
                                prefill_bypassed[rank_idx] = 0;
                                step_cached_changed = true;
                                let (d, w) = profile
                                    .prefill_step_us_for_kind(lanes_ran, toks, avg_ctx, is_enc);
                                max_dev_us = max_dev_us.max(d);
                                max_wall_us = max_wall_us.max(w);
                                if fidelity.hetero_split {
                                    if let Ok(mut tracker) = graph_durations.lock() {
                                        if crate::prefill_policy::is_coexec_prefill(pf_graph) {
                                            tracker.record_coexec_context(
                                                pf_graph,
                                                avg_ctx.saturating_add(toks / 2),
                                                toks,
                                                d,
                                                None,
                                            );
                                        } else {
                                            tracker.record(pf_graph, d, false);
                                        }
                                    }
                                }
                                if rank_idx == 0 {
                                    r0_is_prefill = true;
                                    r0_pf_dev_us = d;
                                }
                            }
                        } else if matches!(action, DpEpRankAction::SpecWidthOne(_)) {
                            w1_participants += 1;
                            let ready = ranks[rank_idx]
                                .lanes
                                .iter()
                                .filter(|l| l.decode_ready)
                                .count();
                            let b = profile.cover_wide_batch(ready, opts.max_batch);
                            let (d, w) = profile.wide_width_one_floor_us(b);
                            max_dev_us = max_dev_us.max(d);
                            max_wall_us = max_wall_us.max(w);
                            if rank_idx == 0 {
                                r0_is_w1 = true;
                                r0_w1_batch = b;
                            }
                            let mut emitted_rank = 0usize;
                            let mut lane_cnt = 0usize;
                            for lane in &mut ranks[rank_idx].lanes {
                                if lane.decode_ready && lane.remaining_output() > 0 {
                                    lane.emitted_tokens += 1;
                                    emitted_rank += 1;
                                    lane_cnt += 1;
                                    if deadline_us.is_none_or(|dl| *now_us + max_wall_us <= dl) {
                                        lane.window_output_tokens += 1;
                                    }
                                }
                            }
                            step_decode_gen_toks += emitted_rank as u64;
                            if in_window_now {
                                rounds.fleet_committed_tokens += emitted_rank as u64;
                                rounds.fleet_decode_lane_rounds += lane_cnt as u64;
                            }
                        } else if let DpEpRankAction::SplitVerify {
                            verify_graph,
                            verify_budget,
                        } = action
                        {
                            split_participants += 1;
                            split_emitted_ranks.push(rank_idx);
                            let ready = ranks[rank_idx]
                                .lanes
                                .iter()
                                .filter(|l| l.decode_ready)
                                .count();
                            let batch = profile.cover_wide_batch(ready, opts.max_batch);
                            let packed = (*verify_budget).max(ready.max(1));
                            let (verify_dev_us, split_total_us) = profile.wide_split_step_us_for(
                                batch,
                                packed,
                                split_drafts,
                                opts.draft_head_mxfp8,
                            );
                            let mut prop_us = split_total_us.saturating_sub(verify_dev_us);
                            if fidelity.split_chain {
                                prop_us =
                                    prop_us.saturating_sub(SPLIT_MIDPOINT_ELISION_US).max(500);
                            }
                            max_phase1_prop_us = max_phase1_prop_us.max(prop_us);
                            max_dev_us = max_dev_us.max(verify_dev_us);
                            let sa_host_us = if fidelity.sa_extension_depth > 0 {
                                hybrid_sa_host_overhead_us(ready)
                            } else {
                                0
                            };
                            max_wall_us = max_wall_us.max(verify_dev_us + 400 + sa_host_us);
                            if let Ok(mut tracker) = graph_durations.lock() {
                                tracker.record(verify_graph, verify_dev_us, false);
                            }
                            let verify_drafts = fidelity.effective_verify_drafts(split_drafts);
                            let verify_width = verify_drafts + 1;
                            if rank_idx == 0 {
                                r0_split_label = Some(format!("b{batch}w{verify_width}p{packed}v"));
                            }
                            let mut confs = Vec::with_capacity(ready);
                            let mut ceilings = Vec::with_capacity(ready);
                            for lane in &ranks[rank_idx].lanes {
                                if !lane.decode_ready {
                                    continue;
                                }
                                let mut c = [0.0f32; 7];
                                sample_lane_confidences(rng, round_bias, &mut c);
                                confs.push(c);
                                ceilings.push(lane.remaining_output().clamp(1, verify_width));
                            }
                            let mut emitted_rank = 0usize;
                            let mut ci = 0usize;
                            if fidelity.sa_extension_depth > 0
                                && split_drafts > 0
                                && !confs.is_empty()
                            {
                                let sa_triggers: Vec<bool> = (0..confs.len())
                                    .map(|_| rng.next_f64() < fidelity.sa_trigger_prob)
                                    .collect();
                                let (dspark_rows, sa_rows) = allocate_hybrid_sa_rows(
                                    &confs,
                                    &ceilings,
                                    &sa_triggers,
                                    split_drafts,
                                    fidelity.sa_extension_depth,
                                    fidelity.sa_hazard,
                                    packed,
                                );
                                for lane in &mut ranks[rank_idx].lanes {
                                    if !lane.decode_ready {
                                        continue;
                                    }
                                    let rem = lane.remaining_output();
                                    let emitted = if rem > 0 {
                                        sample_hybrid_committed_tokens(
                                            rng,
                                            dspark_rows[ci],
                                            sa_rows[ci],
                                            &confs[ci][..split_drafts],
                                            fidelity.sa_hazard,
                                            rem,
                                        )
                                    } else {
                                        0
                                    };
                                    ci += 1;
                                    lane.emitted_tokens += emitted;
                                    emitted_rank += emitted;
                                    if deadline_us.is_none_or(|dl| {
                                        *now_us + max_phase1_prop_us + max_wall_us <= dl
                                    }) && emitted > 0
                                    {
                                        lane.window_output_tokens += emitted;
                                    }
                                }
                            } else {
                                let inputs: Vec<SplitLaneInput<'_>> = confs
                                    .iter()
                                    .zip(&ceilings)
                                    .enumerate()
                                    .map(|(i, (c, &ceil))| SplitLaneInput {
                                        slot: i,
                                        generation: 1,
                                        ceiling: ceil,
                                        confidence: &c[..split_drafts],
                                    })
                                    .collect();
                                let alloc_rows = if split_drafts > 0 && !inputs.is_empty() {
                                    allocate_waterfill_rows(&inputs, packed)
                                } else {
                                    vec![1usize; confs.len()]
                                };
                                for lane in &mut ranks[rank_idx].lanes {
                                    if !lane.decode_ready {
                                        continue;
                                    }
                                    let rem = lane.remaining_output();
                                    let emitted = if rem > 0 {
                                        sample_committed_tokens(
                                            rng,
                                            alloc_rows[ci],
                                            &confs[ci][..split_drafts],
                                            rem,
                                        )
                                    } else {
                                        0
                                    };
                                    ci += 1;
                                    lane.emitted_tokens += emitted;
                                    emitted_rank += emitted;
                                    if deadline_us.is_none_or(|dl| {
                                        *now_us + max_phase1_prop_us + max_wall_us <= dl
                                    }) && emitted > 0
                                    {
                                        lane.window_output_tokens += emitted;
                                    }
                                }
                            }
                            rank_split_emitted[rank_idx] = emitted_rank as u64;
                            step_decode_gen_toks += emitted_rank as u64;
                            if in_window_now {
                                rounds.fleet_committed_tokens += emitted_rank as u64;
                                rounds.fleet_decode_lane_rounds += ci as u64;
                            }
                        }
                    }
                    if max_wall_us == 0 {
                        max_dev_us = 10_000;
                        max_wall_us = 10_500;
                    }
                    let total_step_wall_us = max_phase1_prop_us.saturating_add(max_wall_us);
                    *now_us += total_step_wall_us;
                    itl_scratch.clear();
                    for (rank_idx, action) in decision.per_rank_actions.iter().enumerate() {
                        if matches!(
                            action,
                            DpEpRankAction::SpecWidthOne(_) | DpEpRankAction::SplitVerify { .. }
                        ) {
                            for lane in &mut ranks[rank_idx].lanes {
                                if lane.decode_ready {
                                    if let Some(prev) = lane.last_token_us {
                                        push_itl_delta(
                                            &mut itl_scratch,
                                            (*now_us).saturating_sub(prev),
                                        );
                                    }
                                    lane.last_token_us = Some(*now_us);
                                }
                            }
                        }
                    }
                    usability_rec.record_prefill_tokens(*now_us, step_prefill_toks);
                    usability_rec
                        .record_gen_tokens(*now_us, step_first_toks + step_decode_gen_toks);
                    usability_rec.record_itl_step(*now_us, &itl_scratch);
                    // Credit window tokens for w1/split riders & newly prefilled turns.
                    if deadline_us.is_none_or(|dl| *now_us <= dl) {
                        for (rank_idx, action) in decision.per_rank_actions.iter().enumerate() {
                            if matches!(action, DpEpRankAction::SpecWidthOne(_)) {
                                let delta: u64 = ranks[rank_idx]
                                    .lanes
                                    .iter()
                                    .filter(|l| l.decode_ready)
                                    .count()
                                    as u64;
                                if delta > 0 {
                                    window_output_tokens += delta;
                                    last_usage_us = now_us.saturating_sub(phase_start_us);
                                }
                            } else if split_emitted_ranks.contains(&rank_idx) {
                                let delta = rank_split_emitted[rank_idx];
                                if delta > 0 {
                                    window_output_tokens += delta;
                                    last_usage_us = now_us.saturating_sub(phase_start_us);
                                }
                            }
                        }
                        credit_first_prefill_tokens(
                            ranks,
                            *now_us,
                            phase_start_us,
                            deadline_us,
                            &mut window_output_tokens,
                            &mut last_usage_us,
                        );
                    }
                    if in_window_now {
                        rounds.hetero_steps += 1;
                        rounds.hetero_w1_participants += w1_participants;
                        if is_hetero_split && split_participants > 0 {
                            rounds.hetero_split_steps += 1;
                            rounds.hetero_split_participants += split_participants;
                            if fidelity.split_chain {
                                rounds.split_chain_elisions += 1;
                            }
                        }
                        if any_enc_4096 {
                            rounds.encoder_4096_launches += 1;
                        }
                        if any_wide_packed {
                            rounds.wide_packed_prefill_launches += 1;
                        }
                        if let Some(sh) = r0_split_label {
                            rounds.spec_rounds += 1;
                            rounds.spec_device_us += max_dev_us;
                            rounds.spec_wall_us += total_step_wall_us;
                            *rounds.shape_counts.entry(sh.clone()).or_insert(0) += 1;
                            *rounds.shape_device_us.entry(sh).or_insert(0) += max_dev_us;
                        } else if r0_is_w1 {
                            let sh = format!("b{r0_w1_batch}w1p{r0_w1_batch}");
                            rounds.spec_rounds += 1;
                            rounds.spec_device_us += max_dev_us;
                            rounds.spec_wall_us += total_step_wall_us;
                            *rounds.shape_counts.entry(sh.clone()).or_insert(0) += 1;
                            *rounds.shape_device_us.entry(sh).or_insert(0) += max_dev_us;
                        } else if r0_is_prefill {
                            rounds.prefill_launches += 1;
                            rounds.prefill_device_us += r0_pf_dev_us;
                            rounds.prefill_wall_us += total_step_wall_us;
                            *rounds
                                .shape_counts
                                .entry("prefill".to_string())
                                .or_insert(0) += 1;
                            *rounds
                                .shape_device_us
                                .entry("prefill".to_string())
                                .or_insert(0) += r0_pf_dev_us;
                        }
                    }
                    prev_wide_fleet_lanes = 0;
                }
                DpEpStepKind::Speculative | DpEpStepKind::Decode => {
                    prefill_streak = 0;
                    masked_prefill_streak = 0;
                    for (idx, r) in ranks.iter().enumerate() {
                        if r.lanes
                            .iter()
                            .any(|l| !l.decode_ready && l.remaining_prefill() > 0)
                        {
                            prefill_waited[idx] = prefill_waited[idx].saturating_add(1);
                        } else {
                            prefill_waited[idx] = 0;
                        }
                    }
                    let max_rank_spec = ranks
                        .iter()
                        .map(|r| r.lanes.iter().filter(|l| l.decode_ready).count())
                        .max()
                        .unwrap_or(0);
                    if max_rank_spec == 0 {
                        prev_wide_fleet_lanes = 0;
                    } else {
                        let split_drafts = opts.split_drafts;
                        let verify_drafts = fidelity.effective_verify_drafts(split_drafts);
                        let split_width = verify_drafts + 1;
                        for r in ranks.iter_mut() {
                            r.grow_decode_leases(split_width);
                        }
                        let batch = profile.cover_wide_batch(max_rank_spec, opts.max_batch);
                        let want_split = split_drafts > 0
                            && (opts.split_spec
                                || ranks.iter().any(|r| {
                                    r.lanes.iter().any(|l| l.decode_ready && l.has_tools)
                                }));
                        let packed_drafts =
                            fidelity.effective_packed_drafts_for_batch(split_drafts, batch);
                        let packeds = profile.wide_verify_packeds_for(
                            batch,
                            opts.spec_token_capacity,
                            packed_drafts,
                        );
                        let max_packed = *packeds.last().unwrap_or(&opts.spec_token_capacity);

                        // Sample realistic per-lane confidence vectors (with slight round-level
                        // correlation so high-confidence waves naturally trigger `p395v`/`p512v`).
                        let round_bias = (rng.next_f64() - 0.5) * 0.08;
                        let mut per_rank_confs: Vec<Vec<[f32; 7]>> = Vec::with_capacity(world);
                        let mut per_rank_ceilings: Vec<Vec<usize>> = Vec::with_capacity(world);
                        let mut per_rank_sa_triggers: Vec<Vec<bool>> = Vec::with_capacity(world);
                        let mut bids: Vec<DpEpSplitMidpointBid> = Vec::with_capacity(world);

                        for r in ranks.iter_mut() {
                            let mut confs = Vec::new();
                            let mut ceilings = Vec::new();
                            for lane in &r.lanes {
                                if !lane.decode_ready {
                                    continue;
                                }
                                let mut c = [0.0f32; 7];
                                sample_lane_confidences(rng, round_bias, &mut c);
                                confs.push(c);
                                ceilings.push(lane.remaining_output().clamp(1, split_width));
                            }
                            let sa_triggers: Vec<bool> = if fidelity.sa_extension_depth > 0 {
                                (0..confs.len())
                                    .map(|_| rng.next_f64() < fidelity.sa_trigger_prob)
                                    .collect()
                            } else {
                                Vec::new()
                            };
                            if want_split && !confs.is_empty() {
                                let inputs: Vec<SplitLaneInput<'_>> = confs
                                    .iter()
                                    .zip(&ceilings)
                                    .enumerate()
                                    .map(|(i, (c, &ceil))| SplitLaneInput {
                                        slot: i,
                                        generation: 1,
                                        ceiling: ceil,
                                        confidence: &c[..split_drafts],
                                    })
                                    .collect();
                                let (expected_at, delta_e) = if fidelity.sa_extension_depth > 0 {
                                    hybrid_causal_rung_matrix(
                                        &confs,
                                        &ceilings,
                                        &sa_triggers,
                                        split_drafts,
                                        fidelity.sa_extension_depth,
                                        fidelity.sa_hazard,
                                        &packeds,
                                    )
                                } else {
                                    r.serving
                                        .mtp_split_depth
                                        .causal_rung_matrix(&inputs, &packeds)
                                };
                                bids.push(DpEpSplitMidpointBid::active(
                                    batch,
                                    max_packed,
                                    &inputs,
                                    &packeds,
                                    expected_at,
                                    delta_e,
                                ));
                            } else {
                                bids.push(DpEpSplitMidpointBid::idle(
                                    batch, max_packed, want_split,
                                ));
                            }
                            per_rank_confs.push(confs);
                            per_rank_ceilings.push(ceilings);
                            per_rank_sa_triggers.push(sa_triggers);
                        }

                        let (elected_packed, shape_label, dev_us, mut wall_us) = if want_split {
                            let elected = split_ctrl.elect(&bids, *world_step);
                            let p = elected.packed.max(max_rank_spec);
                            let (d, mut w) = profile.wide_split_step_us_for(
                                batch,
                                p,
                                split_drafts,
                                opts.draft_head_mxfp8,
                            );
                            if fidelity.sa_extension_depth > 0 {
                                w = w.saturating_add(hybrid_sa_host_overhead_us(max_rank_spec));
                            }
                            (p, format!("b{batch}w{split_width}p{p}v"), d, w)
                        } else {
                            let (d, w) = profile.wide_width_one_floor_us(batch);
                            (batch, format!("b{batch}w1p{batch}"), d, w)
                        };
                        if fidelity.split_chain && want_split {
                            let any_masked = ranks
                                .iter()
                                .any(|r| r.lanes.iter().any(|l| l.decode_ready && l.has_tools));
                            let settled_chain = decision.split_midpoint_verify.is_some()
                                || (!any_masked
                                    && prev_spec_shape == Some((batch, elected_packed)));
                            if settled_chain {
                                wall_us = wall_us
                                    .saturating_sub(SPLIT_MIDPOINT_ELISION_US)
                                    .max(dev_us + 200);
                                if in_window_now {
                                    rounds.split_chain_elisions += 1;
                                }
                            }
                            prev_spec_shape = Some((batch, elected_packed));
                        } else {
                            prev_spec_shape = None;
                        }
                        if fidelity.hetero_split && want_split && dev_us > 0 {
                            if let Ok(mut tracker) = graph_durations.lock() {
                                tracker.record(
                                    &format!(
                                        "packed-verify{batch}x{split_width}-drafts{split_drafts}-tokens{elected_packed}"
                                    ),
                                    dev_us,
                                    true,
                                );
                            }
                        }

                        *now_us += wall_us;
                        let token_in_window = deadline_us.is_none_or(|dl| *now_us <= dl);
                        let mut step_gen_toks = 0u64;
                        itl_scratch.clear();

                        for rank_idx in 0..world {
                            let confs = &per_rank_confs[rank_idx];
                            let ceilings = &per_rank_ceilings[rank_idx];
                            if confs.is_empty() {
                                if want_split {
                                    split_ctrl.record_outcome(
                                        rank_idx,
                                        DpEpSplitRankOutcome {
                                            world_step: *world_step,
                                            batch,
                                            packed: elected_packed,
                                            submitted_lanes: 0,
                                            emitted_tokens: 0,
                                            wall_us,
                                            steady: true,
                                        },
                                    );
                                }
                                continue;
                            }
                            let mut rank_emitted = 0usize;
                            let mut ci = 0usize;
                            if want_split && fidelity.sa_extension_depth > 0 {
                                let (dspark_rows, sa_rows) = allocate_hybrid_sa_rows(
                                    confs,
                                    ceilings,
                                    &per_rank_sa_triggers[rank_idx],
                                    split_drafts,
                                    fidelity.sa_extension_depth,
                                    fidelity.sa_hazard,
                                    elected_packed,
                                );
                                for lane in &mut ranks[rank_idx].lanes {
                                    if !lane.decode_ready {
                                        continue;
                                    }
                                    let rem = lane.remaining_output();
                                    let emitted = if rem > 0 {
                                        sample_hybrid_committed_tokens(
                                            rng,
                                            dspark_rows[ci],
                                            sa_rows[ci],
                                            &confs[ci][..split_drafts],
                                            fidelity.sa_hazard,
                                            rem,
                                        )
                                    } else {
                                        0
                                    };
                                    ci += 1;
                                    lane.emitted_tokens += emitted;
                                    rank_emitted += emitted;
                                    if emitted > 0 {
                                        step_gen_toks += emitted as u64;
                                        if let Some(prev) = lane.last_token_us {
                                            push_itl_delta(
                                                &mut itl_scratch,
                                                (*now_us).saturating_sub(prev),
                                            );
                                        }
                                        lane.last_token_us = Some(*now_us);
                                    }
                                    if token_in_window && emitted > 0 {
                                        lane.window_output_tokens += emitted;
                                        window_output_tokens += emitted as u64;
                                        last_usage_us = now_us.saturating_sub(phase_start_us);
                                    }
                                }
                            } else {
                                let alloc_rows = if want_split {
                                    let inputs: Vec<SplitLaneInput<'_>> = confs
                                        .iter()
                                        .zip(ceilings)
                                        .enumerate()
                                        .map(|(i, (c, &ceil))| SplitLaneInput {
                                            slot: i,
                                            generation: 1,
                                            ceiling: ceil,
                                            confidence: &c[..split_drafts],
                                        })
                                        .collect();
                                    allocate_waterfill_rows(&inputs, elected_packed)
                                } else {
                                    vec![1usize; confs.len()]
                                };
                                for lane in &mut ranks[rank_idx].lanes {
                                    if !lane.decode_ready {
                                        continue;
                                    }
                                    let rem = lane.remaining_output();
                                    let emitted = if rem > 0 {
                                        sample_committed_tokens(
                                            rng,
                                            alloc_rows[ci],
                                            &confs[ci][..split_drafts],
                                            rem,
                                        )
                                    } else {
                                        0
                                    };
                                    ci += 1;
                                    lane.emitted_tokens += emitted;
                                    rank_emitted += emitted;
                                    if emitted > 0 {
                                        step_gen_toks += emitted as u64;
                                        if let Some(prev) = lane.last_token_us {
                                            push_itl_delta(
                                                &mut itl_scratch,
                                                (*now_us).saturating_sub(prev),
                                            );
                                        }
                                        lane.last_token_us = Some(*now_us);
                                    }
                                    if token_in_window && emitted > 0 {
                                        lane.window_output_tokens += emitted;
                                        window_output_tokens += emitted as u64;
                                        last_usage_us = now_us.saturating_sub(phase_start_us);
                                    }
                                }
                            }
                            if want_split {
                                split_ctrl.record_outcome(
                                    rank_idx,
                                    DpEpSplitRankOutcome {
                                        world_step: *world_step,
                                        batch,
                                        packed: elected_packed,
                                        submitted_lanes: ci,
                                        emitted_tokens: rank_emitted,
                                        wall_us,
                                        steady: true,
                                    },
                                );
                            }
                            if in_window_now {
                                rounds.fleet_committed_tokens += rank_emitted as u64;
                                rounds.fleet_decode_lane_rounds += ci as u64;
                            }
                        }
                        usability_rec.record_gen_tokens(*now_us, step_gen_toks);
                        usability_rec.record_itl_step(*now_us, &itl_scratch);

                        if in_window_now {
                            rounds.spec_rounds += 1;
                            rounds.spec_device_us += dev_us;
                            rounds.spec_wall_us += wall_us;
                            *rounds.shape_counts.entry(shape_label.clone()).or_insert(0) += 1;
                            *rounds.shape_device_us.entry(shape_label).or_insert(0) += dev_us;
                        }

                        // Exact `#2141`/`#2145` world-identical lower bound for next step's skip check.
                        prev_wide_fleet_lanes =
                            super::super::dp_ep_wave::dual_mode_step::wide_decision_fleet_lane_lower_bound(
                                &decision, 8,
                            );
                    }
                }
                DpEpStepKind::WaitJoin
                | DpEpStepKind::WaitHostReturn
                | DpEpStepKind::UnavailableSpec
                | DpEpStepKind::Done => {
                    for (rank_idx, owner_slot) in cp_helper_owner.iter_mut().enumerate() {
                        if owner_slot.take().is_some() {
                            cp_relay.clear_all_for_rank(rank_idx);
                        }
                    }
                    generation += 1;
                    prev_wide_fleet_lanes = 0;
                }
            }
            for (rank_idx, owner_slot) in cp_helper_owner.iter_mut().enumerate() {
                if owner_slot.is_some() && !cp_relay.has_any_helper_mirror(rank_idx) {
                    *owner_slot = None;
                }
            }
        }

        // 7. Finish completed lanes on all 4 ranks (real reply-continue + page release + router release).
        let mut max_rank_reply_stores = 0u64;
        for r in ranks.iter_mut() {
            let (done_recs, rep_stores, h_dems) =
                r.finish_completed_lanes(&traces, *now_us, phase_start_us, deadline_us);
            max_rank_reply_stores = max_rank_reply_stores.max(rep_stores);
            step_reply_stores += rep_stores;
            step_host_dems += h_dems;
            if !done_recs.is_empty() {
                step_had_completion = true;
                step_cached_changed = true;
            }
            for rec in done_recs {
                let cid = rec.lane;
                let rank_id = rec.rank;
                if fidelity.dp_ep_cp_prefill {
                    cp_relay.invalidate_owner_lane(
                        rank_id,
                        ((cid as u64) << 32) | (rec.turn_index as u64),
                    );
                }
                let released_hash = match clients[cid] {
                    ClientState::InFlight { trace_idx, .. } => {
                        Some(traces[trace_idx].affinity_hash)
                    }
                    _ => None,
                };
                router.release_with_hash(rank_id, released_hash);
                let reclaimable = r.reclaimable_kv_pages();
                router.update_free_pages(rank_id, reclaimable);
                if fidelity.kv_headroom_gating {
                    publish_router_kv_headroom(
                        router,
                        kv_headroom_buckets,
                        rank_id,
                        reclaimable,
                        r.live_kv_capacity_pages(),
                    );
                }

                if let ClientState::InFlight {
                    trace_idx,
                    turn_index,
                    cold_churn,
                    ..
                } = clients[cid]
                {
                    let turns_len = traces[trace_idx].turns.len();
                    let next_turn = turn_index + 1;
                    let elapsed_s = (now_us.saturating_sub(phase_start_us) as f64) / 1e6;
                    if deadline_us.is_some_and(|dl| *now_us >= dl) {
                        if !cold_churn {
                            pool.give(&traces, trace_idx);
                        }
                        clients[cid] = ClientState::Done;
                    } else if next_turn < turns_len {
                        if !cold_churn
                            && churn_ctrl.enabled()
                            && base_len > 0
                            && churn_ctrl.should_rotate_warm_lane(elapsed_s)
                        {
                            pool.give(&traces, trace_idx);
                            client_session_idx[cid] += 1;
                            let tpl_idx = cold_template_cursor % base_len;
                            cold_template_cursor += 1;
                            let salt = churn_ctrl
                                .next_session_salt(
                                    &traces[tpl_idx].source_session,
                                    client_session_idx[cid],
                                    elapsed_s,
                                    true,
                                )
                                .expect("forced cold churn salt");
                            let cold_idx = traces.len();
                            let cold_tr = materialize_cold_churn_trace(
                                &traces[tpl_idx],
                                &salt,
                                churn_ctrl.scope(),
                                profile.page_tokens,
                                cold_idx,
                            );
                            traces.push(cold_tr);
                            let send_us = *now_us;
                            clients[cid] = ClientState::Thinking {
                                send_us,
                                ready_us: send_us + CLIENT_SUBMIT_RTT_US,
                                trace_idx: cold_idx,
                                turn_index: 0,
                                is_opening_turn: false,
                                cold_churn: true,
                            };
                        } else {
                            let think = traces[trace_idx].turns[next_turn].think_us;
                            let send_us = *now_us + think;
                            clients[cid] = ClientState::Thinking {
                                send_us,
                                ready_us: send_us + CLIENT_SUBMIT_RTT_US,
                                trace_idx,
                                turn_index: next_turn,
                                is_opening_turn: false,
                                cold_churn,
                            };
                        }
                    } else {
                        if !cold_churn {
                            pool.give(&traces, trace_idx);
                        }
                        client_session_idx[cid] += 1;
                        let next_cold_salt = if churn_ctrl.enabled() && base_len > 0 {
                            let tpl_idx = cold_template_cursor % base_len;
                            let salt = churn_ctrl.next_session_salt(
                                &traces[tpl_idx].source_session,
                                client_session_idx[cid],
                                elapsed_s,
                                false,
                            );
                            salt.map(|s| {
                                cold_template_cursor += 1;
                                (tpl_idx, s)
                            })
                        } else {
                            None
                        };
                        if let Some((tpl_idx, salt)) = next_cold_salt {
                            let cold_idx = traces.len();
                            let cold_tr = materialize_cold_churn_trace(
                                &traces[tpl_idx],
                                &salt,
                                churn_ctrl.scope(),
                                profile.page_tokens,
                                cold_idx,
                            );
                            traces.push(cold_tr);
                            let send_us = *now_us;
                            clients[cid] = ClientState::Thinking {
                                send_us,
                                ready_us: send_us + CLIENT_SUBMIT_RTT_US,
                                trace_idx: cold_idx,
                                turn_index: 0,
                                is_opening_turn: false,
                                cold_churn: true,
                            };
                        } else if let Some(next_trace) = pool.take(&traces) {
                            let send_us = *now_us;
                            clients[cid] = ClientState::Thinking {
                                send_us,
                                ready_us: send_us + CLIENT_SUBMIT_RTT_US,
                                trace_idx: next_trace,
                                turn_index: 0,
                                is_opening_turn: false,
                                cold_churn: false,
                            };
                        } else {
                            clients[cid] = ClientState::Done;
                        }
                    }
                }
                records.push(rec);
            }
        }

        // 8. Charge outside-round host overhead + reply snapshot + host demotion cost
        //    (reflecting `#2138` reply backoff & `#2141` steady-wide skip).
        if dual_mode.mode() == ExecutionMode::Wide {
            let max_lanes = ranks.iter().map(|r| r.lanes.len()).max().unwrap_or(0);
            let mut host_us = (profile.steady_host_us_per_lane * (max_lanes as f64)).round() as u64;
            if !steady_wide_skip && (step_had_completion || step_cached_changed) {
                let max_cached = ranks
                    .iter()
                    .map(|r| r.serving.cached.len())
                    .max()
                    .unwrap_or(0);
                host_us += (profile.unskipped_dual_mode_base_us
                    + profile.unskipped_dual_mode_us_per_cached * (max_cached as f64))
                    .round() as u64;
            }
            host_us += max_rank_reply_stores * profile.reply_store_us;
            host_us += step_host_dems.div_ceil(world as u64) * profile.host_overflow_copy_us;
            let _ = step_reply_stores;
            *now_us += host_us;
        }

        usability_rec.maybe_poll_kv(*now_us, || aggregate_fleet_counters(ranks));
    }

    // Record any turns still queued or in-flight when the phase closed so exact
    // `[started_s, first_output_s)` and `[first_output_s, duration_s)` interval
    // occupancy includes unfinished turns identically to `ladder_usability.py`.
    for &cid in &front_queue {
        if let ClientState::QueuedFront { arrived_us, .. } = clients[cid] {
            usability_rec.record_in_flight_turn(arrived_us, None);
        }
    }
    for r in ranks.iter() {
        for dj in &r.deferred_joins {
            usability_rec.record_in_flight_turn(dj.arrived_us, None);
        }
        for lane in &r.lanes {
            usability_rec.record_in_flight_turn(lane.started_us, lane.first_output_us);
        }
    }

    let final_snap = deadline_snapshot.unwrap_or_else(|| aggregate_fleet_counters(ranks));
    let wall_us = now_us.saturating_sub(phase_start_us);
    let report_dur_us = spec.duration_us.unwrap_or(wall_us);
    usability_rec.record_final_kv(report_dur_us, &final_snap);
    let usability = usability_rec.finalize(
        (report_dur_us as f64) / 1e6,
        &records,
        &spec.usability,
        UsabilityPassMeta {
            pass: spec.pass_kind,
            concurrency: spec.concurrency,
            aliased_snapshots: fidelity.aliased_snapshots,
        },
    );
    let cold_churn = churn_ctrl
        .enabled()
        .then(|| summarize_cold_churn(&records, &churn_ctrl));
    PhaseOutcome {
        wall_us,
        records,
        window_output_tokens,
        last_usage_us,
        rounds,
        deadline_snapshot: final_snap,
        usability,
        cold_churn,
    }
}

/// Credit the first token produced when a prefill finishes inside the measured window.
fn credit_first_prefill_tokens(
    ranks: &mut [SimRank],
    now_us: u64,
    phase_start_us: u64,
    deadline_us: Option<u64>,
    window_output_tokens: &mut u64,
    last_usage_us: &mut u64,
) {
    if deadline_us.is_some_and(|dl| now_us > dl) {
        return;
    }
    for r in ranks.iter_mut() {
        for lane in &mut r.lanes {
            if lane.decode_ready && lane.emitted_tokens == 1 && lane.window_output_tokens == 0 {
                lane.window_output_tokens = 1;
                *window_output_tokens += 1;
                *last_usage_us = now_us.saturating_sub(phase_start_us);
            }
        }
    }
}

/// Mirror active lanes' whole KV blocks to the 3 follower ranks' real
/// `DualModePeerBlockCache` during Narrow TP4-EP4 execution.
fn mirror_active_lanes_to_peers(
    ranks: &mut [SimRank],
    traces: &[PreparedTrace],
    page_tokens: usize,
) {
    let page = page_tokens.max(1);
    let mut to_mirror: Vec<(usize, BlockDigest)> = Vec::new();
    for (owner, rank) in ranks.iter_mut().enumerate() {
        for lane in &mut rank.lanes {
            let whole = (lane.prefill_done + lane.emitted_tokens) / page;
            if whole <= lane.mirrored_pages {
                continue;
            }
            let tr_idx = lane.trace_idx;
            for pg in lane.mirrored_pages..whole {
                // Shared head pages are already resident in every follower rank's
                // `CachedRing` (`DualModeDigestCache` skips mirroring them).
                if traces[tr_idx].shared_head && pg * page < traces[tr_idx].session_boundary {
                    continue;
                }
                let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ (tr_idx as u64).wrapping_mul(0x9e37_79b9);
                h ^= (pg as u64).wrapping_mul(0x517c_c1b7_2722_0a95);
                let mut bytes = [0u8; 16];
                bytes[0..8].copy_from_slice(&h.to_le_bytes());
                bytes[8..16].copy_from_slice(&((tr_idx as u64) << 24 | (pg as u64)).to_le_bytes());
                to_mirror.push((owner, bytes));
            }
            lane.mirrored_pages = whole;
        }
    }
    for (owner, digest) in to_mirror {
        for (follower, rank) in ranks.iter_mut().enumerate() {
            if follower != owner {
                rank.mirror_peer_block(digest);
            }
        }
    }
}

/// Execute one Narrow TP4-EP4 step (prefill if any lane still prefills, else
/// fast TP4-EP4 speculative decode across all `<= 32` fleet lanes).
#[allow(clippy::too_many_arguments)]
fn execute_narrow_step(
    ranks: &mut [SimRank],
    traces: &[PreparedTrace],
    profile: &HardwareProfile,
    opts: &SimPolicyOpts,
    fidelity: &SimFidelityOpts,
    rng: &mut SimRng,
    now_us: &mut u64,
    deadline_us: Option<u64>,
    phase_start_us: u64,
    window_output_tokens: &mut u64,
    last_usage_us: &mut u64,
    rounds: &mut PhaseRoundStats,
    usability_rec: &mut PhaseUsabilityRecorder,
    itl_scratch: &mut Vec<(u32, u32)>,
) -> (u64, u64) {
    // 1. Check if any lane needs prefill.
    let world_len = ranks.len();
    for r in ranks.iter_mut() {
        let max_rem = r
            .lanes
            .iter()
            .filter(|l| !l.decode_ready)
            .map(|l| l.remaining_prefill())
            .max()
            .unwrap_or(0);
        if max_rem > 0 {
            let pre_ready = r.lanes.iter().filter(|l| l.decode_ready).count();
            let cp4_graph = if fidelity.dp_ep_cp_prefill && world_len == 4 && max_rem > 4_096 {
                [16_384usize, 8_192, 4_096]
                    .into_iter()
                    .find(|&c| c < max_rem)
                    .map(|c| format!("cp4_prefill{c}"))
            } else {
                None
            };
            let (lanes_ran, toks, avg_ctx, h_dems, used_cp4) = if let Some(ref g) = cp4_graph {
                let (lr, t, ctx, hd, _, _, _) =
                    r.execute_prefill_with_fidelity(traces, Some(g), None, *now_us, opts, fidelity);
                (lr, t, ctx, hd, true)
            } else {
                let (lr, t, ctx, hd) = r.execute_prefill(traces, Some(4096), *now_us);
                (lr, t, ctx, hd, false)
            };
            let post_ready = r.lanes.iter().filter(|l| l.decode_ready).count();
            let first_toks = post_ready.saturating_sub(pre_ready) as u64;
            if toks > 0 {
                let in_win = deadline_us.is_none_or(|dl| *now_us < dl);
                let (d, w) = if used_cp4 {
                    let local_toks = toks.div_ceil(4).max(1);
                    let (base_d, base_w) =
                        profile.prefill_step_us_for_kind(1, local_toks, avg_ctx, true);
                    let kv_gather_us = crate::rank_group::cp_prefill::cp_prefill_kv_gather_us(
                        toks,
                        4,
                        crate::rank_group::cp_prefill::SUPER_PCIE_GEN4_PEER_GB_S,
                        false,
                    )
                    .round() as u64;
                    (base_d + kv_gather_us, base_w + kv_gather_us)
                } else {
                    profile.narrow_prefill_step_us(lanes_ran, toks, avg_ctx)
                };
                *now_us += w;
                usability_rec.record_prefill_tokens(*now_us, toks as u64);
                usability_rec.record_gen_tokens(*now_us, first_toks);
                if in_win {
                    rounds.narrow_rounds += 1;
                    rounds.narrow_wall_us += w;
                    if used_cp4 {
                        *rounds
                            .shape_counts
                            .entry("cp4_prefill".to_string())
                            .or_insert(0) += 1;
                        *rounds
                            .shape_device_us
                            .entry("cp4_prefill".to_string())
                            .or_insert(0) += d;
                    }
                }
                credit_first_prefill_tokens(
                    ranks,
                    *now_us,
                    phase_start_us,
                    deadline_us,
                    window_output_tokens,
                    last_usage_us,
                );
                return (w, h_dems);
            }
        }
    }

    // 2. Speculative TP4-EP4 decode across all ready lanes (`<= 32` fleet-wide).
    let fleet_ready: usize = ranks
        .iter()
        .map(|r| r.lanes.iter().filter(|l| l.decode_ready).count())
        .sum();
    if fleet_ready == 0 {
        return (0, 0);
    }
    let split_drafts = opts.split_drafts;
    let use_hybrid = split_drafts > 0
        && (fidelity.sa_extension_depth > 0 || (fidelity.narrow_tree_verify && fleet_ready <= 16));
    let verify_drafts = if use_hybrid {
        if fidelity.narrow_tree_verify && fleet_ready <= 16 {
            15
        } else {
            fidelity.effective_verify_drafts(split_drafts)
        }
    } else {
        split_drafts
    };
    let split_width = verify_drafts + 1;
    for r in ranks.iter_mut() {
        r.grow_decode_leases(split_width);
    }

    let round_bias = (rng.next_f64() - 0.5) * 0.08;
    let packed_cap = (fleet_ready * split_width).min(256);
    let mut all_confs = Vec::with_capacity(fleet_ready);
    let mut all_ceilings = Vec::with_capacity(fleet_ready);
    for r in ranks.iter() {
        for lane in &r.lanes {
            if lane.decode_ready {
                let mut c = [0.0f32; 7];
                sample_lane_confidences(rng, round_bias, &mut c);
                all_confs.push(c);
                all_ceilings.push(lane.remaining_output().clamp(1, split_width));
            }
        }
    }
    if use_hybrid {
        let sa_triggers: Vec<bool> = (0..fleet_ready)
            .map(|_| rng.next_f64() < fidelity.sa_trigger_prob)
            .collect();
        let tree_mode = fidelity.narrow_tree_verify && fleet_ready <= 16;
        // Reserve room for zero-DraftProbs runner-up fork + root SA branch nodes on
        // hard/medium lanes (`c[0] < 0.85`) when Narrow multi-branch tree is enabled.
        let mut runner_up_flags = vec![false; fleet_ready];
        let mut root_sa_counts = vec![0usize; fleet_ready];
        let mut tree_reserved_rows = 0usize;
        if tree_mode {
            let max_tree_budget = packed_cap.saturating_sub(fleet_ready * (split_drafts + 1));
            let mut rem_tree = max_tree_budget;
            for i in 0..fleet_ready {
                if all_confs[i][0] < 0.85 && rem_tree >= 1 {
                    runner_up_flags[i] = true;
                    rem_tree -= 1;
                    tree_reserved_rows += 1;
                    if sa_triggers[i] && rem_tree >= 1 {
                        let root_sa = rem_tree.min(4);
                        root_sa_counts[i] = root_sa;
                        rem_tree -= root_sa;
                        tree_reserved_rows += root_sa;
                    }
                }
            }
        }
        let chain_budget = packed_cap.saturating_sub(tree_reserved_rows);
        let (dspark_rows, sa_rows) = allocate_hybrid_sa_rows(
            &all_confs,
            &all_ceilings,
            &sa_triggers,
            split_drafts,
            fidelity.sa_extension_depth,
            fidelity.sa_hazard,
            chain_budget,
        );
        let total_rows: usize = dspark_rows
            .iter()
            .zip(&sa_rows)
            .map(|(&d, &s)| d + s)
            .sum::<usize>()
            + tree_reserved_rows;
        let (_dev_us, base_wall_us) = profile.narrow_decode_step_us(fleet_ready, total_rows);
        let wall_us = base_wall_us.saturating_add(hybrid_sa_host_overhead_us(fleet_ready));
        *now_us += wall_us;
        let in_win = deadline_us.is_none_or(|dl| *now_us <= dl);

        let mut idx = 0usize;
        let mut step_gen_toks = 0u64;
        itl_scratch.clear();
        for r in ranks.iter_mut() {
            for lane in &mut r.lanes {
                if !lane.decode_ready {
                    continue;
                }
                let rem = lane.remaining_output();
                let emitted = if rem > 0 {
                    if tree_mode {
                        sample_narrow_tree_committed_tokens(
                            rng,
                            dspark_rows[idx],
                            sa_rows[idx],
                            runner_up_flags[idx],
                            root_sa_counts[idx],
                            &all_confs[idx][..split_drafts],
                            fidelity.sa_hazard,
                            rem,
                        )
                    } else {
                        sample_hybrid_committed_tokens(
                            rng,
                            dspark_rows[idx],
                            sa_rows[idx],
                            &all_confs[idx][..split_drafts],
                            fidelity.sa_hazard,
                            rem,
                        )
                    }
                } else {
                    0
                };
                idx += 1;
                lane.emitted_tokens += emitted;
                if emitted > 0 {
                    step_gen_toks += emitted as u64;
                    if let Some(prev) = lane.last_token_us {
                        push_itl_delta(itl_scratch, (*now_us).saturating_sub(prev));
                    }
                    lane.last_token_us = Some(*now_us);
                }
                if in_win && emitted > 0 {
                    lane.window_output_tokens += emitted;
                    *window_output_tokens += emitted as u64;
                    *last_usage_us = now_us.saturating_sub(phase_start_us);
                }
            }
        }
        usability_rec.record_gen_tokens(*now_us, step_gen_toks);
        usability_rec.record_itl_step(*now_us, itl_scratch);
        if in_win {
            rounds.narrow_rounds += 1;
            rounds.narrow_wall_us += wall_us;
        }
        return (wall_us, 0);
    }
    let inputs: Vec<SplitLaneInput<'_>> = all_confs
        .iter()
        .zip(&all_ceilings)
        .enumerate()
        .map(|(i, (c, &ceil))| SplitLaneInput {
            slot: i,
            generation: 1,
            ceiling: ceil,
            confidence: &c[..split_drafts],
        })
        .collect();
    let alloc = if split_drafts > 0 {
        allocate_waterfill_rows(&inputs, packed_cap)
    } else {
        vec![1usize; all_confs.len()]
    };
    let total_rows: usize = alloc.iter().sum();
    let (_dev_us, wall_us) = profile.narrow_decode_step_us(fleet_ready, total_rows);
    *now_us += wall_us;
    let in_win = deadline_us.is_none_or(|dl| *now_us <= dl);

    let mut idx = 0usize;
    let mut step_gen_toks = 0u64;
    itl_scratch.clear();
    for r in ranks.iter_mut() {
        for lane in &mut r.lanes {
            if !lane.decode_ready {
                continue;
            }
            let rem = lane.remaining_output();
            let emitted = if rem > 0 {
                sample_committed_tokens(rng, alloc[idx], &all_confs[idx][..split_drafts], rem)
            } else {
                0
            };
            idx += 1;
            lane.emitted_tokens += emitted;
            if emitted > 0 {
                step_gen_toks += emitted as u64;
                if let Some(prev) = lane.last_token_us {
                    push_itl_delta(itl_scratch, (*now_us).saturating_sub(prev));
                }
                lane.last_token_us = Some(*now_us);
            }
            if in_win && emitted > 0 {
                lane.window_output_tokens += emitted;
                *window_output_tokens += emitted as u64;
                *last_usage_us = now_us.saturating_sub(phase_start_us);
            }
        }
    }
    usability_rec.record_gen_tokens(*now_us, step_gen_toks);
    usability_rec.record_itl_step(*now_us, itl_scratch);
    if in_win {
        rounds.narrow_rounds += 1;
        rounds.narrow_wall_us += wall_us;
    }
    (wall_us, 0)
}
