use super::engine::{run_simulation, SimRunConfig};
use super::input::{prepare_workload, SimTrace, SimTurn, SimWorkload};
use super::rank::SimPolicyOpts;
use super::timing::{HardwareProfile, C1024_240W_PROFILE, C2048_240W_PROFILE};
use super::usability::{
    build_windows, classify_uncached_bucket, ColdChurnConfig, ColdChurnScope, UsabilityConfig,
    USABILITY_SCHEMA,
};
use super::validate_max_batch;

fn synthetic_workload(n_traces: usize, turns_per_trace: usize) -> SimWorkload {
    let mut traces = Vec::with_capacity(n_traces);
    for idx in 0..n_traces {
        let is_head1 = idx % 20 == 19;
        let mut turns = Vec::with_capacity(turns_per_trace);
        for t in 0..turns_per_trace {
            let base = if is_head1 { 640 } else { 17_950 };
            turns.push(SimTurn {
                turn_index: t,
                prompt_tokens: base + t * 512,
                output_tokens: 40 + (idx + t) % 24,
                max_tokens: 8_192,
                think_ms: if t == 0 { 0.0 } else { 5.0 },
                own_reply_match: false,
            });
        }
        traces.push(SimTrace {
            id: format!("syn-{idx:03}"),
            source_session: format!("syn-{idx:03}"),
            replica_index: 0,
            shared_head: !is_head1,
            session_boundary: if is_head1 { 0 } else { 17_792 },
            has_tools: !is_head1,
            shared_prefix_key: None,
            shared_prefix_tokens: 0,
            turns,
        });
    }
    SimWorkload {
        page_tokens: 128,
        shared_head_tokens: 17_792,
        traces,
    }
}

fn base_cfg(concurrency: usize, window_seconds: f64) -> SimRunConfig {
    SimRunConfig {
        concurrency,
        window_seconds,
        run_warm: true,
        output_scale: 1.0,
        seed: 0,
        policy: SimPolicyOpts {
            max_batch: 128,
            prefill_chunk: 4096,
            admission_prefill_chunk: 2048,
            ep_hetero_recv_tokens: 8_192,
            spec_token_capacity: 512,
            split_drafts: 7,
            snapshot_rows_override: None,
            host_overflow_rows_override: None,
            has_narrow_catalog: true,
            draft_head_mxfp8: false,
            kv_pages_override: None,
            pioneer_gating: true,
            reply_backoff: true,
            overflow_reserve: true,
            affinity_slack: true,
            steady_wide_fast: true,
            dual_mode: true,
            split_spec: true,
            own_replies: false,
        },
        usability: UsabilityConfig::default(),
        cold_churn: ColdChurnConfig::default(),
    }
}

#[test]
fn prepared_tokens_share_head_and_diverge_per_trace() {
    let wl = synthetic_workload(4, 3);
    let traces = prepare_workload(&wl, 1.0, false);
    assert_eq!(traces.len(), 4);
    assert_eq!(
        traces[0].full_tokens[..17_792],
        traces[1].full_tokens[..17_792],
        "Head #0 traces must share identical aligned preamble tokens"
    );
    assert_ne!(
        traces[0].full_tokens[17_792..17_950],
        traces[1].full_tokens[17_792..17_950],
        "Distinct traces must diverge after the shared preamble boundary"
    );
}

#[test]
fn pioneer_gating_reduces_cold_first_turns_and_warm_prefill() {
    let wl = synthetic_workload(32, 2);
    let traces = prepare_workload(&wl, 1.0, false);
    let profile = HardwareProfile::dsv41_477b27bd_240w();

    let mut on_cfg = base_cfg(32, 3.0);
    on_cfg.policy.pioneer_gating = true;
    let on = run_simulation(&traces, &profile, &on_cfg).expect("pioneer ON sim");

    let mut off_cfg = base_cfg(32, 3.0);
    off_cfg.policy.pioneer_gating = false;
    let off = run_simulation(&traces, &profile, &off_cfg).expect("pioneer OFF sim");

    let on_warm = on.warm.as_ref().expect("warm summary");
    let off_warm = off.warm.as_ref().expect("warm summary");

    assert!(
        on_warm.cold_first_turns < off_warm.cold_first_turns,
        "pioneer gating must reduce cold first turns: on={} off={}",
        on_warm.cold_first_turns,
        off_warm.cold_first_turns
    );
    assert!(
        on_warm.uncached_tokens < off_warm.uncached_tokens,
        "pioneer gating must reduce warm prefill tokens: on={} off={}",
        on_warm.uncached_tokens,
        off_warm.uncached_tokens
    );
}

#[test]
fn reply_backoff_and_overflow_reserve_cut_reply_rows_and_adjust_kv_cap() {
    // 64 traces x 4 turns = 256 turns (~64/rank > ReplyContinueGate::FULL_WINDOW = 32).
    let wl = synthetic_workload(64, 4);
    let traces = prepare_workload(&wl, 1.0, false);
    let profile = HardwareProfile::dsv41_477b27bd_240w();

    let on_cfg = base_cfg(32, 3.0);
    let on = run_simulation(&traces, &profile, &on_cfg).expect("backoff ON sim");

    let mut off_cfg = base_cfg(32, 3.0);
    off_cfg.policy.reply_backoff = false;
    off_cfg.policy.overflow_reserve = false;
    let off = run_simulation(&traces, &profile, &off_cfg).expect("backoff OFF sim");

    let on_warm = on.warm.as_ref().expect("warm summary");
    let off_warm = off.warm.as_ref().expect("warm summary");

    assert!(
        on.window.kv_capacity_pages < off.window.kv_capacity_pages,
        "overflow reserve must lower KV page capacity: on={} off={}",
        on.window.kv_capacity_pages,
        off.window.kv_capacity_pages
    );
    assert!(
        on_warm.reply_rows_skipped_unused_backoff > 0,
        "adaptive reply backoff should skip unused reply rows during recorded replay"
    );
    assert_eq!(
        off_warm.reply_rows_skipped_unused_backoff, 0,
        "with backoff disabled, unused_backoff skips must be 0"
    );
}

#[test]
fn tight_kv_pool_triggers_kv_evictions_and_raises_window_uncached_tokens() {
    let wl = synthetic_workload(40, 3);
    let traces = prepare_workload(&wl, 1.0, false);
    let profile = HardwareProfile::dsv41_477b27bd_240w();

    let generous = run_simulation(&traces, &profile, &base_cfg(40, 4.0)).expect("generous KV");

    let mut tight_cfg = base_cfg(40, 4.0);
    tight_cfg.policy.kv_pages_override = Some(vec![250, 250, 250, 250]);
    let tight = run_simulation(&traces, &profile, &tight_cfg).expect("tight KV");

    let gen_ev =
        generous.warm.as_ref().map_or(0, |w| w.prefix_evictions) + generous.window.prefix_evictions;
    let tight_ev =
        tight.warm.as_ref().map_or(0, |w| w.prefix_evictions) + tight.window.prefix_evictions;

    assert!(
        tight_ev > gen_ev,
        "tight KV pool must cause more prefix evictions: tight={tight_ev} generous={gen_ev}"
    );
    assert!(
        tight.window.uncached_tokens > generous.window.uncached_tokens,
        "tight KV pool must raise window uncached tokens: tight={} generous={}",
        tight.window.uncached_tokens,
        generous.window.uncached_tokens
    );
    assert!(
        tight.window.output_tok_s > 0.0,
        "tight KV pool must reclaim idle prefixes instead of stalling at 0 tok/s"
    );
}

#[test]
fn hardware_profile_boot_capacities_match_measured_receipts() {
    let profile =
        HardwareProfile::from_name("dsv41-477b27bd-240w").expect("known profile must resolve");
    let pre: Vec<usize> = (0..4)
        .map(|r| profile.rank_boot_capacity(r, false).0)
        .collect();
    let post: Vec<usize> = (0..4)
        .map(|r| profile.rank_boot_capacity(r, true).0)
        .collect();
    assert_eq!(pre, vec![72_022, 72_611, 72_629, 72_629]);
    assert_eq!(pre.iter().sum::<usize>(), 289_891);
    assert_eq!(post, vec![65_181, 65_771, 65_789, 65_789]);
    assert_eq!(post.iter().sum::<usize>(), 262_530);
    assert!(
        HardwareProfile::from_name("unknown-card-profile").is_err(),
        "unknown --hardware-profile must fail loudly"
    );
}

#[test]
fn output_scale_scales_completions_up_to_request_max_tokens() {
    let wl = synthetic_workload(16, 2);
    let t_half = prepare_workload(&wl, 0.5, false);
    let t_one = prepare_workload(&wl, 1.0, false);
    let t_110 = prepare_workload(&wl, 1.10, false);
    let t_two = prepare_workload(&wl, 2.0, false);

    let sum_out = |traces: &[super::input::PreparedTrace]| -> usize {
        traces
            .iter()
            .flat_map(|tr| tr.turns.iter())
            .map(|t| t.output_tokens)
            .sum()
    };
    assert!(sum_out(&t_half) < sum_out(&t_one));
    assert!(sum_out(&t_one) < sum_out(&t_110));
    assert!(sum_out(&t_110) < sum_out(&t_two));

    // Also verify end-to-end simulation reflects `--output-scale` on warm output and wall time.
    let profile = HardwareProfile::dsv41_477b27bd_240w();
    let mut cfg1 = base_cfg(16, 2.0);
    cfg1.output_scale = 1.0;
    let r1 = run_simulation(&t_one, &profile, &cfg1).expect("scale 1.0 sim");

    let mut cfg2 = base_cfg(16, 2.0);
    cfg2.output_scale = 2.0;
    let r2 = run_simulation(&t_two, &profile, &cfg2).expect("scale 2.0 sim");

    let w1 = r1.warm.as_ref().expect("warm 1.0");
    let w2 = r2.warm.as_ref().expect("warm 2.0");
    assert_eq!(w1.output_tokens as usize, sum_out(&t_one));
    assert_eq!(w2.output_tokens as usize, sum_out(&t_two));
    assert!(
        w2.wall_s > w1.wall_s,
        "doubling output_scale must lengthen warm wall: w2={} w1={}",
        w2.wall_s,
        w1.wall_s
    );
}

#[test]
fn steady_wide_skip_uses_production_predicate() {
    use crate::dual_mode::ExecutionMode;
    use crate::serve::dp_ep_wave::dual_mode_step::can_skip_steady_wide_dual_mode;

    // `#2145`: enter_max=32 -> threshold is `32 + 16 = 48` (C64 skips, C48 does not).
    assert!(!can_skip_steady_wide_dual_mode(
        ExecutionMode::Narrow,
        false,
        32,
        128
    ));
    assert!(!can_skip_steady_wide_dual_mode(
        ExecutionMode::Wide,
        true,
        32,
        128
    ));
    assert!(!can_skip_steady_wide_dual_mode(
        ExecutionMode::Wide,
        false,
        32,
        48
    ));
    assert!(can_skip_steady_wide_dual_mode(
        ExecutionMode::Wide,
        false,
        32,
        49
    ));
    assert!(can_skip_steady_wide_dual_mode(
        ExecutionMode::Wide,
        false,
        32,
        64
    ));
}

#[test]
fn golden_synthetic_run_is_deterministic_and_pinned() {
    let wl = synthetic_workload(64, 2);
    let traces = prepare_workload(&wl, 1.10, false);
    let profile = HardwareProfile::dsv41_477b27bd_240w();
    let mut cfg = base_cfg(64, 4.0);
    cfg.output_scale = 1.10;

    let mut run_a = run_simulation(&traces, &profile, &cfg).expect("golden run A");
    let mut run_b = run_simulation(&traces, &profile, &cfg).expect("golden run B");
    run_a.sim_wall_ms = 0.0;
    run_b.sim_wall_ms = 0.0;
    let json_a = serde_json::to_string(&run_a).expect("serialize A");
    let json_b = serde_json::to_string(&run_b).expect("serialize B");
    assert_eq!(
        json_a, json_b,
        "identical inputs must yield byte-identical reports"
    );

    let w = run_a.warm.as_ref().expect("warm summary");
    // Pin exact deterministic synthetic C64 metrics so calibration table or
    // RNG/scheduler regressions cannot silently pass directional-only tests.
    assert!(
        (w.wall_s - 6.525243).abs() < 1e-6,
        "warm wall_s drifted: {}",
        w.wall_s
    );
    assert_eq!(w.output_tokens, 7_130);
    assert_eq!(w.cold_first_turns, 7);
    assert_eq!(w.uncached_tokens, 116_126);
    assert!(
        (run_a.window.output_tok_s - 2828.188796).abs() < 1e-6,
        "window output_tok_s drifted: {}",
        run_a.window.output_tok_s
    );
    assert_eq!(run_a.window.turns_completed, 182);
    assert_eq!(run_a.window.prefix_evictions, 0);
    // Reclaims 832 hot snapshot rows/rank (`1,024 -> 192 = 1.5x batch_cap`) on `dsv41_477b27bd_240w`,
    // growing fleet KV capacity from 262,530 to 351,451 pages (+88,921 pages / +33.9%).
    assert_eq!(run_a.window.kv_capacity_pages, 351_451);
    assert!(run_a.window.cold_churn.is_none());
    assert_eq!(w.usability.schema, USABILITY_SCHEMA);
    assert_eq!(run_a.window.usability.schema, USABILITY_SCHEMA);
}

#[test]
fn usability_buckets_and_rolling_windows_match_ladder_usability_contract() {
    assert_eq!(classify_uncached_bucket(0), "<=128");
    assert_eq!(classify_uncached_bucket(128), "<=128");
    assert_eq!(classify_uncached_bucket(129), "129-512");
    assert_eq!(classify_uncached_bucket(512), "129-512");
    assert_eq!(classify_uncached_bucket(513), "513-2048");
    assert_eq!(classify_uncached_bucket(2048), "513-2048");
    assert_eq!(classify_uncached_bucket(2049), "2049-4096");
    assert_eq!(classify_uncached_bucket(4096), "2049-4096");
    assert_eq!(classify_uncached_bucket(4097), "4097-32768");
    assert_eq!(classify_uncached_bucket(32768), "4097-32768");
    assert_eq!(classify_uncached_bucket(32769), ">32768");

    assert_eq!(build_windows(45.0, 60.0, 60.0), vec![(0.0, 45.0)]);
    assert_eq!(
        build_windows(120.0, 60.0, 60.0),
        vec![(0.0, 60.0), (60.0, 120.0)]
    );
    assert_eq!(
        build_windows(90.0, 60.0, 30.0),
        vec![(0.0, 30.0), (0.0, 60.0), (30.0, 90.0)]
    );
    assert_eq!(
        build_windows(125.0, 60.0, 60.0),
        vec![(0.0, 60.0), (60.0, 120.0), (65.0, 125.0)]
    );
}

#[test]
fn rolling_usability_timeseries_captures_cold_ramp_and_steady_state() {
    let wl = synthetic_workload(64, 3);
    let traces = prepare_workload(&wl, 1.0, false);
    let profile = HardwareProfile::dsv41_477b27bd_240w();
    let mut cfg = base_cfg(64, 6.0);
    cfg.usability = UsabilityConfig {
        window_s: 3.0,
        step_s: 3.0,
    };

    let rep = run_simulation(&traces, &profile, &cfg).expect("usability sim");
    let warm_u = &rep.warm.as_ref().expect("warm").usability;
    let win_u = &rep.window.usability;

    assert!(
        warm_u.windows.len() >= 2,
        "expected >=2 rolling warm windows, got {}",
        warm_u.windows.len()
    );
    assert_eq!(win_u.windows.len(), 2);
    assert_eq!(win_u.windows[0].t_start_s, 0.0);
    assert_eq!(win_u.windows[0].t_end_s, 3.0);
    assert_eq!(win_u.windows[1].t_start_s, 3.0);
    assert_eq!(win_u.windows[1].t_end_s, 6.0);

    // Cold ramp must show real prefill throughput, gen throughput, TTFT buckets, ITL, and lane gauges.
    assert!(warm_u.summary.peak_prefill_tok_s > 0.0);
    assert!(warm_u.summary.peak_gen_tok_s > 0.0);
    assert!(warm_u.summary.itl_ms.n > 0);
    assert!(warm_u.summary.itl_ms.p50.unwrap_or(0.0) > 0.0);
    assert!(warm_u.summary.tpot_ms.n > 0);
    assert!(warm_u.summary.peak_active_decode_lanes > 0);
    assert!(warm_u.summary.peak_queued_prefill_lanes > 0);
    assert!(warm_u.summary.min_free_kv_pages.unwrap_or(0) > 0);
    assert!(warm_u.summary.max_cached_kv_pages.unwrap_or(0) > 0);
    assert!(
        warm_u
            .summary
            .ttft_ms_by_bucket
            .get("fully_cold")
            .is_some_and(|b| b.n > 0),
        "cold ramp must populate fully_cold TTFT bucket"
    );

    // Steady state must show active decode lanes, ITL, and high cache hit rate.
    assert!(win_u.summary.peak_gen_tok_s > 0.0);
    assert!(win_u.summary.itl_ms.n > 0);
    assert!(win_u.summary.peak_active_decode_lanes > 0);
    assert!(win_u.summary.min_free_kv_pages.unwrap_or(0) > 0);
}

#[test]
fn continuous_cold_churn_lowers_cached_pct_and_distinguishes_full_vs_after_system() {
    let wl = synthetic_workload(64, 3);
    let traces = prepare_workload(&wl, 1.0, false);
    let profile = HardwareProfile::dsv41_477b27bd_240w();

    let warm_only = run_simulation(&traces, &profile, &base_cfg(64, 24.0)).expect("0% churn");

    let mut full_cfg = base_cfg(64, 24.0);
    full_cfg.cold_churn = ColdChurnConfig {
        rate: 0.15,
        scope: ColdChurnScope::Full,
        period_s: 12.0,
        salt_prefix: "testfull".to_string(),
    };
    let full = run_simulation(&traces, &profile, &full_cfg).expect("full churn");

    let mut after_sys_cfg = base_cfg(64, 24.0);
    after_sys_cfg.cold_churn = ColdChurnConfig {
        rate: 0.15,
        scope: ColdChurnScope::AfterSystem,
        period_s: 12.0,
        salt_prefix: "testsys".to_string(),
    };
    let after_sys = run_simulation(&traces, &profile, &after_sys_cfg).expect("after-system churn");

    let full_cc = full
        .window
        .cold_churn
        .as_ref()
        .expect("cold_churn summary present");
    let sys_cc = after_sys
        .window
        .cold_churn
        .as_ref()
        .expect("after-system summary present");

    assert!(full_cc.cold_sessions_started > 0);
    assert!(full_cc.cold_turns_completed > 0);
    assert!(full_cc.warm_turns_completed > 0);
    assert!(
        full.window.uncached_tokens > warm_only.window.uncached_tokens,
        "full cold churn must raise window uncached tokens: full={} warm={}",
        full.window.uncached_tokens,
        warm_only.window.uncached_tokens
    );
    assert!(
        full.window.cached_pct < warm_only.window.cached_pct,
        "full cold churn must lower realized cached_pct: full={} warm={}",
        full.window.cached_pct,
        warm_only.window.cached_pct
    );
    assert!(
        full.window
            .usability
            .summary
            .ttft_ms_by_bucket
            .get("fully_cold")
            .is_some_and(|b| b.n > 0),
        "full cold churn must produce fully_cold turns inside the steady-state window"
    );
    // After-system churn still hits the 17,792-token shared head on turn 0, so
    // it preserves a higher cold-turn cache rate than full cold churn.
    assert!(
        sys_cc.cold_churn_cached_pct.unwrap_or(0.0) > full_cc.cold_churn_cached_pct.unwrap_or(0.0),
        "after-system cold churn should retain higher cached % than full cold churn: sys={:?} full={:?}",
        sys_cc.cold_churn_cached_pct,
        full_cc.cold_churn_cached_pct
    );
}

#[test]
fn c1024_and_c2048_hardware_profiles_resolve_and_validate_max_batch() {
    let p512 = HardwareProfile::dsv41_477b27bd_240w();
    let p1024 = HardwareProfile::from_name(C1024_240W_PROFILE).expect("c1024 profile");
    let p2048 = HardwareProfile::from_name(C2048_240W_PROFILE).expect("c2048 profile");
    assert_eq!(p1024.default_max_batch, 256);
    assert_eq!(p1024.cover_wide_batch(200, 256), 256);
    assert_eq!(p2048.default_max_batch, 512);
    assert_eq!(p2048.cover_wide_batch(400, 512), 512);

    assert!(validate_max_batch(&p512, 128).is_ok());
    assert!(validate_max_batch(&p512, 0).is_err());
    assert!(validate_max_batch(&p512, 512).is_err());
    assert!(validate_max_batch(&p1024, 256).is_ok());
    assert!(validate_max_batch(&p1024, 512).is_ok());
    assert!(validate_max_batch(&p1024, 513).is_err());
    assert!(validate_max_batch(&p2048, 512).is_ok());
    assert!(validate_max_batch(&p2048, 513).is_err());
}

#[test]
fn usability_window_row_json_matches_ladder_usability_schema_keys() {
    let wl = synthetic_workload(16, 2);
    let traces = prepare_workload(&wl, 1.0, false);
    let profile = HardwareProfile::dsv41_477b27bd_240w();
    let report = run_simulation(&traces, &profile, &base_cfg(16, 12.0)).expect("sim ok");
    let row = report
        .window
        .usability
        .windows
        .first()
        .expect("at least one window row");
    let val = serde_json::to_value(row).expect("serialize row");
    let obj = val.as_object().expect("row json object");
    for key in [
        "t_start_s",
        "t_end_s",
        "window_s",
        "turns_started",
        "turns_first_output",
        "turns_completed",
        "cold_churn_turns",
        "prefill_tokens",
        "prefill_tok_s",
        "gen_tokens",
        "gen_tok_s",
    ] {
        assert!(obj.contains_key(key), "missing required schema key {key}");
    }
    assert!(
        !obj.contains_key("duration_s"),
        "window row must use window_s, not duration_s"
    );
    assert!(row.window_s > 0.0);
    assert!(row.gen_tokens > 0);
}

#[test]
fn export1f_and_c2048_profiles_and_auto_scaling_policies_match_physics() {
    use crate::rank_group::RankWorld;
    use crate::serve::cache_boot::default_host_overflow_rows_for_batch;
    use crate::serve::kv_boot::auto_snapshot_rows_cap;

    // 1. Export 1f boot KV pool reproduces `c117176` (`313,412` fleet pages).
    let exp1f = HardwareProfile::from_name("dsv41-export1f-240w").expect("export1f profile");
    let exp1f_pages: Vec<usize> = (0..4)
        .map(|r| exp1f.rank_boot_capacity(r, true).0)
        .collect();
    assert_eq!(exp1f_pages, vec![78_344, 78_344, 78_362, 78_362]);
    assert_eq!(exp1f_pages.iter().sum::<usize>(), 313_412);

    // 2. Auto snapshot-row capping keeps `< 64/r` unchanged and caps `>= 64/r` to `1.5x batch_cap` (min +32).
    assert_eq!(auto_snapshot_rows_cap(1_024, 0, 128, Some(1), true), 192);
    assert_eq!(auto_snapshot_rows_cap(2_048, 0, 256, Some(1), true), 384);
    assert_eq!(auto_snapshot_rows_cap(1_826, 0, 512, Some(1), true), 768);
    assert_eq!(auto_snapshot_rows_cap(1_826, 256, 512, Some(1), true), 256);
    assert_eq!(auto_snapshot_rows_cap(1_826, 0, 512, None, true), 0);
    assert_eq!(auto_snapshot_rows_cap(1_826, 0, 512, Some(1), false), 0);

    // 3. Host overflow rows and router prefix directory scale cleanly at C1024 and C2048.
    assert_eq!(default_host_overflow_rows_for_batch(128), 2_560);
    assert_eq!(default_host_overflow_rows_for_batch(256), 4_096);
    assert_eq!(default_host_overflow_rows_for_batch(512), 8_192);
    assert_eq!(RankWorld::dp_ep_router_directory_capacity(4, 128), 16_384);
    assert_eq!(RankWorld::dp_ep_router_directory_capacity(4, 256), 65_536);
    assert_eq!(RankWorld::dp_ep_router_directory_capacity(4, 512), 131_072);

    // 4. C2048 profile resolves and shallow drafts / narrow=0 reclaim KV pages monotonically.
    let c2048 = HardwareProfile::from_name("dsv41-c2048-240w").expect("c2048 profile");
    let kv_uncapped = c2048
        .rank_boot_capacity_for(0, 512, 1_826, true, 7, true, false)
        .0;
    let kv_cap128_d7 = c2048
        .rank_boot_capacity_for(0, 512, 128, true, 7, true, false)
        .0;
    let kv_cap128_d3 = c2048
        .rank_boot_capacity_for(0, 512, 128, true, 3, true, false)
        .0;
    let kv_cap128_d3_nonarrow = c2048
        .rank_boot_capacity_for(0, 512, 128, true, 3, false, false)
        .0;
    assert!(kv_uncapped < kv_cap128_d7);
    assert!(kv_cap128_d7 < kv_cap128_d3);
    assert!(kv_cap128_d3 < kv_cap128_d3_nonarrow);
    assert_eq!(
        c2048.wide_verify_packeds_for(512, 2_048, 3),
        vec![768, 1_024, 1_536, 2_048]
    );
    assert_eq!(
        c2048.wide_verify_packeds_for(512, 4_096, 7),
        vec![768, 1_024, 1_536, 2_048, 3_072, 4_096]
    );
}

#[test]
fn c2048_profile_runs_shallow_drafts_and_width_one_cleanly() {
    let wl = synthetic_workload(16, 2);
    let traces = prepare_workload(&wl, 1.0, false);
    let profile = HardwareProfile::dsv41_c2048_240w();

    let mut d3_cfg = base_cfg(16, 2.0);
    d3_cfg.policy.max_batch = 512;
    d3_cfg.policy.spec_token_capacity = 2_048;
    d3_cfg.policy.split_drafts = 3;
    d3_cfg.policy.has_narrow_catalog = false;
    d3_cfg.policy.dual_mode = false;
    let d3 = run_simulation(&traces, &profile, &d3_cfg).expect("c2048 d=3 sim");
    assert!(d3.window.output_tok_s > 0.0);
    assert!(
        d3.window.shape_counts.keys().any(|k| k.contains("w4p")),
        "d=3 must schedule w4 split-verify shapes: {:?}",
        d3.window.shape_counts
    );

    let mut w1_cfg = d3_cfg;
    w1_cfg.policy.split_drafts = 0;
    let w1 = run_simulation(&traces, &profile, &w1_cfg).expect("c2048 w=1 sim");
    assert!(w1.window.output_tok_s > 0.0);
    assert!(
        w1.window.shape_counts.keys().any(|k| k.contains("w1p")),
        "d=0 must schedule w1 shapes: {:?}",
        w1.window.shape_counts
    );
}

fn coding_decode_workload(n_traces: usize, output_tokens: usize) -> SimWorkload {
    let mut traces = Vec::with_capacity(n_traces);
    for idx in 0..n_traces {
        let mut turns = Vec::with_capacity(4);
        for t in 0..4 {
            turns.push(SimTurn {
                turn_index: t,
                prompt_tokens: 4_096 + t * 512,
                output_tokens,
                max_tokens: 8_192,
                think_ms: 0.0,
                own_reply_match: false,
            });
        }
        traces.push(SimTrace {
            id: format!("code-{idx:04}"),
            source_session: format!("code-{idx:04}"),
            replica_index: 0,
            shared_head: true,
            session_boundary: 3_840,
            has_tools: true,
            shared_prefix_key: None,
            shared_prefix_tokens: 0,
            turns,
        });
    }
    SimWorkload {
        page_tokens: 128,
        shared_head_tokens: 3_840,
        traces,
    }
}

#[test]
fn sa_extension_validation_rejects_invalid_flags() {
    use super::engine::{run_simulation_with_extra, SimExtraConfig};
    use super::rank::SimFidelityOpts;

    let mut bad_depth = SimFidelityOpts::main_default();
    bad_depth.sa_extension_depth = 11;
    assert!(bad_depth.validate().is_err());

    let mut bad_trig = SimFidelityOpts::main_default();
    bad_trig.sa_trigger_prob = 1.2;
    assert!(bad_trig.validate().is_err());

    let mut bad_haz = SimFidelityOpts::main_default();
    bad_haz.sa_hazard = 0.999;
    assert!(bad_haz.validate().is_err());

    let wl = coding_decode_workload(4, 64);
    let traces = prepare_workload(&wl, 1.0, false);
    let profile = HardwareProfile::dsv41_export1f_450w();
    let mut cfg = base_cfg(4, 1.0);
    cfg.policy.split_drafts = 0;
    let mut extra = SimExtraConfig::main_default();
    extra.fidelity.sa_extension_depth = 4;
    assert!(
        run_simulation_with_extra(&traces, &profile, &cfg, &extra).is_err(),
        "sa_extension_depth > 0 with split_drafts == 0 must fail closed"
    );

    // Fail closed when split_drafts + sa_extension_depth > 15 (width > 16).
    let mut cfg_over = base_cfg(4, 1.0);
    cfg_over.policy.split_drafts = 7;
    let mut extra_over = SimExtraConfig::main_default();
    extra_over.fidelity.sa_extension_depth = 10;
    assert!(
        run_simulation_with_extra(&traces, &profile, &cfg_over, &extra_over).is_err(),
        "split_drafts(7) + sa_extension_depth(10) > 15 must fail closed"
    );

    // sa_step_hazard honors the full validated 0.0..=0.995 range (no 0.05 floor).
    assert_eq!(super::timing::sa_step_hazard(0.0, 0), 0.0);
    assert_eq!(super::timing::sa_step_hazard(0.0, 5), 0.0);
    assert!((super::timing::sa_step_hazard(0.02, 0) - 0.02).abs() < 1e-12);
    assert!((super::timing::sa_step_hazard(0.02, 5) - 0.019).abs() < 1e-12);
}

#[test]
fn legacy_step_report_honors_sa_extension_depth() {
    use super::rank::{SimFidelityOpts, SimRank};

    let wl = coding_decode_workload(4, 64);
    let traces = prepare_workload(&wl, 1.0, false);
    let profile = HardwareProfile::dsv41_export1f_450w();
    let mut cfg = base_cfg(4, 1.0);
    cfg.policy.split_drafts = 5;
    cfg.policy.split_spec = true;

    let mut legacy_sa = SimFidelityOpts::legacy_pinned();
    legacy_sa.sa_extension_depth = 10;
    assert!(
        !legacy_sa.any_prefill_fidelity(),
        "legacy prefill flags stay off when only SA is enabled"
    );

    let mut rank = SimRank::new(0, &profile, &cfg.policy, &legacy_sa).expect("rank");
    rank.deferred_joins.push_back(super::rank::SimDeferredJoin {
        client_lane: 0,
        trace_idx: 0,
        turn_index: 0,
        is_opening_turn: true,
        cold_churn: false,
        arrived_us: 0,
        head_key: None,
    });
    rank.admit_deferred(&traces, 0, &cfg.policy);
    rank.lanes[0].decode_ready = true;
    rank.lanes[0].prefill_done = rank.lanes[0].prompt_len;

    let rep = rank.build_step_report(0, 0, &profile, &cfg.policy, &legacy_sa, 0, 0, 0, 0, 0, None);
    assert_eq!(rep.spec_width, 16);
    assert_eq!(rep.split_bounds_shape, Some((16, 1)));
    assert_eq!(
        rep.spec_graph.as_deref(),
        Some("packed-verify1x16-drafts5-tokens16")
    );
}

#[test]
fn hybrid_sa_causal_allocator_enforces_prefix_and_budget_invariants() {
    use super::timing::allocate_hybrid_sa_rows;

    let confs = [[0.96f32; 7], [0.40f32; 7]];
    let ceilings = [16usize, 16];
    let triggers = [true, true];
    let (dspark_rows, sa_rows) =
        allocate_hybrid_sa_rows(&confs, &ceilings, &triggers, 5, 10, 0.88, 12);
    let total: usize = dspark_rows.iter().zip(&sa_rows).map(|(&d, &s)| d + s).sum();
    assert!(
        total <= 12,
        "allocated rows {total} must not exceed packed budget 12"
    );
    // High-confidence lane 0 wins all 5 DSpark drafts (6 rows) and gets SA tail rows;
    // low-confidence lane 1 does not win full DSpark prefix so gets 0 SA rows.
    assert_eq!(dspark_rows[0], 6);
    assert!(
        sa_rows[0] >= 4,
        "expected high-conf lane 0 to receive SA rows, got {}",
        sa_rows[0]
    );
    assert!(dspark_rows[1] < 6);
    assert_eq!(
        sa_rows[1], 0,
        "lane without full DSpark prefix must never get SA rows"
    );
}

#[test]
fn hybrid_sa_and_narrow_tree_zero_vram_delta_and_improve_calibrated_decode() {
    use super::engine::{run_simulation_with_extra, SimExtraConfig};

    let wl = coding_decode_workload(64, 384);
    let traces = prepare_workload(&wl, 1.0, false);
    let profile = HardwareProfile::dsv41_export1f_450w();

    for &(conc, max_b, tok_cap) in &[(1usize, 128usize, 1_024usize), (64, 128, 1_024)] {
        let mut cfg = base_cfg(conc, 4.0);
        cfg.run_warm = false;
        cfg.policy.max_batch = max_b;
        cfg.policy.spec_token_capacity = tok_cap;
        cfg.policy.split_drafts = 5;

        let base_extra = SimExtraConfig::main_default();
        let mut hybrid_extra = SimExtraConfig::main_default();
        hybrid_extra.fidelity.sa_extension_depth = 10;
        hybrid_extra.fidelity.sa_trigger_prob = 0.65;
        hybrid_extra.fidelity.sa_hazard = 0.88;
        hybrid_extra.fidelity.narrow_tree_verify = true;

        let base_rep =
            run_simulation_with_extra(&traces, &profile, &cfg, &base_extra).expect("baseline sim");
        let hyb_rep =
            run_simulation_with_extra(&traces, &profile, &cfg, &hybrid_extra).expect("hybrid sim");

        // The simulator models the recipes#197/#201 zero-DraftProbs point-mass SA
        // contract by reserving 0 additional KV/state pages in `SimRank::new`.
        assert_eq!(
            base_rep.window.kv_capacity_pages, hyb_rep.window.kv_capacity_pages,
            "simulated KV page capacity must remain unchanged with SA enabled at C{conc}"
        );
        assert!(
            hyb_rep.window.output_tok_s > base_rep.window.output_tok_s * 1.10,
            "expected >= +10% calibrated decode speedup at C{conc}: base={:.1} tok/s hybrid={:.1} tok/s",
            base_rep.window.output_tok_s,
            hyb_rep.window.output_tok_s,
        );
    }

    // Compute-bound C256 check: keeping packed ceiling at batch*(D+1) ensures SA tails
    // outbid low-confidence DSpark drafts inside the same compute budget with zero regression.
    let mut cfg256 = base_cfg(256, 4.0);
    cfg256.run_warm = false;
    cfg256.policy.max_batch = 128;
    cfg256.policy.spec_token_capacity = 1_024;
    cfg256.policy.split_drafts = 5;
    let base_extra = SimExtraConfig::main_default();
    let mut hybrid_extra = SimExtraConfig::main_default();
    hybrid_extra.fidelity.sa_extension_depth = 10;
    hybrid_extra.fidelity.sa_trigger_prob = 0.65;
    hybrid_extra.fidelity.sa_hazard = 0.88;
    let base_256 =
        run_simulation_with_extra(&traces, &profile, &cfg256, &base_extra).expect("c256 base");
    let hyb_256 =
        run_simulation_with_extra(&traces, &profile, &cfg256, &hybrid_extra).expect("c256 hyb");
    assert_eq!(
        base_256.window.kv_capacity_pages,
        hyb_256.window.kv_capacity_pages
    );
    assert!(
        hyb_256.window.output_tok_s >= base_256.window.output_tok_s,
        "compute-bound C256 must stay non-regressive under dual-regime SA cap: base={:.1} hybrid={:.1}",
        base_256.window.output_tok_s,
        hyb_256.window.output_tok_s,
    );
}

#[test]
#[ignore = "calibrated 4x RTX PRO 6000 C1..C1024 A/B sweep; run with --release --ignored --nocapture"]
fn bench_trace_sim_hybrid_sa_and_narrow_tree_ab() {
    use super::engine::{run_simulation_with_extra, SimExtraConfig};

    let wl = coding_decode_workload(1_024, 512);
    let traces = prepare_workload(&wl, 1.0, false);
    let p450 = HardwareProfile::dsv41_export1f_450w();
    let p2048 = HardwareProfile::dsv41_c2048_450w();

    println!(
        "\n| Rung | Mode | Base D=5 tok/s | Hybrid SA(50%) tok/s | Hybrid SA(50%)+Tree tok/s | Code-Burst SA(75%)+Tree tok/s | KV VRAM delta |"
    );
    println!("|---|---|---:|---:|---:|---:|---|");
    for &(conc, use_c2048) in &[
        (1usize, false),
        (4, false),
        (16, false),
        (64, false),
        (256, false),
        (1_024, true),
    ] {
        let profile = if use_c2048 { &p2048 } else { &p450 };
        let mut cfg = base_cfg(conc, 15.0);
        cfg.run_warm = false;
        cfg.policy.max_batch = if use_c2048 { 256 } else { 128 };
        cfg.policy.spec_token_capacity = if use_c2048 { 2_048 } else { 1_024 };
        cfg.policy.split_drafts = 5;

        let base_ex = SimExtraConfig::main_default();
        let mut sa50 = SimExtraConfig::main_default();
        sa50.fidelity.sa_extension_depth = 10;
        sa50.fidelity.sa_trigger_prob = 0.50;
        sa50.fidelity.sa_hazard = 0.86;

        let mut sa50_tree = sa50;
        sa50_tree.fidelity.narrow_tree_verify = true;

        let mut sa75_tree = sa50_tree;
        sa75_tree.fidelity.sa_trigger_prob = 0.75;
        sa75_tree.fidelity.sa_hazard = 0.90;

        let r_base = run_simulation_with_extra(&traces, profile, &cfg, &base_ex).unwrap();
        let r_sa50 = run_simulation_with_extra(&traces, profile, &cfg, &sa50).unwrap();
        let r_tree = run_simulation_with_extra(&traces, profile, &cfg, &sa50_tree).unwrap();
        let r_burst = run_simulation_with_extra(&traces, profile, &cfg, &sa75_tree).unwrap();
        assert_eq!(
            r_base.window.kv_capacity_pages,
            r_burst.window.kv_capacity_pages
        );

        let mode = if conc <= 32 { "Narrow TP4" } else { "Wide DP4" };
        let b = r_base.window.output_tok_s;
        let tok_r = |w: &super::metrics::WindowSummary| -> f64 {
            if w.tokens_per_lane_round > 0.0 {
                w.tokens_per_lane_round
            } else {
                let narrow_rounds: u64 = w
                    .shape_counts
                    .iter()
                    .filter(|(k, _)| k.starts_with("narrow"))
                    .map(|(_, &v)| v)
                    .sum();
                if narrow_rounds > 0 {
                    (w.window_output_tokens as f64) / ((narrow_rounds as f64) * (conc as f64))
                } else {
                    0.0
                }
            }
        };
        println!(
            "| C{conc} | {mode} | {:.1} ({:.2} tok/r) | {:.1} ({:+.1}%, {:.2} tok/r) | {:.1} ({:+.1}%, {:.2} tok/r) | {:.1} ({:+.1}%, {:.2} tok/r) | 0 B |",
            b,
            tok_r(&r_base.window),
            r_sa50.window.output_tok_s,
            100.0 * (r_sa50.window.output_tok_s / b - 1.0),
            tok_r(&r_sa50.window),
            r_tree.window.output_tok_s,
            100.0 * (r_tree.window.output_tok_s / b - 1.0),
            tok_r(&r_tree.window),
            r_burst.window.output_tok_s,
            100.0 * (r_burst.window.output_tok_s / b - 1.0),
            tok_r(&r_burst.window),
        );
    }
}
