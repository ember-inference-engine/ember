use std::collections::BTreeSet;
use std::path::Path;

use super::engine::{
    publish_router_kv_headroom, run_simulation_with_extra, SimExtraConfig, SimRunConfig,
};
use super::input::{
    expand_working_set_traces, prepare_workload, PreparedTrace, SimTrace, SimTurn, SimWorkload,
};
use super::rank::{SimFidelityOpts, SimPolicyOpts, SimRank};
use super::timing::{
    HardwareProfile, C1024_240W_PROFILE, C2048_240W_PROFILE, KNOWN_HARDWARE_PROFILES,
    LEGACY_POST_GRAPH_MARGIN, VMM_PLANE_GRANULE_MARGIN,
};
use super::usability::{
    compute_interval_occupancy, itl_step_percentiles, ColdChurnConfig, ColdChurnScope,
    UsabilityConfig,
};
use super::validate_working_set_sessions;

fn mixed_agent_workload(
    n_traces: usize,
    turns_per_trace: usize,
    suffix_step: usize,
) -> SimWorkload {
    let mut traces = Vec::with_capacity(n_traces);
    for idx in 0..n_traces {
        let mut turns = Vec::with_capacity(turns_per_trace);
        for t in 0..turns_per_trace {
            turns.push(SimTurn {
                turn_index: t,
                prompt_tokens: 17_950 + t * suffix_step,
                output_tokens: 48 + (idx + t) % 24,
                max_tokens: 8_192,
                think_ms: if t == 0 { 0.0 } else { 5.0 },
                own_reply_match: false,
            });
        }
        traces.push(SimTrace {
            id: format!("ut-{idx:03}"),
            source_session: format!("ut-{idx:03}"),
            replica_index: 0,
            shared_head: true,
            session_boundary: 17_792,
            has_tools: true,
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

fn default_cfg(concurrency: usize, window_seconds: f64) -> SimRunConfig {
    SimRunConfig {
        concurrency,
        window_seconds,
        run_warm: true,
        output_scale: 1.0,
        seed: 0,
        policy: SimPolicyOpts::default(),
        usability: UsabilityConfig::default(),
        cold_churn: ColdChurnConfig::default(),
    }
}

/// Extract top-level quoted dictionary keys from a Python dict literal block
/// inside `ladder_usability.py` between `start_marker` and `end_marker`,
/// ignoring keys inside nested `{ ... }` literals.
fn extract_py_dict_keys(src: &str, start_marker: &str, end_marker: &str) -> BTreeSet<String> {
    let start = src
        .find(start_marker)
        .unwrap_or_else(|| panic!("missing marker {start_marker:?} in ladder_usability.py"));
    let tail = &src[start + start_marker.len()..];
    let end = tail
        .find(end_marker)
        .unwrap_or_else(|| panic!("missing end marker {end_marker:?} after {start_marker:?}"));
    let block = &tail[..end];
    let mut keys = BTreeSet::new();
    let mut depth: i32 = 0;
    for line in block.lines() {
        let trimmed = line.trim();
        let leading_closes = trimmed.chars().take_while(|&c| c == '}').count() as i32;
        let line_depth = depth - leading_closes;
        if line_depth == 0 {
            if let Some(rest) = trimmed.strip_prefix('"') {
                if let Some(q_end) = rest.find("\":") {
                    let key = &rest[..q_end];
                    if !key.is_empty() && key.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
                    {
                        keys.insert(key.to_string());
                    }
                }
            }
        }
        let opens = trimmed.chars().filter(|&c| c == '{').count() as i32;
        let closes = trimmed.chars().filter(|&c| c == '}').count() as i32;
        depth += opens - closes;
    }
    keys
}

#[test]
fn usability_json_matches_ladder_usability_py_reference_schema() {
    let py_path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/agent-replay/ladder_usability.py");
    let py_src = std::fs::read_to_string(&py_path)
        .unwrap_or_else(|e| panic!("failed reading {}: {e}", py_path.display()));

    let ref_row_keys = extract_py_dict_keys(&py_src, "row: dict[str, Any] = {", "\n    }");
    let ref_summary_keys = extract_py_dict_keys(&py_src, "summary = {", "\n    }");
    let ref_top_keys = extract_py_dict_keys(&py_src, "out: dict[str, Any] = {", "\n    }");
    let ref_churn_stats_keys = extract_py_dict_keys(
        &py_src,
        "def stats(self) -> dict[str, Any]:\n        with self._lock:\n            return {",
        "\n            }",
    );
    let ref_churn_update_keys = extract_py_dict_keys(&py_src, "out.update({", "\n    })");

    assert!(ref_row_keys.contains("window_s"));
    assert!(ref_row_keys.contains("turns_failed"));
    assert!(ref_summary_keys.contains("windows"));
    assert!(ref_summary_keys.contains("peak_evictions_per_min"));
    assert!(ref_top_keys.contains("bucket_edges"));
    assert!(ref_churn_stats_keys.contains("rate"));
    assert!(ref_churn_stats_keys.contains("rotations_granted"));
    assert!(ref_churn_update_keys.contains("turns_completed"));
    assert!(ref_churn_update_keys.contains("cold_churn_turn0_ttft_ms"));

    let wl = mixed_agent_workload(32, 3, 512);
    let traces = prepare_workload(&wl, 1.0, false);
    let profile = HardwareProfile::dsv41_477b27bd_240w();
    let mut cfg = default_cfg(32, 20.0);
    cfg.usability = UsabilityConfig {
        window_s: 10.0,
        step_s: 10.0,
    };
    cfg.cold_churn = ColdChurnConfig {
        rate: 0.20,
        scope: ColdChurnScope::Full,
        period_s: 10.0,
        salt_prefix: "schema".to_string(),
    };

    let rep = run_simulation_with_extra(&traces, &profile, &cfg, &SimExtraConfig::main_default())
        .expect("schema parity sim");
    let val = serde_json::to_value(&rep).expect("serialize report");

    let usability_obj = val["window"]["usability"]
        .as_object()
        .expect("window.usability object");
    for key in &ref_top_keys {
        assert!(
            usability_obj.contains_key(key),
            "window.usability missing ladder_usability.py top-level key {key:?}"
        );
    }
    let sim_only_top: BTreeSet<&str> = ["snapshot_backing_mode"].into_iter().collect();
    assert!(
        sim_only_top.iter().all(|k| !ref_top_keys.contains(*k)),
        "sim_only_top overlaps ladder_usability.py ref_top_keys: {:?}",
        sim_only_top
            .iter()
            .filter(|k| ref_top_keys.contains(**k))
            .collect::<Vec<_>>()
    );
    for key in usability_obj.keys() {
        assert!(
            ref_top_keys.contains(key) || sim_only_top.contains(key.as_str()),
            "window.usability has unexpected non-Python top-level key {key:?}"
        );
    }
    assert_eq!(usability_obj["pass"], "measured");
    assert_eq!(usability_obj["concurrency"], 32);
    assert_eq!(val["warm"]["usability"]["pass"], "warm");

    // Live-HTTP-scrape-only keys that only exist when scraping an external `/metrics` endpoint.
    let live_http_only: BTreeSet<&str> = [
        "server_itl_ms",
        "server_active_decode_lanes",
        "server_queued_prefill_lanes",
        "server_active_requests",
        "server_queue_depth",
    ]
    .into_iter()
    .collect();
    for key in &live_http_only {
        assert!(
            ref_row_keys.contains(*key) || ref_summary_keys.contains(*key),
            "live_http_only entry {key:?} no longer exists in ladder_usability.py"
        );
    }

    let row_obj = usability_obj["windows"]
        .as_array()
        .and_then(|arr| arr.first())
        .and_then(|v| v.as_object())
        .expect("first window row object");
    for key in &ref_row_keys {
        if live_http_only.contains(key.as_str()) {
            continue;
        }
        assert!(
            row_obj.contains_key(key),
            "window row missing ladder_usability.py key {key:?}"
        );
    }
    let sim_only_row: BTreeSet<&str> =
        ["prompt_tokens", "cached_tokens", "dedicated_snapshot_rows"]
            .into_iter()
            .collect();
    assert!(
        sim_only_row.iter().all(|k| !ref_row_keys.contains(*k)),
        "sim_only_row overlaps ladder_usability.py ref_row_keys: {:?}",
        sim_only_row
            .iter()
            .filter(|k| ref_row_keys.contains(**k))
            .collect::<Vec<_>>()
    );
    for key in row_obj.keys() {
        assert!(
            ref_row_keys.contains(key) || sim_only_row.contains(key.as_str()),
            "window row has unexpected non-Python key {key:?}"
        );
    }
    let expected_pct_keys = BTreeSet::from(["n", "p50", "p95", "p99", "max"]);
    for sub in ["itl_ms", "tpot_ms"] {
        let obj = row_obj[sub]
            .as_object()
            .unwrap_or_else(|| panic!("window row {sub} must be an object"));
        let sub_keys: BTreeSet<&str> = obj.keys().map(String::as_str).collect();
        assert_eq!(sub_keys, expected_pct_keys, "window row {sub} keys");
    }
    for occ in ["active_decode_lanes", "queued_prefill_lanes"] {
        let keys: BTreeSet<&str> = row_obj[occ]
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(keys, BTreeSet::from(["mean", "peak"]), "row.{occ} keys");
    }
    assert_eq!(
        row_obj["free_kv_pages"]
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect::<BTreeSet<_>>(),
        BTreeSet::from(["last", "mean", "min"]),
        "row.free_kv_pages keys"
    );
    // Unmodeled NVMe/disk and separate parked-record tiers must remain None (`null`),
    // never synthetic zeros or duplicated memory-record gauges (`#2192 rev=8488` Note 5).
    for unmodeled in [
        "host_cache_disk_records",
        "host_cache_disk_bytes",
        "host_cache_parked_records",
    ] {
        let g = row_obj[unmodeled].as_object().unwrap();
        assert!(
            g["mean"].is_null() && g["max"].is_null() && g["last"].is_null(),
            "row.{unmodeled} must be null"
        );
    }

    let summary_obj = usability_obj["summary"]
        .as_object()
        .expect("usability summary object");
    for key in &ref_summary_keys {
        if live_http_only.contains(key.as_str()) {
            continue;
        }
        assert!(
            summary_obj.contains_key(key),
            "usability.summary missing ladder_usability.py key {key:?}"
        );
    }
    let sim_only_summary: BTreeSet<&str> = [
        "peak_prefill_tok_s",
        "peak_gen_tok_s",
        "worst_ttft_p95_ms",
        "worst_ttft_p99_ms",
        "worst_itl_p95_ms",
        "max_dedicated_snapshot_rows",
    ]
    .into_iter()
    .collect();
    assert!(
        sim_only_summary
            .iter()
            .all(|k| !ref_summary_keys.contains(*k)),
        "sim_only_summary overlaps ladder_usability.py ref_summary_keys: {:?}",
        sim_only_summary
            .iter()
            .filter(|k| ref_summary_keys.contains(**k))
            .collect::<Vec<_>>()
    );
    assert!(
        ref_summary_keys.contains("max_host_cache_bytes_in_mb_s")
            && ref_summary_keys.contains("max_host_cache_bytes_out_mb_s"),
        "expected lockstep max_host_cache_bytes_{{in,out}}_mb_s keys in ladder_usability.py"
    );
    assert!(summary_obj.contains_key("max_host_cache_bytes_in_mb_s"));
    assert!(summary_obj.contains_key("max_host_cache_bytes_out_mb_s"));
    for key in summary_obj.keys() {
        assert!(
            ref_summary_keys.contains(key) || sim_only_summary.contains(key.as_str()),
            "usability.summary has unexpected non-Python key {key:?}"
        );
    }
    assert!(summary_obj["max_host_cache_disk_records"].is_null());
    assert!(summary_obj["max_host_cache_disk_bytes"].is_null());
    assert!(summary_obj["max_host_cache_parked_records"].is_null());

    let expected_ttft_buckets = BTreeSet::from([
        "all",
        "fully_cold",
        "cold_churn_turn0",
        "<=128",
        "129-512",
        "513-2048",
        "2049-4096",
        "4097-32768",
        ">32768",
    ]);
    // Rust `LatencyPercentiles` adds `"max"` alongside Python's `{n, p50, p95, p99}`.
    for (scope, container) in [("row", row_obj), ("summary", summary_obj)] {
        let buckets_obj = container["ttft_ms_by_bucket"]
            .as_object()
            .expect("ttft_ms_by_bucket object");
        let actual_buckets: BTreeSet<&str> = buckets_obj.keys().map(String::as_str).collect();
        assert_eq!(
            actual_buckets, expected_ttft_buckets,
            "{scope} ttft_ms_by_bucket keys"
        );
        for (bname, bval) in buckets_obj {
            let bkeys: BTreeSet<&str> = bval
                .as_object()
                .unwrap()
                .keys()
                .map(String::as_str)
                .collect();
            assert_eq!(
                bkeys, expected_pct_keys,
                "{scope}.ttft_ms_by_bucket.{bname} keys"
            );
        }
    }

    let churn_obj = val["window"]["cold_churn"]
        .as_object()
        .expect("window.cold_churn object");
    let ref_churn_all: BTreeSet<String> = ref_churn_stats_keys
        .union(&ref_churn_update_keys)
        .cloned()
        .collect();
    let actual_churn_all: BTreeSet<String> = churn_obj.keys().cloned().collect();
    assert_eq!(
        actual_churn_all, ref_churn_all,
        "window.cold_churn must have exact bidirectional key parity with ladder_usability.py"
    );
    for block in [
        "cold_churn_ttft_ms",
        "cold_churn_turn0_ttft_ms",
        "warm_ttft_ms",
    ] {
        let bkeys: BTreeSet<&str> = churn_obj[block]
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(bkeys, expected_pct_keys, "cold_churn.{block} keys");
    }
    assert!(
        !churn_obj.contains_key("cold_turns_completed"),
        "cold_churn JSON must serialize `turns_completed` matching ladder_usability.py"
    );
}

#[test]
fn interval_occupancy_sweep_line_matches_exact_analytical_mean_and_peak() {
    // Back-to-back handoff on one lane: [0, 10) then [10, 20) must have peak == 1, mean == 1.0.
    let handoff = compute_interval_occupancy(&[(0.0, 10.0), (10.0, 20.0)], 0.0, 20.0);
    assert_eq!(handoff.peak, 1);
    assert!((handoff.mean - 1.0).abs() < 1e-6);

    // Three overlapping turns over [0, 60): [0, 30), [10, 40), [20, 50)
    // Total area = 30 + 30 + 30 = 90 -> mean = 90 / 60 = 1.5, peak = 3 on [20, 30).
    let overlap = vec![(0.0, 30.0), (10.0, 40.0), (20.0, 50.0)];
    let full = compute_interval_occupancy(&overlap, 0.0, 60.0);
    assert_eq!(full.peak, 3);
    assert!((full.mean - 1.5).abs() < 1e-6);

    // Clipped sub-window [15, 35) (dt=20):
    // [15,20): 2 active (10), [20,30): 3 active (30), [30,35): 2 active (10) -> area=50 -> mean=2.5, peak=3.
    let clipped = compute_interval_occupancy(&overlap, 15.0, 35.0);
    assert_eq!(clipped.peak, 3);
    assert!((clipped.mean - 2.5).abs() < 1e-6);
}

#[test]
fn itl_step_percentiles_counts_intervals_not_generated_tokens() {
    // 2 intervals at 100 ms and 3 intervals at 200 ms -> n == 5 (not token weights).
    let mut samples = vec![(200_000, 3), (100_000, 2)];
    let pct = itl_step_percentiles(&mut samples);
    assert_eq!(pct.n, 5);
    assert_eq!(pct.p50, Some(200.0));
    assert_eq!(pct.max, Some(200.0));

    // End-to-end speculative run emits >2 tokens/round, so ITL interval count `n`
    // must be strictly less than total generated window tokens.
    let wl = mixed_agent_workload(16, 2, 256);
    let traces = prepare_workload(&wl, 1.0, false);
    let profile = HardwareProfile::dsv41_477b27bd_240w();
    let rep = run_simulation_with_extra(
        &traces,
        &profile,
        &default_cfg(16, 8.0),
        &SimExtraConfig::main_default(),
    )
    .expect("itl sim");
    let itl_n = rep.window.usability.summary.itl_ms.n as u64;
    assert!(itl_n > 0);
    assert!(
        itl_n < rep.window.window_output_tokens,
        "itl_ms.n ({itl_n}) must count decode intervals, not generated tokens ({})",
        rep.window.window_output_tokens
    );
}

#[test]
fn dedicated_vs_aliased_snapshot_backing_pages_both_report_real_gauges() {
    let wl = mixed_agent_workload(24, 2, 256);
    let traces = prepare_workload(&wl, 1.0, false);
    let profile = HardwareProfile::dsv41_477b27bd_240w();
    let cfg = default_cfg(24, 6.0);

    let ded = run_simulation_with_extra(&traces, &profile, &cfg, &SimExtraConfig::main_default())
        .expect("dedicated sim");
    assert_eq!(ded.window.usability.snapshot_backing_mode, "dedicated");
    assert_eq!(
        ded.window.usability.summary.max_snapshot_backing_pages,
        Some(0)
    );
    assert!(
        ded.window
            .usability
            .summary
            .max_dedicated_snapshot_rows
            .unwrap_or(0)
            > 0,
        "dedicated paged boot must report non-zero live dedicated snapshot rows"
    );
    assert!(ded.window.dedicated_snapshot_rows_at_deadline > 0);

    let mut aliased_extra = SimExtraConfig::main_default();
    aliased_extra.fidelity.aliased_snapshots = true;
    let aliased =
        run_simulation_with_extra(&traces, &profile, &cfg, &aliased_extra).expect("aliased sim");
    assert_eq!(aliased.window.usability.snapshot_backing_mode, "aliased");
    let backing = aliased
        .window
        .usability
        .summary
        .max_snapshot_backing_pages
        .unwrap_or(0);
    let pages_per_row = profile.row_bytes.div_ceil(profile.page_bytes);
    assert!(
        backing >= pages_per_row,
        "aliased mode must report real non-zero snapshot_backing_pages (got {backing}, pages_per_row={pages_per_row})"
    );
    assert_eq!(
        backing % pages_per_row,
        0,
        "disjoint aliased snapshot backing pages ({backing}) must be a multiple of pages_per_row ({pages_per_row})"
    );
}

#[test]
fn c1024_and_c2048_export1f_boot_kv_capacities_are_pinned() {
    let p1024 = HardwareProfile::from_name(C1024_240W_PROFILE).expect("c1024 profile");
    let p2048 = HardwareProfile::from_name(C2048_240W_PROFILE).expect("c2048 profile");

    // Pin exact Export-1f-derived per-rank KV pool capacities under auto-cap (`512` at C1024, `768` at C2048).
    let c1024_auto: Vec<usize> = (0..4)
        .map(|r| {
            p1024
                .rank_boot_capacity_for(r, 256, 512, true, 7, true, false)
                .0
        })
        .collect();
    let c2048_auto: Vec<usize> = (0..4)
        .map(|r| {
            p2048
                .rank_boot_capacity_for(r, 512, 768, true, 7, true, false)
                .0
        })
        .collect();
    let c2048_snap512: Vec<usize> = (0..4)
        .map(|r| {
            p2048
                .rank_boot_capacity_for(r, 512, 512, true, 7, true, false)
                .0
        })
        .collect();

    assert_eq!(c1024_auto, vec![83_267, 83_267, 83_285, 83_285]);
    assert_eq!(c1024_auto.iter().sum::<usize>(), 333_104);
    assert_eq!(c2048_auto, vec![59_050, 59_050, 59_068, 59_068]);
    assert_eq!(c2048_auto.iter().sum::<usize>(), 236_236);
    assert!(
        c2048_snap512.iter().sum::<usize>() > c2048_auto.iter().sum::<usize>(),
        "capping C2048 snapshots 768 -> 512 must reclaim GPU KV pages"
    );
}

#[test]
fn main_fidelity_exercises_encoder4096_hetero_split_and_wide_packed_prefill() {
    // 1. EncoderOnly prefill4096 (`#2182`) under churn backlog & HeteroSplit (`#2179`):
    let wl = mixed_agent_workload(64, 3, 512);
    let traces = prepare_workload(&wl, 1.0, false);
    let profile = HardwareProfile::dsv41_export1f_240w();
    let mut cfg = default_cfg(64, 24.0);
    cfg.policy.spec_token_capacity = 1_024;
    cfg.cold_churn = ColdChurnConfig {
        rate: 0.25,
        scope: ColdChurnScope::Full,
        period_s: 12.0,
        salt_prefix: "fid".to_string(),
    };

    let main_rep =
        run_simulation_with_extra(&traces, &profile, &cfg, &SimExtraConfig::main_default())
            .expect("main fidelity sim");
    let warm = main_rep.warm.as_ref().expect("warm summary");
    assert!(
        warm.encoder_4096_launches > 0 || main_rep.window.encoder_4096_launches > 0,
        "dual-cap #2182 must launch EncoderOnly prefill4096 under cold ramp / churn backlog"
    );
    assert!(
        main_rep.window.hetero_split_steps > 0,
        "mixed churn + active decode with #2179 must elect HeteroSplit steps (got hetero_steps={}, hetero_split_steps={})",
        main_rep.window.hetero_steps,
        main_rep.window.hetero_split_steps
    );

    // 2. Wide packed prefill (`recipes#159` + `#2187`) packs 512-token warm suffixes,
    //    whereas Export 1f `w=128` never launches wide packed shapes.
    let mut wide_extra = SimExtraConfig::main_default();
    wide_extra.fidelity.wide_packed_prefill = true;
    let wide_rep =
        run_simulation_with_extra(&traces, &profile, &cfg, &wide_extra).expect("wide packed sim");
    assert_eq!(
        main_rep.warm.as_ref().unwrap().wide_packed_prefill_launches,
        0
    );
    assert!(
        wide_rep.warm.as_ref().unwrap().wide_packed_prefill_launches > 0
            || wide_rep.window.wide_packed_prefill_launches > 0,
        "recipes#159 --wide-packed-prefill must pack 512-token multi-turn suffixes"
    );
}

#[test]
fn returning_user_working_set_and_host_kv_offload_recover_cache_hits_under_tight_kv() {
    // Each session shares the 17,792-token (139-page) system preamble and carries a
    // distinct 2,048-token (16-page) per-user conversation suffix growing by 512 tokens/turn.
    let mut base_wl = mixed_agent_workload(16, 3, 512);
    for trace in &mut base_wl.traces {
        for (t, turn) in trace.turns.iter_mut().enumerate() {
            turn.prompt_tokens = 17_792 + 2_048 + t * 512;
            turn.output_tokens = 32;
            turn.max_tokens = 256;
        }
    }
    let base_traces = prepare_workload(&base_wl, 1.0, false);

    // Verify expand_working_set_traces produces exact target distinct sessions
    // preserving shared head while salting per-user tails.
    let expanded = expand_working_set_traces(&base_traces, 48);
    let distinct: BTreeSet<&str> = expanded.iter().map(|t| t.source_session.as_str()).collect();
    assert_eq!(distinct.len(), 48);
    assert_eq!(
        expanded[0].full_tokens[..17_792],
        expanded[20].full_tokens[..17_792],
        "expanded returning-user sessions must share system preamble"
    );
    assert_ne!(
        expanded[0].full_tokens[17_792..19_840],
        expanded[20].full_tokens[17_792..19_840],
        "expanded returning-user sessions must have distinct conversation suffixes"
    );

    // Tight GPU KV pool: 24 active lanes (6/rank) cycling over 72 returning-user
    // sessions (18/rank). Active footprint fits comfortably (~139 shared + 6*20 = 259
    // pages/rank <= 340), while the full 18-session/rank working set (~139 + 18*20
    // = 499 pages/rank) exceeds 340 pages/rank, forcing real GPU KV evictions.
    let profile = HardwareProfile::dsv41_export1f_240w();
    let mut cfg = default_cfg(24, 18.0);
    cfg.policy.spec_token_capacity = 1_024;
    cfg.policy.kv_pages_override = Some(vec![340, 340, 340, 340]);

    let no_offload_extra = SimExtraConfig {
        fidelity: SimFidelityOpts {
            host_kv_gib: 0.0,
            ..SimFidelityOpts::main_default()
        },
        working_set_sessions: Some(72),
    };
    let offload_extra = SimExtraConfig {
        fidelity: SimFidelityOpts {
            host_kv_gib: 8.0,
            ..SimFidelityOpts::main_default()
        },
        working_set_sessions: Some(72),
    };

    let base = run_simulation_with_extra(&base_traces, &profile, &cfg, &no_offload_extra)
        .expect("tight returning-user without offload");
    let off = run_simulation_with_extra(&base_traces, &profile, &cfg, &offload_extra)
        .expect("tight returning-user with host-KV offload");

    assert_eq!(base.window.host_kv_restores, 0);
    assert!(
        off.warm.as_ref().unwrap().host_kv_parks > 0 || off.window.host_kv_parks > 0,
        "tight GPU KV evictions must park evicted checkpoints into host DRAM"
    );
    assert!(
        off.window.host_kv_restores > 0 && off.window.host_kv_pages_restored > 0,
        "returning users must restore evicted KV pages from host DRAM (restores={}, pages={})",
        off.window.host_kv_restores,
        off.window.host_kv_pages_restored
    );
    assert!(
        off.window.cached_pct > base.window.cached_pct,
        "host-DRAM KV offload must raise returning-user cached_pct: off={:.2}% base={:.2}%",
        off.window.cached_pct,
        base.window.cached_pct
    );
    assert!(
        off.window.uncached_tokens < base.window.uncached_tokens,
        "host-DRAM KV offload must cut returning-user uncached prefill tokens: off={} base={}",
        off.window.uncached_tokens,
        base.window.uncached_tokens
    );
    assert!(
        off.window
            .usability
            .summary
            .total_host_dram_restores
            .unwrap_or(0.0)
            > 0.0,
        "usability summary must report non-zero total_host_dram_restores"
    );
    let expected_peak_in = off
        .window
        .usability
        .windows
        .iter()
        .filter_map(|r| r.host_cache_bytes_in_mb_s)
        .reduce(f64::max);
    let expected_peak_out = off
        .window
        .usability
        .windows
        .iter()
        .filter_map(|r| r.host_cache_bytes_out_mb_s)
        .reduce(f64::max);
    assert_eq!(
        off.window.usability.summary.max_host_cache_bytes_in_mb_s,
        expected_peak_in
    );
    assert_eq!(
        off.window.usability.summary.max_host_cache_bytes_out_mb_s,
        expected_peak_out
    );
    assert!(
        off.window
            .usability
            .summary
            .max_host_cache_bytes_out_mb_s
            .unwrap_or(0.0)
            > 0.0,
        "host-DRAM restores must produce positive summary max_host_cache_bytes_out_mb_s"
    );
}

#[test]
fn expand_working_set_traces_preserves_whole_multi_segment_sessions_on_trim_and_expand() {
    // 3 sessions where each session has 2 interleaved PreparedTrace segments (`-a`, `-b`).
    let mut traces = Vec::new();
    for (id, sess) in [
        ("s0-a", "s0"),
        ("s1-a", "s1"),
        ("s0-b", "s0"),
        ("s2-a", "s2"),
        ("s1-b", "s1"),
        ("s2-b", "s2"),
    ] {
        traces.push(SimTrace {
            id: id.to_string(),
            source_session: sess.to_string(),
            replica_index: 0,
            shared_head: true,
            session_boundary: 1_024,
            has_tools: true,
            shared_prefix_key: None,
            shared_prefix_tokens: 0,
            turns: vec![SimTurn {
                turn_index: 0,
                prompt_tokens: 2_048,
                output_tokens: 16,
                max_tokens: 128,
                think_ms: 0.0,
                own_reply_match: false,
            }],
        });
    }
    let wl = SimWorkload {
        page_tokens: 128,
        shared_head_tokens: 1_024,
        traces,
    };
    let prepared = prepare_workload(&wl, 1.0, false);

    // Trimming to 2 sessions must keep EVERY segment of `s0` and `s1` (4 traces, not 2).
    let trimmed = expand_working_set_traces(&prepared, 2);
    let trimmed_ids: Vec<&str> = trimmed.iter().map(|t| t.id.as_str()).collect();
    assert_eq!(trimmed_ids, vec!["s0-a", "s1-a", "s0-b", "s1-b"]);
    for (idx, tr) in trimmed.iter().enumerate() {
        assert_eq!(tr.trace_idx, idx);
    }

    // Expanding to 5 sessions must keep all 6 base segments + both segments of `s0~ws1` & `s1~ws1` (10 traces).
    let expanded = expand_working_set_traces(&prepared, 5);
    let expanded_sessions: BTreeSet<&str> =
        expanded.iter().map(|t| t.source_session.as_str()).collect();
    assert_eq!(expanded_sessions.len(), 5);
    assert_eq!(expanded.len(), 10);
    let ws1_s0: Vec<&PreparedTrace> = expanded
        .iter()
        .filter(|t| t.source_session == "s0~ws1")
        .collect();
    let ws1_s0_ids: Vec<&str> = ws1_s0.iter().map(|t| t.id.as_str()).collect();
    assert_eq!(ws1_s0_ids, vec!["s0-a~ws1", "s0-b~ws1"]);
    // Sibling segments keep the shared preamble while receiving distinct per-segment tails.
    assert_eq!(
        ws1_s0[0].full_tokens[..1_024],
        ws1_s0[1].full_tokens[..1_024]
    );
    assert_ne!(
        ws1_s0[0].full_tokens[1_024..],
        ws1_s0[1].full_tokens[1_024..]
    );
}

#[test]
fn working_set_sessions_validation_matches_ladder_usability_and_rejects_under_concurrency() {
    assert!(validate_working_set_sessions(None, 512).is_ok());
    assert!(validate_working_set_sessions(Some(512), 512).is_ok());
    assert!(validate_working_set_sessions(Some(2_050), 512).is_ok());

    let err_zero = validate_working_set_sessions(Some(0), 512)
        .expect_err("working_set_sessions=0 must fail closed");
    assert!(err_zero.to_string().contains("positive integer"));

    let err_small = validate_working_set_sessions(Some(64), 512)
        .expect_err("working_set_sessions < concurrency must fail closed");
    assert!(err_small.to_string().contains(">= --concurrency"));

    let wl = mixed_agent_workload(8, 2, 256);
    let traces = prepare_workload(&wl, 1.0, false);
    let profile = HardwareProfile::dsv41_export1f_240w();
    let cfg = default_cfg(16, 5.0);
    let bad_extra = SimExtraConfig {
        fidelity: SimFidelityOpts::main_default(),
        working_set_sessions: Some(4),
    };
    assert!(run_simulation_with_extra(&traces, &profile, &cfg, &bad_extra).is_err());
}

#[test]
fn vram_reclaim_2184_models_host_backed_2_row_overflow_and_64mib_post_graph_margin() {
    // Compare legacy pre-#2184 boot capacity (256 device overflow rows + 256 MiB post-graph
    // margin) against current host-backed sizing (2 device overflow rows + 64 MiB post-graph
    // margin) across Export 1f C512, C1024, and C2048.
    for (name, max_batch, auto_snaps, host_rows) in [
        ("dsv41-export1f-240w", 128usize, 192u64, 2_560u64),
        (C1024_240W_PROFILE, 256usize, 384u64, 4_096u64),
        (C2048_240W_PROFILE, 512usize, 768u64, 8_192u64),
    ] {
        let profile = HardwareProfile::from_name(name).expect("profile");
        let legacy: Vec<(usize, i64)> = (0..4)
            .map(|r| profile.rank_boot_capacity_for(r, max_batch, auto_snaps, true, 7, true, false))
            .collect();
        let reclaimed: Vec<(usize, i64)> = (0..4)
            .map(|r| {
                profile.rank_boot_capacity_with_vram_reclaim(
                    r, max_batch, auto_snaps, true, host_rows, true, 7, true, false,
                )
            })
            .collect();
        let legacy_fleet: usize = legacy.iter().map(|(p, _)| *p).sum();
        let reclaimed_fleet: usize = reclaimed.iter().map(|(p, _)| *p).sum();
        let delta_fleet = reclaimed_fleet.saturating_sub(legacy_fleet);
        // 254 fewer device overflow rows (737.3 MiB/GPU) + 192 MiB/GPU margin = 929.3 MiB/GPU
        // -> +8,554 pages/GPU = +34,216 fleet KV pages on DP4-EP4.
        assert!(
            (34_212..=34_220).contains(&delta_fleet),
            "{name}: expected ~+34,216 fleet KV pages from ovf(2)+margin(64M) reclaim, got +{delta_fleet} ({legacy_fleet} -> {reclaimed_fleet})"
        );
        for &(_, dev_rows) in &reclaimed {
            assert_eq!(
                dev_rows,
                crate::serve::kv_boot::HOST_BACKED_DEVICE_OVERFLOW_ROWS as i64,
                "{name}: host-backed boot must retain HOST_BACKED_DEVICE_OVERFLOW_ROWS device overflow rows"
            );
        }
    }

    // Verify SimRank wires vram_reclaim_2184 + virtual snapshot ring (384 -> 33 GPU rows)
    // cleanly vs legacy_pinned: +8,554 (ovf+margin) + +9,378 (351 snapshot rows) = +17,932 pages/GPU.
    let profile = HardwareProfile::from_name(C1024_240W_PROFILE).expect("c1024");
    let opts = SimPolicyOpts {
        max_batch: 256,
        ..Default::default()
    };
    let legacy_rank = SimRank::new(0, &profile, &opts, &SimFidelityOpts::legacy_pinned()).unwrap();
    let main_rank = SimRank::new(0, &profile, &opts, &SimFidelityOpts::main_default()).unwrap();
    assert_eq!(
        main_rank.kv_capacity_pages - legacy_rank.kv_capacity_pages,
        17_932
    );
}

#[test]
fn kv_headroom_2189_populates_step_reports_pins_ancestors_and_publishes_router_watermarks() {
    use crate::dp_ep_router::DpRankAssigner;
    use crate::prefix_cache::{PackageIdentity, PrefixIdentity, RenderIdentity, StateArm};
    use crate::serve::cache::{CachedPrefix, ChainLink};
    use ember_core::PagePool;
    use std::collections::VecDeque;

    // 1. Production ancestor-aware `reclaimable_idle_prefix_pages` (wired into
    //    `SimRank::reclaimable_kv_pages`) excludes pinned ancestors of `in_use`
    //    children while counting unpinned idle leaves.
    let mut pool = PagePool::new(100);
    let make_entry =
        |slot: i64, parent: Option<i64>, in_use: bool, pages: usize, p: &mut PagePool| {
            let lease = p.lease(pages).expect("lease pages");
            let ids: Vec<i32> = lease.pages().iter().map(|&id| id as i32).collect();
            let key = PackageIdentity::new(PrefixIdentity {
                tokens: vec![slot as u32; 128].into(),
                render: RenderIdentity {
                    style: 0,
                    thinking: false,
                },
                images: Vec::new(),
                page_tokens: 128,
            });
            CachedPrefix {
                key,
                slot,
                page_base: 0,
                pages: ids,
                lease: Some(lease),
                stored_pages: pages,
                page_count: pages,
                snapshot_pages: 0..0,
                in_use,
                shared_readers: 0,
                row_reuse_inflight: false,
                poisoned: false,
                host_origin: None,
                writer: None,
                seq: slot as u64,
                last_used: slot as u64,
                last_active_ms: 1,
                arm: StateArm::Speculative,
                chain: None,
                link: Some(ChainLink {
                    parent,
                    reply: false,
                    stored_alloc: 0,
                    stored_turns: 0,
                    had_child: false,
                    reused: false,
                    shared_or_forked: false,
                }),
            }
        };
    let mut cached = VecDeque::new();
    // Root slot 10 (30 pages, !in_use) -> pinned because child slot 11 is in_use!
    cached.push_back(make_entry(10, None, false, 30, &mut pool));
    cached.push_back(make_entry(11, Some(10), true, 12, &mut pool));
    // Independent idle sibling chain: slot 20 (15 pages) -> slot 21 (8 pages), both !in_use.
    cached.push_back(make_entry(20, None, false, 15, &mut pool));
    cached.push_back(make_entry(21, Some(20), false, 8, &mut pool));
    assert_eq!(
        crate::serve::cache::idle_cached_reclaimable_pages_fast(&cached),
        23,
        "only unpinned idle entries (15 + 8) may count as reclaimable; pinned root (30) must be excluded"
    );

    // 2. `publish_router_kv_headroom` preserves exact 10% (`is_kv_tight`) and 20%
    //    (`is_kv_pressured`) watermarks on BOTH small pools (< 2,560) and 70k pools.
    for cap in [500usize, 70_000usize] {
        let mut router = DpRankAssigner::new(4, 128, cap, 8, 1_024);
        router.set_kv_capacity(0, cap);
        let mut buckets = vec![u64::MAX; 4];

        // Exactly 20% free -> neither pressured nor tight (closes #2189 rev=8481 Note 3).
        let exact_20 = cap.saturating_mul(20).div_ceil(100);
        publish_router_kv_headroom(&mut router, &mut buckets, 0, exact_20, cap);
        assert!(
            !router.is_kv_pressured(0),
            "cap={cap}: 20% free must not be pressured"
        );
        assert!(
            !router.is_kv_tight(0),
            "cap={cap}: 20% free must not be tight"
        );

        // Between 10% and 20% -> pressured, not tight.
        let mid_15 = (cap * 15) / 100;
        publish_router_kv_headroom(&mut router, &mut buckets, 0, mid_15, cap);
        assert!(
            router.is_kv_pressured(0),
            "cap={cap}: 15% free must be pressured"
        );
        assert!(
            !router.is_kv_tight(0),
            "cap={cap}: 15% free must not be tight"
        );

        // Below 10% -> both pressured and tight.
        let low_5 = (cap * 5) / 100;
        publish_router_kv_headroom(&mut router, &mut buckets, 0, low_5, cap);
        assert!(
            router.is_kv_pressured(0),
            "cap={cap}: 5% free must be pressured"
        );
        assert!(router.is_kv_tight(0), "cap={cap}: 5% free must be tight");
    }

    // Denominator updates at the same quantized headroom must never be suppressed by bucket dedup.
    let mut cap_router = DpRankAssigner::new(4, 128, 10_000, 8, 1_024);
    cap_router.set_kv_capacity(0, 10_000);
    let mut cap_buckets = vec![u64::MAX; 4];
    publish_router_kv_headroom(&mut cap_router, &mut cap_buckets, 0, 1_500, 10_000);
    assert!(cap_router.is_kv_pressured(0));
    assert!(!cap_router.is_kv_tight(0));
    // Updating capacity from 10_000 -> 5_000 at the same 1_500 headroom makes it 30% free (healthy).
    publish_router_kv_headroom(&mut cap_router, &mut cap_buckets, 0, 1_500, 5_000);
    assert!(!cap_router.is_kv_pressured(0));
    assert!(!cap_router.is_kv_tight(0));

    // 3. `build_step_report` populates live `kv_free_pages`/`kv_capacity_pages` under
    //    `main_default()` and leaves them 0 under `legacy_pinned()`.
    let profile = HardwareProfile::dsv41_export1f_240w();
    let opts = SimPolicyOpts::default();
    let rank = SimRank::new(0, &profile, &opts, &SimFidelityOpts::main_default()).unwrap();
    let legacy_rep = rank.build_step_report(
        1,
        1,
        &profile,
        &opts,
        &SimFidelityOpts::legacy_pinned(),
        0,
        0,
        0,
        0,
        0,
        None,
    );
    assert_eq!(legacy_rep.kv_capacity_pages, 0);
    assert_eq!(legacy_rep.kv_free_pages, 0);

    let main_rep = rank.build_step_report(
        1,
        1,
        &profile,
        &opts,
        &SimFidelityOpts::main_default(),
        0,
        0,
        0,
        0,
        0,
        None,
    );
    assert_eq!(main_rep.kv_capacity_pages, rank.kv_capacity_pages);
    assert_eq!(main_rep.kv_free_pages, rank.reclaimable_kv_pages());
    assert!(main_rep.kv_capacity_pages > 0);
}

#[test]
fn hardware_profiles_satisfy_post_graph_margin_reclaim_invariants() {
    const {
        assert!(
            crate::session::POST_GRAPH_FREE_MARGIN <= LEGACY_POST_GRAPH_MARGIN,
            "POST_GRAPH_FREE_MARGIN must not exceed LEGACY_POST_GRAPH_MARGIN",
        );
    }
    for &name in KNOWN_HARDWARE_PROFILES {
        let profile = HardwareProfile::from_name(name).expect("known profile");
        assert_eq!(
            profile.base_cache_margin,
            LEGACY_POST_GRAPH_MARGIN + VMM_PLANE_GRANULE_MARGIN,
            "profile `{name}` base_cache_margin must equal LEGACY_POST_GRAPH_MARGIN + VMM_PLANE_GRANULE_MARGIN"
        );
        let host_rows = profile.host_overflow_rows.max(0) as u64;
        let (reclaimed_pages, _) = profile.rank_boot_capacity_with_vram_reclaim(
            0,
            profile.default_max_batch,
            profile.default_declared_snapshots,
            true,
            host_rows,
            true,
            profile.default_split_drafts,
            true,
            false,
        );
        let (legacy_pages, _) = profile.rank_boot_capacity_with_vram_reclaim(
            0,
            profile.default_max_batch,
            profile.default_declared_snapshots,
            true,
            host_rows,
            false,
            profile.default_split_drafts,
            true,
            false,
        );
        let expected_margin_gain = ((LEGACY_POST_GRAPH_MARGIN
            - crate::session::POST_GRAPH_FREE_MARGIN)
            / profile.page_bytes) as usize;
        assert!(
            (expected_margin_gain..=expected_margin_gain + 1)
                .contains(&(reclaimed_pages - legacy_pages)),
            "profile `{name}`: expected ~+{expected_margin_gain} pages from margin reclaim, got +{}",
            reclaimed_pages - legacy_pages
        );
    }
}

#[test]
#[should_panic(expected = "below LEGACY_POST_GRAPH_MARGIN")]
fn rank_boot_capacity_panics_loudly_when_base_cache_margin_drifts_below_legacy() {
    let mut profile = HardwareProfile::dsv41_export1f_240w();
    profile.base_cache_margin = LEGACY_POST_GRAPH_MARGIN - 1;
    let _ = profile
        .rank_boot_capacity_with_vram_reclaim(0, 128, 1024, true, 2560, true, 7, true, false);
}

#[test]
fn reclaimable_kv_pages_caps_at_live_page_pool_capacity() {
    let profile = HardwareProfile::dsv41_export1f_240w();
    let opts = SimPolicyOpts::default();
    let mut rank = SimRank::new(0, &profile, &opts, &SimFidelityOpts::main_default()).unwrap();
    let live_cap = rank
        .serving
        .kv_pool
        .as_ref()
        .expect("sim kv pool")
        .capacity();
    // Create a genuinely discriminating overflow state where
    // `free_kv_pages() + reclaimable_idle_prefix_pages() + peer_reclaimable > live_cap`
    // (by inserting 16 unpinned leased follower blocks sourced from an independent pool
    // while the rank's own `PagePool` remains 100% free) AND inflate boot-time
    // `kv_capacity_pages` above `live_cap`. Without the live `PagePool::capacity()`
    // denominator, both an uncapped sum and a `rank.kv_capacity_pages` cap would return
    // `live_cap + 16` instead of `live_cap`.
    let extra_pool = ember_core::PagePool::new(16);
    for idx in 0..16u64 {
        let lease = extra_pool.lease(1).expect("extra peer lease");
        let mut digest = [0u8; 16];
        digest[..8].copy_from_slice(&(idx + 1).to_le_bytes());
        rank.serving
            .peer_block_cache
            .insert(digest, idx as u32, Some(lease));
    }
    let raw_sum = rank.free_kv_pages()
        + rank.reclaimable_idle_prefix_pages()
        + rank.serving.peer_block_cache.reclaimable_pages();
    assert_eq!(raw_sum, live_cap + 16);

    rank.kv_capacity_pages = live_cap + 10_000;
    assert_eq!(rank.live_kv_capacity_pages(), live_cap);
    assert_eq!(rank.reclaimable_kv_pages(), live_cap);

    // Step reports (both fidelity and legacy-prefill paths) and counter snapshots must
    // publish the same live `PagePool::capacity()` denominator so `free_kv_pct <= 100%`.
    let main_rep = rank.build_step_report(
        1,
        1,
        &profile,
        &opts,
        &SimFidelityOpts::main_default(),
        0,
        0,
        0,
        0,
        0,
        None,
    );
    assert_eq!(main_rep.kv_capacity_pages, live_cap);
    assert_eq!(main_rep.kv_free_pages, live_cap);

    let mut legacy_headroom_only = SimFidelityOpts::legacy_pinned();
    legacy_headroom_only.kv_headroom_gating = true;
    let legacy_rep = rank.build_step_report(
        1,
        1,
        &profile,
        &opts,
        &legacy_headroom_only,
        0,
        0,
        0,
        0,
        0,
        None,
    );
    assert_eq!(legacy_rep.kv_capacity_pages, live_cap);
    assert_eq!(legacy_rep.kv_free_pages, live_cap);

    let snap = rank.snapshot_counters();
    assert_eq!(snap.kv_capacity_pages, live_cap);
    assert_eq!(snap.kv_free_pages, live_cap);
}

#[test]
fn full_4k_packed_prefill_and_two_strip_tbo_hetero_contract_exercise_cleanly() {
    // Mixed medium/long prompts (1.2k..4.5k) exercise compact full-4K packed prefill
    // (`b2/4/8 w2048/1024/512 p4096`, both terminal and EncoderOnly) and two-strip
    // TBO hetero (`ep_max_local_tokens=1023`, `ep_tbo_hetero_recv_tokens=8192`,
    // `ep_prefill_tbo_min_tokens=1024`) vs conservative clamped TBO (`tbo_recv=0`).
    let mut wl = mixed_agent_workload(64, 2, 1_536);
    for (i, trace) in wl.traces.iter_mut().enumerate() {
        for (t, turn) in trace.turns.iter_mut().enumerate() {
            turn.prompt_tokens = match (i + t) % 3 {
                0 => 1_536,
                1 => 2_560,
                _ => 4_608,
            };
            turn.output_tokens = 24;
            turn.max_tokens = 64;
        }
    }
    let traces = prepare_workload(&wl, 1.0, false);
    let profile = HardwareProfile::dsv41_export1f_240w();
    let mut cfg = default_cfg(64, 20.0);
    cfg.policy.admission_prefill_chunk = 1_024;
    cfg.policy.spec_token_capacity = 1_024;
    cfg.cold_churn = ColdChurnConfig {
        rate: 0.5,
        scope: ColdChurnScope::Full,
        period_s: 10.0,
        salt_prefix: "tbo4k".to_string(),
    };

    let mut full4k_tbo = SimExtraConfig::main_default();
    full4k_tbo.fidelity.full_4k_packed_prefill = true;
    full4k_tbo.fidelity.wide_packed_prefill = true;
    full4k_tbo.fidelity.ep_max_local_tokens = 1_023;
    full4k_tbo.fidelity.ep_tbo_hetero_recv_tokens = 8_192;
    full4k_tbo.fidelity.ep_prefill_tbo_min_tokens = 1_024;

    let mut clamped_tbo = full4k_tbo;
    clamped_tbo.fidelity.ep_tbo_hetero_recv_tokens = 0;
    clamped_tbo.fidelity.ep_prefill_tbo_min_tokens = 0;

    let tbo_rep =
        run_simulation_with_extra(&traces, &profile, &cfg, &full4k_tbo).expect("two-strip TBO sim");
    let clamped_rep =
        run_simulation_with_extra(&traces, &profile, &cfg, &clamped_tbo).expect("clamped TBO sim");

    assert!(
        tbo_rep.warm.as_ref().unwrap().wide_packed_prefill_launches > 0
            || tbo_rep.window.wide_packed_prefill_launches > 0,
        "full-4K packed prefill must launch compact packed cohorts"
    );
    let tbo_hetero = tbo_rep.window.hetero_steps;
    let clamped_hetero = clamped_rep.window.hetero_steps;
    assert!(
        tbo_hetero > clamped_hetero,
        "two-strip TBO hetero (recv=8192) must elect strictly more hetero waves than clamped TBO (recv=0): {tbo_hetero} vs {clamped_hetero}"
    );
}

#[test]
fn dp_ep_coexec_prefill_overlaps_cold_long_context_with_active_decode() {
    // R3 mixed contention (C1+N style): steady active decoders alongside cold
    // multi-chunk prompts (8k-16k) under both non-TBO and --dp-ep-prefill-tbo.
    // `--dp-ep-coexec-prefill` must convert non-terminal EncoderOnly chunks
    // into FullMainOnly co-execution waves alongside sibling SplitVerify.
    let mut wl = mixed_agent_workload(48, 2, 1_024);
    for (i, trace) in wl.traces.iter_mut().enumerate() {
        for (t, turn) in trace.turns.iter_mut().enumerate() {
            if i % 6 == 0 {
                // Heavy cold long-context arrivals requiring multiple non-terminal chunks.
                turn.prompt_tokens = 12_288;
                turn.output_tokens = 32;
                turn.max_tokens = 64;
            } else {
                // Steady active decoders.
                turn.prompt_tokens = 512 + ((i + t) % 4) * 128;
                turn.output_tokens = 128;
                turn.max_tokens = 192;
            }
        }
    }
    let traces = prepare_workload(&wl, 1.0, false);
    let profile = HardwareProfile::dsv41_export1f_240w();
    let mut cfg = default_cfg(48, 25.0);
    cfg.policy.prefill_chunk = 4_096;
    cfg.policy.admission_prefill_chunk = 2_048;
    cfg.policy.ep_hetero_recv_tokens = 8_192;
    cfg.cold_churn = ColdChurnConfig {
        rate: 0.4,
        scope: ColdChurnScope::Full,
        period_s: 8.0,
        salt_prefix: "coexec_r3".to_string(),
    };

    let mut base = SimExtraConfig::main_default();
    base.fidelity.ep_max_local_tokens = 1_023;
    base.fidelity.ep_tbo_hetero_recv_tokens = 8_192;
    base.fidelity.ep_prefill_tbo_min_tokens = 1_024;

    let mut coexec = base;
    coexec.fidelity.dp_ep_coexec_prefill = true;

    let base_rep = run_simulation_with_extra(&traces, &profile, &cfg, &base).expect("base sim");
    let coexec_rep =
        run_simulation_with_extra(&traces, &profile, &cfg, &coexec).expect("coexec sim");

    let base_split = base_rep.window.hetero_split_steps;
    let coexec_split = coexec_rep.window.hetero_split_steps;
    assert!(
        coexec_split > base_split,
        "--dp-ep-coexec-prefill must upgrade non-terminal cold chunks to HeteroSplit alongside sibling decoders: coexec={coexec_split} vs base={base_split}"
    );
}

#[test]
fn trace_sim_fidelity_validates_tbo_contract_and_counts_tbo_min_flag() {
    let mut only_tbo_min = SimFidelityOpts::legacy_pinned();
    assert!(!only_tbo_min.any_prefill_fidelity());
    only_tbo_min.ep_prefill_tbo_min_tokens = 1_024;
    assert!(only_tbo_min.any_prefill_fidelity());
    only_tbo_min.validate().expect("valid single tbo min");

    for (max_local, tbo_recv, tbo_min) in [
        (0, 8_192, 0),
        (1_023, 8_192, 0),
        (0, 8_192, 1_024),
        (1_024, 8_192, 1_024),
        (2_048, 0, 1_024),
        (1_023, 8_192, 1_025),
        (ember_core::parallelism::MAX_EP_HETERO_RECV_TOKENS + 1, 0, 0),
    ] {
        let mut bad = SimFidelityOpts::legacy_pinned();
        bad.ep_max_local_tokens = max_local;
        bad.ep_tbo_hetero_recv_tokens = tbo_recv;
        bad.ep_prefill_tbo_min_tokens = tbo_min;
        assert!(
            bad.validate().is_err(),
            "expected validation error for ({max_local}, {tbo_recv}, {tbo_min})"
        );
    }

    // Closing #2361 rev 9294 note 2 & #2370 rev 9318 note 3:
    // `--dp-ep-coexec-prefill` requires `--ep-hetero-recv-tokens >= 512`, and
    // `ep_hetero_recv_tokens <= MAX_EP_HETERO_RECV_TOKENS` (matching
    // `ParallelismContract::validate`).
    let mut coexec_fid = SimFidelityOpts::legacy_pinned();
    coexec_fid.dp_ep_coexec_prefill = true;
    assert!(coexec_fid.validate_for_policy(0).is_err());
    assert!(coexec_fid.validate_for_policy(256).is_err());
    assert!(coexec_fid
        .validate_for_policy(ember_core::parallelism::MAX_EP_HETERO_RECV_TOKENS + 1)
        .is_err());
    coexec_fid
        .validate_for_policy(512)
        .expect("coexec valid at ep_hetero_recv_tokens=512");
    coexec_fid
        .validate_for_policy(ember_core::parallelism::MAX_EP_HETERO_RECV_TOKENS)
        .expect("coexec valid at MAX_EP_HETERO_RECV_TOKENS");
    let plain_fid = SimFidelityOpts::legacy_pinned();
    assert!(
        plain_fid
            .validate_for_policy(ember_core::parallelism::MAX_EP_HETERO_RECV_TOKENS + 1)
            .is_err(),
        "ep_hetero_recv_tokens upper bound applies even without --dp-ep-coexec-prefill"
    );
}

#[test]
fn coexec_itl_isochronous_pacing_bounds_r3_decode_tail_latency() {
    // R3 mixed contention (C1+N): 1-2 heavy 32k cold prefill arrivals colliding
    // with 16 steady interactive decoders in Wide mode. ITL-isochronous
    // `coexec_prefill` pacing + local-decode fairness yield must convert
    // non-terminal prefill stalls into overlapped `HeteroSplit` steps, cutting
    // prefill device stall time and keeping interactive decode ITL p95 bounded.
    let mut wl = mixed_agent_workload(36, 2, 512);
    for (i, trace) in wl.traces.iter_mut().enumerate() {
        for (t, turn) in trace.turns.iter_mut().enumerate() {
            if i % 18 == 0 {
                turn.prompt_tokens = 32_768;
                turn.output_tokens = 32;
                turn.max_tokens = 64;
            } else {
                turn.prompt_tokens = 512 + ((i + t) % 4) * 128;
                turn.output_tokens = 128;
                turn.max_tokens = 192;
            }
        }
    }
    let traces = prepare_workload(&wl, 1.0, false);
    let profile = HardwareProfile::dsv41_export1f_240w();
    let mut cfg = default_cfg(18, 25.0);
    cfg.policy.dual_mode = false;
    cfg.policy.prefill_chunk = 4_096;
    cfg.policy.admission_prefill_chunk = 2_048;
    cfg.policy.ep_hetero_recv_tokens = 8_192;
    cfg.cold_churn = ColdChurnConfig {
        rate: 0.25,
        scope: ColdChurnScope::Full,
        period_s: 6.0,
        salt_prefix: "coexec_itl_r3".to_string(),
    };

    let base = SimExtraConfig::main_default();
    let mut coexec = base;
    coexec.fidelity.dp_ep_coexec_prefill = true;

    let base_rep = run_simulation_with_extra(&traces, &profile, &cfg, &base).expect("base r3");
    let coexec_rep =
        run_simulation_with_extra(&traces, &profile, &cfg, &coexec).expect("coexec r3");
    let base_itl_p95 = base_rep
        .window
        .usability
        .summary
        .worst_itl_p95_ms
        .unwrap_or(0.0);
    let coexec_itl_p95 = coexec_rep
        .window
        .usability
        .summary
        .worst_itl_p95_ms
        .unwrap_or(0.0);
    assert!(
        coexec_rep.window.hetero_split_steps > base_rep.window.hetero_split_steps,
        "paced coexec must increase HeteroSplit overlap on R3: {} vs {}",
        coexec_rep.window.hetero_split_steps,
        base_rep.window.hetero_split_steps
    );
    assert!(
        coexec_itl_p95 < base_itl_p95 * 0.85,
        "ITL-isochronous coexec pacing must slash R3 worst ITL p95: coexec={coexec_itl_p95:.1}ms vs base={base_itl_p95:.1}ms",
    );
    assert!(
        coexec_rep.window.lane_decode_p50_tok_s > base_rep.window.lane_decode_p50_tok_s,
        "paced coexec must raise R3 interactive lane decode tok/s: {:.1} vs {:.1}",
        coexec_rep.window.lane_decode_p50_tok_s,
        base_rep.window.lane_decode_p50_tok_s
    );
    assert!(
        coexec_rep.window.output_tok_s > base_rep.window.output_tok_s,
        "paced coexec must raise R3 aggregate output_tok_s: {:.1} vs {:.1}",
        coexec_rep.window.output_tok_s,
        base_rep.window.output_tok_s
    );
}

#[test]
fn dp_ep_cp_prefill_accelerates_c1_cp4_and_c2_dp2_cp2_cold_long_context() {
    // R1 (C=1 cold 128k prompt in Dual-Mode Narrow) + R2 (C=2 concurrent cold 64k
    // prompts across pairs {0,1} and {2,3} in Wide DP2-CP2-EP4).
    let mut wl_c1 = mixed_agent_workload(2, 1, 0);
    for trace in &mut wl_c1.traces {
        trace.shared_head = false;
        trace.session_boundary = 0;
        trace.turns[0].prompt_tokens = 131_072;
        trace.turns[0].output_tokens = 16;
        trace.turns[0].max_tokens = 32;
    }
    let traces_c1 = prepare_workload(&wl_c1, 1.0, false);
    let profile = HardwareProfile::dsv41_export1f_240w();
    let mut cfg_c1 = default_cfg(1, 20.0);
    cfg_c1.run_warm = false;
    cfg_c1.policy.prefill_chunk = 4_096;
    cfg_c1.policy.admission_prefill_chunk = 4_096;
    cfg_c1.cold_churn = ColdChurnConfig {
        rate: 1.0,
        scope: ColdChurnScope::Full,
        period_s: 1.0,
        salt_prefix: "cp4_r1".to_string(),
    };

    let base = SimExtraConfig::main_default();
    let mut cp = base;
    cp.fidelity.dp_ep_cp_prefill = true;

    let base_c1 = run_simulation_with_extra(&traces_c1, &profile, &cfg_c1, &base).expect("base c1");
    let cp_c1 = run_simulation_with_extra(&traces_c1, &profile, &cfg_c1, &cp).expect("cp4 c1");
    let cp4_launches = cp_c1
        .window
        .shape_counts
        .get("cp4_prefill")
        .copied()
        .unwrap_or(0);
    assert!(
        cp4_launches > 0,
        "R1 C=1 128k must execute cp4_prefill waves under --dp-ep-cp-prefill: {:?}",
        cp_c1.window.shape_counts
    );
    assert!(
        cp_c1.window.ttft_p50_ms < base_c1.window.ttft_p50_ms * 0.65,
        "CP4-EP4 must slash C=1 128k TTFT p50: cp={:.1}ms vs base={:.1}ms",
        cp_c1.window.ttft_p50_ms,
        base_c1.window.ttft_p50_ms
    );

    // R2 C=2 distinct cold 64k prompts in Wide mode -> DP2-CP2-EP4 (cp2_prefill8192).
    let mut wl_c2 = mixed_agent_workload(4, 1, 0);
    for trace in &mut wl_c2.traces {
        trace.shared_head = false;
        trace.session_boundary = 0;
        trace.turns[0].prompt_tokens = 65_536;
        trace.turns[0].output_tokens = 16;
        trace.turns[0].max_tokens = 32;
    }
    let traces_c2 = prepare_workload(&wl_c2, 1.0, false);
    let mut cfg_c2 = default_cfg(2, 20.0);
    cfg_c2.run_warm = false;
    cfg_c2.policy.dual_mode = false;
    cfg_c2.policy.prefill_chunk = 4_096;
    cfg_c2.policy.admission_prefill_chunk = 4_096;
    cfg_c2.cold_churn = ColdChurnConfig {
        rate: 1.0,
        scope: ColdChurnScope::Full,
        period_s: 1.0,
        salt_prefix: "cp2_r2".to_string(),
    };
    let base_c2 = run_simulation_with_extra(&traces_c2, &profile, &cfg_c2, &base).expect("base c2");
    let cp_c2 = run_simulation_with_extra(&traces_c2, &profile, &cfg_c2, &cp).expect("cp2 c2");
    let cp2_launches = cp_c2
        .window
        .shape_counts
        .get("cp2_prefill")
        .copied()
        .unwrap_or(0);
    assert!(
        cp2_launches > 0,
        "R2 C=2 64k with CP2 pair-spread must execute simultaneous DP2-CP2-EP4 waves: {:?}",
        cp_c2.window.shape_counts
    );
    assert!(
        cp_c2.window.ttft_p50_ms < base_c2.window.ttft_p50_ms * 0.75,
        "DP2-CP2-EP4 must slash C=2 64k TTFT p50: cp={:.1}ms vs base={:.1}ms shapes={:?}",
        cp_c2.window.ttft_p50_ms,
        base_c2.window.ttft_p50_ms,
        cp_c2.window.shape_counts,
    );

    // Warm saturated Wide C=8 must stay 100% on native DP4-EP4 (zero CP launches,
    // zero throughput regression).
    let wl_c8 = mixed_agent_workload(16, 1, 0);
    let traces_c8 = prepare_workload(&wl_c8, 1.0, false);
    let mut cfg_c8 = default_cfg(8, 10.0);
    cfg_c8.run_warm = true;
    cfg_c8.policy.dual_mode = false;
    let base_c8 = run_simulation_with_extra(&traces_c8, &profile, &cfg_c8, &base).expect("base c8");
    let cp_c8 = run_simulation_with_extra(&traces_c8, &profile, &cfg_c8, &cp).expect("cp c8");
    assert_eq!(
        cp_c8
            .window
            .shape_counts
            .get("cp2_prefill")
            .copied()
            .unwrap_or(0),
        0,
        "saturated C=8 must never enter cp2_prefill: {:?}",
        cp_c8.window.shape_counts
    );
    assert_eq!(
        cp_c8
            .window
            .shape_counts
            .get("cp4_prefill")
            .copied()
            .unwrap_or(0),
        0,
        "warm saturated C=8 must never enter cp4_prefill: {:?}",
        cp_c8.window.shape_counts
    );
    assert!(
        cp_c8.window.output_tok_s >= base_c8.window.output_tok_s * 0.97,
        "saturated C=8 must not regress output_tok_s: cp={:.1} vs base={:.1}",
        cp_c8.window.output_tok_s,
        base_c8.window.output_tok_s
    );
}

#[test]
fn dp_ep_cp_prefill_relay_enforces_mirror_continuity_and_blocks_cp4_upjump() {
    use super::rank::{sim_cp_lane_uid, SimDeferredJoin, SimPolicyOpts, SimRank};
    use crate::rank_group::cp_prefill::CpWorldRelay;

    let profile = HardwareProfile::dsv41_export1f_240w();
    let mut wl = mixed_agent_workload(1, 1, 0);
    wl.traces[0].shared_head = false;
    wl.traces[0].session_boundary = 0;
    wl.traces[0].turns[0].prompt_tokens = 65_536;
    wl.traces[0].turns[0].output_tokens = 16;
    wl.traces[0].turns[0].max_tokens = 32;
    let traces = prepare_workload(&wl, 1.0, false);

    let opts = SimPolicyOpts {
        dual_mode: false,
        prefill_chunk: 4_096,
        admission_prefill_chunk: 4_096,
        ..Default::default()
    };
    let mut fid = SimExtraConfig::main_default().fidelity;
    fid.dp_ep_cp_prefill = true;

    let mut rank0 = SimRank::new(0, &profile, &opts, &fid).expect("sim rank 0");
    rank0.deferred_joins.push_back(SimDeferredJoin {
        client_lane: 0,
        trace_idx: 0,
        turn_index: 0,
        is_opening_turn: true,
        cold_churn: false,
        arrived_us: 0,
        head_key: None,
    });
    let (admitted, _, _, _) = rank0.admit_deferred(&traces, 0, &opts);
    assert_eq!(admitted, 1);
    let uid = sim_cp_lane_uid(&rank0.lanes[0]);
    let gen = rank0.lanes[0].resume.generation;

    let relay = CpWorldRelay::new(4, std::time::Duration::from_secs(1));

    // Chunk 0 (prefill_done == 0): both CP4 and CP2 candidates are valid.
    let rep0 = rank0.build_step_report_with_cp_relay(
        1,
        1,
        &profile,
        &opts,
        &fid,
        0,
        0,
        0,
        0,
        0,
        None,
        Some(&relay),
    );
    assert!(rep0
        .cp4_prefill_candidates
        .iter()
        .any(|c| c.graph == "cp4_prefill16384"));
    assert!(rep0
        .cp2_prefill_candidates
        .iter()
        .any(|c| c.graph == "cp2_prefill8192"));

    // Commit chunk 0 via cp4_prefill16384 -> all 4 ranks mirror [0..16384).
    let (_, toks0, _, _, _, _, _) = rank0.execute_prefill_with_fidelity_and_cp_relay(
        &traces,
        Some("cp4_prefill16384"),
        None,
        1_000,
        &opts,
        &fid,
        Some(&relay),
    );
    assert_eq!(toks0, 16_384);
    assert_eq!(rank0.lanes[0].prefill_done, 16_384);
    relay.record_committed_group(0, uid, gen, 16_384, 4);

    // Ranks 2 & 3 drop Rank 0's mirror (simulating Rank 2 starting CP2 on {2,3}).
    // Rank 0 must seamlessly downshift to CP2 on {0,1} and refuse CP4 upshift!
    relay.clear_all_for_rank(2);
    relay.clear_all_for_rank(3);
    let rep1 = rank0.build_step_report_with_cp_relay(
        1,
        2,
        &profile,
        &opts,
        &fid,
        0,
        1,
        0,
        1,
        0,
        None,
        Some(&relay),
    );
    assert!(
        rep1.cp4_prefill_candidates.is_empty(),
        "CP4 must be refused once Ranks 2 & 3 dropped Rank 0 mirror: {:?}",
        rep1.cp4_prefill_candidates
    );
    assert!(rep1
        .cp2_prefill_candidates
        .iter()
        .any(|c| c.graph == "cp2_prefill8192"));

    // Executing cp4_prefill16384 anyway fails closed (0 tokens processed).
    let (_, rejected_toks, _, _, _, _, _) = rank0.execute_prefill_with_fidelity_and_cp_relay(
        &traces,
        Some("cp4_prefill16384"),
        None,
        2_000,
        &opts,
        &fid,
        Some(&relay),
    );
    assert_eq!(rejected_toks, 0);
    assert_eq!(rank0.lanes[0].prefill_done, 16_384);

    // Continuing in CP2 on {0,1} advances 16384 -> 24576 cleanly.
    let (_, toks1, _, _, _, _, _) = rank0.execute_prefill_with_fidelity_and_cp_relay(
        &traces,
        Some("cp2_prefill8192"),
        None,
        3_000,
        &opts,
        &fid,
        Some(&relay),
    );
    assert_eq!(toks1, 8_192);
    assert_eq!(rank0.lanes[0].prefill_done, 24_576);
    relay.record_committed_group(0, uid, gen, 24_576, 2);

    // Once owner invalidates its lane (non-CP progress / retirement), both CP2 & CP4 refuse.
    relay.invalidate_owner_lane(0, uid);
    let rep2 = rank0.build_step_report_with_cp_relay(
        1,
        3,
        &profile,
        &opts,
        &fid,
        0,
        2,
        0,
        2,
        0,
        None,
        Some(&relay),
    );
    assert!(rep2.cp2_prefill_candidates.is_empty());
    assert!(rep2.cp4_prefill_candidates.is_empty());
}

#[test]
fn wide_tbo_heavy_swarm_avoids_coexec512_collapse_and_preserves_multi_rank_prefill_throughput() {
    // Reproduces the `c141933` / `c141801` heavy-swarm regime (`C=128`, 32 lanes/rank,
    // returning 3k–12k uncached turns at deep context under Export #1 `--dp-ep-prefill-tbo`
    // + `--dp-ep-coexec-prefill`). Work-efficient coexec admission + true single-strip
    // `overlap_priority` must keep multi-rank W4A4-MX TBO `prefill4096` waves flowing
    // alongside active decode instead of collapsing into a single-rank `coexec_prefill512`
    // treadmill.
    let mut wl = mixed_agent_workload(128, 3, 4_096);
    for (i, trace) in wl.traces.iter_mut().enumerate() {
        let delta = match i % 4 {
            0 => 12_288,
            1 => 8_192,
            2 => 6_144,
            _ => 3_072,
        };
        for (t, turn) in trace.turns.iter_mut().enumerate() {
            turn.prompt_tokens = 17_792 + (t + 1) * delta;
            turn.output_tokens = 96 + ((i + t) % 4) * 24;
            turn.max_tokens = 256;
        }
    }
    let traces = prepare_workload(&wl, 1.0, false);
    let profile = HardwareProfile::dsv41_export1f_240w();
    let mut cfg = default_cfg(128, 12.0);
    cfg.policy.dual_mode = false;
    cfg.policy.prefill_chunk = 4_096;
    cfg.policy.admission_prefill_chunk = 2_048;
    cfg.policy.ep_hetero_recv_tokens = 8_192;
    cfg.cold_churn = ColdChurnConfig {
        rate: 0.5,
        scope: ColdChurnScope::Full,
        period_s: 6.0,
        salt_prefix: "c141933_swarm".to_string(),
    };

    let mut base = SimExtraConfig::main_default();
    base.fidelity.ep_max_local_tokens = 1_023;
    base.fidelity.ep_tbo_hetero_recv_tokens = 8_192;
    base.fidelity.ep_prefill_tbo_min_tokens = 1_024;

    let mut coexec = base;
    coexec.fidelity.dp_ep_coexec_prefill = true;

    let base_rep = run_simulation_with_extra(&traces, &profile, &cfg, &base).expect("base swarm");
    let coexec_rep =
        run_simulation_with_extra(&traces, &profile, &cfg, &coexec).expect("coexec swarm");

    let base_ttft_p50 = base_rep.window.ttft_p50_ms;
    let coexec_ttft_p50 = coexec_rep.window.ttft_p50_ms;
    assert!(
        coexec_rep.window.encoder_4096_launches > 0,
        "heavy TBO swarm must still launch multi-rank W4A4-MX TBO prefill4096 waves (got 0; base={})",
        base_rep.window.encoder_4096_launches
    );
    assert!(
        coexec_rep.window.output_tok_s >= base_rep.window.output_tok_s * 0.90,
        "coexec must not collapse heavy-swarm decode output_tok_s: coexec={:.1} vs base={:.1}",
        coexec_rep.window.output_tok_s,
        base_rep.window.output_tok_s
    );
    assert!(
        coexec_ttft_p50 <= base_ttft_p50 * 1.35 + 150.0,
        "coexec must not blow up heavy-swarm TTFT p50: coexec={coexec_ttft_p50:.1}ms vs base={base_ttft_p50:.1}ms"
    );
}
