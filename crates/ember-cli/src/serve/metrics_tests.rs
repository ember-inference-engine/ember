//! Direct-wire, histogram, and Prometheus exposition tests for `serve::metrics`.

use super::*;

fn assert_labels_match<const N: usize>(name: &str, bounds: &[f64; N], labels: &[&str; N]) {
    for (i, (bound, label)) in bounds.iter().zip(labels).enumerate() {
        assert_eq!(
            *label,
            bound.to_string(),
            "{name}[{i}] static label drifted from f64::Display"
        );
    }
    let mut h = Histogram::<N>::default();
    let mut a = String::new();
    let mut b = String::new();
    push_histogram(&mut a, name, "help text", &h, bounds);
    push_histogram_labeled(&mut b, name, "help text", &h, labels);
    assert_eq!(a, b, "{name} empty histogram parity");

    h.observe(bounds[0], bounds);
    h.observe(bounds[N - 1] * 2.0, bounds);
    a.clear();
    b.clear();
    push_histogram(&mut a, name, "help text", &h, bounds);
    push_histogram_labeled(&mut b, name, "help text", &h, labels);
    assert_eq!(a, b, "{name} populated histogram parity");
}

#[test]
fn static_histogram_bucket_labels_match_f64_display_byte_for_byte() {
    assert_labels_match("ttft", &TTFT_BUCKETS, &TTFT_BUCKET_LABELS);
    assert_labels_match("itl", &ITL_BUCKETS, &ITL_BUCKET_LABELS);
    assert_labels_match(
        "decode_lanes",
        &DECODE_LANE_BUCKETS,
        &DECODE_LANE_BUCKET_LABELS,
    );
    assert_labels_match(
        "round_tokens",
        &ROUND_TOKEN_BUCKETS,
        &ROUND_TOKEN_BUCKET_LABELS,
    );
    assert_labels_match(
        "step_prefill_turns",
        &STEP_PREFILL_TURN_BUCKETS,
        &STEP_PREFILL_TURN_BUCKET_LABELS,
    );
    assert_labels_match(
        "step_stall_us",
        &STEP_STALL_BUCKETS_US,
        &STEP_STALL_BUCKET_LABELS_US,
    );
    assert_labels_match("queue_wait", &QUEUE_WAIT_BUCKETS, &QUEUE_WAIT_BUCKET_LABELS);
    assert_labels_match(
        "request_prefill",
        &REQUEST_PREFILL_BUCKETS,
        &REQUEST_PREFILL_BUCKET_LABELS,
    );
    assert_labels_match(
        "request_tps",
        &REQUEST_TOKENS_PER_SECOND_BUCKETS,
        &REQUEST_TOKENS_PER_SECOND_BUCKET_LABELS,
    );
    assert_labels_match(
        "request_cached",
        &REQUEST_CACHED_TOKEN_BUCKETS,
        &REQUEST_CACHED_TOKEN_BUCKET_LABELS,
    );
    assert_labels_match(
        "request_duration",
        &REQUEST_DURATION_BUCKETS,
        &REQUEST_DURATION_BUCKET_LABELS,
    );
    assert_labels_match(
        "request_prompt",
        &REQUEST_PROMPT_TOKEN_BUCKETS,
        &REQUEST_PROMPT_TOKEN_BUCKET_LABELS,
    );
    assert_labels_match(
        "request_completion",
        &REQUEST_COMPLETION_TOKEN_BUCKETS,
        &REQUEST_COMPLETION_TOKEN_BUCKET_LABELS,
    );
    assert_labels_match(
        "request_cached_share",
        &REQUEST_CACHED_SHARE_BUCKETS,
        &REQUEST_CACHED_SHARE_BUCKET_LABELS,
    );
    assert_labels_match(
        "request_max_tokens",
        &REQUEST_MAX_TOKENS_BUCKETS,
        &REQUEST_MAX_TOKENS_BUCKET_LABELS,
    );
    assert_labels_match(
        "step_device",
        &STEP_DEVICE_BUCKETS,
        &STEP_DEVICE_BUCKET_LABELS,
    );
    assert_labels_match("step_idle", &STEP_IDLE_BUCKETS, &STEP_IDLE_BUCKET_LABELS);
    assert_labels_match(
        "step_collective_wait",
        &STEP_COLLECTIVE_WAIT_BUCKETS,
        &STEP_COLLECTIVE_WAIT_BUCKET_LABELS,
    );
    assert_labels_match(
        "engram_gather",
        &crate::engram_delivery::ENGRAM_GATHER_BUCKETS,
        &crate::engram_delivery::ENGRAM_GATHER_BUCKET_LABELS,
    );
}

fn populated_metrics_fixture(
    duplicate_sessions: bool,
) -> (
    Metrics,
    MetricsLiveReadings,
    ember_core::page_pool::PagePoolStats,
    PrefixMetricsView,
    HygieneCounters,
    front::FrontMetrics,
    EngramResidentCounters,
    PlannerSummary,
    DevicePerfSummary,
) {
    let mut m = Metrics {
        requests: 1234,
        prompt_tokens: 9_876_543,
        completion_tokens: 234_567,
        cached_tokens: 8_765_432,
        image_requests: 17,
        errors: 5,
        offline_completions: 3,
        admission_generation_regressions: 1,
        prefill_seconds: 0.123_456,
        decode_seconds: 2.5,
        ..Metrics::default()
    };
    m.time_to_first_token_seconds.observe(0.042, &TTFT_BUCKETS);
    m.inter_token_seconds.observe(0.008, &ITL_BUCKETS);
    m.decode_lanes.observe(8.0, &DECODE_LANE_BUCKETS);
    m.round_tokens.observe(12.0, &ROUND_TOKEN_BUCKETS);
    m.decode_rounds = 450;
    m.decode_round_seconds = 3.25;
    m.decode_step_lanes = 8;
    m.round_lane_total = [100, 350];
    m.round_queued = [80, 300];
    m.round_serial_by_reason[0][0] = 12;
    m.round_serial_by_reason[1][1] = 35;
    m.step_prefill_turns
        .observe(2.0, &STEP_PREFILL_TURN_BUCKETS);
    m.step_stall_us.observe(750.0, &STEP_STALL_BUCKETS_US);
    m.request_queue_wait_seconds
        .observe(0.003, &QUEUE_WAIT_BUCKETS);
    m.request_prefill_seconds
        .observe(0.08, &REQUEST_PREFILL_BUCKETS);
    m.request_prefill_tokens_per_second
        .observe(4200.0, &REQUEST_TOKENS_PER_SECOND_BUCKETS);
    m.request_decode_tokens_per_second
        .observe(512.5, &REQUEST_TOKENS_PER_SECOND_BUCKETS);
    m.request_cached_tokens
        .observe(16384.0, &REQUEST_CACHED_TOKEN_BUCKETS);
    m.request_duration_seconds
        .observe(1.75, &REQUEST_DURATION_BUCKETS);
    m.request_prompt_tokens
        .observe(32768.0, &REQUEST_PROMPT_TOKEN_BUCKETS);
    m.request_completion_tokens
        .observe(512.0, &REQUEST_COMPLETION_TOKEN_BUCKETS);
    m.request_cached_share
        .observe(0.95, &REQUEST_CACHED_SHARE_BUCKETS);
    m.request_max_tokens
        .observe(4096.0, &REQUEST_MAX_TOKENS_BUCKETS);
    m.step_device_seconds.observe(0.011, &STEP_DEVICE_BUCKETS);
    m.step_idle_seconds.observe(0.0002, &STEP_IDLE_BUCKETS);
    m.step_collective_wait_seconds
        .observe(0.00005, &STEP_COLLECTIVE_WAIT_BUCKETS);
    m.step_collective_wait_share = 0.015;
    m.unauthorized = 2;
    m.token_usage.insert(
        std::sync::Arc::from("cell-alpha"),
        TokenUsage {
            requests: 99,
            prompt_tokens: 100_000,
            completion_tokens: 4_000,
            cached_tokens: 90_000,
        },
    );
    m.token_usage.insert(
        std::sync::Arc::from("cell\"esc\\beta"),
        TokenUsage {
            requests: 1,
            prompt_tokens: 10,
            completion_tokens: 5,
            cached_tokens: 0,
        },
    );
    m.gate_degraded_total = 4;
    m.gate_degraded_by_reason = [1, 2, 0, 1];
    m.admission_classes.insert("initial", 40);
    m.admission_classes.insert("join", 120);
    m.lazy_instantiations
        .insert("packed-speculative8x8\"test".to_string(), 2);
    m.kv_pool_growth_ended = 1;
    m.prefix_refused_restores = 2;
    m.prefix_refused_snapshots = 3;
    m.mtp_prefill_ladders = 88;
    m.mtp_prefill_closing_rungs = 11;
    m.reply_rows_stored = 44;
    m.reply_tokens_stored = 12_345;
    m.reply_rows_skipped = 6;
    m.reply_skips_by_reason.insert("no_scratch", 4);
    m.reply_skips_by_reason.insert("too_short", 2);
    m.reply_rows_refused = 1;
    m.reply_rows_taken_over = 20;
    m.reply_rows_folded = 15;
    m.reply_snapshot_us = 18_750;
    m.session_admission_hits = 500;
    m.session_admission_misses = 25;
    m.session_hit_tokens = 7_000_000;
    m.session_miss_tokens = 250_000;
    m.session_suffix_tokens = 500_000;
    m.session_index_builds = 525;
    m.session_extensions = 300;
    m.session_extension_tokens = 300_000;
    m.session_extension_pages = 2345;
    m.session_extension_refusals = 2;
    m.session_row_reuses = 250;
    m.session_row_reuse_invalidations = 1;
    m.session_shared_reads = 90;
    m.session_replaced = 10;
    m.session_evictions = 7;
    m.session_world_misses = 4;
    m.session_store_suppressed.insert("pinned", 3);

    let mut gather_hist = Histogram::default();
    gather_hist.observe(0.000_05, &crate::engram_delivery::ENGRAM_GATHER_BUCKETS);
    let readings = MetricsLiveReadings {
        malformed_reads: 7,
        active_requests: 12,
        active_decode_lanes: 7,
        active_prefill_lanes: 5,
        queue_rejections: 3,
        pending_jobs: 4,
        admission_waves: 90,
        admission_wave_lanes: 450,
        admission_waited_us_total: 123_456,
        admission_waited_us_max: 9_876,
        journal_counters: Some([
            ("ember_journal_records_written_total", "counter", 77),
            ("ember_journal_records_dropped_total", "counter", 1),
            ("ember_journal_bytes_written_total", "counter", 99_999),
        ]),
        engram_gather: Some(EngramGatherSnapshot {
            histogram: gather_hist,
            max_seconds: 0.0042,
            rows: 4096,
            major_faults: 2,
        }),
        peer_block_cache_pages: Some((4_023, 3_910)),
        phase: Default::default(),
        dual_mode: None,
        wide_rebalance: None,
    };
    let pool_stats = ember_core::page_pool::PagePoolStats {
        capacity: 4096,
        in_use: 1024,
        free: 3072,
        watermark: 2048,
        leases: 500,
        pages_leased: 25_000,
        refusals: 2,
        last_lease_pages: 64,
        max_lease_pages: 512,
        reserved_pages: 1,
        pages_cleared_on_reuse: 0,
        alias_pages_cleared: 0,
    };
    let mut counters = PrefixMetrics {
        hits: 496,
        misses: 29,
        stores: 50,
        evictions: 8,
        invalidations: 2,
        releases: 1,
        hook_faults: 0,
        bypasses: 3,
        reused_tokens: 6_900_000,
        reused_pages: 53_906,
        reply_released: 12,
        ..PrefixMetrics::default()
    };
    counters.reply_evictions.insert("capacity", 5);
    counters.reply_evictions.insert("superseded", 4);
    counters.row_evictions.insert("reply_leaf", 9);
    counters.row_evictions_unused.insert("reply_leaf", 3);
    counters.refusals.insert("media_bypass", 2);
    let sessions = if duplicate_sessions {
        vec![(1, 1024), (2, 2048), (1, 4096), (-1, 512)]
    } else {
        vec![(-1, 512), (1, 1024), (2, 2048), (15, 65_536)]
    };
    let prefix = PrefixMetricsView {
        counters,
        entries: 4,
        pages_live: 1500,
        pages_capacity: Some(4096),
        cache_bytes: 1_500_000_000,
        cache_bytes_capacity: Some(4_096_000_000),
        tickets_live: 6,
        tickets_tracked: 64,
        snapshot_rows_reserved: 5,
        snapshot_backing_pages: 165,
        pinned_pages: 300,
        session_cache: true,
        resident_tokens: 69_120,
        sessions,
        overflow: Some(OverflowMetrics {
            resident_exact: 12,
            resident_reply: 4,
            resident_host: 6,
            rows: 64,
            host_rows: 32,
            declared: 96,
            no_scratch_stores: 1,
            demotions: 20,
            host_demotions: 8,
            restores_exact: 15,
            restores_reply: 3,
            host_restores: 5,
            evicted_exact: 2,
            scratch_admissions: 1,
        }),
    };
    let hygiene = HygieneCounters {
        active: true,
        pages_cleared_on_reuse: 111,
        alias_pages_cleared: 22,
        reserved_pages: 1,
    };
    let front = front::FrontMetrics {
        connections_active: 9,
        connection_rejections: 2,
        connection_rejections_dropped: 1,
        http_timeouts: 3,
        unbounded: true,
    };
    let resident = EngramResidentCounters {
        active: true,
        state: "done",
        total_bytes: 10_000_000_000,
        warmed_bytes: 10_000_000_000,
        resident_bytes: 9_500_000_000,
        locked_bytes: 8_000_000_000,
        settle_rounds: 2,
        rewarmed_bytes: 128_000_000,
        unsettled_bytes: 0,
    };
    let mut summary = PlannerSummary::default();
    for lanes in [1, 4, 8, 16] {
        summary.begin_round(lanes);
        summary.note_spec(
            lanes,
            8,
            lanes * 8,
            lanes * 5,
            lanes == 1,
            ShapeFamily::Fused,
        );
        summary.note_spec(lanes, 4, lanes * 4, lanes * 3, false, ShapeFamily::Verify);
        summary.note_spec(lanes, 4, lanes * 4, 0, false, ShapeFamily::Proposal);
        summary.note_dense(lanes);
        if lanes > 1 {
            summary.note_device_window();
        }
        summary.finish_round(true);
    }
    let mut dev = DevicePerf::default();
    dev.record(1, Shape::spec(1, 8, 8), 9_000, 7_500, 800);
    dev.record(
        8,
        Shape::split(ShapeFamily::Verify, 8, 8, 64),
        18_000,
        15_200,
        1_400,
    );
    dev.record(8, Shape::Dense, 22_000, 19_000, 1_100);
    dev.record(1, Shape::Prefill, 45_000, 41_000, 2_000);
    let perf = dev.summary(None, 0);
    (
        m, readings, pool_stats, prefix, hygiene, front, resident, summary, perf,
    )
}

#[test]
fn direct_metrics_json_string_matches_dom_byte_for_byte_across_all_sections() {
    // 1. Minimal default boot.
    let m = Metrics::default();
    let readings = MetricsLiveReadings::capture(&m);
    let front = front::FrontMetrics {
        connections_active: 0,
        connection_rejections: 0,
        connection_rejections_dropped: 0,
        http_timeouts: 0,
        unbounded: false,
    };
    let dom = render_metrics_json_with_readings(
        &m,
        &readings,
        None,
        None,
        HygieneCounters::default(),
        front,
        EngramResidentCounters::default(),
    )
    .to_string();
    let mut direct = String::new();
    direct.push('{');
    write_metrics_json_fields_with_readings(
        &mut direct,
        &m,
        &readings,
        None,
        None,
        HygieneCounters::default(),
        front,
        EngramResidentCounters::default(),
    );
    direct.push('}');
    assert_eq!(direct, dom, "minimal boot JSON parity");

    // 2. Full production fixture (both sorted unique and duplicate synthetic sessions).
    for dup in [false, true] {
        let (m, readings, pool_stats, prefix, hygiene, front, resident, summary, perf) =
            populated_metrics_fixture(dup);
        let mut dom_val = render_metrics_json_with_readings(
            &m,
            &readings,
            Some(pool_stats),
            Some(&prefix),
            hygiene,
            front,
            resident,
        );
        summary.render_json(&mut dom_val);
        perf.render_json(&mut dom_val);
        let dom_str = dom_val.to_string();

        let mut direct_str = String::new();
        direct_str.push('{');
        let has = write_metrics_json_fields_with_readings(
            &mut direct_str,
            &m,
            &readings,
            Some(pool_stats),
            Some(&prefix),
            hygiene,
            front,
            resident,
        );
        let has = summary.write_json_entries(&mut direct_str, has);
        perf.write_json_entries(&mut direct_str, has);
        direct_str.push('}');
        assert_eq!(direct_str, dom_str, "full fixture JSON parity (dup={dup})");

        // Snapshot deferred renderer parity too.
        let input = MetricsSnapshotInput {
            metrics: m.clone_for_snapshot(),
            readings: readings.clone(),
            pool_stats: Some(pool_stats),
            prefix: Some(prefix.clone()),
            hygiene,
            front,
            summary: Some(summary.clone()),
            perf: Some(perf.clone()),
        };
        let mut snap_dom = render_metrics_json_with_readings(
            &input.metrics,
            &input.readings,
            input.pool_stats,
            input.prefix.as_ref(),
            input.hygiene,
            input.front,
            EngramResidentCounters::default(),
        );
        summary.render_json(&mut snap_dom);
        perf.render_json(&mut snap_dom);
        assert_eq!(
            input.render_json_string_with_pending(input.pending_jobs()),
            snap_dom.to_string(),
            "snapshot JSON parity (dup={dup})"
        );
    }

    // 3. Direct serving wrapper + digest_json / digest_json_string parity.
    let mut m2 = Metrics::default();
    assert_eq!(
        digest_json_string(&m2),
        digest_json(&m2).to_string(),
        "empty LazyDigest parity"
    );
    m2.digest.freeze_clock();
    assert_eq!(
        digest_json_string(&m2),
        digest_json(&m2).to_string(),
        "frozen LazyDigest parity"
    );
    let pool = PagePool::new(128);
    let (_, _, _, prefix, hygiene, _, resident, summary, perf) = populated_metrics_fixture(false);
    let (direct_json, dom_json) = render_metrics_json_parity_pair(
        &m2,
        Some(&pool),
        Some(&prefix),
        hygiene,
        resident,
        Some(&summary),
        Some(&perf),
    );
    assert_eq!(
        direct_json,
        dom_json.to_string(),
        "metrics_json_string_serving_with_summaries parity"
    );
}

#[test]
fn active_requests_tracks_prefill_to_decode_phase_and_drop_cleanup() {
    let m = Metrics::default();
    let mut a = ActiveRequests::enter(&m);
    let b = ActiveRequests::enter(&m);
    assert_eq!(
        m.active_requests.load(std::sync::atomic::Ordering::Relaxed),
        2
    );
    assert_eq!(
        m.active_prefill_lanes
            .load(std::sync::atomic::Ordering::Relaxed),
        2
    );
    assert_eq!(
        m.active_decode_lanes
            .load(std::sync::atomic::Ordering::Relaxed),
        0
    );

    a.enter_decode();
    // Idempotent second call must not double-shift gauges.
    a.enter_decode();
    assert_eq!(
        m.active_requests.load(std::sync::atomic::Ordering::Relaxed),
        2
    );
    assert_eq!(
        m.active_prefill_lanes
            .load(std::sync::atomic::Ordering::Relaxed),
        1
    );
    assert_eq!(
        m.active_decode_lanes
            .load(std::sync::atomic::Ordering::Relaxed),
        1
    );

    let snap =
        MetricsSnapshotInput::capture(&m, None, None, HygieneCounters::default(), None, None);
    let prom = snap.render_prometheus_with_pending(6);
    assert!(prom.contains("\nember_active_decode_lanes 1\n"), "{prom}");
    assert!(prom.contains("\nember_queued_prefill_lanes 7\n"), "{prom}");
    let json: serde_json::Value =
        serde_json::from_str(&snap.render_json_string_with_pending(6)).unwrap();
    assert_eq!(json["ember_active_decode_lanes"], 1);
    assert_eq!(json["ember_queued_prefill_lanes"], 7);

    drop(b);
    assert_eq!(
        m.active_requests.load(std::sync::atomic::Ordering::Relaxed),
        1
    );
    assert_eq!(
        m.active_prefill_lanes
            .load(std::sync::atomic::Ordering::Relaxed),
        0
    );
    assert_eq!(
        m.active_decode_lanes
            .load(std::sync::atomic::Ordering::Relaxed),
        1
    );

    drop(a);
    assert_eq!(
        m.active_requests.load(std::sync::atomic::Ordering::Relaxed),
        0
    );
    assert_eq!(
        m.active_prefill_lanes
            .load(std::sync::atomic::Ordering::Relaxed),
        0
    );
    assert_eq!(
        m.active_decode_lanes
            .load(std::sync::atomic::Ordering::Relaxed),
        0
    );
}

#[test]
fn unique_snapshot_backing_pages_deduplicates_cached_and_reserved_ranges() {
    // Direct union deduplication of overlapping, empty, and disjoint ranges.
    assert_eq!(
        super::cache_admit::unique_alias_range_pages(vec![
            (100, 133), // 33 pages
            (130, 163), // overlaps 130..133 -> +30 unique (63)
            (0, 0),     // overflow / non-aliased -> +0
            (200, 233), // disjoint -> +33 (96)
            (100, 133), // exact duplicate -> +0
        ]),
        96
    );
    // Reserved snapshot slots resolve through `snapshot_alias_at` without duplicating
    // when cached is empty or overlapping.
    let cached = std::collections::VecDeque::new();
    let mut reserved = std::collections::BTreeSet::new();
    reserved.insert(10); // alias 100..133 (33)
    reserved.insert(11); // alias 130..163 (+30 = 63)
    reserved.insert(12); // alias 0..0 (+0)
    reserved.insert(13); // alias 200..233 (+33 = 96)
    let aliases = vec![100..133, 130..163, 0..0, 200..233];
    assert_eq!(
        super::cache_admit::unique_snapshot_backing_pages(&cached, &reserved, 10, &aliases),
        96
    );
}

#[test]
fn peer_block_cache_gauges_emit_zero_unconditionally_when_attached() {
    let mut m = Metrics::default();
    assert_eq!(
        MetricsLiveReadings::capture(&m).peer_block_cache_pages,
        None
    );
    let pbc =
        std::sync::Arc::new(crate::dual_mode::peer_block_cache::PeerBlockCacheMetrics::default());
    m.peer_block_cache = Some(std::sync::Arc::clone(&pbc));
    assert_eq!(
        MetricsLiveReadings::capture(&m).peer_block_cache_pages,
        Some((0, 0))
    );
    let pool_stats = ember_core::page_pool::PagePool::new(16).stats();
    let snap = MetricsSnapshotInput::capture(
        &m,
        Some(pool_stats),
        None,
        HygieneCounters::default(),
        None,
        None,
    );
    let prom = snap.render_prometheus_with_pending(0);
    assert!(prom.contains("ember_dual_mode_peer_block_cache_pages 0\n"));
    assert!(prom.contains("ember_dual_mode_peer_block_cache_reclaimable_pages 0\n"));
    let json = snap.render_json_string_with_pending(0);
    assert!(json.contains("\"ember_dual_mode_peer_block_cache_pages\":0"));
    assert!(json.contains("\"ember_dual_mode_peer_block_cache_reclaimable_pages\":0"));
}

#[test]
fn record_timing_batched_itl_matches_observe_bit_exact_across_boundaries_and_specials() {
    let started = std::time::Instant::now();
    let mut timing = LaneTiming::default();
    // Test exact lower/upper/interior values around every ITL_BUCKETS edge
    // plus zero, negative zero, overflow (> 2.56 s), +Inf, and NaN.
    for &b in &ITL_BUCKETS {
        let ms = b * 1000.0;
        timing.itl_ms.push(ms - 1e-6);
        timing.itl_ms.push(ms);
        timing.itl_ms.push(ms + 1e-6);
    }
    timing.itl_ms.extend_from_slice(&[
        0.0,
        -0.0,
        0.5,
        15.25,
        2_560.0,
        5_000.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ]);

    let mut got = Metrics::default();
    let mut expected = Metrics::default();
    record_timing(&mut got, &timing, started);
    for &itl_ms in &timing.itl_ms {
        expected
            .inter_token_seconds
            .observe(itl_ms / 1000.0, &ITL_BUCKETS);
    }
    assert_eq!(
        got.inter_token_seconds.buckets,
        expected.inter_token_seconds.buckets
    );
    assert_eq!(
        got.inter_token_seconds.count,
        expected.inter_token_seconds.count
    );
    assert_eq!(
        got.inter_token_seconds.sum.to_bits(),
        expected.inter_token_seconds.sum.to_bits()
    );

    // Also verify NaN leaves buckets untouched while updating count/sum identically.
    let mut nan_timing = LaneTiming::default();
    nan_timing.itl_ms.push(f64::NAN);
    let mut got_nan = Metrics::default();
    let mut exp_nan = Metrics::default();
    record_timing(&mut got_nan, &nan_timing, started);
    exp_nan
        .inter_token_seconds
        .observe(f64::NAN / 1000.0, &ITL_BUCKETS);
    assert_eq!(
        got_nan.inter_token_seconds.buckets,
        exp_nan.inter_token_seconds.buckets
    );
    assert_eq!(
        got_nan.inter_token_seconds.count,
        exp_nan.inter_token_seconds.count
    );
    assert!(got_nan.inter_token_seconds.sum.is_nan());
}

#[test]
fn prometheus_prefix_row_evictions_emit_single_help_and_type_headers() {
    let m = Metrics::default();
    let mut counters = PrefixMetrics::default();
    counters.row_evictions.insert("reply_leaf", 3);
    counters.row_evictions.insert("exact_boundary", 2);
    counters.row_evictions.insert("shared_head", 1);
    counters.row_evictions_unused.insert("reply_leaf", 1);
    let view = PrefixMetricsView {
        counters,
        entries: 0,
        pages_live: 0,
        pages_capacity: None,
        cache_bytes: 0,
        cache_bytes_capacity: None,
        tickets_live: 0,
        tickets_tracked: 0,
        snapshot_rows_reserved: 0,
        snapshot_backing_pages: 0,
        pinned_pages: 0,
        session_cache: false,
        resident_tokens: 0,
        sessions: Vec::new(),
        overflow: None,
    };
    let body = metrics_body_full(&m, None, Some(&view));
    assert_eq!(
        body.matches("# HELP ember_prefix_rows_evicted_total ")
            .count(),
        1,
        "must emit # HELP ember_prefix_rows_evicted_total exactly once"
    );
    assert_eq!(
        body.matches("# TYPE ember_prefix_rows_evicted_total counter")
            .count(),
        1,
        "must emit # TYPE ember_prefix_rows_evicted_total exactly once"
    );
    assert_eq!(
        body.matches("# HELP ember_prefix_rows_evicted_unused_total ")
            .count(),
        1,
        "must emit # HELP ember_prefix_rows_evicted_unused_total exactly once"
    );
    assert_eq!(
        body.matches("# TYPE ember_prefix_rows_evicted_unused_total counter")
            .count(),
        1,
        "must emit # TYPE ember_prefix_rows_evicted_unused_total exactly once"
    );
    assert!(body.contains("ember_prefix_rows_evicted_total{kind=\"reply_leaf\"} 3\n"));
    assert!(body.contains("ember_prefix_rows_evicted_total{kind=\"exact_boundary\"} 2\n"));
    assert!(body.contains("ember_prefix_rows_evicted_total{kind=\"shared_head\"} 1\n"));
    assert!(body.contains("ember_prefix_rows_evicted_unused_total{kind=\"reply_leaf\"} 1\n"));
}

#[test]
fn prometheus_reply_skip_reason_samples_stay_with_their_metric_family() {
    let mut m = Metrics {
        reply_rows_skipped: 6,
        ..Metrics::default()
    };
    m.reply_skips_by_reason.insert("no_scratch", 4);
    m.reply_skips_by_reason.insert("too_short", 2);
    let mut counters = PrefixMetrics::default();
    counters.reply_evictions.insert("capacity", 3);
    let view = PrefixMetricsView {
        counters,
        entries: 0,
        pages_live: 0,
        pages_capacity: None,
        cache_bytes: 0,
        cache_bytes_capacity: None,
        tickets_live: 0,
        tickets_tracked: 0,
        snapshot_rows_reserved: 0,
        snapshot_backing_pages: 0,
        pinned_pages: 0,
        session_cache: false,
        resident_tokens: 0,
        sessions: Vec::new(),
        overflow: None,
    };
    let body = metrics_body_full(&m, None, Some(&view));
    let skipped_type = body
        .find("# TYPE ember_reply_rows_skipped_by_reason_total counter\n")
        .expect("skipped-by-reason TYPE");
    let no_scratch = body
        .find("ember_reply_rows_skipped_by_reason_total{reason=\"no_scratch\"} 4\n")
        .expect("no_scratch sample");
    let too_short = body
        .find("ember_reply_rows_skipped_by_reason_total{reason=\"too_short\"} 2\n")
        .expect("too_short sample");
    let continued_help = body
        .find("# HELP ember_reply_rows_continued_total ")
        .expect("continued HELP");
    let evicted_type = body
        .find("# TYPE ember_reply_rows_evicted_total counter\n")
        .expect("evicted TYPE");
    let evicted_capacity = body
        .find("ember_reply_rows_evicted_total{reason=\"capacity\"} 3\n")
        .expect("capacity eviction sample");
    assert!(
        skipped_type < no_scratch && skipped_type < too_short,
        "samples must follow their TYPE line"
    );
    assert!(
        no_scratch < continued_help && too_short < continued_help,
        "samples must stay inside their family before the next HELP"
    );
    assert!(
        no_scratch < evicted_type && too_short < evicted_type,
        "samples must not split the next metric family"
    );
    assert!(
        evicted_type < evicted_capacity,
        "evicted samples must follow their own TYPE line"
    );
}

#[test]
fn record_answer_warm_lookup_updates_existing_token_without_cloning_arc() {
    let mut m = Metrics::default();
    let tok: std::sync::Arc<str> = std::sync::Arc::from("bench-key");
    record_answer(&mut m, 100, 20, 50, 1, Some(&tok));
    let strong_after_first = std::sync::Arc::strong_count(&tok);
    record_answer(&mut m, 200, 40, 100, 0, Some(&tok));
    assert_eq!(std::sync::Arc::strong_count(&tok), strong_after_first);
    let usage = m.token_usage.get(&tok).unwrap();
    assert_eq!(usage.requests, 2);
    assert_eq!(usage.prompt_tokens, 300);
    assert_eq!(usage.completion_tokens, 60);
    assert_eq!(usage.cached_tokens, 150);
}

#[test]
fn metrics_json_includes_overflow_tier_series() {
    let (m, readings, pool_stats, prefix, hygiene, front, resident, _, _) =
        populated_metrics_fixture(false);
    let expected = [
        ("ember_snapshot_overflow_rows{kind=\"exact\"}", 12i64),
        ("ember_snapshot_overflow_rows{kind=\"reply\"}", 4),
        ("ember_snapshot_overflow_rows_capacity", 64),
        ("ember_snapshot_overflow_declared_rows", 96),
        ("ember_snapshot_overflow_host_rows_capacity", 32),
        ("ember_snapshot_overflow_host_rows", 6),
        (
            "ember_snapshot_overflow_no_scratch_total{direction=\"store\"}",
            1,
        ),
        ("ember_snapshot_overflow_demotions_total", 20),
        ("ember_snapshot_overflow_host_demotions_total", 8),
        ("ember_snapshot_overflow_restores_total{kind=\"exact\"}", 15),
        ("ember_snapshot_overflow_restores_total{kind=\"reply\"}", 3),
        ("ember_snapshot_overflow_host_restores_total", 5),
        ("ember_snapshot_overflow_evicted_total{kind=\"exact\"}", 2),
        ("ember_snapshot_overflow_scratch_admissions_total", 1),
    ];

    let prom = metrics_body_full(&m, None, Some(&prefix));
    for (series, value) in expected {
        let sample = format!("{series} {value}\n");
        assert!(prom.contains(&sample), "Prometheus lacks {sample:?}");
    }

    let mut direct = String::new();
    direct.push('{');
    let has = write_metrics_json_fields_with_readings(
        &mut direct,
        &m,
        &readings,
        Some(pool_stats),
        Some(&prefix),
        hygiene,
        front,
        resident,
    );
    assert!(has, "the populated fixture writes JSON fields");
    direct.push('}');
    let direct: serde_json::Value = serde_json::from_str(&direct).expect("direct JSON parses");
    let dom = render_metrics_json_with_readings(
        &m,
        &readings,
        Some(pool_stats),
        Some(&prefix),
        hygiene,
        front,
        resident,
    );
    for (series, value) in expected {
        assert_eq!(
            direct.get(series).and_then(serde_json::Value::as_i64),
            Some(value),
            "direct JSON lacks overflow series {series}"
        );
        assert_eq!(
            dom.get(series).and_then(serde_json::Value::as_i64),
            Some(value),
            "DOM JSON lacks overflow series {series}"
        );
    }
}

#[test]
#[ignore = "CPU A/B microbenchmark for batched ITL record_timing on 4096-token completions"]
fn bench_record_timing_4k_tokens() {
    let started = std::time::Instant::now();
    let mut timing = LaneTiming::default();
    let mut x = 0x1234_5678_9abc_def0u64;
    for _ in 0..4096 {
        x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
        // Realistic speculative/dense ITL spread: 0.1 ms to 120 ms.
        let ms = ((x >> 48) as f64) * (120.0 / 65536.0);
        timing.itl_ms.push(ms);
    }
    let iters = 5_000u32;

    let mut m_new = Metrics::default();
    for _ in 0..100 {
        record_timing(&mut m_new, std::hint::black_box(&timing), started);
    }
    m_new = Metrics::default();
    let t0 = std::time::Instant::now();
    for _ in 0..iters {
        record_timing(&mut m_new, std::hint::black_box(&timing), started);
    }
    let new_ns = t0.elapsed().as_secs_f64() * 1e9 / f64::from(iters);

    let mut m_ref = Metrics::default();
    let t1 = std::time::Instant::now();
    for _ in 0..iters {
        for &itl_ms in std::hint::black_box(&timing.itl_ms) {
            m_ref
                .inter_token_seconds
                .observe(itl_ms / 1000.0, &ITL_BUCKETS);
        }
    }
    let ref_ns = t1.elapsed().as_secs_f64() * 1e9 / f64::from(iters);

    assert_eq!(
        m_new.inter_token_seconds.buckets,
        m_ref.inter_token_seconds.buckets
    );
    assert_eq!(
        m_new.inter_token_seconds.count,
        m_ref.inter_token_seconds.count
    );
    assert_eq!(
        m_new.inter_token_seconds.sum.to_bits(),
        m_ref.inter_token_seconds.sum.to_bits()
    );
    eprintln!(
        "BENCH_METRICS record_timing_4096 ref_ns={ref_ns:.1} new_ns={new_ns:.1} speedup={:.2}x",
        ref_ns / new_ns
    );
}
