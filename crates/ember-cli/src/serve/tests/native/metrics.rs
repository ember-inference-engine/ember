//! The metrics surface: admission, front, g0, per-request and timeline series in both formats.
use super::*;

/// The decode-round series are exported on both arms and derived from one
/// record call: a dense step and a speculative round feed the same lane,
/// token and round-rate numbers, so a speculative boot's scrape is not zero.
#[test]
fn a_decode_round_feeds_the_lane_token_and_rate_series() {
    let mut metrics = Metrics::default();
    record_decode_round(&mut metrics, 4, 3, 2_000);
    record_decode_round(&mut metrics, 1, 1, 1_000);
    assert_eq!(metrics.decode_lanes.count, 2);
    assert_eq!(metrics.decode_lanes.sum, 5.0, "4 + 1 lanes");
    assert_eq!(metrics.round_tokens.count, 2);
    assert_eq!(metrics.round_tokens.sum, 4.0, "3 + 1 tokens");
    assert_eq!(metrics.decode_rounds, 2);
    assert_eq!(metrics.decode_step_lanes, 1, "the last round's width");
    // Two rounds in 3 ms of measured round time, not wall time.
    let rate = decode_rounds_per_second(&metrics);
    assert!((rate - 2.0 / 0.003).abs() < 1e-6, "{rate}");

    let body = metrics_body_with_pool(&metrics, None);
    assert!(
        body.contains("# TYPE ember_round_tokens histogram"),
        "{body}"
    );
    assert!(body.contains("ember_round_tokens_count 2"), "{body}");
    assert!(body.contains("ember_round_tokens_sum 4"), "{body}");
    assert!(
        body.contains("# TYPE ember_decode_rounds_per_second gauge"),
        "{body}"
    );
    assert!(body.contains("ember_decode_lanes_count 2"), "{body}");
    let json = metrics_json(&metrics, None);
    assert_eq!(json["ember_round_tokens_count"], serde_json::json!(2));
    assert_eq!(json["ember_round_tokens_sum"], serde_json::json!(4.0));
    assert_eq!(json["ember_decode_lanes_sum"], serde_json::json!(5.0));
}

/// A cohort admitted into freed slots at a decode boundary is its own wave:
/// it carries the count and the oldest admitted job's real wait, and an
/// empty boundary records nothing. This is the second `[4]` of a `[4,4]`
/// barrier burst.
#[test]
fn continuous_admission_cohort_has_its_own_wait() {
    if !super::run_isolated_test() {
        return;
    }
    use std::sync::atomic::Ordering::Relaxed;
    let waves_before = ADMISSION_WAVES.load(Relaxed);
    let lanes_before = ADMISSION_WAVE_LANES.load(Relaxed);
    let base = std::time::Instant::now();
    let waited = trace_continuous_cohort(
        false,
        4,
        2,
        4,
        Some(base - std::time::Duration::from_micros(1_500)),
        base,
    );
    assert_eq!(waited, std::time::Duration::from_micros(1_500));
    assert!(ADMISSION_WAVES.load(Relaxed) > waves_before);
    assert!(
        ADMISSION_WAVE_LANES.load(Relaxed) >= lanes_before + 2,
        "only the two new lanes are counted; survivors are already counted"
    );
    assert!(ADMISSION_WAITED_US_MAX.load(Relaxed) >= 1_500);

    assert_eq!(
        trace_continuous_cohort(false, 4, 0, 4, None, base),
        std::time::Duration::ZERO
    );
}

/// The admission series are exported in both formats and advance with a
/// recorded wave. Absolute values are not asserted: tests share the
/// process-wide counters and run in parallel.
#[test]
fn admission_waves_are_exported_in_both_metrics_formats() {
    if !super::run_isolated_test() {
        return;
    }
    use std::sync::atomic::Ordering::Relaxed;
    let waves_before = ADMISSION_WAVES.load(Relaxed);
    let lanes_before = ADMISSION_WAVE_LANES.load(Relaxed);
    let total_before = ADMISSION_WAITED_US_TOTAL.load(Relaxed);
    let max_before = ADMISSION_WAITED_US_MAX.load(Relaxed);
    record_admission_wave(false, 4, std::time::Duration::from_micros(1_234));

    let body = metrics_body_with_pool(&Metrics::default(), None);
    let value = |name: &str| -> u64 {
        body.lines()
            .find_map(|line| line.strip_prefix(&format!("{name} ")))
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or_else(|| panic!("missing {name} in\n{body}"))
    };
    assert!(
        body.contains("# TYPE ember_admission_queue_depth gauge"),
        "{body}"
    );
    assert!(
        body.contains("# TYPE ember_admission_waves_total counter"),
        "{body}"
    );
    value("ember_admission_queue_depth");
    assert!(value("ember_admission_waves_total") > waves_before);
    assert!(value("ember_admission_wave_lanes_total") > lanes_before);
    assert!(value("ember_admission_waited_microseconds_total") > total_before);
    assert!(value("ember_admission_waited_microseconds_max") >= max_before.max(1_234));

    let json = metrics_json(&Metrics::default(), None);
    for key in [
        "ember_admission_queue_depth",
        "ember_admission_waves_total",
        "ember_admission_wave_lanes_total",
        "ember_admission_waited_microseconds_total",
        "ember_admission_waited_microseconds_max",
    ] {
        assert!(json.get(key).is_some(), "missing {key} in {json}");
    }
}

/// The epoch witness is one admission series, so a reader of either
/// `/metrics` form sees it under the same name (review 385 note 1;
/// `docs/85` records the format contract).
#[test]
fn the_epoch_regression_witness_is_exported_in_both_metrics_formats() {
    let metrics = Metrics {
        admission_generation_regressions: 7,
        ..Metrics::default()
    };
    let body = metrics_body(&metrics);
    assert!(
        body.lines()
            .any(|line| line == "ember_admission_generation_regressions_total 7"),
        "missing the epoch witness in\n{body}"
    );
    let json = metrics_json(&metrics, None);
    assert_eq!(
        json["ember_admission_generation_regressions_total"],
        serde_json::json!(7)
    );
}

#[test]
fn front_metrics_are_exported_in_both_formats() {
    let bounded = front::FrontMetrics {
        connections_active: 5,
        connection_rejections: 7,
        connection_rejections_dropped: 2,
        http_timeouts: 3,
        unbounded: false,
    };
    let body = metrics_body_full_with_front(&Metrics::default(), None, None, bounded);
    let json = metrics_json_full_with_front(&Metrics::default(), None, None, bounded);
    for (name, value) in [
        ("ember_connections_active", 5),
        ("ember_connection_rejections_total", 7),
        ("ember_connection_rejections_dropped_total", 2),
        ("ember_http_timeouts_total", 3),
    ] {
        assert!(
            body.lines().any(|line| line == format!("{name} {value}")),
            "missing {name} {value} in\n{body}"
        );
        assert_eq!(json[name], serde_json::json!(value), "json {name}");
    }
    assert!(body.contains("# TYPE ember_connections_active gauge"));
    assert!(!body.contains("limit=\"unbounded\""), "{body}");

    let unbounded = front::FrontMetrics {
        unbounded: true,
        ..bounded
    };
    let body = metrics_body_full_with_front(&Metrics::default(), None, None, unbounded);
    let json = metrics_json_full_with_front(&Metrics::default(), None, None, unbounded);
    assert!(
        body.lines()
            .any(|line| line == "ember_connections_active{limit=\"unbounded\"} 5"),
        "missing unbounded label in\n{body}"
    );
    assert_eq!(
        json["ember_connections_active{limit=\"unbounded\"}"],
        serde_json::json!(5)
    );
}

/// The four G0 metrics (`docs/520`, FLIPCHECK risk 12) are present in both
/// `/metrics` documents from the first scrape and name the source they
/// measure. The class series is emitted for all three classes even when a
/// boot never formed one: a replay reads a delta, and a missing series is
/// indistinguishable from a class that did not occur.
#[test]
fn g0_metrics_are_exported_in_both_formats() {
    let zero = metrics_body(&Metrics::default());
    for class in ["initial", "join", "single"] {
        assert!(
            zero.contains(&format!(
                "ember_admission_class_total{{class=\"{class}\"}} 0"
            )),
            "the zero document is missing {class}:\n{zero}"
        );
    }
    for name in [
        "ember_decode_lanes",
        "ember_step_prefill_turns",
        "ember_step_stall_us",
    ] {
        assert!(
            zero.contains(&format!("# TYPE {name} histogram")),
            "the zero document is missing {name}:\n{zero}"
        );
        assert!(
            zero.contains(&format!("{name}_bucket{{le=\"+Inf\"}} 0")),
            "the zero document is missing {name}'s +Inf: {zero}"
        );
    }

    let mut m = Metrics::default();
    m.decode_lanes.observe(32.0, &DECODE_LANE_BUCKETS);
    m.decode_lanes.observe(8.0, &DECODE_LANE_BUCKETS);
    m.step_prefill_turns
        .observe(2.0, &STEP_PREFILL_TURN_BUCKETS);
    m.step_stall_us.observe(1_500.0, &STEP_STALL_BUCKETS_US);
    m.admission_classes.insert("initial", 4);
    m.admission_classes.insert("join", 1);
    m.admission_classes.insert("single", 2);
    let body = metrics_body(&m);
    let json = metrics_json(&m, None);
    for (name, value) in [
        ("ember_decode_lanes_count", 2_u64),
        ("ember_step_prefill_turns_count", 1),
        ("ember_step_stall_us_count", 1),
        ("ember_admission_class_total{class=\"initial\"}", 4),
        ("ember_admission_class_total{class=\"join\"}", 1),
        ("ember_admission_class_total{class=\"single\"}", 2),
    ] {
        assert!(
            body.contains(&format!("\n{name} {value}\n")),
            "Prometheus is missing {name}={value}:\n{body}"
        );
        assert_eq!(json[name], serde_json::json!(value), "json {name}");
    }
    assert_eq!(
        json["ember_decode_lanes_sum"],
        serde_json::json!(40.0),
        "two steps, 32 + 8 lanes"
    );
    assert!(
        body.contains("ember_decode_lanes_bucket{le=\"16\"} 1"),
        "the 16-lane bucket counts only the 8-lane step:\n{body}"
    );
    assert!(
        body.contains("ember_decode_lanes_bucket{le=\"32\"} 2"),
        "the widest bound holds both steps:\n{body}"
    );
    assert!(
        body.contains("ember_step_stall_us_bucket{le=\"2500\"} 1"),
        "1500 us lands in the 2500 bucket:\n{body}"
    );
    assert_eq!(json["ember_step_stall_us_sum"], serde_json::json!(1_500.0));
}

/// #559's per-request series are present from the first scrape in both
/// formats, take one observation from one `RequestRecord`, and carry the
/// numbers that record's line prints. The TTFT series is the existing one.
#[test]
fn per_request_series_are_exported_in_both_formats() {
    let zero = metrics_body(&Metrics::default());
    for name in [
        "ember_request_queue_wait_seconds",
        "ember_request_prefill_seconds",
        "ember_request_prefill_tokens_per_second",
        "ember_request_decode_tokens_per_second",
        "ember_request_cached_tokens",
    ] {
        assert!(
            zero.contains(&format!("# TYPE {name} histogram")),
            "the zero document is missing {name}:\n{zero}"
        );
        assert!(
            zero.contains(&format!("{name}_bucket{{le=\"+Inf\"}} 0")),
            "the zero document is missing {name}'s +Inf:\n{zero}"
        );
    }
    assert!(
        zero.contains("# TYPE ember_decode_step_lanes gauge"),
        "the zero document is missing the step-width gauge:\n{zero}"
    );

    let record = crate::serve_log::RequestRecord {
        rank: 0,
        id: "chatcmpl-1",
        prompt: 1_000,
        cached: 800,
        prefill: 200,
        prefill_us: 100_000,
        prefill_measured: true,
        join_runnable: 3,
        queue_us: 2_000,
        ttft_us: 150_000,
        ttft_measured: true,
        first_content_us: 150_000,
        first_content_measured: true,
        out: 51,
        decode_us: 500_000,
        width_min: 4,
        width_max: 8,
        gate_degrades: 0,
        gate_degrade_reason: None,
        finish: "stop",
        extras: crate::serve_log::RequestExtras::answered("replay-model"),
        internal: false,
    };
    // The line is the record; a reader parses exactly this text.
    assert_eq!(
        record.line(),
        "[ request ] rank 0 id chatcmpl-1 prompt 1000 cached 800 prefill 200 \
             prefill_us 100000 queue_us 2000 ttft_us 150000 out 51 decode_us 500000 \
             widths 4-8 finish stop join_runnable 3"
    );
    // A degraded request appends its count and last reason as two more
    // pairs; `tools/request-metrics.py` tolerates unknown keys.
    let degraded = crate::serve_log::RequestRecord {
        gate_degrades: 2,
        gate_degrade_reason: Some(crate::rank_group::DegradeReason::PipelineSplit),
        ..record
    };
    assert!(
        degraded
            .line()
            .ends_with("join_runnable 3 gate_degrades 2 gate_degrade_reason pipeline_split"),
        "{}",
        degraded.line()
    );
    let mut m = Metrics::default();
    record_request(&mut m, &record);
    let body = metrics_body(&m);
    let json = metrics_json(&m, None);
    for (name, count, sum) in [
        // 2 ms of queue wait, 100 ms of prefill, 200 tokens in that time,
        // 50 decoded tokens in 500 ms.
        ("ember_request_queue_wait_seconds", 1_u64, 0.002_f64),
        ("ember_request_prefill_seconds", 1, 0.1),
        ("ember_request_prefill_tokens_per_second", 1, 2_000.0),
        ("ember_request_decode_tokens_per_second", 1, 100.0),
        ("ember_request_cached_tokens", 1, 800.0),
    ] {
        assert!(
            body.contains(&format!("\n{name}_count {count}\n")),
            "Prometheus is missing {name}_count={count}:\n{body}"
        );
        let count_key = format!("{name}_count");
        let sum_key = format!("{name}_sum");
        assert_eq!(
            json[count_key.as_str()],
            serde_json::json!(count),
            "json {count_key}"
        );
        let observed = json[sum_key.as_str()]
            .as_f64()
            .unwrap_or_else(|| panic!("json {sum_key} is not a number"));
        assert!(
            (observed - sum).abs() < 1e-6,
            "json {sum_key} is {observed}, expected {sum}"
        );
    }
}

/// The sampled step timeline is a first-class part of both documents: the
/// three histograms, their bucket edges, and the snapshot gauge. Idle is
/// deliberately sparser than device/gate because a first sample (or a gap
/// after a dropped launch) has no previous completion to measure from.
#[test]
fn step_timeline_series_are_exported_in_both_formats() {
    let zero = metrics_body(&Metrics::default());
    for name in [
        "ember_step_device_seconds",
        "ember_step_idle_seconds",
        "ember_step_collective_wait_seconds",
    ] {
        assert!(
            zero.contains(&format!("# TYPE {name} histogram")),
            "the zero document is missing {name}:\n{zero}"
        );
        assert!(
            zero.contains(&format!("{name}_bucket{{le=\"+Inf\"}} 0")),
            "the zero document is missing {name}'s +Inf:\n{zero}"
        );
    }
    assert!(
        zero.contains("# TYPE ember_step_collective_wait_share gauge"),
        "the zero document is missing the share gauge:\n{zero}"
    );
    let zero_json = metrics_json(&Metrics::default(), None);
    for key in [
        "ember_step_device_seconds_count",
        "ember_step_device_seconds_sum",
        "ember_step_idle_seconds_count",
        "ember_step_idle_seconds_sum",
        "ember_step_collective_wait_seconds_count",
        "ember_step_collective_wait_seconds_sum",
        "ember_step_collective_wait_share",
    ] {
        assert!(zero_json.get(key).is_some(), "json is missing {key}");
    }

    let mut m = Metrics::default();
    let first = crate::step_timeline::StepSample {
        step: 4,
        lanes: 2,
        device_ns: 12_000_000,
        idle_ns: None,
        gate_ns: 0,
    };
    let second = crate::step_timeline::StepSample {
        step: 8,
        lanes: 4,
        device_ns: 6_000_000,
        idle_ns: Some(300_000),
        gate_ns: 100_000,
    };
    record_step_sample(&mut m, &first);
    record_step_sample(&mut m, &second);
    let body = metrics_body(&m);
    let json = metrics_json(&m, None);
    for (name, count, sum) in [
        ("ember_step_device_seconds", 2_u64, 0.018_f64),
        ("ember_step_idle_seconds", 1, 0.0003),
        ("ember_step_collective_wait_seconds", 2, 0.0001),
    ] {
        assert!(
            body.contains(&format!("\n{name}_count {count}\n")),
            "Prometheus is missing {name}_count={count}:\n{body}"
        );
        assert_eq!(
            json[format!("{name}_count").as_str()],
            serde_json::json!(count)
        );
        let observed = json[format!("{name}_sum").as_str()]
            .as_f64()
            .unwrap_or_else(|| panic!("json {name}_sum"));
        assert!(
            (observed - sum).abs() < 1e-9,
            "json {name}_sum is {observed}, expected {sum}"
        );
    }
    // 0.1 ms of gate inside idle 0.3 ms, over idle + 6 ms of graph.
    let share = json["ember_step_collective_wait_share"].as_f64().unwrap();
    assert!((share - 0.1 / 6.3).abs() < 1e-9, "share {share}");
    assert!(
        body.contains(&format!("\nember_step_collective_wait_share {share}\n")),
        "Prometheus is missing the share gauge:\n{body}"
    );
}

/// `ember_gate_degraded_total` counts completed dense fallbacks: rank 0's
/// increment renders at zero and after the step's moved-out metrics merge back,
/// in both documents, and the per-reason series sum to it.
#[test]
fn the_gate_degrade_counter_renders_in_both_formats_and_survives_the_step_merge() {
    use crate::rank_group::DegradeReason;
    let mut merged = Metrics::default();
    record_gate_degrade(&mut merged, DegradeReason::PipelineSplit);
    let mut stepped = Metrics::default();
    record_gate_degrade(&mut stepped, DegradeReason::PipelineSplit);
    record_gate_degrade(&mut stepped, DegradeReason::RoundSplit);
    merge_step_metrics(&mut merged, &stepped);
    assert_eq!(merged.gate_degraded_total, 3);

    let baseline = Metrics::default();
    let zero = [0_u64; 4];
    for (metrics, value, by_reason) in [(&baseline, 0_u64, zero), (&merged, 3, [2, 1, 0, 0])] {
        let text = metrics_body(metrics);
        assert!(text.contains("# TYPE ember_gate_degraded_total counter\n"));
        assert!(
            text.contains(&format!("\nember_gate_degraded_total {value}\n")),
            "{text}"
        );
        assert!(text.contains("# TYPE ember_gate_degraded_by_reason_total counter\n"));
        let json = metrics_json(metrics, None);
        assert_eq!(json["ember_gate_degraded_total"], serde_json::json!(value));
        for (reason, count) in DegradeReason::ALL.iter().zip(by_reason) {
            let series = format!(
                "ember_gate_degraded_by_reason_total{{reason=\"{}\"}}",
                reason.token()
            );
            assert!(text.contains(&format!("\n{series} {count}\n")), "{text}");
            assert_eq!(json[series.as_str()], serde_json::json!(count));
        }
    }
}

/// The wave driver moves `self.metrics` out before a step, so a sampled
/// step's observations land on the temporary instance. The merge is the
/// only thing that keeps them in `/metrics` (the #526/#3402 contract).
#[test]
fn the_wave_merge_keeps_the_sampled_step_series() {
    let mut persistent = Metrics::default();
    persistent
        .step_device_seconds
        .observe(0.02, &STEP_DEVICE_BUCKETS);
    let mut stepped = Metrics::default();
    record_step_sample(
        &mut stepped,
        &crate::step_timeline::StepSample {
            step: 16,
            lanes: 8,
            device_ns: 11_000_000,
            idle_ns: Some(20_000),
            gate_ns: 5_000,
        },
    );
    merge_step_metrics(&mut persistent, &stepped);
    assert_eq!(persistent.step_device_seconds.count, 2);
    assert_eq!(persistent.step_idle_seconds.count, 1);
    assert_eq!(persistent.step_collective_wait_seconds.count, 1);
    assert!((persistent.step_device_seconds.sum - 0.031).abs() < 1e-12);
    let expected = 5_000.0 / (20_000.0 + 11_000_000.0);
    assert!((persistent.step_collective_wait_share - expected).abs() < 1e-12);
}

/// The gauge is a snapshot of the last complete interval, so a wave that
/// took no sample must leave it alone. The merge runs on every wave; if it
/// copied the temporary's zero, `/metrics` would read "no gate wait" for
/// every unsampled wave and the last complete reading would disappear.
#[test]
fn the_wave_merge_keeps_the_last_share_when_a_wave_has_no_complete_sample() {
    let mut persistent = Metrics {
        step_collective_wait_share: 0.25,
        ..Metrics::default()
    };
    merge_step_metrics(&mut persistent, &Metrics::default());
    assert_eq!(persistent.step_collective_wait_share, 0.25);

    // A sample whose previous completion is unknown observes device and
    // gate but deliberately publishes no share; it is not a new snapshot.
    let mut stepped = Metrics::default();
    record_step_sample(
        &mut stepped,
        &crate::step_timeline::StepSample {
            step: 32,
            lanes: 4,
            device_ns: 9_000_000,
            idle_ns: None,
            gate_ns: 5_000,
        },
    );
    merge_step_metrics(&mut persistent, &stepped);
    assert_eq!(persistent.step_collective_wait_share, 0.25);
    assert_eq!(persistent.step_device_seconds.count, 1);
    assert_eq!(persistent.step_collective_wait_seconds.count, 1);
    assert_eq!(persistent.step_idle_seconds.count, 0);
}

/// A launch that is armed and then dropped without a drain cannot report
/// an idle gap: its end event is gone, so the next sample must skip idle
/// instead of spanning the unobserved step. Taking the events via `finish`
/// is the normal drain and must not raise the flag.
#[test]
fn a_dropped_timeline_step_marks_the_next_idle_gap_unreliable() {
    let counter = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let gap = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let dropped = DenseTimelineStep {
        begin: Some(DenseEvent::probe(counter.clone())),
        end: Some(DenseEvent::probe(counter)),
        gate_ns: 0,
        events_ok: true,
        gap: Some(gap.clone()),
    };
    drop(dropped);
    assert!(
        gap.load(std::sync::atomic::Ordering::Relaxed),
        "a dropped armed launch must flag the next idle gap"
    );

    let counter = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let gap = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let finished = DenseTimelineStep {
        begin: Some(DenseEvent::probe(counter.clone())),
        end: Some(DenseEvent::probe(counter)),
        gate_ns: 7,
        events_ok: true,
        gap: Some(gap.clone()),
    };
    let (_, _, gate_ns, ok) = finished.finish().expect("the pair was armed");
    assert_eq!(gate_ns, 7);
    assert!(ok);
    assert!(
        !gap.load(std::sync::atomic::Ordering::Relaxed),
        "a drained launch is not a gap"
    );
}
