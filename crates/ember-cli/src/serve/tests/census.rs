//! The untraced census at the world-round seam, not a measurement.

use super::*;

fn line_for(ok: bool, notes: impl FnOnce(&mut Serving)) -> String {
    let _clock = sample_clock::install(std::time::Instant::now(), Duration::ZERO);
    let mut serving = replay_serving(false, &[], false);
    serving.census = Some(RoundCensus::test_new());
    serving.begin_world_round(&[], 1);
    notes(&mut serving);
    serving.finish_world_round(ok);
    serving.flush_census();
    crate::serve::census::take_last_census_line().expect("the seam emitted a census line")
}

/// A successful world round's launches and their committed tokens reach the
/// interval, and the clean-stop flush prints the partial minute the builder's
/// 30 s cell ends on.
#[test]
fn a_successful_world_round_feeds_the_partial_minute_line() {
    let line = line_for(true, |serving| {
        serving.note_census_spec(4, 8, 32, 5, false, ShapeFamily::Fused);
        serving.note_census_spec(4, 8, 32, 6, false, ShapeFamily::Fused);
        serving.note_census_spec(4, 1, 4, 1, false, ShapeFamily::Fused);
        serving.note_census_dense(1);
    });
    assert!(line.starts_with("[ census ] rank 0 minute 1 "), "{line}");
    assert!(
        line.contains(" world_rounds 1 failed 0 launches 3 dense 1 "),
        "{line}"
    );
    assert!(line.contains(" b4w8p32=2 t4w8p32=11"), "{line}");
    assert!(line.contains(" b4w1p4=1 t4w1p4=1"), "{line}");
    assert!(!line.contains("w0p0"), "{line}");
    assert!(line.ends_with(" final=1"), "{line}");
}

/// A failed world round is not a shape decision: its launch keys never reach a
/// bucket, and the failure is still visible.
#[test]
fn a_failed_world_round_discards_its_launch_keys() {
    let line = line_for(false, |serving| {
        serving.note_census_spec(8, 8, 64, 9, false, ShapeFamily::Fused);
        serving.note_census_dense(4);
    });
    assert!(
        line.contains(" world_rounds 0 failed 1 launches 0 dense 0 "),
        "{line}"
    );
    assert!(!line.contains("b8w8p64"), "{line}");
    assert!(!line.contains("t8w8p64"), "{line}");
    assert!(line.ends_with(" final=1"), "{line}");
}

/// SIM4 replaces device execution, but drains both planned groups through the
/// same publication tail as `decode_dense_groups`.
#[test]
fn a_grouped_dense_step_counts_each_committed_group() {
    use std::sync::atomic::AtomicBool;
    use std::sync::{Arc, Mutex};

    let world = crate::rank_group::RankWorld::new(vec![0]).expect("a one-rank test world");
    let launches = Arc::new(Mutex::new(Vec::new()));
    let hooks = crate::serve::sim4::Hooks {
        world: Arc::clone(&world),
        rank: 0,
        ordinal: 0,
        launches: Arc::clone(&launches),
        prefill_delay: std::time::Duration::ZERO,
        decode_delay: Arc::new(|_| std::time::Duration::ZERO),
        refuse_next_state: std::cell::Cell::new(false),
        perturbation: None,
        perturb_calls: std::cell::Cell::new(0),
        perturb_fired: Arc::new(AtomicBool::new(false)),
    };

    let mut serving = replay_serving(false, &[], false);
    serving.test_world = Some(Arc::clone(&world));
    serving.begin_wave(1);
    let _clock = sample_clock::install(std::time::Instant::now(), Duration::ZERO);
    serving.census = Some(RoundCensus::test_new());
    // The package declares only `decode1`, so the plan's two width-one groups
    // are exactly the two launches this step runs. A cover names the live
    // slots in the order the replay stages them.
    serving.current_plan = Some(Arc::new(crate::launch_plan::StepPlan {
        lanes: vec![0, 1].into(),
        cover: vec![
            crate::launch_plan::CoverGroup {
                slots: vec![0].into(),
                width: 1,
            },
            crate::launch_plan::CoverGroup {
                slots: vec![1].into(),
                width: 1,
            },
        ]
        .into(),
        ..Default::default()
    }));
    let (conn0, _client0) = pair();
    let (conn1, _client1) = pair();
    let mut live = vec![test_live(conn0), test_live(conn1)];
    for (slot, lane) in live.iter_mut().enumerate() {
        lane.slot = slot as i64;
        lane.state_slot = slot as i64 + 1;
        lane.budget = 4096;
        lane.streaming = false;
    }
    assert_eq!(
        serving.planned_groups(&live),
        Some(vec![1, 1]),
        "the plan stages the two live slots as two exact-width groups"
    );

    let line = crate::serve::sim4::with_hooks(hooks, || {
        serving.begin_world_round(&live, 1);
        let done = serving
            .decode_replay_step(&mut live, 1)
            .expect("the grouped SIM4 step commits both groups");
        assert!(done.is_empty(), "both lanes keep their budget");
        serving.finish_world_round(true);
        serving.flush_census();
        crate::serve::census::take_last_census_line().expect("the seam emitted a census line")
    });

    assert_eq!(
        launches.lock().expect("the launch log").len(),
        2,
        "the plan's two groups are two launches"
    );
    assert!(line.starts_with("[ census ] rank 0 minute 1 "), "{line}");
    assert!(
        line.contains(" world_rounds 1 failed 0 launches 0 dense 2 "),
        "{line}"
    );
    assert!(!line.contains("w0p0"), "{line}");
    assert!(line.ends_with(" final=1"), "{line}");
}

/// The always-on summary rides the same world-round seam even when the trace
/// and the opt-out census line are both absent. A failed round contributes no
/// launch, token or share.
#[test]
fn the_world_round_seam_feeds_the_always_on_summary_independently_of_the_census() {
    let mut serving = replay_serving(false, &[], false);
    assert!(serving.census.is_none(), "the census line is off");
    assert!(serving.round_trace.is_none(), "the round trace is off");
    serving.planner_summary = Some(PlannerSummary::default());
    let (conn0, _client0) = pair();
    let mut live = vec![test_live(conn0)];
    live[0].slot = 0;
    live[0].state_slot = 1;
    live[0].budget = 4096;

    serving.begin_world_round(&live, 1);
    serving.note_census_spec(1, 8, 8, 3, true, ShapeFamily::Fused);
    serving.finish_world_round(true);

    serving.begin_world_round(&live, 2);
    serving.note_census_spec(1, 8, 8, 7, false, ShapeFamily::Fused);
    serving.finish_world_round(false);

    let summary = serving
        .planner_summary
        .as_ref()
        .expect("the leader's summary");
    let mut text = String::new();
    summary.render_prometheus(&mut text);
    assert!(
        text.contains("ember_planner_world_rounds_total{lanes=\"1\"} 1"),
        "the failed round is not a denominator: {text}"
    );
    assert!(
        text.contains("ember_planner_launch_shapes_total{lanes=\"1\",shape=\"b1w8p8\"} 1"),
        "the failed round's launch is absent: {text}"
    );
    assert!(
        text.contains("ember_planner_probe_rounds_total{lanes=\"1\"} 1"),
        "{text}"
    );
    assert!(
        text.contains("ember_planner_probe_round_share{lanes=\"1\"} 1.000000"),
        "{text}"
    );
    assert!(
        text.contains("ember_planner_device_window_round_share{lanes=\"1\"} 0.000000"),
        "{text}"
    );
}

/// The census and `/metrics` index reasons by `QueueRefusal::index`, so the
/// array must stay dense and in discriminant order as reasons are added.
#[test]
fn every_queue_refusal_reason_has_one_dense_counter_index() {
    for (index, reason) in QueueRefusal::ALL.iter().enumerate() {
        assert_eq!(reason.index(), index, "{}", reason.token());
    }
    assert_eq!(QueueRefusal::COUNT, QueueRefusal::ALL.len());
}

/// The minute line partitions successful rounds by lane class and names each
/// serial reason; a failed round is in neither numerator.
#[test]
fn the_minute_line_partitions_rounds_by_class_and_serial_reason() {
    let t0 = std::time::Instant::now();
    let _clock = sample_clock::install(t0, Duration::ZERO);
    let mut census = RoundCensus::test_new();
    let round = |census: &mut RoundCensus, split: RoundSplit| {
        census.begin_round();
        assert!(
            census.finish_round(t0, true, Some(split)).is_none(),
            "the minute is not due yet"
        );
    };
    round(
        &mut census,
        RoundSplit {
            more_lanes: false,
            queued: true,
            reason: None,
        },
    );
    round(
        &mut census,
        RoundSplit {
            more_lanes: false,
            queued: false,
            reason: Some(QueueRefusal::PooledPage),
        },
    );
    round(
        &mut census,
        RoundSplit {
            more_lanes: true,
            queued: false,
            reason: Some(QueueRefusal::NotSingle),
        },
    );
    census.begin_round();
    assert!(
        census.finish_round(t0, false, None).is_none(),
        "a failed round only raises failed"
    );
    census.begin_round();
    let line = census
        .finish_round(
            t0 + std::time::Duration::from_secs(61),
            true,
            Some(RoundSplit {
                more_lanes: false,
                queued: false,
                reason: Some(QueueRefusal::First),
            }),
        )
        .expect("the minute is due");
    assert!(
        line.contains(
            "world_rounds 4 failed 1 launches 0 dense 0 rounds_1 3 queued_1 1 serial_1 2 \
             rounds_m 1 queued_m 0 serial_m 1"
        ),
        "{line}"
    );
    assert!(line.contains(" serial_1_pooled_page=1"), "{line}");
    assert!(line.contains(" serial_1_first=1"), "{line}");
    assert!(line.contains(" serial_m_not_single=1"), "{line}");
    assert!(!line.contains("serial_1_dense_lane"), "{line}");
}

/// `/metrics` is name-complete at zero, and the split folds from the step's
/// temporary `Metrics` into the persistent counters before rendering.
#[test]
fn the_round_split_series_are_name_complete_and_merge() {
    let quiet = metrics_body(&Metrics::default());
    for line in [
        "ember_decode_rounds_total{lanes=\"1\"} 0",
        "ember_decode_rounds_total{lanes=\"more\"} 0",
        "ember_decode_rounds_queued_total{lanes=\"1\"} 0",
        "ember_decode_rounds_serial_total{lanes=\"more\"} 0",
        "ember_decode_rounds_serial_by_reason_total{lanes=\"1\",reason=\"first\"} 0",
        "ember_decode_rounds_serial_by_reason_total{lanes=\"more\",reason=\"grouped_serial\"} 0",
    ] {
        assert!(quiet.contains(line), "missing {line}: {quiet}");
    }
    let quiet_json = metrics_json(&Metrics::default(), None);
    assert_eq!(
        quiet_json["ember_decode_rounds_serial_by_reason_total{lanes=\"1\",reason=\"first\"}"],
        serde_json::json!(0)
    );

    let mut stepped = Metrics::default();
    record_round_split(
        &mut stepped,
        RoundSplit {
            more_lanes: false,
            queued: false,
            reason: Some(QueueRefusal::PooledPage),
        },
    );
    record_round_split(
        &mut stepped,
        RoundSplit {
            more_lanes: false,
            queued: true,
            reason: None,
        },
    );
    let mut persistent = Metrics::default();
    merge_step_metrics(&mut persistent, &stepped);
    let body = metrics_body(&persistent);
    for line in [
        "ember_decode_rounds_total{lanes=\"1\"} 2",
        "ember_decode_rounds_queued_total{lanes=\"1\"} 1",
        "ember_decode_rounds_serial_total{lanes=\"1\"} 1",
        "ember_decode_rounds_serial_by_reason_total{lanes=\"1\",reason=\"pooled_page\"} 1",
    ] {
        assert!(body.contains(line), "missing {line}: {body}");
    }
    let json = metrics_json(&persistent, None);
    assert_eq!(
        json["ember_decode_rounds_serial_by_reason_total{lanes=\"1\",reason=\"pooled_page\"}"],
        serde_json::json!(1)
    );
}

/// The minute census must print the same slowest-rank sample `/metrics`
/// folds to, with that rank's round delta rather than its cumulative row.
#[test]
fn the_census_names_the_slowest_ranks_world_row() {
    let world = crate::rank_group::RankWorld::with_gate_timeout(
        vec![0, 1],
        std::time::Duration::from_millis(10),
    )
    .expect("a two-rank test world");
    let shape = Shape::spec(4, 8, 32);
    world.publish_perf_row(
        1,
        PerfRow {
            lanes: 4,
            shape,
            rounds: 1,
            device_us: 9_000,
            wait_us: 100,
            wall_us: 12_000,
        },
    );
    let mut serving = replay_serving(false, &[], false);
    serving.test_world = Some(world);
    serving.census = Some(RoundCensus::test_new());
    serving.begin_world_round(&[], 1);
    // This rank's own row is the smaller one; the census must not print it.
    serving.record_round_perf(4, shape, 2_000, 1_000, 0);
    serving.finish_world_round(true);
    serving.flush_census();
    let line =
        crate::serve::census::take_last_census_line().expect("the seam emitted a census line");
    assert!(
        line.contains(" dev_us_m 9000 wait_us_m 100 wall_us_m 12000 out_us_m 2900"),
        "{line}"
    );
}

/// A pre-graph wait longer than the round is clamped before it reaches the
/// census, so `device + wait + outside == wall` is checkable on the line.
#[test]
fn a_long_pre_graph_wait_is_clamped_in_the_census_line() {
    let mut serving = replay_serving(false, &[], false);
    serving.test_world = Some(
        crate::rank_group::RankWorld::with_gate_timeout(
            vec![0],
            std::time::Duration::from_millis(10),
        )
        .expect("a one-rank test world"),
    );
    serving.census = Some(RoundCensus::test_new());
    serving.begin_world_round(&[], 1);
    serving.record_round_perf(1, Shape::Dense, 10_000, 8_000, 50_000);
    serving.finish_world_round(true);
    serving.flush_census();
    let line =
        crate::serve::census::take_last_census_line().expect("the seam emitted a census line");
    assert!(
        line.contains(" dev_us_1 8000 wait_us_1 2000 wall_us_1 10000 out_us_1 0"),
        "{line}"
    );
}
