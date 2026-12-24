//! Wave scheduling: deterministic order and cohort waits, width selection, batch ladders, and wave tags.
use super::*;

/// Deterministic mode sorts a wave by request identity, not by socket
/// arrival. Two boots that receive the same cohort in different interleavings
/// must assign the same compact rows; identical requests are interchangeable.
#[test]
fn deterministic_order_is_a_function_of_the_request_set() {
    let row = |path: &str, body: &str| (path.to_string(), body.as_bytes().to_vec());
    let mut first = vec![
        row("/v1/chat/completions", "p0"),
        row("/v1/chat/completions", "p1"),
        row("/v1/chat/completions", "p2"),
        row("/v1/chat/completions", "p3"),
    ];
    let mut second = vec![
        row("/v1/chat/completions", "p3"),
        row("/v1/chat/completions", "p0"),
        row("/v1/chat/completions", "p2"),
        row("/v1/chat/completions", "p1"),
    ];
    deterministic_order(&mut first, |(path, body)| {
        deterministic_request_key(path, body)
    });
    deterministic_order(&mut second, |(path, body)| {
        deterministic_request_key(path, body)
    });
    assert_eq!(first, second);
    assert_ne!(
        deterministic_request_key("/v1/chat/completions", b"p0"),
        deterministic_request_key("/v1/chat/completions", b"p1")
    );
    // Duplicate bodies tie, and the sort is stable: their relative order is
    // the arrival order they already had, which is safe because the rows are
    // byte-identical requests.
    let mut duplicates = vec![
        row("/v1/chat/completions", "same"),
        row("/v1/chat/completions", "same"),
    ];
    deterministic_order(&mut duplicates, |(path, body)| {
        deterministic_request_key(path, body)
    });
    assert_eq!(duplicates.len(), 2);
}

/// Review 358 B1: deterministic mode skips the mid-wave admission loop, so
/// a job pulled into `held` when the last lane drains must be requeued and
/// the loop must break. Before the fix the empty-lives branch continued
/// with `held` non-empty and spun forever without doing device work.
///
/// This drives the same decision `handle_batch` calls at that branch; a
/// full `handle_batch` run needs a CUDA session for its admitted lane, and
/// the wave driver is not constructed by the CPU replay harness.
#[test]
fn deterministic_empty_wave_requeues_held_jobs_instead_of_spinning() {
    let job = |server: NetConn, arrived| Job {
        stream: server.stream,
        request: Some((
            "POST".to_string(),
            "/v1/chat/completions".to_string(),
            br#"{"messages":[{"role":"user","content":"held"}]}"#.to_vec(),
            String::new(),
        )),
        enqueued_at: arrived,
        wave: None,
        wave_checked: false,
        permit: None,
    };
    let (arrivals, work) = std::sync::mpsc::channel();
    let arrived = std::time::Instant::now();
    arrivals
        .send(job(pair().0, arrived))
        .expect("the held job is on the work channel");
    let mut queue = crate::admission::Queue::new();
    let mut held = std::collections::VecDeque::new();
    pull_held_jobs(
        &mut held,
        &mut queue,
        &work,
        &std::collections::BTreeSet::new(),
        None,
    );
    assert_eq!(held.len(), 1, "the channel job is held");
    assert!(
        drain_empty_wave(true, &mut held, true, &mut queue),
        "deterministic mode leaves the wave instead of continuing"
    );
    assert_eq!(
        queue.len(),
        1,
        "the held job is back in the admission queue, not stranded"
    );
    let (at, _job) = queue.pop_front().expect("the requeued job");
    assert_eq!(
        at, arrived,
        "the requeue preserves the job's original arrival stamp"
    );

    // Default mode keeps the old behaviour: held work is a reason to stay
    // in the loop for the next decode boundary.
    let (arrivals, work) = std::sync::mpsc::channel();
    arrivals
        .send(job(pair().0, std::time::Instant::now()))
        .expect("the held job is on the work channel");
    let mut queue = crate::admission::Queue::new();
    let mut held = std::collections::VecDeque::new();
    pull_held_jobs(
        &mut held,
        &mut queue,
        &work,
        &std::collections::BTreeSet::new(),
        None,
    );
    assert_eq!(held.len(), 1, "the channel job is held");
    assert!(
        !drain_empty_wave(false, &mut held, true, &mut queue),
        "the default path still waits for the boundary to admit it"
    );
    assert_eq!(held.len(), 1, "the default path does not requeue early");
    assert!(queue.is_empty(), "the default path leaves the queue empty");
}

/// `--deterministic` forces settle 0; the hold it installs must keep the
/// tagged-wave gate alive long enough for the cohort the world front wrote,
/// without changing the admission decision that settle 0 already makes.
#[test]
fn a_deterministic_policy_holds_a_short_wave_for_the_cohort_wait() {
    let policy = crate::admission::Policy::new(0, DETERMINISTIC_HOLD_US);
    assert_eq!(policy.settle, std::time::Duration::ZERO);
    assert_eq!(
        policy.hold.max(std::time::Duration::from_millis(1)),
        std::time::Duration::from_secs(5)
    );
    // Settle zero still takes immediately: the raised hold cannot delay a
    // wave that is already queued, so admission is unchanged.
    let now = std::time::Instant::now();
    let mut queue = crate::admission::Queue::new();
    queue.push(now, 1u8);
    assert!(matches!(
        queue.next(now, 8, policy, true),
        crate::admission::Launch::Now { .. }
    ));
}

/// Precedence: no flag selects the plain ladder on every policy;
/// `none`/`-`/empty keep it; an explicit list is the diagnostic switch. The
/// boot lines must describe what the code does.
#[test]
fn decode_exclusion_precedence_and_boot_lines() {
    for wave in [
        DecodeWave::Serial,
        DecodeWave::PerLane,
        DecodeWave::Batched,
        DecodeWave::Padded,
    ] {
        let empty = resolve_decode_exclusions(None, wave).expect("no default");
        assert!(empty.is_empty(), "{wave:?} must default to no exclusion");
    }
    for list in ["none", "-", ""] {
        let resolved =
            resolve_decode_exclusions(Some(list), DecodeWave::Batched).expect("explicit");
        assert!(resolved.is_empty(), "`{list}` must disable the default");
    }
    assert_eq!(
        resolve_decode_exclusions(Some("16,8"), DecodeWave::Batched)
            .expect("an explicit list wins")
            .as_list(),
        "8,16"
    );

    let ladder = [1usize, 2, 4, 8, 16, 32];
    let eight = DecodeExclusions::parse("8").expect("an explicit list");
    assert_eq!(
        decode_exclusion_boot(&eight, &ladder, DecodeWave::Batched).expect("fits"),
        vec![DecodeExclusionBoot::Applied(
            "Decode wave.  excluded captured widths 8: W live rows run as the next \
                 smaller captured widths"
                .to_string()
        )]
    );
    // A width the package does not declare is warned about, not silently
    // accepted or refused (the greedy ladder simply never selects it).
    let undeclared = decode_exclusion_boot(
        &DecodeExclusions::parse("7").expect("a width list"),
        &ladder,
        DecodeWave::Batched,
    )
    .expect("warns");
    assert!(matches!(
        undeclared.first(),
        Some(DecodeExclusionBoot::Warn(text)) if text.contains("does not declare")
    ));
    assert!(matches!(
        undeclared.last(),
        Some(DecodeExclusionBoot::Applied(_))
    ));
    // Every declared width excluded: the boot refuses.
    let every = DecodeExclusions::parse("1,2,4,8,16,32").expect("a width list");
    let refusal = decode_exclusion_boot(&every, &ladder, DecodeWave::Batched)
        .expect_err("every captured width is excluded");
    assert!(refusal
        .to_string()
        .contains("excludes every captured decode width"));
    // Off-batched the launch does not group by width, but serial/per-lane
    // still filter the boot ladder; padded ignores the switch in both.
    let serial = decode_exclusion_boot(&eight, &ladder, DecodeWave::Serial).expect("warns");
    let text = match serial.as_slice() {
        [DecodeExclusionBoot::Warn(text)] => text,
        other => panic!("expected one serial warning, got {other:?}"),
    };
    assert!(text.contains("applies to the width-grouping policies"));
    assert!(text.contains("boot ladder omits the excluded graphs"));
    assert!(!text.contains("keeps the full ladder"));
    let padded = decode_exclusion_boot(&eight, &ladder, DecodeWave::Padded).expect("warns");
    let text = match padded.as_slice() {
        [DecodeExclusionBoot::Warn(text)] => text,
        other => panic!("expected one padded warning, got {other:?}"),
    };
    assert!(text.contains("boot ladder keeps every captured width"));
    // The cover applies the explicit list to both candidates.
    let cover = decode_exclusion_boot(&eight, &ladder, DecodeWave::Cover).expect("applies");
    let text = match cover.as_slice() {
        [DecodeExclusionBoot::Applied(text)] => text,
        other => panic!("expected one cover receipt, got {other:?}"),
    };
    assert!(text.contains("padded or decomposed"));
}

/// Every wave up to `max_batch` is covered by exact declared, non-excluded
/// groups that sum to the lane count, and `decode_graph_for` never names an
/// excluded graph. This is the exhaustive form of the PR's coverage claim.
#[test]
fn excluded_widths_cover_every_wave_exhaustively() {
    let model = ember_core::ModelContract {
        version: 0,
        vocabulary: 0,
        vision: Default::default(),
        cache: Default::default(),
        frontend: Default::default(),
        audio: None,
        graphs: [1usize, 2, 4, 8, 16, 32]
            .iter()
            .map(|width| ember_core::GraphContract {
                pending_token: None,
                name: format!("decode{width}"),
                kind: 5,
                state_rows_per_request: 1,
                draft_cursor_lag: None,
                inputs: Vec::new(),
            })
            .collect(),
    };
    let declared = [1usize, 2, 4, 8, 16, 32];
    let sets = [
        DecodeExclusions::default(),
        DecodeExclusions::parse("8").expect("8"),
        DecodeExclusions::parse("16").expect("16"),
        DecodeExclusions::parse("8,16").expect("8,16"),
    ];
    for excluded in &sets {
        for lanes in 1..=32 {
            let groups = dense_graph_groups_with(&model, lanes, excluded);
            assert_eq!(
                groups.iter().sum::<usize>(),
                lanes,
                "groups {groups:?} must cover {lanes} lanes with {excluded:?}"
            );
            for group in groups {
                assert!(
                    declared.contains(&group),
                    "group {group} must be a declared captured width"
                );
                assert!(
                    !excluded.contains(group),
                    "group {group} must not be excluded"
                );
                assert!(group <= lanes, "group {group} exceeds the wave");
                let name = decode_graph_for(&model, group).expect("a covering graph");
                let width = name
                    .strip_prefix("decode")
                    .and_then(|suffix| suffix.parse::<usize>().ok())
                    .expect("a numeric decodeN graph");
                assert!(
                    !excluded.contains(width),
                    "decode_graph_for({group}) named excluded {name}"
                );
            }
        }
    }
}

/// Flare's dense policy: one launch per step, the smallest captured width
/// covering the live cohort, never the exact-width ladder. The dead tail is
/// what the capture's capacity rows cover (the stager writes them).
#[test]
fn padded_groups_use_one_covering_width_and_a_dead_tail() {
    let model = ember_core::ModelContract {
        version: 0,
        vocabulary: 0,
        vision: Default::default(),
        cache: Default::default(),
        frontend: Default::default(),
        audio: None,
        graphs: [1usize, 2, 4, 8, 16, 32]
            .iter()
            .map(|width| ember_core::GraphContract {
                pending_token: None,
                name: format!("decode{width}"),
                kind: 5,
                state_rows_per_request: 1,
                draft_cursor_lag: None,
                inputs: Vec::new(),
            })
            .collect(),
    };
    // 27 live rows: decode32 with a 5-row dead tail.
    let groups = decode_graph_groups(&model, 27, DecodeWave::Padded);
    assert_eq!(groups, vec![32]);
    assert_eq!(groups[0] - 27, 5, "five dead rows");
    assert_eq!(
        decode_graph_for(&model, groups[0]).as_deref(),
        Some("decode32")
    );
    // Flare's measured widths: 17 -> 32, 13-15 -> 16, 5-7 -> 8, 3 -> 4.
    assert_eq!(
        decode_graph_groups(&model, 32, DecodeWave::Padded),
        vec![32]
    );
    assert_eq!(
        decode_graph_groups(&model, 17, DecodeWave::Padded),
        vec![32]
    );
    assert_eq!(
        decode_graph_groups(&model, 16, DecodeWave::Padded),
        vec![16]
    );
    assert_eq!(
        decode_graph_groups(&model, 13, DecodeWave::Padded),
        vec![16]
    );
    assert_eq!(decode_graph_groups(&model, 8, DecodeWave::Padded), vec![8]);
    assert_eq!(decode_graph_groups(&model, 5, DecodeWave::Padded), vec![8]);
    assert_eq!(decode_graph_groups(&model, 3, DecodeWave::Padded), vec![4]);
    assert_eq!(decode_graph_groups(&model, 1, DecodeWave::Padded), vec![1]);
    assert_eq!(
        decode_graph_groups(&model, 0, DecodeWave::Padded),
        Vec::<usize>::new()
    );
    // No captured width covers 33: keep the count so `decode_graph_for`
    // refuses by name instead of launching a narrower graph.
    assert_eq!(
        decode_graph_groups(&model, 33, DecodeWave::Padded),
        vec![33]
    );
    // The exact-width ladder is unchanged for the other arms.
    assert_eq!(
        decode_graph_groups(&model, 31, DecodeWave::Batched),
        vec![16, 8, 4, 2, 1]
    );
    assert_eq!(
        decode_graph_groups(&model, 27, DecodeWave::PerLane),
        vec![16, 8, 2, 1]
    );
}

/// The default cover: the seed table's cheapest launch per cohort,
/// which is one launch for every size from 3 to 32 on the DSV41 ladder.
/// It is also the launch's live count (a padded launch is wider than its
/// cohort), the world gate's width list, and the excluded-width behaviour.
#[test]
fn cover_groups_pick_the_cheapest_launch_per_cohort() {
    let model = ember_core::ModelContract {
        version: 0,
        vocabulary: 0,
        vision: Default::default(),
        cache: Default::default(),
        frontend: Default::default(),
        audio: None,
        graphs: [1usize, 2, 4, 8, 16, 32]
            .iter()
            .map(|width| ember_core::GraphContract {
                pending_token: None,
                name: format!("decode{width}"),
                kind: 5,
                state_rows_per_request: 1,
                draft_cursor_lag: None,
                inputs: Vec::new(),
            })
            .collect(),
    };
    let costs = crate::decode_cover::CoverCosts::new();
    // The ticket's expected map (width 8 available): 3 -> 4, 5-7 -> 8,
    // 9-15 -> 16, 17-31 -> 32, each one launch.
    for (lanes, width) in [
        (1, 1),
        (2, 2),
        (3, 4),
        (4, 4),
        (5, 8),
        (6, 8),
        (7, 8),
        (8, 8),
        (9, 16),
        (10, 16),
        (12, 16),
        (14, 16),
        (15, 16),
        (16, 16),
        (17, 32),
        (18, 32),
        (24, 32),
        (31, 32),
        (32, 32),
    ] {
        assert_eq!(
            decode_graph_groups(&model, lanes, DecodeWave::Cover),
            vec![width],
            "{lanes} live lanes"
        );
        assert_eq!(
            cover_launches_with(&model, lanes, &DecodeExclusions::default(), &costs),
            vec![crate::decode_cover::CoverLaunch { width, live: lanes }],
            "a padded launch keeps the live count as its row count"
        );
    }
    // The launch path and the world-gate fingerprint consume one width
    // list; a mismatch between them would pair two ranks' different shapes.
    for lanes in 1..=32 {
        let widths = decode_graph_groups(&model, lanes, DecodeWave::Cover);
        let launches = cover_launches_with(&model, lanes, &DecodeExclusions::default(), &costs);
        assert_eq!(
            widths,
            launches
                .iter()
                .map(|launch| launch.width)
                .collect::<Vec<_>>()
        );
        assert_eq!(
            launches.iter().map(|launch| launch.live).sum::<usize>(),
            lanes,
            "the cover fills the cohort with live rows"
        );
    }
    // With width 8 excluded — this base's default workaround — the measured
    // padded decode16 (14.71-15.88 ms at 5-8 live rows) beats `4+1` (15.16)
    // and `4+2` (16.05), so 5-16 run one decode16. The excluded width is
    // never part of a padded launch or a decomposition.
    let excluded = DecodeExclusions::parse("8").expect("8");
    for (lanes, widths) in [
        (5, vec![16]),
        (6, vec![16]),
        (7, vec![16]),
        (8, vec![16]),
        (9, vec![16]),
        (15, vec![16]),
        (17, vec![32]),
    ] {
        assert_eq!(
            decode_graph_groups_with(&model, lanes, DecodeWave::Cover, &excluded),
            widths,
            "{lanes} live lanes with width 8 excluded"
        );
    }
    for lanes in 1..=32 {
        let launches = cover_launches_with(&model, lanes, &excluded, &costs);
        assert!(
            launches.iter().all(|launch| launch.width != 8),
            "{lanes} live lanes must not launch the excluded width"
        );
    }
    // A package with no captured numeric width keeps one lane-count group,
    // exactly like the exact ladder, so `decode_graph_for` reaches its
    // legacy `decode*` graph.
    let legacy = ember_core::ModelContract {
        version: 0,
        vocabulary: 0,
        vision: Default::default(),
        cache: Default::default(),
        frontend: Default::default(),
        audio: None,
        graphs: ["init1", "decode_step"]
            .iter()
            .map(|name| ember_core::GraphContract {
                pending_token: None,
                name: (*name).to_string(),
                kind: 5,
                state_rows_per_request: 1,
                draft_cursor_lag: None,
                inputs: Vec::new(),
            })
            .collect(),
    };
    assert_eq!(decode_graph_groups(&legacy, 5, DecodeWave::Cover), vec![5]);
    assert_eq!(decode_graph_for(&legacy, 5).as_deref(), Some("decode_step"));
    // A four-wide-only package cannot cover five or six lanes with declared
    // widths; the cover refuses rather than launching a lane-count group
    // the capture cannot sample.
    let four = ember_core::ModelContract {
        version: 0,
        vocabulary: 0,
        vision: Default::default(),
        cache: Default::default(),
        frontend: Default::default(),
        audio: None,
        graphs: ["decode4"]
            .iter()
            .map(|name| ember_core::GraphContract {
                pending_token: None,
                name: (*name).to_string(),
                kind: 5,
                state_rows_per_request: 1,
                draft_cursor_lag: None,
                inputs: Vec::new(),
            })
            .collect(),
    };
    assert_eq!(decode_graph_groups(&four, 4, DecodeWave::Cover), vec![4]);
    assert_eq!(
        decode_graph_groups(&four, 5, DecodeWave::Cover),
        Vec::<usize>::new()
    );
    assert_eq!(
        decode_graph_groups(&four, 6, DecodeWave::Cover),
        Vec::<usize>::new()
    );
}

/// The batch path stages only the launches it executes: the decode tail of a
/// 512-token budget is dead work, and a snapshot has no reader when prefix
/// reuse is off. The prefill order and windows must survive both cuts.
#[test]
fn batch_ladders_drop_the_decode_tail_and_unread_snapshots() {
    let names = [
        "init1",
        "prefill512",
        "snapshot1",
        "decode1",
        "decode1",
        "decode1",
        "snapshot1",
    ];
    let (full, full_windows) = ladder(&names);

    let (reuse, reuse_windows) = batch_prefill_ladder(full.clone(), full_windows.clone(), true);
    assert_eq!(reuse, ["init1", "prefill512", "snapshot1"]);
    assert_eq!(reuse_windows, full_windows[..3].to_vec());

    let (off, off_windows) = batch_prefill_ladder(full, full_windows, false);
    assert_eq!(off, ["init1", "prefill512"]);
    assert_eq!(off_windows, vec![None, Some((128, 256))]);
}

/// A ladder with no decode launch is its own prefix, and a prompt-only
/// package keeps its windows unchanged when reuse is on.
#[test]
fn batch_ladders_without_a_decode_tail_are_unchanged() {
    let (names, windows) = ladder(&["init1", "prefill128", "snapshot1"]);
    assert_eq!(
        batch_prefill_ladder(names.clone(), windows.clone(), true),
        (names.clone(), windows.clone())
    );
    let (off_names, off_windows) = batch_prefill_ladder(names, windows, false);
    assert_eq!(off_names, ["init1", "prefill128"]);
    assert_eq!(off_windows, vec![None, Some((128, 256))]);
}

/// `plan_ladder` leaves the window list empty for the ordinary dense ladder,
/// meaning "derive each chunk from its graph bucket". That is not a
/// zero-launch ladder: an empty list must stay empty while the names survive.
#[test]
fn batch_ladders_keep_an_empty_window_list_empty() {
    let names = ["init1", "prefill512", "snapshot1", "decode1", "decode1"];
    let (kept, windows) = batch_prefill_ladder(
        names.iter().map(|name| (*name).to_string()).collect(),
        Vec::new(),
        false,
    );
    assert_eq!(kept, ["init1", "prefill512"]);
    assert!(windows.is_empty());
}

#[test]
fn a_wave_tag_needs_all_three_headers_and_a_lane_inside_the_wave() {
    let tag = WaveTag::parse(
        "POST /v1/chat/completions HTTP/1.1\r\n\
             X-Ember-Wave-Id: 7\r\nX-Ember-Wave-Lane: 2\r\nX-Ember-Wave-Lanes: 4\r\n",
    )
    .expect("a complete tag");
    assert_eq!(
        tag,
        WaveTag {
            id: 7,
            lane: 2,
            lanes: 4
        }
    );
    assert!(WaveTag::parse("X-Ember-Wave-Id: 7\r\nX-Ember-Wave-Lane: 2\r\n").is_none());
    assert!(WaveTag::parse(
        "X-Ember-Wave-Id: 7\r\nX-Ember-Wave-Lane: 4\r\nX-Ember-Wave-Lanes: 4\r\n"
    )
    .is_none());
    assert!(WaveTag::parse(
        "X-Ember-Wave-Id: 7\r\nX-Ember-Wave-Lane: 0\r\nX-Ember-Wave-Lanes: 0\r\n"
    )
    .is_none());
}

#[test]
fn a_wave_tag_split_mid_line_stays_none_until_the_crlf_arrives() {
    let head = b"POST /v1/chat/completions HTTP/1.1\r\nX-Ember-Wave-Id: 7\r\n\
                 X-Ember-Wave-Lane: 0\r\nX-Ember-Wave-Lanes: 27";
    assert_eq!(
        WaveTag::parse_bytes(head),
        None,
        "a lanes value cut off before CRLF must not parse as 2"
    );
    assert_eq!(
        WaveTag::parse_bytes(&head[..head.len() - 1]),
        None,
        "a value missing its final digit is still incomplete"
    );
    let complete = [head.as_slice(), b"\r\n"].concat();
    assert_eq!(
        WaveTag::parse_bytes(&complete),
        Some(WaveTag {
            id: 7,
            lane: 0,
            lanes: 27
        })
    );
    let with_trailer = [complete.as_slice(), b"Content-Length: 2"].concat();
    assert_eq!(
        WaveTag::parse_bytes(&with_trailer),
        Some(WaveTag {
            id: 7,
            lane: 0,
            lanes: 27
        }),
        "a later partial header line cannot disturb the completed tag"
    );
}

#[test]
fn the_wave_mode_defaults_to_cover_and_admits_the_batch() {
    assert_eq!(DecodeWave::default(), DecodeWave::Cover);
    assert_eq!(DecodeWave::Cover.wave_width(32), 32);
    assert!(DecodeWave::Cover.cover());
    assert_eq!(DecodeWave::PerLane.wave_width(32), 32);
    assert_eq!(DecodeWave::Batched.wave_width(32), 32);
    assert_eq!(DecodeWave::Padded.wave_width(32), 32);
    assert_eq!(DecodeWave::Serial.wave_width(32), 1);
    assert!(DecodeWave::PerLane.per_lane());
    assert!(!DecodeWave::Cover.per_lane());
    assert!(!DecodeWave::Batched.per_lane());
    assert!(!DecodeWave::Padded.per_lane());
    assert!(!DecodeWave::Serial.per_lane());
    assert!(DecodeWave::Padded.padded());
    assert!(!DecodeWave::Cover.padded(), "a cover may also decompose");
    assert!(!DecodeWave::Batched.padded());
    assert_eq!(DecodeWave::Cover.as_str(), "cover");
    assert_eq!(DecodeWave::Padded.as_str(), "padded");
    // A per-lane wave is bounded by the package's request slots, not by
    // the widest declared `decodeN`, because every launch is `decode1`.
    assert_eq!(batch_cap(16, None, 8), 8);
}

#[test]
fn the_fanout_runs_the_highest_slot_first() {
    assert_eq!(fanout_order(&[0, 1]), vec![1, 0]);
    assert_eq!(fanout_order(&[0, 2]), vec![1, 0]);
    assert_eq!(fanout_order(&[0, 1, 2, 3]), vec![3, 2, 1, 0]);
    assert_eq!(fanout_order(&[]), Vec::<usize>::new());
}

#[test]
fn the_batch_cap_never_exceeds_the_widest_decode_graph() {
    assert_eq!(batch_cap(16, Some(4), 8), 4, "8 requested, decode4 binds 4");
    assert_eq!(batch_cap(16, Some(4), 2), 2);
    assert_eq!(batch_cap(4, Some(4), 8), 4, "request slots also cap");
    assert_eq!(
        batch_cap(16, None, 8),
        8,
        "non-numeric decode name: width unknown"
    );
    assert_eq!(batch_cap(16, Some(4), 0), 1, "always at least one lane");
}

/// A job keeps the instant it reached the channel: a request that waited
/// through a decode wave must not be restamped at pull time.
#[test]
fn a_job_keeps_its_enqueue_time_through_the_queue() {
    let (server, client) = pair();
    drop(client);
    let now = std::time::Instant::now();
    let job = Job {
        stream: server.stream,
        request: Some((
            "POST".to_string(),
            "/v1/chat/completions".to_string(),
            Vec::new(),
            String::new(),
        )),
        enqueued_at: now - std::time::Duration::from_millis(1),
        wave: None,
        wave_checked: false,
        permit: None,
    };
    let mut queue = crate::admission::Queue::new();
    queue.push(job.enqueued_at, job);
    match queue.next(now, 4, crate::admission::Policy::new(0, 0), false) {
        crate::admission::Launch::Now { items, waited, .. } => {
            assert_eq!(items.len(), 1);
            assert!(
                waited >= std::time::Duration::from_millis(1),
                "the hold sees the true arrival, not the pull: {waited:?}"
            );
        }
        other => panic!("expected a launch, got {other:?}"),
    }
}

#[test]
fn continuous_control_turns_run_before_idle_in_queue_then_channel_order() {
    let mut serving = replay_serving(false, &[1], true);
    let mut queue = crate::admission::Queue::new();
    let now = std::time::Instant::now();
    let (tx, rx) = std::sync::mpsc::channel();
    let control = |method: &str, path: &str, body: Vec<u8>| {
        let (server, client) = pair();
        let job = Job {
            stream: server.stream,
            request: Some((method.into(), path.into(), body, String::new())),
            enqueued_at: now,
            wave: None,
            wave_checked: false,
            permit: None,
        };
        (job, client)
    };
    let (create, created) = control(
        "POST",
        "/v1/continuations",
        br#"{"name":"queued-root","messages":[{"role":"system","content":"context"}]}"#.to_vec(),
    );
    queue.push(now, create);
    let wave = WaveTag {
        id: 5,
        lane: 0,
        lanes: 1,
    };
    queued_test_job(&mut queue, now, "/v1/chat/completions", Some(wave));
    queued_test_job(&mut queue, now, "/v1/chat/completions", None);
    let (digest_job, digest_reply) = control("GET", "/v1/ember/digest", Vec::new());
    queue.push(now, digest_job);
    let (lookup, found) = control("GET", "/v1/continuations/queued-root?probe=1", Vec::new());
    tx.send(lookup).unwrap();
    let mut held = std::collections::VecDeque::new();
    let mut controls = Vec::new();
    pull_held_jobs(
        &mut held,
        &mut queue,
        &rx,
        &std::collections::BTreeSet::from([5]),
        Some(&mut controls),
    );
    assert_eq!(controls.len(), 3);
    for job in controls {
        serving.dispatch_control_job(job);
    }
    assert!(read_reply(created).starts_with("HTTP/1.1 201 Created"));
    assert!(read_reply(digest_reply).starts_with("HTTP/1.1 200 OK"));
    let reply = read_reply(found);
    assert!(reply.starts_with("HTTP/1.1 200 OK"), "{reply}");
    assert!(reply.contains("queued-root"), "{reply}");
    assert_eq!(queue.pop_front().unwrap().1.wave, Some(wave));
    assert_eq!(held.len(), 1);
    assert_eq!(held[0].request.as_ref().unwrap().1, "/v1/chat/completions");
}

/// A cohort the front announced as an initial wave is not the running
/// wave's membership. Pulling its lanes into `held` let the running wave
/// answer them on failure (its abort owns every held job) and left the
/// front's `await_initial_started` waiting 600 s for a wave no rank could
/// enter. Every announced initial cohort stays queued for its own dispatch —
/// not only the queue front, because a failed wave may promote join cohorts
/// behind an explicit next initial.
#[test]
fn a_running_wave_does_not_pull_the_next_initial_cohort() {
    let base = std::time::Instant::now();
    let mut queue = crate::admission::Queue::new();
    queued_test_job(
        &mut queue,
        base,
        "/v1/chat/completions",
        Some(WaveTag {
            id: 4,
            lane: 0,
            lanes: 1,
        }),
    );
    for (index, wave) in [5u64, 6].into_iter().enumerate() {
        queued_test_job(
            &mut queue,
            base + std::time::Duration::from_micros(10 * (index as u64 + 1)),
            "/v1/chat/completions",
            Some(WaveTag {
                id: wave,
                lane: 0,
                lanes: 1,
            }),
        );
    }
    let (_tx, rx) = std::sync::mpsc::channel();
    let mut held = std::collections::VecDeque::new();
    pull_held_jobs(
        &mut held,
        &mut queue,
        &rx,
        &std::collections::BTreeSet::from([5, 6]),
        None,
    );
    assert_eq!(
        held.iter()
            .map(|job| job.wave.expect("tagged").id)
            .collect::<Vec<_>>(),
        vec![4],
        "the running wave takes only its own lanes"
    );
    assert_eq!(queue.len(), 2, "both initial cohorts stay queued");
    for wave in [5u64, 6] {
        match take_queued_wave(&mut queue).expect("the initial cohort is still complete") {
            QueuedWave::Complete { tag, jobs, .. } => {
                assert_eq!(tag.id, wave);
                assert_eq!(jobs.len(), 1, "its lane was not consumed by wave 4");
            }
            other => panic!("expected the initial wave, got {other:?}"),
        }
    }

    // No outstanding initial wave (all of them started): the pull is the
    // pre-change drain of every queued job.
    let mut queue = crate::admission::Queue::new();
    queued_test_job(
        &mut queue,
        base,
        "/v1/chat/completions",
        Some(WaveTag {
            id: 7,
            lane: 0,
            lanes: 1,
        }),
    );
    let mut held = std::collections::VecDeque::new();
    pull_held_jobs(
        &mut held,
        &mut queue,
        &rx,
        &std::collections::BTreeSet::new(),
        None,
    );
    assert_eq!(held.len(), 1);
    assert!(queue.is_empty());
}

/// An untagged route queued in front of a wave cannot make the dispatcher
/// run ordinary admission over tagged lanes. The scan finds the group behind
/// the probe, the group is taken whole in lane order, and the probe stays
/// queued until the wave is dispatched.
#[test]
fn an_untagged_job_cannot_split_a_queued_wave() {
    let base = std::time::Instant::now();
    let mut queue = crate::admission::Queue::new();
    queued_test_job(&mut queue, base, "/health", None);
    queued_test_job(
        &mut queue,
        base + std::time::Duration::from_micros(10),
        "/v1/chat/completions",
        Some(WaveTag {
            id: 7,
            lane: 1,
            lanes: 2,
        }),
    );
    queued_test_job(
        &mut queue,
        base + std::time::Duration::from_micros(20),
        "/v1/chat/completions",
        Some(WaveTag {
            id: 7,
            lane: 0,
            lanes: 2,
        }),
    );
    match take_queued_wave(&mut queue).expect("a tagged wave is queued") {
        QueuedWave::Complete { tag, arrived, jobs } => {
            assert_eq!(tag.id, 7);
            assert_eq!(
                arrived,
                base + std::time::Duration::from_micros(10),
                "the wave's own oldest lane stamps the wait"
            );
            assert_eq!(
                jobs.iter()
                    .map(|job| job.wave.expect("still tagged").lane)
                    .collect::<Vec<_>>(),
                vec![0, 1],
                "the wave is taken in lane order, not queue order"
            );
        }
        other => panic!("expected a complete wave, got {other:?}"),
    }
    assert_eq!(queue.len(), 1, "the health probe is still queued");
    assert!(
        take_queued_wave(&mut queue).is_none(),
        "no tagged job remains, so ordinary admission is safe"
    );
    match queue.next(
        base + std::time::Duration::from_micros(30),
        4,
        crate::admission::Policy::new(0, 0),
        false,
    ) {
        crate::admission::Launch::Now { items, .. } => {
            assert_eq!(items.len(), 1);
            assert_eq!(
                items[0].request.as_ref().expect("a parsed request").1,
                "/health",
                "ordinary admission only sees the untagged job"
            );
        }
        other => panic!("expected the probe to launch, got {other:?}"),
    }
}

/// A short tagged group also blocks ordinary admission: the dispatcher must
/// wait for the missing lane (or abort the world), never let a probe pull
/// one tagged lane through `queue.next`.
#[test]
fn an_untagged_job_cannot_bypass_a_short_wave() {
    let base = std::time::Instant::now();
    let mut queue = crate::admission::Queue::new();
    queued_test_job(&mut queue, base, "/health", None);
    queued_test_job(
        &mut queue,
        base + std::time::Duration::from_micros(10),
        "/v1/chat/completions",
        Some(WaveTag {
            id: 9,
            lane: 0,
            lanes: 2,
        }),
    );
    match take_queued_wave(&mut queue).expect("a tagged wave is queued") {
        QueuedWave::Short { tag, present, .. } => {
            assert_eq!(tag.id, 9);
            assert_eq!(present, 1, "one of two lanes delivered");
        }
        other => panic!("expected a short wave, got {other:?}"),
    }
    assert_eq!(
        queue.len(),
        2,
        "a short wave leaves both the probe and its lane queued"
    );
}
