//! Outer timing seam: synthetic lane histories and the checked-in Wave-6 graph
//! names, real report, census, sampling and local disk. No simulated GPU time.
use super::*;
use crate::mtp_serve::NamedSpecGraph;
use crate::planner_ledger;
use serde_json::json;
use std::path::Path;
use std::time::{Duration, Instant};

fn fixture(width: usize) -> (Serving, Vec<Live>) {
    let (mut serving, _) = super::ledger::calibrated_c8();
    let catalog = serving.mtp_catalog.as_mut().unwrap();
    let template = catalog.graphs[0].clone();
    catalog.graphs = include_str!("../../../../../../fixtures/mtp-catalogue-72a332e7.txt")
        .lines()
        .filter_map(|name| {
            let graph = ember_core::mtp::SpecGraph::from_name(name)?;
            Some(NamedSpecGraph {
                name: name.into(),
                device_prefix: graph.width > 1,
                graph,
                ..template.clone()
            })
        })
        .collect();
    serving.mtp_costs.c4_policy = true;
    serving.mtp_costs.cohort_mask_limit = 32;
    measure(&mut serving, 6000, 4500);
    serving.census = Some(RoundCensus::test_new());
    serving.planner_summary = PlannerSummary::for_rank(0);
    let lives = (0..width)
        .map(|slot| {
            let ceiling = [8, 7, 8, 4, 3, 6, 2, 8][slot % 8];
            let mut lane = mtp_advanced_live(41, 7, ceiling + 1, &[]).0;
            lane.slot = slot as i64;
            lane
        })
        .collect();
    (serving, lives)
}

#[test]
#[ignore = "host catalogue acquisition cost, no staging or GPU time"]
fn spec_catalog_acquisition_cost() {
    let (s, _) = fixture(4);
    let catalog = &s.mtp_catalog;
    let sample = |n| {
        let start = Instant::now();
        for _ in 0..n {
            drop(std::hint::black_box(std::hint::black_box(catalog).clone()));
        }
        start.elapsed().as_secs_f64() * 1e9 / f64::from(n)
    };
    sample(1024);
    let ns = sample(65536);
    eprintln!(
        "{} graphs: {ns:.2} ns/acquire+drop",
        catalog.as_ref().unwrap().graphs().len()
    );
}

#[test]
#[ignore = "release CPU timing of one TP4 follower report, no board or GPU time"]
fn follower_step_report_cost() {
    for width in [1, 4] {
        let (mut s, lives) = fixture(width);
        s.world = true;
        s.rank = 1;
        // Followers install the leader's prices, but never book serial round
        // samples in their own live graph table.
        s.measured_round_costs = crate::mtp_serve::RoundCosts::new();
        let exhausted = Default::default();
        let mut sample = |n| {
            let start = Instant::now();
            for step in 0..n {
                std::hint::black_box(s.plan_report(&lives, &[], step, false, &exhausted));
            }
            start.elapsed().as_nanos() / u128::from(n)
        };
        sample(256);
        let ns = sample(4096);
        eprintln!("C{width}: {ns} ns/follower report");
    }
}

fn header(s: &Serving) -> serde_json::Value {
    json!({
        "source":"synthetic_cpu_selection_only", "world_size":1,
        "package_content_id":"fixture", "catalogue":planner_ledger::catalogue(s.mtp_catalog.as_ref()),
        "adaptive":s.mtp_policy.adaptive, "draft_tokens":s.mtp_policy.draft_tokens,
        "max_verification_tokens":s.mtp_policy.max_verification_tokens,
        "alpha_bits":s.mtp_policy.alpha.to_bits(), "wide":s.mtp_costs.wide_cohort,
        "c4":s.mtp_costs.c4_policy, "mask_limit":s.mtp_costs.cohort_mask_limit,
        "crowded_pricing":s.crowded_pricing.is_some(),
        "host_staged_engram":s.mtp_catalog.as_ref().unwrap().host_staged_engram()
    })
}

#[test]
#[ignore = "CPU allocation and timing probe for one masked catalogue selection"]
fn masked_catalogue_selection_cost() {
    use super::super::alloc_probe::count_allocations;
    use crate::mtp_serve::{packed_device_catalog, RoundCosts};

    let names: Vec<_> = include_str!("../../../../../../fixtures/mtp-catalogue-72a332e7.txt")
        .lines()
        .filter(|name| name.starts_with("packed-speculative"))
        .collect();
    let catalog = packed_device_catalog(&names);
    let policy = VerificationPolicy::for_catalog(&catalog);
    let mut costs = RoundCosts::new();
    let now = Instant::now();
    for named in catalog.graphs.iter() {
        let us = 5_000 + 100 * named.graph.packed as u64;
        for _ in 0..ROUND_COST_MIN_SAMPLES {
            costs.observe_at(now, &named.name, us, 4, RoundKind::Steady);
        }
    }
    for width in [4, 8, 16, 32] {
        let lanes: Vec<_> = (0..width)
            .map(|i| mtp_seam_lane(7, 41, 7, 3 + i % 7, 512).0)
            .collect();
        let select = || {
            catalog
                .plan_with_costs_priced_at(&lanes, &policy, &costs, now)
                .unwrap()
        };
        for _ in 0..32 {
            std::hint::black_box(select());
        }
        let (count, result) = count_allocations(select);
        let start = Instant::now();
        for _ in 0..256 {
            std::hint::black_box(select());
        }
        let ns = start.elapsed().as_nanos() / 256;
        eprintln!("C{width}: {ns} ns/select, {count:?}, {result:?}");
    }
}

fn sweep(s: &mut Serving, lives: &[Live], waves: u64, rounds: u64) -> Duration {
    let start = Instant::now();
    for wave in 1..=waves {
        s.begin_wave(wave);
        for step in 0..rounds {
            let report = s.plan_report(lives, &[], step, false, &Default::default());
            assert!(
                report.spec_round.is_some()
                    || report.legacy_round.is_some()
                    || report.wide_round.is_some()
            );
            std::hint::black_box(report);
            s.begin_world_round(lives, step as i64);
            s.finish_world_round(true);
        }
        planner_ledger::fleet::end_wave(true);
    }
    start.elapsed()
}

fn manifest(dir: &Path) -> String {
    let sha = "4".repeat(64);
    let manifest = json!({"main":{"sha":"5".repeat(40)}, "merged_tree":"6".repeat(40),
        "build":{"sha256":sha,"dirty":false,"skipped":false}});
    std::fs::write(dir.join("manifest.json"), manifest.to_string()).unwrap();
    sha
}

// No device: both rank threads consume the *same carried decision*, then
// report a pending-token-only completion through the production hooks.
#[test]
fn fleet_sample_replays_a_followers_execution_against_the_leaders_choice() {
    use crate::mtp_serve::RoundPlan;
    use crate::serve::mtp::executor_ledger as exec;
    let dir = std::env::temp_dir().join(format!("ember-fleet-rank-link-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let sha = manifest(&dir);
    let (mut s, lives) = fixture(1);
    let mut hdr = header(&s);
    hdr["world_size"] = json!(2);
    let writer = planner_ledger::fleet::open(&dir, 0, hdr.clone(), &sha, 16 << 20, 1).unwrap();
    let commit = |plan: &RoundPlan| {
        let length = plan.lengths[0].unwrap();
        let launch = exec::launch_single(plan, 42, exec::next_round(), 0, 7, length, false, 0, 0)
            .expect("the sampled wave records the submitted attempt");
        let mut result = exec::Outcome::new("success");
        result.committed = 1;
        exec::single_outcome(&launch, length - 1, 0, 1, None, None, None, None, result);
        exec::take_launch(42);
    };
    std::thread::scope(|scope| {
        let (send, recv) = std::sync::mpsc::sync_channel::<RoundPlan>(0);
        let path = &dir;
        scope.spawn(move || {
            let follower = planner_ledger::fleet::open(path, 1, hdr, &sha, 16 << 20, 1).unwrap();
            planner_ledger::fleet::begin_wave(17);
            commit(&recv.recv().unwrap());
            planner_ledger::fleet::end_wave(true);
            follower.finish().unwrap();
        });
        s.begin_wave(17);
        let plan = s
            .plan_report(&lives, &[], 0, false, &Default::default())
            .spec_round
            .unwrap();
        assert!(plan.ledger_decision.is_some());
        s.begin_world_round(&lives, 0);
        commit(&plan);
        send.send(plan).unwrap();
        s.finish_world_round(true);
        planner_ledger::fleet::end_wave(true);
    });
    writer.finish().unwrap();
    let mut samples = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.join("rank-0.jsonl").is_file());
    let report = crate::planner_replay::replay(&samples.next().unwrap(), None, true).unwrap();
    assert!(samples.next().is_none());
    assert_eq!(
        (report.primary, report.outcomes, report.partial_links),
        (1, 2, 0)
    );
    assert_eq!(report.streams[1].decisions, 0);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
#[ignore = "release CPU timing and strict replay of five widths; not a GPU throughput test"]
fn fleet_ledger_ladder_cost() {
    const WAVES: u64 = 128;
    const ROUNDS: u64 = 8;
    const SAMPLE: u32 = 64;
    for width in [1, 4, 8, 16, 32] {
        let (mut s, lives) = fixture(width);
        sweep(&mut s, &lives, 2, ROUNDS);
        let (mut off, mut on) = (Vec::new(), Vec::new());
        let mut sizes = Vec::new();
        for trial in 0..5 {
            if trial % 2 == 0 {
                off.push(sweep(&mut s, &lives, WAVES, ROUNDS));
            }
            let dir = std::env::temp_dir().join(format!(
                "ember-fleet-cost-{}-{width}-{trial}",
                std::process::id()
            ));
            std::fs::create_dir(&dir).unwrap();
            let writer = planner_ledger::fleet::open(
                &dir,
                0,
                header(&s),
                &manifest(&dir),
                256 << 20,
                SAMPLE,
            )
            .unwrap();
            on.push(sweep(&mut s, &lives, WAVES, ROUNDS));
            writer.finish().unwrap();
            if trial % 2 == 1 {
                off.push(sweep(&mut s, &lives, WAVES, ROUNDS));
            }
            let mut decisions = 0;
            let mut bytes = 0;
            for sample in std::fs::read_dir(&dir).unwrap() {
                let path = sample.unwrap().path();
                let stream = path.join("rank-0.jsonl");
                if stream.is_file() {
                    decisions += crate::planner_replay::replay(&path, None, true)
                        .unwrap()
                        .decisions;
                    bytes += stream.metadata().unwrap().len();
                }
            }
            assert_eq!(
                decisions,
                (WAVES / u64::from(SAMPLE) * ROUNDS) as usize,
                "C{width}"
            );
            sizes.push(bytes);
            std::fs::remove_dir_all(dir).unwrap();
        }
        off.sort();
        on.sort();
        sizes.sort();
        let us = |d: Duration| d.as_secs_f64() * 1e6 / (WAVES * ROUNDS) as f64;
        eprintln!(
            "C{width} CPU selector+writer: off {:.3} us/round, fleet {:.3} us/round, median {} B/{} rounds",
            us(off[2]), us(on[2]), sizes[2], WAVES * ROUNDS
        );
    }
}

#[test]
fn direct_wire_ledger_records_match_serde_snapshots_byte_for_byte() {
    use crate::mtp_cohort::round::{WaveInput, WaveLane};
    use crate::planner_ledger::{select as ledger_select, wave as ledger_wave};

    let now = Instant::now();
    // 1. Wave input + wave choice byte-exact parity (priced & unpriced, packed & refusal).
    let (s, lives) = fixture(8);
    let catalog = s.mtp_catalog.as_ref().unwrap();
    let shapes = crate::mtp_cohort::seed::wave_shapes(
        catalog
            .planning_graphs()
            .iter()
            .map(|named| (named.name.as_str(), &named.graph, named.device_prefix)),
        catalog.host_staged_engram(),
        &s.mtp_policy,
        catalog.sa_extension_depth(),
        &s.measured_round_costs,
        now,
        false,
    );
    let mut dense_us = vec![None; lives.len() + 1];
    s.fill_dense_step_prices_us(&mut dense_us);
    let curves: Vec<(Vec<f64>, Vec<f64>)> = lives
        .iter()
        .map(|lane| {
            let sidecar = lane.mtp.as_ref().unwrap();
            (
                sidecar.forecast.curve_iter().take(7).collect(),
                sidecar.survival.curve_iter().take(7).collect(),
            )
        })
        .collect();
    let wave_lanes: Vec<WaveLane<'_>> = lives
        .iter()
        .enumerate()
        .map(|(i, lane)| WaveLane {
            ceiling: crate::serve::mtp::cohort_lane_ceiling(lane, &s.mtp_policy),
            forecast: &curves[i].0,
            survival: &curves[i].1,
            skipped: lane.mtp.as_ref().map_or(0, |sc| sc.skipped),
            width_one: lane
                .mtp
                .as_ref()
                .is_some_and(crate::mtp_serve::ServingLane::width_one_graph),
            speculable: lane.mtp.is_some(),
        })
        .collect();
    for pricing in [s.crowded_pricing.as_deref(), None] {
        let input = WaveInput {
            pricing,
            lanes: &wave_lanes,
            shapes: &shapes,
            dense_us: &dense_us,
            allow_dense_complement: true,
            alpha: f64::from(s.mtp_policy.alpha),
            output_token_value: crate::mtp_serve::OUTPUT_TOKEN_VALUE,
            decode_age_price: crate::mtp_serve::DECODE_AGE_PRICE,
            force_after: crate::mtp_cohort::MAX_COHORT_SKIP_ROUNDS,
        };
        let ctx = ledger_wave::DecisionContext {
            decision_id: 42,
            role: ledger_wave::WaveRole::Primary,
            site: ledger_wave::DecisionSite::Plan,
            route: ledger_wave::WaveRoute::Wide,
            routing: ledger_wave::WaveRouting {
                live_lanes: lives.len(),
                c4: false,
                wide: true,
                priced: pricing.is_some(),
                budget: s.mtp_policy.max_verification_tokens,
                force_after: crate::mtp_cohort::MAX_COHORT_SKIP_ROUNDS,
            },
            generation: 7,
            step: Some(3),
        };
        let expected =
            serde_json::to_vec(&s.wave_input_record(&ctx, &input, &shapes, &lives, now)).unwrap();
        let mut got = Vec::new();
        s.write_wave_input_json(&mut got, &ctx, &input, &shapes, &lives, now)
            .unwrap();
        assert_eq!(got, expected, "wave_input priced={}", pricing.is_some());

        let identities: Vec<(i64, i64)> = lives
            .iter()
            .map(|l| (l.slot, crate::serve::mtp::cohort_generation(l)))
            .collect();
        let plan =
            crate::mtp_cohort::round::plan_wide_round(&input, s.mtp_policy.max_verification_tokens)
                .unwrap();
        for maybe_plan in [Some(&plan), None] {
            let exp_choice =
                serde_json::to_vec(&ledger_wave::choice_record(&ctx, maybe_plan, &identities))
                    .unwrap();
            let mut got_choice = Vec::new();
            ledger_wave::write_choice_json(&mut got_choice, &ctx, maybe_plan, |pos| {
                identities.get(pos).copied()
            })
            .unwrap();
            assert_eq!(got_choice, exp_choice);
        }
    }

    // 2. C1 `mtp_input` byte-exact parity.
    let (s1, lives1) = fixture(1);
    let cat1 = s1.mtp_catalog.as_ref().unwrap();
    let view1 = crate::mtp_serve::SelectionCatalog {
        graphs: cat1.planning_graphs(),
        host_staged_engram: cat1.host_staged_engram(),
        prior_packed: crate::mtp_serve::ROUND_COST_PRIOR_PACKED,
        decision_id: None,
        sa_extension_depth: cat1.sa_extension_depth(),
    };
    let sidecar = lives1[0].mtp.as_ref().unwrap();
    let route = ledger_select::PlanRouteFacts::measured(1, false);
    let exp_mtp = serde_json::to_vec(&ledger_select::build_input(
        99,
        &view1,
        std::slice::from_ref(sidecar),
        &s1.mtp_policy,
        Some(&s1.measured_round_costs),
        Some(4),
        now,
        &route,
    ))
    .unwrap();
    let mut got_mtp = Vec::new();
    ledger_select::write_input_json(
        &mut got_mtp,
        99,
        &view1,
        std::slice::from_ref(sidecar),
        &s1.mtp_policy,
        Some(&s1.measured_round_costs),
        Some(4),
        now,
        &route,
    )
    .unwrap();
    assert_eq!(got_mtp, exp_mtp, "mtp_input byte parity");
}

#[test]
fn fill_dense_step_prices_and_c1_fast_selector_match_reference() {
    use crate::serve::DecodeWave;

    for wave in [
        DecodeWave::Batched,
        DecodeWave::Padded,
        DecodeWave::Cover,
        DecodeWave::PerLane,
    ] {
        let (mut s, _) = fixture(8);
        s.decode_wave = wave;
        let mut bulk = vec![None; 33];
        s.fill_dense_step_prices_us(&mut bulk);
        for (n, &got) in bulk.iter().enumerate().skip(1) {
            assert_eq!(got, s.dense_step_price_us(n), "wave={wave:?} lanes={n}");
        }
    }

    // Verify C1 single-pass `b1_indices` fast path matches full-scan traced path
    // even when catalogue entries are shuffled out of batch order.
    let (s1, lives1) = fixture(1);
    let cat = s1.mtp_catalog.as_ref().unwrap();
    let mut shuffled = cat.planning_graphs().to_vec();
    shuffled.reverse();
    let sidecar = lives1[0].mtp.as_ref().unwrap();
    let now = Instant::now();
    for graphs in [cat.planning_graphs(), shuffled.as_slice()] {
        let fast = crate::mtp_serve::SelectionCatalog {
            graphs,
            host_staged_engram: cat.host_staged_engram(),
            prior_packed: crate::mtp_serve::ROUND_COST_PRIOR_PACKED,
            decision_id: None,
            sa_extension_depth: cat.sa_extension_depth(),
        };
        let full = crate::mtp_serve::SelectionCatalog {
            graphs,
            host_staged_engram: cat.host_staged_engram(),
            prior_packed: crate::mtp_serve::ROUND_COST_PRIOR_PACKED,
            decision_id: Some(7),
            sa_extension_depth: cat.sa_extension_depth(),
        };
        let (p_fast, v_fast, d_fast) = fast
            .select(
                std::slice::from_ref(sidecar),
                &s1.mtp_policy,
                Some(&s1.measured_round_costs),
                None,
                now,
            )
            .unwrap();
        let (p_full, v_full, d_full) = full
            .select(
                std::slice::from_ref(sidecar),
                &s1.mtp_policy,
                Some(&s1.measured_round_costs),
                None,
                now,
            )
            .unwrap();
        assert_eq!(p_fast.named.name, p_full.named.name);
        assert_eq!(p_fast.lengths, p_full.lengths);
        assert_eq!(p_fast.total_rows, p_full.total_rows);
        assert_eq!(p_fast.width_reason, p_full.width_reason);
        assert_eq!(v_fast.to_bits(), v_full.to_bits());
        assert_eq!(d_fast, d_full);
    }

    // Verify untraced `Wide` tightest-batch fast path matches full-catalogue
    // traced path across warm, partial-cold (neighbour-seeded), probe, and
    // mixed device_prefix catalogues.
    for (label, partial_cold, probe_round, mixed_dev) in [
        ("warm", false, false, false),
        ("partial-cold-seeded", true, false, false),
        ("partial-cold-probe", true, true, false),
        ("mixed-dev-warm", false, false, true),
    ] {
        let (mut s, lives) = fixture(16);
        if mixed_dev {
            let cat = s.mtp_catalog.as_mut().unwrap();
            let mut graphs = cat.graphs.to_vec();
            for (idx, g) in graphs.iter_mut().enumerate() {
                if idx % 3 == 0 {
                    g.device_prefix = false;
                }
            }
            cat.graphs = graphs.into_iter().collect();
        }
        if partial_cold {
            let mut partial = crate::mtp_serve::RoundCosts::new().with_ttl(Duration::MAX);
            for (idx, named) in s.mtp_catalog.as_ref().unwrap().graphs().iter().enumerate() {
                if idx % 2 == 0 {
                    for _ in 0..ROUND_COST_MIN_SAMPLES {
                        partial.observe(
                            &named.name,
                            5_000 + named.graph.packed as u64 * 40,
                            named.graph.batch,
                            RoundKind::Steady,
                        );
                    }
                }
            }
            if probe_round {
                partial.rounds = crate::mtp_serve::ROUND_COST_PROBE_PERIOD;
            }
            s.measured_round_costs = partial;
        }
        let untraced = s.wide_cohort_plan(&lives);
        let dir =
            std::env::temp_dir().join(format!("ember-wide-parity-{}-{label}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let sha = manifest(&dir);
        let writer = planner_ledger::open_at(&dir, 0, header(&s), &sha).unwrap();
        let traced = s.wide_cohort_plan(&lives);
        writer.finish().unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        let strip = |mut plan: Option<crate::serve::mtp::CohortPlan>| {
            if let Some(p) = &mut plan {
                for g in &mut p.groups {
                    if let Some(spec) = &mut g.spec {
                        spec.ledger_decision = None;
                    }
                }
            }
            plan
        };
        assert_eq!(strip(untraced), strip(traced), "wide parity case {label}");
    }
}
