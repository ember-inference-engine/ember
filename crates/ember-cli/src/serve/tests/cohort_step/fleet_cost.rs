//! Outer timing seam: synthetic lane histories and the checked-in Wave-6 graph
//! names, real report, census, sampling and local disk. No simulated GPU time.
use super::*;
use crate::planner_ledger;
use serde_json::json;
use std::path::Path;
use std::time::{Duration, Instant};

fn fixture(width: usize) -> (Serving, Vec<Live>) {
    let (mut serving, _) = super::ledger::calibrated_c8();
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
