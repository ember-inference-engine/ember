//! Time the real capture hook and check the full executable plan, not just P.
//! This is a CPU seam, not a serving boot or a throughput qualification.
use super::*;
use serde_json::{json, Value};
use std::io::{BufRead, BufReader};
use std::time::Instant;

pub(super) fn calibrated_c8() -> (Serving, Vec<Live>) {
    let mut s = wide_replay();
    s.mtp_costs.wide_cohort = true;
    let live = recorded_wide_wave([8, 7, 8, 4, 3, 6, 2, 8]);
    use crate::mtp_serve::crowded::{Feedback, Pricing, RoundCalibration};
    let mut pricing = Pricing::default();
    for round in 0..32 {
        let mut calibration = RoundCalibration::default();
        for lane in &live {
            let sidecar = lane.mtp.as_ref().unwrap();
            pricing.observe(
                &mut calibration,
                lane.slot as usize,
                sidecar.lane.generation,
                &sidecar.forecast,
                Feedback {
                    confidence: &[0.875; 7],
                    survival: None,
                    observed: 7,
                    accepted: round as usize % 8,
                    generated_before: round * 2,
                },
            );
        }
        pricing.finish(calibration);
    }
    s.crowded_pricing = Some(Box::new(pricing));
    (s, live)
}

#[test]
fn ledger_preserves_the_wide_plan_and_times_its_capture() {
    let (mut s, live) = calibrated_c8();
    let baseline = s.wide_cohort_plan(&live).unwrap();
    assert!(baseline.priced);
    const N: usize = 128;
    let dir = std::env::temp_dir().join(format!("ember-planner-seam-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    // Synthetic identities only for this hermetic writer test. Production
    // checks the manifest against the digest of the actual executable.
    let sha = "1".repeat(64);
    let manifest = json!({"main":{"sha":"1".repeat(40)}, "merged_tree":"2".repeat(40), "build":{"sha256":sha,"dirty":false,"skipped":false}});
    std::fs::write(dir.join("manifest.json"), manifest.to_string()).unwrap();
    let catalogue = crate::planner_ledger::catalogue(s.mtp_catalog.as_ref());
    let header = json!({"source":"synthetic_cpu_fixture", "world_size":1,"package_content_id":"3".repeat(64), "catalogue":catalogue});
    let control = Instant::now();
    for _ in 0..N {
        s.begin_census_round();
        assert_eq!(s.wide_cohort_plan(&live).as_ref(), Some(&baseline));
        s.finish_census_round(Instant::now(), true, None);
    }
    let control = control.elapsed();
    let writer = crate::planner_ledger::open_at(&dir, 0, header, &sha).unwrap();
    let traced = Instant::now();
    for _ in 0..N {
        s.begin_census_round();
        assert_eq!(s.wide_cohort_plan(&live).as_ref(), Some(&baseline));
        s.finish_census_round(Instant::now(), true, None);
    }
    writer.finish().unwrap();
    let traced = traced.elapsed();
    let path = dir.join("rank-0.jsonl");
    let file = std::fs::File::open(&path).unwrap();
    let bytes = file.metadata().unwrap().len();
    let mut inputs = Vec::new();
    let mut choices = Vec::new();
    let mut sealed = false;
    for (seq, line) in BufReader::new(file).lines().enumerate() {
        let row: Value = serde_json::from_str(&line.unwrap()).unwrap();
        assert_eq!(row["seq"], seq);
        match row["kind"].as_str().unwrap() {
            "wave_input" | "wave_choice" => {
                assert_eq!(row["data"]["role"], "primary");
                let id = row["data"]["decision_id"].as_u64().unwrap();
                if row["kind"] == "wave_input" {
                    assert!(inputs.last().is_none_or(|last| *last < id));
                    inputs.push(id);
                } else {
                    assert_eq!(inputs.last(), Some(&id));
                    choices.push(id);
                }
            }
            "end" => {
                assert_eq!(row["data"]["rounds"], N);
                assert_eq!(row["data"]["records_before_end"], seq);
                sealed = true;
            }
            _ => {}
        }
    }
    assert_eq!(inputs.len(), N, "one real selection per C8 boundary");
    assert_eq!(choices, inputs);
    assert!(sealed);
    assert!(crate::planner_ledger::open_at(&dir, 0, json!({}), &sha).is_err());
    assert_eq!(std::fs::metadata(&path).unwrap().len(), bytes);
    eprintln!(
        "C8 CPU decision seam: {N} rounds, {} B, untraced {:.2} us/round, traced {:.2} us/round",
        bytes,
        control.as_secs_f64() * 1e6 / N as f64,
        traced.as_secs_f64() * 1e6 / N as f64
    );
    std::fs::remove_dir_all(dir).unwrap();
}
