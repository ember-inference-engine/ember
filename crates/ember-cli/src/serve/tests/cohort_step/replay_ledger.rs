//! End-to-end CPU checks for the step-2 replay on genuine recorder files.
//!
//! These are synthetic selection-only seams: they drive the real selector and
//! the real ledger writer, then replay that file through `planner_replay`.
//! They are not card workloads, launches, or throughput qualifications. The
//! independent census/launch qualification lives in
//! `tools/gpu-run/planner_ledger_coverage.py`.
use super::*;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

#[test]
fn a_recorded_wide_plan_replays_from_its_own_cpu_ledger() {
    const N: usize = 8;
    let (mut s, live) = super::ledger::calibrated_c8();
    let baseline = s.wide_cohort_plan(&live).unwrap();
    assert!(baseline.priced, "the seam prices a wide plan");

    let (dir, writer) = open_capture(
        "wide",
        json!({
            "source": "synthetic_cpu_selection_only",
            "world_size": 1,
            "boot_id": "synthetic-wide-boot",
            "package_content_id": "7".repeat(64),
            "catalogue": crate::planner_ledger::catalogue(s.mtp_catalog.as_ref()),
            "adaptive": s.mtp_policy.adaptive,
            "draft_tokens": s.mtp_policy.draft_tokens,
            "max_verification_tokens": s.mtp_policy.max_verification_tokens,
            "alpha_bits": u64::from(s.mtp_policy.alpha.to_bits()),
            "wide": s.mtp_costs.wide_cohort,
            "c4": false,
            "mask_limit": s.mtp_costs.cohort_mask_limit,
            "crowded_pricing": s.crowded_pricing.is_some(),
            "host_staged_engram": s
                .mtp_catalog
                .as_ref()
                .is_some_and(crate::mtp_serve::SpeculativeCatalog::host_staged_engram)
        }),
    );
    for _ in 0..N {
        s.begin_census_round();
        assert_eq!(s.wide_cohort_plan(&live).as_ref(), Some(&baseline));
        s.finish_census_round(Instant::now(), true, None);
    }
    writer.finish().unwrap();

    let report = crate::planner_replay::replay(&dir, None, false).unwrap();
    assert!(
        report.decisions >= N,
        "only {} decisions recorded",
        report.decisions
    );
    assert_eq!(report.primary, report.decisions);
    assert_eq!(report.shadow, 0);

    let mutated = mutate_first_choice(&dir.join("rank-0.jsonl"), "wide");
    let error = format!(
        "{:#}",
        crate::planner_replay::replay(&mutated, None, false).unwrap_err()
    );
    assert!(error.contains("selector chose"), "{error}");
    std::fs::remove_dir_all(dir).unwrap();
    std::fs::remove_dir_all(mutated.parent().unwrap()).unwrap();
}

/// A rung priced from its measured neighbour (`mtp_cohort/seed.rs`) is part of
/// the selector's input: `plan_round` reads `seeded_from` to refuse the dense
/// complement. The ledger must carry it so the replay rebuilds the exact
/// shape, and a seed whose source does not carry the recorded price is not a
/// valid input.
#[test]
fn a_recorded_seeded_partition_replays_and_a_forged_seed_is_refused() {
    let (mut s, live) = super::ledger::calibrated_c8();
    // The complete-partition route, where a seed changes what the selector
    // may offer.
    s.mtp_costs.wide_cohort = false;
    let now = Instant::now();
    s.measured_round_costs = crate::mtp_serve::RoundCosts::new().freeze_at(now);
    for _ in 0..crate::mtp_serve::ROUND_COST_MIN_SAMPLES {
        s.measured_round_costs.observe_at(
            now,
            B8_P64,
            9_000,
            40,
            crate::mtp_serve::RoundKind::Steady,
        );
    }
    let (dir, writer) = open_capture(
        "seeded",
        json!({
            "source": "synthetic_cpu_selection_only",
            "world_size": 1,
            "boot_id": "synthetic-seeded-boot",
            "package_content_id": "9".repeat(64),
            "catalogue": crate::planner_ledger::catalogue(s.mtp_catalog.as_ref()),
            "adaptive": s.mtp_policy.adaptive,
            "draft_tokens": s.mtp_policy.draft_tokens,
            "max_verification_tokens": s.mtp_policy.max_verification_tokens,
            "alpha_bits": u64::from(s.mtp_policy.alpha.to_bits()),
            "wide": false,
            "c4": false,
            "mask_limit": s.mtp_costs.cohort_mask_limit,
            "crowded_pricing": s.crowded_pricing.is_some(),
            "host_staged_engram": s
                .mtp_catalog
                .as_ref()
                .is_some_and(crate::mtp_serve::SpeculativeCatalog::host_staged_engram)
        }),
    );
    s.begin_census_round();
    let plan = s.wide_cohort_plan(&live).expect("a plan");
    assert!(plan.priced, "the complete partition priced this wave");
    s.finish_census_round(Instant::now(), true, None);
    writer.finish().unwrap();

    let stream = dir.join("rank-0.jsonl");
    let text = std::fs::read_to_string(&stream).unwrap();
    let seeded = text
        .lines()
        .map(|line| serde_json::from_str::<Value>(line).unwrap())
        .filter(|row| row["kind"] == "wave_input")
        .flat_map(|row| {
            row["data"]["shapes"]
                .as_array()
                .cloned()
                .unwrap_or_default()
        })
        .filter(|shape| !shape["seeded_from"].is_null())
        .count();
    assert!(seeded > 0, "no recorded shape was seeded:\n{text}");
    let report = crate::planner_replay::replay(&dir, None, false).unwrap();
    assert_eq!(report.decisions, 1);

    // Point every seed at itself: no rung can be its own measured neighbour.
    let forged_dir = std::env::temp_dir().join(format!(
        "ember-planner-replay-seeded-{}-forged",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&forged_dir);
    std::fs::create_dir_all(&forged_dir).unwrap();
    std::fs::copy(dir.join("manifest.json"), forged_dir.join("manifest.json")).unwrap();
    let forged: Vec<String> = text
        .lines()
        .map(|line| {
            let mut row: Value = serde_json::from_str(line).unwrap();
            if row["kind"] == "wave_input" {
                for shape in row["data"]["shapes"].as_array_mut().unwrap() {
                    if !shape["seeded_from"].is_null() {
                        shape["seeded_from"] = shape["index"].clone();
                    }
                }
            }
            row.to_string()
        })
        .collect();
    std::fs::write(forged_dir.join("rank-0.jsonl"), forged.join("\n") + "\n").unwrap();
    let error = format!(
        "{:#}",
        crate::planner_replay::replay(&forged_dir, None, false).unwrap_err()
    );
    assert!(error.contains("is seeded from"), "{error}");
    std::fs::remove_dir_all(dir).unwrap();
    std::fs::remove_dir_all(forged_dir).unwrap();
}

#[test]
fn a_recorded_c1_plan_with_a_pin_and_a_stale_shape_replays() {
    let catalog = mtp_seam_catalog();
    let advanced = mtp_advanced_live(7, 512, 64, &[]).0;
    let lane = advanced.mtp.expect("a one-lane sidecar");
    let policy = crate::mtp_serve::VerificationPolicy {
        draft_tokens: 7,
        adaptive: true,
        max_verification_tokens: 0,
        alpha: 0.6,
    };
    let now = Instant::now();
    let mut costs = crate::mtp_serve::RoundCosts::new().with_ttl(Duration::from_secs(30));
    let warm = catalog
        .graphs()
        .iter()
        .find(|named| {
            named.graph.batch == 1
                && named.graph.width > 1
                && named.graph.packed <= crate::mtp_cohort::round::MAX_DEPTHS
        })
        .expect("a one-lane draft graph");
    for _ in 0..crate::mtp_serve::ROUND_COST_RANK_SAMPLES {
        costs.observe_at(
            now,
            &warm.name,
            6_000,
            2,
            crate::mtp_serve::RoundKind::Steady,
        );
    }
    if let Some(stale) = catalog
        .graphs()
        .iter()
        .find(|named| named.graph.batch == 1 && named.name != warm.name)
    {
        costs.observe_at(
            now - Duration::from_secs(120),
            &stale.name,
            9_000,
            2,
            crate::mtp_serve::RoundKind::Steady,
        );
    }
    let selection = crate::mtp_serve::SelectionCatalog {
        graphs: catalog.graphs(),
        host_staged_engram: catalog.host_staged_engram(),
        prior_packed: crate::mtp_serve::ROUND_COST_PRIOR_PACKED,
        decision_id: None,
        sa_extension_depth: catalog.sa_extension_depth(),
    };
    let route = crate::planner_ledger::select::PlanRouteFacts::measured(1, false);
    let pin = Some(warm.graph.packed);

    let mut serving = wide_replay();
    let (dir, writer) = open_capture(
        "c1",
        json!({
            "source": "synthetic_cpu_selection_only",
            "world_size": 1,
            "boot_id": "synthetic-c1-boot",
            "package_content_id": "8".repeat(64),
            "catalogue": crate::planner_ledger::catalogue(Some(&catalog)),
            "adaptive": policy.adaptive,
            "draft_tokens": policy.draft_tokens,
            "max_verification_tokens": policy.max_verification_tokens,
            "alpha_bits": u64::from(policy.alpha.to_bits()),
            "wide": false,
            "c4": false,
            "mask_limit": 32,
            "crowded_pricing": false,
            "host_staged_engram": catalog.host_staged_engram()
        }),
    );
    serving.begin_census_round();
    crate::planner_ledger::select::plan_traced(
        &selection,
        std::slice::from_ref(&lane),
        &policy,
        Some(&costs),
        pin,
        now,
        &route,
    )
    .expect("the pinned C1 plan is selectable");
    serving.finish_census_round(Instant::now(), true, None);
    // The second decision has no pin and prices the TTL-expired shape as
    // missing; it must still be a decision, not a truncated input.
    serving.begin_census_round();
    crate::planner_ledger::select::plan_traced(
        &selection,
        std::slice::from_ref(&lane),
        &policy,
        Some(&costs),
        None,
        now,
        &route,
    )
    .expect("the unpinned C1 plan is selectable");
    serving.finish_census_round(Instant::now(), true, None);
    writer.finish().unwrap();

    // Compare the on-disk diagnostics, not just replay against the same writer.
    let stream = std::fs::read_to_string(dir.join("rank-0.jsonl")).unwrap();
    let events = || {
        stream
            .lines()
            .map(|line| serde_json::from_str::<Value>(line).unwrap())
    };
    let input = events().find(|row| row["kind"] == "mtp_input").unwrap();
    assert_eq!(input["data"]["costs"]["width_controller"], true);
    assert_eq!(input["data"]["prior"]["prior_packed"], 3);
    let row = events()
        .find(|row| row["kind"] == "mtp_candidate" && row["data"]["name"] == warm.name.as_str())
        .expect("candidate for the pinned graph");
    let candidate = &row["data"];
    assert_eq!(candidate["class"], 0);
    assert_eq!(candidate.get("switch"), Some(&Value::Null));
    assert_eq!(candidate["rank_window"]["samples"], 8);
    assert_eq!(candidate["rank_rate_bits"], (2e6_f64 / 6_000.0).to_bits());

    let report = crate::planner_replay::replay(&dir, None, false).unwrap();
    assert_eq!(report.decisions, 2);
    assert_eq!(report.primary, 2);
    assert_eq!(report.shadow, 0);
    std::fs::remove_dir_all(&dir).unwrap();
}

fn open_capture(tag: &str, header: Value) -> (PathBuf, crate::planner_ledger::Recording) {
    let dir =
        std::env::temp_dir().join(format!("ember-planner-replay-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    // Synthetic identities only for this hermetic writer test. Production
    // checks the manifest against the digest of the actual executable.
    let sha = "4".repeat(64);
    let manifest = json!({
        "main": {"sha": "5".repeat(40)},
        "merged_tree": "6".repeat(40),
        "build": {"sha256": sha, "dirty": false, "skipped": false}
    });
    std::fs::write(dir.join("manifest.json"), manifest.to_string()).unwrap();
    let writer = crate::planner_ledger::open_at(&dir, 0, header, &sha).unwrap();
    (dir, writer)
}

fn mutate_first_choice(stream: &Path, tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "ember-planner-replay-{tag}-{}-mutated",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let text = std::fs::read_to_string(stream).unwrap();
    let mut changed = false;
    let mut rows = Vec::new();
    for line in text.lines() {
        let mut row: Value = serde_json::from_str(line).unwrap();
        if !changed && row["kind"] == "wave_choice" {
            if let Some(bits) = row["data"]["groups"][0]["surplus_bits"].as_u64() {
                row["data"]["groups"][0]["surplus_bits"] = json!(bits ^ 1);
                changed = true;
            }
        }
        rows.push(row.to_string());
    }
    assert!(changed, "no wave_choice to mutate");
    let path = dir.join("rank-0.jsonl");
    std::fs::write(&path, rows.join("\n") + "\n").unwrap();
    path
}
