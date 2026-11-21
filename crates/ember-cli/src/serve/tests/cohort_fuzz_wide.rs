//! The seeded measured-wide profile extension of the cohort fuzz.
//!
//! Reuses [`super::cohort_fuzz_lane_cap`]'s four-rank world (`World`, `admit`,
//! `apply_plan`, `choice_of`) and boots every rank with one strict v1 price
//! table that prices 8 and 16 with a mixed packed + dense template and omits
//! 32. Each seed runs one schedule: 8 joins to 16, 16 retires to 8, or a full
//! 32 wave. The leader's carried decision must execute on the actual
//! post-change lane set, and 32 must keep the stock dense cover. The walls are
//! fixture prices for selection, not throughput evidence.
use super::cohort_fuzz_lane_cap::{
    apply_plan, choice_of, report_difference, Choice, LanePlan, Rng, World, RANKS,
};
use super::wide_profile::{attach, load_for, TempProfile};
use super::*;
use crate::launch_plan::{plan_step, StepPlan, StepReport};
use crate::serve::CohortKind;
use serde_json::json;
use std::collections::BTreeSet;

const P8: &str = "packed-speculative8x8-drafts7-tokens50";
const WAVES: u64 = 6;

/// Priced widths 8 and 16: mixed templates, ordinary dense complement.
struct MixedProfile(TempProfile);

impl MixedProfile {
    fn new() -> Self {
        let width = |lanes: usize, dense: u64, wall: u64, groups: serde_json::Value| {
            json!({
                "lanes": lanes,
                "dense": {"samples": 3, "wall_us": dense},
                "partitions": [{"samples": 3, "wall_us": wall, "groups": groups}],
            })
        };
        let file = TempProfile::new(
            "wide-mixed-fuzz",
            &json!({
                "version": 1,
                "package_key": "package-test",
                "card_key": "card-test",
                "dense_policy": "batched",
                "widths": [
                    width(
                        8, 9_000, 4_500,
                        json!([{"graph": "dense", "lanes": 2}, {"graph": P8, "lanes": 6}]),
                    ),
                    width(
                        16, 18_000, 9_000,
                        json!([
                            {"graph": "dense", "lanes": 4},
                            {"graph": P8, "lanes": 8},
                            {"graph": P8, "lanes": 4},
                        ]),
                    ),
                ],
            }),
        );
        Self(file)
    }

    fn file(&self) -> &TempProfile {
        &self.0
    }
}

#[derive(Default, Debug)]
struct Coverage {
    seeds: u64,
    mixed8: u64,
    mixed16: u64,
    demoted_lanes: u64,
    fallbacks: u64,
    post_change: u64,
    unpriced32: u64,
    mismatches: u64,
}

fn wide_reports(world: &mut World, step: u64) -> Vec<StepReport> {
    world
        .ranks
        .iter_mut()
        .map(|sim| {
            let joining = std::mem::take(&mut sim.joining);
            let report =
                sim.serving
                    .plan_report(&sim.lives, &joining, step, false, &BTreeSet::new());
            sim.joining = joining;
            report
        })
        .collect()
}

/// `(has dense, has packed, dense lanes)` for the carried partition.
fn partition(plan: &StepPlan, live: &[Live]) -> Result<(bool, bool, usize), String> {
    let wide = plan
        .wide_round
        .as_ref()
        .ok_or_else(|| "no carried wide round".to_string())?;
    let mut seen = vec![false; live.len()];
    let (mut dense, mut packed, mut dense_lanes) = (false, false, 0usize);
    for group in &wide.groups {
        if group.lanes.is_empty() {
            return Err("empty group".to_string());
        }
        for &position in &group.lanes {
            if position >= seen.len() || seen[position] {
                return Err(format!("lane position {position} repeated or out of range"));
            }
            seen[position] = true;
        }
        match group.kind {
            CohortKind::Dense => {
                if group.spec.is_some() {
                    return Err("dense group carries a speculative round".to_string());
                }
                dense = true;
                dense_lanes += group.lanes.len();
            }
            CohortKind::Packed => {
                packed = true;
                if group.spec.is_none() {
                    return Err("packed group has no round".to_string());
                }
            }
            CohortKind::WidthOne => {}
        }
    }
    if seen.iter().any(|covered| !covered) {
        return Err("the partition leaves a live lane uncovered".to_string());
    }
    if dense && packed {
        for group in &wide.groups {
            if group.kind == CohortKind::Dense {
                for &position in &group.lanes {
                    let Some(sidecar) = live[position].mtp.as_ref() else {
                        return Err("mixed dense lane has no sidecar".to_string());
                    };
                    if sidecar.width_one() {
                        return Err("mixed dense lane is width one".to_string());
                    }
                }
            }
        }
    }
    Ok((dense, packed, dense_lanes))
}

fn run_seed(
    world: &mut World,
    profile: &MixedProfile,
    seed: u64,
    coverage: &mut Coverage,
    inject_split: bool,
    split_probe: Option<&mut Option<(usize, Result<Choice, String>)>>,
) -> Option<String> {
    let mut rng = Rng::new(seed ^ 0x5751_4445_0000_0000);
    let (start, joins, retires, join_wave, retire_wave) = match seed % 3 {
        0 => (8usize, 8usize, 0usize, 2u64, 0u64),
        1 => (16, 0, 8, 0, 3),
        _ => (32, 0, 0, 0, 0),
    };
    let total = start + joins;
    let graph_count = 1 + rng.below(world.graphs.len() as u64);
    world.begin_seed(&mut rng, graph_count);
    for rank in 0..RANKS {
        let loaded = load_for(&world.catalog, profile.file());
        attach(&mut world.ranks[rank].serving, loaded);
    }
    let mut slots: Vec<i64> = (0..total as i64).collect();
    for index in (1..slots.len()).rev() {
        slots.swap(index, rng.below(index as u64 + 1) as usize);
    }
    let mut plans = Vec::with_capacity(total);
    for (index, slot) in slots.into_iter().enumerate() {
        let mut acceptance = [0.7f32; 7];
        for (depth, value) in acceptance.iter_mut().enumerate() {
            *value = 0.55 + rng.below(40) as f32 / 100.0 - depth as f32 * 0.01;
        }
        plans.push(LanePlan {
            slot,
            prompt: rng.range(64, 1024) as usize,
            budget: 4096,
            join_at: if index < start { 0 } else { join_wave },
            finish_at: if index < retires {
                retire_wave
            } else {
                WAVES + 1
            },
            acceptance,
            generation: 1 + rng.below(2) as i64,
            width_one: false,
            dense: false,
        });
    }
    for rank in 0..RANKS {
        for plan in plans.iter().filter(|plan| plan.join_at == 0) {
            world.admit(rank, *plan, &mut rng, false, true);
        }
    }
    for wave in 1..WAVES {
        for rank in 0..RANKS {
            for plan in &plans {
                if plan.join_at == wave {
                    world.admit(rank, *plan, &mut rng, false, false);
                }
            }
            for live in &mut world.ranks[rank].lives {
                if live.gone {
                    continue;
                }
                if plans
                    .iter()
                    .any(|plan| plan.slot == live.slot && plan.finish_at == wave)
                {
                    live.gone = true;
                }
            }
        }
        let mut reports = wide_reports(world, wave);
        let mut plan = plan_step(&reports);
        let mut fallback_waves = 0u64;
        while plan.fallback_round && fallback_waves < 3 {
            for sim in &mut world.ranks {
                apply_plan(sim, &plan);
            }
            reports = wide_reports(world, wave);
            plan = plan_step(&reports);
            fallback_waves += 1;
            coverage.fallbacks += 1;
        }
        if plan.fallback_round {
            return Some(format!("UNSETTLED FALLBACK seed {seed} wave {wave}"));
        }
        if let Some(failure) = plan.failure.as_ref() {
            return Some(format!(
                "TYPED STEP seed {seed} wave {wave}: {failure:?}\n{}",
                report_difference(&reports).join("\n")
            ));
        }
        let width = plan.lanes.len();
        let profile_priced = world.ranks[0].serving.wide_profile_contains(width);
        for rank in 0..RANKS {
            if !world.ranks[rank].joining.is_empty() {
                return Some(format!(
                    "UNSETTLED JOIN seed {seed} wave {wave} rank {rank}"
                ));
            }
            let mut actual: Vec<i64> = world.ranks[rank]
                .lives
                .iter()
                .map(|lane| lane.slot)
                .collect();
            actual.sort_unstable();
            if actual != plan.lanes {
                return Some(format!(
                    "ACTUAL LANE SET seed {seed} wave {wave} rank {rank}: actual {actual:?} \
                     plan {:?}\n{}",
                    plan.lanes,
                    report_difference(&reports).join("\n")
                ));
            }
        }
        if reports
            .iter()
            .any(|report| report.wide_profile != reports[0].wide_profile)
        {
            return Some(format!("PROFILE IDENTITY seed {seed} wave {wave}"));
        }
        if let Some(wide) = plan.wide_round.as_ref() {
            if reports[0].wide_round.as_ref() != Some(wide) {
                return Some(format!("LEADER DECISION seed {seed} wave {wave}"));
            }
            if reports
                .iter()
                .skip(1)
                .any(|report| report.wide_round.is_some())
            {
                return Some(format!("FOLLOWER PRICED seed {seed} wave {wave}"));
            }
            let (dense, packed, dense_lanes) = match partition(&plan, &world.ranks[0].lives) {
                Ok(stats) => stats,
                Err(error) => {
                    return Some(format!(
                        "PARTITION seed {seed} wave {wave} width {width}: {error}\n{}",
                        report_difference(&reports).join("\n")
                    ));
                }
            };
            if dense && packed {
                coverage.demoted_lanes += dense_lanes as u64;
                if width == 8 {
                    coverage.mixed8 += 1;
                } else if width == 16 {
                    coverage.mixed16 += 1;
                }
            }
            if fallback_waves > 0 {
                coverage.post_change += 1;
            }
        } else if profile_priced {
            return Some(format!(
                "PRICED WIDTH WITHOUT DECISION seed {seed} wave {wave}"
            ));
        } else if width > world.ranks[0].serving.mtp_costs.cohort_mask_limit {
            if plan.masked_decode || plan.legacy_round.is_some() {
                return Some(format!("UNPRICED CARRIED A MASK seed {seed} wave {wave}"));
            }
            if width == 32 {
                coverage.unpriced32 += 1;
            }
        }
        if inject_split && plan.wide_round.is_some() {
            let lag = &mut world.ranks[2];
            if lag.lives.len() >= 2 {
                let (a, b) = (lag.lives[0].slot, lag.lives[1].slot);
                lag.lives[0].slot = b;
                lag.lives[1].slot = a;
            }
        }
        let mut choices = Vec::with_capacity(RANKS);
        for (rank, sim) in world.ranks.iter_mut().enumerate() {
            apply_plan(sim, &plan);
            choices.push(choice_of(&sim.serving, &plan, &reports[rank], &sim.lives));
        }
        for (rank, choice) in choices.iter().enumerate() {
            if let Ok(Choice::Launch { lanes, .. }) = choice {
                let actual: Vec<i64> = world.ranks[rank]
                    .lives
                    .iter()
                    .map(|lane| lane.slot)
                    .collect();
                if *lanes != actual {
                    return Some(format!(
                        "LAUNCH LANE SET seed {seed} wave {wave} rank {rank}: {lanes:?} != {actual:?}"
                    ));
                }
            }
        }
        let first = choices[0].clone();
        if choices.iter().any(|choice| *choice != first) {
            coverage.mismatches += 1;
            if let Some(probe) = split_probe {
                let rank = choices
                    .iter()
                    .position(|choice| *choice != first)
                    .expect("a differing choice has a rank");
                *probe = Some((rank, choices[rank].clone()));
            }
            let mut block = format!(
                "MISMATCH seed {seed} wave {wave} plan lanes {:?}\n",
                plan.lanes
            );
            for (rank, choice) in choices.iter().enumerate() {
                block.push_str(&format!("  rank {rank} choice {choice:?}\n"));
            }
            block.push_str(&report_difference(&reports).join("\n"));
            return Some(block);
        }
        if let Err(reason) = &first {
            coverage.mismatches += 1;
            return Some(format!("UNEXECUTABLE seed {seed} wave {wave}: {reason}"));
        }
    }
    coverage.seeds += 1;
    None
}

/// The PR gate: one schedule family per seed, all required classes.
#[test]
fn wide_profile_fuzz_smoke() {
    let mut world = World::new_wide();
    let profile = MixedProfile::new();
    let mut coverage = Coverage::default();
    for seed in 0..24 {
        if let Some(block) = run_seed(
            &mut world,
            &profile,
            4_000_000 + seed,
            &mut coverage,
            false,
            None,
        ) {
            panic!("{block}");
        }
    }
    eprintln!("[ wide fuzz smoke ] {coverage:?}");
    assert_eq!(coverage.mismatches, 0, "{coverage:?}");
    assert!(coverage.mixed8 > 0 && coverage.mixed16 > 0, "{coverage:?}");
    assert!(coverage.demoted_lanes > 0, "{coverage:?}");
    assert!(
        coverage.fallbacks > 0 && coverage.post_change > 0,
        "{coverage:?}"
    );
    assert!(coverage.unpriced32 > 0, "{coverage:?}");
}

/// The negative control: a post-vote lane split on rank 2 must be reported.
#[test]
fn wide_profile_fuzz_detects_an_injected_wide_split() {
    let mut world = World::new_wide();
    let profile = MixedProfile::new();
    let mut coverage = Coverage::default();
    let mut probe = None;
    let block = run_seed(
        &mut world,
        &profile,
        4_000_000,
        &mut coverage,
        true,
        Some(&mut probe),
    )
    .expect("an injected wide split must be reported");
    assert!(!block.is_empty(), "the split must produce a report block");
    let (rank, choice) = probe.expect("the injected swap must split the vote");
    assert_eq!(rank, 2, "the injected rank must be the one that diverges");
    assert!(
        choice.is_err(),
        "rank 2 must refuse the stale carried partition, not launch it: {choice:?}"
    );
}

/// The ignored sweep: `FUZZ_SEEDS=START:END`, one process per band.
#[test]
#[ignore = "the measured-wide profile sweep: set FUZZ_SEEDS=START:END and run --nocapture"]
fn wide_profile_fuzz_sweep() {
    let band = std::env::var("FUZZ_SEEDS").unwrap_or_else(|_| "5000000:5000000".to_string());
    let (start, end) = band
        .split_once(':')
        .map(|(start, end)| {
            (
                start.parse::<u64>().expect("FUZZ_SEEDS start"),
                end.parse::<u64>().expect("FUZZ_SEEDS end"),
            )
        })
        .expect("FUZZ_SEEDS is START:END");
    let mut world = World::new_wide();
    let profile = MixedProfile::new();
    let mut coverage = Coverage::default();
    let mut first = None;
    for seed in start..=end {
        if let Some(block) = run_seed(&mut world, &profile, seed, &mut coverage, false, None) {
            eprintln!("[ wide MISMATCH ] seed {seed}: {block}");
            first.get_or_insert((seed, block));
        }
    }
    eprintln!(
        "[ wide ] {} seeds {coverage:?}",
        end.saturating_sub(start) + 1
    );
    if let Some((seed, block)) = first {
        panic!("first mismatch seed {seed}:\n{block}");
    }
}
