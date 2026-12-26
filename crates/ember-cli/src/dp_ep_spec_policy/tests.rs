use super::*;
use std::sync::{Arc, Mutex};

fn make_cands(batch: usize, packeds: &[usize]) -> Arc<[DpEpSpecCandidate]> {
    packeds
        .iter()
        .map(|&p| DpEpSpecCandidate {
            graph: format!("packed-speculative{batch}x8-drafts7-tokens{p}"),
            batch,
            width: 8,
            packed: p,
        })
        .collect::<Vec<_>>()
        .into()
}

fn make_hazards(lanes: usize, succ: f32, trials: f32) -> DpEpLaneHazards {
    let mut h = DpEpLaneHazards::default();
    for _ in 0..lanes {
        h.push(DpEpLaneHazard::fused(8, succ, trials));
    }
    h
}

fn make_report(
    lanes: usize,
    batch: usize,
    cands: &Arc<[DpEpSpecCandidate]>,
    hazards: DpEpLaneHazards,
    policy: Option<Arc<Mutex<DpEpSpecPolicy>>>,
    obs: Option<DpEpSpecStepObs>,
    adaptive: bool,
) -> DpEpRankStepReport {
    let max_c = cands
        .iter()
        .filter(|c| c.batch == batch)
        .max_by_key(|c| c.packed)
        .unwrap();
    let mut r = DpEpRankStepReport::default();
    r.spec_lanes = lanes;
    r.spec_graph = (lanes > 0).then(|| max_c.graph.clone());
    r.spec_batch = if lanes > 0 { batch } else { 0 };
    r.spec_width = if lanes > 0 { max_c.width } else { 0 };
    r.spec_packed = if lanes > 0 { max_c.packed } else { 0 };
    r.spec_adaptive = adaptive;
    r.spec_candidates = (lanes > 0).then(|| Arc::clone(cands));
    r.spec_lane_hazards = hazards;
    r.spec_policy = policy;
    r.last_spec_obs = obs;
    r
}

struct DynamicSpecWorld {
    policy: Arc<Mutex<DpEpSpecPolicy>>,
    cands: Arc<[DpEpSpecCandidate]>,
    rank_lanes: [DpEpRankSpecLanes; 4],
    last_obs: [Option<DpEpSpecStepObs>; 4],
    step: u64,
}

impl DynamicSpecWorld {
    fn new(cands: Arc<[DpEpSpecCandidate]>) -> Self {
        Self {
            policy: Arc::new(Mutex::new(DpEpSpecPolicy::default())),
            cands,
            rank_lanes: Default::default(),
            last_obs: Default::default(),
            step: 1,
        }
    }

    fn run(
        &mut self,
        lanes: usize,
        native_batch: usize,
        rounds: usize,
        native_hazard: f64,
        b12_hazard: f64,
        walls: &[(usize, usize, u64)],
    ) -> Vec<(usize, usize)> {
        fn draw(step: u64, rank: usize, slot: usize, depth: usize) -> f64 {
            let mut x = (step << 24) ^ ((rank as u64) << 18) ^ ((slot as u64) << 6) ^ depth as u64;
            x = x.wrapping_add(0x9e3779b97f4a7c15);
            x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
            let x = x ^ (x >> 31);
            (x >> 11) as f64 / (1u64 << 53) as f64
        }

        let mut choices = Vec::with_capacity(rounds);
        for _ in 0..rounds {
            let reports: Vec<DpEpRankStepReport> = (0..4)
                .map(|rank| {
                    let mut hazards = DpEpLaneHazards::default();
                    for slot in 0..lanes {
                        let (succ, trials) = self.rank_lanes[rank].get(slot as i64, 1);
                        hazards.push(DpEpLaneHazard::fused(8, succ, trials));
                    }
                    make_report(
                        lanes,
                        native_batch,
                        &self.cands,
                        hazards,
                        (rank == 0).then(|| Arc::clone(&self.policy)),
                        self.last_obs[rank].take(),
                        true,
                    )
                })
                .collect();
            self.policy.lock().unwrap().ingest_observations(&reports);
            let elected = elect_dp_ep_spec(&reports, lanes, false, self.step).expect("elected");
            let elected = (elected.graph.to_string(), elected.packed);
            let batch = self
                .cands
                .iter()
                .find(|c| c.graph == elected.0 && c.packed == elected.1)
                .expect("elected candidate")
                .batch;
            let packed = elected.1;
            choices.push((batch, packed));

            let hazard = if batch == 12 {
                b12_hazard
            } else {
                native_hazard
            };
            let offered = (packed / lanes).saturating_sub(1).min(7);
            for rank in 0..4 {
                let mut emitted = 0;
                let mut accepted_sum = 0;
                let mut trials_sum = 0;
                for slot in 0..lanes {
                    let mut accepted = 0;
                    for depth in 0..offered {
                        if draw(self.step, rank, slot, depth) >= hazard {
                            break;
                        }
                        accepted += 1;
                    }
                    let (a, t) = self.rank_lanes[rank].observe(slot as i64, 1, offered, accepted);
                    emitted += 1 + accepted;
                    accepted_sum += u64::from(a);
                    trials_sum += u64::from(t);
                }
                let wall_us = walls
                    .iter()
                    .find(|&&(b, p, _)| b == batch && p == packed)
                    .expect("elected wall")
                    .2;
                self.last_obs[rank] = Some(DpEpSpecStepObs {
                    world_step: self.step,
                    split: false,
                    batch,
                    packed,
                    executed_packed: None,
                    submitted_lanes: lanes,
                    emitted_tokens: emitted,
                    offered_trials: trials_sum as u32,
                    accepted_drafts: accepted_sum as u32,
                    wall_us,
                    steady: true,
                });
            }
            self.step += 1;
        }
        choices
    }
}

#[test]
fn skewed_fleet_prices_native_budget_against_the_busiest_token_owner() {
    let six = make_cands(6, &[7, 18, 48]);
    let four = make_cands(4, &[13, 32]);
    let two = make_cands(2, &[7, 16]);
    for (peer_ceiling, expected) in [(8, 48), (4, 18)] {
        let mut reports: [DpEpRankStepReport; 4] = Default::default();
        for (rank, (lanes, cands, ceiling)) in [
            (6, &six, 3),
            (4, &four, peer_ceiling),
            (4, &four, peer_ceiling),
            (2, &two, 8),
        ]
        .into_iter()
        .enumerate()
        {
            let mut hazards = DpEpLaneHazards::default();
            for _ in 0..lanes {
                hazards.push(DpEpLaneHazard {
                    ceiling,
                    ..Default::default()
                });
            }
            let demand = hazards.total_demand(8);
            let local = cands.iter().find(|c| c.packed >= demand).unwrap();
            let mut r = make_report(lanes, local.batch, cands, hazards, None, None, true);
            r.spec_graph = Some(local.graph.clone());
            r.spec_packed = local.packed;
            reports[rank] = r;
        }
        reports[0].spec_policy = Some(Arc::new(Mutex::new(DpEpSpecPolicy::default())));
        assert_eq!(
            elect_dp_ep_spec(&reports, 6, false, 1).unwrap().packed,
            expected
        );
    }
}

#[test]
fn censored_mle_lane_hazard_has_no_right_censoring_bias() {
    let mut lanes = DpEpRankSpecLanes::default();
    // Offering 3 drafts and accepting all 3 records 3 successes in 3 trials
    // (100% observed hazard), never inventing a failure at depth 4.
    let (acc, tr) = lanes.observe(0, 1, 3, 3);
    assert_eq!((acc, tr), (3, 3));
    assert_eq!(lanes.get(0, 1), (3.0, 3.0));

    // Offering 7 drafts and accepting 1 records 1 success in 2 trials
    // (depth 1 passed, depth 2 failed).
    let (acc2, tr2) = lanes.observe(1, 1, 7, 1);
    assert_eq!((acc2, tr2), (1, 2));
    assert_eq!(lanes.get(1, 1), (1.0, 2.0));

    // Reusing slot 0 for generation 2 clears prior request evidence.
    assert_eq!(lanes.get(0, 2), (0.0, 0.0));
    lanes.observe(0, 2, 7, 0);
    assert_eq!(lanes.get(0, 2), (0.0, 1.0));
}

#[test]
fn dense_and_sparse_slot_identities_survive_refill() {
    let mut lanes = DpEpRankSpecLanes::default();
    let bound = MAX_INLINE_SPEC_LANES as i64;
    let slots = [0, bound - 1, bound, -1, 1_i64 << 32, i64::MIN, i64::MAX];
    for (n, &slot) in slots.iter().enumerate() {
        assert_eq!(lanes.get(slot, 0), (0.0, 0.0));
        lanes.observe(slot, 0, 8, n);
    }
    // Gaps materialized by the indexed path carry no evidence, even for
    // generation zero. A zero-trial observation must not retire a slot.
    assert_eq!(lanes.get(1, 0), (0.0, 0.0));
    for (n, &slot) in slots.iter().enumerate() {
        assert_eq!(lanes.observe(slot, i64::MIN, 0, 7), (0, 0));
        assert_eq!(lanes.get(slot, 0), (n as f32, (n + 1) as f32));
        assert_eq!(lanes.get(slot, i64::MIN), (0.0, 0.0));
        lanes.observe(slot, i64::MIN, 5, 7);
        lanes.observe(slot, i64::MIN, 3, 1);
        assert_eq!(lanes.get(slot, i64::MIN), (5.0, 6.0));
        assert_eq!(lanes.get(slot, 0), (0.0, 0.0));
    }
}

#[test]
fn c1_prices_half_depth_without_forcing_it_on_high_survival_lanes() {
    let cands = make_cands(1, &[2, 4, 8]);
    let policy = Arc::new(Mutex::new(DpEpSpecPolicy::default()));
    // Single-row step medians from dpforce: P4 unforced, P8 forced.
    // Supply both prices; change only the live owner's draft history.
    for (packed, wall_us) in [(4, 14_030), (8, 19_770)] {
        let mut policy = policy.lock().unwrap();
        let rung = policy.rungs.entry((false, 1, packed, 1)).or_default();
        for _ in 0..MIN_STEADY_SAMPLES {
            rung.push_wall(wall_us);
        }
    }
    for (succ, expected) in [(4.0, 4), (19.0, 8)] {
        let mut reports: [DpEpRankStepReport; 4] = Default::default();
        reports[0].spec_policy = Some(Arc::clone(&policy));
        reports[2] = make_report(1, 1, &cands, make_hazards(1, succ, 20.0), None, None, true);
        let winner = elect_dp_ep_spec(&reports, 1, false, 1).unwrap();
        assert_eq!(winner.packed, expected);
    }
}

#[test]
fn partial_b6_b8_calibration_cannot_price_more_than_the_current_tail() {
    for batch in [6, 8] {
        let (tight, wide) = (3 * batch, 8 * batch);
        let cands = make_cands(batch, &[batch + 1, tight, wide]);
        let policy = Arc::new(Mutex::new(DpEpSpecPolicy::default()));
        for (packed, wall_us) in [(tight, 30_000), (wide, 39_000)] {
            let mut policy = policy.lock().unwrap();
            let rung = policy.rungs.entry((false, batch, packed, 1)).or_default();
            for _ in 0..MIN_STEADY_SAMPLES {
                rung.push_wall(wall_us);
            }
            if packed == wide {
                // Earlier full-depth lanes outperformed their hazard forecast.
                rung.cal_actual = 130.0;
                rung.cal_pred = 90.0;
            }
        }

        // Five or seven lanes on one rank, the other three idle. With
        // four rows left per lane the incumbent still exceeds the tight
        // rung in demand, but cannot earn its 30% time premium. With
        // eight rows left the same high-survival lanes justify going wide.
        let lanes = batch - 1;
        for (ceiling, expected) in [(4, tight), (8, wide)] {
            let mut hazards = DpEpLaneHazards::default();
            for _ in 0..lanes {
                hazards.push(DpEpLaneHazard::fused(ceiling, 24.0, 24.0));
            }
            let mut reports: [DpEpRankStepReport; 4] = Default::default();
            reports[0] = make_report(
                lanes,
                batch,
                &cands,
                hazards,
                Some(Arc::clone(&policy)),
                None,
                true,
            );
            let winner = elect_dp_ep_spec(&reports, lanes, false, 1).unwrap();
            assert_eq!(winner.packed, expected, "B{batch}, ceiling {ceiling}");
        }
    }
}

#[test]
fn batch_up_prices_the_tightest_full_owner_budget_and_keeps_the_anchor() {
    let mut cands = make_cands(8, &[64]).to_vec();
    cands.extend(make_cands(12, &[35, 58, 96]).iter().cloned());
    let cands = Arc::from(cands);
    // Eight short lanes request 32 rows; seven long lanes request 56.
    // A partial hazard report must not let P35 masquerade as full demand.
    let cases = [(7, 20_000, 58), (7, 40_000, 96), (1, 20_000, 58)];
    for (peer_hazards, tight_wall, expected) in cases {
        let policy = Arc::new(Mutex::new(DpEpSpecPolicy::default()));
        let mut short = make_hazards(8, 0.0, 0.0);
        for lane in &mut short.as_mut_slice()[..8] {
            lane.ceiling = 4;
        }
        let reports = [
            make_report(8, 8, &cands, short, Some(Arc::clone(&policy)), None, true),
            make_report(
                7,
                8,
                &cands,
                make_hazards(peer_hazards, 0.0, 0.0),
                None,
                None,
                true,
            ),
        ];
        // Supply synthetic, independent prices as each graph is explored.
        let prices = [(8, 64, 50_000), (12, 96, 30_000), (12, 58, tight_wall)];
        for (batch, packed, wall) in prices {
            assert_eq!(
                elect_dp_ep_spec(&reports, 8, false, 1).unwrap().packed,
                packed
            );
            let mut p = policy.lock().unwrap();
            let pending = p.pending[0].unwrap();
            assert_eq!((pending.batch, pending.load_bucket), (batch, 2));
            assert!(!pending.selective);
            let rung = p.rungs.get_mut(&(false, batch, packed, 2)).unwrap();
            for _ in 0..MIN_STEADY_SAMPLES {
                rung.push_wall(wall);
            }
        }
        assert_eq!(
            elect_dp_ep_spec(&reports, 8, false, 2).unwrap().packed,
            expected
        );
    }
}

// Keep #1779's partial-tail bound separate from batch-up election coverage.
#[test]
fn cross_batch_low_yield_elects_b12_and_healthy_native_rungs_stay() {
    // #998 c98746: B6P48/B8P64 take 23.14/22.93 ms with collapsed
    // acceptance, while B12P96 takes 26.58 ms at ~0.316 accepted/offered.
    // Use integer per-rank observations around those ratios at C20–C32.
    let mut all_cands = Vec::new();
    for (batch, packed) in [(6, 48), (8, 64), (12, 96)] {
        all_cands.extend(make_cands(batch, &[packed]).iter().cloned());
    }
    let cands: Arc<[DpEpSpecCandidate]> = all_cands.into();

    for lanes in 5..=8usize {
        let native_batch = if lanes <= 6 { 6 } else { 8 };
        let native_packed = if native_batch == 6 { 48 } else { 64 };
        for healthy_native in [false, true] {
            let policy = Arc::new(Mutex::new(DpEpSpecPolicy::default()));
            let mut last_obs: [Option<DpEpSpecStepObs>; 4] = Default::default();
            let mut settled = Vec::new();

            for step in 1..=24u64 {
                let reports: Vec<DpEpRankStepReport> = (0..4)
                    .map(|rank| {
                        make_report(
                            lanes,
                            native_batch,
                            &cands,
                            make_hazards(lanes, 16.0, 20.0),
                            (rank == 0).then(|| Arc::clone(&policy)),
                            last_obs[rank].take(),
                            true,
                        )
                    })
                    .collect();
                policy.lock().unwrap().ingest_observations(&reports);
                let elected = elect_dp_ep_spec(&reports, lanes, false, step).expect("elected spec");
                let batch = cands
                    .iter()
                    .find(|c| c.graph.as_str() == elected.graph)
                    .expect("elected candidate")
                    .batch;
                if step > 12 {
                    settled.push((batch, elected.packed));
                }

                let healthy_b12 = match lanes {
                    5 => 11,
                    6 => 13,
                    7 => 16,
                    8 => 18,
                    _ => unreachable!(),
                };
                let collapsed_native = match lanes {
                    5 | 6 => 5,
                    7 => 6,
                    8 => 7,
                    _ => unreachable!(),
                };
                // Committed IDs are measured independently of acceptance.
                // `offered_trials` is right-censored, not the 7*N raw offers.
                let accepted = if batch == 12 || healthy_native {
                    if healthy_native {
                        3 * lanes
                    } else {
                        healthy_b12
                    }
                } else {
                    collapsed_native
                };
                let wall_us = match batch {
                    6 => 23_140,
                    8 => 22_930,
                    12 => 26_580,
                    _ => unreachable!("unexpected batch {batch}"),
                };
                last_obs.fill(Some(DpEpSpecStepObs {
                    world_step: step,
                    split: false,
                    batch,
                    packed: elected.packed,
                    executed_packed: None,
                    submitted_lanes: lanes,
                    emitted_tokens: lanes + accepted,
                    offered_trials: (lanes + accepted) as u32,
                    accepted_drafts: accepted as u32,
                    wall_us,
                    steady: true,
                }));
            }

            if healthy_native {
                assert!(
                    settled
                        .iter()
                        .all(|&(batch, packed)| batch == native_batch && packed == native_packed),
                    "healthy native B{native_batch} lost at {lanes} lanes/rank: {settled:?}"
                );
            } else {
                assert!(
                    settled
                        .iter()
                        .all(|&(batch, packed)| batch == 12 && packed == 96),
                    "collapsed B{native_batch} did not elect B12P96 at {lanes} lanes/rank: {settled:?}"
                );
            }
        }
    }
}

#[test]
fn cross_batch_dynamic_hazards_do_not_lock_onto_collapsed_b8() {
    let mut all_cands = make_cands(8, &[9, 24, 64]).to_vec();
    all_cands.extend(make_cands(12, &[13, 35, 58, 96]).iter().cloned());
    let cands: Arc<[DpEpSpecCandidate]> = all_cands.into();
    let cases = [
        (
            false,
            vec![(8, 64, 28_000), (8, 24, 22_000), (12, 96, 36_000)],
        ),
        (
            true,
            vec![(8, 64, 28_000), (8, 24, 19_500), (12, 96, 30_500)],
        ),
        (
            false,
            vec![(8, 64, 22_930), (8, 24, 22_990), (12, 96, 26_580)],
        ),
    ];

    for (prewarm_b12, walls) in cases {
        let mut world = DynamicSpecWorld::new(Arc::clone(&cands));
        if prewarm_b12 {
            // C36 and C32 both execute B12 in load bucket 3. Warm it on
            // healthy nine-lane ranks before returning to collapsed B8.
            world.run(
                9,
                12,
                12,
                0.71,
                0.71,
                &[(12, 96, 30_500), (12, 58, 25_000), (12, 35, 22_000)],
            );
        }
        let choices = world.run(8, 8, 300, 0.49, 0.71, &walls);
        let settled = &choices[20..];
        let b12 = settled
            .iter()
            .filter(|&&(batch, packed)| batch == 12 && packed == 96)
            .count();
        assert!(
            b12 >= 250,
            "B12's measured rate advantage was lost after exploration (prewarm={prewarm_b12}): {b12}/{}; choices={choices:?}",
            settled.len(),
        );
        let pop_h = world.policy.lock().unwrap().pop_hazard();
        assert!(
            pop_h > 0.65,
            "full-budget B12 did not repair population hazard (prewarm={prewarm_b12}): {pop_h:.3}"
        );
    }
}

#[test]
fn candidate_filter_matches_c64_and_p256_catalogs_and_skips_degenerate_rungs() {
    // C1: a full lane can compare P4 with P8, but a short tail stays put.
    assert!(is_adaptive_candidate_packed(4, 8, 1, 8));
    assert!(!is_adaptive_candidate_packed(4, 8, 1, 7));
    assert!(is_adaptive_candidate_packed(8, 8, 1, 8));

    // C4 (B=1, R=4, max_P=8 -> fleet 32): P=4 eligible, P=2 pruned (< ceil(8/3)=3).
    assert!(is_adaptive_candidate_packed(4, 8, 1, 32));
    assert!(!is_adaptive_candidate_packed(2, 8, 1, 32));

    // C64 (B=16, R=4, max_P=128 -> fleet 512): P=78 & P=47 eligible (>= ceil(128/3)=43),
    // P=28 & P=17 pruned.
    assert!(is_adaptive_candidate_packed(128, 128, 16, 512));
    assert!(is_adaptive_candidate_packed(78, 128, 16, 512));
    assert!(is_adaptive_candidate_packed(47, 128, 16, 512));
    assert!(!is_adaptive_candidate_packed(28, 128, 16, 512));
    assert!(!is_adaptive_candidate_packed(17, 128, 16, 512));

    // C128 on P<=128: P=65 (2.03 rows/lane) eligible, P=33 pruned.
    assert!(is_adaptive_candidate_packed(128, 128, 32, 512));
    assert!(is_adaptive_candidate_packed(65, 128, 32, 512));
    assert!(!is_adaptive_candidate_packed(33, 128, 32, 512));

    // C128 on P<=256 (B256/H256): P=92 (2.88 rows/lane) eligible, P=55 & P=33 pruned.
    assert!(is_adaptive_candidate_packed(256, 256, 32, 1024));
    assert!(is_adaptive_candidate_packed(92, 256, 32, 1024));
    assert!(!is_adaptive_candidate_packed(55, 256, 32, 1024));
    assert!(!is_adaptive_candidate_packed(33, 256, 32, 1024));

    // C256 on P<=128: P=65 (1.02 rows/lane) pruned (< 2*64=128), zero waste.
    assert!(is_adaptive_candidate_packed(128, 128, 64, 512));
    assert!(!is_adaptive_candidate_packed(65, 128, 64, 512));

    // C256 on P<=256 (B256/H256): P=129 (2.02 rows/lane) eligible, P=65 pruned.
    assert!(is_adaptive_candidate_packed(256, 256, 64, 1024));
    assert!(is_adaptive_candidate_packed(129, 256, 64, 1024));
    assert!(!is_adaptive_candidate_packed(65, 256, 64, 1024));

    // Partial B=64 occupancy (33 active lanes/rank): P=65 (1.97 rows/lane) still
    // pruned on P<=128, while P=129 (3.91 rows/lane) is eligible on P<=256.
    assert!(!is_adaptive_candidate_packed(65, 128, 33, 512));
    assert!(is_adaptive_candidate_packed(129, 256, 33, 1024));
}

#[test]
fn adaptive_policy_selects_b16w8p78_when_measured_c64_rate_beats_p128() {
    let policy = Arc::new(Mutex::new(DpEpSpecPolicy::default()));
    let cands = make_cands(16, &[17, 28, 47, 78, 128]);
    let mut last_obs: [Option<DpEpSpecStepObs>; 4] = Default::default();
    let mut chosen_after_warm = Vec::new();

    // Simulate 24 steady C64 rounds across all three eligible rungs
    // (P=128 -> 74.5 ms, ~3.75 emit/L; P=78 -> 59.1 ms, ~3.50 emit/L;
    // P=47 -> 52.0 ms, ~2.50 emit/L).
    for step in 1..=24u64 {
        let reports: Vec<DpEpRankStepReport> = (0..4)
            .map(|rank| {
                make_report(
                    16,
                    16,
                    &cands,
                    make_hazards(16, 11.0, 14.5),
                    (rank == 0).then(|| Arc::clone(&policy)),
                    last_obs[rank].take(),
                    true,
                )
            })
            .collect();
        policy.lock().unwrap().ingest_observations(&reports);
        let elected = elect_dp_ep_spec(&reports, 16, false, step).expect("elected spec");
        if step > 14 {
            chosen_after_warm.push(elected.packed);
        }
        let (wall_us, emit_per_rank, acc_per_rank, trials_per_rank) = match elected.packed {
            128 => (74_570, 60, 44, 58), // ~3.75 emit/L -> 50.3 tok/L/s
            78 => (59_100, 56, 40, 52),  // ~3.50 emit/L -> 59.2 tok/L/s (+17%)
            47 => (52_000, 40, 24, 30),  // ~2.50 emit/L -> 48.1 tok/L/s
            _ => unreachable!("unexpected packed {}", elected.packed),
        };
        last_obs.fill(Some(DpEpSpecStepObs {
            world_step: step,
            split: false,
            batch: 16,
            packed: elected.packed,
            executed_packed: None,
            submitted_lanes: 16,
            emitted_tokens: emit_per_rank,
            offered_trials: trials_per_rank,
            accepted_drafts: acc_per_rank,
            wall_us,
            steady: true,
        }));
    }

    assert!(
        chosen_after_warm.iter().all(|&p| p == 78),
        "expected controller to lock onto P=78 after exploring P=128/78/47, got {chosen_after_warm:?}"
    );
}

#[test]
fn adaptive_policy_stays_on_incumbent_p128_when_shallow_slope_favors_p128() {
    let policy = Arc::new(Mutex::new(DpEpSpecPolicy::default()));
    let cands = make_cands(16, &[17, 28, 47, 78, 128]);
    let mut last_obs: [Option<DpEpSpecStepObs>; 4] = Default::default();
    let mut chosen_after_warm = Vec::new();

    // Shallow P-slope (P=128 -> 74.0 ms, P=78 -> 71.0 ms, P=47 -> 68.0 ms) at
    // high acceptance: P=128 yields 5.0 emit/L and wins clearly.
    for step in 1..=24u64 {
        let reports: Vec<DpEpRankStepReport> = (0..4)
            .map(|rank| {
                make_report(
                    16,
                    16,
                    &cands,
                    make_hazards(16, 16.0, 18.0),
                    (rank == 0).then(|| Arc::clone(&policy)),
                    last_obs[rank].take(),
                    true,
                )
            })
            .collect();
        policy.lock().unwrap().ingest_observations(&reports);
        let elected = elect_dp_ep_spec(&reports, 16, false, step).expect("elected spec");
        if step > 14 {
            chosen_after_warm.push(elected.packed);
        }
        let (wall_us, emit_per_rank, acc_per_rank, trials_per_rank) = match elected.packed {
            128 => (74_000, 80, 64, 72),
            78 => (71_000, 68, 52, 58),
            47 => (68_000, 44, 28, 31),
            _ => unreachable!("unexpected packed {}", elected.packed),
        };
        last_obs.fill(Some(DpEpSpecStepObs {
            world_step: step,
            split: false,
            batch: 16,
            packed: elected.packed,
            executed_packed: None,
            submitted_lanes: 16,
            emitted_tokens: emit_per_rank,
            offered_trials: trials_per_rank,
            accepted_drafts: acc_per_rank,
            wall_us,
            steady: true,
        }));
    }

    assert!(
        chosen_after_warm.iter().all(|&p| p == 128),
        "expected controller to keep incumbent P=128 under shallow P-slope, got {chosen_after_warm:?}"
    );
}

#[test]
fn lazy_build_rounds_are_excluded_from_median_wall_time() {
    let mut policy = DpEpSpecPolicy::default();
    let make_step_reports = |step: u64, wall_us: u64, steady: bool| -> Vec<DpEpRankStepReport> {
        (0..4)
            .map(|rank| {
                let mut r = DpEpRankStepReport::default();
                r.last_spec_obs = Some(DpEpSpecStepObs {
                    world_step: step,
                    split: false,
                    batch: 16,
                    packed: 78,
                    executed_packed: None,
                    submitted_lanes: 16,
                    emitted_tokens: 56,
                    offered_trials: 52,
                    accepted_drafts: 40,
                    wall_us: if rank == 2 && !steady {
                        450_000
                    } else {
                        wall_us
                    },
                    steady: if rank == 2 { steady } else { true },
                });
                r
            })
            .collect()
    };

    // Rank 2 did a 450 ms lazy CUDA graph build -> must NOT pollute wall_ring.
    policy.ingest_observations(&make_step_reports(1, 59_000, false));
    assert_eq!(policy.steady_samples(16, 78, 4), 0);
    assert_eq!(policy.median_wall_us(16, 78, 4), None);

    // Next steady round lands cleanly at 59 ms.
    policy.ingest_observations(&make_step_reports(2, 59_000, true));
    assert_eq!(policy.steady_samples(16, 78, 4), 1);
    assert_eq!(policy.median_wall_us(16, 78, 4), Some(59_000));
}

#[test]
fn non_adaptive_flag_pins_widest_incumbent_without_exploration() {
    let policy = Arc::new(Mutex::new(DpEpSpecPolicy::default()));
    let cands = make_cands(16, &[17, 28, 47, 78, 128]);
    let reports: Vec<DpEpRankStepReport> = (0..4)
        .map(|rank| {
            make_report(
                16,
                16,
                &cands,
                make_hazards(16, 11.0, 14.5),
                (rank == 0).then(|| Arc::clone(&policy)),
                None,
                false,
            )
        })
        .collect();
    let elected = elect_dp_ep_spec(&reports, 16, false, 1).expect("elected spec");
    assert_eq!(elected.packed, 128);
    assert_eq!(elected.graph, "packed-speculative16x8-drafts7-tokens128");
}

#[test]
fn load_bucket_isolates_skewed_c8_b4_from_full_c16_b4() {
    let policy = Arc::new(Mutex::new(DpEpSpecPolicy::default()));
    let cands = make_cands(4, &[5, 13, 32]);
    let mut last_obs: [Option<DpEpSpecStepObs>; 4] = Default::default();

    // Phase 1: skewed C8 wave (`[4, 2, 1, 1]` = 8 fleet lanes -> bucket 2)
    // where `b4w8p32` runs fast (32.26 ms) because total fleet tokens is
    // only 64, NOT 128.
    let skew_lanes = [4usize, 2, 1, 1];
    for step in 1..=10u64 {
        let reports: Vec<DpEpRankStepReport> = (0..4)
            .map(|rank| {
                make_report(
                    skew_lanes[rank],
                    4,
                    &cands,
                    make_hazards(skew_lanes[rank], 12.0, 16.0),
                    (rank == 0).then(|| Arc::clone(&policy)),
                    last_obs[rank].take(),
                    true,
                )
            })
            .collect();
        policy.lock().unwrap().ingest_observations(&reports);
        let elected = elect_dp_ep_spec(&reports, 4, false, step).expect("elected spec");
        let wall_us = match elected.packed {
            32 => 32_260,
            13 => 28_500,
            _ => unreachable!("unexpected packed {}", elected.packed),
        };
        for (rank, obs) in last_obs.iter_mut().enumerate() {
            let lanes = skew_lanes[rank];
            *obs = Some(DpEpSpecStepObs {
                world_step: step,
                split: false,
                batch: 4,
                packed: elected.packed,
                executed_packed: None,
                submitted_lanes: lanes,
                emitted_tokens: lanes * 3,
                offered_trials: (lanes * 4) as u32,
                accepted_drafts: (lanes * 2) as u32,
                wall_us,
                steady: true,
            });
        }
    }
    assert_eq!(
        policy.lock().unwrap().median_wall_us(4, 32, 2),
        Some(32_260)
    );
    assert_eq!(policy.lock().unwrap().median_wall_us(4, 32, 4), None);

    // Phase 2: full C16 wave (`[4, 4, 4, 4]` = 16 fleet lanes -> bucket 4)
    // where `b4w8p32` is 40.26 ms (128 fleet tokens) and `b4w8p13` is
    // 28.25 ms (52 fleet tokens, +10% tok/s with device_prefix). Bucket 4
    // must measure `b4w8p32` freshly instead of inheriting C8's 32.26 ms.
    let mut chosen_c16 = Vec::new();
    for step in 11..=30u64 {
        let reports: Vec<DpEpRankStepReport> = (0..4)
            .map(|rank| {
                make_report(
                    4,
                    4,
                    &cands,
                    make_hazards(4, 11.0, 15.0),
                    (rank == 0).then(|| Arc::clone(&policy)),
                    last_obs[rank].take(),
                    true,
                )
            })
            .collect();
        policy.lock().unwrap().ingest_observations(&reports);
        let elected = elect_dp_ep_spec(&reports, 4, false, step).expect("elected spec");
        if step > 20 {
            chosen_c16.push(elected.packed);
        }
        let (wall_us, emit_per_rank) = match elected.packed {
            32 => (40_260, 14), // 3.50 tok/L -> 86.9 tok/L/s
            13 => (28_250, 11), // 2.75 tok/L -> 97.3 tok/L/s (+12%)
            _ => unreachable!("unexpected packed {}", elected.packed),
        };
        last_obs.fill(Some(DpEpSpecStepObs {
            world_step: step,
            split: false,
            batch: 4,
            packed: elected.packed,
            executed_packed: None,
            submitted_lanes: 4,
            emitted_tokens: emit_per_rank,
            offered_trials: 14,
            accepted_drafts: 10,
            wall_us,
            steady: true,
        }));
    }
    assert_eq!(
        policy.lock().unwrap().median_wall_us(4, 32, 4),
        Some(40_260)
    );
    assert!(
        chosen_c16.iter().all(|&p| p == 13),
        "expected full C16 bucket 4 to pick P=13 without C8 skew poisoning, got {chosen_c16:?}"
    );
}

#[test]
fn dpx3_c64_and_p256_full_catalog_adaptive_candidates_and_c256_b64_prune() {
    // Exact packed-speculative rungs declared in package-dp4ep4-c64 (P<=128,
    // 32 graphs), package-dpx3 (extra B=6 t29 & B=12 t21), and the P<=256
    // B256/H256 catalog (32 graphs, #998 c98195).
    let c64_cases: &[(usize, &[usize], usize, &[usize])] = &[
        (1, &[2, 4, 8], 1, &[8, 4]),     // C1: one full lane can price P4
        (1, &[2, 4, 8], 4, &[8, 4]),     // C4: fleet=32 -> 8, 4
        (2, &[3, 7, 16], 4, &[16, 7]),   // C8: fleet=64 -> 16, 7
        (4, &[5, 13, 32], 4, &[32, 13]), // C16: fleet=128 -> 32, 13
        (6, &[7, 18, 48], 4, &[48, 18]), // C64 pkg drops t29
        (8, &[9, 24, 64], 4, &[64, 24]), // C32: fleet=256 -> 64, 24
        (12, &[13, 35, 58, 96], 4, &[96, 58, 35]), // 35 >= 32 -> eligible
        (16, &[17, 28, 47, 78, 128], 4, &[128, 78, 47]), // 47 >= 43 -> eligible
        (24, &[25, 57, 128], 4, &[128, 57]), // 57 >= 48 -> eligible
        (32, &[33, 65, 128], 4, &[128, 65]), // C128: 65 >= 64 -> eligible
        (64, &[65, 128], 4, &[128]),     // C256 P128: 65 < 128 -> pruned
    ];
    let p256_cases: &[(usize, &[usize], usize, &[usize])] = &[
        (12, &[13, 35, 96], 4, &[96, 35]),
        (16, &[17, 47, 128], 4, &[128, 47]),
        (24, &[25, 69, 115, 192], 4, &[192, 115, 69]),
        (32, &[33, 55, 92, 256], 4, &[256, 92]), // C128 P256: prevents 8-row pin
        (64, &[65, 129, 256], 4, &[256, 129]),   // C256 P256: live P256 vs P129
    ];
    let dpx3_extra: &[(usize, &[usize], usize, &[usize])] = &[
        (6, &[7, 18, 29, 48], 4, &[48, 29, 18]),
        (12, &[13, 21, 35, 58, 96], 4, &[96, 58, 35]),
    ];
    for &(batch, all_p, active_ranks, expected) in c64_cases
        .iter()
        .chain(p256_cases.iter())
        .chain(dpx3_extra.iter())
    {
        let max_p = *all_p.iter().max().unwrap();
        let fleet_tokens = active_ranks * max_p;
        let mut kept: Vec<usize> = all_p
            .iter()
            .copied()
            .filter(|&p| is_adaptive_candidate_packed(p, max_p, batch, fleet_tokens))
            .collect();
        kept.sort_unstable_by(|a, b| b.cmp(a));
        assert_eq!(
            kept, expected,
            "unexpected eligible P set for batch={batch} max_p={max_p} active_ranks={active_ranks}"
        );
    }
}

#[test]
fn b256_c128_selects_t92_without_pop_hazard_selection_inflation() {
    // On B256 at C128 each rank spends 32 of P92's rows on pending tokens.
    // Its 16 easy lanes share the remaining 60 drafts, accepting 50. Hard
    // lanes get none. P92 emits 82 tokens/rank in 70 ms versus P256's
    // 128 in 125 ms; P92's selectively sampled trials must not set pop_h.
    let policy = Arc::new(Mutex::new(DpEpSpecPolicy::default()));
    let cands = make_cands(32, &[33, 55, 92, 256]);
    let mut last_obs: [Option<DpEpSpecStepObs>; 4] = Default::default();
    let mut rank_lanes = DpEpRankSpecLanes::default();
    let mut steady_choices = Vec::new();

    for step in 1..=80u64 {
        let mut hazards = DpEpLaneHazards::default();
        for slot in 0..32i64 {
            let (succ, trials) = rank_lanes.get(slot, 1);
            hazards.push(DpEpLaneHazard::fused(8, succ, trials));
        }
        let reports: Vec<DpEpRankStepReport> = (0..4)
            .map(|rank| {
                make_report(
                    32,
                    32,
                    &cands,
                    hazards.clone(),
                    (rank == 0).then(|| Arc::clone(&policy)),
                    last_obs[rank].take(),
                    true,
                )
            })
            .collect();
        policy.lock().unwrap().ingest_observations(&reports);
        let elected = elect_dp_ep_spec(&reports, 32, false, step).expect("elected spec");
        if step > 10 && step != 56 {
            steady_choices.push(elected.packed);
        }

        let mut emit = 0usize;
        let mut acc_sum = 0u32;
        let mut tr_sum = 0u32;
        for slot in 0..32i64 {
            let easy = slot < 16;
            let (offered, accepted) = match (elected.packed, easy) {
                (256, true) => (7, 5),  // ~0.83 hazard on easy lanes
                (256, false) => (7, 1), // ~0.50 hazard on hard lanes
                (92, true) if slot < 10 => (4, 3),
                (92, true) if slot < 12 => (4, 4),
                (92, true) => (3, 3),
                (92, false) => (0, 0), // hard lanes receive 0 drafts (unobserved)
                _ => unreachable!("unexpected packed {}", elected.packed),
            };
            emit += 1 + accepted;
            if offered > 0 {
                let (a, t) = rank_lanes.observe(slot, 1, offered, accepted);
                acc_sum += a;
                tr_sum += t;
            }
        }
        assert!(emit <= elected.packed);
        let wall_us = if elected.packed == 256 {
            125_000
        } else {
            70_000
        };
        last_obs.fill(Some(DpEpSpecStepObs {
            world_step: step,
            split: false,
            batch: 32,
            packed: elected.packed,
            executed_packed: None,
            submitted_lanes: 32,
            emitted_tokens: emit,
            offered_trials: tr_sum,
            accepted_drafts: acc_sum,
            wall_us,
            steady: true,
        }));
    }

    // The P256 incumbent observes 6/8 successes per easy/hard pair;
    // P92's selected lanes alone would push the population above 0.80.
    let pop_h = policy.lock().unwrap().pop_hazard();
    assert!(
        pop_h < 0.80,
        "tighter device_prefix trials inflated pop_hazard to {pop_h:.3}"
    );
    let t92_count = steady_choices.iter().filter(|&&p| p == 92).count();
    assert_eq!(
        t92_count,
        steady_choices.len(),
        "expected steady lock onto P=92 without thrashing back to P=256: {steady_choices:?}"
    );
}

#[test]
fn collapsed_incumbent_yield_breaks_below_old_floor_and_yields_to_healthier_rung() {
    // C32 (`8x8-tokens{9,24,64}`): incumbent `tokens64` suffers an anomalous
    // yield collapse (~2.1 tok/L at 50.5 ms -> 41.6 tok/L/s) while `tokens24`
    // emits healthy ~2.6 tok/L at 35.0 ms (74.3 tok/L/s). `cal_ratio` must
    // drop below the legacy 0.70 floor rather than artificially propping up
    // the collapsed rung.
    let policy = Arc::new(Mutex::new(DpEpSpecPolicy::default()));
    let cands = make_cands(8, &[9, 24, 64]);
    let mut last_obs: [Option<DpEpSpecStepObs>; 4] = Default::default();
    let mut late_choices = Vec::new();

    for step in 1..=120u64 {
        let reports: Vec<DpEpRankStepReport> = (0..4)
            .map(|rank| {
                make_report(
                    8,
                    8,
                    &cands,
                    make_hazards(8, 16.0, 20.0), // healthy lane prior ~0.80
                    (rank == 0).then(|| Arc::clone(&policy)),
                    last_obs[rank].take(),
                    true,
                )
            })
            .collect();
        policy.lock().unwrap().ingest_observations(&reports);
        let elected = elect_dp_ep_spec(&reports, 8, false, step).expect("elected spec");
        if step > 10 {
            late_choices.push(elected.packed);
        }
        let (wall_us, emit_per_rank, acc_per_rank, trials_per_rank) = match elected.packed {
            64 => (50_500, 17, 9, 17),  // ~2.12 tok/L (collapsed vs ~4.2 predicted)
            24 => (35_000, 21, 13, 16), // ~2.62 tok/L (healthy)
            _ => unreachable!("unexpected packed {}", elected.packed),
        };
        last_obs.fill(Some(DpEpSpecStepObs {
            world_step: step,
            split: false,
            batch: 8,
            packed: elected.packed,
            executed_packed: None,
            submitted_lanes: 8,
            emitted_tokens: emit_per_rank,
            offered_trials: trials_per_rank,
            accepted_drafts: acc_per_rank,
            wall_us,
            steady: true,
        }));
    }

    let cal_64 = policy
        .lock()
        .unwrap()
        .cal_ratio(8, 64, 4)
        .expect("cal_ratio for collapsed 8x8-t64");
    assert!(
        cal_64 < 0.65,
        "expected collapsed incumbent cal_ratio below legacy 0.70 floor, got {cal_64:.3}"
    );
    // Only the scheduled periodic refreshes (at most 2 in 110 steps) should
    // visit collapsed `tokens64` once exploration finishes.
    let inc_visits = late_choices.iter().filter(|&&p| p == 64).count();
    assert!(
        inc_visits <= 3,
        "expected controller to stay on healthier tokens24 (inc_visits={inc_visits}): {late_choices:?}"
    );
}

#[test]
fn periodic_refresh_probes_stalest_non_winner_and_recovers_from_regime_shift() {
    // Phase A (B256 C256, `64x8-tokens{65,129,256}`): warm-up jitter gives
    // `tokens129` a transient 110 ms wall so `tokens256` (120 ms) wins.
    // Afterwards `tokens129` settles to 70 ms (+15% faster than `tokens256`'s
    // 130 ms). Legacy refresh only re-probed `inc_pos` (a no-op when
    // `tokens256` was already winning), locking `tokens129` out forever.
    // Stalest-non-winner refresh + 5-sample median must discover 70 ms and
    // flip cleanly to `tokens129`.
    let policy = Arc::new(Mutex::new(DpEpSpecPolicy::default()));
    let cands = make_cands(64, &[65, 129, 256]);
    let mut last_obs: [Option<DpEpSpecStepObs>; 4] = Default::default();
    let mut tail_choices = Vec::new();

    for step in 1..=200u64 {
        let reports: Vec<DpEpRankStepReport> = (0..4)
            .map(|rank| {
                make_report(
                    64,
                    64,
                    &cands,
                    make_hazards(64, 11.0, 15.0),
                    (rank == 0).then(|| Arc::clone(&policy)),
                    last_obs[rank].take(),
                    true,
                )
            })
            .collect();
        policy.lock().unwrap().ingest_observations(&reports);
        let elected = elect_dp_ep_spec(&reports, 64, false, step).expect("elected spec");
        if step > 165 {
            tail_choices.push(elected.packed);
        }
        let (wall_us, emit_per_rank, acc_per_rank, trials_per_rank) = match elected.packed {
            256 => (if step <= 20 { 120_000 } else { 130_000 }, 176, 112, 152), // 2.75 tok/L
            129 => (if step <= 10 { 110_000 } else { 70_000 }, 116, 52, 65),    // 1.81 tok/L
            _ => unreachable!("unexpected packed {}", elected.packed),
        };
        last_obs.fill(Some(DpEpSpecStepObs {
            world_step: step,
            split: false,
            batch: 64,
            packed: elected.packed,
            executed_packed: None,
            submitted_lanes: 64,
            emitted_tokens: emit_per_rank,
            offered_trials: trials_per_rank,
            accepted_drafts: acc_per_rank,
            wall_us,
            steady: true,
        }));
    }

    assert_eq!(
        policy.lock().unwrap().median_wall_us(64, 129, 4),
        Some(70_000),
        "expected stalest-non-winner refreshes to update tokens129 median to 70 ms"
    );
    let t129_tail = tail_choices.iter().filter(|&&p| p == 129).count();
    assert!(
        t129_tail >= tail_choices.len().saturating_sub(1),
        "expected controller to switch to P=129 after regime shift, got {tail_choices:?}"
    );

    // Phase B (3-candidate B=16 `[128, 78, 47]`): when middle rung `78` wins,
    // periodic refreshes must alternate across BOTH non-winners (`128` first,
    // then `47`) rather than starving `47`.
    let policy3 = Arc::new(Mutex::new(DpEpSpecPolicy::default()));
    let cands3 = make_cands(16, &[17, 28, 47, 78, 128]);
    let mut last3: [Option<DpEpSpecStepObs>; 4] = Default::default();
    let mut refreshed = Vec::new();
    for step in 1..=120u64 {
        let reports: Vec<DpEpRankStepReport> = (0..4)
            .map(|rank| {
                make_report(
                    16,
                    16,
                    &cands3,
                    make_hazards(16, 11.0, 14.5),
                    (rank == 0).then(|| Arc::clone(&policy3)),
                    last3[rank].take(),
                    true,
                )
            })
            .collect();
        policy3.lock().unwrap().ingest_observations(&reports);
        let elected = elect_dp_ep_spec(&reports, 16, false, step).expect("elected spec");
        if step > 15 && elected.packed != 78 {
            refreshed.push(elected.packed);
        }
        let (wall_us, emit) = match elected.packed {
            128 => (74_570, 60),
            78 => (59_100, 56),
            47 => (52_000, 40),
            _ => unreachable!("unexpected packed {}", elected.packed),
        };
        last3.fill(Some(DpEpSpecStepObs {
            world_step: step,
            split: false,
            batch: 16,
            packed: elected.packed,
            executed_packed: None,
            submitted_lanes: 16,
            emitted_tokens: emit,
            offered_trials: 48,
            accepted_drafts: 36,
            wall_us,
            steady: true,
        }));
    }
    assert_eq!(
        refreshed,
        vec![128, 47],
        "expected stalest-non-winner refresh to visit both 128 and 47 in staleness order"
    );
}

#[test]
#[ignore = "CPU microbenchmark; run in release mode"]
fn dp_ep_spec_policy_cpu_cost() {
    let policy = Arc::new(Mutex::new(DpEpSpecPolicy::default()));
    let cands = make_cands(16, &[17, 28, 47, 78, 128]);
    let obs = Some(DpEpSpecStepObs {
        world_step: 1,
        split: false,
        batch: 16,
        packed: 78,
        executed_packed: None,
        submitted_lanes: 16,
        emitted_tokens: 56,
        offered_trials: 52,
        accepted_drafts: 40,
        wall_us: 59_100,
        steady: true,
    });
    let reports: Vec<DpEpRankStepReport> = (0..4)
        .map(|rank| {
            make_report(
                16,
                16,
                &cands,
                make_hazards(16, 11.0, 14.5),
                (rank == 0).then(|| Arc::clone(&policy)),
                obs.clone(),
                true,
            )
        })
        .collect();
    // Warm all three rungs so steady-state rate-optimal election runs.
    for step in 1..=20u64 {
        let mut r = reports.clone();
        for item in &mut r {
            if let Some(o) = item.last_spec_obs.as_mut() {
                o.world_step = step;
                o.packed = if step <= 5 {
                    128
                } else if step <= 10 {
                    78
                } else {
                    47
                };
            }
        }
        policy.lock().unwrap().ingest_observations(&r);
        let _ = elect_dp_ep_spec(&r, 16, false, step);
    }
    let iters = 50_000u64;
    let t0 = std::time::Instant::now();
    let mut sink = 0usize;
    for step in 21..(21 + iters) {
        policy.lock().unwrap().ingest_observations(&reports);
        if let Some(e) = elect_dp_ep_spec(&reports, 16, false, step) {
            sink = sink.wrapping_add(e.packed);
        }
    }
    let ns = t0.elapsed().as_nanos() as f64 / iters as f64;
    assert!(sink > 0);
    eprintln!("dp_ep_spec_policy C64 (64 lanes, 3 cands) steady elect+ingest: {ns:.1} ns/step");

    // Also benchmark C256 (256 fleet lanes = 64/rank) on B256 P256 vs P129.
    let policy256 = Arc::new(Mutex::new(DpEpSpecPolicy::default()));
    let cands256 = make_cands(64, &[65, 129, 256]);
    let obs256 = Some(DpEpSpecStepObs {
        world_step: 1,
        split: false,
        batch: 64,
        packed: 256,
        executed_packed: None,
        submitted_lanes: 64,
        emitted_tokens: 176,
        offered_trials: 152,
        accepted_drafts: 112,
        wall_us: 120_000,
        steady: true,
    });
    let reports256: Vec<DpEpRankStepReport> = (0..4)
        .map(|rank| {
            make_report(
                64,
                64,
                &cands256,
                make_hazards(64, 11.0, 15.0),
                (rank == 0).then(|| Arc::clone(&policy256)),
                obs256.clone(),
                true,
            )
        })
        .collect();
    for step in 1..=12u64 {
        let mut r = reports256.clone();
        for item in &mut r {
            if let Some(o) = item.last_spec_obs.as_mut() {
                o.world_step = step;
                o.packed = if step <= 5 { 256 } else { 129 };
            }
        }
        policy256.lock().unwrap().ingest_observations(&r);
        let _ = elect_dp_ep_spec(&r, 64, false, step);
    }
    let t1 = std::time::Instant::now();
    for step in 13..(13 + iters) {
        policy256.lock().unwrap().ingest_observations(&reports256);
        if let Some(e) = elect_dp_ep_spec(&reports256, 64, false, step) {
            sink = sink.wrapping_add(e.packed);
        }
    }
    let ns256 = t1.elapsed().as_nanos() as f64 / iters as f64;
    assert!(sink > 0);
    eprintln!(
        "dp_ep_spec_policy C256 (256 lanes, P256 vs P129) steady elect+ingest: {ns256:.1} ns/step"
    );
}

fn make_split_ladder(shapes: &[(usize, usize, bool)]) -> Vec<crate::mtp_serve::NamedSpecGraph> {
    shapes
        .iter()
        .map(
            |&(batch, packed, device_prefix)| crate::mtp_serve::NamedSpecGraph {
                name: format!("packed-verify{batch}x8-drafts7-tokens{packed}"),
                graph: ember_core::mtp::SpecGraph {
                    batch,
                    width: 8,
                    drafts: 7,
                    packed,
                },
                device_prefix,
                draft_bindings: false,
                state_rows_per_request: 8,
                draft_cursor_lag: None,
            },
        )
        .collect()
}

#[test]
fn split_and_fused_population_priors_stay_disjoint() {
    let mut policy = DpEpSpecPolicy::default();
    assert!((policy.pop_hazard_for(false) - 0.80).abs() < 1e-9);
    assert!((policy.pop_hazard_for(true) - 0.80).abs() < 1e-9);

    // A partial report for the same world step must not update either prior.
    // Keep all four rank slots: only rank 0 carries the new observation.
    let partial_reports: [DpEpRankStepReport; 4] = std::array::from_fn(|rank| {
        let mut r = DpEpRankStepReport::default();
        if rank == 0 {
            r.last_spec_obs = Some(DpEpSpecStepObs {
                world_step: 1,
                split: true,
                batch: 6,
                packed: 48,
                executed_packed: None,
                submitted_lanes: 6,
                emitted_tokens: 6,
                offered_trials: 30,
                accepted_drafts: 0,
                wall_us: 23_100,
                steady: true,
            });
        }
        r
    });
    policy.ingest_observations(&partial_reports);
    assert!((policy.pop_hazard_for(true) - 0.80).abs() < 1e-9);
    assert!((policy.pop_hazard_for(false) - 0.80).abs() < 1e-9);

    // The complete non-selective split round with 0/30 accepted then drags
    // only the split prior (8/10 -> 8/40 = 0.20), without counting the
    // partial rank-0 observation first.
    let split_reports: [DpEpRankStepReport; 4] = std::array::from_fn(|rank| {
        let mut r = DpEpRankStepReport::default();
        r.last_spec_obs = Some(DpEpSpecStepObs {
            world_step: 1,
            split: true,
            batch: 6,
            packed: 48,
            executed_packed: None,
            submitted_lanes: usize::from(rank == 0) * 6,
            emitted_tokens: usize::from(rank == 0) * 6,
            offered_trials: if rank == 0 { 30 } else { 0 },
            accepted_drafts: 0,
            wall_us: 23_100,
            steady: true,
        });
        r
    });
    policy.ingest_observations(&split_reports);
    assert!((policy.pop_hazard_for(true) - 0.20).abs() < 1e-9);
    assert!((policy.pop_hazard_for(false) - 0.80).abs() < 1e-9);
    assert!((policy.pop_hazard() - 0.80).abs() < 1e-9);

    // Conversely, a fused round moves only the fused prior.
    let fused_reports: [DpEpRankStepReport; 4] = std::array::from_fn(|rank| {
        let mut r = DpEpRankStepReport::default();
        r.last_spec_obs = Some(DpEpSpecStepObs {
            world_step: 2,
            split: false,
            batch: 6,
            packed: 48,
            executed_packed: None,
            submitted_lanes: usize::from(rank == 0) * 6,
            emitted_tokens: usize::from(rank == 0) * 6,
            offered_trials: if rank == 0 { 10 } else { 0 },
            accepted_drafts: 0,
            wall_us: 20_000,
            steady: true,
        });
        r
    });
    policy.ingest_observations(&fused_reports);
    assert!((policy.pop_hazard_for(false) - 0.40).abs() < 1e-9);
    assert!((policy.pop_hazard_for(true) - 0.20).abs() < 1e-9);
}

#[test]
fn midpoint_narrowed_split_obs_censors_pop_and_attributes_hazard_to_executed_rung() {
    let mut policy = DpEpSpecPolicy {
        pending: [
            None,
            Some(PendingPrediction {
                world_step: 1,
                split: true,
                batch: 1,
                packed: 8,
                load_bucket: 1,
                selective: false,
                predicted_fleet_emit: 5.0,
            }),
        ],
        ..Default::default()
    };

    // Outer ceiling is B1/P8, but midpoint narrowed execution to B1/P2
    // (1 accepted out of 4 censored trials).
    let make_obs = |exec_p: Option<usize>| DpEpSpecStepObs {
        world_step: 1,
        split: true,
        batch: 1,
        packed: 8,
        executed_packed: exec_p,
        submitted_lanes: 1,
        emitted_tokens: 2,
        offered_trials: 4,
        accepted_drafts: 1,
        wall_us: 11_000,
        steady: true,
    };
    let narrowed_reports: [DpEpRankStepReport; 4] = std::array::from_fn(|rank| {
        let mut r = DpEpRankStepReport::default();
        r.last_spec_obs = Some(DpEpSpecStepObs {
            submitted_lanes: usize::from(rank == 0),
            emitted_tokens: if rank == 0 { 2 } else { 0 },
            offered_trials: if rank == 0 { 4 } else { 0 },
            accepted_drafts: if rank == 0 { 1 } else { 0 },
            ..make_obs(Some(2))
        });
        r
    });
    policy.ingest_observations(&narrowed_reports);

    // Outer ceiling (B1/P8) receives wall/attempts/calibration, NOT P2's
    // censored trial hazard. Split population prior stays untouched at 0.80.
    assert_eq!(policy.split_steady_samples(1, 8, 1), 1);
    assert_eq!(policy.split_median_wall_us(1, 8, 1), Some(11_000));
    assert_eq!(policy.split_observed_hazard(1, 8, 1), None);
    assert!((policy.pop_hazard_for(true) - 0.80).abs() < 1e-9);
    assert!(!policy.has_pending());
    // Calibration moved below 1.0 because emitted (2) < predicted (5).
    let ceiling_cal = policy.rungs.get(&(true, 1, 8, 1)).unwrap().cal_ratio();
    assert!(
        ceiling_cal < 1.0,
        "expected ceiling cal < 1.0, got {ceiling_cal}"
    );
    // Actual executed rung (B1/P2) carries the observed trial hazard (1/4)
    // without forging wall samples or marking it explored.
    assert_eq!(policy.split_observed_hazard(1, 2, 1), Some(0.25));
    assert_eq!(policy.split_steady_samples(1, 2, 1), 0);
    assert_eq!(policy.split_median_wall_us(1, 2, 1), None);

    // Cross-rank disagreement on `executed_packed` is rejected cleanly.
    let mut mismatched = narrowed_reports;
    for r in &mut mismatched {
        r.last_spec_obs.as_mut().unwrap().world_step = 2;
    }
    mismatched[3]
        .last_spec_obs
        .as_mut()
        .unwrap()
        .executed_packed = None;
    policy.ingest_observations(&mismatched);
    assert_eq!(policy.split_steady_samples(1, 8, 1), 1);
}

#[test]
fn elect_dp_ep_split_direct_and_mixed_unmasked_peer_history_isolation() {
    let ladder = make_split_ladder(&[(16, 47, true), (16, 78, true), (16, 128, true)]);
    let fused_cands = make_cands(16, &[47, 78, 128]);
    let policy = Arc::new(Mutex::new(DpEpSpecPolicy::default()));
    {
        let mut p = policy.lock().unwrap();
        // Seed identical wall times on both split and fused B16 rungs:
        // P47=24ms, P78=30ms, P128=38ms. At low hazard (4/20), P47 wins
        // decisively; at high hazard (28/30), P128 beats P78 and P47 (and
        // even a 1-rank leak of Rank 1's high fused hazard into the split
        // election would flip the fleet winner from P47 to P128).
        for split in [false, true] {
            for &(packed, wall_us) in &[(47usize, 24_000u64), (78, 30_000), (128, 38_000)] {
                let rung = p.rungs.entry((split, 16, packed, 2)).or_default();
                for _ in 0..MIN_STEADY_SAMPLES {
                    rung.push_wall(wall_us);
                }
            }
        }
    }

    // Rank 0 is masked (split-only hazards, low survival 4/20).
    // Rank 1 is an UNMASKED non-idle peer carrying BOTH high fused history
    // (28/30 = 0.93) and low split history (4/20 = 0.20) in the same
    // single-pass `DpEpLaneHazards`. Ranks 2..4 are idle.
    let mut r0_hazards = DpEpLaneHazards::default();
    let mut r1_hazards = DpEpLaneHazards::default();
    for _ in 0..16 {
        r0_hazards.push(DpEpLaneHazard::split(8, 4.0, 20.0));
        r1_hazards.push(DpEpLaneHazard {
            ceiling: 8,
            succ: 28.0,
            trials: 30.0,
            split_ceiling: 8,
            split_succ: 4.0,
            split_trials: 20.0,
        });
    }
    let mut split_reports: [DpEpRankStepReport; 4] = Default::default();
    split_reports[0].spec_lanes = 16;
    split_reports[0].spec_adaptive = true;
    split_reports[0].spec_lane_hazards = r0_hazards;
    split_reports[0].spec_policy = Some(Arc::clone(&policy));
    split_reports[1] = make_report(16, 16, &fused_cands, r1_hazards.clone(), None, None, true);

    // Direct `elect_dp_ep_split` call: must read Rank 1's split history
    // (0.20), NOT its fused history (0.93), electing tight P47.
    let split_winner = elect_dp_ep_split(&ladder, &ladder[2], 128, &split_reports, 16, 10);
    assert_eq!(
        split_winner.graph.packed, 47,
        "unmasked peer fused history leaked into split election: got {}",
        split_winner.name
    );

    // Conversely, on an all-unmasked fused step carrying the same dual
    // hazards (high fused 28/30, low split 4/20), `elect_dp_ep_spec` reads
    // fused history and stays on wide P128 (or P78 > P47).
    let mut fused_reports: [DpEpRankStepReport; 4] = Default::default();
    fused_reports[0] = make_report(
        16,
        16,
        &fused_cands,
        r1_hazards.clone(),
        Some(Arc::clone(&policy)),
        None,
        true,
    );
    fused_reports[1] = make_report(16, 16, &fused_cands, r1_hazards, None, None, true);
    let fused_winner = elect_dp_ep_spec(&fused_reports, 16, false, 11).expect("fused winner");
    assert_eq!(
        fused_winner.packed, 128,
        "split history leaked into fused election: got {}",
        fused_winner.graph
    );
}

#[test]
fn rung_stats_wall_median_tracks_partial_and_wrapped_rings() {
    let mut stats = RungStats::default();
    assert_eq!(stats.median_wall_us(), None);
    let samples = [42, 14, 7, 35, 21, 14, 21, 70, 1, 63, 63, 7];
    for (i, &wall) in samples.iter().enumerate() {
        stats.push_wall(wall);
        let end = i + 1;
        let mut window = samples[end.saturating_sub(WALL_RING_CAPACITY)..end].to_vec();
        window.sort_unstable();
        assert_eq!(stats.median_wall_us(), Some(window[window.len() / 2]));
    }
}

#[test]
fn split_and_fused_pending_predictions_stay_disjoint() {
    let mut policy = DpEpSpecPolicy::default();
    policy.pending[0] = Some(PendingPrediction {
        world_step: 99,
        split: false,
        batch: 16,
        packed: 128,
        load_bucket: 4,
        selective: false,
        predicted_fleet_emit: 64.0,
    });
    policy.pending[1] = Some(PendingPrediction {
        world_step: 100,
        split: true,
        batch: 6,
        packed: 48,
        load_bucket: 3,
        selective: false,
        predicted_fleet_emit: 32.0,
    });
    // A complete split observation at step 100 (> fused pending step 99)
    // must consume only the split slot and leave fused pending intact.
    let split_reports: [DpEpRankStepReport; 4] = std::array::from_fn(|_| {
        let mut r = DpEpRankStepReport::default();
        r.last_spec_obs = Some(DpEpSpecStepObs {
            world_step: 100,
            split: true,
            batch: 6,
            packed: 48,
            executed_packed: None,
            submitted_lanes: 4,
            emitted_tokens: 16,
            offered_trials: 16,
            accepted_drafts: 12,
            wall_us: 20_000,
            steady: true,
        });
        r
    });
    policy.ingest_observations(&split_reports);
    assert!(policy.has_pending_for(false));
    assert!(!policy.has_pending_for(true));
    assert_eq!(policy.pending[0].map(|p| p.world_step), Some(99));

    // Even an incomplete/inconsistent split observation at step 101 must
    // preserve fused pending at step 99.
    let mut bad_split: [DpEpRankStepReport; 4] = Default::default();
    bad_split[0].last_spec_obs = Some(DpEpSpecStepObs {
        world_step: 101,
        split: true,
        batch: 0,
        packed: 0,
        executed_packed: None,
        submitted_lanes: 0,
        emitted_tokens: 0,
        offered_trials: 0,
        accepted_drafts: 0,
        wall_us: 0,
        steady: true,
    });
    policy.ingest_observations(&bad_split);
    assert!(policy.has_pending_for(false));
    assert_eq!(policy.pending[0].map(|p| p.world_step), Some(99));
}

#[test]
fn split_zero_emitted_steady_round_calibrates_and_charges_realized_rate() {
    let mut policy = DpEpSpecPolicy::default();
    let make_obs = |step, split, emitted, wall_us| -> [DpEpRankStepReport; 4] {
        std::array::from_fn(|_| {
            let mut r = DpEpRankStepReport::default();
            r.last_spec_obs = Some(DpEpSpecStepObs {
                world_step: step,
                split,
                batch: 8,
                packed: 64,
                executed_packed: None,
                submitted_lanes: 4,
                emitted_tokens: emitted,
                offered_trials: 16,
                accepted_drafts: 0,
                wall_us,
                steady: true,
            });
            r
        })
    };
    // Seed one positive-emit split round, then a steady zero-emit split round.
    policy.pending[1] = Some(PendingPrediction {
        world_step: 1,
        split: true,
        batch: 8,
        packed: 64,
        load_bucket: 2,
        selective: false,
        predicted_fleet_emit: 32.0,
    });
    policy.ingest_observations(&make_obs(1, true, 8, 20_000));
    let rate_after_pos = policy
        .split_realized_rate_per_lane_us(8, 64, 2)
        .expect("steady rate recorded");
    let cal_after_pos = policy.split_cal_ratio(8, 64, 2);

    policy.pending[1] = Some(PendingPrediction {
        world_step: 2,
        split: true,
        batch: 8,
        packed: 64,
        load_bucket: 2,
        selective: false,
        predicted_fleet_emit: 32.0,
    });
    policy.ingest_observations(&make_obs(2, true, 0, 20_000));
    let rate_after_zero = policy
        .split_realized_rate_per_lane_us(8, 64, 2)
        .expect("steady rate retained");
    let cal_after_zero = policy.split_cal_ratio(8, 64, 2);
    assert!(rate_after_zero < rate_after_pos);
    assert!(cal_after_zero < cal_after_pos);

    // Fused keeps its existing `fleet_emitted > 0` calibration guard.
    policy.pending[0] = Some(PendingPrediction {
        world_step: 3,
        split: false,
        batch: 8,
        packed: 64,
        load_bucket: 2,
        selective: false,
        predicted_fleet_emit: 32.0,
    });
    policy.ingest_observations(&make_obs(3, false, 0, 20_000));
    let fused_stats = policy.rungs.get(&(false, 8, 64, 2)).unwrap();
    assert_eq!(fused_stats.cal_pred, 0.0);
    assert_eq!(fused_stats.cal_actual, 0.0);
}

#[test]
fn split_midpoint_aware_asymmetric_b6_b8_matrix_escapes_collapsed_and_keeps_healthy() {
    let make_verifiers = |rungs: &[(usize, usize)]| -> Vec<crate::mtp_serve::NamedSpecGraph> {
        rungs
            .iter()
            .map(|&(batch, packed)| crate::mtp_serve::NamedSpecGraph {
                name: format!("packed-verify{batch}x8-drafts7-tokens{packed}"),
                graph: ember_core::mtp::SpecGraph {
                    batch,
                    width: 8,
                    drafts: 7,
                    packed,
                },
                device_prefix: true,
                draft_bindings: false,
                state_rows_per_request: 8,
                draft_cursor_lag: None,
            })
            .collect()
    };
    let cases = [
        (
            [6, 4, 4, 2],
            6,
            48,
            [(6, 18), (6, 48), (8, 24), (8, 64), (12, 58), (12, 96)],
        ),
        (
            [8, 4, 2, 2],
            8,
            64,
            [(8, 24), (8, 64), (12, 58), (12, 96), (16, 78), (16, 128)],
        ),
    ];
    for (rank_lanes, native_batch, native_packed, rungs) in cases {
        let verifiers = make_verifiers(&rungs);
        let incumbent = verifiers
            .iter()
            .find(|g| g.graph.batch == native_batch && g.graph.packed == native_packed)
            .unwrap();
        for (healthy_native, record_trials) in
            [(false, true), (true, true), (false, false), (true, false)]
        {
            let policy = Arc::new(Mutex::new(DpEpSpecPolicy::default()));
            let mut last_obs: [Option<DpEpSpecStepObs>; 4] = Default::default();
            let mut choices = Vec::new();
            for step in 1..=24u64 {
                let reports: Vec<DpEpRankStepReport> = rank_lanes
                    .iter()
                    .enumerate()
                    .map(|(rank, &lanes)| {
                        let mut hazards = DpEpLaneHazards::default();
                        for _ in 0..lanes {
                            if record_trials {
                                hazards.push(DpEpLaneHazard::split(8, 16.0, 20.0));
                            } else {
                                hazards.push(DpEpLaneHazard::split(8, 0.0, 0.0));
                            }
                        }
                        let mut r = DpEpRankStepReport::default();
                        r.world_step = step;
                        r.spec_lanes = lanes;
                        r.split_tokens = lanes * 8;
                        r.max_split_tokens = usize::MAX;
                        r.spec_adaptive = true;
                        r.spec_split_midpoint = true;
                        r.spec_lane_hazards = hazards;
                        r.last_spec_obs = last_obs[rank].take();
                        r.spec_policy = (rank == 0).then(|| Arc::clone(&policy));
                        r
                    })
                    .collect();
                policy.lock().unwrap().ingest_observations(&reports);
                let elected = elect_dp_ep_split(
                    &verifiers,
                    incumbent,
                    usize::MAX,
                    &reports,
                    native_batch,
                    step,
                );
                let batch = elected.graph.batch;
                let packed = elected.graph.packed;
                choices.push((batch, packed));

                let healthy_rung = batch >= 12 || (healthy_native && batch == native_batch);
                // Midpoint narrows the actually executed verifier below the
                // elected outer ceiling.
                let actual_packed = match (batch, packed) {
                    (6, 48) => 18,
                    (8, 64) => 24,
                    (12, 96) => 58,
                    (16, 128) => 78,
                    _ => packed,
                };
                assert!(actual_packed < packed);
                let wall_us = match batch {
                    6 => 23_140,
                    8 => 22_930,
                    12 => 26_580,
                    16 => 36_000,
                    _ => unreachable!("unexpected split batch {batch}"),
                };
                for (rank, &lanes) in rank_lanes.iter().enumerate() {
                    let desired_accepted = if healthy_rung { 3 * lanes } else { lanes };
                    let emitted = (lanes + desired_accepted).min(actual_packed);
                    let accepted = emitted - lanes;
                    last_obs[rank] = Some(DpEpSpecStepObs {
                        world_step: step,
                        split: true,
                        batch,
                        packed,
                        executed_packed: Some(actual_packed),
                        submitted_lanes: lanes,
                        emitted_tokens: emitted,
                        offered_trials: if record_trials { emitted as u32 } else { 0 },
                        accepted_drafts: if record_trials { accepted as u32 } else { 0 },
                        wall_us,
                        steady: true,
                    });
                }
            }
            let settled = &choices[12..];
            let expected = if healthy_native {
                (native_batch, native_packed)
            } else {
                (12, 96)
            };
            assert!(
                settled.iter().all(|&choice| choice == expected),
                "split B{native_batch} healthy={healthy_native} trials={record_trials} lanes={rank_lanes:?}: {choices:?}"
            );
        }
    }
}

#[test]
fn split_midpoint_aware_skips_same_batch_p_narrowing_at_c64_and_preserves_non_midpoint_mode() {
    let ladder: Vec<crate::mtp_serve::NamedSpecGraph> = [(16, 47), (16, 78), (16, 128)]
        .map(|(batch, packed)| crate::mtp_serve::NamedSpecGraph {
            name: format!("packed-verify{batch}x8-drafts7-tokens{packed}"),
            graph: ember_core::mtp::SpecGraph {
                batch,
                width: 8,
                drafts: 7,
                packed,
            },
            device_prefix: true,
            draft_bindings: false,
            state_rows_per_request: 8,
            draft_cursor_lag: None,
        })
        .into();
    let policy = Arc::new(Mutex::new(DpEpSpecPolicy::default()));
    let mut hazards = DpEpLaneHazards::default();
    for _ in 0..16 {
        hazards.push(DpEpLaneHazard::split(8, 4.0, 20.0));
    }
    let make_reports = |spec_split_midpoint: bool, step: u64| -> [DpEpRankStepReport; 4] {
        std::array::from_fn(|rank| {
            let mut r = DpEpRankStepReport::default();
            r.world_step = step;
            r.spec_lanes = 16;
            r.split_tokens = 128;
            r.max_split_tokens = 128;
            r.spec_adaptive = true;
            r.spec_split_midpoint = spec_split_midpoint;
            r.spec_lane_hazards = hazards.clone();
            r.spec_policy = (rank == 0).then(|| Arc::clone(&policy));
            r
        })
    };
    // With midpoint active, C64 B16 never narrows below P128 and never
    // mutates outer policy state (midpoint handles live per-step P_t).
    let mid_reports = make_reports(true, 1);
    let win_mid = elect_dp_ep_split(&ladder, &ladder[2], 128, &mid_reports, 16, 1);
    assert_eq!(win_mid.graph.packed, 128);
    assert_eq!(policy.lock().unwrap().rung_count(), 0);
    assert!(!policy.lock().unwrap().has_pending());

    // Without midpoint, outer policy explores and narrows same-batch P as before.
    let non_mid_reports = make_reports(false, 2);
    let _ = elect_dp_ep_split(&ladder, &ladder[2], 128, &non_mid_reports, 16, 2);
    assert!(policy.lock().unwrap().has_pending_for(true));
    assert!(policy.lock().unwrap().rung_count() > 0);
}

#[test]
fn c32_b8_batch_up_excludes_b16_and_elects_faster_b12_without_bucket_pollution() {
    // Reproduces C32 Wide throughput sweep:
    // - `win_batch = 8` (7..8 lanes/rank, ~30 fleet lanes) with split midpoint.
    // - B12 (`[35, 58, 96]`) averages ~2,354 tok/s (`77.1 tok/s/lane`).
    // - B8 (`[24, 64]`) averages ~2,181 tok/s (`73.1 tok/s/lane`).
    // - B16 (`[17, 28, 47, 78, 128]`) averages ~2,238 tok/s at C32, but its
    //   `spec_load_bucket(fleet, 16, 4) == 2` spans `17..=32` fleet lanes so
    //   lower-occupancy rounds inflate its per-lane rate above B12.
    //   Batch-up from `win_batch >= 8` must keep only the nearest wider batch
    //   (`B12`), excluding 2x-padded `B16` while cutting exploration from 12
    //   to 8 rounds.
    let verifiers: Vec<crate::mtp_serve::NamedSpecGraph> = [
        (8, 24),
        (8, 64),
        (12, 35),
        (12, 58),
        (12, 96),
        (16, 17),
        (16, 28),
        (16, 47),
        (16, 78),
        (16, 128),
    ]
    .map(|(batch, packed)| crate::mtp_serve::NamedSpecGraph {
        name: format!("packed-verify{batch}x8-drafts7-tokens{packed}"),
        graph: ember_core::mtp::SpecGraph {
            batch,
            width: 8,
            drafts: 7,
            packed,
        },
        device_prefix: true,
        draft_bindings: false,
        state_rows_per_request: 8,
        draft_cursor_lag: None,
    })
    .into();
    let incumbent = verifiers
        .iter()
        .find(|g| g.graph.batch == 8 && g.graph.packed == 64)
        .unwrap();
    let policy = Arc::new(Mutex::new(DpEpSpecPolicy::default()));
    // Pre-seed B16 bucket 2 (`17..=32` fleet lanes) with a warm low-occupancy
    // (20-lane, un-truncated P47) rate exceeding B12's C32 rate: before this
    // fix, B16 steals C32 away from faster B12 as soon as B8/B12 finish
    // exploring.
    {
        let mut p = policy.lock().unwrap();
        let b16 = p.rungs.entry((true, 16, 128, 2)).or_default();
        for _ in 0..MIN_STEADY_SAMPLES {
            b16.push_wall(42_000);
            b16.observe_steady_rate(90, 20, 42_000); // ~107.1 tok/s/lane
        }
    }
    let mut last_obs: [Option<DpEpSpecStepObs>; 4] = Default::default();
    let mut elected_batches = Vec::new();

    for step in 1..=64u64 {
        let rank_lanes = [8, 8, 7, 7];
        let reports: Vec<DpEpRankStepReport> = rank_lanes
            .iter()
            .enumerate()
            .map(|(rank, &lanes)| {
                let mut hazards = DpEpLaneHazards::default();
                for _ in 0..lanes {
                    hazards.push(DpEpLaneHazard::split(8, 16.0, 20.0));
                }
                let mut r = DpEpRankStepReport::default();
                r.world_step = step;
                r.spec_lanes = lanes;
                r.split_tokens = lanes * 8;
                r.max_split_tokens = usize::MAX;
                r.spec_adaptive = true;
                r.spec_split_midpoint = true;
                r.spec_lane_hazards = hazards;
                r.last_spec_obs = last_obs[rank].take();
                r.spec_policy = (rank == 0).then(|| Arc::clone(&policy));
                r
            })
            .collect();
        policy.lock().unwrap().ingest_observations(&reports);
        let elected = elect_dp_ep_split(&verifiers, incumbent, usize::MAX, &reports, 8, step);
        let batch = elected.graph.batch;
        let packed = elected.graph.packed;
        elected_batches.push(batch);

        let (wall_us, actual_packed, fleet_target) = match batch {
            8 => (54_090u64, 64usize, 118usize), // ~72.7 tok/s/L (B8)
            12 => (52_990u64, 58usize, 125usize), // ~78.6 tok/s/L (B12)
            16 => (54_130u64, 47usize, 121usize), // ~74.5 tok/s/L (B16)
            _ => unreachable!("unexpected batch {batch}"),
        };
        let fleet_lanes: usize = rank_lanes.iter().sum();
        let mut rem_emit = fleet_target;
        for (rank, &lanes) in rank_lanes.iter().enumerate() {
            let share = if rank == 3 {
                rem_emit
            } else {
                let s = (fleet_target * lanes) / fleet_lanes;
                rem_emit = rem_emit.saturating_sub(s);
                s
            };
            let accepted = share.saturating_sub(lanes);
            last_obs[rank] = Some(DpEpSpecStepObs {
                world_step: step,
                split: true,
                batch,
                packed,
                executed_packed: (actual_packed < packed).then_some(actual_packed),
                submitted_lanes: lanes,
                emitted_tokens: share,
                offered_trials: share as u32,
                accepted_drafts: accepted as u32,
                wall_us,
                steady: true,
            });
        }
    }

    assert!(
        !elected_batches.contains(&16),
        "B8 batch-up must never elect 2x-padded B16: {elected_batches:?}"
    );
    // Exploration takes 8 steps (4 on B8 + 4 on B12); B12 holds steady afterward
    // with only the scheduled periodic refresh probe on B8.
    let post_explore = &elected_batches[8..];
    let b12_steady = post_explore.iter().filter(|&&b| b == 12).count();
    assert!(
        b12_steady >= 54,
        "expected B12 to hold >= 54/56 post-exploration C32 steps, got {b12_steady}: {post_explore:?}"
    );
}

#[test]
fn median5_matches_sort_across_all_permutations_and_ties() {
    for a in 0..5u64 {
        for b in 0..5u64 {
            for c in 0..5u64 {
                for d in 0..5u64 {
                    for e in 0..5u64 {
                        let mut s = [a, b, c, d, e];
                        s.sort_unstable();
                        assert_eq!(
                            median5(a, b, c, d, e),
                            s[2],
                            "mismatch for [{a},{b},{c},{d},{e}]"
                        );
                    }
                }
            }
        }
    }
    // Verify rolling RungStats::push_wall matches sort across warmup and steady wrap-around.
    let mut stats = RungStats::default();
    let samples = [
        50_000u64, 12_000, 90_000, 30_000, 30_000, 10_000, 80_000, 40_000, 40_000, 100_000, 15_000,
        25_000,
    ];
    for (i, &w) in samples.iter().enumerate() {
        stats.push_wall(w);
        let start = (i + 1).saturating_sub(WALL_RING_CAPACITY);
        let mut win: Vec<u64> = samples[start..=i].to_vec();
        win.sort_unstable();
        assert_eq!(stats.median_wall_us(), Some(win[win.len() / 2]));
    }
}

#[test]
fn small_key_map_matches_btree_on_tag_collisions_and_updates() {
    let mut small = SmallKeyMap::<RungKey, u64>::default();
    let mut ref_map = BTreeMap::<RungKey, u64>::new();
    // Deliberately alias the low 16 bits of `batch` and low 8 bits of `load_bucket`.
    let keys = [
        (false, 1, 8, 1),
        (false, 1 + (1 << 16), 8, 1),
        (false, 1, 8, 1 + (1 << 8)),
        (true, 1, 8, 1),
        (false, 16, 128, 4),
        (true, 64, 256, 4),
    ];
    for (idx, &k) in keys.iter().enumerate() {
        *small.entry(k).or_insert(0) += (idx as u64) + 1;
        *ref_map.entry(k).or_insert(0) += (idx as u64) + 1;
    }
    assert_eq!(small.len(), ref_map.len());
    for &k in &keys {
        assert_eq!(small.get(&k), ref_map.get(&k));
        let i = small.index_of(&k).expect("key present");
        assert_eq!(small.value_at(i), ref_map.get(&k).unwrap());
    }
    assert_eq!(small.get(&(false, 99, 99, 1)), None);
}

#[test]
fn fast_prediction_matches_reference_across_heterogeneous_uniform_and_edge_cases() {
    fn predict_ref(
        hazards: &DpEpLaneHazards,
        packed: usize,
        pop_h: f64,
        graph_width: usize,
        observed_hazard: Option<f64>,
        split: bool,
    ) -> EmitPrediction {
        let lanes = hazards.len_for(split);
        if lanes == 0 || packed <= lanes || graph_width <= 1 {
            return EmitPrediction {
                expected: lanes as f64,
                capacity: lanes,
            };
        }
        let extra = packed.saturating_sub(lanes);
        let mut total_possible = 0usize;
        for lane in hazards.iter() {
            let ceiling = lane.ceiling_for(split);
            if ceiling == 0 {
                continue;
            }
            total_possible += ceiling.min(graph_width).min(packed).saturating_sub(1);
        }
        if total_possible == 0 {
            return EmitPrediction {
                expected: lanes as f64,
                capacity: lanes,
            };
        }
        let lane_h = |lane: &DpEpLaneHazard| {
            observed_hazard.unwrap_or_else(|| {
                let (s, t) = lane.stats_for(split);
                ((f64::from(s) + LANE_PRIOR_WEIGHT * pop_h) / (f64::from(t) + LANE_PRIOR_WEIGHT))
                    .clamp(HAZARD_MIN, HAZARD_MAX)
            })
        };
        if extra >= total_possible {
            let mut expected = lanes as f64;
            for lane in hazards.iter() {
                let ceiling = lane.ceiling_for(split);
                if ceiling == 0 {
                    continue;
                }
                let drafts = ceiling.min(graph_width).min(packed).saturating_sub(1);
                let h = lane_h(lane);
                let mut pow = h;
                for _ in 0..drafts {
                    expected += pow;
                    pow *= h;
                }
            }
            return EmitPrediction {
                expected,
                capacity: lanes + total_possible,
            };
        }
        let mut slots = Vec::with_capacity(total_possible);
        for lane in hazards.iter() {
            let ceiling = lane.ceiling_for(split);
            if ceiling == 0 {
                continue;
            }
            let drafts = ceiling.min(graph_width).min(packed).saturating_sub(1);
            let h = lane_h(lane);
            let mut pow = h;
            for _ in 0..drafts {
                slots.push(pow);
                pow *= h;
            }
        }
        slots.select_nth_unstable_by(extra - 1, |a, b| b.total_cmp(a));
        EmitPrediction {
            expected: lanes as f64 + slots[..extra].iter().sum::<f64>(),
            capacity: packed,
        }
    }

    let mut rng = 0x9e37_79b9_7f4a_7c15u64;
    let mut next_u64 = || {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        rng.wrapping_mul(0x2545_f491_4f6c_dd1d)
    };

    let mut scratch = HeteroScratch::default();
    for &split in &[false, true] {
        for &lanes in &[0usize, 1, 2, 6, 16, 32, 64, 72] {
            for &uniform in &[false, true] {
                let mut h = DpEpLaneHazards::default();
                for i in 0..lanes {
                    let r = next_u64();
                    let ceil = if uniform && i % 5 != 0 {
                        8u8
                    } else {
                        (r % 10) as u8
                    };
                    let (succ, trials) = if uniform {
                        (11.0f32, 15.0f32)
                    } else {
                        let t = 1.0 + ((r >> 8) % 40) as f32;
                        let s = ((r >> 16) % (t as u64 + 1)) as f32;
                        (s, t)
                    };
                    h.push(if split {
                        DpEpLaneHazard::split(ceil, succ, trials)
                    } else {
                        DpEpLaneHazard::fused(ceil, succ, trials)
                    });
                }
                for &width in &[1usize, 4, 8, 12] {
                    let summary = h.summarize_for(width, split);
                    assert_eq!(summary.lanes as usize, h.len_for(split));
                    assert_eq!(summary.demand as usize, h.total_demand_for(width, split));
                    let pop_h = 0.65;
                    let packeds = [
                        1usize,
                        lanes.max(1),
                        lanes + 1,
                        lanes + 7,
                        lanes * 2,
                        lanes * 4,
                        lanes * 8,
                        4,
                        7,
                    ];
                    for &obs_h in &[None, Some(0.42), Some(0.88)] {
                        for &packed in &packeds {
                            let want = predict_ref(&h, packed, pop_h, width, obs_h, split);
                            let got = predict_rank_emit_with_scratch(
                                &h,
                                Some(&summary),
                                width,
                                packed,
                                pop_h,
                                width,
                                obs_h,
                                split,
                                &mut scratch,
                            );
                            assert_eq!(got.capacity, want.capacity);
                            assert!(
                                (got.expected - want.expected).abs() <= 1e-10,
                                "single mismatch split={split} lanes={lanes} width={width} packed={packed} obs={obs_h:?}: got={} want={}",
                                got.expected,
                                want.expected
                            );
                        }
                    }

                    // Multi-budget heterogeneous accumulation parity.
                    let multi_packeds = [
                        (lanes * 8).max(width),
                        (lanes * 4).max(width),
                        (lanes * 2).max(width),
                        (lanes + 1).max(width),
                        lanes.max(width),
                    ];
                    let cand_refs: Vec<SpecCandidateRef<'_>> = multi_packeds
                        .iter()
                        .map(|&p| SpecCandidateRef {
                            graph: "g",
                            batch: lanes.max(1),
                            width,
                            packed: p,
                            allow_tighter: true,
                            source_idx: u16::MAX,
                        })
                        .collect();
                    let mut out = [EmitPrediction::default(); MAX_ELECTION_CANDIDATES];
                    let idxs: Vec<usize> = (0..cand_refs.len()).collect();
                    accumulate_rank_hetero_multi(
                        &h,
                        &summary,
                        width,
                        pop_h,
                        split,
                        &cand_refs,
                        &idxs,
                        &mut out,
                        &mut scratch,
                    );
                    for (ci, &p) in multi_packeds.iter().enumerate() {
                        let want = predict_ref(&h, p, pop_h, width, None, split);
                        assert_eq!(out[ci].capacity, want.capacity);
                        assert!(
                            (out[ci].expected - want.expected).abs() <= 1e-10,
                            "multi mismatch split={split} lanes={lanes} width={width} p={p}: got={} want={}",
                            out[ci].expected,
                            want.expected
                        );
                    }
                }
            }
        }
    }
}

#[test]
#[ignore = "CPU microbenchmark; run in release mode"]
fn dp_ep_spec_policy_heterogeneous_cpu_cost() {
    let make_hetero_hazards = |lanes: usize, seed: usize| -> DpEpLaneHazards {
        let mut h = DpEpLaneHazards::default();
        for i in 0..lanes {
            let trials = 8.0 + ((i * 7 + seed * 13) % 24) as f32;
            let succ =
                (trials * (0.25 + 0.65 * (((i * 11 + seed * 5) % 19) as f32 / 18.0))).min(trials);
            h.push(DpEpLaneHazard::fused(8, succ, trials));
        }
        h
    };

    // 1. C64 heterogeneous (64 distinct lane hazards, 3 cands P=128/78/47).
    let policy = Arc::new(Mutex::new(DpEpSpecPolicy::default()));
    let cands = make_cands(16, &[17, 28, 47, 78, 128]);
    let obs = Some(DpEpSpecStepObs {
        world_step: 1,
        split: false,
        batch: 16,
        packed: 78,
        executed_packed: None,
        submitted_lanes: 16,
        emitted_tokens: 56,
        offered_trials: 52,
        accepted_drafts: 40,
        wall_us: 59_100,
        steady: true,
    });
    let reports: Vec<DpEpRankStepReport> = (0..4)
        .map(|rank| {
            make_report(
                16,
                16,
                &cands,
                make_hetero_hazards(16, rank + 1),
                (rank == 0).then(|| Arc::clone(&policy)),
                obs.clone(),
                true,
            )
        })
        .collect();
    for step in 1..=20u64 {
        let mut r = reports.clone();
        for item in &mut r {
            if let Some(o) = item.last_spec_obs.as_mut() {
                o.world_step = step;
                o.packed = if step <= 5 {
                    128
                } else if step <= 10 {
                    78
                } else {
                    47
                };
            }
        }
        policy.lock().unwrap().ingest_observations(&r);
        let _ = elect_dp_ep_spec(&r, 16, false, step);
    }
    let iters = 50_000u64;
    let t0 = std::time::Instant::now();
    let mut sink = 0usize;
    for step in 21..(21 + iters) {
        policy.lock().unwrap().ingest_observations(&reports);
        if let Some(e) = elect_dp_ep_spec(&reports, 16, false, step) {
            sink = sink.wrapping_add(e.packed);
        }
    }
    let ns64 = t0.elapsed().as_nanos() as f64 / iters as f64;
    assert!(sink > 0);
    eprintln!(
        "dp_ep_spec_policy HETERO C64 (64 distinct lanes, 3 cands) steady elect+ingest: {ns64:.1} ns/step (sink={sink})"
    );

    // 2. C256 heterogeneous (256 distinct lane hazards, P=256 vs P=129).
    let policy256 = Arc::new(Mutex::new(DpEpSpecPolicy::default()));
    let cands256 = make_cands(64, &[65, 129, 256]);
    let obs256 = Some(DpEpSpecStepObs {
        world_step: 1,
        split: false,
        batch: 64,
        packed: 256,
        executed_packed: None,
        submitted_lanes: 64,
        emitted_tokens: 176,
        offered_trials: 152,
        accepted_drafts: 112,
        wall_us: 120_000,
        steady: true,
    });
    let reports256: Vec<DpEpRankStepReport> = (0..4)
        .map(|rank| {
            make_report(
                64,
                64,
                &cands256,
                make_hetero_hazards(64, rank + 1),
                (rank == 0).then(|| Arc::clone(&policy256)),
                obs256.clone(),
                true,
            )
        })
        .collect();
    for step in 1..=12u64 {
        let mut r = reports256.clone();
        for item in &mut r {
            if let Some(o) = item.last_spec_obs.as_mut() {
                o.world_step = step;
                o.packed = if step <= 5 { 256 } else { 129 };
            }
        }
        policy256.lock().unwrap().ingest_observations(&r);
        let _ = elect_dp_ep_spec(&r, 64, false, step);
    }
    let t1 = std::time::Instant::now();
    let mut sink256 = 0usize;
    for step in 13..(13 + iters) {
        policy256.lock().unwrap().ingest_observations(&reports256);
        if let Some(e) = elect_dp_ep_spec(&reports256, 64, false, step) {
            sink256 = sink256.wrapping_add(e.packed);
        }
    }
    let ns256 = t1.elapsed().as_nanos() as f64 / iters as f64;
    assert!(sink256 > 0);
    eprintln!(
        "dp_ep_spec_policy HETERO C256 (256 distinct lanes, P256 vs P129) steady elect+ingest: {ns256:.1} ns/step (sink={sink256})"
    );
}

#[test]
#[ignore = "manual release A/B benchmark (--release -- --ignored --nocapture --test-threads=1)"]
fn bench_dp_ep_report_hazards_build_transfer_and_clone_c0_to_c512() {
    for &(label, lanes_per_rank) in &[
        ("idle_c0", 0usize),
        ("low_c32_8r", 8usize),
        ("wide_c256_64r", 64usize),
        ("wide_c512_128r", 128usize),
        ("wide_c1024_256r", 256usize),
    ] {
        let batch = lanes_per_rank.max(1);
        let cands = make_cands(batch, &[batch * 4, batch * 8]);
        let iters = 10_000usize;
        let t0 = std::time::Instant::now();
        let mut sink = 0usize;
        for step in 0..iters {
            let mut reports: [Option<DpEpRankStepReport>; 4] = [None, None, None, None];
            for (r, slot) in reports.iter_mut().enumerate() {
                let mut h = DpEpLaneHazards::default();
                for lane in 0..lanes_per_rank {
                    h.push(DpEpLaneHazard::fused(
                        8,
                        ((step + r + lane) % 7) as f32,
                        7.0,
                    ));
                }
                let report = make_report(lanes_per_rank, batch, &cands, h, None, None, true);
                *slot = Some(report);
            }
            for slot in &reports {
                let r = slot.as_ref().unwrap();
                let s = r.spec_lane_hazards.summarize_for(8, false);
                sink = sink.wrapping_add(s.demand as usize);
            }
        }
        let ns = t0.elapsed().as_nanos() as f64 / iters as f64;
        eprintln!(
            "dp_ep_hazards_report {label}: {ns:.1} ns/4-rank-step (sizeof_hazards={} B, sizeof_report={} B, sink={sink})",
            std::mem::size_of::<DpEpLaneHazards>(),
            std::mem::size_of::<DpEpRankStepReport>(),
        );
    }
}
