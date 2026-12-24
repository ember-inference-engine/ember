use super::*;

/// The gate, not the replay's synthetic completion values, witnesses both
/// launch identities on active, empty-plan and idle participants.
#[test]
fn dp_ep_elected_verify_runs_the_same_two_launches_on_idle_ranks() {
    use crate::serve::{sim4, tests::mtp_advanced_live};
    use std::sync::{Arc, Mutex};
    const PROPOSAL: &str = "packed-proposal4x8-drafts7";
    const VERIFY: &str = "packed-verify4x8-drafts7-tokens8";
    let (mut pkg, _) = crate::contract_spec::measured_packed_gb202(&[PROPOSAL, VERIFY]);
    pkg.model
        .graphs
        .retain(|g| g.name == PROPOSAL || g.name == VERIFY);
    let crate::mtp_serve::PackageEligibility::Eligible(catalog) =
        crate::mtp_serve::SpeculativeCatalog::classify(&pkg.model)
    else {
        panic!("expected paired split catalog");
    };
    let world = dp_ep_audit_tests::dp4_world();
    std::thread::scope(|scope| {
        for rank in 0..4 {
            let world = Arc::clone(&world);
            let catalog = catalog.clone();
            scope.spawn(move || {
                let mut serving = sim4::sim::sim_serving(&Default::default(), rank, &world);
                dp_ep_audit_tests::install_dsml_and_packed_masks(&mut serving);
                serving.begin_wave(1);
                serving.mtp_policy.max_verification_tokens = 0;
                let mut report = DpEpRankStepReport::default();
                report.generation = 1;
                report.spec_lanes = usize::from(rank < 2);
                report.masked_verifiers = (rank == 0).then(|| catalog.dp_ep_verifier_rows());
                serving.mtp_catalog = Some(catalog);
                let (decision, wave) = world.dp_ep_agree_step(rank, report).unwrap();
                assert_eq!(decision.graph, VERIFY);
                serving.launch_fingerprint = Some(decision.fingerprint);
                let launches = Arc::new(Mutex::new(Vec::new()));
                let hooks = sim4::Hooks {
                    world,
                    rank,
                    ordinal: 0,
                    launches: Arc::clone(&launches),
                    prefill_delay: Duration::ZERO,
                    decode_delay: Arc::new(|_| Duration::ZERO),
                    refuse_next_state: Default::default(),
                    perturbation: None,
                    perturb_calls: Default::default(),
                    perturb_fired: Default::default(),
                };
                sim4::with_hooks(hooks, || {
                    if wave.unwrap().is_idle_participant {
                        serving.launch_dp_ep_zero_live(&decision.graph).unwrap();
                    } else {
                        let mut live = vec![mtp_advanced_live(41, 7, 16, &[]).0];
                        let slot = live[0].slot;
                        let generation = live[0].mtp.as_ref().unwrap().lane.generation;
                        let mut fused_history = DpEpRankSpecLanes::default();
                        fused_history.observe(slot, generation, 7, 1);
                        if rank == 1 {
                            live[0].mtp.as_mut().unwrap().limits.context_tokens = 0;
                        }
                        let (_, emitted, trials, accepted) = serving
                            .dp_ep_run_active_spec_step(
                                &mut live,
                                &decision.graph,
                                0,
                                &mut None,
                                Some(&mut fused_history),
                            )
                            .unwrap();
                        if rank == 0 {
                            assert!(emitted > 1);
                            assert!(live[0].mtp.as_ref().unwrap().acceptance.accepted > 0);
                        }
                        assert_eq!((trials, accepted), (0, 0));
                        assert_eq!(fused_history.get(slot, generation), (1.0, 2.0));
                    }
                });
                assert_eq!(
                    *launches.lock().unwrap(),
                    [(1, 1, PROPOSAL.into()), (1, 2, VERIFY.into())]
                );
            });
        }
    });
}

/// Multi-rank DP-EP midpoint confidence depth selection narrows `packed-verify`
/// in lockstep across active, empty-plan, and idle ranks on the real
/// `LaunchGate`, and falls back cleanly to the widest pre-elected verifier when
/// deterministic mode is set.
#[test]
fn dp_ep_split_midpoint_narrows_verify_in_lockstep_across_active_empty_and_idle_ranks() {
    use crate::mtp_serve::dp_ep_split_depth::DpEpSplitRankOutcome;
    use crate::serve::{sim4, tests::mtp_advanced_live};
    use std::sync::{Arc, Mutex};

    const PROPOSAL: &str = "packed-proposal1x8-drafts7";
    const VERIFY_T2: &str = "packed-verify1x8-drafts7-tokens2";
    const VERIFY_T4: &str = "packed-verify1x8-drafts7-tokens4";
    const VERIFY_T8: &str = "packed-verify1x8-drafts7-tokens8";
    let keep = [PROPOSAL, VERIFY_T2, VERIFY_T4, VERIFY_T8];
    let (mut pkg, _) = crate::contract_spec::measured_packed_gb202(&keep);
    pkg.model.graphs.retain(|g| keep.contains(&g.name.as_str()));
    let crate::mtp_serve::PackageEligibility::Eligible(catalog) =
        crate::mtp_serve::SpeculativeCatalog::classify(&pkg.model)
    else {
        panic!("expected paired C1 split catalog");
    };
    let world = dp_ep_audit_tests::dp4_world();

    // Seed steady calibrated timings (P2=11ms, P4=12.6ms, P8=15.5ms) and rate.
    let mut seed_step = 1u64;
    for &(p, wall) in &[(2usize, 11_000u64), (4, 12_600), (8, 15_500)] {
        for _ in 0..crate::mtp_serve::split_depth::SPLIT_COST_PROBE_SAMPLES {
            for rank in 0..4 {
                world.dp_ep_split.record_outcome(
                    rank,
                    DpEpSplitRankOutcome {
                        world_step: seed_step,
                        batch: 1,
                        packed: p,
                        submitted_lanes: usize::from(rank == 0),
                        emitted_tokens: if rank == 0 { 4 } else { 0 },
                        wall_us: wall,
                        steady: true,
                    },
                );
            }
            seed_step += 1;
        }
    }

    let rounds: [([f32; 7], bool, &str); 4] = [
        ([0.18, 0.12, 0.99, 0.99, 0.99, 0.99, 0.99], false, VERIFY_T2),
        ([0.95, 0.92, 0.88, 0.08, 0.99, 0.99, 0.99], false, VERIFY_T4),
        ([0.97, 0.96, 0.95, 0.94, 0.93, 0.92, 0.91], false, VERIFY_T8),
        ([0.18, 0.12, 0.99, 0.99, 0.99, 0.99, 0.99], true, VERIFY_T8),
    ];

    std::thread::scope(|scope| {
        for rank in 0..4 {
            let world = Arc::clone(&world);
            let catalog = catalog.clone();
            scope.spawn(move || {
                let mut serving = sim4::sim::sim_serving(&Default::default(), rank, &world);
                dp_ep_audit_tests::install_dsml_and_packed_masks(&mut serving);
                serving.begin_wave(1);
                serving.mtp_confidence = true;
                serving.mtp_policy.adaptive = true;
                serving.mtp_policy.max_verification_tokens = 0;
                serving.mtp_catalog = Some(catalog.clone());

                let launches = Arc::new(Mutex::new(Vec::new()));
                let hooks = sim4::Hooks {
                    world: Arc::clone(&world),
                    rank,
                    ordinal: 0,
                    launches: Arc::clone(&launches),
                    prefill_delay: Duration::ZERO,
                    decode_delay: Arc::new(|_| Duration::ZERO),
                    refuse_next_state: Default::default(),
                    perturbation: None,
                    perturb_calls: Default::default(),
                    perturb_fired: Default::default(),
                };
                sim4::with_hooks(hooks, || {
                    for (round_idx, &(conf, deterministic, _expected_verify)) in
                        rounds.iter().enumerate()
                    {
                        serving.deterministic = deterministic;
                        let mut report = DpEpRankStepReport::default();
                        report.generation = 1;
                        report.spec_lanes = usize::from(rank < 2);
                        report.split_tokens = if rank < 2 { 8 } else { 0 };
                        report.masked_verifiers =
                            (rank == 0).then(|| catalog.dp_ep_verifier_rows());
                        let (decision, wave) = world.dp_ep_agree_step(rank, report).unwrap();
                        assert_eq!(decision.graph, VERIFY_T8);
                        serving.launch_fingerprint = Some(decision.fingerprint);
                        if wave.unwrap().is_idle_participant {
                            serving.launch_dp_ep_zero_live(&decision.graph).unwrap();
                        } else {
                            let mut live = vec![mtp_advanced_live(41, 7, 16, &[]).0];
                            if rank == 1 {
                                // Empty-plan owner falls through to `launch_dp_ep_zero_live`.
                                live[0].mtp.as_mut().unwrap().limits.context_tokens = 0;
                            } else {
                                serving.wave_ahead.set_test_confidence_row(&conf);
                            }
                            serving
                                .dp_ep_run_active_spec_step(
                                    &mut live,
                                    &decision.graph,
                                    round_idx as i64,
                                    &mut None,
                                    None,
                                )
                                .unwrap();
                        }
                        if let Some((b, p)) = world.dp_ep_split.take_rank_agreed(rank) {
                            world.dp_ep_split.record_outcome(
                                rank,
                                DpEpSplitRankOutcome {
                                    world_step: decision.world_step,
                                    batch: b,
                                    packed: p,
                                    submitted_lanes: usize::from(rank == 0),
                                    emitted_tokens: if rank == 0 { 3 } else { 0 },
                                    wall_us: match p {
                                        2 => 11_000,
                                        4 => 12_600,
                                        _ => 15_500,
                                    },
                                    steady: true,
                                },
                            );
                        }
                    }
                });
                let expected: Vec<(u64, u64, String)> = rounds
                    .iter()
                    .enumerate()
                    .flat_map(|(i, &(_, _, verify))| {
                        let base = (i * 2) as u64;
                        [
                            (1, base + 1, PROPOSAL.to_string()),
                            (1, base + 2, verify.to_string()),
                        ]
                    })
                    .collect();
                assert_eq!(
                    *launches.lock().unwrap(),
                    expected,
                    "rank {rank} LaunchGate transcript diverged"
                );
            });
        }
    });
}

#[test]
fn dp_ep_split_wave_records_split_obs_and_runs_padded_b12_escape_in_lockstep() {
    use crate::dp_ep_spec_policy::{DpEpLaneHazard, DpEpLaneHazards};
    use crate::serve::{sim4, tests::mtp_advanced_live};
    use std::sync::{Arc, Mutex};

    const P6: &str = "packed-proposal6x8-drafts7";
    const V6: &str = "packed-verify6x8-drafts7-tokens48";
    const P12: &str = "packed-proposal12x8-drafts7";
    const V12: &str = "packed-verify12x8-drafts7-tokens96";
    let (mut pkg, _) = crate::contract_spec::measured_packed_gb202(&[P6, V6, P12, V12]);
    pkg.model
        .graphs
        .retain(|g| matches!(g.name.as_str(), P6 | V6 | P12 | V12));
    let crate::mtp_serve::PackageEligibility::Eligible(catalog) =
        crate::mtp_serve::SpeculativeCatalog::classify(&pkg.model)
    else {
        panic!("expected paired B6+B12 split catalog");
    };
    assert!(catalog.graphs().is_empty());
    let world = dp_ep_audit_tests::dp4_world();
    let rank_lane_counts = [6usize, 6, 6, 0];

    std::thread::scope(|scope| {
        for (rank, &lanes) in rank_lane_counts.iter().enumerate() {
            let world = Arc::clone(&world);
            let catalog = catalog.clone();
            scope.spawn(move || {
                let mut serving = sim4::sim::sim_serving(&Default::default(), rank, &world);
                dp_ep_audit_tests::install_dsml_and_packed_masks(&mut serving);
                serving.begin_wave(1);
                serving.mtp_policy.max_verification_tokens = 0;
                serving.mtp_catalog = Some(catalog.clone());

                let mut last_obs = None;
                let mut b12_elections = 0usize;
                let mut b12_lockstep_verified = false;
                for round in 0..16usize {
                    let mut hazards = DpEpLaneHazards::default();
                    for _ in 0..lanes {
                        hazards.push(DpEpLaneHazard::split(8, 10.0, 20.0));
                    }
                    let mut report = DpEpRankStepReport::default();
                    report.generation = 1;
                    report.spec_lanes = lanes;
                    report.split_tokens = lanes * 8;
                    report.masked_verifiers = (rank == 0).then(|| catalog.dp_ep_verifier_rows());
                    report.spec_adaptive = true;
                    report.spec_lane_hazards = hazards;
                    report.last_spec_obs = last_obs.take();

                    let (decision, wave) = world.dp_ep_agree_step(rank, report).unwrap();
                    let is_b12 = decision.graph == V12;
                    if is_b12 {
                        b12_elections += 1;
                    }
                    // Exercise the real 4-rank LaunchGate lockstep execution on
                    // the first settled padded B12 escape (rank 0 masked owner,
                    // ranks 1..3 unmasked non-idle peers, rank 3 zero-live idle)
                    // and feed the real returned commit statistics into `obs`.
                    let real_stats = if round == 12 {
                        assert_eq!(decision.graph, V12);
                        serving.launch_fingerprint = Some(decision.fingerprint);
                        let launches = Arc::new(Mutex::new(Vec::new()));
                        let hooks = sim4::Hooks {
                            world: Arc::clone(&world),
                            rank,
                            ordinal: 0,
                            launches: Arc::clone(&launches),
                            prefill_delay: Duration::ZERO,
                            decode_delay: Arc::new(|_| Duration::ZERO),
                            refuse_next_state: Default::default(),
                            perturbation: None,
                            perturb_calls: Default::default(),
                            perturb_fired: Default::default(),
                        };
                        let stats = sim4::with_hooks(hooks, || {
                            if wave.unwrap().is_idle_participant {
                                serving.launch_dp_ep_zero_live(&decision.graph).unwrap();
                                (0usize, 0usize, 0u32, 0u32)
                            } else {
                                let mut lives: Vec<_> = (0..lanes)
                                    .map(|slot| {
                                        let mut l = mtp_advanced_live(41, 7, 16, &[]).0;
                                        l.slot = slot as i64;
                                        l
                                    })
                                    .collect();
                                let mut fused_lanes = DpEpRankSpecLanes::default();
                                let mut split_lanes = DpEpRankSpecLanes::default();
                                let gen0 = lives[0].mtp.as_ref().unwrap().lane.generation;
                                fused_lanes.observe(0, gen0, 7, 1);
                                let stats = serving
                                    .dp_ep_run_active_spec_step_tracked(
                                        &mut lives,
                                        &decision.graph,
                                        0,
                                        &mut None,
                                        Some(&mut fused_lanes),
                                        Some(&mut split_lanes),
                                    )
                                    .unwrap();
                                assert_eq!(stats.0, lanes);
                                assert!(stats.1 > lanes);
                                assert!(stats.2 > 0 && stats.3 > 0);
                                assert_eq!(fused_lanes.get(0, gen0), (1.0, 2.0));
                                let (split_succ, split_trials) = split_lanes.get(0, gen0);
                                assert!(split_succ > 0.0 && split_trials > 0.0);
                                if rank == 0 {
                                    crate::serve::tests::assert_dp_ep_round_named(
                                        &mut serving,
                                        6,
                                    );
                                }
                                // Verify single-pass demand on an unmasked peer
                                // keeps fused and split histories disjoint.
                                let split_g = catalog.split_verifiers()[0].graph;
                                let mut dual = DpEpLaneHazards::default();
                                let (fused_d, (split_toks, _, _)) = serving
                                    .dp_ep_spec_demand_and_split(
                                    &lives,
                                    Some((&split_g, None)),
                                    Some(&split_g),
                                    Some((&fused_lanes, &split_lanes, &mut dual)),
                                );
                                assert_eq!(fused_d.unwrap().0, split_toks);
                                let h0 = dual.iter().next().expect("slot 0 hazard");
                                assert_eq!((h0.succ, h0.trials), (1.0, 2.0));
                                assert_eq!((h0.split_succ, h0.split_trials), (split_succ, split_trials));
                                stats
                            }
                        });
                        assert_eq!(
                            *launches.lock().unwrap(),
                            [(1, 1, P12.into()), (1, 2, V12.into())]
                        );
                        b12_lockstep_verified = true;
                        Some(stats)
                    } else {
                        None
                    };
                    let midpoint = world.dp_ep_split.take_rank_agreed(rank);
                    let (sub, emitted, offered, accepted, wall_us) = match real_stats {
                        Some((sub, emitted, offered, accepted)) => {
                            (sub, emitted, offered, accepted, 26_600)
                        }
                        None if lanes == 0 => {
                            (0, 0, 0, 0, if is_b12 { 26_600 } else { 23_100 })
                        }
                        None if is_b12 => (
                            lanes,
                            lanes * 4,
                            (lanes * 4) as u32,
                            (lanes * 3) as u32,
                            26_600,
                        ),
                        None => (lanes, lanes * 2, (lanes * 2) as u32, lanes as u32, 23_100),
                    };
                    let obs = serving
                        .dp_ep_spec_step_obs(
                            &decision,
                            midpoint,
                            sub,
                            emitted,
                            offered,
                            accepted,
                            wall_us,
                            serving.graph_builds,
                        )
                        .expect("split verifier must emit split DpEpSpecStepObs");
                    assert!(obs.split);
                    assert_eq!(obs.batch, if is_b12 { 12 } else { 6 });
                    assert_eq!(obs.packed, if is_b12 { 96 } else { 48 });
                    assert_eq!(obs.executed_packed, None);
                    last_obs = Some(obs);
                }
                assert!(b12_lockstep_verified);
                assert!(
                    b12_elections >= 11,
                    "rank {rank}: expected >= 11 B12 split escapes in 16 steps (4 B6 explore + 12 B12), got {b12_elections}"
                );
            });
        }
    });
}

#[test]
fn dp_ep_split_request_accounted_emitted_excludes_discarded_eos_tail_and_preserves_zero_emit_drafts(
) {
    use crate::serve::{sim4, tests::mtp_advanced_live};
    use std::sync::{Arc, Mutex};

    const PROPOSAL: &str = "packed-proposal1x8-drafts7";
    const VERIFY_T8: &str = "packed-verify1x8-drafts7-tokens8";
    let keep = [PROPOSAL, VERIFY_T8];
    let (mut pkg, _) = crate::contract_spec::measured_packed_gb202(&keep);
    pkg.model.graphs.retain(|g| keep.contains(&g.name.as_str()));
    let crate::mtp_serve::PackageEligibility::Eligible(catalog) =
        crate::mtp_serve::SpeculativeCatalog::classify(&pkg.model)
    else {
        panic!("expected paired C1 split catalog");
    };
    let world = dp_ep_audit_tests::dp4_world();

    // SIM4 produces a 3-ID device burst on rank 0:
    // - round 0: Chat gated EOS at offset 0 -> request-accounted 1 ID (not 3).
    // - round 1: Chat default EOS at offset 2 -> request-accounted 2 IDs (not 3).
    // - round 2: Responses gated EOS at offset 0 -> published text delta is 0 IDs,
    //   while freshly observed split draft trials are still recorded in
    //   `split_lanes` and `fused_lanes` stays untouched.
    let cases = [
        (EosPolicy::new(false, 1), 0usize, false, 1usize),
        (EosPolicy::new(false, 0), 2usize, false, 2usize),
        (EosPolicy::new(false, 1), 0usize, true, 0usize),
    ];
    std::thread::scope(|scope| {
        for rank in 0..4 {
            let world = Arc::clone(&world);
            let catalog = catalog.clone();
            scope.spawn(move || {
                let mut serving = sim4::sim::sim_serving(&Default::default(), rank, &world);
                dp_ep_audit_tests::install_dsml_and_packed_masks(&mut serving);
                serving.begin_wave(1);
                serving.mtp_catalog = Some(catalog.clone());
                let launches = Arc::new(Mutex::new(Vec::new()));
                let hooks = sim4::Hooks {
                    world: Arc::clone(&world),
                    rank,
                    ordinal: 0,
                    launches: Arc::clone(&launches),
                    prefill_delay: Duration::ZERO,
                    decode_delay: Arc::new(|_| Duration::ZERO),
                    refuse_next_state: Default::default(),
                    perturbation: None,
                    perturb_calls: Default::default(),
                    perturb_fired: Default::default(),
                };
                sim4::with_hooks(hooks, || {
                    for (eos, eos_offset, responses_route, expected_emitted) in cases {
                        let mut report = DpEpRankStepReport::default();
                        report.generation = 1;
                        report.spec_lanes = usize::from(rank == 0);
                        report.split_tokens = if rank == 0 { 8 } else { 0 };
                        report.masked_verifiers =
                            (rank == 0).then(|| catalog.dp_ep_verifier_rows());
                        let (decision, wave) = world.dp_ep_agree_step(rank, report).unwrap();
                        assert_eq!(decision.graph, VERIFY_T8);
                        serving.launch_fingerprint = Some(decision.fingerprint);
                        if wave.unwrap().is_idle_participant {
                            serving.launch_dp_ep_zero_live(&decision.graph).unwrap();
                            continue;
                        }
                        let mut live = vec![mtp_advanced_live(41, 7, 16, &[]).0];
                        let slot = live[0].slot;
                        let gen = live[0].mtp.as_ref().unwrap().lane.generation;
                        let mut fused_lanes = DpEpRankSpecLanes::default();
                        let mut split_lanes = DpEpRankSpecLanes::default();
                        fused_lanes.observe(slot, gen, 7, 1);
                        let fused_before = fused_lanes.get(slot, gen);
                        assert_eq!(fused_before, (1.0, 2.0));
                        live[0].eos = eos;
                        if responses_route {
                            live[0].reply = LaneReply::Responses {
                                plan: ResponsesPlan {
                                    id: "resp_test".into(),
                                    created_at: 0,
                                    metadata: serde_json::json!({}),
                                    parallel_tool_calls: true,
                                    tool_choice: ResponsesToolChoice::Auto,
                                    tools: None,
                                },
                                stream: None,
                            };
                        }
                        {
                            let s = live[0].mtp.as_mut().unwrap();
                            s.limits.eos = eos;
                            s.limits.eos_ids =
                                vec![sim4::sim_token(slot, s.lane.generated + eos_offset)];
                        }
                        let (submitted, emitted, trials, _accepted) = serving
                            .dp_ep_run_active_spec_step_tracked(
                                &mut live,
                                &decision.graph,
                                0,
                                &mut None,
                                Some(&mut fused_lanes),
                                Some(&mut split_lanes),
                            )
                            .unwrap();
                        assert_eq!(submitted, 1);
                        assert_eq!(emitted, expected_emitted);
                        assert!(
                            trials > 0,
                            "split draft trials must still be recorded when emitted={expected_emitted}"
                        );
                        assert_eq!(fused_lanes.get(slot, gen), fused_before);
                        assert!(split_lanes.get(slot, gen).1 > 0.0);
                    }
                });
            });
        }
    });
}

#[test]
fn dp_ep_split_midpoint_narrowed_step_obs_tracks_executed_packed_and_isolates_trackers() {
    use crate::dp_ep_spec_policy::DpEpSpecPolicy;
    use crate::mtp_serve::dp_ep_split_depth::DpEpSplitRankOutcome;
    use crate::serve::{sim4, tests::mtp_advanced_live};
    use std::sync::{Arc, Mutex};

    const PROPOSAL: &str = "packed-proposal1x8-drafts7";
    const VERIFY_T2: &str = "packed-verify1x8-drafts7-tokens2";
    const VERIFY_T4: &str = "packed-verify1x8-drafts7-tokens4";
    const VERIFY_T8: &str = "packed-verify1x8-drafts7-tokens8";
    let keep = [PROPOSAL, VERIFY_T2, VERIFY_T4, VERIFY_T8];
    let (mut pkg, _) = crate::contract_spec::measured_packed_gb202(&keep);
    pkg.model.graphs.retain(|g| keep.contains(&g.name.as_str()));
    let crate::mtp_serve::PackageEligibility::Eligible(catalog) =
        crate::mtp_serve::SpeculativeCatalog::classify(&pkg.model)
    else {
        panic!("expected paired C1 split catalog");
    };
    let world = dp_ep_audit_tests::dp4_world();
    let mut seed_step = 1u64;
    for &(p, wall) in &[(2usize, 11_000u64), (4, 12_600), (8, 15_500)] {
        for _ in 0..crate::mtp_serve::split_depth::SPLIT_COST_PROBE_SAMPLES {
            for rank in 0..4 {
                world.dp_ep_split.record_outcome(
                    rank,
                    DpEpSplitRankOutcome {
                        world_step: seed_step,
                        batch: 1,
                        packed: p,
                        submitted_lanes: usize::from(rank == 0),
                        emitted_tokens: if rank == 0 { 4 } else { 0 },
                        wall_us: wall,
                        steady: true,
                    },
                );
            }
            seed_step += 1;
        }
    }

    let collected = Arc::new(Mutex::new(vec![None; 4]));
    std::thread::scope(|scope| {
        for rank in 0..4 {
            let world = Arc::clone(&world);
            let catalog = catalog.clone();
            let collected = Arc::clone(&collected);
            scope.spawn(move || {
                let mut serving = sim4::sim::sim_serving(&Default::default(), rank, &world);
                dp_ep_audit_tests::install_dsml_and_packed_masks(&mut serving);
                serving.begin_wave(1);
                serving.mtp_confidence = true;
                serving.mtp_policy.adaptive = true;
                serving.mtp_policy.max_verification_tokens = 0;
                serving.mtp_catalog = Some(catalog.clone());

                let launches = Arc::new(Mutex::new(Vec::new()));
                let hooks = sim4::Hooks {
                    world: Arc::clone(&world),
                    rank,
                    ordinal: 0,
                    launches: Arc::clone(&launches),
                    prefill_delay: Duration::ZERO,
                    decode_delay: Arc::new(|_| Duration::ZERO),
                    refuse_next_state: Default::default(),
                    perturbation: None,
                    perturb_calls: Default::default(),
                    perturb_fired: Default::default(),
                };
                sim4::with_hooks(hooks, || {
                    let mut report = DpEpRankStepReport::default();
                    report.generation = 1;
                    report.spec_lanes = usize::from(rank < 2);
                    report.split_tokens = if rank < 2 { 8 } else { 0 };
                    report.masked_verifiers = (rank == 0).then(|| catalog.dp_ep_verifier_rows());
                    let (decision, wave) = world.dp_ep_agree_step(rank, report).unwrap();
                    assert_eq!(decision.graph, VERIFY_T8);
                    serving.launch_fingerprint = Some(decision.fingerprint);

                    let mut fused_lanes = DpEpRankSpecLanes::default();
                    let mut split_lanes = DpEpRankSpecLanes::default();
                    let (sub, emitted, trials, accepted) = if wave.unwrap().is_idle_participant {
                        serving.launch_dp_ep_zero_live(&decision.graph).unwrap();
                        (0, 0, 0, 0)
                    } else {
                        let mut live = vec![mtp_advanced_live(41, 7, 16, &[]).0];
                        let slot = live[0].slot;
                        let gen = live[0].mtp.as_ref().unwrap().lane.generation;
                        fused_lanes.observe(slot, gen, 7, 1);
                        if rank == 1 {
                            live[0].mtp.as_mut().unwrap().limits.context_tokens = 0;
                        } else {
                            serving.wave_ahead.set_test_confidence_row(&[
                                0.18, 0.12, 0.99, 0.99, 0.99, 0.99, 0.99,
                            ]);
                        }
                        let stats = serving
                            .dp_ep_run_active_spec_step_tracked(
                                &mut live,
                                &decision.graph,
                                0,
                                &mut None,
                                Some(&mut fused_lanes),
                                Some(&mut split_lanes),
                            )
                            .unwrap();
                        assert_eq!(fused_lanes.get(slot, gen), (1.0, 2.0));
                        if rank == 0 {
                            assert!(stats.1 > 1);
                            assert!(stats.2 > 0 && stats.3 > 0);
                            let (ss, st) = split_lanes.get(slot, gen);
                            assert!(ss > 0.0 && st > 0.0);
                        }
                        stats
                    };
                    let midpoint = world.dp_ep_split.take_rank_agreed(rank);
                    assert_eq!(midpoint, Some((1, 2)));
                    let obs = serving
                        .dp_ep_spec_step_obs(
                            &decision,
                            midpoint,
                            sub,
                            emitted,
                            trials,
                            accepted,
                            11_000,
                            serving.graph_builds,
                        )
                        .expect("midpoint-narrowed split obs");
                    assert!(obs.split);
                    assert_eq!(obs.batch, 1);
                    assert_eq!(obs.packed, 8);
                    assert_eq!(obs.executed_packed, Some(2));
                    collected.lock().unwrap()[rank] = Some(obs);
                });
                assert_eq!(
                    *launches.lock().unwrap(),
                    [(1, 1, PROPOSAL.into()), (1, 2, VERIFY_T2.into())]
                );
            });
        }
    });

    let reports: Vec<DpEpRankStepReport> = collected
        .lock()
        .unwrap()
        .iter()
        .cloned()
        .map(|obs| {
            let mut r = DpEpRankStepReport::default();
            r.last_spec_obs = obs;
            r
        })
        .collect();
    let mut policy = DpEpSpecPolicy::default();
    policy.ingest_observations(&reports);
    assert_eq!(policy.split_steady_samples(1, 8, 1), 1);
    assert_eq!(policy.split_median_wall_us(1, 8, 1), Some(11_000));
    assert_eq!(policy.split_observed_hazard(1, 8, 1), None);
    assert!(policy.split_observed_hazard(1, 2, 1).is_some());
    assert_eq!(policy.split_steady_samples(1, 2, 1), 0);
    assert!((policy.pop_hazard_for(true) - 0.80).abs() < 1e-9);
    assert!((policy.pop_hazard_for(false) - 0.80).abs() < 1e-9);
}

#[test]
fn resolved_split_outcome_shape_covers_midpoint_bypassed_and_equal_graph_chained_waves() {
    const PROPOSAL: &str = "packed-proposal1x8-drafts7";
    const VERIFY_T2: &str = "packed-verify1x8-drafts7-tokens2";
    const VERIFY_T4: &str = "packed-verify1x8-drafts7-tokens4";
    const VERIFY_T8: &str = "packed-verify1x8-drafts7-tokens8";
    let keep = [PROPOSAL, VERIFY_T2, VERIFY_T4, VERIFY_T8];
    let (mut pkg, _) = crate::contract_spec::measured_packed_gb202(&keep);
    pkg.model.graphs.retain(|g| keep.contains(&g.name.as_str()));
    let crate::mtp_serve::PackageEligibility::Eligible(catalog) =
        crate::mtp_serve::SpeculativeCatalog::classify(&pkg.model)
    else {
        panic!("expected paired C1 split catalog");
    };

    let make_decision = |graph: &str, forced: Option<&str>| crate::rank_group::DpEpStepDecision {
        kind: crate::rank_group::DpEpStepKind::Speculative,
        generation: 1,
        world_step: 7,
        graph: graph.to_owned(),
        per_rank_actions: Vec::new(),
        local_live_tokens: vec![8; 4],
        active_ranks: vec![true; 4],
        fingerprint: ember_cuda::BatchFingerprint::unshaped(),
        split_midpoint_verify: forced.map(str::to_owned),
        hetero_parked_decode: 0,
        fleet_live_lanes: 4,
        hetero_split: None,
        cp_prefill: None,
    };

    // 1. Midpoint-agreed wave takes the agreed `(batch, packed)` directly.
    let d_mid = make_decision(VERIFY_T8, None);
    assert_eq!(
        super::resolved_split_outcome_shape(Some(&catalog), &d_mid, Some((1, 4))),
        Some((1, 4))
    );

    // 2. Pre-Phase-1 chained wave narrowing `VERIFY_T8 -> VERIFY_T4` (`midpoint == None`)
    //    must still resolve `(1, 4)` so `record_outcome` stays live.
    let d_narrow = make_decision(VERIFY_T8, Some(VERIFY_T4));
    assert_eq!(
        super::resolved_split_outcome_shape(Some(&catalog), &d_narrow, None),
        Some((1, 4))
    );

    // 3. Pre-Phase-1 chained/bypassed wave settling on `forced == decision.graph`
    //    must also resolve `(1, 8)` instead of dropping outcome telemetry.
    let d_equal = make_decision(VERIFY_T8, Some(VERIFY_T8));
    assert_eq!(
        super::resolved_split_outcome_shape(Some(&catalog), &d_equal, None),
        Some((1, 8))
    );

    // 4. Non-split or unforced wave without midpoint agreement returns `None`.
    let d_none = make_decision("speculative1x8-drafts7", None);
    assert_eq!(
        super::resolved_split_outcome_shape(Some(&catalog), &d_none, None),
        None
    );
}

#[test]
fn dp_ep_spec_demand_and_split_scales_to_sa_verify_width() {
    use crate::serve::tests::{mtp_advanced_live, replay_serving};

    let mut serving = replay_serving(false, &[], false);
    // SA-extended catalog (`W=16, D=5, sa_ext=10`): `VerificationPolicy::for_catalog`
    // sets `draft_tokens = 15` (`policy_limit = 16`).
    serving.mtp_policy.draft_tokens = 15;

    let raw_sa = ember_core::mtp::SpecGraph {
        batch: 64,
        width: 16,
        drafts: 5,
        packed: 1024,
    };
    let eff_sa = raw_sa.with_sa_extension_depth(10);
    let non_sa = ember_core::mtp::SpecGraph {
        batch: 64,
        width: 6,
        drafts: 5,
        packed: 384,
    };

    let (normal_a, _, _) = mtp_advanced_live(10, 6, 128, &[]);
    let (normal_b, _, _) = mtp_advanced_live(11, 6, 128, &[]);
    let (mut width_one, _, _) = mtp_advanced_live(12, 6, 128, &[]);
    width_one.mtp.as_mut().unwrap().lane.grammar = true;
    let lives = vec![normal_a, normal_b, width_one];

    // With raw `SpecGraph` (`lane_limit() == 6`), split demand was capped at 6 + 6 + 1 = 13.
    let (_, (raw_tokens, raw_sub, _)) =
        serving.dp_ep_spec_demand_and_split(&lives, None, Some(&raw_sa), None);
    assert_eq!(raw_sub, 3);
    assert_eq!(raw_tokens, 6 + 6 + 1);

    // With `eff_sa = raw_sa.with_sa_extension_depth(10)` (`lane_limit() == 16`),
    // normal lanes scale to 16 while grammar/width-one stays clamped at 1: 16 + 16 + 1 = 33.
    let mut hazards = DpEpLaneHazards::default();
    let fused_lanes = DpEpRankSpecLanes::default();
    let split_lanes = DpEpRankSpecLanes::default();
    let (_, (sa_tokens, sa_sub, sa_floor)) = serving.dp_ep_spec_demand_and_split(
        &lives,
        None,
        Some(&eff_sa),
        Some((&fused_lanes, &split_lanes, &mut hazards)),
    );
    assert_eq!(sa_sub, 3);
    assert_eq!(sa_tokens, 16 + 16 + 1);
    assert_eq!(sa_floor, 2 + 2 + 1);
    assert_eq!(
        hazards.iter().map(|h| h.split_ceiling).collect::<Vec<_>>(),
        vec![16, 16, 1]
    );

    // Non-SA `W=6, D=5` (`sa_ext=0`) stays unchanged at 6 + 6 + 1 = 13.
    let (_, (non_sa_tokens, non_sa_sub, _)) =
        serving.dp_ep_spec_demand_and_split(&lives, None, Some(&non_sa), None);
    assert_eq!(non_sa_sub, 3);
    assert_eq!(non_sa_tokens, 6 + 6 + 1);
}

#[test]
fn dp_ep_live_pending_prefill_pages_tracks_remaining_chunks_and_skips_done_and_cached() {
    use crate::serve::tests::{pair, pending_prefill_ladder, test_live};

    let make_report = |graph: &str, start: usize, end: usize| crate::contract_stage::Report {
        graph: graph.to_string(),
        bytes: end.saturating_sub(start),
        skipped: Vec::new(),
        sample: false,
        pending_input: false,
        prompt_start: start,
        prompt_end: end,
        frame: 0,
        sequence: 1,
        boundary: None,
    };

    // Lane 0: returning warm turn with 40k cached prefix + 20k uncached tail
    // across restore1 (non-collective), 4x prefill4096, terminal_prefill4096,
    // and snapshot1 (non-collective). `next = 2` (restore1 + first 4096 done)
    // leaves 16,384 collective tokens = 128 pages.
    let (c0, _p0) = pair();
    let mut warm_burst = test_live(c0);
    warm_burst.ids = vec![7u32; 60_480].into();
    warm_burst.resume.prefix_len = 40_000;
    let mut st = pending_prefill_ladder(40_000, 60_480);
    st.reports = vec![
        make_report("restore1", 0, 40_000),
        make_report("prefill4096", 40_000, 44_096),
        make_report("prefill4096", 44_096, 48_192),
        make_report("prefill4096", 48_192, 52_288),
        make_report("prefill4096", 52_288, 56_384),
        make_report("terminal_prefill4096", 56_384, 60_480),
        make_report("snapshot1", 60_480, 60_480),
    ];
    st.next = 2;
    warm_burst.prefill = Some(Box::new(st));

    // Lane 1: already decoding (no pending prefill).
    let (c1, _p1) = pair();
    let decode_lane = test_live(c1);

    // Lane 2: marked done — must not contribute even if prefill is still Some.
    let (c2, _p2) = pair();
    let mut done_lane = test_live(c2);
    done_lane.done = true;
    done_lane.ids = vec![9u32; 8_192].into();
    done_lane.prefill = Some(Box::new(pending_prefill_ladder(0, 8_192)));

    let lives = vec![warm_burst, decode_lane, done_lane];
    assert_eq!(dp_ep_live_pending_prefill_pages(&lives, 128), 128);

    // Advancing `next` past all remaining collective chunks drops pages to 0.
    let mut finished = lives;
    finished[0].prefill.as_mut().unwrap().next = 6;
    assert_eq!(dp_ep_live_pending_prefill_pages(&finished, 128), 0);
}

#[test]
fn dp_ep_step_stall_helper_observes_active_boundaries_and_clears_on_idle() {
    let mut serving = crate::serve::tests::replay_serving(false, &[], false);
    assert_eq!(serving.metrics.step_stall_us.count, 0);

    // Observing before a step finished (or after an idle WaitJoin/Done) is a no-op.
    serving.observe_dp_ep_step_stall();
    assert_eq!(serving.metrics.step_stall_us.count, 0);

    // Active step end -> next step launch records one observation into `ember_step_stall_us`.
    serving.mark_dp_ep_step_finished();
    std::thread::sleep(std::time::Duration::from_micros(300));
    serving.observe_dp_ep_step_stall();
    assert_eq!(serving.metrics.step_stall_us.count, 1);
    assert!(serving.metrics.step_stall_us.sum >= 100.0);

    // Consuming a boundary once must not double-count on a repeated call.
    serving.observe_dp_ep_step_stall();
    assert_eq!(serving.metrics.step_stall_us.count, 1);

    // Clearing on idle (`WaitJoin`/`Done`/`BreakDone`) drops any pending boundary
    // so idle sleep never inflates `ember_step_stall_us`.
    serving.mark_dp_ep_step_finished();
    serving.clear_dp_ep_step_stall();
    serving.observe_dp_ep_step_stall();
    assert_eq!(serving.metrics.step_stall_us.count, 1);
}

#[test]
fn merge_step_metrics_absorbs_step_stall_us() {
    let mut persistent = crate::serve::Metrics::default();
    persistent
        .step_stall_us
        .observe(500.0, &crate::serve::STEP_STALL_BUCKETS_US);
    let mut stepped = crate::serve::Metrics::default();
    stepped
        .step_stall_us
        .observe(1_250.0, &crate::serve::STEP_STALL_BUCKETS_US);
    crate::serve::merge_step_metrics(&mut persistent, &stepped);
    assert_eq!(persistent.step_stall_us.count, 2);
    assert!((persistent.step_stall_us.sum - 1_750.0).abs() < 1e-9);
}

#[test]
fn purged_stale_join_discards_inflight_batch_prep_entry() {
    let world = dp_ep_audit_tests::dp4_world();
    let key = ("1.a069".to_string(), "/v1/chat/completions".to_string());
    let guard = world
        .batch_prep()
        .try_claim_dp_ep_shard(key.clone())
        .expect("join prep entry claimed in flight");
    let (srv, mut cli) = crate::serve::tests::pair();
    let enqueued = std::time::Instant::now();
    let headers = format!(
        "POST /v1/chat/completions HTTP/1.1\r\n\
         X-Ember-Request-Stamp: 1.a069\r\n\
         {DP_EP_JOIN_HEADER}: 11\r\n\r\n"
    );
    let mut queue = crate::admission::Queue::new();
    queue.push(
        enqueued,
        Job {
            stream: srv.stream,
            request: Some((
                "POST".to_string(),
                "/v1/chat/completions".to_string(),
                b"{}".to_vec(),
                headers,
            )),
            enqueued_at: enqueued,
            wave: Some(WaveTag {
                id: 91,
                lane: 0,
                lanes: 1,
            }),
            wave_checked: true,
            permit: None,
        },
    );
    let mut metrics = crate::serve::Metrics::default();
    let delivery = WaveDelivery::default();
    delivery.announce(WaveTag {
        id: 91,
        lane: 0,
        lanes: 1,
    });
    assert_eq!(
        purge_stale_dp_ep_joins(
            &mut queue,
            &mut metrics,
            Some(&delivery),
            Some(world.as_ref()),
            0,
            Some(12),
            enqueued,
        ),
        1
    );
    let mut reply = String::new();
    let _ = cli.set_read_timeout(Some(std::time::Duration::from_secs(2)));
    let _ = std::io::Read::read_to_string(&mut cli, &mut reply);
    assert!(
        reply.starts_with("HTTP/1.1 503") && reply.contains("dp_ep_stale_join"),
        "expected typed 503 reply on purged stale join, got: {reply}"
    );
    let reclaimed = world.batch_prep().try_claim_dp_ep_shard(key.clone());
    assert!(
        reclaimed.is_some(),
        "purged stale join must discard its batch_prep entry so a late publish cannot linger"
    );
    drop(reclaimed);
    drop(guard);
}

#[test]
fn follower_metrics_refresh_skips_idle_rounds_and_keeps_edge_and_interval() {
    // A C=1 follower keeps only `DualModeEpochState::mirrors`: its local
    // `lives` is empty from the first lockstep round. It must not trigger the
    // shadow-probe D2H drain and full metrics snapshot every round.
    let interval = super::DP_EP_METRICS_REFRESH_INTERVAL;
    assert!(!super::dp_ep_metrics_due(false, false, Duration::ZERO));
    assert!(!super::dp_ep_metrics_due(false, false, interval / 2));
    // The owner refreshes once when its last local lane finishes.
    assert!(super::dp_ep_metrics_due(true, false, Duration::ZERO));
    // Active ranks still refresh on the fixed interval and never on every
    // active round.
    assert!(!super::dp_ep_metrics_due(true, true, Duration::ZERO));
    assert!(super::dp_ep_metrics_due(true, true, interval));
    // A rank that was already idle (e.g. a follower after its mirror retires)
    // does not turn every idle loop iteration into a metrics refresh.
    for elapsed in [Duration::ZERO, Duration::from_millis(1), interval / 4] {
        assert!(!super::dp_ep_metrics_due(false, false, elapsed));
    }
    assert!(super::dp_ep_metrics_due(false, false, interval));
}
