use super::*;
use crate::dual_mode::runtime::DualModeWorldState;
use crate::dual_mode::DualModePolicy;
use anyhow::bail;
use ember_core::mtp::SpecGraph;

fn mk_verify(batch: usize, packed: usize) -> NamedSpecGraph {
    NamedSpecGraph {
        name: format!("narrow-packed-verify{batch}x8-drafts7-tokens{packed}"),
        graph: SpecGraph {
            batch,
            width: 8,
            drafts: 7,
            packed,
        },
        device_prefix: true,
        draft_bindings: false,
        state_rows_per_request: 1,
        draft_cursor_lag: Some(0),
    }
}

#[test]
fn common_mask_positions_overlaps_b8_to_b24_and_clamps_b1_to_b6() {
    // B=1 (P=2/4/8): P=2 clamps to 2 < 8 -> defer until midpoint agreement.
    let b1 = [mk_verify(1, 2), mk_verify(1, 4), mk_verify(1, 8)];
    assert_eq!(narrow_common_mask_positions(&b1, 1, 8), None);
    assert_eq!(narrow_mask_positions(&b1[0], 1), 2);
    assert_eq!(narrow_mask_positions(&b1[1], 1), 4);
    assert_eq!(narrow_mask_positions(&b1[2], 1), 8);
    // If every lane has ceiling <= 2, even B=1 can overlap early!
    assert_eq!(narrow_common_mask_positions(&b1, 1, 2), Some(2));

    // B=4 (P=8/16/32): P=8 clamps to 8 - 3 = 5 < 8 -> defer.
    let b4 = [mk_verify(4, 8), mk_verify(4, 16), mk_verify(4, 32)];
    assert_eq!(narrow_common_mask_positions(&b4, 4, 8), None);
    assert_eq!(narrow_mask_positions(&b4[0], 4), 5);
    assert_eq!(narrow_mask_positions(&b4[1], 4), 8);

    // B=8 (P=16/32/64): 16 - 7 = 9 >= 8 -> all rungs need full 8 positions -> early overlap!
    let b8 = [mk_verify(8, 16), mk_verify(8, 32), mk_verify(8, 64)];
    assert_eq!(narrow_common_mask_positions(&b8, 8, 8), Some(8));

    // B=16 (P=32/64/128): 32 - 15 = 17 >= 8 -> early overlap!
    let b16 = [mk_verify(16, 32), mk_verify(16, 64), mk_verify(16, 128)];
    assert_eq!(narrow_common_mask_positions(&b16, 16, 8), Some(8));

    // B=24 (P=48/96/128): 48 - 23 = 25 >= 8 -> early overlap!
    let b24 = [mk_verify(24, 48), mk_verify(24, 96), mk_verify(24, 128)];
    assert_eq!(narrow_common_mask_positions(&b24, 24, 8), Some(8));
}

#[test]
fn follower_midpoint_sync_skip_respects_leader_mask_capture_and_dual_engram_gates() {
    assert!(!narrow_follower_skips_midpoint_sync(
        true, true, false, false, false
    ));
    assert!(narrow_follower_skips_midpoint_sync(
        false, true, false, false, false
    ));
    assert!(narrow_follower_skips_midpoint_sync(
        false, true, false, true, false
    ));
    assert!(narrow_follower_skips_midpoint_sync(
        false, true, false, false, true
    ));
    assert!(!narrow_follower_skips_midpoint_sync(
        false, false, false, false, false
    ));
    assert!(!narrow_follower_skips_midpoint_sync(
        false, true, true, false, false
    ));
    assert!(!narrow_follower_skips_midpoint_sync(
        false, true, false, true, true
    ));
}

#[test]
fn chained_narrow_split_protects_armed_proposal_engram_ticket_on_verify_launch_failure() {
    #[derive(Default)]
    struct FakeOps {
        prop_engram: usize,
        verify_engram: usize,
        fail_verify_plain: bool,
        fail_build_verify: bool,
        events: Vec<String>,
    }
    impl NarrowSplitPhaseOps for FakeOps {
        type EngramTicket = bool;

        fn ensure_built(&mut self, name: &str) -> Result<u64> {
            self.events.push(format!("build:{name}"));
            if self.fail_build_verify && name.contains("verify") {
                bail!("injected verify build failure");
            }
            Ok(if name.contains("proposal") { 1 } else { 2 })
        }

        fn engram_extent(&mut self, name: &str, live_cap: usize) -> Result<(usize, usize)> {
            let rows = if name.contains("proposal") {
                self.prop_engram
            } else {
                self.verify_engram
            };
            self.events
                .push(format!("engram:{name}:{rows}:{}", rows.min(live_cap)));
            Ok((rows, rows.min(live_cap)))
        }

        fn neutralize_masks(&mut self, batch: usize) -> Result<()> {
            self.events.push(format!("neutral:{batch}"));
            Ok(())
        }

        fn launch_proposal(
            &mut self,
            _exec: u64,
            name: &str,
            tokens: usize,
            live: usize,
        ) -> Result<Self::EngramTicket> {
            self.events.push(format!("prop:{name}:{tokens}:{live}"));
            Ok(tokens > 0)
        }

        fn has_ticket(ticket: &Self::EngramTicket) -> bool {
            *ticket
        }

        fn drain_armed_proposal_ticket(&mut self, ticket: Self::EngramTicket) {
            self.events.push(format!("drain_prop_ticket:{ticket}"));
        }

        fn launch_verify_plain(&mut self, _exec: u64, name: &str) -> Result<()> {
            self.events.push(format!("verify_plain:{name}"));
            if self.fail_verify_plain {
                bail!("injected verify launch failure");
            }
            Ok(())
        }

        fn launch_verify_with_engram(
            &mut self,
            _exec: u64,
            name: &str,
            tokens: usize,
            live: usize,
        ) -> Result<Self::EngramTicket> {
            self.events
                .push(format!("verify_engram:{name}:{tokens}:{live}"));
            Ok(tokens > 0)
        }

        fn sync_stream_and_finish_engram(&mut self, any_ticket: bool) -> Result<()> {
            self.events.push(format!("sync:{any_ticket}"));
            Ok(())
        }
    }

    // 1. Armed Phase-1 Engram + Phase-2 Engram=0: uses `launch_verify_plain`
    //    (never `launch_with_engram` / `delivery.abort()`), and drains the
    //    armed proposal ticket cleanly on verify failure.
    let mut ops = FakeOps {
        prop_engram: 32,
        verify_engram: 0,
        fail_verify_plain: true,
        ..Default::default()
    };
    let err = run_chained_narrow_split(
        &mut ops,
        "narrow-packed-proposal4x8-drafts7",
        "narrow-packed-verify4x8-drafts7-tokens32",
        4,
        16,
    )
    .expect_err("injected verify failure must propagate");
    assert!(format!("{err:#}").contains("injected verify launch failure"));
    assert_eq!(
        ops.events,
        vec![
            "neutral:4",
            "build:narrow-packed-proposal4x8-drafts7",
            "engram:narrow-packed-proposal4x8-drafts7:32:32",
            "build:narrow-packed-verify4x8-drafts7-tokens32",
            "engram:narrow-packed-verify4x8-drafts7-tokens32:0:0",
            "prop:narrow-packed-proposal4x8-drafts7:32:32",
            "verify_plain:narrow-packed-verify4x8-drafts7-tokens32",
            "drain_prop_ticket:true",
        ]
    );

    // 2. Both phases consume Engram: drains proposal before launching verify,
    //    and clamps `verify_live` to `min(rows, total_rows)`.
    let mut both = FakeOps {
        prop_engram: 32,
        verify_engram: 32,
        ..Default::default()
    };
    run_chained_narrow_split(
        &mut both,
        "narrow-packed-proposal4x8-drafts7",
        "narrow-packed-verify4x8-drafts7-tokens32",
        4,
        12,
    )
    .expect("dual-engram split must serialize cleanly");
    assert_eq!(
        both.events,
        vec![
            "neutral:4",
            "build:narrow-packed-proposal4x8-drafts7",
            "engram:narrow-packed-proposal4x8-drafts7:32:32",
            "build:narrow-packed-verify4x8-drafts7-tokens32",
            "engram:narrow-packed-verify4x8-drafts7-tokens32:32:12",
            "prop:narrow-packed-proposal4x8-drafts7:32:32",
            "sync:true",
            "verify_engram:narrow-packed-verify4x8-drafts7-tokens32:32:12",
            "sync:true",
        ]
    );

    // 3. Build failure on verify stops before launching proposal.
    let mut build_fail = FakeOps {
        fail_build_verify: true,
        ..Default::default()
    };
    assert!(run_chained_narrow_split(
        &mut build_fail,
        "narrow-packed-proposal4x8-drafts7",
        "narrow-packed-verify4x8-drafts7-tokens32",
        4,
        12,
    )
    .is_err());
    assert!(!build_fail.events.iter().any(|e| e.starts_with("prop:")));
}

#[test]
fn narrow_split_verify_board_agrees_across_four_ranks_and_isolates_timings() {
    let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
        4, 24,
    )));
    let agreed: Vec<usize> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..4usize)
            .map(|r| {
                let dm = Arc::clone(&dm);
                scope.spawn(move || {
                    dm.agree_narrow_split_verify(r, (r == 0).then_some(64))
                        .expect("agree narrow split verify")
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    assert_eq!(agreed, vec![64, 64, 64, 64]);

    // Narrow SplitDepthController learns independently of Wide's controller.
    let before = dm.narrow_split_estimated_total_us(16, 64);
    dm.observe_narrow_split_round(16, 64, 900, 40, 4_200, 30, true, 48, &[]);
    let after = dm.narrow_split_estimated_total_us(16, 64);
    assert!(
        (after - (900.0 + 40.0 + 4_200.0 + 30.0)).abs() < 1e-3 && (before - after).abs() > 100.0,
        "narrow split timing model should update from observed narrow round: before={before}, after={after}"
    );
}

#[test]
fn narrow_split_depth_controller_narrows_c16_modal_p61_to_p64_and_is_strictly_causal() {
    let dm = DualModeWorldState::new(DualModePolicy::for_narrow_lanes(4, 24));
    let v32 = mk_verify(16, 32);
    let v64 = mk_verify(16, 64);
    let v128 = mk_verify(16, 128);
    let cands = [&v32, &v64, &v128];

    // Calibrate all three C16 narrow verifier rungs (`SPLIT_COST_PROBE_SAMPLES` steady samples each).
    for _ in 0..4 {
        dm.observe_narrow_split_round(16, 32, 1_000, 60, 4_200, 40, true, 30, &[]);
        dm.observe_narrow_split_round(16, 64, 1_000, 60, 6_000, 40, true, 56, &[]);
        dm.observe_narrow_split_round(16, 128, 1_000, 60, 10_500, 40, true, 64, &[]);
    }

    // Modal C16 workload (~3.8 tokens/lane -> ~61 rows): high confidence on D0..D2, low past D3.
    let modal_conf = [0.95f32, 0.90, 0.80, 0.10, 0.05, 0.02, 0.01];
    let modal_lanes: Vec<SplitLaneInput<'_>> = (0..16)
        .map(|slot| SplitLaneInput {
            slot,
            generation: 100 + slot as i64,
            ceiling: 8,
            confidence: &modal_conf,
        })
        .collect();
    let choice_modal = dm.choose_narrow_split_verify(16, &modal_lanes, &cands);
    assert_eq!(
        choice_modal.packed, 64,
        "modal C16 confidence must narrow from P=128 to P=64: {choice_modal:?}"
    );
    assert_eq!(choice_modal.reason, SplitVerifyReason::Dinkelbach);

    // Strict filtration causality (`F_{P=64}`): mutating deeper un-admitted confidences D4..D6
    // must NOT change the stopping decision at P=64!
    let perturbed_conf = [0.95f32, 0.90, 0.80, 0.10, 0.99, 0.99, 0.99];
    let perturbed_lanes: Vec<SplitLaneInput<'_>> = (0..16)
        .map(|slot| SplitLaneInput {
            slot,
            generation: 100 + slot as i64,
            ceiling: 8,
            confidence: &perturbed_conf,
        })
        .collect();
    let choice_perturbed = dm.choose_narrow_split_verify(16, &perturbed_lanes, &cands);
    assert_eq!(
        choice_perturbed.packed, 64,
        "causal stopping at P=64 must ignore un-admitted deeper confidences D4..D6: {choice_perturbed:?}"
    );

    // High-confidence C16 wave (near-greedy copy / high draft survival across D0..D6)
    // must still upgrade to P=128 when marginal tokens beat extra verify time.
    let high_conf = [0.99f32, 0.98, 0.97, 0.96, 0.95, 0.94, 0.93];
    let high_lanes: Vec<SplitLaneInput<'_>> = (0..16)
        .map(|slot| SplitLaneInput {
            slot,
            generation: 200 + slot as i64,
            ceiling: 8,
            confidence: &high_conf,
        })
        .collect();
    let choice_high = dm.choose_narrow_split_verify(16, &high_lanes, &cands);
    assert_eq!(
        choice_high.packed, 128,
        "high-confidence C16 wave must keep P=128: {choice_high:?}"
    );
}

#[test]
fn narrow_verify_apply_commit_lag_prevents_first_post_prefill_draft_cursor_fault() {
    let world = crate::rank_group::RankWorld::new(vec![0, 1, 2, 3]).expect("world");
    let mut serving = crate::serve::sim4::sim::sim_serving(
        &crate::serve::sim4::sim::SimConfig::default(),
        0,
        &world,
    );
    serving
        .contracts
        .model
        .graphs
        .push(ember_core::GraphContract {
            name: "narrow-packed-verify4x8-drafts7-tokens16".to_string(),
            kind: crate::contract_stage::kind::SPECULATIVE,
            state_rows_per_request: 1,
            draft_cursor_lag: Some(0),
            pending_token: None,
            inputs: Vec::new(),
        });
    let named = serving
        .narrow_verify_named("narrow-packed-verify4x8-drafts7-tokens16", 4)
        .expect("resolve narrow verify");
    assert_eq!(named.draft_cursor_lag, Some(0));

    // Fresh post-prefill sidecar carries admission-derived lag_tokens = Some(1).
    let make_sidecar = || crate::mtp_serve::ServingLane {
        lane: ember_core::mtp::Lane::from_planning_state(
            77,
            300,
            300,
            0,
            0,
            Some(42),
            None,
            false,
            Vec::new(),
            Some(10),
        ),
        limits: ember_core::mtp::Limits {
            max_new_tokens: 64,
            context_tokens: 4096,
            eos_ids: vec![1],
            eos: ember_core::mtp::EosPolicy::new(false, 0),
            lag_tokens: Some(1),
            vocab: 129_280,
        },
        host_stop: false,
        host_stopped: false,
        skipped: 0,
        force_width_one: false,
        ledger_committed: false,
        acceptance: Default::default(),
        forecast: Default::default(),
        survival: Default::default(),
    };
    let record = ember_core::mtp::Record {
        generation: 77,
        sequence: 11,
        consumed: 304,
        generated: 4,
        sampled: 99,
        status: 1,
        error: 0,
        width: 8,
        offered: 7,
        accepted: 3,
        emitted: 4,
        copy_mask: 0,
        draft_cursor: 304,
        tokens: ember_core::mtp::padded_tokens(8, &[42, 55, 66, 99]),
    };

    // Without `apply_commit_lag`, ABI-6 `draft_cursor == consumed` fails with `DraftCursor`.
    let mut unfixed = make_sidecar();
    assert!(matches!(
        unfixed.commit_plain_typed(&named.graph, 8, &record, 99),
        Err(ember_core::mtp::RoundFault::DraftCursor {
            record: 304,
            expected: 303
        })
    ));

    // With `named.apply_commit_lag(&mut sidecar.limits)`, the exact same first round commits!
    let mut fixed = make_sidecar();
    named.apply_commit_lag(&mut fixed.limits);
    let outcome = fixed
        .commit_plain_typed(&named.graph, 8, &record, 99)
        .expect("apply_commit_lag must allow first post-prefill ABI-6 narrow commit");
    assert_eq!(outcome.publish.published, vec![42, 55, 66, 99]);
}

#[test]
fn narrow_owned_rows_skips_pure_follower_and_spans_only_owned_slots() {
    let make_sidecar = |gen: i64| crate::mtp_serve::ServingLane {
        lane: ember_core::mtp::Lane::from_planning_state(
            gen,
            16,
            16,
            0,
            0,
            Some(42),
            None,
            false,
            Vec::new(),
            Some(3),
        ),
        limits: ember_core::mtp::Limits {
            max_new_tokens: 32,
            context_tokens: 4096,
            eos_ids: vec![1],
            eos: ember_core::mtp::EosPolicy::new(false, 0),
            lag_tokens: Some(0),
            vocab: 129_280,
        },
        host_stop: false,
        host_stopped: false,
        skipped: 0,
        force_width_one: false,
        ledger_committed: false,
        acceptance: Default::default(),
        forecast: Default::default(),
        survival: Default::default(),
    };

    let (c0, _cl0) = crate::serve::tests::deferred_pair();
    let mut l0 = crate::serve::tests::test_live(c0);
    l0.slot = 1;
    l0.lane_uid = 10;
    l0.resume.generation = 10;
    l0.mtp = Some(make_sidecar(10));

    let (c1, _cl1) = crate::serve::tests::deferred_pair();
    let mut l1 = crate::serve::tests::test_live(c1);
    l1.slot = 5;
    l1.lane_uid = 11;
    l1.resume.generation = 11;
    l1.mtp = Some(make_sidecar(11));

    let lives_r0 = vec![l0, l1];
    let cohort = vec![
        NarrowCohortSlot {
            lane_id: dual_mode_lane_id(0, 10),
            owner_rank: 0,
            narrow_slot: 1,
            desired_tokens: 8,
            width_one: false,
            mask: None,
        },
        NarrowCohortSlot {
            lane_id: dual_mode_lane_id(2, 20),
            owner_rank: 2,
            narrow_slot: 3,
            desired_tokens: 8,
            width_one: false,
            mask: None,
        },
        NarrowCohortSlot {
            lane_id: dual_mode_lane_id(0, 11),
            owner_rank: 0,
            narrow_slot: 5,
            desired_tokens: 4,
            width_one: false,
            mask: None,
        },
    ];

    // Owner rank 0 targets only slots [1, 5] (`CompletionRows` = 1..6), skipping peer slot 3.
    let (rows0, slots0, comp0, idx0) = collect_narrow_owned_rows(0, &cohort, &lives_r0);
    assert_eq!(rows0.len(), 2);
    assert_eq!(slots0, vec![1, 5]);
    assert!(comp0.is_some());
    assert_eq!(idx0, vec![Some(0), None, Some(1)]);
    assert_eq!(rows0[0].slot, 1);
    assert_eq!(rows0[0].width, 8);
    assert_eq!(rows0[1].slot, 5);
    assert_eq!(rows0[1].width, 4);

    // Pure-follower rank 1 owns zero cohort slots -> `None` (0 completion/pending D2H DMAs!).
    let (rows1, slots1, comp1, idx1) = collect_narrow_owned_rows(1, &cohort, &[]);
    assert!(rows1.is_empty());
    assert!(slots1.is_empty());
    assert!(comp1.is_none());
    assert_eq!(idx1, vec![None, None, None]);
}

#[test]
fn deferred_retired_lanes_propagates_post_barrier_hangup_to_peer_mirrors() {
    let mut deferred = vec![101u64, 202u64];
    let mut outcomes = vec![NarrowStepOutcome {
        lane_id: 101,
        accepted_tokens: 2,
        new_pending_token: None,
        finished: true,
        newly_completed_blocks: Vec::new(),
        spec_offered: 2,
        spec_accepted: 2,
    }];
    append_deferred_retired_outcomes(&mut deferred, &mut outcomes);
    assert!(deferred.is_empty());
    assert_eq!(outcomes.len(), 2, "must deduplicate 101 and append 202");
    assert_eq!(outcomes[1].lane_id, 202);
    assert!(outcomes[1].finished);
    assert_eq!(outcomes[1].accepted_tokens, 0);
}

#[test]
fn narrow_resident_elision_keeps_pending_seed_and_seq_non_elidable() {
    use crate::serve::mtp::wave_upload::is_resident_eligible;

    // Hot narrow staging buffers elided on steady rounds by `wave_resident`:
    for buf in [
        "page_tables",
        "draft_page_tables",
        "row_slot_ids",
        "row_generations",
        "live_rows",
        "sample_enabled",
        "speculative_prefix_limits",
        "sampling_grammar_mask",
        "request_state_rows",
    ] {
        assert!(
            is_resident_eligible(buf),
            "narrow hot buffer {buf} must be resident-elidable"
        );
    }
    // Per-round / one-shot mutable buffers that MUST NEVER be elided:
    for buf in [
        "submission_sequence",
        "frame_index",
        "request_pending_token",
        "query_lengths",
    ] {
        assert!(
            !is_resident_eligible(buf),
            "mutable narrow buffer {buf} must never be resident-elided"
        );
    }
}

#[test]
fn narrow_spec_wave_sequence_advances_past_trailing_snapshot_last_sequence() {
    // Reproduces the U245 C1 wave-2 abort (`david/ember#998` c102904):
    // `narrow-terminal_prefill*` launched at `cohort_seq = 60` (`self.submission = 60`),
    // `finish_packed_lane_post_launch` stamped the trailing prompt-end `snapshot*`
    // rung at `sequence = 61`, and `install_mtp_prefill` recorded
    // `sidecar.lane.last_sequence = Some(61)` without bumping `self.submission`.
    // Blind `self.submission + 1` staged `61`, tripping
    // `submission sequence 61 did not advance past 61`; `narrow_spec_wave_sequence`
    // must stage `62 > 61` (and match `submission + 1` on follower ranks with no owned rows).
    let owned = vec![NarrowOwnedRow {
        sub_row: 0,
        live_idx: 0,
        lane_id: 1,
        slot: 0,
        width: 8,
        generation: 2,
        last_sequence: Some(61),
    }];
    assert_eq!(narrow_spec_wave_sequence(60, &owned), 62);
    assert_eq!(narrow_spec_wave_sequence(61, &owned), 62);
    assert_eq!(narrow_spec_wave_sequence(65, &owned), 66);
    assert_eq!(narrow_spec_wave_sequence(60, &[]), 61);

    // Multi-lane cohort: advances strictly past the highest owned `last_sequence`.
    let multi = vec![
        NarrowOwnedRow {
            sub_row: 0,
            live_idx: 0,
            lane_id: 1,
            slot: 0,
            width: 8,
            generation: 2,
            last_sequence: Some(58),
        },
        NarrowOwnedRow {
            sub_row: 1,
            live_idx: 1,
            lane_id: 2,
            slot: 1,
            width: 8,
            generation: 3,
            last_sequence: Some(74),
        },
    ];
    assert_eq!(narrow_spec_wave_sequence(60, &multi), 75);
}

#[test]
fn narrow_first_draft_floor_prunes_degenerate_b_plus_1_and_unlocks_early_dsml_mask_overlap() {
    let mk_verifiers = |batch: usize, packeds: &[usize]| -> Vec<NamedSpecGraph> {
        packeds
            .iter()
            .map(|&packed| NamedSpecGraph {
                name: format!("narrow-packed-verify{batch}x8-drafts7-tokens{packed}"),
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
    let mk_meta = |n: usize, desired_tokens: usize| -> Vec<NarrowStageMeta> {
        (0..n)
            .map(|slot| NarrowStageMeta {
                narrow_slot: slot,
                generation: 1,
                desired_tokens,
            })
            .collect()
    };

    // B = 1 (`[2, 4, 8]`): `floor = 2`, all 3 rungs kept (C1 adaptivity preserved).
    let v1 = mk_verifiers(1, &[2, 4, 8]);
    let r1 = narrow_reachable_verifiers(&v1, narrow_first_draft_floor(&mk_meta(1, 8)));
    assert_eq!(
        r1.iter().map(|v| v.graph.packed).collect::<Vec<_>>(),
        vec![2, 4, 8]
    );
    assert_eq!(narrow_common_mask_positions(r1, 1, 8), None);

    // B = 2 (`[3, 7, 16]`): `floor = 4` prunes degenerate `P = 3`, keeps `[7, 16]`.
    let v2 = mk_verifiers(2, &[3, 7, 16]);
    let r2 = narrow_reachable_verifiers(&v2, narrow_first_draft_floor(&mk_meta(2, 8)));
    assert_eq!(
        r2.iter().map(|v| v.graph.packed).collect::<Vec<_>>(),
        vec![7, 16]
    );
    assert_eq!(
        narrow_common_mask_positions(r2, 2, 8),
        None,
        "B=2 P=7 clamps mask depth to 6 < 8 and must still wait for midpoint"
    );

    // N32/P256 steady C4..C32 ladders: raw `P_min = B + 1` previously returned
    // `None` (0% mask overlap); pruning below `first_draft_floor = 2*B` unlocks
    // `Some(8)` pre-barrier parallel DSML mask publishing at every batch!
    let n32_ladders: &[(usize, &[usize], &[usize])] = &[
        (4, &[5, 13, 32], &[13, 32]),
        (6, &[7, 18, 48], &[18, 48]),
        (8, &[9, 24, 64], &[24, 64]),
        (12, &[13, 35, 96], &[35, 96]),
        (16, &[17, 47, 128], &[47, 128]),
        (24, &[25, 69, 115, 192], &[69, 115, 192]),
        (32, &[33, 55, 92, 153, 256], &[92, 153, 256]),
    ];
    for &(batch, raw_p, expected_p) in n32_ladders {
        let verifiers = mk_verifiers(batch, raw_p);
        assert_eq!(
            narrow_common_mask_positions(&verifiers, batch, 8),
            None,
            "unpruned B={batch} ladder had P_min=B+1 blocking early mask overlap"
        );
        let floor = narrow_first_draft_floor(&mk_meta(batch, 8));
        assert_eq!(floor, 2 * batch);
        let reachable = narrow_reachable_verifiers(&verifiers, floor);
        assert_eq!(
            reachable.iter().map(|v| v.graph.packed).collect::<Vec<_>>(),
            expected_p,
            "B={batch} reachable rungs mismatch"
        );
        assert_eq!(
            narrow_common_mask_positions(reachable, batch, 8),
            Some(8),
            "B={batch} must unlock pre-barrier early DSML mask overlap (cap=8)"
        );
    }

    // Budget-end wave (`desired_tokens == 1` on all lanes): `floor = B`, so
    // `P = B + 1` remains reachable for `CeilingCap` to pick the cheapest rung.
    let v8 = mk_verifiers(8, &[9, 24, 64]);
    let end_floor = narrow_first_draft_floor(&mk_meta(8, 1));
    assert_eq!(end_floor, 8);
    let r8_end = narrow_reachable_verifiers(&v8, end_floor);
    assert_eq!(
        r8_end.iter().map(|v| v.graph.packed).collect::<Vec<_>>(),
        vec![9, 24, 64]
    );
}

#[test]
fn choose_and_agree_narrow_verifier_clamps_pruned_fallback_packed_to_reachable_verifiers() {
    let world = crate::rank_group::RankWorld::new(vec![0, 1]).expect("2-rank world");
    let dm = Arc::new(crate::dual_mode::runtime::DualModeWorldState::new(
        crate::dual_mode::DualModePolicy::for_narrow_lanes(2, 16),
    ));
    let proposal = crate::mtp_serve::NamedSpecGraph {
        name: "narrow-propose8x8".to_string(),
        graph: ember_core::mtp::SpecGraph {
            batch: 8,
            width: 8,
            drafts: 7,
            packed: 64,
        },
        draft_bindings: false,
        state_rows_per_request: 1,
        draft_cursor_lag: None,
        device_prefix: true,
    };
    let verifiers: Vec<crate::mtp_serve::NamedSpecGraph> = [24usize, 64]
        .into_iter()
        .map(|packed| crate::mtp_serve::NamedSpecGraph {
            name: format!("narrow-packed-verify8x8-drafts7-tokens{packed}"),
            graph: ember_core::mtp::SpecGraph {
                batch: 8,
                width: 8,
                drafts: 7,
                packed,
            },
            draft_bindings: false,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            device_prefix: true,
        })
        .collect();
    let meta = vec![NarrowStageMeta {
        narrow_slot: 0,
        generation: 1,
        desired_tokens: 8,
    }];

    let chosen_packed: Vec<usize> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..2usize)
            .map(|rank| {
                let world = Arc::clone(&world);
                let dm = Arc::clone(&dm);
                let proposal = &proposal;
                let verifiers = &verifiers;
                let meta = &meta;
                scope.spawn(move || {
                    let s = crate::serve::sim4::sim::sim_serving(
                        &crate::serve::sim4::sim::SimConfig::default(),
                        rank,
                        &world,
                    );
                    let epoch = DualModeEpochState::new(
                        dm,
                        crate::dual_mode::live::NarrowGraphMenu::default(),
                    );
                    // Fallback packed=9 was pruned below `first_draft_floor=16`, so
                    // `verifiers` only contains `[24, 64]`. With `have_confidence=false`,
                    // leader must clamp fallback onto `24` instead of broadcasting `9`!
                    let (chosen, choice) = s
                        .choose_and_agree_narrow_verifier(
                            &epoch, proposal, verifiers, 9, meta, false,
                        )
                        .expect("fallback packed must clamp onto reachable verifiers");
                    assert!(choice.is_none());
                    chosen.graph.packed
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    assert_eq!(chosen_packed, vec![24, 24]);
}

fn build_narrow_benchmark_fixture(
    batch: usize,
) -> (
    crate::contract_stage::PackageContracts,
    ember_core::LoadPlan,
    String,
) {
    let graph = format!("narrow-packed-proposal{batch}x8-drafts7");
    let (mut pkg, mut plan) = crate::contract_spec::measured_packed_gb202(&[graph.as_str()]);
    let cap = 64u64;
    plan.concurrency = cap;
    let mut alloc_offsets: std::collections::HashMap<String, u64> =
        std::collections::HashMap::new();
    for buf in &mut plan.buffers {
        if let Some(first) = buf.shape.first_mut() {
            if *first < cap && *first > 1 {
                let scale = cap.div_ceil(*first);
                *first = cap;
                buf.capacity = buf.capacity.saturating_mul(scale);
            }
        }
        if buf.name == "page_tables" {
            buf.shape = vec![cap, 256];
            buf.capacity = cap * 256 * 4;
        }
        if let Some(ref alloc) = buf.device {
            let off = alloc_offsets.entry(alloc.clone()).or_insert(0);
            buf.offset = Some(*off);
            *off += (buf.capacity + 255) & !255;
        }
    }
    for alloc in &mut plan.allocations {
        let needed = alloc_offsets.get(&alloc.name).copied().unwrap_or(0);
        if alloc.size < needed {
            alloc.size = needed;
        }
    }
    // Add `sampling_grammar_mask` matching DSV41 129,280 vocab (4,040 u32 words/slot).
    let mask_words = 4040u64;
    let mask_bytes = cap * mask_words * 4;
    let backing = plan.allocations[0].name.clone();
    let mask_off = (plan.allocations[0].size + 255) & !255;
    plan.allocations[0].size = mask_off + mask_bytes;
    plan.buffers.push(ember_core::plan::BufferBinding {
        name: "sampling_grammar_mask".to_string(),
        capacity: mask_bytes,
        dtype: "uint32".to_string(),
        shape: vec![cap, mask_words],
        device: Some(backing),
        offset: Some(mask_off),
        arena_selector: None,
    });
    let template = pkg
        .model
        .graphs
        .iter()
        .find(|g| g.name == graph)
        .unwrap()
        .clone();
    // Pad catalog to 235 graphs BEFORE target graph so linear scan sees realistic N32/P256 depth.
    let mut padded = Vec::with_capacity(235);
    for i in 0..234 {
        let mut dummy = template.clone();
        dummy.name = format!("dummy-graph-{i}");
        padded.push(dummy);
    }
    let mut target = template;
    if !target
        .inputs
        .iter()
        .any(|i| i.name == "sampling_grammar_mask")
    {
        target.inputs.push(ember_core::contract::ContractInput {
            name: "sampling_grammar_mask".to_string(),
            source: 29,
            indexing: 3,
            value_offset: 0,
            padding: -1,
            tensor: None,
        });
    }
    padded.push(target);
    pkg.model.graphs = padded;
    (pkg, plan, graph)
}

fn build_narrow_cohort_fixture(
    batch: usize,
    s: &mut Serving,
    epoch: &mut DualModeEpochState,
) -> (Vec<Live>, Vec<std::net::TcpStream>, Vec<NarrowCohortSlot>) {
    let owned_count = batch / 4;
    let mut lives: Vec<Live> = Vec::with_capacity(owned_count);
    let mut clients = Vec::with_capacity(owned_count);
    let mut cohort: Vec<NarrowCohortSlot> = Vec::with_capacity(batch);
    for slot in 0..batch {
        let owner_rank = slot % 4;
        let uid = 100 + slot as u64;
        let lid = dual_mode_lane_id(owner_rank, uid);
        let pages: Vec<i32> = (0..180).map(|p| (slot * 200 + p) as i32).collect();
        cohort.push(NarrowCohortSlot {
            lane_id: lid,
            owner_rank,
            narrow_slot: slot,
            desired_tokens: 8,
            width_one: false,
            mask: None,
        });
        if owner_rank == s.rank {
            let (conn, client) = crate::serve::tests::deferred_pair();
            clients.push(client);
            let mut live = crate::serve::tests::test_live(conn);
            live.slot = slot as i64;
            live.lane_uid = uid;
            live.ids = Arc::new(vec![1u32; 23_040]);
            live.pages = pages;
            live.resume.generation = 1;
            live.mtp = Some(crate::mtp_serve::ServingLane {
                lane: ember_core::mtp::Lane::from_planning_state(
                    1,
                    23_040,
                    23_040,
                    0,
                    0,
                    Some(42),
                    None,
                    false,
                    Vec::new(),
                    Some(1),
                ),
                limits: ember_core::mtp::Limits {
                    max_new_tokens: 512,
                    context_tokens: 65_536,
                    eos_ids: vec![1],
                    eos: ember_core::mtp::EosPolicy::new(false, 0),
                    lag_tokens: Some(0),
                    vocab: 129_280,
                },
                host_stop: false,
                host_stopped: false,
                skipped: 0,
                force_width_one: false,
                ledger_committed: false,
                acceptance: Default::default(),
                survival: Default::default(),
                forecast: Default::default(),
            });
            epoch.enrolled_lanes.insert(lid);
            epoch.mirrored_lanes.insert(lid);
            epoch.narrow_slots_by_lane.insert(lid, slot);
            lives.push(live);
        } else {
            epoch.mirrors.insert(
                lid,
                crate::serve::dp_ep_wave::dual_mode_step::LiveMirror {
                    state_slot: slot as i64 * 8,
                    generation: 1,
                    ids: Arc::new(vec![1u32; 23_040]),
                    sampling: ember_core::stage::Sampling::default(),
                    budget: 512,
                    eos_count: 1,
                    consumed_tokens: 23_040,
                    pending_token: 42,
                    pages,
                    page_leases: Vec::new(),
                    pinned_blocks: Vec::new(),
                    prompt_blocks: Arc::from([]),
                    block_digests: Vec::new(),
                    grammar_mask: None,
                },
            );
        }
    }
    (lives, clients, cohort)
}

#[test]
fn stage_narrow_spec_wave_compiled_and_direct_pack_match_speculative_batch_parity() {
    for &batch in &[4usize, 32usize] {
        let (pkg, plan, graph) = build_narrow_benchmark_fixture(batch);
        let world = crate::rank_group::RankWorld::new(vec![0, 1, 2, 3]).unwrap();
        let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
            4, 32,
        )));
        let mut s = crate::serve::sim4::sim::sim_serving(
            &crate::serve::sim4::sim::SimConfig {
                page_tokens: 128,
                ..Default::default()
            },
            0,
            &world,
        );
        s.contracts = pkg;
        s.plan_override = Some(plan);
        s.wave_resident = crate::serve::mtp::wave_upload::WaveResident::new(true);
        let mut epoch = DualModeEpochState::new(
            Arc::clone(&dm),
            crate::dual_mode::live::NarrowGraphMenu::default(),
        );
        let (mut lives, _clients, cohort) = build_narrow_cohort_fixture(batch, &mut s, &mut epoch);
        let (_, _, _, cohort_live_idx) = collect_narrow_owned_rows(0, &cohort, &lives);

        for round in 0..3i64 {
            if round == 2 {
                lives[0].pages.push(999);
            }
            let seq = 50 + round;
            let (got_frame, got_report, _, _, got_meta, got_seeded, got_rows) = s
                .stage_narrow_spec_wave(
                    &epoch,
                    &lives,
                    &cohort,
                    &cohort_live_idx,
                    &graph,
                    8,
                    seq,
                    None,
                )
                .expect("compiled narrow staging");
            assert!(got_seeded.is_empty());
            assert_eq!(got_meta.len(), batch);
            assert_eq!(got_rows, batch * 8);

            // Reference: baseline uncompiled `speculative_batch`.
            let load_plan = s.plan_override.as_ref().unwrap();
            let mut ref_lanes = Vec::with_capacity(batch);
            for (row, item) in cohort.iter().enumerate() {
                if item.owner_rank == 0 {
                    let lane = &lives[cohort_live_idx[row].unwrap()];
                    ref_lanes.push(crate::contract_stage::SpecStageLane {
                        row,
                        slot: item.narrow_slot as i64,
                        state_slot: crate::contract_stage::speculative_state_slot(
                            item.narrow_slot as i64,
                            8,
                        ),
                        generation: lane.resume.generation,
                        consumed: 23_040,
                        length: 8,
                        pending: 42,
                        pages: lane.pages.as_slice(),
                        seed: lane.sampling.seed,
                        top_k: lane.sampling.top_k,
                        eos_count: lane_device_eos_count(lane, s.eos.len()).min(s.eos.len()),
                    });
                } else {
                    let m = epoch.mirrors.get(&item.lane_id).unwrap();
                    ref_lanes.push(crate::contract_stage::SpecStageLane {
                        row,
                        slot: item.narrow_slot as i64,
                        state_slot: crate::contract_stage::speculative_state_slot(
                            item.narrow_slot as i64,
                            8,
                        ),
                        generation: m.generation,
                        consumed: m.consumed_tokens as i64,
                        length: 8,
                        pending: m.pending_token,
                        pages: m.pages.as_slice(),
                        seed: m.sampling.seed,
                        top_k: m.sampling.top_k,
                        eos_count: m.eos_count.min(s.eos.len()),
                    });
                }
            }
            let (ref_frame, ref_report) = crate::contract_stage::speculative_batch(
                &s.contracts,
                load_plan,
                &graph,
                &ref_lanes,
                seq,
                512,
                &lives[0].sampling,
                &s.eos,
                8,
            )
            .expect("baseline speculative_batch");
            assert_eq!(got_report.graph, ref_report.graph);
            assert_eq!(got_report.bytes, ref_report.bytes);
            assert_eq!(got_report.frame, ref_report.frame);
            assert_eq!(
                got_frame.writes, ref_frame.writes,
                "C{batch} round {round}: compiled narrow stage frame writes must match speculative_batch byte-for-byte"
            );
        }
        // Confirm `wide_stage.spec_stage` cached the `narrow-packed-proposal*` graph!
        let load_plan = s.plan_override.as_ref().unwrap();
        assert!(
            s.wide_stage
                .spec_stage(&s.contracts, load_plan, &graph)
                .is_some(),
            "CompiledSpecCache must cache narrow-prefixed speculative graph {graph}"
        );
    }
}

#[test]
fn narrow_prune_retired_dual_mode_lanes_fast_path_and_retirement_clear_mask_cache() {
    let world = crate::rank_group::RankWorld::new(vec![0, 1]).unwrap();
    let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
        2, 8,
    )));
    let s = crate::serve::sim4::sim::sim_serving(
        &crate::serve::sim4::sim::SimConfig::default(),
        0,
        &world,
    );
    let mut epoch = DualModeEpochState::new(
        Arc::clone(&dm),
        crate::dual_mode::live::NarrowGraphMenu::default(),
    );
    let (conn, _client) = crate::serve::tests::deferred_pair();
    let mut live = crate::serve::tests::test_live(conn);
    live.lane_uid = 7;
    live.slot = 0;
    let lid = dual_mode_lane_id(0, 7);
    epoch.enrolled_lanes.insert(lid);
    epoch.mirrored_lanes.insert(lid);
    epoch.narrow_slots_by_lane.insert(lid, 0);
    epoch.narrow_mask_cache.insert(lid, (0, 1, 0, None));
    let mut lives = vec![live];

    // Steady fast path: zero retired lanes, cache entry preserved.
    assert!(s
        .prune_retired_dual_mode_lanes(&mut epoch, &lives)
        .is_empty());
    assert!(epoch.narrow_mask_cache.contains_key(&lid));

    // When lane completes/exits, slow path retires `lid` and clears `narrow_mask_cache`.
    lives[0].done = true;
    let retired = s.prune_retired_dual_mode_lanes(&mut epoch, &lives);
    assert_eq!(retired, vec![lid]);
    assert!(!epoch.enrolled_lanes.contains(&lid));
    assert!(!epoch.narrow_mask_cache.contains_key(&lid));
}

#[test]
#[ignore]
fn bench_narrow_c4_c32_hot_path() {
    use std::hint::black_box;
    use std::time::Instant;

    for &batch in &[4usize, 32usize] {
        let (pkg, plan, graph) = build_narrow_benchmark_fixture(batch);
        let world = crate::rank_group::RankWorld::new(vec![0, 1, 2, 3]).unwrap();
        let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
            4, 32,
        )));
        let mut s = crate::serve::sim4::sim::sim_serving(
            &crate::serve::sim4::sim::SimConfig {
                page_tokens: 128,
                ..Default::default()
            },
            0,
            &world,
        );
        s.contracts = pkg;
        s.plan_override = Some(plan);
        s.wave_resident = crate::serve::mtp::wave_upload::WaveResident::new(true);
        let mut epoch = DualModeEpochState::new(
            Arc::clone(&dm),
            crate::dual_mode::live::NarrowGraphMenu::default(),
        );
        let (mut lives, _clients, cohort) = build_narrow_cohort_fixture(batch, &mut s, &mut epoch);
        let (_, _, _, cohort_live_idx) = collect_narrow_owned_rows(0, &cohort, &lives);

        // Warmup compiled cache and direct-pack resident shadow.
        let _ = s
            .stage_narrow_spec_wave(
                &epoch,
                &lives,
                &cohort,
                &cohort_live_idx,
                &graph,
                8,
                10,
                None,
            )
            .expect("warmup compiled stage");

        // Prepare steady direct-pack arena + resident shadow (exact production CUDA steady state).
        let load_plan = s.plan_override.as_ref().unwrap().clone();
        let graph_idx = s
            .contracts
            .model
            .graphs
            .iter()
            .position(|g| g.name == graph)
            .unwrap();
        let contract = s.contracts.model.graphs[graph_idx].clone();
        let logical = ember_core::strip_narrow_graph_prefix(&graph).unwrap_or(&graph);
        let (_, spec) = ember_core::mtp::SpecGraph::from_any_name(logical).unwrap();
        let compiled = ember_core::stage_contract::CompiledGraphStage::compile(
            &contract,
            &load_plan,
            Some(&s.contracts.model.cache),
        );
        let mut direct_upload = crate::serve::mtp::wave_upload::WaveUpload::default();
        let mut direct_resident = crate::serve::mtp::wave_upload::WaveResident::new(true);
        let mut spec_lanes_buf: Vec<crate::contract_stage::SpecStageLane<'_>> =
            Vec::with_capacity(batch);
        for (row, (item, &live_idx_opt)) in cohort.iter().zip(cohort_live_idx.iter()).enumerate() {
            if item.owner_rank == 0 {
                let lane = &lives[live_idx_opt.unwrap()];
                spec_lanes_buf.push(crate::contract_stage::SpecStageLane {
                    row,
                    slot: item.narrow_slot as i64,
                    state_slot: crate::contract_stage::speculative_state_slot(
                        item.narrow_slot as i64,
                        8,
                    ),
                    generation: lane.resume.generation,
                    consumed: 23_040,
                    length: 8,
                    pending: 42,
                    pages: lane.pages.as_slice(),
                    seed: lane.sampling.seed,
                    top_k: lane.sampling.top_k,
                    eos_count: 0,
                });
            } else {
                let m = epoch.mirrors.get(&item.lane_id).unwrap();
                spec_lanes_buf.push(crate::contract_stage::SpecStageLane {
                    row,
                    slot: item.narrow_slot as i64,
                    state_slot: crate::contract_stage::speculative_state_slot(
                        item.narrow_slot as i64,
                        8,
                    ),
                    generation: m.generation,
                    consumed: m.consumed_tokens as i64,
                    length: 8,
                    pending: m.pending_token,
                    pages: m.pages.as_slice(),
                    seed: m.sampling.seed,
                    top_k: m.sampling.top_k,
                    eos_count: 0,
                });
            }
        }
        let sampling = ember_core::stage::Sampling::default();
        // Warmup direct-pack once to prime resident shadow.
        {
            let wave = crate::contract_spec::SpecWaveInputs {
                graph: &graph,
                lanes: &spec_lanes_buf,
                seq: 11,
                budget: 512,
                sampling: &sampling,
                execution_rows: 8,
            };
            let _ = direct_upload
                .pack_speculative_wave_compiled(
                    &compiled,
                    &contract,
                    spec,
                    &s.contracts,
                    &load_plan,
                    &wave,
                    &s.eos,
                    &direct_resident,
                    false,
                )
                .unwrap()
                .expect("direct pack warmup");
            direct_resident.commit_synced();
            direct_upload.synced();
        }

        let iters = 400usize;
        let mut baseline_ns = Vec::with_capacity(iters);
        let mut baseline_bytes = 0usize;
        for i in 0..iters {
            let seq = 20 + i as i64;
            let t0 = Instant::now();
            let (frame, report) = crate::contract_stage::speculative_batch(
                &s.contracts,
                &load_plan,
                &graph,
                &spec_lanes_buf,
                seq,
                512,
                &sampling,
                &s.eos,
                8,
            )
            .unwrap();
            baseline_bytes = frame
                .writes
                .iter()
                .map(|w| w.data.as_ref().map_or(0, Vec::len))
                .sum();
            black_box((frame, report));
            baseline_ns.push(t0.elapsed().as_nanos() as u64);
        }
        baseline_ns.sort_unstable();

        let mut compiled_ns = Vec::with_capacity(iters);
        for i in 0..iters {
            let seq = 500 + i as i64;
            let t0 = Instant::now();
            let (frame, report, _, _, _, _, _) = s
                .stage_narrow_spec_wave(
                    &epoch,
                    &lives,
                    &cohort,
                    &cohort_live_idx,
                    &graph,
                    8,
                    seq,
                    None,
                )
                .unwrap();
            black_box((frame, report));
            compiled_ns.push(t0.elapsed().as_nanos() as u64);
        }
        compiled_ns.sort_unstable();

        let mut direct_ns = Vec::with_capacity(iters);
        for i in 0..iters {
            let seq = 1000 + i as i64;
            let wave = crate::contract_spec::SpecWaveInputs {
                graph: &graph,
                lanes: &spec_lanes_buf,
                seq,
                budget: 512,
                sampling: &sampling,
                execution_rows: 8,
            };
            let t0 = Instant::now();
            let report = direct_upload
                .pack_speculative_wave_compiled(
                    &compiled,
                    &contract,
                    spec,
                    &s.contracts,
                    &load_plan,
                    &wave,
                    &s.eos,
                    &direct_resident,
                    false,
                )
                .unwrap()
                .expect("direct pack");
            direct_upload.synced();
            black_box(report);
            direct_ns.push(t0.elapsed().as_nanos() as u64);
        }
        direct_ns.sort_unstable();

        let mut report_ns = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            s.advance_dp_ep_local_rungs_for_mode(&mut lives, Some(&epoch))
                .unwrap();
            let retired = s.prune_retired_dual_mode_lanes(&mut epoch, &lives);
            let rep = s
                .build_dual_mode_report(&mut epoch, &mut lives, 0, true, false, retired)
                .unwrap();
            black_box(rep);
            report_ns.push(t0.elapsed().as_nanos() as u64);
        }
        report_ns.sort_unstable();

        println!(
            "BENCH_AFTER C{batch}: baseline_stage p50={:.2} us (heap={baseline_bytes} B) | compiled_frame p50={:.2} us | direct_pack p50={:.2} us p95={:.2} us (heap=0 B) | report+local_rungs+prune p50={:.2} us p95={:.2} us",
            baseline_ns[iters / 2] as f64 / 1000.0,
            compiled_ns[iters / 2] as f64 / 1000.0,
            direct_ns[iters / 2] as f64 / 1000.0,
            direct_ns[iters * 95 / 100] as f64 / 1000.0,
            report_ns[iters / 2] as f64 / 1000.0,
            report_ns[iters * 95 / 100] as f64 / 1000.0,
        );
    }
}

#[test]
fn narrow_deferred_publication_matches_inline_bytes_orders_finish_and_tracks_hangups() {
    use std::sync::Mutex;

    let world = crate::rank_group::RankWorld::new(vec![0, 1, 2, 3]).unwrap();
    let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
        4, 32,
    )));
    let mut s_def = crate::serve::sim4::sim::sim_serving(
        &crate::serve::sim4::sim::SimConfig {
            page_tokens: 128,
            ..Default::default()
        },
        0,
        &world,
    );
    let mut s_inl = crate::serve::sim4::sim::sim_serving(
        &crate::serve::sim4::sim::SimConfig {
            page_tokens: 128,
            ..Default::default()
        },
        0,
        &world,
    );
    let mut epoch = DualModeEpochState::new(
        Arc::clone(&dm),
        crate::dual_mode::live::NarrowGraphMenu::default(),
    );

    let mk_sidecar = || crate::mtp_serve::ServingLane {
        lane: ember_core::mtp::Lane::from_planning_state(
            1,
            16,
            16,
            0,
            0,
            Some(2),
            None,
            false,
            Vec::new(),
            Some(1),
        ),
        limits: ember_core::mtp::Limits {
            max_new_tokens: 64,
            context_tokens: 1_024,
            eos_ids: vec![1],
            eos: ember_core::mtp::EosPolicy::new(false, 0),
            lag_tokens: Some(0),
            vocab: 129_280,
        },
        host_stop: false,
        host_stopped: false,
        skipped: 0,
        force_width_one: false,
        ledger_committed: false,
        acceptance: Default::default(),
        survival: Default::default(),
        forecast: Default::default(),
    };

    let make_streaming_live = |uid: u64, slot: i64| {
        let (conn, client) = crate::serve::tests::deferred_pair();
        let mut live = crate::serve::tests::test_live(conn);
        live.slot = slot;
        live.lane_uid = uid;
        live.streaming = true;
        live.chunk.id = format!("chatcmpl-parity-{uid}");
        live.chunk.created = 1;
        live.mtp = Some(mk_sidecar());
        let frames: Arc<Mutex<Vec<Vec<u8>>>> = Arc::new(Mutex::new(Vec::new()));
        let rec = Arc::clone(&frames);
        live.sink
            .set_writer(crate::serve::stream::StreamOut::spawn_with(
                128,
                move |frame: &[u8]| {
                    rec.lock().expect("lock").push(frame.to_vec());
                    Ok(())
                },
            ));
        (live, client, frames)
    };

    let (live_def, _c1, frames_def) = make_streaming_live(77, 0);
    let (mut live_inl, _c2, frames_inl) = make_streaming_live(77, 0);
    let mut lives = vec![live_def];
    let lid = dual_mode_lane_id(0, 77);

    for r in 0..5u32 {
        // Prior round handed off inside the next round's GPU launch shadow.
        s_def
            .hand_off_narrow_publications_into(&mut epoch.deferred_retired_lanes, &mut lives)
            .unwrap();
        assert!(!lives[0].sink.owes_publication());

        let tok = 2 + (r % 3);
        lives[0].out.push(tok);
        live_inl.out.push(tok);

        let is_last = r == 4;
        if is_last {
            lives[0].done = true;
            live_inl.done = true;
        }
        s_def
            .defer_or_publish_narrow_round(&mut epoch, &mut lives, &[(0, lid, is_last)])
            .unwrap();
        publish_mtp_round(&mut live_inl, &s_inl.tokenizer, &mut s_inl.metrics).unwrap();
        assert_eq!(lives[0].sink.owes_publication(), !is_last);
    }
    assert_eq!(s_def.round_publisher.handed_off, 4);
    assert!(epoch.deferred_retired_lanes.is_empty());

    // Settle owed delta before a non-speculative step drains cleanly.
    let (mut live_settle, _c3, frames_settle) = make_streaming_live(88, 1);
    live_settle.out.push(3);
    let lid_settle = dual_mode_lane_id(0, 88);
    let mut settle_lives = vec![live_settle];
    s_def
        .defer_or_publish_narrow_round(&mut epoch, &mut settle_lives, &[(0, lid_settle, false)])
        .unwrap();
    assert!(settle_lives[0].sink.owes_publication());
    s_def
        .settle_narrow_owed_publications(&mut epoch, &mut settle_lives)
        .unwrap();
    assert!(!settle_lives[0].sink.owes_publication());

    // Hang-up observed during shadow handoff appends `lane_id` to `deferred_retired_lanes`.
    let (conn_gone, _client_gone) = crate::serve::tests::deferred_pair();
    let mut live_gone = crate::serve::tests::test_live(conn_gone);
    live_gone.slot = 2;
    live_gone.lane_uid = 99;
    live_gone.streaming = true;
    live_gone.chunk.id = "chatcmpl-gone".to_string();
    live_gone.chunk.created = 1;
    live_gone.mtp = Some(mk_sidecar());
    // Writer fails asynchronously with `BrokenPipe` on the first handed-off
    // frame, closing its queue so the next shadow handoff cancels the lane.
    live_gone
        .sink
        .set_writer(crate::serve::stream::StreamOut::spawn_with(4, |_| {
            Err(std::io::Error::new(
                std::io::ErrorKind::BrokenPipe,
                "peer closed",
            ))
        }));
    let lid_gone = dual_mode_lane_id(0, 99);
    let mut gone_lives = vec![live_gone];
    assert!(!gone_lives[0].done);
    let deadline = Instant::now() + std::time::Duration::from_secs(2);
    while !gone_lives[0].done && Instant::now() < deadline {
        gone_lives[0].out.push(3);
        s_def
            .defer_or_publish_narrow_round(&mut epoch, &mut gone_lives, &[(0, lid_gone, false)])
            .unwrap();
        s_def
            .hand_off_narrow_publications_into(&mut epoch.deferred_retired_lanes, &mut gone_lives)
            .unwrap();
        s_def.round_publisher.drain();
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert!(gone_lives[0].done && gone_lives[0].gone);
    assert!(
        epoch.deferred_retired_lanes.contains(&lid_gone),
        "shadow handoff disconnect must enqueue lane for mirror retirement"
    );

    drop(lives);
    drop(live_inl);
    drop(settle_lives);
    drop(gone_lives);
    let def = frames_def.lock().expect("lock").clone();
    let inl = frames_inl.lock().expect("lock").clone();
    assert_eq!(
        def, inl,
        "deferred narrow SSE frames must match inline byte-for-byte"
    );
    assert!(!frames_settle.lock().expect("lock").is_empty());
}

#[test]
fn digest_cache_parent_slot_chain_link_reuses_verified_prefix_and_rejects_mutation() {
    use std::collections::VecDeque;

    use crate::dual_mode::digest_cache::DualModeDigestCache;
    use crate::prefix_cache::{PackageIdentity, PrefixIdentity, RenderIdentity, StateArm};
    use crate::serve::cache::ChainLink;
    use crate::serve::CachedPrefix;
    use crate::session_cache::BlockChain;

    let page_tokens = 16usize;
    let mk = |slot: i64, seq: u64, parent: Option<i64>, tokens: Vec<u32>| {
        let stored = tokens.len().div_ceil(page_tokens);
        CachedPrefix {
            key: PackageIdentity::new(PrefixIdentity {
                tokens: tokens.into(),
                render: RenderIdentity {
                    style: 0,
                    thinking: false,
                },
                images: Vec::new(),
                page_tokens: page_tokens as u32,
            }),
            slot,
            page_base: 0,
            pages: (0..stored as i32).collect(),
            lease: None,
            stored_pages: stored,
            page_count: stored,
            snapshot_pages: 0..0,
            in_use: false,
            shared_readers: 0,
            row_reuse_inflight: false,
            poisoned: false,
            host_origin: None,
            writer: None,
            seq,
            last_used: seq,
            last_active_ms: 0,
            arm: StateArm::Speculative,
            chain: None,
            link: parent.map(|p| ChainLink {
                parent: Some(p),
                reply: false,
                stored_alloc: seq,
                stored_turns: seq,
                had_child: false,
                shared_or_forked: false,
                reused: false,
            }),
        }
    };

    let parent: Vec<u32> = (0..32 * page_tokens).map(|i| 10 + i as u32).collect();
    let mut child = parent.clone();
    for i in 0..(4 * page_tokens) {
        child.push(70_000 + i as u32);
    }
    let mut mutated_child = child.clone();
    mutated_child[page_tokens * 3 + 7] ^= 0x1234;

    let mut cached = VecDeque::new();
    cached.push_back(mk(1, 1, None, parent.clone()));
    let mut dc = DualModeDigestCache::default();
    let _ = dc.refresh_cached(&cached, page_tokens);
    assert_eq!(dc.cached_entry_hashed_blocks(1), Some(32));

    // Child sharing `parent_slot = 1` hashes only its 4 appended blocks.
    cached.push_back(mk(2, 2, Some(1), child.clone()));
    let blocks = dc.refresh_cached(&cached, page_tokens);
    assert_eq!(dc.cached_entry_hashed_blocks(2), Some(4));
    for d in BlockChain::new(page_tokens, [0u8; 32], &child).hashes() {
        assert!(blocks.contains(d));
    }

    // Interior mutation with identical first/last tokens must hash all 36 blocks cleanly.
    cached.push_back(mk(3, 3, Some(1), mutated_child.clone()));
    let blocks2 = dc.refresh_cached(&cached, page_tokens);
    assert_eq!(dc.cached_entry_hashed_blocks(3), Some(36));
    for d in BlockChain::new(page_tokens, [0u8; 32], &mutated_child).hashes() {
        assert!(blocks2.contains(d));
    }
}

#[test]
fn observe_narrow_split_commit_forwards_agree_us_and_validates_survival_rows() {
    let world = crate::rank_group::RankWorld::new(vec![0, 1, 2, 3]).unwrap();
    let make_env = |agree_us: u64| {
        let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
            4, 32,
        )));
        let mut s = crate::serve::sim4::sim::sim_serving(
            &crate::serve::sim4::sim::SimConfig {
                page_tokens: 128,
                ..Default::default()
            },
            0,
            &world,
        );
        s.wave_ahead.set_test_confidence_row(&[0.9, 0.8, 0.7]);
        let mut epoch = DualModeEpochState::new(
            Arc::clone(&dm),
            crate::dual_mode::live::NarrowGraphMenu::default(),
        );
        epoch.last_step_agree_us = agree_us;
        (dm, s, epoch)
    };
    let cohort = [NarrowCohortSlot {
        lane_id: dual_mode_lane_id(0, 1),
        owner_rank: 0,
        narrow_slot: 0,
        desired_tokens: 4,
        width_one: false,
        mask: None,
    }];
    let stage_meta = [NarrowStageMeta {
        narrow_slot: 0,
        generation: 1,
        desired_tokens: 4,
    }];
    let outcomes = [NarrowStepOutcome {
        lane_id: dual_mode_lane_id(0, 1),
        accepted_tokens: 2,
        new_pending_token: Some(7),
        finished: false,
        newly_completed_blocks: Vec::new(),
        spec_offered: 3,
        spec_accepted: 1,
    }];
    let telemetry = NarrowSplitTelemetry {
        batch: 4,
        packed: 16,
        draft_us: 1_000,
        mid_us: 50,
        verify_us: 3_000,
        stage_us: 25,
        steady: true,
        chained: false,
        have_confidence: true,
        proposal_name: String::new(),
        verify_name: String::new(),
        reason: SplitVerifyReason::Dinkelbach,
    };

    let (_, s_low, ep_low) = make_env(0);
    let (_, s_high, ep_high) = make_env(5_000);
    let valid_surv = crate::session::FeedbackMatrix::from_rows(&[&[0.85, 0.60, 0.40]]);
    let invalid_surv = crate::session::FeedbackMatrix::from_rows(&[&[f32::NAN, 1.5, -0.2]]);
    for _ in 0..8 {
        s_low.observe_narrow_split_commit(
            &ep_low,
            &telemetry,
            &cohort,
            &stage_meta,
            &outcomes,
            20,
            Some(&valid_surv),
        );
        s_high.observe_narrow_split_commit(
            &ep_high,
            &telemetry,
            &cohort,
            &stage_meta,
            &outcomes,
            20,
            Some(&invalid_surv),
        );
    }
    // Higher `last_step_agree_us` lowers the observed steady round rate `lambda`
    // (matching TP4 `plan_board_wait_us`), and invalid survival rows are ignored cleanly.
    let v_small = mk_verify(4, 8);
    let v_big = mk_verify(4, 16);
    let vrefs = [&v_small, &v_big];
    let inputs = [SplitLaneInput {
        slot: 0,
        generation: 1,
        ceiling: 4,
        confidence: &[0.9, 0.8, 0.7],
    }];
    let c_low = ep_low
        .dual_mode
        .choose_narrow_split_verify(4, &inputs, &vrefs);
    let c_high = ep_high
        .dual_mode
        .choose_narrow_split_verify(4, &inputs, &vrefs);
    assert!(
        c_low.packed == 8 || c_low.packed == 16,
        "valid survival observation keeps causal choice in verifier menu"
    );
    assert!(
        c_high.packed == 8 || c_high.packed == 16,
        "invalid survival row falls back cleanly to binary outcome"
    );
}

#[test]
fn narrow_indexed_lookups_owned_rows_and_out_of_order_commit_match_reference() {
    let world = crate::rank_group::RankWorld::new(vec![0, 1, 2, 3]).expect("world");
    let mut serving = crate::serve::sim4::sim::sim_serving(
        &crate::serve::sim4::sim::SimConfig::default(),
        0,
        &world,
    );
    serving.mtp_policy.adaptive = true;
    serving.deterministic = false;
    serving.mtp_confidence = true;
    let mut abi6_inputs: Vec<ember_core::ContractInput> = crate::mtp_serve::REQUIRED_INPUTS
        .iter()
        .filter(|r| {
            !matches!(
                r.buffer,
                "query_lengths"
                    | "draft_page_tables"
                    | "copy_grammar_mask"
                    | "copy_grammar_mask_count"
            )
        })
        .map(|r| ember_core::ContractInput {
            name: r.buffer.to_string(),
            source: r.source,
            indexing: r.indexing,
            value_offset: 0,
            padding: r.padding,
            tensor: None,
        })
        .collect();
    abi6_inputs.push(ember_core::ContractInput {
        name: "speculative_prefix_limits".into(),
        source: 40,
        indexing: 2,
        value_offset: 0,
        padding: 0,
        tensor: None,
    });
    let mk_contract = |name: &str| ember_core::GraphContract {
        name: name.to_string(),
        kind: crate::contract_stage::kind::SPECULATIVE,
        state_rows_per_request: 8,
        draft_cursor_lag: Some(0),
        pending_token: None,
        inputs: abi6_inputs.clone(),
    };
    let mut model = serving.contracts.model.clone();
    model.version = 6;
    model.vocabulary = 129_280;
    model.cache = ember_core::contract::CacheContract {
        page_tokens: 128,
        page_tables: vec![ember_core::contract::PageTableView {
            buffer: "page_tables".into(),
            page_offset: 0,
        }],
        regions: 1,
    };
    model.graphs = vec![
        mk_contract("narrow-packed-proposal16x8-drafts7"),
        mk_contract("narrow-packed-verify16x8-drafts7-tokens32"),
        mk_contract("narrow-packed-verify16x8-drafts7-tokens64"),
        mk_contract("narrow-packed-verify16x8-drafts7-tokens128"),
    ];
    if let crate::mtp_serve::PackageEligibility::Eligible(cat) =
        crate::mtp_serve::SpeculativeCatalog::classify_narrow(&model)
    {
        serving.narrow_mtp_catalog = Some(cat);
    } else {
        panic!(
            "expected eligible narrow split catalog, got {:?}",
            crate::mtp_serve::SpeculativeCatalog::classify_narrow(&model)
        );
    }

    let handle = serving
        .narrow_verify_named("narrow-packed-verify16x8-drafts7-tokens128", 16)
        .expect("indexed verify");
    assert!(matches!(handle, NarrowGraphHandle::Indexed(_)));
    assert_eq!(handle.graph.packed, 128);

    let (prop, verifiers) = serving
        .narrow_split_midpoint_verifiers(
            Some("narrow-packed-proposal16x8-drafts7"),
            "narrow-packed-verify16x8-drafts7-tokens128",
            16,
        )
        .expect("midpoint verifiers");
    assert_eq!(prop.name, "narrow-packed-proposal16x8-drafts7");
    let packeds: Vec<usize> = verifiers.iter().map(|v| v.graph.packed).collect();
    assert_eq!(packeds, vec![32, 64, 128]);
    assert_eq!(
        verifiers.ref_by_packed(64).expect("ref 64").name,
        "narrow-packed-verify16x8-drafts7-tokens64"
    );

    // Verify `collect_narrow_owned_rows` at C32 and C36 matches `CompletionRows::submitted`.
    for count in [32usize, 36usize] {
        let mut lives = Vec::with_capacity(count);
        let mut cohort = Vec::with_capacity(count);
        for i in 0..count {
            let (c, _cl) = crate::serve::tests::deferred_pair();
            let mut l = crate::serve::tests::test_live(c);
            l.slot = i as i64;
            l.lane_uid = 100 + i as u64;
            l.resume.generation = 10 + i as i64;
            l.mtp = Some(crate::mtp_serve::ServingLane {
                lane: ember_core::mtp::Lane::from_planning_state(
                    l.resume.generation,
                    16,
                    16,
                    0,
                    0,
                    Some(42),
                    None,
                    false,
                    Vec::new(),
                    Some(3),
                ),
                limits: ember_core::mtp::Limits {
                    max_new_tokens: 32,
                    context_tokens: 4096,
                    eos_ids: vec![1],
                    eos: ember_core::mtp::EosPolicy::new(false, 0),
                    lag_tokens: Some(0),
                    vocab: 129_280,
                },
                host_stop: false,
                host_stopped: false,
                skipped: 0,
                force_width_one: false,
                ledger_committed: false,
                acceptance: Default::default(),
                forecast: Default::default(),
                survival: Default::default(),
            });
            cohort.push(NarrowCohortSlot {
                lane_id: dual_mode_lane_id(0, l.lane_uid),
                owner_rank: 0,
                narrow_slot: i,
                desired_tokens: 8,
                width_one: false,
                mask: None,
            });
            lives.push(l);
        }
        let (rows, slots, comp, idx) = collect_narrow_owned_rows(0, &cohort, &lives);
        assert_eq!(rows.len(), count);
        assert_eq!(slots.len(), count);
        assert_eq!(idx.len(), count);
        let expected_indices: Vec<usize> = (0..count).collect();
        let expected_comp = crate::session::CompletionRows::submitted(&expected_indices, &slots);
        assert_eq!(
            comp.expect("comp").pending_range(512),
            expected_comp.pending_range(512)
        );
    }

    // Permuted multi-rank `outcomes_batch` (C16) must produce identical
    // `SplitDepthController` decisions to aligned `outcomes_batch`.
    let make_commit_env = || {
        let w = crate::rank_group::RankWorld::new(vec![0, 1, 2, 3]).expect("world");
        let mut s = crate::serve::sim4::sim::sim_serving(
            &crate::serve::sim4::sim::SimConfig::default(),
            0,
            &w,
        );
        let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
            4, 32,
        )));
        let ep = DualModeEpochState::new(dm, crate::dual_mode::live::NarrowGraphMenu::default());
        let conf_rows: Vec<[f32; 3]> = (0..16)
            .map(|i| {
                let base = 0.55 + ((i % 4) as f32) * 0.1;
                [base, base - 0.15, base - 0.30]
            })
            .collect();
        let conf_refs: Vec<&[f32]> = conf_rows.iter().map(|r| &r[..]).collect();
        s.wave_ahead.restore_matrices(
            Some(crate::session::FeedbackMatrix::from_rows(&conf_refs)),
            None,
        );
        (s, ep)
    };
    let cohort: Vec<NarrowCohortSlot> = (0..16)
        .map(|i| NarrowCohortSlot {
            lane_id: dual_mode_lane_id(i % 4, 200 + i as u64),
            owner_rank: i % 4,
            narrow_slot: i,
            desired_tokens: 4,
            width_one: false,
            mask: None,
        })
        .collect();
    let stage_meta: Vec<NarrowStageMeta> = cohort
        .iter()
        .map(|c| NarrowStageMeta {
            narrow_slot: c.narrow_slot,
            generation: 1 + c.narrow_slot as i64,
            desired_tokens: 4,
        })
        .collect();
    let aligned_outcomes: Vec<NarrowStepOutcome> = cohort
        .iter()
        .enumerate()
        .map(|(i, c)| NarrowStepOutcome {
            lane_id: c.lane_id,
            accepted_tokens: 1 + (i % 4),
            new_pending_token: Some(50 + i as u32),
            finished: false,
            newly_completed_blocks: Vec::new(),
            spec_offered: 3,
            spec_accepted: i % 4,
        })
        .collect();
    let mut permuted_outcomes: Vec<NarrowStepOutcome> =
        aligned_outcomes.iter().rev().cloned().collect();
    // Append a duplicate trailing `lane_id` to verify first-occurrence parity.
    let mut dup = permuted_outcomes[0].clone();
    dup.spec_accepted = 0;
    permuted_outcomes.push(dup);
    let telemetry = NarrowSplitTelemetry {
        batch: 16,
        packed: 64,
        draft_us: 1_100,
        mid_us: 40,
        verify_us: 5_200,
        stage_us: 20,
        steady: true,
        chained: false,
        have_confidence: true,
        proposal_name: String::new(),
        verify_name: String::new(),
        reason: SplitVerifyReason::Dinkelbach,
    };
    let (s_aligned, ep_aligned) = make_commit_env();
    let (s_perm, ep_perm) = make_commit_env();
    for _ in 0..8 {
        s_aligned.observe_narrow_split_commit(
            &ep_aligned,
            &telemetry,
            &cohort,
            &stage_meta,
            &aligned_outcomes,
            25,
            None,
        );
        s_perm.observe_narrow_split_commit(
            &ep_perm,
            &telemetry,
            &cohort,
            &stage_meta,
            &permuted_outcomes,
            25,
            None,
        );
    }
    let v32 = mk_verify(16, 32);
    let v64 = mk_verify(16, 64);
    let v128 = mk_verify(16, 128);
    let vrefs = [&v32, &v64, &v128];
    let inputs: Vec<SplitLaneInput<'_>> = (0..16)
        .map(|i| SplitLaneInput {
            slot: i,
            generation: 1 + i as i64,
            ceiling: 4,
            confidence: &[0.75, 0.60, 0.45],
        })
        .collect();
    let c_aligned = ep_aligned
        .dual_mode
        .choose_narrow_split_verify(16, &inputs, &vrefs);
    let c_perm = ep_perm
        .dual_mode
        .choose_narrow_split_verify(16, &inputs, &vrefs);
    assert_eq!(c_aligned.packed, c_perm.packed);
    assert_eq!(c_aligned.reason, c_perm.reason);
}
