use super::*;
use crate::rank_group::{DpEpPrefillCandidate, DpEpRankAction, DpEpStepDecision, DpEpStepKind};

fn base_report(decode_lanes: usize) -> DpEpRankStepReport {
    let mut r = DpEpRankStepReport::default();
    r.continuous = true;
    r.decode_lanes = decode_lanes;
    r.decode_graph = (decode_lanes > 0).then(|| format!("decode{decode_lanes}"));
    r
}

fn single_candidate(
    graph: &str,
    tokens: usize,
    capacity: usize,
    complete: bool,
) -> DpEpPrefillCandidate {
    DpEpPrefillCandidate {
        graph: graph.to_owned(),
        tokens,
        capacity,
        native: true,
        complete,
    }
}

#[test]
fn report_size_stays_compact_under_1kib_with_qos_flags() {
    assert!(
        std::mem::size_of::<DpEpRankStepReport>() < 1024,
        "DpEpRankStepReport must stay < 1024 B, got {} B",
        std::mem::size_of::<DpEpRankStepReport>()
    );
}

#[test]
fn interactive_prefill_bypasses_low_occupancy_coalescing_and_kv_watermark_deferral() {
    let mut reports: Vec<DpEpRankStepReport> = (0..4).map(|_| base_report(4)).collect();
    // Rank 0 has a lone returning prefill while 16 fleet decode lanes are active.
    reports[0]
        .prefill_candidates
        .push(single_candidate("prefill512", 512, 512, false));
    reports[0].kv_capacity_pages = 100;
    reports[0].kv_free_pages = 5; // > 90% KV watermark (kv_tight == true)
    let elected = ElectedDpEpPrefill::Single {
        graph: "prefill512".to_owned(),
        capacity: 512,
        complete: false,
        local_live_tokens: vec![512, 0, 0, 0],
    };

    // Normal priority defers (both coalescing and KV watermark fire).
    assert!(should_defer_continuous_prefill_elected(
        &reports, &elected, 0
    ));
    assert!(should_defer_hetero_prefill(&reports, &elected, None));

    // Marking rank 0's prefill Interactive bypasses both coalescing and KV deferral immediately!
    reports[0].qos_flags = DP_EP_QOS_INTERACTIVE_PREFILL;
    assert!(
        !should_defer_continuous_prefill_elected(&reports, &elected, 0),
        "interactive prefill must bypass coalescing and KV deferral for immediate TTFT"
    );
    assert!(
        !should_defer_hetero_prefill(&reports, &elected, None),
        "interactive prefill must not be held on hetero worlds"
    );

    // Counterexample: Rank 0 is KV-tight (95%) running a non-completing Background/Normal
    // encoder while Rank 3 owns an Interactive prefill. The fleet-wide prefill-only wave
    // MUST STILL defer so Rank 0's active decoders can drain KV pages instead of being
    // pushed past its watermark by Rank 3's interactive flag!
    reports[0].qos_flags = DP_EP_QOS_BACKGROUND_ONLY_PREFILL;
    reports[3]
        .prefill_candidates
        .push(single_candidate("prefill512", 512, 512, false));
    reports[3].kv_capacity_pages = 100;
    reports[3].kv_free_pages = 80;
    reports[3].qos_flags = DP_EP_QOS_INTERACTIVE_PREFILL;
    let elected_both = ElectedDpEpPrefill::Single {
        graph: "prefill512".to_owned(),
        capacity: 512,
        complete: false,
        local_live_tokens: vec![512, 0, 0, 512],
    };
    assert!(
        should_defer_continuous_prefill_elected(&reports, &elected_both, 0),
        "unrelated interactive prefill on rank 3 must not bypass KV-watermark protection on tight rank 0"
    );
    assert!(
        should_defer_hetero_prefill(&reports, &elected_both, None),
        "hetero prefill-only wave must preserve KV-watermark deferral on tight non-interactive rank 0"
    );
}

#[test]
fn interactive_decode_tightens_non_interactive_prefill_streaks_to_one_wave() {
    let mut reports: Vec<DpEpRankStepReport> = (0..4).map(|_| base_report(4)).collect();
    for r in &mut reports[..2] {
        r.prefill_candidates
            .push(single_candidate("terminal_prefill512", 512, 512, true));
        r.prefill_streak = 1;
    }
    let elected = ElectedDpEpPrefill::Single {
        graph: "terminal_prefill512".to_owned(),
        capacity: 512,
        complete: true,
        local_live_tokens: vec![512, 512, 0, 0],
    };

    // Normal traffic (2 active prefill owners, completing graph) allows streak == 1
    // (DP_EP_MAX_PREFILL_STREAK == 2) when prefill_waited >= 2 clears coalescing.
    for r in &mut reports[..2] {
        r.prefill_waited = 2;
    }
    assert!(
        !should_defer_continuous_prefill_elected(&reports, &elected, 0),
        "baseline normal multi-owner completing prefill must allow streak=1"
    );

    // Once rank 2 owns an active interactive decoder, non-interactive prefill yields at streak=1!
    reports[2].qos_flags = DP_EP_QOS_INTERACTIVE_DECODE;
    assert!(
        should_defer_continuous_prefill_elected(&reports, &elected, 0),
        "active interactive decoder must cap non-interactive prefill-only streak to 1"
    );

    // If an interactive prefill is also waiting, interactive prefill still runs cleanly.
    reports[0].qos_flags = DP_EP_QOS_INTERACTIVE_PREFILL;
    assert!(
        !should_defer_continuous_prefill_elected(&reports, &elected, 0),
        "interactive prefill must not be blocked by sibling interactive decode streak tightening"
    );
}

#[test]
fn mixed_hetero_rank_owning_interactive_decode_yields_after_one_local_prefill() {
    let mut reports: Vec<DpEpRankStepReport> = (0..4).map(|_| base_report(4)).collect();
    reports[0]
        .prefill_candidates
        .push(single_candidate("terminal_prefill512", 512, 512, true));
    reports[0].local_prefill_streak = 1;

    let elected = ElectedDpEpPrefill::Single {
        graph: "terminal_prefill512".to_owned(),
        capacity: 512,
        complete: true,
        local_live_tokens: vec![512, 0, 0, 0],
    };
    let hetero = DpEpStepDecision {
        kind: DpEpStepKind::HeteroMain,
        generation: 0,
        world_step: 1,
        graph: "terminal_prefill512".to_owned(),
        per_rank_actions: vec![
            DpEpRankAction::Prefill("terminal_prefill512".to_owned()),
            DpEpRankAction::Decode("decode4".to_owned()),
            DpEpRankAction::Decode("decode4".to_owned()),
            DpEpRankAction::Decode("decode4".to_owned()),
        ],
        local_live_tokens: vec![512, 4, 4, 4],
        active_ranks: vec![true, true, true, true],
        fingerprint: ember_cuda::BatchFingerprint::unshaped(),
        split_midpoint_verify: None,
        hetero_parked_decode: 0,
        fleet_live_lanes: 0,
        hetero_split: None,
        cp_prefill: None,
    };

    // Baseline normal traffic allows local_prefill_streak == 1 (cap == 2).
    assert!(!should_defer_hetero_prefill(
        &reports,
        &elected,
        Some(&hetero)
    ));

    // When rank 0 owns an interactive decoder and runs non-interactive prefill,
    // it yields after 1 consecutive local prefill to protect interactive ITL!
    reports[0].qos_flags = DP_EP_QOS_INTERACTIVE_DECODE;
    assert!(
        should_defer_hetero_prefill(&reports, &elected, Some(&hetero)),
        "rank owning interactive decoder must yield after 1 local non-interactive prefill"
    );

    // Background-only prefill on rank 0 also yields after 1 local prefill under active decode.
    reports[0].qos_flags = DP_EP_QOS_BACKGROUND_ONLY_PREFILL;
    assert!(
        should_defer_hetero_prefill(&reports, &elected, Some(&hetero)),
        "background-only prefill on a mixed rank must yield after 1 wave to active decoders"
    );
}

#[test]
fn background_only_prefill_yields_after_one_wave_under_active_decode() {
    let mut reports: Vec<DpEpRankStepReport> = (0..4).map(|_| base_report(4)).collect();
    for r in &mut reports[..2] {
        r.prefill_candidates
            .push(single_candidate("terminal_prefill512", 512, 512, true));
        r.prefill_streak = 1;
        r.prefill_waited = 2;
        r.qos_flags = DP_EP_QOS_BACKGROUND_ONLY_PREFILL;
    }
    let elected = ElectedDpEpPrefill::Single {
        graph: "terminal_prefill512".to_owned(),
        capacity: 512,
        complete: true,
        local_live_tokens: vec![512, 512, 0, 0],
    };

    assert!(
        should_defer_continuous_prefill_elected(&reports, &elected, 0),
        "background-only prefill waves must yield after 1 step while decoders are active"
    );
    // If rank 1 also has a Normal prefill (clears BACKGROUND_ONLY_PREFILL on rank 1),
    // normal multi-owner cadence is restored.
    reports[1].qos_flags = 0;
    assert!(!should_defer_continuous_prefill_elected(
        &reports, &elected, 0
    ));
}

#[test]
fn cold_storm_interactive_single_preempts_starved_background_singles_and_packed_with_bounded_rescue(
) {
    // Models the Arm 1 cold-storm failure mode (`mixed_qos_storm.py`): all 4
    // ranks hold starved cold `Background` `prefill4096` chunks (`wait = 60`,
    // `prefill_bypassed = cap`) plus a starved `Background` packed cohort,
    // while Rank 0 receives one fresh `Interactive` `terminal_prefill512`
    // (`wait = 0`).
    let build_storm = |epoch_step: u64, with_packed: bool, bg_starved: bool| {
        let bg_wait = if bg_starved {
            DP_EP_PREFILL_STARVE_STEPS + 28
        } else {
            4
        };
        let bg_bypassed = if bg_starved {
            DP_EP_PREFILL_BYPASS_CAP
        } else {
            0
        };
        let mut reports: Vec<DpEpRankStepReport> = (0..4)
            .map(|_| {
                let mut r = base_report(4);
                r.ep_hetero_recv_tokens = 8_192;
                r.ep_ping_pong = true;
                r.ep_prefill_tbo_min_tokens = 1_024;
                r.prefill_epoch_step = epoch_step;
                r.prefill_bypassed = bg_bypassed;
                r.qos_flags = DP_EP_QOS_BACKGROUND_ONLY_PREFILL;
                r.prefill_candidates
                    .push(single_candidate("prefill4096", 4_096, 4_096, false));
                r.prefill_candidate_waits.push(bg_wait);
                if with_packed {
                    r.packed_prefill = Some(crate::rank_group::DpEpPackedPrefill {
                        graph: "packed_prefill2048".to_owned(),
                        batch: 4,
                        capacity: 2_048,
                        tokens: 2_048,
                    });
                    r.packed_prefill_max_wait = bg_wait;
                }
                r
            })
            .collect();
        // Rank 0 also holds a fresh Interactive `terminal_prefill512` at candidate index 1.
        reports[0].qos_flags = DP_EP_QOS_INTERACTIVE_PREFILL;
        reports[0]
            .prefill_candidates
            .push(single_candidate("terminal_prefill512", 350, 512, true));
        reports[0].prefill_candidate_waits.push(0);
        reports[0].prefill_candidate_interactive_mask = 1u64 << 1;
        reports
    };

    // On all 8 of 9 jump-ahead slots (`epoch_step % 9 != 7`), Interactive
    // `terminal_prefill512` wins immediately even against starved Background
    // `prefill4096` AND starved Background `packed_prefill2048` (and on both
    // rescue-active `2/3` and fast-slot `1/3` steps).
    for step in 0..DP_EP_INTERACTIVE_PREFILL_JUMP_PERIOD {
        if step == DP_EP_INTERACTIVE_PREFILL_RESCUE_SLOT {
            continue;
        }
        let with_packed = build_storm(step, true, true);
        let elected_with_packed =
            elect_dp_ep_prefill(&with_packed, 8_192).expect("interactive beats packed");
        assert_eq!(
            elected_with_packed.graph_name(),
            "terminal_prefill512",
            "step={step}: fresh Interactive single must preempt starved Background packed_prefill"
        );

        let singles_only = build_storm(step, false, true);
        let elected_single =
            elect_dp_ep_prefill(&singles_only, 8_192).expect("interactive beats starved single");
        assert_eq!(
            elected_single.graph_name(),
            "terminal_prefill512",
            "step={step}: fresh Interactive single must preempt starved Background prefill4096"
        );
    }

    // On the 1-in-9 rescue slot (`epoch_step % 9 == 7`, which satisfies
    // `7 % 3 == 1 != 2` so `hetero_prefill_rescue_active` is guaranteed true),
    // starved Background is rescued for provably bounded anti-starvation.
    let rescue_step = DP_EP_INTERACTIVE_PREFILL_RESCUE_SLOT;
    let rescue_packed = build_storm(rescue_step, true, true);
    assert_eq!(
        elect_dp_ep_prefill(&rescue_packed, 8_192)
            .expect("rescue packed")
            .graph_name(),
        "packed_prefill2048",
        "step={rescue_step}: 9th slot must rescue starved Background packed cohort"
    );
    let rescue_single = build_storm(rescue_step, false, true);
    assert_eq!(
        elect_dp_ep_prefill(&rescue_single, 8_192)
            .expect("rescue single")
            .graph_name(),
        "prefill4096",
        "step={rescue_step}: 9th slot must rescue starved Background single"
    );

    // On the 9th slot when Background is NOT starved, Interactive still wins!
    let unstarved_step8 = build_storm(rescue_step, true, false);
    assert_eq!(
        elect_dp_ep_prefill(&unstarved_step8, 8_192)
            .expect("unstarved interactive wins")
            .graph_name(),
        "terminal_prefill512",
        "step={rescue_step}: Interactive must still beat unstarved Background even on rescue slot"
    );
}

#[test]
fn interactive_bearing_packed_cohort_beats_starved_background_packed_and_blocks_non_interactive_rescue(
) {
    let build = |epoch_step: u64| {
        let mut reports: Vec<DpEpRankStepReport> = (0..4)
            .map(|_| {
                let mut r = base_report(4);
                r.ep_hetero_recv_tokens = 8_192;
                r.prefill_epoch_step = epoch_step;
                r
            })
            .collect();
        // Rank 0: starved Background packed cohort.
        reports[0].qos_flags = DP_EP_QOS_BACKGROUND_ONLY_PREFILL;
        reports[0].packed_prefill = Some(crate::rank_group::DpEpPackedPrefill {
            graph: "packed_prefill4096".to_owned(),
            batch: 4,
            capacity: 4_096,
            tokens: 4_096,
        });
        reports[0].packed_prefill_max_wait = DP_EP_PREFILL_STARVE_STEPS + 20;
        // Rank 1: fresh Interactive packed cohort.
        reports[1].qos_flags = DP_EP_QOS_INTERACTIVE_PREFILL;
        reports[1].packed_prefill = Some(crate::rank_group::DpEpPackedPrefill {
            graph: "terminal_packed_prefill512".to_owned(),
            batch: 2,
            capacity: 512,
            tokens: 400,
        });
        reports[1].packed_prefill_interactive_mask = 1u64;
        // Rank 2: even older starved Background single-lane prefill.
        reports[2].qos_flags = DP_EP_QOS_BACKGROUND_ONLY_PREFILL;
        reports[2]
            .prefill_candidates
            .push(single_candidate("prefill4096", 4_096, 4_096, false));
        reports[2]
            .prefill_candidate_waits
            .push(DP_EP_PREFILL_STARVE_STEPS + 40);
        reports
    };

    // Jump-ahead slot: Interactive packed cohort wins AND is not torn down by
    // the older non-interactive starved single on Rank 2.
    assert_eq!(
        elect_dp_ep_prefill(&build(0), 8_192)
            .expect("interactive packed wins")
            .graph_name(),
        "terminal_packed_prefill512"
    );
    // Rescue slot (step 7): older starved single (`wait = 72 > 52`) rescues cleanly.
    assert_eq!(
        elect_dp_ep_prefill(&build(DP_EP_INTERACTIVE_PREFILL_RESCUE_SLOT), 8_192)
            .expect("rescue slot runs starved single")
            .graph_name(),
        "prefill4096"
    );
}

#[test]
fn homogeneous_fleet_election_gives_interactive_single_bounded_jump_ahead_over_starved_background()
{
    let build = |epoch_step: u64, with_packed: bool| {
        let mut reports: Vec<DpEpRankStepReport> = (0..4)
            .map(|_| {
                let mut r = base_report(0);
                r.prefill_epoch_step = epoch_step;
                r.prefill_bypassed = DP_EP_PREFILL_BYPASS_CAP;
                r.qos_flags = DP_EP_QOS_BACKGROUND_ONLY_PREFILL;
                r.prefill_candidates
                    .push(single_candidate("prefill4096", 4_096, 4_096, false));
                r.prefill_candidate_waits
                    .push(DP_EP_PREFILL_STARVE_STEPS + 20);
                if with_packed {
                    r.packed_prefill = Some(crate::rank_group::DpEpPackedPrefill {
                        graph: "packed_prefill2048".to_owned(),
                        batch: 4,
                        capacity: 2_048,
                        tokens: 2_048,
                    });
                    r.packed_prefill_max_wait = DP_EP_PREFILL_STARVE_STEPS + 20;
                }
                r
            })
            .collect();
        reports[0].qos_flags = DP_EP_QOS_INTERACTIVE_PREFILL;
        reports[0]
            .prefill_candidates
            .push(single_candidate("terminal_prefill512", 300, 512, true));
        reports[0].prefill_candidate_waits.push(0);
        reports[0].prefill_candidate_interactive_mask = 1u64 << 1;
        reports
    };

    assert_eq!(
        elect_dp_ep_prefill(&build(0, false), 0)
            .expect("homo interactive single")
            .graph_name(),
        "terminal_prefill512"
    );
    assert_eq!(
        elect_dp_ep_prefill(&build(0, true), 0)
            .expect("homo interactive preempts packed")
            .graph_name(),
        "terminal_prefill512"
    );
    let rescue_step = DP_EP_INTERACTIVE_PREFILL_RESCUE_SLOT;
    assert_eq!(
        elect_dp_ep_prefill(&build(rescue_step, false), 0)
            .expect("homo rescue single")
            .graph_name(),
        "prefill4096"
    );
    assert_eq!(
        elect_dp_ep_prefill(&build(rescue_step, true), 0)
            .expect("homo rescue packed")
            .graph_name(),
        "packed_prefill2048"
    );
}

#[test]
fn hetero_decide_locks_interactive_trigger_and_prioritizes_interactive_siblings_under_tight_budget()
{
    // Tight `ep_hetero_recv_tokens = 900`: fits ONLY two 400-token single-strip
    // `terminal_prefill512` ranks plus two 4-lane decoding siblings (`808 <= 900`).
    // - Rank 0: fresh Interactive `terminal_prefill512` (400 tok, wait=0)
    // - Rank 1: starved Background `terminal_prefill512` (400 tok, wait=60) + decode
    // - Rank 2: starved Background `terminal_prefill512` (400 tok, wait=65) + decode
    // - Rank 3: fresh Interactive `terminal_prefill512` (400 tok, wait=0) + decode
    let mut reports: Vec<DpEpRankStepReport> = (0..4)
        .map(|rank| {
            let mut r = base_report(4);
            r.ep_hetero_recv_tokens = 900;
            r.ep_max_local_tokens = 512;
            r.prefill_epoch_step = 0; // jump-ahead slot
            r.prefill_candidates
                .push(single_candidate("terminal_prefill512", 400, 512, true));
            if rank == 0 || rank == 3 {
                r.prefill_candidate_waits.push(0);
                r.prefill_candidate_interactive_mask = 1u64;
                r.qos_flags = DP_EP_QOS_INTERACTIVE_PREFILL;
            } else {
                r.prefill_candidate_waits
                    .push(DP_EP_PREFILL_STARVE_STEPS + 28 + rank as u32);
                r.qos_flags = DP_EP_QOS_BACKGROUND_ONLY_PREFILL;
            }
            r
        })
        .collect();

    let decision = crate::rank_group::decide_dp_ep_step(&reports);
    assert_eq!(decision.kind, DpEpStepKind::HeteroMain);
    assert_eq!(
        decision.per_rank_actions[0],
        DpEpRankAction::Prefill("terminal_prefill512".to_owned()),
        "Interactive rank 0 must win locked trigger_rank over starved Background rank 2"
    );
    assert_eq!(
        decision.per_rank_actions[3],
        DpEpRankAction::Prefill("terminal_prefill512".to_owned()),
        "Interactive sibling rank 3 must win remaining strip budget ahead of starved Background rank 1/2"
    );
    assert_eq!(
        decision.per_rank_actions[1],
        DpEpRankAction::Decode("decode4".to_owned())
    );
    assert_eq!(
        decision.per_rank_actions[2],
        DpEpRankAction::Decode("decode4".to_owned())
    );

    // On the 1-in-9 rescue slot (`epoch_step = 7`), starved Background ranks 2 & 1
    // win the tight strip budget while Interactive ranks 0 & 3 cleanly overlap decode.
    for r in &mut reports {
        r.prefill_epoch_step = DP_EP_INTERACTIVE_PREFILL_RESCUE_SLOT;
    }
    let rescue = crate::rank_group::decide_dp_ep_step(&reports);
    assert_eq!(rescue.kind, DpEpStepKind::HeteroMain);
    assert_eq!(
        rescue.per_rank_actions[2],
        DpEpRankAction::Prefill("terminal_prefill512".to_owned()),
        "rescue slot must schedule oldest starved Background rank 2"
    );
    assert_eq!(
        rescue.per_rank_actions[1],
        DpEpRankAction::Prefill("terminal_prefill512".to_owned()),
        "rescue slot must schedule second starved Background rank 1"
    );
}

#[test]
fn coexec_prefill_uses_per_candidate_interactive_mask_and_honors_pass1b_preemption_and_rescue() {
    // Exercises both `try_decide_coexec_prefill_with_stall` invariants:
    // 1. Trigger selection must gate `interactive_jump` strictly on
    //    `coexec_prefill_candidate_interactive_mask`, never leaking rank-level
    //    `DP_EP_QOS_INTERACTIVE_PREFILL` onto a starved Background coexec
    //    candidate on the same rank.
    // 2. Pass 1b sibling fill must allow an Interactive single-lane prefill to
    //    preempt a non-interactive PackedPrefill on jump-ahead waves (`8/9`)
    //    while honoring `(a_starved, a_starved_wait)` rescue over fresh
    //    Interactive on the 1-in-9 rescue slot (`7 mod 9`).
    let build = |epoch_step: u64, sibling_with_packed: bool| {
        let mut reports: Vec<DpEpRankStepReport> = (0..4)
            .map(|rank| {
                let mut r = base_report(if rank >= 2 { 4 } else { 0 });
                r.ep_hetero_recv_tokens = 2_048;
                r.ep_max_local_tokens = 512;
                r.ep_coexec_prefill_max_tokens = 512;
                r.prefill_epoch_step = epoch_step;
                r.zero_live_encoder_graph = Some(std::sync::Arc::from("prefill128"));
                r.zero_live_full_main_graph = Some(std::sync::Arc::from("decode1"));
                r
            })
            .collect();

        // Rank 0 (`was_enc_owner` via `prefill4096`): holds BOTH a starved
        // Background `coexec_prefill256` (idx 0, wait=60) and a fresh
        // Interactive `coexec_terminal_prefill512` (idx 1, wait=0).
        reports[0].qos_flags = DP_EP_QOS_INTERACTIVE_PREFILL;
        reports[0]
            .prefill_candidates
            .push(single_candidate("prefill4096", 4_096, 4_096, false));
        reports[0]
            .prefill_candidate_waits
            .push(DP_EP_PREFILL_STARVE_STEPS + 28);
        reports[0].coexec_prefill_candidates.push(single_candidate(
            "coexec_prefill256",
            256,
            256,
            true,
        ));
        reports[0]
            .coexec_prefill_candidate_waits
            .push(DP_EP_PREFILL_STARVE_STEPS + 28);
        reports[0].coexec_prefill_candidate_kv_contexts.push(256);
        reports[0].coexec_prefill_candidates.push(single_candidate(
            "coexec_terminal_prefill512",
            400,
            512,
            true,
        ));
        reports[0].coexec_prefill_candidate_waits.push(0);
        reports[0].coexec_prefill_candidate_kv_contexts.push(400);
        reports[0].coexec_prefill_candidate_interactive_mask = 1u64 << 1;

        // Rank 1 (Pass 1b prefill-only sibling): holds either a non-interactive
        // `terminal_packed_prefill512` + fresh Interactive `terminal_prefill512`,
        // or a starved Background `terminal_prefill256` + fresh Interactive `terminal_prefill512`.
        reports[1].qos_flags = DP_EP_QOS_INTERACTIVE_PREFILL;
        reports[1]
            .prefill_candidates
            .push(single_candidate("terminal_prefill256", 200, 256, true));
        reports[1]
            .prefill_candidate_waits
            .push(DP_EP_PREFILL_STARVE_STEPS + 28);
        reports[1]
            .prefill_candidates
            .push(single_candidate("terminal_prefill512", 350, 512, true));
        reports[1].prefill_candidate_waits.push(0);
        reports[1].prefill_candidate_interactive_mask = 1u64 << 1;
        if sibling_with_packed {
            reports[1].packed_prefill = Some(crate::rank_group::DpEpPackedPrefill {
                graph: "terminal_packed_prefill512".to_owned(),
                batch: 2,
                capacity: 512,
                tokens: 450,
            });
            reports[1].packed_prefill_max_wait = DP_EP_PREFILL_STARVE_STEPS + 28;
        }
        reports
    };

    // Jump-ahead slot (`step = 0`) with sibling non-interactive packed offer:
    // - Rank 0 must pick Interactive `coexec_terminal_prefill512` (not starved
    //   Background `coexec_prefill256` on the same rank).
    // - Rank 1 (Pass 1b) must let Interactive `terminal_prefill512` preempt
    //   non-interactive `terminal_packed_prefill512`.
    let jump_packed = build(0, true);
    let strip_policy = crate::rank_group::dp_ep_prefill::EpStripPolicy::from_reports(&jump_packed);
    let (_, d_jump_packed) =
        crate::rank_group::dp_ep_prefill::try_decide_coexec_prefill_with_stall(
            &jump_packed,
            &[4_096, 0, 0, 0],
            1,
            1,
            2_048,
            strip_policy,
            None,
        )
        .expect("coexec jump decision");
    let d_jump_packed = d_jump_packed.expect("hetero coexec decision");
    assert_eq!(
        d_jump_packed.per_rank_actions[0],
        DpEpRankAction::Prefill("coexec_terminal_prefill512".to_owned()),
        "Rank 0 must choose Interactive coexec candidate (bit 1), not starved Background coexec_prefill256 (bit 0)"
    );
    assert_eq!(
        d_jump_packed.per_rank_actions[1],
        DpEpRankAction::Prefill("terminal_prefill512".to_owned()),
        "Pass 1b sibling must let Interactive single preempt non-interactive PackedPrefill on jump-ahead slot"
    );

    // Rescue slot (`step = 7`) without sibling packed offer:
    // - Rank 0 must rescue starved Background `coexec_prefill256`.
    // - Rank 1 (Pass 1b) must rescue starved Background `terminal_prefill256`
    //   ahead of fresh Interactive `terminal_prefill512`.
    let rescue_singles = build(DP_EP_INTERACTIVE_PREFILL_RESCUE_SLOT, false);
    let (_, d_rescue_singles) =
        crate::rank_group::dp_ep_prefill::try_decide_coexec_prefill_with_stall(
            &rescue_singles,
            &[4_096, 0, 0, 0],
            1,
            2,
            2_048,
            strip_policy,
            None,
        )
        .expect("coexec rescue decision");
    let d_rescue_singles = d_rescue_singles.expect("hetero coexec rescue decision");
    assert_eq!(
        d_rescue_singles.per_rank_actions[0],
        DpEpRankAction::Prefill("coexec_prefill256".to_owned()),
        "rescue slot must rescue starved Background coexec_prefill256 on Rank 0"
    );
    assert_eq!(
        d_rescue_singles.per_rank_actions[1],
        DpEpRankAction::Prefill("terminal_prefill256".to_owned()),
        "rescue slot must rescue starved Background terminal_prefill256 ahead of fresh Interactive in Pass 1b"
    );

    // Rescue slot (`step = 7`) WITH sibling packed offer: Pass 1b keeps
    // non-interactive PackedPrefill when `allow_interactive_jump == false`.
    let rescue_packed = build(DP_EP_INTERACTIVE_PREFILL_RESCUE_SLOT, true);
    let (_, d_rescue_packed) =
        crate::rank_group::dp_ep_prefill::try_decide_coexec_prefill_with_stall(
            &rescue_packed,
            &[4_096, 0, 0, 0],
            1,
            3,
            2_048,
            strip_policy,
            None,
        )
        .expect("coexec rescue packed decision");
    let d_rescue_packed = d_rescue_packed.expect("hetero coexec rescue packed decision");
    assert_eq!(
        d_rescue_packed.per_rank_actions[1],
        DpEpRankAction::PackedPrefill("terminal_packed_prefill512".to_owned()),
        "rescue slot must not preempt sibling PackedPrefill with fresh Interactive single"
    );
}

#[test]
fn homogeneous_interactive_packed_rescues_starved_non_interactive_single_on_rescue_slot() {
    // Regression for `rv11840`: on homogeneous continuous DP-EP (`hetero_cap == 0`),
    // an Interactive packed cohort (both sole-trigger fast path and multi-shape
    // path) must win on jump-ahead slots (`8/9`) and still beat unstarved
    // non-interactive singles on the rescue slot (`7 mod 9`), while rescuing a
    // wait-starved OR bypass-starved non-interactive single on step `7 mod 9`.
    let build = |epoch_step: u64, second_packed: bool, single_wait: u32, single_bypassed: usize| {
        let mut reports: Vec<DpEpRankStepReport> = (0..4)
            .map(|_| {
                let mut r = base_report(0);
                r.prefill_epoch_step = epoch_step;
                r
            })
            .collect();
        // Rank 0: fresh Interactive packed trigger.
        reports[0].qos_flags = DP_EP_QOS_INTERACTIVE_PREFILL;
        reports[0].packed_prefill = Some(crate::rank_group::DpEpPackedPrefill {
            graph: "terminal_packed_prefill4x512".to_owned(),
            batch: 4,
            capacity: 512,
            tokens: 400,
        });
        reports[0].packed_prefill_interactive_mask = 1u64;
        if second_packed {
            // Rank 2: non-interactive packed trigger (forces multi-shape path).
            reports[2].qos_flags = DP_EP_QOS_BACKGROUND_ONLY_PREFILL;
            reports[2].packed_prefill = Some(crate::rank_group::DpEpPackedPrefill {
                graph: "packed_prefill1024".to_owned(),
                batch: 2,
                capacity: 1_024,
                tokens: 800,
            });
        }
        // Rank 1: non-interactive single-lane `prefill2048`.
        reports[1].qos_flags = DP_EP_QOS_BACKGROUND_ONLY_PREFILL;
        reports[1].prefill_bypassed = single_bypassed;
        reports[1]
            .prefill_candidates
            .push(single_candidate("prefill2048", 2_048, 2_048, false));
        reports[1].prefill_candidate_waits.push(single_wait);
        reports
    };

    let rescue_step = DP_EP_INTERACTIVE_PREFILL_RESCUE_SLOT;
    for second_packed in [false, true] {
        // Jump-ahead slot (step 0): Interactive packed beats wait-starved AND bypass-starved single.
        assert_eq!(
            elect_dp_ep_prefill(&build(0, second_packed, DP_EP_PREFILL_STARVE_STEPS, 0), 0)
                .expect("jump interactive packed")
                .graph_name(),
            "terminal_packed_prefill4x512",
            "second_packed={second_packed}: jump slot must elect Interactive packed"
        );
        assert_eq!(
            elect_dp_ep_prefill(&build(0, second_packed, 0, DP_EP_PREFILL_BYPASS_CAP), 0)
                .expect("jump interactive packed vs bypassed")
                .graph_name(),
            "terminal_packed_prefill4x512",
            "second_packed={second_packed}: jump slot must elect Interactive packed over bypassed single"
        );

        // Rescue slot (step 7): wait-starved single rescues cleanly.
        assert_eq!(
            elect_dp_ep_prefill(
                &build(rescue_step, second_packed, DP_EP_PREFILL_STARVE_STEPS, 0),
                0
            )
            .expect("rescue wait-starved single")
            .graph_name(),
            "prefill2048",
            "second_packed={second_packed}: rescue slot must rescue wait-starved non-interactive single"
        );
        // Rescue slot (step 7): bypass-starved single rescues cleanly.
        assert_eq!(
            elect_dp_ep_prefill(
                &build(rescue_step, second_packed, 0, DP_EP_PREFILL_BYPASS_CAP),
                0
            )
            .expect("rescue bypass-starved single")
            .graph_name(),
            "prefill2048",
            "second_packed={second_packed}: rescue slot must rescue bypass-starved non-interactive single"
        );
        // Rescue slot (step 7) with UNSTARVED single: Interactive packed still wins!
        assert_eq!(
            elect_dp_ep_prefill(&build(rescue_step, second_packed, 0, 0), 0)
                .expect("unstarved rescue keeps interactive packed")
                .graph_name(),
            "terminal_packed_prefill4x512",
            "second_packed={second_packed}: unstarved non-interactive single must not displace Interactive packed on rescue slot"
        );
    }
}
