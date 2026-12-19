//! The capped cohort-mask default: one to four live lanes mask, five and
//! above take main's exact dense control (david/ember#603, MULTI-LANE 12).
use super::*;
use crate::mtp_cohort::DEFAULT_COHORT_MASK_LIMIT;

fn capped_serving(limit: usize) -> Serving {
    let mut serving = wide_replay();
    serving.mtp_costs.cohort_mask_limit = limit;
    serving
}

fn capped_wave(slots: impl IntoIterator<Item = usize>) -> Vec<Live> {
    slots
        .into_iter()
        .map(|slot| {
            let (mut lane, _device, _plan) = mtp_advanced_live(41, 7, 512, &[]);
            lane.slot = slot as i64;
            lane.pending = 1;
            lane
        })
        .collect()
}

/// Submit one rank's report and decide the plan, optionally as the
/// actual-set fallback board.
fn planned(
    serving: &mut Serving,
    lives: &[Live],
    joining: &[Live],
    prefill: bool,
    fallback: bool,
) -> (crate::launch_plan::StepReport, crate::launch_plan::StepPlan) {
    let mut report = serving.plan_report(lives, joining, 7, prefill, &Default::default());
    report.fallback_round = fallback;
    let plan = crate::launch_plan::plan_step(std::slice::from_ref(&report));
    (report, plan)
}

fn assert_dense(plan: &crate::launch_plan::StepPlan, lanes: usize) {
    assert!(plan.failure.is_none(), "{lanes}: {:?}", plan.failure);
    assert!(!plan.masked_decode, "{lanes} lanes must stay dense");
    assert!(plan.wide_round.is_none() && plan.legacy_round.is_none());
    assert_eq!(plan.lanes.len(), lanes);
}

/// A steady wave above the default cap carries no mask facts and takes the
/// same dense cover as mask-off, including at the experimental C32 width.
#[test]
fn steady_widths_above_the_cap_take_the_mask_off_dense_control() {
    for lanes in [5usize, 8, 16, 32] {
        let mut capped = capped_serving(DEFAULT_COHORT_MASK_LIMIT);
        let mut control = capped_serving(0);
        let wave = capped_wave(0..lanes);
        let (report, plan) = planned(&mut capped, &wave, &[], false, false);
        let (_, off) = planned(&mut control, &wave, &[], false, false);
        assert_eq!(report.mask_limit, DEFAULT_COHORT_MASK_LIMIT);
        assert!(report.wide.is_none() && report.wide_round.is_none());
        assert_dense(&plan, lanes);
        assert!(!plan.fallback_round);
        assert_eq!(plan.cover, off.cover);
        assert_eq!(plan.arm, off.arm);
    }
}

#[test]
fn a_five_lane_wave_uses_the_signed_eight_lane_capture_only_with_f1() {
    let mut serving = wide_replay();
    let cap = serving
        .mtp_catalog
        .as_ref()
        .unwrap()
        .wide_cohort_cap(&serving.mtp_policy);
    assert_eq!(cap, 8);
    serving.mtp_costs.cohort_mask_limit = cap;
    serving.mtp_costs.wide_cohort = true;
    let wave = capped_wave(0..5);
    let (_, plan) = planned(&mut serving, &wave, &[], false, false);
    let wide = plan
        .wide_round
        .expect("five live lanes enter the opt-in planner");
    assert!(wide.priced && wide.matches(&wave));
    let [group] = wide.groups.as_slice() else {
        panic!("F1 must spend one verification budget for the wave");
    };
    assert_eq!(group.spec.as_ref().unwrap().named.graph.batch, 8);
    let (_, above_cap) = planned(&mut serving, &capped_wave(0..9), &[], false, false);
    assert_dense(&above_cap, 9);
}

/// A host-stop lane speculates at full width (`length > 1`) in the packed
/// wide round alongside its siblings, while a grammar or suppressed-retry
/// lane (`force_width_one`) still takes the width-one cover.
#[test]
fn a_host_stop_lane_speculates_wide_in_the_packed_round() {
    let mut serving = wide_replay();
    serving.mtp_costs.cohort_mask_limit = 8;
    serving.mtp_costs.wide_cohort = true;
    let mut wave = capped_wave(0..5);
    wave[2].mtp.as_mut().unwrap().host_stop = true;
    let (report, plan) = planned(&mut serving, &wave, &[], false, false);
    assert!(plan.failure.is_none(), "{:?}", plan.failure);
    let facts = report.wide.as_ref().expect("wide facts");
    assert!(!facts.lanes[2].width_one && facts.lanes[2].ceiling > 1);
    let wide = plan.wide_round.expect("the host-stop wave plans wide");
    assert!(wide.priced && wide.matches(&wave));
    let [group] = wide.groups.as_slice() else {
        panic!("one packed launch for the wave: {wide:?}");
    };
    assert_eq!(group.kind, crate::serve::CohortKind::Packed);
    assert_eq!(group.lanes, [0, 1, 2, 3, 4]);
    let spec = group.spec.as_ref().unwrap();
    assert!(spec.named.graph.width > 1, "{}", spec.named.name);
    assert!(
        spec.lengths[2].is_some_and(|n| n > 1),
        "the host-stop lane gets full speculative drafts: {:?}",
        spec.lengths
    );
    assert!(
        spec.lengths
            .iter()
            .all(|length| length.is_some_and(|n| n > 1)),
        "all lanes keep their drafts: {:?}",
        spec.lengths
    );

    let mut retry = capped_wave(0..5);
    retry[2].mtp.as_mut().unwrap().force_width_one = true;
    let (_, plan) = planned(&mut serving, &retry, &[], false, false);
    let cover = plan.wide_round.expect("the deterministic cover");
    assert!(!cover.priced);
    assert!(cover
        .groups
        .iter()
        .all(|group| group.kind == crate::serve::CohortKind::WidthOne));
    assert_eq!(serving.wave_cover_reason(&retry), "graph_pin");
}

/// A join whose actual set is five, eight or sixteen does not price a masked
/// decode. Only four stable decoders plus a joiner may cross the cap upward,
/// so only that boundary needs the actual-set board.
#[test]
fn joins_above_the_cap_take_the_actual_set_dense_plan() {
    for lanes in [5usize, 8, 16] {
        let mut capped = capped_serving(DEFAULT_COHORT_MASK_LIMIT);
        let mut control = capped_serving(0);
        let live = capped_wave(0..lanes - 1);
        let joining = capped_wave(lanes - 1..lanes);
        let (report, boundary) = planned(&mut capped, &live, &joining, false, false);
        let (_, off_boundary) = planned(&mut control, &live, &joining, false, false);
        assert_eq!(report.mask_limit, DEFAULT_COHORT_MASK_LIMIT);
        assert_dense(&boundary, lanes);
        assert_eq!(boundary.cover, off_boundary.cover);
        assert_eq!(
            boundary.fallback_round,
            lanes == 5,
            "a {lanes}-lane join has stable decoders on one side of the cap"
        );

        let actual = capped_wave(0..lanes);
        let (_, fallback) = planned(&mut capped, &actual, &[], false, true);
        let (_, off_actual) = planned(&mut control, &actual, &[], false, false);
        assert_dense(&fallback, lanes);
        assert!(!fallback.fallback_round);
        assert_eq!(fallback.cover, off_actual.cover);
    }
}

/// Two, three and four live lanes keep the historical mask-on choice: the
/// leader carries the `< 8` legacy round and the cap does not turn it dense.
#[test]
fn narrow_widths_two_three_four_keep_the_historical_masked_choice() {
    for lanes in [2usize, 3, 4] {
        let mut serving = capped_serving(DEFAULT_COHORT_MASK_LIMIT);
        measure(&mut serving, 1_000, 10_000);
        let wave = capped_wave(0..lanes);
        let (report, plan) = planned(&mut serving, &wave, &[], false, false);
        assert_eq!(report.mask_limit, DEFAULT_COHORT_MASK_LIMIT);
        assert!(report.wide.is_some(), "{lanes} lanes report wide facts");
        assert!(plan.failure.is_none(), "{lanes}: {:?}", plan.failure);
        assert!(plan.masked_decode && !plan.fallback_round);
        assert_eq!(plan.lanes.len(), lanes);
        let legacy = plan.legacy_round.as_ref().expect("the `< 8` legacy round");
        assert_ne!(legacy.kind, crate::serve::LegacyKind::Dense);
        assert!(!legacy.plan.as_ref().unwrap().submitted.is_empty());
    }
}

/// A retirement is priced on the surviving width. Five reported lanes with
/// one retiring mask the actual four and need the actual-set board; a
/// sixteen-lane wave that loses one is unequivocally wide and does not.
#[test]
fn retirement_uses_the_actual_surviving_width_for_the_cap() {
    let mut serving = capped_serving(DEFAULT_COHORT_MASK_LIMIT);
    let leader = serving.plan_report(&capped_wave(0..5), &[], 9, false, &Default::default());
    let mut peer = leader.clone();
    peer.lanes.remove(&4);
    peer.ready_decode = peer.ready_decode.saturating_sub(1);
    let boundary = crate::launch_plan::plan_step(&[leader, peer]);
    assert!(boundary.retire.contains_key(&4));
    assert_eq!(boundary.lanes.len(), 4);
    assert!(boundary.masked_decode && boundary.fallback_round);
    assert!(boundary.wide_round.is_none() && boundary.legacy_round.is_none());

    let mut actual = serving.plan_report(&capped_wave(0..4), &[], 9, false, &Default::default());
    actual.fallback_round = true;
    let plan = crate::launch_plan::plan_step(&[actual]);
    assert!(plan.failure.is_none(), "{:?}", plan.failure);
    assert!(plan.masked_decode && !plan.fallback_round);
    assert_eq!(plan.lanes.len(), 4);
    assert!(plan.legacy_round.is_some());

    let leader = serving.plan_report(&capped_wave(0..16), &[], 11, false, &Default::default());
    let mut peer = leader.clone();
    peer.lanes.remove(&15);
    peer.ready_decode = peer.ready_decode.saturating_sub(1);
    let boundary = crate::launch_plan::plan_step(&[leader, peer]);
    assert_eq!(boundary.lanes.len(), 15);
    assert_dense(&boundary, 15);
    assert!(
        !boundary.fallback_round,
        "an unequivocally wide retirement needs no actual-set board"
    );
}

/// A wave start has not staged its prefills, so it stays conservatively
/// ambiguous above the cap: no masked decode is priced, but the actual-set
/// board still runs and stays dense.
#[test]
fn a_wave_start_above_the_cap_stays_conservatively_ambiguous() {
    for lanes in [5usize, 8, 16] {
        let mut serving = capped_serving(DEFAULT_COHORT_MASK_LIMIT);
        let wave = capped_wave(0..lanes);
        let (report, boundary) = planned(&mut serving, &wave, &[], true, false);
        assert_eq!(report.mask_limit, DEFAULT_COHORT_MASK_LIMIT);
        assert!(report.wide.is_none() && report.wide_round.is_none());
        assert_dense(&boundary, lanes);
        assert!(boundary.fallback_round);
        assert_eq!(boundary.cover, serving.planned_cover(&wave, &[]));

        let (_, actual) = planned(&mut serving, &wave, &[], false, true);
        assert_dense(&actual, lanes);
        assert!(!actual.fallback_round);
        assert_eq!(actual.cover, serving.planned_cover(&wave, &[]));
    }
}

/// The explicit opt-out and an adaptive/draft-free boot both keep main's dense
/// plan, including the two-to-four widths the capped default masks.
#[test]
fn opt_out_and_ineligible_boots_keep_the_cap_off() {
    for lanes in [2usize, 4, 8] {
        let mut serving = capped_serving(0);
        let wave = capped_wave(0..lanes);
        let (report, plan) = planned(&mut serving, &wave, &[], false, false);
        assert_eq!(report.mask_limit, 0);
        assert!(report.wide.is_none() && report.wide_round.is_none());
        assert_dense(&plan, lanes);
        assert!(!plan.fallback_round);
        assert_eq!(plan.cover, serving.planned_cover(&wave, &[]));
    }
    for (adaptive, draft_tokens) in [(false, 7usize), (true, 0)] {
        let mut serving = capped_serving(DEFAULT_COHORT_MASK_LIMIT);
        serving.mtp_policy.adaptive = adaptive;
        serving.mtp_policy.draft_tokens = draft_tokens;
        for lanes in [2usize, 4, 8] {
            let wave = capped_wave(0..lanes);
            let (report, plan) = planned(&mut serving, &wave, &[], false, false);
            assert_eq!(report.mask_limit, 0);
            assert_dense(&plan, lanes);
            assert!(!plan.fallback_round);
        }
    }
}
