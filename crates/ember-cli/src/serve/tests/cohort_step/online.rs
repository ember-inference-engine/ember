use super::*;
use crate::mtp_cohort::round::online::OnlineWide;

const P128: &str = "packed-speculative16x8-drafts7-tokens128";

fn serving() -> Serving {
    let mut s = wide_replay();
    let catalog = s.mtp_catalog.as_mut().unwrap();
    let template = catalog.graphs.last().unwrap().clone();
    for name in [
        "speculative16x1",
        P128,
        "speculative32x1",
        "packed-speculative32x8-drafts7-tokens128",
    ] {
        catalog.graphs.push(crate::mtp_serve::NamedSpecGraph {
            graph: ember_core::mtp::SpecGraph::from_name(name).unwrap(),
            name: name.into(),
            device_prefix: name.starts_with("packed-"),
            ..template.clone()
        });
    }
    let online = OnlineWide::new(catalog, &s.mtp_policy).unwrap();
    s.mtp_costs.cohort_mask_limit = online.max_lanes();
    s.online_wide = Some(online);
    s
}

#[test]
fn online_wide_reprices_the_executed_graph_not_a_build_or_a_drain() {
    let mut s = serving();
    let wave = recorded_wide_wave([8; 8]);
    let kind = |s: &Serving, wave: &[Live]| {
        let plan = s.wide_cohort_plan(wave).unwrap();
        assert!(plan.matches(wave));
        if let Some(spec) = &plan.groups[0].spec {
            assert_eq!(spec.named.name, B8_P64);
            assert_eq!(spec.lengths, vec![Some(8); 8]);
        }
        plan.groups[0].kind
    };
    for _ in 0..9 {
        s.record_serial_spec_round(B8_P64, 8, 35, 8, 56, 27, 300_000, RoundKind::Build);
        s.record_serial_spec_round(B8_P64, 7, 7, 7, 28, 0, 300_000, RoundKind::Steady);
        s.record_serial_spec_round(P128, 8, 8, 8, 56, 0, 300_000, RoundKind::Steady);
    }
    assert_eq!(kind(&s, &wave), CohortKind::Packed);
    for _ in 0..3 {
        s.record_serial_spec_round(B8_P64, 8, 35, 8, 56, 27, 48_000, RoundKind::Steady);
        s.observe_dense_step(8, 0, 14_000, None);
    }
    assert_eq!(
        kind(&s, &wave),
        CohortKind::Dense,
        "drains cannot establish a whole-step price"
    );
    for _ in 0..3 {
        s.online_wide
            .as_mut()
            .unwrap()
            .observe_dense(8, 14_000, RoundKind::Steady);
    }
    assert_eq!(kind(&s, &wave), CohortKind::Packed);
    assert_eq!(kind(&s, &recorded_wide_wave([1; 8])), CohortKind::Dense);
    for _ in 0..9 {
        s.record_serial_spec_round(B8_P64, 8, 35, 8, 56, 27, 64_690, RoundKind::Steady);
    }
    assert_eq!(kind(&s, &wave), CohortKind::Dense);
}

#[test]
fn online_wide_keeps_a_new_sidecar_current_without_promoting_a_dense_lane() {
    let s = serving();
    let mut wave = recorded_wide_wave([8; 8]);
    wave[0].mtp = None;
    let plan = s.wide_cohort_plan(&wave).unwrap();
    assert!(plan.matches(&wave));
    assert_eq!(plan.groups[0].kind, CohortKind::Dense);
    assert_eq!(plan.groups[0].lanes, [0]);
    assert!(plan.groups[1..]
        .iter()
        .all(|g| g.kind == CohortKind::WidthOne));
}

// THREE-D/: rank-0 [step] us in waves 104/182, chronological, joined to
// successful decode8/16 rounds and four matching non-prefetch launch markers.
// Frozen counterfactual packed samples: no wide graph actually ran in THREE-D.
#[test]
fn online_wide_replays_three_d_fresh_dense_steps_at_both_store_prices() {
    let c8 = [
        11665, 12456, 12603, 12380, 12496, 11813, 12343, 12161, 12332, 11826, 12379, 12345, 13534,
        12529, 13264, 13539, 12526, 11873, 12273, 12223, 12534, 12121, 12443, 11787, 13368, 13703,
        12405, 12647, 12608, 13443, 12503, 12976, 12681, 12022, 12311, 12239, 12510, 12616, 12340,
        12477, 12396, 13298, 13747, 12443, 13513, 12034, 12325, 13851, 12756, 12086, 12274,
    ];
    let c16 = [
        18626, 19483, 18473, 19132, 19141, 19177, 19422, 20717, 17877, 18120, 21309, 23032, 24309,
        20263, 20497, 19464, 19411, 20557, 21330, 20402, 21282, 24754, 22101, 18992, 19290, 24290,
        21335, 21357, 19589, 20902, 18972, 19160, 20531, 18739, 21155, 20839, 21578, 20281, 20876,
        21491, 19701, 20346, 20409, 20620, 27795, 22545, 20092, 20294, 19534, 20247, 21242, 21169,
        18876, 19496, 20177, 20166, 20516, 22363, 21071, 20233, 21357, 18298, 18900, 20151, 20819,
        22374, 21408, 20503, 20356, 20675, 24477, 23805, 20424, 20645, 21324, 20155, 20484, 19436,
        20821,
    ];
    let p64 = [
        65_822, 66_230, 64_488, 63_630, 63_525, 63_128, 62_112, 62_753, 69_281,
    ];
    let now = std::time::Instant::now();
    let replay = |n, name, dense: &[u64], walls: &[u64], emitted: &[usize], saving| {
        let mut chooser = serving().online_wide.take().unwrap();
        for (&us, &tokens) in walls.iter().zip(emitted) {
            chooser.observe_packed(now, name, n, tokens, us - saving, RoundKind::Steady);
        }
        let mut wide = 0;
        for (i, &us) in dense.iter().enumerate() {
            if i >= 3 && chooser.prefer_packed(now, n, 8 * n) {
                wide += 1;
            }
            chooser.observe_dense(n, us, RoundKind::Steady);
        }
        wide
    };
    // Approximately 4.4 tokens/lane.: three -> one destination with
    // ordering off;: three peers with ordering on (rejected).
    // These are store savings, not measured changes to the graph wall.
    let y8 = [36, 35, 35, 35, 36, 35, 35, 35, 35];
    let y16 = [71, 70, 71, 70, 70, 71, 70, 71, 70];
    for (saving, expect) in [(0, 0), (16_614, 48), (16_638, 48)] {
        assert_eq!(replay(8, B8_P64, &c8, &p64, &y8, saving), expect);
    }
    // Historical fitted B16 wall, not nine observed B16/P128 rounds.
    for (saving, expect) in [(0, 0), (34_436, 76), (34_465, 76)] {
        assert_eq!(replay(16, P128, &c16, &[110_207; 9], &y16, saving), expect);
    }
    // The same nine historical ML9 B8 rounds actually emitted 384 tokens;
    // at that yield even the old cost wins. A fast store alone is not a rule.
    assert_eq!(
        replay(
            8,
            B8_P64,
            &c8,
            &p64,
            &[38, 59, 37, 46, 48, 42, 39, 36, 39],
            0
        ),
        48
    );
}
