//! Boot admission and board decisions with stock and opt-in wide policies.
use super::*;
use crate::mtp_cohort::DEFAULT_COHORT_MASK_LIMIT;
use crate::mtp_serve::{DenseFallbackPolicy, SpecArm, VerificationPolicy};

const B8: &str = "packed-speculative8x8-drafts7-tokens64";
const B16: &str = "packed-speculative16x8-drafts7-tokens128";
const B32: &str = "packed-speculative32x8-drafts7-tokens128";
const X1: &str = "speculative8x1";
const X16: &str = "speculative16x1";
const X32: &str = "speculative32x1";

/// The gb202 catalogue with the named graph set. B8/P64 and B16/P128 fit their
/// exact host prefix lengths; B32/P128 below B*W needs the device allocator.
fn catalog(names: &[&str]) -> crate::mtp_serve::SpeculativeCatalog {
    let mut catalog = mtp_seam_catalog();
    let template = catalog.graphs[0].clone();
    catalog.graphs = names
        .iter()
        .map(|name| crate::mtp_serve::NamedSpecGraph {
            name: (*name).to_string(),
            graph: ember_core::mtp::SpecGraph::from_name(name).unwrap(),
            device_prefix: *name == B32,
            ..template.clone()
        })
        .collect();
    catalog
}

fn online_catalog(names: &[&str]) -> crate::mtp_serve::SpeculativeCatalog {
    let mut names = names.to_vec();
    names.extend([X1, X16, X32]);
    catalog(&names)
}

fn policy() -> VerificationPolicy {
    VerificationPolicy {
        draft_tokens: 7,
        adaptive: true,
        max_verification_tokens: 0,
        alpha: 1.0,
    }
}

fn costs() -> DenseFallbackPolicy {
    DenseFallbackPolicy {
        cohort_mask_limit: DEFAULT_COHORT_MASK_LIMIT,
        ..DenseFallbackPolicy::default()
    }
}

/// Unset at boot must give the pre- admission arm and board vote even
/// when the package can run all three full-width captures.
#[test]
fn default_boot_keeps_pre935_admission_and_dense_board() {
    let mut s = replay_serving(false, &[], false);
    s.mtp = true;
    s.mtp_policy = policy();
    s.mtp_catalog = Some(online_catalog(&[B8, B16, B32]));
    s.mtp_costs = costs();
    s.decode_wave = DecodeWave::Batched;
    s.contracts.model = ember_core::Metadata::parse(
        include_bytes!("../../../../../fixtures/gb202-manifest.bin"),
        u64::MAX,
    )
    .unwrap()
    .model_contract()
    .unwrap();
    s.online_wide = online_wide_for_boot(
        &mut s.mtp_costs,
        &s.mtp_policy,
        s.mtp_catalog.as_ref(),
        false,
        None,
    );
    let live: Vec<_> = (0..32)
        .map(|slot| {
            let (mut lane, _, _) = mtp_advanced_live(41, 7, 512, &[]);
            lane.slot = slot;
            lane
        })
        .collect();
    let stock = costs();
    for n in 1..=32 {
        assert_eq!(
            s.mtp_costs.arm(n, Some(6.0)),
            stock.arm(n, Some(6.0)),
            "C{n}"
        );
        if n > 4 {
            let vote = s.plan_report(&live[..n], &[], 1, false, &Default::default());
            assert!(
                vote.legacy_round.is_none() && vote.wide_round.is_none(),
                "C{n}"
            );
        }
    }
}

/// Opt-in requires a contiguous set of usable captures. A profile, a
/// disabled mask and force-dense still exclude the online policy.
#[test]
fn boot_extends_the_mask_to_the_widest_online_shape() {
    let mut stock = costs();
    assert!(online_wide_for_boot(&mut stock, &policy(), None, false, Some("1")).is_none());
    assert_eq!(stock.cohort_mask_limit, DEFAULT_COHORT_MASK_LIMIT);

    for (names, widest) in [
        (&[B8][..], 8usize),
        (&[B8, B16][..], 16),
        (&[B8, B16, B32][..], 32),
    ] {
        let catalog = online_catalog(names);
        let mut boot = costs();
        let online = online_wide_for_boot(&mut boot, &policy(), Some(&catalog), false, Some("1"))
            .unwrap_or_else(|| panic!("C{widest} enables the online mask"));
        assert_eq!(online.max_lanes(), widest);
        assert_eq!(boot.cohort_mask_limit, widest);
    }

    let b8 = online_catalog(&[B8]);
    let mut profile = costs();
    assert!(online_wide_for_boot(&mut profile, &policy(), Some(&b8), true, Some("1")).is_none());
    let mut forced = costs();
    forced.force_dense = true;
    assert!(online_wide_for_boot(&mut forced, &policy(), Some(&b8), false, Some("1")).is_none());
    let mut no_mtp = crate::mtp_serve::seeded_dense_fallback(&VerificationPolicy::default());
    assert_eq!(no_mtp.cohort_mask_limit, 0);
    assert!(online_wide_for_boot(&mut no_mtp, &policy(), Some(&b8), false, Some("1")).is_none());

    // B32 alone cannot lower the first contiguous batch to 8.
    let only_b32 = online_catalog(&[B32]);
    let mut boot = costs();
    assert!(
        online_wide_for_boot(&mut boot, &policy(), Some(&only_b32), false, Some("1")).is_none()
    );
    assert_eq!(boot.cohort_mask_limit, DEFAULT_COHORT_MASK_LIMIT);
}

/// At six live lanes the shipped cap would prefill dense and demote every
/// sidecar; the extended mask keeps them and the legacy round can measure.
#[test]
fn the_extended_mask_keeps_sidecars_for_a_six_lane_round() {
    let catalog = online_catalog(&[B8]);
    let mut serving = replay_serving(false, &[], false);
    serving.mtp = true;
    serving.mtp_policy = policy();
    serving.mtp_catalog = Some(catalog);
    serving.mtp_costs.cohort_mask_limit = DEFAULT_COHORT_MASK_LIMIT;
    serving.decode_wave = DecodeWave::Batched;
    let manifest = include_bytes!("../../../../../fixtures/gb202-manifest.bin");
    serving.contracts.model = ember_core::Metadata::parse(manifest, u64::MAX)
        .unwrap()
        .model_contract()
        .unwrap();
    let live: Vec<Live> = (0..6)
        .map(|slot| {
            let (mut lane, _device, _plan) = mtp_advanced_live(41, 7, 512, &[]);
            lane.slot = slot as i64;
            lane
        })
        .collect();

    assert!(!serving.mtp_costs.mask_includes(6));
    assert_eq!(
        serving.mtp_costs.arm(6, Some(6.0)),
        (SpecArm::Dense, crate::mtp_serve::ArmReason::MultiLane)
    );
    let stock = serving.plan_report(&live, &[], 1, false, &Default::default());
    assert!(stock.legacy_round.is_none() && stock.wide_round.is_none());

    let online = online_wide_for_boot(
        &mut serving.mtp_costs,
        &serving.mtp_policy,
        serving.mtp_catalog.as_ref(),
        false,
        Some("1"),
    )
    .expect("B8 enables the online mask");
    serving.online_wide = Some(online);
    assert_eq!(serving.mtp_costs.cohort_mask_limit, 8);
    assert!(serving.mtp_costs.mask_includes(6));
    assert_eq!(serving.mtp_costs.arm(6, Some(6.0)).0, SpecArm::Speculative);

    let report = serving.plan_report(&live, &[], 1, false, &Default::default());
    let round = report.legacy_round.expect("the six-lane round is carried");
    assert_ne!(round.kind, LegacyKind::Dense);
    let plan = round.plan.as_ref().expect("a packed legacy round");
    assert_eq!(plan.lengths.len(), 6);
    assert!(!plan.submitted.is_empty());
    assert!(live.iter().all(|lane| lane.mtp.is_some()));

    // The extension is multi-lane only; C1 and the force-dense arm do not move.
    let mut stock_one = costs();
    let mut extended_one = DenseFallbackPolicy {
        cohort_mask_limit: 8,
        ..costs()
    };
    assert_eq!(extended_one.arm(1, None), stock_one.arm(1, None));
    assert_eq!(stock_one.take_probe(1, SpecArm::Dense), None);
    assert_eq!(extended_one.take_probe(1, SpecArm::Dense), None);
    let mut forced = serving.mtp_costs;
    forced.force_dense = true;
    assert_eq!(
        forced.arm(6, Some(6.0)),
        (SpecArm::Dense, crate::mtp_serve::ArmReason::Forced)
    );
}
