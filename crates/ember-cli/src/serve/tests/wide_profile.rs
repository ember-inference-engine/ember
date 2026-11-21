//! The opt-in measured-wide template profile: boot identity, admission range
//! and leader-carried dispatch.
//!
//! The price table is a strict v1 JSON file. These tests exercise the real
//! planner selection at the experiment's 8/16/32 widths, the stock dense path
//! at every unpriced width (including 5-7), the ordinary-dense answer for a
//! width whose template is infeasible, and the refusals for missing or foreign
//! inputs. No GPU is touched: every decision here is host-side launch planning.
use super::*;
use crate::launch_plan::{StepFailure, WideProfileTag};
use crate::mtp_cohort::DEFAULT_COHORT_MASK_LIMIT;
use crate::mtp_serve::{DenseFallbackPolicy, SpeculativeCatalog, VerificationPolicy};

const P8: &str = "packed-speculative8x8-drafts7-tokens50";
const X1: &str = "speculative8x1";

/// One profile file that is removed with its directory.
pub(super) struct TempProfile(std::path::PathBuf);

impl TempProfile {
    pub(super) fn new(tag: &str, value: &serde_json::Value) -> Self {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "ember-wide-profile-{}-{}-{tag}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("profile temp dir");
        let path = dir.join("profile.json");
        std::fs::write(&path, serde_json::to_vec(value).expect("profile json"))
            .expect("write profile");
        Self(path)
    }

    pub(super) fn path(&self) -> &std::path::Path {
        &self.0
    }
}

impl Drop for TempProfile {
    fn drop(&mut self) {
        if let Some(dir) = self.0.parent() {
            let _ = std::fs::remove_dir_all(dir);
        }
    }
}

fn value(
    package: &str,
    card: &str,
    dense_policy: &str,
    widths: &[usize],
    graph: &str,
    dense_wall: u64,
    template_wall: u64,
) -> serde_json::Value {
    use serde_json::json;
    let widths = widths
        .iter()
        .map(|&lanes| {
            let mut groups = Vec::new();
            let mut carried = 0usize;
            while carried < lanes {
                let take = (lanes - carried).min(8);
                groups.push(json!({"graph": graph, "lanes": take}));
                carried += take;
            }
            json!({
                "lanes": lanes,
                "dense": {"samples": 3, "wall_us": dense_wall},
                "partitions": [{
                    "samples": 3,
                    "wall_us": template_wall,
                    "groups": groups,
                }],
            })
        })
        .collect::<Vec<_>>();
    json!({
        "version": 1,
        "package_key": package,
        "card_key": card,
        "dense_policy": dense_policy,
        "widths": widths,
    })
}

pub(super) fn profile_catalog() -> SpeculativeCatalog {
    let mut catalog = mtp_seam_catalog();
    let template = catalog.graphs[0].clone();
    catalog.graphs = [P8, X1]
        .into_iter()
        .map(|name| crate::mtp_serve::NamedSpecGraph {
            name: name.into(),
            graph: ember_core::mtp::SpecGraph::from_name(name).unwrap(),
            device_prefix: name != X1,
            ..template.clone()
        })
        .collect();
    catalog
}

pub(super) fn graph_names(catalog: &SpeculativeCatalog) -> Vec<String> {
    catalog
        .graphs()
        .iter()
        .map(|named| named.name.clone())
        .collect()
}

/// A replay serving with the profile catalogue and no active profile.
pub(super) fn profile_serving() -> Serving {
    let catalog = profile_catalog();
    let mut serving = replay_serving(false, &[], false);
    serving.mtp = true;
    serving.mtp_policy = VerificationPolicy {
        adaptive: true,
        alpha: 0.6,
        max_verification_tokens: 128,
        ..mtp_seam_policy(&catalog)
    };
    serving.mtp_catalog = Some(catalog);
    serving.mtp_costs.cohort_mask_limit = DEFAULT_COHORT_MASK_LIMIT;
    serving.mtp_costs.mask_widths = 0;
    serving.decode_wave = DecodeWave::Batched;
    let manifest = include_bytes!("../../../../../fixtures/gb202-manifest.bin");
    serving.contracts.model = ember_core::Metadata::parse(manifest, u64::MAX)
        .unwrap()
        .model_contract()
        .unwrap();
    serving
}

pub(super) fn load_for(
    catalog: &SpeculativeCatalog,
    file: &TempProfile,
) -> crate::serve::ActiveWideProfile {
    crate::serve::ActiveWideProfile::load(
        file.path(),
        "package-test",
        "card-test",
        "batched",
        &graph_names(catalog),
    )
    .expect("the test profile binds this catalogue")
}

pub(super) fn attach(
    serving: &mut Serving,
    profile: crate::serve::ActiveWideProfile,
) -> WideProfileTag {
    let tag = profile.tag();
    serving.mtp_costs.mask_widths = profile.widths();
    serving.mtp_wide_profile = Some(profile);
    tag
}

pub(super) fn wave(lanes: usize) -> Vec<Live> {
    (0..lanes)
        .map(|slot| {
            let (mut lane, _device, _plan) = mtp_advanced_live(41, 7, 512, &[]);
            lane.slot = slot as i64;
            lane
        })
        .collect()
}

/// The 8/16/32 experiment widths select the measured complete template and
/// carry it through the world plan with every live lane in exactly one group.
#[test]
fn explicit_profile_widths_carry_the_measured_template() {
    for lanes in [8usize, 16, 32] {
        let catalog = profile_catalog();
        let file = TempProfile::new(
            &format!("dispatch-{lanes}"),
            &value(
                "package-test",
                "card-test",
                "batched",
                &[lanes],
                P8,
                6_000,
                3_000,
            ),
        );
        let profile = load_for(&catalog, &file);
        let tag = profile.tag();
        assert_eq!(profile.widths(), 1u64 << lanes);
        let mut serving = profile_serving();
        attach(&mut serving, profile);

        let live = wave(lanes);
        let report = serving.plan_report(&live, &[], 1, false, &Default::default());
        assert_eq!(report.wide_profile, Some(tag));
        assert!(report.legacy_round.is_none());
        let carried = report
            .wide_round
            .clone()
            .expect("the leader prices the width");
        assert!(carried.matches(&live));
        assert!(carried.priced, "a measured template is a priced decision");
        assert_eq!(carried.groups.len(), lanes / 8);
        let mut covered = vec![false; lanes];
        for group in &carried.groups {
            assert_eq!(group.kind, CohortKind::Packed);
            let spec = group
                .spec
                .as_ref()
                .expect("a packed group carries its round");
            assert_eq!(spec.named.name, P8);
            assert_eq!(group.lanes.len(), 8);
            for &position in &group.lanes {
                assert!(!covered[position], "a lane appears in one group");
                covered[position] = true;
            }
        }
        assert!(covered.iter().all(|covered| *covered));

        let world = crate::launch_plan::plan_step(&[report]);
        assert!(world.failure.is_none(), "{lanes}: {:?}", world.failure);
        assert!(world.masked_decode);
        assert!(world.legacy_round.is_none());
        assert_eq!(world.wide_round.as_deref(), Some(carried.as_ref()));
    }
}

/// A follower reports the same lane facts and profile identity but no local
/// plan; the world carries the leader's measured decision.
#[test]
fn only_the_leader_prices_the_profile_round() {
    let catalog = profile_catalog();
    let file = TempProfile::new(
        "leader-only",
        &value(
            "package-test",
            "card-test",
            "batched",
            &[8],
            P8,
            6_000,
            3_000,
        ),
    );
    let profile = load_for(&catalog, &file);
    let tag = profile.tag();
    let mut leader = profile_serving();
    attach(&mut leader, profile);
    let mut follower = {
        // A second independent boot: its own (empty) round table proves the
        // follower does not read a local price to choose the launch.
        let catalog = profile_catalog();
        let file = TempProfile::new(
            "leader-only-follower",
            &value(
                "package-test",
                "card-test",
                "batched",
                &[8],
                P8,
                6_000,
                3_000,
            ),
        );
        let profile = load_for(&catalog, &file);
        let mut serving = profile_serving();
        attach(&mut serving, profile);
        serving.rank = 1;
        serving
    };
    assert_eq!(leader.mtp_round_costs, crate::mtp_serve::RoundCosts::new());
    assert_eq!(
        follower.mtp_round_costs,
        crate::mtp_serve::RoundCosts::new()
    );
    let live = wave(8);
    let leader_report = leader.plan_report(&live, &[], 3, false, &Default::default());
    let follower_report = follower.plan_report(&live, &[], 3, false, &Default::default());
    assert_eq!(leader_report.wide_profile, Some(tag));
    assert_eq!(follower_report.wide_profile, Some(tag));
    assert!(leader_report.wide_round.is_some());
    assert!(
        follower_report.wide_round.is_none(),
        "a follower plans no round"
    );
    let world = crate::launch_plan::plan_step(&[leader_report, follower_report]);
    assert!(world.failure.is_none(), "{:?}", world.failure);
    let carried = world
        .wide_round
        .expect("the leader's measured round travels");
    assert_eq!(carried.groups.len(), 1);
}

/// The profile's decision range is its explicit width bitset, not a maximum:
/// 5-7 and sparse unpriced widths keep the stock ordinary dense plan, with the
/// stock admission rule and no carried wrapper.
#[test]
fn unpriced_widths_keep_the_stock_dense_path() {
    let catalog = profile_catalog();
    let mut table = value(
        "package-test",
        "card-test",
        "batched",
        &[8, 12, 16, 32],
        P8,
        6_000,
        3_000,
    );
    // A measured dense baseline without any candidate cannot use a sidecar.
    table["widths"][1]["partitions"] = serde_json::json!([]);
    let file = TempProfile::new("sparse", &table);
    let profile = load_for(&catalog, &file);
    assert_eq!(profile.priced_widths(), [8, 16, 32]);
    let tag = profile.tag();
    let mut profile_boot = profile_serving();
    attach(&mut profile_boot, profile);
    let mut control = profile_serving();

    for lanes in [5usize, 6, 7, 12] {
        let live = wave(lanes);
        let report = profile_boot.plan_report(&live, &[], 1, false, &Default::default());
        assert_eq!(report.wide_profile, Some(tag));
        assert!(
            report.wide.is_none(),
            "{lanes} lanes are outside the explicit width bitset"
        );
        assert!(report.wide_round.is_none());
        assert!(report.legacy_round.is_none());
        let plan = crate::launch_plan::plan_step(std::slice::from_ref(&report));
        assert!(plan.failure.is_none(), "{lanes}: {:?}", plan.failure);
        assert!(!plan.masked_decode);
        assert!(plan.wide_round.is_none() && plan.legacy_round.is_none());

        let control_report = control.plan_report(&live, &[], 1, false, &Default::default());
        assert_eq!(
            plan.cover,
            crate::launch_plan::plan_step(&[control_report]).cover
        );
        assert!(
            profile_boot.wide_cohort_plan(&live).is_none(),
            "{lanes} must not take a dense wrapper"
        );
    }
}

/// A priced width whose template the boot policy cannot launch selects the
/// ordinary dense step, carried by the leader so every rank demotes the same
/// sidecars. It is not the legacy width-one cover and not an optimistic
/// packed candidate.
#[test]
fn an_infeasible_profile_template_selects_ordinary_dense() {
    let catalog = profile_catalog();
    let file = TempProfile::new(
        "infeasible",
        &value(
            "package-test",
            "card-test",
            "batched",
            &[8],
            P8,
            6_000,
            3_000,
        ),
    );
    let profile = load_for(&catalog, &file);
    let mut serving = profile_serving();
    attach(&mut serving, profile);
    // The package's captured width 8 cannot verify drafts at this policy, so
    // the template is not launchable; the profile still owns the width.
    serving.mtp_policy.draft_tokens = 1;
    let live = wave(8);
    let plan = serving
        .wide_cohort_plan(&live)
        .expect("the priced width is carried");
    assert!(
        !plan.priced,
        "ordinary dense is not a measured wide dispatch"
    );
    assert_eq!(plan.groups.len(), 1);
    assert_eq!(plan.groups[0].kind, CohortKind::Dense);
    assert_eq!(plan.groups[0].lanes.len(), 8);
    let report = serving.plan_report(&live, &[], 1, false, &Default::default());
    let carried = report
        .wide_round
        .clone()
        .expect("the dense decision travels");
    assert_eq!(carried.groups[0].kind, CohortKind::Dense);
    let world = crate::launch_plan::plan_step(&[report]);
    assert!(world.failure.is_none(), "{:?}", world.failure);
    assert!(world.masked_decode);
    assert_eq!(world.wide_round.unwrap().groups[0].kind, CohortKind::Dense);
}

/// The admission sidecar rule follows the same bitset: priced widths take the
/// speculative prefill, while 5-7 and sparse unpriced widths stay dense.
#[test]
fn priced_widths_enable_the_sidecar_prefill_and_unpriced_widths_do_not() {
    let mut costs = DenseFallbackPolicy {
        cohort_mask_limit: DEFAULT_COHORT_MASK_LIMIT,
        ..DenseFallbackPolicy::default()
    };
    costs.mask_widths = (1u64 << 8) | (1u64 << 16) | (1u64 << 32);
    for lanes in [1usize, 4, 8, 16, 32] {
        assert!(costs.mask_includes(lanes), "{lanes}");
    }
    for lanes in [5usize, 7, 12, 17, 33] {
        assert!(!costs.mask_includes(lanes), "{lanes}");
    }
    assert_eq!(costs.arm(8, None).0, crate::mtp_serve::SpecArm::Speculative);
    assert_eq!(costs.arm(12, None).0, crate::mtp_serve::SpecArm::Dense);
    assert_eq!(costs.arm(6, None).0, crate::mtp_serve::SpecArm::Dense);
    // The shipped cap is unchanged when no profile is active.
    let stock = DenseFallbackPolicy {
        cohort_mask_limit: DEFAULT_COHORT_MASK_LIMIT,
        ..DenseFallbackPolicy::default()
    };
    assert!(stock.mask_includes(4));
    assert!(!stock.mask_includes(5));
    assert!(!stock.mask_includes(8));
}

/// The profile is bound to the exact package, card and actual dense staging
/// policy. A foreign or unverifiable file refuses boot; nothing is repaired.
#[test]
fn a_foreign_or_cold_profile_is_refused() {
    let catalog = profile_catalog();
    let names = graph_names(&catalog);
    let load = |value: &serde_json::Value, package: &str, card: &str, policy: &str| {
        let file = TempProfile::new("identity", value);
        crate::serve::ActiveWideProfile::load(file.path(), package, card, policy, &names)
    };
    let good = value(
        "package-test",
        "card-test",
        "batched",
        &[8],
        P8,
        6_000,
        3_000,
    );
    assert!(load(&good, "package-test", "card-test", "batched").is_ok());

    // The ML9 primary container SHA is not the signed manifest key.
    let primary = value("9db3c", "card-test", "batched", &[8], P8, 6_000, 3_000);
    assert!(load(&primary, "package-test", "card-test", "batched").is_err());
    assert!(load(&good, "other-package", "card-test", "batched").is_err());
    assert!(load(&good, "package-test", "other-card", "batched").is_err());
    assert!(load(&good, "package-test", "card-test", "cover").is_err());
    assert!(load(
        &value(
            "package-test",
            "card-test",
            "batched",
            &[8],
            "not-a-graph",
            6_000,
            3_000
        ),
        "package-test",
        "card-test",
        "batched"
    )
    .is_err());
}

/// Missing, malformed, out-of-range and cold inputs fail before a plan exists.
#[test]
fn missing_or_invalid_prices_are_refused() {
    let catalog = profile_catalog();
    let names = graph_names(&catalog);
    let missing = std::env::temp_dir().join("ember-wide-profile-does-not-exist.json");
    assert!(crate::serve::ActiveWideProfile::load(
        &missing,
        "package-test",
        "card-test",
        "batched",
        &names
    )
    .is_err());

    let malformed = TempProfile::new("malformed", &serde_json::json!({"version": 1}));
    assert!(crate::serve::ActiveWideProfile::load(
        malformed.path(),
        "package-test",
        "card-test",
        "batched",
        &names
    )
    .is_err());

    for lanes in [4usize, 40] {
        let file = TempProfile::new(
            &format!("scope-{lanes}"),
            &value(
                "package-test",
                "card-test",
                "batched",
                &[lanes],
                P8,
                6_000,
                3_000,
            ),
        );
        assert!(crate::serve::ActiveWideProfile::load(
            file.path(),
            "package-test",
            "card-test",
            "batched",
            &names
        )
        .is_err());
    }

    let mut cold = value(
        "package-test",
        "card-test",
        "batched",
        &[8],
        P8,
        6_000,
        3_000,
    );
    cold["widths"][0]["dense"]["samples"] = serde_json::json!(2);
    let cold_file = TempProfile::new("cold", &cold);
    assert!(crate::serve::ActiveWideProfile::load(
        cold_file.path(),
        "package-test",
        "card-test",
        "batched",
        &names
    )
    .is_err());

    let mut incomplete = value(
        "package-test",
        "card-test",
        "batched",
        &[8],
        P8,
        6_000,
        3_000,
    );
    incomplete["widths"][0]["partitions"][0]["groups"][0]["lanes"] = serde_json::json!(7);
    let incomplete_file = TempProfile::new("incomplete", &incomplete);
    assert!(crate::serve::ActiveWideProfile::load(
        incomplete_file.path(),
        "package-test",
        "card-test",
        "batched",
        &names
    )
    .is_err());
}

/// Two ranks that loaded different profile files fail the step before any
/// launch; a follower's plan is never re-priced locally.
#[test]
fn a_profile_identity_disagreement_fails_the_world() {
    let catalog = profile_catalog();
    let one = TempProfile::new(
        "identity-a",
        &value(
            "package-test",
            "card-test",
            "batched",
            &[8],
            P8,
            6_000,
            3_000,
        ),
    );
    let two = TempProfile::new(
        "identity-b",
        &value(
            "package-test",
            "card-test",
            "batched",
            &[8],
            P8,
            9_000,
            3_000,
        ),
    );
    let mut leader = profile_serving();
    attach(&mut leader, load_for(&catalog, &one));
    let mut follower = profile_serving();
    attach(&mut follower, load_for(&catalog, &two));
    follower.rank = 1;
    let live = wave(8);
    let leader_report = leader.plan_report(&live, &[], 1, false, &Default::default());
    let follower_report = follower.plan_report(&live, &[], 1, false, &Default::default());
    assert_ne!(leader_report.wide_profile, follower_report.wide_profile);
    let world = crate::launch_plan::plan_step(&[leader_report, follower_report]);
    assert_eq!(world.failure, Some(StepFailure::ReportMode { rank: 1 }));
}

/// The dense policy identity is the actual boot policy, not a package or card
/// name; an explicit exclusion set is part of it.
#[test]
fn the_dense_policy_identity_names_the_actual_boot() {
    assert_eq!(
        crate::serve::dense_policy_key(DecodeWave::Batched, &DecodeExclusions::default()),
        "batched"
    );
    assert_eq!(
        crate::serve::dense_policy_key(
            DecodeWave::Batched,
            &DecodeExclusions::parse("8,16").unwrap()
        ),
        "batched;exclude=8,16"
    );
    assert_eq!(
        crate::serve::dense_policy_key(DecodeWave::Padded, &DecodeExclusions::default()),
        "padded"
    );
}

#[test]
fn measured_split_sends_successful_requests_packed_not_the_most_confident_drafts() {
    let catalog = profile_catalog();
    let mut table = value("package-test", "card-test", "batched", &[8], P8, 3_000, 1);
    table["widths"][0]["partitions"] = serde_json::json!([]);
    table["widths"][0]["splits"] = serde_json::json!([{
        "graph": P8, "lanes": 4, "repeats": 1,
        "dense": {"samples": 3, "wall_us": 1_500},
        "packed": {"samples": 4, "wall_us": 6_000}
    }]);
    let file = TempProfile::new("observed-split", &table);
    let mut serving = profile_serving();
    attach(&mut serving, load_for(&catalog, &file));
    let mut live = wave(8);
    for (slot, lane) in live.iter_mut().enumerate() {
        let side = lane.mtp.as_mut().unwrap();
        let accepted = if slot % 2 == 0 { 0 } else { 7 };
        let confidence = if accepted == 0 { 1.0 } else { 0.0 };
        for at in 0..12 {
            side.observe_confidence(&[confidence; 7], 8, at);
            side.observe_round(7, accepted, accepted == 0, at, None);
        }
    }
    let plan = serving.wide_cohort_plan(&live).expect("priced width");
    assert!(plan.priced);
    assert_eq!(plan.groups[0].lanes, [0, 2, 4, 6]);
    assert_eq!(plan.groups[1].lanes, [1, 3, 5, 7]);
    assert_eq!(plan.groups[1].kind, CohortKind::Packed);
}

/// The staged successor is projected from the measured profile objective, not
/// from the legacy round table.
#[test]
fn a_staged_wide_successor_uses_the_measured_profile() {
    let catalog = profile_catalog();
    let file = TempProfile::new(
        "successor",
        &value(
            "package-test",
            "card-test",
            "batched",
            &[8],
            P8,
            6_000,
            3_000,
        ),
    );
    let mut serving = profile_serving();
    attach(&mut serving, load_for(&catalog, &file));
    serving.spec_next_step = Some(9);
    let live = wave(8);
    serving.prepare_wide_successor(&live);
    let (generation, step, projected) = serving
        .projected_wide
        .as_ref()
        .expect("the profile prices the successor");
    assert_eq!(*generation, serving.generation);
    assert_eq!(*step, 9);
    assert_eq!(projected.groups.len(), 1);
    assert_eq!(projected.groups[0].kind, CohortKind::Packed);
    assert_eq!(projected.groups[0].spec.as_ref().unwrap().named.name, P8);
}
