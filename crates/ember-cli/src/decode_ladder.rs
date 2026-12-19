//! Boot-time pre-instantiation of the dense decode width ladder.
//!
//! The package declares one executable per captured decode width (`decode1`,
//! `decode2`, `decode4`, ...). A server that only builds the graph the first
//! request happens to select pays a cold compile the first time a wider or
//! narrower wave arrives, which shows up as a latency spike exactly when the
//! batch shape changes. This module plans the whole reachable ladder at boot:
//! one graph per captured `decodeN` a valid request can select, seeded under
//! every live-row count that selects it and every position bucket whose plan
//! the boot executable matches. The memory gate refuses a ladder that would eat
//! the allocator margin; the cost estimate uses the first graph as a floor until
//! a measured mean exists.

use crate::decode_attn::{position_bucket, Request};

/// One captured decode width and the lane counts that select it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Rung {
    pub name: String,
    pub width: usize,
    pub live_rows: Vec<usize>,
}

/// The reachable captured widths for waves up to `max_batch` lanes with the
/// full package ladder (no exclusion). Test-facing shorthand for
/// [`rungs_with`]; the serving path always passes the configured exclusions.
///
/// Lanes the package cannot serve (no numeric `decodeN` covers them) are
/// skipped rather than guessed. `live_rows` stays ascending and deduplicated
/// because it is the boot seeding key.
#[cfg(test)]
pub(crate) fn rungs(
    model: &ember_core::ModelContract,
    max_batch: usize,
    wave: crate::serve::DecodeWave,
) -> Vec<Rung> {
    rungs_with(
        model,
        max_batch,
        wave,
        &crate::serve::DecodeExclusions::default(),
    )
}

/// [`rungs`] with captured widths the ladder must not select removed, so a boot
/// never spends memory pre-instantiating an excluded graph.
pub(crate) fn rungs_with(
    model: &ember_core::ModelContract,
    max_batch: usize,
    wave: crate::serve::DecodeWave,
    excluded: &crate::serve::DecodeExclusions,
) -> Vec<Rung> {
    let mut rungs: Vec<Rung> = Vec::new();
    if wave.cover() {
        // The cover may launch any usable graph for any live count up to its
        // width. Seed every reachable `(graph, live rows)` key instead of only
        // the seed table's choices, so the launch finds its graph already
        // instantiated. The executable is shared; only the cache keys differ.
        //
        // Reachable widths are the usable widths at or below `max_batch` plus
        // the smallest usable width at or above it: every padded candidate for
        // a cohort of at most `max_batch` lanes is at most that width, and a
        // decomposition only uses widths no wider than the cohort. A boot never
        // instantiates a graph only a wider wave could reach.
        let cap = max_batch.max(1);
        let usable = crate::serve::usable_widths(model, excluded);
        let mut reachable: Vec<usize> = usable
            .iter()
            .copied()
            .filter(|width| *width <= cap)
            .collect();
        if let Some(next) = usable.iter().copied().find(|width| *width >= cap) {
            if !reachable.contains(&next) {
                reachable.push(next);
            }
        }
        for width in reachable {
            let Some(name) = crate::serve::decode_graph_for(model, width) else {
                continue;
            };
            rungs.push(Rung {
                name,
                width,
                live_rows: (1..=width.min(cap)).collect(),
            });
        }
        rungs.sort_by(|a, b| (a.width, &a.name).cmp(&(b.width, &b.name)));
        return rungs;
    }
    for lanes in 1..=max_batch.max(1) {
        // The serving path launches a wide wave as the package's exact widths
        // (`dense_graph_groups`), or as one padded width covering the cohort
        // (`--decode-wave padded`). A live-row count that grouping does not
        // select would instantiate a graph no request can reach, so plan from
        // the groups themselves.
        for group in crate::serve::decode_graph_groups_with(model, lanes, wave, excluded) {
            // The exact-width ladder's group size is the launch's live-row
            // count. A padded launch's group is the covering graph width, not
            // its live-row count, so every lane count that selects a graph
            // seeds it.
            let live_rows = if wave.padded() { lanes } else { group };
            let Some(name) = crate::serve::decode_graph_for(model, group) else {
                continue;
            };
            let Some(width) = name
                .strip_prefix("decode")
                .and_then(|suffix| suffix.parse::<usize>().ok())
                .filter(|width| *width > 0)
            else {
                continue;
            };
            match rungs.iter().position(|rung| rung.name == name) {
                Some(index) => rungs[index].live_rows.push(live_rows),
                None => rungs.push(Rung {
                    name,
                    width,
                    live_rows: vec![live_rows],
                }),
            }
        }
    }
    rungs.sort_by(|a, b| (a.width, &a.name).cmp(&(b.width, &b.name)));
    for rung in &mut rungs {
        rung.live_rows.sort_unstable();
        rung.live_rows.dedup();
    }
    rungs
}

/// Graph-cache key for a decode graph, with the request suffix when the graph
/// cache is keyed per decode-attention plan.
pub(crate) fn cache_key(name: &str, decode: Option<Request>) -> String {
    match decode {
        Some(request) => format!("{name}#{}", request.cache_key()),
        None => name.to_string(),
    }
}

/// Every position bucket a boot-time request can select, ascending.
///
/// An unknown sequence window (`0`) seeds the whole bounded key space, matching
/// [`position_bucket`]'s maximum.
pub(crate) fn boot_buckets(max_sequence_tokens: u64) -> Vec<u64> {
    let target = if max_sequence_tokens == 0 {
        1 << 20
    } else {
        position_bucket(max_sequence_tokens.max(1))
    };
    let mut buckets = Vec::new();
    let mut bucket = 1u64;
    while bucket <= target {
        buckets.push(bucket);
        bucket <<= 1;
    }
    buckets
}

/// The graph-cache keys a boot must seed for one graph.
///
/// Graphs without a decode-attention plan keep the bare name; graphs with one
/// are keyed per boot bucket and keep the request's live-row and packed-row
/// distinction.
pub(crate) fn keys(name: &str, decode: Option<Request>, buckets: &[u64]) -> Vec<String> {
    match decode {
        None => vec![name.to_string()],
        Some(request) => buckets
            .iter()
            .map(|bucket| cache_key(name, Some(request.with_final_pos(*bucket))))
            .collect(),
    }
}

/// Every cache key a boot seeds for one rung.
///
/// The rung's one executable is shared by every live-row count that reaches
/// it: `Request::live_rows` selects only `decode1`'s row-0 GEMV variant, and
/// `decode_graph_for` selects `decode1` for exactly one lane. Every other
/// count still needs its own key because the count is part of
/// [`Request::cache_key`]. A sparse package proves the point: a lone `decode4`
/// serves one, two and three lanes through the same executable, so seeding only
/// its first row would leave those first waves on the lazy builder.
pub(crate) fn rung_keys(
    name: &str,
    decode: Option<Request>,
    live_rows: &[usize],
    buckets: &[u64],
) -> Vec<String> {
    match decode {
        None => vec![name.to_string()],
        Some(request) => live_rows
            .iter()
            .flat_map(|rows| keys(name, Some(request.with_live_rows(*rows)), buckets))
            .collect(),
    }
}

/// What the M22 plan does across the positions one cache bucket covers.
///
/// The graph cache key names only the position bucket, not the exact position,
/// so a bucket may share one executable only when every position in its range
/// selects the same plan. A bucket's range is `(bucket / 2, bucket]` (with
/// position 0 counted in bucket 1). `decode_plan_geometries` compares the plan
/// at both ends of that range; the split count is monotonic in position, so
/// equal endpoints mean the whole range is equal.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum BucketPlan {
    /// Every position keeps the package's split/combine pair.
    Empty,
    /// Every position selects this plan geometry.
    Constant(String),
    /// Positions inside the bucket select different geometries, so one
    /// executable cannot serve the bucket. The bucket stays lazy.
    Varies,
}

impl BucketPlan {
    /// Geometry of an executable built at the bucket's largest position.
    fn geometry(&self) -> Option<&str> {
        match self {
            Self::Empty => None,
            Self::Constant(geometry) => Some(geometry),
            Self::Varies => None,
        }
    }

    /// Whether every request the bucket can receive runs exactly this plan.
    fn is_stable(&self) -> bool {
        !matches!(self, Self::Varies)
    }
}

/// Classify one bucket from the plan geometry at its lowest and highest
/// position. `None` means that position keeps the package's split/combine pair.
/// Used by `session::decode_plan_geometries` and its tests so the boot and the
/// regression cannot disagree on what "stable across the bucket" means.
pub(crate) fn bucket_plan(low: Option<&str>, high: Option<&str>) -> BucketPlan {
    match (low, high) {
        (None, None) => BucketPlan::Empty,
        (Some(low), Some(high)) if low == high => BucketPlan::Constant(high.to_string()),
        _ => BucketPlan::Varies,
    }
}

/// The bucket to build and the buckets that may share its executable.
///
/// The boot builds at the largest bucket whose plan is stable across its own
/// position range, then seeds only the other stable buckets with the same
/// geometry. A bucket whose plan varies across its range is never seeded: its
/// cache key would make some of its requests run a plan their position did not
/// select, which is the steady-state decode regression the ladder must not
/// cause. If no bucket is stable, there is no executable worth building and the
/// rung stays on the old lazy path.
pub(crate) fn boot_plan(buckets: &[u64], plans: &[BucketPlan]) -> Option<(usize, Vec<u64>)> {
    debug_assert_eq!(buckets.len(), plans.len());
    let build = plans.iter().rposition(BucketPlan::is_stable)?;
    let geometry = plans[build].geometry();
    let seeded = buckets
        .iter()
        .zip(plans)
        .filter(|(_, plan)| plan.is_stable() && plan.geometry() == geometry)
        .map(|(bucket, _)| *bucket)
        .collect();
    Some((build, seeded))
}

/// Memory the first graph of a ladder must be able to claim. Instrumentation
/// makes the floor observable; the allocator margin is the real gate.
pub(crate) const FIRST_GRAPH_FLOOR: u64 = 64 << 20;

/// Why a ladder does not fit in free device memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FitRefusal {
    pub rung: usize,
    pub remaining: usize,
    pub wanted: u64,
    pub available: u64,
    /// True when the check ran after a graph was instantiated.
    pub after_build: bool,
}

impl FitRefusal {
    pub(crate) fn reason(&self, margin: u64) -> String {
        const MIB: f64 = 1024.0 * 1024.0;
        const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
        if self.after_build {
            return format!(
                "decode ladder rung {}: only {:.1} MiB is free after instantiation, \
                 below the {:.1} GiB allocator margin",
                self.rung,
                self.available as f64 / MIB,
                margin as f64 / GIB,
            );
        }
        format!(
            "decode ladder rung {}: needs about {:.1} MiB for {} remaining rung(s), \
             but only {:.1} MiB is free above the {:.1} GiB allocator margin",
            self.rung,
            self.wanted as f64 / MIB,
            self.remaining,
            self.available as f64 / MIB,
            margin as f64 / GIB,
        )
    }
}

/// Whether `remaining` graphs, each about `per_graph` bytes, fit above `margin`.
///
/// `rung` is the index being considered; the whole remaining run needs room,
/// so the gate is conservative by construction.
pub(crate) fn fits(
    free: u64,
    margin: u64,
    per_graph: u64,
    rung: usize,
    remaining: usize,
) -> Result<(), FitRefusal> {
    let available = free.saturating_sub(margin);
    let wanted = per_graph
        .max(FIRST_GRAPH_FLOOR)
        .saturating_mul(remaining as u64);
    if wanted > available {
        Err(FitRefusal {
            rung,
            remaining,
            wanted,
            available,
            after_build: false,
        })
    } else {
        Ok(())
    }
}

/// Whether the ladder still holds `margin` free after a graph was instantiated.
///
/// The pre-build check uses a floor or a running mean; the driver's actual
/// resident cost can exceed it. The boot calls this immediately after every
/// build and again before it reports success, so a ladder that crosses the
/// margin is rolled back instead of being kept with a line that claims the
/// margin is held.
pub(crate) fn fits_after(free: u64, margin: u64, rung: usize) -> Result<(), FitRefusal> {
    if free < margin {
        Err(FitRefusal {
            rung,
            remaining: 0,
            wanted: margin,
            available: free,
            after_build: true,
        })
    } else {
        Ok(())
    }
}

/// Mean cost of a built graph, floored before any graph has been measured.
pub(crate) fn per_graph(spent: u64, built: usize) -> u64 {
    if built == 0 {
        FIRST_GRAPH_FLOOR
    } else {
        (spent / built as u64).max(FIRST_GRAPH_FLOOR)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    fn model(names: &[&str]) -> ember_core::ModelContract {
        ember_core::ModelContract {
            version: 0,
            vocabulary: 0,
            vision: Default::default(),
            cache: Default::default(),
            frontend: Default::default(),
            audio: None,
            graphs: names
                .iter()
                .map(|name| ember_core::GraphContract {
                    name: (*name).to_string(),
                    kind: 5,
                    state_rows_per_request: 1,
                    draft_cursor_lag: None,
                    pending_token: None,
                    inputs: Vec::new(),
                })
                .collect(),
        }
    }

    #[test]
    fn rungs_are_the_reachable_captured_widths() {
        let m = model(&[
            "init1",
            "prefill64",
            "decode1",
            "decode2",
            "decode4",
            "decode8",
            "decode16",
            "decode32",
        ]);
        let rungs = rungs(&m, 32, crate::serve::DecodeWave::Batched);
        let widths: Vec<usize> = rungs.iter().map(|rung| rung.width).collect();
        assert_eq!(widths, vec![1, 2, 4, 8, 16, 32]);

        let live = |name: &str| {
            rungs
                .iter()
                .find(|rung| rung.name == name)
                .map(|rung| rung.live_rows.clone())
                .unwrap()
        };
        assert_eq!(live("decode4"), vec![4]);
        assert_eq!(live("decode8"), vec![8]);
        assert_eq!(live("decode32"), vec![32]);
    }

    #[test]
    fn a_31_lane_boot_does_not_instantiate_the_32_width() {
        let m = model(&[
            "init1",
            "prefill64",
            "decode1",
            "decode2",
            "decode4",
            "decode8",
            "decode16",
            "decode32",
        ]);
        // A 31-lane wave launches as 16+8+4+2+1; decode32 is reachable only at
        // 32 lanes, so a 31-lane boot must not spend memory on it.
        let rungs = rungs(&m, 31, crate::serve::DecodeWave::Batched);
        let widths: Vec<usize> = rungs.iter().map(|rung| rung.width).collect();
        assert_eq!(widths, vec![1, 2, 4, 8, 16]);
        let boot = rungs.iter().find(|rung| rung.name == "decode16").unwrap();
        assert_eq!(boot.live_rows, vec![16]);
    }

    #[test]
    fn a_cover_boot_seeds_every_launch_the_policy_can_choose() {
        let m = model(&[
            "init1",
            "prefill64",
            "decode1",
            "decode2",
            "decode4",
            "decode8",
            "decode16",
            "decode32",
        ]);
        let planned = rungs(&m, 32, crate::serve::DecodeWave::Cover);
        let widths: Vec<usize> = planned.iter().map(|rung| rung.width).collect();
        assert_eq!(widths, vec![1, 2, 4, 8, 16, 32]);
        // The cover can launch a width for any live count up to it (a padded
        // launch). Every such key must be seeded or the launch would build its
        // graph on the request path.
        for rung in &planned {
            assert_eq!(
                rung.live_rows,
                (1..=rung.width).collect::<Vec<_>>(),
                "{} must seed every live row it can cover",
                rung.name
            );
        }
        // An excluded width is not a rung: the cover never launches it.
        let excluded = crate::serve::DecodeExclusions::parse("8").expect("8");
        let planned = rungs_with(&m, 32, crate::serve::DecodeWave::Cover, &excluded);
        let widths: Vec<usize> = planned.iter().map(|rung| rung.width).collect();
        assert_eq!(widths, vec![1, 2, 4, 16, 32]);
        // A narrow boot does not instantiate a width only a wider wave can
        // reach. At `--max-batch 8` the largest padded candidate is `decode8`
        // (or `decode16` when width 8 is excluded); `decode32` is unreachable.
        let planned = rungs(&m, 8, crate::serve::DecodeWave::Cover);
        let widths: Vec<usize> = planned.iter().map(|rung| rung.width).collect();
        assert_eq!(widths, vec![1, 2, 4, 8]);
        let planned = rungs_with(&m, 8, crate::serve::DecodeWave::Cover, &excluded);
        let widths: Vec<usize> = planned.iter().map(|rung| rung.width).collect();
        assert_eq!(widths, vec![1, 2, 4, 16]);
        for rung in &planned {
            assert!(
                rung.live_rows.iter().all(|rows| *rows <= 8),
                "{} must seed only reachable live counts",
                rung.name
            );
        }
    }

    #[test]
    fn one_lane_boot_only_reaches_decode1() {
        let m = model(&[
            "init1",
            "prefill64",
            "decode1",
            "decode2",
            "decode4",
            "decode8",
            "decode16",
            "decode32",
        ]);
        let rungs = rungs(&m, 1, crate::serve::DecodeWave::Batched);
        assert_eq!(rungs.len(), 1);
        assert_eq!(rungs[0].name, "decode1");
        assert_eq!(rungs[0].live_rows, vec![1]);
    }

    #[test]
    fn a_wide_only_package_uses_its_only_graph_for_short_waves() {
        let m = model(&["decode4"]);
        let rungs = rungs(&m, 3, crate::serve::DecodeWave::Batched);
        assert_eq!(rungs.len(), 1);
        assert_eq!(rungs[0].name, "decode4");
        assert_eq!(rungs[0].width, 4);
        assert_eq!(rungs[0].live_rows, vec![1, 2, 3]);
    }

    #[test]
    fn a_sparse_rung_seeds_every_live_row_key() {
        let m = model(&["decode4"]);
        let rungs = rungs(&m, 4, crate::serve::DecodeWave::Batched);
        assert_eq!(rungs.len(), 1);
        assert_eq!(rungs[0].live_rows, vec![1, 2, 3, 4]);

        let buckets = boot_buckets(4096);
        let boot = Request::new(*buckets.last().unwrap(), 1);
        let seeded = rung_keys("decode4", Some(boot), &rungs[0].live_rows, &buckets);
        assert_eq!(seeded.len(), rungs[0].live_rows.len() * buckets.len());
        for rows in 1..=4usize {
            for bucket in &buckets {
                let request = Request::new(*bucket, rows);
                assert!(
                    seeded.contains(&cache_key("decode4", Some(request))),
                    "decode4 live row {rows} in bucket {bucket} was not seeded"
                );
            }
        }
    }

    #[test]
    fn decode1_never_carries_more_than_one_live_row() {
        // `Request::row0` is the only live-row-dependent build choice, and it
        // requires the `decode1` name plus one lane. That is what makes one
        // executable per rung safe for every other live-row key.
        let m = model(&["decode1"]);
        let rungs = rungs(&m, 32, crate::serve::DecodeWave::Batched);
        assert_eq!(rungs.len(), 1);
        assert_eq!(rungs[0].name, "decode1");
        assert_eq!(rungs[0].live_rows, vec![1]);
        let boot_pos = 1 << 20;
        assert!(Request::new(boot_pos, 1).row0("decode1", 8));
        assert!(!Request::new(boot_pos, 2).row0("decode1", 8));
    }

    #[test]
    fn non_numeric_decode_names_are_not_ladder_rungs() {
        let m = model(&["decode_step", "decode_finish"]);
        assert!(rungs(&m, 4, crate::serve::DecodeWave::Batched).is_empty());
    }

    #[test]
    fn boot_buckets_are_powers_of_two_up_to_the_declared_window() {
        assert_eq!(
            boot_buckets(4096),
            vec![1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096]
        );
        assert_eq!(*boot_buckets(0).last().unwrap(), 1 << 20);
    }

    #[test]
    fn every_captured_width_has_a_warm_first_wave() {
        let m = model(&[
            "init1",
            "prefill64",
            "decode1",
            "decode2",
            "decode4",
            "decode8",
            "decode16",
            "decode32",
        ]);
        let rungs = rungs(&m, 32, crate::serve::DecodeWave::Batched);
        let buckets = boot_buckets(4096);
        // These graphs carry no split/combine nodes, so every bucket has the
        // same (empty) plan and the boot seeds all of them.
        let plans = vec![BucketPlan::Empty; buckets.len()];
        let (build_index, seeded_buckets) = boot_plan(&buckets, &plans).expect("empty plans");
        assert_eq!(build_index, buckets.len() - 1);
        assert_eq!(seeded_buckets, buckets);
        let boot_pos = buckets[build_index];

        // Seed exactly as the boot does: one representative executable per
        // rung, then every live-row/position key `rung_keys` derives from it.
        let mut seeded: BTreeMap<String, usize> = BTreeMap::new();
        for rung in &rungs {
            let representative = rung.live_rows[0];
            let boot = Request::new(boot_pos, representative);
            let exec = rung.width;
            for key in rung_keys(&rung.name, Some(boot), &rung.live_rows, &seeded_buckets) {
                seeded.insert(key, exec);
            }
        }

        for lanes in 1..=32 {
            for group in crate::serve::dense_graph_groups(&m, lanes) {
                let name = crate::serve::decode_graph_for(&m, group).unwrap();
                let width = name
                    .strip_prefix("decode")
                    .and_then(|suffix| suffix.parse::<usize>().ok())
                    .unwrap();
                for bucket in &seeded_buckets {
                    let request = Request::new(*bucket, group);
                    assert_eq!(
                        seeded.get(&cache_key(&name, Some(request))).copied(),
                        Some(width),
                        "no cold build for {name} at {group} lanes in bucket {bucket}"
                    );
                }
            }
        }
    }

    #[test]
    fn buckets_with_a_different_m22_plan_stay_lazy() {
        let buckets = [1, 2, 4, 8];
        let constant = |geometry: &str| BucketPlan::Constant(geometry.to_string());
        // The boot builds at bucket 8. Buckets 1 and 2 share that plan; bucket
        // 4 has a different split count and must not be aliased to it.
        let plans = [
            constant("full=16"),
            constant("full=16"),
            constant("full=8"),
            constant("full=16"),
        ];
        let (build, seeded) = boot_plan(&buckets, &plans).expect("a stable bucket");
        assert_eq!(build, 3);
        assert_eq!(seeded, vec![1, 2, 8]);

        // No plan at any bucket: one executable is position-independent.
        let empty: Vec<BucketPlan> = vec![BucketPlan::Empty; buckets.len()];
        let (build, seeded) = boot_plan(&buckets, &empty).expect("empty plans");
        assert_eq!(build, 3);
        assert_eq!(seeded, buckets);

        // A bucket whose plan is non-empty must not inherit an empty-plan boot.
        let mixed = [
            constant("full=16"),
            BucketPlan::Empty,
            BucketPlan::Empty,
            BucketPlan::Empty,
        ];
        let (build, seeded) = boot_plan(&buckets, &mixed).expect("an empty boot");
        assert_eq!(build, 3);
        assert_eq!(seeded, vec![2, 4, 8]);

        // A plan that varies inside its bucket is never seeded. The boot moves
        // to the largest stable bucket instead.
        let varying = [
            constant("full=16"),
            BucketPlan::Varies,
            BucketPlan::Varies,
            BucketPlan::Varies,
        ];
        let (build, seeded) = boot_plan(&buckets, &varying).expect("bucket 1 is stable");
        assert_eq!(build, 0);
        assert_eq!(seeded, vec![1]);
        let all_varying = vec![BucketPlan::Varies; buckets.len()];
        assert_eq!(boot_plan(&buckets, &all_varying), None);
    }

    #[test]
    fn a_bucket_is_stable_only_when_both_ends_select_the_same_plan() {
        assert_eq!(bucket_plan(None, None), BucketPlan::Empty);
        assert_eq!(
            bucket_plan(Some("full=16"), Some("full=16")),
            BucketPlan::Constant("full=16".to_string())
        );
        assert_eq!(
            bucket_plan(Some("full=16"), Some("full=32")),
            BucketPlan::Varies
        );
        // A mixed empty/non-empty bucket cannot be represented by one
        // executable; fail closed.
        assert_eq!(bucket_plan(None, Some("full=16")), BucketPlan::Varies);
        assert_eq!(bucket_plan(Some("full=16"), None), BucketPlan::Varies);
    }

    #[test]
    fn keys_without_decode_attention_are_the_bare_name() {
        assert_eq!(keys("decode4", None, &[1, 2, 4]), vec!["decode4"]);
        assert_eq!(
            rung_keys("decode4", None, &[1, 2, 3], &[1, 2, 4]),
            vec!["decode4"]
        );
    }

    #[test]
    fn m22_boot_does_not_alias_short_buckets_to_the_largest_plan() {
        let buckets = boot_buckets(4096);
        let splits = |pos: u64| crate::decode_attn::splits(512, 0, pos);
        // Classify each bucket exactly as `decode_plan_geometries` does: the
        // plan must be constant across the bucket's whole range, not just at
        // its largest position.
        let plans: Vec<BucketPlan> = buckets
            .iter()
            .map(|bucket| {
                let low = if *bucket <= 1 { 0 } else { bucket / 2 + 1 };
                let low_splits = splits(low);
                let high_splits = splits(*bucket);
                let low_geometry = format!("full={low_splits}");
                let high_geometry = format!("full={high_splits}");
                bucket_plan(Some(&low_geometry), Some(&high_geometry))
            })
            .collect();
        let (build, seeded) = boot_plan(&buckets, &plans).expect("a stable bucket");
        // Buckets up to 1,024 keep the 16-split plan for every position they
        // cover. Buckets 2,048 (17..32 splits) and 4,096 (33..64) vary inside
        // their own range, so they must stay lazy and are not aliased to any
        // single executable.
        assert_eq!(buckets[build], 1024);
        assert_eq!(splits(1024), 16);
        assert_eq!(splits(2048), 32);
        assert_eq!(splits(4096), 64);
        assert_eq!(
            seeded,
            buckets
                .iter()
                .copied()
                .filter(|bucket| *bucket <= 1024)
                .collect::<Vec<_>>()
        );
        assert!(!seeded.contains(&2048));
        assert!(!seeded.contains(&4096));
    }

    #[test]
    fn packed_rows_is_part_of_the_key() {
        let dense = Request::new(128, 4);
        let packed = Request::packed_for_test(128, 4);
        assert_ne!(
            cache_key("decode4", Some(dense)),
            cache_key("decode4", Some(packed))
        );
    }

    #[test]
    fn memory_gate_refuses_below_the_margin() {
        let refusal = fits(2 << 30, 2 << 30, 0, 0, 1).unwrap_err();
        assert_eq!(refusal.rung, 0);
        assert_eq!(refusal.remaining, 1);
        assert_eq!(refusal.available, 0);
        assert_eq!(refusal.wanted, FIRST_GRAPH_FLOOR);
        assert!(refusal.reason(2 << 30).contains("MiB"));
    }

    #[test]
    fn memory_gate_accepts_exactly_the_floor() {
        let margin = 2 << 30;
        assert!(fits(FIRST_GRAPH_FLOOR + margin, margin, 0, 0, 1).is_ok());
    }

    #[test]
    fn a_build_that_crosses_the_margin_is_refused_after_the_fact() {
        let margin = 2 << 30;
        let refusal = fits_after(margin - 1, margin, 3).unwrap_err();
        assert_eq!(refusal.rung, 3);
        assert_eq!(refusal.remaining, 0);
        assert_eq!(refusal.available, margin - 1);
        assert_eq!(refusal.wanted, margin);
        assert!(refusal.after_build);
        assert!(refusal.reason(margin).contains("after instantiation"));

        assert!(fits_after(margin, margin, 3).is_ok());
        assert!(fits_after(margin + 1, margin, 3).is_ok());
    }

    #[test]
    fn measured_graph_cost_has_a_floor_and_a_mean() {
        assert_eq!(per_graph(300 << 20, 3), 100 << 20);
        assert_eq!(per_graph(0, 2), FIRST_GRAPH_FLOOR);
    }
}
