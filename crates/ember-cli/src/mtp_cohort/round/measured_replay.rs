//! Fixed-boundary receipt replay. Neither the executed graph nor its outcome
//! is a deserialized input. ML9/13 do not log confidence, EOS budget or every
//! sidecar transition: these are two explicit reconstructions, not a GPU run.
use super::*;
use serde_json::json;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;

#[derive(Deserialize)]
struct Curve {
    survival: Option<Vec<Option<f64>>>,
}

#[derive(Deserialize)]
struct Lane {
    slot: usize,
    speculable: Option<bool>,
    ceiling_assumption: Option<usize>,
    prior_curve: Option<Curve>,
    estimated_survival: Option<Vec<Option<f64>>>,
}

#[derive(Deserialize)]
struct Boundary {
    id: String,
    trained_boot: usize,
    width: usize,
    lanes: Vec<Lane>,
}

struct Catalogue {
    names: Vec<String>,
    shapes: Vec<WaveShape>,
    profile: ResolvedProfile,
}

fn catalogue(file: &Path) -> Catalogue {
    let widths: Vec<WidthPrice> =
        serde_json::from_reader(std::fs::File::open(file).unwrap()).unwrap();
    let mut names: Vec<String> = widths
        .iter()
        .flat_map(|w| {
            w.partitions
                .iter()
                .flat_map(|p| p.groups.iter().map(|g| &g.graph))
                .chain(w.splits.iter().map(|s| &s.graph))
                .filter(|n| n.as_str() != DENSE_PROFILE_GRAPH)
                .cloned()
        })
        .collect();
    names.sort_unstable();
    names.dedup();
    let shapes = names
        .iter()
        .map(|name| {
            let graph = ember_core::mtp::SpecGraph::from_name(name).expect("receipt graph name");
            WaveShape {
                batch: graph.batch,
                width: graph.width,
                packed: graph.packed,
                device_prefix: true,
                measured_us: None,
            }
        })
        .collect();
    // Offline resolution of the price rows, not a profile for a serving boot.
    let profile = WideProfile {
        version: PROFILE_VERSION,
        widths,
        package_key: "offline".into(),
        card_key: "offline".into(),
        dense_policy: "batched".into(),
    }
    .resolve(&names)
    .unwrap();
    Catalogue {
        names,
        shapes,
        profile,
    }
}

#[test]
#[ignore = "requires extracted ML9/13 pre-dispatch rows and held-out prices"]
fn replay_device_boundaries_with_production_selector() -> anyhow::Result<()> {
    let dir = std::path::PathBuf::from(std::env::var("WIDE_REPLAY_DIR")?);
    let cats = [
        catalogue(&dir.join("prices-1.json")),
        catalogue(&dir.join("prices-2.json")),
    ];
    let paired = catalogue(&dir.join("prices-paired.json"));
    let mut out = BufWriter::new(std::fs::File::create(dir.join("rust-decisions.jsonl"))?);
    let mut seen = [0usize; 2];
    for line in BufReader::new(std::fs::File::open(dir.join("decisions.jsonl"))?).lines() {
        let b: Boundary = serde_json::from_str(&line?)?;
        assert_eq!(b.width, b.lanes.len());
        seen[b.trained_boot - 1] += 1;
        for lower in [false, true] {
            let curves: Vec<[f64; 7]> = b
                .lanes
                .iter()
                .map(|lane| {
                    let src = if lower {
                        lane.estimated_survival.as_deref()
                    } else {
                        lane.prior_curve
                            .as_ref()
                            .and_then(|p| p.survival.as_deref())
                    }
                    .unwrap_or_default();
                    std::array::from_fn(|i| src.get(i).copied().flatten().unwrap_or(0.0))
                })
                .collect();
            let lanes: Vec<_> = b
                .lanes
                .iter()
                .zip(&curves)
                .map(|(l, curve)| WaveLane {
                    ceiling: l.ceiling_assumption.unwrap_or(1),
                    forecast: curve,
                    survival: curve,
                    speculable: l.speculable == Some(true),
                    skipped: 0,
                    width_one: false,
                })
                .collect();
            for (prices, cat) in [("heldout", &cats[b.trained_boot - 1]), ("paired", &paired)] {
                let input = WaveInput {
                    lanes: &lanes,
                    shapes: &cat.shapes,
                    dense_us: &[],
                    allow_dense_complement: true,
                    alpha: 1.0,
                    output_token_value: crate::mtp_serve::OUTPUT_TOKEN_VALUE,
                    decode_age_price: crate::mtp_serve::DECODE_AGE_PRICE,
                    force_after: crate::mtp_cohort::MAX_COHORT_SKIP_ROUNDS,
                };
                let plan = plan_profiled_round(&input, b.width, &cat.profile);
                let mut covered = 0u64;
                let groups: Vec<_> = plan.groups.iter().map(|g| {
                assert_eq!(g.mask & covered, 0);
                covered |= g.mask;
                let slots: Vec<_> = b.lanes.iter().enumerate().filter(|(i,_)| g.mask & (1 << i) != 0)
                    .map(|(i,l)| [l.slot, g.lengths[i]]).collect();
                json!({"graph": g.shape.map_or("dense", |s| cat.names[s].as_str()), "slots_lengths": slots})
            }).collect();
                assert_eq!(covered, lane_span(b.width));
                serde_json::to_writer(
                    &mut out,
                    &json!({"id": b.id, "prices": prices, "curve": if lower {"lower"} else {"point"},
                "groups": groups, "forecast_tokens": plan.expected_tokens, "estimated_us": plan.serial_us}),
                )?;
                writeln!(out)?;
            }
        }
    }
    assert!(
        seen.iter().all(|n| *n > 0),
        "both held-out directions required"
    );
    out.flush()?;
    Ok(())
}
