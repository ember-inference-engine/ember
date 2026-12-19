//! CPU integration on the official TP4 graph companions. `extract_frames.py`
//! verifies the primary/publisher pins and stored chunks; no weights or driver.
use super::*;
use ember_core::rank::{schedule::RankSchedule, LowerContext, RankGraph};
use ember_core::Package;
use std::{env, fs, path::PathBuf};

fn slots(graph: &Graph) -> Vec<&Record> {
    graph
        .records
        .iter()
        .filter(|r| !matches!(r, Record::Edge(_)))
        .collect()
}

fn kernel(r: &Record) -> &Node {
    let Record::Node(n) = r else {
        panic!("expected kernel")
    };
    n
}

fn word(bytes: &[u8]) -> u64 {
    u64::from_le_bytes(bytes.try_into().unwrap())
}

// Check every signed argument used by the first two grouped kernels against
// their independent producer recipes, not against the planner's own bindings.
fn check_replacement(old: &[&Record], edit: &Edit, actual: &Node, catalog: &[CatalogRow]) {
    let src = |i: usize| kernel(old[edit.sources[i].node]);
    let arg = |i, j: usize| src(i).args[j].as_slice();
    let expected = if edit.sources.len() == 4 {
        let expected = vec![
            arg(0, 0),
            arg(0, 1),
            arg(3, 1),
            &arg(1, 1)[504..512],
            &arg(2, 1)[504..512],
        ];
        assert_eq!(arg(0, 2), (4096u32 * 24).to_le_bytes());
        assert_eq!(arg(3, 2), (4096u32 * 80).to_le_bytes());
        assert_eq!(word(&arg(1, 1)[512..520]), word(expected[1]));
        assert_eq!(word(&arg(2, 1)[512..520]), word(expected[1]) + 24);
        let mut spans: Vec<_> = expected
            .iter()
            .zip([52, 12, 40, 6, 6])
            .map(|(p, n)| (word(p), word(p) + 4096 * 4 * n))
            .collect();
        spans.sort_unstable();
        assert!(spans.windows(2).all(|w| w[0].1 <= w[1].0));
        assert_eq!(
            (actual.grid, actual.block, actual.shared),
            ([512, 1, 1], [256, 1, 1], 0)
        );
        expected
    } else {
        assert_eq!(edit.sources.len(), 2);
        assert_eq!(
            (actual.grid, actual.block, actual.shared),
            ([768, 1, 1], [160, 1, 1], 2560)
        );
        [
            (0, 0),
            (0, 1),
            (0, 2),
            (0, 3),
            (1, 1),
            (1, 2),
            (1, 3),
            (0, 8),
            (0, 6),
            (0, 7),
        ]
        .into_iter()
        .map(|(i, j)| arg(i, j))
        .collect()
    };
    assert!(actual.args.iter().map(Vec::as_slice).eq(expected));
    assert_eq!(actual.slots, src(0).slots);
    let row = &catalog[actual.catalog as usize];
    assert_eq!(row.function, edit.entry);
    assert_eq!(row.attrs, catalog[src(0).catalog as usize].attrs);
}

fn check_quotient(old: &Graph, plan: &GraphPlan, edits: &[&Edit], catalog: &[CatalogRow]) {
    let before = slots(old);
    let after = slots(&plan.graph);
    assert_eq!(plan.receipts.len(), edits.len());
    let mut mapped = vec![None; before.len()];
    for (e, r) in edits.iter().zip(&plan.receipts) {
        assert!(
            r.fused
                && r.sources
                    .iter()
                    .map(|s| s.node)
                    .eq(e.sources.iter().map(|s| s.node))
        );
        check_replacement(&before, e, kernel(after[r.replacement_node]), catalog);
        for s in &e.sources {
            assert!(mapped[s.node].replace(r.replacement_node).is_none());
        }
    }
    let mut unchanged = after.iter().enumerate().filter(|(_, r)| match r {
        Record::Node(n) => !catalog[n.catalog as usize]
            .module
            .starts_with(MODULE_PREFIX),
        _ => true,
    });
    for (r, slot) in before.iter().zip(&mut mapped) {
        if slot.is_none() {
            let (index, actual) = unchanged.next().expect("missing surviving record");
            assert_eq!(actual, r);
            *slot = Some(index);
        }
    }
    assert!(unchanged.next().is_none());
    let edges: BTreeSet<_> = old
        .edges()
        .filter_map(|e| {
            let f = mapped[e.from as usize].unwrap() as u64;
            let t = mapped[e.to as usize].unwrap() as u64;
            (f != t).then_some((f, t, e.tag))
        })
        .collect();
    assert_eq!(plan.graph.edges().count(), edges.len());
    assert!(plan
        .graph
        .edges()
        .all(|e| edges.contains(&(e.from, e.to, e.tag))));
}

#[test]
#[ignore = "requires PKG, FRAMES, OV_PREFIX, OV_FULL and OV_QB"]
fn official_group() -> Result<()> {
    let dir = |name| PathBuf::from(env::var_os(name).unwrap_or_else(|| panic!("set {name}")));
    let pkg = dir("PKG");
    let frames = dir("FRAMES");
    let primary = pkg.join("model.safetensors");
    let digest = sha256_hex(&fs::read(&primary)?);
    let pack = Package::open(&primary)?;
    let meta = pack.metadata()?;
    let payload = meta.as_payload2().unwrap();
    let profile: serde_json::Value =
        serde_json::from_slice(&fs::read(pkg.join("publisher.json"))?)?;
    let key = serde_json::from_value(profile[0]["public_key"].clone())?;
    assert_eq!(payload.verify_signatures(&key)?, 6);
    let ranks = payload.rank_views();
    assert_eq!(ranks.len(), 4);
    let schedules = RankSchedule::for_payload2_world(ranks)?;
    for (arm, per_graph, graphs) in [("OV_PREFIX", 40, 4), ("OV_FULL", 40, 4), ("OV_QB", 4, 2)] {
        let overlay = Overlay::load(&dir(arm))?;
        assert_eq!(overlay.base_primary_sha256(), digest);
        overlay.check_target(&ranks[0].deployment_id, ranks.len())?;
        for (rank, v) in ranks.iter().enumerate() {
            let mut rows = v.directory.catalog.clone();
            overlay.install_catalog(rank, &mut rows)?;
            let ctx = LowerContext::new(
                rank,
                &v.directory,
                &ranks[0].directory,
                &schedules[rank],
                &v.tensors,
            );
            assert_eq!(overlay.graphs(rank).count(), graphs);
            for name in overlay.graphs(rank) {
                let g = RankGraph {
                    rank,
                    name: name.to_owned(),
                    row: v.directory.graph(name).unwrap().clone(),
                    binding: Some(v.graphs.iter().find(|b| b.name == name).unwrap().clone()),
                    bytes: fs::read(frames.join(format!("rank{rank}-{name}.bin")))?,
                };
                let old = g.lower(&ctx)?.graph;
                let edits: Vec<_> = overlay
                    .edits
                    .iter()
                    .filter(|e| e.rank == rank && e.graph == name)
                    .collect();
                assert_eq!(edits.len(), per_graph);
                let result = overlay.plan_graph(rank, name, &g.bytes, &old, &rows);
                if arm == "OV_FULL" {
                    let err = format!("{:#}", result.unwrap_err());
                    assert!(
                        err.contains("outside path") && err.contains("dependency cycle"),
                        "{err}"
                    );
                    if rank == 0 {
                        println!("{name}: {err}");
                    }
                } else {
                    check_quotient(&old, &result?.unwrap(), &edits, &rows);
                }
            }
        }
        println!(
            "{arm}: {} target groups, {} graph plans {}",
            4 * graphs * per_graph,
            4 * graphs,
            if arm == "OV_FULL" {
                "refused"
            } else {
                "accepted"
            }
        );
    }
    Ok(())
}
