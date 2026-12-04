//! The prefill ladder of a package that declares `TERMINAL_PREFILL` graphs.
use super::prefill_chunk_tests::graph;
use super::{capacity_of, is_ladder_prefill, kind, prefill_buckets};
use ember_core::GraphContract;

const WIDTHS: [usize; 7] = [256, 512, 1024, 2048, 4096, 6144, 8192];

/// An upstream terminal export: `prefill128` has no twin (the catalog's
/// terminal window is 128), every wider rung is an encoder-only `prefill<cap>`
/// with a full `terminal_prefill<cap>` twin, and the piped 8,192 rung is
/// encoder-only too.
fn terminal_export(suffix: &str) -> Vec<GraphContract> {
    let mut graphs = vec![
        graph("init1", kind::INIT),
        graph(&format!("prefill128{suffix}"), kind::PREFILL),
    ];
    for width in WIDTHS {
        graphs.push(graph(&format!("prefill{width}{suffix}"), kind::PREFILL));
        graphs.push(graph(
            &format!("terminal_prefill{width}{suffix}"),
            kind::TERMINAL_PREFILL,
        ));
    }
    graphs.push(graph(&format!("prefill8192-pipe{suffix}"), kind::PREFILL));
    graphs.push(graph("snapshot1", kind::SNAPSHOT));
    graphs.push(graph("decode1", kind::DECODE));
    graphs
}

fn rungs(prefix: &str, suffix: &str) -> Vec<(usize, String)> {
    std::iter::once((128, format!("prefill128{suffix}")))
        .chain(WIDTHS.map(|width| (width, format!("{prefix}{width}{suffix}"))))
        .collect()
}

#[test]
fn a_terminal_prefill_name_declares_its_capacity() {
    assert_eq!(capacity_of("terminal_prefill8192"), Some(8192));
    assert_eq!(capacity_of("terminal_prefill256-no-mtp"), Some(256));
    assert_eq!(capacity_of("prefill1024"), Some(1024));
    assert_eq!(capacity_of("terminal_decode1"), None);
}

/// Every bucket wider than 128 is the terminal twin; the encoder-only graphs
/// and the piped rung are never a rung, with or without MTP twins.
#[test]
fn a_terminal_export_ladders_on_its_terminal_twins() {
    for suffix in ["", "-no-mtp"] {
        let graphs = terminal_export(suffix);
        assert_eq!(prefill_buckets(&graphs), rungs("terminal_prefill", suffix));
        for graph in &graphs {
            let rung =
                graph.kind == kind::TERMINAL_PREFILL || graph.name == format!("prefill128{suffix}");
            assert_eq!(is_ladder_prefill(&graphs, graph), rung, "{}", graph.name);
        }
    }
}

/// A package with no terminal graph keeps every ordinary rung, the piped one
/// included.
#[test]
fn a_package_without_terminal_graphs_keeps_its_buckets() {
    let graphs: Vec<GraphContract> = terminal_export("")
        .into_iter()
        .filter(|graph| graph.kind != kind::TERMINAL_PREFILL)
        .collect();
    let mut expected = rungs("prefill", "");
    expected.push((8192, "prefill8192-pipe".to_string()));
    expected.sort();
    assert_eq!(prefill_buckets(&graphs), expected);
    assert!(graphs
        .iter()
        .filter(|graph| graph.kind == kind::PREFILL)
        .all(|graph| is_ladder_prefill(&graphs, graph)));
}
