//! The split ladder for a publisher's own frame. Moved out of `contract_stage.rs` unchanged.
use super::{default_ladder_split, kind, PackageContracts};
use crate::serve::PrefixExact;
use ember_core::{GraphContract, ModelContract};

fn graph(name: &str, kind: u64) -> GraphContract {
    GraphContract {
        pending_token: None,
        name: name.to_string(),
        kind,
        state_rows_per_request: 1,
        draft_cursor_lag: None,
        inputs: Vec::new(),
    }
}

fn package() -> PackageContracts {
    PackageContracts {
        path: "synthetic-split.safetensors".into(),
        model: ModelContract {
            version: 1,
            vocabulary: 1024,
            vision: Default::default(),
            cache: Default::default(),
            frontend: Default::default(),
            audio: None,
            graphs: vec![
                graph("init1", kind::INIT),
                graph("prefill64", kind::PREFILL),
                graph("prefill128", kind::PREFILL),
                graph("snapshot1", kind::SNAPSHOT),
                graph("restore1", kind::RESTORE),
                graph("decode1", kind::DECODE),
            ],
        },
        frontend: Default::default(),
        max_sequence_tokens: 4096,
        serving_page_tokens: 0,
        serving_concurrency: 0,
        serving_model_id: String::new(),
        serving_snapshots: 0,
        prefill_chunk_size: 0,
    }
}

#[test]
fn a_session_ladder_snapshots_the_prompt_boundary_once() {
    let (names, windows) =
        super::default_ladder_session(&package(), 300, 100, 0, 64, 256, PrefixExact::Off)
        .expect("a fresh session ladder");
    assert_eq!(windows.len(), names.len(), "one window per launch");
    let snapshots: Vec<(usize, Option<(usize, usize)>)> = names
        .iter()
        .enumerate()
        .filter(|(_, name)| name.starts_with("snapshot"))
        .map(|(at, _)| (at, windows[at]))
        .collect();
    assert_eq!(snapshots.len(), 1, "{names:?}");
    assert_eq!(
        snapshots[0].1, None,
        "the prompt split uses the prefill end"
    );
    let first_decode = names
        .iter()
        .position(|name| name.starts_with("decode"))
        .expect("the ladder samples");
    assert!(
        snapshots[0].0 < first_decode,
        "the split is the row's only write; a decode snapshot would move the \
         endpoint past the span the next turn repeats"
    );
}

#[test]
fn a_resumed_session_ladder_starts_its_suffix_at_the_cached_span() {
    let (names, windows) =
        super::default_ladder_session(&package(), 300, 40, 64, 64, 256, PrefixExact::Off)
        .expect("a resumed session ladder");
    assert_eq!(names.first().map(String::as_str), Some("restore1"));
    let first_prefill = names
        .iter()
        .position(|name| name.starts_with("prefill"))
        .expect("a suffix prefill");
    assert_eq!(
        windows[first_prefill],
        Some((64, 192)),
        "the first suffix chunk starts at the restored span"
    );
    let snapshots: Vec<Option<(usize, usize)>> = names
        .iter()
        .enumerate()
        .filter(|(_, name)| name.starts_with("snapshot"))
        .map(|(at, _)| windows[at])
        .collect();
    assert_eq!(
        snapshots,
        vec![None],
        "only the prompt split is checkpointed"
    );
}

/// A cache-able split request has one snapshot row. The plan must leave the
/// split checkpoint as the last snapshot: a planned trailing close writes
/// the same row at the prompt's end, so a store would advertise a span the
/// row does not hold (docs/54 D2(b), docs/68 H5). The plan is also checked
/// against the suffix prefill, not only against the decodes.
#[test]
fn a_cacheable_split_ladder_keeps_only_the_split_snapshot() {
    let (names, windows) = default_ladder_split(&package(), 300, 4, 256).unwrap();
    assert_eq!(windows.len(), names.len(), "one window per launch");
    let snapshots: Vec<usize> = names
        .iter()
        .enumerate()
        .filter(|(_, name)| name.starts_with("snapshot"))
        .map(|(at, _)| at)
        .collect();
    assert_eq!(snapshots.len(), 1, "{names:?}");
    let first_decode = names
        .iter()
        .position(|name| name.starts_with("decode"))
        .expect("the ladder samples");
    assert!(
        snapshots[0] < first_decode,
        "the split snapshot must precede every decode: {names:?}"
    );
    let last_prefill = names
        .iter()
        .rposition(|name| name.starts_with("prefill"))
        .expect("the ladder prefills");
    assert!(
        snapshots[0] < last_prefill,
        "the snapshot must precede the suffix prefill: {names:?}"
    );
}

/// A split ladder names the narrowest init, not the first one the exporter
/// declares. The reference contract lists `init32` before `init1`; the old
/// first-declared rule then gave a one-lane request the 32-row state graph,
/// while the plain and publisher ladders already named `init1`.
#[test]
fn a_split_ladder_uses_the_smallest_init_not_file_order() {
    let mut wide = package();
    wide.model.graphs.insert(0, graph("init32", kind::INIT));
    let (names, _) = default_ladder_split(&wide, 300, 2, 128).expect("a split ladder");
    assert_eq!(
        names.first().map(String::as_str),
        Some("init1"),
        "the split ladder must name the one-lane init: {names:?}"
    );
    let (names, _) = super::default_ladder_session(&wide, 300, 2, 0, 64, 256, PrefixExact::Off)
        .expect("a fresh session ladder");
    assert_eq!(
        names.first().map(String::as_str),
        Some("init1"),
        "the session ladder must name the one-lane init: {names:?}"
    );
}
