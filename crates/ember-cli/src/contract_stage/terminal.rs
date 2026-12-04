//!
//! A terminal export splits each wide prefill rung in two. The ordinary
//! `prefill<cap>` is encoder-only: it consumes prompt rows into the cache but
//! skips the trailing decoder layers, the LM head, the resume hidden vector
//! and the draft context. Its `terminal_prefill<cap>` twin is complete. The
//! upstream scheduler launches encoder-only chunks while at least
//! [`TERMINAL_PREFILL_MIN_TOKENS`] prompt rows remain after them, and closes
//! the prompt with one terminal chunk of at least that many rows, which
//! rebuilds the sliding-window state the encoder-only chunks left out.
use super::*;

/// The fewest rows a terminal chunk rebuilds: the recipe default
/// `sliding_window + 1`, with DeepSeek V4's 128-token window.
///
/// Upstream carries it per graph as `GraphContract.terminal_prefill_min_tokens`
/// (field 10), a prepared-contract-4 field. Admission refuses contract 4 and
/// any nonzero field 10 (`payload2::validate_execution_shape`), so every
/// admitted terminal export is a contract-3 export that relies on this default.
pub(crate) const TERMINAL_PREFILL_MIN_TOKENS: usize = 129;

/// Re-cut every multi-chunk prefill segment of a terminal export the upstream
/// way: encoder-only `prefill<cap>` chunks, then one terminal chunk.
///
/// A segment is a maximal run of consecutive windowed prefill launches. It ends
/// where the state must be complete: before a snapshot, a decode, any other
/// non-prefill launch, or at the end of the ladder. Its cap is the widest window
/// the ladder already chose in it, so the chunk width (`--prefill-chunk`, the
/// joiner cap) is unchanged; at the default 128 chunk no window reaches the
/// 129-row minimum and the ladder keeps its all-complete launches.
///
/// Left unchanged (every chunk complete, as without deferral):
/// * a package with no `TERMINAL_PREFILL` graph;
/// * an image or audio ladder (`media`): upstream keeps a media span inside
///   one atomic chunk, and this runtime has no span placement to keep it there;
/// * the `--prefill-avoid-prefill256` diagnostic, which restores the legacy
///   final-chunk cut;
/// * a segment of one launch, a cap under the minimum, a segment mixing the
///   plain and `-no-mtp` variants, or one with no graph wide enough.
pub(super) fn defer_to_terminal_indexed(
    pkg: &PackageContracts,
    terminals: &TerminalIndex<'_>,
    buf_caps: &BufferCapacityIndex<'_>,
    graphs_by_name: &std::collections::HashMap<&str, &ember_core::GraphContract, FxBuildHasher>,
    names: &mut Vec<String>,
    windows: &mut Vec<Option<(usize, usize)>>,
    media: bool,
) {
    let graphs = &pkg.model.graphs;
    if media || crate::prefill_policy::avoid_prefill256_final() || !terminals.has_terminals {
        return;
    }
    let is_prefill_launch = |index: usize| {
        windows.get(index).copied().flatten().is_some()
            && graphs_by_name
                .get(names[index].as_str())
                .is_some_and(|graph| kind::is_prefill(graph.kind))
    };
    let mut out_names = Vec::with_capacity(names.len());
    let mut out_windows = Vec::with_capacity(windows.len());
    // Lazily pre-sorted `(capacity, name)` candidate tables for `no_mtp = false/true`.
    let mut cands: [Option<(Vec<(usize, &str)>, Vec<(usize, &str)>)>; 2] = [None, None];
    let mut index = 0;
    while index < names.len() {
        if !is_prefill_launch(index) {
            out_names.push(names[index].clone());
            out_windows.push(windows.get(index).copied().flatten());
            index += 1;
            continue;
        }
        let mut stop = index + 1;
        while stop < names.len() && is_prefill_launch(stop) {
            stop += 1;
        }
        match recut_segment(
            graphs,
            terminals,
            buf_caps,
            &mut cands,
            &names[index..stop],
            &windows[index..stop],
        ) {
            Some(launches) => {
                for (name, window) in launches {
                    out_names.push(name);
                    out_windows.push(Some(window));
                }
            }
            None => {
                out_names.extend_from_slice(&names[index..stop]);
                out_windows.extend_from_slice(&windows[index..stop]);
            }
        }
        index = stop;
    }
    *names = out_names;
    *windows = out_windows;
}

type VariantCands<'a> = (Vec<(usize, &'a str)>, Vec<(usize, &'a str)>);

fn variant_candidates<'a>(
    graphs: &'a [ember_core::GraphContract],
    terminals: &TerminalIndex<'_>,
    buf_caps: &BufferCapacityIndex<'_>,
    no_mtp: bool,
) -> VariantCands<'a> {
    let mut encoder = Vec::new();
    let mut terminal = Vec::new();
    for graph in graphs {
        if graph.name.ends_with("-no-mtp") != no_mtp
            || crate::prefill_policy::is_piped_prefill(&graph.name)
        {
            continue;
        }
        let is_enc = graph.kind == kind::PREFILL;
        let is_term = terminals.is_ladder_prefill(graph);
        if !is_enc && !is_term {
            continue;
        }
        let Some(named) = capacity_of(&graph.name) else {
            continue;
        };
        let staged = buf_caps.prefill_graph_capacity(graph).unwrap_or(named);
        let cap = named.min(staged);
        if is_enc {
            encoder.push((cap, graph.name.as_str()));
        }
        if is_term {
            terminal.push((cap, graph.name.as_str()));
        }
    }
    encoder.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(b.1)));
    terminal.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(b.1)));
    (encoder, terminal)
}

/// The deferred launches of one segment, or `None` to keep it as chosen.
fn recut_segment<'a>(
    graphs: &'a [ember_core::GraphContract],
    terminals: &TerminalIndex<'_>,
    buf_caps: &BufferCapacityIndex<'_>,
    cache: &mut [Option<VariantCands<'a>>; 2],
    names: &[String],
    windows: &[Option<(usize, usize)>],
) -> Option<Vec<(String, (usize, usize))>> {
    if names.len() < 2 {
        return None;
    }
    let windows: Vec<(usize, usize)> = windows.iter().copied().collect::<Option<_>>()?;
    if windows.windows(2).any(|pair| pair[0].1 != pair[1].0) {
        return None;
    }
    let (start, end) = (windows[0].0, windows[windows.len() - 1].1);
    let cap = windows
        .iter()
        .map(|(from, to)| to.saturating_sub(*from))
        .max()?;
    if cap < TERMINAL_PREFILL_MIN_TOKENS {
        return None;
    }
    let no_mtp = names[0].ends_with("-no-mtp");
    if names.iter().any(|name| name.ends_with("-no-mtp") != no_mtp) {
        return None;
    }
    let (encoder, terminal_cands) = cache[usize::from(no_mtp)]
        .get_or_insert_with(|| variant_candidates(graphs, terminals, buf_caps, no_mtp));
    let mut launches = Vec::with_capacity(names.len());
    let mut at = start;
    while at < end {
        let mut stop = at.saturating_add(cap).min(end);
        let terminal = stop == end;
        if !terminal {
            // `end - at > cap >= minimum`, so this chunk keeps at least one row.
            stop = stop.min(end - TERMINAL_PREFILL_MIN_TOKENS);
        }
        let rows = stop - at;
        let list = if terminal {
            terminal_cands.as_slice()
        } else {
            encoder.as_slice()
        };
        let pos = list.partition_point(|&(c, _)| c < rows);
        let name = list.get(pos)?.1.to_string();
        launches.push((name, (at, stop)));
        at = stop;
    }
    Some(launches)
}
