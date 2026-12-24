//! Terminal-prefill deferral: the upstream chunking of a `TERMINAL_PREFILL`
//! export (NVIDIA/hyperflare-inference#426).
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

/// A terminal alternate is an atomic substitution for the last sampling
/// window, not a prefix offer. It cannot borrow unused rows from a larger
/// shared token buffer.
pub(super) fn check_coexec_terminal_window(
    name: &str,
    start: usize,
    rows: usize,
    prompt_len: usize,
    sample: bool,
) -> Result<()> {
    if let Some(cap) = ember_core::contract::coexec_terminal_prefill_capacity(name) {
        anyhow::ensure!(
            sample
                && start.checked_add(rows) == Some(prompt_len)
                && (TERMINAL_PREFILL_MIN_TOKENS..=cap).contains(&rows),
            "{name}: expected a complete sampling terminal window of {TERMINAL_PREFILL_MIN_TOKENS}..={cap} tokens"
        );
    }
    Ok(())
}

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
    if media || !terminals.has_terminals {
        return;
    }
    windows.resize(names.len(), None);
    if !windows
        .iter()
        .flatten()
        .any(|&(from, to)| to.saturating_sub(from) >= TERMINAL_PREFILL_MIN_TOKENS)
    {
        return;
    }
    let is_prefill = |name: &str, window: Option<(usize, usize)>| {
        window.is_some()
            && !crate::prefill_policy::is_coexec_terminal_prefill(name)
            && graphs_by_name
                .get(name)
                .is_some_and(|graph| kind::is_prefill(graph.kind))
    };
    let mut cands = [None, None];
    let mut written = 0;
    let mut index = 0;
    while index < names.len() {
        let mut stop = index;
        while stop < names.len() && is_prefill(&names[stop], windows[stop]) {
            stop += 1;
        }
        let launches = recut_segment(
            graphs,
            terminals,
            buf_caps,
            &mut cands,
            &names[index..stop],
            &windows[index..stop],
        );
        if let Some(launches) = launches {
            // A re-cut uses the widest original window as its stride. Reserving
            // the terminal minimum only moves the last cut; it cannot add a
            // launch. Thus writing forward never clobbers an unread segment.
            debug_assert!(launches.len() <= stop - index);
            for (name, window) in launches {
                if names[written] != name {
                    name.clone_into(&mut names[written]);
                }
                windows[written] = Some(window);
                written += 1;
            }
        } else {
            // An empty run is one non-prefill launch.
            stop = stop.max(index + 1);
            if written != index {
                for src in index..stop {
                    names.swap(written + (src - index), src);
                }
                windows.copy_within(index..stop, written);
            }
            written += stop - index;
        }
        index = stop;
    }
    names.truncate(written);
    windows.truncate(written);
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
        if ember_core::is_narrow_graph_name(&graph.name)
            || !kind::is_prefill(graph.kind)
            || graph.name.ends_with("-no-mtp") != no_mtp
            || crate::prefill_policy::is_piped_prefill(&graph.name)
            || crate::prefill_policy::is_coexec_prefill(&graph.name)
            || crate::prefill_policy::is_cp_prefill(&graph.name)
        {
            continue;
        }
        let is_enc = graph.kind == kind::PREFILL;
        let is_term = terminals.is_ladder_prefill(graph);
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

/// Effective non-terminal encoder chunk stride for a deferred segment whose
/// terminal chunk width is `cap`.
///
/// Clamps any thread-local [`encoder_prefill_chunk_cap`] override to the widest
/// declared encoder-only graph in this variant so packages lacking a wider
/// encoder graph never fail lookup.
#[inline]
fn effective_encoder_cap(cap: usize, max_declared_encoder: Option<usize>) -> usize {
    let Some(requested) = encoder_prefill_chunk_cap() else {
        return cap;
    };
    if requested <= cap {
        return cap;
    }
    max_declared_encoder
        .map_or(cap, |max_enc| requested.min(max_enc))
        .max(cap)
}

/// Choose the end offset and terminal flag `(stop, is_terminal)` for the next
/// deferred chunk starting at `at` in `[start..end)` under `(cap, enc_cap)`.
///
/// - When `rem <= cap`, close the segment with a terminal launch (`<= cap`,
///   preserving `HeteroSplit` overlap on `--admission-prefill-chunk`).
/// - When `enc_cap > cap` and `rem <= 2 * cap`, step by `cap` (leaving at least
///   `TERMINAL_PREFILL_MIN_TOKENS` for the closing terminal launch) rather than
///   over-padding a `cap + 1..=2 * cap` tail into a wider `enc_cap` graph.
/// - Otherwise step by `enc_cap`, reserving at least
///   `TERMINAL_PREFILL_MIN_TOKENS` for the closing terminal launch.
#[inline]
fn next_deferred_chunk(at: usize, end: usize, cap: usize, enc_cap: usize) -> (usize, bool) {
    let rem = end - at;
    if rem <= cap {
        return (end, true);
    }
    let stride = if enc_cap > cap && rem <= cap.saturating_mul(2) {
        cap
    } else {
        enc_cap
    };
    let stop = at
        .saturating_add(stride)
        .min(end - TERMINAL_PREFILL_MIN_TOKENS);
    (stop, false)
}

/// The deferred launches of one segment, or `None` to keep it as chosen.
fn recut_segment<'a>(
    graphs: &'a [ember_core::GraphContract],
    terminals: &TerminalIndex<'_>,
    buf_caps: &BufferCapacityIndex<'_>,
    cache: &mut [Option<VariantCands<'a>>; 2],
    names: &[String],
    windows: &[Option<(usize, usize)>],
) -> Option<Vec<(&'a str, (usize, usize))>> {
    // An explicitly chosen CP4 closing launch cannot be recut as a serial twin.
    if names.len() < 2
        || crate::prefill_policy::cp4_terminal_prefill_capacity(names.last()?).is_some()
    {
        return None;
    }
    let start = windows[0]?.0;
    let mut end = start;
    let mut cap = 0;
    for &window in windows {
        let (from, to) = window?;
        if from != end {
            return None;
        }
        cap = cap.max(to.saturating_sub(from));
        end = to;
    }
    if cap < TERMINAL_PREFILL_MIN_TOKENS {
        return None;
    }
    let no_mtp = names[0].ends_with("-no-mtp");
    if names.iter().any(|name| name.ends_with("-no-mtp") != no_mtp) {
        return None;
    }
    let (encoder, terminal_cands) = cache[usize::from(no_mtp)]
        .get_or_insert_with(|| variant_candidates(graphs, terminals, buf_caps, no_mtp));
    let enc_cap = effective_encoder_cap(cap, encoder.last().map(|&(c, _)| c));
    let mut launches = Vec::with_capacity(names.len());
    let mut at = start;
    while at < end {
        let (stop, terminal) = next_deferred_chunk(at, end, cap, enc_cap);
        let rows = stop - at;
        let list = if terminal {
            terminal_cands.as_slice()
        } else {
            encoder.as_slice()
        };
        let pos = list.partition_point(|&(c, _)| c < rows);
        let name = list.get(pos)?.1;
        launches.push((name, (at, stop)));
        at = stop;
    }
    Some(launches)
}

/// Pre-indexed counterpart of [`defer_to_terminal_indexed`] using
/// [`CompiledContractCache`]'s boot-sorted candidate tables, eliminating
/// per-request 171-graph scans and sorts on multi-chunk DSV4.1 ladders.
pub(super) fn defer_to_terminal_cached(
    pkg: &PackageContracts,
    cache: &CompiledContractCache,
    names: &mut Vec<String>,
    windows: &mut Vec<Option<(usize, usize)>>,
    media: bool,
) {
    let graphs = &pkg.model.graphs;
    if media || !cache.has_terminals() {
        return;
    }
    windows.resize(names.len(), None);
    if !windows
        .iter()
        .flatten()
        .any(|&(from, to)| to.saturating_sub(from) >= TERMINAL_PREFILL_MIN_TOKENS)
    {
        return;
    }
    let is_prefill = |name: &str, window: Option<(usize, usize)>| {
        window.is_some()
            && !crate::prefill_policy::is_coexec_terminal_prefill(name)
            && cache
                .graph_index(name)
                .is_some_and(|idx| kind::is_prefill(graphs[idx].kind))
    };
    let mut written = 0;
    let mut index = 0;
    while index < names.len() {
        let mut stop = index;
        while stop < names.len() && is_prefill(&names[stop], windows[stop]) {
            stop += 1;
        }
        let launches = recut_segment_cached(cache, &names[index..stop], &windows[index..stop]);
        if let Some(launches) = launches {
            debug_assert!(launches.len() <= stop - index);
            for (name, window) in launches {
                if names[written] != name {
                    name.clone_into(&mut names[written]);
                }
                windows[written] = Some(window);
                written += 1;
            }
        } else {
            stop = stop.max(index + 1);
            if written != index {
                for src in index..stop {
                    names.swap(written + (src - index), src);
                }
                windows.copy_within(index..stop, written);
            }
            written += stop - index;
        }
        index = stop;
    }
    names.truncate(written);
    windows.truncate(written);
}

fn recut_segment_cached<'a>(
    cache: &'a CompiledContractCache,
    names: &[String],
    windows: &[Option<(usize, usize)>],
) -> Option<Vec<(&'a str, (usize, usize))>> {
    // An explicitly chosen CP4 closing launch cannot be recut as a serial twin.
    if names.len() < 2
        || crate::prefill_policy::cp4_terminal_prefill_capacity(names.last()?).is_some()
    {
        return None;
    }
    let start = windows[0]?.0;
    let mut end = start;
    let mut cap = 0;
    for &window in windows {
        let (from, to) = window?;
        if from != end {
            return None;
        }
        cap = cap.max(to.saturating_sub(from));
        end = to;
    }
    if cap < TERMINAL_PREFILL_MIN_TOKENS {
        return None;
    }
    let no_mtp = names[0].ends_with("-no-mtp");
    if names.iter().any(|name| name.ends_with("-no-mtp") != no_mtp) {
        return None;
    }
    let (encoder, terminal_cands) = cache.variant_cands(no_mtp);
    let enc_cap = effective_encoder_cap(cap, encoder.last().map(|&(c, _)| c));
    let mut launches = Vec::with_capacity(names.len());
    let mut at = start;
    while at < end {
        let (stop, terminal) = next_deferred_chunk(at, end, cap, enc_cap);
        let rows = stop - at;
        let list = if terminal {
            terminal_cands.as_slice()
        } else {
            encoder.as_slice()
        };
        let pos = list.partition_point(|&(c, _)| c < rows);
        let name = list.get(pos)?.1.as_str();
        launches.push((name, (at, stop)));
        at = stop;
    }
    Some(launches)
}

/// The signed `ModelContract` of the terminal export `39dbfb93`
/// (`fixtures/terminal-39dbfb93/`): 171 graph records, contract 3, no field 10.
#[cfg(test)]
pub(crate) fn terminal_39dbfb93_contract() -> ModelContract {
    use std::io::Read as _;
    const FIXTURE: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../fixtures/terminal-39dbfb93/model-contract.pb.gz"
    );
    let file = std::fs::File::open(FIXTURE).expect("the terminal contract fixture");
    let mut bytes = Vec::new();
    flate2::read::GzDecoder::new(file)
        .read_to_end(&mut bytes)
        .expect("a gzip fixture");
    ember_core::parse_model_contract(&bytes).expect("an exact ModelContract")
}

#[cfg(test)]
mod indexed_parity_tests {
    use super::*;

    fn naive_twin_key(name: &str) -> (usize, usize) {
        let tail: String = name
            .trim_start_matches(|ch: char| !ch.is_ascii_digit())
            .chars()
            .take_while(|ch| ch.is_ascii_digit() || *ch == 'x')
            .collect();
        let mut parts = tail.split('x');
        let a = parts
            .next()
            .and_then(|v| v.parse().ok())
            .unwrap_or(usize::MAX);
        let b = parts.next().and_then(|v| v.parse().ok()).unwrap_or(0);
        (a, b)
    }

    #[test]
    fn indexed_terminal_buckets_capacities_and_twin_key_match_unindexed_oracle() {
        for name in [
            "decode1",
            "decode16",
            "speculative1x1",
            "speculative4x6-no-mtp",
            "terminal_prefill4096",
            "prefill",
            "π_decode3x2",
        ] {
            assert_eq!(twin_key(name), naive_twin_key(name), "twin_key({name})");
        }

        let base = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures");
        let raw = std::fs::read(format!("{base}/gb202-manifest.bin")).unwrap();
        let man = ember_core::Manifest::parse(&raw).unwrap();
        let dir = man.directory().unwrap();
        let plan = ember_core::LoadPlan::build(&dir).unwrap();
        let model = terminal_39dbfb93_contract();
        let terminals = TerminalIndex::new(&model.graphs);
        let buf_caps = BufferCapacityIndex::new(&plan);

        for g in &model.graphs {
            assert_eq!(
                terminals.is_ladder_prefill(g),
                is_ladder_prefill(&model.graphs, g),
                "is_ladder_prefill({})",
                g.name
            );
            assert_eq!(
                buf_caps.packed_token_capacity(g),
                ember_core::stage_contract::packed_token_capacity(g, &plan),
                "packed_token_capacity({})",
                g.name
            );
            assert_eq!(
                buf_caps.prefill_graph_capacity(g),
                prefill_graph_capacity(g, &plan),
                "prefill_graph_capacity({})",
                g.name
            );
        }
    }
}
