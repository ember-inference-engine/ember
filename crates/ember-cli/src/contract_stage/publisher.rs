//! The publisher's own ladders: the frame its scheduler stages, the MTP prefill
//! cut, and the resume variant. Moved out of `contract_stage.rs` unchanged so
//! that file stays under the file-size guard's ceiling.

use super::*;

/// The ladder a publisher's own frame shows for one request: init, the prompt in
/// chunks with a snapshot after each, then speculative steps, then a closing
/// snapshot. `split` is where the first chunk ends - the publisher cached 44 tokens of
/// a 53-token prompt and prefilled the remaining 9 after the snapshot, which is what
/// makes the second request's `cached 44` possible.
///
/// This exists because a ladder built from `decode1` runs a different computation from
/// the one the publisher ran: the Engram (PLE) producer lives in the speculative
/// graphs, so only a speculative ladder ever asks the row cache for anything.
pub fn default_ladder_publisher(
    pkg: &PackageContracts,
    prompt_len: usize,
    budget: u32,
    split: usize,
) -> Result<(Vec<String>, Vec<Option<(usize, usize)>>)> {
    let model = &pkg.model;
    let graphs = &model.graphs;
    let init = smallest_twin(graphs, kind::INIT)
        .ok_or_else(|| anyhow::anyhow!("the package declares no init graph"))?;
    let snapshot = smallest_twin(graphs, kind::SNAPSHOT)
        .ok_or_else(|| anyhow::anyhow!("the package declares no snapshot graph"))?;
    // A bucket wider than PREFILL_CHUNK is never used: the prompt is cut into chunks of at
    // most that many tokens, which is also what the publisher's scheduler does. The
    // shared selector also owns the piped rule (full window piped, tail serial).
    let buckets = prefill_buckets(graphs);
    let chunk = prefill_chunk();
    let bucket = |remaining: usize| -> Result<(usize, String)> {
        let bucket = crate::prefill_policy::bucket_for(remaining, chunk, &buckets).cloned();
        bucket
            .filter(|(capacity, _)| *capacity > 0)
            .ok_or_else(|| anyhow::anyhow!("no prefill bucket for {remaining}"))
    };
    // `chunks` appends one launch per chunk covering [from, to.
    let chunks = |ladder: &mut Vec<String>,
                  windows: &mut Vec<Option<(usize, usize)>>,
                  from: usize,
                  to: usize|
     -> Result<()> {
        let mut at = from;
        while at < to {
            let (capacity, name) = bucket(to - at)?;
            let take = capacity.max(1).min(to - at);
            ladder.push(name);
            windows.push(Some((at, at + take)));
            at += take;
        }
        Ok(())
    };
    let mut ladder = vec![init];
    let mut windows: Vec<Option<(usize, usize)>> = vec![None];
    let split = split.min(prompt_len.saturating_sub(1));
    if split > 0 {
        chunks(&mut ladder, &mut windows, 0, split)?;
        ladder.push(snapshot.clone());
        windows.push(None);
        chunks(&mut ladder, &mut windows, split, prompt_len)?;
        ladder.push(snapshot.clone());
        windows.push(None);
    } else {
        chunks(&mut ladder, &mut windows, 0, prompt_len)?;
        ladder.push(snapshot.clone());
        windows.push(None);
    }
    // This ladder chooses each chunk by name (`bucket`), so a 129..256-token
    // final chunk is `prefill256`: the rung that failed under the legacy
    // lowerer. Cut that window with the publisher's own selector into a
    // 128-token launch and a <=128-token sampling remainder. Without this an
    // MTP lane - the join path that owns its whole ladder instead of the
    // chunk-stepped dense prefill - samples from `prefill256` and can reach
    // decode with `pending -1`.
    if crate::prefill_policy::avoid_prefill256_final() {
        if let Some(index) = ladder.iter().rposition(|name| {
            graphs
                .iter()
                .any(|graph| graph.name == *name && graph.kind == kind::PREFILL)
        }) {
            if let Some(Some((start, end))) = windows.get(index).copied() {
                let len = end.saturating_sub(start);
                let capacity = capacity_of(&ladder[index]).unwrap_or(0);
                if end == prompt_len
                    && len > 128
                    && crate::prefill_policy::is_prefill256(capacity, &ladder[index])
                {
                    let mut guard_buckets: Vec<(usize, String)> = graphs
                        .iter()
                        .filter(|graph| graph.kind == kind::PREFILL)
                        .filter_map(|graph| {
                            capacity_of(&graph.name).map(|cap| (cap, graph.name.clone()))
                        })
                        .collect();
                    guard_buckets.sort();
                    let chunks = crate::prefill_policy::chunk_ladder(len, chunk, &guard_buckets);
                    // Only take the re-cut when the trailing launch actually
                    // moved off that rung; a package with no narrower rung
                    // keeps the pre-change selection rather than swapping one
                    // unwelcome sampling graph for another.
                    let safe_tail = chunks.last().is_some_and(|chunk| {
                        !crate::prefill_policy::is_prefill256(
                            capacity_of(&chunk.name).unwrap_or(0),
                            &chunk.name,
                        )
                    });
                    if safe_tail && chunks.last().map(|chunk| chunk.end) == Some(len) {
                        let names: Vec<String> =
                            chunks.iter().map(|chunk| chunk.name.clone()).collect();
                        let replacements: Vec<Option<(usize, usize)>> = chunks
                            .iter()
                            .map(|chunk| Some((start + chunk.start, start + chunk.end)))
                            .collect();
                        ladder.splice(index..=index, names);
                        windows.splice(index..=index, replacements);
                    }
                }
            }
        }
    }
    let spec = smallest_twin(graphs, kind::SPECULATIVE).ok_or_else(|| {
        anyhow::anyhow!("the package declares no speculative graph, so it has no MTP ladder")
    })?;
    for _ in 0..budget.max(1) {
        ladder.push(spec.clone());
        windows.push(None);
    }
    ladder.push(snapshot);
    windows.push(None);
    Ok((ladder, windows))
}

/// The publisher ladder an MTP prefill actually stages.
///
/// The ladder stops at its first speculative launch: the speculative rounds are
/// launched by the step plan, not by this prefill. The trailing state launch is
/// then subject to the rule every dense ladder already follows: a snapshot is
/// only launched when something can restore it.
///
/// A fresh lane that may store a prefix keeps the store-boundary snapshot
/// [`default_ladder_publisher_resume`] left for it. A fresh lane with
/// `store_boundary == 0` has no page-rounded endpoint the cache can advertise,
/// so its prompt-end snapshot writes a row no later request may restore: it is
/// the 196 ms first-use instantiation measured on the boot's first speculative
/// request, and the dense session ladder drops the
/// same launch at split 0. A hit has already had its prompt-end snapshot
/// dropped by the resume builder, so this changes only the fresh non-storing
/// shape.
pub fn mtp_prefill_ladder(
    pkg: &PackageContracts,
    prompt_len: usize,
    budget: u32,
    prefix_len: usize,
    store_boundary: usize,
    split: usize,
) -> Result<(Vec<String>, Vec<Option<(usize, usize)>>)> {
    let (all_names, all_windows) = if prefix_len > 0 || store_boundary > 0 {
        default_ladder_publisher_resume(pkg, prefix_len, prompt_len, budget, store_boundary)?
    } else {
        default_ladder_publisher(pkg, prompt_len, budget, split)?
    };
    let spec_at = all_names
        .iter()
        .position(|name| name.starts_with("speculative"))
        .ok_or_else(|| anyhow::anyhow!("the publisher ladder has no speculative launch"))?;
    if spec_at == 0 {
        anyhow::bail!("the MTP prefill ladder is empty");
    }
    let mut names: Vec<String> = all_names[..spec_at].to_vec();
    let mut windows: Vec<Option<(usize, usize)>> = all_windows[..spec_at].to_vec();
    if prefix_len == 0
        && store_boundary == 0
        && names
            .last()
            .is_some_and(|name| is_snapshot_graph(pkg, name))
    {
        names.pop();
        windows.pop();
    }
    Ok((names, windows))
}

/// The publisher ladder for a request that continues a cached prefix.
///
/// Same rungs as [`default_ladder_publisher`], with three changes:
///
/// * on a hit (`prefix_len > 0`) the init rung is the package's restore graph.
///   A fresh storing request (`prefix_len == 0`, `store_boundary > 0`) keeps
///   `init` and takes its single snapshot at the store boundary;
/// * every prefill window is shifted by `prefix_len`;
/// * the prompt-end snapshot before the speculative rounds is dropped. The only
///   checkpoint left is at `store_boundary`, the page boundary the finalizer
///   will advertise, and the prefill after it continues to the prompt's end in
///   the live row. A closing snapshot at the prompt's end would overwrite that
///   row with a later endpoint, so `prefix_store` would name bytes the row no
///   longer holds.
///
/// `store_boundary` is absolute. `0` (or any boundary at or below
/// `prefix_len`) means this request may not store a new prefix: the ladder has
/// no snapshot and the finalizer keeps the admitted boundary. A hit whose
/// suffix is too short for another page is the common case.
pub fn default_ladder_publisher_resume(
    pkg: &PackageContracts,
    prefix_len: usize,
    prompt_len: usize,
    budget: u32,
    store_boundary: usize,
) -> Result<(Vec<String>, Vec<Option<(usize, usize)>>)> {
    anyhow::ensure!(
        prefix_len < prompt_len,
        "a publisher resume ladder needs a suffix ({prefix_len} >= {prompt_len})"
    );
    let local_len = prompt_len - prefix_len;
    // The publisher builder works in local (suffix) coordinates. A split of
    // zero is the no-store shape; otherwise the store boundary must stay below
    // the local prompt end so the fresh builder leaves a snapshot before the
    // suffix and another at the end.
    let local_store = store_boundary
        .min(prompt_len.saturating_sub(1))
        .saturating_sub(prefix_len);
    let (mut ladder, mut windows) = default_ladder_publisher(pkg, local_len, budget, local_store)?;
    let spec_at = ladder
        .iter()
        .position(|name| name.starts_with("speculative"))
        .ok_or_else(|| anyhow::anyhow!("the publisher ladder has no speculative launch"))?;
    // Drop the prompt-end snapshot the fresh ladder closes its prefill with.
    // The store snapshot, when present, is the last snapshot before it.
    if let Some(at) = ladder[..spec_at]
        .iter()
        .rposition(|name| is_snapshot_graph(pkg, name))
    {
        ladder.remove(at);
        windows.remove(at);
    }
    // A fresh request has nothing to restore: it stages `init` and keeps the
    // store-boundary snapshot the fresh ladder left. Only a hit enters the
    // restore rung, mirroring `default_ladder_session`.
    if prefix_len > 0 {
        for window in windows.iter_mut().flatten() {
            window.0 += prefix_len;
            window.1 += prefix_len;
        }
        let restore = smallest_twin(&pkg.model.graphs, kind::RESTORE)
            .ok_or_else(|| anyhow::anyhow!("the package declares no restore graph"))?;
        let init = ladder.iter().position(|name| {
            pkg.model
                .graphs
                .iter()
                .any(|graph| graph.name == *name && graph.kind == kind::INIT)
        });
        match init {
            Some(at) => ladder[at] = restore,
            None => {
                ladder.insert(0, restore);
                windows.insert(0, None);
            }
        }
    }
    Ok((ladder, windows))
}
