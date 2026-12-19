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
    publisher_ladder(pkg, prompt_len, split, Some(budget))
}

/// The publisher ladder through its prompt-end snapshot. `tail_budget` then
/// appends the speculative rounds and the closing snapshot; `None` stops at
/// the prefill cut [`mtp_prefill_ladder`] stages, so no per-token tail is built
/// only to be discarded.
fn publisher_ladder(
    pkg: &PackageContracts,
    prompt_len: usize,
    split: usize,
    tail_budget: Option<u32>,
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
    // `chunks` appends one launch per chunk covering [from, to).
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
    // Only the two speculative name families this build parses are launched.
    // A kind-8 graph outside them (recipes #49's `copy-speculative…`) is
    // present/not used and must never become the ladder's rung.
    let spec = smallest_twin_where(graphs, kind::SPECULATIVE, |graph| {
        ember_core::mtp::is_speculative_name(&graph.name)
    })
    .ok_or_else(|| {
        anyhow::anyhow!("the package declares no speculative graph, so it has no MTP ladder")
    })?;
    let Some(tail_budget) = tail_budget else {
        // The prefill cut stages no speculative rung, but it keeps the
        // publisher's eligibility rule: `is_speculative_name` admits the
        // packed spelling too, while the cut only ever named a rung beginning
        // `speculative`. A packed-only catalogue has no such rung and was
        // refused; keep that refusal here instead of silently staging a
        // prefill for a lane the old plan rejected.
        anyhow::ensure!(
            spec.starts_with("speculative"),
            "the publisher ladder has no speculative launch"
        );
        return Ok((ladder, windows));
    };
    for _ in 0..tail_budget.max(1) {
        ladder.push(spec.clone());
        windows.push(None);
    }
    ladder.push(snapshot);
    windows.push(None);
    Ok((ladder, windows))
}

/// The publisher ladder an MTP prefill actually stages.
///
/// The ladder is built only through its prefill cut: the speculative rounds are
/// launched by the step plan, not by this prefill, so the publisher's
/// per-output-token speculative tail is never built here. The trailing state
/// launch is then subject to the rule every dense ladder already follows: a
/// snapshot is only launched when something can restore it.
///
/// A fresh lane that may store a prefix keeps the store-boundary snapshot
/// [`publisher_resume_ladder`] left for it. A fresh lane with
/// `store_boundary == 0` has no page-rounded endpoint the cache can advertise,
/// so its prompt-end snapshot writes a row no later request may restore: it is
/// the 196 ms first-use instantiation measured on the boot's first speculative
/// request (`david/ember#603` c31660), and the dense session ladder drops the
/// same launch at split 0. A hit has already had its prompt-end snapshot
/// dropped by the resume builder, so this changes only the fresh non-storing
/// shape.
#[cfg(test)]
pub fn mtp_prefill_ladder(
    pkg: &PackageContracts,
    prompt_len: usize,
    prefix_len: usize,
    store_boundary: usize,
    split: usize,
) -> Result<(Vec<String>, Vec<Option<(usize, usize)>>)> {
    // A full hit (`--exact-resume`) restores the prompt-end checkpoint and
    // samples with the resume graph; it has no prefill and no snapshot. The
    // hit appends no decode launches, so the builder's budget is unused.
    if prefix_len > 0 && prefix_len == prompt_len {
        return default_ladder_full_hit(pkg, 1, false);
    }
    // Build only the rungs this prefill stages; the speculative tail belongs
    // to the step plan.
    let (mut names, mut windows) = if prefix_len > 0 || store_boundary > 0 {
        publisher_resume_ladder(pkg, prefix_len, prompt_len, store_boundary, None)?
    } else {
        publisher_ladder(pkg, prompt_len, split, None)?
    };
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

/// Whether an [`mtp_prefill_ladder`] prefills again after its store snapshot:
/// the split's closing rung, which samples the first token on its own. A
/// ladder that checkpoints the prompt end (`--exact-continue`, docs/1032), a
/// full hit and a ladder with no snapshot have none.
#[cfg(test)]
pub fn mtp_ladder_closes_after_snapshot(pkg: &PackageContracts, names: &[String]) -> bool {
    names
        .iter()
        .position(|name| is_snapshot_graph(pkg, name))
        .is_some_and(|at| {
            names[at + 1..]
                .iter()
                .any(|name| crate::prefill_policy::prefill_rung_tail(name).is_some())
        })
}

/// Full publisher-frame variant used by the resume contract tests. Serving
/// builds only the prefix through the store boundary and remaining prefill.
#[cfg(test)]
pub(super) fn default_ladder_publisher_resume(
    pkg: &PackageContracts,
    prefix_len: usize,
    prompt_len: usize,
    budget: u32,
    store_boundary: usize,
) -> Result<(Vec<String>, Vec<Option<(usize, usize)>>)> {
    publisher_resume_ladder(pkg, prefix_len, prompt_len, store_boundary, Some(budget))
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
#[cfg(test)]
fn publisher_resume_ladder(
    pkg: &PackageContracts,
    prefix_len: usize,
    prompt_len: usize,
    store_boundary: usize,
    tail_budget: Option<u32>,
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
    // An exact-end store (`store_boundary == prompt_len`, `--exact-resume`)
    // keeps the fresh builder's own prompt-end snapshot instead: it is the
    // checkpoint, the row's consumed count is the whole prompt, and the next
    // identical prompt restores it and samples with the resume graph.
    let exact_end = store_boundary == prompt_len && store_boundary > prefix_len;
    let local_store = if exact_end {
        0
    } else {
        store_boundary
            .min(prompt_len.saturating_sub(1))
            .saturating_sub(prefix_len)
    };
    let (mut ladder, mut windows) = publisher_ladder(pkg, local_len, local_store, tail_budget)?;
    let spec_at = match tail_budget {
        Some(_) => ladder
            .iter()
            .position(|name| name.starts_with("speculative"))
            .ok_or_else(|| anyhow::anyhow!("the publisher ladder has no speculative launch"))?,
        None => ladder.len(),
    };
    // Drop the prompt-end snapshot the fresh ladder closes its prefill with.
    // The store snapshot, when present, is the last snapshot before it.
    if !exact_end {
        if let Some(at) = ladder[..spec_at]
            .iter()
            .rposition(|name| is_snapshot_graph(pkg, name))
        {
            ladder.remove(at);
            windows.remove(at);
        }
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

/// The MTP prefill ladder for a request with images, on the speculative arm.
///
/// A package with no dense decode graph has no ladder that decodes after a
/// media prefill: its dense media ladder is `init -> vision -> prefill ->
/// snapshot` with no decode launch, so the request would end after the
/// prefill's own sampled token. This is that ladder's prefill half (the media
/// rules: serial rungs under the media chunk cap, one tower launch per image
/// before the first prefill), cut where the speculative rounds take over. A
/// media request never restores or stores a prefix, so the prompt-end snapshot
/// is dropped like the fresh no-store publisher ladder's
/// ([`mtp_prefill_ladder`]).
pub fn mtp_media_prefill_ladder(
    pkg: &PackageContracts,
    prompt_len: usize,
    images: &[ember_core::VisionInputs],
) -> Result<(Vec<String>, Vec<Option<(usize, usize)>>)> {
    anyhow::ensure!(
        !images.is_empty(),
        "the MTP media prefill ladder needs an image"
    );
    // A budget of one plans no decode launch and no closing snapshot.
    let mut names = ladder_with_vision(pkg, prompt_len, 1, images.iter(), None)?;
    if names
        .last()
        .is_some_and(|name| is_snapshot_graph(pkg, name))
    {
        names.pop();
    }
    anyhow::ensure!(
        names.last().is_some_and(|name| {
            pkg.model
                .graphs
                .iter()
                .any(|graph| graph.name == *name && kind::is_prefill(graph.kind))
        }),
        "the MTP media prefill ladder does not end in its sampling prefill: {names:?}"
    );
    let windows = vec![None; names.len()];
    Ok((names, windows))
}

/// [`CompiledContractCache`]-backed counterpart of [`default_ladder_publisher`].
pub(crate) fn default_ladder_publisher_cached(
    cache: &CompiledContractCache,
    _pkg: &PackageContracts,
    prompt_len: usize,
    budget: u32,
    split: usize,
) -> Result<(Vec<String>, Vec<Option<(usize, usize)>>)> {
    publisher_ladder_cached(cache, prompt_len, split, Some(budget))
}

fn publisher_ladder_cached(
    cache: &CompiledContractCache,
    prompt_len: usize,
    split: usize,
    tail_budget: Option<u32>,
) -> Result<(Vec<String>, Vec<Option<(usize, usize)>>)> {
    let init = cache
        .init_graph()
        .ok_or_else(|| anyhow::anyhow!("the package declares no init graph"))?;
    let snapshot = cache
        .snapshot_graph()
        .ok_or_else(|| anyhow::anyhow!("the package declares no snapshot graph"))?;
    let buckets = cache.named_prefill_buckets();
    let chunk = prefill_chunk();
    let bucket = |remaining: usize| -> Result<(usize, &str)> {
        let found = crate::prefill_policy::bucket_for(remaining, chunk, buckets);
        found
            .filter(|(capacity, _)| *capacity > 0)
            .map(|(capacity, name)| (*capacity, name.as_str()))
            .ok_or_else(|| anyhow::anyhow!("no prefill bucket for {remaining}"))
    };
    let chunks = |ladder: &mut Vec<String>,
                  windows: &mut Vec<Option<(usize, usize)>>,
                  from: usize,
                  to: usize|
     -> Result<()> {
        let mut at = from;
        while at < to {
            let (capacity, name) = bucket(to - at)?;
            let take = capacity.max(1).min(to - at);
            ladder.push(name.to_owned());
            windows.push(Some((at, at + take)));
            at += take;
        }
        Ok(())
    };
    let est_chunks = if chunk > 0 {
        prompt_len.div_ceil(chunk)
    } else {
        1
    };
    let tail_extra = tail_budget.map_or(0, |b| b.max(1) as usize + 1);
    let cap_hint = est_chunks.saturating_add(4).saturating_add(tail_extra);
    let mut ladder = Vec::with_capacity(cap_hint);
    let mut windows: Vec<Option<(usize, usize)>> = Vec::with_capacity(cap_hint);
    ladder.push(init.to_owned());
    windows.push(None);
    let split = split.min(prompt_len.saturating_sub(1));
    if split > 0 {
        chunks(&mut ladder, &mut windows, 0, split)?;
        ladder.push(snapshot.to_owned());
        windows.push(None);
        chunks(&mut ladder, &mut windows, split, prompt_len)?;
        ladder.push(snapshot.to_owned());
        windows.push(None);
    } else {
        chunks(&mut ladder, &mut windows, 0, prompt_len)?;
        ladder.push(snapshot.to_owned());
        windows.push(None);
    }
    let spec = cache.speculative_graph().ok_or_else(|| {
        anyhow::anyhow!("the package declares no speculative graph, so it has no MTP ladder")
    })?;
    let Some(tail_budget) = tail_budget else {
        anyhow::ensure!(
            spec.starts_with("speculative"),
            "the publisher ladder has no speculative launch"
        );
        return Ok((ladder, windows));
    };
    for _ in 0..tail_budget.max(1) {
        ladder.push(spec.to_owned());
        windows.push(None);
    }
    ladder.push(snapshot.to_owned());
    windows.push(None);
    Ok((ladder, windows))
}

fn publisher_resume_ladder_cached(
    cache: &CompiledContractCache,
    pkg: &PackageContracts,
    prefix_len: usize,
    prompt_len: usize,
    store_boundary: usize,
    tail_budget: Option<u32>,
) -> Result<(Vec<String>, Vec<Option<(usize, usize)>>)> {
    anyhow::ensure!(
        prefix_len < prompt_len,
        "a publisher resume ladder needs a suffix ({prefix_len} >= {prompt_len})"
    );
    let local_len = prompt_len - prefix_len;
    let exact_end = store_boundary == prompt_len && store_boundary > prefix_len;
    let local_store = if exact_end {
        0
    } else {
        store_boundary
            .min(prompt_len.saturating_sub(1))
            .saturating_sub(prefix_len)
    };
    let (mut ladder, mut windows) =
        publisher_ladder_cached(cache, local_len, local_store, tail_budget)?;
    let spec_at = match tail_budget {
        Some(_) => ladder
            .iter()
            .position(|name| name.starts_with("speculative"))
            .ok_or_else(|| anyhow::anyhow!("the publisher ladder has no speculative launch"))?,
        None => ladder.len(),
    };
    if !exact_end {
        if let Some(at) = ladder[..spec_at]
            .iter()
            .rposition(|name| cache.is_graph_kind(pkg, name, kind::SNAPSHOT))
        {
            ladder.remove(at);
            windows.remove(at);
        }
    }
    if prefix_len > 0 {
        for window in windows.iter_mut().flatten() {
            window.0 += prefix_len;
            window.1 += prefix_len;
        }
        let restore = cache
            .restore_graph()
            .ok_or_else(|| anyhow::anyhow!("the package declares no restore graph"))?
            .to_owned();
        let init = ladder
            .iter()
            .position(|name| cache.is_graph_kind(pkg, name, kind::INIT));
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

/// [`CompiledContractCache`]-backed counterpart of [`mtp_prefill_ladder`],
/// eliminating per-request 171-graph scans, `TerminalIndex` `HashSet` builds,
/// and `prefill_buckets` allocations/sorts on every incoming MTP request.
pub(crate) fn mtp_prefill_ladder_cached(
    cache: &mut CompiledContractCache,
    pkg: &PackageContracts,
    plan: &LoadPlan,
    prompt_len: usize,
    prefix_len: usize,
    store_boundary: usize,
    split: usize,
) -> Result<(Vec<String>, Vec<Option<(usize, usize)>>)> {
    cache.ensure_ready(pkg, plan);
    if prefix_len > 0 && prefix_len == prompt_len {
        return default_ladder_full_hit_cached(cache, 1, false);
    }
    let (mut names, mut windows) = if prefix_len > 0 || store_boundary > 0 {
        publisher_resume_ladder_cached(cache, pkg, prefix_len, prompt_len, store_boundary, None)?
    } else {
        publisher_ladder_cached(cache, prompt_len, split, None)?
    };
    if prefix_len == 0
        && store_boundary == 0
        && names
            .last()
            .is_some_and(|name| cache.is_graph_kind(pkg, name, kind::SNAPSHOT))
    {
        names.pop();
        windows.pop();
    }
    Ok((names, windows))
}

/// [`CompiledContractCache`]-backed O(1) counterpart of
/// [`mtp_ladder_closes_after_snapshot`].
pub(crate) fn mtp_ladder_closes_after_snapshot_cached(
    cache: &CompiledContractCache,
    pkg: &PackageContracts,
    names: &[String],
) -> bool {
    names
        .iter()
        .position(|name| cache.is_graph_kind(pkg, name, kind::SNAPSHOT))
        .is_some_and(|at| {
            names[at + 1..]
                .iter()
                .any(|name| crate::prefill_policy::prefill_rung_tail(name).is_some())
        })
}
