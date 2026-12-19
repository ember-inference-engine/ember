//! The default ladders for a request: plain, split, resumed and
//! session. Moved out of `contract_stage.rs` unchanged.
use super::*;
/// The default ladder, plus the vision launch when the request carries an image.
///
/// The vision graph sits after `init1` and before the prefill: the tower publishes
/// the features the prefill's image tokens read. Which graph is chosen depends on
/// the patch count, which is the image's, not the prompt's.
pub fn default_ladder_with_image(
    pkg: &PackageContracts,
    prompt_len: usize,
    budget: u32,
    image: Option<&ember_core::VisionInputs>,
) -> Result<Vec<String>> {
    default_ladder_with_media(pkg, prompt_len, budget, image, None)
}

/// The dense ladder with a cache split: the prompt in two windows with a snapshot
/// between them.
///
/// A server can only restore a prefix whose state it actually holds, and the state it
/// holds is whatever the last snapshot captured. The publisher's scheduler therefore
/// splits its prefill at the cacheable prefix, snapshots there, and prefills the rest -
/// which is what `--prefix-tokens` is on its side. Without the split the closing
/// snapshot sits at the prompt's end while the cache advertises a page-rounded prefix,
/// so a restore hands the model a state from *after* the tokens it is about to prefill:
/// the entry looks like a hit and the answer is wrong.
pub fn default_ladder_split(
    pkg: &PackageContracts,
    prompt_len: usize,
    budget: u32,
    split: usize,
) -> Result<(Vec<String>, Vec<Option<(usize, usize)>>)> {
    let model = &pkg.model;
    let contracts = &model.graphs;
    // Same bucket identity as `default_ladder`: the name, plain form first.
    // The old inline collection took both forms, so a window wider than the cap
    // resolved to the `-no-mtp` twin by name order — a launch the plain-form
    // rule (`-no-mtp` twins are the fallback) does not name.
    let buckets: Vec<(usize, String)> = prefill_buckets(contracts);
    if buckets.is_empty() {
        anyhow::bail!("the package declares no prefill graph");
    }
    let mut names: Vec<String> = Vec::new();
    let mut windows: Vec<Option<(usize, usize)>> = Vec::new();
    {
        // The narrowest init, exactly as `default_ladder` and the publisher
        // ladder select it. File order is the exporter's, not a width order:
        // the reference contract declares `init32` before `init1`, so the old
        // first-declared rule gave a one-lane request the 32-row state graph.
        if let Some(name) = smallest_twin(contracts, kind::INIT) {
            names.push(name);
            windows.push(None);
        }
    }
    let push_chunks = |names: &mut Vec<String>,
                       windows: &mut Vec<Option<(usize, usize)>>,
                       from: usize,
                       to: usize| {
        for chunk in crate::prefill_policy::chunk_ladder(to - from, prefill_chunk(), &buckets) {
            names.push(chunk.name);
            windows.push(Some((from + chunk.start, from + chunk.end)));
        }
    };
    let split = split.min(prompt_len);
    let snapshot = smallest_twin(contracts, kind::SNAPSHOT);
    if split > 0 {
        push_chunks(&mut names, &mut windows, 0, split);
        if let Some(name) = &snapshot {
            names.push(name.clone());
            windows.push(None);
        }
        push_chunks(&mut names, &mut windows, split, prompt_len);
        // No closing snapshot here on purpose: both snapshots would write the request's
        // one row, and the closing one (at the prompt's end) would overwrite the split's
        // endpoint, so the cache entry would name a row whose Consumed no longer matches
        // it and every restore of it is refused with 64 + INVALID_COMMAND. The split
        // snapshot is the one a later request restores, so it is the one kept.
    } else {
        push_chunks(&mut names, &mut windows, 0, prompt_len);
        if let Some(name) = &snapshot {
            names.push(name.clone());
            windows.push(None);
        }
    }
    {
        if let Some(name) = smallest_decode(model) {
            for _ in 1..budget.max(1) {
                names.push(name.clone());
                windows.push(None);
            }
        }
        // A cache-able split request must leave the split checkpoint in its one
        // snapshot row. The trailing close is for the dense (split == 0) shape
        // only: on a split ladder it would write the same row at the prompt's
        // end, so `remember_prefix` would advertise a span the row no longer
        // holds (docs/54 D2(b), docs/68 H5). Keep the planned shape and the
        // executed shape the same here.
        if split == 0 {
            if let Some(name) = snapshot {
                names.push(name);
                windows.push(None);
            }
        }
    }
    Ok((names, windows))
}

/// The ladder for a request that continues a cached prefix: the same shape as a
/// fresh one, with the init launch replaced by the package's `restore` graph and
/// the prefill sized for the suffix alone.
pub fn default_ladder_resume(
    pkg: &PackageContracts,
    prefix_len: usize,
    prompt_len: usize,
    budget: u32,
    image: Option<&ember_core::VisionInputs>,
) -> Result<Vec<String>> {
    let suffix = prompt_len.saturating_sub(prefix_len).max(1);
    let mut ladder = default_ladder_with_image(pkg, suffix, budget, image)?;
    let model = &pkg.model;
    let restore = crate::contract_stage::restore_graph_name(model)
        .ok_or_else(|| anyhow::anyhow!("the package declares no restore graph"))?;
    let init = ladder.iter().position(|name| {
        model
            .graphs
            .iter()
            .any(|g| g.name == *name && g.kind == kind::INIT)
    });
    match init {
        Some(at) => ladder[at] = restore,
        None => ladder.insert(0, restore),
    }
    Ok(ladder)
}

/// The ladder for a growable resident session.
///
/// Same init/restore and prefill chunks as the ordinary ladder, with one
/// difference that makes the resident span a prefix of the next turn: the
/// prefill splits at `session_boundary` — the last whole page at or before the
/// last token every replay of this conversation reproduces
/// (`serve::session_prompt_span`, derived from the encoder's assistant-header
/// offset). The request's one snapshot row captures the state there and the
/// finalizer stores exactly that span.
///
/// The generated answer is not checkpointed. A checkpoint row is an exact
/// endpoint — its partial tail page, recurrent state and consumed count are
/// copied at the snapshot — so a row captured after `S` tokens cannot restore
/// a shorter prefix. Keeping the row at the prompt split is what makes the
/// entry usable by a client that re-renders the assistant turn without the
/// reasoning it sampled: the prompt up to and including the header is a prefix
/// (the header is reproduced), but the marker after it is chosen by the next
/// render and a forced tool choice appends its call-block prefix after that
/// (`serve::session_prompt_span`).
/// `docs/406` states the trade: the generated tail is dropped, not branched,
/// because a branch would need its own state row *and* a duplicate page lease
/// for the same prefix pages.
///
/// `exact_end` (`Serving::prefix_exact`) changes one case under
/// `--exact-resume`: a page-aligned prompt whose turn leaves no new session
/// page (local split 0) keeps the prompt-end snapshot, the same exact-end
/// checkpoint the MTP publisher ladder takes
/// (`default_ladder_publisher_resume`). The row then holds exactly the whole
/// prompt and `serve::session_store_tokens_at` accepts it; the trailing
/// snapshot after the generated tokens is still dropped. Under
/// `--exact-continue` (`PrefixExact::Continue`, the request's render evidence
/// held) the prompt's exact end is the turn's only checkpoint, aligned or not:
/// the ladder plans no split and keeps that same prompt-end snapshot.
pub fn default_ladder_session(
    pkg: &PackageContracts,
    prompt_len: usize,
    budget: u32,
    prefix_len: usize,
    page_tokens: usize,
    session_boundary: usize,
    exact_end: crate::serve::PrefixExact,
) -> Result<(Vec<String>, Vec<Option<(usize, usize)>>)> {
    if prompt_len <= prefix_len {
        anyhow::bail!(
            "a session ladder needs a prompt longer than its cached prefix \
             ({prompt_len} <= {prefix_len})"
        );
    }
    let page = page_tokens.max(1);
    let local_len = prompt_len - prefix_len;
    // The caller derives this from the request's rendered structure; round it
    // again here so a mis-sized argument can only shorten the span, never move
    // the split past the reproduced prefix or off a page edge.
    let split = if exact_end.replaces_whole_page_split() {
        0
    } else if exact_end.unaligned() && session_boundary < prompt_len {
        session_boundary
    } else {
        session_boundary.min(prompt_len.saturating_sub(1)) / page * page
    };
    let local_split = split.saturating_sub(prefix_len).min(local_len);
    let (mut ladder, mut out_windows) = default_ladder_split(pkg, local_len, budget, local_split)?;
    // A split of 0 leaves `default_ladder_split`'s snapshot at the prompt's
    // end and its trailing close after the decode steps. The prompt end
    // includes the assistant marker and is not one `serve::session_store_tokens`
    // may advertise, so drop both instead of launching a snapshot the cache
    // must refuse — unless the exact end is the checkpoint: then the first
    // snapshot (the prompt end, before any decode) stays and only the trailing
    // one goes, because it would overwrite the row with generated tokens.
    if local_split == 0 {
        let keep_prompt_end =
            exact_end.full_hit() && (exact_end.unaligned() || prompt_len.is_multiple_of(page));
        let contracts = &pkg.model.graphs;
        let mut kept_names = Vec::with_capacity(ladder.len());
        let mut kept_windows = Vec::with_capacity(out_windows.len());
        let mut kept_snapshot = false;
        for (name, window) in ladder.into_iter().zip(out_windows) {
            let is_snapshot = contracts
                .iter()
                .any(|graph| graph.name == name && graph.kind == kind::SNAPSHOT);
            if is_snapshot {
                if !keep_prompt_end || kept_snapshot {
                    continue;
                }
                kept_snapshot = true;
            }
            kept_names.push(name);
            kept_windows.push(window);
        }
        ladder = kept_names;
        out_windows = kept_windows;
    }
    if prefix_len > 0 {
        for window in out_windows.iter_mut().flatten() {
            window.0 += prefix_len;
            window.1 += prefix_len;
        }
        let contracts = &pkg.model.graphs;
        let restore = restore_graph_name(&pkg.model)
            .ok_or_else(|| anyhow::anyhow!("the package declares no restore graph"))?;
        let init = ladder.iter().position(|name| {
            contracts
                .iter()
                .any(|graph| graph.name == *name && graph.kind == kind::INIT)
        });
        match init {
            Some(at) => ladder[at] = restore,
            None => {
                ladder.insert(0, restore);
                out_windows.insert(0, None);
            }
        }
    }
    Ok((ladder, out_windows))
}

/// [`CompiledContractCache`]-backed counterpart of [`default_ladder_split`].
pub(crate) fn default_ladder_split_cached(
    cache: &CompiledContractCache,
    prompt_len: usize,
    budget: u32,
    split: usize,
) -> Result<(Vec<String>, Vec<Option<(usize, usize)>>)> {
    let buckets = cache.named_prefill_buckets();
    if buckets.is_empty() {
        anyhow::bail!("the package declares no prefill graph");
    }
    let chunk_cap = prefill_chunk();
    let est_chunks = if chunk_cap > 0 {
        prompt_len.div_ceil(chunk_cap)
    } else {
        1
    };
    let cap_hint = est_chunks
        .saturating_add(4)
        .saturating_add(budget.max(1) as usize);
    let mut names: Vec<String> = Vec::with_capacity(cap_hint);
    let mut windows: Vec<Option<(usize, usize)>> = Vec::with_capacity(cap_hint);
    if let Some(name) = cache.init_graph() {
        names.push(name.to_owned());
        windows.push(None);
    }
    let push_chunks = |names: &mut Vec<String>,
                       windows: &mut Vec<Option<(usize, usize)>>,
                       from: usize,
                       to: usize| {
        for chunk in crate::prefill_policy::chunk_ladder(to - from, chunk_cap, buckets) {
            names.push(chunk.name);
            windows.push(Some((from + chunk.start, from + chunk.end)));
        }
    };
    let split = split.min(prompt_len);
    let snapshot = cache.snapshot_graph();
    if split > 0 {
        push_chunks(&mut names, &mut windows, 0, split);
        if let Some(name) = snapshot {
            names.push(name.to_owned());
            windows.push(None);
        }
        push_chunks(&mut names, &mut windows, split, prompt_len);
    } else {
        push_chunks(&mut names, &mut windows, 0, prompt_len);
        if let Some(name) = snapshot {
            names.push(name.to_owned());
            windows.push(None);
        }
    }
    if let Some(name) = cache.decode_graph() {
        for _ in 1..budget.max(1) {
            names.push(name.to_owned());
            windows.push(None);
        }
    }
    if split == 0 {
        if let Some(name) = snapshot {
            names.push(name.to_owned());
            windows.push(None);
        }
    }
    Ok((names, windows))
}

/// [`CompiledContractCache`]-backed counterpart of [`default_ladder_session`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn default_ladder_session_cached(
    cache: &CompiledContractCache,
    pkg: &PackageContracts,
    prompt_len: usize,
    budget: u32,
    prefix_len: usize,
    page_tokens: usize,
    session_boundary: usize,
    exact_end: crate::serve::PrefixExact,
) -> Result<(Vec<String>, Vec<Option<(usize, usize)>>)> {
    if prompt_len <= prefix_len {
        anyhow::bail!(
            "a session ladder needs a prompt longer than its cached prefix \
             ({prompt_len} <= {prefix_len})"
        );
    }
    let page = page_tokens.max(1);
    let local_len = prompt_len - prefix_len;
    let split = if exact_end.replaces_whole_page_split() {
        0
    } else if exact_end.unaligned() && session_boundary < prompt_len {
        session_boundary
    } else {
        session_boundary.min(prompt_len.saturating_sub(1)) / page * page
    };
    let local_split = split.saturating_sub(prefix_len).min(local_len);
    let (mut ladder, mut out_windows) =
        default_ladder_split_cached(cache, local_len, budget, local_split)?;
    if local_split == 0 {
        let keep_prompt_end =
            exact_end.full_hit() && (exact_end.unaligned() || prompt_len.is_multiple_of(page));
        let mut kept_snapshot = false;
        let mut write = 0usize;
        for read in 0..ladder.len() {
            let is_snapshot = cache.is_graph_kind(pkg, &ladder[read], kind::SNAPSHOT);
            if is_snapshot {
                if !keep_prompt_end || kept_snapshot {
                    continue;
                }
                kept_snapshot = true;
            }
            if write != read {
                ladder.swap(write, read);
                out_windows.swap(write, read);
            }
            write += 1;
        }
        ladder.truncate(write);
        out_windows.truncate(write);
    }
    if prefix_len > 0 {
        for window in out_windows.iter_mut().flatten() {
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
                out_windows.insert(0, None);
            }
        }
    }
    Ok((ladder, out_windows))
}

