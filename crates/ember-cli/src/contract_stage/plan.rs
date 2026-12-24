//! Ladder construction: graph order, staging windows and the default
//! ladders. Moved out of `contract_stage.rs` unchanged.
use super::*;
#[cfg(test)]
pub fn ladder(
    pkg: &PackageContracts,
    plan: &LoadPlan,
    names: &[&str],
    ids: &[u32],
    resume: Option<Resume>,
    budget: u32,
    sampling: &ember_core::stage::Sampling,
    images: &[ember_core::VisionInputs],
    windows: &[Option<(usize, usize)>],
    placement: Placement<'_>,
) -> Result<(Frame, Vec<Report>)> {
    ladder_with_grammar(
        pkg, plan, names, ids, resume, budget, sampling, images, windows, placement, None,
    )
}

/// Pre-indexed per-buffer packed-token capacities for `O(1)` lookup inside
/// [`prefill_graph_capacity_indexed`], matching `packed_token_capacity`.
pub(super) struct BufferCapacityIndex<'a> {
    tokens_by_name: std::collections::HashMap<&'a str, Option<u64>, FxBuildHasher>,
}

impl<'a> BufferCapacityIndex<'a> {
    pub(super) fn new(plan: &'a LoadPlan) -> Self {
        let mut tokens_by_name =
            std::collections::HashMap::with_capacity_and_hasher(plan.buffers.len(), FxBuildHasher);
        for buffer in &plan.buffers {
            tokens_by_name
                .entry(buffer.name.as_str())
                .or_insert_with(|| {
                    let width = ember_core::plan::dtype_width(&buffer.dtype);
                    if width == 0 {
                        return None;
                    }
                    let row = buffer
                        .shape
                        .get(1..)
                        .map_or(1, |shape| shape.iter().product::<u64>())
                        .max(1);
                    Some(buffer.capacity / width / row)
                });
        }
        Self { tokens_by_name }
    }

    pub(super) fn packed_token_capacity(
        &self,
        contract: &ember_core::GraphContract,
    ) -> Option<u64> {
        let mut capacity: Option<u64> = None;
        for input in &contract.inputs {
            if input.indexing != ember_core::stage_contract::indexing::PACKED_TOKEN {
                continue;
            }
            if !matches!(input.source, 7 | 9 | 10) {
                continue;
            }
            let tokens = (*self.tokens_by_name.get(input.name.as_str())?)?;
            capacity = Some(capacity.map_or(tokens, |current: u64| current.min(tokens)));
        }
        capacity.filter(|tokens| *tokens > 0)
    }

    pub(super) fn prefill_graph_capacity(
        &self,
        contract: &ember_core::GraphContract,
    ) -> Option<usize> {
        if !kind::is_prefill(contract.kind) {
            return None;
        }
        self.packed_token_capacity(contract)
            .and_then(|tokens| usize::try_from(tokens).ok())
            .or_else(|| capacity_of(&contract.name))
    }
}

/// The token capacity of one prefill graph from the plan's buffers.
///
/// The graph's name is only the fallback: a package may capture `prefill256`
/// with a token buffer sized for a 133-token prompt, and a 134-token chunk
/// would run past that buffer even though the name says 256.
pub(super) fn prefill_graph_capacity(
    contract: &ember_core::GraphContract,
    plan: &LoadPlan,
) -> Option<usize> {
    if !kind::is_prefill(contract.kind) {
        return None;
    }
    ember_core::stage_contract::packed_token_capacity(contract, plan)
        .and_then(|tokens| usize::try_from(tokens).ok())
        .or_else(|| capacity_of(&contract.name))
}

/// Reuse the index that resolved the named windows when staging the fitted
/// launches. Both passes must choose the same (first) declaration of a name.
pub(super) struct FittedLadder<'a> {
    pub(super) names: Vec<String>,
    pub(super) windows: Vec<Option<(usize, usize)>>,
    graphs: FittedGraphs<'a>,
}

enum FittedGraphs<'a> {
    Short([Option<&'a ember_core::GraphContract>; 3]),
    Indexed(std::collections::HashMap<&'a str, &'a ember_core::GraphContract, FxBuildHasher>),
}

impl<'a> FittedGraphs<'a> {
    fn resolve(&self, launch: usize, name: &str) -> Option<&'a ember_core::GraphContract> {
        match self {
            Self::Short(graphs) => graphs[launch],
            Self::Indexed(graphs) => graphs.get(name).copied(),
        }
    }
}

/// A restore/resume pair or a single explicitly windowed prefill (possibly
/// followed by a snapshot) needs neither a bucket search nor terminal
/// deferral. Resolve just its named declarations, using the same first-match
/// and actual buffer capacity rules as the general fitter.
fn fit_short_ladder<'a>(
    pkg: &'a PackageContracts,
    plan: &LoadPlan,
    names: &[&str],
    windows: &[Option<(usize, usize)>],
) -> Option<FittedLadder<'a>> {
    if names.len() > 3 || names.len() != windows.len() {
        return None;
    }
    let mut graphs = [None; 3];
    let mut saw_prefill = false;
    for ((&name, &window), slot) in names.iter().zip(windows).zip(&mut graphs) {
        let graph = pkg.model.graphs.iter().find(|g| g.name == name)?;
        if kind::is_prefill(graph.kind) {
            let (start, end) = window?;
            let len = end.saturating_sub(start);
            if saw_prefill || prefill_graph_capacity(graph, plan).is_some_and(|c| c > 0 && len > c)
            {
                return None;
            }
            saw_prefill = true;
        }
        *slot = Some(graph);
    }
    Some(FittedLadder {
        names: names.iter().map(|&name| name.to_owned()).collect(),
        windows: windows.to_vec(),
        graphs: FittedGraphs::Short(graphs),
    })
}

/// Replace a prefill launch whose named graph cannot stage its window with the
/// smallest declared bucket that can, or split the window when no bucket is
/// that wide.
///
/// The serve ladder chooses a bucket by its name (`prefill256` holds 256
/// tokens), but the graph the package actually exported stages only the rows
/// its self-contained buffer can hold. In the `docs/156` narrow-capture
/// package that `prefill256` holds 133 rows; every prompt of 134 or more
/// tokens overflowed it, and the sampler's fail-closed return became an
/// anonymous HTTP 500 (the #255 full-run receipt: all 58 prefill failures are
/// >=134 prompt tokens, all 1261 completions <=133).
///
/// Only a window the named graph cannot hold is changed, so a package whose
/// buffers match its names keeps its exact ladder.
pub(super) fn fit_prefill_windows<'a>(
    pkg: &'a PackageContracts,
    plan: &LoadPlan,
    names: &[&str],
    windows: &[Option<(usize, usize)>],
    prompt_len: usize,
    start_offset: usize,
    media: bool,
) -> Result<FittedLadder<'a>> {
    if let Some(fitted) = fit_short_ladder(pkg, plan, names, windows) {
        return Ok(fitted);
    }
    let terminals = TerminalIndex::new(&pkg.model.graphs);
    let buf_caps = BufferCapacityIndex::new(plan);
    let mut cached_buckets: Option<Vec<(usize, String)>> = None;
    let build_buckets = || {
        let mut buckets: Vec<(usize, String)> = pkg
            .model
            .graphs
            .iter()
            .filter(|graph| terminals.is_ladder_prefill(graph))
            .filter(|graph| !media || !crate::prefill_policy::is_piped_prefill(&graph.name))
            .filter_map(|graph| {
                buf_caps
                    .prefill_graph_capacity(graph)
                    .filter(|capacity| *capacity > 0)
                    .map(|capacity| (capacity, graph.name.clone()))
            })
            .collect();
        buckets.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        buckets
    };
    let mut graphs_by_name: std::collections::HashMap<
        &str,
        &ember_core::GraphContract,
        FxBuildHasher,
    > = std::collections::HashMap::with_capacity_and_hasher(pkg.model.graphs.len(), FxBuildHasher);
    for graph in &pkg.model.graphs {
        graphs_by_name.entry(graph.name.as_str()).or_insert(graph);
    }
    let mut out_names = Vec::with_capacity(names.len());
    let mut out_windows = Vec::with_capacity(names.len());
    let mut staged = start_offset;
    for (index, name) in names.iter().enumerate() {
        let contract = graphs_by_name.get(*name).copied();
        let window = match windows.get(index).copied().flatten() {
            Some(window) => Some(window),
            None => {
                // The `default_ladder` form has no explicit windows: its loop
                // derives each prefill's window from the graph's name. Rebuild
                // that window here so a graph narrower than its name is fitted
                // too; otherwise a windowless `prefill256` silently stages the
                // whole 134-token prompt into a 133-token buffer.
                let Some(contract) = contract else {
                    out_names.push((*name).to_string());
                    out_windows.push(None);
                    continue;
                };
                if !kind::is_prefill(contract.kind) {
                    out_names.push((*name).to_string());
                    out_windows.push(None);
                    continue;
                }
                let capacity = capacity_of(name).unwrap_or(0);
                if capacity == 0 {
                    out_names.push((*name).to_string());
                    out_windows.push(None);
                    continue;
                }
                let start = staged;
                let end = start.saturating_add(capacity).min(prompt_len);
                staged = end;
                Some((start, end))
            }
        };
        let Some((start, end)) = window else {
            out_names.push((*name).to_string());
            out_windows.push(None);
            continue;
        };
        staged = staged.max(end);
        let len = end.saturating_sub(start);
        let Some(contract) = contract else {
            out_names.push((*name).to_string());
            out_windows.push(Some((start, end)));
            continue;
        };
        let capacity = buf_caps.prefill_graph_capacity(contract).unwrap_or(len);
        if capacity == 0 || len <= capacity {
            out_names.push((*name).to_string());
            out_windows.push(Some((start, end)));
            continue;
        }
        anyhow::ensure!(
            !crate::prefill_policy::is_coexec_terminal_prefill(name),
            "{name}: terminal window of {len} tokens exceeds staging capacity {capacity}"
        );
        // The named graph is narrower than its window. Prefer one wider
        // bucket; only when the package declares none split at the widest.
        let buckets = cached_buckets.get_or_insert_with(build_buckets);
        let widest = buckets.last().map_or(0, |(capacity, _)| *capacity);
        if let Some((_, chosen)) = buckets.iter().find(|(capacity, _)| *capacity >= len) {
            out_names.push(chosen.clone());
            out_windows.push(Some((start, end)));
            continue;
        }
        let step = widest.max(1);
        let mut at = start;
        while at < end {
            let want = (end - at).min(step);
            let chosen = buckets
                .iter()
                .find(|(capacity, _)| *capacity >= want)
                .map(|(_, name)| name.clone())
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "no prefill bucket can stage {want} token(s); the package declares {:?}",
                        buckets
                            .iter()
                            .map(|(capacity, name)| (name.as_str(), *capacity))
                            .collect::<Vec<_>>()
                    )
                })?;
            out_names.push(chosen);
            out_windows.push(Some((at, at + want)));
            at += want;
        }
    }
    terminal::defer_to_terminal_indexed(
        pkg,
        &terminals,
        &buf_caps,
        &graphs_by_name,
        &mut out_names,
        &mut out_windows,
        media,
    );
    Ok(FittedLadder {
        names: out_names,
        windows: out_windows,
        graphs: FittedGraphs::Indexed(graphs_by_name),
    })
}

pub(super) enum CachedFitted<'a> {
    Short {
        names: &'a [&'a str],
        windows: &'a [Option<(usize, usize)>],
        indices: [usize; 3],
    },
    Owned {
        names: Vec<String>,
        windows: Vec<Option<(usize, usize)>>,
    },
}

/// Convert `CompiledGraphStage::plan_local_state` into `Planned`, keeping
/// symbolic zero-fill writes (`Uniform { byte: 0x00, len }` -> `data: None`)
/// so `LocalStateBurstArena`, `AdmissionResident`, and `RoundStager` avoid
/// allocating, scattering, and DMA-copying neutral `517 KiB` `PromptHistogram`
/// rows on `init*`/`restore*` rungs.
pub(super) fn plan_local_state_as_planned(
    compiled: &ember_core::stage_contract::CompiledGraphStage,
    contract: &ember_core::GraphContract,
    plan: &LoadPlan,
    ctx: &StageCtx<'_>,
    launch: usize,
) -> ember_core::stage_contract::Planned {
    let local = compiled.plan_local_state(contract, plan, ctx);
    ember_core::stage_contract::Planned {
        writes: local
            .writes
            .into_iter()
            .map(|w| {
                let (len, data) = match w.payload {
                    ember_core::stage_contract::LocalWritePayload::Uniform { byte: 0x00, len } => {
                        (len, None)
                    }
                    other => {
                        let bytes = other.into_bytes();
                        (bytes.len(), Some(bytes))
                    }
                };
                ember_core::frame::FrameWrite {
                    launch,
                    buffer: w.buffer.to_string(),
                    offset: w.offset,
                    alloc: w.alloc.as_deref().map(str::to_owned),
                    len,
                    data,
                    addr: w.addr,
                    synchronous: false,
                    stream: None,
                }
            })
            .collect(),
        skipped: local.skipped,
        grammar_skipped: local.grammar_skipped,
        grammar_mask: local.grammar_mask,
        grammar_flag: local.grammar_flag,
        capacity_refused: local.capacity_refused,
    }
}

fn fit_short_ladder_cached<'a>(
    cache: &CompiledContractCache,
    pkg: &PackageContracts,
    names: &'a [&'a str],
    windows: &'a [Option<(usize, usize)>],
) -> Option<CachedFitted<'a>> {
    if names.len() > 3 || names.len() != windows.len() {
        return None;
    }
    let mut indices = [0usize; 3];
    let mut saw_prefill = false;
    for (slot, (&name, &window)) in indices.iter_mut().zip(names.iter().zip(windows)) {
        let idx = cache.graph_index(name)?;
        let graph = &pkg.model.graphs[idx];
        if kind::is_prefill(graph.kind) {
            let (start, end) = window?;
            let len = end.saturating_sub(start);
            if saw_prefill
                || cache
                    .prefill_capacity_by_idx(idx)
                    .is_some_and(|c| c > 0 && len > c)
            {
                return None;
            }
            saw_prefill = true;
        }
        *slot = idx;
    }
    Some(CachedFitted::Short {
        names,
        windows,
        indices,
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn fit_prefill_windows_cached<'a>(
    cache: &CompiledContractCache,
    pkg: &PackageContracts,
    names: &'a [&'a str],
    windows: &'a [Option<(usize, usize)>],
    prompt_len: usize,
    start_offset: usize,
    media: bool,
) -> Result<CachedFitted<'a>> {
    if let Some(fitted) = fit_short_ladder_cached(cache, pkg, names, windows) {
        return Ok(fitted);
    }
    let buckets = cache.buckets(media);
    let mut out_names = Vec::with_capacity(names.len());
    let mut out_windows = Vec::with_capacity(names.len());
    let mut staged = start_offset;
    for (index, name) in names.iter().enumerate() {
        let idx = cache.graph_index(name);
        let contract = idx.map(|i| &pkg.model.graphs[i]);
        let window = match windows.get(index).copied().flatten() {
            Some(window) => Some(window),
            None => {
                let Some(contract) = contract else {
                    out_names.push((*name).to_string());
                    out_windows.push(None);
                    continue;
                };
                if !kind::is_prefill(contract.kind) {
                    out_names.push((*name).to_string());
                    out_windows.push(None);
                    continue;
                }
                let capacity = capacity_of(name).unwrap_or(0);
                if capacity == 0 {
                    out_names.push((*name).to_string());
                    out_windows.push(None);
                    continue;
                }
                let start = staged;
                let end = start.saturating_add(capacity).min(prompt_len);
                staged = end;
                Some((start, end))
            }
        };
        let Some((start, end)) = window else {
            out_names.push((*name).to_string());
            out_windows.push(None);
            continue;
        };
        staged = staged.max(end);
        let len = end.saturating_sub(start);
        let Some(idx) = idx else {
            out_names.push((*name).to_string());
            out_windows.push(Some((start, end)));
            continue;
        };
        let capacity = cache.prefill_capacity_by_idx(idx).unwrap_or(len);
        if capacity == 0 || len <= capacity {
            out_names.push((*name).to_string());
            out_windows.push(Some((start, end)));
            continue;
        }
        anyhow::ensure!(
            !crate::prefill_policy::is_coexec_terminal_prefill(name),
            "{name}: terminal window of {len} tokens exceeds staging capacity {capacity}"
        );
        let widest = buckets.last().map_or(0, |(capacity, _)| *capacity);
        if let Some((_, chosen)) = buckets.iter().find(|(capacity, _)| *capacity >= len) {
            out_names.push(chosen.clone());
            out_windows.push(Some((start, end)));
            continue;
        }
        let step = widest.max(1);
        let mut at = start;
        while at < end {
            let want = (end - at).min(step);
            let chosen = buckets
                .iter()
                .find(|(capacity, _)| *capacity >= want)
                .map(|(_, name)| name.clone())
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "no prefill bucket can stage {want} token(s); the package declares {:?}",
                        buckets
                            .iter()
                            .map(|(capacity, name)| (name.as_str(), *capacity))
                            .collect::<Vec<_>>()
                    )
                })?;
            out_names.push(chosen);
            out_windows.push(Some((at, at + want)));
            at += want;
        }
    }
    terminal::defer_to_terminal_cached(pkg, cache, &mut out_names, &mut out_windows, media);
    Ok(CachedFitted::Owned {
        names: out_names,
        windows: out_windows,
    })
}

/// The grammar buffers must be declared at the indexing the stager writes them
/// at: `admission_grammar_mask`/`admission_grammar_enabled` are `ActiveRow`
/// (one row per active lane), `sampling_grammar_mask` is `RequestRow` (one row
/// per request slot). Measured on every flarepack-latest package's contract.
///
/// A package that binds either buffer at another indexing would receive the
/// mask at another lane's or slot's row - a stale constraint that no shape check
/// sees. Refuse it before a frame is built rather than stage into the wrong row.
pub(super) fn check_grammar_indexing(model: &ModelContract) -> Result<()> {
    check_grammar_indexing_scoped(model, false)
}

/// Mirror of [`check_grammar_indexing`] for embedded `narrow-*` graphs when
/// `parallelism.supports_narrow_mode()` is active.
pub(crate) fn check_narrow_grammar_indexing(model: &ModelContract) -> Result<()> {
    check_grammar_indexing_scoped(model, true)
}

fn check_grammar_indexing_scoped(model: &ModelContract, narrow_only: bool) -> Result<()> {
    use ember_core::contract::indexing_name;
    use ember_core::stage_contract::{grammar_input, indexing, GrammarInput};
    for graph in &model.graphs {
        let in_scope = if narrow_only {
            ember_core::is_narrow_graph_name(&graph.name)
                || ember_core::is_cp_decode_graph_name(&graph.name)
        } else {
            ember_core::is_served_graph_name(&graph.name)
        };
        if !in_scope {
            continue;
        }
        for input in &graph.inputs {
            // Classify by the declared source and the graph's operation, not by
            // buffer name: a renamed buffer reaches the same stager and must
            // satisfy the same row layout.
            let Some(part) = grammar_input(input.source) else {
                continue;
            };
            let admission = matches!(graph.kind, kind::INIT | kind::RESTORE);
            let want = match part {
                GrammarInput::Mask if admission => indexing::ACTIVE_ROW,
                GrammarInput::Mask => indexing::REQUEST_ROW,
                // The enable flag is a per-active-lane scalar wherever a package
                // binds it; the store packages bind it at admission.
                GrammarInput::Enabled => indexing::ACTIVE_ROW,
            };
            if input.indexing != want {
                anyhow::bail!(
                    "{} declares {} at indexing {} ({}), but the grammar stager writes \
                     it at {} ({}): the value would land on another lane's or slot's row",
                    graph.name,
                    input.name,
                    input.indexing,
                    indexing_name(input.indexing),
                    want,
                    indexing_name(want)
                );
            }
        }
    }
    Ok(())
}

/// An enabled grammar needs both halves staged somewhere in the ladder, and a
/// launch must never stage the enable flag without a mask. A flag-only launch
/// turns on a sampler that then reads whatever mask bytes the previous request
/// left in that slot; a ladder with a mask but no flag stages a constraint the
/// sampler never applies. Mask-only launches are legal: prefill and decode reuse
/// the mask and flag the admission launch staged.
pub(super) fn check_grammar_writes(launches: &[(&str, bool, bool, bool)]) -> Result<()> {
    for (name, sample, mask, flag) in launches {
        if *flag && !*mask {
            anyhow::bail!(
                "{name}: stages the grammar enable flag without a mask; refusing the \
                 launch rather than sampling against stale mask bytes"
            );
        }
        if *sample && !*mask {
            anyhow::bail!(
                "{name}: samples without staging a grammar mask; the sampler would read \
                 the previous launch's mask, so the launch is refused"
            );
        }
    }
    if !launches.iter().any(|(_, _, mask, _)| *mask) {
        anyhow::bail!(
            "the grammar request stages no mask in any launch: enabling the grammar \
             would constrain nothing"
        );
    }
    if !launches.iter().any(|(_, _, _, flag)| *flag) {
        anyhow::bail!(
            "the grammar request stages no enable flag in any launch: the staged mask \
             would be ignored by the sampler"
        );
    }
    Ok(())
}

/// Write the fail-closed sampler sentinel into `request_pending_token` before a
/// sampling launch.
///
/// The package's `sample_kernel` publishes the chosen id there. When every valid
/// logit is `-inf` - an all-zero grammar row, i.e. grammar completion - it
/// returns without writing, so whatever the page held becomes the record's
/// token: a zero-initialised slot publishes token 0 (`<pad>`), and a reused slot
/// republishes the previous request's id. Staging `-1` first makes "no token
/// published" observable; the record reader maps that sentinel to no
/// publication, and the grammar lane finishes with `stop`.
///
/// `None` when the package declares no `request_pending_token`, or the slot is
/// outside the declared buffer; such a package cannot have this output page.
pub(super) fn sampler_sentinel_write_for_capacity(
    capacity: u64,
    launch: usize,
    slot: i64,
) -> Option<FrameWrite> {
    let offset = u64::try_from(slot).ok()?.checked_mul(8)?;
    if offset.checked_add(8)? > capacity {
        return None;
    }
    Some(FrameWrite {
        launch,
        buffer: "request_pending_token".to_string(),
        offset,
        alloc: None,
        data: Some((-1i64).to_le_bytes().to_vec()),
        len: 8,
        addr: 0,
        synchronous: false,
        stream: None,
    })
}

/// Whether a graph binds the sampler output page as a *host input*. Such a
/// launch stages the page from the request frame (`ValueSource::PendingToken`
/// or `PromptAndPendingToken`), so the sentinel must not replace a value the
/// contract stages itself.
pub(super) fn binds_pending_token(contract: &ember_core::GraphContract) -> bool {
    contract
        .inputs
        .iter()
        .any(|i| i.name == "request_pending_token")
}

/// Whether a launch consumes `request_pending_token` as its next-token input and
/// therefore must not have the fail-closed sentinel staged over it.
///
/// A decode-family graph can name the page in field 7 (`pending_token`) instead
/// of binding it as a host input: the previous launch's sampler writes the page
/// and the graph reads it directly, exactly like the official runtime. Staging
/// `-1` before that launch replaces the token the graph is meant to consume, and
/// every decode step then samples the sentinel. Prefill is deliberately excluded
/// even when it names the page: the reference requires `pending < 0` before a
/// prefill, and a prefill's own sample is the first token.
pub(crate) fn consumes_pending_page(contract: &ember_core::GraphContract) -> bool {
    binds_pending_token(contract)
        || (matches!(
            contract.kind,
            kind::DECODE | kind::SPECULATIVE | kind::MIXED
        ) && contract.pending_token.as_deref() == Some("request_pending_token"))
}

/// The ladder with the request's grammar: `Some((mask_words, enabled))` stages
/// the real packed mask row and the enable flag through every launch the ladder
/// builds (init admission and prefill chunks alike), so the last prefill
/// chunk's sample is constrained from token 0. `None` is byte-identical to the
/// ladder without a grammar (docs/50 slice 2).
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub fn ladder_with_grammar(
    pkg: &PackageContracts,
    plan: &LoadPlan,
    names: &[&str],
    ids: &[u32],
    resume: Option<Resume>,
    budget: u32,
    sampling: &ember_core::stage::Sampling,
    images: &[ember_core::VisionInputs],
    windows: &[Option<(usize, usize)>],
    placement: Placement<'_>,
    grammar: Option<(&[u32], bool)>,
) -> Result<(Frame, Vec<Report>)> {
    ladder_with_audio_and_grammar(
        pkg, plan, names, ids, resume, budget, sampling, images, None, windows, placement, grammar,
        1,
    )
}

/// Stage a request whose audio tower must publish before the ordinary prefill.
#[allow(clippy::too_many_arguments)]
pub fn ladder_with_audio(
    pkg: &PackageContracts,
    plan: &LoadPlan,
    names: &[&str],
    ids: &[u32],
    resume: Option<Resume>,
    budget: u32,
    sampling: &ember_core::stage::Sampling,
    images: &[ember_core::VisionInputs],
    audio: Option<&ember_core::audio::AudioInputs>,
    windows: &[Option<(usize, usize)>],
    placement: Placement<'_>,
) -> Result<(Frame, Vec<Report>)> {
    ladder_with_audio_and_grammar(
        pkg, plan, names, ids, resume, budget, sampling, images, audio, windows, placement, None, 1,
    )
}

/// Stage a text ladder whose first launch carries `first_sequence`, not 1.
///
/// Every other ladder opens a request, so its launches are the request's
/// first submissions. A launch staged after the request has decoded (the
/// `--reply-continue` decode-end snapshot, docs/1049-reply-continue.md) must
/// stay above the rounds already committed: the runtime requires the
/// submission sequence positive and monotonic.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub fn ladder_at_sequence(
    pkg: &PackageContracts,
    plan: &LoadPlan,
    names: &[&str],
    ids: &[u32],
    resume: Option<Resume>,
    budget: u32,
    sampling: &ember_core::stage::Sampling,
    windows: &[Option<(usize, usize)>],
    placement: Placement<'_>,
    first_sequence: i64,
) -> Result<(Frame, Vec<Report>)> {
    ladder_with_audio_and_grammar(
        pkg,
        plan,
        names,
        ids,
        resume,
        budget,
        sampling,
        &[],
        None,
        windows,
        placement,
        None,
        first_sequence.max(1),
    )
}

/// Pre-compiled counterpart of [`ladder`] backed by [`CompiledContractCache`],
/// producing byte-identical [`Frame`] writes and [`Report`]s without per-request
/// `BufferCapacityIndex` / `TerminalIndex` / `PlanLookup` rebuilds.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn ladder_compiled(
    cache: &mut CompiledContractCache,
    pkg: &PackageContracts,
    plan: &LoadPlan,
    names: &[&str],
    ids: &[u32],
    resume: Option<Resume>,
    budget: u32,
    sampling: &ember_core::stage::Sampling,
    images: &[ember_core::VisionInputs],
    windows: &[Option<(usize, usize)>],
    placement: Placement<'_>,
) -> Result<(Frame, Vec<Report>)> {
    ladder_with_audio_and_grammar_impl(
        Some(cache),
        pkg,
        plan,
        names,
        ids,
        resume,
        budget,
        sampling,
        images,
        None,
        windows,
        placement,
        None,
        1,
    )
}

/// Live-serving counterpart of [`ladder_compiled`] that optionally elides
/// neutral-penalty `PromptHistogram` CPU scatter and `517 KiB` heap
/// materialization on `init*`/`restore*` rungs (`elide_neutral_prompt_histogram`),
/// emitting symbolic zero-fill [`FrameWrite`]s (`data: None`) so
/// `LocalStateBurstArena` and `AdmissionResident` skip redundant H2D DMA.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn ladder_compiled_serving(
    cache: &mut CompiledContractCache,
    pkg: &PackageContracts,
    plan: &LoadPlan,
    names: &[&str],
    ids: &[u32],
    resume: Option<Resume>,
    budget: u32,
    sampling: &ember_core::stage::Sampling,
    images: &[ember_core::VisionInputs],
    windows: &[Option<(usize, usize)>],
    placement: Placement<'_>,
    elide_neutral_prompt_histogram: bool,
) -> Result<(Frame, Vec<Report>)> {
    ladder_with_audio_and_grammar_opts(
        Some(cache),
        pkg,
        plan,
        names,
        ids,
        resume,
        budget,
        sampling,
        images,
        None,
        windows,
        placement,
        None,
        1,
        elide_neutral_prompt_histogram,
        false,
        None,
    )
}

/// Deferred-direct serving counterpart of [`ladder_compiled_serving`].
///
/// Validates every `launch > 0` text `PREFILL` / `TERMINAL_PREFILL` rung
/// infallibly in `O(1)` via [`ember_core::CompiledGraphStage::direct_single_prefill_bytes_infallibly`]
/// without allocating intermediate `FrameWrite` / `Vec<u8>` buffers at
/// admission, and keeps local-state rungs (`init*`, `restore*`, `snapshot*`,
/// `resume*`) directly as zero-materialization [`DeferredLocalLaunches`]
/// (`LocalStageWrite` with `Inline`/`PrefixUniform`/`Uniform` payloads and
/// cached `Arc<str>` names). Rungs executed via `cp4_prefill*`, `cp2_prefill*`,
/// `coexec_prefill*`, `coexec_terminal_prefill*`, `packed_prefill*`, `narrow-prefill*`, or direct
/// single-prefill upload never allocate those writes at all; native single-lane
/// and local-state burst launchers consume deferred prefills and
/// `DeferredLocalLaunches` directly with zero `FrameWrite` round-tripping.
#[allow(clippy::too_many_arguments)]
pub(crate) fn ladder_compiled_serving_deferred(
    cache: &mut CompiledContractCache,
    pkg: &PackageContracts,
    plan: &LoadPlan,
    names: &[&str],
    ids: &[u32],
    resume: Option<Resume>,
    budget: u32,
    sampling: &ember_core::stage::Sampling,
    images: &[ember_core::VisionInputs],
    windows: &[Option<(usize, usize)>],
    placement: Placement<'_>,
    elide_neutral_prompt_histogram: bool,
) -> Result<(Frame, DeferredLocalLaunches, Vec<Report>)> {
    let mut local_launches = DeferredLocalLaunches::default();
    let (frame, reports) = ladder_with_audio_and_grammar_opts(
        Some(cache),
        pkg,
        plan,
        names,
        ids,
        resume,
        budget,
        sampling,
        images,
        None,
        windows,
        placement,
        None,
        1,
        elide_neutral_prompt_histogram,
        true,
        Some(&mut local_launches),
    )?;
    Ok((frame, local_launches, reports))
}

/// Live-serving counterpart of [`ladder_with_audio_compiled`] that optionally
/// elides neutral-penalty `PromptHistogram` CPU scatter and `517 KiB` heap
/// materialization on `init*`/`restore*` rungs (`elide_neutral_prompt_histogram`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn ladder_with_audio_compiled_serving(
    cache: &mut CompiledContractCache,
    pkg: &PackageContracts,
    plan: &LoadPlan,
    names: &[&str],
    ids: &[u32],
    resume: Option<Resume>,
    budget: u32,
    sampling: &ember_core::stage::Sampling,
    images: &[ember_core::VisionInputs],
    audio: Option<&ember_core::audio::AudioInputs>,
    windows: &[Option<(usize, usize)>],
    placement: Placement<'_>,
    elide_neutral_prompt_histogram: bool,
) -> Result<(Frame, Vec<Report>)> {
    ladder_with_audio_and_grammar_opts(
        Some(cache),
        pkg,
        plan,
        names,
        ids,
        resume,
        budget,
        sampling,
        images,
        audio,
        windows,
        placement,
        None,
        1,
        elide_neutral_prompt_histogram,
        false,
        None,
    )
}

/// Pre-compiled counterpart of [`ladder_with_audio`] backed by
/// [`CompiledContractCache`].
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn ladder_with_audio_compiled(
    cache: &mut CompiledContractCache,
    pkg: &PackageContracts,
    plan: &LoadPlan,
    names: &[&str],
    ids: &[u32],
    resume: Option<Resume>,
    budget: u32,
    sampling: &ember_core::stage::Sampling,
    images: &[ember_core::VisionInputs],
    audio: Option<&ember_core::audio::AudioInputs>,
    windows: &[Option<(usize, usize)>],
    placement: Placement<'_>,
) -> Result<(Frame, Vec<Report>)> {
    ladder_with_audio_and_grammar_impl(
        Some(cache),
        pkg,
        plan,
        names,
        ids,
        resume,
        budget,
        sampling,
        images,
        audio,
        windows,
        placement,
        None,
        1,
    )
}

/// Pre-compiled counterpart of [`ladder_at_sequence`] backed by
/// [`CompiledContractCache`].
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn ladder_at_sequence_compiled(
    cache: &mut CompiledContractCache,
    pkg: &PackageContracts,
    plan: &LoadPlan,
    names: &[&str],
    ids: &[u32],
    resume: Option<Resume>,
    budget: u32,
    sampling: &ember_core::stage::Sampling,
    windows: &[Option<(usize, usize)>],
    placement: Placement<'_>,
    first_sequence: i64,
) -> Result<(Frame, Vec<Report>)> {
    ladder_with_audio_and_grammar_impl(
        Some(cache),
        pkg,
        plan,
        names,
        ids,
        resume,
        budget,
        sampling,
        &[],
        None,
        windows,
        placement,
        None,
        first_sequence.max(1),
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn ladder_with_audio_and_grammar(
    pkg: &PackageContracts,
    plan: &LoadPlan,
    names: &[&str],
    ids: &[u32],
    resume: Option<Resume>,
    budget: u32,
    sampling: &ember_core::stage::Sampling,
    images: &[ember_core::VisionInputs],
    audio: Option<&ember_core::audio::AudioInputs>,
    windows: &[Option<(usize, usize)>],
    placement: Placement<'_>,
    grammar: Option<(&[u32], bool)>,
    first_sequence: i64,
) -> Result<(Frame, Vec<Report>)> {
    ladder_with_audio_and_grammar_impl(
        None,
        pkg,
        plan,
        names,
        ids,
        resume,
        budget,
        sampling,
        images,
        audio,
        windows,
        placement,
        grammar,
        first_sequence,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn ladder_with_audio_and_grammar_impl(
    cache: Option<&mut CompiledContractCache>,
    pkg: &PackageContracts,
    plan: &LoadPlan,
    names: &[&str],
    ids: &[u32],
    resume: Option<Resume>,
    budget: u32,
    sampling: &ember_core::stage::Sampling,
    images: &[ember_core::VisionInputs],
    audio: Option<&ember_core::audio::AudioInputs>,
    windows: &[Option<(usize, usize)>],
    placement: Placement<'_>,
    grammar: Option<(&[u32], bool)>,
    first_sequence: i64,
) -> Result<(Frame, Vec<Report>)> {
    ladder_with_audio_and_grammar_opts(
        cache,
        pkg,
        plan,
        names,
        ids,
        resume,
        budget,
        sampling,
        images,
        audio,
        windows,
        placement,
        grammar,
        first_sequence,
        false,
        false,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn ladder_with_audio_and_grammar_opts(
    mut cache: Option<&mut CompiledContractCache>,
    pkg: &PackageContracts,
    plan: &LoadPlan,
    names: &[&str],
    ids: &[u32],
    resume: Option<Resume>,
    budget: u32,
    sampling: &ember_core::stage::Sampling,
    images: &[ember_core::VisionInputs],
    audio: Option<&ember_core::audio::AudioInputs>,
    windows: &[Option<(usize, usize)>],
    placement: Placement<'_>,
    grammar: Option<(&[u32], bool)>,
    first_sequence: i64,
    elide_neutral_prompt_histogram: bool,
    defer_direct_prefills: bool,
    mut local_launches: Option<&mut DeferredLocalLaunches>,
) -> Result<(Frame, Vec<Report>)> {
    if let Some(audio) = audio {
        validate_audio_request(pkg, plan, ids, audio)?;
        let slots = pkg.model.audio.as_ref().map_or(0, |a| a.feature_slots);
        if placement.audio_feature_slot < 0 || placement.audio_feature_slot as u64 >= slots {
            anyhow::bail!(
                "audio feature slot {} is outside the package's {slots} slot(s)",
                placement.audio_feature_slot
            );
        }
    }
    let media = !images.is_empty() || audio.is_some();
    let prefix_len = resume.map_or(0, |resume| resume.prefix_len);
    enum LadderSource<'a> {
        CachedShort {
            names: &'a [&'a str],
            windows: &'a [Option<(usize, usize)>],
            indices: [usize; 3],
        },
        CachedOwned {
            names: Vec<String>,
            windows: Vec<Option<(usize, usize)>>,
        },
        Uncached {
            names: Vec<String>,
            windows: Vec<Option<(usize, usize)>>,
            graphs: FittedGraphs<'a>,
        },
    }
    let source = match cache.as_deref_mut() {
        Some(c) => {
            c.ensure_ready(pkg, plan);
            match fit_prefill_windows_cached(
                c,
                pkg,
                names,
                windows,
                ids.len(),
                prefix_len,
                media,
            )? {
                CachedFitted::Short {
                    names,
                    windows,
                    indices,
                } => LadderSource::CachedShort {
                    names,
                    windows,
                    indices,
                },
                CachedFitted::Owned { names, windows } => {
                    LadderSource::CachedOwned { names, windows }
                }
            }
        }
        None => {
            let FittedLadder {
                names,
                windows,
                graphs,
            } = fit_prefill_windows(pkg, plan, names, windows, ids.len(), prefix_len, media)?;
            LadderSource::Uncached {
                names,
                windows,
                graphs,
            }
        }
    };
    let launch_count = match &source {
        LadderSource::CachedShort { names, .. } => names.len(),
        LadderSource::CachedOwned { names, .. } | LadderSource::Uncached { names, .. } => {
            names.len()
        }
    };
    let model = &pkg.model;
    let frontend = &pkg.frontend;
    let contracts = &model.graphs;
    if grammar.is_some_and(|(_, on)| on) {
        check_grammar_indexing(model)?;
    }
    if contracts.is_empty() {
        anyhow::bail!(
            "{} carries no graph contract; a package without one cannot be staged from declarations",
            pkg.path.display()
        );
    }
    let mut writes: Vec<FrameWrite> = if defer_direct_prefills {
        Vec::new()
    } else {
        Vec::with_capacity(launch_count * 16)
    };
    let mut reports = Vec::with_capacity(launch_count);
    let mut deferred_launches: Vec<bool> = if defer_direct_prefills {
        vec![false; launch_count]
    } else {
        Vec::new()
    };
    let mut decode = 0usize;
    let mut vision_seen = 0usize;
    let mut feature_offset: i64 = 0;
    let mut prefill_token_ids_staged: usize = 0;
    let (image_token, capacity, completion_frames, pending_token_capacity) = match cache.as_deref()
    {
        Some(c) => (
            c.image_token(),
            c.token_ids_capacity(),
            None,
            c.pending_token_capacity(),
        ),
        None => {
            let image_token = frontend
                .image
                .and_then(|i| i.image_token_id)
                .or(model.frontend.image_token.map(|t| t as u32))
                .unwrap_or(ember_core::stage::IMAGE_TOKEN);
            let capacity = plan
                .buffers
                .iter()
                .find(|b| b.name == "token_ids")
                .map_or(0, |b| b.capacity / 8);
            let frames = plan
                .buffers
                .iter()
                .find(|b| b.name == "completion_records")
                .and_then(|b| ember_core::completion::RecordLayout::from_shape(&b.shape))
                .map_or(1, |layout| layout.frames())
                .max(1) as i64;
            let pending_cap = plan
                .buffers
                .iter()
                .find(|b| b.name == "request_pending_token")
                .map(|b| b.capacity);
            (image_token, capacity, Some(frames), pending_cap)
        }
    };
    let audio_token = model.audio.as_ref().map_or(0, |a| a.audio_token);
    let eos_count = placement.eos_count.unwrap_or(frontend.eos_token_ids.len());
    let prompt_len = ids.len();
    let declared = pkg.max_sequence_tokens;
    let limit = match (declared, capacity) {
        (0, 0) => 0,
        (0, c) => c,
        (d, 0) => d,
        (d, c) => d.min(c),
    };
    fn window_at(source: &LadderSource<'_>, index: usize) -> Option<(usize, usize)> {
        match source {
            LadderSource::CachedShort { windows, .. } => windows.get(index).copied().flatten(),
            LadderSource::CachedOwned { windows, .. } | LadderSource::Uncached { windows, .. } => {
                windows.get(index).copied().flatten()
            }
        }
    }
    fn name_at<'a>(source: &'a LadderSource<'_>, index: usize) -> &'a str {
        match source {
            LadderSource::CachedShort { names, .. } => names[index],
            LadderSource::CachedOwned { names, .. } | LadderSource::Uncached { names, .. } => {
                names[index].as_str()
            }
        }
    }
    let chunked = (0..launch_count)
        .filter_map(|index| {
            window_at(&source, index)
                .map(|(a, b)| b.saturating_sub(a) as u64)
                .or_else(|| {
                    crate::prefill_policy::prefill_rung_tail(name_at(&source, index))
                        .and_then(|d| d.parse::<u64>().ok())
                })
        })
        .max();
    let full_hit = resume.is_some_and(|r| r.prefix_len == prompt_len);
    let staged = chunked.unwrap_or(if full_hit { 0 } else { prompt_len as u64 });
    if limit > 0 && staged > limit {
        return Err(anyhow::Error::new(ContextStage {
            prompt: prompt_len as u64,
            staged,
            limit,
        }));
    }
    let pages = validated_page_window(
        model.cache.page_tokens as u32,
        prompt_len,
        budget,
        placement.page_base,
        placement.backed_pages,
        placement.pages,
    )?;
    let trace_ladder = crate::serve::trace_ladder_enabled();
    if trace_ladder {
        serve_out!(
            "[    OK    ] Pages.   prompt {prompt_len} + budget {} at {} tokens/page -> \
             {} page(s) {}..{}",
            budget.max(1),
            model.cache.page_tokens,
            pages.len(),
            pages.first().copied().unwrap_or(-1),
            pages.last().copied().unwrap_or(-1),
        );
    }
    let mut staged: i64 = 0;
    let mut grammar_launches: Vec<(&str, bool, bool, bool)> = Vec::new();
    for launch in 0..launch_count {
        let name = name_at(&source, launch);
        let (contract_idx, contract) = match (&source, cache.as_deref()) {
            (LadderSource::CachedShort { indices, .. }, Some(_)) => {
                let idx = indices[launch];
                (Some(idx), &contracts[idx])
            }
            (_, Some(c)) => {
                let idx = c.graph_index(name).with_context(|| {
                    format!(
                        "the package declares no graph named {name}; it has {}",
                        contracts
                            .iter()
                            .map(|c| c.name.as_str())
                            .collect::<Vec<_>>()
                            .join(", ")
                    )
                })?;
                (Some(idx), &contracts[idx])
            }
            (LadderSource::Uncached { graphs, .. }, None) => {
                let contract = graphs.resolve(launch, name).with_context(|| {
                    format!(
                        "the package declares no graph named {name}; it has {}",
                        contracts
                            .iter()
                            .map(|c| c.name.as_str())
                            .collect::<Vec<_>>()
                            .join(", ")
                    )
                })?;
                (None, contract)
            }
            (_, None) => unreachable!("cached source requires cache"),
        };
        let decode_token = [0u32];
        let (tokens, positions_start, consumed, sample): (&[u32], usize, i64, bool) = match contract
            .kind
        {
            kind::INIT => (&[], 0, 0, false),
            kind::PREFILL | kind::TERMINAL_PREFILL | kind::SCORED_PREFILL => {
                let (start, end) = match window_at(&source, launch) {
                    Some((a, b)) => (a.min(ids.len()), b.min(ids.len())),
                    None => {
                        let start = if kind::is_prefill(contract.kind) {
                            let cached = resume.map_or(0, |r| r.prefix_len);
                            (cached + prefill_token_ids_staged.min(ids.len())).min(ids.len())
                        } else {
                            0
                        };
                        let cap = capacity_of(name).unwrap_or(ids.len());
                        (start, (start + cap).min(ids.len()))
                    }
                };
                terminal::check_coexec_terminal_window(
                    name,
                    start,
                    end.saturating_sub(start),
                    ids.len(),
                    end == ids.len(),
                )?;
                staged = end as i64;
                (&ids[start..end], start, start as i64, end == ids.len())
            }
            kind::SNAPSHOT => {
                let consumed = window_at(&source, launch)
                    .map_or(staged.max(0), |(boundary, _)| boundary as i64);
                (ids, 0, consumed, false)
            }
            kind::DECODE => {
                let at = prompt_len + decode;
                (&decode_token[..], at, at as i64, true)
            }
            kind::SPECULATIVE => {
                let at = prompt_len + decode;
                (&decode_token[..], at, at as i64, true)
            }
            kind::RESTORE => (
                &[],
                0,
                resume.map_or(prompt_len as i64, |r| r.prefix_len as i64),
                false,
            ),
            kind::RESUME => {
                let restored = resume.map_or(0, |r| r.prefix_len);
                anyhow::ensure!(
                    restored == prompt_len,
                    "graph {name} resumes a whole prompt, but {restored} of {prompt_len} \
                     tokens were restored"
                );
                (&[], prompt_len, prompt_len as i64, true)
            }
            kind::VISION | kind::AUDIO => (&[], 0, 0, false),
            other => {
                anyhow::bail!("graph {name} has operation {other}, which the ladder does not place")
            }
        };
        if trace_ladder {
            serve_out!(
                "[    OK    ] Ladder.  {:<18} kind {:<2} tokens {}..{} ({}), consumed {consumed}",
                contract.name,
                contract.kind,
                positions_start,
                positions_start + tokens.len(),
                tokens.len()
            );
        }
        let launcher: Option<&ember_core::VisionInputs> = (contract.kind == kind::VISION)
            .then(|| images.get(vision_seen))
            .flatten();
        let elide_this_prompt = elide_neutral_prompt_histogram
            && matches!(contract.kind, kind::INIT | kind::RESTORE)
            && !sampling.has_active_penalties();
        let ctx = StageCtx {
            lanes: &[],
            compact_request_rows: false,
            padded_submission_rows: false,
            slot: placement.slot,
            generation: resume.map_or(1, |r| r.generation),
            seq: first_sequence + launch as i64,
            tokens,
            prompt: if elide_this_prompt { &[] } else { ids },
            positions_start,
            consumed,
            snapshot_consumed: consumed,
            pending: -1,
            pages: &pages,
            state_slot: placement.state_slot,
            execution_rows: placement.execution_rows.max(1),
            snapshot_slot: resume.map_or(2, |r| r.snapshot_slot),
            prefix_slot: resume.map_or(1, |r| r.prefix_slot),
            concurrency: plan.concurrency.max(1),
            cache: Some(&model.cache),
            image: launcher,
            images,
            feature_slot: if images.is_empty() {
                -1
            } else {
                placement.feature_slot
            },
            feature_offset,
            image_token,
            audio,
            audio_feature_slot: placement.audio_feature_slot,
            audio_feature_offset: 0,
            audio_token,
            sampling,
            max_new_tokens: budget,
            eos_ids: &frontend.eos_token_ids,
            eos_count,
            sample,
            grammar,
        };
        let can_try_defer = defer_direct_prefills
            && launch > 0
            && !media
            && grammar.is_none()
            && matches!(contract.kind, kind::PREFILL | kind::TERMINAL_PREFILL);
        if can_try_defer {
            if let Some(c) = cache.as_deref_mut() {
                let entry = c.get_or_compile_by_idx(
                    pkg,
                    plan,
                    contract_idx.expect("cached path sets contract_idx"),
                );
                let pages_ok =
                    !placement.pages.is_empty() || !entry.compiled.direct_prefill_has_page_table();
                let emit_sentinel =
                    sample && !entry.consumes_pending && pending_token_capacity.is_some();
                if pages_ok {
                    if let Some(total_bytes) = entry
                        .compiled
                        .direct_single_prefill_bytes_infallibly(&ctx, emit_sentinel)
                        .filter(|&b| b > 0)
                    {
                        let pending_input = entry.consumes_pending;
                        let frame_idx = c.completion_frame(ctx.seq);
                        reports.push(Report {
                            graph: name.to_string(),
                            bytes: total_bytes,
                            skipped: Vec::new(),
                            sample,
                            pending_input,
                            prompt_start: positions_start,
                            prompt_end: positions_start + tokens.len(),
                            frame: frame_idx,
                            sequence: ctx.seq,
                            boundary: None,
                        });
                        prefill_token_ids_staged += tokens.len();
                        deferred_launches[launch] = true;
                        continue;
                    }
                }
            }
        }
        if let Some(local_out) = local_launches.as_deref_mut() {
            if grammar.is_none()
                && matches!(
                    contract.kind,
                    kind::INIT | kind::RESTORE | kind::SNAPSHOT | kind::RESUME
                )
            {
                if let Some(c) = cache.as_deref_mut() {
                    let entry = c.get_or_compile_by_idx(
                        pkg,
                        plan,
                        contract_idx.expect("cached path sets contract_idx"),
                    );
                    let mut local = entry.compiled.plan_local_state(contract, plan, &ctx);
                    if let Some(reason) = local.capacity_refused() {
                        anyhow::bail!("{name}: {reason}");
                    }
                    if !local.skipped.is_empty()
                        && contract
                            .inputs
                            .iter()
                            .any(ember_core::ContractInput::is_audio_tensor)
                    {
                        anyhow::bail!(
                            "{name}: audio input(s) [{}] cannot be staged; refusing to run with stale or missing request state",
                            local.skipped.join(", ")
                        );
                    }
                    let total_bytes = local.total_bytes();
                    let pending_input = entry.consumes_pending;
                    let frame_idx = c.completion_frame(ctx.seq);
                    for write in &local.writes {
                        if write.buffer.as_ref() == "token_ids" {
                            prefill_token_ids_staged += write.len() / 8;
                        }
                    }
                    if let Some(pending_cap) = pending_token_capacity {
                        if sample && !pending_input {
                            if let Some(sentinel) =
                                super::deferred_local::sampler_sentinel_local_write(
                                    pending_cap,
                                    placement.slot,
                                )
                            {
                                local.writes.push(sentinel);
                            }
                        }
                    }
                    reports.push(Report {
                        graph: name.to_string(),
                        bytes: total_bytes,
                        skipped: local.skipped,
                        sample,
                        pending_input,
                        prompt_start: 0,
                        prompt_end: 0,
                        frame: frame_idx,
                        sequence: ctx.seq,
                        boundary: (contract.kind == kind::SNAPSHOT)
                            .then_some(consumed.max(0) as usize),
                    });
                    local_out.push(launch, local.writes);
                    if let Some(slot) = deferred_launches.get_mut(launch) {
                        *slot = true;
                    }
                    continue;
                }
            }
        }
        let (planned, pending_input, frame_idx) = match cache.as_deref_mut() {
            Some(c) => {
                let entry = c.get_or_compile_by_idx(
                    pkg,
                    plan,
                    contract_idx.expect("cached path sets contract_idx"),
                );
                let planned = if elide_this_prompt {
                    plan_local_state_as_planned(&entry.compiled, contract, plan, &ctx, launch)
                } else {
                    entry.compiled.plan_graph_skip_resident_masks(
                        contract,
                        plan,
                        &ctx,
                        launch,
                        ember_core::stage_contract::SlotMask::EMPTY,
                    )
                };
                let pending_input = entry.consumes_pending;
                let frame_idx = c.completion_frame(ctx.seq);
                (planned, pending_input, frame_idx)
            }
            None => {
                let planned = ember_core::plan_graph(contract, plan, &ctx, launch);
                let frames = completion_frames.expect("uncached path computes frames");
                let frame_idx = ctx.seq.rem_euclid(frames) as usize;
                (planned, consumes_pending_page(contract), frame_idx)
            }
        };
        if let Some(reason) = planned.capacity_refused() {
            anyhow::bail!("{name}: {reason}");
        }
        if !planned.skipped.is_empty()
            && (contract.kind == kind::AUDIO
                || contract
                    .inputs
                    .iter()
                    .any(ember_core::ContractInput::is_audio_tensor))
        {
            anyhow::bail!(
                "{name}: audio input(s) [{}] cannot be staged; refusing to run with stale or missing request state",
                planned.skipped.join(", ")
            );
        }
        if grammar.is_some_and(|(_, on)| on) && planned.grammar_skipped {
            anyhow::bail!(
                "{name}: grammar input(s) [{}] cannot be staged, so the grammar launch \
                 is refused rather than sampled with a missing or stale constraint",
                planned.skipped.join(", ")
            );
        }
        if grammar.is_some_and(|(_, on)| on) {
            grammar_launches.push((
                contract.name.as_str(),
                ctx.sample,
                planned.grammar_mask,
                planned.grammar_flag,
            ));
        }
        let (prompt_start, prompt_end) = match contract.kind {
            kind::PREFILL | kind::TERMINAL_PREFILL | kind::SCORED_PREFILL => {
                (positions_start, positions_start + tokens.len())
            }
            _ => (0, 0),
        };
        reports.push(Report {
            graph: name.to_string(),
            bytes: planned.total_bytes(),
            skipped: planned.skipped,
            sample,
            pending_input,
            prompt_start,
            prompt_end,
            frame: frame_idx,
            sequence: ctx.seq,
            boundary: (contract.kind == kind::SNAPSHOT).then_some(consumed.max(0) as usize),
        });
        for write in &planned.writes {
            if write.buffer == "token_ids" {
                prefill_token_ids_staged += write.len / 8;
            }
        }
        writes.extend(planned.writes);
        if contract.kind == kind::VISION {
            if let Some(img) = launcher {
                feature_offset += img.image_tokens as i64;
            }
            vision_seen += 1;
        }
        if contract.kind == kind::DECODE {
            decode += 1;
        }
    }
    if grammar.is_some_and(|(_, on)| on) {
        check_grammar_writes(&grammar_launches)?;
    }
    if let Some(pending_cap) = pending_token_capacity {
        for (launch, report) in reports.iter().enumerate() {
            if !report.sample
                || report.pending_input
                || deferred_launches.get(launch).copied().unwrap_or(false)
            {
                continue;
            }
            if let Some(write) =
                sampler_sentinel_write_for_capacity(pending_cap, launch, placement.slot)
            {
                writes.push(write);
            }
        }
    }
    Ok((
        Frame {
            writes,
            host: Vec::new(),
            launch_streams: vec![None; reports.len() + 1],
            launches: reports.len(),
            unresolved: Vec::new(),
        },
        reports,
    ))
}

/// Insert every image's tower launch after admission and before the prefill that
/// scatters their published features, in request order. The audio tower, when
/// present, goes first; the image runs then keep the request's order.
pub(super) fn ladder_with_vision<'a>(
    pkg: &PackageContracts,
    prompt_len: usize,
    budget: u32,
    images: impl IntoIterator<Item = &'a ember_core::VisionInputs>,
    audio: Option<&ember_core::audio::AudioInputs>,
) -> Result<Vec<String>> {
    let mut images = images.into_iter().peekable();
    let mut ladder = if images.peek().is_some() || audio.is_some() {
        prefill_pipe::media_ladder(pkg, prompt_len, budget)?
    } else {
        default_ladder(pkg, prompt_len, budget)?
    };
    let at = ladder
        .iter()
        .position(|name| {
            pkg.model
                .graphs
                .iter()
                .any(|g| g.name == *name && kind::is_prefill(g.kind))
        })
        .unwrap_or(0);
    let mut insert_at = at;
    if let Some(audio) = audio {
        ladder.insert(insert_at, audio_graph(pkg, audio.num_tokens)?);
        insert_at += 1;
    }
    for img in images {
        let name = match vision_graph(pkg, img.patch_capacity()) {
            Some(name) => name,
            None => {
                return Err(match vision_largest_graph(pkg) {
                    Some(largest) => anyhow::anyhow!(
                        "an image is {} patches, past the package's largest vision bucket ({largest})",
                        img.patch_capacity()
                    ),
                    None => anyhow::anyhow!("the package declares no vision graph"),
                });
            }
        };
        ladder.insert(insert_at, name);
        insert_at += 1;
    }
    Ok(ladder)
}

/// Insert tower launches for every image in the request, in request order.
pub fn default_ladder_with_images(
    pkg: &PackageContracts,
    prompt_len: usize,
    budget: u32,
    images: &[ember_core::VisionInputs],
    audio: Option<&ember_core::audio::AudioInputs>,
) -> Result<Vec<String>> {
    ladder_with_vision(pkg, prompt_len, budget, images.iter(), audio)
}

/// Insert one optional tower launch. Existing image-only callers keep their old
/// API; the serve path uses [`default_ladder_with_images`] so a multi-image
/// request gets one launch per image.
pub fn default_ladder_with_media(
    pkg: &PackageContracts,
    prompt_len: usize,
    budget: u32,
    image: Option<&ember_core::VisionInputs>,
    audio: Option<&ember_core::audio::AudioInputs>,
) -> Result<Vec<String>> {
    ladder_with_vision(pkg, prompt_len, budget, image, audio)
}

/// The ladder a package's own contracts imply: an init, the smallest prefill
/// bucket that fits the prompt, a snapshot, one decode per token of budget, and a
/// closing snapshot.
///
/// This is the part that used to be a capture: the reference package's ladder is
/// `init1 -> prefill128 -> snapshot1 -> decode1 x N -> snapshot1`, and a foreign
/// package names its graphs the same way (`init1`, `prefill128`, `decode1`), so
/// the same policy applies. Graphs with `-no-mtp` twins are preferred in their
/// plain form: the speculative path needs the runtime's own draft handling.
pub fn default_ladder(
    pkg: &PackageContracts,
    prompt_len: usize,
    budget: u32,
) -> Result<Vec<String>> {
    let model = &pkg.model;
    let contracts = &model.graphs;
    let has = |n: &str| contracts.iter().any(|c| c.name == n);
    let mut ladder = Vec::new();
    if has("init1") {
        ladder.push("init1".to_string());
    } else if let Some(c) = contracts.iter().find(|c| c.kind == kind::INIT) {
        ladder.push(c.name.clone());
    }
    // The smallest prefill bucket that holds the prompt, falling back to the
    // largest one when the prompt exceeds every bucket (the prefill then splits
    // across launches, each taking its own bucket's worth). The bucket rule is
    // shared with the boot's joiner seed so the two cannot name different
    // identities for the same package.
    let buckets = prefill_buckets(contracts);
    if buckets.is_empty() {
        anyhow::bail!("the package declares no prefill graph");
    }
    // Small remainders take the narrowest bucket that holds them; anything larger is
    // cut into chunks of at most PREFILL_CHUNK. The policy module owns this rule so
    // `--prefill-policy ladder` and the pre-change path share one selector.
    for chunk in crate::prefill_policy::chunk_ladder(prompt_len, prefill_chunk(), &buckets) {
        ladder.push(chunk.name);
    }
    // One snapshot graph, used to close the request too: the higher-numbered ones
    // are wider-batch twins of the same operation.
    let snapshot = smallest_twin(contracts, kind::SNAPSHOT);
    if let Some(name) = snapshot.clone() {
        ladder.push(name);
    }
    let mut decodes = 0usize;
    if let Some(name) = smallest_decode(model) {
        // The prefill's own launch already samples the first token, so a budget of
        // N needs N-1 decode launches to produce exactly N.
        for _ in 1..budget.max(1) {
            ladder.push(name.clone());
            decodes += 1;
        }
    }
    // A closing snapshot only exists when decode launches followed the
    // prefill's own snapshot; without them the prefill snapshot already closed
    // the request (a budget of one is init1 -> prefill -> snapshot1).
    if decodes > 0 {
        if let Some(name) = snapshot {
            ladder.push(name);
        }
    }
    Ok(ladder)
}
