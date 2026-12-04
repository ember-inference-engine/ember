//! Ladder construction: graph order, staging windows and the default
//! ladders. Moved out of `contract_stage.rs` unchanged.
use super::*;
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
    placement: Placement,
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
pub(super) fn prefill_graph_capacity(contract: &ember_core::GraphContract, plan: &LoadPlan) -> Option<usize> {
    if !kind::is_prefill(contract.kind) {
        return None;
    }
    ember_core::stage_contract::packed_token_capacity(contract, plan)
        .and_then(|tokens| usize::try_from(tokens).ok())
        .or_else(|| capacity_of(&contract.name))
}

/// Replace a prefill launch whose named graph cannot stage its window with the
/// smallest declared bucket that can, or split the window when no bucket is
/// that wide.
///
///
/// Only a window the named graph cannot hold is changed, so a package whose
/// buffers match its names keeps its exact ladder.
pub(super) fn fit_prefill_windows(
    pkg: &PackageContracts,
    plan: &LoadPlan,
    names: &[&str],
    windows: &[Option<(usize, usize)>],
    prompt_len: usize,
    start_offset: usize,
    media: bool,
) -> Result<(Vec<String>, Vec<Option<(usize, usize)>>)> {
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
    if crate::prefill_policy::avoid_prefill256_final() {
        let buckets = cached_buckets.get_or_insert_with(build_buckets);
        avoid_prefill256_final(
            &pkg.model.graphs,
            plan,
            buckets,
            prompt_len,
            &mut out_names,
            &mut out_windows,
        );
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
    Ok((out_names, out_windows))
}

/// The `--prefill-avoid-prefill256` cut: keep a final (sampling) `prefill256`
/// window off the graph that failed under the legacy lowerer.
///
/// `default_ladder` and `default_ladder_split` already avoid it in
/// `prefill_policy::chunk_ladder`; this second guard covers a ladder built by
/// name (the MTP publisher and custom ladders) whose last prefill window is
/// 129..256 tokens. The window is re-cut by the shared selector, which puts a
/// 128-token launch first and leaves a <=128-token final remainder. The
/// diagnostic switch skips the guard, restoring the pre-change selection.
pub(super) fn avoid_prefill256_final(
    graphs: &[ember_core::GraphContract],
    plan: &LoadPlan,
    buckets: &[(usize, String)],
    prompt_len: usize,
    names: &mut Vec<String>,
    windows: &mut Vec<Option<(usize, usize)>>,
) {
    if !crate::prefill_policy::avoid_prefill256_final() {
        return;
    }
    let Some(index) = names.iter().rposition(|name| {
        graphs
            .iter()
            .any(|graph| graph.name == *name && kind::is_prefill(graph.kind))
    }) else {
        return;
    };
    let Some(Some((start, end))) = windows.get(index).copied() else {
        return;
    };
    let len = end.saturating_sub(start);
    if end != prompt_len || len <= 128 {
        return;
    }
    let name = &names[index];
    let capacity = graphs
        .iter()
        .find(|graph| graph.name == *name)
        .and_then(|graph| prefill_graph_capacity(graph, plan))
        .unwrap_or(0);
    if !crate::prefill_policy::is_prefill256(capacity, name) {
        return;
    }
    let chunks = crate::prefill_policy::chunk_ladder(len, prefill_chunk(), buckets);
    if chunks.is_empty() || chunks.last().map(|chunk| chunk.end) != Some(len) {
        return;
    }
    // A one-launch replacement with the same graph and window is the legacy
    // selection: leave it in place rather than rebuilding identical vectors.
    if chunks.len() == 1 && chunks[0].name == *name && chunks[0].end == len {
        return;
    }
    let replacement_names: Vec<String> = chunks.iter().map(|chunk| chunk.name.clone()).collect();
    let replacement_windows: Vec<Option<(usize, usize)>> = chunks
        .iter()
        .map(|chunk| Some((start + chunk.start, start + chunk.end)))
        .collect();
    names.splice(index..=index, replacement_names);
    windows.splice(index..=index, replacement_windows);
}

/// The grammar buffers must be declared at the indexing the stager writes them
/// at: `admission_grammar_mask`/`admission_grammar_enabled` are `ActiveRow`
/// (one row per active lane), `sampling_grammar_mask` is `RequestRow` (one row
/// per request slot). Measured on every packaged-latest package's contract.
///
/// A package that binds either buffer at another indexing would receive the
/// mask at another lane's or slot's row - a stale constraint that no shape check
/// sees. Refuse it before a frame is built rather than stage into the wrong row.
pub(super) fn check_grammar_indexing(model: &ModelContract) -> Result<()> {
    use ember_core::contract::indexing_name;
    use ember_core::stage_contract::{grammar_input, indexing, GrammarInput};
    for graph in &model.graphs {
        // A graph outside every served family is present/not used and never
        // staged, so its input indexing cannot corrupt a frame.
        if !ember_core::is_served_graph_name(&graph.name) {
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

pub(super) fn sampler_sentinel_write(
    plan: &LoadPlan,
    launch: usize,
    slot: i64,
) -> Option<FrameWrite> {
    let buffer = plan
        .buffers
        .iter()
        .find(|b| b.name == "request_pending_token")?;
    sampler_sentinel_write_for_capacity(buffer.capacity, launch, slot)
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
    placement: Placement,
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
    placement: Placement,
) -> Result<(Frame, Vec<Report>)> {
    ladder_with_audio_and_grammar(
        pkg, plan, names, ids, resume, budget, sampling, images, audio, windows, placement, None, 1,
    )
}

/// Stage a text ladder whose first launch carries `first_sequence`, not 1.
///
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
    placement: Placement,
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
    placement: Placement,
    grammar: Option<(&[u32], bool)>,
    first_sequence: i64,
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
    // A prefill graph's name is a package convention, not its staged shape.
    // Re-fit a window the named graph cannot hold before any token is copied:
    // an overflowing write corrupts the allocation next to the buffer and the
    // sampler then answers "published no token" with no named cause.
    let (fitted_names, fitted_windows) = fit_prefill_windows(
        pkg,
        plan,
        names,
        windows,
        ids.len(),
        resume.map_or(0, |resume| resume.prefix_len),
        !images.is_empty() || audio.is_some(),
    )?;
    let names: &[String] = &fitted_names;
    let windows = &fitted_windows;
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
    let mut writes: Vec<FrameWrite> = Vec::with_capacity(names.len() * 8);
    let mut reports = Vec::with_capacity(names.len());
    let mut decode = 0usize;
    // Vision launches come in the same order as the images they stage.
    let mut vision_seen = 0usize;
    let mut feature_offset: i64 = 0;
    let mut prefill_token_ids_staged: usize = 0;
    let mut contracts_by_name: std::collections::HashMap<&str, &ember_core::GraphContract> =
        std::collections::HashMap::with_capacity(contracts.len());
    for contract in contracts {
        contracts_by_name
            .entry(contract.name.as_str())
            .or_insert(contract);
    }
    let image_token = frontend
        .image
        .and_then(|i| i.image_token_id)
        .or(model.frontend.image_token.map(|t| t as u32))
        .unwrap_or(ember_core::stage::IMAGE_TOKEN);
    let audio_token = model.audio.as_ref().map_or(0, |a| a.audio_token);
    let eos_count = placement.eos_count.unwrap_or(frontend.eos_token_ids.len());
    // The prompt length is where the first decode step starts; a prefix cache would
    // start it at the cached endpoint instead.
    let prompt_len = ids.len();
    // A prompt longer than the context the package declares cannot be staged: the
    // token buffer is that size, so writing past it corrupts the neighbouring rows
    // instead of failing. Say so rather than let the graph read a truncated prompt.
    let declared = pkg.max_sequence_tokens;
    let capacity = plan
        .buffers
        .iter()
        .find(|b| b.name == "token_ids")
        .map_or(0, |b| b.capacity / 8);
    let limit = match (declared, capacity) {
        (0, 0) => 0,
        (0, c) => c,
        (d, 0) => d,
        (d, c) => d.min(c),
    };
    // A publisher whose context exceeds its prefill chunk splits the prompt, and each
    // prefill stages only its own window into `token_ids` - so the buffer has to hold
    // the largest chunk, not the prompt. Measuring the prompt against it refused every
    // long request a chunked ladder was built for (a 4,528-token prompt on a package
    // whose token_ids holds 4,096).
    // A chunk is a graph name (`prefill2048` stages 2,048 tokens) or an explicit
    // window; a ladder that repeats the same prefill graph chunks on its own.
    let chunked = names
        .iter()
        .enumerate()
        .filter_map(|(index, name)| {
            windows
                .get(index)
                .copied()
                .flatten()
                .map(|(a, b)| b.saturating_sub(a) as u64)
                .or_else(|| {
                    crate::prefill_policy::prefill_rung_tail(name)
                        .and_then(|d| d.parse::<u64>().ok())
                })
        })
        .max();
    // A full hit (`kind::RESUME`) stages no prompt token at all: the restore
    // supplied every one, so the prompt is not measured against the buffer.
    let full_hit = resume.is_some_and(|r| r.prefix_len == prompt_len);
    let staged = chunked.unwrap_or(if full_hit { 0 } else { prompt_len as u64 });
    if limit > 0 && staged > limit {
        return Err(anyhow::Error::new(ContextStage {
            prompt: prompt_len as u64,
            staged,
            limit,
        }));
    }
    // The request's pages: page i of the request is physical page i, and the page
    // size is the package's own declaration (`cache.page_tokens`), not a constant.
    // 16 here, 32 for the reference package - a wrong value misplaces every
    // page-table index.
    // The table must cover the *whole request* when it is static, not just the
    // prompt: a decode step writes its KV at page `position / page_tokens`, so a
    // table sized for the prompt runs out after `prompt_len` tokens and every later
    // step writes through an index the table does not have. Measured on qwen3.5-4b
    // (page_tokens 16): a 27-token prompt with a 140-token answer repeated a
    // sentence from about token 60 onward, while the official runtime - which sizes
    // for the request - answered coherently.
    //
    // A paged boot supplies the ids a `PagePool` leased; the legacy boot derives the
    // contiguous `page_base..page_base + n` window. A pool lease is grown lazily, so
    // it must hold the prompt's pages and may hold more; both paths check the mapped
    // planes, so a lease shorter than the prompt is a refusal rather than an aliased
    // tail.
    let pages = validated_page_window(
        model.cache.page_tokens as u32,
        prompt_len,
        budget,
        placement.page_base,
        placement.backed_pages,
        &placement.pages,
    )?;
    let trace_ladder = std::env::var("EMBER_TRACE_LADDER").is_ok();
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
    // Where the ladder has consumed to. A snapshot writes the state at *this* point,
    // not at the prompt's end: with a cache split the first snapshot is at the split,
    // and reporting the prompt's end there (155 for a 128-token split) makes the
    // package refuse the command outright with 64 + INVALID_COMMAND.
    let mut staged: i64 = 0;
    // Which grammar half each launch actually staged, for the presence check
    // after the loop: a package that binds the flag but no mask (or binds
    // neither in a grammar request) would otherwise sample against stale bytes.
    let mut grammar_launches: Vec<(&str, bool, bool, bool)> = Vec::new();
    for (launch, name) in names.iter().enumerate() {
        let contract = contracts_by_name
            .get(name.as_str())
            .copied()
            .with_context(|| {
                format!(
                    "the package declares no graph named {name}; it has {}",
                    contracts
                        .iter()
                        .map(|c| c.name.as_str())
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            })?;
        // One token for a decode step: the value is patched in at replay.
        let decode_token = [0u32];
        let (tokens, positions_start, consumed, sample): (&[u32], usize, i64, bool) = match contract
            .kind
        {
            kind::INIT => (&[], 0, 0, false),
            kind::PREFILL | kind::TERMINAL_PREFILL | kind::SCORED_PREFILL => {
                // A window given by the ladder wins over the bucket: a publisher
                // splits its prompt where its snapshot is worth taking, and that
                // point is not a bucket boundary (44 of 53 tokens here).
                let (start, end) = match windows.get(launch).copied().flatten() {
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
                staged = end as i64;
                (&ids[start..end], start, start as i64, end == ids.len())
            }
            kind::SNAPSHOT => {
                // A session ladder may place a snapshot after a decode step to
                // capture the state at a page boundary. Its absolute boundary
                // is carried in the launch window; the ordinary split snapshot
                // has no window and writes the endpoint the preceding prefill
                // reached.
                let consumed = windows
                    .get(launch)
                    .copied()
                    .flatten()
                    .map_or(staged.max(0), |(boundary, _)| boundary as i64);
                (ids, 0, consumed, false)
            }
            kind::DECODE => {
                let at = prompt_len + decode;
                (&decode_token[..], at, at as i64, true)
            }
            // A speculative launch carries the same single pending token as a decode
            // when the request has no drafts to verify, and samples from what it
            // verifies. `speculative1x1` is the publisher's own first step.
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
            // A full hit's first token: the restore supplied the whole prompt,
            // so the resume launch stages no tokens and samples at the prompt's
            // end. Any other prefix would sample from a state that has not
            // consumed the prompt.
            kind::RESUME => {
                let restored = resume.map_or(0, |r| r.prefix_len);
                anyhow::ensure!(
                    restored == prompt_len,
                    "graph {name} resumes a whole prompt, but {restored} of {prompt_len} \
                     tokens were restored"
                );
                (&[], prompt_len, prompt_len as i64, true)
            }
            // The vision graph reads the image's tensors and a scalar slot; it
            // carries no tokens of its own, and it runs before the prefill that
            // references the features it produced.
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
        let ctx = StageCtx {
            lanes: &[],
            compact_request_rows: false,
            padded_submission_rows: false,
            slot: placement.slot,
            generation: resume.map_or(1, |r| r.generation),
            seq: first_sequence + launch as i64,
            tokens,
            prompt: ids,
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
            // A prefill that follows a vision launch reads that launch's features, so
            // the slot it names is the one the tower published to. Staging -1 (the
            // "no image" sentinel) made both the injector and the text stream skip the
            // image rows: the injection kernel refused the whole prompt with
            // 256 + 2 = 258, and (on a package without that check) the answer came
            // back "black" for a red disc and for the background alike, with the tower
            // having run and reported success. -1 is only correct for a request with
            // no image at all, and the injector only asks that the slot exists
            // (`0 <= slot < feature slots`).
            //
            // Every image in a request publishes into the request's own feature
            // slot, at the offset the previous images filled. A package's
            // `feature_slots` counts concurrent *requests*, not images: staging
            // image 1 into slot 1 while the prefill reads slot 0 made the second
            // image's features unreadable. Measured on two images, the prefill
            // answered with the first image's colours twice. -1 is only correct
            // for a request with no image at all.
            feature_slot: if images.is_empty() {
                -1
            } else {
                placement.feature_slot
            },
            // Features accumulate across images: image k's tokens point into the
            // slot at the offset the previous images filled.
            feature_offset,
            image_token,
            audio,
            audio_feature_slot: placement.audio_feature_slot,
            audio_feature_offset: 0,
            audio_token,
            sampling,
            max_new_tokens: budget,
            // The package's own stop ids: staging none lets a request that reaches
            // its natural end run on to the token budget.
            eos_ids: &frontend.eos_token_ids,
            eos_count,
            sample,
            grammar,
        };
        let planned = ember_core::plan_graph(contract, plan, &ctx, launch);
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
        // Fail closed: a grammar launch whose mask or flag could not be staged
        // must not run. `plan_graph` classified the grammar inputs by their
        // declared source and skipped the pair together; sampling then would
        // fall back to the previous launch's mask (or none). Refuse the ladder
        // instead of launching a mis-constrained step.
        if grammar.is_some_and(|(_, on)| on) && planned.grammar_skipped {
            anyhow::bail!(
                "{name}: grammar input(s) [{}] cannot be staged, so the grammar launch \
                 is refused rather than sampled with a missing or stale constraint",
                planned.skipped.join(", ")
            );
        }
        if grammar.is_some_and(|(_, on)| on) {
            grammar_launches.push((
                name.as_str(),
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
            #[cfg(test)]
            skipped: planned.skipped,
            sample,
            pending_input: consumes_pending_page(contract),
            prompt_start,
            prompt_end,
            frame: ember_core::stage_contract::completion_frame(plan, ctx.seq),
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
    // A sampling launch owns `request_pending_token` for this request slot. Put
    // the fail-closed sentinel there before the launch so a sampler that
    // publishes nothing leaves -1 instead of a stale id (or 0).
    for (launch, report) in reports.iter().enumerate() {
        if !report.sample || report.pending_input {
            continue;
        }
        if let Some(write) = sampler_sentinel_write(plan, launch, placement.slot) {
            writes.push(write);
        }
    }
    Ok((
        Frame {
            writes,
            // The boot's host staging is request-independent and a package from
            // another packager has none in a capture anyway.
            host: Vec::new(),
            launch_streams: vec![None; names.len() + 1],
            launches: names.len(),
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
