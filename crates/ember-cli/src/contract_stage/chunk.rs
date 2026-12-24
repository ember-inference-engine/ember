//! Prefill chunk width, buckets and twin-graph selection. Moved out of
//! `contract_stage.rs` unchanged.
use super::*;

/// Named staging width. CP4 terminals stage the global window, not the
/// per-rank shard; eligibility for the ordinary ladder is checked separately.
pub(super) fn capacity_of(name: &str) -> Option<usize> {
    crate::prefill_policy::prefill_rung_tail(name)
        .and_then(|n| n.split('-').next())
        .and_then(|n| n.parse::<usize>().ok())
        .or_else(|| crate::prefill_policy::cp4_terminal_prefill_capacity(name))
}

/// Whether `graph` is a complete prefill rung: one that leaves every
/// continuation state complete, so it may end a prompt and sample.
///
/// An export that declares `TERMINAL_PREFILL` graphs makes each ordinary
/// `PREFILL` graph with a terminal twin (`terminal_` + its name) encoder-only:
/// it consumes prompt rows without the trailing decoder layers, the LM head,
/// the resume hidden vector or the draft context, and its completion record
/// samples nothing. A piped rung in such an export is encoder-only as well.
/// The ladder builders select only complete rungs; the upstream deferral
/// (`terminal::defer_to_terminal`) then replaces all but the last chunk of a
/// wide prompt with encoder-only graphs, which are therefore launched but
/// never sample. An ordinary rung without a twin (`prefill128` upstream) still
/// completes its state and stays a rung. A package with no terminal graph is
/// unchanged.
#[derive(Default, Clone, Copy)]
pub(super) struct FxBuildHasher;

pub(super) struct FxHasher(u64);

impl std::hash::BuildHasher for FxBuildHasher {
    type Hasher = FxHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        FxHasher(0)
    }
}

impl std::hash::Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, mut bytes: &[u8]) {
        const K: u64 = 0x517c_c1b7_2722_0a95;
        let mut h = self.0;
        while bytes.len() >= 8 {
            let word = u64::from_ne_bytes(bytes[..8].try_into().expect("eight bytes"));
            h = (h.rotate_left(5) ^ word).wrapping_mul(K);
            bytes = &bytes[8..];
        }
        if bytes.len() >= 4 {
            let word = u64::from(u32::from_ne_bytes(
                bytes[..4].try_into().expect("four bytes"),
            ));
            h = (h.rotate_left(5) ^ word).wrapping_mul(K);
            bytes = &bytes[4..];
        }
        if bytes.len() >= 2 {
            let word = u64::from(u16::from_ne_bytes(
                bytes[..2].try_into().expect("two bytes"),
            ));
            h = (h.rotate_left(5) ^ word).wrapping_mul(K);
            bytes = &bytes[2..];
        }
        if let Some(&b) = bytes.first() {
            h = (h.rotate_left(5) ^ u64::from(b)).wrapping_mul(K);
        }
        self.0 = h;
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.0 = (self.0.rotate_left(5) ^ u64::from(i)).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

/// Only ordinary wide terminals change how serial and piped rungs complete.
fn is_wide_ladder_terminal(graph: &ember_core::GraphContract) -> bool {
    graph.kind == kind::TERMINAL_PREFILL
        && ember_core::is_served_graph_name(&graph.name)
        && !ember_core::is_narrow_graph_name(&graph.name)
        && !crate::prefill_policy::is_packed_prefill(&graph.name)
        && !crate::prefill_policy::is_coexec_prefill(&graph.name)
        && !crate::prefill_policy::is_cp_prefill(&graph.name)
}

/// Pre-indexed `TERMINAL_PREFILL` set for `O(1)` [`is_ladder_prefill`] checks
/// across a package's graph list.
pub(super) struct TerminalIndex<'a> {
    pub(super) has_terminals: bool,
    terminal_bases: std::collections::HashSet<&'a str, FxBuildHasher>,
}

impl<'a> TerminalIndex<'a> {
    pub(super) fn new(graphs: &'a [ember_core::GraphContract]) -> Self {
        let mut has_terminals = false;
        let mut terminal_bases = std::collections::HashSet::with_hasher(FxBuildHasher);
        for g in graphs.iter().filter(|g| is_wide_ladder_terminal(g)) {
            has_terminals = true;
            if let Some(base) = g.name.strip_prefix("terminal_") {
                terminal_bases.insert(base);
            }
        }
        Self {
            has_terminals,
            terminal_bases,
        }
    }

    pub(super) fn is_ladder_prefill(&self, graph: &ember_core::GraphContract) -> bool {
        if !ember_core::is_served_graph_name(&graph.name)
            || ember_core::is_narrow_graph_name(&graph.name)
            || crate::prefill_policy::is_packed_prefill(&graph.name)
            || crate::prefill_policy::is_coexec_prefill(&graph.name)
            || crate::prefill_policy::is_cp_prefill(&graph.name)
        {
            return false;
        }
        match graph.kind {
            kind::TERMINAL_PREFILL => true,
            kind::PREFILL => {
                !self.has_terminals
                    || (!crate::prefill_policy::is_piped_prefill(&graph.name)
                        && !self.terminal_bases.contains(graph.name.as_str()))
            }
            _ => false,
        }
    }
}

pub(crate) fn is_ladder_prefill(
    graphs: &[ember_core::GraphContract],
    graph: &ember_core::GraphContract,
) -> bool {
    if !ember_core::is_served_graph_name(&graph.name)
        || ember_core::is_narrow_graph_name(&graph.name)
        || crate::prefill_policy::is_packed_prefill(&graph.name)
        || crate::prefill_policy::is_coexec_prefill(&graph.name)
        || crate::prefill_policy::is_cp_prefill(&graph.name)
    {
        return false;
    }
    match graph.kind {
        kind::TERMINAL_PREFILL => true,
        kind::PREFILL => {
            let mut terminals = graphs
                .iter()
                .filter(|g| is_wide_ladder_terminal(g))
                .peekable();
            terminals.peek().is_none()
                || (!crate::prefill_policy::is_piped_prefill(&graph.name)
                    && terminals.all(|t| t.name.strip_prefix("terminal_") != Some(&graph.name)))
        }
        _ => false,
    }
}

/// Wide graphs whose first sample needs grammar and logprob validation.
/// CP4 and coexec single-lane terminals may close a lockstep turn but are
/// never ordinary ladder buckets.
pub(crate) fn is_sampling_prefill(
    graphs: &[ember_core::GraphContract],
    graph: &ember_core::GraphContract,
) -> bool {
    (graph.kind == kind::TERMINAL_PREFILL
        && (crate::prefill_policy::cp4_terminal_prefill_capacity(&graph.name).is_some()
            || crate::prefill_policy::is_coexec_terminal_prefill(&graph.name)))
        || is_ladder_prefill(graphs, graph)
}

/// Mirror of [`is_ladder_prefill`] scoped strictly to embedded `narrow-*`
/// TP-Attention + EP-MoE prefill graphs so narrow encoder-only prefills match
/// only against `narrow-terminal_*` twins and never pollute the wide ladder.
pub(crate) fn is_narrow_ladder_prefill(
    graphs: &[ember_core::GraphContract],
    graph: &ember_core::GraphContract,
) -> bool {
    let Some(tail) = ember_core::strip_narrow_graph_prefix(&graph.name) else {
        return false;
    };
    if crate::prefill_policy::is_packed_prefill(tail) {
        return false;
    }
    match graph.kind {
        kind::TERMINAL_PREFILL => true,
        kind::PREFILL => {
            let mut terminals = graphs
                .iter()
                .filter_map(|g| {
                    let t = ember_core::strip_narrow_graph_prefix(&g.name)?;
                    (g.kind == kind::TERMINAL_PREFILL
                        && !crate::prefill_policy::is_packed_prefill(t))
                    .then_some(t)
                })
                .peekable();
            terminals.peek().is_none()
                || (!crate::prefill_policy::is_piped_prefill(tail)
                    && terminals.all(|t| t.strip_prefix("terminal_") != Some(tail)))
        }
        _ => false,
    }
}

/// The largest prefill bucket the ladder will use. A prompt is prefilled in chunks of
/// at most this many tokens rather than in one graph the size of the prompt: a big bucket
/// is a big graph, and instantiating `prefill512` for a 510-token prompt had not finished
/// after nine minutes on the reference package - while holding the server's only CUDA
/// thread, so `/health` stopped answering too and the whole server looked dead.
///
/// The publisher's own scheduler chunks for the same reason: its frame prefilled 44 tokens
/// and then 9, not one 53-token launch.
pub(super) const PREFILL_CHUNK_DEFAULT: usize = 128;

/// The chunk width the ladder may use, set once from `--prefill-chunk`.
///
/// 128 is the conservative default because the *reference* package's prefill graphs are
/// enormous (a 2,048-token rung did not finish instantiating in nine minutes). A package
/// whose rungs are small can do better: instantiation is lazy (`ensure_built`), so a wider
/// rung costs nothing until the first prompt that needs it. The measurement that decides
/// the value is in docs/28-server-plan.md.
pub(super) static PREFILL_CHUNK: std::sync::OnceLock<usize> = std::sync::OnceLock::new();

/// Pin the widest prefill chunk this process will use.
pub fn set_prefill_chunk(tokens: usize) {
    let _ = PREFILL_CHUNK.set(tokens.max(1));
}

thread_local! {
    /// A per-thread chunk cap for one lane's ladder build, set by
    /// [`with_prefill_chunk_cap`] or [`with_prefill_chunk_caps`]. `None`
    /// outside such a scope, so the process-wide [`PREFILL_CHUNK`] applies.
    static PREFILL_CHUNK_CAP: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
    /// Optional wider chunk cap exclusively for non-terminal encoder-only
    /// (`GraphOperation::PREFILL`) chunks inside a `TERMINAL_PREFILL` export
    /// (`terminal::defer_to_terminal_*`), set by [`with_prefill_chunk_caps`].
    /// `None` outside such a scope or inside [`with_prefill_chunk_cap`], so
    /// encoder-only chunks inherit the terminal chunk cap unless explicitly
    /// widened.
    static ENCODER_PREFILL_CHUNK_CAP: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
}

/// Run `f` with [`prefill_chunk`] reporting `cap` on this thread.
///
/// A continuous-admission join stages its prefill one launch per decode
/// boundary, so its ladder must be cut by `--admission-prefill-chunk` rather
/// than the boot chunk. The override is a thread-local, not another
/// `OnceLock`: only the lane admitted from a continuous join boundary runs
/// inside this scope, so a cold prompt, the initial wave, and every other
/// thread keep the boot chunk. The previous value is restored through a
/// guard, so a panic or an early `?` cannot leak the cap.
///
/// Because the scope covers the whole ladder build, the shared selector
/// (`prefill_policy::chunk_ladder`) and the #333 final-chunk guard inside
/// `fit_prefill_windows` both see the cap: a joiner never samples from
/// `prefill256` just because the boot chunk was wider. Any outer
/// [`with_prefill_chunk_caps`] encoder override is cleared inside this scope
/// so nested callers (such as media ladders) never inherit a widened encoder
/// cap.
pub fn with_prefill_chunk_cap<R>(cap: Option<usize>, f: impl FnOnce() -> R) -> R {
    with_prefill_chunk_caps(cap, None, f)
}

/// Run `f` with [`prefill_chunk`] reporting `terminal_cap` while allowing
/// non-terminal encoder-only chunks in `TERMINAL_PREFILL` deferral to widen up
/// to `encoder_cap`.
///
/// On a `TERMINAL_PREFILL` export (DeepSeek V4.1), non-terminal `prefill<cap>`
/// graphs are `EncoderOnly` and never overlap decode in `HeteroSplit`; only
/// complete `terminal_prefill<cap>` launches overlap decoding peers. Keeping
/// `terminal_cap` at `--admission-prefill-chunk` (2,048) while lifting
/// `encoder_cap` to `--prefill-chunk` (4,096) doubles `EncoderOnly` throughput
/// on multi-chunk cold prompts without breaking `HeteroSplit` overlap on the
/// closing terminal chunk.
pub fn with_prefill_chunk_caps<R>(
    terminal_cap: Option<usize>,
    encoder_cap: Option<usize>,
    f: impl FnOnce() -> R,
) -> R {
    struct Restore(Option<usize>, Option<usize>);
    impl Drop for Restore {
        fn drop(&mut self) {
            PREFILL_CHUNK_CAP.with(|slot| slot.set(self.0));
            ENCODER_PREFILL_CHUNK_CAP.with(|slot| slot.set(self.1));
        }
    }
    let prev_terminal = PREFILL_CHUNK_CAP.with(|slot| slot.replace(terminal_cap));
    let prev_encoder = ENCODER_PREFILL_CHUNK_CAP.with(|slot| slot.replace(encoder_cap));
    let _restore = Restore(prev_terminal, prev_encoder);
    f()
}

#[must_use]
pub(super) fn prefill_chunk() -> usize {
    if let Some(cap) = PREFILL_CHUNK_CAP.with(|slot| slot.get()) {
        return cap.max(1);
    }
    *PREFILL_CHUNK.get().unwrap_or(&PREFILL_CHUNK_DEFAULT)
}

#[must_use]
pub(super) fn encoder_prefill_chunk_cap() -> Option<usize> {
    ENCODER_PREFILL_CHUNK_CAP
        .with(|slot| slot.get())
        .map(|cap| cap.max(1))
}

/// How narrow a graph is, from its trailing numbers: `decode1` -> (1, 0),
/// `speculative1x1` -> (1, 1), `speculative1x6` -> (1, 6), `speculative4x4` ->
/// (4, 4). The first number alone is not enough: a package declares every draft
/// length for one lane, and one request wants the shortest.
pub(super) fn twin_key(name: &str) -> (usize, usize) {
    let start = name
        .bytes()
        .position(|b| b.is_ascii_digit())
        .unwrap_or(name.len());
    let rest = &name[start..];
    let end = rest
        .bytes()
        .position(|b| !b.is_ascii_digit() && b != b'x')
        .unwrap_or(rest.len());
    let tail = &rest[..end];
    let mut parts = tail.split('x');
    let a = parts
        .next()
        .and_then(|v| v.parse().ok())
        .unwrap_or(usize::MAX);
    let b = parts.next().and_then(|v| v.parse().ok()).unwrap_or(0);
    (a, b)
}

/// Whether `name` is one of the package's maintenance snapshot graphs.
///
/// The serving ladder names a snapshot from `smallest_twin`; a caller that must
/// stage no checkpoint (the single-request path of a world, `docs/400` §8)
/// drops exactly those launches and keeps the rest of the ladder's order.
pub fn is_snapshot_graph(pkg: &PackageContracts, name: &str) -> bool {
    pkg.model
        .graphs
        .iter()
        .any(|graph| graph.name == name && graph.kind == kind::SNAPSHOT)
}

/// The snapshot graph a one-lane ladder stages (`smallest_twin`): the one the
/// MTP prefill ladder ends with, and the one `--reply-continue` launches at a
/// finished lane's decode end (docs/1049-reply-continue.md).
pub fn lane_snapshot_graph(pkg: &PackageContracts) -> Option<String> {
    smallest_twin(&pkg.model.graphs, kind::SNAPSHOT)
}

/// The narrowest wide/TP graph of a kind: `decode1` before `decode16`,
/// `snapshot1` before `snapshot16`. Embedded `narrow-*` graphs are excluded so
/// dual-mode packages (e.g. `narrow-resume1` sorting ahead of `resume1`) never
/// hijack wide/rank-local selectors.
pub(crate) fn smallest_twin(contracts: &[ember_core::GraphContract], kind: u64) -> Option<String> {
    smallest_twin_where(contracts, kind, |c| {
        !ember_core::is_narrow_graph_name(&c.name)
    })
}

/// `smallest_twin` over the candidates `keep` admits.
pub(super) fn smallest_twin_where(
    contracts: &[ember_core::GraphContract],
    kind: u64,
    keep: impl Fn(&ember_core::GraphContract) -> bool,
) -> Option<String> {
    // Prefer the plain graph, but a package may declare *only* the twin (the
    // Qwen3-0.6B dense package ships `prefill64-no-mtp` and no `prefill64`), so
    // the twin is a fallback rather than something to filter away.
    let matches = |plain: bool| -> Option<String> {
        contracts
            .iter()
            .filter(|c| keep(c))
            .filter(|c| c.kind == kind && c.name.ends_with("-no-mtp") != plain)
            .min_by_key(|c| twin_key(&c.name))
            .map(|c| c.name.clone())
    };
    matches(true).or_else(|| matches(false))
}

/// The restore graph every resume ladder names.
///
/// Both ladder builders that continue a cached prefix — [`default_ladder_resume`],
/// which replaces the init rung, and [`default_ladder_session`], which does the
/// same for a growable resident session — stage exactly this graph. The boot's
/// restore pre-instantiation (`Serving::preinstantiate_restore_graph`) builds
/// the same name so the executable it seeds is the one a first resume reads.
pub(crate) fn restore_graph_name(model: &ModelContract) -> Option<String> {
    smallest_twin(&model.graphs, kind::RESTORE)
}

/// The resume graph a full hit samples its first token with, if the package
/// declares one (`GraphOperation::RESUME`, kind 6).
pub(crate) fn resume_graph_name(model: &ModelContract) -> Option<String> {
    smallest_twin(&model.graphs, kind::RESUME)
}

/// The ladder for a **full hit**: a request whose whole prompt is a resident
/// checkpoint (`--exact-resume`, docs/998).
///
/// `restore` copies the checkpoint row (KV pages, recurrent state, saved final
/// hidden vector and, for an MTP row, the draft pairs) into the request's row
/// with this request's own admission words (seed, sampling, budget, stops);
/// `resume` then samples the first token from the saved hidden vector. No
/// prompt token is prefilled and no snapshot is taken: the checkpoint already
/// is this prompt's endpoint. `decode` appends the dense decode steps a
/// single-request ladder runs after its sampling launch (`budget - 1` of them,
/// the count every dense builder appends after its sampling prefill).
pub fn default_ladder_full_hit(
    pkg: &PackageContracts,
    budget: u32,
    decode: bool,
) -> Result<(Vec<String>, Vec<Option<(usize, usize)>>)> {
    let model = &pkg.model;
    let restore = restore_graph_name(model)
        .ok_or_else(|| anyhow::anyhow!("the package declares no restore graph"))?;
    let resume = resume_graph_name(model).ok_or_else(|| {
        anyhow::anyhow!("the package declares no resume graph, so a full hit cannot sample")
    })?;
    let mut names = vec![restore, resume];
    if decode {
        if let Some(name) = smallest_decode(model) {
            for _ in 1..budget.max(1) {
                names.push(name.clone());
            }
        }
    }
    let windows = vec![None; names.len()];
    Ok((names, windows))
}

/// [`CompiledContractCache`]-backed counterpart of [`default_ladder_full_hit`].
pub(crate) fn default_ladder_full_hit_cached(
    cache: &CompiledContractCache,
    budget: u32,
    decode: bool,
) -> Result<(Vec<String>, Vec<Option<(usize, usize)>>)> {
    let restore = cache
        .restore_graph()
        .ok_or_else(|| anyhow::anyhow!("the package declares no restore graph"))?;
    let resume = cache.resume_graph().ok_or_else(|| {
        anyhow::anyhow!("the package declares no resume graph, so a full hit cannot sample")
    })?;
    let extra_decodes = if decode && cache.decode_graph().is_some() {
        budget.max(1) as usize - 1
    } else {
        0
    };
    let mut names = Vec::with_capacity(2 + extra_decodes);
    names.push(restore.to_owned());
    names.push(resume.to_owned());
    if decode {
        if let Some(name) = cache.decode_graph() {
            for _ in 1..budget.max(1) {
                names.push(name.to_owned());
            }
        }
    }
    let windows = vec![None; names.len()];
    Ok((names, windows))
}

/// The package's named prefill buckets, ascending: the plain rungs, or the
/// `-no-mtp` twins only when the package ships no plain rung. A rung is a
/// graph [`is_ladder_prefill`] admits, so a terminal export names its
/// `terminal_prefill` twins here.
///
/// The **name** is the ladder's bucket identity (`prefill1024` holds 1024
/// tokens): `prefill_policy::bucket_for` and every builder (`default_ladder`,
/// `default_ladder_split`, and so the resume and session ladders) select by
/// it. [`prefill_graph_capacity`] is the *staging* clamp — it bounds the rows a
/// named rung can actually stage — not the identity: on the reference gb202
/// package every prefill graph binds the same shared 4096-token scheduler
/// buffers, so a bound-derived identity makes every rung look 4096 wide.
pub(crate) fn prefill_buckets(contracts: &[ember_core::GraphContract]) -> Vec<(usize, String)> {
    let piped_allowed = crate::prefill_policy::piped_rungs_allowed();
    let terminals = TerminalIndex::new(contracts);
    let buckets_of = |plain: bool| -> Vec<(usize, String)> {
        contracts
            .iter()
            .filter(|c| terminals.is_ladder_prefill(c))
            .filter(|c| c.name.ends_with("-no-mtp") != plain)
            .filter(|c| piped_allowed || !crate::prefill_policy::is_piped_prefill(&c.name))
            .filter_map(|c| capacity_of(&c.name).map(|n| (n, c.name.clone())))
            .collect()
    };
    let mut buckets = buckets_of(true);
    if buckets.is_empty() {
        buckets = buckets_of(false);
    }
    buckets.sort();
    buckets
}

/// The widest prefill rung the boot's joiner seed instantiates.
///
/// The capped ladder itself may name any plain bucket up to
/// `--admission-prefill-chunk`, but a *seed* is a boot-time optimization and
/// must not put an unbounded set of graphs on the boot's critical path. The
/// nine-minute figure this bound inherited belongs to the *older* reference
/// build (`docs/28`:2661,2747: a 2,048-token rung never finished
/// instantiating, on the server's only CUDA thread, with `/health` dark behind
/// it). The tree's current measurement of the reference package is `docs/492`
/// §1.1: on `gb202-tp4-202611120923` the cold `prefill4096` instantiate is
/// ≈0.4 s and the cold `prefill1024` ≈0.18 s (each the excess of a cold chunk
/// over that ladder's 346 / 424 ms p50). This cap is therefore a trade, not a
/// claim that the wide rungs cannot instantiate: 1,024 is the widest rung the
/// cached-turn receipt watches build — the first join's tail built
/// `prefill1024` in ~150–200 ms (`david/ember#564` c23339, `docs/613` §2) —
/// and a raised cap keeps the wide rungs lazy rather than spending a ~0.4 s
/// build and its resident executable per wide rung before the listener. Rungs
/// above 1,024 stay lazy at the default 2,048 cap and when the operator
/// raises it further (`docs/610` §1's lever): a 2,048 rung pays its first-use
/// build once, in a join tail, as the c95481 A/B that set the default did. So the
/// seed set is the plain buckets at or under
/// `min(cap, MAX_SEEDED_PREFILL_CHUNK)`.
pub(super) const MAX_SEEDED_PREFILL_CHUNK: usize = 1024;

/// The prefill rungs a joiner-capped ladder can name, ascending by capacity.
///
/// A continuous boot caps only the lanes it admits from a join boundary at
/// `--admission-prefill-chunk` (`Serving::prefill_begin_with_cap`); the boot's
/// own cold ladder keeps the package chunk, so the capped ladder's rungs are
/// graphs no earlier launch of the boot instantiates. The capped ladder takes
/// its buckets from [`prefill_buckets`] — the name, exactly as `default_ladder`
/// does. When the cap is itself a bucket width, `bucket_for` names only buckets
/// at or under it (a remainder wider than the cap takes the widest rung under
/// it, a narrower one the narrowest rung that holds it), so the seeded plain
/// buckets at or under the cap are exactly the ladder's first-launch rungs. A
/// cap between rungs, or below the narrowest rung, can still name the next
/// bucket up; that rung is not seeded and keeps its lazy first-use build. The
/// set is bounded at [`MAX_SEEDED_PREFILL_CHUNK`] so the boot never instantiates
/// the reference package's wide rungs, and a boot that did not seed a named
/// bucket never launches a wrong executable — only the pre-change lazy build.
pub(crate) fn joiner_prefill_rungs(model: &ModelContract, cap: usize) -> Vec<(usize, String)> {
    let widest = cap.min(MAX_SEEDED_PREFILL_CHUNK);
    prefill_buckets(&model.graphs)
        .into_iter()
        .filter(|(capacity, _)| *capacity > 0 && *capacity <= widest)
        .filter(|(_, name)| !crate::prefill_policy::is_piped_prefill(name))
        .collect()
}

/// An audio tower record that this package cannot run.
///
/// flarepack writes `audio64..750` with no field-2 inputs and no audio
/// `GraphOperation` (the upstream protocol reserves 13 but has no audio
/// `ValueSource`), so their `kind` falls through to `DECODE`. Without an
/// `AudioCapacity`, `request_audio` refuses every audio request by name before a
/// ladder is built, so the records are inert - but they must also stay out of
/// the text decode selection: `audio64` has twin key 64 and would beat
/// `decode128`, or be the only plain decode in a package that ships just
/// `decode1-no-mtp`.
pub(super) fn inert_audio_graph(model: &ModelContract, graph: &ember_core::GraphContract) -> bool {
    model.audio.is_none() && graph.name.starts_with("audio")
}

/// The narrowest text decode graph. Audio towers the package cannot run and
/// embedded `narrow-*` graphs are not candidates, so a wide text ladder never
/// stages one in place of a wide decode.
pub(crate) fn smallest_decode(model: &ModelContract) -> Option<String> {
    smallest_twin_where(&model.graphs, kind::DECODE, |graph| {
        !inert_audio_graph(model, graph)
            && !ember_core::is_narrow_graph_name(&graph.name)
            && !ember_core::is_cp_decode_graph_name(&graph.name)
    })
}

#[cfg(test)]
mod narrow_prefill_tests {
    use super::*;

    fn g(name: &str, kind: u64) -> ember_core::GraphContract {
        ember_core::GraphContract {
            name: name.into(),
            kind,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            pending_token: None,
            inputs: Vec::new(),
        }
    }

    #[test]
    fn wide_and_narrow_ladder_prefills_stay_strictly_isolated() {
        let graphs = vec![
            g("prefill2048", kind::PREFILL),
            g("terminal_prefill2048", kind::TERMINAL_PREFILL),
            g("prefill128", kind::PREFILL),
            g("narrow-prefill2048", kind::PREFILL),
            g("narrow-terminal_prefill2048", kind::TERMINAL_PREFILL),
            g("narrow-prefill128", kind::PREFILL),
        ];
        // Wide ladder ignores `narrow-*` completely.
        assert!(!is_ladder_prefill(&graphs, &graphs[0]));
        assert!(is_ladder_prefill(&graphs, &graphs[1]));
        assert!(is_ladder_prefill(&graphs, &graphs[2]));
        assert!(!is_ladder_prefill(&graphs, &graphs[3]));
        assert!(!is_ladder_prefill(&graphs, &graphs[4]));
        assert!(!is_ladder_prefill(&graphs, &graphs[5]));

        // Narrow ladder matches `narrow-prefill2048` against `narrow-terminal_prefill2048` only.
        assert!(!is_narrow_ladder_prefill(&graphs, &graphs[0]));
        assert!(!is_narrow_ladder_prefill(&graphs, &graphs[1]));
        assert!(!is_narrow_ladder_prefill(&graphs, &graphs[2]));
        assert!(!is_narrow_ladder_prefill(&graphs, &graphs[3]));
        assert!(is_narrow_ladder_prefill(&graphs, &graphs[4]));
        assert!(is_narrow_ladder_prefill(&graphs, &graphs[5]));
    }
}
