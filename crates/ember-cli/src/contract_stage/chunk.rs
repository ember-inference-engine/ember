//! Prefill chunk width, buckets and twin-graph selection. Moved out of
//! `contract_stage.rs` unchanged.
use super::*;

/// The bucket capacity a prefill graph's name declares (`prefill128` and
/// `terminal_prefill128` -> 128).
pub(super) fn capacity_of(name: &str) -> Option<usize> {
    crate::prefill_policy::prefill_rung_tail(name)
        .and_then(|n| n.split('-').next())
        .and_then(|n| n.parse::<usize>().ok())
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
        for g in graphs {
            if g.kind == kind::TERMINAL_PREFILL {
                has_terminals = true;
                if let Some(base) = g.name.strip_prefix("terminal_") {
                    terminal_bases.insert(base);
                }
            }
        }
        Self {
            has_terminals,
            terminal_bases,
        }
    }

    pub(super) fn is_ladder_prefill(&self, graph: &ember_core::GraphContract) -> bool {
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
    match graph.kind {
        kind::TERMINAL_PREFILL => true,
        kind::PREFILL => {
            let mut terminals = graphs
                .iter()
                .filter(|g| g.kind == kind::TERMINAL_PREFILL)
                .peekable();
            terminals.peek().is_none()
                || (!crate::prefill_policy::is_piped_prefill(&graph.name)
                    && terminals.all(|t| t.name.strip_prefix("terminal_") != Some(&graph.name)))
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
pub(super) static PREFILL_CHUNK: std::sync::OnceLock<usize> = std::sync::OnceLock::new();

/// Pin the widest prefill chunk this process will use.
pub fn set_prefill_chunk(tokens: usize) {
    let _ = PREFILL_CHUNK.set(tokens.max(1));
}

thread_local! {
    /// A per-thread chunk cap for one lane's ladder build, set by
    /// [`with_prefill_chunk_cap`]. `None` outside such a scope, so the
    /// process-wide [`PREFILL_CHUNK`] applies.
    static PREFILL_CHUNK_CAP: std::cell::Cell<Option<usize>> =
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
pub fn with_prefill_chunk_cap<R>(cap: Option<usize>, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<usize>);
    impl Drop for Restore {
        fn drop(&mut self) {
            PREFILL_CHUNK_CAP.with(|slot| slot.set(self.0));
        }
    }
    let previous = PREFILL_CHUNK_CAP.with(|slot| slot.replace(cap));
    let _restore = Restore(previous);
    f()
}

#[must_use]
pub(super) fn prefill_chunk() -> usize {
    if let Some(cap) = PREFILL_CHUNK_CAP.with(|slot| slot.get()) {
        return cap.max(1);
    }
    *PREFILL_CHUNK.get().unwrap_or(&PREFILL_CHUNK_DEFAULT)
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
pub fn is_snapshot_graph(pkg: &PackageContracts, name: &str) -> bool {
    pkg.model
        .graphs
        .iter()
        .any(|graph| graph.name == name && graph.kind == kind::SNAPSHOT)
}

pub fn lane_snapshot_graph(pkg: &PackageContracts) -> Option<String> {
    smallest_twin(&pkg.model.graphs, kind::SNAPSHOT)
}

/// The narrowest graph of a kind: `decode1` before `decode16`, `snapshot1` before
/// `snapshot16`. A package declares every batch width, and the first one in file
/// order is not the one a single request wants.
pub(super) fn smallest_twin(contracts: &[ember_core::GraphContract], kind: u64) -> Option<String> {
    smallest_twin_where(contracts, kind, |_| true)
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
/// packaged writes `audio64..750` with no field-2 inputs and no audio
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

/// The narrowest text decode graph. Audio towers the package cannot run are not
/// candidates, so a text ladder never stages one in place of a decode.
pub(super) fn smallest_decode(model: &ModelContract) -> Option<String> {
    smallest_twin_where(&model.graphs, kind::DECODE, |graph| {
        !inert_audio_graph(model, graph)
    })
}
