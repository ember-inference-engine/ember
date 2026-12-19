//! Dual-checkpoint cold-prefill ladders and dual-slot device staging.
//!
//! When a cold request carries both a reusable structural preamble
//! (`primary_boundary`, e.g. a shared system+tools prompt or shared repository
//! context) and a longer per-session boundary (`secondary_boundary`, e.g. the
//! conversation's own pre-reasoning replay anchor or exact prompt end), a
//! single-snapshot ladder must pick *either* the shared head (forcing the
//! pioneer's own Turn 2 to re-prefill its task tail once) *or* the session's
//! own boundary (forcing sibling sessions to re-prefill the shared preamble).
//!
//! This module builds and stages a single-pass prefill ladder with **two**
//! snapshot launches targeting **distinct** snapshot rows (`primary_slot !=
//! secondary_slot`):
//!
//! `init/restore -> prefill[prefix..S1] -> snapshot(S1 -> primary_slot)
//!  -> prefill[S1..S2] -> snapshot(S2 -> secondary_slot)
//!  -> [prefill[S2..prompt_len]] -> [decode...]`
//!
//! Because `fit_prefill_windows` treats each snapshot as a segment terminator,
//! terminal-prefill deferral automatically closes **both** pre-snapshot
//! segments with a complete `terminal_prefill*` launch on terminal exports so
//! sliding-window and recurrent state are valid at both checkpoints. Total
//! prefill work stays `prompt_len - prefix_len` tokens (zero extra prefill
//! FLOPs), and publishing `secondary_slot` as a chain child of `primary_slot`
//! reuses the shared `0..S1` KV pages with zero duplicate page allocation.

use super::*;

/// Two distinct checkpoint boundaries and target snapshot rows captured in one
/// prefill pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DualCheckpointSpec {
    /// Already-restored prefix length (`0` on a cold admission).
    pub(crate) prefix_len: usize,
    /// First (shared-head) checkpoint boundary (`prefix_len < primary_boundary < secondary_boundary`).
    pub(crate) primary_boundary: usize,
    /// Snapshot row that receives the `primary_boundary` checkpoint.
    pub(crate) primary_slot: i64,
    /// Second (session-own / replay-anchor) checkpoint boundary
    /// (`primary_boundary < secondary_boundary <= prompt_len`).
    pub(crate) secondary_boundary: usize,
    /// Snapshot row that receives the `secondary_boundary` checkpoint (`!= primary_slot`).
    pub(crate) secondary_slot: i64,
}

impl DualCheckpointSpec {
    /// Derive a [`DualCheckpointSpec`] from structural message boundaries when
    /// a turn carries both a reusable structural anchor strictly inside
    /// `(prefix_len, own_boundary)` (either a multi-user / `assistant -> user`
    /// `shared_context_boundary` or a `leading_system_boundary`, each at least
    /// `STRUCTURAL_SHARED_MIN_PAGES * page_tokens` wide) and a longer session
    /// checkpoint `own_boundary` (`<= prompt_len`).
    ///
    /// Covers all three coding-agent prompt shapes uniformly without
    /// hardcoding prompt text:
    /// 1. Large single-system harnesses (`[system(>= 4p), user(task)]`)
    /// 2. Multi-user repo maps (`[system?, user(repo), user(task)]`)
    /// 3. Aider `READ ONLY` + ack / rewritten-editable turns (`[..., user(RO),
    ///    assistant(ack), user(editable_v1)]`)
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_structural_boundaries(
        prefix_len: usize,
        leading_system_boundary: Option<usize>,
        shared_context_boundary: Option<usize>,
        own_boundary: usize,
        prompt_len: usize,
        page_tokens: usize,
        primary_slot: i64,
        secondary_slot: i64,
    ) -> Option<Self> {
        let min_structural =
            crate::serve::STRUCTURAL_SHARED_MIN_PAGES.saturating_mul(page_tokens.max(1));
        if own_boundary > prompt_len || own_boundary <= prefix_len {
            return None;
        }
        let primary_boundary = shared_context_boundary
            .filter(|&b| b.saturating_sub(prefix_len) >= min_structural && b < own_boundary)
            .or_else(|| {
                leading_system_boundary
                    .filter(|&b| b.saturating_sub(prefix_len) >= min_structural && b < own_boundary)
            })?;
        if primary_slot < 0 || secondary_slot < 0 || primary_slot == secondary_slot {
            return None;
        }
        Some(Self {
            prefix_len,
            primary_boundary,
            primary_slot,
            secondary_boundary: own_boundary,
            secondary_slot,
        })
    }

    /// Enforce all ordering and row-disjointness invariants before building or
    /// staging a dual-checkpoint ladder.
    pub(crate) fn validate(
        &self,
        prompt_len: usize,
        state_slot: i64,
        prefix_slot: Option<i64>,
    ) -> Result<()> {
        anyhow::ensure!(
            self.prefix_len < self.primary_boundary,
            "dual-checkpoint primary boundary ({}) must strictly exceed restored prefix ({})",
            self.primary_boundary,
            self.prefix_len
        );
        anyhow::ensure!(
            self.primary_boundary < self.secondary_boundary,
            "dual-checkpoint secondary boundary ({}) must strictly exceed primary boundary ({})",
            self.secondary_boundary,
            self.primary_boundary
        );
        anyhow::ensure!(
            self.secondary_boundary <= prompt_len,
            "dual-checkpoint secondary boundary ({}) exceeds prompt length ({prompt_len})",
            self.secondary_boundary
        );
        anyhow::ensure!(
            self.primary_slot >= 0 && self.secondary_slot >= 0,
            "dual-checkpoint snapshot slots must be non-negative (primary={}, secondary={})",
            self.primary_slot,
            self.secondary_slot
        );
        anyhow::ensure!(
            self.primary_slot != self.secondary_slot,
            "dual-checkpoint snapshot slots must be distinct (both {})",
            self.primary_slot
        );
        anyhow::ensure!(
            self.primary_slot != state_slot && self.secondary_slot != state_slot,
            "dual-checkpoint snapshot slots ({}, {}) must not alias live state slot ({state_slot})",
            self.primary_slot,
            self.secondary_slot
        );
        if self.prefix_len > 0 {
            if let Some(pfx) = prefix_slot {
                anyhow::ensure!(
                    self.primary_slot != pfx && self.secondary_slot != pfx,
                    "dual-checkpoint snapshot slots ({}, {}) must not alias restored prefix slot ({pfx})",
                    self.primary_slot,
                    self.secondary_slot
                );
            }
        }
        Ok(())
    }

    /// Validate boundary ordering only (for ladder planning before slot binding).
    fn validate_boundaries(&self, prompt_len: usize) -> Result<()> {
        anyhow::ensure!(
            self.prefix_len < self.primary_boundary,
            "dual-checkpoint primary boundary ({}) must strictly exceed restored prefix ({})",
            self.primary_boundary,
            self.prefix_len
        );
        anyhow::ensure!(
            self.primary_boundary < self.secondary_boundary,
            "dual-checkpoint secondary boundary ({}) must strictly exceed primary boundary ({})",
            self.secondary_boundary,
            self.primary_boundary
        );
        anyhow::ensure!(
            self.secondary_boundary <= prompt_len,
            "dual-checkpoint secondary boundary ({}) exceeds prompt length ({prompt_len})",
            self.secondary_boundary
        );
        Ok(())
    }
}

/// Planned launch sequence for a dual-checkpoint prefill ladder.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct DualCheckpointLadder {
    /// Graph names in launch order.
    pub(crate) names: Vec<String>,
    /// Explicit `(start, end)` token windows for prefill launches; `None` for
    /// non-prefill launches (`init`, `restore`, `snapshot`, `decode`).
    pub(crate) windows: Vec<Option<(usize, usize)>>,
    /// Launch indices `(primary_snapshot_launch, secondary_snapshot_launch)`
    /// inside `names`/`windows` prior to optional capacity re-fitting.
    #[cfg(test)]
    pub(crate) snapshot_launches: (usize, usize),
}

#[cfg(test)]
impl DualCheckpointLadder {
    /// Whether any prefill rung runs after the secondary snapshot (the closing
    /// rung that samples token 0 when `secondary_boundary < prompt_len`).
    pub(crate) fn closes_after_secondary_snapshot(&self, pkg: &PackageContracts) -> bool {
        let (_, second) = self.snapshot_launches;
        self.names.get(second + 1..).is_some_and(|tail| {
            tail.iter().any(|name| {
                pkg.model
                    .graphs
                    .iter()
                    .any(|g| g.name == *name && kind::is_prefill(g.kind))
            })
        })
    }

    /// Sum of prefill token window widths across the entire ladder. Must equal
    /// `prompt_len - spec.prefix_len` with zero overlap and zero gap.
    pub(crate) fn total_prefill_tokens(&self) -> usize {
        self.windows
            .iter()
            .flatten()
            .map(|(start, end)| end.saturating_sub(*start))
            .sum()
    }
}

fn push_dense_chunks(
    names: &mut Vec<String>,
    windows: &mut Vec<Option<(usize, usize)>>,
    from: usize,
    to: usize,
    chunk_cap: usize,
    buckets: &[(usize, String)],
) {
    if from >= to {
        return;
    }
    for chunk in crate::prefill_policy::chunk_ladder(to - from, chunk_cap, buckets) {
        names.push(chunk.name);
        windows.push(Some((from + chunk.start, from + chunk.end)));
    }
}

fn push_publisher_chunks(
    names: &mut Vec<String>,
    windows: &mut Vec<Option<(usize, usize)>>,
    from: usize,
    to: usize,
    chunk_cap: usize,
    buckets: &[(usize, String)],
) -> Result<()> {
    let mut at = from;
    while at < to {
        let remaining = to - at;
        let (capacity, name) = crate::prefill_policy::bucket_for(remaining, chunk_cap, buckets)
            .cloned()
            .filter(|(capacity, _)| *capacity > 0)
            .ok_or_else(|| anyhow::anyhow!("no prefill bucket for {remaining}"))?;
        let take = capacity.max(1).min(remaining);
        names.push(name);
        windows.push(Some((at, at + take)));
        at += take;
    }
    Ok(())
}

fn build_dense_ladder_with_parts(
    admission: Option<&str>,
    snapshot: &str,
    decode: Option<&str>,
    buckets: &[(usize, String)],
    prompt_len: usize,
    budget: u32,
    spec: DualCheckpointSpec,
) -> Result<DualCheckpointLadder> {
    spec.validate_boundaries(prompt_len)?;
    if buckets.is_empty() {
        anyhow::bail!("the package declares no prefill graph");
    }
    let chunk_cap = prefill_chunk();
    let mut names = Vec::new();
    let mut windows = Vec::new();
    if let Some(adm) = admission {
        names.push(adm.to_owned());
        windows.push(None);
    }
    push_dense_chunks(
        &mut names,
        &mut windows,
        spec.prefix_len,
        spec.primary_boundary,
        chunk_cap,
        buckets,
    );
    #[cfg(test)]
    let snap0 = names.len();
    names.push(snapshot.to_owned());
    windows.push(None);
    push_dense_chunks(
        &mut names,
        &mut windows,
        spec.primary_boundary,
        spec.secondary_boundary,
        chunk_cap,
        buckets,
    );
    #[cfg(test)]
    let snap1 = names.len();
    names.push(snapshot.to_owned());
    windows.push(None);
    if spec.secondary_boundary < prompt_len {
        push_dense_chunks(
            &mut names,
            &mut windows,
            spec.secondary_boundary,
            prompt_len,
            chunk_cap,
            buckets,
        );
    }
    if let Some(dec) = decode {
        for _ in 1..budget.max(1) {
            names.push(dec.to_owned());
            windows.push(None);
        }
    }
    Ok(DualCheckpointLadder {
        names,
        windows,
        #[cfg(test)]
        snapshot_launches: (snap0, snap1),
    })
}

/// Build a dense dual-checkpoint ladder covering `[spec.prefix_len, prompt_len)`
/// in one pass with snapshots at `spec.primary_boundary` and
/// `spec.secondary_boundary`.
#[cfg(test)]
pub(crate) fn dual_checkpoint_dense_ladder(
    pkg: &PackageContracts,
    prompt_len: usize,
    budget: u32,
    spec: DualCheckpointSpec,
) -> Result<DualCheckpointLadder> {
    let contracts = &pkg.model.graphs;
    let buckets = prefill_buckets(contracts);
    let snapshot = smallest_twin(contracts, kind::SNAPSHOT)
        .ok_or_else(|| anyhow::anyhow!("the package declares no snapshot graph"))?;
    let admission = if spec.prefix_len > 0 {
        Some(
            restore_graph_name(&pkg.model)
                .ok_or_else(|| anyhow::anyhow!("the package declares no restore graph"))?,
        )
    } else {
        smallest_twin(contracts, kind::INIT)
    };
    let decode = smallest_decode(&pkg.model);
    build_dense_ladder_with_parts(
        admission.as_deref(),
        &snapshot,
        decode.as_deref(),
        &buckets,
        prompt_len,
        budget,
        spec,
    )
}

/// [`CompiledContractCache`]-backed counterpart of [`dual_checkpoint_dense_ladder`].
pub(crate) fn dual_checkpoint_dense_ladder_cached(
    cache: &CompiledContractCache,
    prompt_len: usize,
    budget: u32,
    spec: DualCheckpointSpec,
) -> Result<DualCheckpointLadder> {
    let snapshot = cache
        .snapshot_graph()
        .ok_or_else(|| anyhow::anyhow!("the package declares no snapshot graph"))?;
    let admission = if spec.prefix_len > 0 {
        Some(
            cache
                .restore_graph()
                .ok_or_else(|| anyhow::anyhow!("the package declares no restore graph"))?,
        )
    } else {
        cache.init_graph()
    };
    build_dense_ladder_with_parts(
        admission,
        snapshot,
        cache.decode_graph(),
        cache.named_prefill_buckets(),
        prompt_len,
        budget,
        spec,
    )
}

fn build_mtp_prefill_ladder_with_parts(
    admission: &str,
    snapshot: &str,
    spec_graph: &str,
    buckets: &[(usize, String)],
    prompt_len: usize,
    spec: DualCheckpointSpec,
) -> Result<DualCheckpointLadder> {
    spec.validate_boundaries(prompt_len)?;
    anyhow::ensure!(
        spec_graph.starts_with("speculative"),
        "the publisher ladder has no speculative launch"
    );
    if buckets.is_empty() {
        anyhow::bail!("the package declares no prefill graph");
    }
    let chunk_cap = prefill_chunk();
    let mut names = vec![admission.to_owned()];
    let mut windows: Vec<Option<(usize, usize)>> = vec![None];
    push_publisher_chunks(
        &mut names,
        &mut windows,
        spec.prefix_len,
        spec.primary_boundary,
        chunk_cap,
        buckets,
    )?;
    #[cfg(test)]
    let snap0 = names.len();
    names.push(snapshot.to_owned());
    windows.push(None);
    push_publisher_chunks(
        &mut names,
        &mut windows,
        spec.primary_boundary,
        spec.secondary_boundary,
        chunk_cap,
        buckets,
    )?;
    #[cfg(test)]
    let snap1 = names.len();
    names.push(snapshot.to_owned());
    windows.push(None);
    if spec.secondary_boundary < prompt_len {
        push_publisher_chunks(
            &mut names,
            &mut windows,
            spec.secondary_boundary,
            prompt_len,
            chunk_cap,
            buckets,
        )?;
    }

    Ok(DualCheckpointLadder {
        names,
        windows,
        #[cfg(test)]
        snapshot_launches: (snap0, snap1),
    })
}

/// Build an MTP prefill-cut dual-checkpoint ladder covering
/// `[spec.prefix_len, prompt_len)` in one pass with snapshots at
/// `spec.primary_boundary` and `spec.secondary_boundary`.
#[cfg(test)]
pub(crate) fn dual_checkpoint_mtp_prefill_ladder(
    pkg: &PackageContracts,
    prompt_len: usize,
    spec: DualCheckpointSpec,
) -> Result<DualCheckpointLadder> {
    let graphs = &pkg.model.graphs;
    let admission = if spec.prefix_len > 0 {
        smallest_twin(graphs, kind::RESTORE)
            .ok_or_else(|| anyhow::anyhow!("the package declares no restore graph"))?
    } else {
        smallest_twin(graphs, kind::INIT)
            .ok_or_else(|| anyhow::anyhow!("the package declares no init graph"))?
    };
    let snapshot = smallest_twin(graphs, kind::SNAPSHOT)
        .ok_or_else(|| anyhow::anyhow!("the package declares no snapshot graph"))?;
    let spec_graph = smallest_twin_where(graphs, kind::SPECULATIVE, |graph| {
        ember_core::mtp::is_speculative_name(&graph.name)
    })
    .ok_or_else(|| {
        anyhow::anyhow!("the package declares no speculative graph, so it has no MTP ladder")
    })?;
    let buckets = prefill_buckets(graphs);
    build_mtp_prefill_ladder_with_parts(
        &admission,
        &snapshot,
        &spec_graph,
        &buckets,
        prompt_len,
        spec,
    )
}

/// [`CompiledContractCache`]-backed counterpart of [`dual_checkpoint_mtp_prefill_ladder`].
pub(crate) fn dual_checkpoint_mtp_prefill_ladder_cached(
    cache: &CompiledContractCache,
    _pkg: &PackageContracts,
    prompt_len: usize,
    spec: DualCheckpointSpec,
) -> Result<DualCheckpointLadder> {
    let admission = if spec.prefix_len > 0 {
        cache
            .restore_graph()
            .ok_or_else(|| anyhow::anyhow!("the package declares no restore graph"))?
    } else {
        cache
            .init_graph()
            .ok_or_else(|| anyhow::anyhow!("the package declares no init graph"))?
    };
    let snapshot = cache
        .snapshot_graph()
        .ok_or_else(|| anyhow::anyhow!("the package declares no snapshot graph"))?;
    let spec_graph = cache.speculative_graph().ok_or_else(|| {
        anyhow::anyhow!("the package declares no speculative graph, so it has no MTP ladder")
    })?;
    build_mtp_prefill_ladder_with_parts(
        admission,
        snapshot,
        spec_graph,
        cache.named_prefill_buckets(),
        prompt_len,
        spec,
    )
}

/// Result of staging a dual-checkpoint ladder into a device [`Frame`].
#[derive(Debug)]
pub(crate) struct StagedDualCheckpoint {
    pub(crate) frame: Frame,
    pub(crate) local_launches: DeferredLocalLaunches,
    pub(crate) reports: Vec<Report>,
    /// Launch indices `(primary_snapshot_launch, secondary_snapshot_launch)`
    /// inside `frame` / `reports` after capacity fitting and terminal deferral.
    #[cfg(test)]
    pub(crate) snapshot_launches: (usize, usize),
}

/// Stage a dual-checkpoint ladder into a device [`Frame`], routing snapshot #0
/// to `spec.primary_slot` (at `consumed == spec.primary_boundary`) and snapshot
/// #1 to `spec.secondary_slot` (at `consumed == spec.secondary_boundary`).
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn stage_dual_checkpoint_ladder(
    pkg: &PackageContracts,
    plan: &LoadPlan,
    ladder: &DualCheckpointLadder,
    ids: &[u32],
    resume: Option<Resume>,
    budget: u32,
    sampling: &ember_core::stage::Sampling,
    placement: Placement<'_>,
    spec: DualCheckpointSpec,
    first_sequence: i64,
) -> Result<StagedDualCheckpoint> {
    stage_dual_checkpoint_ladder_impl(
        None,
        pkg,
        plan,
        ladder,
        ids,
        resume,
        budget,
        sampling,
        placement,
        spec,
        first_sequence,
        None,
        false,
        false,
    )
}

/// [`CompiledContractCache`]-backed counterpart of [`stage_dual_checkpoint_ladder`].
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn stage_dual_checkpoint_ladder_compiled(
    cache: &mut CompiledContractCache,
    pkg: &PackageContracts,
    plan: &LoadPlan,
    ladder: &DualCheckpointLadder,
    ids: &[u32],
    resume: Option<Resume>,
    budget: u32,
    sampling: &ember_core::stage::Sampling,
    placement: Placement<'_>,
    spec: DualCheckpointSpec,
    first_sequence: i64,
) -> Result<StagedDualCheckpoint> {
    stage_dual_checkpoint_ladder_impl(
        Some(cache),
        pkg,
        plan,
        ladder,
        ids,
        resume,
        budget,
        sampling,
        placement,
        spec,
        first_sequence,
        None,
        false,
        false,
    )
}

/// Live-serving counterpart of [`stage_dual_checkpoint_ladder_compiled_with_slots`]
/// that optionally elides neutral-penalty `PromptHistogram` CPU scatter and
/// `517 KiB` heap materialization on `init*`/`restore*` rungs
/// (`elide_neutral_prompt_histogram`), emitting symbolic zero-fill
/// [`FrameWrite`]s (`data: None`) so `LocalStateBurstArena`, `AdmissionResident`,
/// and `RoundStager` skip redundant H2D DMA.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn stage_dual_checkpoint_ladder_compiled_serving_with_slots(
    cache: &mut CompiledContractCache,
    pkg: &PackageContracts,
    plan: &LoadPlan,
    ladder: &DualCheckpointLadder,
    ids: &[u32],
    resume: Option<Resume>,
    budget: u32,
    sampling: &ember_core::stage::Sampling,
    placement: Placement<'_>,
    spec: DualCheckpointSpec,
    first_sequence: i64,
    physical_snapshot_slots: Option<(i64, i64)>,
    elide_neutral_prompt_histogram: bool,
) -> Result<StagedDualCheckpoint> {
    stage_dual_checkpoint_ladder_impl(
        Some(cache),
        pkg,
        plan,
        ladder,
        ids,
        resume,
        budget,
        sampling,
        placement,
        spec,
        first_sequence,
        physical_snapshot_slots,
        elide_neutral_prompt_histogram,
        false,
    )
}

/// Deferred-direct live-serving counterpart of
/// [`stage_dual_checkpoint_ladder_compiled_serving_with_slots`]: validates
/// `launch > 0` text `PREFILL` / `TERMINAL_PREFILL` rungs infallibly in `O(1)`
/// without allocating intermediate `FrameWrite` payloads at admission.
#[allow(clippy::too_many_arguments)]
pub(crate) fn stage_dual_checkpoint_ladder_compiled_serving_deferred_with_slots(
    cache: &mut CompiledContractCache,
    pkg: &PackageContracts,
    plan: &LoadPlan,
    ladder: &DualCheckpointLadder,
    ids: &[u32],
    resume: Option<Resume>,
    budget: u32,
    sampling: &ember_core::stage::Sampling,
    placement: Placement<'_>,
    spec: DualCheckpointSpec,
    first_sequence: i64,
    physical_snapshot_slots: Option<(i64, i64)>,
    elide_neutral_prompt_histogram: bool,
) -> Result<StagedDualCheckpoint> {
    stage_dual_checkpoint_ladder_impl(
        Some(cache),
        pkg,
        plan,
        ladder,
        ids,
        resume,
        budget,
        sampling,
        placement,
        spec,
        first_sequence,
        physical_snapshot_slots,
        elide_neutral_prompt_histogram,
        true,
    )
}

/// Like [`stage_dual_checkpoint_ladder_compiled`], substituting explicit
/// physical `state_pool` row indices `(primary_physical, secondary_physical)`
/// in the staged `StageCtx` after validating the distinct logical `spec` IDs
/// (for host-backed virtual snapshot destinations staged through a carved
/// transfer row).
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn stage_dual_checkpoint_ladder_compiled_with_slots(
    cache: &mut CompiledContractCache,
    pkg: &PackageContracts,
    plan: &LoadPlan,
    ladder: &DualCheckpointLadder,
    ids: &[u32],
    resume: Option<Resume>,
    budget: u32,
    sampling: &ember_core::stage::Sampling,
    placement: Placement<'_>,
    spec: DualCheckpointSpec,
    first_sequence: i64,
    physical_snapshot_slots: Option<(i64, i64)>,
) -> Result<StagedDualCheckpoint> {
    stage_dual_checkpoint_ladder_impl(
        Some(cache),
        pkg,
        plan,
        ladder,
        ids,
        resume,
        budget,
        sampling,
        placement,
        spec,
        first_sequence,
        physical_snapshot_slots,
        false,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
fn stage_dual_checkpoint_ladder_impl(
    mut cache: Option<&mut CompiledContractCache>,
    pkg: &PackageContracts,
    plan: &LoadPlan,
    ladder: &DualCheckpointLadder,
    ids: &[u32],
    resume: Option<Resume>,
    budget: u32,
    sampling: &ember_core::stage::Sampling,
    placement: Placement<'_>,
    spec: DualCheckpointSpec,
    first_sequence: i64,
    physical_snapshot_slots: Option<(i64, i64)>,
    elide_neutral_prompt_histogram: bool,
    defer_direct_prefills: bool,
) -> Result<StagedDualCheckpoint> {
    let resume_prefix_len = resume.map_or(0, |r| r.prefix_len);
    anyhow::ensure!(
        resume_prefix_len == spec.prefix_len,
        "dual-checkpoint spec prefix_len ({}) disagrees with resume prefix_len ({resume_prefix_len})",
        spec.prefix_len
    );
    spec.validate(
        ids.len(),
        placement.state_slot,
        resume.map(|r| r.prefix_slot),
    )?;
    let name_refs: Vec<&str> = ladder.names.iter().map(String::as_str).collect();
    enum DualFitted<'a> {
        CachedShort {
            names: &'a [&'a str],
            windows: &'a [Option<(usize, usize)>],
            indices: [usize; 3],
        },
        Owned {
            names: Vec<String>,
            windows: Vec<Option<(usize, usize)>>,
        },
    }
    let fitted = match cache.as_deref_mut() {
        Some(c) => {
            c.ensure_ready(pkg, plan);
            match super::plan::fit_prefill_windows_cached(
                c,
                pkg,
                &name_refs,
                &ladder.windows,
                ids.len(),
                spec.prefix_len,
                false,
            )? {
                super::plan::CachedFitted::Short {
                    names,
                    windows,
                    indices,
                } => DualFitted::CachedShort {
                    names,
                    windows,
                    indices,
                },
                super::plan::CachedFitted::Owned { names, windows } => {
                    DualFitted::Owned { names, windows }
                }
            }
        }
        None => {
            let uncached = fit_prefill_windows(
                pkg,
                plan,
                &name_refs,
                &ladder.windows,
                ids.len(),
                spec.prefix_len,
                false,
            )?;
            DualFitted::Owned {
                names: uncached.names,
                windows: uncached.windows,
            }
        }
    };
    let fitted_windows: &[Option<(usize, usize)>] = match &fitted {
        DualFitted::CachedShort { windows, .. } => windows,
        DualFitted::Owned { windows, .. } => windows.as_slice(),
    };
    let launch_count = match &fitted {
        DualFitted::CachedShort { names, .. } => names.len(),
        DualFitted::Owned { names, .. } => names.len(),
    };

    let model = &pkg.model;
    let frontend = &pkg.frontend;
    let contracts = &model.graphs;
    if contracts.is_empty() {
        anyhow::bail!(
            "{} carries no graph contract; a package without one cannot be staged from declarations",
            pkg.path.display()
        );
    }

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
    let max_chunk = fitted_windows
        .iter()
        .flatten()
        .map(|(a, b)| b.saturating_sub(*a) as u64)
        .max()
        .unwrap_or(prompt_len as u64);
    if limit > 0 && max_chunk > limit {
        return Err(anyhow::Error::new(ContextStage {
            prompt: prompt_len as u64,
            staged: max_chunk,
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

    let mut writes: Vec<FrameWrite> = if defer_direct_prefills {
        Vec::new()
    } else {
        Vec::with_capacity(launch_count * 16)
    };
    let mut local_launches = DeferredLocalLaunches::default();
    let mut reports = Vec::with_capacity(launch_count);
    let mut deferred_launches: Vec<bool> = if defer_direct_prefills {
        vec![false; launch_count]
    } else {
        Vec::new()
    };
    let mut decode = 0usize;
    let mut staged: i64 = spec.prefix_len as i64;
    let mut snapshot_seen = 0usize;
    #[cfg(test)]
    let mut fitted_snaps = [0usize; 2];
    let first_seq = first_sequence.max(1);

    for launch in 0..launch_count {
        let (name, pre_idx) = match &fitted {
            DualFitted::CachedShort { names, indices, .. } => {
                (names[launch], Some(indices[launch]))
            }
            DualFitted::Owned { names, .. } => (names[launch].as_str(), None),
        };
        let (contract_idx, contract) = match cache.as_deref() {
            Some(c) => {
                let idx = match pre_idx {
                    Some(idx) => idx,
                    None => c
                        .graph_index(name)
                        .with_context(|| format!("the package declares no graph named {name}"))?,
                };
                (Some(idx), &contracts[idx])
            }
            None => {
                let contract = contracts
                    .iter()
                    .find(|g| g.name == name)
                    .with_context(|| format!("the package declares no graph named {name}"))?;
                (None, contract)
            }
        };
        let decode_token = [0u32];
        let mut launch_snapshot_slot = spec.primary_slot;
        let (tokens, positions_start, consumed, sample): (&[u32], usize, i64, bool) = match contract
            .kind
        {
            kind::INIT => (&[], 0, 0, false),
            kind::RESTORE => {
                staged = spec.prefix_len as i64;
                (&[], 0, spec.prefix_len as i64, false)
            }
            kind::PREFILL | kind::TERMINAL_PREFILL | kind::SCORED_PREFILL => {
                let (start, end) =
                    fitted_windows
                        .get(launch)
                        .copied()
                        .flatten()
                        .ok_or_else(|| {
                            anyhow::anyhow!(
                                "dual-checkpoint prefill launch {name} is missing a window"
                            )
                        })?;
                let start = start.min(ids.len());
                let end = end.min(ids.len());
                anyhow::ensure!(
                    start as i64 == staged,
                    "dual-checkpoint prefill launch {name} starts at {start}, expected contiguous {staged}"
                );
                staged = end as i64;
                (&ids[start..end], start, start as i64, end == ids.len())
            }
            kind::SNAPSHOT => {
                let (primary_out, secondary_out) =
                    physical_snapshot_slots.unwrap_or((spec.primary_slot, spec.secondary_slot));
                let (slot, expected_boundary) = match snapshot_seen {
                    0 => (primary_out, spec.primary_boundary),
                    1 => (secondary_out, spec.secondary_boundary),
                    _ => anyhow::bail!(
                        "dual-checkpoint ladder staged more than two snapshot launches"
                    ),
                };
                anyhow::ensure!(
                    staged as usize == expected_boundary,
                    "dual-checkpoint snapshot #{snapshot_seen} expected consumed={expected_boundary} \
                     but staged={staged}"
                );
                #[cfg(test)]
                {
                    fitted_snaps[snapshot_seen] = launch;
                }
                snapshot_seen += 1;
                launch_snapshot_slot = slot;
                (ids, 0, expected_boundary as i64, false)
            }
            kind::DECODE | kind::SPECULATIVE => {
                let at = prompt_len + decode;
                (&decode_token[..], at, at as i64, true)
            }
            other => {
                anyhow::bail!(
                    "graph {name} has operation {other}, which the dual-checkpoint ladder does not place"
                )
            }
        };

        let elide_this_prompt = cache.is_some()
            && elide_neutral_prompt_histogram
            && matches!(contract.kind, kind::INIT | kind::RESTORE)
            && !sampling.has_active_penalties();
        let ctx = StageCtx {
            lanes: &[],
            compact_request_rows: false,
            padded_submission_rows: false,
            slot: placement.slot,
            generation: resume.map_or(1, |r| r.generation),
            seq: first_seq + launch as i64,
            tokens,
            prompt: if elide_this_prompt { &[] } else { ids },
            positions_start,
            consumed,
            snapshot_consumed: consumed,
            pending: -1,
            pages: &pages,
            state_slot: placement.state_slot,
            execution_rows: placement.execution_rows.max(1),
            snapshot_slot: launch_snapshot_slot,
            prefix_slot: resume.map_or(1, |r| r.prefix_slot),
            concurrency: plan.concurrency.max(1),
            cache: Some(&model.cache),
            image: None,
            images: &[],
            feature_slot: -1,
            feature_offset: 0,
            image_token,
            audio: None,
            audio_feature_slot: placement.audio_feature_slot,
            audio_feature_offset: 0,
            audio_token,
            sampling,
            max_new_tokens: budget,
            eos_ids: &frontend.eos_token_ids,
            eos_count,
            sample,
            grammar: None,
        };
        if defer_direct_prefills
            && launch > 0
            && matches!(contract.kind, kind::PREFILL | kind::TERMINAL_PREFILL)
        {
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
                        deferred_launches[launch] = true;
                        continue;
                    }
                }
            }
        }
        if defer_direct_prefills
            && matches!(contract.kind, kind::INIT | kind::RESTORE | kind::SNAPSHOT)
        {
            if let Some(c) = cache.as_deref_mut() {
                let entry = c.get_or_compile_by_idx(
                    pkg,
                    plan,
                    contract_idx.expect("cached path sets contract_idx"),
                );
                let local = entry.compiled.plan_local_state(contract, plan, &ctx);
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
                    boundary: (contract.kind == kind::SNAPSHOT).then_some(consumed.max(0) as usize),
                });
                local_launches.push(launch, local.writes);
                deferred_launches[launch] = true;
                continue;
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
                    super::plan::plan_local_state_as_planned(
                        &entry.compiled,
                        contract,
                        plan,
                        &ctx,
                        launch,
                    )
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
        writes.extend(planned.writes);
        if contract.kind == kind::DECODE {
            decode += 1;
        }
    }
    anyhow::ensure!(
        snapshot_seen == 2,
        "dual-checkpoint ladder expected exactly 2 snapshot launches, staged {snapshot_seen}"
    );
    anyhow::ensure!(
        staged as usize == prompt_len,
        "dual-checkpoint ladder staged {staged} tokens, expected full prompt {prompt_len}"
    );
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
    Ok(StagedDualCheckpoint {
        frame: Frame {
            writes,
            host: Vec::new(),
            launch_streams: vec![None; reports.len() + 1],
            launches: reports.len(),
            unresolved: Vec::new(),
        },
        local_launches,
        reports,
        #[cfg(test)]
        snapshot_launches: (fitted_snaps[0], fitted_snaps[1]),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ember_core::contract::ContractInput;
    use ember_core::plan::BufferBinding;
    use ember_core::stage::Sampling;
    use ember_core::stage_contract::indexing;

    fn terminal_export_pkg() -> PackageContracts {
        PackageContracts {
            path: "dual-checkpoint-terminal.safetensors".into(),
            model: terminal_39dbfb93_contract(),
            frontend: Default::default(),
            max_sequence_tokens: 32_768,
            serving_page_tokens: 128,
            serving_concurrency: 32,
            serving_model_id: String::new(),
            serving_snapshots: 64,
            prefill_chunk_size: 8192,
        }
    }

    fn staging_pkg_and_plan() -> (PackageContracts, LoadPlan) {
        let mut pkg = terminal_export_pkg();
        // Attach real snapshot + prefill contract inputs so `ember_core::plan_graph`
        // writes actual device payloads for `snapshot_state_row`,
        // `snapshot_consumed_tokens`, `live_state_row`, `consumed_tokens`, and
        // `token_ids`.
        for graph in &mut pkg.model.graphs {
            match graph.kind {
                kind::SNAPSHOT => {
                    graph.inputs = vec![
                        ContractInput {
                            name: "live_state_row".into(),
                            source: 16,
                            indexing: indexing::SUBMISSION_ROW,
                            value_offset: 0,
                            padding: 0,
                            tensor: None,
                        },
                        ContractInput {
                            name: "snapshot_state_row".into(),
                            source: 18,
                            indexing: indexing::SUBMISSION_ROW,
                            value_offset: 0,
                            padding: 0,
                            tensor: None,
                        },
                        ContractInput {
                            name: "snapshot_consumed_tokens".into(),
                            source: 20,
                            indexing: indexing::SUBMISSION_ROW,
                            value_offset: 0,
                            padding: 0,
                            tensor: None,
                        },
                    ];
                }
                kind::PREFILL | kind::TERMINAL_PREFILL => {
                    graph.inputs = vec![
                        ContractInput {
                            name: "token_ids".into(),
                            source: 7,
                            indexing: indexing::PACKED_TOKEN,
                            value_offset: 0,
                            padding: 0,
                            tensor: None,
                        },
                        ContractInput {
                            name: "consumed_tokens".into(),
                            source: 19,
                            indexing: indexing::SUBMISSION_ROW,
                            value_offset: 0,
                            padding: 0,
                            tensor: None,
                        },
                    ];
                }
                _ => {}
            }
        }
        let buf = |name: &str, len: u64, offset: u64| BufferBinding {
            name: name.into(),
            capacity: len * 8,
            dtype: "int64".into(),
            shape: vec![len],
            device: Some("device-0".into()),
            offset: Some(offset),
            arena_selector: None,
        };
        let plan = LoadPlan {
            reservations: Vec::new(),
            allocations: vec![ember_core::plan::Allocation {
                name: "device-0".into(),
                va: 0x1000_0000,
                size: 1 << 24,
                declared: 1 << 24,
                storage: String::new(),
                extents: 0,
                stored: 0,
                arena: 0,
                memory: ember_core::manifest::Memory::Device,
            }],
            model_bytes: 0,
            stored_bytes: 0,
            modules: 0,
            kernels: 0,
            graphs: 0,
            concurrency: 1,
            state_pool_bytes: 0,
            scheduler_buffers: 0,
            buffers: vec![
                buf("token_ids", 8192, 0),
                buf("live_state_row", 1, 0x1_0000),
                buf("snapshot_state_row", 1, 0x1_1000),
                buf("snapshot_consumed_tokens", 1, 0x1_2000),
                buf("consumed_tokens", 1, 0x1_3000),
                buf("request_pending_token", 1, 0x1_4000),
            ],
            violations: Vec::new(),
            notes: Vec::new(),
        };
        (pkg, plan)
    }

    fn staged_i64(frame: &Frame, launch: usize, buffer: &str) -> i64 {
        let write = frame
            .block(launch)
            .into_iter()
            .find(|w| w.buffer == buffer)
            .unwrap_or_else(|| panic!("launch {launch} missing write to {buffer}"));
        let bytes = write
            .data
            .as_deref()
            .unwrap_or_else(|| panic!("launch {launch} {buffer} missing payload"));
        i64::from_le_bytes(bytes[..8].try_into().expect("8-byte int64"))
    }

    #[test]
    fn spec_validation_rejects_aliased_or_unordered_slots_and_boundaries() {
        let valid = DualCheckpointSpec {
            prefix_len: 0,
            primary_boundary: 512,
            primary_slot: 10,
            secondary_boundary: 896,
            secondary_slot: 11,
        };
        valid.validate(1024, 1, None).expect("valid cold spec");

        // Primary must strictly exceed prefix_len.
        assert!(DualCheckpointSpec {
            prefix_len: 512,
            primary_boundary: 512,
            ..valid
        }
        .validate(1024, 1, Some(9))
        .is_err());

        // Secondary must strictly exceed primary.
        assert!(DualCheckpointSpec {
            secondary_boundary: 512,
            ..valid
        }
        .validate(1024, 1, None)
        .is_err());

        // Secondary cannot exceed prompt_len.
        assert!(DualCheckpointSpec {
            secondary_boundary: 1025,
            ..valid
        }
        .validate(1024, 1, None)
        .is_err());

        // Primary and secondary slots must be distinct.
        assert!(DualCheckpointSpec {
            secondary_slot: 10,
            ..valid
        }
        .validate(1024, 1, None)
        .is_err());

        // Neither slot may alias live state_slot.
        assert!(DualCheckpointSpec {
            primary_slot: 1,
            ..valid
        }
        .validate(1024, 1, None)
        .is_err());
        assert!(DualCheckpointSpec {
            secondary_slot: 1,
            ..valid
        }
        .validate(1024, 1, None)
        .is_err());

        // Warm admission: neither slot may alias restored prefix_slot.
        let warm = DualCheckpointSpec {
            prefix_len: 256,
            primary_boundary: 512,
            primary_slot: 10,
            secondary_boundary: 896,
            secondary_slot: 11,
        };
        warm.validate(1024, 1, Some(9)).expect("valid warm spec");
        assert!(warm.validate(1024, 1, Some(10)).is_err());
        assert!(warm.validate(1024, 1, Some(11)).is_err());

        // Negative slots are refused.
        assert!(DualCheckpointSpec {
            primary_slot: -1,
            ..valid
        }
        .validate(1024, 1, None)
        .is_err());
    }

    #[test]
    fn dense_and_mtp_ladders_cover_prompt_exactly_once_with_cached_parity() {
        let (pkg, plan) = staging_pkg_and_plan();
        let mut cache = CompiledContractCache::default();
        cache.ensure_ready(&pkg, &plan);

        let cases = [
            // Cold, interior secondary (e.g. thinking-mode replay anchor < prompt_len).
            (
                1024usize,
                DualCheckpointSpec {
                    prefix_len: 0,
                    primary_boundary: 512,
                    primary_slot: 10,
                    secondary_boundary: 896,
                    secondary_slot: 11,
                },
                true,
            ),
            // Cold, exact-end secondary (secondary == prompt_len).
            (
                1024usize,
                DualCheckpointSpec {
                    prefix_len: 0,
                    primary_boundary: 512,
                    primary_slot: 10,
                    secondary_boundary: 1024,
                    secondary_slot: 11,
                },
                false,
            ),
            // Warm restore from 256 -> primary 768 -> secondary 1152 -> closing 1200.
            (
                1200usize,
                DualCheckpointSpec {
                    prefix_len: 256,
                    primary_boundary: 768,
                    primary_slot: 12,
                    secondary_boundary: 1152,
                    secondary_slot: 13,
                },
                true,
            ),
        ];

        with_prefill_chunk_cap(Some(512), || {
            for (prompt_len, spec, expect_close) in cases {
                let dense =
                    dual_checkpoint_dense_ladder(&pkg, prompt_len, 4, spec).expect("dense ladder");
                let dense_cached = dual_checkpoint_dense_ladder_cached(&cache, prompt_len, 4, spec)
                    .expect("cached dense ladder");
                assert_eq!(dense, dense_cached);
                assert_eq!(dense.total_prefill_tokens(), prompt_len - spec.prefix_len);
                assert_eq!(dense.closes_after_secondary_snapshot(&pkg), expect_close);
                assert_eq!(
                    dense.names[0],
                    if spec.prefix_len > 0 {
                        "restore1"
                    } else {
                        "init1"
                    }
                );
                assert_eq!(dense.names[dense.snapshot_launches.0], "snapshot1");
                assert_eq!(dense.names[dense.snapshot_launches.1], "snapshot1");
                assert_eq!(
                    dense
                        .names
                        .iter()
                        .filter(|n| n.starts_with("snapshot"))
                        .count(),
                    2
                );
                assert_eq!(
                    dense
                        .names
                        .iter()
                        .filter(|n| n.starts_with("decode"))
                        .count(),
                    3
                );

                let mtp =
                    dual_checkpoint_mtp_prefill_ladder(&pkg, prompt_len, spec).expect("mtp ladder");
                let mtp_cached =
                    dual_checkpoint_mtp_prefill_ladder_cached(&cache, &pkg, prompt_len, spec)
                        .expect("cached mtp ladder");
                assert_eq!(mtp, mtp_cached);
                assert_eq!(mtp.total_prefill_tokens(), prompt_len - spec.prefix_len);
                assert_eq!(mtp.closes_after_secondary_snapshot(&pkg), expect_close);
                assert_eq!(
                    mtp.names
                        .iter()
                        .filter(|n| n.starts_with("snapshot"))
                        .count(),
                    2
                );
                assert_eq!(
                    mtp.names.iter().filter(|n| n.starts_with("decode")).count(),
                    0
                );

                // Every prefill window must tile [prefix_len, prompt_len) with zero gap/overlap.
                let mut cursor = spec.prefix_len;
                for (idx, w) in mtp.windows.iter().enumerate() {
                    if let Some((start, end)) = *w {
                        assert_eq!(start, cursor, "contiguous window at launch {idx}");
                        cursor = end;
                    } else if idx == mtp.snapshot_launches.0 {
                        assert_eq!(cursor, spec.primary_boundary);
                    } else if idx == mtp.snapshot_launches.1 {
                        assert_eq!(cursor, spec.secondary_boundary);
                    }
                }
                assert_eq!(cursor, prompt_len);
            }
        });
    }

    #[test]
    fn staged_frame_routes_snapshots_to_distinct_device_slots_and_closes_terminal_segments() {
        let (pkg, plan) = staging_pkg_and_plan();
        // Multi-chunk segments before BOTH snapshots (`0..2048` and `2048..3584`)
        // plus an interior closing segment `3584..3712` so terminal deferral
        // exercises both pre-snapshot segments on the real terminal export!
        let prompt_len = 3712usize;
        let ids: Vec<u32> = (0..prompt_len as u32).map(|i| 100 + (i % 500)).collect();
        let spec = DualCheckpointSpec {
            prefix_len: 0,
            primary_boundary: 2048,
            primary_slot: 14,
            secondary_boundary: 3584,
            secondary_slot: 19,
        };
        let ladder = with_prefill_chunk_cap(Some(1024), || {
            dual_checkpoint_mtp_prefill_ladder(&pkg, prompt_len, spec)
        })
        .expect("mtp dual-checkpoint ladder");

        let placement = Placement {
            slot: 0,
            state_slot: 1,
            execution_rows: 1,
            page_base: 0,
            pages: &[],
            backed_pages: Some(64),
            feature_slot: 0,
            audio_feature_slot: 0,
            eos_count: None,
        };
        let uncached = with_prefill_chunk_cap(Some(1024), || {
            stage_dual_checkpoint_ladder(
                &pkg,
                &plan,
                &ladder,
                &ids,
                None,
                16,
                &Sampling::default(),
                placement.clone(),
                spec,
                1,
            )
        })
        .expect("uncached dual-checkpoint stage");

        let mut cache = CompiledContractCache::default();
        let compiled = with_prefill_chunk_cap(Some(1024), || {
            stage_dual_checkpoint_ladder_compiled(
                &mut cache,
                &pkg,
                &plan,
                &ladder,
                &ids,
                None,
                16,
                &Sampling::default(),
                placement,
                spec,
                1,
            )
        })
        .expect("compiled dual-checkpoint stage");

        // Uncached and compiled frames must stage identical launch counts,
        // snapshot slots, and buffer payloads.
        assert_eq!(uncached.snapshot_launches, compiled.snapshot_launches);
        assert_eq!(uncached.reports.len(), compiled.reports.len());
        assert_eq!(uncached.frame.writes.len(), compiled.frame.writes.len());
        for (a, b) in uncached.frame.writes.iter().zip(&compiled.frame.writes) {
            assert_eq!(a.launch, b.launch);
            assert_eq!(a.buffer, b.buffer);
            assert_eq!(a.offset, b.offset);
            assert_eq!(a.data, b.data);
        }

        let (snap0, snap1) = uncached.snapshot_launches;
        assert_eq!(uncached.reports[snap0].graph, "snapshot1");
        assert_eq!(uncached.reports[snap0].boundary, Some(2048));
        assert_eq!(
            staged_i64(&uncached.frame, snap0, "snapshot_state_row"),
            spec.primary_slot
        );
        assert_eq!(
            staged_i64(&uncached.frame, snap0, "snapshot_consumed_tokens"),
            2048
        );
        assert_eq!(staged_i64(&uncached.frame, snap0, "live_state_row"), 1);

        assert_eq!(uncached.reports[snap1].graph, "snapshot1");
        assert_eq!(uncached.reports[snap1].boundary, Some(3584));
        assert_eq!(
            staged_i64(&uncached.frame, snap1, "snapshot_state_row"),
            spec.secondary_slot
        );
        assert_eq!(
            staged_i64(&uncached.frame, snap1, "snapshot_consumed_tokens"),
            3584
        );
        assert_eq!(staged_i64(&uncached.frame, snap1, "live_state_row"), 1);

        // Both multi-chunk pre-snapshot segments must close with a complete
        // `terminal_prefill*` launch so sliding-window + recurrent state are
        // complete when each snapshot runs!
        assert!(
            uncached.reports[snap0 - 1]
                .graph
                .starts_with("terminal_prefill"),
            "segment 1 before primary snapshot must close with terminal_prefill, got {}",
            uncached.reports[snap0 - 1].graph
        );
        assert!(
            uncached.reports[snap1 - 1]
                .graph
                .starts_with("terminal_prefill"),
            "segment 2 before secondary snapshot must close with terminal_prefill, got {}",
            uncached.reports[snap1 - 1].graph
        );

        // Exactly one launch samples token 0 (the final prefill ending at prompt_len)
        // and receives the -1 pending sentinel.
        let sampling_launches: Vec<usize> = uncached
            .reports
            .iter()
            .enumerate()
            .filter_map(|(i, r)| r.sample.then_some(i))
            .collect();
        assert_eq!(sampling_launches, vec![uncached.reports.len() - 1]);
        assert_eq!(
            staged_i64(
                &uncached.frame,
                sampling_launches[0],
                "request_pending_token"
            ),
            -1
        );
    }

    #[test]
    fn stage_dual_checkpoint_serving_elides_neutral_prompt_histogram_on_init_and_restore() {
        let (mut pkg, mut plan) = staging_pkg_and_plan();
        const HIST_VOCAB: u64 = 128;
        const HIST_BYTES: usize = (HIST_VOCAB * 4) as usize;
        for graph in &mut pkg.model.graphs {
            if matches!(graph.kind, kind::INIT | kind::RESTORE) {
                graph.inputs.push(ContractInput {
                    name: "admission_histogram".into(),
                    source: 28,
                    indexing: indexing::ACTIVE_ROW,
                    value_offset: 0,
                    padding: 0,
                    tensor: None,
                });
            }
        }
        plan.buffers.push(BufferBinding {
            name: "admission_histogram".into(),
            capacity: HIST_BYTES as u64,
            dtype: "int32".into(),
            shape: vec![1, HIST_VOCAB],
            device: Some("device-0".into()),
            offset: Some(0x2_0000),
            arena_selector: None,
        });

        let ids: Vec<u32> = (0..3840).map(|i| (i % 64) as u32).collect();
        let pages: Vec<i32> = (0..64).collect();
        let placement = Placement {
            slot: 0,
            state_slot: 1,
            execution_rows: 1,
            page_base: 0,
            pages: &pages,
            backed_pages: Some(64),
            feature_slot: 0,
            audio_feature_slot: 0,
            eos_count: None,
        };

        let cases = [
            (
                "cold init1",
                DualCheckpointSpec {
                    prefix_len: 0,
                    primary_boundary: 2048,
                    primary_slot: 10,
                    secondary_boundary: 3584,
                    secondary_slot: 11,
                },
                None,
            ),
            (
                "warm restore1",
                DualCheckpointSpec {
                    prefix_len: 512,
                    primary_boundary: 2048,
                    primary_slot: 10,
                    secondary_boundary: 3584,
                    secondary_slot: 11,
                },
                Some(Resume {
                    prefix_len: 512,
                    prefix_slot: 9,
                    snapshot_slot: 10,
                    page_base: 0,
                    generation: 2,
                }),
            ),
        ];

        let mut cache = CompiledContractCache::default();
        for (label, spec, resume) in cases {
            let ladder = with_prefill_chunk_cap(Some(1024), || {
                dual_checkpoint_mtp_prefill_ladder(&pkg, ids.len(), spec)
            })
            .expect("dual-checkpoint ladder");
            let neutral = Sampling::default();

            let baseline = with_prefill_chunk_cap(Some(1024), || {
                stage_dual_checkpoint_ladder_compiled_with_slots(
                    &mut cache,
                    &pkg,
                    &plan,
                    &ladder,
                    &ids,
                    resume,
                    16,
                    &neutral,
                    placement.clone(),
                    spec,
                    1,
                    None,
                )
            })
            .expect("baseline dual-checkpoint");

            // 1. Neutral penalties + elide=true -> symbolic zero-fill (`data: None`)
            //    on launch 0's `admission_histogram`, all other writes bit-identical.
            let elided = with_prefill_chunk_cap(Some(1024), || {
                stage_dual_checkpoint_ladder_compiled_serving_with_slots(
                    &mut cache,
                    &pkg,
                    &plan,
                    &ladder,
                    &ids,
                    resume,
                    16,
                    &neutral,
                    placement.clone(),
                    spec,
                    1,
                    None,
                    true,
                )
            })
            .expect("elided dual-checkpoint");
            assert_eq!(elided.reports.len(), baseline.reports.len(), "{label}");
            assert_eq!(
                elided.frame.writes.len(),
                baseline.frame.writes.len(),
                "{label}"
            );
            let mut saw_elided_hist = false;
            for (wb, we) in baseline.frame.writes.iter().zip(&elided.frame.writes) {
                assert_eq!(
                    (wb.launch, wb.buffer.as_str(), wb.offset, wb.len),
                    (we.launch, we.buffer.as_str(), we.offset, we.len),
                    "{label}: write header mismatch"
                );
                if wb.launch == 0 && wb.buffer == "admission_histogram" {
                    assert!(
                        wb.data.is_some(),
                        "{label}: baseline must materialize histogram"
                    );
                    assert!(
                        we.data.is_none(),
                        "{label}: serving elision must emit symbolic zero-fill (data: None)"
                    );
                    assert_eq!(we.len, HIST_BYTES);
                    saw_elided_hist = true;
                } else {
                    assert_eq!(wb.data, we.data, "{label}: non-histogram payload mismatch");
                }
            }
            assert!(
                saw_elided_hist,
                "{label}: launch 0 must include admission_histogram"
            );

            // 2. Neutral penalties + elide=false (--deterministic) -> 100% bit-identical.
            let det = with_prefill_chunk_cap(Some(1024), || {
                stage_dual_checkpoint_ladder_compiled_serving_with_slots(
                    &mut cache,
                    &pkg,
                    &plan,
                    &ladder,
                    &ids,
                    resume,
                    16,
                    &neutral,
                    placement.clone(),
                    spec,
                    1,
                    None,
                    false,
                )
            })
            .expect("deterministic dual-checkpoint");
            for (wb, wd) in baseline.frame.writes.iter().zip(&det.frame.writes) {
                assert_eq!(
                    (wb.launch, wb.buffer.as_str(), wb.offset, wb.len, &wb.data),
                    (wd.launch, wd.buffer.as_str(), wd.offset, wd.len, &wd.data),
                    "{label}: deterministic path must match baseline bit-for-bit"
                );
            }

            // 3. Active penalties + elide=true -> materializes full prompt histogram.
            for penalized in [
                Sampling {
                    repeat_penalty: 1.15,
                    ..Sampling::default()
                },
                Sampling {
                    frequency_penalty: 0.25,
                    ..Sampling::default()
                },
                Sampling {
                    presence_penalty: 0.4,
                    ..Sampling::default()
                },
            ] {
                let want = with_prefill_chunk_cap(Some(1024), || {
                    stage_dual_checkpoint_ladder_compiled_with_slots(
                        &mut cache,
                        &pkg,
                        &plan,
                        &ladder,
                        &ids,
                        resume,
                        16,
                        &penalized,
                        placement.clone(),
                        spec,
                        1,
                        None,
                    )
                })
                .expect("penalized baseline");
                let got = with_prefill_chunk_cap(Some(1024), || {
                    stage_dual_checkpoint_ladder_compiled_serving_with_slots(
                        &mut cache,
                        &pkg,
                        &plan,
                        &ladder,
                        &ids,
                        resume,
                        16,
                        &penalized,
                        placement.clone(),
                        spec,
                        1,
                        None,
                        true,
                    )
                })
                .expect("penalized serving");
                let hist = got
                    .frame
                    .writes
                    .iter()
                    .find(|w| w.launch == 0 && w.buffer == "admission_histogram")
                    .expect("penalized histogram write");
                assert!(
                    hist.data
                        .as_deref()
                        .is_some_and(|b| b.iter().any(|&x| x != 0)),
                    "{label}: active penalty must materialize non-zero prompt counts"
                );
                for (wb, wg) in want.frame.writes.iter().zip(&got.frame.writes) {
                    assert_eq!(
                        (wb.launch, wb.buffer.as_str(), wb.offset, wb.len, &wb.data),
                        (wg.launch, wg.buffer.as_str(), wg.offset, wg.len, &wg.data),
                        "{label}: active penalty must match baseline bit-for-bit"
                    );
                }
            }
        }
    }

    #[test]
    fn stage_dual_checkpoint_serving_deferred_matches_eager_reports_and_replays_bit_exact() {
        let (pkg, plan) = staging_pkg_and_plan();
        let ids: Vec<u32> = (0..3840).map(|i| (i % 64) as u32).collect();
        let pages: Vec<i32> = (0..64).collect();
        let neutral = Sampling::default();
        let eos = pkg.frontend.eos_token_ids.clone();
        let placement = Placement {
            slot: 0,
            state_slot: 1,
            execution_rows: 1,
            page_base: 0,
            pages: &pages,
            backed_pages: Some(64),
            feature_slot: 0,
            audio_feature_slot: 0,
            eos_count: None,
        };

        for (label, resume, spec) in [
            (
                "init_cold",
                None,
                DualCheckpointSpec {
                    prefix_len: 0,
                    primary_boundary: 2048,
                    secondary_boundary: 3584,
                    primary_slot: 10,
                    secondary_slot: 11,
                },
            ),
            (
                "restore_warm",
                Some(Resume {
                    prefix_slot: 9,
                    prefix_len: 512,
                    snapshot_slot: 10,
                    generation: 2,
                    page_base: 0,
                }),
                DualCheckpointSpec {
                    prefix_len: 512,
                    primary_boundary: 2048,
                    secondary_boundary: 3584,
                    primary_slot: 10,
                    secondary_slot: 11,
                },
            ),
        ] {
            let mut cache = CompiledContractCache::default();
            let ladder = with_prefill_chunk_cap(Some(1024), || {
                dual_checkpoint_mtp_prefill_ladder(&pkg, ids.len(), spec)
            })
            .expect("plan dual-checkpoint ladder");
            let eager = with_prefill_chunk_cap(Some(1024), || {
                stage_dual_checkpoint_ladder_compiled_serving_with_slots(
                    &mut cache,
                    &pkg,
                    &plan,
                    &ladder,
                    &ids,
                    resume,
                    16,
                    &neutral,
                    placement.clone(),
                    spec,
                    1,
                    None,
                    true,
                )
            })
            .expect("eager dual-checkpoint");
            let deferred = with_prefill_chunk_cap(Some(1024), || {
                stage_dual_checkpoint_ladder_compiled_serving_deferred_with_slots(
                    &mut cache,
                    &pkg,
                    &plan,
                    &ladder,
                    &ids,
                    resume,
                    16,
                    &neutral,
                    placement.clone(),
                    spec,
                    1,
                    None,
                    true,
                )
            })
            .expect("deferred dual-checkpoint");

            assert_eq!(deferred.reports.len(), eager.reports.len());
            let mut deferred_prefills = 0usize;
            for (k, (ea, da)) in eager.reports.iter().zip(&deferred.reports).enumerate() {
                assert_eq!(
                    (
                        &ea.graph,
                        ea.bytes,
                        &ea.skipped,
                        ea.sample,
                        ea.pending_input,
                        ea.prompt_start,
                        ea.prompt_end,
                        ea.frame,
                        ea.sequence,
                        ea.boundary,
                    ),
                    (
                        &da.graph,
                        da.bytes,
                        &da.skipped,
                        da.sample,
                        da.pending_input,
                        da.prompt_start,
                        da.prompt_end,
                        da.frame,
                        da.sequence,
                        da.boundary,
                    ),
                    "{label}[{k}]: report mismatch"
                );
                let is_prefill = pkg.model.graphs.iter().any(|g| {
                    g.name == da.graph && matches!(g.kind, kind::PREFILL | kind::TERMINAL_PREFILL)
                });
                let eager_w: Vec<_> = eager
                    .frame
                    .writes
                    .iter()
                    .filter(|w| w.launch == k)
                    .collect();
                let def_w: Vec<_> = deferred
                    .frame
                    .writes
                    .iter()
                    .filter(|w| w.launch == k)
                    .collect();
                if k > 0 && is_prefill {
                    deferred_prefills += 1;
                    assert_eq!(
                        def_w.len(),
                        0,
                        "{label}[{k}] ({}) must emit 0 FrameWrites at admission",
                        da.graph
                    );
                    let lane = crate::contract_stage::PrefillBatchLaneRef {
                        slot: placement.slot,
                        state_slot: placement.state_slot,
                        generation: resume.map_or(1, |r| r.generation),
                        tokens: &ids[da.prompt_start..da.prompt_end],
                        consumed: da.prompt_start as i64,
                        pages: &pages,
                        sampling: &neutral,
                        budget: 16,
                        eos_count: eos.len(),
                        sample: da.sample,
                    };
                    let (replayed, rep) = crate::contract_stage::prefill_single_rung_compiled(
                        &mut cache,
                        &pkg,
                        &plan,
                        &da.graph,
                        &lane,
                        &ids,
                        &eos,
                        da.sequence,
                        placement.execution_rows,
                    )
                    .expect("replay deferred dual-checkpoint prefill rung");
                    assert_eq!(rep.bytes, da.bytes);
                    assert_eq!(replayed.writes.len(), eager_w.len());
                    for (wa, wb) in eager_w.iter().zip(&replayed.writes) {
                        assert_eq!(
                            (wa.buffer.as_str(), wa.offset, wa.len, &wa.data, wa.addr),
                            (wb.buffer.as_str(), wb.offset, wb.len, &wb.data, wb.addr),
                            "{label}[{k}]: replayed write {} diverged",
                            wa.buffer
                        );
                    }
                } else {
                    assert_eq!(
                        def_w.len(),
                        0,
                        "{label}[{k}] ({}) local-state rung must stay zero-materialization in local_launches",
                        da.graph
                    );
                    let local_w = deferred
                        .local_launches
                        .get(k)
                        .unwrap_or_else(|| panic!("{label}[{k}]: missing local_launches entry"));
                    let mat_w: Vec<_> = local_w
                        .iter()
                        .map(|w| super::deferred_local::materialize_local_write(k, w))
                        .collect();
                    assert_eq!(mat_w.len(), eager_w.len());
                    for (wa, wb) in eager_w.iter().zip(mat_w.iter()) {
                        assert_eq!(
                            (wa.buffer.as_str(), wa.offset, wa.len, &wa.data, wa.addr),
                            (wb.buffer.as_str(), wb.offset, wb.len, &wb.data, wb.addr),
                            "{label}[{k}]: local-state write {} diverged",
                            wa.buffer
                        );
                    }
                }
            }
            assert!(
                deferred.frame.writes.is_empty(),
                "{label}: dual-checkpoint deferred ladder must emit 0 FrameWrites (got {})",
                deferred.frame.writes.len()
            );
            assert!(
                deferred_prefills >= 2,
                "{label}: expected at least 2 deferred prefill rungs, got {deferred_prefills}"
            );
        }
    }
}
