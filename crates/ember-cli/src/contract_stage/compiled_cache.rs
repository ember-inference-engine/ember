//! Pre-compiled contract staging cache for request ladders, packed prefill
//! cohorts, batched exact-resume launches, and single-rung prefill upcasts.
//!
//! Building a multi-rung DSV4.1 request ladder (`ladder_with_audio_and_grammar`)
//! or staging a multi-lane packed prefill / resume cohort previously rebuilt
//! `TerminalIndex`, `BufferCapacityIndex`, and `graphs_by_name` maps per call
//! and ran uncompiled `ember_core::plan_graph` + linear `plan.buffers` scans
//! (`token_ids`, `request_pending_token`, `completion_records`) on every rung.
//!
//! [`CompiledContractCache`] caches all `(pkg, plan)`-invariant metadata once
//! per boot (guarded by a structural fingerprint so test overrides auto-reset)
//! and lazily compiles each launched [`ember_core::GraphContract`] into a
//! [`ember_core::stage_contract::CompiledGraphStage`] on first use.

use std::collections::HashMap;

use anyhow::{Context, Result};
use ember_core::stage_contract::CompiledGraphStage;
use ember_core::{GraphContract, LoadPlan};

use super::{
    capacity_of, consumes_pending_page, has_shared_sampling_input, kind, smallest_decode,
    smallest_twin, smallest_twin_where, BufferCapacityIndex, FxBuildHasher, PackageContracts,
    TerminalIndex,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CacheFingerprint {
    model_ptr: usize,
    graphs_ptr: usize,
    graphs_len: usize,
    page_tables_ptr: usize,
    page_tables_len: usize,
    plan_ptr: usize,
    bufs_ptr: usize,
    bufs_len: usize,
    allocs_ptr: usize,
    allocs_len: usize,
    first_alloc_va: u64,
    first_alloc_size: u64,
    last_alloc_va: u64,
    concurrency: u64,
    image_token: u32,
}

#[inline]
fn cache_fingerprint(pkg: &PackageContracts, plan: &LoadPlan) -> CacheFingerprint {
    let first_alloc = plan.allocations.first();
    let last_alloc = plan.allocations.last();
    let image_token = pkg
        .frontend
        .image
        .and_then(|i| i.image_token_id)
        .or(pkg.model.frontend.image_token.map(|t| t as u32))
        .unwrap_or(ember_core::stage::IMAGE_TOKEN);
    CacheFingerprint {
        model_ptr: std::ptr::from_ref(&pkg.model) as usize,
        graphs_ptr: pkg.model.graphs.as_ptr() as usize,
        graphs_len: pkg.model.graphs.len(),
        page_tables_ptr: pkg.model.cache.page_tables.as_ptr() as usize,
        page_tables_len: pkg.model.cache.page_tables.len(),
        plan_ptr: std::ptr::from_ref(plan) as usize,
        bufs_ptr: plan.buffers.as_ptr() as usize,
        bufs_len: plan.buffers.len(),
        allocs_ptr: plan.allocations.as_ptr() as usize,
        allocs_len: plan.allocations.len(),
        first_alloc_va: first_alloc.map_or(0, |a| a.va),
        first_alloc_size: first_alloc.map_or(0, |a| a.size),
        last_alloc_va: last_alloc.map_or(0, |a| a.va),
        concurrency: plan.concurrency,
        image_token,
    }
}

/// Pre-compiled staging table and contract flags for one declared graph.
#[derive(Debug)]
pub(crate) struct CompiledGraphEntry {
    pub(crate) contract_idx: usize,
    pub(crate) compiled: CompiledGraphStage,
    pub(crate) has_shared_sampling: bool,
    pub(crate) consumes_pending: bool,
}

/// Pre-sorted `(encoder, terminal)` candidate lists for terminal-prefill
/// deferral (indexed by `usize::from(no_mtp)`).
pub(crate) type OwnedVariantCands = (Vec<(usize, String)>, Vec<(usize, String)>);

/// Pre-indexed metadata derived once from `(PackageContracts, LoadPlan)`.
#[derive(Debug, Default)]
pub(crate) struct CompiledContractCache {
    fingerprint: Option<CacheFingerprint>,
    completion_frames: i64,
    token_ids_capacity: u64,
    pending_token_capacity: Option<u64>,
    image_token: u32,
    graph_index: HashMap<String, usize, FxBuildHasher>,
    prefill_caps: Vec<Option<usize>>,
    buckets_text: Vec<(usize, String)>,
    buckets_media: Vec<(usize, String)>,
    has_terminals: bool,
    variant_cands: [OwnedVariantCands; 2],
    init_graph: Option<String>,
    snapshot_graph: Option<String>,
    restore_graph: Option<String>,
    resume_graph: Option<String>,
    speculative_graph: Option<String>,
    decode_graph: Option<String>,
    named_prefill_buckets_serial: Vec<(usize, String)>,
    named_prefill_buckets_piped: Vec<(usize, String)>,
    compiled_graphs: Vec<Option<Box<CompiledGraphEntry>>>,
}

impl CompiledContractCache {
    /// Ensure all static `(pkg, plan)` indices match the current package and
    /// load plan, rebuilding only on first use or when a test swaps `pkg`/`plan`.
    pub(crate) fn ensure_ready(&mut self, pkg: &PackageContracts, plan: &LoadPlan) {
        let fp = cache_fingerprint(pkg, plan);
        if self.fingerprint == Some(fp) {
            return;
        }
        self.rebuild(pkg, plan, fp);
    }

    fn rebuild(&mut self, pkg: &PackageContracts, plan: &LoadPlan, fp: CacheFingerprint) {
        let model = &pkg.model;
        let frontend = &pkg.frontend;
        let graphs = &model.graphs;

        self.completion_frames = plan
            .buffers
            .iter()
            .find(|b| b.name == "completion_records")
            .and_then(|b| ember_core::completion::RecordLayout::from_shape(&b.shape))
            .map_or(1, |layout| layout.frames())
            .max(1) as i64;
        self.token_ids_capacity = plan
            .buffers
            .iter()
            .find(|b| b.name == "token_ids")
            .map_or(0, |b| b.capacity / 8);
        self.pending_token_capacity = plan
            .buffers
            .iter()
            .find(|b| b.name == "request_pending_token")
            .map(|b| b.capacity);
        self.image_token = frontend
            .image
            .and_then(|i| i.image_token_id)
            .or(model.frontend.image_token.map(|t| t as u32))
            .unwrap_or(ember_core::stage::IMAGE_TOKEN);

        self.graph_index.clear();
        self.graph_index.reserve(graphs.len());
        for (idx, g) in graphs.iter().enumerate() {
            self.graph_index.entry(g.name.clone()).or_insert(idx);
        }

        let buf_caps = BufferCapacityIndex::new(plan);
        let terminals = TerminalIndex::new(graphs);
        self.has_terminals = terminals.has_terminals;

        self.prefill_caps.clear();
        self.prefill_caps.reserve(graphs.len());
        self.buckets_text.clear();
        self.buckets_media.clear();
        for g in graphs {
            let cap = buf_caps.prefill_graph_capacity(g);
            self.prefill_caps.push(cap);
            if terminals.is_ladder_prefill(g) {
                if let Some(c) = cap.filter(|&c| c > 0) {
                    self.buckets_text.push((c, g.name.clone()));
                    if !crate::prefill_policy::is_piped_prefill(&g.name) {
                        self.buckets_media.push((c, g.name.clone()));
                    }
                }
            }
        }
        self.buckets_text
            .sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        self.buckets_media
            .sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        for no_mtp in [false, true] {
            let mut encoder = Vec::new();
            let mut terminal = Vec::new();
            if self.has_terminals {
                for (idx, g) in graphs.iter().enumerate() {
                    if ember_core::is_narrow_graph_name(&g.name)
                        || !kind::is_prefill(g.kind)
                        || g.name.ends_with("-no-mtp") != no_mtp
                        || crate::prefill_policy::is_piped_prefill(&g.name)
                        || crate::prefill_policy::is_coexec_prefill(&g.name)
                        || crate::prefill_policy::is_cp_prefill(&g.name)
                    {
                        continue;
                    }
                    let is_enc = g.kind == kind::PREFILL;
                    let is_term = terminals.is_ladder_prefill(g);
                    let Some(named) = capacity_of(&g.name) else {
                        continue;
                    };
                    let staged = self.prefill_caps[idx].unwrap_or(named);
                    let cap = named.min(staged);
                    if is_enc {
                        encoder.push((cap, g.name.clone()));
                    }
                    if is_term {
                        terminal.push((cap, g.name.clone()));
                    }
                }
                encoder.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                terminal.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            }
            self.variant_cands[usize::from(no_mtp)] = (encoder, terminal);
        }

        self.init_graph = smallest_twin(graphs, kind::INIT);
        self.snapshot_graph = smallest_twin(graphs, kind::SNAPSHOT);
        self.restore_graph = smallest_twin(graphs, kind::RESTORE);
        self.resume_graph = smallest_twin(graphs, kind::RESUME);
        self.speculative_graph = smallest_twin_where(graphs, kind::SPECULATIVE, |g| {
            ember_core::mtp::is_speculative_name(&g.name)
        });
        self.decode_graph = smallest_decode(model);

        let build_named_buckets = |piped_allowed: bool| -> Vec<(usize, String)> {
            let collect = |plain: bool| -> Vec<(usize, String)> {
                graphs
                    .iter()
                    .filter(|c| terminals.is_ladder_prefill(c))
                    .filter(|c| c.name.ends_with("-no-mtp") != plain)
                    .filter(|c| piped_allowed || !crate::prefill_policy::is_piped_prefill(&c.name))
                    .filter_map(|c| capacity_of(&c.name).map(|n| (n, c.name.clone())))
                    .collect()
            };
            let mut b = collect(true);
            if b.is_empty() {
                b = collect(false);
            }
            b.sort();
            b
        };
        self.named_prefill_buckets_serial = build_named_buckets(false);
        self.named_prefill_buckets_piped = build_named_buckets(true);

        self.compiled_graphs.clear();
        self.compiled_graphs.resize_with(graphs.len(), || None);
        self.fingerprint = Some(fp);
    }

    #[inline]
    pub(crate) fn completion_frame(&self, seq: i64) -> usize {
        seq.rem_euclid(self.completion_frames) as usize
    }

    #[inline]
    pub(crate) fn token_ids_capacity(&self) -> u64 {
        self.token_ids_capacity
    }

    #[inline]
    pub(crate) fn pending_token_capacity(&self) -> Option<u64> {
        self.pending_token_capacity
    }

    #[inline]
    pub(crate) fn image_token(&self) -> u32 {
        self.image_token
    }

    #[inline]
    pub(crate) fn has_terminals(&self) -> bool {
        self.has_terminals
    }

    #[inline]
    pub(crate) fn graph_index(&self, name: &str) -> Option<usize> {
        self.graph_index.get(name).copied()
    }

    #[inline]
    pub(crate) fn prefill_capacity_by_idx(&self, idx: usize) -> Option<usize> {
        self.prefill_caps.get(idx).copied().flatten()
    }

    #[inline]
    pub(crate) fn buckets(&self, media: bool) -> &[(usize, String)] {
        if media {
            &self.buckets_media
        } else {
            &self.buckets_text
        }
    }

    #[inline]
    pub(crate) fn variant_cands(&self, no_mtp: bool) -> &OwnedVariantCands {
        &self.variant_cands[usize::from(no_mtp)]
    }

    #[inline]
    pub(crate) fn init_graph(&self) -> Option<&str> {
        self.init_graph.as_deref()
    }

    #[inline]
    pub(crate) fn snapshot_graph(&self) -> Option<&str> {
        self.snapshot_graph.as_deref()
    }

    #[inline]
    pub(crate) fn restore_graph(&self) -> Option<&str> {
        self.restore_graph.as_deref()
    }

    #[inline]
    pub(crate) fn resume_graph(&self) -> Option<&str> {
        self.resume_graph.as_deref()
    }

    #[inline]
    pub(crate) fn speculative_graph(&self) -> Option<&str> {
        self.speculative_graph.as_deref()
    }

    #[inline]
    pub(crate) fn decode_graph(&self) -> Option<&str> {
        self.decode_graph.as_deref()
    }

    #[inline]
    pub(crate) fn named_prefill_buckets(&self) -> &[(usize, String)] {
        if crate::prefill_policy::piped_rungs_allowed() {
            &self.named_prefill_buckets_piped
        } else {
            &self.named_prefill_buckets_serial
        }
    }

    #[inline]
    pub(crate) fn is_graph_kind(
        &self,
        pkg: &PackageContracts,
        name: &str,
        expected_kind: u64,
    ) -> bool {
        self.graph_kind(pkg, name) == Some(expected_kind)
    }

    #[inline]
    pub(crate) fn graph_kind(&self, pkg: &PackageContracts, name: &str) -> Option<u64> {
        self.graph_index
            .get(name)
            .map(|&idx| pkg.model.graphs[idx].kind)
    }

    /// Look up or lazily compile the [`CompiledGraphEntry`] for declared graph
    /// index `contract_idx`.
    #[inline]
    pub(crate) fn get_or_compile_by_idx(
        &mut self,
        pkg: &PackageContracts,
        plan: &LoadPlan,
        contract_idx: usize,
    ) -> &CompiledGraphEntry {
        let slot = &mut self.compiled_graphs[contract_idx];
        if slot.is_none() {
            let contract = &pkg.model.graphs[contract_idx];
            *slot = Some(Box::new(compile_entry(contract_idx, contract, pkg, plan)));
        }
        slot.as_deref()
            .expect("compiled graph entry just populated")
    }

    /// Look up or lazily compile the [`CompiledGraphEntry`] for `graph`,
    /// returning `(image_token, pending_token_capacity, entry)` in a single
    /// fingerprint check and hash lookup.
    pub(crate) fn get_or_compile_named_with_meta(
        &mut self,
        pkg: &PackageContracts,
        plan: &LoadPlan,
        graph: &str,
    ) -> Result<(u32, Option<u64>, &CompiledGraphEntry)> {
        self.ensure_ready(pkg, plan);
        let image_token = self.image_token;
        let pending_token_capacity = self.pending_token_capacity;
        let contract_idx = self
            .graph_index
            .get(graph)
            .copied()
            .with_context(|| format!("the package declares no graph named {graph}"))?;
        let entry = self.get_or_compile_by_idx(pkg, plan, contract_idx);
        Ok((image_token, pending_token_capacity, entry))
    }
}

fn compile_entry(
    contract_idx: usize,
    contract: &GraphContract,
    pkg: &PackageContracts,
    plan: &LoadPlan,
) -> CompiledGraphEntry {
    let compiled = CompiledGraphStage::compile(contract, plan, Some(&pkg.model.cache));
    let has_shared_sampling = has_shared_sampling_input(contract);
    let consumes_pending = consumes_pending_page(contract);
    CompiledGraphEntry {
        contract_idx,
        compiled,
        has_shared_sampling,
        consumes_pending,
    }
}
