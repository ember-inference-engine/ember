//! Dense decode device-resident shadow, Zen-3 AVX2 subrange diffing,
//! linear-merge cursor, and zero-allocation upload packing.

use anyhow::Result;

use crate::serve::mtp::wave_upload::simd_diff;

/// Static zero-filled staging page used by writeless zero fills (`data == None`)
/// up to 64 KiB on both synchronous and asynchronous HtoD staging paths.
pub(super) static ZERO_STAGING_PAGE: [u8; 65_536] = [0u8; 65_536];

/// Strict fail-closed whitelist of pure host-written, GPU read-only dense
/// decode control buffers eligible for resident device-image elision.
///
/// Matches `WaveResident`'s proven whitelist (`mtp/wave_upload.rs`): dynamic
/// per-step arrays (`token_ids`, `pending_token_ids`, `consumed_tokens`,
/// `positions`), executor-reserved launch words (`submission_sequence`,
/// `frame_index`), `query_lengths`, `request_pending_token`, and any unknown
/// buffer are never whitelisted and are always uploaded verbatim.
pub(super) fn is_dense_resident_eligible(buffer: &str) -> bool {
    matches!(
        buffer,
        "sampling_grammar_mask"
            | "request_state_rows"
            | "page_tables"
            | "draft_page_tables"
            | "row_slot_ids"
            | "row_generations"
            | "live_rows"
            | "sample_enabled"
    )
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum DenseResidentValue {
    AllOnes(usize),
    AllZeros(usize),
    Bytes(Vec<u8>),
}

impl DenseResidentValue {
    pub(super) fn from_slice(bytes: &[u8]) -> Self {
        match bytes.first().copied() {
            None => Self::AllOnes(0),
            Some(0xFF) if simd_diff::is_all_byte(bytes, 0xFF) => Self::AllOnes(bytes.len()),
            Some(0x00) if simd_diff::is_all_byte(bytes, 0x00) => Self::AllZeros(bytes.len()),
            _ => Self::Bytes(bytes.to_vec()),
        }
    }

    pub(super) fn from_u32_le(words: &[u32]) -> Self {
        let byte_len = words.len() * 4;
        if words.is_empty() {
            return Self::AllOnes(0);
        }
        if words[0] == u32::MAX && simd_diff::is_all_u32(words, u32::MAX) {
            return Self::AllOnes(byte_len);
        }
        if words[0] == 0 && simd_diff::is_all_u32(words, 0) {
            return Self::AllZeros(byte_len);
        }
        let mut bytes = Vec::with_capacity(byte_len);
        #[cfg(target_endian = "little")]
        {
            // SAFETY: On little-endian targets `u32` has identical byte layout
            // to little-endian bytes; `bytes` has capacity `byte_len == words.len() * 4`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    words.as_ptr().cast::<u8>(),
                    bytes.as_mut_ptr(),
                    byte_len,
                );
                bytes.set_len(byte_len);
            }
        }
        #[cfg(not(target_endian = "little"))]
        {
            for &w in words {
                bytes.extend_from_slice(&w.to_le_bytes());
            }
        }
        Self::Bytes(bytes)
    }

    pub(super) fn len(&self) -> usize {
        match self {
            Self::AllOnes(n) | Self::AllZeros(n) => *n,
            Self::Bytes(v) => v.len(),
        }
    }

    /// Minimal differing byte subrange `[lo, hi)` of `new` relative to `self`
    /// when both have equal length, or `None` if identical.
    fn diff_same_len_bytes(&self, new: &[u8]) -> Option<(usize, usize)> {
        debug_assert_eq!(self.len(), new.len());
        if new.is_empty() {
            return None;
        }
        match self {
            Self::AllOnes(_) => {
                let first = simd_diff::first_not_byte(new, 0xFF)?;
                let last = first + simd_diff::last_not_byte(&new[first..], 0xFF) + 1;
                Some((first, last))
            }
            Self::AllZeros(_) => {
                let first = simd_diff::first_not_byte(new, 0x00)?;
                let last = first + simd_diff::last_not_byte(&new[first..], 0x00) + 1;
                Some((first, last))
            }
            Self::Bytes(prev) => {
                let first = simd_diff::first_diff_bytes(prev, new)?;
                let last = first + simd_diff::last_diff_bytes(&prev[first..], &new[first..]) + 1;
                Some((first, last))
            }
        }
    }

    /// Minimal differing `u32` word subrange `[lo_w, hi_w)` of `mask` relative
    /// to `self` when `self.len() == mask.len() * 4`, or `None` if identical.
    fn diff_same_len_u32_le(&self, mask: &[u32]) -> Option<(usize, usize)> {
        debug_assert_eq!(self.len(), mask.len() * 4);
        if mask.is_empty() {
            return None;
        }
        match self {
            Self::AllOnes(_) => simd_diff::changed_words_vs_fill_u32(mask, u32::MAX)
                .map(|range| (range.start, range.end)),
            Self::AllZeros(_) => {
                simd_diff::changed_words_vs_fill_u32(mask, 0).map(|range| (range.start, range.end))
            }
            Self::Bytes(prev) => simd_diff::changed_u32_le_bytes_vs_words(prev, mask),
        }
    }
}

/// Minimal sink abstraction over [`crate::session::RoundUploadArena`] so host
/// parity tests can execute identically on CPU-backed storage even in
/// `--features cuda` builds on driverless hosts without initializing CUDA.
pub(super) trait DenseArenaSink {
    fn begin_round(&mut self, bytes: usize) -> Result<()>;
    fn put(&mut self, bytes: &[u8]) -> Result<usize>;
    fn put_filled(&mut self, len: usize, value: u8) -> Result<usize>;
    fn put_u32_le(&mut self, words: &[u32]) -> Result<usize>;
    fn get(&self, offset: usize, len: usize) -> &[u8];
}

impl DenseArenaSink for crate::session::RoundUploadArena {
    #[inline]
    fn begin_round(&mut self, bytes: usize) -> Result<()> {
        crate::session::RoundUploadArena::begin_round(self, bytes)
    }

    #[inline]
    fn put(&mut self, bytes: &[u8]) -> Result<usize> {
        crate::session::RoundUploadArena::put(self, bytes)
    }

    #[inline]
    fn put_filled(&mut self, len: usize, value: u8) -> Result<usize> {
        crate::session::RoundUploadArena::put_filled(self, len, value)
    }

    #[inline]
    fn put_u32_le(&mut self, words: &[u32]) -> Result<usize> {
        crate::session::RoundUploadArena::put_u32_le(self, words)
    }

    #[inline]
    fn get(&self, offset: usize, len: usize) -> &[u8] {
        crate::session::RoundUploadArena::get(self, offset, len)
    }
}

/// Returns `true` when a custom `--vmm` layout maps two virtual ranges to the
/// same physical bytes and either alias overlaps any plan/scheduler staging
/// buffer. VA disjointness does not prove physical disjointness under aliased
/// VMM layouts, so `DenseResident` disables elision and VA reordering when this
/// returns `true`. Cache-only aliases (such as `fixtures/gb202-vmm.txt`) do not
/// touch staging buffers and return `false`.
#[cfg(test)]
pub(crate) fn vmm_has_aliased_staging(
    vmm: &ember_core::VmmPlan,
    plan: &ember_core::LoadPlan,
    dir: &ember_core::Directory,
) -> bool {
    let mut aliased_va_ranges: Vec<(u64, u64)> = Vec::new();
    for alloc in &vmm.allocs {
        if alloc.maps.len() <= 1 {
            continue;
        }
        for (i, a) in alloc.maps.iter().enumerate() {
            if a.bytes == 0 {
                continue;
            }
            let a_off_end = a.offset.saturating_add(a.bytes);
            for b in &alloc.maps[i + 1..] {
                if b.bytes == 0 {
                    continue;
                }
                let b_off_end = b.offset.saturating_add(b.bytes);
                if a.offset < b_off_end && b.offset < a_off_end {
                    aliased_va_ranges.push((a.va, a.va.saturating_add(a.bytes)));
                    aliased_va_ranges.push((b.va, b.va.saturating_add(b.bytes)));
                }
            }
        }
    }
    if aliased_va_ranges.is_empty() {
        return false;
    }
    let overlaps_alias = |va: u64, bytes: u64| -> bool {
        if bytes == 0 {
            return false;
        }
        let end = va.saturating_add(bytes);
        aliased_va_ranges
            .iter()
            .any(|&(a_lo, a_hi)| va < a_hi && a_lo < end)
    };
    let alloc_va = |name: &str| -> Option<u64> {
        plan.allocations
            .iter()
            .find(|a| a.name == name)
            .map(|a| a.va)
    };
    for buf in &plan.buffers {
        if let (Some(dev), Some(off)) = (buf.device.as_deref(), buf.offset) {
            if let Some(base) = alloc_va(dev) {
                if overlaps_alias(base.saturating_add(off), buf.capacity) {
                    return true;
                }
            }
        }
    }
    if let Some(sched) = dir.scheduler.as_ref() {
        for buf in &sched.buffers {
            if let Some((dev, off)) = ember_core::RequestFrame::address(dir, &buf.name) {
                if let Some(base) = alloc_va(&dev) {
                    if overlaps_alias(base.saturating_add(off), buf.capacity) {
                        return true;
                    }
                }
            }
        }
    }
    false
}

/// `plan_graph_skip_resident_masks` skips every `ValueSource::GrammarMask`
/// (source id 29) binding on the graph, whereas `launch_dense_batch` replaces
/// only the named `"sampling_grammar_mask"` binding. Only skip inside
/// `plan_graph` when no second renamed source-29 binding exists on `graph`.
pub(super) fn can_skip_plan_grammar_masks(
    contracts: &crate::contract_stage::PackageContracts,
    graph: &str,
) -> bool {
    const SOURCE_GRAMMAR_MASK: u64 = 29;
    let Some(contract) = contracts.model.graphs.iter().find(|g| g.name == graph) else {
        return false;
    };
    contract
        .inputs
        .iter()
        .filter(|input| input.source == SOURCE_GRAMMAR_MASK)
        .all(|input| input.name == "sampling_grammar_mask")
}

#[derive(Debug)]
pub(super) enum DensePendingOp {
    Set(u64, DenseResidentValue),
    /// Patch an existing `DenseResidentValue::Bytes` entry in place by copying
    /// the delta bytes already packed into the step's upload arena at
    /// `arena_offset..arena_offset + patch_len` (zero extra heap copy).
    PatchArena {
        va: u64,
        full_len: usize,
        byte_offset: usize,
        arena_offset: usize,
        patch_len: usize,
    },
    /// Append newly grown tail bytes (e.g. `+4 B` KV page-table entries) onto
    /// an existing `DenseResidentValue::Bytes` entry directly out of the step's
    /// upload arena (zero extra heap allocation).
    AppendArena {
        va: u64,
        prev_len: usize,
        arena_offset: usize,
        tail_len: usize,
    },
    ClearOverlap(u64, usize),
}

enum DenseLookupView<'a> {
    Absent,
    OtherOverlap,
    Present(&'a DenseResidentValue),
}

/// O(W + R) linear-merge cursor over `DenseResident::entries` for ascending,
/// non-wrapping, pairwise-disjoint `(va, end)` queries, replacing 2-3 per-write
/// BTree root-to-leaf descents with one forward scan.
struct DenseEntriesCursor<'a> {
    iter: std::iter::Peekable<std::collections::btree_map::Iter<'a, u64, DenseResidentValue>>,
    prev_end: u64,
}

impl<'a> DenseEntriesCursor<'a> {
    #[inline]
    fn new(map: &'a std::collections::BTreeMap<u64, DenseResidentValue>) -> Self {
        Self {
            iter: map.iter().peekable(),
            prev_end: 0,
        }
    }

    #[inline]
    fn lookup(&mut self, va: u64, end: u64) -> DenseLookupView<'a> {
        while let Some(&(&k, _)) = self.iter.peek() {
            if k < va {
                let (k, v) = self.iter.next().expect("peeked entry exists");
                self.prev_end = self.prev_end.max(k.saturating_add(v.len() as u64));
            } else {
                break;
            }
        }
        let prev_overlap = self.prev_end > va;
        if let Some(&(&k, _)) = self.iter.peek() {
            if k == va {
                let (k, v) = self.iter.next().expect("peeked entry exists");
                let this_end = k.saturating_add(v.len() as u64);
                let next_overlap = self.iter.peek().is_some_and(|(&nk, _)| nk < end);
                self.prev_end = self.prev_end.max(this_end);
                return if prev_overlap || next_overlap {
                    DenseLookupView::OtherOverlap
                } else {
                    DenseLookupView::Present(v)
                };
            }
            if k < end {
                return DenseLookupView::OtherOverlap;
            }
        }
        if prev_overlap {
            DenseLookupView::OtherOverlap
        } else {
            DenseLookupView::Absent
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) enum DenseWriteSource {
    FrameWrite(usize),
    GrammarRow(usize),
}

#[derive(Clone, Copy, Debug)]
pub(super) struct DenseRawMeta {
    pub(super) va: u64,
    pub(super) len: usize,
    pub(super) eligible: bool,
    pub(super) label: &'static str,
    pub(super) source: DenseWriteSource,
}

#[derive(Clone, Copy, Debug)]
enum DenseCommitOp {
    None,
    Patch {
        va: u64,
        full_len: usize,
        byte_offset: usize,
    },
    Append {
        va: u64,
        prev_len: usize,
    },
}

#[derive(Clone, Copy, Debug)]
struct DenseEmittedPiece {
    source: DenseWriteSource,
    va: u64,
    sub_lo: usize,
    sub_len: usize,
    label: &'static str,
    commit_op: DenseCommitOp,
}

fn dense_btree_clear_overlap(
    map: &mut std::collections::BTreeMap<u64, DenseResidentValue>,
    va: u64,
    len: usize,
    victims: &mut Vec<u64>,
) {
    let end = va.saturating_add(len as u64);
    victims.clear();
    if let Some((&prev_k, prev_v)) = map.range(..va).next_back() {
        if prev_k.saturating_add(prev_v.len() as u64) > va {
            victims.push(prev_k);
        }
    }
    for (&k, v) in map.range(va..end) {
        if k.saturating_add(v.len() as u64) > va {
            victims.push(k);
        }
    }
    for k in victims.drain(..) {
        map.remove(&k);
    }
}

/// Confirmed device-resident shadow and reusable staging scratch for batched
/// dense decode HtoD uploads.
///
/// Tracks whitelisted host-written, GPU read-only control buffers (such as
/// `sampling_grammar_mask` and `page_tables`) across consecutive dense steps,
/// automatically invalidating whenever `wave_resident.non_dense_epoch()` or
/// `Serving::submission` changes (catching every prefill, MTP, restore, clear,
/// abort, or single-request launch), or on any dense error/fallback/abandonment.
#[derive(Debug)]
pub(crate) struct DenseResident {
    pub(super) entries: std::collections::BTreeMap<u64, DenseResidentValue>,
    compiled_graphs: Vec<(String, crate::contract_stage::CompiledDenseGraph)>,
    contract_cache: crate::contract_stage::CompiledContractCache,
    pub(super) enabled: bool,
    seen_non_dense_epoch: u64,
    seen_submission: i64,
    pub(super) raw_scratch: Vec<DenseRawMeta>,
    emitted_scratch: Vec<DenseEmittedPiece>,
    sort_order: Vec<usize>,
    victims_scratch: Vec<u64>,
    pub(super) pending_ops: Vec<DensePendingOp>,
    pub(super) coalesced_copies: Vec<(u64, usize, usize, &'static str)>,
    /// Host-built dense frame for the next DP-EP Wide boundary, if any.
    pub(super) prepared: Option<super::prepared::PreparedDenseFrame>,
}

impl DenseResident {
    pub(crate) fn from_boot(deterministic: bool, vmm_aliased_staging: bool) -> Self {
        Self::new(!deterministic && !vmm_aliased_staging)
    }

    pub(crate) fn is_enabled(&self) -> bool {
        self.enabled
    }

    pub(crate) fn new(enabled: bool) -> Self {
        Self {
            entries: std::collections::BTreeMap::new(),
            compiled_graphs: Vec::new(),
            contract_cache: crate::contract_stage::CompiledContractCache::default(),
            enabled,
            seen_non_dense_epoch: 0,
            seen_submission: -1,
            raw_scratch: Vec::new(),
            emitted_scratch: Vec::new(),
            sort_order: Vec::new(),
            victims_scratch: Vec::new(),
            pending_ops: Vec::new(),
            coalesced_copies: Vec::new(),
            prepared: None,
        }
    }

    #[inline]
    pub(crate) fn contract_cache(&self) -> &crate::contract_stage::CompiledContractCache {
        &self.contract_cache
    }

    #[inline]
    pub(crate) fn contract_cache_mut(
        &mut self,
    ) -> &mut crate::contract_stage::CompiledContractCache {
        &mut self.contract_cache
    }

    pub(super) fn compiled_graph(
        &mut self,
        graph: &str,
        pkg: &crate::contract_stage::PackageContracts,
        plan: &ember_core::LoadPlan,
    ) -> Result<&crate::contract_stage::CompiledDenseGraph> {
        if let Some(pos) = self
            .compiled_graphs
            .iter()
            .position(|(name, _)| name == graph)
        {
            return Ok(&self.compiled_graphs[pos].1);
        }
        let compiled = crate::contract_stage::CompiledDenseGraph::compile(pkg, plan, graph)?;
        self.compiled_graphs.push((graph.to_string(), compiled));
        Ok(&self
            .compiled_graphs
            .last()
            .expect("compiled dense graph just pushed")
            .1)
    }

    pub(crate) fn invalidate(&mut self) {
        self.entries.clear();
        self.pending_ops.clear();
        self.seen_non_dense_epoch = 0;
        self.seen_submission = -1;
        self.prepared = None;
    }

    pub(super) fn prepare_for_step(&mut self, non_dense_epoch: u64, submission: i64) {
        if self.seen_non_dense_epoch != non_dense_epoch || self.seen_submission != submission {
            self.invalidate();
        }
        self.pending_ops.clear();
        self.coalesced_copies.clear();
    }

    pub(super) fn commit_pending<A: DenseArenaSink>(
        &mut self,
        non_dense_epoch: u64,
        submission: i64,
        arena: Option<&A>,
    ) {
        if !self.enabled {
            self.pending_ops.clear();
            return;
        }
        let mut ops = std::mem::take(&mut self.pending_ops);
        for op in ops.drain(..) {
            match op {
                DensePendingOp::ClearOverlap(va, len) => {
                    dense_btree_clear_overlap(
                        &mut self.entries,
                        va,
                        len,
                        &mut self.victims_scratch,
                    );
                }
                DensePendingOp::Set(va, val) => {
                    dense_btree_clear_overlap(
                        &mut self.entries,
                        va,
                        val.len(),
                        &mut self.victims_scratch,
                    );
                    self.entries.insert(va, val);
                }
                DensePendingOp::PatchArena {
                    va,
                    full_len,
                    byte_offset,
                    arena_offset,
                    patch_len,
                } => {
                    let patched = arena.is_some()
                        && matches!(
                            self.entries.get(&va),
                            Some(DenseResidentValue::Bytes(prev))
                                if prev.len() == full_len && byte_offset + patch_len <= full_len
                        );
                    if patched {
                        let patch = arena
                            .expect("checked Some above")
                            .get(arena_offset, patch_len);
                        if let Some(DenseResidentValue::Bytes(prev)) = self.entries.get_mut(&va) {
                            prev[byte_offset..byte_offset + patch_len].copy_from_slice(patch);
                        }
                    } else {
                        dense_btree_clear_overlap(
                            &mut self.entries,
                            va,
                            full_len,
                            &mut self.victims_scratch,
                        );
                    }
                }
                DensePendingOp::AppendArena {
                    va,
                    prev_len,
                    arena_offset,
                    tail_len,
                } => {
                    let appended = arena.is_some()
                        && matches!(
                            self.entries.get(&va),
                            Some(DenseResidentValue::Bytes(prev)) if prev.len() == prev_len
                        );
                    if appended {
                        let tail = arena
                            .expect("checked Some above")
                            .get(arena_offset, tail_len);
                        if let Some(DenseResidentValue::Bytes(prev)) = self.entries.get_mut(&va) {
                            prev.extend_from_slice(tail);
                        }
                    } else {
                        dense_btree_clear_overlap(
                            &mut self.entries,
                            va,
                            prev_len.saturating_add(tail_len),
                            &mut self.victims_scratch,
                        );
                    }
                }
            }
        }
        // Retain allocated capacity across steps.
        self.pending_ops = ops;
        self.seen_non_dense_epoch = non_dense_epoch;
        self.seen_submission = submission;
    }
}

#[inline]
fn dense_payload_of<'a>(
    source: DenseWriteSource,
    len: usize,
    frame_write: &impl Fn(usize) -> &'a ember_core::FrameWrite,
    grammar_rows: &[(u64, Option<&'a [u32]>)],
) -> DenseRawPayload<'a> {
    match source {
        DenseWriteSource::FrameWrite(i) => match frame_write(i).data.as_deref() {
            Some(bytes) => DenseRawPayload::Bytes(bytes),
            None => DenseRawPayload::ZeroFill(len),
        },
        DenseWriteSource::GrammarRow(i) => match grammar_rows[i].1 {
            Some(m) => DenseRawPayload::GrammarMask(m),
            None => DenseRawPayload::AllOnesFill(len),
        },
    }
}

enum DenseRawPayload<'a> {
    Bytes(&'a [u8]),
    ZeroFill(usize),
    GrammarMask(&'a [u32]),
    AllOnesFill(usize),
}

fn pack_dense_verbatim<'a, A: DenseArenaSink>(
    resident: &mut DenseResident,
    frame_write: &impl Fn(usize) -> &'a ember_core::FrameWrite,
    grammar_rows: &[(u64, Option<&'a [u32]>)],
    arena: &mut A,
) -> Result<usize> {
    let mut total_bytes = 0usize;
    for w in &resident.raw_scratch {
        total_bytes = total_bytes
            .checked_add(w.len)
            .ok_or_else(|| anyhow::anyhow!("dense staging bytes overflow usize"))?;
    }
    arena.begin_round(total_bytes)?;
    for w in &resident.raw_scratch {
        let offset = match dense_payload_of(w.source, w.len, frame_write, grammar_rows) {
            DenseRawPayload::Bytes(b) => arena.put(b)?,
            DenseRawPayload::ZeroFill(n) => arena.put_filled(n, 0)?,
            DenseRawPayload::GrammarMask(m) => arena.put_u32_le(m)?,
            DenseRawPayload::AllOnesFill(n) => arena.put_filled(n, 0xFF)?,
        };
        resident
            .coalesced_copies
            .push((w.va, offset, w.len, w.label));
    }
    Ok(resident.coalesced_copies.len())
}

/// Pack `resident.raw_scratch` (already populated by caller), resident-diff via
/// an O(W + R) linear-merge cursor, pack into `arena`, and coalesce contiguous
/// HtoD runs with zero per-step heap allocations.
pub(super) fn pack_dense_step_from_raw<'a, A: DenseArenaSink>(
    resident: &mut DenseResident,
    frame_write: impl Fn(usize) -> &'a ember_core::FrameWrite,
    grammar_rows: &[(u64, Option<&'a [u32]>)],
    allow_elide: bool,
    arena: &mut A,
) -> Result<usize> {
    resident.pending_ops.clear();
    resident.coalesced_copies.clear();
    if resident.raw_scratch.is_empty() {
        return Ok(0);
    }

    let elide_active = allow_elide && resident.enabled;
    if !elide_active {
        return pack_dense_verbatim(resident, &frame_write, grammar_rows, arena);
    }

    // Check non-wrap and pairwise disjointness in VA order.
    let raw = &resident.raw_scratch;
    resident.sort_order.clear();
    resident.sort_order.extend(0..raw.len());
    if !raw.windows(2).all(|w| w[0].va <= w[1].va) {
        resident
            .sort_order
            .sort_unstable_by_key(|&idx| (raw[idx].va, idx));
    }
    let mut disjoint_and_safe = true;
    let mut prev_end: Option<u64> = None;
    for &idx in &resident.sort_order {
        let w = &raw[idx];
        let Some(end) = w.va.checked_add(w.len as u64) else {
            disjoint_and_safe = false;
            break;
        };
        if let Some(pe) = prev_end {
            if pe > w.va {
                disjoint_and_safe = false;
                break;
            }
        }
        prev_end = Some(end);
    }

    if !disjoint_and_safe {
        resident.invalidate();
        return pack_dense_verbatim(resident, &frame_write, grammar_rows, arena);
    }

    resident.emitted_scratch.clear();
    let mut total_bytes = 0usize;
    {
        let entries = &resident.entries;
        let raw_scratch = &resident.raw_scratch;
        let sort_order = &resident.sort_order;
        let emitted = &mut resident.emitted_scratch;
        let pending_ops = &mut resident.pending_ops;
        let mut cursor = DenseEntriesCursor::new(entries);

        for &idx in sort_order {
            let w = raw_scratch[idx];
            let va = w.va;
            let len = w.len;
            let end = va + len as u64;
            let view = cursor.lookup(va, end);

            if !w.eligible {
                if !matches!(view, DenseLookupView::Absent) {
                    pending_ops.push(DensePendingOp::ClearOverlap(va, len));
                }
                total_bytes = total_bytes
                    .checked_add(len)
                    .ok_or_else(|| anyhow::anyhow!("dense staging bytes overflow usize"))?;
                emitted.push(DenseEmittedPiece {
                    source: w.source,
                    va,
                    sub_lo: 0,
                    sub_len: len,
                    label: w.label,
                    commit_op: DenseCommitOp::None,
                });
                continue;
            }

            let prev = match view {
                DenseLookupView::Present(v) => Some(v),
                DenseLookupView::Absent | DenseLookupView::OtherOverlap => None,
            };

            match dense_payload_of(w.source, len, &frame_write, grammar_rows) {
                DenseRawPayload::AllOnesFill(n) => {
                    if let Some(DenseResidentValue::AllOnes(prev_n)) = prev {
                        if *prev_n >= n {
                            continue;
                        }
                        let delta = n - *prev_n;
                        total_bytes = total_bytes
                            .checked_add(delta)
                            .ok_or_else(|| anyhow::anyhow!("dense staging bytes overflow usize"))?;
                        emitted.push(DenseEmittedPiece {
                            source: w.source,
                            va: va + *prev_n as u64,
                            sub_lo: *prev_n,
                            sub_len: delta,
                            label: w.label,
                            commit_op: DenseCommitOp::None,
                        });
                        pending_ops.push(DensePendingOp::Set(va, DenseResidentValue::AllOnes(n)));
                        continue;
                    }
                    total_bytes = total_bytes
                        .checked_add(n)
                        .ok_or_else(|| anyhow::anyhow!("dense staging bytes overflow usize"))?;
                    emitted.push(DenseEmittedPiece {
                        source: w.source,
                        va,
                        sub_lo: 0,
                        sub_len: n,
                        label: w.label,
                        commit_op: DenseCommitOp::None,
                    });
                    pending_ops.push(DensePendingOp::Set(va, DenseResidentValue::AllOnes(n)));
                }
                DenseRawPayload::ZeroFill(n) => {
                    if let Some(DenseResidentValue::AllZeros(prev_n)) = prev {
                        if *prev_n >= n {
                            continue;
                        }
                        let delta = n - *prev_n;
                        total_bytes = total_bytes
                            .checked_add(delta)
                            .ok_or_else(|| anyhow::anyhow!("dense staging bytes overflow usize"))?;
                        emitted.push(DenseEmittedPiece {
                            source: w.source,
                            va: va + *prev_n as u64,
                            sub_lo: *prev_n,
                            sub_len: delta,
                            label: w.label,
                            commit_op: DenseCommitOp::None,
                        });
                        pending_ops.push(DensePendingOp::Set(va, DenseResidentValue::AllZeros(n)));
                        continue;
                    }
                    total_bytes = total_bytes
                        .checked_add(n)
                        .ok_or_else(|| anyhow::anyhow!("dense staging bytes overflow usize"))?;
                    emitted.push(DenseEmittedPiece {
                        source: w.source,
                        va,
                        sub_lo: 0,
                        sub_len: n,
                        label: w.label,
                        commit_op: DenseCommitOp::None,
                    });
                    pending_ops.push(DensePendingOp::Set(va, DenseResidentValue::AllZeros(n)));
                }
                DenseRawPayload::Bytes(bytes) => {
                    if let Some(prev_val) = prev {
                        if prev_val.len() == bytes.len() {
                            let Some((lo, hi)) = prev_val.diff_same_len_bytes(bytes) else {
                                continue;
                            };
                            let delta_len = hi - lo;
                            total_bytes = total_bytes.checked_add(delta_len).ok_or_else(|| {
                                anyhow::anyhow!("dense staging bytes overflow usize")
                            })?;
                            let commit_op = if matches!(prev_val, DenseResidentValue::Bytes(_)) {
                                DenseCommitOp::Patch {
                                    va,
                                    full_len: bytes.len(),
                                    byte_offset: lo,
                                }
                            } else {
                                pending_ops.push(DensePendingOp::Set(
                                    va,
                                    DenseResidentValue::from_slice(bytes),
                                ));
                                DenseCommitOp::None
                            };
                            emitted.push(DenseEmittedPiece {
                                source: w.source,
                                va: va + lo as u64,
                                sub_lo: lo,
                                sub_len: delta_len,
                                label: w.label,
                                commit_op,
                            });
                            continue;
                        }
                        if let DenseResidentValue::Bytes(prev_bytes) = prev_val {
                            let prev_len = prev_bytes.len();
                            if bytes.len() > prev_len
                                && simd_diff::first_diff_bytes(prev_bytes, &bytes[..prev_len])
                                    .is_none()
                            {
                                let tail_len = bytes.len() - prev_len;
                                total_bytes =
                                    total_bytes.checked_add(tail_len).ok_or_else(|| {
                                        anyhow::anyhow!("dense staging bytes overflow usize")
                                    })?;
                                emitted.push(DenseEmittedPiece {
                                    source: w.source,
                                    va: va + prev_len as u64,
                                    sub_lo: prev_len,
                                    sub_len: tail_len,
                                    label: w.label,
                                    commit_op: DenseCommitOp::Append { va, prev_len },
                                });
                                continue;
                            }
                        }
                    }
                    total_bytes = total_bytes
                        .checked_add(bytes.len())
                        .ok_or_else(|| anyhow::anyhow!("dense staging bytes overflow usize"))?;
                    emitted.push(DenseEmittedPiece {
                        source: w.source,
                        va,
                        sub_lo: 0,
                        sub_len: bytes.len(),
                        label: w.label,
                        commit_op: DenseCommitOp::None,
                    });
                    pending_ops.push(DensePendingOp::Set(
                        va,
                        DenseResidentValue::from_slice(bytes),
                    ));
                }
                DenseRawPayload::GrammarMask(mask) => {
                    if let Some(prev_val) = prev.filter(|v| v.len() == len) {
                        let Some((lo_w, hi_w)) = prev_val.diff_same_len_u32_le(mask) else {
                            continue;
                        };
                        let delta_bytes = (hi_w - lo_w) * 4;
                        total_bytes = total_bytes
                            .checked_add(delta_bytes)
                            .ok_or_else(|| anyhow::anyhow!("dense staging bytes overflow usize"))?;
                        let commit_op = if matches!(prev_val, DenseResidentValue::Bytes(_)) {
                            DenseCommitOp::Patch {
                                va,
                                full_len: len,
                                byte_offset: lo_w * 4,
                            }
                        } else {
                            pending_ops.push(DensePendingOp::Set(
                                va,
                                DenseResidentValue::from_u32_le(mask),
                            ));
                            DenseCommitOp::None
                        };
                        emitted.push(DenseEmittedPiece {
                            source: w.source,
                            va: va + (lo_w * 4) as u64,
                            sub_lo: lo_w,
                            sub_len: hi_w - lo_w,
                            label: w.label,
                            commit_op,
                        });
                    } else {
                        total_bytes = total_bytes
                            .checked_add(len)
                            .ok_or_else(|| anyhow::anyhow!("dense staging bytes overflow usize"))?;
                        emitted.push(DenseEmittedPiece {
                            source: w.source,
                            va,
                            sub_lo: 0,
                            sub_len: mask.len(),
                            label: w.label,
                            commit_op: DenseCommitOp::None,
                        });
                        pending_ops.push(DensePendingOp::Set(
                            va,
                            DenseResidentValue::from_u32_le(mask),
                        ));
                    }
                }
            }
        }
    }

    if resident.emitted_scratch.is_empty() {
        return Ok(0);
    }

    arena.begin_round(total_bytes)?;
    for piece in &resident.emitted_scratch {
        let (offset, copy_len) = match piece.source {
            DenseWriteSource::FrameWrite(i) => match frame_write(i).data.as_deref() {
                Some(bytes) => {
                    let sub = &bytes[piece.sub_lo..piece.sub_lo + piece.sub_len];
                    (arena.put(sub)?, sub.len())
                }
                None => (arena.put_filled(piece.sub_len, 0)?, piece.sub_len),
            },
            DenseWriteSource::GrammarRow(i) => match grammar_rows[i].1 {
                Some(mask) => {
                    let sub = &mask[piece.sub_lo..piece.sub_lo + piece.sub_len];
                    (arena.put_u32_le(sub)?, sub.len() * 4)
                }
                None => (arena.put_filled(piece.sub_len, 0xFF)?, piece.sub_len),
            },
        };
        match piece.commit_op {
            DenseCommitOp::None => {}
            DenseCommitOp::Patch {
                va,
                full_len,
                byte_offset,
            } => {
                resident.pending_ops.push(DensePendingOp::PatchArena {
                    va,
                    full_len,
                    byte_offset,
                    arena_offset: offset,
                    patch_len: copy_len,
                });
            }
            DenseCommitOp::Append { va, prev_len } => {
                resident.pending_ops.push(DensePendingOp::AppendArena {
                    va,
                    prev_len,
                    arena_offset: offset,
                    tail_len: copy_len,
                });
            }
        }
        if let Some(last) = resident.coalesced_copies.last_mut() {
            if last.0.checked_add(last.2 as u64) == Some(piece.va)
                && last.1.checked_add(last.2) == Some(offset)
            {
                last.2 += copy_len;
                continue;
            }
        }
        resident
            .coalesced_copies
            .push((piece.va, offset, copy_len, piece.label));
    }
    Ok(resident.coalesced_copies.len())
}

/// Resolve, resident-diff, VA-sort, pack into `arena`, and coalesce contiguous
/// HtoD runs for one dense decode step.
///
/// Populates `resident.coalesced_copies` and `resident.pending_ops` (which the
/// caller commits ONLY after every HtoD copy, graph launch, and completion
/// event record succeeds). Falls back to exact frame order with resident
/// invalidation if any two writes overlap or wrap `u64`.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) fn pack_dense_step_into_arena<'a, A: DenseArenaSink>(
    resident: &mut DenseResident,
    frame_writes: &[&'a ember_core::FrameWrite],
    resolved_frame: &[(u64, usize)],
    grammar_rows: &[(u64, Option<&'a [u32]>)],
    grammar_byte_len: usize,
    allow_elide: bool,
    arena: &mut A,
) -> Result<usize> {
    resident.raw_scratch.clear();
    for (idx, (&w, &(va, len))) in frame_writes.iter().zip(resolved_frame).enumerate() {
        if len == 0 {
            continue;
        }
        resident.raw_scratch.push(DenseRawMeta {
            va,
            len,
            eligible: is_dense_resident_eligible(&w.buffer),
            label: "dense_frame",
            source: DenseWriteSource::FrameWrite(idx),
        });
    }
    if grammar_byte_len > 0 {
        for (idx, &(va, _)) in grammar_rows.iter().enumerate() {
            resident.raw_scratch.push(DenseRawMeta {
                va,
                len: grammar_byte_len,
                eligible: true,
                label: "sampling_grammar_mask",
                source: DenseWriteSource::GrammarRow(idx),
            });
        }
    }
    pack_dense_step_from_raw(
        resident,
        |idx| frame_writes[idx],
        grammar_rows,
        allow_elide,
        arena,
    )
}
