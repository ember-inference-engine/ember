//! Pre-indexed DP-EP graph metadata eliminating per-step `O(G)` and `O(G²)`
//! scans over `contracts.model.graphs` and `plan.buffers`.
//!
//! DeepSeek V4.1 Flash dual-catalog packages carry ~171 signed graphs.
//! Without an index, every DP-EP prefill step repeated linear contract scans
//! across all live lanes (`dp_ep_upcast_targets` alone performed an `O(G²)`
//! inner `is_ladder_prefill` scan, ~5,130 graph visits per packable lane) and
//! scanned `plan.buffers` for `completion_records` on every cohort.
//!
//! [`DpEpGraphIndex`] builds a compact per-rank lookup table lazily on first
//! query and validates an `O(1)` structural stamp before every lookup so unit
//! tests that mutate `contracts.model.graphs` or `plan.buffers` in place
//! refresh automatically with bit-exact parity.

use std::collections::{BTreeSet, HashSet};
use std::hash::{BuildHasher, Hasher};
use std::sync::Arc;

use super::{is_ep_collective_graph, parse_prefill_capacity};
use crate::contract_stage::kind;
use crate::prefill_policy::{
    cp_prefill_spec, is_coexec_cp2_prefill, is_coexec_prefill, is_cp_decode, is_cp_prefill,
    is_packed_prefill, is_piped_prefill,
};

const FX_K: u64 = 0x517c_c1b7_2722_0a95;
const EMPTY_SLOT: u32 = u32::MAX;

const FLAG_COLLECTIVE: u16 = 1 << 0;
const FLAG_PREFILL_KIND: u16 = 1 << 1;
const FLAG_COMPLETE_PREFILL: u16 = 1 << 2;
const FLAG_NO_MTP: u16 = 1 << 3;
const FLAG_PACKED_OR_PIPED: u16 = 1 << 4;
const FLAG_STATE_TRANSFER: u16 = 1 << 5;
const FLAG_INIT_OR_RESTORE: u16 = 1 << 6;
const FLAG_FIRST_RESUME: u16 = 1 << 7;
const FLAG_ANY_RESUME: u16 = 1 << 8;
const FLAG_SAMPLING_LAUNCH: u16 = 1 << 9;
const FLAG_VISION: u16 = 1 << 10;

#[inline]
fn fx_mix_u64(hash: u64, word: u64) -> u64 {
    (hash.rotate_left(5) ^ word).wrapping_mul(FX_K)
}

#[inline]
fn fx_hash_bytes(bytes: &[u8]) -> u64 {
    let mut h = bytes.len() as u64;
    let mut chunks = bytes.chunks_exact(8);
    for chunk in &mut chunks {
        let word = u64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]);
        h = fx_mix_u64(h, word);
    }
    let rem = chunks.remainder();
    if !rem.is_empty() {
        let mut tail = 0u64;
        for (i, &b) in rem.iter().enumerate() {
            tail |= u64::from(b) << (i * 8);
        }
        h = fx_mix_u64(h, tail);
    }
    h
}

#[derive(Default, Clone, Copy)]
struct FxBuildHasher;

struct FxHasher(u64);

impl BuildHasher for FxBuildHasher {
    type Hasher = FxHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        FxHasher(0)
    }
}

impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        self.0 = fx_mix_u64(self.0, fx_hash_bytes(bytes));
    }
}

#[inline]
fn undeclared_is_sampling_launch(name: &str) -> bool {
    let logical = ember_core::strip_logical_decode_graph_prefix(name);
    crate::prefill_policy::prefill_rung_tail(logical).is_some()
        || logical.starts_with("decode")
        || logical.starts_with("resume")
        || logical.starts_with("speculative")
        || logical.starts_with("packed-verify")
        || logical.starts_with("scored_prefill")
}

/// Compact 32-byte open-addressed table entry backed by a single contiguous
/// name arena, avoiding per-key `Box<str>` heap allocations and pointer chases.
#[derive(Clone, Copy)]
struct FlatSlot {
    hash: u64,
    capacity: usize,
    name_off: u32,
    name_len: u32,
    state_rows: u32,
    flags: u16,
}

const _: () = assert!(std::mem::size_of::<FlatSlot>() == 32);

impl FlatSlot {
    const EMPTY: Self = Self {
        hash: 0,
        capacity: 0,
        name_off: EMPTY_SLOT,
        name_len: 0,
        state_rows: 0,
        flags: 0,
    };

    #[inline]
    fn to_indexed(self) -> IndexedGraph {
        IndexedGraph {
            is_collective: (self.flags & FLAG_COLLECTIVE) != 0,
            is_prefill_kind: (self.flags & FLAG_PREFILL_KIND) != 0,
            is_complete_prefill: (self.flags & FLAG_COMPLETE_PREFILL) != 0,
            capacity: self.capacity,
            no_mtp: (self.flags & FLAG_NO_MTP) != 0,
            is_packed_or_piped: (self.flags & FLAG_PACKED_OR_PIPED) != 0,
            is_state_transfer: (self.flags & FLAG_STATE_TRANSFER) != 0,
            is_init_or_restore: (self.flags & FLAG_INIT_OR_RESTORE) != 0,
            is_first_resume: (self.flags & FLAG_FIRST_RESUME) != 0,
            any_resume: (self.flags & FLAG_ANY_RESUME) != 0,
            is_sampling_launch: (self.flags & FLAG_SAMPLING_LAUNCH) != 0,
            is_vision: (self.flags & FLAG_VISION) != 0,
            state_rows: self.state_rows,
        }
    }
}

#[derive(Default)]
struct FlatGraphMap {
    names: String,
    slots: Vec<FlatSlot>,
}

impl FlatGraphMap {
    fn reset(&mut self, expected_entries: usize) {
        self.names.clear();
        self.slots.clear();
        if expected_entries > 0 {
            let cap = expected_entries
                .saturating_mul(3)
                .next_power_of_two()
                .max(16);
            self.slots.resize(cap, FlatSlot::EMPTY);
        }
    }

    /// Insert `name -> meta` with first-wins duplicate semantics matching
    /// `graphs.iter().find(|g| g.name == name)`, while tracking `FLAG_ANY_RESUME`
    /// across all duplicates to match `graphs.iter().any(...)` in
    /// `is_local_resume_graph`.
    fn insert_first(&mut self, name: &str, meta: IndexedGraph) {
        if self.slots.is_empty() {
            return;
        }
        let h = fx_hash_bytes(name.as_bytes());
        let mask = self.slots.len() - 1;
        let mut idx = (h as usize) & mask;
        loop {
            let slot = &self.slots[idx];
            if slot.name_off == EMPTY_SLOT {
                let off = u32::try_from(self.names.len()).expect("graph name arena fits u32");
                let len = u32::try_from(name.len()).expect("graph name fits u32");
                self.names.push_str(name);
                let flags = (u16::from(meta.is_collective) * FLAG_COLLECTIVE)
                    | (u16::from(meta.is_prefill_kind) * FLAG_PREFILL_KIND)
                    | (u16::from(meta.is_complete_prefill) * FLAG_COMPLETE_PREFILL)
                    | (u16::from(meta.no_mtp) * FLAG_NO_MTP)
                    | (u16::from(meta.is_packed_or_piped) * FLAG_PACKED_OR_PIPED)
                    | (u16::from(meta.is_state_transfer) * FLAG_STATE_TRANSFER)
                    | (u16::from(meta.is_init_or_restore) * FLAG_INIT_OR_RESTORE)
                    | (u16::from(meta.is_first_resume) * FLAG_FIRST_RESUME)
                    | (u16::from(meta.any_resume) * FLAG_ANY_RESUME)
                    | (u16::from(meta.is_sampling_launch) * FLAG_SAMPLING_LAUNCH)
                    | (u16::from(meta.is_vision) * FLAG_VISION);
                self.slots[idx] = FlatSlot {
                    hash: h,
                    capacity: meta.capacity,
                    name_off: off,
                    name_len: len,
                    state_rows: meta.state_rows,
                    flags,
                };
                return;
            }
            if slot.hash == h && slot.name_len as usize == name.len() {
                let start = slot.name_off as usize;
                let end = start + slot.name_len as usize;
                if self.names.as_bytes()[start..end] == *name.as_bytes() {
                    if meta.any_resume {
                        self.slots[idx].flags |= FLAG_ANY_RESUME;
                    }
                    return;
                }
            }
            idx = (idx + 1) & mask;
        }
    }

    #[inline]
    fn get(&self, key: &str) -> Option<IndexedGraph> {
        let len = self.slots.len();
        if len == 0 {
            return None;
        }
        let key_bytes = key.as_bytes();
        let h = fx_hash_bytes(key_bytes);
        let mask = len - 1;
        let mut idx = (h as usize) & mask;
        let arena = self.names.as_bytes();
        loop {
            let slot = &self.slots[idx];
            if slot.name_off == EMPTY_SLOT {
                return None;
            }
            if slot.hash == h && slot.name_len as usize == key_bytes.len() {
                let start = slot.name_off as usize;
                if &arena[start..start + key_bytes.len()] == key_bytes {
                    return Some(slot.to_indexed());
                }
            }
            idx = (idx + 1) & mask;
        }
    }
}

/// Fast structural stamp over `contracts.model.graphs` so test mutations
/// (`.clear()`, `.push()`, `.retain()`, or replacing the vector) trigger an
/// immediate index rebuild with ~1.5 ns overhead on real 171-graph packages.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::serve) struct GraphTableStamp {
    ptr: usize,
    len: usize,
    sig: u64,
}

impl GraphTableStamp {
    #[inline]
    pub(in crate::serve) fn compute(graphs: &[ember_core::GraphContract]) -> Self {
        let len = graphs.len();
        let sig = if len == 0 {
            0
        } else if len <= 16 {
            let mut h = len as u64;
            for g in graphs {
                let bytes = g.name.as_bytes();
                let ends = u64::from(bytes.first().copied().unwrap_or(0))
                    | (u64::from(bytes.last().copied().unwrap_or(0)) << 8)
                    | (g.kind << 16);
                h = fx_mix_u64(h, g.name.as_ptr() as usize as u64);
                h = fx_mix_u64(
                    h,
                    (g.name.len() as u64).rotate_left(32)
                        ^ ends
                        ^ g.state_rows_per_request.rotate_left(7),
                );
            }
            h
        } else {
            let first = &graphs[0];
            let last = &graphs[len - 1];
            (first.name.as_ptr() as usize as u64)
                ^ (first.name.len() as u64).rotate_left(13)
                ^ first.kind.rotate_left(29)
                ^ (last.name.as_ptr() as usize as u64).rotate_left(7)
                ^ (last.name.len() as u64).rotate_left(21)
                ^ last.kind.rotate_left(37)
        };
        Self {
            ptr: graphs.as_ptr() as usize,
            len,
            sig,
        }
    }
}

/// Fast structural stamp for `completion_frame_count(plan)`.
#[derive(Clone, Copy, PartialEq, Eq)]
struct CompletionFramesStamp {
    buffers_ptr: usize,
    buffers_len: usize,
    cr_idx: usize,
    shape_len: usize,
    shape: [u64; 3],
}

/// Pre-computed per-graph facts (first-wins on duplicate names to match
/// `graphs.iter().find(|g| g.name == name)`).
#[derive(Clone, Copy)]
pub(in crate::serve) struct IndexedGraph {
    pub(in crate::serve) is_collective: bool,
    pub(in crate::serve) is_prefill_kind: bool,
    pub(in crate::serve) is_complete_prefill: bool,
    pub(in crate::serve) capacity: usize,
    pub(in crate::serve) no_mtp: bool,
    pub(in crate::serve) is_packed_or_piped: bool,
    pub(in crate::serve) is_state_transfer: bool,
    pub(in crate::serve) is_init_or_restore: bool,
    pub(in crate::serve) is_first_resume: bool,
    pub(in crate::serve) any_resume: bool,
    pub(in crate::serve) is_sampling_launch: bool,
    pub(in crate::serve) is_vision: bool,
    pub(in crate::serve) state_rows: u32,
}

struct UpcastTarget {
    name: Box<str>,
    cap: usize,
}

/// Lazily-built per-rank DP-EP graph metadata index stored on `WideStage`.
#[derive(Default)]
pub(in crate::serve) struct DpEpGraphIndex {
    stamp: Option<GraphTableStamp>,
    empty: bool,
    by_name: FlatGraphMap,
    /// Pre-filtered wide single-lane upcast candidates in exact contract order,
    /// indexed by `[usize::from(complete)][usize::from(no_mtp)]`.
    wide_upcast_targets: [[Vec<UpcastTarget>; 2]; 2],
    /// Declared wide DP-EP co-execution prefill graphs (`coexec_prefill{T}[-no-mtp]`),
    /// indexed by `[usize::from(no_mtp)]`, sorted & deduplicated by `(cap, name)`.
    wide_coexec_prefills: [Vec<UpcastTarget>; 2],
    /// Sampling targets must not deduplicate against same-capacity prefix graphs.
    wide_coexec_terminals: [Vec<UpcastTarget>; 2],
    /// Wide single-strip packed co-execution terminals
    /// (`coexec_packed_terminal_prefill-b{B}-w{W}-p{P}[-no-mtp]`, `recipes#92`),
    /// kept strictly off the native homogeneous trigger list.
    wide_coexec_packed_terminals: Vec<crate::prefill_batch::BatchGraph>,
    /// Declared wide `CP4-EP4` context-parallel prefill graphs (`cp4_prefill{T}[-no-mtp]`),
    /// indexed by `[usize::from(no_mtp)]`, sorted & deduplicated by `(cap, name)`.
    wide_cp4_prefills: [Vec<UpcastTarget>; 2],
    /// Sampling CP4 graphs are lockstep closers, never encoder or single-rank offers.
    cp4_terminals: [Vec<UpcastTarget>; 2],
    /// Declared wide `DP2-CP2-EP4` context-parallel prefill graphs (`cp2_prefill{T}[-no-mtp]`),
    /// indexed by `[usize::from(no_mtp)]`, sorted & deduplicated by `(cap, name)`.
    wide_cp2_prefills: [Vec<UpcastTarget>; 2],
    /// Single-strip CP2 pairs may overlap decode, unlike the ordinary CP2 ladder.
    wide_coexec_cp2_prefills: [Vec<UpcastTarget>; 2],
    /// Declared wide dense decode graphs (`kind::DECODE && !narrow`), stably
    /// sorted and deduplicated by width so `partition_point` picks the first
    /// minimum covering graph in exact contract order.
    wide_dense_decode: Vec<(usize, Box<str>)>,
    /// Declared wide non-collective batched exact-resume graphs
    /// (`kind::RESUME && !narrow`, width `>= 2`), sorted and deduplicated by
    /// `(width, name)` so `select_wide_batched_resume` picks the smallest
    /// covering `resume{B}` in `O(log K)`.
    wide_batched_resume: Vec<(usize, Box<str>)>,
    /// Whether any declared wide batched `resume{B}` (`B >= 2`) binds shared
    /// sampling inputs across its batch rows.
    wide_batched_resume_shared_sampling: bool,
    /// Pre-sorted narrow single-lane prefill ladders indexed by
    /// `[usize::from(is_final)][usize::from(no_mtp)]`, sorted & deduped by
    /// `(cap, name)` for `O(log K)` `narrow_prefill_graph_for` lookups.
    narrow_prefill_ladders: [[Vec<(usize, Box<str>)>; 2]; 2],
    /// Maximum capacity across declared non-packed, non-piped `narrow-*`
    /// prefill graphs (`narrow_max_prefill_chunk`).
    narrow_max_prefill_chunk: Option<usize>,
    /// Cheapest declared wide single-lane complete prefill and encoder-only
    /// prefill fallback graphs (`dp_ep_zero_live_graphs`).
    wide_zero_live_prefill_full: Option<Arc<str>>,
    wide_zero_live_encoder: Option<Arc<str>>,
    has_wide_terminals: bool,
    has_narrow_terminals: bool,
    wide_terminal_bases: HashSet<Box<str>, FxBuildHasher>,
    narrow_terminal_bases: HashSet<Box<str>, FxBuildHasher>,
    completion_stamp: Option<CompletionFramesStamp>,
    completion_frames: i64,
}

impl DpEpGraphIndex {
    #[inline]
    pub(in crate::serve) fn matches_stamp(&self, stamp: GraphTableStamp) -> bool {
        self.stamp == Some(stamp)
    }

    pub(in crate::serve) fn rebuild(
        &mut self,
        graphs: &[ember_core::GraphContract],
        stamp: GraphTableStamp,
    ) {
        self.by_name.reset(graphs.len());
        for group in &mut self.wide_upcast_targets {
            for list in group {
                list.clear();
            }
        }
        for list in self
            .wide_coexec_prefills
            .iter_mut()
            .chain(&mut self.wide_coexec_terminals)
        {
            list.clear();
        }
        self.wide_coexec_packed_terminals.clear();
        for list in self
            .wide_cp4_prefills
            .iter_mut()
            .chain(&mut self.cp4_terminals)
        {
            list.clear();
        }
        for list in self
            .wide_cp2_prefills
            .iter_mut()
            .chain(&mut self.wide_coexec_cp2_prefills)
        {
            list.clear();
        }
        for group in &mut self.narrow_prefill_ladders {
            for list in group {
                list.clear();
            }
        }
        self.wide_dense_decode.clear();
        self.wide_batched_resume.clear();
        self.wide_batched_resume_shared_sampling = false;
        self.narrow_max_prefill_chunk = None;
        self.wide_zero_live_prefill_full = None;
        self.wide_zero_live_encoder = None;
        self.wide_terminal_bases.clear();
        self.narrow_terminal_bases.clear();
        self.has_wide_terminals = false;
        self.has_narrow_terminals = false;
        self.empty = graphs.is_empty();

        // Pass 1: collect wide and narrow non-packed terminal prefill bases so
        // every graph's `is_complete_prefill` resolves in O(1) without an O(G)
        // inner scan.
        for g in graphs {
            if g.kind != kind::TERMINAL_PREFILL
                || is_cp_prefill(&g.name)
                || is_coexec_prefill(&g.name)
            {
                continue;
            }
            if let Some(tail) = ember_core::strip_narrow_graph_prefix(&g.name) {
                if !is_packed_prefill(tail) {
                    self.has_narrow_terminals = true;
                    if let Some(base) = tail.strip_prefix("terminal_") {
                        self.narrow_terminal_bases.insert(base.into());
                    }
                }
            } else if ember_core::is_served_graph_name(&g.name) && !is_packed_prefill(&g.name) {
                self.has_wide_terminals = true;
                if let Some(base) = g.name.strip_prefix("terminal_") {
                    self.wide_terminal_bases.insert(base.into());
                }
            }
        }

        // Pass 2: populate per-name lookup (first-wins), wide upcast target
        // buckets (exact contract order), wide dense decode ladder, narrow
        // prefill ladders, and wide zero-live fallback graphs.
        let mut best_wide_full: Option<(usize, &str)> = None;
        let mut best_wide_enc: Option<(usize, &str)> = None;
        let mut coexec_packed_names: Vec<&str> = Vec::new();
        for g in graphs {
            let is_served = ember_core::is_served_graph_name(&g.name);
            let narrow_tail = ember_core::strip_narrow_graph_prefix(&g.name);
            let is_narrow = narrow_tail.is_some();
            let logical = narrow_tail
                .or_else(|| g.name.strip_prefix(ember_core::NARROW_GRAPH_PREFIX))
                .unwrap_or(&g.name);
            let is_prefill_kind = kind::is_prefill(g.kind);
            let is_coexec = !is_narrow && is_coexec_prefill(&g.name);
            let coexec_cp2_family = logical.starts_with("coexec_cp2_prefill");
            let cp_spec = if is_narrow {
                None
            } else {
                cp_prefill_spec(&g.name)
            };
            let is_packed_or_piped = is_packed_prefill(logical) || is_piped_prefill(logical);
            let no_mtp = g.name.ends_with("-no-mtp");
            let cap = if is_prefill_kind {
                parse_prefill_capacity(&g.name)
            } else {
                0
            };

            let is_complete = if let Some(tail) = narrow_tail {
                if is_packed_prefill(tail) {
                    false
                } else {
                    match g.kind {
                        kind::TERMINAL_PREFILL => true,
                        kind::PREFILL => {
                            !self.has_narrow_terminals
                                || (!is_piped_prefill(tail)
                                    && !self.narrow_terminal_bases.contains(tail))
                        }
                        _ => false,
                    }
                }
            } else if coexec_cp2_family {
                false
            } else if cp_spec.is_some() {
                is_served
                    && g.kind == kind::TERMINAL_PREFILL
                    && crate::prefill_policy::cp4_terminal_prefill_capacity(&g.name).is_some()
            } else if !is_served || is_packed_prefill(logical) {
                false
            } else if is_coexec {
                g.kind == kind::TERMINAL_PREFILL
                    && crate::prefill_policy::is_coexec_terminal_prefill(&g.name)
            } else {
                match g.kind {
                    kind::TERMINAL_PREFILL => true,
                    kind::PREFILL => {
                        !self.has_wide_terminals
                            || (!is_piped_prefill(&g.name)
                                && !self.wide_terminal_bases.contains(g.name.as_str()))
                    }
                    _ => false,
                }
            };

            if let Some(tail) = narrow_tail {
                if is_prefill_kind && !is_packed_prefill(tail) && !is_piped_prefill(tail) {
                    let narrow_cap = parse_prefill_capacity(tail);
                    if narrow_cap > 0 {
                        self.narrow_max_prefill_chunk = Some(
                            self.narrow_max_prefill_chunk
                                .map_or(narrow_cap, |m| m.max(narrow_cap)),
                        );
                        let tail_no_mtp = usize::from(tail.ends_with("-no-mtp"));
                        self.narrow_prefill_ladders[0][tail_no_mtp]
                            .push((narrow_cap, g.name.as_str().into()));
                        if is_complete {
                            self.narrow_prefill_ladders[1][tail_no_mtp]
                                .push((narrow_cap, g.name.as_str().into()));
                        }
                    }
                }
            } else if coexec_cp2_family {
                // Reserve the family even for a malformed descriptor: it must
                // never fall through to an ordinary upcast or zero-live anchor.
                if is_served && g.kind == kind::PREFILL && is_coexec_cp2_prefill(&g.name) {
                    self.wide_coexec_cp2_prefills[usize::from(no_mtp)].push(UpcastTarget {
                        name: g.name.as_str().into(),
                        cap,
                    });
                }
            } else if is_served && is_prefill_kind && is_coexec {
                let targets = if is_complete {
                    Some(&mut self.wide_coexec_terminals)
                } else if g.kind == kind::PREFILL
                    && !crate::prefill_policy::is_coexec_terminal_prefill(&g.name)
                {
                    Some(&mut self.wide_coexec_prefills)
                } else {
                    None
                };
                if let Some(targets) = targets {
                    targets[usize::from(no_mtp)].push(UpcastTarget {
                        name: g.name.as_str().into(),
                        cap,
                    });
                }
            } else if let Some((cp_group, cp_cap)) =
                cp_spec.filter(|_| is_served && is_prefill_kind)
            {
                let target = UpcastTarget {
                    name: g.name.as_str().into(),
                    cap: cp_cap,
                };
                if is_complete {
                    self.cp4_terminals[usize::from(no_mtp)].push(target);
                } else if crate::prefill_policy::cp_encoder_prefill_spec(&g.name).is_some() {
                    match cp_group {
                        4 => self.wide_cp4_prefills[usize::from(no_mtp)].push(target),
                        2 => self.wide_cp2_prefills[usize::from(no_mtp)].push(target),
                        _ => {}
                    }
                }
            } else if is_served
                && g.kind == kind::TERMINAL_PREFILL
                && crate::prefill_policy::is_coexec_packed_terminal_prefill(&g.name)
            {
                if !coexec_packed_names.contains(&g.name.as_str()) {
                    coexec_packed_names.push(&g.name);
                }
            } else if is_served && is_prefill_kind && !is_packed_or_piped {
                self.wide_upcast_targets[usize::from(is_complete)][usize::from(no_mtp)].push(
                    UpcastTarget {
                        name: g.name.as_str().into(),
                        cap,
                    },
                );
                if is_complete {
                    if best_wide_full.is_none_or(|(bc, bn)| (cap, g.name.as_str()) < (bc, bn)) {
                        best_wide_full = Some((cap, g.name.as_str()));
                    }
                } else if g.kind == kind::PREFILL
                    && best_wide_enc.is_none_or(|(bc, bn)| (cap, g.name.as_str()) < (bc, bn))
                {
                    best_wide_enc = Some((cap, g.name.as_str()));
                }
            }

            let is_cp_decode_graph = is_cp_decode(&g.name);
            if is_served && g.kind == kind::DECODE && !is_narrow && !is_cp_decode_graph {
                let width = crate::decode_batch::graph_width(&g.name)
                    .map_or_else(|| parse_prefill_capacity(&g.name), |w| w as usize);
                self.wide_dense_decode.push((width, g.name.as_str().into()));
            } else if is_served && g.kind == kind::RESUME && !is_narrow && !is_cp_decode_graph {
                let width = g
                    .name
                    .strip_prefix("resume")
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(0);
                if width >= 2 {
                    if crate::contract_stage::has_shared_sampling_input(g) {
                        self.wide_batched_resume_shared_sampling = true;
                    }
                    self.wide_batched_resume
                        .push((width, g.name.as_str().into()));
                }
            }

            let is_vision = g.kind == kind::VISION;
            let is_collective = !matches!(
                g.kind,
                kind::INIT | kind::RESTORE | kind::SNAPSHOT | kind::RESUME | kind::VISION
            );
            let is_state_transfer = matches!(g.kind, kind::INIT | kind::RESTORE | kind::SNAPSHOT);
            let is_init_or_restore = matches!(g.kind, kind::INIT | kind::RESTORE);
            let is_resume = g.kind == kind::RESUME;
            let is_sampling_launch = match g.kind {
                kind::PREFILL => is_complete,
                kind::DECODE
                | kind::RESUME
                | kind::SPECULATIVE
                | kind::SCORED_PREFILL
                | kind::TERMINAL_PREFILL => true,
                _ => false,
            };
            let state_rows = u32::try_from(g.state_rows_per_request).unwrap_or(u32::MAX);
            let capacity = if is_prefill_kind {
                cap
            } else {
                parse_prefill_capacity(&g.name)
            };
            self.by_name.insert_first(
                &g.name,
                IndexedGraph {
                    is_collective,
                    is_prefill_kind,
                    is_complete_prefill: is_complete,
                    capacity,
                    no_mtp,
                    is_packed_or_piped,
                    is_state_transfer,
                    is_init_or_restore,
                    is_first_resume: is_resume,
                    any_resume: is_resume,
                    is_sampling_launch,
                    is_vision,
                    state_rows,
                },
            );
        }

        // Stable sort + dedup preserves contract order for equal widths so the
        // first declared graph at the minimum covering width wins.
        self.wide_dense_decode.sort_by_key(|(w, _)| *w);
        self.wide_dense_decode.dedup_by_key(|(w, _)| *w);
        self.wide_batched_resume
            .sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        self.wide_batched_resume.dedup_by_key(|(w, _)| *w);
        for group in &mut self.narrow_prefill_ladders {
            for ladder in group {
                ladder.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                ladder.dedup_by_key(|(cap, _)| *cap);
            }
        }
        for list in self
            .wide_coexec_prefills
            .iter_mut()
            .chain(&mut self.wide_coexec_terminals)
        {
            list.sort_by(|a, b| a.cap.cmp(&b.cap).then_with(|| a.name.cmp(&b.name)));
            list.dedup_by_key(|t| t.cap);
        }
        for list in self
            .wide_cp4_prefills
            .iter_mut()
            .chain(&mut self.cp4_terminals)
        {
            list.sort_by(|a, b| a.cap.cmp(&b.cap).then_with(|| a.name.cmp(&b.name)));
            list.dedup_by_key(|t| t.cap);
        }
        for list in self
            .wide_cp2_prefills
            .iter_mut()
            .chain(&mut self.wide_coexec_cp2_prefills)
        {
            list.sort_by(|a, b| a.cap.cmp(&b.cap).then_with(|| a.name.cmp(&b.name)));
            list.dedup_by_key(|t| t.cap);
        }
        if !coexec_packed_names.is_empty() {
            let has_plain = coexec_packed_names.iter().any(|n| !n.ends_with("-no-mtp"));
            let has_no_mtp = coexec_packed_names.iter().any(|n| n.ends_with("-no-mtp"));
            for name in coexec_packed_names {
                let no_mtp = name.ends_with("-no-mtp");
                let speculation_enabled = if has_plain && has_no_mtp {
                    Some(!no_mtp)
                } else if no_mtp {
                    Some(false)
                } else {
                    None
                };
                if let Some(bg) = crate::prefill_batch::BatchGraph::coexec_packed_terminal_from_name(
                    name,
                    speculation_enabled,
                ) {
                    self.wide_coexec_packed_terminals.push(bg);
                }
            }
            self.wide_coexec_packed_terminals.sort_by(|a, b| {
                a.tokens
                    .cmp(&b.tokens)
                    .then_with(|| a.batch.cmp(&b.batch))
                    .then_with(|| a.name.cmp(&b.name))
            });
        }
        self.wide_zero_live_prefill_full = best_wide_full.map(|(_, n)| Arc::<str>::from(n));
        self.wide_zero_live_encoder = best_wide_enc.map(|(_, n)| Arc::<str>::from(n));
        self.stamp = Some(stamp);
    }

    /// Resolve all pre-indexed DP-EP predicates for `graph` in one lookup
    /// (falling back cleanly to the exact undeclared semantics when absent).
    #[inline]
    pub(in crate::serve) fn resolve(&self, graph: &str) -> IndexedGraph {
        let is_narrow =
            ember_core::is_narrow_graph_name(graph) || ember_core::is_cp_decode_graph_name(graph);
        if let Some(meta) = self.by_name.get(graph) {
            return IndexedGraph {
                is_collective: is_narrow || meta.is_collective,
                ..meta
            };
        }
        IndexedGraph {
            is_collective: is_narrow || !self.empty || is_ep_collective_graph(graph),
            is_prefill_kind: self.empty,
            is_complete_prefill: self.undeclared_is_complete_prefill(graph, is_narrow),
            capacity: parse_prefill_capacity(graph),
            no_mtp: graph.ends_with("-no-mtp"),
            is_packed_or_piped: is_packed_prefill(graph) || is_piped_prefill(graph),
            is_state_transfer: true,
            is_init_or_restore: graph.starts_with("init") || graph.starts_with("restore"),
            is_first_resume: false,
            any_resume: false,
            is_sampling_launch: undeclared_is_sampling_launch(graph),
            is_vision: !is_narrow && graph.starts_with("vision"),
            state_rows: 0,
        }
    }

    /// Exact `O(1)` equivalent of [`Serving::narrow_max_prefill_chunk`].
    #[inline]
    pub(in crate::serve) fn narrow_max_prefill_chunk(&self) -> Option<usize> {
        self.narrow_max_prefill_chunk
    }

    /// Whether a non-sampling prefill report explicitly requires complete
    /// (all-layer YOCO decoder + draft) execution — i.e., the catalog splits
    /// encoder-only vs terminal prefills for `graph`'s mode and `graph` is a
    /// complete prefill (`terminal_prefill*` or a small complete `prefill*`
    /// with no `terminal_` twin, as staged ahead of mid-ladder `snapshot*`).
    ///
    /// Such rungs must never be downgraded to encoder-only packed, CP4,
    /// co-execution, or Narrow prefill graphs before the snapshot captures
    /// decoder sliding-window and draft state.
    #[inline]
    pub(in crate::serve) fn requires_complete_non_sampling_prefill(
        &self,
        graph: &str,
        sample: bool,
    ) -> bool {
        if sample {
            return false;
        }
        let is_narrow =
            ember_core::is_narrow_graph_name(graph) || ember_core::is_cp_decode_graph_name(graph);
        let has_split = if is_narrow {
            self.has_narrow_terminals
        } else {
            self.has_wide_terminals
        };
        has_split && self.resolve(graph).is_complete_prefill
    }

    /// Exact `O(log K)` equivalent of [`Serving::narrow_prefill_graph_for`].
    #[inline]
    pub(in crate::serve) fn narrow_prefill_graph_for(
        &self,
        tokens: usize,
        is_final: bool,
        no_mtp: bool,
    ) -> Option<&str> {
        let wanted = tokens.max(1);
        let ladder = &self.narrow_prefill_ladders[usize::from(is_final)][usize::from(no_mtp)];
        let idx = ladder.partition_point(|(cap, _)| *cap < wanted);
        ladder.get(idx).map(|(_, name)| name.as_ref())
    }

    /// Cheapest declared wide single-lane complete prefill fallback graph.
    #[inline]
    pub(in crate::serve) fn wide_zero_live_prefill_full(&self) -> Option<&Arc<str>> {
        self.wide_zero_live_prefill_full.as_ref()
    }

    /// Cheapest declared wide single-lane encoder-only prefill fallback graph.
    #[inline]
    pub(in crate::serve) fn wide_zero_live_encoder(&self) -> Option<&Arc<str>> {
        self.wide_zero_live_encoder.as_ref()
    }

    /// Prefix support also gates prefill evacuation; a terminal-only export
    /// cannot make progress on a long encoder chunk.
    #[inline]
    pub(in crate::serve) fn has_wide_coexec_prefills(&self) -> bool {
        !self.wide_coexec_prefills[0].is_empty() || !self.wide_coexec_prefills[1].is_empty()
    }

    #[inline]
    pub(super) fn has_wide_coexec_terminals(&self) -> bool {
        !self.wide_coexec_terminals[0].is_empty() || !self.wide_coexec_terminals[1].is_empty()
    }

    #[inline]
    pub(in crate::serve) fn wide_coexec_packed_terminals(
        &self,
    ) -> &[crate::prefill_batch::BatchGraph] {
        &self.wide_coexec_packed_terminals
    }

    /// One whole sampling window, never a prefix. Offset the fused collector's
    /// position by the prefix ladder length so equal capacities stay distinct.
    pub(super) fn coexec_terminal_target(
        &self,
        tokens: usize,
        no_mtp: bool,
        max_cap: usize,
        refused: &BTreeSet<String>,
    ) -> Option<(usize, &str, usize)> {
        let nm = usize::from(no_mtp);
        self.wide_coexec_terminals[nm]
            .iter()
            .enumerate()
            .find(|(_, t)| {
                t.cap >= tokens && t.cap <= max_cap && !refused.contains(t.name.as_ref())
            })
            .map(|(i, t)| {
                (
                    self.wide_coexec_prefills[nm].len() + i,
                    t.name.as_ref(),
                    t.cap,
                )
            })
    }

    /// Iterate every non-refused wide `coexec_prefill{T}[-no-mtp]` graph
    /// eligible to advance a non-terminal prefill rung of `tokens` tokens with
    /// `T <= max_cap` (when `max_cap > 0`), ascending by capacity:
    ///
    /// - Every bucket strictly smaller than `tokens` (`T < tokens`) is emitted
    ///   as a zero-padding sub-chunk `(name, cap = T, run_tokens = T)` so
    ///   `CoexecItlPacer` can dynamically pace cold long-context rungs down to
    ///   `512`/`1024`/`2048` under sibling decode contention (or keep
    ///   co-executing when `max_cap < tokens`).
    /// - The first non-refused bucket covering the full rung (`T >= tokens`) is
    ///   emitted as `(name, cap = T, run_tokens = tokens)` and terminates the
    ///   iteration so larger padded buckets are never offered needlessly.
    #[inline]
    pub(in crate::serve) fn for_each_wide_coexec_prefill_indexed(
        &self,
        tokens: usize,
        no_mtp: bool,
        max_cap: usize,
        refused: &BTreeSet<String>,
        mut f: impl FnMut(usize, &str, usize, usize),
    ) {
        if tokens == 0 {
            return;
        }
        let targets = &self.wide_coexec_prefills[usize::from(no_mtp)];
        for (target_idx, target) in targets.iter().enumerate() {
            if max_cap > 0 && target.cap > max_cap {
                break;
            }
            if !refused.is_empty() && refused.contains(target.name.as_ref()) {
                continue;
            }
            if target.cap < tokens {
                f(target_idx, target.name.as_ref(), target.cap, target.cap);
            } else {
                f(target_idx, target.name.as_ref(), target.cap, tokens);
                break;
            }
        }
    }

    #[inline]
    #[cfg_attr(not(test), allow(dead_code))]
    pub(in crate::serve) fn for_each_wide_coexec_prefill_for(
        &self,
        tokens: usize,
        no_mtp: bool,
        max_cap: usize,
        refused: &BTreeSet<String>,
        mut f: impl FnMut(&str, usize, usize),
    ) {
        self.for_each_wide_coexec_prefill_indexed(
            tokens,
            no_mtp,
            max_cap,
            refused,
            |_, name, cap, run_tokens| f(name, cap, run_tokens),
        );
    }

    /// Return `Some((capacity, run_tokens))` iff `graph` is emitted by
    /// [`Self::for_each_wide_coexec_prefill_for`] for `(tokens, no_mtp, max_cap, refused)`,
    /// guaranteeing exact offer-vs-execution parity across whole-rung and
    /// sub-chunked `coexec_prefill` launches.
    #[inline]
    pub(in crate::serve) fn wide_coexec_prefill_run_tokens(
        &self,
        graph: &str,
        tokens: usize,
        no_mtp: bool,
        max_cap: usize,
        refused: &BTreeSet<String>,
    ) -> Option<(usize, usize)> {
        if tokens == 0 {
            return None;
        }
        let targets = &self.wide_coexec_prefills[usize::from(no_mtp)];
        for target in targets {
            if max_cap > 0 && target.cap > max_cap {
                break;
            }
            if !refused.is_empty() && refused.contains(target.name.as_ref()) {
                continue;
            }
            if target.cap < tokens {
                if target.name.as_ref() == graph {
                    return Some((target.cap, target.cap));
                }
            } else {
                return (target.name.as_ref() == graph).then_some((target.cap, tokens));
            }
        }
        None
    }

    /// Smallest non-refused declared non-terminal wide single-lane prefill
    /// graph covering `tokens` (matching `no_mtp`), used to re-target the
    /// remaining slice of a dynamically sub-chunked non-terminal rung.
    #[inline]
    pub(in crate::serve) fn smallest_wide_non_terminal_prefill_for(
        &self,
        tokens: usize,
        no_mtp: bool,
        refused: &BTreeSet<String>,
    ) -> Option<&str> {
        if tokens == 0 {
            return None;
        }
        let targets = &self.wide_upcast_targets[0][usize::from(no_mtp)];
        let mut best: Option<(usize, &str)> = None;
        for target in targets {
            if !refused.is_empty() && refused.contains(target.name.as_ref()) {
                continue;
            }
            if target.cap >= tokens && best.is_none_or(|(best_cap, _)| target.cap < best_cap) {
                best = Some((target.cap, target.name.as_ref()));
            }
        }
        best.map(|(_, name)| name)
    }

    /// Smallest non-refused wide complete/terminal prefill graph covering
    /// `tokens` (used when dynamically sub-chunking a two-strip TBO terminal
    /// rung onto `coexec_prefill{C}` so the `>= TERMINAL_PREFILL_MIN_TOKENS`
    /// remainder lands on a single-strip `prefill256`/`terminal_prefill512`
    /// or smaller `terminal_prefill*` rung).
    #[inline]
    pub(in crate::serve) fn smallest_wide_complete_prefill_for(
        &self,
        tokens: usize,
        no_mtp: bool,
        refused: &BTreeSet<String>,
    ) -> Option<&str> {
        if tokens == 0 {
            return None;
        }
        let targets = &self.wide_upcast_targets[1][usize::from(no_mtp)];
        let mut best: Option<(usize, &str)> = None;
        for target in targets {
            if !refused.is_empty() && refused.contains(target.name.as_ref()) {
                continue;
            }
            if target.cap >= tokens && best.is_none_or(|(best_cap, _)| target.cap < best_cap) {
                best = Some((target.cap, target.name.as_ref()));
            }
        }
        best.map(|(_, name)| name)
    }

    /// Keep short tails on TP4. Require over half a bucket live so a missing
    /// 2048 rung cannot upcast a 2048-token turn to a padded 4096 launch.
    pub(in crate::serve) fn cp4_terminal_for(
        &self,
        remaining: usize,
        max_cap: usize,
        no_mtp: bool,
    ) -> Option<&str> {
        self.cp4_terminals[usize::from(no_mtp)]
            .iter()
            .find(|t| remaining > t.cap / 2 && remaining <= t.cap && t.cap <= max_cap)
            .map(|t| t.name.as_ref())
    }

    /// Whether the package declares any wide `CP4-EP4` (`cp4_prefill{T}[-no-mtp]`) graphs.
    #[inline]
    pub(in crate::serve) fn has_wide_cp4_prefills(&self) -> bool {
        !self.wide_cp4_prefills[0].is_empty() || !self.wide_cp4_prefills[1].is_empty()
    }

    /// Whether the package declares any wide `DP2-CP2-EP4` (`cp2_prefill{T}[-no-mtp]`) graphs.
    #[inline]
    pub(in crate::serve) fn has_wide_cp2_prefills(&self) -> bool {
        !self.wide_cp2_prefills[0].is_empty() || !self.wide_cp2_prefills[1].is_empty()
    }

    #[inline]
    pub(super) fn has_wide_coexec_cp2_prefills(&self) -> bool {
        self.wide_coexec_cp2_prefills.iter().any(|v| !v.is_empty())
    }

    /// Mixed CP2 has its own signed capacity ladder, even when a homogeneous
    /// CP2 graph has the same width and MTP mode. Capacities are global.
    pub(super) fn wide_coexec_cp2_prefills_for<'a>(
        &'a self,
        no_mtp: bool,
        max_cap: usize,
        refused: &'a BTreeSet<String>,
    ) -> impl Iterator<Item = (&'a str, usize)> {
        let targets = &self.wide_coexec_cp2_prefills[usize::from(no_mtp)];
        let end = targets.partition_point(|t| t.cap <= max_cap);
        targets[..end]
            .iter()
            .rev()
            .filter(move |t| !refused.contains(t.name.as_ref()))
            .map(|t| (t.name.as_ref(), t.cap))
    }

    /// Largest non-refused `cp{cp_group}_prefill{T}[-no-mtp]` graph whose
    /// capacity is strictly `< remaining` (preserving a positive final chunk
    /// for `terminal_prefill*`) and `<= max_cap` (when `max_cap > 0`).
    #[inline]
    pub(in crate::serve) fn widest_non_terminal_cp_prefill_for(
        &self,
        cp_group: usize,
        remaining: usize,
        no_mtp: bool,
        max_cap: usize,
        refused: &BTreeSet<String>,
    ) -> Option<(&str, usize)> {
        if remaining <= 1 {
            return None;
        }
        let targets = match cp_group {
            4 => &self.wide_cp4_prefills[usize::from(no_mtp)],
            2 => &self.wide_cp2_prefills[usize::from(no_mtp)],
            _ => return None,
        };
        let upper = if max_cap > 0 {
            remaining.saturating_sub(1).min(max_cap)
        } else {
            remaining.saturating_sub(1)
        };
        for target in targets.iter().rev() {
            if target.cap <= upper
                && (refused.is_empty() || !refused.contains(target.name.as_ref()))
            {
                return Some((target.name.as_ref(), target.cap));
            }
        }
        None
    }

    /// Smallest declared non-refused `cp{cp_group}_prefill{T}[-no-mtp]` graph
    /// with `min_cap <= T <= max_cap`, returning `(name, cap, smallest_declared_cap)`.
    ///
    /// Used by Narrow partial-live CP4 tail coalescing to map an encoder tail
    /// `enc <= cap` onto the tightest CP4 bucket without requiring `cap < remaining`.
    #[inline]
    pub(in crate::serve) fn smallest_cp_prefill_covering(
        &self,
        cp_group: usize,
        min_cap: usize,
        max_cap: usize,
        no_mtp: bool,
        refused: &BTreeSet<String>,
    ) -> Option<(&str, usize, usize)> {
        if min_cap == 0 || max_cap < min_cap {
            return None;
        }
        let targets = match cp_group {
            4 => &self.wide_cp4_prefills[usize::from(no_mtp)],
            2 => &self.wide_cp2_prefills[usize::from(no_mtp)],
            _ => return None,
        };
        let smallest_declared = targets
            .iter()
            .find(|t| refused.is_empty() || !refused.contains(t.name.as_ref()))?
            .cap;
        for target in targets {
            if target.cap > max_cap {
                break;
            }
            if target.cap >= min_cap
                && (refused.is_empty() || !refused.contains(target.name.as_ref()))
            {
                return Some((target.name.as_ref(), target.cap, smallest_declared));
            }
        }
        None
    }

    /// Largest usable (non-refused, `<= max_cap` when `max_cap > 0`) capacity
    /// declared for `(cp_group, no_mtp)`, or `0` if none is usable. Any lane
    /// with `remaining > cap` saturates every usable CP bucket for that arm.
    #[inline]
    pub(in crate::serve) fn wide_cp_max_usable_cap(
        &self,
        cp_group: usize,
        no_mtp: bool,
        max_cap: usize,
        refused: &BTreeSet<String>,
    ) -> usize {
        let targets = match cp_group {
            4 => &self.wide_cp4_prefills[usize::from(no_mtp)],
            2 => &self.wide_cp2_prefills[usize::from(no_mtp)],
            _ => return 0,
        };
        for target in targets.iter().rev() {
            if (max_cap == 0 || target.cap <= max_cap)
                && (refused.is_empty() || !refused.contains(target.name.as_ref()))
            {
                return target.cap;
            }
        }
        0
    }

    /// Indexed variant of [`Self::for_each_non_terminal_cp_prefill_for`] passing
    /// each graph's stable table index alongside `(name, cap)` (widest first).
    #[inline]
    pub(in crate::serve) fn for_each_non_terminal_cp_prefill_indexed(
        &self,
        cp_group: usize,
        remaining: usize,
        no_mtp: bool,
        max_cap: usize,
        refused: &BTreeSet<String>,
        mut f: impl FnMut(usize, &str, usize),
    ) {
        if remaining <= 1 {
            return;
        }
        let targets = match cp_group {
            4 => &self.wide_cp4_prefills[usize::from(no_mtp)],
            2 => &self.wide_cp2_prefills[usize::from(no_mtp)],
            _ => return,
        };
        let upper = if max_cap > 0 {
            remaining.saturating_sub(1).min(max_cap)
        } else {
            remaining.saturating_sub(1)
        };
        for (target_idx, target) in targets.iter().enumerate().rev() {
            if target.cap <= upper
                && (refused.is_empty() || !refused.contains(target.name.as_ref()))
            {
                f(target_idx, target.name.as_ref(), target.cap);
            }
        }
    }

    /// Iterate every non-refused `cp{cp_group}_prefill{T}[-no-mtp]` graph whose
    /// capacity is strictly `< remaining` and `<= max_cap` (when `max_cap > 0`),
    /// widest first. Emitting all fitting CP buckets lets out-of-phase `CP2`
    /// pair owners intersect on a shared graph (e.g. `cp2_prefill4096`) when
    /// one prompt is >8k remaining and its sibling pair is in (4k, 8k].
    #[inline]
    #[cfg_attr(not(test), allow(dead_code))]
    pub(in crate::serve) fn for_each_non_terminal_cp_prefill_for(
        &self,
        cp_group: usize,
        remaining: usize,
        no_mtp: bool,
        max_cap: usize,
        refused: &BTreeSet<String>,
        mut f: impl FnMut(&str, usize),
    ) {
        self.for_each_non_terminal_cp_prefill_indexed(
            cp_group,
            remaining,
            no_mtp,
            max_cap,
            refused,
            |_, name, cap| f(name, cap),
        );
    }

    /// True iff `graph` is a declared, non-refused `cp{cp_group}_prefill{T}`
    /// fitting strictly `< remaining` and `<= max_cap` (when `max_cap > 0`).
    #[inline]
    pub(in crate::serve) fn has_non_terminal_cp_prefill(
        &self,
        cp_group: usize,
        graph: &str,
        remaining: usize,
        no_mtp: bool,
        max_cap: usize,
        refused: &BTreeSet<String>,
    ) -> bool {
        if remaining <= 1 {
            return false;
        }
        let targets = match cp_group {
            4 => &self.wide_cp4_prefills[usize::from(no_mtp)],
            2 => &self.wide_cp2_prefills[usize::from(no_mtp)],
            _ => return false,
        };
        let upper = if max_cap > 0 {
            remaining.saturating_sub(1).min(max_cap)
        } else {
            remaining.saturating_sub(1)
        };
        for target in targets.iter().rev() {
            if target.cap <= upper
                && target.name.as_ref() == graph
                && (refused.is_empty() || !refused.contains(target.name.as_ref()))
            {
                return true;
            }
        }
        false
    }

    /// Cheapest declared wide single-lane two-strip prefill fallback graph
    /// (`cap >= min_tokens && cap % 2 == 0`) for `complete` (`FullMainOnly`) or
    /// `!complete` (`EncoderOnly`) two-strip TBO heterogeneous waves.
    pub(in crate::serve) fn wide_zero_live_prefill_two_strip(
        &self,
        complete: bool,
        min_tokens: usize,
    ) -> Option<Arc<str>> {
        if min_tokens == 0 {
            return None;
        }
        let targets = &self.wide_upcast_targets[usize::from(complete)];
        targets[0]
            .iter()
            .chain(&targets[1])
            .filter(|t| t.cap >= min_tokens && t.cap.is_multiple_of(2))
            .min_by(|a, b| (a.cap, a.name.as_ref()).cmp(&(b.cap, b.name.as_ref())))
            .map(|t| Arc::<str>::from(t.name.as_ref()))
    }

    /// Exact `O(1)` equivalent of `serve::prefill::pipeline::is_state_transfer_graph`.
    #[inline]
    pub(in crate::serve) fn is_state_transfer(&self, graph: &str) -> bool {
        self.by_name.get(graph).is_none_or(|m| m.is_state_transfer)
    }

    /// Exact `O(1)` equivalent of the `init`/`restore` predicate in
    /// `skip_leading_owner_local_init_or_restore`.
    #[inline]
    pub(in crate::serve) fn is_init_or_restore(&self, graph: &str) -> bool {
        self.by_name.get(graph).map_or_else(
            || graph.starts_with("init") || graph.starts_with("restore"),
            |m| m.is_init_or_restore,
        )
    }

    /// Exact `O(1)` equivalent of `next_rung_is_resume` / `owner_exact_resume`
    /// graph-kind check.
    #[inline]
    pub(in crate::serve) fn is_resume_rung(&self, graph: &str) -> bool {
        graph.starts_with("resume") || self.by_name.get(graph).is_some_and(|m| m.is_first_resume)
    }

    /// Exact `O(1)` equivalent of `local_rungs::is_local_resume_graph`.
    #[inline]
    pub(in crate::serve) fn is_local_resume(&self, graph: &str) -> bool {
        !ember_core::is_narrow_graph_name(graph)
            && self.by_name.get(graph).is_some_and(|m| m.any_resume)
    }

    /// Narrowest wide non-collective `resume{B}` (`B >= 2`) covering `lanes`
    /// (clamping to the widest declared `resume{B}` when `lanes` exceeds it),
    /// returning `(batch_capacity, graph_name)`.
    #[inline]
    pub(in crate::serve) fn select_wide_batched_resume(
        &self,
        lanes: usize,
    ) -> Option<(usize, &str)> {
        if lanes < 2 || self.wide_batched_resume.is_empty() {
            return None;
        }
        let idx = self
            .wide_batched_resume
            .partition_point(|(b, _)| *b < lanes);
        let (cap, name) = self
            .wide_batched_resume
            .get(idx)
            .or_else(|| self.wide_batched_resume.last())?;
        Some((*cap, name.as_ref()))
    }

    /// Whether any declared wide batched `resume{B}` (`B >= 2`) graph binds
    /// shared sampling inputs across its batch rows.
    #[inline]
    pub(in crate::serve) fn wide_batched_resume_shared_sampling(&self) -> bool {
        self.wide_batched_resume_shared_sampling
    }

    /// Exact `O(1)` equivalent of `serve::transfer::is_sampling_launch`.
    #[inline]
    pub(in crate::serve) fn is_sampling_launch(&self, graph: &str) -> bool {
        self.by_name.get(graph).map_or_else(
            || undeclared_is_sampling_launch(graph),
            |m| m.is_sampling_launch,
        )
    }

    /// Exact `O(1)` lookup of `GraphContract::state_rows_per_request` (first-wins).
    #[inline]
    pub(in crate::serve) fn state_rows_per_request(
        &self,
        graph: &str,
        graphs: &[ember_core::GraphContract],
    ) -> Option<u64> {
        let meta = self.by_name.get(graph)?;
        if meta.state_rows < u32::MAX {
            Some(u64::from(meta.state_rows))
        } else {
            graphs
                .iter()
                .find(|g| g.name == graph)
                .map(|c| c.state_rows_per_request)
        }
    }

    /// Whether `graph` is a non-narrow rank-local vision encoder graph (`kind::VISION`).
    #[inline]
    pub(in crate::serve) fn is_vision(&self, graph: &str) -> bool {
        if ember_core::is_narrow_graph_name(graph) || ember_core::is_cp_decode_graph_name(graph) {
            return false;
        }
        if let Some(meta) = self.by_name.get(graph) {
            meta.is_vision
        } else {
            self.empty && graph.starts_with("vision")
        }
    }

    /// Exact `O(1)` equivalent of [`Serving::is_dp_ep_collective_graph`].
    #[inline]
    pub(in crate::serve) fn is_collective(&self, graph: &str) -> bool {
        if ember_core::is_narrow_graph_name(graph) || ember_core::is_cp_decode_graph_name(graph) {
            return true;
        }
        if let Some(meta) = self.by_name.get(graph) {
            meta.is_collective
        } else if !self.empty {
            true
        } else {
            is_ep_collective_graph(graph)
        }
    }

    /// Exact `O(1)` equivalent of the contract-catalog check in
    /// [`Serving::lane_report_packable`].
    #[inline]
    pub(in crate::serve) fn is_prefill_graph(&self, graph: &str) -> bool {
        if self.empty {
            return true;
        }
        self.by_name.get(graph).is_some_and(|m| m.is_prefill_kind)
    }

    #[inline]
    fn undeclared_is_complete_prefill(&self, graph: &str, is_narrow: bool) -> bool {
        let logical = ember_core::strip_narrow_graph_prefix(graph).unwrap_or(graph);
        if is_packed_prefill(logical) || is_coexec_prefill(graph) || is_cp_prefill(graph) {
            return false;
        }
        if logical.starts_with("terminal_") {
            return true;
        }
        if is_narrow {
            !self.has_narrow_terminals
                || (!is_piped_prefill(logical) && !self.narrow_terminal_bases.contains(logical))
        } else {
            !self.has_wide_terminals
                || (!is_piped_prefill(logical) && !self.wide_terminal_bases.contains(logical))
        }
    }

    /// Exact `O(log D)` equivalent of [`Serving::dp_ep_decode_graph`].
    #[inline]
    pub(in crate::serve) fn dense_decode_graph(&self, lanes: usize) -> Option<&str> {
        let wanted = lanes.max(1);
        let idx = self.wide_dense_decode.partition_point(|(w, _)| *w < wanted);
        self.wide_dense_decode
            .get(idx)
            .map(|(_, name)| name.as_ref())
    }

    /// Exact `O(targets)` equivalent of [`Serving::dp_ep_upcast_targets`],
    /// visiting compatible wider single-lane wide prefill graphs in contract
    /// order.
    #[cfg(test)]
    #[inline]
    pub(in crate::serve) fn for_each_wide_upcast_target(
        &self,
        planned_graph: &str,
        tokens: usize,
        planned_complete: bool,
        refused: &BTreeSet<String>,
        visit: impl FnMut(&str, usize),
    ) {
        let (planned_cap, planned_no_mtp, is_packed_or_piped) =
            match self.by_name.get(planned_graph) {
                Some(meta) => (meta.capacity, meta.no_mtp, meta.is_packed_or_piped),
                None => (
                    parse_prefill_capacity(planned_graph),
                    planned_graph.ends_with("-no-mtp"),
                    is_packed_prefill(planned_graph) || is_piped_prefill(planned_graph),
                ),
            };
        self.for_each_wide_upcast_target_meta(
            planned_graph,
            planned_cap,
            planned_no_mtp,
            is_packed_or_piped,
            tokens,
            planned_complete,
            refused,
            visit,
        );
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(in crate::serve) fn for_each_wide_upcast_target_meta(
        &self,
        planned_graph: &str,
        planned_cap: usize,
        planned_no_mtp: bool,
        is_packed_or_piped: bool,
        tokens: usize,
        planned_complete: bool,
        refused: &BTreeSet<String>,
        mut visit: impl FnMut(&str, usize),
    ) {
        if is_packed_or_piped {
            return;
        }
        let targets =
            &self.wide_upcast_targets[usize::from(planned_complete)][usize::from(planned_no_mtp)];
        let has_refused = !refused.is_empty();
        for target in targets {
            if target.cap > planned_cap
                && target.cap >= tokens
                && target.name.as_ref() != planned_graph
                && (!has_refused || !refused.contains(target.name.as_ref()))
            {
                visit(target.name.as_ref(), target.cap);
            }
        }
    }

    /// Read the cached `completion_records` frame count under a shared borrow
    /// if the structural stamp still matches `plan.buffers`.
    #[inline]
    pub(in crate::serve) fn cached_completion_frame_count(
        &self,
        plan: &ember_core::LoadPlan,
    ) -> Option<i64> {
        let stamp = self.completion_stamp?;
        let buffers = &plan.buffers;
        if buffers.as_ptr() as usize == stamp.buffers_ptr
            && buffers.len() == stamp.buffers_len
            && buffers.get(stamp.cr_idx).is_some_and(|b| {
                b.name == "completion_records"
                    && b.shape.len() == stamp.shape_len
                    && b.shape.as_slice() == &stamp.shape[..stamp.shape_len]
            })
        {
            Some(self.completion_frames)
        } else {
            None
        }
    }

    /// Recompute and cache `completion_frame_count(plan)` after a stamp miss.
    pub(in crate::serve) fn refresh_completion_frame_count(
        &mut self,
        plan: &ember_core::LoadPlan,
    ) -> i64 {
        let buffers = &plan.buffers;
        let found = buffers
            .iter()
            .enumerate()
            .find(|(_, b)| b.name == "completion_records");
        let Some((cr_idx, buffer)) = found else {
            self.completion_stamp = None;
            return 1;
        };
        let frames = ember_core::completion::RecordLayout::from_shape(&buffer.shape)
            .map_or(1, |layout| layout.frames())
            .max(1) as i64;
        if buffer.shape.len() <= 3 {
            let mut shape = [0u64; 3];
            shape[..buffer.shape.len()].copy_from_slice(&buffer.shape);
            self.completion_stamp = Some(CompletionFramesStamp {
                buffers_ptr: buffers.as_ptr() as usize,
                buffers_len: buffers.len(),
                cr_idx,
                shape_len: buffer.shape.len(),
                shape,
            });
            self.completion_frames = frames;
        } else {
            self.completion_stamp = None;
        }
        frames
    }
}

impl crate::serve::Serving {
    /// Resolve `(concurrency, is_spec, is_packed_prefill)` for a zero-live
    /// DP-EP collective graph.
    pub(in crate::serve) fn dp_ep_zero_live_graph_meta(&self, graph: &str) -> (u64, bool, bool) {
        let dense_width = crate::decode_batch::graph_width(graph);
        let spec_batch = if dense_width.is_none() {
            self.mtp_catalog
                .as_ref()
                .and_then(|cat| cat.all_graphs().find(|g| g.name == graph))
                .map(|g| g.graph.batch as u64)
        } else {
            None
        };
        let prefill_batch_cap = self
            .prefill_batches
            .iter()
            .find(|bg| bg.name == graph || bg.encoder_twin.as_deref() == Some(graph))
            .map(|bg| bg.batch);
        let concurrency = dense_width
            .map(u64::from)
            .or(spec_batch)
            .or(prefill_batch_cap)
            .unwrap_or(1)
            .max(1);
        (
            concurrency,
            spec_batch.is_some(),
            prefill_batch_cap.is_some(),
        )
    }

    /// Pack a zero-live DP-EP participant launch directly into
    /// `self.prefill_upload`'s pinned arena in ascending VA order with zero
    /// intermediate `Planned` / `FrameWrite` / `Vec<u8>` allocations.
    ///
    /// Returns `Ok(Some((seq, is_packed_prefill)))` when staged directly (with
    /// `self.submission` advanced to `seq`), or `Ok(None)` when the caller
    /// should fall back transparently to [`Self::plan_dp_ep_zero_live_stage`].
    pub(in crate::serve) fn try_pack_dp_ep_zero_live_direct(
        &mut self,
        graph: &str,
    ) -> anyhow::Result<Option<(i64, bool)>> {
        #[cfg(test)]
        if self.plan_override.is_some() || self.s.session.is_none() {
            return Ok(None);
        }
        let (concurrency, is_spec, is_packed_prefill) = self.dp_ep_zero_live_graph_meta(graph);
        let next_seq = self.submission.saturating_add(1);
        let Some((idx, stage)) =
            self.wide_stage
                .any_graph_stage(&self.contracts, &self.s.plan, graph, is_spec)
        else {
            return Ok(None);
        };
        let contract = &self.contracts.model.graphs[idx];
        if self
            .prefill_upload
            .pack_zero_live_compiled(
                stage,
                contract,
                concurrency,
                next_seq,
                Some(&self.wave_resident),
            )?
            .is_none()
        {
            return Ok(None);
        }
        self.submission = next_seq;
        Ok(Some((next_seq, is_packed_prefill)))
    }

    /// Plan the host writes for a zero-live DP-EP collective graph using
    /// pre-compiled staging metadata (`CompiledSpecCache` for speculative
    /// graphs, `CompiledLocalCache` for dense/prefill/packed graphs).
    pub(in crate::serve) fn plan_dp_ep_zero_live_stage(
        &mut self,
        graph: &str,
    ) -> anyhow::Result<(i64, bool, ember_core::stage_contract::Planned)> {
        let (concurrency, is_spec, is_packed_prefill) = self.dp_ep_zero_live_graph_meta(graph);
        let next_seq = self.submission.saturating_add(1);
        let sampling = ember_core::stage::Sampling::default();
        let plan: &ember_core::LoadPlan = {
            #[cfg(test)]
            {
                self.plan_override.as_ref().unwrap_or_else(|| &self.s.plan)
            }
            #[cfg(not(test))]
            {
                &self.s.plan
            }
        };
        let (idx, planned) = {
            let Some((idx, stage)) =
                self.wide_stage
                    .any_graph_stage(&self.contracts, plan, graph, is_spec)
            else {
                anyhow::bail!("DP-EP zero-live graph {graph:?} missing from contract");
            };
            let contract = &self.contracts.model.graphs[idx];
            let ctx = ember_core::stage_contract::StageCtx {
                slot: -1,
                generation: 0,
                seq: next_seq,
                tokens: &[],
                prompt: &[],
                positions_start: 0,
                consumed: 0,
                snapshot_consumed: 0,
                pending: 0,
                pages: &[],
                state_slot: 0,
                execution_rows: contract.state_rows_per_request.max(1),
                snapshot_slot: 0,
                prefix_slot: 0,
                concurrency,
                lanes: &[],
                compact_request_rows: false,
                padded_submission_rows: true,
                cache: Some(&self.contracts.model.cache),
                image: None,
                images: &[],
                feature_slot: 0,
                feature_offset: 0,
                image_token: ember_core::stage::IMAGE_TOKEN,
                audio: None,
                audio_feature_slot: 0,
                audio_feature_offset: 0,
                audio_token: 0,
                sampling: &sampling,
                max_new_tokens: 1,
                eos_ids: &self.eos,
                eos_count: 0,
                sample: false,
                grammar: None,
            };
            let planned = stage.plan_graph_skip_resident_masks(
                contract,
                plan,
                &ctx,
                0,
                ember_core::stage_contract::SlotMask::EMPTY,
            );
            (idx, planned)
        };
        self.submission = next_seq;
        if let Some(reason) = planned.capacity_refused() {
            anyhow::bail!("dp-ep zero-live {graph}: {reason}");
        }
        if let Some(skipped) = planned.skipped.iter().find(|name| {
            self.contracts.model.graphs[idx].inputs.iter().any(|input| {
                &input.name == *name
                    && (input.indexing == ember_core::stage_contract::indexing::SUBMISSION_ROW
                        || ember_core::stage_contract::is_live_rows_source(input.source))
            })
        }) {
            anyhow::bail!(
                "dp-ep zero-live {graph}: required input {skipped} does not fit its declared \
                 buffer; refusing to launch with stale rows"
            );
        }
        Ok((next_seq, is_packed_prefill, planned))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prefill_batch::{BatchGraph, PrefillBatch};
    use crate::rank_group::DpEpPrefillCandidate;
    use crate::serve::tests::{
        pair, pending_prefill_ladder, replay_serving, test_live, transfer_graph,
    };
    use crate::serve::{Live, NetConn, Serving};

    fn oracle_is_complete_prefill(graphs: &[ember_core::GraphContract], graph: &str) -> bool {
        if let Some(contract) = graphs.iter().find(|g| g.name == graph) {
            if ember_core::is_narrow_graph_name(&contract.name) {
                crate::contract_stage::is_narrow_ladder_prefill(graphs, contract)
            } else {
                crate::contract_stage::is_sampling_prefill(graphs, contract)
            }
        } else {
            let logical = ember_core::strip_narrow_graph_prefix(graph).unwrap_or(graph);
            if is_packed_prefill(logical) || is_coexec_prefill(graph) {
                return false;
            }
            if logical.starts_with("terminal_") {
                return true;
            }
            let is_narrow = ember_core::is_narrow_graph_name(graph);
            let mut terminals = graphs
                .iter()
                .filter(|g| {
                    ember_core::is_narrow_graph_name(&g.name) == is_narrow
                        && g.kind == kind::TERMINAL_PREFILL
                        && !is_cp_prefill(&g.name)
                        && !is_coexec_prefill(&g.name)
                        && !is_packed_prefill(
                            ember_core::strip_narrow_graph_prefix(&g.name).unwrap_or(&g.name),
                        )
                })
                .peekable();
            terminals.peek().is_none()
                || (!is_piped_prefill(logical)
                    && terminals.all(|t| {
                        let t_logical =
                            ember_core::strip_narrow_graph_prefix(&t.name).unwrap_or(&t.name);
                        t_logical.strip_prefix("terminal_") != Some(logical)
                    }))
        }
    }

    fn oracle_is_collective(graphs: &[ember_core::GraphContract], graph: &str) -> bool {
        if ember_core::is_narrow_graph_name(graph) || ember_core::is_cp_decode_graph_name(graph) {
            return true;
        }
        if let Some(contract) = graphs.iter().find(|g| g.name == graph) {
            !matches!(
                contract.kind,
                kind::INIT | kind::RESTORE | kind::SNAPSHOT | kind::RESUME | kind::VISION
            )
        } else if !graphs.is_empty() {
            true
        } else {
            is_ep_collective_graph(graph)
        }
    }

    fn oracle_dense_decode(graphs: &[ember_core::GraphContract], lanes: usize) -> Option<String> {
        let wanted = lanes.max(1);
        let mut best: Option<(usize, &str)> = None;
        for g in graphs {
            if g.kind == kind::DECODE
                && !ember_core::is_narrow_graph_name(&g.name)
                && !ember_core::is_cp_decode_graph_name(&g.name)
            {
                let width = crate::decode_batch::graph_width(&g.name)
                    .map_or_else(|| parse_prefill_capacity(&g.name), |w| w as usize);
                if width >= wanted && best.is_none_or(|(best_w, _)| width < best_w) {
                    best = Some((width, g.name.as_str()));
                }
            }
        }
        best.map(|(_, name)| name.to_owned())
    }

    fn oracle_upcast_targets(
        graphs: &[ember_core::GraphContract],
        planned_graph: &str,
        tokens: usize,
        planned_complete: bool,
        refused: &BTreeSet<String>,
    ) -> Vec<(String, usize)> {
        if is_packed_prefill(planned_graph) || is_piped_prefill(planned_graph) {
            return Vec::new();
        }
        let planned_cap = parse_prefill_capacity(planned_graph);
        let planned_no_mtp = planned_graph.ends_with("-no-mtp");
        let mut out = Vec::new();
        for g in graphs {
            if ember_core::is_narrow_graph_name(&g.name)
                || !kind::is_prefill(g.kind)
                || g.name == planned_graph
                || refused.contains(&g.name)
                || is_packed_prefill(&g.name)
                || is_piped_prefill(&g.name)
                || is_coexec_prefill(&g.name)
                || is_cp_prefill(&g.name)
                || g.name.ends_with("-no-mtp") != planned_no_mtp
            {
                continue;
            }
            let cap = parse_prefill_capacity(&g.name);
            if cap > planned_cap
                && cap >= tokens
                && crate::contract_stage::is_ladder_prefill(graphs, g) == planned_complete
            {
                out.push((g.name.clone(), cap));
            }
        }
        out
    }

    fn oracle_collect_candidates(
        serving: &Serving,
        lives: &[Live],
        refused_upcast: &BTreeSet<String>,
    ) -> Vec<DpEpPrefillCandidate> {
        let graphs = &serving.contracts.model.graphs;
        let mut out: Vec<DpEpPrefillCandidate> = Vec::new();
        for lane in lives {
            if lane.done {
                continue;
            }
            let Some((report, _)) = crate::serve::dp_ep_wave::next_prefill_report(lane) else {
                continue;
            };
            let graph = report.graph.as_str();
            if !oracle_is_collective(graphs, graph) {
                continue;
            }
            let tokens = report.prompt_end.saturating_sub(report.prompt_start);
            let complete = oracle_is_complete_prefill(graphs, graph);
            if let Some(existing) = out.iter_mut().find(|c| c.graph == graph) {
                if !existing.native {
                    existing.native = true;
                    existing.tokens = tokens;
                }
            } else {
                out.push(DpEpPrefillCandidate {
                    graph: graph.to_owned(),
                    tokens,
                    capacity: parse_prefill_capacity(graph),
                    native: true,
                    complete,
                });
            }
            let catalog_ok = graphs.is_empty()
                || graphs
                    .iter()
                    .find(|g| g.name == graph)
                    .is_some_and(|g| kind::is_prefill(g.kind));
            if tokens > 0
                && catalog_ok
                && crate::serve::packed_prefill::lane_report_packable_fields(lane, report)
            {
                for (target_graph, target_cap) in
                    oracle_upcast_targets(graphs, graph, tokens, complete, refused_upcast)
                {
                    if let Some(existing) = out.iter_mut().find(|c| c.graph == target_graph) {
                        if !existing.native {
                            existing.tokens = existing.tokens.max(tokens);
                        }
                    } else {
                        out.push(DpEpPrefillCandidate {
                            graph: target_graph,
                            tokens,
                            capacity: target_cap,
                            native: false,
                            complete,
                        });
                    }
                }
            }
        }
        out
    }

    fn gb202_plan() -> ember_core::LoadPlan {
        const GB202: &[u8] = include_bytes!("../../../../../fixtures/gb202-manifest.bin");
        let meta = ember_core::Metadata::parse(GB202, u64::MAX).expect("gb202 manifest");
        let dir = meta.directory().expect("directory");
        ember_core::LoadPlan::build(&dir).expect("load plan")
    }

    fn dsv41_serving() -> Serving {
        let mut serving = replay_serving(false, &[], false);
        serving.contracts.model = crate::contract_stage::terminal_39dbfb93_contract();
        serving.plan_override = Some(gb202_plan());
        serving.prefill_batch = PrefillBatch::Auto;
        serving.prefill_batches = [
            (4, 512),
            (4, 1024),
            (8, 1024),
            (4, 2048),
            (8, 2048),
            (16, 2048),
            (4, 4096),
            (8, 4096),
            (16, 4096),
            (32, 4096),
        ]
        .into_iter()
        .map(|(b, t)| BatchGraph {
            name: format!("terminal_packed_prefill{b}x{t}"),
            batch: b,
            tokens: t,
            max_query_tokens: BatchGraph::default_max_query_tokens(b, t),
            encoder_twin: Some(format!("packed_prefill{b}x{t}")),
            speculation_enabled: None,
        })
        .collect();
        serving
    }

    fn make_lane(
        conn: &std::net::TcpStream,
        slot: i64,
        graph: &str,
        tokens: usize,
        sample: bool,
    ) -> Live {
        let mut lane = test_live(NetConn::new(conn.try_clone().expect("clone socket")));
        lane.slot = slot;
        lane.ids = vec![7u32; tokens.max(1)].into();
        let mut state = pending_prefill_ladder(0, tokens);
        state.reports[0].graph = graph.into();
        state.reports[0].sample = sample;
        lane.prefill = Some(Box::new(state));
        lane
    }

    #[test]
    fn dp_ep_graph_index_matches_unindexed_oracle_on_dsv41_171_graphs_and_edges() {
        let mut serving = dsv41_serving();
        assert_eq!(serving.contracts.model.graphs.len(), 171);

        let extra_names = [
            "init1",
            "restore1",
            "snapshot1",
            "resume1",
            "prefill128",
            "prefill512",
            "prefill1024",
            "prefill4096",
            "terminal_prefill512",
            "terminal_prefill4096",
            "prefill512-no-mtp",
            "terminal_prefill512-no-mtp",
            "packed_prefill4x512",
            "terminal_packed_prefill4x512",
            "piped_prefill1024",
            "narrow-prefill128",
            "narrow-prefill512",
            "narrow-terminal_prefill512",
            "narrow-decode1",
            "narrow-init1",
            "narrow-packed_prefill4x512",
            "narrow-piped_prefill1024",
            "undeclared_graph",
            "narrow-undeclared_prefill256",
            "terminal_undeclared512",
            "narrow-terminal_undeclared512",
        ];

        let mut refused = BTreeSet::new();
        refused.insert("prefill2048".to_string());
        refused.insert("terminal_prefill4096".to_string());

        let check_catalog = |serving: &Serving| {
            let graphs = &serving.contracts.model.graphs;
            let all_names: Vec<String> = graphs
                .iter()
                .map(|g| g.name.clone())
                .chain(extra_names.iter().map(|s| (*s).to_string()))
                .collect();

            for name in &all_names {
                assert_eq!(
                    serving.is_dp_ep_collective_graph(name),
                    oracle_is_collective(graphs, name),
                    "is_dp_ep_collective_graph({name})"
                );
                let want_complete = oracle_is_complete_prefill(graphs, name);
                assert_eq!(
                    serving.dp_ep_prefill_is_complete(name),
                    want_complete,
                    "dp_ep_prefill_is_complete({name})"
                );
                let complete = want_complete;
                for tokens in [1usize, 128, 512, 1024, 2500, 4096] {
                    for r in [&BTreeSet::new(), &refused] {
                        let mut got = Vec::new();
                        serving.dp_ep_upcast_targets(name, tokens, complete, r, |g, c| {
                            got.push((g.to_owned(), c));
                        });
                        let want = oracle_upcast_targets(graphs, name, tokens, complete, r);
                        assert_eq!(
                            got, want,
                            "dp_ep_upcast_targets({name}, tokens={tokens}, complete={complete})"
                        );
                    }
                }
            }

            for lanes in 0..=128 {
                let got = serving.dp_ep_decode_graph(lanes).ok();
                let want = oracle_dense_decode(graphs, lanes);
                assert_eq!(got, want, "dp_ep_decode_graph({lanes})");
            }
        };

        // 1) Real 171-graph DSV4.1 contract.
        check_catalog(&serving);

        // Verify C32 candidate collection with mixed, repeated, decreasing/increasing,
        // non-packable-first, upcast-then-native, and synthetic oversized token counts.
        let (_peer, conn) = pair();
        let mut lanes = Vec::new();
        let specs = [
            ("prefill512", 400, false),
            ("prefill512", 300, false),
            ("prefill512", 480, false),
            ("prefill1024", 2500, false), // synthetic tokens > cap
            ("prefill1024", 1500, false),
            ("prefill1024", 900, false),
            ("prefill1024", 700, false),
            ("prefill2048", 1800, false),
            ("terminal_prefill512", 450, true),
            ("terminal_prefill512", 200, true),
            ("terminal_prefill1024", 900, true),
            ("prefill128", 100, true),
            ("prefill256", 200, true),
            ("init1", 0, false),
            ("packed_prefill4x512", 512, false),
            ("undeclared_prefill256", 200, false),
        ];
        for (i, (g, t, sample)) in specs.iter().enumerate() {
            lanes.push(make_lane(&conn, i as i64 + 1, g, *t, *sample));
        }
        // Make lane 0 non-packable (boundary rung) so lane 1 must still expand prefill512.
        lanes[0].prefill.as_mut().unwrap().reports[0].boundary = Some(1);
        // Add a second batch of uniform lanes to reach 32 lanes.
        for i in lanes.len()..32 {
            lanes.push(make_lane(&conn, i as i64 + 1, "prefill1024", 640, false));
        }
        for r in [&BTreeSet::new(), &refused] {
            let got = serving.collect_dp_ep_prefill_candidates(&lanes, r);
            let want = oracle_collect_candidates(&serving, &lanes, r);
            assert_eq!(got, want, "collect_dp_ep_prefill_candidates mismatch");
        }

        // Verify completion_frame_count matches LoadPlan directly.
        let expected_frames = serving
            .load_plan()
            .buffers
            .iter()
            .find(|b| b.name == "completion_records")
            .and_then(|b| ember_core::completion::RecordLayout::from_shape(&b.shape))
            .map_or(1, |l| l.frames())
            .max(1) as i64;
        assert_eq!(serving.completion_frame_count(), expected_frames);
        assert_eq!(serving.completion_frame_count(), expected_frames);

        // 2) Synthetic catalog with duplicate names, equal-width decode ties, and narrow graphs.
        serving.contracts.model.graphs = vec![
            transfer_graph("decode8_first", kind::DECODE),
            transfer_graph("decode8_second", kind::DECODE),
            transfer_graph("narrow-decode1", kind::DECODE),
            transfer_graph("dup_graph", kind::INIT),
            transfer_graph("dup_graph", kind::PREFILL),
            transfer_graph("prefill256", kind::PREFILL),
            transfer_graph("prefill512", kind::PREFILL),
            transfer_graph("terminal_prefill512", kind::TERMINAL_PREFILL),
            transfer_graph("narrow-prefill512", kind::PREFILL),
            transfer_graph("narrow-terminal_prefill512", kind::TERMINAL_PREFILL),
            transfer_graph("narrow-init1", kind::INIT),
        ];
        check_catalog(&serving);

        // 3) Empty catalog fallback.
        serving.contracts.model.graphs.clear();
        check_catalog(&serving);
    }

    #[test]
    fn dp_ep_graph_index_refreshes_on_contract_and_plan_mutations() {
        let mut serving = dsv41_serving();
        assert!(!serving.is_dp_ep_collective_graph("init1"));
        assert_eq!(serving.dp_ep_decode_graph(1).unwrap(), "decode1");

        // Clear catalog -> empty fallback treats init1 as non-collective and decode fails.
        serving.contracts.model.graphs.clear();
        assert!(!serving.is_dp_ep_collective_graph("init1"));
        assert!(serving.dp_ep_decode_graph(1).is_err());

        // Push a custom catalog and mutate kind in place (same ptr, same len <= 16).
        serving.contracts.model.graphs = vec![
            transfer_graph("custom_op", kind::INIT),
            transfer_graph("decode4", kind::DECODE),
        ];
        assert!(!serving.is_dp_ep_collective_graph("custom_op"));
        assert_eq!(serving.dp_ep_decode_graph(2).unwrap(), "decode4");

        serving.contracts.model.graphs[0].kind = kind::PREFILL;
        assert!(serving.is_dp_ep_collective_graph("custom_op"));

        serving
            .contracts
            .model
            .graphs
            .push(transfer_graph("decode2", kind::DECODE));
        assert_eq!(serving.dp_ep_decode_graph(2).unwrap(), "decode2");

        serving
            .contracts
            .model
            .graphs
            .retain(|g| g.name != "decode2");
        assert_eq!(serving.dp_ep_decode_graph(2).unwrap(), "decode4");

        // Mutate LoadPlan completion_records shape and verify instant invalidation.
        let mut plan = gb202_plan();
        if let Some(buf) = plan
            .buffers
            .iter_mut()
            .find(|b| b.name == "completion_records")
        {
            buf.shape = vec![4, 32, 8];
        }
        serving.plan_override = Some(plan);
        assert_eq!(serving.completion_frame_count(), 4);

        if let Some(buf) = serving
            .plan_override
            .as_mut()
            .unwrap()
            .buffers
            .iter_mut()
            .find(|b| b.name == "completion_records")
        {
            buf.shape = vec![9, 32, 8];
        }
        assert_eq!(serving.completion_frame_count(), 9);

        serving
            .plan_override
            .as_mut()
            .unwrap()
            .buffers
            .retain(|b| b.name != "completion_records");
        assert_eq!(serving.completion_frame_count(), 1);
    }

    #[test]
    fn dp_ep_zero_live_compiled_plan_matches_uncompiled_oracle_on_dsv41() {
        let mut serving = dsv41_serving();
        let sampling = ember_core::stage::Sampling::default();

        // Missing graph must error without incrementing `self.submission`.
        let sub_before = serving.submission;
        assert!(serving
            .plan_dp_ep_zero_live_stage("does_not_exist")
            .is_err());
        assert_eq!(serving.submission, sub_before);

        let test_graphs = [
            "prefill128",
            "prefill1024",
            "prefill4096",
            "terminal_prefill4096",
            "decode1",
            "decode4",
            "decode8",
            "decode16",
        ];
        let mut tested = 0usize;
        for pass in 0..2 {
            for &graph in &test_graphs {
                let Some(contract) = serving
                    .contracts
                    .model
                    .graphs
                    .iter()
                    .find(|g| g.name == graph)
                    .cloned()
                else {
                    continue;
                };
                tested += 1;
                let expected_seq = serving.submission + 1;
                let (seq, is_packed, got) = serving
                    .plan_dp_ep_zero_live_stage(graph)
                    .unwrap_or_else(|e| panic!("pass {pass} graph {graph}: {e}"));
                assert_eq!(seq, expected_seq);
                assert!(!is_packed);

                let concurrency = crate::decode_batch::graph_width(graph)
                    .map(u64::from)
                    .unwrap_or(1)
                    .max(1);
                let plan = serving.plan_override.as_ref().unwrap();
                let ctx = ember_core::stage_contract::StageCtx {
                    slot: -1,
                    generation: 0,
                    seq: expected_seq,
                    tokens: &[],
                    prompt: &[],
                    positions_start: 0,
                    consumed: 0,
                    snapshot_consumed: 0,
                    pending: 0,
                    pages: &[],
                    state_slot: 0,
                    execution_rows: contract.state_rows_per_request.max(1),
                    snapshot_slot: 0,
                    prefix_slot: 0,
                    concurrency,
                    lanes: &[],
                    compact_request_rows: false,
                    padded_submission_rows: true,
                    cache: Some(&serving.contracts.model.cache),
                    image: None,
                    images: &[],
                    feature_slot: 0,
                    feature_offset: 0,
                    image_token: ember_core::stage::IMAGE_TOKEN,
                    audio: None,
                    audio_feature_slot: 0,
                    audio_feature_offset: 0,
                    audio_token: 0,
                    sampling: &sampling,
                    max_new_tokens: 1,
                    eos_ids: &serving.eos,
                    eos_count: 0,
                    sample: false,
                    grammar: None,
                };
                let want = ember_core::stage_contract::plan_graph(&contract, plan, &ctx, 0);
                assert_eq!(got.skipped, want.skipped, "skipped({graph}) pass={pass}");
                assert_eq!(
                    got.writes.len(),
                    want.writes.len(),
                    "writes.len({graph}) pass={pass}"
                );
                for (w_got, w_want) in got.writes.iter().zip(want.writes.iter()) {
                    assert_eq!(w_got.buffer, w_want.buffer, "buffer({graph})");
                    assert_eq!(w_got.offset, w_want.offset, "offset({graph})");
                    assert_eq!(w_got.len, w_want.len, "len({graph})");
                    assert_eq!(w_got.data, w_want.data, "data({graph})");
                }
            }
        }
        assert!(tested >= 10, "expected >= 5 real graphs across 2 passes");

        // Oversized decode32 against gb202's smaller row_slot_ids buffer must
        // refuse with stale-row protection while advancing `submission`.
        if serving
            .contracts
            .model
            .graphs
            .iter()
            .any(|g| g.name == "decode32")
        {
            let sub_before_refusal = serving.submission;
            let err = serving
                .plan_dp_ep_zero_live_stage("decode32")
                .expect_err("decode32 exceeds gb202 row_slot_ids capacity");
            assert!(
                err.to_string().contains("row_slot_ids"),
                "unexpected decode32 error: {err}"
            );
            assert_eq!(serving.submission, sub_before_refusal + 1);
        }

        // Mutating a cached graph's inputs in place must invalidate CompiledLocalCache
        // and still match uncompiled `plan_graph` bit-for-bit.
        let idx = serving
            .contracts
            .model
            .graphs
            .iter()
            .position(|g| g.name == "decode1")
            .expect("decode1 present");
        let (_, _, full_decode1) = serving
            .plan_dp_ep_zero_live_stage("decode1")
            .expect("decode1 stages");
        serving.contracts.model.graphs[idx].inputs.clear();
        let (seq_after, _, cleared) = serving
            .plan_dp_ep_zero_live_stage("decode1")
            .expect("empty inputs still stages");
        assert!(
            cleared.writes.len() < full_decode1.writes.len(),
            "CompiledLocalCache must invalidate when graph inputs are mutated in place \
             (cleared={} vs full={})",
            cleared.writes.len(),
            full_decode1.writes.len()
        );
        let contract = &serving.contracts.model.graphs[idx];
        let plan = serving.plan_override.as_ref().unwrap();
        let ctx = ember_core::stage_contract::StageCtx {
            slot: -1,
            generation: 0,
            seq: seq_after,
            tokens: &[],
            prompt: &[],
            positions_start: 0,
            consumed: 0,
            snapshot_consumed: 0,
            pending: 0,
            pages: &[],
            state_slot: 0,
            execution_rows: contract.state_rows_per_request.max(1),
            snapshot_slot: 0,
            prefix_slot: 0,
            concurrency: 1,
            lanes: &[],
            compact_request_rows: false,
            padded_submission_rows: true,
            cache: Some(&serving.contracts.model.cache),
            image: None,
            images: &[],
            feature_slot: 0,
            feature_offset: 0,
            image_token: ember_core::stage::IMAGE_TOKEN,
            audio: None,
            audio_feature_slot: 0,
            audio_feature_offset: 0,
            audio_token: 0,
            sampling: &sampling,
            max_new_tokens: 1,
            eos_ids: &serving.eos,
            eos_count: 0,
            sample: false,
            grammar: None,
        };
        let want_cleared = ember_core::stage_contract::plan_graph(contract, plan, &ctx, 0);
        assert_eq!(cleared.writes.len(), want_cleared.writes.len());
        for (w_got, w_want) in cleared.writes.iter().zip(want_cleared.writes.iter()) {
            assert_eq!(w_got.buffer, w_want.buffer);
            assert_eq!(w_got.offset, w_want.offset);
            assert_eq!(w_got.len, w_want.len);
            assert_eq!(w_got.data, w_want.data);
        }
    }

    #[test]
    fn try_pack_dp_ep_zero_live_direct_matches_plan_dp_ep_zero_live_stage() {
        use std::collections::BTreeMap;

        if crate::RoundUploadArena::new(64).is_err() {
            return;
        }
        let mut serving = dsv41_serving();
        // `dsv41_serving()` runs under `plan_override` (CPU replay without a GPU
        // `Session`); verify `try_pack_dp_ep_zero_live_direct` falls back cleanly
        // without advancing `self.submission`, and verify `pack_zero_live_compiled`
        // matches `plan_dp_ep_zero_live_stage` bit-for-bit against `plan_override`.
        let before = serving.submission;
        assert!(serving
            .try_pack_dp_ep_zero_live_direct("prefill4096")
            .expect("plan_override falls back cleanly")
            .is_none());
        assert_eq!(serving.submission, before);

        let plan = serving.plan_override.as_mut().expect("dsv41 plan_override");
        let mut max_end_by_dev: BTreeMap<String, u64> = BTreeMap::new();
        for b in &plan.buffers {
            if let (Some(dev), Some(off)) = (b.device.as_ref(), b.offset) {
                let e = max_end_by_dev.entry(dev.clone()).or_insert(0);
                *e = (*e).max(off.saturating_add(b.capacity));
            }
        }
        for alloc in &mut plan.allocations {
            if let Some(&end) = max_end_by_dev.get(&alloc.name) {
                alloc.size = alloc.size.max(end);
            }
        }
        let plan_snapshot = plan.clone();
        let base = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures");
        let raw_man =
            std::fs::read(base.join("gb202-manifest.bin")).expect("read gb202-manifest.bin");
        let man = ember_core::Manifest::parse(&raw_man).expect("parse gb202-manifest.bin");
        let dir = man.directory().expect("gb202 directory");
        let staging = crate::session::StagingIndex::new(&plan_snapshot, &dir);

        for graph in ["prefill4096", "terminal_prefill4096", "decode16"] {
            if !serving
                .contracts
                .model
                .graphs
                .iter()
                .any(|g| g.name == graph)
            {
                continue;
            }
            let (concurrency, is_spec, _is_packed) = serving.dp_ep_zero_live_graph_meta(graph);
            let (ref_seq, _ref_packed, planned) = serving
                .plan_dp_ep_zero_live_stage(graph)
                .expect("ref zero-live plan");
            let mut ref_wave = crate::serve::mtp::wave_upload::WaveUpload::default();
            let refs: Vec<&ember_core::frame::FrameWrite> = planned.writes.iter().collect();
            assert!(ref_wave
                .pack_writes_indexed_for_test(&refs, &staging)
                .expect("ref pack"));
            let (ref_spans, ref_img) = ref_wave.snapshot_packed_spans_and_image();

            let (idx, stage) = serving
                .wide_stage
                .any_graph_stage(&serving.contracts, &plan_snapshot, graph, is_spec)
                .expect("compiled stage");
            let contract = &serving.contracts.model.graphs[idx];
            let mut dir_wave = crate::serve::mtp::wave_upload::WaveUpload::default();
            assert!(dir_wave
                .pack_zero_live_compiled(stage, contract, concurrency, ref_seq, None)
                .expect("direct zero-live ok")
                .is_some());
            let (dir_spans, dir_img) = dir_wave.snapshot_packed_spans_and_image();
            assert_eq!(dir_spans, ref_spans, "zero-live spans for {graph}");
            assert_eq!(dir_img, ref_img, "zero-live image for {graph}");

            // `unsynced` arena must return `Ok(None)` fallback cleanly.
            dir_wave.set_unsynced_for_test(true);
            assert!(dir_wave
                .pack_zero_live_compiled(stage, contract, concurrency, ref_seq, None)
                .expect("unsynced fallback ok")
                .is_none());
        }
    }

    #[test]
    #[ignore]
    fn bench_dsv41_dp_ep_graph_index_and_zero_live() {
        let mut serving = dsv41_serving();
        let (_peer, conn) = pair();
        let mixed_graphs = [
            "prefill128",
            "prefill256",
            "prefill512",
            "prefill1024",
            "prefill2048",
            "terminal_prefill512",
            "terminal_prefill1024",
            "terminal_prefill2048",
        ];
        let mixed_lanes: Vec<Live> = (0..32)
            .map(|i| {
                let g = mixed_graphs[i % mixed_graphs.len()];
                let tok = parse_prefill_capacity(g).saturating_sub(16).max(16);
                make_lane(&conn, i as i64 + 1, g, tok, g.starts_with("terminal_"))
            })
            .collect();
        let refused = BTreeSet::new();

        // Warm caches once.
        let _ = serving.collect_dp_ep_prefill_candidates(&mixed_lanes, &refused);
        let _ = serving.dp_ep_packed_prefill_report(&mixed_lanes, &refused, true);
        let _ = serving.plan_dp_ep_zero_live_stage("prefill4096").unwrap();
        let _ = serving.plan_dp_ep_zero_live_stage("decode16").unwrap();

        let iters = 2_000usize;
        let t0 = std::time::Instant::now();
        let mut sink = 0usize;
        for _ in 0..iters {
            let cands = serving.collect_dp_ep_prefill_candidates(&mixed_lanes, &refused);
            sink = sink.wrapping_add(cands.len());
        }
        let d_cands = t0.elapsed();

        let t1 = std::time::Instant::now();
        for _ in 0..iters {
            let offers = serving.dp_ep_packed_prefill_report(&mixed_lanes, &refused, true);
            sink = sink.wrapping_add(offers.piggybacks.len());
        }
        let d_packed = t1.elapsed();

        let t2 = std::time::Instant::now();
        for _ in 0..iters {
            let (_, _, planned) = serving.plan_dp_ep_zero_live_stage("prefill4096").unwrap();
            sink = sink.wrapping_add(planned.writes.len());
        }
        let d_zero_prefill = t2.elapsed();

        let t3 = std::time::Instant::now();
        for _ in 0..iters {
            let (_, _, planned) = serving.plan_dp_ep_zero_live_stage("decode16").unwrap();
            sink = sink.wrapping_add(planned.writes.len());
        }
        let d_zero_decode = t3.elapsed();

        std::hint::black_box(sink);
        eprintln!(
            "cands={:.2}us packed={:.2}us zero_prefill4096={:.2}us zero_decode16={:.2}us",
            d_cands.as_secs_f64() * 1e6 / iters as f64,
            d_packed.as_secs_f64() * 1e6 / iters as f64,
            d_zero_prefill.as_secs_f64() * 1e6 / iters as f64,
            d_zero_decode.as_secs_f64() * 1e6 / iters as f64,
        );
    }

    fn oracle_narrow_max_chunk(graphs: &[ember_core::GraphContract]) -> Option<usize> {
        graphs
            .iter()
            .filter_map(|g| {
                let tail = ember_core::strip_narrow_graph_prefix(&g.name)?;
                if !kind::is_prefill(g.kind) || is_packed_prefill(tail) || is_piped_prefill(tail) {
                    return None;
                }
                let cap = parse_prefill_capacity(tail);
                (cap > 0).then_some(cap)
            })
            .max()
    }

    fn oracle_narrow_prefill_graph_for(
        graphs: &[ember_core::GraphContract],
        tokens: usize,
        is_final: bool,
        no_mtp: bool,
    ) -> Option<String> {
        let wanted = tokens.max(1);
        let mut matching: Vec<(usize, &str)> = graphs
            .iter()
            .filter_map(|g| {
                let tail = ember_core::strip_narrow_graph_prefix(&g.name)?;
                if !kind::is_prefill(g.kind)
                    || is_packed_prefill(tail)
                    || is_piped_prefill(tail)
                    || tail.ends_with("-no-mtp") != no_mtp
                {
                    return None;
                }
                let complete = crate::contract_stage::is_narrow_ladder_prefill(graphs, g);
                if is_final && !complete {
                    return None;
                }
                let cap = parse_prefill_capacity(tail);
                (cap > 0).then_some((cap, g.name.as_str()))
            })
            .collect();
        matching.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(b.1)));
        matching
            .iter()
            .find(|(cap, _)| *cap >= wanted)
            .map(|(_, name)| (*name).to_string())
    }

    fn oracle_zero_live_graphs(serving: &Serving) -> (Option<Arc<str>>, Option<Arc<str>>) {
        let graphs = &serving.contracts.model.graphs;
        let full_main = oracle_dense_decode(graphs, 1)
            .map(Arc::<str>::from)
            .or_else(|| {
                serving
                    .dp_ep_spec_width_one_graph_for(1)
                    .map(|g| Arc::<str>::from(g.name.as_str()))
            })
            .or_else(|| {
                graphs
                    .iter()
                    .filter(|g| {
                        ember_core::is_served_graph_name(&g.name)
                            && !ember_core::is_narrow_graph_name(&g.name)
                            && kind::is_prefill(g.kind)
                            && !is_packed_prefill(&g.name)
                            && !is_piped_prefill(&g.name)
                            && crate::contract_stage::is_ladder_prefill(graphs, g)
                    })
                    .min_by_key(|g| (parse_prefill_capacity(&g.name), g.name.as_str()))
                    .map(|g| Arc::<str>::from(g.name.as_str()))
            });
        let encoder_only = graphs
            .iter()
            .filter(|g| {
                ember_core::is_served_graph_name(&g.name)
                    && !ember_core::is_narrow_graph_name(&g.name)
                    && g.kind == kind::PREFILL
                    && !is_packed_prefill(&g.name)
                    && !is_piped_prefill(&g.name)
                    && !crate::contract_stage::is_ladder_prefill(graphs, g)
            })
            .min_by_key(|g| (parse_prefill_capacity(&g.name), g.name.as_str()))
            .map(|g| Arc::<str>::from(g.name.as_str()));
        (full_main, encoder_only)
    }

    #[test]
    fn dp_ep_graph_index_narrow_zero_live_and_transfer_match_unindexed_oracle() {
        let mut serving = dsv41_serving();
        // Augment the real 171-graph DSV4.1 contract with a full Narrow dual-catalog
        // ladder (wide + narrow encoder/terminal + -no-mtp + packed + piped + resume).
        for (name, op, rows) in [
            ("narrow-prefill128", kind::PREFILL, 8u64),
            ("narrow-prefill256", kind::PREFILL, 8),
            ("narrow-prefill512", kind::PREFILL, 8),
            ("narrow-terminal_prefill512", kind::TERMINAL_PREFILL, 8),
            ("narrow-prefill1024", kind::PREFILL, 8),
            ("narrow-terminal_prefill1024", kind::TERMINAL_PREFILL, 8),
            ("narrow-prefill4096", kind::PREFILL, 8),
            ("narrow-terminal_prefill4096", kind::TERMINAL_PREFILL, 8),
            ("narrow-prefill512-no-mtp", kind::PREFILL, 1),
            (
                "narrow-terminal_prefill512-no-mtp",
                kind::TERMINAL_PREFILL,
                1,
            ),
            ("narrow-packed_prefill4x512", kind::PREFILL, 8),
            ("narrow-piped_prefill4096", kind::PREFILL, 8),
            ("narrow-resume1", kind::RESUME, 8),
            ("narrow-init1", kind::INIT, 8),
        ] {
            let mut g = transfer_graph(name, op);
            g.state_rows_per_request = rows;
            serving.contracts.model.graphs.push(g);
        }

        let probe_names = [
            "init1",
            "restore1",
            "snapshot1",
            "resume1",
            "decode1",
            "prefill128",
            "prefill512",
            "terminal_prefill512",
            "narrow-prefill128",
            "narrow-prefill512",
            "narrow-terminal_prefill512",
            "narrow-prefill4096",
            "narrow-terminal_prefill4096",
            "narrow-prefill512-no-mtp",
            "narrow-packed_prefill4x512",
            "narrow-piped_prefill4096",
            "narrow-resume1",
            "narrow-init1",
            "dup_init_then_resume",
            "huge_state_rows",
            "undeclared_prefill256",
            "undeclared_init_custom",
            "resume_undeclared",
            "narrow-undeclared_prefill128",
            "scored_prefill128",
        ];

        let check_all = |serving: &Serving| {
            let graphs = &serving.contracts.model.graphs;
            assert_eq!(
                serving.narrow_max_prefill_chunk(),
                oracle_narrow_max_chunk(graphs),
                "narrow_max_prefill_chunk"
            );
            assert_eq!(
                serving.dp_ep_zero_live_graphs(),
                oracle_zero_live_graphs(serving),
                "dp_ep_zero_live_graphs"
            );
            for tokens in [0usize, 1, 64, 128, 256, 512, 1024, 2048, 4096, 8192] {
                for is_final in [false, true] {
                    for no_mtp in [false, true] {
                        assert_eq!(
                            serving.narrow_prefill_graph_for(tokens, is_final, no_mtp),
                            oracle_narrow_prefill_graph_for(graphs, tokens, is_final, no_mtp),
                            "narrow_prefill_graph_for({tokens}, final={is_final}, no_mtp={no_mtp})"
                        );
                    }
                }
            }
            let idx = serving.dp_ep_graph_index();
            for name in graphs
                .iter()
                .map(|g| g.name.as_str())
                .chain(probe_names.iter().copied())
            {
                assert_eq!(
                    idx.is_state_transfer(name),
                    crate::serve::prefill::pipeline::is_state_transfer_graph(graphs, name),
                    "is_state_transfer({name})"
                );
                let want_init_restore = graphs.iter().find(|g| g.name == name).map_or_else(
                    || name.starts_with("init") || name.starts_with("restore"),
                    |g| matches!(g.kind, kind::INIT | kind::RESTORE),
                );
                assert_eq!(
                    idx.is_init_or_restore(name),
                    want_init_restore,
                    "is_init_or_restore({name})"
                );
                let want_resume_rung = graphs
                    .iter()
                    .find(|g| g.name == name)
                    .is_some_and(|g| g.kind == kind::RESUME)
                    || name.starts_with("resume");
                assert_eq!(
                    idx.is_resume_rung(name),
                    want_resume_rung,
                    "is_resume_rung({name})"
                );
                let want_local_resume = !ember_core::is_narrow_graph_name(name)
                    && graphs
                        .iter()
                        .any(|g| g.name == name && g.kind == kind::RESUME);
                assert_eq!(
                    idx.is_local_resume(name),
                    want_local_resume,
                    "is_local_resume({name})"
                );
                assert_eq!(
                    idx.is_sampling_launch(name),
                    crate::serve::transfer::is_sampling_launch(&serving.contracts, name),
                    "is_sampling_launch({name})"
                );
                let want_rows = graphs
                    .iter()
                    .find(|g| g.name == name)
                    .map(|g| g.state_rows_per_request);
                assert_eq!(
                    idx.state_rows_per_request(name, graphs),
                    want_rows,
                    "state_rows_per_request({name})"
                );
            }
        };

        // 1) Full dual-catalog DSV4.1 contract.
        check_all(&serving);

        // 2) Without dense decode graphs (exercises wide_zero_live_prefill_full fallback).
        serving
            .contracts
            .model
            .graphs
            .retain(|g| g.kind != kind::DECODE);
        check_all(&serving);

        // 3) Synthetic duplicate INIT+RESUME, equal-cap tie-break, and u64::MAX state_rows.
        let mut huge = transfer_graph("huge_state_rows", kind::PREFILL);
        huge.state_rows_per_request = u64::MAX;
        serving.contracts.model.graphs = vec![
            transfer_graph("dup_init_then_resume", kind::INIT),
            transfer_graph("dup_init_then_resume", kind::RESUME),
            transfer_graph("narrow-prefill512_b", kind::PREFILL),
            transfer_graph("narrow-prefill512_a", kind::PREFILL),
            transfer_graph("narrow-terminal_prefill512_a", kind::TERMINAL_PREFILL),
            transfer_graph("prefill256", kind::PREFILL),
            transfer_graph("prefill512", kind::PREFILL),
            transfer_graph("terminal_prefill512", kind::TERMINAL_PREFILL),
            huge,
        ];
        check_all(&serving);
        assert!(
            !serving
                .dp_ep_graph_index()
                .is_resume_rung("dup_init_then_resume"),
            "first-wins resume rung check must see INIT"
        );
        assert!(
            serving
                .dp_ep_graph_index()
                .is_local_resume("dup_init_then_resume"),
            "local resume check must match any duplicate RESUME entry"
        );
        assert_eq!(
            serving
                .dp_ep_graph_index()
                .state_rows_per_request("huge_state_rows", &serving.contracts.model.graphs),
            Some(u64::MAX)
        );

        // In-place mutation of state_rows_per_request on small catalog must invalidate.
        serving.contracts.model.graphs[0].state_rows_per_request = 19;
        assert_eq!(
            serving
                .dp_ep_graph_index()
                .state_rows_per_request("dup_init_then_resume", &serving.contracts.model.graphs),
            Some(19)
        );

        // 4) Empty catalog fallback.
        serving.contracts.model.graphs.clear();
        check_all(&serving);
    }

    #[test]
    fn served_compact_packed_terminal_prefill_excluded_from_wide_upcast_and_fallback() {
        let mut serving = replay_serving(false, &[], false);
        let mut graphs = vec![
            transfer_graph("prefill512", kind::PREFILL),
            transfer_graph("terminal_prefill512", kind::TERMINAL_PREFILL),
            transfer_graph("prefill1024", kind::PREFILL),
            transfer_graph("terminal_prefill1024", kind::TERMINAL_PREFILL),
            transfer_graph("narrow-prefill256", kind::PREFILL),
            transfer_graph("narrow-prefill512", kind::PREFILL),
            transfer_graph("narrow-terminal_prefill512", kind::TERMINAL_PREFILL),
        ];
        for prefix in ["", "narrow-"] {
            for name in [
                "packed-terminal-prefill-b4-w128-p512",
                "packed-terminal-prefill-b8-w128-p1024",
                "packed-terminal-prefill-b16-w128-p1024",
                "packed-terminal-prefill-b16-w128-p2048",
            ] {
                graphs.push(transfer_graph(
                    &format!("{prefix}{name}"),
                    kind::TERMINAL_PREFILL,
                ));
            }
        }
        serving.contracts.model.graphs = graphs;
        let idx = serving.dp_ep_graph_index();
        assert_eq!(
            idx.wide_zero_live_prefill_full().map(Arc::as_ref),
            Some("terminal_prefill512"),
            "packed-terminal-prefill graphs must not replace single-lane terminal_prefill512 as zero-live anchor"
        );
        let mut targets = Vec::new();
        idx.for_each_wide_upcast_target("prefill256", 200, true, &BTreeSet::new(), |name, cap| {
            targets.push((name.to_string(), cap));
        });
        assert_eq!(
            targets,
            vec![
                ("terminal_prefill512".to_string(), 512),
                ("terminal_prefill1024".to_string(), 1024),
            ]
        );
        for g in &serving.contracts.model.graphs {
            if g.name.contains("packed-terminal-prefill") {
                assert!(
                    !crate::contract_stage::is_ladder_prefill(&serving.contracts.model.graphs, g),
                    "packed {} must not classify as a single-lane wide ladder prefill",
                    g.name
                );
                assert!(
                    !idx.resolve(&g.name).is_complete_prefill,
                    "packed {} must not resolve as a single-lane complete prefill",
                    g.name
                );
            }
        }
        // Compact packed terminal prefills alone must not mark single-lane prefill512 encoder-only.
        drop(idx);
        serving.contracts.model.graphs = vec![
            transfer_graph("prefill512", kind::PREFILL),
            transfer_graph(
                "packed-terminal-prefill-b4-w128-p512",
                kind::TERMINAL_PREFILL,
            ),
            transfer_graph(
                "narrow-packed-terminal-prefill-b4-w128-p512",
                kind::TERMINAL_PREFILL,
            ),
        ];
        assert!(crate::contract_stage::is_ladder_prefill(
            &serving.contracts.model.graphs,
            &serving.contracts.model.graphs[0]
        ));
        assert!(
            serving
                .dp_ep_graph_index()
                .resolve("prefill512")
                .is_complete_prefill
        );
    }

    #[test]
    fn coexec_cp2_is_a_separate_signed_prefix_ladder() {
        let mut serving = replay_serving(false, &[], false);
        serving.contracts.model.graphs = [
            "coexec_cp2_prefill1024",
            "coexec_cp2_prefill1024",
            "coexec_cp2_prefill4096",
            "coexec_cp2_prefill1024-no-mtp",
            "coexec_cp2_prefill1025",
            "narrow-coexec_cp2_prefill512",
        ]
        .map(|g| transfer_graph(g, kind::PREFILL))
        .into();
        let empty = BTreeSet::new();
        {
            let idx = serving.dp_ep_graph_index();
            assert!(idx.has_wide_coexec_cp2_prefills());
            assert!(!idx.has_wide_cp2_prefills() && !idx.has_wide_coexec_prefills());
            assert!(!idx.resolve("coexec_cp2_prefill4096").is_sampling_launch);
            assert!(idx.wide_zero_live_encoder().is_none());
            assert!(idx.wide_zero_live_prefill_full().is_none());
            assert!(idx
                .smallest_wide_non_terminal_prefill_for(1, false, &empty)
                .is_none());
            assert_eq!(
                idx.wide_coexec_cp2_prefills_for(false, 4096, &empty)
                    .collect::<Vec<_>>(),
                [
                    ("coexec_cp2_prefill4096", 4096),
                    ("coexec_cp2_prefill1024", 1024)
                ]
            );
            assert_eq!(
                idx.wide_coexec_cp2_prefills_for(true, 1024, &empty)
                    .collect::<Vec<_>>(),
                [("coexec_cp2_prefill1024-no-mtp", 1024)]
            );
        }
        serving
            .contracts
            .model
            .graphs
            .push(transfer_graph("cp2_prefill1024", kind::PREFILL));
        let refused = BTreeSet::from(["coexec_cp2_prefill1024".to_owned()]);
        {
            let idx = serving.dp_ep_graph_index();
            assert_eq!(
                idx.wide_coexec_cp2_prefills_for(false, 2048, &refused)
                    .next(),
                None
            );
            assert_eq!(
                idx.widest_non_terminal_cp_prefill_for(2, 8192, false, 4096, &refused),
                Some(("cp2_prefill1024", 1024))
            );
        }
        serving
            .contracts
            .model
            .graphs
            .retain(|g| g.name == "cp2_prefill1024");
        assert!(!serving.dp_ep_graph_index().has_wide_coexec_cp2_prefills());
    }

    #[test]
    fn wide_coexec_subchunk_enumeration_and_remainder_retargeting_are_exact() {
        let mut serving = replay_serving(false, &[], false);
        serving.contracts.model.graphs = vec![
            transfer_graph("prefill512", kind::PREFILL),
            transfer_graph("prefill1024", kind::PREFILL),
            transfer_graph("prefill2048", kind::PREFILL),
            transfer_graph("prefill4096", kind::PREFILL),
            transfer_graph("terminal_prefill512", kind::TERMINAL_PREFILL),
            transfer_graph("terminal_prefill1024", kind::TERMINAL_PREFILL),
            transfer_graph("terminal_prefill2048", kind::TERMINAL_PREFILL),
            transfer_graph("terminal_prefill4096", kind::TERMINAL_PREFILL),
            transfer_graph("prefill1024-no-mtp", kind::PREFILL),
            transfer_graph("prefill4096-no-mtp", kind::PREFILL),
            transfer_graph("terminal_prefill1024-no-mtp", kind::TERMINAL_PREFILL),
            transfer_graph("terminal_prefill4096-no-mtp", kind::TERMINAL_PREFILL),
            transfer_graph("coexec_prefill512", kind::PREFILL),
            transfer_graph("coexec_prefill1024", kind::PREFILL),
            transfer_graph("coexec_prefill2048", kind::PREFILL),
            transfer_graph("coexec_prefill4096", kind::PREFILL),
            transfer_graph("coexec_prefill512-no-mtp", kind::PREFILL),
            transfer_graph("coexec_prefill1024-no-mtp", kind::PREFILL),
        ];
        let idx = serving.dp_ep_graph_index();
        let empty = BTreeSet::new();

        // 1. 4096-tok non-terminal rung yields all 4 zero-padding buckets up to 4096.
        let mut cands = Vec::new();
        idx.for_each_wide_coexec_prefill_for(4096, false, 4096, &empty, |g, cap, run| {
            cands.push((g.to_string(), cap, run));
        });
        assert_eq!(
            cands,
            vec![
                ("coexec_prefill512".to_string(), 512, 512),
                ("coexec_prefill1024".to_string(), 1024, 1024),
                ("coexec_prefill2048".to_string(), 2048, 2048),
                ("coexec_prefill4096".to_string(), 4096, 4096),
            ]
        );

        // 2. 1500-tok rung yields sub-chunks 512/1024 + covering 2048(1500), never 4096.
        cands.clear();
        idx.for_each_wide_coexec_prefill_for(1500, false, 4096, &empty, |g, cap, run| {
            cands.push((g.to_string(), cap, run));
        });
        assert_eq!(
            cands,
            vec![
                ("coexec_prefill512".to_string(), 512, 512),
                ("coexec_prefill1024".to_string(), 1024, 1024),
                ("coexec_prefill2048".to_string(), 2048, 1500),
            ]
        );
        assert_eq!(
            idx.wide_coexec_prefill_run_tokens("coexec_prefill4096", 1500, false, 4096, &empty),
            None
        );

        // 3. max_cap = 2048 still yields sub-chunks 512/1024/2048 for a 4096-tok rung.
        cands.clear();
        idx.for_each_wide_coexec_prefill_for(4096, false, 2048, &empty, |g, cap, run| {
            cands.push((g.to_string(), cap, run));
        });
        assert_eq!(
            cands,
            vec![
                ("coexec_prefill512".to_string(), 512, 512),
                ("coexec_prefill1024".to_string(), 1024, 1024),
                ("coexec_prefill2048".to_string(), 2048, 2048),
            ]
        );

        // 4. Refusing 512 on a 300-tok rung falls forward to 1024(300) and stops before 2048.
        let refused = BTreeSet::from(["coexec_prefill512".to_string()]);
        cands.clear();
        idx.for_each_wide_coexec_prefill_for(300, false, 4096, &refused, |g, cap, run| {
            cands.push((g.to_string(), cap, run));
        });
        assert_eq!(cands, vec![("coexec_prefill1024".to_string(), 1024, 300)]);
        assert_eq!(
            idx.wide_coexec_prefill_run_tokens("coexec_prefill1024", 300, false, 0, &refused),
            Some((1024, 300))
        );
        assert_eq!(
            idx.wide_coexec_prefill_run_tokens("coexec_prefill2048", 300, false, 0, &refused),
            None
        );

        // 5. Remainder re-targeting picks smallest non-refused declared
        // non-terminal prefill matching no_mtp.
        let no_refused = BTreeSet::new();
        assert_eq!(
            idx.smallest_wide_non_terminal_prefill_for(3072, false, &no_refused),
            Some("prefill4096")
        );
        assert_eq!(
            idx.smallest_wide_non_terminal_prefill_for(2048, false, &no_refused),
            Some("prefill2048")
        );
        let mut refused_rem = BTreeSet::new();
        refused_rem.insert("prefill2048".to_string());
        assert_eq!(
            idx.smallest_wide_non_terminal_prefill_for(2048, false, &refused_rem),
            Some("prefill4096"),
            "refused remainder target must be skipped in favor of next larger non-terminal graph"
        );
        assert_eq!(
            idx.smallest_wide_non_terminal_prefill_for(1024, false, &no_refused),
            Some("prefill1024")
        );
        assert_eq!(
            idx.smallest_wide_non_terminal_prefill_for(512, false, &no_refused),
            Some("prefill512")
        );
        assert_eq!(
            idx.smallest_wide_non_terminal_prefill_for(1, false, &no_refused),
            Some("prefill512")
        );
        assert_eq!(
            idx.smallest_wide_non_terminal_prefill_for(512, true, &no_refused),
            Some("prefill1024-no-mtp")
        );
        assert_eq!(
            idx.smallest_wide_non_terminal_prefill_for(2048, true, &no_refused),
            Some("prefill4096-no-mtp")
        );
        assert_eq!(
            idx.smallest_wide_non_terminal_prefill_for(0, false, &no_refused),
            None
        );
    }

    #[test]
    fn coexec_packed_terminal_prefill_indexes_separately_from_single_lane_and_narrow() {
        let mut serving = replay_serving(false, &[], false);
        serving.contracts.model.graphs = vec![
            transfer_graph("terminal_prefill512", kind::TERMINAL_PREFILL),
            transfer_graph(
                "coexec_packed_terminal_prefill-b2-w2048-p4096",
                kind::TERMINAL_PREFILL,
            ),
            transfer_graph(
                "coexec_packed_terminal_prefill-b2-w2048-p4096-no-mtp",
                kind::TERMINAL_PREFILL,
            ),
            transfer_graph(
                "narrow-coexec_packed_terminal_prefill-b2-w2048-p4096",
                kind::TERMINAL_PREFILL,
            ),
        ];
        let idx = serving.dp_ep_graph_index();
        assert_eq!(
            idx.wide_zero_live_prefill_full().map(|s| s.as_ref()),
            Some("terminal_prefill512")
        );
        let names: Vec<(&str, u64, u64, u64, Option<bool>)> = idx
            .wide_coexec_packed_terminals()
            .iter()
            .map(|b| {
                (
                    b.name.as_str(),
                    b.batch,
                    b.max_query_tokens,
                    b.tokens,
                    b.speculation_enabled,
                )
            })
            .collect();
        assert_eq!(
            names,
            vec![
                (
                    "coexec_packed_terminal_prefill-b2-w2048-p4096",
                    2,
                    2048,
                    4096,
                    Some(true)
                ),
                (
                    "coexec_packed_terminal_prefill-b2-w2048-p4096-no-mtp",
                    2,
                    2048,
                    4096,
                    Some(false)
                ),
            ]
        );
    }
}
