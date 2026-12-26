//! Device-level coalesced PCIe P2P transfer engine for one-package dual-mode
//! serving (`Wide -> Narrow` mirroring and burst-and-return checkpoint
//! hydration; `david/ember#998`).
//!
//! This module bridges the pure transition plans in [`super`] to concrete GPU
//! virtual addresses and `cuMemcpyPeerAsync` / `cuMemcpyDtoDAsync` streams:
//!
//! * [`PeerMemoryTable`] — cross-rank registry of each rank's `CUcontext`,
//!   mapped MLA [`KvPlane`]s, continuation `state_pool`, and optional
//!   `admission_histogram` pool, validating identical per-plane page widths and
//!   state row strides across all `W` ranks before any transfer runs.
//! * [`coalesce_peer_page_copies`] — merges contiguous `(src_page_id, dst_page_id)`
//!   runs per `(src_rank, dst_rank, plane)` so a 64-page contiguous prefix across
//!   8 MLA KV planes launches **8** `cuMemcpyPeerAsync` calls instead of 512.
//! * [`begin_phase1_mirror`] / [`abort_phase1_mirror`] /
//!   [`commit_phase2_mirror`] — executes the exact 3-stage `Wide -> Narrow`
//!   protocol (Phase 1 overlapped on dedicated mirror streams + `SessionCache`
//!   pinning with leak-free abort; Phase 2a intra-rank slot evacuation +
//!   barrier; Phase 2b inter-rank tail page + continuation state P2P copy) and
//!   assembles verified per-rank `page_tables[narrow_slot]` bindings.
//! * [`execute_checkpoint_hydration`] — promotes a single-rank parked
//!   `SessionCache` checkpoint onto the `W - 1` peer ranks via coalesced P2P
//!   page copies + optional snapshot row copy.

use std::collections::BTreeMap;

use anyhow::{bail, ensure, Context, Result};
use ember_cuda::Cuda;

use crate::session::KvPlane;
use crate::session_cache::BlockDigest;

use super::{
    CheckpointHydrationPlan, NarrowLaneCursor, SamplerRestoreSlot, TransferGeometry,
    WideToNarrowPlan, MEASURED_PCIE_GEN4_PEER_GB_S,
};

/// One rank's contiguous device row pool (`state_pool` continuations or
/// optional `admission_histogram`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PeerRowPool {
    pub(crate) base_va: u64,
    pub(crate) row_stride: u64,
    pub(crate) rows: usize,
}

impl PeerRowPool {
    /// Validate non-null address, positive stride/count, and overflow-free end VA.
    pub(crate) fn validate(&self, label: &str) -> Result<()> {
        ensure!(self.base_va != 0, "{label} base VA must be non-zero");
        ensure!(self.row_stride > 0, "{label} row_stride must be positive");
        ensure!(self.rows > 0, "{label} rows must be positive");
        let total = u64::try_from(self.rows)
            .ok()
            .and_then(|r| r.checked_mul(self.row_stride))
            .with_context(|| format!("{label} total byte span overflows u64"))?;
        self.base_va
            .checked_add(total)
            .with_context(|| format!("{label} end VA overflows u64"))?;
        Ok(())
    }

    /// Checked device VA for row `slot`.
    pub(crate) fn row_va(&self, slot: usize, label: &str) -> Result<u64> {
        ensure!(
            slot < self.rows,
            "{label} slot {slot} is out of bounds (rows={})",
            self.rows
        );
        let offset = u64::try_from(slot)
            .ok()
            .and_then(|s| s.checked_mul(self.row_stride))
            .with_context(|| format!("{label} slot {slot} offset overflows"))?;
        self.base_va
            .checked_add(offset)
            .with_context(|| format!("{label} slot {slot} VA overflows"))
    }
}

/// One rank's peer-accessible device memory geometry published to `RankWorld`
/// during boot before the commit barrier.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PeerRankMemory {
    pub(crate) rank: usize,
    pub(crate) context: u64,
    pub(crate) kv_planes: Vec<KvPlane>,
    pub(crate) state_pool: PeerRowPool,
    /// Number of contiguous `state_pool` rows per live request slot (`1` on
    /// DSV4.1 ABI-6, matching `Serving::live_state_slot(slot) = 1 + slot * state_block_rows`).
    /// Row `0` of `state_pool` is reserved as the zero/padding sentinel row and
    /// is never written by live request-slot copies.
    pub(crate) state_block_rows: usize,
    pub(crate) histogram_pool: Option<PeerRowPool>,
}

/// Validated cross-rank peer memory table for a `W`-rank dual-mode world.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PeerMemoryTable {
    ranks: Vec<PeerRankMemory>,
    plane_page_bytes: Vec<u64>,
    total_page_bytes: usize,
    state_row_bytes: usize,
    state_block_rows: usize,
    histogram_row_bytes: usize,
}

impl PeerMemoryTable {
    /// Validate that all `W >= 2` ranks expose identical MLA KV plane widths
    /// and continuation row strides so P2P page/state copies are bit-exact.
    pub(crate) fn new(ranks: Vec<PeerRankMemory>) -> Result<Self> {
        ensure!(
            ranks.len() >= 2,
            "peer memory table requires world_size >= 2, got {}",
            ranks.len()
        );
        let mut ordered: Vec<Option<PeerRankMemory>> = vec![None; ranks.len()];
        for mem in ranks {
            ensure!(
                mem.rank < ordered.len(),
                "peer memory rank {} outside world_size {}",
                mem.rank,
                ordered.len()
            );
            ensure!(
                ordered[mem.rank].is_none(),
                "duplicate peer memory registration for rank {}",
                mem.rank
            );
            ensure!(
                mem.context != 0,
                "rank {} published null CUDA context handle",
                mem.rank
            );
            ensure!(
                !mem.kv_planes.is_empty(),
                "rank {} published zero mapped KV planes",
                mem.rank
            );
            for (idx, plane) in mem.kv_planes.iter().enumerate() {
                ensure!(
                    plane.va != 0 && plane.page_bytes > 0 && plane.pages > 0,
                    "rank {} KV plane {idx} has invalid geometry {:?}",
                    mem.rank,
                    plane
                );
                let span = plane
                    .pages
                    .checked_mul(plane.page_bytes)
                    .with_context(|| format!("rank {} KV plane {idx} span overflows", mem.rank))?;
                plane.va.checked_add(span).with_context(|| {
                    format!("rank {} KV plane {idx} end VA overflows", mem.rank)
                })?;
            }
            mem.state_pool
                .validate(&format!("rank {} state_pool", mem.rank))?;
            ensure!(
                mem.state_block_rows > 0,
                "rank {} state_block_rows must be positive",
                mem.rank
            );
            ensure!(
                mem.state_pool.rows > mem.state_block_rows,
                "rank {} state_pool rows ({}) must exceed sentinel + 1 live block ({})",
                mem.rank,
                mem.state_pool.rows,
                mem.state_block_rows
            );
            if let Some(hist) = mem.histogram_pool {
                hist.validate(&format!("rank {} histogram_pool", mem.rank))?;
            }
            let rank = mem.rank;
            ordered[rank] = Some(mem);
        }
        let ranks: Vec<PeerRankMemory> = ordered
            .into_iter()
            .map(|slot| slot.expect("every rank 0..W populated"))
            .collect();

        let ref_planes = &ranks[0].kv_planes;
        let ref_state_stride = ranks[0].state_pool.row_stride;
        let ref_state_block_rows = ranks[0].state_block_rows;
        let ref_hist_stride = ranks[0].histogram_pool.map(|h| h.row_stride);

        for mem in &ranks[1..] {
            ensure!(
                mem.kv_planes.len() == ref_planes.len(),
                "rank {} KV plane count {} disagrees with rank 0 ({})",
                mem.rank,
                mem.kv_planes.len(),
                ref_planes.len()
            );
            for (idx, (p, r)) in mem.kv_planes.iter().zip(ref_planes.iter()).enumerate() {
                ensure!(
                    p.page_bytes == r.page_bytes,
                    "rank {} KV plane {idx} page_bytes {} disagrees with rank 0 ({})",
                    mem.rank,
                    p.page_bytes,
                    r.page_bytes
                );
            }
            ensure!(
                mem.state_pool.row_stride == ref_state_stride,
                "rank {} state_pool row_stride {} disagrees with rank 0 ({ref_state_stride})",
                mem.rank,
                mem.state_pool.row_stride
            );
            ensure!(
                mem.state_block_rows == ref_state_block_rows,
                "rank {} state_block_rows {} disagrees with rank 0 ({ref_state_block_rows})",
                mem.rank,
                mem.state_block_rows
            );
            let hist_stride = mem.histogram_pool.map(|h| h.row_stride);
            ensure!(
                hist_stride == ref_hist_stride,
                "rank {} histogram_pool stride {:?} disagrees with rank 0 ({:?})",
                mem.rank,
                hist_stride,
                ref_hist_stride
            );
        }

        let plane_page_bytes: Vec<u64> = ref_planes.iter().map(|p| p.page_bytes).collect();
        let total_page_bytes_u64 = plane_page_bytes
            .iter()
            .try_fold(0u64, |acc, &b| acc.checked_add(b))
            .context("sum of KV plane page_bytes overflows u64")?;
        let total_page_bytes =
            usize::try_from(total_page_bytes_u64).context("total page bytes does not fit usize")?;
        let state_row_bytes =
            usize::try_from(ref_state_stride).context("state row stride does not fit usize")?;
        let histogram_row_bytes = match ref_hist_stride {
            Some(stride) => {
                usize::try_from(stride).context("histogram row stride does not fit usize")?
            }
            None => 0,
        };

        Ok(Self {
            ranks,
            plane_page_bytes,
            total_page_bytes,
            state_row_bytes,
            state_block_rows: ref_state_block_rows,
            histogram_row_bytes,
        })
    }

    #[must_use]
    pub(crate) fn world_size(&self) -> usize {
        self.ranks.len()
    }

    #[must_use]
    pub(crate) fn plane_count(&self) -> usize {
        self.plane_page_bytes.len()
    }

    #[must_use]
    pub(crate) fn total_page_bytes(&self) -> usize {
        self.total_page_bytes
    }

    #[must_use]
    pub(crate) fn state_row_bytes(&self) -> usize {
        self.state_row_bytes
    }

    #[must_use]
    pub(crate) fn state_block_rows(&self) -> usize {
        self.state_block_rows
    }

    /// Byte extent of one live request slot's continuation state block
    /// (`state_block_rows * state_row_bytes`).
    #[must_use]
    pub(crate) fn live_state_bytes(&self) -> usize {
        self.state_row_bytes.saturating_mul(self.state_block_rows)
    }

    /// Map a logical request slot (`0..concurrency`) to its first physical
    /// `state_pool` row (`1 + request_slot * state_block_rows`), matching
    /// `Serving::live_state_slot` and keeping row `0` reserved as sentinel.
    pub(crate) fn live_state_row_index(&self, request_slot: usize) -> Result<usize> {
        request_slot
            .checked_mul(self.state_block_rows)
            .and_then(|off| off.checked_add(1))
            .context("live state_pool row index overflows usize")
    }

    #[must_use]
    pub(crate) fn has_histogram_pool(&self) -> bool {
        self.histogram_row_bytes > 0
    }

    #[must_use]
    pub(crate) fn rank_memory(&self, rank: usize) -> Option<&PeerRankMemory> {
        self.ranks.get(rank)
    }

    /// Derive the exact live [`TransferGeometry`] from the mapped device pools,
    /// calibrated to the measured 4x RTX PRO 6000 PCIe Gen4 P2P rate (`c101442`).
    #[must_use]
    pub(crate) fn transfer_geometry(&self, page_tokens: usize) -> TransferGeometry {
        TransferGeometry {
            page_bytes: self.total_page_bytes,
            page_tokens,
            state_row_bytes: self.live_state_bytes(),
            histogram_bytes: self.histogram_row_bytes,
            peer_bandwidth_gb_s: MEASURED_PCIE_GEN4_PEER_GB_S,
        }
    }

    /// Resolve a contiguous run of `run_pages` starting at `first_page` in
    /// `(rank, plane_idx)` into `(device_va, context, byte_len)`.
    pub(crate) fn kv_run_va(
        &self,
        rank: usize,
        plane_idx: usize,
        first_page: u32,
        run_pages: usize,
    ) -> Result<(u64, u64, usize)> {
        let mem = self
            .ranks
            .get(rank)
            .with_context(|| format!("rank {rank} outside world_size {}", self.ranks.len()))?;
        let plane = mem.kv_planes.get(plane_idx).with_context(|| {
            format!(
                "KV plane {plane_idx} outside plane_count {}",
                mem.kv_planes.len()
            )
        })?;
        ensure!(run_pages > 0, "KV page run length must be positive");
        let end_page = u64::from(first_page)
            .checked_add(u64::try_from(run_pages).context("run_pages overflows u64")?)
            .context("KV page run end overflows u64")?;
        ensure!(
            end_page <= plane.pages,
            "rank {rank} KV plane {plane_idx} run [{first_page}..{end_page}) exceeds mapped {} pages",
            plane.pages
        );
        let offset = u64::from(first_page)
            .checked_mul(plane.page_bytes)
            .context("KV plane byte offset overflows")?;
        let va = plane
            .va
            .checked_add(offset)
            .context("KV plane VA overflows")?;
        let bytes_u64 = u64::try_from(run_pages)
            .ok()
            .and_then(|p| p.checked_mul(plane.page_bytes))
            .context("KV run bytes overflow")?;
        let bytes = usize::try_from(bytes_u64).context("KV run bytes do not fit usize")?;
        Ok((va, mem.context, bytes))
    }

    /// Resolve `(device_va, context, row_bytes)` for raw `state_pool[row]` on `rank`
    /// (used for parked snapshot rows whose indices are already physical pool rows).
    pub(crate) fn state_row_va(&self, rank: usize, row: usize) -> Result<(u64, u64, usize)> {
        let mem = self
            .ranks
            .get(rank)
            .with_context(|| format!("rank {rank} outside world_size {}", self.ranks.len()))?;
        let va = mem
            .state_pool
            .row_va(row, &format!("rank {rank} state_pool"))?;
        Ok((va, mem.context, self.state_row_bytes))
    }

    /// Resolve `(device_va, context, live_state_bytes)` for logical request
    /// `request_slot` (`0..concurrency`) on `rank`, indexing `state_pool` at
    /// `1 + request_slot * state_block_rows` (`Serving::live_state_slot`) so
    /// row `0` remains reserved as the zero/padding sentinel.
    pub(crate) fn live_state_row_va(
        &self,
        rank: usize,
        request_slot: usize,
    ) -> Result<(u64, u64, usize)> {
        let mem = self
            .ranks
            .get(rank)
            .with_context(|| format!("rank {rank} outside world_size {}", self.ranks.len()))?;
        let first_row = self.live_state_row_index(request_slot)?;
        let end_row = first_row
            .checked_add(self.state_block_rows)
            .context("live state_pool block end overflows usize")?;
        ensure!(
            end_row <= mem.state_pool.rows,
            "rank {rank} live request_slot {request_slot} maps to state_pool rows \
             [{first_row}..{end_row}), exceeding mapped {} rows",
            mem.state_pool.rows
        );
        let va = mem
            .state_pool
            .row_va(first_row, &format!("rank {rank} live state_pool"))?;
        let bytes = self
            .state_row_bytes
            .checked_mul(self.state_block_rows)
            .context("live state_pool block byte length overflows usize")?;
        Ok((va, mem.context, bytes))
    }

    /// Resolve `(device_va, context, row_bytes)` for `histogram_pool[slot]` on `rank`.
    pub(crate) fn histogram_row_va(
        &self,
        rank: usize,
        slot: usize,
    ) -> Result<Option<(u64, u64, usize)>> {
        let mem = self
            .ranks
            .get(rank)
            .with_context(|| format!("rank {rank} outside world_size {}", self.ranks.len()))?;
        let Some(pool) = mem.histogram_pool else {
            return Ok(None);
        };
        let va = pool.row_va(slot, &format!("rank {rank} histogram_pool"))?;
        Ok(Some((va, mem.context, self.histogram_row_bytes)))
    }
}

/// A single logical KV page copy after destination physical page allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ResolvedPageCopy {
    pub(crate) lane_id: u64,
    pub(crate) src_rank: usize,
    pub(crate) dst_rank: usize,
    pub(crate) block_index: usize,
    pub(crate) src_page_id: u32,
    pub(crate) dst_page_id: u32,
}

/// One coalesced device-to-device peer DMA operation across one KV plane (or
/// one continuation/histogram row).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PeerCopyOp {
    pub(crate) src_rank: usize,
    pub(crate) dst_rank: usize,
    pub(crate) dst_va: u64,
    pub(crate) dst_ctx: u64,
    pub(crate) src_va: u64,
    pub(crate) src_ctx: u64,
    pub(crate) bytes: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BlockInsertErr {
    OutOfRange { len: usize },
    Duplicate,
}

/// Dense single-allocation staging buffer for one peer page table.
///
/// Tracks bound logical blocks via a 1-bit-per-block presence bitset so duplicate
/// and range checks run in O(1), completeness verification runs in O(1) via
/// `filled == pages.len()`, and the completed `Vec<u32>` moves directly into
/// `peer_page_tables` without a second allocation or element copy.
struct PeerPageStage {
    pages: Vec<u32>,
    present: Vec<u64>,
    filled: usize,
}

impl PeerPageStage {
    fn new(len: usize) -> Self {
        Self {
            pages: vec![0; len],
            present: vec![0; len.div_ceil(64)],
            filled: 0,
        }
    }

    #[inline]
    fn insert(
        &mut self,
        block_index: usize,
        page_id: u32,
    ) -> std::result::Result<(), BlockInsertErr> {
        let len = self.pages.len();
        if block_index >= len {
            return Err(BlockInsertErr::OutOfRange { len });
        }
        let word = &mut self.present[block_index >> 6];
        let bit = 1u64 << (block_index & 63);
        if (*word & bit) != 0 {
            return Err(BlockInsertErr::Duplicate);
        }
        *word |= bit;
        self.pages[block_index] = page_id;
        self.filled += 1;
        Ok(())
    }

    fn into_complete(self) -> std::result::Result<Vec<u32>, usize> {
        if self.filled == self.pages.len() {
            return Ok(self.pages);
        }
        for (word_idx, &word) in self.present.iter().enumerate() {
            if word != u64::MAX {
                let idx = (word_idx << 6) + (!word).trailing_zeros() as usize;
                if idx < self.pages.len() {
                    return Err(idx);
                }
            }
        }
        unreachable!("filled < len implies an unset bit within 0..len")
    }
}

/// Dense `(lane_id -> cursor_index)` lookup table sorted ascending by `lane_id`.
/// Replaces per-block `BTreeMap<u64, _>` pointer chases with binary search over a
/// compact contiguous slice (`16` bytes/entry) while preserving exact ascending
/// `lane_id` iteration order.
struct SortedLaneIndex {
    entries: Vec<(u64, usize)>,
}

impl SortedLaneIndex {
    fn from_cursors(cursors: &[NarrowLaneCursor]) -> Self {
        let mut entries: Vec<(u64, usize)> = cursors
            .iter()
            .enumerate()
            .map(|(idx, c)| (c.lane_id, idx))
            .collect();
        if !entries.windows(2).all(|w| w[0].0 <= w[1].0) {
            entries.sort_unstable_by_key(|&(id, _)| id);
        }
        Self { entries }
    }

    #[inline]
    fn get(&self, lane_id: u64) -> Option<usize> {
        self.entries
            .binary_search_by_key(&lane_id, |&(id, _)| id)
            .ok()
            .map(|pos| self.entries[pos].1)
    }
}

#[inline]
fn peer_copy_key(c: &ResolvedPageCopy) -> (usize, usize, u32, u32) {
    (c.src_rank, c.dst_rank, c.src_page_id, c.dst_page_id)
}

fn emit_peer_run(
    ops: &mut Vec<PeerCopyOp>,
    memory: &PeerMemoryTable,
    planes: usize,
    src_rank: usize,
    dst_rank: usize,
    src_first: u32,
    dst_first: u32,
    run_pages: usize,
) -> Result<()> {
    for plane_idx in 0..planes {
        let (src_va, src_ctx, src_bytes) =
            memory.kv_run_va(src_rank, plane_idx, src_first, run_pages)?;
        let (dst_va, dst_ctx, dst_bytes) =
            memory.kv_run_va(dst_rank, plane_idx, dst_first, run_pages)?;
        debug_assert_eq!(src_bytes, dst_bytes);
        ops.push(PeerCopyOp {
            src_rank,
            dst_rank,
            dst_va,
            dst_ctx,
            src_va,
            src_ctx,
            bytes: dst_bytes,
        });
    }
    Ok(())
}

fn coalesce_sorted_peer_keys(
    keys: impl IntoIterator<Item = (usize, usize, u32, u32)>,
    memory: &PeerMemoryTable,
) -> Result<Vec<PeerCopyOp>> {
    let planes = memory.plane_count();
    let mut ops = Vec::new();
    let mut current: Option<(usize, usize, u32, u32, usize)> = None;
    for (src_rank, dst_rank, src_page_id, dst_page_id) in keys {
        debug_assert_ne!(
            src_rank, dst_rank,
            "coalesce_peer_page_copies pre-validates distinct ranks"
        );
        match current.as_mut() {
            Some(last)
                if last.0 == src_rank
                    && last.1 == dst_rank
                    && u32::try_from(last.4)
                        .ok()
                        .and_then(|n| last.2.checked_add(n))
                        == Some(src_page_id)
                    && u32::try_from(last.4)
                        .ok()
                        .and_then(|n| last.3.checked_add(n))
                        == Some(dst_page_id) =>
            {
                last.4 += 1;
            }
            Some(_) => {
                let (sr, dr, sf, df, rp) = current
                    .replace((src_rank, dst_rank, src_page_id, dst_page_id, 1))
                    .unwrap();
                emit_peer_run(&mut ops, memory, planes, sr, dr, sf, df, rp)?;
            }
            None => {
                current = Some((src_rank, dst_rank, src_page_id, dst_page_id, 1));
            }
        }
    }
    if let Some((sr, dr, sf, df, rp)) = current {
        emit_peer_run(&mut ops, memory, planes, sr, dr, sf, df, rp)?;
    }
    Ok(ops)
}

/// Coalesce contiguous `(src_page_id, dst_page_id)` runs per `(src_rank, dst_rank, plane)`
/// and validate every source and destination VA against [`PeerMemoryTable`].
pub(crate) fn coalesce_peer_page_copies(
    copies: &[ResolvedPageCopy],
    memory: &PeerMemoryTable,
) -> Result<Vec<PeerCopyOp>> {
    if copies.is_empty() {
        return Ok(Vec::new());
    }
    // Pre-validate `src_rank != dst_rank` across all items before any `kv_run_va`
    // call so error precedence matches the pre-streaming sort-then-validate order
    // (reporting the lowest same-rank `src_rank` if multiple exist).
    let mut is_sorted = true;
    let mut min_same_rank: Option<usize> = None;
    let mut prev_key = peer_copy_key(&copies[0]);
    if prev_key.0 == prev_key.1 {
        min_same_rank = Some(prev_key.0);
    }
    for copy in &copies[1..] {
        let key = peer_copy_key(copy);
        if key.0 == key.1 {
            min_same_rank = Some(min_same_rank.map_or(key.0, |m| m.min(key.0)));
        }
        if prev_key > key {
            is_sorted = false;
        }
        prev_key = key;
    }
    if let Some(rank) = min_same_rank {
        anyhow::bail!("peer page copy must span distinct ranks (got rank {rank})");
    }
    if is_sorted {
        return coalesce_sorted_peer_keys(copies.iter().map(peer_copy_key), memory);
    }
    let mut keys: Vec<(usize, usize, u32, u32)> = copies.iter().map(peer_copy_key).collect();
    keys.sort_unstable();
    coalesce_sorted_peer_keys(keys, memory)
}

/// One coalesced intra-rank `cuMemcpyDtoDAsync` copy operation over a
/// contiguous run of KV pages on a single plane.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct LocalCopyOp {
    pub(crate) dst_va: u64,
    pub(crate) src_va: u64,
    pub(crate) bytes: usize,
}

fn emit_local_run(
    ops: &mut Vec<LocalCopyOp>,
    memory: &PeerMemoryTable,
    rank: usize,
    planes: usize,
    src_first: u32,
    dst_first: u32,
    run_pages: usize,
) -> Result<()> {
    for plane_idx in 0..planes {
        let (src_va, _, src_bytes) = memory.kv_run_va(rank, plane_idx, src_first, run_pages)?;
        let (dst_va, _, dst_bytes) = memory.kv_run_va(rank, plane_idx, dst_first, run_pages)?;
        debug_assert_eq!(src_bytes, dst_bytes);
        ops.push(LocalCopyOp {
            dst_va,
            src_va,
            bytes: dst_bytes,
        });
    }
    Ok(())
}

fn coalesce_sorted_local_pairs(
    pairs: impl IntoIterator<Item = (u32, u32)>,
    rank: usize,
    memory: &PeerMemoryTable,
) -> Result<Vec<LocalCopyOp>> {
    let planes = memory.plane_count();
    let mut ops = Vec::new();
    let mut current: Option<(u32, u32, usize)> = None;
    for (src, dst) in pairs {
        match current.as_mut() {
            Some(last)
                if u32::try_from(last.2)
                    .ok()
                    .and_then(|n| last.0.checked_add(n))
                    == Some(src)
                    && u32::try_from(last.2)
                        .ok()
                        .and_then(|n| last.1.checked_add(n))
                        == Some(dst) =>
            {
                last.2 += 1;
            }
            Some(_) => {
                let (sf, df, rp) = current.replace((src, dst, 1)).unwrap();
                emit_local_run(&mut ops, memory, rank, planes, sf, df, rp)?;
            }
            None => {
                current = Some((src, dst, 1));
            }
        }
    }
    if let Some((sf, df, rp)) = current {
        emit_local_run(&mut ops, memory, rank, planes, sf, df, rp)?;
    }
    Ok(ops)
}

/// Coalesce intra-rank `(src_page_id, dst_page_id)` KV page copies on `rank`
/// into maximal contiguous `(src + k, dst + k)` runs per KV plane, eliminating
/// per-page `cuMemcpyDtoDAsync` driver storms on owner local-bind hydration
/// (e.g. `139 blocks * 8 planes = 1,112` calls -> `8` calls for `shared_head`).
///
/// Drops self-copies (`src == dst`) before coalescing.
pub(crate) fn coalesce_local_page_copies(
    pairs: &[(u32, u32)],
    rank: usize,
    memory: &PeerMemoryTable,
) -> Result<Vec<LocalCopyOp>> {
    if pairs.is_empty() {
        return Ok(Vec::new());
    }
    let mut all_distinct = true;
    let mut is_sorted = true;
    let mut prev: Option<(u32, u32)> = None;
    for &(src, dst) in pairs {
        if src == dst {
            all_distinct = false;
            continue;
        }
        if let Some(p) = prev {
            if (src, dst) < p {
                is_sorted = false;
                break;
            }
        }
        prev = Some((src, dst));
    }
    if prev.is_none() {
        return Ok(Vec::new());
    }
    if is_sorted {
        if all_distinct {
            return coalesce_sorted_local_pairs(pairs.iter().copied(), rank, memory);
        }
        return coalesce_sorted_local_pairs(
            pairs.iter().copied().filter(|&(src, dst)| src != dst),
            rank,
            memory,
        );
    }
    let mut sorted: Vec<(u32, u32)> = pairs
        .iter()
        .copied()
        .filter(|&(src, dst)| src != dst)
        .collect();
    sorted.sort_unstable();
    coalesce_sorted_local_pairs(sorted, rank, memory)
}

/// Abstraction over stream-ordered CUDA peer and intra-rank D2D copies so the
/// exact transfer orchestrator runs over both real `ember_cuda::Cuda` contexts
/// and a byte-accurate CPU multi-GPU VRAM simulator.
pub(crate) trait PeerCopyBackend {
    fn copy_peer_async(
        &self,
        dst_rank: usize,
        stream: u64,
        dst_va: u64,
        dst_ctx: u64,
        src_va: u64,
        src_ctx: u64,
        bytes: usize,
    ) -> Result<()>;

    fn copy_dtod_async(
        &self,
        rank: usize,
        stream: u64,
        dst_va: u64,
        src_va: u64,
        bytes: usize,
    ) -> Result<()>;

    fn copy_htod_async(
        &self,
        dst_rank: usize,
        stream: u64,
        dst_va: u64,
        dst_ctx: u64,
        src_host_va: u64,
        bytes: usize,
    ) -> Result<()>;

    fn stream_sync(&self, rank: usize, stream: u64) -> Result<()>;
    fn event_record(&self, rank: usize, event: u64, stream: u64) -> Result<()>;
    fn stream_wait_event(&self, rank: usize, stream: u64, event: u64) -> Result<()>;
}

/// Real `ember-cuda` backend binding one rank's [`Cuda`] handle (used inside
/// each rank thread to execute its own incoming P2P copies and local slot moves).
pub(crate) struct CudaPeerBackend<'a> {
    local_rank: usize,
    cuda: &'a Cuda,
}

impl<'a> CudaPeerBackend<'a> {
    #[must_use]
    pub(crate) const fn new(local_rank: usize, cuda: &'a Cuda) -> Self {
        Self { local_rank, cuda }
    }
}

impl PeerCopyBackend for CudaPeerBackend<'_> {
    fn copy_peer_async(
        &self,
        dst_rank: usize,
        stream: u64,
        dst_va: u64,
        dst_ctx: u64,
        src_va: u64,
        src_ctx: u64,
        bytes: usize,
    ) -> Result<()> {
        ensure!(
            dst_rank == self.local_rank,
            "CudaPeerBackend(rank {}) cannot issue stream copy for rank {dst_rank}",
            self.local_rank
        );
        self.cuda
            .copy_peer_async(stream, dst_va, dst_ctx, src_va, src_ctx, bytes)
    }

    fn copy_dtod_async(
        &self,
        rank: usize,
        stream: u64,
        dst_va: u64,
        src_va: u64,
        bytes: usize,
    ) -> Result<()> {
        ensure!(
            rank == self.local_rank,
            "CudaPeerBackend(rank {}) cannot issue D2D copy for rank {rank}",
            self.local_rank
        );
        self.cuda.copy_dtod_async(stream, dst_va, src_va, bytes)
    }

    fn copy_htod_async(
        &self,
        dst_rank: usize,
        stream: u64,
        dst_va: u64,
        _dst_ctx: u64,
        src_host_va: u64,
        bytes: usize,
    ) -> Result<()> {
        ensure!(
            dst_rank == self.local_rank,
            "CudaPeerBackend(rank {}) cannot issue HtoD copy for rank {dst_rank}",
            self.local_rank
        );
        ensure!(
            dst_va != 0 && src_host_va != 0,
            "CudaPeerBackend(rank {}) copy_htod_async requires non-zero dst_va ({dst_va:#x}) and src_host_va ({src_host_va:#x})",
            self.local_rank
        );
        // SAFETY: `src_host_va` is a bounds-checked row address inside an
        // owning rank's `PORTABLE | DEVICEMAP` pinned `SnapshotOverflow` host
        // slab. The caller holds a `WidePeerHydrationPin` on `(owner_rank, slot)`
        // across `stream`'s completion sync, preventing the owner from mutating,
        // reclaiming, or dropping the backing slab while DMA reads `bytes`.
        unsafe {
            self.cuda
                .copy_htod_async_raw(stream, dst_va, src_host_va as *const u8, bytes)
        }
    }

    fn stream_sync(&self, rank: usize, stream: u64) -> Result<()> {
        ensure!(
            rank == self.local_rank,
            "CudaPeerBackend(rank {}) cannot sync rank {rank} stream",
            self.local_rank
        );
        self.cuda.stream_sync(stream)
    }

    fn event_record(&self, rank: usize, event: u64, stream: u64) -> Result<()> {
        ensure!(
            rank == self.local_rank,
            "CudaPeerBackend(rank {}) cannot record rank {rank} event",
            self.local_rank
        );
        self.cuda.event_record(event, stream)
    }

    fn stream_wait_event(&self, rank: usize, stream: u64, event: u64) -> Result<()> {
        ensure!(
            rank == self.local_rank,
            "CudaPeerBackend(rank {}) cannot wait rank {rank} event",
            self.local_rank
        );
        self.cuda.stream_wait_event(stream, event)
    }
}

/// One pinned resident `SessionCache` block ready to be bound into a peer's
/// `page_tables[narrow_slot][block_index]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PinnedPeerBlock {
    pub(crate) lane_id: u64,
    pub(crate) dst_rank: usize,
    pub(crate) block_index: usize,
    pub(crate) block_digest: BlockDigest,
    pub(crate) phys_page_id: u32,
}

/// Live handle tracking an in-flight overlapped Phase-1 `Wide -> Narrow` mirror.
///
/// Must be consumed by either [`commit_phase2_mirror`] (on `CommitNarrow`) or
/// [`abort_phase1_mirror`] (on `AbortNarrowMirror`) so pinned `SessionCache`
/// blocks and newly allocated peer pages are never leaked.
#[derive(Debug)]
pub(crate) struct Phase1MirrorHandle {
    pub(crate) pinned_blocks: Vec<PinnedPeerBlock>,
    pub(crate) allocated_phase1: Vec<ResolvedPageCopy>,
    /// Mirror streams the Phase-1 copies were enqueued on, retained so a
    /// failed Phase-2 commit can drain them before releasing backing pages.
    pub(crate) mirror_streams: Vec<u64>,
    pub(crate) phase1_ops: usize,
    pub(crate) phase1_bytes: u64,
}

/// Summary returned by [`abort_phase1_mirror`] confirming clean rollback.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MirrorAbortSummary {
    pub(crate) unpinned_blocks: usize,
    pub(crate) freed_pages: usize,
}

/// Verified per-rank device bindings produced by [`commit_phase2_mirror`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CommittedNarrowBindings {
    pub(crate) cursors: Vec<NarrowLaneCursor>,
    /// Complete peer physical page table `(dst_rank, narrow_slot) -> [page_id; ceil(consumed/page_tokens)]`.
    /// Every logical block is guaranteed present with zero gaps or overlaps.
    pub(crate) peer_page_tables: BTreeMap<(usize, usize), Vec<u32>>,
    pub(crate) sampler_restores: Vec<SamplerRestoreSlot>,
    pub(crate) phase1_ops: usize,
    pub(crate) phase1_bytes: u64,
    pub(crate) phase2a_ops: usize,
    pub(crate) phase2b_ops: usize,
    pub(crate) phase2b_bytes: u64,
}

/// Resource owner providing per-rank `SessionCache` block pinning and
/// `PagePool` physical page allocation/release for mirror & hydration transfers.
pub(crate) trait PeerMirrorResources {
    fn pin_cached_block(&mut self, rank: usize, digest: BlockDigest) -> Result<u32>;
    fn unpin_cached_block(&mut self, rank: usize, digest: BlockDigest, phys_page_id: u32);
    fn alloc_page(&mut self, rank: usize) -> Result<u32>;
    fn free_page(&mut self, rank: usize, phys_page_id: u32);
}

/// Stage 1 (`BeginNarrowMirror`): pin all cached peer blocks, allocate fresh
/// peer pages for uncached immutable whole pages, and enqueue coalesced
/// per-plane `cuMemcpyPeerAsync` copies onto `mirror_streams[dst_rank]`.
///
/// On any pin, allocation, or copy error, rolls back every already-acquired
/// pin and page allocation cleanly before returning `Err`.
pub(crate) fn begin_phase1_mirror<B, R>(
    plan: &WideToNarrowPlan,
    memory: &PeerMemoryTable,
    mirror_streams: &[u64],
    phase1_events: &[u64],
    backend: &B,
    resources: &mut R,
) -> Result<Phase1MirrorHandle>
where
    B: PeerCopyBackend,
    R: PeerMirrorResources,
{
    let w = memory.world_size();
    ensure!(
        mirror_streams.len() == w && phase1_events.len() == w,
        "mirror_streams ({}) and phase1_events ({}) must match world_size ({w})",
        mirror_streams.len(),
        phase1_events.len()
    );

    let mut pinned_blocks = Vec::with_capacity(plan.phase1_cached_page_binds.len());
    for bind in &plan.phase1_cached_page_binds {
        match resources.pin_cached_block(bind.dst_rank, bind.block_digest) {
            Ok(phys_page_id) => pinned_blocks.push(PinnedPeerBlock {
                lane_id: bind.lane_id,
                dst_rank: bind.dst_rank,
                block_index: bind.block_index,
                block_digest: bind.block_digest,
                phys_page_id,
            }),
            Err(err) => {
                for pinned in pinned_blocks {
                    resources.unpin_cached_block(
                        pinned.dst_rank,
                        pinned.block_digest,
                        pinned.phys_page_id,
                    );
                }
                return Err(err).with_context(|| {
                    format!(
                        "pinning cached block {} on peer rank {} for lane {}",
                        bind.block_index, bind.dst_rank, bind.lane_id
                    )
                });
            }
        }
    }

    let mut allocated_phase1 = Vec::with_capacity(plan.phase1_page_copies.len());
    for copy in &plan.phase1_page_copies {
        match resources.alloc_page(copy.dst_rank) {
            Ok(dst_page_id) => allocated_phase1.push(ResolvedPageCopy {
                lane_id: copy.lane_id,
                src_rank: copy.src_rank,
                dst_rank: copy.dst_rank,
                block_index: copy.block_index,
                src_page_id: copy.src_page_id,
                dst_page_id,
            }),
            Err(err) => {
                for alloc in allocated_phase1 {
                    resources.free_page(alloc.dst_rank, alloc.dst_page_id);
                }
                for pinned in pinned_blocks {
                    resources.unpin_cached_block(
                        pinned.dst_rank,
                        pinned.block_digest,
                        pinned.phys_page_id,
                    );
                }
                return Err(err).with_context(|| {
                    format!(
                        "allocating Phase-1 peer page on rank {} for lane {} block {}",
                        copy.dst_rank, copy.lane_id, copy.block_index
                    )
                });
            }
        }
    }

    let ops = match coalesce_peer_page_copies(&allocated_phase1, memory) {
        Ok(ops) => ops,
        Err(err) => {
            for alloc in allocated_phase1 {
                resources.free_page(alloc.dst_rank, alloc.dst_page_id);
            }
            for pinned in pinned_blocks {
                resources.unpin_cached_block(
                    pinned.dst_rank,
                    pinned.block_digest,
                    pinned.phys_page_id,
                );
            }
            return Err(err);
        }
    };

    let mut phase1_bytes = 0u64;
    for op in &ops {
        if let Err(err) = backend.copy_peer_async(
            op.dst_rank,
            mirror_streams[op.dst_rank],
            op.dst_va,
            op.dst_ctx,
            op.src_va,
            op.src_ctx,
            op.bytes,
        ) {
            // Drain mirror streams before releasing backing pages on error.
            for (rank, &stream) in mirror_streams.iter().enumerate() {
                let _ = backend.stream_sync(rank, stream);
            }
            for alloc in allocated_phase1 {
                resources.free_page(alloc.dst_rank, alloc.dst_page_id);
            }
            for pinned in pinned_blocks {
                resources.unpin_cached_block(
                    pinned.dst_rank,
                    pinned.block_digest,
                    pinned.phys_page_id,
                );
            }
            return Err(err);
        }
        phase1_bytes = phase1_bytes.saturating_add(op.bytes as u64);
    }

    for rank in 0..w {
        if let Err(err) = backend.event_record(rank, phase1_events[rank], mirror_streams[rank]) {
            for (r, &stream) in mirror_streams.iter().enumerate() {
                let _ = backend.stream_sync(r, stream);
            }
            for alloc in allocated_phase1 {
                resources.free_page(alloc.dst_rank, alloc.dst_page_id);
            }
            for pinned in pinned_blocks {
                resources.unpin_cached_block(
                    pinned.dst_rank,
                    pinned.block_digest,
                    pinned.phys_page_id,
                );
            }
            return Err(err);
        }
    }

    Ok(Phase1MirrorHandle {
        pinned_blocks,
        allocated_phase1,
        mirror_streams: mirror_streams.to_vec(),
        phase1_ops: ops.len(),
        phase1_bytes,
    })
}

/// Abort an in-flight Phase-1 mirror cleanly (`AbortNarrowMirror`): drain
/// every mirror stream, unpin cached blocks and free Phase-1 pages on ranks
/// whose `stream_sync` succeeded, and withhold unproven ranks so active DMA
/// can never alias a freed page.
pub(crate) fn abort_phase1_mirror<B, R>(
    handle: Phase1MirrorHandle,
    mirror_streams: &[u64],
    backend: &B,
    resources: &mut R,
) -> Result<MirrorAbortSummary>
where
    B: PeerCopyBackend,
    R: PeerMirrorResources,
{
    let mut sync_ok = vec![true; mirror_streams.len()];
    let mut first_sync_error = None;
    for (rank, &stream) in mirror_streams.iter().enumerate() {
        if let Err(err) = backend.stream_sync(rank, stream) {
            sync_ok[rank] = false;
            if first_sync_error.is_none() {
                first_sync_error = Some((rank, err));
            }
        }
    }
    let mut unpinned_blocks = 0usize;
    for pinned in handle.pinned_blocks {
        if sync_ok.get(pinned.dst_rank).copied().unwrap_or(false) {
            resources.unpin_cached_block(pinned.dst_rank, pinned.block_digest, pinned.phys_page_id);
            unpinned_blocks += 1;
        }
    }
    let mut freed_pages = 0usize;
    for alloc in handle.allocated_phase1 {
        if sync_ok.get(alloc.dst_rank).copied().unwrap_or(false) {
            resources.free_page(alloc.dst_rank, alloc.dst_page_id);
            freed_pages += 1;
        }
    }
    if let Some((rank, err)) = first_sync_error {
        return Err(err).with_context(|| {
            format!("draining mirror stream on rank {rank} during Phase-1 abort")
        });
    }
    Ok(MirrorAbortSummary {
        unpinned_blocks,
        freed_pages,
    })
}

/// Guard owning Phase-1/Phase-2 mirror resources until commit succeeds.
/// Dropping it before `committed` first drains the Phase-1 mirror streams and
/// Phase-2 compute streams (best-effort), then rolls back every pinned cached
/// block and allocated page so a failed Phase-2 commit can neither leak
/// resources nor free memory still referenced by an in-flight DMA.
struct Phase2MirrorResources<'a, B: PeerCopyBackend, R: PeerMirrorResources> {
    resources: &'a mut R,
    backend: &'a B,
    mirror_streams: Vec<u64>,
    compute_streams: &'a [u64],
    pinned_blocks: Vec<PinnedPeerBlock>,
    allocated_phase1: Vec<ResolvedPageCopy>,
    extra_allocations: Vec<ResolvedPageCopy>,
    committed: bool,
}

impl<'a, B: PeerCopyBackend, R: PeerMirrorResources> Phase2MirrorResources<'a, B, R> {
    fn new(
        resources: &'a mut R,
        backend: &'a B,
        mirror_streams: Vec<u64>,
        compute_streams: &'a [u64],
        pinned_blocks: Vec<PinnedPeerBlock>,
        allocated_phase1: Vec<ResolvedPageCopy>,
        extra_capacity: usize,
    ) -> Self {
        Self {
            resources,
            backend,
            mirror_streams,
            compute_streams,
            pinned_blocks,
            allocated_phase1,
            extra_allocations: Vec::with_capacity(extra_capacity),
            committed: false,
        }
    }

    fn alloc_page(&mut self, rank: usize) -> Result<u32> {
        self.resources.alloc_page(rank)
    }
}

impl<B: PeerCopyBackend, R: PeerMirrorResources> Drop for Phase2MirrorResources<'_, B, R> {
    fn drop(&mut self) {
        if self.committed {
            return;
        }
        for (rank, &stream) in self.mirror_streams.iter().enumerate() {
            let _ = self.backend.stream_sync(rank, stream);
        }
        for (rank, &stream) in self
            .compute_streams
            .iter()
            .enumerate()
            .take(self.mirror_streams.len())
        {
            let _ = self.backend.stream_sync(rank, stream);
        }
        for copied in &self.extra_allocations {
            self.resources
                .free_page(copied.dst_rank, copied.dst_page_id);
        }
        for pinned in &self.pinned_blocks {
            self.resources.unpin_cached_block(
                pinned.dst_rank,
                pinned.block_digest,
                pinned.phys_page_id,
            );
        }
        for copied in &self.allocated_phase1 {
            self.resources
                .free_page(copied.dst_rank, copied.dst_page_id);
        }
    }
}

/// Stages 2a & 2b (`CommitNarrow`): synchronize Phase 1 and Wide decode,
/// evacuate colliding owner slots (Phase 2a + cross-rank barrier), execute
/// Phase-2b tail-page and continuation-state P2P copies, and assemble complete
/// verified per-rank narrow `page_tables`.
pub(crate) fn commit_phase2_mirror<B, R, BarrierFn>(
    handle: Phase1MirrorHandle,
    plan: &WideToNarrowPlan,
    memory: &PeerMemoryTable,
    page_tokens: usize,
    compute_streams: &[u64],
    phase1_events: &[u64],
    backend: &B,
    resources: &mut R,
    mut on_phase2a_barrier: BarrierFn,
) -> Result<CommittedNarrowBindings>
where
    B: PeerCopyBackend,
    R: PeerMirrorResources,
    BarrierFn: FnMut() -> Result<()>,
{
    let Phase1MirrorHandle {
        pinned_blocks,
        allocated_phase1,
        mirror_streams,
        phase1_ops,
        phase1_bytes,
    } = handle;
    let mut mirror_res = Phase2MirrorResources::new(
        resources,
        backend,
        mirror_streams,
        compute_streams,
        pinned_blocks,
        allocated_phase1,
        plan.phase2_tail_page_copies.len(),
    );
    let w = memory.world_size();
    ensure!(page_tokens > 0, "page_tokens must be positive");
    ensure!(
        compute_streams.len() == w && phase1_events.len() == w,
        "compute_streams and phase1_events must match world_size ({w})"
    );

    // Ensure Phase 1 whole-page copies have landed before Phase 2 starts.
    for (rank, (&stream, &event)) in compute_streams.iter().zip(phase1_events.iter()).enumerate() {
        backend.stream_wait_event(rank, stream, event)?;
        backend.stream_sync(rank, stream)?;
    }

    // Phase 2a: intra-rank D2D slot evacuation for colliding owner slots.
    let mut phase2a_ops = 0usize;
    for mv in &plan.local_slot_moves {
        let (src_va, _, row_bytes) = memory.live_state_row_va(mv.rank, mv.from_slot)?;
        let (dst_va, _, _) = memory.live_state_row_va(mv.rank, mv.to_slot)?;
        ensure!(
            mv.state_bytes == row_bytes,
            "Phase-2a state move bytes {} disagree with mapped live state_pool block {row_bytes}",
            mv.state_bytes
        );
        backend.copy_dtod_async(mv.rank, compute_streams[mv.rank], dst_va, src_va, row_bytes)?;
        phase2a_ops += 1;

        if mv.histogram_bytes > 0 {
            if let Some((h_src, _, h_bytes)) = memory.histogram_row_va(mv.rank, mv.from_slot)? {
                let (h_dst, _, _) = memory
                    .histogram_row_va(mv.rank, mv.to_slot)?
                    .expect("same rank histogram_pool present");
                ensure!(
                    mv.histogram_bytes == h_bytes,
                    "Phase-2a histogram move bytes {} disagree with mapped stride {h_bytes}",
                    mv.histogram_bytes
                );
                backend.copy_dtod_async(
                    mv.rank,
                    compute_streams[mv.rank],
                    h_dst,
                    h_src,
                    h_bytes,
                )?;
                phase2a_ops += 1;
            }
        }
    }
    for (rank, &stream) in compute_streams.iter().enumerate() {
        backend.stream_sync(rank, stream)?;
    }
    on_phase2a_barrier()?;

    // Phase 2b: inter-rank P2P copies of 0–1 mutable tail page + live continuation row
    // (+ optional histogram), reading post-2a `src_slot == dst_slot == narrow_slot`.
    for copy in &plan.phase2_tail_page_copies {
        let dst_page_id = mirror_res.alloc_page(copy.dst_rank).with_context(|| {
            format!(
                "allocating Phase-2b tail page on rank {} for lane {}",
                copy.dst_rank, copy.lane_id
            )
        })?;
        mirror_res.extra_allocations.push(ResolvedPageCopy {
            lane_id: copy.lane_id,
            src_rank: copy.src_rank,
            dst_rank: copy.dst_rank,
            block_index: copy.block_index,
            src_page_id: copy.src_page_id,
            dst_page_id,
        });
    }
    let tail_ops = coalesce_peer_page_copies(&mirror_res.extra_allocations, memory)?;
    let mut phase2b_ops = 0usize;
    let mut phase2b_bytes = 0u64;
    for op in &tail_ops {
        backend.copy_peer_async(
            op.dst_rank,
            compute_streams[op.dst_rank],
            op.dst_va,
            op.dst_ctx,
            op.src_va,
            op.src_ctx,
            op.bytes,
        )?;
        phase2b_ops += 1;
        phase2b_bytes = phase2b_bytes.saturating_add(op.bytes as u64);
    }

    for copy in &plan.phase2_state_copies {
        let (src_va, src_ctx, row_bytes) =
            memory.live_state_row_va(copy.src_rank, copy.src_slot)?;
        let (dst_va, dst_ctx, _) = memory.live_state_row_va(copy.dst_rank, copy.dst_slot)?;
        ensure!(
            copy.state_bytes == row_bytes,
            "Phase-2b state copy bytes {} disagree with mapped live state_pool block {row_bytes}",
            copy.state_bytes
        );
        backend.copy_peer_async(
            copy.dst_rank,
            compute_streams[copy.dst_rank],
            dst_va,
            dst_ctx,
            src_va,
            src_ctx,
            row_bytes,
        )?;
        phase2b_ops += 1;
        phase2b_bytes = phase2b_bytes.saturating_add(row_bytes as u64);

        if copy.histogram_bytes > 0 {
            if let Some((h_src, h_src_ctx, h_bytes)) =
                memory.histogram_row_va(copy.src_rank, copy.src_slot)?
            {
                let (h_dst, h_dst_ctx, _) = memory
                    .histogram_row_va(copy.dst_rank, copy.dst_slot)?
                    .expect("validated cross-rank histogram_pool present");
                ensure!(
                    copy.histogram_bytes == h_bytes,
                    "Phase-2b histogram copy bytes {} disagree with mapped stride {h_bytes}",
                    copy.histogram_bytes
                );
                backend.copy_peer_async(
                    copy.dst_rank,
                    compute_streams[copy.dst_rank],
                    h_dst,
                    h_dst_ctx,
                    h_src,
                    h_src_ctx,
                    h_bytes,
                )?;
                phase2b_ops += 1;
                phase2b_bytes = phase2b_bytes.saturating_add(h_bytes as u64);
            }
        }
    }

    for (rank, &stream) in compute_streams.iter().enumerate() {
        backend.stream_sync(rank, stream)?;
    }

    // Assemble and verify complete per-peer `page_tables[narrow_slot]` covering
    // every logical block `0..ceil(consumed_tokens / page_tokens)` with zero gaps
    // using dense `(cursor_idx * w + dst_rank)` bitset-tracked buffers.
    let lane_index = SortedLaneIndex::from_cursors(&plan.cursors);
    let num_cursors = plan.cursors.len();
    let mut stages: Vec<Option<PeerPageStage>> =
        (0..num_cursors.saturating_mul(w)).map(|_| None).collect();
    let mut stage_order: Vec<(usize, usize, usize)> =
        Vec::with_capacity(num_cursors.saturating_mul(w.saturating_sub(1)));
    for (cursor_idx, cursor) in plan.cursors.iter().enumerate() {
        let total_pages = cursor.consumed_tokens.div_ceil(page_tokens);
        for dst_rank in 0..w {
            if dst_rank == cursor.owner_rank {
                continue;
            }
            let flat = cursor_idx * w + dst_rank;
            stages[flat] = Some(PeerPageStage::new(total_pages));
            stage_order.push((dst_rank, cursor.narrow_slot, flat));
        }
    }
    let mut insert_block =
        |dst_rank: usize, lane_id: u64, block_index: usize, page_id: u32| -> Result<()> {
            let cursor_idx = lane_index
                .get(lane_id)
                .with_context(|| format!("unknown lane_id {lane_id} in mirror handle"))?;
            let cursor = &plan.cursors[cursor_idx];
            let stage = (dst_rank < w)
                .then(|| stages[cursor_idx * w + dst_rank].as_mut())
                .flatten()
                .with_context(|| {
                    format!(
                        "unexpected binding for rank {dst_rank} narrow_slot {}",
                        cursor.narrow_slot
                    )
                })?;
            match stage.insert(block_index, page_id) {
                Ok(()) => Ok(()),
                Err(BlockInsertErr::OutOfRange { len }) => {
                    bail!("block_index {block_index} out of range (len={len}) for lane {lane_id}")
                }
                Err(BlockInsertErr::Duplicate) => bail!(
                    "duplicate block_index {block_index} binding on rank {dst_rank} narrow_slot {}",
                    cursor.narrow_slot
                ),
            }
        };

    for pinned in &mirror_res.pinned_blocks {
        insert_block(
            pinned.dst_rank,
            pinned.lane_id,
            pinned.block_index,
            pinned.phys_page_id,
        )?;
    }
    for copied in mirror_res
        .allocated_phase1
        .iter()
        .chain(mirror_res.extra_allocations.iter())
    {
        insert_block(
            copied.dst_rank,
            copied.lane_id,
            copied.block_index,
            copied.dst_page_id,
        )?;
    }

    stage_order.sort_unstable_by_key(|&(dst_rank, narrow_slot, _)| (dst_rank, narrow_slot));
    let mut peer_page_tables = BTreeMap::new();
    for (dst_rank, narrow_slot, flat) in stage_order {
        let stage = stages[flat]
            .take()
            .expect("staged peer table present for stage_order entry");
        let resolved = match stage.into_complete() {
            Ok(pages) => pages,
            Err(idx) => bail!(
                "incomplete page table for rank {dst_rank} narrow_slot {narrow_slot}: missing block {idx}"
            ),
        };
        peer_page_tables.insert((dst_rank, narrow_slot), resolved);
    }

    mirror_res.committed = true;
    Ok(CommittedNarrowBindings {
        cursors: plan.cursors.clone(),
        peer_page_tables,
        sampler_restores: plan.phase2_sampler_restores.clone(),
        phase1_ops,
        phase1_bytes,
        phase2a_ops,
        phase2b_ops,
        phase2b_bytes,
    })
}

/// Exact quiesced state of one live lane at the Phase-2 `Wide -> Narrow` commit
/// boundary after overlapped Phase-1 DMA finishes while DP4 decode ran.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct LiveCommitLane {
    pub(crate) lane_id: u64,
    pub(crate) owner_rank: usize,
    pub(crate) owner_slot: usize,
    pub(crate) consumed_tokens: usize,
    pub(crate) pending_token: Option<u32>,
    pub(crate) penalties_active: bool,
    pub(crate) block_digests: std::sync::Arc<[BlockDigest]>,
    pub(crate) page_ids: Vec<u32>,
}

/// Execute Phase 2a + barrier + Phase 2b while reconciling against the live
/// post-Phase-1 lane set at the quiesced flip boundary:
/// - Planned lanes that finished during Phase 1 release 100% of their Phase-1
///   peer page leases and cached-block pins with zero leaks;
/// - Surviving lanes reuse every immutable Phase-1 block and copy only newly
///   crossed blocks + current tail page + fresh `live_state_row_va` + optional
///   histogram, updating `cursors` and `sampler_restores` to the exact live
///   `consumed_tokens` / `pending_token`;
/// - Unexpected lanes absent from `plan` fail closed after releasing 100% of
///   Phase-1 resources so the caller stays cleanly in `Wide`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn commit_phase2_mirror_live<B, R, BarrierFn>(
    handle: Phase1MirrorHandle,
    plan: &WideToNarrowPlan,
    live_lanes: &[LiveCommitLane],
    memory: &PeerMemoryTable,
    page_tokens: usize,
    compute_streams: &[u64],
    phase1_events: &[u64],
    backend: &B,
    resources: &mut R,
    mut on_phase2a_barrier: BarrierFn,
) -> Result<CommittedNarrowBindings>
where
    B: PeerCopyBackend,
    R: PeerMirrorResources,
    BarrierFn: FnMut() -> Result<()>,
{
    let Phase1MirrorHandle {
        pinned_blocks,
        allocated_phase1,
        mirror_streams,
        phase1_ops,
        phase1_bytes,
    } = handle;
    let mut mirror_res = Phase2MirrorResources::new(
        resources,
        backend,
        mirror_streams,
        compute_streams,
        pinned_blocks,
        allocated_phase1,
        0,
    );
    let w = memory.world_size();

    if page_tokens == 0 || compute_streams.len() != w || phase1_events.len() != w {
        bail!(
            "invalid Phase-2 live commit geometry (page_tokens={page_tokens}, streams={}, events={}, world={w})",
            compute_streams.len(),
            phase1_events.len()
        );
    }

    for (rank, (&stream, &event)) in compute_streams.iter().zip(phase1_events.iter()).enumerate() {
        backend.stream_wait_event(rank, stream, event)?;
        backend.stream_sync(rank, stream)?;
    }

    let plan_index = SortedLaneIndex::from_cursors(&plan.cursors);
    let num_plan = plan.cursors.len();
    let mut live_by_plan_idx: Vec<Option<&LiveCommitLane>> = vec![None; num_plan];
    let mut live_count = 0usize;
    for lane in live_lanes {
        let Some(cursor_idx) = plan_index.get(lane.lane_id) else {
            bail!(
                "lane {} arrived during Phase-1 mirror; aborting Phase-2 commit cleanly",
                lane.lane_id
            );
        };
        if live_by_plan_idx[cursor_idx].is_some() {
            bail!("duplicate live lane_id {} at Phase-2 commit", lane.lane_id);
        }
        let cursor = &plan.cursors[cursor_idx];
        let needed_pages = lane.consumed_tokens.div_ceil(page_tokens);
        if lane.owner_rank != cursor.owner_rank
            || lane.consumed_tokens < cursor.consumed_tokens
            || lane.page_ids.len() < needed_pages
        {
            bail!(
                "inconsistent live lane {} state at Phase-2 commit (owner {}, consumed {} vs {}, pages {} < {})",
                lane.lane_id,
                lane.owner_rank,
                lane.consumed_tokens,
                cursor.consumed_tokens,
                lane.page_ids.len(),
                needed_pages
            );
        }
        live_by_plan_idx[cursor_idx] = Some(lane);
        live_count += 1;
    }

    // Reclaim Phase-1 resources for lanes that finished while Phase 1 overlapped DP4 decode.
    let mut surviving_pinned = Vec::with_capacity(mirror_res.pinned_blocks.len());
    for pinned in std::mem::take(&mut mirror_res.pinned_blocks) {
        if plan_index
            .get(pinned.lane_id)
            .is_some_and(|idx| live_by_plan_idx[idx].is_some())
        {
            surviving_pinned.push(pinned);
        } else {
            mirror_res.resources.unpin_cached_block(
                pinned.dst_rank,
                pinned.block_digest,
                pinned.phys_page_id,
            );
        }
    }
    mirror_res.pinned_blocks = surviving_pinned;
    let mut surviving_phase1 = Vec::with_capacity(mirror_res.allocated_phase1.len());
    for copied in std::mem::take(&mut mirror_res.allocated_phase1) {
        if plan_index
            .get(copied.lane_id)
            .is_some_and(|idx| live_by_plan_idx[idx].is_some())
        {
            surviving_phase1.push(copied);
        } else {
            mirror_res
                .resources
                .free_page(copied.dst_rank, copied.dst_page_id);
        }
    }
    mirror_res.allocated_phase1 = surviving_phase1;

    // Phase 2a: intra-rank D2D slot evacuation for surviving colliding owners.
    let mut phase2a_ops = 0usize;
    for mv in &plan.local_slot_moves {
        let Some(live) = plan_index
            .get(mv.lane_id)
            .and_then(|idx| live_by_plan_idx[idx])
        else {
            continue;
        };
        let (src_va, _, row_bytes) = memory.live_state_row_va(mv.rank, mv.from_slot)?;
        let (dst_va, _, _) = memory.live_state_row_va(mv.rank, mv.to_slot)?;
        ensure!(
            mv.state_bytes == row_bytes,
            "Phase-2a state move bytes {} disagree with mapped live state_pool block {row_bytes}",
            mv.state_bytes
        );
        backend.copy_dtod_async(mv.rank, compute_streams[mv.rank], dst_va, src_va, row_bytes)?;
        phase2a_ops += 1;

        if live.penalties_active {
            if let Some((h_src, _, h_bytes)) = memory.histogram_row_va(mv.rank, mv.from_slot)? {
                let (h_dst, _, _) = memory
                    .histogram_row_va(mv.rank, mv.to_slot)?
                    .expect("same rank histogram_pool present");
                backend.copy_dtod_async(
                    mv.rank,
                    compute_streams[mv.rank],
                    h_dst,
                    h_src,
                    h_bytes,
                )?;
                phase2a_ops += 1;
            }
        }
    }
    for (rank, &stream) in compute_streams.iter().enumerate() {
        backend.stream_sync(rank, stream)?;
    }
    on_phase2a_barrier()?;

    // Dense 1-bit-per-block presence bitsets indexed by `(cursor_idx * w + dst_rank)`
    // replace `BTreeSet<(usize, u64, usize)>` for O(1) Phase-1 bound checks.
    let mut bound_bits: Vec<Vec<u64>> = (0..num_plan.saturating_mul(w))
        .map(|_| Vec::new())
        .collect();
    for &(lane_id, cursor_idx) in &plan_index.entries {
        let Some(live) = live_by_plan_idx[cursor_idx] else {
            continue;
        };
        debug_assert_eq!(live.lane_id, lane_id);
        let words = live.consumed_tokens.div_ceil(page_tokens).div_ceil(64);
        for dst_rank in 0..w {
            if dst_rank != live.owner_rank {
                bound_bits[cursor_idx * w + dst_rank] = vec![0u64; words];
            }
        }
    }
    let mark_bound = |bits: &mut [Vec<u64>], dst_rank: usize, lane_id: u64, block_index: usize| {
        if dst_rank >= w {
            return;
        }
        if let Some(cursor_idx) = plan_index.get(lane_id) {
            let words = &mut bits[cursor_idx * w + dst_rank];
            let word_idx = block_index >> 6;
            if word_idx < words.len() {
                words[word_idx] |= 1u64 << (block_index & 63);
            }
        }
    };
    for p in &mirror_res.pinned_blocks {
        mark_bound(&mut bound_bits, p.dst_rank, p.lane_id, p.block_index);
    }
    for c in &mirror_res.allocated_phase1 {
        mark_bound(&mut bound_bits, c.dst_rank, c.lane_id, c.block_index);
    }

    // Phase 2b: copy every newly crossed whole block + current tail page + live SWA row.
    // Iterates surviving lanes in exact ascending `lane_id` order (`plan_index.entries`).
    for &(lane_id, cursor_idx) in &plan_index.entries {
        let Some(live) = live_by_plan_idx[cursor_idx] else {
            continue;
        };
        let total_pages = live.consumed_tokens.div_ceil(page_tokens);
        for dst_rank in 0..w {
            if dst_rank == live.owner_rank {
                continue;
            }
            let words = &bound_bits[cursor_idx * w + dst_rank];
            for block_index in 0..total_pages {
                if (words[block_index >> 6] & (1u64 << (block_index & 63))) != 0 {
                    continue;
                }
                let dst_page_id = mirror_res.alloc_page(dst_rank).with_context(|| {
                    format!(
                        "allocating Phase-2b delta/tail page on rank {dst_rank} for lane {lane_id}"
                    )
                })?;
                mirror_res.extra_allocations.push(ResolvedPageCopy {
                    lane_id,
                    src_rank: live.owner_rank,
                    dst_rank,
                    block_index,
                    src_page_id: live.page_ids[block_index],
                    dst_page_id,
                });
            }
        }
    }

    let delta_ops = coalesce_peer_page_copies(&mirror_res.extra_allocations, memory)?;
    let mut phase2b_ops = 0usize;
    let mut phase2b_bytes = 0u64;
    for op in &delta_ops {
        backend.copy_peer_async(
            op.dst_rank,
            compute_streams[op.dst_rank],
            op.dst_va,
            op.dst_ctx,
            op.src_va,
            op.src_ctx,
            op.bytes,
        )?;
        phase2b_ops += 1;
        phase2b_bytes = phase2b_bytes.saturating_add(op.bytes as u64);
    }

    for copy in &plan.phase2_state_copies {
        let Some(live) = plan_index
            .get(copy.lane_id)
            .and_then(|idx| live_by_plan_idx[idx])
        else {
            continue;
        };
        let (src_va, src_ctx, row_bytes) =
            memory.live_state_row_va(copy.src_rank, copy.src_slot)?;
        let (dst_va, dst_ctx, _) = memory.live_state_row_va(copy.dst_rank, copy.dst_slot)?;
        ensure!(
            copy.state_bytes == row_bytes,
            "Phase-2b state copy bytes {} disagree with mapped live state_pool block {row_bytes}",
            copy.state_bytes
        );
        backend.copy_peer_async(
            copy.dst_rank,
            compute_streams[copy.dst_rank],
            dst_va,
            dst_ctx,
            src_va,
            src_ctx,
            row_bytes,
        )?;
        phase2b_ops += 1;
        phase2b_bytes = phase2b_bytes.saturating_add(row_bytes as u64);

        if live.penalties_active {
            if let Some((h_src, h_src_ctx, h_bytes)) =
                memory.histogram_row_va(copy.src_rank, copy.src_slot)?
            {
                let (h_dst, h_dst_ctx, _) = memory
                    .histogram_row_va(copy.dst_rank, copy.dst_slot)?
                    .expect("validated cross-rank histogram_pool present");
                backend.copy_peer_async(
                    copy.dst_rank,
                    compute_streams[copy.dst_rank],
                    h_dst,
                    h_dst_ctx,
                    h_src,
                    h_src_ctx,
                    h_bytes,
                )?;
                phase2b_ops += 1;
                phase2b_bytes = phase2b_bytes.saturating_add(h_bytes as u64);
            }
        }
    }

    for (rank, &stream) in compute_streams.iter().enumerate() {
        backend.stream_sync(rank, stream)?;
    }

    let mut updated_cursors: Vec<NarrowLaneCursor> = Vec::with_capacity(live_count);
    let mut stages: Vec<Option<PeerPageStage>> =
        (0..num_plan.saturating_mul(w)).map(|_| None).collect();
    let mut stage_order: Vec<(usize, usize, usize)> =
        Vec::with_capacity(live_count.saturating_mul(w.saturating_sub(1)));
    for (cursor_idx, cursor) in plan.cursors.iter().enumerate() {
        let Some(live) = live_by_plan_idx[cursor_idx] else {
            continue;
        };
        let updated = NarrowLaneCursor {
            lane_id: cursor.lane_id,
            owner_rank: cursor.owner_rank,
            narrow_slot: cursor.narrow_slot,
            consumed_tokens: live.consumed_tokens,
            pending_token: live.pending_token,
        };
        let total_pages = live.consumed_tokens.div_ceil(page_tokens);
        for dst_rank in 0..w {
            if dst_rank == cursor.owner_rank {
                continue;
            }
            let flat = cursor_idx * w + dst_rank;
            stages[flat] = Some(PeerPageStage::new(total_pages));
            stage_order.push((dst_rank, cursor.narrow_slot, flat));
        }
        updated_cursors.push(updated);
    }

    let mut insert_block =
        |dst_rank: usize, lane_id: u64, block_index: usize, page_id: u32| -> Result<()> {
            let cursor_idx = plan_index
                .get(lane_id)
                .filter(|&idx| live_by_plan_idx[idx].is_some())
                .with_context(|| format!("unknown lane_id {lane_id} in live Phase-2 commit"))?;
            let cursor = &plan.cursors[cursor_idx];
            let stage = (dst_rank < w)
                .then(|| stages[cursor_idx * w + dst_rank].as_mut())
                .flatten()
                .with_context(|| {
                    format!(
                        "unexpected binding for rank {dst_rank} narrow_slot {}",
                        cursor.narrow_slot
                    )
                })?;
            match stage.insert(block_index, page_id) {
                Ok(()) => Ok(()),
                Err(BlockInsertErr::OutOfRange { len }) => {
                    bail!("block_index {block_index} out of range (len={len}) for lane {lane_id}")
                }
                Err(BlockInsertErr::Duplicate) => bail!(
                    "duplicate block_index {block_index} binding on rank {dst_rank} narrow_slot {}",
                    cursor.narrow_slot
                ),
            }
        };

    for pinned in &mirror_res.pinned_blocks {
        insert_block(
            pinned.dst_rank,
            pinned.lane_id,
            pinned.block_index,
            pinned.phys_page_id,
        )?;
    }
    for copied in mirror_res
        .allocated_phase1
        .iter()
        .chain(mirror_res.extra_allocations.iter())
    {
        insert_block(
            copied.dst_rank,
            copied.lane_id,
            copied.block_index,
            copied.dst_page_id,
        )?;
    }

    stage_order.sort_unstable_by_key(|&(dst_rank, narrow_slot, _)| (dst_rank, narrow_slot));
    let mut peer_page_tables = BTreeMap::new();
    for (dst_rank, narrow_slot, flat) in stage_order {
        let stage = stages[flat]
            .take()
            .expect("staged live peer table present for stage_order entry");
        let resolved = match stage.into_complete() {
            Ok(pages) => pages,
            Err(idx) => bail!(
                "incomplete live page table for rank {dst_rank} narrow_slot {narrow_slot}: missing block {idx}"
            ),
        };
        peer_page_tables.insert((dst_rank, narrow_slot), resolved);
    }

    let updated_restores: Vec<SamplerRestoreSlot> = plan
        .phase2_sampler_restores
        .iter()
        .filter_map(|sr| {
            let live = plan_index
                .get(sr.lane_id)
                .and_then(|idx| live_by_plan_idx[idx])?;
            Some(SamplerRestoreSlot {
                rank: sr.rank,
                lane_id: sr.lane_id,
                narrow_slot: sr.narrow_slot,
                consumed_tokens: live.consumed_tokens,
                relocated_owner: sr.relocated_owner,
            })
        })
        .collect();

    mirror_res.committed = true;
    Ok(CommittedNarrowBindings {
        cursors: updated_cursors,
        peer_page_tables,
        sampler_restores: updated_restores,
        phase1_ops,
        phase1_bytes,
        phase2a_ops,
        phase2b_ops,
        phase2b_bytes,
    })
}

/// Verified per-peer physical bindings produced by [`execute_checkpoint_hydration`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct HydratedCheckpointBindings {
    pub(crate) checkpoint_id: u64,
    pub(crate) source_rank: usize,
    pub(crate) hit_blocks: usize,
    pub(crate) hit_tokens: usize,
    /// Complete per-peer page IDs for blocks `0..hit_blocks`.
    pub(crate) peer_page_tables: BTreeMap<usize, Vec<u32>>,
    pub(crate) peer_snapshot_slots: BTreeMap<usize, usize>,
    pub(crate) dma_ops: usize,
    pub(crate) dma_bytes: u64,
}

/// Execute a burst-and-return [`CheckpointHydrationPlan`] over PCIe P2P:
/// pre-validates snapshot destinations, pins cached prefix blocks on peers,
/// allocates & copies only missing KV pages (coalesced per plane), and copies
/// the parked snapshot row when present. On error, drains dirty peer streams
/// and rolls back pins/pages on every drained rank (withholding unproven ranks
/// whose rollback `stream_sync` failed).
#[allow(clippy::too_many_arguments)]
pub(crate) fn execute_checkpoint_hydration<B, PinFn, AllocFn, UnpinFn, FreeFn>(
    plan: &CheckpointHydrationPlan,
    src_snapshot_slot: Option<usize>,
    dst_snapshot_slots: &BTreeMap<usize, usize>,
    memory: &PeerMemoryTable,
    streams: &[u64],
    backend: &B,
    mut pin_cached_block: PinFn,
    mut alloc_page: AllocFn,
    mut unpin_cached_block: UnpinFn,
    mut free_page: FreeFn,
) -> Result<HydratedCheckpointBindings>
where
    B: PeerCopyBackend,
    PinFn: FnMut(usize, BlockDigest) -> Result<u32>,
    AllocFn: FnMut(usize) -> Result<u32>,
    UnpinFn: FnMut(usize, BlockDigest, u32),
    FreeFn: FnMut(usize, u32),
{
    let w = memory.world_size();
    ensure!(
        streams.len() == w,
        "streams length ({}) must match world_size ({w})",
        streams.len()
    );
    let mut snapshot_copies: Vec<(usize, usize, u64, u64, u64, u64, usize)> = Vec::new();
    if plan.snapshot_copies > 0 {
        let src_slot = src_snapshot_slot
            .context("CheckpointHydrationPlan requests snapshot copy without src_snapshot_slot")?;
        let (src_va, src_ctx, row_bytes) = memory.state_row_va(plan.source_rank, src_slot)?;
        for dst_rank in 0..w {
            if dst_rank == plan.source_rank {
                continue;
            }
            let &dst_slot = dst_snapshot_slots.get(&dst_rank).with_context(|| {
                format!("missing destination snapshot slot for peer rank {dst_rank}")
            })?;
            let (dst_va, dst_ctx, _) = memory.state_row_va(dst_rank, dst_slot)?;
            snapshot_copies.push((
                dst_rank, dst_slot, dst_va, dst_ctx, src_va, src_ctx, row_bytes,
            ));
        }
    }

    let mut pinned_blocks: Vec<(usize, BlockDigest, u32)> =
        Vec::with_capacity(plan.cached_page_binds.len());
    let mut allocated_pages: Vec<(usize, u32)> = Vec::with_capacity(plan.page_copies.len());
    let mut dirty_streams = vec![false; w];
    let mut synced_ok = vec![false; w];

    let result: Result<HydratedCheckpointBindings> = (|| {
        let mut stages: Vec<Option<PeerPageStage>> = (0..w)
            .map(|r| (r != plan.source_rank).then(|| PeerPageStage::new(plan.hit_blocks)))
            .collect();
        for bind in &plan.cached_page_binds {
            let phys = pin_cached_block(bind.dst_rank, bind.block_digest)?;
            pinned_blocks.push((bind.dst_rank, bind.block_digest, phys));
            let stage = stages
                .get_mut(bind.dst_rank)
                .and_then(Option::as_mut)
                .with_context(|| format!("unexpected hydration bind for rank {}", bind.dst_rank))?;
            stage
                .insert(bind.block_index, phys)
                .map_err(|e| anyhow::anyhow!("hydration bind block {}: {e:?}", bind.block_index))?;
        }
        let mut resolved_copies = Vec::with_capacity(plan.page_copies.len());
        for copy in &plan.page_copies {
            let dst_page_id = alloc_page(copy.dst_rank)?;
            allocated_pages.push((copy.dst_rank, dst_page_id));
            let stage = stages
                .get_mut(copy.dst_rank)
                .and_then(Option::as_mut)
                .with_context(|| format!("unexpected hydration copy for rank {}", copy.dst_rank))?;
            stage
                .insert(copy.block_index, dst_page_id)
                .map_err(|e| anyhow::anyhow!("hydration copy block {}: {e:?}", copy.block_index))?;
            resolved_copies.push(ResolvedPageCopy {
                lane_id: copy.lane_id,
                src_rank: copy.src_rank,
                dst_rank: copy.dst_rank,
                block_index: copy.block_index,
                src_page_id: copy.src_page_id,
                dst_page_id,
            });
        }
        let page_ops = coalesce_peer_page_copies(&resolved_copies, memory)?;
        let (mut dma_ops, mut dma_bytes) = (0usize, 0u64);
        for op in &page_ops {
            dirty_streams[op.dst_rank] = true;
            backend.copy_peer_async(
                op.dst_rank,
                streams[op.dst_rank],
                op.dst_va,
                op.dst_ctx,
                op.src_va,
                op.src_ctx,
                op.bytes,
            )?;
            dma_ops += 1;
            dma_bytes = dma_bytes.saturating_add(op.bytes as u64);
        }
        let mut peer_snapshot_slots = BTreeMap::new();
        for &(dst_rank, dst_slot, dst_va, dst_ctx, src_va, src_ctx, row_bytes) in &snapshot_copies {
            dirty_streams[dst_rank] = true;
            backend.copy_peer_async(
                dst_rank,
                streams[dst_rank],
                dst_va,
                dst_ctx,
                src_va,
                src_ctx,
                row_bytes,
            )?;
            dma_ops += 1;
            dma_bytes = dma_bytes.saturating_add(row_bytes as u64);
            peer_snapshot_slots.insert(dst_rank, dst_slot);
        }
        for (rank, &stream) in streams.iter().enumerate() {
            if rank != plan.source_rank {
                backend.stream_sync(rank, stream)?;
                synced_ok[rank] = true;
            }
        }
        let mut peer_page_tables = BTreeMap::new();
        for (rank, maybe_stage) in stages.into_iter().enumerate() {
            let Some(stage) = maybe_stage else { continue };
            let pages = stage.into_complete().map_err(|idx| {
                anyhow::anyhow!(
                    "incomplete hydrated page table for rank {rank}: missing block {idx}"
                )
            })?;
            peer_page_tables.insert(rank, pages);
        }
        Ok(HydratedCheckpointBindings {
            checkpoint_id: plan.checkpoint_id,
            source_rank: plan.source_rank,
            hit_blocks: plan.hit_blocks,
            hit_tokens: plan.hit_tokens,
            peer_page_tables,
            peer_snapshot_slots,
            dma_ops,
            dma_bytes,
        })
    })();

    let Err(err) = result else {
        return result;
    };
    let mut safe_to_release = vec![true; w];
    let mut first_drain_err = None;
    for (rank, &stream) in streams.iter().enumerate() {
        if dirty_streams[rank] && !synced_ok[rank] {
            if let Err(drain_err) = backend.stream_sync(rank, stream) {
                safe_to_release[rank] = false;
                if first_drain_err.is_none() {
                    first_drain_err = Some((rank, drain_err));
                }
            }
        }
    }
    for &(rank, page_id) in allocated_pages.iter().rev() {
        if safe_to_release.get(rank).copied().unwrap_or(false) {
            free_page(rank, page_id);
        }
    }
    for &(rank, digest, phys_page_id) in pinned_blocks.iter().rev() {
        if safe_to_release.get(rank).copied().unwrap_or(false) {
            unpin_cached_block(rank, digest, phys_page_id);
        }
    }
    if let Some((rank, drain_err)) = first_drain_err {
        return Err(drain_err.context(format!(
            "checkpoint hydration withheld rollback on rank {rank} after: {err:#}"
        )));
    }
    Err(err)
}

/// Construct a [`PeerRankMemory`] from a rank's live mapped KV planes,
/// `LoadPlan`, `state_block_rows`, and `CUcontext` handle.
pub(crate) fn peer_rank_memory_from_plan(
    rank: usize,
    context: u64,
    kv_planes: &[KvPlane],
    plan: &ember_core::LoadPlan,
    state_va: u64,
    state_block_rows: usize,
    histogram_va: Option<u64>,
) -> Result<PeerRankMemory> {
    let state_buf = plan
        .buffers
        .iter()
        .find(|b| b.name == "state_pool")
        .filter(|b| b.shape.len() == 2 && b.shape[0] > 0 && b.shape[1] > 0)
        .context("dual-mode peer memory requires a 2D state_pool buffer")?;
    let state_stride = state_buf.shape[1];
    let state_rows = usize::try_from(state_buf.shape[0].min(state_buf.capacity / state_stride))
        .context("state_pool row count overflows usize")?;
    let state_pool = PeerRowPool {
        base_va: state_va,
        row_stride: state_stride,
        rows: state_rows,
    };

    let histogram_pool = match histogram_va {
        Some(va) if va != 0 => plan
            .buffers
            .iter()
            .find(|b| b.name == "admission_histogram")
            .and_then(|b| {
                let rows = usize::try_from(*b.shape.first()?).ok()?;
                if rows == 0 || b.capacity == 0 || !b.capacity.is_multiple_of(rows as u64) {
                    return None;
                }
                Some(PeerRowPool {
                    base_va: va,
                    row_stride: b.capacity / rows as u64,
                    rows,
                })
            }),
        _ => None,
    };

    Ok(PeerRankMemory {
        rank,
        context,
        kv_planes: kv_planes.to_vec(),
        state_pool,
        state_block_rows: state_block_rows.max(1),
        histogram_pool,
    })
}

#[cfg(test)]
pub(crate) mod test_vram {
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;

    use super::*;

    /// Byte-accurate multi-GPU VRAM simulator enforcing VA bounds, context
    /// handles, and stream/event sequencing for CPU verification of
    /// [`PeerCopyBackend`].
    pub(crate) struct MockVramPeerBackend {
        regions: Mutex<Vec<MockRegion>>,
        peer_copies: AtomicUsize,
        peer_copy_attempts: Mutex<HashMap<usize, usize>>,
        peer_copy_fail_after: Mutex<HashMap<usize, usize>>,
        stream_sync_ranks: Mutex<Vec<usize>>,
        htod_copies: AtomicUsize,
        htod_hook: Mutex<Option<Box<dyn Fn() + Send + Sync>>>,
    }

    struct MockRegion {
        rank: usize,
        ctx: u64,
        base_va: u64,
        data: Vec<u8>,
    }

    impl MockVramPeerBackend {
        pub(crate) fn from_memory(memory: &PeerMemoryTable) -> Self {
            let mut regions = Vec::new();
            for rank in 0..memory.world_size() {
                let mem = memory.rank_memory(rank).unwrap();
                for plane in &mem.kv_planes {
                    let len = (plane.pages * plane.page_bytes) as usize;
                    regions.push(MockRegion {
                        rank,
                        ctx: mem.context,
                        base_va: plane.va,
                        data: vec![0u8; len],
                    });
                }
                let state_len = mem.state_pool.rows * (mem.state_pool.row_stride as usize);
                regions.push(MockRegion {
                    rank,
                    ctx: mem.context,
                    base_va: mem.state_pool.base_va,
                    data: vec![0u8; state_len],
                });
                if let Some(hist) = mem.histogram_pool {
                    let hist_len = hist.rows * (hist.row_stride as usize);
                    regions.push(MockRegion {
                        rank,
                        ctx: mem.context,
                        base_va: hist.base_va,
                        data: vec![0u8; hist_len],
                    });
                }
            }
            Self {
                regions: Mutex::new(regions),
                peer_copies: AtomicUsize::new(0),
                peer_copy_attempts: Mutex::new(HashMap::new()),
                peer_copy_fail_after: Mutex::new(HashMap::new()),
                stream_sync_ranks: Mutex::new(Vec::new()),
                htod_copies: AtomicUsize::new(0),
                htod_hook: Mutex::new(None),
            }
        }

        pub(crate) fn peer_copy_count(&self) -> usize {
            self.peer_copies.load(Ordering::Relaxed)
        }

        pub(crate) fn fail_peer_copies_after(&self, rank: usize, copies: usize) {
            self.peer_copy_fail_after
                .lock()
                .unwrap()
                .insert(rank, copies);
        }

        pub(crate) fn stream_sync_count_for_rank(&self, rank: usize) -> usize {
            self.stream_sync_ranks
                .lock()
                .unwrap()
                .iter()
                .filter(|&&synced_rank| synced_rank == rank)
                .count()
        }

        pub(crate) fn htod_copy_count(&self) -> usize {
            self.htod_copies.load(Ordering::Relaxed)
        }

        pub(crate) fn set_htod_hook(&self, hook: Option<Box<dyn Fn() + Send + Sync>>) {
            *self.htod_hook.lock().unwrap() = hook;
        }

        pub(crate) fn register_device_region(
            &self,
            rank: usize,
            ctx: u64,
            base_va: u64,
            len: usize,
        ) {
            self.regions.lock().unwrap().push(MockRegion {
                rank,
                ctx,
                base_va,
                data: vec![0u8; len],
            });
        }

        pub(crate) fn register_host_region(&self, base_va: u64, len: usize) {
            self.regions.lock().unwrap().push(MockRegion {
                rank: usize::MAX,
                ctx: 0,
                base_va,
                data: vec![0u8; len],
            });
        }

        pub(crate) fn write_bytes(&self, ctx: u64, va: u64, src: &[u8]) {
            let mut regions = self.regions.lock().unwrap();
            let reg = regions
                .iter_mut()
                .find(|r| {
                    r.ctx == ctx
                        && va >= r.base_va
                        && (va - r.base_va) as usize + src.len() <= r.data.len()
                })
                .expect("write_bytes target VA must fall in mapped mock VRAM");
            let off = (va - reg.base_va) as usize;
            reg.data[off..off + src.len()].copy_from_slice(src);
        }

        pub(crate) fn read_bytes(&self, ctx: u64, va: u64, len: usize) -> Vec<u8> {
            let regions = self.regions.lock().unwrap();
            let reg = regions
                .iter()
                .find(|r| {
                    r.ctx == ctx
                        && va >= r.base_va
                        && (va - r.base_va) as usize + len <= r.data.len()
                })
                .expect("read_bytes source VA must fall in mapped mock VRAM");
            let off = (va - reg.base_va) as usize;
            reg.data[off..off + len].to_vec()
        }
    }

    impl PeerCopyBackend for MockVramPeerBackend {
        fn copy_peer_async(
            &self,
            dst_rank: usize,
            _stream: u64,
            dst_va: u64,
            dst_ctx: u64,
            src_va: u64,
            src_ctx: u64,
            bytes: usize,
        ) -> Result<()> {
            ensure!(dst_va != 0 && src_va != 0 && dst_ctx != 0 && src_ctx != 0);
            if bytes == 0 {
                return Ok(());
            }
            let attempt = {
                let mut attempts = self.peer_copy_attempts.lock().unwrap();
                let entry = attempts.entry(dst_rank).or_insert(0);
                let attempt = *entry;
                *entry += 1;
                attempt
            };
            if self
                .peer_copy_fail_after
                .lock()
                .unwrap()
                .get(&dst_rank)
                .is_some_and(|&copies| attempt >= copies)
            {
                anyhow::bail!("injected peer copy failure on rank {dst_rank} at attempt {attempt}");
            }
            self.peer_copies.fetch_add(1, Ordering::Relaxed);
            let payload = self.read_bytes(src_ctx, src_va, bytes);
            let mut regions = self.regions.lock().unwrap();
            let reg = regions
                .iter_mut()
                .find(|r| {
                    r.rank == dst_rank
                        && r.ctx == dst_ctx
                        && dst_va >= r.base_va
                        && (dst_va - r.base_va) as usize + bytes <= r.data.len()
                })
                .with_context(|| {
                    format!("mock copy_peer_async dst_va {dst_va:#x} unmapped on rank {dst_rank}")
                })?;
            let off = (dst_va - reg.base_va) as usize;
            reg.data[off..off + bytes].copy_from_slice(&payload);
            Ok(())
        }

        fn copy_dtod_async(
            &self,
            rank: usize,
            _stream: u64,
            dst_va: u64,
            src_va: u64,
            bytes: usize,
        ) -> Result<()> {
            let mut regions = self.regions.lock().unwrap();
            let payload = {
                let src = regions
                    .iter()
                    .find(|r| {
                        r.rank == rank
                            && src_va >= r.base_va
                            && (src_va - r.base_va) as usize + bytes <= r.data.len()
                    })
                    .with_context(|| format!("mock D2D src {src_va:#x} unmapped on rank {rank}"))?;
                let off = (src_va - src.base_va) as usize;
                src.data[off..off + bytes].to_vec()
            };
            let dst = regions
                .iter_mut()
                .find(|r| {
                    r.rank == rank
                        && dst_va >= r.base_va
                        && (dst_va - r.base_va) as usize + bytes <= r.data.len()
                })
                .with_context(|| format!("mock D2D dst {dst_va:#x} unmapped on rank {rank}"))?;
            let off = (dst_va - dst.base_va) as usize;
            dst.data[off..off + bytes].copy_from_slice(&payload);
            Ok(())
        }

        fn copy_htod_async(
            &self,
            dst_rank: usize,
            _stream: u64,
            dst_va: u64,
            dst_ctx: u64,
            src_host_va: u64,
            bytes: usize,
        ) -> Result<()> {
            ensure!(dst_va != 0 && src_host_va != 0 && dst_ctx != 0);
            if bytes == 0 {
                return Ok(());
            }
            self.htod_copies.fetch_add(1, Ordering::Relaxed);
            let hook = self.htod_hook.lock().unwrap().take();
            if let Some(f) = hook {
                f();
            }
            let payload = {
                let regions = self.regions.lock().unwrap();
                let src = regions
                    .iter()
                    .find(|r| {
                        r.ctx == 0
                            && src_host_va >= r.base_va
                            && (src_host_va - r.base_va) as usize + bytes <= r.data.len()
                    })
                    .with_context(|| {
                        format!("mock copy_htod_async src_host_va {src_host_va:#x} unmapped")
                    })?;
                let off = (src_host_va - src.base_va) as usize;
                src.data[off..off + bytes].to_vec()
            };
            let mut regions = self.regions.lock().unwrap();
            let reg = regions
                .iter_mut()
                .find(|r| {
                    r.rank == dst_rank
                        && r.ctx == dst_ctx
                        && dst_va >= r.base_va
                        && (dst_va - r.base_va) as usize + bytes <= r.data.len()
                })
                .with_context(|| {
                    format!("mock copy_htod_async dst_va {dst_va:#x} unmapped on rank {dst_rank}")
                })?;
            let off = (dst_va - reg.base_va) as usize;
            reg.data[off..off + bytes].copy_from_slice(&payload);
            Ok(())
        }

        fn stream_sync(&self, rank: usize, _stream: u64) -> Result<()> {
            self.stream_sync_ranks.lock().unwrap().push(rank);
            Ok(())
        }

        fn event_record(&self, _rank: usize, _event: u64, _stream: u64) -> Result<()> {
            Ok(())
        }

        fn stream_wait_event(&self, _rank: usize, _stream: u64, _event: u64) -> Result<()> {
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests;
