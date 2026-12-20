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
mod tests {
    use std::collections::BTreeSet;

    use super::test_vram::MockVramPeerBackend;
    use super::*;
    use crate::dual_mode::{
        plan_checkpoint_hydration, plan_wide_to_narrow, ParkedCheckpoint, WideLaneSnapshot,
    };

    fn synthetic_memory(world: usize, pages: u64, slots: usize) -> PeerMemoryTable {
        // 8 MLA planes (4 latent + 4 index), scaled down 16x for fast CPU VRAM simulation
        // while keeping exact 8-plane heterogeneity (latent != index widths).
        let plane_widths = [1024u64, 256, 1024, 256, 1024, 256, 1024, 256];
        let mut ranks = Vec::with_capacity(world);
        for r in 0..world {
            let rank_base = ((r as u64) + 1) << 36;
            let mut kv_planes = Vec::with_capacity(plane_widths.len());
            for (p_idx, &w) in plane_widths.iter().enumerate() {
                kv_planes.push(KvPlane {
                    va: rank_base + ((p_idx as u64) + 1) * 0x0100_0000,
                    page_bytes: w,
                    pages,
                    ..Default::default()
                });
            }
            ranks.push(PeerRankMemory {
                rank: r,
                context: 0xC000 + r as u64,
                kv_planes,
                state_pool: PeerRowPool {
                    base_va: rank_base + 0x2000_0000,
                    row_stride: 4096,
                    rows: slots + 1,
                },
                state_block_rows: 1,
                histogram_pool: Some(PeerRowPool {
                    base_va: rank_base + 0x3000_0000,
                    row_stride: 1024,
                    rows: slots,
                }),
            });
        }
        PeerMemoryTable::new(ranks).unwrap()
    }

    fn digest(seed: u8) -> BlockDigest {
        let mut out = [0u8; 16];
        out[0] = seed;
        out[15] = seed.wrapping_mul(17).wrapping_add(3);
        out
    }

    fn pattern(tag: u8, len: usize) -> Vec<u8> {
        (0..len)
            .map(|i| tag.wrapping_mul(31).wrapping_add((i & 0xff) as u8))
            .collect()
    }

    #[test]
    fn contiguous_page_runs_coalesce_to_one_dma_op_per_plane() {
        let memory = synthetic_memory(4, 256, 16);
        // 64 contiguous pages on rank 0 -> rank 1 should coalesce into 8 ops (1 per MLA plane),
        // NOT 64 * 8 = 512 ops!
        let copies: Vec<ResolvedPageCopy> = (0..64u32)
            .map(|i| ResolvedPageCopy {
                lane_id: 1,
                src_rank: 0,
                dst_rank: 1,
                block_index: i as usize,
                src_page_id: 10 + i,
                dst_page_id: 40 + i,
            })
            .collect();
        let ops = coalesce_peer_page_copies(&copies, &memory).unwrap();
        assert_eq!(ops.len(), 8, "64 contiguous pages across 8 planes -> 8 ops");
        let total_bytes: usize = ops.iter().map(|o| o.bytes).sum();
        assert_eq!(total_bytes, 64 * memory.total_page_bytes());
    }

    #[test]
    fn peer_memory_table_rejects_mismatched_plane_or_state_geometry() {
        let mut ranks: Vec<PeerRankMemory> = (0..2)
            .map(|r| PeerRankMemory {
                rank: r,
                context: 0x100 + r as u64,
                kv_planes: vec![KvPlane {
                    va: 0x1000_0000 * (r as u64 + 1),
                    page_bytes: 1024,
                    pages: 64,
                    ..Default::default()
                }],
                state_pool: PeerRowPool {
                    base_va: 0x2000_0000 * (r as u64 + 1),
                    row_stride: 4096,
                    rows: 16,
                },
                state_block_rows: 1,
                histogram_pool: None,
            })
            .collect();
        ranks[1].kv_planes[0].page_bytes = 2048;
        assert!(PeerMemoryTable::new(ranks).is_err());
    }

    #[test]
    fn wide_to_narrow_transfer_is_bit_exact_across_4_gpus_and_abort_leaks_zero_pages() {
        let memory = synthetic_memory(4, 256, 16);
        let backend = MockVramPeerBackend::from_memory(&memory);
        let geom = memory.transfer_geometry(128);

        // Shared 2-block prefix resident in SessionCache on all 4 ranks at different physical page IDs.
        let shared = [digest(1), digest(2)];
        let mut peer_cached_pages: Vec<BTreeMap<BlockDigest, u32>> = vec![BTreeMap::new(); 4];
        let mut peer_cached_sets: Vec<BTreeSet<BlockDigest>> = vec![BTreeSet::new(); 4];
        for r in 0..4usize {
            for (b_idx, &blk) in shared.iter().enumerate() {
                let phys = 200 + (r as u32) * 10 + b_idx as u32;
                peer_cached_pages[r].insert(blk, phys);
                peer_cached_sets[r].insert(blk);
                for plane in 0..memory.plane_count() {
                    let (va, ctx, len) = memory.kv_run_va(r, plane, phys, 1).unwrap();
                    backend.write_bytes(ctx, va, &pattern(10 + b_idx as u8 + plane as u8, len));
                }
            }
        }

        // 4 live lanes across 4 DP ranks — ALL colliding on owner_slot == 0!
        // Lane 1 has penalties active; Lane 2 is exact page multiple (no tail page).
        let mut lanes = Vec::new();
        for (r, cached_r) in peer_cached_pages.iter().enumerate() {
            let mut digests = shared.to_vec();
            digests.push(digest(40 + r as u8));
            digests.push(digest(50 + r as u8));
            let consumed: usize = 4 * 128 + if r == 2 { 0 } else { 31 };
            let total_pages = consumed.div_ceil(128);
            let page_ids: Vec<u32> = (0..total_pages)
                .map(|b| {
                    if b < 2 {
                        cached_r[&shared[b]]
                    } else {
                        10 + (r as u32) * 20 + (b as u32)
                    }
                })
                .collect();
            // Populate unique suffix pages + tail page + continuation row + histogram on owner rank.
            for (b, &pid) in page_ids.iter().enumerate().skip(2) {
                for plane in 0..memory.plane_count() {
                    let (va, ctx, len) = memory.kv_run_va(r, plane, pid, 1).unwrap();
                    backend.write_bytes(
                        ctx,
                        va,
                        &pattern(100 + (r as u8) * 13 + (b as u8) + (plane as u8), len),
                    );
                }
            }
            // Populate sentinel row 0 with a guard byte and live state_pool[1 + slot] with lane bytes.
            let (z_va, z_ctx, z_len) = memory.state_row_va(r, 0).unwrap();
            backend.write_bytes(z_ctx, z_va, &vec![0x55u8; z_len]);
            let (s_va, s_ctx, s_len) = memory.live_state_row_va(r, 0).unwrap();
            backend.write_bytes(s_ctx, s_va, &pattern(200 + r as u8, s_len));
            if r == 1 {
                let (h_va, h_ctx, h_len) = memory.histogram_row_va(r, 0).unwrap().unwrap();
                backend.write_bytes(h_ctx, h_va, &pattern(230 + r as u8, h_len));
            }
            lanes.push(WideLaneSnapshot {
                lane_id: 500 + r as u64,
                owner_rank: r,
                owner_slot: 0,
                consumed_tokens: consumed,
                pending_token: Some(7_000 + r as u32),
                penalties_active: r == 1,
                block_digests: digests,
                page_ids,
            });
        }

        let plan = plan_wide_to_narrow(&lanes, 4, &peer_cached_sets, &[100; 4], 16, geom).unwrap();

        struct CountingResources<'a> {
            cached: &'a [BTreeMap<BlockDigest, u32>],
            next_page: [u32; 4],
            active_pins: usize,
            allocated_count: usize,
        }
        impl PeerMirrorResources for CountingResources<'_> {
            fn pin_cached_block(&mut self, rank: usize, digest: BlockDigest) -> Result<u32> {
                self.active_pins += 1;
                Ok(self.cached[rank][&digest])
            }
            fn unpin_cached_block(&mut self, _rank: usize, _digest: BlockDigest, _phys: u32) {
                self.active_pins -= 1;
            }
            fn alloc_page(&mut self, rank: usize) -> Result<u32> {
                let p = self.next_page[rank];
                self.next_page[rank] += 1;
                self.allocated_count += 1;
                Ok(p)
            }
            fn free_page(&mut self, _rank: usize, _phys: u32) {
                self.allocated_count -= 1;
            }
        }

        // First test clean Phase-1 abort: zero leaked pages, all pins released!
        let mut res = CountingResources {
            cached: &peer_cached_pages,
            next_page: [100; 4],
            active_pins: 0,
            allocated_count: 0,
        };
        let handle = begin_phase1_mirror(
            &plan,
            &memory,
            &[1, 2, 3, 4],
            &[11, 12, 13, 14],
            &backend,
            &mut res,
        )
        .unwrap();
        assert_eq!(res.active_pins, plan.phase1_cached_page_binds.len());
        assert_eq!(res.allocated_count, plan.phase1_page_copies.len());
        let abort = abort_phase1_mirror(handle, &[1, 2, 3, 4], &backend, &mut res).unwrap();
        assert_eq!(abort.unpinned_blocks, plan.phase1_cached_page_binds.len());
        assert_eq!(abort.freed_pages, plan.phase1_page_copies.len());
        assert_eq!(res.active_pins, 0, "abort must release every pinned block");
        assert_eq!(
            res.allocated_count, 0,
            "abort must free every allocated page"
        );

        // Now execute full Phase 1 -> Phase 2a -> barrier -> Phase 2b commit!
        let mut commit_res = CountingResources {
            cached: &peer_cached_pages,
            next_page: [100; 4],
            active_pins: 0,
            allocated_count: 0,
        };
        let handle = begin_phase1_mirror(
            &plan,
            &memory,
            &[1, 2, 3, 4],
            &[11, 12, 13, 14],
            &backend,
            &mut commit_res,
        )
        .unwrap();
        let mut barrier_hit = false;
        let committed = commit_phase2_mirror(
            handle,
            &plan,
            &memory,
            128,
            &[21, 22, 23, 24],
            &[11, 12, 13, 14],
            &backend,
            &mut commit_res,
            || {
                barrier_hit = true;
                Ok(())
            },
        )
        .unwrap();
        assert!(barrier_hit);
        assert_eq!(committed.sampler_restores.len(), 16);

        // Verify BIT-FOR-BIT VRAM equality across all 4 GPUs: every KV plane of every logical
        // block, every live continuation state row (state_pool[1 + slot]), and lane 1's penalty
        // histogram match the owner, while sentinel row state_pool[0] remains untouched!
        for r in 0..4usize {
            let (z_va, z_ctx, z_len) = memory.state_row_va(r, 0).unwrap();
            assert_eq!(
                backend.read_bytes(z_ctx, z_va, z_len),
                vec![0x55u8; z_len],
                "state_pool[0] sentinel row on rank {r} must never be overwritten"
            );
        }
        for cursor in &committed.cursors {
            let lane = lanes.iter().find(|l| l.lane_id == cursor.lane_id).unwrap();
            let (owner_s_va, owner_s_ctx, s_len) = memory
                .live_state_row_va(lane.owner_rank, cursor.narrow_slot)
                .unwrap();
            let owner_state = backend.read_bytes(owner_s_ctx, owner_s_va, s_len);
            assert_eq!(owner_state, pattern(200 + lane.owner_rank as u8, s_len));

            for rank in 0..4usize {
                if rank == lane.owner_rank {
                    continue;
                }
                let peer_pages = &committed.peer_page_tables[&(rank, cursor.narrow_slot)];
                assert_eq!(peer_pages.len(), lane.page_ids.len());
                for (blk, (&owner_pid, &peer_pid)) in
                    lane.page_ids.iter().zip(peer_pages.iter()).enumerate()
                {
                    for plane in 0..memory.plane_count() {
                        let (o_va, o_ctx, len) = memory
                            .kv_run_va(lane.owner_rank, plane, owner_pid, 1)
                            .unwrap();
                        let (p_va, p_ctx, _) = memory.kv_run_va(rank, plane, peer_pid, 1).unwrap();
                        assert_eq!(
                            backend.read_bytes(p_ctx, p_va, len),
                            backend.read_bytes(o_ctx, o_va, len),
                            "KV byte mismatch lane={} rank={rank} blk={blk} plane={plane}",
                            lane.lane_id
                        );
                    }
                }
                let (p_s_va, p_s_ctx, _) =
                    memory.live_state_row_va(rank, cursor.narrow_slot).unwrap();
                assert_eq!(
                    backend.read_bytes(p_s_ctx, p_s_va, s_len),
                    owner_state,
                    "state row mismatch lane={} rank={rank}",
                    lane.lane_id
                );
                if lane.penalties_active {
                    let (o_h_va, o_h_ctx, h_len) = memory
                        .histogram_row_va(lane.owner_rank, cursor.narrow_slot)
                        .unwrap()
                        .unwrap();
                    let (p_h_va, p_h_ctx, _) = memory
                        .histogram_row_va(rank, cursor.narrow_slot)
                        .unwrap()
                        .unwrap();
                    assert_eq!(
                        backend.read_bytes(p_h_ctx, p_h_va, h_len),
                        backend.read_bytes(o_h_ctx, o_h_va, h_len),
                        "histogram mismatch lane={} rank={rank}",
                        lane.lane_id
                    );
                }
            }
        }
    }

    #[test]
    fn checkpoint_hydration_copies_only_missing_pages_and_snapshot_row_bit_exact() {
        let memory = synthetic_memory(4, 256, 16);
        let backend = MockVramPeerBackend::from_memory(&memory);
        let geom = memory.transfer_geometry(128);

        let blocks: Vec<BlockDigest> = (1u8..=8).map(digest).collect();
        let mut peer_cached_pages: Vec<BTreeMap<BlockDigest, u32>> = vec![BTreeMap::new(); 4];
        let mut peer_cached_sets: Vec<BTreeSet<BlockDigest>> = vec![BTreeSet::new(); 4];
        // First 3 blocks already resident on all 4 ranks.
        for r in 0..4usize {
            for (i, &blk) in blocks[..3].iter().enumerate() {
                let pid = 20 + i as u32;
                peer_cached_pages[r].insert(blk, pid);
                peer_cached_sets[r].insert(blk);
                for plane in 0..memory.plane_count() {
                    let (va, ctx, len) = memory.kv_run_va(r, plane, pid, 1).unwrap();
                    backend.write_bytes(ctx, va, &pattern(30 + i as u8 + plane as u8, len));
                }
            }
        }
        // Rank 3 owns parked checkpoint with all 8 blocks + snapshot row 11.
        let owner_pages: Vec<u32> = (0..8).map(|i| 20 + i as u32).collect();
        for (i, &pid) in owner_pages.iter().enumerate().skip(3) {
            for plane in 0..memory.plane_count() {
                let (va, ctx, len) = memory.kv_run_va(3, plane, pid, 1).unwrap();
                backend.write_bytes(ctx, va, &pattern(80 + i as u8 + plane as u8, len));
            }
        }
        let (snap_va, snap_ctx, snap_len) = memory.state_row_va(3, 11).unwrap();
        let expected_snap = pattern(0xAB, snap_len);
        backend.write_bytes(snap_ctx, snap_va, &expected_snap);

        let cp = ParkedCheckpoint {
            checkpoint_id: 77,
            owner_rank: 3,
            parked_tokens: 8 * 128,
            block_digests: blocks.clone(),
            tail_tokens: Vec::new(),
            page_ids: owner_pages.clone(),
            has_snapshot_row: true,
        };
        let mut prompt = blocks.clone();
        prompt.push(digest(99));
        let plan = plan_checkpoint_hydration(
            &prompt,
            8 * 128 + 40,
            &[cp],
            4,
            &peer_cached_sets,
            &[200; 4],
            geom,
        )
        .unwrap()
        .unwrap();

        let mut next_page = [100u32; 4];
        let dst_snaps = BTreeMap::from([(0usize, 12usize), (1, 13), (2, 14)]);
        let hydrated = execute_checkpoint_hydration(
            &plan,
            Some(11),
            &dst_snaps,
            &memory,
            &[1, 2, 3, 4],
            &backend,
            |r, d| Ok(peer_cached_pages[r][&d]),
            |r| {
                let p = next_page[r];
                next_page[r] += 1;
                Ok(p)
            },
            |_rank, _digest, _phys_page_id| {},
            |_rank, _page_id| {},
        )
        .unwrap();

        // 5 missing contiguous blocks on 3 peers -> 3 * 8 = 24 coalesced KV ops + 3 snapshot ops = 27 ops!
        assert_eq!(hydrated.dma_ops, 27);
        for peer in 0..3usize {
            let pages = &hydrated.peer_page_tables[&peer];
            assert_eq!(pages.len(), 8);
            for (b, (&o_pid, &p_pid)) in owner_pages.iter().zip(pages.iter()).enumerate() {
                for plane in 0..memory.plane_count() {
                    let (o_va, o_ctx, len) = memory.kv_run_va(3, plane, o_pid, 1).unwrap();
                    let (p_va, p_ctx, _) = memory.kv_run_va(peer, plane, p_pid, 1).unwrap();
                    assert_eq!(
                        backend.read_bytes(p_ctx, p_va, len),
                        backend.read_bytes(o_ctx, o_va, len),
                        "hydrated KV mismatch peer={peer} block={b} plane={plane}"
                    );
                }
            }
            let dst_slot = hydrated.peer_snapshot_slots[&peer];
            let (p_s_va, p_s_ctx, _) = memory.state_row_va(peer, dst_slot).unwrap();
            assert_eq!(backend.read_bytes(p_s_ctx, p_s_va, snap_len), expected_snap);
        }
    }

    #[test]
    fn commit_phase2_mirror_live_reconciles_finished_and_page_crossing_lanes_leak_free() {
        let memory = synthetic_memory(4, 256, 16);
        let backend = MockVramPeerBackend::from_memory(&memory);
        let geom = memory.transfer_geometry(128);
        let shared = digest(1);
        let mut peer_cached_pages: Vec<BTreeMap<BlockDigest, u32>> = vec![BTreeMap::new(); 4];
        let mut peer_cached_sets: Vec<BTreeSet<BlockDigest>> = vec![BTreeSet::new(); 4];
        for r in 0..4usize {
            let pid = 200 + r as u32;
            peer_cached_pages[r].insert(shared, pid);
            peer_cached_sets[r].insert(shared);
            for plane in 0..memory.plane_count() {
                let (va, ctx, len) = memory.kv_run_va(r, plane, pid, 1).unwrap();
                backend.write_bytes(ctx, va, &pattern(11 + plane as u8, len));
            }
        }

        // Two wide lanes at Phase-1 start:
        // - lane 10 on rank 0 (2 whole blocks + 120 tail tokens -> 3 pages)
        // - lane 20 on rank 1 (2 whole blocks + 10 tail tokens -> 3 pages; finishes during Phase 1!)
        let lane0_pages = vec![peer_cached_pages[0][&shared], 10, 11];
        let lane1_pages = vec![peer_cached_pages[1][&shared], 20, 21];
        for &(r, pid, tag) in &[(0usize, 10u32, 41u8), (0, 11, 42), (1, 20, 51), (1, 21, 52)] {
            for plane in 0..memory.plane_count() {
                let (va, ctx, len) = memory.kv_run_va(r, plane, pid, 1).unwrap();
                backend.write_bytes(ctx, va, &pattern(tag + plane as u8, len));
            }
        }
        let lanes = vec![
            WideLaneSnapshot {
                lane_id: 10,
                owner_rank: 0,
                owner_slot: 0,
                consumed_tokens: 2 * 128 + 120,
                pending_token: Some(900),
                penalties_active: false,
                block_digests: vec![shared, digest(10)],
                page_ids: lane0_pages.clone(),
            },
            WideLaneSnapshot {
                lane_id: 20,
                owner_rank: 1,
                owner_slot: 0,
                consumed_tokens: 2 * 128 + 10,
                pending_token: Some(901),
                penalties_active: false,
                block_digests: vec![shared, digest(20)],
                page_ids: lane1_pages,
            },
        ];
        let plan = plan_wide_to_narrow(&lanes, 4, &peer_cached_sets, &[100; 4], 16, geom).unwrap();

        struct TrackedRes<'a> {
            cached: &'a [BTreeMap<BlockDigest, u32>],
            next_page: [u32; 4],
            pins: usize,
            allocs: usize,
        }
        impl PeerMirrorResources for TrackedRes<'_> {
            fn pin_cached_block(&mut self, rank: usize, digest: BlockDigest) -> Result<u32> {
                self.pins += 1;
                Ok(self.cached[rank][&digest])
            }
            fn unpin_cached_block(&mut self, _rank: usize, _digest: BlockDigest, _phys: u32) {
                self.pins -= 1;
            }
            fn alloc_page(&mut self, rank: usize) -> Result<u32> {
                let p = self.next_page[rank];
                self.next_page[rank] += 1;
                self.allocs += 1;
                Ok(p)
            }
            fn free_page(&mut self, _rank: usize, _phys: u32) {
                self.allocs -= 1;
            }
        }

        let mut res = TrackedRes {
            cached: &peer_cached_pages,
            next_page: [100; 4],
            pins: 0,
            allocs: 0,
        };
        let handle = begin_phase1_mirror(
            &plan,
            &memory,
            &[1, 2, 3, 4],
            &[11, 12, 13, 14],
            &backend,
            &mut res,
        )
        .unwrap();
        // Both lanes pinned 1 cached block * 3 peers = 6 pins, and copied 1 unique whole block * 3 peers = 6 allocs.
        assert_eq!(res.pins, 6);
        assert_eq!(res.allocs, 6);

        // During overlapped Phase 1:
        // - lane 20 finished and left!
        // - lane 10 generated 20 more tokens -> crossed into block 3 (consumed = 2*128 + 140 = 396 -> 4 pages)!
        let mut live_lane0_pages = lane0_pages;
        live_lane0_pages.push(12); // newly allocated block 3 on rank 0
        for plane in 0..memory.plane_count() {
            let (va, ctx, len) = memory.kv_run_va(0, plane, 12, 1).unwrap();
            backend.write_bytes(ctx, va, &pattern(77 + plane as u8, len));
        }
        let (s_va, s_ctx, s_len) = memory.live_state_row_va(0, 0).unwrap();
        let fresh_state = pattern(0xE1, s_len);
        backend.write_bytes(s_ctx, s_va, &fresh_state);

        let live_at_commit = vec![LiveCommitLane {
            lane_id: 10,
            owner_rank: 0,
            owner_slot: 0,
            consumed_tokens: 396,
            pending_token: Some(999),
            penalties_active: false,
            block_digests: std::sync::Arc::from([]),
            page_ids: live_lane0_pages.clone(),
        }];

        let committed = commit_phase2_mirror_live(
            handle,
            &plan,
            &live_at_commit,
            &memory,
            128,
            &[21, 22, 23, 24],
            &[11, 12, 13, 14],
            &backend,
            &mut res,
            || Ok(()),
        )
        .unwrap();

        // Finished lane 20 released its 3 pins and 3 Phase-1 pages; surviving lane 10 holds:
        // 3 pins (block 0) + 3 Phase-1 allocs (block 1) + 6 Phase-2b delta/tail allocs (blocks 2 & 3) = 9 allocs!
        assert_eq!(res.pins, 3);
        assert_eq!(res.allocs, 9);
        assert_eq!(committed.cursors.len(), 1);
        assert_eq!(committed.cursors[0].consumed_tokens, 396);
        assert_eq!(committed.cursors[0].pending_token, Some(999));
        for peer in 1..4usize {
            let pages = &committed.peer_page_tables[&(peer, committed.cursors[0].narrow_slot)];
            assert_eq!(pages.len(), 4);
            for (blk, (&o_pid, &p_pid)) in live_lane0_pages.iter().zip(pages.iter()).enumerate() {
                for plane in 0..memory.plane_count() {
                    let (o_va, o_ctx, len) = memory.kv_run_va(0, plane, o_pid, 1).unwrap();
                    let (p_va, p_ctx, _) = memory.kv_run_va(peer, plane, p_pid, 1).unwrap();
                    assert_eq!(
                        backend.read_bytes(p_ctx, p_va, len),
                        backend.read_bytes(o_ctx, o_va, len),
                        "reconciled KV mismatch peer={peer} blk={blk} plane={plane}"
                    );
                }
            }
            let (p_s_va, p_s_ctx, _) = memory
                .live_state_row_va(peer, committed.cursors[0].narrow_slot)
                .unwrap();
            assert_eq!(backend.read_bytes(p_s_ctx, p_s_va, s_len), fresh_state);
        }
    }

    #[test]
    fn coalesce_local_page_copies_merges_contiguous_runs_and_skips_self_copies() {
        let memory = synthetic_memory(4, 256, 32);
        // Simulate `shared_head` (139 contiguous whole blocks) with a 1-block gap
        // and self-copies mixed in.
        let mut pairs: Vec<(u32, u32)> = (0..139u32).map(|i| (10 + i, 50 + i)).collect();
        pairs.push((7, 7)); // self-copy must be elided
        pairs.push((200, 220));
        pairs.push((201, 221));

        let ops = coalesce_local_page_copies(&pairs, 1, &memory).expect("coalesce local copies");
        let planes = memory.plane_count();
        // 2 contiguous runs (`139` blocks + `2` blocks) * 8 planes = 16 ops (vs 1,128 uncoalesced).
        assert_eq!(ops.len(), 2 * planes);
        let run0_bytes: usize = ops[..planes].iter().map(|o| o.bytes).sum();
        let run1_bytes: usize = ops[planes..].iter().map(|o| o.bytes).sum();
        assert_eq!(run0_bytes, 139 * memory.total_page_bytes());
        assert_eq!(run1_bytes, 2 * memory.total_page_bytes());
        // Verify exact VA endpoints for plane 0 of run 0.
        let (exp_src_va, _, exp_len) = memory.kv_run_va(1, 0, 10, 139).unwrap();
        let (exp_dst_va, _, _) = memory.kv_run_va(1, 0, 50, 139).unwrap();
        assert_eq!(ops[0].src_va, exp_src_va);
        assert_eq!(ops[0].dst_va, exp_dst_va);
        assert_eq!(ops[0].bytes, exp_len);

        // Pure self-copies produce zero ops.
        assert!(coalesce_local_page_copies(&[(4, 4), (9, 9)], 0, &memory)
            .unwrap()
            .is_empty());
    }

    /// Verbatim pre-optimization reference oracle for `coalesce_peer_page_copies`.
    fn legacy_coalesce_peer_page_copies(
        copies: &[ResolvedPageCopy],
        memory: &PeerMemoryTable,
    ) -> Result<Vec<PeerCopyOp>> {
        if copies.is_empty() {
            return Ok(Vec::new());
        }
        let mut sorted = copies.to_vec();
        sorted.sort_by_key(|c| (c.src_rank, c.dst_rank, c.src_page_id, c.dst_page_id));
        let mut runs: Vec<(usize, usize, u32, u32, usize)> = Vec::new();
        for item in sorted {
            ensure!(
                item.src_rank != item.dst_rank,
                "peer page copy must span distinct ranks (got rank {})",
                item.src_rank
            );
            match runs.last_mut() {
                Some(last)
                    if last.0 == item.src_rank
                        && last.1 == item.dst_rank
                        && u32::try_from(last.4)
                            .ok()
                            .and_then(|n| last.2.checked_add(n))
                            == Some(item.src_page_id)
                        && u32::try_from(last.4)
                            .ok()
                            .and_then(|n| last.3.checked_add(n))
                            == Some(item.dst_page_id) =>
                {
                    last.4 += 1;
                }
                _ => runs.push((
                    item.src_rank,
                    item.dst_rank,
                    item.src_page_id,
                    item.dst_page_id,
                    1,
                )),
            }
        }
        let planes = memory.plane_count();
        let mut ops = Vec::with_capacity(runs.len().saturating_mul(planes));
        for (src_rank, dst_rank, src_first, dst_first, run_pages) in runs {
            for plane_idx in 0..planes {
                let (src_va, src_ctx, src_bytes) =
                    memory.kv_run_va(src_rank, plane_idx, src_first, run_pages)?;
                let (dst_va, dst_ctx, dst_bytes) =
                    memory.kv_run_va(dst_rank, plane_idx, dst_first, run_pages)?;
                ops.push(PeerCopyOp {
                    src_rank,
                    dst_rank,
                    dst_va,
                    dst_ctx,
                    src_va,
                    src_ctx,
                    bytes: dst_bytes,
                });
                debug_assert_eq!(src_bytes, dst_bytes);
            }
        }
        Ok(ops)
    }

    /// Verbatim pre-optimization reference oracle for `coalesce_local_page_copies`.
    fn legacy_coalesce_local_page_copies(
        pairs: &[(u32, u32)],
        rank: usize,
        memory: &PeerMemoryTable,
    ) -> Result<Vec<LocalCopyOp>> {
        let mut sorted: Vec<(u32, u32)> = pairs
            .iter()
            .copied()
            .filter(|&(src, dst)| src != dst)
            .collect();
        if sorted.is_empty() {
            return Ok(Vec::new());
        }
        sorted.sort_unstable();
        let mut runs: Vec<(u32, u32, usize)> = Vec::new();
        for (src, dst) in sorted {
            match runs.last_mut() {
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
                _ => runs.push((src, dst, 1)),
            }
        }
        let planes = memory.plane_count();
        let mut ops = Vec::with_capacity(runs.len().saturating_mul(planes));
        for (src_first, dst_first, run_pages) in runs {
            for plane_idx in 0..planes {
                let (src_va, _, src_bytes) =
                    memory.kv_run_va(rank, plane_idx, src_first, run_pages)?;
                let (dst_va, _, dst_bytes) =
                    memory.kv_run_va(rank, plane_idx, dst_first, run_pages)?;
                debug_assert_eq!(src_bytes, dst_bytes);
                ops.push(LocalCopyOp {
                    dst_va,
                    src_va,
                    bytes: dst_bytes,
                });
            }
        }
        Ok(ops)
    }

    /// Verbatim pre-optimization reference oracle for `commit_phase2_mirror_live`
    /// (`BTreeMap`/`BTreeSet`/`Vec<Option<u32>>`).
    #[allow(clippy::too_many_arguments)]
    fn legacy_commit_phase2_mirror_live<B, R, BarrierFn>(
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
        let w = memory.world_size();
        let release_all = |h: Phase1MirrorHandle, res: &mut R| {
            for pinned in h.pinned_blocks {
                res.unpin_cached_block(pinned.dst_rank, pinned.block_digest, pinned.phys_page_id);
            }
            for copied in h.allocated_phase1 {
                res.free_page(copied.dst_rank, copied.dst_page_id);
            }
        };
        if page_tokens == 0 || compute_streams.len() != w || phase1_events.len() != w {
            release_all(handle, resources);
            bail!(
                "invalid Phase-2 live commit geometry (page_tokens={page_tokens}, streams={}, events={}, world={w})",
                compute_streams.len(),
                phase1_events.len()
            );
        }
        for (rank, (&stream, &event)) in
            compute_streams.iter().zip(phase1_events.iter()).enumerate()
        {
            backend.stream_wait_event(rank, stream, event)?;
            backend.stream_sync(rank, stream)?;
        }
        let plan_cursors: BTreeMap<u64, NarrowLaneCursor> = plan
            .cursors
            .iter()
            .copied()
            .map(|c| (c.lane_id, c))
            .collect();
        let mut live_by_id: BTreeMap<u64, &LiveCommitLane> = BTreeMap::new();
        for lane in live_lanes {
            if live_by_id.insert(lane.lane_id, lane).is_some() {
                release_all(handle, resources);
                bail!("duplicate live lane_id {} at Phase-2 commit", lane.lane_id);
            }
            let Some(cursor) = plan_cursors.get(&lane.lane_id) else {
                release_all(handle, resources);
                bail!(
                    "lane {} arrived during Phase-1 mirror; aborting Phase-2 commit cleanly",
                    lane.lane_id
                );
            };
            let needed_pages = lane.consumed_tokens.div_ceil(page_tokens);
            if lane.owner_rank != cursor.owner_rank
                || lane.consumed_tokens < cursor.consumed_tokens
                || lane.page_ids.len() < needed_pages
            {
                release_all(handle, resources);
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
        }
        let mut surviving_pinned = Vec::with_capacity(handle.pinned_blocks.len());
        for pinned in handle.pinned_blocks {
            if live_by_id.contains_key(&pinned.lane_id) {
                surviving_pinned.push(pinned);
            } else {
                resources.unpin_cached_block(
                    pinned.dst_rank,
                    pinned.block_digest,
                    pinned.phys_page_id,
                );
            }
        }
        let mut surviving_phase1 = Vec::with_capacity(handle.allocated_phase1.len());
        for copied in handle.allocated_phase1 {
            if live_by_id.contains_key(&copied.lane_id) {
                surviving_phase1.push(copied);
            } else {
                resources.free_page(copied.dst_rank, copied.dst_page_id);
            }
        }
        let mut phase2a_ops = 0usize;
        for mv in &plan.local_slot_moves {
            let Some(live) = live_by_id.get(&mv.lane_id) else {
                continue;
            };
            let (src_va, _, row_bytes) = memory.live_state_row_va(mv.rank, mv.from_slot)?;
            let (dst_va, _, _) = memory.live_state_row_va(mv.rank, mv.to_slot)?;
            ensure!(
                mv.state_bytes == row_bytes,
                "Phase-2a state move bytes {} disagree with mapped live state_pool block {row_bytes}",
                mv.state_bytes
            );
            backend.copy_dtod_async(
                mv.rank,
                compute_streams[mv.rank],
                dst_va,
                src_va,
                row_bytes,
            )?;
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
        let mut bound_blocks: std::collections::BTreeSet<(usize, u64, usize)> =
            std::collections::BTreeSet::new();
        for p in &surviving_pinned {
            bound_blocks.insert((p.dst_rank, p.lane_id, p.block_index));
        }
        for c in &surviving_phase1 {
            bound_blocks.insert((c.dst_rank, c.lane_id, c.block_index));
        }
        let mut allocated_delta: Vec<ResolvedPageCopy> = Vec::new();
        for (&lane_id, &live) in &live_by_id {
            let total_pages = live.consumed_tokens.div_ceil(page_tokens);
            for dst_rank in 0..w {
                if dst_rank == live.owner_rank {
                    continue;
                }
                for block_index in 0..total_pages {
                    if bound_blocks.contains(&(dst_rank, lane_id, block_index)) {
                        continue;
                    }
                    let dst_page_id = match resources.alloc_page(dst_rank) {
                        Ok(pid) => pid,
                        Err(err) => {
                            for c in allocated_delta {
                                resources.free_page(c.dst_rank, c.dst_page_id);
                            }
                            for p in surviving_pinned {
                                resources.unpin_cached_block(
                                    p.dst_rank,
                                    p.block_digest,
                                    p.phys_page_id,
                                );
                            }
                            for c in surviving_phase1 {
                                resources.free_page(c.dst_rank, c.dst_page_id);
                            }
                            return Err(err).with_context(|| {
                                format!(
                                    "allocating Phase-2b delta/tail page on rank {dst_rank} for lane {lane_id}"
                                )
                            });
                        }
                    };
                    allocated_delta.push(ResolvedPageCopy {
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
        let delta_ops = legacy_coalesce_peer_page_copies(&allocated_delta, memory)?;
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
            let Some(live) = live_by_id.get(&copy.lane_id) else {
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
        let mut updated_cursors: Vec<NarrowLaneCursor> = Vec::with_capacity(live_by_id.len());
        let mut updated_by_lane: BTreeMap<u64, NarrowLaneCursor> = BTreeMap::new();
        let mut staged: BTreeMap<(usize, usize), Vec<Option<u32>>> = BTreeMap::new();
        for cursor in &plan.cursors {
            let Some(live) = live_by_id.get(&cursor.lane_id) else {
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
                staged.insert((dst_rank, cursor.narrow_slot), vec![None; total_pages]);
            }
            updated_by_lane.insert(updated.lane_id, updated);
            updated_cursors.push(updated);
        }
        let mut insert_block =
            |dst_rank: usize, lane_id: u64, block_index: usize, page_id: u32| -> Result<()> {
                let cursor = updated_by_lane
                    .get(&lane_id)
                    .with_context(|| format!("unknown lane_id {lane_id} in live Phase-2 commit"))?;
                let table = staged
                    .get_mut(&(dst_rank, cursor.narrow_slot))
                    .with_context(|| {
                        format!(
                            "unexpected binding for rank {dst_rank} narrow_slot {}",
                            cursor.narrow_slot
                        )
                    })?;
                let table_len = table.len();
                let slot = table.get_mut(block_index).with_context(|| {
                    format!(
                    "block_index {block_index} out of range (len={table_len}) for lane {lane_id}"
                )
                })?;
                ensure!(
                    slot.is_none(),
                    "duplicate block_index {block_index} binding on rank {dst_rank} narrow_slot {}",
                    cursor.narrow_slot
                );
                *slot = Some(page_id);
                Ok(())
            };
        for pinned in &surviving_pinned {
            insert_block(
                pinned.dst_rank,
                pinned.lane_id,
                pinned.block_index,
                pinned.phys_page_id,
            )?;
        }
        for copied in surviving_phase1.iter().chain(allocated_delta.iter()) {
            insert_block(
                copied.dst_rank,
                copied.lane_id,
                copied.block_index,
                copied.dst_page_id,
            )?;
        }
        let mut peer_page_tables = BTreeMap::new();
        for (key, entries) in staged {
            let mut resolved = Vec::with_capacity(entries.len());
            for (idx, maybe_page) in entries.into_iter().enumerate() {
                let Some(page_id) = maybe_page else {
                    bail!(
                        "incomplete live page table for rank {} narrow_slot {}: missing block {idx}",
                        key.0,
                        key.1
                    );
                };
                resolved.push(page_id);
            }
            peer_page_tables.insert(key, resolved);
        }
        let updated_restores: Vec<SamplerRestoreSlot> = plan
            .phase2_sampler_restores
            .iter()
            .filter_map(|sr| {
                let live = live_by_id.get(&sr.lane_id)?;
                Some(SamplerRestoreSlot {
                    rank: sr.rank,
                    lane_id: sr.lane_id,
                    narrow_slot: sr.narrow_slot,
                    consumed_tokens: live.consumed_tokens,
                    relocated_owner: sr.relocated_owner,
                })
            })
            .collect();
        Ok(CommittedNarrowBindings {
            cursors: updated_cursors,
            peer_page_tables,
            sampler_restores: updated_restores,
            phase1_ops: handle.phase1_ops,
            phase1_bytes: handle.phase1_bytes,
            phase2a_ops,
            phase2b_ops,
            phase2b_bytes,
        })
    }

    /// Verbatim pre-optimization reference oracle for `execute_checkpoint_hydration`.
    fn legacy_execute_checkpoint_hydration<B, PinFn, AllocFn>(
        plan: &CheckpointHydrationPlan,
        src_snapshot_slot: Option<usize>,
        dst_snapshot_slots: &BTreeMap<usize, usize>,
        memory: &PeerMemoryTable,
        streams: &[u64],
        backend: &B,
        mut pin_cached_block: PinFn,
        mut alloc_page: AllocFn,
    ) -> Result<HydratedCheckpointBindings>
    where
        B: PeerCopyBackend,
        PinFn: FnMut(usize, BlockDigest) -> Result<u32>,
        AllocFn: FnMut(usize) -> Result<u32>,
    {
        let w = memory.world_size();
        ensure!(
            streams.len() == w,
            "streams length ({}) must match world_size ({w})",
            streams.len()
        );
        let mut staged: BTreeMap<usize, Vec<Option<u32>>> = BTreeMap::new();
        for dst_rank in 0..w {
            if dst_rank != plan.source_rank {
                staged.insert(dst_rank, vec![None; plan.hit_blocks]);
            }
        }
        for bind in &plan.cached_page_binds {
            let phys_page_id = pin_cached_block(bind.dst_rank, bind.block_digest)?;
            let table = staged
                .get_mut(&bind.dst_rank)
                .with_context(|| format!("unexpected hydration bind for rank {}", bind.dst_rank))?;
            let slot = table
                .get_mut(bind.block_index)
                .with_context(|| format!("block_index {} out of range", bind.block_index))?;
            ensure!(
                slot.is_none(),
                "duplicate hydration bind at block {}",
                bind.block_index
            );
            *slot = Some(phys_page_id);
        }
        let mut resolved_copies = Vec::with_capacity(plan.page_copies.len());
        for copy in &plan.page_copies {
            let dst_page_id = alloc_page(copy.dst_rank)?;
            let table = staged
                .get_mut(&copy.dst_rank)
                .with_context(|| format!("unexpected hydration copy for rank {}", copy.dst_rank))?;
            let slot = table
                .get_mut(copy.block_index)
                .with_context(|| format!("block_index {} out of range", copy.block_index))?;
            ensure!(
                slot.is_none(),
                "duplicate hydration copy at block {}",
                copy.block_index
            );
            *slot = Some(dst_page_id);
            resolved_copies.push(ResolvedPageCopy {
                lane_id: copy.lane_id,
                src_rank: copy.src_rank,
                dst_rank: copy.dst_rank,
                block_index: copy.block_index,
                src_page_id: copy.src_page_id,
                dst_page_id,
            });
        }
        let page_ops = legacy_coalesce_peer_page_copies(&resolved_copies, memory)?;
        let mut dma_ops = 0usize;
        let mut dma_bytes = 0u64;
        for op in &page_ops {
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
        if plan.snapshot_copies > 0 {
            let src_slot = src_snapshot_slot.context(
                "CheckpointHydrationPlan requests snapshot copy without src_snapshot_slot",
            )?;
            let (src_va, src_ctx, row_bytes) = memory.state_row_va(plan.source_rank, src_slot)?;
            for (dst_rank, &stream) in streams.iter().enumerate() {
                if dst_rank == plan.source_rank {
                    continue;
                }
                let &dst_slot = dst_snapshot_slots.get(&dst_rank).with_context(|| {
                    format!("missing destination snapshot slot for peer rank {dst_rank}")
                })?;
                let (dst_va, dst_ctx, _) = memory.state_row_va(dst_rank, dst_slot)?;
                backend.copy_peer_async(
                    dst_rank, stream, dst_va, dst_ctx, src_va, src_ctx, row_bytes,
                )?;
                dma_ops += 1;
                dma_bytes = dma_bytes.saturating_add(row_bytes as u64);
                peer_snapshot_slots.insert(dst_rank, dst_slot);
            }
        }
        for (rank, &stream) in streams.iter().enumerate() {
            if rank != plan.source_rank {
                backend.stream_sync(rank, stream)?;
            }
        }
        let mut peer_page_tables = BTreeMap::new();
        for (rank, entries) in staged {
            let mut pages = Vec::with_capacity(entries.len());
            for (idx, maybe_page) in entries.into_iter().enumerate() {
                let Some(page_id) = maybe_page else {
                    bail!("incomplete hydrated page table for rank {rank}: missing block {idx}");
                };
                pages.push(page_id);
            }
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
    }

    struct NoopPeerBackend;

    impl PeerCopyBackend for NoopPeerBackend {
        fn copy_peer_async(
            &self,
            _dst_rank: usize,
            _stream: u64,
            _dst_va: u64,
            _dst_ctx: u64,
            _src_va: u64,
            _src_ctx: u64,
            _bytes: usize,
        ) -> Result<()> {
            Ok(())
        }
        fn copy_dtod_async(
            &self,
            _rank: usize,
            _stream: u64,
            _dst_va: u64,
            _src_va: u64,
            _bytes: usize,
        ) -> Result<()> {
            Ok(())
        }
        fn copy_htod_async(
            &self,
            _dst_rank: usize,
            _stream: u64,
            _dst_va: u64,
            _dst_ctx: u64,
            _src_host_va: u64,
            _bytes: usize,
        ) -> Result<()> {
            Ok(())
        }
        fn event_record(&self, _rank: usize, _event: u64, _stream: u64) -> Result<()> {
            Ok(())
        }
        fn stream_wait_event(&self, _rank: usize, _stream: u64, _event: u64) -> Result<()> {
            Ok(())
        }
        fn stream_sync(&self, _rank: usize, _stream: u64) -> Result<()> {
            Ok(())
        }
    }

    struct FastBumpResources {
        next_page: [u32; 4],
        active_pins: usize,
        active_allocs: usize,
    }

    impl PeerMirrorResources for FastBumpResources {
        fn pin_cached_block(&mut self, _dst_rank: usize, digest: BlockDigest) -> Result<u32> {
            self.active_pins += 1;
            Ok(u32::from_le_bytes([digest[0], digest[1], digest[2], digest[3]]) % 4096)
        }
        fn unpin_cached_block(&mut self, _dst_rank: usize, _digest: BlockDigest, _page_id: u32) {
            self.active_pins = self.active_pins.saturating_sub(1);
        }
        fn alloc_page(&mut self, dst_rank: usize) -> Result<u32> {
            let p = self.next_page[dst_rank];
            self.next_page[dst_rank] += 1;
            self.active_allocs += 1;
            Ok(p)
        }
        fn free_page(&mut self, _dst_rank: usize, _page_id: u32) {
            self.active_allocs = self.active_allocs.saturating_sub(1);
        }
    }

    fn build_large_live_mirror_fixture(
        num_lanes: usize,
        blocks_per_lane: usize,
        surviving_lanes: usize,
    ) -> (
        PeerMemoryTable,
        WideToNarrowPlan,
        Phase1MirrorHandle,
        Vec<LiveCommitLane>,
    ) {
        let total_pages_per_rank = 16_384usize;
        let memory = synthetic_memory(4, total_pages_per_rank as u64, num_lanes + 8);
        let geom = memory.transfer_geometry(128);

        let shared_prefix = blocks_per_lane / 3;
        let mut peer_cached_sets: Vec<BTreeSet<BlockDigest>> = vec![BTreeSet::new(); 4];
        let mut shared_digests = Vec::with_capacity(shared_prefix);
        for b in 0..shared_prefix {
            let mut bytes = [0u8; 16];
            bytes[..8].copy_from_slice(&(b as u64 + 1).to_le_bytes());
            let d: BlockDigest = bytes;
            shared_digests.push(d);
            for set in &mut peer_cached_sets {
                set.insert(d);
            }
        }

        let mut wide_lanes = Vec::with_capacity(num_lanes);
        for i in 0..num_lanes {
            let owner_rank = i % 4;
            let owner_slot = i / 4;
            let lane_id = 1_000 + ((num_lanes - 1 - i) * 7) as u64; // deliberately unsorted lane_ids
            let mut digests = Vec::with_capacity(blocks_per_lane);
            digests.extend_from_slice(&shared_digests);
            for b in shared_prefix..blocks_per_lane {
                let mut bytes = [0u8; 16];
                bytes[..8].copy_from_slice(&lane_id.to_le_bytes());
                bytes[8..16].copy_from_slice(&(b as u64).to_le_bytes());
                digests.push(bytes);
            }
            let base_page = (owner_slot * (blocks_per_lane + 4)) as u32;
            let page_ids: Vec<u32> = (0..blocks_per_lane + 1)
                .map(|b| base_page + b as u32)
                .collect();
            wide_lanes.push(WideLaneSnapshot {
                lane_id,
                owner_rank,
                owner_slot,
                consumed_tokens: blocks_per_lane * 128 + 32,
                pending_token: Some(100 + i as u32),
                penalties_active: i % 5 == 0,
                block_digests: digests,
                page_ids,
            });
        }
        let plan = plan_wide_to_narrow(
            &wide_lanes,
            4,
            &peer_cached_sets,
            &[total_pages_per_rank; 4],
            num_lanes + 4,
            geom,
        )
        .unwrap();
        let mut res = FastBumpResources {
            next_page: [4096; 4],
            active_pins: 0,
            active_allocs: 0,
        };
        let handle = begin_phase1_mirror(
            &plan,
            &memory,
            &[1, 2, 3, 4],
            &[11, 12, 13, 14],
            &NoopPeerBackend,
            &mut res,
        )
        .unwrap();

        let mut live = Vec::with_capacity(surviving_lanes);
        for (i, wl) in wide_lanes.iter().take(surviving_lanes).enumerate() {
            let mut page_ids = wl.page_ids.clone();
            let extra_blocks = if i % 2 == 0 { 2 } else { 0 };
            for e in 0..extra_blocks {
                page_ids.push((12_000 + i * 4 + e) as u32);
            }
            live.push(LiveCommitLane {
                lane_id: wl.lane_id,
                owner_rank: wl.owner_rank,
                owner_slot: wl.owner_slot,
                consumed_tokens: wl.consumed_tokens + extra_blocks * 128 + 16,
                pending_token: Some(500 + i as u32),
                penalties_active: wl.penalties_active,
                block_digests: std::sync::Arc::from([]),
                page_ids,
            });
        }
        (memory, plan, handle, live)
    }

    #[test]
    fn dense_transfer_staging_and_coalescing_match_legacy_oracles_across_regimes() {
        // 1. Coalescing parity across sorted, unsorted, duplicate, self-copy, and error cases.
        let mem = synthetic_memory(4, 2048, 16);
        let mut peer_sorted = Vec::new();
        for src in 0..4usize {
            for dst in 0..4usize {
                if src == dst {
                    continue;
                }
                for blk in 0..40u32 {
                    let gap = if blk >= 20 { 3 } else { 0 };
                    peer_sorted.push(ResolvedPageCopy {
                        lane_id: 1,
                        src_rank: src,
                        dst_rank: dst,
                        block_index: blk as usize,
                        src_page_id: 10 + blk + gap,
                        dst_page_id: 100 + blk + gap,
                    });
                }
            }
        }
        assert_eq!(
            coalesce_peer_page_copies(&peer_sorted, &mem).unwrap(),
            legacy_coalesce_peer_page_copies(&peer_sorted, &mem).unwrap()
        );
        let mut peer_shuffled = peer_sorted.clone();
        peer_shuffled.reverse();
        assert_eq!(
            coalesce_peer_page_copies(&peer_shuffled, &mem).unwrap(),
            legacy_coalesce_peer_page_copies(&peer_shuffled, &mem).unwrap()
        );
        // Same-rank error matches sorted-order rank even on unsorted input.
        let bad = vec![
            ResolvedPageCopy {
                lane_id: 1,
                src_rank: 3,
                dst_rank: 3,
                block_index: 0,
                src_page_id: 1,
                dst_page_id: 2,
            },
            ResolvedPageCopy {
                lane_id: 2,
                src_rank: 1,
                dst_rank: 1,
                block_index: 0,
                src_page_id: 1,
                dst_page_id: 2,
            },
        ];
        assert_eq!(
            coalesce_peer_page_copies(&bad, &mem)
                .unwrap_err()
                .to_string(),
            legacy_coalesce_peer_page_copies(&bad, &mem)
                .unwrap_err()
                .to_string()
        );

        let local_cases: &[&[(u32, u32)]] = &[
            &[],
            &[(5, 5), (9, 9)],
            &[(10, 20), (11, 21), (12, 22), (30, 40)],
            &[(10, 20), (7, 7), (11, 21), (15, 15), (30, 40)],
            &[(30, 40), (11, 21), (7, 7), (10, 20), (12, 22)],
        ];
        for pairs in local_cases {
            assert_eq!(
                coalesce_local_page_copies(pairs, 2, &mem).unwrap(),
                legacy_coalesce_local_page_copies(pairs, 2, &mem).unwrap()
            );
        }

        // 2. Live Phase-2 mirror parity across >64 blocks (multi-word bitset) with unsorted
        //    lane IDs, finished lanes, and page-crossing delta allocations.
        let (memory, plan, handle, live) = build_large_live_mirror_fixture(16, 130, 12);
        let handle_ref = Phase1MirrorHandle {
            pinned_blocks: handle.pinned_blocks.clone(),
            allocated_phase1: handle.allocated_phase1.clone(),
            mirror_streams: handle.mirror_streams.clone(),
            phase1_ops: handle.phase1_ops,
            phase1_bytes: handle.phase1_bytes,
        };
        let mut res_opt = FastBumpResources {
            next_page: [8000; 4],
            active_pins: handle.pinned_blocks.len(),
            active_allocs: handle.allocated_phase1.len(),
        };
        let mut res_ref = FastBumpResources {
            next_page: [8000; 4],
            active_pins: handle.pinned_blocks.len(),
            active_allocs: handle.allocated_phase1.len(),
        };
        let got = commit_phase2_mirror_live(
            handle,
            &plan,
            &live,
            &memory,
            128,
            &[21, 22, 23, 24],
            &[11, 12, 13, 14],
            &NoopPeerBackend,
            &mut res_opt,
            || Ok(()),
        )
        .unwrap();
        let exp = legacy_commit_phase2_mirror_live(
            handle_ref,
            &plan,
            &live,
            &memory,
            128,
            &[21, 22, 23, 24],
            &[11, 12, 13, 14],
            &NoopPeerBackend,
            &mut res_ref,
            || Ok(()),
        )
        .unwrap();
        assert_eq!(got, exp);
        assert_eq!(res_opt.active_pins, res_ref.active_pins);
        assert_eq!(res_opt.active_allocs, res_ref.active_allocs);

        // 3. Error parity on duplicate live lane, unknown lane, and missing block > 64.
        let mut dup_live = live.clone();
        dup_live.push(live[0].clone());
        let (_, plan_e, handle_e1, _) = build_large_live_mirror_fixture(4, 4, 2);
        let handle_e2 = Phase1MirrorHandle {
            pinned_blocks: handle_e1.pinned_blocks.clone(),
            allocated_phase1: handle_e1.allocated_phase1.clone(),
            mirror_streams: handle_e1.mirror_streams.clone(),
            phase1_ops: handle_e1.phase1_ops,
            phase1_bytes: handle_e1.phase1_bytes,
        };
        let mut r1 = FastBumpResources {
            next_page: [8000; 4],
            active_pins: handle_e1.pinned_blocks.len(),
            active_allocs: handle_e1.allocated_phase1.len(),
        };
        let mut r2 = FastBumpResources {
            next_page: [8000; 4],
            active_pins: handle_e2.pinned_blocks.len(),
            active_allocs: handle_e2.allocated_phase1.len(),
        };
        let mut bad_dup = vec![LiveCommitLane {
            lane_id: plan_e.cursors[0].lane_id,
            owner_rank: plan_e.cursors[0].owner_rank,
            owner_slot: 0,
            consumed_tokens: plan_e.cursors[0].consumed_tokens,
            pending_token: None,
            penalties_active: false,
            block_digests: std::sync::Arc::from([]),
            page_ids: vec![0; 6],
        }];
        bad_dup.push(bad_dup[0].clone());
        let e_opt = commit_phase2_mirror_live(
            handle_e1,
            &plan_e,
            &bad_dup,
            &memory,
            128,
            &[21, 22, 23, 24],
            &[11, 12, 13, 14],
            &NoopPeerBackend,
            &mut r1,
            || Ok(()),
        )
        .unwrap_err();
        let e_ref = legacy_commit_phase2_mirror_live(
            handle_e2,
            &plan_e,
            &bad_dup,
            &memory,
            128,
            &[21, 22, 23, 24],
            &[11, 12, 13, 14],
            &NoopPeerBackend,
            &mut r2,
            || Ok(()),
        )
        .unwrap_err();
        assert_eq!(e_opt.to_string(), e_ref.to_string());
        assert_eq!(r1.active_pins, 0);
        assert_eq!(r1.active_allocs, 0);

        // Multi-word PeerPageStage missing-block error pinpoints exact first unset bit > 64.
        let mut stage = PeerPageStage::new(140);
        for idx in 0..140usize {
            if idx != 97 {
                stage.insert(idx, idx as u32).unwrap();
            }
        }
        assert_eq!(stage.into_complete(), Err(97));

        // 4. Checkpoint hydration parity at 140 blocks (3 bitset words).
        let hyd_blocks = 140usize;
        let hyd_mem = synthetic_memory(4, 2048, 32);
        let hyd_geom = hyd_mem.transfer_geometry(128);
        let blocks: Vec<BlockDigest> = (0..hyd_blocks)
            .map(|b| {
                let mut bytes = [0u8; 16];
                bytes[..8].copy_from_slice(&(b as u64 + 1).to_le_bytes());
                bytes
            })
            .collect();
        let mut cached_sets: Vec<BTreeSet<BlockDigest>> = vec![BTreeSet::new(); 4];
        for set in &mut cached_sets {
            set.extend(&blocks[..40]);
        }
        let cp = ParkedCheckpoint {
            checkpoint_id: 901,
            owner_rank: 2,
            parked_tokens: hyd_blocks * 128,
            block_digests: blocks.clone(),
            tail_tokens: Vec::new(),
            page_ids: (0..hyd_blocks as u32).collect(),
            has_snapshot_row: true,
        };
        let hyd_plan = plan_checkpoint_hydration(
            &blocks,
            hyd_blocks * 128 + 16,
            &[cp],
            4,
            &cached_sets,
            &[1024; 4],
            hyd_geom,
        )
        .unwrap()
        .unwrap();
        let dst_snaps = BTreeMap::from([(0usize, 5usize), (1, 6), (3, 7)]);
        let mut np_opt = [500u32; 4];
        let mut np_ref = [500u32; 4];
        let h_opt = execute_checkpoint_hydration(
            &hyd_plan,
            Some(4),
            &dst_snaps,
            &hyd_mem,
            &[1, 2, 3, 4],
            &NoopPeerBackend,
            |_r, d| Ok(u32::from_le_bytes([d[0], d[1], d[2], d[3]])),
            |r| {
                let p = np_opt[r];
                np_opt[r] += 1;
                Ok(p)
            },
            |_rank, _digest, _phys_page_id| {},
            |_rank, _page_id| {},
        )
        .unwrap();
        let h_ref = legacy_execute_checkpoint_hydration(
            &hyd_plan,
            Some(4),
            &dst_snaps,
            &hyd_mem,
            &[1, 2, 3, 4],
            &NoopPeerBackend,
            |_r, d| Ok(u32::from_le_bytes([d[0], d[1], d[2], d[3]])),
            |r| {
                let p = np_ref[r];
                np_ref[r] += 1;
                Ok(p)
            },
        )
        .unwrap();
        assert_eq!(h_opt, h_ref);
    }

    #[test]
    fn coalesce_peer_page_copies_preserves_same_rank_precedence_over_va_range_error() {
        let (memory, _, _, _) = build_large_live_mirror_fixture(4, 4, 4);
        // Sorted input where an earlier key has an out-of-range page ID and a later key
        // is a same-rank copy: same-rank validation must precede `kv_run_va` just like legacy.
        let sorted_mixed = vec![
            ResolvedPageCopy {
                lane_id: 1,
                src_rank: 0,
                dst_rank: 1,
                block_index: 0,
                src_page_id: 999_999,
                dst_page_id: 0,
            },
            ResolvedPageCopy {
                lane_id: 2,
                src_rank: 2,
                dst_rank: 2,
                block_index: 0,
                src_page_id: 0,
                dst_page_id: 1,
            },
        ];
        let opt_sorted = coalesce_peer_page_copies(&sorted_mixed, &memory)
            .expect_err("same-rank copy must fail");
        let ref_sorted = legacy_coalesce_peer_page_copies(&sorted_mixed, &memory)
            .expect_err("legacy oracle must fail");
        assert_eq!(opt_sorted.to_string(), ref_sorted.to_string());
        assert!(
            opt_sorted.to_string().contains("got rank 2"),
            "unexpected sorted error: {opt_sorted}"
        );

        // Unsorted input with two same-rank copies and an out-of-range copy: must report
        // the lowest same-rank `src_rank` (rank 1) matching legacy's sort-then-validate order.
        let unsorted_mixed = vec![
            ResolvedPageCopy {
                lane_id: 3,
                src_rank: 2,
                dst_rank: 2,
                block_index: 0,
                src_page_id: 0,
                dst_page_id: 1,
            },
            ResolvedPageCopy {
                lane_id: 1,
                src_rank: 0,
                dst_rank: 1,
                block_index: 0,
                src_page_id: 999_999,
                dst_page_id: 0,
            },
            ResolvedPageCopy {
                lane_id: 4,
                src_rank: 1,
                dst_rank: 1,
                block_index: 0,
                src_page_id: 0,
                dst_page_id: 2,
            },
        ];
        let opt_unsorted = coalesce_peer_page_copies(&unsorted_mixed, &memory)
            .expect_err("unsorted same-rank copy must fail");
        let ref_unsorted = legacy_coalesce_peer_page_copies(&unsorted_mixed, &memory)
            .expect_err("legacy oracle must fail");
        assert_eq!(opt_unsorted.to_string(), ref_unsorted.to_string());
        assert!(
            opt_unsorted.to_string().contains("got rank 1"),
            "unexpected unsorted error: {opt_unsorted}"
        );
    }

    #[test]
    fn commit_phase2_mirror_live_error_paths_match_legacy_oracle_cleanup_and_messages() {
        #[derive(Default)]
        struct TrackingAllocResources {
            fail_on_alloc_idx: usize,
            alloc_calls: usize,
            next_page: [u32; 4],
            freed_pages: Vec<(usize, u32)>,
            unpinned_blocks: Vec<(usize, BlockDigest, u32)>,
            active_pins: usize,
            active_pages: usize,
        }

        impl PeerMirrorResources for TrackingAllocResources {
            fn pin_cached_block(&mut self, _dst_rank: usize, digest: BlockDigest) -> Result<u32> {
                self.active_pins += 1;
                Ok(u32::from_le_bytes([
                    digest[0], digest[1], digest[2], digest[3],
                ]))
            }
            fn unpin_cached_block(&mut self, dst_rank: usize, digest: BlockDigest, page_id: u32) {
                self.active_pins -= 1;
                self.unpinned_blocks.push((dst_rank, digest, page_id));
            }
            fn alloc_page(&mut self, dst_rank: usize) -> Result<u32> {
                let idx = self.alloc_calls;
                self.alloc_calls += 1;
                if idx == self.fail_on_alloc_idx {
                    anyhow::bail!("simulated peer KV pool OOM on rank {dst_rank}");
                }
                let p = self.next_page[dst_rank];
                self.next_page[dst_rank] += 1;
                self.active_pages += 1;
                Ok(p)
            }
            fn free_page(&mut self, dst_rank: usize, page_id: u32) {
                self.active_pages -= 1;
                self.freed_pages.push((dst_rank, page_id));
            }
        }

        let (memory, plan, template_handle, live) = build_large_live_mirror_fixture(8, 8, 6);
        let clone_handle = |h: &Phase1MirrorHandle| Phase1MirrorHandle {
            pinned_blocks: h.pinned_blocks.clone(),
            allocated_phase1: h.allocated_phase1.clone(),
            mirror_streams: h.mirror_streams.clone(),
            phase1_ops: h.phase1_ops,
            phase1_bytes: h.phase1_bytes,
        };
        let streams = [10u64, 20, 30, 40];
        let events = [100u64, 200, 300, 400];

        // 1. Phase-2b delta/tail allocation failure: error chain and full cleanup
        // (allocated_delta + surviving_pinned + surviving_phase1) must match verbatim.
        let initial_pins = template_handle.pinned_blocks.len();
        let initial_pages = template_handle.allocated_phase1.len();
        let mut res_opt = TrackingAllocResources {
            fail_on_alloc_idx: 3,
            next_page: [500; 4],
            active_pins: initial_pins,
            active_pages: initial_pages,
            ..Default::default()
        };
        let mut res_ref = TrackingAllocResources {
            fail_on_alloc_idx: 3,
            next_page: [500; 4],
            active_pins: initial_pins,
            active_pages: initial_pages,
            ..Default::default()
        };
        let err_opt = commit_phase2_mirror_live(
            clone_handle(&template_handle),
            &plan,
            &live,
            &memory,
            crate::dual_mode::DEFAULT_PAGE_TOKENS,
            &streams,
            &events,
            &NoopPeerBackend,
            &mut res_opt,
            || Ok(()),
        )
        .expect_err("production must fail on simulated delta OOM");
        let err_ref = legacy_commit_phase2_mirror_live(
            clone_handle(&template_handle),
            &plan,
            &live,
            &memory,
            crate::dual_mode::DEFAULT_PAGE_TOKENS,
            &streams,
            &events,
            &NoopPeerBackend,
            &mut res_ref,
            || Ok(()),
        )
        .expect_err("legacy oracle must fail on simulated delta OOM");
        assert_eq!(format!("{err_opt:#}"), format!("{err_ref:#}"));
        assert!(
            err_opt
                .to_string()
                .contains("allocating Phase-2b delta/tail page"),
            "unexpected OOM context: {err_opt:#}"
        );
        assert_eq!(res_opt.freed_pages, res_ref.freed_pages);
        assert_eq!(res_opt.unpinned_blocks, res_ref.unpinned_blocks);
        // Must have freed all 3 newly allocated delta pages plus all Phase-1 pages and unpinned all blocks.
        assert_eq!(
            res_opt.freed_pages.len(),
            3 + template_handle.allocated_phase1.len()
        );
        assert_eq!(
            res_opt.unpinned_blocks.len(),
            template_handle.pinned_blocks.len()
        );
        assert_eq!(res_opt.active_pins, 0);
        assert_eq!(res_opt.active_pages, 0);

        // 2. Phase-2b `state_bytes != row_bytes` mismatch must fail with identical error.
        let mut bad_plan = plan.clone();
        bad_plan.phase2_state_copies[0].state_bytes =
            bad_plan.phase2_state_copies[0].state_bytes.wrapping_add(64);
        let mut ok_res_opt = TrackingAllocResources {
            fail_on_alloc_idx: usize::MAX,
            next_page: [500; 4],
            active_pins: initial_pins,
            active_pages: initial_pages,
            ..Default::default()
        };
        let mut ok_res_ref = TrackingAllocResources {
            fail_on_alloc_idx: usize::MAX,
            next_page: [500; 4],
            active_pins: initial_pins,
            active_pages: initial_pages,
            ..Default::default()
        };
        let state_err_opt = commit_phase2_mirror_live(
            clone_handle(&template_handle),
            &bad_plan,
            &live,
            &memory,
            crate::dual_mode::DEFAULT_PAGE_TOKENS,
            &streams,
            &events,
            &NoopPeerBackend,
            &mut ok_res_opt,
            || Ok(()),
        )
        .expect_err("production must reject state_bytes mismatch");
        let state_err_ref = legacy_commit_phase2_mirror_live(
            clone_handle(&template_handle),
            &bad_plan,
            &live,
            &memory,
            crate::dual_mode::DEFAULT_PAGE_TOKENS,
            &streams,
            &events,
            &NoopPeerBackend,
            &mut ok_res_ref,
            || Ok(()),
        )
        .expect_err("legacy oracle must reject state_bytes mismatch");
        assert_eq!(format!("{state_err_opt:#}"), format!("{state_err_ref:#}"));
        assert!(
            state_err_opt
                .to_string()
                .contains("Phase-2b state copy bytes"),
            "unexpected state_bytes error: {state_err_opt:#}"
        );
        assert_eq!(
            ok_res_opt.active_pins, 0,
            "failed live commit must release all cached-block pins"
        );
        assert_eq!(
            ok_res_opt.active_pages, 0,
            "failed live commit must free Phase-1 and Phase-2b delta pages"
        );
    }

    #[test]
    fn commit_phase2_mirror_error_paths_release_all_resources() {
        use std::cell::RefCell;
        use std::rc::Rc;

        struct TrackingResources {
            next_page: [u32; 4],
            active_pins: usize,
            active_pages: usize,
            log: Rc<RefCell<Vec<String>>>,
        }

        impl PeerMirrorResources for TrackingResources {
            fn pin_cached_block(&mut self, _rank: usize, _digest: BlockDigest) -> Result<u32> {
                self.active_pins += 1;
                Ok(70)
            }
            fn unpin_cached_block(&mut self, _rank: usize, _digest: BlockDigest, _phys: u32) {
                self.active_pins -= 1;
                self.log.borrow_mut().push("release:unpin".to_string());
            }
            fn alloc_page(&mut self, rank: usize) -> Result<u32> {
                let p = self.next_page[rank];
                self.next_page[rank] += 1;
                self.active_pages += 1;
                Ok(p)
            }
            fn free_page(&mut self, _rank: usize, _phys: u32) {
                self.active_pages -= 1;
                self.log.borrow_mut().push("release:free".to_string());
            }
        }

        struct TrackingBackend {
            fail_wait_rank: Option<usize>,
            log: Rc<RefCell<Vec<String>>>,
        }

        impl PeerCopyBackend for TrackingBackend {
            fn copy_peer_async(
                &self,
                _dst_rank: usize,
                _stream: u64,
                _dst_va: u64,
                _dst_ctx: u64,
                _src_va: u64,
                _src_ctx: u64,
                _bytes: usize,
            ) -> Result<()> {
                Ok(())
            }
            fn copy_dtod_async(
                &self,
                _rank: usize,
                _stream: u64,
                _dst_va: u64,
                _src_va: u64,
                _bytes: usize,
            ) -> Result<()> {
                Ok(())
            }
            fn copy_htod_async(
                &self,
                _dst_rank: usize,
                _stream: u64,
                _dst_va: u64,
                _dst_ctx: u64,
                _src_host_va: u64,
                _bytes: usize,
            ) -> Result<()> {
                Ok(())
            }
            fn stream_sync(&self, rank: usize, stream: u64) -> Result<()> {
                self.log.borrow_mut().push(format!("sync:{rank}:{stream}"));
                Ok(())
            }
            fn event_record(&self, _rank: usize, _event: u64, _stream: u64) -> Result<()> {
                Ok(())
            }
            fn stream_wait_event(&self, rank: usize, _stream: u64, _event: u64) -> Result<()> {
                if self.fail_wait_rank == Some(rank) {
                    bail!("simulated Phase-1 event wait failure on rank {rank}");
                }
                Ok(())
            }
        }

        let memory = synthetic_memory(4, 256, 16);
        let geom = memory.transfer_geometry(128);
        let digests = vec![digest(1), digest(2)];
        let mut cached_sets: Vec<BTreeSet<BlockDigest>> = vec![BTreeSet::new(); 4];
        cached_sets[1].insert(digests[0]);
        let lanes = vec![WideLaneSnapshot {
            lane_id: 77,
            owner_rank: 0,
            owner_slot: 0,
            consumed_tokens: 2 * 128 + 17,
            pending_token: Some(9),
            penalties_active: false,
            block_digests: digests,
            page_ids: vec![11, 12, 13],
        }];
        let plan = plan_wide_to_narrow(&lanes, 4, &cached_sets, &[100; 4], 8, geom).unwrap();
        assert!(!plan.phase1_cached_page_binds.is_empty());
        assert!(!plan.phase2_tail_page_copies.is_empty());

        // 1. Phase-2b state mismatch after Phase-2b copies were enqueued: the
        // guard must drain both Phase-1 mirror and Phase-2 compute streams
        // before releasing pins/pages.
        let log = Rc::new(RefCell::new(Vec::new()));
        let backend = TrackingBackend {
            fail_wait_rank: None,
            log: Rc::clone(&log),
        };
        let mut resources = TrackingResources {
            next_page: [60; 4],
            active_pins: 0,
            active_pages: 0,
            log: Rc::clone(&log),
        };
        let handle = begin_phase1_mirror(
            &plan,
            &memory,
            &[1, 2, 3, 4],
            &[11, 12, 13, 14],
            &backend,
            &mut resources,
        )
        .unwrap();
        assert!(resources.active_pins > 0);
        assert!(resources.active_pages > 0);

        let mut bad_plan = plan.clone();
        bad_plan.phase2_state_copies[0].state_bytes += 64;
        let err = commit_phase2_mirror(
            handle,
            &bad_plan,
            &memory,
            128,
            &[21, 22, 23, 24],
            &[11, 12, 13, 14],
            &backend,
            &mut resources,
            || Ok(()),
        )
        .expect_err("state_bytes mismatch must fail");
        assert!(
            err.to_string().contains("Phase-2b state copy bytes"),
            "unexpected state_bytes error: {err:#}"
        );
        assert_eq!(
            resources.active_pins, 0,
            "failed Phase-2 commit must release all cached-block pins"
        );
        assert_eq!(
            resources.active_pages, 0,
            "failed Phase-2 commit must free Phase-1 and later-allocated pages"
        );
        {
            let log = log.borrow();
            let first_release = log
                .iter()
                .position(|entry| entry.starts_with("release:"))
                .unwrap_or_else(|| panic!("expected resource release in log: {log:?}"));
            let last_sync = log
                .iter()
                .rposition(|entry| entry.starts_with("sync:"))
                .unwrap_or_else(|| panic!("expected stream drain in log: {log:?}"));
            assert!(
                last_sync < first_release,
                "all streams must drain before any release: {log:?}"
            );
            assert!(
                log[..first_release].iter().any(|e| e == "sync:0:1"),
                "Phase-1 mirror stream 0 must be drained before release: {log:?}"
            );
        }

        // 2. Early Phase-1 event-wait failure: mirror streams must still be
        // drained before Phase-1 pins/pages are released.
        let log2 = Rc::new(RefCell::new(Vec::new()));
        let backend2 = TrackingBackend {
            fail_wait_rank: Some(1),
            log: Rc::clone(&log2),
        };
        let mut resources2 = TrackingResources {
            next_page: [60; 4],
            active_pins: 0,
            active_pages: 0,
            log: Rc::clone(&log2),
        };
        let handle2 = begin_phase1_mirror(
            &plan,
            &memory,
            &[1, 2, 3, 4],
            &[11, 12, 13, 14],
            &backend2,
            &mut resources2,
        )
        .unwrap();
        let err2 = commit_phase2_mirror(
            handle2,
            &plan,
            &memory,
            128,
            &[21, 22, 23, 24],
            &[11, 12, 13, 14],
            &backend2,
            &mut resources2,
            || Ok(()),
        )
        .expect_err("simulated event wait failure must fail");
        assert!(
            err2.to_string()
                .contains("simulated Phase-1 event wait failure"),
            "unexpected event wait error: {err2:#}"
        );
        assert_eq!(resources2.active_pins, 0);
        assert_eq!(resources2.active_pages, 0);
        {
            let log = log2.borrow();
            let first_release = log
                .iter()
                .position(|entry| entry.starts_with("release:"))
                .unwrap_or_else(|| panic!("expected resource release in log: {log:?}"));
            let last_sync = log
                .iter()
                .rposition(|entry| entry.starts_with("sync:"))
                .unwrap_or_else(|| panic!("expected stream drain in log: {log:?}"));
            assert!(
                last_sync < first_release,
                "all streams must drain before any release: {log:?}"
            );
            assert!(
                log[..first_release].iter().any(|e| e == "sync:0:1"),
                "failed Phase-1 event wait must still drain mirror stream 0: {log:?}"
            );
        }
    }

    #[test]
    #[ignore = "CPU release A/B benchmark: dense bitset staging and zero-copy coalescing in dual_mode::transfer"]
    fn bench_dual_mode_transfer_dense_staging_and_coalescing_ab() {
        use std::hint::black_box;
        use std::time::Instant;

        // 1. commit_phase2_mirror_live: 32 lanes * 128 blocks * 4 ranks (~12,288 peer block bindings)
        let (memory, plan, template_handle, live) = build_large_live_mirror_fixture(32, 128, 28);
        let clone_handle = |h: &Phase1MirrorHandle| Phase1MirrorHandle {
            pinned_blocks: h.pinned_blocks.clone(),
            allocated_phase1: h.allocated_phase1.clone(),
            mirror_streams: h.mirror_streams.clone(),
            phase1_ops: h.phase1_ops,
            phase1_bytes: h.phase1_bytes,
        };
        let iters = 150usize;
        let mut base_us = Vec::with_capacity(3);
        let mut opt_us = Vec::with_capacity(3);
        for _ in 0..3 {
            let mut acc = 0usize;
            let t0 = Instant::now();
            for _ in 0..iters {
                let mut res = FastBumpResources {
                    next_page: [8000; 4],
                    active_pins: template_handle.pinned_blocks.len(),
                    active_allocs: template_handle.allocated_phase1.len(),
                };
                let out = legacy_commit_phase2_mirror_live(
                    clone_handle(&template_handle),
                    black_box(&plan),
                    black_box(&live),
                    &memory,
                    128,
                    &[21, 22, 23, 24],
                    &[11, 12, 13, 14],
                    &NoopPeerBackend,
                    &mut res,
                    || Ok(()),
                )
                .unwrap();
                acc = acc.wrapping_add(out.peer_page_tables.len() + out.phase2b_ops);
            }
            black_box(acc);
            base_us.push(t0.elapsed().as_secs_f64() * 1e6 / iters as f64);

            let mut acc = 0usize;
            let t1 = Instant::now();
            for _ in 0..iters {
                let mut res = FastBumpResources {
                    next_page: [8000; 4],
                    active_pins: template_handle.pinned_blocks.len(),
                    active_allocs: template_handle.allocated_phase1.len(),
                };
                let out = commit_phase2_mirror_live(
                    clone_handle(&template_handle),
                    black_box(&plan),
                    black_box(&live),
                    &memory,
                    128,
                    &[21, 22, 23, 24],
                    &[11, 12, 13, 14],
                    &NoopPeerBackend,
                    &mut res,
                    || Ok(()),
                )
                .unwrap();
                acc = acc.wrapping_add(out.peer_page_tables.len() + out.phase2b_ops);
            }
            black_box(acc);
            opt_us.push(t1.elapsed().as_secs_f64() * 1e6 / iters as f64);
        }
        base_us.sort_by(f64::total_cmp);
        opt_us.sort_by(f64::total_cmp);
        eprintln!(
            "AB commit_phase2_mirror_live_32x128: base={:.3}us opt={:.3}us speedup={:.2}x (base_runs={base_us:.3?} opt_runs={opt_us:.3?})",
            base_us[1],
            opt_us[1],
            base_us[1] / opt_us[1]
        );

        // 2. execute_checkpoint_hydration at 256 blocks * 3 peers
        let hyd_blocks = 256usize;
        let hyd_mem = synthetic_memory(4, 4096, 32);
        let hyd_geom = hyd_mem.transfer_geometry(128);
        let blocks: Vec<BlockDigest> = (0..hyd_blocks)
            .map(|b| {
                let mut bytes = [0u8; 16];
                bytes[..8].copy_from_slice(&(b as u64 + 1).to_le_bytes());
                bytes
            })
            .collect();
        let mut cached_sets: Vec<BTreeSet<BlockDigest>> = vec![BTreeSet::new(); 4];
        for set in &mut cached_sets {
            set.extend(&blocks[..64]);
        }
        let cp = ParkedCheckpoint {
            checkpoint_id: 902,
            owner_rank: 0,
            parked_tokens: hyd_blocks * 128,
            block_digests: blocks.clone(),
            tail_tokens: Vec::new(),
            page_ids: (0..hyd_blocks as u32).collect(),
            has_snapshot_row: true,
        };
        let hyd_plan = plan_checkpoint_hydration(
            &blocks,
            hyd_blocks * 128 + 16,
            &[cp],
            4,
            &cached_sets,
            &[2048; 4],
            hyd_geom,
        )
        .unwrap()
        .unwrap();
        let dst_snaps = BTreeMap::from([(1usize, 5usize), (2, 6), (3, 7)]);
        let hyd_iters = 2_000usize;
        let mut base_us = Vec::with_capacity(3);
        let mut opt_us = Vec::with_capacity(3);
        for _ in 0..3 {
            let mut acc = 0usize;
            let t0 = Instant::now();
            for _ in 0..hyd_iters {
                let mut np = [500u32; 4];
                let out = legacy_execute_checkpoint_hydration(
                    black_box(&hyd_plan),
                    Some(4),
                    &dst_snaps,
                    &hyd_mem,
                    &[1, 2, 3, 4],
                    &NoopPeerBackend,
                    |_r, d| Ok(u32::from_le_bytes([d[0], d[1], d[2], d[3]])),
                    |r| {
                        let p = np[r];
                        np[r] += 1;
                        Ok(p)
                    },
                )
                .unwrap();
                acc = acc.wrapping_add(out.dma_ops + out.peer_page_tables.len());
            }
            black_box(acc);
            base_us.push(t0.elapsed().as_secs_f64() * 1e6 / hyd_iters as f64);

            let mut acc = 0usize;
            let t1 = Instant::now();
            for _ in 0..hyd_iters {
                let mut np = [500u32; 4];
                let out = execute_checkpoint_hydration(
                    black_box(&hyd_plan),
                    Some(4),
                    &dst_snaps,
                    &hyd_mem,
                    &[1, 2, 3, 4],
                    &NoopPeerBackend,
                    |_r, d| Ok(u32::from_le_bytes([d[0], d[1], d[2], d[3]])),
                    |r| {
                        let p = np[r];
                        np[r] += 1;
                        Ok(p)
                    },
                    |_rank, _digest, _phys_page_id| {},
                    |_rank, _page_id| {},
                )
                .unwrap();
                acc = acc.wrapping_add(out.dma_ops + out.peer_page_tables.len());
            }
            black_box(acc);
            opt_us.push(t1.elapsed().as_secs_f64() * 1e6 / hyd_iters as f64);
        }
        base_us.sort_by(f64::total_cmp);
        opt_us.sort_by(f64::total_cmp);
        eprintln!(
            "AB execute_checkpoint_hydration_256blks: base={:.3}us opt={:.3}us speedup={:.2}x (base_runs={base_us:.3?} opt_runs={opt_us:.3?})",
            base_us[1],
            opt_us[1],
            base_us[1] / opt_us[1]
        );

        // 3. coalesce_peer_page_copies (sorted & unsorted) at 2,048 copies + local 512 copies.
        let mut peer_sorted = Vec::with_capacity(2048);
        for dst in 1..4usize {
            for blk in 0..682u32 {
                let gap = (blk / 64) * 2;
                peer_sorted.push(ResolvedPageCopy {
                    lane_id: 1,
                    src_rank: 0,
                    dst_rank: dst,
                    block_index: blk as usize,
                    src_page_id: blk + gap,
                    dst_page_id: 100 + blk + gap,
                });
            }
        }
        let mut peer_unsorted = peer_sorted.clone();
        peer_unsorted.reverse();
        for &(label, slice) in &[
            ("coalesce_peer_sorted_2046", peer_sorted.as_slice()),
            ("coalesce_peer_unsorted_2046", peer_unsorted.as_slice()),
        ] {
            let c_iters = 2_000usize;
            let mut base_us = Vec::with_capacity(3);
            let mut opt_us = Vec::with_capacity(3);
            for _ in 0..3 {
                let mut acc = 0usize;
                let t0 = Instant::now();
                for _ in 0..c_iters {
                    acc = acc.wrapping_add(
                        legacy_coalesce_peer_page_copies(black_box(slice), &hyd_mem)
                            .unwrap()
                            .len(),
                    );
                }
                black_box(acc);
                base_us.push(t0.elapsed().as_secs_f64() * 1e6 / c_iters as f64);

                let mut acc = 0usize;
                let t1 = Instant::now();
                for _ in 0..c_iters {
                    acc = acc.wrapping_add(
                        coalesce_peer_page_copies(black_box(slice), &hyd_mem)
                            .unwrap()
                            .len(),
                    );
                }
                black_box(acc);
                opt_us.push(t1.elapsed().as_secs_f64() * 1e6 / c_iters as f64);
            }
            base_us.sort_by(f64::total_cmp);
            opt_us.sort_by(f64::total_cmp);
            eprintln!(
                "AB {label}: base={:.3}us opt={:.3}us speedup={:.2}x (base_runs={base_us:.3?} opt_runs={opt_us:.3?})",
                base_us[1],
                opt_us[1],
                base_us[1] / opt_us[1]
            );
        }

        let local_sorted: Vec<(u32, u32)> = (0..512u32)
            .map(|i| {
                if i % 64 == 63 {
                    (i, i)
                } else {
                    (i + (i / 64), 100 + i + (i / 64))
                }
            })
            .collect();
        let l_iters = 5_000usize;
        let mut base_us = Vec::with_capacity(3);
        let mut opt_us = Vec::with_capacity(3);
        for _ in 0..3 {
            let mut acc = 0usize;
            let t0 = Instant::now();
            for _ in 0..l_iters {
                acc = acc.wrapping_add(
                    legacy_coalesce_local_page_copies(black_box(&local_sorted), 1, &hyd_mem)
                        .unwrap()
                        .len(),
                );
            }
            black_box(acc);
            base_us.push(t0.elapsed().as_secs_f64() * 1e6 / l_iters as f64);

            let mut acc = 0usize;
            let t1 = Instant::now();
            for _ in 0..l_iters {
                acc = acc.wrapping_add(
                    coalesce_local_page_copies(black_box(&local_sorted), 1, &hyd_mem)
                        .unwrap()
                        .len(),
                );
            }
            black_box(acc);
            opt_us.push(t1.elapsed().as_secs_f64() * 1e6 / l_iters as f64);
        }
        base_us.sort_by(f64::total_cmp);
        opt_us.sort_by(f64::total_cmp);
        eprintln!(
            "AB coalesce_local_sorted_512: base={:.3}us opt={:.3}us speedup={:.2}x (base_runs={base_us:.3?} opt_runs={opt_us:.3?})",
            base_us[1],
            opt_us[1],
            base_us[1] / opt_us[1]
        );
    }

    mod wave2_tests;
}
