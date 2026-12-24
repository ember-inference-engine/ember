//! Cached and coalesced-run row staging for [`RowSource`].
//!
//! Used on `TableBacking::Disk` tables and during boot-warm overlap before
//! `mapped_populated()` flips true. Reuses per-source [`StageScratch`] buffers
//! to stage directly into caller-owned output slices without temporary plane
//! allocations, per-run `Vec` churn, per-run mutex acquisitions, binary
//! searches, or wasted row-0 reads for negative (`DEAD`) ids.

use super::{RowReadPool, RowSource};
use crate::{Error, Result};

/// Flush newly read rows into the shared [`RowCache`] in bounded L2-resident
/// batches (`256 * (256 + 8) B ≈ 66 KiB`) without ever reading back from
/// caller-owned `WRITECOMBINED` staging buffers.
const CACHE_INSERT_BATCH_ROWS: usize = 256;

/// Distinct rows checked per shared [`RowCache`] mutex hold so a large
/// `prefill4096` lookup never stalls a peer DP rank's decode lookup on a
/// cross-rank shared cache (`<= ~10 µs` worst-case hold; every decode step
/// stays at one single lock acquisition).
const CACHE_LOOKUP_BATCH_ROWS: usize = 256;

/// Per-[`RowSource`] reusable scratch buffers for cached/disk staging.
///
/// Stays completely empty (`0 B` heap) on populated-mapping sources that take
/// the direct slice gather path.
#[derive(Debug, Default)]
pub(super) struct StageScratch {
    wanted: Vec<(u64, usize)>,
    misses: Vec<u64>,
    runs: Vec<(u64, u64)>,
    run_weights: Vec<u8>,
    run_scales: Vec<u8>,
    cache_batch_rows: Vec<u64>,
    cache_batch_weights: Vec<u8>,
    cache_batch_scales: Vec<u8>,
    direct_batch: super::direct_batch::DirectBatchState,
}

fn flush_cache_batch(
    rows: &mut Vec<u64>,
    batch_weights: &mut Vec<u8>,
    batch_scales: &mut Vec<u8>,
    source_cache: &super::SharedRowCache,
    weight_row: usize,
    scale_row: usize,
) {
    if rows.is_empty() {
        return;
    }
    {
        let mut cache = source_cache.lock();
        for (idx, &row) in rows.iter().enumerate() {
            let w = &batch_weights[idx * weight_row..(idx + 1) * weight_row];
            let s = &batch_scales[idx * scale_row..(idx + 1) * scale_row];
            cache.insert(row, w, s);
        }
        source_cache.mark_has_unpinned();
    }
    rows.clear();
    batch_weights.clear();
    batch_scales.clear();
}

impl StageScratch {
    fn clear_for_stage(&mut self) {
        self.wanted.clear();
        self.misses.clear();
        self.runs.clear();
        self.cache_batch_rows.clear();
        self.cache_batch_weights.clear();
        self.cache_batch_scales.clear();
    }
}

impl RowSource {
    /// Stage signed compact ids directly into caller-owned `weights` and
    /// `scales` slices via the bounded [`RowCache`] + coalesced-run path.
    ///
    /// Negative (`DEAD`) ids are zero-filled directly in place without looking
    /// up or caching row `0`.
    pub(super) fn stage_ids_cached_into(
        &mut self,
        ids: &[i64],
        weights: &mut [u8],
        scales: &mut [u8],
        stop: &dyn Fn() -> bool,
    ) -> Result<()> {
        let pacing = self.pacing.clone();
        let _foreground = pacing.as_ref().map(|pacing| pacing.enter());
        let _foreground_warm = self.weights.enter_foreground();
        if let Some(&bad) = ids.iter().find(|&&id| id >= self.rows as i64) {
            return Err(Error::Container(format!(
                "engram table {} row {bad} is outside its {} staged row(s)",
                self.layer, self.rows
            )));
        }
        let weight_row = self.weight_row as usize;
        let scale_row = self.scale_row as usize;
        let mut scratch = std::mem::take(&mut self.stage_scratch);
        scratch.clear_for_stage();
        scratch.wanted.reserve(ids.len());
        for (position, &id) in ids.iter().enumerate() {
            if id < 0 {
                weights[position * weight_row..(position + 1) * weight_row].fill(0);
                scales[position * scale_row..(position + 1) * scale_row].fill(0);
            } else {
                scratch.wanted.push((id as u64, position));
            }
        }
        let result = self.stage_wanted_into(&mut scratch, weights, scales, None, stop);
        self.stage_scratch = scratch;
        result
    }

    pub(super) fn stage_with(
        &mut self,
        rows: &[u64],
        pool: Option<&RowReadPool>,
        stop: &dyn Fn() -> bool,
    ) -> Result<(Vec<u8>, Vec<u8>)> {
        // A request staging rows is foreground I/O: the deferred byte pass
        // and any in-flight Engram warm pause until these guards drop.
        let pacing = self.pacing.clone();
        let _foreground = pacing.as_ref().map(|pacing| pacing.enter());
        let _foreground_warm = self.weights.enter_foreground();
        if rows.iter().any(|&row| row >= self.rows) {
            let bad = rows
                .iter()
                .find(|&&row| row >= self.rows)
                .copied()
                .unwrap_or(0);
            return Err(Error::Container(format!(
                "engram table {} row {bad} is outside its {} staged row(s)",
                self.layer, self.rows
            )));
        }
        let mut weights = vec![0u8; rows.len() * self.weight_row as usize];
        let mut scales = vec![0u8; rows.len() * self.scale_row as usize];

        // A populated mapping serves a scattered row without a page fault, so
        // copy directly out of the mapped planes with software prefetching —
        // skipping the O(R log R) sort, run coalescing, and per-run heap
        // allocations (matching `stage_ids_direct`).
        let cache_rows = !self.weights.mapped_populated();
        if !cache_rows {
            // Release any rows cached before the resident pass finished.
            self.cache.clear_unpinned_if_dirty();
            let weight_row = self.weight_row as usize;
            let scale_row = self.scale_row as usize;
            let weight_extent = self
                .rows
                .checked_mul(self.weight_row)
                .and_then(|n| usize::try_from(n).ok());
            let scale_extent = self
                .rows
                .checked_mul(self.scale_row)
                .and_then(|n| usize::try_from(n).ok());
            if let (Some(w_plane), Some(s_plane), Some(w_lim), Some(s_lim)) = (
                self.weights.as_slice(),
                self.scales.as_slice(),
                weight_extent,
                scale_extent,
            ) {
                if w_lim <= w_plane.len() && s_lim <= s_plane.len() {
                    if !rows.is_empty() && stop() {
                        return Err(Self::stopped(self.layer));
                    }
                    const PREFETCH_LOOKAHEAD: usize = 16;
                    let chunk = Self::chunk_rows(self.weight_row, self.scale_row) as usize;
                    let mut next_stop = chunk;
                    let w_base = w_plane.as_ptr();
                    let s_base = s_plane.as_ptr();
                    for (position, &row_u64) in rows.iter().enumerate() {
                        if position == next_stop {
                            if stop() {
                                return Err(Self::stopped(self.layer));
                            }
                            next_stop = next_stop.saturating_add(chunk);
                        }
                        #[cfg(target_arch = "x86_64")]
                        if let Some(&pf_row_u64) = rows.get(position + PREFETCH_LOOKAHEAD) {
                            let pf_row = pf_row_u64 as usize;
                            let pf_w = pf_row * weight_row;
                            let pf_s = pf_row * scale_row;
                            // SAFETY: every row in `rows` was validated
                            // `< self.rows` above, and `self.rows * weight_row <= w_plane.len()`
                            // and `self.rows * scale_row <= s_plane.len()` were
                            // checked above; `_mm_prefetch` is a non-faulting
                            // hint over in-bounds cache lines of the read-only
                            // mapped planes.
                            unsafe {
                                let mut off = 0usize;
                                while off < weight_row {
                                    std::arch::x86_64::_mm_prefetch(
                                        w_base.add(pf_w + off).cast::<i8>(),
                                        std::arch::x86_64::_MM_HINT_T0,
                                    );
                                    off += 64;
                                }
                                if scale_row > 0 {
                                    std::arch::x86_64::_mm_prefetch(
                                        s_base.add(pf_s).cast::<i8>(),
                                        std::arch::x86_64::_MM_HINT_T0,
                                    );
                                }
                            }
                        }
                        let row = row_u64 as usize;
                        let src_w = row * weight_row;
                        let src_s = row * scale_row;
                        let dst_w = position * weight_row;
                        let dst_s = position * scale_row;
                        weights[dst_w..dst_w + weight_row]
                            .copy_from_slice(&w_plane[src_w..src_w + weight_row]);
                        scales[dst_s..dst_s + scale_row]
                            .copy_from_slice(&s_plane[src_s..src_s + scale_row]);
                    }
                    self.stats.row_reads += rows.len() as u64;
                    self.stats.bytes_read +=
                        (rows.len() as u64) * (self.weight_row + self.scale_row);
                    return Ok((weights, scales));
                }
            }
        }

        let mut scratch = std::mem::take(&mut self.stage_scratch);
        scratch.clear_for_stage();
        scratch.wanted.extend(
            rows.iter()
                .enumerate()
                .map(|(position, &row)| (row, position)),
        );
        let result = self.stage_wanted_into(&mut scratch, &mut weights, &mut scales, pool, stop);
        self.stage_scratch = scratch;
        result.map(|()| (weights, scales))
    }

    fn stage_wanted_into(
        &mut self,
        scratch: &mut StageScratch,
        weights: &mut [u8],
        scales: &mut [u8],
        pool: Option<&RowReadPool>,
        stop: &dyn Fn() -> bool,
    ) -> Result<()> {
        if scratch.wanted.is_empty() {
            return Ok(());
        }
        let cache_rows = !self.weights.mapped_populated();
        // Sort `(row, position)` pairs once into one flat buffer: deduplicates
        // positions contiguously with zero per-row heap `Vec` allocations AND
        // yields distinct misses already in sorted order for run coalescing.
        scratch.wanted.sort_unstable_by_key(|&(row, _)| row);

        if cache_rows {
            let mut cursor = 0usize;
            while cursor < scratch.wanted.len() {
                let mut cache = self.cache.lock();
                let mut distinct_checked = 0usize;
                while cursor < scratch.wanted.len() && distinct_checked < CACHE_LOOKUP_BATCH_ROWS {
                    let row = scratch.wanted[cursor].0;
                    let mut end = cursor + 1;
                    while end < scratch.wanted.len() && scratch.wanted[end].0 == row {
                        end += 1;
                    }
                    if let Some((cached_w, cached_s)) = cache.get(row) {
                        for &(_, position) in &scratch.wanted[cursor..end] {
                            self.scatter(weights, position, cached_w, self.weight_row);
                            self.scatter(scales, position, cached_s, self.scale_row);
                        }
                        self.stats.cache_hits += (end - cursor) as u64;
                    } else {
                        scratch.misses.push(row);
                    }
                    cursor = end;
                    distinct_checked += 1;
                }
            }
        } else {
            self.cache.clear_unpinned_if_dirty();
            let mut cursor = 0usize;
            while cursor < scratch.wanted.len() {
                let row = scratch.wanted[cursor].0;
                scratch.misses.push(row);
                cursor += 1;
                while cursor < scratch.wanted.len() && scratch.wanted[cursor].0 == row {
                    cursor += 1;
                }
            }
        }

        if scratch.misses.is_empty() {
            return Ok(());
        }

        // Distinct misses are already strictly sorted from `wanted`; merge
        // adjacent rows into one contiguous read per plane.
        let mut run_start = 0usize;
        for index in 1..=scratch.misses.len() {
            let adjacent = index < scratch.misses.len()
                && scratch.misses[index] == scratch.misses[index - 1] + 1;
            if !adjacent {
                scratch
                    .runs
                    .push((scratch.misses[run_start], (index - run_start) as u64));
                run_start = index;
            }
        }

        if let Some(pool) = pool {
            if scratch.runs.len() >= 2 {
                if stop() {
                    return Err(Self::stopped(self.layer));
                }
                for read in pool.read_runs(&scratch.runs)? {
                    self.stats.reads += read.reads;
                    self.stats.row_reads += read.count;
                    self.stats.bytes_read += read.bytes;
                    self.scatter_run(
                        (read.first, read.count),
                        &read.weights,
                        &read.scales,
                        &scratch.wanted,
                        weights,
                        scales,
                    );
                }
                return Ok(());
            }
        }

        if self.weights.is_direct() {
            return self.stage_direct_runs_batched(scratch, weights, scales, stop);
        }

        let weight_row = self.weight_row as usize;
        let scale_row = self.scale_row as usize;
        let chunk_rows = Self::chunk_rows(self.weight_row, self.scale_row);
        let reads_per_chunk = self.weights.is_disk() as u64 + self.scales.is_disk() as u64;
        let mut wanted_cursor = 0usize;

        for run_idx in 0..scratch.runs.len() {
            let (first, count) = scratch.runs[run_idx];
            let mut done = 0u64;
            while done < count {
                if stop() {
                    return Err(Self::stopped(self.layer));
                }
                let take = chunk_rows.min(count - done);
                let chunk_first = first + done;
                let w_len = (take * self.weight_row) as usize;
                let s_len = (take * self.scale_row) as usize;
                scratch.run_weights.resize(w_len, 0);
                self.weights.copy_into(
                    chunk_first * self.weight_row,
                    &mut scratch.run_weights[..w_len],
                    "weights",
                    self.layer,
                )?;
                let scale_off = (chunk_first * self.scale_row) as usize;
                let resident_scales = self.scales.as_slice().and_then(|plane| {
                    scale_off
                        .checked_add(s_len)
                        .filter(|&end| end <= plane.len())
                        .map(|end| &plane[scale_off..end])
                });
                let scale_slice: &[u8] = if let Some(slice) = resident_scales {
                    slice
                } else {
                    scratch.run_scales.resize(s_len, 0);
                    self.scales.copy_into(
                        chunk_first * self.scale_row,
                        &mut scratch.run_scales[..s_len],
                        "scales",
                        self.layer,
                    )?;
                    &scratch.run_scales[..s_len]
                };

                self.stats.reads += reads_per_chunk;
                self.stats.row_reads += take;
                self.stats.bytes_read += (w_len + s_len) as u64;

                let cache_now = !self.weights.mapped_populated();
                for offset in 0..take as usize {
                    let row = chunk_first + offset as u64;
                    let w = &scratch.run_weights[offset * weight_row..(offset + 1) * weight_row];
                    let s = &scale_slice[offset * scale_row..(offset + 1) * scale_row];
                    while wanted_cursor < scratch.wanted.len()
                        && scratch.wanted[wanted_cursor].0 < row
                    {
                        wanted_cursor += 1;
                    }
                    let start = wanted_cursor;
                    while wanted_cursor < scratch.wanted.len()
                        && scratch.wanted[wanted_cursor].0 == row
                    {
                        let position = scratch.wanted[wanted_cursor].1;
                        let dst_w = position * weight_row;
                        let dst_s = position * scale_row;
                        weights[dst_w..dst_w + weight_row].copy_from_slice(w);
                        scales[dst_s..dst_s + scale_row].copy_from_slice(s);
                        wanted_cursor += 1;
                    }
                    debug_assert!(wanted_cursor > start, "every miss was wanted");
                    if cache_now {
                        scratch.cache_batch_rows.push(row);
                        scratch.cache_batch_weights.extend_from_slice(w);
                        scratch.cache_batch_scales.extend_from_slice(s);
                        if scratch.cache_batch_rows.len() >= CACHE_INSERT_BATCH_ROWS {
                            flush_cache_batch(
                                &mut scratch.cache_batch_rows,
                                &mut scratch.cache_batch_weights,
                                &mut scratch.cache_batch_scales,
                                &self.cache,
                                weight_row,
                                scale_row,
                            );
                        }
                    }
                }
                done += take;
            }
        }
        flush_cache_batch(
            &mut scratch.cache_batch_rows,
            &mut scratch.cache_batch_weights,
            &mut scratch.cache_batch_scales,
            &self.cache,
            weight_row,
            scale_row,
        );
        Ok(())
    }

    /// Stage coalesced missed runs from a `Backing::Direct` weight plane using
    /// block-coalesced batched `io_uring` (with automatic parallel `pread64`
    /// fallback when `io_uring` is unavailable).
    fn stage_direct_runs_batched(
        &mut self,
        scratch: &mut StageScratch,
        weights: &mut [u8],
        scales: &mut [u8],
        stop: &dyn Fn() -> bool,
    ) -> Result<()> {
        let weight_row = self.weight_row as usize;
        let scale_row = self.scale_row as usize;
        let chunk_rows = Self::chunk_rows(self.weight_row, self.scale_row);
        let scales_on_disk = self.scales.is_disk();
        let mut wanted_cursor = 0usize;
        let mut run_idx = 0usize;
        let mut row_done = 0u64;

        while run_idx < scratch.runs.len() {
            if stop() {
                return Err(Self::stopped(self.layer));
            }
            let (reader, file_base, _plane_len) = self
                .weights
                .as_direct_mut()
                .expect("stage_direct_runs_batched called on non-direct weights");
            let block = reader.block();
            let arena_bytes = super::direct_batch::plan_next_batch(
                &scratch.runs,
                &mut run_idx,
                &mut row_done,
                file_base,
                self.weight_row,
                chunk_rows,
                block,
                &mut scratch.direct_batch.spans,
                &mut scratch.direct_batch.placements,
            )
            .map_err(|e| Error::Container(format!("engram plane direct plan: {e}")))?;
            if arena_bytes == 0 {
                break;
            }
            let logical_w_bytes: u64 = scratch
                .direct_batch
                .placements
                .iter()
                .map(|p| p.byte_len as u64)
                .sum();
            let (arena, placements, span_count) = scratch
                .direct_batch
                .execute_batch(reader, arena_bytes, logical_w_bytes)
                .map_err(|e| {
                    if e.kind() == std::io::ErrorKind::UnexpectedEof {
                        Error::Container(format!(
                            "engram table {} weights short read in direct batch: {e}",
                            self.layer
                        ))
                    } else {
                        Error::Container(format!("engram plane pread: {e}"))
                    }
                })?;

            self.stats.reads += span_count as u64;

            for placement in placements {
                let chunk_first = placement.first_row;
                let take = placement.count;
                let w_bytes = &arena[placement.arena_off..placement.arena_off + placement.byte_len];
                let s_len = (take * self.scale_row) as usize;
                let scale_off = (chunk_first * self.scale_row) as usize;
                let resident_scales = self.scales.as_slice().and_then(|plane| {
                    scale_off
                        .checked_add(s_len)
                        .filter(|&end| end <= plane.len())
                        .map(|end| &plane[scale_off..end])
                });
                let scale_slice: &[u8] = if let Some(slice) = resident_scales {
                    slice
                } else {
                    scratch.run_scales.resize(s_len, 0);
                    self.scales.copy_into(
                        chunk_first * self.scale_row,
                        &mut scratch.run_scales[..s_len],
                        "scales",
                        self.layer,
                    )?;
                    if scales_on_disk {
                        self.stats.reads += 1;
                    }
                    &scratch.run_scales[..s_len]
                };

                self.stats.row_reads += take;
                self.stats.bytes_read += (placement.byte_len + s_len) as u64;

                for offset in 0..take as usize {
                    let row = chunk_first + offset as u64;
                    let w = &w_bytes[offset * weight_row..(offset + 1) * weight_row];
                    let s = &scale_slice[offset * scale_row..(offset + 1) * scale_row];
                    while wanted_cursor < scratch.wanted.len()
                        && scratch.wanted[wanted_cursor].0 < row
                    {
                        wanted_cursor += 1;
                    }
                    let start = wanted_cursor;
                    while wanted_cursor < scratch.wanted.len()
                        && scratch.wanted[wanted_cursor].0 == row
                    {
                        let position = scratch.wanted[wanted_cursor].1;
                        let dst_w = position * weight_row;
                        let dst_s = position * scale_row;
                        weights[dst_w..dst_w + weight_row].copy_from_slice(w);
                        scales[dst_s..dst_s + scale_row].copy_from_slice(s);
                        wanted_cursor += 1;
                    }
                    debug_assert!(wanted_cursor > start, "every miss was wanted");
                    scratch.cache_batch_rows.push(row);
                    scratch.cache_batch_weights.extend_from_slice(w);
                    scratch.cache_batch_scales.extend_from_slice(s);
                    if scratch.cache_batch_rows.len() >= CACHE_INSERT_BATCH_ROWS {
                        flush_cache_batch(
                            &mut scratch.cache_batch_rows,
                            &mut scratch.cache_batch_weights,
                            &mut scratch.cache_batch_scales,
                            &self.cache,
                            weight_row,
                            scale_row,
                        );
                    }
                }
            }
        }
        flush_cache_batch(
            &mut scratch.cache_batch_rows,
            &mut scratch.cache_batch_weights,
            &mut scratch.cache_batch_scales,
            &self.cache,
            weight_row,
            scale_row,
        );
        Ok(())
    }

    /// Read one coalesced run from both planes without touching the cache.
    /// A pool worker owns a fork of this source and calls this directly.
    pub(super) fn read_run_bytes(
        &mut self,
        first: u64,
        count: u64,
    ) -> Result<(Vec<u8>, Vec<u8>, u64, u64)> {
        let weight_bytes = self.weights.read(
            first * self.weight_row,
            count * self.weight_row,
            "weights",
            self.layer,
        )?;
        let scale_bytes = self.scales.read(
            first * self.scale_row,
            count * self.scale_row,
            "scales",
            self.layer,
        )?;
        let reads = self.weights.is_disk() as u64 + self.scales.is_disk() as u64;
        let bytes = weight_bytes.len() as u64 + scale_bytes.len() as u64;
        Ok((weight_bytes, scale_bytes, reads, bytes))
    }

    /// Insert every row of a pooled run into the shared cache and scatter its
    /// bytes to each requested position. A run from a populated mapping is not
    /// inserted: the mapping needs no second copy.
    fn scatter_run(
        &mut self,
        run: (u64, u64),
        weight_bytes: &[u8],
        scale_bytes: &[u8],
        wanted: &[(u64, usize)],
        weights: &mut [u8],
        scales: &mut [u8],
    ) {
        let (first, count) = run;
        let mut cache = (!self.weights.mapped_populated()).then(|| self.cache.lock());
        let mut cursor = wanted.partition_point(|&(row, _)| row < first);
        let mut inserted = false;
        for offset in 0..count as usize {
            let row = first + offset as u64;
            let weight = &weight_bytes
                [offset * self.weight_row as usize..(offset + 1) * self.weight_row as usize];
            let scale = &scale_bytes
                [offset * self.scale_row as usize..(offset + 1) * self.scale_row as usize];
            while cursor < wanted.len() && wanted[cursor].0 < row {
                cursor += 1;
            }
            let start = cursor;
            while cursor < wanted.len() && wanted[cursor].0 == row {
                let position = wanted[cursor].1;
                self.scatter(weights, position, weight, self.weight_row);
                self.scatter(scales, position, scale, self.scale_row);
                cursor += 1;
            }
            debug_assert!(cursor > start, "every miss was wanted");
            if let Some(cache) = cache.as_mut() {
                cache.insert(row, weight, scale);
                inserted = true;
            }
        }
        if inserted {
            self.cache.mark_has_unpinned();
        }
    }
}
