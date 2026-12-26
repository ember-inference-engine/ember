//! Multi-lane packed prefill Engram host lookahead and rung-0 per-lane
//! admission stitching.
//!
//! Packed prefill cohorts (`packed_prefill{B}x{P}` /
//! `terminal_packed_prefill{B}x{P}`) concatenate each lane's token window in
//! lane order while preserving every lane's own 3-token look-back. This module
//! provides:
//!
//! 1. Single-slot deferred host prefetch (`prefetch_packed_prefill_rows_deferred`)
//!    over `JobIds::HashWindows` so an entire multi-lane cohort hashes and
//!    gathers in parallel across tables on the dedicated
//!    `engram-<layer>-prefetch` worker threads while the GPU runs the current
//!    cohort, completing via O(1) pinned-plane swap on the next packed rung.
//! 2. Rung-0 per-lane stitching (`complete_prefetch_concat`) so per-lane
//!    `PrearmedEngram::Gathered` rows already gathered at admission are
//!    consumed instead of discarded: pinned write-combined prefetch planes are
//!    uploaded directly by async GPU DMA (avoiding slow uncached CPU reads of
//!    WC memory) while held in `Ticket._held_prefetches`, and pageable/test
//!    buffers are copied from cached DRAM into `table.staging[frame]` and
//!    coalesced per contiguous run.

use super::*;

/// Borrowed prompt window for one lane inside a multi-lane packed prefill
/// Engram lookahead.
#[derive(Clone, Copy)]
pub(crate) struct PackedPromptWindow<'a> {
    pub(crate) prompt: &'a [u32],
    pub(crate) start: usize,
    pub(crate) end: usize,
}

/// Exact per-lane identity entry keying a deferred packed-prefill Engram
/// lookahead arm.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PackedLookaheadLaneKey {
    pub(crate) slot: i64,
    pub(crate) generation: i64,
    pub(crate) start: usize,
    pub(crate) end: usize,
    pub(crate) prompt_hash: u64,
}

/// Exact ordered cohort identity key for a deferred multi-lane packed-prefill
/// Engram lookahead arm.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PackedLookaheadKey {
    pub(crate) lanes: Vec<PackedLookaheadLaneKey>,
}

/// Deterministic 64-bit fingerprint over one lane's Engram hashing window
/// `prompt[start.saturating_sub(3)..end]` plus its look-back and live lengths.
///
/// Keying both per-lane admission gathers and multi-lane packed lookahead arms
/// on this fingerprint guarantees that a stitched or prefetched frame can only
/// be consumed by the exact immutable token slice that was hashed. Uses four
/// independent 64-bit lanes over pairs of `u32` tokens so a 4,096-token window
/// breaks the serial multiply dependency chain while remaining 100% safe and
/// endian-independent.
pub(crate) fn engram_window_fingerprint(prompt: &[u32], start: usize, end: usize) -> u64 {
    const P1: u64 = 0x9e37_79b1_85eb_ca87;
    const P2: u64 = 0xc2b2_ae3d_27d4_eb4f;
    const P3: u64 = 0x1656_67b1_9e37_79f9;
    const P4: u64 = 0x85eb_ca77_c2b2_ae63;

    let context = start.saturating_sub(3);
    let slice = prompt.get(context..end).unwrap_or(&[]);
    let mut s0 = 0xcbf2_9ce4_8422_2325u64 ^ P1;
    let mut s1 = 0x8422_2325_cbf2_9ce4u64 ^ P2;
    let mut s2 = 0x9e37_79b9_7f4a_7c15u64 ^ P3;
    let mut s3 = 0x517c_c1b7_2722_0a95u64 ^ P4;

    let (blocks, rem) = slice.as_chunks::<8>();
    for &[a0, a1, b0, b1, c0, c1, d0, d1] in blocks {
        let v0 = u64::from(a0) | (u64::from(a1) << 32);
        let v1 = u64::from(b0) | (u64::from(b1) << 32);
        let v2 = u64::from(c0) | (u64::from(c1) << 32);
        let v3 = u64::from(d0) | (u64::from(d1) << 32);
        s0 = (s0 ^ v0).wrapping_mul(P1).rotate_left(31);
        s1 = (s1 ^ v1).wrapping_mul(P2).rotate_left(31);
        s2 = (s2 ^ v2).wrapping_mul(P3).rotate_left(31);
        s3 = (s3 ^ v3).wrapping_mul(P4).rotate_left(31);
    }

    let mut hash = s0.rotate_left(1) ^ s1.rotate_left(7) ^ s2.rotate_left(12) ^ s3.rotate_left(18);
    hash = hash.wrapping_mul(P1);
    for &token in rem {
        hash = (hash ^ u64::from(token)).wrapping_mul(P2).rotate_left(27);
    }
    hash = (hash ^ (start.saturating_sub(context)) as u64).wrapping_mul(P3);
    hash = (hash ^ (end.saturating_sub(start)) as u64).wrapping_mul(P4);
    hash ^ (hash >> 33)
}

/// One lane's sub-slice inside [`HashWindowsJob::tokens`].
pub(super) struct PackedWindowSlice {
    pub(super) base: usize,
    pub(super) len: usize,
    pub(super) start: usize,
    pub(super) end: usize,
}

/// Immutable multi-lane packed-prefill token-window batch shared across tables
/// for parallel worker-thread hashing.
pub(super) struct HashWindowsJob {
    pub(super) catalog: Arc<ember_core::engram::EngramCatalog>,
    pub(super) hasher: Arc<ember_core::engram::CompiledEngramHasher>,
    pub(super) layer: u32,
    /// Concatenated `prompt_j[context_j..end_j]` slices for all lanes in exact
    /// packed order, shared read-only across every table's prefetch worker via
    /// a single `Arc<[u32]>`.
    pub(super) tokens: Arc<[u32]>,
    pub(super) windows: Arc<[PackedWindowSlice]>,
    pub(super) expected_rows: usize,
}

/// Armed deferred lookahead for the next predicted multi-lane packed prefill
/// cohort, held on [`MailboxDelivery`] so it survives interleaved decode waves
/// and is released automatically on mismatch, drain, or stop.
pub(super) struct ArmedPackedPrefetch {
    pub(super) key: PackedLookaheadKey,
    pub(super) pending: PendingPrefetch,
}

/// One contiguous host-to-device upload segment produced by
/// [`MailboxDelivery::complete_prefetch_concat_with`].
pub(super) struct ConcatUploadSegment {
    pub(super) row_offset: usize,
    pub(super) rows: usize,
    /// Base pointer of the source plane (weights at `+0`, scales at
    /// `+geometry.scale_offset`).
    pub(super) src_base: *const u8,
    /// Starting row offset inside `src_base` (`0` for a direct pinned lane
    /// plane; `row_offset` for a coalesced run staged in `table.staging[frame]`).
    pub(super) src_row_offset: usize,
    #[cfg(test)]
    pub(super) direct_pinned: bool,
}

/// Enqueue a multi-segment host-to-device upload for one concatenated packed
/// prefill or Zig-Zag CP shard Engram frame.
pub(super) fn enqueue_segments_frame_copy(
    transfer: &impl FrameTransfer,
    staged_wait: Option<(u64, u32)>,
    consumer: Option<u64>,
    geometry: &MailboxGeometry,
    segments: &[ConcatUploadSegment],
) -> Result<()> {
    if let Some(event) = consumer {
        transfer.wait_consumer(event)?;
    }
    if let Some((staging_flag, generation)) = staged_wait {
        transfer.wait_staging(staging_flag, generation)?;
    }
    for segment in segments {
        if segment.rows == 0 {
            continue;
        }
        let weight_bytes = geometry.weight_bytes(segment.rows);
        let scale_bytes = geometry.scale_bytes(segment.rows);
        if weight_bytes == 0 && scale_bytes == 0 {
            continue;
        }
        let dst_weight_off = geometry.weight_bytes(segment.row_offset) as u64;
        let dst_scale_off = geometry.scale_bytes(segment.row_offset) as u64;
        let weight_dst = geometry
            .weight_va
            .checked_add(dst_weight_off)
            .ok_or_else(|| anyhow::anyhow!("Engram concatenated weight destination VA overflow"))?;
        let scale_dst = geometry
            .scale_va
            .checked_add(dst_scale_off)
            .ok_or_else(|| anyhow::anyhow!("Engram concatenated scale destination VA overflow"))?;
        let src_weight_off = geometry.weight_bytes(segment.src_row_offset);
        let src_scale_off = geometry.scale_offset + geometry.scale_bytes(segment.src_row_offset);
        // SAFETY: `segment.src_base` is the base of either a pinned prefetch
        // plane (held alive in `Ticket._held_prefetches` until after the graph
        // finishes reading) or the idle `table.staging[frame]` plane, each
        // holding `geometry.staging_bytes` bytes; callers validate
        // `segment.src_row_offset + segment.rows <= geometry.row_capacity`
        // and `segment.row_offset + segment.rows <= geometry.row_capacity`, so
        // both host slices and both device destinations stay inside their
        // allocations.
        let (weight_src, scale_src) = unsafe {
            (
                segment.src_base.add(src_weight_off),
                segment.src_base.add(src_scale_off),
            )
        };
        transfer.upload_pair(
            weight_dst,
            weight_src,
            weight_bytes,
            scale_dst,
            scale_src,
            scale_bytes,
            0,
        )?;
    }
    transfer.record_ready()
}

/// Enqueue a multi-segment host-to-device upload for one concatenated packed
/// prefill Engram frame.
fn enqueue_concat_frame_copy(
    transfer: &impl FrameTransfer,
    consumer: Option<u64>,
    geometry: &MailboxGeometry,
    segments: &[ConcatUploadSegment],
) -> Result<()> {
    enqueue_segments_frame_copy(transfer, None, consumer, geometry, segments)
}

impl MailboxDelivery {
    /// Build per-table [`JobIds`] payloads for a multi-lane packed prefill
    /// cohort, preserving each lane's own 3-token look-back without cross-lane
    /// token bleed.
    pub(super) fn prepare_packed_prefill_job_ids(
        &mut self,
        live_tokens: usize,
        windows: &[PackedPromptWindow<'_>],
        expected_rows: &[usize],
    ) -> Result<Vec<JobIds>> {
        let mut hashers: Vec<(u32, Arc<ember_core::engram::CompiledEngramHasher>, bool)> =
            Vec::with_capacity(self.tables.len());
        let mut all_infallible = true;
        for (idx, &expected) in expected_rows.iter().enumerate() {
            let layer = self.tables[idx].layer;
            let compiled = self.compiled_hasher_for(layer)?;
            let catalog_table = self.catalog.layer(layer).ok_or_else(|| {
                anyhow::anyhow!("Engram packed lookahead has no catalog table for layer {layer}")
            })?;
            let infallible = compiled.is_infallible_window_hash(catalog_table);
            if infallible {
                let produced = live_tokens
                    .checked_mul(compiled.heads())
                    .ok_or_else(|| anyhow::anyhow!("Engram packed lookahead row count overflow"))?;
                if produced != expected {
                    bail!(
                        "Engram layer {layer} packed lookahead hashed {produced} row(s) for \
                         {live_tokens} token(s); expected {expected}"
                    );
                }
            }
            all_infallible &= infallible;
            hashers.push((layer, compiled, infallible));
        }
        if all_infallible {
            let total_context_tokens: usize = windows
                .iter()
                .map(|w| w.end.saturating_sub(w.start.saturating_sub(3)))
                .sum();
            let mut packed_tokens = Vec::with_capacity(total_context_tokens);
            let mut packed_slices = Vec::with_capacity(windows.len());
            for w in windows {
                let context = w.start.saturating_sub(3);
                let base = packed_tokens.len();
                packed_tokens.extend_from_slice(&w.prompt[context..w.end]);
                packed_slices.push(PackedWindowSlice {
                    base,
                    len: w.end - context,
                    start: w.start - context,
                    end: w.end - context,
                });
            }
            let shared_tokens: Arc<[u32]> = Arc::from(packed_tokens);
            let shared_windows: Arc<[PackedWindowSlice]> = Arc::from(packed_slices);
            let mut jobs = Vec::with_capacity(hashers.len());
            for ((layer, hasher, _), &expected) in hashers.into_iter().zip(expected_rows) {
                jobs.push(JobIds::HashWindows(HashWindowsJob {
                    catalog: Arc::clone(&self.catalog),
                    hasher,
                    layer,
                    tokens: Arc::clone(&shared_tokens),
                    windows: Arc::clone(&shared_windows),
                    expected_rows: expected,
                }));
            }
            return Ok(jobs);
        }
        let mut jobs = Vec::with_capacity(hashers.len());
        for ((layer, compiled, _), &expected) in hashers.into_iter().zip(expected_rows) {
            let catalog_table = self.catalog.layer(layer).ok_or_else(|| {
                anyhow::anyhow!("Engram packed lookahead has no catalog table for layer {layer}")
            })?;
            let mut ids = Vec::with_capacity(expected);
            for w in windows {
                let lane_ids = host_prefill_rows_compiled(
                    &compiled,
                    &self.catalog,
                    catalog_table,
                    w.prompt,
                    w.start,
                    w.end,
                )?;
                ids.extend_from_slice(&lane_ids);
            }
            if ids.len() != expected {
                bail!(
                    "Engram layer {layer} packed lookahead hashed {} row(s) for {live_tokens} \
                     token(s); expected {expected}",
                    ids.len()
                );
            }
            jobs.push(JobIds::Ready(ids));
        }
        Ok(jobs)
    }

    /// Hash and gather an entire multi-lane packed prefill cohort into one
    /// deferred host [`PrefetchSlot`] per table on the dedicated
    /// `engram-<layer>-prefetch` worker threads while the GPU runs the current
    /// packed cohort.
    ///
    /// Completing this prefetch on the next packed rung uses the O(1)
    /// zero-copy `std::mem::swap` path of [`Self::complete_prefetch_for_tokens`]
    /// when a pinned slot was claimed.
    pub(crate) fn prefetch_packed_prefill_rows_deferred(
        &mut self,
        graph: &str,
        tokens: usize,
        windows: &[PackedPromptWindow<'_>],
    ) -> Result<Option<PendingPrefetch>> {
        if tokens == 0 || windows.is_empty() || self.catalog.token_map.is_empty() {
            return Ok(None);
        }
        let mut live_tokens = 0usize;
        for w in windows {
            if w.start >= w.end || w.end > w.prompt.len() {
                bail!(
                    "Engram packed lookahead window {}..{} is outside {}-token prompt",
                    w.start,
                    w.end,
                    w.prompt.len()
                );
            }
            live_tokens = live_tokens
                .checked_add(w.end - w.start)
                .ok_or_else(|| anyhow::anyhow!("Engram packed lookahead token count overflow"))?;
        }
        if live_tokens == 0 || live_tokens > tokens {
            bail!(
                "Engram packed lookahead names {live_tokens} live token(s) but only {tokens} \
                 packed position(s) exist"
            );
        }
        self.ensure_staging_available()?;
        if self
            .tables
            .iter()
            .any(|table| !table.has_free_prefetch_slot())
        {
            return Ok(None);
        }
        let mut generation = self.prefetch_generation.wrapping_add(1);
        if generation == 0 {
            generation = 1;
        }
        self.prefetch_generation = generation;
        let mut expected_rows = Vec::with_capacity(self.tables.len());
        for table in &self.tables {
            table
                .geometry
                .rows_for_tokens(tokens)
                .with_context(|| format!("Engram layer {} packed lookahead launch", table.layer))?;
            let live_rows = table
                .geometry
                .rows_for_tokens(live_tokens)
                .with_context(|| {
                    format!("Engram layer {} packed lookahead live prefix", table.layer)
                })?;
            expected_rows.push(live_rows);
        }
        let jobs = self.prepare_packed_prefill_job_ids(live_tokens, windows, &expected_rows)?;
        let mut tables: Vec<(u32, usize, Arc<PrefetchSlot>)> =
            Vec::with_capacity(self.tables.len());
        let mut rows: Vec<usize> = Vec::with_capacity(self.tables.len());
        for (table, &live_rows) in self.tables.iter_mut().zip(&expected_rows) {
            let Some((slot_idx, slot)) = table.claim_prefetch_slot(generation) else {
                for (_, _, armed) in &tables {
                    armed.abandon(generation);
                }
                return Ok(None);
            };
            tables.push((table.layer, slot_idx, slot));
            rows.push(live_rows);
        }
        let coalesce = super::mode_policy::classify_graph_coalesce(
            self.is_dp_ep_world,
            graph,
            windows.len() > 1,
        );
        for (((table, (_, _, slot)), live_rows), ids) in
            self.tables.iter().zip(&tables).zip(&rows).zip(jobs)
        {
            let sender = table.prefetch_sender.as_ref().or(table.sender.as_ref());
            let sent = sender.is_some_and(|sender| {
                sender
                    .send(Job {
                        sequence: 0,
                        rows: *live_rows,
                        generation: 0,
                        frame: 0,
                        cancel_generation: table.prefetch_cancel.load(Ordering::Acquire),
                        ids: Some(ids),
                        prefetch: Some(PrefetchJob {
                            slot: Arc::clone(slot),
                            generation,
                        }),
                        coalesce,
                    })
                    .is_ok()
            });
            if !sent {
                for (_, _, armed) in &tables {
                    armed.abandon(generation);
                }
                bail!("Engram layer {} mailbox worker is gone", table.layer);
            }
        }
        Ok(Some(PendingPrefetch {
            generation,
            tokens,
            live_tokens,
            rows,
            tables,
            window: None,
            cp_shard: None,
            consumed_tokens: 0,
            settled: false,
        }))
    }

    /// Arm (or retain) a deferred host lookahead for the predicted next packed
    /// prefill cohort keyed by `key`.
    pub(crate) fn arm_packed_prefill_lookahead(
        &mut self,
        graph: &str,
        key: PackedLookaheadKey,
        tokens: usize,
        windows: &[PackedPromptWindow<'_>],
    ) -> Result<bool> {
        if self
            .packed_lookahead
            .as_ref()
            .is_some_and(|armed| armed.key == key)
        {
            return Ok(true);
        }
        self.packed_lookahead = None;
        let Some(pending) = self.prefetch_packed_prefill_rows_deferred(graph, tokens, windows)?
        else {
            return Ok(false);
        };
        self.packed_lookahead = Some(ArmedPackedPrefetch { key, pending });
        Ok(true)
    }

    /// Whether `packed_lookahead` is already armed for `key`.
    pub(crate) fn has_packed_lookahead_for(&self, key: &PackedLookaheadKey) -> bool {
        self.packed_lookahead
            .as_ref()
            .is_some_and(|armed| armed.key == *key)
    }

    /// Drop any armed packed-prefill lookahead, releasing its `PrefetchSlot`.
    pub(crate) fn clear_packed_lookahead(&mut self) {
        self.packed_lookahead = None;
    }

    /// Prefer an exact ordered cohort match, otherwise stitch only if every
    /// lane has its own matching gather. Do not scan a prompt for its key
    /// unless at least one of those candidates can still use it.
    pub(crate) fn select_packed_prefetch<'a>(
        &mut self,
        gathers: impl ExactSizeIterator<Item = Option<&'a PendingPrefetch>>,
        mut lane_key: impl FnMut(usize) -> PackedLookaheadLaneKey,
    ) -> (Option<PendingPrefetch>, bool) {
        let mut cohort = self.packed_lookahead.take().filter(|arm| {
            arm.key.lanes.len() == gathers.len() && arm.pending.matches_cp_shard(None)
        });
        let mut stitch = gathers.len() != 0;
        for (pos, gather) in gathers.enumerate() {
            stitch = stitch && gather.is_some();
            if cohort.is_none() && !stitch {
                break;
            }
            let key = lane_key(pos);
            if cohort.as_ref().is_some_and(|arm| arm.key.lanes[pos] != key) {
                cohort = None;
            }
            stitch = stitch
                && gather.is_some_and(|p| {
                    p.matches_cp_shard(None)
                        && p.matches_window(key.start, key.end, key.prompt_hash)
                });
        }
        match cohort {
            Some(arm) => (Some(arm.pending), false),
            None => (None, stitch),
        }
    }

    /// Complete a multi-lane packed prefill launch by stitching already-gathered
    /// per-lane admission prefetches (`pendings`, in exact packed lane order)
    /// into one Engram frame upload.
    ///
    /// - When `pendings.len() == 1` (e.g. a 1-lane DP4-EP4 piggyback), uses
    ///   [`Self::complete_prefetch_for_tokens`] directly for O(1) pinned swap.
    /// - When `pendings.len() >= 2`, pinned write-combined prefetch planes are
    ///   uploaded directly by async GPU DMA (avoiding slow uncached CPU reads
    ///   of WC memory) while held in `Ticket._held_prefetches` until `finish`
    ///   or `abort`; pageable planes are copied from cached WB DRAM into
    ///   `table.staging[frame]` and coalesced into one upload segment per run.
    pub(crate) fn complete_prefetch_concat(
        &mut self,
        s: &Session,
        graph: &str,
        sequence: i64,
        tokens: usize,
        pendings: Vec<PendingPrefetch>,
    ) -> Result<u32> {
        self.complete_prefetch_concat_with(
            graph,
            sequence,
            tokens,
            pendings,
            |table, _generation, _frame, consumer, segments| {
                let transfer = CudaFrameTransfer {
                    cuda: &s.cuda,
                    stream: table.stream,
                    event: table.event,
                    layer: table.layer,
                    sm_copy: None,
                    staging_dev: None,
                };
                enqueue_concat_frame_copy(&transfer, consumer, &table.geometry, segments)
            },
        )
    }

    pub(super) fn complete_prefetch_concat_with(
        &mut self,
        graph: &str,
        sequence: i64,
        tokens: usize,
        mut pendings: Vec<PendingPrefetch>,
        mut enqueue: impl FnMut(
            &MailboxTable,
            u32,
            usize,
            Option<u64>,
            &[ConcatUploadSegment],
        ) -> Result<()>,
    ) -> Result<u32> {
        if pendings.is_empty() {
            bail!("Engram concatenated prefetch requires at least one lane");
        }
        if pendings
            .iter()
            .any(|p| p.cp_shard.is_some() || p.consumed_tokens > 0)
        {
            bail!("Engram concatenated prefetch cannot stitch CP shard or sliced prefetches");
        }
        if pendings.len() == 1 {
            let pending = pendings.pop().expect("checked non-empty");
            return self.complete_prefetch_for_tokens_with(
                graph,
                sequence,
                tokens,
                pending,
                |table, generation, frame, consumer, rows| {
                    let segment = ConcatUploadSegment {
                        row_offset: 0,
                        rows,
                        src_base: table.staging[frame].as_ptr(),
                        src_row_offset: 0,
                        #[cfg(test)]
                        direct_pinned: false,
                    };
                    enqueue(table, generation, frame, consumer, &[segment])
                },
            );
        }
        let mut live_tokens = 0usize;
        let mut total_rows = vec![0usize; self.tables.len()];
        for pending in &pendings {
            if !pending.matches_cp_shard(None) {
                bail!("Engram concatenated prefetch does not support CP-sharded buffers");
            }
            pending.validate_tables(&self.tables)?;
            live_tokens = live_tokens
                .checked_add(pending.live_tokens)
                .ok_or_else(|| anyhow::anyhow!("Engram concatenated prefetch token overflow"))?;
            for (total, rows) in total_rows.iter_mut().zip(&pending.rows) {
                *total = total
                    .checked_add(*rows)
                    .ok_or_else(|| anyhow::anyhow!("Engram concatenated prefetch row overflow"))?;
            }
        }
        if live_tokens > tokens {
            bail!(
                "Engram concatenated prefetch names {live_tokens} live token(s) for a \
                 {tokens}-token launch"
            );
        }
        for (table_idx, table) in self.tables.iter().enumerate() {
            table
                .geometry
                .rows_for_tokens(tokens)
                .with_context(|| format!("Engram layer {} concat prefetch launch", table.layer))?;
            let expected = table
                .geometry
                .rows_for_tokens(live_tokens)
                .with_context(|| {
                    format!("Engram layer {} concat prefetch live prefix", table.layer)
                })?;
            if total_rows[table_idx] != expected {
                bail!(
                    "Engram layer {} concatenated prefetch summed {} row(s); expected {expected}",
                    table.layer,
                    total_rows[table_idx]
                );
            }
        }
        // Wait for every lane and table while holding `state.armed` so any
        // error cleanly drops `pendings` and abandons every slot.
        let mut completed: Vec<Vec<PrearmDone>> = (0..self.tables.len())
            .map(|_| Vec::with_capacity(pendings.len()))
            .collect();
        for pending in &pendings {
            for (table_idx, table) in self.tables.iter().enumerate() {
                let (_, _, slot) = &pending.tables[table_idx];
                let prefetch_worker = table.prefetch_worker.as_ref().or(table.worker.as_ref());
                if prefetch_worker.is_some_and(JoinHandle::is_finished) {
                    bail!(
                        "Engram layer {} prefetch worker exited before its prefetch",
                        table.layer
                    );
                }
                let done = slot.wait_hold(pending.generation)?;
                if let Some(failure) = done.failure {
                    bail!("Engram layer {}: {failure}", table.layer);
                }
                if done.rows != pending.rows[table_idx] {
                    bail!(
                        "Engram layer {} prefetch gathered {} row(s); expected {}",
                        table.layer,
                        done.rows,
                        pending.rows[table_idx]
                    );
                }
                completed[table_idx].push(done);
            }
        }
        let (generation, frame, consumer) = self.next_staging_frame()?;
        let mut hold_lane = vec![false; pendings.len()];
        let mut segments = Vec::with_capacity(pendings.len());
        for (table_idx, table) in self.tables.iter_mut().enumerate() {
            table.error.clear(frame);
            if table.worker.as_ref().is_some_and(JoinHandle::is_finished) {
                bail!(
                    "Engram layer {} mailbox worker exited; refusing to launch a graph whose \
                     rows no worker can deliver",
                    table.layer
                );
            }
            segments.clear();
            let mut row_offset = 0usize;
            let mut staged_run: Option<(usize, usize)> = None;
            for (lane_idx, pending) in pendings.iter().enumerate() {
                let (_, slot_index, slot) = &pending.tables[table_idx];
                let lane_rows = pending.rows[table_idx];
                if lane_rows == 0 {
                    continue;
                }
                match &table.prefetch_pool[*slot_index].backing {
                    PrefetchBacking::Pinned(plane) => {
                        if let Some((run_start, run_rows)) = staged_run.take() {
                            segments.push(ConcatUploadSegment {
                                row_offset: run_start,
                                rows: run_rows,
                                src_base: table.staging[frame].as_ptr(),
                                src_row_offset: run_start,
                                #[cfg(test)]
                                direct_pinned: false,
                            });
                        }
                        hold_lane[lane_idx] = true;
                        segments.push(ConcatUploadSegment {
                            row_offset,
                            rows: lane_rows,
                            src_base: plane.as_ptr(),
                            src_row_offset: 0,
                            #[cfg(test)]
                            direct_pinned: true,
                        });
                    }
                    PrefetchBacking::Pageable(_) => {
                        copy_prefetch_to_staging_at(table, slot, frame, row_offset, lane_rows);
                        match &mut staged_run {
                            Some((_, run_rows)) => *run_rows += lane_rows,
                            None => staged_run = Some((row_offset, lane_rows)),
                        }
                    }
                    #[cfg(all(test, not(feature = "cuda")))]
                    PrefetchBacking::External => {
                        copy_prefetch_to_staging_at(table, slot, frame, row_offset, lane_rows);
                        match &mut staged_run {
                            Some((_, run_rows)) => *run_rows += lane_rows,
                            None => staged_run = Some((row_offset, lane_rows)),
                        }
                    }
                }
                row_offset += lane_rows;
            }
            if let Some((run_start, run_rows)) = staged_run.take() {
                segments.push(ConcatUploadSegment {
                    row_offset: run_start,
                    rows: run_rows,
                    src_base: table.staging[frame].as_ptr(),
                    src_row_offset: run_start,
                    #[cfg(test)]
                    direct_pinned: false,
                });
            }
            if trace_engram_enabled() {
                let mut gather_ns = 0u64;
                let mut gather_start_ns = u64::MAX;
                let mut gather_end_ns = 0u64;
                for done in &completed[table_idx] {
                    gather_ns = gather_ns.saturating_add(done.gather_ns);
                    if done.gather_start_ns > 0 {
                        gather_start_ns = gather_start_ns.min(done.gather_start_ns);
                    }
                    gather_end_ns = gather_end_ns.max(done.gather_end_ns);
                }
                if gather_start_ns == u64::MAX {
                    gather_start_ns = 0;
                }
                let stats = &table.stats[frame];
                stats.gather_ns.store(gather_ns, Ordering::Relaxed);
                stats
                    .gather_start_ns
                    .store(gather_start_ns, Ordering::Relaxed);
                stats.gather_end_ns.store(gather_end_ns, Ordering::Relaxed);
                stats.wait_ns.store(0, Ordering::Relaxed);
            }
            enqueue(&*table, generation, frame, consumer, &segments)?;
        }
        // Only pinned lanes whose planes are read by async GPU DMA stay held on
        // the Ticket; pageable/external lanes were copied into `staging[frame]`
        // above and drop here to release their slots immediately.
        let mut held_prefetches = Vec::new();
        for (pending, hold) in pendings.into_iter().zip(hold_lane) {
            if hold {
                held_prefetches.push(pending);
            }
        }
        {
            let mut state = self.state.borrow_mut();
            let graph_name = state.intern_graph(graph);
            state.pending_frame = Some(frame);
            state.tickets.push_back(Ticket {
                generation,
                frame,
                graph: graph_name,
                sequence,
                tokens,
                live_tokens,
                rows: total_rows.iter().copied().max().unwrap_or(0),
                launch_ns: 0,
                host_prefetch: true,
                _held_prefetches: held_prefetches,
            });
        }
        Ok(generation)
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use ember_core::engram::{
        Encoding, EngramCatalog, EngramTable, HashGeometry, HashMethod, PlaneRef, RowSource,
        SelectedSpan, TableBuffers,
    };

    pub(in crate::engram_delivery) const HEADS: usize = 6;
    pub(in crate::engram_delivery) const WEIGHT_ROW: usize = 16;
    pub(in crate::engram_delivery) const SCALE_ROW: usize = 4;
    const SOURCE_ROWS: usize = 600;
    const MAX_TOKENS: usize = 32;

    fn test_table(layer: u32, prime_base: u64) -> EngramTable {
        let primes: Vec<u64> = (0..HEADS).map(|h| prime_base + h as u64 * 2).collect();
        let mut offsets = Vec::with_capacity(HEADS);
        let mut acc = 0u64;
        for &p in &primes {
            offsets.push(acc);
            acc += p;
        }
        EngramTable {
            layer,
            rows: SOURCE_ROWS as u64,
            width: WEIGHT_ROW as u32,
            scale_block: (WEIGHT_ROW / SCALE_ROW) as u32,
            encoding: Encoding::Fp8E4m3E8m0,
            weights: PlaneRef {
                offset: 0,
                bytes: (SOURCE_ROWS * WEIGHT_ROW) as u64,
            },
            scales: PlaneRef {
                offset: (SOURCE_ROWS * WEIGHT_ROW) as u64,
                bytes: (SOURCE_ROWS * SCALE_ROW) as u64,
            },
            hash: HashGeometry {
                method: HashMethod::XorModulo,
                orders: vec![2, 2, 3, 3, 4, 4],
                multipliers: vec![1, 3, 7, 11],
                primes,
                offsets,
            },
            buffers: TableBuffers {
                weight_buffer: format!("engram_{layer}_weights"),
                scale_buffer: format!("engram_{layer}_scales"),
                hash_buffer: format!("engram_{layer}_hashes"),
                request_buffer: format!("engram_{layer}_requests"),
                ready_event: format!("engram_{layer}_ready"),
            },
            selected: SelectedSpan {
                rank: 0,
                first_row: 0,
                rows: SOURCE_ROWS as u64,
            },
            global_scale: 0.0,
            row_layout: Default::default(),
            staged: None,
        }
    }

    fn two_table_catalog() -> EngramCatalog {
        EngramCatalog {
            token_map: (0..128).collect(),
            pad_token_id: 2,
            compressed_vocabulary: 128,
            tables: vec![test_table(1, 53), test_table(14, 67)],
        }
    }

    fn synthetic_plane(seed: u8, rows: usize, row_bytes: usize) -> Vec<u8> {
        let mut out = vec![0u8; rows * row_bytes];
        for row in 0..rows {
            for col in 0..row_bytes {
                out[row * row_bytes + col] =
                    seed.wrapping_add(((row * 31 + col * 17 + 7) & 0xff) as u8);
            }
        }
        out
    }

    pub(in crate::engram_delivery) fn gather_reference(
        plane: &[u8],
        row_bytes: usize,
        ids: &[i64],
    ) -> Vec<u8> {
        let mut out = vec![0u8; ids.len() * row_bytes];
        for (dst_row, &id) in ids.iter().enumerate() {
            if id >= 0 {
                let src = id as usize * row_bytes;
                let dst = dst_row * row_bytes;
                out[dst..dst + row_bytes].copy_from_slice(&plane[src..src + row_bytes]);
            }
        }
        out
    }

    /// Build a live two-table `MailboxDelivery` backed by real `prefetch_worker_loop`
    /// threads, `RowSource::ram`, and `pinned_slots` pinned + overflow pageable slots.
    pub(in crate::engram_delivery) fn two_table_worker_delivery(
        pinned_slots: usize,
        max_slots: usize,
    ) -> (MailboxDelivery, EngramCatalog, Vec<Vec<u8>>, Vec<Vec<u8>>) {
        let catalog = two_table_catalog();
        let mut delivery = MailboxDelivery::empty_for_test();
        delivery.catalog = Arc::new(catalog.clone());
        delivery.compiled_hashers = catalog
            .tables
            .iter()
            .map(|t| {
                (
                    t.layer,
                    Arc::new(t.compile_hasher(&catalog).expect("compile hasher")),
                )
            })
            .collect();
        let mut weight_planes = Vec::new();
        let mut scale_planes = Vec::new();
        for (idx, table_desc) in catalog.tables.iter().enumerate() {
            let layer = table_desc.layer;
            let row_capacity = MAX_TOKENS * HEADS;
            let geometry = MailboxGeometry::checked(
                HEADS,
                WEIGHT_ROW,
                SCALE_ROW,
                row_capacity * WEIGHT_ROW,
                row_capacity * SCALE_ROW,
                0x10_0000 + (idx as u64) * 0x10_0000,
                0x20_0000 + (idx as u64) * 0x10_0000,
                0x30_0000 + (idx as u64) * 0x10_0000,
                row_capacity + 1,
            )
            .expect("geometry");
            let weights = synthetic_plane(0x11 + idx as u8 * 0x30, SOURCE_ROWS, WEIGHT_ROW);
            let scales = synthetic_plane(0x81 + idx as u8 * 0x20, SOURCE_ROWS, SCALE_ROW);
            let source = RowSource::ram(
                layer,
                SOURCE_ROWS as u64,
                WEIGHT_ROW as u64,
                SCALE_ROW as u64,
                weights.clone(),
                scales.clone(),
            )
            .expect("ram source");
            weight_planes.push(weights);
            scale_planes.push(scales);

            let staging: [ember_cuda::Pinned; STAGING_FRAMES] = std::array::from_fn(|_| {
                ember_cuda::Pinned::new(geometry.staging_bytes).expect("staging plane")
            });
            let staging_ptrs = Arc::new([
                AtomicUsize::new(staging[0].as_ptr() as usize),
                AtomicUsize::new(staging[1].as_ptr() as usize),
            ]);
            let prefetch_cancel = Arc::new(AtomicU64::new(0));
            let mut prefetch_pool = Vec::with_capacity(max_slots);
            for _ in 0..pinned_slots {
                let plane = ember_cuda::Pinned::new(geometry.staging_bytes).expect("pinned slot");
                prefetch_pool.push(PrefetchBuffer {
                    slot: Arc::new(PrefetchSlot::with_cancel(
                        plane.as_ptr() as usize,
                        Arc::clone(&prefetch_cancel),
                    )),
                    backing: PrefetchBacking::Pinned(plane),
                });
            }
            let (prefetch_sender, prefetch_receiver) = job_channel(PREFETCH_QUEUE_DEPTH);
            let setup = PrefetchWorkerSetup {
                layer,
                geometry,
                prefetch: Vec::new(),
                gather: Arc::clone(&delivery.gather),
                shared: None,
                #[cfg(test)]
                before_gather: None,
            };
            let leak = Arc::clone(&delivery.leak_row_sources);
            let prefetch_worker = std::thread::Builder::new()
                .name(format!("test-packed-engram-{layer}"))
                .spawn(move || prefetch_worker_loop(source, setup, prefetch_receiver, leak))
                .expect("spawn prefetch worker");
            delivery.tables.push(MailboxTable {
                layer,
                geometry,
                ring: 0,
                stream: 0,
                event: 0,
                staging_flag: std::array::from_fn(|_| {
                    ember_cuda::Pinned::new_mapped(4).expect("staging flag")
                }),
                staging_flag_dev: [0; STAGING_FRAMES],
                staging,
                staging_ptrs,
                sender: None,
                worker: None,
                prefetch_sender: Some(prefetch_sender),
                prefetch_worker: Some(prefetch_worker),
                cancel_generation: Arc::new(AtomicU64::new(0)),
                prefetch_cancel,
                error: Arc::new(ErrorSlots::new()),
                stats: Arc::new(std::array::from_fn(|_| Stats::default())),
                ring_consumed: Arc::new(AtomicU64::new(0)),
                prefetch_pool,
                prefetch_max_slots: max_slots,
            });
        }
        (delivery, catalog, weight_planes, scale_planes)
    }

    pub(in crate::engram_delivery) fn reconstruct_segments(
        geometry: &MailboxGeometry,
        total_rows: usize,
        segments: &[ConcatUploadSegment],
    ) -> (Vec<u8>, Vec<u8>) {
        let mut weights = vec![0u8; geometry.weight_bytes(total_rows)];
        let mut scales = vec![0u8; geometry.scale_bytes(total_rows)];
        for seg in segments {
            let wb = geometry.weight_bytes(seg.rows);
            let sb = geometry.scale_bytes(seg.rows);
            let dst_w = geometry.weight_bytes(seg.row_offset);
            let dst_s = geometry.scale_bytes(seg.row_offset);
            let src_w = geometry.weight_bytes(seg.src_row_offset);
            let src_s = geometry.scale_offset + geometry.scale_bytes(seg.src_row_offset);
            // SAFETY: test reconstruction reads live `staging[frame]` or held
            // pinned prefetch planes validated by `complete_prefetch_concat_with`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    seg.src_base.add(src_w),
                    weights.as_mut_ptr().add(dst_w),
                    wb,
                );
                std::ptr::copy_nonoverlapping(
                    seg.src_base.add(src_s),
                    scales.as_mut_ptr().add(dst_s),
                    sb,
                );
            }
        }
        (weights, scales)
    }

    #[test]
    fn packed_hash_windows_matches_per_lane_reference_without_cross_lane_bleed() {
        let (mut delivery, catalog, weight_planes, scale_planes) = two_table_worker_delivery(1, 4);
        // Four lanes with distinct starts (0, 2, 5, 0) and non-zero prefixes
        // that would corrupt subsequent lanes if tokens bled across lane edges.
        let p0: Vec<u32> = vec![10, 11, 12, 13, 14, 15];
        let p1: Vec<u32> = vec![99, 98, 20, 21, 22, 23, 24, 25];
        let p2: Vec<u32> = vec![7, 8, 9, 30, 31, 32, 33, 34, 35, 36, 37];
        let p3: Vec<u32> = vec![40, 41, 42, 43];
        let windows = [
            PackedPromptWindow {
                prompt: &p0,
                start: 0,
                end: 4,
            },
            PackedPromptWindow {
                prompt: &p1,
                start: 2,
                end: 7,
            },
            PackedPromptWindow {
                prompt: &p2,
                start: 5,
                end: 11,
            },
            PackedPromptWindow {
                prompt: &p3,
                start: 0,
                end: 3,
            },
        ];
        let total_tokens: usize = windows.iter().map(|w| w.end - w.start).sum();
        assert_eq!(total_tokens, 18);

        let orig_pinned_ptrs: Vec<usize> = delivery
            .tables
            .iter()
            .map(|t| t.prefetch_pool[0].slot.buffer.load(Ordering::Acquire))
            .collect();
        let orig_staging_ptrs: Vec<usize> = delivery
            .tables
            .iter()
            .map(|t| t.staging[0].as_ptr() as usize)
            .collect();

        let pending = delivery
            .prefetch_packed_prefill_rows_deferred("packed_prefill4x32", 20, &windows)
            .expect("packed prefetch arms")
            .expect("free slot claimed");

        // Up-cast completion from narrower predicted capacity (20) to wider
        // elected graph capacity (32) must succeed and swap pinned planes O(1).
        let mut seen_tables = Vec::new();
        let mut captured = Vec::new();
        delivery
            .complete_prefetch_for_tokens_with(
                "packed_prefill4x32",
                7,
                32,
                pending,
                |table, _gen, frame, _consumer, rows| {
                    let wb = table.geometry.weight_bytes(rows);
                    let sb = table.geometry.scale_bytes(rows);
                    // SAFETY: `table.staging[frame]` owns `geometry.staging_bytes` bytes.
                    let (w, s) = unsafe {
                        let base = table.staging[frame].as_ptr();
                        (
                            std::slice::from_raw_parts(base, wb).to_vec(),
                            std::slice::from_raw_parts(base.add(table.geometry.scale_offset), sb)
                                .to_vec(),
                        )
                    };
                    seen_tables.push((table.layer, table.staging[frame].as_ptr() as usize, rows));
                    captured.push((w, s));
                    Ok(())
                },
            )
            .expect("packed prefetch completes");
        delivery.finish().expect("finish ticket");

        assert_eq!(seen_tables.len(), 2);
        for (idx, table_desc) in catalog.tables.iter().enumerate() {
            assert_eq!(
                seen_tables[idx].1, orig_pinned_ptrs[idx],
                "layer {} must O(1) swap its pinned plane into staging[0]",
                table_desc.layer
            );
            assert_eq!(
                delivery.tables[idx].prefetch_pool[0]
                    .slot
                    .buffer
                    .load(Ordering::Acquire),
                orig_staging_ptrs[idx],
                "layer {} must publish old staging[0] back into prefetch slot 0",
                table_desc.layer
            );
            let mut ref_ids = Vec::new();
            for w in &windows {
                ref_ids.extend_from_slice(
                    &host_prefill_rows(&catalog, table_desc, w.prompt, w.start, w.end)
                        .expect("ref hash"),
                );
            }
            assert_eq!(seen_tables[idx].2, ref_ids.len());
            let want_w = gather_reference(&weight_planes[idx], WEIGHT_ROW, &ref_ids);
            let want_s = gather_reference(&scale_planes[idx], SCALE_ROW, &ref_ids);
            assert_eq!(
                captured[idx].0, want_w,
                "layer {} packed weights must match per-lane reference byte-for-byte",
                table_desc.layer
            );
            assert_eq!(
                captured[idx].1, want_s,
                "layer {} packed scales must match per-lane reference byte-for-byte",
                table_desc.layer
            );
        }
    }

    #[test]
    fn complete_prefetch_concat_preserves_pinned_zero_copy_dma_and_mixed_pageable_layout() {
        // 2 pinned slots + 2 lazy pageable overflow slots across 2 tables.
        let (mut delivery, catalog, weight_planes, scale_planes) = two_table_worker_delivery(2, 6);
        let prompts: [Vec<u32>; 4] = [
            vec![5, 6, 7, 8, 9, 10],
            vec![15, 16, 17, 18, 19, 20, 21],
            vec![25, 26, 27, 28, 29],
            vec![35, 36, 37, 38, 39, 40],
        ];
        let windows = [(0usize, 4usize), (2, 7), (1, 5), (0, 6)];
        let mut pendings = Vec::new();
        for (p, &(start, end)) in prompts.iter().zip(&windows) {
            let pending = delivery
                .prefetch_prefill_rows_deferred(16, end - start, p, start, end)
                .expect("per-lane admission prefetch")
                .expect("free slot");
            assert!(pending.matches_window(start, end, engram_window_fingerprint(p, start, end)));
            assert!(!pending.matches_window(
                start,
                end,
                engram_window_fingerprint(p, start, end) ^ 1
            ));
            pendings.push(pending);
        }
        // Lanes 0 & 1 claimed pinned slots 0 & 1; lanes 2 & 3 spilled to pageable slots 2 & 3.
        let total_tokens: usize = windows.iter().map(|(s, e)| e - s).sum();
        let total_rows = total_tokens * HEADS;
        let mut recorded_flags: Vec<Vec<bool>> = Vec::new();
        let mut reconstructed: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
        delivery
            .complete_prefetch_concat_with(
                "packed_prefill4x32",
                11,
                32,
                pendings,
                |table, _gen, _frame, _consumer, segments| {
                    recorded_flags.push(segments.iter().map(|s| s.direct_pinned).collect());
                    reconstructed.push(reconstruct_segments(&table.geometry, total_rows, segments));
                    Ok(())
                },
            )
            .expect("mixed pinned+pageable concat succeeds");

        // Each table must emit: [pinned lane 0, pinned lane 1, coalesced pageable lanes 2+3].
        for (idx, flags) in recorded_flags.iter().enumerate() {
            assert_eq!(
                flags,
                &vec![true, true, false],
                "table {idx}: 2 direct pinned DMAs + 1 coalesced pageable run"
            );
        }
        // Pinned slots 0..2 stay armed until `finish()` proves GPU DMA finished;
        // pageable slots 2..4 were copied into `staging[frame]` and released immediately!
        for table in &delivery.tables {
            assert!(table.prefetch_pool[0].slot.is_armed(), "pinned slot 0 held");
            assert!(table.prefetch_pool[1].slot.is_armed(), "pinned slot 1 held");
            assert!(
                !table.prefetch_pool[2].slot.is_armed(),
                "pageable slot 2 released immediately"
            );
            assert!(
                !table.prefetch_pool[3].slot.is_armed(),
                "pageable slot 3 released immediately"
            );
        }
        delivery
            .finish()
            .expect("finish releases held pinned slots");
        for table in &delivery.tables {
            for (slot_idx, buf) in table.prefetch_pool.iter().enumerate() {
                assert!(
                    !buf.slot.is_armed(),
                    "layer {} slot {slot_idx} must be free after finish",
                    table.layer
                );
            }
        }
        for (idx, table_desc) in catalog.tables.iter().enumerate() {
            let mut ref_ids = Vec::new();
            for (p, &(start, end)) in prompts.iter().zip(&windows) {
                ref_ids.extend_from_slice(
                    &host_prefill_rows(&catalog, table_desc, p, start, end).expect("ref hash"),
                );
            }
            assert_eq!(
                reconstructed[idx].0,
                gather_reference(&weight_planes[idx], WEIGHT_ROW, &ref_ids)
            );
            assert_eq!(
                reconstructed[idx].1,
                gather_reference(&scale_planes[idx], SCALE_ROW, &ref_ids)
            );
        }

        // Single-lane DP4-EP4 piggyback (`pendings.len() == 1`) takes the O(1) pinned swap.
        let one = delivery
            .prefetch_prefill_rows_deferred(16, 4, &prompts[0], 0, 4)
            .expect("single prefetch")
            .expect("pinned slot");
        let pinned_ptr = delivery.tables[0].prefetch_pool[0]
            .slot
            .buffer
            .load(Ordering::Acquire);
        let mut swapped_ptr = 0usize;
        delivery
            .complete_prefetch_concat_with(
                "packed_prefill4x32",
                12,
                32,
                vec![one],
                |table, _gen, frame, _consumer, segments| {
                    if table.layer == 1 {
                        swapped_ptr = table.staging[frame].as_ptr() as usize;
                    }
                    assert_eq!(segments.len(), 1);
                    Ok(())
                },
            )
            .expect("1-lane concat succeeds");
        assert_eq!(
            swapped_ptr, pinned_ptr,
            "1-lane piggyback must O(1) swap pinned plane"
        );
        delivery.finish().expect("finish 1-lane ticket");
    }

    #[test]
    fn complete_prefetch_concat_releases_all_slots_on_partial_lane_failure() {
        let (mut delivery, _, _, _) = two_table_worker_delivery(2, 4);
        // Manually arm two 2-table pendings; fail lane 1 on layer 1.
        let mut pendings = Vec::new();
        for lane in 0..2usize {
            let generation = (lane + 1) as u64;
            let mut tables = Vec::new();
            for table in &mut delivery.tables {
                let (slot_idx, slot) = table.claim_prefetch_slot(generation).expect("claim slot");
                let failure = (lane == 1 && table.layer == 1)
                    .then(|| Failure::Gather("injected lane 1 layer 1 failure".into()));
                slot.publish(PrearmDone {
                    generation,
                    rows: HEADS,
                    failure,
                    gather_ns: 1,
                    gather_start_ns: 1,
                    gather_end_ns: 2,
                });
                tables.push((table.layer, slot_idx, slot));
            }
            pendings.push(PendingPrefetch {
                generation,
                tokens: 4,
                live_tokens: 1,
                rows: vec![HEADS; delivery.tables.len()],
                tables,
                window: None,
                cp_shard: None,
                consumed_tokens: 0,
                settled: false,
            });
        }
        let err = delivery
            .complete_prefetch_concat_with(
                "packed_prefill4x16",
                1,
                16,
                pendings,
                |_table, _gen, _frame, _consumer, _segs| panic!("failed concat must not enqueue"),
            )
            .expect_err("lane 1 layer 1 failure propagates");
        assert!(format!("{err:#}").contains("Engram layer 1"), "{err:#}");
        for table in &delivery.tables {
            for (slot_idx, buf) in table.prefetch_pool.iter().enumerate() {
                assert!(
                    !buf.slot.is_armed(),
                    "layer {} slot {slot_idx} must be released after concat error",
                    table.layer
                );
            }
        }
    }

    #[test]
    fn packed_lookahead_key_mismatch_and_clear_release_prefetch_slot() {
        let (mut delivery, _, _, _) = two_table_worker_delivery(1, 2);
        let p0 = vec![1u32, 2, 3, 4, 5, 6];
        let p1 = vec![7u32, 8, 9, 10, 11, 12];
        let key_a = PackedLookaheadKey {
            lanes: vec![
                PackedLookaheadLaneKey {
                    slot: 0,
                    generation: 1,
                    start: 0,
                    end: 4,
                    prompt_hash: engram_window_fingerprint(&p0, 0, 4),
                },
                PackedLookaheadLaneKey {
                    slot: 1,
                    generation: 1,
                    start: 2,
                    end: 6,
                    prompt_hash: engram_window_fingerprint(&p1, 2, 6),
                },
            ],
        };
        let windows = [
            PackedPromptWindow {
                prompt: &p0,
                start: 0,
                end: 4,
            },
            PackedPromptWindow {
                prompt: &p1,
                start: 2,
                end: 6,
            },
        ];
        assert!(delivery
            .arm_packed_prefill_lookahead("packed_prefill16", key_a.clone(), 16, &windows)
            .expect("arm cohort A"));
        assert!(delivery.tables[0].prefetch_pool[0].slot.is_armed());
        // Re-arming the exact same key keeps the existing arm without claiming a second slot.
        assert!(delivery
            .arm_packed_prefill_lookahead("packed_prefill16", key_a.clone(), 16, &windows)
            .expect("idempotent re-arm"));
        assert_eq!(delivery.tables[0].prefetch_pool.len(), 1);

        // Changing a single look-back token changes the fingerprint and mismatches the key.
        let mut p1_mut = p1.clone();
        p1_mut[0] = 99;
        assert_ne!(
            engram_window_fingerprint(&p1, 2, 6),
            engram_window_fingerprint(&p1_mut, 2, 6)
        );
        let mut key_b = key_a.clone();
        key_b.lanes[1].prompt_hash = engram_window_fingerprint(&p1_mut, 2, 6);
        assert!(
            delivery
                .select_packed_prefetch([None, None].into_iter(), |pos| key_b.lanes[pos].clone())
                .0
                .is_none(),
            "mismatched key must return None"
        );
        for table in &delivery.tables {
            assert!(
                !table.prefetch_pool[0].slot.is_armed(),
                "mismatched take must immediately release slot 0 on layer {}",
                table.layer
            );
        }

        assert!(delivery
            .arm_packed_prefill_lookahead("packed_prefill16", key_a.clone(), 16, &windows)
            .expect("re-arm after mismatch"));
        assert!(delivery.tables[0].prefetch_pool[0].slot.is_armed());
        assert!(delivery.has_packed_lookahead_for(&key_a));
        delivery.clear_packed_lookahead();
        assert!(!delivery.has_packed_lookahead_for(&key_a));
        assert!(!delivery.tables[0].prefetch_pool[0].slot.is_armed());
    }

    #[test]
    fn single_slot_cohort_lookahead_survives_16_lane_burst_after_releasing_doomed_partial_arms() {
        // Mirror `PREFETCH_POOL_SLOTS = 8` (`4` pinned + `4` pageable): a 16-lane
        // burst saturates all 8 slots on lanes 0..8, leaving lanes 8..16 unarmed.
        // Dropping the doomed partial per-lane arms frees pinned slot 0 so ONE
        // single-slot cohort gather covers all 16 lanes and completes via O(1)
        // pinned swap (100% hit rate instead of 0% stitch overflow).
        let (mut delivery, catalog, weight_planes, scale_planes) = two_table_worker_delivery(4, 8);
        let prompts: Vec<Vec<u32>> = (0..16u32)
            .map(|lane| vec![10 + lane * 4, 11 + lane * 4, 12 + lane * 4, 13 + lane * 4])
            .collect();

        // Simulate admission prearming saturating all 8 pool slots on lanes 0..8.
        let mut partial_arms = Vec::new();
        for prompt in prompts.iter().take(8) {
            let p = delivery
                .prefetch_prefill_rows_deferred(2, 2, prompt, 0, 2)
                .expect("admission arm")
                .expect("slot 0..8 available");
            partial_arms.push(p);
        }
        // Pool is now 100% full: lane 8 cannot arm a 9th slot.
        assert!(delivery
            .prefetch_prefill_rows_deferred(2, 2, &prompts[8], 0, 2)
            .expect("saturated pool returns Ok(None)")
            .is_none());

        // Release doomed partial per-lane arms (mirroring `prearm_packed_cohort_engram`),
        // then arm ONE 16-lane cohort gather into a single pinned slot.
        drop(partial_arms);
        let key = PackedLookaheadKey {
            lanes: (0..16usize)
                .map(|lane| PackedLookaheadLaneKey {
                    slot: lane as i64,
                    generation: 1,
                    start: 0,
                    end: 2,
                    prompt_hash: engram_window_fingerprint(&prompts[lane], 0, 2),
                })
                .collect(),
        };
        let windows: Vec<PackedPromptWindow<'_>> = (0..16usize)
            .map(|lane| PackedPromptWindow {
                prompt: &prompts[lane],
                start: 0,
                end: 2,
            })
            .collect();
        assert!(delivery
            .arm_packed_prefill_lookahead(
                "terminal_packed_prefill16x2_32",
                key.clone(),
                32,
                &windows
            )
            .expect("single-slot 16-lane cohort arm"));
        assert!(delivery.has_packed_lookahead_for(&key));
        // Only slot 0 (pinned) is armed across all tables; slots 1..8 stay free!
        for table in &delivery.tables {
            assert!(table.prefetch_pool[0].slot.is_armed());
            for s in 1..table.prefetch_pool.len() {
                assert!(!table.prefetch_pool[s].slot.is_armed());
            }
        }

        // Phase 2 `select_packed_prefetch` hits exact cohort `(Some(pending), false)`
        // and completes byte-exact for all 16 lanes!
        let (cohort_pending, stitch) =
            delivery.select_packed_prefetch([None; 16].into_iter(), |pos| key.lanes[pos].clone());
        assert!(!stitch);
        let pending = cohort_pending.expect("16-lane cohort lookahead must hit");
        let mut staged = Vec::new();
        delivery
            .complete_prefetch_for_tokens_with(
                "terminal_packed_prefill16x2_32",
                1,
                32,
                pending,
                |table, _gen, frame, _consumer, rows| {
                    assert_eq!(rows, 32 * HEADS);
                    let seg = ConcatUploadSegment {
                        row_offset: 0,
                        rows,
                        src_base: table.staging[frame].as_ptr(),
                        src_row_offset: 0,
                        direct_pinned: false,
                    };
                    staged.push(reconstruct_segments(&table.geometry, rows, &[seg]));
                    Ok(())
                },
            )
            .expect("complete 16-lane cohort");
        delivery.finish().expect("finish 16-lane cohort");
        for (t_idx, table_desc) in catalog.tables.iter().enumerate() {
            let mut want_ids = Vec::with_capacity(32 * HEADS);
            for prompt in &prompts {
                want_ids.extend(
                    host_prefill_rows(&catalog, table_desc, prompt, 0, 2).expect("ref hash"),
                );
            }
            assert_eq!(
                staged[t_idx].0,
                gather_reference(&weight_planes[t_idx], WEIGHT_ROW, &want_ids)
            );
            assert_eq!(
                staged[t_idx].1,
                gather_reference(&scale_planes[t_idx], SCALE_ROW, &want_ids)
            );
        }
    }

    #[test]
    fn select_packed_prefetch_refuses_cp_sharded_gathers_for_packed_stitching() {
        let prompt: Vec<u32> = (0..16).collect();
        let (start, end) = (0usize, 16usize);
        let key = PackedLookaheadLaneKey {
            slot: 0,
            generation: 1,
            start,
            end,
            prompt_hash: engram_window_fingerprint(&prompt, start, end),
        };
        let cp_ctx = crate::engram_delivery::CpEngramContext {
            rank: 0,
            world_size: 4,
            contract: ember_core::CpPrefillContract::new(4096, &[4], true).unwrap(),
        };
        let cp_plan = crate::engram_delivery::CpShardPlan::resolve(
            cp_ctx,
            "cp4_prefill4096",
            4096,
            end - start,
        )
        .expect("CP shard plan");
        let cp_pending = PendingPrefetch::for_window_test(4096, end - start, &prompt, start, end)
            .with_cp_shard_for_test(Some(cp_plan));
        let mut delivery = MailboxDelivery::empty_for_test();

        let (arm, stitch) =
            delivery.select_packed_prefetch([Some(&cp_pending)].into_iter(), |_| key.clone());
        assert!(arm.is_none());
        assert!(
            !stitch,
            "a CP-sharded pending gather must not be stitched into a packed-prefill launch"
        );

        // A non-CP pending with the exact same window still stitches normally.
        let full_pending = PendingPrefetch::for_window_test(4096, end - start, &prompt, start, end);
        let (arm, stitch) =
            delivery.select_packed_prefetch([Some(&full_pending)].into_iter(), |_| key.clone());
        assert!(arm.is_none());
        assert!(stitch);
    }

    #[test]
    fn packed_prefetch_selection_hashes_only_remaining_candidates_in_lane_order() {
        let keys = [3, 7].map(|slot| PackedLookaheadLaneKey {
            slot,
            generation: 5,
            start: 0,
            end: 4,
            prompt_hash: slot as u64,
        });
        let pending = |key: &PackedLookaheadLaneKey| PendingPrefetch {
            generation: 1,
            tokens: 4,
            live_tokens: 4,
            rows: vec![],
            tables: vec![],
            window: Some((key.start, key.end, key.prompt_hash)),
            cp_shard: None,
            consumed_tokens: 0,
            settled: false,
        };
        let (a, b) = (pending(&keys[0]), pending(&keys[1]));
        let run = |cohort: Option<&[PackedLookaheadLaneKey]>,
                   gathers: [Option<&PendingPrefetch>; 2]| {
            let mut delivery = MailboxDelivery::empty_for_test();
            delivery.packed_lookahead = cohort.map(|lanes| ArmedPackedPrefetch {
                key: PackedLookaheadKey {
                    lanes: lanes.to_vec(),
                },
                pending: pending(&keys[0]),
            });
            let mut scans = 0;
            let (arm, stitch) = delivery.select_packed_prefetch(gathers.into_iter(), |pos| {
                assert_eq!(pos, scans);
                scans += 1;
                keys[pos].clone()
            });
            (arm.is_some(), stitch, scans)
        };
        assert_eq!(run(None, [None, None]), (false, false, 0));
        assert_eq!(run(None, [Some(&a), None]), (false, false, 1));
        assert_eq!(run(None, [Some(&b), Some(&a)]), (false, false, 1));
        assert_eq!(run(None, [Some(&a), Some(&b)]), (false, true, 2));
        assert_eq!(run(Some(&keys), [Some(&a), Some(&b)]), (true, false, 2));
        assert_eq!(run(Some(&keys[..1]), [None, None]), (false, false, 0));
        let reversed = [keys[1].clone(), keys[0].clone()];
        assert_eq!(run(Some(&reversed), [None, None]), (false, false, 1));
        assert_eq!(run(Some(&reversed), [Some(&a), Some(&b)]), (false, true, 2));
    }

    #[test]
    fn engram_window_fingerprint_is_sensitive_to_every_position_and_window_bounds() {
        for &len in &[1usize, 2, 7, 8, 9, 15, 16, 17, 64, 4096] {
            let prompt: Vec<u32> = (0..len + 16)
                .map(|i| (i as u32).wrapping_mul(2654435761) % 129_280)
                .collect();
            let start = 8usize;
            let end = start + len;
            let base = engram_window_fingerprint(&prompt, start, end);
            assert_eq!(base, engram_window_fingerprint(&prompt, start, end));

            // Tokens outside `[start - 3, end)` must not alter the fingerprint.
            let mut outside = prompt.clone();
            outside[0] ^= 0x1234_5678;
            outside[start - 4] ^= 1;
            outside[end] ^= 0x55AA_33CC;
            assert_eq!(engram_window_fingerprint(&outside, start, end), base);

            // Flipping lookback, first, middle, or last token inside `[start - 3, end)` must change it.
            for idx in [start - 3, start, start + len / 2, end - 1] {
                let mut mutated = prompt.clone();
                mutated[idx] ^= 1;
                assert_ne!(
                    engram_window_fingerprint(&mutated, start, end),
                    base,
                    "len={len} idx={idx}"
                );
            }
            if len > 1 {
                assert_ne!(engram_window_fingerprint(&prompt, start, end - 1), base);
            }
            assert_ne!(engram_window_fingerprint(&prompt, start + 1, end + 1), base);
        }
    }
}
