//! Zero-re-gather prefix sub-range slicing for deferred host Engram prefetches
//! (`PendingPrefetch`, `Refs #2516, #2479`).
//!
//! Engram hashing uses a strictly causal 3-token look-back (`hash.rs:order4_history`),
//! so every token position `p` in a gathered non-CP window `[orig_start..orig_end)`
//! produces the exact same `heads` compact rows at `(p - orig_start) * heads`
//! whether hashed inside `[orig_start..orig_end)` or independently as a sub-chunk
//! `[sub_start..sub_end)`.
//!
//! Previously, splitting a pre-armed `4,096`-token chunk into `coexec_prefill{512,1024,2048}`
//! sub-chunks discarded the already-gathered `[0..4096)` pinned host buffer on every
//! wave (`5.5x` host DRAM gather amplification across `8x 512`-token sub-chunks and
//! `0%` lookahead hit rate on `HeteroMain` coexec waves).
//!
//! This module lets a single non-CP `PendingPrefetch` serve every contiguous prefix
//! sub-slice `[orig_start + consumed .. sub_end)` via direct-offset zero-copy GPU DMA
//! (`enqueue_segments_frame_copy` with `src_row_offset = consumed * heads`) while
//! keeping its `PrefetchSlot` pinned and settled across sub-chunks, then cleanly
//! uploads the final tail `[orig_start + consumed .. orig_end)` and releases the slot
//! via `Ticket._held_prefetches` (or immediately on pageable/external copies).

use super::packed::{enqueue_segments_frame_copy, ConcatUploadSegment};
use super::*;

/// How an existing [`PendingPrefetch`] relates to a requested prompt window
/// `[start..end)` under `expected_cp_shard`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PrearmedSubsliceMatch {
    /// `[start..end)` matches the exact remaining unconsumed window
    /// `[orig_start + consumed .. orig_end)` (full window if `consumed == 0`,
    /// or the final tail if `consumed > 0`). Completing it exhausts and releases
    /// the prefetch slot.
    ExactRemaining,
    /// `[start..end)` is a strict contiguous prefix `[orig_start + consumed .. end)`
    /// with `end < orig_end` inside a non-CP gathered buffer. Completing it
    /// uploads `slice_tokens = end - start` rows from `src_row_offset` and keeps
    /// the buffer held for the remaining `[end .. orig_end)`.
    Prefix { slice_tokens: usize },
}

impl PendingPrefetch {
    /// Whether one or more prefix sub-slices have already been uploaded out of
    /// this prefetch buffer.
    #[inline]
    pub(crate) fn has_consumed_prefix(&self) -> bool {
        self.consumed_tokens > 0
    }

    /// Packed-token capacity originally armed for this prefetch.
    #[inline]
    pub(crate) fn tokens_capacity(&self) -> usize {
        self.tokens
    }

    /// Number of unconsumed live tokens still available in this prefetch buffer.
    #[inline]
    pub(crate) fn remaining_live_tokens(&self) -> usize {
        self.live_tokens.saturating_sub(self.consumed_tokens)
    }

    #[cfg(test)]
    pub(crate) fn with_consumed_tokens_for_test(mut self, consumed_tokens: usize) -> Self {
        self.consumed_tokens = consumed_tokens;
        self
    }

    /// Remaining unconsumed prompt range `(start, end)` if this prefetch carries
    /// an exact single-lane prompt window.
    #[inline]
    pub(crate) fn remaining_window(&self) -> Option<(usize, usize)> {
        let (orig_start, orig_end, _) = self.window?;
        let cur_start = orig_start.checked_add(self.consumed_tokens)?;
        (cur_start < orig_end).then_some((cur_start, orig_end))
    }

    /// Classify whether this single-lane deferred prefetch can serve the prompt
    /// slice `ids[start..end]` under `expected_cp_shard` without re-gathering.
    ///
    /// Fails closed (`None`) on any fingerprint mismatch, CP-shard mismatch,
    /// non-contiguous start offset (`start != orig_start + consumed_tokens`),
    /// empty/out-of-bounds range, or CP-sharded prefix split.
    pub(crate) fn matches_subslice(
        &self,
        ids: &[u32],
        start: usize,
        end: usize,
        expected_cp_shard: Option<CpShardPlan>,
    ) -> Option<PrearmedSubsliceMatch> {
        if self.cp_shard != expected_cp_shard || start >= end || end > ids.len() {
            return None;
        }
        let (orig_start, orig_end, orig_fp) = self.window?;
        if orig_end > ids.len() || orig_start >= orig_end {
            return None;
        }
        let cur_start = orig_start.checked_add(self.consumed_tokens)?;
        if start != cur_start || end > orig_end {
            return None;
        }
        let slice_tokens = end - start;
        if slice_tokens > self.remaining_live_tokens() {
            return None;
        }
        if engram_window_fingerprint(ids, orig_start, orig_end) != orig_fp {
            return None;
        }
        if end == orig_end {
            Some(PrearmedSubsliceMatch::ExactRemaining)
        } else if self.cp_shard.is_none() {
            Some(PrearmedSubsliceMatch::Prefix { slice_tokens })
        } else {
            // Zig-Zag CP shard buffers do not lay out contiguous full-window
            // prefixes; fail closed rather than slicing a CP shard buffer.
            None
        }
    }
}

impl MailboxDelivery {
    /// Wait once for all tables of `pending` to finish gathering while keeping
    /// `state.armed` held (`wait_hold`). Subsequent slices on the same
    /// `PendingPrefetch` observe `pending.settled == true` and skip all locks.
    fn ensure_pending_settled(&self, pending: &mut PendingPrefetch) -> Result<Vec<PrearmDone>> {
        let mut completed = Vec::with_capacity(self.tables.len());
        if pending.settled {
            return Ok(completed);
        }
        for (index, table) in self.tables.iter().enumerate() {
            let (_, _, slot) = &pending.tables[index];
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
            if done.rows != pending.rows[index] {
                bail!(
                    "Engram layer {} prefetch gathered {} row(s); expected {}",
                    table.layer,
                    done.rows,
                    pending.rows[index]
                );
            }
            completed.push(done);
        }
        pending.settled = true;
        Ok(completed)
    }

    /// Upload a strict prefix sub-slice (`slice_tokens` starting at
    /// `pending.consumed_tokens`) from an already-gathered non-CP
    /// [`PendingPrefetch`] without consuming or abandoning the prefetch slot.
    ///
    /// On success, advances `pending.consumed_tokens += slice_tokens` so
    /// subsequent sub-chunks (or the final remaining tail) reuse the exact same
    /// host buffer with zero re-gather. The caller MUST keep `pending` alive
    /// until after the launched graph's [`EngramTicketGuard`] finishes or aborts.
    pub(crate) fn complete_prefetch_prefix_slice(
        &mut self,
        s: &Session,
        graph: &str,
        sequence: i64,
        tokens: usize,
        pending: &mut PendingPrefetch,
        slice_tokens: usize,
    ) -> Result<u32> {
        self.complete_prefetch_prefix_slice_with(
            graph,
            sequence,
            tokens,
            pending,
            slice_tokens,
            |table, _generation, _frame, consumer, segments| {
                let transfer = CudaFrameTransfer {
                    cuda: &s.cuda,
                    stream: table.stream,
                    event: table.event,
                    layer: table.layer,
                    sm_copy: None,
                    staging_dev: None,
                };
                enqueue_segments_frame_copy(&transfer, None, consumer, &table.geometry, segments)
            },
        )
    }

    pub(super) fn complete_prefetch_prefix_slice_with(
        &mut self,
        graph: &str,
        sequence: i64,
        tokens: usize,
        pending: &mut PendingPrefetch,
        slice_tokens: usize,
        mut enqueue: impl FnMut(
            &MailboxTable,
            u32,
            usize,
            Option<u64>,
            &[ConcatUploadSegment],
        ) -> Result<()>,
    ) -> Result<u32> {
        if pending.cp_shard.is_some() {
            bail!("Engram prefix sub-slice does not support CP-sharded prefetch buffers");
        }
        let rem_live = pending.remaining_live_tokens();
        if slice_tokens == 0 || slice_tokens >= rem_live {
            bail!(
                "Engram prefix sub-slice requested {slice_tokens} token(s) from {rem_live} \
                 remaining live token(s); must be strictly partial"
            );
        }
        if slice_tokens > tokens {
            bail!(
                "Engram prefix sub-slice names {slice_tokens} live token(s) for a \
                 {tokens}-token launch"
            );
        }
        let expected_cp_shard = self.cp_shard_for_launch(graph, tokens, slice_tokens);
        if expected_cp_shard.is_some() {
            bail!(
                "Engram prefix sub-slice refused CP-sharded target graph {graph} \
                 ({expected_cp_shard:?})"
            );
        }
        pending.validate_tables(&self.tables)?;
        let mut src_offsets = Vec::with_capacity(self.tables.len());
        let mut slice_rows = Vec::with_capacity(self.tables.len());
        for (index, table) in self.tables.iter().enumerate() {
            table
                .geometry
                .rows_for_tokens(tokens)
                .with_context(|| format!("Engram layer {} sub-slice launch", table.layer))?;
            let src_off = table
                .geometry
                .rows_for_tokens(pending.consumed_tokens)
                .with_context(|| format!("Engram layer {} sub-slice offset", table.layer))?;
            let rows = table
                .geometry
                .rows_for_tokens(slice_tokens)
                .with_context(|| format!("Engram layer {} sub-slice rows", table.layer))?;
            let end_row = src_off
                .checked_add(rows)
                .ok_or_else(|| anyhow::anyhow!("Engram sub-slice row overflow"))?;
            if end_row > pending.rows[index] {
                bail!(
                    "Engram layer {} sub-slice [{src_off}..{end_row}) exceeds gathered {} row(s)",
                    table.layer,
                    pending.rows[index]
                );
            }
            src_offsets.push(src_off);
            slice_rows.push(rows);
        }

        let completed = self.ensure_pending_settled(pending)?;
        let (generation, frame, consumer) = self.next_staging_frame()?;
        for index in 0..self.tables.len() {
            let (_, slot_index, slot) = &pending.tables[index];
            let src_row_offset = src_offsets[index];
            let rows = slice_rows[index];
            let table = &mut self.tables[index];
            table.error.clear(frame);
            if table.worker.as_ref().is_some_and(JoinHandle::is_finished) {
                bail!(
                    "Engram layer {} mailbox worker exited; refusing to launch a graph whose \
                     rows no worker can deliver",
                    table.layer
                );
            }
            let segment = match &table.prefetch_pool[*slot_index].backing {
                PrefetchBacking::Pinned(plane) => ConcatUploadSegment {
                    row_offset: 0,
                    rows,
                    src_base: plane.as_ptr(),
                    src_row_offset,
                    #[cfg(test)]
                    direct_pinned: true,
                },
                PrefetchBacking::Pageable(_) => {
                    copy_prefetch_slice_to_staging(table, slot, frame, src_row_offset, 0, rows);
                    ConcatUploadSegment {
                        row_offset: 0,
                        rows,
                        src_base: table.staging[frame].as_ptr(),
                        src_row_offset: 0,
                        #[cfg(test)]
                        direct_pinned: false,
                    }
                }
                #[cfg(all(test, not(feature = "cuda")))]
                PrefetchBacking::External => {
                    copy_prefetch_slice_to_staging(table, slot, frame, src_row_offset, 0, rows);
                    ConcatUploadSegment {
                        row_offset: 0,
                        rows,
                        src_base: table.staging[frame].as_ptr(),
                        src_row_offset: 0,
                        #[cfg(test)]
                        direct_pinned: false,
                    }
                }
            };
            if trace_engram_enabled() {
                let stats = &table.stats[frame];
                if let Some(done) = completed.get(index) {
                    stats.gather_ns.store(done.gather_ns, Ordering::Relaxed);
                    stats
                        .gather_start_ns
                        .store(done.gather_start_ns, Ordering::Relaxed);
                    stats
                        .gather_end_ns
                        .store(done.gather_end_ns, Ordering::Relaxed);
                } else {
                    stats.gather_ns.store(0, Ordering::Relaxed);
                    stats.gather_start_ns.store(0, Ordering::Relaxed);
                    stats.gather_end_ns.store(0, Ordering::Relaxed);
                }
                stats.wait_ns.store(0, Ordering::Relaxed);
            }
            enqueue(&*table, generation, frame, consumer, &[segment])?;
        }

        pending.consumed_tokens = pending.consumed_tokens.saturating_add(slice_tokens);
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
                live_tokens: slice_tokens,
                rows: slice_rows.iter().copied().max().unwrap_or(0),
                launch_ns: 0,
                host_prefetch: true,
                _held_prefetches: Vec::new(),
            });
        }
        Ok(generation)
    }

    /// Complete the final unconsumed tail (`pending.consumed_tokens > 0`) of a
    /// previously prefix-sliced [`PendingPrefetch`], uploading from
    /// `src_row_offset = pending.consumed_tokens * heads` and releasing the
    /// slot cleanly via `Ticket._held_prefetches` (pinned) or immediately
    /// (pageable/external).
    pub(super) fn complete_prefetch_tail(
        &mut self,
        s: &Session,
        graph: &str,
        sequence: i64,
        tokens: usize,
        pending: PendingPrefetch,
    ) -> Result<u32> {
        self.complete_prefetch_tail_with(
            graph,
            sequence,
            tokens,
            pending,
            |table, _generation, _frame, consumer, segments| {
                let transfer = CudaFrameTransfer {
                    cuda: &s.cuda,
                    stream: table.stream,
                    event: table.event,
                    layer: table.layer,
                    sm_copy: None,
                    staging_dev: None,
                };
                enqueue_segments_frame_copy(&transfer, None, consumer, &table.geometry, segments)
            },
        )
    }

    pub(super) fn complete_prefetch_tail_with(
        &mut self,
        graph: &str,
        sequence: i64,
        tokens: usize,
        mut pending: PendingPrefetch,
        mut enqueue: impl FnMut(
            &MailboxTable,
            u32,
            usize,
            Option<u64>,
            &[ConcatUploadSegment],
        ) -> Result<()>,
    ) -> Result<u32> {
        if pending.cp_shard.is_some() {
            bail!("Engram tail sub-slice does not support CP-sharded prefetch buffers");
        }
        let live_tokens = pending.remaining_live_tokens();
        if live_tokens == 0 || live_tokens > tokens {
            bail!(
                "Engram prefetch tail names {live_tokens} live token(s) for a {tokens}-token launch"
            );
        }
        let expected_cp_shard = self.cp_shard_for_launch(graph, tokens, live_tokens);
        if expected_cp_shard.is_some() {
            bail!(
                "Engram prefetch tail refused CP-sharded target graph {graph} \
                 ({expected_cp_shard:?})"
            );
        }
        pending.validate_tables(&self.tables)?;
        let mut src_offsets = Vec::with_capacity(self.tables.len());
        let mut tail_rows = Vec::with_capacity(self.tables.len());
        for (index, table) in self.tables.iter().enumerate() {
            table
                .geometry
                .rows_for_tokens(tokens)
                .with_context(|| format!("Engram layer {} tail prefetch launch", table.layer))?;
            let src_off = table
                .geometry
                .rows_for_tokens(pending.consumed_tokens)
                .with_context(|| format!("Engram layer {} tail prefetch offset", table.layer))?;
            let rows = table
                .geometry
                .rows_for_tokens(live_tokens)
                .with_context(|| format!("Engram layer {} tail prefetch rows", table.layer))?;
            let end_row = src_off
                .checked_add(rows)
                .ok_or_else(|| anyhow::anyhow!("Engram tail prefetch row overflow"))?;
            if end_row != pending.rows[index] {
                bail!(
                    "Engram layer {} tail prefetch [{src_off}..{end_row}) does not match \
                     gathered {} row(s)",
                    table.layer,
                    pending.rows[index]
                );
            }
            src_offsets.push(src_off);
            tail_rows.push(rows);
        }

        let completed = self.ensure_pending_settled(&mut pending)?;
        let (generation, frame, consumer) = self.next_staging_frame()?;
        let mut hold_pending = false;
        for index in 0..self.tables.len() {
            let (_, slot_index, slot) = &pending.tables[index];
            let src_row_offset = src_offsets[index];
            let rows = tail_rows[index];
            let table = &mut self.tables[index];
            table.error.clear(frame);
            if table.worker.as_ref().is_some_and(JoinHandle::is_finished) {
                bail!(
                    "Engram layer {} mailbox worker exited; refusing to launch a graph whose \
                     rows no worker can deliver",
                    table.layer
                );
            }
            let segment = match &table.prefetch_pool[*slot_index].backing {
                PrefetchBacking::Pinned(plane) => {
                    hold_pending = true;
                    ConcatUploadSegment {
                        row_offset: 0,
                        rows,
                        src_base: plane.as_ptr(),
                        src_row_offset,
                        #[cfg(test)]
                        direct_pinned: true,
                    }
                }
                PrefetchBacking::Pageable(_) => {
                    copy_prefetch_slice_to_staging(table, slot, frame, src_row_offset, 0, rows);
                    ConcatUploadSegment {
                        row_offset: 0,
                        rows,
                        src_base: table.staging[frame].as_ptr(),
                        src_row_offset: 0,
                        #[cfg(test)]
                        direct_pinned: false,
                    }
                }
                #[cfg(all(test, not(feature = "cuda")))]
                PrefetchBacking::External => {
                    copy_prefetch_slice_to_staging(table, slot, frame, src_row_offset, 0, rows);
                    ConcatUploadSegment {
                        row_offset: 0,
                        rows,
                        src_base: table.staging[frame].as_ptr(),
                        src_row_offset: 0,
                        #[cfg(test)]
                        direct_pinned: false,
                    }
                }
            };
            if trace_engram_enabled() {
                let stats = &table.stats[frame];
                if let Some(done) = completed.get(index) {
                    stats.gather_ns.store(done.gather_ns, Ordering::Relaxed);
                    stats
                        .gather_start_ns
                        .store(done.gather_start_ns, Ordering::Relaxed);
                    stats
                        .gather_end_ns
                        .store(done.gather_end_ns, Ordering::Relaxed);
                } else {
                    stats.gather_ns.store(0, Ordering::Relaxed);
                    stats.gather_start_ns.store(0, Ordering::Relaxed);
                    stats.gather_end_ns.store(0, Ordering::Relaxed);
                }
                stats.wait_ns.store(0, Ordering::Relaxed);
            }
            enqueue(&*table, generation, frame, consumer, &[segment])?;
        }

        let mut held_prefetches = Vec::new();
        if hold_pending {
            held_prefetches.push(pending);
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
                rows: tail_rows.iter().copied().max().unwrap_or(0),
                launch_ns: 0,
                host_prefetch: true,
                _held_prefetches: held_prefetches,
            });
        }
        Ok(generation)
    }
}

#[cfg(test)]
mod tests {
    use super::super::packed::tests::{
        gather_reference, reconstruct_segments, two_table_worker_delivery, HEADS, SCALE_ROW,
        WEIGHT_ROW,
    };
    use super::*;

    #[test]
    fn ensure_pending_settled_retries_after_partial_table_failure() {
        let (delivery, ..) = two_table_worker_delivery(2, 2);
        let generation = 41u64;
        let rows: Vec<usize> = delivery
            .tables
            .iter()
            .map(|table| table.geometry.rows_for_tokens(4).expect("4 tokens"))
            .collect();
        let tables: Vec<(u32, usize, Arc<PrefetchSlot>)> = delivery
            .tables
            .iter()
            .enumerate()
            .map(|(index, table)| {
                let slot = Arc::clone(&table.prefetch_pool[0].slot);
                assert!(slot.arm(generation));
                slot.publish(PrearmDone {
                    generation,
                    rows: rows[index],
                    failure: (index == 1).then(|| Failure::Gather("injected".into())),
                    gather_ns: 10 + index as u64,
                    gather_start_ns: 100,
                    gather_end_ns: 200,
                });
                (table.layer, 0usize, slot)
            })
            .collect();
        let mut pending = PendingPrefetch {
            generation,
            tokens: 4,
            live_tokens: 4,
            rows,
            tables,
            window: Some((0, 4, 0)),
            cp_shard: None,
            consumed_tokens: 0,
            settled: false,
        };

        let first = delivery
            .ensure_pending_settled(&mut pending)
            .expect_err("table 1 reports a gather failure");
        assert!(first.to_string().contains("injected"), "{first}");
        assert!(!pending.settled);

        // Retrying must report the same failure immediately, not lose
        // table 0's already-consumed completion and wait out the mailbox
        // timeout on a table that has already finished.
        let second = delivery
            .ensure_pending_settled(&mut pending)
            .expect_err("retry reports the same table 1 failure");
        assert!(second.to_string().contains("injected"), "{second}");
    }

    #[test]
    fn single_gather_serves_multi_subchunk_prefix_chain_and_final_tail_byte_exact_for_pinned_and_pageable(
    ) {
        // Test BOTH direct zero-copy pinned DMA (slot 0) AND pageable overflow
        // copy (slot 1, after slot 0 is occupied), verifying byte-for-byte parity
        // across 4 sub-chunks [0..4), [4..10), [10..13), [13..20) out of ONE gather!
        for use_pageable in [false, true] {
            let pinned_slots = usize::from(!use_pageable);
            let (mut delivery, catalog, weight_planes, scale_planes) =
                two_table_worker_delivery(pinned_slots, 4);
            let prompt: Vec<u32> = (10..34u32).collect();
            let orig_start = 2usize;
            let orig_end = 22usize; // 20 live tokens

            // ONE deferred host gather for the full [2..22) chunk.
            let mut pending = delivery
                .prefetch_prefill_rows_deferred(
                    32,
                    orig_end - orig_start,
                    &prompt,
                    orig_start,
                    orig_end,
                )
                .expect("deferred gather arms")
                .expect("free prefetch slot");
            assert_eq!(pending.remaining_window(), Some((2, 22)));
            assert_eq!(pending.remaining_live_tokens(), 20);

            // Slice schedule: 4 + 6 + 3 prefix slices, then final 7-token tail.
            let prefix_slices = [(2usize, 6usize, 8usize), (6, 12, 8), (12, 15, 8)];
            for &(sub_start, sub_end, graph_cap) in &prefix_slices {
                let slice_tokens = sub_end - sub_start;
                assert_eq!(
                    pending.matches_subslice(&prompt, sub_start, sub_end, None),
                    Some(PrearmedSubsliceMatch::Prefix { slice_tokens })
                );
                let mut reconstructed = Vec::new();
                let mut direct_flags = Vec::new();
                delivery
                    .complete_prefetch_prefix_slice_with(
                        "coexec_prefill8",
                        sub_start as i64,
                        graph_cap,
                        &mut pending,
                        slice_tokens,
                        |table, _gen, _frame, _consumer, segments| {
                            assert_eq!(segments.len(), 1);
                            direct_flags.push(segments[0].direct_pinned);
                            reconstructed.push(reconstruct_segments(
                                &table.geometry,
                                slice_tokens * HEADS,
                                segments,
                            ));
                            Ok(())
                        },
                    )
                    .expect("prefix sub-slice upload succeeds");
                delivery.finish().expect("finish prefix sub-slice");

                assert_eq!(
                    direct_flags,
                    vec![!use_pageable; catalog.tables.len()],
                    "pinned backing must use zero-copy direct DMA; pageable copies to staging"
                );
                // Slot must stay held across every non-final sub-chunk so no
                // competing gather overwrites the remaining rows.
                for table in &delivery.tables {
                    assert!(
                        table.prefetch_pool[0].slot.is_armed(),
                        "slot 0 must stay held until final tail completes"
                    );
                }
                assert!(pending.settled);
                assert_eq!(pending.remaining_window(), Some((sub_end, orig_end)));
                // Byte-exact parity vs independent single-window hash & gather!
                for (t_idx, table_desc) in catalog.tables.iter().enumerate() {
                    let ref_ids =
                        host_prefill_rows(&catalog, table_desc, &prompt, sub_start, sub_end)
                            .expect("ref slice hash");
                    let want_w = gather_reference(&weight_planes[t_idx], WEIGHT_ROW, &ref_ids);
                    let want_s = gather_reference(&scale_planes[t_idx], SCALE_ROW, &ref_ids);
                    assert_eq!(
                        reconstructed[t_idx].0, want_w,
                        "use_pageable={use_pageable} layer={} [{sub_start}..{sub_end}) weights mismatch",
                        table_desc.layer
                    );
                    assert_eq!(
                        reconstructed[t_idx].1, want_s,
                        "use_pageable={use_pageable} layer={} [{sub_start}..{sub_end}) scales mismatch",
                        table_desc.layer
                    );
                }
            }

            // Final tail [15..22) = 7 tokens -> matches ExactRemaining and releases slot!
            assert_eq!(
                pending.matches_subslice(&prompt, 15, 22, None),
                Some(PrearmedSubsliceMatch::ExactRemaining)
            );
            // `matches_window` (used by packed_prefill concat) stays fail-closed once sliced.
            assert!(!pending.matches_window(15, 22, engram_window_fingerprint(&prompt, 15, 22)));
            let mut tail_reconstructed = Vec::new();
            let mut tail_direct = Vec::new();
            delivery
                .complete_prefetch_tail_with(
                    "terminal_prefill8",
                    99,
                    8,
                    pending,
                    |table, _gen, _frame, _consumer, segments| {
                        assert_eq!(segments.len(), 1);
                        tail_direct.push(segments[0].direct_pinned);
                        tail_reconstructed.push(reconstruct_segments(
                            &table.geometry,
                            7 * HEADS,
                            segments,
                        ));
                        Ok(())
                    },
                )
                .expect("final tail upload succeeds");
            assert_eq!(tail_direct, vec![!use_pageable; catalog.tables.len()]);
            if !use_pageable {
                // Pinned tail stays held on Ticket until `finish()` proves DMA finished!
                for table in &delivery.tables {
                    assert!(table.prefetch_pool[0].slot.is_armed());
                }
            } else {
                // Pageable tail was copied into staging[frame] and released immediately!
                for table in &delivery.tables {
                    assert!(!table.prefetch_pool[0].slot.is_armed());
                }
            }
            delivery.finish().expect("finish final tail");
            for table in &delivery.tables {
                assert!(
                    !table.prefetch_pool[0].slot.is_armed(),
                    "slot 0 must be released after final tail finishes"
                );
            }
            for (t_idx, table_desc) in catalog.tables.iter().enumerate() {
                let ref_ids = host_prefill_rows(&catalog, table_desc, &prompt, 15, 22)
                    .expect("ref tail hash");
                let want_w = gather_reference(&weight_planes[t_idx], WEIGHT_ROW, &ref_ids);
                let want_s = gather_reference(&scale_planes[t_idx], SCALE_ROW, &ref_ids);
                assert_eq!(tail_reconstructed[t_idx].0, want_w);
                assert_eq!(tail_reconstructed[t_idx].1, want_s);
            }
        }
    }

    #[test]
    fn subslice_fails_closed_on_cp_shard_fingerprint_drift_noncontiguous_offset_and_abandon() {
        let (mut delivery, _, _, _) = two_table_worker_delivery(1, 2);
        let prompt: Vec<u32> = (10..34u32).collect();
        let mut pending = delivery
            .prefetch_prefill_rows_deferred(32, 16, &prompt, 0, 16)
            .expect("deferred gather")
            .expect("free slot");

        // Non-contiguous start offset `[4..8)` before `[0..4)` is consumed -> None.
        assert_eq!(pending.matches_subslice(&prompt, 4, 8, None), None);
        // Overshooting end `[0..20)` -> None.
        assert_eq!(pending.matches_subslice(&prompt, 0, 20, None), None);
        // Mutated prompt token -> fingerprint mismatch -> None.
        let mut mutated = prompt.clone();
        mutated[10] ^= 1;
        assert_eq!(pending.matches_subslice(&mutated, 0, 4, None), None);

        // CP-sharded prefetch NEVER allows prefix slicing (fails closed).
        let cp_ctx = CpEngramContext {
            rank: 0,
            world_size: 4,
            contract: ember_core::CpPrefillContract::new(4096, &[4], true).unwrap(),
        };
        let cp_plan = CpShardPlan::resolve(cp_ctx, "cp4_prefill4096", 4096, 16).unwrap();
        let cp_pending = PendingPrefetch::for_window_test(4096, 16, &prompt, 0, 16)
            .with_cp_shard_for_test(Some(cp_plan));
        assert_eq!(
            cp_pending.matches_subslice(&prompt, 0, 8, Some(cp_plan)),
            None,
            "CP-sharded prefetch must fail closed on prefix slice"
        );
        assert_eq!(
            cp_pending.matches_subslice(&prompt, 0, 16, Some(cp_plan)),
            Some(PrearmedSubsliceMatch::ExactRemaining)
        );

        // Consuming one prefix slice then abandoning `pending` mid-chain releases the slot cleanly.
        delivery
            .complete_prefetch_prefix_slice_with(
                "coexec_prefill8",
                1,
                8,
                &mut pending,
                4,
                |_, _, _, _, _| Ok(()),
            )
            .expect("slice 1");
        delivery.finish().expect("finish slice 1");
        assert!(delivery.tables[0].prefetch_pool[0].slot.is_armed());
        drop(pending);
        for table in &delivery.tables {
            assert!(
                !table.prefetch_pool[0].slot.is_armed(),
                "dropping partially-consumed PendingPrefetch must release slot cleanly"
            );
        }
    }
}
