//! Zig-Zag shard-only Engram gather and direct-offset upload for context-parallel
//! prefill (`cp{2,4}_prefill{T}`, `coexec_cp2_prefill{T}`, `cp4_terminal_prefill{T}`, and `-no-mtp` twins).
//!
//! In DP4-EP4 context-parallel prefill (`deepseek41/decoder.py`, `engram.py`),
//! each rank's `PreparedEngram` runs `_lookup` (`COMPACT=True`, strictly
//! per-token `local_row = t * 24 + head`, zero cross-token reads) on unsharded
//! 24-head `SpanLocal` compact planes and immediately discards 75% (`CP4`) or
//! 50% (`CP2`) of the rows via `torch.index_select(local, 0, row_shard_indices)`
//! where `row_shard_indices = cat(shard_rows_a, shard_rows_b)`.
//!
//! Gathering and uploading only each rank's disjoint `[half_a, half_b]` token
//! slices directly to their exact device offsets in `engram_<layer>_{weights,scales}`:
//! - Cuts CPU hashing and random DRAM gathers by **4×** (`CP4`) / **2×** (`CP2`),
//!   with all ranks gathering disjoint shards in parallel (`CoalesceHint::RankDistinct`,
//!   eliminating `SharedEngramGather` cross-rank serialization and 3× WC memcpy).
//! - Cuts fleet PCIe HtoD traffic by **4×** (`830.5 MiB -> 207.6 MiB` per
//!   `cp4_prefill16384` step), freeing shared PCIe Gen4 bandwidth for `DcpAllToAll`
//!   and EP4 collectives.
//! - Requires zero package re-export, zero new flags/env vars, and produces
//!   bit-for-bit identical Engram inputs on every selected shard row.

use std::sync::atomic::Ordering;
use std::sync::Arc;

use anyhow::{bail, Context, Result};

use super::packed::ConcatUploadSegment;
use super::{
    engram_window_fingerprint, CoalesceHint, FrameTransfer, Job, JobIds, MailboxDelivery,
    MailboxGeometry, PackedPromptWindow, PendingPrefetch, PrefetchJob, PrefetchSlot,
};
use crate::rank_group::cp_prefill::ZigZagShardPlan;

/// Canonical unsharded DSV4.1 Engram head count required by
/// `PreparedEngram(row_shard_indices=...)` (`deepseek41/engram.py:395`).
pub(super) const CANONICAL_ENGRAM_HEADS: usize = 24;

/// Rank and signed `ParallelismContract` context enabling CP shard-only Engram
/// delivery when all tables are unsharded canonical 24-head `SpanLocal`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CpEngramContext {
    pub(crate) rank: usize,
    pub(crate) world_size: usize,
    pub(crate) contract: ember_core::CpPrefillContract,
}

/// One contiguous chunk-relative token slice `[token_start .. token_start + token_len)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CpShardSpan {
    pub(crate) token_start: usize,
    pub(crate) token_len: usize,
}

/// Validated per-rank Zig-Zag token slices for one CP prefill launch.
///
/// Adjacent halves (e.g., `CP4` rank 3 `[6144..10240)` or `CP2` cp_rank 1
/// `[2048..6144)` under Zig-Zag) coalesce into a single contiguous span.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CpShardPlan {
    pub(crate) cp_group: usize,
    pub(crate) cp_rank: usize,
    pub(crate) capacity: usize,
    pub(crate) live_tokens: usize,
    count: u8,
    spans: [CpShardSpan; 2],
}

/// Compact row slices `(row_offset, row_len)` inside `setup.ring` for the
/// captured-mailbox fallback of a sharded CP launch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct CpRowSpans {
    count: u8,
    spans: [(usize, usize); 2],
}

impl CpRowSpans {
    #[inline]
    pub(super) fn spans(&self) -> &[(usize, usize)] {
        &self.spans[..usize::from(self.count)]
    }

    #[inline]
    pub(super) fn total_rows(&self) -> usize {
        self.spans().iter().map(|&(_, len)| len).sum()
    }
}

impl CpShardPlan {
    /// Resolve the rank-local Zig-Zag Engram shard plan for `(graph, tokens, live_tokens)`.
    ///
    /// Fails closed (`None`) unless `graph` is a signed CP prefill (encoder, co-exec CP2, or terminal)
    /// graph whose capacity matches `tokens`, fits `ctx.contract`, and divides
    /// cleanly across `ctx.world_size`.
    #[must_use]
    pub(crate) fn resolve(
        ctx: CpEngramContext,
        graph: &str,
        tokens: usize,
        live_tokens: usize,
    ) -> Option<Self> {
        let (cp_group, capacity) = crate::prefill_policy::cp_prefill_spec(graph)?;
        if capacity == 0
            || capacity != tokens
            || live_tokens > capacity
            || capacity > ctx.contract.max_tokens
            || !ctx.contract.supports_group(cp_group)
            || ctx.world_size < cp_group
            || !ctx.world_size.is_multiple_of(cp_group)
            || ctx.rank >= ctx.world_size
        {
            return None;
        }
        let cp_rank = ctx.rank % cp_group;
        let zz = ZigZagShardPlan::compute(capacity, cp_group, cp_rank, ctx.contract.zigzag)?;

        let a_start = zz.half_a_start.min(live_tokens);
        let a_end = zz.half_a_end.min(live_tokens);
        let a_len = a_end.saturating_sub(a_start);

        let b_start = zz.half_b_start.min(live_tokens);
        let b_end = zz.half_b_end.min(live_tokens);
        let b_len = b_end.saturating_sub(b_start);

        let empty = CpShardSpan {
            token_start: 0,
            token_len: 0,
        };
        let (count, spans) = match (a_len > 0, b_len > 0) {
            (false, false) => (0, [empty, empty]),
            (true, false) => (
                1,
                [
                    CpShardSpan {
                        token_start: a_start,
                        token_len: a_len,
                    },
                    empty,
                ],
            ),
            (false, true) => (
                1,
                [
                    CpShardSpan {
                        token_start: b_start,
                        token_len: b_len,
                    },
                    empty,
                ],
            ),
            (true, true) if a_end == b_start => (
                1,
                [
                    CpShardSpan {
                        token_start: a_start,
                        token_len: a_len + b_len,
                    },
                    empty,
                ],
            ),
            (true, true) => (
                2,
                [
                    CpShardSpan {
                        token_start: a_start,
                        token_len: a_len,
                    },
                    CpShardSpan {
                        token_start: b_start,
                        token_len: b_len,
                    },
                ],
            ),
        };
        Some(Self {
            cp_group,
            cp_rank,
            capacity,
            live_tokens,
            count,
            spans,
        })
    }

    #[inline]
    pub(crate) fn spans(&self) -> &[CpShardSpan] {
        &self.spans[..usize::from(self.count)]
    }

    #[inline]
    pub(crate) fn total_tokens(&self) -> usize {
        self.spans().iter().map(|s| s.token_len).sum()
    }

    pub(super) fn row_spans(&self, heads: usize) -> Result<CpRowSpans> {
        let mut out = [(0usize, 0usize); 2];
        for (dst, span) in out.iter_mut().zip(self.spans()) {
            let row_start = span
                .token_start
                .checked_mul(heads)
                .ok_or_else(|| anyhow::anyhow!("CP Engram shard row offset overflow"))?;
            let row_len = span
                .token_len
                .checked_mul(heads)
                .ok_or_else(|| anyhow::anyhow!("CP Engram shard row count overflow"))?;
            *dst = (row_start, row_len);
        }
        Ok(CpRowSpans {
            count: self.count,
            spans: out,
        })
    }

    /// Build 0..=2 contiguous [`ConcatUploadSegment`] entries mapping packed
    /// shard rows starting at offset 0 in `src_base` directly onto their exact
    /// device compact-plane row offsets.
    pub(super) fn upload_segments(
        &self,
        geometry: &MailboxGeometry,
        src_base: *const u8,
    ) -> Result<(usize, [ConcatUploadSegment; 2])> {
        let mut segments = std::array::from_fn(|_| ConcatUploadSegment {
            row_offset: 0,
            rows: 0,
            src_base,
            src_row_offset: 0,
            #[cfg(test)]
            direct_pinned: false,
        });
        let mut src_row_offset = 0usize;
        let mut n = 0usize;
        for span in self.spans() {
            let dst_row_offset = span
                .token_start
                .checked_mul(geometry.heads)
                .ok_or_else(|| anyhow::anyhow!("CP Engram destination row offset overflow"))?;
            let seg_rows = span
                .token_len
                .checked_mul(geometry.heads)
                .ok_or_else(|| anyhow::anyhow!("CP Engram segment row count overflow"))?;
            let dst_end = dst_row_offset
                .checked_add(seg_rows)
                .ok_or_else(|| anyhow::anyhow!("CP Engram destination row end overflow"))?;
            let src_end = src_row_offset
                .checked_add(seg_rows)
                .ok_or_else(|| anyhow::anyhow!("CP Engram source row end overflow"))?;
            if dst_end > geometry.row_capacity || src_end > geometry.row_capacity {
                bail!(
                    "CP Engram shard segment dst={}..{} src={}..{} exceeds row capacity {}",
                    dst_row_offset,
                    dst_end,
                    src_row_offset,
                    src_end,
                    geometry.row_capacity
                );
            }
            segments[n] = ConcatUploadSegment {
                row_offset: dst_row_offset,
                rows: seg_rows,
                src_base,
                src_row_offset,
                #[cfg(test)]
                direct_pinned: false,
            };
            src_row_offset = src_end;
            n += 1;
        }
        Ok((n, segments))
    }
}

/// Enqueue direct-offset HtoD uploads for a Zig-Zag CP shard frame.
#[allow(clippy::too_many_arguments)]
pub(super) fn enqueue_cp_shard_frame_copy(
    transfer: &impl FrameTransfer,
    staging_flag: u64,
    generation: u32,
    consumer: Option<u64>,
    geometry: &MailboxGeometry,
    staging: *const u8,
    plan: &CpShardPlan,
    staged: bool,
) -> Result<()> {
    let (count, segments) = plan.upload_segments(geometry, staging)?;
    let staged_wait = staged.then_some((staging_flag, generation));
    super::packed::enqueue_segments_frame_copy(
        transfer,
        staged_wait,
        consumer,
        geometry,
        &segments[..count],
    )
}

/// Derive the rank's CP Engram shard context from the installed rank world and
/// signed catalog. Returns `None` (fail-closed) unless every table is an
/// unsharded canonical 24-head `SpanLocal` table and the world has a valid
/// `cp_prefill` contract for `rank < world_size`.
pub(super) fn resolve_cp_context(
    world: Option<&crate::rank_group::RankWorld>,
    rank: usize,
    catalog: &ember_core::engram::EngramCatalog,
) -> Option<CpEngramContext> {
    let world = world?;
    let world_size = world.degree();
    let contract = world.parallelism().cp_prefill?;
    if world_size <= 1 || rank >= world_size || catalog.tables.is_empty() {
        return None;
    }
    let all_unsharded_canonical = catalog.tables.iter().all(|table| {
        matches!(
            table.row_layout,
            ember_core::engram::EngramRowLayout::SpanLocal
        ) && !table.is_compact()
            && table.staged_heads() == CANONICAL_ENGRAM_HEADS
    });
    all_unsharded_canonical.then_some(CpEngramContext {
        rank,
        world_size,
        contract,
    })
}

impl MailboxDelivery {
    /// Resolve the rank-local Zig-Zag CP Engram shard plan for
    /// `(graph, tokens, live_tokens)`, or `None` for non-CP graphs / worlds.
    #[must_use]
    pub(crate) fn cp_shard_for_launch(
        &self,
        graph: &str,
        tokens: usize,
        live_tokens: usize,
    ) -> Option<CpShardPlan> {
        self.cp_context
            .and_then(|ctx| CpShardPlan::resolve(ctx, graph, tokens, live_tokens))
    }

    /// Build per-table [`JobIds`] payloads for only this rank's Zig-Zag CP
    /// shard spans inside `prompt[start..]`, preserving exact 3-token look-back
    /// on both `half_a` and `half_b` via `prepare_packed_prefill_job_ids`.
    pub(super) fn prepare_cp_shard_job_ids(
        &mut self,
        prompt: &[u32],
        start: usize,
        plan: &CpShardPlan,
        expected_rows: &[usize],
    ) -> Result<Vec<JobIds>> {
        let shard_tokens = plan.total_tokens();
        if shard_tokens == 0 {
            return Ok((0..self.tables.len())
                .map(|_| JobIds::Ready(Vec::new()))
                .collect());
        }
        let mut windows = [
            PackedPromptWindow {
                prompt,
                start: 0,
                end: 0,
            },
            PackedPromptWindow {
                prompt,
                start: 0,
                end: 0,
            },
        ];
        let mut n = 0usize;
        for span in plan.spans() {
            let s = start
                .checked_add(span.token_start)
                .ok_or_else(|| anyhow::anyhow!("CP Engram shard window start overflow"))?;
            let e = s
                .checked_add(span.token_len)
                .ok_or_else(|| anyhow::anyhow!("CP Engram shard window end overflow"))?;
            if e > prompt.len() {
                bail!(
                    "CP Engram shard window {s}..{e} exceeds prompt length {}",
                    prompt.len()
                );
            }
            windows[n] = PackedPromptWindow {
                prompt,
                start: s,
                end: e,
            };
            n += 1;
        }
        self.prepare_packed_prefill_job_ids(shard_tokens, &windows[..n], expected_rows)
    }

    /// Graph-aware deferred host prefetch for a single-lane prefill rung.
    ///
    /// When `graph` resolves to a signed Zig-Zag CP shard plan on this rank
    /// (`cp{2,4}_prefill{T}[-no-mtp]`), hashes and gathers ONLY this rank's
    /// disjoint `[half_a, half_b]` token spans in parallel
    /// (`CoalesceHint::RankDistinct`) and stamps `PendingPrefetch::cp_shard`
    /// so completion uploads directly to each shard's device offset (4× less
    /// CPU work and PCIe HtoD on CP4; 2× on CP2). All other graphs gather the
    /// full live prefix identically to [`Self::prefetch_prefill_rows_deferred`].
    pub(crate) fn prefetch_prefill_rows_deferred_for_graph(
        &mut self,
        graph: &str,
        tokens: usize,
        live_tokens: usize,
        prompt: &[u32],
        start: usize,
        end: usize,
    ) -> Result<Option<PendingPrefetch>> {
        if tokens == 0 || self.catalog.token_map.is_empty() {
            return Ok(None);
        }
        if start >= end || end > prompt.len() || live_tokens != end - start {
            bail!(
                "Engram lookahead window {start}..{end} of {} token(s) does not name \
                 {live_tokens} live token(s)",
                prompt.len()
            );
        }
        if live_tokens > tokens {
            bail!(
                "Engram lookahead names {live_tokens} live token(s) but only {tokens} packed \
                 position(s) exist"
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
        let cp_shard = self.cp_shard_for_launch(graph, tokens, live_tokens);
        let mut generation = self.prefetch_generation.wrapping_add(1);
        if generation == 0 {
            generation = 1;
        }
        self.prefetch_generation = generation;
        // Validate every table before claiming a slot: a failure after the
        // first arm would otherwise leave it held with no pending to abandon it.
        let mut expected_rows = Vec::with_capacity(self.tables.len());
        for table in &self.tables {
            table
                .geometry
                .rows_for_tokens(tokens)
                .with_context(|| format!("Engram layer {} lookahead launch", table.layer))?;
            let live_rows = table
                .geometry
                .rows_for_tokens(live_tokens)
                .with_context(|| format!("Engram layer {} lookahead live prefix", table.layer))?;
            let gather_rows = if let Some(plan) = cp_shard {
                plan.total_tokens()
                    .checked_mul(table.geometry.heads)
                    .ok_or_else(|| anyhow::anyhow!("CP Engram lookahead row count overflow"))?
            } else {
                live_rows
            };
            expected_rows.push(gather_rows);
        }
        let jobs = if let Some(plan) = cp_shard {
            self.prepare_cp_shard_job_ids(prompt, start, &plan, &expected_rows)?
        } else {
            self.prepare_prefill_job_ids(live_tokens, prompt, start, end, &expected_rows)?
        };
        let coalesce = if cp_shard.is_some() {
            CoalesceHint::RankDistinct
        } else {
            CoalesceHint::Auto
        };
        let mut tables: Vec<(u32, usize, Arc<PrefetchSlot>)> =
            Vec::with_capacity(self.tables.len());
        let mut rows: Vec<usize> = Vec::with_capacity(self.tables.len());
        for (table, &gather_rows) in self.tables.iter_mut().zip(&expected_rows) {
            let Some((slot_idx, slot)) = table.claim_prefetch_slot(generation) else {
                for (_, _, armed) in &tables {
                    armed.abandon(generation);
                }
                return Ok(None);
            };
            tables.push((table.layer, slot_idx, slot));
            rows.push(gather_rows);
        }
        for (((table, (_, _, slot)), gather_rows), ids) in
            self.tables.iter().zip(&tables).zip(&rows).zip(jobs)
        {
            let sender = table.prefetch_sender.as_ref().or(table.sender.as_ref());
            let sent = sender.is_some_and(|sender| {
                sender
                    .send(Job {
                        sequence: 0,
                        rows: *gather_rows,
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
            window: Some((start, end, engram_window_fingerprint(prompt, start, end))),
            cp_shard,
            consumed_tokens: 0,
            settled: false,
        }))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
    use std::sync::Arc;
    use std::time::Duration;

    use ember_core::engram::{
        Encoding, EngramCatalog, EngramRowLayout, EngramTable, HashGeometry, HashMethod, PlaneRef,
        RowSource, SelectedSpan, TableBuffers,
    };

    use super::*;
    use crate::engram_delivery::{
        gather_workers_for_rows, job_channel, prefetch_worker_loop, process_job_with_state,
        CoalesceHint, EngramGatherCounters, ErrorSlots, Job, JobIds, MailboxDelivery, MailboxTable,
        PrefetchBacking, PrefetchBuffer, PrefetchSlot, PrefetchWorkerSetup, Stats, WaitPredictor,
        WorkerSetup, PREFETCH_QUEUE_DEPTH, STAGING_FRAMES,
    };

    fn cp_shard_test_delivery(
        catalog: EngramCatalog,
        geometry: MailboxGeometry,
        cp_context: Option<CpEngramContext>,
        source: RowSource,
    ) -> MailboxDelivery {
        let mut delivery = MailboxDelivery::empty_for_test();
        delivery.cp_context = cp_context;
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
        let layer = catalog.tables[0].layer;
        let staging: [ember_cuda::Pinned; STAGING_FRAMES] = std::array::from_fn(|_| {
            ember_cuda::Pinned::new(geometry.staging_bytes).expect("staging plane")
        });
        let staging_ptrs = Arc::new([
            AtomicUsize::new(staging[0].as_ptr() as usize),
            AtomicUsize::new(staging[1].as_ptr() as usize),
        ]);
        let prefetch_cancel = Arc::new(AtomicU64::new(0));
        let prefetch_plane =
            ember_cuda::Pinned::new(geometry.staging_bytes).expect("pinned prefetch slot");
        let prefetch_pool = vec![PrefetchBuffer {
            slot: Arc::new(PrefetchSlot::with_cancel(
                prefetch_plane.as_ptr() as usize,
                Arc::clone(&prefetch_cancel),
            )),
            backing: PrefetchBacking::Pinned(prefetch_plane),
        }];
        let (prefetch_sender, prefetch_receiver) = job_channel(PREFETCH_QUEUE_DEPTH);
        let setup = PrefetchWorkerSetup {
            layer,
            geometry,
            prefetch: Vec::new(),
            gather: Arc::clone(&delivery.gather),
            shared: None,
            before_gather: None,
        };
        let leak = Arc::clone(&delivery.leak_row_sources);
        let prefetch_worker = std::thread::Builder::new()
            .name(format!("test-cp-shard-engram-{layer}"))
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
            prefetch_max_slots: 2,
        });
        delivery
    }

    fn cp_contract(
        max_tokens: usize,
        groups: &[usize],
        zigzag: bool,
    ) -> ember_core::CpPrefillContract {
        ember_core::CpPrefillContract::new(max_tokens, groups, zigzag).expect("valid CP contract")
    }

    #[test]
    fn cp4_and_cp2_zigzag_shards_disjointly_partition_full_and_partial_chunks() {
        let contract = cp_contract(16_384, &[2, 4], true);
        // 1. Full cp4_prefill16384: each rank takes exact 4,096 tokens; rank 3 coalesces.
        for (graph, cap) in [
            ("cp4_prefill4096", 4096usize),
            ("cp4_prefill8192", 8192),
            ("cp4_prefill16384", 16_384),
            ("cp4_prefill16384-no-mtp", 16_384),
            ("cp4_terminal_prefill2048", 2048),
            ("cp4_terminal_prefill4096-no-mtp", 4096),
        ] {
            let mut covered = BTreeSet::new();
            for rank in 0..4 {
                let ctx = CpEngramContext {
                    rank,
                    world_size: 4,
                    contract,
                };
                let plan = CpShardPlan::resolve(ctx, graph, cap, cap).expect("CP4 shard plan");
                assert_eq!(plan.total_tokens(), cap / 4, "{graph} rank {rank}");
                if rank == 3 {
                    assert_eq!(
                        plan.spans().len(),
                        1,
                        "{graph} rank 3 adjacent Zig-Zag halves must coalesce"
                    );
                } else {
                    assert_eq!(plan.spans().len(), 2, "{graph} rank {rank}");
                }
                for span in plan.spans() {
                    for tok in span.token_start..span.token_start + span.token_len {
                        assert!(covered.insert(tok), "duplicate token {tok} on {graph}");
                    }
                }
            }
            assert_eq!(covered.len(), cap);
            assert_eq!(*covered.first().unwrap(), 0);
            assert_eq!(*covered.last().unwrap(), cap - 1);
        }

        // 2. Full cp2_prefill8192 across pairs {0,1} and {2,3}: each rank takes 50%.
        for pair in 0..2 {
            let mut covered = BTreeSet::new();
            for offset in 0..2 {
                let rank = pair * 2 + offset;
                let ctx = CpEngramContext {
                    rank,
                    world_size: 4,
                    contract,
                };
                let plan = CpShardPlan::resolve(ctx, "cp2_prefill8192", 8192, 8192)
                    .expect("CP2 shard plan");
                assert_eq!(plan.total_tokens(), 4096);
                assert_eq!(plan.spans().len(), if offset == 1 { 1 } else { 2 });
                for span in plan.spans() {
                    for tok in span.token_start..span.token_start + span.token_len {
                        assert!(covered.insert(tok));
                    }
                }
            }
            assert_eq!(covered.len(), 8192);
        }

        // 3. Partial live_tokens (0, 2048, and 15_156 on cp4_prefill16384).
        for live in [0usize, 2048, 8192, 15_156] {
            let mut covered = BTreeSet::new();
            for rank in 0..4 {
                let ctx = CpEngramContext {
                    rank,
                    world_size: 4,
                    contract,
                };
                let plan = CpShardPlan::resolve(ctx, "cp4_prefill16384", 16_384, live)
                    .expect("partial CP4 plan");
                for span in plan.spans() {
                    for tok in span.token_start..span.token_start + span.token_len {
                        assert!(covered.insert(tok), "duplicate partial token {tok}");
                    }
                }
            }
            assert_eq!(covered.len(), live);
            if live > 0 {
                assert_eq!(*covered.first().unwrap(), 0);
                assert_eq!(*covered.last().unwrap(), live - 1);
            }
        }
    }

    #[test]
    fn cp4_terminal_shards_clip_at_the_last_live_token_not_the_padded_end() {
        let contract = cp_contract(4096, &[4], true);
        let live = 1537;
        for rank in 0..4 {
            let ctx = CpEngramContext {
                rank,
                world_size: 4,
                contract,
            };
            let terminal = CpShardPlan::resolve(ctx, "cp4_terminal_prefill2048", 2048, live)
                .expect("partial terminal shard");
            assert_eq!(
                Some(terminal),
                CpShardPlan::resolve(ctx, "cp4_prefill2048", 2048, live)
            );
            // Rank 1 owns the back half [1536, 1792), of which only the
            // sampling token is live. Rank 0's back half is entirely padding.
            if rank == 1 {
                assert_eq!(
                    terminal.spans()[1],
                    CpShardSpan {
                        token_start: 1536,
                        token_len: 1
                    }
                );
            } else if rank == 0 {
                assert_eq!(terminal.total_tokens(), 256);
            }
        }
    }

    #[test]
    fn coexec_cp2_shards_match_ordinary_cp2_on_either_pair() {
        let contract = cp_contract(2048, &[2], true);
        for rank in 0..4 {
            let ctx = CpEngramContext {
                rank,
                world_size: 4,
                contract,
            };
            for live in [0, 129, 1537, 2048] {
                let expected = CpShardPlan::resolve(ctx, "cp2_prefill2048", 2048, live).unwrap();
                for name in ["coexec_cp2_prefill2048", "coexec_cp2_prefill2048-no-mtp"] {
                    assert_eq!(CpShardPlan::resolve(ctx, name, 2048, live), Some(expected));
                }
            }
        }
    }

    #[test]
    fn cp_shard_resolve_fails_closed_on_non_cp_or_mismatched_contract() {
        let contract = cp_contract(8192, &[4], true);
        let ctx = CpEngramContext {
            rank: 0,
            world_size: 4,
            contract,
        };
        for non_cp in [
            "prefill4096",
            "narrow-prefill4096",
            "coexec_prefill2048",
            "decode1",
            "packed-verify-b64-w6-p96",
        ] {
            assert!(CpShardPlan::resolve(ctx, non_cp, 4096, 4096).is_none());
        }
        // Group 2 not declared in contract -> None.
        assert!(CpShardPlan::resolve(ctx, "cp2_prefill4096", 4096, 4096).is_none());
        assert!(CpShardPlan::resolve(ctx, "coexec_cp2_prefill4096", 4096, 4096).is_none());
        // Capacity above contract.max_tokens -> None.
        assert!(CpShardPlan::resolve(ctx, "cp4_prefill16384", 16_384, 16_384).is_none());
        // Packed tokens mismatch -> None.
        assert!(CpShardPlan::resolve(ctx, "cp4_prefill8192", 4096, 4096).is_none());
        // live_tokens > capacity -> None.
        assert!(CpShardPlan::resolve(ctx, "cp4_prefill8192", 8192, 8193).is_none());
        // Out-of-range rank -> None.
        let bad_rank = CpEngramContext { rank: 4, ..ctx };
        assert!(CpShardPlan::resolve(bad_rank, "cp4_prefill8192", 8192, 8192).is_none());
    }

    struct SimDeviceTransfer {
        weight_base: u64,
        scale_base: u64,
        weight_plane: std::cell::RefCell<Vec<u8>>,
        scale_plane: std::cell::RefCell<Vec<u8>>,
        uploaded_weight_bytes: std::cell::Cell<usize>,
        uploaded_scale_bytes: std::cell::Cell<usize>,
        upload_calls: std::cell::Cell<usize>,
        waited_staging: std::cell::Cell<Option<(u64, u32)>>,
        ready_recorded: std::cell::Cell<bool>,
    }

    impl SimDeviceTransfer {
        fn new(weight_base: u64, scale_base: u64, weight_bytes: usize, scale_bytes: usize) -> Self {
            Self {
                weight_base,
                scale_base,
                weight_plane: std::cell::RefCell::new(vec![0xEE; weight_bytes]),
                scale_plane: std::cell::RefCell::new(vec![0xDD; scale_bytes]),
                uploaded_weight_bytes: std::cell::Cell::new(0),
                uploaded_scale_bytes: std::cell::Cell::new(0),
                upload_calls: std::cell::Cell::new(0),
                waited_staging: std::cell::Cell::new(None),
                ready_recorded: std::cell::Cell::new(false),
            }
        }
    }

    impl FrameTransfer for SimDeviceTransfer {
        fn wait_consumer(&self, _event: u64) -> Result<()> {
            Ok(())
        }
        fn wait_staging(&self, addr: u64, generation: u32) -> Result<()> {
            self.waited_staging.set(Some((addr, generation)));
            Ok(())
        }
        fn upload(&self, dst: u64, src: *const u8, bytes: usize, what: &'static str) -> Result<()> {
            // SAFETY: test staging buffer is valid for `bytes` contiguous bytes.
            let src_slice = unsafe { std::slice::from_raw_parts(src, bytes) };
            if what == "weight" {
                let off = (dst - self.weight_base) as usize;
                self.weight_plane.borrow_mut()[off..off + bytes].copy_from_slice(src_slice);
                self.uploaded_weight_bytes
                    .set(self.uploaded_weight_bytes.get() + bytes);
            } else {
                let off = (dst - self.scale_base) as usize;
                self.scale_plane.borrow_mut()[off..off + bytes].copy_from_slice(src_slice);
                self.uploaded_scale_bytes
                    .set(self.uploaded_scale_bytes.get() + bytes);
            }
            self.upload_calls.set(self.upload_calls.get() + 1);
            Ok(())
        }
        fn record_ready(&self) -> Result<()> {
            self.ready_recorded.set(true);
            Ok(())
        }
    }

    fn make_24head_catalog_and_source(
        table_rows: usize,
        w_row: usize,
        s_row: usize,
    ) -> (EngramCatalog, RowSource) {
        let w_bytes = table_rows * w_row;
        let s_bytes = table_rows * s_row;
        let mut wbuf = vec![0u8; w_bytes];
        for (i, b) in wbuf.iter_mut().enumerate() {
            *b = ((i.wrapping_mul(31) ^ (i >> 5)) & 0xff) as u8;
        }
        let mut sbuf = vec![0u8; s_bytes];
        for (i, b) in sbuf.iter_mut().enumerate() {
            *b = (((i.wrapping_mul(17) + 1) % 250) + 1) as u8;
        }
        let src =
            RowSource::ram(1, table_rows as u64, w_row as u64, s_row as u64, wbuf, sbuf).unwrap();

        let primes: Vec<u64> = (0..CANONICAL_ENGRAM_HEADS)
            .map(|h| (table_rows / CANONICAL_ENGRAM_HEADS - (h % 3)) as u64)
            .collect();
        let mut offsets = Vec::with_capacity(CANONICAL_ENGRAM_HEADS);
        let mut acc = 0u64;
        for &p in &primes {
            offsets.push(acc);
            acc += p;
        }
        assert!(acc as usize <= table_rows);
        let orders: Vec<u32> = (0..8)
            .map(|_| 2)
            .chain((0..8).map(|_| 3))
            .chain((0..8).map(|_| 4))
            .collect();
        let catalog = EngramCatalog {
            token_map: (0..256).map(|t| t * 3 + 1).collect(),
            pad_token_id: 0,
            compressed_vocabulary: 1024,
            tables: vec![EngramTable {
                layer: 1,
                rows: table_rows as u64,
                width: w_row as u32,
                scale_block: (w_row / s_row) as u32,
                encoding: Encoding::Fp8E4m3E8m0,
                weights: PlaneRef {
                    offset: 0,
                    bytes: w_bytes as u64,
                },
                scales: PlaneRef {
                    offset: w_bytes as u64,
                    bytes: s_bytes as u64,
                },
                hash: HashGeometry {
                    method: HashMethod::XorModulo,
                    orders,
                    multipliers: vec![1, 3, 5, 7],
                    primes,
                    offsets,
                },
                buffers: TableBuffers {
                    weight_buffer: "engram_1_weights".to_string(),
                    scale_buffer: "engram_1_scales".to_string(),
                    hash_buffer: "engram_1_hashes".to_string(),
                    request_buffer: "engram_1_requests".to_string(),
                    ready_event: "engram_1_ready".to_string(),
                },
                selected: SelectedSpan {
                    rank: 0,
                    first_row: 0,
                    rows: table_rows as u64,
                },
                global_scale: 0.0,
                row_layout: EngramRowLayout::SpanLocal,
                staged: None,
            }],
        };
        (catalog, src)
    }

    #[test]
    fn cp4_shard_deferred_and_captured_ring_match_full_reference_bit_exact_at_4x_less_bytes() {
        const CAP: usize = 64;
        const HEADS: usize = CANONICAL_ENGRAM_HEADS;
        const W_ROW: usize = 16;
        const S_ROW: usize = 4;
        const TABLE_ROWS: usize = 1024;
        const WEIGHT_VA: u64 = 0x1000_0000;
        const SCALE_VA: u64 = 0x2000_0000;

        let (catalog, mut ref_src) = make_24head_catalog_and_source(TABLE_ROWS, W_ROW, S_ROW);

        // Prompt with 16-token prefix before chunk start to exercise cross-boundary 3-token look-back.
        let prompt: Vec<u32> = (0..(16 + CAP))
            .map(|i| ((i * 7 + 5) % 250) as u32)
            .collect();
        let chunk_start = 16usize;
        let chunk_end = chunk_start + CAP;
        let table = &catalog.tables[0];
        let compiled = table.compile_hasher(&catalog).unwrap();
        let full_ids = compiled
            .hash_window_u32_to_i64(&catalog, table, &prompt, chunk_start, chunk_end)
            .unwrap();
        assert_eq!(full_ids.len(), CAP * HEADS);

        let full_w_bytes = CAP * HEADS * W_ROW;
        let full_s_bytes = CAP * HEADS * S_ROW;
        let mut ref_weights = vec![0u8; full_w_bytes];
        let mut ref_scales = vec![0u8; full_s_bytes];
        ref_src
            .stage_ids_parallel_into(
                &full_ids,
                &mut ref_weights,
                &mut ref_scales,
                gather_workers_for_rows(full_ids.len()),
                &|| false,
            )
            .unwrap();

        let geometry = MailboxGeometry::checked(
            HEADS,
            W_ROW,
            S_ROW,
            full_w_bytes,
            full_s_bytes,
            WEIGHT_VA,
            SCALE_VA,
            0x3000_0000,
            CAP * HEADS + 1,
        )
        .unwrap();
        let contract = cp_contract(CAP, &[2, 4], true);

        // Build a synthetic mapped-host ring holding the full GPU-hashed IDs + sequence flag.
        let mut ring_buf = full_ids.clone();
        ring_buf.push(77i64); // ring_flag = sequence 77

        for rank in 0..4 {
            let ctx = CpEngramContext {
                rank,
                world_size: 4,
                contract,
            };
            let plan = CpShardPlan::resolve(ctx, "cp4_prefill64", CAP, CAP).unwrap();
            assert_eq!(plan.total_tokens(), CAP / 4);

            // (A) Host-hashed shard path (using prepare_cp_shard_job_ids via MailboxDelivery).
            let mut delivery = cp_shard_test_delivery(
                catalog.clone(),
                geometry,
                Some(ctx),
                ref_src.fork_readers().unwrap(),
            );
            let pending = delivery
                .prefetch_prefill_rows_deferred_for_graph(
                    "cp4_prefill64",
                    CAP,
                    CAP,
                    &prompt,
                    chunk_start,
                    chunk_end,
                )
                .unwrap()
                .expect("CP4 deferred prefetch armed");
            assert!(pending.matches_cp_shard(Some(plan)));
            assert!(!pending.matches_cp_shard(None));

            let sim_deferred =
                SimDeviceTransfer::new(WEIGHT_VA, SCALE_VA, full_w_bytes, full_s_bytes);
            delivery
                .complete_prefetch_for_tokens_with(
                    "cp4_prefill64",
                    77,
                    CAP,
                    pending,
                    |tbl, generation, frame, consumer, _rows| {
                        enqueue_cp_shard_frame_copy(
                            &sim_deferred,
                            0,
                            generation,
                            consumer,
                            &tbl.geometry,
                            tbl.staging[frame].as_ptr(),
                            &plan,
                            false,
                        )
                    },
                )
                .unwrap();
            assert!(sim_deferred.ready_recorded.get());
            assert_eq!(sim_deferred.uploaded_weight_bytes.get(), full_w_bytes / 4);
            assert_eq!(sim_deferred.uploaded_scale_bytes.get(), full_s_bytes / 4);

            // Verify every selected token row matches reference bit-for-bit, and untouched rows stayed sentinel.
            let mut owned = BTreeSet::new();
            for span in plan.spans() {
                for tok in span.token_start..span.token_start + span.token_len {
                    owned.insert(tok);
                }
            }
            let got_w = sim_deferred.weight_plane.borrow();
            let got_s = sim_deferred.scale_plane.borrow();
            for tok in 0..CAP {
                let w_off = tok * HEADS * W_ROW;
                let s_off = tok * HEADS * S_ROW;
                if owned.contains(&tok) {
                    assert_eq!(
                        &got_w[w_off..w_off + HEADS * W_ROW],
                        &ref_weights[w_off..w_off + HEADS * W_ROW],
                        "rank {rank} tok {tok} deferred weight mismatch"
                    );
                    assert_eq!(
                        &got_s[s_off..s_off + HEADS * S_ROW],
                        &ref_scales[s_off..s_off + HEADS * S_ROW],
                        "rank {rank} tok {tok} deferred scale mismatch"
                    );
                } else {
                    assert!(
                        got_w[w_off..w_off + HEADS * W_ROW]
                            .iter()
                            .all(|&b| b == 0xEE),
                        "rank {rank} tok {tok} outside shard must not be overwritten"
                    );
                }
            }

            // (B) Captured-mailbox ring path (`JobIds::CapturedRingSpans`).
            let row_spans = plan.row_spans(HEADS).unwrap();
            let mut staging_buf = vec![0u8; geometry.staging_bytes];
            let staging_ptrs = Arc::new([
                AtomicUsize::new(staging_buf.as_mut_ptr() as usize),
                AtomicUsize::new(0),
            ]);
            let mut staging_flag = [0u32; 2];
            let ring_consumed = Arc::new(AtomicU64::new(0));
            let mut setup = WorkerSetup {
                layer: 1,
                geometry,
                ring: ring_buf.as_ptr() as usize,
                // SAFETY: `ring_buf` has `CAP * HEADS + 1` elements; element `CAP * HEADS` is `ring_flag`.
                ring_flag: unsafe { ring_buf.as_ptr().add(CAP * HEADS) } as usize,
                staging_flag: [
                    &mut staging_flag[0] as *mut u32 as usize,
                    &mut staging_flag[1] as *mut u32 as usize,
                ],
                staging: Arc::clone(&staging_ptrs),
                ring_consumed: Arc::clone(&ring_consumed),
                error: Arc::new(ErrorSlots::new()),
                stats: Arc::new(std::array::from_fn(|_| Stats::default())),
                prefetch: Vec::new(),
                gather: Arc::new(EngramGatherCounters::default()),
                shared: None,
                ring_timeout: Duration::from_secs(1),
                expire_ring_generation: None,
            };
            let job = Job {
                sequence: 77,
                rows: row_spans.total_rows(),
                generation: 9,
                frame: 0,
                cancel_generation: 0,
                ids: Some(JobIds::CapturedRingSpans(row_spans)),
                prefetch: None,
                coalesce: CoalesceHint::RankDistinct,
            };
            let cancel = AtomicU64::new(0);
            let mut scratch = Vec::new();
            let mut pred = WaitPredictor::default();
            let mut cap_src = ref_src.fork_readers().unwrap();
            process_job_with_state(
                &mut cap_src,
                &mut setup,
                &job,
                &cancel,
                &mut scratch,
                &mut pred,
                false,
            )
            .unwrap();
            assert_eq!(ring_consumed.load(Ordering::Acquire), 9);

            let sim_captured =
                SimDeviceTransfer::new(WEIGHT_VA, SCALE_VA, full_w_bytes, full_s_bytes);
            enqueue_cp_shard_frame_copy(
                &sim_captured,
                0xdead,
                9,
                None,
                &geometry,
                staging_buf.as_ptr(),
                &plan,
                true,
            )
            .unwrap();
            assert_eq!(sim_captured.waited_staging.get(), Some((0xdead, 9)));
            assert_eq!(sim_captured.uploaded_weight_bytes.get(), full_w_bytes / 4);
            assert_eq!(sim_captured.uploaded_scale_bytes.get(), full_s_bytes / 4);
            assert_eq!(
                *sim_captured.weight_plane.borrow(),
                *sim_deferred.weight_plane.borrow(),
                "rank {rank} captured ring shard must match deferred host shard bit-for-bit"
            );
            assert_eq!(
                *sim_captured.scale_plane.borrow(),
                *sim_deferred.scale_plane.borrow(),
                "rank {rank} captured ring shard scales must match deferred bit-for-bit"
            );
        }

        // (C) Partial-live CP4 (`live = 20` on `CAP = 64`): ranks 1 and 2 have
        // zero owned tokens (`total_tokens() == 0`) while ranks 0 and 3 cover
        // `0..8` and `8..16` / `16..20` bit-exact.
        const PARTIAL_LIVE: usize = 20;
        let mut partial_covered = BTreeSet::new();
        for rank in 0..4 {
            let ctx = CpEngramContext {
                rank,
                world_size: 4,
                contract,
            };
            let plan = CpShardPlan::resolve(ctx, "cp4_prefill64", CAP, PARTIAL_LIVE).unwrap();
            let mut delivery = cp_shard_test_delivery(
                catalog.clone(),
                geometry,
                Some(ctx),
                ref_src.fork_readers().unwrap(),
            );
            let pending = delivery
                .prefetch_prefill_rows_deferred_for_graph(
                    "cp4_prefill64",
                    CAP,
                    PARTIAL_LIVE,
                    &prompt,
                    chunk_start,
                    chunk_start + PARTIAL_LIVE,
                )
                .unwrap()
                .expect("partial CP4 deferred prefetch armed");
            let sim_partial =
                SimDeviceTransfer::new(WEIGHT_VA, SCALE_VA, full_w_bytes, full_s_bytes);
            delivery
                .complete_prefetch_for_tokens_with(
                    "cp4_prefill64",
                    88,
                    CAP,
                    pending,
                    |tbl, generation, frame, consumer, _rows| {
                        enqueue_cp_shard_frame_copy(
                            &sim_partial,
                            0,
                            generation,
                            consumer,
                            &tbl.geometry,
                            tbl.staging[frame].as_ptr(),
                            &plan,
                            false,
                        )
                    },
                )
                .unwrap();
            assert!(sim_partial.ready_recorded.get());
            assert_eq!(
                sim_partial.uploaded_weight_bytes.get(),
                plan.total_tokens() * HEADS * W_ROW
            );
            let got_w = sim_partial.weight_plane.borrow();
            for span in plan.spans() {
                for tok in span.token_start..span.token_start + span.token_len {
                    assert!(partial_covered.insert(tok));
                    let w_off = tok * HEADS * W_ROW;
                    assert_eq!(
                        &got_w[w_off..w_off + HEADS * W_ROW],
                        &ref_weights[w_off..w_off + HEADS * W_ROW]
                    );
                }
            }
        }
        assert_eq!(partial_covered.len(), PARTIAL_LIVE);

        // (D) Fail-closed mismatch tests: CP4 prefetch refused on non-CP graph & concat.
        let ctx0 = CpEngramContext {
            rank: 0,
            world_size: 4,
            contract,
        };
        let mut delivery = cp_shard_test_delivery(
            catalog,
            geometry,
            Some(ctx0),
            ref_src.fork_readers().unwrap(),
        );
        let cp_pending = delivery
            .prefetch_prefill_rows_deferred_for_graph(
                "cp4_prefill64",
                CAP,
                CAP,
                &prompt,
                chunk_start,
                chunk_end,
            )
            .unwrap()
            .expect("armed");
        let err = delivery
            .complete_prefetch_for_tokens_with(
                "narrow-prefill64",
                1,
                CAP,
                cp_pending,
                |_, _, _, _, _| panic!("mismatched non-CP graph must not enqueue"),
            )
            .expect_err("CP4 shard prefetch must fail closed on non-CP graph");
        assert!(format!("{err:#}").contains("CP shard"), "{err:#}");

        let non_cp_pending = delivery
            .prefetch_prefill_rows_deferred_for_graph(
                "narrow-prefill64",
                CAP,
                CAP,
                &prompt,
                chunk_start,
                chunk_end,
            )
            .unwrap()
            .expect("armed");
        let err2 = delivery
            .complete_prefetch_for_tokens_with(
                "cp4_prefill64",
                2,
                CAP,
                non_cp_pending,
                |_, _, _, _, _| panic!("mismatched CP graph must not enqueue"),
            )
            .expect_err("non-CP prefetch must fail closed on CP4 graph");
        assert!(format!("{err2:#}").contains("CP shard"), "{err2:#}");
    }
}
