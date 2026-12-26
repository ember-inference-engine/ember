//! Cross-rank cooperative L1-tiled Engram hash and row-gather coalescing.
//!
//! On same-process worlds where multiple ranks map the exact same immutable
//! `SpanLocal` Engram table (e.g. DP4-EP4 via
//! [`ember_core::engram::SharedEngramPlanes`]), narrow-mode prefill runs the
//! identical token window on all ranks simultaneously. Without coalescing, four
//! ranks hash the same window four times and drive `4 × tables × 4 = 32` gather
//! threads doing four identical passes of scattered 256 B reads over the
//! 188.8 GiB mapped tables.
//!
//! [`SharedEngramGather`] coalesces identical wide populated gathers
//! (`rows >= 2,048`) **without an intermediate heap slab**:
//!
//! * Sharded per-rank tables (`HeadPartitioned`, e.g. compact TP4) are not
//!   registered, and single-rank worlds see `sharers < 2`, bypassing directly
//!   to [`RowSource::stage_ids_parallel_into`] with zero allocations or locks.
//! * For `HashWindow` jobs, rank 0 hashes the token window once (~300 µs for
//!   4,096 tokens × 24 heads) while sibling ranks arriving with the identical
//!   window skip hashing and attach their destination staging buffers directly
//!   to the live [`CoopGroup`].
//! * During `Phase::Gathering`, participating rank threads plus a lazily
//!   spawned per-table helper pool (4 helpers → 8 total threads/table = 16
//!   threads across 2 tables vs 32 uncoalesced) steal 2,048-row chunks. Each
//!   multi-rank chunk (`K >= 2`) gathers 64-row (`16 KiB`) stack tiles once
//!   into L1d cache and flushes each tile sequentially to all `K` destinations
//!   using AVX2 non-temporal streaming stores (`_mm256_stream_si256`),
//!   eliminating 75% of scattered 188.8 GiB DRAM/TLB misses with **zero**
//!   extra intermediate DRAM reads, **zero** extra DRAM writes, and **zero**
//!   extra slab memory.
//! * Distinct Wide DP4-EP4 prompts (`K == 1`) take the direct single-dst
//!   [`RowSource::stage_ids_parallel_into`] path automatically with no slab
//!   overhead or warm-up heuristics.
//! * Captured-mailbox followers (`ids == None`) join both captured leaders and
//!   already-hashed `HashWindow` leaders via exact `[i64]` equality; a late
//!   rank joins all remaining unstarted chunks and gathers only the skipped
//!   prefix locally.
//! * Memory lifetime & cancellation safety: every worker increments
//!   `slot.in_flight` under `group.mu` before borrowing a rank's source/dest
//!   pointers for a 2,048-row chunk (~100 µs), releasing via an RAII guard
//!   after `_mm_sfence()`. A rank's RAII `SlotLeaveGuard` waits for its own
//!   `in_flight == 0` before returning on completion, cancellation, or unwind,
//!   without ever cancelling or blocking sibling ranks.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use ember_core::engram::{
    thread_major_faults, EngramCatalog, EngramRowLayout, EngramTable, RowSource, SharedBackingKey,
};

use super::Failure;

/// Minimum compact row count eligible for cross-rank coalescing.
///
/// Matches `PARALLEL_MIN_ROWS` in `ember-core`: tiny decode rounds (`1..32`
/// tokens) stay on the direct path, while `narrow-prefill128` (`3,072` rows on
/// 24-head DP4-EP4) and wider chunks coalesce.
pub(super) const SHARED_GATHER_MIN_ROWS: usize = 2_048;

/// Maximum ranks that can join a single [`CoopGroup`] simultaneously.
const MAX_GROUP_RANKS: usize = 8;

/// Rows stolen per cooperative work-stealing chunk for wide populated gathers
/// (`>= SMALL_COOP_MAX_ROWS`, ~100 µs at 256 B/row on populated RAM): amortizes
/// mutex overhead (`48` steals per `98,304`-row table) while bounding
/// single-rank cancel drain to ~100 µs and letting slightly skewed arrivals join
/// nearly every chunk.
const COOP_CHUNK_ROWS: usize = 2_048;

/// Rows stolen per cooperative chunk for medium populated gathers
/// (`2,048..8,192` rows, e.g. `narrow-packed-verify16`/`32` and
/// `narrow-prefill128`/`256`): aligned to `8 × L1_TILE_ROWS`, providing 5–12
/// chunks for full 4-to-8 thread parallelism and bounding a skewed follower's
/// missed chunk-0 prefix to 8–22% instead of 33–89%.
const SMALL_COOP_CHUNK_ROWS: usize = 512;

/// Populated row threshold below which cooperative chunk sizing uses
/// [`SMALL_COOP_CHUNK_ROWS`] instead of [`COOP_CHUNK_ROWS`].
const SMALL_COOP_MAX_ROWS: usize = 8_192;

/// Rows stolen per cooperative chunk while the weight mapping is still
/// unpopulated (boot warm in flight or skipped). Finer 256-row chunks fan a
/// medium cold prefill (such as the boot self-test's 6,504-row `tool` step)
/// across all 8 cooperative workers (26 chunks instead of 4) for full NVMe
/// queue depth and prompt cancellation checks.
const COLD_COOP_CHUNK_ROWS: usize = 256;

/// Minimum cooperative chunk count (`8 * 2,048 = 16,384` rows on populated
/// tables; `8 * 256 = 2,048` rows on cold tables) required for
/// [`SharedTableHandle::stage_window`] to probe chunk 0 solo before falling
/// back to `DirectGatherPool`. Smaller suffixes bypass straight to full-width
/// `DirectGatherPool` when no sibling arrived during `hash_fn`, avoiding
/// single-threaded chunk-0 tail latency.
const WINDOW_SOLO_PROBE_MIN_CHUNKS: usize = 8;

/// Minimum populated row count (`16,384`) for `stage_window` solo probing,
/// independent of [`SMALL_COOP_CHUNK_ROWS`] chunk subdivision.
const WINDOW_SOLO_PROBE_MIN_ROWS: usize = WINDOW_SOLO_PROBE_MIN_CHUNKS * COOP_CHUNK_ROWS;

#[inline]
fn coop_chunk_rows(rows: usize, populated: bool) -> usize {
    if !populated {
        COLD_COOP_CHUNK_ROWS
    } else if rows < SMALL_COOP_MAX_ROWS {
        SMALL_COOP_CHUNK_ROWS
    } else {
        COOP_CHUNK_ROWS
    }
}

/// Stack tile rows for the `(256 B weight, 8 B scale)` L1-resident fanout
/// kernel: `64 × 256 B = 16 KiB` weights + `64 × 8 B = 512 B` scales fits
/// cleanly inside a 32 KiB L1d cache while dedicating all line-fill buffers to
/// random source prefetches during the gather phase and issuing one contiguous
/// write-combining stream per destination during flush.
#[cfg(target_arch = "x86_64")]
const L1_TILE_ROWS: usize = 64;

/// Software prefetch distance (in rows) for scattered 256 B loads.
#[cfg(target_arch = "x86_64")]
const PREFETCH_LOOKAHEAD: usize = 16;

/// Persistent helper threads lazily spawned per actively coalescing table
/// (paired with 4 rank workers = 8 threads/table = 16 total across 2 tables,
/// down from 32 uncoalesced threads).
const COOP_TABLE_HELPERS: usize = 4;

/// Bounded helper spin before parking on the pool condvar (0% CPU when idle).
const HELPER_SPIN_ITERS: u32 = 2_048;

/// Poll interval while a follower waits for the leader's hash phase (~300 µs)
/// so rank-local cancellation is observed promptly without coupling peers.
const HASH_WAIT_POLL: Duration = Duration::from_millis(1);

/// Bounded wait for already-matched `stage_ids` followers to finish exact
/// `[i64]` equality and attach at chunk 0 before the leader claims chunk 0.
const ID_MATCHER_WAIT_CAP: Duration = Duration::from_micros(150);

/// Snapshot of cooperative coalescing counters (for tests and benchmarks).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[allow(dead_code)]
pub(crate) struct SharedGatherStats {
    pub(crate) groups_created: u64,
    pub(crate) follower_joins: u64,
    pub(crate) hash_skipped: u64,
    pub(crate) rows_read_once: u64,
    pub(crate) rows_fanned_out: u64,
    pub(crate) direct_bypasses: u64,
}

#[derive(Default)]
struct SharedGatherCounters {
    groups_created: AtomicU64,
    follower_joins: AtomicU64,
    hash_skipped: AtomicU64,
    rows_read_once: AtomicU64,
    rows_fanned_out: AtomicU64,
    direct_bypasses: AtomicU64,
}

/// World-scoped coordinator coalescing identical wide Engram gathers across
/// ranks sharing immutable [`SharedBackingKey`] planes.
#[derive(Default)]
pub(crate) struct SharedEngramGather {
    tables: Mutex<HashMap<SharedBackingKey, Arc<TableCoalescer>>>,
    hash_specs: Mutex<Vec<Box<[u8]>>>,
    counters: Arc<SharedGatherCounters>,
}

impl std::fmt::Debug for SharedEngramGather {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let tables = self.tables.lock().map(|g| g.len()).unwrap_or_default();
        f.debug_struct("SharedEngramGather")
            .field("tables", &tables)
            .field(
                "groups_created",
                &self.counters.groups_created.load(Ordering::Relaxed),
            )
            .field(
                "follower_joins",
                &self.counters.follower_joins.load(Ordering::Relaxed),
            )
            .finish()
    }
}

impl SharedEngramGather {
    /// Register one rank's `MailboxTable` against `key`. Call once per rank
    /// (not per forked worker thread) so `sharers` equals the live rank count.
    pub(super) fn register_table(
        &self,
        key: SharedBackingKey,
        spec_id: Option<u64>,
    ) -> (SharedTableHandle, SharedTableRegistration) {
        let table = {
            let mut map = self
                .tables
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            Arc::clone(map.entry(key).or_insert_with(|| {
                Arc::new(TableCoalescer::new(key.layer, Arc::clone(&self.counters)))
            }))
        };
        table.sharers.fetch_add(1, Ordering::AcqRel);
        let handle = SharedTableHandle {
            table: Arc::clone(&table),
            spec_id,
            counters: Arc::clone(&self.counters),
            min_rows: SHARED_GATHER_MIN_ROWS,
        };
        (handle, SharedTableRegistration { table })
    }

    /// Intern the exact canonical hash specification for `(catalog, table)`
    /// once at boot, returning a collision-free `u64` identifier.
    ///
    /// Deliberately omits `table.selected.rank` because `SpanLocal` ranks
    /// share the exact same table and hash rule while recording their own rank
    /// index; every field affecting `hash_window_u32_into_i64` is encoded and
    /// compared byte-for-byte.
    pub(super) fn intern_hash_spec(&self, catalog: &EngramCatalog, table: &EngramTable) -> u64 {
        let encoded = encode_hash_spec(catalog, table);
        let mut specs = self
            .hash_specs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(pos) = specs
            .iter()
            .position(|existing| existing.as_ref() == encoded.as_slice())
        {
            return (pos + 1) as u64;
        }
        specs.push(encoded.into_boxed_slice());
        specs.len() as u64
    }

    /// Read a snapshot of cumulative coalescing counters.
    #[cfg(test)]
    pub(crate) fn stats(&self) -> SharedGatherStats {
        SharedGatherStats {
            groups_created: self.counters.groups_created.load(Ordering::Relaxed),
            follower_joins: self.counters.follower_joins.load(Ordering::Relaxed),
            hash_skipped: self.counters.hash_skipped.load(Ordering::Relaxed),
            rows_read_once: self.counters.rows_read_once.load(Ordering::Relaxed),
            rows_fanned_out: self.counters.rows_fanned_out.load(Ordering::Relaxed),
            direct_bypasses: self.counters.direct_bypasses.load(Ordering::Relaxed),
        }
    }
}

/// RAII guard decrementing a table's live sharer count when a rank's
/// `MailboxDelivery` is disarmed or dropped.
pub(super) struct SharedTableRegistration {
    table: Arc<TableCoalescer>,
}

impl Drop for SharedTableRegistration {
    fn drop(&mut self) {
        let prev = self.table.sharers.fetch_sub(1, Ordering::AcqRel);
        if prev <= 1 {
            self.table
                .active
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clear();
            self.table
                .ids_pool
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clear();
        }
    }
}

/// Worker-owned handle to one table's cooperative cross-rank coalescer.
#[derive(Clone)]
pub(super) struct SharedTableHandle {
    table: Arc<TableCoalescer>,
    spec_id: Option<u64>,
    counters: Arc<SharedGatherCounters>,
    min_rows: usize,
}

impl SharedTableHandle {
    #[cfg(test)]
    pub(super) fn with_min_rows(mut self, min_rows: usize) -> Self {
        self.min_rows = min_rows;
        self
    }

    #[cfg(test)]
    pub(super) fn set_test_ids_join_barrier(&self, barrier: Arc<std::sync::Barrier>) {
        assert!(self.table.test_ids_join_barrier.set(barrier).is_ok());
    }

    #[cfg(test)]
    pub(super) fn set_test_probe_chunk0_hook(&self, hook: Arc<dyn Fn() + Send + Sync>) {
        assert!(self.table.test_probe_chunk0_hook.set(hook).is_ok());
    }

    #[inline]
    pub(super) fn is_eligible(&self, rows: usize) -> bool {
        rows >= self.min_rows && self.table.sharers.load(Ordering::Acquire) >= 2
    }

    #[inline]
    pub(super) fn spec_id(&self) -> Option<u64> {
        self.spec_id
    }

    /// Hash and gather a `HashWindow` job, coalescing both hashing and random
    /// reads across sibling ranks presenting the identical token window.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn stage_window(
        &self,
        source: &mut RowSource,
        layer: u32,
        tokens: &Arc<[u32]>,
        start: usize,
        end: usize,
        rows: usize,
        weight_dst: &mut [u8],
        scale_dst: &mut [u8],
        workers: usize,
        cancelled: &(dyn Fn() -> bool + Sync),
        hash_scratch: &mut Vec<i64>,
        mut hash_fn: impl FnMut(&mut Vec<i64>) -> std::result::Result<(), Failure>,
    ) -> std::result::Result<(), Failure> {
        let _foreground = source.enter_foreground_gather();
        let Some(spec_id) = self.spec_id else {
            hash_fn(hash_scratch)?;
            if cancelled() {
                return Err(Failure::Cancelled);
            }
            return self.stage_ids(
                source,
                layer,
                hash_scratch.as_slice(),
                weight_dst,
                scale_dst,
                workers,
                cancelled,
            );
        };
        let sharers = self.table.sharers.load(Ordering::Acquire);
        let Some(planes) = (rows >= self.min_rows && sharers >= 2)
            .then(|| snapshot_planes(source, rows, weight_dst, scale_dst))
            .flatten()
        else {
            hash_fn(hash_scratch)?;
            if cancelled() {
                return Err(Failure::Cancelled);
            }
            return gather_direct(
                source,
                layer,
                hash_scratch,
                weight_dst,
                scale_dst,
                workers,
                cancelled,
            );
        };

        let tokens_hash = hash_u32_slice(tokens);
        let lookup = WindowKeyRef {
            spec_id,
            start,
            end,
            tokens_hash,
            tokens: tokens.as_ref(),
        };
        let slot_ptrs = SlotPtrs::new(&planes, weight_dst, scale_dst);

        let role = {
            let mut active = self
                .table
                .active
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            active.retain(|g| !g.closed.load(Ordering::Acquire));
            let mut joined = None;
            for g in active.iter() {
                if g.matches_window(&lookup, rows, planes.weight_row, planes.scale_row) {
                    if let Some((slot_idx, joined_from)) = g.try_join(slot_ptrs) {
                        #[cfg(test)]
                        self.table.test_join_cv.notify_all();
                        joined = Some((Arc::clone(g), slot_idx, joined_from));
                        break;
                    }
                }
            }
            if let Some((group, slot_idx, joined_from)) = joined {
                JoinRole::Follower {
                    group,
                    slot_idx,
                    joined_from,
                }
            } else {
                let id = self.table.next_id.fetch_add(1, Ordering::Relaxed);
                let chunk_rows = coop_chunk_rows(rows, planes.populated);
                let group = Arc::new(CoopGroup::new_window(
                    id,
                    layer,
                    rows,
                    chunk_rows,
                    planes.track_faults,
                    planes.table_rows,
                    planes.weight_row,
                    planes.scale_row,
                    WindowMatch {
                        spec_id,
                        start,
                        end,
                        tokens_hash,
                        tokens: Arc::clone(tokens),
                    },
                    slot_ptrs,
                    Some(Arc::clone(&self.table.ids_pool)),
                ));
                active.push(Arc::clone(&group));
                JoinRole::Leader { group }
            }
        };

        match role {
            JoinRole::Follower {
                group,
                slot_idx,
                joined_from,
            } => {
                let leave = SlotLeaveGuard::new(&group, slot_idx);
                #[cfg(test)]
                {
                    let (join_before_publish, solo_probe_join) = {
                        let hooks = self
                            .table
                            .test_window_hooks
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        (
                            hooks.join_before_publish.clone(),
                            hooks.solo_probe_join.clone(),
                        )
                    };
                    if let Some(barrier) = join_before_publish {
                        barrier.wait("join_before_publish");
                    }
                    if let Some(barrier) = solo_probe_join {
                        barrier.wait("solo_probe_join");
                    }
                }
                let already_gathering = group.ids_ready.load(Ordering::Acquire);
                if !wait_for_gathering(&group, cancelled)? {
                    leave.finish_and_drop();
                    self.counters
                        .direct_bypasses
                        .fetch_add(1, Ordering::Relaxed);
                    hash_fn(hash_scratch)?;
                    if cancelled() {
                        return Err(Failure::Cancelled);
                    }
                    return gather_direct(
                        source,
                        layer,
                        hash_scratch,
                        weight_dst,
                        scale_dst,
                        workers,
                        cancelled,
                    );
                }
                self.counters.follower_joins.fetch_add(1, Ordering::Relaxed);
                self.counters.hash_skipped.fetch_add(1, Ordering::Relaxed);
                if already_gathering {
                    self.table.wake_helpers(&group);
                }
                let (reads, faults) = self.participate_or_remove(
                    &group,
                    slot_idx,
                    joined_from,
                    &planes,
                    weight_dst,
                    scale_dst,
                    cancelled,
                )?;
                leave.disarm();
                source.record_direct_gather_stats(reads, faults);
                Ok(())
            }
            JoinRole::Leader { group } => {
                let leave = SlotLeaveGuard::new(&group, 0);
                let mut hash_guard = HashPhaseGuard {
                    table: &self.table,
                    group: &group,
                    active: true,
                };
                #[cfg(test)]
                let mut hook_guard = WindowHookGuard {
                    table: &self.table,
                    abort_join_before_publish: true,
                    abort_solo_probe: true,
                };
                let mut ids_vec = self.table.take_ids_buf(rows);
                hash_fn(&mut ids_vec)?;
                if cancelled() {
                    self.table.return_ids_buf(ids_vec);
                    return Err(Failure::Cancelled);
                }
                let ids_hash = validate_and_hash_ids(&ids_vec, planes.table_rows, layer)?;
                let allow_solo_probe = if planes.populated {
                    rows >= WINDOW_SOLO_PROBE_MIN_ROWS
                } else {
                    group.num_chunks >= WINDOW_SOLO_PROBE_MIN_CHUNKS
                };
                #[cfg(test)]
                {
                    let barrier = self
                        .table
                        .test_window_hooks
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .join_before_publish
                        .clone();
                    if let Some(barrier) = barrier {
                        barrier.wait("join_before_publish");
                    }
                    hook_guard.abort_join_before_publish = false;
                }
                let published = group.publish_window_ids(ids_hash, ids_vec, allow_solo_probe);
                hash_guard.active = false;

                let has_peers = match published {
                    Ok(has_peers) => has_peers,
                    Err(unused_ids) => {
                        self.table.remove_group(&group);
                        leave.finish_and_drop();
                        self.counters
                            .direct_bypasses
                            .fetch_add(1, Ordering::Relaxed);
                        let res = gather_direct(
                            source,
                            layer,
                            unused_ids.as_slice(),
                            weight_dst,
                            scale_dst,
                            workers,
                            cancelled,
                        );
                        self.table.return_ids_buf(unused_ids);
                        return res;
                    }
                };

                if !has_peers {
                    // No sibling joined during `hash_fn`, and the chunk is wide
                    // enough (`num_chunks >= WINDOW_SOLO_PROBE_MIN_CHUNKS`) that
                    // probing one 2,048-row chunk (<= 12.5% of work) without
                    // waking `CoopHelperPool` catches skewed Narrow siblings at
                    // chunk 1 while distinct Wide prompts see `slots == 1` after
                    // chunk 0 and finish the rest at full `DirectGatherPool`
                    // width with zero helper contention.
                    let mut probe_reads = 0u64;
                    let mut probe_faults = 0u64;
                    #[cfg(test)]
                    let mut probed_chunk = false;
                    if !cancelled() {
                        if let Some(work) = group.claim_next_chunk() {
                            let faults_before = if planes.track_faults {
                                thread_major_faults()
                            } else {
                                0
                            };
                            let (unique_rows, fanned_rows) = execute_chunk(&group, &work);
                            if planes.track_faults {
                                probe_faults += thread_major_faults().saturating_sub(faults_before);
                            }
                            probe_reads += unique_rows;
                            self.counters
                                .rows_read_once
                                .fetch_add(unique_rows, Ordering::Relaxed);
                            self.counters
                                .rows_fanned_out
                                .fetch_add(fanned_rows, Ordering::Relaxed);
                            drop(work);
                            #[cfg(test)]
                            {
                                probed_chunk = true;
                            }
                        }
                    }
                    #[cfg(test)]
                    {
                        let (solo_probe_ready, solo_probe_join) = {
                            let hooks = self
                                .table
                                .test_window_hooks
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                            (
                                hooks.solo_probe_ready.clone(),
                                hooks.solo_probe_join.clone(),
                            )
                        };
                        if probed_chunk {
                            if let Some(ready) = solo_probe_ready {
                                ready.signal();
                            }
                            if let Some(barrier) = solo_probe_join {
                                barrier.wait("solo_probe_join");
                            }
                        } else {
                            if let Some(ready) = solo_probe_ready {
                                ready.abort(
                                    "leader skipped solo-probe chunk 0 (cancelled or empty)",
                                );
                            }
                            if let Some(barrier) = solo_probe_join {
                                barrier.abort(
                                    "leader skipped solo-probe chunk 0 (cancelled or empty)",
                                );
                            }
                        }
                        hook_guard.abort_solo_probe = false;
                    }
                    if let Some(done_chunks) = group.try_close_if_solo() {
                        self.table.remove_group(&group);
                        leave.finish_and_drop();
                        source.record_direct_gather_stats(probe_reads, probe_faults);
                        self.counters
                            .direct_bypasses
                            .fetch_add(1, Ordering::Relaxed);
                        if cancelled() {
                            return Err(Failure::Cancelled);
                        }
                        let done_rows = (done_chunks * group.chunk_rows).min(rows);
                        if done_rows < rows {
                            let ids_slice = group
                                .ids_cell
                                .get()
                                .expect("published window ids stay live until group drop");
                            gather_direct(
                                source,
                                layer,
                                &ids_slice[done_rows..],
                                &mut weight_dst[done_rows * planes.weight_row..],
                                &mut scale_dst[done_rows * planes.scale_row..],
                                workers,
                                cancelled,
                            )?;
                        }
                        return Ok(());
                    }
                    self.counters.groups_created.fetch_add(1, Ordering::Relaxed);
                    self.table.wake_helpers(&group);
                    let (part_reads, part_faults) = self.participate_or_remove(
                        &group, 0, 0, &planes, weight_dst, scale_dst, cancelled,
                    )?;
                    self.table.remove_group(&group);
                    leave.disarm();
                    source.record_direct_gather_stats(
                        probe_reads + part_reads,
                        probe_faults + part_faults,
                    );
                    return Ok(());
                }

                #[cfg(test)]
                {
                    // Peers already joined before publish, so the `!has_peers`
                    // solo-probe branch will not run; abort any solo-probe
                    // hooks immediately so waiting siblings fail fast.
                    self.table
                        .test_window_hooks
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .abort_solo_probe(
                            "peers already joined before publish (solo-probe branch skipped)",
                        );
                    hook_guard.abort_solo_probe = false;
                }

                self.counters.groups_created.fetch_add(1, Ordering::Relaxed);
                self.table.wake_helpers(&group);
                let (reads, faults) = self.participate_or_remove(
                    &group, 0, 0, &planes, weight_dst, scale_dst, cancelled,
                )?;
                self.table.remove_group(&group);
                leave.disarm();
                source.record_direct_gather_stats(reads, faults);
                Ok(())
            }
        }
    }

    /// Gather pre-resolved compact row IDs (captured mailbox ring or `Ready`),
    /// joining any active matching `CoopGroup` (including one started by
    /// [`Self::stage_window`]) via exact `[i64]` equality.
    ///
    /// Distinct prompts (e.g. Wide DP4-EP4) see no sibling matching `ids_hash`
    /// during `Accepting`, transition atomically to `SingleRank`, and execute
    /// on the rank's own `DirectGatherPool` at full worker width without
    /// contending on `CoopHelperPool`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn stage_ids(
        &self,
        source: &mut RowSource,
        layer: u32,
        ids: &[i64],
        weight_dst: &mut [u8],
        scale_dst: &mut [u8],
        workers: usize,
        cancelled: &(dyn Fn() -> bool + Sync),
    ) -> std::result::Result<(), Failure> {
        let _foreground = source.enter_foreground_gather();
        let rows = ids.len();
        let sharers = self.table.sharers.load(Ordering::Acquire);
        let Some(planes) = (rows >= self.min_rows && sharers >= 2)
            .then(|| snapshot_planes(source, rows, weight_dst, scale_dst))
            .flatten()
        else {
            return gather_direct(
                source, layer, ids, weight_dst, scale_dst, workers, cancelled,
            );
        };

        let ids_hash = validate_and_hash_ids(ids, planes.table_rows, layer)?;
        let slot_ptrs = SlotPtrs::new(&planes, weight_dst, scale_dst);

        enum IdsRole {
            Leader { group: Arc<CoopGroup> },
            Candidates(Vec<(Arc<CoopGroup>, Option<IdMatcherGuard>)>),
        }

        // Snapshot matching candidates (or register an `Accepting` leader
        // before copying `ids`) without holding `table.active` across full
        // `[i64]` copies or equality comparisons (`768 KiB` at 98,304 rows).
        let role = {
            let mut active = self
                .table
                .active
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            active.retain(|g| !g.closed.load(Ordering::Acquire));
            let mut candidates = Vec::new();
            for g in active.iter() {
                if g.rows == rows
                    && g.weight_row == planes.weight_row
                    && g.scale_row == planes.scale_row
                    && g.ids_hash_matches(ids_hash)
                {
                    if g.ids_ready.load(Ordering::Acquire) {
                        candidates.push((Arc::clone(g), None));
                    } else {
                        match CoopGroup::try_enter_id_matcher(g) {
                            MatcherEnter::Accepting(guard) => {
                                candidates.push((Arc::clone(g), Some(guard)));
                            }
                            MatcherEnter::AlreadyGathering => {
                                candidates.push((Arc::clone(g), None));
                            }
                            MatcherEnter::Closed => {}
                        }
                    }
                }
            }
            if candidates.is_empty() {
                let id = self.table.next_id.fetch_add(1, Ordering::Relaxed);
                let chunk_rows = coop_chunk_rows(rows, planes.populated);
                let group = Arc::new(CoopGroup::new_ids_accepting(
                    id,
                    layer,
                    rows,
                    chunk_rows,
                    planes.track_faults,
                    planes.table_rows,
                    planes.weight_row,
                    planes.scale_row,
                    ids_hash,
                    slot_ptrs,
                    Some(Arc::clone(&self.table.ids_pool)),
                ));
                active.push(Arc::clone(&group));
                IdsRole::Leader { group }
            } else {
                IdsRole::Candidates(candidates)
            }
        };

        match role {
            IdsRole::Candidates(candidates) => {
                for (group, matcher_guard) in candidates {
                    if matcher_guard.is_some() && !wait_for_gathering(&group, cancelled)? {
                        drop(matcher_guard);
                        continue;
                    }
                    let joined = if group.ids_exact_match(ids_hash, ids) {
                        group.try_join(slot_ptrs)
                    } else {
                        None
                    };
                    drop(matcher_guard);
                    if let Some((slot_idx, joined_from)) = joined {
                        let leave = SlotLeaveGuard::new(&group, slot_idx);
                        self.counters.follower_joins.fetch_add(1, Ordering::Release);
                        #[cfg(test)]
                        if let Some(barrier) = self.table.test_ids_join_barrier.get() {
                            barrier.wait();
                        }
                        self.table.wake_helpers(&group);
                        let (reads, faults) = self.participate_or_remove(
                            &group,
                            slot_idx,
                            joined_from,
                            &planes,
                            weight_dst,
                            scale_dst,
                            cancelled,
                        )?;
                        leave.disarm();
                        source.record_direct_gather_stats(reads, faults);
                        return Ok(());
                    }
                }
                self.counters
                    .direct_bypasses
                    .fetch_add(1, Ordering::Relaxed);
                gather_direct(
                    source, layer, ids, weight_dst, scale_dst, workers, cancelled,
                )
            }
            IdsRole::Leader { group } => {
                let leave = SlotLeaveGuard::new(&group, 0);
                let mut hash_guard = HashPhaseGuard {
                    table: &self.table,
                    group: &group,
                    active: true,
                };
                let mut ids_vec = self.table.take_ids_buf(rows);
                ids_vec.extend_from_slice(ids);
                if cancelled() {
                    self.table.return_ids_buf(ids_vec);
                    return Err(Failure::Cancelled);
                }
                let has_peers = group.publish_ids_and_await_matchers(ids_vec, cancelled);
                hash_guard.active = false;
                #[cfg(test)]
                if let Some(barrier) = self.table.test_ids_join_barrier.get() {
                    barrier.wait();
                }
                if !has_peers {
                    // No sibling matched during the `ids` copy.
                    // - On populated tables, probe up to `COOP_CHUNK_ROWS`
                    //   (2,048 rows: 4 × 512-row adaptive chunks on medium
                    //   gathers, or 1 × 2,048-row chunk on wide gathers)
                    //   without waking `CoopHelperPool`, re-checking for
                    //   arriving siblings after each chunk: a skewed Narrow
                    //   sibling joins within 512 rows (~40 µs) and wakes
                    //   helpers for the remaining 78–92% of chunks, while a
                    //   truly solo rank closes cleanly after 2,048 rows and
                    //   finishes on `DirectGatherPool`.
                    // - On unpopulated/cold tables (`chunk_rows == 256`),
                    //   probe only 1 chunk (256 rows) so distinct cold
                    //   prompts hand off immediately to `DirectGatherPool`
                    //   instead of probing 2,048 cold rows serially.
                    let mut probe_reads = 0u64;
                    let mut probe_faults = 0u64;
                    let probe_chunks = if planes.populated {
                        COOP_CHUNK_ROWS.div_ceil(group.chunk_rows).max(1)
                    } else {
                        1
                    };
                    for _probe_idx in 0..probe_chunks {
                        if cancelled() || group.has_peers() {
                            break;
                        }
                        let Some(work) = group.claim_next_chunk() else {
                            break;
                        };
                        let faults_before = if planes.track_faults {
                            thread_major_faults()
                        } else {
                            0
                        };
                        let (unique_rows, fanned_rows) = execute_chunk(&group, &work);
                        if planes.track_faults {
                            probe_faults += thread_major_faults().saturating_sub(faults_before);
                        }
                        probe_reads += unique_rows;
                        self.counters
                            .rows_read_once
                            .fetch_add(unique_rows, Ordering::Relaxed);
                        self.counters
                            .rows_fanned_out
                            .fetch_add(fanned_rows, Ordering::Relaxed);
                        drop(work);
                        #[cfg(test)]
                        if _probe_idx == 0 {
                            if let Some(hook) = self.table.test_probe_chunk0_hook.get() {
                                hook();
                            }
                        }
                    }
                    if let Some(done_chunks) = group.try_close_if_solo() {
                        self.table.remove_group(&group);
                        leave.finish_and_drop();
                        source.record_direct_gather_stats(probe_reads, probe_faults);
                        self.counters
                            .direct_bypasses
                            .fetch_add(1, Ordering::Relaxed);
                        if cancelled() {
                            return Err(Failure::Cancelled);
                        }
                        let done_rows = (done_chunks * group.chunk_rows).min(rows);
                        if done_rows < rows {
                            gather_direct(
                                source,
                                layer,
                                &ids[done_rows..],
                                &mut weight_dst[done_rows * planes.weight_row..],
                                &mut scale_dst[done_rows * planes.scale_row..],
                                workers,
                                cancelled,
                            )?;
                        }
                        return Ok(());
                    }
                    self.counters.groups_created.fetch_add(1, Ordering::Relaxed);
                    self.table.wake_helpers(&group);
                    let (part_reads, part_faults) = self.participate_or_remove(
                        &group, 0, 0, &planes, weight_dst, scale_dst, cancelled,
                    )?;
                    self.table.remove_group(&group);
                    leave.disarm();
                    source.record_direct_gather_stats(
                        probe_reads + part_reads,
                        probe_faults + part_faults,
                    );
                    return Ok(());
                }
                self.counters.groups_created.fetch_add(1, Ordering::Relaxed);
                self.table.wake_helpers(&group);
                let (reads, faults) = self.participate_or_remove(
                    &group, 0, 0, &planes, weight_dst, scale_dst, cancelled,
                )?;
                self.table.remove_group(&group);
                leave.disarm();
                source.record_direct_gather_stats(reads, faults);
                Ok(())
            }
        }
    }

    /// Steal cooperative chunks until exhausted, fill any skipped prefix if
    /// this rank joined late, drain all workers writing this rank's chunks
    /// (marking the slot as leaving in the same lock), and return this rank's
    /// share of `(unique_reads, major_faults)`.
    #[allow(clippy::too_many_arguments)]
    fn participate(
        &self,
        group: &CoopGroup,
        slot_idx: usize,
        joined_from: usize,
        planes: &PlaneSnapshot,
        weight_dst: &mut [u8],
        scale_dst: &mut [u8],
        cancelled: &(dyn Fn() -> bool + Sync),
    ) -> std::result::Result<(u64, u64), Failure> {
        let mut local_reads = 0u64;
        let faults_before = if planes.track_faults {
            thread_major_faults()
        } else {
            0
        };
        loop {
            if cancelled() {
                return Err(Failure::Cancelled);
            }
            let Some(work) = group.claim_next_chunk() else {
                break;
            };
            // Always finish a claimed chunk so healthy sibling ranks
            // sharing `work` never miss a slice if this rank cancels mid-chunk.
            let (unique_rows, fanned_rows) = execute_chunk(group, &work);
            local_reads += unique_rows;
            self.counters
                .rows_read_once
                .fetch_add(unique_rows, Ordering::Relaxed);
            self.counters
                .rows_fanned_out
                .fetch_add(fanned_rows, Ordering::Relaxed);
            drop(work);
        }

        // If this rank joined mid-gather (`joined_from > 0`), fill any earlier
        // chunks locally from the immutable source slices (disjoint from all
        // chunks `>= joined_from`).
        if joined_from > 0 {
            let ids = group.ids_ref().expect("ids published in Gathering");
            let w_src = planes.w_ptr as *const u8;
            let s_src = planes.s_ptr as *const u8;
            let w_row = planes.weight_row;
            let s_row = planes.scale_row;
            for chunk_idx in 0..joined_from {
                if cancelled() {
                    return Err(Failure::Cancelled);
                }
                let start = chunk_idx * group.chunk_rows;
                let end = (start + group.chunk_rows).min(group.rows);
                let n = end - start;
                // SAFETY: `start < end <= group.rows`, and `weight_dst`/`scale_dst`
                // cover `group.rows * w_row` / `group.rows * s_row` bytes.
                let (wd, sd) = unsafe {
                    (
                        [weight_dst.as_mut_ptr().add(start * w_row)],
                        [scale_dst.as_mut_ptr().add(start * s_row)],
                    )
                };
                // SAFETY: `ids[start..end]` was validated `< table_rows`,
                // `w_src`/`s_src` borrow `source`'s live slice-backed planes, and
                // `wd`/`sd` cover strictly `start..end` of this rank's
                // uncontested prefix chunk.
                unsafe {
                    gather_kdst(&ids[start..end], w_src, s_src, &wd, &sd, w_row, s_row);
                }
                local_reads += n as u64;
                self.counters
                    .rows_read_once
                    .fetch_add(n as u64, Ordering::Relaxed);
                self.counters
                    .rows_fanned_out
                    .fetch_add(n as u64, Ordering::Relaxed);
            }
        }

        // Mark slot leaving, wait until every peer/helper executing a chunk
        // targeting `slot_idx` finishes and executes its `_mm_sfence()`, and
        // extract helper-credited stats under a single mutex acquisition
        // (replacing 4 separate locks per rank).
        let (helper_reads, helper_faults) = group.finish_slot_and_take_stats(slot_idx);
        if cancelled() {
            return Err(Failure::Cancelled);
        }
        let local_faults = if planes.track_faults {
            thread_major_faults().saturating_sub(faults_before)
        } else {
            0
        };
        local_reads += helper_reads;
        Ok((local_reads, local_faults + helper_faults))
    }

    /// Run this rank's share of `group`, removing it from the active table when
    /// participation fails or is cancelled after publication. Otherwise a
    /// cancelled gathering group would stay in `active` for later matching
    /// ranks to join even though no participant will ever remove it.
    #[allow(clippy::too_many_arguments)]
    fn participate_or_remove(
        &self,
        group: &CoopGroup,
        slot_idx: usize,
        joined_from: usize,
        planes: &PlaneSnapshot,
        weight_dst: &mut [u8],
        scale_dst: &mut [u8],
        cancelled: &(dyn Fn() -> bool + Sync),
    ) -> std::result::Result<(u64, u64), Failure> {
        let result = self.participate(
            group,
            slot_idx,
            joined_from,
            planes,
            weight_dst,
            scale_dst,
            cancelled,
        );
        if result.is_err() {
            self.table.remove_group(group);
        }
        result
    }
}

enum JoinRole {
    Leader {
        group: Arc<CoopGroup>,
    },
    Follower {
        group: Arc<CoopGroup>,
        slot_idx: usize,
        joined_from: usize,
    },
}

#[derive(Clone, Copy)]
struct PlaneSnapshot {
    w_ptr: usize,
    s_ptr: usize,
    table_rows: u64,
    weight_row: usize,
    scale_row: usize,
    populated: bool,
    track_faults: bool,
}

fn snapshot_planes(
    source: &RowSource,
    rows: usize,
    weight_dst: &[u8],
    scale_dst: &[u8],
) -> Option<PlaneSnapshot> {
    let planes = source.slice_backed_planes()?;
    if weight_dst.len() != rows.checked_mul(planes.weight_row)?
        || scale_dst.len() != rows.checked_mul(planes.scale_row)?
    {
        return None;
    }
    Some(PlaneSnapshot {
        w_ptr: planes.weights.as_ptr() as usize,
        s_ptr: planes.scales.as_ptr() as usize,
        table_rows: planes.rows,
        weight_row: planes.weight_row,
        scale_row: planes.scale_row,
        populated: source.is_weights_populated(),
        track_faults: !source.is_weights_locked(),
    })
}

#[derive(Clone, Copy)]
struct SlotPtrs {
    w_src: usize,
    s_src: usize,
    w_dst: usize,
    s_dst: usize,
}

impl SlotPtrs {
    fn new(planes: &PlaneSnapshot, weight_dst: &mut [u8], scale_dst: &mut [u8]) -> Self {
        Self {
            w_src: planes.w_ptr,
            s_src: planes.s_ptr,
            w_dst: weight_dst.as_mut_ptr() as usize,
            s_dst: scale_dst.as_mut_ptr() as usize,
        }
    }
}

/// Single-pass bounds check (`id < table_rows`) fused with 4-lane unrolled
/// pre-filter hashing for `[i64]` row-ID slices. Always paired with exact
/// full-slice equality before joining a group.
fn validate_and_hash_ids(
    ids: &[i64],
    table_rows: u64,
    layer: u32,
) -> std::result::Result<u64, Failure> {
    const K0: u64 = 0x9e37_79b9_7f4a_7c15;
    const K1: u64 = 0xbf58_476d_1ce4_e5b9;
    const K2: u64 = 0x94d0_49bb_1331_11eb;
    const K3: u64 = 0xd6e8_feb8_6659_fd93;
    let limit = table_rows as i64;
    let mut oob = false;
    let mut h0 = (ids.len() as u64).wrapping_mul(K0);
    let mut h1 = K1;
    let mut h2 = K2;
    let mut h3 = K3;
    let (chunks, rem) = ids.as_chunks::<4>();
    for &[a, b, c, d] in chunks {
        oob |= (a >= limit) | (b >= limit) | (c >= limit) | (d >= limit);
        h0 = (h0 ^ (a as u64)).rotate_left(27).wrapping_mul(K0);
        h1 = (h1 ^ (b as u64)).rotate_left(27).wrapping_mul(K1);
        h2 = (h2 ^ (c as u64)).rotate_left(27).wrapping_mul(K2);
        h3 = (h3 ^ (d as u64)).rotate_left(27).wrapping_mul(K3);
    }
    for &x in rem {
        oob |= x >= limit;
        h0 = (h0 ^ (x as u64)).rotate_left(27).wrapping_mul(K0);
    }
    if oob {
        let bad = ids
            .iter()
            .copied()
            .find(|&id| id >= limit)
            .expect("scan found out-of-bounds row");
        return Err(Failure::Gather(format!(
            "Engram layer {layer}: engram table {layer} row {bad} is outside its {table_rows} \
             staged row(s)"
        )));
    }
    Ok(mix64(
        h0 ^ h1.rotate_left(13) ^ h2.rotate_left(29) ^ h3.rotate_left(47),
    ))
}

fn gather_direct(
    source: &mut RowSource,
    layer: u32,
    ids: &[i64],
    weight_dst: &mut [u8],
    scale_dst: &mut [u8],
    workers: usize,
    cancelled: &(dyn Fn() -> bool + Sync),
) -> std::result::Result<(), Failure> {
    source
        .stage_ids_parallel_into(ids, weight_dst, scale_dst, workers, cancelled)
        .map_err(|failure| {
            if cancelled() {
                Failure::Cancelled
            } else {
                Failure::Gather(format!("Engram layer {layer}: {failure:#}"))
            }
        })
}

fn wait_for_gathering(
    group: &CoopGroup,
    cancelled: &(dyn Fn() -> bool + Sync),
) -> std::result::Result<bool, Failure> {
    for _ in 0..256 {
        if cancelled() {
            return Err(Failure::Cancelled);
        }
        if group.ids_ready.load(Ordering::Acquire) {
            return Ok(true);
        }
        if group.closed.load(Ordering::Acquire) {
            return Ok(false);
        }
        std::hint::spin_loop();
    }
    let mut guard = group
        .mu
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    loop {
        match guard.phase {
            GroupPhase::Gathering => return Ok(true),
            GroupPhase::Aborted | GroupPhase::SingleRank => return Ok(false),
            GroupPhase::Accepting => {
                if cancelled() {
                    return Err(Failure::Cancelled);
                }
                let (next, _) = group
                    .cv
                    .wait_timeout(guard, HASH_WAIT_POLL)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                guard = next;
            }
        }
    }
}

#[cfg(test)]
mod test_hooks;
#[cfg(test)]
use test_hooks::{
    BoundedBarrier, BoundedSignal, WindowHookGuard, WindowTestHooks, TEST_HOOK_TIMEOUT,
};

struct TableCoalescer {
    layer: u32,
    counters: Arc<SharedGatherCounters>,
    sharers: AtomicUsize,
    next_id: AtomicU64,
    active: Mutex<Vec<Arc<CoopGroup>>>,
    ids_pool: Arc<Mutex<Vec<Vec<i64>>>>,
    helpers: OnceLock<CoopHelperPool>,
    #[cfg(test)]
    test_ids_join_barrier: OnceLock<Arc<std::sync::Barrier>>,
    #[cfg(test)]
    test_probe_chunk0_hook: OnceLock<Arc<dyn Fn() + Send + Sync>>,
    #[cfg(test)]
    test_window_hooks: Mutex<WindowTestHooks>,
    #[cfg(test)]
    test_join_cv: Condvar,
}

impl TableCoalescer {
    fn new(layer: u32, counters: Arc<SharedGatherCounters>) -> Self {
        Self {
            layer,
            counters,
            sharers: AtomicUsize::new(0),
            next_id: AtomicU64::new(1),
            active: Mutex::new(Vec::new()),
            ids_pool: Arc::new(Mutex::new(Vec::new())),
            helpers: OnceLock::new(),
            #[cfg(test)]
            test_ids_join_barrier: OnceLock::new(),
            #[cfg(test)]
            test_probe_chunk0_hook: OnceLock::new(),
            #[cfg(test)]
            test_window_hooks: Mutex::new(WindowTestHooks::default()),
            #[cfg(test)]
            test_join_cv: Condvar::new(),
        }
    }

    #[cfg(test)]
    fn wait_for_active_slots(&self, min_slots: usize) {
        let mut active = self
            .active
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let deadline = Instant::now() + TEST_HOOK_TIMEOUT;
        loop {
            let ready = active.iter().any(|g| {
                !g.closed.load(Ordering::Acquire)
                    && g.mu
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .slots
                        .len()
                        >= min_slots
            });
            if ready {
                return;
            }
            let rem = deadline.saturating_duration_since(Instant::now());
            assert!(
                !rem.is_zero(),
                "timed out waiting for active CoopGroup with {min_slots} slots"
            );
            let (next, _) = self
                .test_join_cv
                .wait_timeout(active, rem)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            active = next;
        }
    }

    fn wake_helpers(&self, group: &Arc<CoopGroup>) {
        if group.num_chunks <= 1 {
            return;
        }
        let pool = self.helpers.get_or_init(|| {
            CoopHelperPool::new(self.layer, COOP_TABLE_HELPERS, Arc::clone(&self.counters))
        });
        pool.dispatch(group);
    }

    fn remove_group(&self, group: &CoopGroup) {
        group.closed.store(true, Ordering::Release);
        {
            let mut active = self
                .active
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(pos) = active.iter().position(|g| g.id == group.id) {
                active.swap_remove(pos);
            }
        }
        if let Some(pool) = self.helpers.get() {
            pool.clear_if_id(group.id);
        }
    }

    fn take_ids_buf(&self, rows: usize) -> Vec<i64> {
        let mut pool = self
            .ids_pool
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut v = pool.pop().unwrap_or_default();
        drop(pool);
        v.clear();
        if v.capacity() < rows {
            // `reserve` is relative to `len`, which `clear()` just set to 0:
            // passing `rows` (not `rows - capacity`) guarantees capacity >= rows
            // in one allocation so `extend_from_slice` cannot reallocate again.
            v.reserve(rows);
        }
        v
    }

    fn return_ids_buf(&self, v: Vec<i64>) {
        return_ids_buf_to(&self.ids_pool, v);
    }
}

fn return_ids_buf_to(pool_mu: &Mutex<Vec<Vec<i64>>>, mut v: Vec<i64>) {
    if v.capacity().saturating_mul(std::mem::size_of::<i64>()) > 8 * 1024 * 1024 {
        return;
    }
    v.clear();
    let mut pool = pool_mu
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if pool.len() < 4 {
        pool.push(v);
    }
}

struct WindowMatch {
    spec_id: u64,
    start: usize,
    end: usize,
    tokens_hash: u64,
    tokens: Arc<[u32]>,
}

struct WindowKeyRef<'a> {
    spec_id: u64,
    start: usize,
    end: usize,
    tokens_hash: u64,
    tokens: &'a [u32],
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum GroupPhase {
    Accepting,
    Gathering,
    SingleRank,
    Aborted,
}

enum MatcherEnter {
    Accepting(IdMatcherGuard),
    AlreadyGathering,
    Closed,
}

struct IdMatcherGuard {
    group: Arc<CoopGroup>,
}

impl Drop for IdMatcherGuard {
    fn drop(&mut self) {
        let notify = {
            let mut inner = self
                .group
                .mu
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            inner.pending_matchers = inner.pending_matchers.saturating_sub(1);
            inner.pending_matchers == 0
        };
        if notify {
            self.group.cv.notify_all();
        }
    }
}

struct DstSlot {
    ptrs: SlotPtrs,
    leaving: bool,
    in_flight: usize,
    #[cfg(test)]
    joined_from: usize,
    helper_reads: u64,
    helper_faults: u64,
}

struct GroupInner {
    phase: GroupPhase,
    next_chunk: usize,
    pending_matchers: usize,
    slots: Vec<DstSlot>,
}

struct CoopGroup {
    id: u64,
    #[allow(dead_code)]
    layer: u32,
    rows: usize,
    chunk_rows: usize,
    track_faults: bool,
    #[allow(dead_code)]
    table_rows: u64,
    weight_row: usize,
    scale_row: usize,
    num_chunks: usize,
    window: Option<WindowMatch>,
    ids_hash_known: AtomicBool,
    ids_ready: AtomicBool,
    ids_hash: AtomicU64,
    ids_cell: OnceLock<Vec<i64>>,
    ids_pool: Option<Arc<Mutex<Vec<Vec<i64>>>>>,
    closed: AtomicBool,
    mu: Mutex<GroupInner>,
    cv: Condvar,
}

impl Drop for CoopGroup {
    fn drop(&mut self) {
        if let (Some(pool), Some(vec)) = (&self.ids_pool, self.ids_cell.take()) {
            return_ids_buf_to(pool, vec);
        }
    }
}

impl CoopGroup {
    #[allow(clippy::too_many_arguments)]
    fn new_window(
        id: u64,
        layer: u32,
        rows: usize,
        chunk_rows: usize,
        track_faults: bool,
        table_rows: u64,
        weight_row: usize,
        scale_row: usize,
        window: WindowMatch,
        leader: SlotPtrs,
        ids_pool: Option<Arc<Mutex<Vec<Vec<i64>>>>>,
    ) -> Self {
        let chunk_rows = chunk_rows.max(1);
        let num_chunks = rows.div_ceil(chunk_rows);
        let mut slots = Vec::with_capacity(4);
        slots.push(DstSlot {
            ptrs: leader,
            leaving: false,
            in_flight: 0,
            #[cfg(test)]
            joined_from: 0,
            helper_reads: 0,
            helper_faults: 0,
        });
        Self {
            id,
            layer,
            rows,
            chunk_rows,
            track_faults,
            table_rows,
            weight_row,
            scale_row,
            num_chunks,
            window: Some(window),
            ids_hash_known: AtomicBool::new(false),
            ids_ready: AtomicBool::new(false),
            ids_hash: AtomicU64::new(0),
            ids_cell: OnceLock::new(),
            ids_pool,
            closed: AtomicBool::new(false),
            mu: Mutex::new(GroupInner {
                phase: GroupPhase::Accepting,
                next_chunk: 0,
                pending_matchers: 0,
                slots,
            }),
            cv: Condvar::new(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn new_ids_accepting(
        id: u64,
        layer: u32,
        rows: usize,
        chunk_rows: usize,
        track_faults: bool,
        table_rows: u64,
        weight_row: usize,
        scale_row: usize,
        ids_hash: u64,
        leader: SlotPtrs,
        ids_pool: Option<Arc<Mutex<Vec<Vec<i64>>>>>,
    ) -> Self {
        let chunk_rows = chunk_rows.max(1);
        let num_chunks = rows.div_ceil(chunk_rows);
        let mut slots = Vec::with_capacity(4);
        slots.push(DstSlot {
            ptrs: leader,
            leaving: false,
            in_flight: 0,
            #[cfg(test)]
            joined_from: 0,
            helper_reads: 0,
            helper_faults: 0,
        });
        Self {
            id,
            layer,
            rows,
            chunk_rows,
            track_faults,
            table_rows,
            weight_row,
            scale_row,
            num_chunks,
            window: None,
            ids_hash_known: AtomicBool::new(true),
            ids_ready: AtomicBool::new(false),
            ids_hash: AtomicU64::new(ids_hash),
            ids_cell: OnceLock::new(),
            ids_pool,
            closed: AtomicBool::new(false),
            mu: Mutex::new(GroupInner {
                phase: GroupPhase::Accepting,
                next_chunk: 0,
                pending_matchers: 0,
                slots,
            }),
            cv: Condvar::new(),
        }
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn new_ids(
        id: u64,
        layer: u32,
        rows: usize,
        table_rows: u64,
        weight_row: usize,
        scale_row: usize,
        ids_hash: u64,
        ids: Vec<i64>,
        leader: SlotPtrs,
    ) -> Self {
        let chunk_rows = COOP_CHUNK_ROWS;
        let num_chunks = rows.div_ceil(chunk_rows);
        let mut slots = Vec::with_capacity(4);
        slots.push(DstSlot {
            ptrs: leader,
            leaving: false,
            in_flight: 0,
            #[cfg(test)]
            joined_from: 0,
            helper_reads: 0,
            helper_faults: 0,
        });
        let ids_cell = OnceLock::new();
        let _ = ids_cell.set(ids);
        Self {
            id,
            layer,
            rows,
            chunk_rows,
            track_faults: false,
            table_rows,
            weight_row,
            scale_row,
            num_chunks,
            window: None,
            ids_hash_known: AtomicBool::new(true),
            ids_ready: AtomicBool::new(true),
            ids_hash: AtomicU64::new(ids_hash),
            ids_cell,
            ids_pool: None,
            closed: AtomicBool::new(false),
            mu: Mutex::new(GroupInner {
                phase: GroupPhase::Gathering,
                next_chunk: 0,
                pending_matchers: 0,
                slots,
            }),
            cv: Condvar::new(),
        }
    }

    fn matches_window(
        &self,
        key: &WindowKeyRef<'_>,
        rows: usize,
        weight_row: usize,
        scale_row: usize,
    ) -> bool {
        self.rows == rows
            && self.weight_row == weight_row
            && self.scale_row == scale_row
            && self.window.as_ref().is_some_and(|w| {
                w.spec_id == key.spec_id
                    && w.tokens_hash == key.tokens_hash
                    && w.start == key.start
                    && w.end == key.end
                    && w.tokens.as_ref() == key.tokens
            })
    }

    #[inline]
    fn ids_hash_matches(&self, hash: u64) -> bool {
        self.ids_hash_known.load(Ordering::Acquire) && self.ids_hash.load(Ordering::Relaxed) == hash
    }

    fn ids_exact_match(&self, hash: u64, ids: &[i64]) -> bool {
        if !self.ids_ready.load(Ordering::Acquire) || self.ids_hash.load(Ordering::Relaxed) != hash
        {
            return false;
        }
        self.ids_cell
            .get()
            .is_some_and(|saved| saved.as_slice() == ids)
    }

    #[inline]
    fn ids_ref(&self) -> Option<&[i64]> {
        self.ids_cell.get().map(Vec::as_slice)
    }

    fn try_enter_id_matcher(group: &Arc<Self>) -> MatcherEnter {
        let mut inner = group
            .mu
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match inner.phase {
            GroupPhase::Accepting => {
                inner.pending_matchers += 1;
                MatcherEnter::Accepting(IdMatcherGuard {
                    group: Arc::clone(group),
                })
            }
            GroupPhase::Gathering => MatcherEnter::AlreadyGathering,
            GroupPhase::SingleRank | GroupPhase::Aborted => MatcherEnter::Closed,
        }
    }

    /// Attempts to reserve a follower slot on this group.
    ///
    /// `TableCoalescer::wait_for_active_slots` (`#[cfg(test)]`) sleeps on
    /// `TableCoalescer::test_join_cv`; every caller that adds a follower via
    /// `try_join` (currently only `stage_window`) must notify `test_join_cv`
    /// under `#[cfg(test)]` immediately after a `Some(_)` return.
    fn try_join(&self, ptrs: SlotPtrs) -> Option<(usize, usize)> {
        let mut inner = self
            .mu
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match inner.phase {
            GroupPhase::Accepting | GroupPhase::Gathering => {}
            GroupPhase::SingleRank | GroupPhase::Aborted => return None,
        }
        if inner.slots.len() >= MAX_GROUP_RANKS || inner.next_chunk >= self.num_chunks {
            return None;
        }
        let idx = inner.slots.len();
        let joined_from = inner.next_chunk;
        inner.slots.push(DstSlot {
            ptrs,
            leaving: false,
            in_flight: 0,
            #[cfg(test)]
            joined_from,
            helper_reads: 0,
            helper_faults: 0,
        });
        Some((idx, joined_from))
    }

    fn publish_window_ids(
        &self,
        ids_hash: u64,
        ids: Vec<i64>,
        allow_solo_probe: bool,
    ) -> std::result::Result<bool, Vec<i64>> {
        let mut inner = self
            .mu
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let has_peers =
            inner.slots.iter().filter(|s| !s.leaving).count() > 1 || inner.pending_matchers > 0;
        if !has_peers && !allow_solo_probe {
            inner.phase = GroupPhase::SingleRank;
            inner.next_chunk = self.num_chunks;
            self.closed.store(true, Ordering::Release);
            drop(inner);
            self.cv.notify_all();
            return Err(ids);
        }
        let _ = self.ids_cell.set(ids);
        self.ids_hash.store(ids_hash, Ordering::Relaxed);
        self.ids_hash_known.store(true, Ordering::Release);
        inner.phase = GroupPhase::Gathering;
        self.ids_ready.store(true, Ordering::Release);
        drop(inner);
        self.cv.notify_all();
        Ok(has_peers)
    }

    fn publish_ids_and_await_matchers(
        &self,
        ids: Vec<i64>,
        cancelled: &(dyn Fn() -> bool + Sync),
    ) -> bool {
        let mut inner = self
            .mu
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let _ = self.ids_cell.set(ids);
        inner.phase = GroupPhase::Gathering;
        self.ids_ready.store(true, Ordering::Release);
        self.cv.notify_all();
        if inner.pending_matchers > 0 {
            let deadline = Instant::now() + ID_MATCHER_WAIT_CAP;
            while inner.pending_matchers > 0 && !cancelled() {
                let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                    break;
                };
                if rem.is_zero() {
                    break;
                }
                let (next, _) = self
                    .cv
                    .wait_timeout(inner, rem)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                inner = next;
            }
        }
        inner.slots.len() > 1 || inner.pending_matchers > 0
    }

    fn has_peers(&self) -> bool {
        let inner = self
            .mu
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        inner.slots.len() > 1 || inner.pending_matchers > 0
    }

    fn try_close_if_solo(&self) -> Option<usize> {
        let mut inner = self
            .mu
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if inner.slots.len() == 1 && inner.slots[0].in_flight == 0 && inner.pending_matchers == 0 {
            let done_chunks = inner.next_chunk;
            inner.phase = GroupPhase::SingleRank;
            inner.next_chunk = self.num_chunks;
            self.closed.store(true, Ordering::Release);
            drop(inner);
            self.cv.notify_all();
            Some(done_chunks)
        } else {
            None
        }
    }

    fn abort_hash_phase(&self) {
        self.closed.store(true, Ordering::Release);
        let mut inner = self
            .mu
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if inner.phase == GroupPhase::Accepting {
            inner.phase = GroupPhase::Aborted;
            inner.next_chunk = self.num_chunks;
        }
        drop(inner);
        self.cv.notify_all();
    }

    fn claim_next_chunk(&self) -> Option<ChunkWork<'_>> {
        let mut inner = self
            .mu
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if inner.phase != GroupPhase::Gathering {
            return None;
        }
        let chunk_idx = inner.next_chunk;
        if chunk_idx >= self.num_chunks {
            self.closed.store(true, Ordering::Release);
            return None;
        }
        inner.next_chunk = chunk_idx + 1;
        let mut count = 0usize;
        let mut slot_indices = [0usize; MAX_GROUP_RANKS];
        let mut w_dsts = [0usize; MAX_GROUP_RANKS];
        let mut s_dsts = [0usize; MAX_GROUP_RANKS];
        let mut w_src = 0usize;
        let mut s_src = 0usize;
        for (idx, slot) in inner.slots.iter_mut().enumerate() {
            if !slot.leaving {
                if count == 0 {
                    w_src = slot.ptrs.w_src;
                    s_src = slot.ptrs.s_src;
                }
                slot.in_flight += 1;
                slot_indices[count] = idx;
                w_dsts[count] = slot.ptrs.w_dst;
                s_dsts[count] = slot.ptrs.s_dst;
                count += 1;
            }
        }
        if count == 0 {
            // Every participant cancelled; drain remaining indices.
            inner.next_chunk = self.num_chunks;
            self.closed.store(true, Ordering::Release);
            return None;
        }
        if inner.next_chunk >= self.num_chunks {
            self.closed.store(true, Ordering::Release);
        }
        Some(ChunkWork {
            group: self,
            chunk_idx,
            count,
            slot_indices,
            w_src,
            s_src,
            w_dsts,
            s_dsts,
            credit_helper_reads: 0,
            credit_helper_faults: 0,
        })
    }

    #[cfg(test)]
    fn missed_prefix_chunks(&self, slot_idx: usize) -> std::ops::Range<usize> {
        let inner = self
            .mu
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        0..inner.slots[slot_idx].joined_from
    }

    fn finish_slot_and_take_stats(&self, slot_idx: usize) -> (u64, u64) {
        let mut inner = self
            .mu
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        inner.slots[slot_idx].leaving = true;
        while inner.slots[slot_idx].in_flight > 0 {
            inner = self
                .cv
                .wait(inner)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        let slot = &mut inner.slots[slot_idx];
        (
            std::mem::take(&mut slot.helper_reads),
            std::mem::take(&mut slot.helper_faults),
        )
    }

    fn leave_and_drain(&self, slot_idx: usize) {
        let mut inner = self
            .mu
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        inner.slots[slot_idx].leaving = true;
        while inner.slots[slot_idx].in_flight > 0 {
            inner = self
                .cv
                .wait(inner)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }
}

struct ChunkWork<'a> {
    group: &'a CoopGroup,
    chunk_idx: usize,
    count: usize,
    slot_indices: [usize; MAX_GROUP_RANKS],
    w_src: usize,
    s_src: usize,
    w_dsts: [usize; MAX_GROUP_RANKS],
    s_dsts: [usize; MAX_GROUP_RANKS],
    credit_helper_reads: u64,
    credit_helper_faults: u64,
}

impl Drop for ChunkWork<'_> {
    fn drop(&mut self) {
        let mut notify = false;
        {
            let mut inner = self
                .group
                .mu
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if self.count > 0 && (self.credit_helper_reads > 0 || self.credit_helper_faults > 0) {
                let first = &mut inner.slots[self.slot_indices[0]];
                first.helper_reads += self.credit_helper_reads;
                first.helper_faults += self.credit_helper_faults;
            }
            for &idx in &self.slot_indices[..self.count] {
                let slot = &mut inner.slots[idx];
                slot.in_flight -= 1;
                if slot.in_flight == 0
                    && (slot.leaving || inner.next_chunk >= self.group.num_chunks)
                {
                    notify = true;
                }
            }
        }
        if notify {
            self.group.cv.notify_all();
        }
    }
}

struct SlotLeaveGuard<'a> {
    group: &'a CoopGroup,
    slot_idx: usize,
    armed: bool,
}

impl<'a> SlotLeaveGuard<'a> {
    fn new(group: &'a CoopGroup, slot_idx: usize) -> Self {
        Self {
            group,
            slot_idx,
            armed: true,
        }
    }

    fn finish_and_drop(mut self) {
        self.group.leave_and_drain(self.slot_idx);
        self.armed = false;
    }

    /// Disarm after [`CoopGroup::finish_slot_and_take_stats`] has already
    /// marked the slot leaving and drained `in_flight == 0`.
    #[inline]
    fn disarm(mut self) {
        self.armed = false;
    }
}

impl Drop for SlotLeaveGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.group.leave_and_drain(self.slot_idx);
        }
    }
}

struct HashPhaseGuard<'a> {
    table: &'a TableCoalescer,
    group: &'a CoopGroup,
    active: bool,
}

impl Drop for HashPhaseGuard<'_> {
    fn drop(&mut self) {
        if self.active {
            self.group.abort_hash_phase();
            self.table.remove_group(self.group);
        }
    }
}

fn execute_chunk(group: &CoopGroup, work: &ChunkWork<'_>) -> (u64, u64) {
    let start = work.chunk_idx * group.chunk_rows;
    let end = (start + group.chunk_rows).min(group.rows);
    let n = end - start;
    if n == 0 || work.count == 0 {
        return (0, 0);
    }
    let ids = &group.ids_ref().expect("ids published in Gathering")[start..end];
    let w_row = group.weight_row;
    let s_row = group.scale_row;
    let w_off = start * w_row;
    let s_off = start * s_row;
    let mut wd = [std::ptr::null_mut::<u8>(); MAX_GROUP_RANKS];
    let mut sd = [std::ptr::null_mut::<u8>(); MAX_GROUP_RANKS];
    for k in 0..work.count {
        wd[k] = (work.w_dsts[k] + w_off) as *mut u8;
        sd[k] = (work.s_dsts[k] + s_off) as *mut u8;
    }
    // SAFETY: `claim_next_chunk` incremented `in_flight` on every slot in
    // `work.slot_indices[..work.count]`, and `SlotLeaveGuard` guarantees no
    // participating rank returns or frees its `RowSource` or staging slice
    // until `in_flight == 0`. `work.w_src`/`work.s_src` came from slot
    // `slot_indices[0]`, every `chunk_idx` is unique so `[start..end)` never
    // aliases any concurrent worker, and every ID in `ids` was validated
    // `< table_rows` before `Phase::Gathering`.
    unsafe {
        gather_kdst(
            ids,
            work.w_src as *const u8,
            work.s_src as *const u8,
            &wd[..work.count],
            &sd[..work.count],
            w_row,
            s_row,
        );
    }
    (n as u64, (n * work.count) as u64)
}

/// Persistent per-table helper threads that assist with cooperative chunk
/// stealing when a `CoopGroup` enters `Phase::Gathering`.
struct CoopHelperPool {
    shared: Arc<CoopPoolShared>,
    _threads: Vec<std::thread::JoinHandle<()>>,
}

struct CoopPoolShared {
    counters: Arc<SharedGatherCounters>,
    epoch: AtomicU64,
    last_dispatched_id: AtomicU64,
    shutdown: AtomicBool,
    sleeping: AtomicUsize,
    current: Mutex<Option<Arc<CoopGroup>>>,
    cv: Condvar,
}

impl CoopHelperPool {
    fn new(layer: u32, count: usize, counters: Arc<SharedGatherCounters>) -> Self {
        let shared = Arc::new(CoopPoolShared {
            counters,
            epoch: AtomicU64::new(0),
            last_dispatched_id: AtomicU64::new(0),
            shutdown: AtomicBool::new(false),
            sleeping: AtomicUsize::new(0),
            current: Mutex::new(None),
            cv: Condvar::new(),
        });
        let mut threads = Vec::with_capacity(count);
        for i in 0..count {
            let sh = Arc::clone(&shared);
            if let Ok(handle) = std::thread::Builder::new()
                .name(format!("engram-{layer}-coop-{i}"))
                .spawn(move || coop_helper_loop(sh))
            {
                threads.push(handle);
            }
        }
        Self {
            shared,
            _threads: threads,
        }
    }

    fn dispatch(&self, group: &Arc<CoopGroup>) {
        // Fast lock-free short-circuit for ranks 1..K after rank 0 dispatched
        // this monotonic `group.id`, avoiding contention on `current` while
        // waking helper threads are reading it.
        if self.shared.last_dispatched_id.load(Ordering::Acquire) == group.id {
            return;
        }
        {
            let mut cur = self
                .shared
                .current
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if cur.as_ref().is_some_and(|g| g.id == group.id) {
                self.shared
                    .last_dispatched_id
                    .store(group.id, Ordering::Release);
                return;
            }
            *cur = Some(Arc::clone(group));
            self.shared
                .last_dispatched_id
                .store(group.id, Ordering::Release);
        }
        self.shared.epoch.fetch_add(1, Ordering::SeqCst);
        if self.shared.sleeping.load(Ordering::SeqCst) > 0 {
            let _guard = self
                .shared
                .current
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            self.shared.cv.notify_all();
        }
    }

    fn clear_if_id(&self, group_id: u64) {
        let mut cur = self
            .shared
            .current
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if cur.as_ref().is_some_and(|g| g.id == group_id) {
            *cur = None;
        }
    }
}

impl Drop for CoopHelperPool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::SeqCst);
        {
            let mut cur = self
                .shared
                .current
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            *cur = None;
        }
        self.shared.cv.notify_all();
    }
}

fn coop_helper_loop(shared: Arc<CoopPoolShared>) {
    let mut seen = 0u64;
    loop {
        let mut spins = 0u32;
        let next_epoch = loop {
            let e = shared.epoch.load(Ordering::Acquire);
            if e != seen {
                break e;
            }
            if shared.shutdown.load(Ordering::Acquire) {
                return;
            }
            if spins < HELPER_SPIN_ITERS {
                spins += 1;
                std::hint::spin_loop();
                continue;
            }
            let mut guard = shared
                .current
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            shared.sleeping.fetch_add(1, Ordering::SeqCst);
            let woke = loop {
                let e2 = shared.epoch.load(Ordering::SeqCst);
                if e2 != seen {
                    break Some(e2);
                }
                if shared.shutdown.load(Ordering::SeqCst) {
                    break None;
                }
                guard = shared
                    .cv
                    .wait(guard)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            };
            shared.sleeping.fetch_sub(1, Ordering::Relaxed);
            drop(guard);
            match woke {
                Some(e2) => break e2,
                None => return,
            }
        };
        seen = next_epoch;
        let group = {
            shared
                .current
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone()
        };
        let Some(group) = group else {
            continue;
        };
        while let Some(mut work) = group.claim_next_chunk() {
            let faults_before = if group.track_faults {
                thread_major_faults()
            } else {
                0
            };
            let (unique_rows, fanned_rows) = execute_chunk(&group, &work);
            work.credit_helper_reads = unique_rows;
            if group.track_faults {
                work.credit_helper_faults = thread_major_faults().saturating_sub(faults_before);
            }
            // Credit cooperative stats strictly before `drop(work)` releases
            // `group.mu` (`in_flight -> 0`), establishing happens-before with
            // every rank's `finish_slot_and_take_stats` / `leave_and_drain`.
            shared
                .counters
                .rows_read_once
                .fetch_add(unique_rows, Ordering::Relaxed);
            shared
                .counters
                .rows_fanned_out
                .fetch_add(fanned_rows, Ordering::Relaxed);
            drop(work);
        }
        // Release completed group reference so `Arc<CoopGroup>` frees promptly.
        let mut cur = shared
            .current
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if cur
            .as_ref()
            .is_some_and(|g| g.id == group.id && g.closed.load(Ordering::Acquire))
        {
            *cur = None;
        }
    }
}

/// Gather `ids` once from `(w_src, s_src)` and fan out to `w_dsts`/`s_dsts`.
///
/// SAFETY: every non-negative ID in `ids` must be in-bounds of `(w_src, s_src)`
/// for `(w_row, s_row)`; each `w_dsts[k]` / `s_dsts[k]` must point to a valid,
/// non-overlapping writable region of `ids.len() * w_row` / `ids.len() * s_row`
/// bytes.
unsafe fn gather_kdst(
    ids: &[i64],
    w_src: *const u8,
    s_src: *const u8,
    w_dsts: &[*mut u8],
    s_dsts: &[*mut u8],
    w_row: usize,
    s_row: usize,
) {
    debug_assert_eq!(w_dsts.len(), s_dsts.len());
    if ids.is_empty() || w_dsts.is_empty() {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if w_row == 256 && s_row == 8 && has_avx2() {
        if w_dsts.len() == 1 && (w_dsts[0] as usize).is_multiple_of(32) {
            // SAFETY: AVX2 checked above; destination is 32-byte aligned;
            // caller guarantees source/dest bounds and disjointness.
            unsafe { gather_1dst_256x8_avx2(ids, w_src, s_src, w_dsts[0], s_dsts[0]) };
            return;
        }
        // SAFETY: AVX2 checked above; caller guarantees bounds and disjointness.
        unsafe { gather_kdst_256x8_tiled_avx2(ids, w_src, s_src, w_dsts, s_dsts) };
        return;
    }
    // Generic fallback for non-(256, 8) geometries or non-AVX2 hosts.
    for (i, &id) in ids.iter().enumerate() {
        let wo = i * w_row;
        let so = i * s_row;
        if id < 0 {
            for (&wd, &sd) in w_dsts.iter().zip(s_dsts.iter()) {
                // SAFETY: caller guarantees `ids.len() * w_row` / `s_row` writable.
                unsafe {
                    std::ptr::write_bytes(wd.add(wo), 0, w_row);
                    std::ptr::write_bytes(sd.add(so), 0, s_row);
                }
            }
        } else {
            let r = id as usize;
            let sw = r * w_row;
            let ss = r * s_row;
            for (&wd, &sd) in w_dsts.iter().zip(s_dsts.iter()) {
                // SAFETY: caller guarantees `r` is in-bounds and non-overlapping.
                unsafe {
                    std::ptr::copy_nonoverlapping(w_src.add(sw), wd.add(wo), w_row);
                    std::ptr::copy_nonoverlapping(s_src.add(ss), sd.add(so), s_row);
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_avx2() -> bool {
    static CACHED: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    match CACHED.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let yes = std::arch::is_x86_feature_detected!("avx2");
            CACHED.store(if yes { 2 } else { 1 }, Ordering::Relaxed);
            yes
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn prefetch_256x8(w_src: *const u8, s_src: *const u8, id: i64) {
    use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
    if id >= 0 {
        let r = id as usize;
        // SAFETY: caller validated `0 <= r < table_rows`.
        unsafe {
            let wp = w_src.add(r * 256).cast::<i8>();
            _mm_prefetch(wp, _MM_HINT_T0);
            _mm_prefetch(wp.add(64), _MM_HINT_T0);
            _mm_prefetch(wp.add(128), _MM_HINT_T0);
            _mm_prefetch(wp.add(192), _MM_HINT_T0);
            _mm_prefetch(s_src.add(r * 8).cast::<i8>(), _MM_HINT_T0);
        }
    }
}

/// Direct single-destination AVX2 non-temporal gather for uncontested `K == 1`
/// chunks (matches `ember-core::engram::source`'s fast loop with zero tile).
///
/// SAFETY: caller guarantees AVX2, 32-byte alignment of `w_dst`, validated
/// `ids`, and non-overlapping source/dest ranges.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn gather_1dst_256x8_avx2(
    ids: &[i64],
    w_src: *const u8,
    s_src: *const u8,
    w_dst: *mut u8,
    s_dst: *mut u8,
) {
    use std::arch::x86_64::{
        __m256i, _mm256_loadu_si256, _mm256_setzero_si256, _mm256_stream_si256, _mm_sfence,
    };
    let n = ids.len();
    for i in 0..n.min(PREFETCH_LOOKAHEAD) {
        // SAFETY: `i < n` and IDs were validated.
        unsafe { prefetch_256x8(w_src, s_src, *ids.get_unchecked(i)) };
    }
    let zero = _mm256_setzero_si256();
    for i in 0..n {
        if i + PREFETCH_LOOKAHEAD < n {
            // SAFETY: `i + PREFETCH_LOOKAHEAD < n`.
            unsafe { prefetch_256x8(w_src, s_src, *ids.get_unchecked(i + PREFETCH_LOOKAHEAD)) };
        }
        // SAFETY: `i < n`; `w_dst` is 32-byte aligned and `i * 256` preserves alignment.
        unsafe {
            let id = *ids.get_unchecked(i);
            let dp = w_dst.add(i * 256).cast::<__m256i>();
            if id < 0 {
                for v in 0..8 {
                    _mm256_stream_si256(dp.add(v), zero);
                }
                std::ptr::write_unaligned(s_dst.add(i * 8).cast::<u64>(), 0);
            } else {
                let r = id as usize;
                let sp = w_src.add(r * 256).cast::<__m256i>();
                for v in 0..8 {
                    _mm256_stream_si256(dp.add(v), _mm256_loadu_si256(sp.add(v)));
                }
                let sc = std::ptr::read_unaligned(s_src.add(r * 8).cast::<u64>());
                std::ptr::write_unaligned(s_dst.add(i * 8).cast::<u64>(), sc);
            }
        }
    }
    _mm_sfence();
}

/// L1-tiled cooperative 1-load → `K`-NT-store gather (`64` rows = `16 KiB`
/// stack tile, zero heap slab).
///
/// SAFETY: caller guarantees AVX2, validated `ids`, and non-overlapping
/// source/dest ranges covering `ids.len() * 256` / `ids.len() * 8` bytes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn gather_kdst_256x8_tiled_avx2(
    ids: &[i64],
    w_src: *const u8,
    s_src: *const u8,
    w_dsts: &[*mut u8],
    s_dsts: &[*mut u8],
) {
    use std::arch::x86_64::{
        __m256i, _mm256_loadu_si256, _mm256_setzero_si256, _mm256_storeu_si256,
        _mm256_stream_si256, _mm_sfence,
    };
    let mut tile_w = [[0u8; 256]; L1_TILE_ROWS];
    let mut tile_s = [0u64; L1_TILE_ROWS];
    let zero = _mm256_setzero_si256();
    let total = ids.len();
    let mut used_nt = false;
    let mut pos = 0usize;
    while pos < total {
        let n = L1_TILE_ROWS.min(total - pos);
        for i in 0..n.min(PREFETCH_LOOKAHEAD) {
            // SAFETY: `pos + i < total` and IDs were validated.
            unsafe { prefetch_256x8(w_src, s_src, *ids.get_unchecked(pos + i)) };
        }
        for i in 0..n {
            if pos + i + PREFETCH_LOOKAHEAD < total {
                // SAFETY: `pos + i + PREFETCH_LOOKAHEAD < total`.
                unsafe {
                    prefetch_256x8(
                        w_src,
                        s_src,
                        *ids.get_unchecked(pos + i + PREFETCH_LOOKAHEAD),
                    );
                }
            }
            // SAFETY: `i < n <= L1_TILE_ROWS`, `pos + i < total`, non-negative
            // IDs are validated `< table_rows`.
            unsafe {
                let id = *ids.get_unchecked(pos + i);
                let tp = tile_w.get_unchecked_mut(i).as_mut_ptr().cast::<__m256i>();
                if id < 0 {
                    for v in 0..8 {
                        _mm256_storeu_si256(tp.add(v), zero);
                    }
                    *tile_s.get_unchecked_mut(i) = 0;
                } else {
                    let r = id as usize;
                    let sp = w_src.add(r * 256).cast::<__m256i>();
                    for v in 0..8 {
                        _mm256_storeu_si256(tp.add(v), _mm256_loadu_si256(sp.add(v)));
                    }
                    *tile_s.get_unchecked_mut(i) =
                        std::ptr::read_unaligned(s_src.add(r * 8).cast::<u64>());
                }
            }
        }
        let bytes = n * 256;
        let tp = tile_w.as_ptr().cast::<u8>();
        let sp = tile_s.as_ptr().cast::<u8>();
        for (&wd, &sd) in w_dsts.iter().zip(s_dsts.iter()) {
            // SAFETY: `pos * 256 + bytes <= total * 256`, non-overlapping with stack tile.
            unsafe {
                let dp = wd.add(pos * 256);
                if (dp as usize).is_multiple_of(32) {
                    used_nt = true;
                    let mut off = 0usize;
                    while off + 128 <= bytes {
                        let s = tp.add(off).cast::<__m256i>();
                        let d = dp.add(off).cast::<__m256i>();
                        let v0 = _mm256_loadu_si256(s);
                        let v1 = _mm256_loadu_si256(s.add(1));
                        let v2 = _mm256_loadu_si256(s.add(2));
                        let v3 = _mm256_loadu_si256(s.add(3));
                        _mm256_stream_si256(d, v0);
                        _mm256_stream_si256(d.add(1), v1);
                        _mm256_stream_si256(d.add(2), v2);
                        _mm256_stream_si256(d.add(3), v3);
                        off += 128;
                    }
                } else {
                    std::ptr::copy_nonoverlapping(tp, dp, bytes);
                }
                std::ptr::copy_nonoverlapping(sp, sd.add(pos * 8), n * 8);
            }
        }
        pos += n;
    }
    if used_nt {
        _mm_sfence();
    }
}

#[inline]
fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Fast 4-lane unrolled pre-filter hash for `[i64]` row-ID slices (test helper
/// matching [`validate_and_hash_ids`]).
#[cfg(test)]
fn hash_i64_slice(ids: &[i64]) -> u64 {
    const K0: u64 = 0x9e37_79b9_7f4a_7c15;
    const K1: u64 = 0xbf58_476d_1ce4_e5b9;
    const K2: u64 = 0x94d0_49bb_1331_11eb;
    const K3: u64 = 0xd6e8_feb8_6659_fd93;
    let mut h0 = (ids.len() as u64).wrapping_mul(K0);
    let mut h1 = K1;
    let mut h2 = K2;
    let mut h3 = K3;
    let (chunks, rem) = ids.as_chunks::<4>();
    for &[a, b, c, d] in chunks {
        h0 = (h0 ^ (a as u64)).rotate_left(27).wrapping_mul(K0);
        h1 = (h1 ^ (b as u64)).rotate_left(27).wrapping_mul(K1);
        h2 = (h2 ^ (c as u64)).rotate_left(27).wrapping_mul(K2);
        h3 = (h3 ^ (d as u64)).rotate_left(27).wrapping_mul(K3);
    }
    for &x in rem {
        h0 = (h0 ^ (x as u64)).rotate_left(27).wrapping_mul(K0);
    }
    mix64(h0 ^ h1.rotate_left(13) ^ h2.rotate_left(29) ^ h3.rotate_left(47))
}

/// Fast 4-lane unrolled pre-filter hash for `[u32]` token slices. Always
/// paired with exact full-slice equality before joining a group.
fn hash_u32_slice(tokens: &[u32]) -> u64 {
    const K0: u64 = 0x9e37_79b9_7f4a_7c15;
    const K1: u64 = 0xbf58_476d_1ce4_e5b9;
    let mut h0 = (tokens.len() as u64).wrapping_mul(K0);
    let mut h1 = K1;
    let (chunks, rem) = tokens.as_chunks::<4>();
    for &[a, b, c, d] in chunks {
        let ab = u64::from(a) | (u64::from(b) << 32);
        let cd = u64::from(c) | (u64::from(d) << 32);
        h0 = (h0 ^ ab).rotate_left(27).wrapping_mul(K0);
        h1 = (h1 ^ cd).rotate_left(27).wrapping_mul(K1);
    }
    for &x in rem {
        h0 = (h0 ^ u64::from(x)).rotate_left(27).wrapping_mul(K0);
    }
    mix64(h0 ^ h1.rotate_left(17))
}

fn encode_hash_spec(catalog: &EngramCatalog, table: &EngramTable) -> Vec<u8> {
    let cap = 64
        + catalog.token_map.len() * 4
        + table.hash.orders.len() * 4
        + (table.hash.multipliers.len() + table.hash.primes.len() + table.hash.offsets.len()) * 8
        + table.staged.as_ref().map_or(0, |s| s.len() * 4);
    let mut out = Vec::with_capacity(cap);
    out.extend_from_slice(&catalog.pad_token_id.to_le_bytes());
    out.extend_from_slice(&(catalog.compressed_vocabulary as u64).to_le_bytes());
    out.extend_from_slice(&(catalog.token_map.len() as u64).to_le_bytes());
    for &v in &catalog.token_map {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out.extend_from_slice(&table.layer.to_le_bytes());
    out.extend_from_slice(&table.rows.to_le_bytes());
    out.push(u8::from(!matches!(
        table.row_layout,
        EngramRowLayout::SpanLocal
    )));
    out.extend_from_slice(&table.selected.first_row.to_le_bytes());
    out.extend_from_slice(&table.selected.rows.to_le_bytes());
    match &table.staged {
        None => out.push(0),
        Some(cols) => {
            out.push(1);
            out.extend_from_slice(&(cols.len() as u64).to_le_bytes());
            for &c in cols.iter() {
                out.extend_from_slice(&c.to_le_bytes());
            }
        }
    }
    out.extend_from_slice(&table.hash.method.wire().to_le_bytes());
    out.extend_from_slice(&(table.hash.orders.len() as u64).to_le_bytes());
    for &o in &table.hash.orders {
        out.extend_from_slice(&o.to_le_bytes());
    }
    out.extend_from_slice(&(table.hash.multipliers.len() as u64).to_le_bytes());
    for &m in &table.hash.multipliers {
        out.extend_from_slice(&m.to_le_bytes());
    }
    out.extend_from_slice(&(table.hash.primes.len() as u64).to_le_bytes());
    for &p in &table.hash.primes {
        out.extend_from_slice(&p.to_le_bytes());
    }
    out.extend_from_slice(&(table.hash.offsets.len() as u64).to_le_bytes());
    for &o in &table.hash.offsets {
        out.extend_from_slice(&o.to_le_bytes());
    }
    out
}

#[cfg(test)]
mod tests;
