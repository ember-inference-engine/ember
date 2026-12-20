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
            Arc::clone(
                map.entry(key)
                    .or_insert_with(|| Arc::new(TableCoalescer::new(key.layer))),
            )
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
    fn new(layer: u32) -> Self {
        Self {
            layer,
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
        let pool = self
            .helpers
            .get_or_init(|| CoopHelperPool::new(self.layer, COOP_TABLE_HELPERS));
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
    epoch: AtomicU64,
    last_dispatched_id: AtomicU64,
    shutdown: AtomicBool,
    sleeping: AtomicUsize,
    current: Mutex<Option<Arc<CoopGroup>>>,
    cv: Condvar,
}

impl CoopHelperPool {
    fn new(layer: u32, count: usize) -> Self {
        let shared = Arc::new(CoopPoolShared {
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
            let (unique_rows, _) = execute_chunk(&group, &work);
            work.credit_helper_reads = unique_rows;
            if group.track_faults {
                work.credit_helper_faults = thread_major_faults().saturating_sub(faults_before);
            }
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
mod tests {
    use std::path::PathBuf;
    use std::sync::Barrier;

    use ember_core::engram::{
        Encoding, EngramCatalog, EngramRowLayout, EngramTable, HashGeometry, HashMethod, PlaneRef,
        RowSource, SelectedSpan, TableBuffers,
    };

    use super::*;
    use crate::engram_delivery::{
        process_job_with_state, process_prefetch_job, CoalesceHint, EngramGatherCounters,
        ErrorSlots, HashWindowJob, Job, JobIds, MailboxGeometry, PrefetchJob, PrefetchSlot,
        PrefetchWorkerSetup, Stats, WaitPredictor, WorkerSetup,
    };

    struct TempDir(PathBuf);
    impl TempDir {
        fn new(tag: &str) -> Self {
            static SEQ: AtomicU64 = AtomicU64::new(0);
            let id = SEQ.fetch_add(1, Ordering::Relaxed);
            let p = std::env::temp_dir().join(format!(
                "ember-coop-gather-{tag}-{}-{id}",
                std::process::id()
            ));
            std::fs::create_dir_all(&p).expect("create temp dir");
            Self(p)
        }
    }
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn synth_planes(rows: usize, w: usize, s: usize, seed: u8) -> (Vec<u8>, Vec<u8>) {
        let mut weights = vec![0u8; rows * w];
        let mut scales = vec![0u8; rows * s];
        for r in 0..rows {
            let tag = (r as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ u64::from(seed);
            let ws = &mut weights[r * w..(r + 1) * w];
            for (i, b) in ws.iter_mut().enumerate() {
                *b = ((tag >> ((i & 7) * 8)) as u8).wrapping_add(i as u8);
            }
            let ss = &mut scales[r * s..(r + 1) * s];
            for (i, b) in ss.iter_mut().enumerate() {
                *b = ((tag >> (((i + 3) & 7) * 8)) as u8) ^ 0xA5 ^ (i as u8);
            }
        }
        (weights, scales)
    }

    fn mapped_source(
        dir: &TempDir,
        name: &str,
        layer: u32,
        rows: usize,
        w: usize,
        s: usize,
        seed: u8,
    ) -> RowSource {
        let (weights, scales) = synth_planes(rows, w, s, seed);
        let path = dir.0.join(name);
        let mut bytes = Vec::with_capacity(weights.len() + scales.len());
        bytes.extend_from_slice(&weights);
        bytes.extend_from_slice(&scales);
        std::fs::write(&path, &bytes).expect("write mapped test file");
        let file = std::fs::File::open(&path).expect("open mapped test file");
        let src = RowSource::mapped(
            layer,
            rows as u64,
            w as u64,
            s as u64,
            PlaneRef {
                offset: 0,
                bytes: weights.len() as u64,
            },
            PlaneRef {
                offset: weights.len() as u64,
                bytes: scales.len() as u64,
            },
            file,
        )
        .expect("mapped source");
        src.mapped_weights().unwrap().mark_populated();
        src
    }

    fn synth_catalog(layer: u32, rank: u32, rows: u64, heads: usize) -> EngramCatalog {
        let token_map: Vec<u32> = (0..256u32).map(|t| (t * 7 + 3) % 199).collect();
        let per_head = rows / heads as u64;
        let primes = vec![per_head.saturating_sub(1).max(3) | 1; heads];
        let mut offsets = Vec::with_capacity(heads);
        let mut orders = Vec::with_capacity(heads);
        let mut acc = 0u64;
        for (h, &prime) in primes.iter().enumerate() {
            offsets.push(acc);
            acc += prime;
            orders.push(2 + (h * 3 / heads) as u32);
        }
        let table = EngramTable {
            layer,
            rows,
            width: 256,
            scale_block: 32,
            encoding: Encoding::Fp8E4m3E8m0,
            weights: PlaneRef {
                offset: 0,
                bytes: rows * 256,
            },
            scales: PlaneRef {
                offset: rows * 256,
                bytes: rows * 8,
            },
            hash: HashGeometry {
                method: HashMethod::XorModulo,
                orders,
                multipliers: vec![131, 257, 521, 1031],
                primes,
                offsets,
            },
            buffers: TableBuffers::default(),
            selected: SelectedSpan {
                rank,
                first_row: 0,
                rows,
            },
            global_scale: 1.0,
            row_layout: EngramRowLayout::SpanLocal,
            staged: None,
        };
        EngramCatalog {
            token_map,
            pad_token_id: 2,
            compressed_vocabulary: 199,
            tables: vec![table],
        }
    }

    fn test_geometry(heads: usize, tokens: usize, w: usize, s: usize) -> MailboxGeometry {
        let row_capacity = tokens * heads;
        let scale_offset = row_capacity * w;
        MailboxGeometry {
            ring_va: 0,
            ring_words: row_capacity + 1,
            weight_va: 0,
            scale_va: 0,
            row_capacity,
            heads,
            weight_row: w,
            scale_row: s,
            scale_offset,
            staging_bytes: scale_offset + row_capacity * s,
        }
    }

    #[test]
    fn intern_hash_spec_ignores_rank_and_distinguishes_every_hash_field() {
        let coord = SharedEngramGather::default();
        let cat_r0 = synth_catalog(1, 0, 2048, 24);
        let cat_r3 = synth_catalog(1, 3, 2048, 24);
        let id0 = coord.intern_hash_spec(&cat_r0, &cat_r0.tables[0]);
        let id3 = coord.intern_hash_spec(&cat_r3, &cat_r3.tables[0]);
        assert_eq!(id0, id3, "SpanLocal selected.rank must not split spec_id");

        let mut diff_pad = cat_r0.clone();
        diff_pad.pad_token_id = 5;
        assert_ne!(id0, coord.intern_hash_spec(&diff_pad, &diff_pad.tables[0]));

        let mut diff_map = cat_r0.clone();
        diff_map.token_map[10] ^= 1;
        assert_ne!(id0, coord.intern_hash_spec(&diff_map, &diff_map.tables[0]));

        let mut diff_layout = cat_r0.clone();
        diff_layout.tables[0].row_layout = EngramRowLayout::HeadPartitioned;
        assert_ne!(
            id0,
            coord.intern_hash_spec(&diff_layout, &diff_layout.tables[0])
        );

        let mut diff_first = cat_r0.clone();
        diff_first.tables[0].selected.first_row = 64;
        assert_ne!(
            id0,
            coord.intern_hash_spec(&diff_first, &diff_first.tables[0])
        );

        let mut diff_staged = cat_r0.clone();
        diff_staged.tables[0].staged = Some(vec![0, 1, 2, 3, 4, 5].into_boxed_slice());
        assert_ne!(
            id0,
            coord.intern_hash_spec(&diff_staged, &diff_staged.tables[0])
        );

        let mut diff_offset = cat_r0.clone();
        diff_offset.tables[0].hash.offsets[0] += 1;
        assert_ne!(
            id0,
            coord.intern_hash_spec(&diff_offset, &diff_offset.tables[0])
        );
    }

    #[test]
    fn four_ranks_coalesce_hash_window_bit_exact_with_single_backing_pass() {
        const TABLE_ROWS: usize = 4096;
        const HEADS: usize = 24;
        const TOKENS: usize = 512; // 12,288 compact rows (6 chunks of 2,048)
        const COMPACT_ROWS: usize = TOKENS * HEADS;
        let dir = TempDir::new("4rank-win");
        let base = mapped_source(&dir, "l1.bin", 1, TABLE_ROWS, 256, 8, 0x3C);
        let key = base.shared_backing_key().unwrap();
        let prompt: Arc<[u32]> = Arc::from(
            (0..TOKENS + 3)
                .map(|i| (mix64(i as u64 + 7) as u32) % 256)
                .collect::<Vec<_>>(),
        );
        let cat_ref = Arc::new(synth_catalog(1, 0, TABLE_ROWS as u64, HEADS));
        let hasher_ref = Arc::new(cat_ref.tables[0].compile_hasher(&cat_ref).unwrap());
        let mut ref_src = base.fork_readers().unwrap();
        let mut ref_ids = Vec::new();
        hasher_ref
            .hash_window_u32_into_i64(
                &cat_ref,
                &cat_ref.tables[0],
                &prompt,
                3,
                3 + TOKENS,
                &mut ref_ids,
            )
            .unwrap();
        let mut ref_w = vec![0u8; COMPACT_ROWS * 256];
        let mut ref_s = vec![0u8; COMPACT_ROWS * 8];
        ref_src
            .stage_ids_parallel_into(&ref_ids, &mut ref_w, &mut ref_s, 4, &|| false)
            .unwrap();

        let coord = Arc::new(SharedEngramGather::default());
        let geometry = test_geometry(HEADS, TOKENS, 256, 8);
        let barrier = Arc::new(Barrier::new(4));
        let mut regs = Vec::new();
        let mut handles = Vec::new();
        for r in 0..4u32 {
            let c = synth_catalog(1, r, TABLE_ROWS as u64, HEADS);
            let spec_id = coord.intern_hash_spec(&c, &c.tables[0]);
            let (h, reg) = coord.register_table(key, Some(spec_id));
            handles.push(h);
            regs.push(reg);
        }
        // Hold the leader before `publish_window_ids` until all 4 ranks have
        // joined the active `CoopGroup`, avoiding OS-preemption races under
        // parallel CI load when `num_chunks < WINDOW_SOLO_PROBE_MIN_CHUNKS`.
        handles[0]
            .table
            .test_window_hooks
            .lock()
            .unwrap()
            .join_before_publish = Some(Arc::new(BoundedBarrier::new(4)));

        let results: Vec<(u64, Vec<u8>)> = std::thread::scope(|scope| {
            handles
                .into_iter()
                .enumerate()
                .map(|(rank, handle)| {
                    let b = Arc::clone(&barrier);
                    let p = Arc::clone(&prompt);
                    let mut src = base.fork_readers().unwrap();
                    scope.spawn(move || {
                        let cat = Arc::new(synth_catalog(1, rank as u32, TABLE_ROWS as u64, HEADS));
                        let hasher = Arc::new(cat.tables[0].compile_hasher(&cat).unwrap());
                        let mut staging = vec![0xEEu8; geometry.staging_bytes];
                        let slot = Arc::new(PrefetchSlot::new(staging.as_mut_ptr() as usize));
                        assert!(slot.arm(1));
                        let mut setup = PrefetchWorkerSetup {
                            layer: 1,
                            geometry,
                            prefetch: Vec::new(),
                            gather: Arc::new(EngramGatherCounters::default()),
                            shared: Some(handle),
                            before_gather: None,
                        };
                        let job = Job {
                            sequence: 0,
                            rows: COMPACT_ROWS,
                            generation: 0,
                            frame: 0,
                            cancel_generation: 0,
                            ids: Some(JobIds::HashWindow(HashWindowJob {
                                catalog: cat,
                                hasher,
                                layer: 1,
                                tokens: p,
                                start: 3,
                                end: 3 + TOKENS,
                                expected_rows: COMPACT_ROWS,
                            })),
                            prefetch: Some(PrefetchJob {
                                slot: Arc::clone(&slot),
                                generation: 1,
                            }),
                            coalesce: CoalesceHint::Auto,
                        };
                        let mut h_sc = Vec::new();
                        b.wait();
                        process_prefetch_job(
                            &mut src,
                            &mut setup,
                            &job,
                            job.prefetch.as_ref().unwrap(),
                            &mut h_sc,
                        )
                        .expect("prefetch job ok");
                        (src.stats.row_reads, staging)
                    })
                })
                .collect::<Vec<_>>()
                .into_iter()
                .map(|j| j.join().unwrap())
                .collect()
        });

        for (rank, (_, buf)) in results.iter().enumerate() {
            assert_eq!(&buf[..ref_w.len()], ref_w.as_slice(), "rank {rank} weights");
            assert_eq!(
                &buf[geometry.scale_offset..geometry.scale_offset + ref_s.len()],
                ref_s.as_slice(),
                "rank {rank} scales"
            );
        }
        let total_reads: u64 = results.iter().map(|(r, _)| *r).sum();
        assert!(
            total_reads < (COMPACT_ROWS * 4) as u64,
            "expected cooperative coalescing to cut total reads below 4x ({total_reads} vs {})",
            COMPACT_ROWS * 4
        );
        let st = coord.stats();
        assert_eq!(
            st.follower_joins, 3,
            "expected all 3 followers to join: {st:?}"
        );
        assert_eq!(st.hash_skipped, 3);
        drop(regs);
    }

    #[test]
    fn late_captured_follower_joins_remaining_chunks_and_fills_prefix_bit_exact() {
        const TABLE_ROWS: usize = 2048;
        const ROWS: usize = COOP_CHUNK_ROWS * 4; // 8,192 rows = 4 chunks
        let dir = TempDir::new("late-cap");
        let base = mapped_source(&dir, "l1.bin", 1, TABLE_ROWS, 256, 8, 0x71);
        let key = base.shared_backing_key().unwrap();
        let ids: Vec<i64> = (0..ROWS)
            .map(|i| {
                if i % 19 == 0 {
                    -1
                } else {
                    (mix64(i as u64 + 1) as usize % TABLE_ROWS) as i64
                }
            })
            .collect();
        let mut ref_src = base.fork_readers().unwrap();
        let mut ref_w = vec![0u8; ROWS * 256];
        let mut ref_s = vec![0u8; ROWS * 8];
        ref_src
            .stage_ids_parallel_into(&ids, &mut ref_w, &mut ref_s, 2, &|| false)
            .unwrap();

        let coord = SharedEngramGather::default();
        let (h0, _r0) = coord.register_table(key, None);
        let (h1, _r1) = coord.register_table(key, None);

        // Manually construct a group where rank 0 already claimed chunk 0 and 1,
        // then rank 1 joins at chunk 2 and must fill prefix 0..2 locally.
        let mut s0 = base.fork_readers().unwrap();
        let mut s1 = base.fork_readers().unwrap();
        let mut w0 = vec![0xAAu8; ROWS * 256];
        let mut sc0 = vec![0xBBu8; ROWS * 8];
        let mut w1 = vec![0xCCu8; ROWS * 256];
        let mut sc1 = vec![0xDDu8; ROWS * 8];
        let p0 = snapshot_planes(&s0, ROWS, &w0, &sc0).unwrap();
        let p1 = snapshot_planes(&s1, ROWS, &w1, &sc1).unwrap();
        let group = CoopGroup::new_ids(
            99,
            1,
            ROWS,
            p0.table_rows,
            p0.weight_row,
            p0.scale_row,
            hash_i64_slice(&ids),
            ids.clone(),
            SlotPtrs::new(&p0, &mut w0, &mut sc0),
        );
        // Rank 0 executes chunks 0 and 1 solo.
        for _ in 0..2 {
            let work = group.claim_next_chunk().unwrap();
            let _ = execute_chunk(&group, &work);
            drop(work);
        }
        // Rank 1 joins late at chunk 2.
        let (slot1, joined1) = group
            .try_join(SlotPtrs::new(&p1, &mut w1, &mut sc1))
            .expect("late join succeeds");
        assert_eq!(joined1, 2);
        assert_eq!(group.missed_prefix_chunks(slot1), 0..2);
        std::thread::scope(|scope| {
            let g = &group;
            let t0 = scope.spawn(|| {
                let l = SlotLeaveGuard::new(g, 0);
                let r = h0
                    .participate(g, 0, 0, &p0, &mut w0, &mut sc0, &|| false)
                    .unwrap();
                l.disarm();
                r
            });
            let t1 = scope.spawn(|| {
                let l = SlotLeaveGuard::new(g, slot1);
                let r = h1
                    .participate(g, slot1, joined1, &p1, &mut w1, &mut sc1, &|| false)
                    .unwrap();
                l.disarm();
                r
            });
            let (r0, f0) = t0.join().unwrap();
            let (r1, f1) = t1.join().unwrap();
            s0.record_direct_gather_stats(r0, f0);
            s1.record_direct_gather_stats(r1, f1);
        });
        assert_eq!(w0, ref_w);
        assert_eq!(sc0, ref_s);
        assert_eq!(w1, ref_w);
        assert_eq!(sc1, ref_s);
        // Chunks 2 and 3 read once (4,096 rows) + rank 1 prefix 0..2 (4,096 rows)
        // = 8,192 rows during participate (plus 4,096 earlier for rank 0 = 12,288 vs 16,384).
        assert_eq!(
            s0.stats.row_reads + s1.stats.row_reads,
            (COOP_CHUNK_ROWS * 4) as u64
        );
    }

    #[test]
    fn distinct_backings_and_single_element_diffs_never_coalesce() {
        const ROWS: usize = 64;
        let dir = TempDir::new("distinct");
        let mut src_a = mapped_source(&dir, "a.bin", 1, ROWS, 256, 8, 0x11);
        let mut src_b = mapped_source(&dir, "b.bin", 1, ROWS, 256, 8, 0x22);
        let key_a = src_a.shared_backing_key().unwrap();
        let key_b = src_b.shared_backing_key().unwrap();
        assert_ne!(key_a, key_b);

        let coord = SharedEngramGather::default();
        let (ha, _ra) = coord.register_table(key_a, None);
        let (hb, _rb) = coord.register_table(key_b, None);
        let (ha, hb) = (ha.with_min_rows(4), hb.with_min_rows(4));
        let ids: Vec<i64> = vec![0, 1, -1, 5, 7, 9, 11, 13];
        let mut wa = vec![0u8; ids.len() * 256];
        let mut sa = vec![0u8; ids.len() * 8];
        let mut wb = vec![0u8; ids.len() * 256];
        let mut sb = vec![0u8; ids.len() * 8];
        ha.stage_ids(&mut src_a, 1, &ids, &mut wa, &mut sa, 1, &|| false)
            .unwrap();
        hb.stage_ids(&mut src_b, 1, &ids, &mut wb, &mut sb, 1, &|| false)
            .unwrap();
        assert_ne!(wa, wb);
        assert_eq!(coord.stats().groups_created, 0, "sharers == 1 stays direct");

        // Shared backing, single row-ID difference (-1 vs 0).
        let (ha2, _ra2) = coord.register_table(key_a, None);
        let ha2 = ha2.with_min_rows(4);
        let mut src_a2 = src_a.fork_readers().unwrap();
        let mut ids_diff = ids.clone();
        ids_diff[2] = 0;
        let mut wa2 = vec![0u8; ids.len() * 256];
        let mut sa2 = vec![0u8; ids.len() * 8];
        ha.stage_ids(&mut src_a, 1, &ids, &mut wa, &mut sa, 1, &|| false)
            .unwrap();
        ha2.stage_ids(&mut src_a2, 1, &ids_diff, &mut wa2, &mut sa2, 1, &|| false)
            .unwrap();
        assert_eq!(&wa[2 * 256..3 * 256], &[0u8; 256]);
        assert_ne!(&wa2[2 * 256..3 * 256], &[0u8; 256]);
        assert_eq!(coord.stats().follower_joins, 0);
    }

    #[test]
    fn wide_distinct_stage_ids_bypasses_to_direct_and_recycles_ids_pool() {
        const RANKS: usize = 4;
        const TABLE_ROWS: usize = 2048;
        const ROWS: usize = COOP_CHUNK_ROWS * 4;
        let dir = TempDir::new("wide-ids");
        let base = mapped_source(&dir, "l1.bin", 1, TABLE_ROWS, 256, 8, 0x33);
        let key = base.shared_backing_key().unwrap();

        let coord = SharedEngramGather::default();
        let mut regs = Vec::new();
        let mut handles = Vec::new();
        for _ in 0..RANKS {
            let (h, r) = coord.register_table(key, None);
            handles.push(h);
            regs.push(r);
        }

        // 1. Four distinct prompts via `stage_ids` (Wide DP4-EP4 captured
        //    fallback): every rank transitions to `SingleRank` and runs
        //    `gather_direct` without contending on `CoopHelperPool`.
        let distinct_ids: Vec<Vec<i64>> = (0..RANKS)
            .map(|r| {
                (0..ROWS)
                    .map(|i| {
                        (mix64(((r as u64 + 1) << 24) ^ (i as u64)) as usize % TABLE_ROWS) as i64
                    })
                    .collect()
            })
            .collect();
        let mut ref_w = Vec::new();
        let mut ref_s = Vec::new();
        let mut ref_src = base.fork_readers().unwrap();
        for ids in &distinct_ids {
            let mut w = vec![0u8; ROWS * 256];
            let mut s = vec![0u8; ROWS * 8];
            ref_src
                .stage_ids_parallel_into(ids, &mut w, &mut s, 2, &|| false)
                .unwrap();
            ref_w.push(w);
            ref_s.push(s);
        }

        let bar = Barrier::new(RANKS);
        let wide_out: Vec<(Vec<u8>, Vec<u8>)> = std::thread::scope(|scope| {
            let mut joins = Vec::new();
            for r in 0..RANKS {
                let mut src = base.fork_readers().unwrap();
                let h = &handles[r];
                let ids = &distinct_ids[r];
                let b = &bar;
                joins.push(scope.spawn(move || {
                    let mut w = vec![0xAAu8; ROWS * 256];
                    let mut s = vec![0xBBu8; ROWS * 8];
                    b.wait();
                    h.stage_ids(&mut src, 1, ids, &mut w, &mut s, 2, &|| false)
                        .unwrap();
                    (w, s)
                }));
            }
            joins.into_iter().map(|j| j.join().unwrap()).collect()
        });
        for r in 0..RANKS {
            assert_eq!(wide_out[r].0, ref_w[r], "wide rank {r} weights");
            assert_eq!(wide_out[r].1, ref_s[r], "wide rank {r} scales");
        }
        let wide_stats = coord.stats();
        assert_eq!(wide_stats.groups_created, 0);
        assert_eq!(wide_stats.follower_joins, 0);
        assert_eq!(wide_stats.direct_bypasses, RANKS as u64);

        // Force the coalescing schedule instead of relying on OS thread timing:
        // no rank can claim a chunk until every destination has joined.
        assert!(handles[0]
            .table
            .test_ids_join_barrier
            .set(Arc::new(Barrier::new(RANKS)))
            .is_ok());

        // 2. Four identical prompts via `stage_ids` (Narrow captured): ranks
        //    coalesce and recycle the `Vec<i64>` buffer back into `ids_pool`
        //    once the `CoopGroup` drops.
        handles[0]
            .table
            .ids_pool
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        let shared_ids = &distinct_ids[0];
        let bar2 = Barrier::new(RANKS);
        let narrow_out: Vec<(Vec<u8>, Vec<u8>, u64)> = std::thread::scope(|scope| {
            let mut joins = Vec::new();
            for h in &handles {
                let mut src = base.fork_readers().unwrap();
                let b = &bar2;
                joins.push(scope.spawn(move || {
                    let mut w = vec![0xCCu8; ROWS * 256];
                    let mut s = vec![0xDDu8; ROWS * 8];
                    b.wait();
                    h.stage_ids(&mut src, 1, shared_ids, &mut w, &mut s, 2, &|| false)
                        .unwrap();
                    (w, s, src.stats.row_reads)
                }));
            }
            joins.into_iter().map(|j| j.join().unwrap()).collect()
        });
        let total_reads: u64 = narrow_out.iter().map(|(_, _, rd)| *rd).sum();
        for (r, (w, s, _)) in narrow_out.iter().enumerate() {
            assert_eq!(*w, ref_w[0], "narrow captured rank {r} weights");
            assert_eq!(*s, ref_s[0], "narrow captured rank {r} scales");
        }
        assert!(
            total_reads < (RANKS * ROWS) as u64,
            "expected coalesced reads < {}, got {total_reads}",
            RANKS * ROWS
        );
        // Allow helper threads that cloned `Arc<CoopGroup>` to release it.
        let mut recycled = false;
        for _ in 0..2000 {
            if !handles[0]
                .table
                .ids_pool
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .is_empty()
            {
                recycled = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(
            recycled,
            "expected CoopGroup::drop to recycle ids buffer into ids_pool"
        );
        drop(regs);
    }

    #[test]
    fn follower_cancel_leader_cancel_leader_panic_and_oob_are_isolated() {
        const TABLE_ROWS: usize = 512;
        const HEADS: usize = 6;
        const TOKENS: usize = 8;
        const ROWS: usize = TOKENS * HEADS;
        let dir = TempDir::new("cancel-iso");
        let base = mapped_source(&dir, "l1.bin", 1, TABLE_ROWS, 256, 8, 0x55);
        let key = base.shared_backing_key().unwrap();
        let coord = Arc::new(SharedEngramGather::default());
        let cat = Arc::new(synth_catalog(1, 0, TABLE_ROWS as u64, HEADS));
        let hasher = Arc::new(cat.tables[0].compile_hasher(&cat).unwrap());
        let spec_id = coord.intern_hash_spec(&cat, &cat.tables[0]);
        let (h0, _r0) = coord.register_table(key, Some(spec_id));
        let (h1, _r1) = coord.register_table(key, Some(spec_id));
        let (h2, _r2) = coord.register_table(key, Some(spec_id));
        let (h0, h1, h2) = (
            h0.with_min_rows(16),
            h1.with_min_rows(16),
            h2.with_min_rows(16),
        );

        let ref_for = |p: &[u32]| -> Vec<u8> {
            let mut ids = Vec::new();
            hasher
                .hash_window_u32_into_i64(&cat, &cat.tables[0], p, 0, TOKENS, &mut ids)
                .unwrap();
            let mut s = base.fork_readers().unwrap();
            let mut w = vec![0u8; ROWS * 256];
            let mut sc = vec![0u8; ROWS * 8];
            s.stage_ids_parallel_into(&ids, &mut w, &mut sc, 1, &|| false)
                .unwrap();
            w
        };

        // 1) Follower 1 cancels while leader hashes; leader 0 and follower 2 succeed bit-exact.
        let p1: Arc<[u32]> = Arc::from((0..TOKENS as u32).collect::<Vec<_>>());
        let entered = Arc::new(AtomicBool::new(false));
        let release = Arc::new(AtomicBool::new(false));
        let f1_cancel = Arc::new(AtomicBool::new(false));
        let (w0, w2) = std::thread::scope(|scope| {
            let (e, rel, p, c, hs, hc) = (
                Arc::clone(&entered),
                Arc::clone(&release),
                Arc::clone(&p1),
                Arc::clone(&cat),
                Arc::clone(&hasher),
                h0.clone(),
            );
            let mut s0 = base.fork_readers().unwrap();
            let t0 = scope.spawn(move || {
                let mut w = vec![0u8; ROWS * 256];
                let mut sc = vec![0u8; ROWS * 8];
                let mut scratch = Vec::new();
                hc.stage_window(
                    &mut s0,
                    1,
                    &p,
                    0,
                    TOKENS,
                    ROWS,
                    &mut w,
                    &mut sc,
                    1,
                    &|| false,
                    &mut scratch,
                    |out| {
                        e.store(true, Ordering::Release);
                        while !rel.load(Ordering::Acquire) {
                            std::thread::sleep(Duration::from_millis(1));
                        }
                        hs.hash_window_u32_into_i64(&c, &c.tables[0], &p, 0, TOKENS, out)
                            .map_err(|err| Failure::Gather(err.to_string()))
                    },
                )
                .expect("leader succeeds");
                w
            });
            while !entered.load(Ordering::Acquire) {
                std::thread::yield_now();
            }
            let (fc, pa, hc1) = (Arc::clone(&f1_cancel), Arc::clone(&p1), h1.clone());
            let mut s1 = base.fork_readers().unwrap();
            let t1 = scope.spawn(move || {
                let mut w = vec![0u8; ROWS * 256];
                let mut sc = vec![0u8; ROWS * 8];
                let mut scratch = Vec::new();
                hc1.stage_window(
                    &mut s1,
                    1,
                    &pa,
                    0,
                    TOKENS,
                    ROWS,
                    &mut w,
                    &mut sc,
                    1,
                    &|| fc.load(Ordering::Acquire),
                    &mut scratch,
                    |_| unreachable!(),
                )
            });
            let (pb, hc2) = (Arc::clone(&p1), h2.clone());
            let mut s2 = base.fork_readers().unwrap();
            let t2 = scope.spawn(move || {
                let mut w = vec![0u8; ROWS * 256];
                let mut sc = vec![0u8; ROWS * 8];
                let mut scratch = Vec::new();
                hc2.stage_window(
                    &mut s2,
                    1,
                    &pb,
                    0,
                    TOKENS,
                    ROWS,
                    &mut w,
                    &mut sc,
                    1,
                    &|| false,
                    &mut scratch,
                    |_| unreachable!(),
                )
                .expect("follower 2 succeeds");
                w
            });
            h0.table.wait_for_active_slots(3);
            f1_cancel.store(true, Ordering::Release);
            assert!(matches!(t1.join().unwrap(), Err(Failure::Cancelled)));
            release.store(true, Ordering::Release);
            (t0.join().unwrap(), t2.join().unwrap())
        });
        let want1 = ref_for(&p1);
        assert_eq!(w0, want1);
        assert_eq!(w2, want1);

        // 2) Leader cancels during hash; waiting follower recovers cleanly.
        let p2: Arc<[u32]> = Arc::from((20..20 + TOKENS as u32).collect::<Vec<_>>());
        let entered2 = Arc::new(AtomicBool::new(false));
        let l_cancel = Arc::new(AtomicBool::new(false));
        let (l_res, f_w) = std::thread::scope(|scope| {
            let (e, lc, p, c, hs, hc) = (
                Arc::clone(&entered2),
                Arc::clone(&l_cancel),
                Arc::clone(&p2),
                Arc::clone(&cat),
                Arc::clone(&hasher),
                h0.clone(),
            );
            let mut s0 = base.fork_readers().unwrap();
            let t0 = scope.spawn(move || {
                let mut w = vec![0u8; ROWS * 256];
                let mut sc = vec![0u8; ROWS * 8];
                let mut scratch = Vec::new();
                hc.stage_window(
                    &mut s0,
                    1,
                    &p,
                    0,
                    TOKENS,
                    ROWS,
                    &mut w,
                    &mut sc,
                    1,
                    &|| lc.load(Ordering::Acquire),
                    &mut scratch,
                    |out| {
                        e.store(true, Ordering::Release);
                        while !lc.load(Ordering::Acquire) {
                            std::thread::sleep(Duration::from_millis(1));
                        }
                        hs.hash_window_u32_into_i64(&c, &c.tables[0], &p, 0, TOKENS, out)
                            .map_err(|err| Failure::Gather(err.to_string()))
                    },
                )
            });
            while !entered2.load(Ordering::Acquire) {
                std::thread::yield_now();
            }
            let (pf, cf, hsf, hcf) = (
                Arc::clone(&p2),
                Arc::clone(&cat),
                Arc::clone(&hasher),
                h1.clone(),
            );
            let mut s1 = base.fork_readers().unwrap();
            let t1 = scope.spawn(move || {
                let mut w = vec![0u8; ROWS * 256];
                let mut sc = vec![0u8; ROWS * 8];
                let mut scratch = Vec::new();
                hcf.stage_window(
                    &mut s1,
                    1,
                    &pf,
                    0,
                    TOKENS,
                    ROWS,
                    &mut w,
                    &mut sc,
                    1,
                    &|| false,
                    &mut scratch,
                    |out| {
                        hsf.hash_window_u32_into_i64(&cf, &cf.tables[0], &pf, 0, TOKENS, out)
                            .map_err(|err| Failure::Gather(err.to_string()))
                    },
                )
                .expect("follower recovers after leader cancel");
                w
            });
            h0.table.wait_for_active_slots(2);
            l_cancel.store(true, Ordering::Release);
            (t0.join().unwrap(), t1.join().unwrap())
        });
        assert!(matches!(l_res, Err(Failure::Cancelled)));
        assert_eq!(f_w, ref_for(&p2));

        // 3) Leader panics during hash; waiting follower recovers cleanly.
        let p3: Arc<[u32]> = Arc::from((40..40 + TOKENS as u32).collect::<Vec<_>>());
        let entered3 = Arc::new(AtomicBool::new(false));
        let release3 = Arc::new(AtomicBool::new(false));
        let recovered = std::thread::scope(|scope| {
            let (e, rel, p, hc) = (
                Arc::clone(&entered3),
                Arc::clone(&release3),
                Arc::clone(&p3),
                h0.clone(),
            );
            let mut s0 = base.fork_readers().unwrap();
            let t0 = scope.spawn(move || {
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let mut w = vec![0u8; ROWS * 256];
                    let mut sc = vec![0u8; ROWS * 8];
                    let mut scratch = Vec::new();
                    let _ = hc.stage_window(
                        &mut s0,
                        1,
                        &p,
                        0,
                        TOKENS,
                        ROWS,
                        &mut w,
                        &mut sc,
                        1,
                        &|| false,
                        &mut scratch,
                        |_| {
                            e.store(true, Ordering::Release);
                            while !rel.load(Ordering::Acquire) {
                                std::thread::sleep(Duration::from_millis(1));
                            }
                            panic!("synthetic leader panic");
                        },
                    );
                }))
            });
            while !entered3.load(Ordering::Acquire) {
                std::thread::yield_now();
            }
            let (pf, cf, hsf, hcf) = (
                Arc::clone(&p3),
                Arc::clone(&cat),
                Arc::clone(&hasher),
                h1.clone(),
            );
            let mut s1 = base.fork_readers().unwrap();
            let t1 = scope.spawn(move || {
                let mut w = vec![0u8; ROWS * 256];
                let mut sc = vec![0u8; ROWS * 8];
                let mut scratch = Vec::new();
                hcf.stage_window(
                    &mut s1,
                    1,
                    &pf,
                    0,
                    TOKENS,
                    ROWS,
                    &mut w,
                    &mut sc,
                    1,
                    &|| false,
                    &mut scratch,
                    |out| {
                        hsf.hash_window_u32_into_i64(&cf, &cf.tables[0], &pf, 0, TOKENS, out)
                            .map_err(|err| Failure::Gather(err.to_string()))
                    },
                )
                .expect("follower recovers after leader panic");
                w
            });
            h0.table.wait_for_active_slots(2);
            release3.store(true, Ordering::Release);
            assert!(t0.join().unwrap().is_err());
            t1.join().unwrap()
        });
        assert_eq!(recovered, ref_for(&p3));

        // 4) OOB row ID returns typed Failure::Gather cleanly.
        let mut bad_ids = vec![0i64; ROWS];
        bad_ids[5] = TABLE_ROWS as i64 + 3;
        let mut s0 = base.fork_readers().unwrap();
        let mut w0 = vec![0u8; ROWS * 256];
        let mut sc0 = vec![0u8; ROWS * 8];
        assert!(matches!(
            h0.stage_ids(&mut s0, 1, &bad_ids, &mut w0, &mut sc0, 1, &|| false),
            Err(Failure::Gather(_))
        ));
    }

    #[test]
    fn gather_kdst_handles_unaligned_dsts_dead_rows_and_generic_geometry() {
        let (w_plane, s_plane) = synth_planes(128, 256, 8, 0xA9);
        let ids: Vec<i64> = (0..135)
            .map(|i| if i % 7 == 0 { -1 } else { (i * 13) % 128 })
            .collect();
        let mut dst_w_raw = [
            vec![0xFFu8; ids.len() * 256 + 64],
            vec![0xFFu8; ids.len() * 256 + 64],
            vec![0xFFu8; ids.len() * 256 + 64],
        ];
        let mut dst_s_raw = [
            vec![0xFFu8; ids.len() * 8 + 16],
            vec![0xFFu8; ids.len() * 8 + 16],
            vec![0xFFu8; ids.len() * 8 + 16],
        ];
        let aligns = [0usize, 1, 17];
        let wd: Vec<*mut u8> = dst_w_raw
            .iter_mut()
            .zip(aligns)
            // SAFETY: `a < 64` and each buffer has `ids.len() * 256 + 64` bytes.
            .map(|(b, a)| unsafe { b.as_mut_ptr().add(a) })
            .collect();
        let sd: Vec<*mut u8> = dst_s_raw
            .iter_mut()
            .zip([0usize, 3, 5])
            // SAFETY: `a < 16` and each buffer has `ids.len() * 8 + 16` bytes.
            .map(|(b, a)| unsafe { b.as_mut_ptr().add(a) })
            .collect();
        // SAFETY: all IDs `< 128`, destinations cover `ids.len() * 256` / `8`.
        unsafe {
            gather_kdst(&ids, w_plane.as_ptr(), s_plane.as_ptr(), &wd, &sd, 256, 8);
        }
        for k in 0..3 {
            let w_out = &dst_w_raw[k][aligns[k]..aligns[k] + ids.len() * 256];
            let s_off = [0usize, 3, 5][k];
            let s_out = &dst_s_raw[k][s_off..s_off + ids.len() * 8];
            for (i, &id) in ids.iter().enumerate() {
                if id < 0 {
                    assert_eq!(&w_out[i * 256..(i + 1) * 256], &[0u8; 256]);
                    assert_eq!(&s_out[i * 8..(i + 1) * 8], &[0u8; 8]);
                } else {
                    let r = id as usize;
                    assert_eq!(
                        &w_out[i * 256..(i + 1) * 256],
                        &w_plane[r * 256..(r + 1) * 256]
                    );
                    assert_eq!(&s_out[i * 8..(i + 1) * 8], &s_plane[r * 8..(r + 1) * 8]);
                }
            }
        }
    }

    #[test]
    fn host_hashed_job_leaves_ring_consumed_untouched() {
        let geometry = test_geometry(4, 4, 8, 2);
        let (weights, scales) = synth_planes(32, 8, 2, 0x42);
        let mut source = RowSource::ram(1, 32, 8, 2, weights, scales).unwrap();
        let mut ring = vec![0i64; geometry.row_capacity + 1];
        let mut staging = [
            vec![0u8; geometry.staging_bytes],
            vec![0u8; geometry.staging_bytes],
        ];
        let flags = [
            std::sync::atomic::AtomicU32::new(0),
            std::sync::atomic::AtomicU32::new(0),
        ];
        let ring_consumed = Arc::new(AtomicU64::new(0));
        let mut setup = WorkerSetup {
            layer: 1,
            geometry,
            ring: ring.as_ptr() as usize,
            ring_flag: (&ring[geometry.row_capacity] as *const i64) as usize,
            staging_flag: [
                (&flags[0] as *const std::sync::atomic::AtomicU32) as usize,
                (&flags[1] as *const std::sync::atomic::AtomicU32) as usize,
            ],
            staging: Arc::new([
                AtomicUsize::new(staging[0].as_mut_ptr() as usize),
                AtomicUsize::new(staging[1].as_mut_ptr() as usize),
            ]),
            ring_consumed: Arc::clone(&ring_consumed),
            error: Arc::new(ErrorSlots::new()),
            stats: Arc::new([Stats::default(), Stats::default()]),
            prefetch: Vec::new(),
            gather: Arc::new(EngramGatherCounters::default()),
            shared: None,
            ring_timeout: Duration::from_secs(1),
            expire_ring_generation: None,
        };
        let cancel = AtomicU64::new(0);
        let mut scratch = Vec::new();
        let mut predictor = WaitPredictor::default();

        ring[..4].copy_from_slice(&[1, 2, -1, 4]);
        ring[geometry.row_capacity] = 9;
        process_job_with_state(
            &mut source,
            &mut setup,
            &Job {
                sequence: 9,
                rows: 4,
                generation: 3,
                frame: 0,
                cancel_generation: 0,
                ids: None,
                prefetch: None,
                coalesce: CoalesceHint::Auto,
            },
            &cancel,
            &mut scratch,
            &mut predictor,
            false,
        )
        .unwrap();
        assert_eq!(ring_consumed.load(Ordering::Acquire), 3);

        ring[geometry.row_capacity] = 999;
        process_job_with_state(
            &mut source,
            &mut setup,
            &Job {
                sequence: 10,
                rows: 4,
                generation: 4,
                frame: 1,
                cancel_generation: 0,
                ids: Some(JobIds::Ready(vec![5, 6, 7, -1])),
                prefetch: None,
                coalesce: CoalesceHint::Auto,
            },
            &cancel,
            &mut scratch,
            &mut predictor,
            false,
        )
        .unwrap();
        assert_eq!(ring_consumed.load(Ordering::Acquire), 3);
        assert_eq!(ring[geometry.row_capacity], 999);
    }

    #[test]
    #[ignore = "paired release benchmark for 4-rank DP4-EP4 cold prefill gather"]
    fn bench_dp4_ep4_cold_prefill_shared_gather() {
        use std::time::Instant;

        const RANKS: usize = 4;
        const TABLES: usize = 2;
        const HEADS: usize = 24;
        const TOKENS: usize = 4096;
        const COMPACT_ROWS: usize = TOKENS * HEADS; // 98,304 rows/table/rank = 24.75 MiB
                                                    // 8,388,608 rows * 264 B = 2,112 MiB/table (4,224 MiB total >> 384 MiB L3).
        const TABLE_ROWS: usize = 1 << 23;
        const VOCAB: u32 = 32_768;
        const W: usize = 256;
        const S: usize = 8;
        const WORKERS: usize = 4;
        const TRIALS: usize = 12;

        let dir = PathBuf::from("/cache/scratch/work")
            .join(format!("ember-bench-coop-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("scratch dir");

        let mut base_sources = Vec::with_capacity(TABLES);
        let mut catalogs = Vec::with_capacity(TABLES);
        let mut hashers = Vec::with_capacity(TABLES);
        for t in 0..TABLES {
            let layer = if t == 0 { 1u32 } else { 14u32 };
            let path = dir.join(format!("layer_{layer}.bin"));
            let w_bytes = TABLE_ROWS * W;
            let s_bytes = TABLE_ROWS * S;
            let mut file_w = std::fs::File::create(&path).expect("create backing");
            use std::io::Write;
            let mut chunk = vec![0u8; 4 * 1024 * 1024];
            let total = w_bytes + s_bytes;
            let mut written = 0usize;
            while written < total {
                let n = chunk.len().min(total - written);
                for page in (0..n).step_by(4096) {
                    let tag = ((written + page) as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
                        ^ u64::from(layer);
                    chunk[page..page + 8].copy_from_slice(&tag.to_le_bytes());
                }
                file_w.write_all(&chunk[..n]).expect("write chunk");
                written += n;
            }
            drop(file_w);
            let file = std::fs::File::open(&path).expect("open backing");
            let src = RowSource::mapped(
                layer,
                TABLE_ROWS as u64,
                W as u64,
                S as u64,
                PlaneRef {
                    offset: 0,
                    bytes: w_bytes as u64,
                },
                PlaneRef {
                    offset: w_bytes as u64,
                    bytes: s_bytes as u64,
                },
                file,
            )
            .expect("mapped source");
            src.mapped_weights().unwrap().mark_populated();
            let mut cat = synth_catalog(layer, 0, TABLE_ROWS as u64, HEADS);
            cat.token_map = (0..VOCAB)
                .map(|tok| tok.wrapping_mul(26_544_357) % 32_749)
                .collect();
            cat.compressed_vocabulary = 32_749;
            cat.tables[0].hash.multipliers = vec![
                0x2545_f491_4f6c_dd1d ^ u64::from(layer),
                0x9e37_79b9_7f4a_7c15,
                0xbf58_476d_1ce4_e5b9,
                0x94d0_49bb_1331_11eb,
            ];
            let cat = Arc::new(cat);
            let hasher = Arc::new(cat.tables[0].compile_hasher(&cat).expect("hasher"));
            base_sources.push(src);
            catalogs.push(cat);
            hashers.push(hasher);
        }

        let make_prompt = |seed: u64| -> Arc<[u32]> {
            let mut x = 0x1234_5678_9abc_def0u64 ^ (seed.wrapping_shl(20));
            Arc::from(
                (0..TOKENS + 3)
                    .map(|_| {
                        x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
                        (mix64(x) as u32) % VOCAB
                    })
                    .collect::<Vec<_>>(),
            )
        };

        let coord = Arc::new(SharedEngramGather::default());
        let mut regs = Vec::new();
        let mut handles: Vec<Vec<SharedTableHandle>> = vec![Vec::new(); RANKS];
        let mut srcs_a: Vec<Vec<RowSource>> = (0..RANKS).map(|_| Vec::new()).collect();
        let mut srcs_b: Vec<Vec<RowSource>> = (0..RANKS).map(|_| Vec::new()).collect();
        for r in 0..RANKS {
            for t in 0..TABLES {
                let key = base_sources[t].shared_backing_key().unwrap();
                let spec_id = coord.intern_hash_spec(&catalogs[t], &catalogs[t].tables[0]);
                let (h, reg) = coord.register_table(key, Some(spec_id));
                handles[r].push(h);
                regs.push(reg);
                srcs_a[r].push(base_sources[t].fork_readers().unwrap());
                srcs_b[r].push(base_sources[t].fork_readers().unwrap());
            }
        }
        let mut dw_a: Vec<Vec<Vec<u8>>> = (0..RANKS)
            .map(|_| (0..TABLES).map(|_| vec![0u8; COMPACT_ROWS * W]).collect())
            .collect();
        let mut ds_a: Vec<Vec<Vec<u8>>> = (0..RANKS)
            .map(|_| (0..TABLES).map(|_| vec![0u8; COMPACT_ROWS * S]).collect())
            .collect();
        let mut dw_b: Vec<Vec<Vec<u8>>> = (0..RANKS)
            .map(|_| (0..TABLES).map(|_| vec![0u8; COMPACT_ROWS * W]).collect())
            .collect();
        let mut ds_b: Vec<Vec<Vec<u8>>> = (0..RANKS)
            .map(|_| (0..TABLES).map(|_| vec![0u8; COMPACT_ROWS * S]).collect())
            .collect();
        let mut sc_a: Vec<Vec<Vec<i64>>> = (0..RANKS)
            .map(|_| {
                (0..TABLES)
                    .map(|_| Vec::with_capacity(COMPACT_ROWS))
                    .collect()
            })
            .collect();
        let mut sc_b: Vec<Vec<Vec<i64>>> = (0..RANKS)
            .map(|_| {
                (0..TABLES)
                    .map(|_| Vec::with_capacity(COMPACT_ROWS))
                    .collect()
            })
            .collect();

        let run_base_win = |prompts: &[Arc<[u32]>],
                            srcs: &mut [Vec<RowSource>],
                            dw: &mut [Vec<Vec<u8>>],
                            ds: &mut [Vec<Vec<u8>>],
                            sc: &mut [Vec<Vec<i64>>]|
         -> (f64, u64) {
            let barrier = Barrier::new(RANKS * TABLES);
            let (ms, reads) = std::thread::scope(|scope| {
                let mut joins = Vec::new();
                for (((r, rs), rdw), (rds, rsc)) in srcs
                    .iter_mut()
                    .enumerate()
                    .zip(dw.iter_mut())
                    .zip(ds.iter_mut().zip(sc.iter_mut()))
                {
                    let p = &prompts[r];
                    for (((t, src), w_out), (s_out, scratch)) in rs
                        .iter_mut()
                        .enumerate()
                        .zip(rdw.iter_mut())
                        .zip(rds.iter_mut().zip(rsc.iter_mut()))
                    {
                        let (cat, hasher, b) = (&catalogs[t], &hashers[t], &barrier);
                        joins.push(scope.spawn(move || {
                            let before = src.stats.row_reads;
                            b.wait();
                            let t0 = Instant::now();
                            hasher
                                .hash_window_u32_into_i64(
                                    cat,
                                    &cat.tables[0],
                                    p,
                                    3,
                                    3 + TOKENS,
                                    scratch,
                                )
                                .unwrap();
                            src.stage_ids_parallel_into(scratch, w_out, s_out, WORKERS, &|| false)
                                .unwrap();
                            (
                                t0.elapsed().as_secs_f64() * 1e3,
                                src.stats.row_reads - before,
                            )
                        }));
                    }
                }
                joins.into_iter().fold((0.0f64, 0u64), |(mx, rd), j| {
                    let (m, r) = j.join().unwrap();
                    (mx.max(m), rd + r)
                })
            });
            (ms, reads)
        };

        let run_cand_win = |prompts: &[Arc<[u32]>],
                            srcs: &mut [Vec<RowSource>],
                            dw: &mut [Vec<Vec<u8>>],
                            ds: &mut [Vec<Vec<u8>>],
                            sc: &mut [Vec<Vec<i64>>]|
         -> (f64, u64) {
            let barrier = Barrier::new(RANKS * TABLES);
            let (ms, reads) = std::thread::scope(|scope| {
                let mut joins = Vec::new();
                for (((r, rs), rdw), (rds, rsc)) in srcs
                    .iter_mut()
                    .enumerate()
                    .zip(dw.iter_mut())
                    .zip(ds.iter_mut().zip(sc.iter_mut()))
                {
                    let p = &prompts[r];
                    let rh = &handles[r];
                    for (((t, src), w_out), (s_out, scratch)) in rs
                        .iter_mut()
                        .enumerate()
                        .zip(rdw.iter_mut())
                        .zip(rds.iter_mut().zip(rsc.iter_mut()))
                    {
                        let layer = if t == 0 { 1u32 } else { 14u32 };
                        let (cat, hasher, handle, b) =
                            (&catalogs[t], &hashers[t], &rh[t], &barrier);
                        joins.push(scope.spawn(move || {
                            let before = src.stats.row_reads;
                            b.wait();
                            let t0 = Instant::now();
                            handle
                                .stage_window(
                                    src,
                                    layer,
                                    p,
                                    3,
                                    3 + TOKENS,
                                    COMPACT_ROWS,
                                    w_out,
                                    s_out,
                                    WORKERS,
                                    &|| false,
                                    scratch,
                                    |out| {
                                        hasher
                                            .hash_window_u32_into_i64(
                                                cat,
                                                &cat.tables[0],
                                                p,
                                                3,
                                                3 + TOKENS,
                                                out,
                                            )
                                            .map_err(|e| Failure::Gather(e.to_string()))
                                    },
                                )
                                .unwrap();
                            (
                                t0.elapsed().as_secs_f64() * 1e3,
                                src.stats.row_reads - before,
                            )
                        }));
                    }
                }
                joins.into_iter().fold((0.0f64, 0u64), |(mx, rd), j| {
                    let (m, r) = j.join().unwrap();
                    (mx.max(m), rd + r)
                })
            });
            (ms, reads)
        };

        let med = |vals: &[f64]| -> f64 {
            let mut v = vals.to_vec();
            v.sort_by(|a, b| a.total_cmp(b));
            0.5 * (v[v.len() / 2 - 1] + v[v.len() / 2])
        };

        // Warmup thread pools and verify exact byte parity on shared prompt.
        let p_check = vec![make_prompt(0); RANKS];
        let _ = run_base_win(&p_check, &mut srcs_a, &mut dw_a, &mut ds_a, &mut sc_a);
        let _ = run_cand_win(&p_check, &mut srcs_b, &mut dw_b, &mut ds_b, &mut sc_b);
        for r in 0..RANKS {
            for t in 0..TABLES {
                assert_eq!(dw_a[r][t], dw_b[r][t], "parity w r={r} t={t}");
                assert_eq!(ds_a[r][t], ds_b[r][t], "parity s r={r} t={t}");
            }
        }

        // Separate cold random prompt seeds per arm (ABBA order) so neither arm
        // warms CPU L3 cache for the other.
        let (mut narrow_a, mut narrow_b) = (Vec::new(), Vec::new());
        let (mut nr_a, mut nr_b) = (0u64, 0u64);
        for i in 0..TRIALS {
            let pa = vec![make_prompt((i * 2 + 10) as u64); RANKS];
            let pb = vec![make_prompt((i * 2 + 11) as u64); RANKS];
            if i % 2 == 0 {
                let (ma, ra) = run_base_win(&pa, &mut srcs_a, &mut dw_a, &mut ds_a, &mut sc_a);
                let (mb, rb) = run_cand_win(&pb, &mut srcs_b, &mut dw_b, &mut ds_b, &mut sc_b);
                narrow_a.push(ma);
                narrow_b.push(mb);
                nr_a += ra;
                nr_b += rb;
            } else {
                let (mb, rb) = run_cand_win(&pb, &mut srcs_b, &mut dw_b, &mut ds_b, &mut sc_b);
                let (ma, ra) = run_base_win(&pa, &mut srcs_a, &mut dw_a, &mut ds_a, &mut sc_a);
                narrow_a.push(ma);
                narrow_b.push(mb);
                nr_a += ra;
                nr_b += rb;
            }
        }

        // Captured mailbox (`stage_ids`, identical row IDs across 4 ranks): cold seeds, ABBA.
        let (mut cap_a, mut cap_b) = (Vec::new(), Vec::new());
        let (mut cr_a, mut cr_b) = (0u64, 0u64);
        for i in 0..TRIALS {
            let gen_table_ids = |seed: u64| -> Vec<Vec<i64>> {
                let p = make_prompt(seed);
                (0..TABLES)
                    .map(|t| {
                        let mut v = Vec::with_capacity(COMPACT_ROWS);
                        hashers[t]
                            .hash_window_u32_into_i64(
                                &catalogs[t],
                                &catalogs[t].tables[0],
                                &p,
                                3,
                                3 + TOKENS,
                                &mut v,
                            )
                            .unwrap();
                        v
                    })
                    .collect()
            };
            let ids_a = gen_table_ids(1000 + (i * 2) as u64);
            let ids_b = gen_table_ids(1001 + (i * 2) as u64);
            let run_ca = |srcs: &mut [Vec<RowSource>],
                          dw: &mut [Vec<Vec<u8>>],
                          ds: &mut [Vec<Vec<u8>>]|
             -> (f64, u64) {
                let bar = Barrier::new(RANKS * TABLES);
                std::thread::scope(|scope| {
                    let mut js = Vec::new();
                    for ((rs, rdw), rds) in srcs.iter_mut().zip(dw.iter_mut()).zip(ds.iter_mut()) {
                        for (((t, src), wo), so) in rs
                            .iter_mut()
                            .enumerate()
                            .zip(rdw.iter_mut())
                            .zip(rds.iter_mut())
                        {
                            let (ids, b) = (&ids_a[t], &bar);
                            js.push(scope.spawn(move || {
                                let before = src.stats.row_reads;
                                b.wait();
                                let t0 = Instant::now();
                                src.stage_ids_parallel_into(ids, wo, so, WORKERS, &|| false)
                                    .unwrap();
                                (
                                    t0.elapsed().as_secs_f64() * 1e3,
                                    src.stats.row_reads - before,
                                )
                            }));
                        }
                    }
                    js.into_iter().fold((0.0f64, 0u64), |(mx, rd), j| {
                        let (m, r) = j.join().unwrap();
                        (mx.max(m), rd + r)
                    })
                })
            };
            let run_cb = |srcs: &mut [Vec<RowSource>],
                          dw: &mut [Vec<Vec<u8>>],
                          ds: &mut [Vec<Vec<u8>>]|
             -> (f64, u64) {
                let bar = Barrier::new(RANKS * TABLES);
                std::thread::scope(|scope| {
                    let mut js = Vec::new();
                    for (((r, rs), rdw), rds) in srcs
                        .iter_mut()
                        .enumerate()
                        .zip(dw.iter_mut())
                        .zip(ds.iter_mut())
                    {
                        let rh = &handles[r];
                        for (((t, src), wo), so) in rs
                            .iter_mut()
                            .enumerate()
                            .zip(rdw.iter_mut())
                            .zip(rds.iter_mut())
                        {
                            let layer = if t == 0 { 1u32 } else { 14u32 };
                            let (ids, h, b) = (&ids_b[t], &rh[t], &bar);
                            js.push(scope.spawn(move || {
                                let before = src.stats.row_reads;
                                b.wait();
                                let t0 = Instant::now();
                                h.stage_ids(src, layer, ids, wo, so, WORKERS, &|| false)
                                    .unwrap();
                                (
                                    t0.elapsed().as_secs_f64() * 1e3,
                                    src.stats.row_reads - before,
                                )
                            }));
                        }
                    }
                    js.into_iter().fold((0.0f64, 0u64), |(mx, rd), j| {
                        let (m, r) = j.join().unwrap();
                        (mx.max(m), rd + r)
                    })
                })
            };
            if i % 2 == 0 {
                let (ma, ra) = run_ca(&mut srcs_a, &mut dw_a, &mut ds_a);
                let (mb, rb) = run_cb(&mut srcs_b, &mut dw_b, &mut ds_b);
                cap_a.push(ma);
                cap_b.push(mb);
                cr_a += ra;
                cr_b += rb;
            } else {
                let (mb, rb) = run_cb(&mut srcs_b, &mut dw_b, &mut ds_b);
                let (ma, ra) = run_ca(&mut srcs_a, &mut dw_a, &mut ds_a);
                cap_a.push(ma);
                cap_b.push(mb);
                cr_a += ra;
                cr_b += rb;
            }
        }

        // Wide DP4-EP4 (4 distinct prompts simultaneously): cold seeds, ABBA.
        let (mut wide_a, mut wide_b) = (Vec::new(), Vec::new());
        for i in 0..TRIALS {
            let pa: Vec<Arc<[u32]>> = (0..RANKS)
                .map(|r| make_prompt(5000 + (i * 8 + r) as u64))
                .collect();
            let pb: Vec<Arc<[u32]>> = (0..RANKS)
                .map(|r| make_prompt(5000 + (i * 8 + RANKS + r) as u64))
                .collect();
            if i % 2 == 0 {
                let (ma, _) = run_base_win(&pa, &mut srcs_a, &mut dw_a, &mut ds_a, &mut sc_a);
                let (mb, _) = run_cand_win(&pb, &mut srcs_b, &mut dw_b, &mut ds_b, &mut sc_b);
                wide_a.push(ma);
                wide_b.push(mb);
            } else {
                let (mb, _) = run_cand_win(&pb, &mut srcs_b, &mut dw_b, &mut ds_b, &mut sc_b);
                let (ma, _) = run_base_win(&pa, &mut srcs_a, &mut dw_a, &mut ds_a, &mut sc_a);
                wide_a.push(ma);
                wide_b.push(mb);
            }
        }

        // Wide DP4-EP4 distinct captured `stage_ids` (4 distinct prompts): cold seeds, ABBA.
        let (mut wide_cap_a, mut wide_cap_b) = (Vec::new(), Vec::new());
        for i in 0..TRIALS {
            let gen_distinct = |base_seed: u64| -> Vec<Vec<Vec<i64>>> {
                (0..RANKS)
                    .map(|r| {
                        let p = make_prompt(base_seed + r as u64);
                        (0..TABLES)
                            .map(|t| {
                                let mut v = Vec::with_capacity(COMPACT_ROWS);
                                hashers[t]
                                    .hash_window_u32_into_i64(
                                        &catalogs[t],
                                        &catalogs[t].tables[0],
                                        &p,
                                        3,
                                        3 + TOKENS,
                                        &mut v,
                                    )
                                    .unwrap();
                                v
                            })
                            .collect()
                    })
                    .collect()
            };
            let ids_a = gen_distinct(9000 + (i * 8) as u64);
            let ids_b = gen_distinct(9000 + (i * 8 + RANKS) as u64);
            let run_wca = |srcs: &mut [Vec<RowSource>],
                           dw: &mut [Vec<Vec<u8>>],
                           ds: &mut [Vec<Vec<u8>>]|
             -> f64 {
                let bar = Barrier::new(RANKS * TABLES);
                std::thread::scope(|scope| {
                    let mut js = Vec::new();
                    for (((r, rs), rdw), rds) in srcs
                        .iter_mut()
                        .enumerate()
                        .zip(dw.iter_mut())
                        .zip(ds.iter_mut())
                    {
                        for (((t, src), wo), so) in rs
                            .iter_mut()
                            .enumerate()
                            .zip(rdw.iter_mut())
                            .zip(rds.iter_mut())
                        {
                            let (ids, b) = (&ids_a[r][t], &bar);
                            js.push(scope.spawn(move || {
                                b.wait();
                                let t0 = Instant::now();
                                src.stage_ids_parallel_into(ids, wo, so, WORKERS, &|| false)
                                    .unwrap();
                                t0.elapsed().as_secs_f64() * 1e3
                            }));
                        }
                    }
                    js.into_iter()
                        .fold(0.0f64, |mx, j| mx.max(j.join().unwrap()))
                })
            };
            let run_wcb = |srcs: &mut [Vec<RowSource>],
                           dw: &mut [Vec<Vec<u8>>],
                           ds: &mut [Vec<Vec<u8>>]|
             -> f64 {
                let bar = Barrier::new(RANKS * TABLES);
                std::thread::scope(|scope| {
                    let mut js = Vec::new();
                    for (((r, rs), rdw), rds) in srcs
                        .iter_mut()
                        .enumerate()
                        .zip(dw.iter_mut())
                        .zip(ds.iter_mut())
                    {
                        let rh = &handles[r];
                        for (((t, src), wo), so) in rs
                            .iter_mut()
                            .enumerate()
                            .zip(rdw.iter_mut())
                            .zip(rds.iter_mut())
                        {
                            let layer = if t == 0 { 1u32 } else { 14u32 };
                            let (ids, h, b) = (&ids_b[r][t], &rh[t], &bar);
                            js.push(scope.spawn(move || {
                                b.wait();
                                let t0 = Instant::now();
                                h.stage_ids(src, layer, ids, wo, so, WORKERS, &|| false)
                                    .unwrap();
                                t0.elapsed().as_secs_f64() * 1e3
                            }));
                        }
                    }
                    js.into_iter()
                        .fold(0.0f64, |mx, j| mx.max(j.join().unwrap()))
                })
            };
            if i % 2 == 0 {
                wide_cap_a.push(run_wca(&mut srcs_a, &mut dw_a, &mut ds_a));
                wide_cap_b.push(run_wcb(&mut srcs_b, &mut dw_b, &mut ds_b));
            } else {
                wide_cap_b.push(run_wcb(&mut srcs_b, &mut dw_b, &mut ds_b));
                wide_cap_a.push(run_wca(&mut srcs_a, &mut dw_a, &mut ds_a));
            }
        }

        let (na, nb) = (med(&narrow_a), med(&narrow_b));
        let (ca, cb) = (med(&cap_a), med(&cap_b));
        let (wa, wb) = (med(&wide_a), med(&wide_b));
        let (wca, wcb) = (med(&wide_cap_a), med(&wide_cap_b));
        println!(
            "BENCH_NARROW_WINDOW trials={TRIALS} backing_mib=4224 chunk_tok={TOKENS} heads={HEADS} \
             base_med_ms={na:.3} cand_med_ms={nb:.3} speedup={:.2}x base_reads_avg={} cand_reads_avg={} \
             base_all={narrow_a:.2?} cand_all={narrow_b:.2?}",
            na / nb,
            nr_a / TRIALS as u64,
            nr_b / TRIALS as u64,
        );
        println!(
            "BENCH_NARROW_CAPTURED trials={TRIALS} base_med_ms={ca:.3} cand_med_ms={cb:.3} \
             speedup={:.2}x base_reads_avg={} cand_reads_avg={} \
             base_all={cap_a:.2?} cand_all={cap_b:.2?}",
            ca / cb,
            cr_a / TRIALS as u64,
            cr_b / TRIALS as u64,
        );
        println!(
            "BENCH_WIDE_DISTINCT trials={TRIALS} base_med_ms={wa:.3} cand_med_ms={wb:.3} \
             ratio={:.2}x base_all={wide_a:.2?} cand_all={wide_b:.2?}",
            wb / wa,
        );
        println!(
            "BENCH_WIDE_CAPTURED_DISTINCT trials={TRIALS} base_med_ms={wca:.3} cand_med_ms={wcb:.3} \
             ratio={:.2}x base_all={wide_cap_a:.2?} cand_all={wide_cap_b:.2?}",
            wcb / wca,
        );
        println!("BENCH_STATS {:?}", coord.stats());
        drop(regs);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn stage_window_solo_probe_coalesces_skewed_siblings_and_bypasses_wide_distinct() {
        const RANKS: usize = 4;
        const TABLE_ROWS: usize = 4096;
        const HEADS: usize = 24;
        const TOKENS: usize = 1024; // 24,576 rows = 12 COOP_CHUNK_ROWS chunks (>= WINDOW_SOLO_PROBE_MIN_CHUNKS)
        const ROWS: usize = TOKENS * HEADS;
        let dir = TempDir::new("stage-window-probe");
        let base = mapped_source(&dir, "l1.bin", 1, TABLE_ROWS, 256, 8, 0x3A);
        let key = base.shared_backing_key().unwrap();
        let coord = Arc::new(SharedEngramGather::default());
        let cat = Arc::new(synth_catalog(1, 0, TABLE_ROWS as u64, HEADS));
        let hasher = Arc::new(cat.tables[0].compile_hasher(&cat).unwrap());
        let spec_id = coord.intern_hash_spec(&cat, &cat.tables[0]);
        let mut handles = Vec::new();
        let mut regs = Vec::new();
        for _ in 0..RANKS {
            let (h, r) = coord.register_table(key, Some(spec_id));
            handles.push(h);
            regs.push(r);
        }

        // 1. Distinct Wide prompts across 4 ranks: each probes chunk 0, sees no
        //    matching sibling, closes as SingleRank (`direct_bypasses == 4`,
        //    `groups_created == 0`), and finishes bit-exact via `gather_direct`.
        let distinct_prompts: Vec<Arc<[u32]>> = (0..RANKS)
            .map(|r| {
                Arc::from(
                    (0..TOKENS as u32)
                        .map(|t| (r as u32) * 1000 + t + 7)
                        .collect::<Vec<_>>(),
                )
            })
            .collect();
        let ref_for = |p: &[u32]| -> (Vec<u8>, Vec<u8>) {
            let mut ids = Vec::new();
            hasher
                .hash_window_u32_into_i64(&cat, &cat.tables[0], p, 0, TOKENS, &mut ids)
                .unwrap();
            let mut s = base.fork_readers().unwrap();
            let mut w = vec![0u8; ROWS * 256];
            let mut sc = vec![0u8; ROWS * 8];
            s.stage_ids_parallel_into(&ids, &mut w, &mut sc, 2, &|| false)
                .unwrap();
            (w, sc)
        };
        let wide_refs: Vec<_> = distinct_prompts.iter().map(|p| ref_for(p)).collect();
        let bar = Barrier::new(RANKS);
        let wide_out: Vec<(Vec<u8>, Vec<u8>)> = std::thread::scope(|scope| {
            let mut joins = Vec::new();
            for (r, handle) in handles.iter().enumerate() {
                let h = handle.clone();
                let mut src = base.fork_readers().unwrap();
                let p = Arc::clone(&distinct_prompts[r]);
                let c = Arc::clone(&cat);
                let hs = Arc::clone(&hasher);
                let b = &bar;
                joins.push(scope.spawn(move || {
                    let mut w = vec![0xAAu8; ROWS * 256];
                    let mut sc = vec![0xBBu8; ROWS * 8];
                    let mut scratch = Vec::new();
                    b.wait();
                    h.stage_window(
                        &mut src,
                        1,
                        &p,
                        0,
                        TOKENS,
                        ROWS,
                        &mut w,
                        &mut sc,
                        2,
                        &|| false,
                        &mut scratch,
                        |out| {
                            hs.hash_window_u32_into_i64(&c, &c.tables[0], &p, 0, TOKENS, out)
                                .map_err(|err| Failure::Gather(err.to_string()))
                        },
                    )
                    .unwrap();
                    (w, sc)
                }));
            }
            joins.into_iter().map(|j| j.join().unwrap()).collect()
        });
        for r in 0..RANKS {
            assert_eq!(wide_out[r].0, wide_refs[r].0, "wide rank {r} weights");
            assert_eq!(wide_out[r].1, wide_refs[r].1, "wide rank {r} scales");
        }
        let wide_stats = coord.stats();
        assert_eq!(wide_stats.groups_created, 0);
        assert_eq!(wide_stats.follower_joins, 0);
        assert_eq!(wide_stats.direct_bypasses, RANKS as u64);

        // 2. Skewed Narrow siblings: leader finishes `hash_fn`, publishes solo
        //    (`has_peers == false`), and completes chunk 0 BEFORE any follower
        //    even calls `stage_window`, yet followers join during the 1-chunk
        //    solo probe (`follower_joins == RANKS - 1`, `groups_created == 1`,
        //    bit-exact outputs, and fewer unique backing reads than 4x solo).
        let shared = Arc::clone(&distinct_prompts[0]);
        let solo_probe_ready = Arc::new(BoundedSignal::new());
        {
            let mut hooks = handles[0].table.test_window_hooks.lock().unwrap();
            hooks.solo_probe_ready = Some(Arc::clone(&solo_probe_ready));
            hooks.solo_probe_join = Some(Arc::new(BoundedBarrier::new(RANKS)));
        }
        let narrow_out: Vec<(Vec<u8>, Vec<u8>, u64)> = std::thread::scope(|scope| {
            let mut joins = Vec::new();
            for (r, handle) in handles.iter().enumerate() {
                let h = handle.clone();
                let mut src = base.fork_readers().unwrap();
                let p = Arc::clone(&shared);
                let c = Arc::clone(&cat);
                let hs = Arc::clone(&hasher);
                let ready = Arc::clone(&solo_probe_ready);
                joins.push(scope.spawn(move || {
                    let mut w = vec![0xCCu8; ROWS * 256];
                    let mut sc = vec![0xDDu8; ROWS * 8];
                    let mut scratch = Vec::new();
                    if r > 0 {
                        ready.wait("solo_probe_ready");
                    }
                    h.stage_window(
                        &mut src,
                        1,
                        &p,
                        0,
                        TOKENS,
                        ROWS,
                        &mut w,
                        &mut sc,
                        2,
                        &|| false,
                        &mut scratch,
                        |out| {
                            hs.hash_window_u32_into_i64(&c, &c.tables[0], &p, 0, TOKENS, out)
                                .map_err(|err| Failure::Gather(err.to_string()))
                        },
                    )
                    .unwrap();
                    (w, sc, src.stats.row_reads)
                }));
            }
            joins.into_iter().map(|j| j.join().unwrap()).collect()
        });
        for (r, (w, sc, _)) in narrow_out.iter().enumerate() {
            assert_eq!(*w, wide_refs[0].0, "narrow rank {r} weights");
            assert_eq!(*sc, wide_refs[0].1, "narrow rank {r} scales");
        }
        let after = coord.stats();
        assert_eq!(
            after.follower_joins,
            (RANKS - 1) as u64,
            "expected all skewed siblings to join stage_window solo probe, stats={after:?}"
        );
        assert_eq!(
            after.groups_created, 1,
            "expected single coalesced group from solo probe, stats={after:?}"
        );
        assert_eq!(
            after.hash_skipped,
            (RANKS - 1) as u64,
            "expected all joined followers to skip hashing, stats={after:?}"
        );
        let total_reads: u64 = narrow_out.iter().map(|(_, _, rd)| *rd).sum();
        assert!(
            total_reads < (RANKS * ROWS) as u64,
            "expected coalesced reads < {}, got {total_reads}",
            RANKS * ROWS
        );
        drop(regs);
    }

    #[test]
    fn stage_window_below_solo_probe_min_chunks_single_rank_bypasses_directly() {
        const TABLE_ROWS: usize = 2048;
        const HEADS: usize = 6;
        const TOKENS: usize = 2048;
        const ROWS: usize = TOKENS * HEADS; // 12,288 rows = 6 chunks (< WINDOW_SOLO_PROBE_MIN_CHUNKS)
        const { assert!(ROWS / COOP_CHUNK_ROWS < WINDOW_SOLO_PROBE_MIN_CHUNKS) };
        let dir = TempDir::new("below-solo-probe");
        let base = mapped_source(&dir, "l1.bin", 1, TABLE_ROWS, 256, 8, 0xA9);
        let key = base.shared_backing_key().unwrap();
        let cat = Arc::new(synth_catalog(1, 0, TABLE_ROWS as u64, HEADS));
        let hasher = Arc::new(cat.tables[0].compile_hasher(&cat).unwrap());
        let prompt: Arc<[u32]> = Arc::from(
            (0..TOKENS + 4)
                .map(|i| (mix64(i as u64 + 17) as u32) % 32_000 + 1)
                .collect::<Vec<_>>(),
        );
        let mut ref_ids = Vec::new();
        hasher
            .hash_window_u32_into_i64(&cat, &cat.tables[0], &prompt, 0, TOKENS, &mut ref_ids)
            .unwrap();
        let mut ref_src = base.fork_readers().unwrap();
        let mut ref_w = vec![0u8; ROWS * 256];
        let mut ref_s = vec![0u8; ROWS * 8];
        ref_src
            .stage_ids_parallel_into(&ref_ids, &mut ref_w, &mut ref_s, 2, &|| false)
            .unwrap();

        let coord = Arc::new(SharedEngramGather::default());
        let spec_id = coord.intern_hash_spec(&cat, &cat.tables[0]);
        let mut handles = Vec::new();
        let mut regs = Vec::new();
        for _ in 0..4 {
            let (h, reg) = coord.register_table(key, Some(spec_id));
            handles.push(h);
            regs.push(reg);
        }

        // Single rank alone at 6 chunks (< WINDOW_SOLO_PROBE_MIN_CHUNKS) closes
        // as SingleRank inside `publish_window_ids` and bypasses directly.
        for call_idx in 0..2u64 {
            let mut src = base.fork_readers().unwrap();
            let mut w = vec![0xCCu8; ROWS * 256];
            let mut sc = vec![0xDDu8; ROWS * 8];
            let mut scratch = Vec::new();
            handles[call_idx as usize]
                .stage_window(
                    &mut src,
                    1,
                    &prompt,
                    0,
                    TOKENS,
                    ROWS,
                    &mut w,
                    &mut sc,
                    2,
                    &|| false,
                    &mut scratch,
                    |out| {
                        hasher
                            .hash_window_u32_into_i64(&cat, &cat.tables[0], &prompt, 0, TOKENS, out)
                            .map_err(|err| Failure::Gather(err.to_string()))
                    },
                )
                .unwrap();
            assert_eq!(w, ref_w, "call {call_idx} weights mismatch");
            assert_eq!(sc, ref_s, "call {call_idx} scales mismatch");
            let st = coord.stats();
            assert_eq!(st.direct_bypasses, call_idx + 1, "call {call_idx}: {st:?}");
            assert_eq!(st.groups_created, 0, "call {call_idx}: {st:?}");
            assert_eq!(st.follower_joins, 0, "call {call_idx}: {st:?}");
            assert_eq!(st.hash_skipped, 0, "call {call_idx}: {st:?}");
            assert_eq!(st.rows_read_once, 0, "call {call_idx}: {st:?}");
            assert!(
                handles[0].table.active.lock().unwrap().is_empty(),
                "closed SingleRank group must be removed from active list"
            );
        }
        drop(regs);
    }

    #[test]
    fn stage_window_solo_probe_skips_ready_signal_and_aborts_hooks_when_cancelled() {
        const TABLE_ROWS: usize = 2048;
        const HEADS: usize = 6;
        const TOKENS: usize = 3072;
        const ROWS: usize = TOKENS * HEADS; // 18,432 rows = 9 chunks (>= WINDOW_SOLO_PROBE_MIN_CHUNKS)
        const { assert!(ROWS / COOP_CHUNK_ROWS >= WINDOW_SOLO_PROBE_MIN_CHUNKS) };
        let dir = TempDir::new("solo-probe-cancel");
        let base = mapped_source(&dir, "l1.bin", 1, TABLE_ROWS, 256, 8, 0xB3);
        let key = base.shared_backing_key().unwrap();
        let cat = Arc::new(synth_catalog(1, 0, TABLE_ROWS as u64, HEADS));
        let hasher = Arc::new(cat.tables[0].compile_hasher(&cat).unwrap());
        let prompt: Arc<[u32]> = Arc::from(
            (0..TOKENS + 4)
                .map(|i| (mix64(i as u64 + 91) as u32) % 32_000 + 1)
                .collect::<Vec<_>>(),
        );
        let coord = Arc::new(SharedEngramGather::default());
        let spec_id = coord.intern_hash_spec(&cat, &cat.tables[0]);
        let (h0, _reg0) = coord.register_table(key, Some(spec_id));
        let (_h1, _reg1) = coord.register_table(key, Some(spec_id));

        let solo_probe_ready = Arc::new(BoundedSignal::new());
        let solo_probe_join = Arc::new(BoundedBarrier::new(2));
        {
            let mut hooks = h0.table.test_window_hooks.lock().unwrap();
            hooks.solo_probe_ready = Some(Arc::clone(&solo_probe_ready));
            hooks.solo_probe_join = Some(Arc::clone(&solo_probe_join));
        }

        // Return `false` at the post-hash check so `publish_window_ids` enters
        // the `!has_peers` solo-probe branch, then return `true` before
        // `claim_next_chunk()` so chunk 0 is skipped.
        let cancel_checks = AtomicUsize::new(0);
        let cancelled = || cancel_checks.fetch_add(1, Ordering::Relaxed) >= 1;
        let mut src = base.fork_readers().unwrap();
        let mut w = vec![0u8; ROWS * 256];
        let mut sc = vec![0u8; ROWS * 8];
        let mut scratch = Vec::new();
        let err = h0
            .stage_window(
                &mut src,
                1,
                &prompt,
                0,
                TOKENS,
                ROWS,
                &mut w,
                &mut sc,
                2,
                &cancelled,
                &mut scratch,
                |out| {
                    hasher
                        .hash_window_u32_into_i64(&cat, &cat.tables[0], &prompt, 0, TOKENS, out)
                        .map_err(|err| Failure::Gather(err.to_string()))
                },
            )
            .expect_err("cancelled solo probe must return Cancelled");
        assert!(matches!(err, Failure::Cancelled), "got {err:?}");
        let (signaled, ready_abort) = solo_probe_ready.status();
        assert!(
            !signaled,
            "solo_probe_ready must stay unsignaled when chunk 0 is skipped"
        );
        assert!(
            ready_abort
                .as_deref()
                .is_some_and(|r| r.contains("skipped solo-probe chunk 0")),
            "solo_probe_ready must record the skip trigger, got {ready_abort:?}"
        );
        let join_abort = solo_probe_join.aborted_reason();
        assert!(
            join_abort
                .as_deref()
                .is_some_and(|r| r.contains("skipped solo-probe chunk 0")),
            "solo_probe_join must abort with skip trigger so no waiter hangs on early cancellation, got {join_abort:?}"
        );
        assert_eq!(coord.stats().rows_read_once, 0);
    }

    #[test]
    fn unpopulated_four_rank_narrow_tool_shape_coalesces_with_cold_chunks_and_warm_yield() {
        // Exact 1214 self-test `tool` shape: 271 tokens * 24 heads = 6,504 rows
        // across 4 DP4-EP4 ranks sharing one UNPOPULATED `MappedPlane` while an
        // `EngramResidentWarm` pass runs concurrently on the same mapping.
        const TABLE_ROWS: usize = 8_192;
        const HEADS: usize = 24;
        const TOKENS: usize = 271;
        const ROWS: usize = TOKENS * HEADS; // 6,504 rows -> 26 COLD_COOP_CHUNK_ROWS chunks
        const { assert!(ROWS >= SHARED_GATHER_MIN_ROWS) };
        const { assert!(ROWS.div_ceil(COLD_COOP_CHUNK_ROWS) >= WINDOW_SOLO_PROBE_MIN_CHUNKS) };

        let dir = TempDir::new("unpopulated-tool-4rank");
        let (weights, scales) = synth_planes(TABLE_ROWS, 256, 8, 0xE7);
        let path = dir.0.join("l14.bin");
        let mut bytes = Vec::with_capacity(weights.len() + scales.len());
        bytes.extend_from_slice(&weights);
        bytes.extend_from_slice(&scales);
        std::fs::write(&path, &bytes).expect("write mapped test file");

        let file = std::fs::File::open(&path).expect("open mapped test file");
        let base = RowSource::mapped(
            14,
            TABLE_ROWS as u64,
            256,
            8,
            PlaneRef {
                offset: 0,
                bytes: weights.len() as u64,
            },
            PlaneRef {
                offset: weights.len() as u64,
                bytes: scales.len() as u64,
            },
            file,
        )
        .expect("mapped source");
        assert!(
            !base.is_weights_populated(),
            "mapping must start unpopulated before warm finishes"
        );
        // Evict page cache so the gather exercises real cold page faults.
        let evict_file = std::fs::File::open(&path).expect("open for evict");
        base.mapped_weights().unwrap().evict(&evict_file).unwrap();
        drop(evict_file);

        let cat = Arc::new(synth_catalog(14, 0, TABLE_ROWS as u64, HEADS));
        let hasher = Arc::new(cat.tables[0].compile_hasher(&cat).unwrap());
        let prompt: Arc<[u32]> = Arc::from(
            (0..TOKENS)
                .map(|i| (mix64(i as u64 + 1214) as u32) % 256)
                .collect::<Vec<_>>(),
        );
        let mut ref_ids = Vec::new();
        hasher
            .hash_window_u32_into_i64(&cat, &cat.tables[0], &prompt, 0, TOKENS, &mut ref_ids)
            .unwrap();
        assert_eq!(ref_ids.len(), ROWS);

        // Reference output from sequential gather on a separate file handle.
        let mut ref_src = RowSource::mapped(
            14,
            TABLE_ROWS as u64,
            256,
            8,
            PlaneRef {
                offset: 0,
                bytes: weights.len() as u64,
            },
            PlaneRef {
                offset: weights.len() as u64,
                bytes: scales.len() as u64,
            },
            std::fs::File::open(&path).unwrap(),
        )
        .unwrap();
        let mut ref_w = vec![0u8; ROWS * 256];
        let mut ref_s = vec![0u8; ROWS * 8];
        ref_src
            .stage_ids_into(&ref_ids, &mut ref_w, &mut ref_s, &|| false)
            .unwrap();

        // Register 4 ranks against the exact same unpopulated `MappedPlane`.
        let key = base.shared_backing_key().expect("slice-backed key");
        let coord = Arc::new(SharedEngramGather::default());
        let spec_id = coord.intern_hash_spec(&cat, &cat.tables[0]);
        let mut handles = Vec::new();
        let mut regs = Vec::new();
        let mut sources = Vec::new();
        for _ in 0..4 {
            let (h, r) = coord.register_table(key, Some(spec_id));
            handles.push(h);
            regs.push(r);
            sources.push(base.fork_readers().unwrap());
        }

        // Start a concurrent `EngramResidentWarm` on the exact same mapping to
        // verify mid-warm coexistence (foreground yield + MADV_RANDOM + 4->1
        // coalesced gather).
        let warm = ember_core::engram::EngramResidentWarm::new(
            vec![ember_core::engram::resident::WarmPlane {
                file: path.clone(),
                offset: 0,
                bytes: weights.len() as u64,
                mapped: base.mapped_weights().unwrap(),
            }],
            ember_core::engram::resident::WarmPolicy {
                bytes_per_second: 0,
                chunk_bytes: 16 << 10,
                page_lock: ember_core::engram::resident::PageLock::Off,
            },
        );

        // Force deterministic 4-rank coalescing instead of relying on OS thread
        // scheduling (under heavy CI load, a single rank can finish hashing and
        // solo-probing a 256-row cold chunk before sibling threads wake up).
        handles[0]
            .table
            .test_window_hooks
            .lock()
            .unwrap()
            .join_before_publish = Some(Arc::new(BoundedBarrier::new(4)));

        let start_barrier = Arc::new(Barrier::new(4));
        let mut outs: Vec<(Vec<u8>, Vec<u8>, u64)> = Vec::new();
        let warm_report = std::thread::scope(|scope| {
            let warm_handle = scope.spawn(|| warm.run(|_| {}));
            let rank_handles: Vec<_> = handles
                .iter()
                .zip(sources.iter_mut())
                .map(|(h, src)| {
                    let b = Arc::clone(&start_barrier);
                    let p = Arc::clone(&prompt);
                    let c = Arc::clone(&cat);
                    let hr = Arc::clone(&hasher);
                    scope.spawn(move || {
                        let mut w = vec![0xCCu8; ROWS * 256];
                        let mut sc = vec![0xDDu8; ROWS * 8];
                        let mut scratch = Vec::new();
                        b.wait();
                        h.stage_window(
                            src,
                            14,
                            &p,
                            0,
                            TOKENS,
                            ROWS,
                            &mut w,
                            &mut sc,
                            2,
                            &|| false,
                            &mut scratch,
                            |out| {
                                hr.hash_window_u32_into_i64(&c, &c.tables[0], &p, 0, TOKENS, out)
                                    .map_err(|err| Failure::Gather(err.to_string()))
                            },
                        )
                        .expect("unpopulated 4-rank stage_window");
                        (w, sc, src.stats.row_reads)
                    })
                })
                .collect();
            for rh in rank_handles {
                outs.push(rh.join().unwrap());
            }
            warm_handle.join().unwrap()
        });

        assert_eq!(warm_report.error, None, "{warm_report:?}");
        assert_eq!(
            warm_report.snapshot.state,
            ember_core::engram::resident::WarmState::Done
        );
        let mut total_reads = 0u64;
        for (rank, (w, sc, reads)) in outs.iter().enumerate() {
            assert_eq!(w, &ref_w, "rank {rank} weights mismatch");
            assert_eq!(sc, &ref_s, "rank {rank} scales mismatch");
            total_reads += *reads;
        }
        let st = coord.stats();
        assert!(
            st.groups_created >= 1 && st.follower_joins >= 1,
            "unpopulated 4-rank Narrow gather must coalesce across ranks: {st:?}"
        );
        assert!(
            total_reads < (ROWS as u64) * 4,
            "coalesced 4-rank gather must read far fewer rows than 4x ({total_reads} vs {})",
            ROWS * 4
        );
        drop(regs);

        // Also verify `stage_ids` (captured-mailbox path) coalesces 4->1 on an
        // unpopulated `MappedPlane` and produces exact bit-for-bit bytes.
        let base_ids = RowSource::mapped(
            14,
            TABLE_ROWS as u64,
            256,
            8,
            PlaneRef {
                offset: 0,
                bytes: weights.len() as u64,
            },
            PlaneRef {
                offset: weights.len() as u64,
                bytes: scales.len() as u64,
            },
            std::fs::File::open(&path).unwrap(),
        )
        .unwrap();
        assert!(!base_ids.is_weights_populated());
        let evict_file = std::fs::File::open(&path).unwrap();
        base_ids
            .mapped_weights()
            .unwrap()
            .evict(&evict_file)
            .unwrap();
        drop(evict_file);

        let key_ids = base_ids.shared_backing_key().unwrap();
        let coord_ids = Arc::new(SharedEngramGather::default());
        let mut h_ids = Vec::new();
        let mut r_ids = Vec::new();
        let mut s_ids = Vec::new();
        for _ in 0..4 {
            let (h, r) = coord_ids.register_table(key_ids, None);
            h_ids.push(h);
            r_ids.push(r);
            s_ids.push(base_ids.fork_readers().unwrap());
        }
        // Force deterministic 4-rank coalescing on `stage_ids` as well so no
        // rank claims or closes chunk 0 before all 4 ranks have joined.
        assert!(h_ids[0]
            .table
            .test_ids_join_barrier
            .set(Arc::new(Barrier::new(4)))
            .is_ok());

        let b_ids = Arc::new(Barrier::new(4));
        let mut outs_ids: Vec<(Vec<u8>, Vec<u8>, u64)> = Vec::new();
        std::thread::scope(|scope| {
            let jobs: Vec<_> = h_ids
                .iter()
                .zip(s_ids.iter_mut())
                .map(|(h, src)| {
                    let b = Arc::clone(&b_ids);
                    let ids_ref = ref_ids.as_slice();
                    scope.spawn(move || {
                        let mut w = vec![0xAAu8; ROWS * 256];
                        let mut sc = vec![0xBBu8; ROWS * 8];
                        b.wait();
                        h.stage_ids(src, 14, ids_ref, &mut w, &mut sc, 2, &|| false)
                            .expect("unpopulated 4-rank stage_ids");
                        (w, sc, src.stats.row_reads)
                    })
                })
                .collect();
            for j in jobs {
                outs_ids.push(j.join().unwrap());
            }
        });
        let mut ids_reads = 0u64;
        for (rank, (w, sc, reads)) in outs_ids.iter().enumerate() {
            assert_eq!(w, &ref_w, "stage_ids rank {rank} weights mismatch");
            assert_eq!(sc, &ref_s, "stage_ids rank {rank} scales mismatch");
            ids_reads += *reads;
        }
        let st_ids = coord_ids.stats();
        assert!(
            st_ids.groups_created >= 1 && st_ids.follower_joins >= 1,
            "unpopulated 4-rank stage_ids must coalesce across ranks: {st_ids:?}"
        );
        assert!(
            ids_reads < (ROWS as u64) * 4,
            "coalesced 4-rank stage_ids must read fewer than 4x rows ({ids_reads} vs {})",
            ROWS * 4
        );
        drop(r_ids);
    }

    mod tests_extra;
}
