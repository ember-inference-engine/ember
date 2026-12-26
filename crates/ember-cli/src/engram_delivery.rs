//! Full Engram delivery: the captured mailbox handshake, every consuming launch.
//!
//! The official runtime does not pre-stage rows for a launch. The captured
//! decoder hashes its packed token ids on the device into
//! `engram_<layer>_hashes`, copies them into the mapped-host ring
//! `engram_<layer>_requests`, and publishes the submission sequence in the
//! ring's last word (`ignition/components/ngram_delivery.py:24-32`). A
//! per-table worker spins on that word, gathers `tokens x heads` compact rows,
//! and a transfer stream DMAs both planes into `engram_<layer>_weights` and
//! `engram_<layer>_scales` before a captured event-wait node releases
//! `_lookup` in the same graph (`helios/src/engram.rs:636-703`,
//! `ignition/components/engram.py:27`).
//!
//! Ember's signed DSV41 graphs carry that wait as two opaque records (the
//! `meta` count in every graph); [`crate::session::build_graph_with`] only
//! instantiates it under [`EngramMode::Full`]. This module provides the other
//! half: one worker and one transfer stream per table, a mapped-host staging
//! flag the stream waits on (`cuStreamWaitValue32`), and the ready event the
//! graph waits for. The worker never touches CUDA; it reads the device's own
//! hashes and fills a pinned staging plane.
//!
//! The device compact planes are one per table, not one per host frame. A
//! successor is therefore released by a **consumer-completed event** recorded
//! on the serving stream after the previous graph launch; the next transfer
//! stream waits on it before either HtoD. That event, not the two host frames,
//! is what keeps a prefetched launch from overwriting rows the previous graph
//! can still read.
//!
//! **One unit, one name.** Every size in this module is in **compact rows**,
//! the `[position][head]` rows the device hashes name: one launch covers
//! `tokens` packed positions and `rows = tokens * heads` compact rows per
//! table, where `heads` is the rank's **staged** width — 24 for the canonical
//! full layout, `24 / world` for the rank-local compact one. The ring, the
//! staging plane, the two HtoD copies and the zero-fill all count the same
//! rows. A dense step at C32 is `32 * 24 = 768` compact rows per table on the
//! full layout (`1536` across both tables, `405,504 B` at the DSV41 geometry)
//! and a quarter of that on a four-rank compact package; a `prefill4096` step
//! is `98,304` full-layout compact rows and `25,952,256 B` per table. The ring
//! and staging planes are bounded by the package's signed capacities, not by
//! a request.
//!
//! `--engram skip` is the coherent no-Engram image: no host staging and no
//! mailbox, with both compact planes zeroed at boot so a later launch cannot
//! read a previous request's rows. `--engram full` is the default.

use std::any::Any;
use std::fmt;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};

use crate::Session;

/// The serving Engram switch, `--engram full|skip`.
///
/// `full` is the default and the only conformant arm: it runs the captured
/// mailbox handshake on every consuming launch, so the served distribution is
/// the official model. `skip` is the explicit, non-conformant no-Engram image:
/// no rows are staged anywhere, the compact planes are zeroed at boot, and the
/// boot receipt and model card label it as such.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum)]
pub(crate) enum EngramMode {
    #[default]
    Full,
    Skip,
}

impl EngramMode {
    /// This arm runs the captured mailbox handshake.
    #[must_use]
    pub(crate) fn full(self) -> bool {
        matches!(self, Self::Full)
    }

    /// This arm stages no token-mapped rows at all.
    #[must_use]
    pub(crate) fn skip(self) -> bool {
        matches!(self, Self::Skip)
    }

    /// Whether this arm computes the official model.
    #[must_use]
    pub(crate) fn conformant(self) -> bool {
        self.full()
    }

    /// The flag value, for receipts and the model card.
    #[must_use]
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::Skip => "skip",
        }
    }

    /// The receipt's one-line description. The non-conformant arm must be
    /// labelled at boot, not inferred from a missing line.
    #[must_use]
    pub(crate) fn receipt(self) -> &'static str {
        match self {
            Self::Full => "full · official model",
            Self::Skip => "skip · NON-CONFORMANT no-Engram image",
        }
    }
}

/// Whether this boot must open the Engram row sources.
///
/// The mailbox workers own the row sources under `full`, whether the catalog
/// is host-hashed or GPU-indexed. `skip` opens none: it stages no rows.
pub(crate) fn boots_row_sources(mode: EngramMode) -> bool {
    mode.full()
}

/// The prefill Engram lookahead hashes and gathers the next prefill rung's
/// rows on the host under the current launch. The 2026-11-14 A/B
/// (`docs/receipts/prefill-engram-lookahead-gpu-ticket-2026-11-14`) measured
/// the staged whole-ladder form at 16.404 s → 14.972 s at 164k (`docs/564`);
/// the deferred join form's evidence is the CPU bench and the queued GPU
/// ticket, not that A/B.
///
/// There are two forms, chosen by [`prefill_lookahead_arm`]. A whole ladder
/// stages the successor's frame and queues its HtoD behind this graph's
/// consumer event. A chunk-stepped continuous join (`prefill_joiner_turns`)
/// interleaves decode launches between rungs, so it only gathers the rows into
/// a host buffer; the frame's HtoD is queued at the rung's own launch. The
/// caller supplies the distinction as `PrefillState::whole_ladder`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PrefillLookahead {
    /// The successor is the immediately following Engram launch: stage it in
    /// a spare frame and queue its HtoD behind this graph's consumer event.
    Staged,
    /// A chunk-stepped continuous join interleaves decode launches between
    /// rungs, so an HtoD queued now would be overwritten before its rung
    /// launches. Gather the rows into a host buffer instead and copy them into
    /// a frame at the rung's own launch (`docs/492` §7).
    Deferred,
}

/// Which form one rung's tail uses to arm the next rung's Engram delivery.
///
/// The chunk-stepped continuous join (`whole_ladder == false`) is the default
/// four-rank prefill path. It interleaves decode launches between rungs, so it
/// cannot queue the next rung's HtoD early; it can still hash and gather its
/// rows on the host, which is the window's whole 0.2 s gather wait.
pub(crate) fn prefill_lookahead_arm(whole_ladder: bool) -> PrefillLookahead {
    if whole_ladder {
        PrefillLookahead::Staged
    } else {
        PrefillLookahead::Deferred
    }
}

/// One catalog table's mailbox geometry, in compact rows.
///
/// The three signed bounds are the two compact plane capacities and the
/// mailbox ring. The ring holds one `i64` per compact row plus the sequence
/// word, so it bounds compact rows directly: `(ring_words - 1)`.
#[derive(Clone, Copy, Debug)]
struct MailboxGeometry {
    heads: usize,
    weight_row: usize,
    scale_row: usize,
    /// Compact rows the smallest of the three signed capacities can hold.
    row_capacity: usize,
    /// Ring words, including the trailing sequence word.
    ring_words: usize,
    /// Bytes of the pinned staging plane: weights then scales.
    staging_bytes: usize,
    /// Offset of the scale region: `row_capacity * weight_row`.
    scale_offset: usize,
    ring_va: u64,
    weight_va: u64,
    scale_va: u64,
}

impl MailboxGeometry {
    /// Validate the signed capacities and fix the compact-row layout.
    #[allow(clippy::too_many_arguments)]
    fn checked(
        heads: usize,
        weight_row: usize,
        scale_row: usize,
        weight_bytes: usize,
        scale_bytes: usize,
        weight_va: u64,
        scale_va: u64,
        ring_va: u64,
        ring_words: usize,
    ) -> Result<Self> {
        if heads == 0 {
            bail!("Engram table declares no hash head");
        }
        if weight_row == 0 || scale_row == 0 {
            bail!("Engram table declares a zero-byte row");
        }
        let row_bytes = weight_row
            .checked_add(scale_row)
            .ok_or_else(|| anyhow::anyhow!("Engram row geometry overflows usize"))?;
        let weight_rows = weight_bytes / weight_row;
        let scale_rows = scale_bytes / scale_row;
        let ring_rows = ring_words.saturating_sub(1);
        let row_capacity = weight_rows.min(scale_rows).min(ring_rows);
        if row_capacity == 0 {
            bail!(
                "Engram mailbox has no compact-row capacity (weights {weight_rows}, scales \
                 {scale_rows}, ring {ring_rows})"
            );
        }
        let staging_bytes = row_capacity
            .checked_mul(row_bytes)
            .ok_or_else(|| anyhow::anyhow!("Engram staging plane overflows usize"))?;
        let scale_offset = row_capacity
            .checked_mul(weight_row)
            .ok_or_else(|| anyhow::anyhow!("Engram scale offset overflows usize"))?;
        if row_capacity / heads == 0 {
            bail!(
                "Engram mailbox has {row_capacity} compact row(s), less than its {heads} head(s); \
                 no token fits"
            );
        }
        Ok(Self {
            heads,
            weight_row,
            scale_row,
            row_capacity,
            ring_words,
            staging_bytes,
            scale_offset,
            ring_va,
            weight_va,
            scale_va,
        })
    }

    /// Resolve one table's ring and planes from this rank's signed plan.
    ///
    /// Multi-rank safety: `host-0`/`host-1` are the rank's **own** signed
    /// allocations (`directory_for_rank` returns that rank's directory;
    /// `docs/350-byvalue-scalar-relocation.md` §3.1), so each rank's
    /// `engram_<layer>_requests` ring is rank-local and a worker never reads
    /// another rank's mailbox. The four-rank test pins that from four plan
    /// views.
    fn resolve(
        dir: &ember_core::Directory,
        plan: &ember_core::LoadPlan,
        table: &ember_core::engram::EngramTable,
    ) -> Result<Self> {
        let layer = table.layer;
        // Compact stages `canonical / world` columns per rank; the ring,
        // staging plane and worker all count those rows.
        let heads = table.staged_heads();
        let (weight_row, scale_row) = table.row_geometry();
        let (weight_row, scale_row) = (weight_row as usize, scale_row as usize);
        let weight_va = plan_buffer_va(dir, plan, &table.buffers.weight_buffer)
            .with_context(|| format!("Engram layer {layer} has no weight plane"))?;
        let scale_va = plan_buffer_va(dir, plan, &table.buffers.scale_buffer)
            .with_context(|| format!("Engram layer {layer} has no scale plane"))?;
        let weight_bytes = plan_buffer_bytes(plan, &table.buffers.weight_buffer)
            .with_context(|| format!("Engram layer {layer} weight capacity"))?;
        let scale_bytes = plan_buffer_bytes(plan, &table.buffers.scale_buffer)
            .with_context(|| format!("Engram layer {layer} scale capacity"))?;
        let request = table.buffers.request_buffer.as_str();
        let ring_va = plan_buffer_va(dir, plan, request).with_context(|| {
            format!(
                "Engram layer {layer} has no {request}; --engram full is the captured mailbox \
                 handshake and cannot pre-stage device-generated draft positions"
            )
        })?;
        let ring_bytes = plan_buffer_bytes(plan, request)
            .with_context(|| format!("Engram layer {layer} request-ring capacity"))?;
        if !host_mapped(dir, plan, request) {
            bail!(
                "Engram layer {layer} buffer {request} is not a mapped-host allocation; the \
                 mailbox worker cannot read it"
            );
        }
        if ring_bytes % 8 != 0 {
            bail!(
                "Engram layer {layer} request ring {request} is {ring_bytes} B, not a whole \
                 number of i64 words"
            );
        }
        // The worker forms `*mut i64` pointers from this address and hands
        // them to `AtomicI64::from_ptr`, which requires the address to be
        // 8-byte aligned. A package can name any offset for the buffer, so the
        // alignment is a signed-field check, not an assumption.
        if ring_va % std::mem::align_of::<i64>() as u64 != 0 {
            bail!(
                "Engram layer {layer} request ring {request} starts at {ring_va:#x}, not an \
                 8-byte aligned address"
            );
        }
        Self::checked(
            heads,
            weight_row,
            scale_row,
            weight_bytes,
            scale_bytes,
            weight_va,
            scale_va,
            ring_va,
            ring_bytes / 8,
        )
        .with_context(|| format!("Engram layer {layer} mailbox geometry"))
    }

    /// Convert a packed extent or its (possibly empty) live prefix to compact rows.
    ///
    /// This check is the launch assertion for the piped prefill ladder's
    /// 8,192-token rung: the signed plane must hold `8192 * heads` compact rows
    /// because the packed width of both 4,096-row lane groups lives in one
    /// captured graph launch, and that packed count is what must fit. The
    /// worker still gathers only the job's live rows (`live_tokens * heads`),
    /// which is fewer for a short prompt on a piped rung. One mailbox
    /// generation serves the whole launch: there is no per-lane-group handshake
    /// and no in-graph checkpoint for the second group. A plane that only holds
    /// the 4,096-token launch is refused before any worker or stream write.
    fn rows_for_tokens(&self, tokens: usize) -> Result<usize> {
        let rows = tokens
            .checked_mul(self.heads)
            .ok_or_else(|| anyhow::anyhow!("Engram row count overflows usize"))?;
        if rows > self.row_capacity {
            bail!(
                "Engram launch hashes {tokens} token(s) = {rows} compact row(s); the mailbox/\
                 staging capacity is {} compact row(s) ({} token(s))",
                self.row_capacity,
                self.row_capacity / self.heads
            );
        }
        Ok(rows)
    }

    fn weight_bytes(&self, rows: usize) -> usize {
        rows * self.weight_row
    }

    fn scale_bytes(&self, rows: usize) -> usize {
        rows * self.scale_row
    }
}

/// Bucket bounds (seconds) for `ember_engram_gather_seconds`: one mailbox
/// worker's row gather. A resident decode round is tens of microseconds; one
/// major fault adds a disk read, and a prefill window over an evicted plane
/// runs to seconds, so the bounds span both.
pub(crate) const ENGRAM_GATHER_BUCKETS: [f64; 12] = [
    0.000_025, 0.000_05, 0.000_1, 0.000_25, 0.000_5, 0.001, 0.002_5, 0.01, 0.05, 0.25, 1.0, 5.0,
];

/// Pre-formatted `le` bucket label strings matching `f64::Display` of
/// [`ENGRAM_GATHER_BUCKETS`] byte-for-byte.
pub(crate) const ENGRAM_GATHER_BUCKET_LABELS: [&str; 12] = [
    "0.000025", "0.00005", "0.0001", "0.00025", "0.0005", "0.001", "0.0025", "0.01", "0.05",
    "0.25", "1", "5",
];

/// Exact integer nanosecond equivalents of [`ENGRAM_GATHER_BUCKETS`], used on
/// the worker hot path so [`EngramGatherCounters::observe`] performs one
/// non-cumulative integer bucket increment instead of 12 `f64` comparisons and
/// up to 12 contended cross-thread atomic RMWs.
const ENGRAM_GATHER_BUCKETS_NS: [u64; ENGRAM_GATHER_BUCKETS.len()] = [
    25_000,
    50_000,
    100_000,
    250_000,
    500_000,
    1_000_000,
    2_500_000,
    10_000_000,
    50_000_000,
    250_000_000,
    1_000_000_000,
    5_000_000_000,
];

/// One rank's mailbox gather counters, shared by every table's worker.
///
/// The workers write them after each job; `/metrics` reads them through
/// `Metrics::engram_gather`, so a rank's first-request faults are visible on
/// its own port without a trace build. Internal `buckets` store per-bucket
/// (non-cumulative) counts so each gather touches at most one bucket atomic;
/// [`Self::histogram`] computes the cumulative (`le`) prefix sum on scrape.
#[derive(Debug, Default)]
pub(crate) struct EngramGatherCounters {
    buckets: [AtomicU64; ENGRAM_GATHER_BUCKETS.len()],
    count: AtomicU64,
    sum_ns: AtomicU64,
    max_ns: AtomicU64,
    rows: AtomicU64,
    major_faults: AtomicU64,
}

impl EngramGatherCounters {
    /// Record one job: its gather time, the rows it copied and the major
    /// faults the gather took.
    pub(crate) fn observe(&self, gather_ns: u64, rows: u64, major_faults: u64) {
        let idx = ENGRAM_GATHER_BUCKETS_NS.partition_point(|&bound| gather_ns > bound);
        if let Some(slot) = self.buckets.get(idx) {
            slot.fetch_add(1, Ordering::Relaxed);
        }
        self.count.fetch_add(1, Ordering::Relaxed);
        self.sum_ns.fetch_add(gather_ns, Ordering::Relaxed);
        if gather_ns > self.max_ns.load(Ordering::Relaxed) {
            self.max_ns.fetch_max(gather_ns, Ordering::Relaxed);
        }
        if rows != 0 {
            self.rows.fetch_add(rows, Ordering::Relaxed);
        }
        if major_faults != 0 {
            self.major_faults.fetch_add(major_faults, Ordering::Relaxed);
        }
    }

    /// The gather-time histogram in seconds.
    #[cfg(test)]
    pub(crate) fn histogram(&self) -> crate::serve::Histogram<{ ENGRAM_GATHER_BUCKETS.len() }> {
        let mut running = 0u64;
        let mut buckets = [0u64; ENGRAM_GATHER_BUCKETS.len()];
        for (dst, slot) in buckets.iter_mut().zip(&self.buckets) {
            running = running.saturating_add(slot.load(Ordering::Relaxed));
            *dst = running;
        }
        crate::serve::Histogram {
            buckets,
            count: self.count.load(Ordering::Relaxed).max(running),
            sum: self.sum_ns.load(Ordering::Relaxed) as f64 / 1e9,
        }
    }

    /// The slowest gather so far, in seconds.
    #[cfg(test)]
    pub(crate) fn max_seconds(&self) -> f64 {
        self.max_ns.load(Ordering::Relaxed) as f64 / 1e9
    }

    /// Rows the workers copied.
    #[cfg(test)]
    pub(crate) fn rows(&self) -> u64 {
        self.rows.load(Ordering::Relaxed)
    }

    /// Major faults the workers took inside a gather.
    #[cfg(test)]
    pub(crate) fn major_faults(&self) -> u64 {
        self.major_faults.load(Ordering::Relaxed)
    }

    /// Every counter in one fixed order, for the self-test window's copy.
    fn cells(&self) -> impl Iterator<Item = &AtomicU64> {
        let scalars = [&self.count, &self.sum_ns, &self.max_ns, &self.rows];
        let scalars = scalars.into_iter().chain([&self.major_faults]);
        self.buckets.iter().chain(scalars)
    }

    /// The counters' values, for the boot self-test window to put back.
    pub(crate) fn snapshot(&self) -> Vec<u64> {
        self.cells()
            .map(|cell| cell.load(Ordering::Relaxed))
            .collect()
    }

    /// Store back [`Self::snapshot`]'s values. Only the self-test window calls
    /// this, while its gate holds every client request.
    pub(crate) fn restore(&self, values: &[u64]) {
        for (cell, value) in self.cells().zip(values) {
            cell.store(*value, Ordering::Relaxed);
        }
    }

    /// Aggregate gather counters across `primary` and every unique rank store
    /// registered in `registry` (deduplicated by `Arc::ptr_eq`). Returns `None`
    /// when no store is present so boots without full Engram delivery omit the
    /// series. Uses saturating addition across counters and takes the maximum
    /// latency across ranks, matching single-store readings byte-for-byte.
    pub(crate) fn aggregate(
        primary: Option<&Arc<Self>>,
        registry: Option<&EngramGatherRegistry>,
    ) -> Option<EngramGatherAggregate> {
        let mut stores = registry
            .map(EngramGatherRegistry::stores)
            .unwrap_or_default();
        if let Some(p) = primary {
            if !stores.iter().any(|existing| Arc::ptr_eq(existing, p)) {
                stores.push(Arc::clone(p));
            }
        }
        if stores.is_empty() {
            return None;
        }
        let mut raw_buckets = [0u64; ENGRAM_GATHER_BUCKETS.len()];
        let mut count = 0u64;
        let mut sum_ns = 0u64;
        let mut max_ns = 0u64;
        let mut rows = 0u64;
        let mut major_faults = 0u64;
        for store in &stores {
            for (dst, slot) in raw_buckets.iter_mut().zip(&store.buckets) {
                *dst = dst.saturating_add(slot.load(Ordering::Relaxed));
            }
            count = count.saturating_add(store.count.load(Ordering::Relaxed));
            sum_ns = sum_ns.saturating_add(store.sum_ns.load(Ordering::Relaxed));
            max_ns = max_ns.max(store.max_ns.load(Ordering::Relaxed));
            rows = rows.saturating_add(store.rows.load(Ordering::Relaxed));
            major_faults = major_faults.saturating_add(store.major_faults.load(Ordering::Relaxed));
        }
        let mut running = 0u64;
        let mut buckets = [0u64; ENGRAM_GATHER_BUCKETS.len()];
        for (dst, raw) in buckets.iter_mut().zip(raw_buckets) {
            running = running.saturating_add(raw);
            *dst = running;
        }
        Some(EngramGatherAggregate {
            histogram: crate::serve::Histogram {
                buckets,
                count: count.max(running),
                sum: sum_ns as f64 / 1e9,
            },
            max_seconds: max_ns as f64 / 1e9,
            rows,
            major_faults,
        })
    }
}

/// Aggregated point-in-time Engram gather metrics across all local ranks.
#[derive(Debug, Clone)]
pub(crate) struct EngramGatherAggregate {
    pub(crate) histogram: crate::serve::Histogram<{ ENGRAM_GATHER_BUCKETS.len() }>,
    pub(crate) max_seconds: f64,
    pub(crate) rows: u64,
    pub(crate) major_faults: u64,
}

/// Process-local registry of rank-partitioned [`EngramGatherCounters`] owned by
/// [`crate::rank_group::RankWorld`].
///
/// In a multi-rank world (e.g. DP4-EP4), `/metrics` is served by rank 0 while
/// each rank runs its own Engram mailbox workers. Registering every rank's
/// `Arc<EngramGatherCounters>` here lets `/metrics` report fleet-wide gathers,
/// rows, latencies, and major page faults instead of only rank 0's share.
#[derive(Debug, Default)]
pub(crate) struct EngramGatherRegistry {
    stores: Mutex<Vec<Arc<EngramGatherCounters>>>,
}

impl EngramGatherRegistry {
    pub(crate) fn register(&self, counters: Arc<EngramGatherCounters>) {
        let mut guard = self
            .stores
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !guard
            .iter()
            .any(|existing| Arc::ptr_eq(existing, &counters))
        {
            guard.push(counters);
        }
    }

    pub(crate) fn stores(&self) -> Vec<Arc<EngramGatherCounters>> {
        self.stores
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }
}

/// Per-table worker statistics. Atomic so the serving thread can read the last
/// step's numbers without joining the worker.
#[derive(Default)]
struct Stats {
    /// Time the worker spent in the row gather (the stage call only).
    gather_ns: AtomicU64,
    /// Time the worker spent waiting for the device to publish its ids. Zero
    /// for a host-hashed job.
    wait_ns: AtomicU64,
    /// Absolute host time (`ENGRAM_EPOCH`-relative) when the gather started.
    gather_start_ns: AtomicU64,
    /// Absolute host time when the gather finished. A lookahead's value is
    /// before its own launch; the captured mailbox's is after it.
    gather_end_ns: AtomicU64,
}

/// Staging frames per table. Two frames are what the official runtime keeps
/// (`helios/src/engram.rs:244`): the successor launch may be armed while the
/// current graph still consumes the first frame.
pub(crate) const STAGING_FRAMES: usize = 2;

/// Bounded queue depth for a table's dedicated deferred-prefetch worker.
///
/// Maximum concurrent deferred prefill lookahead slots per table.
///
/// Continuous serving at C16–C512 routinely overlaps multiple chunk-stepped
/// joiners between decode waves; giving each table a bounded slot pool lets
/// concurrent joiners gather their Engram windows on the dedicated off-decode
/// prefetch worker instead of falling back to the 25–40 ms synchronous
/// captured mailbox handshake on joiners `1..K-1`.
const PREFETCH_POOL_SLOTS: usize = 8;

/// CUDA-pinned DEVICEMAP | WRITECOMBINED prefetch planes pre-allocated per
/// table at boot for O(1) zero-copy swaps with `MailboxTable::staging[frame]`.
///
/// Pre-allocated once at boot (never mid-serve, avoiding `cuMemHostAlloc`'s
/// device-wide implicit stream synchronization); slot 0 is mandatory and extra
/// pinned slots are opportunistic within [`MAX_PREFETCH_PINNED_BYTES_PER_TABLE`].
/// Concurrent joiners beyond the pinned slots lazily spill to pageable host
/// buffers up to [`PREFETCH_POOL_SLOTS`].
const PREFETCH_PINNED_SLOTS: usize = 4;

/// Per-table cap on boot-time CUDA-pinned prefetch planes (256 MiB holds all
/// four ~52 MiB DSV4.1 planes; slot 0 is always allocated regardless of size).
const MAX_PREFETCH_PINNED_BYTES_PER_TABLE: usize = 256 * 1024 * 1024;

/// Bounded depth of the dedicated per-table prefetch worker channel.
///
/// Sized at 2× [`PREFETCH_POOL_SLOTS`] so a full pool of concurrent joiners
/// plus back-to-back abandon + re-arm bursts never stall the serving thread
/// while the worker aborts an abandoned gather at its next chunk boundary.
const PREFETCH_QUEUE_DEPTH: usize = PREFETCH_POOL_SLOTS * 2;

/// Readers one table's host gather may split across for medium prefill windows
/// (`2,048..16,384` compact rows, e.g. `prefill512`/`prefill1024`/`prefill2048`
/// on TP4 compact DSV4.1). Small decode rounds (`< 2,048` rows) stay
/// single-threaded inside `RowSource::stage_ids_parallel_into`.
const GATHER_WORKERS: usize = 2;

/// Readers one table's host gather may split across for wide prefill windows
/// (`>= 16,384` compact rows, e.g. `prefill4096`/`prefill8192` on TP4 or TP1).
/// Random 256 B gathers over a 91.5 GiB mapped table are DRAM/TLB MLP-bound;
/// four workers double outstanding cache-line fetches per table while parking
/// at 0% CPU between prefill bursts.
const PREFILL_GATHER_WORKERS: usize = 4;

/// Row count above which a host gather scales from [`GATHER_WORKERS`] (2) to
/// [`PREFILL_GATHER_WORKERS`] (4) workers.
const PREFILL_GATHER_WIDE_ROWS: usize = 16_384;

#[inline]
fn gather_workers_for_rows(rows: usize) -> usize {
    if rows >= PREFILL_GATHER_WIDE_ROWS {
        PREFILL_GATHER_WORKERS
    } else {
        GATHER_WORKERS
    }
}

#[cfg(test)]
thread_local! {
    /// Test-only count of [`wc_store_fence`] calls on this thread, so CPU tests
    /// can prove a write-combined producer fences before its async consumer.
    static WC_FENCE_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Drain pending CPU write-combining fill buffers to system memory before
/// publishing visibility of a `CU_MEMHOSTALLOC_WRITECOMBINED` staging or
/// prefetch plane through `staging_flag` (`cuStreamWaitValue32`) or
/// `PrefetchSlot`.
#[inline]
fn wc_store_fence() {
    #[cfg(test)]
    WC_FENCE_CALLS.with(|calls| calls.set(calls.get() + 1));
    #[cfg(target_arch = "x86_64")]
    // SAFETY: SSE2 `_mm_sfence` is baseline on x86_64 and orders all preceding
    // writes to write-combined staging planes before the subsequent release
    // store becomes visible to the GPU or serving thread.
    unsafe {
        std::arch::x86_64::_mm_sfence();
    }
    #[cfg(not(target_arch = "x86_64"))]
    std::sync::atomic::fence(Ordering::SeqCst);
}

/// The process-wide base of the trace's host timestamps.
static ENGRAM_EPOCH: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();

/// Nanoseconds since the delivery epoch.
fn engram_now_ns() -> u64 {
    let epoch = ENGRAM_EPOCH.get_or_init(Instant::now);
    u64::try_from(epoch.elapsed().as_nanos()).unwrap_or(u64::MAX)
}

/// One job: wait for `sequence` in the table's mailbox, then gather the live
/// launch's `rows` **compact rows** into frame `frame`, or (a host prefetch
/// job) into the table's lookahead buffer.
struct Job {
    sequence: i64,
    rows: usize,
    generation: u32,
    frame: usize,
    /// The cancellation word's value when this job was enqueued (the table's,
    /// or for a deferred gather its slot's; [`cancel_jobs`]). The worker
    /// cancels the job when that word moves, so an earlier abort cannot.
    cancel_generation: u64,
    /// Host-computed compact row ids for a prefill lookahead. `None` is the
    /// captured mailbox handshake: the worker waits for the graph's sequence
    /// and reads the ids the device hashed. `Some` is the lookahead arm: the
    /// rows are either pre-hashed ([`JobIds::Ready`]) or hashed in parallel on
    /// this table's worker thread into its reusable scratch buffer
    /// ([`JobIds::HashWindow`]), so the worker may fill the frame before the
    /// graph reaches its `_lookup`. The device still hashes and publishes its
    /// own ids; nobody reads them for this launch.
    ids: Option<JobIds>,
    /// A host prefetch job writes into [`PrefetchSlot`]'s buffer and publishes
    /// the result there, instead of a staging frame and its device flag. No
    /// device work is ordered against this job: the bytes are copied into a
    /// frame later, when the rung they belong to actually launches.
    prefetch: Option<PrefetchJob>,
    /// Mode-aware cross-rank coalescing hint derived from the world's
    /// parallelism mode and graph name.
    coalesce: CoalesceHint,
}

impl Job {
    #[inline]
    fn uses_ring(&self) -> bool {
        job_ids_use_ring(&self.ids)
    }
}

#[inline]
fn job_ids_use_ring(slot: &Option<JobIds>) -> bool {
    matches!(slot, None | Some(JobIds::CapturedRingSpans(_)))
}

/// Host lookahead row-id payload for [`Job::ids`].
enum JobIds {
    /// Pre-hashed row IDs (synchronous fallback and unit test fixtures).
    Ready(Vec<i64>),
    /// Offloaded prefill token window hashed directly on the table's worker
    /// thread into its persistent `Vec<i64>` scratch buffer, moving multi-table
    /// hashing and per-chunk `Vec<i64>` `mmap`/`munmap` off the serving thread.
    HashWindow(HashWindowJob),
    /// Offloaded multi-lane packed prefill token windows hashed independently
    /// per lane (preserving each lane's 3-token look-back without cross-lane
    /// bleed) directly into the worker's persistent `Vec<i64>` scratch buffer
    /// in exact packed lane order.
    HashWindows(HashWindowsJob),
    /// Captured-mailbox fallback for a Zig-Zag CP prefill launch: the worker
    /// still waits on `ring_flag == sequence`, then copies ONLY this rank's
    /// 0..=2 compact row spans from `setup.ring` instead of all `live_tokens`.
    CapturedRingSpans(cp_shard::CpRowSpans),
}

impl JobIds {
    #[inline]
    fn expected_len(&self) -> usize {
        match self {
            Self::Ready(ids) => ids.len(),
            Self::HashWindow(window) => window.expected_rows,
            Self::HashWindows(windows) => windows.expected_rows,
            Self::CapturedRingSpans(spans) => spans.total_rows(),
        }
    }
}

/// Immutable token-window description shared across tables for parallel
/// worker-thread prefill hashing.
struct HashWindowJob {
    catalog: Arc<ember_core::engram::EngramCatalog>,
    hasher: Arc<ember_core::engram::CompiledEngramHasher>,
    layer: u32,
    /// `prompt[context..end]` where `context = start.saturating_sub(3)`,
    /// shared read-only by every table's worker via a single `Arc<[u32]>`.
    tokens: Arc<[u32]>,
    start: usize,
    end: usize,
    expected_rows: usize,
}

/// The slot and stamp of one host prefetch job.
struct PrefetchJob {
    slot: Arc<PrefetchSlot>,
    generation: u64,
}

/// Cache-line padded atomic index preventing false sharing between the serving
/// thread (`tail`) and the Engram mailbox worker (`head`).
#[repr(align(64))]
struct PaddedAtomicUsize(AtomicUsize);

const JOB_RING_SLOTS: usize = PREFETCH_QUEUE_DEPTH;
const JOB_RING_MASK: usize = JOB_RING_SLOTS - 1;
/// User-space spin budget while the consumer is in an active/bursty queue
/// state, absorbing back-to-back decode rounds without a futex round-trip.
const WORKER_RECV_SPINS: u32 = 1024;
/// Short consumer spin after an empty queue actually parked the worker: once a
/// mailbox worker has gone idle, a 1024-iteration pause loop only burns host
/// CPU between device steps without catching anything (the next job is a
/// condvar wake or arrives after the loop). A short probe still catches an
/// immediate producer store, and the Dekker recheck below closes the park race.
const WORKER_IDLE_RECV_SPINS: u32 = 64;
/// Short producer spin when the bounded queue is full or in capacity-0
/// rendezvous mode before parking on the producer condvar.
const PRODUCER_SEND_SPINS: u32 = 256;

/// Lock-free bounded SPSC job mailbox between one serving rank thread and one
/// Engram mailbox worker thread, replacing `std::sync::mpsc::sync_channel`'s
/// per-send mutex and futex round-trip on the steady-state decode path.
///
/// Supports `capacity == 0` (synchronous rendezvous used by test fixtures) and
/// `1..=JOB_RING_SLOTS` (bounded ring; `STAGING_FRAMES == 2` in production).
struct JobQueue {
    slots: [std::cell::UnsafeCell<Option<Job>>; JOB_RING_SLOTS],
    capacity: usize,
    head: PaddedAtomicUsize,
    tail: PaddedAtomicUsize,
    closed: AtomicBool,
    consumer_parked: AtomicBool,
    producer_parked: AtomicBool,
    park_mu: Mutex<()>,
    consumer_cv: Condvar,
    producer_cv: Condvar,
}

// SAFETY: `JobQueue` is strictly single-producer (`JobSender`, `!Clone` and
// `!Sync`) and single-consumer (`JobReceiver`, `!Clone` and `!Sync`). Each
// ring slot is written exclusively by the producer while
// `tail.wrapping_sub(head) < effective_cap <= JOB_RING_SLOTS` before
// `tail.store(next, Release)` and read exclusively by the consumer after
// `tail.load(Acquire)` observes `next` and before `head.store(next, Release)`.
// `Job: Send` transfers cleanly across threads.
unsafe impl Sync for JobQueue {}

impl Drop for JobQueue {
    fn drop(&mut self) {
        for slot in &mut self.slots {
            *slot.get_mut() = None;
        }
    }
}

impl JobQueue {
    #[inline]
    fn effective_cap(&self) -> usize {
        self.capacity.max(1)
    }

    #[inline]
    fn wake_consumer_if_parked(&self) {
        std::sync::atomic::fence(Ordering::SeqCst);
        if self.consumer_parked.load(Ordering::Relaxed) {
            let _guard = self
                .park_mu
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            self.consumer_cv.notify_one();
        }
    }

    #[inline]
    fn wake_producer_if_parked(&self) {
        std::sync::atomic::fence(Ordering::SeqCst);
        if self.producer_parked.load(Ordering::Relaxed) {
            let _guard = self
                .park_mu
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            self.producer_cv.notify_one();
        }
    }

    fn close(&self) {
        self.closed.store(true, Ordering::SeqCst);
        let _guard = self
            .park_mu
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.consumer_cv.notify_all();
        self.producer_cv.notify_all();
    }
}

/// Producer half of [`job_channel`]; `!Clone` and `!Sync` to enforce strict
/// single-producer ownership at compile time.
struct JobSender {
    queue: Arc<JobQueue>,
    _not_sync: std::marker::PhantomData<std::cell::Cell<()>>,
}

impl JobSender {
    fn send(&self, job: Job) -> std::result::Result<(), ()> {
        let q = &*self.queue;
        if q.closed.load(Ordering::Acquire) {
            return Err(());
        }
        let tail = q.tail.0.load(Ordering::Relaxed);
        let cap = q.effective_cap();
        if tail.wrapping_sub(q.head.0.load(Ordering::Acquire)) >= cap {
            let mut spins = 0u32;
            while tail.wrapping_sub(q.head.0.load(Ordering::Acquire)) >= cap {
                if q.closed.load(Ordering::Acquire) {
                    return Err(());
                }
                if spins < PRODUCER_SEND_SPINS {
                    spins += 1;
                    std::hint::spin_loop();
                } else {
                    let mut guard = q
                        .park_mu
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    q.producer_parked.store(true, Ordering::Release);
                    // Formal Dekker fence pairing with `wake_producer_if_parked`'s
                    // `fence(SeqCst)` after `head.store(..., Release)` so neither
                    // thread can miss the other's store under weak memory ordering.
                    std::sync::atomic::fence(Ordering::SeqCst);
                    if tail.wrapping_sub(q.head.0.load(Ordering::Acquire)) < cap
                        || q.closed.load(Ordering::Acquire)
                    {
                        q.producer_parked.store(false, Ordering::Relaxed);
                        break;
                    }
                    guard = q
                        .producer_cv
                        .wait(guard)
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    q.producer_parked.store(false, Ordering::Relaxed);
                    drop(guard);
                }
            }
            if q.closed.load(Ordering::Acquire) {
                return Err(());
            }
        }
        // SAFETY: single producer owns `tail`, and `tail - head < cap <= JOB_RING_SLOTS`
        // guarantees the consumer has already released this ring slot.
        unsafe {
            *q.slots[tail & JOB_RING_MASK].get() = Some(job);
        }
        let next_tail = tail.wrapping_add(1);
        q.tail.0.store(next_tail, Ordering::Release);
        q.wake_consumer_if_parked();
        // Capacity-0 rendezvous (test fixtures): wait until the consumer pops
        // this item (or closes the channel) before returning.
        if q.capacity == 0 {
            let mut spins = 0u32;
            while q.head.0.load(Ordering::Acquire) != next_tail {
                if q.closed.load(Ordering::Acquire) {
                    if q.head.0.load(Ordering::Acquire) == next_tail {
                        break;
                    }
                    return Err(());
                }
                if spins < PRODUCER_SEND_SPINS {
                    spins += 1;
                    std::hint::spin_loop();
                } else {
                    let mut guard = q
                        .park_mu
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    q.producer_parked.store(true, Ordering::Release);
                    std::sync::atomic::fence(Ordering::SeqCst);
                    if q.head.0.load(Ordering::Acquire) == next_tail
                        || q.closed.load(Ordering::Acquire)
                    {
                        q.producer_parked.store(false, Ordering::Relaxed);
                        break;
                    }
                    guard = q
                        .producer_cv
                        .wait(guard)
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    q.producer_parked.store(false, Ordering::Relaxed);
                    drop(guard);
                }
            }
        }
        Ok(())
    }
}

impl Drop for JobSender {
    fn drop(&mut self) {
        self.queue.close();
    }
}

/// Consumer half of [`job_channel`]; `!Clone` and `!Sync` to enforce strict
/// single-consumer ownership at compile time.
struct JobReceiver {
    queue: Arc<JobQueue>,
    /// Current spin budget before parking. Reset high whenever a backlog is
    /// observed or a producer arrives during the spin probe, and lowered to
    /// [`WORKER_IDLE_RECV_SPINS`] once a quiet empty queue has actually parked
    /// the worker.
    recv_spin: std::cell::Cell<u32>,
}

impl JobReceiver {
    fn recv(&self) -> Option<Job> {
        let q = &*self.queue;
        let head = q.head.0.load(Ordering::Relaxed);
        loop {
            let tail = q.tail.0.load(Ordering::Acquire);
            if head != tail {
                // A backlog behind the item being popped means the producer is
                // still bursting; keep the longer spin budget for the follow-up
                // receive so the burst stays off the condvar.
                if head.wrapping_add(1) != tail {
                    self.recv_spin.set(WORKER_RECV_SPINS);
                }
                // SAFETY: `head != tail` observed with `Acquire` proves the
                // producer finished writing `slots[head & JOB_RING_MASK]` and
                // will not overwrite it until `head` advances with `Release`.
                let job = unsafe { (*q.slots[head & JOB_RING_MASK].get()).take() };
                q.head.0.store(head.wrapping_add(1), Ordering::Release);
                q.wake_producer_if_parked();
                return job;
            }
            if q.closed.load(Ordering::Acquire) {
                // Re-check `tail` once after observing `closed` so any job sent
                // before `JobSender::drop` is drained before exiting.
                if head != q.tail.0.load(Ordering::Acquire) {
                    continue;
                }
                return None;
            }
            let mut found = false;
            for _ in 0..self.recv_spin.get() {
                std::hint::spin_loop();
                if head != q.tail.0.load(Ordering::Acquire) || q.closed.load(Ordering::Acquire) {
                    found = true;
                    break;
                }
            }
            if found {
                // A producer arrived inside the active spin window; keep the
                // longer budget for the next empty check.
                self.recv_spin.set(WORKER_RECV_SPINS);
                continue;
            }
            let mut guard = q
                .park_mu
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            q.consumer_parked.store(true, Ordering::Release);
            // Formal Dekker fence pairing with `wake_consumer_if_parked`'s
            // `fence(SeqCst)` after `tail.store(..., Release)` / `close()`.
            std::sync::atomic::fence(Ordering::SeqCst);
            if head != q.tail.0.load(Ordering::Acquire) || q.closed.load(Ordering::Acquire) {
                q.consumer_parked.store(false, Ordering::Relaxed);
                continue;
            }
            // A producer racing the park recheck above did not leave us idle.
            self.recv_spin.set(WORKER_IDLE_RECV_SPINS);
            guard = q
                .consumer_cv
                .wait(guard)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            q.consumer_parked.store(false, Ordering::Relaxed);
            drop(guard);
        }
    }
}

impl Drop for JobReceiver {
    fn drop(&mut self) {
        self.queue.close();
    }
}

fn job_channel(capacity: usize) -> (JobSender, JobReceiver) {
    assert!(capacity <= JOB_RING_SLOTS);
    let queue = Arc::new(JobQueue {
        slots: std::array::from_fn(|_| std::cell::UnsafeCell::new(None)),
        capacity,
        head: PaddedAtomicUsize(AtomicUsize::new(0)),
        tail: PaddedAtomicUsize(AtomicUsize::new(0)),
        closed: AtomicBool::new(false),
        consumer_parked: AtomicBool::new(false),
        producer_parked: AtomicBool::new(false),
        park_mu: Mutex::new(()),
        consumer_cv: Condvar::new(),
        producer_cv: Condvar::new(),
    });
    (
        JobSender {
            queue: Arc::clone(&queue),
            _not_sync: std::marker::PhantomData,
        },
        JobReceiver {
            queue,
            recv_spin: std::cell::Cell::new(WORKER_RECV_SPINS),
        },
    )
}

/// One table's host pre-gather slot.
///
/// The worker owns the buffer; this slot is the only thing the serving thread
/// and the worker share. `armed` stamps the one outstanding gather and makes a
/// second arm wait for the next window (the lookahead is opportunistic: a
/// busy table falls back to the captured mailbox, it never queues a second
/// 52 MB gather). A stale completion — the rung was abandoned, or another lane
/// took the slot — is dropped by the generation check.
struct PrefetchSlot {
    state: Mutex<PrefetchState>,
    done: Condvar,
    /// The current lookahead buffer base address. When `MailboxTable` owns a
    /// pinned `prefetch_plane`, `complete_prefetch_with` swaps it with the
    /// idle `staging[frame]` plane in O(1) and publishes the new address here
    /// (`Release`) before the next deferred prefetch job is sent.
    buffer: AtomicUsize,
    /// Generation currently owning this slot (`0` when idle or abandoned).
    /// Mirrored from `state.armed` under `self.state` so the prefetch worker
    /// can observe an abandoned lookahead lock-free and stop at its next
    /// chunk boundary instead of gathering unused rows.
    active_generation: AtomicU64,
    /// Generation whose completed [`PrearmDone`] has been published under
    /// `self.state` (`0` until published), enabling lock-free spin-before-park
    /// in [`Self::wait_inner`].
    done_generation: AtomicU64,
    /// Number of callers currently parked on `self.done`, allowing
    /// [`Self::publish`] and [`Self::abandon`] to skip `notify_all()` syscalls
    /// on the spin-ready fast path.
    waiters_parked: AtomicUsize,
    /// The table-wide cancellation word a deferred gather on this table is
    /// stamped with instead of the table's `cancel_generation`; only a stop
    /// moves it ([`cancel_jobs`]). Shared across every slot in the table's
    /// prefetch pool so a stop cancels all concurrent joiner gathers atomically.
    cancel: Arc<AtomicU64>,
}

#[derive(Default)]
struct PrefetchState {
    armed: Option<u64>,
    done: Option<PrearmDone>,
}

/// The worker's completion of one host prefetch.
#[derive(Clone, Debug)]
struct PrearmDone {
    generation: u64,
    rows: usize,
    failure: Option<Failure>,
    gather_ns: u64,
    gather_start_ns: u64,
    gather_end_ns: u64,
}

impl PrefetchSlot {
    #[cfg(test)]
    fn new(buffer: usize) -> Self {
        Self::with_cancel(buffer, Arc::new(AtomicU64::new(0)))
    }

    fn with_cancel(buffer: usize, cancel: Arc<AtomicU64>) -> Self {
        Self {
            state: Mutex::new(PrefetchState::default()),
            done: Condvar::new(),
            buffer: AtomicUsize::new(buffer),
            active_generation: AtomicU64::new(0),
            done_generation: AtomicU64::new(0),
            waiters_parked: AtomicUsize::new(0),
            cancel,
        }
    }

    /// Whether a host gather already owns this slot. Lock-free because every
    /// armed generation is strictly nonzero (`arm` stores `generation != 0`
    /// with `Release`; `abandon` and `wait` clear it to `0` with `Release`).
    #[inline]
    fn is_armed(&self) -> bool {
        self.active_generation.load(Ordering::Acquire) != 0
    }

    /// Claim the slot for `generation`, or `false` when a gather is still in
    /// flight (the caller keeps the captured mailbox for this rung).
    fn arm(&self, generation: u64) -> bool {
        debug_assert_ne!(generation, 0, "PrefetchSlot generation must be nonzero");
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if state.armed.is_some() {
            return false;
        }
        state.armed = Some(generation);
        state.done = None;
        self.done_generation.store(0, Ordering::Relaxed);
        self.active_generation.store(generation, Ordering::Release);
        true
    }

    /// Give up an arm whose rung was never launched. A gather still running
    /// for this stamp observes `active_generation != generation` at its next
    /// chunk boundary and any late publish is discarded.
    fn abandon(&self, generation: u64) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if state.armed == Some(generation) {
            state.armed = None;
            state.done = None;
            self.done_generation.store(0, Ordering::Relaxed);
            self.active_generation.store(0, Ordering::Release);
        }
        if self.waiters_parked.load(Ordering::Relaxed) != 0 {
            self.done.notify_all();
        }
    }

    /// Publish one completed gather. A completion whose rung was abandoned or
    /// superseded is dropped.
    fn publish(&self, done: PrearmDone) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if state.armed == Some(done.generation) {
            let gen = done.generation;
            state.done = Some(done);
            self.done_generation.store(gen, Ordering::Release);
            if self.waiters_parked.load(Ordering::Relaxed) != 0 {
                self.done.notify_all();
            }
        }
    }

    /// Wait for this generation's gather and release the slot immediately.
    fn wait(&self, generation: u64) -> Result<PrearmDone> {
        self.wait_inner(generation, true)
    }

    /// Wait for this generation's gather while keeping `state.armed` and its
    /// completion resident until [`PendingPrefetch`] drops (e.g. when the
    /// owning launch's [`Ticket`] retires after GPU DMA finishes reading a
    /// pinned prefetch plane).
    fn wait_hold(&self, generation: u64) -> Result<PrearmDone> {
        self.wait_inner(generation, false)
    }

    fn wait_inner(&self, generation: u64, release: bool) -> Result<PrearmDone> {
        let start = Instant::now();
        let deadline = start + MAILBOX_TIMEOUT;
        let spin = ember_cuda::SpinBudget::admit();
        if !spin.is_zero() {
            let _ = spin.spin(start, deadline, || {
                self.done_generation.load(Ordering::Acquire) == generation
                    || self.active_generation.load(Ordering::Acquire) != generation
            });
        }
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        loop {
            if release {
                if let Some(done) = state.done.take_if(|done| done.generation == generation) {
                    self.done_generation.store(0, Ordering::Relaxed);
                    state.armed = None;
                    self.active_generation.store(0, Ordering::Release);
                    return Ok(done);
                }
            } else if let Some(done) = state
                .done
                .as_ref()
                .filter(|done| done.generation == generation)
            {
                // A held slot keeps its completion until `PendingPrefetch`
                // drops and abandons it. A partial `ensure_pending_settled`
                // failure can then retry an already-settled table instead of
                // waiting for a completion that was already consumed.
                return Ok(done.clone());
            }
            if state.armed != Some(generation) {
                bail!("Engram prefetch generation {generation} was abandoned");
            }
            let now = Instant::now();
            if now >= deadline {
                bail!("Engram prefetch did not finish within {MAILBOX_TIMEOUT:?}");
            }
            self.waiters_parked.fetch_add(1, Ordering::Relaxed);
            let (next, timeout) = self
                .done
                .wait_timeout(state, deadline.saturating_duration_since(now))
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            self.waiters_parked.fetch_sub(1, Ordering::Relaxed);
            state = next;
            if timeout.timed_out() && state.done.is_none() {
                bail!("Engram prefetch did not finish within {MAILBOX_TIMEOUT:?}");
            }
        }
    }
}

/// One lane's outstanding host prefetch: the `(layer, pool_slot_index, slot)`
/// stamp per table and the row geometry the frames must fit.
///
/// Dropping it abandons the stamps, so a rung that never launches (a refused
/// ladder, a stop, a mismatched graph) cannot leave a table's slot armed.
pub(crate) struct PendingPrefetch {
    generation: u64,
    tokens: usize,
    live_tokens: usize,
    rows: Vec<usize>,
    tables: Vec<(u32, usize, Arc<PrefetchSlot>)>,
    /// Single-lane prompt window `(start, end, prompt_fingerprint)` hashed by
    /// this prefetch, used by packed prefill rung-0 stitching to verify exact
    /// window parity before concatenating per-lane admission gathers.
    window: Option<(usize, usize, u64)>,
    /// Rank-local Zig-Zag CP shard plan when this deferred prefetch gathered
    /// only this rank's disjoint CP token slices (`None` for full-window
    /// prefetches). Completion fails closed unless the launched graph resolves
    /// to the exact same `Option<CpShardPlan>`.
    cp_shard: Option<CpShardPlan>,
    /// Live tokens already uploaded from the front of this non-CP buffer via
    /// [`MailboxDelivery::complete_prefetch_prefix_slice`] (`0` until sliced).
    consumed_tokens: usize,
    /// True once every table's `PrefetchSlot` has finished gathering and is
    /// held via `wait_hold` across sub-chunk slices.
    settled: bool,
}

impl PendingPrefetch {
    /// A pool index is local to one delivery. Check the whole binding before
    /// indexing per-table rows, waiting on a worker, or swapping pinned planes.
    fn validate_tables(&self, tables: &[MailboxTable]) -> Result<()> {
        if self.tables.len() != tables.len() {
            bail!(
                "Engram prefetch names {} table(s) for {} table(s)",
                self.tables.len(),
                tables.len()
            );
        }
        if self.rows.len() != tables.len() {
            bail!(
                "Engram prefetch names {} row count(s) for {} table(s)",
                self.rows.len(),
                tables.len()
            );
        }
        for (index, ((layer, slot_index, slot), table)) in
            self.tables.iter().zip(tables).enumerate()
        {
            if *layer != table.layer {
                bail!(
                    "Engram prefetch table {index} is layer {layer}, not {}",
                    table.layer
                );
            }
            let Some(buffer) = table.prefetch_pool.get(*slot_index) else {
                bail!(
                    "Engram layer {layer} prefetch slot {slot_index} is out of range ({})",
                    table.prefetch_pool.len()
                );
            };
            if !Arc::ptr_eq(slot, &buffer.slot) {
                bail!(
                    "Engram layer {layer} prefetch slot {slot_index} belongs to another delivery"
                );
            }
        }
        Ok(())
    }

    /// Whether this single-lane deferred prefetch gathered the exact immutable
    /// prompt window `(start, end, prompt_hash)` with no consumed prefix.
    pub(crate) fn matches_window(&self, start: usize, end: usize, prompt_hash: u64) -> bool {
        self.consumed_tokens == 0 && self.window == Some((start, end, prompt_hash))
    }

    /// Whether this prefetch's CP Zig-Zag shard plan matches `expected`.
    pub(crate) fn matches_cp_shard(&self, expected: Option<CpShardPlan>) -> bool {
        self.cp_shard == expected
    }

    #[cfg(test)]
    pub(crate) fn for_window_test(
        tokens: usize,
        live_tokens: usize,
        ids: &[u32],
        start: usize,
        end: usize,
    ) -> Self {
        Self {
            generation: 1,
            tokens,
            live_tokens,
            rows: Vec::new(),
            tables: Vec::new(),
            window: Some((start, end, engram_window_fingerprint(ids, start, end))),
            cp_shard: None,
            consumed_tokens: 0,
            settled: false,
        }
    }

    #[cfg(test)]
    pub(crate) fn with_cp_shard_for_test(mut self, cp_shard: Option<CpShardPlan>) -> Self {
        self.cp_shard = cp_shard;
        self
    }
}

impl Drop for PendingPrefetch {
    fn drop(&mut self) {
        for (_, _, slot) in &self.tables {
            slot.abandon(self.generation);
        }
    }
}

/// Why a launch's delivery failed. A failure is always published on the
/// staging flag before `finish` reads it, so the device is never left waiting
/// for a worker that will not signal.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Failure {
    /// The launch was aborted before its mailbox published.
    Cancelled,
    /// The graph did not publish its sequence before the deadline.
    Timeout { sequence: i64 },
    /// The row gather failed (a bad id, an I/O error, a short read).
    Gather(String),
    /// The worker thread panicked; the staging plane was zeroed.
    Panicked(String),
    /// The worker thread exited without publishing this generation.
    WorkerGone,
}

impl fmt::Display for Failure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cancelled => f.write_str("mailbox delivery cancelled"),
            Self::Timeout { sequence } => {
                write!(f, "mailbox did not publish sequence {sequence} in time")
            }
            Self::Gather(detail) => write!(f, "mailbox gather failed: {detail}"),
            Self::Panicked(detail) => write!(f, "mailbox worker panicked: {detail}"),
            Self::WorkerGone => f.write_str("mailbox worker exited before it published"),
        }
    }
}

/// The raw pointers and geometry one worker thread owns.
///
/// Per-frame failure slots with a lock-free empty fast path.
///
/// Healthy decode rounds clear the armed frame on enqueue (`arm` /
/// `commit_prefetch`) and take the retiring frame in `finish`. Guarding the
/// mutex with per-frame `AtomicBool` presence bits bypasses mutex acquisition
/// on every healthy round while preserving linearizable `Release`/`Acquire`
/// failure visibility.
struct ErrorSlots {
    has_error: [AtomicBool; STAGING_FRAMES],
    slots: Mutex<[Option<Failure>; STAGING_FRAMES]>,
}

impl ErrorSlots {
    fn new() -> Self {
        Self {
            has_error: std::array::from_fn(|_| AtomicBool::new(false)),
            slots: Mutex::new(std::array::from_fn(|_| None)),
        }
    }

    fn clear(&self, frame: usize) {
        if !self.has_error[frame].load(Ordering::Acquire) {
            return;
        }
        let mut guard = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard[frame] = None;
        self.has_error[frame].store(false, Ordering::Release);
    }

    fn record(&self, frame: usize, failure: Failure) {
        let mut guard = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard[frame] = Some(failure);
        self.has_error[frame].store(true, Ordering::Release);
    }

    fn take(&self, frame: usize) -> Option<Failure> {
        if !self.has_error[frame].load(Ordering::Acquire) {
            return None;
        }
        let mut guard = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let taken = guard[frame].take();
        self.has_error[frame].store(false, Ordering::Release);
        taken
    }

    #[cfg(test)]
    fn is_all_none(&self) -> bool {
        self.slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .all(Option::is_none)
    }

    #[cfg(test)]
    fn peek(&self, frame: usize) -> Option<Failure> {
        self.slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)[frame]
            .clone()
    }
}

/// The two staging frames are the same in every table: the delivery cycles
/// frame 0, 1, 0, … in lockstep, so a table's worker can write one frame while
/// the transfer stream still uploads the other.
struct WorkerSetup {
    layer: u32,
    geometry: MailboxGeometry,
    ring: usize,
    ring_flag: usize,
    staging_flag: [usize; STAGING_FRAMES],
    staging: Arc<[AtomicUsize; STAGING_FRAMES]>,
    /// Generation whose ring ids this worker has already copied. `begin` waits
    /// for the previous launch's value before it clears the shared ring word.
    ring_consumed: Arc<AtomicU64>,
    error: Arc<ErrorSlots>,
    stats: Arc<[Stats; STAGING_FRAMES]>,
    /// Legacy pageable lookahead buffer used only by CPU test harnesses that
    /// construct `WorkerSetup` directly without a pinned `prefetch_plane`.
    /// Production boots allocate a CUDA-pinned `MailboxTable::prefetch_plane`
    /// and leave this vector empty.
    prefetch: Vec<u8>,
    /// The rank's gather counters, shared by every table's worker.
    gather: Arc<EngramGatherCounters>,
    /// Optional cross-rank single-flight hash/gather handle for shared
    /// `SpanLocal` tables (`None` on single-rank worlds and sharded TP4).
    shared: Option<shared_gather::SharedTableHandle>,
    /// How long the worker waits for the graph's ring sequence: the serving
    /// loop's [`MAILBOX_TIMEOUT`]. A test that parks a worker shortens it.
    ring_timeout: Duration,
    /// The CPU stream model can advance just this job past its ring deadline.
    #[cfg(test)]
    expire_ring_generation: Option<Arc<AtomicU64>>,
}

/// Setup for one table's dedicated deferred-prefetch worker.
///
/// Kept off the table's decode mailbox worker so a multi-megabyte prefill
/// lookahead gather never head-of-line blocks a live decode round's
/// `engram_<layer>_ready` handshake, and a parked decode ring wait never
/// delays starting a joiner's next-rung gather.
struct PrefetchWorkerSetup {
    layer: u32,
    geometry: MailboxGeometry,
    /// Legacy pageable lookahead buffer used only by CPU test harnesses that
    /// have no pinned `prefetch_plane`. Production boots leave this empty.
    prefetch: Vec<u8>,
    /// The rank's gather counters, shared by every table's workers.
    gather: Arc<EngramGatherCounters>,
    /// Optional cross-rank single-flight hash/gather handle for shared
    /// `SpanLocal` tables (`None` on single-rank worlds and sharded TP4).
    shared: Option<shared_gather::SharedTableHandle>,
    /// Optional test hook invoked immediately before starting a prefetch
    /// gather so CPU tests can deterministically overlap decode and prefetch.
    #[cfg(test)]
    before_gather: Option<Arc<dyn Fn() + Send + Sync>>,
}

/// One table's pinned staging frames and transfer stream.
/// Backing host buffer for one deferred prefill lookahead slot.
///
/// Pinned slots are pre-allocated once at boot and swapped in O(1) with the
/// idle `MailboxTable::staging[frame]` plane at launch (zero memcpy, zero
/// mid-serve `cuMemHostAlloc`). Pageable overflow slots are allocated lazily
/// when concurrent joiners exceed the pinned pool (avoiding CUDA implicit
/// device-wide synchronization mid-serve) and copy only the rung's live rows
/// into `staging[frame]` at launch.
enum PrefetchBacking {
    /// CUDA-pinned DEVICEMAP | WRITECOMBINED plane, O(1)-swappable with `staging[frame]`.
    Pinned(ember_cuda::Pinned),
    /// Lazily allocated pageable overflow buffer (`staging_bytes` bytes).
    Pageable(#[allow(dead_code)] Box<[u8]>),
    /// External buffer owned by `WorkerSetup::prefetch` or a test fixture.
    #[cfg(all(test, not(feature = "cuda")))]
    External,
}

/// One table-owned deferred prefill lookahead slot and its backing host buffer.
struct PrefetchBuffer {
    slot: Arc<PrefetchSlot>,
    backing: PrefetchBacking,
}

struct MailboxTable {
    layer: u32,
    geometry: MailboxGeometry,
    ring: u64,
    stream: u64,
    event: u64,
    /// The graph's device-visible mailbox flag is the ring's last i64; each
    /// frame has its own mapped staging flag and DEVICEMAP plane. Owned here
    /// for its lifetime; launches read the boot-cached device alias below.
    staging_flag: [ember_cuda::Pinned; STAGING_FRAMES],
    /// Boot-cached `cuMemHostGetDevicePointer_v2` aliases for `staging_flag`,
    /// avoiding a driver lookup on every launch × table × rank.
    staging_flag_dev: [u64; STAGING_FRAMES],
    staging: [ember_cuda::Pinned; STAGING_FRAMES],
    /// Live base addresses of `staging[0..STAGING_FRAMES]`, shared with the
    /// worker so an O(1) pinned swap with a pinned prefetch slot updates the
    /// address the worker writes on subsequent launches without any memcpy.
    staging_ptrs: Arc<[AtomicUsize; STAGING_FRAMES]>,
    sender: Option<JobSender>,
    worker: Option<JoinHandle<()>>,
    /// Dedicated off-decode worker channel for deferred prefill lookahead
    /// gathers (`None` only in legacy CPU harnesses that run a single worker).
    prefetch_sender: Option<JobSender>,
    prefetch_worker: Option<JoinHandle<()>>,
    /// Cancellation generation for this table. `abort` increments it; every
    /// job carries the value it saw at enqueue and is cancelled only when
    /// this word no longer matches. A new job after an abort therefore starts
    /// uncancelled without clearing a bit an old worker still reads.
    cancel_generation: Arc<AtomicU64>,
    /// Stop-only cancellation word shared by every [`PrefetchSlot`] in
    /// `prefetch_pool` ([`cancel_jobs`]).
    prefetch_cancel: Arc<AtomicU64>,
    /// One failure slot per frame: an aborted launch's late error cannot fail
    /// the next request, and two outstanding launches cannot overwrite each
    /// other's failure.
    error: Arc<ErrorSlots>,
    stats: Arc<[Stats; STAGING_FRAMES]>,
    ring_consumed: Arc<AtomicU64>,
    /// Pool of deferred host lookahead slots owned by this table. Pinned
    /// zero-copy slots come first (`0..pinned`), followed by lazily allocated
    /// pageable overflow slots up to `prefetch_max_slots`.
    prefetch_pool: Vec<PrefetchBuffer>,
    /// Maximum pool size for this table (`PREFETCH_POOL_SLOTS` when backed by
    /// a dedicated prefetch worker; `1` for legacy shared-worker harnesses).
    prefetch_max_slots: usize,
}

impl MailboxTable {
    fn ring_flag(&self) -> *mut i64 {
        // SAFETY: the ring is a package-declared mapped-host allocation and the
        // table validated its capacity and alignment at boot.
        unsafe { (self.ring as *mut i64).add(self.geometry.ring_words - 1) }
    }

    /// Whether this table can accept another concurrent deferred prefetch
    /// without blocking (either an idle pool slot exists or the pool can grow
    /// with a lazy pageable overflow buffer).
    fn has_free_prefetch_slot(&self) -> bool {
        self.prefetch_pool.iter().any(|buf| !buf.slot.is_armed())
            || self.prefetch_pool.len() < self.prefetch_max_slots
    }

    /// Claim an idle slot for `generation`, preferring boot-allocated pinned
    /// slots (`0..pinned`) for O(1) zero-copy swaps and falling back to a
    /// lazily allocated pageable buffer up to `prefetch_max_slots`.
    fn claim_prefetch_slot(&mut self, generation: u64) -> Option<(usize, Arc<PrefetchSlot>)> {
        for (idx, buf) in self.prefetch_pool.iter().enumerate() {
            if buf.slot.arm(generation) {
                return Some((idx, Arc::clone(&buf.slot)));
            }
        }
        if self.prefetch_pool.len() >= self.prefetch_max_slots {
            return None;
        }
        let backing_buf = vec![0u8; self.geometry.staging_bytes].into_boxed_slice();
        let ptr = backing_buf.as_ptr() as usize;
        let slot = Arc::new(PrefetchSlot::with_cancel(
            ptr,
            Arc::clone(&self.prefetch_cancel),
        ));
        let armed = slot.arm(generation);
        debug_assert!(armed, "fresh prefetch slot must arm immediately");
        let idx = self.prefetch_pool.len();
        self.prefetch_pool.push(PrefetchBuffer {
            slot: Arc::clone(&slot),
            backing: PrefetchBacking::Pageable(backing_buf),
        });
        Some((idx, slot))
    }
}

/// The transfer-stream operations one launch enqueues, in order.
///
/// Split from `Session` so the ordering edge the successor race depends on is
/// executable in a CPU test: the consumer wait must precede both HtoD copies.
trait FrameTransfer {
    fn wait_consumer(&self, event: u64) -> Result<()>;
    fn wait_staging(&self, addr: u64, generation: u32) -> Result<()>;
    fn upload(&self, dst: u64, src: *const u8, bytes: usize, what: &'static str) -> Result<()>;
    /// Upload both weight and scale planes of one frame.
    ///
    /// The default submits the two planes sequentially via [`Self::upload`];
    /// [`CudaFrameTransfer`] overrides this on the SM mailbox-copy path to
    /// launch `ember_mailbox_copy_pair` once using the frame's boot-cached
    /// `DEVICEMAP` alias.
    #[allow(clippy::too_many_arguments)]
    fn upload_pair(
        &self,
        weight_dst: u64,
        weight_src: *const u8,
        weight_bytes: usize,
        scale_dst: u64,
        scale_src: *const u8,
        scale_bytes: usize,
        _scale_offset: usize,
    ) -> Result<()> {
        if weight_bytes > 0 {
            self.upload(weight_dst, weight_src, weight_bytes, "weight")?;
        }
        if scale_bytes > 0 {
            self.upload(scale_dst, scale_src, scale_bytes, "scale")?;
        }
        Ok(())
    }
    fn record_ready(&self) -> Result<()>;
}

/// The production transfer stream: one `cuStreamWaitValue32`, one
/// `cuStreamWaitEvent`, one batched (or two scalar) HtoD copies (or one fused
/// SM copy kernel on the captured mailbox path) and `cuEventRecord`.
struct CudaFrameTransfer<'a> {
    cuda: &'a ember_cuda::Cuda,
    stream: u64,
    event: u64,
    layer: u32,
    sm_copy: Option<ember_cuda::Function>,
    /// Boot-cached `DEVICEMAP` device alias of the active staging frame's base
    /// pointer (`Some` on the SM mailbox-copy path; `None` for Copy-Engine
    /// HtoD transfers).
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    staging_dev: Option<u64>,
}

impl FrameTransfer for CudaFrameTransfer<'_> {
    fn wait_consumer(&self, event: u64) -> Result<()> {
        self.cuda
            .stream_wait_event(self.stream, event)
            .with_context(|| format!("Engram layer {} consumer wait", self.layer))
    }

    fn wait_staging(&self, addr: u64, generation: u32) -> Result<()> {
        self.cuda
            .stream_wait_value32(self.stream, addr, generation)
            .with_context(|| format!("Engram layer {} staging wait", self.layer))
    }

    fn upload(&self, dst: u64, src: *const u8, bytes: usize, what: &'static str) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        // SAFETY: `src` names `bytes` inside a DEVICEMAP-pinned frame the
        // caller owns; the destination is the package's signed compact plane.
        unsafe {
            match &self.sm_copy {
                Some(kernel) => self
                    .cuda
                    .upload_mailbox_sm(kernel, self.stream, dst, src, bytes),
                None => self.cuda.copy_htod_async_raw(self.stream, dst, src, bytes),
            }
        }
        .with_context(|| format!("Engram layer {} {what} upload", self.layer))
    }

    fn upload_pair(
        &self,
        weight_dst: u64,
        weight_src: *const u8,
        weight_bytes: usize,
        scale_dst: u64,
        scale_src: *const u8,
        scale_bytes: usize,
        scale_offset: usize,
    ) -> Result<()> {
        #[cfg(feature = "cuda")]
        if let (Some(kernel), Some(base_dev)) = (&self.sm_copy, self.staging_dev) {
            let scale_dev = base_dev.checked_add(scale_offset as u64).ok_or_else(|| {
                anyhow::anyhow!("Engram layer {} scale device alias overflow", self.layer)
            })?;
            // SAFETY: `base_dev` is the `DEVICEMAP` device alias of the live
            // `Pinned::new_mapped` staging frame (`staging_bytes` long), and
            // `scale_offset + scale_bytes <= staging_bytes` by
            // `MailboxGeometry::resolve`. Both device destinations are this
            // table's signed compact planes, ordered after the consumer and
            // staging waits already enqueued on `self.stream`.
            return unsafe {
                self.cuda.upload_mailbox_sm_pair_dev(
                    kernel,
                    self.stream,
                    weight_dst,
                    base_dev,
                    weight_bytes,
                    scale_dst,
                    scale_dev,
                    scale_bytes,
                )
            }
            .with_context(|| format!("Engram layer {} weight+scale upload", self.layer));
        }
        #[cfg(not(feature = "cuda"))]
        let _ = scale_offset;
        raw_batch::dispatch_non_sm_pair_upload(
            self.stream,
            self.sm_copy.is_none() && self.cuda.htod_batch_available(),
            weight_dst,
            weight_src,
            weight_bytes,
            scale_dst,
            scale_src,
            scale_bytes,
            |copies| {
                // SAFETY: `weight_src` and `scale_src` name disjoint readable spans
                // inside the live DEVICEMAP-pinned staging frame owned by the caller
                // (`scale_offset + scale_bytes <= staging_bytes`), and both device
                // destinations are this table's signed compact planes ordered after
                // the consumer and staging waits already enqueued on `self.stream`.
                unsafe { self.cuda.copy_htod_batch_async_raw(self.stream, copies) }
                    .with_context(|| format!("Engram layer {} weight+scale upload", self.layer))
            },
            |dst, src, bytes, what| self.upload(dst, src, bytes, what),
        )
    }

    fn record_ready(&self) -> Result<()> {
        self.cuda
            .event_record(self.event, self.stream)
            .with_context(|| format!("Engram layer {} readiness event", self.layer))
    }
}

/// A transfer-stream drain must also prove the worker has stopped writing.
/// Publish the job only once that stream waits for its generation. If the
/// channel closed, no worker will release the wait, so do it here instead.
fn dispatch_staging_job(
    transfer: &impl FrameTransfer,
    consumer: Option<u64>,
    device_flag: u64,
    host_flag: &AtomicU32,
    sender: &JobSender,
    job: Job,
) -> Result<()> {
    if let Some(event) = consumer {
        transfer.wait_consumer(event)?;
    }
    let generation = job.generation;
    let dispatched = transfer
        .wait_staging(device_flag, generation)
        .and_then(|()| {
            sender
                .send(job)
                .map_err(|_| anyhow::anyhow!("mailbox worker is gone"))
        });
    if dispatched.is_err() {
        // A driver error need not prove the wait was never queued. No
        // upload follows this failure, so only the flag needs publishing.
        host_flag.store(generation, Ordering::Release);
    }
    dispatched
}

/// Enqueue one frame's transfer work.
///
/// Order is the safety property: the consumer-completed wait comes first, so a
/// successor's HtoD cannot overwrite the shared device compact plane while the
/// previous graph's `_lookup` can still read it. Then the worker's staging
/// generation releases the frame, the two planes copy at destination offset 0,
/// and the readiness event releases the waiting graph. Destination offset 0
/// leaves the dead tail untouched.
fn enqueue_frame_copy(
    transfer: &impl FrameTransfer,
    staging_flag: u64,
    generation: u32,
    consumer: Option<u64>,
    geometry: &MailboxGeometry,
    staging: *const u8,
    rows: usize,
    // Whether the worker must publish `generation` on the frame's staging
    // flag before the copy. A host prefetch's frame was filled on the serving
    // thread, so there is no worker write to wait for; the copy still waits
    // for the previous graph's consumer event.
    staged: bool,
) -> Result<()> {
    if let Some(event) = consumer {
        transfer.wait_consumer(event)?;
    }
    if staged {
        transfer.wait_staging(staging_flag, generation)?;
    }
    let weight_bytes = geometry.weight_bytes(rows);
    let scale_bytes = geometry.scale_bytes(rows);
    if weight_bytes > 0 || scale_bytes > 0 {
        // SAFETY: `staging` is the base of a frame of `geometry.staging_bytes`;
        // `scale_offset + scale_bytes(rows) <= staging_bytes` by the geometry
        // check, so the scale region is inside the same allocation.
        let scale = unsafe { staging.add(geometry.scale_offset) };
        transfer.upload_pair(
            geometry.weight_va,
            staging,
            weight_bytes,
            geometry.scale_va,
            scale,
            scale_bytes,
            geometry.scale_offset,
        )?;
    }
    transfer.record_ready()
}

/// The n-gram look-back DSV41's maximum order 4 needs: the hasher at position
/// `i` reads `i-3..=i`. The signed table's multiplier count is the authority
/// (`host_prefill_rows` reads it per table); this constant names the DSV41
/// case the tests and the doc use.
#[cfg(test)]
const ENGRAM_LOOKBACK: usize = 3;

/// Hash one prefill window on the host, in the same `[position][head]` order
/// the device `_hash` node writes to the mailbox ring.
///
/// `start..end` is the live window in `prompt` (raw tokenizer ids). Positions
/// whose id is outside the signed token map are the reference's DEAD marker;
/// their compact rows are `-1`, which `RowSource::stage_ids` zero-fills and
/// the consumer masks. A blocked n-gram inside the window still hashes the
/// pad row, exactly as `EngramHasher::row_ids` does.
///
/// The graph's `_hash` publishes a different id for a live out-of-vocabulary
/// (image) position: it compresses the token to `-1`, hashes the **pad** row
/// and publishes that nonnegative id, while this function replaces all
/// `heads` ids for the position with `-1`. The DSV41 mix masks image
/// positions, so the consumer never reads either id there; this is a
/// host/graph row-id difference on a masked position, not a different text
/// output. `ef885_window_ids_vs_pinned_graph_equation` pins the host `-1` and
/// the graph's nonnegative id for every position of a window.
#[cfg(test)]
fn host_prefill_rows(
    catalog: &ember_core::engram::EngramCatalog,
    table: &ember_core::engram::EngramTable,
    prompt: &[u32],
    start: usize,
    end: usize,
) -> Result<Vec<i64>> {
    if start >= end || end > prompt.len() {
        bail!(
            "Engram lookahead window {start}..{end} is outside the {}-token prompt",
            prompt.len()
        );
    }
    let hasher = table.hasher(catalog)?;
    Ok(hasher.hash_window_u32_to_i64(prompt, start, end)?)
}

fn host_prefill_rows_compiled(
    compiled: &ember_core::engram::CompiledEngramHasher,
    catalog: &ember_core::engram::EngramCatalog,
    table: &ember_core::engram::EngramTable,
    prompt: &[u32],
    start: usize,
    end: usize,
) -> Result<Vec<i64>> {
    if start >= end || end > prompt.len() {
        bail!(
            "Engram lookahead window {start}..{end} is outside the {}-token prompt",
            prompt.len()
        );
    }
    Ok(compiled.hash_window_u32_to_i64(catalog, table, prompt, start, end)?)
}

fn trace_engram_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("EMBER_TRACE_ENGRAM").is_some())
}

/// One armed launch. `finish` pops the oldest ticket, so a prefetched
/// successor's delivery is reported by the step that consumes it, not by the
/// step that armed it.
struct Ticket {
    /// The `begin` generation that armed this ticket. A launch's RAII guard
    /// uses it to tell whether its ticket was finished or is still armed.
    generation: u32,
    frame: usize,
    graph: std::rc::Rc<str>,
    sequence: i64,
    /// The graph's packed-token capacity.
    tokens: usize,
    /// The live prefix this launch consumes; the uploaded row extent.
    live_tokens: usize,
    rows: usize,
    /// Host time of this launch's consumer-event record (`ENGRAM_EPOCH`-
    /// relative). Compared with the frame's `gather_end_ns`, a positive
    /// difference is the lookahead's headroom before its own launch.
    launch_ns: u64,
    /// Whether the frame came from the deferred host lookahead (its rows were
    /// gathered before this launch and copied in at arm time).
    host_prefetch: bool,
    /// Pinned prefetch slots whose planes are read directly by async GPU DMA
    /// during this launch (multi-lane packed rung-0 stitching). Held here until
    /// `finish` (after `stream_sync`) or `abort` (after transfer-stream sync)
    /// pops the ticket and releases each slot back to `prefetch_pool`.
    _held_prefetches: Vec<PendingPrefetch>,
}

/// The launch ledger shared between the delivery and its launch guards.
///
/// A guard must be able to clear its own ticket without borrowing the whole
/// `MailboxDelivery` (which the owning launch record cannot keep alongside its
/// other fields). Everything an abort mutates therefore lives here, behind one
/// `RefCell`; the tables and their worker handles stay in the delivery.
#[derive(Default)]
struct TicketState {
    tickets: std::collections::VecDeque<Ticket>,
    next_frame: usize,
    generation: u32,
    /// The generation of the last armed launch; its worker must copy the ring
    /// ids before the next launch clears the shared sequence word.
    last_armed: Option<u32>,
    /// The frame of the last launch whose consumer event was recorded and
    /// which the next copy must wait on. Survives `abort`: a failed successor
    /// must still be ordered after the last graph that actually ran.
    last_consumer: Option<usize>,
    /// The frame the last `begin` armed; `record_consumer` consumes it after
    /// the graph launch. A launch that never armed (no Engram rows) leaves it
    /// `None`.
    pending_frame: Option<usize>,
    /// Last armed graph name, interned so consecutive decode steps on the same
    /// graph avoid allocating a fresh `String` or taking atomic refcounts.
    last_graph: Option<std::rc::Rc<str>>,
}

impl TicketState {
    fn intern_graph(&mut self, graph: &str) -> std::rc::Rc<str> {
        if let Some(cached) = self.last_graph.as_ref() {
            if cached.as_ref() == graph {
                return std::rc::Rc::clone(cached);
            }
        }
        let interned: std::rc::Rc<str> = std::rc::Rc::from(graph);
        self.last_graph = Some(std::rc::Rc::clone(&interned));
        interned
    }
}

/// The delivery's abort action, shared with every launch guard.
type AbortAction = std::rc::Rc<dyn Fn()>;

/// RAII ownership of one armed launch's ticket.
///
/// Every launch that arms an Engram ticket carries one of these from the moment
/// `begin` returns until that launch is drained, whichever path abandons it
/// first: the completion-group release, a failed lookahead prefetch after the
/// current launch was armed, or a pipelined group dropped by
/// `restore_dense_groups`. Drop therefore guarantees the ticket FIFO never
/// outlives its launch:
///
/// - a normal drain calls `MailboxDelivery::finish`, which pops this ticket;
///   the guard then finds nothing armed and does nothing;
/// - every abandoned launch drops its record, and the guard runs
///   `MailboxDelivery::abort` so the next request's `finish` pops its **own**
///   ticket.
///
/// Exactly one of the two happens because `finish` removes the generation from
/// the same ledger Drop inspects.
pub(crate) struct EngramTicketGuard {
    state: std::rc::Rc<std::cell::RefCell<TicketState>>,
    abort: AbortAction,
    /// The same abort without the transfer-stream waits, used when the rank is
    /// stopping: the ledger still clears, but a worker parked in row-gather I/O
    /// cannot hold the rank past the drain bound.
    abort_stop: AbortAction,
    generation: u32,
}

impl Drop for EngramTicketGuard {
    fn drop(&mut self) {
        let armed = self
            .state
            .borrow()
            .tickets
            .iter()
            .any(|ticket| ticket.generation == self.generation);
        if armed {
            if crate::serve::shutdown::requested() {
                (self.abort_stop)();
            } else {
                (self.abort)();
            }
        }
    }
}

/// All tables' delivery state.
pub(crate) struct MailboxDelivery {
    tables: Vec<MailboxTable>,
    /// The signed catalog, kept behind an `Arc` so worker threads can hash
    /// prefill windows in parallel without cloning the 99,092-entry token map.
    /// The row bytes a lookahead uploads are the same rows the device `_hash`
    /// would name for the same packed window; the catalog is the authority
    /// for that hash.
    catalog: Arc<ember_core::engram::EngramCatalog>,
    /// Precomputed table hash reciprocals keyed by layer id, compiled once at
    /// boot and shared with workers via `Arc` so prefill lookahead rungs avoid
    /// per-rung 64-bit divisions and serving-thread hashing.
    compiled_hashers: Vec<(u32, Arc<ember_core::engram::CompiledEngramHasher>)>,
    state: std::rc::Rc<std::cell::RefCell<TicketState>>,
    /// Stamps one deferred host prefetch. Separate from the launch generation:
    /// a prefetch is claimed when the rung before it launches and consumed
    /// when its own rung launches, which can be several launches later.
    prefetch_generation: u64,
    /// Armed deferred host lookahead for the next predicted multi-lane packed
    /// prefill cohort. Kept on the delivery so it survives interleaved decode
    /// steps across continuous boundaries and is automatically released on
    /// mismatch, drain, or stop.
    packed_lookahead: Option<ArmedPackedPrefetch>,
    /// Cancels every worker, syncs every transfer stream and clears the armed
    /// tickets. Shared with the guards so an abandoned launch record can run it
    /// from `Drop`, where no `&Session` is available.
    abort: AbortAction,
    /// The stop variant of [`Self::abort`]: clears the same ledger and cancels
    /// the same workers, but performs no transfer-stream wait, because a SIGINT
    /// stop must not be held by a worker that is still gathering rows.
    abort_stop: AbortAction,
    /// Set once a per-table `cuStreamSynchronize` is skipped or fails.
    /// A queued H2D may still read the pinned
    /// `MailboxTable.staging` plane or its mapped staging flag: this delivery
    /// must then be leaked by its owner (`Serving::drop`), never dropped,
    /// because `Drop` frees those planes and destroys the consumer events
    /// (#563 review 3499). Monotonic: a later synced abort does not clear it,
    /// because the disposition is an exit-time leak, not a recovery.
    unproven: std::rc::Rc<std::cell::Cell<bool>>,
    /// Set by [`Self::join_at_stop`] before it joins the workers.
    ///
    /// Each worker owns its table's `RowSource`, and dropping that source
    /// unmaps the table's read-only Engram weight plane
    /// (`ember_core::engram::source::MappedPlane::drop`). The mapping is one
    /// per table — 183.11 GiB of planes on the DSV41 package — and its unmap
    /// costs time proportional to the pages the boot touched, so a join that
    /// lets the worker drop the source puts that cost *inside* the stop's own
    /// path: the #608 receipt's `[  STOP  ] Exit.` landed at +4.8 s (`--mtp`)
    /// and +9.8 s (dense, after a cold 164k) with the mailbox workers in
    /// `__vm_munmap` (#601 follow-up). The process is about to `_exit(0)`,
    /// which reclaims the address space anyway, so a worker that ends on this
    /// disposition forgets its source instead of dropping it; a normal close
    /// (`Drop for MailboxDelivery`) still drops it.
    leak_row_sources: Arc<AtomicBool>,
    /// The rank's gather counters; `/metrics` holds a clone.
    gather: Arc<EngramGatherCounters>,
    /// RAII sharer registrations against `RankWorld::engram_shared_gather`
    /// (one per shared `SpanLocal` table on multi-rank worlds).
    shared_registrations: Vec<shared_gather::SharedTableRegistration>,
    /// Whether this process is running in a DP-EP world (`world.parallelism().is_dp_ep()`),
    /// used to classify Wide rank-distinct launches vs Narrow lockstep launches
    /// for cross-rank Engram coalescing.
    is_dp_ep_world: bool,
    /// Rank + signed CP prefill contract when all catalog tables are unsharded
    /// canonical 24-head `SpanLocal` planes, enabling Zig-Zag shard-only Engram
    /// gather and direct-offset HtoD upload on `cp{2,4}_prefill{T}` graphs.
    cp_context: Option<CpEngramContext>,
    /// Per-graph packed-token capacity cache for [`crate::serve::Serving::engram_rows_for`],
    /// avoiding repeated linear scans over `contracts.model.graphs` and
    /// `plan.buffers` (and avoiding per-step `HashMap` SipHash overhead) on
    /// every decode round.
    graph_rows_cache: std::cell::RefCell<Vec<(Box<str>, usize)>>,
    /// One completion event per staging frame, recorded on the **serving**
    /// stream after the graph that consumes the frame's device rows. The next
    /// launch's transfer stream waits on it before its HtoD, so the shared
    /// device compact plane is never overwritten while the previous graph's
    /// `_lookup` can still read it. This is the official runtime's ordering
    /// edge: the readiness event releases the consumer, and the next producer
    /// is ordered after that consumer, not after the ring-id copy.
    consumer: [u64; STAGING_FRAMES],
    /// Owns the consumer events so `Drop` can destroy them. The readiness
    /// events belong to the session. `None` in the ledger tests, which never
    /// create an event.
    cuda: Option<std::rc::Rc<ember_cuda::Cuda>>,
    /// A witness held by the stop-disposition test ([`Self::witnessed_for_test`]):
    /// the test keeps a clone, so its strong count outlives this value exactly
    /// while the owner leaked the delivery rather than freeing the staging
    /// planes it owns. `Pinned` needs a device, so no CPU test can hold a real
    /// plane. Read only by being dropped, hence the `dead_code` allow.
    #[cfg(test)]
    #[allow(dead_code)]
    drop_witness: Option<std::rc::Rc<()>>,
    /// The thread half of one stand-in table, for the CPU stop test
    /// ([`Self::with_test_worker`]). A real `MailboxTable` needs pinned planes,
    /// which need a device; the channel and the join handle are what the stop
    /// disposition decides about, and they need no CUDA.
    #[cfg(test)]
    test_worker: Option<TestWorker>,
}

/// One stand-in mailbox worker: the part a stop joins.
#[cfg(test)]
struct TestWorker {
    sender: Option<std::sync::mpsc::Sender<()>>,
    worker: Option<JoinHandle<()>>,
}

/// Copy a completed non-pinned deferred prefetch buffer's live weight and scale
/// slices into the idle `table.staging[frame]` plane.
fn copy_prefetch_to_staging(table: &MailboxTable, slot: &PrefetchSlot, frame: usize, rows: usize) {
    copy_prefetch_slice_to_staging(table, slot, frame, 0, 0, rows);
}

fn copy_prefetch_to_staging_at(
    table: &MailboxTable,
    slot: &PrefetchSlot,
    frame: usize,
    row_offset: usize,
    rows: usize,
) {
    copy_prefetch_slice_to_staging(table, slot, frame, 0, row_offset, rows);
}

fn copy_prefetch_slice_to_staging(
    table: &MailboxTable,
    slot: &PrefetchSlot,
    frame: usize,
    src_row_offset: usize,
    dst_row_offset: usize,
    rows: usize,
) {
    // SAFETY: the prefetch buffer (pageable overflow or external test buffer)
    // and every staging frame hold `row_capacity * (weight_row + scale_row)`
    // bytes, and callers validate `src_row_offset + rows <= row_capacity` and
    // `dst_row_offset + rows <= row_capacity`. `slot.wait` / `slot.wait_hold`
    // already proved the worker finished writing the buffer; `staging[frame]`
    // is idle after the previous launch's `stream_sync`, and the two
    // allocations do not overlap.
    unsafe {
        let buffer = slot.buffer.load(Ordering::Acquire) as *const u8;
        let staging = table.staging[frame].as_ptr() as *mut u8;
        copy_prefetch_rows_to_staging(
            &table.geometry,
            buffer,
            staging,
            src_row_offset,
            dst_row_offset,
            rows,
        );
    }
}

/// Copy `rows` live weight and scale rows from a completed prefetch buffer into
/// a write-combined staging frame, then drain the write-combining fill buffers
/// before the caller enqueues the async HtoD that reads them.
///
/// # Safety
/// `src` and `dst` must each hold `geometry.staging_bytes` bytes, and both row
/// offsets plus `rows` must fit `geometry.row_capacity`.
#[inline]
unsafe fn copy_prefetch_rows_to_staging(
    geometry: &MailboxGeometry,
    src: *const u8,
    dst: *mut u8,
    src_row_offset: usize,
    dst_row_offset: usize,
    rows: usize,
) {
    let scale_offset = geometry.scale_offset;
    let weight_src_off = geometry.weight_bytes(src_row_offset);
    let scale_src_off = scale_offset + geometry.scale_bytes(src_row_offset);
    let weight_dst_off = geometry.weight_bytes(dst_row_offset);
    let scale_dst_off = scale_offset + geometry.scale_bytes(dst_row_offset);
    let weight_bytes = geometry.weight_bytes(rows);
    let scale_bytes = geometry.scale_bytes(rows);
    // SAFETY: the caller guarantees both allocations cover `staging_bytes` and
    // the two row spans fit `row_capacity`; the source and destination regions
    // are disjoint allocations.
    unsafe {
        if weight_bytes > 0 {
            std::ptr::copy_nonoverlapping(
                src.add(weight_src_off),
                dst.add(weight_dst_off),
                weight_bytes,
            );
        }
        if scale_bytes > 0 {
            std::ptr::copy_nonoverlapping(
                src.add(scale_src_off),
                dst.add(scale_dst_off),
                scale_bytes,
            );
        }
    }
    // The staging plane is `WRITECOMBINED`, which is weakly ordered: the copy
    // engine's async HtoD can observe stale/partially drained lines unless the
    // stores are fenced after the memcpy and before the enqueue.
    wc_store_fence();
}

/// Cancel one table's enqueued jobs for an abort.
///
/// Every ticketed job (the captured handshake, a staged lookahead) is stamped
/// with `cancel_generation`, so moving it cancels the job: its launch was
/// abandoned, and a ring wait for a graph that never runs must end. A
/// deferred host gather is stamped with its slot's word, which only a stop
/// moves (the drain bound). It belongs to no ticket and names no device
/// plane; its owner is a chunk-stepped joiner whose next rung still launches.
/// An ordinary abort (a fenced staged successor's guard, a fenced queued
/// round) that cancelled it failed that rung with `mailbox delivery
/// cancelled` and the world with it (#998). A joiner that is abandoned drops
/// its pending, which abandons the slot, and the late publish is discarded.
fn cancel_jobs(cancel_generation: &AtomicU64, prefetch_cancel: &AtomicU64, stop: bool) {
    // Move the generation, not a shared boolean: every job already enqueued
    // carries the old value and is cancelled; a job enqueued after this point
    // carries the new value and is not.
    cancel_generation.fetch_add(1, Ordering::AcqRel);
    if stop {
        prefetch_cancel.fetch_add(1, Ordering::AcqRel);
    }
}

/// Build the abort action shared by the delivery and its launch guards.
///
/// `tables` yields one `(transfer stream, cancellation generation, prefetch
/// slot)` per table ([`cancel_jobs`]). Keeping the action in a closure
/// (rather than putting the tables behind a shared `RefCell`) lets a guard
/// run the same abort from `Drop`, where no `&Session` or `&mut
/// MailboxDelivery` exists, without changing any table ownership.
///
/// `sync` returns true only after a successful transfer-stream synchronization;
/// it is a parameter so the CPU fuzz (`tests/abort_fuzz.rs`) runs this same
/// action over a real worker with no device.
///
/// `sync_streams` is `false` for the stop variant: the ticket ledger is still
/// cleared (so no later `finish` pops an abandoned launch's ticket) but the
/// transfer streams are not waited on. A worker parked in row-gather I/O
/// observes the generation move on its own schedule, and that wait is a device
/// wait no stop flag can wake; at a SIGINT stop the rank must reach its drain
/// instead of the 10 s watchdog.
///
/// The planes that skipped wait would have proven complete belong to the
/// **tables**, not the worker (`MailboxTable.staging` / `staging_flag`), so the
/// stop form also sets `unproven`: the delivery's owner leaks it instead of
/// letting `Drop` free pinned host memory a live `cuMemcpyHtoDAsync` may still
/// read (#563 review 3499).
fn abort_action(
    state: std::rc::Rc<std::cell::RefCell<TicketState>>,
    sync: std::rc::Rc<dyn Fn(u64) -> bool>,
    tables: impl IntoIterator<Item = (u64, Arc<AtomicU64>, Arc<AtomicU64>)>,
    unproven: std::rc::Rc<std::cell::Cell<bool>>,
    sync_streams: bool,
) -> AbortAction {
    let tables: Vec<_> = tables.into_iter().collect();
    std::rc::Rc::new(move || {
        if !sync_streams {
            unproven.set(true);
        }
        for (stream, cancel_generation, prefetch_cancel) in &tables {
            cancel_jobs(cancel_generation, prefetch_cancel, unproven.get());
            if !unproven.get() && !sync(*stream) {
                // A failed wait is no stronger than a skipped one. Do not
                // block on further streams after the rank has faulted.
                unproven.set(true);
            }
        }
        let mut state = state.borrow_mut();
        // The armed launches belong to the failed step. When the streams were
        // synced above, the workers have already copied their ring ids, so the
        // next launch may clear the word without a stale ticket; on the stop
        // variant they publish on their own schedule and the process is
        // exiting, so no later launch reads the ring again. The ticket FIFO is
        // cleared either way: a fenced/abandoned launch must not be reported by
        // the next request's `finish`.
        state.tickets.clear();
        state.last_armed = None;
        state.pending_frame = None;
        // `last_consumer` deliberately survives: the last graph that actually
        // launched may still read the device plane, so the next copy must keep
        // waiting on its event. A completed event costs nothing to wait on.
    })
}

/// The timeout a worker gives the device to publish its sequence. A graph that
/// never publishes must fail the request, not hang the serving stream.
const MAILBOX_TIMEOUT: Duration = Duration::from_secs(10);

impl MailboxDelivery {
    /// Open one worker and transfer stream per catalog table.
    ///
    /// The catalog, the plan's `engram_<layer>_requests` host allocation and
    /// the catalog's `ready_event` are all required: `full` is the captured
    /// handshake, not a fallback that guesses the ring. A package without the
    /// mailbox is refused at boot, never served with wrong rows.
    pub(crate) fn new(
        s: &mut Session,
        catalog: &ember_core::engram::EngramCatalog,
        sources: Vec<ember_core::engram::RowSource>,
        rank: usize,
    ) -> Result<Self> {
        if sources.len() != catalog.tables.len() {
            bail!(
                "Engram full delivery needs one row source per table ({} of {})",
                sources.len(),
                catalog.tables.len()
            );
        }
        let mut tables = Vec::with_capacity(catalog.tables.len());
        // Shared by every worker: a stop disposition is per delivery, and the
        // join that sets it is the only writer (#601 follow-up).
        let leak_row_sources = Arc::new(AtomicBool::new(false));
        let gather = Arc::new(EngramGatherCounters::default());
        let installed_world = crate::rank_group::installed();
        let is_dp_ep_world = installed_world
            .as_ref()
            .is_some_and(|world| world.parallelism().is_dp_ep());
        let cp_context = cp_shard::resolve_cp_context(installed_world.as_deref(), rank, catalog);
        let world_shared_gather = installed_world
            .filter(|world| world.degree() > 1)
            .map(|world| Arc::clone(world.engram_shared_gather()));
        let mut shared_registrations = Vec::new();
        let mut readiness_names = std::collections::BTreeSet::new();
        for (table, source) in catalog.tables.iter().zip(sources) {
            let layer = table.layer;
            let geometry = MailboxGeometry::resolve(&s.dir, &s.plan, table)?;
            if !table.buffers.ready_event.is_empty()
                && !s.engram_ready_events.contains(&table.buffers.ready_event)
            {
                // The caller populates the set from this catalog; an inconsistent
                // catalog is a programming error, not a package default.
                bail!(
                    "Engram layer {layer} readiness event {} was not registered",
                    table.buffers.ready_event
                );
            }
            let mut staging_flag: [ember_cuda::Pinned; STAGING_FRAMES] = (0..STAGING_FRAMES)
                .map(|frame| {
                    let mut flag = ember_cuda::Pinned::new_mapped(4)
                        .with_context(|| format!("Engram layer {layer} staging flag {frame}"))?;
                    // cuMemHostAlloc does not promise zeroed bytes; generation
                    // 0 means "not staged", so a nonzero boot value would
                    // release the first transfer stream early.
                    // SAFETY: the allocation is four bytes.
                    unsafe { std::ptr::write_bytes(flag.as_mut_ptr(), 0, 4) };
                    Ok(flag)
                })
                .collect::<Result<Vec<_>>>()?
                .try_into()
                .map_err(|_| anyhow::anyhow!("Engram layer {layer} frame count"))?;
            let staging_flag_dev: [u64; STAGING_FRAMES] = [
                staging_flag[0]
                    .device_ptr()
                    .with_context(|| format!("Engram layer {layer} staging flag 0 alias"))?,
                staging_flag[1]
                    .device_ptr()
                    .with_context(|| format!("Engram layer {layer} staging flag 1 alias"))?,
            ];
            let staging: [ember_cuda::Pinned; STAGING_FRAMES] = (0..STAGING_FRAMES)
                .map(|frame| {
                    // DEVICEMAP | WRITECOMBINED: staging planes are strictly
                    // CPU-write-only / GPU-PCIe-read-only (the 4-byte
                    // `staging_flag` above stays cacheable), avoiding CPU L1/L2/L3
                    // RFO cache pollution and bursting full write-combining lines
                    // across PCIe; `new_mapped_writecombined` resolves and caches
                    // the device alias via `cuMemHostGetDevicePointer_v2`.
                    ember_cuda::Pinned::new_mapped_writecombined(geometry.staging_bytes)
                        .with_context(|| format!("Engram layer {layer} staging plane {frame}"))
                })
                .collect::<Result<Vec<_>>>()?
                .try_into()
                .map_err(|_| anyhow::anyhow!("Engram layer {layer} frame count"))?;
            if !readiness_names.insert(table.buffers.ready_event.clone()) {
                bail!(
                    "Engram tables share the readiness event {}; each table needs its own wait",
                    table.buffers.ready_event
                );
            }
            let stream = s.cuda.stream_create()?;
            let event = s.readiness_event(&table.buffers.ready_event)?;
            let (sender, receiver) = job_channel(STAGING_FRAMES);
            let (prefetch_sender, prefetch_receiver) = job_channel(PREFETCH_QUEUE_DEPTH);
            let cancel_generation = Arc::new(AtomicU64::new(0));
            let error = Arc::new(ErrorSlots::new());
            let stats: Arc<[Stats; STAGING_FRAMES]> =
                Arc::new(std::array::from_fn(|_| Stats::default()));
            let ring_consumed = Arc::new(AtomicU64::new(0));
            // Pre-allocate up to `PREFETCH_PINNED_SLOTS` CUDA-pinned staging
            // planes once at boot (slot 0 mandatory, extra pinned slots
            // opportunistic within `MAX_PREFETCH_PINNED_BYTES_PER_TABLE`).
            // Every pinned slot swaps in O(1) with an idle `staging[frame]`
            // without any memcpy or mid-serve `cuMemHostAlloc`; concurrent
            // joiners beyond the pinned pool spill lazily to pageable host
            // buffers up to `PREFETCH_POOL_SLOTS`.
            let prefetch_cancel = Arc::new(AtomicU64::new(0));
            let mut prefetch_pool = Vec::with_capacity(PREFETCH_POOL_SLOTS);
            let first_plane = ember_cuda::Pinned::new_mapped_writecombined(geometry.staging_bytes)
                .with_context(|| format!("Engram layer {layer} prefetch plane"))?;
            prefetch_pool.push(PrefetchBuffer {
                slot: Arc::new(PrefetchSlot::with_cancel(
                    first_plane.as_ptr() as usize,
                    Arc::clone(&prefetch_cancel),
                )),
                backing: PrefetchBacking::Pinned(first_plane),
            });
            while prefetch_pool.len() < PREFETCH_PINNED_SLOTS
                && (prefetch_pool.len() + 1).saturating_mul(geometry.staging_bytes)
                    <= MAX_PREFETCH_PINNED_BYTES_PER_TABLE
            {
                let Ok(plane) =
                    ember_cuda::Pinned::new_mapped_writecombined(geometry.staging_bytes)
                else {
                    break;
                };
                prefetch_pool.push(PrefetchBuffer {
                    slot: Arc::new(PrefetchSlot::with_cancel(
                        plane.as_ptr() as usize,
                        Arc::clone(&prefetch_cancel),
                    )),
                    backing: PrefetchBacking::Pinned(plane),
                });
            }
            let staging_ptrs: Arc<[AtomicUsize; STAGING_FRAMES]> = Arc::new([
                AtomicUsize::new(staging[0].as_ptr() as usize),
                AtomicUsize::new(staging[1].as_ptr() as usize),
            ]);
            // Fork a second handle over the exact same backing (`Arc<MappedPlane>`,
            // `Arc<HugePlane>`, `Arc<Vec<u8>>`, shared `RowCache`) so deferred
            // prefill lookahead gathers run on their own thread without extra
            // mmap/RAM and never head-of-line block live decode mailbox rounds.
            let shared_handle = if matches!(
                table.row_layout,
                ember_core::engram::EngramRowLayout::SpanLocal
            ) {
                world_shared_gather
                    .as_ref()
                    .zip(source.shared_backing_key())
                    .map(|(coordinator, key)| {
                        let spec_id = (!catalog.token_map.is_empty())
                            .then(|| coordinator.intern_hash_spec(catalog, table));
                        let (handle, registration) = coordinator.register_table(key, spec_id);
                        shared_registrations.push(registration);
                        handle
                    })
            } else {
                None
            };
            let prefetch_source = source
                .fork_readers()
                .with_context(|| format!("forking Engram layer {layer} prefetch reader"))?;
            let prefetch_worker = {
                let prefetch_setup = PrefetchWorkerSetup {
                    layer,
                    geometry,
                    prefetch: Vec::new(),
                    gather: Arc::clone(&gather),
                    shared: shared_handle.clone(),
                    #[cfg(test)]
                    before_gather: None,
                };
                let leak_row_sources = Arc::clone(&leak_row_sources);
                thread::Builder::new()
                    .name(format!("engram-{layer}-prefetch"))
                    .spawn(move || {
                        prefetch_worker_loop(
                            prefetch_source,
                            prefetch_setup,
                            prefetch_receiver,
                            leak_row_sources,
                        );
                    })
                    .with_context(|| format!("starting the Engram layer {layer} prefetch worker"))?
            };
            let worker = {
                let cancel_generation = Arc::clone(&cancel_generation);
                let error = Arc::clone(&error);
                let stats = Arc::clone(&stats);
                let ring_consumed = Arc::clone(&ring_consumed);
                let setup = WorkerSetup {
                    layer,
                    geometry,
                    ring: geometry.ring_va as usize,
                    // SAFETY: `MailboxGeometry::resolve` refused a ring whose
                    // buffer is not a mapped-host allocation, whose start is
                    // not 8-byte aligned, or whose size is not a whole number
                    // of i64 words; `ring_words >= 2` (a zero compact-row
                    // capacity is refused), so the last word is in bounds of
                    // the host allocation the plan mapped at `ring_va`.
                    ring_flag: unsafe {
                        (geometry.ring_va as *mut i64).add(geometry.ring_words - 1)
                    } as usize,
                    staging_flag: [
                        staging_flag[0].as_mut_ptr() as usize,
                        staging_flag[1].as_mut_ptr() as usize,
                    ],
                    staging: Arc::clone(&staging_ptrs),
                    ring_consumed,
                    error,
                    stats,
                    prefetch: Vec::new(),
                    gather: Arc::clone(&gather),
                    shared: shared_handle,
                    ring_timeout: MAILBOX_TIMEOUT,
                    #[cfg(test)]
                    expire_ring_generation: None,
                };
                let leak_row_sources = Arc::clone(&leak_row_sources);
                thread::Builder::new()
                    .name(format!("engram-{layer}-mailbox"))
                    .spawn(move || {
                        worker_loop(source, setup, receiver, cancel_generation, leak_row_sources);
                    })
                    .with_context(|| format!("starting the Engram layer {layer} mailbox worker"))?
            };
            tables.push(MailboxTable {
                layer,
                geometry,
                ring: geometry.ring_va,
                stream,
                event,
                staging_flag,
                staging_flag_dev,
                staging,
                staging_ptrs,
                sender: Some(sender),
                worker: Some(worker),
                prefetch_sender: Some(prefetch_sender),
                prefetch_worker: Some(prefetch_worker),
                cancel_generation,
                prefetch_cancel,
                error,
                stats,
                ring_consumed,
                prefetch_pool,
                prefetch_max_slots: PREFETCH_POOL_SLOTS,
            });
        }
        ENGRAM_EPOCH.get_or_init(Instant::now);
        let first = tables.first().map(|table| table.geometry);
        let mut consumer = [0u64; STAGING_FRAMES];
        for (frame, event) in consumer.iter_mut().enumerate() {
            *event = s
                .cuda
                .event_create_disable_timing()
                .with_context(|| format!("Engram consumer event {frame}"))?;
        }
        let cuda = std::rc::Rc::clone(&s.cuda);
        let state = std::rc::Rc::new(std::cell::RefCell::new(TicketState::default()));
        let unproven = std::rc::Rc::new(std::cell::Cell::new(false));
        let words = || {
            tables.iter().map(|table| {
                let cancel = Arc::clone(&table.cancel_generation);
                (table.stream, cancel, Arc::clone(&table.prefetch_cancel))
            })
        };
        let sync: std::rc::Rc<dyn Fn(u64) -> bool> = {
            let cuda = std::rc::Rc::clone(&cuda);
            std::rc::Rc::new(move |stream| {
                if let Err(error) = cuda.stream_sync(stream) {
                    crate::serve::shutdown::request_fault(&format!(
                        "Engram transfer stream {stream:#x} abort sync failed: {error:#}"
                    ));
                    return false;
                }
                true
            })
        };
        let abort = abort_action(
            std::rc::Rc::clone(&state),
            std::rc::Rc::clone(&sync),
            words(),
            std::rc::Rc::clone(&unproven),
            true,
        );
        let abort_stop = abort_action(
            std::rc::Rc::clone(&state),
            std::rc::Rc::clone(&sync),
            words(),
            std::rc::Rc::clone(&unproven),
            false,
        );
        serve_out!(
            "[    OK    ] Engram full.  {} mailbox worker(s), {} frame(s); {} compact row(s) and \
             {} B staging per frame and table; {} token(s) and {} compact row(s) for the first \
             table",
            tables.len(),
            STAGING_FRAMES,
            first.map_or(0, |geometry| geometry.row_capacity),
            first.map_or(0, |geometry| geometry.staging_bytes),
            first.map_or(0, |geometry| geometry.row_capacity / geometry.heads),
            first.map_or(0, |geometry| geometry.row_capacity),
        );
        serve_out!(
            "[    OK    ] Engram lookahead.  the next prefill rung is hashed and gathered on \
             the host under the current launch; a whole ladder queues its HtoD early, a \
             chunk-stepped join copies the gathered rows at the rung's own launch"
        );
        let compiled_hashers = if catalog.token_map.is_empty() {
            Vec::new()
        } else {
            catalog
                .tables
                .iter()
                .filter_map(|t| {
                    t.compile_hasher(catalog)
                        .ok()
                        .map(|h| (t.layer, Arc::new(h)))
                })
                .collect()
        };
        Ok(Self {
            tables,
            catalog: Arc::new(catalog.clone()),
            compiled_hashers,
            state,
            prefetch_generation: 0,
            packed_lookahead: None,
            abort,
            abort_stop,
            unproven,
            leak_row_sources,
            gather,
            shared_registrations,
            is_dp_ep_world,
            cp_context,
            graph_rows_cache: std::cell::RefCell::new(Vec::new()),
            consumer,
            cuda: Some(cuda),
            #[cfg(test)]
            drop_witness: None,
            #[cfg(test)]
            test_worker: None,
        })
    }

    /// The rank's gather counters, for `/metrics`.
    pub(crate) fn gather_counters(&self) -> Arc<EngramGatherCounters> {
        Arc::clone(&self.gather)
    }

    /// Look up a cached packed-token row capacity for `graph`.
    pub(crate) fn cached_graph_rows(&self, graph: &str) -> Option<usize> {
        let cache = self.graph_rows_cache.borrow();
        cache
            .iter()
            .find_map(|(name, rows)| (name.as_ref() == graph).then_some(*rows))
    }

    /// Cache a validated packed-token row capacity for `graph`.
    pub(crate) fn cache_graph_rows(&self, graph: &str, rows: usize) {
        let mut cache = self.graph_rows_cache.borrow_mut();
        if let Some((_, slot)) = cache.iter_mut().find(|(name, _)| name.as_ref() == graph) {
            *slot = rows;
        } else {
            cache.push((Box::<str>::from(graph), rows));
        }
    }

    /// Enqueue the mailbox wait, the two plane copies and the ready-event record
    /// **before** the graph launch, so the captured event-wait node cannot see
    /// a previous launch's signal. The worker polls the ring's device-written
    /// sequence; the graph publishes it while executing.
    ///
    /// `tokens` is the graph's packed-token capacity and `live_tokens` is the
    /// prefix the launch consumes (the graph's dead tail is `-1`, and the
    /// lookup masks it). Only `live_tokens * heads` compact rows are gathered
    /// and uploaded, at destination offset 0. The dead tail is not uploaded;
    /// it may hold a stale row from a wider earlier launch, which the
    /// package's `-1` hash / `clear_tail` rule masks. A launch with
    /// `live_tokens == 0` records the ready event without a copy, so the graph
    /// still cannot hang.
    ///
    /// Two frames, the per-table `ring_consumed` word and the consumer event
    /// let a successor be armed before the current graph completes. `begin`
    /// clears the shared ring word only after the previous launch's worker has
    /// copied its ids; the frame's HtoD is ordered after the previous graph's
    /// consumer event, so the one device compact plane is not overwritten while
    /// that graph's `_lookup` can read it.
    pub(crate) fn begin(
        &mut self,
        s: &Session,
        graph: &str,
        sequence: i64,
        tokens: usize,
        live_tokens: usize,
    ) -> Result<Option<u32>> {
        if tokens == 0 {
            return Ok(None);
        }
        let cp_shard = self.cp_shard_for_launch(graph, tokens, live_tokens);
        const INLINE_TABLES: usize = 4;
        if self.tables.len() <= INLINE_TABLES {
            let mut stack: [Option<JobIds>; INLINE_TABLES] = [None, None, None, None];
            let n = self.tables.len();
            if let Some(plan) = cp_shard {
                for (slot, table) in stack[..n].iter_mut().zip(&self.tables) {
                    *slot = Some(JobIds::CapturedRingSpans(
                        plan.row_spans(table.geometry.heads)?,
                    ));
                }
            }
            self.arm_inner(
                s,
                graph,
                sequence,
                tokens,
                live_tokens,
                &mut stack[..n],
                cp_shard,
            )
        } else {
            let mut jobs: Vec<Option<JobIds>> = if let Some(plan) = cp_shard {
                self.tables
                    .iter()
                    .map(|t| {
                        Ok(Some(JobIds::CapturedRingSpans(
                            plan.row_spans(t.geometry.heads)?,
                        )))
                    })
                    .collect::<Result<Vec<_>>>()?
            } else {
                (0..self.tables.len()).map(|_| None).collect()
            };
            self.arm_inner(s, graph, sequence, tokens, live_tokens, &mut jobs, cp_shard)
        }
    }

    /// Arm one launch against rows the host hashes from its known token
    /// window.
    ///
    /// This is the prefill lookahead: while chunk N executes, the host hashes
    /// and stages chunk N+1's rows into the spare frame and queues its HtoD
    /// after chunk N's consumer event. The graph still runs its own `_hash`
    /// and `_publish` nodes, so the package's captured program is unchanged;
    /// the lookahead only fills the compact planes earlier than the mailbox
    /// worker could. The caller must use [`Self::guard`] with
    /// [`Self::begin`]-free launch arming, and the returned generation is the
    /// ticket a later `finish` pops.
    ///
    /// Look up or compile and cache the `Arc<CompiledEngramHasher>` for `layer`.
    fn compiled_hasher_for(
        &mut self,
        layer: u32,
    ) -> Result<Arc<ember_core::engram::CompiledEngramHasher>> {
        if let Some((_, compiled)) = self
            .compiled_hashers
            .iter()
            .find(|(cached_layer, _)| *cached_layer == layer)
        {
            return Ok(Arc::clone(compiled));
        }
        let catalog_table = self.catalog.layer(layer).ok_or_else(|| {
            anyhow::anyhow!("Engram lookahead has no catalog table for layer {layer}")
        })?;
        let compiled = Arc::new(catalog_table.compile_hasher(&self.catalog)?);
        self.compiled_hashers.push((layer, Arc::clone(&compiled)));
        Ok(compiled)
    }

    /// Build one [`JobIds`] payload per table for `prompt[start..end]`,
    /// validating every table synchronously before any slot or frame is claimed.
    ///
    /// When every table's compiled hasher uses an infallible statically
    /// bounds-checked order-4 fast path (all valid DSV4.1 tables), shares a
    /// single tiny `Arc<[u32]>` copy of `prompt[context..end]` across tables so
    /// each table's worker hashes in parallel directly into its persistent
    /// `Vec<i64>` scratch buffer. Falls back to synchronous hashing for
    /// non-infallible test tables so manifest errors still fail before arming.
    fn prepare_prefill_job_ids(
        &mut self,
        live_tokens: usize,
        prompt: &[u32],
        start: usize,
        end: usize,
        expected_rows: &[usize],
    ) -> Result<Vec<JobIds>> {
        let mut hashers: Vec<(u32, Arc<ember_core::engram::CompiledEngramHasher>, bool)> =
            Vec::with_capacity(self.tables.len());
        let mut all_infallible = true;
        for (idx, &expected) in expected_rows.iter().enumerate() {
            let layer = self.tables[idx].layer;
            let compiled = self.compiled_hasher_for(layer)?;
            let catalog_table = self.catalog.layer(layer).ok_or_else(|| {
                anyhow::anyhow!("Engram lookahead has no catalog table for layer {layer}")
            })?;
            let infallible = compiled.is_infallible_window_hash(catalog_table);
            if infallible {
                let produced = live_tokens
                    .checked_mul(compiled.heads())
                    .ok_or_else(|| anyhow::anyhow!("Engram lookahead row count overflow"))?;
                if produced != expected {
                    bail!(
                        "Engram layer {layer} lookahead hashed {produced} row(s) for \
                         {live_tokens} token(s); expected {expected}"
                    );
                }
            }
            all_infallible &= infallible;
            hashers.push((layer, compiled, infallible));
        }
        if all_infallible {
            let context = start.saturating_sub(3);
            let shared_tokens: Arc<[u32]> = Arc::from(&prompt[context..end]);
            let local_start = start - context;
            let local_end = end - context;
            let mut jobs = Vec::with_capacity(hashers.len());
            for ((layer, hasher, _), &expected) in hashers.into_iter().zip(expected_rows) {
                jobs.push(JobIds::HashWindow(HashWindowJob {
                    catalog: Arc::clone(&self.catalog),
                    hasher,
                    layer,
                    tokens: Arc::clone(&shared_tokens),
                    start: local_start,
                    end: local_end,
                    expected_rows: expected,
                }));
            }
            return Ok(jobs);
        }
        let mut jobs = Vec::with_capacity(hashers.len());
        for ((layer, compiled, _), &expected) in hashers.into_iter().zip(expected_rows) {
            let catalog_table = self.catalog.layer(layer).ok_or_else(|| {
                anyhow::anyhow!("Engram lookahead has no catalog table for layer {layer}")
            })?;
            let ids = host_prefill_rows_compiled(
                &compiled,
                &self.catalog,
                catalog_table,
                prompt,
                start,
                end,
            )?;
            if ids.len() != expected {
                bail!(
                    "Engram layer {layer} lookahead hashed {} row(s) for {live_tokens} token(s); \
                     expected {expected}",
                    ids.len()
                );
            }
            jobs.push(JobIds::Ready(ids));
        }
        Ok(jobs)
    }

    /// `start..end` must be the exact prompt window the graph's packed token
    /// buffer carries; `tokens` is the graph's packed capacity and
    /// `live_tokens == end - start`. The three-token look-back makes a chunk
    /// boundary produce the same n-gram rows as a whole-prompt hash.
    pub(crate) fn prefetch_prefill_rows(
        &mut self,
        s: &Session,
        graph: &str,
        sequence: i64,
        tokens: usize,
        live_tokens: usize,
        prompt: &[u32],
        start: usize,
        end: usize,
    ) -> Result<Option<(u32, EngramTicketGuard)>> {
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
        let cp_shard = self.cp_shard_for_launch(graph, tokens, live_tokens);
        let gather_tokens = cp_shard.map_or(live_tokens, |plan| plan.total_tokens());
        let mut expected_rows = Vec::with_capacity(self.tables.len());
        for table in &self.tables {
            let expected = gather_tokens
                .checked_mul(table.geometry.heads)
                .ok_or_else(|| anyhow::anyhow!("Engram lookahead row count overflow"))?;
            expected_rows.push(expected);
        }
        let prepared = if let Some(plan) = cp_shard {
            self.prepare_cp_shard_job_ids(prompt, start, &plan, &expected_rows)?
        } else {
            self.prepare_prefill_job_ids(live_tokens, prompt, start, end, &expected_rows)?
        };
        let mut jobs: Vec<Option<JobIds>> = prepared.into_iter().map(Some).collect();
        let Some(generation) =
            self.arm_inner(s, graph, sequence, tokens, live_tokens, &mut jobs, cp_shard)?
        else {
            return Ok(None);
        };
        Ok(Some((generation, self.guard(generation))))
    }

    /// Hash the next prefill rung's rows into the table's host lookahead
    /// buffer, **without** touching a device plane or a transfer stream.
    ///
    /// Delegates to [`Self::prefetch_prefill_rows_deferred_for_graph`] with an
    /// empty graph name (full-window gather, non-CP).
    #[cfg(test)]
    pub(crate) fn prefetch_prefill_rows_deferred(
        &mut self,
        tokens: usize,
        live_tokens: usize,
        prompt: &[u32],
        start: usize,
        end: usize,
    ) -> Result<Option<PendingPrefetch>> {
        self.prefetch_prefill_rows_deferred_for_graph("", tokens, live_tokens, prompt, start, end)
    }

    /// Complete a deferred host prefetch for a graph whose packed-token
    /// capacity is `tokens` (allowing a lookahead predicted for a narrower
    /// cohort graph or a previously prefix-sliced buffer to complete cleanly
    /// against the previous graph's consumer event).
    pub(crate) fn complete_prefetch_for_tokens(
        &mut self,
        s: &Session,
        graph: &str,
        sequence: i64,
        tokens: usize,
        pending: PendingPrefetch,
    ) -> Result<u32> {
        if pending.consumed_tokens > 0 {
            return self.complete_prefetch_tail(s, graph, sequence, tokens, pending);
        }
        let cp_shard = pending.cp_shard;
        self.complete_prefetch_for_tokens_with(
            graph,
            sequence,
            tokens,
            pending,
            |table, generation, frame, consumer, rows| {
                let transfer = CudaFrameTransfer {
                    cuda: &s.cuda,
                    stream: table.stream,
                    event: table.event,
                    layer: table.layer,
                    sm_copy: None,
                    staging_dev: None,
                };
                if let Some(plan) = cp_shard {
                    cp_shard::enqueue_cp_shard_frame_copy(
                        &transfer,
                        0,
                        generation,
                        consumer,
                        &table.geometry,
                        table.staging[frame].as_ptr(),
                        &plan,
                        false,
                    )
                } else {
                    enqueue_frame_copy(
                        &transfer,
                        0,
                        generation,
                        consumer,
                        &table.geometry,
                        table.staging[frame].as_ptr(),
                        rows,
                        false,
                    )
                }
            },
        )
    }

    /// The device-independent half of [`Self::complete_prefetch`].
    ///
    /// The per-table HtoD enqueue is injected so the CPU test can run the
    /// real success path (pending release, slot waits, frame arithmetic and
    /// ticket push) without a CUDA context.
    #[cfg(all(test, not(feature = "cuda")))]
    fn complete_prefetch_with(
        &mut self,
        graph: &str,
        sequence: i64,
        pending: PendingPrefetch,
        enqueue: impl FnMut(&MailboxTable, u32, usize, Option<u64>, usize) -> Result<()>,
    ) -> Result<u32> {
        let tokens = pending.tokens;
        self.complete_prefetch_for_tokens_with(graph, sequence, tokens, pending, enqueue)
    }

    fn complete_prefetch_for_tokens_with(
        &mut self,
        graph: &str,
        sequence: i64,
        tokens: usize,
        pending: PendingPrefetch,
        mut enqueue: impl FnMut(&MailboxTable, u32, usize, Option<u64>, usize) -> Result<()>,
    ) -> Result<u32> {
        // Keep the pending guard alive until every table's slot has been
        // consumed. An early return after one worker reports a failure must
        // abandon the later tables' stamps, or the next generation cannot arm
        // them. The vectors stay owned by the guard and free on every path.
        let prefetch_generation = pending.generation;
        if pending.consumed_tokens > 0 {
            bail!(
                "Engram prefetch has {} consumed token(s); complete via complete_prefetch_tail",
                pending.consumed_tokens
            );
        }
        let live_tokens = pending.live_tokens;
        if live_tokens > tokens {
            bail!("Engram prefetch names {live_tokens} live token(s) for a {tokens}-token launch");
        }
        let expected_cp_shard = self.cp_shard_for_launch(graph, tokens, live_tokens);
        if pending.cp_shard != expected_cp_shard {
            bail!(
                "Engram prefetch CP shard mismatch on {graph} (tokens={tokens}, \
                 live_tokens={live_tokens}): gathered {:?}, expected {:?}",
                pending.cp_shard,
                expected_cp_shard
            );
        }
        pending.validate_tables(&self.tables)?;
        let mut completed = Vec::with_capacity(self.tables.len());
        for (index, table) in self.tables.iter().enumerate() {
            let (_, _, slot) = &pending.tables[index];
            table
                .geometry
                .rows_for_tokens(tokens)
                .with_context(|| format!("Engram layer {} prefetch launch", table.layer))?;
            let prefetch_worker = table.prefetch_worker.as_ref().or(table.worker.as_ref());
            if prefetch_worker.is_some_and(JoinHandle::is_finished) {
                bail!(
                    "Engram layer {} prefetch worker exited before its prefetch",
                    table.layer
                );
            }
            let done = slot.wait(prefetch_generation)?;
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
        let (generation, frame, consumer) = self.next_staging_frame()?;
        for (((table, (_, slot_index, slot)), rows), done) in self
            .tables
            .iter_mut()
            .zip(&pending.tables)
            .zip(&pending.rows)
            .zip(&completed)
        {
            table.error.clear(frame);
            if table.worker.as_ref().is_some_and(JoinHandle::is_finished) {
                bail!(
                    "Engram layer {} mailbox worker exited; refusing to launch a graph whose \
                     rows no worker can deliver",
                    table.layer
                );
            }
            match &mut table.prefetch_pool[*slot_index].backing {
                PrefetchBacking::Pinned(prefetch_plane) => {
                    // Zero-copy O(1) swap: `slot.wait` proved the worker finished
                    // writing `prefetch_plane` and cleared `armed`, and
                    // `table.staging[frame]` is idle because every Engram launch is
                    // followed by a `stream_sync` before the next launch
                    // (`serve/prefill.rs`, `serve/mtp.rs`). Publishing the swapped
                    // pointers (`Release`) before the next channel send keeps the
                    // worker and serving thread strictly synchronized with zero
                    // host memcpy.
                    std::mem::swap(&mut table.staging[frame], prefetch_plane);
                    table.staging_ptrs[frame]
                        .store(table.staging[frame].as_ptr() as usize, Ordering::Release);
                    slot.buffer
                        .store(prefetch_plane.as_ptr() as usize, Ordering::Release);
                }
                PrefetchBacking::Pageable(_) => {
                    copy_prefetch_to_staging(table, slot, frame, *rows);
                }
                #[cfg(all(test, not(feature = "cuda")))]
                PrefetchBacking::External => {
                    copy_prefetch_to_staging(table, slot, frame, *rows);
                }
            }
            if trace_engram_enabled() {
                let stats = &table.stats[frame];
                stats.gather_ns.store(done.gather_ns, Ordering::Relaxed);
                stats
                    .gather_start_ns
                    .store(done.gather_start_ns, Ordering::Relaxed);
                stats
                    .gather_end_ns
                    .store(done.gather_end_ns, Ordering::Relaxed);
                stats.wait_ns.store(0, Ordering::Relaxed);
            }
            enqueue(&*table, generation, frame, consumer, *rows)?;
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
                rows: pending.rows.iter().copied().max().unwrap_or(0),
                launch_ns: 0,
                host_prefetch: true,
                _held_prefetches: Vec::new(),
            });
        }
        // `wait` above cleared each slot's `armed` stamp, so the guard's
        // Drop finds no stamp left to abandon; it frees the pending vectors
        // and slot refs here on both the success and failure paths.
        Ok(generation)
    }

    /// The one arming path for a mailbox launch and a host lookahead.
    #[allow(clippy::too_many_arguments)]
    fn arm_inner(
        &mut self,
        s: &Session,
        graph: &str,
        sequence: i64,
        tokens: usize,
        live_tokens: usize,
        jobs: &mut [Option<JobIds>],
        cp_shard: Option<CpShardPlan>,
    ) -> Result<Option<u32>> {
        if tokens == 0 {
            return Ok(None);
        }
        if sequence <= 0 {
            bail!("Engram full delivery needs a positive submission sequence, got {sequence}");
        }
        if live_tokens > tokens {
            bail!(
                "Engram launch names {live_tokens} live token(s) but only {tokens} packed \
                 position(s) exist"
            );
        }
        if jobs.len() != self.tables.len() {
            bail!(
                "Engram lookahead names {} job(s) for {} table(s)",
                jobs.len(),
                self.tables.len()
            );
        }
        // Validate every table before queueing any stream work: a launch that
        // asks for more than one table can hold must not leave another table's
        // stream waiting for a job that was never sent. The capacity check is
        // on the packed extent (the hash grid's real bound); the upload is the
        // live prefix (or this rank's Zig-Zag shard for CP prefill launches).
        const INLINE_TABLES: usize = 4;
        let mut stack_rows = [0usize; INLINE_TABLES];
        let mut heap_rows: Vec<usize> = Vec::new();
        let rows: &[usize] = if self.tables.len() <= INLINE_TABLES {
            for (dst, table) in stack_rows.iter_mut().zip(&self.tables) {
                table
                    .geometry
                    .rows_for_tokens(tokens)
                    .with_context(|| format!("Engram layer {} launch", table.layer))?;
                let live_rows = table
                    .geometry
                    .rows_for_tokens(live_tokens)
                    .with_context(|| format!("Engram layer {} live prefix", table.layer))?;
                *dst = if let Some(plan) = cp_shard {
                    plan.total_tokens()
                        .checked_mul(table.geometry.heads)
                        .ok_or_else(|| anyhow::anyhow!("CP Engram row count overflow"))?
                } else {
                    live_rows
                };
            }
            &stack_rows[..self.tables.len()]
        } else {
            heap_rows.reserve(self.tables.len());
            for table in &self.tables {
                table
                    .geometry
                    .rows_for_tokens(tokens)
                    .with_context(|| format!("Engram layer {} launch", table.layer))?;
                let live_rows = table
                    .geometry
                    .rows_for_tokens(live_tokens)
                    .with_context(|| format!("Engram layer {} live prefix", table.layer))?;
                heap_rows.push(if let Some(plan) = cp_shard {
                    plan.total_tokens()
                        .checked_mul(table.geometry.heads)
                        .ok_or_else(|| anyhow::anyhow!("CP Engram row count overflow"))?
                } else {
                    live_rows
                });
            }
            &heap_rows
        };
        for (job, rows) in jobs.iter().zip(rows) {
            if let Some(ids) = job {
                if ids.expected_len() != *rows {
                    bail!(
                        "Engram lookahead hashed {} row(s); the frame holds {rows}",
                        ids.expected_len()
                    );
                }
            }
        }
        // Host-hashed lookahead can finish before launch. Captured jobs
        // cannot: the graph itself publishes their row IDs. Choose the engine
        // before ANY table queues a wait for this generation.
        let uses_ring = jobs.iter().any(job_ids_use_ring);
        debug_assert!(
            !uses_ring || jobs.iter().all(job_ids_use_ring),
            "arm expects all tables to be either captured or host-hashed"
        );
        let sm_copy = if live_tokens != 0 && uses_ring && cp_shard.is_none() {
            s.cuda.prepare_mailbox_copy(graph)?
        } else {
            None
        };
        // The ring's sequence word is shared by captured launches. A
        // host-hashed lookahead (`uses_ring == false`) neither reads nor clears
        // `ring_flag`, so skipping the wait avoids stalling the serving thread
        // until the preceding captured graph publishes `_hash` (Layer 14).
        if uses_ring {
            if let Some(previous) = self.state.borrow().last_armed {
                self.wait_for_ring_consumed(previous)?;
            }
        }
        let (generation, frame, consumer) = self.next_staging_frame()?;
        for ((table, rows), slot) in self.tables.iter_mut().zip(rows).zip(jobs.iter_mut()) {
            let ids = slot.take();
            // A late error belongs to an older launch and must not fail this
            // one. Only this frame is cleared: the other frame may still hold
            // the outstanding launch's failure for `finish`.
            table.error.clear(frame);
            if table.worker.as_ref().is_some_and(JoinHandle::is_finished) {
                bail!(
                    "Engram layer {} mailbox worker exited; refusing to launch a graph whose \
                     rows no worker can deliver",
                    table.layer
                );
            }
            if job_ids_use_ring(&ids) {
                // The previous captured launch's worker has copied its ids (the
                // wait above), so clearing the flag cannot race a device read
                // of the ring. It makes the worker wait for this launch even
                // when a ladder restarts at sequence 1. Host-hashed lookaheads
                // leave the ring word untouched so an in-flight captured launch
                // cannot lose its publication.
                // SAFETY: mapped-host ring word validated at boot.
                unsafe { AtomicI64::from_ptr(table.ring_flag()).store(0, Ordering::Release) };
            }
            let coalesce = if cp_shard.is_some() {
                CoalesceHint::RankDistinct
            } else {
                mode_policy::classify_graph_coalesce(
                    self.is_dp_ep_world,
                    graph,
                    matches!(ids, Some(JobIds::HashWindows(_))),
                )
            };
            let sender = table.sender.as_ref().ok_or_else(|| {
                anyhow::anyhow!("Engram layer {} mailbox worker is gone", table.layer)
            })?;
            let staging_flag = table.staging_flag_dev[frame];
            let staging_dev = if sm_copy.is_some() {
                Some(table.staging[frame].device_ptr().with_context(|| {
                    format!("Engram layer {} staging plane {frame} alias", table.layer)
                })?)
            } else {
                None
            };
            let transfer = CudaFrameTransfer {
                cuda: &s.cuda,
                stream: table.stream,
                event: table.event,
                layer: table.layer,
                sm_copy,
                staging_dev,
            };
            // SAFETY: the same aligned, cacheable four-byte mapping used by
            // the worker's atomic signal; it lives for the table's lifetime.
            let host_flag = unsafe {
                AtomicU32::from_ptr(table.staging_flag[frame].as_mut_ptr().cast::<u32>())
            };
            dispatch_staging_job(
                &transfer,
                consumer,
                staging_flag,
                host_flag,
                sender,
                Job {
                    sequence,
                    rows: *rows,
                    generation,
                    frame,
                    cancel_generation: table.cancel_generation.load(Ordering::Acquire),
                    ids,
                    prefetch: None,
                    coalesce,
                },
            )
            .with_context(|| format!("Engram layer {} dispatch", table.layer))?;
            // Both waits are already on this stream. Even if segment planning
            // or upload now fails, abort will drain through the worker signal.
            if let Some(plan) = cp_shard {
                cp_shard::enqueue_cp_shard_frame_copy(
                    &transfer,
                    staging_flag,
                    generation,
                    None,
                    &table.geometry,
                    table.staging[frame].as_ptr(),
                    &plan,
                    false,
                )?;
            } else {
                enqueue_frame_copy(
                    &transfer,
                    staging_flag,
                    generation,
                    None,
                    &table.geometry,
                    table.staging[frame].as_ptr(),
                    *rows,
                    false,
                )?;
            }
        }
        let mut state = self.state.borrow_mut();
        let graph_name = state.intern_graph(graph);
        if uses_ring {
            state.last_armed = Some(generation);
        }
        state.pending_frame = Some(frame);
        state.tickets.push_back(Ticket {
            generation,
            frame,
            graph: graph_name,
            sequence,
            tokens,
            live_tokens,
            rows: rows.iter().copied().max().unwrap_or(0),
            launch_ns: 0,
            host_prefetch: false,
            _held_prefetches: Vec::new(),
        });
        Ok(Some(generation))
    }

    /// Own the ticket `begin` armed for this launch.
    ///
    /// The guard is the launch record's property, so an exit path that drops
    /// the record without a `finish` aborts the delivery and cannot leave the
    /// ticket at the FIFO head for the next request.
    pub(crate) fn guard(&self, generation: u32) -> EngramTicketGuard {
        EngramTicketGuard {
            state: std::rc::Rc::clone(&self.state),
            abort: std::rc::Rc::clone(&self.abort),
            abort_stop: std::rc::Rc::clone(&self.abort_stop),
            generation,
        }
    }

    /// Record the frame's consumer event **after** the graph that reads it is
    /// launched on `stream`.
    ///
    /// The event captures every preceding operation on the serving stream,
    /// including the whole graph. The next `begin` makes its transfer stream
    /// wait on it before the HtoD, which is the only edge that orders the next
    /// producer after the previous consumer when both share one device compact
    /// plane. A launch that did not arm (no consuming rows) records nothing.
    pub(crate) fn record_consumer(&mut self, s: &Session, stream: u64) -> Result<()> {
        let Some(frame) = self.state.borrow_mut().pending_frame.take() else {
            return Ok(());
        };
        s.cuda
            .event_record(self.consumer[frame], stream)
            .with_context(|| format!("Engram consumer event {frame}"))?;
        let mut state = self.state.borrow_mut();
        state.last_consumer = Some(frame);
        if trace_engram_enabled() {
            let launch_ns = engram_now_ns();
            if let Some(ticket) = state.tickets.iter_mut().rev().find(|t| t.frame == frame) {
                ticket.launch_ns = launch_ns;
            }
        }
        Ok(())
    }

    /// Wait until every table's worker has copied the ids of `generation`.
    ///
    /// The ring word is shared by launches, so the next launch may only clear
    /// it after this copy. The wait is bounded by [`MAILBOX_TIMEOUT`]: a worker
    /// that never publishes still sets the word on its cancellation path, but a
    /// dead thread must fail the request rather than hang the serving loop.
    fn wait_for_ring_consumed(&self, generation: u32) -> Result<()> {
        let want = u64::from(generation);
        let mut deadline: Option<Instant> = None;
        for table in &self.tables {
            if table.ring_consumed.load(Ordering::Acquire) == want {
                continue;
            }
            let mut spins = 0u32;
            while table.ring_consumed.load(Ordering::Acquire) != want {
                spins = spins.wrapping_add(1);
                if spins & 63 == 0 {
                    let dl = *deadline.get_or_insert_with(|| Instant::now() + MAILBOX_TIMEOUT);
                    if Instant::now() > dl {
                        bail!(
                            "Engram layer {} mailbox did not consume generation {generation} in \
                             time",
                            table.layer
                        );
                    }
                }
                std::hint::spin_loop();
            }
        }
        Ok(())
    }

    /// Check the oldest armed launch's workers after the model stream sync and
    /// report its host cost. Any worker error is a request failure: the graph
    /// ran on the rows the worker staged, so a gather failure must not look
    /// like a good answer.
    pub(crate) fn finish(&mut self) -> Result<()> {
        let Some(ticket) = self.state.borrow_mut().tickets.pop_front() else {
            return Ok(());
        };
        let trace = trace_engram_enabled() && ticket.tokens > 0;
        let mut failure = None;
        let mut gather_ns = 0u64;
        let mut wait_ns = 0u64;
        let mut gather_start_ns = 0u64;
        let mut gather_end_ns = 0u64;
        for table in &self.tables {
            let recorded = take_failure(&table.error, ticket.frame);
            if let Some(recorded) = recorded {
                failure.get_or_insert_with(|| format!("Engram layer {}: {recorded}", table.layer));
            }
            if failure.is_none() && table.worker.as_ref().is_some_and(JoinHandle::is_finished) {
                failure.get_or_insert_with(|| {
                    format!("Engram layer {}: {}", table.layer, Failure::WorkerGone)
                });
            }
            if trace {
                gather_ns = gather_ns.max(
                    table.stats[ticket.frame]
                        .gather_ns
                        .swap(0, Ordering::Relaxed),
                );
                wait_ns = wait_ns.max(table.stats[ticket.frame].wait_ns.swap(0, Ordering::Relaxed));
                gather_start_ns = gather_start_ns.max(
                    table.stats[ticket.frame]
                        .gather_start_ns
                        .swap(0, Ordering::Relaxed),
                );
                gather_end_ns = gather_end_ns.max(
                    table.stats[ticket.frame]
                        .gather_end_ns
                        .swap(0, Ordering::Relaxed),
                );
            }
        }
        if trace {
            // `gather_before_launch_us` is the overlap the lookahead bought:
            // positive when the gather had finished this many µs before its own
            // launch, negative when its window started before the gather did
            // (the captured mailbox always is). `launch_us` is unobserved (0)
            // when a launch never recorded its consumer event.
            let before_launch = if ticket.launch_ns == 0 || gather_end_ns == 0 {
                String::from("unobserved")
            } else {
                ((ticket.launch_ns as i64 - gather_end_ns as i64) / 1000).to_string()
            };
            serve_out!(
                "[ engram ] full graph={} seq={} tokens={} live={} compact_rows/table={} \
                 tables={} gather_us={} wait_us={} host_prefetch={} gather_start_us={} \
                 gather_end_us={} launch_us={} gather_before_launch_us={}",
                ticket.graph,
                ticket.sequence,
                ticket.tokens,
                ticket.live_tokens,
                ticket.rows,
                self.tables.len(),
                gather_ns / 1000,
                wait_ns / 1000,
                u8::from(ticket.host_prefetch),
                gather_start_ns / 1000,
                gather_end_ns / 1000,
                ticket.launch_ns / 1000,
                before_launch,
            );
        }
        if let Some(error) = failure {
            bail!("{error}");
        }
        Ok(())
    }

    /// Wait for every queued operation on the per-table transfer streams.
    ///
    /// The acceptance dump reads the compact planes these streams write. The
    /// prefill lookahead arms the next rung's HtoD while the current graph
    /// runs, on a `CU_STREAM_NON_BLOCKING` stream; the dump's synchronous
    /// `cuMemcpyDtoH` on the legacy stream is not ordered against it, so a
    /// window can mix rung k and rung k+1. The sole caller is
    /// `Serving::dump_logits`, behind `EMBER_SERVE_LOGITS_DUMP`: the serving
    /// path never waits here (`docs/566`).
    pub(crate) fn sync_transfer_streams(&self) -> Result<()> {
        let Some(cuda) = &self.cuda else {
            return Ok(());
        };
        for table in &self.tables {
            cuda.stream_sync(table.stream)
                .with_context(|| format!("Engram layer {} transfer stream", table.layer))?;
        }
        Ok(())
    }

    /// Unblock the transfer streams after a failed launch: the worker zeroes its
    /// staging plane and publishes the generation, so `cuStreamWaitValue32`
    /// returns and no stream is left waiting on a graph that never ran.
    pub(crate) fn abort(&mut self) {
        if crate::serve::shutdown::requested() || self.staging_unproven() {
            self.abort_at_stop();
        } else {
            (self.abort)();
        }
    }

    /// The stop disposition of [`Self::abort`]: cancel every worker and clear
    /// the armed tickets, but do not wait on the transfer streams.
    ///
    /// `abort`'s `cuStreamSynchronize` per table ends when the worker publishes
    /// its generation, and a worker parked in row-gather I/O can take longer
    /// than the 10 s drain bound. So the rank takes the ledger-clear half and
    /// reaches its drain. It frees nothing, and the staging planes it leaves
    /// with a possibly-live copy are **not** safe to free: the stop form marks
    /// the delivery [`Self::staging_unproven`], and the owner leaks it instead
    /// of letting `Drop` free `MailboxTable.staging` / `staging_flag` under a
    /// queued `cuMemcpyHtoDAsync` (#563 review 3499).
    pub(crate) fn abort_at_stop(&mut self) {
        (self.abort_stop)();
    }

    /// A failed abort drain quarantines both frame and prefetch storage:
    /// clearing the ledger can release pinned slots still being read by DMA.
    fn ensure_staging_available(&self) -> Result<()> {
        if self.staging_unproven() {
            bail!(
                "Engram {}: transfer completion unproven",
                Failure::Cancelled
            );
        }
        Ok(())
    }

    fn next_staging_frame(&self) -> Result<(u32, usize, Option<u64>)> {
        self.ensure_staging_available()?;
        let mut state = self.state.borrow_mut();
        state.generation = state.generation.wrapping_add(1).max(1);
        let frame = state.next_frame;
        state.next_frame = (frame + 1) % STAGING_FRAMES;
        // The previous launch's consumer event orders the next HtoD after
        // that graph's last read of the shared device compact plane.
        let consumer = state.last_consumer.map(|frame| self.consumer[frame]);
        Ok((state.generation, frame, consumer))
    }

    /// Whether an abort skipped or failed a transfer-stream wait, so a
    /// queued H2D may still read this delivery's staging planes.
    ///
    /// The owner must then leak the delivery: dropping it frees
    /// `MailboxTable.staging` / `staging_flag` (`Pinned::drop` ->
    /// `cuMemFreeHost`) and destroys the consumer events, and the transfer
    /// streams were never waited on (#563 review 3499). Monotonic, so a later
    /// synced abort cannot make an unproven copy safe to free.
    pub(crate) fn staging_unproven(&self) -> bool {
        self.unproven.get()
    }

    /// The oldest armed launch's graph, for the abandon-path tests.
    #[cfg(test)]
    pub(crate) fn pending_graph_for_test(&self) -> Option<String> {
        self.state
            .borrow()
            .tickets
            .front()
            .map(|ticket| ticket.graph.to_string())
    }

    /// Arm one ticket without a package, table or CUDA context.
    ///
    /// The launch-record tests use this to model a launch that armed a ticket
    /// and was then abandoned; the ledger and the guard are the production
    /// ones, only the transfer work is absent.
    #[cfg(test)]
    pub(crate) fn arm_for_test(&mut self, graph: &str) -> EngramTicketGuard {
        let generation = {
            let mut state = self.state.borrow_mut();
            let graph_name = state.intern_graph(graph);
            state.generation = state.generation.wrapping_add(1);
            if state.generation == 0 {
                state.generation = 1;
            }
            let frame = state.next_frame;
            state.next_frame = (state.next_frame + 1) % STAGING_FRAMES;
            let generation = state.generation;
            state.tickets.push_back(Ticket {
                generation,
                frame,
                graph: graph_name,
                sequence: 1,
                tokens: 1,
                live_tokens: 1,
                rows: 0,
                launch_ns: 0,
                host_prefetch: false,
                _held_prefetches: Vec::new(),
            });
            generation
        };
        self.guard(generation)
    }

    /// A delivery with no tables or CUDA context, for the ledger tests.
    #[cfg(test)]
    pub(crate) fn empty_for_test() -> Self {
        Self::ledger_only_for_test(None)
    }

    /// The same ledger-only delivery, holding a strong reference the test keeps
    /// a clone of. It survives exactly while the owner **leaked** the delivery
    /// instead of dropping it, i.e. while the `MailboxTable` staging planes it
    /// owns were not freed. `Pinned` needs a device, so a CPU test cannot
    /// allocate a real plane; this witnesses the free those planes depend on
    /// (#563 review 3499).
    #[cfg(test)]
    pub(crate) fn witnessed_for_test(witness: std::rc::Rc<()>) -> Self {
        Self::ledger_only_for_test(Some(witness))
    }

    #[cfg(test)]
    fn ledger_only_for_test(drop_witness: Option<std::rc::Rc<()>>) -> Self {
        // The ledger half of an abort, split the same way the production pair
        // is: only the stop form marks the delivery unproven, so a test cannot
        // pass by leaking on every abort.
        fn clear(
            state: &std::rc::Rc<std::cell::RefCell<TicketState>>,
            stop: bool,
            unproven: &std::rc::Rc<std::cell::Cell<bool>>,
        ) -> AbortAction {
            let state = std::rc::Rc::clone(state);
            let unproven = std::rc::Rc::clone(unproven);
            std::rc::Rc::new(move || {
                if stop {
                    unproven.set(true);
                }
                let mut state = state.borrow_mut();
                state.tickets.clear();
                state.last_armed = None;
                state.pending_frame = None;
            })
        }
        let state = std::rc::Rc::new(std::cell::RefCell::new(TicketState::default()));
        let unproven = std::rc::Rc::new(std::cell::Cell::new(false));
        let abort = clear(&state, false, &unproven);
        let abort_stop = clear(&state, true, &unproven);
        Self {
            tables: Vec::new(),
            catalog: Arc::new(ember_core::engram::EngramCatalog {
                token_map: Vec::new(),
                pad_token_id: 0,
                compressed_vocabulary: 0,
                tables: Vec::new(),
            }),
            compiled_hashers: Vec::new(),
            state,
            prefetch_generation: 0,
            packed_lookahead: None,
            abort,
            abort_stop,
            unproven,
            leak_row_sources: Arc::new(AtomicBool::new(false)),
            gather: Arc::default(),
            shared_registrations: Vec::new(),
            is_dp_ep_world: false,
            cp_context: None,
            graph_rows_cache: std::cell::RefCell::new(Vec::new()),
            consumer: [0u64; STAGING_FRAMES],
            cuda: None,
            drop_witness,
            #[cfg(test)]
            test_worker: None,
        }
    }

    /// A delivery with one stand-in mailbox worker and no tables.
    ///
    /// `Pinned` needs a device, so no CPU test can build a real `MailboxTable`;
    /// the channel and the join handle are the half a stop decides about. The
    /// returned flag is set when the worker's `recv` returns — i.e. only when
    /// its channel was closed and the thread was joined — so a test can assert
    /// that the stop left no mailbox thread behind.
    #[cfg(test)]
    pub(crate) fn with_test_worker() -> (Self, std::sync::Arc<AtomicBool>) {
        let mut delivery = Self::ledger_only_for_test(None);
        let (sender, receiver) = std::sync::mpsc::channel::<()>();
        let exited = std::sync::Arc::new(AtomicBool::new(false));
        let witness = std::sync::Arc::clone(&exited);
        let worker = std::thread::Builder::new()
            .name("engram-test-mailbox".into())
            .spawn(move || {
                while receiver.recv().is_ok() {}
                witness.store(true, Ordering::Release);
            })
            .expect("the stand-in mailbox worker");
        delivery.test_worker = Some(TestWorker {
            sender: Some(sender),
            worker: Some(worker),
        });
        (delivery, exited)
    }
}

impl Drop for MailboxDelivery {
    fn drop(&mut self) {
        self.disarm_workers();
        if let Some(cuda) = &self.cuda {
            for event in self.consumer {
                let _ = cuda.event_destroy(event);
            }
        }
    }
}

impl MailboxDelivery {
    /// Clear the ledger, cancel every worker, close its channel and join it.
    ///
    /// Bounded by construction: a worker parked in `recv` sees the closed
    /// channel at once, and one inside a row gather sees the cancel at its next
    /// `STAGE_CHUNK_BYTES` chunk (`ember_core::engram::RowSource::stage_until`).
    ///
    /// Joining is not optional at a stop. A worker this delivery leaked but did
    /// not join stays alive past `main`'s `_exit(0)`, and `exit_group` waits for
    /// it: a gather inside an uninterruptible read holds the process open after
    /// the drain bound has already been proven, which is exactly the shape of
    /// #603's receipt (exit 0, no forced-130 line, 26.26 s SIGINT→exit).
    fn disarm_workers(&mut self) {
        // Drop any armed packed-prefill lookahead first so its `PrefetchSlot`
        // stamps are abandoned before workers drain.
        self.packed_lookahead = None;
        // A launch guard may outlive this delivery (the launch record is a
        // later field). Clear the ledger first so its Drop has nothing to
        // abort against a context that is going away.
        self.state.borrow_mut().tickets.clear();
        for table in &mut self.tables {
            cancel_jobs(&table.cancel_generation, &table.prefetch_cancel, true);
            table.sender.take();
            table.prefetch_sender.take();
        }
        for table in &mut self.tables {
            if let Some(worker) = table.worker.take() {
                let _ = worker.join();
            }
            if let Some(worker) = table.prefetch_worker.take() {
                let _ = worker.join();
            }
        }
        self.shared_registrations.clear();
        #[cfg(test)]
        if let Some(mut worker) = self.test_worker.take() {
            worker.sender.take();
            if let Some(handle) = worker.worker.take() {
                let _ = handle.join();
            }
        }
    }

    /// The stop form of the worker teardown: join the threads, free nothing.
    ///
    /// `Drop`'s plane frees are what a stop may not run (#563 review 3499): the
    /// stop abort skipped the transfer-stream sync, so a queued H2D may still
    /// read `MailboxTable.staging`. The owner therefore still `mem::forget`s
    /// this delivery after this call. What it must not leave behind is the
    /// thread: `exit_group` waits for a live worker after `_exit(0)`, which is
    /// where #602's leak put the mailbox workers (#603 receipt c26322).
    ///
    /// The join also runs the worker's `RowSource` destructor, which unmaps its
    /// table's read-only Engram weight plane. That unmap is the stop's remaining
    /// 4.8-9.8 s in the #608 receipt (#601 follow-up): the mapping is process
    /// state and `_exit(0)` reclaims it anyway, so this arm sets
    /// [`Self::leak_row_sources`] first and every worker forgets its source
    /// instead of dropping it. The join is then bounded by the cancelled 4 MiB
    /// gather chunk, not by the plane's page count.
    ///
    /// Both callers of this form (`Serving`'s stop arm and its abandoned-launch
    /// arm) drop the delivery only when the rank is leaving, so the leak has no
    /// owner left to outlive.
    pub(crate) fn join_at_stop(&mut self) {
        self.leak_row_sources.store(true, Ordering::Release);
        self.disarm_workers();
    }
}

use wait_predictor::WaitPredictor;
#[cfg(test)]
use wait_predictor::{MAX_PREDICTED_SPIN, MIN_PREDICTED_SPIN, WAIT_HISTORY};

#[cfg(target_os = "linux")]
pub(crate) fn tighten_worker_timer_slack() {
    // Lower this mailbox worker thread's kernel timer slack from Linux's 50 us
    // default to 1 ns so predictive and fallback sleeps do not add 50-100 us of
    // wakeup stall while the GPU graph waits on this table's readiness event.
    // SAFETY: `PR_SET_TIMERSLACK` accepts one scalar nanosecond slack value on
    // the calling thread and takes no pointer arguments.
    unsafe {
        let _ = libc::prctl(libc::PR_SET_TIMERSLACK, 1 as libc::c_ulong, 0, 0, 0);
    }
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn tighten_worker_timer_slack() {}

/// The worker half: no CUDA calls, only the mapped ring, the source and the
/// pinned staging frames.
fn worker_loop(
    mut source: ember_core::engram::RowSource,
    mut setup: WorkerSetup,
    receiver: JobReceiver,
    cancel_generation: Arc<AtomicU64>,
    leak_row_source: Arc<AtomicBool>,
) {
    tighten_worker_timer_slack();
    // A panic outside the per-job guard must still release the device: the
    // graph is waiting on this table's event, so a dead worker that stays
    // silent would hang the serving stream.
    let release = UnwindRelease {
        geometry: setup.geometry,
        staging_flag: setup.staging_flag,
        staging: Arc::clone(&setup.staging),
        error: Arc::clone(&setup.error),
        ring_consumed: Arc::clone(&setup.ring_consumed),
        current: std::cell::Cell::new(None),
    };
    let mut ring_scratch: Vec<i64> = Vec::new();
    let mut wait_predictor = WaitPredictor::default();
    while let Some(job) = receiver.recv() {
        // A host prefetch orders no device work: it fills the table's lookahead
        // buffer and publishes the result on its slot. The unwind guard only
        // knows staged frames, so a prefetch job leaves it unarmed.
        let prefetch = job.prefetch.as_ref();
        release.current.set(if prefetch.is_some() {
            None
        } else {
            Some((job.frame, job.generation))
        });
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            process_job_with_state(
                &mut source,
                &mut setup,
                &job,
                &cancel_generation,
                &mut ring_scratch,
                &mut wait_predictor,
                true,
            )
        }));
        release.current.set(None);
        if let Some(prefetch) = prefetch {
            // `process_job` publishes a successful gather itself (it has the
            // timing); a failure or a panic is published here (or by the
            // unwind guard) with no bytes anyone may read.
            let failure = match outcome {
                Ok(Ok(_)) => None,
                Ok(Err(failure)) => Some(failure),
                Err(payload) => Some(Failure::Panicked(panic_message(payload.as_ref()))),
            };
            if let Some(failure) = failure {
                prefetch.slot.publish(PrearmDone {
                    generation: prefetch.generation,
                    rows: job.rows,
                    failure: Some(failure),
                    gather_ns: 0,
                    gather_start_ns: 0,
                    gather_end_ns: 0,
                });
            }
            continue;
        }
        match outcome {
            Ok(Ok(true)) => {
                // Both `ring_consumed` and `staging_flag` were already
                // published on the fast success path inside
                // `process_job_with_state` before histogram accounting.
            }
            Ok(Ok(false)) => {
                // `ring_consumed` was published before gathering; publish the
                // staging flag now (trace mode wrote per-frame stats first).
                signal(setup.staging_flag[job.frame], job.generation);
            }
            Ok(Err(failure)) => {
                // Publish the ring consumption even on a timeout/cancel for
                // captured launches: `begin` waits on this word before clearing
                // the shared sequence word for the next launch, and a failed
                // launch must not deadlock the next admission. Host-hashed
                // lookaheads never update `last_armed` or `ring_consumed`.
                if job.uses_ring() {
                    setup
                        .ring_consumed
                        .store(u64::from(job.generation), Ordering::Release);
                }
                zero_staging(&setup.geometry, &setup.staging, job.frame, job.rows);
                record_failure(&setup.error, job.frame, failure);
                signal(setup.staging_flag[job.frame], job.generation);
            }
            Err(payload) => {
                if job.uses_ring() {
                    setup
                        .ring_consumed
                        .store(u64::from(job.generation), Ordering::Release);
                }
                zero_staging(&setup.geometry, &setup.staging, job.frame, job.rows);
                record_failure(
                    &setup.error,
                    job.frame,
                    Failure::Panicked(panic_message(payload.as_ref())),
                );
                signal(setup.staging_flag[job.frame], job.generation);
            }
        }
    }
    // A stop's join must not unmap this table's Engram weight plane: the
    // mapping is process-wide and `_exit(0)` reclaims it without this thread
    // walking it, while `munmap` of the 183.11 GiB mapped set was the 4.8-9.8 s
    // between `[  STOP  ] Rank.` and `[  STOP  ] Exit.` in the #608 receipt
    // (#601 follow-up). The table's mailbox and prefetch workers own the only
    // handles to its `Arc<MappedPlane>`, so forgetting each worker's source
    // here is the whole leak; the resident scales go with it. A normal close
    // still drops both sources and unmaps the plane.
    if leak_row_source.load(Ordering::Acquire) {
        std::mem::forget(source);
    }
}

/// Resolve host lookahead row IDs from `job_ids`, hashing offloaded single-
/// and multi-lane prefill windows directly into the worker's persistent
/// `scratch` buffer with zero per-chunk or per-lane `Vec<i64>` allocation.
fn resolve_job_ids<'a>(
    job_ids: &'a JobIds,
    scratch: &'a mut Vec<i64>,
    expected_rows: usize,
    layer: u32,
) -> std::result::Result<&'a [i64], Failure> {
    match job_ids {
        JobIds::Ready(ids) => Ok(ids.as_slice()),
        JobIds::HashWindow(window) => {
            resolve_hash_window(window, scratch, expected_rows, layer)?;
            Ok(scratch.as_slice())
        }
        JobIds::HashWindows(windows) => {
            let catalog_table = windows.catalog.layer(windows.layer).ok_or_else(|| {
                Failure::Gather(format!(
                    "Engram packed lookahead has no catalog table for layer {}",
                    windows.layer
                ))
            })?;
            scratch.clear();
            scratch.reserve(windows.expected_rows);
            for w in windows.windows.iter() {
                let slice = windows
                    .tokens
                    .get(w.base..w.base.saturating_add(w.len))
                    .ok_or_else(|| {
                        Failure::Gather(format!(
                            "Engram layer {layer} packed lookahead slice out of range"
                        ))
                    })?;
                windows
                    .hasher
                    .push_window_u32_into_i64(
                        &windows.catalog,
                        catalog_table,
                        slice,
                        w.start,
                        w.end,
                        scratch,
                    )
                    .map_err(|failure| {
                        Failure::Gather(format!("Engram layer {layer} packed hash: {failure:#}"))
                    })?;
            }
            if scratch.len() != expected_rows {
                return Err(Failure::Gather(format!(
                    "Engram layer {layer} packed lookahead hashed {} row(s); expected \
                     {expected_rows}",
                    scratch.len()
                )));
            }
            Ok(scratch.as_slice())
        }
        JobIds::CapturedRingSpans(_) => Err(Failure::Gather(format!(
            "Engram layer {layer} captured ring spans routed through host lookahead resolver"
        ))),
    }
}

fn resolve_hash_window(
    window: &HashWindowJob,
    scratch: &mut Vec<i64>,
    expected_rows: usize,
    layer: u32,
) -> std::result::Result<(), Failure> {
    let catalog_table = window.catalog.layer(window.layer).ok_or_else(|| {
        Failure::Gather(format!(
            "Engram lookahead has no catalog table for layer {}",
            window.layer
        ))
    })?;
    window
        .hasher
        .hash_window_u32_into_i64(
            &window.catalog,
            catalog_table,
            &window.tokens,
            window.start,
            window.end,
            scratch,
        )
        .map_err(|failure| Failure::Gather(format!("Engram layer {layer} hash: {failure:#}")))?;
    if scratch.len() != expected_rows {
        return Err(Failure::Gather(format!(
            "Engram layer {layer} lookahead hashed {} row(s); expected {expected_rows}",
            scratch.len()
        )));
    }
    Ok(())
}

/// Dedicated off-decode worker loop for deferred prefill lookahead gathers.
///
/// Mirrors `worker_loop`'s unwind safety and `join_at_stop` `RowSource` leak
/// policy, without touching any decode staging frame, device ring or staging
/// flag.
fn prefetch_worker_loop(
    mut source: ember_core::engram::RowSource,
    mut setup: PrefetchWorkerSetup,
    receiver: JobReceiver,
    leak_row_source: Arc<AtomicBool>,
) {
    let mut hash_scratch: Vec<i64> = Vec::new();
    while let Some(job) = receiver.recv() {
        let Some(prefetch) = job.prefetch.as_ref() else {
            continue;
        };
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            process_prefetch_job(&mut source, &mut setup, &job, prefetch, &mut hash_scratch)
        }));
        let failure = match outcome {
            Ok(Ok(())) => None,
            Ok(Err(failure)) => Some(failure),
            Err(payload) => Some(Failure::Panicked(panic_message(payload.as_ref()))),
        };
        if let Some(failure) = failure {
            prefetch.slot.publish(PrearmDone {
                generation: prefetch.generation,
                rows: job.rows,
                failure: Some(failure),
                gather_ns: 0,
                gather_start_ns: 0,
                gather_end_ns: 0,
            });
        }
    }
    if leak_row_source.load(Ordering::Acquire) {
        std::mem::forget(source);
    }
}

/// Execute one deferred host prefill lookahead gather on the table's dedicated
/// prefetch worker and publish its completion onto [`PrefetchSlot`].
fn process_prefetch_job(
    source: &mut ember_core::engram::RowSource,
    setup: &mut PrefetchWorkerSetup,
    job: &Job,
    prefetch: &PrefetchJob,
    hash_scratch: &mut Vec<i64>,
) -> std::result::Result<(), Failure> {
    let cancelled = || {
        prefetch.slot.cancel.load(Ordering::Acquire) != job.cancel_generation
            || prefetch.slot.active_generation.load(Ordering::Acquire) != prefetch.generation
    };
    if cancelled() {
        return Err(Failure::Cancelled);
    }
    let ptr = prefetch.slot.buffer.load(Ordering::Acquire);
    if ptr == 0 && setup.prefetch.is_empty() {
        return Err(Failure::Gather(
            "Engram host prefetch job arrived with no lookahead buffer".to_string(),
        ));
    }
    let Some(job_ids) = &job.ids else {
        return Err(Failure::Gather(
            "Engram host prefetch job carries no row ids".to_string(),
        ));
    };
    if job.rows > setup.geometry.row_capacity {
        return Err(Failure::Gather(format!(
            "Engram layer {} job has {} compact rows; the staging capacity is {}",
            setup.layer, job.rows, setup.geometry.row_capacity
        )));
    }
    let coalesce_window = match (job_ids, setup.shared.as_ref()) {
        (JobIds::HashWindow(window), Some(shared))
            if job.coalesce != CoalesceHint::RankDistinct
                && shared.is_eligible(job.rows)
                && shared.spec_id().is_some() =>
        {
            Some((window, shared))
        }
        _ => None,
    };
    let expected_weights = setup.geometry.weight_bytes(job.rows);
    let expected_scales = setup.geometry.scale_bytes(job.rows);
    let scale_offset = setup.geometry.scale_offset;
    let trace = trace_engram_enabled();
    let (gather_start_ns, gather_ns, faults_delta) = if let Some((window, shared)) = coalesce_window
    {
        #[cfg(test)]
        if let Some(hook) = &setup.before_gather {
            hook();
        }
        if cancelled() {
            return Err(Failure::Cancelled);
        }
        // SAFETY: `prefetch_plane` (when `ptr != 0`) and `setup.prefetch` (in
        // legacy CPU harnesses) both hold `row_capacity * (weight_row + scale_row)`
        // bytes; `job.rows <= row_capacity` was checked above, and the two regions
        // (`0..expected_weights` and `scale_offset..+expected_scales`) do not
        // overlap because `scale_offset == row_capacity * weight_row >= expected_weights`.
        // This dedicated prefetch worker is FIFO per table, and `complete_prefetch_with`
        // only swaps `prefetch_plane` after `slot.wait(generation)` observes this
        // job's `publish`, so this worker has exclusive write access to the buffer
        // for the duration of this gather.
        let (weight_dst, scale_dst) = unsafe {
            let base = if ptr != 0 {
                ptr as *mut u8
            } else {
                setup.prefetch.as_mut_ptr()
            };
            (
                std::slice::from_raw_parts_mut(base, expected_weights),
                std::slice::from_raw_parts_mut(base.add(scale_offset), expected_scales),
            )
        };
        let gather_start_ns = if trace { engram_now_ns() } else { 0 };
        let gather = Instant::now();
        let faults_before = source.stats.major_faults;
        let layer = setup.layer;
        let expected_rows = job.rows;
        shared.stage_window(
            source,
            layer,
            &window.tokens,
            window.start,
            window.end,
            expected_rows,
            weight_dst,
            scale_dst,
            gather_workers_for_rows(expected_rows),
            &cancelled,
            hash_scratch,
            |out| resolve_hash_window(window, out, expected_rows, layer),
        )?;
        (
            gather_start_ns,
            u64::try_from(gather.elapsed().as_nanos()).unwrap_or(u64::MAX),
            source.stats.major_faults.saturating_sub(faults_before),
        )
    } else {
        let ids = resolve_job_ids(job_ids, hash_scratch, job.rows, setup.layer)?;
        #[cfg(test)]
        if let Some(hook) = &setup.before_gather {
            hook();
        }
        if cancelled() {
            return Err(Failure::Cancelled);
        }
        // SAFETY: same bounds, disjointness, and FIFO slot-ownership invariants
        // stated in the `coalesce_window` branch above.
        let (weight_dst, scale_dst) = unsafe {
            let base = if ptr != 0 {
                ptr as *mut u8
            } else {
                setup.prefetch.as_mut_ptr()
            };
            (
                std::slice::from_raw_parts_mut(base, expected_weights),
                std::slice::from_raw_parts_mut(base.add(scale_offset), expected_scales),
            )
        };
        let gather_start_ns = if trace { engram_now_ns() } else { 0 };
        let gather = Instant::now();
        let faults_before = source.stats.major_faults;
        let coalesce_ids = job.coalesce != CoalesceHint::RankDistinct;
        if let Some(shared) = setup
            .shared
            .as_ref()
            .filter(|s| coalesce_ids && s.is_eligible(ids.len()))
        {
            shared.stage_ids(
                source,
                setup.layer,
                ids,
                weight_dst,
                scale_dst,
                gather_workers_for_rows(ids.len()),
                &cancelled,
            )?;
        } else {
            source
                .stage_ids_parallel_into(
                    ids,
                    weight_dst,
                    scale_dst,
                    gather_workers_for_rows(ids.len()),
                    &cancelled,
                )
                .map_err(|failure| {
                    if cancelled() {
                        Failure::Cancelled
                    } else {
                        Failure::Gather(format!("Engram layer {}: {failure:#}", setup.layer))
                    }
                })?;
        }
        (
            gather_start_ns,
            u64::try_from(gather.elapsed().as_nanos()).unwrap_or(u64::MAX),
            source.stats.major_faults.saturating_sub(faults_before),
        )
    };
    setup
        .gather
        .observe(gather_ns, job.rows as u64, faults_delta);
    let gather_end_ns = if trace { engram_now_ns() } else { 0 };
    wc_store_fence();
    prefetch.slot.publish(PrearmDone {
        generation: prefetch.generation,
        rows: job.rows,
        failure: None,
        gather_ns,
        gather_start_ns,
        gather_end_ns,
    });
    Ok(())
}

/// Zero the two compact regions a failed gather must not leave stale. The
/// weights begin at 0 and the scales at `row_capacity * weight_row`; a flat
/// `rows * (w + s)` clear would miss the scales' region.
fn zero_staging(
    geometry: &MailboxGeometry,
    staging: &[AtomicUsize; STAGING_FRAMES],
    frame: usize,
    rows: usize,
) {
    let rows = rows.min(geometry.row_capacity);
    let ptr = staging[frame].load(Ordering::Acquire) as *mut u8;
    // SAFETY: both regions are inside the frame's staging plane, whose size is
    // `row_capacity * (weight_row + scale_row)` and whose `rows <= capacity`.
    unsafe {
        std::ptr::write_bytes(ptr, 0, geometry.weight_bytes(rows));
        std::ptr::write_bytes(
            ptr.add(geometry.scale_offset),
            0,
            geometry.scale_bytes(rows),
        );
    }
}

/// Run one job: wait for the device sequence, read its live compact hash ids
/// and fill the frame. Errors leave the frame to the caller's zero-fill; only
/// a complete gather copies bytes.
#[cfg(test)]
fn process_job(
    source: &mut ember_core::engram::RowSource,
    setup: &mut WorkerSetup,
    job: &Job,
    cancel_generation: &AtomicU64,
) -> std::result::Result<(), Failure> {
    let mut ring_scratch = Vec::new();
    process_job_with_scratch(source, setup, job, cancel_generation, &mut ring_scratch)
}

#[cfg(test)]
fn process_job_with_scratch(
    source: &mut ember_core::engram::RowSource,
    setup: &mut WorkerSetup,
    job: &Job,
    cancel_generation: &AtomicU64,
    ring_scratch: &mut Vec<i64>,
) -> std::result::Result<(), Failure> {
    let mut wait_predictor = WaitPredictor::default();
    process_job_with_state(
        source,
        setup,
        job,
        cancel_generation,
        ring_scratch,
        &mut wait_predictor,
        false,
    )
    .map(|_| ())
}

/// [`process_job`] reusing a worker-owned `ring_scratch` buffer so captured
/// mailbox launches never allocate or free a per-launch `Vec<i64>` (up to
/// 1.57 MiB per prefill chunk) and bulk-copy the published ring slice after
/// synchronizing with the device's Acquire flag.
///
/// When `signal_early` is `true` and the job is a non-prefetch, non-trace
/// captured gather, publishes `setup.staging_flag[job.frame]` immediately after
/// `stage_ids_parallel_into` finishes writing the staging frame and returns
/// `Ok(true)`, so histogram accounting overlaps with the GPU transfer instead
/// of delaying it.
fn process_job_with_state(
    source: &mut ember_core::engram::RowSource,
    setup: &mut WorkerSetup,
    job: &Job,
    cancel_generation: &AtomicU64,
    ring_scratch: &mut Vec<i64>,
    wait_predictor: &mut WaitPredictor,
    signal_early: bool,
) -> std::result::Result<bool, Failure> {
    let staged_frame = job.prefetch.is_none().then_some(job.frame);
    // A job is cancelled only when its word has moved past the value it
    // recorded at enqueue. An abort before the enqueue leaves this job's value
    // equal to the current word, so it is served. A deferred gather reads its
    // slot's word (which only a stop moves, [`cancel_jobs`]) and its slot's
    // `active_generation` (so an abandoned lookahead stops promptly).
    let cancelled = || match job.prefetch.as_ref() {
        Some(prefetch) => {
            prefetch.slot.cancel.load(Ordering::Acquire) != job.cancel_generation
                || prefetch.slot.active_generation.load(Ordering::Acquire) != prefetch.generation
        }
        None => cancel_generation.load(Ordering::Acquire) != job.cancel_generation,
    };
    let prefetch_ptr = job
        .prefetch
        .as_ref()
        .map(|prefetch| prefetch.slot.buffer.load(Ordering::Acquire));
    if let Some(ptr) = prefetch_ptr {
        if ptr == 0 && setup.prefetch.is_empty() {
            return Err(Failure::Gather(
                "Engram host prefetch job arrived with no lookahead buffer".to_string(),
            ));
        }
    }
    // A lookahead carries its own ids; the captured mailbox reads the device's
    // after the graph publishes its sequence. On shared multi-rank `SpanLocal`
    // tables, wide `HashWindow` jobs defer hashing into `stage_window` below so
    // follower ranks skip both hashing and random backing reads.
    let defer_window_hash = match (&job.ids, setup.shared.as_ref()) {
        (Some(JobIds::HashWindow(_)), Some(shared)) => {
            job.coalesce != CoalesceHint::RankDistinct
                && shared.is_eligible(job.rows)
                && shared.spec_id().is_some()
        }
        _ => false,
    };
    let ring_spans = match &job.ids {
        Some(JobIds::CapturedRingSpans(spans)) => Some(*spans),
        _ => None,
    };
    let ids: Option<&[i64]> = if let (Some(job_ids), None) = (&job.ids, ring_spans) {
        // The host lookahead uses this chunk's known tokens and never reads or
        // clears the shared device ring, so `ring_consumed` is left untouched
        // (see `MailboxDelivery::arm_inner`).
        if let Some(frame) = staged_frame {
            if trace_engram_enabled() {
                setup.stats[frame].wait_ns.store(0, Ordering::Relaxed);
            }
        }
        if cancelled() {
            return Err(Failure::Cancelled);
        }
        if job.rows > setup.geometry.row_capacity {
            return Err(Failure::Gather(format!(
                "Engram layer {} job has {} compact rows; the staging capacity is {}",
                setup.layer, job.rows, setup.geometry.row_capacity
            )));
        }
        if defer_window_hash {
            None
        } else {
            let ids = resolve_job_ids(job_ids, ring_scratch, job.rows, setup.layer)?;
            if cancelled() {
                return Err(Failure::Cancelled);
            }
            Some(ids)
        }
    } else {
        if job.prefetch.is_some() {
            return Err(Failure::Gather(
                "Engram host prefetch job carries no row ids".to_string(),
            ));
        }
        let begin = Instant::now();
        // SAFETY: both pointers name mapped-host words the package plan owns;
        // the graph stores the ring flag with release semantics and the worker
        // reads it with acquire.
        let flag = unsafe { AtomicI64::from_ptr(setup.ring_flag as *mut i64) };
        let poll_sleep = wait_predictor.poll_schedule(job.rows);
        let mut timed_out = false;
        let mut spins = 0u32;
        while flag.load(Ordering::Acquire) != job.sequence {
            spins = spins.wrapping_add(1);
            if spins & 63 != 0 {
                std::hint::spin_loop();
                continue;
            }
            if cancelled() {
                timed_out = true;
                break;
            }
            let elapsed = begin.elapsed();
            #[cfg(test)]
            let elapsed = match &setup.expire_ring_generation {
                Some(expired) if expired.load(Ordering::Acquire) == u64::from(job.generation) => {
                    Duration::MAX
                }
                Some(_) => {
                    assert!(
                        elapsed <= setup.ring_timeout,
                        "test driver neither published nor expired sequence {}",
                        job.sequence
                    );
                    elapsed
                }
                None => elapsed,
            };
            if elapsed > setup.ring_timeout {
                timed_out = true;
                break;
            }
            if let Some(dur) = poll_sleep(elapsed) {
                // A device store cannot wake a host futex. Sleep with tight
                // timer slack until the predicted publication window opens.
                let rem_timeout = setup.ring_timeout.saturating_sub(elapsed);
                let bounded = dur.min(rem_timeout.max(Duration::from_micros(1)));
                std::thread::sleep(bounded);
            } else {
                std::hint::spin_loop();
            }
        }
        let wait_ns = u64::try_from(begin.elapsed().as_nanos()).unwrap_or(u64::MAX);
        if trace_engram_enabled() {
            setup.stats[job.frame]
                .wait_ns
                .store(wait_ns, Ordering::Relaxed);
        }
        if timed_out {
            return Err(if cancelled() {
                Failure::Cancelled
            } else {
                Failure::Timeout {
                    sequence: job.sequence,
                }
            });
        }
        wait_predictor.record(job.rows, wait_ns);
        if job.rows > setup.geometry.row_capacity {
            return Err(Failure::Gather(format!(
                "Engram layer {} job has {} compact rows; the staging capacity is {}",
                setup.layer, job.rows, setup.geometry.row_capacity
            )));
        }
        ring_scratch.clear();
        if let Some(spans) = ring_spans {
            if spans.total_rows() != job.rows {
                return Err(Failure::Gather(format!(
                    "Engram layer {} CP ring spans cover {} rows; expected {}",
                    setup.layer,
                    spans.total_rows(),
                    job.rows
                )));
            }
            for &(row_off, row_len) in spans.spans() {
                let end = row_off.checked_add(row_len).ok_or_else(|| {
                    Failure::Gather(format!(
                        "Engram layer {} CP ring span overflow",
                        setup.layer
                    ))
                })?;
                if end > setup.geometry.row_capacity {
                    return Err(Failure::Gather(format!(
                        "Engram layer {} CP ring span {row_off}..{end} exceeds capacity {}",
                        setup.layer, setup.geometry.row_capacity
                    )));
                }
            }
            if job.rows > 0 {
                ring_scratch.reserve(job.rows);
                // SAFETY: every `(row_off, row_len)` span was validated against
                // `setup.geometry.row_capacity <= ring_words - 1` above and
                // `spans.total_rows() == job.rows`. The device finished writing
                // `ring` before its Release store to `ring_flag` synchronized
                // with our Acquire load, and no writer touches `ring` until
                // `ring_consumed` is stored below.
                unsafe {
                    let ring_ptr = setup.ring as *const i64;
                    let mut dst = ring_scratch.as_mut_ptr();
                    for &(row_off, row_len) in spans.spans() {
                        if row_len > 0 {
                            std::ptr::copy_nonoverlapping(ring_ptr.add(row_off), dst, row_len);
                            dst = dst.add(row_len);
                        }
                    }
                    ring_scratch.set_len(job.rows);
                }
            }
        } else if job.rows > 0 {
            ring_scratch.reserve(job.rows);
            // SAFETY: `job.rows <= setup.geometry.row_capacity <= ring_words - 1`
            // was just checked above and `resolve` verified `setup.ring`'s
            // alignment to `i64`. The device finished writing `ring[0..job.rows]`
            // before its Release store to `ring_flag` synchronized with the
            // Acquire load above, and no writer may touch `ring` until
            // `ring_consumed.store(..., Release)` below. `ring_scratch` is
            // exclusively owned with capacity >= `job.rows` and does not overlap
            // the mapped-host ring.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    setup.ring as *const i64,
                    ring_scratch.as_mut_ptr(),
                    job.rows,
                );
                ring_scratch.set_len(job.rows);
            }
        }
        // The ids are the only state this launch shares with the next one
        // through the ring; let `begin` clear the sequence word now. A
        // zero-row launch has nothing to copy and still reaches this point
        // after the publication.
        setup
            .ring_consumed
            .store(u64::from(job.generation), Ordering::Release);
        Some(ring_scratch.as_slice())
    };
    let expected_weights = setup.geometry.weight_bytes(job.rows);
    let expected_scales = setup.geometry.scale_bytes(job.rows);
    let scale_offset = setup.geometry.scale_offset;
    // SAFETY: a staging frame and the lookahead buffer both hold
    // `row_capacity * (weight_row + scale_row)` bytes; `job.rows <= capacity`
    // was just checked, so each destination below is inside its allocation.
    // The two regions (`0..weights` and `scale_offset..+scales`) do not overlap
    // because `scale_offset == row_capacity * weight_row >= expected_weights`.
    let (weight_dst, scale_dst) = unsafe {
        // SAFETY: when `prefetch_ptr` is `Some`, it points either to the
        // table's pinned `prefetch_plane` (exclusive to the worker while this
        // generation is armed) or to `setup.prefetch` in legacy CPU harnesses;
        // otherwise `setup.staging[job.frame]` holds the current pinned plane
        // address for this frame. Both allocations are `staging_bytes` long
        // and the two regions do not overlap.
        let base = if let Some(ptr) = prefetch_ptr {
            if ptr != 0 {
                ptr as *mut u8
            } else {
                setup.prefetch.as_mut_ptr()
            }
        } else {
            setup.staging[job.frame].load(Ordering::Acquire) as *mut u8
        };
        (
            std::slice::from_raw_parts_mut(base, expected_weights),
            std::slice::from_raw_parts_mut(base.add(scale_offset), expected_scales),
        )
    };
    let trace = trace_engram_enabled();
    let gather_start_ns = if trace { engram_now_ns() } else { 0 };
    let gather = Instant::now();
    let faults_before = source.stats.major_faults;
    // The gather is the one step of this worker the SIGINT drain can be held
    // by. The split stage consults the cancel word before each 4 MiB chunk of
    // a coalesced run, so a stop lands within a chunk instead of behind a
    // multi-megabyte cold read — and the drain joins this thread, so the read
    // must be able to end (docs/601). A large window is staged straight into
    // the frame, or the host lookahead buffer, by adaptive parallel readers.
    if let Some(ids) = ids {
        let coalesce_ids = job.coalesce != CoalesceHint::RankDistinct;
        if let Some(shared) = setup
            .shared
            .as_ref()
            .filter(|s| coalesce_ids && s.is_eligible(ids.len()))
        {
            shared.stage_ids(
                source,
                setup.layer,
                ids,
                weight_dst,
                scale_dst,
                gather_workers_for_rows(ids.len()),
                &cancelled,
            )?;
        } else {
            source
                .stage_ids_parallel_into(
                    ids,
                    weight_dst,
                    scale_dst,
                    gather_workers_for_rows(ids.len()),
                    &cancelled,
                )
                .map_err(|failure| {
                    if cancelled() {
                        Failure::Cancelled
                    } else {
                        Failure::Gather(format!("Engram layer {}: {failure:#}", setup.layer))
                    }
                })?;
        }
    } else if let (Some(JobIds::HashWindow(window)), Some(shared)) =
        (&job.ids, setup.shared.as_ref())
    {
        let layer = setup.layer;
        let expected_rows = job.rows;
        shared.stage_window(
            source,
            layer,
            &window.tokens,
            window.start,
            window.end,
            expected_rows,
            weight_dst,
            scale_dst,
            gather_workers_for_rows(expected_rows),
            &cancelled,
            ring_scratch,
            |out| resolve_hash_window(window, out, expected_rows, layer),
        )?;
    }
    // On the non-prefetch, non-trace critical path, every weight and scale byte
    // is already written and `ring_consumed` was already published before the
    // gather. Signal the GPU transfer stream *before* `gather.elapsed()` and
    // shared atomic histogram updates so telemetry runs off the GPU critical
    // path.
    let signaled = if signal_early && job.prefetch.is_none() && !trace {
        signal(setup.staging_flag[job.frame], job.generation);
        true
    } else {
        false
    };
    let gather_ns = u64::try_from(gather.elapsed().as_nanos()).unwrap_or(u64::MAX);
    setup.gather.observe(
        gather_ns,
        job.rows as u64,
        source.stats.major_faults.saturating_sub(faults_before),
    );
    let gather_end_ns = if trace { engram_now_ns() } else { 0 };
    if let Some(prefetch) = &job.prefetch {
        wc_store_fence();
        prefetch.slot.publish(PrearmDone {
            generation: prefetch.generation,
            rows: job.rows,
            failure: None,
            gather_ns,
            gather_start_ns,
            gather_end_ns,
        });
    } else if trace {
        let stats = &setup.stats[job.frame];
        stats.gather_ns.store(gather_ns, Ordering::Relaxed);
        stats
            .gather_start_ns
            .store(gather_start_ns, Ordering::Relaxed);
        stats.gather_end_ns.store(gather_end_ns, Ordering::Relaxed);
    }
    Ok(signaled)
}

/// Release the device if the worker itself unwinds outside the per-job guard.
///
/// It copies the fields it needs instead of borrowing `WorkerSetup`: the loop
/// must hand the setup mutably to `process_job`, so the prefetch buffer's only
/// write access is derived from its exclusive owner.
struct UnwindRelease {
    geometry: MailboxGeometry,
    staging_flag: [usize; STAGING_FRAMES],
    staging: Arc<[AtomicUsize; STAGING_FRAMES]>,
    error: Arc<ErrorSlots>,
    ring_consumed: Arc<AtomicU64>,
    /// The frame and generation of the job in flight, if any.
    current: std::cell::Cell<Option<(usize, u32)>>,
}

impl Drop for UnwindRelease {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            return;
        }
        let Some((frame, generation)) = self.current.get() else {
            return;
        };
        if generation == 0 {
            return;
        }
        zero_staging(
            &self.geometry,
            &self.staging,
            frame,
            self.geometry.row_capacity,
        );
        record_failure(
            &self.error,
            frame,
            Failure::Panicked("mailbox worker thread unwound".to_string()),
        );
        self.ring_consumed
            .store(u64::from(generation), Ordering::Release);
        signal(self.staging_flag[frame], generation);
    }
}

fn record_failure(error: &ErrorSlots, frame: usize, failure: Failure) {
    // One slot per frame: two outstanding launches cannot overwrite each
    // other's failure, and `finish` reads only the frame it armed.
    error.record(frame, failure);
}

/// Take the failure of the frame `finish` is reporting. A late error from an
/// aborted launch stays behind (and the next `begin` clears it), so a later
/// request cannot inherit it.
fn take_failure(error: &ErrorSlots, frame: usize) -> Option<Failure> {
    error.take(frame)
}

fn panic_message(payload: &(dyn Any + Send)) -> String {
    if let Some(message) = payload.downcast_ref::<&str>() {
        (*message).to_string()
    } else if let Some(message) = payload.downcast_ref::<String>() {
        message.clone()
    } else {
        "non-string panic payload".to_string()
    }
}

fn signal(flag: usize, generation: u32) {
    wc_store_fence();
    // SAFETY: the flag is the table's mapped-host word, four bytes.
    unsafe { AtomicU32::from_ptr(flag as *mut u32) }.store(generation, Ordering::Release);
}

/// A scheduler buffer's byte capacity, from this rank's plan.
fn plan_buffer_bytes(plan: &ember_core::LoadPlan, name: &str) -> Option<usize> {
    plan.buffers
        .iter()
        .find(|buffer| buffer.name == name)
        .and_then(|buffer| usize::try_from(buffer.capacity).ok())
}

/// A scheduler buffer's byte address, resolved through this rank's own
/// directory. `host-0`/`host-1` are rank-local allocations.
fn plan_buffer_va(
    dir: &ember_core::Directory,
    plan: &ember_core::LoadPlan,
    name: &str,
) -> Option<u64> {
    let (device, offset) = ember_core::RequestFrame::address(dir, name)?;
    let allocation = plan
        .allocations
        .iter()
        .find(|allocation| allocation.name == device)?;
    allocation.va.checked_add(offset)
}

fn host_mapped(dir: &ember_core::Directory, plan: &ember_core::LoadPlan, name: &str) -> bool {
    let Some((device, _)) = ember_core::RequestFrame::address(dir, name) else {
        return false;
    };
    plan.allocations
        .iter()
        .find(|allocation| allocation.name == device)
        .is_some_and(ember_core::plan::Allocation::is_mapped_host)
}

/// Zero both compact planes of every Engram table.
///
/// Under `off` this is the coherent no-Engram image; under `full` it removes a
/// package image's stale rows beyond the launch's own count before the first
/// mailbox delivery.
pub(crate) fn zero_compact_planes(
    s: &Session,
    catalog: &ember_core::engram::EngramCatalog,
) -> Result<()> {
    for table in &catalog.tables {
        for buffer in [&table.buffers.weight_buffer, &table.buffers.scale_buffer] {
            let Some(va) = crate::session::buffer_va(s, buffer) else {
                continue;
            };
            let Some(bytes) = plan_buffer_bytes(&s.plan, buffer) else {
                continue;
            };
            s.cuda
                .memset_d8(va, 0, bytes)
                .with_context(|| format!("zeroing Engram layer {} {buffer}", table.layer))?;
        }
    }
    Ok(())
}

mod cp_shard;
mod mode_policy;
mod packed;
mod raw_batch;
mod shared_gather;
mod stall_report;
mod subslice;
mod wait_predictor;

pub(crate) use cp_shard::{CpEngramContext, CpShardPlan};
use mode_policy::CoalesceHint;

pub(crate) use packed::{
    engram_window_fingerprint, PackedLookaheadKey, PackedLookaheadLaneKey, PackedPromptWindow,
};
use packed::{ArmedPackedPrefetch, HashWindowsJob};
pub(crate) use shared_gather::SharedEngramGather;
pub(crate) use subslice::PrearmedSubsliceMatch;

#[cfg(test)]
mod fuzz885;

#[cfg(all(test, not(feature = "cuda")))]
mod prefetch_guard;

#[cfg(test)]
mod wc_staging_tests {
    use super::*;

    #[test]
    fn wc_mapped_staging_and_cacheable_flag_signal_cleanly() {
        let flag_buf = ember_cuda::Pinned::new_mapped(4).unwrap();
        assert!(!flag_buf.is_writecombined());
        assert!(flag_buf.device_ptr().is_ok());

        let staging = ember_cuda::Pinned::new_mapped_writecombined(512).unwrap();
        assert!(staging.is_writecombined());
        assert!(staging.device_ptr().is_ok());

        let flag = AtomicU32::new(0);
        wc_store_fence();
        signal(&flag as *const AtomicU32 as usize, 42);
        assert_eq!(flag.load(Ordering::Acquire), 42);
    }

    #[test]
    fn prefetch_slot_is_armed_tracks_arm_abandon_and_wait_lock_free() {
        let cancel = Arc::new(AtomicU64::new(0));
        let slot = PrefetchSlot::with_cancel(0, cancel);
        assert!(!slot.is_armed());
        assert!(slot.arm(1));
        assert!(slot.is_armed());
        assert!(!slot.arm(2));
        slot.abandon(1);
        assert!(!slot.is_armed());

        assert!(slot.arm(3));
        assert!(slot.is_armed());
        slot.publish(PrearmDone {
            generation: 3,
            rows: 16,
            failure: None,
            gather_ns: 0,
            gather_start_ns: 0,
            gather_end_ns: 0,
        });
        assert!(slot.is_armed());
        let done = slot.wait(3).unwrap();
        assert_eq!(done.generation, 3);
        assert!(!slot.is_armed());
    }
}

#[cfg(test)]
#[rustfmt::skip]
mod tests;
