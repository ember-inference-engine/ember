//! Deterministic CPU fuzz harness for the deferred prefill lookahead.
//!
//! The unit under test is the real [`PrefetchSlot`] state machine and the real
//! [`PendingPrefetch`] drop path. A schedule drives two tables (layers) of one
//! `MailboxDelivery`: each layer owns one physical host buffer, the worker
//! writes fake compact rows **through the same pointer the slot publishes**,
//! and the serving side copies exactly the weight and scale extents
//! `complete_prefetch` copies. The fake row bytes encode the request id, the
//! window, the position and the head, so a delivered frame can be checked
//! against the launch it claims to be instead of only being self-consistent.
//!
//! What is real:
//! - `PrefetchSlot::arm/abandon/publish/wait/is_armed` and its generation
//!   checks;
//! - `PendingPrefetch` construction and its `Drop` (both layers abandoned);
//! - `PrearmDone`, `Failure`, and the buffer pointer carried by the slot.
//!
//! What is deliberately modelled (no GPU, no device worker):
//! - the host gather: one gated chunk per step, writing rows directly into the
//!   slot's buffer; a cancelled worker publishes `Failure::Cancelled`, an
//!   injected gather error publishes `Failure::Gather`, and a successful
//!   worker writes every live row before it publishes;
//! - the per-table mpsc FIFO: jobs are replayed in enqueue order, so an
//!   abandoned generation can keep writing (and publish late) after a newer
//!   generation has armed the same slot;
//! - `complete_prefetch`'s serving-side order: wait layer 0 then layer 1, bail
//!   on the first failure, copy only after both waits succeeded, verify each
//!   layer's weight and scale bytes, then release the pending (its Drop has
//!   nothing left to abandon).
//!
//! Not modelled, so this harness does **not** claim coverage of:
//! - decode mailbox jobs and their staging frames. `Op::Decode` only lets
//!   wall time pass by advancing the prefetch worker; it does not enqueue a
//!   device staging job or touch a staging flag;
//! - the bounded `sync_channel` backpressure (queues here are schedule-sized);
//! - cancellation timing inside `RowSource::stage_ids_parallel_into`, and the
//!   per-table cancellation generation a real deferred enqueue stamps (a job
//!   enqueued after an abort is served; only its own epoch can cancel it);
//! - CUDA stream/event ordering, `complete_prefetch`'s HtoD enqueue, and the
//!   staging-frame copy cost. The bytes verified here are the bytes the two
//!   production copies would read from the prefetch buffer;
//! - `host_prefill_rows`/hasher correctness and real row content.
//!
//! `Op::AbortWorld` is the terminal stop shape: it cancels every worker and
//! drops every pending, so no later request is armed. That is intentional;
//! the real worker + deferred-enqueue-after-abort path (the cancellation
//! generation) and the split gather are exercised separately by the parent.

use super::*;

use std::collections::VecDeque;
use std::sync::Arc;

const LAYERS: usize = 2;
/// Compact rows per token in every layer. Small, but >1 so position and head
/// are separable in the fake rows.
const HEADS: usize = 3;
const MAX_TOKENS: usize = 4;
const ROW_CAPACITY: usize = HEADS * MAX_TOKENS;
const WEIGHT_ROW: usize = 24;
const SCALE_ROW: usize = 12;
const SCALE_OFFSET: usize = ROW_CAPACITY * WEIGHT_ROW;
const STAGING_BYTES: usize = SCALE_OFFSET + ROW_CAPACITY * SCALE_ROW;
const MAGIC: u32 = 0x0008_85a5;
const DEFAULT_SEED: u64 = 0x8855_eed0_2026_1118;
const DEFAULT_SCHEDULES: u64 = 1_000_000;
const MAX_DRAIN_STEPS: usize = 10_000;
const RNG_GOLDEN: u64 = 0x9e37_79b9_7f4a_7c15;

/// SplitMix64. Each schedule is seeded independently from `(seed, index)`, so
/// a printed seed and schedule index regenerate the same ops even after the
/// per-schedule generator changes length.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(RNG_GOLDEN);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn below(&mut self, bound: u64) -> u64 {
        if bound <= 1 {
            0
        } else {
            self.next_u64() % bound
        }
    }

    /// Inclusive range `[lo, hi]`.
    fn range(&mut self, lo: usize, hi: usize) -> usize {
        debug_assert!(lo <= hi, "Rng::range {lo}..={hi}");
        lo + self.below((hi - lo + 1) as u64) as usize
    }
}

#[derive(Clone, Copy, Debug)]
struct Window {
    start: usize,
    end: usize,
    /// The graph's packed-token capacity; `live_tokens <= tokens`.
    tokens: usize,
}

impl Window {
    fn live_tokens(self) -> usize {
        self.end - self.start
    }

    fn rows(self) -> usize {
        self.live_tokens() * HEADS
    }
}

fn random_window(rng: &mut Rng) -> Window {
    let live = rng.range(1, MAX_TOKENS);
    let tokens = live + rng.range(0, MAX_TOKENS - live);
    let start = rng.range(0, 31);
    Window {
        start,
        end: start + live,
        tokens,
    }
}

fn put_u32(dst: &mut [u8], offset: usize, value: u32) {
    dst[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

fn get_u32(src: &[u8], offset: usize) -> u32 {
    let mut bytes = [0u8; 4];
    bytes.copy_from_slice(&src[offset..offset + 4]);
    u32::from_le_bytes(bytes)
}

fn row_checksum(work: &Work, position: usize, head: usize) -> u32 {
    let mut hash = MAGIC.rotate_left(7) ^ work.request.wrapping_mul(0x9e37_79b9);
    hash ^= work.layer.wrapping_mul(0x85eb_ca6b);
    hash ^= (work.window.start as u32).wrapping_mul(0xc2b2_ae35);
    hash ^= (work.window.end as u32).wrapping_mul(0x27d4_eb2f);
    hash ^= (position as u32).wrapping_mul(0x1656_67b1);
    hash ^= (head as u32).wrapping_mul(0xd3a2_646c);
    hash ^= (work.generation as u32).wrapping_mul(0xfd70_496d);
    hash ^= (work.window.tokens as u32).rotate_left(9);
    hash ^= hash >> 15;
    hash = hash.wrapping_mul(0x2c1b_3c6d);
    hash ^ (hash >> 12)
}

/// Weight row bytes: magic, request, layer, window start, global position, head.
fn weight_bytes(work: &Work, index: usize) -> [u8; WEIGHT_ROW] {
    let position = work.window.start + index / HEADS;
    let head = index % HEADS;
    let mut out = [0u8; WEIGHT_ROW];
    put_u32(&mut out, 0, MAGIC);
    put_u32(&mut out, 4, work.request);
    put_u32(&mut out, 8, work.layer);
    put_u32(&mut out, 12, work.window.start as u32);
    put_u32(&mut out, 16, position as u32);
    put_u32(&mut out, 20, head as u32);
    out
}

/// Scale row bytes: window end, generation low word, checksum. The checksum
/// folds in the same request/window/position identity, so a stale row from
/// another launch is distinguishable even where a test only looks at scales.
fn scale_bytes(work: &Work, index: usize) -> [u8; SCALE_ROW] {
    let position = work.window.start + index / HEADS;
    let head = index % HEADS;
    let mut out = [0u8; SCALE_ROW];
    put_u32(&mut out, 0, work.window.end as u32);
    put_u32(&mut out, 4, work.generation as u32);
    put_u32(&mut out, 8, row_checksum(work, position, head));
    out
}

fn describe_weight(row: &[u8]) -> String {
    format!(
        "magic={:#x} request={} layer={} window_start={} position={} head={}",
        get_u32(row, 0),
        get_u32(row, 4),
        get_u32(row, 8),
        get_u32(row, 12),
        get_u32(row, 16),
        get_u32(row, 20),
    )
}

fn describe_scale(row: &[u8]) -> String {
    format!(
        "window_end={} generation_low={} checksum={:#x}",
        get_u32(row, 0),
        get_u32(row, 4),
        get_u32(row, 8),
    )
}

#[derive(Clone, Debug)]
struct Work {
    generation: u64,
    request: u32,
    layer: u32,
    window: Window,
    rows: usize,
}

impl Work {
    fn new(generation: u64, request: u32, layer: u32, window: Window) -> Self {
        Self {
            generation,
            request,
            layer,
            window,
            rows: window.rows(),
        }
    }
}

#[derive(Clone, Debug)]
struct Mismatch {
    kind: &'static str,
    detail: String,
}

impl Mismatch {
    fn new(kind: &'static str, detail: impl Into<String>) -> Self {
        Self {
            kind,
            detail: detail.into(),
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct LayerCounts {
    /// Host gathers that finished successfully, accepted or not.
    gathers_ok: u64,
    /// Host gathers that returned a failure, accepted or not.
    gathers_failed: u64,
    /// Successful completions the slot delivered for their armed stamp.
    accepted_ok: u64,
    /// Failure completions the slot delivered for their armed stamp.
    accepted_failed: u64,
    /// Successful completions dropped because the stamp was abandoned or
    /// superseded (expected cancel/drop, never a wrong-row event).
    dropped_ok: u64,
    /// Failure completions dropped for the same reason.
    dropped_failed: u64,
    /// Successful `PrefetchSlot::wait` calls that returned a completion.
    host_completions_consumed: u64,
    /// `wait` calls that returned a completion carrying `Failure`.
    host_failures_consumed: u64,
    /// Frames copied and byte-for-byte verified against their own launch.
    delivered_frames: u64,
    /// Accepted successful gathers whose request never delivered this layer
    /// (cancelled/aborted after publish, or another layer failed first).
    gathers_without_delivery: u64,
    /// Live rows written after a newer generation armed the same slot.
    stale_rows_written_under_new_arm: u64,
    /// Live rows written after the same generation was abandoned, with no
    /// newer arm (expected abandoned-generation progress).
    orphan_rows_written: u64,
    /// Expected `wait` errors on an abandoned generation.
    abandoned_waits: u64,
    failure_injections: u64,
    max_queue: usize,
}

impl LayerCounts {
    fn merge(&mut self, other: &Self) {
        self.gathers_ok += other.gathers_ok;
        self.gathers_failed += other.gathers_failed;
        self.accepted_ok += other.accepted_ok;
        self.accepted_failed += other.accepted_failed;
        self.dropped_ok += other.dropped_ok;
        self.dropped_failed += other.dropped_failed;
        self.host_completions_consumed += other.host_completions_consumed;
        self.host_failures_consumed += other.host_failures_consumed;
        self.delivered_frames += other.delivered_frames;
        self.gathers_without_delivery += other.gathers_without_delivery;
        self.stale_rows_written_under_new_arm += other.stale_rows_written_under_new_arm;
        self.orphan_rows_written += other.orphan_rows_written;
        self.abandoned_waits += other.abandoned_waits;
        self.failure_injections += other.failure_injections;
        self.max_queue = self.max_queue.max(other.max_queue);
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Coverage {
    schedules: u64,
    ops: u64,
    worker_steps: u64,
    worker_progress_steps: u64,
    starts_armed: u64,
    start_refused_active: u64,
    start_refused_busy: u64,
    start_refused_stopped: u64,
    cancels_effective: u64,
    cancel_noops: u64,
    completes_delivered: u64,
    completes_deferred: u64,
    completes_failed: u64,
    complete_noops: u64,
    partial_wait_failures: u64,
    world_aborts: u64,
    canceled_requests: u64,
    failed_requests: u64,
    aborted_requests: u64,
    successful_requests: u64,
    decode_rounds: u64,
    decode_progress_rounds: u64,
    abandoned_wait_checks: u64,
    probe_noops: u64,
    layers: [LayerCounts; LAYERS],
}

impl Coverage {
    fn merge(&mut self, other: &Self) {
        self.schedules += other.schedules;
        self.ops += other.ops;
        self.worker_steps += other.worker_steps;
        self.worker_progress_steps += other.worker_progress_steps;
        self.starts_armed += other.starts_armed;
        self.start_refused_active += other.start_refused_active;
        self.start_refused_busy += other.start_refused_busy;
        self.start_refused_stopped += other.start_refused_stopped;
        self.cancels_effective += other.cancels_effective;
        self.cancel_noops += other.cancel_noops;
        self.completes_delivered += other.completes_delivered;
        self.completes_deferred += other.completes_deferred;
        self.completes_failed += other.completes_failed;
        self.complete_noops += other.complete_noops;
        self.partial_wait_failures += other.partial_wait_failures;
        self.world_aborts += other.world_aborts;
        self.canceled_requests += other.canceled_requests;
        self.failed_requests += other.failed_requests;
        self.aborted_requests += other.aborted_requests;
        self.successful_requests += other.successful_requests;
        self.decode_rounds += other.decode_rounds;
        self.decode_progress_rounds += other.decode_progress_rounds;
        self.abandoned_wait_checks += other.abandoned_wait_checks;
        self.probe_noops += other.probe_noops;
        for layer in 0..LAYERS {
            self.layers[layer].merge(&other.layers[layer]);
        }
    }
}

struct Req {
    id: u32,
    generation: u64,
    window: Window,
    /// `Some` exactly while the request owns both slot stamps. `Cancel`,
    /// `AbortWorld`, and a completed/failed `Complete` consume it.
    pending: Option<PendingPrefetch>,
    published: [bool; LAYERS],
    success: [bool; LAYERS],
    delivered: [bool; LAYERS],
}

struct ActiveWork {
    work: Work,
    written: usize,
    /// An injected gather error; the next step publishes `Failure::Gather`
    /// without writing further rows.
    fail: bool,
}

struct Layer {
    /// The one physical host buffer the slot names and the worker writes.
    buffer: Vec<u8>,
    slot: Arc<PrefetchSlot>,
    /// The per-table worker's FIFO.
    queue: VecDeque<Work>,
    current: Option<ActiveWork>,
    /// Set only by the terminal world abort, matching the stop disposition.
    cancelled: bool,
    /// The next job fails before writing (injected I/O error).
    fail_next: bool,
}

impl Layer {
    fn new() -> Self {
        // 0xA5 makes "never written" distinguishable from a zero-filled row.
        let mut buffer = vec![0xa5u8; STAGING_BYTES];
        let base = buffer.as_mut_ptr() as usize;
        let slot = Arc::new(PrefetchSlot::new(base));
        assert_eq!(
            slot.buffer, base,
            "the harness must hand PrefetchSlot the worker's physical buffer"
        );
        Self {
            buffer,
            slot,
            queue: VecDeque::new(),
            current: None,
            cancelled: false,
            fail_next: false,
        }
    }

    fn write_rows(&mut self, work: &Work, from: usize, to: usize) {
        debug_assert!(
            to <= work.rows && to <= ROW_CAPACITY,
            "row extent {from}..{to} of {} (capacity {ROW_CAPACITY})",
            work.rows
        );
        if from >= to {
            return;
        }
        let base = self.buffer.as_mut_ptr();
        for index in from..to {
            let weight = weight_bytes(work, index);
            let scale = scale_bytes(work, index);
            // SAFETY: `index < to <= ROW_CAPACITY`, the buffer is
            // `STAGING_BYTES = ROW_CAPACITY * (WEIGHT_ROW + SCALE_ROW)`, and
            // the two regions are exactly the production layout.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    weight.as_ptr(),
                    base.add(index * WEIGHT_ROW),
                    WEIGHT_ROW,
                );
                std::ptr::copy_nonoverlapping(
                    scale.as_ptr(),
                    base.add(SCALE_OFFSET + index * SCALE_ROW),
                    SCALE_ROW,
                );
            }
        }
    }
}

fn armed_generation(slot: &PrefetchSlot) -> Option<u64> {
    slot.state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .armed
}

fn done_generation(slot: &PrefetchSlot) -> Option<u64> {
    slot.state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .done
        .as_ref()
        .map(|done| done.generation)
}

/// One schedule op. Ops are deliberately tolerant: an op whose precondition
/// is not met is a no-op, so the shrinker may remove any op from a witness and
/// still replay a valid schedule.
#[derive(Clone, Debug)]
enum Op {
    Start {
        slot: usize,
        window: Window,
    },
    /// One gated worker step: start the next job and write up to `chunk` rows,
    /// or continue the current job by up to `chunk` rows. May publish.
    Advance {
        layer: usize,
        chunk: usize,
    },
    /// Interleaved decode wall time: advance the prefetch worker up to
    /// `rounds` gated steps without arming, cancelling or completing anything.
    Decode {
        layer: usize,
        rounds: usize,
    },
    Cancel {
        slot: usize,
    },
    Complete {
        slot: usize,
    },
    /// Inject one host gather failure on a layer (current or next job).
    Fail {
        layer: usize,
    },
    /// Terminal stop: cancel every worker and drop every pending.
    AbortWorld,
    /// Wait on the most recently abandoned generation and require the
    /// production "abandoned" error immediately (never a completion).
    ProbeAbandoned {
        slot: usize,
        layer: usize,
    },
}

struct Harness {
    // Declared before `layers` so request pendings (and therefore the drop
    // that abandons slot stamps) run while the buffers and slots are alive.
    requests: [Option<Req>; LAYERS],
    last_abandoned: [Option<u64>; LAYERS],
    layers: [Layer; LAYERS],
    next_generation: u64,
    next_request_id: u32,
    world_stopped: bool,
    coverage: Coverage,
}

impl Harness {
    fn new() -> Self {
        Self {
            requests: std::array::from_fn(|_| None),
            last_abandoned: [None; LAYERS],
            layers: std::array::from_fn(|_| Layer::new()),
            next_generation: 0,
            next_request_id: 1,
            world_stopped: false,
            coverage: Coverage::default(),
        }
    }

    fn apply(&mut self, op: &Op) -> std::result::Result<(), Mismatch> {
        self.coverage.ops += 1;
        match op {
            Op::Start { slot, window } => {
                if *slot < LAYERS {
                    self.start(*slot, *window)?;
                }
            }
            Op::Advance { layer, chunk } => {
                if *layer < LAYERS {
                    let _ = self.advance_worker(*layer, *chunk)?;
                }
            }
            Op::Decode { layer, rounds } => {
                if *layer < LAYERS {
                    for _ in 0..*rounds {
                        self.coverage.decode_rounds += 1;
                        if self.advance_worker(*layer, 1)? {
                            self.coverage.decode_progress_rounds += 1;
                        }
                    }
                }
            }
            Op::Cancel { slot } => {
                if *slot < LAYERS {
                    self.cancel(*slot)?;
                }
            }
            Op::Complete { slot } => {
                if *slot < LAYERS {
                    self.complete(*slot)?;
                }
            }
            Op::Fail { layer } => {
                if *layer < LAYERS {
                    self.inject_failure(*layer);
                }
            }
            Op::AbortWorld => self.abort_world()?,
            Op::ProbeAbandoned { slot, layer } => {
                if *slot < LAYERS && *layer < LAYERS {
                    self.probe_abandoned(*slot, *layer)?;
                }
            }
        }
        Ok(())
    }

    /// The all-or-nothing arm of `prefetch_prefill_rows_deferred`: refuse the
    /// whole request if any table slot is busy, claim every slot under one
    /// generation, then enqueue the host job on every table.
    fn start(&mut self, slot_index: usize, window: Window) -> std::result::Result<(), Mismatch> {
        if self.world_stopped {
            self.coverage.start_refused_stopped += 1;
            return Ok(());
        }
        if self.requests[slot_index].is_some() {
            self.coverage.start_refused_active += 1;
            return Ok(());
        }
        if window.live_tokens() == 0
            || window.live_tokens() > MAX_TOKENS
            || window.tokens < window.live_tokens()
            || window.tokens > MAX_TOKENS
        {
            return Err(Mismatch::new(
                "window",
                format!("invalid window {window:?}"),
            ));
        }
        if self.layers.iter().any(|layer| layer.slot.is_armed()) {
            if self.requests.iter().all(Option::is_none) {
                return Err(Mismatch::new(
                    "orphan-arm",
                    "a slot is armed but no request owns it",
                ));
            }
            self.coverage.start_refused_busy += 1;
            return Ok(());
        }
        if self.requests.iter().any(Option::is_some) {
            self.coverage.start_refused_busy += 1;
            return Ok(());
        }

        let mut generation = self.next_generation.wrapping_add(1);
        if generation == 0 {
            generation = 1;
        }
        self.next_generation = generation;
        for layer in 0..LAYERS {
            if !self.layers[layer].slot.arm(generation) {
                for prior in self.layers.iter_mut().take(layer) {
                    prior.slot.abandon(generation);
                }
                return Err(Mismatch::new(
                    "arm",
                    format!(
                        "layer {layer} refused generation {generation} after no slot reported armed"
                    ),
                ));
            }
        }

        let id = self.next_request_id;
        self.next_request_id = self.next_request_id.wrapping_add(1);
        if self.next_request_id == 0 {
            self.next_request_id = 1;
        }
        let rows = window.rows();
        let pending = PendingPrefetch {
            generation,
            tokens: window.tokens,
            live_tokens: window.live_tokens(),
            rows: vec![rows; LAYERS],
            tables: (0..LAYERS)
                .map(|layer| (layer as u32, Arc::clone(&self.layers[layer].slot)))
                .collect(),
        };
        self.requests[slot_index] = Some(Req {
            id,
            generation,
            window,
            pending: Some(pending),
            published: [false; LAYERS],
            success: [false; LAYERS],
            delivered: [false; LAYERS],
        });
        for layer in 0..LAYERS {
            self.layers[layer]
                .queue
                .push_back(Work::new(generation, id, layer as u32, window));
            let depth = self.layers[layer].queue.len();
            if depth > self.coverage.layers[layer].max_queue {
                self.coverage.layers[layer].max_queue = depth;
            }
        }
        self.coverage.starts_armed += 1;
        Ok(())
    }

    fn cancel(&mut self, slot_index: usize) -> std::result::Result<(), Mismatch> {
        let Some(mut request) = self.requests[slot_index].take() else {
            self.coverage.cancel_noops += 1;
            return Ok(());
        };
        let Some(pending) = request.pending.take() else {
            return Err(Mismatch::new(
                "cancel-no-pending",
                format!("request {} is active without a pending", request.id),
            ));
        };
        let generation = pending.generation;
        self.account_undelivered(&request);
        self.last_abandoned[slot_index] = Some(generation);
        drop(pending);
        for layer in 0..LAYERS {
            if armed_generation(&self.layers[layer].slot) == Some(generation) {
                return Err(Mismatch::new(
                    "abandon-arm",
                    format!(
                        "PendingPrefetch::drop left layer {layer} generation {generation} armed"
                    ),
                ));
            }
            if done_generation(&self.layers[layer].slot) == Some(generation) {
                return Err(Mismatch::new(
                    "abandon-done",
                    format!(
                        "PendingPrefetch::drop left layer {layer} generation {generation} done"
                    ),
                ));
            }
        }
        self.coverage.canceled_requests += 1;
        self.coverage.cancels_effective += 1;
        Ok(())
    }

    fn abort_world(&mut self) -> std::result::Result<(), Mismatch> {
        self.world_stopped = true;
        self.coverage.world_aborts += 1;
        for layer in &mut self.layers {
            layer.cancelled = true;
        }
        let mut abandoned = Vec::new();
        for slot_index in 0..LAYERS {
            if let Some(mut request) = self.requests[slot_index].take() {
                if let Some(pending) = request.pending.take() {
                    let generation = pending.generation;
                    self.last_abandoned[slot_index] = Some(generation);
                    self.account_undelivered(&request);
                    abandoned.push(generation);
                    drop(pending);
                }
                self.coverage.aborted_requests += 1;
            }
        }
        for generation in abandoned {
            for layer in 0..LAYERS {
                if armed_generation(&self.layers[layer].slot) == Some(generation) {
                    return Err(Mismatch::new(
                        "abort-arm",
                        format!("world abort left layer {layer} generation {generation} armed"),
                    ));
                }
            }
        }
        Ok(())
    }

    fn probe_abandoned(
        &mut self,
        slot_index: usize,
        layer: usize,
    ) -> std::result::Result<(), Mismatch> {
        let Some(generation) = self.last_abandoned[slot_index] else {
            self.coverage.probe_noops += 1;
            return Ok(());
        };
        let slot = &self.layers[layer].slot;
        if armed_generation(slot) == Some(generation) {
            return Err(Mismatch::new(
                "probe-still-armed",
                format!("layer {layer} generation {generation} is still armed"),
            ));
        }
        if done_generation(slot) == Some(generation) {
            return Err(Mismatch::new(
                "probe-still-done",
                format!("layer {layer} generation {generation} still has a completion"),
            ));
        }
        match slot.wait(generation) {
            Ok(_) => Err(Mismatch::new(
                "abandoned-wait",
                format!("layer {layer} wait on abandoned generation {generation} returned Ok"),
            )),
            Err(_) => {
                self.coverage.layers[layer].abandoned_waits += 1;
                self.coverage.abandoned_wait_checks += 1;
                Ok(())
            }
        }
    }

    fn complete(&mut self, slot_index: usize) -> std::result::Result<(), Mismatch> {
        let Some(request) = self.requests[slot_index].as_ref() else {
            self.coverage.complete_noops += 1;
            return Ok(());
        };
        if !request.published.iter().all(|published| *published) {
            // The real `complete_prefetch` would block in `wait` here; a
            // single-threaded schedule cannot, so this op yields and the
            // mandatory drain completes the request once both workers publish.
            self.coverage.completes_deferred += 1;
            return Ok(());
        }
        self.complete_active(slot_index)
    }

    /// The production `complete_prefetch` order: wait layer 0, then layer 1,
    /// bail on the first failure, copy only after both waits, verify the live
    /// prefix of each layer, then release the pending. Production destructures
    /// it at the call boundary, so a success frees the per-window vectors too.
    fn complete_active(&mut self, slot_index: usize) -> std::result::Result<(), Mismatch> {
        let Some(mut request) = self.requests[slot_index].take() else {
            return Ok(());
        };
        let Some(pending) = request.pending.take() else {
            return Err(Mismatch::new(
                "complete-no-pending",
                format!("request {} is active without a pending", request.id),
            ));
        };
        if !request.published.iter().all(|published| *published) {
            return Err(Mismatch::new(
                "complete-too-early",
                format!(
                    "request {} generation {} completed before both layers published",
                    request.id, request.generation
                ),
            ));
        }
        let generation = pending.generation;
        let mut failure_at = None;
        for layer in 0..LAYERS {
            let (table_layer, slot) = &pending.tables[layer];
            if *table_layer != layer as u32 {
                return Err(Mismatch::new(
                    "table-order",
                    format!("pending table {layer} names layer {table_layer}"),
                ));
            }
            if !Arc::ptr_eq(slot, &self.layers[layer].slot) {
                return Err(Mismatch::new(
                    "slot-identity",
                    format!("pending table {layer} does not name the harness slot"),
                ));
            }
            match slot.wait(generation) {
                Ok(done) => {
                    self.coverage.layers[layer].host_completions_consumed += 1;
                    if done.generation != generation {
                        return Err(Mismatch::new(
                            "wait-generation",
                            format!(
                                "layer {layer} wait({generation}) returned generation {}",
                                done.generation
                            ),
                        ));
                    }
                    if let Some(failure) = done.failure {
                        self.coverage.layers[layer].host_failures_consumed += 1;
                        failure_at = Some((layer, failure.to_string()));
                        break;
                    }
                    if done.rows != pending.rows[layer] {
                        return Err(Mismatch::new(
                            "gather-rows",
                            format!(
                                "layer {layer} generation {generation} gathered {} row(s); pending expects {}",
                                done.rows, pending.rows[layer]
                            ),
                        ));
                    }
                }
                Err(error) => {
                    return Err(Mismatch::new(
                        "wait",
                        format!("layer {layer} wait({generation}): {error}"),
                    ));
                }
            }
        }
        if let Some((failed_layer, failure)) = failure_at {
            if failed_layer > 0 {
                self.coverage.partial_wait_failures += 1;
            }
            self.coverage.completes_failed += 1;
            self.coverage.failed_requests += 1;
            self.last_abandoned[slot_index] = Some(generation);
            self.account_undelivered(&request);
            let _ = failure;
            // `pending` drops here, abandoning any later layer exactly as the
            // production early return does.
            return Ok(());
        }

        for layer in 0..LAYERS {
            match self.verify_delivery(layer, &request, pending.rows[layer]) {
                Ok(()) => {
                    request.delivered[layer] = true;
                    self.coverage.layers[layer].delivered_frames += 1;
                }
                Err(detail) => {
                    return Err(Mismatch::new(
                        "wrong-rows",
                        format!(
                            "request {} generation {} window {}..{} layer {} expected {} row(s): {}",
                            request.id,
                            generation,
                            request.window.start,
                            request.window.end,
                            layer,
                            pending.rows[layer],
                            detail
                        ),
                    ));
                }
            }
        }
        drop(pending);
        self.coverage.successful_requests += 1;
        self.coverage.completes_delivered += 1;
        self.account_undelivered(&request);
        Ok(())
    }

    fn verify_delivery(
        &self,
        layer: usize,
        request: &Req,
        rows: usize,
    ) -> std::result::Result<(), String> {
        if rows > ROW_CAPACITY {
            return Err(format!(
                "request wants {rows} rows; the host buffer holds {ROW_CAPACITY}"
            ));
        }
        let work = Work::new(request.generation, request.id, layer as u32, request.window);
        if work.rows != rows {
            return Err(format!(
                "window names {} rows; pending carries {rows}",
                work.rows
            ));
        }
        let source = self.layers[layer].buffer.as_ptr();
        let mut copied = [0u8; STAGING_BYTES];
        // SAFETY: `rows <= ROW_CAPACITY`, and the source is the layer's
        // `STAGING_BYTES` buffer. These are the two extents the production
        // `complete_prefetch` copies into a staging frame.
        unsafe {
            std::ptr::copy_nonoverlapping(source, copied.as_mut_ptr(), rows * WEIGHT_ROW);
            std::ptr::copy_nonoverlapping(
                source.add(SCALE_OFFSET),
                copied.as_mut_ptr().add(SCALE_OFFSET),
                rows * SCALE_ROW,
            );
        }
        for index in 0..rows {
            let want_weight = weight_bytes(&work, index);
            let got_weight = &copied[index * WEIGHT_ROW..(index + 1) * WEIGHT_ROW];
            if got_weight != &want_weight[..] {
                return Err(format!(
                    "row {index} weight mismatch: expected request={} window={}..{} \
                     position={} head={}; got {}",
                    work.request,
                    work.window.start,
                    work.window.end,
                    work.window.start + index / HEADS,
                    index % HEADS,
                    describe_weight(got_weight),
                ));
            }
            let want_scale = scale_bytes(&work, index);
            let got_scale =
                &copied[SCALE_OFFSET + index * SCALE_ROW..SCALE_OFFSET + (index + 1) * SCALE_ROW];
            if got_scale != &want_scale[..] {
                return Err(format!(
                    "row {index} scale mismatch: expected request={} window={}..{} \
                     generation={}; got {}",
                    work.request,
                    work.window.start,
                    work.window.end,
                    work.generation,
                    describe_scale(got_scale),
                ));
            }
        }
        Ok(())
    }

    fn account_undelivered(&mut self, request: &Req) {
        for layer in 0..LAYERS {
            if request.success[layer] && !request.delivered[layer] {
                self.coverage.layers[layer].gathers_without_delivery += 1;
            }
        }
    }

    fn inject_failure(&mut self, layer: usize) {
        let worker = &mut self.layers[layer];
        if let Some(active) = worker.current.as_mut() {
            active.fail = true;
        } else {
            worker.fail_next = true;
        }
        self.coverage.layers[layer].failure_injections += 1;
    }

    /// Advance one layer's FIFO by one gated step. Returns whether the step
    /// did anything. The worker writes directly into the slot's buffer and
    /// publishes only after every live row has been written.
    fn advance_worker(
        &mut self,
        layer: usize,
        chunk: usize,
    ) -> std::result::Result<bool, Mismatch> {
        self.coverage.worker_steps += 1;
        if chunk == 0 {
            return Ok(false);
        }
        enum Step {
            Noop,
            Write(Work, usize, usize),
            WriteThenFinish(Work, usize, usize),
            Finish(Work, Option<Failure>),
        }
        let step = {
            let worker = &mut self.layers[layer];
            let cancelled = worker.cancelled;
            if let Some(mut active) = worker.current.take() {
                if cancelled {
                    Step::Finish(active.work, Some(Failure::Cancelled))
                } else if active.fail {
                    Step::Finish(
                        active.work,
                        Some(Failure::Gather(
                            "fuzz885 injected gather failure".to_string(),
                        )),
                    )
                } else {
                    let from = active.written;
                    let to = (from + chunk).min(active.work.rows);
                    active.written = to;
                    if to == active.work.rows {
                        Step::WriteThenFinish(active.work, from, to)
                    } else {
                        let work = active.work.clone();
                        worker.current = Some(active);
                        Step::Write(work, from, to)
                    }
                }
            } else if let Some(work) = worker.queue.pop_front() {
                if cancelled {
                    Step::Finish(work, Some(Failure::Cancelled))
                } else if worker.fail_next {
                    worker.fail_next = false;
                    Step::Finish(
                        work,
                        Some(Failure::Gather(
                            "fuzz885 injected gather failure".to_string(),
                        )),
                    )
                } else {
                    let to = chunk.min(work.rows);
                    if to == work.rows {
                        Step::WriteThenFinish(work, 0, to)
                    } else {
                        let clone = work.clone();
                        worker.current = Some(ActiveWork {
                            work,
                            written: to,
                            fail: false,
                        });
                        Step::Write(clone, 0, to)
                    }
                }
            } else {
                Step::Noop
            }
        };
        let progressed = match step {
            Step::Noop => false,
            Step::Write(work, from, to) => {
                self.write_counted(layer, &work, from, to);
                true
            }
            Step::WriteThenFinish(work, from, to) => {
                self.write_counted(layer, &work, from, to);
                self.publish_completion(layer, work, None)?;
                true
            }
            Step::Finish(work, failure) => {
                self.publish_completion(layer, work, failure)?;
                true
            }
        };
        if progressed {
            self.coverage.worker_progress_steps += 1;
        }
        Ok(progressed)
    }

    fn write_counted(&mut self, layer: usize, work: &Work, from: usize, to: usize) {
        if from >= to {
            return;
        }
        let armed = armed_generation(&self.layers[layer].slot);
        let rows = (to - from) as u64;
        if armed != Some(work.generation) {
            if armed.is_some() {
                self.coverage.layers[layer].stale_rows_written_under_new_arm += rows;
            } else {
                self.coverage.layers[layer].orphan_rows_written += rows;
            }
        }
        self.layers[layer].write_rows(work, from, to);
    }

    fn publish_completion(
        &mut self,
        layer: usize,
        work: Work,
        failure: Option<Failure>,
    ) -> std::result::Result<(), Mismatch> {
        let slot = Arc::clone(&self.layers[layer].slot);
        let generation = work.generation;
        let armed_before = armed_generation(&slot);
        let done_before = done_generation(&slot);
        let failed = failure.is_some();
        slot.publish(PrearmDone {
            generation,
            rows: work.rows,
            failure,
            gather_ns: 1,
            gather_start_ns: 1,
            gather_end_ns: 2,
        });
        let armed_after = armed_generation(&slot);
        let done_after = done_generation(&slot);
        let accepted = done_after == Some(generation);
        let expected_accepted = armed_before == Some(generation);
        if accepted != expected_accepted {
            return Err(Mismatch::new(
                "publish-contract",
                format!(
                    "layer {layer} generation {generation}: armed_before={armed_before:?} \
                     accepted={accepted} armed_after={armed_after:?} done_after={done_after:?}"
                ),
            ));
        }
        if accepted && done_before.is_some() {
            return Err(Mismatch::new(
                "double-publish",
                format!(
                    "layer {layer} generation {generation} already had completion {done_before:?}"
                ),
            ));
        }
        if accepted && armed_after != Some(generation) {
            return Err(Mismatch::new(
                "publish-arm",
                format!(
                    "layer {layer} generation {generation} accepted but armed_after={armed_after:?}"
                ),
            ));
        }
        if !accepted && done_after != done_before {
            return Err(Mismatch::new(
                "publish-drop",
                format!(
                    "layer {layer} generation {generation} dropped but changed done \
                     {done_before:?} -> {done_after:?}"
                ),
            ));
        }
        let counts = &mut self.coverage.layers[layer];
        if failed {
            counts.gathers_failed += 1;
            if accepted {
                counts.accepted_failed += 1;
            } else {
                counts.dropped_failed += 1;
            }
        } else {
            counts.gathers_ok += 1;
            if accepted {
                counts.accepted_ok += 1;
            } else {
                counts.dropped_ok += 1;
            }
        }

        if accepted {
            let Some(index) = self
                .requests
                .iter()
                .position(|request| request.as_ref().is_some_and(|req| req.id == work.request))
            else {
                return Err(Mismatch::new(
                    "unowned-completion",
                    format!(
                        "layer {layer} generation {generation} was delivered by the slot but \
                         request {} is not active",
                        work.request
                    ),
                ));
            };
            let request = self.requests[index]
                .as_mut()
                .expect("position() found an active request");
            if request.generation != generation {
                return Err(Mismatch::new(
                    "completion-generation",
                    format!(
                        "request {} owns generation {}, got completion {generation}",
                        request.id, request.generation
                    ),
                ));
            }
            if request.pending.is_none() {
                return Err(Mismatch::new(
                    "completion-no-pending",
                    format!(
                        "request {} accepted a completion without a pending",
                        request.id
                    ),
                ));
            }
            if request.window.rows() != work.rows
                || request.window.start != work.window.start
                || request.window.end != work.window.end
            {
                return Err(Mismatch::new(
                    "completion-window",
                    format!(
                        "request {} window {:?} does not name the completed work {:?}",
                        request.id, request.window, work.window
                    ),
                ));
            }
            if request.published[layer] {
                return Err(Mismatch::new(
                    "double-completion",
                    format!(
                        "request {} layer {layer} published twice for generation {generation}",
                        request.id
                    ),
                ));
            }
            request.published[layer] = true;
            if !failed {
                request.success[layer] = true;
            }
        } else if let Some(request) = self
            .requests
            .iter()
            .find(|request| request.as_ref().is_some_and(|req| req.id == work.request))
        {
            if request
                .as_ref()
                .is_some_and(|request| request.pending.is_some())
            {
                return Err(Mismatch::new(
                    "dropped-live-completion",
                    format!(
                        "layer {layer} generation {generation} was dropped while request {} \
                         still owns it",
                        work.request
                    ),
                ));
            }
        }
        Ok(())
    }

    fn drain_until_published(&mut self, slot_index: usize) -> std::result::Result<(), Mismatch> {
        let mut steps = 0usize;
        loop {
            let published = self.requests[slot_index]
                .as_ref()
                .ok_or_else(|| Mismatch::new("drain-no-request", "drain lost its request"))?
                .published
                .iter()
                .all(|published| *published);
            if published {
                return Ok(());
            }
            for layer in 0..LAYERS {
                let needed = !self.requests[slot_index]
                    .as_ref()
                    .ok_or_else(|| Mismatch::new("drain-no-request", "drain lost its request"))?
                    .published[layer];
                if needed && !self.advance_worker(layer, 1)? {
                    return Err(Mismatch::new(
                        "drain-missing-job",
                        format!(
                            "request {} layer {layer} has no queued/current work but is not \
                             published",
                            self.requests[slot_index]
                                .as_ref()
                                .map_or(0, |request| request.id)
                        ),
                    ));
                }
                steps += 1;
                if steps > MAX_DRAIN_STEPS {
                    return Err(Mismatch::new(
                        "drain-bound",
                        "drain exceeded its step bound",
                    ));
                }
            }
        }
    }

    fn finish(&mut self) -> std::result::Result<(), Mismatch> {
        self.coverage.schedules += 1;
        // Only one request may own the two slots at a time; resolve each in
        // turn (a slot can be reused after termination).
        for slot_index in 0..LAYERS {
            while self.requests[slot_index].is_some() {
                self.drain_until_published(slot_index)?;
                self.complete_active(slot_index)?;
            }
        }
        // Lingerers: jobs enqueued by cancelled/aborted requests still run on
        // the real worker FIFO. Processing them proves their late completions
        // are dropped and leaves no armed/done state behind.
        for layer in 0..LAYERS {
            let mut steps = 0usize;
            while !self.layers[layer].queue.is_empty() || self.layers[layer].current.is_some() {
                if !self.advance_worker(layer, 1)? {
                    return Err(Mismatch::new(
                        "drain-stalled",
                        format!("layer {layer} has work but made no progress"),
                    ));
                }
                steps += 1;
                if steps > MAX_DRAIN_STEPS {
                    return Err(Mismatch::new(
                        "drain-layer-bound",
                        format!("layer {layer} drain exceeded its step bound"),
                    ));
                }
            }
        }
        for layer in 0..LAYERS {
            let armed = armed_generation(&self.layers[layer].slot);
            let done = done_generation(&self.layers[layer].slot);
            if armed.is_some() || done.is_some() {
                return Err(Mismatch::new(
                    "slot-leftover",
                    format!(
                        "layer {layer} left armed={armed:?} done={done:?} after every request \
                         was resolved and every worker drained"
                    ),
                ));
            }
        }
        self.check_counts()
    }

    fn check_counts(&self) -> std::result::Result<(), Mismatch> {
        let mut delivered = 0u64;
        for layer in 0..LAYERS {
            let counts = &self.coverage.layers[layer];
            if counts.gathers_ok != counts.accepted_ok + counts.dropped_ok {
                return Err(Mismatch::new(
                    "bookkeeping-gathers-ok",
                    format!(
                        "layer {layer}: gathers_ok {} != accepted_ok {} + dropped_ok {}",
                        counts.gathers_ok, counts.accepted_ok, counts.dropped_ok
                    ),
                ));
            }
            if counts.gathers_failed != counts.accepted_failed + counts.dropped_failed {
                return Err(Mismatch::new(
                    "bookkeeping-gathers-failed",
                    format!(
                        "layer {layer}: gathers_failed {} != accepted_failed {} + dropped_failed {}",
                        counts.gathers_failed, counts.accepted_failed, counts.dropped_failed
                    ),
                ));
            }
            if counts.accepted_ok != counts.delivered_frames + counts.gathers_without_delivery {
                return Err(Mismatch::new(
                    "bookkeeping-delivery",
                    format!(
                        "layer {layer}: accepted_ok {} != delivered_frames {} + \
                         gathers_without_delivery {}",
                        counts.accepted_ok,
                        counts.delivered_frames,
                        counts.gathers_without_delivery
                    ),
                ));
            }
            if counts.delivered_frames > counts.host_completions_consumed {
                return Err(Mismatch::new(
                    "bookkeeping-consumed",
                    format!(
                        "layer {layer}: delivered_frames {} exceeds host_completions_consumed {}",
                        counts.delivered_frames, counts.host_completions_consumed
                    ),
                ));
            }
            delivered += counts.delivered_frames;
        }
        let expected = self.coverage.successful_requests * LAYERS as u64;
        if delivered != expected {
            return Err(Mismatch::new(
                "bookkeeping-success",
                format!(
                    "delivered frames {delivered} != successful_requests {} * {LAYERS}",
                    self.coverage.successful_requests
                ),
            ));
        }
        let terminal = self.coverage.canceled_requests
            + self.coverage.aborted_requests
            + self.coverage.failed_requests
            + self.coverage.successful_requests;
        if self.coverage.starts_armed != terminal {
            return Err(Mismatch::new(
                "bookkeeping-terminal",
                format!(
                    "starts_armed {} != canceled {} + aborted {} + failed {} + successful {}",
                    self.coverage.starts_armed,
                    self.coverage.canceled_requests,
                    self.coverage.aborted_requests,
                    self.coverage.failed_requests,
                    self.coverage.successful_requests
                ),
            ));
        }
        Ok(())
    }
}

fn run_schedule(ops: &[Op]) -> std::result::Result<Coverage, Mismatch> {
    let mut harness = Harness::new();
    for op in ops {
        harness.apply(op)?;
    }
    harness.finish()?;
    Ok(harness.coverage)
}

fn generate_ops(rng: &mut Rng) -> Vec<Op> {
    let len = rng.range(18, 40);
    let mut ops = Vec::with_capacity(len);
    ops.push(Op::Start {
        slot: rng.below(LAYERS as u64) as usize,
        window: random_window(rng),
    });
    for _ in 1..len {
        let slot = rng.below(LAYERS as u64) as usize;
        let layer = rng.below(LAYERS as u64) as usize;
        let op = match rng.below(100) {
            0..=23 => Op::Start {
                slot,
                window: random_window(rng),
            },
            24..=49 => Op::Advance {
                layer,
                chunk: rng.range(1, 3),
            },
            50..=59 => Op::Decode {
                layer,
                rounds: rng.range(1, 3),
            },
            60..=69 => Op::Cancel { slot },
            70..=79 => Op::Complete { slot },
            80..=86 => Op::Fail { layer },
            87..=88 => Op::AbortWorld,
            89..=92 => Op::ProbeAbandoned { slot, layer },
            _ => Op::Advance { layer, chunk: 1 },
        };
        ops.push(op);
    }
    ops
}

fn reproduces(ops: &[Op], kind: &'static str) -> Option<Mismatch> {
    match run_schedule(ops) {
        Err(error) if error.kind == kind => Some(error),
        _ => None,
    }
}

/// 1-minimal witness: repeatedly remove removable blocks of ops while the
/// same kind of harness mismatch still reproduces, then remove single ops.
/// Invalidated ops are no-ops by construction, so any subsequence is a valid
/// schedule.
fn shrink(ops: &[Op], kind: &'static str) -> (Vec<Op>, Mismatch) {
    let mut best = ops.to_vec();
    let mut best_error = reproduces(&best, kind).unwrap_or_else(|| {
        Mismatch::new(
            "shrink-lost",
            format!("the original schedule no longer reproduces {kind}"),
        )
    });
    let mut granularity = 2usize;
    loop {
        if best.len() < 2 {
            break;
        }
        let chunk = best.len().div_ceil(granularity);
        let mut reduced = false;
        let mut start = 0usize;
        while start < best.len() {
            let end = (start + chunk).min(best.len());
            let mut candidate = Vec::with_capacity(best.len() - (end - start));
            candidate.extend_from_slice(&best[..start]);
            candidate.extend_from_slice(&best[end..]);
            if let Some(error) = reproduces(&candidate, kind) {
                best = candidate;
                best_error = error;
                reduced = true;
                break;
            }
            start = end;
        }
        if reduced {
            granularity = granularity.saturating_sub(1).max(2);
        } else if granularity < best.len() {
            granularity *= 2;
        } else {
            break;
        }
    }
    let mut index = 0usize;
    while index < best.len() {
        let mut candidate = best.clone();
        candidate.remove(index);
        if let Some(error) = reproduces(&candidate, kind) {
            best = candidate;
            best_error = error;
        } else {
            index += 1;
        }
    }
    (best, best_error)
}

fn env_u64(key: &str) -> Option<u64> {
    std::env::var(key)
        .ok()
        .and_then(|value| value.trim().parse::<u64>().ok())
}

fn report(coverage: &Coverage, seed: u64, schedules: u64) {
    eprintln!(
        "[ fuzz885 ] stable_seed={seed:#018x} schedules={schedules} ops={} worker_steps={} \
         worker_progress={} starts_armed={} refused(active/busy/stopped)={}/{}/{}",
        coverage.ops,
        coverage.worker_steps,
        coverage.worker_progress_steps,
        coverage.starts_armed,
        coverage.start_refused_active,
        coverage.start_refused_busy,
        coverage.start_refused_stopped,
    );
    eprintln!(
        "[ fuzz885 ] requests delivered={} failed={} canceled={} aborted={} | completes \
         delivered={} deferred={} failed={} partial={} noops={} | world_aborts={} \
         decode_rounds={} decode_progress={} abandoned_wait_checks={} probe_noops={}",
        coverage.successful_requests,
        coverage.failed_requests,
        coverage.canceled_requests,
        coverage.aborted_requests,
        coverage.completes_delivered,
        coverage.completes_deferred,
        coverage.completes_failed,
        coverage.partial_wait_failures,
        coverage.complete_noops,
        coverage.world_aborts,
        coverage.decode_rounds,
        coverage.decode_progress_rounds,
        coverage.abandoned_wait_checks,
        coverage.probe_noops,
    );
    let mut host_gathers = 0u64;
    let mut deliveries = 0u64;
    for (layer, counts) in coverage.layers.iter().enumerate() {
        host_gathers += counts.gathers_ok;
        deliveries += counts.delivered_frames;
        eprintln!(
            "[ fuzz885 ] layer {layer}: host_gathers_ok={} host_gathers_failed={} \
             accepted_ok={} accepted_failed={} dropped_ok={} dropped_failed={} \
             completions_consumed={} failures_consumed={} delivered={} \
             gathers_without_delivery={} stale_rows_under_new_arm={} orphan_rows={} \
             abandoned_waits={} failure_injections={} max_queue={}",
            counts.gathers_ok,
            counts.gathers_failed,
            counts.accepted_ok,
            counts.accepted_failed,
            counts.dropped_ok,
            counts.dropped_failed,
            counts.host_completions_consumed,
            counts.host_failures_consumed,
            counts.delivered_frames,
            counts.gathers_without_delivery,
            counts.stale_rows_written_under_new_arm,
            counts.orphan_rows_written,
            counts.abandoned_waits,
            counts.failure_injections,
            counts.max_queue,
        );
    }
    eprintln!(
        "[ fuzz885 ] totals: host_gathers_ok={host_gathers} delivered_frames={deliveries} \
         (successful delivery is per verified layer; a host gather completion may be \
         cancelled, aborted, or dropped as expected)"
    );
}

#[test]
fn fuzz885_million_deferred_prefetch_schedules() {
    let schedules = env_u64("EMBER_FUZZ885_SCHEDULES").unwrap_or(DEFAULT_SCHEDULES);
    let seed = env_u64("EMBER_FUZZ885_SEED").unwrap_or(DEFAULT_SEED);
    eprintln!("[ fuzz885 ] starting stable_seed={seed:#018x} schedules={schedules}");
    let mut totals = Coverage::default();
    for index in 0..schedules {
        let mut rng = Rng::new(seed ^ index.wrapping_mul(RNG_GOLDEN));
        let ops = generate_ops(&mut rng);
        match run_schedule(&ops) {
            Ok(coverage) => totals.merge(&coverage),
            Err(error) => {
                let (witness, witness_error) = shrink(&ops, error.kind);
                let mut rendered = String::new();
                for (position, op) in witness.iter().enumerate() {
                    rendered.push_str(&format!("\n  {position:02}: {op:?}"));
                }
                panic!(
                    "fuzz885 mismatch: stable_seed={seed:#018x} schedule={index} \
                     kind={} detail={} minimal_witness_ops={}{}",
                    witness_error.kind,
                    witness_error.detail,
                    witness.len(),
                    rendered,
                );
            }
        }
        if index > 0 && index % 250_000 == 0 {
            eprintln!("[ fuzz885 ] {index} / {schedules} schedules");
        }
    }
    assert_eq!(
        totals.schedules, schedules,
        "every schedule must report exactly one completed schedule"
    );
    if schedules > 0 {
        assert!(
            totals.starts_armed >= schedules,
            "the first op of every schedule arms a request: {} starts for {} schedules",
            totals.starts_armed,
            schedules
        );
    }
    report(&totals, seed, schedules);
}

/// The focused witness the million schedules generalise: a cancelled window's
/// worker keeps writing and publishes late *after* a new window has armed the
/// same physical buffer; both layers must drop that completion, and the new
/// window must be delivered with only its own request/window/position bytes.
#[test]
fn fuzz885_abandoned_writer_reuse_delivers_only_the_new_window() {
    // Window A: start 7, four live tokens (12 compact rows). Window B: start
    // 11, two live tokens (6 rows). The old writer gets one row written before
    // the cancel and the rest only after B arms.
    let ops = vec![
        Op::Start {
            slot: 0,
            window: Window {
                start: 7,
                end: 11,
                tokens: 4,
            },
        },
        Op::Advance { layer: 0, chunk: 1 },
        Op::Cancel { slot: 0 },
        Op::ProbeAbandoned { slot: 0, layer: 0 },
        Op::Start {
            slot: 1,
            window: Window {
                start: 11,
                end: 13,
                tokens: 4,
            },
        },
        // Finish window A's late writes and publish, on both layers, while
        // window B's stamps are armed.
        Op::Advance { layer: 0, chunk: 3 },
        Op::Advance { layer: 0, chunk: 3 },
        Op::Advance { layer: 0, chunk: 3 },
        Op::Advance { layer: 0, chunk: 3 },
        Op::Advance { layer: 1, chunk: 3 },
        Op::Advance { layer: 1, chunk: 3 },
        Op::Advance { layer: 1, chunk: 3 },
        Op::Advance { layer: 1, chunk: 3 },
        // Complete window B on both layers.
        Op::Advance { layer: 0, chunk: 3 },
        Op::Advance { layer: 0, chunk: 3 },
        Op::Advance { layer: 1, chunk: 3 },
        Op::Advance { layer: 1, chunk: 3 },
        Op::Complete { slot: 1 },
    ];
    let coverage = run_schedule(&ops).unwrap_or_else(|error| {
        let mut rendered = String::new();
        for (position, op) in ops.iter().enumerate() {
            rendered.push_str(&format!("\n  {position:02}: {op:?}"));
        }
        panic!(
            "fuzz885 focused witness failed: kind={} detail={} ops={}",
            error.kind, error.detail, rendered
        );
    });
    assert_eq!(coverage.canceled_requests, 1);
    assert_eq!(coverage.successful_requests, 1);
    assert_eq!(coverage.completes_delivered, 1);
    assert_eq!(coverage.completes_failed, 0);
    assert_eq!(coverage.completes_deferred, 0);
    assert_eq!(coverage.partial_wait_failures, 0);
    assert_eq!(coverage.world_aborts, 0);
    assert_eq!(coverage.abandoned_wait_checks, 1);
    for (layer, counts) in coverage.layers.iter().enumerate() {
        assert_eq!(
            counts.gathers_ok, 2,
            "layer {layer} must complete window A and window B"
        );
        assert_eq!(
            counts.accepted_ok, 1,
            "layer {layer} must accept only window B's completion"
        );
        assert_eq!(
            counts.dropped_ok, 1,
            "layer {layer} must drop window A's late completion"
        );
        assert_eq!(
            counts.host_completions_consumed, 1,
            "layer {layer} must consume only window B's completion"
        );
        assert_eq!(
            counts.delivered_frames, 1,
            "layer {layer} must deliver exactly window B"
        );
        assert_eq!(
            counts.gathers_without_delivery, 0,
            "layer {layer} delivered every accepted gather"
        );
        assert!(
            counts.stale_rows_written_under_new_arm > 0,
            "layer {layer} must write window A rows after window B armed the slot"
        );
        assert_eq!(
            counts.orphan_rows_written, 0,
            "layer {layer} writes must be under a newer arm, not merely abandoned"
        );
    }
    assert_eq!(coverage.layers[0].abandoned_waits, 1);
    assert_eq!(coverage.layers[1].abandoned_waits, 0);
    eprintln!(
        "[ fuzz885 witness ] old window A completion dropped on both layers; window B \
         delivered from the same physical buffers with exact request/window/position bytes; \
         layer0 abandoned wait errors={} stale rows under new arm={}",
        coverage.layers[0].abandoned_waits,
        coverage
            .layers
            .iter()
            .map(|counts| counts.stale_rows_written_under_new_arm)
            .sum::<u64>(),
    );
}

/// A one-layer gather failure is an expected request failure, not a wrong-row
/// event. The other layer's accepted success is a host gather completion that
/// was never delivered; the request can be followed by a fresh arm on the same
/// slots and deliver only the new window.
#[test]
fn fuzz885_partial_gather_failure_is_expected_and_reusable() {
    let ops = vec![
        Op::Start {
            slot: 0,
            window: Window {
                start: 3,
                end: 7,
                tokens: 4,
            },
        },
        Op::Fail { layer: 0 },
        // Layer 1 completes window A cleanly, four 3-row gates.
        Op::Advance { layer: 1, chunk: 3 },
        Op::Advance { layer: 1, chunk: 3 },
        Op::Advance { layer: 1, chunk: 3 },
        Op::Advance { layer: 1, chunk: 3 },
        // Layer 0's injected failure publishes without writing window A, so
        // Complete bails at layer 0 and never delivers layer 1's gather.
        Op::Advance { layer: 0, chunk: 1 },
        Op::Complete { slot: 0 },
        Op::ProbeAbandoned { slot: 0, layer: 1 },
        // Reuse the same two slots with a different window and request id.
        Op::Start {
            slot: 0,
            window: Window {
                start: 21,
                end: 23,
                tokens: 4,
            },
        },
        Op::Advance { layer: 0, chunk: 3 },
        Op::Advance { layer: 0, chunk: 3 },
        Op::Advance { layer: 1, chunk: 3 },
        Op::Advance { layer: 1, chunk: 3 },
        Op::Complete { slot: 0 },
    ];
    let coverage = run_schedule(&ops).unwrap_or_else(|error| {
        let mut rendered = String::new();
        for (position, op) in ops.iter().enumerate() {
            rendered.push_str(&format!("\n  {position:02}: {op:?}"));
        }
        panic!(
            "fuzz885 partial-failure witness failed: kind={} detail={} ops={}",
            error.kind, error.detail, rendered
        );
    });
    assert_eq!(coverage.starts_armed, 2);
    assert_eq!(coverage.failed_requests, 1);
    assert_eq!(coverage.successful_requests, 1);
    assert_eq!(coverage.completes_failed, 1);
    assert_eq!(coverage.completes_delivered, 1);
    assert_eq!(coverage.partial_wait_failures, 0);
    assert_eq!(coverage.abandoned_wait_checks, 1);
    assert_eq!(coverage.world_aborts, 0);
    assert_eq!(coverage.layers[0].gathers_failed, 1);
    assert_eq!(coverage.layers[0].accepted_failed, 1);
    assert_eq!(coverage.layers[0].gathers_ok, 1);
    assert_eq!(coverage.layers[0].accepted_ok, 1);
    assert_eq!(coverage.layers[0].delivered_frames, 1);
    assert_eq!(coverage.layers[0].gathers_without_delivery, 0);
    assert_eq!(coverage.layers[0].host_completions_consumed, 2);
    assert_eq!(coverage.layers[0].host_failures_consumed, 1);
    assert_eq!(coverage.layers[1].gathers_ok, 2);
    assert_eq!(coverage.layers[1].accepted_ok, 2);
    assert_eq!(
        coverage.layers[1].gathers_without_delivery, 1,
        "window A's accepted layer-1 gather must be reported without delivery"
    );
    assert_eq!(
        coverage.layers[1].delivered_frames, 1,
        "only the reused window reaches a delivered frame"
    );
    assert_eq!(
        coverage.layers[1].host_completions_consumed, 1,
        "window A's layer-1 completion is abandoned, not wait-consumed"
    );
    assert_eq!(coverage.layers[1].abandoned_waits, 1);
    assert_eq!(coverage.layers[1].failure_injections, 0);
    eprintln!(
        "[ fuzz885 partial ] expected failure consumed layer0; layer1 accepted gather \
         delivered={} without_delivery={}; reused request delivered={}",
        coverage.layers[1].delivered_frames,
        coverage.layers[1].gathers_without_delivery,
        coverage.successful_requests,
    );
}
